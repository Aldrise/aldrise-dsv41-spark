#include "dsv41_aldrise.cuh"

#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <unistd.h>
#include <vector>
#include <chrono>
#include <algorithm>

using namespace aldrise_dsv41;

namespace {

bool g_skip_gemm = false;

__device__ __forceinline__ float test_e4m3_to_float(uint8_t v) {
    uint32_t s = (v >> 7) & 1u;
    uint32_t e = (v >> 3) & 0xFu;
    uint32_t m = v & 7u;
    if (e == 0u) {
        if (m == 0u) return 0.0f;
        float f = float(m) * 0.001953125f;
        return s ? -f : f;
    }
    if (e == 15u && m == 7u) return __uint_as_float(0x7fc00000u | (s << 31));
    uint32_t bits = ((e + 120u) << 23) | (m << 20) | (s << 31);
    return __uint_as_float(bits);
}

__global__ void test_fill_h_kernel(__nv_bfloat16* h, size_t n, uint32_t seed, float amp) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint32_t x = uint32_t(i) * 747796405u + 2891336453u + seed;
    x ^= x >> 16;
    x *= 2246822519u;
    x ^= x >> 13;
    float u = float(x & 0xFFFFFFu) / float(0xFFFFFFu);
    h[i] = __float2bfloat16_rn((u * 2.0f - 1.0f) * amp);
}

__global__ void test_fill_wbf16_kernel(__nv_bfloat16* w, size_t n, uint32_t seed, float base, float spread) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint32_t x = uint32_t(i) * 747796405u + 2891336453u + seed;
    x ^= x >> 16;
    x *= 2246822519u;
    x ^= x >> 13;
    float u = float(x & 0xFFFFFFu) / float(0xFFFFFFu);
    w[i] = __float2bfloat16_rn(base + (u * 2.0f - 1.0f) * spread);
}

__global__ void test_fill_fp8_kernel(uint8_t* w, size_t n, uint32_t seed) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint32_t x = uint32_t(i) * 747796405u + 2891336453u + seed;
    x ^= x >> 16;
    x *= 2246822519u;
    x ^= x >> 13;
    uint8_t mag = uint8_t(0x28u + ((x >> 8) & 0x17u));
    uint8_t sign = uint8_t((x & 1u) << 7);
    w[i] = uint8_t(mag | sign);
}

__global__ void test_fill_scale_kernel(uint8_t* s, size_t n, uint32_t seed) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint32_t x = uint32_t(i) * 747796405u + 2891336453u + seed;
    x ^= x >> 16;
    x *= 2246822519u;
    x ^= x >> 13;
    s[i] = uint8_t(122u + (x & 3u));
}

__global__ void test_quant_act_kernel(const __nv_bfloat16* x, uint8_t* y, uint8_t* sc, int M, int K) {
    int nb = K / 32;
    int bid = blockIdx.x;
    if (bid >= M * nb) return;
    int m = bid / nb;
    int kb = bid - m * nb;
    int lane = threadIdx.x;
    int k = kb * 32 + lane;
    float v = __bfloat162float(x[(size_t)m * K + k]);
    float amax = fabsf(v);
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    amax = fmaxf(amax, 1e-4f);
    uint8_t se = float_to_ue8m0_ceil(amax, 1.0f / 448.0f);
    float sf = ue8m0_to_float(se);
    float q = fminf(fmaxf(v / sf, -448.0f), 448.0f);
    uint8_t qb = __nv_cvt_float_to_fp8(q, __NV_SATFINITE, __NV_E4M3);
    y[(size_t)m * K + k] = qb;
    if (lane == 0) sc[(size_t)m * nb + kb] = se;
}

__global__ void test_gemm_kernel(const uint8_t* a, const uint8_t* asc,
                                 const uint8_t* w, const uint8_t* wsc,
                                 int M, int N, int K, __nv_bfloat16* out) {
    int n = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    int mbase = int(blockIdx.y) * 24;
    if (n >= N || mbase >= M) return;
    int Mloc = (M - mbase < 24) ? (M - mbase) : 24;
    int nb = K / 32;
    float acc[24];
    float raw[24];
    float asf[24];
    for (int i = 0; i < 24; ++i) acc[i] = 0.0f;
    for (int kb = 0; kb < nb; ++kb) {
        float wsf = ue8m0_to_float(wsc[(size_t)(n / 32) * nb + kb]);
        const uint8_t* wp = w + (size_t)n * K + kb * 32;
        for (int i = 0; i < 24; ++i) raw[i] = 0.0f;
        for (int i = 0; i < Mloc; ++i) asf[i] = ue8m0_to_float(asc[(size_t)(mbase + i) * nb + kb]);
        for (int j = 0; j < 32; ++j) {
            float wv = test_e4m3_to_float(wp[j]);
            for (int i = 0; i < Mloc; ++i) {
                uint8_t av = a[(size_t)(mbase + i) * K + kb * 32 + j];
                raw[i] += wv * test_e4m3_to_float(av);
            }
        }
        for (int i = 0; i < Mloc; ++i) acc[i] += raw[i] * asf[i] * wsf;
    }
    for (int i = 0; i < Mloc; ++i) {
        out[(size_t)(mbase + i) * N + n] = __float2bfloat16_rn(acc[i]);
    }
}

float host_bf16(__nv_bfloat16 v) {
    uint16_t b;
    std::memcpy(&b, &v, 2);
    uint32_t u = uint32_t(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

} // namespace

namespace aldrise_dsv41 {

struct Tp3RdmaComm::Impl {};

Tp3RdmaComm::Tp3RdmaComm() : impl_(nullptr), rank_(0), sim_(true) {}
Tp3RdmaComm::~Tp3RdmaComm() {}

cudaError_t Tp3RdmaComm::allreduce_bf16(const __nv_bfloat16* src, __nv_bfloat16* dst,
                                        int count_elems, cudaStream_t s) {
    if (src == dst) return cudaSuccess;
    return cudaMemcpyAsync(dst, src, size_t(count_elems) * sizeof(__nv_bfloat16),
                           cudaMemcpyDeviceToDevice, s);
}

struct Fp8GemmWorkspace::Impl {
    int max_rows = 0;
    int max_k = 0;
    uint8_t* x_fp8 = nullptr;
    uint8_t* x_sc = nullptr;
};

Fp8GemmWorkspace::Fp8GemmWorkspace() : impl_(new Impl()) {}
Fp8GemmWorkspace::~Fp8GemmWorkspace() {
    if (impl_) {
        shutdown();
        delete impl_;
        impl_ = nullptr;
    }
}

cudaError_t Fp8GemmWorkspace::init(int max_rows, int max_k, int max_n) {
    (void)max_n;
    if (!impl_) impl_ = new Impl();
    shutdown();
    impl_->max_rows = max_rows;
    impl_->max_k = max_k;
    size_t b1 = size_t(max_rows) * size_t(max_k);
    size_t b2 = size_t(max_rows) * size_t(max_k / 32);
    cudaError_t e = cudaMalloc(reinterpret_cast<void**>(&impl_->x_fp8), b1);
    if (e != cudaSuccess) return e;
    e = cudaMalloc(reinterpret_cast<void**>(&impl_->x_sc), b2);
    if (e != cudaSuccess) { cudaFree(impl_->x_fp8); impl_->x_fp8 = nullptr; return e; }
    bytes_ = b1 + b2;
    return cudaSuccess;
}

void Fp8GemmWorkspace::shutdown() {
    if (!impl_) return;
    if (impl_->x_fp8) { cudaFree(impl_->x_fp8); impl_->x_fp8 = nullptr; }
    if (impl_->x_sc) { cudaFree(impl_->x_sc); impl_->x_sc = nullptr; }
    bytes_ = 0;
}

cudaError_t Fp8GemmWorkspace::gemm_bf16_out(const __nv_bfloat16* x, const Fp8Block32Mat& w,
                                            __nv_bfloat16* y, int M, cudaStream_t s) {
    if (g_skip_gemm) return cudaSuccess;
    if (!impl_ || !impl_->x_fp8) return cudaErrorNotReady;
    if (M <= 0) return cudaSuccess;
    int K = w.cols;
    int N = w.rows;
    int nb = K / 32;
    test_quant_act_kernel<<<M * nb, 32, 0, s>>>(x, impl_->x_fp8, impl_->x_sc, M, K);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return e;
    dim3 grid((N + 255) / 256, (M + 23) / 24);
    test_gemm_kernel<<<grid, 256, 0, s>>>(impl_->x_fp8, impl_->x_sc, w.weight, w.scale,
                                         M, N, K, y);
    return cudaGetLastError();
}

} // namespace aldrise_dsv41

int main(int argc, char** argv) {
    const char* env_eng = std::getenv("ALDRISE_ENGRAM_DIR");
    const char* engram_dir = (argc > 1) ? argv[1] : (env_eng ? env_eng : "./engram");
    const char* tokmap_path = (argc > 2) ? argv[2] : "assets/engram_tokmap.bin";
    cudaError_t ce = cudaSetDevice(0);
    if (ce != cudaSuccess) { std::fprintf(stderr, "cudaSetDevice: %s\n", cudaGetErrorString(ce)); return 1; }
    const int K = ENGRAM_FLAT_DIM;
    const int N = ENGRAM_WKV_OUT;
    const int maxM = MAX_PREFILL_CHUNK;
    const int Mt = 2048;

    cudaStream_t s;
    if (cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) != cudaSuccess) return 1;

    Fp8GemmWorkspace fp8_ws;
    if (fp8_ws.init(maxM, K, N) != cudaSuccess) { std::fprintf(stderr, "fp8_ws.init failed\n"); return 1; }
    Tp3RdmaComm comm;

    uint8_t *w_fp8 = nullptr, *w_sc = nullptr;
    __nv_bfloat16 *q_w = nullptr, *k_w = nullptr;
    size_t wn = size_t(N) * size_t(K);
    size_t sn = size_t((N + 31) / 32) * size_t(K / 32);
    if (cudaMalloc(reinterpret_cast<void**>(&w_fp8), wn) != cudaSuccess) return 1;
    if (cudaMalloc(reinterpret_cast<void**>(&w_sc), sn) != cudaSuccess) return 1;
    if (cudaMalloc(reinterpret_cast<void**>(&q_w), size_t(4) * HIDDEN_DIM * sizeof(__nv_bfloat16)) != cudaSuccess) return 1;
    if (cudaMalloc(reinterpret_cast<void**>(&k_w), size_t(4) * HIDDEN_DIM * sizeof(__nv_bfloat16)) != cudaSuccess) return 1;
    {
        test_fill_fp8_kernel<<<(unsigned((wn + 255) / 256)), 256, 0, s>>>(w_fp8, wn, 11u);
        test_fill_scale_kernel<<<(unsigned((sn + 255) / 256)), 256, 0, s>>>(w_sc, sn, 17u);
        test_fill_wbf16_kernel<<<unsigned((4 * HIDDEN_DIM + 255) / 256), 256, 0, s>>>(q_w, size_t(4) * HIDDEN_DIM, 23u, 1.0f, 0.25f);
        test_fill_wbf16_kernel<<<unsigned((4 * HIDDEN_DIM + 255) / 256), 256, 0, s>>>(k_w, size_t(4) * HIDDEN_DIM, 29u, 1.0f, 0.25f);
        cudaStreamSynchronize(s);
    }
    LayerEngramWeights weights;
    weights.active = true;
    weights.slot = 0;
    weights.wkv.weight = w_fp8;
    weights.wkv.scale = w_sc;
    weights.wkv.rows = N;
    weights.wkv.cols = K;
    weights.q_weight = q_w;
    weights.k_weight = k_w;

    __nv_bfloat16* h_time = nullptr;
    size_t h_time_n = size_t(Mt) * 4 * HIDDEN_DIM;
    if (cudaMalloc(reinterpret_cast<void**>(&h_time), h_time_n * sizeof(__nv_bfloat16)) != cudaSuccess) return 1;
    test_fill_h_kernel<<<unsigned((h_time_n + 255) / 256), 256, 0, s>>>(h_time, h_time_n, 101u, 0.5f);
    cudaStreamSynchronize(s);

    std::vector<int32_t> tokens(Mt);
    for (int i = 0; i < Mt; ++i) {
        tokens[i] = int32_t((uint64_t(i + 1) * 2654435761ULL + 12345ULL) % uint64_t(VOCAB_SIZE));
    }

    bool all_ok = true;
    g_skip_gemm = true;
    {
        EngramTp3Runtime rt;
        if (!rt.init(0, engram_dir, tokmap_path, 4096, 1536)) {
            std::fprintf(stderr, "EngramTp3Runtime init failed\n");
            return 1;
        }
        std::printf("allocated_bytes=%zu\n", rt.allocated_bytes());
        std::vector<int32_t> warm(8);
        for (int i = 0; i < 8; ++i) warm[i] = tokens[i];
        cudaError_t e = rt.prefill_record_tokens(warm.data(), 0, 8, s);
        if (e == cudaSuccess) e = rt.forward_engram_prefill(0, weights, fp8_ws, comm, 0, 8, h_time, s);
        if (e != cudaSuccess) { std::fprintf(stderr, "warmup failed: %s\n", cudaGetErrorString(e)); return 1; }
        cudaStreamSynchronize(s);
        for (int slot = 0; slot < 2; ++slot) {
            for (int pass = 0; pass < 2; ++pass) {
                rt.reset();
                e = rt.prefill_record_tokens(tokens.data(), 0, Mt, s);
                if (e != cudaSuccess) { std::fprintf(stderr, "record failed: %s\n", cudaGetErrorString(e)); return 1; }
                cudaStreamSynchronize(s);
                auto t0 = std::chrono::steady_clock::now();
                e = rt.forward_engram_prefill(slot, weights, fp8_ws, comm, 0, Mt, h_time, s);
                if (e != cudaSuccess) { std::fprintf(stderr, "prefill failed: %s\n", cudaGetErrorString(e)); return 1; }
                cudaStreamSynchronize(s);
                auto t1 = std::chrono::steady_clock::now();
                double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                if (pass == 0) std::printf("disk_cold_prefill_M2048_slot%d_ms=%.3f\n", slot, ms);
                else std::printf("cold_prefill_M2048_slot%d_ms=%.3f\n", slot, ms);
                if (pass == 1 && !(ms < 40.0)) all_ok = false;
            }
        }
        rt.shutdown();
    }
    g_skip_gemm = false;

    for (int slot = 0; slot < 2; ++slot) {
        EngramTp3Runtime rc;
        if (!rc.init(0, engram_dir, tokmap_path, 4096, 1536)) {
            std::fprintf(stderr, "correctness runtime init failed slot %d\n", slot);
            return 1;
        }
        const int prompt_n = 64;
        const int Mg = 24;
        std::vector<int32_t> prompt(prompt_n), prov(Mg);
        for (int i = 0; i < prompt_n; ++i) {
            prompt[i] = int32_t((uint64_t(i + 3) * 2654435761ULL + uint64_t(slot + 1) * 99991ULL) % uint64_t(VOCAB_SIZE));
        }
        for (int i = 0; i < Mg; ++i) {
            prov[i] = int32_t((uint64_t(i + 7) * 2246822519ULL + uint64_t(slot + 5) * 77773ULL) % uint64_t(VOCAB_SIZE));
        }
        cudaError_t e = rc.prefill_record_tokens(prompt.data(), 0, prompt_n, s);
        if (e != cudaSuccess) { std::fprintf(stderr, "prompt record failed\n"); return 1; }
        cudaStreamSynchronize(s);

        size_t hn = size_t(Mg) * 4 * HIDDEN_DIM;
        __nv_bfloat16 *h_graph = nullptr, *h_ref = nullptr, *h_init = nullptr;
        if (cudaMalloc(reinterpret_cast<void**>(&h_graph), hn * 2) != cudaSuccess) return 1;
        if (cudaMalloc(reinterpret_cast<void**>(&h_ref), hn * 2) != cudaSuccess) return 1;
        if (cudaMalloc(reinterpret_cast<void**>(&h_init), hn * 2) != cudaSuccess) return 1;
        test_fill_h_kernel<<<unsigned((hn + 255) / 256), 256, 0, s>>>(h_graph, hn, 301u + uint32_t(slot), 0.5f);
        test_fill_h_kernel<<<unsigned((hn + 255) / 256), 256, 0, s>>>(h_ref, hn, 301u + uint32_t(slot), 0.5f);
        test_fill_h_kernel<<<unsigned((hn + 255) / 256), 256, 0, s>>>(h_init, hn, 301u + uint32_t(slot), 0.5f);
        cudaStreamSynchronize(s);

        DeviceStepState hs;
        std::memset(&hs, 0, sizeof(hs));
        hs.start_pos = prompt_n;
        hs.rows = Mg;
        for (int i = 0; i < Mg; ++i) {
            hs.tokens[i] = prov[i];
            hs.positions[i] = prompt_n + i;
            hs.parent[i] = (i == 0) ? -1 : (i - 1);
            hs.anc_mask[i] = (uint32_t(1) << (i + 1)) - 1u;
        }
        DeviceStepState* d_step = nullptr;
        if (cudaMalloc(reinterpret_cast<void**>(&d_step), sizeof(DeviceStepState)) != cudaSuccess) return 1;
        cudaMemcpyAsync(d_step, &hs, sizeof(DeviceStepState), cudaMemcpyHostToDevice, s);
        cudaStreamSynchronize(s);

        if (!rc.prepare_step_patch(prov.data(), prompt_n, Mg, s)) {
            std::fprintf(stderr, "prepare_step_patch failed slot %d\n", slot);
            return 1;
        }
        cudaStreamSynchronize(s);

        LayerEngramWeights wslot = weights;
        wslot.slot = slot;

        cudaGraph_t graph = nullptr;
        cudaGraphExec_t graph_exec = nullptr;
        e = cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal);
        if (e != cudaSuccess) { std::fprintf(stderr, "begin capture: %s\n", cudaGetErrorString(e)); return 1; }
        e = rc.forward_engram_graph(slot, wslot, fp8_ws, comm, d_step, Mg, h_graph, s);
        cudaGraph_t captured = nullptr;
        cudaError_t ce2 = cudaStreamEndCapture(s, &captured);
        if (e != cudaSuccess || ce2 != cudaSuccess || !captured) {
            std::fprintf(stderr, "graph capture failed slot %d: %s / %s\n", slot, cudaGetErrorString(e), cudaGetErrorString(ce2));
            return 1;
        }
        graph = captured;
        e = cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0);
        if (e != cudaSuccess) { std::fprintf(stderr, "instantiate: %s\n", cudaGetErrorString(e)); return 1; }
        e = cudaGraphLaunch(graph_exec, s);
        if (e != cudaSuccess) { std::fprintf(stderr, "launch: %s\n", cudaGetErrorString(e)); return 1; }
        e = cudaStreamSynchronize(s);
        if (e != cudaSuccess) { std::fprintf(stderr, "graph sync: %s\n", cudaGetErrorString(e)); return 1; }
        std::vector<__nv_bfloat16> hg(hn), hr(hn), hf(hn), hi(hn);
        cudaMemcpy(hg.data(), h_graph, hn * 2, cudaMemcpyDeviceToHost);

        test_fill_h_kernel<<<unsigned((hn + 255) / 256), 256, 0, s>>>(h_graph, hn, 301u + uint32_t(slot), 0.5f);
        cudaStreamSynchronize(s);
        if (!rc.prepare_step_patch(prov.data(), prompt_n, Mg, s)) {
            std::fprintf(stderr, "prepare replay failed slot %d\n", slot);
            return 1;
        }
        cudaStreamSynchronize(s);
        e = cudaGraphLaunch(graph_exec, s);
        if (e != cudaSuccess) { std::fprintf(stderr, "replay launch: %s\n", cudaGetErrorString(e)); return 1; }
        cudaStreamSynchronize(s);

        e = rc.prefill_record_tokens(prov.data(), prompt_n, Mg, s);
        if (e != cudaSuccess) { std::fprintf(stderr, "prov record failed\n"); return 1; }
        e = rc.forward_engram_prefill(slot, wslot, fp8_ws, comm, prompt_n, Mg, h_ref, s);
        if (e != cudaSuccess) { std::fprintf(stderr, "ref prefill failed: %s\n", cudaGetErrorString(e)); return 1; }
        cudaStreamSynchronize(s);

        cudaMemcpy(hr.data(), h_graph, hn * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(hf.data(), h_ref, hn * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(hi.data(), h_init, hn * 2, cudaMemcpyDeviceToHost);
        float max_diff = 0.0f, max_replay = 0.0f, max_change = 0.0f;
        for (size_t i = 0; i < hn; ++i) {
            float fg = host_bf16(hg[i]);
            float fr = host_bf16(hr[i]);
            float ff = host_bf16(hf[i]);
            float fi = host_bf16(hi[i]);
            max_diff = std::max(max_diff, std::fabs(fg - ff));
            max_replay = std::max(max_replay, std::fabs(fr - ff));
            max_change = std::max(max_change, std::fabs(ff - fi));
        }
        std::printf("slot=%d max_diff_graph_vs_prefill=%.8g max_diff_replay=%.8g max_h_change=%.8g\n",
                    slot, max_diff, max_replay, max_change);
        if (!(max_diff < 1e-3f) || !(max_replay < 1e-3f)) all_ok = false;
        if (!(max_change > 0.0f)) all_ok = false;

        cudaGraphExecDestroy(graph_exec);
        cudaGraphDestroy(graph);
        cudaFree(d_step);
        cudaFree(h_graph);
        cudaFree(h_ref);
        cudaFree(h_init);
        rc.shutdown();
    }

    cudaFree(h_time);
    cudaFree(w_fp8);
    cudaFree(w_sc);
    cudaFree(q_w);
    cudaFree(k_w);
    cudaStreamDestroy(s);
    std::printf("RESULT: %s\n", all_ok ? "PASS" : "FAIL");
    return all_ok ? 0 : 1;
}
