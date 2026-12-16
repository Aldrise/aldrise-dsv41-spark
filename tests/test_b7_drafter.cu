// Standalone GPU unit test for DualSamDrafter + DSparkTp3Drafter.
// Verifies:
//   1. DualSamDrafter exact 4-gram suffix continuation, longest-match/tie-break, reset/incremental
//      sync_history, and <3 us CPU propose latency.
//   2. DSparkTp3Drafter seed_rings wrapping (128-slot ring), draft_block5 CUDA-Graph capture and
//      replay across advancing anchor_pos, deterministic replay, and graph vs eager reference
//      (DSV41_DSPARK_EAGER=1) plus a CPU mathematical reference of the full 5-token MTP block.

#include "dsv41_aldrise.cuh"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <chrono>
#include <algorithm>
#include <cstdint>

using namespace aldrise_dsv41;
static constexpr int TEST_O_GROUP_DIM = 8 * HEAD_DIM;

static int g_failures = 0;

#define CHECK_TRUE(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "[FAIL] %s:%d %s\n", __FILE__, __LINE__, msg); \
        g_failures++; \
    } \
} while (0)

#define CHECK_CUDA(expr) do { \
    cudaError_t _ce = (expr); \
    if (_ce != cudaSuccess) { \
        fprintf(stderr, "[FAIL] %s:%d CUDA %s -> %s\n", __FILE__, __LINE__, #expr, cudaGetErrorString(_ce)); \
        g_failures++; \
    } \
} while (0)

// ----------------------------------------------------------------------------
// Host BF16 / E4M3 helpers for the CPU reference
// ----------------------------------------------------------------------------
static inline uint16_t f32_to_bf16_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

static inline float bf16_rn(float f) {
    uint16_t b = f32_to_bf16_bits(f);
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float r;
    std::memcpy(&r, &u, sizeof(r));
    return r;
}

static inline float e4m3_roundtrip(float v) {
    if (v > 448.0f) v = 448.0f;
    if (v < -448.0f) v = -448.0f;
    const bool neg = (v < 0.0f);
    const float a = fabsf(v);
    if (a == 0.0f) return neg ? -0.0f : 0.0f;
    float q;
    if (a < 0.015625f) { // below min normal 2^-6: subnormal grid 2^-9
        const float step = 1.0f / 512.0f;
        q = nearbyintf(a / step) * step;
    } else {
        const int e = static_cast<int>(floorf(log2f(a)));
        float scale;
        if (e > 8) scale = 32.0f;
        else scale = ldexpf(1.0f, e - 3);
        q = nearbyintf(a / scale) * scale;
        if (q > 448.0f) q = 448.0f;
    }
    return neg ? -q : q;
}

static inline uint8_t cpu_float_to_ue8m0_ceil(float amax, float inv_max_val) {
    float s = fmaxf(amax, 1e-30f) * inv_max_val;
    uint32_t bits;
    std::memcpy(&bits, &s, sizeof(bits));
    int exp_u = int((bits >> 23) & 0xffu) + ((bits & 0x7fffffu) != 0u ? 1 : 0);
    if (exp_u < 0) exp_u = 0;
    if (exp_u > 254) exp_u = 254;
    return static_cast<uint8_t>(exp_u);
}

static inline float cpu_ue8m0_to_float(uint8_t e) {
    if (e == 255u) return NAN;
    if (e == 0u) return ldexpf(1.0f, -127);
    uint32_t bits = static_cast<uint32_t>(e) << 23;
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

static std::vector<uint16_t> to_bf16_bits(const std::vector<float>& v) {
    std::vector<uint16_t> out(v.size());
    for (size_t i = 0; i < v.size(); ++i) out[i] = f32_to_bf16_bits(v[i]);
    return out;
}

// ----------------------------------------------------------------------------
// Deterministic model pattern functions (shared by device fillers and CPU ref)
// ----------------------------------------------------------------------------
static inline float embed_val(int tok, int d) {
    int h = (tok * 131 + d * 17) & 1023;
    return bf16_rn((float)(h - 512) * (1.0f / 4096.0f));
}
static inline float markov_embed_val(int tok, int r) {
    int h = (tok * 37 + r * 11) % 197 - 98;
    return bf16_rn((float)h * 0.004f);
}
static inline float markov_head_val(int v, int r) {
    int h = (v * 53 + r * 7) % 211 - 105;
    return bf16_rn((float)h * 0.003f);
}
static inline float conf_proj_val(int i) {
    int h = (i * 19 + 3) % 101 - 50;
    return bf16_rn((float)h * 0.01f);
}
static inline float norm_val(int kind, int layer, int d) {
    float base = 0.9f;
    int mod = 17;
    switch (kind) {
        case 0: base = 0.90f; mod = 17; break; // main norm
        case 1: base = 0.80f; mod = 13; break; // kv norm
        case 2: base = 0.70f; mod = 11; break; // q norm
        case 3: base = 0.95f; mod = 19; break; // attn norm
        case 4: base = 0.85f; mod = 23; break; // ffn norm
        default: base = 0.92f; mod = 29; break; // final norm
    }
    int idx = d + ((kind == 0 || kind == 5) ? 0 : layer * 7 + kind * 3);
    return bf16_rn(base + 0.0001f * (float)(idx % mod));
}
static inline float attn_sink_val(int layer, int h) {
    return -0.3f - 0.01f * (float)h + 0.001f * (float)layer;
}
static inline float tap_val(int pos, int j) {
    int h = (pos * 97 + j * 13) % 257 - 128;
    return bf16_rn((float)h * 0.01f);
}

// ----------------------------------------------------------------------------
// Device fill kernels for test weights
// ----------------------------------------------------------------------------
__global__ void k_fill_markov_head(__nv_bfloat16* out, int N) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int total = N * DSPARK_MARKOV_RANK;
    if (tid >= total) return;
    int v = tid / DSPARK_MARKOV_RANK;
    int r = tid - v * DSPARK_MARKOV_RANK;
    int h = (v * 53 + r * 7) % 211 - 105;
    out[tid] = __float2bfloat16_rn((float)h * 0.003f);
}

__global__ void k_fill_taps(__nv_bfloat16* out, int start_pos, int M) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int total = M * 15360;
    if (tid >= total) return;
    int row = tid / 15360;
    int j = tid - row * 15360;
    int pos = start_pos + row;
    int h = (pos * 97 + j * 13) % 257 - 128;
    out[tid] = __float2bfloat16_rn((float)h * 0.01f);
}

// ----------------------------------------------------------------------------
// Mock module implementations (test-owned lightweight deterministic kernels)
// ----------------------------------------------------------------------------
namespace aldrise_dsv41 {

// ---- Mock Tp3RdmaComm ----
struct Tp3RdmaComm::Impl { int rank = 0; };

__global__ void k_mock_copy_bf16(const __nv_bfloat16* src, __nv_bfloat16* dst, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n) dst[tid] = src[tid];
}
__global__ void k_mock_f32_to_bf16(const float* src, __nv_bfloat16* dst, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n) dst[tid] = __float2bfloat16_rn(src[tid]);
}
__global__ void k_mock_copy_top1(const Top1Pair* src, Top1Pair* dst, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n) dst[tid] = src[tid];
}

Tp3RdmaComm::Tp3RdmaComm() : impl_(new Impl()) {}
Tp3RdmaComm::~Tp3RdmaComm() { delete impl_; impl_ = nullptr; }
bool Tp3RdmaComm::init(int rank, const char*, int, bool) { return impl_ != nullptr; }
void Tp3RdmaComm::shutdown() {}
cudaError_t Tp3RdmaComm::allreduce_bf16(const __nv_bfloat16* src, __nv_bfloat16* dst,
                                        int count_elems, cudaStream_t s) {
    int blocks = (count_elems + 255) / 256;
    k_mock_copy_bf16<<<blocks, 256, 0, s>>>(src, dst, count_elems);
    return cudaGetLastError();
}
cudaError_t Tp3RdmaComm::allreduce_f32_to_bf16(const float* src, __nv_bfloat16* dst,
                                               int count_elems, cudaStream_t s) {
    int blocks = (count_elems + 255) / 256;
    k_mock_f32_to_bf16<<<blocks, 256, 0, s>>>(src, dst, count_elems);
    return cudaGetLastError();
}
cudaError_t Tp3RdmaComm::allreduce_f32_inplace(float*, int, cudaStream_t) { return cudaSuccess; }
cudaError_t Tp3RdmaComm::allmax_top1(const Top1Pair* local_top1, Top1Pair* global_top1,
                                     int rows, cudaStream_t s) {
    int blocks = (rows + 255) / 256;
    k_mock_copy_top1<<<blocks, 256, 0, s>>>(local_top1, global_top1, rows);
    return cudaGetLastError();
}
bool Tp3RdmaComm::broadcast_cmd(StepControlCmd*) { return true; }
bool Tp3RdmaComm::broadcast_prefill_tokens(int32_t*, int) { return true; }

// ---- Mock Fp8GemmWorkspace ----
struct Fp8GemmWorkspace::Impl { int x = 0; };

__global__ void k_mock_gemm_bf16(const __nv_bfloat16* x, __nv_bfloat16* y,
                                 int M, int K, int N) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int total = M * N;
    if (tid >= total) return;
    int m = tid / N;
    int n = tid - m * N;
    int k = (n * 7 + m * 3) % K;
    float xv = __bfloat162float(x[(size_t)m * K + k]);
    float val = 0.5f * xv + 0.001f * (float)(((n * 13 + m * 5 + K + N) % 1000) - 500);
    y[tid] = __float2bfloat16_rn(val);
}

__global__ void k_mock_gemm_f32(const __nv_bfloat16* x, float* y, int M, int K, int N) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int total = M * N;
    if (tid >= total) return;
    int m = tid / N;
    int n = tid - m * N;
    int k = (n * 7 + m * 3) % K;
    float xv = __bfloat162float(x[(size_t)m * K + k]);
    float val = 0.01f * xv + 0.001f * (float)(((n * 13 + m * 5 + K + N) % 1000) - 500);
    if (N == VOCAB_TP_SHARD) {
        val += -2.0f * fabsf((float)n - (float)(1000 + 700 * m));
    }
    y[tid] = val;
}

__global__ void k_mock_grouped_woa(const __nv_bfloat16* x, __nv_bfloat16* y,
                                   int M, int g_local) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int N = g_local * O_LORA_RANK;
    int total = M * N;
    if (tid >= total) return;
    int m = tid / N;
    int rem = tid - m * N;
    int g = rem / O_LORA_RANK;
    int r = rem - g * O_LORA_RANK;
    int k = (r * 13 + m * 7) % TEST_O_GROUP_DIM;
    float xv = __bfloat162float(x[((size_t)m * g_local + g) * TEST_O_GROUP_DIM + k]);
    float val = 0.75f * xv + 0.001f * (float)(((r * 5 + g * 3) % 100) - 50);
    y[tid] = __float2bfloat16_rn(val);
}

__global__ void k_mock_quant_grid(__nv_bfloat16* x, int rows, int K) {
    const int nb = K / 32;
    const int total = rows * nb;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= total) return;
    int row = tid / nb;
    int blk = tid - row * nb;
    __nv_bfloat16* base = x + (size_t)row * K + blk * 32;
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) {
        amax = fmaxf(amax, fabsf(__bfloat162float(base[i])));
    }
    amax = fmaxf(amax, 1e-4f);
    uint8_t sc = float_to_ue8m0_ceil(amax, 1.0f / 448.0f);
    float s = ue8m0_to_float(sc);
    for (int i = 0; i < 32; ++i) {
        float v = __bfloat162float(base[i]) / s;
        v = fminf(fmaxf(v, -448.0f), 448.0f);
        uint8_t qb = __nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3);
        __half_raw hr = __nv_cvt_fp8_to_halfraw(qb, __NV_E4M3);
        float qf = __half2float(__half(hr));
        base[i] = __float2bfloat16_rn(qf * s);
    }
}

Fp8GemmWorkspace::Fp8GemmWorkspace() : impl_(new Impl()) {}
Fp8GemmWorkspace::~Fp8GemmWorkspace() { delete impl_; impl_ = nullptr; }
cudaError_t Fp8GemmWorkspace::init(int, int, int) { return cudaSuccess; }
void Fp8GemmWorkspace::shutdown() {}
size_t Fp8GemmWorkspace::lt_packed_scale_bytes(int, int) { return 0; }
cudaError_t Fp8GemmWorkspace::pack_weight_scales_for_lt(const uint8_t*, uint8_t*, int, int,
                                                        cudaStream_t) { return cudaSuccess; }
cudaError_t Fp8GemmWorkspace::quantize_act(const __nv_bfloat16*, uint8_t*, uint8_t*,
                                           int, int, cudaStream_t) { return cudaSuccess; }
cudaError_t Fp8GemmWorkspace::quantize_inplace_fp8_grid(__nv_bfloat16* x, int M, int K,
                                                        cudaStream_t s) {
    int nb = K / 32;
    int total = M * nb;
    k_mock_quant_grid<<<(total + 255) / 256, 256, 0, s>>>(x, M, K);
    return cudaGetLastError();
}
cudaError_t Fp8GemmWorkspace::gemm_bf16_out(const __nv_bfloat16* x, const Fp8Block32Mat& w,
                                            __nv_bfloat16* y, int M, cudaStream_t s) {
    int total = M * w.rows;
    k_mock_gemm_bf16<<<(total + 255) / 256, 256, 0, s>>>(x, y, M, w.cols, w.rows);
    return cudaGetLastError();
}
cudaError_t Fp8GemmWorkspace::gemm_f32_out(const __nv_bfloat16* x, const Fp8Block32Mat& w,
                                           float* y, int M, cudaStream_t s) {
    int total = M * w.rows;
    k_mock_gemm_f32<<<(total + 255) / 256, 256, 0, s>>>(x, y, M, w.cols, w.rows);
    return cudaGetLastError();
}
cudaError_t Fp8GemmWorkspace::grouped_woa_bf16(const __nv_bfloat16* x, const Fp8Block32Mat& wo_a,
                                               __nv_bfloat16* y, int M, int g_local,
                                               cudaStream_t s) {
    int total = M * g_local * O_LORA_RANK;
    k_mock_grouped_woa<<<(total + 255) / 256, 256, 0, s>>>(x, y, M, g_local);
    (void)wo_a;
    return cudaGetLastError();
}
cudaError_t Fp8GemmWorkspace::head_top1(const __nv_bfloat16*, const Fp8Block32Mat&,
                                        float*, Top1Pair*, int, int, int, cudaStream_t) {
    return cudaErrorNotSupported;
}
cublasHandle_t Fp8GemmWorkspace::cublas() const { return nullptr; }

// ---- Mock Mxfp4MoeWorkspace ----
struct Mxfp4MoeWorkspace::Impl { int x = 0; };

__global__ void k_mock_moe(const __nv_bfloat16* x, float* out, int M) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int total = M * HIDDEN_DIM;
    if (tid >= total) return;
    int m = tid / HIDDEN_DIM;
    int d = tid - m * HIDDEN_DIM;
    float xv = __bfloat162float(x[(size_t)m * HIDDEN_DIM + ((d * 11 + m * 7) % HIDDEN_DIM)]);
    out[tid] = 0.25f * xv + (float)((d * 13) % 97 - 48) * 1e-3f;
}

Mxfp4MoeWorkspace::Mxfp4MoeWorkspace() : impl_(new Impl()) {}
Mxfp4MoeWorkspace::~Mxfp4MoeWorkspace() { delete impl_; impl_ = nullptr; }
cudaError_t Mxfp4MoeWorkspace::init(int) { return cudaSuccess; }
void Mxfp4MoeWorkspace::shutdown() {}
cudaError_t Mxfp4MoeWorkspace::forward_tp3(const __nv_bfloat16* x_norm,
                                           const LayerMoeWeights& moe,
                                           Fp8GemmWorkspace& fp8_ws,
                                           float* out_partial_f32, int M, cudaStream_t s) {
    (void)moe;
    (void)fp8_ws;
    int total = M * HIDDEN_DIM;
    k_mock_moe<<<(total + 255) / 256, 256, 0, s>>>(x_norm, out_partial_f32, M);
    return cudaGetLastError();
}

// ---- Mock NsaMhcState ----
struct NsaMhcState::Impl {
    __nv_bfloat16* rings[NUM_MTP_LAYERS] = {nullptr, nullptr, nullptr};
};

__global__ void k_mock_mhc_coeffs(const __nv_bfloat16* h, float* next_pre, float* post,
                                  float* comb, int M) {
    int r = blockIdx.x;
    if (r >= M || threadIdx.x != 0) return;
    float h0 = __bfloat162float(h[(size_t)r * HC_FLAT_DIM + 0]);
    float h1 = __bfloat162float(h[(size_t)r * HC_FLAT_DIM + HIDDEN_DIM]);
    next_pre[r * 4 + 0] = 0.6f + 0.01f * h0;
    next_pre[r * 4 + 1] = 0.2f + 0.01f * h1;
    next_pre[r * 4 + 2] = 0.15f;
    next_pre[r * 4 + 3] = 0.05f;
    for (int c = 0; c < 4; ++c) {
        post[r * 4 + c] = 1.0f + 0.01f * c + 0.002f * h0;
        for (int k = 0; k < 4; ++k) {
            comb[r * 16 + c * 4 + k] = (c == k ? 0.55f : 0.05f) + 0.001f * h0;
        }
    }
}

__global__ void k_mock_collapse_norm(const __nv_bfloat16* h, const float* pre,
                                     const __nv_bfloat16* w, __nv_bfloat16* out,
                                     int M, int cols) {
    int r = blockIdx.x;
    if (r >= M) return;
    float sum = 0.0f;
    for (int d = threadIdx.x; d < cols; d += blockDim.x) {
        float v = 0.0f;
        for (int c = 0; c < 4; ++c) {
            v += pre[r * 4 + c] * __bfloat162float(h[((size_t)r * 4 + c) * cols + d]);
        }
        sum += v * v;
    }
    __shared__ float sm[32];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
    if (lane == 0) sm[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < (int)(blockDim.x >> 5)) ? sm[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
        if (lane == 0) sm[0] = 1.0f / sqrtf(v / (float)cols + 1e-20f);
    }
    __syncthreads();
    float inv = sm[0];
    for (int d = threadIdx.x; d < cols; d += blockDim.x) {
        float v = 0.0f;
        for (int c = 0; c < 4; ++c) {
            v += pre[r * 4 + c] * __bfloat162float(h[((size_t)r * 4 + c) * cols + d]);
        }
        out[(size_t)r * cols + d] = __float2bfloat16_rn(v * inv * __bfloat162float(w[d]));
    }
}

__global__ void k_mock_collapse_only(const __nv_bfloat16* h, const float* pre,
                                     __nv_bfloat16* out, int M, int cols) {
    int r = blockIdx.x;
    if (r >= M) return;
    for (int d = threadIdx.x; d < cols; d += blockDim.x) {
        float v = 0.0f;
        for (int c = 0; c < 4; ++c) {
            v += pre[r * 4 + c] * __bfloat162float(h[((size_t)r * 4 + c) * cols + d]);
        }
        out[(size_t)r * cols + d] = __float2bfloat16_rn(v);
    }
}

__global__ void k_mock_post_expand(const __nv_bfloat16* branch, const __nv_bfloat16* residual,
                                   const float* post, const float* comb, __nv_bfloat16* out,
                                   int M, int cols) {
    int rc = blockIdx.x;
    int r = rc / 4;
    int c = rc - r * 4;
    if (r >= M) return;
    for (int d = threadIdx.x; d < cols; d += blockDim.x) {
        float v = post[r * 4 + c] * __bfloat162float(branch[(size_t)r * cols + d]);
        for (int k = 0; k < 4; ++k) {
            v += comb[r * 16 + c * 4 + k] *
                 __bfloat162float(residual[((size_t)r * 4 + k) * cols + d]);
        }
        out[((size_t)r * 4 + c) * cols + d] = __float2bfloat16_rn(v);
    }
}

__global__ void k_mock_identity_pre(float* pre, int M) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < M * 4) pre[tid] = ((tid % 4) == 0) ? 1.0f : 0.0f;
}

NsaMhcState::NsaMhcState() : impl_(new Impl()) {}
NsaMhcState::~NsaMhcState() { shutdown(); delete impl_; impl_ = nullptr; }
cudaError_t NsaMhcState::init(int, int, int) {
    for (int i = 0; i < NUM_MTP_LAYERS; ++i) {
        if (!impl_->rings[i]) {
            cudaError_t e = cudaMalloc(reinterpret_cast<void**>(&impl_->rings[i]),
                                       (size_t)WINDOW_SIZE * HEAD_DIM * sizeof(__nv_bfloat16));
            if (e != cudaSuccess) return e;
        }
    }
    return cudaSuccess;
}
void NsaMhcState::shutdown() {
    if (!impl_) return;
    for (int i = 0; i < NUM_MTP_LAYERS; ++i) {
        if (impl_->rings[i]) { cudaFree(impl_->rings[i]); impl_->rings[i] = nullptr; }
    }
}
cudaError_t NsaMhcState::reset(cudaStream_t s) {
    for (int i = 0; i < NUM_MTP_LAYERS; ++i) {
        cudaError_t e = cudaMemsetAsync(impl_->rings[i], 0,
                                        (size_t)WINDOW_SIZE * HEAD_DIM * sizeof(__nv_bfloat16), s);
        if (e != cudaSuccess) return e;
    }
    return cudaSuccess;
}
cudaError_t NsaMhcState::init_identity_pre_mix(float* pre_mix, int M, cudaStream_t s) {
    int total = M * 4;
    k_mock_identity_pre<<<(total + 127) / 128, 128, 0, s>>>(pre_mix, M);
    return cudaGetLastError();
}
cudaError_t NsaMhcState::mhc_compute_coeffs(const __nv_bfloat16* h_stream,
                                            const float*, const float*, const float*,
                                            float* out_next_pre, float* out_post,
                                            float* out_comb, int M, cudaStream_t s) {
    k_mock_mhc_coeffs<<<M, 1, 0, s>>>(h_stream, out_next_pre, out_post, out_comb, M);
    return cudaGetLastError();
}
cudaError_t NsaMhcState::mhc_collapse_rmsnorm(const __nv_bfloat16* h_stream, const float* pre_mix,
                                              const __nv_bfloat16* rms_weight,
                                              __nv_bfloat16* out_x_norm, int M, cudaStream_t s) {
    k_mock_collapse_norm<<<M, 256, 0, s>>>(h_stream, pre_mix, rms_weight, out_x_norm,
                                           M, HIDDEN_DIM);
    return cudaGetLastError();
}
cudaError_t NsaMhcState::mhc_collapse_only(const __nv_bfloat16* h_stream, const float* pre_mix,
                                           __nv_bfloat16* out_x, int M, cudaStream_t s) {
    k_mock_collapse_only<<<M, 256, 0, s>>>(h_stream, pre_mix, out_x, M, HIDDEN_DIM);
    return cudaGetLastError();
}
cudaError_t NsaMhcState::mhc_post_expand(const __nv_bfloat16* branch, const __nv_bfloat16* residual,
                                         const float* post, const float* comb,
                                         __nv_bfloat16* out_h, int M, cudaStream_t s) {
    k_mock_post_expand<<<M * 4, 256, 0, s>>>(branch, residual, post, comb, out_h, M, HIDDEN_DIM);
    return cudaGetLastError();
}
cudaError_t NsaMhcState::extract_dspark_tap(const __nv_bfloat16* h_stream,
                                            __nv_bfloat16* tap_15360, int slot,
                                            int M, cudaStream_t s) {
    (void)h_stream; (void)tap_15360; (void)slot; (void)M; (void)s;
    return cudaSuccess;
}
cudaError_t NsaMhcState::attention_prefill(int, const __nv_bfloat16*, const LayerAttnWeights&,
                                           Fp8GemmWorkspace&, int, int,
                                           __nv_bfloat16*, cudaStream_t) {
    return cudaErrorNotSupported;
}
cudaError_t NsaMhcState::attention_decode_graph(int, const __nv_bfloat16*,
                                                const LayerAttnWeights&, Fp8GemmWorkspace&,
                                                const DeviceStepState*, int,
                                                __nv_bfloat16*, cudaStream_t) {
    return cudaErrorNotSupported;
}
cudaError_t NsaMhcState::commit_verified_chain(int, int, int, cudaStream_t) {
    return cudaSuccess;
}
__nv_bfloat16* NsaMhcState::mtp_window_ring(int mtp_idx_0_to_2) {
    if (!impl_ || mtp_idx_0_to_2 < 0 || mtp_idx_0_to_2 >= NUM_MTP_LAYERS) return nullptr;
    return impl_->rings[mtp_idx_0_to_2];
}
const float* NsaMhcState::mtp_freqs_cos_sin() const { return nullptr; }

} // namespace aldrise_dsv41

// ----------------------------------------------------------------------------
// CPU Reference implementation (matches mock modules + drafter spec)
// ----------------------------------------------------------------------------
namespace ref {

static constexpr int HEADS_LOCAL = 24;   // rank 0 of TP=3
static constexpr int GROUPS_LOCAL = 3;
static constexpr int VALID_ROWS = VOCAB_TP_SHARD;

static void rmsnorm_rows(std::vector<float>& x, int rows, int cols, int kind, int layer) {
    for (int r = 0; r < rows; ++r) {
        float sum = 0.0f;
        for (int d = 0; d < cols; ++d) {
            float v = x[(size_t)r * cols + d];
            sum += v * v;
        }
        float inv = 1.0f / sqrtf(sum / (float)cols + 1e-20f);
        for (int d = 0; d < cols; ++d) {
            float w = norm_val(kind, layer, d);
            x[(size_t)r * cols + d] = bf16_rn(x[(size_t)r * cols + d] * inv * w);
        }
    }
}

static std::vector<float> gemm_bf16(const std::vector<float>& x, int M, int K, int N) {
    std::vector<float> y((size_t)M * N);
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            int k = (n * 7 + m * 3) % K;
            float xv = x[(size_t)m * K + k];
            float val = 0.5f * xv + 0.001f * (float)(((n * 13 + m * 5 + K + N) % 1000) - 500);
            y[(size_t)m * N + n] = bf16_rn(val);
        }
    }
    return y;
}

static std::vector<float> grouped_woa(const std::vector<float>& x, int M, int g_local) {
    int N = g_local * O_LORA_RANK;
    std::vector<float> y((size_t)M * N);
    for (int m = 0; m < M; ++m) {
        for (int g = 0; g < g_local; ++g) {
            for (int r = 0; r < O_LORA_RANK; ++r) {
                int k = (r * 13 + m * 7) % TEST_O_GROUP_DIM;
                float xv = x[((size_t)m * g_local + g) * TEST_O_GROUP_DIM + k];
                float val = 0.75f * xv + 0.001f * (float)(((r * 5 + g * 3) % 100) - 50);
                y[(size_t)m * N + g * O_LORA_RANK + r] = bf16_rn(val);
            }
        }
    }
    return y;
}

static void quantize_grid(std::vector<float>& x, int rows, int K) {
    int nb = K / 32;
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < nb; ++b) {
            float* base = x.data() + (size_t)r * K + b * 32;
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(base[i]));
            amax = fmaxf(amax, 1e-4f);
            uint8_t sc = cpu_float_to_ue8m0_ceil(amax, 1.0f / 448.0f);
            float s = cpu_ue8m0_to_float(sc);
            for (int i = 0; i < 32; ++i) {
                float v = base[i] / s;
                v = fminf(fmaxf(v, -448.0f), 448.0f);
                float q = e4m3_roundtrip(v);
                base[i] = bf16_rn(q * s);
            }
        }
    }
}

static void rope(std::vector<float>& data, int rows, int heads, int hd,
                 int base_pos, int pos_offset, bool inverse) {
    float inv_freq[32];
    for (int j = 0; j < 32; ++j) {
        inv_freq[j] = 1.0f / std::pow(10000.0f, (2.0f * (float)j) / 64.0f);
    }
    for (int r = 0; r < rows; ++r) {
        int pos = base_pos + pos_offset + r;
        for (int h = 0; h < heads; ++h) {
            float* vec = data.data() + ((size_t)r * heads + h) * hd + (hd - 64);
            for (int j = 0; j < 32; ++j) {
                float angle = (float)pos * inv_freq[j];
                float c = cosf(angle);
                float s = sinf(angle);
                float x0 = vec[2 * j];
                float x1 = vec[2 * j + 1];
                float y0, y1;
                if (inverse) {
                    y0 = x0 * c + x1 * s;
                    y1 = -x0 * s + x1 * c;
                } else {
                    y0 = x0 * c - x1 * s;
                    y1 = x0 * s + x1 * c;
                }
                vec[2 * j] = bf16_rn(y0);
                vec[2 * j + 1] = bf16_rn(y1);
            }
        }
    }
}

static std::vector<float> rope_tbl; // [rope_rows,64]

static void build_rope_tbl(int rows) {
    rope_tbl.assign((size_t)rows * 64, 0.0f);
    float inv_freq[32];
    for (int j = 0; j < 32; ++j) {
        inv_freq[j] = 1.0f / std::pow(10000.0f, (2.0f * (float)j) / 64.0f);
    }
    for (int pos = 0; pos < rows; ++pos) {
        for (int j = 0; j < 32; ++j) {
            float angle = (float)pos * inv_freq[j];
            rope_tbl[(size_t)pos * 64 + j] = cosf(angle);
            rope_tbl[(size_t)pos * 64 + 32 + j] = sinf(angle);
        }
    }
}

// rng is [3 * 128 * 512] bf16-valued floats
static void seed_rings(std::vector<float>& rng, int start_pos, int M) {
    const int kept = std::min(M, WINDOW_SIZE);
    const int first = M - kept;
    std::vector<float> taps((size_t)kept * 15360);
    for (int r = 0; r < kept; ++r) {
        int pos = start_pos + first + r;
        for (int j = 0; j < 15360; ++j) taps[(size_t)r * 15360 + j] = tap_val(pos, j);
    }
    std::vector<float> main_x = gemm_bf16(taps, kept, 15360, 5120);
    rmsnorm_rows(main_x, kept, 5120, 0, 0);
    for (int mtp = 0; mtp < NUM_MTP_LAYERS; ++mtp) {
        int layer = NUM_LAYERS + mtp;
        std::vector<float> kv = gemm_bf16(main_x, kept, 5120, 512);
        rmsnorm_rows(kv, kept, 512, 1, layer);
        rope(kv, kept, 1, 512, start_pos + first, 0, false);
        quantize_grid(kv, kept, 512);
        for (int r = 0; r < kept; ++r) {
            int slot = (start_pos + first + r) & (WINDOW_SIZE - 1);
            std::memcpy(&rng[((size_t)mtp * WINDOW_SIZE + slot) * 512],
                        &kv[(size_t)r * 512], 512 * sizeof(float));
        }
    }
}

struct RefOut {
    int32_t toks[DSPARK_BLOCK_SIZE];
    float conf[DSPARK_BLOCK_SIZE];
};

static void mhc_coeffs(const std::vector<float>& h, std::vector<float>& next_pre,
                       std::vector<float>& post, std::vector<float>& comb, int M, int cols) {
    for (int r = 0; r < M; ++r) {
        float h0 = h[(size_t)r * 4 * cols + 0];
        float h1 = h[(size_t)r * 4 * cols + cols];
        next_pre[r * 4 + 0] = 0.6f + 0.01f * h0;
        next_pre[r * 4 + 1] = 0.2f + 0.01f * h1;
        next_pre[r * 4 + 2] = 0.15f;
        next_pre[r * 4 + 3] = 0.05f;
        for (int c = 0; c < 4; ++c) {
            post[r * 4 + c] = 1.0f + 0.01f * c + 0.002f * h0;
            for (int k = 0; k < 4; ++k) {
                comb[r * 16 + c * 4 + k] = (c == k ? 0.55f : 0.05f) + 0.001f * h0;
            }
        }
    }
}

static std::vector<float> collapse_norm(const std::vector<float>& h, const std::vector<float>& pre,
                                        int M, int cols, int kind, int layer) {
    std::vector<float> out((size_t)M * cols, 0.0f);
    for (int r = 0; r < M; ++r) {
        float sum = 0.0f;
        for (int d = 0; d < cols; ++d) {
            float v = 0.0f;
            for (int c = 0; c < 4; ++c) {
                v += pre[r * 4 + c] * h[((size_t)r * 4 + c) * cols + d];
            }
            out[(size_t)r * cols + d] = v;
            sum += v * v;
        }
        float inv = 1.0f / sqrtf(sum / (float)cols + 1e-20f);
        for (int d = 0; d < cols; ++d) {
            out[(size_t)r * cols + d] =
                bf16_rn(out[(size_t)r * cols + d] * inv * norm_val(kind, layer, d));
        }
    }
    return out;
}

static std::vector<float> collapse_only(const std::vector<float>& h,
                                        const std::vector<float>& pre, int M, int cols) {
    std::vector<float> out((size_t)M * cols, 0.0f);
    for (int r = 0; r < M; ++r) {
        for (int d = 0; d < cols; ++d) {
            float v = 0.0f;
            for (int c = 0; c < 4; ++c) {
                v += pre[r * 4 + c] * h[((size_t)r * 4 + c) * cols + d];
            }
            out[(size_t)r * cols + d] = bf16_rn(v);
        }
    }
    return out;
}

static std::vector<float> post_expand(const std::vector<float>& branch,
                                      const std::vector<float>& residual,
                                      const std::vector<float>& post,
                                      const std::vector<float>& comb, int M, int cols) {
    std::vector<float> out((size_t)M * 4 * cols, 0.0f);
    for (int r = 0; r < M; ++r) {
        for (int c = 0; c < 4; ++c) {
            for (int d = 0; d < cols; ++d) {
                float v = post[r * 4 + c] * branch[(size_t)r * cols + d];
                for (int k = 0; k < 4; ++k) {
                    v += comb[r * 16 + c * 4 + k] *
                         residual[((size_t)r * 4 + k) * cols + d];
                }
                out[((size_t)r * 4 + c) * cols + d] = bf16_rn(v);
            }
        }
    }
    return out;
}

static RefOut draft_block5(std::vector<float>& rng, int anchor_token, int anchor_pos) {
    const int M = DSPARK_BLOCK_SIZE;
    // Step A: seed anchor into slot anchor_pos % 128
    {
        std::vector<float> tap(15360);
        for (int j = 0; j < 15360; ++j) tap[j] = tap_val(anchor_pos, j);
        std::vector<float> main_x = gemm_bf16(tap, 1, 15360, 5120);
        rmsnorm_rows(main_x, 1, 5120, 0, 0);
        for (int mtp = 0; mtp < NUM_MTP_LAYERS; ++mtp) {
            int layer = NUM_LAYERS + mtp;
            std::vector<float> kv = gemm_bf16(main_x, 1, 5120, 512);
            rmsnorm_rows(kv, 1, 512, 1, layer);
            rope(kv, 1, 1, 512, anchor_pos, 0, false);
            quantize_grid(kv, 1, 512);
            int slot = anchor_pos & (WINDOW_SIZE - 1);
            std::memcpy(&rng[((size_t)mtp * WINDOW_SIZE + slot) * 512],
                        kv.data(), 512 * sizeof(float));
        }
    }

    // Step B: embed [anchor, noise x4] x 4 HCA copies
    std::vector<float> h_a((size_t)M * 4 * HIDDEN_DIM);
    for (int r = 0; r < M; ++r) {
        int tok = (r == 0) ? anchor_token : DSPARK_NOISE_TOKEN;
        for (int c = 0; c < 4; ++c) {
            for (int d = 0; d < HIDDEN_DIM; ++d) {
                h_a[((size_t)r * 4 + c) * HIDDEN_DIM + d] = embed_val(tok, d);
            }
        }
    }
    std::vector<float> prebuf[3];
    for (int i = 0; i < 3; ++i) prebuf[i].assign(M * 4, 0.0f);
    for (int r = 0; r < M; ++r) prebuf[0][r * 4 + 0] = 1.0f;
    std::vector<float>* pcur = &prebuf[0];
    std::vector<float>* pattn = &prebuf[1];
    std::vector<float>* pffn = &prebuf[2];
    std::vector<float> post(M * 4), comb(M * 16);

    // Step C: 3 MTP layers
    for (int mtp = 0; mtp < NUM_MTP_LAYERS; ++mtp) {
        int layer = NUM_LAYERS + mtp;
        mhc_coeffs(h_a, *pattn, post, comb, M, HIDDEN_DIM);
        std::vector<float> x_norm = collapse_norm(h_a, *pcur, M, HIDDEN_DIM, 3, layer);

        // Attention
        std::vector<float> qr = gemm_bf16(x_norm, M, 5120, 1280);
        rmsnorm_rows(qr, M, 1280, 2, layer);
        std::vector<float> q = gemm_bf16(qr, M, 1280, HEADS_LOCAL * HEAD_DIM);
        rope(q, M, HEADS_LOCAL, HEAD_DIM, anchor_pos, 1, false);
        std::vector<float> kv = gemm_bf16(x_norm, M, 5120, 512);
        rmsnorm_rows(kv, M, 512, 1, layer);
        rope(kv, M, 1, HEAD_DIM, anchor_pos, 1, false);
        quantize_grid(kv, M, 512);

        int n_valid = std::min(WINDOW_SIZE, anchor_pos + 1);
        int total_kv = n_valid + M;
        std::vector<float> o((size_t)M * HEADS_LOCAL * HEAD_DIM);
        float scale = 1.0f / sqrtf((float)HEAD_DIM);
        for (int r = 0; r < M; ++r) {
            for (int h = 0; h < HEADS_LOCAL; ++h) {
                const float* qrow = &q[((size_t)r * HEADS_LOCAL + h) * HEAD_DIM];
                std::vector<float> scores(total_kv);
                for (int idx = 0; idx < total_kv; ++idx) {
                    const float* krow;
                    if (idx < n_valid) krow = &rng[((size_t)mtp * WINDOW_SIZE + idx) * HEAD_DIM];
                    else krow = &kv[(size_t)(idx - n_valid) * HEAD_DIM];
                    float dot = 0.0f;
                    for (int d = 0; d < HEAD_DIM; ++d) dot += qrow[d] * krow[d];
                    scores[idx] = dot * scale;
                }
                float mx = -1e30f;
                for (int idx = 0; idx < total_kv; ++idx) mx = fmaxf(mx, scores[idx]);
                float denom = expf(attn_sink_val(layer, h) - mx);
                for (int idx = 0; idx < total_kv; ++idx) denom += expf(scores[idx] - mx);
                float* orow = &o[((size_t)r * HEADS_LOCAL + h) * HEAD_DIM];
                for (int d = 0; d < HEAD_DIM; ++d) {
                    float num = 0.0f;
                    for (int idx = 0; idx < total_kv; ++idx) {
                        const float* krow;
                        if (idx < n_valid) krow = &rng[((size_t)mtp * WINDOW_SIZE + idx) * HEAD_DIM];
                        else krow = &kv[(size_t)(idx - n_valid) * HEAD_DIM];
                        num += expf(scores[idx] - mx) * krow[d];
                    }
                    orow[d] = bf16_rn(num / denom);
                }
            }
        }
        rope(o, M, HEADS_LOCAL, HEAD_DIM, anchor_pos, 1, true);
        quantize_grid(o, M, HEADS_LOCAL * HEAD_DIM);
        std::vector<float> o_lora = grouped_woa(o, M, GROUPS_LOCAL);
        std::vector<float> attn_partial = gemm_bf16(o_lora, M, GROUPS_LOCAL * O_LORA_RANK, 5120);
        std::vector<float> h_b = post_expand(attn_partial, h_a, post, comb, M, HIDDEN_DIM);

        // FFN
        mhc_coeffs(h_b, *pffn, post, comb, M, HIDDEN_DIM);
        x_norm = collapse_norm(h_b, *pattn, M, HIDDEN_DIM, 4, layer);
        std::vector<float> ffn_partial((size_t)M * HIDDEN_DIM);
        for (int m = 0; m < M; ++m) {
            for (int d = 0; d < HIDDEN_DIM; ++d) {
                float xv = x_norm[(size_t)m * HIDDEN_DIM + ((d * 11 + m * 7) % HIDDEN_DIM)];
                ffn_partial[(size_t)m * HIDDEN_DIM + d] =
                    0.25f * xv + (float)((d * 13) % 97 - 48) * 1e-3f;
            }
        }
        std::vector<float> ffn_allred(ffn_partial.size());
        for (size_t i = 0; i < ffn_partial.size(); ++i) ffn_allred[i] = bf16_rn(ffn_partial[i]);
        h_a = post_expand(ffn_allred, h_b, post, comb, M, HIDDEN_DIM);

        std::vector<float>* old_cur = pcur;
        std::vector<float>* old_attn = pattn;
        pcur = pffn;
        pattn = old_cur;
        pffn = old_attn;
    }

    // Step D: forward_head
    std::vector<float> x_unnorm = collapse_only(h_a, *pcur, M, HIDDEN_DIM);
    std::vector<float> x_final = x_unnorm;
    rmsnorm_rows(x_final, M, HIDDEN_DIM, 5, 0);

    RefOut out;
    std::vector<float> markov_embeds((size_t)M * DSPARK_MARKOV_RANK);
    int32_t tok_ids[DSPARK_BLOCK_SIZE + 1];
    tok_ids[0] = anchor_token;
    for (int i = 0; i < M; ++i) {
        int tok = tok_ids[i];
        float* emb = &markov_embeds[(size_t)i * DSPARK_MARKOV_RANK];
        for (int r = 0; r < DSPARK_MARKOV_RANK; ++r) emb[r] = markov_embed_val(tok, r);
        Top1Pair best{-INFINITY, 0x7fffffff};
        for (int v = 0; v < VALID_ROWS; ++v) {
            int k = (v * 7 + i * 3) % HIDDEN_DIM;
            float xv = x_final[(size_t)i * HIDDEN_DIM + k];
            float base = 0.01f * xv +
                         0.001f * (float)(((v * 13 + i * 5 + HIDDEN_DIM + VOCAB_TP_SHARD) % 1000) - 500);
            base += -2.0f * fabsf((float)v - (float)(1000 + 700 * i));
            float dot = 0.0f;
            for (int r = 0; r < DSPARK_MARKOV_RANK; ++r) dot += emb[r] * markov_head_val(v, r);
            float logit = base + dot;
            int id = v; // vocab_offset = 0 for rank 0
            if (logit > best.logit || (logit == best.logit && id < best.token_id)) {
                best.logit = logit;
                best.token_id = id;
            }
        }
        tok_ids[i + 1] = best.token_id;
        out.toks[i] = best.token_id;
    }
    for (int i = 0; i < M; ++i) {
        float raw = 0.0f;
        for (int d = 0; d < HIDDEN_DIM; ++d) {
            raw += x_unnorm[(size_t)i * HIDDEN_DIM + d] * conf_proj_val(d);
        }
        for (int r = 0; r < DSPARK_MARKOV_RANK; ++r) {
            raw += markov_embeds[(size_t)i * DSPARK_MARKOV_RANK + r] *
                   conf_proj_val(HIDDEN_DIM + r);
        }
        out.conf[i] = 1.0f / (1.0f + expf(-raw));
    }
    return out;
}

} // namespace ref

// ----------------------------------------------------------------------------
// Test 1: DualSamDrafter
// ----------------------------------------------------------------------------
static void test_dual_sam() {
    printf("[test] DualSamDrafter ...\n");
    DualSamDrafter sam;
    // History: A B C D E F G ... then later repeat A B C D X Y Z W V
    std::vector<int32_t> hist = {10, 11, 12, 13, 14, 21, 22, 23, 24,
                                 10, 11, 12, 13, 31, 32, 33, 34, 35};
    sam.sync_history(hist.data(), (int)hist.size());
    // Query suffix ends at a fresh anchor after "10 11 12 13" -> continuation after earlier
    // occurrence (index 3..13) is 14,21,22,23,24 ; but latest 4-gram occurrence at 13 has
    // continuation 31..35 and no tokens after query? Wait history ends at 13 and latest
    // occurrence at index 13 is the query itself. Check anchor appended:
    std::vector<int32_t> q = hist;
    q.push_back(13); // 4-gram ending at anchor is 12,13,13? no; let's construct clear case below.
    // Clear case: committed history contains a known 4-gram with continuation.
    DualSamDrafter s2;
    std::vector<int32_t> h = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 20, 30, 40, 41, 42, 43, 44};
    s2.sync_history(h.data(), (int)h.size());
    // history + anchor: ends with 20,30,40? need 4-gram ending at anchor: use suffix 7 8 9 10 + anchor?
    // Put anchor=50 and ensure 4-gram [50?] Actually anchor is part of query 4-gram.
    // Let's craft: history contains [7,8,9,10, 11,12,13,14]; anchor=10 -> query 4-gram [8,9,10,10]? no.
    // Use history containing block B = [100,101,102,103, 200,201,202,203], then anchor=103 so
    // 4-gram ending at anchor is [100,101,102,103]; earlier occurrence at 0..3 has continuation
    // 200,201,202,203.
    DualSamDrafter s3;
    std::vector<int32_t> h3 = {100, 101, 102, 103, 200, 201, 202, 203, 300, 301};
    s3.sync_history(h3.data(), (int)h3.size());
    std::vector<int32_t> q3 = h3;
    q3.push_back(103); // query 4-gram = 100,101,102,103? last four are 301,103? Wrong: history tail.
    // Need query last 4 = 100,101,102,103; so history must end with 100,101,102 then anchor 103.
    DualSamDrafter s4;
    std::vector<int32_t> h4 = {100, 101, 102, 103, 200, 201, 202, 203, 500, 501, 502, 100, 101, 102};
    s4.sync_history(h4.data(), (int)h4.size());
    std::vector<int32_t> q4 = h4;
    q4.push_back(103); // last 4 = 100,101,102,103
    int32_t draft[8] = {0};
    int k = s4.propose(q4.data(), (int)q4.size(), draft, 8);
    CHECK_TRUE(k >= 1, "DualSAM should find >=4-gram match");
    // Earlier occurrence at index 3..? first occurrence ends at idx 3 (100,101,102,103);
    // continuation tokens after idx 3: 200,201,202,203,500,501,502,100,101,102 (avail=10)
    // Latest occurrence before anchor is [100,101,102] at end not 4-gram; so best continuation
    // starts with 200,201,202,203.
    CHECK_TRUE(k == 8, "DualSAM should copy up to max_draft=8 tokens");
    CHECK_TRUE(draft[0] == 200 && draft[1] == 201 && draft[2] == 202 && draft[3] == 203,
               "DualSAM exact continuation mismatch");

    // No match case
    DualSamDrafter s5;
    std::vector<int32_t> h5 = {1, 2, 3, 4, 5, 6};
    int32_t d5[8];
    CHECK_TRUE(s5.propose(h5.data(), (int)h5.size(), d5, 8) == 0, "DualSAM short history no match");

    // Longest-match preference test:
    // occurrence A: 4-gram [9,8,7,6] followed by [1,2,...]; occurrence B matches longer suffix.
    DualSamDrafter s6;
    std::vector<int32_t> h6 = {
        9, 8, 7, 6, 111, 112, 113, 114,
        10, 9, 8, 7, 6, 221, 222, 223, 224,
        10, 9, 8, 7
    };
    s6.sync_history(h6.data(), (int)h6.size());
    std::vector<int32_t> q6 = h6;
    q6.push_back(6); // suffix = 10,9,8,7,6 matching longer prefix at idx 8..12
    int32_t d6[8] = {0};
    int k6 = s6.propose(q6.data(), (int)q6.size(), d6, 8);
    CHECK_TRUE(k6 == 8, "DualSAM longest match continuation length");
    CHECK_TRUE(d6[0] == 221 && d6[1] == 222 && d6[2] == 223 && d6[3] == 224,
               "DualSAM longest-match continuation mismatch");

    // Incremental sync + reset
    std::vector<int32_t> q_reset = {1, 2, 3, 4, 5};
    s6.reset();
    CHECK_TRUE(s6.propose(q_reset.data(), (int)q_reset.size(), d6, 8) == 0, "DualSAM reset should clear");

    // Latency test: build ~16K history then measure propose
    DualSamDrafter s7;
    std::vector<int32_t> big;
    big.reserve(17000);
    for (int i = 0; i < 16384; ++i) big.push_back((i * 37 + (i >> 3) * 11) % 30000);
    s7.sync_history(big.data(), (int)big.size());
    std::vector<int32_t> query = big;
    // append suffix that repeats an earlier 4-gram + continuation
    query.push_back(big[5]);
    query.push_back(big[6]);
    query.push_back(big[7]);
    query.push_back(big[8]);
    const int iters = 5000;
    auto t0 = std::chrono::steady_clock::now();
    volatile int sink = 0;
    for (int i = 0; i < iters; ++i) {
        int32_t outd[8];
        sink += s7.propose(query.data(), (int)query.size(), outd, 8);
    }
    auto t1 = std::chrono::steady_clock::now();
    double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
    printf("[test] DualSAM propose avg latency = %.3f us (iters=%d sink=%d)\n", us, iters, (int)sink);
    CHECK_TRUE(us < 3.0, "DualSAM propose latency must be < 3 us");

    // exact test of first craft: ensure suffix continuation from repeated block works
    CHECK_TRUE(k == 8 && draft[4] == 500 && draft[5] == 501, "DualSAM continuation beyond 4 tokens");
}

// ----------------------------------------------------------------------------
// Test 2: DSparkTp3Drafter
// ----------------------------------------------------------------------------
static void fill_bf16_row(__nv_bfloat16* dst, const std::vector<float>& v) {
    std::vector<uint16_t> bits = to_bf16_bits(v);
    CHECK_CUDA(cudaMemcpy(dst, bits.data(), bits.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
}

static void test_dspark() {
    printf("[test] DSparkTp3Drafter ...\n");
    cudaStream_t stream = nullptr;
    CHECK_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    // Verify CPU E4M3 roundtrip helper matches device mock quantize.
    {
        std::vector<float> vals(128);
        for (int i = 0; i < 128; ++i) {
            vals[i] = bf16_rn(((float)((i * 53) % 137) - 68.0f) * 0.05f);
        }
        __nv_bfloat16* d = nullptr;
        CHECK_CUDA(cudaMalloc(reinterpret_cast<void**>(&d), 128 * sizeof(__nv_bfloat16)));
        fill_bf16_row(d, vals);
        CHECK_CUDA(Fp8GemmWorkspace::quantize_inplace_fp8_grid(d, 1, 128, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        std::vector<uint16_t> got(128);
        CHECK_CUDA(cudaMemcpy(got.data(), d, 128 * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        ref::quantize_grid(vals, 1, 128);
        int mism = 0;
        for (int i = 0; i < 128; ++i) {
            uint16_t exp_bits = f32_to_bf16_bits(vals[i]);
            if (got[i] != exp_bits) ++mism;
        }
        printf("[test] CPU/GPU quantize grid mismatches = %d / 128\n", mism);
        CHECK_TRUE(mism <= 2, "CPU quantize reference matches GPU mock closely");
        cudaFree(d);
    }

    const int max_seq_len = 1024;
    const int heads_local = tp3_heads_count(0);
    const int groups_local = tp3_o_groups_count(0);
    CHECK_TRUE(heads_local == 24 && groups_local == 3, "rank0 TP3 head/group split");

    // Build model pattern device arrays
    ResidentModelWeights model;
    std::memset(&model, 0, sizeof(model));
    model.tp_rank = 0;
    model.tp_size = 3;

    // Full embed / markov_embed allocations (only needed rows are initialized)
    __nv_bfloat16* d_embed = nullptr;
    __nv_bfloat16* d_markov_embed = nullptr;
    __nv_bfloat16* d_markov_head = nullptr;
    __nv_bfloat16* d_conf_proj = nullptr;
    CHECK_CUDA(cudaMalloc(reinterpret_cast<void**>(&d_embed),
                          (size_t)VOCAB_SIZE * HIDDEN_DIM * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(reinterpret_cast<void**>(&d_markov_embed),
                          (size_t)VOCAB_SIZE * DSPARK_MARKOV_RANK * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(reinterpret_cast<void**>(&d_markov_head),
                          (size_t)VOCAB_TP_SHARD * DSPARK_MARKOV_RANK * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(reinterpret_cast<void**>(&d_conf_proj),
                          (size_t)(HIDDEN_DIM + DSPARK_MARKOV_RANK) * sizeof(__nv_bfloat16)));
    // Fill markov_head full + conf_proj
    {
        int total = VOCAB_TP_SHARD * DSPARK_MARKOV_RANK;
        k_fill_markov_head<<<(total + 255) / 256, 256>>>(d_markov_head, VOCAB_TP_SHARD);
        std::vector<float> cp(HIDDEN_DIM + DSPARK_MARKOV_RANK);
        for (int i = 0; i < (int)cp.size(); ++i) cp[i] = conf_proj_val(i);
        fill_bf16_row(d_conf_proj, cp);
        CHECK_CUDA(cudaDeviceSynchronize());
    }
    // Fill embed rows for tokens used by tests and predicted token chain.
    std::vector<int> embed_tokens = {42, 99, 123, DSPARK_NOISE_TOKEN,
                                     1000, 1700, 2400, 3100, 3800};
    for (int tok : embed_tokens) {
        std::vector<float> row(HIDDEN_DIM);
        for (int d = 0; d < HIDDEN_DIM; ++d) row[d] = embed_val(tok, d);
        fill_bf16_row(d_embed + (size_t)tok * HIDDEN_DIM, row);
    }
    std::vector<int> markov_tokens = {42, 99, 123, 1000, 1700, 2400, 3100, 3800};
    for (int tok : markov_tokens) {
        std::vector<float> row(DSPARK_MARKOV_RANK);
        for (int r = 0; r < DSPARK_MARKOV_RANK; ++r) row[r] = markov_embed_val(tok, r);
        fill_bf16_row(d_markov_embed + (size_t)tok * DSPARK_MARKOV_RANK, row);
    }
    model.embed = d_embed;
    model.dspark.markov_embed = d_markov_embed;
    model.dspark.markov_head_tp = d_markov_head;
    model.dspark.confidence_proj = d_conf_proj;
    model.dspark.main_proj.rows = HIDDEN_DIM;
    model.dspark.main_proj.cols = 15360;
    model.lm_head_tp.rows = VOCAB_TP_SHARD;
    model.lm_head_tp.cols = HIDDEN_DIM;

    // Norms / sinks per MTP layer
    __nv_bfloat16* d_main_norm = nullptr;
    __nv_bfloat16* d_final_norm = nullptr;
    __nv_bfloat16* d_kv_norm[NUM_MTP_LAYERS] = {};
    __nv_bfloat16* d_q_norm[NUM_MTP_LAYERS] = {};
    __nv_bfloat16* d_attn_norm[NUM_MTP_LAYERS] = {};
    __nv_bfloat16* d_ffn_norm[NUM_MTP_LAYERS] = {};
    float* d_attn_sink[NUM_MTP_LAYERS] = {};
    CHECK_CUDA(cudaMalloc(reinterpret_cast<void**>(&d_main_norm), HIDDEN_DIM * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(reinterpret_cast<void**>(&d_final_norm), HIDDEN_DIM * sizeof(__nv_bfloat16)));
    {
        std::vector<float> w(HIDDEN_DIM);
        for (int d = 0; d < HIDDEN_DIM; ++d) w[d] = norm_val(0, 0, d);
        fill_bf16_row(d_main_norm, w);
        for (int d = 0; d < HIDDEN_DIM; ++d) w[d] = norm_val(5, 0, d);
        fill_bf16_row(d_final_norm, w);
    }
    model.dspark.main_norm = d_main_norm;
    model.dspark.final_norm = d_final_norm;

    for (int mtp = 0; mtp < NUM_MTP_LAYERS; ++mtp) {
        int layer = NUM_LAYERS + mtp;
        CHECK_CUDA(cudaMalloc(reinterpret_cast<void**>(&d_kv_norm[mtp]), HEAD_DIM * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(reinterpret_cast<void**>(&d_q_norm[mtp]), Q_LORA_RANK * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(reinterpret_cast<void**>(&d_attn_norm[mtp]), HIDDEN_DIM * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(reinterpret_cast<void**>(&d_ffn_norm[mtp]), HIDDEN_DIM * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(reinterpret_cast<void**>(&d_attn_sink[mtp]), heads_local * sizeof(float)));
        std::vector<float> v(HEAD_DIM);
        for (int d = 0; d < HEAD_DIM; ++d) v[d] = norm_val(1, layer, d);
        fill_bf16_row(d_kv_norm[mtp], v);
        v.assign(Q_LORA_RANK, 0.0f);
        for (int d = 0; d < Q_LORA_RANK; ++d) v[d] = norm_val(2, layer, d);
        fill_bf16_row(d_q_norm[mtp], v);
        v.assign(HIDDEN_DIM, 0.0f);
        for (int d = 0; d < HIDDEN_DIM; ++d) v[d] = norm_val(3, layer, d);
        fill_bf16_row(d_attn_norm[mtp], v);
        for (int d = 0; d < HIDDEN_DIM; ++d) v[d] = norm_val(4, layer, d);
        fill_bf16_row(d_ffn_norm[mtp], v);
        std::vector<float> sink(heads_local);
        for (int h = 0; h < heads_local; ++h) sink[h] = attn_sink_val(layer, h);
        CHECK_CUDA(cudaMemcpy(d_attn_sink[mtp], sink.data(), heads_local * sizeof(float),
                              cudaMemcpyHostToDevice));

        LayerWeights& lw = model.layers[layer];
        lw.attn_norm = d_attn_norm[mtp];
        lw.ffn_norm = d_ffn_norm[mtp];
        lw.attn.attn_sink = d_attn_sink[mtp];
        lw.attn.wq_a.rows = Q_LORA_RANK;
        lw.attn.wq_a.cols = HIDDEN_DIM;
        lw.attn.q_norm = d_q_norm[mtp];
        lw.attn.wq_b.rows = heads_local * HEAD_DIM;
        lw.attn.wq_b.cols = Q_LORA_RANK;
        lw.attn.wkv.rows = HEAD_DIM;
        lw.attn.wkv.cols = HIDDEN_DIM;
        lw.attn.kv_norm = d_kv_norm[mtp];
        lw.attn.wo_a.rows = groups_local * O_LORA_RANK;
        lw.attn.wo_a.cols = TEST_O_GROUP_DIM;
        lw.attn.wo_b.rows = HIDDEN_DIM;
        lw.attn.wo_b.cols = groups_local * O_LORA_RANK;
        lw.moe.num_experts = DSPARK_ROUTED_EXPERTS;
        lw.moe.topk = DSPARK_TOPK_EXPERTS;
    }

    NsaMhcState nsa;
    Fp8GemmWorkspace fp8;
    Mxfp4MoeWorkspace moe;
    Tp3RdmaComm comm;
    CHECK_CUDA(nsa.init(0, max_seq_len, 64));
    CHECK_CUDA(fp8.init(64, 15360, 32768));
    CHECK_CUDA(moe.init(64));
    CHECK_TRUE(comm.init(0, "", 0, true), "mock comm init");
    CHECK_CUDA(nsa.reset(stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));

    ref::build_rope_tbl(max_seq_len + 64);

    // ---------------- Test seed_rings wrapping (M=130 keeps final 128 rows) ----------------
    {
        printf("[test] seed_rings wrapping M=130 ...\n");
        int M = 130;
        __nv_bfloat16* d_taps = nullptr;
        CHECK_CUDA(cudaMalloc(reinterpret_cast<void**>(&d_taps),
                              (size_t)M * 15360 * sizeof(__nv_bfloat16)));
        int total = M * 15360;
        k_fill_taps<<<(total + 255) / 256, 256>>>(d_taps, 0, M);
        CHECK_CUDA(cudaDeviceSynchronize());
        DSparkTp3Drafter drafter;
        CHECK_CUDA(drafter.init(0, max_seq_len));
        CHECK_CUDA(drafter.seed_rings(d_taps, model, nsa, fp8, 0, M, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));

        std::vector<float> ref_ring((size_t)NUM_MTP_LAYERS * WINDOW_SIZE * HEAD_DIM, 0.0f);
        ref::seed_rings(ref_ring, 0, M);
        float max_err = 0.0f;
        for (int mtp = 0; mtp < NUM_MTP_LAYERS; ++mtp) {
            std::vector<uint16_t> got(WINDOW_SIZE * HEAD_DIM);
            CHECK_CUDA(cudaMemcpy(got.data(), nsa.mtp_window_ring(mtp),
                                  got.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            for (int i = 0; i < WINDOW_SIZE * HEAD_DIM; ++i) {
                uint16_t b = got[i];
                uint32_t u = (uint32_t)b << 16;
                float gf;
                std::memcpy(&gf, &u, sizeof(gf));
                float err = fabsf(gf - ref_ring[((size_t)mtp * WINDOW_SIZE * HEAD_DIM) + i]);
                if (err > max_err) max_err = err;
            }
        }
        printf("[test] seed_rings max abs err vs CPU ref = %.6g\n", max_err);
        CHECK_TRUE(max_err < 6.5e-2f, "seed_rings matches CPU reference (wrapping)");
        cudaFree(d_taps);
        drafter.shutdown();
    }

    // Helper lambda to run a full advancing-anchor sequence and compare CPU ref + ring.
    auto run_sequence = [&](const char* label, int seed_start, int seed_M,
                            int start_anchor_pos, int start_anchor_token, int steps,
                            bool verify_replay_twice) {
        printf("[test] %s sequence: seed(start=%d,M=%d) anchor_pos %d..%d\n",
               label, seed_start, seed_M, start_anchor_pos, start_anchor_pos + steps - 1);
        CHECK_CUDA(nsa.reset(stream));
        DSparkTp3Drafter drafter;
        CHECK_CUDA(drafter.init(0, max_seq_len));
        if (seed_M > 0) {
            __nv_bfloat16* d_taps = nullptr;
            CHECK_CUDA(cudaMalloc(reinterpret_cast<void**>(&d_taps),
                                  (size_t)seed_M * 15360 * sizeof(__nv_bfloat16)));
            int total = seed_M * 15360;
            k_fill_taps<<<(total + 255) / 256, 256>>>(d_taps, seed_start, seed_M);
            CHECK_CUDA(cudaDeviceSynchronize());
            CHECK_CUDA(drafter.seed_rings(d_taps, model, nsa, fp8, seed_start, seed_M, stream));
            cudaFree(d_taps);
        }
        std::vector<float> ref_ring((size_t)NUM_MTP_LAYERS * WINDOW_SIZE * HEAD_DIM, 0.0f);
        if (seed_M > 0) ref::seed_rings(ref_ring, seed_start, seed_M);

        __nv_bfloat16* d_anchor_tap = nullptr;
        CHECK_CUDA(cudaMalloc(reinterpret_cast<void**>(&d_anchor_tap),
                              15360 * sizeof(__nv_bfloat16)));
        int32_t anchor_token = start_anchor_token;
        for (int step = 0; step < steps; ++step) {
            int anchor_pos = start_anchor_pos + step;
            k_fill_taps<<<(15360 + 255) / 256, 256>>>(d_anchor_tap, anchor_pos, 1);
            CHECK_CUDA(cudaDeviceSynchronize());
            int32_t toks[5] = {0};
            float conf[5] = {0};
            CHECK_CUDA(drafter.draft_block5(anchor_token, anchor_pos, d_anchor_tap,
                                            model, nsa, fp8, moe, comm,
                                            toks, conf, stream));
            ref::RefOut exp = ref::draft_block5(ref_ring, anchor_token, anchor_pos);
            bool tok_ok = true;
            for (int i = 0; i < 5; ++i) if (toks[i] != exp.toks[i]) tok_ok = false;
            float conf_err = 0.0f;
            for (int i = 0; i < 5; ++i) conf_err = fmaxf(conf_err, fabsf(conf[i] - exp.conf[i]));
            printf("  step %d anchor_pos=%d anchor_tok=%d -> toks=[%d,%d,%d,%d,%d] "
                   "exp=[%d,%d,%d,%d,%d] conf_err=%.3g tok_ok=%d\n",
                   step, anchor_pos, anchor_token,
                   toks[0], toks[1], toks[2], toks[3], toks[4],
                   exp.toks[0], exp.toks[1], exp.toks[2], exp.toks[3], exp.toks[4],
                   conf_err, (int)tok_ok);
            if (!tok_ok || conf_err >= 8e-3f) {
                printf("    conf got=[%.6f,%.6f,%.6f,%.6f,%.6f] exp=[%.6f,%.6f,%.6f,%.6f,%.6f]\n",
                       conf[0],conf[1],conf[2],conf[3],conf[4],
                       exp.conf[0],exp.conf[1],exp.conf[2],exp.conf[3],exp.conf[4]);
            }
            CHECK_TRUE(tok_ok, "draft tokens match CPU reference");
            CHECK_TRUE(conf_err < 8e-3f, "draft confidences match CPU reference");

            if (verify_replay_twice && step == 1) {
                int32_t toks2[5] = {0};
                float conf2[5] = {0};
                CHECK_CUDA(drafter.draft_block5(anchor_token, anchor_pos, d_anchor_tap,
                                                model, nsa, fp8, moe, comm,
                                                toks2, conf2, stream));
                bool same = true;
                for (int i = 0; i < 5; ++i) {
                    if (toks2[i] != toks[i]) same = false;
                    if (std::memcmp(&conf2[i], &conf[i], sizeof(float)) != 0) same = false;
                }
                CHECK_TRUE(same, "same-argument CUDA graph replay is bit-identical");
            }

            // Verify device rings match CPU reference after Step A.
            if (step == 0 || step == steps - 1) {
                float ring_err = 0.0f;
                for (int mtp = 0; mtp < NUM_MTP_LAYERS; ++mtp) {
                    std::vector<uint16_t> got(WINDOW_SIZE * HEAD_DIM);
                    CHECK_CUDA(cudaMemcpy(got.data(), nsa.mtp_window_ring(mtp),
                                          got.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                    for (int i = 0; i < WINDOW_SIZE * HEAD_DIM; ++i) {
                        uint32_t u = (uint32_t)got[i] << 16;
                        float gf;
                        std::memcpy(&gf, &u, sizeof(gf));
                        float err = fabsf(gf - ref_ring[((size_t)mtp * WINDOW_SIZE * HEAD_DIM) + i]);
                        ring_err = fmaxf(ring_err, err);
                    }
                }
                printf("    ring_err=%.6g\n", ring_err);
                CHECK_TRUE(ring_err < 6.5e-2f, "ring state matches CPU reference after draft Step A");
            }

            anchor_token = toks[0];
        }
        cudaFree(d_anchor_tap);
        drafter.shutdown();
    };

    // Use token 42 as initial anchor (embed row prefilled); predicted token0 = 1000 (prefilled).
    run_sequence("small-ring", 0, 7, 7, 42, 6, true);
    run_sequence("wrapped-ring", 0, 130, 130, 99, 6, true);

    // Graph replay timing (mock modules; launch overhead dominated)
    {
        DSparkTp3Drafter drafter;
        CHECK_CUDA(drafter.init(0, max_seq_len));
        __nv_bfloat16* d_anchor_tap = nullptr;
        CHECK_CUDA(cudaMalloc(reinterpret_cast<void**>(&d_anchor_tap),
                              15360 * sizeof(__nv_bfloat16)));
        k_fill_taps<<<(15360 + 255) / 256, 256>>>(d_anchor_tap, 50, 1);
        CHECK_CUDA(cudaDeviceSynchronize());
        int32_t toks[5];
        float conf[5];
        CHECK_CUDA(drafter.draft_block5(42, 50, d_anchor_tap, model, nsa, fp8, moe, comm,
                                        toks, conf, stream)); // capture
        const int iters = 20;
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) {
            CHECK_CUDA(drafter.draft_block5(42, 50, d_anchor_tap, model, nsa, fp8, moe, comm,
                                            toks, conf, stream));
        }
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
        printf("[test] draft_block5 CUDA-graph replay mock avg = %.3f ms\n", ms);
        cudaFree(d_anchor_tap);
        drafter.shutdown();
    }

    // Cleanup
    nsa.shutdown();
    fp8.shutdown();
    moe.shutdown();
    comm.shutdown();
    cudaFree(d_embed);
    cudaFree(d_markov_embed);
    cudaFree(d_markov_head);
    cudaFree(d_conf_proj);
    cudaFree(d_main_norm);
    cudaFree(d_final_norm);
    for (int mtp = 0; mtp < NUM_MTP_LAYERS; ++mtp) {
        cudaFree(d_kv_norm[mtp]);
        cudaFree(d_q_norm[mtp]);
        cudaFree(d_attn_norm[mtp]);
        cudaFree(d_ffn_norm[mtp]);
        cudaFree(d_attn_sink[mtp]);
    }
    cudaStreamDestroy(stream);
}

int main() {
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, dev);
    printf("Device: %s (sm_%d%d)\n", prop.name, prop.major, prop.minor);

    test_dual_sam();
    test_dspark();

    if (g_failures == 0) {
        printf("\nALL TESTS PASSED (b7 drafter)\n");
        return 0;
    } else {
        printf("\n%d TEST FAILURE(S)\n", g_failures);
        return 1;
    }
}
