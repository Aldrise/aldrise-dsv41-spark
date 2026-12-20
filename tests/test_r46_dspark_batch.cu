// Wave 35 (BUG 5.3): synthetic GPU verification that draft_block_batch(1)
// produces bit-identical tokens to the untouched draft_block5 on the same
// device arguments, and that multi-slot batching runs without error.
#include "../src/dspark_drafter.cu"

#include <cstdio>
#include <cstring>
#include <vector>

using namespace aldrise_dsv41;
using bf16 = __nv_bfloat16;

#define CK(e) do { cudaError_t _e = (e); if (_e != cudaSuccess) { \
    fprintf(stderr, "CUDA %s:%d %s -> %s\n", __FILE__, __LINE__, #e, cudaGetErrorString(_e)); \
    std::exit(1); } } while (0)

// ---------------------------------------------------------------------------
// Deterministic row-wise mock kernels (row results independent of total M so
// packed-slot rows reproduce single-slot rows bit-exactly).
// ---------------------------------------------------------------------------
__global__ void mock_gemm_bf16_k(const bf16* x, bf16* y, int K, int N, int M) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= M * N) return;
    const int m = tid / N, n = tid - m * N;
    const int k = (n * 7) % K;
    const float xv = __bfloat162float(x[(size_t)m * K + k]);
    const float val = 0.5f * xv + 0.001f * float(((n * 13 + K + N) % 1000) - 500);
    y[tid] = __float2bfloat16_rn(val);
}
__global__ void mock_gemm_f32_k(const bf16* x, float* y, int K, int N, int M) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= M * N) return;
    const int m = tid / N, n = tid - m * N;
    const int k = (n * 7 + m * 3) % K;
    const float xv = __bfloat162float(x[(size_t)m * K + k]);
    float val = 0.01f * xv + 0.001f * float(((n * 13 + m * 5 + K + N) % 1000) - 500);
    if (N == VOCAB_TP_SHARD) val += -2.0f * fabsf(float(n) - float(1000 + 700 * m));
    y[tid] = val;
}
__global__ void mock_grouped_woa_k(const uint8_t* act, bf16* y, int Ktot, int g_local,
                                   int M) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int N = g_local * O_LORA_RANK;
    if (tid >= M * N) return;
    const int m = tid / N, rem = tid - m * N;
    const int g = rem / O_LORA_RANK, r = rem - g * O_LORA_RANK;
    const int k = (r * 13 + m * 7) % 4096;
    const int b = act ? int(act[(size_t)m * Ktot + g * 4096 + k]) : 0;
    const float val = 0.75f * float(b - 128) * 0.01f +
                      0.001f * float(((r * 5 + g * 3) % 100) - 50);
    y[tid] = __float2bfloat16_rn(val);
}
__global__ void mock_moe_k(const bf16* x, float* out, int M) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= M * HIDDEN_DIM) return;
    const int m = tid / HIDDEN_DIM, d = tid - m * HIDDEN_DIM;
    const float xv = __bfloat162float(x[(size_t)m * HIDDEN_DIM + ((d * 11 + m * 7) % HIDDEN_DIM)]);
    out[tid] = 0.25f * xv + float(((d * 13) % 97) - 48) * 1e-3f;
}
__global__ void mock_f32_to_bf16_k(const float* s, bf16* d, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) d[i] = __float2bfloat16_rn(s[i]);
}
__global__ void mock_mhc_coeffs_k(const bf16* h, float* next_pre, float* post, float* comb,
                                  int M) {
    const int r = blockIdx.x;
    if (r >= M || threadIdx.x != 0) return;
    const float h0 = __bfloat162float(h[(size_t)r * HC_FLAT_DIM + 0]);
    const float h1 = __bfloat162float(h[(size_t)r * HC_FLAT_DIM + HIDDEN_DIM]);
    next_pre[r * 4 + 0] = 0.6f + 0.01f * h0;
    next_pre[r * 4 + 1] = 0.2f + 0.01f * h1;
    next_pre[r * 4 + 2] = 0.15f;
    next_pre[r * 4 + 3] = 0.05f;
    for (int c = 0; c < 4; ++c) {
        post[r * 4 + c] = 1.0f + 0.01f * c + 0.002f * h0;
        for (int k = 0; k < 4; ++k)
            comb[r * 16 + c * 4 + k] = (c == k ? 0.55f : 0.05f) + 0.001f * h0;
    }
}
__global__ void mock_post_next_k(const bf16* branch, const bf16* residual, const float* post,
                                 const float* comb, bf16* out_h, const float* next_pre,
                                 const bf16* next_rms, bf16* out_next, int M) {
    const int r = blockIdx.x;
    if (r >= M) return;
    for (int d = threadIdx.x; d < HIDDEN_DIM; d += blockDim.x) {
        float out4[4];
        for (int c = 0; c < 4; ++c) {
            float v = post[r * 4 + c] * __bfloat162float(branch[(size_t)r * HIDDEN_DIM + d]);
            for (int k = 0; k < 4; ++k)
                v += comb[r * 16 + c * 4 + k] *
                     __bfloat162float(residual[((size_t)r * 4 + k) * HIDDEN_DIM + d]);
            out4[c] = __bfloat162float(__float2bfloat16_rn(v));
            out_h[((size_t)r * 4 + c) * HIDDEN_DIM + d] = __float2bfloat16_rn(out4[c]);
        }
        if (out_next && next_pre) {
            float v = 0.0f;
            if (next_rms) {
                for (int c = 0; c < 4; ++c)
                    v += next_pre[r * 4 + c] * out4[c] *
                         __bfloat162float(next_rms[d]);
            } else {
                v = out4[0] * 0.7f + out4[1] * 0.3f;
            }
            out_next[(size_t)r * HIDDEN_DIM + d] = __float2bfloat16_rn(v);
        }
    }
}
__global__ void mock_fill_bf16_k(bf16* p, size_t n, float v) {
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n) p[i] = __float2bfloat16_rn(v);
}
__global__ void mock_fill_bf16_pattern_k(bf16* p, size_t n, uint32_t seed) {
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint32_t x = uint32_t(i) * 2654435761u ^ seed;
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15;
    p[i] = __float2bfloat16_rn(float(int(x & 1023u) - 512) / 4096.0f);
}

// ---------------------------------------------------------------------------
// Minimal mocks for dependency classes referenced by dspark_drafter.cu.
// ---------------------------------------------------------------------------
struct Fp8GemmWorkspace::Impl {
    uint8_t* act_fp8 = nullptr;
    uint8_t* act_scale = nullptr;
    int rows = 0;
};
Fp8GemmWorkspace::Fp8GemmWorkspace() : impl_(new Impl()) {}
Fp8GemmWorkspace::~Fp8GemmWorkspace() { shutdown(); delete impl_; impl_ = nullptr; }
cudaError_t Fp8GemmWorkspace::init(int max_rows, int, int) {
    if (!impl_) return cudaErrorInvalidValue;
    if (impl_->act_fp8) { cudaFree(impl_->act_fp8); impl_->act_fp8 = nullptr; }
    if (impl_->act_scale) { cudaFree(impl_->act_scale); impl_->act_scale = nullptr; }
    impl_->rows = max_rows;
    cudaError_t e = cudaMalloc(&impl_->act_fp8, (size_t)max_rows * 16384);
    if (e != cudaSuccess) return e;
    e = cudaMalloc(&impl_->act_scale, (size_t)max_rows * 512);
    if (e != cudaSuccess) return e;
    return cudaSuccess;
}
void Fp8GemmWorkspace::shutdown() {
    if (!impl_) return;
    if (impl_->act_fp8) { cudaFree(impl_->act_fp8); impl_->act_fp8 = nullptr; }
    if (impl_->act_scale) { cudaFree(impl_->act_scale); impl_->act_scale = nullptr; }
}
cudaError_t Fp8GemmWorkspace::quantize_inplace_fp8_grid(bf16*, int, int, cudaStream_t) {
    return cudaSuccess;
}
uint8_t* Fp8GemmWorkspace::act_fp8_buf() const { return impl_ ? impl_->act_fp8 : nullptr; }
uint8_t* Fp8GemmWorkspace::act_scale_buf() const { return impl_ ? impl_->act_scale : nullptr; }
cudaError_t Fp8GemmWorkspace::gemm_bf16_out(const bf16* x, const Fp8Block32Mat& w, bf16* y,
                                            int M, cudaStream_t s) {
    const int total = M * w.rows;
    mock_gemm_bf16_k<<<(total + 255) / 256, 256, 0, s>>>(x, y, w.cols, w.rows, M);
    return cudaGetLastError();
}
cudaError_t Fp8GemmWorkspace::gemm_bf16_out_reuse(const Fp8Block32Mat& w, bf16* y,
                                                  int M, cudaStream_t s) {
    // Not exercised in the fused wqkv_a path; deterministic zeros.
    mock_fill_bf16_k<<<(M * w.rows * 2 + 255) / 256, 256, 0, s>>>(y, size_t(M) * w.rows, 0.f);
    return cudaGetLastError();
}
cudaError_t Fp8GemmWorkspace::gemm_bf16_out_reuse_if_needed(const Fp8Block32Mat& w, bf16* y,
        int M, const DeviceStepState*, int, cudaStream_t s) {
    return gemm_bf16_out_reuse(w, y, M, s);
}
cudaError_t Fp8GemmWorkspace::gemm_f32_out(const bf16* x, const Fp8Block32Mat& w, float* y,
                                           int M, cudaStream_t s) {
    const int total = M * w.rows;
    mock_gemm_f32_k<<<(total + 255) / 256, 256, 0, s>>>(x, y, w.cols, w.rows, M);
    return cudaGetLastError();
}
cudaError_t Fp8GemmWorkspace::grouped_woa_prequant_bf16(const Fp8Block32Mat& w, bf16* y,
                                                        int M, int g_local,
                                                        cudaStream_t s) {
    const int total = M * g_local * O_LORA_RANK;
    mock_grouped_woa_k<<<(total + 255) / 256, 256, 0, s>>>(
        act_fp8_buf(), y, w.cols * g_local, g_local, M);
    return cudaGetLastError();
}

// ---- Mxfp4MoeWorkspace mock ----
struct Mxfp4MoeWorkspace::Impl { int x = 0; };
Mxfp4MoeWorkspace::Mxfp4MoeWorkspace() : impl_(new Impl()) {}
Mxfp4MoeWorkspace::~Mxfp4MoeWorkspace() { delete impl_; impl_ = nullptr; }
cudaError_t Mxfp4MoeWorkspace::init(int max_rows, int, bool) {
    (void)max_rows;
    return cudaSuccess;
}
void Mxfp4MoeWorkspace::shutdown() {}
cudaError_t Mxfp4MoeWorkspace::forward_mtp(const bf16* x, const LayerMoeWeights&,
                                           Fp8GemmWorkspace&, float* out, int rows,
                                           cudaStream_t s, bool) {
    const int total = rows * HIDDEN_DIM;
    mock_moe_k<<<(total + 255) / 256, 256, 0, s>>>(x, out, rows);
    return cudaGetLastError();
}
cudaError_t Mxfp4MoeWorkspace::forward_mtp_overlap(const bf16* x, const LayerMoeWeights& moe,
                                                   Fp8GemmWorkspace& fp8, float* out, int rows,
                                                   cudaStream_t s, cudaStream_t, cudaEvent_t,
                                                   cudaEvent_t) {
    return forward_mtp(x, moe, fp8, out, rows, s, false);
}

// ---- NsaMhcState mock ----
struct NsaMhcState::Impl {
    bf16* rings[NUM_MTP_LAYERS] = {};
    int active_slot = 0;
};
NsaMhcState::NsaMhcState() : impl_(new Impl()) {}
NsaMhcState::~NsaMhcState() { shutdown(); delete impl_; impl_ = nullptr; }
cudaError_t NsaMhcState::init(int, int, int, int, bool, const V2RankMap*, int, int) {
    for (int i = 0; i < NUM_MTP_LAYERS; ++i) {
        if (!impl_->rings[i]) {
            cudaError_t e = cudaMalloc(reinterpret_cast<void**>(&impl_->rings[i]),
                                       (size_t)WINDOW_SIZE * HEAD_DIM * sizeof(bf16));
            if (e != cudaSuccess) return e;
            e = cudaMemset(impl_->rings[i], 0,
                           (size_t)WINDOW_SIZE * HEAD_DIM * sizeof(bf16));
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
void NsaMhcState::select_slot(int slot) { if (impl_) impl_->active_slot = slot < 0 ? 0 : slot; }
int NsaMhcState::selected_slot() const { return impl_ ? impl_->active_slot : 0; }
bf16* NsaMhcState::mtp_window_ring(int mtp_idx_0_to_2) {
    if (!impl_ || mtp_idx_0_to_2 < 0 || mtp_idx_0_to_2 >= NUM_MTP_LAYERS) return nullptr;
    return impl_->rings[mtp_idx_0_to_2];
}
const float* NsaMhcState::mtp_freqs_cos_sin() const { return nullptr; }
cudaError_t NsaMhcState::mhc_compute_coeffs(const bf16* h_stream, const float*, const float*,
                                            const float*, float* out_next_pre, float* out_post,
                                            float* out_comb, int M, cudaStream_t s) {
    mock_mhc_coeffs_k<<<M, 1, 0, s>>>(h_stream, out_next_pre, out_post, out_comb, M);
    return cudaGetLastError();
}
cudaError_t NsaMhcState::mhc_post_and_next_collapse(
        const bf16* branch, const bf16* residual, const float* post, const float* comb,
        bf16* out_h, const float* next_pre_mix, const bf16* next_rms_weight,
        bf16* out_next_x_norm, bf16*, int, int M, cudaStream_t s, const bf16*,
        uint8_t*, uint8_t*, uint8_t*, uint8_t*, int) {
    mock_post_next_k<<<M, 256, 0, s>>>(branch, residual, post, comb, out_h, next_pre_mix,
                                       next_rms_weight, out_next_x_norm, M);
    return cudaGetLastError();
}

// ---- Tp3RdmaComm mock (single-rank identity collectives; deterministic) ----
struct Tp3RdmaComm::Impl { int x = 0; };
Tp3RdmaComm::Tp3RdmaComm() : impl_(new Impl()) {}
Tp3RdmaComm::~Tp3RdmaComm() { delete impl_; impl_ = nullptr; }
bool Tp3RdmaComm::init(int rank, const char*, int, bool sim_loopback, int tp_size,
                       uint32_t*, int) {
    rank_ = rank; sim_ = sim_loopback; (void)tp_size;
    return impl_ != nullptr;
}
void Tp3RdmaComm::shutdown() {}
bool Tp3RdmaComm::sp4() const { return false; }
cudaError_t Tp3RdmaComm::allreduce_bf16(const bf16* src, bf16* dst, int count_elems,
                                        cudaStream_t s) {
    return cudaMemcpyAsync(dst, src, (size_t)count_elems * sizeof(bf16),
                           cudaMemcpyDeviceToDevice, s);
}
cudaError_t Tp3RdmaComm::allreduce_f32_to_bf16(const float* src, bf16* dst,
                                               int count_elems, cudaStream_t s) {
    mock_f32_to_bf16_k<<<(count_elems + 255) / 256, 256, 0, s>>>(src, dst, count_elems);
    return cudaGetLastError();
}
cudaError_t Tp3RdmaComm::allreduce_rank_f32(const float* src, bf16* dst, int count_elems,
                                            cudaStream_t s, const bf16*) {
    return allreduce_f32_to_bf16(src, dst, count_elems, s);
}
cudaError_t Tp3RdmaComm::allreduce_f32_inplace(float*, int, cudaStream_t) {
    return cudaSuccess;
}

// ---------------------------------------------------------------------------
// Synthetic model + test
// ---------------------------------------------------------------------------
static void fill_dev_bf16(bf16* p, size_t n, float v, cudaStream_t s) {
    mock_fill_bf16_k<<<(unsigned)((n + 255) / 256), 256, 0, s>>>(p, n, v);
    CK(cudaGetLastError());
}
static void fill_dev_bf16_pattern(bf16* p, size_t n, uint32_t seed, cudaStream_t s) {
    mock_fill_bf16_pattern_k<<<(unsigned)((n + 255) / 256), 256, 0, s>>>(p, n, seed);
    CK(cudaGetLastError());
}

int main() {
    setenv("DSV41_DRAFT_DYN", "1", 1);
    setenv("DSV41_INVARIANT_FP8", "1", 1);
    setenv("DSV41_DRAFT_HEAD4", "0", 1);
    setenv("DSV41_DRAFT_FP4", "0", 1);
    cudaStream_t stream = nullptr;
    CK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    const int tp_rank = 0, tp_size = 3, bs = 7;
    const int heads_local = tp_heads_count(0, 3);      // 24
    const int groups_local = tp_o_groups_count(0, 3);  // 3
    const int vocab_shard = tp_vocab_shard(3);         // 43104

    ResidentModelWeights model{};
    for (int l = 0; l < TOTAL_LAYERS; ++l) model.layers[l] = LayerWeights{};
    model.tp_rank = tp_rank;
    model.tp_size = tp_size;

    bf16* d_embed = nullptr;
    bf16* d_markov_embed = nullptr;
    bf16* d_markov_head = nullptr;
    bf16* d_conf_proj = nullptr;
    CK(cudaMalloc(&d_embed, (size_t)VOCAB_SIZE * HIDDEN_DIM * sizeof(bf16)));
    CK(cudaMemset(d_embed, 0, (size_t)VOCAB_SIZE * HIDDEN_DIM * sizeof(bf16)));
    CK(cudaMalloc(&d_markov_embed, (size_t)VOCAB_SIZE * DSPARK_MARKOV_RANK * sizeof(bf16)));
    CK(cudaMemset(d_markov_embed, 0, (size_t)VOCAB_SIZE * DSPARK_MARKOV_RANK * sizeof(bf16)));
    CK(cudaMalloc(&d_markov_head, (size_t)vocab_shard * DSPARK_MARKOV_RANK * sizeof(bf16)));
    CK(cudaMalloc(&d_conf_proj, (size_t)(HIDDEN_DIM + DSPARK_MARKOV_RANK) * sizeof(bf16)));
    fill_dev_bf16_pattern(d_markov_head, (size_t)vocab_shard * DSPARK_MARKOV_RANK, 0x1234u, stream);
    fill_dev_bf16(d_conf_proj, HIDDEN_DIM + DSPARK_MARKOV_RANK, 0.001f, stream);
    // Nonzero embed rows for anchors and the noise token.
    for (int tok : {42, 99, DSPARK_NOISE_TOKEN}) {
        fill_dev_bf16_pattern(d_embed + (size_t)tok * HIDDEN_DIM, HIDDEN_DIM,
                              uint32_t(tok * 97), stream);
    }
    model.embed = d_embed;
    model.dspark.markov_embed = d_markov_embed;
    model.dspark.markov_head_tp = d_markov_head;
    model.dspark.confidence_proj = d_conf_proj;
    model.lm_head_tp.rows = vocab_shard;
    model.lm_head_tp.cols = HIDDEN_DIM;
    model.lm_head_tp.weight = reinterpret_cast<const uint8_t*>(0x1);
    model.lm_head_tp.scale = reinterpret_cast<const uint8_t*>(0x1);

    bf16* d_final_norm = nullptr;
    CK(cudaMalloc(&d_final_norm, HIDDEN_DIM * sizeof(bf16)));
    fill_dev_bf16(d_final_norm, HIDDEN_DIM, 1.0f, stream);
    model.dspark.final_norm = d_final_norm;
    // Wave 37B: mock seed_rings weights (gemm mocks only use shape fields).
    model.dspark.main_proj = {reinterpret_cast<const uint8_t*>(0x1),
                              reinterpret_cast<const uint8_t*>(0x1), nullptr,
                              HIDDEN_DIM, 3 * HIDDEN_DIM, 0, 0};
    model.dspark.main_norm = d_final_norm;

    bf16* d_sink = nullptr;
    CK(cudaMalloc(&d_sink, HIDDEN_DIM * sizeof(float)));
    CK(cudaMemset(d_sink, 0, HIDDEN_DIM * sizeof(float))); // used as attn_sink (float)

    for (int mtp = 0; mtp < NUM_MTP_LAYERS; ++mtp) {
        const int layer = NUM_LAYERS + mtp;
        LayerWeights& lw = model.layers[layer];
        auto alloc_bf16 = [&](size_t n, float v) {
            bf16* p = nullptr;
            CK(cudaMalloc(&p, n * sizeof(bf16)));
            fill_dev_bf16(p, n, v, stream);
            return p;
        };
        lw.attn_norm = alloc_bf16(HIDDEN_DIM, 1.0f);
        lw.ffn_norm = alloc_bf16(HIDDEN_DIM, 1.0f);
        lw.attn.q_norm = alloc_bf16(Q_LORA_RANK, 1.0f);
        lw.attn.kv_norm = alloc_bf16(HEAD_DIM, 1.0f);
        lw.attn.attn_sink = reinterpret_cast<const float*>(d_sink);
        lw.attn.wqkv_a = {reinterpret_cast<const uint8_t*>(0x1),
                          reinterpret_cast<const uint8_t*>(0x1), nullptr,
                          Q_LORA_RANK + HEAD_DIM, HIDDEN_DIM, 0, 0};
        lw.attn.wq_b = {reinterpret_cast<const uint8_t*>(0x1),
                        reinterpret_cast<const uint8_t*>(0x1), nullptr,
                        heads_local * HEAD_DIM, Q_LORA_RANK, 0, 0};
        lw.attn.wo_a = {reinterpret_cast<const uint8_t*>(0x1),
                        reinterpret_cast<const uint8_t*>(0x1), nullptr,
                        groups_local * O_LORA_RANK, 4096, 0, 0};
        lw.attn.wo_b = {reinterpret_cast<const uint8_t*>(0x1),
                        reinterpret_cast<const uint8_t*>(0x1), nullptr,
                        HIDDEN_DIM, groups_local * O_LORA_RANK, 0, 0};
        lw.attn.wkv = {reinterpret_cast<const uint8_t*>(0x1),
                       reinterpret_cast<const uint8_t*>(0x1), nullptr,
                       HEAD_DIM, HIDDEN_DIM, 0, 0};
        lw.attn.compress_ratio = 0;
    }

    NsaMhcState nsa;
    CK(nsa.init(tp_rank, 1024, 64, tp_size));
    Fp8GemmWorkspace fp8;
    CK(fp8.init(64, 15360, 32768));
    Mxfp4MoeWorkspace moe;
    CK(moe.init(64, tp_size, false));
    Tp3RdmaComm comm;
    CK(comm.init(tp_rank, "", 0, true, tp_size) ? cudaSuccess : cudaErrorInvalidValue);
    nsa.select_slot(0);

    DSparkTp3Drafter drafter;
    CK(drafter.init(tp_rank, 1024, tp_size, bs));

    const int32_t anchor_tok = 42;
    const int32_t anchor_pos = 50;
    CK(drafter.reset(stream));
    CK(cudaStreamSynchronize(stream));

    // Single-slot draft_block5 reference (rows chosen by DYN=1 -> 5).
    int32_t tok_single[DSPARK_MAX_BLOCK];
    float conf_single[DSPARK_MAX_BLOCK];
    for (int i = 0; i < DSPARK_MAX_BLOCK; ++i) { tok_single[i] = -99; conf_single[i] = 0.f; }
    CK(drafter.draft_block5(anchor_tok, anchor_pos, nullptr, model, nsa, fp8, moe, comm,
                            tok_single, conf_single, stream, nullptr, nullptr, nullptr,
                            nullptr, nullptr, nullptr, 0, 0, 0.0f, false));
    CK(cudaStreamSynchronize(stream));

    // draft_block_batch with n_slots = 1, rows_per_slot = 5.
    CK(drafter.reset(stream));
    int32_t bank = 0;
    int32_t tok_batch[DSPARK_MAX_BLOCK];
    for (int i = 0; i < DSPARK_MAX_BLOCK; ++i) tok_batch[i] = -99;
    CK(drafter.draft_block_batch(1, &anchor_tok, &anchor_pos, &bank, 5, model, nsa, fp8,
                                 moe, comm, tok_batch, stream, false));
    CK(cudaStreamSynchronize(stream));

    int32_t tok_two[2 * 5];
    int32_t anchors2[2] = {42, 99};
    int32_t apos2[2] = {50, 80};
    int32_t banks2[2] = {0, 0};
    for (int i = 0; i < 10; ++i) tok_two[i] = -99;
    CK(drafter.draft_block_batch(2, anchors2, apos2, banks2, 5, model, nsa, fp8, moe, comm,
                                 tok_two, stream, false));
    CK(cudaStreamSynchronize(stream));

    printf("single draft_block5      : [%d,%d,%d,%d,%d]\n",
           tok_single[0], tok_single[1], tok_single[2], tok_single[3], tok_single[4]);
    printf("batch(1) draft_block_batch: [%d,%d,%d,%d,%d]\n",
           tok_batch[0], tok_batch[1], tok_batch[2], tok_batch[3], tok_batch[4]);
    printf("batch(2) slot0=[%d,%d,%d,%d,%d] slot1=[%d,%d,%d,%d,%d]\n",
           tok_two[0], tok_two[1], tok_two[2], tok_two[3], tok_two[4],
           tok_two[5], tok_two[6], tok_two[7], tok_two[8], tok_two[9]);
    bool same = true;
    for (int i = 0; i < 5; ++i)
        if (tok_batch[i] != tok_single[i]) same = false;
    if (!same) {
        printf("FAIL: draft_block_batch(1) tokens differ from draft_block5\n");
        return 1;
    }
    printf("PASS: draft_block_batch(1) is bit-identical to draft_block5 (%d,%d,%d,%d,%d)\n",
           tok_batch[0], tok_batch[1], tok_batch[2], tok_batch[3], tok_batch[4]);

    // Wave 36: verify the CUDA-graphed draft_block_batch matches eager 0-diff.
    int32_t tok_graph1[DSPARK_MAX_BLOCK];
    for (int i = 0; i < DSPARK_MAX_BLOCK; ++i) tok_graph1[i] = -99;
    CK(drafter.reset(stream));
    CK(drafter.draft_block_batch(1, &anchor_tok, &anchor_pos, &bank, 5, model, nsa, fp8,
                                 moe, comm, tok_graph1, stream, false));
    CK(cudaStreamSynchronize(stream));
    int32_t tok_graph2[2 * 5];
    for (int i = 0; i < 10; ++i) tok_graph2[i] = -99;
    CK(drafter.draft_block_batch(2, anchors2, apos2, banks2, 5, model, nsa, fp8, moe, comm,
                                 tok_graph2, stream, false));
    CK(cudaStreamSynchronize(stream));
    setenv("DSV41_DSPARK_BATCH_EAGER", "1", 1);
    int32_t tok_eager1[DSPARK_MAX_BLOCK];
    for (int i = 0; i < DSPARK_MAX_BLOCK; ++i) tok_eager1[i] = -99;
    CK(drafter.reset(stream));
    CK(drafter.draft_block_batch(1, &anchor_tok, &anchor_pos, &bank, 5, model, nsa, fp8,
                                 moe, comm, tok_eager1, stream, false));
    CK(cudaStreamSynchronize(stream));
    int32_t tok_eager2[2 * 5];
    for (int i = 0; i < 10; ++i) tok_eager2[i] = -99;
    CK(drafter.draft_block_batch(2, anchors2, apos2, banks2, 5, model, nsa, fp8, moe, comm,
                                 tok_eager2, stream, false));
    CK(cudaStreamSynchronize(stream));
    unsetenv("DSV41_DSPARK_BATCH_EAGER");
    bool graph_same = true;
    for (int i = 0; i < 5; ++i) if (tok_graph1[i] != tok_eager1[i]) graph_same = false;
    for (int i = 0; i < 10; ++i) if (tok_graph2[i] != tok_eager2[i]) graph_same = false;
    if (!graph_same) {
        printf("FAIL: graphed draft_block_batch differs from eager (b1 %d/%d/%d/%d/%d vs %d/%d/%d/%d/%d)\n",
               tok_graph1[0],tok_graph1[1],tok_graph1[2],tok_graph1[3],tok_graph1[4],
               tok_eager1[0],tok_eager1[1],tok_eager1[2],tok_eager1[3],tok_eager1[4]);
        return 1;
    }
    printf("PASS: graphed draft_block_batch is 0-diff bit-identical to eager for batch(1) and batch(2)\n");

    // Wave 37B: rows_per_slot=2 (k=2) batch drafting is deterministic and
    // graphed == eager (mock GEMM values are row-index dependent, so compare
    // the same packed layout across eager/graphed rather than n_slots=1).
    {
        int32_t small2[2 * 2] = {-1, -1, -1, -1};
        CK(drafter.draft_block_batch(2, anchors2, apos2, banks2, 2, model, nsa, fp8, moe, comm,
                                     small2, stream, false));
        CK(cudaStreamSynchronize(stream));
        setenv("DSV41_DSPARK_BATCH_EAGER", "1", 1);
        int32_t small2e[2 * 2] = {-1, -1, -1, -1};
        CK(drafter.draft_block_batch(2, anchors2, apos2, banks2, 2, model, nsa, fp8, moe, comm,
                                     small2e, stream, false));
        CK(cudaStreamSynchronize(stream));
        unsetenv("DSV41_DSPARK_BATCH_EAGER");
        bool ok = true;
        for (int j = 0; j < 4; ++j) if (small2[j] != small2e[j]) ok = false;
        for (int j = 0; j < 4; ++j) if (small2[j] < 0) ok = false;
        if (!ok) {
            printf("FAIL: rows=2 graph [%d,%d|%d,%d] vs eager [%d,%d|%d,%d]\n",
                   small2[0], small2[1], small2[2], small2[3],
                   small2e[0], small2e[1], small2e[2], small2e[3]);
            return 1;
        }
        printf("PASS: draft_block_batch rows=2 graphed==eager 0-diff (%d,%d | %d,%d)\n",
               small2[0], small2[1], small2[2], small2[3]);
    }

    // Wave 37B: seed_rings_batch is 0-diff vs per-slot seed_rings.
    {
        const int NSL = 3, R = 2;
        const size_t tap_elems = (size_t)R * 15360;
        std::vector<bf16*> s_taps(NSL);
        for (int i = 0; i < NSL; ++i) {
            CK(cudaMalloc(&s_taps[i], tap_elems * sizeof(bf16)));
            fill_dev_bf16_pattern(s_taps[i], tap_elems, 0x5500u + uint32_t(i) * 17u, stream);
        }
        const int spos[NSL] = {0, 40, 80};
        const int rows[NSL] = {R, R, R};
        const int banks[NSL] = {0, 1, 2};
        const size_t ring_elems = (size_t)WINDOW_SIZE * HEAD_DIM;
        std::vector<std::vector<uint16_t>> ref_rings(NUM_MTP_LAYERS);
        // Reference: per-slot seed_rings into the mock (shared) rings.
        for (int m = 0; m < NUM_MTP_LAYERS; ++m) {
            bf16* ring = nsa.mtp_window_ring(m);
            CK(cudaMemset(ring, 0, ring_elems * sizeof(bf16)));
        }
        for (int i = 0; i < NSL; ++i)
            CK(drafter.seed_rings(s_taps[i], model, nsa, fp8, spos[i], rows[i], stream));
        CK(cudaStreamSynchronize(stream));
        for (int m = 0; m < NUM_MTP_LAYERS; ++m) {
            ref_rings[m].resize(ring_elems);
            CK(cudaMemcpy(ref_rings[m].data(), nsa.mtp_window_ring(m),
                          ring_elems * sizeof(bf16), cudaMemcpyDeviceToHost));
        }
        // Batched seeding writes all slots in one pass.
        for (int m = 0; m < NUM_MTP_LAYERS; ++m)
            CK(cudaMemset(nsa.mtp_window_ring(m), 0, ring_elems * sizeof(bf16)));
        CK(drafter.seed_rings_batch(NSL, banks, s_taps.data(), spos, rows, model, nsa, fp8, stream));
        CK(cudaStreamSynchronize(stream));
        long long diffs = 0;
        for (int m = 0; m < NUM_MTP_LAYERS; ++m) {
            std::vector<uint16_t> got(ring_elems);
            CK(cudaMemcpy(got.data(), nsa.mtp_window_ring(m),
                          ring_elems * sizeof(bf16), cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < ring_elems; ++i)
                if (got[i] != ref_rings[m][i]) ++diffs;
        }
        if (diffs != 0) { printf("FAIL: seed_rings_batch diffs=%lld\n", diffs); return 1; }
        printf("PASS: seed_rings_batch 0-diff vs per-slot seed_rings (%d slots)\n", NSL);
        for (int i = 0; i < NSL; ++i) cudaFree(s_taps[i]);
    }

    // Timing (mock-weight kernels: measures launch/graph overhead + row scaling).
    auto bench = [&](auto fn, int reps) {
        fn();
        CK(cudaStreamSynchronize(stream));
        cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
        CK(cudaEventRecord(a, stream));
        for (int i = 0; i < reps; ++i) fn();
        CK(cudaEventRecord(b, stream));
        CK(cudaEventSynchronize(b));
        float ms = 0.f; CK(cudaEventElapsedTime(&ms, a, b));
        CK(cudaEventDestroy(a)); CK(cudaEventDestroy(b));
        return double(ms) / reps;
    };
    const int reps = 20;
    double ms_single = bench([&] {
        CK(drafter.draft_block5(anchor_tok, anchor_pos, nullptr, model, nsa, fp8, moe, comm,
                                tok_single, conf_single, stream, nullptr, nullptr, nullptr,
                                nullptr, nullptr, nullptr, 0, 0, 0.0f, false));
    }, reps);
    double ms_b1 = bench([&] {
        CK(drafter.draft_block_batch(1, &anchor_tok, &anchor_pos, &bank, 5, model, nsa, fp8,
                                     moe, comm, tok_batch, stream, false));
    }, reps);
    int32_t anchors8[8], apos8[8], banks8[8];
    for (int i = 0; i < 8; ++i) { anchors8[i] = (i & 1) ? 99 : 42; apos8[i] = 50 + i * 16; banks8[i] = i; }
    std::vector<int32_t> tok8(8 * 5, -1);
    double ms_b8 = bench([&] {
        CK(drafter.draft_block_batch(8, anchors8, apos8, banks8, 5, model, nsa, fp8, moe, comm,
                                     tok8.data(), stream, false));
    }, reps);
    const double ms_8_single = 8.0 * ms_single;
    printf("BENCH mock DSpark: draft_block5=%.3f ms, batch(1)=%.3f ms, "
           "8x draft_block5=%.3f ms vs batch(8)=%.3f ms (%.2fx fewer launch/graph passes)\n",
           ms_single, ms_b1, ms_8_single, ms_b8, ms_8_single / (ms_b8 > 1e-9 ? ms_b8 : 1e-9));
    return 0;
}
