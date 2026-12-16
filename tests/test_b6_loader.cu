// Standalone GPU unit test for Tp3WeightLoader.
#include "dsv41_aldrise.cuh"

#include <cuda_runtime.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace aldrise_dsv41 {

// Test-only stubs for Module 2 static scale-packing helpers (real impl lives in
// kernels_fp8_sm12x.cu, which is not linked into this standalone loader test).
size_t Fp8GemmWorkspace::lt_packed_scale_bytes(int rows, int cols) {
    size_t n = (size_t)((rows + 31) / 32) * (size_t)(cols / 32);
    return (n + 15ull) & ~15ull;
}

cudaError_t Fp8GemmWorkspace::pack_weight_scales_for_lt(const uint8_t* raw_scales,
                                                        uint8_t* dst_lt_scales,
                                                        int rows, int cols,
                                                        cudaStream_t s) {
    size_t n = (size_t)((rows + 31) / 32) * (size_t)(cols / 32);
    return cudaMemcpyAsync(dst_lt_scales, raw_scales, n,
                           cudaMemcpyDeviceToDevice, s);
}

} // namespace aldrise_dsv41

using namespace aldrise_dsv41;

static long read_mem_available_bytes() {
    FILE* f = fopen("/proc/meminfo", "r");
    if (!f) return -1;
    char line[256];
    long kb = -1;
    while (fgets(line, sizeof(line), f)) {
        if (sscanf(line, "MemAvailable: %ld", &kb) == 1) break;
    }
    fclose(f);
    return kb < 0 ? -1 : kb * 1024L;
}

static int g_failures = 0;
static void check(bool cond, const std::string& what) {
    if (!cond) {
        printf("[FAIL] %s\n", what.c_str());
        ++g_failures;
    } else {
        printf("[ OK ] %s\n", what.c_str());
    }
}

__global__ void byte_stats_kernel(const uint8_t* __restrict__ p, size_t n,
                                  unsigned long long* __restrict__ out) {
    unsigned long long nonzero = 0, ff = 0, sevenf = 0;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (size_t)gridDim.x * blockDim.x) {
        uint8_t b = p[i];
        if (b != 0) ++nonzero;
        if (b == 0xFFu) ++ff;
        if (b == 0x7Fu) ++sevenf;
    }
    __shared__ unsigned long long s[4];
    if (threadIdx.x == 0) { s[0] = 0; s[1] = 0; s[2] = 0; }
    __syncthreads();
    atomicAdd(&s[0], nonzero);
    atomicAdd(&s[1], ff);
    atomicAdd(&s[2], sevenf);
    __syncthreads();
    if (threadIdx.x == 0) {
        atomicAdd(&out[0], s[0]);
        atomicAdd(&out[1], s[1]);
        atomicAdd(&out[2], s[2]);
    }
}

__global__ void bf16_stats_kernel(const __nv_bfloat16* __restrict__ p, size_t n,
                                  unsigned long long* __restrict__ out) {
    unsigned long long nonfinite = 0, nonzero = 0;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (size_t)gridDim.x * blockDim.x) {
        float f = __bfloat162float(p[i]);
        if (!isfinite(f)) ++nonfinite;
        if (f != 0.0f) ++nonzero;
    }
    __shared__ unsigned long long s[4];
    if (threadIdx.x == 0) { s[0] = 0; s[1] = 0; }
    __syncthreads();
    atomicAdd(&s[0], nonfinite);
    atomicAdd(&s[1], nonzero);
    __syncthreads();
    if (threadIdx.x == 0) {
        atomicAdd(&out[0], s[0]);
        atomicAdd(&out[1], s[1]);
    }
}

__global__ void f32_stats_kernel(const float* __restrict__ p, size_t n,
                                 unsigned long long* __restrict__ out) {
    unsigned long long nonfinite = 0, nonzero = 0;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (size_t)gridDim.x * blockDim.x) {
        float f = p[i];
        if (!isfinite(f)) ++nonfinite;
        if (f != 0.0f) ++nonzero;
    }
    __shared__ unsigned long long s[4];
    if (threadIdx.x == 0) { s[0] = 0; s[1] = 0; }
    __syncthreads();
    atomicAdd(&s[0], nonfinite);
    atomicAdd(&s[1], nonzero);
    __syncthreads();
    if (threadIdx.x == 0) {
        atomicAdd(&out[0], s[0]);
        atomicAdd(&out[1], s[1]);
    }
}

struct ByteStats { unsigned long long nonzero = 0, ff = 0, sevenf = 0; };
struct FloatStats { unsigned long long nonfinite = 0, nonzero = 0; };

static ByteStats scan_bytes(const uint8_t* dev, size_t n) {
    unsigned long long* dout = nullptr;
    cudaMalloc(&dout, 4 * sizeof(unsigned long long));
    cudaMemset(dout, 0, 4 * sizeof(unsigned long long));
    if (n > 0) byte_stats_kernel<<<256, 256>>>(dev, n, dout);
    unsigned long long h[4] = {0, 0, 0, 0};
    cudaMemcpy(h, dout, sizeof(h), cudaMemcpyDeviceToHost);
    cudaFree(dout);
    ByteStats st;
    st.nonzero = h[0]; st.ff = h[1]; st.sevenf = h[2];
    return st;
}

static FloatStats scan_bf16(const __nv_bfloat16* dev, size_t n) {
    unsigned long long* dout = nullptr;
    cudaMalloc(&dout, 4 * sizeof(unsigned long long));
    cudaMemset(dout, 0, 4 * sizeof(unsigned long long));
    if (n > 0) bf16_stats_kernel<<<256, 256>>>(dev, n, dout);
    unsigned long long h[4] = {0, 0, 0, 0};
    cudaMemcpy(h, dout, sizeof(h), cudaMemcpyDeviceToHost);
    cudaFree(dout);
    FloatStats st;
    st.nonfinite = h[0]; st.nonzero = h[1];
    return st;
}

static FloatStats scan_f32(const float* dev, size_t n) {
    unsigned long long* dout = nullptr;
    cudaMalloc(&dout, 4 * sizeof(unsigned long long));
    cudaMemset(dout, 0, 4 * sizeof(unsigned long long));
    if (n > 0) f32_stats_kernel<<<256, 256>>>(dev, n, dout);
    unsigned long long h[4] = {0, 0, 0, 0};
    cudaMemcpy(h, dout, sizeof(h), cudaMemcpyDeviceToHost);
    cudaFree(dout);
    FloatStats st;
    st.nonfinite = h[0]; st.nonzero = h[1];
    return st;
}

static void check_scale_mat(const Fp8Block32Mat& m, const char* name) {
    if (!m.weight || !m.scale || m.rows <= 0 || m.cols <= 0) {
        ++g_failures;
        printf("[FAIL] %s null/shape\n", name);
        return;
    }
    size_t sbytes = (size_t)((m.rows + 31) / 32) * (size_t)(m.cols / 32);
    ByteStats ss = scan_bytes(m.scale, sbytes);
    check(ss.ff == 0 && ss.nonzero > 0, std::string(name) + ".scale finite+nonzero");
    ByteStats ws = scan_bytes(m.weight, (size_t)m.rows * (size_t)m.cols);
    check(ws.sevenf == 0 && ws.ff == 0 && ws.nonzero > 0,
          std::string(name) + ".weight finite+nonzero");
    size_t ltbytes = Fp8GemmWorkspace::lt_packed_scale_bytes(m.rows, m.cols);
    if (ltbytes > 0) {
        check(m.lt_scale != nullptr, std::string(name) + ".lt_scale non-null");
        if (m.lt_scale) {
            ByteStats ls = scan_bytes(m.lt_scale, ltbytes);
            check(ls.ff == 0 && ls.nonzero > 0, std::string(name) + ".lt_scale populated");
        }
    }
}

int main(int argc, char** argv) {
    const char* env_mdir = std::getenv("ALDRISE_MODEL_DIR");
    const char* model_dir = env_mdir ? env_mdir : "./models/DeepSeek-V4.1-Flash-1214";
    int rank = 0;
    int layers = 2;
    bool load_mtp = true;
    if (argc > 1) model_dir = argv[1];
    if (argc > 2) rank = atoi(argv[2]);
    if (argc > 3) layers = atoi(argv[3]);
    if (argc > 4) load_mtp = atoi(argv[4]) != 0;

    const double min_free_gib = 10.0;
    long avail_start = read_mem_available_bytes();
    printf("=== Tp3WeightLoader test rank=%d layers=%d mtp=%d ===\n",
           rank, layers, (int)load_mtp);
    printf("MemAvailable start: %.2f GiB\n", (double)avail_start / (1024.0 * 1024.0 * 1024.0));

    cudaStream_t upload_stream = nullptr;
    cudaStreamCreateWithFlags(&upload_stream, cudaStreamNonBlocking);

    Tp3WeightLoader loader;
    ResidentModelWeights w;
    auto t0 = std::chrono::high_resolution_clock::now();
    bool ok = loader.load(model_dir, rank, &w, upload_stream, layers, load_mtp, min_free_gib);
    auto t1 = std::chrono::high_resolution_clock::now();
    double dt = std::chrono::duration<double>(t1 - t0).count();
    printf("load() returned %d in %.4f s\n", (int)ok, dt);
    check(ok, "load succeeded");
    if (!ok) return 1;
    check(dt < 4.0, "load time < 4.0 s for 2+3 layers");

    long avail_after = read_mem_available_bytes();
    printf("MemAvailable after load: %.2f GiB (slab=%.2f GiB)\n",
           (double)avail_after / (1024.0 * 1024.0 * 1024.0),
           (double)w.total_device_bytes / (1024.0 * 1024.0 * 1024.0));
    check(avail_after > (long)(min_free_gib * 1024.0 * 1024.0 * 1024.0),
          "MemAvailable >= min_free after load");

    int heads_count = tp3_heads_count(rank);
    int groups_count = tp3_o_groups_count(rank);

    check(w.embed != nullptr, "embed non-null");
    check(w.final_norm != nullptr, "final_norm non-null");
    check(w.lm_head_tp.rows == VOCAB_TP_SHARD && w.lm_head_tp.cols == HIDDEN_DIM,
          "lm_head_tp shape [43104,5120]");
    check(w.lm_head_tp.lt_scale != nullptr, "lm_head_tp.lt_scale non-null");

    for (int l = 0; l < layers; ++l) {
        const LayerWeights& L = w.layers[l];
        check(L.attn_norm != nullptr && L.ffn_norm != nullptr, "layer norm non-null");
        check(L.attn.attn_sink != nullptr, "attn_sink non-null");
        check(L.attn.wq_b.rows == heads_count * HEAD_DIM && L.attn.wq_b.cols == Q_LORA_RANK,
              "wq_b shape");
        check(L.attn.wo_a.rows == groups_count * O_LORA_RANK && L.attn.wo_a.cols == 4096,
              "wo_a shape");
        check(L.attn.wo_b.rows == HIDDEN_DIM && L.attn.wo_b.cols == groups_count * O_LORA_RANK,
              "wo_b shape");
        check(L.moe.shared_w1.rows == MOE_INTER_TP && L.moe.shared_w1.cols == HIDDEN_DIM,
              "shared_w1 shape");
        check(L.moe.shared_w2.rows == HIDDEN_DIM && L.moe.shared_w2.cols == MOE_INTER_TP,
              "shared_w2 shape");
        check(L.moe.routed.w1_weight != nullptr && L.moe.routed.w1_scale != nullptr &&
              L.moe.routed.w2_weight != nullptr && L.moe.routed.w2_scale != nullptr,
              "routed expert buffers non-null");
        check(L.moe.routed.num_experts == NUM_ROUTED_EXPERTS &&
              L.moe.routed.inter_dim == MOE_INTER_TP,
              "routed expert shape");
        check(L.moe.gate_weight != nullptr && L.moe.gate_bias != nullptr &&
              L.moe.gate_bias_vl != nullptr, "gate buffers non-null");
        if (l == 1) {
            check(L.engram.active && L.engram.slot == 0 && L.engram.wkv.weight != nullptr,
                  "layer 1 engram active");
        }
    }
    if (layers <= 2) {
        check(w.layers[2].attn_norm == nullptr, "unloaded layer 2 untouched");
    }
    if (layers > 2) {
        const LayerWeights& L2 = w.layers[2];
        check(L2.attn.has_compressor && L2.attn.compress_ratio == 2 &&
              L2.attn.comp_norm != nullptr && L2.attn.comp_wkv != nullptr &&
              L2.attn.comp_wgate != nullptr, "layer 2 compressor loaded (ratio 2 w/ wgate)");
        check(L2.attn.has_indexer && L2.attn.owns_index_k &&
              L2.attn.idx_wq_b.rows == INDEX_HEADS * INDEX_HEAD_DIM &&
              L2.attn.idx_wq_b.cols == Q_LORA_RANK &&
              L2.attn.idx_weights_proj != nullptr && L2.attn.idx_wk != nullptr &&
              L2.attn.idx_k_norm != nullptr, "layer 2 indexer loaded (owns k)");
        check_scale_mat(L2.attn.idx_wq_b, "L2.idx_wq_b");
    }

    // MTP layers 40..42
    if (load_mtp) {
        for (int i = 0; i < NUM_MTP_LAYERS; ++i) {
            const LayerWeights& L = w.layers[NUM_LAYERS + i];
            check(L.attn_norm != nullptr && L.attn.wq_b.rows == heads_count * HEAD_DIM,
                  "MTP layer attn loaded");
            check(L.moe.num_experts == DSPARK_ROUTED_EXPERTS &&
                  L.moe.topk == DSPARK_TOPK_EXPERTS &&
                  L.moe.routed.num_experts == DSPARK_ROUTED_EXPERTS,
                  "MTP layer 128 experts");
            check(L.moe.routed.w1_weight != nullptr && L.moe.routed.w2_scale != nullptr,
                  "MTP routed experts non-null");
        }
        check(w.dspark.main_proj.rows == HIDDEN_DIM && w.dspark.main_proj.cols == 3 * HIDDEN_DIM,
              "dspark main_proj shape");
        check(w.dspark.main_norm != nullptr && w.dspark.final_norm != nullptr &&
              w.dspark.markov_embed != nullptr && w.dspark.markov_head_tp != nullptr &&
              w.dspark.confidence_proj != nullptr,
              "dspark extras non-null");
        if (rank == 2) {
            size_t n = (size_t)32 * DSPARK_MARKOV_RANK;
            std::vector<uint16_t> tail(n);
            cudaMemcpy(tail.data(),
                       w.dspark.markov_head_tp + (size_t)(VOCAB_TP_SHARD - 32) * DSPARK_MARKOV_RANK,
                       n * 2, cudaMemcpyDeviceToHost);
            bool all_zero = true;
            for (uint16_t v : tail) if (v != 0) { all_zero = false; break; }
            check(all_zero, "rank2 markov_head_tp trailing 32 rows zero-padded");
        }
    }

    // Full stats checks on key tensors (scales + weights non-zero/finite)
    check_scale_mat(w.lm_head_tp, "lm_head_tp");
    {
        const LayerWeights& L0 = w.layers[0];
        check_scale_mat(L0.attn.wq_a, "L0.wq_a");
        check_scale_mat(L0.attn.wq_b, "L0.wq_b");
        check_scale_mat(L0.attn.wkv, "L0.wkv");
        check_scale_mat(L0.attn.wo_a, "L0.wo_a");
        check_scale_mat(L0.attn.wo_b, "L0.wo_b");
        check_scale_mat(L0.moe.shared_w1, "L0.shared_w1");
        check_scale_mat(L0.moe.shared_w2, "L0.shared_w2");
        check_scale_mat(L0.moe.shared_w3, "L0.shared_w3");
        FloatStats st = scan_bf16(L0.attn_norm, HIDDEN_DIM);
        check(st.nonfinite == 0 && st.nonzero > 0, "L0.attn_norm finite+nonzero");
        FloatStats gf = scan_bf16(L0.moe.gate_weight, (size_t)NUM_ROUTED_EXPERTS * HIDDEN_DIM);
        check(gf.nonfinite == 0 && gf.nonzero > 0, "L0.gate_weight finite+nonzero");
        FloatStats mf = scan_f32(L0.mhc.hc_attn_fn, (size_t)HC_MIX_DIM * HC_FLAT_DIM);
        check(mf.nonfinite == 0 && mf.nonzero > 0, "L0.hc_attn_fn finite+nonzero");

        size_t ecount = NUM_ROUTED_EXPERTS;
        size_t w1_bytes = ecount * (size_t)MOE_INTER_TP * (HIDDEN_DIM / 2);
        size_t w1s_bytes = ecount * (size_t)MOE_INTER_TP * (HIDDEN_DIM / 32);
        size_t w2_bytes = ecount * (size_t)HIDDEN_DIM * (MOE_INTER_TP / 2);
        size_t w2s_bytes = ecount * (size_t)HIDDEN_DIM * (MOE_INTER_TP / 32);
        ByteStats s1 = scan_bytes(L0.moe.routed.w1_scale, w1s_bytes);
        check(s1.ff == 0 && s1.nonzero > 0, "L0.routed w1_scale finite+nonzero");
        ByteStats s2 = scan_bytes(L0.moe.routed.w2_scale, w2s_bytes);
        check(s2.ff == 0 && s2.nonzero > 0, "L0.routed w2_scale finite+nonzero");
        ByteStats w1 = scan_bytes(L0.moe.routed.w1_weight, w1_bytes);
        check(w1.nonzero > w1_bytes / 4, "L0.routed w1_weight nonzero");
        ByteStats w2 = scan_bytes(L0.moe.routed.w2_weight, w2_bytes);
        check(w2.nonzero > w2_bytes / 4, "L0.routed w2_weight nonzero");
    }
    if (layers > 1) {
        const LayerWeights& E1 = w.layers[1];
        check_scale_mat(E1.engram.wkv, "L1.engram.wkv");
        FloatStats qs = scan_bf16(E1.engram.q_weight, (size_t)HC_MULT * HIDDEN_DIM);
        FloatStats ks = scan_bf16(E1.engram.k_weight, (size_t)HC_MULT * HIDDEN_DIM);
        check(qs.nonfinite == 0 && qs.nonzero > 0, "L1.engram.q_weight finite+nonzero");
        check(ks.nonfinite == 0 && ks.nonzero > 0, "L1.engram.k_weight finite+nonzero");
    }
    if (load_mtp) {
        check_scale_mat(w.dspark.main_proj, "dspark.main_proj");
        FloatStats eb = scan_bf16(w.embed, (size_t)VOCAB_SIZE * HIDDEN_DIM);
        check(eb.nonfinite == 0 && eb.nonzero > 0, "embed finite+nonzero");
        FloatStats me = scan_bf16(w.dspark.markov_embed,
                                  (size_t)VOCAB_SIZE * DSPARK_MARKOV_RANK);
        check(me.nonfinite == 0 && me.nonzero > 0, "markov_embed finite+nonzero");
        FloatStats mh = scan_bf16(w.dspark.markov_head_tp,
                                  (size_t)VOCAB_TP_SHARD * DSPARK_MARKOV_RANK);
        check(mh.nonfinite == 0 && mh.nonzero > 0, "markov_head_tp finite+nonzero");
        const LayerWeights& M0 = w.layers[NUM_LAYERS];
        check_scale_mat(M0.attn.wq_b, "MTP0.wq_b");
        size_t mw1_bytes = (size_t)DSPARK_ROUTED_EXPERTS * MOE_INTER_TP * (HIDDEN_DIM / 2);
        size_t mw1s_bytes = (size_t)DSPARK_ROUTED_EXPERTS * MOE_INTER_TP * (HIDDEN_DIM / 32);
        ByteStats ms = scan_bytes(M0.moe.routed.w1_scale, mw1s_bytes);
        check(ms.ff == 0 && ms.nonzero > 0, "MTP0.routed w1_scale finite+nonzero");
        ByteStats mw = scan_bytes(M0.moe.routed.w1_weight, mw1_bytes);
        check(mw.nonzero > mw1_bytes / 4, "MTP0.routed w1_weight nonzero");
    }

    // Print a few sample values for external slice-offset comparison.
    {
        float sink0 = 0.0f;
        uint16_t norm0_bits = 0;
        cudaMemcpy(&sink0, w.layers[0].attn.attn_sink, 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(&norm0_bits, w.layers[0].attn_norm, 2, cudaMemcpyDeviceToHost);
        uint32_t nb32 = ((uint32_t)norm0_bits) << 16;
        float norm0;
        memcpy(&norm0, &nb32, 4);
        uint8_t wob0 = 0, w2b0 = 0, wqbs0 = 0;
        cudaMemcpy(&wob0, w.layers[0].attn.wo_b.weight, 1, cudaMemcpyDeviceToHost);
        cudaMemcpy(&w2b0, w.layers[0].moe.routed.w2_weight, 1, cudaMemcpyDeviceToHost);
        cudaMemcpy(&wqbs0, w.layers[0].attn.wq_b.scale, 1, cudaMemcpyDeviceToHost);
        uint16_t enq0 = 0;
        cudaMemcpy(&enq0, w.layers[1].engram.q_weight, 2, cudaMemcpyDeviceToHost);
        printf("samples: attn_sink0=%.6f attn_norm0=%.6f wob_w0=0x%02x routed_w2_w0=0x%02x "
               "wqb_scale0=0x%02x engram_q0_bf16=0x%04x\n",
               sink0, norm0, (unsigned)wob0, (unsigned)w2b0, (unsigned)wqbs0, (unsigned)enq0);
    }

    loader.free_all();
    cudaStreamSynchronize(upload_stream);
    cudaStreamDestroy(upload_stream);
    long avail_end = read_mem_available_bytes();
    printf("MemAvailable after free_all: %.2f GiB\n",
           (double)avail_end / (1024.0 * 1024.0 * 1024.0));
    check(avail_end >= avail_start - (long)(1.5 * 1024.0 * 1024.0 * 1024.0),
          "MemAvailable restored after free_all");

    printf("=== %s (%d failures) ===\n", g_failures == 0 ? "PASS" : "FAIL", g_failures);
    return g_failures == 0 ? 0 : 2;
}
