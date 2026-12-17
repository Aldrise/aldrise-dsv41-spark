#pragma once
// ============================================================================
// ALDRISE Engine DSV41 — Pure C++17 / CUDA 13 Standalone Inference Engine
// Target: deepseek-ai/DeepSeek-V4.1-Flash-1214 on 3x or 4x NVIDIA DGX Spark (GB10 sm_121a)
// Pure C++17 / CUDA 13 runtime. Zero Python.
// ============================================================================

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cublas_v2.h>
#include <cublasLt.h>

#include <cstdint>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <array>
#include <memory>

namespace aldrise_dsv41 {

// ----------------------------------------------------------------------------
// 1. Model Architecture Constants (DeepSeek-V4.1-Flash-1214)
// ----------------------------------------------------------------------------
static constexpr int TP_WORLD              = 3;
static constexpr int MAX_TP_WORLD          = 4;
static constexpr int VOCAB_SIZE            = 129280;
static constexpr int VOCAB_TP_SHARD        = 43104;   // TP=3: 43104 * 3 = 129312; 43104 % 128 == 0
static constexpr int VOCAB_TP4_SHARD       = 32384;   // TP=4: 32384 * 4 = 129536; 32384 % 128 == 0
static constexpr int VOCAB_TP_PADDED       = 129312;
static constexpr int HIDDEN_DIM            = 5120;
static constexpr int MOE_INTER_DIM         = 2304;
static constexpr int MOE_INTER_TP          = 768;     // TP=3: 2304 / 3 = 768; 768 % 64 == 0
static constexpr int MOE_INTER_TP4         = 576;     // TP=4: 2304 / 4 = 576; 576 % 64 == 0
static constexpr int NUM_LAYERS            = 40;
static constexpr int NUM_MTP_LAYERS        = 3;       // indices 40, 41, 42
static constexpr int TOTAL_LAYERS          = 43;
static constexpr int NUM_HEADS             = 64;
static constexpr int HEAD_DIM              = 512;
static constexpr int ROPE_DIM              = 64;
static constexpr int Q_LORA_RANK           = 1280;
static constexpr int O_GROUPS              = 8;
static constexpr int O_LORA_RANK           = 1024;
static constexpr int WINDOW_SIZE           = 128;
static constexpr int MAX_VERIFY_ROWS       = 24;
static constexpr int MAX_PREFILL_CHUNK     = 4096;

static constexpr int NUM_ROUTED_EXPERTS    = 384;
static constexpr int TOPK_EXPERTS          = 6;
static constexpr int DSPARK_ROUTED_EXPERTS = 128;
static constexpr int DSPARK_TOPK_EXPERTS   = 3;
static constexpr int DSPARK_BLOCK_SIZE     = 7;
static constexpr int DSPARK_NOISE_TOKEN    = 128799;
static constexpr int DSPARK_MARKOV_RANK    = 256;
static constexpr float ROUTED_SCALE_FACTOR = 1.5f;
static constexpr float SWIGLU_LIMIT        = 10.0f;
static constexpr float RMS_NORM_EPS        = 1e-20f;

static constexpr int HC_MULT               = 4;
static constexpr int HC_FLAT_DIM           = 20480;   // 4 * 5120
static constexpr int HC_MIX_DIM            = 24;      // (2 + 4) * 4 = 24
static constexpr int HC_SINKHORN_ITERS     = 20;
static constexpr float HC_EPS              = 1e-6f;

static constexpr int INDEX_HEADS           = 32;
static constexpr int INDEX_HEAD_DIM        = 128;
static constexpr int INDEX_TOPK            = 512;
static constexpr int CANDIDATE_SOURCE_L    = 20;
static constexpr int CANDIDATE_TOPK_BLOCKS = 2048;
static constexpr int CANDIDATE_BLOCK_SIZE  = 8;

static constexpr int ENGRAM_NUM_LAYERS     = 2;       // layers 1 and 14
static constexpr int ENGRAM_MAX_NGRAM      = 4;
static constexpr int ENGRAM_HEADS          = 8;
static constexpr int ENGRAM_HEAD_DIM       = 256;
static constexpr int ENGRAM_HASH_COLS      = 24;      // (4 - 1) * 8 = 24
static constexpr int ENGRAM_FLAT_DIM       = 6144;    // 24 * 256
static constexpr int ENGRAM_WKV_OUT        = 25600;   // (4 + 1) * 5120
static constexpr int ENGRAM_PAD_TOKEN      = 2;
static constexpr int ENGRAM_COMPRESSED_V   = 99092;

static constexpr int BOS_TOKEN_ID          = 0;
static constexpr int EOS_TOKEN_ID          = 1;
static constexpr int PAD_TOKEN_ID          = 2;

// TP=3 / TP=4 Sharding Helpers:
//   TP=3: [3, 3, 2] o_groups -> [24, 24, 16] heads, vocab_shard=43104, moe_inter=768
//   TP=4: [2, 2, 2, 2] o_groups -> [16, 16, 16, 16] heads, vocab_shard=32384, moe_inter=576
__host__ __device__ inline constexpr int tp_vocab_shard(int tp_size) {
    return tp_size == 4 ? VOCAB_TP4_SHARD : VOCAB_TP_SHARD;
}
__host__ __device__ inline constexpr int tp_moe_inter(int tp_size) {
    return tp_size == 4 ? MOE_INTER_TP4 : MOE_INTER_TP;
}
__host__ __device__ inline constexpr int tp_o_groups_start(int rank, int tp_size) {
    return tp_size == 4 ? (rank * 2) : (rank == 0 ? 0 : (rank == 1 ? 3 : 6));
}
__host__ __device__ inline constexpr int tp_o_groups_count(int rank, int tp_size) {
    return tp_size == 4 ? 2 : (rank < 2 ? 3 : 2);
}
__host__ __device__ inline constexpr int tp_heads_start(int rank, int tp_size) {
    return tp_o_groups_start(rank, tp_size) * 8;
}
__host__ __device__ inline constexpr int tp_heads_count(int rank, int tp_size) {
    return tp_o_groups_count(rank, tp_size) * 8;
}
__host__ __device__ inline constexpr int tp_wo_b_in_cols(int rank, int tp_size) {
    return tp_o_groups_count(rank, tp_size) * O_LORA_RANK;
}

__host__ __device__ inline constexpr int tp3_o_groups_start(int rank) { return tp_o_groups_start(rank, 3); }
__host__ __device__ inline constexpr int tp3_o_groups_count(int rank) { return tp_o_groups_count(rank, 3); }
__host__ __device__ inline constexpr int tp3_heads_start(int rank)    { return tp_heads_start(rank, 3); }
__host__ __device__ inline constexpr int tp3_heads_count(int rank)    { return tp_heads_count(rank, 3); }
__host__ __device__ inline constexpr int tp3_wo_b_in_cols(int rank)   { return tp_wo_b_in_cols(rank, 3); }

// Layer topology helpers (exact match to config.json)
__host__ __device__ inline constexpr int layer_compress_ratio(int l) {
    return (l < 2 || l >= 40) ? 0 : (l < 20 ? 2 : 1);
}
__host__ __device__ inline constexpr bool layer_is_kv_source(int l) {
    return l == 2 || l == 8 || l == 14 || l == 20;
}
__host__ __device__ inline constexpr int layer_kv_bank(int l) {
    if (l < 2 || l >= 40) return -1;
    if (l < 8)  return 0; // source L2  (ratio 2)
    if (l < 14) return 1; // source L8  (ratio 2)
    if (l < 20) return 2; // source L14 (ratio 2)
    return 3;             // source L20 (ratio 1)
}
__host__ __device__ inline constexpr bool layer_is_index_source(int l) {
    return l == 2 || l == 8 || l == 14 || l == 20 || l == 24 || l == 28 || l == 32 || l == 36;
}
__host__ __device__ inline constexpr int layer_engram_slot(int l) {
    return l == 1 ? 0 : (l == 14 ? 1 : -1);
}

// 100% Bit-Exact Official HF Engram Hash Constants (extracted directly from engram.py)
static constexpr int64_t ENGRAM_MULTIPLIERS[2][4] = {
    {76632096046245LL,  4839876093313LL, 35959672319349LL, 73987337458391LL}, // Layer 1
    {67716810739261LL, 51510806800915LL, 30921347202721LL, 82619226485591LL}  // Layer 14
};
static constexpr uint32_t ENGRAM_PRIMES[2][3][8] = {
    { // Layer 1
        {16000057u, 16000079u, 16000081u, 16000097u, 16000121u, 16000129u, 16000133u, 16000183u},
        {16000189u, 16000207u, 16000211u, 16000253u, 16000277u, 16000289u, 16000307u, 16000321u},
        {16000339u, 16000381u, 16000393u, 16000399u, 16000403u, 16000409u, 16000447u, 16000463u}
    },
    { // Layer 14
        {16000477u, 16000487u, 16000499u, 16000507u, 16000511u, 16000573u, 16000609u, 16000627u},
        {16000667u, 16000669u, 16000693u, 16000697u, 16000711u, 16000729u, 16000759u, 16000769u},
        {16000781u, 16000799u, 16000813u, 16000819u, 16000841u, 16000877u, 16000879u, 16000889u}
    }
};
static constexpr uint64_t ENGRAM_NUM_ROWS[2] = {384006168ULL, 384016682ULL};

// ----------------------------------------------------------------------------
// 2. Native sm_121a / sm_120a Hardware Block-Scaled Tensor-Core Inline Helpers
//    Verified on GB10 silicon with `-gencode arch=compute_121a,code=sm_121a`
// ----------------------------------------------------------------------------
__device__ __forceinline__ uint32_t cvt_e2m1x4_to_e4m3x4(uint32_t packed_4nibbles) {
    // Converts low 16 bits (4 E2M1 nibbles: b0=bits[3:0], b1=bits[7:4], b2=bits[11:8], b3=bits[15:12])
    // into 4 E4M3 bytes in 4 ALU ops with zero memory lookups!
    // E2M1 magnitudes 0..7 in E4M3: {0x00, 0x30, 0x38, 0x3c, 0x40, 0x44, 0x48, 0x4c}
    uint32_t n0 = (packed_4nibbles >>  0) & 0xfu;
    uint32_t n1 = (packed_4nibbles >>  4) & 0xfu;
    uint32_t n2 = (packed_4nibbles >>  8) & 0xfu;
    uint32_t n3 = (packed_4nibbles >> 12) & 0xfu;
    uint32_t sel = (n0 & 7u) | ((n1 & 7u) << 4) | ((n2 & 7u) << 8) | ((n3 & 7u) << 12);
    uint32_t signs = ((n0 & 8u) << 4) | ((n1 & 8u) << 12) | ((n2 & 8u) << 20) | ((n3 & 8u) << 28);
    return __byte_perm(0x3c383000u, 0x4c484440u, sel) | signs;
}

__device__ __forceinline__ void sm12x_mma_m16n8k32_fp8_ue8m0(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint8_t scale_a_row0, uint8_t scale_a_row8,
    uint8_t scale_b_col
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    // In mxf8f6f4.block_scale.scale_vec::1X.m16n8k32...ue8m0:
    // Each lane provides sa with byte0 = row (gid), byte1 = row (gid+8) (broadcast 0x01010101 or per-byte),
    // and sb with byte0 = col (gid). Packing (s0 | (s1 << 8) | (s0 << 16) | (s1 << 24)) satisfies both byte selectors {0,0}/{0,1}.
    uint32_t sa = uint32_t(scale_a_row0) | (uint32_t(scale_a_row8) << 8) |
                  (uint32_t(scale_a_row0) << 16) | (uint32_t(scale_a_row8) << 24);
    uint32_t sb = uint32_t(scale_b_col) * 0x01010101u;
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13}, %14, {%15,%16}, %17, {%18,%19};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "f"(d0), "f"(d1), "f"(d2), "f"(d3),
          "r"(sa), "h"((uint16_t)0), "h"((uint16_t)0),
          "r"(sb), "h"((uint16_t)0), "h"((uint16_t)0)
    );
#else
    (void)d0;(void)d1;(void)d2;(void)d3;(void)a0;(void)a1;(void)a2;(void)a3;(void)b0;(void)b1;
    (void)scale_a_row0;(void)scale_a_row8;(void)scale_b_col;
#endif
}

__device__ __forceinline__ uint8_t float_to_ue8m0_ceil(float amax, float inv_max_val) {
    float s = fmaxf(amax, 1e-30f) * inv_max_val;
    uint32_t bits = __float_as_uint(s);
    int exp_u = int((bits >> 23) & 0xffu) + ((bits & 0x7fffffu) != 0u ? 1 : 0);
    if (exp_u < 0) exp_u = 0;
    if (exp_u > 254) exp_u = 254;
    return static_cast<uint8_t>(exp_u);
}

__device__ __forceinline__ float ue8m0_to_float(uint8_t e) {
    if (e == 255u) return __uint_as_float(0x7fc00000u);
    if (e == 0u)   return __uint_as_float(0x00400000u); // 2^-127 subnormal
    return __uint_as_float(uint32_t(e) << 23);
}

// ----------------------------------------------------------------------------
// 3. Tensor Descriptors & Model Weight Structures (TP=3 Resident Layout)
// ----------------------------------------------------------------------------
struct Fp8Block32Mat {
    const uint8_t* weight = nullptr;      // [rows, cols] E4M3 row-major
    const uint8_t* scale  = nullptr;      // [ceil(rows/32), ceil(cols/32)] UE8M0 row-major
    const uint8_t* lt_scale = nullptr;    // Pre-packed CUDA 13 cuBLASLt VEC32_UE8M0 scale tensor (optional, built at load!)
    int rows = 0;
    int cols = 0;
};

struct Mxfp4LayerExperts {
    // Contiguous layer-packed TP=3 sliced experts: [num_experts]
    // For target layers: num_experts = 384, inter_tp = 768, hidden = 5120
    // For MTP layers:    num_experts = 128, inter_tp = 768, hidden = 5120
    // w1_weight, w3_weight: [num_experts, 768, 5120/2 = 2560] packed E2M1 (2 nibbles/byte along K)
    // w1_scale,  w3_scale:  [num_experts, 768, 5120/32 = 160] UE8M0
    // w2_weight:            [num_experts, 5120, 768/2 = 384]  packed E2M1
    // w2_scale:             [num_experts, 5120, 768/32 = 24]  UE8M0
    const uint8_t* w1_weight = nullptr;
    const uint8_t* w1_scale  = nullptr;
    const uint8_t* w3_weight = nullptr;
    const uint8_t* w3_scale  = nullptr;
    const uint8_t* w2_weight = nullptr;
    const uint8_t* w2_scale  = nullptr;
    int num_experts = 0;
    int inter_dim   = MOE_INTER_TP; // 768
    int hidden_dim  = HIDDEN_DIM;   // 5120
};

struct LayerAttnWeights {
    const float*         attn_sink = nullptr; // [heads_local] FP32 (24, 24, or 16)
    Fp8Block32Mat        wqkv_a;              // [1792, 5120] fused [wq_a (1280); wkv (512)]
    Fp8Block32Mat        wq_a;                // [1280, 5120] sub-view of wqkv_a
    const __nv_bfloat16* q_norm    = nullptr; // [1280] replicated
    Fp8Block32Mat        wq_b;                // [heads_local * 512, 1280] TP=3 sliced
    Fp8Block32Mat        wkv;                 // [512, 5120] sub-view of wqkv_a
    const __nv_bfloat16* kv_norm   = nullptr; // [512] replicated
    Fp8Block32Mat        wo_a;                // [groups_local * 1024, 4096] TP=3 sliced (grouped: groups_local x [1024, 4096])
    Fp8Block32Mat        wo_b;                // [5120, groups_local * 1024] TP=3 col-sliced

    // Compressor (only on kv_source layers: L2, L8, L14 with ratio=2; L20 with ratio=1)
    bool has_compressor = false;
    int  compress_ratio = 0;
    const __nv_bfloat16* comp_norm  = nullptr; // [512]
    const __nv_bfloat16* comp_wkv   = nullptr; // [512, 5120] BF16
    const __nv_bfloat16* comp_wgate = nullptr; // [512, 5120] BF16 (null when ratio == 1)

    // Indexer (only on index_source layers: L2, 8, 14, 20, 24, 28, 32, 36; replicated so topk_idxs needs 0 RDMA!)
    bool has_indexer = false;
    bool owns_index_k = false;                 // true on L2, 8, 14, 20
    Fp8Block32Mat        idx_wq_b;             // [4096, 1280] replicated (32 heads x 128)
    const __nv_bfloat16* idx_weights_proj = nullptr; // [32, 5120] BF16 replicated
    const __nv_bfloat16* idx_wk           = nullptr; // [128, 512] BF16 (only when owns_index_k)
    const __nv_bfloat16* idx_k_norm       = nullptr; // [128] BF16 (only when owns_index_k)
};

struct LayerMoeWeights {
    const __nv_bfloat16* gate_weight  = nullptr; // [E, 5120] BF16 replicated (384 or 128)
    const float*         gate_bias    = nullptr; // [E] FP32
    const float*         gate_bias_vl = nullptr; // [E] FP32 (optional)
    int num_experts   = 384;
    int topk          = 6;
    Mxfp4LayerExperts routed;                    // TP=3 768-col sliced across ALL experts!
    Fp8Block32Mat     shared_w13;                // [1536, 5120] fused [shared_w1; shared_w3]
    Fp8Block32Mat     shared_w1;                 // [768, 5120] sub-view
    Fp8Block32Mat     shared_w3;                 // [768, 5120] sub-view
    Fp8Block32Mat     shared_w2;                 // [5120, 768] TP=3 col-sliced
};

struct LayerMhcWeights {
    const float* hc_attn_fn    = nullptr; // [24, 20480] FP32
    const float* hc_attn_base  = nullptr; // [24] FP32
    const float* hc_attn_scale = nullptr; // [3] FP32
    const float* hc_ffn_fn     = nullptr; // [24, 20480] FP32
    const float* hc_ffn_base   = nullptr; // [24] FP32
    const float* hc_ffn_scale  = nullptr; // [3] FP32
};

struct LayerEngramWeights {
    bool active = false;
    int  slot   = -1; // 0 for L1, 1 for L14
    Fp8Block32Mat        wkv;                 // [25600, 6144] FP8 replicated (or TP-sharded)
    const __nv_bfloat16* q_weight = nullptr;  // [4, 5120] BF16
    const __nv_bfloat16* k_weight = nullptr;  // [4, 5120] BF16
};

struct LayerWeights {
    const __nv_bfloat16* attn_norm = nullptr; // [5120]
    const __nv_bfloat16* ffn_norm  = nullptr; // [5120]
    LayerMhcWeights      mhc;
    LayerAttnWeights     attn;
    LayerMoeWeights      moe;
    LayerEngramWeights   engram;
};

struct DSparkExtraWeights {
    // mtp.0 extras
    Fp8Block32Mat        main_proj;           // [5120, 15360] FP8 replicated
    const __nv_bfloat16* main_norm = nullptr; // [5120] BF16
    // mtp.2 extras
    const __nv_bfloat16* final_norm       = nullptr; // [5120] BF16 (mtp.2.norm.weight)
    const __nv_bfloat16* markov_embed     = nullptr; // [129280, 256] BF16 replicated
    const __nv_bfloat16* markov_head_tp   = nullptr; // [43104, 256] BF16 TP=3 vocab-sharded!
    const __nv_bfloat16* confidence_proj  = nullptr; // [1, 5376] BF16 replicated
};

struct ResidentModelWeights {
    int tp_rank = 0;
    int tp_size = 3;
    const __nv_bfloat16* embed      = nullptr; // [129280, 5120] BF16 replicated (0 RDMA!)
    const __nv_bfloat16* final_norm = nullptr; // [5120] BF16
    Fp8Block32Mat        lm_head_tp;           // [43104, 5120] quantized to [32,32] UE8M0 FP8 at load!
    const __nv_bfloat16* lm_head_bf16_tp = nullptr; // Optional BF16 fallback if requested
    LayerWeights         layers[TOTAL_LAYERS]; // 0..39 backbone, 40..42 MTP
    DSparkExtraWeights   dspark;
    size_t               total_device_bytes = 0;
};

// ----------------------------------------------------------------------------
// 4. CUDA-Graph-Safe Device Step State (Zero Recaptures, Device-Pointer Driven)
// ----------------------------------------------------------------------------
struct alignas(128) DeviceStepState {
    int32_t  start_pos;                        // Committed prefix length before this step
    int32_t  rows;                             // Active rows in this graph (1..24)
    int32_t  tokens[MAX_VERIFY_ROWS];          // Token IDs for each row
    int32_t  positions[MAX_VERIFY_ROWS];       // start_pos + depth[r]
    int32_t  parent[MAX_VERIFY_ROWS];          // Tree/chain parent (-1 for root 0, r-1 for linear chain)
    uint32_t anc_mask[MAX_VERIFY_ROWS];        // Bitmask of visible provisional rows <= r
};

struct alignas(16) Top1Pair {
    float   logit;
    int32_t token_id;
};

struct alignas(64) StepControlCmd {
    uint32_t op;          // 0=NOP/STOP, 1=RESET, 2=PREFILL_CHUNK, 3=DECODE_STEP, 4=VERIFY_AND_COMMIT
    int32_t  start_pos;
    int32_t  rows;        // chunk length for PREFILL_CHUNK, or 1..9 for VERIFY
    int32_t  flags;       // bit0: last_chunk, bit1: run_dspark_after
    int32_t  tokens[12];  // inline tokens for decode/verify (prefill uses separate TCP/RDMA bulk buffer)
};

// ----------------------------------------------------------------------------
// 5. Module 1: 4-HCA Dual-Rail 200G RoCE v2 Collectives (`src/rdma_tp3_dsv41.cu`)
// ----------------------------------------------------------------------------
class Tp3RdmaComm {
public:
    Tp3RdmaComm();
    ~Tp3RdmaComm();
    // Init real 3-node or 4-node 4-HCA verbs mesh (or single-GPU loopback sim when sim_loopback=true)
    bool init(int rank, const char* head_ip, int tcp_port, bool sim_loopback = false, int tp_size = 3);
    void shutdown();

    // All collectives below are 100% CUDA-Graph capturable (GPU-owned monotonic sequence, zero host sync!):
    cudaError_t allreduce_bf16(const __nv_bfloat16* src, __nv_bfloat16* dst, int count_elems, cudaStream_t s);
    cudaError_t allreduce_f32_to_bf16(const float* src, __nv_bfloat16* dst, int count_elems, cudaStream_t s);
    cudaError_t allreduce_f32_inplace(float* buf, int count_elems, cudaStream_t s);
    cudaError_t allmax_top1(const Top1Pair* local_top1, Top1Pair* global_top1, int rows, cudaStream_t s);

    // Low-latency host control plane for rank0 -> rank1,2 lockstep step dispatch:
    bool broadcast_cmd(StepControlCmd* cmd);
    bool broadcast_prefill_tokens(int32_t* tokens, int count);

    int rank() const { return rank_; }
    bool is_sim() const { return sim_; }
private:
    struct Impl;
    Impl* impl_ = nullptr;
    int rank_ = 0;
    bool sim_ = false;
};

// ----------------------------------------------------------------------------
// 6. Module 2: Hardware Block-Scaled FP8 GEMM (`src/kernels_fp8_sm12x.cu`)
// ----------------------------------------------------------------------------
class Fp8GemmWorkspace {
public:
    Fp8GemmWorkspace();
    ~Fp8GemmWorkspace();
    cudaError_t init(int max_rows = MAX_PREFILL_CHUNK, int max_k = 15360, int max_n = 32768);
    void shutdown();

    // Pre-pack static checkpoint [ceil(N/32), K/32] UE8M0 scale matrix into CUDA 13 cuBLASLt VEC32_UE8M0 layout
    static size_t lt_packed_scale_bytes(int rows, int cols);
    static cudaError_t pack_weight_scales_for_lt(const uint8_t* raw_scales, uint8_t* dst_lt_scales,
                                                 int rows, int cols, cudaStream_t s);

    // Fused BF16 -> [M, K] E4M3 + [M, K/32] UE8M0 power-of-2 activation quantization
    cudaError_t quantize_act(const __nv_bfloat16* x_bf16, uint8_t* x_fp8, uint8_t* x_ue8m0,
                             int M, int K, cudaStream_t s);

    // In-place BF16 -> E4M3(UE8M0 block-32) -> BF16 grid rounding (used on raw KV & attn output o before wo_a)
    static cudaError_t quantize_inplace_fp8_grid(__nv_bfloat16* x, int M, int K, cudaStream_t s);

    // C[M, N] = X_bf16[M, K] @ W_fp8[N, K]^T (M <= 32 uses native sm_121a mxf8f6f4.m16n8k32; M > 32 uses cuBLASLt VEC32_UE8M0)
    cudaError_t gemm_bf16_out(const __nv_bfloat16* x, const Fp8Block32Mat& w, __nv_bfloat16* y,
                              int M, cudaStream_t s);
    cudaError_t gemm_f32_out(const __nv_bfloat16* x, const Fp8Block32Mat& w, float* y,
                             int M, cudaStream_t s);
    // Reuse already-quantized internal activation buffer from the immediately preceding gemm_* call with identical (x, M, K)
    cudaError_t gemm_bf16_out_reuse(const Fp8Block32Mat& w, __nv_bfloat16* y,
                                    int M, cudaStream_t s);
    cudaError_t gemm_bf16_out_reuse_if_needed(const Fp8Block32Mat& w, __nv_bfloat16* y,
                                              int M, const DeviceStepState* skip_step,
                                              int skip_max_start_pos, cudaStream_t s);
    cudaError_t gemm_f32_out_reuse(const Fp8Block32Mat& w, float* y,
                                   int M, cudaStream_t s);
    uint8_t* act_fp8_buf() const;
    uint8_t* act_scale_buf() const;
    // Run FP8 GEMM using caller-provided pre-quantized (x_fp8, x_ue8m0)
    cudaError_t gemm_prequant_f32_out(const uint8_t* x_fp8, const uint8_t* x_ue8m0,
                                      const Fp8Block32Mat& w, float* y,
                                      int M, cudaStream_t s);
    // Grouped wo_a: X[M, G_local, 4096] @ W[G_local, 1024, 4096]^T -> Y[M, G_local * 1024] BF16
    cudaError_t grouped_woa_bf16(const __nv_bfloat16* x, const Fp8Block32Mat& wo_a, __nv_bfloat16* y,
                                 int M, int g_local, cudaStream_t s);
    cudaError_t grouped_woa_prequant_bf16(const Fp8Block32Mat& wo_a, __nv_bfloat16* y,
                                          int M, int g_local, cudaStream_t s);
    // Sharded FP8 LM head -> local Top-1 (logit, global_token_id) per row (ZERO 43,104-float global write if desired!)
    cudaError_t head_top1(const __nv_bfloat16* x, const Fp8Block32Mat& head_tp,
                          float* logits_scratch, Top1Pair* out_local_top1,
                          int M, int vocab_offset, int valid_rows_in_shard, cudaStream_t s);

    cublasHandle_t cublas() const;
    size_t allocated_bytes() const { return bytes_; }
private:
    struct Impl;
    Impl* impl_ = nullptr;
    size_t bytes_ = 0;
};

// Stock BF16 LM head GEMM -> FP32 logits [M, head_rows] and local Top-1 (logit, global_token_id) per row.
// M <= 16 uses native sm_121a BF16 MMA kernel (double-buffered shared staging, 216 GB/s);
// M > 16 falls back to cuBLAS GEMV/GEMM (CUDA_R_16BF -> CUDA_R_32F).
cudaError_t head_gemm_bf16_f32(const __nv_bfloat16* x, const __nv_bfloat16* head_bf16,
                               int head_rows, float* logits, int M, cudaStream_t s);
cudaError_t head_top1_bf16(const __nv_bfloat16* x, const __nv_bfloat16* head_bf16,
                           int head_rows, float* logits, Top1Pair* out,
                           int M, int vocab_offset, int valid, cudaStream_t s);

// ----------------------------------------------------------------------------
// 7. Module 3: Hardware Block-Scaled TP=3 MXFP4 MoE (`src/kernels_mxfp4_moe.cu`)
// ----------------------------------------------------------------------------
class Mxfp4MoeWorkspace {
public:
    Mxfp4MoeWorkspace();
    ~Mxfp4MoeWorkspace();
    cudaError_t init(int max_rows = MAX_PREFILL_CHUNK, int tp_size = 3);
    void shutdown();

    // Runs sqrtsoftplus router + GPU-bucketed TP=3 (I=768) MXFP4 routed experts + TP=3 FP8 shared expert,
    // writing the local rank's FP32 sum (routed_partial + shared_partial) into `out_partial_f32` [M, 5120]
    // ready for ONE single `comm->allreduce_f32_to_bf16`! Zero host sync, 100% CUDA-Graph capturable!
    cudaError_t forward_tp3(const __nv_bfloat16* x_norm,
                            const LayerMoeWeights& moe,
                            Fp8GemmWorkspace& fp8_ws,
                            float* out_partial_f32,
                            int M,
                            cudaStream_t s);
    size_t allocated_bytes() const { return bytes_; }
private:
    struct Impl;
    Impl* impl_ = nullptr;
    size_t bytes_ = 0;
};

// ----------------------------------------------------------------------------
// 8. Module 4: Fused mHC + YaRN + Compressor + Indexer + Sparse NSA (`src/kernels_nsa_mhc.cu`)
// ----------------------------------------------------------------------------
class NsaMhcState {
public:
    NsaMhcState();
    ~NsaMhcState();
    cudaError_t init(int tp_rank, int max_seq_len = 33792, int max_rows = MAX_PREFILL_CHUNK, int tp_size = 3);
    void shutdown();
    cudaError_t reset(cudaStream_t s);

    // Initialize pre_mix to identity [1, 0, 0, 0] for M rows
    cudaError_t init_identity_pre_mix(float* pre_mix, int M, cudaStream_t s);

    // Fused mHC coefficients (20480 RMS + [24, 20480] proj + 20-iter Sinkhorn) -> next_pre[M,4], post[M,4], comb[M,4,4]
    cudaError_t mhc_compute_coeffs(const __nv_bfloat16* h_stream,
                                   const float* hc_fn, const float* hc_scale, const float* hc_base,
                                   float* out_next_pre, float* out_post, float* out_comb,
                                   int M, cudaStream_t s);
    // Fused mHC coefficients + Sinkhorn + current-sublayer hc_pre collapse + RMSNorm (saves 1 kernel launch per sublayer = 86 launches/step!)
    cudaError_t mhc_coeffs_and_collapse(const __nv_bfloat16* h_stream,
                                        const float* hc_fn, const float* hc_scale, const float* hc_base,
                                        const float* cur_pre_mix, const __nv_bfloat16* rms_weight,
                                        float* out_next_pre, float* out_post, float* out_comb,
                                        __nv_bfloat16* out_x_norm, int M, cudaStream_t s);
    // Fused hc_pre collapse [M, 4, 5120] x pre_mix[M, 4] -> RMSNorm -> x_norm[M, 5120] BF16 (and optional unnormed collapse)
    cudaError_t mhc_collapse_rmsnorm(const __nv_bfloat16* h_stream, const float* pre_mix,
                                     const __nv_bfloat16* rms_weight, __nv_bfloat16* out_x_norm,
                                     int M, cudaStream_t s);
    cudaError_t mhc_collapse_only(const __nv_bfloat16* h_stream, const float* pre_mix,
                                  __nv_bfloat16* out_x, int M, cudaStream_t s);
    // Fused hc_post expand: out_h[M, 4, 5120] = post * branch + comb @ residual
    cudaError_t mhc_post_expand(const __nv_bfloat16* branch, const __nv_bfloat16* residual,
                                const float* post, const float* comb, __nv_bfloat16* out_h,
                                int M, cudaStream_t s);
    // Fused hc_post expand + next-sublayer hc_pre collapse + RMSNorm (+ optional DSpark tap extraction):
    // keeps out_h[0..3] in registers to compute out_next_x_norm without re-reading out_h from DRAM!
    cudaError_t mhc_post_and_next_collapse(const __nv_bfloat16* branch, const __nv_bfloat16* residual,
                                           const float* post, const float* comb, __nv_bfloat16* out_h,
                                           const float* next_pre_mix, const __nv_bfloat16* next_rms_weight,
                                           __nv_bfloat16* out_next_x_norm,
                                           __nv_bfloat16* opt_tap_15360, int opt_tap_slot,
                                           int M, cudaStream_t s);
    // Mean over hc=4 of h_stream [M, 4, 5120] into DSpark tap slice (`tap_dst + slot * 5120`, stride 15360)
    cudaError_t extract_dspark_tap(const __nv_bfloat16* h_stream, __nv_bfloat16* tap_15360,
                                   int slot_0_to_2, int M, cudaStream_t s);

    // Full Attention sublayer (Prefill mode: host `start_pos`, `M` contiguous tokens):
    // Produces local rank partial `wo_b` output in `out_partial_bf16` [M, 5120] ready for `comm->allreduce_bf16`!
    cudaError_t attention_prefill(int layer_id, const __nv_bfloat16* x_norm,
                                  const LayerAttnWeights& attn, Fp8GemmWorkspace& fp8_ws,
                                  int start_pos, int M, __nv_bfloat16* out_partial_bf16, cudaStream_t s);

    // Full Attention sublayer (Decode / Speculative Tree Verify mode: 100% CUDA-Graph capturable via `d_step`!):
    // Zero in-place mutation of committed rings/compressed KV during verify!
    cudaError_t attention_decode_graph(int layer_id, const __nv_bfloat16* x_norm,
                                       const LayerAttnWeights& attn, Fp8GemmWorkspace& fp8_ws,
                                       const DeviceStepState* d_step, int M_graph,
                                       __nv_bfloat16* out_partial_bf16, cudaStream_t s);

    // Commit `accepted_rows` (1..M) along an accepted linear chain or speculative tree path (`accepted_row_ids[0..accepted_count-1]`)
    cudaError_t commit_verified_chain(int start_pos, int verified_M, int accepted_rows, cudaStream_t s);
    cudaError_t commit_verified_tree(int start_pos, const int32_t* accepted_row_ids, int accepted_count, cudaStream_t s);

    // Access 128-slot KV rings for MTP layers 40..42 (`[512]` BF16 per slot)
    __nv_bfloat16* mtp_window_ring(int mtp_idx_0_to_2);
    const float*   mtp_freqs_cos_sin() const; // precomputed [max_seq_len, 64] cos/sin

    size_t allocated_bytes() const { return bytes_; }
private:
    struct Impl;
    Impl* impl_ = nullptr;
    size_t bytes_ = 0;
};

// ----------------------------------------------------------------------------
// 9. Module 5: Local-NVMe 1/3-Sharded Packed Engram + GPU Hot Cache (`src/engram_tp3.cu`)
// ----------------------------------------------------------------------------
struct alignas(64) EngramStagingPatch {
    static constexpr int MAX_PATCHES = 576; // 24 rows * 24 cols worst-case
    uint32_t count;
    uint32_t slot_idx[MAX_PATCHES];         // slot in GPU open-addressed cache
    uint64_t row_tag[MAX_PATCHES];          // global row_id + 1
    uint8_t  fp8_data[MAX_PATCHES][256];
    uint8_t  scales[MAX_PATCHES][8];
};

class EngramTp3Runtime {
public:
    EngramTp3Runtime();
    ~EngramTp3Runtime();
    // Loads compressed token map (`assets/engram_tokmap.bin`), opens local NVMe
    // `<engram-dir>/engram-l{1,14}-r{rank}of{tp}.bin` shards,
    // and allocates open-addressed GPU hot cache (`hot_mib` MiB total across L1 & L14).
    bool init(int tp_rank, const char* packed_engram_dir, const char* tokmap_bin_path,
              int max_seq_len = 33792, int hot_mib = 1536, int tp_size = 3);
    void shutdown();
    void reset();

    // Prefill path (eager): updates compressed token history `[start_pos .. start_pos + M)`,
    // computes 24 hash IDs, fetches any local-shard cold misses via 16-thread sorted `pread`,
    // allreduces `[M, 6144]` BF16 via `comm`, runs FP8 `wkv` + signed-sqrt gate into `h_stream` `[M, 4, 5120]`!
    cudaError_t prefill_record_tokens(const int32_t* host_tokens, int start_pos, int M, cudaStream_t s);
    cudaError_t forward_engram_prefill(int slot_0_or_1, const LayerEngramWeights& weights,
                                       Fp8GemmWorkspace& fp8_ws, Tp3RdmaComm& comm,
                                       int start_pos, int M, __nv_bfloat16* h_stream, cudaStream_t s);

    // Decode / Verify CUDA-Graph path:
    // 1. Before `cudaGraphLaunch`, `prepare_step_patch` hashes `host_tokens[0..M-1]` on CPU in `<10 us`,
    //    preads any cold local-shard misses from local NVMe into `host_patch` (`count == 0` on hot hit!),
    //    and uploads `host_patch` to fixed device buffer `d_patch_buf_`.
    // 2. Inside the captured CUDA Graph, `forward_engram_graph` applies `d_patch_buf_`, probes the GPU hot table
    //    using `d_step`, allreduces `[M_graph, 6144]` BF16 via `comm`, runs FP8 `wkv` + gate into `h_stream`!
    bool prepare_step_patch(const int32_t* host_tokens, int start_pos, int M, cudaStream_t s);
    bool prepare_step_patch_tree(const DeviceStepState& hs, cudaStream_t s);
    void commit_tokens_host(const int32_t* accepted_tokens, int start_pos, int accepted_count,
                            cudaStream_t s = 0);
    cudaError_t forward_engram_graph(int slot_0_or_1, const LayerEngramWeights& weights,
                                     Fp8GemmWorkspace& fp8_ws, Tp3RdmaComm& comm,
                                     const DeviceStepState* d_step, int M_graph,
                                     __nv_bfloat16* h_stream, cudaStream_t s);

    size_t allocated_bytes() const { return bytes_; }
private:
    struct Impl;
    Impl* impl_ = nullptr;
    size_t bytes_ = 0;
};

// ----------------------------------------------------------------------------
// 10. Module 6: Parallel TP=3 Safetensors Loader (`src/weight_loader_tp3.cpp`)
// ----------------------------------------------------------------------------
class Tp3WeightLoader {
public:
    Tp3WeightLoader();
    ~Tp3WeightLoader();
    // Multi-threaded (16-thread) direct mmap/pread safetensors TP=3 slicer + GPU uploader.
    // Enforces hard `min_free_gib` MemAvailable UMA safety check on GB10!
    // Optionally loads only `num_layers_override` (e.g. 2 for fast smoke tests, 40 for full model).
    bool load(const char* model_dir, int tp_rank, ResidentModelWeights* out_weights,
              cudaStream_t upload_stream, int num_layers_override = 40,
              bool load_mtp = true, double min_free_gib = 10.0, int tp_size = 3);
    void free_all();
private:
    struct Impl;
    Impl* impl_ = nullptr;
};

// ----------------------------------------------------------------------------
// 11. Module 7: CUDA-Graph TP=3 DSpark + Dual-SAM Drafter (`src/dspark_drafter.cu`, `src/dual_sam.cpp`)
// ----------------------------------------------------------------------------
class DualSamDrafter {
public:
    DualSamDrafter();
    ~DualSamDrafter();
    void reset();
    void sync_history(const int32_t* history, int len);
    // Returns number of proposed continuation tokens (0 if no >=4-gram suffix match; up to max_draft if matched)
    int propose(const int32_t* history_plus_anchor, int total_len, int32_t* out_draft_tokens, int max_draft = 8);
private:
    struct Impl;
    Impl* impl_ = nullptr;
};

class DSparkTp3Drafter {
public:
    DSparkTp3Drafter();
    ~DSparkTp3Drafter();
    cudaError_t init(int tp_rank, int max_seq_len = 33792, int tp_size = 3);
    void shutdown();
    cudaError_t reset(cudaStream_t s);

    // Seed MTP 0..2 128-slot KV rings from backbone layers 37..39 concatenated taps `[M, 15360]`
    // Only processes the final `min(M, 128)` rows during prefill!
    cudaError_t seed_rings(const __nv_bfloat16* taps_15360,
                           const ResidentModelWeights& model,
                           NsaMhcState& nsa_state,
                           Fp8GemmWorkspace& fp8_ws,
                           int start_pos, int M, cudaStream_t s);

    // Propose up to DSPARK_BLOCK_SIZE draft tokens + confidence scores `[0..1]` in ONE CUDA-Graph-captured TP=3 pass!
    // `anchor_tap_15360` is the single `[1, 15360]` tap of the anchor token at `anchor_pos` (which is seeded first).
    cudaError_t draft_block5(int32_t anchor_token, int anchor_pos,
                             const __nv_bfloat16* anchor_tap_15360,
                             const ResidentModelWeights& model,
                             NsaMhcState& nsa_state,
                             Fp8GemmWorkspace& fp8_ws,
                             Mxfp4MoeWorkspace& moe_ws,
                             Tp3RdmaComm& comm,
                             int32_t out_tokens[DSPARK_BLOCK_SIZE],
                             float   out_conf[DSPARK_BLOCK_SIZE],
                             cudaStream_t s,
                             int32_t* out_top2_tokens = nullptr,
                             float*   out_top2_gap = nullptr,
                             int32_t* out_top2_next = nullptr);

    // Zero-overhead provisional MTP KV ring push/pop for 2-block DSpark-5x2 chaining (backs up & restores 15 KiB)
    cudaError_t push_provisional_rings(int anchor_pos, NsaMhcState& nsa_state, cudaStream_t s);
    cudaError_t pop_provisional_rings(int anchor_pos, NsaMhcState& nsa_state, cudaStream_t s);
private:
    struct Impl;
    Impl* impl_ = nullptr;
};

// ----------------------------------------------------------------------------
// 12. Module 8: Persistent CUDA-Graph Engine & C++17 OpenAI Server (`src/engine_tp3.cu`, `src/http_server.cpp`)
// ----------------------------------------------------------------------------
struct GenerationParams {
    int   max_tokens           = 256;
    float temperature          = 0.0f; // exact greedy supported first; >0 Gumbel/top-p optional
    bool  use_dspark           = true;
    bool  use_dual_sam         = true;
    float confidence_threshold = 0.35f;
    int   min_draft            = 1;
    int   max_draft            = 12;   // up to 12 for DSpark-12, up to 15 with Dual-SAM
    int   eos_token_id         = EOS_TOKEN_ID;
    bool  ignore_eos           = false;
};

struct GenerationMetrics {
    int    prompt_tokens   = 0;
    int    output_tokens   = 0;
    int    decode_rounds   = 0;
    int    drafted_tokens  = 0;
    int    accepted_tokens = 0;
    int    sam_hits        = 0;
    double prefill_ms      = 0.0;
    double decode_ms       = 0.0;
    double draft_ms        = 0.0;
    double verify_ms       = 0.0;
};

class AldriseDsv41Engine {
public:
    AldriseDsv41Engine();
    ~AldriseDsv41Engine();

    struct Config {
        int         tp_size           = 3;
        int         tp_rank           = 0;
        std::string head_ip           = "127.0.0.1";
        int         rdma_tcp_port     = 29540;
        std::string model_dir         = "./models/DeepSeek-V4.1-Flash-1214";
        std::string packed_engram_dir = "./engram";
        std::string tokmap_path       = "assets/engram_tokmap.bin";
        int         max_seq_len       = 33792;
        int         prefill_chunk     = 4096;
        int         engram_hot_mib    = 1536;
        int         num_layers        = 40;
        bool        enable_dspark     = true;
        bool        sim_loopback      = false;
    };

    bool init(const Config& cfg);
    void shutdown();

    // Prompt + generation budget in tokens (Config::max_seq_len); 0 before init().
    int max_seq_len() const;

    // Worker loop for ranks 1 and 2 (runs in lockstep with rank 0 via `Tp3RdmaComm::broadcast_cmd`)
    void run_worker_loop();

    // Rank 0 generation entry point (streams tokens via optional callback)
    bool generate(const std::vector<int32_t>& prompt_ids,
                  const GenerationParams& params,
                  std::vector<int32_t>* out_ids,
                  GenerationMetrics* out_metrics,
                  void (*on_token)(int32_t tok, void* user) = nullptr,
                  void* user_ctx = nullptr);

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

class BpeTokenizer {
public:
    BpeTokenizer();
    ~BpeTokenizer();
    bool load(const char* tokenizer_json_path);
    std::vector<int32_t> encode(const std::string& text, bool add_bos = false) const;
    std::vector<int32_t> encode_chat(const std::vector<std::pair<std::string, std::string>>& messages,
                                     bool enable_thinking = false) const;
    std::string decode_token(int32_t token_id) const;
    std::string decode(const std::vector<int32_t>& ids) const;
    int vocab_size() const;
private:
    struct Impl;
    Impl* impl_ = nullptr;
};

int run_http_server(AldriseDsv41Engine& engine, const BpeTokenizer& tokenizer,
                    const char* bind_host, int port);

} // namespace aldrise_dsv41
