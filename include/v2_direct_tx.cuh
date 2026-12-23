#pragma once
// ============================================================================
// Wave 73-r15 (Cut 2): Parity-Known Direct-TX + Last-CTA Atomic Doorbell
// for ALDRISE Engine DSV41 V2 (4x DGX Spark GB10 sm_121a, CUDA 13.0).
//
// Eliminates the intermediate attn_partial BF16 write+read and 1..2 extra
// staging/kick kernel launches per sublayer (80..160 launches/decode step)
// for wo_b (FP8H) and moe_down (MX/TC) while remaining:
//   * 100% 0-ULP bit-exact lossless (identical BF16 rounding & canonical rank sum)
//   * 100% CUDA-Graph-capture safe (all pointers are fixed mapped/device buffers;
//     seq parity tx_s0 vs tx_s1 is resolved dynamically on-GPU from ctrl->seq)
//   * 0 LOCAL / 0 STACK register spills.
// ============================================================================

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>

namespace aldrise_dsv41 {

struct DecodeDirectTx {
    __nv_bfloat16* tx_s0 = nullptr;       // Ring gpu.tx_s0 (used when (seq & 1) == 0)
    __nv_bfloat16* tx_s1 = nullptr;       // Ring gpu.tx_s1 (used when (seq & 1) == 1)
    uint32_t*      ctrl_seq = nullptr;    // &gpu.ctrl->seq (system-coherent pinned)
    uint32_t*      ctrl_bytes = nullptr;  // &gpu.ctrl->bytes
    uint32_t*      ctrl_bands = nullptr;  // &gpu.ctrl->bands
    uint32_t*      ctrl_width = nullptr;  // &gpu.ctrl->width
    uint32_t*      ctrl_op = nullptr;     // reinterpret_cast<uint32_t*>(&gpu.ctrl->op)
    uint32_t*      ctrl_recvd = nullptr;  // &gpu.ctrl->decode_received (nullable if !reset_recvd)
    uint32_t*      dflag = nullptr;       // gpu.dflag ([0]=done flag, [1]=expected seq)
    uint32_t*      cta_cnt = nullptr;     // self-resetting 4B device CTA arrival counter
    uint32_t       bytes = 0u;            // M * 5120 * sizeof(bf16)
    uint32_t       width = 0u;            // B1DecodeWidth when M<=11 && w55_ar_b1, else 0
    uint32_t       op_decode = 3u;        // uint32_t(dsv41_v2::Decode) == 3u
    uint32_t       total_ctas = 0u;       // exact producer grid CTA count (640 / 320 / 160)

#if defined(__CUDACC__)
    __host__ __device__ __forceinline__
#else
    inline
#endif
    bool active() const {
        return total_ctas != 0u && tx_s0 != nullptr && tx_s1 != nullptr &&
               ctrl_seq != nullptr && cta_cnt != nullptr;
    }
};

#if defined(__CUDACC__)
__device__ __forceinline__ uint32_t dtx_next_seq(const DecodeDirectTx& dtx) {
    uint32_t prev_seq = 0u;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];"
                 : "=r"(prev_seq) : "l"(dtx.ctrl_seq) : "memory");
    return prev_seq + 1u;
}

__device__ __forceinline__ __nv_bfloat16* dtx_tx_for_seq(const DecodeDirectTx& dtx, uint32_t seq) {
    return (seq & 1u) ? dtx.tx_s1 : dtx.tx_s0;
}

__device__ __forceinline__ void dtx_store_bf16x2_cs(__nv_bfloat16* dst, float v0, float v1) {
    const __nv_bfloat162 pk = __floats2bfloat162_rn(v0, v1);
    const uint32_t u = *reinterpret_cast<const uint32_t*>(&pk);
    asm volatile("st.global.cs.u32 [%0], %1;" :: "l"(dst), "r"(u) : "memory");
}

__device__ __forceinline__ void dtx_store_bf16_cs(__nv_bfloat16* dst, __nv_bfloat16 v) {
    const uint16_t u = *reinterpret_cast<const uint16_t*>(&v);
    asm volatile("st.global.cs.u16 [%0], %1;" :: "l"(dst), "h"(u) : "memory");
}

// Executed by exactly ONE thread per CTA AFTER all TX stores of that CTA have issued.
// Memory ordering proof:
//   1. Each CTA flushes its TX stores to system scope via __threadfence_system().
//   2. Each CTA increments cta_cnt via atom.acq_rel.gpu.global.add.u32, forming a
//      total release-acquire chain into the single last arriving CTA (prev+1 == total_ctas).
//   3. The last CTA resets cta_cnt=0, resets dflag[0]=0 & publishes dflag[1]=seq for the
//      following fused AR+mHC kernel, fills ctrl->{op,bytes,bands,width,decode_received},
//      and rings the CPU RDMA poller doorbell via st.release.sys.global.u32(&ctrl->seq, seq).
__device__ __forceinline__ void dtx_last_cta_doorbell(const DecodeDirectTx& dtx, uint32_t seq) {
    __threadfence_system();
    uint32_t prev = 0u;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                 : "=r"(prev) : "l"(dtx.cta_cnt) : "memory");
    if (prev + 1u == dtx.total_ctas) {
        asm volatile("st.release.gpu.global.u32 [%0], 0;" :: "l"(dtx.cta_cnt) : "memory");
        if (dtx.dflag) {
            asm volatile("st.release.gpu.global.u32 [%0], 0;" :: "l"(dtx.dflag) : "memory");
            asm volatile("st.release.gpu.global.u32 [%0], %1;"
                         :: "l"(dtx.dflag + 1), "r"(seq) : "memory");
        }
        *dtx.ctrl_op = dtx.op_decode;
        *dtx.ctrl_bytes = dtx.bytes;
        *dtx.ctrl_bands = 1u;
        *dtx.ctrl_width = dtx.width;
        if (dtx.ctrl_recvd) *dtx.ctrl_recvd = seq - 1u;
        asm volatile("st.release.sys.global.u32 [%0], %1;"
                     :: "l"(dtx.ctrl_seq), "r"(seq) : "memory");
    }
}

// Wave 73-r30 (Cut 3): 4-Band Direct-TX Streaming RDMA helper for wo_b & moe_down
// (H=5120 -> 4 bands x 1280 BF16 cols). Producer writes [band][row][1280] directly
// into parity TX slot (resolved from GPU-VRAM dflag[1] with 0 C2C reads) and the
// last arriving CTA per band publishes band_ready[band] = (seq ? seq : 1).
struct DecodeBandTx {
    __nv_bfloat16*  tx_s0 = nullptr;      // Ring gpu.tx_s0 ((seq & 1) == 0)
    __nv_bfloat16*  tx_s1 = nullptr;      // Ring gpu.tx_s1 ((seq & 1) == 1)
    uint32_t*       band_ready = nullptr; // gpu.ctrl->band_ready[0..3]
    uint32_t*       band_cnt = nullptr;   // self-resetting 4x4B device counters
    const uint32_t* dflag_seq = nullptr;  // gpu.dflag + 1 (GPU VRAM, 0 C2C reads)
    uint32_t        ctas_per_band = 0u;   // exact producer CTAs per 1280-col band (40 or 20)
    uint32_t        mode = 0u;            // 0..2: Direct-TX; 3..5: r38 L2-Band-Copy; 6..7: r40 Banded Owner-AG
    __nv_bfloat16*  out_buf = nullptr;    // normal GPU DRAM staging buffer for L2-Band-Copy
    int             rank = -1;            // TP rank (0..3); skips self-shard copy in Banded Owner-AG

    __host__ __device__ __forceinline__ bool active() const {
        return ctas_per_band != 0u && tx_s0 != nullptr && tx_s1 != nullptr &&
               band_ready != nullptr && band_cnt != nullptr && dflag_seq != nullptr;
    }
};

__device__ __forceinline__ uint32_t btx_seq(const DecodeBandTx& btx) {
    uint32_t seq = 0u;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];"
                 : "=r"(seq) : "l"(btx.dflag_seq) : "memory");
    return seq;
}

__device__ __forceinline__ __nv_bfloat16* btx_tx_for_seq(const DecodeBandTx& btx, uint32_t seq) {
    return (seq & 1u) ? btx.tx_s1 : btx.tx_s0;
}

__device__ __forceinline__ void btx_band_arrive(const DecodeBandTx& btx, int band, uint32_t seq) {
    __threadfence_system();
    uint32_t prev = 0u;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                 : "=r"(prev) : "l"(btx.band_cnt + band) : "memory");
    if (prev + 1u == btx.ctas_per_band) {
        asm volatile("st.release.gpu.global.u32 [%0], 0;"
                     :: "l"(btx.band_cnt + band) : "memory");
        const uint32_t tok = seq ? seq : 1u;
        asm volatile("st.release.sys.global.u32 [%0], %1;"
                     :: "l"(btx.band_ready + band), "r"(tok) : "memory");
    }
}
#else
struct DecodeBandTx {
    __nv_bfloat16*  tx_s0 = nullptr;
    __nv_bfloat16*  tx_s1 = nullptr;
    uint32_t*       band_ready = nullptr;
    uint32_t*       band_cnt = nullptr;
    const uint32_t* dflag_seq = nullptr;
    uint32_t        ctas_per_band = 0u;
    uint32_t        mode = 0u;
    __nv_bfloat16*  out_buf = nullptr;
    inline bool active() const {
        return ctas_per_band != 0u && tx_s0 != nullptr && tx_s1 != nullptr &&
               band_ready != nullptr && band_cnt != nullptr && dflag_seq != nullptr;
    }
};
#endif

} // namespace aldrise_dsv41
