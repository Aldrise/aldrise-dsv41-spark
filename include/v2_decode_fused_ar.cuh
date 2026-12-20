#pragma once
// ALDRISE Wave-7 S1: Fused TP4 decode ring AllReduce + mHC post-collapse.
// Mathematically identical to Ring::allreduce / small<0>
// (sum8 order, explicit PTX add.rn.f32, single BF16 round) and
// Ring::allreduce_f32_to_bf16 (FP32 partials, one final BF16 round), followed
// directly by the exact mhc_post_and_next_collapse arithmetic.
// Decode-only header; no edits to v2_lean_rdma.cuh are required.

#include "v2_lean_rdma.cuh"
#include "mhc_kernels_impl.cuh"
#include <cuda_runtime.h>

namespace aldrise_dsv41::v2_fused {

constexpr size_t kMetaBytes = 4096;

inline dsv41_v2::detail::Control* ring_ctrl(const dsv41_v2::Ring& ring) {
    auto* tx = reinterpret_cast<dsv41_v2::Byte*>(ring.tx_mr());
    return reinterpret_cast<dsv41_v2::detail::Control*>(tx - kMetaBytes);
}

inline size_t ring_bank_bytes(const dsv41_v2::Ring& ring) {
    using dsv41_v2::BF16;
    if (ring.asymmetric()) {
        const size_t lp = static_cast<size_t>(ring.loc_pad(dsv41_v2::MaxM));
        return size_t(4) * lp * size_t(dsv41_v2::H) * sizeof(BF16);
    }
    return size_t(dsv41_v2::MaxM) * size_t(dsv41_v2::H) * sizeof(BF16);
}

__device__ __forceinline__ bool wait_seq(dsv41_v2::detail::Control* ctrl, uint32_t seq) {
    return dsv41_v2::detail::wait_done(ctrl, seq);
}
__device__ __forceinline__ void store_gpu(uint32_t* p, uint32_t v) {
    asm volatile("st.release.gpu.global.u32 [%0],%1;" :: "l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ uint32_t load_gpu(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.acquire.gpu.global.u32 %0,[%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

template <bool Quant>
static __global__ __launch_bounds__(640)
void allreduce_post_collapse_kernel(
        const __nv_bfloat16* __restrict__ local,
        int rank, int m_total,
        dsv41_v2::detail::Control* __restrict__ ctrl,
        dsv41_v2::Byte* __restrict__ tx,
        size_t bank_bytes,
        const __nv_bfloat16* __restrict__ residual,
        const float* __restrict__ post,
        const float* __restrict__ comb,
        __nv_bfloat16* __restrict__ out_h,
        const float* __restrict__ next_pre_mix,
        const __nv_bfloat16* __restrict__ next_rms_weight,
        __nv_bfloat16* __restrict__ out_next_x,
        __nv_bfloat16* __restrict__ opt_tap_15360,
        int opt_tap_slot,
        const __nv_bfloat16* __restrict__ addend,
        uint8_t* __restrict__ out_fp8,
        uint8_t* __restrict__ out_scale) {
    using namespace aldrise_dsv41::mhc_detail;
    const int tid = threadIdx.x;
    const uint32_t nbytes = static_cast<uint32_t>(m_total) * kDim * 2u;
    __shared__ uint32_t s_old, s_tag;
    __shared__ int s_ok;
    if (tid == 0) {
        s_ok = 1;
        s_old = dsv41_v2::detail::load_sys(&ctrl->seq);
        s_tag = s_old ^ 0xA5A5A5A5u;
        store_gpu(&ctrl->band_ready[blockIdx.x], s_tag);
    }
    __syncthreads();
    const uint32_t old = s_old;
    if (blockIdx.x == 0) {
        if (tid == 0) {
            s_ok = 1;
            for (uint32_t b = 0; b < gridDim.x; ++b) {
                bool done_b = false;
                while (!done_b) {
                    if (load_gpu(&ctrl->band_ready[b]) == s_tag) done_b = true;
                    else if (dsv41_v2::detail::load_sys(&ctrl->error)) { s_ok = 0; break; }
                    else __nanosleep(256);
                }
                if (!s_ok) break;
            }
        }
        __syncthreads();
        if (!s_ok) return;
        if (reinterpret_cast<const void*>(local) != reinterpret_cast<const void*>(tx)) {
            const uint4* lsrc = reinterpret_cast<const uint4*>(local);
            uint4* tdst = reinterpret_cast<uint4*>(tx);
            for (uint32_t i = tid; i < nbytes / 16u; i += blockDim.x) tdst[i] = lsrc[i];
        }
        __syncthreads();
        if (tid == 0) {
            const uint32_t seq = dsv41_v2::detail::publish(ctrl, dsv41_v2::Decode, nbytes);
            s_ok = wait_seq(ctrl, seq) ? 1 : 0;
            store_gpu(&ctrl->band_ready[15], s_ok ? (old + 1u) : 0u);
        }
        __syncthreads();
        if (!s_ok) return;
    } else {
        if (tid == 0) {
            s_ok = 0;
            bool done = false;
            while (!done) {
                const uint32_t f = load_gpu(&ctrl->band_ready[15]);
                if (f == old + 1u) { s_ok = 1; done = true; }
                else if (f == 0u) { s_ok = 0; done = true; }
                else __nanosleep(1024);
            }
        }
        __syncthreads();
        if (!s_ok) return;
    }
    const uint32_t bank = (old + 1u) & 1u;
    const size_t stride = static_cast<size_t>(nbytes);
    const dsv41_v2::Byte* rx = tx + bank_bytes * (1u + bank);
    const uint4* lsrc = reinterpret_cast<const uint4*>(local);
    const int rpb = (m_total > 12) ? 2 : 1;
    for (int rr = 0; rr < rpb; ++rr) {
        const int m = blockIdx.x * rpb + rr;
        if (m >= m_total) break;
        const uint4* p[4];
        const uint32_t row_u4 = static_cast<uint32_t>(m) * (kDim / 8) + static_cast<uint32_t>(tid);
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            p[r] = (r == rank)
                ? (lsrc + row_u4)
                : (reinterpret_cast<const uint4*>(rx + size_t(r) * stride) + row_u4);
        }
        const uint4 sum = dsv41_v2::detail::sum8(p[0], p[1], p[2], p[3]);
        union Pack { uint4 u; float4 f; } xv_pack;
        xv_pack.u = sum;
        mhc_post_and_next_collapse_core<Quant>(
            m, tid, xv_pack.f, residual, post, comb, out_h, next_pre_mix, next_rms_weight,
            out_next_x, opt_tap_15360, opt_tap_slot, m_total, addend, out_fp8, out_scale);
    }
}

// FP32 partials -> one BF16 round matching small_f32_bf16, then mHC post.
template <bool Quant>
static __global__ __launch_bounds__(640)
void allreduce_f32_post_collapse_kernel(
        const float* __restrict__ local,
        int rank, int m_total,
        dsv41_v2::detail::Control* __restrict__ ctrl,
        dsv41_v2::Byte* __restrict__ tx,
        size_t bank_bytes,
        const __nv_bfloat16* __restrict__ residual,
        const float* __restrict__ post,
        const float* __restrict__ comb,
        __nv_bfloat16* __restrict__ out_h,
        const float* __restrict__ next_pre_mix,
        const __nv_bfloat16* __restrict__ next_rms_weight,
        __nv_bfloat16* __restrict__ out_next_x,
        __nv_bfloat16* __restrict__ opt_tap_15360,
        int opt_tap_slot,
        const __nv_bfloat16* __restrict__ addend,
        uint8_t* __restrict__ out_fp8,
        uint8_t* __restrict__ out_scale) {
    using namespace aldrise_dsv41::mhc_detail;
    const int tid = threadIdx.x;
    const uint32_t nbytes = static_cast<uint32_t>(m_total) * kDim * 4u;
    __shared__ uint32_t s_old, s_tag;
    __shared__ int s_ok;
    if (tid == 0) {
        s_ok = 1;
        s_old = dsv41_v2::detail::load_sys(&ctrl->seq);
        s_tag = s_old ^ 0xA5A5A5A5u;
        store_gpu(&ctrl->band_ready[blockIdx.x], s_tag);
    }
    __syncthreads();
    const uint32_t old = s_old;
    if (blockIdx.x == 0) {
        if (tid == 0) {
            s_ok = 1;
            for (uint32_t b = 0; b < gridDim.x; ++b) {
                bool done_b = false;
                while (!done_b) {
                    if (load_gpu(&ctrl->band_ready[b]) == s_tag) done_b = true;
                    else if (dsv41_v2::detail::load_sys(&ctrl->error)) { s_ok = 0; break; }
                    else __nanosleep(256);
                }
                if (!s_ok) break;
            }
        }
        __syncthreads();
        if (!s_ok) return;
        if (reinterpret_cast<const void*>(local) != reinterpret_cast<const void*>(tx)) {
            const uint4* lsrc = reinterpret_cast<const uint4*>(local);
            uint4* tdst = reinterpret_cast<uint4*>(tx);
            for (uint32_t i = tid; i < nbytes / 16u; i += blockDim.x) tdst[i] = lsrc[i];
        }
        __syncthreads();
        if (tid == 0) {
            const uint32_t seq = dsv41_v2::detail::publish(ctrl, dsv41_v2::Decode, nbytes);
            s_ok = wait_seq(ctrl, seq) ? 1 : 0;
            store_gpu(&ctrl->band_ready[15], s_ok ? (old + 1u) : 0u);
        }
        __syncthreads();
        if (!s_ok) return;
    } else {
        if (tid == 0) {
            s_ok = 0;
            bool done = false;
            while (!done) {
                const uint32_t f = load_gpu(&ctrl->band_ready[15]);
                if (f == old + 1u) { s_ok = 1; done = true; }
                else if (f == 0u) { s_ok = 0; done = true; }
                else __nanosleep(1024);
            }
        }
        __syncthreads();
        if (!s_ok) return;
    }
    const uint32_t bank = (old + 1u) & 1u;
    const size_t stride = static_cast<size_t>(nbytes);
    const dsv41_v2::Byte* rx = tx + bank_bytes * (1u + bank);
    const float4* lsrc = reinterpret_cast<const float4*>(local);
    const int rpb = (m_total > 12) ? 2 : 1;
    for (int rr = 0; rr < rpb; ++rr) {
        const int m = blockIdx.x * rpb + rr;
        if (m >= m_total) break;
        const float4* rptr[4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            rptr[r] = (r == rank)
                ? lsrc
                : reinterpret_cast<const float4*>(rx + size_t(r) * stride);
        }
        uint2 pk[2];
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint32_t idx = static_cast<uint32_t>(m) * (kDim / 4) + static_cast<uint32_t>(tid) * 2u + h;
            const float4 a = __ldcv(rptr[0] + idx);
            const float4 b = __ldcv(rptr[1] + idx);
            const float4 c = __ldcv(rptr[2] + idx);
            const float4 d = __ldcv(rptr[3] + idx);
            const float x0 = dsv41_v2::detail::add(dsv41_v2::detail::add(dsv41_v2::detail::add(a.x, b.x), c.x), d.x);
            const float x1 = dsv41_v2::detail::add(dsv41_v2::detail::add(dsv41_v2::detail::add(a.y, b.y), c.y), d.y);
            const float x2 = dsv41_v2::detail::add(dsv41_v2::detail::add(dsv41_v2::detail::add(a.z, b.z), c.z), d.z);
            const float x3 = dsv41_v2::detail::add(dsv41_v2::detail::add(dsv41_v2::detail::add(a.w, b.w), c.w), d.w);
            pk[h].x = uint32_t(__bfloat16_as_ushort(__float2bfloat16_rn(x0))) |
                      (uint32_t(__bfloat16_as_ushort(__float2bfloat16_rn(x1))) << 16);
            pk[h].y = uint32_t(__bfloat16_as_ushort(__float2bfloat16_rn(x2))) |
                      (uint32_t(__bfloat16_as_ushort(__float2bfloat16_rn(x3))) << 16);
        }
        union Pack { uint4 u; float4 f; } xv_pack;
        xv_pack.u = make_uint4(pk[0].x, pk[0].y, pk[1].x, pk[1].y);
        mhc_post_and_next_collapse_core<Quant>(
            m, tid, xv_pack.f, residual, post, comb, out_h, next_pre_mix, next_rms_weight,
            out_next_x, opt_tap_15360, opt_tap_slot, m_total, addend, out_fp8, out_scale);
    }
}

inline void allreduce_post_collapse(
        dsv41_v2::Ring& ring, int rank,
        const __nv_bfloat16* local, int m,
        const __nv_bfloat16* residual, const float* post, const float* comb,
        __nv_bfloat16* out_h, const float* next_pre_mix,
        const __nv_bfloat16* next_rms_weight, __nv_bfloat16* out_next_x,
        __nv_bfloat16* opt_tap_15360, int opt_tap_slot,
        cudaStream_t s, const __nv_bfloat16* addend = nullptr,
        uint8_t* out_fp8 = nullptr, uint8_t* out_scale = nullptr) {
    if (m <= 0) return;
    auto* ctrl = ring_ctrl(ring);
    auto* tx = reinterpret_cast<dsv41_v2::Byte*>(ring.tx_mr());
    const size_t bank = ring_bank_bytes(ring);
    using namespace aldrise_dsv41::mhc_detail;
    const int grid_m = (m > 12) ? (m + 1) / 2 : m;
    if (out_fp8 && out_scale) {
        allreduce_post_collapse_kernel<true><<<grid_m, 640, 0, s>>>(
            local, rank, m, ctrl, tx, bank, residual, post, comb, out_h, next_pre_mix,
            next_rms_weight, out_next_x, opt_tap_15360, opt_tap_slot, addend, out_fp8, out_scale);
    } else {
        allreduce_post_collapse_kernel<false><<<grid_m, 640, 0, s>>>(
            local, rank, m, ctrl, tx, bank, residual, post, comb, out_h, next_pre_mix,
            next_rms_weight, out_next_x, opt_tap_15360, opt_tap_slot, addend, out_fp8, out_scale);
    }
}

inline void allreduce_f32_post_collapse(
        dsv41_v2::Ring& ring, int rank,
        const float* local, int m,
        const __nv_bfloat16* residual, const float* post, const float* comb,
        __nv_bfloat16* out_h, const float* next_pre_mix,
        const __nv_bfloat16* next_rms_weight, __nv_bfloat16* out_next_x,
        __nv_bfloat16* opt_tap_15360, int opt_tap_slot,
        cudaStream_t s, const __nv_bfloat16* addend = nullptr,
        uint8_t* out_fp8 = nullptr, uint8_t* out_scale = nullptr) {
    if (m <= 0) return;
    auto* ctrl = ring_ctrl(ring);
    auto* tx = reinterpret_cast<dsv41_v2::Byte*>(ring.tx_mr());
    const size_t bank = ring_bank_bytes(ring);
    using namespace aldrise_dsv41::mhc_detail;
    const int grid_m = (m > 12) ? (m + 1) / 2 : m;
    if (out_fp8 && out_scale) {
        allreduce_f32_post_collapse_kernel<true><<<grid_m, 640, 0, s>>>(
            local, rank, m, ctrl, tx, bank, residual, post, comb, out_h, next_pre_mix,
            next_rms_weight, out_next_x, opt_tap_15360, opt_tap_slot, addend, out_fp8, out_scale);
    } else {
        allreduce_f32_post_collapse_kernel<false><<<grid_m, 640, 0, s>>>(
            local, rank, m, ctrl, tx, bank, residual, post, comb, out_h, next_pre_mix,
            next_rms_weight, out_next_x, opt_tap_15360, opt_tap_slot, addend, out_fp8, out_scale);
    }
}

} // namespace aldrise_dsv41::v2_fused
