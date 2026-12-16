#include "dsv41_aldrise.cuh"
#include <map>
#include <tuple>
#include <cmath>
#include <algorithm>
#include <mutex>
namespace aldrise_dsv41 {
__global__ void pack_lt_scales_kernel(const uint8_t* __restrict__ raw, uint8_t* __restrict__ dst,
        int rows, int cols, int row_block, int raw_pitch, int raw_col_off, int raw_rows) {
    int ng = (cols + 31) / 32, nk4 = (ng + 3) / 4, mtiles = (rows + 127) / 128;
    size_t total = (size_t)mtiles * nk4 * 512, i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    int g4 = (int)(i & 3); size_t t = i >> 2;
    int b = (int)(t & 3); t >>= 2; int r = (int)(t & 31); t >>= 5;
    int k = (int)(t % nk4); size_t blk = t / nk4;
    int row = (int)(blk * 128 + b * 32 + r), group = k * 4 + g4;
    uint8_t v = 127;
    if (group < ng && row < rows) {
        int rr = row / row_block;
        if (rr < raw_rows) v = raw[(size_t)rr * raw_pitch + raw_col_off + group];
    }
    dst[i] = v; }
static cudaError_t launch_pack(const uint8_t* raw, uint8_t* dst, int rows, int cols,
        int row_block, int raw_pitch, int raw_col_off, int raw_rows, cudaStream_t s) {
    size_t bytes = Fp8GemmWorkspace::lt_packed_scale_bytes(rows, cols);
    pack_lt_scales_kernel<<<(int)((bytes + 255) / 256), 256, 0, s>>>(
        raw, dst, rows, cols, row_block, raw_pitch, raw_col_off, raw_rows);
    return cudaGetLastError(); }
__device__ __forceinline__ void warp_qscale(float val, uint8_t& ue, float& inv_s) {
    float m = fabsf(val);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    ue = float_to_ue8m0_ceil(fmaxf(m, 1e-4f), 1.0f / 448.0f);
    inv_s = 1.0f / ue8m0_to_float(ue); }
__global__ void quantize_act_kernel(const __nv_bfloat16* __restrict__ x, uint8_t* __restrict__ xf,
        uint8_t* __restrict__ xs, int M, int K) {
    int ng = (K + 31) / 32; long long total = (long long)M * ng;
    long long wg = (long long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (wg >= total) return;
    int lane = threadIdx.x & 31, row = (int)(wg / ng), kb = (int)(wg % ng), col = kb * 32 + lane;
    float val = col < K ? __bfloat162float(x[(size_t)row * K + col]) : 0.f;
    uint8_t ue; float inv_s; warp_qscale(val, ue, inv_s);
    if (col < K) {
        float qv = fminf(fmaxf(val * inv_s, -448.f), 448.f);
        xf[(size_t)row * K + col] = (uint8_t)__nv_cvt_float_to_fp8(qv, __NV_SATFINITE, __NV_E4M3);
    }
    if (lane == 0) xs[(size_t)row * ng + kb] = ue; }
__global__ void quantize_inplace_kernel(__nv_bfloat16* __restrict__ x, int M, int K) {
    int ng = (K + 31) / 32; long long total = (long long)M * ng;
    long long wg = (long long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (wg >= total) return;
    int lane = threadIdx.x & 31, row = (int)(wg / ng), kb = (int)(wg % ng), col = kb * 32 + lane;
    float val = col < K ? __bfloat162float(x[(size_t)row * K + col]) : 0.f;
    uint8_t ue; float inv_s; warp_qscale(val, ue, inv_s);
    if (col < K) {
        float qv = fminf(fmaxf(val * inv_s, -448.f), 448.f);
        __nv_fp8_storage_t q = __nv_cvt_float_to_fp8(qv, __NV_SATFINITE, __NV_E4M3);
        __half hv = __half(__nv_cvt_fp8_to_halfraw(q, __NV_E4M3));
        x[(size_t)row * K + col] = __float2bfloat16(__half2float(hv) * ue8m0_to_float(ue));
    } }
__device__ __forceinline__ void store_out(float* p, float v) { *p = v; }
__device__ __forceinline__ void store_out(__nv_bfloat16* p, float v) { *p = __float2bfloat16(v); }
template <typename OutT, bool STAGE_B>
__global__ void fp8_mma_kernel(const uint8_t* __restrict__ A, int lda, const uint8_t* __restrict__ sA,
        int ldsa, int sa_g, int a_g, const uint8_t* __restrict__ B, int ldb,
        const uint8_t* __restrict__ sB, int ldsb, int sb_g, int b_g,
        OutT* __restrict__ C, int ldc, int c_g, int M, int N, int K,
        int split_k = 1, size_t split_stride = 0,
        const DeviceStepState* __restrict__ skip_step = nullptr, int skip_max_sp = -1) {
    if (skip_step && skip_step->start_pos <= skip_max_sp) return;
    int gz = blockIdx.z / split_k;
    int sk = blockIdx.z - gz * split_k;
    int k_blocks_total = K >> 5;
    int k_blocks_per_sk = k_blocks_total / split_k;
    int k_begin = (sk * k_blocks_per_sk) << 5;
    int k_end = (sk == split_k - 1) ? K : ((sk + 1) * k_blocks_per_sk) << 5;
    A += (size_t)gz * a_g; sA += (size_t)gz * sa_g; B += (size_t)gz * b_g;
    sB += (size_t)gz * sb_g; C += (size_t)sk * split_stride + (size_t)gz * c_g;
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, group = lane >> 2, tid = lane & 3;
    int n0 = blockIdx.x * 64 + warp * 8, m0 = blockIdx.y * 16;
    int col_b = n0 + group, row0 = m0 + group, row1 = row0 + 8;
    bool nv = n0 < N, r0v = row0 < M, r1v = row1 < M;
    __shared__ __align__(16) uint32_t sA_tile[2][16 * 20];
    __shared__ __align__(16) uint32_t sB_tile[STAGE_B ? 2 : 1][STAGE_B ? 64 * 20 : 1];
    __shared__ float sA_s[2][16][2];
    int lrA = threadIdx.x >> 4, cw = threadIdx.x & 15;
    int lrB = threadIdx.x >> 2, ckB = threadIdx.x & 3;
    int srow = threadIdx.x >> 1, ssub = threadIdx.x & 1;
    int growA = m0 + lrA, growB = blockIdx.x * 64 + lrB, sr = m0 + srow;
    int lr_w = warp * 8 + group;
    float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
    int k = k_begin;
    if (k + 64 <= k_end) {
        uint32_t av = (growA < M) ? __ldg((const uint32_t*)(A + (size_t)growA * lda + k + cw * 4)) : 0u;
        sA_tile[0][lrA * 20 + cw] = av;
        if constexpr (STAGE_B) {
            uint4 bv = make_uint4(0, 0, 0, 0);
            if (growB < N) bv = __ldcs((const uint4*)(B + (size_t)growB * ldb + k + ckB * 16));
            *(uint4*)&sB_tile[0][lrB * 20 + ckB * 4] = bv;
        }
        if (threadIdx.x < 32) {
            int kb = (k >> 5) + ssub;
            sA_s[0][srow][ssub] = (sr < M) ? ue8m0_to_float(__ldg(sA + (size_t)sr * ldsa + kb)) : 0.f;
        }
        __syncthreads();
    }
    int buf = 0;
    for (; k + 64 <= k_end; k += 64) {
        uint32_t b0 = 0, b1 = 0, b0n = 0, b1n = 0;
        uint4 bv_next = make_uint4(0, 0, 0, 0);
        if constexpr (!STAGE_B) {
            if (col_b < N) {
                const uint8_t* bp = B + (size_t)col_b * ldb + k + tid * 4;
                b0 = __ldg((const uint32_t*)(bp));
                b1 = __ldg((const uint32_t*)(bp + 16));
                b0n = __ldg((const uint32_t*)(bp + 32));
                b1n = __ldg((const uint32_t*)(bp + 48));
            }
        }
        int k2 = k + 64;
        bool has_next = (k2 + 64 <= k_end);
        uint32_t av_next = 0;
        uint8_t sn_raw = 127;
        bool sn_ok = false;
        if (has_next) {
            if constexpr (STAGE_B) {
                if (growB < N) bv_next = __ldcs((const uint4*)(B + (size_t)growB * ldb + k2 + ckB * 16));
            }
            if (growA < M) av_next = __ldg((const uint32_t*)(A + (size_t)growA * lda + k2 + cw * 4));
            if (threadIdx.x < 32 && sr < M) {
                sn_raw = __ldg(sA + (size_t)sr * ldsa + (k2 >> 5) + ssub);
                sn_ok = true;
            }
        }
        int kb = k >> 5;
        float sb = nv ? ue8m0_to_float(sB[(size_t)(n0 >> 5) * ldsb + kb]) : 0.f;
        float sbn = nv ? ue8m0_to_float(sB[(size_t)(n0 >> 5) * ldsb + kb + 1]) : 0.f;
        float sa00 = sA_s[buf][group][0], sa10 = sA_s[buf][group + 8][0];
        float sa01 = sA_s[buf][group][1], sa11 = sA_s[buf][group + 8][1];
        uint32_t a0 = sA_tile[buf][group * 20 + tid];
        uint32_t a1 = sA_tile[buf][(group + 8) * 20 + tid];
        uint32_t a2 = sA_tile[buf][group * 20 + 4 + tid];
        uint32_t a3 = sA_tile[buf][(group + 8) * 20 + 4 + tid];
        uint32_t a0n = sA_tile[buf][group * 20 + 8 + tid];
        uint32_t a1n = sA_tile[buf][(group + 8) * 20 + 8 + tid];
        uint32_t a2n = sA_tile[buf][group * 20 + 12 + tid];
        uint32_t a3n = sA_tile[buf][(group + 8) * 20 + 12 + tid];
        if constexpr (STAGE_B) {
            b0 = sB_tile[buf][lr_w * 20 + tid];
            b1 = sB_tile[buf][lr_w * 20 + 4 + tid];
            b0n = sB_tile[buf][lr_w * 20 + 8 + tid];
            b1n = sB_tile[buf][lr_w * 20 + 12 + tid];
        }
        float t0 = 0.f, t1 = 0.f, t2 = 0.f, t3 = 0.f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
        asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+f"(t0), "+f"(t1), "+f"(t2), "+f"(t3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
        acc0 = fmaf(t0, sa00 * sb, acc0); acc1 = fmaf(t1, sa00 * sb, acc1);
        acc2 = fmaf(t2, sa10 * sb, acc2); acc3 = fmaf(t3, sa10 * sb, acc3);
        t0 = 0.f; t1 = 0.f; t2 = 0.f; t3 = 0.f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
        asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+f"(t0), "+f"(t1), "+f"(t2), "+f"(t3)
            : "r"(a0n), "r"(a1n), "r"(a2n), "r"(a3n), "r"(b0n), "r"(b1n));
#endif
        acc0 = fmaf(t0, sa01 * sbn, acc0); acc1 = fmaf(t1, sa01 * sbn, acc1);
        acc2 = fmaf(t2, sa11 * sbn, acc2); acc3 = fmaf(t3, sa11 * sbn, acc3);
        if (has_next) {
            if constexpr (STAGE_B)
                *(uint4*)&sB_tile[buf ^ 1][lrB * 20 + ckB * 4] = bv_next;
            sA_tile[buf ^ 1][lrA * 20 + cw] = av_next;
            if (threadIdx.x < 32)
                sA_s[buf ^ 1][srow][ssub] = sn_ok ? ue8m0_to_float(sn_raw) : 0.f;
        }
        __syncthreads();
        buf ^= 1;
    }
    if (k < k_end) {
        uint32_t av = (growA < M && cw < 8)
            ? __ldg((const uint32_t*)(A + (size_t)growA * lda + k + cw * 4)) : 0u;
        sA_tile[buf][lrA * 20 + cw] = av;
        if constexpr (STAGE_B) {
            uint4 bv = make_uint4(0, 0, 0, 0);
            if (growB < N && ckB < 2)
                bv = __ldcs((const uint4*)(B + (size_t)growB * ldb + k + ckB * 16));
            *(uint4*)&sB_tile[buf][lrB * 20 + ckB * 4] = bv;
        }
        if (threadIdx.x < 32)
            sA_s[buf][srow][ssub] = (ssub == 0 && sr < M)
                ? ue8m0_to_float(sA[(size_t)sr * ldsa + (k >> 5)]) : 0.f;
        __syncthreads();
        uint32_t b0 = 0, b1 = 0;
        if constexpr (STAGE_B) {
            b0 = sB_tile[buf][lr_w * 20 + tid];
            b1 = sB_tile[buf][lr_w * 20 + 4 + tid];
        } else if (col_b < N) {
            const uint8_t* bp = B + (size_t)col_b * ldb + k + tid * 4;
            b0 = __ldg((const uint32_t*)(bp));
            b1 = __ldg((const uint32_t*)(bp + 16));
        }
        float sb = nv ? ue8m0_to_float(sB[(size_t)(n0 >> 5) * ldsb + (k >> 5)]) : 0.f;
        float sa0 = sA_s[buf][group][0], sa1 = sA_s[buf][group + 8][0];
        uint32_t a0 = sA_tile[buf][group * 20 + tid];
        uint32_t a1 = sA_tile[buf][(group + 8) * 20 + tid];
        uint32_t a2 = sA_tile[buf][group * 20 + 4 + tid];
        uint32_t a3 = sA_tile[buf][(group + 8) * 20 + 4 + tid];
        float t0 = 0.f, t1 = 0.f, t2 = 0.f, t3 = 0.f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
        asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+f"(t0), "+f"(t1), "+f"(t2), "+f"(t3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
        acc0 = fmaf(t0, sa0 * sb, acc0); acc1 = fmaf(t1, sa0 * sb, acc1);
        acc2 = fmaf(t2, sa1 * sb, acc2); acc3 = fmaf(t3, sa1 * sb, acc3);
    }
    int c0 = n0 + tid * 2, c1 = c0 + 1;
    if (r0v && c0 < N) store_out(C + (size_t)row0 * ldc + c0, acc0);
    if (r0v && c1 < N) store_out(C + (size_t)row0 * ldc + c1, acc1);
    if (r1v && c0 < N) store_out(C + (size_t)row1 * ldc + c0, acc2);
    if (r1v && c1 < N) store_out(C + (size_t)row1 * ldc + c1, acc3); }
template <typename OutT>
static void launch_fp8_mma(dim3 g, const uint8_t* A, int lda, const uint8_t* sA,
        int ldsa, int sa_g, int a_g, const uint8_t* B, int ldb,
        const uint8_t* sB, int ldsb, int sb_g, int b_g,
        OutT* C, int ldc, int c_g, int M, int N, int K,
        int split_k, size_t split_stride, bool staged, cudaStream_t s,
        const DeviceStepState* skip_step = nullptr, int skip_max_sp = -1) {
    if (staged)
        fp8_mma_kernel<OutT, true><<<g, 256, 0, s>>>(A, lda, sA, ldsa, sa_g, a_g, B, ldb,
            sB, ldsb, sb_g, b_g, C, ldc, c_g, M, N, K, split_k, split_stride, skip_step, skip_max_sp);
    else
        fp8_mma_kernel<OutT, false><<<g, 256, 0, s>>>(A, lda, sA, ldsa, sa_g, a_g, B, ldb,
            sB, ldsb, sb_g, b_g, C, ldc, c_g, M, N, K, split_k, split_stride, skip_step, skip_max_sp);
}
template <typename OutT>
__global__ void reduce_splitk_kernel(const float* __restrict__ partials, OutT* __restrict__ dst,
        size_t stride, int split_k,
        const DeviceStepState* __restrict__ skip_step = nullptr, int skip_max_sp = -1) {
    if (skip_step && skip_step->start_pos <= skip_max_sp) return;
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= stride) return;
    float s = 0.f;
    for (int sk = 0; sk < split_k; ++sk) s += partials[(size_t)sk * stride + i];
    store_out(dst + i, s);
}
__global__ void f32_to_bf16_kernel(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2bfloat16(src[i]); }
__global__ void top1_kernel(const float* __restrict__ logits, int pitch, int valid,
        Top1Pair* __restrict__ out, int M, int vocab_offset) {
    int row = blockIdx.x; if (row >= M) return;
    int n = valid < pitch ? valid : pitch;
    const float* p = logits + (size_t)row * pitch;
    float best = -3.402823466e+38F; int besti = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float v = p[i]; if (v > best || (v == best && i < besti)) { best = v; besti = i; } }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, best, o); int oi = __shfl_xor_sync(0xffffffffu, besti, o);
        if (ov > best || (ov == best && oi < besti)) { best = ov; besti = oi; } }
    __shared__ float sv[8]; __shared__ int si[8];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) { sv[warp] = best; si[warp] = besti; }
    __syncthreads();
    if (warp == 0) {
        int nw = blockDim.x >> 5;
        best = lane < nw ? sv[lane] : -3.402823466e+38F; besti = lane < nw ? si[lane] : 0;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, best, o); int oi = __shfl_xor_sync(0xffffffffu, besti, o);
            if (ov > best || (ov == best && oi < besti)) { best = ov; besti = oi; } }
        if (lane == 0) { out[row].logit = best; out[row].token_id = vocab_offset + besti; } } }

// ----------------------------------------------------------------------------
// Stock BF16 LM head: FP32-accumulating BF16 MMA kernel for small M (<= 16).
// 8 warps (256 threads), 64 N-rows/block, K tile = 64 bf16, double-buffered
// shared staging of A[16, 64] and B[64, 64]; each warp computes one m16n8 tile.
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(256)
void bf16_head_mma_kernel(const __nv_bfloat16* __restrict__ A,
                          const __nv_bfloat16* __restrict__ B,
                          float* __restrict__ C,
                          int M, int N, int K) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int t4 = lane & 3;
    const int nbase = blockIdx.x * 64;
    const int ntiles = K / 64;

    // 72-bf16 (9 uint4) padded row stride removes 8-way shared bank conflicts.
    constexpr int S_ROW_U4 = 9;
    constexpr int S_ROW_BF16 = S_ROW_U4 * 8;
    __shared__ __align__(16) uint4 sA_u4[2][16 * S_ROW_U4];
    __shared__ __align__(16) uint4 sB_u4[2][64 * S_ROW_U4];

    const int a_row = tid >> 3;
    const int a_ck = tid & 7;
    const int b_row0 = tid >> 3;
    const int b_ck0 = tid & 7;
    const int b_row1 = (tid + 256) >> 3;
    const int b_ck1 = (tid + 256) & 7;
    const int sB_row = warp * 8 + group;

    float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;

    auto load_a = [&](int kt, uint4& v) {
        if (tid < 128) {
            if (a_row < M)
                v = __ldg(reinterpret_cast<const uint4*>(
                    A + (size_t)a_row * K + (size_t)kt * 64 + a_ck * 8));
            else
                v = make_uint4(0, 0, 0, 0);
        }
    };
    auto load_b = [&](int kt, uint4& v0, uint4& v1) {
        int gr0 = nbase + b_row0;
        v0 = (gr0 < N)
            ? __ldcs(reinterpret_cast<const uint4*>(
                  B + (size_t)gr0 * K + (size_t)kt * 64 + b_ck0 * 8))
            : make_uint4(0, 0, 0, 0);
        int gr1 = nbase + b_row1;
        v1 = (gr1 < N)
            ? __ldcs(reinterpret_cast<const uint4*>(
                  B + (size_t)gr1 * K + (size_t)kt * 64 + b_ck1 * 8))
            : make_uint4(0, 0, 0, 0);
    };

    uint4 a_reg = make_uint4(0, 0, 0, 0), b_reg0, b_reg1;
    load_a(0, a_reg);
    load_b(0, b_reg0, b_reg1);
    if (tid < 128) sA_u4[0][a_row * S_ROW_U4 + a_ck] = a_reg;
    sB_u4[0][b_row0 * S_ROW_U4 + b_ck0] = b_reg0;
    sB_u4[0][b_row1 * S_ROW_U4 + b_ck1] = b_reg1;
    __syncthreads();

    int buf = 0;
    for (int kt = 0; kt < ntiles; ++kt) {
        bool has_next = (kt + 1 < ntiles);
        uint4 na = make_uint4(0, 0, 0, 0), nb0, nb1;
        if (has_next) {
            load_a(kt + 1, na);
            load_b(kt + 1, nb0, nb1);
        }
        const __nv_bfloat16* sA = reinterpret_cast<const __nv_bfloat16*>(sA_u4[buf]);
        const __nv_bfloat16* sB = reinterpret_cast<const __nv_bfloat16*>(sB_u4[buf]);
#pragma unroll
        for (int ks = 0; ks < 64; ks += 16) {
            int koff = ks + t4 * 2;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(sA + group * S_ROW_BF16 + koff);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(sA + (group + 8) * S_ROW_BF16 + koff);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(sA + group * S_ROW_BF16 + koff + 8);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(sA + (group + 8) * S_ROW_BF16 + koff + 8);
            uint32_t b0 = *reinterpret_cast<const uint32_t*>(sB + sB_row * S_ROW_BF16 + koff);
            uint32_t b1 = *reinterpret_cast<const uint32_t*>(sB + sB_row * S_ROW_BF16 + koff + 8);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
        }
        if (has_next) {
            if (tid < 128) sA_u4[buf ^ 1][a_row * S_ROW_U4 + a_ck] = na;
            sB_u4[buf ^ 1][b_row0 * S_ROW_U4 + b_ck0] = nb0;
            sB_u4[buf ^ 1][b_row1 * S_ROW_U4 + b_ck1] = nb1;
        }
        __syncthreads();
        buf ^= 1;
    }

    int row0 = group;
    int row1 = group + 8;
    int col0 = nbase + warp * 8 + t4 * 2;
    int col1 = col0 + 1;
    if (row0 < M && col0 < N) C[(size_t)row0 * N + col0] = d0;
    if (row0 < M && col1 < N) C[(size_t)row0 * N + col1] = d1;
    if (row1 < M && col0 < N) C[(size_t)row1 * N + col0] = d2;
    if (row1 < M && col1 < N) C[(size_t)row1 * N + col1] = d3;
}

static cublasHandle_t bf16_head_cublas_handle() {
    static cublasHandle_t h = nullptr;
    static std::once_flag once;
    std::call_once(once, []() {
        if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) h = nullptr;
    });
    return h;
}

cudaError_t head_gemm_bf16_f32(const __nv_bfloat16* x, const __nv_bfloat16* head_bf16,
                               int head_rows, float* logits, int M, cudaStream_t s) {
    if (!x || !head_bf16 || !logits || M <= 0 || head_rows <= 0)
        return cudaErrorInvalidValue;
    const int K = HIDDEN_DIM;
    if (M <= 16) {
        if ((K & 63) != 0) return cudaErrorInvalidValue;
        int blocks = (head_rows + 63) / 64;
        bf16_head_mma_kernel<<<blocks, 256, 0, s>>>(
            x, head_bf16, logits, M, head_rows, K);
        return cudaGetLastError();
    }
    cublasHandle_t h = bf16_head_cublas_handle();
    if (!h) return cudaErrorUnknown;
    cublasSetStream(h, s);
    float alpha = 1.0f, beta = 0.0f;
    cublasStatus_t st = cublasGemmEx(
        h, CUBLAS_OP_T, CUBLAS_OP_N,
        head_rows, M, K,
        &alpha,
        head_bf16, CUDA_R_16BF, K,
        x, CUDA_R_16BF, K,
        &beta,
        logits, CUDA_R_32F, head_rows,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    return st == CUBLAS_STATUS_SUCCESS ? cudaSuccess : cudaErrorUnknown;
}

// Fused Stock BF16 LM head MMA + CTA-local 64-col Top-1 reduction for M <= 16:
// Eliminates all 86,272 172KB-strided uncoalesced global logit writes (2.76 MB DRAM bounce) and uses __ldcs
// so streaming the 441.7 MB BF16 LM head never evicts L2-resident activations, KV rings, or DSpark Markov head!
__global__ __launch_bounds__(256)
void bf16_head_mma_top1_kernel(const __nv_bfloat16* __restrict__ A,
                               const __nv_bfloat16* __restrict__ B,
                               Top1Pair* __restrict__ partials,
                               int M, int N, int valid, int K,
                               int num_blocks, int vocab_offset) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int t4 = lane & 3;
    const int nbase = blockIdx.x * 64;
    const int ntiles = K / 64;

    constexpr int S_ROW_U4 = 9;
    constexpr int S_ROW_BF16 = S_ROW_U4 * 8;
    __shared__ __align__(16) uint4 sA_u4[2][16 * S_ROW_U4];
    __shared__ __align__(16) uint4 sB_u4[2][64 * S_ROW_U4];

    const int a_row = tid >> 3;
    const int a_ck = tid & 7;
    const int b_row0 = tid >> 3;
    const int b_ck0 = tid & 7;
    const int b_row1 = (tid + 256) >> 3;
    const int b_ck1 = (tid + 256) & 7;
    const int sB_row = warp * 8 + group;

    float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;

    auto load_a = [&](int kt, uint4& v) {
        if (tid < 128) {
            if (a_row < M)
                v = __ldg(reinterpret_cast<const uint4*>(
                    A + (size_t)a_row * K + (size_t)kt * 64 + a_ck * 8));
            else
                v = make_uint4(0, 0, 0, 0);
        }
    };
    auto load_b = [&](int kt, uint4& v0, uint4& v1) {
        int gr0 = nbase + b_row0;
        v0 = (gr0 < N)
            ? __ldcs(reinterpret_cast<const uint4*>(
                  B + (size_t)gr0 * K + (size_t)kt * 64 + b_ck0 * 8))
            : make_uint4(0, 0, 0, 0);
        int gr1 = nbase + b_row1;
        v1 = (gr1 < N)
            ? __ldcs(reinterpret_cast<const uint4*>(
                  B + (size_t)gr1 * K + (size_t)kt * 64 + b_ck1 * 8))
            : make_uint4(0, 0, 0, 0);
    };

    uint4 a_reg = make_uint4(0, 0, 0, 0), b_reg0, b_reg1;
    load_a(0, a_reg);
    load_b(0, b_reg0, b_reg1);
    if (tid < 128) sA_u4[0][a_row * S_ROW_U4 + a_ck] = a_reg;
    sB_u4[0][b_row0 * S_ROW_U4 + b_ck0] = b_reg0;
    sB_u4[0][b_row1 * S_ROW_U4 + b_ck1] = b_reg1;
    __syncthreads();

    int buf = 0;
    for (int kt = 0; kt < ntiles; ++kt) {
        bool has_next = (kt + 1 < ntiles);
        uint4 na = make_uint4(0, 0, 0, 0), nb0, nb1;
        if (has_next) {
            load_a(kt + 1, na);
            load_b(kt + 1, nb0, nb1);
        }
        const __nv_bfloat16* sA = reinterpret_cast<const __nv_bfloat16*>(sA_u4[buf]);
        const __nv_bfloat16* sB = reinterpret_cast<const __nv_bfloat16*>(sB_u4[buf]);
#pragma unroll
        for (int ks = 0; ks < 64; ks += 16) {
            int koff = ks + t4 * 2;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(sA + group * S_ROW_BF16 + koff);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(sA + (group + 8) * S_ROW_BF16 + koff);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(sA + group * S_ROW_BF16 + koff + 8);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(sA + (group + 8) * S_ROW_BF16 + koff + 8);
            uint32_t b0 = *reinterpret_cast<const uint32_t*>(sB + sB_row * S_ROW_BF16 + koff);
            uint32_t b1 = *reinterpret_cast<const uint32_t*>(sB + sB_row * S_ROW_BF16 + koff + 8);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
        }
        if (has_next) {
            if (tid < 128) sA_u4[buf ^ 1][a_row * S_ROW_U4 + a_ck] = na;
            sB_u4[buf ^ 1][b_row0 * S_ROW_U4 + b_ck0] = nb0;
            sB_u4[buf ^ 1][b_row1 * S_ROW_U4 + b_ck1] = nb1;
        }
        __syncthreads();
        buf ^= 1;
    }

    const int lim = (valid < N) ? valid : N;
    const int col0 = nbase + warp * 8 + t4 * 2;
    const int col1 = col0 + 1;
    __shared__ float s_wval[16][8];
    __shared__ int   s_widx[16][8];

    {
        float bv = (col0 < lim) ? d0 : -3.402823466e+38F;
        int   bi = (col0 < lim) ? col0 : 0;
        if (col1 < lim && (d1 > bv || (d1 == bv && col1 < bi))) { bv = d1; bi = col1; }
        #pragma unroll
        for (int off = 2; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            int   oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (t4 == 0) { s_wval[group][warp] = bv; s_widx[group][warp] = bi; }
    }
    if (M > 8) {
        float bv = (col0 < lim) ? d2 : -3.402823466e+38F;
        int   bi = (col0 < lim) ? col0 : 0;
        if (col1 < lim && (d3 > bv || (d3 == bv && col1 < bi))) { bv = d3; bi = col1; }
        #pragma unroll
        for (int off = 2; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            int   oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (t4 == 0) { s_wval[group + 8][warp] = bv; s_widx[group + 8][warp] = bi; }
    }
    __syncthreads();

    if (tid < 128) {
        const int r = tid >> 3;
        const int w = tid & 7;
        float bv = (r < M) ? s_wval[r][w] : -3.402823466e+38F;
        int   bi = (r < M) ? s_widx[r][w] : 0;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            int   oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (r < M && w == 0) {
            partials[(size_t)r * num_blocks + blockIdx.x] = Top1Pair{bv, vocab_offset + bi};
        }
    }
}

__global__ __launch_bounds__(256)
void top1_reduce_blocks_kernel(const Top1Pair* __restrict__ partials, int num_blocks,
                               Top1Pair* __restrict__ out, int M, int vocab_offset) {
    const int row = blockIdx.x;
    if (row >= M) return;
    const Top1Pair* p = partials + (size_t)row * num_blocks;
    float best = -3.402823466e+38F;
    int   besti = vocab_offset;
    for (int i = threadIdx.x; i < num_blocks; i += blockDim.x) {
        Top1Pair cur = p[i];
        if (cur.logit > best || (cur.logit == best && cur.token_id < besti)) {
            best = cur.logit;
            besti = cur.token_id;
        }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, best, o);
        int   oi = __shfl_xor_sync(0xffffffffu, besti, o);
        if (ov > best || (ov == best && oi < besti)) { best = ov; besti = oi; }
    }
    __shared__ float sv[8];
    __shared__ int   si[8];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) { sv[warp] = best; si[warp] = besti; }
    __syncthreads();
    if (warp == 0) {
        best  = (lane < 8) ? sv[lane] : -3.402823466e+38F;
        besti = (lane < 8) ? si[lane] : vocab_offset;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, best, o);
            int   oi = __shfl_xor_sync(0xffffffffu, besti, o);
            if (ov > best || (ov == best && oi < besti)) { best = ov; besti = oi; }
        }
        if (lane == 0) { out[row].logit = best; out[row].token_id = besti; }
    }
}

cudaError_t head_top1_bf16(const __nv_bfloat16* x, const __nv_bfloat16* head_bf16,
                           int head_rows, float* logits, Top1Pair* out,
                           int M, int vocab_offset, int valid, cudaStream_t s) {
    if (!out || !x || !head_bf16 || !logits || M <= 0 || head_rows <= 0)
        return cudaErrorInvalidValue;
    if (M <= 16 && (HIDDEN_DIM & 63) == 0) {
        const int blocks = (head_rows + 63) / 64;
        Top1Pair* partials = reinterpret_cast<Top1Pair*>(logits);
        bf16_head_mma_top1_kernel<<<blocks, 256, 0, s>>>(
            x, head_bf16, partials, M, head_rows, valid, HIDDEN_DIM, blocks, vocab_offset);
        top1_reduce_blocks_kernel<<<M, 256, 0, s>>>(
            partials, blocks, out, M, vocab_offset);
        return cudaGetLastError();
    }
    cudaError_t e = head_gemm_bf16_f32(x, head_bf16, head_rows, logits, M, s);
    if (e != cudaSuccess) return e;
    top1_kernel<<<M, 256, 0, s>>>(logits, head_rows, valid, out, M, vocab_offset);
    return cudaGetLastError();
}

#ifndef ALDRISE_BF16_HEAD_ONLY
struct LtKey {
    int N, K, M, ldB, ldC, out_dtype; uintptr_t sfa, sfb;
    bool operator<(const LtKey& o) const {
        return std::tie(N,K,M,ldB,ldC,out_dtype,sfa,sfb) <
               std::tie(o.N,o.K,o.M,o.ldB,o.ldC,o.out_dtype,o.sfa,o.sfb);
    }
};
struct LtEntry {
    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t ldA = nullptr, ldB = nullptr, ldC = nullptr;
    cublasLtMatmulHeuristicResult_t heur{}; bool valid = false;
};
struct WsState {
    cublasHandle_t cublas = nullptr; cublasLtHandle_t lt = nullptr;
    uint8_t *d_act_fp8 = nullptr, *d_act_scale = nullptr, *d_act_lt_scale = nullptr, *d_w_lt_scale = nullptr;
    float* d_f32_out = nullptr; void* lt_ws = nullptr;
    size_t lt_ws_bytes = 1ull << 20, act_fp8_bytes = 0, act_scale_bytes = 0, act_lt_bytes = 0;
    size_t w_lt_bytes = 0, f32_out_bytes = 0;
    int max_rows = 0, max_rows_pad = 0, max_k = 0, max_n = 0;
    std::map<LtKey, LtEntry> cache;
    void clear_cache() {
        for (auto& kv : cache) {
            LtEntry& e = kv.second;
            if (e.desc) cublasLtMatmulDescDestroy(e.desc);
            if (e.ldA) cublasLtMatrixLayoutDestroy(e.ldA);
            if (e.ldB) cublasLtMatrixLayoutDestroy(e.ldB);
            if (e.ldC) cublasLtMatrixLayoutDestroy(e.ldC);
        }
        cache.clear(); }
};
struct Fp8GemmWorkspace::Impl : WsState {};
static LtEntry* get_lt_entry(WsState* im, const LtKey& key, cudaError_t& err) {
    err = cudaSuccess;
    auto it = im->cache.find(key);
    if (it != im->cache.end() && it->second.valid) return &it->second;
    LtEntry e; int smode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    cudaDataType_t ct = key.out_dtype ? CUDA_R_16BF : CUDA_R_32F;
    const uint8_t *sfa = (const uint8_t*)key.sfa, *sfb = (const uint8_t*)key.sfb;
    bool ok = cublasLtMatmulDescCreate(&e.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS;
    if (ok) {
        ok &= cublasLtMatmulDescSetAttribute(e.desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)) == 0;
        ok &= cublasLtMatmulDescSetAttribute(e.desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)) == 0;
        ok &= cublasLtMatmulDescSetAttribute(e.desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &smode, sizeof(smode)) == 0;
        ok &= cublasLtMatmulDescSetAttribute(e.desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &smode, sizeof(smode)) == 0;
        ok &= cublasLtMatmulDescSetAttribute(e.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sfa, sizeof(sfa)) == 0;
        ok &= cublasLtMatmulDescSetAttribute(e.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sfb, sizeof(sfb)) == 0;
        ok &= cublasLtMatrixLayoutCreate(&e.ldA, CUDA_R_8F_E4M3, key.K, key.N, key.K) == 0;
        ok &= cublasLtMatrixLayoutCreate(&e.ldB, CUDA_R_8F_E4M3, key.K, key.M, key.ldB) == 0;
        ok &= cublasLtMatrixLayoutCreate(&e.ldC, ct, key.N, key.M, key.ldC) == 0;
    }
    if (ok) {
        cublasLtMatmulPreference_t pref; cublasLtMatmulPreferenceCreate(&pref);
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                             &im->lt_ws_bytes, sizeof(im->lt_ws_bytes));
        int ret = 0;
        cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(im->lt, e.desc, e.ldA, e.ldB, e.ldC, e.ldC,
                                                           pref, 1, &e.heur, &ret);
        cublasLtMatmulPreferenceDestroy(pref);
        ok = st == CUBLAS_STATUS_SUCCESS && ret > 0; e.valid = ok; }
    if (!ok) {
        if (e.desc) cublasLtMatmulDescDestroy(e.desc); if (e.ldA) cublasLtMatrixLayoutDestroy(e.ldA);
        if (e.ldB) cublasLtMatrixLayoutDestroy(e.ldB); if (e.ldC) cublasLtMatrixLayoutDestroy(e.ldC);
        err = cudaErrorUnknown; return nullptr; }
    return &im->cache.emplace(key, e).first->second; }
static cudaError_t run_lt(WsState* im, int N, int K, int M, int ldB, int ldC, int out_dtype,
        const uint8_t* A, const uint8_t* sfa, const uint8_t* B, const uint8_t* sfb,
        void* C, cudaStream_t s) {
    cudaError_t err;
    LtEntry* e = get_lt_entry(im, LtKey{N,K,M,ldB,ldC,out_dtype,(uintptr_t)sfa,(uintptr_t)sfb}, err);
    if (!e) return err;
    float alpha = 1.f, beta = 0.f;
    cublasStatus_t st = cublasLtMatmul(im->lt, e->desc, &alpha, A, e->ldA, B, e->ldB, &beta,
                                       C, e->ldC, C, e->ldC, &e->heur.algo, im->lt_ws,
                                       im->lt_ws_bytes, s);
    return st == CUBLAS_STATUS_SUCCESS ? cudaSuccess : cudaErrorUnknown;
}
Fp8GemmWorkspace::Fp8GemmWorkspace() : impl_(new Impl()) {}
Fp8GemmWorkspace::~Fp8GemmWorkspace() { shutdown(); delete impl_; }
size_t Fp8GemmWorkspace::lt_packed_scale_bytes(int rows, int cols) {
    int ng = (cols + 31) / 32;
    return (size_t)((rows + 127) / 128) * (size_t)((ng + 3) / 4) * 512;
}
cudaError_t Fp8GemmWorkspace::pack_weight_scales_for_lt(const uint8_t* raw, uint8_t* dst,
        int rows, int cols, cudaStream_t s) {
    if (!raw || !dst || rows <= 0 || cols <= 0) return cudaErrorInvalidValue;
    return launch_pack(raw, dst, rows, cols, 32, (cols + 31) / 32, 0, (rows + 31) / 32, s);
}
cudaError_t Fp8GemmWorkspace::init(int max_rows, int max_k, int max_n) {
    if (!impl_) return cudaErrorInvalidValue;
    shutdown(); Impl* im = impl_;
    im->max_rows = max_rows; im->max_rows_pad = (max_rows + 31) & ~31; im->max_k = max_k; im->max_n = max_n;
    if (cublasCreate(&im->cublas) != CUBLAS_STATUS_SUCCESS ||
        cublasLtCreate(&im->lt) != CUBLAS_STATUS_SUCCESS) { shutdown(); return cudaErrorUnknown; }
    auto alloc = [&](void** p, size_t bytes) {
        if (!bytes || cudaMalloc(p, bytes) == cudaSuccess) { bytes_ += bytes; return true; }
        return false; };
    im->act_fp8_bytes = (size_t)im->max_rows_pad * max_k;
    im->act_scale_bytes = (size_t)im->max_rows_pad * ((max_k + 31) / 32);
    im->act_lt_bytes = lt_packed_scale_bytes(im->max_rows_pad, max_k);
    im->w_lt_bytes = lt_packed_scale_bytes(std::max(max_n, 65536), std::max(max_k, 16384));
    im->f32_out_bytes = (size_t)im->max_rows_pad * max_n * sizeof(float);
    if (!alloc((void**)&im->lt_ws, im->lt_ws_bytes) || !alloc((void**)&im->d_act_fp8, im->act_fp8_bytes) ||
        !alloc((void**)&im->d_act_scale, im->act_scale_bytes) || !alloc((void**)&im->d_act_lt_scale, im->act_lt_bytes) ||
        !alloc((void**)&im->d_w_lt_scale, im->w_lt_bytes) || !alloc((void**)&im->d_f32_out, im->f32_out_bytes)) {
        shutdown(); return cudaErrorMemoryAllocation; }
    {
        float one = 1.0f, zero = 0.0f;
        cublasGemmEx(im->cublas, CUBLAS_OP_T, CUBLAS_OP_N, 16, 16, 32, &one,
                     im->d_act_fp8, CUDA_R_16BF, 32, im->d_act_fp8, CUDA_R_16BF, 32,
                     &zero, im->d_f32_out, CUDA_R_32F, 16, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        cudaDeviceSynchronize();
    }
    return cudaSuccess; }
void Fp8GemmWorkspace::shutdown() {
    if (!impl_) return; Impl* im = impl_;
    im->clear_cache();
    if (im->lt) { cublasLtDestroy(im->lt); im->lt = nullptr; }
    if (im->cublas) { cublasDestroy(im->cublas); im->cublas = nullptr; }
    auto fr = [](void** p) { if (*p) { cudaFree(*p); *p = nullptr; } };
    fr((void**)&im->lt_ws); fr((void**)&im->d_act_fp8); fr((void**)&im->d_act_scale);
    fr((void**)&im->d_act_lt_scale); fr((void**)&im->d_w_lt_scale); fr((void**)&im->d_f32_out);
    bytes_ = 0; }
cublasHandle_t Fp8GemmWorkspace::cublas() const { return impl_ ? impl_->cublas : nullptr; }
uint8_t* Fp8GemmWorkspace::act_fp8_buf() const { return impl_ ? impl_->d_act_fp8 : nullptr; }
uint8_t* Fp8GemmWorkspace::act_scale_buf() const { return impl_ ? impl_->d_act_scale : nullptr; }
static cudaError_t launch_quant(const __nv_bfloat16* x, uint8_t* xf, uint8_t* xs,
        int M, int K, cudaStream_t s) {
    if (!x || !xf || !xs || M <= 0 || K <= 0) return cudaErrorInvalidValue;
    long long total = (long long)M * ((K + 31) / 32);
    quantize_act_kernel<<<(int)((total + 7) / 8), 256, 0, s>>>(x, xf, xs, M, K);
    return cudaGetLastError(); }
cudaError_t Fp8GemmWorkspace::quantize_act(const __nv_bfloat16* x, uint8_t* xf, uint8_t* xs,
        int M, int K, cudaStream_t s) { return launch_quant(x, xf, xs, M, K, s); }
cudaError_t Fp8GemmWorkspace::quantize_inplace_fp8_grid(__nv_bfloat16* x, int M, int K, cudaStream_t s) {
    if (!x || M <= 0 || K <= 0) return cudaErrorInvalidValue;
    long long total = (long long)M * ((K + 31) / 32);
    quantize_inplace_kernel<<<(int)((total + 7) / 8), 256, 0, s>>>(x, M, K);
    return cudaGetLastError(); }
static int choose_split_k_48sm(int bn, int bm, int gz, int ng, int M, size_t stride, size_t cap_f32) {
    int base_blocks = bn * bm * gz;
    if (ng < 32 || base_blocks >= 384) return 1;
    int max_sk = ng < 16 ? ng : 16;
    int best_sk = 1, best_sk1 = 1, best_sk2 = 1;
    double best_cost = 1e30, best_cost1 = 1e30, best_cost2 = 1e30;
    for (int sk = 1; sk <= max_sk; ++sk) {
        if (ng % sk) continue;
        if ((size_t)sk * stride > cap_f32) continue;
        int blocks = base_blocks * sk;
        int waves = (blocks + 47) / 48;
        double cost = (double)waves * (double)(ng / sk) + 1.0 * (double)(sk - 1);
        if (blocks < 48) cost += 8.0;
        if (cost < best_cost) { best_cost = cost; best_sk = sk; }
        if (blocks >= 192 && cost < best_cost1) { best_cost1 = cost; best_sk1 = sk; }
        if (blocks >= 96 && cost < best_cost2) { best_cost2 = cost; best_sk2 = sk; }
    }
    if (best_cost1 < 1e29) return best_sk1;
    if (best_cost2 < 1e29) return best_sk2;
    return best_sk;
}
static cudaError_t gemm_prequant_impl(WsState* im, const uint8_t* x_fp8, const uint8_t* x_scale,
        const Fp8Block32Mat& w, void* y, int M, int out_dtype, cudaStream_t s,
        const DeviceStepState* skip_step = nullptr, int skip_max_sp = -1) {
    if (!im || !x_fp8 || !x_scale || !y || !w.weight || !w.scale || M <= 0 || w.rows <= 0 || w.cols <= 0)
        return cudaErrorInvalidValue;
    int K = w.cols, N = w.rows, ng = (K + 31) / 32;
    if (M > im->max_rows || K > im->max_k || (K & 31)) return cudaErrorInvalidValue;
    if (M <= 32) {
        int bn = (N + 63) / 64, bm = (M + 15) / 16;
        int sk = 1;
        size_t stride = (size_t)M * N;
        size_t cap_f32 = im->f32_out_bytes / sizeof(float);
        if (M <= 16) sk = choose_split_k_48sm(bn, bm, 1, ng, M, stride, cap_f32);
        dim3 g(bn, bm, sk);
        bool staged = ((size_t)N * K > (1ull << 20));
        if (sk > 1) {
            launch_fp8_mma<float>(g, x_fp8, K, x_scale, ng, 0, 0,
                w.weight, K, w.scale, ng, 0, 0, im->d_f32_out, N, 0, M, N, K, sk, stride, staged, s,
                skip_step, skip_max_sp);
            if (out_dtype == 0)
                reduce_splitk_kernel<float><<<(int)((stride + 255) / 256), 256, 0, s>>>(
                    im->d_f32_out, (float*)y, stride, sk, skip_step, skip_max_sp);
            else
                reduce_splitk_kernel<__nv_bfloat16><<<(int)((stride + 255) / 256), 256, 0, s>>>(
                    im->d_f32_out, (__nv_bfloat16*)y, stride, sk, skip_step, skip_max_sp);
            return cudaGetLastError();
        }
        if (out_dtype == 0)
            launch_fp8_mma<float>(g, x_fp8, K, x_scale, ng, 0, 0,
                w.weight, K, w.scale, ng, 0, 0, (float*)y, N, 0, M, N, K, 1, 0, staged, s,
                skip_step, skip_max_sp);
        else launch_fp8_mma<__nv_bfloat16>(g, x_fp8, K, x_scale, ng, 0, 0,
                w.weight, K, w.scale, ng, 0, 0, (__nv_bfloat16*)y, N, 0, M, N, K, 1, 0, staged, s,
                skip_step, skip_max_sp);
        return cudaGetLastError();
    }
    uint8_t* lt_fp8 = const_cast<uint8_t*>(x_fp8);
    uint8_t* lt_sc  = const_cast<uint8_t*>(x_scale);
    if (x_fp8 != im->d_act_fp8 || x_scale != im->d_act_scale) {
        cudaError_t ce = cudaMemcpyAsync(im->d_act_fp8, x_fp8, (size_t)M * K, cudaMemcpyDeviceToDevice, s);
        if (ce != cudaSuccess) return ce;
        ce = cudaMemcpyAsync(im->d_act_scale, x_scale, (size_t)M * ng, cudaMemcpyDeviceToDevice, s);
        if (ce != cudaSuccess) return ce;
        lt_fp8 = im->d_act_fp8;
        lt_sc  = im->d_act_scale;
    }
    int Mp = (M + 31) & ~31; bool fits = N <= im->max_n; int Mcols = fits ? Mp : M;
    if (fits && Mp > M) {
        cudaMemsetAsync(lt_fp8 + (size_t)M * K, 0, (size_t)(Mp - M) * K, s);
        cudaMemsetAsync(lt_sc + (size_t)M * ng, 127, (size_t)(Mp - M) * ng, s);
    }
    cudaError_t e = launch_pack(lt_sc, im->d_act_lt_scale, Mcols, K, 1, ng, 0, Mcols, s);
    if (e != cudaSuccess) return e;
    const uint8_t* wsc = w.lt_scale;
    if (!wsc) {
        if (Fp8GemmWorkspace::lt_packed_scale_bytes(N, K) > im->w_lt_bytes) return cudaErrorInvalidValue;
        e = Fp8GemmWorkspace::pack_weight_scales_for_lt(w.scale, im->d_w_lt_scale, N, K, s);
        if (e != cudaSuccess) return e; wsc = im->d_w_lt_scale; }
    if (!fits) return run_lt(im, N, K, Mcols, K, N, out_dtype, w.weight, wsc,
                             lt_fp8, im->d_act_lt_scale, y, s);
    // Fast direct output into `y` when M is 32-aligned (or caller buffer holds Mp <= max_rows_pad),
    // eliminating the d_f32_out DRAM bounce + f32_to_bf16_kernel / cudaMemcpyAsync!
    if (Mcols <= im->max_rows) {
        if (run_lt(im, N, K, Mcols, K, N, out_dtype, w.weight, wsc,
                   lt_fp8, im->d_act_lt_scale, y, s) == cudaSuccess) {
            return cudaSuccess;
        }
    }
    e = run_lt(im, N, K, Mcols, K, N, 0, w.weight, wsc,
               lt_fp8, im->d_act_lt_scale, im->d_f32_out, s);
    if (e != cudaSuccess) return e;
    if (out_dtype == 0)
        return cudaMemcpyAsync(y, im->d_f32_out, (size_t)M * N * sizeof(float), cudaMemcpyDeviceToDevice, s);
    size_t count = (size_t)M * N;
    f32_to_bf16_kernel<<<(int)((count + 255) / 256), 256, 0, s>>>(im->d_f32_out, (__nv_bfloat16*)y, count);
    return cudaGetLastError();
}
static cudaError_t gemm_common(WsState* im, const __nv_bfloat16* x, const Fp8Block32Mat& w,
        void* y, int M, int out_dtype, cudaStream_t s) {
    if (!im || !x || !y || !w.weight || !w.scale || M <= 0 || w.rows <= 0 || w.cols <= 0) return cudaErrorInvalidValue;
    int K = w.cols;
    if (M > im->max_rows || K > im->max_k || (K & 31)) return cudaErrorInvalidValue;
    cudaError_t e = launch_quant(x, im->d_act_fp8, im->d_act_scale, M, K, s);
    if (e != cudaSuccess) return e;
    return gemm_prequant_impl(im, im->d_act_fp8, im->d_act_scale, w, y, M, out_dtype, s);
}
cudaError_t Fp8GemmWorkspace::gemm_f32_out(const __nv_bfloat16* x, const Fp8Block32Mat& w,
        float* y, int M, cudaStream_t s) { return gemm_common(impl_, x, w, y, M, 0, s); }
cudaError_t Fp8GemmWorkspace::gemm_bf16_out(const __nv_bfloat16* x, const Fp8Block32Mat& w,
        __nv_bfloat16* y, int M, cudaStream_t s) { return gemm_common(impl_, x, w, y, M, 1, s); }
cudaError_t Fp8GemmWorkspace::gemm_f32_out_reuse(const Fp8Block32Mat& w,
        float* y, int M, cudaStream_t s) {
    return impl_ ? gemm_prequant_impl(impl_, impl_->d_act_fp8, impl_->d_act_scale, w, y, M, 0, s) : cudaErrorInvalidValue;
}
cudaError_t Fp8GemmWorkspace::gemm_bf16_out_reuse(const Fp8Block32Mat& w,
        __nv_bfloat16* y, int M, cudaStream_t s) {
    return impl_ ? gemm_prequant_impl(impl_, impl_->d_act_fp8, impl_->d_act_scale, w, y, M, 1, s) : cudaErrorInvalidValue;
}
cudaError_t Fp8GemmWorkspace::gemm_bf16_out_reuse_if_needed(const Fp8Block32Mat& w,
        __nv_bfloat16* y, int M, const DeviceStepState* skip_step, int skip_max_start_pos, cudaStream_t s) {
    return impl_ ? gemm_prequant_impl(impl_, impl_->d_act_fp8, impl_->d_act_scale, w, y, M, 1, s,
                                      skip_step, skip_max_start_pos)
                 : cudaErrorInvalidValue;
}
cudaError_t Fp8GemmWorkspace::gemm_prequant_f32_out(const uint8_t* x_fp8, const uint8_t* x_ue8m0,
        const Fp8Block32Mat& w, float* y, int M, cudaStream_t s) {
    return impl_ ? gemm_prequant_impl(impl_, x_fp8, x_ue8m0, w, y, M, 0, s) : cudaErrorInvalidValue;
}
cudaError_t Fp8GemmWorkspace::grouped_woa_bf16(const __nv_bfloat16* x, const Fp8Block32Mat& w,
        __nv_bfloat16* y, int M, int g_local, cudaStream_t s) {
    if (!impl_ || !x || !y || !w.weight || !w.scale || M <= 0 || g_local <= 0) return cudaErrorInvalidValue;
    WsState* im = impl_; int K = w.cols, Ktot = K * g_local;
    if (w.rows % g_local) return cudaErrorInvalidValue;
    int Ng = w.rows / g_local;
    if (M > im->max_rows || (K & 31) || Ktot > im->max_k || (Ng & 127)) return cudaErrorInvalidValue;
    cudaError_t e = launch_quant(x, im->d_act_fp8, im->d_act_scale, M, Ktot, s);
    if (e != cudaSuccess) return e;
    return grouped_woa_prequant_bf16(w, y, M, g_local, s);
}
cudaError_t Fp8GemmWorkspace::grouped_woa_prequant_bf16(const Fp8Block32Mat& w,
        __nv_bfloat16* y, int M, int g_local, cudaStream_t s) {
    if (!impl_ || !y || !w.weight || !w.scale || M <= 0 || g_local <= 0) return cudaErrorInvalidValue;
    WsState* im = impl_; int K = w.cols;
    if (w.rows % g_local) return cudaErrorInvalidValue;
    int Ng = w.rows / g_local, Ktot = K * g_local, ng = K / 32, ngt = Ktot / 32;
    if (M > im->max_rows || (K & 31) || Ktot > im->max_k || (Ng & 127)) return cudaErrorInvalidValue;
    cudaError_t e = cudaSuccess;
    if (M <= 64) {
        int bn = (Ng + 63) / 64, bm = (M + 15) / 16;
        int sk = 1;
        size_t stride = (size_t)M * Ng * g_local;
        size_t cap_f32 = im->f32_out_bytes / sizeof(float);
        if (M <= 16) sk = choose_split_k_48sm(bn, bm, g_local, ng, M, stride, cap_f32);
        dim3 g(bn, bm, g_local * sk);
        bool staged = ((size_t)w.rows * K > (1ull << 20));
        if (sk > 1) {
            launch_fp8_mma<float>(g, im->d_act_fp8, Ktot, im->d_act_scale, ngt, ng, K,
                w.weight, K, w.scale, ng, (Ng / 32) * ng, Ng * K,
                im->d_f32_out, Ng * g_local, Ng, M, Ng, K, sk, stride, staged, s);
            reduce_splitk_kernel<__nv_bfloat16><<<(int)((stride + 255) / 256), 256, 0, s>>>(
                im->d_f32_out, y, stride, sk);
            return cudaGetLastError();
        }
        launch_fp8_mma<__nv_bfloat16>(g, im->d_act_fp8, Ktot, im->d_act_scale, ngt, ng, K,
            w.weight, K, w.scale, ng, (Ng / 32) * ng, Ng * K,
            y, Ng * g_local, Ng, M, Ng, K, 1, 0, staged, s);
        return cudaGetLastError();
    }
    int Mp = (M + 31) & ~31, totalN = Ng * g_local;
    if (totalN > im->max_n) return cudaErrorInvalidValue;
    if (Mp > M) {
        cudaMemsetAsync(im->d_act_fp8 + (size_t)M * Ktot, 0, (size_t)(Mp - M) * Ktot, s);
        cudaMemsetAsync(im->d_act_scale + (size_t)M * ngt, 127, (size_t)(Mp - M) * ngt, s);
    }
    const uint8_t* wlt = w.lt_scale;
    if (!wlt) {
        if (lt_packed_scale_bytes(w.rows, K) > im->w_lt_bytes) return cudaErrorInvalidValue;
        e = pack_weight_scales_for_lt(w.scale, im->d_w_lt_scale, w.rows, K, s);
        if (e != cudaSuccess) return e; wlt = im->d_w_lt_scale; }
    int nk4w = (ng + 3) / 4;
    bool direct_bf16 = (Mp <= im->max_rows);
    for (int g = 0; g < g_local; ++g) {
        e = launch_pack(im->d_act_scale, im->d_act_lt_scale, Mp, K, 1, ngt, g * ng, Mp, s);
        if (e != cudaSuccess) return e;
        size_t wsoff = (size_t)(g * Ng / 128) * nk4w * 512;
        if (direct_bf16 && g == 0) {
            if (run_lt(im, Ng, K, Mp, Ktot, totalN, 1, w.weight, wlt,
                       im->d_act_fp8, im->d_act_lt_scale, y, s) == cudaSuccess) {
                continue;
            }
            direct_bf16 = false;
        }
        if (direct_bf16) {
            e = run_lt(im, Ng, K, Mp, Ktot, totalN, 1, w.weight + (size_t)g * Ng * K, wlt + wsoff,
                       im->d_act_fp8 + (size_t)g * K, im->d_act_lt_scale,
                       y + (size_t)g * Ng, s);
        } else {
            e = run_lt(im, Ng, K, Mp, Ktot, totalN, 0, w.weight + (size_t)g * Ng * K, wlt + wsoff,
                       im->d_act_fp8 + (size_t)g * K, im->d_act_lt_scale,
                       im->d_f32_out + (size_t)g * Ng, s);
        }
        if (e != cudaSuccess) return e;
    }
    if (direct_bf16) return cudaGetLastError();
    size_t count = (size_t)M * totalN;
    f32_to_bf16_kernel<<<(int)((count + 255) / 256), 256, 0, s>>>(im->d_f32_out, y, count);
    return cudaGetLastError(); }
cudaError_t Fp8GemmWorkspace::head_top1(const __nv_bfloat16* x, const Fp8Block32Mat& head,
        float* logits, Top1Pair* out, int M, int vocab_offset, int valid, cudaStream_t s) {
    if (!out || M <= 0) return cudaErrorInvalidValue;
    cudaError_t e = gemm_f32_out(x, head, logits, M, s);
    if (e != cudaSuccess) return e;
    top1_kernel<<<M, 256, 0, s>>>(logits, head.rows, valid, out, M, vocab_offset);
    return cudaGetLastError(); }
#endif // ALDRISE_BF16_HEAD_ONLY
} // namespace aldrise_dsv41
