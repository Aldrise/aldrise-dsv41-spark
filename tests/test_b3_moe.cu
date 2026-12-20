#include "dsv41_aldrise.cuh"

#include <cuda_fp8.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#include <algorithm>

namespace aldrise_dsv41 {

namespace {

__constant__ float c_e2m1_lut[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

__device__ __forceinline__ float ref_e4m3_to_f32(uint8_t b) {
    __half_raw hr = __nv_cvt_fp8_to_halfraw(b, __NV_E4M3);
    return __half2float(__half(hr));
}

__device__ __forceinline__ uint8_t ref_f32_to_e4m3(float x) {
    return static_cast<uint8_t>(__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3));
}

__device__ __forceinline__ uint8_t ref_quant_scale(float amax) {
    amax = fmaxf(amax, 1e-4f);
    return float_to_ue8m0_ceil(amax, 1.0f / 448.0f);
}

__device__ __forceinline__ uint32_t hash32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

__global__ void quant_act_ref_kernel(
    const __nv_bfloat16* __restrict__ x,
    uint8_t* __restrict__ x_fp8,
    uint8_t* __restrict__ x_scale,
    int M, int K
) {
    int nb = K / 32;
    int total = M * nb;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g = blockIdx.x * (blockDim.x >> 5) + wid;
    if (g >= total) return;
    int row = g / nb;
    int blk = g - row * nb;
    int idx = row * K + blk * 32 + lane;
    float v = __bfloat162float(x[idx]);
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    uint8_t sc = ref_quant_scale(amax);
    float sf = ue8m0_to_float(sc);
    x_fp8[idx] = ref_f32_to_e4m3(v / sf);
    if (lane == 0) x_scale[row * nb + blk] = sc;
}

__global__ void naive_fp8_gemm_kernel(
    const uint8_t* __restrict__ A,
    const uint8_t* __restrict__ As,
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ Ws,
    float* __restrict__ C,
    int M, int N, int K
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * N) return;
    int m = idx / N;
    int n = idx - m * N;
    int kb_n = K / 32;
    const uint8_t* arow = A + (int64_t)m * K;
    const uint8_t* as = As + (int64_t)m * kb_n;
    const uint8_t* wrow = W + (int64_t)n * K;
    const uint8_t* ws = Ws + (int64_t)(n >> 5) * kb_n;
    float acc = 0.0f;
    for (int kb = 0; kb < kb_n; ++kb) {
        float sa = ue8m0_to_float(as[kb]);
        float sw = ue8m0_to_float(ws[kb]);
        float sum = 0.0f;
        int base = kb * 32;
        for (int j = 0; j < 32; ++j) {
            float av = ref_e4m3_to_f32(arow[base + j]);
            float wv = ref_e4m3_to_f32(wrow[base + j]);
            sum += av * wv;
        }
        acc += sum * sa * sw;
    }
    C[idx] = acc;
}

__global__ void ref_gate_up_kernel(
    const uint8_t* __restrict__ x_fp8,
    const uint8_t* __restrict__ x_scale,
    const int32_t* __restrict__ topk_idx,
    const uint8_t* __restrict__ w1w,
    const uint8_t* __restrict__ w1s,
    const uint8_t* __restrict__ w3w,
    const uint8_t* __restrict__ w3s,
    float* __restrict__ gate_out,
    float* __restrict__ up_out,
    int Ktopk
) {
    int p = blockIdx.x;
    int m = p / Ktopk;
    int e = topk_idx[p];
    __shared__ uint8_t s_A[5120];
    __shared__ uint8_t s_As[160];
    int tid = threadIdx.x;
    for (int idx = tid; idx < 5120 / 16; idx += 128) {
        uint4 v = *reinterpret_cast<const uint4*>(x_fp8 + (int64_t)m * 5120 + idx * 16);
        *reinterpret_cast<uint4*>(s_A + idx * 16) = v;
    }
    for (int idx = tid; idx < 160; idx += 128) {
        s_As[idx] = x_scale[(int64_t)m * 160 + idx];
    }
    __syncthreads();
    int n = blockIdx.y * 128 + tid;
    if (n >= 768) return;
    const uint8_t* wr1 = w1w + ((int64_t)e * 768 + n) * 2560;
    const uint8_t* ws1 = w1s + ((int64_t)e * 768 + n) * 160;
    const uint8_t* wr3 = w3w + ((int64_t)e * 768 + n) * 2560;
    const uint8_t* ws3 = w3s + ((int64_t)e * 768 + n) * 160;
    float ag = 0.0f;
    float au = 0.0f;
    for (int kb = 0; kb < 160; ++kb) {
        float sa = ue8m0_to_float(s_As[kb]);
        float sg_scale = ue8m0_to_float(ws1[kb]);
        float su_scale = ue8m0_to_float(ws3[kb]);
        float sg = 0.0f;
        float su = 0.0f;
        for (int j = 0; j < 16; ++j) {
            uint8_t b1 = wr1[kb * 16 + j];
            uint8_t b3 = wr3[kb * 16 + j];
            int k0 = kb * 32 + j * 2;
            float a0 = ref_e4m3_to_f32(s_A[k0]);
            float a1 = ref_e4m3_to_f32(s_A[k0 + 1]);
            float w10 = c_e2m1_lut[b1 & 15];
            float w11 = c_e2m1_lut[b1 >> 4];
            float w30 = c_e2m1_lut[b3 & 15];
            float w31 = c_e2m1_lut[b3 >> 4];
            sg += a0 * w10 + a1 * w11;
            su += a0 * w30 + a1 * w31;
        }
        ag += sg * sa * sg_scale;
        au += su * sa * su_scale;
    }
    gate_out[(int64_t)p * 768 + n] = ag;
    up_out[(int64_t)p * 768 + n] = au;
}

// Official Linear outputs are converted back to FP32 from BF16 before clipping.
__device__ float ref_linear_output(float value){
    return __bfloat162float(__float2bfloat16_rn(value));
}
__global__ void ref_swiglu_quant_kernel(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    const float* __restrict__ topk_w,
    uint8_t* __restrict__ inter_fp8,
    uint8_t* __restrict__ inter_scale,
    int pairs
) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int total = pairs * 24;
    int g = blockIdx.x * (blockDim.x >> 5) + wid;
    if (g >= total) return;
    int p = g / 24;
    int b = g - p * 24;
    int n = b * 32 + lane;
    float gg = fminf(ref_linear_output(gate[(int64_t)p * 768 + n]), SWIGLU_LIMIT);
    float uu = fminf(fmaxf(ref_linear_output(up[(int64_t)p * 768 + n]), -SWIGLU_LIMIT), SWIGLU_LIMIT);
    float y = (gg / (1.0f + expf(-gg))) * uu * topk_w[p];
    __nv_bfloat16 yb = __float2bfloat16_rn(y);
    float yv = __bfloat162float(yb);
    float amax = fabsf(yv);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    uint8_t sc = ref_quant_scale(amax);
    float sf = ue8m0_to_float(sc);
    inter_fp8[(int64_t)p * 768 + n] = ref_f32_to_e4m3(yv / sf);
    if (lane == 0) inter_scale[(int64_t)p * 24 + b] = sc;
}

__global__ void ref_stage2_kernel(
    const uint8_t* __restrict__ inter_fp8,
    const uint8_t* __restrict__ inter_scale,
    const int32_t* __restrict__ topk_idx,
    const uint8_t* __restrict__ w2w,
    const uint8_t* __restrict__ w2s,
    float* __restrict__ pair_out,
    int Ktopk
) {
    int p = blockIdx.x;
    int e = topk_idx[p];
    __shared__ uint8_t s_A[768];
    __shared__ uint8_t s_As[24];
    int tid = threadIdx.x;
    for (int idx = tid; idx < 768 / 16; idx += 128) {
        uint4 v = *reinterpret_cast<const uint4*>(inter_fp8 + (int64_t)p * 768 + idx * 16);
        *reinterpret_cast<uint4*>(s_A + idx * 16) = v;
    }
    if (tid < 24) s_As[tid] = inter_scale[(int64_t)p * 24 + tid];
    __syncthreads();
    int n = blockIdx.y * 128 + tid;
    if (n >= 5120) return;
    const uint8_t* wr = w2w + ((int64_t)e * 5120 + n) * 384;
    const uint8_t* ws = w2s + ((int64_t)e * 5120 + n) * 24;
    float acc = 0.0f;
    for (int kb = 0; kb < 24; ++kb) {
        float sa = ue8m0_to_float(s_As[kb]);
        float sw = ue8m0_to_float(ws[kb]);
        float sum = 0.0f;
        for (int j = 0; j < 16; ++j) {
            uint8_t b = wr[kb * 16 + j];
            int k0 = kb * 32 + j * 2;
            float a0 = ref_e4m3_to_f32(s_A[k0]);
            float a1 = ref_e4m3_to_f32(s_A[k0 + 1]);
            float w0 = c_e2m1_lut[b & 15];
            float w1 = c_e2m1_lut[b >> 4];
            sum += a0 * w0 + a1 * w1;
        }
        acc += sum * sa * sw;
    }
    pair_out[(int64_t)p * 5120 + n] = acc;
}

__global__ void ref_add_routed_kernel(
    const float* __restrict__ pair_out,
    float* __restrict__ out,
    int M, int Ktopk
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * 5120) return;
    int m = idx / 5120;
    int n = idx - m * 5120;
    float acc = 0.f;
    for (int k = 0; k < Ktopk; ++k) {
        acc = __fadd_rn(acc,pair_out[(int64_t)(m * Ktopk + k) * 5120 + n]);
    }
    out[idx] = __fadd_rn(acc,out[idx]);
}

__global__ void ref_shared_swiglu_kernel(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    __nv_bfloat16* __restrict__ out,
    int total
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    float g = fminf(ref_linear_output(gate[idx]), SWIGLU_LIMIT);
    float u = fminf(fmaxf(ref_linear_output(up[idx]), -SWIGLU_LIMIT), SWIGLU_LIMIT);
    float y = (g / (1.0f + expf(-g))) * u;
    out[idx] = __float2bfloat16_rn(y);
}

__global__ void fill_fp4_kernel(
    uint8_t* __restrict__ w,
    uint8_t* __restrict__ sc,
    size_t n_vec16,
    uint32_t seed
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_vec16) return;
    uint32_t h = hash32((uint32_t)idx * 2654435761u ^ seed);
    uint4 v;
    v.x = hash32(h ^ 0x1234567u);
    v.y = hash32(h ^ 0x89abcdefu);
    v.z = hash32(v.x ^ 0x55aa55aau);
    v.w = hash32(v.y ^ 0x0f0f0f0fu);
    reinterpret_cast<uint4*>(w)[idx] = v;
    uint32_t hs = hash32((uint32_t)idx * 0x9e3779b9u ^ (seed + 77u));
    sc[idx] = (uint8_t)(118u + (hs % 5u));
}

__global__ void fill_fp8_weight_kernel(
    uint8_t* __restrict__ w,
    size_t n_bytes,
    uint32_t seed
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_bytes) return;
    uint32_t h = hash32((uint32_t)idx ^ seed);
    uint32_t sign = (h >> 7) & 1u;
    uint32_t exp = 3u + ((h >> 4) & 3u);
    uint32_t mant = h & 7u;
    w[idx] = (uint8_t)((sign << 7) | (exp << 3) | mant);
}

__global__ void fill_fp8_scale_kernel(
    uint8_t* __restrict__ sc,
    size_t n_bytes,
    uint32_t seed
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_bytes) return;
    uint32_t h = hash32((uint32_t)idx * 0x85ebca6bu ^ seed);
    sc[idx] = (uint8_t)(121u + (h % 4u));
}

__global__ void make_corr_x_kernel(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int M, int K
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * K) return;
    int m = idx / K;
    int k = idx - m * K;
    float v = __bfloat162float(src[k]);
    float s = 1.0f - 0.002f * (float)m;
    dst[idx] = __float2bfloat16_rn(v * s);
}

__nv_bfloat16 host_f2bf(float f) {
    return __float2bfloat16_rn(f);
}

// Mix inline, two-bit and full-byte scale rows, including TP4's 18-scale W2.
__global__ void tp4_scales(uint8_t* scales, int len) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = i / len;
    const unsigned mask = row % 32 == 0 ? 7 : row % 5 == 0 ? 3 : 1;
    scales[i] = 116 + (hash32(i) & mask);
}

// Exercise the actual MTP dispatch, including its stock K=3 metadata, on
// both TP layouts. Force six common IDs for the per-row reference so the
// entire MoE output checks both the weights and the W2 gather width.
void check_mtp_routes(Mxfp4MoeWorkspace& ws, Fp8GemmWorkspace& fp8,
                      const LayerMoeWeights& target, const __nv_bfloat16* x) {
    auto check = [](cudaError_t e) {
        if (e!=cudaSuccess) { fprintf(stderr,"MTP MoE: %s\n",cudaGetErrorString(e)); std::exit(1); }
    };
    LayerMoeWeights mtp=target;
    mtp.num_experts=mtp.routed.num_experts=DSPARK_ROUTED_EXPERTS;
    mtp.topk=DSPARK_TOPK_EXPERTS;
    constexpr int M=DSPARK_BLOCK_SIZE, H=HIDDEN_DIM;
    float *scratch, *bias;
    check(cudaMalloc(&scratch,M*H*sizeof(float)));
    check(cudaMalloc(&bias,mtp.num_experts*sizeof(float)));
    if (ws.forward_mtp(x,target,fp8,scratch,M,nullptr,true)!=cudaErrorInvalidValue) std::exit(1);
    std::vector<float> forced(mtp.num_experts,-1e6f);
    std::fill_n(forced.begin(),TOPK_EXPERTS,0.f);
    check(cudaMemcpy(bias,forced.data(),forced.size()*sizeof(float),cudaMemcpyHostToDevice));
    mtp.gate_bias=bias;
    for (int rows : {1,2,M}) for (bool pool : {false,true}) {
        LayerMoeWeights ref=mtp;
        if (pool && rows>1) ref.topk=TOPK_EXPERTS;
        std::vector<float> expected(rows*H), actual(rows*H);
        const size_t bytes=rows*H*sizeof(float);
        check(ws.forward_tp3(x,ref,fp8,scratch,rows,nullptr));
        check(cudaMemcpy(expected.data(),scratch,bytes,cudaMemcpyDeviceToHost));
        check(cudaMemset(scratch,0xff,bytes));
        check(ws.forward_mtp(x,mtp,fp8,scratch,rows,nullptr,pool));
        check(cudaMemcpy(actual.data(),scratch,bytes,cudaMemcpyDeviceToHost));
        if (std::memcmp(expected.data(),actual.data(),bytes)) {
            fprintf(stderr,"MTP MoE mismatch rows=%d pool=%d\n",rows,pool);
            std::exit(1);
        }
    }
    check(cudaFree(bias));
    check(cudaFree(scratch));
    printf("PASS MTP I=%d stock and shared routing M=1,2,%d, 0-diff, target guard\n",
           mtp.routed.inter_dim,M);
}

void check_tp4_sp(const LayerMoeWeights& source, const __nv_bfloat16* x, bool smoke) {
    constexpr int H = HIDDEN_DIM, I = tp_moe_inter(4), E = NUM_ROUTED_EXPERTS, M = 16384;
    static_assert(I == 576 && E == 384);
    auto check = [](cudaError_t status) {
        if (status != cudaSuccess) {
            fprintf(stderr, "TP4 MoE error: %s\n", cudaGetErrorString(status));
            std::exit(1);
        }
    };
    setenv("DSV41_EP", "0", 1);
    setenv("DSV41_SP4", "1", 1);
    setenv("DSV41_SCALE3", "1", 1);
    setenv("DSV41_W13_TP4", "1", 1);
    setenv("DSV41_INVARIANT_FP8", "1", 1);
    // The TP3 tests are finished. Reuse their larger random weight allocations.
    ResidentModelWeights model{};
    model.tp_size = 4;
    auto& m = model.layers[0].moe;
    m = source;
    m.routed.inter_dim = I;
    m.shared_w13.rows = 2 * I;
    m.shared_w1.rows = I;
    m.shared_w3 = {m.shared_w13.weight + I * H, m.shared_w13.scale + (I / 32) * (H / 32), nullptr, I, H};
    m.shared_w2.cols = I;
    for (auto* sc : {m.routed.w1_scale, m.routed.w3_scale, m.routed.w2_scale})
        tp4_scales<<<E * I * (H / 32) / 256, 256>>>(
            const_cast<uint8_t*>(sc), sc == m.routed.w2_scale ? I / 32 : H / 32);
    check(cudaGetLastError());
    Mxfp4MoeWorkspace moe;
    Fp8GemmWorkspace fp8;
    check(moe.init(M, 4));
    check(fp8.init(M, H, H));
    if (!smoke) check(fp8.prewarm_tp4(nullptr));
    float* scratch;
    uint8_t *q, *scales, *routes;
    __nv_bfloat16* partial;
    check(cudaMalloc(&scratch, M * H * sizeof(float)));
    check(cudaMalloc(&q, M * H));
    check(cudaMalloc(&scales, M * (H / 32)));
    check(cudaMalloc(&routes, M * 48));
    check(cudaMalloc(&partial, M * H * sizeof(*partial)));

    auto release = [&] {
        check(cudaFree(partial));
        check(cudaFree(routes));
        check(cudaFree(scales));
        check(cudaFree(q));
        check(cudaFree(scratch));
    };
    if (smoke) {
        // Small production launch for compute-sanitizer. Check the wide
        // queue against the original 256-column queue on the same routes.
        constexpr int rows = 512;
        check(pack_tp3_routed(model, nullptr));
        check(fp8.quantize_act(x,q,scales,rows,H,nullptr));
        check(moe.route_sp(x,m,routes,rows,nullptr));
        std::vector<__nv_bfloat16> baseline(rows*H), result(rows*H);
        for (int band : {256,512,1024}) {
            check(moe.forward_tp3(nullptr,m,fp8,scratch,rows,nullptr,nullptr,partial,
                                  rows,0,q,scales,routes,nullptr,false,nullptr,nullptr,band));
            check(cudaMemcpy(result.data(),partial,rows*H*sizeof(*partial),cudaMemcpyDeviceToHost));
            if (band==256) baseline=result;
            else if (std::memcmp(baseline.data(),result.data(),rows*H*sizeof(*partial))) std::exit(1);
        }
        puts("PASS TP4 W13 and W2 256/512/1024 smoke, 0 differences");
        release();
        return;
    }

    // Unpacked, internally routed FP32 reference uses narrow per-pair W2
    // slots, independent of the packed prefill queue.
    for (int off = 0; off < M; off += MAX_VERIFY_ROWS) {
        const int n = std::min(MAX_VERIFY_ROWS, M - off);
        wide_verify_dispatch = n > 16;
        check(moe.forward_tp3(x + off * H, m, fp8, scratch + off * H, n, nullptr));
    }
    wide_verify_dispatch = false;
    std::vector<float> ref(M * H);
    check(cudaMemcpy(ref.data(), scratch, M * H * sizeof(float), cudaMemcpyDeviceToHost));
    auto compare_float = [&](int n, const char* layout) {
        check(moe.forward_tp3(x, m, fp8, scratch, n, nullptr));
        std::vector<float> f(n*H);
        check(cudaMemcpy(f.data(),scratch,n*H*sizeof(float),cudaMemcpyDeviceToHost));
        if (std::memcmp(f.data(),ref.data(),n*H*sizeof(float))) {
            fprintf(stderr,"TP4 %s FP32 mismatch M=%d\n",layout,n);
            std::exit(1);
        }
        printf("PASS TP4 %s FP32 M=%d vs raw slots\n",layout,n);
    };
    compare_float(769,"raw");
    check(pack_tp3_routed(model, nullptr));
    if (!m.routed.k_major || !m.routed.scale3) {
        fprintf(stderr, "TP4 three-mode packing failed\n");
        std::exit(1);
    }
    check_mtp_routes(moe,fp8,m,x);
    compare_float(769,"k_major+scale3");
    compare_float(16384,"k_major+scale3");
    check(fp8.quantize_act(x, q, scales, M, H, nullptr));
    check(moe.route_sp(x, m, routes, M, nullptr));
    std::vector<__nv_bfloat16> result(M * H), repeat(M * H);
    auto compare = [&](int rows) {
        check(cudaMemcpy(result.data(), partial, rows * H * sizeof(*partial), cudaMemcpyDeviceToHost));
        double xy=0,xx=0,yy=0;
        for (int i = 0; i < rows * H; ++i) {
            const double a = float(result[i]), b = ref[i];
            xy+=a*b; xx+=a*a; yy+=b*b;
            const auto expected = host_f2bf(ref[i]);
            if (!std::isfinite(ref[i]) || std::memcmp(&result[i], &expected, sizeof(expected))) {
                fprintf(stderr, "TP4 M=%d i=%d got=%g ref=%g\n", rows, i, float(result[i]), ref[i]);
                std::exit(1);
            }
        }
        return xy / std::sqrt(xx*yy);
    };
    for (int n = 1; n <= MAX_VERIFY_ROWS; ++n) {
        wide_verify_dispatch = n > 16;
        if (n >= 4) check(cudaMemset(partial, 0xff, n * H * sizeof(*partial)));
        check(moe.forward_tp3(x, m, fp8, scratch, n, nullptr, nullptr, n >= 4 ? partial : nullptr));
        if (n >= 4) compare(n);
        else {
            std::vector<float> small(n * H);
            check(cudaMemcpy(small.data(), scratch, n * H * sizeof(float), cudaMemcpyDeviceToHost));
            if (std::memcmp(small.data(), ref.data(), n * H * sizeof(float))) {
                fprintf(stderr, "TP4 M=%d packed FP32 mismatch\n", n);
                std::exit(1);
            }
        }
    }
    wide_verify_dispatch = false;
    // With SP inputs the router weights and original BF16 rows are unused.
    m.gate_weight = nullptr;
    m.gate_bias = nullptr;
    printf("PASS TP4 E=%d I=%d SCALE3 decode/verify 1..64\n", E, I);
    // Use the same high-priority nonblocking stream as prefill_sp.
    cudaStream_t compute;
    int least, greatest;
    check(cudaDeviceGetStreamPriorityRange(&least,&greatest));
    check(cudaStreamCreateWithPriority(&compute,cudaStreamNonBlocking,greatest));
    cudaEvent_t begin, routed, w2, end;
    check(cudaEventCreate(&begin));
    check(cudaEventCreate(&routed));
    check(cudaEventCreate(&w2));
    check(cudaEventCreate(&end));
    for (int n : {512,769,4096,8192,8193,16384}) {
        auto forward = [&](cudaEvent_t start, cudaStream_t stream = nullptr, int band = 0) {
            check(moe.forward_tp3(nullptr,m,fp8,scratch,n,stream,nullptr,partial,
                                  n,0,q,scales,routes,nullptr,false,start,start ? w2 : nullptr,band));
        };
        check(cudaMemset(partial,0xff,n*H*sizeof(*partial)));
        forward(nullptr);
        double cosine = compare(n);
        check(cudaMemset(partial,0xa5,n*H*sizeof(*partial)));
        forward(nullptr);
        check(cudaMemcpy(repeat.data(),partial,n*H*sizeof(*partial),cudaMemcpyDeviceToHost));
        if (!(cosine >= 0.99999) || std::memcmp(result.data(),repeat.data(),n*H*sizeof(*partial))) {
            fprintf(stderr,"TP4 SP M=%d repeat or cosine failure (%.10f)\n",n,cosine);
            std::exit(1);
        }
        printf("PASS TP4 k_major+scale3 SP M=%d 0-ULP repeat, BF16 exact, cosine=%.10f vs FP32 slots\n",
               n,cosine);
        if (n != 8192 && n != 16384) continue;
        // Consume each completed quarter on a separate stream. Poison
        // the input first so that an early event cannot pass by reuse.
        cudaEvent_t ready[4];
        for (auto& ev:ready) check(cudaEventCreateWithFlags(&ev,cudaEventDisableTiming));
        cudaStream_t wire;
        check(cudaStreamCreateWithFlags(&wire,cudaStreamNonBlocking));
        __nv_bfloat16* snapshot;
        check(cudaMalloc(&snapshot,n*H*sizeof(*partial)));
        check(cudaMemsetAsync(partial,0xff,n*H*sizeof(*partial),compute));
        check(moe.forward_tp3(nullptr,m,fp8,scratch,n,compute,nullptr,partial,
                              n,0,q,scales,routes,nullptr,false,nullptr,nullptr,0,ready));
        for (int j=0; j<4; ++j) {
            check(cudaStreamWaitEvent(wire,ready[j],0));
            check(cudaMemcpy2DAsync(snapshot+j*H/4,H*2,partial+j*H/4,H*2,H/2,n,
                                    cudaMemcpyDeviceToDevice,wire));
        }
        check(cudaStreamSynchronize(wire));
        check(cudaMemcpy(repeat.data(),snapshot,n*H*sizeof(*partial),cudaMemcpyDeviceToHost));
        if (std::memcmp(result.data(),repeat.data(),n*H*sizeof(*partial))) std::exit(1);
        printf("PASS W2 quarter events M=%d vs full W2, 0-diff\n",n);
        check(cudaFree(snapshot));
        check(cudaStreamDestroy(wire));
        for (auto ev:ready) check(cudaEventDestroy(ev));
        // Measure the actual A+B schedule with offsets into each gathered
        // plane, including the W2 output. Alternate order on every run.
        std::vector<float> panel_ms[2];
        for (int i=-2;i<25;++i) {
            for (int j=0;j<2;++j) {
                const int parts=1+(i+j+2)%2, rows=n/parts;
                check(cudaEventRecord(begin,compute));
                for (int off=0;off<n;off+=rows)
                    check(moe.forward_tp3(nullptr,m,fp8,scratch+off*H,rows,compute,nullptr,partial+off*H,
                                          rows,0,q+off*H,scales+off*(H/32),routes+off*48));
                check(cudaEventRecord(end,compute));
                check(cudaEventSynchronize(end));
                if (i==-2 || i==24) {
                    check(cudaMemcpy(repeat.data(),partial,n*H*sizeof(*partial),cudaMemcpyDeviceToHost));
                    if (std::memcmp(result.data(),repeat.data(),n*H*sizeof(*partial))) {
                        fprintf(stderr,"TP4 split mismatch M=%d parts=%d\n",n,parts);
                        std::exit(1);
                    }
                }
                float ms;
                check(cudaEventElapsedTime(&ms,begin,end));
                if (i>=0) panel_ms[parts-1].push_back(ms);
            }
        }
        for (auto& v:panel_ms) std::sort(v.begin(),v.end());
        printf("BENCH TP4 M=%d full SP forward 25-run median 1x%d=%.3f ms 2x%d=%.3f ms 0-diff\n",
               n,n,panel_ms[0][12],n/2,panel_ms[1][12]);
        // Rotate bands on every sample to distribute clock and display
        // effects. The reference above checks every BF16 output element.
        constexpr int runs=75, bands[]={256,512,1024};
        struct Times { std::vector<float> core, total, down; } times[3];
        for (int i=-2; i<runs; ++i) {
            for (int j=0; j<3; ++j) {
                int ix=(i+3+j)%3;
                check(cudaEventRecord(begin,compute));
                forward(routed,compute,bands[ix]);
                check(cudaEventRecord(end,compute));
                check(cudaEventSynchronize(end));
                if (i==-2 || i==runs-1) {
                    check(cudaMemcpy(repeat.data(),partial,n*H*sizeof(*partial),cudaMemcpyDeviceToHost));
                    if (std::memcmp(result.data(),repeat.data(),n*H*sizeof(*partial))) {
                        fprintf(stderr,"TP4 band mismatch M=%d band=%d\n",n,bands[ix]);
                        std::exit(1);
                    }
                }
                if (i<0) continue;
                float a,b,c;
                check(cudaEventElapsedTime(&a,routed,end));
                check(cudaEventElapsedTime(&b,begin,end));
                check(cudaEventElapsedTime(&c,w2,end));
                times[ix].core.push_back(a);
                times[ix].total.push_back(b);
                times[ix].down.push_back(c);
            }
        }
        for (int j=0; j<3; ++j) {
            auto& t=times[j];
            for (auto* v : {&t.core,&t.total,&t.down}) std::sort(v->begin(),v->end());
            printf("BENCH TP4 k_major+scale3 M=%d N_BAND=%d 0-diff %d runs median W13+W2=%.3f ms "
                   "(p10 %.3f p90 %.3f) W2=%.3f ms full_SP_forward=%.3f ms\n",
                   n,bands[j],runs,t.core[runs/2],t.core[runs/10],t.core[runs*9/10],
                   t.down[runs/2],t.total[runs/2]);
        }
    }
    check(cudaEventDestroy(w2));
    check(cudaEventDestroy(begin));
    check(cudaEventDestroy(routed));
    check(cudaEventDestroy(end));
    check(cudaStreamDestroy(compute));
    // Recreate the original bytes in place to exercise the second packed layout.
    m.gate_weight=source.gate_weight;
    m.gate_bias=source.gate_bias;
    m.routed.k_major=m.routed.scale3=false;
    const int vectors = E*I*(H/32);
    auto restore = [&](const uint8_t* w, const uint8_t* z, unsigned seed, int len) {
        fill_fp4_kernel<<<vectors/256,256>>>(const_cast<uint8_t*>(w),const_cast<uint8_t*>(z),vectors,seed);
        tp4_scales<<<vectors/256,256>>>(const_cast<uint8_t*>(z),len);
    };
    restore(m.routed.w1_weight,m.routed.w1_scale,0x11111111u,H/32);
    restore(m.routed.w3_weight,m.routed.w3_scale,0x22222222u,H/32);
    restore(m.routed.w2_weight,m.routed.w2_scale,0x33333333u,I/32);
    setenv("DSV41_SCALE3","0",1);
    check(pack_tp3_routed(model,nullptr));
    if (!m.routed.k_major || m.routed.scale3) std::exit(1);
    compare_float(769,"k_major");
    release();
}

} // namespace

static double cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0;
    double na = 0.0;
    double nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += (double)a[i] * (double)b[i];
        na += (double)a[i] * (double)a[i];
        nb += (double)b[i] * (double)b[i];
    }
    if (na <= 0.0 || nb <= 0.0) return 0.0;
    return dot / std::sqrt(na * nb);
}

} // namespace aldrise_dsv41

using namespace aldrise_dsv41;

int main(int argc, char** argv) {
    bool bench_only = (argc > 1 && std::strcmp(argv[1], "bench") == 0);
    cudaSetDevice(0);
    int sms = 0;
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
    printf("GB10 SMs: %d\n", sms);

    const int E = 384;
    const int Ktopk = 6;
    const int H = 5120;
    const int I = MOE_INTER_TP;
    const int MAX_M = 1024;

    size_t w1_bytes = (size_t)E * I * (H / 2);
    size_t w1_sc = (size_t)E * I * (H / 32);
    size_t w2_bytes = (size_t)E * H * (I / 2);
    size_t w2_sc = (size_t)E * H * (I / 32);

    uint8_t *d_w1, *d_w1s, *d_w3, *d_w3s, *d_w2, *d_w2s;
    cudaMalloc(&d_w1, w1_bytes);
    cudaMalloc(&d_w1s, w1_sc);
    cudaMalloc(&d_w3, w1_bytes);
    cudaMalloc(&d_w3s, w1_sc);
    cudaMalloc(&d_w2, w2_bytes);
    cudaMalloc(&d_w2s, w2_sc);

    {
        size_t nv = w1_bytes / 16;
        int blocks = (int)((nv + 255) / 256);
        fill_fp4_kernel<<<blocks, 256>>>(d_w1, d_w1s, nv, 0x11111111u);
        fill_fp4_kernel<<<blocks, 256>>>(d_w3, d_w3s, nv, 0x22222222u);
        size_t nv2 = w2_bytes / 16;
        int blocks2 = (int)((nv2 + 255) / 256);
        fill_fp4_kernel<<<blocks2, 256>>>(d_w2, d_w2s, nv2, 0x33333333u);
    }

    auto make_fp8_mat = [&](int rows, int cols, uint32_t seed) {
        uint8_t* w = nullptr;
        uint8_t* sc = nullptr;
        size_t wb = (size_t)rows * cols;
        size_t sb = (size_t)((rows + 31) / 32) * ((cols + 31) / 32);
        cudaMalloc(&w, wb);
        cudaMalloc(&sc, sb);
        int bw = (int)((wb + 255) / 256);
        int bs = (int)((sb + 255) / 256);
        fill_fp8_weight_kernel<<<bw, 256>>>(w, wb, seed);
        fill_fp8_scale_kernel<<<bs, 256>>>(sc, sb, seed + 99u);
        Fp8Block32Mat m;
        m.weight = w;
        m.scale = sc;
        m.rows = rows;
        m.cols = cols;
        return m;
    };
    // Keep the same fused allocation and subviews as the checkpoint loader.
    auto sh_w13 = make_fp8_mat(2 * I, H, 0x44440001u);
    Fp8Block32Mat sh_w1{sh_w13.weight, sh_w13.scale, nullptr, I, H};
    Fp8Block32Mat sh_w3{sh_w13.weight + size_t(I) * H,
                        sh_w13.scale + size_t(I / 32) * (H / 32), nullptr, I, H};
    Fp8Block32Mat sh_w2 = make_fp8_mat(H, I, 0x44440003u);

    std::mt19937 rng(1234567u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::normal_distribution<float> gd(0.0f, 0.04f);
    std::vector<__nv_bfloat16> h_gate_w((size_t)E * H);
    std::vector<float> h_bias(E);
    for (auto& v : h_gate_w) v = host_f2bf(gd(rng) * 1.25f);
    for (auto& v : h_bias) v = gd(rng) * 0.5f;
    __nv_bfloat16* d_gate_w = nullptr;
    float* d_bias = nullptr;
    cudaMalloc(&d_gate_w, (size_t)E * H * sizeof(__nv_bfloat16));
    cudaMalloc(&d_bias, (size_t)E * sizeof(float));
    cudaMemcpy(d_gate_w, h_gate_w.data(), (size_t)E * H * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);
    cudaMemcpy(d_bias, h_bias.data(), (size_t)E * sizeof(float), cudaMemcpyHostToDevice);

    const int input_rows = bench_only ? MAX_M : 16384;
    std::vector<__nv_bfloat16> h_x((size_t)input_rows * H);
    for (auto& v : h_x) v = host_f2bf(nd(rng));
    __nv_bfloat16* d_x = nullptr;
    cudaMalloc(&d_x, (size_t)input_rows * H * sizeof(__nv_bfloat16));
    cudaMemcpy(d_x, h_x.data(), (size_t)input_rows * H * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);

    LayerMoeWeights moe;
    moe.gate_weight = d_gate_w;
    moe.gate_bias = d_bias;
    moe.gate_bias_vl = nullptr;
    moe.num_experts = E;
    moe.topk = Ktopk;
    moe.shared_w13 = sh_w13;
    moe.shared_w1 = sh_w1;
    moe.shared_w3 = sh_w3;
    moe.shared_w2 = sh_w2;
    moe.routed.w1_weight = d_w1;
    moe.routed.w1_scale = d_w1s;
    moe.routed.w3_weight = d_w3;
    moe.routed.w3_scale = d_w3s;
    moe.routed.w2_weight = d_w2;
    moe.routed.w2_scale = d_w2s;
    moe.routed.num_experts = E;
    moe.routed.inter_dim = I;
    moe.routed.hidden_dim = H;

    auto cleanup = [&] {
        cudaFree(d_w1); cudaFree(d_w1s);
        cudaFree(d_w3); cudaFree(d_w3s);
        cudaFree(d_w2); cudaFree(d_w2s);
        cudaFree((void*)sh_w13.weight); cudaFree((void*)sh_w13.scale);
        cudaFree((void*)sh_w2.weight); cudaFree((void*)sh_w2.scale);
        cudaFree(d_gate_w); cudaFree(d_bias); cudaFree(d_x);
    };
    if (argc > 1 && !std::strcmp(argv[1],"--tp4-smoke")) {
        check_tp4_sp(moe,d_x,true);
        cleanup();
        return 0;
    }
    Mxfp4MoeWorkspace moe_ws;
    Fp8GemmWorkspace fp8_ws;
    if (moe_ws.init(MAX_M) != cudaSuccess) { printf("moe init fail\n"); return 1; }
    if (fp8_ws.init(MAX_M, 15360, 32768) != cudaSuccess) { printf("fp8 init fail\n"); return 1; }

    cublasHandle_t ref_cublas = nullptr;
    cublasCreate(&ref_cublas);

    constexpr int widths[] = {1, 6, 16, 17, 32, 33, 64, 767, 768, 1024};
    for (int M : widths) {
        if (bench_only) break;
        int pairs = M * Ktopk;
        float* d_out_mod = nullptr;
        cudaMalloc(&d_out_mod, (size_t)M * H * sizeof(float));
        cudaMemset(d_out_mod, 0, (size_t)M * H * sizeof(float));

        cudaError_t err = moe_ws.forward_tp3(d_x, moe, fp8_ws, d_out_mod, M, 0);
        cudaError_t sync = cudaDeviceSynchronize();
        if (err != cudaSuccess || sync != cudaSuccess) {
            printf("M=%d forward error %s / %s\n", M, cudaGetErrorString(err), cudaGetErrorString(sync));
            return 1;
        }

        float* d_logits = nullptr;
        cudaMalloc(&d_logits, (size_t)M * E * sizeof(float));
        float alpha = 1.0f, beta = 0.0f;
        cublasSetStream(ref_cublas, 0);
        cublasStatus_t cst = cublasGemmEx(
            ref_cublas, CUBLAS_OP_T, CUBLAS_OP_N, E, M, H, &alpha,
            d_gate_w, CUDA_R_16BF, H, d_x, CUDA_R_16BF, H,
            &beta, d_logits, CUDA_R_32F, E,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        if (cst != CUBLAS_STATUS_SUCCESS) { printf("ref cublas fail\n"); return 1; }
        cudaDeviceSynchronize();
        std::vector<float> h_logits((size_t)M * E);
        cudaMemcpy(h_logits.data(), d_logits, (size_t)M * E * sizeof(float), cudaMemcpyDeviceToHost);
        cudaFree(d_logits);

        std::vector<int32_t> h_idx(pairs);
        std::vector<float> h_w(pairs);
        for (int m = 0; m < M; ++m) {
            std::vector<float> score(E);
            std::vector<float> key(E);
            for (int e = 0; e < E; ++e) {
                float z = h_logits[(size_t)m * E + e];
                float sp = (z > 20.0f) ? z : std::log1p(std::exp(z));
                score[e] = std::sqrt(sp);
                key[e] = score[e] + h_bias[e];
            }
            float chosen_s[6];
            int chosen_e[6];
            for (int k = 0; k < Ktopk; ++k) {
                float best = -INFINITY;
                int be = -1;
                for (int e = 0; e < E; ++e) {
                    if (key[e] > best || (key[e] == best && (be < 0 || e < be))) {
                        best = key[e];
                        be = e;
                    }
                }
                chosen_e[k] = be;
                chosen_s[k] = score[be];
                key[be] = -INFINITY;
            }
            float sum = 0.0f;
            for (int k = 0; k < Ktopk; ++k) sum += chosen_s[k];
            float inv = ROUTED_SCALE_FACTOR / (sum + 1e-20f);
            // Preserve the router's normalization, then combine by expert ID.
            for (int a = 0; a < Ktopk; a++) for(int b=a+1;b<Ktopk;b++) {
                if(chosen_e[a]>chosen_e[b]){
                    std::swap(chosen_e[a],chosen_e[b]);
                    std::swap(chosen_s[a],chosen_s[b]);
                }
            }
            for (int k = 0; k < Ktopk; ++k) {
                h_idx[m * Ktopk + k] = chosen_e[k];
                h_w[m * Ktopk + k] = chosen_s[k] * inv;
            }
        }
        int32_t* d_idx = nullptr;
        float* d_w = nullptr;
        cudaMalloc(&d_idx, (size_t)pairs * sizeof(int32_t));
        cudaMalloc(&d_w, (size_t)pairs * sizeof(float));
        cudaMemcpy(d_idx, h_idx.data(), (size_t)pairs * sizeof(int32_t), cudaMemcpyHostToDevice);
        cudaMemcpy(d_w, h_w.data(), (size_t)pairs * sizeof(float), cudaMemcpyHostToDevice);

        uint8_t* d_xfp8 = nullptr;
        uint8_t* d_xsc = nullptr;
        cudaMalloc(&d_xfp8, (size_t)M * H);
        cudaMalloc(&d_xsc, (size_t)M * (H / 32));
        quant_act_ref_kernel<<<(M * (H / 32) + 7) / 8, 256>>>(d_x, d_xfp8, d_xsc, M, H);

        float *d_gate = nullptr, *d_up = nullptr;
        cudaMalloc(&d_gate, (size_t)pairs * I * sizeof(float));
        cudaMalloc(&d_up, (size_t)pairs * I * sizeof(float));
        dim3 grid1(pairs, I / 128);
        ref_gate_up_kernel<<<grid1, 128>>>(
            d_xfp8, d_xsc, d_idx, d_w1, d_w1s, d_w3, d_w3s, d_gate, d_up, Ktopk);

        uint8_t* d_ifp8 = nullptr;
        uint8_t* d_isc = nullptr;
        cudaMalloc(&d_ifp8, (size_t)pairs * I);
        cudaMalloc(&d_isc, (size_t)pairs * (I / 32));
        int sw_blocks = (pairs * 24 + 7) / 8;
        ref_swiglu_quant_kernel<<<sw_blocks, 256>>>(
            d_gate, d_up, d_w, d_ifp8, d_isc, pairs);

        float* d_pair_out = nullptr;
        cudaMalloc(&d_pair_out, (size_t)pairs * H * sizeof(float));
        dim3 grid2(pairs, H / 128);
        ref_stage2_kernel<<<grid2, 128>>>(
            d_ifp8, d_isc, d_idx, d_w2, d_w2s, d_pair_out, Ktopk);

        float* d_ref = nullptr;
        cudaMalloc(&d_ref, (size_t)M * H * sizeof(float));
        cudaMemset(d_ref, 0, (size_t)M * H * sizeof(float));
        float* d_sh_gate = nullptr;
        float* d_sh_up = nullptr;
        __nv_bfloat16* d_sh_inter = nullptr;
        cudaMalloc(&d_sh_gate, (size_t)M * I * sizeof(float));
        cudaMalloc(&d_sh_up, (size_t)M * I * sizeof(float));
        cudaMalloc(&d_sh_inter, (size_t)M * I * sizeof(__nv_bfloat16));
        // Independent scalar GEMMs share the loader's raw FP8 and UE8M0 layout.
        auto ref_proj = [&](const Fp8Block32Mat& mat, float* out) {
            naive_fp8_gemm_kernel<<<(M * mat.rows + 255) / 256, 256>>>(
                d_xfp8, d_xsc, mat.weight, mat.scale, out, M, mat.rows, mat.cols);
        };
        ref_proj(moe.shared_w1, d_sh_gate);
        ref_proj(moe.shared_w3, d_sh_up);
        int shw_blocks = (M * I + 255) / 256;
        ref_shared_swiglu_kernel<<<shw_blocks, 256>>>(d_sh_gate, d_sh_up, d_sh_inter, M * I);
        quant_act_ref_kernel<<<(M * (I / 32) + 7) / 8, 256>>>(d_sh_inter, d_xfp8, d_xsc, M, I);
        ref_proj(moe.shared_w2, d_ref);
        int add_blocks = (M * H + 255) / 256;
        ref_add_routed_kernel<<<add_blocks, 256>>>(d_pair_out, d_ref, M, Ktopk);
        cudaError_t rerr = cudaDeviceSynchronize();
        if (rerr == cudaSuccess) rerr = cudaGetLastError();
        if (rerr != cudaSuccess) {
            printf("M=%d ref error %s\n", M, cudaGetErrorString(rerr));
            return 1;
        }

        std::vector<float> h_mod((size_t)M * H);
        std::vector<float> h_ref((size_t)M * H);
        cudaMemcpy(h_mod.data(), d_out_mod, (size_t)M * H * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_ref.data(), d_ref, (size_t)M * H * sizeof(float), cudaMemcpyDeviceToHost);
        double cos = cosine_sim(h_mod, h_ref);
        double max_abs = 0.0;
        for (size_t i = 0; i < h_mod.size(); ++i) {
            double d = std::fabs((double)h_mod[i] - (double)h_ref[i]);
            if (d > max_abs) max_abs = d;
        }
        printf("M=%4d cos_sim=%.8f max_abs_diff=%.6g\n", M, cos, max_abs);
        // The reference uses scalar accumulators with different reduction trees.
        if (!std::isfinite(cos) || cos < 0.9999) return 1;
        cudaFree(d_out_mod);
        cudaFree(d_idx);
        cudaFree(d_w);
        cudaFree(d_xfp8);
        cudaFree(d_xsc);
        cudaFree(d_gate);
        cudaFree(d_up);
        cudaFree(d_ifp8);
        cudaFree(d_isc);
        cudaFree(d_pair_out);
        cudaFree(d_ref);
        cudaFree(d_sh_gate);
        cudaFree(d_sh_up);
        cudaFree(d_sh_inter);
    }

    {
        for (int M : widths) {
            float* d_eager = nullptr;
            float* d_graph = nullptr;
            cudaMalloc(&d_eager, (size_t)M * H * sizeof(float));
            cudaMalloc(&d_graph, (size_t)M * H * sizeof(float));
            cudaMemset(d_eager, 0, (size_t)M * H * sizeof(float));
            cudaMemset(d_graph, 0, (size_t)M * H * sizeof(float));
            if (moe_ws.forward_tp3(d_x, moe, fp8_ws, d_eager, M, 0) != cudaSuccess) return 1;
            if (cudaDeviceSynchronize() != cudaSuccess) return 1;

            cudaStream_t cap_stream = nullptr;
            cudaStreamCreate(&cap_stream);
            if (moe_ws.forward_tp3(d_x, moe, fp8_ws, d_graph, M, cap_stream) != cudaSuccess) return 1;
            if (cudaStreamSynchronize(cap_stream) != cudaSuccess) return 1;
            cudaMemset(d_graph, 0, (size_t)M * H * sizeof(float));
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t graph_exec = nullptr;
            cudaError_t ce = cudaStreamBeginCapture(cap_stream, cudaStreamCaptureModeGlobal);
            if (ce != cudaSuccess) { printf("begin capture fail %s\n", cudaGetErrorString(ce)); return 1; }
            if (moe_ws.forward_tp3(d_x, moe, fp8_ws, d_graph, M, cap_stream) != cudaSuccess) return 1;
            ce = cudaStreamEndCapture(cap_stream, &graph);
            if (ce != cudaSuccess) { printf("end capture fail %s\n", cudaGetErrorString(ce)); return 1; }
            ce = cudaGraphInstantiate(&graph_exec, graph, 0);
            if (ce != cudaSuccess) { printf("instantiate fail %s\n", cudaGetErrorString(ce)); return 1; }
            ce = cudaGraphLaunch(graph_exec, cap_stream);
            if (ce != cudaSuccess) { printf("graph launch fail %s\n", cudaGetErrorString(ce)); return 1; }
            cudaError_t ge = cudaStreamSynchronize(cap_stream);
            if (ge == cudaSuccess) ge = cudaGetLastError();
            if (ge != cudaSuccess) { printf("graph replay error %s\n", cudaGetErrorString(ge)); return 1; }
            std::vector<float> he((size_t)M * H), hg((size_t)M * H);
            cudaMemcpy(he.data(), d_eager, (size_t)M * H * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(hg.data(), d_graph, (size_t)M * H * sizeof(float), cudaMemcpyDeviceToHost);
            double cos = cosine_sim(he, hg);
            printf("GRAPH M=%d replay cos_sim=%.8f\n", M, cos);
            if (!std::isfinite(cos) || cos < 0.9999 ||
                std::memcmp(he.data(), hg.data(), he.size() * sizeof(float))) {
                printf("graph parity fail\n");
                return 1;
            }
            cudaGraphExecDestroy(graph_exec);
            cudaGraphDestroy(graph);
            cudaStreamDestroy(cap_stream);
            cudaFree(d_eager);
            cudaFree(d_graph);
        }
    }

    if (bench_only) {
        std::vector<int32_t> uni_idx;
        for (int m = 0; m < 6; ++m) {
            std::vector<float> score(E), key(E);
            for (int e = 0; e < E; ++e) {
                double dot = 0.0;
                for (int k = 0; k < H; ++k) {
                    float xv = __bfloat162float(h_x[(size_t)m * H + k]);
                    float wv = __bfloat162float(h_gate_w[(size_t)e * H + k]);
                    dot += (double)xv * wv;
                }
                float z = (float)dot;
                float sp = (z > 20.0f) ? z : std::log1p(std::exp(z));
                score[e] = std::sqrt(sp);
                key[e] = score[e] + h_bias[e];
            }
            for (int kk = 0; kk < Ktopk; ++kk) {
                float best = -INFINITY; int be = -1;
                for (int e = 0; e < E; ++e) {
                    if (key[e] > best) { best = key[e]; be = e; }
                }
                key[be] = -INFINITY;
                uni_idx.push_back(be);
            }
        }
        std::sort(uni_idx.begin(), uni_idx.end());
        int uniq = (int)(std::unique(uni_idx.begin(), uni_idx.end()) - uni_idx.begin());
        printf("M=6 uniform-random routing: unique_experts=%d pairs=%d\n", uniq, 36);
    }

    {
        const int M = 6;
        float* d_bench = nullptr;
        cudaMalloc(&d_bench, (size_t)M * H * sizeof(float));
        for (int i = 0; i < 5; ++i) {
            moe_ws.forward_tp3(d_x, moe, fp8_ws, d_bench, M, 0);
        }
        cudaDeviceSynchronize();
        const int iters = 30;
        cudaEvent_t ev0, ev1;
        cudaEventCreate(&ev0);
        cudaEventCreate(&ev1);
        cudaEventRecord(ev0, 0);
        for (int i = 0; i < iters; ++i) {
            moe_ws.forward_tp3(d_x, moe, fp8_ws, d_bench, M, 0);
        }
        cudaEventRecord(ev1, 0);
        cudaEventSynchronize(ev1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev0, ev1);
        printf("BENCH M=6: %.2f us/layer (target < 650 us)\n", ms * 1000.0f / iters);
        cudaEventDestroy(ev0);
        cudaEventDestroy(ev1);
        cudaFree(d_bench);
    }

    {
        const int M = 6;
        __nv_bfloat16* d_x_corr = nullptr;
        cudaMalloc(&d_x_corr, (size_t)M * H * sizeof(__nv_bfloat16));
        int total = M * H;
        make_corr_x_kernel<<<(total + 255) / 256, 256>>>(d_x, d_x_corr, M, H);
        float* d_bench = nullptr;
        cudaMalloc(&d_bench, (size_t)M * H * sizeof(float));
        for (int i = 0; i < 5; ++i) {
            moe_ws.forward_tp3(d_x_corr, moe, fp8_ws, d_bench, M, 0);
        }
        cudaDeviceSynchronize();
        const int iters = 30;
        cudaEvent_t ev0, ev1;
        cudaEventCreate(&ev0);
        cudaEventCreate(&ev1);
        cudaEventRecord(ev0, 0);
        for (int i = 0; i < iters; ++i) {
            moe_ws.forward_tp3(d_x_corr, moe, fp8_ws, d_bench, M, 0);
        }
        cudaEventRecord(ev1, 0);
        cudaEventSynchronize(ev1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev0, ev1);
        printf("BENCH M=6 correlated-verify batch: %.2f us/layer\n", ms * 1000.0f / iters);
        cudaEventDestroy(ev0);
        cudaEventDestroy(ev1);
        cudaFree(d_bench);
        cudaFree(d_x_corr);
    }

    cublasDestroy(ref_cublas);
    if (!bench_only) check_mtp_routes(moe_ws,fp8_ws,moe,d_x);
    moe_ws.shutdown();
    fp8_ws.shutdown();
    if (!bench_only) check_tp4_sp(moe, d_x, false);
    cleanup();
    return 0;
}
