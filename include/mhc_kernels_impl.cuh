#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cublas_v2.h>
#include <cstdlib>

namespace aldrise_dsv41::mhc_detail {
constexpr int kMhc = 4, kDim = 5120, kStream = kMhc * kDim, kMix = (2 + kMhc) * kMhc;

// Block.hc_pre returns the residual dtype before RMSNorm. Keep both the
// norm numerator and its sum of squares on that same BF16 boundary.
__device__ __forceinline__ float collapsed_bf16(float v) {
    return __bfloat162float(__float2bfloat16_rn(v));
}

// model.py forms four FP32 products in a separate tensor, then sums dim=2.
// The following reduction is serial (four elements, strided channels). Avoid
// contracting an add into the previous multiply, even under --use_fast_math.
__device__ __forceinline__ float hc_sum4(float p0, float p1, float p2, float p3,
                                        float x0, float x1, float x2, float x3) {
    const float a = __fmul_rn(p0, x0), b = __fmul_rn(p1, x1);
    const float c = __fmul_rn(p2, x2), d = __fmul_rn(p3, x3);
    return __fadd_rn(__fadd_rn(__fadd_rn(a, b), c), d);
}

__device__ __forceinline__ float hc_post_value(float p, float x,
                                               float c0, float c1, float c2, float c3,
                                               float r0, float r1, float r2, float r3) {
    const float subtotal = hc_sum4(c0, c1, c2, c3, r0, r1, r2, r3);
    return __fadd_rn(__fmul_rn(p, x), subtotal);
}

// PyTorch MeanOps projects the local sum by multiplying by the FP32
// reciprocal. The added epsilon is a separate FP32 operation before rsqrt.
template<int D>
__device__ __forceinline__ float hc_inv_rms(float sq) {
    return rsqrtf(__fadd_rn(__fmul_rn(sq, 1.f / float(D)), 1e-20f));
}

// Bit-exact copies of dsv41_aldrise.cuh UE8M0 helpers for standalone inclusion.
__device__ __forceinline__ uint8_t mhc_ue8m0_ceil(float amax, float inv_max_val) {
    float s = fmaxf(amax, 1e-30f) * inv_max_val;
    uint32_t bits = __float_as_uint(s);
    int exp_u = int((bits >> 23) & 0xffu) + ((bits & 0x7fffffu) != 0u ? 1 : 0);
    if (exp_u < 0) exp_u = 0;
    if (exp_u > 254) exp_u = 254;
    return static_cast<uint8_t>(exp_u);
}
__device__ __forceinline__ float mhc_ue8m0_to_float(uint8_t e) {
    if (e == 255u) return __uint_as_float(0x7fc00000u);
    if (e == 0u) return __uint_as_float(0x00400000u);
    return __uint_as_float(uint32_t(e) << 23);
}
__device__ __forceinline__ uint32_t mhc_e2m1x2_u8(float lo, float hi) {
    uint32_t r;
    asm("{\n\t.reg .b8 t;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 t, %2, %1;\n\t"
        "cvt.u32.u8 %0, t;\n\t}"
        : "=r"(r) : "f"(lo), "f"(hi));
    return r;
}

__global__ void init_identity_pre_mix_kernel(float* pre_mix, int M) {
    int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m < M) { float* p = pre_mix + m * kMhc; p[0] = 1.f; p[1] = p[2] = p[3] = 0.f; }
}
inline void launch_init_identity_pre_mix(float* pre_mix, int M, cudaStream_t s) {
    if (M > 0) init_identity_pre_mix_kernel<<<(M + 255) / 256, 256, 0, s>>>(pre_mix, M);
}

// Split-K=4 tiled 64-row x 8-col shared-memory prefill mHC projection (384..768 CTAs saturating all 48 SMs,
// 4x fewer barriers, and fused row sum-of-squares eliminating mhc_rms_rows_kernel!).
__global__ __launch_bounds__(256)
void mhc_mixes_tiled64_split4_kernel(const __nv_bfloat16* __restrict__ h_stream,
                                     const float* __restrict__ hc_fn,
                                     float* __restrict__ d_rms_partial,
                                     float* __restrict__ d_mix_partial, int M) {
    constexpr int kSplitK = 4;
    constexpr int kChunk = kStream / kSplitK; // 5120
    const int j0 = blockIdx.x * 8;            // 0, 8, 16
    const int m0 = blockIdx.y * 64;
    const int sk = blockIdx.z;                // 0..3
    const int k_begin = sk * kChunk;
    const int k_end = k_begin + kChunk;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;                // 0..7 -> output col j = j0 + warp
    const int lane = tid & 31;                // 0..31 -> rows m0 + lane and m0 + lane + 32

    __shared__ float s_h[64][65];
    __shared__ float s_fn[8][65];

    float acc0 = 0.f;
    float acc1 = 0.f;
    float sq_r0 = 0.f;
    float sq_r1 = 0.f;

    for (int k0 = k_begin; k0 < k_end; k0 += 64) {
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int idx = u * 256 + tid;
            const int r = idx >> 3;
            const int c8 = (idx & 7) << 3;
            const int gm = m0 + r;
            float4 hv = make_float4(0.f, 0.f, 0.f, 0.f);
            if (gm < M) {
                hv = __ldg(reinterpret_cast<const float4*>(
                    h_stream + (size_t)gm * kStream + k0 + c8));
            }
            const __nv_bfloat162* hh = reinterpret_cast<const __nv_bfloat162*>(&hv);
            float lsq = 0.f;
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                float2 hf = __bfloat1622float2(hh[q]);
                s_h[c8 + 2 * q + 0][r] = hf.x;
                s_h[c8 + 2 * q + 1][r] = hf.y;
                if (blockIdx.x == 0) lsq += hf.x * hf.x + hf.y * hf.y;
            }
            if (blockIdx.x == 0) {
                if (u == 0) sq_r0 += lsq;
                else        sq_r1 += lsq;
            }
        }
        if (tid < 128) {
            const int c = tid >> 4;
            const int k4 = (tid & 15) << 2;
            const int gj = j0 + c;
            float4 fv = (gj < kMix)
                ? __ldg(reinterpret_cast<const float4*>(hc_fn + (size_t)gj * kStream + k0 + k4))
                : make_float4(0.f, 0.f, 0.f, 0.f);
            s_fn[c][k4 + 0] = fv.x;
            s_fn[c][k4 + 1] = fv.y;
            s_fn[c][k4 + 2] = fv.z;
            s_fn[c][k4 + 3] = fv.w;
        }
        __syncthreads();

        #pragma unroll 16
        for (int k = 0; k < 64; ++k) {
            const float fv = s_fn[warp][k];
            acc0 = fmaf(s_h[k][lane],      fv, acc0);
            acc1 = fmaf(s_h[k][lane + 32], fv, acc1);
        }
        __syncthreads();
    }

    if (blockIdx.x == 0 && d_rms_partial) {
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            sq_r0 += __shfl_xor_sync(0xffffffffu, sq_r0, off);
            sq_r1 += __shfl_xor_sync(0xffffffffu, sq_r1, off);
        }
        if ((tid & 7) == 0) {
            const int r0 = tid >> 3;
            const int r1 = r0 + 32;
            if (m0 + r0 < M) d_rms_partial[(size_t)sk * M + (m0 + r0)] = sq_r0;
            if (m0 + r1 < M) d_rms_partial[(size_t)sk * M + (m0 + r1)] = sq_r1;
        }
    }

    const int gj = j0 + warp;
    if (gj < kMix && d_mix_partial) {
        if (m0 + lane < M) {
            d_mix_partial[((size_t)sk * M + (m0 + lane)) * kMix + gj] = acc0;
        }
        if (m0 + lane + 32 < M) {
            d_mix_partial[((size_t)sk * M + (m0 + lane + 32)) * kMix + gj] = acc1;
        }
    }
}

template<int RT, int CT, int KT=256, int NT=128>
__global__ void mhc_mixes_tile4_kernel(
        const __nv_bfloat16* __restrict__ h, const float* __restrict__ fn,
        float* __restrict__ rms, float* __restrict__ mixes, int M) {
    static_assert(RT*CT <= NT && kMix%CT==0 && kDim%KT==0);
    const int tile=blockIdx.x, tid=threadIdx.x, sk=blockIdx.z, s0=sk*kDim;
    const int rmtiles=(M+3)/4;
    if(tile<rmtiles) {
        if(tid>=32)return;
        const int row=4*tile + (tid>>3);
        float sq=0.f;
        if(row<M) {
            const auto *x=reinterpret_cast<const float4*>(h+size_t(row)*kStream+s0);
            #pragma unroll 4
            for(int k=0;k<kDim/8;k+=8) {
                float4 hv=__ldg(x+k+(tid&7));
                const auto *q=reinterpret_cast<const __nv_bfloat162*>(&hv);
                float l=0.f;
                #pragma unroll
                for(int u=0;u<4;u++) {
                    float2 v=__bfloat1622float2(q[u]);
                    l+=v.x*v.x + v.y*v.y;
                }
                sq+=l;
            }
        }
        #pragma unroll
        for(int o=4;o;o>>=1) sq+=__shfl_xor_sync(~0u,sq,o);
        if(row<M && !(tid&7)) rms[sk*M+row]=sq;
        return;
    }
    constexpr int Pitch=KT+8, chunks=kDim/KT;
    __shared__ __align__(16) __nv_bfloat16 stageX[2][RT*Pitch];
    __shared__ __align__(16) float stageW[2][CT*(KT+4)];
    const int t=tile-rmtiles;
    const int r0=t/(kMix/CT)*RT, j0=t%(kMix/CT)*CT;
    const int r=r0+tid%RT,j=j0+tid/RT;
    auto prefetch=[&](int b){
        #pragma unroll
        for (int i=tid;i<RT*(KT/8);i+=NT){
            int ir=i/(KT/8), c=(i%(KT/8))*8;
            auto *src=h+size_t(min(r0+ir,M-1))*kStream+s0+b*KT+c;
            unsigned dst=__cvta_generic_to_shared(stageX[b&1]+ir*Pitch+c);
            asm volatile("cp.async.ca.shared.global [%0], [%1],16,%2;"::"r"(dst),"l"(src),"r"(r0+ir<M?16:0):"memory");
        }
        #pragma unroll
        for(int i=tid;i<CT*(KT/4);i+=NT){
            int ic=i/(KT/4), c=(i%(KT/4))*4;
            auto *src=fn+size_t(j0+ic)*kStream+s0+b*KT+c;
            unsigned dst=__cvta_generic_to_shared(stageW[b&1]+ic*(KT+4)+c);
            asm volatile("cp.async.ca.shared.global [%0], [%1],16;"::"r"(dst),"l"(src):"memory");
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    float v=0.f;
    prefetch(0);
    #pragma unroll 1
    for(int b=0;b<chunks;++b) {
        if(b+1<chunks) {
            prefetch(b+1);
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (tid<RT*CT && r<M){
            auto *x=stageX[b&1]+tid%RT*Pitch;
            auto *w=stageW[b&1]+tid/RT*(KT+4);
            #pragma unroll 8
            for(int k=0;k<KT/8;k++) {
                float4 hv=reinterpret_cast<const float4*>(x)[k];
                float4 fw0=reinterpret_cast<const float4*>(w)[2*k];
                float4 fw1=reinterpret_cast<const float4*>(w)[2*k+1];
                const auto* xx=reinterpret_cast<const __nv_bfloat162*>(&hv);
                float a[8]={fw0.x,fw0.y,fw0.z,fw0.w,fw1.x,fw1.y,fw1.z,fw1.w};
                #pragma unroll
                for(int u=0;u<4;u++){
                    float2 hf=__bfloat1622float2(xx[u]);
                    v=fmaf(hf.x,a[2*u],v); v=fmaf(hf.y,a[2*u+1],v);
                }
            }
        }
        __syncthreads();
    }
    if(tid<RT*CT && r<M) mixes[(sk*M+r)*kMix+j]=v;
}
template<int RT,int CT,int KT=256,int NT=128>
inline void launch_tile4(const __nv_bfloat16* h,const float* fn,float* rms,float* mixes,int M,cudaStream_t s) {
    int blocks=(M+3)/4 + ((M+RT-1)/RT)*(kMix/CT);
    mhc_mixes_tile4_kernel<RT,CT,KT,NT><<<dim3(blocks,1,4),NT,0,s>>>(h,fn,rms,mixes,M);
}

// W9-A decode mHC projection (M <= 8): one CTA per (mix column, K-split),
// all 128 threads stream coalesced cp.async tiles into shared memory, and
// the exact 4-split K=5120 sequential FMA chain is preserved per output.
// The RMS partial CTAs reuse the original 8-lane ordered arithmetic.
template<int MAXM, int KT, int NBUF, int NT=128>
__global__ __launch_bounds__(NT)
void mhc_mixes_decode_kernel(const __nv_bfloat16* __restrict__ h,
                             const float* __restrict__ fn,
                             float* __restrict__ rms,
                             float* __restrict__ mixes, int M) {
    static_assert(kDim % KT == 0 && (KT % 8) == 0 && (NBUF == 1 || NBUF == 2));
    constexpr int PitchX = KT + 8, chunks = kDim / KT;
    const int bx = blockIdx.x, tid = threadIdx.x, sk = blockIdx.z, s0 = sk * kDim;
    if (bx >= kMix) {
        const int tile = bx - kMix;
        if (tid >= 32) return;
        const int row = 4 * tile + (tid >> 3);
        float sq = 0.f;
        if (row < M) {
            const auto* x = reinterpret_cast<const float4*>(h + size_t(row) * kStream + s0);
            #pragma unroll 4
            for (int k = 0; k < kDim / 8; k += 8) {
                float4 hv = __ldg(x + k + (tid & 7));
                const auto* q = reinterpret_cast<const __nv_bfloat162*>(&hv);
                float l = 0.f;
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    float2 v = __bfloat1622float2(q[u]);
                    l += v.x * v.x + v.y * v.y;
                }
                sq += l;
            }
        }
        #pragma unroll
        for (int o = 4; o; o >>= 1) sq += __shfl_xor_sync(~0u, sq, o);
        if (row < M && !(tid & 7)) rms[sk * M + row] = sq;
        return;
    }
    const int j = bx;
    __shared__ __align__(16) __nv_bfloat16 stageX[NBUF][MAXM * PitchX];
    __shared__ __align__(16) float stageW[NBUF][KT];
    uint64_t wpol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(wpol));
    auto prefetch = [&](int b) {
        const int bank = (NBUF == 1) ? 0 : (b & 1);
        #pragma unroll
        for (int i = tid; i < KT / 4; i += NT) {
            const float* src = fn + (size_t)j * kStream + s0 + b * KT + i * 4;
            unsigned dst = __cvta_generic_to_shared(stageW[bank] + i * 4);
            asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;"
                         ::"r"(dst), "l"(src), "l"(wpol) : "memory");
        }
        #pragma unroll
        for (int i = tid; i < M * (KT / 8); i += NT) {
            const int ir = i / (KT / 8), c = (i % (KT / 8)) * 8;
            const auto* src = h + (size_t)ir * kStream + s0 + b * KT + c;
            unsigned dst = __cvta_generic_to_shared(stageX[bank] + ir * PitchX + c);
            asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src) : "memory");
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    auto accumulate = [&](int bank) {
        if (tid >= M) return;
        const __nv_bfloat16* x = stageX[bank] + tid * PitchX;
        const float* w = stageW[bank];
        float& v = mixes[(size_t)(sk * M + tid) * kMix + j]; // placeholder unused
        (void)v;
    };
    (void)accumulate;
    float v = 0.f;
    if constexpr (NBUF == 1) {
        prefetch(0);
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (tid < M) {
            const __nv_bfloat16* x = stageX[0] + tid * PitchX;
            const float* w = stageW[0];
            #pragma unroll 8
            for (int k = 0; k < KT / 8; ++k) {
                float4 hv = reinterpret_cast<const float4*>(x)[k];
                float4 fw0 = reinterpret_cast<const float4*>(w)[2 * k];
                float4 fw1 = reinterpret_cast<const float4*>(w)[2 * k + 1];
                const auto* xx = reinterpret_cast<const __nv_bfloat162*>(&hv);
                float a[8] = {fw0.x, fw0.y, fw0.z, fw0.w, fw1.x, fw1.y, fw1.z, fw1.w};
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    float2 hf = __bfloat1622float2(xx[u]);
                    v = fmaf(hf.x, a[2 * u], v);
                    v = fmaf(hf.y, a[2 * u + 1], v);
                }
            }
        }
        if (tid < M) mixes[(size_t)(sk * M + tid) * kMix + j] = v;
        return;
    }
    prefetch(0);
    #pragma unroll 1
    for (int b = 0; b < chunks; ++b) {
        if (b + 1 < chunks) {
            prefetch(b + 1);
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        const int bank = b & 1;
        if (tid < M) {
            const __nv_bfloat16* x = stageX[bank] + tid * PitchX;
            const float* w = stageW[bank];
            #pragma unroll 8
            for (int k = 0; k < KT / 8; ++k) {
                float4 hv = reinterpret_cast<const float4*>(x)[k];
                float4 fw0 = reinterpret_cast<const float4*>(w)[2 * k];
                float4 fw1 = reinterpret_cast<const float4*>(w)[2 * k + 1];
                const auto* xx = reinterpret_cast<const __nv_bfloat162*>(&hv);
                float a[8] = {fw0.x, fw0.y, fw0.z, fw0.w, fw1.x, fw1.y, fw1.z, fw1.w};
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    float2 hf = __bfloat1622float2(xx[u]);
                    v = fmaf(hf.x, a[2 * u], v);
                    v = fmaf(hf.y, a[2 * u + 1], v);
                }
            }
        }
        __syncthreads();
    }
    if (tid < M) mixes[(size_t)(sk * M + tid) * kMix + j] = v;
}

inline void launch_mhc_decode_splits(const __nv_bfloat16* h, const float* fn,
                                     float* rms, float* mixes, int M, cudaStream_t s) {
    const int rmtiles = (M + 3) / 4;
    // Wave 22-B: keep shared footprint <= 25 KiB so all kMix*4 + rmtiles*4
    // CTAs fit one 48-SM GB10 wave (old M<=2 and M>2 41 KiB = 2 blocks/SM
    // -> 96 resident for 100 blocks -> two chained 5120-FMA phases). The
    // 5120-element sequential FMA chain per output is unchanged.
    if (M <= 2) {
        mhc_mixes_decode_kernel<2, 1280, 2, 128><<<dim3(kMix + rmtiles, 1, 4), 128, 0, s>>>(
            h, fn, rms, mixes, M);
    } else if (M <= 4) {
        mhc_mixes_decode_kernel<4, 1024, 2, 128><<<dim3(kMix + rmtiles, 1, 4), 128, 0, s>>>(
            h, fn, rms, mixes, M);
    } else {
        mhc_mixes_decode_kernel<8, 512, 2, 128><<<dim3(kMix + rmtiles, 1, 4), 128, 0, s>>>(
            h, fn, rms, mixes, M);
    }
}

// D2 prefill: single-pass RMS + all 24 mixes per 5120-wide split.
// Reads the BF16 hidden stream once (RMS + projection fused) instead of
// once for RMS and three times for the three CT=8 mix tiles.
// Arithmetic order per output is bit-identical to mhc_mixes_tile4_kernel:
// four K-splits, one 5120-element sequential FMA chain each, and the same
// 8-lane RMS partial + XOR reduction order.
static inline bool w73_mhc_ef_on() {
    static const bool on = [] {
        const char* v = std::getenv("DSV41_W73_MHC_EF");
        return v && *v && std::atoi(v) != 0;
    }();
    return on;
}

template<int RT, bool EvictH = false>
__global__ __launch_bounds__(RT*32)
void mhc_mixes_fused_kernel(const __nv_bfloat16* __restrict__ h, const float* __restrict__ fn,
                            float* __restrict__ rms, float* __restrict__ mixes, int M) {
    constexpr int CT = kMix, KT = 128, Pitch = KT + 8, WPitch = KT + 4;
    constexpr int NC = RT * CT, NT = RT * 32, chunks = kDim / KT;
    const int tile = blockIdx.x, sk = blockIdx.z, s0 = sk * kDim;
    const int r0 = tile * RT;
    const int tid = threadIdx.x;
    __shared__ __align__(16) __nv_bfloat16 stageX[2][RT * Pitch];
    __shared__ __align__(16) float stageW[2][CT * WPitch];
    unsigned long long ef_pol = 0ull;
    if constexpr (EvictH) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(ef_pol));
#endif
    }
    auto prefetch = [&](int b) {
        #pragma unroll
        for (int i = tid; i < RT * (KT / 8); i += NT) {
            int ir = i / (KT / 8), c = (i % (KT / 8)) * 8;
            auto* src = h + size_t(min(r0 + ir, M - 1)) * kStream + s0 + b * KT + c;
            unsigned dst = __cvta_generic_to_shared(stageX[b & 1] + ir * Pitch + c);
            if constexpr (EvictH) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;"
                             :: "r"(dst), "l"(src), "r"(r0 + ir < M ? 16 : 0), "l"(ef_pol) : "memory");
#else
                asm volatile("cp.async.ca.shared.global [%0], [%1],16,%2;" ::"r"(dst), "l"(src),
                             "r"(r0 + ir < M ? 16 : 0) : "memory");
#endif
            } else {
                asm volatile("cp.async.ca.shared.global [%0], [%1],16,%2;" ::"r"(dst), "l"(src),
                             "r"(r0 + ir < M ? 16 : 0) : "memory");
            }
        }
        #pragma unroll
        for (int i = tid; i < CT * (KT / 4); i += NT) {
            int ic = i / (KT / 4), c = (i % (KT / 4)) * 4;
            auto* src = fn + size_t(ic) * kStream + s0 + b * KT + c;
            unsigned dst = __cvta_generic_to_shared(stageW[b & 1] + ic * WPitch + c);
            asm volatile("cp.async.ca.shared.global [%0], [%1],16;" ::"r"(dst), "l"(src) : "memory");
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    const int rl = tid % RT;
    const int j = tid / RT;             // 0..23 for compute threads
    const int rid = tid - NC;           // RMS threads: RT*8 of them
    const int rl_rms = rid / 8, lane8 = rid % 8;
    const int row_rms = r0 + rl_rms;
    float v = 0.f, sq = 0.f;
    prefetch(0);
    #pragma unroll 1
    for (int b = 0; b < chunks; ++b) {
        if (b + 1 < chunks) {
            prefetch(b + 1);
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (tid < NC) {
            if (r0 + rl < M) {
                auto* x = stageX[b & 1] + rl * Pitch;
                auto* w = stageW[b & 1] + j * WPitch;
                #pragma unroll 8
                for (int k = 0; k < KT / 8; ++k) {
                    float4 hv = reinterpret_cast<const float4*>(x)[k];
                    float4 fw0 = reinterpret_cast<const float4*>(w)[2 * k];
                    float4 fw1 = reinterpret_cast<const float4*>(w)[2 * k + 1];
                    const auto* xx = reinterpret_cast<const __nv_bfloat162*>(&hv);
                    float a[8] = {fw0.x, fw0.y, fw0.z, fw0.w, fw1.x, fw1.y, fw1.z, fw1.w};
                    #pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        float2 hf = __bfloat1622float2(xx[u]);
                        v = fmaf(hf.x, a[2 * u], v);
                        v = fmaf(hf.y, a[2 * u + 1], v);
                    }
                }
            }
        } else if (row_rms < M) {
            auto* sx = reinterpret_cast<const float4*>(stageX[b & 1] + rl_rms * Pitch);
            #pragma unroll
            for (int u = 0; u < 2; ++u) {
                const float4 hv = sx[u * 8 + lane8];
                const auto* q = reinterpret_cast<const __nv_bfloat162*>(&hv);
                float l = 0.f;
                #pragma unroll
                for (int uu = 0; uu < 4; ++uu) {
                    float2 f = __bfloat1622float2(q[uu]);
                    l += f.x * f.x + f.y * f.y;
                }
                sq += l;
            }
        }
        __syncthreads();
    }
    if (tid < NC) {
        if (r0 + rl < M) mixes[(size_t)(sk * M + r0 + rl) * kMix + j] = v;
    } else if (row_rms < M) {
        #pragma unroll
        for (int o = 4; o; o >>= 1) sq += __shfl_xor_sync(~0u, sq, o);
        if (!lane8) rms[(size_t)sk * M + row_rms] = sq;
    }
}

inline void launch_mhc_ordered_splits_v2(const __nv_bfloat16* h, const float* fn,
                                         float* rms, float* mix, int M, cudaStream_t s, int rt = 16) {
    if (M <= 8) return launch_mhc_decode_splits(h, fn, rms, mix, M, s);
    if (M <= 48) return launch_tile4<16,2,256,128>(h, fn, rms, mix, M, s);
    if (M <= 96) return launch_tile4<16,4,256,128>(h, fn, rms, mix, M, s);
    if (M <= 16384) {
        const bool ef = w73_mhc_ef_on();
        if (rt == 32) {
            int blocks = (M + 31) / 32;
            if (ef) mhc_mixes_fused_kernel<32, true><<<dim3(blocks, 1, 4), 32 * 32, 0, s>>>(h, fn, rms, mix, M);
            else    mhc_mixes_fused_kernel<32, false><<<dim3(blocks, 1, 4), 32 * 32, 0, s>>>(h, fn, rms, mix, M);
        } else {
            int blocks = (M + 15) / 16;
            if (ef) mhc_mixes_fused_kernel<16, true><<<dim3(blocks, 1, 4), 16 * 32, 0, s>>>(h, fn, rms, mix, M);
            else    mhc_mixes_fused_kernel<16, false><<<dim3(blocks, 1, 4), 16 * 32, 0, s>>>(h, fn, rms, mix, M);
        }
        return;
    }
    mhc_mixes_tiled64_split4_kernel<<<dim3(3, (M + 63) / 64, 4), 256, 0, s>>>(h, fn, rms, mix, M);
}

// All logical and physical row counts share four K slices and the
// same order of 5120 FMAs per slice, including sequence-parallel tails.
inline void launch_mhc_ordered_splits(const __nv_bfloat16* h, const float* fn,
                                      float* rms, float* mix, int M, cudaStream_t s) {
    // D2 prefill uses the single-pass fused projection for prefill rows.
    if (M > 96) return launch_mhc_ordered_splits_v2(h, fn, rms, mix, M, s, 16);
    if (M <= 8) return launch_mhc_decode_splits(h, fn, rms, mix, M, s);
    if (M <= 48) return launch_tile4<16,2,256,128>(h, fn, rms, mix, M, s);
    return launch_tile4<16,4,256,128>(h, fn, rms, mix, M, s);
}

// ---------------------------------------------------------------------------
// Wave 51-A: High-bandwidth streaming mHC projection for M=1..32 (GB10 sm_121a).
// Fixes the 81.5 GB/s cliff in mhc_mixes_decode_kernel (1 active thread out of
// 128 at M=1 doing a 5120-long serial FMA chain through SMEM) and mhc_mixes_tile4
// (reads hc_fn 2x at M=24, 32/128 active threads).
//
// Design:
//   - Grid: (24, 1, 4) = 96 CTAs = EXACTLY 2.0 CTAs/SM on GB10's 48 SMs (0 tail!).
//   - Block: 320 threads (10 warps), __launch_bounds__(320, 2) -> all 96 CTAs
//     resident simultaneously (20 warps/SM, 640 threads/SM, <= 102 regs/thread).
//   - kChunk = 5120 floats = 640 x 8-float vectors -> EXACTLY 2 v8.u32 streaming
//     loads per thread (zero tail, zero SMEM staging, zero __syncthreads() in loop).
//   - hc_fn (1.966 MB/call, 157 MB/step) uses ld.global.nc.L2::evict_first.v8.u32
//     so it is read EXACTLY 1.00x from DRAM and never evicts KV/activations from L2.
//   - h_stream (<= 1.25 MiB) uses plain __ldg (L1/L2 cached) and is fused for RMS
//     in blockIdx.x == 0's epilogue (0 extra CTAs, 0 extra registers in hot loop).
//   - Deterministic fixed-order warp butterfly + ascending warp-index reduction.
// ---------------------------------------------------------------------------
static inline bool w51_mhc_fast() {
    static const bool on = [] {
        const char* v = std::getenv("DSV41_W51_MHC_FAST");
        return v && v[0] == '1' && !v[1];
    }();
    return on;
}

static inline bool w55_mhc_b1() {
    static const bool on = [] {
        const char* v = std::getenv("DSV41_W55_MHC_B1");
        return v && v[0] == '1' && !v[1];
    }();
    return on;
}

__device__ __forceinline__ void mhc_ld_nc_256_ef_v8_f32(const float* ptr, float (&w)[8]) {
    uint32_t r0, r1, r2, r3, r4, r5, r6, r7;
#if __CUDA_ARCH__ >= 1000 && __CUDACC_VER_MAJOR__ >= 13
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.L2::evict_first.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3),
                   "=r"(r4), "=r"(r5), "=r"(r6), "=r"(r7)
                 : "l"(ptr));
#else
    asm volatile("ld.global.nc.L2::evict_first.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3),
                   "=r"(r4), "=r"(r5), "=r"(r6), "=r"(r7)
                 : "l"(ptr));
#endif
    w[0] = __uint_as_float(r0); w[1] = __uint_as_float(r1);
    w[2] = __uint_as_float(r2); w[3] = __uint_as_float(r3);
    w[4] = __uint_as_float(r4); w[5] = __uint_as_float(r5);
    w[6] = __uint_as_float(r6); w[7] = __uint_as_float(r7);
}

__device__ __forceinline__ void mhc_ld_nc_ef_v8_f32(const float* ptr, float (&w)[8]) {
    uint32_t r0, r1, r2, r3, r4, r5, r6, r7;
    asm volatile("ld.global.nc.L2::evict_first.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3),
                   "=r"(r4), "=r"(r5), "=r"(r6), "=r"(r7)
                 : "l"(ptr));
    w[0] = __uint_as_float(r0); w[1] = __uint_as_float(r1);
    w[2] = __uint_as_float(r2); w[3] = __uint_as_float(r3);
    w[4] = __uint_as_float(r4); w[5] = __uint_as_float(r5);
    w[6] = __uint_as_float(r6); w[7] = __uint_as_float(r7);
}

__device__ __forceinline__ float mhc_dot8_bf16_f32(const uint4& hv, const float (&w)[8], float acc) {
    const __nv_bfloat162* hh = reinterpret_cast<const __nv_bfloat162*>(&hv);
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        const float2 hf = __bfloat1622float2(hh[u]);
        acc = fmaf(hf.x, w[2 * u + 0], acc);
        acc = fmaf(hf.y, w[2 * u + 1], acc);
    }
    return acc;
}

template<int MAXM, int NWARPS = 10>
__global__ __launch_bounds__(NWARPS * 32, 2)
void mhc_mixes_fast_w51_kernel(const __nv_bfloat16* __restrict__ h,
                               const float* __restrict__ fn,
                               float* __restrict__ rms,
                               float* __restrict__ mixes, int M) {
    constexpr int NT = NWARPS * 32; // 320
    static_assert(kDim == NT * 16, "kDim must equal 2 * NT * 8");
    const int j = blockIdx.x;
    const int sk = blockIdx.z;
    const int s0 = sk * kDim;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const float* fn_row = fn + (size_t)j * kStream + s0;
    float w0[8], w1[8];
    mhc_ld_nc_ef_v8_f32(fn_row + tid * 8, w0);
    mhc_ld_nc_ef_v8_f32(fn_row + (tid + NT) * 8, w1);

    float acc[MAXM];
    #pragma unroll
    for (int m = 0; m < MAXM; ++m) acc[m] = 0.f;

    if constexpr (MAXM == 1) {
        const uint4* hr = reinterpret_cast<const uint4*>(h + s0);
        const uint4 hv0 = __ldg(hr + tid);
        const uint4 hv1 = __ldg(hr + tid + NT);
        float a = mhc_dot8_bf16_f32(hv0, w0, 0.f);
        acc[0] = mhc_dot8_bf16_f32(hv1, w1, a);
    } else {
        #pragma unroll
        for (int m = 0; m < MAXM; ++m) {
            if (m >= M) break;
            const uint4* hr = reinterpret_cast<const uint4*>(h + (size_t)m * kStream + s0);
            const uint4 hv0 = __ldg(hr + tid);
            const uint4 hv1 = __ldg(hr + tid + NT);
            float a = mhc_dot8_bf16_f32(hv0, w0, 0.f);
            acc[m] = mhc_dot8_bf16_f32(hv1, w1, a);
        }
    }

    __shared__ float s_mix[MAXM][NWARPS];
    #pragma unroll
    for (int m = 0; m < MAXM; ++m) {
        if (m >= M) break;
        float v = acc[m];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            v += __shfl_xor_sync(0xffffffffu, v, off);
        if (lane == 0) s_mix[m][warp] = v;
    }
    __syncthreads();

    if (tid < M) {
        float sum = 0.f;
        #pragma unroll
        for (int wp = 0; wp < NWARPS; ++wp)
            sum = __fadd_rn(sum, s_mix[tid][wp]);
        mixes[((size_t)sk * M + tid) * kMix + j] = sum;
    }

    if (j == 0) {
        for (int m = warp; m < M; m += NWARPS) {
            const uint4* hr = reinterpret_cast<const uint4*>(h + (size_t)m * kStream + s0);
            float lsq = 0.f;
            #pragma unroll 4
            for (int i = lane; i < kDim / 8; i += 32) {
                const uint4 hv = __ldg(hr + i);
                const __nv_bfloat162* q = reinterpret_cast<const __nv_bfloat162*>(&hv);
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const float2 v = __bfloat1622float2(q[u]);
                    lsq = fmaf(v.x, v.x, lsq);
                    lsq = fmaf(v.y, v.y, lsq);
                }
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1)
                lsq += __shfl_xor_sync(0xffffffffu, lsq, o);
            if (lane == 0) rms[(size_t)sk * M + m] = lsq;
        }
    }
}

// Wave 51-A multi-row high-bandwidth mHC projection for M=9..24 (C4/C8!).
// Uses SK=16, JPC=4, NT=160 -> dim3(6, 1, 16) = 96 CTAs (exact 2.0 CTAs/SM on
// GB10's 48 SMs). Reads h_stream only 6x (4x fewer L2 reads than JPC=1!) and
// hc_fn exact 1.00x via ld.global.nc.L2::evict_first.v8.u32.
// Safe whenever 16 * M <= mhc_rows (src/kernels_nsa_mhc.cu:5018 guarantees
// mhc_rows >= 512, so M <= 32 is always in bounds).
template<int M_MAX, int SK = 16, int JPC = 4, int NT = 160>
__global__ __launch_bounds__(NT, M_MAX <= 16 ? 2 : 1)
void mhc_mixes_sk16_jpc_w51_kernel(const __nv_bfloat16* __restrict__ h,
                                   const float* __restrict__ fn,
                                   float* __restrict__ rms,
                                   float* __restrict__ mixes, int M) {
    constexpr int KCHUNK = kStream / SK; // 1280
    constexpr int NW = NT / 32;          // 5
    static_assert(KCHUNK == NT * 8, "1-shot v8.u32 streaming tile");
    const int j0 = blockIdx.x * JPC;
    const int sk = blockIdx.z;
    const int gk = sk * KCHUNK + threadIdx.x * 8;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float acc[JPC][M_MAX];
    #pragma unroll
    for (int j = 0; j < JPC; ++j)
        #pragma unroll
        for (int m = 0; m < M_MAX; ++m) acc[j][m] = 0.f;
    float sq[M_MAX];
    if (j0 == 0) {
        #pragma unroll
        for (int m = 0; m < M_MAX; ++m) sq[m] = 0.f;
    }

    float hf[M_MAX][8];
    #pragma unroll
    for (int m = 0; m < M_MAX; ++m) {
        const uint4 hv = (m < M)
            ? __ldg(reinterpret_cast<const uint4*>(h + (size_t)m * kStream + gk))
            : make_uint4(0u, 0u, 0u, 0u);
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&hv);
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const float2 f = __bfloat1622float2(p[u]);
            hf[m][2 * u + 0] = f.x;
            hf[m][2 * u + 1] = f.y;
            if (j0 == 0) {
                sq[m] = fmaf(f.x, f.x, sq[m]);
                sq[m] = fmaf(f.y, f.y, sq[m]);
            }
        }
    }
    #pragma unroll
    for (int j = 0; j < JPC; ++j) {
        float wf[8];
        mhc_ld_nc_ef_v8_f32(fn + (size_t)(j0 + j) * kStream + gk, wf);
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            #pragma unroll
            for (int m = 0; m < M_MAX; ++m)
                acc[j][m] = fmaf(hf[m][u], wf[u], acc[j][m]);
        }
    }

    __shared__ float s_mix[JPC][M_MAX][NW];
    #pragma unroll
    for (int j = 0; j < JPC; ++j)
        #pragma unroll
        for (int m = 0; m < M_MAX; ++m) {
            float v = acc[j][m];
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (lane == 0) s_mix[j][m][warp] = v;
        }
    __shared__ float s_rms[M_MAX][NW];
    if (j0 == 0) {
        #pragma unroll
        for (int m = 0; m < M_MAX; ++m) {
            float v = sq[m];
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (lane == 0) s_rms[m][warp] = v;
        }
    }
    __syncthreads();
    for (int idx = tid; idx < JPC * M; idx += NT) {
        const int j = idx / M, m = idx % M;
        float sum = 0.f;
        #pragma unroll
        for (int wp = 0; wp < NW; ++wp) sum = __fadd_rn(sum, s_mix[j][m][wp]);
        mixes[((size_t)sk * M + m) * kMix + (j0 + j)] = sum;
    }
    if (j0 == 0 && tid < M) {
        float sum = 0.f;
        #pragma unroll
        for (int wp = 0; wp < NW; ++wp) sum = __fadd_rn(sum, s_rms[tid][wp]);
        rms[(size_t)sk * M + tid] = sum;
    }
}

inline void launch_mhc_ordered_splits_w51(const __nv_bfloat16* h, const float* fn,
                                          float* rms, float* mix, int M, cudaStream_t s) {
    if (M <= 0) return;
    if (M == 1) {
        mhc_mixes_fast_w51_kernel<1, 10><<<dim3(kMix, 1, 4), 320, 0, s>>>(h, fn, rms, mix, M);
    } else if (M <= 4) {
        mhc_mixes_fast_w51_kernel<4, 10><<<dim3(kMix, 1, 4), 320, 0, s>>>(h, fn, rms, mix, M);
    } else if (M <= 8) {
        mhc_mixes_fast_w51_kernel<8, 10><<<dim3(kMix, 1, 4), 320, 0, s>>>(h, fn, rms, mix, M);
    } else if (M <= 16) {
        mhc_mixes_fast_w51_kernel<16, 10><<<dim3(kMix, 1, 4), 320, 0, s>>>(h, fn, rms, mix, M);
    } else if (M <= 24) {
        mhc_mixes_fast_w51_kernel<24, 10><<<dim3(kMix, 1, 4), 320, 0, s>>>(h, fn, rms, mix, M);
    } else if (M <= 32) {
        mhc_mixes_fast_w51_kernel<32, 10><<<dim3(kMix, 1, 4), 320, 0, s>>>(h, fn, rms, mix, M);
    } else {
        launch_mhc_ordered_splits(h, fn, rms, mix, M, s);
    }
}

// Mirror hc_split_sinkhorn in the stock TileLang kernel. Its affine
// transform is fused, its divisions are normal single-precision divisions,
// and its row/column sums use XOR butterflies. Keep this path independent
// of --use_fast_math's approximate expf and reciprocal substitutions.
extern "C" __device__ float __nv_expf(float);

__device__ __forceinline__ float hc_sigmoid(float x) {
    return __fdiv_rn(1.f, 1.f + __nv_expf(-x));
}

template<int Stride>
__device__ __forceinline__ float hc_sum_axis(float v) {
    v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 2 * Stride));
    return __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, Stride));
}

// Called by a single complete warp per row. Lanes 0..15 own the matrix,
// 16..31 duplicate those lanes so every shuffle has a full active mask.
template<bool FastRcp = false>
__device__ __forceinline__ void hc_sinkhorn_warp_row(
        const float* mixes, const float* rms_partial,
        const float* hc_scale, const float* hc_base,
        float* out_pre, float* out_post, float* out_comb, int M, int split_k, int m) {
    const int lane = threadIdx.x & 31;
    float v = 0.f;
    if (split_k > 1) {
        float r = 0.f;
        if (lane == 0) {
            float sq = 0.f;
            for (int sk = 0; sk < split_k; ++sk)
                sq = __fadd_rn(sq, rms_partial[(size_t)sk * M + m]);
            r = hc_inv_rms<kStream>(sq);
        }
        r = __shfl_sync(0xffffffffu, r, 0);
        if (lane < kMix) {
            for (int sk = 0; sk < split_k; ++sk)
                v = __fadd_rn(v, mixes[((size_t)sk * M + m) * kMix + lane]);
            v = __fmul_rn(v, r);
        }
    } else if (lane < kMix) {
        v = mixes[(size_t)m * kMix + lane];
    }
    constexpr float eps = 1e-6f;
    const int idx = 8 + (lane & 15);
    const float matrix = __shfl_sync(0xffffffffu, v, idx);
    if (lane < kMhc) {
        const float a = __fmaf_rn(v, hc_scale[0], hc_base[lane]);
        out_pre[(size_t)m * kMhc + lane] = __fadd_rn(hc_sigmoid(a), eps);
    } else if (lane < 2 * kMhc) {
        const float p = __fmaf_rn(v, hc_scale[1], hc_base[lane]);
        out_post[(size_t)m * kMhc + lane - kMhc] = __fmul_rn(2.f, hc_sigmoid(p));
    }
    float c = __fmaf_rn(matrix, hc_scale[2], hc_base[idx]);
    float hi = fmaxf(c, __shfl_xor_sync(0xffffffffu, c, 2));
    hi = fmaxf(hi, __shfl_xor_sync(0xffffffffu, hi, 1));
    c = __nv_expf(__fsub_rn(c, hi));
    if constexpr (FastRcp) {
        c = c / hc_sum_axis<1>(c) + eps;
        c = c / (hc_sum_axis<4>(c) + eps);
        #pragma unroll 1
        for (int it = 1; it < 20; ++it) {
            c = c / (hc_sum_axis<1>(c) + eps);
            c = c / (hc_sum_axis<4>(c) + eps);
        }
    } else {
        c = __fadd_rn(__fdiv_rn(c, hc_sum_axis<1>(c)), eps);
        c = __fdiv_rn(c, __fadd_rn(hc_sum_axis<4>(c), eps));
        #pragma unroll 1
        for (int it = 1; it < 20; ++it) {
            c = __fdiv_rn(c, __fadd_rn(hc_sum_axis<1>(c), eps));
            c = __fdiv_rn(c, __fadd_rn(hc_sum_axis<4>(c), eps));
        }
    }
    if (lane < 16) out_comb[(size_t)m * 16 + lane] = c;
}

template<bool FastRcp = false>
__device__ __forceinline__ void hc_sinkhorn_warp(
        const float* mixes, const float* rms_partial,
        const float* hc_scale, const float* hc_base,
        float* out_pre, float* out_post, float* out_comb, int M, int split_k) {
    hc_sinkhorn_warp_row<FastRcp>(mixes, rms_partial, hc_scale, hc_base,
                                  out_pre, out_post, out_comb, M, split_k, blockIdx.x);
}

// Wave 55-A: L2::256B streaming mHC projection + fused last-CTA Sinkhorn
// (eliminates 80 Sinkhorn kernel launches/step, 100% CUDA-Graph safe via
// last-arriving CTA reset of done_ctr to 0).
template<int M_MAX, int SK, int JPC, int NT>
__global__ __launch_bounds__(NT)
void mhc_mixes_fused_sink_w55_kernel(const __nv_bfloat16* __restrict__ h,
                                     const float* __restrict__ fn,
                                     float* __restrict__ rms,
                                     float* __restrict__ mixes,
                                     const float* __restrict__ hc_scale,
                                     const float* __restrict__ hc_base,
                                     float* __restrict__ out_pre,
                                     float* __restrict__ out_post,
                                     float* __restrict__ out_comb,
                                     int* __restrict__ done_ctr,
                                     int M) {
    constexpr int KCHUNK = kStream / SK;
    constexpr int NW = NT / 32;
    static_assert(KCHUNK == NT * 8, "1-shot v8.u32 streaming tile");
    const int j0 = blockIdx.x * JPC;
    const int sk = blockIdx.z;
    const int gk = sk * KCHUNK + threadIdx.x * 8;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float acc[JPC][M_MAX];
    #pragma unroll
    for (int j = 0; j < JPC; ++j)
        #pragma unroll
        for (int m = 0; m < M_MAX; ++m) acc[j][m] = 0.f;
    float sq[M_MAX];
    if (j0 == 0) {
        #pragma unroll
        for (int m = 0; m < M_MAX; ++m) sq[m] = 0.f;
    }
    float hf[M_MAX][8];
    #pragma unroll
    for (int m = 0; m < M_MAX; ++m) {
        const uint4 hv = (m < M)
            ? __ldg(reinterpret_cast<const uint4*>(h + (size_t)m * kStream + gk))
            : make_uint4(0u, 0u, 0u, 0u);
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&hv);
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const float2 f = __bfloat1622float2(p[u]);
            hf[m][2 * u + 0] = f.x;
            hf[m][2 * u + 1] = f.y;
            if (j0 == 0) {
                sq[m] = fmaf(f.x, f.x, sq[m]);
                sq[m] = fmaf(f.y, f.y, sq[m]);
            }
        }
    }
    #pragma unroll
    for (int j = 0; j < JPC; ++j) {
        float wf[8];
        mhc_ld_nc_256_ef_v8_f32(fn + (size_t)(j0 + j) * kStream + gk, wf);
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            #pragma unroll
            for (int m = 0; m < M_MAX; ++m)
                acc[j][m] = fmaf(hf[m][u], wf[u], acc[j][m]);
        }
    }
    __shared__ float s_mix[JPC][M_MAX][NW];
    #pragma unroll
    for (int j = 0; j < JPC; ++j)
        #pragma unroll
        for (int m = 0; m < M_MAX; ++m) {
            float v = acc[j][m];
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (lane == 0) s_mix[j][m][warp] = v;
        }
    __shared__ float s_rms[M_MAX][NW];
    if (j0 == 0) {
        #pragma unroll
        for (int m = 0; m < M_MAX; ++m) {
            float v = sq[m];
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (lane == 0) s_rms[m][warp] = v;
        }
    }
    __syncthreads();
    for (int idx = tid; idx < JPC * M; idx += NT) {
        const int j = idx / M, m = idx % M;
        float sum = 0.f;
        #pragma unroll
        for (int wp = 0; wp < NW; ++wp) sum = __fadd_rn(sum, s_mix[j][m][wp]);
        mixes[((size_t)sk * M + m) * kMix + (j0 + j)] = sum;
    }
    if (j0 == 0 && tid < M) {
        float sum = 0.f;
        #pragma unroll
        for (int wp = 0; wp < NW; ++wp) sum = __fadd_rn(sum, s_rms[tid][wp]);
        rms[(size_t)sk * M + tid] = sum;
    }
    __threadfence();
    __syncthreads();
    __shared__ int is_last;
    if (tid == 0) {
        constexpr int total_ctas = (kMix / JPC) * SK;
        const int prev = atomicAdd(done_ctr, 1);
        is_last = (prev == total_ctas - 1);
        if (is_last) *done_ctr = 0;
    }
    __syncthreads();
    if (is_last) {
        for (int m = warp; m < M; m += NW) {
            hc_sinkhorn_warp_row<true>(mixes, rms, hc_scale, hc_base,
                                       out_pre, out_post, out_comb, M, SK, m);
        }
    }
}

template<bool FastRcp = false>
__global__ void mhc_sinkhorn_fast_w51_kernel(const float* __restrict__ mixes,
                                             const float* __restrict__ rms_partial,
                                             const float* __restrict__ hc_scale,
                                             const float* __restrict__ hc_base,
                                             float* __restrict__ out_pre,
                                             float* __restrict__ out_post,
                                             float* __restrict__ out_comb,
                                             int M, int split_k) {
    if (blockIdx.x < M)
        hc_sinkhorn_warp<FastRcp>(mixes, rms_partial, hc_scale, hc_base,
                                  out_pre, out_post, out_comb, M, split_k);
}

__global__ void mhc_sinkhorn_kernel(const float* __restrict__ mixes, const float* __restrict__ rms_partial,
                                    const float* __restrict__ hc_scale,
                                    const float* __restrict__ hc_base, float* __restrict__ out_pre,
                                    float* __restrict__ out_post, float* __restrict__ out_comb, int M,
                                    int split_k) {
    if (blockIdx.x < M)
        hc_sinkhorn_warp<false>(mixes, rms_partial, hc_scale, hc_base,
                                out_pre, out_post, out_comb, M, split_k);
}

inline void launch_mhc_compute_coeffs_w51(const __nv_bfloat16* h_stream, const float* hc_fn, const float* hc_scale,
                                          const float* hc_base, float* d_rms_scratch, float* d_mix_scratch,
                                          float* out_next_pre, float* out_post,
                                          float* out_comb, int M, cudaStream_t s) {
    if (M <= 0) return;
    if (M == 1) {
        mhc_mixes_fast_w51_kernel<1, 10><<<dim3(kMix, 1, 4), 320, 0, s>>>(h_stream, hc_fn, d_rms_scratch, d_mix_scratch, M);
        mhc_sinkhorn_fast_w51_kernel<true><<<M, 32, 0, s>>>(d_mix_scratch, d_rms_scratch, hc_scale, hc_base,
                                                            out_next_pre, out_post, out_comb, M, 4);
    } else if (M <= 4) {
        mhc_mixes_sk16_jpc_w51_kernel<4, 16, 4, 160><<<dim3(6, 1, 16), 160, 0, s>>>(
            h_stream, hc_fn, d_rms_scratch, d_mix_scratch, M);
        mhc_sinkhorn_fast_w51_kernel<true><<<M, 32, 0, s>>>(d_mix_scratch, d_rms_scratch, hc_scale, hc_base,
                                                            out_next_pre, out_post, out_comb, M, 16);
    } else if (M <= 8) {
        mhc_mixes_sk16_jpc_w51_kernel<8, 16, 4, 160><<<dim3(6, 1, 16), 160, 0, s>>>(
            h_stream, hc_fn, d_rms_scratch, d_mix_scratch, M);
        mhc_sinkhorn_fast_w51_kernel<true><<<M, 32, 0, s>>>(d_mix_scratch, d_rms_scratch, hc_scale, hc_base,
                                                            out_next_pre, out_post, out_comb, M, 16);
    } else if (M <= 12) {
        mhc_mixes_sk16_jpc_w51_kernel<12, 16, 4, 160><<<dim3(6, 1, 16), 160, 0, s>>>(
            h_stream, hc_fn, d_rms_scratch, d_mix_scratch, M);
        mhc_sinkhorn_fast_w51_kernel<true><<<M, 32, 0, s>>>(d_mix_scratch, d_rms_scratch, hc_scale, hc_base,
                                                            out_next_pre, out_post, out_comb, M, 16);
    } else if (M <= 16) {
        mhc_mixes_sk16_jpc_w51_kernel<16, 16, 4, 160><<<dim3(6, 1, 16), 160, 0, s>>>(
            h_stream, hc_fn, d_rms_scratch, d_mix_scratch, M);
        mhc_sinkhorn_fast_w51_kernel<true><<<M, 32, 0, s>>>(d_mix_scratch, d_rms_scratch, hc_scale, hc_base,
                                                            out_next_pre, out_post, out_comb, M, 16);
    } else if (M <= 24) {
        mhc_mixes_sk16_jpc_w51_kernel<24, 16, 4, 160><<<dim3(6, 1, 16), 160, 0, s>>>(
            h_stream, hc_fn, d_rms_scratch, d_mix_scratch, M);
        mhc_sinkhorn_fast_w51_kernel<true><<<M, 32, 0, s>>>(d_mix_scratch, d_rms_scratch, hc_scale, hc_base,
                                                            out_next_pre, out_post, out_comb, M, 16);
    } else {
        launch_mhc_ordered_splits(h_stream, hc_fn, d_rms_scratch, d_mix_scratch, M, s);
        mhc_sinkhorn_kernel<<<M, 32, 0, s>>>(d_mix_scratch, d_rms_scratch, hc_scale, hc_base,
                                             out_next_pre, out_post, out_comb, M, 4);
    }
}

inline bool w57_mhc_m8() {
    static const bool on = [] {
        const char* v = std::getenv("DSV41_W57_MHC_M8");
        return v && v[0] == '1' && !v[1];
    }();
    return on;
}

// Wave 57: Low-register L2::256B streaming mHC projection + fused Sinkhorn for M=5..8.
// Loads fn[8] once and streams h[m] one row at a time from L1/L2 (~40 regs, 0 spills).
template<int M_MAX, int SK, int NT>
__global__ __launch_bounds__(NT)
void mhc_mixes_fused_sink_w57_kernel(const __nv_bfloat16* __restrict__ h,
                                     const float* __restrict__ fn,
                                     float* __restrict__ rms,
                                     float* __restrict__ mixes,
                                     const float* __restrict__ hc_scale,
                                     const float* __restrict__ hc_base,
                                     float* __restrict__ out_pre,
                                     float* __restrict__ out_post,
                                     float* __restrict__ out_comb,
                                     int* __restrict__ done_ctr,
                                     int M) {
    constexpr int KCHUNK = kStream / SK;
    constexpr int NW = NT / 32;
    static_assert(KCHUNK == NT * 8, "1-shot v8.u32 streaming tile");
    const int j0 = blockIdx.x;
    const int sk = blockIdx.z;
    const int gk = sk * KCHUNK + threadIdx.x * 8;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float wf[8];
    mhc_ld_nc_256_ef_v8_f32(fn + (size_t)j0 * kStream + gk, wf);

    float acc[M_MAX];
    float sq[M_MAX];
    #pragma unroll
    for (int m = 0; m < M_MAX; ++m) {
        acc[m] = 0.f;
        sq[m] = 0.f;
    }
    #pragma unroll
    for (int m = 0; m < M_MAX; ++m) {
        if (m < M) {
            const uint4 hv = __ldg(reinterpret_cast<const uint4*>(h + (size_t)m * kStream + gk));
            const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&hv);
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                const float2 f = __bfloat1622float2(p[u]);
                acc[m] = fmaf(f.x, wf[2 * u + 0], acc[m]);
                acc[m] = fmaf(f.y, wf[2 * u + 1], acc[m]);
                if (j0 == 0) {
                    sq[m] = fmaf(f.x, f.x, sq[m]);
                    sq[m] = fmaf(f.y, f.y, sq[m]);
                }
            }
        }
    }
    __shared__ float s_mix[M_MAX][NW];
    #pragma unroll
    for (int m = 0; m < M_MAX; ++m) {
        float v = acc[m];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) s_mix[m][warp] = v;
    }
    __shared__ float s_rms[M_MAX][NW];
    if (j0 == 0) {
        #pragma unroll
        for (int m = 0; m < M_MAX; ++m) {
            float v = sq[m];
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (lane == 0) s_rms[m][warp] = v;
        }
    }
    __syncthreads();
    if (tid < M) {
        float sum = 0.f;
        #pragma unroll
        for (int wp = 0; wp < NW; ++wp) sum = __fadd_rn(sum, s_mix[tid][wp]);
        mixes[((size_t)sk * M + tid) * kMix + j0] = sum;
        if (j0 == 0) {
            float rsum = 0.f;
            #pragma unroll
            for (int wp = 0; wp < NW; ++wp) rsum = __fadd_rn(rsum, s_rms[tid][wp]);
            rms[(size_t)sk * M + tid] = rsum;
        }
    }
    __threadfence();
    __syncthreads();
    __shared__ int is_last;
    if (tid == 0) {
        constexpr int total_ctas = kMix * SK;
        const int prev = atomicAdd(done_ctr, 1);
        is_last = (prev == total_ctas - 1);
        if (is_last) *done_ctr = 0;
    }
    __syncthreads();
    if (is_last) {
        for (int m = warp; m < M; m += NW) {
            hc_sinkhorn_warp_row<true>(mixes, rms, hc_scale, hc_base,
                                       out_pre, out_post, out_comb, M, SK, m);
        }
    }
}

// Wave 66: M-tiled SK=8 mHC projection for M=5..64 (0-ULP vs w57<8,8,320>).
// Keeps SK*M <= 512 <= mhc_rows for ALL M<=64, caches fn (1.97 MiB) in 24 MiB L2
// across blockIdx.y row tiles, and pairs with parallel mhc_sinkhorn_fast_w51_kernel<true>
// (0.295 ms flat vs serial single-CTA is_last Sinkhorn which adds +0.44 ms per +8 rows).
template<int RM, int SK, int JPC, int NT>
__global__ __launch_bounds__(NT)
void mhc_mixes_mtiled_w66_kernel(const __nv_bfloat16* __restrict__ h,
                                 const float* __restrict__ fn,
                                 float* __restrict__ rms,
                                 float* __restrict__ mixes,
                                 int M) {
    constexpr int KCHUNK = kStream / SK;
    constexpr int NW = NT / 32;
    static_assert(KCHUNK == NT * 8, "1-shot v8.u32 streaming tile");
    static_assert((kMix % JPC) == 0, "kMix divisible by JPC");
    const int j0 = blockIdx.x * JPC;
    const int m0 = blockIdx.y * RM;
    const int sk = blockIdx.z;
    const int gk = sk * KCHUNK + threadIdx.x * 8;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int m_cnt = min(RM, M - m0);
    if (m_cnt <= 0) return;

    float hf[RM][8];
    float sq[RM];
    #pragma unroll
    for (int r = 0; r < RM; ++r) {
        sq[r] = 0.f;
        const int gm = m0 + r;
        const uint4 hv = (r < m_cnt)
            ? __ldg(reinterpret_cast<const uint4*>(h + (size_t)gm * kStream + gk))
            : make_uint4(0u, 0u, 0u, 0u);
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&hv);
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const float2 f = __bfloat1622float2(p[u]);
            hf[r][2 * u + 0] = f.x;
            hf[r][2 * u + 1] = f.y;
            if (j0 == 0) {
                sq[r] = fmaf(f.x, f.x, sq[r]);
                sq[r] = fmaf(f.y, f.y, sq[r]);
            }
        }
    }
    __shared__ float s_rms[RM][NW];
    if (j0 == 0) {
        #pragma unroll
        for (int r = 0; r < RM; ++r) {
            float v = sq[r];
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (lane == 0) s_rms[r][warp] = v;
        }
    }
    __shared__ float s_mix[JPC][RM][NW];
    #pragma unroll 1
    for (int j = 0; j < JPC; ++j) {
        const float* wp = fn + (size_t)(j0 + j) * kStream + gk;
        const float4 w0 = __ldg(reinterpret_cast<const float4*>(wp));
        const float4 w1 = __ldg(reinterpret_cast<const float4*>(wp + 4));
        const float wf[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
        float acc[RM];
        #pragma unroll
        for (int r = 0; r < RM; ++r) acc[r] = 0.f;
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            #pragma unroll
            for (int r = 0; r < RM; ++r)
                acc[r] = fmaf(hf[r][u], wf[u], acc[r]);
        }
        #pragma unroll
        for (int r = 0; r < RM; ++r) {
            float v = acc[r];
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (lane == 0) s_mix[j][r][warp] = v;
        }
    }
    __syncthreads();
    for (int idx = tid; idx < JPC * m_cnt; idx += NT) {
        const int j = idx / m_cnt, r = idx % m_cnt;
        float sum = 0.f;
        #pragma unroll
        for (int wp = 0; wp < NW; ++wp) sum = __fadd_rn(sum, s_mix[j][r][wp]);
        mixes[((size_t)sk * M + (m0 + r)) * kMix + (j0 + j)] = sum;
    }
    if (j0 == 0 && tid < m_cnt) {
        float sum = 0.f;
        #pragma unroll
        for (int wp = 0; wp < NW; ++wp) sum = __fadd_rn(sum, s_rms[tid][wp]);
        rms[(size_t)sk * M + (m0 + tid)] = sum;
    }
}

inline void launch_mhc_compute_coeffs(const __nv_bfloat16* h_stream, const float* hc_fn, const float* hc_scale,
                                      const float* hc_base, float* d_rms_scratch, float* d_mix_scratch,
                                      cublasHandle_t cublas_or_null, float* out_next_pre, float* out_post,
                                      float* out_comb, int M, cudaStream_t s, int* d_sink_ctr = nullptr,
                                      bool allow_mtiled_wide = false) {
    (void)cublas_or_null;
    if (M <= 0) return;
    if (d_sink_ctr && M <= 4 && w55_mhc_b1()) {
        mhc_mixes_fused_sink_w55_kernel<4, 8, 1, 320><<<dim3(24, 1, 8), 320, 0, s>>>(
            h_stream, hc_fn, d_rms_scratch, d_mix_scratch,
            hc_scale, hc_base, out_next_pre, out_post, out_comb, d_sink_ctr, M);
        return;
    }
    if (((M >= 5 && M <= 8 && w57_mhc_m8()) || (allow_mtiled_wide && M >= 25 && M <= 64 && w51_mhc_fast()))) {
        const int my = (M + 7) / 8;
        if (M <= 16) {
            mhc_mixes_mtiled_w66_kernel<8, 8, 4, 320><<<dim3(6, my, 8), 320, 0, s>>>(
                h_stream, hc_fn, d_rms_scratch, d_mix_scratch, M);
        } else if (M <= 24) {
            mhc_mixes_mtiled_w66_kernel<8, 8, 6, 320><<<dim3(4, my, 8), 320, 0, s>>>(
                h_stream, hc_fn, d_rms_scratch, d_mix_scratch, M);
        } else if (M <= 32) {
            mhc_mixes_mtiled_w66_kernel<8, 8, 8, 320><<<dim3(3, my, 8), 320, 0, s>>>(
                h_stream, hc_fn, d_rms_scratch, d_mix_scratch, M);
        } else if (M <= 48) {
            mhc_mixes_mtiled_w66_kernel<8, 8, 12, 320><<<dim3(2, my, 8), 320, 0, s>>>(
                h_stream, hc_fn, d_rms_scratch, d_mix_scratch, M);
        } else {
            mhc_mixes_mtiled_w66_kernel<8, 8, 8, 320><<<dim3(3, my, 8), 320, 0, s>>>(
                h_stream, hc_fn, d_rms_scratch, d_mix_scratch, M);
        }
        mhc_sinkhorn_fast_w51_kernel<true><<<M, 32, 0, s>>>(
            d_mix_scratch, d_rms_scratch, hc_scale, hc_base, out_next_pre, out_post, out_comb, M, 8);
        return;
    }
    if (M <= 24 && w51_mhc_fast()) {
        launch_mhc_compute_coeffs_w51(h_stream, hc_fn, hc_scale, hc_base, d_rms_scratch, d_mix_scratch,
                                      out_next_pre, out_post, out_comb, M, s);
        return;
    }
    constexpr int kSplitK = 4;
    launch_mhc_ordered_splits(h_stream, hc_fn, d_rms_scratch, d_mix_scratch, M, s);
    mhc_sinkhorn_kernel<<<M, 32, 0, s>>>(d_mix_scratch, d_rms_scratch, hc_scale, hc_base,
                                         out_next_pre, out_post, out_comb, M, kSplitK);
}

__global__ __launch_bounds__(640)
void mhc_collapse_rmsnorm_kernel(const __nv_bfloat16* __restrict__ h_stream, const float* __restrict__ pre_mix,
                                 const __nv_bfloat16* __restrict__ rms_weight, __nv_bfloat16* __restrict__ out_x, int M) {
    // 640 threads x 8 BF16 (float4 = 16 B) = 5120 dims in ONE zero-loop 128-bit vectorized pass!
    const int m = blockIdx.x, tid = threadIdx.x;
    if (m >= M) return;
    const __nv_bfloat16* hb = h_stream + (size_t)m * kStream;
    const float p0 = pre_mix[m * kMhc + 0], p1 = pre_mix[m * kMhc + 1];
    const float p2 = pre_mix[m * kMhc + 2], p3 = pre_mix[m * kMhc + 3];
    const int d0 = tid << 3;
    const float4 r0v = __ldg(reinterpret_cast<const float4*>(hb + 0 * kDim + d0));
    const float4 r1v = __ldg(reinterpret_cast<const float4*>(hb + 1 * kDim + d0));
    const float4 r2v = __ldg(reinterpret_cast<const float4*>(hb + 2 * kDim + d0));
    const float4 r3v = __ldg(reinterpret_cast<const float4*>(hb + 3 * kDim + d0));
    const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&r0v);
    const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&r1v);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&r2v);
    const __nv_bfloat162* b3 = reinterpret_cast<const __nv_bfloat162*>(&r3v);
    float y[8];
    float sum_sq = 0.f;
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        const float2 f0 = __bfloat1622float2(b0[q]);
        const float2 f1 = __bfloat1622float2(b1[q]);
        const float2 f2 = __bfloat1622float2(b2[q]);
        const float2 f3 = __bfloat1622float2(b3[q]);
        const float vx = collapsed_bf16(hc_sum4(p0, p1, p2, p3, f0.x, f1.x, f2.x, f3.x));
        const float vy = collapsed_bf16(hc_sum4(p0, p1, p2, p3, f0.y, f1.y, f2.y, f3.y));
        y[2 * q + 0] = vx;
        y[2 * q + 1] = vy;
        sum_sq += vx * vx + vy * vy;
    }
    float scale = 1.f;
    if (rms_weight) {
        __shared__ float sh[20];
        float v = sum_sq;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if ((tid & 31) == 0) sh[tid >> 5] = v;
        __syncthreads();
        if (tid < 32) {
            float t = (tid < 20) ? sh[tid] : 0.f;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) t += __shfl_down_sync(0xffffffffu, t, off);
            if (tid == 0) sh[0] = hc_inv_rms<kDim>(t);
        }
        __syncthreads();
        scale = sh[0];
    }
    float4 outv;
    __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&outv);
    if (rms_weight) {
        const float4 wv = __ldg(reinterpret_cast<const float4*>(rms_weight + d0));
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float2 wf = __bfloat1622float2(wb[q]);
            ob[q] = __floats2bfloat162_rn(y[2 * q + 0] * scale * wf.x, y[2 * q + 1] * scale * wf.y);
        }
    } else {
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            ob[q] = __floats2bfloat162_rn(y[2 * q + 0] * scale, y[2 * q + 1] * scale);
        }
    }
    *reinterpret_cast<float4*>(out_x + (size_t)m * kDim + d0) = outv;
}
inline void launch_mhc_collapse_rmsnorm(const __nv_bfloat16* h_stream, const float* pre_mix,
                                        const __nv_bfloat16* rms_weight, __nv_bfloat16* out_x, int M, cudaStream_t s) {
    if (M > 0) mhc_collapse_rmsnorm_kernel<<<M, 640, 0, s>>>(h_stream, pre_mix, rms_weight, out_x, M);
}

__global__ void mhc_sinkhorn_and_collapse_kernel(const __nv_bfloat16* __restrict__ h_stream,
                                                 const float* __restrict__ mixes,
                                                 const float* __restrict__ rms_partial,
                                                 const float* __restrict__ hc_scale,
                                                 const float* __restrict__ hc_base,
                                                 const float* __restrict__ cur_pre_mix,
                                                 const __nv_bfloat16* __restrict__ rms_weight,
                                                 float* __restrict__ out_pre,
                                                 float* __restrict__ out_post,
                                                 float* __restrict__ out_comb,
                                                 __nv_bfloat16* __restrict__ out_x,
                                                 int M, int split_k) {
    const int m = blockIdx.x, tid = threadIdx.x;
    if (m >= M) return;
    if (blockIdx.y == 0) {
        if (tid < 32)
            hc_sinkhorn_warp(mixes, rms_partial, hc_scale, hc_base,
                             out_pre, out_post, out_comb, M, split_k);
        return;
    }
    const __nv_bfloat16* hb = h_stream + (size_t)m * kStream;
    float p0 = cur_pre_mix[m * kMhc], p1 = cur_pre_mix[m * kMhc + 1];
    float p2 = cur_pre_mix[m * kMhc + 2], p3 = cur_pre_mix[m * kMhc + 3];
    float y[kDim / 256], sum_sq = 0.f;
#pragma unroll
    for (int i = 0; i < kDim / 256; ++i) {
        int d = tid + i * 256;
        float v = hc_sum4(p0, p1, p2, p3,
                          __bfloat162float(hb[d]), __bfloat162float(hb[kDim + d]),
                          __bfloat162float(hb[2 * kDim + d]), __bfloat162float(hb[3 * kDim + d]));
        v = collapsed_bf16(v);
        y[i] = v; sum_sq += v * v;
    }
    float scale = 1.f;
    if (rms_weight) {
        __shared__ float sh[8];
        float v = sum_sq;
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if ((tid & 31) == 0) sh[tid >> 5] = v;
        __syncthreads();
        if (tid == 0) { float t = 0.f; for (int w = 0; w < 8; ++w) t += sh[w]; sh[0] = t; }
        __syncthreads();
        scale = hc_inv_rms<kDim>(sh[0]);
    }
    __nv_bfloat16* ob = out_x + (size_t)m * kDim;
#pragma unroll
    for (int i = 0; i < kDim / 256; ++i) {
        int d = tid + i * 256;
        float v = y[i] * scale;
        if (rms_weight) v *= __bfloat162float(rms_weight[d]);
        ob[d] = __float2bfloat16(v);
    }
}

inline void launch_mhc_coeffs_and_collapse(const __nv_bfloat16* h_stream, const float* hc_fn,
                                           const float* hc_scale, const float* hc_base,
                                           const float* cur_pre_mix, const __nv_bfloat16* rms_weight,
                                           float* d_rms_scratch, float* d_mix_scratch,
                                           float* out_next_pre, float* out_post, float* out_comb,
                                           __nv_bfloat16* out_x, int M, cudaStream_t s) {
    if (M <= 0) return;
    constexpr int kSplitK = 4;
    if (M <= 32 && w51_mhc_fast()) {
        launch_mhc_ordered_splits_w51(h_stream, hc_fn, d_rms_scratch, d_mix_scratch, M, s);
    } else {
        launch_mhc_ordered_splits(h_stream, hc_fn, d_rms_scratch, d_mix_scratch, M, s);
    }
    mhc_sinkhorn_and_collapse_kernel<<<dim3(M, 2), 256, 0, s>>>(
        h_stream, d_mix_scratch, d_rms_scratch, hc_scale, hc_base,
        cur_pre_mix, rms_weight, out_next_pre, out_post, out_comb, out_x, M, kSplitK);
}

// Wave 27: pack the four per-32-block scale bytes held by lanes 0/4/8/12
// (and 16/20/24/28) of each warp into one aligned 32-bit store. Replaces 160
// scalar 1-byte stores per row (slow on cudaHostAlloc-mapped ring TX and on
// device out_scale). Byte-identical result.
__device__ __forceinline__ void mhc_store_scales4(uint8_t* dst, uint32_t ue, int tid) {
    const int lane = tid & 31;
    const int base = lane & 16;
    const uint32_t u0 = __shfl_sync(0xffffffffu, ue, base + 0);
    const uint32_t u1 = __shfl_sync(0xffffffffu, ue, base + 4);
    const uint32_t u2 = __shfl_sync(0xffffffffu, ue, base + 8);
    const uint32_t u3 = __shfl_sync(0xffffffffu, ue, base + 12);
    if ((lane & 15) == 0) {
        const uint32_t w = u0 | (u1 << 8) | (u2 << 16) | (u3 << 24);
        *reinterpret_cast<uint32_t*>(dst + (tid >> 5) * 8 + (lane >> 4) * 4) = w;
    }
}

__global__ __launch_bounds__(128)
void mhc_post_expand_kernel(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ residual,
                            const float* __restrict__ post, const float* __restrict__ comb,
                            __nv_bfloat16* __restrict__ out, int M,
                            const __nv_bfloat16* __restrict__ addend,
                            int use_l2ef = 0) {
    // 5 CTAs per row x 128 threads x 8 BF16 (float4) = 5120 dims (parallelizes across 5*M CTAs for small M!)
    const int m = blockIdx.x / 5;
    const int tile = blockIdx.x - m * 5;
    if (m >= M) return;
    const int d0 = (tile * 128 + threadIdx.x) << 3;
    const __nv_bfloat16* xb = x + (size_t)m * kDim;
    const __nv_bfloat16* rb = residual + (size_t)m * kStream;
    __nv_bfloat16* ob = out + (size_t)m * kStream;
    const float* pm = post + (size_t)m * kMhc;
    const float* cb = comb + (size_t)m * 16;
    const float pm0 = pm[0], pm1 = pm[1], pm2 = pm[2], pm3 = pm[3];
    const float c00 = cb[0], c01 = cb[4], c02 = cb[8],  c03 = cb[12];
    const float c10 = cb[1], c11 = cb[5], c12 = cb[9],  c13 = cb[13];
    const float c20 = cb[2], c21 = cb[6], c22 = cb[10], c23 = cb[14];
    const float c30 = cb[3], c31 = cb[7], c32 = cb[11], c33 = cb[15];

    const float4 xv  = __ldg(reinterpret_cast<const float4*>(xb + d0));
    const float4 av  = addend ? __ldg(reinterpret_cast<const float4*>(addend + (size_t)m * kDim + d0))
                              : make_float4(0.f, 0.f, 0.f, 0.f);
    float4 r0v, r1v, r2v, r3v;
    uint64_t ef_pol = 0ull;
    const bool do_l2ef = (use_l2ef != 0) && (M >= 256);
    if (do_l2ef) {
        asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(ef_pol));
        auto ld_ef = [&](const void* p) -> float4 {
            uint4 u;
            asm volatile("ld.global.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                         : "=r"(u.x), "=r"(u.y), "=r"(u.z), "=r"(u.w) : "l"(p), "l"(ef_pol));
            return make_float4(__uint_as_float(u.x), __uint_as_float(u.y),
                               __uint_as_float(u.z), __uint_as_float(u.w));
        };
        r0v = ld_ef(rb + 0 * kDim + d0);
        r1v = ld_ef(rb + 1 * kDim + d0);
        r2v = ld_ef(rb + 2 * kDim + d0);
        r3v = ld_ef(rb + 3 * kDim + d0);
    } else {
        r0v = __ldg(reinterpret_cast<const float4*>(rb + 0 * kDim + d0));
        r1v = __ldg(reinterpret_cast<const float4*>(rb + 1 * kDim + d0));
        r2v = __ldg(reinterpret_cast<const float4*>(rb + 2 * kDim + d0));
        r3v = __ldg(reinterpret_cast<const float4*>(rb + 3 * kDim + d0));
    }
    const __nv_bfloat162* x2  = reinterpret_cast<const __nv_bfloat162*>(&xv);
    const __nv_bfloat162* a2  = reinterpret_cast<const __nv_bfloat162*>(&av);
    const __nv_bfloat162* r02 = reinterpret_cast<const __nv_bfloat162*>(&r0v);
    const __nv_bfloat162* r12 = reinterpret_cast<const __nv_bfloat162*>(&r1v);
    const __nv_bfloat162* r22 = reinterpret_cast<const __nv_bfloat162*>(&r2v);
    const __nv_bfloat162* r32 = reinterpret_cast<const __nv_bfloat162*>(&r3v);
    float4 o0v, o1v, o2v, o3v;
    __nv_bfloat162* o02 = reinterpret_cast<__nv_bfloat162*>(&o0v);
    __nv_bfloat162* o12 = reinterpret_cast<__nv_bfloat162*>(&o1v);
    __nv_bfloat162* o22 = reinterpret_cast<__nv_bfloat162*>(&o2v);
    __nv_bfloat162* o32 = reinterpret_cast<__nv_bfloat162*>(&o3v);
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        float2 xf  = __bfloat1622float2(x2[q]);
        if (addend) { const float2 af = __bfloat1622float2(a2[q]); xf.x += af.x; xf.y += af.y; }
        const float2 f0  = __bfloat1622float2(r02[q]);
        const float2 f1  = __bfloat1622float2(r12[q]);
        const float2 f2  = __bfloat1622float2(r22[q]);
        const float2 f3  = __bfloat1622float2(r32[q]);
        o02[q] = __floats2bfloat162_rn(hc_post_value(pm0, xf.x, c00, c01, c02, c03, f0.x, f1.x, f2.x, f3.x),
                                       hc_post_value(pm0, xf.y, c00, c01, c02, c03, f0.y, f1.y, f2.y, f3.y));
        o12[q] = __floats2bfloat162_rn(hc_post_value(pm1, xf.x, c10, c11, c12, c13, f0.x, f1.x, f2.x, f3.x),
                                       hc_post_value(pm1, xf.y, c10, c11, c12, c13, f0.y, f1.y, f2.y, f3.y));
        o22[q] = __floats2bfloat162_rn(hc_post_value(pm2, xf.x, c20, c21, c22, c23, f0.x, f1.x, f2.x, f3.x),
                                       hc_post_value(pm2, xf.y, c20, c21, c22, c23, f0.y, f1.y, f2.y, f3.y));
        o32[q] = __floats2bfloat162_rn(hc_post_value(pm3, xf.x, c30, c31, c32, c33, f0.x, f1.x, f2.x, f3.x),
                                       hc_post_value(pm3, xf.y, c30, c31, c32, c33, f0.y, f1.y, f2.y, f3.y));
    }
    if (do_l2ef) {
        auto st_ef = [&](void* p, const float4& f) {
            asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;"
                         :: "l"(p), "r"(__float_as_uint(f.x)), "r"(__float_as_uint(f.y)),
                            "r"(__float_as_uint(f.z)), "r"(__float_as_uint(f.w)),
                            "l"(ef_pol) : "memory");
        };
        st_ef(ob + 0 * kDim + d0, o0v);
        st_ef(ob + 1 * kDim + d0, o1v);
        st_ef(ob + 2 * kDim + d0, o2v);
        st_ef(ob + 3 * kDim + d0, o3v);
    } else {
        *reinterpret_cast<float4*>(ob + 0 * kDim + d0) = o0v;
        *reinterpret_cast<float4*>(ob + 1 * kDim + d0) = o1v;
        *reinterpret_cast<float4*>(ob + 2 * kDim + d0) = o2v;
        *reinterpret_cast<float4*>(ob + 3 * kDim + d0) = o3v;
    }
}
inline void launch_mhc_post_expand(const __nv_bfloat16* x, const __nv_bfloat16* residual, const float* post,
                                   const float* comb, __nv_bfloat16* out, int M, cudaStream_t s,
                                   const __nv_bfloat16* addend = nullptr) {
    static const int use_l2ef = [] {
        const char* v = std::getenv("DSV41_W72_MHC_L2EF");
        return (v && v[0] == '1' && !v[1]) ? 1 : 0;
    }();
    if (M > 0) mhc_post_expand_kernel<<<M * 5, 128, 0, s>>>(x, residual, post, comb, out, M, addend, use_l2ef);
}

template<int QuantMode = 0, bool FastW51 = false>
__global__ __launch_bounds__(640)
void mhc_post_and_next_collapse_kernel(const __nv_bfloat16* __restrict__ x,
                                       const __nv_bfloat16* __restrict__ residual,
                                       const float* __restrict__ post,
                                       const float* __restrict__ comb,
                                       __nv_bfloat16* __restrict__ out_h,
                                       const float* __restrict__ next_pre_mix,
                                       const __nv_bfloat16* __restrict__ next_rms_weight,
                                       __nv_bfloat16* __restrict__ out_next_x,
                                       __nv_bfloat16* __restrict__ opt_tap_15360,
                                       int opt_tap_slot, int M,
                                       const __nv_bfloat16* __restrict__ addend,
                                       uint8_t* __restrict__ out_fp8,
                                       uint8_t* __restrict__ out_scale,
                                       uint8_t* __restrict__ out_mx4,
                                       uint8_t* __restrict__ out_mxs,
                                       int mx_pack_stride,
                                       int use_l2ef = 0,
                                       uint8_t* __restrict__ out_lt_scale = nullptr) {
    // 640 threads x 8 BF16 (float4 = 16 B) = 5120 dims in ONE zero-loop 128-bit vectorized pass (20x fewer mem ops)!
    const int m = blockIdx.x, tid = threadIdx.x;
    if (m >= M) return;
    const int d0 = tid << 3;
    const __nv_bfloat16* xb = x + (size_t)m * kDim;
    const __nv_bfloat16* rb = residual + (size_t)m * kStream;
    __nv_bfloat16* ob = out_h + (size_t)m * kStream;
    const float* pm = post + (size_t)m * kMhc;
    const float* cb = comb + (size_t)m * 16;
    const float pm0 = pm[0], pm1 = pm[1], pm2 = pm[2], pm3 = pm[3];
    const float c00 = cb[0], c01 = cb[4], c02 = cb[8],  c03 = cb[12];
    const float c10 = cb[1], c11 = cb[5], c12 = cb[9],  c13 = cb[13];
    const float c20 = cb[2], c21 = cb[6], c22 = cb[10], c23 = cb[14];
    const float c30 = cb[3], c31 = cb[7], c32 = cb[11], c33 = cb[15];
    const float np0 = next_pre_mix[m * kMhc + 0], np1 = next_pre_mix[m * kMhc + 1];
    const float np2 = next_pre_mix[m * kMhc + 2], np3 = next_pre_mix[m * kMhc + 3];
    __nv_bfloat16* tb = (opt_tap_15360 && opt_tap_slot >= 0)
        ? (opt_tap_15360 + (size_t)m * 15360 + (size_t)opt_tap_slot * kDim)
        : nullptr;

    const float4 xv  = __ldg(reinterpret_cast<const float4*>(xb + d0));
    const float4 av  = addend ? __ldg(reinterpret_cast<const float4*>(addend + (size_t)m * kDim + d0))
                              : make_float4(0.f, 0.f, 0.f, 0.f);
    float4 r0v, r1v, r2v, r3v;
    uint64_t ef_pol = 0ull;
    const bool do_l2ef = (use_l2ef != 0) && (M >= 256);
    if (do_l2ef) {
        asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(ef_pol));
        auto ld_ef = [&](const void* p) -> float4 {
            uint4 u;
            asm volatile("ld.global.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                         : "=r"(u.x), "=r"(u.y), "=r"(u.z), "=r"(u.w) : "l"(p), "l"(ef_pol));
            return make_float4(__uint_as_float(u.x), __uint_as_float(u.y),
                               __uint_as_float(u.z), __uint_as_float(u.w));
        };
        r0v = ld_ef(rb + 0 * kDim + d0);
        r1v = ld_ef(rb + 1 * kDim + d0);
        r2v = ld_ef(rb + 2 * kDim + d0);
        r3v = ld_ef(rb + 3 * kDim + d0);
    } else {
        r0v = __ldg(reinterpret_cast<const float4*>(rb + 0 * kDim + d0));
        r1v = __ldg(reinterpret_cast<const float4*>(rb + 1 * kDim + d0));
        r2v = __ldg(reinterpret_cast<const float4*>(rb + 2 * kDim + d0));
        r3v = __ldg(reinterpret_cast<const float4*>(rb + 3 * kDim + d0));
    }
    const __nv_bfloat162* x2  = reinterpret_cast<const __nv_bfloat162*>(&xv);
    const __nv_bfloat162* a2  = reinterpret_cast<const __nv_bfloat162*>(&av);
    const __nv_bfloat162* r02 = reinterpret_cast<const __nv_bfloat162*>(&r0v);
    const __nv_bfloat162* r12 = reinterpret_cast<const __nv_bfloat162*>(&r1v);
    const __nv_bfloat162* r22 = reinterpret_cast<const __nv_bfloat162*>(&r2v);
    const __nv_bfloat162* r32 = reinterpret_cast<const __nv_bfloat162*>(&r3v);

    float4 o0v, o1v, o2v, o3v, tapv;
    __nv_bfloat162* o02  = reinterpret_cast<__nv_bfloat162*>(&o0v);
    __nv_bfloat162* o12  = reinterpret_cast<__nv_bfloat162*>(&o1v);
    __nv_bfloat162* o22  = reinterpret_cast<__nv_bfloat162*>(&o2v);
    __nv_bfloat162* o32  = reinterpret_cast<__nv_bfloat162*>(&o3v);
    __nv_bfloat162* tap2 = reinterpret_cast<__nv_bfloat162*>(&tapv);

    float y[8];
    float sum_sq = 0.f;
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        float2 xf = __bfloat1622float2(x2[q]);
        if (addend) { const float2 af = __bfloat1622float2(a2[q]); xf.x += af.x; xf.y += af.y; }
        const float2 f0 = __bfloat1622float2(r02[q]);
        const float2 f1 = __bfloat1622float2(r12[q]);
        const float2 f2 = __bfloat1622float2(r22[q]);
        const float2 f3 = __bfloat1622float2(r32[q]);

        const __nv_bfloat162 b_h0 = __floats2bfloat162_rn(
            hc_post_value(pm0, xf.x, c00, c01, c02, c03, f0.x, f1.x, f2.x, f3.x),
            hc_post_value(pm0, xf.y, c00, c01, c02, c03, f0.y, f1.y, f2.y, f3.y));
        const __nv_bfloat162 b_h1 = __floats2bfloat162_rn(
            hc_post_value(pm1, xf.x, c10, c11, c12, c13, f0.x, f1.x, f2.x, f3.x),
            hc_post_value(pm1, xf.y, c10, c11, c12, c13, f0.y, f1.y, f2.y, f3.y));
        const __nv_bfloat162 b_h2 = __floats2bfloat162_rn(
            hc_post_value(pm2, xf.x, c20, c21, c22, c23, f0.x, f1.x, f2.x, f3.x),
            hc_post_value(pm2, xf.y, c20, c21, c22, c23, f0.y, f1.y, f2.y, f3.y));
        const __nv_bfloat162 b_h3 = __floats2bfloat162_rn(
            hc_post_value(pm3, xf.x, c30, c31, c32, c33, f0.x, f1.x, f2.x, f3.x),
            hc_post_value(pm3, xf.y, c30, c31, c32, c33, f0.y, f1.y, f2.y, f3.y));

        o02[q] = b_h0;
        o12[q] = b_h1;
        o22[q] = b_h2;
        o32[q] = b_h3;

        const float2 g0 = __bfloat1622float2(b_h0);
        const float2 g1 = __bfloat1622float2(b_h1);
        const float2 g2 = __bfloat1622float2(b_h2);
        const float2 g3 = __bfloat1622float2(b_h3);
        if (tb) {
            tap2[q] = __floats2bfloat162_rn(0.25f * (g0.x + g1.x + g2.x + g3.x),
                                            0.25f * (g0.y + g1.y + g2.y + g3.y));
        }
        const float vx = collapsed_bf16(hc_sum4(np0, np1, np2, np3, g0.x, g1.x, g2.x, g3.x));
        const float vy = collapsed_bf16(hc_sum4(np0, np1, np2, np3, g0.y, g1.y, g2.y, g3.y));
        y[2 * q + 0] = vx;
        y[2 * q + 1] = vy;
        sum_sq += vx * vx + vy * vy;
    }

    if (do_l2ef) {
        auto st_ef = [&](void* p, const float4& f) {
            asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;"
                         :: "l"(p), "r"(__float_as_uint(f.x)), "r"(__float_as_uint(f.y)),
                            "r"(__float_as_uint(f.z)), "r"(__float_as_uint(f.w)),
                            "l"(ef_pol) : "memory");
        };
        st_ef(ob + 0 * kDim + d0, o0v);
        st_ef(ob + 1 * kDim + d0, o1v);
        st_ef(ob + 2 * kDim + d0, o2v);
        st_ef(ob + 3 * kDim + d0, o3v);
    } else {
        *reinterpret_cast<float4*>(ob + 0 * kDim + d0) = o0v;
        *reinterpret_cast<float4*>(ob + 1 * kDim + d0) = o1v;
        *reinterpret_cast<float4*>(ob + 2 * kDim + d0) = o2v;
        *reinterpret_cast<float4*>(ob + 3 * kDim + d0) = o3v;
    }
    if (tb) *reinterpret_cast<float4*>(tb + d0) = tapv;

    float scale = 1.f;
    float4 wv_pre = make_float4(0.f, 0.f, 0.f, 0.f);
    if (next_rms_weight) {
        if constexpr (FastW51) {
            // Overlap next_rms_weight load with the single block reduction barrier
            // and eliminate the second __syncthreads() (every warp reduces sh[0..19]).
            wv_pre = __ldg(reinterpret_cast<const float4*>(next_rms_weight + d0));
        }
        __shared__ float sh[20];
        float v = sum_sq;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if ((tid & 31) == 0) sh[tid >> 5] = v;
        __syncthreads();
        if constexpr (FastW51) {
            const int lane = tid & 31;
            float t = (lane < 20) ? sh[lane] : 0.f;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) t += __shfl_down_sync(0xffffffffu, t, off);
            t = __shfl_sync(0xffffffffu, t, 0);
            scale = hc_inv_rms<kDim>(t);
        } else {
            if (tid < 32) {
                float t = (tid < 20) ? sh[tid] : 0.f;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) t += __shfl_down_sync(0xffffffffu, t, off);
                if (tid == 0) sh[0] = hc_inv_rms<kDim>(t);
            }
            __syncthreads();
            scale = sh[0];
        }
    }

    float4 nxv;
    __nv_bfloat162* nxb = reinterpret_cast<__nv_bfloat162*>(&nxv);
    if (next_rms_weight) {
        const float4 wv = FastW51 ? wv_pre : __ldg(reinterpret_cast<const float4*>(next_rms_weight + d0));
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float2 wf = __bfloat1622float2(wb[q]);
            nxb[q] = __floats2bfloat162_rn(y[2 * q + 0] * scale * wf.x, y[2 * q + 1] * scale * wf.y);
        }
    } else {
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            nxb[q] = __floats2bfloat162_rn(y[2 * q + 0] * scale, y[2 * q + 1] * scale);
        }
    }
    if constexpr (QuantMode != 2 && QuantMode != 7) {
        *reinterpret_cast<float4*>(out_next_x + (size_t)m * kDim + d0) = nxv;
    }
    if constexpr (QuantMode == 6 || QuantMode == 7) {
        // Wave 73-r24: 0-ULP fused MXFP8 + cuBLASLt 128x4 swizzled scale emit directly from
        // BF16 x_norm in registers (QuantMode=7 skips unused out_next_x write).
        constexpr int kNg = kDim / 32;  // 160
        constexpr int kNk4 = kNg / 4;   // 40
        float2 of[4];
        float mag = 0.f;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            of[q] = __bfloat1622float2(nxb[q]);
            mag = fmaxf(mag, fmaxf(fabsf(of[q].x), fabsf(of[q].y)));
        }
        const unsigned qmask = 0xfu << (tid & 28);
        mag = fmaxf(mag, __shfl_xor_sync(qmask, mag, 2, 4));
        mag = fmaxf(mag, __shfl_xor_sync(qmask, mag, 1, 4));
        const uint8_t ue = mhc_ue8m0_ceil(fmaxf(mag, 1e-4f), 1.f / 448.f);
        const float inv_s = 1.f / mhc_ue8m0_to_float(ue);
        uint16_t qq[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 z = make_float2(fminf(fmaxf(of[j].x * inv_s, -448.f), 448.f),
                                         fminf(fmaxf(of[j].y * inv_s, -448.f), 448.f));
            qq[j] = __nv_cvt_float2_to_fp8x2(z, __NV_SATFINITE, __NV_E4M3);
        }
        *reinterpret_cast<uint2*>(out_fp8 + (size_t)m * kDim + d0) = make_uint2(
            uint32_t(qq[0]) | (uint32_t(qq[1]) << 16),
            uint32_t(qq[2]) | (uint32_t(qq[3]) << 16));
        if ((tid & 3) == 0) {
            const int kb = tid >> 2;
            out_scale[(size_t)m * kNg + kb] = ue;
            const size_t lt_off = ((size_t)(m >> 7) * (size_t)kNk4 + (size_t)(kb >> 2)) * 512u
                                + (size_t)(m & 31) * 16u
                                + (size_t)((m >> 5) & 3) * 4u
                                + (size_t)(kb & 3);
            out_lt_scale[lt_off] = ue;
        }
    }
    if constexpr (QuantMode == 1 || QuantMode == 4) {
        // Fused quantization of the final BF16 x_l values while they are in
        // registers. Four consecutive threads cover one 32-element block.
        float v[8];
        float mag = 0.f;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float2 f = __bfloat1622float2(nxb[q]);
            v[2 * q + 0] = f.x;
            v[2 * q + 1] = f.y;
            mag = fmaxf(mag, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
        #pragma unroll
        for (int off = 1; off <= 2; off <<= 1)
            mag = fmaxf(mag, __shfl_xor_sync(0xffffffffu, mag, off));
        const uint8_t ue = mhc_ue8m0_ceil(fmaxf(mag, 1e-4f), 1.f / 448.f);
        const float inv_s = 1.f / mhc_ue8m0_to_float(ue);
        mhc_store_scales4(out_scale + (size_t)m * (kDim / 32), (uint32_t)ue, tid);
        uint8_t* qf = out_fp8 + (size_t)m * kDim + d0;
        uint16_t qq[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 z = make_float2(fminf(fmaxf(v[2 * j] * inv_s, -448.f), 448.f),
                                         fminf(fmaxf(v[2 * j + 1] * inv_s, -448.f), 448.f));
            qq[j] = __nv_cvt_float2_to_fp8x2(z, __NV_SATFINITE, __NV_E4M3);
        }
        *reinterpret_cast<uint2*>(qf) = make_uint2(
            uint32_t(qq[0]) | (uint32_t(qq[1]) << 16),
            uint32_t(qq[2]) | (uint32_t(qq[3]) << 16));
    }
    if constexpr (QuantMode == 2 || QuantMode == 5) {
        // Wave 21/27: emit MXFP4 (block-32 UE8M0 + E2M1) of x_norm directly,
        // bit-identical to v2_pf_dense::launch_quant_bf16_mxfp4 on the BF16
        // x_norm, skipping the BF16 x_l write/read round trip.
        float v[8];
        float mag = 0.f;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float2 f = __bfloat1622float2(nxb[q]);
            v[2 * q + 0] = f.x;
            v[2 * q + 1] = f.y;
            mag = fmaxf(mag, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
        #pragma unroll
        for (int off = 1; off <= 2; off <<= 1)
            mag = fmaxf(mag, __shfl_xor_sync(0xffffffffu, mag, off));
        const uint8_t ue = mhc_ue8m0_ceil(fmaxf(mag, 6.0f * ldexpf(1.0f, -126)), 1.f / 6.f);
        const float inv_s = 1.f / mhc_ue8m0_to_float(ue);
        mhc_store_scales4(out_mxs + (size_t)m * (kDim / 32), (uint32_t)ue, tid);
        uint32_t packed = 0;
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            packed |= mhc_e2m1x2_u8(v[2 * j] * inv_s, v[2 * j + 1] * inv_s) << (8 * j);
        *reinterpret_cast<uint32_t*>(out_mx4 + (size_t)m * (kDim / 2) + (d0 >> 1)) = packed;
    } else if constexpr (QuantMode == 3 || QuantMode == 4) {
        // Wave 24-B: emit MXFP4 straight into the packed 2768 B route row
        // (nibbles at +0, scales at +kDim/2) while x_l is in registers. Mode 4
        // also writes the MXFP8 activation needed by the shared expert.
        float v[8];
        float mag = 0.f;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float2 f = __bfloat1622float2(nxb[q]);
            v[2 * q + 0] = f.x;
            v[2 * q + 1] = f.y;
            mag = fmaxf(mag, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
        #pragma unroll
        for (int off = 1; off <= 2; off <<= 1)
            mag = fmaxf(mag, __shfl_xor_sync(0xffffffffu, mag, off));
        const uint8_t ue = mhc_ue8m0_ceil(fmaxf(mag, 6.0f * ldexpf(1.0f, -126)), 1.f / 6.f);
        const float inv_s = 1.f / mhc_ue8m0_to_float(ue);
        uint8_t* prow = out_mx4 + (size_t)m * (size_t)mx_pack_stride;
        mhc_store_scales4(prow + (kDim / 2), (uint32_t)ue, tid);
        uint32_t packed = 0;
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            packed |= mhc_e2m1x2_u8(v[2 * j] * inv_s, v[2 * j + 1] * inv_s) << (8 * j);
        *reinterpret_cast<uint32_t*>(prow + (d0 >> 1)) = packed;
    }
}

// Wave 55-A: 320-thread (10-warp) post_and_next_collapse for M <= 8.
// Halves the __syncthreads() reduction fan-in vs 640 threads, keeps exact
// 128-bit float4 loads/stores and optional fused block-32 FP8 output.
template<int QuantMode = 0>
__global__ __launch_bounds__(320)
void mhc_post_and_next_collapse_w55_kernel(const __nv_bfloat16* __restrict__ x,
                                           const __nv_bfloat16* __restrict__ residual,
                                           const float* __restrict__ post,
                                           const float* __restrict__ comb,
                                           __nv_bfloat16* __restrict__ out_h,
                                           const float* __restrict__ next_pre_mix,
                                           const __nv_bfloat16* __restrict__ next_rms_weight,
                                           __nv_bfloat16* __restrict__ out_next_x,
                                           __nv_bfloat16* __restrict__ opt_tap_15360,
                                           int opt_tap_slot, int M,
                                           const __nv_bfloat16* __restrict__ addend,
                                           uint8_t* __restrict__ out_fp8,
                                           uint8_t* __restrict__ out_scale) {
    constexpr int NT = 320, NW = 10, ITERS = 2; // 2 * 320 * 8 = 5120
    const int m = blockIdx.x, tid = threadIdx.x;
    if (m >= M) return;
    const __nv_bfloat16* xb = x + (size_t)m * kDim;
    const __nv_bfloat16* rb = residual + (size_t)m * kStream;
    __nv_bfloat16* ob = out_h + (size_t)m * kStream;
    const float* pm = post + (size_t)m * kMhc;
    const float* cb = comb + (size_t)m * 16;
    const float pm0 = pm[0], pm1 = pm[1], pm2 = pm[2], pm3 = pm[3];
    const float c00 = cb[0], c01 = cb[4], c02 = cb[8],  c03 = cb[12];
    const float c10 = cb[1], c11 = cb[5], c12 = cb[9],  c13 = cb[13];
    const float c20 = cb[2], c21 = cb[6], c22 = cb[10], c23 = cb[14];
    const float c30 = cb[3], c31 = cb[7], c32 = cb[11], c33 = cb[15];
    const float np0 = next_pre_mix[m * kMhc + 0], np1 = next_pre_mix[m * kMhc + 1];
    const float np2 = next_pre_mix[m * kMhc + 2], np3 = next_pre_mix[m * kMhc + 3];
    __nv_bfloat16* tb = (opt_tap_15360 && opt_tap_slot >= 0)
        ? (opt_tap_15360 + (size_t)m * 15360 + (size_t)opt_tap_slot * kDim)
        : nullptr;

    float y[ITERS * 8];
    float sum_sq = 0.f;
    #pragma unroll
    for (int it = 0; it < ITERS; ++it) {
        const int d0 = (it * NT + tid) << 3;
        const float4 xv  = __ldg(reinterpret_cast<const float4*>(xb + d0));
        const float4 av  = addend ? __ldg(reinterpret_cast<const float4*>(addend + (size_t)m * kDim + d0))
                                  : make_float4(0.f, 0.f, 0.f, 0.f);
        const float4 r0v = __ldg(reinterpret_cast<const float4*>(rb + 0 * kDim + d0));
        const float4 r1v = __ldg(reinterpret_cast<const float4*>(rb + 1 * kDim + d0));
        const float4 r2v = __ldg(reinterpret_cast<const float4*>(rb + 2 * kDim + d0));
        const float4 r3v = __ldg(reinterpret_cast<const float4*>(rb + 3 * kDim + d0));
        const __nv_bfloat162* x2  = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const __nv_bfloat162* a2  = reinterpret_cast<const __nv_bfloat162*>(&av);
        const __nv_bfloat162* r02 = reinterpret_cast<const __nv_bfloat162*>(&r0v);
        const __nv_bfloat162* r12 = reinterpret_cast<const __nv_bfloat162*>(&r1v);
        const __nv_bfloat162* r22 = reinterpret_cast<const __nv_bfloat162*>(&r2v);
        const __nv_bfloat162* r32 = reinterpret_cast<const __nv_bfloat162*>(&r3v);
        float4 o0v, o1v, o2v, o3v, tapv;
        __nv_bfloat162* o02  = reinterpret_cast<__nv_bfloat162*>(&o0v);
        __nv_bfloat162* o12  = reinterpret_cast<__nv_bfloat162*>(&o1v);
        __nv_bfloat162* o22  = reinterpret_cast<__nv_bfloat162*>(&o2v);
        __nv_bfloat162* o32  = reinterpret_cast<__nv_bfloat162*>(&o3v);
        __nv_bfloat162* tap2 = reinterpret_cast<__nv_bfloat162*>(&tapv);
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            float2 xf = __bfloat1622float2(x2[q]);
            if (addend) { const float2 af = __bfloat1622float2(a2[q]); xf.x += af.x; xf.y += af.y; }
            const float2 f0 = __bfloat1622float2(r02[q]);
            const float2 f1 = __bfloat1622float2(r12[q]);
            const float2 f2 = __bfloat1622float2(r22[q]);
            const float2 f3 = __bfloat1622float2(r32[q]);
            const __nv_bfloat162 b_h0 = __floats2bfloat162_rn(
                hc_post_value(pm0, xf.x, c00, c01, c02, c03, f0.x, f1.x, f2.x, f3.x),
                hc_post_value(pm0, xf.y, c00, c01, c02, c03, f0.y, f1.y, f2.y, f3.y));
            const __nv_bfloat162 b_h1 = __floats2bfloat162_rn(
                hc_post_value(pm1, xf.x, c10, c11, c12, c13, f0.x, f1.x, f2.x, f3.x),
                hc_post_value(pm1, xf.y, c10, c11, c12, c13, f0.y, f1.y, f2.y, f3.y));
            const __nv_bfloat162 b_h2 = __floats2bfloat162_rn(
                hc_post_value(pm2, xf.x, c20, c21, c22, c23, f0.x, f1.x, f2.x, f3.x),
                hc_post_value(pm2, xf.y, c20, c21, c22, c23, f0.y, f1.y, f2.y, f3.y));
            const __nv_bfloat162 b_h3 = __floats2bfloat162_rn(
                hc_post_value(pm3, xf.x, c30, c31, c32, c33, f0.x, f1.x, f2.x, f3.x),
                hc_post_value(pm3, xf.y, c30, c31, c32, c33, f0.y, f1.y, f2.y, f3.y));
            o02[q] = b_h0; o12[q] = b_h1; o22[q] = b_h2; o32[q] = b_h3;
            const float2 g0 = __bfloat1622float2(b_h0);
            const float2 g1 = __bfloat1622float2(b_h1);
            const float2 g2 = __bfloat1622float2(b_h2);
            const float2 g3 = __bfloat1622float2(b_h3);
            if (tb) {
                tap2[q] = __floats2bfloat162_rn(0.25f * (g0.x + g1.x + g2.x + g3.x),
                                                0.25f * (g0.y + g1.y + g2.y + g3.y));
            }
            const float vx = collapsed_bf16(hc_sum4(np0, np1, np2, np3, g0.x, g1.x, g2.x, g3.x));
            const float vy = collapsed_bf16(hc_sum4(np0, np1, np2, np3, g0.y, g1.y, g2.y, g3.y));
            y[it * 8 + 2 * q + 0] = vx;
            y[it * 8 + 2 * q + 1] = vy;
            sum_sq += vx * vx + vy * vy;
        }
        *reinterpret_cast<float4*>(ob + 0 * kDim + d0) = o0v;
        *reinterpret_cast<float4*>(ob + 1 * kDim + d0) = o1v;
        *reinterpret_cast<float4*>(ob + 2 * kDim + d0) = o2v;
        *reinterpret_cast<float4*>(ob + 3 * kDim + d0) = o3v;
        if (tb) *reinterpret_cast<float4*>(tb + d0) = tapv;
    }

    float scale = 1.f;
    if (next_rms_weight) {
        __shared__ float sh[NW];
        float v = sum_sq;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if ((tid & 31) == 0) sh[tid >> 5] = v;
        __syncthreads();
        const int lane = tid & 31;
        float t = (lane < NW) ? sh[lane] : 0.f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) t += __shfl_down_sync(0xffffffffu, t, off);
        scale = hc_inv_rms<kDim>(__shfl_sync(0xffffffffu, t, 0));
    }

    #pragma unroll
    for (int it = 0; it < ITERS; ++it) {
        const int d0 = (it * NT + tid) << 3;
        float4 nxv;
        __nv_bfloat162* nxb = reinterpret_cast<__nv_bfloat162*>(&nxv);
        if (next_rms_weight) {
            const float4 wv = __ldg(reinterpret_cast<const float4*>(next_rms_weight + d0));
            const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float2 wf = __bfloat1622float2(wb[q]);
                nxb[q] = __floats2bfloat162_rn(y[it * 8 + 2 * q + 0] * scale * wf.x,
                                               y[it * 8 + 2 * q + 1] * scale * wf.y);
            }
        } else {
            #pragma unroll
            for (int q = 0; q < 4; ++q)
                nxb[q] = __floats2bfloat162_rn(y[it * 8 + 2 * q + 0] * scale,
                                               y[it * 8 + 2 * q + 1] * scale);
        }
        *reinterpret_cast<float4*>(out_next_x + (size_t)m * kDim + d0) = nxv;
        if constexpr (QuantMode == 1) {
            float v[8];
            float mag = 0.f;
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float2 f = __bfloat1622float2(nxb[q]);
                v[2 * q + 0] = f.x;
                v[2 * q + 1] = f.y;
                mag = fmaxf(mag, fmaxf(fabsf(f.x), fabsf(f.y)));
            }
            #pragma unroll
            for (int off = 1; off <= 2; off <<= 1)
                mag = fmaxf(mag, __shfl_xor_sync(0xffffffffu, mag, off));
            const uint8_t ue = mhc_ue8m0_ceil(fmaxf(mag, 1e-4f), 1.f / 448.f);
            const float inv_s = 1.f / mhc_ue8m0_to_float(ue);
            mhc_store_scales4(out_scale + (size_t)m * (kDim / 32) + (it * NT >> 2), (uint32_t)ue, tid);
            uint16_t qq[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 z = make_float2(fminf(fmaxf(v[2 * j] * inv_s, -448.f), 448.f),
                                             fminf(fmaxf(v[2 * j + 1] * inv_s, -448.f), 448.f));
                qq[j] = __nv_cvt_float2_to_fp8x2(z, __NV_SATFINITE, __NV_E4M3);
            }
            *reinterpret_cast<uint2*>(out_fp8 + (size_t)m * kDim + d0) = make_uint2(
                uint32_t(qq[0]) | (uint32_t(qq[1]) << 16),
                uint32_t(qq[2]) | (uint32_t(qq[3]) << 16));
        }
    }
}

template<bool FastW51>
inline void launch_mhc_post_and_next_collapse_impl(const __nv_bfloat16* x, const __nv_bfloat16* residual,
                                                   const float* post, const float* comb, __nv_bfloat16* out_h,
                                                   const float* next_pre_mix, const __nv_bfloat16* next_rms_weight,
                                                   __nv_bfloat16* out_next_x,
                                                   __nv_bfloat16* opt_tap_15360, int opt_tap_slot,
                                                   int M, cudaStream_t s,
                                                   const __nv_bfloat16* addend,
                                                   uint8_t* out_fp8,
                                                   uint8_t* out_scale,
                                                   uint8_t* out_mx4,
                                                   uint8_t* out_mxs,
                                                   int mx_pack_stride,
                                                   uint8_t* out_lt_scale = nullptr,
                                                   bool skip_write_x = false) {
    if (M <= 0) return;
    const bool mx_pack = out_mx4 && !out_mxs && mx_pack_stride > 0;
    if (M <= 64 && !out_mx4 && !out_mxs && !out_lt_scale && w55_mhc_b1()) {
        if (out_fp8 && out_scale)
            mhc_post_and_next_collapse_w55_kernel<1><<<M, 320, 0, s>>>(
                x, residual, post, comb, out_h, next_pre_mix, next_rms_weight,
                out_next_x, opt_tap_15360, opt_tap_slot, M, addend, out_fp8, out_scale);
        else
            mhc_post_and_next_collapse_w55_kernel<0><<<M, 320, 0, s>>>(
                x, residual, post, comb, out_h, next_pre_mix, next_rms_weight,
                out_next_x, opt_tap_15360, opt_tap_slot, M, addend, out_fp8, out_scale);
        return;
    }
    static const int use_l2ef = [] {
        const char* v = std::getenv("DSV41_W72_MHC_L2EF");
        return (v && v[0] == '1' && !v[1]) ? 1 : 0;
    }();
    if (out_fp8 && out_scale && out_lt_scale && !out_mx4 && !out_mxs && M >= 256 && (M & 127) == 0) {
        if (skip_write_x)
            mhc_post_and_next_collapse_kernel<7, FastW51><<<M, 640, 0, s>>>(
                x, residual, post, comb, out_h, next_pre_mix, next_rms_weight,
                out_next_x, opt_tap_15360, opt_tap_slot, M, addend, out_fp8, out_scale,
                out_mx4, out_mxs, mx_pack_stride, use_l2ef, out_lt_scale);
        else
            mhc_post_and_next_collapse_kernel<6, FastW51><<<M, 640, 0, s>>>(
                x, residual, post, comb, out_h, next_pre_mix, next_rms_weight,
                out_next_x, opt_tap_15360, opt_tap_slot, M, addend, out_fp8, out_scale,
                out_mx4, out_mxs, mx_pack_stride, use_l2ef, out_lt_scale);
    } else if (out_fp8 && out_scale && mx_pack)
        mhc_post_and_next_collapse_kernel<4, FastW51><<<M, 640, 0, s>>>(
            x, residual, post, comb, out_h, next_pre_mix, next_rms_weight,
            out_next_x, opt_tap_15360, opt_tap_slot, M, addend, out_fp8, out_scale,
            out_mx4, out_mxs, mx_pack_stride, use_l2ef);
    else if (out_fp8 && out_scale)
        mhc_post_and_next_collapse_kernel<1, FastW51><<<M, 640, 0, s>>>(
            x, residual, post, comb, out_h, next_pre_mix, next_rms_weight,
            out_next_x, opt_tap_15360, opt_tap_slot, M, addend, out_fp8, out_scale,
            out_mx4, out_mxs, mx_pack_stride, use_l2ef);
    else if (mx_pack)
        mhc_post_and_next_collapse_kernel<3, FastW51><<<M, 640, 0, s>>>(
            x, residual, post, comb, out_h, next_pre_mix, next_rms_weight,
            out_next_x, opt_tap_15360, opt_tap_slot, M, addend, out_fp8, out_scale,
            out_mx4, out_mxs, mx_pack_stride, use_l2ef);
    else if (out_mx4 && out_mxs && out_next_x)
        mhc_post_and_next_collapse_kernel<5, FastW51><<<M, 640, 0, s>>>(
            x, residual, post, comb, out_h, next_pre_mix, next_rms_weight,
            out_next_x, opt_tap_15360, opt_tap_slot, M, addend, out_fp8, out_scale,
            out_mx4, out_mxs, mx_pack_stride, use_l2ef);
    else if (out_mx4 && out_mxs)
        mhc_post_and_next_collapse_kernel<2, FastW51><<<M, 640, 0, s>>>(
            x, residual, post, comb, out_h, next_pre_mix, next_rms_weight,
            out_next_x, opt_tap_15360, opt_tap_slot, M, addend, out_fp8, out_scale,
            out_mx4, out_mxs, mx_pack_stride, use_l2ef);
    else
        mhc_post_and_next_collapse_kernel<0, FastW51><<<M, 640, 0, s>>>(
            x, residual, post, comb, out_h, next_pre_mix, next_rms_weight,
            out_next_x, opt_tap_15360, opt_tap_slot, M, addend, out_fp8, out_scale,
            out_mx4, out_mxs, mx_pack_stride, use_l2ef);
}

inline void launch_mhc_post_and_next_collapse_w51(const __nv_bfloat16* x, const __nv_bfloat16* residual,
                                                  const float* post, const float* comb, __nv_bfloat16* out_h,
                                                  const float* next_pre_mix, const __nv_bfloat16* next_rms_weight,
                                                  __nv_bfloat16* out_next_x,
                                                  __nv_bfloat16* opt_tap_15360, int opt_tap_slot,
                                                  int M, cudaStream_t s,
                                                  const __nv_bfloat16* addend = nullptr,
                                                  uint8_t* out_fp8 = nullptr,
                                                  uint8_t* out_scale = nullptr,
                                                  uint8_t* out_mx4 = nullptr,
                                                  uint8_t* out_mxs = nullptr,
                                                  int mx_pack_stride = 0,
                                                  uint8_t* out_lt_scale = nullptr,
                                                  bool skip_write_x = false) {
    launch_mhc_post_and_next_collapse_impl<true>(
        x, residual, post, comb, out_h, next_pre_mix, next_rms_weight,
        out_next_x, opt_tap_15360, opt_tap_slot, M, s, addend, out_fp8, out_scale,
        out_mx4, out_mxs, mx_pack_stride, out_lt_scale, skip_write_x);
}

inline void launch_mhc_post_and_next_collapse(const __nv_bfloat16* x, const __nv_bfloat16* residual,
                                              const float* post, const float* comb, __nv_bfloat16* out_h,
                                              const float* next_pre_mix, const __nv_bfloat16* next_rms_weight,
                                              __nv_bfloat16* out_next_x,
                                              __nv_bfloat16* opt_tap_15360, int opt_tap_slot,
                                              int M, cudaStream_t s,
                                              const __nv_bfloat16* addend = nullptr,
                                              uint8_t* out_fp8 = nullptr,
                                              uint8_t* out_scale = nullptr,
                                              uint8_t* out_mx4 = nullptr,
                                              uint8_t* out_mxs = nullptr,
                                              int mx_pack_stride = 0,
                                              uint8_t* out_lt_scale = nullptr,
                                              bool skip_write_x = false) {
    if (M <= 0) return;
    if (w51_mhc_fast()) {
        launch_mhc_post_and_next_collapse_impl<true>(
            x, residual, post, comb, out_h, next_pre_mix, next_rms_weight,
            out_next_x, opt_tap_15360, opt_tap_slot, M, s, addend, out_fp8, out_scale,
            out_mx4, out_mxs, mx_pack_stride, out_lt_scale, skip_write_x);
    } else {
        launch_mhc_post_and_next_collapse_impl<false>(
            x, residual, post, comb, out_h, next_pre_mix, next_rms_weight,
            out_next_x, opt_tap_15360, opt_tap_slot, M, s, addend, out_fp8, out_scale,
            out_mx4, out_mxs, mx_pack_stride, out_lt_scale, skip_write_x);
    }
}

// P4 fused 1-pass mHC (RT=16 rows / CTA, 512 threads = 16 warps of 32 lanes).
// Each warp owns one row.  Compute phases write h_out and the BF16 y = collapse(h_out)
// exactly like mhc_post_and_next_collapse_kernel; the projection phases run the
// 24-mix / RMS coefficient projection over the h_out values already in shared
// memory, eliminating a full 160 MB read of h_out per sublayer.  Mix and RMS
// arithmetic order matches mhc_mixes_fused_kernel<16> lane-for-lane, so the
// next sublayer's coefficients are bit-identical (0 ULP).
constexpr int kPostCoeffsRT = 16;
constexpr int kPostCoeffsWPitch = 260; // floats; 256 cols + 16-byte aligned pad, 2 stream buffers
constexpr int kPostCoeffsOPitch = 264; // bf16 cols; 256 + 8 pad so 16-row reads avoid bank conflicts
constexpr int kPostCoeffsWBytes = 2 * 24 * kPostCoeffsWPitch * sizeof(float);
constexpr int kPostCoeffsOutBytes = 4 * kPostCoeffsRT * kPostCoeffsOPitch * sizeof(__nv_bfloat16);
constexpr int kPostCoeffsWsBytes = kPostCoeffsRT * 20 * sizeof(float);
constexpr int kPostCoeffsMixBytes = 4 * kPostCoeffsRT * 24 * sizeof(float);
constexpr int kPostCoeffsRmsBytes = 4 * kPostCoeffsRT * sizeof(float);
constexpr int kPostCoeffsSmem = kPostCoeffsWBytes + kPostCoeffsOutBytes + kPostCoeffsWsBytes +
                                kPostCoeffsMixBytes + kPostCoeffsRmsBytes;

__global__ __launch_bounds__(512, 1)
void mhc_post_and_next_coeffs_kernel(
        const __nv_bfloat16* __restrict__ x,
        const __nv_bfloat16* __restrict__ residual,
        const float* __restrict__ post,
        const float* __restrict__ comb,
        __nv_bfloat16* __restrict__ out_h,
        const float* __restrict__ next_pre_mix,
        const __nv_bfloat16* __restrict__ next_rms_weight,
        __nv_bfloat16* __restrict__ out_next_x,
        __nv_bfloat16* __restrict__ opt_tap_15360,
        int opt_tap_slot,
        const float* __restrict__ next_hc_fn,
        const float* __restrict__ next_hc_scale,
        const float* __restrict__ next_hc_base,
        float* __restrict__ out_next_pre,
        float* __restrict__ out_next_post,
        float* __restrict__ out_next_comb,
        int M,
        const __nv_bfloat16* __restrict__ addend,
        uint8_t* __restrict__ out_fp8,
        uint8_t* __restrict__ out_scale,
        uint8_t* __restrict__ out_mx4 = nullptr,
        uint8_t* __restrict__ out_mxs = nullptr) {
    constexpr int RT = kPostCoeffsRT;
    constexpr int kWPitch = kPostCoeffsWPitch;
    constexpr int kOPitch = kPostCoeffsOPitch;
    extern __shared__ __align__(16) unsigned char smem[];
    float* s_w = reinterpret_cast<float*>(smem); // [2 buffers][24 mixes][kWPitch]
    __nv_bfloat16* s_out = reinterpret_cast<__nv_bfloat16*>(smem + kPostCoeffsWBytes);
    float* s_ws = reinterpret_cast<float*>(smem + kPostCoeffsWBytes + kPostCoeffsOutBytes);
    float* s_mix = reinterpret_cast<float*>(smem + kPostCoeffsWBytes + kPostCoeffsOutBytes + kPostCoeffsWsBytes);
    float* s_rms = reinterpret_cast<float*>(smem + kPostCoeffsWBytes + kPostCoeffsOutBytes + kPostCoeffsWsBytes + kPostCoeffsMixBytes);

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int m0 = blockIdx.x * RT;
    const int m = m0 + warp;

    float pm0 = 0.f, pm1 = 0.f, pm2 = 0.f, pm3 = 0.f;
    float c00 = 0.f, c01 = 0.f, c02 = 0.f, c03 = 0.f;
    float c10 = 0.f, c11 = 0.f, c12 = 0.f, c13 = 0.f;
    float c20 = 0.f, c21 = 0.f, c22 = 0.f, c23 = 0.f;
    float c30 = 0.f, c31 = 0.f, c32 = 0.f, c33 = 0.f;
    float np0 = 0.f, np1 = 0.f, np2 = 0.f, np3 = 0.f;
    if (m < M) {
        const float* pm = post + (size_t)m * kMhc;
        const float* cb = comb + (size_t)m * 16;
        pm0 = pm[0]; pm1 = pm[1]; pm2 = pm[2]; pm3 = pm[3];
        c00 = cb[0]; c01 = cb[4]; c02 = cb[8];  c03 = cb[12];
        c10 = cb[1]; c11 = cb[5]; c12 = cb[9];  c13 = cb[13];
        c20 = cb[2]; c21 = cb[6]; c22 = cb[10]; c23 = cb[14];
        c30 = cb[3]; c31 = cb[7]; c32 = cb[11]; c33 = cb[15];
        np0 = next_pre_mix[m * kMhc + 0]; np1 = next_pre_mix[m * kMhc + 1];
        np2 = next_pre_mix[m * kMhc + 2]; np3 = next_pre_mix[m * kMhc + 3];
    }
    const __nv_bfloat16* xb = x + (size_t)m * kDim;
    const __nv_bfloat16* rb = residual + (size_t)m * kStream;
    __nv_bfloat16* ob = out_h + (size_t)m * kStream;
    __nv_bfloat16* tb = (opt_tap_15360 && opt_tap_slot >= 0)
        ? (opt_tap_15360 + (size_t)m * 15360 + (size_t)opt_tap_slot * kDim)
        : nullptr;
    const __nv_bfloat16* ab = addend ? (addend + (size_t)m * kDim) : nullptr;

    // Wave 65-B: scalarize acc/sq to eliminate 32B local stack under #pragma unroll 1.
    float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
    float sq0 = 0.f, sq1 = 0.f, sq2 = 0.f, sq3 = 0.f;
    const int sub = lane >> 4;
    const int l8 = lane & 15;
    const int clocal = sub * 128 + l8 * 8;
    // Projection/RMS thread mapping (384 = 16 rows x 24 mixes, 128 = 16 rows x 8 RMS lanes).
    // Each thread owns one exact sequential FMA chain (row, mix, split-stream), so the
    // arithmetic order matches mhc_mixes_fused_kernel<16> bit-for-bit while shared-memory
    // traffic per warp drops ~2.5x versus the warp-per-row layout.
    const int pj = tid >> 4;
    const int prl = tid & 15;
    const int rid = tid - 384;
    const int rms_rl = rid >> 3;
    const int rms_l8 = rid & 7;

    #pragma unroll 1
    for (int p = 0; p < 20; ++p) {
        // Issue cp.async prefetch of stream 0 weights for this 256-col pair.
        {
            float* w0base = s_w;
            for (int i = tid; i < 24 * 64; i += 512) {
                const int j = i >> 6;
                const int kf = i & 63;
                const float* src = next_hc_fn + (size_t)j * kStream + p * 256 + kf * 4;
                float* dst = w0base + j * kWPitch + kf * 4;
                const unsigned sdst = static_cast<unsigned>(__cvta_generic_to_shared(dst));
                asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" ::"r"(sdst), "l"(src) : "memory");
            }
            asm volatile("cp.async.commit_group;" ::: "memory");
        }
        const int col = p * 256 + clocal;
        uint4 r0v = make_uint4(0, 0, 0, 0), r1v = r0v, r2v = r0v, r3v = r0v;
        uint4 xv = r0v, av = r0v;
        if (m < M) {
            xv = __ldg(reinterpret_cast<const uint4*>(xb + col));
            if (ab) av = __ldg(reinterpret_cast<const uint4*>(ab + col));
            r0v = __ldg(reinterpret_cast<const uint4*>(rb + 0 * kDim + col));
            r1v = __ldg(reinterpret_cast<const uint4*>(rb + 1 * kDim + col));
            r2v = __ldg(reinterpret_cast<const uint4*>(rb + 2 * kDim + col));
            r3v = __ldg(reinterpret_cast<const uint4*>(rb + 3 * kDim + col));
        }
        const __nv_bfloat162* x2  = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const __nv_bfloat162* a2  = reinterpret_cast<const __nv_bfloat162*>(&av);
        const __nv_bfloat162* r02 = reinterpret_cast<const __nv_bfloat162*>(&r0v);
        const __nv_bfloat162* r12 = reinterpret_cast<const __nv_bfloat162*>(&r1v);
        const __nv_bfloat162* r22 = reinterpret_cast<const __nv_bfloat162*>(&r2v);
        const __nv_bfloat162* r32 = reinterpret_cast<const __nv_bfloat162*>(&r3v);
        float4 o0v, o1v, o2v, o3v, tapv, yv;
        __nv_bfloat162* o02  = reinterpret_cast<__nv_bfloat162*>(&o0v);
        __nv_bfloat162* o12  = reinterpret_cast<__nv_bfloat162*>(&o1v);
        __nv_bfloat162* o22  = reinterpret_cast<__nv_bfloat162*>(&o2v);
        __nv_bfloat162* o32  = reinterpret_cast<__nv_bfloat162*>(&o3v);
        __nv_bfloat162* tap2 = reinterpret_cast<__nv_bfloat162*>(&tapv);
        __nv_bfloat162* y2   = reinterpret_cast<__nv_bfloat162*>(&yv);
        float pair_sq = 0.f;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            float2 xf = __bfloat1622float2(x2[q]);
            if (ab) { const float2 af = __bfloat1622float2(a2[q]); xf.x += af.x; xf.y += af.y; }
            const float2 f0 = __bfloat1622float2(r02[q]);
            const float2 f1 = __bfloat1622float2(r12[q]);
            const float2 f2 = __bfloat1622float2(r22[q]);
            const float2 f3 = __bfloat1622float2(r32[q]);
            const __nv_bfloat162 b_h0 = __floats2bfloat162_rn(
                hc_post_value(pm0, xf.x, c00, c01, c02, c03, f0.x, f1.x, f2.x, f3.x),
                hc_post_value(pm0, xf.y, c00, c01, c02, c03, f0.y, f1.y, f2.y, f3.y));
            const __nv_bfloat162 b_h1 = __floats2bfloat162_rn(
                hc_post_value(pm1, xf.x, c10, c11, c12, c13, f0.x, f1.x, f2.x, f3.x),
                hc_post_value(pm1, xf.y, c10, c11, c12, c13, f0.y, f1.y, f2.y, f3.y));
            const __nv_bfloat162 b_h2 = __floats2bfloat162_rn(
                hc_post_value(pm2, xf.x, c20, c21, c22, c23, f0.x, f1.x, f2.x, f3.x),
                hc_post_value(pm2, xf.y, c20, c21, c22, c23, f0.y, f1.y, f2.y, f3.y));
            const __nv_bfloat162 b_h3 = __floats2bfloat162_rn(
                hc_post_value(pm3, xf.x, c30, c31, c32, c33, f0.x, f1.x, f2.x, f3.x),
                hc_post_value(pm3, xf.y, c30, c31, c32, c33, f0.y, f1.y, f2.y, f3.y));
            o02[q] = b_h0; o12[q] = b_h1; o22[q] = b_h2; o32[q] = b_h3;
            const float2 g0 = __bfloat1622float2(b_h0);
            const float2 g1 = __bfloat1622float2(b_h1);
            const float2 g2 = __bfloat1622float2(b_h2);
            const float2 g3 = __bfloat1622float2(b_h3);
            if (tb) {
                tap2[q] = __floats2bfloat162_rn(0.25f * (g0.x + g1.x + g2.x + g3.x),
                                                0.25f * (g0.y + g1.y + g2.y + g3.y));
            }
            const float vx = collapsed_bf16(hc_sum4(np0, np1, np2, np3, g0.x, g1.x, g2.x, g3.x));
            const float vy = collapsed_bf16(hc_sum4(np0, np1, np2, np3, g0.y, g1.y, g2.y, g3.y));
            y2[q] = __floats2bfloat162_rn(vx, vy);
            pair_sq += vx * vx + vy * vy;
        }
        if (m < M) {
            *reinterpret_cast<uint4*>(ob + 0 * kDim + col) = *reinterpret_cast<const uint4*>(&o0v);
            *reinterpret_cast<uint4*>(ob + 1 * kDim + col) = *reinterpret_cast<const uint4*>(&o1v);
            *reinterpret_cast<uint4*>(ob + 2 * kDim + col) = *reinterpret_cast<const uint4*>(&o2v);
            *reinterpret_cast<uint4*>(ob + 3 * kDim + col) = *reinterpret_cast<const uint4*>(&o3v);
            *reinterpret_cast<uint4*>(out_next_x + (size_t)m * kDim + col) =
                *reinterpret_cast<const uint4*>(&yv);
            if (tb) *reinterpret_cast<uint4*>(tb + col) = *reinterpret_cast<const uint4*>(&tapv);
            const int cbase = clocal;
            *reinterpret_cast<uint4*>(s_out + (size_t)(0 * RT + warp) * kOPitch + cbase) = *reinterpret_cast<const uint4*>(&o0v);
            *reinterpret_cast<uint4*>(s_out + (size_t)(1 * RT + warp) * kOPitch + cbase) = *reinterpret_cast<const uint4*>(&o1v);
            *reinterpret_cast<uint4*>(s_out + (size_t)(2 * RT + warp) * kOPitch + cbase) = *reinterpret_cast<const uint4*>(&o2v);
            *reinterpret_cast<uint4*>(s_out + (size_t)(3 * RT + warp) * kOPitch + cbase) = *reinterpret_cast<const uint4*>(&o3v);
        }
        // Original post_and_next_collapse 640-thread reduction tree: each lane
        // owns one original thread's 8 contiguous columns and shfl_down(16..1).
        {
            float v = pair_sq;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
            if (lane == 0) s_ws[warp * 20 + p] = v;
        }
        // Wait for the stream-0 weight prefetch issued before the compute phase,
        // and synchronize the s_out writes of this chunk pair.
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        #pragma unroll 1
        for (int c = 0; c < 4; ++c) {
            const float* wcur = s_w + (c & 1) * (24 * kWPitch);
            if (c < 3) {
                // Prefetch the next stream's weights for this 256-column pair
                // while the current stream's projection runs.
                const int cnext = c + 1;
                float* wnext = s_w + ((cnext & 1) * 24 * kWPitch);
                for (int i = tid; i < 24 * 64; i += 512) {
                    const int j = i >> 6;
                    const int kf = i & 63;
                    const float* src = next_hc_fn + (size_t)j * kStream +
                                       (size_t)cnext * kDim + p * 256 + kf * 4;
                    float* dst = wnext + j * kWPitch + kf * 4;
                    const unsigned sdst = static_cast<unsigned>(__cvta_generic_to_shared(dst));
                    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" ::"r"(sdst), "l"(src) : "memory");
                }
                asm volatile("cp.async.commit_group;" ::: "memory");
            }
            if (tid < 384) {
                if (m0 + prl < M) {
                    float a_cur = (c == 0) ? acc0 : (c == 1) ? acc1 : (c == 2) ? acc2 : acc3;
                    const uint4* sp = reinterpret_cast<const uint4*>(
                        s_out + (size_t)(c * RT + prl) * kOPitch);
                    const float* wrow = wcur + pj * kWPitch;
                    #pragma unroll 4
                    for (int k8 = 0; k8 < 32; ++k8) {
                        uint4 hv = sp[k8];
                        const __nv_bfloat162* hh = reinterpret_cast<const __nv_bfloat162*>(&hv);
                        float4 w0 = *reinterpret_cast<const float4*>(wrow + k8 * 8);
                        float4 w1 = *reinterpret_cast<const float4*>(wrow + k8 * 8 + 4);
                        float a[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
                        #pragma unroll
                        for (int u = 0; u < 4; ++u) {
                            const float2 hf = __bfloat1622float2(hh[u]);
                            a_cur = fmaf(hf.x, a[2 * u], a_cur);
                            a_cur = fmaf(hf.y, a[2 * u + 1], a_cur);
                        }
                    }
                    if (c == 0) acc0 = a_cur;
                    else if (c == 1) acc1 = a_cur;
                    else if (c == 2) acc2 = a_cur;
                    else acc3 = a_cur;
                }
            } else if (m0 + rms_rl < M) {
                float s_cur = (c == 0) ? sq0 : (c == 1) ? sq1 : (c == 2) ? sq2 : sq3;
                #pragma unroll
                for (int sub2 = 0; sub2 < 2; ++sub2) {
                    const uint4* sp = reinterpret_cast<const uint4*>(
                        s_out + (size_t)(c * RT + rms_rl) * kOPitch + sub2 * 128);
                    #pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        uint4 hv = sp[u * 8 + rms_l8];
                        const __nv_bfloat162* hh = reinterpret_cast<const __nv_bfloat162*>(&hv);
                        float l = 0.f;
                        #pragma unroll
                        for (int uu = 0; uu < 4; ++uu) {
                            const float2 f = __bfloat1622float2(hh[uu]);
                            l += f.x * f.x + f.y * f.y;
                        }
                        s_cur += l;
                    }
                }
                if (c == 0) sq0 = s_cur;
                else if (c == 1) sq1 = s_cur;
                else if (c == 2) sq2 = s_cur;
                else sq3 = s_cur;
            }
            if (c < 3) {
                asm volatile("cp.async.wait_group 0;" ::: "memory");
                __syncthreads();
            }
        }
        __syncthreads();
    }

    // Stash mix accumulators (tid<384: row=prl, mix=pj) and split RMS partials
    // (tid>=384: row=rms_rl) for Sinkhorn before the cross-warp barrier.
    if (tid < 384) {
        if (m0 + prl < M) {
            s_mix[(0 * RT + prl) * 24 + pj] = acc0;
            s_mix[(1 * RT + prl) * 24 + pj] = acc1;
            s_mix[(2 * RT + prl) * 24 + pj] = acc2;
            s_mix[(3 * RT + prl) * 24 + pj] = acc3;
        }
    } else {
        const float sqs[4] = {sq0, sq1, sq2, sq3};
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            float r = sqs[c];
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) r += __shfl_xor_sync(0xffffffffu, r, o);
            if (rms_l8 == 0 && m0 + rms_rl < M) s_rms[c * RT + rms_rl] = r;
        }
    }
    __syncthreads();
    if (m >= M) return;

    // Exact 20-warp reduction from mhc_post_and_next_collapse_kernel.
    float scale = 1.f;
    if (next_rms_weight) {
        float t = (lane < 20) ? s_ws[warp * 20 + lane] : 0.f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) t += __shfl_down_sync(0xffffffffu, t, off);
        const float total = __shfl_sync(0xffffffffu, t, 0);
        scale = hc_inv_rms<kDim>(total);
    }
    // Finish x_norm in place (out_next_x currently holds the exact BF16 y) and
    // optionally fuse the next sublayer's FP8 quantization while x_norm is live.
    if (next_rms_weight || out_fp8 || out_mx4) {
        __threadfence_block();
        __syncwarp();
        for (int i = lane; i < kDim / 8; i += 32) {
            uint4 yb = *reinterpret_cast<const uint4*>(out_next_x + (size_t)m * kDim + i * 8);
            uint4 ov = yb;
            if (next_rms_weight) {
                const uint4 wb = __ldg(reinterpret_cast<const uint4*>(next_rms_weight + i * 8));
                const __nv_bfloat162* yh = reinterpret_cast<const __nv_bfloat162*>(&yb);
                const __nv_bfloat162* wh = reinterpret_cast<const __nv_bfloat162*>(&wb);
                __nv_bfloat162* oh = reinterpret_cast<__nv_bfloat162*>(&ov);
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float2 yf = __bfloat1622float2(yh[q]);
                    const float2 wf = __bfloat1622float2(wh[q]);
                    oh[q] = __floats2bfloat162_rn(yf.x * scale * wf.x, yf.y * scale * wf.y);
                }
                // MXFP4-only producers skip the BF16 x_norm write (consumer
                // reads the packed MXFP4 rows instead).
                if (!(out_mx4 && !out_fp8))
                    *reinterpret_cast<uint4*>(out_next_x + (size_t)m * kDim + i * 8) = ov;
            }
            if (out_fp8) {
                float v[8];
                float mag = 0.f;
                const __nv_bfloat162* fh = reinterpret_cast<const __nv_bfloat162*>(&ov);
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float2 f = __bfloat1622float2(fh[q]);
                    v[2 * q + 0] = f.x;
                    v[2 * q + 1] = f.y;
                    mag = fmaxf(mag, fmaxf(fabsf(f.x), fabsf(f.y)));
                }
                #pragma unroll
                for (int off = 1; off <= 2; off <<= 1)
                    mag = fmaxf(mag, __shfl_xor_sync(0xffffffffu, mag, off));
                const uint8_t ue = mhc_ue8m0_ceil(fmaxf(mag, 1e-4f), 1.f / 448.f);
                const float inv_s = 1.f / mhc_ue8m0_to_float(ue);
                if ((lane & 3) == 0) out_scale[(size_t)m * (kDim / 32) + (i >> 2)] = ue;
                const uint16_t t0 = __nv_cvt_float2_to_fp8x2(
                    make_float2(fminf(fmaxf(v[0] * inv_s, -448.f), 448.f),
                                fminf(fmaxf(v[1] * inv_s, -448.f), 448.f)),
                    __NV_SATFINITE, __NV_E4M3);
                const uint16_t t1 = __nv_cvt_float2_to_fp8x2(
                    make_float2(fminf(fmaxf(v[2] * inv_s, -448.f), 448.f),
                                fminf(fmaxf(v[3] * inv_s, -448.f), 448.f)),
                    __NV_SATFINITE, __NV_E4M3);
                const uint16_t t2 = __nv_cvt_float2_to_fp8x2(
                    make_float2(fminf(fmaxf(v[4] * inv_s, -448.f), 448.f),
                                fminf(fmaxf(v[5] * inv_s, -448.f), 448.f)),
                    __NV_SATFINITE, __NV_E4M3);
                const uint16_t t3 = __nv_cvt_float2_to_fp8x2(
                    make_float2(fminf(fmaxf(v[6] * inv_s, -448.f), 448.f),
                                fminf(fmaxf(v[7] * inv_s, -448.f), 448.f)),
                    __NV_SATFINITE, __NV_E4M3);
                *reinterpret_cast<uint2*>(out_fp8 + (size_t)m * kDim + i * 8) =
                    make_uint2(uint32_t(t0) | (uint32_t(t1) << 16),
                               uint32_t(t2) | (uint32_t(t3) << 16));
            }
            if (out_mx4) {
                float v[8];
                float mag = 0.f;
                const __nv_bfloat162* fh = reinterpret_cast<const __nv_bfloat162*>(&ov);
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float2 f = __bfloat1622float2(fh[q]);
                    v[2 * q + 0] = f.x;
                    v[2 * q + 1] = f.y;
                    mag = fmaxf(mag, fmaxf(fabsf(f.x), fabsf(f.y)));
                }
                #pragma unroll
                for (int off = 1; off <= 2; off <<= 1)
                    mag = fmaxf(mag, __shfl_xor_sync(0xffffffffu, mag, off));
                const uint8_t ue = mhc_ue8m0_ceil(fmaxf(mag, 6.0f * ldexpf(1.0f, -126)), 1.f / 6.f);
                const float inv_s = 1.f / mhc_ue8m0_to_float(ue);
                if ((lane & 3) == 0) out_mxs[(size_t)m * (kDim / 32) + (i >> 2)] = ue;
                uint32_t packed = 0;
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    packed |= mhc_e2m1x2_u8(v[2 * j] * inv_s, v[2 * j + 1] * inv_s) << (8 * j);
                *reinterpret_cast<uint32_t*>(out_mx4 + (size_t)m * (kDim / 2) + i * 4) = packed;
            }
        }
    }
    // Sinkhorn identical to hc_sinkhorn_warp with split_k=4.
    float v = 0.f, r = 0.f;
    if (lane == 0) {
        float sqsum = 0.f;
        #pragma unroll
        for (int c = 0; c < 4; ++c) sqsum = __fadd_rn(sqsum, s_rms[c * RT + warp]);
        r = hc_inv_rms<kStream>(sqsum);
    }
    r = __shfl_sync(0xffffffffu, r, 0);
    if (lane < kMix) {
        #pragma unroll
        for (int c = 0; c < 4; ++c) v = __fadd_rn(v, s_mix[(c * RT + warp) * 24 + lane]);
        v = __fmul_rn(v, r);
    }
    constexpr float eps = 1e-6f;
    const int idx = 8 + (lane & 15);
    const float matrix = __shfl_sync(0xffffffffu, v, idx);
    if (lane < kMhc) {
        const float a = __fmaf_rn(v, next_hc_scale[0], next_hc_base[lane]);
        out_next_pre[(size_t)m * kMhc + lane] = __fadd_rn(hc_sigmoid(a), eps);
    } else if (lane < 2 * kMhc) {
        const float p = __fmaf_rn(v, next_hc_scale[1], next_hc_base[lane]);
        out_next_post[(size_t)m * kMhc + lane - kMhc] = __fmul_rn(2.f, hc_sigmoid(p));
    }
    float c = __fmaf_rn(matrix, next_hc_scale[2], next_hc_base[idx]);
    float hi = fmaxf(c, __shfl_xor_sync(0xffffffffu, c, 2));
    hi = fmaxf(hi, __shfl_xor_sync(0xffffffffu, hi, 1));
    c = __nv_expf(__fsub_rn(c, hi));
    c = __fadd_rn(__fdiv_rn(c, hc_sum_axis<1>(c)), eps);
    c = __fdiv_rn(c, __fadd_rn(hc_sum_axis<4>(c), eps));
    #pragma unroll 1
    for (int it = 1; it < 20; ++it) {
        c = __fdiv_rn(c, __fadd_rn(hc_sum_axis<1>(c), eps));
        c = __fdiv_rn(c, __fadd_rn(hc_sum_axis<4>(c), eps));
    }
    if (lane < 16) out_next_comb[(size_t)m * 16 + lane] = c;
}

inline void launch_mhc_post_and_next_coeffs(
        const __nv_bfloat16* x, const __nv_bfloat16* residual,
        const float* post, const float* comb, __nv_bfloat16* out_h,
        const float* next_pre_mix, const __nv_bfloat16* next_rms_weight,
        __nv_bfloat16* out_next_x, __nv_bfloat16* opt_tap_15360, int opt_tap_slot,
        const float* next_hc_fn, const float* next_hc_scale, const float* next_hc_base,
        float* out_next_pre, float* out_next_post, float* out_next_comb,
        int M, cudaStream_t s, const __nv_bfloat16* addend = nullptr,
        uint8_t* out_fp8 = nullptr, uint8_t* out_scale = nullptr,
        uint8_t* out_mx4 = nullptr, uint8_t* out_mxs = nullptr) {
    if (M <= 0) return;
    static bool attr_set = false;
    if (!attr_set) {
        cudaFuncSetAttribute(mhc_post_and_next_coeffs_kernel,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, kPostCoeffsSmem);
        attr_set = true;
    }
    const int blocks = (M + kPostCoeffsRT - 1) / kPostCoeffsRT;
    mhc_post_and_next_coeffs_kernel<<<blocks, 512, kPostCoeffsSmem, s>>>(
        x, residual, post, comb, out_h, next_pre_mix, next_rms_weight,
        out_next_x, opt_tap_15360, opt_tap_slot,
        next_hc_fn, next_hc_scale, next_hc_base,
        out_next_pre, out_next_post, out_next_comb, M, addend, out_fp8, out_scale,
        out_mx4, out_mxs);
}

__global__ void extract_dspark_tap_kernel(const __nv_bfloat16* __restrict__ h_stream, __nv_bfloat16* __restrict__ tap, int slot, int M) {
    const int m = blockIdx.x, tid = threadIdx.x;
    if (m >= M) return;
    const __nv_bfloat16* hb = h_stream + (size_t)m * kStream;
    __nv_bfloat16* tb = tap + (size_t)m * 15360 + (size_t)slot * kDim;
    for (int d = tid; d < kDim; d += 256) {
        tb[d] = __float2bfloat16(0.25f * (__bfloat162float(hb[d]) + __bfloat162float(hb[kDim + d]) +
                                          __bfloat162float(hb[2 * kDim + d]) + __bfloat162float(hb[3 * kDim + d])));
    }
}
inline void launch_extract_dspark_tap(const __nv_bfloat16* h_stream, __nv_bfloat16* tap_15360, int slot_0_to_2, int M, cudaStream_t s) {
    if (M > 0) extract_dspark_tap_kernel<<<M, 256, 0, s>>>(h_stream, tap_15360, slot_0_to_2, M);
}
} // namespace aldrise_dsv41::mhc_detail
