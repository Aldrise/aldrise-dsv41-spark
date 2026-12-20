#pragma once
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cstdlib>
#include <type_traits>
#include "v2_rank_map.cuh"

namespace sp64 {
using B = __nv_bfloat16;
constexpr int heads=64, dim=512, window=128, top=512, rotary=64;

// Default is a byte per [row,head,block]. Lt's block-scaled GEMM instead
// expects 128 x 4 scale tiles with interleaved 32-row panels, per group.
__host__ __device__ inline int lt_scale(int row, int b, int k) {
    return ((row/128)*(k/128)+b/4)*512+(row%32)*16+((row/32)%4)*4+b%4;
}
namespace detail {
__device__ __forceinline__ unsigned smaddr(const void* p) {
    return unsigned(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void copy16(unsigned s, const B* p) {
    asm volatile("cp.async.cg.shared.global [%0],[%1],16;"::"r"(s),"l"(p):"memory");
}
__device__ __forceinline__ void commit() {
    asm volatile("cp.async.commit_group;":::"memory");
}
__device__ __forceinline__ void wait() {
    asm volatile("cp.async.wait_group 0;":::"memory");
}
__device__ __forceinline__ void mma(float *z, const uint4& a, unsigned b, unsigned c) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                 : "+f"(z[0]),"+f"(z[1]),"+f"(z[2]),"+f"(z[3])
                 : "r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(b),"r"(c));
}
template<bool Trans>
__device__ __forceinline__ uint4 matrix(unsigned s) {
    uint4 v;
    if constexpr(Trans)
        asm("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3},[%4];"
            :"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"r"(s):"memory");
    else
        asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
            :"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"r"(s):"memory");
    return v;
}
__device__ __forceinline__ unsigned pack(float a, float b) {
    unsigned r;
    asm("cvt.rn.bf16x2.f32 %0,%1,%2;":"=r"(r):"f"(b),"f"(a));
    return r;
}
__device__ __forceinline__ float2 unpack(unsigned r) {
    return make_float2(__uint_as_float(r<<16),__uint_as_float(r&0xffff0000u));
}
__device__ __forceinline__ unsigned rotate(unsigned v,float2 cs) {
    float2 a=unpack(v);
    return pack(a.x*cs.x-a.y*cs.y,a.y*cs.x+a.x*cs.y);
}
__device__ __forceinline__ unsigned cvt_e2m1x4(float a0,float a1,float b0,float b1,
                                                    float c0,float c1,float d0,float d1) {
    unsigned r;
    asm("{\n\t.reg .b8 t0,t1,t2,t3;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 t0, %1, %2;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 t1, %3, %4;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 t2, %5, %6;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 t3, %7, %8;\n\t"
        "mov.b32 %0, {t0,t1,t2,t3};\n\t}"
        : "=r"(r) : "f"(a0),"f"(a1),"f"(b0),"f"(b1),
                   "f"(c0),"f"(c1),"f"(d0),"f"(d1));
    return r;
}
__device__ __forceinline__ int swizzle(int key,int chunk) {
    return (key*64+(chunk^(key&7)))*16;
}

struct alignas(16) Shared {
    alignas(16) unsigned char kv[4][16384];
    const B* ptr[640];
    unsigned mask[20];
    float4 score[2][8][32];
    uint2 prob[2][8][32];
    float alpha[2][8][8], norm[8][8];
};
static constexpr float log2e=1.442695040889f;

template<bool LtLayout, bool MaskedSkip=false, bool Mxfp4Out=false, bool TrimTail=false>
__global__ __launch_bounds__(256,1)
void attn(const B* __restrict__ query, const B* __restrict__ win, const B* __restrict__ cache,
          const int* __restrict__ indices, const float* __restrict__ sink, const float* __restrict__ freq,
          int rows, aldrise_dsv41::V2RowPos rp, uint8_t* __restrict__ out, uint8_t* __restrict__ scales,
          int win_lo) {
    extern __shared__ __align__(128) unsigned char raw[];
    Shared& s=*reinterpret_cast<Shared*>(raw);
    int r=blockIdx.x, pos=rp.pos(r), tid=threadIdx.x;
    int w=tid/32, lane=tid%32, g=w/2, half=w%2, a=lane/4, b=lane%4;
    unsigned base=smaddr(raw);
    const float2* cs=reinterpret_cast<const float2*>(freq+size_t(pos)*rotary);
    // Bootstrap Q through the same swizzle as K. Each warp keeps a 16x256 panel.
    #pragma unroll
    for(int j=0;j<16;j++){
        int h=tid/64+4*j, chunk=tid%64;
        copy16(base+swizzle(h,chunk),query+(size_t(r)*64+h)*512+chunk*8);
    }
    commit();
    if(tid<128){
        int i=pos-127+tid;
        int p=max(0,i)-win_lo;
        s.ptr[tid]=win+size_t(p<0?0:p)*512;
        unsigned mask=__ballot_sync(~0u,i>=0);
        if(!lane) s.mask[w]=mask;
    }
    const bool has_ids=indices!=nullptr;
    #pragma unroll
    for(int j=0;j<512;j+=256){
        int k=has_ids?indices[size_t(r)*512+j+tid]:-1;
        s.ptr[128+j+tid]=k<0?win:cache+size_t(k)*512;
        unsigned mask=__ballot_sync(~0u,k>=0);
        if(!lane) s.mask[4+j/32+w]=mask;
    }
    wait();
    __syncthreads();
    const unsigned ld=base+swizzle(lane%16,half*32+lane/16);
    const unsigned ldK=base+swizzle(lane%8+lane/16*8,half*32+lane/8%2);
    uint4 q[16];
    #pragma unroll
    for(int j=0;j<16;j++) q[j]=matrix<false>(((ld^(j%4*32))+g*16384+j/4*128));
    __syncthreads();
    unsigned goff[4];
    #pragma unroll
    for(int j=0;j<4;j++) goff[j]=swizzle(tid/64+j*4,tid%64);
    auto gather=[&](int t){
        unsigned dst=base+(t%4)*16384;
        #pragma unroll
        for(int j=0;j<4;j++){
            int key=tid/64+j*4, chunk=tid%64;
            copy16(dst+goff[j],s.ptr[t*16+key]+chunk*8);
        }
        commit();
    };
    // Warm L2 for a future CTA while the present query is resident.
    if(r+32<rows){
        #pragma unroll
        for(int j=0;j<2;j++){
            const B* p=query+size_t(r+32)*32768+64*(tid+j*256);
            asm volatile("prefetch.global.L2 [%0];"::"l"(p));
        }
    }
    gather(0);
    gather(1);
    if(half){
        #pragma unroll
        for(int j=12;j<16;j++){
            float2 c0=cs[(j-12)*8+b], c1=cs[(j-12)*8+b+4];
            uint4& v=q[j];
            v.x=rotate(v.x,c0); v.y=rotate(v.y,c0);
            v.z=rotate(v.z,c1); v.w=rotate(v.w,c1);
        }
    }
    float acc[32][4]={};
    // Running maximum (V1 p16 fused convention) keeps the BF16 probability
    // mantissa alignment identical to V1 across tiles.
    float mx=-1.e30f, sum=0;
    auto pv=[&](int t){
        int slot=t&1;
        uint2 p0=s.prob[slot][g*2][lane], p1=s.prob[slot][g*2+1][lane];
        uint4 p=make_uint4(p0.x,p1.x,p0.y,p1.y);
        float f0=s.alpha[slot][g*2][a], f1=s.alpha[slot][g*2+1][a];
        if(__any_sync(~0u,f0!=1.f || f1!=1.f)){
            #pragma unroll
            for(int j=0;j<32;j++){
                acc[j][0]*=f0; acc[j][1]*=f0;
                acc[j][2]*=f1; acc[j][3]*=f1;
            }
        }
        #pragma unroll
        for(int j0=0;j0<16;j0+=4){
            uint4 vs[4];
            #pragma unroll
            for(int u=0;u<4;u++){
                int j=j0+u;
                vs[u]=matrix<true>(((ld^(j%4*32))+(t&3)*16384+j/4*128));
            }
            #pragma unroll
            for(int u=0;u<4;u++){
                int j=j0+u;
                uint4 v=vs[u];
                mma(acc[j*2],p,v.x,v.y);
                mma(acc[j*2+1],p,v.z,v.w);
            }
        }
    };
    wait();
    __syncthreads();
    // At barrier t: partial dots for t, P for t-1 and KV for t+1
    // become visible together. The last read of KV[t-2] is complete.
    // With no compressed IDs (compress_ratio==0 layers) all 512 compressed
    // slots are masked; only the first 8 window tiles can contribute.
    int T=(MaskedSkip && !has_ids)?8:40;
    if constexpr (TrimTail) {
        // The ballot masks are already complete and CTA-visible. Only drop
        // whole trailing pairs of tiles. Retain one fully masked pair for
        // the original zero-product and signed-zero behavior. Never move
        // a live key or alter the two-stage pipeline drain.
        if (has_ids) {
            int end = 20;
            while (end > 4 && s.mask[end - 1] == 0u) --end;
            T = min(40, 2 * (end + 1));
        }
    }
    #pragma unroll 2
    for(int t=0;t<T;t++){
        int slot=t&1;
        float z[2][4]={};
        #pragma unroll
        for(int j0=0;j0<16;j0+=4){
            uint4 ks[4];
            #pragma unroll
            for(int u=0;u<4;u++){
                int j=j0+u;
                ks[u]=matrix<false>(((ldK^(j%4*32))+(t&3)*16384+j/4*128));
            }
            #pragma unroll
            for(int u=0;u<4;u++){
                int j=j0+u;
                uint4 k=ks[u];
                mma(z[0],q[j],k.x,k.y);
                mma(z[1],q[j],k.z,k.w);
            }
        }
        // Each warp hands eight heads to its partner, keeping the other eight.
        float4 lo=make_float4(z[0][0],z[0][1],z[1][0],z[1][1]);
        float4 hi=make_float4(z[0][2],z[0][3],z[1][2],z[1][3]);
        s.score[slot][w][lane]=half?lo:hi;
        float4 own=half?hi:lo;
        wait();
        __syncthreads();
        if(t+2<T) gather(t+2);
        if(t) pv(t-1);
        float4 v=s.score[slot][w^1][lane];
        float sc[4]={v.x+own.x,v.y+own.y,v.z+own.z,v.w+own.w};
        unsigned valid=s.mask[t/2]>>((t&1)*16+2*b);
        #pragma unroll
        for(int i=0;i<4;i++)
            sc[i]=(valid&(1u<<((i/2)*8+i%2)))?sc[i]*(log2e*0.044194173824f):-CUDART_INF_F;
        float m=fmaxf(fmaxf(sc[0],sc[1]),fmaxf(sc[2],sc[3]));
        m=fmaxf(m,__shfl_xor_sync(~0u,m,2));
        m=fmaxf(m,__shfl_xor_sync(~0u,m,1));
        // Exact running-max softmax on BF16 sp64 (L0/L1/L36..L39 & pure lossless).
        float prev=mx;
        mx=fmaxf(mx,m);
        float f=exp2f(prev-mx);
        #pragma unroll
        for(int i=0;i<4;i++) sc[i]=exp2f(sc[i]-mx);
        sum=sum*f+((sc[0]+sc[1])+(sc[2]+sc[3]));
        s.prob[slot][w][lane]=make_uint2(pack(sc[0],sc[1]),pack(sc[2],sc[3]));
        if(!b) s.alpha[slot][w][a]=f;
    }
    sum+=__shfl_xor_sync(~0u,sum,2);
    sum+=__shfl_xor_sync(~0u,sum,1);
    if(!b) s.norm[w][a]=1.f/(sum+exp2f(sink[w*8+a]*log2e-mx));
    __syncthreads();
    pv(T-1);
    __syncthreads();
    if constexpr(Mxfp4Out){
        // Direct sp64 -> MXFP4 epilogue: packed E2M1 nibbles [rows,64,256 B]
        // and row-major UE8M0 scales [rows,64,16 B] (grouped wo_a input layout).
        uint8_t *tmpb=raw+w*2048;
        uint8_t *sf=raw+32768+w*128;
        #pragma unroll
        for(int h=0;h<2;h++){
            float inv=s.norm[2*g+h][a];
            #pragma unroll
            for(int j=0;j<8;j++){
                float2 x[4];
                float am=0.f;
                #pragma unroll
                for(int i=0;i<4;i++){
                    float *v=acc[j*4+i]+2*h;
                    unsigned y=pack(v[0]*inv,v[1]*inv);
                    if(j>=6 && half){
                        float2 c=cs[(j-6)*16+i*4+b];
                        y=rotate(y,make_float2(c.x,-c.y));
                    }
                    x[i]=unpack(y);
                    am=fmaxf(am,fmaxf(fabsf(x[i].x),fabsf(x[i].y)));
                }
                am=fmaxf(am,__shfl_xor_sync(0xffffffffu,am,1));
                am=fmaxf(am,__shfl_xor_sync(0xffffffffu,am,2));
                unsigned sb=__float_as_uint(fmaxf(am,7.052966e-38f)*(1.f/6.f));
                int e=int((sb>>23)&0xffu)+((sb&0x7fffffu)!=0u);
                if(e>254) e=254;
                float mul=__uint_as_float((254u-unsigned(e))<<23);
                // cvt.rn.satfinite.e2m1x2 places its second source in the low nibble.
                unsigned pb=cvt_e2m1x4(x[0].y*mul,x[0].x*mul,x[1].y*mul,x[1].x*mul,
                                       x[2].y*mul,x[2].x*mul,x[3].y*mul,x[3].x*mul);
                int bl=lane&~3;
                unsigned v0=__shfl_sync(0xffffffffu,pb,bl);
                unsigned v1=__shfl_sync(0xffffffffu,pb,bl+1);
                unsigned v2=__shfl_sync(0xffffffffu,pb,bl+2);
                unsigned v3=__shfl_sync(0xffffffffu,pb,bl+3);
                unsigned sh=unsigned(b)*8;
                unsigned word=((v0>>sh)&0xffu)|(((v1>>sh)&0xffu)<<8)|
                              (((v2>>sh)&0xffu)<<16)|(((v3>>sh)&0xffu)<<24);
                int row=h*8+a;
                reinterpret_cast<unsigned*>(tmpb)[row*32+(j^(row&7))*4+b]=word;
                if(!b) sf[row*8+j]=(uint8_t)e;
            }
        }
        __syncwarp();
        unsigned long long policy;
        asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;":"=l"(policy));
        #pragma unroll
        for(int j=0;j<4;j++){
            int row=lane/8+j*4;
            int c=lane%8;
            int head=g*16+row;
            uint4 v=*reinterpret_cast<const uint4*>(tmpb+row*128+(c^(row&7))*16);
            uint8_t *p=out+(size_t)r*16384+(size_t)head*256+half*128+c*16;
            asm volatile("st.global.L2::cache_hint.v4.u32 [%0],{%1,%2,%3,%4},%5;"
                         ::"l"(p),"r"(v.x),"r"(v.y),"r"(v.z),"r"(v.w),"l"(policy):"memory");
        }
        int hs=lane/2, c=(lane%2)*4+half*8;
        int head=g*16+hs;
        *reinterpret_cast<unsigned*>(scales+(size_t)r*1024+head*16+c)=
            reinterpret_cast<unsigned*>(sf)[lane];
    } else {
    // Warp-private scratch reorders the MMA columns into 16-byte stores.
    uint16_t *tmp=reinterpret_cast<uint16_t*>(raw)+w*2048;
    uint8_t *sf=raw+32768+w*128;
    #pragma unroll
    for(int h=0;h<2;h++){
        float inv=s.norm[2*g+h][a];
        #pragma unroll
        for(int j=0;j<8;j++){
            float2 x[4];
            float am=1.e-4f;
            #pragma unroll
            for(int i=0;i<4;i++){
                float *v=acc[j*4+i]+2*h;
                unsigned y=pack(v[0]*inv,v[1]*inv);
                if(j>=6 && half){
                    float2 c=cs[(j-6)*16+i*4+b];
                    y=rotate(y,make_float2(c.x,-c.y));
                }
                x[i]=unpack(y);
                am=fmaxf(am,fmaxf(fabsf(x[i].x),fabsf(x[i].y)));
            }
            am=fmaxf(am,__shfl_xor_sync(~0u,am,1));
            am=fmaxf(am,__shfl_xor_sync(~0u,am,2));
            unsigned e=(__float_as_uint(am*(1.f/448.f))+0x7fffffu)>>23;
            if(!b) sf[(h*8+a)*8+j]=e;
            float mul=__uint_as_float((254u-e)<<23);
            #pragma unroll
            for(int i=0;i<4;i++)
                tmp[(h*8+a)*128+((j*16+i*4+b)^(a*8))]=__nv_cvt_float2_to_fp8x2(
                    make_float2(x[i].x*mul,x[i].y*mul),__NV_SATFINITE,__NV_E4M3);
        }
    }
    __syncwarp();
    #pragma unroll
    for(int j=0;j<8;j++){
        int h=lane/16+j*2;
        int c=lane%16;
        auto *p=reinterpret_cast<uint4*>(out)+(r*64+g*16+h)*32+half*16+c;
        uint4 v=reinterpret_cast<uint4*>(tmp)[h*16+(c^(h&7))];
        unsigned long long policy;
        asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;":"=l"(policy));
        asm volatile("st.global.L2::cache_hint.v4.u32 [%0],{%1,%2,%3,%4},%5;"
                     ::"l"(p),"r"(v.x),"r"(v.y),"r"(v.z),"r"(v.w),"l"(policy):"memory");
    }
    int h=lane/2, c=(lane%2)*4+half*8;
    int head=g*16+h;
    int off=LtLayout?(head/8)*((rows+127)/128)*128*128+lt_scale(r,(head%8)*16+c,4096)
                    :(r*64+head)*16+c;
    *reinterpret_cast<unsigned*>(scales+off)=reinterpret_cast<unsigned*>(sf)[lane];
    }
}
} // detail

// Contiguous token ownership. Window and RoPE rows are indexed by absolute
// position, top-k IDs by local row. Negative IDs are masked. Inputs and FP8
// output require 16-byte alignment, scales 4 bytes, frequencies 8 bytes.
// LtLayout=true reserves 8 * round_up(rows,128) * 128 scale bytes.
template<bool LtLayout=false, bool MaskedSkip=false>
inline cudaError_t sparse_attn_p64_fused_fp8(const B* q,const B* win,const B* cache,
        const int* ids,const float* sink,const float* freq,int rows,int start,
        uint8_t* fp8,uint8_t* scales,cudaStream_t stream=nullptr,int row_stride=1,int win_lo=0) {
    if(!rows) return cudaSuccess;
    if(rows<0 || start<0 || row_stride<1 || win_lo<0 || ((uintptr_t(q)|uintptr_t(win)|uintptr_t(cache)|uintptr_t(fp8))&15)
       || (uintptr_t(scales)&3) || (uintptr_t(freq)&7)) return cudaErrorInvalidValue;
    if(!sink) return cudaErrorInvalidValue;
    constexpr int bytes=sizeof(detail::Shared);
    auto st=cudaFuncSetAttribute(detail::attn<LtLayout,MaskedSkip,false>,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);
    if(st!=cudaSuccess) return st;
    detail::attn<LtLayout,MaskedSkip,false><<<rows,256,bytes,stream>>>(
        q,win,cache,ids,sink,freq,rows,aldrise_dsv41::V2RowPos::linear(start,row_stride),
        fp8,scales,win_lo);
    return cudaGetLastError();
}
template<bool LtLayout=false, bool MaskedSkip=false, bool TrimTail=false>
inline cudaError_t sparse_attn_p64_fused_fp8_map(const B* q,const B* win,const B* cache,
        const int* ids,const float* sink,const float* freq,int rows,aldrise_dsv41::V2RowPos rp,
        uint8_t* fp8,uint8_t* scales,cudaStream_t stream=nullptr,int win_lo=0) {
    if(!rows) return cudaSuccess;
    if(rows<0 || ((uintptr_t(q)|uintptr_t(win)|uintptr_t(cache)|uintptr_t(fp8))&15)
       || (uintptr_t(scales)&3) || (uintptr_t(freq)&7)) return cudaErrorInvalidValue;
    if(!sink) return cudaErrorInvalidValue;
    constexpr int bytes=sizeof(detail::Shared);
    auto st=cudaFuncSetAttribute(detail::attn<LtLayout,MaskedSkip,false,TrimTail>,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);
    if(st!=cudaSuccess) return st;
    detail::attn<LtLayout,MaskedSkip,false,TrimTail><<<rows,256,bytes,stream>>>(
        q,win,cache,ids,sink,freq,rows,rp,fp8,scales,win_lo);
    return cudaGetLastError();
}
// Direct MXFP4 output for grouped wo_a (DSV41_PF_DENSE_FP4=1): emits packed
// E2M1 [rows, 64*256 B] and row-major UE8M0 [rows, 64*16 B] with zero extra
// DRAM pass. Feed q4/scales to v2_pf_dense::pf_dense_grouped_woa_mxfp4().
template<bool MaskedSkip=false>
inline cudaError_t sparse_attn_p64_fused_mxfp4_map(const B* q,const B* win,const B* cache,
        const int* ids,const float* sink,const float* freq,int rows,aldrise_dsv41::V2RowPos rp,
        uint8_t* q4,uint8_t* s4,cudaStream_t stream=nullptr,int win_lo=0) {
    if(!rows) return cudaSuccess;
    if(rows<0 || ((uintptr_t(q)|uintptr_t(win)|uintptr_t(cache)|uintptr_t(q4))&15)
       || (uintptr_t(s4)&3) || (uintptr_t(freq)&7)) return cudaErrorInvalidValue;
    if(!sink) return cudaErrorInvalidValue;
    constexpr int bytes=sizeof(detail::Shared);
    auto st=cudaFuncSetAttribute(detail::attn<false,MaskedSkip,true>,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);
    if(st!=cudaSuccess) return st;
    detail::attn<false,MaskedSkip,true><<<rows,256,bytes,stream>>>(
        q,win,cache,ids,sink,freq,rows,rp,q4,s4,win_lo);
    return cudaGetLastError();
}
// ==================== Wave 15: Pre-quantized NVFP4 compressed-KV sparse attention ====================
// Shadow buffer layout per token row (288 B, 32B aligned):
//   [0..255]   256 B packed E2M1 nibbles: 16 chunks x 16 B; chunk c = dims 32c..32c+31,
//              byte j = dim 2j (low nibble), dim 2j+1 (high nibble)
//   [256..287]  32 B E4M3 scales (one per 16-dim block, identical to compressor fp4_inplace)
// QK: mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64 (e2m1/e2m1/ue4m3, 1.78 PFLOPS)
// PV: mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32 (e4m3/e4m3/ue8m0)
// The shadow is produced ONCE per chunk by the 4 compressor layers (before fp4_inplace),
// so K nibbles/scales equal the reference compressor quantization bit-for-bit.
namespace kvfp4 {
using B = __nv_bfloat16;
constexpr int ROW_BYTES = 288;
using sp64::detail::smaddr;
using sp64::detail::log2e;

__device__ __forceinline__ void cp16(unsigned s, const void* p) {
    asm volatile("cp.async.cg.shared.global [%0],[%1],16;"::"r"(s),"l"(p):"memory");
}
__device__ __forceinline__ void cp16_pf(unsigned s, const void* p) {
    asm volatile("cp.async.cg.shared.global.L2::256B [%0],[%1],16;"::"r"(s),"l"(p):"memory");
}
__device__ __forceinline__ uint4 lds128(const void* p) {
    uint4 v;
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "r"(smaddr(p)));
    return v;
}
// Wave 19: bank-conflict-free kstage swizzles. Nibble chunk XORs the key's
// key>>3 bits into chunk bits 1..2 so cvt_v's 4 key-groups spread across
// banks (ldmatrix in qk_do stays conflict-free: constant per 8-row matrix).
// kscale rows are permuted by key^(key>>3) for the same reason.
__device__ __forceinline__ int kchunk(int key, int chunk) {
    return (chunk ^ (key & 7) ^ ((key >> 3) << 1)) & 15;
}
__device__ __forceinline__ int krow(int key) { return key ^ (key >> 3); }
__device__ __forceinline__ void commit() { asm volatile("cp.async.commit_group;":::"memory"); }
template<int N>
__device__ __forceinline__ void wait_group() { asm volatile("cp.async.wait_group %0;"::"n"(N):"memory"); }

__device__ __forceinline__ void mma_nvf4(float* z, const uint4& a, uint32_t b0, uint32_t b1,
                                         uint32_t sa, uint32_t sb) {
    asm("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
                 "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};"
                 : "+f"(z[0]),"+f"(z[1]),"+f"(z[2]),"+f"(z[3])
                 : "r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(b0),"r"(b1),"r"(sa),"r"(sb));
}
__device__ __forceinline__ void mma_fp8_bs(float* z, const uint4& a, uint2 b,
                                           uint32_t sa, uint32_t sb) {
    asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                 "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};"
                 : "+f"(z[0]),"+f"(z[1]),"+f"(z[2]),"+f"(z[3])
                 : "r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(b.x),"r"(b.y),"r"(sa),"r"(sb));
}
__device__ __forceinline__ void mma_fp8_f32(float* z, const uint4& a, uint2 b) {
    asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(z[0]),"+f"(z[1]),"+f"(z[2]),"+f"(z[3])
        : "r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(b.x),"r"(b.y));
}
__device__ __forceinline__ void mma_fp8_f16(uint2& z, const uint4& a, uint2 b) {
    asm("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
        "{%0,%1},{%2,%3,%4,%5},{%6,%7},{%0,%1};"
        : "+r"(z.x),"+r"(z.y)
        : "r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(b.x),"r"(b.y));
}
// Wave 19 PV accumulators: default FP32 (cos 1.0000000 vs W16, 0 spills);
// DSV41_PF_ATTN_V2=1 opts into FP16 accumulators (64 regs freed, ~+3% faster,
// FP8out cos 0.99998 / MXEPI cos 0.99989 vs W16, 0 spills).
struct AccF32 {
    float a[32][4];
    __device__ __forceinline__ void zero() {
        #pragma unroll
        for (int j = 0; j < 32; ++j) a[j][0] = a[j][1] = a[j][2] = a[j][3] = 0.f;
    }
    __device__ __forceinline__ void rescale(float f0, float f1, bool upd) {
        if (upd) {
            #pragma unroll
            for (int j = 0; j < 32; ++j) {
                a[j][0] *= f0; a[j][1] *= f0; a[j][2] *= f1; a[j][3] *= f1;
            }
        }
    }
    __device__ __forceinline__ void mma(int i, const uint4& pA, uint2 b) {
        mma_fp8_f32(a[i], pA, b);
    }
    __device__ __forceinline__ void get(int n, int h, float& x, float& y) const {
        const float* v = a[n] + 2 * h;
        x = v[0]; y = v[1];
    }
};
struct AccF16 {
    uint2 a[32];
    __device__ __forceinline__ void zero() {
        #pragma unroll
        for (int j = 0; j < 32; ++j) a[j] = make_uint2(0, 0);
    }
    __device__ __forceinline__ void rescale(float f0, float f1, bool upd) {
        if (upd) {
            __half2 h0 = __float2half2_rn(f0), h1 = __float2half2_rn(f1);
            uint32_t u0 = *reinterpret_cast<uint32_t*>(&h0);
            uint32_t u1 = *reinterpret_cast<uint32_t*>(&h1);
            #pragma unroll
            for (int j = 0; j < 32; ++j) {
                asm("mul.rn.f16x2 %0,%1,%2;" : "=r"(a[j].x) : "r"(a[j].x), "r"(u0));
                asm("mul.rn.f16x2 %0,%1,%2;" : "=r"(a[j].y) : "r"(a[j].y), "r"(u1));
            }
        }
    }
    __device__ __forceinline__ void mma(int i, const uint4& pA, uint2 b) {
        mma_fp8_f16(a[i], pA, b);
    }
    __device__ __forceinline__ void get(int n, int h, float& x, float& y) const {
        uint32_t hr = h ? a[n].y : a[n].x;
        float2 vv = __half22float2(*reinterpret_cast<const __half2*>(&hr));
        x = vv.x; y = vv.y;
    }
};
__device__ __forceinline__ uint8_t fp4_scale_byte(float amax) {
    const float am = fmaxf(amax, 0.01171875f);
    return (uint8_t)__nv_cvt_float_to_fp8(__fdiv_rn(am, 6.0f), __NV_SATFINITE, __NV_E4M3);
}
__device__ __forceinline__ float fp4_scale_f32(uint8_t b) {
    __half_raw hr = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)b, __NV_E4M3);
    return __half2float(*reinterpret_cast<const __half*>(&hr));
}
__device__ __forceinline__ uint32_t quant8_e2m1_norm(const float* x) {
    uint32_t r;
    asm("{.reg .b8 t0,t1,t2,t3;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 t0, %2, %1;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 t1, %4, %3;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 t2, %6, %5;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 t3, %8, %7;\n\t"
        "mov.b32 %0, {t0,t1,t2,t3};\n\t}"
        : "=r"(r) : "f"(x[0]),"f"(x[1]),"f"(x[2]),"f"(x[3]),
                   "f"(x[4]),"f"(x[5]),"f"(x[6]),"f"(x[7]));
    return r;
}
__device__ __forceinline__ uint32_t quant8_e2m1_div(const float* x, float scale) {
    float n[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) n[i] = __fdiv_rn(x[i], scale);
    return quant8_e2m1_norm(n);
}
__device__ __forceinline__ uint32_t quant8_e2m1(const float* x, float inv) {
    float n[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) n[i] = x[i] * inv;
    return quant8_e2m1_norm(n);
}
__device__ __forceinline__ uint32_t e4m3_h2_bc(uint8_t sb) {
    uint32_t h;
    uint32_t p = (uint32_t)sb | ((uint32_t)sb << 8);
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h) : "h"((uint16_t)p));
    return h;
}
__device__ __forceinline__ uint32_t ue8m0_byte(float amax, float inv_max) {
    float s = fmaxf(amax, 1e-30f) * inv_max;
    uint32_t bits = __float_as_uint(s);
    uint32_t e = (bits >> 23) & 0xffu;
    if (bits & 0x7fffffu) ++e;
    return min(max(e, 1u), 254u);
}
__device__ __forceinline__ float inv_e(uint32_t e) { return __uint_as_float((254u - e) << 23); }
__device__ __forceinline__ uint32_t quant_e4m3x2(float a, float b, float inv) {
    uint32_t r;
    asm("{.reg .b16 q; cvt.rn.satfinite.e4m3x2.f32 q, %1, %2; cvt.u32.u16 %0, q;}"
        : "=r"(r) : "f"(b * inv), "f"(a * inv));
    return r;
}
__device__ __forceinline__ void unpack8(const uint4& u, float v[8]) {
    const uint32_t* p = &u.x;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[2*i]   = __uint_as_float(p[i] << 16);
        v[2*i+1] = __uint_as_float(p[i] & 0xffff0000u);
    }
}
__device__ __forceinline__ void rope2(float& x, float& y, float2 c) {
    float a = x * c.x - y * c.y;
    float b = y * c.x + x * c.y;
    x = a; y = b;
}
__device__ __forceinline__ void ld8_bf16_swz(const uint8_t* raw, int row, int dim, float v[8]) {
    int chunk = dim >> 3;
    uint4 u = *reinterpret_cast<const uint4*>(raw + row * 1024 + ((chunk ^ (row & 7)) * 16));
    unpack8(u, v);
}
__device__ __forceinline__ float amax8_u4(const uint4& u) {
    uint32_t m = u.x & 0x7fff7fffu;
    uint32_t t = u.y & 0x7fff7fffu; asm("max.bf16x2 %0,%1,%2;" : "=r"(m) : "r"(m), "r"(t));
    t = u.z & 0x7fff7fffu; asm("max.bf16x2 %0,%1,%2;" : "=r"(m) : "r"(m), "r"(t));
    t = u.w & 0x7fff7fffu; asm("max.bf16x2 %0,%1,%2;" : "=r"(m) : "r"(m), "r"(t));
    float lo = __uint_as_float(m << 16), hi = __uint_as_float(m & 0xffff0000u);
    return fmaxf(lo, hi);
}

struct alignas(16) Pipe {
    alignas(16) unsigned char kstage[3][32 * 256];
    alignas(16) uint8_t kscale[3][32 * 32];
    alignas(16) uint8_t vbuf[2][512 * 32];
};
struct alignas(128) SharedKv {
    union {
        alignas(128) unsigned char qraw[65536];
        Pipe pipe;
    } u;
    alignas(16) float4 score[8][2][32];
    alignas(16) uint2 prob[8][32];
    alignas(16) float alpha[8][8];
    alignas(16) float norm[8][8];
    alignas(16) const uint8_t* ptr[640];
    alignas(16) unsigned mask[20];
    alignas(16) uint32_t qsa[4][256];
    alignas(8) size_t cs_off;
};
static_assert(sizeof(SharedKv) <= 101376, "wave15 sp64 kvfp4 shared memory");

// Wave 16 PreQ layout: no 64 KB qraw (Q is only 18 KB and lives in the pipe area before
// the loop starts), 16 KB q4s + qsa kept in registers -> 92.75 KB <= 96 KB.
struct alignas(128) SharedKvPreQ {
    struct { Pipe pipe; } u;
    alignas(16) float4 score[8][2][32];
    alignas(16) uint2 prob[8][32];
    alignas(16) float alpha[8][8];
    alignas(16) float norm[8][8];
    alignas(16) const uint8_t* ptr[640];
    alignas(16) unsigned mask[20];
    alignas(16) uint4 q4s[4][256];
    alignas(16) uint32_t qsa[4][256];
    alignas(8) size_t cs_off;
};
static_assert(sizeof(SharedKvPreQ) <= 98304, "wave16 sp64 kvfp4 preq shared memory <= 96 KB");

template<bool LtLayout, bool MaskedSkip, bool Mxfp4Out, bool PreQ = false, bool PVF16 = false>
__global__ __launch_bounds__(256, 1)
void attn_kvfp4(const B* __restrict__ query, const uint8_t* __restrict__ q_fp4,
                const uint8_t* __restrict__ win_fp4,
                const uint8_t* __restrict__ cache_fp4,
                const int* __restrict__ indices, const float* __restrict__ sink,
                const float* __restrict__ freq, int rows, aldrise_dsv41::V2RowPos rp,
                uint8_t* __restrict__ out, uint8_t* __restrict__ scales, int win_lo) {
    extern __shared__ __align__(128) unsigned char raw[];
    using SharedT = std::conditional_t<PreQ, SharedKvPreQ, SharedKv>;
    using Acc = std::conditional_t<PVF16, AccF16, AccF32>;
    SharedT& s = *reinterpret_cast<SharedT*>(raw);
    const int r = blockIdx.x, pos = rp.pos(r), tid = threadIdx.x;
    const int w = tid >> 5, lane = tid & 31, g = w >> 1, half = w & 1, a = lane >> 2, b = lane & 3;
    const unsigned base = smaddr(raw);
    const bool has_ids = indices != nullptr;
    if (tid == 0) s.cs_off = size_t(pos) * (rotary / 2);

    uint4 q4[4];
    uint32_t qsa_r[4];
    if constexpr (PreQ) {
        // ---- Wave 16: direct 288 B/head NVFP4 Q cp.async (18 KB/CTA, linear raw [64][288]) ----
        const uint8_t* qsrc = q_fp4 + size_t(r) * 64 * ROW_BYTES;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int idx = tid + 256 * i;
            cp16_pf(base + idx * 16, qsrc + idx * 16);
        }
        if (tid < 128) cp16_pf(base + (1024 + tid) * 16, qsrc + (1024 + tid) * 16);
        commit();
    } else {
        // ---- Q bootstrap into swizzled qraw (64 KB) ----
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            int idx = tid + 256 * i, h = idx >> 6, c = idx & 63;
            cp16_pf(base + h * 1024 + ((c ^ (h & 7)) * 16), query + (size_t(r) * 64 + h) * 512 + c * 8);
        }
        commit();
    }
    if (tid < 128) {
        int i = pos - 127 + tid;
        int p = max(0, i) - win_lo;
        s.ptr[tid] = win_fp4 + size_t(p < 0 ? 0 : p) * ROW_BYTES;
        unsigned mask = __ballot_sync(~0u, i >= 0);
        if (!lane) s.mask[w] = mask;
    }
    #pragma unroll
    for (int j = 0; j < 512; j += 256) {
        int k = has_ids ? indices[size_t(r) * 512 + j + tid] : -1;
        s.ptr[128 + j + tid] = k < 0 ? win_fp4 : cache_fp4 + size_t(k) * ROW_BYTES;
        unsigned mask = __ballot_sync(~0u, k >= 0);
        if (!lane) s.mask[4 + j / 32 + w] = mask;
    }
    wait_group<0>();
    __syncthreads();

    // ---- Q to NVFP4: Wave 16 direct 288 B/head shadow load, or live BF16 quantize ----
    if constexpr (PreQ) {
        // q_fp4 layout per (row, head): [0..255] packed E2M1 (chunk c = dims 32c..32c+31),
        // [256..287] 32 B E4M3 block-16 scales. Loads map bit-for-bit to q4/qsa.
        const uint8_t* qb0 = raw + (g * 16 + a) * ROW_BYTES;
        const uint8_t* qb1 = qb0 + 8 * ROW_BYTES;
        #pragma unroll
        for (int st = 0; st < 4; ++st) {
            const int c0 = half * 8 + 2 * st;
            const uint32_t qx = *reinterpret_cast<const uint32_t*>(qb0 + c0 * 16 + 4 * b);
            const uint32_t qz = *reinterpret_cast<const uint32_t*>(qb0 + c0 * 16 + 16 + 4 * b);
            const uint32_t qy = *reinterpret_cast<const uint32_t*>(qb1 + c0 * 16 + 4 * b);
            const uint32_t qw = *reinterpret_cast<const uint32_t*>(qb1 + c0 * 16 + 16 + 4 * b);
            s.q4s[st][tid] = make_uint4(qx, qy, qz, qw);
            uint32_t qsv = *reinterpret_cast<const uint32_t*>(
                ((b & 1) ? qb1 : qb0) + 256 + half * 16 + 4 * st);
            if constexpr (PVF16) qsa_r[st] = qsv;
            else s.qsa[st][tid] = qsv;
        }
    } else {
        const int row0 = g * 16 + a, row1 = row0 + 8;
        #pragma unroll
        for (int st = 0; st < 4; ++st) {
            int bd = half * 256 + 64 * st;
            auto am8 = [](const float* v) {
                float m = 0.f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) m = fmaxf(m, fabsf(v[i]));
                return m;
            };
            float vx[8], vz[8];
            ld8_bf16_swz(raw, row0, bd + 8 * b, vx);
            ld8_bf16_swz(raw, row0, bd + 32 + 8 * b, vz);
            if (half && st == 3) {
                const float2* cs = reinterpret_cast<const float2*>(freq) + size_t(pos) * (rotary / 2);
                int i0 = 4 * b;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    rope2(vx[2*j], vx[2*j+1], cs[i0 + j]);
                    rope2(vz[2*j], vz[2*j+1], cs[16 + i0 + j]);
                }
            }
            float mx0 = am8(vx), mz0 = am8(vz);
            mx0 = fmaxf(mx0, __shfl_xor_sync(~0u, mx0, 1));
            mz0 = fmaxf(mz0, __shfl_xor_sync(~0u, mz0, 1));
            uint8_t sx = fp4_scale_byte(mx0), sz = fp4_scale_byte(mz0);
            uint32_t qx = quant8_e2m1(vx, __frcp_rn(fp4_scale_f32(sx)));
            uint32_t qz = quant8_e2m1(vz, __frcp_rn(fp4_scale_f32(sz)));
            float vy[8], vw[8];
            ld8_bf16_swz(raw, row1, bd + 8 * b, vy);
            ld8_bf16_swz(raw, row1, bd + 32 + 8 * b, vw);
            if (half && st == 3) {
                const float2* cs = reinterpret_cast<const float2*>(freq) + size_t(pos) * (rotary / 2);
                int i0 = 4 * b;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    rope2(vy[2*j], vy[2*j+1], cs[i0 + j]);
                    rope2(vw[2*j], vw[2*j+1], cs[16 + i0 + j]);
                }
            }
            float my0 = am8(vy), mw0 = am8(vw);
            my0 = fmaxf(my0, __shfl_xor_sync(~0u, my0, 1));
            mw0 = fmaxf(mw0, __shfl_xor_sync(~0u, mw0, 1));
            uint8_t sy = fp4_scale_byte(my0), sw = fp4_scale_byte(mw0);
            uint32_t qy = quant8_e2m1(vy, __frcp_rn(fp4_scale_f32(sy)));
            uint32_t qw = quant8_e2m1(vw, __frcp_rn(fp4_scale_f32(sw)));
            q4[st] = make_uint4(qx, qy, qz, qw);
            // Scale operand: lane t<2 supplies one row (t=0 -> row a, t=1 -> row a+8), 4 block scales.
            uint32_t sel_lo = (b & 1) ? (uint32_t)sy : (uint32_t)sx;
            uint32_t sel_hi = (b & 1) ? (uint32_t)sw : (uint32_t)sz;
            uint32_t other_lo = __shfl_xor_sync(~0u, sel_lo, 2);
            uint32_t other_hi = __shfl_xor_sync(~0u, sel_hi, 2);
            uint32_t s0, s1, s2, s3;
            if (b < 2) { s0 = sel_lo; s1 = other_lo; s2 = sel_hi; s3 = other_hi; }
            else       { s0 = other_lo; s1 = sel_lo; s2 = other_hi; s3 = sel_hi; }
            s.qsa[st][tid] = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
        }
    }
    __syncthreads();
    // Warm L2 with the next-wave CTA query while this query runs (hides HBM read).
    // Wave 18: next-wave distance = SM count (1 CTA/SM at ~93 KiB SMEM / 255 regs).
    // GB10 (sm_121a, 48 SMs) compiles 48; RTX PRO (sm_120a, 188 SMs) keeps 188.
    // The old hardcoded 188 on GB10 pointed ~4 waves ahead: the prefetched 18 KiB
    // query was evicted from the 24 MiB L2 before use and doubled Q DRAM traffic.
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1210)
    constexpr int pf_dist = 48;
#else
    constexpr int pf_dist = 188;
#endif
    if constexpr (PreQ) {
        if (r + pf_dist < rows && tid < 144)
            asm volatile("prefetch.global.L2 [%0];"::"l"(
                q_fp4 + size_t(r + pf_dist) * 64 * ROW_BYTES + tid * 128));
    } else if (r + pf_dist < rows) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const B* p = query + size_t(r + pf_dist) * 32768 + 64 * (tid + j * 256);
            asm volatile("prefetch.global.L2 [%0];"::"l"(p));
        }
    }

    const int T = (MaskedSkip && !has_ids) ? 4 : 20;
    auto issue_gather = [&](int tile, int slot) {
        const unsigned kb0 = smaddr(s.u.pipe.kstage[0]);
        const unsigned ks0 = smaddr(s.u.pipe.kscale[0]);
        #pragma unroll
        for (int it = 0; it < 3; ++it) {
            int i = tid + it * 256;
            if (i < 576) {
                int key = i / 18;
                int ch = i - key * 18;
                const uint8_t* src = s.ptr[tile * 32 + key] + ch * 16;
                unsigned dst;
                if (ch < 16)
                    dst = kb0 + (unsigned)(slot * 8192 + key * 256 + kchunk(key, ch) * 16);
                else
                    dst = ks0 + (unsigned)(slot * 1024 + krow(key) * 32 + (ch - 16) * 16);
                cp16_pf(dst, src);
            }
        }
        commit();
    };

    auto qk_do = [&](int slot, float keep[8]) {
        float z[4][4];
        #pragma unroll
        for (int nb = 0; nb < 4; ++nb) z[nb][0] = z[nb][1] = z[nb][2] = z[nb][3] = 0.f;
        const uint8_t* kb = s.u.pipe.kstage[slot];
        const uint8_t* ks = s.u.pipe.kscale[slot];
        #pragma unroll
        for (int st = 0; st < 4; ++st) {
            uint4 qa;
            uint32_t sa;
            if constexpr (PreQ) {
                qa = lds128(&s.q4s[st][tid]);
                if constexpr (PVF16) sa = qsa_r[st];
                else sa = s.qsa[st][tid];
            } else {
                qa = q4[st];
                sa = s.qsa[st][tid];
            }
            const int c0 = half * 8 + 2 * st;
            #pragma unroll
            for (int np = 0; np < 2; ++np) {
                int nb0 = np * 2, nb1 = nb0 + 1;
                int mat = lane >> 3;
                int nb = nb0 + (mat >= 2);
                int key = nb * 8 + (lane & 7);
                int c = c0 + ((lane >> 3) & 1);
                uint4 bb = sp64::detail::matrix<false>(smaddr(kb + key * 256 + kchunk(key, c) * 16));
                uint32_t sb0 = *reinterpret_cast<const uint32_t*>(ks + krow(nb0 * 8 + a) * 32 + half * 16 + 4 * st);
                uint32_t sb1 = *reinterpret_cast<const uint32_t*>(ks + krow(nb1 * 8 + a) * 32 + half * 16 + 4 * st);
                mma_nvf4(z[nb0], qa, bb.x, bb.y, sa, sb0);
                mma_nvf4(z[nb1], qa, bb.z, bb.w, sa, sb1);
            }
        }
        float send[8];
        #pragma unroll
        for (int nb = 0; nb < 4; ++nb) {
            if (!half) {
                keep[2*nb] = z[nb][0]; keep[2*nb+1] = z[nb][1];
                send[2*nb] = z[nb][2]; send[2*nb+1] = z[nb][3];
            } else {
                keep[2*nb] = z[nb][2]; keep[2*nb+1] = z[nb][3];
                send[2*nb] = z[nb][0]; send[2*nb+1] = z[nb][1];
            }
        }
        s.score[w][0][lane] = make_float4(send[0], send[1], send[2], send[3]);
        s.score[w][1][lane] = make_float4(send[4], send[5], send[6], send[7]);
    };

    // Convert staged FP4 rows -> FP8 E4M3 V^T [512 dims][32 keys] (8 dims x 8 keys per thread).
    // V^T rows are permuted by p = d ^ ((d>>3)&7) so both transposed stores and ldmatrix
    // reads are bank-friendly (pv_full applies the same p).
    auto cvt_v = [&](int slot, int vslot) {
        const uint8_t* kb = s.u.pipe.kstage[slot];
        const uint8_t* ks = s.u.pipe.kscale[slot];
        uint8_t* vb = s.u.pipe.vbuf[vslot];
        const int kg = tid & 3, rg = tid >> 2;
        const int chunk = rg >> 2, byte_off = (rg & 3) * 4, b16 = rg >> 1;
        const int ch = kg >> 1, key_base = kg * 8;
        const int rglo = rg & 7;
        const int out_off = (kg & 1) * 8;
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            uint32_t pk[4][4];
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                int key = key_base + j * 4 + kk;
                uint32_t nibw = *reinterpret_cast<const uint32_t*>(kb + key * 256 + kchunk(key, chunk) * 16 + byte_off);
                uint32_t hs = e4m3_h2_bc(ks[krow(key) * 32 + b16]);
                uint32_t h0, h1, h2, h3;
                asm("{.reg .b8 q0,q1,q2,q3; mov.b32 {q0,q1,q2,q3}, %4;\n\t"
                    "cvt.rn.f16x2.e2m1x2 %0, q0;\n\t"
                    "cvt.rn.f16x2.e2m1x2 %1, q1;\n\t"
                    "cvt.rn.f16x2.e2m1x2 %2, q2;\n\t"
                    "cvt.rn.f16x2.e2m1x2 %3, q3;}"
                    : "=r"(h0), "=r"(h1), "=r"(h2), "=r"(h3) : "r"(nibw));
                auto cvt2 = [&](uint32_t h) -> uint32_t {
                    uint32_t prod;
                    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(prod) : "r"(h), "r"(hs));
                    uint16_t qq;
                    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(qq) : "r"(prod));
                    return (uint32_t)qq;
                };
                pk[kk][0] = cvt2(h0); pk[kk][1] = cvt2(h1);
                pk[kk][2] = cvt2(h2); pk[kk][3] = cvt2(h3);
            }
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                uint32_t u01 = pk[0][q] | (pk[1][q] << 16);
                uint32_t u23 = pk[2][q] | (pk[3][q] << 16);
                uint32_t we = __byte_perm(u01, u23, 0x6420);
                uint32_t wo = __byte_perm(u01, u23, 0x7531);
                #pragma unroll
                for (int par = 0; par < 2; ++par) {
                    int off = 2 * q + par;
                    int prow = 8 * rg + (off ^ rglo);
                    int sw = ch ^ ((prow >> 2) & 1);
                    *reinterpret_cast<uint32_t*>(vb + prow * 32 + sw * 16 + out_off + j * 4) = par ? wo : we;
                }
            }
        }
    };

    auto pv_full = [&](int tile, int vslot, Acc& acc) {
        uint2 p0 = s.prob[2 * g][lane], p1 = s.prob[2 * g + 1][lane];
        uint4 pA = make_uint4(p0.x, p1.x, p0.y, p1.y);
        float f0 = s.alpha[2 * g][a], f1 = s.alpha[2 * g + 1][a];
        acc.rescale(f0, f1, __any_sync(~0u, f0 != 1.f || f1 != 1.f));
        const uint8_t* vb = s.u.pipe.vbuf[vslot];
        const int dh = half * 256;
        const int row_off = (lane & 7) + ((lane >> 4) & 1) * 8;
        const int cbit = (lane >> 3) & 1;
        #pragma unroll
        for (int it = 0; it < 16; ++it) {
            int f0i = it * 2;
            int dim = dh + 8 * f0i + row_off;
            int prow = dim ^ ((dim >> 3) & 7);
            int sw = cbit ^ ((prow >> 2) & 1);
            uint4 v = sp64::detail::matrix<false>(smaddr(vb + prow * 32 + sw * 16));
            acc.mma(f0i, pA, make_uint2(v.x, v.y));
            acc.mma(f0i + 1, pA, make_uint2(v.z, v.w));
        }
    };

    float mx_r = -1.e30f, sum_r = 0.f;
    auto softmax_core = [&](int t, const float keep[8]) {
        float mx = mx_r, sum = sum_r;
        float sc[8];
        {
            const float4 pt0 = s.score[w ^ 1][0][lane];
            sc[0] = keep[0] + pt0.x; sc[1] = keep[1] + pt0.y;
            sc[2] = keep[2] + pt0.z; sc[3] = keep[3] + pt0.w;
        }
        {
            const float4 pt1 = s.score[w ^ 1][1][lane];
            sc[4] = keep[4] + pt1.x; sc[5] = keep[5] + pt1.y;
            sc[6] = keep[6] + pt1.z; sc[7] = keep[7] + pt1.w;
        }
        unsigned vmask = s.mask[t];
        const float kScale = log2e * 0.044194173824f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int nb = i >> 1, bit = nb * 8 + 2 * b + (i & 1);
            bool valid = ((vmask >> bit) & 1u) != 0u;
            sc[i] = valid ? sc[i] : -CUDART_INF_F;
        }
        float m0 = fmaxf(fmaxf(sc[0], sc[1]), fmaxf(sc[2], sc[3]));
        float m1 = fmaxf(fmaxf(sc[4], sc[5]), fmaxf(sc[6], sc[7]));
        float m = fmaxf(m0, m1);
        m = fmaxf(m, __shfl_xor_sync(~0u, m, 1));
        m = fmaxf(m, __shfl_xor_sync(~0u, m, 2));
        m *= kScale;
        constexpr float kLazyLog2 = 4.0f;
        float d = m - mx;
        bool upd = (d > kLazyLog2);
        float f = upd ? exp2f(-d) : 1.f;
        mx = upd ? m : mx;
        constexpr float invp = 16.f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) sc[i] = exp2f(fmaf(sc[i], kScale, -mx));
        uint32_t lo01 = quant_e4m3x2(sc[0], sc[1], invp);
        uint32_t lo23 = quant_e4m3x2(sc[2], sc[3], invp);
        uint32_t hi45 = quant_e4m3x2(sc[4], sc[5], invp);
        uint32_t hi67 = quant_e4m3x2(sc[6], sc[7], invp);
        uint32_t w0 = lo01 | (lo23 << 16);
        uint32_t w1 = hi45 | (hi67 << 16);
        float tsum = (sc[0] + sc[1]) + (sc[2] + sc[3]);
        tsum += (sc[4] + sc[5]) + (sc[6] + sc[7]);
        tsum += __shfl_xor_sync(~0u, tsum, 1);
        tsum += __shfl_xor_sync(~0u, tsum, 2);
        sum = sum * f + tsum;
        int sbase = a * 4, s1 = sbase + 2 * (b & 1), s2 = s1 + 1;
        uint32_t w0a = __shfl_sync(~0u, w0, s1), w0b = __shfl_sync(~0u, w0, s2);
        uint32_t w1a = __shfl_sync(~0u, w1, s1), w1b = __shfl_sync(~0u, w1, s2);
        uint32_t c0, c1;
        if (b < 2) {
            c0 = (w0a & 0xffffu) | ((w0b & 0xffffu) << 16);
            c1 = (w1a & 0xffffu) | ((w1b & 0xffffu) << 16);
        } else {
            c0 = (w0a >> 16) | ((w0b >> 16) << 16);
            c1 = (w1a >> 16) | ((w1b >> 16) << 16);
        }
        s.prob[w][lane] = make_uint2(c0, c1);
        if (b == 0) s.alpha[w][a] = f;
        mx_r = mx;
        sum_r = sum;
    };

    Acc acc;
    acc.zero();

    issue_gather(0, 0);
    if (T > 1) issue_gather(1, 1);
    #pragma unroll 1
    for (int t = 0; t < T; ++t) {
        const int slot = t % 3;
        if (t + 1 < T) wait_group<1>(); else wait_group<0>();
        __syncthreads(); // barrier A: kstage[slot] ready; prior tile reads complete
        if (t + 2 < T) issue_gather(t + 2, (t + 2) % 3);
        float keep[8];
        qk_do(slot, keep);
        cvt_v(slot, t & 1);
        if (t > 0) pv_full(t - 1, (t - 1) & 1, acc);
        __syncthreads(); // barrier B: score visible; prob/alpha free for softmax(t)
        softmax_core(t, keep);
    }
    const float sink_h = sink[w * 8 + a];
    if (b == 0) s.norm[w][a] = 1.f / (sum_r + exp2f(sink_h * log2e - mx_r));
    __syncthreads();
    pv_full(T - 1, (T - 1) & 1, acc);
    __syncthreads();

    // ---- epilogue (identical layouts to the live sp64 kernel) ----
    const size_t cs_off = *(volatile size_t*)&s.cs_off;
    const float2* cs = reinterpret_cast<const float2*>(freq) + cs_off;
    if constexpr (Mxfp4Out) {
        uint8_t* tmpb = raw + w * 2048;
        uint8_t* sf = raw + 32768 + w * 128;
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            float inv = s.norm[2 * g + h][a] * (1.f / 16.f);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float2 x[4];
                float am2 = 0.f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float v0, v1;
                    acc.get(j * 4 + i, h, v0, v1);
                    unsigned y = sp64::detail::pack(v0 * inv, v1 * inv);
                    if (j >= 6 && half) {
                        float2 c = cs[(j - 6) * 16 + i * 4 + b];
                        y = sp64::detail::rotate(y, make_float2(c.x, -c.y));
                    }
                    x[i] = sp64::detail::unpack(y);
                    am2 = fmaxf(am2, fmaxf(fabsf(x[i].x), fabsf(x[i].y)));
                }
                am2 = fmaxf(am2, __shfl_xor_sync(~0u, am2, 1));
                am2 = fmaxf(am2, __shfl_xor_sync(~0u, am2, 2));
                unsigned sb = __float_as_uint(fmaxf(am2, 7.052966e-38f) * (1.f / 6.f));
                int e = int((sb >> 23) & 0xffu) + ((sb & 0x7fffffu) != 0u);
                if (e > 254) e = 254;
                float mul = __uint_as_float((254u - unsigned(e)) << 23);
                unsigned pb = sp64::detail::cvt_e2m1x4(x[0].y * mul, x[0].x * mul, x[1].y * mul, x[1].x * mul,
                                                       x[2].y * mul, x[2].x * mul, x[3].y * mul, x[3].x * mul);
                int bl = lane & ~3;
                unsigned v0 = __shfl_sync(~0u, pb, bl), v1 = __shfl_sync(~0u, pb, bl + 1);
                unsigned v2 = __shfl_sync(~0u, pb, bl + 2), v3 = __shfl_sync(~0u, pb, bl + 3);
                unsigned sh = unsigned(b) * 8;
                unsigned word = ((v0 >> sh) & 0xffu) | (((v1 >> sh) & 0xffu) << 8) |
                                (((v2 >> sh) & 0xffu) << 16) | (((v3 >> sh) & 0xffu) << 24);
                int row = h * 8 + a;
                reinterpret_cast<unsigned*>(tmpb)[row * 32 + (j ^ (row & 7)) * 4 + b] = word;
                if (!b) sf[row * 8 + j] = (uint8_t)e;
            }
        }
        __syncwarp();
        unsigned long long policy;
        asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int row = lane / 8 + j * 4;
            int c = lane % 8;
            int head = g * 16 + row;
            uint4 v = *reinterpret_cast<const uint4*>(tmpb + row * 128 + (c ^ (row & 7)) * 16);
            uint8_t* p = out + (size_t)r * 16384 + (size_t)head * 256 + half * 128 + c * 16;
            asm volatile("st.global.L2::cache_hint.v4.u32 [%0],{%1,%2,%3,%4},%5;"
                         ::"l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(policy) : "memory");
        }
        int hs = lane / 2, c = (lane % 2) * 4 + half * 8;
        int head = g * 16 + hs;
        *reinterpret_cast<unsigned*>(scales + (size_t)r * 1024 + head * 16 + c) =
            reinterpret_cast<unsigned*>(sf)[lane];
    } else {
        uint16_t* tmp = reinterpret_cast<uint16_t*>(raw) + w * 2048;
        uint8_t* sf = raw + 32768 + w * 128;
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            float inv = s.norm[2 * g + h][a] * (1.f / 16.f);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint32_t yv[4];
                float am2 = 1.e-4f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float v0, v1;
                    acc.get(j * 4 + i, h, v0, v1);
                    unsigned y = sp64::detail::pack(v0 * inv, v1 * inv);
                    if (j >= 6 && half) {
                        float2 c = cs[(j - 6) * 16 + i * 4 + b];
                        y = sp64::detail::rotate(y, make_float2(c.x, -c.y));
                    }
                    yv[i] = y;
                    float2 xy = sp64::detail::unpack(y);
                    am2 = fmaxf(am2, fmaxf(fabsf(xy.x), fabsf(xy.y)));
                }
                am2 = fmaxf(am2, __shfl_xor_sync(~0u, am2, 1));
                am2 = fmaxf(am2, __shfl_xor_sync(~0u, am2, 2));
                unsigned e = (__float_as_uint(am2 * (1.f / 448.f)) + 0x7fffffu) >> 23;
                if (!b) sf[(h * 8 + a) * 8 + j] = e;
                float mul = __uint_as_float((254u - e) << 23);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 xy = sp64::detail::unpack(yv[i]);
                    tmp[(h * 8 + a) * 128 + ((j * 16 + i * 4 + b) ^ (a * 8))] = __nv_cvt_float2_to_fp8x2(
                        make_float2(xy.x * mul, xy.y * mul), __NV_SATFINITE, __NV_E4M3);
                }
            }
        }
        __syncwarp();
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int h = lane / 16 + j * 2;
            int c = lane % 16;
            auto* p = reinterpret_cast<uint4*>(out) + (r * 64 + g * 16 + h) * 32 + half * 16 + c;
            uint4 v = reinterpret_cast<uint4*>(tmp)[h * 16 + (c ^ (h & 7))];
            unsigned long long policy;
            asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
            asm volatile("st.global.L2::cache_hint.v4.u32 [%0],{%1,%2,%3,%4},%5;"
                         ::"l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(policy) : "memory");
        }
        int h = lane / 2, c = (lane % 2) * 4 + half * 8;
        int head = g * 16 + h;
        int off = LtLayout ? (head / 8) * ((rows + 127) / 128) * 128 * 128 + lt_scale(r, (head % 8) * 16 + c, 4096)
                           : (r * 64 + head) * 16 + c;
        *reinterpret_cast<unsigned*>(scales + off) = reinterpret_cast<unsigned*>(sf)[lane];
    }
}

// Quantize one BF16 row (512 dims) into the 288B NVFP4 shadow row (bit-compatible with
// the compressor's fp4_inplace block-16 E4M3 quantization). One warp per row, one lane per 16-dim block.
__device__ __forceinline__ void quant_row_nvf4(const B* __restrict__ src, uint8_t* __restrict__ dst, int lane) {
    const uint4* sp = reinterpret_cast<const uint4*>(src + lane * 16);
    uint4 u0 = sp[0], u1 = sp[1];
    uint32_t raw[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
    float v[16];
    float amax = 0.f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[2*i]   = __uint_as_float(raw[i] << 16);
        v[2*i+1] = __uint_as_float(raw[i] & 0xffff0000u);
        amax = fmaxf(amax, fmaxf(fabsf(v[2*i]), fabsf(v[2*i+1])));
    }
    uint8_t sb = fp4_scale_byte(amax);
    float sc = fp4_scale_f32(sb);
    uint32_t q0 = quant8_e2m1_div(v, sc);
    uint32_t q1 = quant8_e2m1_div(v + 8, sc);
    int chunk = lane >> 1;
    int off = chunk * 16 + (lane & 1) * 8;
    *reinterpret_cast<uint2*>(dst + off) = make_uint2(q0, q1);
    dst[256 + lane] = sb;
}

static __global__ void k_quant_win_fp4(const B* __restrict__ src, uint8_t* __restrict__ dst, int rows) {
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int r = blockIdx.x * (blockDim.x >> 5) + warp;
    if (r < rows) quant_row_nvf4(src + (size_t)r * 512, dst + (size_t)r * ROW_BYTES, lane);
}
// Wave 21: fused absolute-window copy (k_v2_window_cur) + NVFP4 shadow
// quantization (k_quant_win_fp4). Rows [0, old) already live in win (copied by
// k_v2_window_old); rows [old, old+rows) are copied from kv_full into win while
// the 288 B NVFP4 shadow row is emitted from the same registers (bit-exact to
// quant_row_nvf4, eliminating the 16.8 MB/L win re-read and quantize launch).
static __global__ void k_win_cur_fp4(const B* __restrict__ kv, B* __restrict__ win,
                                     uint8_t* __restrict__ dst, int old, int rows) {
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int r = blockIdx.x * (blockDim.x >> 5) + warp;
    if (r >= old + rows) return;
    const B* src = (r < old) ? (win + (size_t)r * 512)
                             : (kv + (size_t)(r - old) * 512);
    const uint4* sp = reinterpret_cast<const uint4*>(src + lane * 16);
    const uint4 u0 = sp[0], u1 = sp[1];
    if (r >= old) {
        uint4* wd = reinterpret_cast<uint4*>(win + (size_t)r * 512 + lane * 16);
        wd[0] = u0; wd[1] = u1;
    }
    const uint32_t raw[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
    float v[16];
    float amax = 0.f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[2 * i]     = __uint_as_float(raw[i] << 16);
        v[2 * i + 1] = __uint_as_float(raw[i] & 0xffff0000u);
        amax = fmaxf(amax, fmaxf(fabsf(v[2 * i]), fabsf(v[2 * i + 1])));
    }
    const uint8_t sb = fp4_scale_byte(amax);
    const float sc = fp4_scale_f32(sb);
    const uint32_t q0 = quant8_e2m1_div(v, sc);
    const uint32_t q1 = quant8_e2m1_div(v + 8, sc);
    uint8_t* out = dst + (size_t)r * ROW_BYTES;
    const int chunk = lane >> 1;
    const int off = chunk * 16 + (lane & 1) * 8;
    *reinterpret_cast<uint2*>(out + off) = make_uint2(q0, q1);
    out[256 + lane] = sb;
}
inline cudaError_t quantize_win_cur_fp4(const B* kv, B* win, uint8_t* dst, int old, int rows,
                                        cudaStream_t s = nullptr) {
    if (rows <= 0) return cudaSuccess;
    if (!kv || !win || !dst || old < 0) return cudaErrorInvalidValue;
    int blocks = (old + rows + 7) / 8;
    k_win_cur_fp4<<<blocks, 256, 0, s>>>(kv, win, dst, old, rows);
    return cudaGetLastError();
}
static __global__ void k_quant_comp_fp4(const B* __restrict__ src, uint8_t* __restrict__ dst,
                                 int M, int ratio, int start_pos) {
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int r = blockIdx.x * (blockDim.x >> 5) + warp;
    if (r >= M) return;
    int pos = start_pos + r;
    if (ratio != 1 && ((pos + 1) % ratio) != 0) return;
    int g = ratio == 1 ? pos : pos / ratio;
    quant_row_nvf4(src + (size_t)r * 512, dst + (size_t)g * ROW_BYTES, lane);
}
inline cudaError_t quantize_win_fp4(const B* src, uint8_t* dst, int rows, cudaStream_t s = nullptr) {
    if (rows <= 0) return cudaSuccess;
    int blocks = (rows + 7) / 8;
    k_quant_win_fp4<<<blocks, 256, 0, s>>>(src, dst, rows);
    return cudaGetLastError();
}
inline cudaError_t quantize_comp_kv_fp4(const B* src, uint8_t* dst, int M, int ratio,
                                        int start_pos, cudaStream_t s = nullptr) {
    if (M <= 0) return cudaSuccess;
    int blocks = (M + 7) / 8;
    k_quant_comp_fp4<<<blocks, 256, 0, s>>>(src, dst, M, ratio, start_pos);
    return cudaGetLastError();
}

template<bool LtLayout = false, bool MaskedSkip = false, bool Mxfp4Out = false>
inline cudaError_t sparse_attn_p64_fused_kvfp4_map(
        const B* q, const uint8_t* win_fp4, const uint8_t* cache_fp4,
        const int* ids, const float* sink, const float* freq, int rows,
        aldrise_dsv41::V2RowPos rp, uint8_t* out, uint8_t* scales,
        cudaStream_t stream = nullptr, int win_lo = 0) {
    if (!rows) return cudaSuccess;
    if (rows < 0 || ((uintptr_t(q) | uintptr_t(win_fp4) | uintptr_t(cache_fp4) | uintptr_t(out)) & 15)
        || (uintptr_t(scales) & 3) || (uintptr_t(freq) & 7)) return cudaErrorInvalidValue;
    if (!sink) return cudaErrorInvalidValue;
    constexpr int bytes = sizeof(SharedKv);
    static const bool attn_v2 = [] {
        const char* e = std::getenv("DSV41_PF_ATTN_V2");
        return e && e[0] == '1' && !e[1];
    }();
    if (attn_v2) {
        auto st = cudaFuncSetAttribute(attn_kvfp4<LtLayout, MaskedSkip, Mxfp4Out, false, true>,
                                       cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
        if (st != cudaSuccess) return st;
        attn_kvfp4<LtLayout, MaskedSkip, Mxfp4Out, false, true><<<rows, 256, bytes, stream>>>(
            q, nullptr, win_fp4, cache_fp4, ids, sink, freq, rows, rp, out, scales, win_lo);
    } else {
        auto st = cudaFuncSetAttribute(attn_kvfp4<LtLayout, MaskedSkip, Mxfp4Out>,
                                       cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
        if (st != cudaSuccess) return st;
        attn_kvfp4<LtLayout, MaskedSkip, Mxfp4Out><<<rows, 256, bytes, stream>>>(
            q, nullptr, win_fp4, cache_fp4, ids, sink, freq, rows, rp, out, scales, win_lo);
    }
    return cudaGetLastError();
}

// Wave 16: direct 288 B/head NVFP4 Q input (produced by v2_pf_dense::pf_dense_wqb_nvf4_q).
// q_fp4 layout: [rows, 64 heads, 288 B] (256 B packed E2M1 + 32 B E4M3 block-16 scales).
template<bool LtLayout = false, bool MaskedSkip = false, bool Mxfp4Out = false>
inline cudaError_t sparse_attn_p64_fused_kvfp4_preq_map(
        const uint8_t* q_fp4, const uint8_t* win_fp4, const uint8_t* cache_fp4,
        const int* ids, const float* sink, const float* freq, int rows,
        aldrise_dsv41::V2RowPos rp, uint8_t* out, uint8_t* scales,
        cudaStream_t stream = nullptr, int win_lo = 0) {
    if (!rows) return cudaSuccess;
    if (rows < 0 || ((uintptr_t(q_fp4) | uintptr_t(win_fp4) | uintptr_t(cache_fp4) | uintptr_t(out)) & 15)
        || (uintptr_t(scales) & 3) || (uintptr_t(freq) & 7)) return cudaErrorInvalidValue;
    if (!sink) return cudaErrorInvalidValue;
    constexpr int bytes = sizeof(SharedKvPreQ);
    static const bool attn_v2 = [] {
        const char* e = std::getenv("DSV41_PF_ATTN_V2");
        return e && e[0] == '1' && !e[1];
    }();
    if (attn_v2) {
        auto st = cudaFuncSetAttribute(attn_kvfp4<LtLayout, MaskedSkip, Mxfp4Out, true, true>,
                                       cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
        if (st != cudaSuccess) return st;
        attn_kvfp4<LtLayout, MaskedSkip, Mxfp4Out, true, true><<<rows, 256, bytes, stream>>>(
            nullptr, q_fp4, win_fp4, cache_fp4, ids, sink, freq, rows, rp, out, scales, win_lo);
    } else {
        auto st = cudaFuncSetAttribute(attn_kvfp4<LtLayout, MaskedSkip, Mxfp4Out, true>,
                                       cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
        if (st != cudaSuccess) return st;
        attn_kvfp4<LtLayout, MaskedSkip, Mxfp4Out, true><<<rows, 256, bytes, stream>>>(
            nullptr, q_fp4, win_fp4, cache_fp4, ids, sink, freq, rows, rp, out, scales, win_lo);
    }
    return cudaGetLastError();
}

// ---- Wave 24-B: packed KV allgather (544 B/row MXFP8 block-32) ----
// v2_attn_prep already rounds the BF16 KV rows onto the block-32 MXFP8 grid
// (quantize_inplace_fp8_grid). Shipping the exact E4M3 bytes + UE8M0 block
// scales (512 B + 16 B, padded to 544 B) cuts KV allgather wire + gather copy
// by 46.9% and decodes back to the bit-identical BF16 values on the receiver.
constexpr int KVAG8_ROW_BYTES = 544;
__device__ __forceinline__ float kva8_ue8m0_to_f(uint8_t e) {
    if (e == 255u) return __uint_as_float(0x7fc00000u);
    if (e == 0u) return __uint_as_float(0x00400000u);
    return __uint_as_float(uint32_t(e) << 23);
}
__device__ __forceinline__ void kva8_decode_pair(uint16_t pair, float sc, uint32_t& bf2) {
    uint32_t h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(pair));
    float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h2));
    __nv_bfloat162 b = __floats2bfloat162_rn(f.x * sc, f.y * sc);
    bf2 = *reinterpret_cast<const uint32_t*>(&b);
}
// One block per row (16 warps = 16 blocks of 32 elements). Writes valid rows
// as 512 E4M3 bytes + 16 UE8M0 scales + 16 zero pad, and zeroes pad rows.
static __global__ void k_pack_kv_mxfp8_544(const B* __restrict__ src, int src_stride,
                                           uint8_t* __restrict__ dst, int rows, int pad_rows) {
    const int r = blockIdx.x;
    if (r >= pad_rows) return;
    uint8_t* drow = dst + (size_t)r * KVAG8_ROW_BYTES;
    const int tid = threadIdx.x;
    if (r >= rows) {
        if (tid < KVAG8_ROW_BYTES / 16) reinterpret_cast<uint4*>(drow)[tid] = make_uint4(0, 0, 0, 0);
        return;
    }
    const int w = tid >> 5, lane = tid & 31;
    const float val = __bfloat162float(src[(size_t)r * src_stride + w * 32 + lane]);
    float m = fabsf(val);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    const float s = fmaxf(fmaxf(m, 1e-4f), 1e-30f) * (1.0f / 448.0f);
    const uint32_t bits = __float_as_uint(s);
    int e = int((bits >> 23) & 0xffu) + ((bits & 0x7fffffu) != 0u ? 1 : 0);
    if (e < 0) e = 0;
    if (e > 254) e = 254;
    const uint8_t ue = (uint8_t)e;
    const float inv_s = 1.0f / kva8_ue8m0_to_f(ue);
    const float qv = fminf(fmaxf(val * inv_s, -448.f), 448.f);
    drow[w * 32 + lane] = (uint8_t)__nv_cvt_float_to_fp8(qv, __NV_SATFINITE, __NV_E4M3);
    if (lane == 0) drow[512 + w] = ue;
    if (tid < 16) drow[528 + tid] = 0;
}
inline cudaError_t pack_kv_mxfp8_544(const B* kv_bf16, uint8_t* dst, int local_valid, int local_pad,
                                     cudaStream_t s = nullptr) {
    if (local_valid < 0 || local_pad < local_valid) return cudaErrorInvalidValue;
    if (local_pad <= 0) return cudaSuccess;
    if (!kv_bf16 || !dst) return cudaErrorInvalidValue;
    k_pack_kv_mxfp8_544<<<local_pad, 512, 0, s>>>(kv_bf16, 512, dst, local_valid, local_pad);
    return cudaGetLastError();
}
// Decode current-chunk packed KV rows into the contiguous BF16 window buffer
// (rows [old, old+rows) of win). Bit-identical to quantize_inplace_fp8_grid.
static __global__ void k_decode_kv_mxfp8_bf16(const uint8_t* __restrict__ src,
                                              B* __restrict__ win, int old, int rows) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x * (blockDim.x >> 5) + warp;
    if (r >= rows) return;
    const uint8_t* srow = src + (size_t)r * KVAG8_ROW_BYTES;
    const float sc = kva8_ue8m0_to_f(srow[512 + (lane >> 1)]);
    const uint4 q = *reinterpret_cast<const uint4*>(srow + lane * 16);
    const uint32_t w[4] = {q.x, q.y, q.z, q.w};
    uint32_t ow[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j)
        kva8_decode_pair((uint16_t)(w[j >> 1] >> (16 * (j & 1))), sc, ow[j]);
    uint4* dst = reinterpret_cast<uint4*>(win + (size_t)(old + r) * 512 + lane * 16);
    dst[0] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
    dst[1] = make_uint4(ow[4], ow[5], ow[6], ow[7]);
}
// Decode current-chunk packed KV rows into win AND emit the 288 B NVFP4
// shadow from the same reconstructed BF16 registers (rows [0, old) come from
// win, rows [old, old+rows) from packed KV). Bit-identical to k_win_cur_fp4
// applied after quantize_inplace_fp8_grid.
static __global__ void k_win_cur_fp4_mxfp8(const uint8_t* __restrict__ kvp,
                                           B* __restrict__ win, uint8_t* __restrict__ dst,
                                           int old, int rows) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x * (blockDim.x >> 5) + warp;
    if (r >= old + rows) return;
    uint32_t raw[8];
    if (r < old) {
        const uint4* sp = reinterpret_cast<const uint4*>(win + (size_t)r * 512 + lane * 16);
        const uint4 u0 = sp[0], u1 = sp[1];
        raw[0] = u0.x; raw[1] = u0.y; raw[2] = u0.z; raw[3] = u0.w;
        raw[4] = u1.x; raw[5] = u1.y; raw[6] = u1.z; raw[7] = u1.w;
    } else {
        const uint8_t* srow = kvp + (size_t)(r - old) * KVAG8_ROW_BYTES;
        const float sc = kva8_ue8m0_to_f(srow[512 + (lane >> 1)]);
        const uint4 q = *reinterpret_cast<const uint4*>(srow + lane * 16);
        const uint32_t w[4] = {q.x, q.y, q.z, q.w};
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            kva8_decode_pair((uint16_t)(w[j >> 1] >> (16 * (j & 1))), sc, raw[j]);
        uint4* wd = reinterpret_cast<uint4*>(win + (size_t)r * 512 + lane * 16);
        wd[0] = make_uint4(raw[0], raw[1], raw[2], raw[3]);
        wd[1] = make_uint4(raw[4], raw[5], raw[6], raw[7]);
    }
    float v[16];
    float amax = 0.f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[2 * i] = __uint_as_float(raw[i] << 16);
        v[2 * i + 1] = __uint_as_float(raw[i] & 0xffff0000u);
        amax = fmaxf(amax, fmaxf(fabsf(v[2 * i]), fabsf(v[2 * i + 1])));
    }
    const uint8_t sb = fp4_scale_byte(amax);
    const float sc4 = fp4_scale_f32(sb);
    const uint32_t q0 = quant8_e2m1_div(v, sc4);
    const uint32_t q1 = quant8_e2m1_div(v + 8, sc4);
    uint8_t* out = dst + (size_t)r * ROW_BYTES;
    const int chunk = lane >> 1;
    const int off = chunk * 16 + (lane & 1) * 8;
    *reinterpret_cast<uint2*>(out + off) = make_uint2(q0, q1);
    out[256 + lane] = sb;
}
inline cudaError_t decode_win_cur_bf16_packed(const uint8_t* kv_packed, B* win, int old, int rows,
                                              cudaStream_t s = nullptr) {
    if (rows <= 0) return cudaSuccess;
    if (!kv_packed || !win || old < 0) return cudaErrorInvalidValue;
    int blocks = (rows + 7) / 8;
    k_decode_kv_mxfp8_bf16<<<blocks, 256, 0, s>>>(kv_packed, win, old, rows);
    return cudaGetLastError();
}
inline cudaError_t decode_win_cur_fp4_packed(const uint8_t* kv_packed, B* win, uint8_t* dst,
                                             int old, int rows, cudaStream_t s = nullptr) {
    if (rows <= 0) return cudaSuccess;
    if (!kv_packed || !win || !dst || old < 0) return cudaErrorInvalidValue;
    int blocks = (old + rows + 7) / 8;
    k_win_cur_fp4_mxfp8<<<blocks, 256, 0, s>>>(kv_packed, win, dst, old, rows);
    return cudaGetLastError();
}
} // namespace kvfp4

} // sp64
