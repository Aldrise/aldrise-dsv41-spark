#pragma once
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp16.h>
#include <cstddef>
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
__device__ __forceinline__ void copy16_l2_256(unsigned s, const B* p) {
    asm volatile("cp.async.cg.shared.global.L2::256B [%0],[%1],16;"::"r"(s),"l"(p):"memory");
}
__device__ __forceinline__ void commit() {
    asm volatile("cp.async.commit_group;":::"memory");
}
__device__ __forceinline__ void wait() {
    asm volatile("cp.async.wait_group 0;":::"memory");
}
template<int N>
__device__ __forceinline__ void wait_n() {
    asm volatile("cp.async.wait_group %0;"::"n"(N):"memory");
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
__device__ __forceinline__ unsigned long long pol_evict_first() {
    unsigned long long p;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
    return p;
}
__device__ __forceinline__ unsigned long long pol_evict_last() {
    unsigned long long p;
    asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
    return p;
}
__device__ __forceinline__ uint4 ldg128_hint(const void* p, unsigned long long pol) {
    uint4 v;
    asm volatile("ld.global.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(pol));
    return v;
}
__device__ __forceinline__ uint2 ldg64_hint(const void* p, unsigned long long pol) {
    uint2 v;
    asm volatile("ld.global.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
                 : "=r"(v.x), "=r"(v.y) : "l"(p), "l"(pol));
    return v;
}
__device__ __forceinline__ uint8_t ldg8_hint(const void* p, unsigned long long pol) {
    unsigned v;
    asm volatile("ld.global.L2::cache_hint.u8 %0, [%1], %2;"
                 : "=r"(v) : "l"(p), "l"(pol));
    return uint8_t(v);
}
__device__ __forceinline__ uint32_t e4m3_to_bf16x2_bc_sp64(uint8_t sb) {
    uint32_t h2;
    const uint16_t dup = uint16_t(sb) | (uint16_t(sb) << 8);
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(dup));
    const float f = __low2float(*reinterpret_cast<const __half2*>(&h2));
    uint32_t bf2;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(bf2) : "f"(f), "f"(f));
    return bf2;
}
__device__ __forceinline__ void e2m1x4_to_bf16x2_sp64(uint32_t nib4, uint32_t sc_bf2,
                                                      uint32_t& bf01, uint32_t& bf23) {
    const uint32_t sel = nib4 & 0x7777u;
    uint32_t hi4 = __byte_perm(0x3F3F3F00u, 0x40404040u, sel);
    const uint32_t lo4 = __byte_perm(0xC0800000u, 0xC0804000u, sel);
    const uint32_t sgn = __byte_perm(0x80808080u, 0x80808080u, nib4);
    hi4 |= (sgn << 7) & 0x80808080u;
    const uint32_t u01 = __byte_perm(lo4, hi4, 0x5140u);
    const uint32_t u23 = __byte_perm(lo4, hi4, 0x7362u);
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(bf01) : "r"(u01), "r"(sc_bf2));
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(bf23) : "r"(u23), "r"(sc_bf2));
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

template<bool LtLayout, bool MaskedSkip=false, bool Mxfp4Out=false, bool TrimTail=false, bool CompKvFp4=false, bool L2Hint=false>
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
    if constexpr (CompKvFp4 || L2Hint) {
        const unsigned long long pf = pol_evict_first();
        #pragma unroll
        for(int j=0;j<16;j++){
            int h=tid/64+4*j, chunk=tid%64;
            uint4 qv = ldg128_hint(query+(size_t(r)*64+h)*512+chunk*8, pf);
            *reinterpret_cast<uint4*>(raw+swizzle(h,chunk)) = qv;
        }
    } else {
        #pragma unroll
        for(int j=0;j<16;j++){
            int h=tid/64+4*j, chunk=tid%64;
            copy16(base+swizzle(h,chunk),query+(size_t(r)*64+h)*512+chunk*8);
        }
        commit();
    }
    if(tid<128){
        int i=pos-127+tid;
        int p=max(0,i)-win_lo;
        s.ptr[tid]=win+size_t(p<0?0:p)*512;
        unsigned mask=__ballot_sync(~0u,i>=0);
        if(!lane) s.mask[w]=mask;
    }
    const bool has_ids=indices!=nullptr;
    const uint8_t* cache_fp4 = reinterpret_cast<const uint8_t*>(cache);
    #pragma unroll
    for(int j=0;j<512;j+=256){
        int k=has_ids?indices[size_t(r)*512+j+tid]:-1;
        if constexpr (CompKvFp4)
            s.ptr[128+j+tid]=reinterpret_cast<const B*>(k<0 ? cache_fp4 : (cache_fp4 + size_t(k)*288u));
        else
            s.ptr[128+j+tid]=k<0?win:cache+size_t(k)*512;
        unsigned mask=__ballot_sync(~0u,k>=0);
        if(!lane) s.mask[4+j/32+w]=mask;
    }
    if constexpr (!CompKvFp4 && !L2Hint) wait();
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
    const unsigned long long pl_kv = CompKvFp4 ? pol_evict_last() : 0ull;
    auto gather=[&](int t){
        if constexpr (CompKvFp4) {
            if (t >= 8) {
                // Cooperative 1x unpack: 256 threads decode 16 keys x 288 B NVFP4 (2 blocks/thread)
                // directly into swizzled BF16 s.kv[t&3] -> stock ldmatrix.x4 + mma.bf16 (0 bit diffs).
                unsigned char* dst_kv = s.kv[t & 3];
                #pragma unroll
                for (int u = 0; u < 2; ++u) {
                    const int bi = tid + u * 256;
                    const int key = bi >> 5;
                    const int b16 = bi & 31;
                    const uint8_t* rp_row = reinterpret_cast<const uint8_t*>(s.ptr[t * 16 + key]);
                    const uint2 nibw = ldg64_hint(rp_row + b16 * 8, pl_kv);
                    const uint8_t sb = ldg8_hint(rp_row + 256 + b16, pl_kv);
                    const uint32_t sc = e4m3_to_bf16x2_bc_sp64(sb);
                    uint4 v0, v1;
                    e2m1x4_to_bf16x2_sp64(nibw.x,       sc, v0.x, v0.y);
                    e2m1x4_to_bf16x2_sp64(nibw.x >> 16, sc, v0.z, v0.w);
                    e2m1x4_to_bf16x2_sp64(nibw.y,       sc, v1.x, v1.y);
                    e2m1x4_to_bf16x2_sp64(nibw.y >> 16, sc, v1.z, v1.w);
                    *reinterpret_cast<uint4*>(dst_kv + swizzle(key, b16 * 2))     = v0;
                    *reinterpret_cast<uint4*>(dst_kv + swizzle(key, b16 * 2 + 1)) = v1;
                }
                return;
            }
        }
        unsigned dst=base+(t%4)*16384;
        #pragma unroll
        for(int j=0;j<4;j++){
            int key=tid/64+j*4, chunk=tid%64;
            copy16(dst+goff[j],s.ptr[t*16+key]+chunk*8);
        }
        commit();
    };
    // Warm L2 for a future CTA while the present query is resident.
    if constexpr (!L2Hint) {
        if(r+32<rows){
            #pragma unroll
            for(int j=0;j<2;j++){
                const B* p=query+size_t(r+32)*32768+64*(tid+j*256);
                asm volatile("prefetch.global.L2 [%0];"::"l"(p));
            }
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

// ==================== Wave 73: High-Occupancy 16-Warp (512-Thread) SP-64 ====================
// Eliminates the REG=252 register-starvation wall (150+ PV MOVs/tile & 2 warps/partition)
// by splitting dim=512 across 4 warps/head-group (128 dims/warp -> q[8]=32 regs, acc[16][4]=64 regs
// -> <=128 regs/thread, 4 warps/SM-partition = 2x warp occupancy, 0 spills, 2x faster epilogue).
// Also adds: L2::evict_first on single-use Q, cp.async.L2::256B on comp_kv, wait_group<1>
// prologue overlap, split f0/f1 conditional O-rescale interleaved inside PV HMMA, 8-warp-only
// Softmax interleaved with PV (d4=2,3 run pure PV), tile_mask==0xFFFFu elision, grown exp2f skip,
// and exact vlo/vhi tile bounds.
struct alignas(128) Shared512 {
    alignas(128) unsigned char kv[4][16384]; // 65,536 B (reused for Q bootstrap & epilogue scratch)
    int32_t idx[512];                        //  2,048 B
    unsigned mask[20];                       //     80 B
    float4 score[2][4][6][32];               // 24,576 B
    uint2 prob[2][8][32];                    //  4,096 B
    float alpha[2][8][8];                    //    512 B
    float norm[8][8];                        //    256 B
    alignas(8) size_t cs_off;                //      8 B
};
static_assert(offsetof(Shared512, norm) >= 65536, "Shared512 epilogue scratch must not alias norm");
static_assert(sizeof(Shared512) <= 98304, "Shared512 must fit inside 96 KiB SMEM");

template<bool LtLayout, bool MaskedSkip=true, bool TrimTail=true, bool L2Hint=true>
__global__ __launch_bounds__(512, 1)
void attn_w73_512(const B* __restrict__ query, const B* __restrict__ win, const B* __restrict__ cache,
                  const int* __restrict__ indices, const float* __restrict__ sink,
                  const float* __restrict__ freq, int rows, aldrise_dsv41::V2RowPos rp,
                  uint8_t* __restrict__ out, uint8_t* __restrict__ scales, int win_lo) {
    extern __shared__ __align__(128) unsigned char raw[];
    Shared512& s = *reinterpret_cast<Shared512*>(raw);
    const int r = blockIdx.x;
    const int pos = rp.pos(r);
    const int tid = threadIdx.x;
    const int w = tid >> 5;
    const int lane = tid & 31;
    const int g = w >> 2;       // 0..3 (16 heads per group)
    const int d4 = w & 3;       // 0..3 (128 dims per warp)
    const int a = lane >> 2;    // 0..7
    const int b = lane & 3;     // 0..3
    const unsigned base = smaddr(raw);
    if (tid == 0) s.cs_off = size_t(pos) * rotary;

    // 1. Bootstrap Q (64 KiB across 512 threads = 8 x 16B per thread).
    const int q_chunk = tid & 63;
    const int q_h0 = tid >> 6; // 0..7
    if constexpr (L2Hint) {
        const unsigned long long pf = pol_evict_first();
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int h = q_h0 + 8 * j;
            const uint4 qv = ldg128_hint(query + (size_t(r) * 64 + h) * 512 + q_chunk * 8, pf);
            *reinterpret_cast<uint4*>(raw + swizzle(h, q_chunk)) = qv;
        }
    } else {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int h = q_h0 + 8 * j;
            copy16(base + swizzle(h, q_chunk), query + (size_t(r) * 64 + h) * 512 + q_chunk * 8);
        }
        commit();
    }

    // Build causal window mask (warps 0..3) and top-512 compressed IDs + mask (all 16 warps).
    if (tid < 128) {
        const int i = pos - 127 + tid;
        const unsigned m = __ballot_sync(~0u, i >= 0);
        if (!lane) s.mask[w] = m;
    }
    const bool has_ids = (indices != nullptr);
    {
        const int k = has_ids ? __ldg(indices + size_t(r) * 512 + tid) : -1;
        s.idx[tid] = k;
        const unsigned m = __ballot_sync(~0u, k >= 0);
        if (!lane) s.mask[4 + w] = m;
    }
    if constexpr (!L2Hint) wait();
    __syncthreads();

    // Load Q fragments q[8] (16 heads x 128 dims = 32 regs).
    const unsigned ld  = base + swizzle(lane & 15, d4 * 16 + (lane >> 4));
    const unsigned ldK = base + swizzle((lane & 7) + (lane >> 4) * 8, d4 * 16 + ((lane >> 3) & 1));
    uint4 q[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j)
        q[j] = matrix<false>((ld ^ ((j & 3) * 32)) + g * 16384 + (j >> 2) * 128);
    __syncthreads();

    // Exact active tile range [vlo, T).
    int vlo = (pos >= 127) ? 0 : ((127 - pos) >> 4);
    if (vlo > 7) vlo = 7;
    int T = (MaskedSkip && !has_ids) ? 8 : 40;
    if constexpr (TrimTail) {
        if (has_ids) {
            int end = 20;
            while (end > 4 && s.mask[end - 1] == 0u) --end;
            int vhi = 2 * end;
            if (vhi > 8 && ((s.mask[end - 1] >> 16) == 0u)) --vhi;
            T = max(8, min(40, vhi));
        }
    }

    const int g_chunk = tid & 63;
    const int g_k0 = tid >> 6; // 0..7
    const unsigned goff0 = swizzle(g_k0, g_chunk);
    const unsigned goff1 = swizzle(g_k0 + 8, g_chunk);
    auto gather = [&](int t) {
        const unsigned dst = base + unsigned(t & 3) * 16384u;
        if (t < 8) {
            const int i0 = pos - 127 + t * 16 + g_k0;
            const int p0 = max(0, i0) - win_lo;
            const int i1 = i0 + 8;
            const int p1 = max(0, i1) - win_lo;
            copy16(dst + goff0, win + size_t(p0 < 0 ? 0 : p0) * 512 + g_chunk * 8);
            copy16(dst + goff1, win + size_t(p1 < 0 ? 0 : p1) * 512 + g_chunk * 8);
        } else {
            const int k0 = s.idx[(t - 8) * 16 + g_k0];
            const int k1 = s.idx[(t - 8) * 16 + g_k0 + 8];
            const B* src0 = (k0 < 0 ? win : cache + size_t(k0) * 512) + g_chunk * 8;
            const B* src1 = (k1 < 0 ? win : cache + size_t(k1) * 512) + g_chunk * 8;
            copy16_l2_256(dst + goff0, src0);
            copy16_l2_256(dst + goff1, src1);
        }
        commit();
    };

    // Prime 2-stage async pipeline; wait_group<1> lets QK(vlo) overlap gather(vlo+1).
    gather(vlo);
    if (vlo + 1 < T) gather(vlo + 1);

    // Forward RoPE on rotary tail dims 448..511 (only d4 == 3, j = 4..7).
    if (d4 == 3) {
        const float2* cs = reinterpret_cast<const float2*>(freq + size_t(pos) * rotary);
        #pragma unroll
        for (int j = 4; j < 8; ++j) {
            const float2 c0 = cs[(j - 4) * 8 + b];
            const float2 c1 = cs[(j - 4) * 8 + b + 4];
            uint4& v = q[j];
            v.x = rotate(v.x, c0); v.y = rotate(v.y, c0);
            v.z = rotate(v.z, c1); v.w = rotate(v.w, c1);
        }
    }

    float acc[16][4] = {};
    float mx = -1.e30f;
    float sum = 0.f;

    auto pv_only = [&](int t) {
        const int pslot = t & 1;
        const uint2 p0 = s.prob[pslot][g * 2][lane];
        const uint2 p1 = s.prob[pslot][g * 2 + 1][lane];
        const uint4 p = make_uint4(p0.x, p1.x, p0.y, p1.y);
        const float f0 = s.alpha[pslot][g * 2][a];
        const float f1 = s.alpha[pslot][g * 2 + 1][a];
        const bool u0 = __any_sync(~0u, f0 != 1.f);
        const bool u1 = __any_sync(~0u, f1 != 1.f);
        const unsigned kv_off = unsigned(t & 3) * 16384u;
        #pragma unroll
        for (int j0 = 0; j0 < 8; j0 += 2) {
            const uint4 v0 = matrix<true>((ld ^ ((j0 & 3) * 32)) + kv_off + (j0 >> 2) * 128);
            const uint4 v1 = matrix<true>((ld ^ (((j0 + 1) & 3) * 32)) + kv_off + ((j0 + 1) >> 2) * 128);
            if (u0) {
                acc[j0 * 2][0] *= f0;     acc[j0 * 2][1] *= f0;
                acc[j0 * 2 + 1][0] *= f0; acc[j0 * 2 + 1][1] *= f0;
                acc[j0 * 2 + 2][0] *= f0; acc[j0 * 2 + 2][1] *= f0;
                acc[j0 * 2 + 3][0] *= f0; acc[j0 * 2 + 3][1] *= f0;
            }
            if (u1) {
                acc[j0 * 2][2] *= f1;     acc[j0 * 2][3] *= f1;
                acc[j0 * 2 + 1][2] *= f1; acc[j0 * 2 + 1][3] *= f1;
                acc[j0 * 2 + 2][2] *= f1; acc[j0 * 2 + 2][3] *= f1;
                acc[j0 * 2 + 3][2] *= f1; acc[j0 * 2 + 3][3] *= f1;
            }
            mma(acc[j0 * 2],     p, v0.x, v0.y);
            mma(acc[j0 * 2 + 1], p, v0.z, v0.w);
            mma(acc[j0 * 2 + 2], p, v1.x, v1.y);
            mma(acc[j0 * 2 + 3], p, v1.z, v1.w);
        }
    };

    if (vlo + 1 < T) wait_n<1>();
    else             wait_n<0>();
    __syncthreads();

    constexpr float kLog2Scale = log2e * 0.044194173824f;
    const int sw = g * 2 + d4; // valid when d4 < 2

    #pragma unroll 2
    for (int t = vlo; t < T; ++t) {
        const int slot = t & 1;
        const unsigned kv_off = unsigned(t & 3) * 16384u;
        float z[2][4] = {};
        #pragma unroll
        for (int j0 = 0; j0 < 8; j0 += 4) {
            uint4 ks[4];
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int j = j0 + u;
                ks[u] = matrix<false>((ldK ^ ((j & 3) * 32)) + kv_off + (j >> 2) * 128);
            }
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int j = j0 + u;
                const uint4 k = ks[u];
                mma(z[0], q[j], k.x, k.y);
                mma(z[1], q[j], k.z, k.w);
            }
        }
        const float4 lo = make_float4(z[0][0], z[0][1], z[1][0], z[1][1]);
        const float4 hi = make_float4(z[0][2], z[0][3], z[1][2], z[1][3]);
        float4 own = {};
        if (d4 == 0) {
            s.score[slot][g][0][lane] = hi;
            own = lo;
        } else if (d4 == 1) {
            s.score[slot][g][1][lane] = lo;
            own = hi;
        } else if (d4 == 2) {
            s.score[slot][g][2][lane] = lo;
            s.score[slot][g][3][lane] = hi;
        } else {
            s.score[slot][g][4][lane] = lo;
            s.score[slot][g][5][lane] = hi;
        }
        wait_n<0>();
        __syncthreads();
        if (t + 2 < T) gather(t + 2);

        if (d4 >= 2) {
            if (t > vlo) pv_only(t - 1);
        } else {
            // d4 == 0 (heads 0..7) or d4 == 1 (heads 8..15):
            // Compute Softmax(t) interleaved with PV(t-1) HMMA so MUFU.EX2 hides behind TC.
            const float4 v1 = s.score[slot][g][d4 == 0 ? 1 : 0][lane];
            const float4 v2 = s.score[slot][g][d4 == 0 ? 2 : 3][lane];
            const float4 v3 = s.score[slot][g][d4 == 0 ? 4 : 5][lane];
            float sc[4] = {
                (own.x + v1.x) + (v2.x + v3.x),
                (own.y + v1.y) + (v2.y + v3.y),
                (own.z + v1.z) + (v2.z + v3.z),
                (own.w + v1.w) + (v2.w + v3.w)
            };
            const unsigned tile_mask = (s.mask[t >> 1] >> ((t & 1) << 4)) & 0xFFFFu;
            if (tile_mask == 0xFFFFu) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) sc[i] *= kLog2Scale;
            } else {
                const unsigned valid = tile_mask >> (2 * b);
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                    sc[i] = (valid & (1u << ((i >> 1) * 8 + (i & 1))))
                                ? (sc[i] * kLog2Scale)
                                : -CUDART_INF_F;
            }
            float m = fmaxf(fmaxf(sc[0], sc[1]), fmaxf(sc[2], sc[3]));
            m = fmaxf(m, __shfl_xor_sync(~0u, m, 2));
            m = fmaxf(m, __shfl_xor_sync(~0u, m, 1));
            const float prev = mx;
            mx = fmaxf(mx, m);
            const float f = exp2f(prev - mx);
            if (t > vlo) {
                const int pslot = (t - 1) & 1;
                const uint2 p0 = s.prob[pslot][g * 2][lane];
                const uint2 p1 = s.prob[pslot][g * 2 + 1][lane];
                const uint4 p = make_uint4(p0.x, p1.x, p0.y, p1.y);
                const float f0 = s.alpha[pslot][g * 2][a];
                const float f1 = s.alpha[pslot][g * 2 + 1][a];
                const bool u0 = __any_sync(~0u, f0 != 1.f);
                const bool u1 = __any_sync(~0u, f1 != 1.f);
                const unsigned pkv_off = unsigned((t - 1) & 3) * 16384u;
                #pragma unroll
                for (int j0 = 0; j0 < 8; j0 += 2) {
                    const uint4 v0 = matrix<true>((ld ^ ((j0 & 3) * 32)) + pkv_off + (j0 >> 2) * 128);
                    const uint4 v1m = matrix<true>((ld ^ (((j0 + 1) & 3) * 32)) + pkv_off + ((j0 + 1) >> 2) * 128);
                    if (u0) {
                        acc[j0 * 2][0] *= f0;     acc[j0 * 2][1] *= f0;
                        acc[j0 * 2 + 1][0] *= f0; acc[j0 * 2 + 1][1] *= f0;
                        acc[j0 * 2 + 2][0] *= f0; acc[j0 * 2 + 2][1] *= f0;
                        acc[j0 * 2 + 3][0] *= f0; acc[j0 * 2 + 3][1] *= f0;
                    }
                    if (u1) {
                        acc[j0 * 2][2] *= f1;     acc[j0 * 2][3] *= f1;
                        acc[j0 * 2 + 1][2] *= f1; acc[j0 * 2 + 1][3] *= f1;
                        acc[j0 * 2 + 2][2] *= f1; acc[j0 * 2 + 2][3] *= f1;
                        acc[j0 * 2 + 3][2] *= f1; acc[j0 * 2 + 3][3] *= f1;
                    }
                    mma(acc[j0 * 2],     p, v0.x, v0.y);
                    mma(acc[j0 * 2 + 1], p, v0.z, v0.w);
                    // One SFU exp2f interleaved per 4 HMMAs!
                    sc[j0 >> 1] = exp2f(sc[j0 >> 1] - mx);
                    mma(acc[j0 * 2 + 2], p, v1m.x, v1m.y);
                    mma(acc[j0 * 2 + 3], p, v1m.z, v1m.w);
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 4; ++i) sc[i] = exp2f(sc[i] - mx);
            }
            const float tsum = (sc[0] + sc[1]) + (sc[2] + sc[3]);
            sum = sum * f + tsum;
            s.prob[slot][sw][lane] = make_uint2(pack(sc[0], sc[1]), pack(sc[2], sc[3]));
            if (!b) s.alpha[slot][sw][a] = f;
        }
    }

    if (d4 < 2) {
        sum += __shfl_xor_sync(~0u, sum, 2);
        sum += __shfl_xor_sync(~0u, sum, 1);
        if (!b) s.norm[sw][a] = 1.f / (sum + exp2f(sink[sw * 8 + a] * log2e - mx));
    }
    __syncthreads();
    pv_only(T - 1);
    __syncthreads();

    // Fast 16-warp FP8 epilogue (4 blocks/warp = 2x fewer ops/thread, 100% coalesced).
    const size_t cs_off_e = *reinterpret_cast<const volatile size_t*>(&s.cs_off);
    const float2* cs = reinterpret_cast<const float2*>(freq + cs_off_e);
    uint16_t* tmp = reinterpret_cast<uint16_t*>(raw) + w * 1024;
    uint8_t* sf = raw + 32768 + w * 64;
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const float inv = s.norm[2 * g + h][a];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 x[4];
            float am = 1.e-4f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float* vv = acc[j * 4 + i] + 2 * h;
                unsigned y = pack(vv[0] * inv, vv[1] * inv);
                if (j >= 2 && d4 == 3) {
                    const float2 c = cs[(j - 2) * 16 + i * 4 + b];
                    y = rotate(y, make_float2(c.x, -c.y));
                }
                x[i] = unpack(y);
                am = fmaxf(am, fmaxf(fabsf(x[i].x), fabsf(x[i].y)));
            }
            am = fmaxf(am, __shfl_xor_sync(~0u, am, 1));
            am = fmaxf(am, __shfl_xor_sync(~0u, am, 2));
            const unsigned e = (__float_as_uint(am * (1.f / 448.f)) + 0x7fffffu) >> 23;
            if (!b) sf[(h * 8 + a) * 4 + j] = uint8_t(e);
            const float mul = __uint_as_float((254u - e) << 23);
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                tmp[(h * 8 + a) * 64 + ((j * 16 + i * 4 + b) ^ (a * 8))] =
                    __nv_cvt_float2_to_fp8x2(make_float2(x[i].x * mul, x[i].y * mul),
                                             __NV_SATFINITE, __NV_E4M3);
        }
    }
    __syncwarp();
    const unsigned long long policy = pol_evict_first();
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int row = (lane >> 3) + j * 4;
        const int c = lane & 7;
        uint4* p = reinterpret_cast<uint4*>(out) +
                   ((size_t)r * 64 + g * 16 + row) * 32 + d4 * 8 + c;
        const uint4 v = reinterpret_cast<const uint4*>(tmp)[row * 8 + (c ^ (row & 7))];
        asm volatile("st.global.L2::cache_hint.v4.u32 [%0],{%1,%2,%3,%4},%5;"
                     :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(policy) : "memory");
    }
    if (lane < 16) {
        const int head = g * 16 + lane;
        const int c = d4 * 4;
        const int off = LtLayout
            ? (head / 8) * ((rows + 127) / 128) * 128 * 128 + lt_scale(r, (head % 8) * 16 + c, 4096)
            : (r * 64 + head) * 16 + c;
        *reinterpret_cast<unsigned*>(scales + off) = reinterpret_cast<const unsigned*>(sf)[lane];
    }
}

// ==================== Wave 73: Strict 0-ULP Upgraded 8-Warp SP-64 ====================
// Keeps the exact stock 256+256 K-reduction tree (literal 0-ULP bit-exact vs stock attn)
// while adding: split f0/f1 interleaved rescale inside PV, tile_mask==0xFFFFu elision,
// grown exp2f skip, wait_group<1> prologue overlap, L2::evict_first Q, L2::256B comp_kv,
// compact int32_t idx[512], and exact vlo/vhi tile bounds.
struct alignas(128) Shared256Opt {
    alignas(128) unsigned char kv[4][16384];
    int32_t idx[512];
    unsigned mask[20];
    float4 score[2][8][32];
    uint2 prob[2][8][32];
    float alpha[2][8][8];
    float norm[8][8];
    alignas(8) size_t cs_off;
};
static_assert(offsetof(Shared256Opt, norm) >= 65536, "Shared256Opt epilogue alias");
static_assert(sizeof(Shared256Opt) <= 98304, "Shared256Opt fits in 96 KiB SMEM");

template<bool LtLayout, bool MaskedSkip=true, bool TrimTail=true, bool L2Hint=true>
__global__ __launch_bounds__(256, 1)
void attn_w73_256(const B* __restrict__ query, const B* __restrict__ win, const B* __restrict__ cache,
                  const int* __restrict__ indices, const float* __restrict__ sink,
                  const float* __restrict__ freq, int rows, aldrise_dsv41::V2RowPos rp,
                  uint8_t* __restrict__ out, uint8_t* __restrict__ scales, int win_lo) {
    extern __shared__ __align__(128) unsigned char raw[];
    Shared256Opt& s = *reinterpret_cast<Shared256Opt*>(raw);
    const int r = blockIdx.x, pos = rp.pos(r), tid = threadIdx.x;
    const int w = tid >> 5, lane = tid & 31, g = w >> 1, half = w & 1, a = lane >> 2, b = lane & 3;
    const unsigned base = smaddr(raw);
    if (tid == 0) s.cs_off = size_t(pos) * rotary;

    if constexpr (L2Hint) {
        const unsigned long long pf = pol_evict_first();
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int h = (tid >> 6) + 4 * j, chunk = tid & 63;
            const uint4 qv = ldg128_hint(query + (size_t(r) * 64 + h) * 512 + chunk * 8, pf);
            *reinterpret_cast<uint4*>(raw + swizzle(h, chunk)) = qv;
        }
    } else {
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int h = (tid >> 6) + 4 * j, chunk = tid & 63;
            copy16(base + swizzle(h, chunk), query + (size_t(r) * 64 + h) * 512 + chunk * 8);
        }
        commit();
    }
    if (tid < 128) {
        const int i = pos - 127 + tid;
        const unsigned m = __ballot_sync(~0u, i >= 0);
        if (!lane) s.mask[w] = m;
    }
    const bool has_ids = (indices != nullptr);
    #pragma unroll
    for (int j = 0; j < 512; j += 256) {
        const int k = has_ids ? __ldg(indices + size_t(r) * 512 + j + tid) : -1;
        s.idx[j + tid] = k;
        const unsigned m = __ballot_sync(~0u, k >= 0);
        if (!lane) s.mask[4 + (j >> 5) + w] = m;
    }
    if constexpr (!L2Hint) wait();
    __syncthreads();

    const unsigned ld  = base + swizzle(lane & 15, half * 32 + (lane >> 4));
    const unsigned ldK = base + swizzle((lane & 7) + (lane >> 4) * 8, half * 32 + ((lane >> 3) & 1));
    uint4 q[16];
    #pragma unroll
    for (int j = 0; j < 16; ++j)
        q[j] = matrix<false>((ld ^ ((j & 3) * 32)) + g * 16384 + (j >> 2) * 128);
    __syncthreads();

    int vlo = (pos >= 127) ? 0 : ((127 - pos) >> 4);
    if (vlo > 7) vlo = 7;
    int T = (MaskedSkip && !has_ids) ? 8 : 40;
    if constexpr (TrimTail) {
        if (has_ids) {
            int end = 20;
            while (end > 4 && s.mask[end - 1] == 0u) --end;
            int vhi = 2 * end;
            if (vhi > 8 && ((s.mask[end - 1] >> 16) == 0u)) --vhi;
            T = max(8, min(40, vhi));
        }
    }

    unsigned goff[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) goff[j] = swizzle((tid >> 6) + j * 4, tid & 63);
    const int g_chunk = tid & 63;
    const int g_k0 = tid >> 6;
    auto gather = [&](int t) {
        const unsigned dst = base + unsigned(t & 3) * 16384u;
        if (t < 8) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int key = g_k0 + j * 4;
                const int i = pos - 127 + t * 16 + key;
                const int p = max(0, i) - win_lo;
                copy16(dst + goff[j], win + size_t(p < 0 ? 0 : p) * 512 + g_chunk * 8);
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int key = g_k0 + j * 4;
                const int k = s.idx[(t - 8) * 16 + key];
                const B* src = (k < 0 ? win : cache + size_t(k) * 512) + g_chunk * 8;
                copy16_l2_256(dst + goff[j], src);
            }
        }
        commit();
    };

    gather(vlo);
    if (vlo + 1 < T) gather(vlo + 1);
    if (half) {
        const float2* cs = reinterpret_cast<const float2*>(freq + size_t(pos) * rotary);
        #pragma unroll
        for (int j = 12; j < 16; ++j) {
            const float2 c0 = cs[(j - 12) * 8 + b], c1 = cs[(j - 12) * 8 + b + 4];
            uint4& v = q[j];
            v.x = rotate(v.x, c0); v.y = rotate(v.y, c0);
            v.z = rotate(v.z, c1); v.w = rotate(v.w, c1);
        }
    }

    float acc[32][4] = {};
    float mx = -1.e30f, sum = 0.f;
    auto pv = [&](int t) {
        const int slot = t & 1;
        const uint2 p0 = s.prob[slot][g * 2][lane], p1 = s.prob[slot][g * 2 + 1][lane];
        const uint4 p = make_uint4(p0.x, p1.x, p0.y, p1.y);
        const float f0 = s.alpha[slot][g * 2][a], f1 = s.alpha[slot][g * 2 + 1][a];
        const bool u0 = __any_sync(~0u, f0 != 1.f);
        const bool u1 = __any_sync(~0u, f1 != 1.f);
        const unsigned kv_off = unsigned(t & 3) * 16384u;
        #pragma unroll
        for (int j0 = 0; j0 < 16; j0 += 2) {
            const uint4 v0 = matrix<true>((ld ^ ((j0 & 3) * 32)) + kv_off + (j0 >> 2) * 128);
            const uint4 v1 = matrix<true>((ld ^ (((j0 + 1) & 3) * 32)) + kv_off + ((j0 + 1) >> 2) * 128);
            if (u0) {
                acc[j0 * 2][0] *= f0;     acc[j0 * 2][1] *= f0;
                acc[j0 * 2 + 1][0] *= f0; acc[j0 * 2 + 1][1] *= f0;
                acc[j0 * 2 + 2][0] *= f0; acc[j0 * 2 + 2][1] *= f0;
                acc[j0 * 2 + 3][0] *= f0; acc[j0 * 2 + 3][1] *= f0;
            }
            if (u1) {
                acc[j0 * 2][2] *= f1;     acc[j0 * 2][3] *= f1;
                acc[j0 * 2 + 1][2] *= f1; acc[j0 * 2 + 1][3] *= f1;
                acc[j0 * 2 + 2][2] *= f1; acc[j0 * 2 + 2][3] *= f1;
                acc[j0 * 2 + 3][2] *= f1; acc[j0 * 2 + 3][3] *= f1;
            }
            mma(acc[j0 * 2],     p, v0.x, v0.y);
            mma(acc[j0 * 2 + 1], p, v0.z, v0.w);
            mma(acc[j0 * 2 + 2], p, v1.x, v1.y);
            mma(acc[j0 * 2 + 3], p, v1.z, v1.w);
        }
    };

    if (vlo + 1 < T) wait_n<1>();
    else             wait_n<0>();
    __syncthreads();

    constexpr float kLog2Scale = log2e * 0.044194173824f;
    #pragma unroll 2
    for (int t = vlo; t < T; ++t) {
        const int slot = t & 1;
        const unsigned kv_off = unsigned(t & 3) * 16384u;
        float z[2][4] = {};
        #pragma unroll
        for (int j0 = 0; j0 < 16; j0 += 4) {
            uint4 ks[4];
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int j = j0 + u;
                ks[u] = matrix<false>((ldK ^ ((j & 3) * 32)) + kv_off + (j >> 2) * 128);
            }
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int j = j0 + u;
                const uint4 k = ks[u];
                mma(z[0], q[j], k.x, k.y);
                mma(z[1], q[j], k.z, k.w);
            }
        }
        const float4 lo = make_float4(z[0][0], z[0][1], z[1][0], z[1][1]);
        const float4 hi = make_float4(z[0][2], z[0][3], z[1][2], z[1][3]);
        s.score[slot][w][lane] = half ? lo : hi;
        const float4 own = half ? hi : lo;
        wait_n<0>();
        __syncthreads();
        if (t + 2 < T) gather(t + 2);
        if (t > vlo) pv(t - 1);
        const float4 v = s.score[slot][w ^ 1][lane];
        float sc[4] = {v.x + own.x, v.y + own.y, v.z + own.z, v.w + own.w};
        const unsigned tile_mask = (s.mask[t >> 1] >> ((t & 1) << 4)) & 0xFFFFu;
        if (tile_mask == 0xFFFFu) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) sc[i] *= kLog2Scale;
        } else {
            const unsigned valid = tile_mask >> (2 * b);
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                sc[i] = (valid & (1u << ((i >> 1) * 8 + (i & 1))))
                            ? (sc[i] * kLog2Scale)
                            : -CUDART_INF_F;
        }
        float m = fmaxf(fmaxf(sc[0], sc[1]), fmaxf(sc[2], sc[3]));
        m = fmaxf(m, __shfl_xor_sync(~0u, m, 2));
        m = fmaxf(m, __shfl_xor_sync(~0u, m, 1));
        const float prev = mx;
        const bool grown = (m > prev);
        mx = grown ? m : prev;
        const float f = grown ? exp2f(prev - mx) : 1.f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) sc[i] = exp2f(sc[i] - mx);
        const float tsum = (sc[0] + sc[1]) + (sc[2] + sc[3]);
        sum = sum * f + tsum;
        s.prob[slot][w][lane] = make_uint2(pack(sc[0], sc[1]), pack(sc[2], sc[3]));
        if (!b) s.alpha[slot][w][a] = f;
    }
    sum += __shfl_xor_sync(~0u, sum, 2);
    sum += __shfl_xor_sync(~0u, sum, 1);
    if (!b) s.norm[w][a] = 1.f / (sum + exp2f(sink[w * 8 + a] * log2e - mx));
    __syncthreads();
    pv(T - 1);
    __syncthreads();

    const size_t cs_off_e = *reinterpret_cast<const volatile size_t*>(&s.cs_off);
    const float2* cs = reinterpret_cast<const float2*>(freq + cs_off_e);
    uint16_t* tmp = reinterpret_cast<uint16_t*>(raw) + w * 2048;
    uint8_t* sf = raw + 32768 + w * 128;
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const float inv = s.norm[2 * g + h][a];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float2 x[4];
            float am = 1.e-4f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float* vv = acc[j * 4 + i] + 2 * h;
                unsigned y = pack(vv[0] * inv, vv[1] * inv);
                if (j >= 6 && half) {
                    const float2 c = cs[(j - 6) * 16 + i * 4 + b];
                    y = rotate(y, make_float2(c.x, -c.y));
                }
                x[i] = unpack(y);
                am = fmaxf(am, fmaxf(fabsf(x[i].x), fabsf(x[i].y)));
            }
            am = fmaxf(am, __shfl_xor_sync(~0u, am, 1));
            am = fmaxf(am, __shfl_xor_sync(~0u, am, 2));
            const unsigned e = (__float_as_uint(am * (1.f / 448.f)) + 0x7fffffu) >> 23;
            if (!b) sf[(h * 8 + a) * 8 + j] = uint8_t(e);
            const float mul = __uint_as_float((254u - e) << 23);
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                tmp[(h * 8 + a) * 128 + ((j * 16 + i * 4 + b) ^ (a * 8))] =
                    __nv_cvt_float2_to_fp8x2(make_float2(x[i].x * mul, x[i].y * mul),
                                             __NV_SATFINITE, __NV_E4M3);
        }
    }
    __syncwarp();
    const unsigned long long policy = pol_evict_first();
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int h = (lane >> 4) + j * 2;
        const int c = lane & 15;
        uint4* p = reinterpret_cast<uint4*>(out) + (size_t(r) * 64 + g * 16 + h) * 32 + half * 16 + c;
        const uint4 v = reinterpret_cast<const uint4*>(tmp)[h * 16 + (c ^ (h & 7))];
        asm volatile("st.global.L2::cache_hint.v4.u32 [%0],{%1,%2,%3,%4},%5;"
                     :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(policy) : "memory");
    }
    const int h = lane >> 1, c = (lane & 1) * 4 + half * 8;
    const int head = g * 16 + h;
    const int off = LtLayout
        ? (head / 8) * ((rows + 127) / 128) * 128 * 128 + lt_scale(r, (head % 8) * 16 + c, 4096)
        : (r * 64 + head) * 16 + c;
    *reinterpret_cast<unsigned*>(scales + off) = reinterpret_cast<const unsigned*>(sf)[lane];
}

// ==================== Wave 73 Round 2: Strict 0-ULP Interleaved + TMA SP-64 ====================
// Hardware clock64() breakdown on Blackwell SM120/SM121 proved:
//   - Stock 256-thr QK already hits 95-96% of the 1024 FLOPs/clk/SM BF16->FP32 TC floor (42.6k vs 40.96k cyc).
//   - 44k+ cycles/CTA were exposed non-TC overhead: gather (18.2k), Softmax (9.5k), PV_resc (4.9k), prologue (11.7k).
// attn_w73_r2_256 keeps the EXACT 0-ULP stock 256+256 K-split and running-max math (0/134,217,728 bit diffs,
// STACK:0), while interleaving gather(t+2), all 4 stages of Softmax(t), and software-pipelined u0/u1 PV_resc
// directly inside PV(t-1)'s BatchV2 HMMA loop so LSU/FP32/SFU execute behind TC.
//   Mode 3 (UseTma=false): cp.async.cg swizzled stages (129.6k vs 145.0k cyc = -10.6%, 0-ULP, STACK:0).
//   Mode 4 (UseTma=true) : 8-warp 1D TMA cp.async.bulk (1024 B/key) into conflict-free 1040 B padded stride (0-ULP, STACK:0).
__device__ __forceinline__ void r2_mbar_init(unsigned smem_addr, uint32_t count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_addr), "r"(count) : "memory");
}
__device__ __forceinline__ void r2_mbar_expect_tx(unsigned smem_addr, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_addr), "r"(bytes) : "memory");
}
__device__ __forceinline__ void r2_mbar_wait(unsigned smem_addr, uint32_t phase) {
    asm volatile(
        "{\n\t.reg .pred P1;\n\t"
        "R2_MBAR_WAIT:\n\t"
        "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n\t"
        "@!P1 bra R2_MBAR_WAIT;\n\t}\n\t"
        :: "r"(smem_addr), "r"(phase) : "memory");
}
__device__ __forceinline__ void r2_cp_bulk_1k(unsigned dst_smem, const void* src_glob, unsigned mbar_smem) {
    asm volatile(
        "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], 1024, [%2];"
        :: "r"(dst_smem), "l"(src_glob), "r"(mbar_smem) : "memory");
}

static constexpr int R2_TMA_ROW_STRIDE = 1040; // 1024 B + 16 B pad -> 0 bank conflicts for ldmatrix
static constexpr int R2_TMA_STAGE_BYTES = 16 * R2_TMA_ROW_STRIDE;

struct alignas(128) SharedR2Tma {
    alignas(128) unsigned char kv[4][R2_TMA_STAGE_BYTES]; // 66,560 B (also holds 64 heads * 1040 B Q)
    const B* ptr[640];                                    //  5,120 B
    unsigned mask[20];                                    //     80 B
    float4 score[2][8][32];                               // 16,384 B
    uint2 prob[2][8][32];                                 //  4,096 B
    float alpha[2][8][8];                                 //    512 B
    float norm[8][8];                                     //    256 B
    alignas(8) uint64_t mbar[5];                          //     40 B
};
static_assert(offsetof(SharedR2Tma, norm) >= 65536, "SharedR2Tma epilogue scratch must not alias norm");
static_assert(sizeof(SharedR2Tma) <= 98304, "SharedR2Tma fits inside 96 KiB SMEM");

template<bool LtLayout, bool MaskedSkip=true, bool TrimTail=true, bool UseTma=false, bool L2Hint=false, bool DiscardQ=false>
__global__ __launch_bounds__(256, 1)
void attn_w73_r2_256(const B* __restrict__ query, const B* __restrict__ win, const B* __restrict__ cache,
                     const int* __restrict__ indices, const float* __restrict__ sink,
                     const float* __restrict__ freq, int rows, aldrise_dsv41::V2RowPos rp,
                     uint8_t* __restrict__ out, uint8_t* __restrict__ scales, int win_lo) {
    extern __shared__ __align__(128) unsigned char raw[];
    using SmemT = typename std::conditional<UseTma, SharedR2Tma, Shared>::type;
    SmemT& s = *reinterpret_cast<SmemT*>(raw);
    const int r = blockIdx.x, pos = rp.pos(r), tid = threadIdx.x;
    const int w = tid >> 5, lane = tid & 31, g = w >> 1, half = w & 1, a = lane >> 2, b = lane & 3;
    const unsigned base = smaddr(raw);
    const float2* cs = reinterpret_cast<const float2*>(freq + size_t(pos) * rotary);
    unsigned mbar_base = 0u;

    if constexpr (UseTma) {
        mbar_base = smaddr(&s.mbar[0]);
        if (tid < 5) r2_mbar_init(mbar_base + unsigned(tid) * 8u, 8u);
        __syncthreads();
        if (lane == 0) {
            r2_mbar_expect_tx(mbar_base + 32u, 8u * 1024u);
            #pragma unroll
            for (int h = w; h < 64; h += 8)
                r2_cp_bulk_1k(base + unsigned(h) * unsigned(R2_TMA_ROW_STRIDE),
                              query + (size_t(r) * 64 + h) * 512, mbar_base + 32u);
        }
    } else if constexpr (L2Hint) {
        const unsigned long long pf = pol_evict_first();
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int h = (tid >> 6) + 4 * j, chunk = tid & 63;
            *reinterpret_cast<uint4*>(raw + swizzle(h, chunk)) =
                ldg128_hint(query + (size_t(r) * 64 + h) * 512 + chunk * 8, pf);
        }
    } else {
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int h = (tid >> 6) + 4 * j, chunk = tid & 63;
            copy16(base + swizzle(h, chunk), query + (size_t(r) * 64 + h) * 512 + chunk * 8);
        }
        commit();
    }

    if (tid < 128) {
        const int i = pos - 127 + tid;
        const int p = max(0, i) - win_lo;
        s.ptr[tid] = win + size_t(p < 0 ? 0 : p) * 512;
        const unsigned mask = __ballot_sync(~0u, i >= 0);
        if (!lane) s.mask[w] = mask;
    }
    const bool has_ids = (indices != nullptr);
    #pragma unroll
    for (int j = 0; j < 512; j += 256) {
        const int k = has_ids ? __ldg(indices + size_t(r) * 512 + j + tid) : -1;
        s.ptr[128 + j + tid] = k < 0 ? win : cache + size_t(k) * 512;
        const unsigned mask = __ballot_sync(~0u, k >= 0);
        if (!lane) s.mask[4 + (j >> 5) + w] = mask;
    }
    if constexpr (UseTma)      r2_mbar_wait(mbar_base + 32u, 0u);
    else if constexpr (!L2Hint) wait();
    __syncthreads();
    if constexpr (DiscardQ) {
        if ((reinterpret_cast<uintptr_t>(query) & 127u) == 0u) {
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const B* qp = query + size_t(r) * 32768u + size_t(tid + j * 256) * 64u;
                asm volatile("discard.global.L2 [%0],128;" :: "l"(qp) : "memory");
            }
        }
    }

    constexpr unsigned SB = UseTma ? unsigned(R2_TMA_STAGE_BYTES) : 16384u;
    const unsigned ld = UseTma
        ? (base + unsigned(lane & 15) * unsigned(R2_TMA_ROW_STRIDE) + unsigned(half * 32 + (lane >> 4)) * 16u)
        : (base + swizzle(lane & 15, half * 32 + (lane >> 4)));
    const unsigned ldK = UseTma
        ? (base + unsigned((lane & 7) + (lane >> 4) * 8) * unsigned(R2_TMA_ROW_STRIDE) +
           unsigned(half * 32 + ((lane >> 3) & 1)) * 16u)
        : (base + swizzle((lane & 7) + (lane >> 4) * 8, half * 32 + ((lane >> 3) & 1)));

    uint4 q[16];
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        if constexpr (UseTma) q[j] = matrix<false>(ld + unsigned(g) * SB + unsigned(j) * 32u);
        else                  q[j] = matrix<false>((ld ^ ((j & 3) * 32)) + unsigned(g) * 16384u + unsigned(j >> 2) * 128u);
    }
    __syncthreads();

    unsigned goff[4] = {};
    if constexpr (!UseTma) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) goff[j] = swizzle((tid >> 6) + j * 4, tid & 63);
    }
    const int g_k0 = tid >> 6, g_chunk = tid & 63;

    auto gather_tma_part = [&](int t, int part) {
        if constexpr (UseTma) {
            if (lane == 0) {
                const unsigned st = unsigned(t & 3);
                const unsigned mb = mbar_base + st * 8u;
                if (part == 0) r2_mbar_expect_tx(mb, 2u * 1024u);
                const int k = w * 2 + part;
                r2_cp_bulk_1k(base + st * SB + unsigned(k) * unsigned(R2_TMA_ROW_STRIDE),
                              s.ptr[t * 16 + k], mb);
            }
        }
    };
    auto gather_one_cp = [&](int t, int j) {
        if constexpr (!UseTma) {
            const unsigned dst = base + unsigned(t & 3) * 16384u;
            const B* src = s.ptr[t * 16 + g_k0 + j * 4] + g_chunk * 8;
            if constexpr (L2Hint) {
                if (t >= 8) copy16_l2_256(dst + goff[j], src);
                else        copy16(dst + goff[j], src);
            } else {
                copy16(dst + goff[j], src);
            }
        }
    };
    auto gather_all = [&](int t) {
        if constexpr (UseTma) {
            if (lane == 0) {
                const unsigned st = unsigned(t & 3);
                const unsigned mb = mbar_base + st * 8u;
                r2_mbar_expect_tx(mb, 2u * 1024u);
                r2_cp_bulk_1k(base + st * SB + unsigned(w * 2) * unsigned(R2_TMA_ROW_STRIDE),
                              s.ptr[t * 16 + w * 2], mb);
                r2_cp_bulk_1k(base + st * SB + unsigned(w * 2 + 1) * unsigned(R2_TMA_ROW_STRIDE),
                              s.ptr[t * 16 + w * 2 + 1], mb);
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 4; ++j) gather_one_cp(t, j);
            commit();
        }
    };

    if constexpr (!L2Hint && !UseTma) {
        constexpr int kPfOff = DiscardQ ? 48 : 32;
        if (r + kPfOff < rows) {
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const B* p = query + size_t(r + kPfOff) * 32768 + 64 * (tid + j * 256);
                asm volatile("prefetch.global.L2 [%0];" :: "l"(p));
            }
        }
    }

    int vlo = (pos >= 127) ? 0 : ((127 - pos) >> 4);
    if (vlo > 7) vlo = 7;
    int T = (MaskedSkip && !has_ids) ? 8 : 40;
    if constexpr (TrimTail) {
        if (has_ids) {
            int end = 20;
            while (end > 4 && s.mask[end - 1] == 0u) --end;
            int vhi = 2 * end;
            if (vhi > 8 && ((s.mask[end - 1] >> 16) == 0u)) --vhi;
            T = max(8, min(40, vhi));
        }
    }

    gather_all(vlo);
    if (vlo + 1 < T) gather_all(vlo + 1);
    if (half) {
        #pragma unroll
        for (int j = 12; j < 16; ++j) {
            const float2 c0 = cs[(j - 12) * 8 + b], c1 = cs[(j - 12) * 8 + b + 4];
            uint4& v = q[j];
            v.x = rotate(v.x, c0); v.y = rotate(v.y, c0);
            v.z = rotate(v.z, c1); v.w = rotate(v.w, c1);
        }
    }

    float acc[32][4] = {};
    float mx = -1.e30f, sum = 0.f;

    auto ld_v = [&](unsigned kv_off, int j) -> uint4 {
        if constexpr (UseTma) return matrix<true>(ld + kv_off + unsigned(j) * 32u);
        else                  return matrix<true>((ld ^ ((j & 3) * 32)) + kv_off + unsigned(j >> 2) * 128u);
    };
    auto ld_k = [&](unsigned kv_off, int j) -> uint4 {
        if constexpr (UseTma) return matrix<false>(ldK + kv_off + unsigned(j) * 32u);
        else                  return matrix<false>((ldK ^ ((j & 3) * 32)) + kv_off + unsigned(j >> 2) * 128u);
    };

    auto pv_plain = [&](int t) {
        const int slot = t & 1;
        const uint2 p0 = s.prob[slot][g * 2][lane], p1 = s.prob[slot][g * 2 + 1][lane];
        const uint4 p = make_uint4(p0.x, p1.x, p0.y, p1.y);
        const float f0 = s.alpha[slot][g * 2][a], f1 = s.alpha[slot][g * 2 + 1][a];
        const bool do_resc = __any_sync(~0u, f0 != 1.f || f1 != 1.f);
        const unsigned kv_off = unsigned(t & 3) * SB;
        #pragma unroll
        for (int j0 = 0; j0 < 16; j0 += 4) {
            uint4 vs[4];
            #pragma unroll
            for (int u = 0; u < 4; ++u) vs[u] = ld_v(kv_off, j0 + u);
            if (do_resc) {
                #pragma unroll
                for (int u = 0; u < 8; ++u) {
                    acc[j0 * 2 + u][0] *= f0; acc[j0 * 2 + u][1] *= f0;
                    acc[j0 * 2 + u][2] *= f1; acc[j0 * 2 + u][3] *= f1;
                }
            }
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int j = j0 + u;
                mma(acc[j * 2],     p, vs[u].x, vs[u].y);
                mma(acc[j * 2 + 1], p, vs[u].z, vs[u].w);
            }
        }
    };

    if constexpr (UseTma) {
        r2_mbar_wait(mbar_base + unsigned(vlo & 3) * 8u, 0u);
    } else {
        if (vlo + 1 < T) wait_n<1>();
        else             wait_n<0>();
    }
    __syncthreads();

    constexpr float kLog2Scale = log2e * 0.044194173824f;
    #pragma unroll 2
    for (int t = vlo; t < T; ++t) {
        const int slot = t & 1;
        const unsigned kv_off = unsigned(t & 3) * SB;
        float z[2][4] = {};
        #pragma unroll
        for (int j0 = 0; j0 < 16; j0 += 4) {
            uint4 ks[4];
            #pragma unroll
            for (int u = 0; u < 4; ++u) ks[u] = ld_k(kv_off, j0 + u);
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int j = j0 + u;
                mma(z[0], q[j], ks[u].x, ks[u].y);
                mma(z[1], q[j], ks[u].z, ks[u].w);
            }
        }
        const float4 lo = make_float4(z[0][0], z[0][1], z[1][0], z[1][1]);
        const float4 hi = make_float4(z[0][2], z[0][3], z[1][2], z[1][3]);
        s.score[slot][w][lane] = half ? lo : hi;
        const float4 own = half ? hi : lo;

        if constexpr (UseTma) {
            if (t + 1 < T) {
                const int nt = t + 1;
                r2_mbar_wait(mbar_base + unsigned(nt & 3) * 8u, unsigned((nt - vlo) >> 2) & 1u);
            }
        } else {
            wait_n<0>();
        }
        __syncthreads();

        if (t > vlo) {
            const int pslot = (t - 1) & 1;
            const uint2 p0 = s.prob[pslot][g * 2][lane], p1 = s.prob[pslot][g * 2 + 1][lane];
            const uint4 p = make_uint4(p0.x, p1.x, p0.y, p1.y);
            const float f0 = s.alpha[pslot][g * 2][a], f1 = s.alpha[pslot][g * 2 + 1][a];
            const bool do_resc = __any_sync(~0u, f0 != 1.f || f1 != 1.f);
            const unsigned pkv_off = unsigned((t - 1) & 3) * SB;

            // Software-pipelined rescale: rescale acc[0..3] before the loop, then inside each
            // step rescale the NEXT 4 acc quads before issuing HMMA on the current 4 (0 RAW stall!).
            if (do_resc) {
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    acc[u][0] *= f0; acc[u][1] *= f0;
                    acc[u][2] *= f1; acc[u][3] *= f1;
                }
            }

            float sc[4];
            float f = 1.f;
            #pragma unroll
            for (int gi = 0; gi < 4; ++gi) {
                const int j0 = gi * 4;
                if (t + 2 < T) {
                    if constexpr (UseTma) {
                        if (gi == 0)      gather_tma_part(t + 2, 0);
                        else if (gi == 2) gather_tma_part(t + 2, 1);
                    } else {
                        gather_one_cp(t + 2, gi);
                    }
                }
                #pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int j2 = j0 + sub * 2;
                    const uint4 v0 = ld_v(pkv_off, j2);
                    const uint4 v1 = ld_v(pkv_off, j2 + 1);
                    if (do_resc && j2 < 14) {
                        #pragma unroll
                        for (int u = 0; u < 4; ++u) {
                            acc[(j2 + 2) * 2 + u][0] *= f0; acc[(j2 + 2) * 2 + u][1] *= f0;
                            acc[(j2 + 2) * 2 + u][2] *= f1; acc[(j2 + 2) * 2 + u][3] *= f1;
                        }
                    }
                    mma(acc[j2 * 2],     p, v0.x, v0.y);
                    mma(acc[j2 * 2 + 1], p, v0.z, v0.w);
                    if (gi == 0 && sub == 0) {
                        const float4 v = s.score[slot][w ^ 1][lane];
                        sc[0] = v.x + own.x; sc[1] = v.y + own.y;
                        sc[2] = v.z + own.z; sc[3] = v.w + own.w;
                        const unsigned valid = s.mask[t >> 1] >> ((t & 1) * 16 + 2 * b);
                        #pragma unroll
                        for (int i = 0; i < 4; ++i)
                            sc[i] = (valid & (1u << ((i >> 1) * 8 + (i & 1)))) ? (sc[i] * kLog2Scale) : -CUDART_INF_F;
                    } else if (gi == 0 && sub == 1) {
                        float m = fmaxf(fmaxf(sc[0], sc[1]), fmaxf(sc[2], sc[3]));
                        m = fmaxf(m, __shfl_xor_sync(~0u, m, 2));
                        m = fmaxf(m, __shfl_xor_sync(~0u, m, 1));
                        const float prev = mx;
                        mx = fmaxf(mx, m);
                        f = exp2f(prev - mx);
                    } else if (gi == 1 && sub == 0) {
                        sc[0] = exp2f(sc[0] - mx);
                    } else if (gi == 1 && sub == 1) {
                        sc[1] = exp2f(sc[1] - mx);
                    } else if (gi == 2 && sub == 0) {
                        sc[2] = exp2f(sc[2] - mx);
                    } else if (gi == 2 && sub == 1) {
                        sc[3] = exp2f(sc[3] - mx);
                    } else if (gi == 3 && sub == 0) {
                        sum = sum * f + ((sc[0] + sc[1]) + (sc[2] + sc[3]));
                    } else if (gi == 3 && sub == 1) {
                        s.prob[slot][w][lane] = make_uint2(pack(sc[0], sc[1]), pack(sc[2], sc[3]));
                        if (!b) s.alpha[slot][w][a] = f;
                    }
                    mma(acc[j2 * 2 + 2], p, v1.x, v1.y);
                    mma(acc[j2 * 2 + 3], p, v1.z, v1.w);
                }
            }
            if constexpr (!UseTma) {
                if (t + 2 < T) commit();
            }
        } else {
            if (t + 2 < T) gather_all(t + 2);
            const float4 v = s.score[slot][w ^ 1][lane];
            float sc[4] = {v.x + own.x, v.y + own.y, v.z + own.z, v.w + own.w};
            const unsigned valid = s.mask[t >> 1] >> ((t & 1) * 16 + 2 * b);
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                sc[i] = (valid & (1u << ((i >> 1) * 8 + (i & 1)))) ? (sc[i] * kLog2Scale) : -CUDART_INF_F;
            float m = fmaxf(fmaxf(sc[0], sc[1]), fmaxf(sc[2], sc[3]));
            m = fmaxf(m, __shfl_xor_sync(~0u, m, 2));
            m = fmaxf(m, __shfl_xor_sync(~0u, m, 1));
            const float prev = mx;
            mx = fmaxf(mx, m);
            const float f = exp2f(prev - mx);
            #pragma unroll
            for (int i = 0; i < 4; ++i) sc[i] = exp2f(sc[i] - mx);
            sum = sum * f + ((sc[0] + sc[1]) + (sc[2] + sc[3]));
            s.prob[slot][w][lane] = make_uint2(pack(sc[0], sc[1]), pack(sc[2], sc[3]));
            if (!b) s.alpha[slot][w][a] = f;
        }
    }

    sum += __shfl_xor_sync(~0u, sum, 2);
    sum += __shfl_xor_sync(~0u, sum, 1);
    if (!b) s.norm[w][a] = 1.f / (sum + exp2f(sink[w * 8 + a] * log2e - mx));
    __syncthreads();
    pv_plain(T - 1);
    __syncthreads();

    uint16_t* tmp = reinterpret_cast<uint16_t*>(raw) + w * 2048;
    uint8_t* sf = raw + 32768 + w * 128;
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const float inv = s.norm[2 * g + h][a];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float2 x[4];
            float am = 1.e-4f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float* vv = acc[j * 4 + i] + 2 * h;
                unsigned y = pack(vv[0] * inv, vv[1] * inv);
                if (j >= 6 && half) {
                    const float2 c = cs[(j - 6) * 16 + i * 4 + b];
                    y = rotate(y, make_float2(c.x, -c.y));
                }
                x[i] = unpack(y);
                am = fmaxf(am, fmaxf(fabsf(x[i].x), fabsf(x[i].y)));
            }
            am = fmaxf(am, __shfl_xor_sync(~0u, am, 1));
            am = fmaxf(am, __shfl_xor_sync(~0u, am, 2));
            const unsigned e = (__float_as_uint(am * (1.f / 448.f)) + 0x7fffffu) >> 23;
            if (!b) sf[(h * 8 + a) * 8 + j] = uint8_t(e);
            const float mul = __uint_as_float((254u - e) << 23);
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                tmp[(h * 8 + a) * 128 + ((j * 16 + i * 4 + b) ^ (a * 8))] =
                    __nv_cvt_float2_to_fp8x2(make_float2(x[i].x * mul, x[i].y * mul),
                                             __NV_SATFINITE, __NV_E4M3);
        }
    }
    __syncwarp();
    const unsigned long long policy = pol_evict_first();
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int h = (lane >> 4) + j * 2, c = lane & 15;
        uint4* p = reinterpret_cast<uint4*>(out) + (size_t(r) * 64 + g * 16 + h) * 32 + half * 16 + c;
        const uint4 v = reinterpret_cast<const uint4*>(tmp)[h * 16 + (c ^ (h & 7))];
        asm volatile("st.global.L2::cache_hint.v4.u32 [%0],{%1,%2,%3,%4},%5;"
                     :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(policy) : "memory");
    }
    const int h = lane >> 1, c = (lane & 1) * 4 + half * 8;
    const int head = g * 16 + h;
    const int off = LtLayout
        ? (head / 8) * ((rows + 127) / 128) * 128 * 128 + lt_scale(r, (head % 8) * 16 + c, 4096)
        : (r * 64 + head) * 16 + c;
    *reinterpret_cast<unsigned*>(scales + off) = reinterpret_cast<const unsigned*>(sf)[lane];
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
template<bool LtLayout=false, bool MaskedSkip=false, bool TrimTail=false, bool CompKvFp4=false>
inline cudaError_t sparse_attn_p64_fused_fp8_map(const B* q,const B* win,const B* cache,
        const int* ids,const float* sink,const float* freq,int rows,aldrise_dsv41::V2RowPos rp,
        uint8_t* fp8,uint8_t* scales,cudaStream_t stream=nullptr,int win_lo=0) {
    if(!rows) return cudaSuccess;
    if(rows<0 || ((uintptr_t(q)|uintptr_t(win)|uintptr_t(cache)|uintptr_t(fp8))&15)
       || (uintptr_t(scales)&3) || (uintptr_t(freq)&7)) return cudaErrorInvalidValue;
    if(!sink) return cudaErrorInvalidValue;
    constexpr int bytes=sizeof(detail::Shared);
    static const int w73_sp64_mode = [] {
        const char* v = std::getenv("DSV41_W73_SP64");
        return (v && v[0]) ? std::atoi(v) : 0;
    }();
    static const int w73_sp64_l2_env = [] {
        const char* v = std::getenv("DSV41_W73_SP64_L2");
        if (v && v[0]) return std::atoi(v) != 0 ? 1 : 0;
        return -1;
    }();
    const bool w73_sp64_l2 = (w73_sp64_l2_env >= 0) ? (w73_sp64_l2_env != 0) : (w73_sp64_mode < 3);
    static const bool w72_l2 = [] {
        const char* v = std::getenv("DSV41_W72_SP64_L2");
        return v && v[0] == '1' && !v[1];
    }();
    if constexpr (!CompKvFp4) {
        if (w73_sp64_mode == 1) {
            constexpr int b512 = sizeof(detail::Shared512);
            if (w73_sp64_l2) {
                auto st = cudaFuncSetAttribute(detail::attn_w73_512<LtLayout, MaskedSkip, TrimTail, true>,
                                               cudaFuncAttributeMaxDynamicSharedMemorySize, b512);
                if (st != cudaSuccess) return st;
                detail::attn_w73_512<LtLayout, MaskedSkip, TrimTail, true><<<rows, 512, b512, stream>>>(
                    q, win, cache, ids, sink, freq, rows, rp, fp8, scales, win_lo);
            } else {
                auto st = cudaFuncSetAttribute(detail::attn_w73_512<LtLayout, MaskedSkip, TrimTail, false>,
                                               cudaFuncAttributeMaxDynamicSharedMemorySize, b512);
                if (st != cudaSuccess) return st;
                detail::attn_w73_512<LtLayout, MaskedSkip, TrimTail, false><<<rows, 512, b512, stream>>>(
                    q, win, cache, ids, sink, freq, rows, rp, fp8, scales, win_lo);
            }
            return cudaGetLastError();
        }
        if (w73_sp64_mode == 2) {
            constexpr int b256 = sizeof(detail::Shared256Opt);
            if (w73_sp64_l2) {
                auto st = cudaFuncSetAttribute(detail::attn_w73_256<LtLayout, MaskedSkip, TrimTail, true>,
                                               cudaFuncAttributeMaxDynamicSharedMemorySize, b256);
                if (st != cudaSuccess) return st;
                detail::attn_w73_256<LtLayout, MaskedSkip, TrimTail, true><<<rows, 256, b256, stream>>>(
                    q, win, cache, ids, sink, freq, rows, rp, fp8, scales, win_lo);
            } else {
                auto st = cudaFuncSetAttribute(detail::attn_w73_256<LtLayout, MaskedSkip, TrimTail, false>,
                                               cudaFuncAttributeMaxDynamicSharedMemorySize, b256);
                if (st != cudaSuccess) return st;
                detail::attn_w73_256<LtLayout, MaskedSkip, TrimTail, false><<<rows, 256, b256, stream>>>(
                    q, win, cache, ids, sink, freq, rows, rp, fp8, scales, win_lo);
            }
            return cudaGetLastError();
        }
        if (w73_sp64_mode == 3) {
            if (w73_sp64_l2) {
                auto st = cudaFuncSetAttribute(detail::attn_w73_r2_256<LtLayout, MaskedSkip, TrimTail, false, true>,
                                               cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
                if (st != cudaSuccess) return st;
                detail::attn_w73_r2_256<LtLayout, MaskedSkip, TrimTail, false, true><<<rows, 256, bytes, stream>>>(
                    q, win, cache, ids, sink, freq, rows, rp, fp8, scales, win_lo);
            } else {
                auto st = cudaFuncSetAttribute(detail::attn_w73_r2_256<LtLayout, MaskedSkip, TrimTail, false, false>,
                                               cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
                if (st != cudaSuccess) return st;
                detail::attn_w73_r2_256<LtLayout, MaskedSkip, TrimTail, false, false><<<rows, 256, bytes, stream>>>(
                    q, win, cache, ids, sink, freq, rows, rp, fp8, scales, win_lo);
            }
            return cudaGetLastError();
        }
        if (w73_sp64_mode == 4) {
            constexpr int btma = sizeof(detail::SharedR2Tma);
            auto st = cudaFuncSetAttribute(detail::attn_w73_r2_256<LtLayout, MaskedSkip, TrimTail, true, false>,
                                           cudaFuncAttributeMaxDynamicSharedMemorySize, btma);
            if (st != cudaSuccess) return st;
            detail::attn_w73_r2_256<LtLayout, MaskedSkip, TrimTail, true, false><<<rows, 256, btma, stream>>>(
                q, win, cache, ids, sink, freq, rows, rp, fp8, scales, win_lo);
            return cudaGetLastError();
        }
        if (w73_sp64_mode == 5) {
            auto st = cudaFuncSetAttribute(detail::attn_w73_r2_256<LtLayout, MaskedSkip, TrimTail, false, false, true>,
                                           cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
            if (st != cudaSuccess) return st;
            detail::attn_w73_r2_256<LtLayout, MaskedSkip, TrimTail, false, false, true><<<rows, 256, bytes, stream>>>(
                q, win, cache, ids, sink, freq, rows, rp, fp8, scales, win_lo);
            return cudaGetLastError();
        }
        if (w72_l2) {
            auto st=cudaFuncSetAttribute(detail::attn<LtLayout,MaskedSkip,false,TrimTail,false,true>,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);
            if(st!=cudaSuccess) return st;
            detail::attn<LtLayout,MaskedSkip,false,TrimTail,false,true><<<rows,256,bytes,stream>>>(
                q,win,cache,ids,sink,freq,rows,rp,fp8,scales,win_lo);
            return cudaGetLastError();
        }
    }
    auto st=cudaFuncSetAttribute(detail::attn<LtLayout,MaskedSkip,false,TrimTail,CompKvFp4,false>,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);
    if(st!=cudaSuccess) return st;
    detail::attn<LtLayout,MaskedSkip,false,TrimTail,CompKvFp4,false><<<rows,256,bytes,stream>>>(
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
