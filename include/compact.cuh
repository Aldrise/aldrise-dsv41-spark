#pragma once
#include "higham_csa2.cuh"
#include "v2_sp64_attn.cuh"
namespace sp64::index {
using namespace tp4fast;

// N=65536, all pages full. Map the radix search onto surviving pages in
// ascending key order so the verified tie rule is unchanged. 128 threads.
__global__ void compact_topk(const float* scores,const uint8_t* reject,int* out_all){
    constexpr int n=65536;
    int r=blockIdx.x,tid=threadIdx.x,w=tid/32,lane=tid%32;
    const float* sc=scores+size_t(r)*n;
    int* out=out_all+r*512;
    __shared__ int pages[1024],counts[33],hist[1024];
    unsigned votes[8];
    #pragma unroll
    for(int i=0;i<8;i++){
        int j=w*8+i;
        votes[i]=__ballot_sync(~0u,!reject[r*1024+j*32+lane]);
        if(!lane) counts[j]=__popc(votes[i]);
    }
    __syncthreads();
    if(w==0){
        int v=counts[lane],orig=v;
        #pragma unroll
        for(int d=1;d<32;d*=2){
            int u=__shfl_up_sync(~0u,v,d); if(lane>=d) v+=u;
        }
        counts[lane]=v-orig;
        if(lane==31) counts[32]=v;
    }
    __syncthreads();
    #pragma unroll
    for(int i=0;i<8;i++){
        int j=w*8+i,offset=counts[j]+__popc(votes[i]&((1u<<lane)-1));
        if((votes[i]>>lane)&1) pages[offset]=j*32+lane;
    }
    __syncthreads();
    const int total=counts[32]*64;
    struct Key {
        const float* sc;
        const int* pages;
        __device__ int id(int i) const {return pages[i/64]*64+i%64;}
        __device__ unsigned operator()(int i) const {return f2ord(sc[id(i)]);}
    } key{sc,pages};
    // The seed guarantees at least 2048 candidates.
    const unsigned cut=radix_topk_thr(total,512,tid,128,key,hist);
    // Assign contiguous page ranges to warps. Count strict winners and
    // cutoff ties in parallel, then emit directly to sorted output slots.
    int begin=counts[32]*w/4*64, end=counts[32]*(w+1)/4*64;
    int gt=0,eq=0;
    for(int i=begin+lane;i<end;i+=32){
        unsigned v=key(i);
        gt+=__popc(__ballot_sync(~0u,v>cut));
        eq+=__popc(__ballot_sync(~0u,v==cut));
    }
    if(!lane){ hist[w]=gt; hist[4+w]=eq; }
    __syncthreads();
    int budget=512-hist[0]-hist[1]-hist[2]-hist[3];
    int pos=0;
    for(int i=0;i<w;i++){
        int accepted=min(hist[i+4],budget);
        budget-=accepted;
        pos+=hist[i]+accepted;
    }
    for(int i=begin+lane;i<end;i+=32){
        unsigned v=key(i),ties=__ballot_sync(~0u,v==cut);
        unsigned before=(1u<<lane)-1;
        bool hit=v>cut || (v==cut && __popc(ties&before)<budget);
        unsigned accepted=__ballot_sync(~0u,hit);
        if(hit) out[pos+__popc(accepted&before)]=key.id(i);
        budget-=__popc(ties);
        pos+=__popc(accepted);
    }
}
} // sp64::index

namespace sp64::index {
// Reorder each eight-vector tile into the lane layout of two K=64 MMAs.
// The FP4 nibbles and four power-of-two scales per vector are unchanged.
__global__ void tile_keys(const unsigned* raw,uint4* packed){
    int i=blockIdx.x*256+threadIdx.x;
    int k=(i/4)*16+i%4;
    packed[i]=make_uint4(raw[k],raw[k+4],raw[k+8],raw[k+12]);
}
// Input is already on the E2M1 grid (see index_data.inc).
__global__ void tile_queries(const B* q,uint4* data,unsigned* scale){
    int i=blockIdx.x*256+threadIdx.x;
    int off=i%4;
    unsigned v[4],s=0;
    #pragma unroll
    for(int j=0;j<4;j++){
        uint4 z=reinterpret_cast<const uint4*>(q)[(i/4)*16+4*j+off];
        float x[8],a=1.e-30f;
        #pragma unroll
        for(int t=0;t<8;t++){
            x[t]=float(reinterpret_cast<B*>(&z)[t]); a=fmaxf(a,fabsf(x[t]));
        }
        a=fmaxf(a,__shfl_xor_sync(~0u,a,1));
        a=fmaxf(a,__shfl_xor_sync(~0u,a,2));
        unsigned e=ue8m0_ceil_scale(a,1.f/6.f);
        s|=e<<(j*8);
        float inv=__uint_as_float((254-e)<<23);
        v[j]=0;
        #pragma unroll
        for(int t=0;t<8;t++) v[j]|=unsigned(e2m1_encode(x[t]*inv))<<(4*t);
    }
    data[i]=make_uint4(v[0],v[1],v[2],v[3]);
    if(!off) scale[i/4]=s;
}
template<int Byte>
__device__ __forceinline__ void mx4(float* d,uint4 a,uint2 b,unsigned sa,unsigned sb){
#if defined(__CUDA_ARCH_SPECIFIC__)
    asm volatile("mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
                 "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{%12,0},%11,{%12,0};"
                 : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3])
                 : "r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(b.x),"r"(b.y),"r"(sa),"r"(sb),"n"(Byte));
#else
    asm volatile("trap;");
#endif
}

template<bool Prune>
__global__ void score4(const uint4* q,const unsigned* qs,const float* weights,
                       const uint4* keys,const unsigned* ks,const uint8_t* reject,float* scores){
    int r=blockIdx.x*4+threadIdx.x/32;
    int lane=threadIdx.x%32,a=lane/4,b=lane%4;
    uint4 qa[2][2];
    unsigned sa[2];
    float w[2][2];
    #pragma unroll
    for(int j=0;j<2;j++){
        int base=r*32+j*16+a;
        uint4 x=q[base*4+b],y=q[(base+8)*4+b];
        qa[j][0]=make_uint4(x.x,y.x,x.y,y.y);
        qa[j][1]=make_uint4(x.z,y.z,x.w,y.w);
        sa[j]=qs[base+(b&1)*8];
        w[j][0]=weights[base]; w[j][1]=weights[base+8];
    }
    auto page=[&](int p){
        float val[2][8][2];
        #pragma unroll
        for(int i=0;i<8;i++){
            int key=p*64+8*i+a;
            uint4 k=keys[key*4+b];
            unsigned scale=ks[key];
            #pragma unroll
            for(int j=0;j<2;j++){
                float d[4]={};
                mx4<0>(d,qa[j][0],make_uint2(k.x,k.y),sa[j],scale);
                mx4<2>(d,qa[j][1],make_uint2(k.z,k.w),sa[j],scale);
                #pragma unroll
                for(int l=0;l<2;l++)
                    val[j][i][l]=w[j][0]*fmaxf(d[l],0.f)+w[j][1]*fmaxf(d[l+2],0.f);
            }
        }
        // Reduce-scatter inside a warp. Preserve the BF16 reference's
        // head sum tree while each lane keeps just one pair of key scores.
        #pragma unroll
        for(int j=0;j<2;j++){
            #pragma unroll
            for(int off=4;off>0;off>>=1){
                #pragma unroll
                for(int i=0;i<off;i++){
                    #pragma unroll
                    for(int l=0;l<2;l++){
                        float x=val[j][i][l],y=val[j][i+off][l];
                        float other=__shfl_xor_sync(~0u,(a&off)?x:y,off*4);
                        val[j][i][l]=((a&off)?y:x)+other;
                    }
                }
            }
        }
        reinterpret_cast<float2*>(scores)[r*32768+p*32+lane]=make_float2(
            val[0][0][0]+val[1][0][0],val[0][0][1]+val[1][0][1]);
    };
    if constexpr(Prune){
        for(int i=blockIdx.y;i<31;i+=gridDim.y){
            unsigned mask=__ballot_sync(~0u,!reject[r*1024+i*32+lane]);
            while(mask){
                page(i*32+__ffs(mask)-1);
                mask&=mask-1;
            }
        }
    } else {
        for(int i=blockIdx.y;i<32;i+=gridDim.y) page(992+i);
    }
}
} // sp64::index

namespace sp64::index {
// Four queries reuse each BF16 envelope read. Same directed rounding and
// lane contraction tree as k_idx_screen_pages. No access to the FP4 pages.
__global__ void screen4(const B* q,const float* w,const tp4fast::PageEnvelope* env,
                        const unsigned* thr,uint8_t* reject){
    int r0=blockIdx.x*4,t=threadIdx.x,l=t%32;
    __shared__ float s[4][128];
    float dot[4]={};
    #pragma unroll 4
    for(int h=0;h<32;h++){
        #pragma unroll
        for(int i=0;i<4;i++){
            float v=float(q[((r0+i)*32+h)*128+t]);
            dot[i]=__fmaf_ru(fmaxf(w[(r0+i)*32+h],0.f),fabsf(v),dot[i]);
        }
    }
    #pragma unroll
    for(int i=0;i<4;i++) s[i][t]=dot[i];
    __syncthreads();
    float eff[4][4]; unsigned cut[4];
    #pragma unroll
    for(int i=0;i<4;i++){
        cut[i]=thr[r0+i];
        #pragma unroll
        for(int j=0;j<4;j++) eff[i][j]=s[i][l+32*j];
    }
    constexpr double u=0x1p-24;
    constexpr float margin=float(1.+512.*u/(1.-512.*u));
    #pragma unroll 2
    for(int p=t/32;p<992;p+=4){
        float b[4]={};
        #pragma unroll
        for(int j=0;j<4;j++){
            float k=float(__ushort_as_bfloat16(env[p].max_abs[l+32*j]));
            #pragma unroll
            for(int i=0;i<4;i++) b[i]=__fmaf_ru(eff[i][j],k,b[i]);
        }
        #pragma unroll
        for(int off=16;off;off>>=1){
            #pragma unroll
            for(int i=0;i<4;i++) b[i]=__fadd_ru(b[i],__shfl_xor_sync(~0u,b[i],off));
        }
        if(!l){
            #pragma unroll
            for(int i=0;i<4;i++){
                float bound=__uint_as_float(__float_as_uint(__fmul_ru(b[i],margin))+1u);
                reject[(r0+i)*1024+p]=env[p].finalized && tp4fast::f2ord(bound)<cut[i];
            }
        }
    }
}
} // sp64::index
