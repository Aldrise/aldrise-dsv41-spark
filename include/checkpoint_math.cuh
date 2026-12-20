#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
namespace aldrise_dsv41::checkpoint_math {
using BF=__nv_bfloat16;

// Reproduce four independent FP32 sums per thread, then reduce across
// adjacent groups of four values. Stream-wide normalization has a second
// reduction over the independent subblocks.
template<int D, int Threads, int Parts>
static __global__ void rms(const BF* x, int stride, const BF* weight, BF* out, float* inverse) {
    const int t=threadIdx.x, r=blockIdx.x;
    constexpr int lanes=Threads*Parts;
    static_assert(lanes<=512 && Threads>=32 && D%4==0);
    __shared__ float v[lanes];
    float s[4]={};
    const BF* row=x+size_t(r)*stride;
    for (int d=4*t;d<D;d+=4*lanes) {
        #pragma unroll
        for (int i=0;i<4;++i) {
            float y=__bfloat162float(row[d+i]);
            s[i]=__fadd_rn(s[i],__fmul_rn(y,y));
        }
    }
    v[t]=__fadd_rn(__fadd_rn(__fadd_rn(s[0],s[1]),s[2]),s[3]);
    #pragma unroll
    for (int a=Threads/2;a;a/=2) {
        __syncthreads();
        if ((t%Threads)<a) v[t]=__fadd_rn(v[t],v[t+a]);
    }
    #pragma unroll
    for (int a=lanes/2;a>=Threads;a/=2) {
        __syncthreads();
        if (t<a && t%Threads==0) v[t]=__fadd_rn(v[t],v[t+a]);
    }
    __syncthreads();
    const float inv=rsqrtf(__fadd_rn(__fmul_rn(v[0],1.f/D),1e-20f));
    if (inverse && t==0) inverse[r]=inv;
    if (weight) for (int j=t;j<D;j+=lanes) {
        float y=__fmul_rn(__bfloat162float(row[j]),inv);
        out[size_t(r)*D+j]=__float2bfloat16_rn(__fmul_rn(y,__bfloat162float(weight[j])));
    }
}

template<int D> inline void normalize(const BF *x,const BF *w,BF *out,int m,
        cudaStream_t s,int stride=D,float* inverse=nullptr) {
    constexpr bool flat=D==20480;
    if (m>=16) rms<D,32,flat?16:1><<<m,flat?512:32,0,s>>>(x,stride,w,out,inverse);
    else if (m>=8) rms<D,64,flat?8:1><<<m,flat?512:64,0,s>>>(x,stride,w,out,inverse);
    else if (m>=4) rms<D,128,flat?4:1><<<m,flat?512:128,0,s>>>(x,stride,w,out,inverse);
    else if (m>=2) rms<D,256,flat?2:1><<<m,flat?512:256,0,s>>>(x,stride,w,out,inverse);
    else rms<D,512,1><<<m,512,0,s>>>(x,stride,w,out,inverse);
}

static __global__ void promote(const BF* x,float* y,int n) {
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if (j<n) y[j]=__bfloat162float(x[j]);
}
static __global__ void multiply_inverse(float* x,const float* inv) {
    const int t=blockIdx.x*24+threadIdx.x;
    x[t]=__fmul_rn(x[t],inv[blockIdx.x]);
}
inline cudaError_t linear(cublasHandle_t h,const float* x,const float* w,float* out,
        int m,int n,int k,cudaStream_t s) {
    const float a=1,b=0;
    if(cublasSetStream(h,s)!=CUBLAS_STATUS_SUCCESS ||
       cublasSgemm(h,CUBLAS_OP_T,CUBLAS_OP_N,n,m,k,&a,w,k,x,k,&b,out,n)!=CUBLAS_STATUS_SUCCESS)
        return cudaErrorUnknown;
    return cudaGetLastError();
}
}  // namespace aldrise_dsv41::checkpoint_math
