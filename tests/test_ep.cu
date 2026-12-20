// Standalone C=1/narrow, wide verify, prefill and SP sidecar invariance.
// Build against the actual engine objects. Never starts an RDMA peer.
#include "dsv41_aldrise.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>
using namespace aldrise_dsv41;
namespace {
#define CK(x) do{auto status_=(x);if(status_!=cudaSuccess){fprintf(stderr,"CUDA %s %d: %s\n",#x,__LINE__,cudaGetErrorString(status_));exit(2);}}while(0)
#define NEED(x) do{if(!(x)){fprintf(stderr,"FAIL %d %s\n",__LINE__,#x);exit(3);}}while(0)
constexpr int H=HIDDEN_DIM,R=6;
struct Route {int ids[R];float wt[R];};
static_assert(sizeof(Route)==48);
template<class T> T* buf(size_t n) {T* p;CK(cudaMalloc(&p,n*sizeof(T)));return p;}
template<class T> auto host(const T* p,size_t n){std::vector<T> v(n);CK(cudaMemcpy(v.data(),p,sizeof(T)*n,cudaMemcpyDeviceToHost));return v;}
__device__ unsigned hash32(unsigned x) {
    x^=x>>16;x*=0x7feb352du;x^=x>>15;x*=0x846ca68bu;x^=x>>16;return x;
}
__global__ void bytes_kernel(uint8_t* data,int n,unsigned seed,int kind){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n){
        unsigned x=hash32(i+seed);
        data[i]=kind==0?x:kind==1?116+x%5:kind==2?x&0xbfu:116+x%3;
    }
}
uint8_t* bytes(int n,unsigned seed,int kind) {
    auto p=buf<uint8_t>(n);bytes_kernel<<<(n+255)/256,256>>>(p,n,seed,kind);CK(cudaGetLastError());return p;
}
__global__ void fill_bf(__nv_bfloat16* data,int n,unsigned seed,float scale){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n)data[i]=__float2bfloat16_rn((int(hash32(i+seed)%65536)-32768)*scale);
}
__nv_bfloat16* bf(int n,unsigned seed,float scale){
    auto p=buf<__nv_bfloat16>(n);fill_bf<<<(n+255)/256,256>>>(p,n,seed,scale);
    CK(cudaGetLastError());return p;
}
Fp8Block32Mat shared(int n,int k,unsigned seed){
    return {bytes(n*k,seed,2),bytes(n*k/1024,seed+1,3),nullptr,n,k};
}
constexpr int Mmax=16384,lt=96,first=192,I=2304,P=128;
__global__ void replicate(__nv_bfloat16* x){
    int i=blockIdx.x*blockDim.x+threadIdx.x+P*H;
    if(i<Mmax*H)x[i]=x[i%(P*H)];
}
__global__ void compare(const float* p,const float* ref,const __nv_bfloat16* sh,const __nv_bfloat16* ref_sh,
                         int N,int mode,int* errors){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<N){
        int ref_i=i%(P*H);
        if(__float_as_uint(p[i])!=__float_as_uint(ref[ref_i]))atomicAdd(errors,1);
        const bool own=(i/H)%4==first/lt;
        const auto want=own?__bfloat16_as_ushort(ref_sh[ref_i]):0xffff;
        if(__bfloat16_as_ushort(sh[i])!=want)atomicAdd(errors+1,1);
        if((__float_as_uint(p[i])&0x7f800000)==0x7f800000 ||
            (own&&(__bfloat16_as_ushort(sh[i])&0x7f80)==0x7f80)) atomicAdd(errors+2,1);
        if(mode==2&&p[i]!=0)atomicAdd(errors+3,1);
    }
}
__global__ void mixed_scale(uint8_t* dst,int size,int len) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=size)return;
    const int row=i/len;
    unsigned delta = (row%32==0)?7:(row%5==0)?3:1;
    dst[i]=116+((i%len==0)?0:(i%len==1)?delta:hash32(i+379)&delta);
}
int main_test(){
    setenv("DSV41_EP","1",1);
    setenv("DSV41_SCALE3","1",0);
    setenv("DSV41_INVARIANT_FP8","1",1);
    constexpr int W=lt*I*H/2;
    ResidentModelWeights model{};
    model.tp_size=4;
    auto& m=model.layers[0].moe;
    m.routed={bytes(W,1701,0),bytes(W/16,1801,1),bytes(W,1901,0),bytes(W/16,2001,1),
              bytes(W,2101,0),bytes(W/16,2201,1),lt,I,H,false,false,first};
    m.shared_w13=shared(2*I,H,2317);m.shared_w2=shared(H,I,2723);
    for(const auto* scales:{m.routed.w1_scale,m.routed.w3_scale,m.routed.w2_scale}){
        const int n=scales==m.routed.w2_scale ? I/32:160;
        mixed_scale<<<((W/16)+255)/256,256>>>(const_cast<uint8_t*>(scales),W/16,n);
    }
    auto x=bf(H*Mmax,1541,1.f/16384);replicate<<<(Mmax-P)*H/256,256>>>(x);
    auto q=buf<uint8_t>(H*Mmax),sc=buf<uint8_t>((H/32)*Mmax);
    auto rt=buf<Route>(Mmax);
    auto out=buf<float>(Mmax*H),gold=buf<float>(P*H);
    auto sh=buf<__nv_bfloat16>(Mmax*H),goldsh=buf<__nv_bfloat16>(P*H);
    auto errors=buf<int>(4);
    Mxfp4MoeWorkspace moe; Fp8GemmWorkspace fp8;
    CK(moe.init(Mmax,4)); CK(fp8.init(Mmax,5120,5120));CK(fp8.quantize_act(x,q,sc,Mmax,H,nullptr));
    printf("workspace %.2f MiB\n",moe.allocated_bytes()/1048576.);
    cudaEvent_t a,b;CK(cudaEventCreate(&a));CK(cudaEventCreate(&b));
    for(int mode:{0,1,2}){
        std::vector<Route> rows(Mmax);
        for(int i=0;i<Mmax;i++){
            int r=i%P;
            for(int j=0;j<R;j++){
                auto& v=rows[i];
                int e=(r*53+j*13)%lt;
                if(mode==0)e=((r*53+j*101)%384);
                if(mode==1)e+=first;
                v.ids[j]=e;v.wt[j]=float(((r*31+11*j)%121)+1)/256.f;
            }
            std::sort(rows[i].ids,rows[i].ids+R);
        }
        CK(cudaMemcpy(rt,rows.data(),Mmax*sizeof(Route),cudaMemcpyHostToDevice));
        auto launch=[&](int M,int start,float* y,__nv_bfloat16* shbuf){
            CK(moe.forward_tp3(nullptr,m,fp8,y,M,nullptr,nullptr,nullptr,0,0,
                      q+start*H,sc+start*(H/32),rt+start,shbuf,shbuf==sh));
        };
        for(int i=0;i<P;i+=16) launch(16,i,gold+i*H,goldsh+i*H);
        // The first gold pass used the raw MXFP4 rows. This catches a
        // permutation error even if narrow and wide kernels agree on it.
        if(mode==0){
            CK(pack_tp3_routed(model,nullptr));
            NEED(m.routed.k_major);
            NEED(m.routed.scale3==(std::getenv("DSV41_SCALE3")[0]=='1'));
        }
        for(int M:{1,5,6,8,15,16,17,31,32,33,48,63,64,65,128,129,257,4096,4097,8192,12288,12289,16384}){
            if(mode&&M>257&&M<16384)continue;
            CK(cudaMemsetAsync(out,0xff,size_t(M)*H*4)); CK(cudaMemsetAsync(sh,0xff,size_t(M)*H*2));
            wide_verify_dispatch=M>16 && M<=MAX_VERIFY_ROWS;
            CK(cudaEventRecord(a));launch(M,0,out,sh);CK(cudaEventRecord(b));
            wide_verify_dispatch=false;
            CK(cudaMemsetAsync(errors,0,16));
            compare<<<M*H/256,256>>>(out,gold,sh,goldsh,M*H,mode,errors);
            auto e=host(errors,4); float ms=0;CK(cudaEventElapsedTime(&ms,a,b));
            printf("EP mode=%d M=%d f32diff=%d bfdiff=%d nf=%d nz=%d ms=%.4f\n",mode,M,e[0],e[1],e[2],e[3],ms);
            for(int v:e)NEED(!v);
        }
    }
    printf("PASS EP stress\n");return 0;
}
}
int main(){setvbuf(stdout,nullptr,_IOLBF,0);return main_test();}
