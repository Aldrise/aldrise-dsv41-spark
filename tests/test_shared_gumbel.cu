#include "dsv41_aldrise.cuh"
#include "shared_gumbel.cuh"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
namespace aldrise_dsv41 {
#include "../src/sample.inl"
}
using namespace aldrise_dsv41;
#define call(...) do{cudaError_t code=(__VA_ARGS__);if(code){fprintf(stderr,"%s: %s\n",#__VA_ARGS__,cudaGetErrorString(code));return 2;}}while(0)
__global__ void reference(uint4* init,DeviceStepState* s,int valid,int v,float* logits, double* scores) {
    const auto i=blockIdx.x*blockDim.x+threadIdx.x;
    if(!i)*init=coupled::philox(0,0,0);
    int r=i/v,t=i%v;
    if(r<64)scores[i]=t<valid?double(logits[i])+double(s->temperature)*coupled::noise(s->seed,s->positions[r]+1,t):-INFINITY;
}
__global__ void distribution(int* wins,unsigned n) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    double best=-INFINITY;int token=-1;
    for(int v=0;v<3;v++){
        double z=log(double(1<<v))+coupled::noise(0xa521523deacf7890ull,i,v);
        if(z>best){best=z;token=v;}
    }
    atomicAdd(wins+token,1);
}
__global__ void send(float* out,float* p,int n){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)out[i]+=p[i];}
__global__ void pack(float* out,float* p,int n,int v,int r){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<64*n)out[i]=p[(i/n)*v+n*r+i%n];}
int main(){
    uint4* init;DeviceStepState* s;float *l,*scores,*packed,*merged;Top1Pair* out;double* ref;coupled::Pick* panels;int* wins;
    constexpr int v=129282,valid=129280;
#define mem(x,n) call(cudaMallocManaged(&x,(n)*sizeof(*x)))
    mem(init,1);mem(s,1);mem(l,64*v);mem(scores,64*20);mem(merged,64*20);mem(packed,64*43094);mem(out,64);mem(ref,64*v);mem(panels,64*coupled::panels);mem(wins,3);
    for(int i=0;i<64*v;i++)l[i]=float(i%v%19)-7;
    for(int i=0;i<64;i++)s->positions[i]=401+i%13;
    for(float t:{.01f,1.f,2.5f}) {
        s->temperature=t;s->seed=0x12345678ffffffffull;
        reference<<<(64*v+255)/256,256>>>(init,s,valid,v,l,ref);
        call(cudaDeviceSynchronize());
        fprintf(stderr,"philox zero %08x %08x %08x %08x\n",init->x,init->y,init->z,init->w);
        assert(init->x==0x6627e8d5 && init->y==0xe169c58d && init->z==0xbc57ac4c && init->w==0x9b00dbd8);
        for(int tp:{3,4}){
            int shard=(valid+tp-1)/tp;
            call(cudaMemset(merged,0,64*20*sizeof(float)));
            for(int rank=0;rank<tp;rank++){
                pack<<<(shard*64+255)/256,256>>>(packed,l,shard,v,rank);
                coupled::gumbel<<<dim3(coupled::panels,64),256>>>(s,packed,panels,shard,
                       std::min(shard,valid-rank*shard),rank*shard);
                coupled::wire<<<64,256>>>(panels,scores,rank,tp);
                send<<<5,256>>>(merged,scores,64*5*tp);
            }
            coupled::finish<<<64,1>>>(merged,tp,out);
            call(cudaDeviceSynchronize());
            for(int m=0;m<64;m++){
                auto* p=ref+size_t(m)*v;
                auto k=std::max_element(p,p+valid)-p;
                if(out[m].token_id!=k || out[m].logit!=float(p[k]))return 4;
            }
            printf("PASS full FP64 score vs %d shards, 64 rows, T=%g\n",tp,t);
        }
    }
    call(cudaMemset(wins,0,3*sizeof(int)));
    distribution<<<4096,256>>>(wins,1<<20);call(cudaDeviceSynchronize());
    for(int i=0;i<3;i++){
        double p=double(1<<i)/7;
        double z=(wins[i]-p*(1<<20))/sqrt((1<<20)*p*(1-p));
        printf("class %d: %d trials %.3f sigma\n",i,wins[i],z);assert(fabs(z)<5);
    }
}
