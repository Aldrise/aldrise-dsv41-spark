#include "v2_dspark16_pool.cuh"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdio>
#include <vector>
using namespace aldrise_dsv41;
__global__ void fill_bf(__nv_bfloat16* p, size_t n, unsigned seed){
  size_t i=blockIdx.x*(size_t)blockDim.x+threadIdx.x;
  for(;i<n;i+=(size_t)gridDim.x*blockDim.x){ unsigned x=(unsigned)i*2654435761u^seed; x^=x>>15; x*=2246822519u; x^=x>>13; p[i]=__float2bfloat16(((int)(x%2001)-1000)/8000.f); }
}
__global__ void fill_taps(__nv_bfloat16* p, size_t n){ size_t i=blockIdx.x*(size_t)blockDim.x+threadIdx.x; for(;i<n;i+=(size_t)gridDim.x*blockDim.x){ unsigned x=(unsigned)i*2654435761u^77u; x^=x>>15; p[i]=__float2bfloat16(((int)(x%2001)-1000)/4000.f);} }
int main(){
  const int V=129280, D=5120;
  __nv_bfloat16 *emb=nullptr,*taps=nullptr; int32_t *tok=nullptr;
  cudaMalloc(&emb,(size_t)V*D*2); cudaMalloc(&taps,(size_t)256*15360*2); cudaMalloc(&tok,256*4);
  fill_bf<<<256,256>>>(emb,(size_t)V*D,123u); fill_taps<<<256,256>>>(taps,(size_t)256*15360);
  std::vector<int32_t> ht(256); for(int i=0;i<256;i++) ht[i]=100+i;
  cudaMemcpy(tok,ht.data(),1024,cudaMemcpyHostToDevice);
  DSpark16Pool pool;
  auto e=pool.init("/home/btgs_spark/aldrise_specialists_v2",emb,2,0);
  printf("init %s specs=%d mask=0x%x markov=%d\n",cudaGetErrorString(e),pool.num_specialists(),pool.loaded_domain_mask(),(int)pool.markov_domain(2));
  if(e!=cudaSuccess) return 1;
  cudaMemset(emb,0,0);
  e=pool.seed_anchors(0,2,taps,tok,0,150,0); printf("seed %s\n",cudaGetErrorString(e));
  e=pool.seed_anchors(1,2,taps,tok,0,150,0); printf("seed2 %s\n",cudaGetErrorString(e));
  int32_t *ot=nullptr,*top2=nullptr; float *conf=nullptr;
  cudaMalloc(&ot,2*15*4); cudaMalloc(&top2,2*15*4); cudaMalloc(&conf,2*15*4);
  DSpark16DraftOutputs out{}; out.tok=ot; out.top2=top2; out.conf=conf;
  e=pool.draft_block16(0,2,out,0); printf("draft %s\n",cudaGetErrorString(e));
  cudaDeviceSynchronize();
  std::vector<int32_t> ho(2*15); std::vector<float> hc(2*15);
  cudaMemcpy(ho.data(),ot,2*15*4,cudaMemcpyDeviceToHost); cudaMemcpy(hc.data(),conf,2*15*4,cudaMemcpyDeviceToHost);
  printf("tok:"); for(int j=0;j<15;j++) printf(" %d",ho[j]); printf("\n");
  printf("conf:"); for(int j=0;j<15;j++) printf(" %.2f",hc[j]); printf("\n");
  pool.set_use_graphs(false);
  e=pool.draft_block16(0,2,out,0); cudaDeviceSynchronize(); printf("draft eager %s\n",cudaGetErrorString(e));
  std::vector<int32_t> ho2(15); cudaMemcpy(ho2.data(),ot,60,cudaMemcpyDeviceToHost);
  int diffs=0; for(int j=0;j<15;j++) diffs+=ho2[j]!=ho[j]; printf("eager vs graph diffs=%d\n",diffs);
  // timing
  pool.set_use_graphs(true);
  for(int i=0;i<5;i++) pool.draft_block16(0,2,out,0); cudaDeviceSynchronize();
  cudaEvent_t a,b; cudaEventCreate(&a); cudaEventCreate(&b);
  cudaEventRecord(a); for(int i=0;i<50;i++) pool.draft_block16(0,2,out,0); cudaEventRecord(b); cudaEventSynchronize(b);
  float ms=0; cudaEventElapsedTime(&ms,a,b); printf("markov draft ms=%.3f\n",ms/50);
  return 0;
}
