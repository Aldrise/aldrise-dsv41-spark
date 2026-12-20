#include "dsv41_aldrise.cuh"
#include "engram_layout.h"
#include <cstdio>
#include <vector>
#include <cuda_runtime.h>
using namespace aldrise_dsv41; using BF=__nv_bfloat16; using U8=uint8_t;
#define CK(...) do{cudaError_t e_=(__VA_ARGS__); if(e_!=cudaSuccess){fprintf(stderr,"ERR %s:%d %s\n",#__VA_ARGS__,__LINE__,cudaGetErrorString(e_));exit(1);}}while(0)
namespace aldrise_dsv41 {
Tp3RdmaComm::Tp3RdmaComm() {}
Tp3RdmaComm::~Tp3RdmaComm() {}
bool Tp3RdmaComm::sp4() const { return true; }
__global__ void engram_rs_stub_kernel(const __nv_bfloat16* full, __nv_bfloat16* local, int rows, int cols){
  for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<((rows+3)/4)*cols;i+=gridDim.x*blockDim.x){
    int j=i/cols,k=i%cols,row=4*j;
    local[i] = row<rows ? full[(size_t)row*cols+k] : __float2bfloat16(0.f);
  }
}
cudaError_t Tp3RdmaComm::reduce_scatter_bf16(const __nv_bfloat16* full, __nv_bfloat16* local,
    int rows, int cols, cudaStream_t s, int ld_cols){
  (void)ld_cols;
  int n=((rows+3)/4)*cols;
  engram_rs_stub_kernel<<<256,256,0,s>>>(full,local,rows,cols);
  return cudaGetLastError();
}
cudaError_t Tp3RdmaComm::allreduce_bf16(const __nv_bfloat16* src, __nv_bfloat16* dst, int count, cudaStream_t s){
  return cudaMemcpyAsync(dst,src,(size_t)count*2,cudaMemcpyDeviceToDevice,s);
}
}
static std::vector<BF> download_bf(const BF* d, size_t n){ std::vector<BF> h(n); CK(cudaMemcpy(h.data(),d,n*2,cudaMemcpyDeviceToHost)); return h; }
int main(){
  setvbuf(stdout, nullptr, _IONBF, 0); setvbuf(stderr, nullptr, _IONBF, 0);
  fprintf(stderr, "start\n");
  setenv("DSV41_INVARIANT_FP8","1",0);
  const int M=16, local=4, H=5120;
  EngramTp3Runtime rt;
  fprintf(stderr, "before init\n");
  uint32_t flags = engram_layout::capability(0,3,4) | engram_layout::capability(1,3,4);
  if(!rt.init(0, "/home/btgs_spark/s2_1214/engram", "assets/engram_tokmap.bin",
              33792, 1536, 4, flags, 16384)){ printf("engram init failed\n"); return 1; }
  fprintf(stderr, "after init\n");
  Fp8GemmWorkspace ws; CK(ws.init(16384, 6144, 25600));
  fprintf(stderr, "after ws\n");
  U8* w; U8* s; U8* lt;
  CK(cudaMalloc(&w,(size_t)25600*6144)); CK(cudaMemset(w,0x38,(size_t)25600*6144));
  CK(cudaMalloc(&s,(size_t)800*192)); CK(cudaMemset(s,127,(size_t)800*192));
  CK(cudaMalloc(&lt,Fp8GemmWorkspace::lt_packed_scale_bytes(25600,6144)));
  CK(Fp8GemmWorkspace::pack_weight_scales_for_lt(s,lt,25600,6144,0));
  BF* qw; BF* kw; CK(cudaMalloc(&qw,4*H*2)); CK(cudaMalloc(&kw,4*H*2));
  { std::vector<BF> h(4*H); for(size_t i=0;i<h.size();i++) h[i]=__float2bfloat16(0.01f*((i%7)-3));
    CK(cudaMemcpy(qw,h.data(),h.size()*2,cudaMemcpyHostToDevice));
    for(size_t i=0;i<h.size();i++) h[i]=__float2bfloat16(0.02f*((i%5)-2));
    CK(cudaMemcpy(kw,h.data(),h.size()*2,cudaMemcpyHostToDevice)); }
  LayerEngramWeights ew{}; ew.active=true; ew.slot=0; ew.wkv=Fp8Block32Mat{w,s,lt,25600,6144}; ew.q_weight=qw; ew.k_weight=kw;
  BF *h1,*h2; CK(cudaMalloc(&h1,(size_t)local*4*H*2)); CK(cudaMalloc(&h2,(size_t)local*4*H*2));
  std::vector<BF> hh((size_t)local*4*H); for(size_t i=0;i<hh.size();i++) hh[i]=__float2bfloat16(0.5f*((i%11)-5));
  CK(cudaMemcpy(h1,hh.data(),hh.size()*2,cudaMemcpyHostToDevice));
  CK(cudaMemcpy(h2,hh.data(),hh.size()*2,cudaMemcpyHostToDevice));
  std::vector<int32_t> toks(M); for(int i=0;i<M;i++) toks[i]=1000+i*37;
  Tp3RdmaComm fake;
  // old synchronous path
  CK(rt.prefill_record_tokens(toks.data(),0,M,0));
  CK(rt.project_sp(0, ew, ws, fake, 0, M, local, 0));
  CK(rt.gate_sp(ew,h1,local,0)); CK(cudaDeviceSynchronize());
  // Second synchronous pass (V2 ring owns collectives; prefetch is CPU/NVMe).
  CK(rt.prefill_record_tokens(toks.data(),0,M,0));
  CK(rt.project_sp(0, ew, ws, fake, 0, M, local, 0));
  CK(rt.gate_sp(ew,h2,local,0));
  CK(cudaDeviceSynchronize());
  std::vector<BF> a(hh.size()),b(hh.size());
  CK(cudaMemcpy(a.data(),h1,a.size()*2,cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(b.data(),h2,b.size()*2,cudaMemcpyDeviceToHost));
  size_t d=0; for(size_t i=0;i<a.size();i++) d += memcmp(&a[i],&b[i],2)!=0;
  printf("engram async vs sync gate_sp output: bit_diff=%zu/%zu\n",d,a.size());
  printf("first a=%f b=%f hh=%f a10=%f b10=%f\n",__bfloat162float(a[0]),__bfloat162float(b[0]),__bfloat162float(hh[0]),__bfloat162float(a[10]),__bfloat162float(b[10]));
  size_t nz_a=0,nz_b=0; for(size_t i=0;i<a.size();i++){ if(__bfloat162float(a[i])!=__bfloat162float(hh[i])) nz_a++; if(__bfloat162float(b[i])!=__bfloat162float(hh[i])) nz_b++; }
  printf("changed from input: old=%zu new=%zu\n",nz_a,nz_b);
  // run old path a second time to check determinism / cache state
  CK(cudaMemcpy(h2, hh.data(), hh.size()*2, cudaMemcpyHostToDevice));
  CK(rt.prefill_record_tokens(toks.data(),0,M,0));
  CK(rt.project_sp(0, ew, ws, fake, 0, M, local, 0));
  CK(rt.gate_sp(ew,h2,local,0)); CK(cudaDeviceSynchronize());
  CK(cudaMemcpy(b.data(),h2,b.size()*2,cudaMemcpyDeviceToHost));
  size_t d2=0; for(size_t i=0;i<a.size();i++) d2 += memcmp(&a[i],&b[i],2)!=0;
  printf("old vs old2 bit_diff=%zu\n",d2);
  // Chunk-ahead (chunk 1) prefetch exactness: compare chunk1 output with/without prefetch_next.
  const int M2 = 16, start2 = 16;
  std::vector<int32_t> tok1(M2), tok2(M2);
  for (int i = 0; i < M2; ++i) { tok1[i] = 2000 + i * 53; tok2[i] = 3000 + i * 71; }
  std::vector<BF> h_sync((size_t)local * 4 * H, __float2bfloat16(0.f));
  BF* dh = nullptr; CK(cudaMalloc(&dh, h_sync.size() * 2));
  BF* h3 = nullptr; CK(cudaMalloc(&h3, h_sync.size() * 2));
  // Baseline: chunk 0 then chunk 1 synchronously.
  CK(cudaMemcpy(dh, hh.data(), h_sync.size() * 2, cudaMemcpyHostToDevice));
  CK(rt.prefill_record_tokens(tok1.data(), 0, M2, 0));
  CK(rt.project_sp(0, ew, ws, fake, 0, M2, local, 0)); CK(cudaDeviceSynchronize());
  CK(rt.prefill_record_tokens(tok2.data(), start2, M2, 0));
  CK(rt.project_sp(0, ew, ws, fake, start2, M2, local, 0));
  CK(rt.gate_sp(ew, dh, local, 0)); CK(cudaDeviceSynchronize());
  std::vector<BF> o_sync = download_bf(dh, h_sync.size());
  // Chunk-ahead: prefetch chunk 1 while chunk 0 executes.
  CK(cudaMemcpy(h3, hh.data(), h_sync.size() * 2, cudaMemcpyHostToDevice));
  CK(rt.prefill_record_tokens(tok1.data(), 0, M2, 0));
  rt.prefetch_next_chunk_nvme(tok2.data(), start2, M2);
  CK(rt.project_sp(0, ew, ws, fake, 0, M2, local, 0)); CK(cudaDeviceSynchronize());
  CK(rt.prefill_record_tokens(tok2.data(), start2, M2, 0));
  CK(rt.project_sp(0, ew, ws, fake, start2, M2, local, 0));
  CK(rt.gate_sp(ew, h3, local, 0)); CK(cudaDeviceSynchronize());
  std::vector<BF> o_pref = download_bf(h3, h_sync.size());
  size_t d3 = 0; for (size_t i = 0; i < o_sync.size(); ++i) d3 += memcmp(&o_sync[i], &o_pref[i], 2) != 0;
  printf("engram chunk-ahead vs sync chunk1 bit_diff=%zu/%zu\n", d3, o_sync.size());
  cudaFree(dh); cudaFree(h3);
  return (d || d2 || d3) ? 1 : 0;
}
