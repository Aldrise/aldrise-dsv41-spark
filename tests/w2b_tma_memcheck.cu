// Focused memcheck + graph replay test for the M>16 TMA decode MoE path.
#include "v2_decode_tma.cuh"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
using namespace v2_moe;
using namespace aldrise_dsv41;
#define CK(a) do{cudaError_t e_=(a); if(e_!=cudaSuccess){fprintf(stderr,"line %d %s: %s\n",__LINE__,#a,cudaGetErrorString(e_));exit(2);}}while(0)
int main(){
  cudaStream_t st; CK(cudaStreamCreateWithFlags(&st,cudaStreamNonBlocking));
  const int MAXM=128;
  uint8_t *w1,*w3,*s1,*s3,*w2,*ws2,*x,*xs,*y,*ys;
  float *shared,*tmp; __nv_bfloat16* out;
  Tile* tiles; int* tokens; float* weights; int* pair; int* nt_dev; v2_decode_tma::Route48* routes;
  CK(cudaMalloc(&w1,(size_t)E*I*(H/2))); CK(cudaMalloc(&w3,(size_t)E*I*(H/2)));
  CK(cudaMalloc(&s1,(size_t)E*I*(H/32))); CK(cudaMalloc(&s3,(size_t)E*I*(H/32)));
  CK(cudaMalloc(&w2,(size_t)E*H*(I/2))); CK(cudaMalloc(&ws2,(size_t)E*H*(I/32)));
  CK(cudaMalloc(&x,(size_t)MAXM*H)); CK(cudaMalloc(&xs,(size_t)MAXM*(H/32)));
  CK(cudaMalloc(&y,(size_t)MAXM*K*I)); CK(cudaMalloc(&ys,(size_t)MAXM*K*(I/32)));
  CK(cudaMalloc(&shared,(size_t)MAXM*H*4)); CK(cudaMemset(shared,0,(size_t)MAXM*H*4));
  CK(cudaMalloc(&tmp,scratch_bytes(MAXM)+1024));
  CK(cudaMalloc(&out,(size_t)MAXM*H*2));
  CK(cudaMalloc(&tiles,(E+8)*sizeof(Tile))); CK(cudaMalloc(&tokens,MAXM*K*4));
  CK(cudaMalloc(&weights,MAXM*K*4)); CK(cudaMalloc(&pair,MAXM*K*4)); CK(cudaMalloc(&nt_dev,4));
  CK(cudaMalloc(&routes,MAXM*sizeof(*routes)));
  W13Maps w13{}; CK(prepare_w13(w13,w1,s1,w3,s3));
  std::mt19937 rng(3);
  for (int M : {64, 96, 128}) {
    const int mpad=(M+3)&~3;
    std::vector<v2_decode_tma::Route48> hr(M);
    for(int t=0;t<M;t++){
      std::vector<int> chosen;
      while((int)chosen.size()<K){ int e=int(rng()%E); if(std::find(chosen.begin(),chosen.end(),e)==chosen.end()) chosen.push_back(e); }
      std::sort(chosen.begin(),chosen.end());
      for(int j=0;j<K;j++){hr[t].ids[j]=chosen[j]; hr[t].w[j]=0.1f*(j+1);}
    }
    CK(cudaMemcpy(routes,hr.data(),M*sizeof(*routes),cudaMemcpyHostToDevice));
    W2Maps w2m{}; CK(prepare_w2(w2m,y,w2,mpad));
    auto body=[&](){
      v2_decode_tma::k_build_plan<<<1,512>>>(routes,M,tiles,tokens,weights,pair,nt_dev);
      CK(cudaGetLastError());
      CK(launch_v2_tma_w13_dev(w13,x,xs,tiles,nt_dev,tokens,weights,y,ys,H,H/32,48,st));
      CK(launch_v2_flat_w2_dev(w2m,ys,ws2,tiles,nt_dev,pair,mpad,shared,tmp,out,4,st));
    };
    body(); CK(cudaStreamSynchronize(st));
    cudaGraph_t g; cudaGraphExec_t ex;
    CK(cudaStreamBeginCapture(st,cudaStreamCaptureModeGlobal));
    body();
    CK(cudaStreamEndCapture(st,&g));
    CK(cudaGraphInstantiate(&ex,g,nullptr,nullptr,0));
    CK(cudaGraphDestroy(g));
    CK(cudaGraphLaunch(ex,st)); CK(cudaStreamSynchronize(st));
    CK(cudaGraphLaunch(ex,st)); CK(cudaStreamSynchronize(st));
    cudaGraphExecDestroy(ex);
    printf("TMA M=%d memcheck/graph OK\n", M);
  }
  return 0;
}
