#include "../src/dspark16_pool.cu"
#include <cstdio>
#include <vector>
#include <cmath>
using namespace aldrise_dsv41::dspark16_impl;
static float cpu_nib(int n){ static const float t[8]={0.f,0.5f,1.f,1.5f,2.f,3.f,4.f,6.f}; float v=t[n&7]; return (n&8)?-v:v; }
static float cpu_scale(unsigned e){ if(e==255) return NAN; if(e==0) return 0.f; uint32_t u=e<<23; float f; memcpy(&f,&u,4); return f; }
int main(){
  const int V=1024;
  // test decode word order
  uint8_t wtest=0x35; // low nibble 5 ->1.5? high nibble3 ->1.5? use 0x27: low7=6, high2=1
  wtest=0x72; // low 2=1, high7=6 => bytes? low nibble even element
  float2 gpu=std::vector<float2>{}[0], dummy; // no-op
  // copy test to GPU via a tiny kernel call using k_mark_proj_embed? easier test encode in bigram
  // Build p1/p2, cand weights/scales, logits; test bigram kernel against CPU.
  std::vector<float> p1(256),p2(128), logits(V);
  for(int i=0;i<256;i++) p1[i]=(i%17-8)*0.1f;
  for(int i=0;i<128;i++) p2[i]=(i%11-5)*0.07f;
  for(int i=0;i<V;i++) logits[i]=((i*37)%1000-500)*0.001f;
  std::vector<uint8_t> cw((size_t)V*128), cs((size_t)V*8);
  for(size_t i=0;i<cw.size();i++) cw[i]=(uint8_t)((i*2654435761u)>>24);
  for(size_t i=0;i<cs.size();i++) cs[i]=(uint8_t)(120+(i%5));
  // CPU bigram score
  std::vector<float> cscore(V);
  for(int c=0;c<V;c++){
    float acc=0;
    for(int d=0;d<256;d++){
      int byte=cw[(size_t)c*128 + d/2];
      int nib=(d&1)? (byte>>4):(byte&15);
      float wv=cpu_nib(nib)*cpu_scale(cs[(size_t)c*8 + d/32]);
      float coef=p1[d]+(d<128?p2[d]:0.f);
      acc=fmaf(wv,coef,acc);
    }
    cscore[c]=logits[c]+acc;
  }
  float *dp1,*dp2,*dlog,*dscr,*dcw,*dcs; uint8_t *dwc,*dws;
  cudaMalloc(&dp1,256*4); cudaMalloc(&dp2,128*4); cudaMalloc(&dlog,V*4); cudaMalloc(&dscr,V*4);
  cudaMalloc(&dwc,cw.size()); cudaMalloc(&dws,cs.size());
  cudaMemcpy(dp1,p1.data(),256*4,cudaMemcpyHostToDevice); cudaMemcpy(dp2,p2.data(),128*4,cudaMemcpyHostToDevice);
  cudaMemcpy(dlog,logits.data(),V*4,cudaMemcpyHostToDevice); cudaMemcpy(dwc,cw.data(),cw.size(),cudaMemcpyHostToDevice);
  cudaMemcpy(dws,cs.data(),cs.size(),cudaMemcpyHostToDevice);
  // KernelArgs dummy with grp_slot zeros, logits_base
  KernelArgs ha{}; ha.grp_slot[0][0]=0; KernelArgs* da; cudaMalloc(&da,sizeof(KernelArgs)); cudaMemcpy(da,&ha,sizeof(ha),cudaMemcpyHostToDevice);
  k_mark_bigram<<<(V+7)/8,256,0,0>>>(dp1,dp2,dlog,da,0,0,0,dwc,dws,dscr,V,V);
  cudaError_t e=cudaDeviceSynchronize(); printf("bigram sync %s\n",cudaGetErrorString(e));
  std::vector<float> gs(V); cudaMemcpy(gs.data(),dscr,V*4,cudaMemcpyDeviceToHost);
  double maxd=0; int bad=0; for(int c=0;c<V;c++){ double d=fabs(gs[c]-cscore[c]); if(d>maxd)maxd=d; if(d>1e-3) bad++; }
  printf("bigram maxdiff=%g bad=%d\n",maxd,bad);
  if(bad){ for(int c=0;c<5;c++) printf("c%d gpu=%f cpu=%f\n",c,gs[c],cscore[c]); }
  // test proj_embed decode against CPU
  const int rows=8, cols=5120;
  std::vector<__nv_bfloat16> emb((size_t)2*cols); std::vector<float> ef(2*cols);
  for(size_t i=0;i<emb.size();++i){ float v=((int)(i%201)-100)/500.f; emb[i]=__float2bfloat16_rn(v); ef[i]=__bfloat162float(emb[i]); }
  std::vector<uint8_t> pw((size_t)rows*(cols/2)), ps((size_t)rows*(cols/32));
  for(size_t i=0;i<pw.size();i++) pw[i]=(uint8_t)((i*40503u)>>24);
  for(size_t i=0;i<ps.size();i++) ps[i]=(uint8_t)(120+(i%4));
  std::vector<float> biasv(rows); for(int i=0;i<rows;i++) biasv[i]=0.25f*i;
  std::vector<__nv_bfloat16> hb(rows); for(int i=0;i<rows;i++) hb[i]=__float2bfloat16_rn(biasv[i]);
  __nv_bfloat16 *de,*dhb; int32_t *dtok; float *dout;
  cudaMalloc(&de,emb.size()*2); cudaMalloc(&dhb,rows*2); cudaMalloc(&dtok,4); cudaMalloc(&dout,rows*4);
  int t0=1; cudaMemcpy(&t0,dtok,0,cudaMemcpyHostToDevice);
  cudaMemcpy(de,emb.data(),emb.size()*2,cudaMemcpyHostToDevice); cudaMemcpy(dhb,hb.data(),rows*2,cudaMemcpyHostToDevice);
  cudaMemcpy(dtok,&t0,4,cudaMemcpyHostToDevice);
  uint8_t *dpw,*dps; cudaMalloc(&dpw,pw.size()); cudaMalloc(&dps,ps.size());
  cudaMemcpy(dpw,pw.data(),pw.size(),cudaMemcpyHostToDevice); cudaMemcpy(dps,ps.data(),ps.size(),cudaMemcpyHostToDevice);
  k_mark_proj_embed<<<(rows+3)/4,128,5120*4,0>>>(de,dtok,dpw,dps,dhb,dout,rows,cols);
  e=cudaDeviceSynchronize(); printf("proj sync %s\n",cudaGetErrorString(e));
  std::vector<float> go(rows); cudaMemcpy(go.data(),dout,rows*4,cudaMemcpyDeviceToHost);
  double pmax=0;
  for(int r=0;r<rows;r++){
    float sum=0;
    for(int d=0;d<cols;d++){
      int byte=pw[(size_t)r*(cols/2)+d/2]; int nib=(d&1)?(byte>>4):(byte&15);
      sum=fmaf(cpu_nib(nib)*cpu_scale(ps[(size_t)r*(cols/32)+d/32]), ef[(size_t)t0*cols+d], sum);
    }
    sum+=biasv[r];
    double d=fabs(sum-go[r]); if(d>pmax)pmax=d;
    if(r<3) printf("row%d gpu=%f cpu=%f diff=%g\n",r,go[r],sum,d);
  }
  printf("proj maxdiff=%g\n",pmax);
  return 0;
}
