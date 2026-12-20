#include "mhc_kernels_impl.cuh"
#include <cstdio>
#include <vector>
#include <random>
#include <cuda_runtime.h>
using BF=__nv_bfloat16;
#define CK(...) do{cudaError_t e=(__VA_ARGS__); if(e!=cudaSuccess){fprintf(stderr,"ERR %s %d %s\n",#__VA_ARGS__,__LINE__,cudaGetErrorString(e));exit(1);}}while(0)
int main(){
  using namespace aldrise_dsv41;
  const int M=64; size_t S=size_t(M)*20480,D=size_t(M)*5120;
  std::mt19937 rng(7); std::normal_distribution<float> nd(0,0.5f);
  std::vector<BF> hh(S),bb(D); for(auto&v:hh)v=__float2bfloat16(nd(rng)); for(auto&v:bb)v=__float2bfloat16(nd(rng));
  std::vector<float> pv(M*4),cv(M*16),npv(M*4),fn(24*20480),ba(24),sc(3);
  for(auto&v:pv)v=nd(rng); for(auto&v:cv)v=nd(rng); for(auto&v:npv)v=nd(rng);
  for(auto&v:fn)v=nd(rng); for(auto&v:ba)v=nd(rng); for(auto&v:sc)v=nd(rng);
  BF *h,*br,*sh,*wt,*ho1,*ho2,*x1,*x2;
  float *post,*comb,*pre,*hfn,*hba,*hsc,*rms,*mix,*op1,*opp1,*oc1,*op2,*opp2,*oc2;
  CK(cudaMalloc(&h,S*2)); CK(cudaMemcpy(h,hh.data(),S*2,cudaMemcpyHostToDevice));
  CK(cudaMalloc(&br,D*2)); CK(cudaMemcpy(br,bb.data(),D*2,cudaMemcpyHostToDevice));
  CK(cudaMalloc(&sh,D*2)); CK(cudaMemset(sh,0,D*2));
  CK(cudaMalloc(&wt,5120*2)); CK(cudaMemcpy(wt,hh.data(),5120*2,cudaMemcpyHostToDevice));
  CK(cudaMalloc(&ho1,S*2)); CK(cudaMalloc(&ho2,S*2)); CK(cudaMalloc(&x1,D*2)); CK(cudaMalloc(&x2,D*2));
  CK(cudaMalloc(&post,pv.size()*4)); CK(cudaMemcpy(post,pv.data(),pv.size()*4,cudaMemcpyHostToDevice));
  CK(cudaMalloc(&comb,cv.size()*4)); CK(cudaMemcpy(comb,cv.data(),cv.size()*4,cudaMemcpyHostToDevice));
  CK(cudaMalloc(&pre,npv.size()*4)); CK(cudaMemcpy(pre,npv.data(),npv.size()*4,cudaMemcpyHostToDevice));
  CK(cudaMalloc(&hfn,fn.size()*4)); CK(cudaMemcpy(hfn,fn.data(),fn.size()*4,cudaMemcpyHostToDevice));
  CK(cudaMalloc(&hba,ba.size()*4)); CK(cudaMemcpy(hba,ba.data(),ba.size()*4,cudaMemcpyHostToDevice));
  CK(cudaMalloc(&hsc,sc.size()*4)); CK(cudaMemcpy(hsc,sc.data(),sc.size()*4,cudaMemcpyHostToDevice));
  CK(cudaMalloc(&rms,M*4*4)); CK(cudaMalloc(&mix,(size_t)M*4*24*4));
  CK(cudaMalloc(&op1,M*4*4)); CK(cudaMalloc(&opp1,M*4*4)); CK(cudaMalloc(&oc1,M*16*4));
  CK(cudaMalloc(&op2,M*4*4)); CK(cudaMalloc(&opp2,M*4*4)); CK(cudaMalloc(&oc2,M*16*4));
  mhc_detail::launch_mhc_post_and_next_collapse(br,h,post,comb,ho1,pre,wt,x1,nullptr,-1,M,0);
  mhc_detail::launch_mhc_compute_coeffs(ho1,hfn,hsc,hba,rms,mix,nullptr,op1,opp1,oc1,M,0);
  mhc_detail::launch_mhc_post_and_next_coeffs(br,h,post,comb,ho2,pre,wt,x2,nullptr,-1,
      hfn,hsc,hba,op2,opp2,oc2,M,0,nullptr);
  CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
  std::vector<BF> a(S),b(S),xa(D),xb(D); std::vector<float> p1(M*4),p2(M*4),q1(M*4),q2(M*4),c1(M*16),c2(M*16);
  CK(cudaMemcpy(a.data(),ho1,S*2,cudaMemcpyDeviceToHost)); CK(cudaMemcpy(b.data(),ho2,S*2,cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(xa.data(),x1,D*2,cudaMemcpyDeviceToHost)); CK(cudaMemcpy(xb.data(),x2,D*2,cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(p1.data(),op1,p1.size()*4,cudaMemcpyDeviceToHost)); CK(cudaMemcpy(p2.data(),op2,p2.size()*4,cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(q1.data(),opp1,q1.size()*4,cudaMemcpyDeviceToHost)); CK(cudaMemcpy(q2.data(),opp2,q2.size()*4,cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(c1.data(),oc1,c1.size()*4,cudaMemcpyDeviceToHost)); CK(cudaMemcpy(c2.data(),oc2,c2.size()*4,cudaMemcpyDeviceToHost));
  size_t dh=0,dx=0,dp=0,dpo=0,dc=0;
  for(size_t i=0;i<S;i++) dh+=memcmp(&a[i],&b[i],2)!=0;
  for(size_t i=0;i<D;i++) dx+=memcmp(&xa[i],&xb[i],2)!=0;
  for(size_t i=0;i<p1.size();i++) dp+=memcmp(&p1[i],&p2[i],4)!=0;
  for(size_t i=0;i<q1.size();i++) dpo+=memcmp(&q1[i],&q2[i],4)!=0;
  for(size_t i=0;i<c1.size();i++) dc+=memcmp(&c1[i],&c2[i],4)!=0;
  printf("fused exactness h=%zu x=%zu pre=%zu post=%zu comb=%zu\n",dh,dx,dp,dpo,dc);
  if(dh||dx||dp||dpo||dc) return 1;
  // addend=0 must be bit-exact with addend=nullptr
  mhc_detail::launch_mhc_post_and_next_coeffs(br,h,post,comb,ho2,pre,wt,x2,nullptr,-1,
      hfn,hsc,hba,op2,opp2,oc2,M,0,sh);
  CK(cudaDeviceSynchronize());
  CK(cudaMemcpy(b.data(),ho2,S*2,cudaMemcpyDeviceToHost));
  size_t dz=0; for(size_t i=0;i<S;i++) dz+=memcmp(&a[i],&b[i],2)!=0;
  printf("zero-addend exactness h=%zu\n",dz);
  return dz?1:0;
}
