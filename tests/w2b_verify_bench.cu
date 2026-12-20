// W2-B single-Spark verify component probe (Spark 4, real 40-layer weights).
// M=1..8: 40-layer attention graph, 40-layer decode MoE (route+quant+plan+
// shared+decode), 80 mHC coeffs overlapped vs same-stream, head_screen top1.
#include "dsv41_aldrise.cuh"
#include "v2_decode_moe.cuh"
#include "v2_tma_moe.cuh"
#include "v2_prefill_kernels.cuh"
#include "v2_decode_plan.cuh"
#include "v2_decode_tma.cuh"
#include "head_screen.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>
using namespace aldrise_dsv41;
using namespace v2_moe;
using namespace v2_moe::decode;
static cudaStream_t g_st = nullptr;
#define CK(a) do{cudaError_t e_=(a); if(e_!=cudaSuccess){fprintf(stderr,"line %d %s: %s\n",__LINE__,#a,cudaGetErrorString(e_));exit(2);}}while(0)
static void make_bf16(std::vector<__nv_bfloat16>& v, size_t n, uint32_t seed, float scale=1.f){
    std::mt19937 rng(seed); std::normal_distribution<float> d(0.f,scale); v.resize(n);
    for(size_t i=0;i<n;i++) v[i]=__float2bfloat16_rn(d(rng));
}
template<class F> static double bench_graph(F f,int iters=5){
    cudaGraph_t g; cudaGraphExec_t ex;
    CK(cudaStreamSynchronize(g_st));
    CK(cudaStreamBeginCapture(g_st,cudaStreamCaptureModeThreadLocal)); f(); CK(cudaStreamEndCapture(g_st,&g));
    CK(cudaGraphInstantiate(&ex,g,nullptr,nullptr,0)); CK(cudaGraphDestroy(g));
    for(int i=0;i<2;i++) CK(cudaGraphLaunch(ex,g_st));
    cudaEvent_t a,b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    CK(cudaStreamSynchronize(g_st)); CK(cudaEventRecord(a,g_st));
    for(int i=0;i<iters;i++) CK(cudaGraphLaunch(ex,g_st));
    CK(cudaEventRecord(b,g_st)); CK(cudaEventSynchronize(b));
    float ms=0; CK(cudaEventElapsedTime(&ms,a,b));
    cudaEventDestroy(a); cudaEventDestroy(b); cudaGraphExecDestroy(ex);
    return 1000.0*ms/iters;
}
__global__ void k_dummy_ar(const __nv_bfloat16* src, __nv_bfloat16* dst, int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n) dst[i]=src[i];
}
int main(int argc,char**argv){
    int nl=argc>1?std::atoi(argv[1]):40;
    int rank=argc>2?std::atoi(argv[2]):0;
    std::string model_dir=argc>3?argv[3]:"/home/btgs_spark/models/aldrise_dsv41_1214/deepseek-ai--DeepSeek-V4.1-Flash-1214";
    cudaFree(0);
    CK(cudaStreamCreateWithFlags(&g_st,cudaStreamNonBlocking));
    int lp=0,gp=0; cudaDeviceGetStreamPriorityRange(&lp,&gp);
    cudaStream_t mhc_st; CK(cudaStreamCreateWithPriority(&mhc_st,cudaStreamNonBlocking,gp));
    ResidentModelWeights w; Tp3WeightLoader loader;
    if(!loader.load(model_dir.c_str(),rank,&w,g_st,nl,false,4.0,4)){fprintf(stderr,"load fail\n");return 2;}
    CK(cudaStreamSynchronize(g_st));
    printf("loaded %d layers\n",nl);
    using C13=v2_decode_moe::C13; using C2=v2_decode_moe::C2;
    const size_t w1bytes=(size_t)E*I*(H/2), sbytes=(size_t)E*I*(H/32), w2bytes=(size_t)E*H*(I/2);
    uint8_t *tw,*ts,*sarena; int* snext;
    CK(cudaMalloc(&tw,std::max(w1bytes,w2bytes))); CK(cudaMalloc(&ts,sbytes));
    CK(cudaMalloc(&sarena,(size_t)E*std::max(C13::cap,C2::cap))); CK(cudaMalloc(&snext,sizeof(int)*E));
    struct Pk{uint8_t*z13=nullptr;int s13=0;uint8_t*z2=nullptr;int s2=0;W13Maps w13{};};
    std::vector<Pk> pk(nl);
    auto encode=[&](auto tag,const uint8_t* src,const uint8_t* up,uint8_t** dst,int* stride){
        using C=v2_decode_moe::Codec<decltype(tag)::value>;
        CK(prepare_scales<decltype(tag)::value>(sarena,src,up,snext,nullptr,g_st)); CK(cudaStreamSynchronize(g_st));
        std::vector<int> nh(E); CK(cudaMemcpy(nh.data(),snext,sizeof(int)*E,cudaMemcpyDeviceToHost));
        int words=*std::max_element(nh.begin(),nh.end()); int st=C::fixed+4*words;
        uint8_t*d; CK(cudaMalloc(&d,(size_t)E*st)); CK(cudaMemcpy2D(d,st,sarena,C::cap,st,E,cudaMemcpyDeviceToDevice));
        *dst=d; *stride=st;
    };
    for(int l=0;l<nl;l++){
        auto& r=w.layers[l].moe.routed;
        if(!r.w1_weight||r.num_experts!=E||r.inter_dim!=I)continue;
        encode(std::integral_constant<int,N13>{},r.w1_scale,r.w3_scale,&pk[l].z13,&pk[l].s13);
        encode(std::integral_constant<int,N2>{},r.w2_scale,nullptr,&pk[l].z2,&pk[l].s2);
        uint8_t*w1=const_cast<uint8_t*>(r.w1_weight),*s1=const_cast<uint8_t*>(r.w1_scale);
        uint8_t*w3=const_cast<uint8_t*>(r.w3_weight),*s3=const_cast<uint8_t*>(r.w3_scale);
        uint8_t*w2=const_cast<uint8_t*>(r.w2_weight);
        CK(pack_w13(w1,s1,tw,ts,g_st)); CK(cudaMemcpyAsync(w1,tw,w1bytes,cudaMemcpyDeviceToDevice,g_st));
        CK(cudaMemcpyAsync(s1,ts,sbytes,cudaMemcpyDeviceToDevice,g_st));
        CK(pack_w13(w3,s3,tw,ts,g_st)); CK(cudaMemcpyAsync(w3,tw,w1bytes,cudaMemcpyDeviceToDevice,g_st));
        CK(cudaMemcpyAsync(s3,ts,sbytes,cudaMemcpyDeviceToDevice,g_st));
        CK(pack_w2(w2,tw,g_st)); CK(cudaMemcpyAsync(w2,tw,w2bytes,cudaMemcpyDeviceToDevice,g_st));
        CK(prepare_w13(pk[l].w13,r.w1_weight,r.w1_scale,r.w3_weight,r.w3_scale));
    }
    CK(cudaStreamSynchronize(g_st));
    printf("packed routed\n");

    // Combined buffers
    const int maxM=8;
    Fp8GemmWorkspace fp8; CK(fp8.init(128,32768,32768));
    NsaMhcState nsa; CK(nsa.init(0,135168,128,4)); CK(nsa.reset(g_st));
    Mxfp4MoeWorkspace moe_ws; CK(moe_ws.init(maxM,4));
    uint8_t *y,*ys,*xf,*xs,*routes; bf16* out; float *shared,*tmpb; v2_decode_moe::Plan* plan;
    DeviceStepState* d_step;
    CK(cudaMalloc(&y,(size_t)maxM*K*I)); CK(cudaMalloc(&ys,(size_t)maxM*K*N2));
    CK(cudaMalloc(&xf,(size_t)maxM*H)); CK(cudaMalloc(&xs,(size_t)maxM*N13));
    CK(cudaMalloc(&routes,(size_t)maxM*48)); CK(cudaMalloc(&out,(size_t)maxM*H*2));
    CK(cudaMalloc(&shared,(size_t)maxM*H*4)); CK(cudaMalloc(&tmpb,scratch_bytes(maxM)+1024));
    CK(cudaMalloc(&plan,sizeof(v2_decode_moe::Plan))); CK(cudaMalloc((void**)&d_step,sizeof(DeviceStepState)));
    __nv_bfloat16 *dx,*xatt; CK(cudaMalloc(&dx,(size_t)maxM*H*2)); CK(cudaMalloc(&xatt,(size_t)maxM*H*2));
    HeadScreen hs; bool hs_ok=false;
    if(w.lm_head_bf16_tp){ hs_ok = hs.init(w.lm_head_bf16_tp,tp_vocab_shard(4),tp_vocab_shard(4),0,g_st)==cudaSuccess; CK(cudaStreamSynchronize(g_st)); }
    Top1Pair* d_top1; CK(cudaMalloc(&d_top1,maxM*sizeof(Top1Pair)));
    printf("head_screen=%d\n",int(hs_ok));
    printf("M | attn40L | moe40L | mhc_same | mhc_fork(ev) | head_top1 | est_total(noen/ring)\n");
    for(int M=1;M<=8;M++){
        std::vector<__nv_bfloat16> base; make_bf16(base,(size_t)M*H,4242,1.f);
        std::vector<__nv_bfloat16> row0(base.begin(),base.begin()+H);
        std::mt19937 rng(99); std::normal_distribution<float> nd(0.f,0.03f);
        for(int r=1;r<M;r++) for(int c=0;c<H;c++) base[(size_t)r*H+c]=__float2bfloat16_rn(__bfloat162float(row0[c])*(1.f+nd(rng)));
        CK(cudaMemcpy(dx,base.data(),(size_t)M*H*2,cudaMemcpyHostToDevice));
        CK(cudaMemcpy(xatt,base.data(),(size_t)M*H*2,cudaMemcpyHostToDevice));
        DeviceStepState hstep{}; hstep.start_pos=48; hstep.rows=M;
        for(int r=0;r<M;r++){hstep.tokens[r]=300+r;hstep.positions[r]=48+r;hstep.parent[r]=r-1;hstep.anc_mask[r]=(r==63)?~0ull:((1ull<<(r+1))-1);}
        CK(cudaMemcpy(d_step,&hstep,sizeof(hstep),cudaMemcpyHostToDevice));
        double t_attn=bench_graph([&]{ for(int l=0;l<nl;l++) CK(nsa.attention_decode_graph(l,xatt,w.layers[l].attn,fp8,d_step,M,out,g_st)); },3);
        double t_moe=bench_graph([&]{
            for(int l=0;l<nl;l++){
                const auto& r=w.layers[l].moe.routed;
                CK(moe_ws.route_sp(dx,w.layers[l].moe,routes,M,g_st));
                CK(fp8.quantize_act(dx,xf,xs,M,HIDDEN_DIM,g_st));
                k_v2_build_decode_plan<<<1,512,0,g_st>>>(plan,reinterpret_cast<const v2_decode_plan_detail::Route48*>(routes),M);
                CK(cudaGetLastError());
                CK(moe_ws.v2_shared_fp32(xf,xs,w.layers[l].moe,fp8,shared,M,g_st));
                Params p{}; p.w1_packed=const_cast<uint8_t*>(r.w1_weight); p.w3_packed=const_cast<uint8_t*>(r.w3_weight);
                p.w2_packed=const_cast<uint8_t*>(r.w2_weight); p.z13={pk[l].z13,pk[l].s13}; p.z2={pk[l].z2,pk[l].s2};
                p.plan=plan; p.x=xf; p.xs=xs; p.y=y; p.ys=ys; p.shared=shared; p.out=out; p.m=M;
                CK(launch_v2_decode_moe(p,g_st));
            }
        },3);
        // mHC: same stream vs mhc_stream events with dummy AR on main stream
        __nv_bfloat16 *hbuf,*hnorm,*ar_in,*ar_out; float *pre,*post,*comb;
        CK(cudaMalloc(&hbuf,(size_t)M*HC_FLAT_DIM*2)); CK(cudaMalloc(&hnorm,(size_t)M*H*2));
        CK(cudaMalloc(&ar_in,(size_t)M*H*2)); CK(cudaMalloc(&ar_out,(size_t)M*H*2));
        CK(cudaMalloc(&pre,(size_t)M*HC_MULT*4)); CK(cudaMalloc(&post,(size_t)M*HC_MULT*4));
        CK(cudaMalloc(&comb,(size_t)M*HC_MULT*HC_MULT*4)); CK(cudaMemset(hbuf,0,(size_t)M*HC_FLAT_DIM*2));
        cudaEvent_t ef,ej; CK(cudaEventCreateWithFlags(&ef,cudaEventDisableTiming)); CK(cudaEventCreateWithFlags(&ej,cudaEventDisableTiming));
        double t_mhc_same=bench_graph([&]{
            for(int l=0;l<nl;l++){
                const auto& m=w.layers[l].mhc;
                CK(nsa.mhc_compute_coeffs(hbuf,m.hc_attn_fn,m.hc_attn_scale,m.hc_attn_base,pre,post,comb,M,g_st));
                k_dummy_ar<<<(M*H+255)/256,256,0,g_st>>>(ar_in,ar_out,M*H); CK(cudaGetLastError());
                CK(nsa.mhc_post_and_next_collapse(ar_out,hbuf,post,comb,hbuf,pre,w.layers[l].attn_norm,hnorm,nullptr,-1,M,g_st));
                CK(nsa.mhc_compute_coeffs(hbuf,m.hc_ffn_fn,m.hc_ffn_scale,m.hc_ffn_base,pre,post,comb,M,g_st));
                k_dummy_ar<<<(M*H+255)/256,256,0,g_st>>>(ar_in,ar_out,M*H); CK(cudaGetLastError());
                CK(nsa.mhc_post_and_next_collapse(ar_out,hbuf,post,comb,hbuf,pre,w.layers[l].ffn_norm,hnorm,nullptr,-1,M,g_st));
            }
        },3);
        double t_mhc_fork=bench_graph([&]{
            for(int l=0;l<nl;l++){
                const auto& m=w.layers[l].mhc;
                CK(cudaEventRecord(ef,g_st)); CK(cudaStreamWaitEvent(mhc_st,ef,0));
                k_dummy_ar<<<(M*H+255)/256,256,0,g_st>>>(ar_in,ar_out,M*H); CK(cudaGetLastError());
                CK(nsa.mhc_compute_coeffs(hbuf,m.hc_attn_fn,m.hc_attn_scale,m.hc_attn_base,pre,post,comb,M,mhc_st));
                CK(cudaEventRecord(ej,mhc_st)); CK(cudaStreamWaitEvent(g_st,ej,0));
                CK(nsa.mhc_post_and_next_collapse(ar_out,hbuf,post,comb,hbuf,pre,w.layers[l].attn_norm,hnorm,nullptr,-1,M,g_st));
                CK(cudaEventRecord(ef,g_st)); CK(cudaStreamWaitEvent(mhc_st,ef,0));
                k_dummy_ar<<<(M*H+255)/256,256,0,g_st>>>(ar_in,ar_out,M*H); CK(cudaGetLastError());
                CK(nsa.mhc_compute_coeffs(hbuf,m.hc_ffn_fn,m.hc_ffn_scale,m.hc_ffn_base,pre,post,comb,M,mhc_st));
                CK(cudaEventRecord(ej,mhc_st)); CK(cudaStreamWaitEvent(g_st,ej,0));
                CK(nsa.mhc_post_and_next_collapse(ar_out,hbuf,post,comb,hbuf,pre,w.layers[l].ffn_norm,hnorm,nullptr,-1,M,g_st));
            }
        },3);
        double t_head=0;
        if(hs_ok) t_head=bench_graph([&]{ CK(hs.top1(dx,d_top1,M,g_st)); },5);
        double est=(t_attn+t_moe+t_mhc_fork+t_head)/1000;
        printf("%d | %.2f | %.2f | %.2f | %.2f | %.2f | %.2f ms\n",M,t_attn/1000,t_moe/1000,t_mhc_same/1000,t_mhc_fork/1000,t_head/1000,est);
        fflush(stdout);
        cudaEventDestroy(ef); cudaEventDestroy(ej);
        cudaFree(hbuf); cudaFree(hnorm); cudaFree(ar_in); cudaFree(ar_out); cudaFree(pre); cudaFree(post); cudaFree(comb);
    }
    return 0;
}
