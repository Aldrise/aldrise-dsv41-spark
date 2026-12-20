// W6-A indexer stage breakdown at large context (128K source / 128K masked).
#include "dsv41_aldrise.cuh"
#include "v2_mxfp4_index.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace aldrise_dsv41;
namespace v2i = aldrise_dsv41::v2_idx;
#define CK(x) do { cudaError_t e_=(x); if(e_!=cudaSuccess){ fprintf(stderr,"CUDA %s:%d %s: %s\n",__FILE__,__LINE__,#x,cudaGetErrorString(e_)); exit(1);} } while(0)
static uint32_t xs(uint32_t& s){ s^=s<<13; s^=s>>17; s^=s<<5; return s; }
static float uf(uint32_t& s){ return (int(xs(s)>>8)/16777216.0f)*2.f-1.f; }
static size_t index_score_words(int tp, int rows, int seq) { (void)tp; return std::max(size_t(256)*seq, size_t(std::min(1024,(rows+3)/4))*std::min(seq,65536)); }

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    const int M=16384, LV=4096, MAXSEQ=135168, rank=0;
    const int chunk_start = argc>1 ? std::atoi(argv[1]) : 114688;
    const int layer = argc>2 ? std::atoi(argv[2]) : 20;
    const int ratio = (layer<20)?2:1;
    const int mask_bytes = ((chunk_start+M+127)/128)*16;
    const int MAXKEYS = v2i::XML_MAX_KEYS;
    std::vector<float> center(8*128), camp(8);
    uint32_t rng=0x1234567u;
    for(int c=0;c<8;c++){ for(int d=0;d<128;d++) center[c*128+d]=0.f; camp[c]=0.8f+0.2f*std::fabs(uf(rng));
        for(int bi=0;bi<2;bi++){ int blk=bi==0?(c&1):(2+((c>>1)&1)); int st=(c*7+blk*13)&31; float vals[4],nrm=0;
            for(int j=0;j<4;j++){vals[j]=uf(rng);nrm+=vals[j]*vals[j];} nrm=std::sqrt(nrm)+1e-6f; float target=bi==0?2.0f:0.7f;
            for(int j=0;j<4;j++){int id=(st+j*7)&31; center[c*128+blk*32+id]=vals[j]*(target/nrm);} } }
    std::vector<__nv_bfloat16> hk((size_t)MAXKEYS*128);
    for(int i=0;i<MAXKEYS;i++){ int topic=(i/1024)%8; for(int d=0;d<128;d++) hk[(size_t)i*128+d]=__float2bfloat16_rn(center[topic*128+d]*camp[topic]+0.02f*uf(rng)); }
    std::vector<__nv_bfloat16> hq((size_t)LV*INDEX_HEADS*INDEX_HEAD_DIM);
    std::vector<float> hw((size_t)LV*INDEX_HEADS);
    for(int r=0;r<LV;r++){ int topic=(r/256)%8,t2=(topic+1)%8; for(int h=0;h<INDEX_HEADS;h++){ float ah=0.85f+0.3f*std::fabs(uf(rng)),bh=0.03f;
        hw[(size_t)r*INDEX_HEADS+h]=0.03f+0.02f*uf(rng);
        for(int d=0;d<INDEX_HEAD_DIM;d++) hq[((size_t)r*INDEX_HEADS+h)*INDEX_HEAD_DIM+d]=__float2bfloat16_rn(ah*(0.7f*center[topic*128+d]*camp[topic]+0.15f*center[t2*128+d]*camp[t2])+bh*uf(rng)); } }
    __nv_bfloat16 *d_iq=0,*d_k=0; float* d_iw=0;
    CK(cudaMalloc(&d_iq,hq.size()*2)); CK(cudaMalloc(&d_iw,hw.size()*4)); CK(cudaMalloc(&d_k,hk.size()*2));
    CK(cudaMemcpy(d_iq,hq.data(),hq.size()*2,cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_iw,hw.data(),hw.size()*4,cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_k,hk.data(),hk.size()*2,cudaMemcpyHostToDevice));
    const size_t score_words = index_score_words(4,M,MAXSEQ);
    float* d_scores=0; CK(cudaMalloc(&d_scores,score_words*4));
    uint8_t *d_cmask=0,*d_clocal=0;
    CK(cudaMalloc(&d_cmask,(size_t)M*mask_bytes));
    CK(cudaMalloc(&d_clocal,(size_t)LV*mask_bytes));
    int32_t* d_topk=0; CK(cudaMalloc(&d_topk,(size_t)LV*INDEX_TOPK*4));
    v2i::Mxfp4Scratch sc; sc.tile_cap=LV;
    CK(cudaMalloc(&sc.raw,(size_t)MAXKEYS*64));
    CK(cudaMalloc(&sc.pk,(size_t)MAXKEYS*4*16));
    CK(cudaMalloc(&sc.ks,(size_t)MAXKEYS*4));
    CK(cudaMalloc(&sc.env,(size_t)v2i::XML_MAX_PAGES*sizeof(tp4fast::PageEnvelope)));
    CK(cudaMalloc(&sc.pq,(size_t)sc.tile_cap*128*16));
    CK(cudaMalloc(&sc.sq,(size_t)sc.tile_cap*32*4));
    CK(cudaMalloc(&sc.thr,(size_t)sc.tile_cap*4));
    CK(cudaMalloc(&sc.reject,(size_t)sc.tile_cap*v2i::XML_MAX_PAGES));
    if (layer==20) CK(cudaMemset(d_cmask,0,(size_t)M*mask_bytes));
    else {
        // generate a realistic 2048-block candidate mask per row (contiguous pseudo-random start)
        // by running source layer first via run_mxfp4_index
        v2i::Mxfp4Scratch s0=sc;
        CK(v2i::run_mxfp4_index(d_iq,d_iw,d_k,d_scores,score_words,d_cmask,d_clocal,d_topk,
                                MAXSEQ,rank,4,20,1,chunk_start,M,LV,true,s0,(cudaStream_t)0));
    }
    const int first=chunk_start+rank;
    const int last_vis=std::min(MAXSEQ,(first+(LV-1)*4+1)/ratio);
    const int nkeys=(last_vis+63)/64*64, n=LV, pitch=(last_vis+3)&~3;
    const size_t cap_raw=(score_words/(size_t)pitch)&~size_t(3);
    const int cap=(int)std::min<size_t>((size_t)n,cap_raw);
    const int npages=(last_vis+63)/64;
    const bool source=(layer==v2i::XML_MAX_KEYS?false:layer==CANDIDATE_SOURCE_L);
    const bool later=(layer>CANDIDATE_SOURCE_L);
    const bool screen=true;
    const bool masked_later=later && !source && ratio==1 && MAXSEQ>v2i::XML_CANDIDATE_LIMIT && last_vis>v2i::XML_CANDIDATE_LIMIT && ((first+1)/ratio)>v2i::XML_CANDIDATE_LIMIT;
    {
        int max_sh=(2*v2i::XML_MAX_KEYS+31)/32*4;
        max_sh=std::max(max_sh,v2i::XML_BUCKET_BINS*4); max_sh=(max_sh+15)&~15;
        int max_smem=max_sh+4096+v2i::XML_BUCKET_CAP*4+INDEX_TOPK*8+64;
        CK(cudaFuncSetAttribute(v2i::mxfp4_topk_rows,cudaFuncAttributeMaxDynamicSharedMemorySize,max_smem));
    }
    printf("breakdown chunk=%d layer=%d ratio=%d vis=%d cap=%d tiles=%d masked_later=%d mask_bytes=%d\n",
           chunk_start,layer,ratio,last_vis,cap,(n+cap-1)/cap,int(masked_later),mask_bytes);
    cudaEvent_t ev[20]; for(int i=0;i<20;i++) CK(cudaEventCreate(&ev[i]));
    double t_pack=0,t_score=0,t_cmask=0,t_topk=0;
    for (int rep=0; rep<3; ++rep) {
        CK(cudaEventRecord(ev[0]));
        v2i::mxfp4_pack_bf16_keys<<<(nkeys+7)/8,256,0,0>>>(d_k,last_vis,nkeys,sc.raw,sc.ks);
        sp64::index::tile_keys<<<nkeys/64,256,0,0>>>(reinterpret_cast<const unsigned*>(sc.raw),sc.pk);
        if (screen) v2i::mxfp4_build_envelopes<<<npages,128,0,0>>>(d_k,sc.env,last_vis);
        CK(cudaEventRecord(ev[1]));
        if (!masked_later) {
            if (source || !screen) {
                for(int r0=0;r0<n;r0+=cap){
                    int t=std::min(n-r0,cap);
                    const __nv_bfloat16* iq_tile=d_iq+(size_t)r0*INDEX_HEADS*INDEX_HEAD_DIM;
                    const float* iw_tile=d_iw+(size_t)r0*INDEX_HEADS;
                    v2i::mxfp4_tile_queries<<<(t*128+255)/256,256,0,0>>>(iq_tile,sc.pq,sc.sq,t);
                    dim3 grid((t+3)/4, getenv("W6_GY")?atoi(getenv("W6_GY")):4);
                    v2i::mxfp4_score_rows<0><<<grid,128,0,0>>>(sc.pq,sc.sq,iw_tile,sc.pk,sc.ks,nullptr,0,d_scores,r0,t,first,4,ratio,MAXSEQ,pitch);
                }
                CK(cudaEventRecord(ev[2]));
            } else {
                for(int r0=0;r0<n;r0+=cap){
                    int t=std::min(n-r0,cap);
                    const __nv_bfloat16* iq_tile=d_iq+(size_t)r0*INDEX_HEADS*INDEX_HEAD_DIM;
                    const float* iw_tile=d_iw+(size_t)r0*INDEX_HEADS;
                    v2i::mxfp4_tile_queries<<<(t*128+255)/256,256,0,0>>>(iq_tile,sc.pq,sc.sq,t);
                    dim3 grid((t+3)/4, getenv("W6_GY")?atoi(getenv("W6_GY")):4);
                    v2i::mxfp4_score_rows<1><<<grid,128,0,0>>>(sc.pq,sc.sq,iw_tile,sc.pk,sc.ks,nullptr,0,d_scores,r0,t,first,4,ratio,MAXSEQ,pitch);
                    CK(cudaEventRecord(ev[10]));
                    v2i::mxfp4_seed_threshold<<<t,128,0,0>>>(d_scores,pitch,d_cmask,mask_bytes,rank,sc.thr,r0,t,first,4,ratio,MAXSEQ,later,source);
                    CK(cudaEventRecord(ev[11]));
                    v2i::mxfp4_screen_rows<<<(t+3)/4,128,0,0>>>(iq_tile,iw_tile,sc.env,sc.thr,sc.reject,r0,t,first,4,ratio,MAXSEQ,npages);
                    CK(cudaEventRecord(ev[12]));
                    v2i::mxfp4_score_rows<2><<<grid,128,0,0>>>(sc.pq,sc.sq,iw_tile,sc.pk,sc.ks,sc.reject,npages,d_scores,r0,t,first,4,ratio,MAXSEQ,pitch);
                }
                CK(cudaEventRecord(ev[2]));
            }
            if (source) {
                const int nb_max=(last_vis+CANDIDATE_BLOCK_SIZE-1)/CANDIDATE_BLOCK_SIZE;
                const size_t cand_smem=(((size_t)nb_max*4+15)&~(size_t)15)+1024*4;
                static bool attr=false; if(!attr){ CK(cudaFuncSetAttribute(v2i::mxfp4_candidate_mask,cudaFuncAttributeMaxDynamicSharedMemorySize,(int)((((size_t)16896*4+15)&~(size_t)15)+1024*4))); attr=true; }
                for(int r0=0;r0<n;r0+=cap){
                    int t=std::min(n-r0,cap);
                    v2i::mxfp4_candidate_mask<<<t,256,cand_smem,0>>>(d_scores,pitch,d_clocal,mask_bytes,r0,t,first,4,ratio,MAXSEQ,nb_max);
                }
                CK(cudaEventRecord(ev[3]));
                v2i::mxfp4_scatter_cand<<<n,128,0,0>>>(d_clocal,d_cmask,n,mask_bytes,rank);
                CK(cudaEventRecord(ev[4]));
            } else { CK(cudaEventRecord(ev[3])); CK(cudaEventRecord(ev[4])); }
            for(int r0=0;r0<n;r0+=cap){
                int t=std::min(n-r0,cap);
                const int wmax=(2*last_vis+31)>>5;
                int sh_union=(int)std::max<size_t>(v2i::XML_BUCKET_BINS*sizeof(int),(size_t)v2i::XML_BUCKET_CAP*sizeof(uint32_t));
                sh_union=std::max(sh_union,wmax*(int)sizeof(uint32_t));
                sh_union=(sh_union+15)&~15;
                int topk_smem=sh_union+1024*(int)sizeof(int) +
                    (masked_later?v2i::XML_ACT_CAP*2:v2i::XML_BUCKET_CAP*4+INDEX_TOPK*8);
                v2i::mxfp4_topk_rows<<<t,256,topk_smem,0>>>(d_scores,pitch,d_cmask,mask_bytes,screen?sc.reject:nullptr,npages,
                    d_topk,r0,t,first,4,ratio,MAXSEQ,later,screen,rank,sh_union,
                    (masked_later?0:1));
                CK(cudaGetLastError());
            }
            CK(cudaEventRecord(ev[5]));
        } else {
            for(int r0=0;r0<n;r0+=cap){
                int t=std::min(n-r0,cap);
                const __nv_bfloat16* iq_tile=d_iq+(size_t)r0*INDEX_HEADS*INDEX_HEAD_DIM;
                const float* iw_tile=d_iw+(size_t)r0*INDEX_HEADS;
                v2i::mxfp4_tile_queries<<<(t*128+255)/256,256,0,0>>>(iq_tile,sc.pq,sc.sq,t);
                dim3 grid((t+3)/4, getenv("W6_GY")?atoi(getenv("W6_GY")):4);
                CK(cudaEventRecord(ev[10]));
                v2i::mxfp4_score_rows_masked<0><<<grid,128,0,0>>>(sc.pq,sc.sq,iw_tile,sc.pk,sc.ks,d_cmask,mask_bytes,nullptr,0,rank,d_scores,r0,t,first,4,ratio,MAXSEQ,pitch);
                CK(cudaEventRecord(ev[11]));
                v2i::mxfp4_seed_threshold<<<t,128,0,0>>>(d_scores,pitch,d_cmask,mask_bytes,rank,sc.thr,r0,t,first,4,ratio,MAXSEQ,later,source);
                CK(cudaEventRecord(ev[12]));
                v2i::mxfp4_screen_rows<<<(t+3)/4,128,0,0>>>(iq_tile,iw_tile,sc.env,sc.thr,sc.reject,r0,t,first,4,ratio,MAXSEQ,npages);
                CK(cudaEventRecord(ev[13]));
                v2i::mxfp4_score_rows_masked<1><<<grid,128,0,0>>>(sc.pq,sc.sq,iw_tile,sc.pk,sc.ks,d_cmask,mask_bytes,sc.reject,npages,rank,d_scores,r0,t,first,4,ratio,MAXSEQ,pitch);
                CK(cudaEventRecord(ev[14]));
            }
            CK(cudaEventRecord(ev[2]));
            CK(cudaEventRecord(ev[3])); CK(cudaEventRecord(ev[4]));
            for(int r0=0;r0<n;r0+=cap){
                int t=std::min(n-r0,cap);
                const int wmax=(2*last_vis+31)>>5;
                int sh_union=(int)std::max<size_t>(v2i::XML_BUCKET_BINS*sizeof(int),(size_t)v2i::XML_BUCKET_CAP*sizeof(uint32_t));
                sh_union=std::max(sh_union,wmax*(int)sizeof(uint32_t));
                sh_union=(sh_union+15)&~15;
                int topk_smem=sh_union+1024*(int)sizeof(int) +
                    (masked_later?v2i::XML_ACT_CAP*2:v2i::XML_BUCKET_CAP*4+INDEX_TOPK*8);
                v2i::mxfp4_topk_rows<<<t,256,topk_smem,0>>>(d_scores,pitch,d_cmask,mask_bytes,screen?sc.reject:nullptr,npages,
                    d_topk,r0,t,first,4,ratio,MAXSEQ,later,screen,rank,sh_union,
                    (masked_later?0:1));
                CK(cudaGetLastError());
            }
            CK(cudaEventRecord(ev[5]));
        }
        CK(cudaEventSynchronize(ev[5]));
        float ms=0;
        auto el=[&](int a,int b){ float x=0; CK(cudaEventElapsedTime(&x,ev[a],ev[b])); return x; };
        t_pack += el(0,1); t_score += el(1,2); t_cmask += el(2,3); t_topk += el(4,5);
        if (rep==2) {
            printf("  pack_keys=%.3f score=%.3f cand_mask=%.3f scatter=%.3f topk=%.3f total=%.3f\n",
                   t_pack/3,t_score/3,t_cmask/3,el(3,4),t_topk/3,(t_pack+t_score+t_cmask+t_topk)/3);
            if (!source && !masked_later) {
                // accumulate stage events over all tiles isn't additive in ev[10..12]; only last tile
            }
        }
    }
    return 0;
}
