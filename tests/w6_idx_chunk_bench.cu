// W6-A indexer chunk-position cliff benchmark (Spark 2, GB10 sm_121a).
// Fixed max_seq=135168 and M=16384, local_valid=4096 (TP4 rank 0).
// Sweeps chunk_start across the 128K prefill chunks and times:
//   L2  ratio=2 screened indexer layer
//   L20 ratio=1 candidate-source layer
//   L24 ratio=1 masked-later layer (after L20 candidate mask at same chunk)
#include "dsv41_aldrise.cuh"
#include "v2_mxfp4_index.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

using namespace aldrise_dsv41;
namespace v2i = aldrise_dsv41::v2_idx;
#define CK(x) do { cudaError_t e_=(x); if(e_!=cudaSuccess){ fprintf(stderr,"CUDA %s:%d %s: %s\n",__FILE__,__LINE__,#x,cudaGetErrorString(e_)); exit(1);} } while(0)

static uint32_t xs(uint32_t& s){ s^=s<<13; s^=s>>17; s^=s<<5; return s; }
static float uf(uint32_t& s){ return (int(xs(s)>>8)/16777216.0f)*2.f-1.f; }

static size_t index_score_words(int tp, int rows, int seq) {
    (void)tp;
    size_t base = size_t(256) * seq;
    return std::max(base, size_t(std::min(1024,(rows+3)/4))*std::min(seq,65536));
}

static float bench_ms(std::function<void()> fn, int warm=1, int reps=3) {
    for (int i=0;i<warm;i++) fn();
    CK(cudaDeviceSynchronize());
    cudaEvent_t a,b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    std::vector<float> t;
    for (int i=0;i<reps;i++) {
        CK(cudaEventRecord(a)); fn(); CK(cudaEventRecord(b));
        CK(cudaEventSynchronize(b));
        float ms; CK(cudaEventElapsedTime(&ms,a,b)); t.push_back(ms);
    }
    CK(cudaEventDestroy(a)); CK(cudaEventDestroy(b));
    std::sort(t.begin(), t.end());
    return t[t.size()/2];
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    const int M = 16384, LV = 4096, MAXSEQ = 135168;
    const int rank = 0;
    const int max_mask_bytes = ((MAXSEQ + 127) / 128) * 16; // conservative
    const int MAXKEYS = v2i::XML_MAX_KEYS;

    std::vector<float> center(8 * 128), camp(8);
    uint32_t rng = 0x1234567u;
    for (int c=0;c<8;c++) {
        for (int d=0;d<128;d++) center[c*128+d]=0.f;
        camp[c] = 0.8f + 0.2f*std::fabs(uf(rng));
        for (int bi=0;bi<2;bi++) {
            int blk = bi==0 ? (c&1) : (2+((c>>1)&1));
            int st = (c*7 + blk*13) & 31;
            float vals[4], nrm=0;
            for (int j=0;j<4;j++){ vals[j]=uf(rng); nrm+=vals[j]*vals[j]; }
            nrm = std::sqrt(nrm)+1e-6f;
            float target = bi==0 ? 2.0f : 0.7f;
            for (int j=0;j<4;j++){ int id=(st+j*7)&31; center[c*128+blk*32+id]=vals[j]*(target/nrm); }
        }
    }
    std::vector<__nv_bfloat16> hk((size_t)MAXKEYS*128);
    for (int i=0;i<MAXKEYS;i++) {
        int topic = (i/1024)%8;
        for (int d=0;d<128;d++) {
            float v = center[topic*128+d]*camp[topic] + 0.02f*uf(rng);
            hk[(size_t)i*128+d] = __float2bfloat16_rn(v);
        }
    }
    std::vector<__nv_bfloat16> hq((size_t)LV*INDEX_HEADS*INDEX_HEAD_DIM);
    std::vector<float> hw((size_t)LV*INDEX_HEADS);
    for (int r=0;r<LV;r++) {
        int topic = (r/256)%8;
        int t2 = (topic+1)%8;
        for (int h=0;h<INDEX_HEADS;h++) {
            float ah = 0.85f + 0.3f*std::fabs(uf(rng));
            float bh = 0.03f;
            hw[(size_t)r*INDEX_HEADS+h] = 0.03f + 0.02f*uf(rng);
            for (int d=0;d<INDEX_HEAD_DIM;d++) {
                float v = ah*(0.7f*center[topic*128+d]*camp[topic] + 0.15f*center[t2*128+d]*camp[t2])
                          + bh*uf(rng);
                hq[((size_t)r*INDEX_HEADS+h)*INDEX_HEAD_DIM+d] = __float2bfloat16_rn(v);
            }
        }
    }

    __nv_bfloat16 *d_iq=0, *d_k=0; float* d_iw=0;
    CK(cudaMalloc(&d_iq, hq.size()*2)); CK(cudaMalloc(&d_iw, hw.size()*4));
    CK(cudaMalloc(&d_k, hk.size()*2));
    CK(cudaMemcpy(d_iq, hq.data(), hq.size()*2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_iw, hw.data(), hw.size()*4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_k, hk.data(), hk.size()*2, cudaMemcpyHostToDevice));

    const size_t score_words = index_score_words(4, M, MAXSEQ);
    float* d_scores=0;
    CK(cudaMalloc(&d_scores, score_words*4));
    uint8_t *d_cmask=0, *d_clocal=0;
    CK(cudaMalloc(&d_cmask, (size_t)M*max_mask_bytes));
    CK(cudaMalloc(&d_clocal, (size_t)LV*max_mask_bytes));
    int32_t* d_topk=0;
    CK(cudaMalloc(&d_topk, (size_t)LV*INDEX_TOPK*4));
    v2i::Mxfp4Scratch sc;
    sc.tile_cap = LV;
    CK(cudaMalloc(&sc.raw, (size_t)v2i::XML_MAX_KEYS*64));
    CK(cudaMalloc(&sc.pk, (size_t)v2i::XML_MAX_KEYS*4*16));
    CK(cudaMalloc(&sc.ks, (size_t)v2i::XML_MAX_KEYS*4));
    CK(cudaMalloc(&sc.env, (size_t)v2i::XML_MAX_PAGES*sizeof(tp4fast::PageEnvelope)));
    CK(cudaMalloc(&sc.pq, (size_t)sc.tile_cap*128*16));
    CK(cudaMalloc(&sc.sq, (size_t)sc.tile_cap*32*4));
    CK(cudaMalloc(&sc.thr, (size_t)sc.tile_cap*4));
    CK(cudaMalloc(&sc.reject, (size_t)sc.tile_cap*v2i::XML_MAX_PAGES));

    printf("=== W6-A indexer chunk sweep: M=%d local_valid=%d max_seq=%d score_words=%zu ===\n",
           M, LV, MAXSEQ, score_words);
    printf("%-8s %6s %10s %10s %10s | %8s %8s %8s\n", "chunk", "visL20", "L2_r2_ms", "L20_src_ms", "L24_lat_ms",
           "tot21L_ms", "cap", "tiles");
    double sum1=0, sum2=0;
    for (int chunk_start = 0; chunk_start < 128*1024; chunk_start += 16384) {
        const int first = chunk_start + rank;
        const int mask_bytes = ((chunk_start + M + 127) / 128) * 16;
        auto run = [&](int layer, int ratio, int32_t* tk, uint8_t* cm, uint8_t* cl, float* sdst, int cs) {
            return v2i::run_mxfp4_index(d_iq, d_iw, d_k, sdst, score_words, cm, cl, tk,
                                        MAXSEQ, rank, 4, layer, ratio, cs, M, LV, true, sc, (cudaStream_t)0);
        };
        // L2 ratio2 (screen=true, source=false, later=false)
        float t_l2 = bench_ms([&] {
            CK(run(2, 2, d_topk, d_cmask, d_clocal, d_scores, chunk_start));
        }, 1, 3);
        // L20 source ratio1 (writes cand_mask and cand_local; keep cand mask for L24)
        CK(cudaMemset(d_cmask, 0, (size_t)M*mask_bytes));
        float t_l20 = bench_ms([&] {
            CK(run(20, 1, d_topk, d_cmask, d_clocal, d_scores, chunk_start));
        }, 1, 3);
        // L24 later masked ratio1 reusing L20's candidate mask.
        float t_l24 = -1.f;
        if (chunk_start > 0) {
            t_l24 = bench_ms([&] {
                CK(run(24, 1, d_topk, d_cmask, d_clocal, d_scores, chunk_start));
            }, 1, 3);
        }
        const int last_vis = std::min(MAXSEQ, (first + (LV - 1) * 4 + 1) / 1);
        const int cap_raw = int((score_words / (size_t)last_vis) & ~size_t(3));
        const int cap = std::min(LV, cap_raw);
        const int tiles = (LV + cap - 1) / cap;
        // 21-layer chunk has 3 ratio-2 screened layers (L2,8,14) + L20 source.
        double tot21 = 3.0 * t_l2 + t_l20;
        printf("%-8d %6d %10.3f %10.3f %10.3f | %8.3f %8d %8d\n",
               chunk_start, last_vis, t_l2, t_l20, t_l24, tot21, cap, tiles);
        if (chunk_start == 0) sum1 = sum2 = 0;
        sum1 += tot21;
    }
    printf("Total 21L chunk sweep sum = %.3f ms (avg %.3f ms/chunk) sum1=%.1f\n", sum1, sum1 / 8.0, sum2);
    return 0;
}
