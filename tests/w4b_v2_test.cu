// ALDRISE Wave-4 Agent B verification:
//  1. Fused mHC collapse+quantize is 0-ULP identical to separate quantize.
//  2. Exact-width compressor pack/unpack (2048/4096) vs legacy 5328 prefix.
//  3. NsaMhcState single-pass vs A/B slice attention (prep/state/index/apply/
//     comp) bit-exact for L0 (ratio0), L2 (ratio2 comp+index) and L20
//     (ratio1 comp+index+candidate-mask source), 4 simulated TP ranks.
//  4. MXFP4 indexer single-pass vs A/B slice top-k + candidate mask exactness.
#include "dsv41_aldrise.cuh"
#include "v2_mxfp4_index.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace aldrise_dsv41;
using BF = __nv_bfloat16;
using U8 = uint8_t;

#define CK(x) do { cudaError_t e_=(x); if(e_!=cudaSuccess){fprintf(stderr,"line %d %s: %s\n",__LINE__,#x,cudaGetErrorString(e_));exit(2);} } while(0)

namespace aldrise_dsv41 {
__global__ void k_v2_comp_pack4(const float*, const float*, uint8_t*, int, int, int, int);
__global__ void k_v2_comp_unpack4(const uint8_t*, float*, float*, int, int, int);
}

static uint32_t mix32(uint32_t x){ x^=x>>16; x*=0x7feb352du; x^=x>>15; x*=0x846ca68bu; return x^(x>>16); }
static BF rnd_bf(uint32_t h, float scale=0.05f) {
    int v = int(h & 0xffff) - 32768;
    return __float2bfloat16_rn(float(v) * (scale / 32768.f));
}
template<class T> T* dev_alloc(size_t n){ T* p=nullptr; CK(cudaMalloc(&p, n*sizeof(T))); return p; }
template<class T> void upload(T* d, const std::vector<T>& h){ if(!h.empty()) CK(cudaMemcpy(d,h.data(),h.size()*sizeof(T),cudaMemcpyHostToDevice)); }
template<class T> std::vector<T> download(const T* d, size_t n){ std::vector<T> h(n); if(n) CK(cudaMemcpy(h.data(),d,n*sizeof(T),cudaMemcpyDeviceToHost)); return h; }

// Reference aligned 32-block quantizer matching kernels_fp8_sm12x.cu.
__global__ void ref_quant_aligned(const BF* __restrict__ x, U8* __restrict__ xf, U8* __restrict__ xs,
                                  unsigned count) {
    const unsigned base = 4 * (blockIdx.x * blockDim.x + threadIdx.x);
    const unsigned active = __ballot_sync(0xffffffffu, base < count);
    if (base >= count) return;
    float val[4], mag = 0.f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) { val[j] = __bfloat162float(x[base + j]); mag = fmaxf(mag, fabsf(val[j])); }
    #pragma unroll
    for (int j = 4; j; j >>= 1) mag = fmaxf(mag, __shfl_xor_sync(active, mag, j, 8));
    uint8_t ue = float_to_ue8m0_ceil(fmaxf(mag, 1e-4f), 1.f / 448.f);
    float inv_s = 1.f / ue8m0_to_float(ue);
    #pragma unroll
    for (int j = 0; j < 4; j += 2) {
        float2 v = make_float2(fminf(fmaxf(val[j] * inv_s, -448.f), 448.f),
                               fminf(fmaxf(val[j+1] * inv_s, -448.f), 448.f));
        *reinterpret_cast<uint16_t*>(xf + base + j) = __nv_cvt_float2_to_fp8x2(v, __NV_SATFINITE, __NV_E4M3);
    }
    if ((base & 31) == 0) xs[base >> 5] = ue;
}

static int test_mhc_quant() {
    const int M = 128, D = 5120, S = M * 4 * D;
    std::vector<BF> h(S), br(M * D), wt(D);
    std::vector<float> pv(M * 4), cv(M * 16), np(M * 4), add(M * D);
    for (size_t i = 0; i < h.size(); ++i) h[i] = rnd_bf(mix32(i + 1), 0.4f);
    for (size_t i = 0; i < br.size(); ++i) br[i] = rnd_bf(mix32(i + 7), 0.4f);
    for (size_t i = 0; i < wt.size(); ++i) wt[i] = rnd_bf(mix32(i + 13), 0.8f);
    for (auto& v : pv) v = float(int(mix32(uint32_t(&v - pv.data()) + 3) & 0xffff) - 32768) / 32768.f;
    for (auto& v : cv) v = float(int(mix32(uint32_t(&v - cv.data()) + 5) & 0xffff) - 32768) / 32768.f;
    for (auto& v : np) v = float(int(mix32(uint32_t(&v - np.data()) + 9) & 0xffff) - 32768) / 32768.f;
    for (size_t i = 0; i < add.size(); ++i) add[i] = float(int(mix32(uint32_t(i) + 21) & 0xffff) - 32768) / 32768.f;
    BF *dh, *dbr, *dwt, *dh1, *dh2, *dx1, *dx2;
    float *dp, *dc, *dnp; BF *da;
    U8 *dfp8, *dsc, *rfp8, *rsc;
    dh = dev_alloc<BF>(S); dbr = dev_alloc<BF>(br.size()); dwt = dev_alloc<BF>(wt.size());
    dh1 = dev_alloc<BF>(S); dh2 = dev_alloc<BF>(S);
    dx1 = dev_alloc<BF>(M * D); dx2 = dev_alloc<BF>(M * D);
    dp = dev_alloc<float>(pv.size()); dc = dev_alloc<float>(cv.size());
    dnp = dev_alloc<float>(np.size());
    da = dev_alloc<BF>(add.size());
    dfp8 = dev_alloc<U8>(M * D); dsc = dev_alloc<U8>(M * (D / 32));
    rfp8 = dev_alloc<U8>(M * D); rsc = dev_alloc<U8>(M * (D / 32));
    upload(dh, h); upload(dbr, br); upload(dwt, wt); upload(dp, pv); upload(dc, cv); upload(dnp, np);
    std::vector<BF> hadd(add.size()); for (size_t i=0;i<add.size();++i) hadd[i]=__float2bfloat16_rn(add[i]);
    upload(da, hadd);
    NsaMhcState mst; CK(mst.init(0, 1024, 128, 4, true));
    CK(mst.mhc_post_and_next_collapse(dbr, dh, dp, dc, dh1, dnp, dwt, dx1, nullptr, -1, M, 0, da));
    CK(cudaGetLastError());
    CK(mst.mhc_post_and_next_collapse(dbr, dh, dp, dc, dh2, dnp, dwt, dx2, nullptr, -1, M, 0, da, dfp8, dsc));
    CK(cudaGetLastError());
    mst.shutdown();
    const unsigned count = unsigned(M * D);
    ref_quant_aligned<<<(count / 4 + 255) / 256, 256>>>(dx2, rfp8, rsc, count);
    CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
    auto a = download(dh1, S), b = download(dh2, S);
    auto xa = download(dx1, M * D), xb = download(dx2, M * D);
    auto qa = download(dfp8, M * D), qb = download(rfp8, M * D);
    auto sa = download(dsc, M * (D / 32)), sb = download(rsc, M * (D / 32));
    size_t dh2_ = 0, dx2_ = 0, dq = 0, ds = 0;
    for (size_t i = 0; i < S; ++i) dh2_ += memcmp(&a[i], &b[i], 2) != 0;
    for (size_t i = 0; i < xa.size(); ++i) dx2_ += memcmp(&xa[i], &xb[i], 2) != 0;
    for (size_t i = 0; i < qa.size(); ++i) dq += qa[i] != qb[i];
    for (size_t i = 0; i < sa.size(); ++i) ds += sa[i] != sb[i];
    printf("[w4b] fused mhc+quant exactness: h_diffs=%zu x_diffs=%zu fp8_diffs=%zu scale_diffs=%zu\n",
           dh2_, dx2_, dq, ds);
    int err = int(dh2_ + dx2_ + dq + ds);
    cudaFree(dh); cudaFree(dbr); cudaFree(dwt); cudaFree(dh1); cudaFree(dh2); cudaFree(dx1); cudaFree(dx2);
    cudaFree(dp); cudaFree(dc); cudaFree(dnp); cudaFree(da); cudaFree(dfp8); cudaFree(dsc);
    cudaFree(rfp8); cudaFree(rsc);
    return err;
}

static int test_comp_pack() {
    const int rows = 1536, n = 1024, dst_off = 256, src_off = 512;
    std::vector<float> cv((size_t)rows * 512), cg((size_t)rows * 512);
    for (size_t i = 0; i < cv.size(); ++i) {
        cv[i] = float(int(mix32(uint32_t(i) + 1) & 0xffff) - 32768) / 1024.f;
        cg[i] = float(int(mix32(uint32_t(i) + 3) & 0xffff) - 32768) / 1024.f;
    }
    float *dcv = dev_alloc<float>(cv.size()), *dcg = dev_alloc<float>(cg.size());
    float *ocv = dev_alloc<float>(cv.size()), *ocg = dev_alloc<float>(cg.size());
    upload(dcv, cv); upload(dcg, cg);
    CK(cudaMemset(ocv, 0, cv.size() * 4)); CK(cudaMemset(ocg, 0, cg.size() * 4));
    U8* packed = dev_alloc<U8>((size_t)n * 5328);
    int err = 0;
    for (int ratio : {1, 2}) {
        const int width = ratio == 2 ? 4096 : 2048;
        CK(cudaMemset(packed, 0xcc, (size_t)n * 5328));
        k_v2_comp_pack4<<<n, 256>>>(dcv, ratio == 2 ? dcg : nullptr, packed, n, n, ratio, src_off);
        CK(cudaGetLastError());
        auto ph = download(packed, (size_t)n * 5328);
        size_t diffs = 0;
        for (int r = 0; r < n; ++r) {
            const U8* row = &ph[(size_t)r * width];
            const float* a = &cv[(size_t)(src_off + r) * 512];
            const float* g = &cg[(size_t)(src_off + r) * 512];
            const U8* want_cv = reinterpret_cast<const U8*>(a);
            if (memcmp(row, want_cv, 2048) != 0) ++diffs;
            if (ratio == 2 && memcmp(row + 2048, reinterpret_cast<const U8*>(g), 2048) != 0) ++diffs;
            // Legacy 5328 row starts with exactly the same width bytes.
            std::vector<U8> old(width, 0);
            memcpy(old.data(), want_cv, 2048);
            if (ratio == 2) memcpy(old.data() + 2048, reinterpret_cast<const U8*>(g), 2048);
            if (memcmp(row, old.data(), width) != 0) ++diffs;
        }
        // Unpack into dst_off and compare the slice.
        CK(cudaMemset(ocv, 0, cv.size() * 4)); CK(cudaMemset(ocg, 0, cg.size() * 4));
        k_v2_comp_unpack4<<<n, 128>>>(packed, ocv, ratio == 2 ? ocg : nullptr, n, ratio, dst_off);
        CK(cudaGetLastError());
        auto uh_cv = download(ocv, cv.size());
        auto uh_cg = download(ocg, cg.size());
        for (int r = 0; r < n; ++r) {
            if (memcmp(&uh_cv[(size_t)(dst_off + r) * 512], &cv[(size_t)(src_off + r) * 512], 2048) != 0) ++diffs;
            if (ratio == 2 && memcmp(&uh_cg[(size_t)(dst_off + r) * 512], &cg[(size_t)(src_off + r) * 512], 2048) != 0) ++diffs;
        }
        printf("[w4b] comp pack/unpack ratio=%d width=%d diffs=%zu\n", ratio, width, diffs);
        err += int(diffs);
    }
    cudaFree(dcv); cudaFree(dcg); cudaFree(ocv); cudaFree(ocg); cudaFree(packed);
    return err;
}

struct SynthAttn {
    std::vector<BF> bf_storage;
    U8 *wqkv_w=nullptr, *wqkv_s=nullptr, *wqb_w=nullptr, *wqb_s=nullptr;
    U8 *woa_w=nullptr, *woa_s=nullptr, *wob_w=nullptr, *wob_s=nullptr;
    U8 *iqw_w=nullptr, *iqw_s=nullptr;
    BF *wqkv=nullptr, *qn=nullptr, *kn=nullptr, *cw=nullptr, *cg=nullptr, *cn=nullptr;
    BF *iwp=nullptr, *iwk=nullptr, *ikn=nullptr;
    float *sink=nullptr;
    LayerAttnWeights attn{};
};

static void fill_bf(BF* d, size_t n, uint32_t seed, float scale) {
    std::vector<BF> h(n);
    for (size_t i = 0; i < n; ++i) h[i] = rnd_bf(mix32(uint32_t(i) + seed), scale);
    upload(d, h);
}
static void fill_fp8(U8* w, size_t n, uint32_t seed) {
    std::vector<U8> h(n);
    for (size_t i = 0; i < n; ++i) {
        uint32_t x = mix32(uint32_t(i) + seed);
        h[i] = U8((x & 0x80) | 0x20 | (x & 0x1f)); // finite E4M3
    }
    upload(w, h);
}
static void fill_sc(U8* s, size_t n, uint32_t seed) {
    std::vector<U8> h(n);
    for (size_t i = 0; i < n; ++i) h[i] = U8(124 + (mix32(uint32_t(i) + seed) & 3));
    upload(s, h);
}
static Fp8Block32Mat fp8mat(U8* w, U8* s, int rows, int cols) {
    Fp8Block32Mat m; m.weight=w; m.scale=s; m.lt_scale=nullptr; m.rows=rows; m.cols=cols; return m;
}

static SynthAttn make_synth(int ratio, bool comp, bool indexer, bool owns_k, bool wgate) {
    SynthAttn s;
    const int QKV = Q_LORA_RANK + HEAD_DIM;
    s.wqkv_w = dev_alloc<U8>((size_t)QKV * HIDDEN_DIM); s.wqkv_s = dev_alloc<U8>((size_t)(QKV/32)*(HIDDEN_DIM/32));
    fill_fp8(s.wqkv_w, (size_t)QKV*HIDDEN_DIM, 11); fill_sc(s.wqkv_s, (size_t)(QKV/32)*(HIDDEN_DIM/32), 12);
    s.qn = dev_alloc<BF>(Q_LORA_RANK); s.kn = dev_alloc<BF>(HEAD_DIM);
    fill_bf(s.qn, Q_LORA_RANK, 13, 1.0f); fill_bf(s.kn, HEAD_DIM, 14, 1.0f);
    s.wqb_w = dev_alloc<U8>((size_t)NUM_HEADS*HEAD_DIM*Q_LORA_RANK);
    s.wqb_s = dev_alloc<U8>((size_t)(NUM_HEADS*HEAD_DIM/32)*(Q_LORA_RANK/32));
    fill_fp8(s.wqb_w, (size_t)NUM_HEADS*HEAD_DIM*Q_LORA_RANK, 21);
    fill_sc(s.wqb_s, (size_t)(NUM_HEADS*HEAD_DIM/32)*(Q_LORA_RANK/32), 22);
    const int woa_rows = O_GROUPS * O_LORA_RANK, woa_cols = (NUM_HEADS*HEAD_DIM)/O_GROUPS;
    s.woa_w = dev_alloc<U8>((size_t)woa_rows*woa_cols); s.woa_s = dev_alloc<U8>((size_t)(woa_rows/32)*(woa_cols/32));
    fill_fp8(s.woa_w, (size_t)woa_rows*woa_cols, 31); fill_sc(s.woa_s, (size_t)(woa_rows/32)*(woa_cols/32), 32);
    const int wob_cols = O_GROUPS * O_LORA_RANK;
    s.wob_w = dev_alloc<U8>((size_t)HIDDEN_DIM*wob_cols); s.wob_s = dev_alloc<U8>((size_t)(HIDDEN_DIM/32)*(wob_cols/32));
    fill_fp8(s.wob_w, (size_t)HIDDEN_DIM*wob_cols, 41); fill_sc(s.wob_s, (size_t)(HIDDEN_DIM/32)*(wob_cols/32), 42);
    s.sink = dev_alloc<float>(NUM_HEADS);
    std::vector<float> sh(NUM_HEADS); for (int i=0;i<NUM_HEADS;++i) sh[i] = float(int(mix32(i+77)&0xff)-128)/1024.f;
    upload(s.sink, sh);
    s.attn.wqkv_a = fp8mat(s.wqkv_w, s.wqkv_s, QKV, HIDDEN_DIM);
    s.attn.q_norm = s.qn; s.attn.kv_norm = s.kn;
    s.attn.wq_b_full = fp8mat(s.wqb_w, s.wqb_s, NUM_HEADS*HEAD_DIM, Q_LORA_RANK);
    s.attn.wo_a_full = fp8mat(s.woa_w, s.woa_s, woa_rows, woa_cols);
    s.attn.wo_b_full = fp8mat(s.wob_w, s.wob_s, HIDDEN_DIM, wob_cols);
    s.attn.attn_sink_full = s.sink; s.attn.attn_sink = s.sink;
    s.attn.compress_ratio = ratio; s.attn.has_compressor = comp;
    if (comp) {
        s.cn = dev_alloc<BF>(HEAD_DIM); fill_bf(s.cn, HEAD_DIM, 51, 1.0f); s.attn.comp_norm = s.cn;
        s.cw = dev_alloc<BF>((size_t)HEAD_DIM*HIDDEN_DIM); fill_bf(s.cw, (size_t)HEAD_DIM*HIDDEN_DIM, 52, 0.05f);
        s.attn.comp_wkv = s.cw;
        if (ratio == 2 && wgate) {
            s.cg = dev_alloc<BF>((size_t)HEAD_DIM*HIDDEN_DIM); fill_bf(s.cg, (size_t)HEAD_DIM*HIDDEN_DIM, 53, 0.05f);
            s.attn.comp_wgate = s.cg;
        } else s.attn.comp_wgate = nullptr;
    }
    s.attn.has_indexer = indexer; s.attn.owns_index_k = owns_k;
    if (indexer) {
        s.iqw_w = dev_alloc<U8>((size_t)INDEX_HEADS*INDEX_HEAD_DIM*Q_LORA_RANK);
        s.iqw_s = dev_alloc<U8>((size_t)(INDEX_HEADS*INDEX_HEAD_DIM/32)*(Q_LORA_RANK/32));
        fill_fp8(s.iqw_w, (size_t)INDEX_HEADS*INDEX_HEAD_DIM*Q_LORA_RANK, 61);
        fill_sc(s.iqw_s, (size_t)(INDEX_HEADS*INDEX_HEAD_DIM/32)*(Q_LORA_RANK/32), 62);
        s.attn.idx_wq_b = fp8mat(s.iqw_w, s.iqw_s, INDEX_HEADS*INDEX_HEAD_DIM, Q_LORA_RANK);
        s.iwp = dev_alloc<BF>((size_t)INDEX_HEADS*HIDDEN_DIM); fill_bf(s.iwp, (size_t)INDEX_HEADS*HIDDEN_DIM, 63, 0.02f);
        s.attn.idx_weights_proj = s.iwp;
        if (owns_k) {
            s.iwk = dev_alloc<BF>((size_t)INDEX_HEAD_DIM*HEAD_DIM); fill_bf(s.iwk, (size_t)INDEX_HEAD_DIM*HEAD_DIM, 64, 0.05f);
            s.ikn = dev_alloc<BF>(INDEX_HEAD_DIM); fill_bf(s.ikn, INDEX_HEAD_DIM, 65, 1.0f);
            s.attn.idx_wk = s.iwk; s.attn.idx_k_norm = s.ikn;
        }
    }
    return s;
}
static void free_synth(SynthAttn& s) {
    auto f = [](auto*& p){ if(p){cudaFree(p); p=nullptr;} };
    f(s.wqkv_w); f(s.wqkv_s); f(s.wqb_w); f(s.wqb_s); f(s.woa_w); f(s.woa_s); f(s.wob_w); f(s.wob_s);
    f(s.iqw_w); f(s.iqw_s); f(s.wqkv); f(s.qn); f(s.kn); f(s.cw); f(s.cg); f(s.cn);
    f(s.iwp); f(s.iwk); f(s.ikn); f(s.sink);
}

// Compare one layer config's single-pass vs A/B-slice attention using 4 rank states.
// Supports ragged local row ownership (rows not divisible by 4), matching the
// exact buffer/padding layout used by src/v2_prefill.inl.
static int test_attn_config(const char* label, int layer_id, int ratio, bool comp, bool indexer,
                            bool owns_k, bool wgate, int rows) {
    setenv("DSV41_INVARIANT_FP8", "1", 0);
    SynthAttn ws_att = make_synth(ratio, comp, indexer, owns_k, wgate);
    const int rows_pad = (rows + 3) & ~3;
    const int local_pad = rows_pad / 4;
    Fp8GemmWorkspace fp8; CK(fp8.init(local_pad, 32768, 32768));
    const int max_seq = rows;
    const int H = ((rows / 2) & ~1023);
    const int locA = H / 4, rowsB = rows - H;
    const int rowsB_pad = (rowsB + 3) & ~3;
    const int locBp = rowsB_pad / 4;
    int locv[4], locBv[4];
    for (int r = 0; r < 4; ++r) {
        locv[r] = (rows - r + 3) / 4;
        locBv[r] = locv[r] - locA;
    }
    std::vector<NsaMhcState*> st(4);
    for (int r = 0; r < 4; ++r) {
        st[r] = new NsaMhcState();
        CK(st[r]->init(r, max_seq, rows, 4, true));
    }
    // Input X global [rows, HIDDEN] -> cyclic local per rank.
    std::vector<BF> xg((size_t)rows * HIDDEN_DIM);
    for (size_t i = 0; i < xg.size(); ++i) xg[i] = rnd_bf(mix32(uint32_t(i) + 91 + layer_id), 0.3f);
    BF* xloc[4]; BF* kvA[4]; BF* kvB[4]; BF* out[4];
    for (int r = 0; r < 4; ++r) {
        xloc[r] = dev_alloc<BF>((size_t)locv[r] * HIDDEN_DIM);
        std::vector<BF> hx((size_t)locv[r] * HIDDEN_DIM);
        for (int j = 0; j < locv[r]; ++j)
            memcpy(&hx[(size_t)j * HIDDEN_DIM], &xg[(size_t)(4*j + r) * HIDDEN_DIM], HIDDEN_DIM * 2);
        upload(xloc[r], hx);
        kvA[r] = dev_alloc<BF>((size_t)local_pad * HEAD_DIM);
        kvB[r] = dev_alloc<BF>((size_t)locBp * HEAD_DIM);
        out[r] = dev_alloc<BF>((size_t)locv[r] * HIDDEN_DIM);
    }
    const int cw = ratio == 2 ? 4096 : 2048;
    U8* compA[4]; U8* compB[4];
    for (int r = 0; r < 4; ++r) {
        compA[r] = dev_alloc<U8>((size_t)local_pad * cw);
        compB[r] = dev_alloc<U8>((size_t)locBp * cw);
    }
    const int mask_bytes = ((max_seq + 127) / 128) * 16;
    auto capture = [&](bool split, std::vector<std::vector<BF>>& out_h,
                       std::vector<std::vector<int32_t>>& topk_h,
                       std::vector<std::vector<U8>>& cmask_h,
                       std::vector<std::vector<BF>>& ckv_h,
                       std::vector<std::vector<BF>>& ik_h) {
        for (int r = 0; r < 4; ++r) st[r]->reset(0);
        CK(cudaDeviceSynchronize());
        std::vector<BF> kvfull((size_t)rows_pad * HEAD_DIM, __float2bfloat16(0.f));
        std::vector<U8> cfull;
        if (comp) cfull.assign((size_t)rows_pad * cw, 0);
        if (!split) {
            for (int r = 0; r < 4; ++r) {
                CK(st[r]->v2_attn_prep(layer_id, ws_att.attn, fp8, 0, r, locv[r], local_pad,
                                       false, xloc[r], 0, kvA[r], 0));
                CK(cudaDeviceSynchronize());
                auto kvh = download(kvA[r], (size_t)local_pad * HEAD_DIM);
                for (int j = 0; j < local_pad; ++j)
                    memcpy(&kvfull[(size_t)(4*j + r) * HEAD_DIM], &kvh[(size_t)j * HEAD_DIM], HEAD_DIM * 2);
                if (comp) {
                    CK(st[r]->v2_comp_pack4(ratio, locv[r], local_pad, compA[r], 0, 0));
                    CK(cudaDeviceSynchronize());
                    auto ch = download(compA[r], (size_t)local_pad * cw);
                    for (int j = 0; j < local_pad; ++j)
                        memcpy(&cfull[(size_t)(4*j + r) * cw], &ch[(size_t)j * cw], cw);
                }
            }
            for (int r = 0; r < 4; ++r) {
                auto nv = st[r]->v2_buffers();
                CK(cudaMemcpy(nv.kv_full, kvfull.data(), kvfull.size() * 2, cudaMemcpyHostToDevice));
                if (comp) {
                    CK(cudaMemcpy(nv.ag_full, cfull.data(), cfull.size(), cudaMemcpyHostToDevice));
                    CK(st[r]->v2_comp_unpack4(ratio, rows, rows_pad, 0, 0));
                }
            }
            for (int r = 0; r < 4; ++r) {
                CK(st[r]->v2_attn_state(layer_id, ws_att.attn, fp8, 0, r, rows, rows_pad,
                                        locv[r], local_pad, false, true, 0, 0, 0));
                if (indexer)
                    CK(st[r]->v2_index_legacy(layer_id, ws_att.attn, 0, r, rows, locv[r], false,
                                              true, 0, 0, rows, 0));
                CK(st[r]->v2_attn_apply(layer_id, ws_att.attn, fp8, 0, r, locv[r], out[r], 0, 0));
            }
        } else {
            std::vector<U8> cfullA, cfullB;
            if (comp) {
                cfullA.assign((size_t)H * cw, 0);
                cfullB.assign((size_t)rowsB_pad * cw, 0);
            }
            for (int r = 0; r < 4; ++r) {
                CK(st[r]->v2_attn_prep(layer_id, ws_att.attn, fp8, 0, r, locA, locA,
                                       false, xloc[r], 0, kvA[r], 0));
                CK(st[r]->v2_attn_prep(layer_id, ws_att.attn, fp8, H, r, locBv[r], locBp,
                                       false, xloc[r] + (size_t)locA * HIDDEN_DIM, 0, kvB[r], locA));
                CK(cudaDeviceSynchronize());
                auto kva = download(kvA[r], (size_t)locA * HEAD_DIM);
                auto kvb = download(kvB[r], (size_t)locBp * HEAD_DIM);
                for (int j = 0; j < locA; ++j)
                    memcpy(&kvfull[(size_t)(4*j + r) * HEAD_DIM], &kva[(size_t)j * HEAD_DIM], HEAD_DIM * 2);
                for (int j = 0; j < locBp; ++j)
                    memcpy(&kvfull[(size_t)(H + 4*j + r) * HEAD_DIM], &kvb[(size_t)j * HEAD_DIM], HEAD_DIM * 2);
                if (comp) {
                    CK(st[r]->v2_comp_pack4(ratio, locA, locA, compA[r], 0, 0));
                    CK(st[r]->v2_comp_pack4(ratio, locBv[r], locBp, compB[r], 0, locA));
                    CK(cudaDeviceSynchronize());
                    auto ca = download(compA[r], (size_t)locA * cw);
                    auto cb = download(compB[r], (size_t)locBp * cw);
                    for (int j = 0; j < locA; ++j)
                        memcpy(&cfullA[(size_t)(4*j + r) * cw], &ca[(size_t)j * cw], cw);
                    for (int j = 0; j < locBp; ++j)
                        memcpy(&cfullB[(size_t)(4*j + r) * cw], &cb[(size_t)j * cw], cw);
                }
            }
            for (int r = 0; r < 4; ++r) {
                auto nv = st[r]->v2_buffers();
                CK(cudaMemcpy(nv.kv_full, kvfull.data(), kvfull.size() * 2, cudaMemcpyHostToDevice));
                if (comp) {
                    CK(cudaMemcpy(nv.ag_full, cfullA.data(), cfullA.size(), cudaMemcpyHostToDevice));
                    CK(st[r]->v2_comp_unpack4(ratio, H, H, 0, 0));
                    CK(cudaMemcpy(nv.ag_full, cfullB.data(), cfullB.size(), cudaMemcpyHostToDevice));
                    CK(st[r]->v2_comp_unpack4(ratio, rowsB, rowsB_pad, 0, H));
                }
            }
            for (int r = 0; r < 4; ++r) {
                CK(st[r]->v2_attn_state(layer_id, ws_att.attn, fp8, 0, r, H, H, locA, locA,
                                        false, true, 0, 0, 0));
                if (indexer)
                    CK(st[r]->v2_index_legacy(layer_id, ws_att.attn, 0, r, rows, locA, false, true,
                                              0, 0, rows, 0));
                CK(st[r]->v2_attn_apply(layer_id, ws_att.attn, fp8, 0, r, locA, out[r], 0, 0));
                CK(st[r]->v2_attn_state(layer_id, ws_att.attn, fp8, H, r, rowsB, rowsB_pad,
                                        locBv[r], locBp, false, true, 0, H, H));
                if (indexer)
                    CK(st[r]->v2_index_legacy(layer_id, ws_att.attn, H, r, rowsB, locBv[r], false,
                                              true, 0, locA, rows, locA));
                CK(st[r]->v2_attn_apply(layer_id, ws_att.attn, fp8, H, r, locBv[r],
                                        out[r] + (size_t)locA * HIDDEN_DIM, 0, locA));
            }
        }
        CK(cudaDeviceSynchronize());
        out_h.resize(4); topk_h.resize(4); cmask_h.resize(4); ckv_h.resize(4); ik_h.resize(4);
        const int bank = layer_kv_bank(layer_id);
        for (int r = 0; r < 4; ++r) {
            out_h[r] = download(out[r], (size_t)locv[r] * HIDDEN_DIM);
            if (indexer) {
                auto view = st[r]->v2_index_view(layer_id);
                topk_h[r] = download(view.topk, (size_t)locv[r] * INDEX_TOPK);
                if (layer_id == CANDIDATE_SOURCE_L)
                    cmask_h[r] = download(view.cand_mask, (size_t)locv[r] * mask_bytes);
            }
            auto sbuf = st[r]->v2_state_buffers();
            if (comp && bank >= 0)
                ckv_h[r] = download(sbuf.comp_kv[bank], (size_t)max_seq * HEAD_DIM);
            if (indexer && bank >= 0)
                ik_h[r] = download(sbuf.index_k[bank], (size_t)max_seq * INDEX_HEAD_DIM);
        }
    };
    std::vector<std::vector<BF>> o1, o2, c1, c2, i1, i2;
    std::vector<std::vector<int32_t>> t1, t2;
    std::vector<std::vector<U8>> m1, m2;
    capture(false, o1, t1, m1, c1, i1);
    capture(true, o2, t2, m2, c2, i2);
    size_t dout = 0, dtopk = 0, dmask = 0, dckv = 0, dik = 0;
    int shown_c = 0, shown_i = 0, shown_t = 0;
    for (int r = 0; r < 4; ++r) {
        for (size_t i = 0; i < o1[r].size(); ++i) dout += memcmp(&o1[r][i], &o2[r][i], 2) != 0;
        if (indexer) {
            for (size_t i = 0; i < t1[r].size(); ++i) {
                if (t1[r][i] != t2[r][i]) {
                    dtopk++;
                    if (r == 0 && shown_t < 8) { printf("  topk diff row=%zu col=%zu a=%d b=%d\n", i / INDEX_TOPK, i % INDEX_TOPK, t1[r][i], t2[r][i]); shown_t++; }
                }
            }
            for (size_t i = 0; i < m1[r].size(); ++i) dmask += m1[r][i] != m2[r][i];
        }
        for (size_t i = 0; i < c1[r].size(); ++i) {
            if (memcmp(&c1[r][i], &c2[r][i], 2) != 0) {
                dckv++;
                if (r == 0 && shown_c < 8) { printf("  comp_kv diff row=%zu col=%zu a=%f b=%f\n", i / HEAD_DIM, i % HEAD_DIM, __bfloat162float(c1[r][i]), __bfloat162float(c2[r][i])); shown_c++; }
            }
        }
        for (size_t i = 0; i < i1[r].size(); ++i) {
            if (memcmp(&i1[r][i], &i2[r][i], 2) != 0) {
                dik++;
                if (r == 0 && shown_i < 8) { printf("  index_k diff row=%zu col=%zu a=%f b=%f\n", i / INDEX_HEAD_DIM, i % INDEX_HEAD_DIM, __bfloat162float(i1[r][i]), __bfloat162float(i2[r][i])); shown_i++; }
            }
        }
    }
    printf("[w4b] attn %s rows=%d single-vs-AB exact: out_bf16=%zu topk=%zu candmask=%zu comp_kv=%zu index_k=%zu\n",
           label, rows, dout, dtopk, dmask, dckv, dik);
    int err = int(dout + dtopk + dmask + dckv + dik);
    for (int r = 0; r < 4; ++r) {
        cudaFree(xloc[r]); cudaFree(kvA[r]); cudaFree(kvB[r]); cudaFree(out[r]);
        cudaFree(compA[r]); cudaFree(compB[r]);
        st[r]->shutdown(); delete st[r];
    }
    free_synth(ws_att);
    fp8.shutdown();
    return err;
}

static int test_mxfp4_slices(const char* label, int layer_id, int ratio, int rows) {
    setenv("DSV41_INVARIANT_FP8", "1", 0);
    const int rows_pad = (rows + 3) & ~3;
    const int local_pad = rows_pad / 4;
    const int H = ((rows / 2) & ~1023);
    const int locA = H / 4, rowsB = rows - H;
    const int rowsB_pad = (rowsB + 3) & ~3;
    const int locBp = rowsB_pad / 4;
    const int max_seq = rows;
    const bool source = (layer_id == CANDIDATE_SOURCE_L);
    const int mask_bytes = ((max_seq + 127) / 128) * 16;
    (void)locBp;
    // Match the v2_index_mxfp4 wrapper: a slice with last_vis <= INDEX_TOPK
    // falls back to the legacy selector instead of running MXFP4.
    if (((locA - 1) * 4 + 1) / ratio <= INDEX_TOPK) {
        printf("[w4b] mxfp4 %s rows=%d skipped (A-slice last_vis<=%d -> legacy fallback)\n",
               label, rows, INDEX_TOPK);
        return 0;
    }
    // Synthetic iq/iw/index_k sized for the largest rank local row count.
    BF *iq = dev_alloc<BF>((size_t)local_pad * INDEX_HEADS * INDEX_HEAD_DIM);
    float *iw = dev_alloc<float>((size_t)local_pad * INDEX_HEADS);
    BF *ik = dev_alloc<BF>((size_t)max_seq * INDEX_HEAD_DIM);
    fill_bf(iq, (size_t)local_pad * INDEX_HEADS * INDEX_HEAD_DIM, 101, 0.1f);
    fill_bf(ik, (size_t)max_seq * INDEX_HEAD_DIM, 102, 0.1f);
    { std::vector<float> h((size_t)local_pad * INDEX_HEADS);
      for (size_t i = 0; i < h.size(); ++i) h[i] = float(int(mix32(uint32_t(i)+103)&0xff)-128)/256.f;
      upload(iw, h); }
    // Scores and scratch sized for up to local_pad queries and rows keys.
    const size_t score_words = (size_t)1024 * max_seq;
    float *scores = dev_alloc<float>(score_words);
    const size_t tile_cap = (size_t)local_pad;
    U8 *raw = dev_alloc<U8>((size_t)v2_idx::XML_MAX_KEYS * 64);
    uint4 *pk = dev_alloc<uint4>((size_t)v2_idx::XML_MAX_KEYS * 4);
    uint32_t *ks = dev_alloc<uint32_t>(v2_idx::XML_MAX_KEYS);
    uint32_t *sq = dev_alloc<uint32_t>(tile_cap * 32);
    uint32_t *thr = dev_alloc<uint32_t>(tile_cap);
    tp4fast::PageEnvelope *env = dev_alloc<tp4fast::PageEnvelope>(v2_idx::XML_MAX_PAGES);
    uint4 *pq = dev_alloc<uint4>(tile_cap * 128);
    U8 *reject = dev_alloc<U8>(tile_cap * v2_idx::XML_MAX_PAGES);
    int32_t *topk1 = dev_alloc<int32_t>((size_t)local_pad * INDEX_TOPK);
    int32_t *topk2 = dev_alloc<int32_t>((size_t)local_pad * INDEX_TOPK);
    U8 *cm1 = dev_alloc<U8>((size_t)rows * mask_bytes);
    U8 *cm2 = dev_alloc<U8>((size_t)rows * mask_bytes);
    U8 *cl = dev_alloc<U8>((size_t)local_pad * mask_bytes);
    v2_idx::Mxfp4Scratch sc;
    sc.raw=raw; sc.pk=pk; sc.ks=ks; sc.sq=sq; sc.thr=thr; sc.env=env; sc.pq=pq;
    sc.reject=reject; sc.tile_cap=(int)tile_cap;
    int err = 0;
    for (int rank = 0; rank < 4; ++rank) {
        const int locv = (rows - rank + 3) / 4;
        const int locBv = locv - locA;
        CK(cudaMemset(topk1, 0xff, (size_t)local_pad * INDEX_TOPK * 4));
        CK(cudaMemset(topk2, 0xff, (size_t)local_pad * INDEX_TOPK * 4));
        CK(cudaMemset(cm1, 0, (size_t)rows * mask_bytes));
        CK(cudaMemset(cm2, 0, (size_t)rows * mask_bytes));
        // Single pass (rank-specific local rows).
        cudaError_t e = v2_idx::run_mxfp4_index(iq, iw, ik, scores, score_words, cm1, cl, topk1,
                                                max_seq, rank, 4, layer_id, ratio, 0, rows,
                                                locv, true, sc, 0);
        if (e != cudaSuccess) { fprintf(stderr, "mxfp4 single fail %s\n", cudaGetErrorString(e)); return 100; }
        CK(cudaDeviceSynchronize());
        // Split A/B exactly as the v2_prefill wrapper does.
        e = v2_idx::run_mxfp4_index(iq, iw, ik, scores, score_words, cm2, cl, topk2,
                                    max_seq, rank, 4, layer_id, ratio, 0, rows, locA, true, sc, 0);
        if (e != cudaSuccess) { fprintf(stderr, "mxfp4 A fail %s\n", cudaGetErrorString(e)); return 101; }
        e = v2_idx::run_mxfp4_index(iq + (size_t)locA * INDEX_HEADS * INDEX_HEAD_DIM,
                                    iw + (size_t)locA * INDEX_HEADS, ik, scores, score_words,
                                    cm2 + (size_t)locA * mask_bytes, cl,
                                    topk2 + (size_t)locA * INDEX_TOPK, max_seq,
                                    rank, 4, layer_id, ratio, H, rowsB, locBv, true, sc, 0);
        if (e != cudaSuccess) { fprintf(stderr, "mxfp4 B fail %s\n", cudaGetErrorString(e)); return 102; }
        CK(cudaDeviceSynchronize());
        auto t1 = download(topk1, (size_t)locv * INDEX_TOPK);
        auto t2 = download(topk2, (size_t)locv * INDEX_TOPK);
        auto c1 = download(cm1, (size_t)rows * mask_bytes);
        auto c2 = download(cm2, (size_t)rows * mask_bytes);
        size_t dt = 0, dc = 0;
        for (size_t i = 0; i < t1.size(); ++i) dt += t1[i] != t2[i];
        if (source)
            for (size_t i = 0; i < c1.size(); ++i) dc += c1[i] != c2[i];
        printf("[w4b] mxfp4 %s rows=%d rank=%d single-vs-AB: topk_diffs=%zu candmask_diffs=%zu\n",
               label, rows, rank, dt, dc);
        err += int(dt + dc);
    }
    cudaFree(iq); cudaFree(iw); cudaFree(ik); cudaFree(scores); cudaFree(raw); cudaFree(pk);
    cudaFree(ks); cudaFree(sq); cudaFree(thr); cudaFree(env); cudaFree(pq); cudaFree(reject);
    cudaFree(topk1); cudaFree(topk2); cudaFree(cm1); cudaFree(cm2); cudaFree(cl);
    return err;
}

static int test_route_blocks() {
    const int M = 1024, E = 384, K = 6;
    BF* x = dev_alloc<BF>((size_t)M * HIDDEN_DIM);
    BF* g = dev_alloc<BF>((size_t)E * HIDDEN_DIM);
    float* b = dev_alloc<float>(E);
    fill_bf(x, (size_t)M * HIDDEN_DIM, 201, 0.3f);
    fill_bf(g, (size_t)E * HIDDEN_DIM, 202, 0.05f);
    { std::vector<float> h(E); for (int i=0;i<E;++i) h[i]=float(int(mix32(i+203)&0xff)-128)/256.f; upload(b,h); }
    LayerMoeWeights moe{};
    moe.num_experts = E; moe.topk = K; moe.gate_weight = g; moe.gate_bias = b;
    Mxfp4MoeWorkspace ws; CK(ws.init(8192, 4, true));
    U8* r1 = dev_alloc<U8>((size_t)M * 48);
    U8* r2 = dev_alloc<U8>((size_t)M * 48);
    CK(cudaMemset(r1, 0, (size_t)M * 48)); CK(cudaMemset(r2, 0, (size_t)M * 48));
    CK(ws.route_sp(x, moe, r1, M, 0, 256));
    CK(ws.route_sp(x, moe, r2, M / 2, 0, 256));
    CK(ws.route_sp(x + (size_t)(M / 2) * HIDDEN_DIM, moe, r2 + (size_t)(M / 2) * 48, M / 2, 0, 256));
    CK(cudaDeviceSynchronize());
    auto a = download(r1, (size_t)M * 48), c = download(r2, (size_t)M * 48);
    size_t diffs = 0;
    for (size_t i = 0; i < a.size(); ++i) diffs += a[i] != c[i];
    printf("[w4b] route_sp blocked single-vs-AB: byte_diffs=%zu\n", diffs);
    cudaFree(x); cudaFree(g); cudaFree(b); cudaFree(r1); cudaFree(r2); ws.shutdown();
    return int(diffs);
}

int main() {
    int err = 0;
    const char* only = getenv("W4B_ONLY");
    int ol = only ? atoi(only) : -2;
    if (ol == -2 || ol == 0) { err += test_mhc_quant(); err += test_comp_pack(); }
    const char* re = getenv("W4B_ROWS");
    const int rows_base = re ? atoi(re) : 4096;
    if (ol == -2 || ol == 1) err += test_attn_config("L0 ratio0", 0, 0, false, false, false, false, rows_base);
    if (ol == -2 || ol == 2) err += test_attn_config("L2 ratio2 comp+idx", 2, 2, true, true, true, true, rows_base);
    if (ol == -2 || ol == 3) err += test_attn_config("L20 ratio1 comp+idx+mask", CANDIDATE_SOURCE_L, 1, true, true, true, false, rows_base);
    if (ol == -2 || ol == 4) {
        err += test_mxfp4_slices("L20 source ratio1", CANDIDATE_SOURCE_L, 1, rows_base);
        err += test_mxfp4_slices("L2 ratio2", 2, 2, rows_base);
    }
    if (ol == -2 || ol == 5) err += test_route_blocks();
    printf("W4B V2 TEST %s errors=%d\n", err ? "FAIL" : "PASS", err);
    return err ? 1 : 0;
}
