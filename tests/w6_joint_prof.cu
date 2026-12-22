// W6-A real-weight multi-layer joint prefill profiler (Spark 2, GB10 sm_121a).
// Loads real 1214 layers 0..nl-1 (default nl=6 -> profiles L2..L5), M=16384,
// local rows=4096 (TP4 rank 0) and times every sub-kernel in the true
// end-to-end loop (RDMA collectives replaced by deterministic local gathers).
#include "dsv41_aldrise.cuh"
#include "v2_tma_moe.cuh"
#include "v2_prefill_kernels.cuh"
#include "v2_mxfp4_index.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace aldrise_dsv41;
using v2_moe::launch_v2_tma_w13_dev;
using v2_moe::launch_v2_directmr_w2_dev;
namespace v2i = aldrise_dsv41::v2_idx;
using BF = __nv_bfloat16;
using U8 = uint8_t;

#define CK(a) do { cudaError_t e_ = (a); if (e_ != cudaSuccess) { \
    fprintf(stderr, "ERR %s:%d %s: %s\n", __FILE__, __LINE__, #a, cudaGetErrorString(e_)); exit(2); } } while (0)

// Fake deterministic cyclic gathers (rank 0 local data replicated across the
// 4 owner slots) replace the ring collectives for single-GPU profiling.
__global__ void w6_fake_kv_gather(const BF* local, BF* full, int loc_rows, int dim) {
    int r = blockIdx.x;
    if (r >= loc_rows) return;
    const BF* src = local + (size_t)r * dim;
    for (int c = threadIdx.x; c < dim; c += blockDim.x)
        for (int q = 0; q < 4; ++q) full[(size_t)(4 * r + q) * dim + c] = src[c];
}
__global__ void w6_fake_comp_gather(const U8* local, U8* full, int loc_rows, int width) {
    int r = blockIdx.x;
    if (r >= loc_rows) return;
    const uint4* src = reinterpret_cast<const uint4*>(local + (size_t)r * width);
    for (int c = threadIdx.x; c < width / 16; c += blockDim.x) {
        uint4 v = src[c];
        for (int q = 0; q < 4; ++q)
            reinterpret_cast<uint4*>(full + (size_t)(4 * r + q) * width)[c] = v;
    }
}
__global__ void w6_fake_fp8_gather(const U8* local, U8* full, int loc_rows, int width) {
    int r = blockIdx.x;
    if (r >= loc_rows) return;
    const uint4* src = reinterpret_cast<const uint4*>(local + (size_t)r * width);
    for (int c = threadIdx.x; c < width / 16; c += blockDim.x) {
        uint4 v = __ldcv(src + c);
        for (int q = 0; q < 4; ++q)
            reinterpret_cast<uint4*>(full + (size_t)(4 * r + q) * width)[c] = v;
    }
}
__global__ void w6_patch_routes(U8* full, const U8* routes_full, int rows) {
    int r = blockIdx.x;
    if (r >= rows) return;
    const uint4* src = reinterpret_cast<const uint4*>(routes_full + (size_t)r * 48);
    uint4* dst = reinterpret_cast<uint4*>(full + (size_t)r * 5328 + 5280);
    for (int i = threadIdx.x; i < 3; i += blockDim.x) dst[i] = src[i];
}

enum Stage {
    S_COLLAPSE = 0, S_MHC_ATTN, S_PREP, S_FAKEKV, S_COMPPACK, S_FAKECOMP, S_COMPUNPACK,
    S_STATE, S_IDX, S_APPLY, S_MHC_POST_ATTN, S_ROUTE, S_PACK, S_FAKEFP8,
    S_COUNT, S_PREFIX, S_SCATTER, S_W13, S_W2, S_MHC_FFN_COEF, S_MHC_POST_FFN,
    S_LAYER_TOTAL, S_COUNT_LAST
};
static const char* kStageNames[S_COUNT_LAST] = {
    "mhc_collapse", "mhc_coeffs_attn", "attn_prep", "fake_kv_gather", "comp_pack",
    "fake_comp_gather", "comp_unpack", "attn_state", "indexer", "attn_apply",
    "mhc_post_attn", "route_sp", "pack_fp8", "fake_fp8_gather", "count_experts",
    "prefix_tiles", "scatter_pairs", "W13_48", "W2", "mhc_coeffs_ffn", "mhc_post_ffn",
    "layer_wall"
};

struct EvPair { cudaEvent_t a = nullptr, b = nullptr; };

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    int nl = argc > 1 ? std::atoi(argv[1]) : 6;
    int rank = argc > 2 ? std::atoi(argv[2]) : 0;
    std::string model_dir = argc > 3 ? argv[3] : "/path/to/DeepSeek-V4.1-Flash-1214";
    const int M = 16384, loc = M / 4, rows_pad = M;
    const int layer0 = argc > 4 ? std::atoi(argv[4]) : 2;
    const int nlayers = argc > 5 ? std::atoi(argv[5]) : 4;
    const int chunk_start = argc > 6 ? std::atoi(argv[6]) : 0;
    const int iters = std::getenv("W6_JOINT_ITERS") ? std::atoi(std::getenv("W6_JOINT_ITERS")) : 2;
    const int bands = std::getenv("DSV41_V2_W2_BANDS") ? std::atoi(std::getenv("DSV41_V2_W2_BANDS")) : 4;
    cudaFree(0);
    cudaStream_t s;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    printf("[w6_joint] nl=%d rank=%d M=%d loc=%d layers=%d..%d chunk_start=%d iters=%d bands=%d\n",
           nl, rank, M, loc, layer0, layer0 + nlayers - 1, chunk_start, iters, bands);
    fflush(stdout);
    if (nl < layer0 + nlayers) { fprintf(stderr, "need nl >= %d\n", layer0 + nlayers); return 2; }

    ResidentModelWeights w;
    Tp3WeightLoader loader;
    if (!loader.load(model_dir.c_str(), rank, &w, s, nl, false, 4.0, 4)) {
        fprintf(stderr, "weight load failed\n"); return 2;
    }
    CK(cudaStreamSynchronize(s));
    printf("[w6_joint] loaded %d layers slab=%.2f GiB\n", nl, w.total_device_bytes / double(1ull << 30));
    fflush(stdout);

    // Pack routed W13/W2 in place for all loaded layers.
    const size_t w1bytes = (size_t)v2_moe::E * v2_moe::I * (v2_moe::H / 2);
    const size_t sbytes = (size_t)v2_moe::E * v2_moe::I * (v2_moe::H / 32);
    const size_t w2bytes = (size_t)v2_moe::E * v2_moe::H * (v2_moe::I / 2);
    U8 *tw = nullptr, *ts = nullptr;
    CK(cudaMalloc(&tw, std::max(w1bytes, w2bytes)));
    CK(cudaMalloc(&ts, sbytes));
    std::vector<v2_moe::W13Maps> w13(nl);
    for (int l = 0; l < nl; ++l) {
        auto& r = w.layers[l].moe.routed;
        if (!r.w1_weight || r.num_experts != v2_moe::E || r.inter_dim != v2_moe::I) {
            fprintf(stderr, "layer %d routed shape mismatch (num_exp=%d inter=%d)\n", l, r.num_experts, r.inter_dim);
            return 2;
        }
        U8* w1 = const_cast<U8*>(r.w1_weight);
        U8* s1 = const_cast<U8*>(r.w1_scale);
        U8* w3 = const_cast<U8*>(r.w3_weight);
        U8* s3 = const_cast<U8*>(r.w3_scale);
        U8* w2 = const_cast<U8*>(r.w2_weight);
        CK(v2_moe::pack_w13(w1, s1, tw, ts, s));
        CK(cudaMemcpyAsync(w1, tw, w1bytes, cudaMemcpyDeviceToDevice, s));
        CK(cudaMemcpyAsync(s1, ts, sbytes, cudaMemcpyDeviceToDevice, s));
        CK(v2_moe::pack_w13(w3, s3, tw, ts, s));
        CK(cudaMemcpyAsync(w3, tw, w1bytes, cudaMemcpyDeviceToDevice, s));
        CK(cudaMemcpyAsync(s3, ts, sbytes, cudaMemcpyDeviceToDevice, s));
        CK(v2_moe::pack_w2(w2, tw, s));
        CK(cudaMemcpyAsync(w2, tw, w2bytes, cudaMemcpyDeviceToDevice, s));
        CK(v2_moe::prepare_w13(w13[l], r.w1_weight, r.w1_scale, r.w3_weight, r.w3_scale));
    }
    CK(cudaStreamSynchronize(s));
    cudaFree(tw); cudaFree(ts);
    printf("[w6_joint] packed routed W13/W2 + TMA maps\n"); fflush(stdout);

    setenv("DSV41_INVARIANT_FP8", "1", 0);
    Fp8GemmWorkspace ws;
    CK(ws.init(16384, 32768, 32768));
    Mxfp4MoeWorkspace moe;
    CK(moe.init(M, 4, false));
    NsaMhcState nsa;
    CK(nsa.init(rank, 135168, M, 4, true));
    auto nv = nsa.v2_buffers();
    const NsaMhcState::V2IndexView iv = nsa.v2_index_view(2);
    printf("[w6_joint] nsa init: kv_full=%p local_cap=%d idx.score_words=%zu\n",
           (void*)nv.kv_full, nv.local_cap, iv.score_words);
    fflush(stdout);

    auto dev1 = [](size_t bytes) { void* p = nullptr; CK(cudaMalloc(&p, bytes)); return p; };
    auto host_mapped = [](size_t bytes) -> void* {
        void* h = nullptr; CK(cudaHostAlloc(&h, bytes, cudaHostAllocMapped));
        void* d = nullptr; CK(cudaHostGetDevicePointer(&d, h, 0));
        return d;
    };
    BF* x_local = (BF*)dev1((size_t)loc * HIDDEN_DIM * 2);
    BF* kv_out = (BF*)dev1((size_t)loc * HEAD_DIM * 2);
    U8* comp_tx = (U8*)dev1((size_t)loc * 4096);
    BF* h_a = (BF*)dev1((size_t)loc * HC_FLAT_DIM * 2);
    BF* h_b = (BF*)dev1((size_t)loc * HC_FLAT_DIM * 2);
    BF* x_norm = (BF*)dev1((size_t)loc * HIDDEN_DIM * 2);
    BF* attn_out = (BF*)dev1((size_t)loc * HIDDEN_DIM * 2);
    BF* ffn_out = (BF*)dev1((size_t)loc * HIDDEN_DIM * 2);
    BF* shared_local = (BF*)dev1((size_t)loc * HIDDEN_DIM * 2);
    float *cur_pre = (float*)dev1((size_t)loc * 4 * 4);
    float *attpre = (float*)dev1((size_t)loc * 4 * 4);
    float *ffnpre = (float*)dev1((size_t)loc * 4 * 4);
    float *post_a = (float*)dev1((size_t)loc * 4 * 4);
    float *comb_a = (float*)dev1((size_t)loc * 16 * 4);
    float *post_b = (float*)dev1((size_t)loc * 4 * 4);
    float *comb_b = (float*)dev1((size_t)loc * 16 * 4);
    U8* qfp8 = (U8*)dev1((size_t)loc * HIDDEN_DIM);
    U8* qsc = (U8*)dev1((size_t)loc * (HIDDEN_DIM / 32));
    U8* routes_local = (U8*)dev1((size_t)loc * 48);
    U8* fp8_full = (U8*)dev1((size_t)rows_pad * 5328);
    U8* routes_compact = (U8*)dev1((size_t)rows_pad * 48);
    U8* pack_tx = (U8*)host_mapped((size_t)loc * 5328);
    const bool old_route = std::getenv("W6_OLD_ROUTE") && std::atoi(std::getenv("W6_OLD_ROUTE"));
    {
        std::mt19937 rng(4242);
        std::normal_distribution<float> nd(0.f, 1.f);
        std::vector<BF> h((size_t)loc * HC_FLAT_DIM);
        for (auto& v : h) v = __float2bfloat16_rn(nd(rng) * 0.1f);
        CK(cudaMemcpyAsync(h_a, h.data(), h.size() * 2, cudaMemcpyHostToDevice, s));
        CK(cudaMemcpyAsync(h_b, h.data(), h.size() * 2, cudaMemcpyHostToDevice, s));
        std::vector<BF> xv((size_t)loc * HIDDEN_DIM);
        for (auto& v : xv) v = __float2bfloat16_rn(nd(rng) * 0.1f);
        CK(cudaMemcpyAsync(x_local, xv.data(), xv.size() * 2, cudaMemcpyHostToDevice, s));
        CK(cudaMemcpyAsync(x_norm, xv.data(), xv.size() * 2, cudaMemcpyHostToDevice, s));
        CK(cudaMemcpyAsync(shared_local, xv.data(), xv.size() * 2, cudaMemcpyHostToDevice, s));
        CK(cudaMemcpyAsync(attn_out, xv.data(), xv.size() * 2, cudaMemcpyHostToDevice, s));
        CK(cudaMemcpyAsync(ffn_out, xv.data(), xv.size() * 2, cudaMemcpyHostToDevice, s));
        CK(cudaMemsetAsync(nv.kv_full, 0x3c, (size_t)rows_pad * HEAD_DIM * 2, s));
    }
    CK(nsa.init_identity_pre_mix(cur_pre, loc, s));
    CK(ws.quantize_act(x_norm, qfp8, qsc, loc, HIDDEN_DIM, s));
    CK(cudaStreamSynchronize(s));

    // Realistic global routes (M rows, independent token rows) for W13/W2 timing
    // while route_sp/pack stages are still timed on the live 4096-row local slice.
    BF* x_full = (BF*)dev1((size_t)M * HIDDEN_DIM * 2);
    {
        std::mt19937 rng(9917);
        std::normal_distribution<float> nd(0.f, 0.4f);
        std::vector<BF> xv((size_t)M * HIDDEN_DIM);
        for (auto& v : xv) v = __float2bfloat16_rn(nd(rng));
        CK(cudaMemcpyAsync(x_full, xv.data(), xv.size() * 2, cudaMemcpyHostToDevice, s));
    }
    CK(cudaStreamSynchronize(s));
    std::vector<U8*> routes_real(nl, nullptr);
    for (int l = 0; l < nl; ++l) {
        CK(cudaMalloc(&routes_real[l], (size_t)M * 48));
        CK(moe.route_sp(x_full, w.layers[l].moe, routes_real[l], M, s, 2048));
    }
    CK(cudaStreamSynchronize(s));

    // W13/W2 buffers and maps.
    U8 *y = nullptr, *ys = nullptr;
    CK(cudaMalloc(&y, (size_t)rows_pad * v2_moe::K * v2_moe::I));
    CK(cudaMalloc(&ys, (size_t)rows_pad * v2_moe::K * (v2_moe::I / 32)));
    const int max_tiles = v2_moe::E + (int)(((size_t)rows_pad * v2_moe::K + v2_moe::Rows13 - 1) / v2_moe::Rows13) + 4;
    v2_moe::Tile* tiles = (v2_moe::Tile*)dev1((size_t)max_tiles * sizeof(v2_moe::Tile));
    int32_t *tokens = (int32_t*)dev1((size_t)rows_pad * v2_moe::K * 4);
    int32_t *pair = (int32_t*)dev1((size_t)rows_pad * v2_moe::K * 4);
    float* rweights = (float*)dev1((size_t)rows_pad * v2_moe::K * 4);
    int32_t *counts = (int32_t*)dev1(v2_moe::E * 4);
    int32_t *offsets = (int32_t*)dev1((v2_moe::E + 1) * 4);
    int32_t *cursor = (int32_t*)dev1((v2_moe::E + 1) * 4);
    int32_t *tile_offsets = (int32_t*)dev1((v2_moe::E + 1) * 4);
    int32_t* nt_dev = (int32_t*)dev1(4);
    float* tmpbuf = (float*)dev1(((v2_moe::scratch_bytes(rows_pad) + 127) / 16) * 16);
    void* mr_host = host_mapped((size_t)rows_pad * HIDDEN_DIM * 2);
    BF* mr = reinterpret_cast<BF*>(mr_host);
    uint32_t* ready = (uint32_t*)host_mapped(16 * sizeof(uint32_t));
    uint32_t* ready_value = (uint32_t*)host_mapped(sizeof(uint32_t));
    {
        std::vector<uint32_t> z(16, 0);
        CK(cudaMemcpy(ready, z.data(), z.size() * 4, cudaMemcpyHostToDevice));
        uint32_t one = 1;
        CK(cudaMemcpy(ready_value, &one, 4, cudaMemcpyHostToDevice));
    }
    std::vector<v2_moe::W2Maps> w2maps(nl);
    for (int l = 0; l < nl; ++l) {
        CK(v2_moe::prepare_w2(w2maps[l], y, w.layers[l].moe.routed.w2_weight, rows_pad));
    }

    // Indexer scratch (matches V2 engine sizes).
    v2i::Mxfp4Scratch isc;
    isc.tile_cap = nv.local_cap;
    CK(cudaMalloc(&isc.raw, (size_t)v2i::XML_MAX_KEYS * 64));
    CK(cudaMalloc(&isc.pk, (size_t)v2i::XML_MAX_KEYS * 4 * sizeof(uint4)));
    CK(cudaMalloc(&isc.ks, (size_t)v2i::XML_MAX_KEYS * sizeof(uint32_t)));
    CK(cudaMalloc(&isc.env, (size_t)v2i::XML_MAX_PAGES * sizeof(tp4fast::PageEnvelope)));
    CK(cudaMalloc(&isc.pq, (size_t)isc.tile_cap * 128 * sizeof(uint4)));
    CK(cudaMalloc(&isc.sq, (size_t)isc.tile_cap * 32 * sizeof(uint32_t)));
    CK(cudaMalloc(&isc.thr, (size_t)isc.tile_cap * sizeof(uint32_t)));
    CK(cudaMalloc(&isc.reject, (size_t)isc.tile_cap * v2i::XML_MAX_PAGES));

    // W2 persisting-L2 scope (controlled by DSV41_V2_W2_L2 env just like live).
    struct W2L2Scope {
        cudaStream_t s; size_t lim = 0;
        W2L2Scope(cudaStream_t st, float* tmp, int cap) : s(st) {
            (void)v2_moe::reserve_w2_persist_l2(cap, &lim);
        }
        ~W2L2Scope() { if (lim) (void)v2_moe::clear_w2_persist_l2(s); }
    } w2l2(s, tmpbuf, rows_pad);

    // Timed runs. Warm once, then time `iters` loops.
    const int total_events = S_COUNT_LAST * nlayers;
    std::vector<EvPair> ev(total_events);
    for (auto& e : ev) { CK(cudaEventCreate(&e.a)); CK(cudaEventCreate(&e.b)); }
    std::vector<double> acc(S_COUNT_LAST, 0.0);
    for (int it = -1; it < iters; ++it) {
        for (int li = 0; li < nlayers; ++li) {
            const int layer = layer0 + li;
            const auto& lw = w.layers[layer];
            const auto& attn = lw.attn;
            const int k = li * S_COUNT_LAST;
            if (it >= 0) CK(cudaEventRecord(ev[k + S_LAYER_TOTAL].a, s));
            auto mark = [&](int st, int startbit) {
                if (it < 0) return;
                CK(cudaEventRecord(startbit ? ev[k + st].a : ev[k + st].b, s));
            };
            // collapse + attn coeffs
            mark(S_COLLAPSE, 1);
            CK(nsa.mhc_collapse_rmsnorm(h_a, cur_pre, lw.attn_norm, x_norm, loc, s));
            mark(S_COLLAPSE, 0);
            mark(S_MHC_ATTN, 1);
            CK(nsa.mhc_compute_coeffs(h_a, lw.mhc.hc_attn_fn, lw.mhc.hc_attn_scale,
                                      lw.mhc.hc_attn_base, attpre, post_a, comb_a, loc, s));
            mark(S_MHC_ATTN, 0);
            // attention prep + fake kv gather
            mark(S_PREP, 1);
            CK(nsa.v2_attn_prep(layer, attn, ws, chunk_start, rank, loc, loc, false, x_norm, s, kv_out));
            mark(S_PREP, 0);
            mark(S_FAKEKV, 1);
            w6_fake_kv_gather<<<loc, 128, 0, s>>>(kv_out, nv.kv_full, loc, HEAD_DIM);
            CK(cudaGetLastError());
            mark(S_FAKEKV, 0);
            if (attn.has_compressor) {
                mark(S_COMPPACK, 1);
                CK(nsa.v2_comp_pack4(attn.compress_ratio, loc, loc, comp_tx, s));
                mark(S_COMPPACK, 0);
                mark(S_FAKECOMP, 1);
                const int width = attn.compress_ratio == 2 ? 4096 : 2048;
                w6_fake_comp_gather<<<loc, 128, 0, s>>>(comp_tx, (U8*)nv.ag_full, loc, width);
                CK(cudaGetLastError());
                mark(S_FAKECOMP, 0);
                mark(S_COMPUNPACK, 1);
                CK(nsa.v2_comp_unpack4(attn.compress_ratio, M, M, s));
                mark(S_COMPUNPACK, 0);
            } else {
                mark(S_COMPPACK, 1); mark(S_COMPPACK, 0);
                mark(S_FAKECOMP, 1); mark(S_FAKECOMP, 0);
                mark(S_COMPUNPACK, 1); mark(S_COMPUNPACK, 0);
            }
            mark(S_STATE, 1);
            CK(nsa.v2_attn_state(layer, attn, ws, chunk_start, rank, M, M, loc, loc, false, true, s));
            mark(S_STATE, 0);
            if (attn.has_indexer) {
                mark(S_IDX, 1);
                const int ratio = attn.compress_ratio;
                CK(v2i::run_mxfp4_index(iv.iq, iv.iw, iv.index_k, iv.scores, iv.score_words,
                                         iv.cand_mask, iv.cand_local, iv.topk, iv.max_seq_len,
                                         rank, 4, layer, ratio, chunk_start, M, loc, true, isc, s));
                mark(S_IDX, 0);
            } else {
                mark(S_IDX, 1); mark(S_IDX, 0);
            }
            mark(S_APPLY, 1);
            CK(nsa.v2_attn_apply(layer, attn, ws, chunk_start, rank, loc, attn_out, s));
            mark(S_APPLY, 0);
            mark(S_MHC_POST_ATTN, 1);
            CK(nsa.mhc_post_and_next_collapse(attn_out, h_a, post_a, comb_a, h_b,
                                              attpre, lw.ffn_norm, x_norm, nullptr, -1, loc, s,
                                              nullptr, qfp8, qsc));
            mark(S_MHC_POST_ATTN, 0);
            mark(S_ROUTE, 1);
            CK(moe.route_sp(x_norm, lw.moe, routes_local, loc, s, 2048));
            mark(S_ROUTE, 0);
            mark(S_PACK, 1);
            v2_prefill_detail::k_pack_fp8_route<<<loc, 256, 0, s>>>(
                qfp8, qsc, routes_local, pack_tx, loc, loc);
            CK(cudaGetLastError());
            mark(S_PACK, 0);
            mark(S_FAKEFP8, 1);
            w6_fake_fp8_gather<<<loc, 256, 0, s>>>(pack_tx, fp8_full, loc, 5328);
            CK(cudaGetLastError());
            w6_patch_routes<<<M, 32, 0, s>>>(fp8_full, routes_real[layer], M);
            CK(cudaGetLastError());
            mark(S_FAKEFP8, 0);
            const int64_t mpairs = (int64_t)M * v2_moe::K;
            const int pblocks_e = (int)((mpairs + 255) / 256);
            mark(S_COUNT, 1);
            CK(cudaMemsetAsync(counts, 0, v2_moe::E * sizeof(int32_t), s));
            if (old_route)
                v2_prefill_detail::k_count_experts<<<pblocks_e, 256, 0, s>>>(fp8_full, counts, M);
            else
                v2_prefill_detail::k_count_experts_compact<<<pblocks_e, 256, 0, s>>>(
                    fp8_full, routes_compact, counts, M);
            CK(cudaGetLastError());
            mark(S_COUNT, 0);
            mark(S_PREFIX, 1);
            v2_prefill_detail::k_prefix_tiles<<<1, 512, 0, s>>>(
                counts, offsets, cursor, tile_offsets, tiles, nt_dev);
            CK(cudaGetLastError());
            mark(S_PREFIX, 0);
            mark(S_SCATTER, 1);
            if (old_route)
                v2_prefill_detail::k_scatter_pairs<<<pblocks_e, 256, 0, s>>>(
                    fp8_full, cursor, tokens, rweights, pair, M);
            else
                v2_prefill_detail::k_scatter_pairs_compact<<<pblocks_e, 256, 0, s>>>(
                    routes_compact, cursor, tokens, rweights, pair, M);
            CK(cudaGetLastError());
            mark(S_SCATTER, 0);
            mark(S_W13, 1);
            CK(launch_v2_tma_w13_dev(w13[layer], fp8_full, fp8_full + 5120,
                                     tiles, nt_dev, tokens, rweights, y, ys, 5328, 5328, 48, s));
            mark(S_W13, 0);
            mark(S_W2, 1);
            if (w2l2.lim) (void)v2_moe::enable_w2_persist_l2(tmpbuf, rows_pad, w2l2.lim, s);
            CK(launch_v2_directmr_w2_dev(w2maps[layer], ys, lw.moe.routed.w2_scale,
                                         tiles, nt_dev, pair, rows_pad, nullptr, tmpbuf,
                                         mr, ready, 0, bands, s, ready_value, -1));
            if (w2l2.lim) (void)v2_moe::disable_w2_persist_l2(s);
            mark(S_W2, 0);
            mark(S_MHC_FFN_COEF, 1);
            CK(nsa.mhc_compute_coeffs(h_b, lw.mhc.hc_ffn_fn, lw.mhc.hc_ffn_scale,
                                      lw.mhc.hc_ffn_base, ffnpre, post_b, comb_b, loc, s));
            mark(S_MHC_FFN_COEF, 0);
            mark(S_MHC_POST_FFN, 1);
            const auto& nw = w.layers[std::min(layer + 1, nl - 1)];
            CK(nsa.mhc_post_and_next_collapse(ffn_out, h_b, post_b, comb_b, h_a,
                                              ffnpre, nw.attn_norm, x_norm, nullptr, -1, loc, s,
                                              shared_local));
            mark(S_MHC_POST_FFN, 0);
            if (it >= 0) {
                CK(cudaEventRecord(ev[k + S_LAYER_TOTAL].b, s));
            }
        }
        CK(cudaStreamSynchronize(s));
        if (it >= 0) {
            for (int li = 0; li < nlayers; ++li) {
                for (int st = 0; st < S_COUNT_LAST; ++st) {
                    const auto& e = ev[li * S_COUNT_LAST + st];
                    float ms = 0;
                    CK(cudaEventElapsedTime(&ms, e.a, e.b));
                    acc[st] += ms;
                }
            }
        }
    }
    for (auto& e : ev) { cudaEventDestroy(e.a); cudaEventDestroy(e.b); }
    // Print per-stage average over iters, summed over nlayers.
    double sum_layers = 0, sum_total = 0;
    for (int st = 0; st < S_COUNT_LAST; ++st) {
        double v = acc[st] / iters;
        sum_layers += v;
        if (st == S_LAYER_TOTAL) sum_total = v;
    }
    (void)sum_layers;
    printf("[w6_joint] ===== per-layer stage breakdown (ms, avg over %d iters; %d layers total) =====\n",
           iters, nlayers);
    for (int st = 0; st < S_COUNT_LAST; ++st) {
        double v = acc[st] / iters;
        printf("  %-18s %8.3f ms total | %7.3f ms/L\n", kStageNames[st], v, v / nlayers);
    }
    // Main-stream sum excluding fake gathers and wall.
    double main_sum = 0;
    for (int st = S_COLLAPSE; st < S_LAYER_TOTAL; ++st) {
        if (st == S_FAKEKV || st == S_FAKECOMP || st == S_FAKEFP8) continue;
        main_sum += acc[st] / iters;
    }
    double fake_sum = (acc[S_FAKEKV] + acc[S_FAKECOMP] + acc[S_FAKEFP8]) / iters;
    printf("[w6_joint] SUMMARY M=%d layers=%d..%d main_sum(no fake gathers)=%.3f ms (%.3f ms/L) "
           "fake_gathers=%.3f ms wall=%.3f ms\n",
           M, layer0, layer0 + nlayers - 1, main_sum, main_sum / nlayers, fake_sum, sum_total);
    printf("[w6_joint] stage_sum_21L projection: attn_core(prep+state+idx+apply)=%.3f ms/L "
           "tma_moe(route+pack+count+prefix+scatter+W13)=%.3f ms/L W2=%.3f ms/L\n",
           (acc[S_PREP] + acc[S_STATE] + acc[S_IDX] + acc[S_APPLY]) / iters / nlayers,
           (acc[S_ROUTE] + acc[S_PACK] + acc[S_COUNT] + acc[S_PREFIX] + acc[S_SCATTER] + acc[S_W13]) / iters / nlayers,
           acc[S_W2] / iters / nlayers);
    if (std::getenv("W6_JOINT_MICRO") && std::atoi(std::getenv("W6_JOINT_MICRO"))) {
        auto bench = [&](auto fn, int warm = 1, int reps = 3) -> double {
            for (int i = 0; i < warm; ++i) fn();
            CK(cudaStreamSynchronize(s));
            cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
            CK(cudaEventRecord(a, s));
            for (int i = 0; i < reps; ++i) fn();
            CK(cudaEventRecord(b, s)); CK(cudaEventSynchronize(b));
            float ms = 0; CK(cudaEventElapsedTime(&ms, a, b));
            cudaEventDestroy(a); cudaEventDestroy(b);
            return double(ms) / reps;
        };
        BF* qkv_buf = (BF*)dev1((size_t)loc * (Q_LORA_RANK + HEAD_DIM) * 2);
        BF* qr_buf = (BF*)dev1((size_t)loc * Q_LORA_RANK * 2);
        BF* q_buf = (BF*)dev1((size_t)loc * NUM_HEADS * HEAD_DIM * 2);
        BF* og_buf = (BF*)dev1((size_t)loc * O_GROUPS * 1024 * 2);
        BF* out_buf = (BF*)dev1((size_t)loc * HIDDEN_DIM * 2);
        BF* iq_buf = (BF*)dev1((size_t)loc * INDEX_HEADS * INDEX_HEAD_DIM * 2);
        float* cv_buf = (float*)dev1((size_t)loc * HEAD_DIM * 4);
        float* cg_buf = (float*)dev1((size_t)loc * HEAD_DIM * 4);
        float* iw_buf = (float*)dev1((size_t)loc * INDEX_HEADS * 4);
        int32_t* ids_buf = (int32_t*)dev1((size_t)loc * INDEX_TOPK * 4);
        float* freq_buf = (float*)dev1((size_t)135168 * ROPE_DIM * 4);
        CK(cudaMemsetAsync(qr_buf, 0x3c, (size_t)loc * Q_LORA_RANK * 2, s));
        CK(cudaMemsetAsync(ids_buf, 0, (size_t)loc * INDEX_TOPK * 4, s));
        CK(cudaMemsetAsync(freq_buf, 0, (size_t)135168 * ROPE_DIM * 4, s));
        CK(cudaStreamSynchronize(s));
        for (int li = 0; li < std::min(nlayers, 2); ++li) {
            const int layer = layer0 + li;
            const auto& attn = w.layers[layer].attn;
            const int bank = layer_kv_bank(layer);
            const BF* cache = (attn.compress_ratio > 0 && bank >= 0) ? nsa.v2_state_buffers().comp_kv[bank] : nv.kv_full;
            const float* sink = attn.attn_sink_full ? attn.attn_sink_full : attn.attn_sink;
            const auto& sb2 = nsa.v2_state_buffers();
            double t_wqkv = bench([&] { CK(ws.gemm_bf16_out(x_norm, attn.wqkv_a, qkv_buf, loc, s)); });
            double t_wqb = bench([&] { CK(ws.gemm_bf16_out(qr_buf, attn.wq_b_full, q_buf, loc, s)); });
            double t_sp64 = bench([&] {
                CK((sp64::sparse_attn_p64_fused_fp8<true, true>(q_buf, sb2.win, cache, ids_buf,
                    sink, freq_buf, loc, chunk_start + rank, ws.act_fp8_buf(), ws.act_scale_buf(), s, 4, 0)));
            });
            double t_woa = bench([&] {
                CK(ws.grouped_woa_prequant_lt_bf16(attn.wo_a_full, ws.act_scale_buf(), og_buf, loc, O_GROUPS, s));
            });
            double t_wob = bench([&] { CK(ws.gemm_bf16_out(og_buf, attn.wo_b_full, out_buf, loc, s)); });
            double t_cv = 0, t_cg = 0, t_iw = 0, t_ixw = 0;
            if (attn.has_compressor) {
                t_cv = bench([&] {
                    for (int first = 0; first < loc; first += 2048) {
                        int cnt = std::min(loc - first, 2048);
                        float alpha = 1.f, beta = 0.f;
                        cublasSetStream(ws.cublas(), s);
                        CK(cublasGemmEx(ws.cublas(), CUBLAS_OP_T, CUBLAS_OP_N, HEAD_DIM, cnt, HIDDEN_DIM,
                                        &alpha, attn.comp_wkv, CUDA_R_16BF, HIDDEN_DIM,
                                        x_norm + (size_t)first * HIDDEN_DIM, CUDA_R_16BF, HIDDEN_DIM,
                                        &beta, cv_buf + (size_t)first * HEAD_DIM, CUDA_R_32F, HEAD_DIM,
                                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS ? cudaSuccess : cudaErrorUnknown);
                    }
                });
                if (attn.comp_wgate) t_cg = bench([&] {
                    for (int first = 0; first < loc; first += 2048) {
                        int cnt = std::min(loc - first, 2048);
                        float alpha = 1.f, beta = 0.f;
                        cublasSetStream(ws.cublas(), s);
                        CK(cublasGemmEx(ws.cublas(), CUBLAS_OP_T, CUBLAS_OP_N, HEAD_DIM, cnt, HIDDEN_DIM,
                                        &alpha, attn.comp_wgate, CUDA_R_16BF, HIDDEN_DIM,
                                        x_norm + (size_t)first * HIDDEN_DIM, CUDA_R_16BF, HIDDEN_DIM,
                                        &beta, cg_buf + (size_t)first * HEAD_DIM, CUDA_R_32F, HEAD_DIM,
                                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS ? cudaSuccess : cudaErrorUnknown);
                    }
                });
            }
            if (attn.has_indexer) {
                t_ixw = bench([&] { CK(ws.gemm_bf16_out(qr_buf, attn.idx_wq_b, iq_buf, loc, s)); });
                t_iw = bench([&] {
                    for (int first = 0; first < loc; first += 2048) {
                        int cnt = std::min(loc - first, 2048);
                        float alpha = 1.f / 64.f, beta = 0.f;
                        cublasSetStream(ws.cublas(), s);
                        CK(cublasGemmEx(ws.cublas(), CUBLAS_OP_T, CUBLAS_OP_N, INDEX_HEADS, cnt, HIDDEN_DIM,
                                        &alpha, attn.idx_weights_proj, CUDA_R_16BF, HIDDEN_DIM,
                                        x_norm + (size_t)first * HIDDEN_DIM, CUDA_R_16BF, HIDDEN_DIM,
                                        &beta, iw_buf + (size_t)first * INDEX_HEADS, CUDA_R_32F, INDEX_HEADS,
                                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS ? cudaSuccess : cudaErrorUnknown);
                    }
                });
            }
            printf("[w6_micro] L%d attn: wqkv_a=%.3f wq_b=%.3f sp64=%.3f wo_a=%.3f wo_b=%.3f "
                   "comp_wkv=%.3f comp_wgate=%.3f idx_wqb=%.3f idx_wproj=%.3f (ms/L, M=%d loc=%d)\n",
                   layer, t_wqkv, t_wqb, t_sp64, t_woa, t_wob, t_cv, t_cg, t_ixw, t_iw, M, loc);
            fflush(stdout);
        }
        {
            int nt_host = 0;
            CK(cudaMemcpy(&nt_host, nt_dev, 4, cudaMemcpyDeviceToHost));
            double t13 = bench([&] {
                CK(launch_v2_tma_w13_dev(w13[layer0], fp8_full, fp8_full + 5120, tiles, nt_dev,
                                         tokens, rweights, y, ys, 5328, 5328, 48, s));
            }, 1, 4);
            double t2 = bench([&] {
                CK(launch_v2_directmr_w2_dev(w2maps[layer0], ys, w.layers[layer0].moe.routed.w2_scale,
                                             tiles, nt_dev, pair, rows_pad, nullptr, tmpbuf, mr,
                                             ready, 0, bands, s, ready_value, -1));
            }, 1, 4);
            printf("[w6_micro] standalone L%d nt=%d W13_48=%.3f ms/L W2=%.3f ms/L (host-mapped MR)\n",
                   layer0, nt_host, t13, t2);
            fflush(stdout);
        }
        // Prep remainder (k_split_norm_qkv + rope + fp8 rounding + misc) for layer L2/L3.
        for (int li = 0; li < std::min(nlayers, 2); ++li) {
            const int layer = layer0 + li;
            const auto& attn = w.layers[layer].attn;
            double t_prep = bench([&] {
                CK(nsa.v2_attn_prep(layer, attn, ws, chunk_start, rank, loc, loc, false, x_norm, s, kv_out));
            }, 1, 3);
            double t_wqkv = bench([&] { CK(ws.gemm_bf16_out(x_norm, attn.wqkv_a, qkv_buf, loc, s)); }, 1, 3);
            printf("[w6_micro] L%d attn_prep total=%.3f ms/L (wqkv_a=%.3f, remainder split/rope/quant/comp/idx=%.3f)\n",
                   layer, t_prep, t_wqkv, t_prep - t_wqkv);
        }
        cudaFree(qkv_buf); cudaFree(qr_buf); cudaFree(q_buf); cudaFree(og_buf); cudaFree(out_buf);
        cudaFree(iq_buf); cudaFree(cv_buf); cudaFree(cg_buf); cudaFree(iw_buf); cudaFree(ids_buf); cudaFree(freq_buf);
    }
    return 0;
}
