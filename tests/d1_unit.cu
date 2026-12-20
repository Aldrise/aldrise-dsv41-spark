// D1 verification unit tests (Spark 1, no checkpoint required):
//  1. Top1Pair <-> Candidate layout adapters (16B vs 8B stride)
//  2. Parallel decode plan builder vs Plan::append/finish for M=1..16
//  3. Split-K decode router GEMM vs original router_mma<1> on random weights
#include "dsv41_aldrise.cuh"
#include "v2_decode_moe.cuh"
#include "v2_decode_plan.cuh"
#include "v2_top1_cand.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace aldrise_dsv41;
using namespace v2_moe;
using namespace v2_moe::decode;

#define CHECK(a) do { cudaError_t e_=(a); if(e_!=cudaSuccess){fprintf(stderr,"CUDA %d %s: %s\n",__LINE__,#a,cudaGetErrorString(e_));exit(2);} } while(0)
static void require(bool ok, const char* what) {
    if (!ok) { fprintf(stderr, "FAIL: %s\n", what); std::exit(2); }
}

// Original V1/V2 decode router GEMM (global, unaffected by split-K change).
template<int NT>
__global__ void old_router_mma(const __nv_bfloat16* x, const __nv_bfloat16* w,
                               float* logits, int M, int E) {
    const int lane = threadIdx.x & 31;
    const int g = lane / 4, col = 2 * (lane & 3);
    const int e0 = (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32) * 8 * NT;
    if (e0 >= E) return;
    const int r = blockIdx.y * 16 + g;
    constexpr int KS = HIDDEN_DIM / 2;
    const auto* a = reinterpret_cast<const unsigned*>(x);
    const auto* b = reinterpret_cast<const unsigned*>(w);
    const auto* ar = a + min(r, M - 1) * KS;
    const auto* ah = a + min(r + 8, M - 1) * KS;
    float d[NT][4] = {};
    #pragma unroll 4
    for (int k = 0; k < KS; k += 8) {
        const int h = k + (lane & 3);
        const unsigned a0 = ar[h], a1 = ah[h], a2 = ar[h + 4], a3 = ah[h + 4];
        #pragma unroll
        for (int j = 0; j < NT; ++j) {
            const unsigned* wr = b + min(e0 + 8 * j + g, E - 1) * KS;
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(d[j][0]), "+f"(d[j][1]), "+f"(d[j][2]), "+f"(d[j][3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(wr[h]), "r"(wr[h + 4]));
        }
    }
    #pragma unroll
    for (int j = 0; j < NT; ++j) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int row = r + (i / 2) * 8;
            const int e = e0 + j * 8 + col + (i & 1);
            if (row < M && e < E) logits[row * E + e] = d[j][i];
        }
    }
}

static void test_allmax_adapters() {
    require(sizeof(Top1Pair) == 16 && sizeof(dsv41_v2::Candidate) == 8, "pair/candidate sizes");
    const int M = 64;
    std::vector<Top1Pair> h(M);
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> uf(-10.f, 10.f);
    for (int i = 0; i < M; ++i) { h[i].logit = uf(rng); h[i].token_id = 1000 + 7 * i; }
    // Poison padding by writing a hostile pattern into a raw 16B array.
    std::vector<uint8_t> raw((size_t)M * 16, 0xA5);
    for (int i = 0; i < M; ++i) memcpy(raw.data() + (size_t)i * 16, &h[i], 8);
    Top1Pair *din, *dout; dsv41_v2::Candidate* dcand;
    CHECK(cudaMalloc(&din, (size_t)M * 16));
    CHECK(cudaMalloc(&dout, (size_t)M * 16));
    CHECK(cudaMalloc(&dcand, (size_t)M * 8));
    CHECK(cudaMemcpy(din, raw.data(), raw.size(), cudaMemcpyHostToDevice));
    CHECK(cudaMemset(dout, 0x5A, (size_t)M * 16));
    k_v2_top1_to_cand<<<1, 64, 0>>>(din, dcand, M);
    std::vector<dsv41_v2::Candidate> c(M);
    CHECK(cudaMemcpy(c.data(), dcand, (size_t)M * 8, cudaMemcpyDeviceToHost));
    for (int i = 0; i < M; ++i)
        require(c[i].logit == h[i].logit && c[i].token_id == h[i].token_id, "top1->cand value");
    // Simulate Module 4 merging: reverse per-row candidate arrays into dcand2.
    std::vector<dsv41_v2::Candidate> merged(M);
    for (int i = 0; i < M; ++i) merged[i] = c[M - 1 - i];
    CHECK(cudaMemcpy(dcand, merged.data(), (size_t)M * 8, cudaMemcpyHostToDevice));
    k_v2_cand_to_top1<<<1, 64, 0>>>(dcand, dout, M);
    std::vector<uint8_t> rawo((size_t)M * 16);
    CHECK(cudaMemcpy(rawo.data(), dout, rawo.size(), cudaMemcpyDeviceToHost));
    for (int i = 0; i < M; ++i) {
        Top1Pair p; memcpy(&p, rawo.data() + (size_t)i * 16, 8);
        require(p.logit == merged[i].logit && p.token_id == merged[i].token_id, "cand->top1 value");
    }
    cudaFree(din); cudaFree(dout); cudaFree(dcand);
    printf("PASS allmax Top1Pair/Candidate layout adapters (M=%d)\n", M);
}

static void test_plan() {
    std::mt19937 rng(4242);
    std::uniform_int_distribution<int> ed(0, E - 1);
    std::uniform_real_distribution<float> wd(0.01f, 0.5f);
    v2_decode_plan_detail::Route48* droutes;
    v2_decode_moe::Plan* dplan;
    CHECK(cudaMalloc(&droutes, (size_t)64 * sizeof(*droutes)));
    CHECK(cudaMalloc(&dplan, sizeof(v2_decode_moe::Plan)));
    for (int M = 1; M <= 16; ++M) {
        for (int pattern = 0; pattern < 3; ++pattern) {
            std::vector<v2_decode_plan_detail::Route48> hr(M);
            for (int t = 0; t < M; ++t) {
                std::vector<int> ids;
                if (pattern == 0) { // random distinct experts per row
                    while ((int)ids.size() < K) {
                        int e = ed(rng);
                        if (std::find(ids.begin(), ids.end(), e) == ids.end()) ids.push_back(e);
                    }
                } else if (pattern == 1) { // all rows share the same six experts
                    ids = {(t % E), 5, 100, 200, 300, 383};
                } else { // stress heavy single expert bucket
                    ids = {7, 7 + (t % 2), 7 + (t % 3), 383, 0, 1};
                }
                std::sort(ids.begin(), ids.end());
                ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
                while ((int)ids.size() < K) {
                    int e = ed(rng);
                    if (std::find(ids.begin(), ids.end(), e) == ids.end()) { ids.push_back(e); std::sort(ids.begin(), ids.end()); }
                }
                for (int j = 0; j < K; ++j) {
                    hr[t].ids[j] = ids[j];
                    hr[t].w[j] = wd(rng);
                }
            }
            CHECK(cudaMemcpy(droutes, hr.data(), hr.size() * sizeof(*droutes), cudaMemcpyHostToDevice));
            CHECK(cudaMemset(dplan, 0xCC, sizeof(v2_decode_moe::Plan)));
            k_v2_build_decode_plan<<<1, 512, 0>>>(dplan,
                reinterpret_cast<const v2_decode_plan_detail::Route48*>(droutes), M);
            CHECK(cudaGetLastError());
            v2_decode_moe::Plan hp{};
            CHECK(cudaMemcpy(&hp, dplan, sizeof(hp), cudaMemcpyDeviceToHost));
            // Host reference using Plan::append/finish.
            v2_decode_moe::Plan exp{};
            int counts[E] = {}, cursor[E] = {};
            for (int t = 0; t < M; ++t) for (int j = 0; j < K; ++j) counts[hr[t].ids[j]]++;
            int off = 0;
            for (int e = 0; e < E; ++e) { cursor[e] = off; if (counts[e]) exp.append(e, off, counts[e]); off += counts[e]; }
            require(exp.finish(M), "exp.finish failed");
            for (int t = 0; t < M; ++t) for (int j = 0; j < K; ++j) {
                int e = hr[t].ids[j]; int sl = cursor[e]++;
                exp.token[sl] = t; exp.route[sl] = hr[t].w[j];
            }
            require(hp.active == exp.active && hp.tile_count == exp.tile_count, "plan counts");
            for (int i = 0; i < exp.tile_count; ++i) {
                require(hp.groups[i].expert == exp.groups[i].expert &&
                        hp.groups[i].begin == exp.groups[i].begin &&
                        hp.groups[i].count == exp.groups[i].count, "plan group");
                require(hp.order[i] == exp.order[i], "plan order");
            }
            // Within each expert bucket, token/route entries must be a permutation of
            // the routed pairs and match the input route weights.
            for (int i = 0; i < hp.tile_count; ) {
                int e = hp.groups[i].expert, b = hp.groups[i].begin;
                int c = 0;
                while (i < hp.tile_count && hp.groups[i].expert == e) { c += hp.groups[i].count; ++i; }
                require(c == counts[e], "expert bucket count");
                int seen_tokens[64] = {};
                for (int k = b; k < b + c; ++k) {
                    int t = hp.token[k];
                    require(t >= 0 && t < M, "token range");
                    bool found = false;
                    for (int j = 0; j < K; ++j)
                        if (hr[t].ids[j] == e) { found = true; require(hp.route[k] == hr[t].w[j], "route weight"); }
                    require(found, "route expert mismatch");
                    require(seen_tokens[t]++ == 0, "duplicate pair in plan");
                }
            }
        }
    }
    cudaFree(droutes); cudaFree(dplan);
    printf("PASS parallel decode plan builder vs Plan::append/finish (M=1..16, 3 routing patterns)\n");
}

static void test_router() {
    Mxfp4MoeWorkspace moe;
    CHECK(moe.init(64, 4));
    std::mt19937 rng(99);
    std::normal_distribution<float> nd(0.f, 0.05f);
    std::vector<__nv_bfloat16> hw((size_t)E * HIDDEN_DIM), hx((size_t)8 * HIDDEN_DIM);
    for (auto& v : hw) v = __float2bfloat16_rn(nd(rng));
    for (auto& v : hx) v = __float2bfloat16_rn(nd(rng) * 10.f);
    std::vector<float> hb(E, 0.0f);
    __nv_bfloat16 *dw, *dx; float* db; float* dlog;
    CHECK(cudaMalloc(&dw, hw.size() * 2)); CHECK(cudaMalloc(&dx, hx.size() * 2));
    CHECK(cudaMalloc(&db, E * 4)); CHECK(cudaMalloc(&dlog, (size_t)8 * E * 4));
    CHECK(cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(db, hb.data(), E * 4, cudaMemcpyHostToDevice));
    LayerMoeWeights lw{};
    lw.gate_weight = dw; lw.gate_bias = db; lw.num_experts = E; lw.topk = K;
    void* droutes; CHECK(cudaMalloc(&droutes, (size_t)64 * 48));
    for (int M : {1, 4, 6, 8}) {
        CHECK(moe.route_sp(dx, lw, droutes, M, 0));
        CHECK(cudaDeviceSynchronize());
        old_router_mma<1><<<dim3((E + 7) / 8, 1), 32, 0>>>(dx, dw, dlog, M, E);
        CHECK(cudaDeviceSynchronize());
        std::vector<float> ol((size_t)M * E);
        CHECK(cudaMemcpy(ol.data(), dlog, ol.size() * 4, cudaMemcpyDeviceToHost));
        std::vector<v2_decode_plan_detail::Route48> hr(M);
        CHECK(cudaMemcpy(hr.data(), droutes, hr.size() * 48, cudaMemcpyDeviceToHost));
        std::vector<__nv_bfloat16> one_x(HIDDEN_DIM);
        for (int t = 0; t < M; ++t) {
            // Reconstruct reference top-6 with the same sqrt(softplus) scoring.
            // Old router logits are reference values; bias is zero.
            const float* row = &ol[(size_t)t * E];
            std::vector<int> idx(E);
            for (int e = 0; e < E; ++e) idx[e] = e;
            auto score = [&](int e) {
                float z = row[e];
                float sp = z > 20.f ? z : log1pf(expf(z));
                return sqrtf(sp);
            };
            std::partial_sort(idx.begin(), idx.begin() + K, idx.end(), [&](int a, int b) {
                float sa = score(a), sb = score(b);
                return sa != sb ? sa > sb : a < b;
            });
            std::vector<int> ref(idx.begin(), idx.begin() + K);
            std::sort(ref.begin(), ref.end());
            std::vector<int> got(K);
            for (int j = 0; j < K; ++j) got[j] = hr[t].ids[j];
            require(ref == got, "router split-K top-6 mismatch vs old router");
        }
    }
    cudaFree(dw); cudaFree(dx); cudaFree(db); cudaFree(dlog); cudaFree(droutes);
    moe.shutdown();
    printf("PASS split-K router GEMM top-6 matches original router_mma<1> (M=1,4,6,8)\n");
}


static void test_router_prefill() {
    const int M = 4096;
    Mxfp4MoeWorkspace moe;
    CHECK(moe.init(M, 4));
    std::mt19937 rng(123);
    std::normal_distribution<float> nd(0.f, 0.05f);
    std::vector<__nv_bfloat16> hw((size_t)E * HIDDEN_DIM), hx((size_t)M * HIDDEN_DIM);
    for (auto& v : hw) v = __float2bfloat16_rn(nd(rng));
    for (auto& v : hx) v = __float2bfloat16_rn(nd(rng) * 10.f);
    std::vector<float> hb(E, 0.0f);
    __nv_bfloat16 *dw, *dx; float* db; float* dlog;
    CHECK(cudaMalloc(&dw, hw.size() * 2)); CHECK(cudaMalloc(&dx, hx.size() * 2));
    CHECK(cudaMalloc(&db, E * 4)); CHECK(cudaMalloc(&dlog, (size_t)M * E * 4));
    CHECK(cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(db, hb.data(), E * 4, cudaMemcpyHostToDevice));
    LayerMoeWeights lw{};
    lw.gate_weight = dw; lw.gate_bias = db; lw.num_experts = E; lw.topk = K;
    void* droutes; CHECK(cudaMalloc(&droutes, (size_t)M * 48));
    CHECK(moe.route_sp(dx, lw, droutes, M, 0));
    CHECK(cudaDeviceSynchronize());
    old_router_mma<4><<<dim3((E + 127) / 128, (M + 15) / 16), 128, 0>>>(dx, dw, dlog, M, E);
    CHECK(cudaDeviceSynchronize());
    std::vector<float> ol((size_t)M * E);
    CHECK(cudaMemcpy(ol.data(), dlog, ol.size() * 4, cudaMemcpyDeviceToHost));
    std::vector<v2_decode_plan_detail::Route48> hr(M);
    CHECK(cudaMemcpy(hr.data(), droutes, hr.size() * 48, cudaMemcpyDeviceToHost));
    int mismatches = 0;
    for (int t = 0; t < M; ++t) {
        const float* row = &ol[(size_t)t * E];
        std::vector<int> idx(E);
        for (int e = 0; e < E; ++e) idx[e] = e;
        auto score = [&](int e) {
            float z = row[e];
            float sp = z > 20.f ? z : log1pf(expf(z));
            return sqrtf(sp);
        };
        std::partial_sort(idx.begin(), idx.begin() + K, idx.end(), [&](int a, int b) {
            float sa = score(a), sb = score(b);
            return sa != sb ? sa > sb : a < b;
        });
        std::vector<int> ref(idx.begin(), idx.begin() + K);
        std::sort(ref.begin(), ref.end());
        std::vector<int> got(K);
        for (int j = 0; j < K; ++j) got[j] = hr[t].ids[j];
        if (ref != got) ++mismatches;
    }
    printf("%s prefill cuBLAS router vs router_mma<4> M=%d top-6 diffs=%d/%d\n",
           mismatches == 0 ? "PASS" : "FAIL", M, mismatches, M);
    require(mismatches == 0, "prefill router cuBLAS top-6 mismatch vs router_mma<4>");
    cudaFree(dw); cudaFree(dx); cudaFree(db); cudaFree(dlog); cudaFree(droutes);
    moe.shutdown();
}

__global__ void fill_fp8_bytes(uint8_t* p, size_t n, uint32_t seed) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint32_t v = uint32_t(i) ^ seed; v ^= v >> 16; v *= 0x7feb352du; v ^= v >> 15;
    p[i] = uint8_t(0x30u + (v % 0x30u)); // finite E4M3 range
}
__global__ void fill_scale_bytes(uint8_t* p, size_t n, uint32_t seed) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint32_t v = uint32_t(i) ^ seed; v ^= v >> 16; v *= 0x7feb352du;
    p[i] = uint8_t(121u + (v & 7u));
}

static void test_fp8_new_shapes() {
    struct Shape { int n, k; };
    for (Shape sh : {Shape{4096, 1280}, Shape{25600, 6144}}) {
        const int M = 4;
        const int n = sh.n, k = sh.k;
        uint8_t *w, *ws, *x, *xs, *uws;
        __nv_bfloat16 *ref, *out;
        CHECK(cudaMalloc(&w, (size_t)n * k));
        CHECK(cudaMalloc(&ws, (size_t)(n / 32) * (k / 32) + 16));
        CHECK(cudaMalloc(&uws, (size_t)(n / 32) * (k / 32) + 16));
        CHECK(cudaMalloc(&x, (size_t)M * k));
        CHECK(cudaMalloc(&xs, (size_t)M * (k / 32)));
        CHECK(cudaMalloc(&ref, (size_t)M * n * 2));
        CHECK(cudaMalloc(&out, (size_t)M * n * 2));
        fill_fp8_bytes<<<(n * k + 255) / 256, 256>>>(w, (size_t)n * k, 11 * n + k);
        fill_scale_bytes<<<((size_t)(n / 32) * (k / 32) + 255) / 256, 256>>>(ws, (size_t)(n / 32) * (k / 32), 17);
        fill_fp8_bytes<<<((size_t)M * k + 255) / 256, 256>>>(x, (size_t)M * k, 23);
        fill_scale_bytes<<<((size_t)M * (k / 32) + 255) / 256, 256>>>(xs, (size_t)M * (k / 32), 29);
        // Unaligned copy forces the invariant Lt path as the bit-exact reference.
        CHECK(cudaMemcpy(uws + 1, ws, (size_t)(n / 32) * (k / 32), cudaMemcpyDeviceToDevice));
        CHECK(cudaDeviceSynchronize());
        setenv("DSV41_INVARIANT_FP8", "1", 1);
        Fp8GemmWorkspace ws1;
        CHECK(ws1.init(16, std::max(k, 8192), 32768));
        Fp8Block32Mat mref{w, uws + 1, nullptr, n, k, 0, 0};
        CHECK(ws1.gemm_prequant_bf16_out(x, xs, mref, ref, M, 0));
        Fp8Block32Mat mmx{w, ws, nullptr, n, k, 0, 0};
        CHECK(ws1.gemm_prequant_bf16_out(x, xs, mmx, out, M, 0));
        CHECK(cudaDeviceSynchronize());
        std::vector<__nv_bfloat16> a((size_t)M * n), b((size_t)M * n);
        CHECK(cudaMemcpy(a.data(), out, a.size() * 2, cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(b.data(), ref, b.size() * 2, cudaMemcpyDeviceToHost));
        int diff = 0;
        for (size_t i = 0; i < a.size(); ++i)
            diff += __bfloat16_as_ushort(a[i]) != __bfloat16_as_ushort(b[i]);
        printf("%s FP8 decode new shape n=%d k=%d M=%d MX-vs-Lt bit_diffs=%d/%zu\n",
               diff == 0 ? "PASS" : "FAIL", n, k, M, diff, a.size());
        require(diff == 0, "new FP8 decode shape MX vs Lt mismatch");
        ws1.shutdown();
        cudaFree(w); cudaFree(ws); cudaFree(uws); cudaFree(x); cudaFree(xs); cudaFree(ref); cudaFree(out);
    }
    unsetenv("DSV41_INVARIANT_FP8");
}

int main() {
    test_allmax_adapters();
    test_plan();
    test_router();
    test_router_prefill();
    test_fp8_new_shapes();
    printf("ALL D1 UNIT TESTS PASSED\n");
    return 0;
}
