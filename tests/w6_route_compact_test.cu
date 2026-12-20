// W6-A route compaction exactness: compact route kernels match strided ones.
#include "v2_prefill_kernels.cuh"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <tuple>
#include <vector>
using namespace aldrise_dsv41;
#define CK(a) do{cudaError_t e_=(a); if(e_!=cudaSuccess){fprintf(stderr,"%d %s %s\n",__LINE__,#a,cudaGetErrorString(e_));exit(2);}}while(0)
int main() {
    const int M = 2048, E = v2_moe::E, K = 6;
    std::vector<uint8_t> full((size_t)M * 5328, 0x11);
    uint32_t x = 12345;
    for (int r = 0; r < M; ++r) {
        uint8_t* p = &full[(size_t)r * 5328 + 5280];
        v2_prefill_detail::Route48* rr = reinterpret_cast<v2_prefill_detail::Route48*>(p);
        int ids[E]; for (int i = 0; i < E; ++i) ids[i] = i;
        for (int j = 0; j < K; ++j) {
            x = x * 1664525u + 1013904223u;
            int idx = j + int((x >> 8) % (E - j)); std::swap(ids[j], ids[idx]);
            rr->ids[j] = ids[j]; rr->w[j] = 0.1f * (j + 1);
        }
        std::sort(rr->ids, rr->ids + K);
    }
    uint8_t *d_full, *d_routes;
    CK(cudaMalloc(&d_full, full.size())); CK(cudaMalloc(&d_routes, (size_t)M * 48));
    CK(cudaMemcpy(d_full, full.data(), full.size(), cudaMemcpyHostToDevice));
    const int pb = (M * K + 255) / 256, max_tiles = E + (M * K + v2_moe::Rows13 - 1) / v2_moe::Rows13 + 4;
    int32_t *c1, *off1, *cur1, *toff1, *toks1, *pair1, *nt1;
    float* wt1;
    v2_moe::Tile* tiles1;
    int32_t *c2, *off2, *cur2, *toff2, *toks2, *pair2, *nt2;
    float* wt2;
    v2_moe::Tile* tiles2;
    auto alloc = [&](int32_t*& a, int32_t*& b, size_t n) { CK(cudaMalloc(&a, n*4)); CK(cudaMalloc(&b, n*4)); };
    alloc(c1, c2, E); alloc(off1, off2, E+1); alloc(cur1, cur2, E+1); alloc(toff1, toff2, E+1);
    alloc(toks1, toks2, M*K); alloc(pair1, pair2, M*K); alloc(nt1, nt2, 1);
    CK(cudaMalloc(&wt1, M*K*4)); CK(cudaMalloc(&wt2, M*K*4));
    CK(cudaMalloc(&tiles1, max_tiles*sizeof(v2_moe::Tile))); CK(cudaMalloc(&tiles2, max_tiles*sizeof(v2_moe::Tile)));
    CK(cudaMemset(c1, 0, E*4)); CK(cudaMemset(c2, 0, E*4));
    v2_prefill_detail::k_count_experts<<<pb,256>>>(d_full, c1, M);
    v2_prefill_detail::k_count_experts_compact<<<pb,256>>>(d_full, d_routes, c2, M);
    v2_prefill_detail::k_prefix_tiles<<<1,512>>>(c1, off1, cur1, toff1, tiles1, nt1);
    v2_prefill_detail::k_prefix_tiles<<<1,512>>>(c2, off2, cur2, toff2, tiles2, nt2);
    v2_prefill_detail::k_scatter_pairs<<<pb,256>>>(d_full, cur1, toks1, wt1, pair1, M);
    v2_prefill_detail::k_scatter_pairs_compact<<<pb,256>>>(d_routes, cur2, toks2, wt2, pair2, M);
    CK(cudaDeviceSynchronize());
    std::vector<int32_t> hc1(E), hc2(E), ho1(E+1), ho2(E+1), ht1(E+1), ht2(E+1), hp1(M*K), hp2(M*K), hk1(M*K), hk2(M*K);
    std::vector<float> hw1(M*K), hw2(M*K);
    CK(cudaMemcpy(hc1.data(), c1, E*4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(hc2.data(), c2, E*4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(ho1.data(), off1, (E+1)*4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(ho2.data(), off2, (E+1)*4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(ht1.data(), toff1, (E+1)*4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(ht2.data(), toff2, (E+1)*4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hp1.data(), pair1, M*K*4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(hp2.data(), pair2, M*K*4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hk1.data(), toks1, M*K*4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(hk2.data(), toks2, M*K*4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hw1.data(), wt1, M*K*4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(hw2.data(), wt2, M*K*4, cudaMemcpyDeviceToHost));
    int err = 0;
    if (hc1 != hc2) err++;
    if (ho1 != ho2) err++;
    if (ht1 != ht2) err++;
    int nt_h1, nt_h2; CK(cudaMemcpy(&nt_h1, nt1, 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(&nt_h2, nt2, 4, cudaMemcpyDeviceToHost));
    if (nt_h1 != nt_h2) err++;
    // Compare route multisets per expert (atomic slot order may differ).
    for (int e = 0; e < E; ++e) {
        std::vector<std::tuple<int,int,float>> a, b;
        for (int i = ho1[e]; i < ho1[e+1]; ++i) a.push_back({hp1[i], hk1[i], hw1[i]});
        for (int i = ho2[e]; i < ho2[e+1]; ++i) b.push_back({hp2[i], hk2[i], hw2[i]});
        std::sort(a.begin(), a.end()); std::sort(b.begin(), b.end());
        if (a != b) { err++; break; }
    }
    printf("W6_ROUTE_COMPACT %s errors=%d nt=%d/%d\n", err ? "FAIL" : "PASS", err, nt_h1, nt_h2);
    return err ? 1 : 0;
}
