// Wave 36: GB10 exact-TP4-1214 synthetic MoE decode benchmark.
// scalar v2_decode_moe (CSF scales) vs v2_decode_tma (TMA W13 + flat W2)
// across M = 4..48, uniform / correlated-pool / correlated-identical routing.
// Rotating weight copies keep L2 cold like the real 40-layer stream.
#include "v2_decode_moe.cuh"
#include "v2_decode_tma.cuh"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>
#include <random>
#include <chrono>

using namespace v2_moe;
using namespace v2_moe::decode;
using u8 = uint8_t;
#define CK(x) do { cudaError_t e_=(x); if (e_!=cudaSuccess) { \
    printf("ERR %d %s: %s\n", __LINE__, #x, cudaGetErrorString(e_)); exit(2); } } while(0)

__global__ void k_init_u8(uint8_t* p, size_t n, uint32_t seed) {
    size_t i = blockIdx.x*(size_t)blockDim.x + threadIdx.x;
    uint32_t x = (uint32_t)i * 2654435761u ^ seed;
    x ^= x >> 15; x *= 2246822519u; x ^= x >> 13;
    for (; i < n; i += (size_t)gridDim.x*blockDim.x) {
        p[i] = (uint8_t)(x & 255u);
        x ^= x >> 15; x *= 2246822519u; x ^= x >> 13;
    }
}
__global__ void k_init_scales_smooth(uint8_t* p, int rows, int nblk, uint32_t seed) {
    int r = blockIdx.x*blockDim.x + threadIdx.x;
    if (r >= rows) return;
    uint32_t h = (uint32_t)r * 2654435761u ^ seed; h ^= h >> 15; h *= 2246822519u;
    int base = 118 + (int)(h % 7u);
    for (int k = 0; k < nblk; ++k) {
        uint32_t x = h ^ ((uint32_t)k * 374761393u); x ^= x >> 13; x *= 1274126177u;
        int d = (int)(x % 100u);
        int v = base + (d < 70 ? 0 : d < 85 ? -1 : d < 95 ? 1 : 2);
        p[(size_t)r * nblk + k] = (uint8_t)v;
    }
}

struct RouteBuild { int ids[6]; float w[6]; };
struct PairRow { int e, t; float w; };

static void route_experts(std::vector<RouteBuild>& routes, int m, int mode, std::mt19937& rng) {
    routes.assign(m, RouteBuild{});
    std::uniform_real_distribution<float> wd(0.02f, 0.8f);
    static int shared6[6] = {-1,-1,-1,-1,-1,-1};
    if (mode == 2 && shared6[0] < 0) {
        std::vector<int> pool(E);
        for (int i = 0; i < E; ++i) pool[i] = i;
        std::shuffle(pool.begin(), pool.end(), rng);
        for (int k = 0; k < K; ++k) shared6[k] = pool[k];
    }
    for (int t = 0; t < m; ++t) {
        int chosen[K]; int nc = 0;
        if (mode == 2) {
            for (int k = 0; k < K; ++k) chosen[k] = shared6[k];
            nc = K;
        } else if (mode == 1) {
            static std::vector<int> hot;
            if (hot.empty()) {
                std::vector<int> pool(E);
                for (int i = 0; i < E; ++i) pool[i] = i;
                std::shuffle(pool.begin(), pool.end(), rng);
                hot.assign(pool.begin(), pool.begin() + 24);
            }
            std::vector<int> h = hot;
            std::shuffle(h.begin(), h.end(), rng);
            for (int k = 0; k < K; ++k) chosen[k] = h[k];
            nc = K;
        } else if (mode == 3) {
            // Wave 37B realistic Zipfian/code-correlated routing: 8 concurrent
            // code streams (3 consecutive tokens for M>=24, else 2). Within a
            // stream every token shares 4/6 experts (60%+) from the stream's
            // base set; the rest come from a 72-expert Zipfian hot pool.
            static std::vector<int> zpool;
            static double zcdf[72];
            if (zpool.empty()) {
                zpool.resize(E);
                for (int i = 0; i < E; ++i) zpool[i] = i;
                std::shuffle(zpool.begin(), zpool.end(), rng);
                zpool.resize(72);
                double sum = 0.0;
                for (int i = 0; i < 72; ++i) { sum += 1.0 / (i + 2.5); zcdf[i] = sum; }
                for (int i = 0; i < 72; ++i) zcdf[i] /= sum;
            }
            auto zipf_pick = [&]() -> int {
                double u = double(rng() % 1000000u) / 1000000.0;
                int lo = 0, hi = 71;
                while (lo < hi) { int mid = (lo + hi) / 2; if (zcdf[mid] < u) lo = mid + 1; else hi = mid; }
                return zpool[lo];
            };
            const int slen = (m >= 24) ? 3 : 2;
            const int stream = t / slen;
            static std::vector<int> stream_base;
            while ((int)stream_base.size() < (stream + 1) * K) {
                int s = int(stream_base.size()) / K;
                std::vector<int> base;
                int guard = 0;
                while ((int)base.size() < K && guard++ < 1000) {
                    int e = zipf_pick();
                    bool dup = false;
                    for (int v : base) if (v == e) dup = true;
                    if (!dup) base.push_back(e);
                }
                if ((int)base.size() < K) {
                    for (int e = 0; (int)base.size() < K; ++e) {
                        bool dup = false;
                        for (int v : base) if (v == e) dup = true;
                        if (!dup) base.push_back(e);
                    }
                }
                for (int k = 0; k < K; ++k) stream_base.push_back(base[k]);
                (void)s;
            }
            const int* base = &stream_base[size_t(stream) * K];
            for (int k = 0; k < 4; ++k) chosen[nc++] = base[k];
            int guard = 0;
            while (nc < K && guard++ < 1000) {
                int e = (rng() % 100) < 55 ? zipf_pick() : base[4 + (nc & 1)];
                bool dup = false;
                for (int j = 0; j < nc; ++j) if (chosen[j] == e) dup = true;
                if (!dup) chosen[nc++] = e;
            }
            while (nc < K) {
                int e = int(rng() % E);
                bool dup = false;
                for (int j = 0; j < nc; ++j) if (chosen[j] == e) dup = true;
                if (!dup) chosen[nc++] = e;
            }
        } else {
            while (nc < K) {
                int e = int(rng() % E); bool dup = false;
                for (int j = 0; j < nc; ++j) if (chosen[j] == e) dup = true;
                if (!dup) chosen[nc++] = e;
            }
        }
        float wts[K];
        for (int k = 0; k < K; ++k) wts[k] = wd(rng);
        for (int a = 0; a < K; ++a)
            for (int b = a + 1; b < K; ++b)
                if (chosen[b] < chosen[a]) {
                    int ti = chosen[a]; chosen[a] = chosen[b]; chosen[b] = ti;
                    float tw = wts[a]; wts[a] = wts[b]; wts[b] = tw;
                }
        for (int k = 0; k < K; ++k) { routes[t].ids[k] = chosen[k]; routes[t].w[k] = wts[k]; }
    }
}

static void build_scalar_plan(Plan& P, const std::vector<RouteBuild>& routes, int m) {
    memset(&P, 0, sizeof(P));
    std::vector<PairRow> pairs;
    for (int t = 0; t < m; ++t)
        for (int j = 0; j < K; ++j) pairs.push_back({routes[t].ids[j], t, routes[t].w[j]});
    std::sort(pairs.begin(), pairs.end(), [](const PairRow& a, const PairRow& b){ return a.e < b.e; });
    int i = 0, pos = 0;
    while (i < (int)pairs.size()) {
        int j = i; while (j < (int)pairs.size() && pairs[j].e == pairs[i].e) ++j;
        int begin = pos;
        for (int q = i; q < j; ++q) { P.token[pos] = pairs[q].t; P.route[pos] = pairs[q].w; ++pos; }
        if (!P.append(pairs[i].e, begin, j - i)) { printf("append fail\n"); exit(3); }
        i = j;
    }
    if (!P.finish(m)) { printf("finish fail\n"); exit(3); }
}

struct LayerBufs {
    u8 *w1=nullptr, *w3=nullptr, *w2=nullptr;
    u8 *s1p=nullptr, *s3p=nullptr, *s2raw=nullptr;
    u8 *z13=nullptr, *z2=nullptr;
    int st13=0, st2=0;
    W13Maps w13{};
};

int main(int argc, char** argv) {
    int mode_filter = argc > 1 ? atoi(argv[1]) : -1;
    int m_filter = argc > 2 ? atoi(argv[2]) : -1;
    int path_filter = argc > 3 ? atoi(argv[3]) : 3;
    setvbuf(stdout, nullptr, _IONBF, 0);
    cudaFree(0);
    {
        cudaDeviceProp prop{}; cudaGetDeviceProperties(&prop, 0);
        const void* kern = v2_moe::detail::down_kernel_flat(4, 4);
        int maxb = -1;
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&maxb, kern, 512, v2_moe::detail::DownBytes);
        printf("device=%s SMs=%d coop=%d maxActiveBlocks(512,DownBytes=%d)=%d\n",
               prop.name, prop.multiProcessorCount, prop.cooperativeLaunch,
               (int)v2_moe::detail::DownBytes, maxb);
    }
    const int NC = 4;
    const size_t w13bytes = (size_t)E*I*(H/2);
    const size_t w2bytes  = (size_t)E*H*(I/2);
    const size_t raw13 = (size_t)E*I*N13;
    const size_t raw2  = (size_t)E*H*N2;

    std::vector<LayerBufs> L(NC);
    u8 *sarena=nullptr; int* snext=nullptr;
    const size_t arena_bytes=(size_t)E*std::max(C13::cap,C2::cap);
    CK(cudaMalloc(&sarena, arena_bytes)); CK(cudaMalloc(&snext, sizeof(int)*E));
    u8 *tmp1=nullptr, *tmp3=nullptr, *tmp2=nullptr;
    CK(cudaMalloc(&tmp1, raw13)); CK(cudaMalloc(&tmp3, raw13)); CK(cudaMalloc(&tmp2, raw2));
    for (int c = 0; c < NC; ++c) {
        LayerBufs& b = L[c];
        CK(cudaMalloc(&b.w1, w13bytes)); CK(cudaMalloc(&b.w3, w13bytes)); CK(cudaMalloc(&b.w2, w2bytes));
        CK(cudaMalloc(&b.s1p, raw13)); CK(cudaMalloc(&b.s3p, raw13)); CK(cudaMalloc(&b.s2raw, raw2));
        k_init_u8<<<1024,256>>>(b.w1, w13bytes, 1000u + c*17);
        k_init_u8<<<1024,256>>>(b.w3, w13bytes, 2000u + c*17);
        k_init_u8<<<1024,256>>>(b.w2, w2bytes, 3000u + c*17);
        k_init_scales_smooth<<<(E*I+255)/256,256>>>(tmp1, E*I, N13, 7 + c);
        k_init_scales_smooth<<<(E*I+255)/256,256>>>(tmp3, E*I, N13, 11 + c);
        k_init_scales_smooth<<<(E*H+255)/256,256>>>(tmp2, E*H, N2, 13 + c);
        // TMA W13 raw packed scale layout: [e*10 + j][I rows][16 B]
        CK(cudaMemcpy(b.s2raw, tmp2, raw2, cudaMemcpyDeviceToDevice));
        {
            std::vector<u8> h1(raw13), h3(raw13), p1(raw13), p3(raw13);
            CK(cudaMemcpy(h1.data(), tmp1, raw13, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(h3.data(), tmp3, raw13, cudaMemcpyDeviceToHost));
            for (int e = 0; e < E; ++e)
                for (int r = 0; r < I; ++r)
                    for (int j = 0; j < 10; ++j) {
                        const size_t src = ((size_t)e*I + r)*N13 + (size_t)j*16;
                        const size_t dst = ((size_t)e*10 + j)*I*16 + (size_t)r*16;
                        memcpy(&p1[dst], &h1[src], 16);
                        memcpy(&p3[dst], &h3[src], 16);
                    }
            CK(cudaMemcpy(b.s1p, p1.data(), raw13, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(b.s3p, p3.data(), raw13, cudaMemcpyHostToDevice));
        }
        auto encode = [&](auto tag, const u8* src, const u8* up, u8** dst, int* stride) {
            using C = Codec<decltype(tag)::value>;
            CK(prepare_scales<decltype(tag)::value>(sarena, src, up, snext, nullptr, 0));
            CK(cudaDeviceSynchronize());
            std::vector<int> nh(E);
            CK(cudaMemcpy(nh.data(), snext, sizeof(int)*E, cudaMemcpyDeviceToHost));
            int words = *std::max_element(nh.begin(), nh.end());
            int st = C::fixed + 4*words;
            CK(cudaMalloc(dst, (size_t)E*st));
            CK(cudaMemcpy2D(*dst, st, sarena, C::cap, st, E, cudaMemcpyDeviceToDevice));
            *stride = st;
        };
        encode(std::integral_constant<int,N13>{}, tmp1, tmp3, &b.z13, &b.st13);
        encode(std::integral_constant<int,N2>{}, tmp2, nullptr, &b.z2, &b.st2);
        CK(prepare_w13(b.w13, b.w1, b.s1p, b.w3, b.s3p));
    }
    CK(cudaDeviceSynchronize());
    printf("codec stride: z13=%d z2=%d total=%d B/expert (raw %zu)\n", L[0].st13, L[0].st2,
           L[0].st13 + L[0].st2, (size_t)I*N13*2 + (size_t)H*N2);

    u8 *x=nullptr, *xs=nullptr, *y=nullptr, *ys=nullptr;
    __nv_bfloat16 *out=nullptr; float *shared=nullptr; float *tmp=nullptr;
    int32_t *tokens=nullptr, *pair=nullptr, *nt_dev=nullptr; float *weights=nullptr;
    Tile *tiles=nullptr; Plan *dplan=nullptr;
    aldrise_dsv41::v2_decode_tma::Route48 *droutes=nullptr;
    CK(cudaMalloc(&x, (size_t)MaxM*H));
    CK(cudaMalloc(&xs, (size_t)MaxM*H/32));
    CK(cudaMalloc(&y, (size_t)MaxPairs*I));
    CK(cudaMalloc(&ys, (size_t)MaxPairs*I/32));
    CK(cudaMalloc(&out, (size_t)MaxM*H*2));
    CK(cudaMalloc(&shared, (size_t)MaxM*H*4));
    CK(cudaMalloc(&tmp, v2_moe::scratch_bytes(MaxM) + 4096));
    CK(cudaMalloc(&tokens, MaxPairs*sizeof(int32_t)));
    CK(cudaMalloc(&pair, MaxPairs*sizeof(int32_t)));
    CK(cudaMalloc(&weights, MaxPairs*sizeof(float)));
    CK(cudaMalloc(&tiles, MaxPairs*sizeof(Tile)));
    CK(cudaMalloc(&nt_dev, sizeof(int32_t)));
    CK(cudaMalloc(&dplan, sizeof(Plan)));
    CK(cudaMalloc(&droutes, MaxM*sizeof(aldrise_dsv41::v2_decode_tma::Route48)));
    k_init_u8<<<512,256>>>(x, (size_t)MaxM*H, 99);
    CK(cudaMemset(xs, 120, (size_t)MaxM*H/32));
    CK(cudaMemset(y, 0, (size_t)MaxPairs*I));
    CK(cudaMemset(ys, 120, (size_t)MaxPairs*I/32));
    CK(cudaMemset(shared, 0, (size_t)MaxM*H*4));

    const int Ms[] = {4, 8, 12, 16, 20, 24, 32, 40, 48};
    const char* mnames[] = {"uniform", "corr-pool24", "corr-ident", "zipf-code"};

    auto time_ms = [&](auto fn, int reps) -> double {
        fn();
        CK(cudaDeviceSynchronize());
        cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
        CK(cudaEventRecord(a));
        for (int i = 0; i < reps; ++i) fn();
        CK(cudaEventRecord(b));
        CK(cudaEventSynchronize(b));
        float ms = 0; CK(cudaEventElapsedTime(&ms, a, b));
        CK(cudaEventDestroy(a)); CK(cudaEventDestroy(b));
        return double(ms) / reps;
    };

    for (int mode = 0; mode < 4; ++mode) {
        if (mode_filter >= 0 && mode != mode_filter) continue;
        printf("\n=== ROUTING %s (40L-equivalent ms; tiles avg) ===\n", mnames[mode]);
        printf(" M | tiles | scalar_gu scalar_dn scalar_tot | tma_w13 tma_w2 tma_tot | best\n");
        for (int m : Ms) {
            if (m_filter > 0 && m != m_filter) continue;
            std::mt19937 rng(1234u + mode*97 + m);
            std::vector<RouteBuild> routes;
            route_experts(routes, m, mode, rng);
            Plan P; build_scalar_plan(P, routes, m);
            CK(cudaMemcpy(dplan, &P, sizeof(Plan), cudaMemcpyHostToDevice));
            {
                std::vector<aldrise_dsv41::v2_decode_tma::Route48> rr(m);
                for (int i = 0; i < m; ++i) {
                    for (int k = 0; k < 6; ++k) { rr[i].ids[k] = routes[i].ids[k]; rr[i].w[k] = routes[i].w[k]; }
                }
                CK(cudaMemcpy(droutes, rr.data(), m*sizeof(aldrise_dsv41::v2_decode_tma::Route48), cudaMemcpyHostToDevice));
            }
            const int rows_pad = (m + 3) & ~3;
            aldrise_dsv41::v2_decode_tma::k_build_plan<<<1, 512>>>(droutes, m, tiles, tokens, weights, pair, nt_dev);
            CK(cudaDeviceSynchronize());
            std::vector<v2_moe::W2Maps> w2maps(NC);
            for (int c = 0; c < NC; ++c) CK(prepare_w2(w2maps[c], y, L[c].w2, rows_pad));
            CK(cudaDeviceSynchronize());

            Params p{};
            p.x = x; p.xs = xs; p.y = y; p.ys = ys; p.shared = shared; p.out = out; p.m = m;
            p.plan = dplan;
            p.pf_dist = 0; p.pdl = 0;

            auto scalar_gu = [&]() {
                for (int l = 0; l < 40; ++l) {
                    const int c = l & (NC-1);
                    Params q = p;
                    q.w1_packed = L[c].w1; q.w3_packed = L[c].w3; q.w2_packed = L[c].w2;
                    q.z13 = {L[c].z13, L[c].st13}; q.z2 = {L[c].z2, L[c].st2};
                    CK(launch_v2_decode_moe_gate_up(q, 0));
                }
            };
            auto scalar_dn = [&]() {
                for (int l = 0; l < 40; ++l) {
                    const int c = l & (NC-1);
                    Params q = p;
                    q.w1_packed = L[c].w1; q.w3_packed = L[c].w3; q.w2_packed = L[c].w2;
                    q.z13 = {L[c].z13, L[c].st13}; q.z2 = {L[c].z2, L[c].st2};
                    CK(launch_v2_decode_moe_down(q, 0));
                }
            };
            auto tma_w13 = [&]() {
                for (int l = 0; l < 40; ++l) {
                    const int c = l & (NC-1);
                    aldrise_dsv41::v2_decode_tma::k_build_plan<<<1, 512>>>(droutes, m, tiles, tokens, weights, pair, nt_dev);
                    CK(v2_moe::launch_v2_tma_w13_dev(L[c].w13, x, xs, tiles, nt_dev, tokens,
                                                     weights, y, ys, H, H/32, 48, 0));
                }
            };
            auto tma_w2 = [&]() {
                for (int l = 0; l < 40; ++l) {
                    const int c = l & (NC-1);
                    CK(v2_moe::launch_v2_flat_w2_dev(w2maps[c], ys, L[c].s2raw, tiles, nt_dev, pair,
                                                     rows_pad, shared, tmp, out, 4, 0));
                }
            };
            const int reps = 3;
            double sgu = 0, sdn = 0, tw13 = 0, tw2 = 0;
            printf("start M=%d mode=%d nt=%d\n", m, mode, P.tile_count);
            if (path_filter & 1) { sgu = time_ms(scalar_gu, reps); printf("  scalar_gu ok %.2f\n", sgu); }
            if (path_filter & 1) { sdn = time_ms(scalar_dn, reps); printf("  scalar_dn ok %.2f\n", sdn); }
            if (path_filter & 2) { tw13 = time_ms(tma_w13, reps); printf("  tma_w13 ok %.2f\n", tw13); }
            if (path_filter & 2) { tw2 = time_ms(tma_w2, reps); printf("  tma_w2 ok %.2f\n", tw2); }
            double stot = sgu + sdn, ttot = tw13 + tw2;
            printf("%2d | %5d | %9.2f %9.2f %10.2f | %7.2f %6.2f %7.2f | %s\n",
                   m, P.tile_count, sgu, sdn, stot, tw13, tw2, ttot,
                   stot <= ttot ? "SCALAR" : "TMA");
        }
    }
    return 0;
}
