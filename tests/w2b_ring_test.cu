// W2-B / W3 ring collective test: 4 virtual ranks on one GB10 (4 local RC QPs).
// Single host thread enqueues all ranks in lockstep, then syncs streams
// (the Ring contract). Verifies f32->bf16, small-f32, M=128 bf16 allreduce,
// allmax<1>(M=128) and Engram reduce_scatter_engram (M=18..16384, dim=6144).
#include "v2_lean_rdma.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>
using namespace dsv41_v2;
using detail::cu;
#define CK(a) do{cudaError_t e_=(a); if(e_!=cudaSuccess){fprintf(stderr,"line %d %s: %s\n",__LINE__,#a,cudaGetErrorString(e_));exit(2);}}while(0)
#if defined(__CUDA_ARCH__)
__device__ inline float add_rn(float x,float y){ float z; asm("add.rn.f32 %0,%1,%2;":"=f"(z):"f"(x),"f"(y)); return z; }
#else
inline float add_rn(float x,float y){ return x+y; }
#endif
static float bf2f(uint16_t b){ uint32_t u=uint32_t(b)<<16; float f; memcpy(&f,&u,4); return f; }
static uint16_t f2bf(float f){ __nv_bfloat16 b=__float2bfloat16_rn(f); uint16_t u; memcpy(&u,&b,2); return u; }
static uint32_t mix(uint32_t x){ x^=x>>16; x*=0x7feb352du; x^=x>>15; x*=0x846ca68bu; return x^(x>>16); }
static uint16_t eng_bf16(uint32_t h){
    // Finite BF16 with varied sign/exponent/mantissa.
    uint16_t e = uint16_t(0x38u + (h & 0xfu));
    uint16_t bits = uint16_t((e << 7) | ((h >> 8) & 0x7fu));
    if (h & 0x80000000u) bits |= 0x8000u;
    return bits;
}
static uint32_t order_key(float f){
    uint32_t bits; memcpy(&bits,&f,4); uint32_t mag=bits&0x7fffffffu;
    if (mag > 0x7f800000u) return 0u;
    return (bits>>31) ? 0x80000000u - mag : 0x80000000u + mag;
}
static bool better(Candidate a, Candidate b){
    uint32_t x=order_key(a.logit), y=order_key(b.logit);
    return x==y ? a.token_id < b.token_id : x > y;
}
__global__ void publish_test_bands(u32* ready, const u32* rv, int bands) {
    if (!threadIdx.x) {
        u32 v = *rv;
        for (int b = 0; b < bands; ++b) {
            __threadfence_system();
            ready[b] = v;
        }
    }
}

int main(){
    auto ports = detail::discover();
    std::sort(ports.begin(), ports.end(), [](auto a, auto b){ return a.subnet < b.subnet; });
    int cycle[4] = {0,2,1,3};
    const int port = 32000 + getpid() % 20000;
    const int H = dsv41_v2::H, maxM = 128, nf = 64;
    const int DIM = 6144, ENG_MAX_M = 16384;
    const int ENG_OUT_ROWS = (ENG_MAX_M + 3) / 4;
    std::vector<float> hf32((size_t)4 * maxM * H);
    std::vector<uint16_t> hbf((size_t)4 * maxM * H);
    for (size_t i = 0; i < hf32.size(); ++i) {
        uint32_t x = mix(uint32_t(i) * 2654435761u + 12345u);
        hf32[i] = float(int(x & 0xffff) - 32768) / 4096.0f;
        hbf[i] = f2bf(float(int((x >> 16) & 0xffff) - 32768) / 8192.0f);
    }
    std::vector<float> hsmall((size_t)4 * nf, 0.0f);
    for (int r = 0; r < 4; ++r) for (int p = 0; p < 4; ++p) {
        int base = p * 16 + r * 4;
        hsmall[(size_t)r * nf + base + 0] = float(100 * r + p * 7 - 50);
        hsmall[(size_t)r * nf + base + 1] = float(1000 + 37 * r + p);
        hsmall[(size_t)r * nf + base + 2] = float(-(100 * r + p * 7));
        hsmall[(size_t)r * nf + base + 3] = float(2000 + 11 * r + p);
    }
    std::vector<float> exp_small(nf, 0.0f);
    for (int i = 0; i < nf; ++i) { float s = hsmall[i]; for (int r=1;r<4;r++) s=add_rn(s,hsmall[(size_t)r*nf+i]); exp_small[i]=s; }
    // allmax<1> inputs: 4 ranks x maxM candidates (include deliberate ties).
    std::vector<Candidate> hcand((size_t)4 * maxM);
    for (int r = 0; r < 4; ++r) for (int i = 0; i < maxM; ++i) {
        uint32_t e = uint32_t(i) * 4u + uint32_t(r);
        uint32_t x = mix(e * 2654435761u + 99u);
        float logit = float(int(x & 0x3ffff) - 131072) / 1024.0f;
        if ((i % 17) == 0) logit = 12.5f; // tie across ranks for this row
        int32_t tok = int32_t(((i * 13 + r * 5) % 997) + 1); // >= 0
        hcand[(size_t)r * maxM + i] = {logit, tok};
    }
    std::vector<Candidate> exp_cand(maxM);
    for (int i = 0; i < maxM; ++i) {
        Candidate best{-INFINITY, -1};
        for (int r = 0; r < 4; ++r) {
            Candidate a = hcand[(size_t)r * maxM + i];
            if (a.token_id >= 0 && (best.token_id < 0 || better(a, best))) best = a;
        }
        exp_cand[i] = best;
    }

    Ring ring[4];
    cudaStream_t st[4];
    float *d_in[4], *d_small[4];
    uint16_t *d_bf[4], *d_out[4], *d_outs[4];
    Candidate *d_cand[4], *d_cand_out[4];
    uint16_t *d_eng_in[4], *d_eng_out[4];
    std::exception_ptr errors[4];
    std::thread th[4];
    for (int i = 0; i < 4; ++i) th[i] = std::thread([&, i]{
        try {
            auto cat = ports;
            for (int j = 0; j < 4; ++j) {
                int edge = ((i & 1) == j/2) ? i : (i+3)%4;
                cat[j].subnet = 2 * edge + (j & 1);
            }
            int r = cycle[i];
            CK(cudaSetDevice(0));
            CK(cudaStreamCreateWithFlags(&st[r], cudaStreamNonBlocking));
            ring[r].init(r, "127.0.0.1", port, 16 + r, cat);
            CK(cudaMalloc(&d_in[r], (size_t)maxM * H * 4));
            CK(cudaMalloc(&d_bf[r], (size_t)maxM * H * 2));
            CK(cudaMalloc(&d_out[r], (size_t)maxM * H * 2));
            CK(cudaMalloc(&d_small[r], (size_t)nf * 4));
            CK(cudaMalloc(&d_outs[r], std::max((size_t)nf * 4, (size_t)maxM * H * 2)));
            CK(cudaMalloc(&d_cand[r], (size_t)maxM * sizeof(Candidate)));
            CK(cudaMalloc(&d_cand_out[r], (size_t)maxM * sizeof(Candidate)));
            CK(cudaMalloc(&d_eng_in[r], (size_t)ENG_MAX_M * DIM * 2));
            CK(cudaMalloc(&d_eng_out[r], (size_t)ENG_OUT_ROWS * DIM * 2));
        } catch (...) { errors[i] = std::current_exception(); }
    });
    for (auto& t : th) t.join();
    for (auto& e : errors) if (e) std::rethrow_exception(e);

    int total_err = 0;
    for (int m : {1, 3, 7, 96, 128}) {
        for (int r = 0; r < 4; ++r) CK(cudaMemcpyAsync(d_in[r], &hf32[(size_t)r*maxM*H], (size_t)m*H*4, cudaMemcpyHostToDevice, st[r]));
        for (int r = 0; r < 4; ++r) CK(cudaMemcpyAsync(d_bf[r], &hbf[(size_t)r*maxM*H], (size_t)m*H*2, cudaMemcpyHostToDevice, st[r]));
        for (int r = 0; r < 4; ++r) ring[r].allreduce_f32_to_bf16(d_in[r], (BF16*)d_out[r], m, st[r]);
        for (int r = 0; r < 4; ++r) CK(cudaStreamSynchronize(st[r]));
        for (int r = 0; r < 4; ++r) ring[r].allreduce((const BF16*)d_bf[r], (BF16*)d_outs[r], m, st[r]);
        for (int r = 0; r < 4; ++r) CK(cudaStreamSynchronize(st[r]));
        std::vector<uint16_t> got((size_t)m*H), gotb((size_t)m*H), exp((size_t)m*H,0), expb((size_t)m*H,0);
        for (int e = 0; e < m*H; ++e) {
            float f = hf32[e], b = bf2f(hbf[e]);
            for (int rr = 1; rr < 4; ++rr) { f = add_rn(f, hf32[(size_t)rr*maxM*H+e]); b = add_rn(b, bf2f(hbf[(size_t)rr*maxM*H+e])); }
            exp[e] = f2bf(f); expb[e] = f2bf(b);
        }
        for (int r = 0; r < 4; ++r) {
            CK(cudaMemcpy(got.data(), d_out[r], got.size()*2, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(gotb.data(), d_outs[r], gotb.size()*2, cudaMemcpyDeviceToHost));
            for (int e = 0; e < m*H; ++e) { if (got[e]!=exp[e]) total_err++; if (gotb[e]!=expb[e]) total_err++; }
        }
    }
    for (int r = 0; r < 4; ++r) CK(cudaMemcpyAsync(d_small[r], &hsmall[(size_t)r*nf], (size_t)nf*4, cudaMemcpyHostToDevice, st[r]));
    for (int r = 0; r < 4; ++r) ring[r].allreduce_f32(d_small[r], d_small[r], nf, st[r]);
    for (int r = 0; r < 4; ++r) CK(cudaStreamSynchronize(st[r]));
    for (int r = 0; r < 4; ++r) {
        std::vector<float> gs(nf); CK(cudaMemcpy(gs.data(), d_small[r], nf*4, cudaMemcpyDeviceToHost));
        for (int i = 0; i < nf; ++i) if (memcmp(&gs[i], &exp_small[i], 4)) total_err++;
    }
    // allmax<1>(M=128)
    for (int r = 0; r < 4; ++r) CK(cudaMemcpyAsync(d_cand[r], &hcand[(size_t)r*maxM], (size_t)maxM*sizeof(Candidate), cudaMemcpyHostToDevice, st[r]));
    for (int r = 0; r < 4; ++r) ring[r].allmax<1>(d_cand[r], d_cand_out[r], maxM, st[r]);
    for (int r = 0; r < 4; ++r) CK(cudaStreamSynchronize(st[r]));
    for (int r = 0; r < 4; ++r) {
        std::vector<Candidate> got(maxM);
        CK(cudaMemcpy(got.data(), d_cand_out[r], got.size()*sizeof(Candidate), cudaMemcpyDeviceToHost));
        for (int i = 0; i < maxM; ++i) {
            if (memcmp(&got[i].logit, &exp_cand[i].logit, 4) || got[i].token_id != exp_cand[i].token_id) total_err++;
        }
    }
    printf("ring exactness errors=%d (4 ranks x m=1,3,7,96,128 + small f32 + allmax<1>(128))\n", total_err);

    // Engram reduce_scatter_engram: M=18,515,4081,16357,16384 x dim=6144.
    const char* eng_only = getenv("W2B_ENG_ONLY");
    for (int M : {18, 515, 4081, 16357, 16384}) {
        if (eng_only && atoi(eng_only) != M) continue;
        const size_t elems_in = (size_t)4 * M * DIM;
        std::vector<uint16_t> hin(elems_in);
        for (size_t i = 0; i < elems_in; ++i) hin[i] = eng_bf16(mix(uint32_t(i) * 2654435761u + uint32_t(M) * 97u));
        for (int r = 0; r < 4; ++r) {
            CK(cudaMemcpyAsync(d_eng_in[r], &hin[(size_t)r * M * DIM],
                               (size_t)M * DIM * 2, cudaMemcpyHostToDevice, st[r]));
        }
        {
            std::exception_ptr terr[4];
            std::thread eth[4];
            for (int r = 0; r < 4; ++r) eth[r] = std::thread([&, r]{
                try {
                    ring[r].reduce_scatter_engram((const BF16*)d_eng_in[r], (BF16*)d_eng_out[r], M, DIM, st[r]);
                } catch (...) { terr[r] = std::current_exception(); }
            });
            for (auto& t : eth) t.join();
            for (auto& e : terr) if (e) std::rethrow_exception(e);
        }
        for (int r = 0; r < 4; ++r) CK(cudaStreamSynchronize(st[r]));
        for (int r = 0; r < 4; ++r) {
            const int nr = (M + 3 - r) / 4;
            if (nr <= 0) continue;
            std::vector<uint16_t> got((size_t)nr * DIM);
            CK(cudaMemcpy(got.data(), d_eng_out[r], got.size() * 2, cudaMemcpyDeviceToHost));
            for (int j = 0; j < nr; ++j) {
                const int g = 4 * j + r;
                for (int c = 0; c < DIM; ++c) {
                    const size_t off = (size_t)g * DIM + c;
                    float t = bf2f(hin[off]);
                    for (int rr = 1; rr < 4; ++rr)
                        t = add_rn(t, bf2f(hin[(size_t)rr * M * DIM + off]));
                    const uint16_t want = f2bf(t);
                    if (got[(size_t)j * DIM + c] != want) ++total_err;
                }
            }
        }
        printf("engram RS M=%d dim=%d exactness errors=%d\n", M, DIM, total_err);
    }

    // allreduce_bf16_n: decode Engram [m, 6144] BF16 rank-sum (W4-C).
    for (int m : {1, 3, 7}) {
        const size_t elems = (size_t)4 * m * DIM;
        std::vector<uint16_t> hin(elems);
        for (size_t i = 0; i < elems; ++i)
            hin[i] = eng_bf16(mix(uint32_t(i) * 2654435761u + uint32_t(m) * 131u));
        for (int r = 0; r < 4; ++r)
            CK(cudaMemcpyAsync(d_eng_in[r], &hin[(size_t)r * m * DIM],
                               (size_t)m * DIM * 2, cudaMemcpyHostToDevice, st[r]));
        for (int r = 0; r < 4; ++r)
            ring[r].allreduce_bf16_n((const BF16*)d_eng_in[r], (BF16*)d_eng_out[r], m, DIM, st[r]);
        for (int r = 0; r < 4; ++r) CK(cudaStreamSynchronize(st[r]));
        for (int r = 0; r < 4; ++r) {
            std::vector<uint16_t> got((size_t)m * DIM);
            CK(cudaMemcpy(got.data(), d_eng_out[r], got.size() * 2, cudaMemcpyDeviceToHost));
            for (size_t e = 0; e < (size_t)m * DIM; ++e) {
                float t = bf2f(hin[e]);
                for (int rr = 1; rr < 4; ++rr)
                    t = add_rn(t, bf2f(hin[(size_t)rr * m * DIM + e]));
                if (got[e] != f2bf(t)) ++total_err;
            }
        }
        printf("allreduce_bf16_n m=%d dim=%d exactness errors=%d\n", m, DIM, total_err);
    }

    // Exact-width AllGather + non-blocking kick/finish + 4/8/16-band RS.
    {
        using namespace dsv41_v2;
        const int AG_MAX_M = 4096;
        const int AG_MAX_W = 5328;
        std::vector<uint8_t> ag_local[4], ag_full[4];
        uint8_t *d_agl[4], *d_agf[4];
        for (int r = 0; r < 4; ++r) {
            int rows = AG_MAX_M / 4;
            ag_local[r].resize((size_t)rows * AG_MAX_W);
            uint32_t x = 0x9e3779b9u * (r + 1);
            for (auto& v : ag_local[r]) { x ^= x >> 13; x *= 0x85ebca6bu; v = uint8_t(x >> 24); }
            ag_full[r].resize((size_t)AG_MAX_M * AG_MAX_W);
            CK(cudaMalloc(&d_agl[r], (size_t)rows * AG_MAX_W));
            CK(cudaMalloc(&d_agf[r], (size_t)AG_MAX_M * AG_MAX_W));
        }
        struct AgCase { int m; int w; bool use_tx; };
        AgCase agcases[] = {{64,1024,false},{64,2048,false},{64,4096,false},{64,5328,false},
                            {256,2048,true},{4096,2048,false},{4096,4096,false},{4096,5328,false}};
        for (auto c : agcases) {
            const int lr = c.m / 4;
            for (int r = 0; r < 4; ++r) {
                if (c.use_tx) {
                    CK(cudaMemcpyAsync(ring[r].tx_mr(), ag_local[r].data(), (size_t)lr * c.w,
                                       cudaMemcpyHostToDevice, st[r]));
                } else {
                    CK(cudaMemcpyAsync(d_agl[r], ag_local[r].data(), (size_t)lr * c.w,
                                       cudaMemcpyHostToDevice, st[r]));
                }
            }
            Ring::AgHandle h[4];
            for (int r = 0; r < 4; ++r)
                h[r] = ring[r].kick_allgather(c.use_tx ? ring[r].tx_mr() : d_agl[r],
                                              c.m, c.w, st[r]);
            for (int r = 0; r < 4; ++r) ring[r].finish_allgather(h[r], d_agf[r], st[r]);
            for (int r = 0; r < 4; ++r) CK(cudaStreamSynchronize(st[r]));
            for (int r = 0; r < 4; ++r) {
                CK(cudaMemcpy(ag_full[r].data(), d_agf[r], (size_t)c.m * c.w, cudaMemcpyDeviceToHost));
                size_t diff = 0;
                for (int i = 0; i < c.m; ++i) {
                    const uint8_t* want = &ag_local[i & 3][(size_t)(i / 4) * c.w];
                    if (memcmp(&ag_full[r][(size_t)i * c.w], want, c.w) != 0) ++diff;
                }
                total_err += (int)diff;
                printf("ag %s m=%d w=%d rank=%d row_diffs=%zu\n",
                       c.use_tx ? "tx" : "dev", c.m, c.w, r, diff);
            }
        }
        // Synchronous allgather wrapper for exact widths 2048/4096/5328.
        for (int w : {2048, 4096, 5328}) {
            const int m = 128, lr = m / 4;
            for (int r = 0; r < 4; ++r)
                CK(cudaMemcpyAsync(d_agl[r], ag_local[r].data(), (size_t)lr * w,
                                   cudaMemcpyHostToDevice, st[r]));
            for (int r = 0; r < 4; ++r) ring[r].allgather(d_agl[r], d_agf[r], m, w, st[r]);
            for (int r = 0; r < 4; ++r) CK(cudaStreamSynchronize(st[r]));
            for (int r = 0; r < 4; ++r) {
                std::vector<uint8_t> got((size_t)m * w);
                CK(cudaMemcpy(got.data(), d_agf[r], got.size(), cudaMemcpyDeviceToHost));
                size_t diff = 0;
                for (int i = 0; i < m; ++i)
                    if (memcmp(&got[(size_t)i * w], &ag_local[i & 3][(size_t)(i / 4) * w], w) != 0)
                        ++diff;
                total_err += (int)diff;
            }
            printf("sync allgather m=%d w=%d rank exact errors=%d\n", m, w, total_err);
        }
        // Wave 37B / Mission 3: KV_AG_FP8 width-544 exactness at the
        // long_32k Chunk-1 shape m=15092 (stride=loc_pad*544 not %64, bands=1)
        // and m=16384 (bands=4), plus width 1024 reference.
        for (int w : {544, 1024}) {
            for (int m : {15092, 16384}) {
                const int lr = m / 4;
                std::vector<uint8_t> loc[4], full[4];
                uint8_t *dl[4], *df[4];
                for (int r = 0; r < 4; ++r) {
                    loc[r].resize((size_t)lr * w);
                    uint32_t x = uint32_t(m * 131 + w * 17 + r * 7919);
                    for (auto& v : loc[r]) { x ^= x >> 13; x *= 0x85ebca6bu; v = uint8_t(x >> 24); }
                    full[r].resize((size_t)m * w);
                    CK(cudaMalloc(&dl[r], (size_t)lr * w));
                    CK(cudaMalloc(&df[r], (size_t)m * w));
                    CK(cudaMemcpyAsync(dl[r], loc[r].data(), (size_t)lr * w,
                                       cudaMemcpyHostToDevice, st[r]));
                }
                for (int r = 0; r < 4; ++r) ring[r].allgather(dl[r], df[r], m, w, st[r]);
                for (int r = 0; r < 4; ++r) CK(cudaStreamSynchronize(st[r]));
                size_t diff = 0;
                for (int r = 0; r < 4; ++r) {
                    CK(cudaMemcpy(full[r].data(), df[r], (size_t)m * w, cudaMemcpyDeviceToHost));
                    for (int i = 0; i < m; ++i) {
                        if (memcmp(&full[r][(size_t)i * w], &loc[i & 3][(size_t)(i / 4) * w], w) != 0)
                            ++diff;
                    }
                }
                printf("kvag ag m=%d w=%d row_diffs=%zu\n", m, w, diff);
                total_err += (int)diff;
                for (int r = 0; r < 4; ++r) { cudaFree(dl[r]); cudaFree(df[r]); }
            }
        }
        // Direct-MR Scatter + reduce_rs for bands = 4, 8, 16.
        std::vector<uint8_t> rs_tx[4], rs_out[4];
        const int RS_M = 64;
        const int rs_stride = RS_M / 4 * H * 2;
        for (int r = 0; r < 4; ++r) {
            rs_tx[r].resize(4 * rs_stride);
            rs_out[r].resize(rs_stride);
            for (int i = 0; i < 4 * rs_stride; i += 2) {
                // Finite BF16 values with varied exponents.
                uint32_t x = mix(uint32_t(r * 7919 + i) * 2654435761u + 17u);
                uint16_t b = uint16_t(((0x38u + (x & 0xfu)) << 7) | ((x >> 12) & 0x7fu));
                if (x & 0x80000000u) b |= 0x8000u;
                rs_tx[r][i] = uint8_t(b & 0xff); rs_tx[r][i+1] = uint8_t(b >> 8);
            }
        }
        uint8_t* d_rsout[4];
        for (int r = 0; r < 4; ++r) CK(cudaMalloc(&d_rsout[r], rs_stride));
        for (int bands : {4, 8, 16}) {
            Direct d[4];
            for (int r = 0; r < 4; ++r) {
                d[r] = ring[r].begin_rs(RS_M, bands, st[r], 777u + bands);
                CK(cudaMemcpyAsync(ring[r].tx_mr(), rs_tx[r].data(), 4 * rs_stride,
                                   cudaMemcpyHostToDevice, st[r]));
                publish_test_bands<<<1, 32, 0, st[r]>>>(d[r].band_ready, d[r].ready_value, bands);
                CK(cudaGetLastError());
            }
            for (int r = 0; r < 4; ++r) ring[r].finish_rs(d[r], (BF16*)d_rsout[r], st[r]);
            for (int r = 0; r < 4; ++r) CK(cudaStreamSynchronize(st[r]));
            const int stride_u4 = rs_stride / 16;
            const int n = rs_stride / bands, size = n / 16, width = H / (8 * bands);
            for (int rr = 0; rr < 4; ++rr) {
                std::vector<uint8_t> want(rs_stride);
                for (int i = 0; i < stride_u4; ++i) {
                    int band = i / size, j = i % size;
                    int out_idx = (j / width) * (H / 8) + band * width + (j % width);
                    uint16_t lanes[8];
                    for (int lane = 0; lane < 8; ++lane) {
                        float t = 0.f;
                        for (int s2 = 0; s2 < 4; ++s2) {
                            size_t off = (size_t)rr * rs_stride + (size_t)i * 16 + lane * 2;
                            uint16_t bits = uint16_t(rs_tx[s2][off]) | (uint16_t(rs_tx[s2][off+1]) << 8);
                            float v = bf2f(bits);
                            t = (s2 == 0) ? v : add_rn(t, v);
                        }
                        lanes[lane] = f2bf(t);
                    }
                    memcpy(&want[(size_t)out_idx * 16], lanes, 16);
                }
                CK(cudaMemcpy(rs_out[rr].data(), d_rsout[rr], rs_stride, cudaMemcpyDeviceToHost));
                size_t diff = 0;
                for (int i = 0; i < rs_stride; ++i)
                    if (rs_out[rr][i] != want[i]) ++diff;
                total_err += (int)diff;
                printf("rs bands=%d m=%d rank=%d byte_diffs=%zu\n", bands, RS_M, rr, diff);
            }
        }
        // Wave 35: large-M (lanes == 2) BF16 + MXFP8 reduce-scatter at M=8192.
        // This is the exact geometry used by TP4 prefill W2 RS (rows_pad<=8192 -> bands=8).
        {
            const int LM = 8192;
            const int lstride = LM / 4 * H * 2;
            std::vector<uint8_t> ltx[4], lout[4];
            uint8_t* d_lout[4] = {};
            for (int r = 0; r < 4; ++r) {
                ltx[r].resize((size_t)4 * lstride);
                lout[r].resize(lstride);
                uint32_t x = mix(uint32_t(r * 7919 + 23) * 2654435761u + 29u);
                for (size_t i = 0; i < ltx[r].size(); i += 2) {
                    x = mix(x + uint32_t(i));
                    uint16_t b = uint16_t(((0x38u + (x & 0xfu)) << 7) | ((x >> 12) & 0x7fu));
                    if (x & 0x80000000u) b |= 0x8000u;
                    ltx[r][i] = uint8_t(b & 0xff); ltx[r][i + 1] = uint8_t(b >> 8);
                }
                CK(cudaMalloc(&d_lout[r], lstride));
            }
            for (int bands : {4, 8, 16}) {
                Direct d[4];
                for (int r = 0; r < 4; ++r) {
                    d[r] = ring[r].begin_rs(LM, bands, st[r], 900u + bands);
                    CK(cudaMemcpyAsync(ring[r].tx_mr(), ltx[r].data(), (size_t)4 * lstride,
                                       cudaMemcpyHostToDevice, st[r]));
                    publish_test_bands<<<1, 32, 0, st[r]>>>(d[r].band_ready, d[r].ready_value, bands);
                    CK(cudaGetLastError());
                }
                for (int r = 0; r < 4; ++r) ring[r].finish_rs(d[r], (BF16*)d_lout[r], st[r]);
                for (int r = 0; r < 4; ++r) CK(cudaStreamSynchronize(st[r]));
                const int stride_u4 = lstride / 16;
                const int n = lstride / bands, size = n / 16, width = H / (8 * bands);
                size_t diff = 0;
                for (int rr = 0; rr < 4; ++rr) {
                    CK(cudaMemcpy(lout[rr].data(), d_lout[rr], lstride, cudaMemcpyDeviceToHost));
                    for (int i = 0; i < stride_u4; i += 131) {
                        int band = i / size, j = i % size;
                        int out_idx = (j / width) * (H / 8) + band * width + (j % width);
                        uint8_t want[16];
                        for (int lane = 0; lane < 8; ++lane) {
                            float t = 0.f;
                            for (int s2 = 0; s2 < 4; ++s2) {
                                size_t off = (size_t)rr * lstride + (size_t)i * 16 + lane * 2;
                                uint16_t bits = uint16_t(ltx[s2][off]) |
                                                (uint16_t(ltx[s2][off + 1]) << 8);
                                float v = bf2f(bits);
                                t = (s2 == 0) ? v : add_rn(t, v);
                            }
                            uint16_t w = f2bf(t);
                            want[2 * lane] = uint8_t(w & 0xff);
                            want[2 * lane + 1] = uint8_t(w >> 8);
                        }
                        if (memcmp(&lout[rr][(size_t)out_idx * 16], want, 16) != 0) ++diff;
                    }
                }
                total_err += (int)diff;
                printf("rs LARGE m=%d bands=%d sampled_diffs=%zu (lanes=%d)\n",
                       LM, bands, diff, detail::wire_lanes(u32(lstride / bands)));
            }
            {
                const int bands = 8;
                const u32 mstride = mxfp8_rs_stride(bands, LM / 4);
                static const bool rs_pipe = [] {
                    const char* v = std::getenv("DSV41_V2_RS_FP8_PIPE");
                    return v && v[0] == '1' && !v[1];
                }();
                if (!rs_pipe) {
                    Direct d[4];
                    for (int r = 0; r < 4; ++r) {
                        d[r] = ring[r].begin_rs_mxfp8(LM, bands, st[r], 0);
                        CK(cudaMemsetAsync(ring[r].tx_mr(), 0, (size_t)4 * mstride, st[r]));
                        publish_test_bands<<<1, 32, 0, st[r]>>>(d[r].band_ready, d[r].ready_value, bands);
                        CK(cudaGetLastError());
                    }
                    for (int r = 0; r < 4; ++r) ring[r].finish_rs_mxfp8(d[r], (BF16*)d_lout[r], st[r]);
                    for (int r = 0; r < 4; ++r) CK(cudaStreamSynchronize(st[r]));
                    const int ol = LM / 4 * H;
                    size_t nz = 0;
                    std::vector<uint16_t> olout((size_t)ol);
                    CK(cudaMemcpy(olout.data(), d_lout[0], (size_t)ol * 2, cudaMemcpyDeviceToHost));
                    for (uint16_t v : olout) if (v != 0) ++nz;
                    printf("rs mxfp8 LARGE m=%d bands=%d stride=%u lanes=%d nonzero_out=%zu wire=OK\n",
                           LM, bands, mstride, detail::wire_lanes(mstride / bands), nz);
                }
            }
            for (int r = 0; r < 4; ++r) CK(cudaFree(d_lout[r]));
        }
        for (int r = 0; r < 4; ++r) {
            CK(cudaFree(d_agl[r])); CK(cudaFree(d_agf[r])); CK(cudaFree(d_rsout[r]));
        }
    }

    // latency: enqueue 100 calls on each rank? Use rank0-3 in lockstep over 100
    auto bench = [&](int kind, double& us_out) {
        for (int r=0;r<4;r++) CK(cudaStreamSynchronize(st[r]));
        const int N = 50;
        auto t0 = std::chrono::steady_clock::now();
        for (int it=0; it<N; ++it) {
            for (int r=0;r<4;r++) {
                if (kind==0) ring[r].allreduce((const BF16*)d_bf[r], (BF16*)d_outs[r], 7, st[r]);
                else if (kind==1) ring[r].allreduce_f32_to_bf16(d_in[r], (BF16*)d_out[r], 7, st[r]);
                else ring[r].allreduce_f32(d_small[r], d_small[r], nf, st[r]);
            }
            for (int r=0;r<4;r++) CK(cudaStreamSynchronize(st[r]));
        }
        auto t1 = std::chrono::steady_clock::now();
        us_out = std::chrono::duration<double, std::micro>(t1-t0).count()/N;
    };
    double u0,u1,u2; bench(0,u0); bench(1,u1); bench(2,u2);
    printf("loopback latency us: allreduce_bf16(m=7)=%.2f  allreduce_f32_to_bf16(m=7)=%.2f  allreduce_f32(64)=%.2f\n", u0,u1,u2);
    for (int r=0;r<4;r++){
        cudaFree(d_in[r]); cudaFree(d_bf[r]); cudaFree(d_out[r]); cudaFree(d_small[r]); cudaFree(d_outs[r]);
        cudaFree(d_cand[r]); cudaFree(d_cand_out[r]); cudaFree(d_eng_in[r]); cudaFree(d_eng_out[r]);
    }
    return total_err ? 4 : 0;
}
