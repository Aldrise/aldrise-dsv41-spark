#include "v2_lean_rdma.cuh"
#include "v2_sp64_attn.cuh"
#include "v2_tma_moe.cuh"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <thread>
#include <vector>

using namespace dsv41_v2;
using aldrise_dsv41::V2RankMap;
using aldrise_dsv41::V2RowPos;

#define CK(a) do { cudaError_t e_ = (a); if (e_ != cudaSuccess) { \
    fprintf(stderr, "line %d %s: %s\n", __LINE__, #a, cudaGetErrorString(e_)); exit(2); } } while (0)

#if defined(__CUDA_ARCH__)
__device__ inline float add_rn_dev(float x, float y) {
    float z; asm("add.rn.f32 %0,%1,%2;" : "=f"(z) : "f"(x), "f"(y)); return z;
}
#else
inline float add_rn_dev(float x, float y) { return x + y; }
#endif
static uint16_t f2bf(float f) { __nv_bfloat16 b = __float2bfloat16_rn(f); uint16_t u; memcpy(&u, &b, 2); return u; }
static uint16_t f2bf_host(float f) {
    uint32_t u; memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 3u;
    u += 0x7fffu + (lsb == 3u);
    return uint16_t(u >> 16);
}
static __host__ __device__ uint32_t mix32(uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; return x ^ (x >> 16);
}
static uint8_t byte_at(int g, int c) {
    uint32_t h = mix32(uint32_t(g) * 2654435761u + uint32_t(c) * 2246822519u + 19u);
    return uint8_t(h >> 24);
}
static float contrib_f(int s, int g, int c) {
    return float(((g * 13 + c * 7 + s * 3) & 7) + 4 * (s + 1)) * 0.125f;
}
static uint16_t contrib_bf(int s, int g, int c) { return f2bf_host(contrib_f(s, g, c)); }

__global__ void fill_rs_tx(__nv_bfloat16* tx, V2RankMap map, int rows, int bands,
                           int loc_pad, int source, int Hval) {
    const int g = blockIdx.y;
    if (g >= rows) return;
    const int width_band = Hval / bands;
    const int total = rows * Hval;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < Hval; idx += gridDim.x * blockDim.x) {
        (void)total;
        const int col = idx;
        const int b = col / width_band;
        const int cib = col - b * width_band;
        float v = float(((g * 13 + col * 7 + source * 3) & 7) + 4 * (source + 1)) * 0.125f;
        size_t off = v2_moe::detail::w2_scatter_bf16_index(map, g, bands, b, loc_pad, width_band, cib);
        tx[off] = __float2bfloat16_rn(v);
    }
}

__global__ void fill_eng_tx(__nv_bfloat16* out, int g, int dim, int source) {
    for (int c = threadIdx.x; c < dim; c += blockDim.x) {
        float v = float(((g * 13 + c * 7 + source * 3) & 7) + 4 * (source + 1)) * 0.125f;
        out[(size_t)g * dim + c] = __float2bfloat16_rn(v);
    }
}

__global__ void publish_bands_kernel(u32* ready, const u32* rv, int bands) {
    if (!threadIdx.x) {
        u32 v = *rv;
        for (int b = 0; b < bands; ++b) {
            __threadfence_system();
            ready[b] = v;
        }
    }
}

__global__ void fill_sp64_win(__nv_bfloat16* win, int rows, int cols, int seed) {
    const int r = blockIdx.x, c = threadIdx.x + blockIdx.y * blockDim.x;
    if (r >= rows || c >= cols) return;
    uint32_t h = mix32(uint32_t(r) * 2654435761u + uint32_t(c) * 40503u + uint32_t(seed) * 977u);
    win[(size_t)r * cols + c] = __float2bfloat16_rn(float(int(h % 33u) - 16) * 0.0625f);
}

static bool parse_map(const char* text, V2RankMap& m) {
    char err[160] = {};
    if (!text) { m = V2RankMap::balanced_map(); return true; }
    bool ok = V2RankMap::parse_weights(text, m, err, sizeof(err));
    if (!ok) fprintf(stderr, "parse '%s' failed: %s\n", text, err);
    return ok;
}

static int test_map_unit(const V2RankMap& m, const char* name) {
    int err = 0;
    int counts[4] = {};
    const int per = m.balanced ? 128 : V2RankMap::PERIOD;
    for (int p = 0; p < per; ++p) {
        int o = m.balanced ? (p & 3) : int(m.owner[p]);
        if (o < 0 || o > 3) ++err;
        else if (!m.balanced && m.lslot[p] != counts[o]) ++err;
        counts[o]++;
    }
    for (int r = 0; r < 4; ++r) {
        if (!m.balanced && counts[r] != int(m.w[r])) ++err;
        if (m.w[r] > V2RankMap::MAXW) ++err;
        for (int s = 0; s < int(m.w[r]) && !m.balanced; ++s) {
            int p = m.inv[r][s];
            if (p < 0 || p >= V2RankMap::PERIOD || m.owner[p] != r || m.lslot[p] != s) ++err;
        }
    }
    for (int rows : {1, 18, 63, 64, 127, 128, 129, 37, 257, 4081, 4096, 15863, 16357, 16384}) {
        int rows_pad = (rows + 3) & ~3;
        int loc_pad = aldrise_dsv41::v2_rank_map_loc_pad(m, rows_pad);
        for (int r = 0; r < 4; ++r) {
            int cnt = m.local_rows(r, rows);
            if (m.local_rows(r, rows_pad) > loc_pad) ++err;
            for (int l = 0; l < cnt; ++l) {
                int g = m.local_to_global(r, l);
                if (g < 0 || g >= rows) { ++err; continue; }
                if (m.global_to_owner(g) != r || m.global_to_local(g) != l) ++err;
            }
        }
        for (int g = 0; g < rows; ++g) {
            int r = m.global_to_owner(g);
            int l = m.global_to_local(g);
            if (l < 0 || l >= m.local_rows(r, rows)) ++err;
            if (m.local_to_global(r, l) != g) ++err;
        }
    }
    printf("[unit] %s: errors=%d w=%d,%d,%d,%d loc@16K=%d,%d,%d,%d loc_pad=%d\n",
           name, err, m.w[0], m.w[1], m.w[2], m.w[3],
           m.local_rows(0, 16384), m.local_rows(1, 16384),
           m.local_rows(2, 16384), m.local_rows(3, 16384),
           aldrise_dsv41::v2_rank_map_loc_pad(m, 16384));
    return err;
}

struct RingLoop {
    Ring* ring[4] = {};
    cudaStream_t st[4] = {};
    std::exception_ptr err[4];
    bool ok = false;
    RingLoop(const V2RankMap& map, const detail::Catalog& ports, int port_base) {
        for (int i = 0; i < 4; ++i) ring[i] = new Ring();
        std::thread th[4];
        const int cycle[4] = {0, 2, 1, 3};
        for (int i = 0; i < 4; ++i) th[i] = std::thread([&, i] {
            try {
                auto cat = ports;
                for (int j = 0; j < 4; ++j) {
                    int edge = ((i & 1) == j / 2) ? i : (i + 3) % 4;
                    cat[j].subnet = 2 * edge + (j & 1);
                }
                int r = cycle[i];
                CK(cudaSetDevice(0));
                CK(cudaStreamCreateWithFlags(&st[r], cudaStreamNonBlocking));
                ring[r]->init(r, "127.0.0.1", port_base, 16 + r, cat, &map);
            } catch (...) { err[i] = std::current_exception(); }
        });
        for (auto& t : th) t.join();
        ok = true;
        for (auto& e : err) if (e) ok = false;
    }
    ~RingLoop() {
        for (int r = 0; r < 4; ++r) {
            if (st[r]) cudaStreamDestroy(st[r]);
            delete ring[r];
        }
    }
};

static int run_ring_tests(const V2RankMap& m, const char* name, RingLoop& rl) {
    int err = 0;
    const int H = dsv41_v2::H;
    for (int rows : {64, 252, 515}) {
        const int rows_pad = (rows + 3) & ~3;
        const int loc_pad = aldrise_dsv41::v2_rank_map_loc_pad(m, rows_pad);
        for (int width : {1024, 4096}) {
            std::vector<uint8_t> txh[4];
            uint8_t* dfull[4] = {};
            for (int r = 0; r < 4; ++r) {
                txh[r].assign((size_t)loc_pad * width, 0);
                for (int g = 0; g < rows; ++g) {
                    if (m.global_to_owner(g) != r) continue;
                    int l = m.global_to_local(g);
                    for (int c = 0; c < width; ++c) txh[r][(size_t)l * width + c] = byte_at(g, c);
                }
                CK(cudaMalloc(&dfull[r], (size_t)rows_pad * width));
                CK(cudaMemset(dfull[r], 0x5a, (size_t)rows_pad * width));
                CK(cudaMemcpyAsync(rl.ring[r]->tx_mr(), txh[r].data(),
                                   (size_t)loc_pad * width, cudaMemcpyHostToDevice, rl.st[r]));
            }
            Ring::AgHandle ah[4];
            for (int r = 0; r < 4; ++r)
                ah[r] = rl.ring[r]->kick_allgather_map(rl.ring[r]->tx_mr(), rows, rows_pad,
                                                       loc_pad, width, rl.st[r], m);
            for (int r = 0; r < 4; ++r)
                rl.ring[r]->finish_allgather(ah[r], dfull[r], rl.st[r]);
            for (int r = 0; r < 4; ++r) CK(cudaStreamSynchronize(rl.st[r]));
            for (int r = 0; r < 4; ++r) {
                std::vector<uint8_t> got((size_t)rows_pad * width);
                CK(cudaMemcpy(got.data(), dfull[r], got.size(), cudaMemcpyDeviceToHost));
                for (int g = 0; g < rows; ++g) {
                    for (int c = 0; c < width; ++c) {
                        if (got[(size_t)g * width + c] != byte_at(g, c)) { ++err; break; }
                    }
                }
                for (int g = rows; g < rows_pad; ++g)
                    for (int c = 0; c < width; ++c)
                        if (got[(size_t)g * width + c] != 0) { ++err; break; }
            }
            printf("[allgather] %s rows=%d width=%d errors=%d\n", name, rows, width, err);
            for (int r = 0; r < 4; ++r) CK(cudaFree(dfull[r]));
        }
    }

    for (int rows : {64, 252, 515}) {
        const int rows_pad = (rows + 3) & ~3;
        const int loc_pad = aldrise_dsv41::v2_rank_map_loc_pad(m, rows_pad);
        for (int bands : {4, 8}) {
            if (bands == 8 && rows != 252) continue;
            __nv_bfloat16* dout[4] = {};
            for (int r = 0; r < 4; ++r) {
                CK(cudaMalloc(&dout[r], (size_t)loc_pad * H * 2));
                CK(cudaMemset(dout[r], 0x11, (size_t)loc_pad * H * 2));
            }
            Direct d[4];
            for (int r = 0; r < 4; ++r) {
                d[r] = rl.ring[r]->begin_rs_map(rows_pad, loc_pad, rows, bands,
                                                rl.st[r], m, 777u + unsigned(bands));
                dim3 grid(128, rows);
                fill_rs_tx<<<grid, 256, 0, rl.st[r]>>>((__nv_bfloat16*)rl.ring[r]->tx_mr(), m,
                                                       rows, bands, loc_pad, r, H);
                CK(cudaGetLastError());
                publish_bands_kernel<<<1, 32, 0, rl.st[r]>>>(d[r].band_ready, d[r].ready_value, bands);
                CK(cudaGetLastError());
            }
            for (int r = 0; r < 4; ++r) rl.ring[r]->finish_rs(d[r], dout[r], rl.st[r]);
            for (int r = 0; r < 4; ++r) CK(cudaStreamSynchronize(rl.st[r]));
            for (int r = 0; r < 4; ++r) {
                const int cnt = m.local_rows(r, rows);
                std::vector<uint16_t> got((size_t)cnt * H);
                if (cnt > 0) CK(cudaMemcpy(got.data(), dout[r], got.size() * 2, cudaMemcpyDeviceToHost));
                for (int l = 0; l < cnt; ++l) {
                    const int g = m.local_to_global(r, l);
                    for (int col = 0; col < H; ++col) {
                        float t = 0.f;
                        for (int s = 0; s < 4; ++s) {
                            float v = contrib_f(s, g, col);
                            t = (s == 0) ? v : add_rn_dev(t, v);
                        }
                        uint16_t want = f2bf(t);
                        if (got[(size_t)l * H + col] != want) { ++err; break; }
                    }
                }
                CK(cudaFree(dout[r]));
            }
            printf("[reduce_rs] %s rows=%d bands=%d errors=%d\n", name, rows, bands, err);
        }
    }

    const int dim = 128;
    for (int rows : {64, 252, 515}) {
        __nv_bfloat16 *din[4] = {}, *dout[4] = {};
        for (int r = 0; r < 4; ++r) {
            std::vector<uint16_t> h((size_t)rows * dim);
            for (int g = 0; g < rows; ++g)
                for (int c = 0; c < dim; ++c)
                    h[(size_t)g * dim + c] = contrib_bf(r, g, c);
            CK(cudaMalloc(&din[r], h.size() * 2));
            CK(cudaMemcpyAsync(din[r], h.data(), h.size() * 2, cudaMemcpyHostToDevice, rl.st[r]));
            int cap = std::max(1, m.local_rows(r, rows));
            CK(cudaMalloc(&dout[r], (size_t)cap * dim * 2));
        }
        std::thread th[4];
        std::exception_ptr te[4];
        for (int r = 0; r < 4; ++r) th[r] = std::thread([&, r] {
            try {
                rl.ring[r]->reduce_scatter_engram(din[r], dout[r], rows, dim, rl.st[r]);
            } catch (...) { te[r] = std::current_exception(); }
        });
        for (auto& t : th) t.join();
        for (auto& e : te) if (e) std::rethrow_exception(e);
        for (int r = 0; r < 4; ++r) CK(cudaStreamSynchronize(rl.st[r]));
        for (int r = 0; r < 4; ++r) {
            int cnt = m.local_rows(r, rows);
            std::vector<uint16_t> got((size_t)cnt * dim);
            if (cnt > 0) CK(cudaMemcpy(got.data(), dout[r], got.size() * 2, cudaMemcpyDeviceToHost));
            for (int l = 0; l < cnt; ++l) {
                int g = m.local_to_global(r, l);
                for (int c = 0; c < dim; ++c) {
                    float t = 0.f;
                    for (int s = 0; s < 4; ++s) {
                        float v = contrib_f(s, g, c);
                        t = (s == 0) ? v : add_rn_dev(t, v);
                    }
                    if (got[(size_t)l * dim + c] != f2bf(t)) { ++err; break; }
                }
            }
            CK(cudaFree(din[r])); CK(cudaFree(dout[r]));
        }
        printf("[engram_rs] %s rows=%d dim=%d errors=%d\n", name, rows, dim, err);
    }
    return err;
}

static int run_sp64_parity(const V2RankMap& m, const char* name,
                           const std::vector<std::vector<uint8_t>>& ref_fp8,
                           const std::vector<std::vector<uint8_t>>& ref_sc, bool write_ref) {
    const int M = 256;
    const int cols = 512, heads = 64;
    const int max_win_rows = M + 128;
    const int freq_rows = 1024;
    int err = 0;
    std::vector<uint8_t> got_fp8[4], got_sc[4];
    for (int r = 0; r < 4; ++r) {
        int lr = m.local_rows(r, M);
        if (lr <= 0) continue;
        std::vector<uint16_t> hq((size_t)lr * heads * cols);
        for (int l = 0; l < lr; ++l) {
            int g = m.local_to_global(r, l);
            for (int h = 0; h < heads; ++h)
                for (int c = 0; c < cols; ++c) {
                    uint32_t x = mix32(uint32_t(g) * 2654435761u + uint32_t(h * cols + c) * 40503u + 7u);
                    hq[(size_t)(l * heads + h) * cols + c] =
                        f2bf_host(float(int(x % 33u) - 16) * 0.0625f);
                }
        }
        std::vector<uint16_t> hwin((size_t)max_win_rows * cols);
        for (int p = 0; p < max_win_rows; ++p)
            for (int c = 0; c < cols; ++c) {
                uint32_t x = mix32(uint32_t(p) * 2246822519u + uint32_t(c) * 3266489917u + 11u);
                hwin[(size_t)p * cols + c] = f2bf_host(float(int(x % 33u) - 16) * 0.0625f);
            }
        std::vector<uint16_t> hcache((size_t)M * cols);
        for (int p = 0; p < M; ++p)
            for (int c = 0; c < cols; ++c) {
                uint32_t x = mix32(uint32_t(p) * 668265263u + uint32_t(c) * 374761393u + 23u);
                hcache[(size_t)p * cols + c] = f2bf_host(float(int(x % 33u) - 16) * 0.0625f);
            }
        std::vector<int32_t> hids((size_t)lr * 512);
        for (int l = 0; l < lr; ++l) {
            int g = m.local_to_global(r, l);
            int vis = std::min(M, g + 1);
            for (int j = 0; j < 512; ++j) {
                uint32_t x = mix32(uint32_t(g) * 7919u + uint32_t(j) * 104729u + 31u);
                hids[(size_t)l * 512 + j] = (j < 64 && vis > 0) ? int(x % uint32_t(vis)) : -1;
            }
        }
        std::vector<float> hsink(heads);
        for (int i = 0; i < heads; ++i)
            hsink[i] = float(int(mix32(uint32_t(i) * 911u + 5u) % 2001u) - 1000) * 0.001f;
        std::vector<float> hfreq((size_t)freq_rows * 64);
        for (int p = 0; p < freq_rows; ++p)
            for (int i = 0; i < 32; ++i) {
                float ang = float(p) * powf(0.5f, float(2 * i) / 64.0f);
                hfreq[(size_t)p * 64 + 2 * i] = cosf(ang);
                hfreq[(size_t)p * 64 + 2 * i + 1] = sinf(ang);
            }
        uint16_t *dq, *dwin, *dcache;
        int32_t* dids; float *dsink, *dfreq; uint8_t *dfp8, *dsc;
        size_t qbytes = hq.size() * 2, fp8bytes = (size_t)lr * heads * cols;
        size_t scbytes = (size_t)lr * heads * 16;
        CK(cudaMalloc(&dq, qbytes));
        CK(cudaMalloc(&dwin, hwin.size() * 2));
        CK(cudaMalloc(&dcache, hcache.size() * 2));
        CK(cudaMalloc(&dids, hids.size() * 4));
        CK(cudaMalloc(&dsink, hsink.size() * 4));
        CK(cudaMalloc(&dfreq, hfreq.size() * 4));
        CK(cudaMalloc(&dfp8, fp8bytes));
        CK(cudaMalloc(&dsc, scbytes));
        CK(cudaMemcpy(dq, hq.data(), qbytes, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dwin, hwin.data(), hwin.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dcache, hcache.data(), hcache.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dids, hids.data(), hids.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dsink, hsink.data(), hsink.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dfreq, hfreq.data(), hfreq.size() * 4, cudaMemcpyHostToDevice));
        V2RowPos rp = aldrise_dsv41::v2_row_pos_for(m, 0, r, r, 4);
        auto se = sp64::sparse_attn_p64_fused_fp8_map<false, true>(
            (const __nv_bfloat16*)dq, (const __nv_bfloat16*)dwin, (const __nv_bfloat16*)dcache,
            dids, dsink, dfreq, lr, rp, dfp8, dsc, nullptr, 0);
        if (se != cudaSuccess) { fprintf(stderr, "sp64 launch: %s\n", cudaGetErrorString(se)); exit(2); }
        got_fp8[r].resize(fp8bytes);
        got_sc[r].resize(scbytes);
        CK(cudaMemcpy(got_fp8[r].data(), dfp8, fp8bytes, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(got_sc[r].data(), dsc, scbytes, cudaMemcpyDeviceToHost));
        for (int l = 0; l < lr; ++l) {
            int g = m.local_to_global(r, l);
            const uint8_t* fp = &got_fp8[r][(size_t)l * heads * cols];
            const uint8_t* sc = &got_sc[r][(size_t)l * heads * 16];
            if (write_ref) {
                memcpy(const_cast<uint8_t*>(ref_fp8[g].data()), fp, (size_t)heads * cols);
                memcpy(const_cast<uint8_t*>(ref_sc[g].data()), sc, (size_t)heads * 16);
            } else {
                if (memcmp(ref_fp8[g].data(), fp, (size_t)heads * cols) != 0) ++err;
                if (memcmp(ref_sc[g].data(), sc, (size_t)heads * 16) != 0) ++err;
            }
        }
        CK(cudaFree(dq)); CK(cudaFree(dwin)); CK(cudaFree(dcache)); CK(cudaFree(dids));
        CK(cudaFree(dsink)); CK(cudaFree(dfreq)); CK(cudaFree(dfp8)); CK(cudaFree(dsc));
    }
    printf("[sp64_attn] %s: row_diffs=%d\n", name, err);
    return err;
}

int main() {
    setenv("DSV41_V2_RING_LOOPBACK", "1", 1);
    int total_err = 0;
    V2RankMap bal, a1, a2, a3, a4;
    if (!parse_map(nullptr, bal) || !parse_map("17,17,17,13", a1) ||
        !parse_map("17,17,16,14", a2) || !parse_map("33,33,33,29", a3) ||
        !parse_map("33333329", a4)) return 2;
    total_err += test_map_unit(bal, "16,16,16,16");
    total_err += test_map_unit(a1, "17,17,17,13");
    total_err += test_map_unit(a2, "17,17,16,14");
    total_err += test_map_unit(a3, "33,33,33,29");
    total_err += test_map_unit(a4, "33333329");
    for (int p = 0; p < V2RankMap::PERIOD; ++p) {
        if (a3.owner[p] != a4.owner[p] || a3.lslot[p] != a4.lslot[p]) ++total_err;
    }
    {
        V2RankMap b64, dbl;
        char e[160] = {};
        if (!V2RankMap::parse_weights("16161616", b64, e, sizeof(e)) ||
            !V2RankMap::parse_weights("34,34,34,26", dbl, e, sizeof(e))) return 2;
        for (int p = 0; p < V2RankMap::PERIOD; ++p)
            if (dbl.owner[p] != a1.owner[p] || dbl.lslot[p] != a1.lslot[p]) ++total_err;
        (void)b64;
    }

    const int M = 256, heads = 64, cols = 512;
    std::vector<std::vector<uint8_t>> ref_fp8(M), ref_sc(M);
    for (int g = 0; g < M; ++g) {
        ref_fp8[g].resize((size_t)heads * cols);
        ref_sc[g].resize((size_t)heads * 16);
    }
    total_err += run_sp64_parity(bal, "16,16,16,16", ref_fp8, ref_sc, true);
    total_err += run_sp64_parity(a1, "17,17,17,13", ref_fp8, ref_sc, false);
    total_err += run_sp64_parity(a2, "17,17,16,14", ref_fp8, ref_sc, false);
    total_err += run_sp64_parity(a3, "33,33,33,29", ref_fp8, ref_sc, false);

    auto ports = detail::discover();
    std::sort(ports.begin(), ports.end(), [](auto a, auto b) { return a.subnet < b.subnet; });
    const int port0 = 36000 + int(getpid() % 8000);
    struct Case { const V2RankMap* m; const char* name; };
    Case cases[4] = {{&bal, "16,16,16,16"}, {&a1, "17,17,17,13"}, {&a2, "17,17,16,14"}, {&a3, "33,33,33,29"}};
    for (int ci = 0; ci < 4; ++ci) {
        RingLoop rl(*cases[ci].m, ports, port0 + ci * 8);
        if (!rl.ok) { fprintf(stderr, "ring init failed for %s\n", cases[ci].name); return 2; }
        total_err += run_ring_tests(*cases[ci].m, cases[ci].name, rl);
    }
    printf("V2 RANK MAP SUITE %s errors=%d\n", total_err ? "FAIL" : "PASS", total_err);
    return total_err ? 1 : 0;
}
