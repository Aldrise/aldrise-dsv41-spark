// ALDRISE DSV41 V2 unified end-to-end verification (Spark 1).
// 1. Single-copy packed W1/W3/W2: v2_tma_moe prefill + v2_decode_moe decode
//    (M=1,4,6,16 + device Plan + CUDA Graph replay) vs independent FP32 oracle.
// 2. MXFP4 Higham CSA2 indexer vs legacy select_index_rows on strided rows.
#include "v2_decode_moe.cuh"
#include "v2_mxfp4_index.cuh"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace v2_moe;
using namespace v2_decode_moe;
using U8 = uint8_t;
using BF = __nv_bfloat16;
namespace v2_prefill_detail {
struct Route48 { int32_t ids[6]; float w[6]; };
static_assert(sizeof(Route48) == 48);
}
#define CHECK(a)                                                                     \
    do {                                                                             \
        cudaError_t _e = (a);                                                        \
        if (_e != cudaSuccess) {                                                     \
            fprintf(stderr, "line %d %s - %s\n", __LINE__, #a, cudaGetErrorString(_e)); \
            exit(2);                                                                 \
        }                                                                            \
    } while (0)
static void require(bool ok, const char* what) {
    if (!ok) { fprintf(stderr, "FAIL: %s\n", what); exit(2); }
}

// ---------------- Part 1: unified Module 3 / Module 1 MoE ----------------
namespace moe_test {
constexpr int MaxM = 64;
template <class T> T* alloc(size_t n) {
    T* p = nullptr;
    CHECK(cudaMalloc(&p, n * sizeof(T)));
    return p;
}
template <class T> void upload(T* dst, const T* src, size_t n) {
    CHECK(cudaMemcpy(dst, src, n * sizeof(T), cudaMemcpyHostToDevice));
}
template <class T> std::vector<T> readback(const T* p, size_t n) {
    std::vector<T> v(n);
    CHECK(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    return v;
}
__device__ uint32_t mix32(uint32_t a) {
    a = (a ^ (a >> 16)) * 0x7feb352du;
    a = (a ^ (a >> 15)) * 0x846ca68bu;
    return a ^ (a >> 16);
}
template <int N> __global__ void generate(uint32_t* w, U8* s, int seed) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t h = mix32(i + N + seed);
    #pragma unroll
    for (int j = 0; j < 4; j++) w[4 * i + j] = mix32(h + j);
    int m = (mix32((i + seed) / N) % 8 == 0);
    int mask = m == 0 ? 1 : m == 1 ? 3 : 7;
    s[i] = (m == 3 ? 113 : 119) + (h & mask);
}
struct Inputs {
    U8 *x = nullptr, *xs = nullptr;
    float* shared = nullptr;
};
void make_inputs(Inputs& p) {
    std::mt19937 rng(9871);
    std::normal_distribution<float> norm;
    std::vector<U8> x(moe_test::MaxM * H), xs(moe_test::MaxM * N13);
    std::vector<float> shared(moe_test::MaxM * H);
    for (int i = 0; i < moe_test::MaxM * N13; i++) {
        float a[32], v = 0;
        for (int j = 0; j < 32; j++) {
            shared[i * 32 + j] = 0.001f * norm(rng);
            a[j] = float(BF(norm(rng)));
            v = std::max(v, std::abs(a[j]));
        }
        int e = int(ceilf(log2f(std::max(v, 1e-4f) / 448.f)));
        xs[i] = e + 127;
        for (int j = 0; j < 32; j++)
            x[i * 32 + j] = __nv_cvt_float_to_fp8(ldexpf(a[j], -e), __NV_SATFINITE, __NV_E4M3);
    }
    p.x = alloc<U8>(x.size());
    p.xs = alloc<U8>(xs.size());
    p.shared = alloc<float>(shared.size());
    upload(p.x, x.data(), x.size());
    upload(p.xs, xs.data(), xs.size());
    upload(p.shared, shared.data(), shared.size());
}
struct Raw { U8 *w1, *w3, *w2, *s1, *s3, *s2; };
__device__ float exponent(U8 b) {
    if (b == 255) return __int_as_float(0x7fc00000);
    return ldexpf(1.f, int(b) - 127);
}
__device__ float raw_fp4(int u) {
    float m = (u & 7) == 0 ? 0.f : (u & 7) == 1 ? .5f : (u & 7) == 2 ? 1.f
            : (u & 7) == 3 ? 1.5f : (u & 7) == 4 ? 2.f : (u & 7) == 5 ? 3.f
            : (u & 7) == 6 ? 4.f : 6.f;
    return u & 8 ? -m : m;
}
__device__ float raw_fp8(int u) {
    int e = (u >> 3) & 15;
    float m = ldexpf(float((u & 7) + (e ? 8 : 0)), (e > 1 ? e : 1) - 10);
    return u & 128 ? -m : m;
}
template <int K>
__device__ float scalar_dot(const U8* w, const U8* s, const U8* x, const U8* xs, int row, int token) {
    float sum = 0;
    for (int b = 0; b < K / 32; b++) {
        int j = row * (K / 32) + b, i = token * (K / 32) + b;
        float sw = exponent(s[j]), sx = exponent(xs[i]);
        #pragma unroll 4
        for (int k = 0; k < 32; k++) {
            int u = (w[j * 16 + k / 2] >> (4 * (k & 1))) & 15;
            float wv = raw_fp4(u) * sw, xv = raw_fp8(x[i * 32 + k]) * sx;
            sum = __fmaf_rn(wv, xv, sum);
        }
    }
    return sum;
}
struct Pairs { int expert[384], by_token[384]; };
__global__ void ref_gate(Params p, Raw raw, const Pairs* pairs, U8* y, U8* ys, float* rw) {
    int q = blockIdx.y, t = p.plan->token[q], e = pairs->expert[q];
    int h = blockIdx.x * 128 + threadIdx.x;
    __shared__ float vals[128];
    if (h < I) {
        float a = scalar_dot<H>(raw.w1, raw.s1, p.x, p.xs, e * I + h, t);
        float b = scalar_dot<H>(raw.w3, raw.s3, p.x, p.xs, e * I + h, t);
        float g = fminf(10.f, float(BF(a))), u = fminf(10.f, fmaxf(-10.f, float(BF(b))));
        vals[threadIdx.x] = float(BF(g / (1.f + expf(-g)) * u * rw[q]));
    }
    __syncthreads();
    if (h < I && threadIdx.x % 32 == 0) {
        float maxv = 1e-4f;
        for (int j = 0; j < 32; j++) maxv = fmaxf(maxv, fabsf(vals[threadIdx.x + j]));
        uint32_t v = __float_as_uint(maxv * (1.f / 448.f));
        int ex = min(254, int(v >> 23) + int((v & 0x7fffff) != 0));
        ys[q * N2 + h / 32] = ex;
        for (int j = 0; j < 32; j++)
            y[q * I + h + j] = __nv_cvt_float_to_fp8(vals[threadIdx.x + j] / exponent(ex),
                                                      __NV_SATFINITE, __NV_E4M3);
    }
}
__global__ void ref_down(const U8* w2, const U8* s2, const U8* y, const U8* ys,
                         const Pairs* pairs, const float* rw, const float* shared, int M,
                         BF* out) {
    int h = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    float total = 0.f;
    for (int j = 0; j < TopK; j++) {
        int q = pairs->by_token[t * TopK + j], e = pairs->expert[q];
        total = __fadd_rn(total, scalar_dot<I>(w2, s2, y, ys, e * H + h, q));
    }
    int idx = t * H + h;
    out[idx] = BF(__fadd_rn(total, shared[idx]));
}
struct Reference { std::vector<U8> y, ys; std::vector<BF> out; };
Reference make_reference(const Plan& host, const Pairs& pairs, Raw r, const Inputs& in,
                         int M, cudaStream_t s) {
    Pairs* dmap = alloc<Pairs>(1);
    upload(dmap, &pairs, 1);
    U8* dy = alloc<U8>(moe_test::MaxM * TopK * I);
    U8* dys = alloc<U8>(moe_test::MaxM * TopK * N2);
    BF* dout = alloc<BF>(moe_test::MaxM * H);
    std::vector<float> rw(M * TopK);
    for (int i = 0; i < host.tiles(); i++) {
        Group g = host.groups[i];
        for (int k = g.begin; k < g.begin + g.count; k++) rw[k] = host.route[k];
    }
    float* drw = alloc<float>(M * TopK);
    upload(drw, rw.data(), rw.size());
    Params p{};
    p.x = in.x; p.xs = in.xs; p.shared = in.shared; p.m = M;
    Plan* dplan = alloc<Plan>(1);
    upload(dplan, &host, 1);
    p.plan = dplan;
    ref_gate<<<dim3((I + 127) / 128, M * TopK), 128, 0, s>>>(p, r, dmap, dy, dys, drw);
    ref_down<<<dim3(H / 128, M), 128, 0, s>>>(r.w2, r.s2, dy, dys, dmap, drw, in.shared, M, dout);
    CHECK(cudaStreamSynchronize(s));
    Reference out;
    out.y = readback(dy, (size_t)M * TopK * I);
    out.ys = readback(dys, (size_t)M * TopK * N2);
    out.out = readback(dout, (size_t)M * H);
    cudaFree(dmap); cudaFree(dy); cudaFree(dys); cudaFree(dout); cudaFree(drw); cudaFree(dplan);
    return out;
}
Plan make_plan(int m, int n, int seed) {
    std::mt19937 rng(seed);
    Plan p{};
    int ids[E];
    std::iota(ids, ids + E, 0);
    std::shuffle(ids, ids + E, rng);
    std::vector<int> v[E];
    for (int t = 0; t < m; t++)
        for (int j = 0; j < TopK; j++) {
            int q = TopK * t + j, e;
            do {
                int i = q < n ? q : int(rng() % n);
                e = ids[i];
            } while (!v[e].empty() && v[e].back() == t);
            v[e].push_back(t);
        }
    int q = 0;
    for (int e = 0; e < E; e++)
        if (!v[e].empty()) {
            require(p.append(e, q, int(v[e].size())), "plan append");
            for (int t : v[e]) {
                p.token[q] = t;
                p.route[q++] = 0.1f + 0.0003f * float(rng() % 450);
            }
        }
    require(p.finish(m), "plan finish");
    return p;
}
void plan_to_routes(const Plan& p, int m, v2_prefill_detail::Route48* routes) {
    std::memset(routes, 0, sizeof(v2_prefill_detail::Route48) * m);
    int seen[moe_test::MaxM] = {};
    for (int i = 0; i < p.tiles(); i++) {
        Group g = p.groups[i];
        for (int k = g.begin; k < g.begin + g.count; k++) {
            int t = p.token[k];
            int j = seen[t]++;
            require(j < TopK, "route ordinal");
            routes[t].ids[j] = g.expert;
            routes[t].w[j] = p.route[k];
        }
    }
}
struct TestCase { const char* name; int m, n, seed; Plan plan; Pairs pairs; Reference ref; };
} // namespace moe_test

// Device Plan builder identical to engine's k_v2_build_decode_plan.
__global__ void k_test_build_plan(Plan* __restrict__ plan,
                                  const v2_prefill_detail::Route48* __restrict__ routes, int m) {
    const int tid = threadIdx.x;
    __shared__ int counts[E], cursor[E];
    if (tid < E) counts[tid] = 0;
    __syncthreads();
    const int pairs = m * TopK;
    for (int p = tid; p < pairs; p += blockDim.x) {
        int t = p / TopK, j = p % TopK;
        int e = routes[t].ids[j];
        if (e >= 0 && e < E) atomicAdd(&counts[e], 1);
    }
    __syncthreads();
    if (tid == 0) {
        int off = 0;
        for (int e = 0; e < E; ++e) { cursor[e] = off; off += counts[e]; }
        plan->active = 0;
        plan->tile_count = 0;
    }
    __syncthreads();
    for (int p = tid; p < pairs; p += blockDim.x) {
        int t = p / TopK, j = p % TopK;
        int e = routes[t].ids[j];
        if (e >= 0 && e < E) {
            int slot = atomicAdd(&cursor[e], 1);
            plan->token[slot] = t;
            plan->route[slot] = routes[t].w[j];
        }
    }
    __syncthreads();
    if (tid == 0) {
        int off = 0;
        for (int e = 0; e < E; ++e) {
            int c = counts[e];
            if (c > 0) { plan->append(e, off, c); off += c; }
        }
        plan->finish(m);
    }
}

template <int N>
static ScaleTable encode_table(const U8* src, const U8* up, cudaStream_t stream) {
    using C = v2_decode_moe::Codec<N>;
    U8* arena = moe_test::alloc<U8>((size_t)E * C::cap);
    int* next = moe_test::alloc<int>(E);
    CHECK(v2_decode_moe::prepare_scales<N>(arena, src, up, next, nullptr, stream));
    CHECK(cudaStreamSynchronize(stream));
    auto words = moe_test::readback(next, E);
    int stride = C::fixed + 4 * (*std::max_element(words.begin(), words.end()));
    require(stride <= C::cap, "scale stride");
    U8* dst = moe_test::alloc<U8>((size_t)E * stride);
    CHECK(cudaMemcpy2DAsync(dst, stride, arena, C::cap, stride, E, cudaMemcpyDeviceToDevice, stream));
    cudaFree(arena); cudaFree(next);
    return {dst, stride};
}

static double dequant_cos(const std::vector<U8>& a, const std::vector<U8>& as,
                          const std::vector<U8>& b, const std::vector<U8>& bs) {
    double ab = 0, aa = 0, bb = 0;
    auto e4 = [](U8 u) {
        __half h = __nv_cvt_fp8_to_halfraw(u, __NV_E4M3);
        return __half2float(h);
    };
    for (size_t i = 0; i < a.size(); i++) {
        double x = e4(a[i]) * ldexp(1.0, int(as[i / 32]) - 127);
        double y = e4(b[i]) * ldexp(1.0, int(bs[i / 32]) - 127);
        ab += x * y; aa += x * x; bb += y * y;
    }
    return ab / std::sqrt(aa * bb);
}

static void run_moe_test() {
    cudaStream_t stream;
    CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    moe_test::Raw r;
    const size_t matrix = (size_t)E * I * H / 2;
    const size_t s13 = (size_t)E * I * N13, s2 = (size_t)E * H * N2;
    r.w1 = moe_test::alloc<U8>(matrix); r.w3 = moe_test::alloc<U8>(matrix);
    r.w2 = moe_test::alloc<U8>(matrix);
    r.s1 = moe_test::alloc<U8>(s13); r.s3 = moe_test::alloc<U8>(s13);
    r.s2 = moe_test::alloc<U8>(s2);
    moe_test::generate<N13><<<(int)(E * I * N13 / 256), 256>>>(reinterpret_cast<uint32_t*>(r.w1), r.s1, 101);
    moe_test::generate<N13><<<(int)(E * I * N13 / 256), 256>>>(reinterpret_cast<uint32_t*>(r.w3), r.s3, 202);
    moe_test::generate<N2><<<(int)(E * H * N2 / 256), 256>>>(reinterpret_cast<uint32_t*>(r.w2), r.s2, 303);
    CHECK(cudaDeviceSynchronize());
    moe_test::Inputs in;
    moe_test::make_inputs(in);

    std::vector<moe_test::TestCase> cases;
    auto add_case = [&](const char* name, int m, int n, int seed) {
        moe_test::TestCase tc;
        tc.name = name; tc.m = m; tc.n = n; tc.seed = seed;
        tc.plan = moe_test::make_plan(m, n, seed);
        int seen[64] = {};
        for (int i = 0; i < tc.plan.tiles(); i++) {
            auto g = tc.plan.groups[i];
            for (int k = g.begin; k < g.begin + g.count; k++) {
                int t = tc.plan.token[k];
                tc.pairs.expert[k] = g.expert;
                tc.pairs.by_token[TopK * t + seen[t]++] = k;
            }
        }
        tc.ref = moe_test::make_reference(tc.plan, tc.pairs, r, in, m, stream);
        cases.push_back(std::move(tc));
    };
    add_case("M1", 1, 6, 1007);
    add_case("M4", 4, 18, 1019);
    add_case("M6", 6, 24, 1025);
    add_case("M16", 16, 42, 1043);
    add_case("M6_changed", 6, 7, 712);

    // Pack one layer of W1/W3/W2 once (single copy) + lossless decode scales.
    U8* w1p = moe_test::alloc<U8>(matrix);
    U8* w3p = moe_test::alloc<U8>(matrix);
    U8* w2p = moe_test::alloc<U8>(matrix);
    U8* s1tma = moe_test::alloc<U8>(s13);
    U8* s3tma = moe_test::alloc<U8>(s13);
    CHECK(v2_moe::pack_w13(r.w1, r.s1, w1p, s1tma, stream));
    CHECK(v2_moe::pack_w13(r.w3, r.s3, w3p, s3tma, stream));
    CHECK(v2_moe::pack_w2(r.w2, w2p, stream));
    ScaleTable z13 = encode_table<N13>(r.s1, r.s3, stream);
    ScaleTable z2 = encode_table<N2>(r.s2, nullptr, stream);
    CHECK(cudaStreamSynchronize(stream));
    // Raw source copy can be freed: only the three packed matrices remain.
    cudaFree(r.w1); cudaFree(r.w3); cudaFree(r.w2);
    cudaFree(r.s1); cudaFree(r.s3); cudaFree(r.s2);
    fprintf(stderr, "[test] single-copy packed weights resident: %.3f GiB\n",
            3.0 * double(matrix) / (1024.0 * 1024.0 * 1024.0));

    // ---- Prefill v2_tma_moe W13 check against the same FP32 oracle ----
    {
        auto& tc = cases[2]; // M=6
        v2_moe::W13Maps maps{};
        CHECK(v2_moe::prepare_w13(maps, w1p, s1tma, w3p, s3tma));
        std::vector<v2_moe::Tile> tiles;
        std::vector<int> tokens(tc.m * TopK);
        std::vector<float> weights(tc.m * TopK);
        for (int i = 0; i < tc.plan.tiles(); i++) {
            auto g = tc.plan.groups[i];
            tiles.push_back({g.expert, g.begin, g.count});
            for (int k = g.begin; k < g.begin + g.count; k++) {
                tokens[k] = tc.plan.token[k];
                weights[k] = tc.plan.route[k];
            }
        }
        v2_moe::Tile* dt = moe_test::alloc<v2_moe::Tile>(tiles.size());
        int* dtok = moe_test::alloc<int>(tokens.size());
        float* dw = moe_test::alloc<float>(weights.size());
        moe_test::upload(dt, tiles.data(), tiles.size());
        moe_test::upload(dtok, tokens.data(), tokens.size());
        moe_test::upload(dw, weights.data(), weights.size());
        U8* dy = moe_test::alloc<U8>((size_t)tc.m * TopK * I);
        U8* dys = moe_test::alloc<U8>((size_t)tc.m * TopK * N2);
        CHECK(v2_moe::launch_v2_tma_w13(maps, in.x, in.xs, dt, (int)tiles.size(), dtok, dw,
                                        dy, dys, stream));
        CHECK(cudaStreamSynchronize(stream));
        auto y = moe_test::readback(dy, (size_t)tc.m * TopK * I);
        auto ys = moe_test::readback(dys, (size_t)tc.m * TopK * N2);
        double cos = dequant_cos(y, ys, tc.ref.y, tc.ref.ys);
        int byte_diff = 0;
        for (size_t i = 0; i < y.size(); i++) byte_diff += y[i] != tc.ref.y[i];
        printf("[test] v2_tma_moe prefill M=6 W13: cos=%.9f bytes_diff=%d/%zu\n",
               cos, byte_diff, y.size());
        require(cos >= 0.99999, "v2_tma_moe prefill cosine");
        cudaFree(dt); cudaFree(dtok); cudaFree(dw); cudaFree(dy); cudaFree(dys);
    }

    // ---- Direct-MR W2 bands=4 vs bands=8 bit-exact check ----
    {
        const int m = 128; // 128 global rows, 6 experts x 128 pairs
        U8* wy = moe_test::alloc<U8>((size_t)m * TopK * I);
        U8* dys = moe_test::alloc<U8>((size_t)m * TopK * 18);
        U8* dws = moe_test::alloc<U8>((size_t)E * H * 18);
        {
            std::vector<U8> hy(wy ? (size_t)m * TopK * I : 0), hys((size_t)m * TopK * 18),
                            hws((size_t)E * H * 18);
            for (size_t i = 0; i < hy.size(); ++i) hy[i] = U8(0x20 | ((i * 2654435761u) >> 27) & 0x1f);
            for (size_t i = 0; i < hys.size(); ++i) hys[i] = U8(120 + (i & 7));
            for (size_t i = 0; i < hws.size(); ++i) hws[i] = U8(120 + ((i * 40503u) & 7));
            moe_test::upload(wy, hy.data(), hy.size());
            moe_test::upload(dys, hys.data(), hys.size());
            moe_test::upload(dws, hws.data(), hws.size());
        }
        std::vector<v2_moe::Tile> tiles;
        std::vector<int> pair(m * TopK);
        for (int e = 0; e < TopK; ++e) {
            tiles.push_back({e, e * m, m});
            for (int t = 0; t < m; ++t) pair[e * m + t] = t * TopK + e;
        }
        v2_moe::Tile* dtiles = moe_test::alloc<v2_moe::Tile>(tiles.size());
        int* dpair = moe_test::alloc<int>(pair.size());
        int* dnt = moe_test::alloc<int>(1);
        moe_test::upload(dtiles, tiles.data(), tiles.size());
        moe_test::upload(dpair, pair.data(), pair.size());
        int nt_host = (int)tiles.size();
        moe_test::upload(dnt, &nt_host, 1);
        float* dtmp = moe_test::alloc<float>((v2_moe::scratch_bytes(m) + 3) / 4 + 32);
        BF* mr4 = moe_test::alloc<BF>((size_t)m * H);
        BF* mr8 = moe_test::alloc<BF>((size_t)m * H);
        u32* dready = moe_test::alloc<u32>(16);
        v2_moe::W2Maps maps{};
        CHECK(v2_moe::prepare_w2(maps, wy, w2p, m));
        CHECK(v2_moe::launch_v2_directmr_w2_dev(maps, dys, dws, dtiles, dnt, dpair, m,
                                                nullptr, dtmp, mr4, dready, 77u, 4, stream, nullptr));
        CHECK(v2_moe::launch_v2_directmr_w2_dev(maps, dys, dws, dtiles, dnt, dpair, m,
                                                nullptr, dtmp, mr8, dready, 77u, 8, stream, nullptr));
        CHECK(cudaStreamSynchronize(stream));
        auto a = moe_test::readback(mr4, (size_t)m * H);
        auto b = moe_test::readback(mr8, (size_t)m * H);
        size_t diff = 0, nz = 0;
        for (int owner = 0; owner < 4; ++owner)
            for (int t = 0; t < m / 4; ++t)
                for (int col = 0; col < H; ++col) {
                    int b4 = col / (H / 4), c4 = col % (H / 4);
                    int b8 = col / (H / 8), c8 = col % (H / 8);
                    size_t i4 = (size_t)((owner * 4 + b4) * (m / 4) + t) * (H / 4) + c4;
                    size_t i8 = (size_t)((owner * 8 + b8) * (m / 4) + t) * (H / 8) + c8;
                    diff += a[i4] != b[i8];
                    nz += a[i4] != __float2bfloat16(0.f);
                }
        printf("[test] directmr W2 bands=4 vs8: bf16_diff=%zu/%zu nonzero=%zu\n", diff, (size_t)m * H, nz);
        require(diff == 0 && nz > 0, "directmr W2 bands exact");
        cudaFree(wy); cudaFree(dys); cudaFree(dws); cudaFree(dtiles); cudaFree(dpair);
        cudaFree(dnt); cudaFree(dtmp); cudaFree(mr4); cudaFree(mr8); cudaFree(dready);
    }

    // ---- Decode v2_decode_moe + CUDA Graph replay with device Plan ----
    {
        U8* dy = moe_test::alloc<U8>((size_t)moe_test::MaxM * TopK * I);
        U8* dys = moe_test::alloc<U8>((size_t)moe_test::MaxM * TopK * N2);
        BF* dout = moe_test::alloc<BF>((size_t)moe_test::MaxM * H);
        Plan* dplan = moe_test::alloc<Plan>(1);
        v2_prefill_detail::Route48* droutes = moe_test::alloc<v2_prefill_detail::Route48>(moe_test::MaxM);
        for (size_t ci = 0; ci < 4; ++ci) {
            auto& tc = cases[ci];
            std::vector<v2_prefill_detail::Route48> routes(tc.m);
            moe_test::plan_to_routes(tc.plan, tc.m, routes.data());
            moe_test::upload(droutes, routes.data(), routes.size());
            Params p{};
            p.w1_packed = w1p; p.w3_packed = w3p; p.w2_packed = w2p;
            p.z13 = z13; p.z2 = z2; p.plan = dplan;
            p.x = in.x; p.xs = in.xs; p.y = dy; p.ys = dys;
            p.shared = in.shared; p.out = dout; p.m = tc.m;
            CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            k_test_build_plan<<<1, 512, 0, stream>>>(dplan, droutes, tc.m);
            CHECK(cudaGetLastError());
            CHECK(v2_decode_moe::launch_v2_decode_moe(p, stream));
            cudaGraph_t g = nullptr;
            CHECK(cudaStreamEndCapture(stream, &g));
            cudaGraphExec_t exec = nullptr;
            CHECK(cudaGraphInstantiate(&exec, g, 0));
            std::vector<BF> first;
            int repeats = 0;
            for (int rep = 0; rep < 3; ++rep) {
                CHECK(cudaMemsetAsync(dout, 0x55 + rep, (size_t)tc.m * H * sizeof(BF), stream));
                CHECK(cudaMemsetAsync(dy, 0xaa + rep, (size_t)tc.m * TopK * I, stream));
                CHECK(cudaMemsetAsync(dys, 0xa5 + rep, (size_t)tc.m * TopK * N2, stream));
                CHECK(cudaGraphLaunch(exec, stream));
                CHECK(cudaStreamSynchronize(stream));
                auto out = moe_test::readback(dout, (size_t)tc.m * H);
                if (rep == 0) first = out;
                else if (out != first) ++repeats;
            }
            int diff = 0;
            double ab = 0, aa = 0, bb = 0;
            for (size_t i = 0; i < first.size(); i++) {
                diff += first[i] != tc.ref.out[i];
                double a = float(first[i]), b = float(tc.ref.out[i]);
                ab += a * b; aa += a * a; bb += b * b;
            }
            double cos = ab / std::sqrt(aa * bb);
            printf("[test] v2_decode_moe %s M=%d: repeats=%d bf16_diff=%d/%zu cos=%.9f\n",
                   tc.name, tc.m, repeats, diff, first.size(), cos);
            require(repeats == 0 && cos >= 0.99999 && diff == 0, "v2_decode_moe match");
            if (ci == 2) {
                // Replay the SAME graph after updating routes on-device (24 -> 7 experts).
                auto& changed = cases[4];
                std::vector<v2_prefill_detail::Route48> cr(changed.m);
                moe_test::plan_to_routes(changed.plan, changed.m, cr.data());
                moe_test::upload(droutes, cr.data(), cr.size());
                CHECK(cudaMemsetAsync(dout, 0x33, (size_t)changed.m * H * sizeof(BF), stream));
                CHECK(cudaGraphLaunch(exec, stream));
                CHECK(cudaStreamSynchronize(stream));
                auto out = moe_test::readback(dout, (size_t)changed.m * H);
                int cdiff = 0;
                for (size_t i = 0; i < out.size(); i++) cdiff += out[i] != changed.ref.out[i];
                printf("[test] v2_decode_moe same graph active 24->7: bf16_diff=%d/%zu\n",
                       cdiff, out.size());
                require(cdiff == 0, "v2_decode_moe changed-route replay");
            }
            CHECK(cudaGraphExecDestroy(exec));
            CHECK(cudaGraphDestroy(g));
        }
        cudaFree(dy); cudaFree(dys); cudaFree(dout); cudaFree(dplan); cudaFree(droutes);
    }
    cudaFree(w1p); cudaFree(w3p); cudaFree(w2p);
    cudaFree(s1tma); cudaFree(s3tma);
    cudaFree(const_cast<U8*>(z13.data)); cudaFree(const_cast<U8*>(z2.data));
    cudaFree(in.x); cudaFree(in.xs); cudaFree(in.shared);
    cudaStreamDestroy(stream);
}

namespace aldrise_dsv41 {
cudaError_t v2_test_select_index_rows(int layer_id, int ratio, int max_seq_len, int first,
                                      int local_valid, int rank, int mask_bytes, bool index_bound,
                                      const __nv_bfloat16* iq, const float* iw,
                                      const __nv_bfloat16* ik, float* scores, size_t score_words,
                                      uint8_t* cand_mask, uint8_t* cand_local, int32_t* topk,
                                      void* scratch, size_t scratch_bytes, cudaStream_t s);
}

static BF idx_grid(int nib) {
    static const float mag[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    int n = nib & 15;
    float v = mag[n & 7];
    return BF((n & 8) ? -v : v);
}

static void run_index_test() {
    using namespace aldrise_dsv41;
    constexpr int N = 64;
    constexpr int MAXSEQ = 135168;
    const int mask2 = ((131072 + 127) / 128) * 16;   // layer 2 chunk_end
    const int mask20 = ((65536 + 127) / 128) * 16;   // layer 20/24 chunk_end
    // iq [N, 32, 128] BF16 on E2M1 grid, iw [N,32].
    std::vector<BF> hq((size_t)N * 32 * 128);
    std::vector<float> hw((size_t)N * 32);
    for (int r = 0; r < N; r++)
        for (int h = 0; h < 32; h++) {
            hw[(size_t)r * 32 + h] = 0.1f;
            for (int d = 0; d < 128; d++) {
                int nib = 0;
                if (d < 32) nib = 3 + ((d + h + r) % 4);
                hq[((size_t)r * 32 + h) * 128 + d] = idx_grid(nib);
            }
        }
    // ik [MAXSEQ, 128] BF16 on E2M1 grid: old pages small, seed pages 63488+ aligned high.
    std::vector<BF> hk((size_t)MAXSEQ * 128);
    for (int g = 0; g < MAXSEQ; g++) {
        for (int d = 0; d < 128; d++) {
            int nib = 0;
            if (d < 32) {
                if (g >= 63488) nib = 7; // 6.0
                else {
                    uint32_t hh = uint32_t(g) * 1103515245u + uint32_t(d) * 2654435761u;
                    int z = int((hh >> 17) % 3);
                    nib = z == 0 ? 0 : (z == 1 ? 1 : 9); // 0, +0.5, -0.5
                }
            }
            hk[(size_t)g * 128 + d] = idx_grid(nib);
        }
    }
    BF* dq = nullptr; float* dw = nullptr; BF* dk = nullptr;
    CHECK(cudaMalloc(&dq, hq.size() * sizeof(BF)));
    CHECK(cudaMalloc(&dw, hw.size() * sizeof(float)));
    CHECK(cudaMalloc(&dk, hk.size() * sizeof(BF)));
    CHECK(cudaMemcpy(dq, hq.data(), hq.size() * sizeof(BF), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(dw, hw.data(), hw.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(dk, hk.data(), hk.size() * sizeof(BF), cudaMemcpyHostToDevice));
    const size_t score_words = (size_t)16 * 65536;
    float* sc_leg = nullptr; float* sc_mx = nullptr;
    uint8_t* cm_leg = nullptr; uint8_t* cm_mx = nullptr;
    uint8_t* cl_leg = nullptr; uint8_t* cl_mx = nullptr;
    int32_t* tk_leg = nullptr; int32_t* tk_mx = nullptr;
    void* legacy_scratch = nullptr;
    const size_t leg_scratch_bytes = 1u << 20;
    CHECK(cudaMalloc(&sc_leg, score_words * sizeof(float)));
    CHECK(cudaMalloc(&sc_mx, score_words * sizeof(float)));
    CHECK(cudaMalloc(&cm_leg, (size_t)256 * 16896));
    CHECK(cudaMalloc(&cm_mx, (size_t)256 * 16896));
    CHECK(cudaMalloc(&cl_leg, (size_t)64 * 16896));
    CHECK(cudaMalloc(&cl_mx, (size_t)64 * 16896));
    CHECK(cudaMalloc(&tk_leg, (size_t)N * 512 * sizeof(int32_t)));
    CHECK(cudaMalloc(&tk_mx, (size_t)N * 512 * sizeof(int32_t)));
    CHECK(cudaMalloc(&legacy_scratch, leg_scratch_bytes));
    using namespace aldrise_dsv41::v2_idx;
    Mxfp4Scratch ms{};
    CHECK(cudaMalloc(&ms.raw, (size_t)aldrise_dsv41::v2_idx::XML_MAX_KEYS * 64));
    CHECK(cudaMalloc(&ms.pk, (size_t)aldrise_dsv41::v2_idx::XML_MAX_KEYS * 4 * sizeof(uint4)));
    CHECK(cudaMalloc(&ms.ks, (size_t)aldrise_dsv41::v2_idx::XML_MAX_KEYS * sizeof(uint32_t)));
    CHECK(cudaMalloc(&ms.env, (size_t)aldrise_dsv41::v2_idx::XML_MAX_PAGES * sizeof(tp4fast::PageEnvelope)));
    ms.tile_cap = 16;
    CHECK(cudaMalloc(&ms.pq, (size_t)ms.tile_cap * 128 * sizeof(uint4)));
    CHECK(cudaMalloc(&ms.sq, (size_t)ms.tile_cap * 32 * sizeof(uint32_t)));
    CHECK(cudaMalloc(&ms.thr, (size_t)ms.tile_cap * sizeof(uint32_t)));
    CHECK(cudaMalloc(&ms.reject, (size_t)ms.tile_cap * aldrise_dsv41::v2_idx::XML_MAX_PAGES));

    auto compare_topk = [&](const char* label) {
        auto a = std::vector<int32_t>(N * 512), b = std::vector<int32_t>(N * 512);
        CHECK(cudaMemcpy(a.data(), tk_leg, a.size() * 4, cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(b.data(), tk_mx, b.size() * 4, cudaMemcpyDeviceToHost));
        int diff = 0, first = -1;
        for (size_t i = 0; i < a.size(); i++)
            if (a[i] != b[i]) { if (first < 0) first = int(i); diff++; }
        printf("[test] mxfp4 indexer %s: top512 diffs=%d/%zu first=%d\n", label, diff, a.size(), first);
        require(diff == 0, "mxfp4 top512 selection match");
    };

    // ---- Case I: layer 2 (ratio=2, Higham screen), strided cyclic rows ----
    {
        const int layer = 2, ratio = 2, chunk_start = 130816, M = 256, rank = 3;
        const int first = chunk_start + rank;
        CHECK(v2_test_select_index_rows(layer, ratio, MAXSEQ, first, N, rank, mask2, true,
                                        dq, dw, dk, sc_leg, score_words, cm_leg, cl_leg,
                                        tk_leg, legacy_scratch, leg_scratch_bytes, 0));
        CHECK(run_mxfp4_index(dq, dw, dk, sc_mx, score_words, cm_mx, cl_mx, tk_mx, MAXSEQ,
                              rank, 4, layer, ratio, chunk_start, M, N, true, ms, 0));
        CHECK(cudaDeviceSynchronize());
        compare_topk("layer2 ratio2 64K");
    }
    // ---- Case I-b: layer 2 at 128K positions (compressed visible 67,584 > 65,536) ----
    {
        const int layer = 2, ratio = 2, chunk_start = 134912, M = 256, rank = 3;
        const int first = chunk_start + rank;
        const int mask128 = ((135168 + 127) / 128) * 16;
        CHECK(v2_test_select_index_rows(layer, ratio, MAXSEQ, first, N, rank, mask128, true,
                                        dq, dw, dk, sc_leg, score_words, cm_leg, cl_leg,
                                        tk_leg, legacy_scratch, leg_scratch_bytes, 0));
        CHECK(run_mxfp4_index(dq, dw, dk, sc_mx, score_words, cm_mx, cl_mx, tk_mx, MAXSEQ,
                              rank, 4, layer, ratio, chunk_start, M, N, true, ms, 0));
        CHECK(cudaDeviceSynchronize());
        compare_topk("layer2 ratio2 128K-pos");
    }
    // ---- Case II: layer 20 source (ratio=1, candidate mask), then layer 24 later ----
    {
        const int chunk_start = 65280, M = 256, rank = 3, first = chunk_start + rank;
        CHECK(v2_test_select_index_rows(20, 1, MAXSEQ, first, N, rank, mask20, true,
                                        dq, dw, dk, sc_leg, score_words, cm_leg, cl_leg,
                                        tk_leg, legacy_scratch, leg_scratch_bytes, 0));
        CHECK(run_mxfp4_index(dq, dw, dk, sc_mx, score_words, cm_mx, cl_mx, tk_mx, MAXSEQ,
                              rank, 4, 20, 1, chunk_start, M, N, true, ms, 0));
        CHECK(cudaDeviceSynchronize());
        compare_topk("layer20 source ratio1 64K");
        std::vector<uint8_t> a((size_t)256 * mask20);
        std::vector<uint8_t> b(a.size());
        CHECK(cudaMemcpy(a.data(), cm_leg, a.size(), cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(b.data(), cm_mx, b.size(), cudaMemcpyDeviceToHost));
        int cdiff = 0;
        for (int r = 0; r < N; r++) {
            size_t base = (size_t)r * mask20;
            for (int k = 0; k < mask20; k++) cdiff += a[base + k] != b[base + k];
        }
        printf("[test] mxfp4 indexer layer20 candidate mask byte diffs=%d/%d\n", cdiff,
               N * mask20);
        require(cdiff == 0, "mxfp4 candidate mask match");
        // later layer 24 using each pipeline's own candidate mask
        CHECK(v2_test_select_index_rows(24, 1, MAXSEQ, first, N, rank, mask20, true,
                                        dq, dw, dk, sc_leg, score_words, cm_leg, cl_leg,
                                        tk_leg, legacy_scratch, leg_scratch_bytes, 0));
        CHECK(run_mxfp4_index(dq, dw, dk, sc_mx, score_words, cm_mx, cl_mx, tk_mx, MAXSEQ,
                              rank, 4, 24, 1, chunk_start, M, N, true, ms, 0));
        CHECK(cudaDeviceSynchronize());
        compare_topk("layer24 later ratio1 64K");
    }
    // ---- Case II-b: layer 20 source + layer 24 later at 128K ratio1 keys ----
    {
        const int chunk_start = 130816, M = 256, rank = 3, first = chunk_start + rank;
        const int mask128 = ((131072 + 127) / 128) * 16;
        CHECK(v2_test_select_index_rows(20, 1, MAXSEQ, first, N, rank, mask128, true,
                                        dq, dw, dk, sc_leg, score_words, cm_leg, cl_leg,
                                        tk_leg, legacy_scratch, leg_scratch_bytes, 0));
        CHECK(run_mxfp4_index(dq, dw, dk, sc_mx, score_words, cm_mx, cl_mx, tk_mx, MAXSEQ,
                              rank, 4, 20, 1, chunk_start, M, N, true, ms, 0));
        CHECK(cudaDeviceSynchronize());
        compare_topk("layer20 source ratio1 128K-pos");
        CHECK(v2_test_select_index_rows(24, 1, MAXSEQ, first, N, rank, mask128, true,
                                        dq, dw, dk, sc_leg, score_words, cm_leg, cl_leg,
                                        tk_leg, legacy_scratch, leg_scratch_bytes, 0));
        CHECK(run_mxfp4_index(dq, dw, dk, sc_mx, score_words, cm_mx, cl_mx, tk_mx, MAXSEQ,
                              rank, 4, 24, 1, chunk_start, M, N, true, ms, 0));
        CHECK(cudaDeviceSynchronize());
        compare_topk("layer24 later ratio1 128K-pos");
    }
    cudaFree(dq); cudaFree(dw); cudaFree(dk);
    cudaFree(sc_leg); cudaFree(sc_mx); cudaFree(cm_leg); cudaFree(cm_mx);
    cudaFree(cl_leg); cudaFree(cl_mx); cudaFree(tk_leg); cudaFree(tk_mx);
    cudaFree(legacy_scratch);
    cudaFree(ms.raw); cudaFree(ms.pk); cudaFree(ms.ks); cudaFree(ms.env);
    cudaFree(ms.pq); cudaFree(ms.sq); cudaFree(ms.thr); cudaFree(ms.reject);
}

int main() {
    run_moe_test();
    run_index_test();
    printf("[test] ALL V2 UNIFIED E2E CHECKS PASSED\n");
    return 0;
}

