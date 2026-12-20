#include "head_screen.cuh"
#include "v2_packed_cache.h"
#include <math_constants.h>
#include <new>
#include <type_traits>

namespace aldrise_dsv41 {
namespace {
using bf = __nv_bfloat16;
constexpr int K = HIDDEN_DIM;
constexpr int SEG = 16;
constexpr int GROUPS = K / 16;
constexpr int WIDTH = 64;
// Conservative arithmetic allowance for the FP32 segment sums and native
// BF16 MMA accumulation. Keep this path opt-in on validated GPU generations.
constexpr float eps = 0x1p-9f;
static_assert(K == 5120 && GROUPS % SEG == 0);

template<int W> struct ScreenState {
    unsigned long long lower[W];
    int count;
    float2 coeff[W][SEG];
    uint2 x[W / 8][K / 32][32];
    float scale[SEG][W];
};
using State = ScreenState<WIDTH>;

__device__ __forceinline__ unsigned ordered(float f) {
    const unsigned v = __float_as_uint(f);
    return v & 0x80000000u ? ~v : v ^ 0x80000000u;
}
// One thread quantizes 16 adjacent elements. Arrange packed weights in the
// exact lane order used by MMA. Derive the error from the stored codes.
template <bool Weight>
__global__ void prepare(const bf* input, int n, int valid, uint4* data, float* scales, __half2* radius,
                        State* st) {
    const int r = blockIdx.x, g = threadIdx.x;
    constexpr int step = 32;
    float a[16], maxabs = 0.f;
    bool ok = true;
#pragma unroll
    for (int i = 0; i < 16; i++) {
        const float f = r < valid ? __bfloat162float(input[r * K + g * 16 + i]) : 0.f;
        ok &= fabsf(f) <= 0x1p16f;
        a[i] = f;
        maxabs = fmaxf(maxabs, fabsf(f));
    }
    if (!ok) {
#pragma unroll
        for (int i = 0; i < 16; i++)
            a[i] = 0.f;
        maxabs = 0.f;
    }
    __shared__ float seg_max[GROUPS];
    {
        seg_max[g] = maxabs;
        __syncthreads();
        if (g < SEG) {
            float a = 0;
            for (int j = 0; j < GROUPS / SEG; j++)
                a = fmaxf(a, seg_max[g * (GROUPS / SEG) + j]);
            const float scale = fmaxf(0x1p-32f, a / 127.f);
            if constexpr (Weight)
                scales[g * n + r] = scale;
            else
                st->scale[g][r] = scale;
        }
        __syncthreads();
    }
    const int seg = g / (GROUPS / SEG);
    const float scale = Weight ? scales[seg * n + r] : st->scale[seg][r];
    unsigned words[4] = {};
    float e = 0.f, norm = 0.f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int c = max(-127, min(127, __float2int_rn(a[i] / scale)));
        words[i / 4] |= unsigned(static_cast<unsigned char>(c)) << (8 * (i % 4));
        const float d =
            fmaxf(fabsf(__fmaf_rd(-float(c), scale, a[i])), fabsf(__fmaf_ru(-float(c), scale, a[i])));
        const float v = Weight ? __fmul_ru(fabsf(float(c)), scale) : a[i];
        e = __fadd_ru(e, fmaxf(0x1p-96f, __fmul_ru(d, d)));
        norm = __fadd_ru(norm, fmaxf(0x1p-96f, __fmul_ru(v, v)));
    }
    const int tile = g * 16 / step;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        const int j = (g * 16 % step) / (step / 8) + w;
        const int lane = (r & 7) * 4 + (j & 3);
        // MMA A has 16 vocabulary rows per warp. Each four-lane group
        // supplies two rows eight apart. B is eight token rows per tile.
        if constexpr (Weight) {
            auto dst = reinterpret_cast<unsigned*>(data + ((r / 16) * (K / step) + tile) * 32 + lane);
            dst[(r % 16) / 8 + 2 * (j / 4)] = words[w];
        } else {
            auto dst = reinterpret_cast<unsigned*>(&st->x[r / 8][tile][lane]);
            dst[j / 4] = words[w];
        }
    }
    __shared__ float2 sums[GROUPS];
    sums[g] = make_float2(e, norm);
    const bool safe = __syncthreads_and(ok);
    if (g < SEG) {
        float a2 = 0.f, b2 = 0.f;
#pragma unroll
        for (int i = 0; i < GROUPS / SEG; i++) {
            const float2 v = sums[g * (GROUPS / SEG) + i];
            a2 = __fadd_ru(a2, v.x);
            b2 = __fadd_ru(b2, v.y);
        }
        const float err = __fsqrt_ru(a2), mag = __fsqrt_ru(b2);
        if constexpr (Weight) {
            radius[g * n + r] = __halves2half2(__float2half_ru(safe ? err : CUDART_INF_F),
                                               __float2half_ru(safe ? mag : CUDART_INF_F));
        } else {
            // Bound the two accumulation paths in addition to representation error.
            st->coeff[r][g] = safe ? make_float2(__fmaf_ru(eps, mag, mag),
                                                 __fmaf_ru(2 * eps, mag, __fmaf_ru(eps, err, err)))
                                   : make_float2(CUDART_INF_F, CUDART_INF_F);
        }
    }
    if constexpr (!Weight) {
        if (g == 0) st->lower[r] = 0;
        if (!g && !r) st->count = 0;
    }
}

// Each signed INT8 tensor-core dot is exact in int32 (320*127^2 < 2^24).
// Float scales are applied only after each segment's reduction.
template <int B>
__global__ void project(const uint4* __restrict__ data, const float* __restrict__ scales,
                        const State* __restrict__ st, float* score, int n, int m) {
    const int t = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (t >= n / 16) return;
    const int lane = threadIdx.x & 31, g = lane / 4, j = lane % 4;
    constexpr int chunks = K / 32;
    float4 acc[B] = {};
    {
        const auto sf = scales;
#pragma unroll 1
        for (int seg = 0; seg < SEG; ++seg) {
            int4 part[B] = {};
#pragma unroll
            for (int k = 0; k < chunks / SEG; ++k) {
                const int i = seg * (chunks / SEG) + k;
                const uint4 a = __ldcs(data + (t * chunks + i) * 32 + lane);
#pragma unroll
                for (int b = 0; b < B; b++) {
                    const uint2 x = st->x[b][i][lane];
                    int4& d = part[b];
                    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                                 "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                                 : "+r"(d.x), "+r"(d.y), "+r"(d.z), "+r"(d.w)
                                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(x.x), "r"(x.y));
                }
            }
            float w0 = sf[seg * n + t * 16 + g], w1 = sf[seg * n + t * 16 + g + 8];
#pragma unroll
            for (int b = 0; b < B; b++) {
                float x0 = st->scale[seg][b * 8 + j * 2], x1 = st->scale[seg][b * 8 + j * 2 + 1];
                acc[b].x += part[b].x * (w0 * x0);
                acc[b].y += part[b].y * (w0 * x1);
                acc[b].z += part[b].z * (w1 * x0);
                acc[b].w += part[b].w * (w1 * x1);
            }
        }
    }
#pragma unroll
    for (int b = 0; b < B; b++) {
        int row = b * 8 + 2 * j, col = t * 16 + g;
        if (row < m) {
            score[row * n + col] = acc[b].x;
            score[row * n + col + 8] = acc[b].z;
        }
        if (row + 1 < m) {
            score[(row + 1) * n + col] = acc[b].y;
            score[(row + 1) * n + col + 8] = acc[b].w;
        }
    }
}

// For each vocabulary row, z = q_w . q_x. Bound w.x-z by applying
// Cauchy-Schwarz separately to (w-q_w).x and q_w.(x-q_x) in each segment.
// Reuse each half2 radius for several adjacent tokens. Every output
// still executes the original 32 directed FMAs in segment order.
template<int Rows>
__global__ void bounds(const __half2* radius, State* st, float* score, int n, int valid, int m) {
    const int id = blockIdx.x * blockDim.x + threadIdx.x;
    const int base = Rows * blockIdx.y;
    const unsigned mask = __ballot_sync(~0u, id < valid);
    if (id >= valid) return;
    float rad[Rows];
#pragma unroll
    for (int j = 0; j < Rows; ++j) rad[j] = 0x1p-48f;
#pragma unroll
    for (int s = 0; s < SEG; ++s) {
        const float2 w = __half22float2(radius[s * n + id]);
#pragma unroll
        for (int j = 0; j < Rows; ++j) {
            // prepare initializes full 8-row tiles including the last tail.
            const float2 x = st->coeff[base + j][s];
            rad[j] = __fmaf_ru(w.x, x.x, rad[j]);
            rad[j] = __fmaf_ru(w.y, x.y, rad[j]);
        }
    }
#pragma unroll
    for (int j = 0; j < Rows; ++j) {
        const int row = base + j;
        if (row >= m) break;
        const float z = score[row * n + id], r = rad[j];
        const bool ok = isfinite(r) && isfinite(z);
        const float lo = ok ? __fsub_rd(z, r) : -CUDART_INF_F;
        score[row * n + id] = ok ? __fadd_ru(z, r) : CUDART_INF_F;
        unsigned long long key = (static_cast<unsigned long long>(ordered(lo)) << 32) | unsigned(~id);
        for (int i = 16; i; i >>= 1) {
            const auto other = __shfl_xor_sync(mask, key, i);
            if (mask & (1u << ((threadIdx.x & 31) ^ i))) key = max(key, other);
        }
        if (!(threadIdx.x & 31)) atomicMax(st->lower + row, key);
    }
}

// Tighten the cutoff from a single original BF16 vector per input.
// This dot product is a lower bound only. Never publish it as a score.
__global__ void tighten(State* st, const bf* w, const bf* x) {
    int m = blockIdx.x, tid = threadIdx.x;
    const unsigned long long best = st->lower[m];
    const int r = int(~unsigned(best));
    float sum = 0, mag = 0;
    for (int k = tid; k < K; k += 256) {
        float a = __bfloat162float(w[r * K + k]);
        float b = __bfloat162float(x[m * K + k]);
        sum = __fmaf_rd(a, b, sum);
        mag = __fmaf_ru(fabsf(a), fabsf(b), mag);
    }
    __shared__ float2 warp[8];
    for (int j = 16; j; j >>= 1) {
        sum = __fadd_rd(sum, __shfl_xor_sync(~0u, sum, j));
        mag = __fadd_ru(mag, __shfl_xor_sync(~0u, mag, j));
    }
    if (!(tid & 31)) warp[tid >> 5] = make_float2(sum, mag);
    __syncthreads();
    if (!tid) {
        float s = 0.f, t = 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            s = __fadd_rd(s, warp[j].x);
            t = __fadd_ru(t, warp[j].y);
        }
        float lo = __fsub_rd(__fmaf_rd(-eps, t, s), 0x1p-48f);
        if (isfinite(lo) && ordered(lo) > (best >> 32))
            st->lower[m] = static_cast<unsigned long long>(ordered(lo)) << 32;
    }
}

// Gather the union over the batch. Every surviving row is rescored for
// every token by the original BF16 head, including exact cutoff ties.
__global__ void collect(State* st, const float* score, int* ids, int n, int valid, int m) {
    const int id = blockIdx.x * blockDim.x + threadIdx.x, lane = threadIdx.x & 31;
    bool take = false;
    if (id < valid) {
#pragma unroll 4
        for (int j = 0; j < m; j++)
            take |= ordered(score[j * n + id]) >= (st->lower[j] >> 32);
    }
    unsigned mask = __ballot_sync(~0u, take);
    int pos = 0;
    if (!lane && mask) pos = atomicAdd(&st->count, __popc(mask));
    pos = __shfl_sync(~0u, pos, 0);
    if (take) ids[pos + __popc(mask & ((1u << lane) - 1u))] = id;
}
} // namespace

cudaError_t indexed_top1_bf16(const bf*, const bf*, int, int, int, int, const int*, const int*, Top1Pair*,
                              Top1Pair*, cudaStream_t);

struct HeadScreen::Impl {
    int n, valid, offset;
    const bf* w;
    uint4* data;
    float* scales;
    State* st;
    float* score;
    int* ids;
    __half2* radius;
    Top1Pair* partials;
    size_t bytes;
};

HeadScreen::~HeadScreen() {
    shutdown();
}
void HeadScreen::shutdown() {
    if (!impl_) return;
    cudaFree(impl_->data);
    delete impl_;
    impl_ = nullptr;
}
size_t HeadScreen::bytes() const {
    return impl_ ? impl_->bytes : 0;
}
const int* HeadScreen::count() const {
    return impl_ ? &impl_->st->count : nullptr;
}

cudaError_t HeadScreen::init(const bf* weight, int rows, int valid, int offset, cudaStream_t s) {
    shutdown();
    if (!weight || rows <= 0 || rows > VOCAB_SIZE || rows % 16 || valid <= 0 || valid > rows || offset < 0 ||
        offset > VOCAB_SIZE - valid)
        return cudaErrorInvalidValue;
    // The packed layout and arithmetic envelope are tested on SM120/121.
    int device;
    cudaDeviceProp prop{};
    cudaError_t ce = cudaGetDevice(&device);
    if (ce != cudaSuccess) return ce;
    ce = cudaGetDeviceProperties(&prop, device);
    if (ce != cudaSuccess) return ce;
    if (prop.major != 12 || prop.minor > 1) return cudaErrorNotSupported;
    auto p = new (std::nothrow) Impl{};
    if (!p) return cudaErrorMemoryAllocation;
    p->n = rows;
    p->valid = valid;
    p->offset = offset;
    p->w = weight;
    const size_t qbytes = size_t(rows) * K;
    const size_t sbytes = size_t(rows) * SEG * sizeof(float);
    const size_t radbytes = size_t(rows) * SEG * sizeof(__half2);
    const size_t tmpbytes = size_t(rows) * WIDTH * sizeof(float);
    const size_t partbytes = size_t((rows + 63) / 64) * WIDTH * sizeof(Top1Pair);
    p->bytes = qbytes + sbytes + radbytes + tmpbytes + partbytes + sizeof(State) + size_t(rows) * sizeof(int);
    auto err = cudaMalloc(&p->data, p->bytes);
    if (err != cudaSuccess) {
        delete p;
        return err;
    }
    impl_ = p;
    auto b = reinterpret_cast<char*>(p->data) + qbytes;
    p->scales = reinterpret_cast<float*>(b);
    b += sbytes;
    p->radius = reinterpret_cast<__half2*>(b);
    b += radbytes;
    p->score = reinterpret_cast<float*>(b);
    b += tmpbytes;
    p->partials = reinterpret_cast<Top1Pair*>(b);
    b += partbytes;
    p->st = reinterpret_cast<State*>(b);
    b += sizeof(State);
    p->ids = reinterpret_cast<int*>(b);
    if (v2pc::load_mode()) {
        // The packed weights, scales and radii precede all mutable scratch.
        // Accept previous scratch widths only when the complete size matches.
        const auto packed_bytes = [&](size_t width, size_t state) {
            return qbytes + sbytes + radbytes + size_t(rows) * (width + 1) * sizeof(float)
                   + size_t((rows + 63) / 64) * width * sizeof(Top1Pair) + state;
        };
        size_t saved = 0;
        if (v2pc::cached_region_size("head_screen.data", &saved) &&
            (saved == p->bytes || saved == packed_bytes(48, sizeof(ScreenState<48>)) ||
             saved == packed_bytes(16, sizeof(ScreenState<16>))) &&
            v2pc::restore_device_region("head_screen.data", p->data, saved)) {
            return cudaSuccess;
        }
        // Fallback: recompute INT8 head screen on GPU (~0.1s).
    }
    prepare<true><<<rows, GROUPS, 0, s>>>(weight, rows, valid, p->data, p->scales, p->radius, p->st);
    cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess && v2pc::record_mode())
        v2pc::record_device_region("head_screen.data", p->data, p->bytes);
    return e;
}

cudaError_t HeadScreen::top1(const bf* x, Top1Pair* out, int m, cudaStream_t s) {
    if (!impl_ || m <= 0 || m > WIDTH || !x || !out) return cudaErrorInvalidValue;
    const auto p = impl_;
    const int rows_pad = ((m + 7) / 8) * 8;
    prepare<false><<<rows_pad, GROUPS, 0, s>>>(x, p->n, m, nullptr, nullptr, nullptr, p->st);
    const int tiles = (p->n + 63) / 64;
    const int b = (m + 7) / 8;
    if (b == 1)
        project<1><<<tiles, 128, 0, s>>>(p->data, p->scales, p->st, p->score, p->n, m);
    else if (b == 2)
        project<2><<<tiles, 128, 0, s>>>(p->data, p->scales, p->st, p->score, p->n, m);
    else if (b == 3)
        project<3><<<tiles, 128, 0, s>>>(p->data, p->scales, p->st, p->score, p->n, m);
    else if (b == 4)
        project<4><<<tiles, 128, 0, s>>>(p->data, p->scales, p->st, p->score, p->n, m);
    else if (b == 5)
        project<5><<<tiles, 128, 0, s>>>(p->data, p->scales, p->st, p->score, p->n, m);
    else if (b == 6)
        project<6><<<tiles, 128, 0, s>>>(p->data, p->scales, p->st, p->score, p->n, m);
    else if (b == 7)
        project<7><<<tiles, 128, 0, s>>>(p->data, p->scales, p->st, p->score, p->n, m);
    else
        project<8><<<tiles, 128, 0, s>>>(p->data, p->scales, p->st, p->score, p->n, m);
    const int grid = (p->valid + 127) / 128;
    if (m < 4)
        bounds<1><<<dim3(grid, m), 128, 0, s>>>(p->radius, p->st, p->score, p->n, p->valid, m);
    else
        bounds<4><<<dim3(grid, (m+3)/4), 128, 0, s>>>(p->radius, p->st, p->score, p->n, p->valid, m);
    tighten<<<m, 256, 0, s>>>(p->st, p->w, x);
    collect<<<grid, 128, 0, s>>>(p->st, p->score, p->ids, p->n, p->valid, m);
    // The BF16 refinement kernel accepts at most three 16-row tiles.
    // Share a single screen and union even when refinement requires two calls.
    for (int off = 0; off < m; off += 48) {
        const int rows = (m - off > 48) ? 48 : m - off;
        const auto err = indexed_top1_bf16(x + off*K, p->w, p->n, p->valid, p->offset, rows,
                                           p->ids, &p->st->count, p->partials, out + off, s);
        if (err != cudaSuccess) return err;
    }
    return cudaSuccess;
}
} // namespace aldrise_dsv41
