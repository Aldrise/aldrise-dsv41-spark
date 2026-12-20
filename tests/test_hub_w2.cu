// Standalone TP3 regression. Run all three ranks together on a reserved hub.
#include "dsv41_aldrise.cuh"
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
using namespace aldrise_dsv41;
using bf = __nv_bfloat16;
#define CK(expr)                                                                                             \
    do {                                                                                                     \
        const auto e_ = (expr);                                                                              \
        if (e_ != cudaSuccess) {                                                                             \
            fprintf(stderr, "CUDA at %d: %s returned %s\n", __LINE__, #expr, cudaGetErrorString(e_));        \
            std::exit(3);                                                                                    \
        }                                                                                                    \
    } while (0)
__device__ float sample(unsigned i, unsigned r, unsigned nonce) {
    // Include sums sensitive to ordering and ordinary nonrepresentable inputs.
    if ((i & 31u) == 0) return r == 0 ? 0x1p25f : r == 1 ? -0x1p25f : 1.f;
    unsigned x = i ^ (nonce * 0x9e3779b9u) ^ (r * 0x87c37b91u);
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return float(int(x)) * 0x1p-25f;
}
__global__ void fill_input(float* f, bf* b, int rank, unsigned nonce, int n) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;
    f[j] = sample(j, rank, nonce);
    b[j] = __float2bfloat16_rn(f[j]);
}
// Direct W2 output uses four consecutive row-major quarters. Fill one
// 256-column slab at a time to exercise the same publication boundaries.
__global__ void write_w2_slab(bf* tx, const bf* b, int rows, int base) {
    constexpr int width = 256, quarter = HIDDEN_DIM / 4;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * width) return;
    const int row = i / width, col = base + i % width;
    tx[(col / quarter * rows + row) * quarter + col % quarter] = b[row * HIDDEN_DIM + col];
}
// The first two experts cancel after absorbing the small shared input.
// Changing the order or rounding before cancellation can alter the result.
__global__ void fill_pairs(float* pairs, int rank, unsigned nonce, int rows, int k,
                            int width, int base) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * k * width) return;
    const int expert = (i / width) % k;
    const int j = (i / (k * width)) * HIDDEN_DIM + base + (i % width);
    const float x = sample(j, rank, nonce);
    pairs[i] = expert == 0 ? 0x1p96f : expert == 1 ? -0x1p96f :
               expert == 2 ? x : expert == 3 ? -x : x * 0.5f;
}

__global__ void verify_sum(const bf* out, unsigned nonce, int n, unsigned* bad) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;
    float sum = __bfloat162float(__float2bfloat16_rn(sample(j, 0, nonce)));
#pragma unroll
    for (int r = 1; r < 3; ++r)
        sum = __fadd_rn(sum, __bfloat162float(__float2bfloat16_rn(sample(j, r, nonce))));
    if (__bfloat16_as_ushort(out[j]) != __bfloat16_as_ushort(__float2bfloat16_rn(sum))) atomicAdd(bad, 1u);
}

int main(int argc, char** argv) {
    if (argc != 4) {
        fprintf(stderr, "Usage: test_hub_w2 RANK HEAD_IP PORT\n");
        return 2;
    }
    const int rank = atoi(argv[1]), port = atoi(argv[3]);
    if (rank < 0 || rank >= 3 || port < 1024 || port >= 65536) return 2;
    Tp3RdmaComm comm;
    if (!comm.init(rank, argv[2], port, false, 3)) return 3;
    if (comm.can_pipeline_attn(767) || !comm.can_pipeline_attn(768) ||
        !comm.can_pipeline_attn(4096) || comm.can_pipeline_attn(4097)) {
        fprintf(stderr, "Expected three-rank hub with attention overlap for rows 768..4096\n");
        return 4;
    }
    if (comm.can_pipeline_w2(767) || !comm.can_pipeline_w2(768) || !comm.can_pipeline_w2(4096) ||
        comm.can_pipeline_w2(4097)) {
        fprintf(stderr, "Expected three-rank hub with W2 overlap for rows 768..4096\n");
        return 4;
    }
    constexpr int max_n = MAX_PREFILL_CHUNK * HIDDEN_DIM;
    cudaStream_t stream;
    CK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    float *src, *pairs;
    bf *b, *dst;
    unsigned* errors;
    CK(cudaMalloc(&src, max_n * sizeof(float)));
    CK(cudaMalloc(&pairs, size_t(max_n / 4) * TOPK_EXPERTS * sizeof(float)));
    comm.set_direct_w2(true);
    if (!comm.direct_w2() || comm.w2_tx(767) || !comm.w2_tx(768) || !comm.w2_tx(4096) ||
        comm.w2_tx(4097) || comm.publish_w2(768, -1, stream) != cudaErrorInvalidValue ||
        comm.publish_w2(768, 4, stream) != cudaErrorInvalidValue) return 4;
    CK(cudaMalloc(&b, max_n * sizeof(bf)));
    CK(cudaMalloc(&dst, max_n * sizeof(bf)));
    CK(cudaMalloc(&errors, sizeof(unsigned)));
    if (comm.verify_tx(0) || comm.verify_tx(MAX_VERIFY_ROWS + 1) ||
        comm.finish_verify(nullptr, 1, stream) != cudaErrorInvalidValue) return 4;
    unsigned nonce = 0;
    size_t checked = 0;
    for (int repeat = 0; repeat < 3; ++repeat) {
        for (int rows : {1, 3, 4, 7, 8, 15, 16, 17, 19, 20, 23, 24, 25, 31, 32, 33, 47, 48, 49, 63, 64, 65, 767, 768, 769, 1535, 1536, 2047, 2048, 2049, 3073, 4095, 4096}) {
            const int n = rows * HIDDEN_DIM, blocks = (n + 255) / 256;
            for (int mode : {-1, 0, 1, 2, 3, 4, 5}) {
                if (mode == -1 && rows > MAX_VERIFY_ROWS) continue;
                if (mode == 3 && !comm.can_pipeline_attn(rows)) continue;
                if ((mode == 2 || mode == 4 || mode == 5) && !comm.can_pipeline_w2(rows)) continue;
                ++nonce;
                fill_input<<<blocks, 256, 0, stream>>>(src, b, rank, nonce, n);
                CK(cudaMemsetAsync(dst, 0xff, n * sizeof(bf), stream));
                CK(cudaMemsetAsync(errors, 0, sizeof(unsigned), stream));
                if (mode == -1) {
                    bf* tx = comm.verify_tx(rows);
                    if (!tx) return 4;
                    CK(cudaMemcpyAsync(tx, b, n * sizeof(bf), cudaMemcpyDefault, stream));
                    CK(comm.finish_verify(dst, rows, stream));
                }
                if (mode == 0) CK(comm.allreduce_bf16(b, dst, n, stream));
                if (mode == 1) CK(comm.allreduce_f32_to_bf16(src, dst, n, stream));
                if (mode == 2) {
                    for (int q = 0; q < 4; ++q)
                        CK(comm.submit_w2(src, rows, q, stream));
                    CK(comm.finish_w2(dst, rows, stream));
                }
                if (mode == 3) {
                    // Reuse the same registered TX region as a projection kernel.
                    // Later writes must not overwrite an outstanding slice.
                    bf* tx = comm.attn_tx(rows);
                    for (int j = 0; j < comm.attn_slices(rows); ++j) {
                        int start = comm.attn_begin(rows, j) * HIDDEN_DIM;
                        int end = comm.attn_begin(rows, j + 1) * HIDDEN_DIM;
                        CK(cudaMemcpyAsync(tx + start, b + start, (end - start) * sizeof(bf),
                                           cudaMemcpyDefault, stream));
                        CK(comm.submit_attn(rows, j, stream));
                    }
                    CK(comm.finish_attn(dst, rows, stream));
                }
                if (mode == 4) {
                    comm.set_discard_w2((rows & 2) == 0);
                    const int width = repeat == 0 ? 128 : repeat == 1 ? 256 : HIDDEN_DIM / 4;
                    const int k = rows % 2 ? 3 : TOPK_EXPERTS;
                    for (int base = 0; base < HIDDEN_DIM; base += width) {
                        fill_pairs<<<(rows * k * width + 255) / 256, 256, 0, stream>>>(
                            pairs, rank, nonce, rows, k, width, base);
                        CK(cudaGetLastError());
                        CK(comm.gather_w2(pairs, src, rows, k, width, base, stream));
                    }
                    CK(comm.finish_w2(dst, rows, stream));
                }
                if (mode == 5) {
                    constexpr int quarter = HIDDEN_DIM / 4;
                    bf* tx = comm.w2_tx(rows);
                    if (!tx) return 4;
                    for (int base = 0; base < HIDDEN_DIM; base += 256) {
                        write_w2_slab<<<rows, 256, 0, stream>>>(tx, b, rows, base);
                        CK(cudaGetLastError());
                        if ((base + 256) % quarter == 0)
                            CK(comm.publish_w2(rows, base / quarter, stream));
                    }
                    CK(comm.finish_w2(dst, rows, stream));
                }
                verify_sum<<<blocks, 256, 0, stream>>>(dst, nonce, n, errors);
                CK(cudaGetLastError());
                unsigned bad = 0;
                CK(cudaMemcpyAsync(&bad, errors, sizeof(unsigned), cudaMemcpyDeviceToHost, stream));
                CK(cudaStreamSynchronize(stream));
                if (bad) {
                    fprintf(stderr, "rank=%d rows=%d mode=%d errors=%u\n", rank, rows, mode, bad);
                    return 5;
                }
                checked += n;
            }
        }
    }
    CK(cudaFree(errors));
    CK(cudaFree(dst));
    CK(cudaFree(b));
    CK(cudaFree(src));
    CK(cudaFree(pairs));
    CK(cudaStreamDestroy(stream));
    comm.shutdown();
    printf("PASS rank=%d cases=%u checked=%zu\n", rank, nonce, checked);
}
