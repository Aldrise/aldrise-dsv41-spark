// Wave 36: GB10 exact-shape timing of batch commit + seed_rings hot spots.
#include "dsv41_aldrise.cuh"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdio>
#include <cstdlib>
using namespace aldrise_dsv41;
using BF = __nv_bfloat16;
#define CK(x) do { cudaError_t e_=(x); if (e_!=cudaSuccess) { \
    printf("ERR %d %s: %s\n", __LINE__, #x, cudaGetErrorString(e_)); exit(2); } } while(0)
__global__ void iu(uint8_t* p, size_t n, uint32_t s) {
    size_t i = blockIdx.x*(size_t)blockDim.x + threadIdx.x;
    for (; i < n; i += (size_t)gridDim.x*blockDim.x) p[i] = (uint8_t)((i*7u + s) & 0x7fu) + 0x20u;
}
__global__ void ih(uint16_t* p, size_t n, uint32_t s) {
    size_t i = blockIdx.x*(size_t)blockDim.x + threadIdx.x;
    for (; i < n; i += (size_t)gridDim.x*blockDim.x)
        p[i] = __half_as_ushort(__float2half_rn(0.01f * float((i*13u + s) % 97u)));
}
int main() {
    cudaFree(0);
    Fp8GemmWorkspace ws;
    CK(ws.init(128, 32768, 32768));
    auto alloc_fp8 = [&](Fp8Block32Mat& m, int rows, int cols) {
        m.rows = rows; m.cols = cols; m.ld = 0; m.ld_scale = 0;
        CK(cudaMalloc((void**)&m.weight, (size_t)rows*cols));
        const size_t sb = (size_t)((rows+31)/32)*((cols+31)/32);
        CK(cudaMalloc((void**)&m.scale, sb));
        iu<<<512,256>>>(const_cast<uint8_t*>(m.weight), (size_t)rows*cols, 9);
        CK(cudaMemset(const_cast<uint8_t*>(m.scale), 120, sb));
    };
    Fp8Block32Mat main_proj, wkv[3];
    alloc_fp8(main_proj, HIDDEN_DIM, 3*HIDDEN_DIM);
    for (int i = 0; i < 3; ++i) alloc_fp8(wkv[i], HEAD_DIM, HIDDEN_DIM);
    BF *x = nullptr, *y = nullptr, *kv = nullptr;
    CK(cudaMalloc(&x, (size_t)128*3*HIDDEN_DIM*2));
    CK(cudaMalloc(&y, (size_t)128*HIDDEN_DIM*2));
    CK(cudaMalloc(&kv, (size_t)128*HEAD_DIM*2));
    ih<<<256,256>>>((uint16_t*)x, (size_t)128*3*HIDDEN_DIM, 3);
    auto bench = [&](auto fn, int reps) {
        fn(); CK(cudaDeviceSynchronize());
        cudaEvent_t a,b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
        CK(cudaEventRecord(a));
        for (int i = 0; i < reps; ++i) fn();
        CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b));
        float ms = 0; CK(cudaEventElapsedTime(&ms, a, b));
        cudaEventDestroy(a); cudaEventDestroy(b);
        return double(ms)*1000.0/reps;
    };
    for (int m : {1, 2, 3, 4, 8, 16, 32}) {
        double us = bench([&] {
            CK(ws.gemm_bf16_out(x, main_proj, y, m, 0));
            for (int l = 0; l < 3; ++l) {
                if (l == 0) CK(ws.gemm_bf16_out(y, wkv[l], kv, m, 0));
                else CK(ws.gemm_bf16_out_reuse(wkv[l], kv, m, 0));
            }
        }, 10);
        printf("seed_rings gemm main_proj+3xwkv M=%2d: %.1f us\n", m, us);
    }
    // NsaMhcState commit_verified_chain timing (4 slots)
    NsaMhcState s;
    CK(s.init(0, 8192, 64, 4, false, nullptr, 4, 8192));
    for (int sl = 0; sl < 4; ++sl) { s.select_slot(sl); CK(s.reset(0)); }
    CK(cudaDeviceSynchronize());
    for (int accl : {1, 2, 3, 4}) {
        double us = bench([&] {
            for (int sl = 0; sl < 4; ++sl) {
                s.select_slot(sl);
                CK(s.commit_verified_chain(128, 4, accl, 0));
            }
        }, 10);
        printf("4x commit_verified_chain accepted=%d: %.1f us total\n", accl, us);
    }
    s.shutdown();
    return 0;
}
