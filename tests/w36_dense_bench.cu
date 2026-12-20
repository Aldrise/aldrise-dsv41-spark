// Wave 36: dense decode FP8 vs dec_fp4 at M=16 / M=32 (chunked 16) on GB10.
#include "dsv41_aldrise.cuh"
#include "v2_dec_fp4.cuh"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
using namespace aldrise_dsv41;
using BF = __nv_bfloat16;
#define CK(x) do{cudaError_t e_=(x); if(e_!=cudaSuccess){printf("ERR %d %s: %s\n",__LINE__,#x,cudaGetErrorString(e_));exit(2);}}while(0)
__global__ void iu(uint8_t* p,size_t n,uint32_t s){size_t i=blockIdx.x*(size_t)blockDim.x+threadIdx.x;uint32_t x=(uint32_t)i*2654435761u^s;x^=x>>15;x*=2246822519u;x^=x>>13;for(;i<n;i+=(size_t)gridDim.x*blockDim.x){uint8_t v=(uint8_t)((x%110u)+8u); p[i]=v; x^=x>>15;x*=2246822519u;x^=x>>13;}}
__global__ void ih(uint16_t* p,size_t n,uint32_t s){size_t i=blockIdx.x*(size_t)blockDim.x+threadIdx.x;uint32_t x=(uint32_t)i*3266489917u^s;x^=x>>13;x*=668265263u;for(;i<n;i+=(size_t)gridDim.x*blockDim.x){__half h=__float2half_rn(((float)(x%2000u)-1000.f)/1000.f);p[i]=(uint16_t)__half_as_ushort(h);x^=x>>15;x*=2246822519u;}}
int main(int argc, char** argv) {
    int M = argc > 1 ? atoi(argv[1]) : 32;
    cudaFree(0);
    Fp8GemmWorkspace ws; CK(ws.init(64, 32768, 32768));
    struct Sh { const char* n; int N, K, g; };
    Sh sh[] = {{"wqkv_a",1792,5120,1},{"wq_b",8192,1280,1},{"wo_a",1024,4096,2},{"wo_b",5120,2048,1}};
    const int COPIES = 12;
    double tot_fp8 = 0, tot_fp4 = 0;
    for (auto& s : sh) {
        int rows = s.N*s.g, cols = s.K;
        size_t wb = (size_t)rows*cols, sb = (size_t)((rows+31)/32)*((cols+31)/32);
        std::vector<Fp8Block32Mat> w8(COPIES);
        std::vector<v2_dec_fp4::Mxfp4DecMat> w4(COPIES);
        for (int c = 0; c < COPIES; ++c) {
            w8[c].rows = rows; w8[c].cols = cols;
            CK(cudaMalloc((void**)&w8[c].weight, wb)); CK(cudaMalloc((void**)&w8[c].scale, sb));
            iu<<<1024,256>>>(const_cast<uint8_t*>(w8[c].weight), wb, 7+c);
            CK(cudaMemset(const_cast<uint8_t*>(w8[c].scale), 120, sb));
            cudaError_t ce = v2_dec_fp4::convert_fp8_to_mxfp4_dec(w8[c], w4[c], 0, 1, "cos");
            CK(ce);
        }
        BF *x=nullptr, *y=nullptr; __half* scr=nullptr;
        CK(cudaMalloc(&x, (size_t)16*cols*s.g*2));
        CK(cudaMalloc(&y, (size_t)16*rows*2));
        ih<<<256,256>>>((uint16_t*)x, (size_t)16*cols*s.g, 9);
        CK(cudaMalloc(&scr, (size_t)16*cols*2));
        auto bench = [&](auto fn, int reps) {
            fn(0); CK(cudaDeviceSynchronize());
            cudaEvent_t a,b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
            CK(cudaEventRecord(a,0));
            for (int i = 0; i < reps; ++i) fn(i);
            CK(cudaEventRecord(b,0)); CK(cudaEventSynchronize(b));
            float ms=0; CK(cudaEventElapsedTime(&ms,a,b));
            cudaEventDestroy(a); cudaEventDestroy(b);
            return double(ms)*1000.0/reps;
        };
        const int reps = 40;
        double us_fp8 = 0, us_fp4 = 0;
        if (M <= 16) {
            us_fp8 = bench([&](int r){ CK(ws.gemm_bf16_out(x, w8[r&(COPIES-1)], y, M, 0)); }, reps);
            us_fp4 = bench([&](int r){ CK(v2_dec_fp4::dec_fp4_gemm_bf16_out(w4[r&(COPIES-1)], x, y, M, s.g, scr, 0)); }, reps);
        } else {
            const int M16 = 16;
            us_fp8 = bench([&](int r){ CK(ws.gemm_bf16_out(x, w8[r&(COPIES-1)], y, M, 0)); }, reps);
            us_fp4 = bench([&](int r){
                CK(v2_dec_fp4::dec_fp4_gemm_bf16_out(w4[r&(COPIES-1)], x, y, M16, s.g, scr, 0));
                CK(v2_dec_fp4::dec_fp4_gemm_bf16_out(w4[r&(COPIES-1)], x+(size_t)M16*cols*s.g, y+(size_t)M16*rows, M-M16, s.g, scr, 0));
            }, reps);
        }
        tot_fp8 += us_fp8; tot_fp4 += us_fp4;
        printf("%-8s M=%2d FP8=%7.2f us  dec_fp4(chunk16)=%7.2f us  ratio=%.2fx\n",
               s.n, M, us_fp8, us_fp4, us_fp4/us_fp8);
        for (int c = 0; c < COPIES; ++c) { cudaFree((void*)w8[c].weight); cudaFree((void*)w8[c].scale); v2_dec_fp4::free_mxfp4_dec_mat(w4[c]); }
        cudaFree(x); cudaFree(y); cudaFree(scr);
    }
    printf("SUM per layer M=%d: FP8=%.2f us dec_fp4=%.2f us (37L FP8=%.2f ms fp4=%.2f ms)\n",
           M, tot_fp8, tot_fp4, tot_fp8*37/1000.0, tot_fp4*37/1000.0);
    return 0;
}
