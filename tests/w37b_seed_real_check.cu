// Wave 37B: real-GEMM exactness of batched seed_rings (one GEMM over packed
// taps) vs per-slot GEMMs for the MTP main_proj/wkv shapes.
#include "dsv41_aldrise.cuh"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdio>
#include <vector>
#include <algorithm>
using namespace aldrise_dsv41;
using BF = __nv_bfloat16;
#define CK(x) do { cudaError_t e_=(x); if (e_!=cudaSuccess) { printf("ERR %d %s: %s\n", __LINE__, #x, cudaGetErrorString(e_)); return 2; } } while(0)
__global__ void iu(uint8_t* p, size_t n, uint32_t s) {
    size_t i = blockIdx.x*(size_t)blockDim.x + threadIdx.x;
    for (; i < n; i += (size_t)gridDim.x*blockDim.x) {
        uint32_t x = uint32_t(i) * 2654435761u ^ s; x ^= x >> 15; x *= 2246822519u; x ^= x >> 13;
        p[i] = uint8_t(8u + (x % 111u));
    }
}
__global__ void ih(BF* p, size_t n, uint32_t s) {
    size_t i = blockIdx.x*(size_t)blockDim.x + threadIdx.x;
    for (; i < n; i += (size_t)gridDim.x*blockDim.x) {
        uint32_t x = uint32_t(i) * 2654435761u ^ s; x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15;
        p[i] = __float2bfloat16_rn(float(int(x & 1023u) - 512) / 512.0f);
    }
}
int main() {
    cudaFree(0);
    Fp8GemmWorkspace ws;
    CK(ws.init(1024, 16384, 32768));
    Fp8Block32Mat main_proj{}, wkv{};
    auto mk = [&](Fp8Block32Mat& m, int rows, int cols, uint32_t seed) -> cudaError_t {
        m.rows = rows; m.cols = cols; m.ld = 0; m.ld_scale = 0;
        cudaError_t e = cudaMalloc((void**)&m.weight, (size_t)rows*cols); if (e) return e;
        const size_t sb = (size_t)((rows+31)/32)*((cols+31)/32);
        e = cudaMalloc((void**)&m.scale, sb); if (e) return e;
        iu<<<1024,256>>>(const_cast<uint8_t*>(m.weight), (size_t)rows*cols, seed);
        iu<<<256,256>>>(const_cast<uint8_t*>(m.scale), sb, seed+7);
        return cudaSuccess;
    };
    CK(mk(main_proj, HIDDEN_DIM, 3*HIDDEN_DIM, 11));
    CK(mk(wkv, HEAD_DIM, HIDDEN_DIM, 29));
    const int MAXT = 56;
    BF *taps = nullptr, *x_per = nullptr, *x_bat = nullptr, *y_per = nullptr, *y_bat = nullptr, *kv_per=nullptr, *kv_bat=nullptr;
    CK(cudaMalloc(&taps, (size_t)MAXT * 3 * HIDDEN_DIM * 2));
    CK(cudaMalloc(&x_per, (size_t)MAXT * HIDDEN_DIM * 2));
    CK(cudaMalloc(&x_bat, (size_t)MAXT * HIDDEN_DIM * 2));
    CK(cudaMalloc(&y_per, (size_t)MAXT * HIDDEN_DIM * 2));
    CK(cudaMalloc(&y_bat, (size_t)MAXT * HIDDEN_DIM * 2));
    CK(cudaMalloc(&kv_per, (size_t)MAXT * HEAD_DIM * 2));
    CK(cudaMalloc(&kv_bat, (size_t)MAXT * HEAD_DIM * 2));
    ih<<<1024,256>>>(taps, (size_t)MAXT * 3 * HIDDEN_DIM, 3);
    std::vector<int> lens = {7,7,7,7,7,7,7,7}; // 8 slots total 12 rows
    int total = 0; for (int v : lens) total += v;
    printf("total rows=%d\n", total);
    // per-slot reference
    int off = 0;
    for (int sl = 0; sl < (int)lens.size(); ++sl) {
        int m = lens[sl];
        CK(ws.gemm_bf16_out(taps + (size_t)off * 3 * HIDDEN_DIM, main_proj,
                            y_per + (size_t)off * HIDDEN_DIM, m, 0));
        CK(ws.gemm_bf16_out(y_per + (size_t)off * HIDDEN_DIM, wkv,
                            kv_per + (size_t)off * HEAD_DIM, m, 0));
        off += m;
    }
    // batched
    CK(ws.gemm_bf16_out(taps, main_proj, y_bat, total, 0));
    CK(ws.gemm_bf16_out(y_bat, wkv, kv_bat, total, 0));
    CK(cudaDeviceSynchronize());
    std::vector<uint16_t> hp(total*HIDDEN_DIM), hb(total*HIDDEN_DIM);
    std::vector<uint16_t> kp(total*HEAD_DIM), kb(total*HEAD_DIM);
    CK(cudaMemcpy(hp.data(), y_per, hp.size()*2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hb.data(), y_bat, hb.size()*2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(kp.data(), kv_per, kp.size()*2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(kb.data(), kv_bat, kb.size()*2, cudaMemcpyDeviceToHost));
    auto diffs = [](const std::vector<uint16_t>& a, const std::vector<uint16_t>& b){
        long long d=0; for (size_t i=0;i<a.size();++i) d += (a[i]!=b[i]); return d; };
    printf("main_proj bit diffs=%lld / %zu ; wkv bit diffs=%lld / %zu\n",
           diffs(hp,hb), hp.size(), diffs(kp,kb), kp.size());
    return 0;
}
