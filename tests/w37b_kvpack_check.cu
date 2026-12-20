// Wave 37B / Mission 3: exact bit-level check of KV_AG_FP8 pack/decode path
// (pack_kv_mxfp8_544 on raw BF16 -> decode_win_cur_bf16_packed) vs the
// non-packed prefill path (quantize_inplace_fp8_grid on the same raw BF16).
#include "dsv41_aldrise.cuh"
#include "v2_sp64_attn.cuh"
#include <cstdio>
#include <vector>
using namespace aldrise_dsv41;
using B = __nv_bfloat16;
__global__ void fill_k(B* p, int n, uint32_t seed, int mode) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint32_t x = (uint32_t)i * 2654435761u ^ seed;
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15;
    float v;
    if (mode == 0) v = (float(int(x & 0xffffu) - 32768)) / 32768.0f * 4.0f;
    else if (mode == 1) {
        uint16_t raw = uint16_t(i & 0xffff);
        if ((raw & 0x7f80) == 0x7f80) raw = 0x3f80;
        uint32_t u = uint32_t(raw) << 16; __builtin_memcpy(&v, &u, 4);
    } else {
        int e = int(x % 60u) - 30;
        v = ldexpf((x & 0x10000) ? 1.0f : -1.0f, e) * (1.0f + float(int((x >> 8) & 127)) / 128.0f);
    }
    p[i] = __float2bfloat16_rn(v);
}
int main() {
    cudaFree(0);
    int total_diffs = 0;
    for (int mode = 0; mode < 3; ++mode) {
        const int M = 64, K = 512, pad = 64;
        B *a = nullptr, *b = nullptr, *dec = nullptr;
        uint8_t* pk = nullptr;
        cudaMalloc(&a, (size_t)M * K * 2);
        cudaMalloc(&b, (size_t)M * K * 2);
        cudaMalloc(&dec, (size_t)pad * K * 2);
        cudaMalloc(&pk, (size_t)pad * sp64::kvfp4::KVAG8_ROW_BYTES);
        fill_k<<<64, 256>>>(a, M * K, 1234u + mode, mode);
        cudaMemcpy(b, a, (size_t)M * K * 2, cudaMemcpyDeviceToDevice);
        cudaError_t e = Fp8GemmWorkspace::quantize_inplace_fp8_grid(a, M, K, 0);
        if (e != cudaSuccess) { printf("quant err %s\n", cudaGetErrorString(e)); return 1; }
        e = sp64::kvfp4::pack_kv_mxfp8_544(b, pk, M, pad, 0);
        if (e != cudaSuccess) { printf("pack err %s\n", cudaGetErrorString(e)); return 1; }
        cudaMemset(dec, 0, (size_t)pad * K * 2);
        e = sp64::kvfp4::decode_win_cur_bf16_packed(pk, dec, 0, M, 0);
        if (e != cudaSuccess) { printf("dec err %s\n", cudaGetErrorString(e)); return 1; }
        cudaDeviceSynchronize();
        std::vector<uint16_t> ha((size_t)M * K), hd((size_t)pad * K);
        cudaMemcpy(ha.data(), a, (size_t)M * K * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(hd.data(), dec, (size_t)pad * K * 2, cudaMemcpyDeviceToHost);
        long long diffs = 0; int shown = 0;
        for (size_t i = 0; i < ha.size(); ++i) {
            if (ha[i] != hd[i]) {
                ++diffs;
                if (shown < 8) {
                    float fa, fd;
                    uint32_t ua = uint32_t(ha[i]) << 16, ud = uint32_t(hd[i]) << 16;
                    __builtin_memcpy(&fa, &ua, 4); __builtin_memcpy(&fd, &ud, 4);
                    printf("mode%d diff i=%zu (r=%zu c=%zu): quant=%.9g (0x%04x) packdec=%.9g (0x%04x)\n",
                           mode, i, i / K, i % K, fa, ha[i], fd, hd[i]);
                    ++shown;
                }
            }
        }
        printf("mode=%d rows=%d pad=%d diffs=%lld / %zu\n", mode, M, pad, diffs, ha.size());
        total_diffs += int(diffs);
        cudaFree(a); cudaFree(b); cudaFree(dec); cudaFree(pk);
    }
    return total_diffs ? 1 : 0;
}
