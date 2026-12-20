// W6-A loopback 4-band large AllGather timing (4 virtual ranks on one GB10).
#include "v2_lean_rdma.cuh"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>
using namespace dsv41_v2;
#define CK(a) do{cudaError_t e_=(a); if(e_!=cudaSuccess){fprintf(stderr,"line %d %s: %s\n",__LINE__,#a,cudaGetErrorString(e_));exit(2);}}while(0)

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    const int m = argc > 1 ? std::atoi(argv[1]) : 4096;
    const int w = argc > 2 ? std::atoi(argv[2]) : 5328;
    const int reps = argc > 3 ? std::atoi(argv[3]) : 6;
    auto ports = detail::discover();
    std::sort(ports.begin(), ports.end(), [](auto a, auto b){ return a.subnet < b.subnet; });
    int cycle[4] = {0, 2, 1, 3};
    const int port = 35000 + getpid() % 15000;
    Ring ring[4];
    cudaStream_t st[4];
    uint8_t *d_agl[4], *d_agf[4];
    std::exception_ptr errs[4];
    std::thread th[4];
    const int lr = m / 4;
    std::vector<std::vector<uint8_t>> hl(4);
    for (int i = 0; i < 4; ++i) th[i] = std::thread([&, i]{
        try {
            auto cat = ports;
            for (int j = 0; j < 4; ++j) {
                int edge = ((i & 1) == j / 2) ? i : (i + 3) % 4;
                cat[j].subnet = 2 * edge + (j & 1);
            }
            int r = cycle[i];
            CK(cudaSetDevice(0));
            CK(cudaStreamCreateWithFlags(&st[r], cudaStreamNonBlocking));
            ring[r].init(r, "127.0.0.1", port, 16 + r, cat);
            CK(cudaMalloc(&d_agl[r], (size_t)lr * w));
            CK(cudaMalloc(&d_agf[r], (size_t)m * w));
        } catch (...) { errs[i] = std::current_exception(); }
    });
    for (auto& t : th) t.join();
    for (auto& e : errs) if (e) std::rethrow_exception(e);
    for (int r = 0; r < 4; ++r) {
        hl[r].resize((size_t)lr * w);
        uint32_t x = 0x9e3779b9u * (r + 1);
        for (auto& v : hl[r]) { x ^= x >> 13; x *= 0x85ebca6bu; v = uint8_t(x >> 24); }
        CK(cudaMemcpyAsync(d_agl[r], hl[r].data(), hl[r].size(), cudaMemcpyHostToDevice, st[r]));
    }
    for (int r = 0; r < 4; ++r) CK(cudaStreamSynchronize(st[r]));
    auto run_once = [&] {
        Ring::AgHandle h[4];
        for (int r = 0; r < 4; ++r) h[r] = ring[r].kick_allgather(d_agl[r], m, w, st[r]);
        for (int r = 0; r < 4; ++r) ring[r].finish_allgather(h[r], d_agf[r], st[r]);
        for (int r = 0; r < 4; ++r) CK(cudaStreamSynchronize(st[r]));
    };
    for (int i = 0; i < 2; ++i) run_once();
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < reps; ++i) run_once();
    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / reps;
    // correctness spot check rank0 row 0 and last row
    std::vector<uint8_t> got((size_t)m * w);
    CK(cudaMemcpy(got.data(), d_agf[0], got.size(), cudaMemcpyDeviceToHost));
    size_t diffs = 0;
    for (int i = 0; i < m; ++i)
        if (memcmp(&got[(size_t)i * w], &hl[i & 3][(size_t)(i / 4) * w], w) != 0) ++diffs;
    printf("[w6_ring_bench] m=%d w=%d reps=%d ms_per_ag=%.3f row_diffs=%zu\n", m, w, reps, ms, diffs);
    for (int r = 0; r < 4; ++r) { cudaFree(d_agl[r]); cudaFree(d_agf[r]); }
    return diffs ? 1 : 0;
}
