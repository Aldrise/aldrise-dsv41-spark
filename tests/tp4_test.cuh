#pragma once
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

static void check(cudaError_t e) {
    if (e != cudaSuccess) {
        fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}
#define REQUIRE(cond) do { if (!(cond)) { fprintf(stderr,"FAIL %d: %s\n",__LINE__,#cond); std::exit(1); } } while(0)
template<class T> struct Device {
    T* p;
    size_t n;
    explicit Device(size_t count) : n(count) { check(cudaMalloc(&p,n*sizeof(T))); }
    ~Device() { cudaFree(p); }
    Device(const Device&) = delete;
    void clear(int v=0) { check(cudaMemset(p,v,n*sizeof(T))); }
    void set(const std::vector<T>& x) {
        REQUIRE(x.size() == n);
        check(cudaMemcpy(p,x.data(),n*sizeof(T),cudaMemcpyHostToDevice));
    }
    std::vector<T> get() {
        std::vector<T> x(n);
        check(cudaMemcpy(x.data(),p,n*sizeof(T),cudaMemcpyDeviceToHost));
        return x;
    }
};
