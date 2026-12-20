// Coefficients must be identical for a row in a full matrix, a short
// verification batch and the local stripe of a cropped layer.
#include "mhc_kernels_impl.cuh"
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <cstring>
#include <random>

using namespace aldrise_dsv41::mhc_detail;
static void checked(cudaError_t status) {
    if(status!=cudaSuccess){
        std::fprintf(stderr,"%s\n",cudaGetErrorString(status));
        std::exit(1);
    }
}
template<typename T> struct Buffer {
    T* data=nullptr;
    explicit Buffer(size_t size){checked(cudaMalloc(&data,size*sizeof(T)));}
    ~Buffer(){cudaFree(data);}
    Buffer(const Buffer&)=delete;
};

// Ties on either side of 1 both round to 1 in BF16. Normalizing the
// unrounded FP32 collapse would yield different values in the two halves.
static void check_collapse() {
    using bf = __nv_bfloat16;
    std::vector<bf> copies(kStream, __float2bfloat16(0.f));
    std::vector<bf> ones(kDim, __float2bfloat16(1.f));
    for (int j=0; j<kDim; ++j) {
        copies[j] = ones[j];
        copies[kDim+j] = __float2bfloat16(j<kDim/2 ? 1.f/256 : -1.f/512);
    }
    float coefficients[24] = {1, 1, 0, 0};
    for (int i=0; i<4; ++i) coefficients[8+5*i] = 1.f;
    Buffer<bf> h(kStream), weight(kDim), collapsed(kDim), updated(kStream), x(kDim);
    Buffer<float> pre(24);
    checked(cudaMemcpy(h.data,copies.data(),kStream*2,cudaMemcpyHostToDevice));
    checked(cudaMemcpy(weight.data,ones.data(),kDim*2,cudaMemcpyHostToDevice));
    checked(cudaMemcpy(pre.data,coefficients,sizeof(coefficients),cudaMemcpyHostToDevice));
    checked(cudaMemset(x.data,0,kDim*2));
    for (int fused=0; fused<=1; ++fused) {
        checked(cudaMemset(collapsed.data,0,kDim*2));
        if (fused) launch_mhc_post_and_next_collapse(x.data,h.data,pre.data+4,
            pre.data+8,updated.data,pre.data,weight.data,collapsed.data,nullptr,-1,1,nullptr);
        else launch_mhc_collapse_rmsnorm(h.data,pre.data,weight.data,collapsed.data,1,nullptr);
        checked(cudaGetLastError());
        std::vector<bf> got(kDim);
        checked(cudaMemcpy(got.data(),collapsed.data,kDim*2,cudaMemcpyDeviceToHost));
        if (std::memcmp(got.data(),ones.data(),kDim*2)) {
            std::fprintf(stderr,"mHC collapse must round before normalization, fused=%d\n",fused);
            std::exit(1);
        }
    }
    std::puts("PASS BF16 collapse before RMSNorm, standalone and fused");
}

int main() {
    check_collapse();
    constexpr int rows=513;
    std::mt19937 rng(781u);
    std::uniform_real_distribution<float> rand(-1.f,1.f);
    std::vector<__nv_bfloat16> input(size_t(rows)*kStream);
    for(auto& x:input)x=__float2bfloat16_rn(rand(rng));
    std::vector<float> f(size_t(kStream)*kMix+3+kMix);
    for(auto& x:f)x=rand(rng);
    Buffer<__nv_bfloat16> h(input.size());
    Buffer<float> fn(f.size()),rms(rows*8),mix(rows*8*kMix),out(rows*kMix);
    checked(cudaMemcpy(fn.data,f.data(),f.size()*sizeof(float),cudaMemcpyHostToDevice));
    const float* scale=fn.data+kStream*kMix;
    auto compute=[&](int count,int offset,int step) {
        checked(cudaMemcpy2D(h.data,kStream*2,&input[offset*kStream],size_t(step)*kStream*2,
                             kStream*2,count,cudaMemcpyHostToDevice));
        launch_mhc_compute_coeffs(h.data,fn.data,scale,scale+3,rms.data,mix.data,nullptr,
            out.data,out.data+count*4,out.data+count*8,count,nullptr);
        checked(cudaGetLastError());
        std::vector<float> result(count*kMix);
        checked(cudaMemcpy(result.data(),out.data,result.size()*sizeof(float),cudaMemcpyDeviceToHost));
        return result;
    };
    auto ref=compute(rows,0,1);
    for(int stripe=0;stripe<4;++stripe) {
        for(int m=1;m<=(rows+3-stripe)/4;++m) {
            if(m>66 && m<127)continue;
            auto got=compute(m,stripe,4);
            for(int i=0;i<m;i++)for(int channel:{0,4,8}) {
                auto w=channel==8?16:4;
                if(std::memcmp(&got[m*channel+i*w],&ref[rows*channel+(stripe+4*i)*w],w*sizeof(float))) {
                    std::fprintf(stderr,"mHC mismatch at stripe=%d M=%d local row=%d channel=%d\n",stripe,m,i,channel);
                    return 1;
                }
            }
        }
    }
    std::puts("PASS striped mHC including all verify widths and cropped tails");
}
