// Standalone A/B test of the original staged kernel and production decode
// dispatch. Compile with the engine's normal flags and link cuBLAS/Lt.
#include "../src/kernels_fp8_sm12x.cu"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace aldrise_dsv41;
namespace {
void check(cudaError_t err) {
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(err));
        std::exit(1);
    }
}

template <class T> T* allocate(size_t n) {
    T* d;
    check(cudaMalloc(&d, n * sizeof(T)));
    return d;
}

// Independent finite E4M3 values, including subnormals and signed zero.
__global__ void fill_fp8(uint8_t* v, int count, uint32_t seed, bool scale) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    uint32_t q = (i + seed) * 0x9e3779b9u;
    q = (q ^ (q >> 16)) * 0x21f0aaadu;
    q ^= q >> 16;
    v[i] = scale ? 114 + q % 13 : (q & 128) | ((q >> 8) % 127);
}

void test_quantize(cudaStream_t s) {
    constexpr unsigned cap = 4096 * 6144;
    auto x = allocate<__nv_bfloat16>(cap);
    auto out = allocate<uint8_t>(2 * (cap + cap / 32));
    fill_fp8<<<cap * 2 / 256, 256, 0, s>>>(reinterpret_cast<uint8_t*>(x), 2 * cap, 7, false);
    for (int m : {1, 3, 7, 16, 515, 4096}) {
        for (int k : {32, 576, 1280, 2048, 3072, 5120, 6144}) {
            const int n = m * k, bytes = n + n / 32;
            check(cudaMemsetAsync(out, 0xa5, bytes, s));
            check(cudaMemsetAsync(out + bytes, 0x5a, bytes, s));
            quantize_act_kernel<<<(n + 255) / 256, 256, 0, s>>>(x, out, out + n, m, k);
            check(launch_quant(x, out + bytes, out + bytes + n, m, k, s));
            check(cudaStreamSynchronize(s));
            std::vector<uint8_t> both(2 * bytes);
            check(cudaMemcpy(both.data(), out, 2 * bytes, cudaMemcpyDeviceToHost));
            if (memcmp(both.data(), both.data() + bytes, bytes)) {
                fprintf(stderr, "Quantization mismatch M=%d K=%d\n", m, k);
                std::exit(3);
            }
        }
    }
    check(cudaFree(x));
    check(cudaFree(out));
    puts("PASS activation and scale bytes for 42 shapes");
}
struct Projection {
    int n, k, groups;
    uint8_t *x, *xs, *w, *ws;
    Projection(int n, int k, int g, unsigned seed, cudaStream_t s) : n(n), k(k), groups(g) {
        auto init = [&](int size, bool scale) {
            auto p = allocate<uint8_t>(size);
            fill_fp8<<<(size + 255) / 256, 256, 0, s>>>(p, size, ++seed, scale);
            check(cudaGetLastError());
            return p;
        };
        x = init(16 * k * groups, false);
        xs = init(16 * k * groups / 32, true);
        w = init(n * k * groups, false);
        ws = init(n * k * groups / 1024, true);
    }
    Projection(const Projection&) = delete;
    ~Projection() {
        for (auto d : {x, xs, w, ws})
            check(cudaFree(d));
    }
    template <class T>
    void run(bool candidate, T* y, float* partials, int m, cudaStream_t s,
             DeviceStepState* skip = nullptr) const {
        int stride = n * groups * m;
        int sk = choose_split_k_48sm(n / 64, 1, groups, k / 32, m, stride, 4096ul * 32768);
        dim3 grid(n / 64, 1, sk * groups);
        auto launch = [&](auto* out) {
            using OutT = std::remove_pointer_t<decltype(out)>;
            if (candidate) {
                launch_fp8_mma<OutT>(grid, x, k * groups, xs, k * groups / 32, k / 32, k, w, k, ws, k / 32,
                                     n * k / 1024, n * k, out, n * groups, n, m, n, k, sk, stride, true, s,
                                     skip, 0);
            } else {
                fp8_mma_kernel<OutT, true><<<grid, 256, 0, s>>>(x, k * groups, xs, k * groups / 32, k / 32, k,
                                                                w, k, ws, k / 32, n * k / 1024, n * k, out,
                                                                n * groups, n, m, n, k, sk, stride, skip, 0);
            }
        };
        if (sk > 1) {
            launch(partials);
            reduce_splitk_kernel<T><<<(stride + 255) / 256, 256, 0, s>>>(partials, y, stride, sk, skip, 0);
        } else {
            launch(y);
        }
        check(cudaGetLastError());
    }
};

// Prewarm real Lt winners and check each exact, unpadded layout before
// launching it twice. The cached algo must match the predicted bucket.
static void test_buckets(cudaStream_t s) {
    using Cache=tp4::CublasLtAlgoCache;
    static_assert(Cache::bucket(1536)==1024 && Cache::bucket(1537)==2048 &&
                  Cache::bucket(3072)==2048 && Cache::bucket(3073)==4096 &&
                  Cache::bucket(6144)==4096 && Cache::bucket(6145)==8192 &&
                  Cache::bucket(12288)==8192 && Cache::bucket(12289)==16384);
    constexpr int k=1280,n=8192,cap=16384;
    WsState st{};
    tp4::detail::check(cublasLtCreate(&st.lt));
    st.invariant_lt=true;
    st.max_n=n;
    auto* scale=allocate<uint8_t>(Fp8GemmWorkspace::lt_packed_scale_bytes(cap,k));
    auto* w=allocate<uint8_t>(n*k);
    auto* x=allocate<uint8_t>(cap*k);
    auto* y=allocate<__nv_bfloat16>(2*size_t(cap)*n);
    st.lt_ws=allocate<uint8_t>(st.lt_ws_bytes);
    check(cudaMemsetAsync(scale,121,Fp8GemmWorkspace::lt_packed_scale_bytes(cap,k),s));
    fill_fp8<<<n*k/256,256,0,s>>>(w,n*k,77,false);
    fill_fp8<<<cap*k/256,256,0,s>>>(x,cap*k,123,false);
    for (int m : {1024,2048,4096,8192,16384,1021,1983,4081,8191,15863,16357,16353}) {
        cudaError_t err;
        auto* e=get_lt_entry(&st,{n,k,m,k,n,1,uintptr_t(scale),uintptr_t(scale)},err);
        check(err);
        tp4::Call call{e->desc,e->ldA,e->ldB,e->ldC,w,x,y};
        if (m==Cache::bucket(m)) {
            st.tuned.get(st.lt,call,st.lt_ws,st.lt_ws_bytes,s,true);
            continue;
        }
        tp4::Result hit{};
        if (!st.tuned.find(st.lt,call,hit) ||
            memcmp(&hit.algo,&e->heur.algo,sizeof(hit.algo)) || e->workspace_bytes!=Cache::workspace_bytes)
            std::exit(2);
        tp4::detail::check(call.launch(st.lt,hit,st.lt_ws,st.lt_ws_bytes,s));
        call.y=y+size_t(cap)*n;
        tp4::detail::check(call.launch(st.lt,hit,st.lt_ws,st.lt_ws_bytes,s));
        if(!tp4::verify(y,y,call.y,m,n,n,CUDA_R_16BF,s).pass()) std::exit(2);
        printf("PASS Lt M=%d bucket=%d algoCheck and 0-ULP repeat\n",m,Cache::bucket(m));
    }
    st.clear_cache();
    tp4::detail::check(cublasLtDestroy(st.lt));
    for (auto* p : {scale,w,x,static_cast<uint8_t*>(st.lt_ws)}) check(cudaFree(p));
    check(cudaFree(y));
}

// Compare the production narrow GEMV with the invariant Lt path. An
// unaligned raw scale view forces the latter with identical packed scales.
template<class T> void test_mx(int n,int k,int g,cudaStream_t s,int repeats) {
    Projection p(n,k,g,311,s);
    Fp8GemmWorkspace ws;
    check(ws.init(64,15360,32768));
    const int nr=n*g, size=16*nr;
    auto* lt=allocate<uint8_t>(ws.lt_packed_scale_bytes(nr,k));
    auto* unaligned=allocate<uint8_t>(nr*k/1024+1);
    check(cudaMemcpyAsync(unaligned+1,p.ws,nr*k/1024,cudaMemcpyDeviceToDevice,s));
    check(ws.pack_weight_scales_for_lt(p.ws,lt,nr,k,s));
    auto* x=ws.act_fp8_buf();
    auto* xs=ws.act_scale_buf();
    auto* y=allocate<T>(size*2);
    auto* skip=allocate<DeviceStepState>(1);
    check(cudaMemsetAsync(skip,0,sizeof(*skip),s));
    Fp8Block32Mat w{p.w,p.ws,lt,nr,k};
    auto run=[&](int id,int m) {
        auto mat=w;
        if (!id) mat.scale=unaligned+1;
        auto* out=y+id*size;
        if constexpr (sizeof(T)==4) check(ws.gemm_prequant_f32_out(x,xs,mat,out,m,s));
        else if(g==1) check(ws.gemm_prequant_bf16_out(x,xs,mat,out,m,s));
        else check(ws.grouped_woa_prequant_bf16(mat,out,m,g,s));
    };
    auto fill=[&] {
        check(cudaMemcpyAsync(x,p.x,k*g*16,cudaMemcpyDeviceToDevice,s));
        check(cudaMemcpyAsync(xs,p.xs,k*g*16/32,cudaMemcpyDeviceToDevice,s));
        check(cudaMemsetAsync(y,0x73,2*size*sizeof(T),s));
    };
    std::vector<T> cpu(size*2);
    auto compare=[&](int m) {
        check(cudaMemcpyAsync(cpu.data(),y,2*size*sizeof(T),cudaMemcpyDeviceToHost,s));
        check(cudaStreamSynchronize(s));
        if (std::memcmp(cpu.data(),cpu.data()+size,size*sizeof(T))) {
            fprintf(stderr,"MX mismatch n=%d k=%d g=%d m=%d\n",n,k,g,m);
            std::exit(2);
        }
    };
    fill();
    if (!try_mx_decode(x,xs,w,y+size,8,g,s,skip,0)) std::exit(2);
    compare(0);
    for (int m=1;m<=16;++m) {
        fill();
        run(0,m);
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        check(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal));
        run(1,m);
        check(cudaStreamEndCapture(s,&graph));
        check(cudaGraphInstantiate(&exec,graph,0));
        for (int i=0;i<2;++i) {
            check(cudaGraphLaunch(exec,s));
            compare(m);
        }
        check(cudaGraphExecDestroy(exec)); check(cudaGraphDestroy(graph));
    }
    if (repeats>0) {
        cudaEvent_t a,b;
        check(cudaEventCreate(&a)); check(cudaEventCreate(&b));
        auto* buf=allocate<uint8_t>(64<<20);
        for (int m : {1,7}) {
            std::vector<float> times[2];
            for (int i=-4;i<repeats;++i) for(int j=0;j<2;++j) {
                const int id=(i+4+j)%2;
                fill_fp8<<<(64<<20)/256,256,0,s>>>(buf,64<<20,43,false);
                check(cudaEventRecord(a,s)); run(id,m); check(cudaEventRecord(b,s));
                check(cudaEventSynchronize(b));
                float ms;
                check(cudaEventElapsedTime(&ms,a,b));
                if (i>=0) times[id].push_back(ms*1000);
            }
            for(auto& v:times) std::sort(v.begin(),v.end());
            printf("BENCH MX N=%d K=%d groups=%d M=%d Lt=%.2f LDG256=%.2f us\n",
                   n,k,g,m,times[0][repeats/2],times[1][repeats/2]);
        }
        check(cudaFree(buf));
        check(cudaEventDestroy(a)); check(cudaEventDestroy(b));
    }
    check(cudaFree(skip)); check(cudaFree(y)); check(cudaFree(lt)); check(cudaFree(unaligned));
}

// Exercise the production column dispatcher, including projections without
// a K split. Compare all live rows and the untouched tail against the
// independent staged launch. A changed shape must not silently skip this test.
template<class T> void test_columns(int n, int k, int groups, cudaStream_t stream) {
    Projection p(n, k, groups, 37, stream);
    const Fp8Block32Mat w{p.w, p.ws, nullptr, n * groups, k};
    const int capacity = 16 * n * groups;
    auto partial = allocate<float>(16 * capacity);
    auto out = allocate<T>(2 * capacity);
    auto skip = allocate<DeviceStepState>(1);
    check(cudaMemsetAsync(skip, 0, sizeof(DeviceStepState), stream));
    std::vector<T> host(2 * capacity);
    for (int m = 1; m <= 16; ++m) {
        const int sk = choose_split_k_48sm(n / 64, 1, groups, k / 32,
                                          m, m * n * groups, 16 * capacity);
        for (int pass = 0; pass < 2; ++pass) {
            const auto step = pass ? skip : nullptr;
            check(cudaMemsetAsync(out, 0x37, 2 * capacity * sizeof(T), stream));
            p.run(false, out, partial, m, stream, step);
            if (!try_fp8_columns(p.x, p.xs, w, out + capacity, m, groups, sk, stream, step, 0)) {
                fprintf(stderr, "missed dispatch n=%d k=%d groups=%d m=%d sk=%d\n", n, k, groups, m, sk);
                std::exit(2);
            }
            check(cudaGetLastError());
            check(cudaStreamSynchronize(stream));
            check(cudaMemcpy(host.data(), out, host.size() * sizeof(T), cudaMemcpyDeviceToHost));
            if (memcmp(host.data(), host.data() + capacity, capacity * sizeof(T))) {
                fprintf(stderr, "column mismatch n=%d k=%d groups=%d m=%d pass=%d\n", n, k, groups, m, pass);
                std::exit(2);
            }
        }
    }
    check(cudaFree(skip));
    check(cudaFree(out));
    check(cudaFree(partial));
}

template <class T> void test(int groups, int repeats, cudaStream_t stream) {
    Projection qkv(1792, 5120, 1, 17, stream), qb(groups * 4096, 1280, 1, 29, stream),
        oa(1024, 4096, groups, 47, stream), ob(5120, groups * 1024, 1, 53, stream);
    const int columns = 1792 + groups * 4096 + 1024 * groups + 5120;
    const int max_count = 16 * columns;
    auto output = allocate<T>(2 * max_count);
    auto partials = allocate<float>(16 * max_count);
    auto skip = allocate<DeviceStepState>(1);
    check(cudaMemsetAsync(skip, 0, sizeof(DeviceStepState), stream));
    check(cudaStreamSynchronize(stream));
    std::vector<T> expected(max_count), actual(max_count);
    size_t elems = 0;
    for (int m = 1; m <= 16; ++m) {
        auto project = [&](int id, DeviceStepState* state) {
            T* dst = output + id * max_count;
            for (auto* p : {&qkv, &qb, &oa, &ob}) {
                p->run(id, dst, partials, m, stream, state);
                dst += m * p->n * p->groups;
            }
        };
        check(cudaMemsetAsync(output, 0x37, 2 * max_count * sizeof(T), stream));
        project(1, skip);
        check(cudaStreamSynchronize(stream));
        auto compare = [&]() {
            check(cudaMemcpy(expected.data(), output, max_count * sizeof(T), cudaMemcpyDeviceToHost));
            check(
                cudaMemcpy(actual.data(), output + max_count, max_count * sizeof(T), cudaMemcpyDeviceToHost));
            if (memcmp(expected.data(), actual.data(), max_count * sizeof(T))) {
                fprintf(stderr, "Mismatch at groups=%d M=%d bytes=%zu\n", groups, m, sizeof(T));
                std::exit(2);
            }
        };
        compare();
        check(cudaMemsetAsync(output, 0xc0, m * columns * sizeof(T), stream));
        check(cudaStreamSynchronize(stream));
        cudaGraphExec_t exec[2];
        for (int id = 0; id < 2; ++id) {
            cudaGraph_t graph;
            check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            project(id, nullptr);
            check(cudaStreamEndCapture(stream, &graph));
            check(cudaGraphInstantiate(&exec[id], graph, nullptr, nullptr, 0));
            check(cudaGraphDestroy(graph));
            check(cudaGraphLaunch(exec[id], stream));
            check(cudaStreamSynchronize(stream));
        }
        compare();
        elems += size_t(m) * columns;
        if (repeats > 0) {
            cudaEvent_t event[3];
            for (auto& e : event)
                check(cudaEventCreate(&e));
            std::vector<double> us[2];
            for (int i = -4; i < repeats; ++i) {
                check(cudaEventRecord(event[0], stream));
                for (int j = 0; j < 2; ++j) {
                    check(cudaGraphLaunch(exec[(j + i + 4) & 1], stream));
                    check(cudaEventRecord(event[j + 1], stream));
                }
                check(cudaStreamSynchronize(stream));
                if (i >= 0)
                    for (int j = 0; j < 2; ++j) {
                        float ms;
                        check(cudaEventElapsedTime(&ms, event[j], event[j + 1]));
                        us[(j + i) & 1].push_back(1000. * ms);
                    }
            }
            for (auto& e : event)
                check(cudaEventDestroy(e));
            for (auto& v : us)
                std::sort(v.begin(), v.end());
            printf("heads=%d m=%d repeats=%d original_us=%.3f candidate_us=%.3f old_p95=%.3f new_p95=%.3f\n",
                   groups * 8, m, repeats, us[0][repeats / 2], us[1][repeats / 2], us[0][repeats * 95 / 100],
                   us[1][repeats * 95 / 100]);
            compare();
        }
        for (auto& e : exec)
            check(cudaGraphExecDestroy(e));
    }
    printf("PASS %zu %s elements at %d heads and M=1..16, skip and graph outputs match\n", elems,
           sizeof(T) == 4 ? "FP32" : "BF16", groups * 8);
    check(cudaFree(partials));
    check(cudaFree(skip));
    check(cudaFree(output));
}
} // namespace

int main(int argc, char** argv) {
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    test_quantize(stream);
    test_buckets(stream);
    setenv("DSV41_INVARIANT_FP8","1",1);
    const int reps=argc>1 ? std::atoi(argv[1]) : 0;
    test_mx<__nv_bfloat16>(1792,5120,1,stream,reps);
    for(int g : {2,3}) {
        test_mx<__nv_bfloat16>(4096*g,1280,1,stream,reps);
        test_mx<__nv_bfloat16>(1024,4096,g,stream,reps);
        test_mx<__nv_bfloat16>(5120,1024*g,1,stream,reps);
        test_mx<float>(g==2?1152:1536,5120,1,stream,reps);
        test_mx<float>(5120,g==2?576:768,1,stream,reps);
    }
    test_mx<__nv_bfloat16>(25600,6144,1,stream,reps);
    puts("PASS 11 TP3/TP4 LDG.256 MX shapes (+Engram 25600x6144) vs cuBLASLt M=1..16, skips, tails and graph replays");
    test_columns<__nv_bfloat16>(1792, 5120, 1, stream);
    test_columns<__nv_bfloat16>(4096, 1280, 1, stream);
    test_columns<float>(5120, 768, 1, stream);
    for (int g : {2, 3}) {
        test_columns<__nv_bfloat16>(4096 * g, 1280, 1, stream);
        test_columns<__nv_bfloat16>(1024, 4096, g, stream);
        test_columns<__nv_bfloat16>(5120, 1024 * g, 1, stream);
        test_columns<float>(g == 2 ? 1152 : 1536, 5120, 1, stream);
    }
    printf("PASS 11 FP8 column shapes, 16 widths, active and skipped\n");
    for (int groups : {3, 2}) {
        test<float>(groups, 0, stream);
        test<__nv_bfloat16>(groups, argc > 1 ? std::atoi(argv[1]) : 0, stream);
    }
    check(cudaStreamDestroy(stream));
}
