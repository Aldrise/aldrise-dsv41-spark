#pragma once
// CUDA 13, C++17. Tune only during engine startup. The cache owns
// algorithms by shape, never pointers to another workspace's tensors.
// Column-major FP32 compute, host alpha, beta=0, C=D BF16 or FP32.
#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <tuple>
#include <vector>
#include <unistd.h>

namespace tp4 {
using Result = cublasLtMatmulHeuristicResult_t;
constexpr size_t MiB = size_t(1)<<20;
struct Call {
    cublasLtMatmulDesc_t op;
    cublasLtMatrixLayout_t a,b,c;
    const void *w,*x;
    void *y;
    float alpha=1;
    cublasLtMatrixLayout_t d=nullptr;
    cublasLtMatrixLayout_t out_layout() const { return d ? d : c; }
    cublasStatus_t launch(cublasLtHandle_t h, const Result& r, void* ws, size_t bytes,
                          cudaStream_t s) const {
        const float zero=0;
        const cublasLtMatrixLayout_t dl = out_layout();
        const void* cptr = (d && d != c) ? nullptr : y;
        return cublasLtMatmul(h,op,&alpha,w,a,x,b,&zero,cptr,c,y,dl,&r.algo,ws,bytes,s);
    }
};
namespace detail {
inline void check(cudaError_t e) {
    if(e!=cudaSuccess) throw (e==cudaErrorMemoryAllocation ? CUBLAS_STATUS_ALLOC_FAILED :
                                                           CUBLAS_STATUS_EXECUTION_FAILED);
}
inline void check(cublasStatus_t e) { if(e!=CUBLAS_STATUS_SUCCESS) throw e; }
struct Buffer {
    void* p=nullptr;
    explicit Buffer(size_t bytes){ check(cudaMalloc(&p,bytes)); }
    ~Buffer(){ cudaFree(p); }
    Buffer(const Buffer&)=delete;
};
struct Event {
    cudaEvent_t e;
    Event(){ check(cudaEventCreate(&e)); }
    ~Event(){ cudaEventDestroy(e); }
    Event(const Event&)=delete;
};
template<class T> inline T layout(cublasLtMatrixLayout_t l,cublasLtMatrixLayoutAttribute_t attr) {
    T v{}; size_t n=0;
    check(cublasLtMatrixLayoutGetAttribute(l,attr,&v,sizeof v,&n));
    if(n!=sizeof v) throw CUBLAS_STATUS_INVALID_VALUE;
    return v;
}
inline int attr(cublasLtMatmulDesc_t d,cublasLtMatmulDescAttributes_t id){
    int v=0; size_t n=0;
    check(cublasLtMatmulDescGetAttribute(d,id,&v,sizeof v,&n));
    return v;
}
    struct Key {
    int m,n,k,at,bt,ct,ta,tb,epilogue;
    // Distinguish scalar FP8, MXFP8 and grouped WO layouts on identical shapes.
    int sa,sb;
    int64_t lda,ldb,ldc;
    int inv;
    Key() = default;
    auto fields() const { return std::tie(m,n,k,at,bt,ct,ta,tb,epilogue,sa,sb,lda,ldb,ldc,inv); }
    bool operator<(const Key& o) const { return fields()<o.fields(); }
    explicit Key(const Call& p) {
        ta=attr(p.op,CUBLASLT_MATMUL_DESC_TRANSA);
        tb=attr(p.op,CUBLASLT_MATMUL_DESC_TRANSB);
        epilogue=attr(p.op,CUBLASLT_MATMUL_DESC_EPILOGUE);
        sa=attr(p.op,CUBLASLT_MATMUL_DESC_A_SCALE_MODE);
        sb=attr(p.op,CUBLASLT_MATMUL_DESC_B_SCALE_MODE);
        const auto dl = p.out_layout();
        at=layout<int>(p.a,CUBLASLT_MATRIX_LAYOUT_TYPE);
        bt=layout<int>(p.b,CUBLASLT_MATRIX_LAYOUT_TYPE);
        ct=layout<int>(dl,CUBLASLT_MATRIX_LAYOUT_TYPE);
        lda=layout<int64_t>(p.a,CUBLASLT_MATRIX_LAYOUT_LD);
        ldb=layout<int64_t>(p.b,CUBLASLT_MATRIX_LAYOUT_LD);
        ldc=layout<int64_t>(dl,CUBLASLT_MATRIX_LAYOUT_LD);
        m=layout<uint64_t>(dl,CUBLASLT_MATRIX_LAYOUT_COLS);
        n=layout<uint64_t>(dl,CUBLASLT_MATRIX_LAYOUT_ROWS);
        k=layout<uint64_t>(p.a,ta==CUBLAS_OP_N?CUBLASLT_MATRIX_LAYOUT_COLS:CUBLASLT_MATRIX_LAYOUT_ROWS);
        if(m<=0 || n<=0 || k<=0 || ldc<n || (ct!=CUDA_R_16BF && ct!=CUDA_R_32F && ct!=CUDA_R_8F_E4M3))
            throw CUBLAS_STATUS_NOT_SUPPORTED;
    }
};
struct Sums { double xy,xx,yy; unsigned mismatch,invalid,reference_diff; };
template<class T> static __global__ void compare(const T* ref,const T* first,const T* repeat,
        size_t count,int n,int ld,Sums* sums){
    double xy=0,xx=0,yy=0;
    unsigned diff=0,invalid=0,reference_diff=0;
    for(size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<count;
        i+=size_t(gridDim.x)*blockDim.x){
        size_t j=ld==n?i:i/n*ld+i%n;
        float a=float(ref[j]), b=float(first[j]), c=float(repeat[j]);
        // BF16 -> FP32 is exact, including the sign of zero. Reject all nonfinite data.
        diff+=__float_as_uint(b)!=__float_as_uint(c);
        reference_diff+=__float_as_uint(a)!=__float_as_uint(b);
        invalid+=!isfinite(a)||!isfinite(b)||!isfinite(c);
        xy+=double(a)*b; xx+=double(a)*a; yy+=double(b)*b;
    }
    for(int i=16;i;i/=2){
        xy+=__shfl_down_sync(0xffffffff,xy,i);
        xx+=__shfl_down_sync(0xffffffff,xx,i);
        yy+=__shfl_down_sync(0xffffffff,yy,i);
        diff+=__shfl_down_sync(0xffffffff,diff,i);
        reference_diff+=__shfl_down_sync(0xffffffff,reference_diff,i);
        invalid+=__shfl_down_sync(0xffffffff,invalid,i);
    }
    if(!(threadIdx.x&31)){
        atomicAdd(&sums->xy,xy); atomicAdd(&sums->xx,xx); atomicAdd(&sums->yy,yy);
        atomicAdd(&sums->reference_diff,reference_diff);
        atomicAdd(&sums->mismatch,diff); atomicAdd(&sums->invalid,invalid);
    }
}
static __global__ void compare_mxfp8(const uint8_t* ref, const uint8_t* sref,
        const uint8_t* first, const uint8_t* sfirst,
        const uint8_t* repeat, const uint8_t* srepeat,
        int m, int n, int ld, Sums* sums) {
    const int ng = (n + 31) / 32;
    const int nk4 = (ng + 3) / 4;
    const size_t count = size_t(m) * size_t(n);
    auto ue8m0 = [](uint8_t e) -> float {
        if (e == 255u) return __uint_as_float(0x7fc00000u);
        if (e == 0u) return __uint_as_float(0x00400000u);
        return __uint_as_float(uint32_t(e) << 23);
    };
    double xy = 0, xx = 0, yy = 0;
    unsigned diff = 0, invalid = 0, reference_diff = 0;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += size_t(gridDim.x) * blockDim.x) {
        const int col = int(i / size_t(n));
        const int row = int(i % size_t(n));
        const size_t j = size_t(col) * size_t(ld) + size_t(row);
        const int g = row >> 5;
        const size_t sidx = (size_t(col >> 7) * size_t(nk4) + size_t(g >> 2)) * 512u +
                            size_t(col & 31) * 16u + size_t((col >> 5) & 3) * 4u + size_t(g & 3);
        const uint8_t r0 = ref[j], f0 = first[j], p0 = repeat[j];
        const uint8_t sr = sref[sidx], sf = sfirst[sidx], sp = srepeat[sidx];
        diff += (f0 != p0) || (sf != sp);
        reference_diff += (r0 != f0) || (sr != sf);
        __nv_fp8_e4m3 er, ef, ep;
        er.__x = r0; ef.__x = f0; ep.__x = p0;
        const float a = float(er) * ue8m0(sr);
        const float b = float(ef) * ue8m0(sf);
        const float c = float(ep) * ue8m0(sp);
        invalid += !isfinite(a) || !isfinite(b) || !isfinite(c);
        xy += double(a) * b; xx += double(a) * a; yy += double(b) * b;
    }
    for (int i = 16; i; i /= 2) {
        xy += __shfl_down_sync(0xffffffff, xy, i);
        xx += __shfl_down_sync(0xffffffff, xx, i);
        yy += __shfl_down_sync(0xffffffff, yy, i);
        diff += __shfl_down_sync(0xffffffff, diff, i);
        reference_diff += __shfl_down_sync(0xffffffff, reference_diff, i);
        invalid += __shfl_down_sync(0xffffffff, invalid, i);
    }
    if (!(threadIdx.x & 31)) {
        atomicAdd(&sums->xy, xy); atomicAdd(&sums->xx, xx); atomicAdd(&sums->yy, yy);
        atomicAdd(&sums->reference_diff, reference_diff);
        atomicAdd(&sums->mismatch, diff); atomicAdd(&sums->invalid, invalid);
    }
}
} // detail

struct Accuracy {
    double cosine;
    unsigned changes,invalid,reference_diff;
    bool pass() const {return !changes && !invalid && cosine>=0.99999999;}
};
inline Accuracy verify(const void* ref,const void* a,const void* b,int m,int n,int ld,int ct,cudaStream_t s,
                       const void* sref=nullptr,const void* sa=nullptr,const void* sb=nullptr){
    using namespace detail;
    Buffer scratch(sizeof(Sums));
    auto* d=static_cast<Sums*>(scratch.p);
    check(cudaMemsetAsync(d,0,sizeof(Sums),s));
    auto launch=[&](auto v){
        using T=decltype(v);
        compare<T><<<384,256,0,s>>>((const T*)ref,(const T*)a,(const T*)b,size_t(m)*n,n,ld,d);
    };
    if(ct==CUDA_R_32F) launch(float{});
    else if(ct==CUDA_R_16BF) launch(__nv_bfloat16{});
    else if(ct==CUDA_R_8F_E4M3 && sref && sa && sb)
        compare_mxfp8<<<384,256,0,s>>>((const uint8_t*)ref,(const uint8_t*)sref,
                                       (const uint8_t*)a,(const uint8_t*)sa,
                                       (const uint8_t*)b,(const uint8_t*)sb,m,n,ld,d);
    else throw CUBLAS_STATUS_NOT_SUPPORTED;
    check(cudaGetLastError());
    Sums h{};
    check(cudaMemcpyAsync(&h,d,sizeof h,cudaMemcpyDeviceToHost,s));
    check(cudaStreamSynchronize(s));
    double cos=h.xx>0 && h.yy>0 ? h.xy/std::sqrt(h.xx*h.yy) : 0;
    return {std::min(cos,1.),h.mismatch,h.invalid,h.reference_diff};
}
inline int heuristics(cublasLtHandle_t h,const Call& p,size_t bytes,Result* out,int limit){
    cublasLtMatmulPreference_t pref{};
    detail::check(cublasLtMatmulPreferenceCreate(&pref));
    auto st=cublasLtMatmulPreferenceSetAttribute(pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                 &bytes,sizeof bytes);
    int count=0;
    if(st==0) st=cublasLtMatmulAlgoGetHeuristic(h,p.op,p.a,p.b,p.c,p.out_layout(),pref,limit,out,&count);
    cublasLtMatmulPreferenceDestroy(pref);
    detail::check(st);
    return count;
}
// A negative SPLITK_NUM permits automatic partitioning. An algorithm
// can be repeatable at the bucket and change its reduction at M+1.
inline bool single_k(const Result& r) {
    int split=0;
    size_t len=0;
    return cublasLtMatmulAlgoConfigGetAttribute(&r.algo,CUBLASLT_ALGO_CONFIG_SPLITK_NUM,
        &split,sizeof(split),&len)==CUBLAS_STATUS_SUCCESS && len==sizeof(split) && split>=0 && split<=1;
}
inline Result baseline(cublasLtHandle_t h,const Call& p){
    Result r{};
    if(heuristics(h,p,MiB,&r,1)!=1 || r.state!=0 || r.workspaceSize>MiB)
        throw CUBLAS_STATUS_NOT_SUPPORTED;
    return r;
}
class CublasLtAlgoCache {
public:
    static constexpr size_t workspace_bytes=16*MiB;
    struct Winner { Result algo; Accuracy validation; int returned,timed; };
    void clear(){ entries.clear(); }
    size_t size() const {return entries.size();}
    static uint64_t fnv1a64(const void* data, size_t n) {
        uint64_t h = 14695981039346656037ull;
        const uint8_t* p = static_cast<const uint8_t*>(data);
        for (size_t i = 0; i < n; ++i) { h ^= p[i]; h *= 1099511628211ull; }
        return h;
    }
    struct DiskHeader {
        char magic[8];
        uint64_t sig;
        uint32_t count;
        uint32_t entry_bytes;
        uint64_t checksum;
    };
    struct DiskEntry { detail::Key key; Winner win; };
    bool save_file(const char* path, uint64_t sig) const {
        if (!path || !*path || entries.empty()) return false;
        std::vector<DiskEntry> vec;
        vec.reserve(entries.size());
        for (const auto& kv : entries) vec.push_back({kv.first, kv.second});
        DiskHeader hdr{};
        std::memcpy(hdr.magic, "ALDRLT1", 8);
        hdr.sig = sig;
        hdr.count = uint32_t(vec.size());
        hdr.entry_bytes = uint32_t(sizeof(DiskEntry));
        hdr.checksum = fnv1a64(vec.data(), vec.size() * sizeof(DiskEntry));
        std::string tmp = std::string(path) + ".tmp." + std::to_string(unsigned(::getpid()));
        FILE* f = std::fopen(tmp.c_str(), "wb");
        if (!f) return false;
        bool ok = std::fwrite(&hdr, sizeof(hdr), 1, f) == 1 &&
                  std::fwrite(vec.data(), sizeof(DiskEntry), vec.size(), f) == vec.size() &&
                  std::fflush(f) == 0;
        if (std::fclose(f) != 0) ok = false;
        if (!ok) { std::remove(tmp.c_str()); return false; }
        if (std::rename(tmp.c_str(), path) != 0) { std::remove(tmp.c_str()); return false; }
        return true;
    }
    bool load_file(const char* path, uint64_t sig) {
        if (!path || !*path) return false;
        FILE* f = std::fopen(path, "rb");
        if (!f) return false;
        DiskHeader hdr{};
        if (std::fread(&hdr, sizeof(hdr), 1, f) != 1 ||
            std::memcmp(hdr.magic, "ALDRLT1", 8) != 0 ||
            hdr.sig != sig || hdr.entry_bytes != uint32_t(sizeof(DiskEntry)) ||
            hdr.count == 0 || hdr.count > 4096) {
            std::fclose(f);
            return false;
        }
        std::vector<DiskEntry> vec(hdr.count);
        const bool rd_ok = std::fread(vec.data(), sizeof(DiskEntry), vec.size(), f) == vec.size();
        std::fclose(f);
        if (!rd_ok || fnv1a64(vec.data(), vec.size() * sizeof(DiskEntry)) != hdr.checksum)
            return false;
        entries.clear();
        for (const auto& e : vec) entries.emplace(e.key, e.win);
        return true;
    }
    bool find_exact_checked(cublasLtHandle_t h, const Call& p, bool invariant, Winner& out) {
        detail::Key key(p);
        key.inv = invariant ? 1 : 0;
        auto it = entries.find(key);
        if (it == entries.end()) return false;
        const auto& algo = it->second.algo.algo;
        Result checked{};
        if (cublasLtMatmulAlgoCheck(h, p.op, p.a, p.b, p.c, p.out_layout(), &algo, &checked) != CUBLAS_STATUS_SUCCESS ||
            checked.state != CUBLAS_STATUS_SUCCESS || checked.workspaceSize > workspace_bytes) {
            entries.erase(it);
            return false;
        }
        it->second.algo = checked;
        it->second.algo.algo = algo;
        out = it->second;
        return true;
    }
    static constexpr int bucket(int m) {
        return m<=1536 ? 1024 : m<=3072 ? 2048 : m<=6144 ? 4096 : m<=12288 ? 8192 : 16384;
    }
    bool find(cublasLtHandle_t h, const Call& p, Result& out, bool invariant=false) const {
        if (entries.empty()) return false;
        detail::Key key(p);
        key.inv=invariant ? 1 : 0;
        auto lookup=[&](const detail::Key& k)->bool {
            auto it=entries.find(k);
            if (it!=entries.end()) {
                out=it->second.algo;
                return true;
            }
            // Keep all type, scale, transpose, epilogue and pitch fields. Check
            // the candidate against the real descriptors, never bucket-sized data.
            detail::Key bk=k;
            bk.m=bucket(bk.m);
            it=entries.find(bk);
            if (it==entries.end()) return false;
            const auto& algo=it->second.algo.algo;
            Result checked{};
            if (cublasLtMatmulAlgoCheck(h,p.op,p.a,p.b,p.c,p.out_layout(),&algo,&checked)!=CUBLAS_STATUS_SUCCESS ||
                checked.state!=CUBLAS_STATUS_SUCCESS || checked.workspaceSize>workspace_bytes) return false;
            out=checked;
            out.algo=algo;
            return true;
        };
        if (lookup(key)) return true;
        // A fast-prefill lookup may fall back to an already validated
        // invariant entry; the reverse must stay strict for determinism.
        if (!invariant) {
            key.inv=1;
            if (lookup(key)) return true;
        }
        return false;
    }
    const Winner& get(cublasLtHandle_t h,Call p,void* ws,size_t bytes,cudaStream_t s,bool invariant) {
        if(!ws || bytes<workspace_bytes) throw CUBLAS_STATUS_INVALID_VALUE;
        detail::Key key(p);
        key.inv=invariant ? 1 : 0;
        auto it=entries.find(key);
        if(it!=entries.end()) return it->second;
        cudaStreamCaptureStatus capture;
        detail::check(cudaStreamIsCapturing(s,&capture));
        if(capture!=cudaStreamCaptureStatusNone) throw CUBLAS_STATUS_NOT_SUPPORTED;
        auto winner=tune(h,p,key,ws,s,invariant);
        return entries.emplace(key,winner).first->second;
    }
private:
    std::map<detail::Key,Winner> entries;
    static Winner tune(cublasLtHandle_t h,Call p,const detail::Key& key,void* ws,cudaStream_t s,bool invariant){
        using namespace detail;
        Result ref=baseline(h,p);
        std::array<Result,64> list{};
        int count=heuristics(h,p,workspace_bytes,list.data(),64);
        const size_t elem_bytes = (key.ct==CUDA_R_32F ? 4 : (key.ct==CUDA_R_16BF ? 2 : 1));
        const size_t bytes=((key.m-1)*key.ldc+key.n)*elem_bytes;
        Buffer truth(bytes), repeat(bytes);
        void* sfd_ptr = nullptr;
        size_t sfd_bytes = 0;
        if (key.ct == CUDA_R_8F_E4M3) {
            size_t sz = 0;
            check(cublasLtMatmulDescGetAttribute(p.op, CUBLASLT_MATMUL_DESC_D_OUT_SCALE_POINTER,
                                                 &sfd_ptr, sizeof(sfd_ptr), &sz));
            if (!sfd_ptr) throw CUBLAS_STATUS_INVALID_VALUE;
            const size_t ng = size_t((key.n + 31) / 32);
            sfd_bytes = size_t((key.m + 127) / 128) * ((ng + 3) / 4) * 512u;
        }
        Buffer sfd_truth(sfd_bytes ? sfd_bytes : 16), sfd_first(sfd_bytes ? sfd_bytes : 16);
        Call q=p; q.y=truth.p;
        check(q.launch(h,ref,ws,MiB,s));
        if (sfd_bytes) check(cudaMemcpyAsync(sfd_truth.p, sfd_ptr, sfd_bytes, cudaMemcpyDeviceToDevice, s));
        Event begin,end;
        struct Trial {Result r; float ms;};
        std::vector<Trial> trials;
        auto measure=[&](const Result& r,int reps){
            check(cudaEventRecord(begin.e,s));
            for(int j=0;j<reps;j++) check(p.launch(h,r,ws,workspace_bytes,s));
            check(cudaEventRecord(end.e,s));
            check(cudaEventSynchronize(end.e));
            float ms=0; check(cudaEventElapsedTime(&ms,begin.e,end.e));
            return ms/reps;
        };
        // Also race the original algorithm if the larger budget displaced it.
        for(int i=0;i<=count;++i){
            const auto& r=i<count?list[i]:ref;
            if(r.state || r.workspaceSize>workspace_bytes) continue;
            if(invariant && !single_k(r)) continue;
            if(i==count && std::any_of(trials.begin(),trials.end(),[&](const Trial& t){
                return !std::memcmp(&t.r.algo,&ref.algo,sizeof ref.algo);})) continue;
            if(p.launch(h,r,ws,workspace_bytes,s)!=0) continue;
            trials.push_back({r,measure(r,1)});
        }
        auto faster=[](const Trial& a,const Trial& b){return a.ms<b.ms;};
        std::sort(trials.begin(),trials.end(),faster);
        int finalists=std::min<int>(5,trials.size());
        for(int i=0;i<finalists;++i){
            Trial& t=trials[i];
            int reps=t.ms<0.1f?6:1;
            float samples[3];
            for(float& ms:samples) ms=measure(t.r,reps);
            std::sort(samples,samples+3);
            t.ms=samples[1];
        }
        std::sort(trials.begin(),trials.begin()+finalists,faster);
        // Validate in time order. No unchecked algorithm enters the map.
        const double min_cos = (key.ct == CUDA_R_8F_E4M3) ? 0.99999 : 0.99999999;
        for(auto& t:trials){
            q.y=repeat.p;
            check(cudaMemsetAsync(repeat.p,0xff,bytes,s));
            if (sfd_bytes) check(cudaMemsetAsync(sfd_ptr, 0xff, sfd_bytes, s));
            check(p.launch(h,t.r,ws,workspace_bytes,s));
            if (sfd_bytes) {
                check(cudaMemcpyAsync(sfd_first.p, sfd_ptr, sfd_bytes, cudaMemcpyDeviceToDevice, s));
                check(cudaMemsetAsync(sfd_ptr, 0xaa, sfd_bytes, s));
            }
            check(q.launch(h,t.r,ws,workspace_bytes,s));
            Accuracy v=verify(truth.p,p.y,repeat.p,key.m,key.n,key.ldc,key.ct,s,
                              sfd_bytes ? sfd_truth.p : nullptr,
                              sfd_bytes ? sfd_first.p : nullptr,
                              sfd_bytes ? sfd_ptr : nullptr);
            if(!v.changes && !v.invalid && v.cosine>=min_cos && (!invariant || !v.reference_diff))
                return {t.r,v,count,int(trials.size())};
        }
        throw CUBLAS_STATUS_NOT_SUPPORTED;
    }
};
} // tp4
