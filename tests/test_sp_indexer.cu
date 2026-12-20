// Single-GPU SP4 simulation. Use the production projection, RoPE, MMA,
// page screen and selectors. Only the NIC exchange is emulated.
#include "../src/kernels_nsa_mhc.cu"
#include "../src/rdma_tp3_dsv41.cu"
#include "tp4_test.cuh"
#include <cstring>
using namespace aldrise_dsv41;
using bf16 = __nv_bfloat16;

constexpr int MaxSeq = 135168, Capacity = 16384, Q = Q_LORA_RANK;
constexpr int IQ = INDEX_HEADS * INDEX_HEAD_DIM;

__device__ unsigned mix(unsigned x) {
    x ^= x >> 16; x *= 0x7feb352d; x ^= x >> 15; x *= 0x846ca68b;
    return x ^ (x >> 16);
}
__global__ void init_values(bf16* p, int n, unsigned seed) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i<n) p[i]=bf16((int(mix(i+seed)%4093)-2046)*0.00048828125f);
}
__global__ void init_weights(uint8_t* p, int n) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i<n) p[i]=(mix(i)&128) | (24+mix(i)%40);
}

template<class T>
static void interleave(T* out, const T* in, IndexPanel part, int width) {
    size_t bytes = size_t(width)*sizeof(T);
    check(cudaMemcpy2D(out+part.rank*width,4*bytes,in,bytes,bytes,part.count,cudaMemcpyDeviceToDevice));
}
template<class T>
static void equal(const char* name, Device<T>& ref, Device<T>& out) {
    auto a=ref.get(), b=out.get();
    REQUIRE(a.size()==b.size());
    size_t diff=0;
    for (size_t i=0;i<a.size();++i) {
        if (!std::memcmp(&a[i],&b[i],sizeof(T))) continue;
        if (!diff++) fprintf(stderr,"%s first diff at %zu: %g vs %g\n",name,i,double(a[i]),double(b[i]));
    }
    if (diff) fprintf(stderr,"%s: %zu differences\n",name,diff);
    REQUIRE(!diff);
}

// Stage four in-place shards with the actual SP4 pack and unpack kernels.
// Replace the NIC exchange by device copies. The pack advances to slot 1
// and unpack sees the completed sequence, just like the ordered doorbell.
struct LocalRing {
    static constexpr uint32_t slot = 192u<<20;
    Device<uint8_t> tx{8ull*slot}, rx{2ull*slot};
    Device<RingMeta> meta{2};
    LocalRing() {
        RingMeta states[2]{};
        states[1].gpu_seq=1;
        check(cudaMemcpy(meta.p,states,sizeof(states),cudaMemcpyHostToDevice));
    }
    template<class T>
    void gather(Device<T>& shards, Device<T>& result, int n, int width) {
        const uint32_t bytes=width*sizeof(T);
        const int limit=sp_slice(0,n,bytes,slot).rows;
        REQUIRE(shards.n==size_t(4)*n*width && result.n==size_t(n)*width);
        int slices=0;
        for (int first=(n-1)/limit*limit;first>=0;first-=limit) {
            SpSlice cut=sp_slice(first,n-first,bytes,slot);
            REQUIRE(cut.shard<=slot/4);
            SpPlanes plane[4]{};
            for (int r=0;r<4;++r) {
                uint8_t* data=reinterpret_cast<uint8_t*>(shards.p)+size_t(r)*n*bytes;
                plane[r].local[0]=plane[r].full[0]=data;
                plane[r].width[0]=bytes;
                auto* send=tx.p+size_t(r)*2*slot;
                sp_gather_copy<true><<<std::min(48u,cut.depth),128>>>(plane[r],cut,meta.p,send,rx.p,slot,r);
                check(cudaMemcpy(rx.p+slot+r*cut.shard,send+slot,cut.shard,cudaMemcpyDeviceToDevice));
            }
            for (int r=0;r<4;++r)
                sp_gather_copy<false><<<std::min(48u,cut.rows),128>>>(
                    plane[r],cut,meta.p+1,tx.p+size_t(r)*2*slot,rx.p,slot,r);
            check(cudaGetLastError());
            ++slices;
        }
        check(cudaMemcpy(result.p,shards.p,result.n*sizeof(T),cudaMemcpyDeviceToDevice));
        auto expected=result.get();
        std::vector<T> got(result.n);
        for (int r=1;r<4;++r) {
            check(cudaMemcpy(got.data(),shards.p+r*result.n,result.n*sizeof(T),cudaMemcpyDeviceToHost));
            REQUIRE(!std::memcmp(expected.data(),got.data(),result.n*sizeof(T)));
        }
        if (bytes>INDEX_TOPK*sizeof(int)) printf("SP4 mask gather M=%d slices=%d\n",n,slices);
    }
};

// Simulate the ring's remote copies. Each sender writes its own RX
// contribution and the three TX segments through the production packer.
static void test_quarter_scatter(LocalRing& ring, int n) {
    constexpr unsigned H = HIDDEN_DIM;
    constexpr unsigned slot = 32u << 20; // force multiple slices and an uneven last slice
    const unsigned depth = (n+3)/4;
    Device<bf16> input(size_t(n)*H*4), full(size_t(depth)*4*H), quarters(full.n);
    init_values<<<(input.n+255)/256,256>>>(input.p,input.n,285);
    full.clear(0x55);
    quarters.clear(0x55);
    auto scatter = [&](unsigned offset, unsigned cols, bf16* out) {
        for (int first=0; first<n;) {
            auto cut=sp_slice(first,n-first,cols*2,slot);
            for (unsigned r=0; r<4; ++r) {
                auto* src=input.p+size_t(r)*n*H+offset;
                sp_pack_rs<<<48,256>>>(reinterpret_cast<const uint8_t*>(src),ring.meta.p,
                    ring.tx.p+2*r*slot,ring.rx.p+2*r*slot,slot,cut,cols*2,r,H*2);
            }
            for (unsigned r=0; r<4; ++r) {
                auto* rx=ring.rx.p+2*r*slot;
                for (unsigned peer=0; peer<4; ++peer) if (peer!=r) {
                    check(cudaMemcpyAsync(rx+slot+peer*cut.shard,
                        ring.tx.p+(2*peer+1)*slot+r*cut.shard,cut.shard,cudaMemcpyDeviceToDevice));
                }
                unsigned count=(cut.rows+3-r)/4*cols;
                sp_reduce<false><<<48,256>>>(ring.meta.p+1,rx,slot,cut.shard,
                    out+(r*depth+first/4)*H+offset,count,nullptr,cols,r,H);
            }
            first+=cut.rows;
        }
    };
    scatter(0,H,full.p);
    for (unsigned q=0; q<4; ++q) scatter(q*H/4,H/4,quarters.p);
    check(cudaGetLastError());
    equal("BF16 reduce-scatter",full,quarters);
    printf("PASS SP4 BF16 reduce-scatter M=%d 4x1280 vs 5120, all ranks, 0-diff\n",n);
}

struct Fixture {
    LocalRing ring;
    Fp8GemmWorkspace ws;
    Device<uint8_t> weight{IQ*Q}, scale{IQ*Q/1024};
    Device<bf16> x{Capacity*HIDDEN_DIM}, w{INDEX_HEADS*HIDDEN_DIM}, qr{Capacity*Q},
                 compact{Capacity/4*Q}, ik{MaxSeq*INDEX_HEAD_DIM},
                 iq{Capacity*IQ}, local_iq{Capacity/4*IQ};
    Device<float> freq{MaxSeq*64}, iw{Capacity*INDEX_HEADS}, local_iw{Capacity/4*INDEX_HEADS},
                  scores{index_score_words(4,Capacity,MaxSeq)};
    Device<uint8_t> scratch{16<<20};
    Fp8Block32Mat mat{weight.p,scale.p,nullptr,IQ,Q};
    Fixture(bool smoke) {
        check(ws.init(Capacity,8192,8192));
        if (!smoke) check(ws.prewarm_tp4(nullptr));
        unsigned seed=1;
        for (auto* v : {&x,&w,&qr,&ik})
            init_values<<<(v->n+255)/256,256>>>(v->p,v->n,(seed++)*1234567);
        init_weights<<<(weight.n+255)/256,256>>>(weight.p,weight.n);
        std::vector<uint8_t> scales(scale.n);
        for (size_t i=0;i<scales.size();++i) scales[i]=117+((i*1039u ^ (i>>2))%9);
        scale.set(scales);
        checkpoint_frequencies<<<MaxSeq*32/256,256>>>(freq.p,MaxSeq,true);
        check(cudaGetLastError());
    }
    void weights(IndexPanel p, int n) {
        if (p.step==1) {
            check(gemm_bf16_f32(ws.cublas(),x.p,w.p,iw.p,n,INDEX_HEADS,HIDDEN_DIM,1.f/64.f,nullptr));
        } else {
            check(unprojected_index_weights(ws,x.p,w.p,reinterpret_cast<float*>(compact.p),
                                            local_iw.p,n,p,nullptr));
        }
    }
    void quant(int n) {
        // As in full Q-B, leave all quantized activations available for reuse.
        check(ws.quantize_act(qr.p,ws.act_fp8_buf(),ws.act_scale_buf(),n,Q,nullptr));
    }
    void run(IndexPanel p,int layer,uint8_t* mask,int32_t* ids,bool screen) {
        auto* query = p.step==1 ? iq.p : local_iq.p;
        auto* weights = p.step==1 ? iw.p : local_iw.p;
        check(project_index_query(ws,mat,qr.p,compact.p,query,p,nullptr,-1,nullptr));
        k_iq_rope_fp4_fused<<<p.count*16,256>>>(query,freq.p,p.count,p.first,nullptr,-1,p.step);
        check(select_index_rows(p,layer,layer_compress_ratio(layer),MaxSeq,nullptr,query,weights,
                                ik.p,nullptr,scores.p,scores.n,mask,ids,screen,scratch.p,scratch.n,nullptr));
    }
    // Re-read the end of the L20 mask with L24's smaller suffix. The
    // absolute start and both buffer offsets change, but the pitch cannot.
    void cropped(int n, int start, int skip, uint8_t* mask, const int* ref) {
        const int count=n-skip, end=start+n, pitch=sp_mask_bytes(end);
        Device<int> parts(4*count*INDEX_TOPK), got(count*INDEX_TOPK), expected(count*INDEX_TOPK);
        check(cudaMemcpy(expected.p,ref+size_t(skip)*INDEX_TOPK,expected.n*sizeof(int),cudaMemcpyDeviceToDevice));
        for (int r=0;r<4;++r) {
            const auto part=IndexPanel::make(start+skip,count,MaxSeq,r,end);
            k_index_owned<IQ><<<part.count,256>>>(iq.p+size_t(skip)*IQ,local_iq.p,r);
            k_index_owned<INDEX_HEADS><<<part.count,32>>>(iw.p+size_t(skip)*INDEX_HEADS,local_iw.p,r);
            check(select_index_rows(part,24,1,MaxSeq,nullptr,local_iq.p,local_iw.p,ik.p,nullptr,
                scores.p,scores.n,mask+size_t(skip)*pitch,
                parts.p+size_t(r)*count*INDEX_TOPK,true,scratch.p,scratch.n,nullptr));
        }
        ring.gather(parts,got,count,INDEX_TOPK);
        equal("cropped topk",expected,got);
        printf("PASS L24 M=%d skip=%d retained=%d 0 differences\n",n,skip,count);
    }
    void test(int n, int start, bool bench) {
        printf("SP4 M=%d start=%d\n",n,start);
        const int end=start+n, pitch=sp_mask_bytes(end);
        const auto full=IndexPanel::make(start,n,MaxSeq);
        Device<int> ref(n*INDEX_TOPK), result(n*INDEX_TOPK), local(4*n*INDEX_TOPK);
        Device<uint8_t> full_mask(n*full.mask_bytes), ref_mask(n*pitch), mask(n*pitch), part_mask(4*n*pitch);
        Device<bf16> got_iq(n*IQ);
        Device<float> ref_iw(n*INDEX_HEADS), got_iw(n*INDEX_HEADS);
        full_mask.clear(); mask.clear(0xa5);
        weights(full,n);
        check(cudaMemcpy(ref_iw.p,iw.p,ref_iw.n*sizeof(float),cudaMemcpyDeviceToDevice));
        for (int r=0;r<4;++r) {
            auto part=IndexPanel::make(start,n,MaxSeq,r,end);
            weights(part,n);
            interleave(got_iw.p,local_iw.p,part,INDEX_HEADS);
        }
        equal("iw",ref_iw,got_iw);
        for (int layer : {2,20,24}) {
            quant(n);
            run(full,layer,full_mask.p,ref.p,false);
            if (layer==20) check(cudaMemcpy2D(ref_mask.p,pitch,full_mask.p,full.mask_bytes,pitch,n,
                                              cudaMemcpyDeviceToDevice));
            local.clear(0xa5);
            if (layer==20) part_mask.clear(0x55);
            for (int r=0;r<4;++r) {
                auto part=IndexPanel::make(start,n,MaxSeq,r,end);
                weights(part,n);
                run(part,layer,layer==20?part_mask.p+size_t(r)*n*pitch:mask.p,
                    local.p+size_t(r)*n*INDEX_TOPK,true);
                if (layer==2) interleave(got_iq.p,local_iq.p,part,IQ);
            }
            if (layer==2) {
                std::vector<bf16> host_iq(got_iq.n);
                check(cudaMemcpy(host_iq.data(),iq.p,got_iq.n*sizeof(bf16),cudaMemcpyDeviceToHost));
                auto gathered=got_iq.get();
                REQUIRE(!std::memcmp(host_iq.data(),gathered.data(),gathered.size()*sizeof(bf16)));
                printf("PASS M=%d FP32 weights and rotated FP4-grid queries bitwise equal\n",n);
            }
            ring.gather(local,result,n,INDEX_TOPK);
            equal("topk",ref,result);
            if (layer==20) {
                ring.gather(part_mask,mask,n,pitch);
                equal("candidate",ref_mask,mask);
                auto m=mask.get();
                if (end>CANDIDATE_LIMIT)
                    REQUIRE(std::count(m.end()-pitch,m.end(),1)==CANDIDATE_TOPK_BLOCKS);
                printf("PASS M=%d L20 candidate_rows %d bytes/row, 0 differences\n",n,pitch);
            }
            printf("PASS M=%d L%d topk_rows %d IDs, 0 differences\n",n,layer,n*INDEX_TOPK);
            if (layer==24 && n==8191) cropped(n,start,6144,mask.p,ref.p);
            if (!bench) continue;
            // Time projection from QR through IDs. Both runs start with IW
            // ready, as in the projected SP packet. No communication or KV work.
            cudaEvent_t begin,stop;
            check(cudaEventCreate(&begin)); check(cudaEventCreate(&stop));
            std::vector<float> times[2];
            auto part=IndexPanel::make(start,n,MaxSeq,3,end);
            for (int i=-2;i<11;++i) {
                for (int j=0;j<2;++j) {
                    bool shard = (i+j+2)%2;
                    if (!shard) quant(n);
                    check(cudaEventRecord(begin));
                    if (shard) run(part,layer,layer==20?part_mask.p:mask.p,local.p,true);
                    else run(full,layer,full_mask.p,ref.p,true);
                    check(cudaEventRecord(stop)); check(cudaEventSynchronize(stop));
                    float t=0;
                    check(cudaEventElapsedTime(&t,begin,stop));
                    if (i>=0) times[shard].push_back(t);
                }
            }
            check(cudaEventDestroy(begin)); check(cudaEventDestroy(stop));
            for (auto& v:times) std::sort(v.begin(),v.end());
            float a=times[0][5],b=times[1][5];
            printf("BENCH indexer L%d end=%d M=%d %.4f ms rank3 k=%d %.4f ms %.3fx (11-run medians)\n",
                   layer,end,n,a,part.count,b,a/b);
        }
    }
};

int main(int argc,char** argv) {
    const bool smoke=argc==2 && !std::strcmp(argv[1],"--smoke");
    setenv("DSV41_INVARIANT_FP8","1",1);
    Fixture f(smoke);
    test_quarter_scatter(f.ring,smoke ? 129 : 16357);
    if (!smoke) test_quarter_scatter(f.ring,8192);
    if (smoke) { f.test(129,16256,false); return 0; }
    f.test(129,16256,false);
    f.test(513,257,false);
    f.test(4081,17219,false);
    f.test(8191,15137,false);
    f.test(16357,MaxSeq-16357,false);
    f.test(16384,49152,true);
    return 0;
}
