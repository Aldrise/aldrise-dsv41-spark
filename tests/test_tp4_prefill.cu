// Single-device checks for the production TP4 dispatch and its private kernels.
#include "../src/kernels_nsa_mhc.cu"
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace aldrise_dsv41;
using bf16 = __nv_bfloat16;
using tp4fast::P16_HEADS;

#include "tp4_test.cuh"

static void test_memory_and_projection() {
    NsaMhcState state;
    check(state.init(0,33792,16384,4));
    auto old = state.allocated_bytes();
    check(state.init(0,135168,16384,4));
    auto added = state.allocated_bytes()-old;
    REQUIRE(added <= (size_t(1536)<<20));
    printf("PASS NSA allocation %.2f -> %.2f MiB (+%.2f MiB)\n",old/1048576.,
           state.allocated_bytes()/1048576.,added/1048576.);
    Fp8GemmWorkspace compute, wire;
    check(compute.init(16384,8192,8192));
    check(wire.init(4096,6144,25600));
    check(compute.prewarm_tp4(nullptr));
    check(wire.prewarm_tp4(nullptr,&compute));
    constexpr int H = HIDDEN_DIM, D = HEAD_DIM, Q = Q_LORA_RANK + D;
    constexpr int largest = 8192*Q_LORA_RANK;
    Device<uint8_t> weights(largest), scales(largest/1024);
    Device<bf16> proj(H*D);
    Device<bf16> norm(Q_LORA_RANK);
    Device<float> sink(16);
    sink.clear();
    norm.set(std::vector<bf16>(Q_LORA_RANK,bf16(1.f)));
    weights.clear(0x30); scales.clear(119); proj.clear(0x3c);
    LayerAttnWeights a{};
    a.wqkv_a = {weights.p,scales.p,nullptr,Q,H};
    a.has_indexer = a.has_compressor = true;
    a.compress_ratio = 2;
    a.idx_weights_proj = a.comp_wkv = a.comp_wgate = proj.p;
    a.owns_index_k = true;
    a.q_norm = a.kv_norm = a.comp_norm = a.idx_k_norm = norm.p;
    a.idx_wk = proj.p;
    a.attn_sink = sink.p;
    a.wq_b = {weights.p,scales.p,nullptr,8192,Q_LORA_RANK};
    a.idx_wq_b = {weights.p,scales.p,nullptr,4096,Q_LORA_RANK};
    a.wo_a = {weights.p,scales.p,nullptr,2048,4096};
    a.wo_b = {weights.p,scales.p,nullptr,H,2048};
    for (int n : {512,513,514,769,4095,8191,16357,16384}) {
        int cap = (n+3)/4;
        Device<bf16> tmp(n*H), local(cap*H);
        Device<uint8_t> compact(cap*5280);
        const bool compare = n==8191;
        const int units = NsaMhcState::sp_attn_units(a);
        Device<bf16> gathered(compare ? n*units : 1), input(compare ? n*H : 1);
        for (int rank=0;rank<4;++rank) {
            const int k = (n+3-rank)/4;
            local.clear(0x39+rank);
            if (compare) check(cudaMemcpy2D(input.p+rank*H,8*H,local.p,2*H,2*H,k,cudaMemcpyDeviceToDevice));
            const void* send = nullptr;
            check(NsaMhcState::pack_attn_sp(a,wire,local.p,compact.p,tmp.p,n,k,send,nullptr));
            REQUIRE(send == local.p);
            if (compare) check(cudaMemcpy2D(gathered.p+rank*units,8*units,send,2*units,2*units,k,
                                             cudaMemcpyDeviceToDevice));
            // Every output plane of the last owned row must be populated.
            std::vector<bf16> row(NsaMhcState::sp_attn_units(a));
            check(cudaMemcpy(row.data(),local.p+(k-1)*row.size(),row.size()*2,cudaMemcpyDeviceToHost));
            REQUIRE(float(row[Q-1]) > 0.f);
            const auto* aux = reinterpret_cast<const float*>(row.data()+Q);
            REQUIRE(aux[0] > 0 && aux[0]*64 == aux[INDEX_HEADS]);
            REQUIRE(aux[INDEX_HEADS] == aux[INDEX_HEADS+2*D-1]);
        }
        if (compare) {
            // The projected SP path must keep every compressor row and
            // extract only the owned index weights from this shared packet.
            Device<float> all(n*INDEX_HEADS), shard(cap*INDEX_HEADS), joined(n*INDEX_HEADS);
            auto unpack = [&](float* dst,int rank) {
                k_split_norm_qkv<<<dim3(n,2),256>>>(gathered.p,norm.p,norm.p,tmp.p,
                    tmp.p+n*Q_LORA_RANK,nullptr,nullptr,nullptr,2,n,units,dst,nullptr,nullptr,rank);
                check(cudaGetLastError());
            };
            unpack(all.p,-1);
            for (int rank=0;rank<4;++rank) {
                unpack(shard.p,rank);
                constexpr int bytes=INDEX_HEADS*sizeof(float);
                check(cudaMemcpy2D(joined.p+rank*INDEX_HEADS,4*bytes,shard.p,bytes,bytes,
                                   (n+3-rank)/4,cudaMemcpyDeviceToDevice));
            }
            REQUIRE(all.get()==joined.get());
            puts("PASS projected index weights M=8191, four cyclic shards, 0 differences");
            // Reconstruct the cyclic all-gather locally and exercise the
            // production compressor, indexer, fused attention and both WO GEMMs.
            check(state.reset(nullptr));
            check(state.attention_prefill(2,input.p,a,compute,0,n,tmp.p,nullptr));
            auto ref = tmp.get();
            check(state.reset(nullptr));
            tmp.clear(0xff);
            check(state.attention_prefill(2,gathered.p,a,compute,0,n,tmp.p,nullptr,
                                          nullptr,0,false,nullptr,nullptr,true));
            auto out = tmp.get();
            REQUIRE(std::isfinite(float(out.back())) && float(out.back())!=0.f);
            REQUIRE(!memcmp(out.data(),ref.data(),out.size()*sizeof(bf16)));
            puts("PASS projected vs full L2 attention M=8191, byte identical");
        }
    }
    puts("PASS TP4 projection, all rank tails through M=16357 and 16384");
}

// A stale open page with a zero envelope contains winning keys. The real
// tail is partial too. Exercise ties, signed weights and both mask modes.
template<bool Masked> static void test_screen() {
    constexpr int N = Masked ? 18521 : 4117, M = 17, ratio = Masked ? 1 : 2;
    constexpr int pages = (N+63)/64, start = N*ratio-M;
    Device<bf16> q(M*32*128), k(N*128);
    Device<float> weights(M*32), scores(M*N);
    Device<int> ids(M*512);
    Device<uint8_t> mask(M*candidate_stride(N)), reject(M*pages);
    Device<PageEnvelope> env(pages);
    std::vector<bf16> keys(N*128);
    for (int g=0;g<N;++g)
        keys[g*128] = bf16(g<64 || g>=N-16 ? 4.f : g>=N-2048 ? 1.f : 0.f);
    k.set(keys);
    q.set(std::vector<bf16>(q.n,bf16(1.f)));
    std::vector<float> w(weights.n,1.f);
    for (size_t i=0;i<w.size();i+=4) w[i] = -0.5f;
    weights.set(w);
    std::vector<uint8_t> candidates(mask.n,1);
    if (Masked) for (int i=4;i<candidate_stride(N);i+=5) candidates[i]=0;
    mask.set(candidates);
    dim3 grid((M+3)/4,16);
    k_index_scores_tc4_prefill<Masked><<<grid,256>>>(q.p,weights.p,k.p,scores.p,M,0,N,start,ratio,mask.p);
    k_topk_row<<<M,128>>>(scores.p,mask.p,ids.p,M,0,N,start,ratio,nullptr,Masked);
    auto ref = ids.get();
    scores.clear(0xff);
    reject.clear();
    k_page_envelopes<<<pages,128>>>(k.p,env.p,N);
    auto envelopes = env.get();
    REQUIRE(envelopes.back().finalized==0 && envelopes.front().finalized==1);
    check(cudaMemset(env.p,0,sizeof(PageEnvelope)));
    launch_page_scores<Masked>(grid,q.p,weights.p,k.p,scores.p,M,0,N,start,ratio,mask.p,
                               env.p,reject.p,pages,nullptr);
    k_topk_row<<<M,128>>>(scores.p,mask.p,ids.p,M,0,N,start,ratio,nullptr,Masked);
    REQUIRE(ref == ids.get());
    auto skipped = reject.get();
    for (int i=0;i<M;++i) {
        REQUIRE(!skipped[i*pages] && !skipped[(i+1)*pages-1]);
        REQUIRE(skipped[i*pages+1]);
    }
    printf("PASS screen N=%d, 0 top-k differences, stale and partial pages retained\n",N);
}

// Independent FP32 dot, softmax, PV and inverse rotation on contiguous KV.
__global__ void k_attn_ref_fp32_unrounded(const __nv_bfloat16* q, const __nv_bfloat16* wkv,
                                          const __nv_bfloat16* ckv, const int32_t* topk,
                                          const float* sink, const float* freq,
                                          int M, int start_pos, float* out_exact) {
    const int row = blockIdx.x;
    const int h = blockIdx.y;
    const int tid = threadIdx.x;
    const int pos = start_pos + row;
    int lo = pos - (WINDOW_SIZE - 1);
    if (lo < 0) lo = 0;
    const int win_cnt = pos - lo + 1;
    const int total = win_cnt + INDEX_TOPK;
    extern __shared__ float sm[];
    float* sc = sm;
    float* reduce = sm + 1024;
    const float scale = rsqrtf((float)HEAD_DIM);
    const int32_t* tk = topk + (size_t)row * INDEX_TOPK;
    for (int ki = 0; ki < total; ++ki) {
        const __nv_bfloat16* kp = nullptr;
        if (ki < win_cnt) kp = wkv + (size_t)(lo + ki) * HEAD_DIM;
        else { int g = tk[ki - win_cnt]; if (g >= 0) kp = ckv + (size_t)g * HEAD_DIM; }
        float dot = 0.f;
        if (kp) for (int d = tid; d < HEAD_DIM; d += blockDim.x)
            dot += __bfloat162float(q[((size_t)row * P16_HEADS + h) * HEAD_DIM + d]) * __bfloat162float(kp[d]);
        else dot = -1e30f;
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, off);
        if ((tid & 31) == 0) reduce[tid >> 5] = dot;
        __syncthreads();
        if (tid == 0) {
            float s = 0.f;
            for (int w = 0; w < blockDim.x / 32; ++w) s += reduce[w];
            sc[ki] = kp ? s * scale : -1e30f;
        }
        __syncthreads();
    }
    if (tid == 0) {
        float mx = -1e30f;
        for (int ki = 0; ki < total; ++ki) mx = fmaxf(mx, sc[ki]);
        float l = 0.f;
        for (int ki = 0; ki < total; ++ki) { sc[ki] = expf(sc[ki] - mx); l += sc[ki]; }
        reduce[0] = 1.0f / (l + expf(sink[h] - mx));
    }
    __syncthreads();
    const float inv_l = reduce[0];
    for (int d = tid; d < HEAD_DIM; d += blockDim.x) {
        float acc = 0.f;
        for (int ki = 0; ki < total; ++ki) {
            const __nv_bfloat16* kp = nullptr;
            if (ki < win_cnt) kp = wkv + (size_t)(lo + ki) * HEAD_DIM;
            else { int g = tk[ki - win_cnt]; if (g >= 0) kp = ckv + (size_t)g * HEAD_DIM; }
            if (kp) acc += sc[ki] * __bfloat162float(kp[d]);
        }
        out_exact[((size_t)row * P16_HEADS + h) * HEAD_DIM + d] = acc * inv_l;
    }
    __syncthreads();
    const float* t = freq + (size_t)pos * ROPE_DIM;
    for (int pair = tid; pair < 32; pair += blockDim.x) {
        const size_t base = ((size_t)row * P16_HEADS + h) * HEAD_DIM + (HEAD_DIM - ROPE_DIM) + 2 * pair;
        float re = out_exact[base], im = out_exact[base + 1];
        float c = t[2 * pair], sn = t[2 * pair + 1];
        out_exact[base] = re * c + im * sn;
        out_exact[base + 1] = im * c - re * sn;
    }
}

static void test_attention(bool smoke) {
    constexpr int M=129, start=217, N=4096, H=P16_HEADS*HEAD_DIM;
    Device<bf16> q(M*H), history((start+M)*HEAD_DIM), cat((128+M)*HEAD_DIM), compressed(N*HEAD_DIM);
    Device<int> ids(M*512);
    Device<float> freq(16384*64), sink(16), ref(M*H);
    Device<uint8_t> out(M*H), sc(M*H/32);
    std::mt19937 rng(1234);
    std::normal_distribution<float> rand(0.f,0.3f);
    auto fill = [&](Device<bf16>& buf) {
        std::vector<bf16> v(buf.n);
        for (auto& a:v) a=bf16(rand(rng));
        buf.set(v);
    };
    fill(q); fill(history); fill(compressed); sink.clear();
    checkpoint_frequencies<<<16384*32/256,256>>>(freq.p,16384,true);
    std::vector<int> top(ids.n);
    for (int i=0;i<M*512;++i) top[i]=(i/512*7+i%512*13)%N;
    ids.set(top);
    auto kv=history.get();
    std::vector<bf16> panel(cat.n);
    for (int i=start-128;i<start+M;++i) {
        int slot=i<start ? i%128 : 128+i-start;
        std::copy_n(kv.data()+i*HEAD_DIM,HEAD_DIM,panel.data()+slot*HEAD_DIM);
    }
    cat.set(panel);
    auto run = [&] {
        tp4fast::sparse_attn_p16_fused_fp8(q.p,cat.p,compressed.p,ids.p,sink.p,freq.p,M,start,out.p,sc.p);
    };
    run();
    auto first=out.get(), scales=sc.get();
    out.clear(0xff); sc.clear(0xff);
    run();
    REQUIRE(first==out.get() && scales==sc.get());
    Device<bf16> rotated(q.n);
    for (bool precise : {true,false}) {
        check(cudaMemcpy(rotated.p,q.p,q.n*2,cudaMemcpyDeviceToDevice));
        nsa_detail::launch_rope_tail64(rotated.p,freq.p,M,16,HEAD_DIM,start,1,nullptr,false,0,precise);
        tp4fast::sparse_attn_p16_fused_fp8<false>(rotated.p,cat.p,compressed.p,ids.p,sink.p,
                                                   freq.p,M,start,out.p,sc.p);
        auto golden=out.get(), golden_sc=sc.get();
        out.clear(0xff); sc.clear(0xff);
        tp4fast::sparse_attn_p16_fused_fp8(q.p,cat.p,compressed.p,ids.p,sink.p,
                                           freq.p,M,start,out.p,sc.p,0,precise);
        REQUIRE(golden==out.get() && golden_sc==sc.get());
        printf("PASS Q-RoPE vs standalone precise=%d, FP8 and scales byte identical\n",precise);
    }
    k_attn_ref_fp32_unrounded<<<dim3(M,16),256,1088*4>>>(rotated.p,history.p,compressed.p,ids.p,
                                                        sink.p,freq.p,M,start,ref.p);
    auto exact=ref.get();
    double mean=0, high=0;
    for (int i=0;i<M*H;++i) {
        float x=__half2float(__half(__nv_cvt_fp8_to_halfraw(first[i],__NV_E4M3)));
        double err=std::abs(std::ldexp(double(x),scales[i/32]-127)-exact[i]);
        mean+=err;
        high=std::max(high,err);
    }
    mean/=M*H;
    REQUIRE(high<=0.0022 && mean<0.0003);
    printf("PASS fused FP8 attention, odd M, wrapped ring, 0-ULP repeat, max %.7g mean %.7g\n",high,mean);
    // The first 16 queries have just one window tile. Compare the null
    // index path with explicit invalid IDs, including the final odd team.
    ids.clear(0xff);
    tp4fast::sparse_attn_p16_fused_fp8(q.p,cat.p,nullptr,nullptr,sink.p,freq.p,M,0,out.p,sc.p);
    first=out.get();
    scales=sc.get();
    out.clear(0xff); sc.clear(0xff);
    tp4fast::sparse_attn_p16_fused_fp8(q.p,cat.p,compressed.p,ids.p,sink.p,freq.p,M,0,out.p,sc.p);
    REQUIRE(first==out.get() && scales==sc.get());
    puts("PASS window only, short first tiles and masked index agree");
    if (smoke) return;
    for (int rows : {8192,16384}) {
        Device<bf16> query(rows*H), window((rows+128)*HEAD_DIM), kv2(16384*HEAD_DIM);
        Device<int> index(rows*512);
        Device<uint8_t> y(rows*H), ys(rows*H/32);
        std::vector<int> strided(index.n);
        for (int i=0;i<rows*512;++i) strided[i]=(i/512*7+i%512*13)%16384;
        index.set(strided);
        Device<bf16> original(query.n);
        fill(original); fill(window); fill(kv2);
        cudaEvent_t a,b;
        check(cudaEventCreate(&a)); check(cudaEventCreate(&b));
        for (bool indexed : {false,true}) {
            constexpr int samples = 101;
            const auto* ix = indexed ? index.p : nullptr;
            std::vector<float> ms[2], savings;
            std::vector<uint8_t> reference, reference_scale;
            for (int i=-8; i<samples; ++i) {
                for (int j=0;j<2;++j) {
                    const bool fused=(i+j+8)%2;
                    // Restore identical Q before each timed region. Alternate
                    // AB/BA order to mitigate dynamic GPU frequency changes.
                    check(cudaMemcpyAsync(query.p,original.p,query.n*sizeof(bf16),cudaMemcpyDeviceToDevice));
                    check(cudaEventRecord(a));
                    if (fused) {
                        tp4fast::sparse_attn_p16_fused_fp8(query.p,window.p,kv2.p,ix,sink.p,freq.p,rows,0,y.p,ys.p);
                    } else {
                        nsa_detail::launch_rope_tail64(query.p,freq.p,rows,16,HEAD_DIM,0,1,nullptr,false,0);
                        tp4fast::sparse_attn_p16_fused_fp8<false>(query.p,window.p,kv2.p,ix,sink.p,freq.p,rows,0,y.p,ys.p);
                    }
                    check(cudaEventRecord(b)); check(cudaEventSynchronize(b));
                    float time=0;
                    check(cudaEventElapsedTime(&time,a,b));
                    if (i>=0) ms[fused].push_back(time);
                    if (i==-8) {
                        if (!j) { reference=y.get(); reference_scale=ys.get(); }
                        else REQUIRE(reference==y.get() && reference_scale==ys.get());
                    }
                }
                if (i>=0) savings.push_back(ms[0].back()-ms[1].back());
            }
            for (auto& v:ms) std::sort(v.begin(),v.end());
            std::sort(savings.begin(),savings.end());
            printf("BENCH Q-RoPE M=%d %s 0-diff separate %.4f fused %.4f median paired saving %.4f ms/layer "
                   "(%d pairs)\n",rows,indexed?"strided IDs":"window",ms[0][samples/2],ms[1][samples/2],
                   savings[samples/2],samples);
        }
        check(cudaEventDestroy(a)); check(cudaEventDestroy(b));
    }
}
int main(int argc, char** argv) {
    const bool smoke = argc == 2 && !strcmp(argv[1],"--smoke");
    setenv("DSV41_INVARIANT_FP8","1",1);
    setenv("DSV41_CHECKPOINT_MATH","1",1);
    setenv("DSV41_FUSED_ATTN_FP8","1",1);
    setenv("DSV41_INDEX_PAGE_BOUND","1",1);
    if (!smoke) test_memory_and_projection();
    test_screen<false>();
    test_screen<true>();
    test_attention(smoke);
}
