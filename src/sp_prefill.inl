// Member definitions for the eager TP4 path. The control stream runs the
// ordered wire protocol. Compute owns the model workspaces.
struct SequenceParallel {
    cudaStream_t compute = nullptr;
    cudaEvent_t start = nullptr, produced[2]{}, coeffs[2]{}, consumed[2]{};
    cudaEvent_t w2_quarter_done[4]{};
    cudaEvent_t index_ready = nullptr, index_done = nullptr;
    Fp8GemmWorkspace wkv;
    uint8_t *full = nullptr, *compact = nullptr, *routes = nullptr, *local_routes = nullptr;
    __nv_bfloat16 *x = nullptr, *taps = nullptr;
    int capacity = 0;
    bool dual = true, split_moe = false, project = false, profile = false;
    enum Stage { Attn, Moe, Engram, Wire, Total };
    struct Span { cudaEvent_t begin = nullptr, end = nullptr; Stage stage = Total; };
    std::vector<Span> spans;
    size_t used = 0;
    cudaError_t begin(Stage stage, cudaStream_t stream) {
        if (used >= spans.size()) return cudaErrorInvalidValue;
        spans[used].stage = stage;
        return cudaEventRecord(spans[used].begin,stream);
    }
    cudaError_t end(cudaStream_t stream) {
        return cudaEventRecord(spans[used++].end,stream);
    }
    cudaError_t report(int rows, int layers, cudaStream_t wire) {
        auto e = cudaEventRecord(spans[0].end,wire);
        if (e != cudaSuccess) return e;
        e = cudaEventSynchronize(spans[0].end);
        if (e != cudaSuccess) return e;
        float elapsed[5]{};
        for (size_t i=0; i<used; ++i) {
            float ms = 0;
            e = cudaEventElapsedTime(&ms,spans[i].begin,spans[i].end);
            if (e != cudaSuccess) return e;
            elapsed[spans[i].stage] += ms;
        }
        fprintf(stderr,"[PREFILL_PROF] M=%d layers=%d attn_ms=%.3f moe_ms=%.3f engram_ms=%.3f "
                       "wire_ms=%.3f total_ms=%.3f tok_s=%.1f\n",
                rows,layers,elapsed[Attn],elapsed[Moe],elapsed[Engram],elapsed[Wire],
                elapsed[Total],1000.0*rows/elapsed[Total]);
        return cudaSuccess;
    }
};
SequenceParallel sp;

bool init_sp(int priority) {
    if (!comm.sp4()) return true;
    auto& a = sp;
    a.capacity = max_rows;
    const int local = (max_rows+3)/4;
    if (const char* flag = std::getenv("DSV41_SP_PROJECT")) a.project = std::strcmp(flag,"1") == 0;
    if (const char* flag = std::getenv("DSV41_SP_PIPELINE")) a.dual = std::strcmp(flag,"0") != 0;
    if (const char* flag = std::getenv("DSV41_SP_MOE_SPLIT")) a.split_moe = std::strcmp(flag,"1") == 0;
    const char* profile = std::getenv("DSV41_PREFILL_PROFILE");
    a.profile = profile && !std::strcmp(profile,"1");
    if (a.profile) {
        // Two panels, each with attention, FFN, two reductions and two
        // gathers. Reserve room for the initial projection and Engram.
        a.spans.resize(1 + 16 * NUM_LAYERS);
        for (auto& span : a.spans)
            if (!cuda_ok(cudaEventCreate(&span.begin),"SP profile start") ||
                !cuda_ok(cudaEventCreate(&span.end),"SP profile end")) return false;
    }
    if (!cuda_ok(cudaStreamCreateWithPriority(&a.compute,cudaStreamNonBlocking,priority),"SP compute") ||
        !cuda_ok(a.wkv.init(std::max(64,local),6144,25600),"SP Engram projection")) return false;
    for (auto* ev : {&a.start,&a.produced[0],&a.produced[1],&a.coeffs[0],&a.coeffs[1],
                     &a.consumed[0],&a.consumed[1],&a.index_ready,&a.index_done,
                     &a.w2_quarter_done[0],&a.w2_quarter_done[1],&a.w2_quarter_done[2],&a.w2_quarter_done[3]})
        if (!cuda_ok(cudaEventCreateWithFlags(ev,cudaEventDisableTiming),"SP dependency")) return false;
    return alloc_dev(&a.full,size_t(max_rows)*5280,"SP input") &&
           alloc_dev(&a.compact,size_t(local)*5280,"SP local input") &&
           alloc_dev(&a.routes,size_t(max_rows)*48,"SP routes") &&
           alloc_dev(&a.local_routes,size_t(local)*48,"SP local routes") &&
           alloc_dev(&a.x,size_t(local)*HIDDEN_DIM,"SP local BF16") &&
           alloc_dev(&a.taps,33*15360,"SP taps");
}
void shutdown_sp() {
    auto& a = sp;
    if (a.compute) { cudaStreamSynchronize(a.compute); cudaStreamDestroy(a.compute); a.compute=nullptr; }
    for (auto* ev : {&a.start,&a.produced[0],&a.produced[1],&a.coeffs[0],&a.coeffs[1],
                     &a.consumed[0],&a.consumed[1],&a.index_ready,&a.index_done,
                     &a.w2_quarter_done[0],&a.w2_quarter_done[1],&a.w2_quarter_done[2],&a.w2_quarter_done[3]})
        if (*ev) { cudaEventDestroy(*ev); *ev=nullptr; }
    for (auto& span : a.spans) {
        if (span.begin) cudaEventDestroy(span.begin);
        if (span.end) cudaEventDestroy(span.end);
    }
    a.spans.clear();
    free_dev(a.full); free_dev(a.compact); free_dev(a.routes); free_dev(a.local_routes);
    free_dev(a.x); free_dev(a.taps);
    a.wkv.shutdown();
}

// Local j owns chunk row 4*j+rank. Every interval begins on a multiple
// of four, including the trimmed suffix. Compact buffers have separate
// regions for A and B. An output cannot alias the other interval's input.
template<bool Profile>
bool prefill_sp(int M,int chunk_start,int omit,int prompt_rows,bool last_chunk,int tail_start,int tail_rows) {
    auto& a = sp;
    auto compute=a.compute;
    const auto wire=stream;
    const NsaMhcState::SpIndex index{comm,wire,a.index_ready,a.index_done,chunk_start+M};
    const int rank=cfg.tp_rank;
    const int H=HIDDEN_DIM;
    const int stride=(a.capacity+3)/4;
    auto owned=[rank](int m){return (m+3-rank)/4;};
    auto fullq=[&](int i){return a.full+size_t(i)*H;};
    auto fulls=[&](int i){return a.full+size_t(a.capacity)*H+size_t(i)*160;};
    // Eligibility is a property of the whole target layer. Producers
    // and consumers may use different A/B partitions within that layer.
    auto projected=[&](int layer){
        return a.project && M>=prefill_rows::sp_min_rows && M<=a.capacity &&
               weights.layers[layer].attn.wqkv_a.weight!=nullptr;
    };
    // Wire time covers collectives and coefficient waits. Stream spans
    // can overlap. Only Total measures the end-to-end critical path.
    auto gather=[&](auto call) {
        if constexpr (Profile) {
            auto e = a.begin(SequenceParallel::Wire,wire);
            if (e != cudaSuccess) return e;
        }
        auto e = call();
        if constexpr (Profile) if (e == cudaSuccess) e = a.end(wire);
        return e;
    };
    auto quant=[&](int off,int n,const LayerAttnWeights* att,const LayerMoeWeights* moe,int layer)->cudaError_t {
        const int j=off/4, k=owned(n);
        auto* lq=a.compact+size_t(j)*H;
        auto* ls=a.compact+size_t(stride)*H+size_t(j)*160;
        auto* lx=a.x+size_t(j)*H;
        if(att && projected(layer)) {
            const int units=NsaMhcState::sp_attn_units(*att);
            auto* full=x_norm+size_t(off)*units;
            const void* send=nullptr;
            // Stream order permits temporary use of the as-yet unwritten
            // tail of x_norm. Earlier packed rows [0,off) stay untouched.
            if constexpr (Profile) {
                auto e = a.begin(SequenceParallel::Attn,wire);
                if (e != cudaSuccess) return e;
            }
            auto e=NsaMhcState::pack_attn_sp(*att,a.wkv,lx,a.compact,full,n,k,send,wire);
            if(e!=cudaSuccess)return e;
            if constexpr (Profile) {
                e = a.end(wire);
                if (e != cudaSuccess) return e;
            }
            return gather([&]{return comm.allgather_rows(send,full,n,2*units,wire);});
        }
        auto e=fp8_ws.quantize_act(lx,lq,ls,k,H,wire);
        if(e!=cudaSuccess)return e;
        void *send=nullptr,*recv=nullptr;
        int extra=0;
        if(moe){
            send=a.local_routes+size_t(j)*48;
            recv=a.routes+size_t(off)*48;
            extra=48;
            e=moe_ws.route_sp(lx,*moe,send,k,wire);
            if(e!=cudaSuccess)return e;
        } else if(att->has_indexer || att->has_compressor || !att->wqkv_a.weight){
            // BF16-only projections must never use dequantized activations.
            send=lx;recv=x_norm+size_t(off)*H;extra=2*H;
        }
        return gather([&]{return comm.allgather_fp8(lq,ls,send,fullq(off),fulls(off),recv,n,extra,wire);});
    };
#define SP_CALL(call) do { if (!cuda_ok((call),#call)) return false; } while(0)
    if constexpr (Profile) {
        a.used = 0;
        SP_CALL(a.begin(SequenceParallel::Total,wire));
        ++a.used;
    }
    const int local=owned(M);
    k_embed_expand_prefill<<<local,256,0,wire>>>(weights.embed,d_prefill_tokens,h_buf_a,local,rank,4);
    SP_CALL(cudaGetLastError());
    SP_CALL(nsa_state.init_identity_pre_mix(pre_buf0,local,wire));
    const int tap_base=tail_start/4*4;
    const int tap_n=M-tap_base;
    float *current=pre_buf0,*attpre=pre_buf1,*ffnpre=pre_buf2;
    int previous_boundary = -1;
    for(int l=0;l<cfg.num_layers-omit;++l){
        const auto& w=weights.layers[l];
        const int skip=prefill_rows::skip(l,prompt_rows,chunk_start,M), rows=M-skip;
        const bool keys_only=prompt_rows && !last_chunk && l>=CANDIDATE_SOURCE_L && l+1==cfg.num_layers-omit;
        const bool engnext=l+1<cfg.num_layers && weights.layers[l+1].engram.active;
        if(w.engram.active){
            if constexpr (Profile) SP_CALL(a.begin(SequenceParallel::Engram,wire));
            SP_CALL(engram.gate_sp(w.engram,h_buf_a,local,wire));
            if constexpr (Profile) SP_CALL(a.end(wire));
        }
        if(l==0||w.engram.active){
            SP_CALL(nsa_state.mhc_collapse_rmsnorm(h_buf_a,current,w.attn_norm,a.x,local,wire));
            SP_CALL(quant(0,M,&w.attn,nullptr,l));
        }
        const bool tap = tail_rows && l>=37 && l<=39;
        if(tap){
            SP_CALL(nsa_state.extract_dspark_tap(h_buf_a+size_t(tap_base/4)*HC_FLAT_DIM,
                                                 a.taps,l-37,owned(tap_n),wire));
        }
        const int split=a.dual && skip%4096==0 && rows>=8192 ? ((rows+4096)/8192)*4096 : rows;
        const int parts=split<rows?2:1;
        // With matching boundaries, attention A can consume the previous
        // FFN's A gather while the wire still reduces and projects B.
        const bool overlap = parts==2 && previous_boundary==skip+split && !w.engram.active && !tap;
        if (!overlap) {
            SP_CALL(cudaEventRecord(a.start,wire));
            SP_CALL(cudaStreamWaitEvent(compute,a.start,0));
        }
        previous_boundary = parts==2 ? skip+split : -1;
        // Keep both wire panels in either mode. Only the routed TP4 GEMMs
        // combine the panels. Diagnostic EP retains its stripe ownership.
        const bool combine = parts==2 && !a.split_moe && !ep_shared;
        for(int sub=0;sub<2;++sub){
            if(sub && keys_only)break;
            const bool quarters = sub && rows >= 8192 && !ep_shared &&
                                  (combine || parts == 1) && comm.sp4_quarters();
            for(int p=0;p<parts;++p){
                const int off=skip+(p?split:0), n=p?rows-split:split;
                const int j=off/4,k=owned(n);
                const auto at=size_t(off)*H;
                const auto lc=size_t(j)*H;
                const auto h=size_t(j)*HC_FLAT_DIM;
                auto* residual=(sub?h_buf_b:h_buf_a)+h;
                auto* updated=(sub?h_buf_a:h_buf_b)+h;
                auto* pre=(sub?ffnpre:attpre)+size_t(j)*HC_MULT;
                auto* post=post_buf+size_t(j)*HC_MULT;
                auto* comb=comb_buf+size_t(j)*HC_MULT*HC_MULT;
                auto* reduced=(sub?ffn_allred:attn_allred)+lc;
                // consumed[p] releases this panel's attention partial before
                // W2 writes the BF16 FFN sum. Keep FP32 shared scratch separate.
                auto* partial_bf16=attn_partial+at;
                auto* shared=sub && ep_shared ? ep_shared+at : nullptr;
                if(!sub){
                    if (overlap) SP_CALL(cudaStreamWaitEvent(compute,a.consumed[p],0));
                    const bool packed=projected(l);
                    const bool use_q=!packed && w.attn.wqkv_a.weight;
                    const bool need_x=!use_q||w.attn.has_indexer||w.attn.has_compressor;
                    const auto* input=packed ? x_norm+size_t(off)*NsaMhcState::sp_attn_units(w.attn)
                                             : (need_x?x_norm+at:nullptr);
                    if constexpr (Profile) SP_CALL(a.begin(SequenceParallel::Attn,compute));
                    SP_CALL(nsa_state.attention_prefill(l,input,w.attn,
                        fp8_ws,chunk_start+off,n,partial_bf16,compute,nullptr,off,keys_only,
                        use_q?fullq(off):nullptr,use_q?fulls(off):nullptr,packed,&index));
                    if constexpr (Profile) SP_CALL(a.end(compute));
                }else if(!combine || p==0){
                    SP_CALL(cudaStreamWaitEvent(compute,a.consumed[p],0));
                    if (combine) SP_CALL(cudaStreamWaitEvent(compute,a.consumed[1],0));
                    const int batch = combine ? rows : n;
                    if constexpr (Profile) SP_CALL(a.begin(SequenceParallel::Moe,compute));
                    SP_CALL(moe_ws.forward_tp3(nullptr,w.moe,fp8_ws,ffn_partial+at,batch,compute,
                        nullptr,shared?nullptr:partial_bf16,batch,0,fullq(off),fulls(off),
                        a.routes+size_t(off)*48,shared,shared!=nullptr,nullptr,nullptr,0,
                        quarters ? a.w2_quarter_done : nullptr));
                    if constexpr (Profile) SP_CALL(a.end(compute));
                }
                SP_CALL(cudaEventRecord(a.produced[p],compute));
                // Waiting for the entire W2 here would serialize all four transfers.
                if (!quarters) SP_CALL(cudaStreamWaitEvent(wire,a.produced[p],0));
                else if (p == 0) SP_CALL(cudaStreamWaitEvent(wire,a.w2_quarter_done[0],0));
                if(keys_only)continue;
                SP_CALL(cudaStreamWaitEvent(mhc_stream,a.produced[p],0));
                SP_CALL(nsa_state.mhc_compute_coeffs(residual,
                    sub?w.mhc.hc_ffn_fn:w.mhc.hc_attn_fn,
                    sub?w.mhc.hc_ffn_scale:w.mhc.hc_attn_scale,
                    sub?w.mhc.hc_ffn_base:w.mhc.hc_attn_base,
                    pre,post,comb,k,mhc_stream));
                SP_CALL(cudaEventRecord(a.coeffs[p],mhc_stream));
                if constexpr (Profile) SP_CALL(a.begin(SequenceParallel::Wire,wire));
                if (quarters) {
                    // One W2 covers both panels. Scatter all active rows once per
                    // quarter, then consume the two compact panels in wire order.
                    if (p == 0) {
                        constexpr int width = HIDDEN_DIM / 4;
                        for (int q=0; q<4; ++q) {
                            if (q) SP_CALL(cudaStreamWaitEvent(wire,a.w2_quarter_done[q],0));
                            SP_CALL(comm.reduce_scatter_bf16(partial_bf16+q*width,
                                                             reduced+q*width,rows,width,wire,H));
                        }
                    }
                } else {
                    SP_CALL(shared?comm.reduce_scatter_f32(ffn_partial+at,reduced,n,H,wire,shared)
                                  :comm.reduce_scatter_bf16(partial_bf16,reduced,n,H,wire));
                }
                SP_CALL(cudaStreamWaitEvent(wire,a.coeffs[p],0));
                if constexpr (Profile) SP_CALL(a.end(wire));
                if(sub && (engnext || l+1==cfg.num_layers)){
                    SP_CALL(nsa_state.mhc_post_expand(reduced,residual,post,comb,updated,k,wire));
                }else{
                    SP_CALL(nsa_state.mhc_post_and_next_collapse(reduced,residual,post,comb,
                        updated,pre,sub?weights.layers[l+1].attn_norm:w.ffn_norm,a.x+lc,nullptr,-1,k,wire));
                    SP_CALL(quant(off,n,sub?&weights.layers[l+1].attn:nullptr,sub?nullptr:&w.moe,l+1));
                }
                SP_CALL(cudaEventRecord(a.consumed[p],wire));
            }
            if(!sub && engnext){
                // This uses a private GEMM workspace. FFN(A/B) can run on
                // compute while the wire stream resolves the next Engram.
                const auto& next=weights.layers[l+1].engram;
                if constexpr (Profile) SP_CALL(a.begin(SequenceParallel::Engram,wire));
                SP_CALL(engram.project_sp(layer_engram_slot(l+1),next,a.wkv,comm,
                                          chunk_start,M,local,wire));
                if constexpr (Profile) SP_CALL(a.end(wire));
            }
        }
        if(keys_only)break;
        auto* old=current; current=ffnpre; ffnpre=attpre; attpre=old;
    }
    if(tail_rows){
        SP_CALL(gather([&]{return comm.allgather_rows(a.taps,d_tail_taps,tap_n,15360*2,wire);}));
        SP_CALL(dspark.seed_rings(d_tail_taps+size_t(tail_start-tap_base)*15360,
            weights,nsa_state,fp8_ws,chunk_start+tail_start,tail_rows,wire));
    }
    if(last_chunk){
        // Only the owner forms the final hidden vector. Gather the last
        // complete stripe including any partial tail, then select row M-1.
        const int begin=(M-1)/4*4;
        const int n=M-begin;
        if(rank<n) SP_CALL(nsa_state.mhc_collapse_rmsnorm(
            h_buf_a+size_t(begin/4)*HC_FLAT_DIM,current+size_t(begin/4)*HC_MULT,
            weights.final_norm,a.x,1,wire));
        SP_CALL(gather([&]{return comm.allgather_rows(a.x,x_norm,n,2*H,wire);}));
        SP_CALL(cudaMemcpyAsync(final_normed,x_norm+size_t(n-1)*H,H*2,cudaMemcpyDeviceToDevice,wire));
    }
    if constexpr (Profile) SP_CALL(a.report(M,cfg.num_layers-omit,wire));
#undef SP_CALL
    return true;
}
