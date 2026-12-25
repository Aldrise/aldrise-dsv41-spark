// ============================================================================
// ALDRISE DSV41 V2 — Wave 30 continuous batching engine methods.
// Included inside AldriseDsv41Engine::Impl (after decode_loop).
// ============================================================================

// ---------------------------------------------------------------------------
// Active-bank binding helpers (swap per-bank host state into legacy fields)
// ---------------------------------------------------------------------------
void batch_bind_bank(int bank) {
    if (!batch_mode_ || bank < 0 || bank >= batch_max_) return;
    auto& c = batch_ctx_[size_t(bank)];
    std::swap(host_seq, c.host_seq);
    std::swap(anchor_token, c.anchor);
    std::swap(live_length, c.live_length);
    temperature = c.temperature;
    top_p_ = c.top_p;
    top_k_ = c.top_k;
    seed = c.seed;
    nsa_state.select_slot(bank);
    engram.select_slot(bank);
    batch_bound_bank_ = bank;
}

void batch_unbind_bank(int bank) {
    if (!batch_mode_ || bank < 0 || bank >= batch_max_) return;
    auto& c = batch_ctx_[size_t(bank)];
    std::swap(host_seq, c.host_seq);
    std::swap(anchor_token, c.anchor);
    std::swap(live_length, c.live_length);
    batch_bound_bank_ = -1;
}

// ---------------------------------------------------------------------------
// Rank-0 prefill chunk driver (uses legacy op=1/op=2 control messages with
// the dedicated batch begin flag so every rank targets the assigned bank).
// ---------------------------------------------------------------------------
bool batch_run_prefill_chunk(int bank, const batch::Request& req,
                             int chunk_start, int chunk_rows, bool last,
                             bool first_chunk = false, int prefix_source = 0) {
    StepControlCmd begin{};
    if (first_chunk || chunk_start == 0) {
        begin.op = 1;
        begin.start_pos = chunk_start;
        begin.rows = int(req.prompt_ids.size());
        begin.flags = prefix_source | batch::kCmdFlagBatchBegin;
        std::memcpy(begin.tokens, &req.cfg.seed, sizeof(req.cfg.seed));
        std::memcpy(begin.tokens + 2, &req.cfg.temperature, sizeof(req.cfg.temperature));
        const float tp_send = (req.cfg.top_p > 0.0f && req.cfg.top_p <= 1.0f) ? req.cfg.top_p : 1.0f;
        std::memcpy(begin.tokens + 3, &tp_send, sizeof(tp_send));
        begin.tokens[4] = bank;
        begin.tokens[5] = std::max(0, req.cfg.top_k);
        begin.tokens[8] = req.cfg.starts_in_think ? 1 : 0;
        begin.tokens[9] = req.cfg.max_think_tokens;
        begin.tokens[10] = 1;
        begin.tokens[11] = req.cfg.prefix_cache ? 1 : 0; // FIX C warm snapshot
        if (!comm.broadcast_cmd(&begin) || !begin_request(begin)) return false;
    }
    std::vector<int32_t> toks(req.prompt_ids.begin() + chunk_start,
                              req.prompt_ids.begin() + chunk_start + chunk_rows);
    StepControlCmd cmd{};
    cmd.op = 2;
    cmd.start_pos = chunk_start;
    cmd.rows = chunk_rows;
    if (last) cmd.flags = prefix::segment_end | prefix::sample;
    // Wave 35 (BUG 4.1): mirror generate()'s bounded-prefill signaling so
    // multi-chunk 32K/64K/128K/256K prefills run the 21-layer path instead of
    // all 40 layers. remaining is relative to the full batch prompt end.
    static const bool w72_no_bounded_rows = [] {
        const char* v = std::getenv("DSV41_W72_NO_BOUNDED_ROWS");
        return v && v[0] == '1' && !v[1];
    }();
    if (!w72_no_bounded_rows && cfg.num_layers == NUM_LAYERS && !std::getenv("DSV41_DEBUG_TRACE") &&
        (cfg.bounded_prefill || cfg.bounded_rows)) {
        const int remaining = int(req.prompt_ids.size()) - (chunk_start + chunk_rows);
        cmd.tokens[0] = prefill_rows::omit(remaining);
        cmd.tokens[1] = cfg.bounded_rows ? int(req.prompt_ids.size()) : 0;
    }
    if (!comm.broadcast_cmd(&cmd) ||
        !comm.broadcast_prefill_tokens(toks.data(), chunk_rows) ||
        !process_chunk(cmd, toks.data())) {
        if (batch_bound_bank_ >= 0) batch_unbind_bank(batch_bound_bank_);
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Wave 37B: packed multi-slot short-prompt prefill (pure native FP8+MXFP4).
//
// All queued short prompts are concatenated into one packed token-owner
// sequence (each slot padded to a multiple of 4 tokens so slot offsets stay
// rank-aligned). The dense + routed MoE weights stream ONCE for all slots
// (~68 GB/rank per prefill -> ~68 GB total instead of B x 68 GB), while
// attention/compressor/indexer/window state runs per bank into that slot's
// own NsaMhcState bank. Executed identically on all TP ranks from a
// broadcast BatchStepCmd + concatenated token vector.
// ---------------------------------------------------------------------------
bool batch_run_packed_short_prefill(const batch::BatchStepCmd& cmd,
                                    const int32_t* tokens,
                                    std::vector<int32_t>& anchors) {
    anchors.clear();
    const bool is_chunk = (cmd.op == batch::kBatchOpPrefillPackedChunk);
    if (!batch::validate_batch_cmd(cmd) ||
        (cmd.op != batch::kBatchOpPrefillPacked && !is_chunk))
        return false;
    if (!v2_enabled || !v2.ring || !v2.weights_packed) return false;
    const int nslots = int(cmd.n_slots);
    if (nslots < 1 || nslots > batch::kMaxBatch || !tokens) return false;
    const int rank = cfg.tp_rank;
    const V2RankMap& rmap = v2.rank_map;
    if (!rmap.balanced) return false;

    int L[8] = {}, P[8] = {}, G[8] = {}, J[8] = {}, tok_off[8] = {};
    int chunk_start[8] = {}, end_pos[8] = {}, prompt_len[8] = {}, banks_arr[8] = {};
    bool first_chunk[8] = {}, last_chunk[8] = {};
    bool any_last = false, all_start_zero = true;
    int min_rem = 0x3fffffff;
    int total_tokens = 0;
    for (int s = 0; s < nslots; ++s) {
        const auto& p = cmd.slots[s];
        if (!p.active || p.bank < 0 || p.bank >= batch_max_) return false;
        banks_arr[s] = p.bank;
        L[s] = int(p.rows);
        if (L[s] <= 0) return false;
        chunk_start[s] = is_chunk ? int(p.pos) : 0;
        if (chunk_start[s] < 0 || (chunk_start[s] & 3) != 0) return false;
        if (chunk_start[s] != 0) all_start_zero = false;
        first_chunk[s] = !is_chunk || (p.flags & batch::kPlanFlagFirstChunk) != 0;
        last_chunk[s] = !is_chunk || (p.flags & batch::kPlanFlagLastChunk) != 0;
        if (last_chunk[s]) any_last = true;
        end_pos[s] = chunk_start[s] + L[s];
        if (end_pos[s] > cfg.max_seq_len) return false;
        prompt_len[s] = (is_chunk && p.row_offset > 0) ? int(p.row_offset) : end_pos[s];
        if (prompt_len[s] < end_pos[s]) prompt_len[s] = end_pos[s];
        if (!last_chunk[s]) min_rem = std::min(min_rem, prompt_len[s] - end_pos[s]);
        P[s] = (L[s] + 3) & ~3;
        tok_off[s] = total_tokens;
        total_tokens += L[s];
    }
    int Mpack = 0;
    for (int s = 0; s < nslots; ++s) {
        G[s] = Mpack; J[s] = G[s] / 4; Mpack += P[s];
    }
    if (Mpack > v2.cap || (!is_chunk && Mpack > 4096)) return false;
    extern thread_local bool w49_short_pack;
    static const bool native_tiles = [] {
        const char* e = std::getenv("DSV41_W49_PACK_NATIVE");
        return e && std::atoi(e) != 0;
    }();
    struct PanelGuard {
        bool old = w49_short_pack;
        ~PanelGuard() { w49_short_pack = old; }
    } panel_guard;
    w49_short_pack = native_tiles && !is_chunk;
    for (int sl = 0; sl < nslots; ++sl)
        if (L[sl] > 192) w49_short_pack = false;
    const int J_total = Mpack / 4;
    if (Mpack % 4 || J_total <= 0 || J_total > v2.local_cap) return false;
    if (total_tokens > int(cmd.total_rows) && cmd.total_rows != 0) return false;

    int layers_run = cfg.num_layers;
    if (layers_run <= 0 || layers_run > NUM_LAYERS) return false;
    if (!any_last && layers_run == NUM_LAYERS && !std::getenv("DSV41_DEBUG_TRACE") &&
        (cfg.bounded_prefill || cfg.bounded_rows) && min_rem > 0) {
        const int omit = prefill_rows::omit(min_rem);
        if (omit > 0 && omit < NUM_LAYERS) layers_run = NUM_LAYERS - omit;
    }
    if (checkpoint_prefill) return false;
    v2_prefill_detail::PackedSlotDesc desc{};
    desc.nslots = nslots;
    for (int s = 0; s < nslots; ++s) {
        desc.G[s] = G[s]; desc.P[s] = P[s]; desc.L[s] = L[s];
        desc.J[s] = J[s]; desc.tok_off[s] = tok_off[s];
    }

    // Per-slot tail bookkeeping for DSpark seeding.
    constexpr int kPackedTapStrideLocal = 68; // ceil((256+3)/4) rows per slot
    const int tap_keep_cap = dspark16_active_ ? 256 : WINDOW_SIZE;
    int kept_tail[8] = {}, tail_start[8] = {}, tail_base[8] = {}, tail_n[8] = {};
    int tail_local_need[8] = {};
    for (int s = 0; s < nslots; ++s) {
        if (!last_chunk[s]) continue;
        kept_tail[s] = std::min(L[s], tap_keep_cap);
        tail_start[s] = L[s] - kept_tail[s];
        tail_base[s] = (tail_start[s] / 4) * 4;
        tail_n[s] = L[s] - tail_base[s];
        tail_local_need[s] = rmap.local_rows(rank, tail_n[s]);
    }
    // Disjoint candidate-mask regions (per slot), counted in this rank's own rows.
    // Size them by the fullest rank so every rank accepts or rejects the same step.
    int mask_row_off[8] = {};
    {
        long long cursor = 0;
        const long long cap_bytes =
            (long long)nsa_state.v2_index_view(CANDIDATE_SOURCE_L).cand_bytes;
        for (int s = 0; s < nslots; ++s) {
            const int mbytes = ((end_pos[s] + 127) / 128) * 16;
            mask_row_off[s] = int((cursor + mbytes - 1) / mbytes);
            cursor = (long long)(mask_row_off[s] + rmap.max_local_rows(L[s])) * mbytes;
        }
        if (cursor > cap_bytes) return false;
    }

    // Reset banks only on first_chunk (continuation chunks keep bank KV/Engram state).
    for (int s = 0; s < nslots; ++s) {
        const int bank = cmd.slots[s].bank;
        if (first_chunk[s]) {
            cudaError_t e = nsa_state.reset_slot(bank, stream);
            if (!cuda_ok(e, "packed reset_slot")) return false;
            batch_warm_valid_[bank] = false;
            batch_warm_tokens_[bank].clear();
            batch_warm_salt_[bank].clear();
            batch_live_valid_[bank] = false;
            batch_live_tokens_[bank].clear();
            batch_live_salt_[bank].clear();
            batch_sam_reset_bank(bank);
            auto keep_req = batch_ctx_[size_t(bank)].request;
            batch_ctx_[size_t(bank)] = BatchBankCtx{};
            batch_ctx_[size_t(bank)].request = keep_req;
            batch_ctx_[size_t(bank)].active = true;
            batch_ctx_[size_t(bank)].temperature = cmd.slots[s].temperature;
            batch_ctx_[size_t(bank)].top_p = (cmd.slots[s].top_p > 0.0f && cmd.slots[s].top_p <= 1.0f)
                ? cmd.slots[s].top_p : 1.0f;
            batch_ctx_[size_t(bank)].top_k = std::max(0, cmd.slots[s].top_k);
            batch_ctx_[size_t(bank)].seed = cmd.slots[s].seed;
            batch_ctx_[size_t(bank)].req_id = keep_req ? keep_req->id : 0;
            batch_ctx_[size_t(bank)].prompt_len = prompt_len[s];
            engram.select_slot(bank);
            e = engram.reset_slot_history(bank, stream);
            if (!cuda_ok(e, "packed engram reset")) return false;
            if (dspark_active) {
                e = dspark.reset(stream);
                if (!cuda_ok(e, "packed dspark reset")) return false;
            }
            if (dspark16_active_) {
                e = dspark16_.reset_bank(bank, stream);
                if (!cuda_ok(e, "packed dspark16 reset")) return false;
                dspark16_router_reset(bank);
            }
        }
        if (dspark16_active_) {
            dspark16_router_observe(bank, tokens + tok_off[s], L[s]);
        }
    }
    dual_sam.reset();
    comm.set_prefill_rows(Mpack);

    // Record engram token history and embed packed local rows.
    struct PackedWords {
        EngramTp3Runtime& e;
        ~PackedWords() { e.set_packed(false); }
    } packed_words{engram};
    engram.set_packed(true);
    for (int s = 0; s < nslots; ++s) {
        const int bank = cmd.slots[s].bank;
        engram.select_slot(bank);
        cudaError_t e = engram.prefill_record_tokens(tokens + tok_off[s], chunk_start[s], L[s], stream);
        if (!cuda_ok(e, "packed engram record")) return false;
    }
    v2_prefill_detail::k_embed_packed_slots<<<J_total, 256, 0, stream>>>(
        weights.embed, tokens, desc, h_buf_a, rank, J_total);
    if (!cuda_ok(cudaGetLastError(), "packed embed")) return false;
    {
        cudaError_t e = nsa_state.init_identity_pre_mix(pre_buf0, J_total, stream);
        if (!cuda_ok(e, "packed identity pre_mix")) return false;
    }

    const NsaMhcState::V2Buffers nv = nsa_state.v2_buffers();
    if (!nv.kv_local || !nv.kv_full || !nv.ag_local || !nv.ag_full ||
        nv.local_cap < J_total || nv.max_rows_pad < Mpack) {
        fprintf(stderr, "[dsv41-batch] packed prefill V2 buffers too small\n");
        return false;
    }
    static const int kv_ag_fp8_env = [] {
        const char* v = std::getenv("DSV41_V2_KV_AG_FP8");
        if (!v || !v[0]) return 1;
        return std::atoi(v) != 0 ? 1 : 0;
    }();
    static const int w2_bands_env = [] {
        const char* v = std::getenv("DSV41_V2_W2_BANDS");
        if (!v || !v[0]) return 0;
        int b = std::atoi(v);
        return (b == 4 || b == 8) ? b : 0;
    }();
    static const int w13_blocks = [] {
        const char* v = std::getenv("DSV41_V2_W13_BLOCKS");
        int b = (v && v[0]) ? std::atoi(v) : 48;
        return b > 0 ? b : 48;
    }();
    dsv41_v2::Ring& ring = *v2.ring;
    __nv_bfloat16* x_abs = x_norm;
    float* current = pre_buf0;
    float* attpre = pre_buf1;
    float* ffnpre = pre_buf2;

    static const bool packed_prof = [] {
        const char* v = std::getenv("DSV41_PACKED_PROF");
        return v && *v && std::atoi(v) != 0;
    }();
    static const bool pa_subprof = [] {
        const char* v = std::getenv("DSV41_PACKED_ATTN_SUBPROF");
        return v && *v && std::atoi(v) != 0;
    }();
    constexpr int kPP = 8;
    constexpr int kPA = 8;
    std::vector<cudaEvent_t> pp_ev;
    std::vector<cudaEvent_t> pa_ev;
    double pp_sum[kPP] = {};
    double pa_sum[kPA] = {};
    if (packed_prof && rank == 0) {
        pp_ev.resize((size_t)layers_run * kPP * 2, nullptr);
        for (auto& ev : pp_ev) cudaEventCreate(&ev);
    }
    if (pa_subprof && rank == 0) {
        pa_ev.resize((size_t)layers_run * kPA * 2, nullptr);
        for (auto& ev : pa_ev) cudaEventCreate(&ev);
    }
    auto pp_mark = [&](int l, int ph) {
        if (packed_prof && rank == 0 && !pp_ev.empty())
            cudaEventRecord(pp_ev[(size_t(l) * kPP + ph) * 2 + 1], stream);
    };
    auto pp_start = [&](int l, int ph) {
        if (packed_prof && rank == 0 && !pp_ev.empty())
            cudaEventRecord(pp_ev[(size_t(l) * kPP + ph) * 2], stream);
    };
    auto pa_s = [&](int l, int ph) {
        if (pa_subprof && rank == 0 && !pa_ev.empty())
            cudaEventRecord(pa_ev[(size_t(l) * kPA + ph) * 2], stream);
    };
    auto pa_e = [&](int l, int ph) {
        if (pa_subprof && rank == 0 && !pa_ev.empty())
            cudaEventRecord(pa_ev[(size_t(l) * kPA + ph) * 2 + 1], stream);
    };

    for (int l = 0; l < layers_run; ++l) {
        pp_start(l, 0);
        const LayerWeights& w = weights.layers[l];
        cudaError_t e = cudaSuccess;
        // Engram layer: per-bank gated lookup into residual h_buf_a.
        if (w.engram.active) {
            const int slot01 = layer_engram_slot(l);
            for (int s = 0; s < nslots; ++s) {
                const int bank = cmd.slots[s].bank;
                const int lv = rmap.local_rows(rank, L[s]);
                engram.select_slot(bank);
                e = engram.project_sp_rs(slot01, w.engram, fp8_ws, comm, chunk_start[s], L[s], lv,
                                         stream, &ring);
                if (!cuda_ok(e, "packed engram rs")) return false;
                e = engram.wkv_gemm_sp(w.engram, fp8_ws, lv, stream);
                if (!cuda_ok(e, "packed engram wkv")) return false;
                e = engram.gate_sp(w.engram, h_buf_a + (size_t)J[s] * HC_FLAT_DIM, lv, stream);
                if (!cuda_ok(e, "packed engram gate")) return false;
            }
        }
        // mHC collapse for attention input across all local rows.
        e = nsa_state.mhc_collapse_rmsnorm(h_buf_a, current, w.attn_norm, x_abs,
                                           J_total, stream);
        if (!cuda_ok(e, "packed collapse attn")) return false;
        // DSpark taps (pre-attention residual) for layers 37..39.
        if ((dspark_active || dspark16_active_) && l >= 37 && l <= 39) {
            for (int s = 0; s < nslots; ++s) {
                if (tail_local_need[s] <= 0) continue;
                e = nsa_state.extract_dspark_tap(
                    h_buf_a + (size_t)(J[s] + tail_base[s] / 4) * HC_FLAT_DIM,
                    v2.taps + (size_t)s * kPackedTapStrideLocal * 15360, l - 37,
                    tail_local_need[s], stream);
                if (!cuda_ok(e, "packed extract tap")) return false;
            }
        }
        // mHC attention coefficients over all local rows (absolute layout).
        e = nsa_state.mhc_compute_coeffs(
            h_buf_a, w.mhc.hc_attn_fn, w.mhc.hc_attn_scale, w.mhc.hc_attn_base,
            attpre, v2.post_a, v2.comb_a, J_total, stream);
        if (!cuda_ok(e, "packed mhc coeffs attn")) return false;
        e = cudaMemsetAsync(attn_partial, 0,
                            (size_t)J_total * HIDDEN_DIM * sizeof(__nv_bfloat16), stream);
        if (!cuda_ok(e, "packed memset attn")) return false;

        pp_mark(l, 0);
        // Wave 42: hoist the dense attention projections (wqkv_a, compressor,
        // indexer Q/weights, wq_b, wo_a, wo_b) across ALL packed slots so each
        // layer's full-head FP8 weight matrices stream once instead of 8x.
        int pJ[8] = {}, pLv[8] = {}, pLp[8] = {};
        for (int s = 0; s < nslots; ++s) {
            pJ[s] = J[s];
            pLv[s] = rmap.local_rows(rank, L[s]);
            pLp[s] = P[s] / 4;
        }
        pp_start(l, 1);
        pa_s(l, 0);
        if (all_start_zero) {
            e = nsa_state.v2_packed_attn_dense(l, w.attn, fp8_ws, rank, nslots, pJ, pLv,
                                               J_total, x_abs, stream);
        } else {
            e = w70_v2_packed_attn_dense_off(nsa_state, l, w.attn, fp8_ws, rank, nslots, pJ, pLv,
                                             chunk_start, J_total, x_abs, stream);
        }
        if (!cuda_ok(e, "packed v2_attn_prep")) return false;
        pa_e(l, 0);
        pa_s(l, 1);
        e = nsa_state.v2_packed_attn_wq_b(l, w.attn, fp8_ws, J_total, stream);
        if (!cuda_ok(e, "packed v2_attn_wq_b")) return false;
        pa_e(l, 1);
        // Wave 43B: batch all slots' local KV rows into ONE contiguous TX
        // layout [local row J[s], width kv_w) and run ONE ring.allgather for
        // the whole packed batch per layer (was 8 allgathers/layer = 320
        // across 40L). The same is done for the compressor rows on the four
        // compressor layers. Slot s lands at global rows [G[s], G[s]+P[s]):
        // full row 4*j+r of combined local row j=J[s]+u equals G[s]+4u+r.
        {
            pa_s(l, 2);
            const bool kv_save_active = nsa_state.v2_verify_save_active();
            bool all_kv_pack = kv_ag_fp8_env && !kv_save_active;
            for (int s = 0; s < nslots; ++s)
                if (pLp[s] > v2.local_cap) all_kv_pack = false;
            const int kv_w = all_kv_pack ? 544 : 1024;
            for (int s = 0; s < nslots; ++s) {
                const int lv = pLv[s], lp = pLp[s], Js = pJ[s];
                __nv_bfloat16* kv_tx = reinterpret_cast<__nv_bfloat16*>(
                    reinterpret_cast<uint8_t*>(ring.tx_mr()) + (size_t)Js * kv_w);
                e = nsa_state.v2_packed_attn_kv_pack(l, w.attn, lv, lp, Js, kv_tx, stream);
                if (!cuda_ok(e, "packed v2_attn_prep")) return false;
            }
            try {
                ring.allgather(ring.tx_mr(), nv.kv_full, Mpack, kv_w, stream);
                e = cudaGetLastError();
            } catch (const std::exception& ex) {
                fprintf(stderr, "[dsv41-batch] packed kv allgather: %s\n", ex.what());
                return false;
            }
            if (!cuda_ok(e, "packed kv allgather")) return false;
            pa_e(l, 2);
            pa_s(l, 3);
            if (w.attn.has_compressor) {
                const int ratio = w.attn.compress_ratio;
                const int cw_comp = ratio == 2 ? 4096 : 2048;
                for (int s = 0; s < nslots; ++s) {
                    const int lv = pLv[s], lp = pLp[s], Js = pJ[s];
                    uint8_t* comp_tx = reinterpret_cast<uint8_t*>(ring.tx_mr()) +
                                       (size_t)Js * cw_comp;
                    e = nsa_state.v2_comp_pack4(ratio, lv, lp, comp_tx, stream, Js);
                    if (!cuda_ok(e, "packed comp_pack4")) return false;
                }
                try {
                    ring.allgather(ring.tx_mr(), nv.ag_full, Mpack, cw_comp, stream);
                    e = cudaGetLastError();
                } catch (const std::exception& ex) {
                    fprintf(stderr, "[dsv41-batch] packed comp allgather: %s\n", ex.what());
                    return false;
                }
                if (!cuda_ok(e, "packed comp allgather")) return false;
            }
            pa_e(l, 3);
        }
        // Per-slot KV/compressor state + sparse attention (each slot keeps its
        // own bank/window state; q and topk slices are precomputed).
        pa_s(l, 4);
        if (all_start_zero && Mpack <= 4096 && w70_vec_packed_attn_enabled()) {
            // Wave 70: vectorized 1-launch KV+ring unpack and blockIdx.z=slot sp64 attention
            // (cuts 960 serial per-slot launches -> 120 across 40L short prefill).
            e = w70_v2_packed_attn_kv_ring_vec(nsa_state, l, nslots, banks_arr, L, G, pLp, stream);
            if (!cuda_ok(e, "packed w70 kv_ring_vec")) return false;
            if (w.attn.has_compressor || w.attn.has_indexer) {
                for (int s = 0; s < nslots; ++s) {
                    const int bank = cmd.slots[s].bank;
                    const int Ls = L[s], Ps = P[s], Js = J[s], Gs = G[s];
                    const int lv = pLv[s];
                    nsa_state.select_slot(bank);
                    if (w.attn.has_compressor) {
                        const int ratio = w.attn.compress_ratio;
                        e = nsa_state.v2_comp_unpack4(ratio, Ls, Ps, stream, 0, Gs);
                        if (!cuda_ok(e, "packed comp_unpack4")) return false;
                        e = w70_v2_packed_comp_state_only(nsa_state, l, w.attn, fp8_ws, Ls, stream);
                        if (!cuda_ok(e, "packed w70 comp_state")) return false;
                    }
                    if (w.attn.has_indexer && lv > 0) {
                        if (v2.mxfp4_idx) {
                            e = v2_index_mxfp4(l, w.attn, 0, rank, Ls, lv, false, true, stream,
                                               mask_row_off[s], Js, layers_run > 24);
                        } else {
                            e = nsa_state.v2_index_legacy(l, w.attn, 0, rank, Ls, lv, false, true,
                                                          stream, mask_row_off[s], Ls, Js);
                        }
                        if (!cuda_ok(e, "packed indexer")) return false;
                    }
                }
            }
            e = w70_v2_packed_attn_sparse_vec(nsa_state, l, w.attn, fp8_ws, nslots,
                                              banks_arr, pLv, pJ, G, stream);
            if (!cuda_ok(e, "packed w70 sparse_vec")) return false;
        } else {
            for (int s = 0; s < nslots; ++s) {
                const int bank = cmd.slots[s].bank;
                const int Ls = L[s], Ps = P[s], Js = J[s], Gs = G[s];
                const int cs = chunk_start[s], ep = end_pos[s];
                const int lv = pLv[s], lp = pLp[s];
                nsa_state.select_slot(bank);
                if (w.attn.has_compressor) {
                    const int ratio = w.attn.compress_ratio;
                    e = nsa_state.v2_comp_unpack4(ratio, Ls, Ps, stream, 0, Gs);
                    if (!cuda_ok(e, "packed comp_unpack4")) return false;
                }
                e = nsa_state.v2_attn_state(l, w.attn, fp8_ws, cs, rank, Ls, Ps, lv, lp,
                                            false, true, stream, Gs, 0);
                if (!cuda_ok(e, "packed v2_attn_state")) return false;
                if (w.attn.has_indexer && lv > 0) {
                    if (v2.mxfp4_idx) {
                        e = v2_index_mxfp4(l, w.attn, cs, rank, Ls, lv, false, true, stream,
                                           mask_row_off[s], Js, layers_run > 24);
                    } else {
                        e = nsa_state.v2_index_legacy(l, w.attn, cs, rank, Ls, lv, false, true,
                                                      stream, mask_row_off[s], ep, Js);
                    }
                    if (!cuda_ok(e, "packed indexer")) return false;
                }
                if (cs == 0) {
                    e = nsa_state.v2_packed_attn_sparse(l, w.attn, fp8_ws, lv, Js, stream);
                } else {
                    e = w70_v2_packed_attn_sparse_off(nsa_state, l, w.attn, fp8_ws, lv, Js, cs, stream);
                }
                if (!cuda_ok(e, "packed v2_attn_apply")) return false;
            }
        }
        pa_e(l, 4);
        pa_s(l, 5);
        e = nsa_state.v2_packed_attn_out_hoisted(w.attn, fp8_ws, nslots, pJ, pLv, pLp,
                                                 J_total, attn_partial, stream);
        if (!cuda_ok(e, "packed v2_attn_out")) return false;
        pa_e(l, 5);
        // Wave 43B: the per-slot slices are contiguous in every operand
        // (J[s+1] = J[s] + lp[s], covering [0, J_total)), and the kernel is
        // row-independent, so one batched launch replaces nslots launches
        // (was 8x40 = 320 under-occupied 640-thread launches).
        pa_s(l, 6);
        e = nsa_state.mhc_post_and_next_collapse(
            attn_partial, h_buf_a, v2.post_a, v2.comb_a, h_buf_b, attpre,
            w.ffn_norm, x_abs, nullptr, -1, J_total, stream, nullptr,
            v2.qfp8, v2.qsc, nullptr, nullptr, 0);
        if (!cuda_ok(e, "packed mhc post attn")) return false;
        pa_e(l, 6);
        pp_mark(l, 1);
        // mHC FFN coefficients over all local rows.
        pp_start(l, 2);
        e = nsa_state.mhc_compute_coeffs(
            h_buf_b, w.mhc.hc_ffn_fn, w.mhc.hc_ffn_scale, w.mhc.hc_ffn_base,
            ffnpre, v2.post_b, v2.comb_b, J_total, stream);
        if (!cuda_ok(e, "packed mhc coeffs ffn")) return false;

        // ---- Shared-weight MoE over ALL packed rows (one weight stream) ----
        const bool use_shared_full =
            w.moe.shared_w13_full.weight != nullptr && w.moe.shared_w2_full.weight != nullptr;
        static const bool route_slot = [] {
            const char* e = std::getenv("DSV41_W49_PF_ROUTES");
            return e && std::atoi(e) != 0;
        }();
        if (route_slot) {
            for (int sl = 0; sl < nslots; ++sl) {
                const size_t j = size_t(J[sl]);
                e = moe_ws.route_sp(x_abs + j * HIDDEN_DIM, w.moe,
                    v2.routes_local + j * sizeof(v2_decode_plan_detail::Route48),
                    pLv[sl], stream, 2048);
                if (e != cudaSuccess) break;
            }
        } else {
            e = moe_ws.route_sp(x_abs, w.moe, v2.routes_local, J_total, stream, 2048);
        }
        if (!cuda_ok(e, "packed route_sp")) return false;
        // Use the same routed activation layout as prefill_v2 for this
        // prompt length, independent of the other requests in the pack.
        // Short prompts never meet the solo 2048-row FP8 RS threshold.
        const bool mx = v2.pf_moe_fp4 && L[0] > 64 && use_shared_full &&
                        l < int(v2.w13_fp4_ready.size()) && v2.w13_fp4_ready[l];
        auto* tx = reinterpret_cast<uint8_t*>(ring.tx_mr());
        if (mx) {
            e = v2_moe_fp4::launch_pack_mxfp4_route(
                x_abs, v2.routes_local, tx, J_total, J_total, 0, 0, stream);
        } else {
            v2_prefill_detail::k_pack_fp8_route<<<J_total, 256, 0, stream>>>(
                v2.qfp8, v2.qsc, v2.routes_local, tx, J_total, J_total, 0, 0);
            e = cudaGetLastError();
        }
        if (!cuda_ok(e, "packed route pack")) return false;
        try {
            ring.allgather(ring.tx_mr(), v2.fp8_full, Mpack, mx ? 2768 : 5328, stream);
            e = cudaGetLastError();
        } catch (const std::exception& ex) {
            fprintf(stderr, "[dsv41-batch] packed fp8 allgather: %s\n", ex.what());
            return false;
        }
        if (!cuda_ok(e, "packed fp8 allgather")) return false;
        pp_mark(l, 2);
        // packed route/plan/shared
        pp_start(l, 3);
        const bool fast_rows = Mpack > 64;
        if (!fast_rows) {
            e = cudaMemsetAsync(v2.counts, 0, (size_t)v2_moe::E * sizeof(int32_t), stream);
            if (!cuda_ok(e, "packed counts memset")) return false;
            v2_prefill_detail::k_unpack_fp8_route<<<Mpack, 256, 0, stream>>>(
                v2.fp8_full, v2.x_fp8, v2.x_scale, Mpack);
            if (!cuda_ok(cudaGetLastError(), "packed unpack_fp8_route")) return false;
        }
        e = cudaMemsetAsync(v2.counts, 0, (size_t)v2_moe::E * sizeof(int32_t), stream);
        if (!cuda_ok(e, "packed counts memset2")) return false;
        const int pblocks_e = (int)(((int64_t)Mpack * v2_moe::K + 255) / 256);
        if (mx) {
            e = v2_moe_fp4::launch_count_experts_compact_fp4(
                v2.fp8_full, v2.routes_full, v2.counts, Mpack, stream);
        } else {
            v2_prefill_detail::k_count_experts_compact<<<pblocks_e, 256, 0, stream>>>(
                v2.fp8_full, v2.routes_full, v2.counts, Mpack);
            e = cudaGetLastError();
        }
        if (!cuda_ok(e, "packed count_experts")) return false;
        v2_prefill_detail::k_prefix_tiles<<<1, 512, 0, stream>>>(
            v2.counts, v2.offsets, v2.cursor, v2.tile_offsets, v2.tiles, v2.nt_dev);
        if (!cuda_ok(cudaGetLastError(), "packed prefix tiles")) return false;
        if (mx) {
            e = v2_moe_fp4::launch_scatter_pairs_compact_fp4(
                v2.routes_full, v2.cursor, v2.tokens, v2.weights, v2.pair, Mpack, stream);
        } else {
            v2_prefill_detail::k_scatter_pairs_compact<<<pblocks_e, 256, 0, stream>>>(
                v2.routes_full, v2.cursor, v2.tokens, v2.weights, v2.pair, Mpack);
            e = cudaGetLastError();
        }
        if (!cuda_ok(e, "packed scatter_pairs")) return false;
        if (!v2.w13_ready[l]) return cuda_ok(cudaErrorInvalidValue, "packed w13_ready");
        if (!use_shared_full) {
            if (fast_rows) {
                e = moe_ws.v2_shared_fp32_rows(v2.fp8_full, 5328, 5120, w.moe, fp8_ws,
                                               v2.shared, Mpack, stream);
            } else {
                e = moe_ws.v2_shared_fp32(v2.x_fp8, v2.x_scale, w.moe, fp8_ws,
                                          v2.shared, Mpack, stream);
            }
            if (!cuda_ok(e, "packed shared fp32")) return false;
        }
        if (mx) {
            e = v2_moe_fp4::launch_v2_tma_w13_fp4_dev(
                v2.w13_fp4[l], v2.fp8_full, v2.fp8_full + 2560, v2.tiles, v2.nt_dev,
                v2.tokens, v2.weights, v2.y, v2.ys, 2768, 2768, w13_blocks, stream);
        } else if (fast_rows) {
            e = v2_moe::launch_v2_tma_w13_dev(
                v2.w13[l], v2.fp8_full, v2.fp8_full + 5120, v2.tiles, v2.nt_dev,
                v2.tokens, v2.weights, v2.y, v2.ys, 5328, 5328, w13_blocks, stream);
        } else {
            e = v2_moe::launch_v2_tma_w13_dev(
                v2.w13[l], v2.x_fp8, v2.x_scale, v2.tiles, v2.nt_dev,
                v2.tokens, v2.weights, v2.y, v2.ys, HIDDEN_DIM, HIDDEN_DIM / 32,
                w13_blocks, stream);
        }
        if (!cuda_ok(e, "packed tma w13")) return false;
        pp_mark(l, 3);
        pp_start(l, 4);
        const int w2_bands = w2_bands_env ? w2_bands_env : (Mpack <= 8192 ? 8 : 4);
        auto* w2mx = mx ? v2_w2fp4maps_for(l, w.moe.routed.w2_weight, Mpack) : nullptr;
        auto* w2 = mx ? nullptr : v2_w2maps_for(l, w.moe.routed.w2_weight, Mpack);
        if (!w2mx && !w2) return cuda_ok(cudaErrorInvalidValue, "packed prepare_w2");
        auto rs = ring.begin_rs(Mpack, w2_bands, stream);
        auto* dst = reinterpret_cast<__nv_bfloat16*>(rs.tx_mr);
        if (mx) {
            e = v2_moe_fp4::launch_v2_directmr_w2_fp4_dev(
                *w2mx, v2.ys, w.moe.routed.w2_scale, v2.tiles, v2.nt_dev, v2.pair, Mpack,
                nullptr, v2.tmp, dst, rs.band_ready, 0, w2_bands, stream,
                rs.ready_value, -1, &rmap, J_total, false);
        } else {
            e = v2_moe::launch_v2_directmr_w2_dev(
                *w2, v2.ys, w.moe.routed.w2_scale, v2.tiles, v2.nt_dev, v2.pair, Mpack,
                use_shared_full ? nullptr : v2.shared, v2.tmp, dst, rs.band_ready, 0,
                w2_bands, stream, rs.ready_value, -1, &rmap, J_total);
        }
        if (!cuda_ok(e, "packed directmr w2")) return false;
        ring.finish_rs(rs, ffn_allred, stream);
        if (!cuda_ok(cudaGetLastError(), "packed finish rs")) return false;
        if (use_shared_full) {
            e = moe_ws.v2_shared_full_bf16(v2.qfp8, v2.qsc, w.moe, fp8_ws,
                                           v2.shared_local, J_total, stream);
            if (!cuda_ok(e, "packed shared full")) return false;
        }
        pp_mark(l, 4);
        pp_start(l, 5);
        // mHC post-FFN expand (with shared expert addend), then rotate pre_mix.
        e = nsa_state.mhc_post_expand(
            ffn_allred, h_buf_b, v2.post_b, v2.comb_b, h_buf_a, J_total, stream,
            use_shared_full ? v2.shared_local : nullptr);
        if (!cuda_ok(e, "packed mhc post ffn")) return false;
        pp_mark(l, 5);
        float* old = current;
        current = ffnpre;
        ffnpre = attpre;
        attpre = old;
    }

    if (packed_prof && rank == 0 && !pp_ev.empty()) {
        pp_start(0, 6);
    }
    anchors.assign(nslots, -1);
    if (!any_last) {
        // Non-final packed chunk wave (e.g. C4 21-layer bounded chunks): sync
        // stream and update per-bank host_seq/pos without sampling or seeding.
        comm.set_prefill_rows(0);
        if (!cuda_ok(cudaStreamSynchronize(stream), "packed chunk sync") || !comm.check_health())
            return false;
        for (int s = 0; s < nslots; ++s) {
            const int bank = cmd.slots[s].bank;
            auto& bc = batch_ctx_[size_t(bank)];
            if (first_chunk[s])
                bc.host_seq.assign(tokens + tok_off[s], tokens + tok_off[s] + L[s]);
            else
                bc.host_seq.insert(bc.host_seq.end(), tokens + tok_off[s], tokens + tok_off[s] + L[s]);
            bc.pos = end_pos[s];
            bc.prompt_len = prompt_len[s];
            bc.prefill_done = false;
            bc.active = true;
            bc.temperature = cmd.slots[s].temperature;
            bc.top_p = (cmd.slots[s].top_p > 0.0f && cmd.slots[s].top_p <= 1.0f) ? cmd.slots[s].top_p : 1.0f;
            bc.top_k = std::max(0, cmd.slots[s].top_k);
            bc.seed = cmd.slots[s].seed;
            bc.starts_in_think = (cmd.slots[s].flags & batch::kPlanFlagStartsInThink) != 0;
            bc.max_think_tokens = cmd.slots[s].reserved;
        }
        return true;
    }
    // ---- Final normalized hidden rows + first anchor token per slot ----
    {
        // One local row per slot, even when every prompt ends on the same rank.
        auto e = packed_anchor::stage(nsa_state, rank, nslots, L, J, h_buf_a,
                                      current, weights.final_norm, x_abs, stream);
        if (!cuda_ok(e, "packed final collapse")) return false;
        try {
            e = comm.allgather_rows(x_abs, packed_anchor::scratch(final_normed),
                                    4 * nslots, HIDDEN_DIM * sizeof(*x_abs), stream);
        } catch (const std::exception& ex) {
            fprintf(stderr, "[dsv41-batch] packed final allgather: %s\n", ex.what());
            return false;
        }
        if (!cuda_ok(e, "packed final allgather") ||
            !cuda_ok(packed_anchor::select(nslots, L, final_normed, stream),
                     "packed anchor select")) return false;
    }
    bool any_noisy_packed = false;
    bool any_filtered_packed = false;
    for (int s = 0; s < nslots; ++s) {
        if (!last_chunk[s]) continue;
        if (cmd.slots[s].temperature > 0.0f) any_noisy_packed = true;
        if (is_filtered_sampling(cmd.slots[s].temperature, cmd.slots[s].top_p, cmd.slots[s].top_k))
            any_filtered_packed = true;
    }
    if (any_filtered_packed) {
        uint64_t p_seeds[batch::kMaxBatch];
        uint32_t p_pos1[batch::kMaxBatch];
        float    p_temps[batch::kMaxBatch];
        float    p_top_ps[batch::kMaxBatch];
        int      p_top_ks[batch::kMaxBatch];
        for (int s = 0; s < nslots; ++s) {
            p_seeds[s]  = cmd.slots[s].seed;
            p_pos1[s]   = uint32_t(end_pos[s]); // (end_pos[s] - 1) + 1
            p_temps[s]  = cmd.slots[s].temperature;
            p_top_ps[s] = (cmd.slots[s].top_p > 0.0f && cmd.slots[s].top_p <= 1.0f) ? cmd.slots[s].top_p : 1.0f;
            p_top_ks[s] = std::max(0, cmd.slots[s].top_k);
        }
        if (!cuda_ok(sample_head_filtered(nslots, p_seeds, p_pos1, p_temps, p_top_ps, p_top_ks),
                     "packed anchor filtered sample"))
            return false;
        for (int s = 0; s < nslots; ++s)
            anchors[s] = last_chunk[s] ? h_global_top1[s].token_id : -1;
    } else if (any_noisy_packed) {
        std::vector<DeviceStepState> steps_host;
        steps_host.resize(size_t(batch_max_));
        std::vector<int32_t> row_slot(size_t(nslots), 0);
        std::vector<int32_t> row_local(size_t(nslots), 0);
        for (int s = 0; s < nslots; ++s) {
            const int bank = cmd.slots[s].bank;
            DeviceStepState& hs = steps_host[size_t(bank)];
            std::memset(&hs, 0, sizeof(hs));
            hs.rows = 1;
            hs.start_pos = end_pos[s] - 1;
            hs.positions[0] = end_pos[s] - 1;
            hs.seed = cmd.slots[s].seed;
            hs.temperature = cmd.slots[s].temperature;
            row_slot[size_t(s)] = bank;
            row_local[size_t(s)] = 0;
        }
        if (!cuda_ok(cudaMemcpyAsync(d_batch_steps_, steps_host.data(),
                                     steps_host.size() * sizeof(DeviceStepState),
                                     cudaMemcpyHostToDevice, stream), "packed noisy steps H2D") ||
            !cuda_ok(cudaMemcpyAsync(d_batch_row_slot_, row_slot.data(),
                                     row_slot.size() * sizeof(int32_t),
                                     cudaMemcpyHostToDevice, stream), "packed noisy slot H2D") ||
            !cuda_ok(cudaMemcpyAsync(d_batch_row_local_, row_local.data(),
                                     row_local.size() * sizeof(int32_t),
                                     cudaMemcpyHostToDevice, stream), "packed noisy local H2D") ||
            !cuda_ok(sample_head_batch(nslots), "packed anchor sample_head_batch") ||
            !cuda_ok(cudaMemcpyAsync(h_global_top1, d_global_top1,
                                     (size_t)nslots * sizeof(Top1Pair),
                                     cudaMemcpyDeviceToHost, stream), "packed noisy anchor D2H") ||
            !cuda_ok(cudaStreamSynchronize(stream), "packed noisy anchor sync"))
            return false;
        for (int s = 0; s < nslots; ++s)
            anchors[s] = last_chunk[s] ? h_global_top1[s].token_id : -1;
    } else if (cfg.head_screen || weights.lm_head_bf16_tp || weights.lm_head_tp.weight) {
        const int head_step = (cfg.head_screen && (l2_head_screen.active() || head_screen.w60_active())) ? 64 : 16;
        for (int off = 0; off < nslots; off += head_step) {
            const int rows = std::min(head_step, nslots - off);
            cudaError_t he;
            if (cfg.head_screen && l2_head_screen.active()) {
                he = l2_head_screen.top1(final_normed + (size_t)off * HIDDEN_DIM,
                                         d_local_top1 + off, rows, stream);
            } else if (cfg.head_screen) {
                he = head_screen.top1(final_normed + (size_t)off * HIDDEN_DIM,
                                      d_local_top1 + off, rows, stream);
            } else if (weights.lm_head_bf16_tp) {
                he = head_top1_bf16(final_normed + (size_t)off * HIDDEN_DIM,
                                    weights.lm_head_bf16_tp, tp_vocab_shard(cfg.tp_size),
                                    logits_scratch, d_local_top1 + off, rows,
                                    vocab_offset, valid_rows_shard, stream);
            } else {
                he = fp8_ws.head_top1(final_normed + (size_t)off * HIDDEN_DIM,
                                      weights.lm_head_tp, logits_scratch,
                                      d_local_top1 + off, rows, vocab_offset,
                                      valid_rows_shard, stream);
            }
            if (!cuda_ok(he, "packed anchor head")) return false;
        }
        cudaError_t e = v2_allmax_top1(d_local_top1, d_global_top1, nslots, stream);
        if (!cuda_ok(e, "packed anchor allmax")) return false;
        e = cudaMemcpyAsync(h_global_top1, d_global_top1,
                            (size_t)nslots * sizeof(Top1Pair),
                            cudaMemcpyDeviceToHost, stream);
        if (!cuda_ok(e, "packed anchor D2H")) return false;
        e = cudaStreamSynchronize(stream);
        if (!cuda_ok(e, "packed anchor sync")) return false;
        for (int s = 0; s < nslots; ++s)
            anchors[s] = last_chunk[s] ? h_global_top1[s].token_id : -1;
    }

    // ---- DSpark MTP ring seeding per slot from layers 37..39 taps ----
    if (dspark_active || dspark16_active_) {
        for (int s = 0; s < nslots; ++s) {
            if (!last_chunk[s] || kept_tail[s] <= 0) continue;
            const int n_pad = (tail_n[s] + 3) & ~3;
            const int lp_slot = n_pad / 4;
            const size_t row_bytes = (size_t)15360 * sizeof(__nv_bfloat16);
            const int need = tail_local_need[s];
            if (need > 0) {
                cudaError_t e = cudaMemcpyAsync(
                    ring.tx_mr(), v2.taps + (size_t)s * kPackedTapStrideLocal * 15360,
                    (size_t)need * row_bytes, cudaMemcpyDeviceToDevice, stream);
                if (!cuda_ok(e, "packed tap copy")) return false;
            }
            if (need < lp_slot) {
                cudaError_t e = cudaMemsetAsync(
                    reinterpret_cast<uint8_t*>(ring.tx_mr()) + (size_t)need * row_bytes,
                    0, (size_t)(lp_slot - need) * row_bytes, stream);
                if (!cuda_ok(e, "packed tap pad")) return false;
            }
            try {
                ring.allgather(ring.tx_mr(), d_tail_taps, n_pad, 15360 * 2, stream);
            } catch (const std::exception& ex) {
                fprintf(stderr, "[dsv41-batch] packed tap allgather: %s\n", ex.what());
                return false;
            }
            const int bank_s = cmd.slots[s].bank;
            const int abs_tail_start = chunk_start[s] + tail_start[s];
            if (dspark_active) {
                nsa_state.select_slot(bank_s);
                cudaError_t e = dspark.seed_rings(
                    d_tail_taps + (size_t)(tail_start[s] - tail_base[s]) * 15360,
                    weights, nsa_state, fp8_ws, abs_tail_start, kept_tail[s], stream);
                if (!cuda_ok(e, "packed dspark seed_rings")) return false;
            }
            if (dspark16_active_) {
                const __nv_bfloat16* taps_s =
                    d_tail_taps + (size_t)(tail_start[s] - tail_base[s]) * 15360;
                if (!dspark16_seed_with_tokens(
                        bank_s, bank_domain_[size_t(bank_s)], taps_s,
                        tokens + tok_off[s] + tail_start[s], abs_tail_start,
                        kept_tail[s], bank_s))
                    return false;
            }
        }
    }
    comm.set_prefill_rows(0);

    // ---- Save warm snapshots + publish per-bank context state ----
    for (int s = 0; s < nslots; ++s) {
        const int bank = cmd.slots[s].bank;
        auto& bc = batch_ctx_[size_t(bank)];
        if (first_chunk[s])
            bc.host_seq.assign(tokens + tok_off[s], tokens + tok_off[s] + L[s]);
        else
            bc.host_seq.insert(bc.host_seq.end(), tokens + tok_off[s], tokens + tok_off[s] + L[s]);
        if (!last_chunk[s]) {
            bc.pos = end_pos[s];
            bc.prompt_len = prompt_len[s];
            bc.prefill_done = false;
            bc.active = true;
            continue;
        }
        batch_sam_commit_bank(bank, bc.host_seq, is_chunk ? "packed_chunk" : "packed");
        bc.pos = end_pos[s];
        bc.anchor_pos = end_pos[s] - 1;
        bc.anchor = anchors[s];
        bc.live_length = end_pos[s];
        bc.prefill_done = true;
        bc.output_count = 0;
        bc.active = true;
        bc.temperature = cmd.slots[s].temperature;
        bc.top_p = (cmd.slots[s].top_p > 0.0f && cmd.slots[s].top_p <= 1.0f) ? cmd.slots[s].top_p : 1.0f;
        bc.top_k = std::max(0, cmd.slots[s].top_k);
        bc.seed = cmd.slots[s].seed;
        bc.prompt_len = end_pos[s];
        bc.starts_in_think = (cmd.slots[s].flags & batch::kPlanFlagStartsInThink) != 0;
        bc.max_think_tokens = cmd.slots[s].reserved;
        bc.think_st.reset(bc.starts_in_think);
        if ((cmd.slots[s].flags & batch::kPlanFlagPrefixCache) &&
            end_pos[s] >= prefix::minimum && int(bc.host_seq.size()) == end_pos[s]) {
            nsa_state.select_slot(bank);
            auto& snap = batch_warm_snap_[bank];
            if (!snap.data && !alloc_dev(&snap.data, PrefixSnapshot::bytes,
                                         "packed warm snapshot")) return false;
            if (!snap.transfer(nsa_state, final_normed + (size_t)s * HIDDEN_DIM,
                               true, stream)) return false;
            snap.length = end_pos[s];
            batch_warm_tokens_[bank] = bc.host_seq;
            batch_warm_salt_[bank].clear();
            batch_warm_valid_[bank] = true;
        }
    }
    if (packed_prof && rank == 0 && !pp_ev.empty()) {
        pp_mark(0, 6);
        cudaStreamSynchronize(stream);
        for (int l = 0; l < layers_run; ++l)
            for (int ph = 0; ph < 6; ++ph) {
                float ms = 0.f;
                if (cudaEventElapsedTime(&ms, pp_ev[(size_t(l) * kPP + ph) * 2],
                                         pp_ev[(size_t(l) * kPP + ph) * 2 + 1]) == cudaSuccess)
                    pp_sum[ph] += ms;
            }
        {
            float ms = 0.f;
            if (cudaEventElapsedTime(&ms, pp_ev[6 * 2], pp_ev[6 * 2 + 1]) == cudaSuccess)
                pp_sum[6] = ms;
        }
        fprintf(stderr, "[PACKED_PREFILL_PROF] pre=%.2f attn_slots=%.2f route=%.2f tma_w13=%.2f w2rs=%.2f post=%.2f tail=%.2f total=%.2f ms\n",
                pp_sum[0], pp_sum[1], pp_sum[2], pp_sum[3], pp_sum[4], pp_sum[5], pp_sum[6],
                pp_sum[0] + pp_sum[1] + pp_sum[2] + pp_sum[3] + pp_sum[4] + pp_sum[5] + pp_sum[6]);
        for (auto& ev : pp_ev) cudaEventDestroy(ev);
    }
    if (pa_subprof && rank == 0 && !pa_ev.empty()) {
        cudaStreamSynchronize(stream);
        for (int l = 0; l < layers_run; ++l)
            for (int ph = 0; ph < 7; ++ph) {
                float ms = 0.f;
                if (cudaEventElapsedTime(&ms, pa_ev[(size_t(l) * kPA + ph) * 2],
                                         pa_ev[(size_t(l) * kPA + ph) * 2 + 1]) == cudaSuccess)
                    pa_sum[ph] += ms;
            }
        fprintf(stderr, "[PACKED_ATTN_SUBPROF nslots=%d J=%d] dense=%.2f wq_b=%.2f kv_ag=%.2f comp_ag=%.2f slots_st_sp=%.2f out=%.2f mhc_post=%.2f sum=%.2f ms\n",
                nslots, J_total, pa_sum[0], pa_sum[1], pa_sum[2], pa_sum[3], pa_sum[4], pa_sum[5], pa_sum[6],
                pa_sum[0]+pa_sum[1]+pa_sum[2]+pa_sum[3]+pa_sum[4]+pa_sum[5]+pa_sum[6]);
        for (auto& ev : pa_ev) cudaEventDestroy(ev);
    }
    return true;
}

// ---------------------------------------------------------------------------
// FIX A: exclusive single-stream path (T > 0, echo_logprobs, warm replay).
// Runs the existing, fully featured generate() in lockstep across Ranks 0..3
// after the scheduler has drained all batch slots to zero.
// ---------------------------------------------------------------------------
struct BatchExclusiveAdapter {
    Impl* im = nullptr;
    batch::Request* req = nullptr;
    static bool cancelled(void* u) {
        auto* a = static_cast<BatchExclusiveAdapter*>(u);
        if (!a || !a->im || !a->req) return true;
        if (a->im->batch_stop_ && a->im->batch_stop_->load(std::memory_order_acquire))
            return true;
        return a->req->cancelled();
    }
    static void on_token(int32_t tok, void* u) {
        auto* a = static_cast<BatchExclusiveAdapter*>(u);
        if (!a || !a->req) return;
        a->req->push_token(tok, int64_t(now_ms()));
        a->req->output_count++;
        a->req->metrics.output_tokens = a->req->output_count;
    }
    static void on_tokens_batch(const int32_t* toks, int n, void* u) {
        auto* a = static_cast<BatchExclusiveAdapter*>(u);
        if (!a || !a->req || !toks || n <= 0) return;
        a->req->push_tokens_batch(toks, n, int64_t(now_ms()));
        a->req->output_count += n;
        a->req->metrics.output_tokens = a->req->output_count;
    }
};

// Wave 50 + Wave 73-r27 state accessors (keeps struct Engine::Impl unchanged!).
static std::vector<std::array<int32_t, batch::kMaxDraftPerSlot>>& batch_draft_top2_buf() {
    static std::vector<std::array<int32_t, batch::kMaxDraftPerSlot>> buf;
    return buf;
}
struct BatchTreeAuxBuf {
    std::vector<int32_t> top3;
    std::vector<float>   top3_gap;
    std::vector<std::array<int32_t, batch::kMaxDraftPerSlot>> fork_tok;
    std::vector<std::array<float,   batch::kMaxDraftPerSlot>> fork_gap;
    void reset(int n) {
        top3.assign(size_t(n), -1);
        top3_gap.assign(size_t(n), 10.f);
        fork_tok.assign(size_t(n), {});
        for (auto& a : fork_tok) a.fill(-1);
        fork_gap.assign(size_t(n), {});
        for (auto& a : fork_gap) a.fill(0.f);
    }
    void ensure_size(int n) {
        if (int(top3.size()) < n) top3.resize(size_t(n), -1);
        if (int(top3_gap.size()) < n) top3_gap.resize(size_t(n), 10.f);
        if (int(fork_tok.size()) < n) {
            const size_t old = fork_tok.size();
            fork_tok.resize(size_t(n));
            for (size_t i = old; i < fork_tok.size(); ++i) fork_tok[i].fill(-1);
        }
        if (int(fork_gap.size()) < n) {
            const size_t old = fork_gap.size();
            fork_gap.resize(size_t(n));
            for (size_t i = old; i < fork_gap.size(); ++i) fork_gap[i].fill(0.f);
        }
    }
};
static BatchTreeAuxBuf& batch_draft_tree_aux_buf() {
    static BatchTreeAuxBuf buf;
    return buf;
}
static inline bool w73_batch_tree_fork_on() {
    static const bool on = []() {
        const char* v = std::getenv("DSV41_W73_BATCH_TREE_FORK");
        return v && *v && std::atoi(v) != 0;
    }();
    return on;
}
static inline bool w73_batch_prompt_sam_on() {
    static const bool on = []() {
        const char* v = std::getenv("DSV41_W73_BATCH_PROMPT_SAM");
        return v && *v && std::atoi(v) != 0;
    }();
    return on;
}
static batch::SharedSuffixPool& batch_shared_sam() {
    static batch::SharedSuffixPool pool;
    return pool;
}
struct BatchPreDraftState {
    bool valid = false;
    int n_slots = 0;
    int rows_mtp = 0;
    int32_t banks[batch::kMaxBatch] = {};
    int32_t anchors[batch::kMaxBatch] = {};
    int32_t pos[batch::kMaxBatch] = {};
    uint64_t seeds[batch::kMaxBatch] = {};
    float temps[batch::kMaxBatch] = {};
    float top_ps[batch::kMaxBatch] = {};
    int32_t top_ks[batch::kMaxBatch] = {};
};
static BatchPreDraftState& batch_pre_draft() {
    static BatchPreDraftState st;
    return st;
}
struct BatchSeedOvState {
    bool init_tried = false;
    bool ready = false;
    cudaEvent_t ev_taps = nullptr;
    cudaEvent_t ev_done = nullptr;
};
static BatchSeedOvState& batch_seed_ov() {
    static BatchSeedOvState st;
    return st;
}
static bool batch_trees_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("DSV41_BATCH_TREES");
        return !(v && *v && std::atoi(v) == 0);
    }();
    return on;
}
static bool batch_shared_sam_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("DSV41_BATCH_SHARED_SAM");
        return !(v && *v && std::atoi(v) == 0);
    }();
    return on;
}
static bool batch_seed_overlap_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("DSV41_SEED_OVERLAP");
        return !(v && *v && std::atoi(v) == 0);
    }();
    return on;
}
static bool batch_fuse_tcp_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("DSV41_BATCH_FUSE_TCP");
        return v && *v && std::atoi(v) != 0;
    }();
    return on;
}
static bool w70_vec_packed_attn_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("DSV41_W70_VEC_PACKED_ATTN");
        return !(v && *v && std::atoi(v) == 0);
    }();
    return on;
}
static bool w70_c4_packed_chunk_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("DSV41_W70_C4_PACKED_CHUNK");
        return !(v && *v && std::atoi(v) == 0);
    }();
    return on;
}
static bool w70_selective_seed_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("DSV41_W70_SELECTIVE_SEED");
        return !(v && *v && std::atoi(v) == 0);
    }();
    return on;
}
// Wave 73-r19 (Cut C): overlap 41.8 MB FP4 main_proj + 3x wkv seed_scratch behind
// Layer 39 + lm_head even when W70_SELECTIVE_SEED=1 (opt-in, default 0).
static bool w73_seed_ov_fp4_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("DSV41_W73_SEED_OV_FP4");
        return v && *v && std::atoi(v) != 0;
    }();
    return on;
}
static bool w70_smart_coalesce_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("DSV41_W70_SMART_COALESCE");
        return !(v && *v && std::atoi(v) == 0);
    }();
    return on;
}
static bool w70_think_cache_fix_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("DSV41_W70_THINK_CACHE_FIX");
        return !(v && *v && std::atoi(v) == 0);
    }();
    return on;
}

GenerationParams batch_make_gp(const batch::Request& req, bool prefix_cache) const {
    GenerationParams gp;
    gp.max_tokens = req.cfg.max_tokens;
    gp.temperature = req.cfg.temperature;
    gp.top_p = req.cfg.top_p;
    gp.top_k = req.cfg.top_k;
    gp.seed = req.cfg.seed;
    gp.fork_depth = req.cfg.fork_depth;
    gp.verify_cut = req.cfg.verify_cut;
    gp.draft_svd = req.cfg.draft_svd;
    gp.use_dspark = req.cfg.use_dspark;
    gp.use_dual_sam = req.cfg.use_dual_sam;
    gp.adaptive_draft = req.cfg.adaptive_draft;
    gp.confidence_threshold = req.cfg.confidence_threshold;
    gp.min_draft = req.cfg.min_draft;
    gp.max_draft = req.cfg.max_draft;
    gp.eos_token_id = req.cfg.eos_token_id;
    gp.ignore_eos = req.cfg.ignore_eos;
    gp.prefix_cache = prefix_cache;
    gp.cache_salt = req.cfg.cache_salt;
    gp.echo_logprobs = req.cfg.echo_logprobs;
    gp.chat_top_logprobs = req.cfg.chat_top_logprobs;
    gp.starts_in_think = req.cfg.starts_in_think;
    gp.max_think_tokens = req.cfg.max_think_tokens;
    return gp;
}

// Exact prompt snapshot hit already stored in the persistent prefix pool.
bool batch_prefix_request_hit(const batch::Request& req) {
    if (!cache_enabled || !req.cfg.prefix_cache || cfg.tp_rank != 0) return false;
    const int P = int(req.prompt_ids.size());
    if (P < prefix::minimum || P > cfg.max_seq_len) return false;
    auto ends = prefix::segments(req.prompt_ids, cache_enabled);
    for (int i = 0; i < num_persistent_slots_; ++i) {
        auto& pm = pool_.mutable_slot(i);
        pm.earlier_len = slots_[size_t(i)].earlier_snapshot.length;
        pm.prompt_len = slots_[size_t(i)].prompt_snapshot.length;
        if (pm.has_live_snapshot) pm.live_len = slots_[size_t(i)].saved_live_len;
    }
    auto res = pool_.find(req.prompt_ids, ends, req.cfg.cache_salt,
                          active_slot_, live_length);
    if (!res.hit || res.keep != P || res.source != int(prefix_pool::Prompt)) return false;
    return res.slot >= 0 && res.slot < int(slots_.size()) &&
           slots_[size_t(res.slot)].prompt_snapshot.data != nullptr &&
           slots_[size_t(res.slot)].prompt_snapshot.length == P;
}

void batch_run_exclusive(const batch::RequestPtr& req, int64_t /*t_ms*/) {
    if (!req) return;
    if (batch_bound_bank_ >= 0) batch_unbind_bank(batch_bound_bank_);
    // The exclusive single-stream path always uses Bank 0 (full 1M-capable).
    nsa_state.select_slot(0);
    engram.select_slot(0);
    active_slot_ = -1;
    live_length = 0;
    host_seq.clear();
    anchor_token = -1;
    const bool warm_hit = batch_prefix_request_hit(*req);
    const int P = int(req->prompt_ids.size());
    const bool think_fix = w70_think_cache_fix_enabled();
    bool preserve_b0_warm = false;
    if (think_fix) {
        if (warm_hit) {
            preserve_b0_warm = true;
        } else if (batch_warm_valid_[0] && batch_warm_salt_[0] == req->cfg.cache_salt &&
                   batch_warm_snap_[0].data) {
            const int Pw = int(batch_warm_tokens_[0].size());
            if (Pw == batch_warm_snap_[0].length && Pw - 1 >= prefix::minimum && Pw - 1 <= P &&
                std::equal(batch_warm_tokens_[0].begin(),
                           batch_warm_tokens_[0].begin() + (Pw - 1),
                           req->prompt_ids.begin())) {
                preserve_b0_warm = true;
            }
        }
    }
    if (!preserve_b0_warm) {
        batch_warm_valid_[0] = false;
        batch_warm_tokens_[0].clear();
        batch_warm_salt_[0].clear();
    }
    batch_live_valid_[0] = false;
    batch_live_tokens_[0].clear();
    batch_live_salt_[0].clear();

    GenerationParams gp = batch_make_gp(*req, warm_hit);
    excl_save_warm_b0_req_ = think_fix
        ? (req->cfg.prefix_cache && !req->cfg.echo_logprobs && P >= prefix::minimum)
        : (!warm_hit && req->cfg.prefix_cache && !req->cfg.echo_logprobs &&
           req->cfg.temperature == 0.0f && req->cfg.chat_top_logprobs >= 0 &&
           P >= prefix::minimum);
    req->prompt_logprobs.clear();
    if (req->cfg.echo_logprobs) gp.out_logprobs = &req->prompt_logprobs;
    req->first_logprobs = FirstTokenLogprobs{};
    if (req->cfg.chat_top_logprobs >= 0) gp.out_first_logprobs = &req->first_logprobs;

    BatchExclusiveAdapter adapter;
    adapter.im = this;
    adapter.req = req.get();
    gp.cancelled = &BatchExclusiveAdapter::cancelled;

    GenerationMetrics gm;
    const double t0 = now_ms();
    if (!owner) {
        req->finish("error", true, int64_t(now_ms()));
        return;
    }
    const bool ok = owner->generate(req->prompt_ids, gp, nullptr, &gm,
                                    &BatchExclusiveAdapter::on_token, &adapter);
    excl_save_warm_b0_req_ = false;
    if (ok && batch_warm_valid_[0]) batch_warm_salt_[0] = req->cfg.cache_salt;
    // Do not record the finished chat for reuse here. Only rank 0 could: the others get no
    // bank number with a solo request, so they would refuse the follow-up and stop.
    // The prompt snapshot saved on every rank still gives the follow-up its reuse.
    const double elapsed = now_ms() - t0;

    req->metrics.prompt_tokens = gm.prompt_tokens ? gm.prompt_tokens : P;
    req->metrics.output_tokens = req->output_count;
    req->metrics.decode_rounds = gm.decode_rounds;
    req->metrics.drafted_tokens = gm.drafted_tokens;
    req->metrics.accepted_tokens = gm.accepted_tokens;
    req->metrics.sam_hits = gm.sam_hits;
    req->metrics.prefill_ms = gm.prefill_ms;
    req->metrics.decode_ms = gm.decode_ms;
    req->metrics.draft_ms = gm.draft_ms;
    req->metrics.verify_ms = gm.verify_ms;
    req->metrics.cache_prepare_ms = gm.cache_prepare_ms;
    req->metrics.prefix_cached_tokens = gm.prefix_cached_tokens;
    (void)elapsed;
    if (req->cancelled()) {
        req->finish("cancel", false, int64_t(now_ms()));
    } else if (!ok) {
        req->finish("error", true, int64_t(now_ms()));
    } else {
        const bool length_stop = req->cfg.max_tokens > 0 &&
                                 req->output_count >= req->cfg.max_tokens;
        req->finish(length_stop ? "length" : "stop", false, int64_t(now_ms()));
    }
}

// Wave 62: record a retired bank's exact live committed prefix on Rank 0 so
// growing multi-turn requests reuse KV + Engram state with zero re-prefill.
void batch_record_live_bank(int bank, const batch::Request& req) {
    if (cfg.tp_rank != 0 || bank < 0 || bank >= batch_max_ || bank >= batch::kMaxBatch)
        return;
    const auto& seq = batch_ctx_[size_t(bank)].host_seq;
    if (req.cfg.prefix_cache && (req.cfg.use_dspark || !dspark_active) &&
        int(seq.size()) >= prefix::minimum) {
        batch_live_tokens_[bank] = seq;
        batch_live_salt_[bank] = req.cfg.cache_salt;
        batch_live_valid_[bank] = true;
    } else {
        batch_live_valid_[bank] = false;
        batch_live_tokens_[bank].clear();
        batch_live_salt_[bank].clear();
    }
}

// Wave 62: find the inactive bank with the longest exact partial prefix match
// (< prompt_len, >= prefix::minimum) across end-of-turn live state and saved
// end-of-prompt snapshots.
int batch_find_prefix_bank(const batch::Request& req,
                           const batch::BatchScheduler& sched,
                           int& out_keep, int& out_source) const {
    out_keep = 0;
    out_source = int(prefix::cold);
    if (cfg.tp_rank != 0 || !req.cfg.prefix_cache) return -1;
    const int P = int(req.prompt_ids.size());
    if (P <= prefix::minimum || P > cfg.max_seq_len) return -1;
    const int need = P + req.cfg.max_tokens;
    int best_bank = -1;
    int best_keep = 0;
    int best_src = int(prefix::cold);
    for (int b = 0; b < batch_max_ && b < batch::kMaxBatch; ++b) {
        if (sched.slot(b).active) continue;
        if (need > sched.bank_cap(b)) continue;
        if (batch_live_valid_[b] && batch_live_salt_[b] == req.cfg.cache_salt) {
            const int L = int(batch_live_tokens_[b].size());
            if (L >= prefix::minimum && L < P && L > best_keep &&
                std::equal(batch_live_tokens_[b].begin(), batch_live_tokens_[b].end(),
                           req.prompt_ids.begin())) {
                best_bank = b;
                best_keep = L;
                best_src = int(prefix::live);
            } else if (w70_think_cache_fix_enabled() &&
                       L - 1 >= prefix::minimum && L - 1 < P && L - 1 > best_keep &&
                       std::equal(batch_live_tokens_[b].begin(),
                                  batch_live_tokens_[b].begin() + (L - 1),
                                  req.prompt_ids.begin())) {
                // Wave 70: exact 1-token live rollback (<think> <-> </think> toggle).
                best_bank = b;
                best_keep = L - 1;
                best_src = int(prefix::live);
            }
        }
        if (batch_warm_valid_[b] && batch_warm_salt_[b] == req.cfg.cache_salt &&
            batch_warm_snap_[b].data) {
            const int Pw = int(batch_warm_tokens_[b].size());
            if (Pw == batch_warm_snap_[b].length) {
                if (Pw >= prefix::minimum && Pw < P && Pw > best_keep &&
                    std::equal(batch_warm_tokens_[b].begin(), batch_warm_tokens_[b].end(),
                               req.prompt_ids.begin())) {
                    best_bank = b;
                    best_keep = Pw;
                    best_src = int(prefix::prompt);
                } else if (Pw - 1 >= prefix::minimum && Pw - 1 < P && Pw - 1 > best_keep &&
                           std::equal(batch_warm_tokens_[b].begin(),
                                      batch_warm_tokens_[b].begin() + (Pw - 1),
                                      req.prompt_ids.begin())) {
                    // Wave 62: exact 1-token chat rollback (drops trailing <think>
                    // between Turn 1 and Turn 2 while reusing rings[0..Pw-2] + slot-1 tail).
                    best_bank = b;
                    best_keep = Pw - 1;
                    best_src = int(prefix::prompt);
                }
            }
        }
    }
    if (best_bank >= 0) {
        out_keep = best_keep;
        out_source = best_src;
    }
    return best_bank;
}

// FIX C + Wave 62: warm batch replay — exact prompt match against a bank's
// end-of-prompt live snapshot (rings + tails + last normed hidden row).
// Supports both T=0 and T>0 (batch_warm_restore_local re-evaluates the anchor
// with the incoming temperature and seed).
int batch_find_warm_bank(const batch::Request& req) const {
    if (cfg.tp_rank != 0 || !req.cfg.prefix_cache)
        return -1;
    const int P = int(req.prompt_ids.size());
    if (P < prefix::minimum || P > cfg.max_seq_len) return -1;
    for (int b = 0; b < batch_max_ && b < batch::kMaxBatch; ++b) {
        if (!batch_warm_valid_[b]) continue;
        if (batch_warm_salt_[b] != req.cfg.cache_salt) continue;
        if (int(batch_warm_tokens_[b].size()) != P) continue;
        if (batch_warm_snap_[b].length != P) continue;
        bool eq = true;
        for (int i = 0; i < P; ++i)
            if (batch_warm_tokens_[b][size_t(i)] != req.prompt_ids[size_t(i)]) { eq = false; break; }
        if (!eq) continue;
        return b;
    }
    return -1;
}

// Local restore + anchor evaluation, executed identically on every TP rank.
bool batch_warm_restore_local(const batch::BatchSlotPlan& p, int32_t* out_anchor,
                              int max_think_tokens = 0) {
    const int bank = p.bank;
    if (bank < 0 || bank >= batch_max_ || bank >= batch::kMaxBatch) return false;
    if (!batch_warm_valid_[bank] || !batch_warm_snap_[bank].data ||
        batch_warm_snap_[bank].length != p.pos) return false;
    if (batch_bound_bank_ >= 0) batch_unbind_bank(batch_bound_bank_);
    nsa_state.select_slot(bank);
    engram.select_slot(bank);
    host_seq = batch_warm_tokens_[bank];
    live_length = 0;
    temperature = p.temperature;
    top_p_ = (p.top_p > 0.0f && p.top_p <= 1.0f) ? p.top_p : 1.0f;
    top_k_ = std::max(0, p.top_k);
    seed = p.seed;
    anchor_token = -1;
    if (dspark16_active_) {
        if (!dspark16_reset_for_request(bank, stream)) return false;
        dspark16_router_observe(bank, host_seq.data(), (int)host_seq.size());
    }
    if (!batch_warm_snap_[bank].transfer(nsa_state, final_normed, false, stream))
        return false;
    chat_top_lp_k_ = (p.reserved > 0) ? std::min(20, p.reserved - 1) : -1;
    first_lp_host_ = FirstTokenLogprobs{};
    if (!evaluate_anchor(p.pos)) return false;
    auto& bc = batch_ctx_[size_t(bank)];
    bc.temperature = p.temperature;
    bc.top_p = top_p_;
    bc.top_k = top_k_;
    bc.seed = p.seed;
    bc.host_seq = batch_warm_tokens_[bank];
    // The bank is back at the end of its prompt, so the longer chat recorded for it is gone.
    batch_live_valid_[bank] = false;
    batch_live_tokens_[bank].clear();
    batch_live_salt_[bank].clear();
    batch_sam_reset_bank(bank);
    batch_sam_commit_bank(bank, bc.host_seq);
    bc.prompt_len = p.pos;
    bc.starts_in_think = (p.flags & batch::kPlanFlagStartsInThink) != 0;
    bc.max_think_tokens = std::max(0, max_think_tokens);
    bc.think_st.reset(bc.starts_in_think);
    bc.pos = p.pos;
    bc.anchor_pos = p.pos - 1;
    bc.anchor = anchor_token;
    bc.live_length = 0;
    bc.active = true;
    if (out_anchor) *out_anchor = anchor_token;
    return true;
}

void batch_run_warm_replay(const batch::RequestPtr& req, int bank, int64_t /*t_ms*/) {
    if (!req || bank < 0 || bank >= batch_max_) {
        if (req) req->finish("error", true, int64_t(now_ms()));
        return;
    }
    const int P = int(req->prompt_ids.size());
    const double t_prefill = now_ms();
    batch::BatchStepCmd wcmd{};
    wcmd.magic = batch::kBatchCmdMagic;
    wcmd.op = batch::kBatchOpWarm;
    wcmd.n_slots = 1;
    wcmd.total_rows = 0;
    wcmd.slots[0].active = 1;
    wcmd.slots[0].bank = bank;
    wcmd.slots[0].pos = P;
    wcmd.slots[0].temperature = req->cfg.temperature;
    wcmd.slots[0].top_p = req->cfg.top_p;
    wcmd.slots[0].top_k = req->cfg.top_k;
    wcmd.slots[0].seed = req->cfg.seed;
    wcmd.slots[0].flags = req->cfg.starts_in_think ? batch::kPlanFlagStartsInThink : 0;
    wcmd.slots[0].reserved = (req->cfg.chat_top_logprobs >= 0)
        ? (std::min(20, req->cfg.chat_top_logprobs) + 1) : 0;
    wcmd.pad[0] = std::max(0, req->cfg.max_think_tokens);
    batch::finalize_batch_cmd(wcmd);
    if (!comm.broadcast_batch_cmd(&wcmd)) {
        req->finish("error", true, int64_t(now_ms()));
        return;
    }
    int32_t anchor = -1;
    if (!batch_warm_restore_local(wcmd.slots[0], &anchor, wcmd.pad[0])) {
        req->finish("error", true, int64_t(now_ms()));
        return;
    }
    req->first_logprobs = FirstTokenLogprobs{};
    if (req->cfg.chat_top_logprobs >= 0) req->first_logprobs = first_lp_host_;
    const double t_after_prefill = now_ms();
    req->metrics.prompt_tokens = P;
    req->metrics.prefix_cached_tokens = P;
    req->metrics.prefill_ms = t_after_prefill - t_prefill;
    auto finish_reason_now = [&]() -> const char* {
        if (req->cfg.max_tokens > 0 && req->output_count >= req->cfg.max_tokens)
            return "length";
        return "stop";
    };
    if (req->cfg.max_tokens <= 0) {
        req->finish("stop", false, int64_t(now_ms()));
        return;
    }
    if (!req->cfg.ignore_eos && anchor == req->cfg.eos_token_id) {
        req->finish("stop", false, int64_t(now_ms()));
        return;
    }
    req->push_token(anchor, int64_t(now_ms()));
    req->output_count = 1;
    req->metrics.output_tokens = 1;
    if (req->cfg.max_tokens <= 1) {
        req->finish(finish_reason_now(), false, int64_t(now_ms()));
        return;
    }

    // Continue decoding from the restored bank via the shared op=3 decode
    // path (all ranks bind the same bank and skip the pre-emitted anchor).
    GenerationParams gp = batch_make_gp(*req, false);
    // Wave 50 Diff 1B: preserve req->cfg.fork_depth (gcmd.tokens[6] already
    // forwards gp.fork_depth identically to all ranks!). Env
    // DSV41_WARM_FORK_DEPTH=0 restores legacy pin for A/B.
    static const int warm_fd_override = [] {
        const char* e = std::getenv("DSV41_WARM_FORK_DEPTH");
        return (e && *e) ? std::atoi(e) : -1;
    }();
    if (warm_fd_override >= 0) gp.fork_depth = warm_fd_override;
    gp.anchor_already_emitted = true;
    auto& bc = batch_ctx_[size_t(bank)];
    bc.temperature = req->cfg.temperature;
    bc.top_p = req->cfg.top_p;
    bc.top_k = req->cfg.top_k;
    bc.seed = req->cfg.seed;
    bc.host_seq = batch_warm_tokens_[bank];
    bc.pos = P;
    bc.anchor = anchor;
    bc.anchor_pos = P - 1;
    bc.live_length = 0;

    StepControlCmd gcmd{};
    gcmd.op = 3;
    gcmd.start_pos = P - 1;
    gcmd.rows = gp.max_tokens;
    gcmd.flags = (gp.use_dspark ? 1 : 0) | (gp.use_dual_sam ? 2 : 0) |
                 (gp.ignore_eos ? 4 : 0) | (gp.adaptive_draft ? 8 : 0) | 64 |
                 (gp.starts_in_think ? 128 : 0);
    gcmd.tokens[0] = anchor;
    gcmd.tokens[1] = P - 1;
    gcmd.tokens[2] = gp.min_draft;
    gcmd.tokens[3] = gp.max_draft;
    float th = gp.confidence_threshold;
    std::memcpy(&gcmd.tokens[4], &th, sizeof(th));
    gcmd.tokens[5] = gp.eos_token_id;
    gcmd.tokens[6] = gp.fork_depth;
    gcmd.tokens[7] = gp.verify_cut ? 1 : 0;
    gcmd.tokens[8] = gp.draft_svd ? 1 : 0;
    gcmd.tokens[9] = bank + 1;
    gcmd.tokens[10] = gp.max_think_tokens;
    if (!comm.broadcast_cmd(&gcmd)) {
        req->finish("error", true, int64_t(now_ms()));
        return;
    }
    batch_bind_bank(bank);
    BatchExclusiveAdapter adapter;
    adapter.im = this;
    adapter.req = req.get();
    gp.cancelled = &BatchExclusiveAdapter::cancelled;
    GenerationMetrics gm;
    const double t0 = now_ms();
    const bool ok = decode_loop(gp, anchor, P - 1, nullptr, &gm,
                                &BatchExclusiveAdapter::on_token, &adapter, false,
                                &BatchExclusiveAdapter::on_tokens_batch);
    batch_unbind_bank(bank);
    req->metrics.decode_rounds = gm.decode_rounds;
    req->metrics.drafted_tokens = gm.drafted_tokens;
    req->metrics.accepted_tokens = gm.accepted_tokens;
    req->metrics.sam_hits = gm.sam_hits;
    req->metrics.verify_ms = gm.verify_ms;
    req->metrics.draft_ms = gm.draft_ms;
    req->metrics.decode_ms = now_ms() - t0;
    req->metrics.output_tokens = req->output_count;
    // bank state advanced beyond P, but the saved snapshot at P remains
    // valid because compressed KV/index banks are append-only below P.
    bc.active = false;
    if (req->cancelled()) {
        batch_record_live_bank(bank, *req);
        req->finish("cancel", false, int64_t(now_ms()));
    } else if (!ok) {
        batch_live_valid_[bank] = false;
        batch_live_tokens_[bank].clear();
        batch_live_salt_[bank].clear();
        req->finish("error", true, int64_t(now_ms()));
    } else {
        batch_record_live_bank(bank, *req);
        req->finish(finish_reason_now(), false, int64_t(now_ms()));
    }
}

// ---------------------------------------------------------------------------
// Interrupt callback + single-stream token callback for the B=1 fast path.
// ---------------------------------------------------------------------------
bool batch_interrupt_cb(void* user) {
    auto* c = static_cast<BatchInterruptCtx*>(user);
    if (!c || !c->im) return true;
    Impl* im = c->im;
    if (im->batch_stop_ && im->batch_stop_->load(std::memory_order_acquire)) {
        im->batch_pause_reason_ = 3;
        return true;
    }
    if (im->batch_queue_ && im->batch_queue_->has_pending()) {
        im->batch_pause_reason_ = 1;
        return true;
    }
    if (int(c->bank) >= 0 && int(c->bank) < im->batch_max_) {
        auto& bc = im->batch_ctx_[size_t(c->bank)];
        if (bc.request && bc.request->cancelled()) {
            im->batch_pause_reason_ = 2;
            return true;
        }
    }
    return false;
}

void batch_single_token_cb(int32_t tok, void* user) {
    auto* c = static_cast<BatchSingleTokenCtx*>(user);
    if (!c || !c->im) return;
    Impl* im = c->im;
    auto& bc = im->batch_ctx_[size_t(c->bank)];
    if (c->skip_first) {
        c->skip_first = false;
        return;
    }
    if (!bc.request) return;
    if (bc.request->output_count >= bc.request->cfg.max_tokens) return;
    bc.request->push_token(tok, int64_t(now_ms()));
    bc.request->output_count++;
    bc.output_count = bc.request->output_count;
    bc.request->metrics.output_tokens = bc.request->output_count;
}

// Wave 50: flush a whole accepted round in ONE mutex/futex operation.
void batch_single_tokens_cb(const int32_t* toks, int n, void* user) {
    auto* c = static_cast<BatchSingleTokenCtx*>(user);
    if (!c || !c->im || !toks || n <= 0) return;
    Impl* im = c->im;
    auto& bc = im->batch_ctx_[size_t(c->bank)];
    if (!bc.request) return;
    int off = 0;
    if (c->skip_first) { c->skip_first = false; off = 1; }
    const int take = std::min(n - off, bc.request->cfg.max_tokens - bc.request->output_count);
    if (take <= 0) return;
    bc.request->push_tokens_batch(toks + off, take, int64_t(now_ms()));
    bc.request->output_count += take;
    bc.output_count = bc.request->output_count;
    bc.request->metrics.output_tokens = bc.request->output_count;
}

// ---------------------------------------------------------------------------
// Rank-0 single-stream fast-path burst (untouched decode_loop + CUDA graphs).
// Runs one decode_loop call; the interruptible op=4 check pauses at the first
// complete round when a new request arrives or the server stops.
// ---------------------------------------------------------------------------
bool batch_run_single_stream_round(int bank, batch::BatchScheduler& sched,
                                   uint32_t epoch, int64_t /*t_ms*/,
                                   std::atomic<bool>* stop_flag) {
    batch_stop_ = stop_flag;
    auto& s = sched.slot(bank);
    if (!s.active || !s.req) return true;
    batch::Request& req = *s.req;
    auto& c = batch_ctx_[size_t(bank)];

    // Synchronise engine bank context from scheduler state before decoding.
    (void)epoch;
    c.request = s.req;
    c.req_id = req.id;
    c.temperature = req.cfg.temperature;
    c.top_p = req.cfg.top_p;
    c.top_k = req.cfg.top_k;
    c.seed = req.cfg.seed;
    c.pos = s.pos;
    c.anchor = s.anchor;
    c.anchor_pos = s.anchor_pos;
    c.output_count = req.output_count;

    // Wave 35 (BUG 3) + Wave 64 (Issue #5): skip decode_loop's row-0 anchor
    // emit iff the current anchor was already streamed (prefill completion or
    // bonus_token from a B>=2 batch round). Using !c.first_decode_done missed
    // B=1 -> pause -> B>=2 -> B=1 and emitted the bonus anchor twice!
    const bool skip_first = s.anchor_emitted;
    const int remaining = req.cfg.max_tokens - req.output_count;
    if (remaining <= 0) {
        const char* reason = (req.output_count >= req.cfg.max_tokens) ? "length" : "stop";
        req.finish_reason = reason;
        req.metrics.output_tokens = req.output_count;
        req.finish(reason, false, int64_t(now_ms()));
        sched.release_bank(bank);
        c.active = false;
        c.request.reset();
        return true;
    }
    const int budget = batch::single_stream_budget(req.cfg.max_tokens,
                                                   req.output_count, skip_first);

    GenerationParams gp;
    gp.max_tokens = budget;
    gp.temperature = req.cfg.temperature;
    gp.top_p = req.cfg.top_p;
    gp.top_k = req.cfg.top_k;
    gp.seed = req.cfg.seed;
    gp.fork_depth = req.cfg.fork_depth;
    gp.verify_cut = req.cfg.verify_cut;
    gp.draft_svd = req.cfg.draft_svd;
    gp.use_dspark = req.cfg.use_dspark;
    gp.use_dual_sam = req.cfg.use_dual_sam;
    gp.adaptive_draft = req.cfg.adaptive_draft;
    gp.confidence_threshold = req.cfg.confidence_threshold;
    gp.min_draft = req.cfg.min_draft;
    gp.max_draft = req.cfg.max_draft;
    gp.eos_token_id = req.cfg.eos_token_id;
    gp.ignore_eos = req.cfg.ignore_eos;
    gp.prefix_cache = false;
    gp.starts_in_think = req.cfg.starts_in_think;
    gp.max_think_tokens = req.cfg.max_think_tokens;

    // Broadcast the op=3 decode command to Ranks 1..3 (same layout as
    // generate(), plus bank+1 in tokens[9] for bank binding).
    StepControlCmd gcmd{};
    gcmd.op = 3;
    gcmd.start_pos = s.pos - 1;
    gcmd.rows = gp.max_tokens;
    gcmd.flags = (gp.use_dspark ? 1 : 0) | (gp.use_dual_sam ? 2 : 0) |
                 (gp.ignore_eos ? 4 : 0) | (gp.adaptive_draft ? 8 : 0) |
                 (gp.starts_in_think ? 128 : 0) |
                 prefix::interruptible;
    gcmd.tokens[0] = s.anchor;
    gcmd.tokens[1] = s.pos - 1;
    gcmd.tokens[2] = gp.min_draft;
    gcmd.tokens[3] = gp.max_draft;
    float th = gp.confidence_threshold;
    std::memcpy(&gcmd.tokens[4], &th, sizeof(th));
    gcmd.tokens[5] = gp.eos_token_id;
    gcmd.tokens[6] = gp.fork_depth;
    gcmd.tokens[7] = gp.verify_cut ? 1 : 0;
    gcmd.tokens[8] = gp.draft_svd ? 1 : 0;
    gcmd.tokens[9] = bank + 1;
    gcmd.tokens[10] = gp.max_think_tokens;
    if (!comm.broadcast_cmd(&gcmd)) return false;

    batch_bind_bank(bank);
    batch_pause_reason_ = 0;
    batch_resume_valid_ = false;
    GenerationMetrics rm;
    BatchSingleTokenCtx tctx;
    tctx.im = this;
    tctx.bank = bank;
    tctx.skip_first = skip_first;
    // decode_loop's user_ctx is passed to batch_single_token_cb; its
    // cancelled() callback is invoked with the same pointer, so route both
    // through a single adapter struct.
    struct Adapter {
        Impl* im;
        int bank;
        BatchSingleTokenCtx* tok;
        static bool cancelled(void* u) {
            auto* a = static_cast<Adapter*>(u);
            BatchInterruptCtx ic{a->im, a->bank};
            return a->im->batch_interrupt_cb(&ic);
        }
        static void on_token(int32_t tok, void* u) {
            auto* a = static_cast<Adapter*>(u);
            a->im->batch_single_token_cb(tok, a->tok);
        }
        static void on_tokens_batch(const int32_t* toks, int n, void* u) {
            auto* a = static_cast<Adapter*>(u);
            a->im->batch_single_tokens_cb(toks, n, a->tok);
        }
    };
    Adapter adapter{this, bank, &tctx};
    gp.cancelled = &Adapter::cancelled;
    // decode_loop expects on_token(tok, user_ctx) and cancelled() share the
    // same user_ctx; use the adapter for both.
    const bool ok = decode_loop(gp, s.anchor, s.pos - 1, nullptr, &rm,
                                &Adapter::on_token, &adapter, true,
                                &Adapter::on_tokens_batch);
    c.first_decode_done = true;

    req.metrics.decode_rounds += rm.decode_rounds;
    req.metrics.drafted_tokens += rm.drafted_tokens;
    req.metrics.accepted_tokens += rm.accepted_tokens;
    req.metrics.sam_hits += rm.sam_hits;
    req.metrics.verify_ms += rm.verify_ms;
    req.metrics.draft_ms += rm.draft_ms;
    // Note: sched.record_single_stream_progress() accounts decode_ms via
    // (t_ms - s.last_round_ms); do not double-count it here.

    int new_pos = c.pos;
    int32_t new_anchor = c.anchor;
    bool finished = !batch_resume_valid_ ||
                    (req.cfg.max_tokens > 0 && req.output_count >= req.cfg.max_tokens);
    if (batch_resume_valid_) {
        new_pos = batch_resume_pos_;
        new_anchor = batch_resume_anchor_;
        anchor_token = new_anchor;
    }
    batch_unbind_bank(bank);
    batch_sam_commit_bank(bank, c.host_seq);
    c.pos = new_pos;
    c.anchor = new_anchor;
    c.anchor_pos = new_pos - 1;
    c.output_count = req.output_count;

    if (!ok) {
        batch_live_valid_[bank] = false;
        batch_live_tokens_[bank].clear();
        batch_live_salt_[bank].clear();
        req.finish("error", true, int64_t(now_ms()));
        sched.release_bank(bank);
        c.active = false;
        c.request.reset();
        return false;
    }
    const bool eos_stop = !gp.ignore_eos && new_anchor == gp.eos_token_id &&
                          batch_resume_valid_;
    // A paused B=1 decode_loop leaves new_anchor un-emitted; the next batch
    // verify round streams row 0 for this slot.
    const bool anchor_emitted = finished || !batch_resume_valid_;
    sched.record_single_stream_progress(bank, 0, new_pos, new_anchor,
                                        finished, int64_t(now_ms()), eos_stop,
                                        anchor_emitted);
    c.anchor_emitted = sched.slot(bank).active ? sched.slot(bank).anchor_emitted : false;
    if (!sched.slot(bank).active) {
        batch_record_live_bank(bank, req);
        c.active = false;
        c.request.reset();
    }
    // A stop request or client cancel is handled at the scheduler loop top.
    return true;
}

// ---------------------------------------------------------------------------
// Per-slot DSpark draft phase (executed identically on all TP ranks).
// ---------------------------------------------------------------------------
bool batch_draft_worker(const batch::BatchStepCmd& cmd) {
    if (!batch::validate_batch_cmd(cmd) ||
        (cmd.op != batch::kBatchOpDraft && cmd.op != batch::kBatchOpDraftAndDecode))
        return false;
    batch_draft_buf_.assign(size_t(cmd.n_slots),
                            std::array<int32_t, batch::kMaxDraftPerSlot>{});
    for (auto& a : batch_draft_buf_) a.fill(-1);
    batch_draft_gap_buf_.assign(size_t(cmd.n_slots),
                                std::array<float, batch::kMaxDraftPerSlot>{});
    for (auto& a : batch_draft_gap_buf_) a.fill(0.f);
    auto& top2_buf = batch_draft_top2_buf();
    top2_buf.assign(size_t(cmd.n_slots),
                    std::array<int32_t, batch::kMaxDraftPerSlot>{});
    for (auto& a : top2_buf) a.fill(-1);
    auto& tree_aux_buf = batch_draft_tree_aux_buf();
    if (w73_batch_tree_fork_on()) tree_aux_buf.reset(int(cmd.n_slots));
    // Wave 38: DSpark16 MXFP4 specialist pool batched draft (0 RDMA).
    // The pool anchor is the last committed position pos-1, so its output
    // index 0 predicts the already-known anchor token at pos; draft rows
    // verify positions pos+1.. using output indices 1..rows_needed.
    if (dspark16_active_) {
        int d16_i[batch::kMaxBatch], d16_banks[batch::kMaxBatch], d16_doms[batch::kMaxBatch];
        int d16_rows[batch::kMaxBatch];
        int n16 = 0;
        bool any_elig = false, ready = true;
        for (int i = 0; i < int(cmd.n_slots) && i < batch::kMaxBatch; ++i) {
            const batch::BatchSlotPlan& p = cmd.slots[i];
            if (!p.active) continue;
            if (!(p.rows > 1 && (p.flags & batch::kPlanFlagUseDspark) && p.pos >= 2)) continue;
            any_elig = true;
            if (p.temperature != 0.0f || !dspark16_.initialized() ||
                p.bank < 0 || p.bank >= batch::kMaxBatch ||
                dspark16_.bank_anchor_pos(p.bank) != p.pos - 1) {
                ready = false;
                break;
            }
            const int dom = bank_router_[size_t(p.bank)].current_domain();
            if (dom != bank_domain_[size_t(p.bank)]) {
                if (!cuda_ok(dspark16_.rebuild_context_kv(p.bank, dom, stream),
                             "batch dspark16 rebuild_context_kv")) return false;
                bank_domain_[size_t(p.bank)] = dom;
            }
            d16_i[n16] = i;
            d16_banks[n16] = p.bank;
            d16_doms[n16] = dom;
            d16_rows[n16] = p.rows - 1;
            ++n16;
        }
        if (any_elig && ready && n16 > 0) {
            DSpark16DraftOutputs out{};
            out.tok = d_dspark16_out_tok_;
            out.top2 = d_dspark16_out_top2_;
            out.conf = d_dspark16_out_conf_;
            cudaError_t e = dspark16_.draft_block16_batch(n16, d16_banks, d16_doms, out, stream);
            if (!cuda_ok(e, "batch dspark16.draft_block16_batch")) return false;
            std::vector<int32_t> htok((size_t)n16 * 15);
            if (!cuda_ok(cudaMemcpyAsync(htok.data(), out.tok,
                                         htok.size() * sizeof(int32_t),
                                         cudaMemcpyDeviceToHost, stream),
                         "batch dspark16 D2H")) return false;
            if (!cuda_ok(cudaStreamSynchronize(stream), "batch dspark16 sync")) return false;
            for (int k = 0; k < n16; ++k) {
                const int i = d16_i[k];
                const int rows_needed = std::min(d16_rows[k], batch::kMaxDraftPerSlot);
                for (int j = 0; j < batch::kMaxDraftPerSlot; ++j) {
                    batch_draft_buf_[size_t(i)][size_t(j)] =
                        (j < rows_needed && (j + 1) < 15)
                            ? htok[(size_t)k * 15 + (size_t)(j + 1)] : -1;
                }
            }
            return true;
        }
    }
    // Wave 35 + Wave 62: pack all active DSpark slots (both T=0 and coupled
    // T>0) into ONE batched draft pass (MTP dense + MoE + head4 + Markov once).
    int elig_i[batch::kMaxBatch];
    int32_t anchors[batch::kMaxBatch], apos[batch::kMaxBatch], banks[batch::kMaxBatch];
    uint64_t seeds[batch::kMaxBatch];
    float temps[batch::kMaxBatch];
    int n_elig = 0, rows_needed = 0;
    bool can_batch = dspark_active;
    for (int i = 0; i < int(cmd.n_slots) && i < batch::kMaxBatch; ++i) {
        const batch::BatchSlotPlan& p = cmd.slots[i];
        if (!p.active) continue;
        if (!(p.rows > 1 && (p.flags & batch::kPlanFlagUseDspark) && p.pos >= 2)) continue;
        if (rows_needed == 0) rows_needed = p.rows - 1;
        else if (rows_needed != p.rows - 1) { can_batch = false; break; }
        if (n_elig >= batch::kMaxBatch) { can_batch = false; break; }
        elig_i[n_elig] = i;
        anchors[n_elig] = p.anchor_token;
        apos[n_elig] = p.pos - 1;
        banks[n_elig] = p.bank;
        seeds[n_elig] = p.seed;
        temps[n_elig] = p.temperature;
        ++n_elig;
    }
    if (can_batch && n_elig > 0 && rows_needed > 0) {
        // Wave 37B: draft exactly the planned rows instead of padding to 5
        // (at k=2 this cuts 8x5=40 -> 8x2=16 rows through the 772M MoE MTP,
        // head4 and Markov chain). dsark.block_size() remains the upper bound.
        const int rows_mtp = std::min(std::max(1, rows_needed),
                                      std::max(1, dspark.block_size()));
        std::vector<int32_t> out((size_t)n_elig * rows_mtp, -1);
        std::vector<float> outg((size_t)n_elig * rows_mtp, 0.f);
        std::vector<int32_t> out2((size_t)n_elig * rows_mtp, -1);
        const bool want_tree_aux = w73_batch_tree_fork_on();
        std::vector<int32_t> out3(want_tree_aux ? size_t(n_elig) : 0u, -1);
        std::vector<float> out3g(want_tree_aux ? size_t(n_elig) : 0u, 10.f);
        std::vector<int32_t> out_ft(want_tree_aux ? (size_t)n_elig * rows_mtp : 0u, -1);
        std::vector<float> out_fg(want_tree_aux ? (size_t)n_elig * rows_mtp : 0u, 0.f);
        DSparkTp3Drafter::BatchTreeAuxOut aux_out{};
        if (want_tree_aux) {
            aux_out.out_top3 = out3.data();
            aux_out.out_top3_gap = out3g.data();
            aux_out.out_fork_toks = out_ft.data();
            aux_out.out_fork_gaps = out_fg.data();
        }
        const bool use_svd = (cmd.slots[elig_i[0]].flags & batch::kPlanFlagDraftSvd) != 0;
        cudaError_t e = dspark.draft_block_batch(
            n_elig, anchors, apos, banks, rows_mtp, weights, nsa_state, fp8_ws,
            moe_ws, comm, out.data(), stream, use_svd, outg.data(), out2.data(),
            seeds, temps, want_tree_aux ? &aux_out : nullptr);
        if (!comm.check_health() || !cuda_ok(e, "batch dspark.draft_block_batch"))
            return false;
        for (int k = 0; k < n_elig; ++k) {
            const int i = elig_i[k];
            const int lim = std::min(rows_needed, rows_mtp);
            for (int j = 0; j < batch::kMaxDraftPerSlot; ++j) {
                batch_draft_buf_[size_t(i)][size_t(j)] =
                    (j < lim) ? out[(size_t)k * rows_mtp + j] : -1;
                batch_draft_gap_buf_[size_t(i)][size_t(j)] =
                    (j < lim) ? outg[(size_t)k * rows_mtp + j] : 0.f;
                top2_buf[size_t(i)][size_t(j)] =
                    (j < lim) ? out2[(size_t)k * rows_mtp + j] : -1;
            }
            if (want_tree_aux) {
                tree_aux_buf.top3[size_t(i)] = out3[size_t(k)];
                tree_aux_buf.top3_gap[size_t(i)] = out3g[size_t(k)];
                const int flim = std::max(0, std::min(lim - 1, batch::kMaxDraftPerSlot));
                for (int d = 0; d < batch::kMaxDraftPerSlot; ++d) {
                    tree_aux_buf.fork_tok[size_t(i)][size_t(d)] =
                        (d < flim) ? out_ft[(size_t)k * rows_mtp + d] : -1;
                    tree_aux_buf.fork_gap[size_t(i)][size_t(d)] =
                        (d < flim) ? out_fg[(size_t)k * rows_mtp + d] : 0.f;
                }
            }
        }
        return true;
    }
    // Fallback: original per-slot DSpark draft.
    for (int i = 0; i < int(cmd.n_slots) && i < batch::kMaxBatch; ++i) {
        const batch::BatchSlotPlan& p = cmd.slots[i];
        if (!p.active) continue;
        batch_bind_bank(p.bank);
        int32_t tok_out[DSPARK_MAX_BLOCK];
        float conf_out[DSPARK_MAX_BLOCK];
        float gap_out[DSPARK_MAX_BLOCK];
        for (int j = 0; j < DSPARK_MAX_BLOCK; ++j) {
            tok_out[j] = -1;
            conf_out[j] = 0.f;
            gap_out[j] = 0.f;
        }
        if (dspark_active && p.rows > 1 && (p.flags & batch::kPlanFlagUseDspark) && p.pos >= 2) {
            cudaError_t e = dspark.draft_block5(
                p.anchor_token, p.pos - 1, nullptr, weights, nsa_state, fp8_ws,
                moe_ws, comm, tok_out, conf_out, stream,
                nullptr, gap_out, nullptr, nullptr, nullptr, nullptr,
                0, p.seed, p.temperature,
                (p.flags & batch::kPlanFlagDraftSvd) != 0);
            if (!comm.check_health() || !cuda_ok(e, "batch dspark.draft_block5")) {
                batch_unbind_bank(p.bank);
                return false;
            }
        }
        for (int j = 0; j < batch::kMaxDraftPerSlot; ++j) {
            batch_draft_buf_[size_t(i)][size_t(j)] =
                (j < DSPARK_MAX_BLOCK) ? tok_out[j] : -1;
            batch_draft_gap_buf_[size_t(i)][size_t(j)] =
                (j < DSPARK_MAX_BLOCK) ? gap_out[j] : 0.f;
        }
        batch_unbind_bank(p.bank);
    }
    return true;
}

// Wave 45: env-gated per-layer profiler reporting (eager, rank 0 only).
void w45_prof_report(int B, int M) {
    W45Prof& p = w45p;
    const int n = p.n_layer;
    const int L = p.n_layers > 0 ? p.n_layers : 0;
    double ph[16] = {}; // 0..9 layer phases, 10 head_top1, 11 head_max, 15 prepare
    double total = 0.0;
    if (n >= 2) {
        float ms = 0.f;
        if (cudaEventElapsedTime(&ms, p.ev_layer[0], p.ev_layer[n - 1]) == cudaSuccess)
            total = ms;
    }
    for (int i = 1; i < n; ++i) {
        float ms = 0.f;
        if (cudaEventElapsedTime(&ms, p.ev_layer[i - 1], p.ev_layer[i]) != cudaSuccess)
            ms = 0.f;
        if (i == 1) ph[15] += ms;
        else if (i < 2 + L * 10) ph[(i - 2) % 10] += ms;
        else if (i == 2 + L * 10) ph[10] += ms;
        else if (i == 3 + L * 10) ph[11] += ms;
        else ph[12] += ms;
    }
    // MoE sub-phases (8 marks per layer: m0..m7).
    double mph[8] = {}; // 0 q, 1 route_sp, 2 plan, 3 gate_up, 4 shwait, 5 down
    const int nm = p.n_moe;
    for (int gidx = 0; gidx + 8 <= nm; gidx += 8) {
        auto diff = [&](int a, int b) {
            float ms = 0.f;
            if (cudaEventElapsedTime(&ms, p.ev_moe[gidx + a], p.ev_moe[gidx + b]) != cudaSuccess)
                ms = 0.f;
            return (double)ms;
        };
        mph[0] += diff(0, 1);
        mph[1] += diff(1, 3);
        mph[2] += diff(3, 4);
        mph[3] += diff(4, 5);
        mph[4] += diff(5, 6);
        mph[5] += diff(6, 7);
    }
    double sh_gpu = 0.0;
    for (int i = 0; i + 2 <= p.n_shared; i += 2) {
        float ms = 0.f;
        if (cudaEventElapsedTime(&ms, p.ev_shared[i], p.ev_shared[i + 1]) == cudaSuccess)
            sh_gpu += ms;
    }
    // MoE plan stats (device -> host after stream sync).
    double U = 0, maxc = 0, tiles = 0, hot = 0, cold = 0;
    if (d_w45_moe_stats_ && L > 0) {
        int st[64 * 8];
        if (cudaMemcpy(st, d_w45_moe_stats_, sizeof(st), cudaMemcpyDeviceToHost) == cudaSuccess) {
            for (int l = 0; l < L && l < 64; ++l) {
                U += st[l * 8 + 0];
                maxc += st[l * 8 + 1];
                tiles += st[l * 8 + 2];
                hot += st[l * 8 + 3];
                cold += st[l * 8 + 4];
            }
        }
    }
    double cms[16] = {};
    int fired[3] = {};
    w45_core_prof_end(cms, fired);

    auto& a = p.acc;
    a[0] += total; a[15] += ph[15];
    for (int k = 0; k < 10; ++k) a[1 + k] += ph[k]; // 1..10 layer phases
    a[11] += ph[10]; // head top1
    a[12] += ph[11]; // head allmax
    for (int k = 0; k < 6; ++k) p.acc_moe[k] += mph[k];
    p.acc_shared += sh_gpu;
    for (int k = 0; k < 16; ++k) p.acc_core[k] += cms[k];
    for (int k = 0; k < 3; ++k) p.acc_fired[k] += fired[k];
    p.st_u += U; p.st_maxc += maxc; p.st_tiles += tiles;
    p.st_hot += hot; p.st_cold += cold;
    if (++p.calls < w45_every_) return;
    const double d = double(p.calls);
    const double dl = L > 0 ? double(L) : 1.0;
    fprintf(stderr,
        "[W45_LAYER_PROF r=0 B=%d M=%d n=%d] total=%.2f prep=%.2f engram=%.2f qkv=%.2f core=%.2f "
        "save=%.2f out=%.2f attnred=%.2f mhcp1=%.2f moe=%.2f ffnred=%.2f mhcp2=%.2f "
        "head=%.2f (ht=%.2f hm=%.2f)\n",
        B, M, p.calls, a[0] / d, a[15] / d, a[1] / d, a[2] / d, a[3] / d, a[4] / d,
        a[5] / d, a[6] / d, a[7] / d, a[8] / d, a[9] / d, a[10] / d,
        (a[11] + a[12]) / d, a[11] / d, a[12] / d);
    fprintf(stderr,
        "[W45_MOE_PROF   r=0 B=%d M=%d n=%d] U=%.1f/L maxc=%.1f tiles=%.1f hot=%.1f cold=%.1f | "
        "q=%.2f route_sp=%.2f plan=%.2f gate_up=%.2f shwait=%.2f down=%.2f shared_gpu=%.2f\n",
        B, M, p.calls, p.st_u / d / dl, p.st_maxc / d / dl, p.st_tiles / d / dl,
        p.st_hot / d / dl, p.st_cold / d / dl,
        p.acc_moe[0] / d, p.acc_moe[1] / d, p.acc_moe[2] / d, p.acc_moe[3] / d,
        p.acc_moe[4] / d, p.acc_moe[5] / d, p.acc_shared / d);
    fprintf(stderr,
        "[W45_CORE_PROF  r=0 B=%d M=%d n=%d] comp_prep=%.2f score=%.2f latent=%.2f sparse=%.2f "
        "other=%.2f | fp4_layers=%d mma_layers=%d layers=%d\n",
        B, M, p.calls, p.acc_core[0] / d, p.acc_core[1] / d, p.acc_core[2] / d,
        p.acc_core[3] / d, p.acc_core[4] / d,
        p.acc_fired[0] / p.calls, p.acc_fired[1] / p.calls, p.acc_fired[2] / p.calls);
    fprintf(stderr,
        "[W45_QKV_PROF   r=0 B=%d M=%d n=%d] wqkv_a=%.2f split_norm=%.2f wq_b=%.2f idx_q=%.2f "
        "rope0=%.2f comp=%.2f iq_rope=%.2f\n",
        B, M, p.calls, p.acc_core[6] / d, p.acc_core[7] / d, p.acc_core[8] / d,
        p.acc_core[9] / d, p.acc_core[10] / d, p.acc_core[11] / d, p.acc_core[12] / d);
    fprintf(stderr,
        "[W45_OUT_PROF   r=0 B=%d M=%d n=%d] inv_rope=%.2f wo_a=%.2f wo_b=%.2f\n",
        B, M, p.calls, p.acc_core[13] / d, p.acc_core[14] / d, p.acc_core[15] / d);
    std::memset(p.acc, 0, sizeof(p.acc));
    std::memset(p.acc_moe, 0, sizeof(p.acc_moe));
    p.acc_shared = 0;
    std::memset(p.acc_core, 0, sizeof(p.acc_core));
    std::memset(p.acc_fired, 0, sizeof(p.acc_fired));
    p.st_u = p.st_maxc = p.st_tiles = p.st_hot = p.st_cold = 0;
    p.calls = 0;
}

// ---------------------------------------------------------------------------
// Batched target verify + commit across all active banks.
// Summary of one packed forward:
//   * shared mHC, MoE, LM-head, allreduce run once on [M_total, H]
//   * NSA attention loops b=0..B-1 per layer on slot b's KV bank (layer
//     weights stay resident in L2 across the small slot loop)
//   * Engram lookup is batched over all packed rows with per-row slot history
//   * each slot commits its linear accepted chain + seeds its MTP rings
// ---------------------------------------------------------------------------
bool batch_decode_forward(const batch::BatchStepCmd& cmd,
                          std::vector<batch::DecodeOutcome>& outcomes) {
    outcomes.clear();
    if (!batch::validate_batch_cmd(cmd) ||
        (cmd.op != batch::kBatchOpDecode && cmd.op != batch::kBatchOpDraftAndDecode))
        return false;
    if (!v2_enabled || !v2.ring) return false; // batch path targets TP4 V2

    struct ActiveSlot {
        int bank = -1;
        int rows = 1;
        int row_offset = 0;
        int32_t anchor = -1;
        int32_t drafts[batch::kMaxDraftPerSlot] = {};
        int valid_drafts = 0;
        int pos = 0;
        uint64_t seed = 0;
        int flags = 0;
        int max_think_tokens = 0;
        float temperature = 0.0f;
        float top_p = 1.0f;
        int   top_k = 0;
        batch::SlotTreeMeta tree; // Wave 50: optional heterogeneous tree topology
        // request-side (rank0)
        batch::RequestPtr req;
    };
    std::vector<ActiveSlot> act;
    act.reserve(cmd.n_slots);
    for (int i = 0; i < int(cmd.n_slots) && i < batch::kMaxBatch; ++i) {
        const auto& p = cmd.slots[i];
        if (!p.active) continue;
        ActiveSlot a;
        a.bank = p.bank;
        a.rows = p.rows;
        a.row_offset = p.row_offset;
        a.anchor = p.anchor_token;
        for (int j = 0; j < batch::kMaxDraftPerSlot; ++j) a.drafts[j] = p.draft_tokens[j];
        a.valid_drafts = p.valid_drafts;
        a.pos = p.pos;
        a.seed = p.seed;
        a.flags = p.flags;
        a.max_think_tokens = p.reserved;
        a.temperature = p.temperature;
        a.top_p = (p.top_p > 0.0f && p.top_p <= 1.0f) ? p.top_p : 1.0f;
        a.top_k = std::max(0, p.top_k);
        if (p.tree_n_nodes == uint8_t(p.rows) && p.rows >= 1 && p.rows <= batch::kMaxRowsPerSlot) {
            a.tree.n_nodes = p.tree_n_nodes;
            for (int r = 0; r < batch::kMaxRowsPerSlot; ++r) {
                a.tree.parent[r] = p.tree_parent[r];
                a.tree.depth[r] = p.tree_depth[r];
            }
            a.tree.recompute_anc_mask();
            if (!a.tree.valid_for_rows(p.rows)) a.tree = batch::SlotTreeMeta{};
        }
        a.req = nullptr;
        act.push_back(a);
    }
    const int n_act = int(act.size());
    const int total_rows = cmd.total_rows;
    if (n_act <= 0 || total_rows <= 0 || total_rows > batch::kMaxPackedRows)
        return false;

    // Host DeviceStepState array indexed by bank (size batch_max_).
    std::vector<DeviceStepState> steps_host;
    steps_host.resize(size_t(batch_max_));
    std::vector<int32_t> row_slot(size_t(total_rows), 0);
    std::vector<int32_t> row_local(size_t(total_rows), 0);
    DeviceStepState combined{};
    combined.rows = total_rows;
    // Wave 36 TRAP 2: the hoisted indexer skip condition is
    //   combined.start_pos <= (INDEX_TOPK+1)*ratio - 1 - total_rows
    // i.e. (max row end position) <= (INDEX_TOPK+1)*ratio - 1.
    // Setting start_pos = max_end - total_rows preserves that condition for the
    // packed rows (instead of forcing 1M and never skipping the indexer at
    // short context like C8).
    int max_row_end = 0;
    for (const auto& a : act) {
        const bool has_tree = a.tree.valid_for_rows(a.rows);
        if (has_tree) {
            for (int r = 0; r < a.rows; ++r)
                max_row_end = std::max(max_row_end, a.pos + int(a.tree.depth[r]) + 1);
        } else {
            max_row_end = std::max(max_row_end, a.pos + a.rows);
        }
    }
    combined.start_pos = max_row_end - total_rows;
    for (const auto& a : act) {
        DeviceStepState& hs = steps_host[size_t(a.bank)];
        std::memset(&hs, 0, sizeof(hs));
        hs.start_pos = a.pos;
        hs.rows = a.rows;
        hs.seed = a.seed;
        hs.temperature = a.temperature;
        const bool has_tree = a.tree.valid_for_rows(a.rows);
        for (int r = 0; r < a.rows; ++r) {
            const int p = has_tree ? int(a.tree.parent[r]) : (r - 1);
            const int d = has_tree ? int(a.tree.depth[r])  : r;
            hs.tokens[r] = (r == 0) ? a.anchor : a.drafts[r - 1];
            hs.positions[r] = a.pos + d;
            hs.parent[r] = p;
            hs.anc_mask[r] = (p < 0) ? (1ull << r) : (hs.anc_mask[p] | (1ull << r));
        }
        const int off = a.row_offset;
        for (int r = 0; r < a.rows; ++r) {
            row_slot[size_t(off + r)] = a.bank;
            row_local[size_t(off + r)] = r;
            combined.tokens[off + r] = hs.tokens[r];
            combined.positions[off + r] = hs.positions[r];
            combined.parent[off + r] = (hs.parent[r] < 0) ? -1 : (off + hs.parent[r]);
            combined.anc_mask[off + r] = 0;
            combined.anc_mask_hi[off + r] = 0;
        }
    }

    static const bool btime = [] {
        const char* v = std::getenv("DSV41_BATCH_TIMING");
        return v && *v && std::atoi(v) != 0;
    }();
    static const bool no_graph = [] {
        const char* v = std::getenv("DSV41_BATCH_NO_GRAPH");
        return v && *v && std::atoi(v) != 0;
    }();
    static const bool w45_lprof = [] {
        const char* v = std::getenv("DSV41_BATCH_LAYER_PROF");
        return v && *v && std::atoi(v) != 0;
    }();
    const bool do_lprof = w45_lprof && no_graph && cfg.tp_rank == 0;
    if (do_lprof && !w45p.ready) {
        const char* ev = std::getenv("DSV41_BATCH_LAYER_PROF_EVERY");
        if (ev && *ev) {
            int n = std::atoi(ev);
            if (n >= 1 && n <= 64) w45_every_ = n;
        }
        if (!w45_prof_setup()) {
            fprintf(stderr, "[W45_PROF] event setup failed; profiling disabled\n");
            w45p.enabled = false;
        }
    }
    if (do_lprof) w45_core_prof_enable(w45p.enabled);
    auto w45_mark_layer = [&]() {
        if (do_lprof && w45p.enabled && w45p.n_layer < 520)
            cudaEventRecord(w45p.ev_layer[w45p.n_layer++], stream);
    };
    const double t_bf0 = btime ? now_ms() : 0.0;
    // Upload step states + row maps + combined prep step.
    if (!cuda_ok(cudaMemcpyAsync(d_batch_steps_, steps_host.data(),
                                 steps_host.size() * sizeof(DeviceStepState),
                                 cudaMemcpyHostToDevice, stream), "batch steps H2D"))
        return false;
    if (!cuda_ok(cudaMemcpyAsync(d_batch_row_slot_, row_slot.data(),
                                 row_slot.size() * sizeof(int32_t),
                                 cudaMemcpyHostToDevice, stream), "batch row_slot H2D"))
        return false;
    if (!cuda_ok(cudaMemcpyAsync(d_batch_row_local_, row_local.data(),
                                 row_local.size() * sizeof(int32_t),
                                 cudaMemcpyHostToDevice, stream), "batch row_local H2D"))
        return false;
    if (!cuda_ok(cudaMemcpyAsync(d_step, &combined, sizeof(combined),
                                 cudaMemcpyHostToDevice, stream), "batch combined step H2D"))
        return false;

    const double t_bf_h2d = btime ? now_ms() : 0.0;
    // Engram cold-miss preparation is host-side (NVMe pread + patch upload)
    // and therefore runs before graph capture / replay.
    if (!engram.prepare_step_patch_batch(steps_host.data(), row_slot.data(),
                                         row_local.data(), batch_max_,
                                         total_rows, stream))
        return false;
    const double t_bf_eng = btime ? now_ms() : 0.0;

    // Wave 36: TMA decode MoE wins only when routing is highly correlated
    // (many rows hit the same expert, e.g. identical token streams across
    // slots). Detect identical slot token sequences and choose the TMA plan
    // for that captured graph; otherwise use the DRAM-roof scalar CSF path.
    bool identical_streams = n_act > 1;
    {
        const ActiveSlot& a0 = act[0];
        for (int i = 1; i < n_act && identical_streams; ++i) {
            const ActiveSlot& ai = act[i];
            if (ai.rows != a0.rows || ai.anchor != a0.anchor) {
                identical_streams = false;
                break;
            }
            for (int r = 1; r < a0.rows; ++r)
                if (ai.drafts[r - 1] != a0.drafts[r - 1]) { identical_streams = false; break; }
        }
    }
    static const bool dyn_core_on = [] {
        const char* v = std::getenv("DSV41_BATCH_DYN_CORE");
        return !(v && *v && std::atoi(v) == 0);
    }();
    bool any_long_ctx = false;
    bool any_noisy = false;
    bool any_filtered = false;
    int max_batch_pos = 0;
    for (const auto& a : act) {
        const int max_slot_pos = a.pos + a.rows - 1;
        if (max_slot_pos > max_batch_pos) max_batch_pos = max_slot_pos;
        if (((max_slot_pos + 1) / 1) > INDEX_TOPK) any_long_ctx = true;
        if (a.temperature > 0.0f) any_noisy = true;
        if (is_filtered_sampling(a.temperature, a.top_p, a.top_k)) any_filtered = true;
    }
    static const int par_topk_min_vis = [] {
        const char* v = std::getenv("DSV41_W65_PAR_TOPK_MIN_VIS");
        return (v && v[0]) ? std::atoi(v) : 8192;
    }();
    const int ctx_tier = !any_long_ctx ? 0 : ((max_batch_pos + 1 >= par_topk_min_vis) ? 2 : 1);
    const batch::BatchDecodePlan plan_view = batch::plan_from_decode_cmd(cmd);
    uint64_t sig = 0;
    if (dyn_core_on) {
        // Dynamic-row core: every kernel addresses rows via device maps, so
        // one graph serves any per-slot row/bank permutation.
        sig = 0x57414646ull;
        auto mix = [&](uint64_t v) { sig ^= v + 0x9e3779b97f4a7c15ull + (sig << 6) + (sig >> 2); };
        mix(uint64_t(total_rows));
        mix(uint64_t(ctx_tier));
        mix(uint64_t(identical_streams ? 1 : 0));
        mix(uint64_t(any_filtered ? 2 : (any_noisy ? 1 : 0)));
    } else {
        sig = batch::layout_signature(plan_view);
        if (ctx_tier == 2) sig ^= 0x243f6a8885a308d3ull;
        if (identical_streams) sig ^= 0x9e3779b97f4a7c15ull;
        if (any_noisy) sig ^= 0x517cc1b727220a95ull;
        if (any_filtered) sig ^= 0x6a09e667f3bcc908ull;
    }
    nsa_state.set_par_topk_hint(ctx_tier == 2 ? max_batch_pos : -1);

    // Capture/replay the packed body keyed by stable (banks, rows, offsets).
    BatchGraphEntry* ge = nullptr;
    for (auto& g : batch_graphs_) {
        if (g.sig == sig) { ge = &g; break; }
    }

    auto run_body = [&]() -> cudaError_t {
        // Keep the same 16-row compressor panels as the solo verifier.
        // Restore the thread-local dispatch even on failed graph capture.
        static const bool ordered_panels = [] {
            const char* v = std::getenv("DSV41_W49_WIDE");
            return v && std::atoi(v) != 0;
        }();
        struct PanelScope {
            bool previous = wide_verify_dispatch;
            ~PanelScope() { wide_verify_dispatch = previous; }
        } panel_scope;
        wide_verify_dispatch = ordered_panels && total_rows > 16;
        const bool wp = do_lprof && w45p.enabled;
        if (wp) {
            w45p.n_layer = 0;
            w45p.n_moe = 0;
            w45p.n_shared = 0;
            w45p.n_layers = cfg.num_layers;
            w45p.body_active = true;
            w45_core_prof_begin();
            if (d_w45_moe_stats_)
                cudaMemsetAsync(d_w45_moe_stats_, 0, 64 * 8 * sizeof(int32_t), stream);
            w45_mark_layer(); // ev[0] before prepare
        }
        const __nv_bfloat16* embed = weights.embed;
        const __nv_bfloat16* l0_norm =
            (cfg.num_layers > 0 && !weights.layers[0].engram.active)
                ? weights.layers[0].attn_norm : nullptr;
        cudaError_t e = cudaSuccess;
        k_prepare_verify_step<<<total_rows, 640, 0, stream>>>(
            embed, d_step, l0_norm, h_buf_a, x_norm, pre_buf0);
        e = cudaGetLastError();
        if (e != cudaSuccess) return e;
        if (wp) w45_mark_layer(); // ev[1] after prepare

        float* pre_cur = pre_buf0;
        float* pre_attn = pre_buf1;
        float* pre_ffn = pre_buf2;
        auto& sov = batch_seed_ov();
        const bool seed_ov_fp4 = w73_seed_ov_fp4_enabled();
        const bool do_seed_ov = (seed_ov_fp4 || !w70_selective_seed_enabled()) &&
                                batch_seed_overlap_enabled() &&
                                dspark_active && !dspark16_active_ && sov.ready &&
                                total_rows <= WINDOW_SIZE && d_verify_taps &&
                                dspark.seed_scratch_buf() && dspark.seed_overlap_stream();
        bool seed_ov_kicked = false;
        auto kick_seed_ov = [&]() -> cudaError_t {
            cudaStream_t ss = dspark.seed_overlap_stream();
            cudaError_t se = cudaEventRecord(sov.ev_taps, stream);
            if (se != cudaSuccess) return se;
            se = cudaStreamWaitEvent(ss, sov.ev_taps, 0);
            if (se != cudaSuccess) return se;
            struct W73SeedOvFp4Guard {
                bool old = dsv41_w70_seed_use_fp4;
                ~W73SeedOvFp4Guard() { dsv41_w70_seed_use_fp4 = old; }
            } fp4_guard;
            if (seed_ov_fp4) dsv41_w70_seed_use_fp4 = true;
            se = dspark.seed_scratch(d_verify_taps, weights, dspark.seed_scratch_buf(),
                                     total_rows, ss);
            if (se != cudaSuccess) return se;
            se = cudaEventRecord(sov.ev_done, ss);
            if (se != cudaSuccess) return se;
            seed_ov_kicked = true;
            return cudaSuccess;
        };
        static const bool w73_mhc2_qkv_q = []() {
            const char* e = std::getenv("DSV41_W73_MHC2_QKV_Q");
            return e && *e && std::atoi(e) != 0;
        }();
        bool qkv_preq_ready = false;
        for (int l = 0; l < cfg.num_layers; ++l) {
            const LayerWeights& lw = weights.layers[l];
            if (lw.engram.active) {
                qkv_preq_ready = false;
                const int eslot = layer_engram_slot(l);
                e = engram.forward_engram_graph_batch(
                    eslot, lw.engram, fp8_ws, comm, d_batch_steps_,
                    d_batch_row_slot_, d_batch_row_local_, total_rows,
                    h_buf_a, stream);
                if (e != cudaSuccess) return e;
                if ((dspark_active || dspark16_active_) && (l == 37 || l == 38 || l == 39)) {
                    e = nsa_state.extract_dspark_tap(h_buf_a, d_verify_taps, l - 37,
                                                     total_rows, stream);
                    if (e != cudaSuccess) return e;
                }
                e = nsa_state.mhc_collapse_rmsnorm(
                    h_buf_a, pre_cur, lw.attn_norm, x_norm, total_rows, stream);
                if (e != cudaSuccess) return e;
            } else if (l == 0 && (dspark_active || dspark16_active_) &&
                       (l == 37 || l == 38 || l == 39)) {
                e = nsa_state.extract_dspark_tap(h_buf_a, d_verify_taps, l - 37,
                                                 total_rows, stream);
                if (e != cudaSuccess) return e;
            }
            if (wp) w45_mark_layer(); // phase 0: engram

            const bool defer_attn = (w48_mhc_mask() & 1);
            auto fork_attn = [&]() -> cudaError_t {
                cudaError_t e = cudaEventRecord(ev_mhc_fork, stream);
                if (e != cudaSuccess) return e;
                e = cudaStreamWaitEvent(mhc_stream, ev_mhc_fork, 0);
                if (e != cudaSuccess) return e;
                e = nsa_state.mhc_compute_coeffs(
                    h_buf_a, lw.mhc.hc_attn_fn, lw.mhc.hc_attn_scale, lw.mhc.hc_attn_base,
                    pre_attn, post_buf, comb_buf, total_rows, mhc_stream, true);
                if (e != cudaSuccess) return e;
                e = cudaEventRecord(ev_mhc_join, mhc_stream);
                if (e != cudaSuccess) return e;
                return cudaSuccess;
            };
            if (!defer_attn && (e = fork_attn()) != cudaSuccess) return e;

            // Wave 35 (BUG 5) + Wave 73-r23: hoisted dense attention with optional
            // fused mhcp2 -> MXFP8 prequantized x_norm for wqkv_a (0-ULP).
            e = nsa_state.attention_decode_qkv_batch(
                l, x_norm, lw.attn, fp8_ws, d_step, total_rows, stream,
                qkv_preq_ready ? v2.dec_qfp8 : nullptr,
                qkv_preq_ready ? v2.dec_qsc : nullptr);
            qkv_preq_ready = false;
            if (e != cudaSuccess) return e;
            if (wp) w45_mark_layer(); // phase 1: qkv
            const bool ms_core_on = [] {
                const char* v = std::getenv("DSV41_DEC_MS");
                return !(v && *v && std::atoi(v) == 0);
            }();
            if (dyn_core_on) {
                e = nsa_state.attention_decode_core_batch_dyn(
                    l, lw.attn, fp8_ws, d_batch_steps_, d_batch_row_slot_,
                    d_batch_row_local_, total_rows, any_long_ctx, stream);
                if (e != cudaSuccess) {
                    fprintf(stderr, "[dsv41-batch] dyncore layer %d error: %s\n",
                            l, cudaGetErrorString(e));
                    return e;
                }
            } else if (n_act > 1 && ms_core_on) {
                DecodeCoreSlotArg cargs[batch::kMaxBatch];
                for (size_t ai = 0; ai < act.size(); ++ai) {
                    const auto& a = act[ai];
                    cargs[ai].bank = a.bank;
                    cargs[ai].row_offset = a.row_offset;
                    cargs[ai].rows = a.rows;
                    cargs[ai].max_slot_pos = a.pos + a.rows - 1;
                    cargs[ai].step = d_batch_steps_ + a.bank;
                }
                e = nsa_state.attention_decode_core_batch_slots(
                    l, lw.attn, fp8_ws, cargs, n_act, stream);
                if (e != cudaSuccess) {
                    fprintf(stderr, "[dsv41-batch] mscore layer %d error: %s\n",
                            l, cudaGetErrorString(e));
                    return e;
                }
            } else {
                for (const auto& a : act) {
                    nsa_state.select_slot(a.bank);
                    e = nsa_state.attention_decode_core_slot(
                        l, lw.attn, fp8_ws, d_batch_steps_ + a.bank, a.row_offset,
                        a.rows, stream, false, a.pos + a.rows - 1);
                    if (e != cudaSuccess) return e;
                }
            }
            if (wp) w45_mark_layer(); // phase 2: core
            e = nsa_state.attention_decode_save_rings_batch(
                l, d_batch_row_slot_, d_batch_row_local_, total_rows, stream);
            if (e != cudaSuccess) return e;
            if (wp) w45_mark_layer(); // phase 3: save
            const bool use_fused_ar_mhc = w65_fused_ar_mhc() && v2.ring &&
                                          v2.ring->fused_ar_mhc_ready() &&
                                          total_rows >= w65_fused_ar_mhc_min_m() && total_rows <= 64;
            uint32_t wo_btx_cpb = 0u;
            const bool use_wo_ob = use_fused_ar_mhc &&
                                   can_w73_wo_b_owner_bandov(lw.attn, total_rows, &wo_btx_cpb);
            const bool use_wo_btx = use_fused_ar_mhc && !use_wo_ob &&
                                    can_w73_wo_b_redasync(lw.attn, total_rows, &wo_btx_cpb);
            uint32_t wo_dtx_ctas = 0u;
            const bool use_wo_dtx = use_fused_ar_mhc && !use_wo_ob && !use_wo_btx &&
                                    can_w73_wo_b_direct_tx(lw.attn, total_rows, &wo_dtx_ctas);
            DecodeDirectTx wo_dtx{};
            if (use_wo_dtx) wo_dtx = v2.ring->make_direct_tx(total_rows, wo_dtx_ctas);
            DecodeBandTx wo_btx{};
            if (use_wo_ob || use_wo_btx) {
                try {
                    auto rh = use_wo_ob ? v2.ring->begin_owner_banded(total_rows, stream)
                                        : v2.ring->begin_decode_redasync(total_rows, stream);
                    wo_btx.tx_s0 = rh.tx_s0;
                    wo_btx.tx_s1 = rh.tx_s1;
                    wo_btx.band_ready = rh.band_ready;
                    wo_btx.band_cnt = rh.band_cnt;
                    wo_btx.dflag_seq = rh.dflag_seq;
                    wo_btx.ctas_per_band = wo_btx_cpb;
                    wo_btx.mode = use_wo_ob ? 6u : uint32_t(w73_wob_redasync_mode());
                    wo_btx.out_buf = attn_partial;
                    wo_btx.rank = rh.rank;
                    e = cudaGetLastError();
                } catch (const std::exception& ex) {
                    fprintf(stderr, "[dsv41-batch] begin_%s(attn): %s\n",
                            use_wo_ob ? "owner_banded" : "decode_redasync", ex.what());
                    return cudaErrorUnknown;
                }
                if (e != cudaSuccess) return e;
            }
            e = nsa_state.attention_decode_out_batch(l, lw.attn, fp8_ws, d_step,
                                                     total_rows, attn_partial, stream,
                                                     use_wo_dtx ? &wo_dtx : nullptr,
                                                     (use_wo_ob || use_wo_btx) ? &wo_btx : nullptr);
            if (e != cudaSuccess) return e;
            if (wp) w45_mark_layer(); // phase 4: out
            static const bool batch_fuse_mhc_q = []() {
                const char* b = std::getenv("DSV41_BATCH_MHC2_Q");
                if (b && *b) return std::atoi(b) != 0;
                const char* e = std::getenv("DSV41_W56_MHC2_Q");
                return !e || std::atoi(e) != 0;
            }();
            const bool preq_moe = batch_fuse_mhc_q && v2.dec_qfp8 && v2.dec_qsc && total_rows <= 64;
            if (use_fused_ar_mhc) {
                bool owner_ag = false;
                if (use_wo_ob) {
                    try {
                        if (defer_attn && (e = fork_attn()) != cudaSuccess) return e;
                        v2.ring->finish_owner_banded_reduce(attn_partial, total_rows, stream);
                        owner_ag = true;
                        e = cudaGetLastError();
                    } catch (const std::exception& ex) {
                        fprintf(stderr, "[dsv41-batch] finish_owner_banded_reduce(attn): %s\n", ex.what());
                        return cudaErrorUnknown;
                    }
                    if (e != cudaSuccess) return e;
                } else if (use_wo_btx || use_wo_dtx) {
                    if (defer_attn && (e = fork_attn()) != cudaSuccess) return e;
                } else {
                    try {
                        if (defer_attn && (e = fork_attn()) != cudaSuccess) return e;
                        owner_ag = v2.ring->allreduce_stage_kick(attn_partial, total_rows, stream);
                        e = cudaGetLastError();
                    } catch (const std::exception& ex) {
                        fprintf(stderr, "[dsv41-batch] allreduce_stage_kick(attn): %s\n", ex.what());
                        return cudaErrorUnknown;
                    }
                    if (e != cudaSuccess) return e;
                }
                if (wp) w45_mark_layer(); // phase 5: attnred kick

                e = cudaStreamWaitEvent(stream, ev_mhc_join, 0);
                if (e != cudaSuccess) return e;
                e = v2.ring->allreduce_wait_mhc_post_collapse(
                    (use_wo_btx || use_wo_dtx) ? nullptr : attn_partial, h_buf_a, post_buf, comb_buf, h_buf_b,
                    pre_attn, lw.ffn_norm, x_norm, nullptr, -1, total_rows, stream,
                    preq_moe ? v2.dec_qfp8 : nullptr,
                    preq_moe ? v2.dec_qsc : nullptr, owner_ag, use_wo_btx);
                if (e != cudaSuccess) return e;
                if (wp) w45_mark_layer(); // phase 6: fused attnred+mhcp1
            } else {
                try {
                    if (defer_attn && (e = fork_attn()) != cudaSuccess) return e;
                    v2.ring->allreduce(attn_partial, attn_allred, total_rows, stream);
                    e = cudaGetLastError();
                } catch (const std::exception& ex) {
                    fprintf(stderr, "[dsv41-batch] allreduce(attn): %s\n", ex.what());
                    return cudaErrorUnknown;
                }
                if (e != cudaSuccess) return e;
                if (wp) w45_mark_layer(); // phase 5: attnred

                e = cudaStreamWaitEvent(stream, ev_mhc_join, 0);
                if (e != cudaSuccess) return e;
                e = nsa_state.mhc_post_and_next_collapse(
                    attn_allred, h_buf_a, post_buf, comb_buf, h_buf_b,
                    pre_attn, lw.ffn_norm, x_norm, nullptr, -1, total_rows, stream,
                    nullptr, preq_moe ? v2.dec_qfp8 : nullptr,
                    preq_moe ? v2.dec_qsc : nullptr);
                if (e != cudaSuccess) return e;
                if (wp) w45_mark_layer(); // phase 6: mhcp1
            }

            const bool defer_ffn = (w48_mhc_mask() & 2);
            auto fork_ffn = [&]() -> cudaError_t {
                cudaError_t e = cudaEventRecord(ev_mhc_fork, stream);
                if (e != cudaSuccess) return e;
                e = cudaStreamWaitEvent(mhc_stream, ev_mhc_fork, 0);
                if (e != cudaSuccess) return e;
                e = nsa_state.mhc_compute_coeffs(
                    h_buf_b, lw.mhc.hc_ffn_fn, lw.mhc.hc_ffn_scale, lw.mhc.hc_ffn_base,
                    pre_ffn, post_buf, comb_buf, total_rows, mhc_stream, true);
                if (e != cudaSuccess) return e;
                e = cudaEventRecord(ev_mhc_join, mhc_stream);
                if (e != cudaSuccess) return e;
                return cudaSuccess;
            };
            if (!defer_ffn && (e = fork_ffn()) != cudaSuccess) return e;

            // Shared packed decode MoE (one 552B weight pass for all rows).
            const bool use_moe_ob = use_fused_ar_mhc && can_v2_decode_moe_owner_bandov(total_rows, attn_partial);
            const bool use_moe_ra = use_fused_ar_mhc && !use_moe_ob && can_v2_decode_moe_redasync(total_rows, attn_partial);
            uint32_t moe_dtx_ctas = 0u;
            const bool use_moe_dtx = use_fused_ar_mhc && !use_moe_ob && !use_moe_ra &&
                                     can_w73_moe_direct_tx(total_rows, attn_partial, &moe_dtx_ctas);
            DecodeDirectTx moe_dtx{};
            if (use_moe_dtx) moe_dtx = v2.ring->make_direct_tx(total_rows, moe_dtx_ctas);
            v2_decode_moe_tc::DecodeRedAsync ra{};
            if (use_moe_ob || use_moe_ra) {
                try {
                    auto rh = use_moe_ob ? v2.ring->begin_owner_banded(total_rows, stream)
                                         : v2.ring->begin_decode_redasync(total_rows, stream);
                    ra.tx_s0 = rh.tx_s0;
                    ra.tx_s1 = rh.tx_s1;
                    ra.band_ready = rh.band_ready;
                    ra.band_cnt = rh.band_cnt;
                    ra.seq_ptr = rh.seq_ptr;
                    ra.token_ptr = rh.token_ptr;
                    ra.dflag_seq = rh.dflag_seq;
                    ra.active = 1;
                    ra.mode = use_moe_ob
                        ? ((dsv41_v2::detail::w73_owner_bandov_mode() == 6) ? 9 : 8)
                        : w73_moe_redasync_mode();
                    ra.rank = rh.rank;
                    e = cudaGetLastError();
                } catch (const std::exception& ex) {
                    fprintf(stderr, "[dsv41-batch] begin_%s(ffn): %s\n",
                            use_moe_ob ? "owner_banded" : "decode_redasync", ex.what());
                    return cudaErrorUnknown;
                }
                if (e != cudaSuccess) return e;
            }
            e = v2_decode_moe_layer(l, lw.moe, x_norm, total_rows, attn_partial, stream,
                                    preq_moe, (use_moe_ob || use_moe_ra) ? &ra : nullptr,
                                    use_moe_dtx ? &moe_dtx : nullptr);
            if (e != cudaSuccess) return e;
            if (wp) w45_mark_layer(); // phase 7: moe
            const int next_l = l + 1;
            if (use_fused_ar_mhc) {
                bool owner_ag_ffn = false;
                if (use_moe_ob) {
                    try {
                        if (defer_ffn && (e = fork_ffn()) != cudaSuccess) return e;
                        v2.ring->finish_owner_banded_reduce(attn_partial, total_rows, stream);
                        owner_ag_ffn = true;
                        e = cudaGetLastError();
                    } catch (const std::exception& ex) {
                        fprintf(stderr, "[dsv41-batch] finish_owner_banded_reduce(ffn): %s\n", ex.what());
                        return cudaErrorUnknown;
                    }
                    if (e != cudaSuccess) return e;
                } else if (use_moe_ra || use_moe_dtx) {
                    if (defer_ffn && (e = fork_ffn()) != cudaSuccess) return e;
                } else {
                    try {
                        if (defer_ffn && (e = fork_ffn()) != cudaSuccess) return e;
                        owner_ag_ffn = v2.ring->allreduce_stage_kick(attn_partial, total_rows, stream);
                        e = cudaGetLastError();
                    } catch (const std::exception& ex) {
                        fprintf(stderr, "[dsv41-batch] allreduce_stage_kick(ffn): %s\n", ex.what());
                        return cudaErrorUnknown;
                    }
                    if (e != cudaSuccess) return e;
                }
                if (wp) w45_mark_layer(); // phase 8: ffnred kick

                e = cudaStreamWaitEvent(stream, ev_mhc_join, 0);
                if (e != cudaSuccess) return e;
                const __nv_bfloat16* ffn_loc = use_moe_dtx ? nullptr : attn_partial;
                if (next_l < cfg.num_layers && !weights.layers[next_l].engram.active) {
                    const int tap_slot =
                        ((dspark_active || dspark16_active_) &&
                         (next_l == 37 || next_l == 38 || next_l == 39))
                            ? (next_l - 37) : -1;
                    const bool preq_next_qkv = w73_mhc2_qkv_q && v2.dec_qfp8 && v2.dec_qsc &&
                        total_rows <= 64 &&
                        !(weights.layers[next_l].attn.dec_fp4 && weights.layers[next_l].attn.dec_fp4->active);
                    e = v2.ring->allreduce_wait_mhc_post_collapse(
                        ffn_loc, h_buf_b, post_buf, comb_buf, h_buf_a,
                        pre_ffn, weights.layers[next_l].attn_norm, x_norm,
                        (tap_slot >= 0) ? d_verify_taps : nullptr, tap_slot,
                        total_rows, stream,
                        preq_next_qkv ? v2.dec_qfp8 : nullptr,
                        preq_next_qkv ? v2.dec_qsc : nullptr,
                        owner_ag_ffn, use_moe_ra);
                    if (e == cudaSuccess && preq_next_qkv) qkv_preq_ready = true;
                } else if (next_l == cfg.num_layers) {
                    e = v2.ring->allreduce_wait_mhc_post_collapse(
                        ffn_loc, h_buf_b, post_buf, comb_buf, h_buf_a,
                        pre_ffn, weights.final_norm, final_normed,
                        nullptr, -1, total_rows, stream, nullptr, nullptr,
                        owner_ag_ffn, use_moe_ra);
                } else {
                    e = v2.ring->allreduce_wait_mhc_post_collapse(
                        ffn_loc, h_buf_b, post_buf, comb_buf, h_buf_a,
                        nullptr, nullptr, nullptr,
                        nullptr, -1, total_rows, stream, nullptr, nullptr,
                        owner_ag_ffn, use_moe_ra);
                }
                if (e != cudaSuccess) return e;
                if (wp) w45_mark_layer(); // phase 9: fused ffnred+mhcp2
            } else {
                try {
                    if (defer_ffn && (e = fork_ffn()) != cudaSuccess) return e;
                    v2.ring->allreduce(attn_partial, ffn_allred, total_rows, stream);
                    e = cudaGetLastError();
                } catch (const std::exception& ex) {
                    fprintf(stderr, "[dsv41-batch] allreduce(ffn): %s\n", ex.what());
                    return cudaErrorUnknown;
                }
                if (e != cudaSuccess) return e;
                if (wp) w45_mark_layer(); // phase 8: ffnred

                e = cudaStreamWaitEvent(stream, ev_mhc_join, 0);
                if (e != cudaSuccess) return e;
                if (next_l < cfg.num_layers && !weights.layers[next_l].engram.active) {
                    const int tap_slot =
                        ((dspark_active || dspark16_active_) &&
                         (next_l == 37 || next_l == 38 || next_l == 39))
                            ? (next_l - 37) : -1;
                    e = nsa_state.mhc_post_and_next_collapse(
                        ffn_allred, h_buf_b, post_buf, comb_buf, h_buf_a,
                        pre_ffn, weights.layers[next_l].attn_norm, x_norm,
                        (tap_slot >= 0) ? d_verify_taps : nullptr, tap_slot,
                        total_rows, stream);
                } else if (next_l == cfg.num_layers) {
                    e = nsa_state.mhc_post_and_next_collapse(
                        ffn_allred, h_buf_b, post_buf, comb_buf, h_buf_a,
                        pre_ffn, weights.final_norm, final_normed,
                        nullptr, -1, total_rows, stream);
                } else {
                    e = nsa_state.mhc_post_expand(
                        ffn_allred, h_buf_b, post_buf, comb_buf, h_buf_a,
                        total_rows, stream);
                }
                if (e != cudaSuccess) return e;
                if (wp) w45_mark_layer(); // phase 9: mhcp2
            }

            // Wave 66: kick seed_scratch immediately after L38 writes tap_slot=2 (next_l==39)
            // so 100% of 86.5 MB seed_scratch hides behind all of L39 + lm_head!
            if (do_seed_ov && !seed_ov_kicked && next_l == 39 &&
                next_l < cfg.num_layers && !weights.layers[next_l].engram.active) {
                e = kick_seed_ov();
                if (e != cudaSuccess) return e;
            }
            float* old_cur = pre_cur;
            float* old_attn = pre_attn;
            pre_cur = pre_ffn;
            pre_attn = old_cur;
            pre_ffn = old_attn;
        }
        if (cfg.num_layers == 0) {
            e = nsa_state.mhc_collapse_rmsnorm(
                h_buf_a, pre_cur, weights.final_norm, final_normed, total_rows, stream);
            if (e != cudaSuccess) return e;
        }
        // Wave 50 Lever 3A / Wave 66: fallback kick if num_layers < 40 or L39 has engram.
        if (do_seed_ov && !seed_ov_kicked) {
            e = kick_seed_ov();
            if (e != cudaSuccess) return e;
        }
        if (any_filtered) {
            if (wp) w45_mark_layer(); // head top1 end (deferred outside graph)
            if (do_seed_ov) {
                e = cudaStreamWaitEvent(stream, sov.ev_done, 0);
            }
            if (wp) {
                w45_mark_layer(); // head allmax end
                w45p.body_active = false;
            }
            return e;
        }
        if (any_noisy) {
            e = sample_head_batch(total_rows);
            if (wp) w45_mark_layer(); // head top1 end
            if (do_seed_ov && e == cudaSuccess) {
                e = cudaStreamWaitEvent(stream, sov.ev_done, 0);
            }
            if (wp) {
                w45_mark_layer(); // head allmax end
                w45p.body_active = false;
            }
            return e;
        }
        if (cfg.head_screen && l2_head_screen.active()) {
            for (int offset = 0; offset < total_rows; offset += 64) {
                const int rows = std::min(64, total_rows - offset);
                e = l2_head_screen.top1(final_normed + (size_t)offset * HIDDEN_DIM,
                                        d_local_top1 + offset, rows, stream);
                if (e != cudaSuccess) return e;
            }
        } else if (!cfg.head_screen && weights.lm_head_bf16_tp && total_rows > 16) {
            e = head_top1_bf16(final_normed, weights.lm_head_bf16_tp,
                               tp_vocab_shard(cfg.tp_size), logits_scratch,
                               d_local_top1, total_rows, vocab_offset,
                               valid_rows_shard, stream);
            if (e != cudaSuccess) return e;
        } else {
            // Wave 52: extended head_screen handles M<=64 in one weight pass.
            const int head_chunk = cfg.head_screen ? 64 : 16;
            for (int offset = 0; offset < total_rows; offset += head_chunk) {
                const int rows = std::min(head_chunk, total_rows - offset);
                if (cfg.head_screen) {
                    static const bool w69_batch_head_glb = []() {
                        const char* v = std::getenv("DSV41_W69_BATCH_HEAD_GLB");
                        return !(v && v[0] == '0' && !v[1]);
                    }();
                    if (w69_batch_head_glb && (w57_head_gmax() || w60_head_pca_glb()) &&
                        v2_enabled && v2.ring) {
                        e = head_screen.screen_tighten(final_normed + (size_t)offset * HIDDEN_DIM,
                                                       d_local_top1 + offset, rows, stream);
                        if (e == cudaSuccess)
                            e = v2_allmax_top1(d_local_top1 + offset, d_global_top1 + offset, rows, stream);
                        if (e == cudaSuccess)
                            e = head_screen.collect_refine(final_normed + (size_t)offset * HIDDEN_DIM,
                                                           d_global_top1 + offset, d_local_top1 + offset, rows, stream);
                    } else {
                        e = head_screen.top1(final_normed + offset * HIDDEN_DIM,
                                             d_local_top1 + offset, rows, stream);
                    }
                } else if (weights.lm_head_bf16_tp) {
                    e = head_top1_bf16(
                        final_normed + offset * HIDDEN_DIM, weights.lm_head_bf16_tp,
                        tp_vocab_shard(cfg.tp_size), logits_scratch,
                        d_local_top1 + offset, rows, vocab_offset,
                        valid_rows_shard, stream);
                } else {
                    e = fp8_ws.head_top1(
                        final_normed + offset * HIDDEN_DIM, weights.lm_head_tp,
                        logits_scratch, d_local_top1 + offset, rows,
                        vocab_offset, valid_rows_shard, stream);
                }
                if (e != cudaSuccess) return e;
            }
        }
        if (wp) w45_mark_layer(); // head top1 end
        e = v2_allmax_top1(d_local_top1, d_global_top1, total_rows, stream);
        if (do_seed_ov && e == cudaSuccess) {
            e = cudaStreamWaitEvent(stream, sov.ev_done, 0);
        }
        if (wp) {
            w45_mark_layer(); // head allmax end
            w45p.body_active = false;
        }
        return e;
    };

    // Wave 50 Lever 3A: ensure isolated seed_scratch workspace exists outside capture.
    // Wave 70: skip full-M overlapped seed_scratch when DSV41_W70_SELECTIVE_SEED=1
    // (post-accept selective seed runs only on committed rows, saving 35-42% GEMM work).
    const bool seed_ov_fp4 = w73_seed_ov_fp4_enabled();
    if ((seed_ov_fp4 || !w70_selective_seed_enabled()) && batch_seed_overlap_enabled() && dspark_active &&
        !dspark16_active_ && total_rows <= WINDOW_SIZE) {
        auto& sov = batch_seed_ov();
        if (!sov.init_tried) {
            sov.init_tried = true;
            if (dspark.ensure_seed_overlap_ready(batch_max_) == cudaSuccess &&
                cudaEventCreateWithFlags(&sov.ev_taps, cudaEventDisableTiming) == cudaSuccess &&
                cudaEventCreateWithFlags(&sov.ev_done, cudaEventDisableTiming) == cudaSuccess) {
                sov.ready = true;
            }
        }
        if (seed_ov_fp4 && sov.ready) {
            (void)dspark.ensure_seed_fp4_ready(weights, stream);
        }
    }
    const bool seed_ov_ran = (seed_ov_fp4 || !w70_selective_seed_enabled()) && batch_seed_overlap_enabled() &&
                             dspark_active && !dspark16_active_ && batch_seed_ov().ready &&
                             total_rows <= WINDOW_SIZE && d_verify_taps &&
                             dspark.seed_scratch_buf() && dspark.seed_overlap_stream();

    if (!no_graph && !ge) {
        const int saved_tma_min = v2.dec_tma_min_m;
        // Identical-stream batches route to few experts: TMA W13 tile (128 rows)
        // wins big. All other batches use the scalar path (set via dec_tma_min_m).
        const int eff_tma_min = identical_streams ? 8
            : (std::getenv("DSV41_V2_DEC_TMA_MIN_M") ? saved_tma_min : 1024);
        // Prebuild TMA W2 descriptors outside capture.
        if (total_rows >= eff_tma_min) {
            const int rows_pad = (total_rows + 3) & ~3;
            for (int l = 0; l < cfg.num_layers && l < NUM_LAYERS; ++l) {
                if (l < int(v2.decode_ready.size()) && v2.decode_ready[l]) {
                    if (!v2_dec_w2maps_for(l, weights.layers[l].moe.routed.w2_weight, rows_pad))
                        return false;
                }
            }
        }
        if (!cuda_ok(cudaStreamSynchronize(stream), "batch pre-capture sync"))
            return false;
        reclaim_graphs();
        const double build_start = now_ms();
        if (batch_graphs_.size() >= 128) {
            if (batch_graphs_.front().exec) cudaGraphExecDestroy(batch_graphs_.front().exec);
            batch_graphs_.erase(batch_graphs_.begin());
        }
        v2.dec_tma_min_m = eff_tma_min;
        cudaError_t cap = cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
        if (cap != cudaSuccess) {
            fprintf(stderr, "[dsv41-batch] begin capture error: %s\n",
                    cudaGetErrorString(cap));
            v2.dec_tma_min_m = saved_tma_min; return false;
        }
        cudaError_t body_err = run_body();
        cudaGraph_t g = nullptr;
        cudaError_t end_err = cudaStreamEndCapture(stream, &g);
        v2.dec_tma_min_m = saved_tma_min;
        if (body_err != cudaSuccess) {
            fprintf(stderr, "[dsv41-batch] batch body error: %s (B=%d M=%d noisy=%d filt=%d)\n",
                    cudaGetErrorString(body_err), n_act, total_rows, int(any_noisy), int(any_filtered));
            if (g) cudaGraphDestroy(g);
            return false;
        }
        if (end_err != cudaSuccess) {
            fprintf(stderr, "[dsv41-batch] batch capture error: %s\n",
                    cudaGetErrorString(end_err));
            if (g) cudaGraphDestroy(g);
            return false;
        }
        cudaGraphExec_t exec = nullptr;
        const long mem_before = mem_available_mib();
        cudaError_t inst = cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0);
        cudaGraphDestroy(g);
        if (inst != cudaSuccess) return false;
        BatchGraphEntry ent;
        ent.sig = sig;
        ent.exec = exec;
        ent.n_slots = n_act;
        ent.total_rows = total_rows;
        for (const auto& a : act) {
            ent.banks.push_back(a.bank);
            ent.rows.push_back(a.rows);
            ent.row_offsets.push_back(a.row_offset);
        }
        batch_graphs_.push_back(std::move(ent));
        log_graph_memory("batch-verify", n_act, total_rows, batch_graphs_.size(), mem_before,
                         now_ms() - build_start);
        ge = &batch_graphs_.back();
    }
    if (ge) ge->last_use = ++graph_clock_;
    if (no_graph) {
        cudaError_t br = run_body();
        if (br != cudaSuccess) {
            fprintf(stderr, "[dsv41-batch] no-graph body error: %s\n",
                    cudaGetErrorString(br));
            return false;
        }
    } else if (!cuda_ok(cudaGraphLaunch(ge->exec, stream), "batch graph launch")) return false;
    Top1Pair* h_top1 = h_global_top1;
    if (any_filtered) {
        uint64_t b_seeds[MAX_VERIFY_ROWS];
        uint32_t b_pos1[MAX_VERIFY_ROWS];
        float    b_temps[MAX_VERIFY_ROWS];
        float    b_top_ps[MAX_VERIFY_ROWS];
        int      b_top_ks[MAX_VERIFY_ROWS];
        for (const auto& a : act) {
            const DeviceStepState& hs = steps_host[size_t(a.bank)];
            for (int r = 0; r < a.rows; ++r) {
                const int m = a.row_offset + r;
                b_seeds[m]  = a.seed;
                b_pos1[m]   = uint32_t(hs.positions[r] + 1);
                b_temps[m]  = a.temperature;
                b_top_ps[m] = a.top_p;
                b_top_ks[m] = a.top_k;
            }
        }
        if (!cuda_ok(sample_head_filtered(total_rows, b_seeds, b_pos1, b_temps, b_top_ps, b_top_ks),
                     "batch verify filtered sample"))
            return false;
        if (!comm.check_health()) return false;
    } else {
        if (!cuda_ok(cudaMemcpyAsync(h_top1, d_global_top1,
                                     (size_t)total_rows * sizeof(Top1Pair),
                                     cudaMemcpyDeviceToHost, stream),
                     "batch top1 D2H")) return false;
        const cudaError_t sync_err = cudaStreamSynchronize(stream);
        if (!comm.check_health() || !cuda_ok(sync_err, "batch verify sync")) return false;
    }
    const double t_bf_graph = btime ? now_ms() : 0.0;
    if (do_lprof && w45p.enabled) w45_prof_report(n_act, total_rows);

    std::vector<int32_t> top1_tokens(size_t(total_rows), 0);
    for (int r = 0; r < total_rows; ++r) top1_tokens[size_t(r)] = h_top1[r].token_id;

    // Build outcomes in plan order (cmd slot order) via lossless tree verifier.
    const batch::BatchDecodePlan vplan = batch::plan_from_decode_cmd(cmd);
    outcomes.reserve(vplan.slots.size());
    int32_t acc_row_ids[batch::kMaxBatch][batch::kMaxRowsPerSlot] = {};
    for (size_t i = 0; i < vplan.slots.size() && i < size_t(batch::kMaxBatch); ++i) {
        const auto& sp = vplan.slots[i];
        if (sp.row_offset + sp.rows > total_rows) return false;
        outcomes.push_back(batch::verify_tree_slot(sp, sp.tree,
                                                   top1_tokens.data() + sp.row_offset,
                                                   acc_row_ids[i]));
    }

    // Commit each bank independently (tree-aware!) + seed its MTP rings.
    DSpark16SeedItem d16_seed_items[batch::kMaxBatch] = {};
    int n_d16_seed = 0;
    bool any_non_contig = false;
    for (size_t i = 0; i < act.size() && i < outcomes.size(); ++i) {
        const ActiveSlot& a = act[i];
        batch::DecodeOutcome& o = outcomes[i];
        for (int k = 0; k < o.accepted_rows; ++k) {
            if (acc_row_ids[i][k] != k) { any_non_contig = true; break; }
        }
        batch_bind_bank(a.bank);
        cudaError_t ce = nsa_state.commit_verified_tree(a.pos, acc_row_ids[i], o.accepted_rows, stream);
        if (!cuda_ok(ce, "batch commit_verified_tree")) {
            batch_unbind_bank(a.bank);
            return false;
        }
        engram.commit_tokens_host(o.accepted_tokens, a.pos, o.accepted_rows, stream);
        for (int r = 0; r < o.accepted_rows; ++r) host_seq.push_back(o.accepted_tokens[r]);
        // Wave 61-B: deterministic opt-in thinking budget & loop guard (identical across all 4 TP ranks).
        {
            auto& bc_tg = batch_ctx_[size_t(a.bank)];
            const int req_mt = a.max_think_tokens > 0 ? a.max_think_tokens : bc_tg.max_think_tokens;
            const auto& env_tg = dsv41_think_guard_env_cfg();
            if (req_mt > 0 || env_tg.max_think_toks > 0 || env_tg.loop_break) {
                for (int r = 0; r < o.accepted_rows; ++r) bc_tg.think_st.observe(o.accepted_tokens[r]);
                const int gen_start = std::max(0, std::min(bc_tg.prompt_len, int(host_seq.size())));
                const int gen_len = int(host_seq.size()) - gen_start;
                const char* why = (gen_len > 0)
                    ? detect_dsv41_think_guard(
                          host_seq.data() + gen_start, gen_len,
                          bc_tg.think_st.in_think, bc_tg.think_st.toks_cur, bc_tg.think_st.toks_total,
                          bc_tg.think_st.breaks_cnt, req_mt)
                    : nullptr;
                const bool bonus_is_eos = !(a.flags & batch::kPlanFlagIgnoreEos) &&
                                          o.bonus_token == EOS_TOKEN_ID;
                if (why && !bonus_is_eos && o.bonus_token != THINK_CLOSE_TOKEN_ID) {
                    if (cfg.tp_rank == 0) {
                        fprintf(stderr, "[dsv41-think-guard] bank=%d break=%s cur=%d total=%d cap=%d\n",
                                a.bank, why, bc_tg.think_st.toks_cur, bc_tg.think_st.toks_total, req_mt);
                        std::fflush(stderr);
                    }
                    o.bonus_token = THINK_CLOSE_TOKEN_ID;
                    bc_tg.think_st.breaks_cnt++;
                }
            }
        }
        batch_sam_commit_bank(a.bank, host_seq);
        if (cfg.tp_rank == 0 && batch_shared_sam_enabled() && o.accepted_rows > 0) {
            batch_shared_sam().append(a.bank, o.accepted_tokens, o.accepted_rows);
        }
        if (dspark16_active_) {
            dspark16_router_observe(a.bank, o.accepted_tokens, o.accepted_rows);
            const bool want_seed = (a.flags & batch::kPlanFlagUseDspark) &&
                                   a.temperature == 0.0f && o.accepted_rows > 0;
            if (want_seed && a.bank >= 0 && a.bank < batch::kMaxBatch) {
                const int slot = a.bank;
                const int off = o.accepted_rows > 256 ? o.accepted_rows - 256 : 0;
                const int n = o.accepted_rows - off;
                int32_t* hp = h_dspark16_tok_in_ + (size_t)slot * 256;
                int32_t* dp = d_dspark16_tok_in_ + (size_t)slot * 256;
                std::memcpy(hp, o.accepted_tokens + off, (size_t)n * sizeof(int32_t));
                cudaError_t te = cudaMemcpyAsync(dp, hp, (size_t)n * sizeof(int32_t),
                                                 cudaMemcpyHostToDevice, stream);
                if (!cuda_ok(te, "batch dspark16 token H2D")) {
                    batch_unbind_bank(a.bank);
                    return false;
                }
                DSpark16SeedItem& it = d16_seed_items[n_d16_seed++];
                it.bank = a.bank;
                it.domain_id = bank_domain_[size_t(a.bank)];
                it.taps_bf16 = d_verify_taps + ((size_t)a.row_offset + (size_t)off) * 15360;
                it.tok_ids = dp;
                it.start_pos = a.pos + off;
                it.n_rows = n;
            }
        }
        // Wave 37B: MTP ring seeding is batched below (one main_proj GEMM).
        auto& c = batch_ctx_[size_t(a.bank)];
        c.pos = a.pos + o.accepted_rows;
        c.anchor_pos = c.pos - 1;
        c.anchor = o.bonus_token;
        c.live_length = 0;
        anchor_token = o.bonus_token;
        batch_unbind_bank(a.bank);
        c.pos = a.pos + o.accepted_rows;
        c.anchor_pos = c.pos - 1;
    }
    if (dspark16_active_ && n_d16_seed > 0) {
        cudaError_t se = dspark16_.seed_anchors_batch(d16_seed_items, n_d16_seed, stream);
        if (!cuda_ok(se, "batch dspark16 seed_anchors_batch")) return false;
    }
    const double t_bf_commit = btime ? now_ms() : 0.0;
    // Wave 37B: one batched MTP ring seed for all committed slots.
    // DSV41_BATCH_K=0 skips seeding entirely (no draft phase uses the rings).
    {
        int k_uniform = 0;
        bool any_slot_uses_dspark = false;
        for (const auto& a : act) {
            k_uniform = std::max(k_uniform, a.rows - 1);
            if ((a.flags & batch::kPlanFlagUseDspark) && a.pos >= 2)
                any_slot_uses_dspark = true;
        }
        static const bool drafting_disabled = []() {
            auto first_is_zero = [](const char* e) {
                if (!e || !*e) return false;
                while (*e == ' ' || *e == ',' || *e == '\t') ++e;
                return *e == '0' && (e[1] == ',' || e[1] == '\0' || e[1] == ' ');
            };
            return first_is_zero(std::getenv("DSV41_BATCH_K")) ||
                   first_is_zero(std::getenv("DSV41_BATCH_K_TABLE"));
        }();
        if (dspark_active && !dspark16_active_ &&
            ((any_slot_uses_dspark && !drafting_disabled) || k_uniform > 0)) {
            if (seed_ov_ran) {
                DSparkTp3Drafter::SeedScatterItem items[WINDOW_SIZE * 2];
                int n_items = 0;
                for (size_t i = 0; i < act.size() && i < outcomes.size(); ++i) {
                    const ActiveSlot& a = act[i];
                    const int acc_n = outcomes[i].accepted_rows;
                    for (int k = 0; k < acc_n && n_items < WINDOW_SIZE * 2; ++k) {
                        items[n_items++] = DSparkTp3Drafter::SeedScatterItem{
                            a.row_offset + acc_row_ids[i][k],
                            a.pos + k,
                            a.bank};
                    }
                }
                cudaError_t se = dspark.scatter_seed_scratch_batch(
                    dspark.seed_scratch_buf(), items, n_items, total_rows, nsa_state, stream);
                if (!cuda_ok(se, "batch scatter_seed_scratch_batch")) return false;
            } else if (any_non_contig && total_rows <= WINDOW_SIZE &&
                       dspark.ensure_seed_overlap_ready(batch_max_) == cudaSuccess &&
                       dspark.seed_scratch_buf()) {
                DSparkTp3Drafter::SeedScatterItem items[WINDOW_SIZE * 2];
                int32_t src_rows[WINDOW_SIZE * 2];
                int n_items = 0;
                for (size_t i = 0; i < act.size() && i < outcomes.size(); ++i) {
                    const ActiveSlot& a = act[i];
                    const int acc_n = outcomes[i].accepted_rows;
                    for (int k = 0; k < acc_n && n_items < WINDOW_SIZE * 2; ++k) {
                        const int src_r = a.row_offset + acc_row_ids[i][k];
                        src_rows[n_items] = src_r;
                        items[n_items] = DSparkTp3Drafter::SeedScatterItem{
                            src_r, a.pos + k, a.bank};
                        ++n_items;
                    }
                }
                if (w70_selective_seed_enabled() && n_items > 0 && n_items <= MAX_VERIFY_ROWS &&
                    d_accepted_rows && d_tail_taps) {
                    // Wave 70: gather ONLY the committed (accepted) rows and project with
                    // batch main_proj_fp4 (skips 35-42% rejected speculative rows!).
                    if (!cuda_ok(cudaMemcpyAsync(d_accepted_rows, src_rows,
                                                 (size_t)n_items * sizeof(int32_t),
                                                 cudaMemcpyHostToDevice, stream),
                                 "batch selective seed_rows H2D")) return false;
                    k_gather_accepted_taps<<<n_items, 256, 0, stream>>>(
                        d_verify_taps, d_tail_taps, d_accepted_rows, n_items);
                    if (!cuda_ok(cudaGetLastError(), "batch selective gather_accepted_taps"))
                        return false;
                    struct W70SeedFp4Guard {
                        bool old = dsv41_w70_seed_use_fp4;
                        ~W70SeedFp4Guard() { dsv41_w70_seed_use_fp4 = old; }
                    } seed_fp4_guard;
                    static const bool w69_seed_fp4 = [] {
                        const char* v = std::getenv("DSV41_W69_BATCH_SEED_FP4");
                        return !(v && *v && std::atoi(v) == 0);
                    }();
                    dsv41_w70_seed_use_fp4 = w69_seed_fp4;
                    cudaError_t se = dspark.seed_scratch(
                        d_tail_taps, weights, dspark.seed_scratch_buf(), n_items, stream);
                    if (!cuda_ok(se, "batch selective seed_scratch")) return false;
                    for (int k = 0; k < n_items; ++k) items[k].row_idx = k;
                    se = dspark.scatter_seed_scratch_batch(
                        dspark.seed_scratch_buf(), items, n_items, n_items, nsa_state, stream);
                    if (!cuda_ok(se, "batch selective scatter_seed_scratch_batch")) return false;
                } else {
                    // Non-contiguous tree fallback when DSV41_SEED_OVERLAP=0 / selective off.
                    cudaError_t se = dspark.seed_scratch(
                        d_verify_taps, weights, dspark.seed_scratch_buf(), total_rows, stream);
                    if (!cuda_ok(se, "batch seed_scratch(tree fallback)")) return false;
                    se = dspark.scatter_seed_scratch_batch(
                        dspark.seed_scratch_buf(), items, n_items, total_rows, nsa_state, stream);
                    if (!cuda_ok(se, "batch scatter_seed_scratch_batch(tree fallback)")) return false;
                }
            } else {
                const int n_seed = int(act.size());
                int32_t seed_banks[batch::kMaxBatch] = {};
                const __nv_bfloat16* seed_taps[batch::kMaxBatch] = {};
                int32_t seed_pos[batch::kMaxBatch] = {};
                int32_t seed_rows[batch::kMaxBatch] = {};
                int ns = 0;
                for (size_t i = 0; i < act.size() && i < outcomes.size(); ++i) {
                    const ActiveSlot& a = act[i];
                    seed_banks[ns] = a.bank;
                    seed_taps[ns] = d_verify_taps + (size_t)a.row_offset * 15360;
                    seed_pos[ns] = a.pos;
                    seed_rows[ns] = outcomes[i].accepted_rows;
                    ++ns;
                }
                (void)n_seed;
                cudaError_t se = ns > 0
                    ? dspark.seed_rings_batch(ns, seed_banks, seed_taps, seed_pos, seed_rows,
                                              weights, nsa_state, fp8_ws, stream)
                    : cudaSuccess;
                if (!cuda_ok(se, "batch seed_rings_batch")) return false;
            }
        }
    }
    // Wave 50 Lever 3B: lockstep post-commit pre-draft (2->1 TCP broadcast/round!).
    // All 4 ranks deterministically see the same cmd.pad[0], accepted_rows, and bonus_token.
    if ((uint32_t(cmd.pad[0]) & batch::kBatchCmdFlagPreDraftNext) != 0) {
        const int next_rows_mtp = int((uint32_t(cmd.pad[0]) >> 8) & 0xffu);
        if (next_rows_mtp >= 1 && next_rows_mtp <= batch::kMaxDraftPerSlot && !dspark16_active_) {
            batch::BatchStepCmd pre_cmd{};
            pre_cmd.magic = batch::kBatchCmdMagic;
            pre_cmd.op = batch::kBatchOpDraft;
            pre_cmd.epoch = cmd.epoch;
            pre_cmd.n_slots = uint32_t(act.size());
            pre_cmd.total_rows = 0;
            bool pre_ok = true;
            auto& pds = batch_pre_draft();
            pds.valid = false;
            for (size_t i = 0; i < act.size() && i < outcomes.size(); ++i) {
                const ActiveSlot& a = act[i];
                const auto& o = outcomes[i];
                batch::BatchSlotPlan& sp = pre_cmd.slots[i];
                sp.active = 1;
                sp.bank = a.bank;
                sp.pos = a.pos + o.accepted_rows;
                sp.rows = 1 + next_rows_mtp;
                sp.valid_drafts = next_rows_mtp;
                sp.anchor_token = o.bonus_token;
                sp.flags = a.flags;
                sp.temperature = a.temperature;
                sp.top_p = a.top_p;
                sp.top_k = a.top_k;
                sp.seed = a.seed;
                if (!(sp.flags & batch::kPlanFlagUseDspark) ||
                    sp.pos < 2 || sp.anchor_token < 0 || sp.anchor_token >= VOCAB_SIZE) {
                    pre_ok = false;
                }
                pds.banks[i] = sp.bank;
                pds.anchors[i] = sp.anchor_token;
                pds.pos[i] = sp.pos;
                pds.seeds[i] = sp.seed;
                pds.temps[i] = sp.temperature;
                pds.top_ps[i] = sp.top_p;
                pds.top_ks[i] = sp.top_k;
            }
            if (pre_ok) {
                batch::finalize_batch_cmd(pre_cmd);
                if (!batch_draft_worker(pre_cmd)) return false;
                pds.valid = true;
                pds.n_slots = int(act.size());
                pds.rows_mtp = next_rows_mtp;
            }
        }
    }
    if (btime && cfg.tp_rank == 0) {
        const double t_bf_end = now_ms();
        static int bt_n = 0;
        static double bt_h2d = 0, bt_eng = 0, bt_gr = 0, bt_cm = 0, bt_sd = 0, bt_tot = 0, bt_acc = 0;
        int acc_sum = 0;
        for (const auto& o : outcomes) acc_sum += o.accepted_rows;
        bt_h2d += (t_bf_h2d - t_bf0);
        bt_eng += (t_bf_eng - t_bf_h2d);
        bt_gr  += (t_bf_graph - t_bf_eng);
        bt_cm  += (t_bf_commit - t_bf_graph);
        bt_sd  += (t_bf_end - t_bf_commit);
        bt_tot += (t_bf_end - t_bf0);
        bt_acc += acc_sum;
        if (++bt_n % 16 == 0) {
            fprintf(stderr, "[BATCH_TIME r=0 B=%d M=%d n=16] h2d=%.2f eng=%.2f graph=%.2f commit=%.2f seed=%.2f tot=%.2f ms | acc=%.2f/rnd (%.1f tok/s)\n",
                    n_act, total_rows, bt_h2d/16, bt_eng/16, bt_gr/16, bt_cm/16, bt_sd/16, bt_tot/16,
                    bt_acc/16, (bt_acc / std::max(bt_tot, 1e-3)) * 1000.0);
            bt_h2d = bt_eng = bt_gr = bt_cm = bt_sd = bt_tot = bt_acc = 0;
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// Ranks 1..3 worker step for BatchStepCmd messages.
// ---------------------------------------------------------------------------
bool batch_worker_step(const batch::BatchStepCmd& cmd) {
    if (!batch::validate_batch_cmd(cmd)) return false;
    if (cmd.op == batch::kBatchOpStop) return false;
    if (cmd.op == batch::kBatchOpDraft) return batch_draft_worker(cmd);
    if (cmd.op == batch::kBatchOpDecode || cmd.op == batch::kBatchOpDraftAndDecode) {
        std::vector<batch::DecodeOutcome> out;
        return batch_decode_forward(cmd, out);
    }
    if (cmd.op == batch::kBatchOpRetire) return true;
    if (cmd.op == batch::kBatchOpPrefillPacked || cmd.op == batch::kBatchOpPrefillPackedChunk) {
        int total = 0;
        for (int i = 0; i < int(cmd.n_slots) && i < batch::kMaxBatch; ++i)
            if (cmd.slots[i].active) total += int(cmd.slots[i].rows);
        if (total <= 0) return false;
        std::vector<int32_t> toks((size_t)total);
        if (!comm.broadcast_prefill_tokens(toks.data(), total)) return false;
        std::vector<int32_t> anchors;
        return batch_run_packed_short_prefill(cmd, toks.data(), anchors);
    }
    if (cmd.op == batch::kBatchOpWarm) {
        for (int i = 0; i < int(cmd.n_slots) && i < batch::kMaxBatch; ++i) {
            if (!cmd.slots[i].active) continue;
            const int mt = (i < 10) ? int(cmd.pad[i]) : 0;
            if (!batch_warm_restore_local(cmd.slots[i], nullptr, mt)) return false;
        }
        return true;
    }
    return false;
}

// ---------------------------------------------------------------------------
// Rank-0 scheduler loop: admits queued requests with one prefill chunk per
// round, streams the first anchor immediately, runs the untouched B=1
// fast-path decode_loop when only one stream is active, and packs B>=2
// streams into shared-weights batched verify rounds.
// ---------------------------------------------------------------------------
void run_batch_service_impl(std::atomic<bool>* stop_flag) {
    if (!batch_mode_ || !batch_queue_) return;
    batch_stop_ = stop_flag;
    batch::SchedulerConfig scfg;
    scfg.max_batch = batch_max_;
    scfg.max_packed_rows = std::min(batch::kMaxPackedRows, v2_decode_moe::MaxM);
    scfg.max_seq_len = cfg.max_seq_len;
    scfg.batch_slot_cap = batch::batch_slot_cap_default();
    scfg.prefill_chunk_rows = std::min(batch::kMaxPromptChunk,
                                       std::max(1, std::min(slice_size, chunk_size)));
    scfg.interleave_chunk_rows = batch::batch_interleave_chunk_default();
    {
        const char* pk = std::getenv("DSV41_BATCH_PACKED_PREFILL");
        const bool pk_on = !(pk && std::atoi(pk) == 0);
        scfg.packed_short_prefill = pk_on && v2_enabled && v2.ring && v2.weights_packed &&
                                    cfg.num_layers == NUM_LAYERS && comm.sp4() &&
                                    v2.rank_map.balanced;
        scfg.packed_chunk_prefill = scfg.packed_short_prefill && w70_c4_packed_chunk_enabled() &&
                                    v2.cap >= 16384 && v2.local_cap >= 4096 && !checkpoint_prefill;
        if (const char* pm = std::getenv("DSV41_W70_C4_PACKED_MAX_M")) {
            const int v = std::atoi(pm);
            if (v >= 4096) scfg.packed_chunk_max_total = std::min(v, v2.cap);
        } else {
            scfg.packed_chunk_max_total = std::min(16384, v2.cap);
        }
    }
    const int packed_coalesce_ms = []() {
        const char* e = std::getenv("DSV41_PACKED_COALESCE_MS");
        if (e && *e) return std::max(0, std::min(50, std::atoi(e)));
        return w70_smart_coalesce_enabled() ? 20 : 8;
    }();
    const int coalesce_solo_ms = []() {
        const char* e = std::getenv("DSV41_W70_COALESCE_SOLO_MS");
        return (e && *e) ? std::max(0, std::min(50, std::atoi(e))) : 8;
    }();
    const int coalesce_settle_ms = []() {
        const char* e = std::getenv("DSV41_W70_COALESCE_SETTLE_MS");
        return (e && *e) ? std::max(1, std::min(50, std::atoi(e))) : 10;
    }();
    batch::BatchScheduler sched(scfg);
    uint32_t epoch = 1;
    auto vnow = []() -> int64_t { return int64_t(now_ms()); };

    while (true) {
        if (stop_flag && stop_flag->load(std::memory_order_acquire)) {
            sched.cancel_all(vnow());
            while (batch_queue_->try_pop()) {}
            for (auto& c : batch_ctx_) { c.active = false; c.request.reset(); }
            break;
        }
        if (sched.active_count() == 0 && batch_queue_->empty()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
            continue;
        }
        // FIX A/C + Wave 62: exact warm replay routes through exclusive replay
        // once idle; growing multi-turn partial prefix hits skip the packed
        // coalesce sleep and admit directly onto their cached bank.
        bool head_has_partial_prefix = false;
        if (sched.active_count() == 0 && !batch_queue_->empty()) {
            batch::RequestPtr head = batch_queue_->peek();
            if (head && !head->exclusive &&
                (head->cfg.chat_top_logprobs >= 0 || head->cfg.echo_logprobs)) {
                head->exclusive = true;
            }
            if (head && !head->exclusive && head->cfg.prefix_cache) {
                if (batch_prefix_request_hit(*head) || batch_find_warm_bank(*head) >= 0) {
                    head->exclusive = true;
                } else {
                    int pk = 0, ps = 0;
                    if (batch_find_prefix_bank(*head, sched, pk, ps) >= 0)
                        head_has_partial_prefix = true;
                }
            }
            // Brief coalesce window on idle short-prompt arrival so simultaneous
            // C2/C4/C8 bursts pack into a single shared-weights prefill wave.
            // Wave 70: smart burst-aware coalesce (20ms cap, 8ms solo grace so B=1
            // TTFT never regresses, early exit once full batch arrives or burst settles).
            if (scfg.packed_short_prefill && packed_coalesce_ms > 0 && head &&
                !head->exclusive && !head_has_partial_prefix &&
                head->prompt_len <= scfg.packed_short_max_prompt &&
                batch_queue_->size() < size_t(scfg.max_batch)) {
                const int64_t t_wait0 = vnow();
                if (w70_smart_coalesce_enabled()) {
                    size_t last_q = batch_queue_->size();
                    int64_t t_last_grow = t_wait0;
                    while (true) {
                        const size_t cur_q = batch_queue_->size();
                        if (cur_q >= size_t(scfg.max_batch)) break;
                        const int64_t now = vnow();
                        if (cur_q > last_q) {
                            last_q = cur_q;
                            t_last_grow = now;
                        }
                        if ((now - t_wait0) >= packed_coalesce_ms) break;
                        if (cur_q <= 1 && (now - t_wait0) >= coalesce_solo_ms) break;
                        if (cur_q >= 2 && (now - t_last_grow) >= coalesce_settle_ms) break;
                        std::this_thread::sleep_for(std::chrono::milliseconds(1));
                    }
                } else {
                    while (batch_queue_->size() < size_t(scfg.max_batch) &&
                           (vnow() - t_wait0) < packed_coalesce_ms) {
                        std::this_thread::sleep_for(std::chrono::milliseconds(1));
                    }
                }
            }
        }
        batch::RoundDecision d;
        bool admitted_prefix = false;
        if (sched.can_admit_new_now() && !batch_queue_->empty()) {
            batch::RequestPtr head = batch_queue_->peek();
            if (head && !head->exclusive && head->cfg.prefix_cache) {
                int pkeep = 0, psrc = 0;
                const int pb = batch_find_prefix_bank(*head, sched, pkeep, psrc);
                if (pb >= 0) {
                    d = sched.admit_with_prefix(batch_queue_.get(), pb, pkeep, psrc, vnow());
                    admitted_prefix = (d.kind == batch::RoundDecision::kAdmitChunk);
                }
            }
        }
        if (!admitted_prefix) {
            uint32_t protected_banks = 0;
            for (int b = 0; b < batch_max_ && b < batch::kMaxBatch; ++b) {
                if (batch_warm_valid_[b] || batch_live_valid_[b])
                    protected_banks |= (1u << b);
            }
            d = sched.next_round(batch_queue_.get(), epoch++, vnow(), protected_banks);
        }
        if (d.kind == batch::RoundDecision::kIdle) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            continue;
        }
        if (d.kind == batch::RoundDecision::kAdmitPackedShort) {
            const int np = d.packed.n;
            batch::BatchStepCmd pcmd{};
            pcmd.magic = batch::kBatchCmdMagic;
            pcmd.op = batch::kBatchOpPrefillPacked;
            pcmd.epoch = epoch++;
            pcmd.n_slots = uint32_t(np);
            pcmd.total_rows = 0;
            std::vector<int32_t> ptoks;
            for (int i = 0; i < np; ++i) {
                batch::RequestPtr req = d.packed.reqs[i];
                const int bank = d.packed.banks[i];
                auto& c = batch_ctx_[size_t(bank)];
                c = BatchBankCtx{};
                c.request = req;
                c.temperature = req->cfg.temperature;
                c.top_p = req->cfg.top_p;
                c.top_k = req->cfg.top_k;
                c.seed = req->cfg.seed;
                c.req_id = req->id;
                c.prompt_len = int(req->prompt_ids.size());
                c.output_count = 0;
                c.pos = 0;
                c.anchor_pos = -1;
                c.anchor = -1;
                c.active = true;
                c.prefill_done = false;
                c.first_decode_done = false;
                d.packed.reqs[i]->anchor_emitted = false;
                sched.slot(bank).anchor_emitted = false;
                batch::BatchSlotPlan& sp = pcmd.slots[i];
                sp.active = 1;
                sp.bank = bank;
                sp.pos = 0;
                sp.rows = int(req->prompt_ids.size());
                sp.seed = req->cfg.seed;
                sp.temperature = req->cfg.temperature;
                sp.top_p = req->cfg.top_p;
                sp.top_k = req->cfg.top_k;
                sp.flags = (req->cfg.prefix_cache ? batch::kPlanFlagPrefixCache : 0) |
                           (req->cfg.starts_in_think ? batch::kPlanFlagStartsInThink : 0);
                sp.reserved = req->cfg.max_think_tokens;
                ptoks.insert(ptoks.end(), req->prompt_ids.begin(), req->prompt_ids.end());
            }
            batch::finalize_batch_cmd(pcmd);
            if (!comm.broadcast_batch_cmd(&pcmd)) break;
            if (!comm.broadcast_prefill_tokens(ptoks.data(), int(ptoks.size()))) break;
            std::vector<int32_t> anchors;
            const bool p_ok = batch_run_packed_short_prefill(pcmd, ptoks.data(), anchors);
            const int64_t t_done = vnow();
            if (!p_ok) {
                for (int i = 0; i < np; ++i) {
                    batch::RequestPtr req = d.packed.reqs[i];
                    const int bank = d.packed.banks[i];
                    if (req) req->finish("error", true, t_done);
                    sched.release_bank(bank);
                    batch_ctx_[size_t(bank)].active = false;
                    batch_ctx_[size_t(bank)].request.reset();
                }
                continue;
            }
            for (int i = 0; i < np; ++i) {
                batch::RequestPtr req = d.packed.reqs[i];
                const int bank = d.packed.banks[i];
                const int len = d.packed.lens[i];
                if (!req || !sched.slot(bank).active) continue;
                bool retired = false;
                std::string reason;
                sched.on_prefill_chunk_done(bank, len, anchors[size_t(i)], t_done,
                                            retired, reason);
                if (batch_warm_valid_[bank] && req)
                    batch_warm_salt_[bank] = req->cfg.cache_salt;
                auto& c = batch_ctx_[size_t(bank)];
                const auto& ss = sched.slot(bank);
                c.pos = ss.pos;
                c.anchor = ss.anchor;
                c.anchor_pos = ss.anchor_pos;
                c.output_count = req ? req->output_count : 0;
                c.anchor_emitted = ss.anchor_emitted;
                c.last_round_ms = t_done;
                c.live_length = ss.pos;
                if (retired) {
                    if (req) batch_record_live_bank(bank, *req);
                    c.active = false;
                    c.request.reset();
                }
            }
            continue;
        }
        if (d.kind == batch::RoundDecision::kAdmitPackedChunk) {
            // Wave 70: Cross-slot packed chunk prefill (e.g. staggered C4 streams
            // packing 2-3 sub-chunks into one shared-weight MoE pass interleaved
            // with active decode).
            const int np = d.packed.n;
            batch::BatchStepCmd pcmd{};
            pcmd.magic = batch::kBatchCmdMagic;
            pcmd.op = batch::kBatchOpPrefillPackedChunk;
            pcmd.epoch = epoch++;
            pcmd.n_slots = uint32_t(np);
            pcmd.total_rows = 0;
            std::vector<int32_t> ptoks;
            for (int i = 0; i < np; ++i) {
                batch::RequestPtr req = d.packed.reqs[i];
                const int bank = d.packed.banks[i];
                const int cstart = d.packed.chunk_start[i];
                const int clen = d.packed.lens[i];
                const bool is_first = d.packed.first_chunk[i];
                const bool is_last = d.packed.last_chunk[i];
                if (is_first || cstart == 0) {
                    auto& c = batch_ctx_[size_t(bank)];
                    c = BatchBankCtx{};
                    c.request = req;
                    c.temperature = req->cfg.temperature;
                    c.top_p = req->cfg.top_p;
                    c.top_k = req->cfg.top_k;
                    c.seed = req->cfg.seed;
                    c.req_id = req->id;
                    c.prompt_len = int(req->prompt_ids.size());
                    c.output_count = 0;
                    c.pos = cstart;
                    c.anchor_pos = cstart - 1;
                    c.anchor = -1;
                    c.active = true;
                    c.prefill_done = false;
                    c.first_decode_done = false;
                    req->anchor_emitted = false;
                    sched.slot(bank).anchor_emitted = false;
                }
                batch::BatchSlotPlan& sp = pcmd.slots[i];
                sp.active = 1;
                sp.bank = bank;
                sp.pos = cstart;
                sp.rows = clen;
                sp.row_offset = int(req->prompt_ids.size());
                sp.seed = req->cfg.seed;
                sp.temperature = req->cfg.temperature;
                sp.top_p = req->cfg.top_p;
                sp.top_k = req->cfg.top_k;
                sp.flags = (req->cfg.prefix_cache ? batch::kPlanFlagPrefixCache : 0) |
                           (req->cfg.starts_in_think ? batch::kPlanFlagStartsInThink : 0) |
                           (is_first ? batch::kPlanFlagFirstChunk : 0) |
                           (is_last ? batch::kPlanFlagLastChunk : 0);
                sp.reserved = req->cfg.max_think_tokens;
                ptoks.insert(ptoks.end(),
                             req->prompt_ids.begin() + cstart,
                             req->prompt_ids.begin() + cstart + clen);
            }
            batch::finalize_batch_cmd(pcmd);
            if (!comm.broadcast_batch_cmd(&pcmd)) break;
            if (!comm.broadcast_prefill_tokens(ptoks.data(), int(ptoks.size()))) break;
            std::vector<int32_t> anchors;
            const bool p_ok = batch_run_packed_short_prefill(pcmd, ptoks.data(), anchors);
            const int64_t t_done = vnow();
            if (!p_ok) {
                for (int i = 0; i < np; ++i) {
                    batch::RequestPtr req = d.packed.reqs[i];
                    const int bank = d.packed.banks[i];
                    batch_live_valid_[bank] = false;
                    batch_live_tokens_[bank].clear();
                    batch_live_salt_[bank].clear();
                    batch_warm_valid_[bank] = false;
                    if (req) req->finish("error", true, t_done);
                    sched.release_bank(bank);
                    batch_ctx_[size_t(bank)].active = false;
                    batch_ctx_[size_t(bank)].request.reset();
                }
                continue;
            }
            for (int i = 0; i < np; ++i) {
                batch::RequestPtr req = d.packed.reqs[i];
                const int bank = d.packed.banks[i];
                const int clen = d.packed.lens[i];
                const bool is_last = d.packed.last_chunk[i];
                if (!req || !sched.slot(bank).active) continue;
                bool retired = false;
                std::string reason;
                const int32_t anc = (is_last && i < int(anchors.size())) ? anchors[size_t(i)] : -1;
                sched.on_prefill_chunk_done(bank, clen, anc, t_done, retired, reason);
                if (is_last) {
                    if (batch_warm_valid_[bank])
                        batch_warm_salt_[bank] = req->cfg.cache_salt;
                    auto& c = batch_ctx_[size_t(bank)];
                    const auto& ss = sched.slot(bank);
                    c.pos = ss.pos;
                    c.anchor = ss.anchor;
                    c.anchor_pos = ss.anchor_pos;
                    c.output_count = req->output_count;
                    c.anchor_emitted = ss.anchor_emitted;
                    c.last_round_ms = t_done;
                    c.live_length = ss.pos;
                    if (retired) {
                        batch_record_live_bank(bank, *req);
                        c.active = false;
                        c.request.reset();
                    }
                }
            }
            continue;
        }
        if (d.kind == batch::RoundDecision::kExclusiveRun) {
            batch::RequestPtr req = d.req;
            if (!req) continue;
            const int wb = batch_find_warm_bank(*req);
            if (wb >= 0) batch_run_warm_replay(req, wb, vnow());
            else batch_run_exclusive(req, vnow());
            continue;
        }
        if (d.kind == batch::RoundDecision::kAdmitChunk) {
            auto& s = sched.slot(d.bank);
            if (!s.req) { sched.release_bank(d.bank); continue; }
            batch::Request& req = *s.req;
            if (d.first_chunk || d.chunk_start == 0) {
                auto& c = batch_ctx_[size_t(d.bank)];
                if (d.prefix_source == int(prefix::cold)) {
                    c = BatchBankCtx{};
                }
                c.request = s.req;
                c.temperature = req.cfg.temperature;
                c.top_p = req.cfg.top_p;
                c.top_k = req.cfg.top_k;
                c.seed = req.cfg.seed;
                c.req_id = req.id;
                c.prompt_len = req.prompt_len;
                c.output_count = 0;
                c.pos = d.chunk_start;
                c.anchor_pos = d.chunk_start - 1;
                c.anchor = -1;
                c.active = true;
                c.prefill_done = false;
                c.first_decode_done = false;
                s.anchor_emitted = false;
                req.anchor_emitted = false;
            }
            if (!batch_run_prefill_chunk(d.bank, req, d.chunk_start, d.chunk_rows,
                                         d.last_chunk, d.first_chunk, d.prefix_source)) {
                batch_live_valid_[d.bank] = false;
                batch_live_tokens_[d.bank].clear();
                batch_live_salt_[d.bank].clear();
                batch_warm_valid_[d.bank] = false;
                req.finish("error", true, vnow());
                sched.release_bank(d.bank);
                batch_ctx_[size_t(d.bank)].active = false;
                batch_ctx_[size_t(d.bank)].request.reset();
                continue;
            }
            int32_t anchor = d.last_chunk ? batch_ctx_[size_t(d.bank)].anchor : -1;
            bool retired = false;
            std::string reason;
            sched.on_prefill_chunk_done(d.bank, d.chunk_rows, anchor, vnow(),
                                        retired, reason);
            if (d.last_chunk) {
                auto& c = batch_ctx_[size_t(d.bank)];
                const auto& ss = sched.slot(d.bank);
                c.pos = ss.pos;
                c.anchor = ss.anchor;
                c.anchor_pos = ss.anchor_pos;
                c.output_count = req.output_count;
                c.anchor_emitted = ss.anchor_emitted;
                c.last_round_ms = vnow();
                batch_sam_commit_bank(d.bank, c.host_seq, "chunk");
                if (retired) {
                    batch_record_live_bank(d.bank, req);
                    c.active = false;
                    c.request.reset();
                }
            }
            continue;
        }
        if (d.kind == batch::RoundDecision::kSingleStreamDecode) {
            batch_run_single_stream_round(d.bank, sched, epoch++, vnow(), stop_flag);
            continue;
        }
        if (d.kind == batch::RoundDecision::kBatchDecode) {
            batch::BatchDecodePlan plan = d.plan;
            if (plan.n_slots <= 0) continue;
            static const bool rtime = [] {
                const char* v = std::getenv("DSV41_BATCH_TIMING");
                return v && *v && std::atoi(v) != 0;
            }();
            static const bool wf_on = [] {
                const char* v = std::getenv("DSV41_BATCH_WATERFILL");
                return !(v && *v && std::atoi(v) == 0);
            }();
            static const bool wf_log = [] {
                const char* v = std::getenv("DSV41_WF_LOG");
                return v && *v && std::atoi(v) != 0;
            }();
            static const bool wf_trace = [] {
                const char* v = std::getenv("DSV41_WF_TRACE");
                return v && *v && std::atoi(v) != 0;
            }();
            static const bool wf_adaptive = [] {
                const char* v = std::getenv("DSV41_WF_ADAPTIVE");
                return v && *v && std::atoi(v) != 0;
            }();
            static const bool wf_bucket_opt = [] {
                const char* v = std::getenv("DSV41_W73_WF_BUCKET_OPT");
                return v && v[0] == '1' && !v[1];
            }();
            struct WfAdaptState {
                double t_ema = 0.0;
                double acc_ema = 0.0;
                double slope_ms = 0.65;
                double last_t = 0.0;
                int last_m = 0;
                int n = 0;
                double t_bk[65] = {};
                int bk_seen[65] = {};
                double draft_ema = 2.9;
                int draft_n = 0;
            };
            static const double wf_slope_init = [] {
                const char* e = std::getenv("DSV41_WF_SLOPE_INIT");
                return (e && *e) ? std::max(0.35, std::min(3.5, std::atof(e))) : 0.65;
            }();
            static std::array<WfAdaptState, batch::kMaxBatch + 1> wf_adapt_st = [] {
                std::array<WfAdaptState, batch::kMaxBatch + 1> a{};
                for (auto& s : a) {
                    s.slope_ms = wf_slope_init;
                    for (int m = 1; m <= 64; ++m) s.t_bk[m] = 22.0 + 1.05 * double(m);
                }
                return a;
            }();
            const bool need_clock = rtime || wf_log || wf_adaptive || wf_trace || wf_bucket_opt;
            // Conditional logistic fits on actually reached MTP proposals.
            // Preserve global calibration overrides on both sides of B=4.
            const bool small_batch = plan.n_slots <= 4;
            static const auto wf_param = [](const char* global, const char* group, float def) {
                const char* v = std::getenv(group);
                if (!v || !*v) v = std::getenv(global);
                return v && *v ? float(std::atof(v)) : def;
            };
            static const float a4 = wf_param("DSV41_WF_ALPHA", "DSV41_WF_ALPHA_B4", .7564f);
            static const float b4 = wf_param("DSV41_WF_BETA", "DSV41_WF_BETA_B4", -1.3563f);
            static const float a8 = wf_param("DSV41_WF_ALPHA", "DSV41_WF_ALPHA_B8", .9653f);
            static const float b8 = wf_param("DSV41_WF_BETA", "DSV41_WF_BETA_B8", -.8295f);
            const float wf_alpha = small_batch ? a4 : a8;
            const float wf_beta = small_batch ? b4 : b8;
            static const float wf_decay = [] {
                const char* e = std::getenv("DSV41_WF_DECAY");
                return (e && *e) ? float(std::atof(e)) : 0.96f;
            }();
            static const float wf_min_p = [] {
                const char* e = std::getenv("DSV41_WF_MIN_P");
                return (e && *e) ? float(std::atof(e)) : 0.22f;
            }();
            static const std::array<int, 7> wf_budget = []() {
                std::array<int, 7> out = {12, 16, 20, 24, 24, 24, 24};
                const char* e = std::getenv("DSV41_WF_BUDGET_TABLE");
                if (e && *e) {
                    const char* p = e;
                    int idx = 0;
                    while (*p && idx < 7) {
                        while (*p == ',' || *p == ' ' || *p == '\t') ++p;
                        if (!*p) break;
                        char* end = nullptr;
                        const long v = std::strtol(p, &end, 10);
                        if (end == p) break;
                        out[size_t(idx++)] = int(v);
                        p = end;
                    }
                }
                return out;
            }();
            static const int wf_max_m_b8 = [] {
                const char* e = std::getenv("DSV41_WF_MAX_M_B8");
                return (e && *e) ? std::max(8, std::min(batch::kMaxPackedRows, std::atoi(e))) : 24;
            }();
            static const int shared_sam_min_ml = [] {
                const char* e = std::getenv("DSV41_SHARED_SAM_MIN_ML");
                return (e && *e) ? std::max(3, std::atoi(e)) : 5;
            }();
            static const float wf_fork_cost = [] {
                const char* e = std::getenv("DSV41_WF_FORK_COST");
                return (e && *e) ? float(std::atof(e)) : 0.35f;
            }();
            static const float wf_fork_gap_max = [] {
                const char* e = std::getenv("DSV41_WF_FORK_GAP_MAX");
                return (e && *e) ? float(std::atof(e)) : 0.80f;
            }();
            static const float wf_alpha_t1 = [] {
                const char* e = std::getenv("DSV41_WF_ALPHA_T1");
                return (e && *e) ? float(std::atof(e)) : -1e9f;
            }();
            static const float wf_beta_t1 = [] {
                const char* e = std::getenv("DSV41_WF_BETA_T1");
                return (e && *e) ? float(std::atof(e)) : -1e9f;
            }();
            static const float wf_fork_cost_t1 = [] {
                const char* e = std::getenv("DSV41_WF_FORK_COST_T1");
                return (e && *e) ? float(std::atof(e)) : -1.0f;
            }();
            static const float wf_fork_gap_max_t1 = [] {
                const char* e = std::getenv("DSV41_WF_FORK_GAP_MAX_T1");
                return (e && *e) ? float(std::atof(e)) : -1.0f;
            }();
            static const float wf_adapt_lo_b8_t1 = [] {
                const char* e = std::getenv("DSV41_WF_ADAPT_LO_B8_T1");
                return (e && *e) ? float(std::atof(e)) : -1.0f;
            }();
            static const float wf_adapt_hi_b8_t1 = [] {
                const char* e = std::getenv("DSV41_WF_ADAPT_HI_B8_T1");
                return (e && *e) ? float(std::atof(e)) : -1.0f;
            }();
            static const float wf_adapt_lo_b4_t1 = [] {
                const char* e = std::getenv("DSV41_WF_ADAPT_LO_B4_T1");
                return (e && *e) ? float(std::atof(e)) : -1.0f;
            }();
            static const float wf_adapt_hi_b4_t1 = [] {
                const char* e = std::getenv("DSV41_WF_ADAPT_HI_B4_T1");
                return (e && *e) ? float(std::atof(e)) : -1.0f;
            }();
            const double tr0 = need_clock ? now_ms() : 0.0;
            int n_elig = 0;
            for (int i = 0; i < plan.n_slots; ++i) {
                const auto& sp = plan.slots[size_t(i)];
                if ((sp.flags & batch::kPlanFlagUseDspark) && sp.pos >= 2) ++n_elig;
            }
            const bool wf_active = wf_on && !dspark16_active_ && n_elig > 0 &&
                                   plan.k_uniform > 0;
            auto env_int = [](const char* name, int def) {
                const char* e = std::getenv(name);
                return (e && *e) ? std::atoi(e) : def;
            };
            // Wave 73-r15/r23 (Cut 1): 3-Phase Smooth Drain Sync config (opt-in, default OFF).
            // Supports both short & long env aliases (DRAIN_TRAILER / DRAIN_TRAILER_SCALE,
            // DRAIN_BOOST / DRAIN_BOOST_ROWS) and fixes pre_draft rows_mtp boost clobbering.
            // Mode 2 (Wave 73-r46): enable DRAIN_SYNC for B>=5 (C=8) only so B<=4 uses WF_LEAD_GAP/MAX directly.
            static const int w73_drain_sync_mode = []() {
                const char* en = std::getenv("DSV41_W73_DRAIN_SYNC");
                return (en && *en) ? std::atoi(en) : 0;
            }();
            static const batch::WfDrainSyncCfg w73_drain_cfg = []() {
                batch::WfDrainSyncCfg c{};
                const char* en = std::getenv("DSV41_W73_DRAIN_SYNC");
                c.enabled = (en && *en && std::atoi(en) != 0);
                const char* dr = std::getenv("DSV41_W73_DRAIN_REM");
                if (dr && *dr) c.drain_rem = std::max(16, std::atoi(dr));
                const char* lg = std::getenv("DSV41_W73_DRAIN_LEAD_GAP");
                if (lg && *lg) c.lead_gap = std::max(4, std::atoi(lg));
                const char* lm = std::getenv("DSV41_W73_DRAIN_LEAD_MAX");
                if (lm && *lm) c.lead_min_add = std::max(0, std::min(6, std::atoi(lm)));
                const char* dg = std::getenv("DSV41_W73_DRAIN_GAMMA");
                if (dg && *dg) c.drain_gamma = std::max(0.0f, std::min(6.0f, float(std::atof(dg))));
                const char* ts = std::getenv("DSV41_W73_DRAIN_TRAILER_SCALE");
                if (!ts || !*ts) ts = std::getenv("DSV41_W73_DRAIN_TRAILER");
                if (ts && *ts) c.trailer_gate_scale = std::max(0.20f, std::min(1.0f, float(std::atof(ts))));
                const char* pg = std::getenv("DSV41_W73_DRAIN_PRE_GAMMA");
                if (pg && *pg) c.pre_gamma = std::max(0.0f, std::min(4.0f, float(std::atof(pg))));
                const char* mg = std::getenv("DSV41_W73_DRAIN_MID_GAP");
                if (mg && *mg) c.mid_gap = std::max(0, std::atoi(mg));
                const char* mgam = std::getenv("DSV41_W73_DRAIN_MID_GAMMA");
                if (mgam && *mgam) c.mid_gamma = std::max(0.0f, std::min(4.0f, float(std::atof(mgam))));
                const char* dz = std::getenv("DSV41_W73_DRAIN_ZERO");
                if (dz && *dz) c.allow_zero = (std::atoi(dz) != 0);
                // Wave 73-r24: dedicated staggered/heterogeneous B<=4 sync params.
                const char* sg = std::getenv("DSV41_W73_STAG_GAP");
                if (sg && *sg) c.b4_stag_gap = std::max(0, std::atoi(sg));
                const char* sgam = std::getenv("DSV41_W73_STAG_GAMMA");
                if (sgam && *sgam) c.b4_stag_gamma = std::max(0.0f, std::min(6.0f, float(std::atof(sgam))));
                const char* srg = std::getenv("DSV41_W73_STAG_REM_GATE");
                if (srg && *srg) c.b4_stag_rem_gate = std::max(0.0f, std::min(4.0f, float(std::atof(srg))));
                const char* slg = std::getenv("DSV41_W73_STAG_LEAD_GAP");
                if (slg && *slg) c.b4_stag_lead_gap = std::max(4, std::atoi(slg));
                const char* slm = std::getenv("DSV41_W73_STAG_LEAD_MAX");
                if (slm && *slm) c.b4_stag_lead_max = std::max(1, std::min(6, std::atoi(slm)));
                const char* sts = std::getenv("DSV41_W73_STAG_TRAILER");
                if (sts && *sts) c.b4_stag_trailer_scale = std::max(0.30f, std::min(1.0f, float(std::atof(sts))));
                const char* sdr = std::getenv("DSV41_W73_STAG_DRAIN_REM");
                if (sdr && *sdr) c.b4_stag_drain_rem = std::max(0, std::atoi(sdr));
                return c;
            }();
            static const int w73_drain_boost_rows = []() {
                const char* v = std::getenv("DSV41_W73_DRAIN_BOOST_ROWS");
                if (!v || !*v) v = std::getenv("DSV41_W73_DRAIN_BOOST");
                return (v && *v) ? std::max(0, std::min(6, std::atoi(v))) : 2;
            }();
            // Wave 73-r24: Cap drain rows_mtp boost so n_elig * rows_mtp stays <= 48 by default
            // (eliminating the +2.2 ms/rnd 2-pass FP4 GEMM seed blowup at B=8 while letting
            // B=4 trailers boost to 9..10 rows inside T <= 40 <= 48!).
            static const int w73_drain_boost_max_t = []() {
                const char* v = std::getenv("DSV41_W73_DRAIN_BOOST_MAX_T");
                return (v && *v) ? std::max(16, std::min(64, std::atoi(v))) : 48;
            }();
            // Wave 73-r43: Optional dedicated draft-row cap for Staggered/Long-Ctx B=2..4
            // (e.g., 5 -> T=20 keeps 6 MTP ARs in 1-RTT Direct AR & cuts Markov RTTs 9->5
            // without touching solo B=1, short-ctx RC4, or C=8). 0 = legacy (default).
            static const int w73_stag_draft_rows_max = []() {
                const char* v = std::getenv("DSV41_W73_STAG_DRAFT_ROWS_MAX");
                return (v && *v) ? std::max(0, std::min(batch::kMaxDraftPerSlot, std::atoi(v))) : 0;
            }();
            bool w73_drain_active = false;
            bool w73_drain_boost_next = false;
            bool b4_stag_now_flag = false;
            bool b4_any_long_ctx = false;
            if (plan.n_slots >= 2 && plan.n_slots <= 4) {
                for (int i = 0; i < plan.n_slots; ++i) {
                    if (plan.slots[size_t(i)].pos >= 4096) { b4_any_long_ctx = true; break; }
                }
            }
            const bool w73_drain_for_b = w73_drain_cfg.enabled &&
                                         (w73_drain_sync_mode != 2 || plan.n_slots >= 5);
            if (w73_drain_for_b && plan.n_slots >= 2) {
                int min_r = 1 << 30, max_r = 0;
                for (int i = 0; i < plan.n_slots; ++i) {
                    const auto& sp_r = plan.slots[size_t(i)];
                    const int rem = sp_r.req
                        ? std::max(1, sp_r.req->cfg.max_tokens - sp_r.req->output_count)
                        : std::max(0, sp_r.output_budget_remaining);
                    if (rem > 0) {
                        if (rem < min_r) min_r = rem;
                        if (rem > max_r) max_r = rem;
                    }
                }
                const bool b4_stag_now = plan.n_slots <= 4 && w73_drain_cfg.b4_stag_gap > 0 &&
                                         max_r > min_r && (max_r - min_r) >= w73_drain_cfg.b4_stag_gap;
                b4_stag_now_flag = b4_stag_now;
                const bool mid_now = plan.n_slots >= 5 && w73_drain_cfg.mid_gap > 0 &&
                                     max_r > min_r && (max_r - min_r) >= w73_drain_cfg.mid_gap;
                w73_drain_active = b4_stag_now || mid_now ||
                                   (min_r <= w73_drain_cfg.drain_rem && max_r > min_r);
                w73_drain_boost_next = w73_drain_active ||
                                       (min_r <= w73_drain_cfg.drain_rem + 16 && max_r > min_r);
            }
            int rows_mtp = 1;
            int rows_mtp_next_want = 1;
            if (wf_active) {
                const char* raw_max_env = std::getenv("DSV41_WF_DRAFT_ROWS_MAX");
                int wf_max_rows = (raw_max_env && *raw_max_env)
                    ? std::min(batch::kMaxDraftPerSlot, std::max(1, std::atoi(raw_max_env)))
                    : batch::kMaxDraftPerSlot;
                if (plan.n_slots <= 2) {
                    const int b2_cap = env_int("DSV41_WF_DRAFT_ROWS_MAX_B2", 10);
                    wf_max_rows = std::min(wf_max_rows, std::max(1, b2_cap));
                } else if (plan.n_slots <= 4) {
                    const int b4_cap = env_int("DSV41_WF_DRAFT_ROWS_MAX_B4", 7);
                    wf_max_rows = std::min(wf_max_rows, std::max(1, b4_cap));
                } else {
                    const int b8_cap = env_int("DSV41_WF_DRAFT_ROWS_MAX_B8", 6);
                    wf_max_rows = std::min(wf_max_rows, std::max(1, b8_cap));
                }
                const int base_wf_max_rows = wf_max_rows;
                const int boost_cap = std::max(base_wf_max_rows,
                                               std::min(batch::kMaxDraftPerSlot,
                                                        w73_drain_boost_max_t / std::max(1, n_elig)));
                int wf_max_rows_next = wf_max_rows;
                if (w73_drain_active && w73_drain_boost_rows > 0) {
                    wf_max_rows = std::min(boost_cap, wf_max_rows + w73_drain_boost_rows);
                }
                if (w73_drain_boost_next && w73_drain_boost_rows > 0) {
                    wf_max_rows_next = std::min(boost_cap, wf_max_rows_next + w73_drain_boost_rows);
                }
                if (w73_stag_draft_rows_max > 0 && plan.n_slots >= 2 && plan.n_slots <= 4 &&
                    (b4_stag_now_flag || b4_any_long_ctx)) {
                    wf_max_rows = std::min(wf_max_rows, w73_stag_draft_rows_max);
                    wf_max_rows_next = std::min(wf_max_rows_next, w73_stag_draft_rows_max);
                }
                auto clamp_rows_mtp = [&](int cap) {
                    int w = wf_adaptive
                        ? std::min(std::max(1, dspark.block_size()), cap)
                        : ((plan.n_slots <= 4)
                            ? env_int("DSV41_WF_DRAFT_ROWS_B4", 7)
                            : env_int("DSV41_WF_DRAFT_ROWS_B8", 2));
                    w = std::max(1, w);
                    int r = std::min({w, std::max(1, dspark.block_size()), batch::kMaxDraftPerSlot});
                    r = std::min(r, std::max(1, 64 / n_elig));
                    while (r > 1 && n_elig * r > 64) --r;
                    return r;
                };
                rows_mtp = clamp_rows_mtp(wf_max_rows);
                rows_mtp_next_want = clamp_rows_mtp(wf_max_rows_next);
            }
            auto& top2_buf = batch_draft_top2_buf();
            auto& pds = batch_pre_draft();
            bool pre_draft_hit = false;
            if (wf_active && pds.valid && pds.n_slots == plan.n_slots &&
                pds.rows_mtp > 0 && pds.rows_mtp <= rows_mtp) {
                pre_draft_hit = true;
                for (int i = 0; i < plan.n_slots; ++i) {
                    const auto& sp = plan.slots[size_t(i)];
                    if (sp.bank != pds.banks[i] || sp.anchor != pds.anchors[i] ||
                        sp.pos != pds.pos[i] || sp.seed != pds.seeds[i] ||
                        sp.temperature != pds.temps[i] ||
                        sp.top_p != pds.top_ps[i] || sp.top_k != pds.top_ks[i]) {
                        pre_draft_hit = false;
                        break;
                    }
                }
                if (pre_draft_hit) rows_mtp = pds.rows_mtp;
            }
            pds.valid = false;
            if (pre_draft_hit) {
                epoch++; // keep epoch monotonic without sending kBatchOpDraft
                if (int(batch_draft_buf_.size()) < plan.n_slots)
                    batch_draft_buf_.resize(size_t(plan.n_slots));
                if (int(batch_draft_gap_buf_.size()) < plan.n_slots)
                    batch_draft_gap_buf_.resize(size_t(plan.n_slots));
                if (int(top2_buf.size()) < plan.n_slots)
                    top2_buf.resize(size_t(plan.n_slots));
                if (w73_batch_tree_fork_on())
                    batch_draft_tree_aux_buf().ensure_size(plan.n_slots);
            } else {
                batch_draft_buf_.assign(size_t(plan.n_slots),
                                        std::array<int32_t, batch::kMaxDraftPerSlot>{});
                for (auto& a : batch_draft_buf_) a.fill(-1);
                batch_draft_gap_buf_.assign(size_t(plan.n_slots),
                                            std::array<float, batch::kMaxDraftPerSlot>{});
                for (auto& a : batch_draft_gap_buf_) a.fill(0.f);
                top2_buf.assign(size_t(plan.n_slots),
                                std::array<int32_t, batch::kMaxDraftPerSlot>{});
                for (auto& a : top2_buf) a.fill(-1);
                if (w73_batch_tree_fork_on())
                    batch_draft_tree_aux_buf().reset(plan.n_slots);
                if (wf_active || plan.k_uniform > 0) {
                    batch::BatchDecodePlan draft_plan = plan;
                    if (wf_active) {
                        for (int i = 0; i < plan.n_slots; ++i) {
                            draft_plan.slots[size_t(i)].rows = 1 + rows_mtp;
                            draft_plan.slots[size_t(i)].valid_drafts = rows_mtp;
                        }
                        draft_plan.total_rows = 0;
                    }
                    batch::BatchStepCmd draft_cmd = batch::make_draft_cmd(draft_plan, epoch++);
                    if (!comm.broadcast_batch_cmd(&draft_cmd)) break;
                    if (!batch_draft_worker(draft_cmd)) break;
                    if (int(batch_draft_buf_.size()) < plan.n_slots)
                        batch_draft_buf_.resize(size_t(plan.n_slots));
                    if (int(batch_draft_gap_buf_.size()) < plan.n_slots)
                        batch_draft_gap_buf_.resize(size_t(plan.n_slots));
                    if (int(top2_buf.size()) < plan.n_slots)
                        top2_buf.resize(size_t(plan.n_slots));
                } else {
                    epoch++; // keep decode-cmd epoch aligned with the k>0 phase
                }
            }
            const double tr_draft = need_clock ? now_ms() : 0.0;
            int wf_sam_toks_round = 0;
            std::vector<int> wf_trace_L, wf_trace_sam;
            std::vector<float> wf_trace_p0;
            // Keep the original proposals for conditional gap calibration. A
            // SAM replacement must never be counted as an MTP observation.
            decltype(batch_draft_buf_) wf_raw;
            if (wf_trace) wf_raw = batch_draft_buf_;
            if (wf_active) {
                struct WfSlotCand {
                    int bank = 0;
                    int max_v = 0;
                    int L = 0;
                    int32_t tok[batch::kMaxDraftPerSlot + 4] = {};
                    float pstep[batch::kMaxDraftPerSlot + 4] = {};
                    float psurv[batch::kMaxDraftPerSlot + 4] = {};
                    float pgap[batch::kMaxDraftPerSlot + 4] = {};
                    int32_t ptop2[batch::kMaxDraftPerSlot + 4] = {};
                    bool phas_top2[batch::kMaxDraftPerSlot + 4] = {};
                    int32_t alt_root_tok = -1;
                    float alt_root_p = 0.f;
                    int alloc = 1;
                    int sam_toks = 0;
                    bool root_overridden_by_sam = false;
                };
                const bool trees_on = batch_trees_enabled();
                const bool ssam_on = batch_shared_sam_enabled();
                const int B = plan.n_slots;
                std::vector<WfSlotCand> wf(static_cast<size_t>(B));
                for (int i = 0; i < B; ++i) {
                    batch::SlotDecodePlan& sp = plan.slots[size_t(i)];
                    WfSlotCand& w = wf[size_t(i)];
                    w.bank = sp.bank;
                    const bool dspark_ok = (sp.flags & batch::kPlanFlagUseDspark) &&
                                           sp.pos >= 2;
                    const int cap_bank = sched.bank_cap(sp.bank);
                    if (sp.req) {
                        w.max_v = batch::plan_valid_drafts(*sp.req, batch::kMaxDraftPerSlot,
                                                           cap_bank, sp.pos,
                                                           sp.req->cfg.max_draft,
                                                           sp.anchor_emitted);
                    } else {
                        w.max_v = std::max(0, std::min(batch::kMaxDraftPerSlot, sp.max_draft));
                    }
                    w.max_v = std::min(w.max_v, batch::kMaxDraftPerSlot);
                    // Wave 61-B: clamp speculative draft width near active think budget cap.
                    {
                        const auto& env_tg = dsv41_think_guard_env_cfg();
                        int eff_cap = env_tg.max_think_toks;
                        if (sp.max_think_tokens > 0) {
                            eff_cap = (eff_cap > 0)
                                ? std::min(eff_cap, sp.max_think_tokens)
                                : sp.max_think_tokens;
                        }
                        const auto& bctx_tg = batch_ctx_[size_t(sp.bank)];
                        if (eff_cap > 0 && bctx_tg.think_st.in_think &&
                            sp.anchor != THINK_CLOSE_TOKEN_ID) {
                            const int rem_cur = std::max(0, eff_cap - bctx_tg.think_st.toks_cur);
                            const int rem_tot = std::max(0, eff_cap - bctx_tg.think_st.toks_total);
                            w.max_v = std::min(w.max_v, std::max(0, std::min(rem_cur, rem_tot) - 1));
                        }
                    }
                    int32_t mtp[batch::kMaxDraftPerSlot + 4] = {};
                    float p_mtp[batch::kMaxDraftPerSlot + 4] = {};
                    float g_mtp[batch::kMaxDraftPerSlot + 4] = {};
                    int32_t t2_mtp[batch::kMaxDraftPerSlot + 4] = {};
                    int L_mtp = 0;
                    const float slot_a = (sp.temperature > 0.f && wf_alpha_t1 > -1e8f) ? wf_alpha_t1 : wf_alpha;
                    const float slot_b = (sp.temperature > 0.f && wf_beta_t1 > -1e8f) ? wf_beta_t1 : wf_beta;
                    if (dspark_ok && w.max_v > 0) {
                        const int lim = std::min(rows_mtp, w.max_v);
                        for (int j = 0; j < lim; ++j) {
                            const int32_t t = (i < int(batch_draft_buf_.size()))
                                ? batch_draft_buf_[size_t(i)][size_t(j)] : -1;
                            if (t < 0 || t >= VOCAB_SIZE) break;
                            const float gap = (i < int(batch_draft_gap_buf_.size()))
                                ? batch_draft_gap_buf_[size_t(i)][size_t(j)] : 0.f;
                            const int32_t t2 = (i < int(top2_buf.size()))
                                ? top2_buf[size_t(i)][size_t(j)] : -1;
                            const float sig = 1.f / (1.f + std::exp(-(slot_a * gap + slot_b)));
                            const float pj = sig * std::pow(wf_decay, float(j));
                            mtp[L_mtp] = t;
                            p_mtp[L_mtp] = pj;
                            g_mtp[L_mtp] = gap;
                            t2_mtp[L_mtp] = t2;
                            ++L_mtp;
                        }
                    }
                    for (int j = 0; j < L_mtp; ++j) {
                        w.tok[j] = mtp[j];
                        w.pstep[j] = p_mtp[j];
                        w.pgap[j] = g_mtp[j];
                        w.ptop2[j] = t2_mtp[j];
                        w.phas_top2[j] = (t2_mtp[j] >= 0 && t2_mtp[j] < VOCAB_SIZE && t2_mtp[j] != mtp[j]);
                    }
                    w.L = L_mtp;
                    const bool use_sam = (sp.flags & batch::kPlanFlagUseDualSam) &&
                                         w.max_v > 0;
                    if (use_sam && w73_batch_prompt_sam_on()) {
                        // Wave 73-r33: Full-prompt-indexed Batch Prompt-SAM (0-ULP lossless).
                        // Unlocks 3-gram (32K prompt window), root ml=4/5 override + zero-risk
                        // alt_root_tok sibling fork on disagreement, noisy-OR boost on agreement,
                        // and multi-offset tail scan (m=1..5) with single reusable scratch buffer.
                        const auto& bctx = batch_ctx_[size_t(sp.bank)];
                        thread_local std::vector<int32_t> sam_hist;
                        const int hl = int(bctx.host_seq.size()) + 1;
                        sam_hist.resize(size_t(hl));
                        if (!bctx.host_seq.empty()) {
                            std::memcpy(sam_hist.data(), bctx.host_seq.data(),
                                        bctx.host_seq.size() * sizeof(int32_t));
                        }
                        sam_hist[size_t(hl - 1)] = sp.anchor;
                        const bool has_vocab = sam_corpus.vocab.size() > 0;

                        // 1. Root Prompt-SAM query (ml >= 3 via DualSam, >= 4 via SlotSam, >= shared_sam_min_ml via SharedSam).
                        bool root_overridden = false;
                        bool root_extended = false;
                        {
                            const int cap = std::min(w.max_v, batch::kMaxDraftPerSlot);
                            int32_t rbuf[batch::kMaxDraftPerSlot + 4] = {};
                            int rn = 0, rml = 0;
                            bool r_shared = false;
                            if (cap > 0) {
                                rn = batch_dual_sam_[size_t(sp.bank)].propose(
                                    sam_hist.data(), hl, rbuf, cap, &rml);
                            }
                            if ((rn <= 0 || rml < 4) && has_vocab && cap > 0) {
                                int32_t sbuf[batch::kMaxDraftPerSlot + 4] = {};
                                slot_sam::Hit rh = batch_slot_sam_[size_t(sp.bank)].query(
                                    sam_corpus, sam_hist.data(), hl, nullptr, 0, 4, sbuf, cap);
                                if (rh.run > 0 && rh.length >= 4 && (rn <= 0 || rh.length > rml)) {
                                    rn = rh.run; rml = rh.length;
                                    std::memcpy(rbuf, sbuf, size_t(rn) * sizeof(int32_t));
                                }
                            }
                            if ((rn <= 0 || rml < 4) && ssam_on && cap > 0) {
                                int32_t shbuf[batch::kMaxDraftPerSlot + 4] = {};
                                int sml = 0;
                                const int sn = batch_shared_sam().query(
                                    sam_hist.data(), hl, shbuf, cap, shared_sam_min_ml, &sml);
                                if (sn > 0 && sml >= shared_sam_min_ml && (rn <= 0 || sml > rml)) {
                                    rn = sn; rml = sml; r_shared = true;
                                    std::memcpy(rbuf, shbuf, size_t(rn) * sizeof(int32_t));
                                }
                            }
                            if (rn > 0 && rml >= 3 && rbuf[0] >= 0 && rbuf[0] < VOCAB_SIZE) {
                                const float p0 = (L_mtp > 0) ? p_mtp[0] : 0.f;
                                const int take = std::min(rn, w.max_v);
                                if (L_mtp > 0 && rbuf[0] == mtp[0]) {
                                    // Agreement at root: noisy-OR boost agreeing prefix + extend/replace low-conf tail.
                                    const float ps_ag = r_shared
                                        ? ((rml >= 8) ? 0.94f : 0.90f)
                                        : ((rml >= 6) ? 0.92f : (rml == 5 ? 0.88f : (rml == 4 ? 0.80f : 0.65f)));
                                    int ag = 0;
                                    while (ag < L_mtp && ag < take && mtp[ag] == rbuf[ag]) ++ag;
                                    for (int j = 0; j < ag; ++j) {
                                        const float pj = 1.f - (1.f - p_mtp[j]) * (1.f - ps_ag);
                                        w.pstep[j] = std::min(0.99f, pj);
                                    }
                                    w.sam_toks = std::max(w.sam_toks, ag);
                                    const bool adopt_tail = (take > ag) && (
                                        (ag >= L_mtp) ||
                                        (rml >= 5 && p_mtp[ag] < 0.78f) ||
                                        (rml == 4 && p_mtp[ag] < 0.60f) ||
                                        (rml == 3 && take >= ag + 2 && p_mtp[ag] < 0.44f));
                                    if (adopt_tail) {
                                        const float dec = (rml >= 5) ? 0.95f : (rml == 4 ? 0.90f : 0.84f);
                                        float ps_j = ps_ag;
                                        for (int j = ag; j < take; ++j) {
                                            w.tok[j] = rbuf[j];
                                            w.pstep[j] = ps_j;
                                            w.phas_top2[j] = false;
                                            ps_j *= dec;
                                        }
                                        w.L = take;
                                        w.sam_toks = take;
                                        root_extended = true;
                                    }
                                } else {
                                    // Disagreement with blind DSpark: override primary when prompt evidence > p0,
                                    // ALWAYS keeping the losing candidate as zero-risk alt_root_tok sibling fork!
                                    const bool override_root =
                                        (L_mtp == 0) ||
                                        (rml >= 6 && p0 < 0.85f) ||
                                        (rml == 5 && p0 < 0.78f) ||
                                        (rml == 4 && p0 < 0.62f) ||
                                        (rml == 3 && rn >= 2 && p0 < 0.42f) ||
                                        (r_shared && rml >= shared_sam_min_ml + 1 && rn > w.L);
                                    if (override_root) {
                                        const float ps_root = r_shared
                                            ? ((rml >= 8) ? 0.94f : 0.90f)
                                            : ((rml >= 6) ? 0.90f : (rml == 5 ? 0.84f : (rml == 4 ? 0.72f : 0.56f)));
                                        const float dec = (rml >= 5) ? 0.96f : (rml == 4 ? 0.90f : 0.85f);
                                        if (L_mtp > 0 && mtp[0] >= 0 && mtp[0] < VOCAB_SIZE) {
                                            w.alt_root_tok = mtp[0];
                                            w.alt_root_p = std::max(0.05f, p0);
                                            w.root_overridden_by_sam = true;
                                        }
                                        float ps_j = ps_root;
                                        for (int j = 0; j < take; ++j) {
                                            w.tok[j] = rbuf[j];
                                            w.pstep[j] = ps_j;
                                            w.phas_top2[j] = false;
                                            ps_j *= dec;
                                        }
                                        w.L = take;
                                        w.sam_toks = take;
                                        root_overridden = true;
                                    } else if (trees_on) {
                                        // DSpark stays primary; attach prompt-SAM token as zero-risk root sibling fork.
                                        const float ps_miss = (rml >= 6) ? 0.80f : (rml == 5 ? 0.72f : (rml == 4 ? 0.60f : 0.48f));
                                        w.alt_root_tok = rbuf[0];
                                        w.alt_root_p = std::max(0.05f, (1.f - p0) * ps_miss);
                                        if (w.phas_top2[0] && w.ptop2[0] == rbuf[0]) {
                                            w.alt_root_p = std::min(0.95f, std::max(w.alt_root_p, (1.f - p0) * 0.85f));
                                            w.phas_top2[0] = false;
                                        }
                                        w.sam_toks = std::max(w.sam_toks, 1);
                                    }
                                }
                            }
                        }

                        // 2. Multi-offset tail Prompt-SAM scan (m = 1..min(L_mtp, 5)) when root didn't override/extend.
                        if (!root_overridden && !root_extended && L_mtp > 0) {
                            const int m_hi = std::min(L_mtp, std::min(5, w.max_v - 1));
                            int best_m = -1, best_n = 0, best_ml = 0;
                            bool best_agrees = false;
                            float best_ev = 0.f;
                            int32_t best_buf[batch::kMaxDraftPerSlot + 4] = {};
                            float cum_m = 1.f;
                            for (int m = 1; m <= m_hi; ++m) {
                                cum_m *= w.pstep[m - 1];
                                if (cum_m < 0.25f) break;
                                const int cap = std::min(w.max_v - m, batch::kMaxDraftPerSlot);
                                if (cap <= 0) break;
                                sam_hist.resize(size_t(hl));
                                for (int j = 0; j < m; ++j) sam_hist.push_back(w.tok[j]);
                                int32_t outb[batch::kMaxDraftPerSlot + 4] = {};
                                int n = 0, ml = 0;
                                n = batch_dual_sam_[size_t(sp.bank)].propose(
                                    sam_hist.data(), hl + m, outb, cap, &ml);
                                if ((n <= 0 || ml < 4) && has_vocab) {
                                    int32_t sbuf[batch::kMaxDraftPerSlot + 4] = {};
                                    slot_sam::Hit hit = batch_slot_sam_[size_t(sp.bank)].query(
                                        sam_corpus, sam_hist.data(), hl, w.tok, m, 3, sbuf, cap);
                                    if (hit.run > 0 && hit.length >= 4 && (n <= 0 || hit.length > ml)) {
                                        n = hit.run; ml = hit.length;
                                        std::memcpy(outb, sbuf, size_t(n) * sizeof(int32_t));
                                    }
                                }
                                if ((n <= 0 || ml < 4) && ssam_on) {
                                    int32_t shbuf[batch::kMaxDraftPerSlot + 4] = {};
                                    int sml = 0;
                                    const int sn = batch_shared_sam().query(
                                        sam_hist.data(), hl + m, shbuf, cap, shared_sam_min_ml, &sml);
                                    if (sn > 0 && sml >= shared_sam_min_ml && (n <= 0 || sml > ml)) {
                                        n = sn; ml = sml;
                                        std::memcpy(outb, shbuf, size_t(n) * sizeof(int32_t));
                                    }
                                }
                                if (n > 0 && ml >= 3 && outb[0] >= 0 && outb[0] < VOCAB_SIZE) {
                                    const bool ag0 = (m < L_mtp) && (outb[0] == w.tok[m]);
                                    const float pm = (m < L_mtp) ? w.pstep[m] : 0.f;
                                    const bool eligible = ag0 || (m >= L_mtp) ||
                                        (ml >= 5 && pm < 0.78f) ||
                                        (ml == 4 && pm < 0.62f) ||
                                        (ml == 3 && n >= 2 && pm < 0.46f);
                                    if (eligible) {
                                        const float ps0 = (ml >= 6) ? 0.92f : (ml == 5 ? 0.86f : (ml == 4 ? 0.76f : 0.56f));
                                        const float dec = (ml >= 5) ? 0.95f : (ml == 4 ? 0.90f : 0.84f);
                                        float ev = 0.f, s_c = cum_m, p_c = ps0;
                                        const int add = std::min(n, cap);
                                        for (int j = 0; j < add; ++j) {
                                            s_c *= p_c;
                                            ev += s_c;
                                            p_c *= dec;
                                        }
                                        // Subtract displaced MTP tail EV if replacing an existing chain segment.
                                        if (!ag0 && m < L_mtp) {
                                            float mtp_ev = 0.f, ms = cum_m;
                                            for (int j = m; j < L_mtp; ++j) {
                                                ms *= w.pstep[j];
                                                mtp_ev += ms;
                                            }
                                            ev -= mtp_ev;
                                        }
                                        if (ev > best_ev) {
                                            best_ev = ev;
                                            best_m = m;
                                            best_n = add;
                                            best_ml = ml;
                                            best_agrees = ag0;
                                            std::memcpy(best_buf, outb, size_t(add) * sizeof(int32_t));
                                        }
                                    }
                                }
                            }
                            sam_hist.resize(size_t(hl));
                            if (best_m >= 1 && best_n > 0) {
                                const float ps0 = (best_ml >= 6) ? 0.92f : (best_ml == 5 ? 0.86f : (best_ml == 4 ? 0.76f : 0.56f));
                                const float dec = (best_ml >= 5) ? 0.95f : (best_ml == 4 ? 0.90f : 0.84f);
                                if (best_agrees) {
                                    int ag = 0;
                                    while (best_m + ag < w.L && ag < best_n && w.tok[best_m + ag] == best_buf[ag]) ++ag;
                                    for (int j = 0; j < ag; ++j) {
                                        const float pj = 1.f - (1.f - w.pstep[best_m + j]) * (1.f - ps0);
                                        w.pstep[best_m + j] = std::min(0.99f, pj);
                                    }
                                    const float p_div = (best_m + ag < w.L) ? w.pstep[best_m + ag] : 0.f;
                                    const bool adopt_tail = (best_n > ag) && (
                                        (best_m + ag >= w.L) ||
                                        (best_ml >= 5 && p_div < 0.78f) ||
                                        (best_ml == 4 && p_div < 0.60f) ||
                                        (best_ml == 3 && best_n >= ag + 2 && p_div < 0.44f));
                                    if (adopt_tail) {
                                        float ps_j = ps0;
                                        for (int j = ag; j < best_n; ++j) {
                                            w.tok[best_m + j] = best_buf[j];
                                            w.pstep[best_m + j] = ps_j;
                                            w.phas_top2[best_m + j] = false;
                                            ps_j *= dec;
                                        }
                                        w.L = best_m + best_n;
                                        w.sam_toks = std::max(w.sam_toks, best_n);
                                    } else {
                                        w.sam_toks = std::max(w.sam_toks, ag);
                                    }
                                } else {
                                    float ps_j = ps0;
                                    for (int j = 0; j < best_n; ++j) {
                                        w.tok[best_m + j] = best_buf[j];
                                        w.pstep[best_m + j] = ps_j;
                                        w.phas_top2[best_m + j] = false;
                                        ps_j *= dec;
                                    }
                                    w.L = best_m + best_n;
                                    w.sam_toks = std::max(w.sam_toks, best_n);
                                }
                            }
                        }
                    } else if (use_sam) {
                        const auto& bctx = batch_ctx_[size_t(sp.bank)];
                        std::vector<int32_t> hist;
                        hist.reserve(bctx.host_seq.size() + 1);
                        hist.assign(bctx.host_seq.begin(), bctx.host_seq.end());
                        hist.push_back(sp.anchor);
                        const int hl = int(hist.size());
                        const bool has_vocab = sam_corpus.vocab.size() > 0;
                        int m = 0;
                        float cum = 1.f;
                        for (int j = 0; j < L_mtp; ++j) {
                            cum *= p_mtp[j];
                            if (cum >= 0.45f) m = j + 1;
                            else break;
                        }
                        if (w.max_v > m) {
                            const int cap = std::min(w.max_v - m, batch::kMaxDraftPerSlot);
                            int32_t outb[batch::kMaxDraftPerSlot + 4] = {};
                            int n = 0, ml = 0;
                            bool is_dual = true;
                            std::vector<int32_t> hist_tail;
                            hist_tail.reserve(size_t(hl + m));
                            hist_tail.insert(hist_tail.end(), hist.begin(), hist.end());
                            for (int j = 0; j < m; ++j) hist_tail.push_back(mtp[j]);
                            if (cap > 0) {
                                n = batch_dual_sam_[size_t(sp.bank)].propose(
                                    hist_tail.data(), int(hist_tail.size()), outb, cap, &ml);
                            }
                            if (n <= 0 || ml < 4) {
                                is_dual = false;
                                n = 0; ml = 0;
                                if (has_vocab && cap > 0) {
                                    slot_sam::Hit hit = batch_slot_sam_[size_t(sp.bank)].query(
                                        sam_corpus, hist.data(), hl,
                                        m > 0 ? mtp : nullptr, m, 3, outb, cap);
                                    if (hit.run > 0 && hit.length >= 4) {
                                        n = hit.run; ml = hit.length;
                                    }
                                }
                            }
                            if ((n <= 0 || ml < 4) && ssam_on && cap > 0) {
                                int sml = 0;
                                const int sn = batch_shared_sam().query(
                                    hist_tail.data(), int(hist_tail.size()), outb, cap,
                                    shared_sam_min_ml, &sml);
                                if (sn > 0 && sml >= shared_sam_min_ml) {
                                    n = sn; ml = sml; is_dual = true;
                                }
                            }
                            if (n > 0 && ml >= 4 && cap > 0) {
                                const int add = std::min(n, w.max_v - m);
                                const float ps = is_dual ? ((ml >= 6) ? 0.93f : 0.85f) : 0.85f;
                                for (int j = 0; j < m; ++j) {
                                    w.tok[j] = mtp[j];
                                    w.pstep[j] = p_mtp[j];
                                }
                                for (int j = 0; j < add; ++j) {
                                    w.tok[m + j] = outb[j];
                                    w.pstep[m + j] = ps;
                                    w.phas_top2[m + j] = false;
                                }
                                w.L = m + add;
                                w.sam_toks = add;
                            }
                        }
                        {
                            const int cap = std::min(w.max_v, batch::kMaxDraftPerSlot);
                            int32_t rbuf[batch::kMaxDraftPerSlot + 4] = {};
                            int rn = 0, rml = 0;
                            bool r_shared = false;
                            if (cap > 0) {
                                rn = batch_dual_sam_[size_t(sp.bank)].propose(
                                    hist.data(), hl, rbuf, cap, &rml);
                            }
                            if (rn <= 0 || rml < 4) {
                                rn = 0; rml = 0;
                                if (has_vocab && cap > 0) {
                                    slot_sam::Hit rh = batch_slot_sam_[size_t(sp.bank)].query(
                                        sam_corpus, hist.data(), hl, nullptr, 0, 4, rbuf, cap);
                                    if (rh.run > 0 && rh.length >= 4) {
                                        rn = rh.run; rml = rh.length;
                                    }
                                }
                            }
                            if ((rn <= 0 || rml < 4) && ssam_on && cap > 0) {
                                int sml = 0;
                                const int sn = batch_shared_sam().query(
                                    hist.data(), hl, rbuf, cap, shared_sam_min_ml, &sml);
                                if (sn > 0 && sml >= shared_sam_min_ml) {
                                    rn = sn; rml = sml; r_shared = true;
                                }
                            }
                            if (rn > 0 && rml >= shared_sam_min_ml) {
                                const bool agrees = (L_mtp > 0) && (rbuf[0] == mtp[0]) &&
                                                    (rn > w.L);
                                const float p0 = (L_mtp > 0) ? p_mtp[0] : 0.f;
                                if (agrees || (p0 < 0.55f && rml >= (r_shared ? shared_sam_min_ml : 6)) ||
                                    (r_shared && rml >= shared_sam_min_ml + 1 && rn > w.L)) {
                                    const int take = std::min(rn, w.max_v);
                                    const float ps_root = r_shared ? ((rml >= 8) ? 0.94f : 0.90f) : 0.90f;
                                    if (L_mtp > 0 && mtp[0] != rbuf[0]) {
                                        w.alt_root_tok = mtp[0];
                                        w.alt_root_p = std::max(0.05f, p0);
                                        w.root_overridden_by_sam = true;
                                    }
                                    for (int j = 0; j < take; ++j) {
                                        w.tok[j] = rbuf[j];
                                        w.pstep[j] = ps_root;
                                        w.phas_top2[j] = false;
                                    }
                                    w.L = take;
                                    w.sam_toks = take;
                                }
                            }
                        }
                    }
                    if (w.L > w.max_v) w.L = w.max_v;
                    for (int j = 0; j < w.L; ++j) {
                        if (w.tok[j] < 0 || w.tok[j] >= VOCAB_SIZE) { w.L = j; break; }
                    }
                    float c = 1.f;
                    for (int j = 0; j < w.L; ++j) {
                        c *= w.pstep[j];
                        w.psurv[j] = c;
                    }
                    w.alloc = 1;
                    wf_sam_toks_round += w.sam_toks;
                    if (wf_trace) {
                        wf_trace_L.push_back(w.L);
                        wf_trace_sam.push_back(w.sam_toks);
                        wf_trace_p0.push_back(L_mtp > 0 ? p_mtp[0] : 0.f);
                    }
                }
                bool any_noisy_round = false;
                for (int i = 0; i < B; ++i) {
                    if (plan.slots[size_t(i)].temperature > 0.f) { any_noisy_round = true; break; }
                }
                const int idx = std::max(0, std::min(B - 2, 6));
                int M_budget = (B >= 2) ? wf_budget[size_t(idx)] : wf_budget[0];
                if (B >= 5) M_budget = std::min(M_budget, wf_max_m_b8);
                float wf_min_p_live = wf_min_p;
                if (wf_adaptive) {
                    M_budget = scfg.max_packed_rows;
                    static const bool wf_cap_adapt_b8 = [] {
                        const char* e = std::getenv("DSV41_WF_MAX_M_B8_ADAPT");
                        return e && *e && std::atoi(e) != 0;
                    }();
                    if (wf_cap_adapt_b8 && B >= 5) M_budget = std::min(M_budget, wf_max_m_b8);
                    const bool prefill_busy = sched.prefilling_count() > 0 ||
                        (batch_queue_ && batch_queue_->has_pending());
                    const bool b4_steady = (B == 4) && !prefill_busy;
                    const auto& st = wf_adapt_st[size_t(std::clamp(B, 1, batch::kMaxBatch))];
                    static const float b4_hi_cap = []() {
                        const char* e = std::getenv("DSV41_WF_HI_CAP_B4");
                        return (e && *e) ? float(std::atof(e)) : 0.12f;
                    }();
                    static const float b8_hi_cap = []() {
                        const char* e = std::getenv("DSV41_WF_HI_CAP_B8");
                        return (e && *e) ? float(std::atof(e)) : 0.24f;
                    }();
                    static const float b4_stag_hi_cap = []() {
                        const char* e = std::getenv("DSV41_WF_HI_CAP_B4_STAG");
                        return (e && *e) ? float(std::atof(e)) : 0.14f;
                    }();
                    static const float b4_lo_cap = []() {
                        const char* e = std::getenv("DSV41_WF_LO_CAP_B4");
                        return (e && *e) ? float(std::atof(e)) : 0.06f;
                    }();
                    static const float b8_lo_cap = []() {
                        const char* e = std::getenv("DSV41_WF_LO_CAP_B8");
                        return (e && *e) ? float(std::atof(e)) : 0.08f;
                    }();
                    // Wave 73-r24: Context-aware B<=4 hi_cap (opt-in, default off = -1).
                    // Long-context diverse B<=4 (e.g. 15K Staggered C=4) has higher dU/dM
                    // (~1.35 ms/row -> p* ~0.20-0.22) than short-context RC4 (~0.15-0.16).
                    static const float b4_long_hi_cap = []() {
                        const char* e = std::getenv("DSV41_W73_WF_HI_CAP_B4_LONG");
                        return (e && *e) ? float(std::atof(e)) : -1.0f;
                    }();
                    static const int b4_long_pos_thr = []() {
                        const char* e = std::getenv("DSV41_W73_WF_LONG_POS");
                        return (e && *e) ? std::max(256, std::atoi(e)) : 4096;
                    }();
                    int max_slot_pos = 0;
                    for (int i = 0; i < B; ++i)
                        if (plan.slots[size_t(i)].pos > max_slot_pos)
                            max_slot_pos = plan.slots[size_t(i)].pos;
                    float lo_cap = (B <= 4) ? b4_lo_cap : b8_lo_cap;
                    float hi_cap = b4_steady ? b4_hi_cap : ((B <= 4) ? b4_stag_hi_cap : b8_hi_cap);
                    if (B <= 4 && b4_long_hi_cap > 0.f && max_slot_pos >= b4_long_pos_thr) {
                        hi_cap = std::max(lo_cap, b4_long_hi_cap);
                    }
                    if (any_noisy_round) {
                        if (B >= 5) {
                            if (wf_adapt_lo_b8_t1 > 0.f) lo_cap = wf_adapt_lo_b8_t1;
                            if (wf_adapt_hi_b8_t1 > 0.f) hi_cap = wf_adapt_hi_b8_t1;
                        } else {
                            if (wf_adapt_lo_b4_t1 > 0.f) lo_cap = wf_adapt_lo_b4_t1;
                            if (wf_adapt_hi_b4_t1 > 0.f) hi_cap = wf_adapt_hi_b4_t1;
                        }
                        if (hi_cap < lo_cap) hi_cap = lo_cap;
                    }
                    if (st.n >= 3 && st.t_ema > 5.0) {
                        // Marginal tok/s early-out: add a row iff p_surv > (acc/T) * dT_row.
                        // Keep staggered prefill admission lean (0.08..0.14); only allow deeper
                        // B==4 steady-state decode (0.06..0.12) when zero prefills are active/pending.
                        const float be = float((st.acc_ema / st.t_ema) * st.slope_ms);
                        wf_min_p_live = std::clamp(be, lo_cap, hi_cap);
                    } else {
                        wf_min_p_live = std::clamp(wf_min_p, lo_cap, hi_cap);
                    }
                }
                M_budget = std::max(B, std::min(M_budget, scfg.max_packed_rows));
                if (trees_on) {
                    const float eff_fork_cost = (any_noisy_round && wf_fork_cost_t1 > 0.f)
                        ? wf_fork_cost_t1 : wf_fork_cost;
                    const float eff_fork_gap_max = (any_noisy_round && wf_fork_gap_max_t1 > 0.f)
                        ? wf_fork_gap_max_t1 : wf_fork_gap_max;
                    std::vector<batch::WfTreeSlotInput> tin(static_cast<size_t>(B));
                    for (int i = 0; i < B; ++i) {
                        const auto& w = wf[size_t(i)];
                        auto& ti = tin[size_t(i)];
                        ti.bank = w.bank;
                        ti.max_v = w.max_v;
                        ti.chain_len = std::min(w.L, batch::kMaxDraftPerSlot);
                        for (int j = 0; j < ti.chain_len; ++j) {
                            ti.chain_tok[j] = w.tok[j];
                            ti.chain_pstep[j] = w.pstep[j];
                            ti.chain_gap[j] = w.pgap[j];
                            ti.top2_tok[j] = w.ptop2[j];
                            ti.has_top2[j] = w.phas_top2[j];
                        }
                        if (w.alt_root_tok >= 0 && w.alt_root_tok < VOCAB_SIZE &&
                            (ti.chain_len == 0 || w.alt_root_tok != ti.chain_tok[0])) {
                            ti.alt_root_tok = w.alt_root_tok;
                            ti.alt_root_p = w.alt_root_p;
                        }
                        if (!w.root_overridden_by_sam && w73_batch_tree_fork_on()) {
                            const auto& taux = batch_draft_tree_aux_buf();
                            if (i < int(taux.top3.size()) && taux.top3[size_t(i)] >= 0 &&
                                taux.top3[size_t(i)] < VOCAB_SIZE &&
                                taux.top3[size_t(i)] != ti.alt_root_tok) {
                                ti.root_top3_tok = taux.top3[size_t(i)];
                                ti.root_top3_gap = taux.top3_gap[size_t(i)];
                            }
                            if (B <= 4 && i < int(taux.fork_tok.size())) {
                                const auto& sp_f = plan.slots[size_t(i)];
                                const float fa = (sp_f.temperature > 0.f && wf_alpha_t1 > -1e8f) ? wf_alpha_t1 : wf_alpha;
                                const float fb = (sp_f.temperature > 0.f && wf_beta_t1 > -1e8f) ? wf_beta_t1 : wf_beta;
                                int fl = 0;
                                const int flim = std::min(3, std::max(0, w.max_v - 1));
                                for (int d = 0; d < flim && d < batch::kMaxDraftPerSlot; ++d) {
                                    const int32_t ft = taux.fork_tok[size_t(i)][size_t(d)];
                                    if (ft < 0 || ft >= VOCAB_SIZE) break;
                                    const float fg = taux.fork_gap[size_t(i)][size_t(d)];
                                    const float sig = 1.f / (1.f + std::exp(-(fa * fg + fb)));
                                    ti.fork_chain_tok[fl] = ft;
                                    ti.fork_chain_pstep[fl] = sig * std::pow(wf_decay, float(d + 1));
                                    ++fl;
                                }
                                ti.fork_chain_len = fl;
                            }
                        }
                        const auto& sp_rem = plan.slots[size_t(i)];
                        ti.remaining = sp_rem.req
                            ? std::max(1, sp_rem.req->cfg.max_tokens - sp_rem.req->output_count)
                            : std::max(0, sp_rem.output_budget_remaining);
                    }
                    std::vector<batch::WfTreeSlotOutput> tout;
                    static const int wf_no_pad_mode = []() {
                        const char* v = std::getenv("DSV41_WF_NO_BUCKET_PAD");
                        return (v && *v) ? std::atoi(v) : 0;
                    }();
                    const bool wf_pad_bucket = (wf_no_pad_mode == 0) || (wf_no_pad_mode == 2 && B >= 5);
                    static const int wf_max_fork_j = []() {
                        const char* v = std::getenv("DSV41_WF_MAX_FORK_J");
                        return (v && *v) ? std::max(1, std::min(4, std::atoi(v))) : 2;
                    }();
                    static const float wf_swap_thr = []() {
                        const char* v = std::getenv("DSV41_WF_SWAP_THR");
                        return (v && *v) ? std::max(0.0f, std::min(0.30f, float(std::atof(v)))) : 0.0f;
                    }();
                    static const float wf_rem_gamma = []() {
                        const char* v = std::getenv("DSV41_WF_REM_GAMMA");
                        return (v && *v) ? std::max(0.0f, std::min(4.0f, float(std::atof(v)))) : 0.0f;
                    }();
                    static const float wf_rem_gate = []() {
                        const char* v = std::getenv("DSV41_WF_REM_GATE");
                        return (v && *v) ? std::max(0.0f, std::min(4.0f, float(std::atof(v)))) : 0.0f;
                    }();
                    static const float wf_pad_min_p = []() {
                        const char* v = std::getenv("DSV41_WF_PAD_MIN_P");
                        return (v && *v) ? float(std::atof(v)) : -1.0f; // <0 => use wf_min_p_live (respect rem_gate!)
                    }();
                    static const int wf_lead_gap = []() {
                        const char* v = std::getenv("DSV41_WF_LEAD_GAP");
                        return (v && *v) ? std::max(0, std::atoi(v)) : 0;
                    }();
                    static const int wf_lead_max = []() {
                        const char* v = std::getenv("DSV41_WF_LEAD_MAX");
                        return (v && *v) ? std::max(0, std::min(12, std::atoi(v))) : 3;
                    }();
                    float bk_fwd_ms[65] = {};
                    float draft_ms_est = 2.9f;
                    if (wf_bucket_opt) {
                        const auto& bst = wf_adapt_st[size_t(std::clamp(B, 1, batch::kMaxBatch))];
                        for (int m = 1; m <= 64; ++m) bk_fwd_ms[m] = float(bst.t_bk[m]);
                        draft_ms_est = float(bst.draft_ema);
                    }
                    const int tot_rows = batch::build_waterfill_tree_plan(
                        tin, M_budget, wf_min_p_live, true, eff_fork_cost, eff_fork_gap_max,
                        VOCAB_SIZE, tout, wf_pad_bucket, wf_max_fork_j, wf_swap_thr, wf_rem_gamma,
                        wf_rem_gate, wf_pad_min_p, wf_lead_gap, wf_lead_max,
                        wf_bucket_opt ? bk_fwd_ms : nullptr, draft_ms_est,
                        w73_drain_for_b ? &w73_drain_cfg : nullptr);
                    int off = 0;
                    for (int i = 0; i < B; ++i) {
                        batch::SlotDecodePlan& sp = plan.slots[size_t(i)];
                        const auto& to = tout[size_t(i)];
                        sp.rows = to.rows;
                        sp.valid_drafts = to.valid_drafts;
                        sp.row_offset = off;
                        sp.tree = to.tree;
                        off += to.rows;
                        for (int j = 0; j < batch::kMaxDraftPerSlot; ++j) {
                            batch_draft_buf_[size_t(i)][size_t(j)] =
                                (j < sp.valid_drafts) ? to.draft_tokens[j] : -1;
                            sp.draft_tokens[j] = (j < sp.valid_drafts) ? to.draft_tokens[j] : 0;
                        }
                    }
                    plan.total_rows = (tot_rows == off) ? tot_rows : off;
                } else {
                    int total = B;
                    auto best_next = [&](float min_p) -> int {
                        int best = -1;
                        float bp = -1.f;
                        for (int i = 0; i < B; ++i) {
                            const WfSlotCand& w = wf[size_t(i)];
                            const int next = w.alloc - 1;
                            if (next < 0 || next >= w.L) continue;
                            const float p = w.psurv[next];
                            if (p < min_p) continue;
                            if (p > bp) { bp = p; best = i; }
                        }
                        return best;
                    };
                    while (total < M_budget) {
                        const int bi = best_next(wf_min_p_live);
                        if (bi < 0) break;
                        wf[size_t(bi)].alloc++;
                        total++;
                    }
                    static const int wf_no_pad_lin_mode = []() {
                        const char* v = std::getenv("DSV41_WF_NO_BUCKET_PAD");
                        return (v && *v) ? std::atoi(v) : 0;
                    }();
                    const bool wf_pad_lin = (wf_no_pad_lin_mode == 0) || (wf_no_pad_lin_mode == 2 && B >= 5);
                    if (wf_pad_lin && total < M_budget) {
                        static const int kBuckets[] = {8, 12, 16, 20, 24, 28, 32, 36, 40, 48, 56, 64};
                        int target = 0;
                        for (int bk : kBuckets) {
                            if (bk >= total) { target = bk; break; }
                        }
                        target = std::min(target ? target : total, M_budget);
                        if (target > total) {
                            static const float wf_pad_min_p = []() {
                                const char* e = std::getenv("DSV41_WF_PAD_MIN_P");
                                return (e && *e) ? float(std::atof(e)) : 0.10f;
                            }();
                            static const bool wf_pad_clamp_live = []() {
                                const char* e = std::getenv("DSV41_WF_PAD_CLAMP_LIVE");
                                return !e || !*e || std::atoi(e) != 0;
                            }();
                            const float eff_pad_min_p = wf_pad_clamp_live
                                ? std::max(wf_pad_min_p, wf_min_p_live) : wf_pad_min_p;
                            while (total < target) {
                                const int bi = best_next(eff_pad_min_p);
                                if (bi < 0) break;
                                wf[size_t(bi)].alloc++;
                                total++;
                            }
                        }
                    }
                    int off = 0;
                    for (int i = 0; i < B; ++i) {
                        batch::SlotDecodePlan& sp = plan.slots[size_t(i)];
                        const WfSlotCand& w = wf[size_t(i)];
                        const int rows = w.alloc;
                        sp.rows = rows;
                        sp.valid_drafts = std::min(std::max(0, rows - 1), w.L);
                        sp.row_offset = off;
                        sp.tree = batch::SlotTreeMeta{};
                        off += rows;
                        for (int j = 0; j < batch::kMaxDraftPerSlot; ++j) {
                            batch_draft_buf_[size_t(i)][size_t(j)] =
                                (j < sp.valid_drafts) ? w.tok[j] : -1;
                            sp.draft_tokens[j] = (j < sp.valid_drafts) ? w.tok[j] : 0;
                        }
                    }
                    plan.total_rows = off;
                }
                wf_sam_toks_round /= std::max(1, B);
            }
            if (!wf_active) {
                const auto& env_tg = dsv41_think_guard_env_cfg();
                for (int i = 0; i < plan.n_slots; ++i) {
                    auto& sp = plan.slots[size_t(i)];
                    int eff_cap = env_tg.max_think_toks;
                    if (sp.max_think_tokens > 0) {
                        eff_cap = (eff_cap > 0)
                            ? std::min(eff_cap, sp.max_think_tokens)
                            : sp.max_think_tokens;
                    }
                    const auto& bctx_tg = batch_ctx_[size_t(sp.bank)];
                    if (eff_cap > 0 && bctx_tg.think_st.in_think &&
                        sp.anchor != THINK_CLOSE_TOKEN_ID) {
                        const int rem_cur = std::max(0, eff_cap - bctx_tg.think_st.toks_cur);
                        const int rem_tot = std::max(0, eff_cap - bctx_tg.think_st.toks_total);
                        sp.valid_drafts = std::min(
                            sp.valid_drafts, std::max(0, std::min(rem_cur, rem_tot) - 1));
                    }
                }
            }
            batch::BatchStepCmd decode_cmd = sched.build_decode_cmd(plan, epoch++,
                                                                    batch_draft_buf_);
            if (batch_fuse_tcp_enabled() && wf_active && plan.n_slots >= 2 &&
                !batch_queue_->has_pending()) {
                bool can_fuse = true;
                int max_rem_fuse = 0;
                for (int i = 0; i < plan.n_slots; ++i) {
                    const auto& sp = plan.slots[size_t(i)];
                    if (!(sp.flags & batch::kPlanFlagUseDspark) ||
                        sp.pos < 2 || sp.output_budget_remaining <= 1) {
                        can_fuse = false;
                        break;
                    }
                    if (sp.output_budget_remaining > max_rem_fuse)
                        max_rem_fuse = sp.output_budget_remaining;
                }
                if (can_fuse) {
                    const int next_rows_mtp = std::max(1, std::min(rows_mtp_next_want, max_rem_fuse - 1));
                    decode_cmd.op = batch::kBatchOpDraftAndDecode;
                    decode_cmd.pad[0] = int32_t(batch::kBatchCmdFlagPreDraftNext |
                                                (uint32_t(next_rows_mtp & 0xff) << 8));
                    batch::finalize_batch_cmd(decode_cmd);
                }
            }
            if (!comm.broadcast_batch_cmd(&decode_cmd)) break;
            const double tr_bcast = need_clock ? now_ms() : 0.0;
            std::vector<batch::DecodeOutcome> outcomes;
            if (!batch_decode_forward(decode_cmd, outcomes)) break;
            const double tr_fwd = need_clock ? now_ms() : 0.0;
            sched.apply_decode_outcomes(plan, outcomes, vnow());
            if ((wf_adaptive || wf_bucket_opt) && cfg.tp_rank == 0 && plan.n_slots >= 1 && plan.n_slots <= batch::kMaxBatch) {
                const double round_ms = now_ms() - tr0;
                const double fwd_ms_only = tr_fwd - tr_bcast;
                const double dr_ms_only = pre_draft_hit ? 0.0 : (tr_draft - tr0);
                int acc_sum = 0;
                for (const auto& o : outcomes) acc_sum += o.accepted_rows;
                auto& st = wf_adapt_st[size_t(plan.n_slots)];
                if (wf_bucket_opt && plan.total_rows >= 1 && plan.total_rows <= 64 &&
                    fwd_ms_only > 5.0 && fwd_ms_only < 400.0) {
                    // Skip first observation per (B, M) to exclude CUDA graph capture latency.
                    const int sc = ++st.bk_seen[plan.total_rows];
                    if (sc == 2) st.t_bk[plan.total_rows] = fwd_ms_only;
                    else if (sc > 2) st.t_bk[plan.total_rows] = 0.75 * st.t_bk[plan.total_rows] + 0.25 * fwd_ms_only;
                    if (!pre_draft_hit && dr_ms_only > 0.2 && dr_ms_only < 30.0) {
                        st.draft_ema = (st.draft_n == 0) ? dr_ms_only : (0.8 * st.draft_ema + 0.2 * dr_ms_only);
                        st.draft_n++;
                    }
                }
                if (wf_adaptive && round_ms > 5.0 && round_ms < 500.0) {
                    if (st.n == 0) {
                        st.t_ema = round_ms;
                        st.acc_ema = double(acc_sum);
                    } else {
                        st.t_ema = 0.75 * st.t_ema + 0.25 * round_ms;
                        st.acc_ema = 0.75 * st.acc_ema + 0.25 * double(acc_sum);
                    }
                    if (st.n > 0 && st.last_t > 5.0 && std::abs(plan.total_rows - st.last_m) >= 2) {
                        const double obs = (round_ms - st.last_t) / double(plan.total_rows - st.last_m);
                        if (obs > 0.15 && obs < 4.0) {
                            const double cl = std::clamp(obs, 0.35, 2.50);
                            st.slope_ms = 0.85 * st.slope_ms + 0.15 * cl;
                        }
                    }
                    st.last_t = round_ms;
                    st.last_m = plan.total_rows;
                    st.n++;
                }
            }
            if (rtime) {
                const double tr_end = now_ms();
                static int rt_n = 0;
                static double s_dr = 0, s_bc = 0, s_fw = 0, s_ap = 0, s_tot = 0;
                s_dr += (tr_draft - tr0); s_bc += (tr_bcast - tr_draft);
                s_fw += (tr_fwd - tr_bcast); s_ap += (tr_end - tr_fwd); s_tot += (tr_end - tr0);
                if (++rt_n % 16 == 0) {
                    fprintf(stderr, "[ROUND_TIME B=%d k=%d n=16] draft+bc1=%.2f bc2=%.2f fwd=%.2f apply=%.2f total=%.2f ms\n",
                            plan.n_slots, plan.k_uniform, s_dr/16, s_bc/16, s_fw/16, s_ap/16, s_tot/16);
                    s_dr = s_bc = s_fw = s_ap = s_tot = 0;
                }
            }
            if (wf_trace && cfg.tp_rank == 0) {
                fprintf(stderr, "[WF_ROW B=%d M=%d]",
                        plan.n_slots, plan.total_rows);
                for (size_t i = 0; i < plan.slots.size(); ++i) {
                    const auto& sp = plan.slots[i];
                    const int acc = i < outcomes.size() ? outcomes[i].accepted_rows : -1;
                    const int Lv = i < wf_trace_L.size() ? wf_trace_L[i] : -1;
                    const int sam = i < wf_trace_sam.size() ? wf_trace_sam[i] : -1;
                    const float p0 = i < wf_trace_p0.size() ? wf_trace_p0[i] : 0.f;
                    fprintf(stderr, " b%d:r%d/acc%d/L%d/sam%d/p0=%.2f",
                            sp.bank, sp.rows, acc, Lv, sam, p0);
                    fprintf(stderr, "/g=");
                    for (int j = 0; j < sp.valid_drafts && j < acc; ++j) {
                        if (wf_raw[i][j] < 0 || wf_raw[i][j] != decode_cmd.slots[i].draft_tokens[j])
                            break;
                        fprintf(stderr, "%s%.4f", j ? "," : "", batch_draft_gap_buf_[i][j]);
                    }
                }
                fprintf(stderr, " draft=%.3f fwd=%.3f\n", tr_draft - tr0, tr_fwd - tr_bcast);
            }
            if (wf_log && cfg.tp_rank == 0) {
                static int wf_n = 0;
                static double wf_acc = 0, wf_M = 0, wf_minr = 0, wf_maxr = 0;
                static double wf_sam = 0, wf_draft = 0, wf_fwd = 0, wf_tot = 0;
                int acc_sum = 0;
                for (const auto& o : outcomes) acc_sum += o.accepted_rows;
                int minr = 1 << 30, maxr = 0;
                for (const auto& sp : plan.slots) {
                    minr = std::min(minr, sp.rows);
                    maxr = std::max(maxr, sp.rows);
                }
                const double tr_end = now_ms();
                wf_acc += acc_sum;
                wf_M += double(plan.total_rows);
                wf_minr += double(minr);
                wf_maxr += double(maxr);
                wf_sam += double(wf_sam_toks_round);
                wf_draft += (tr_draft - tr0);
                wf_fwd += (tr_fwd - tr_bcast);
                wf_tot += (tr_end - tr0);
                if (++wf_n % 16 == 0) {
                    const double Mavg = wf_M / 16.0;
                    const double accavg = wf_acc / 16.0;
                    fprintf(stderr,
                        "[WF_STATS B=%d M=%.1f acc=%.2f/rnd eff=%.1f%% min_r=%.1f max_r=%.1f sam_toks=%.1f draft_ms=%.2f fwd_ms=%.2f tok_s=%.1f]\n",
                        plan.n_slots, Mavg, accavg,
                        Mavg > 0.0 ? 100.0 * accavg / Mavg : 0.0,
                        wf_minr / 16.0, wf_maxr / 16.0, wf_sam / 16.0,
                        wf_draft / 16.0, wf_fwd / 16.0,
                        wf_acc * 1000.0 / std::max(wf_tot, 1e-3));
                    wf_acc = wf_M = wf_minr = wf_maxr = 0;
                    wf_sam = wf_draft = wf_fwd = wf_tot = 0;
                }
            }
            for (size_t i = 0; i < plan.slots.size(); ++i) {
                const int bank = plan.slots[i].bank;
                auto& c = batch_ctx_[size_t(bank)];
                if (!sched.slot(bank).active) {
                    if (c.request) batch_record_live_bank(bank, *c.request);
                    c.active = false;
                    c.request.reset();
                } else if (c.request) {
                    c.output_count = c.request->output_count;
                    c.anchor = sched.slot(bank).anchor;
                    c.pos = sched.slot(bank).pos;
                    c.anchor_pos = sched.slot(bank).anchor_pos;
                    c.anchor_emitted = true;
                }
            }
            continue;
        }
    }
}
