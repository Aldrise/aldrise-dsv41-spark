// ALDRISE DSV41 V2: TP=4 token-owner SP-64 + TMA Direct-MR prefill.
// Member definitions included inside AldriseDsv41Engine::Impl.

cudaError_t v2_prof_begin(int stage, cudaStream_t s) {
    if (!v2.profile) return cudaSuccess;
    V2State::ProfEv ev;
    ev.stage = stage;
    cudaError_t e = cudaEventCreate(&ev.a);
    if (e != cudaSuccess) return e;
    e = cudaEventCreate(&ev.b);
    if (e != cudaSuccess) { cudaEventDestroy(ev.a); return e; }
    v2.prof.push_back(ev);
    return cudaEventRecord(ev.a, s);
}

cudaError_t v2_prof_end(cudaStream_t s) {
    if (!v2.profile || v2.prof.empty()) return cudaSuccess;
    return cudaEventRecord(v2.prof.back().b, s);
}

void v2_prof_clear() {
    for (auto& ev : v2.prof) {
        if (ev.a) cudaEventDestroy(ev.a);
        if (ev.b) cudaEventDestroy(ev.b);
    }
    v2.prof.clear();
}

void v2_shutdown_buffers() {
    free_dev(v2.idx_bits); free_dev(v2.idx_bkey);
    v2.idx_bits_words = v2.idx_bkey_words = 0;
    free_dev(v2.fp8_local); free_dev(v2.qfp8); free_dev(v2.qsc);
    free_dev(v2.routes_local); free_dev(v2.fp8_full); free_dev(v2.routes_full);
    free_dev(v2.x_fp8); free_dev(v2.x_scale);
    free_dev(v2.y); free_dev(v2.ys);
    free_dev(v2.shared); free_dev(v2.tmp);
    free_dev(v2.shared_local);
    free_dev(v2.post_a); free_dev(v2.comb_a); free_dev(v2.post_b); free_dev(v2.comb_b);
    free_dev(v2.tokens); free_dev(v2.pair); free_dev(v2.weights);
    free_dev(v2.tiles);
    free_dev(v2.counts); free_dev(v2.offsets); free_dev(v2.cursor);
    free_dev(v2.tile_offsets); free_dev(v2.nt_dev);
    free_dev(v2.taps);
    free_dev(v2.decode_plan); free_dev(v2.decode_routes);
    free_dev(v2.tc_plan); free_dev(v2.tc_cold_out); free_dev(v2.tc_hot_out);
    free_dev(v2.dec_qfp8); free_dev(v2.dec_qsc);
    free_dev(v2.idx_raw); free_dev(v2.idx_pk); free_dev(v2.idx_ks);
    free_dev(v2.idx_sq); free_dev(v2.idx_thr); free_dev(v2.idx_env);
    free_dev(v2.idx_pq); free_dev(v2.idx_reject);
    v2.w2_cache.clear();
    v2.w2_fp4_cache.clear();
    v2.alloc_bytes = 0;
    v2.cap = v2.local_cap = v2.max_tiles = v2.idx_tile_cap = 0;
}

bool v2_init_buffers() {
    if (!v2_enabled) return true;
    v2_shutdown_buffers();
    v2.cap = (max_rows + 3) & ~3;
    v2.local_cap = v2.rank_map.balanced
        ? v2.cap / 4
        : std::max(MAX_VERIFY_ROWS, v2.rank_map.local_rows(cfg.tp_rank, v2.cap));
    v2.local_cap = v2_prefill_buf_rows(v2.local_cap);
    v2.max_tiles = v2_moe::E + (v2.cap * v2_moe::K + v2_moe::Rows13 - 1) / v2_moe::Rows13 + 2;
    const size_t lp = (size_t)v2.local_cap;
    const size_t cp = (size_t)v2.cap;
    const size_t pairs = cp * v2_moe::K;
    // Full replicated shared expert never uses the FP32 shared workspace;
    // decode M<=128 also needs only MAX_VERIFY_ROWS rows there.
    bool all_shared_full = cfg.num_layers > 0;
    for (int l = 0; l < cfg.num_layers && l < NUM_LAYERS; ++l) {
        const auto& sm = weights.layers[l].moe;
        if (!sm.shared_w13_full.weight || !sm.shared_w2_full.weight) all_shared_full = false;
    }
    const size_t shared_rows = all_shared_full ? (size_t)MAX_VERIFY_ROWS : cp;
    // The small-row prefill path (rows <= 64) and all other uses of x_fp8
    // fit in MAX_VERIFY_ROWS rows; large rows use the packed fp8_full rows.
    const size_t x_rows = std::min<size_t>(cp, (size_t)MAX_VERIFY_ROWS);
    const size_t dec_rows = (size_t)MAX_VERIFY_ROWS;
    bool ok = true;
    ok &= alloc_dev(&v2.fp8_local, lp * 5328, "v2 fp8 local pack");
    ok &= alloc_dev(&v2.qfp8, lp * HIDDEN_DIM, "v2 local fp8");
    ok &= alloc_dev(&v2.qsc, lp * (HIDDEN_DIM / 32), "v2 local fp8 scale");
    ok &= alloc_dev(&v2.routes_local, lp * 48, "v2 local routes");
    ok &= alloc_dev(&v2.fp8_full, cp * 5328, "v2 fp8 full gather");
    ok &= alloc_dev(&v2.routes_full, cp * 48, "v2 compact routes");
    ok &= alloc_dev(&v2.x_fp8, x_rows * HIDDEN_DIM, "v2 x fp8");
    ok &= alloc_dev(&v2.x_scale, x_rows * (HIDDEN_DIM / 32), "v2 x scale");
    ok &= alloc_dev(&v2.y, cp * v2_moe::K * v2_moe::I, "v2 W13 output");
    ok &= alloc_dev(&v2.ys, pairs * (v2_moe::I / 32), "v2 W13 output scales");
    ok &= alloc_dev(&v2.shared, shared_rows * HIDDEN_DIM, "v2 shared expert fp32");
    ok &= alloc_dev(&v2.shared_local, lp * HIDDEN_DIM, "v2 shared local bf16");
    ok &= alloc_dev(&v2.post_a, lp * HC_MULT, "v2 mhc post a");
    ok &= alloc_dev(&v2.comb_a, lp * 16, "v2 mhc comb a");
    ok &= alloc_dev(&v2.post_b, lp * HC_MULT, "v2 mhc post b");
    ok &= alloc_dev(&v2.comb_b, lp * 16, "v2 mhc comb b");
    const size_t w2_scratch_bytes = std::max(
        std::max(v2_moe::scratch_bytes(v2.cap),
                 v2_moe::tile_y_scratch_bytes(v2.cap, v2_moe::tile_y_group())),
        v2_moe_fp4::pf_moe_fp4_enabled() ? v2_moe_fp4::scratch_bytes_fp4(v2.cap, 10) : size_t(0));
    ok &= alloc_dev(&v2.tmp, (w2_scratch_bytes + 127) / sizeof(float) + 32, "v2 W2 scratch");
    ok &= alloc_dev(&v2.tokens, pairs, "v2 MoE tokens");
    ok &= alloc_dev(&v2.pair, pairs, "v2 MoE pair");
    ok &= alloc_dev(&v2.weights, pairs, "v2 MoE weights");
    ok &= alloc_dev(&v2.tiles, v2.max_tiles, "v2 MoE tiles");
    ok &= alloc_dev(&v2.counts, v2_moe::E, "v2 MoE counts");
    ok &= alloc_dev(&v2.offsets, v2_moe::E + 1, "v2 MoE offsets");
    ok &= alloc_dev(&v2.cursor, v2_moe::E + 1, "v2 MoE cursor");
    ok &= alloc_dev(&v2.tile_offsets, v2_moe::E + 1, "v2 MoE tile offsets");
    ok &= alloc_dev(&v2.nt_dev, 1, "v2 MoE nt");
    // Wave 37B/38: 8 packed short slots x 68 local tail rows (up to 256 ctx).
    ok &= alloc_dev(&v2.taps,
                    (v2.rank_map.balanced ? (size_t)544 : (size_t)128) * 15360,
                    "v2 DSpark taps");
    ok &= alloc_dev(&v2.decode_plan, 1, "v2 decode MoE plan");
    ok &= alloc_dev(&v2.tc_plan, 1, "v2 TC decode MoE plan");
    ok &= alloc_dev(&v2.tc_cold_out, (size_t)64 * HIDDEN_DIM, "v2 TC decode MoE cold fp32");
    ok &= alloc_dev(&v2.tc_hot_out, (size_t)64 * v2_moe::K * HIDDEN_DIM, "v2 TC decode MoE hot fp32");
    ok &= alloc_dev(&v2.decode_routes, dec_rows * 48, "v2 decode MoE routes");
    ok &= alloc_dev(&v2.dec_qfp8, dec_rows * HIDDEN_DIM, "v2 decode MoE fp8");
    ok &= alloc_dev(&v2.dec_qsc, dec_rows * (HIDDEN_DIM / 32), "v2 decode MoE scale");
    v2.idx_tile_cap = v2.local_cap > 0 ? v2.local_cap : 1;
    // Wave 31: size indexer scratch to the actual context instead of a
    // hardcoded 135,168-token ceiling (supports 262K prefill and 1M ctx).
    const int xml_keys = ((cfg.max_seq_len + 63) / 64) * 64;
    const int xml_pages = std::max(1, xml_keys / 64);
    ok &= alloc_dev(&v2.idx_raw, (size_t)xml_keys * 64, "v2 idx raw keys");
    ok &= alloc_dev(&v2.idx_pk, (size_t)xml_keys * 4, "v2 idx packed keys");
    ok &= alloc_dev(&v2.idx_ks, (size_t)xml_keys, "v2 idx key scales");
    ok &= alloc_dev(&v2.idx_env, (size_t)xml_pages, "v2 idx envelopes");
    ok &= alloc_dev(&v2.idx_pq, (size_t)v2.idx_tile_cap * 128, "v2 idx packed queries");
    ok &= alloc_dev(&v2.idx_sq, (size_t)v2.idx_tile_cap * 32, "v2 idx query scales");
    ok &= alloc_dev(&v2.idx_thr, (size_t)v2.idx_tile_cap, "v2 idx thresholds");
    ok &= alloc_dev(&v2.idx_reject, (size_t)v2.idx_tile_cap * (size_t)xml_pages, "v2 idx reject");
    v2.idx_bits_words = v2.idx_bkey_words = 0;
    if (cfg.max_seq_len > v2_idx::XML_SHARED_KEY_LIMIT) {
        // Worst-case global fallback sizes (see v2_mxfp4_index.cuh):
        //   bits = score_words/16 + tile_cap*16 + 4096 words
        //   bkey = score_words/8  + tile_cap + nb_max + 4096 words
        const size_t seq_ = (size_t)cfg.max_seq_len;
        const size_t rows_ = (size_t)max_rows;
        const size_t sw = std::max<size_t>(
            size_t(256) * seq_,
            size_t(std::min<int>(1024, int((rows_ + 3) / 4))) * std::min(seq_, size_t(65536)));
        const size_t nb_max = (seq_ + 7) / 8;
        v2.idx_bits_words = sw / 16 + size_t(v2.idx_tile_cap) * 16 + 4096;
        v2.idx_bkey_words = sw / 8 + size_t(v2.idx_tile_cap) + nb_max + 4096;
        ok &= alloc_dev(&v2.idx_bits, v2.idx_bits_words, "v2 idx bits scratch");
        ok &= alloc_dev(&v2.idx_bkey, v2.idx_bkey_words, "v2 idx bkey scratch");
        if (ok)
            fprintf(stderr, "[dsv41-v2] long-context indexer fallback scratch: "
                    "bits=%.1f MiB bkey=%.1f MiB (max_seq_len=%d)\n",
                    double(v2.idx_bits_words * sizeof(uint32_t)) / (1024.0 * 1024.0),
                    double(v2.idx_bkey_words * sizeof(uint32_t)) / (1024.0 * 1024.0),
                    cfg.max_seq_len);
    }
    if (!ok) {
        fprintf(stderr, "[dsv41-v2] buffer allocation failed\n");
        v2_shutdown_buffers();
        return false;
    }
    v2.alloc_bytes = (size_t)lp * (5328 + HIDDEN_DIM + HIDDEN_DIM / 32 + 48) +
                     cp * (5328 + 48) +
                     pairs * (v2_moe::I + v2_moe::I / 32 + 8) +
                     (size_t)v2.max_tiles * sizeof(v2_moe::Tile) +
                     v2_moe::scratch_bytes(v2.cap) + (v2.rank_map.balanced ? 288 : 128) * 15360 * 2 +
                     lp * (HIDDEN_DIM * sizeof(__nv_bfloat16) + (HC_MULT * 2 + 32) * sizeof(float)) +
                     x_rows * (HIDDEN_DIM + HIDDEN_DIM / 32) +
                     shared_rows * HIDDEN_DIM * sizeof(float) +
                     dec_rows * (48 + HIDDEN_DIM + HIDDEN_DIM / 32);
    const size_t base_old =
        cp * HIDDEN_DIM * sizeof(float) +
        cp * (HIDDEN_DIM + HIDDEN_DIM / 32) +
        (size_t)64 * (48 + HIDDEN_DIM + HIDDEN_DIM / 32);
    const size_t actual = shared_rows * HIDDEN_DIM * sizeof(float) +
                          x_rows * (HIDDEN_DIM + HIDDEN_DIM / 32) +
                          dec_rows * (48 + HIDDEN_DIM + HIDDEN_DIM / 32);
    v2.saved_bytes = base_old > actual ? base_old - actual : 0;
    fprintf(stderr, "[dsv41-v2] V2 buffers: shared_rows=%zu/%zu x_rows=%zu decode_rows=%zu "
            "saved %.1f MiB\n", shared_rows, cp, x_rows, dec_rows,
            double(v2.saved_bytes) / (1024.0 * 1024.0));
    return true;
}

bool v2_pack_routed() {
    if (!v2_enabled) return true;
    const bool pc_load = v2pc::load_mode();
    const bool pc_rec = v2pc::record_mode();
    const int n = std::min(cfg.num_layers, NUM_LAYERS);
    v2.w13.assign(TOTAL_LAYERS, v2_moe::W13Maps{});
    v2.w13_ready.assign(TOTAL_LAYERS, 0);
    v2.dscale.assign(TOTAL_LAYERS, V2State::DecodeLayerScales{});
    v2.decode_ready.assign(TOTAL_LAYERS, 0);
    const size_t wbytes = (size_t)v2_moe::E * v2_moe::I * (v2_moe::H / 2);
    const size_t sbytes = (size_t)v2_moe::E * v2_moe::I * (v2_moe::H / 32);
    const size_t w2bytes = (size_t)v2_moe::E * v2_moe::H * (v2_moe::I / 2);
    const size_t tw_bytes = std::max(wbytes, w2bytes);
    uint8_t *tw = nullptr, *ts = nullptr;
    using C13 = v2_decode_moe::C13;
    using C2 = v2_decode_moe::C2;
    const size_t arena_bytes = (size_t)v2_moe::E * std::max(C13::cap, C2::cap);
    uint8_t* sarena = nullptr;
    int* snext = nullptr;
    cudaError_t e = cudaSuccess;
    if (!pc_load) {
        e = cudaMalloc((void**)&tw, tw_bytes);
        if (e == cudaSuccess) e = cudaMalloc((void**)&ts, sbytes);
        if (e == cudaSuccess) e = cudaMalloc((void**)&sarena, arena_bytes);
        if (e == cudaSuccess) e = cudaMalloc((void**)&snext, sizeof(int) * v2_moe::E);
        if (e != cudaSuccess) {
            if (tw) cudaFree(tw);
            if (ts) cudaFree(ts);
            if (sarena) cudaFree(sarena);
            if (snext) cudaFree(snext);
            return cuda_ok(e, "v2 pack staging alloc");
        }
    }
    std::vector<int> next_host(v2_moe::E);
    auto encode_one = [&](auto tag, int layer, const char* which, const uint8_t* src,
                          const uint8_t* up, uint8_t** dst, int* stride) -> cudaError_t {
        using C = v2_decode_moe::Codec<decltype(tag)::value>;
        char nm[64];
        std::snprintf(nm, sizeof(nm), "v2.dscale.L%02d.%s", layer, which);
        if (pc_load) {
            size_t total = 0;
            if (!v2pc::cached_region_size(nm, &total) || total == 0 ||
                total % size_t(v2_moe::E))
                return cudaErrorInvalidValue;
            const size_t st = total / size_t(v2_moe::E);
            if (st == 0 || st > size_t(C::cap)) return cudaErrorInvalidValue;
            uint8_t* d = nullptr;
            cudaError_t ce = cudaMalloc((void**)&d, total);
            if (ce != cudaSuccess) return ce;
            if (!v2pc::restore_device_region(nm, d, total)) {
                cudaFree(d);
                return cudaErrorInvalidValue;
            }
            *dst = d;
            *stride = int(st);
            return cudaSuccess;
        }
        cudaError_t err = v2_decode_moe::prepare_scales<decltype(tag)::value>(sarena, src, up, snext, nullptr, stream);
        if (err != cudaSuccess) return err;
        err = cudaStreamSynchronize(stream);
        if (err != cudaSuccess) return err;
        err = cudaMemcpy(next_host.data(), snext, sizeof(int) * v2_moe::E, cudaMemcpyDeviceToHost);
        if (err != cudaSuccess) return err;
        const int words = *std::max_element(next_host.begin(), next_host.end());
        const int st = C::fixed + 4 * words;
        if (words < 0 || st > C::cap) return cudaErrorInvalidValue;
        uint8_t* d = nullptr;
        err = cudaMalloc((void**)&d, (size_t)v2_moe::E * st);
        if (err != cudaSuccess) return err;
        err = cudaMemcpy2DAsync(d, st, sarena, C::cap, st, v2_moe::E,
                                cudaMemcpyDeviceToDevice, stream);
        if (err != cudaSuccess) { cudaFree(d); return err; }
        *dst = d;
        *stride = st;
        if (pc_rec) v2pc::record_device_region(nm, d, (size_t)v2_moe::E * size_t(st));
        return cudaSuccess;
    };
    int packed = 0, scaled = 0;
    size_t scale_bytes = 0;
    auto eligible = [](const LayerMoeWeights& moe) {
        const auto& r = moe.routed;
        return moe.num_experts == v2_moe::E && moe.topk == v2_moe::K &&
               r.num_experts == v2_moe::E && r.first_expert == 0 &&
               r.inter_dim == v2_moe::I && r.hidden_dim == v2_moe::H &&
               r.w1_weight && r.w1_scale && r.w3_weight && r.w3_scale &&
               r.w2_weight && r.w2_scale;
    };
    for (int l = 0; l < n && e == cudaSuccess; ++l) {
        const auto& moe = weights.layers[l].moe;
        if (!eligible(moe)) continue;
        auto& r = weights.layers[l].moe.routed;
        uint8_t* w1 = const_cast<uint8_t*>(r.w1_weight);
        uint8_t* s1 = const_cast<uint8_t*>(r.w1_scale);
        uint8_t* w3 = const_cast<uint8_t*>(r.w3_weight);
        uint8_t* s3 = const_cast<uint8_t*>(r.w3_scale);
        uint8_t* w2 = const_cast<uint8_t*>(r.w2_weight);
        const uint8_t* s2 = r.w2_scale;
        // Decode scale tables MUST be built before pack_w13 overwrites
        // the raw checkpoint w1/w3 scales in place.
        e = encode_one(std::integral_constant<int, v2_decode_moe::N13>{}, l, "z13", s1, s3,
                       &v2.dscale[l].z13, &v2.dscale[l].s13);
        if (e == cudaSuccess)
            e = encode_one(std::integral_constant<int, v2_decode_moe::N2>{}, l, "z2", s2, nullptr,
                           &v2.dscale[l].z2, &v2.dscale[l].s2);
        if (e == cudaSuccess) {
            scale_bytes += (size_t)v2_moe::E * (v2.dscale[l].s13 + v2.dscale[l].s2);
            v2.decode_ready[l] = 1;
            ++scaled;
        }
        if (!pc_load) {
            if (e == cudaSuccess) e = cudaStreamSynchronize(stream);
            if (e == cudaSuccess) e = v2_moe::pack_w13(w1, s1, tw, ts, stream);
            if (e == cudaSuccess) e = cudaMemcpyAsync(w1, tw, wbytes, cudaMemcpyDeviceToDevice, stream);
            if (e == cudaSuccess) e = cudaMemcpyAsync(s1, ts, sbytes, cudaMemcpyDeviceToDevice, stream);
            if (e == cudaSuccess) e = v2_moe::pack_w13(w3, s3, tw, ts, stream);
            if (e == cudaSuccess) e = cudaMemcpyAsync(w3, tw, wbytes, cudaMemcpyDeviceToDevice, stream);
            if (e == cudaSuccess) e = cudaMemcpyAsync(s3, ts, sbytes, cudaMemcpyDeviceToDevice, stream);
            if (e == cudaSuccess) e = v2_moe::pack_w2(w2, tw, stream);
            if (e == cudaSuccess) e = cudaMemcpyAsync(w2, tw, w2bytes, cudaMemcpyDeviceToDevice, stream);
            if (e == cudaSuccess) ++packed;
        }
    }
    if (e == cudaSuccess) e = cudaStreamSynchronize(stream);
    if (tw) cudaFree(tw);
    if (ts) cudaFree(ts);
    if (sarena) cudaFree(sarena);
    if (snext) cudaFree(snext);
    if (e != cudaSuccess) return cuda_ok(e, "v2 pack routed weights");
    int maps = 0, fp4_maps = 0;
    v2.pf_moe_fp4 = v2_moe_fp4::pf_moe_fp4_enabled();
    if (v2.pf_moe_fp4) {
        v2.w13_fp4.assign(n, v2_moe_fp4::W13Fp4Maps{});
        v2.w13_fp4_ready.assign(n, 0);
    }
    for (int l = 0; l < n; ++l) {
        const auto& moe = weights.layers[l].moe;
        if (!eligible(moe)) continue;
        const auto& r = moe.routed;
        e = v2_moe::prepare_w13(v2.w13[l], r.w1_weight, r.w1_scale, r.w3_weight, r.w3_scale);
        if (e != cudaSuccess) return cuda_ok(e, "v2 prepare_w13");
        v2.w13_ready[l] = 1;
        ++maps;
        if (v2.pf_moe_fp4) {
            e = v2_moe_fp4::prepare_w13_fp4(v2.w13_fp4[l], r.w1_weight, r.w1_scale, r.w3_weight, r.w3_scale);
            if (e != cudaSuccess) return cuda_ok(e, "v2 prepare_w13_fp4");
            v2.w13_fp4_ready[l] = 1;
            ++fp4_maps;
        }
    }
    if (v2.pf_moe_fp4)
        fprintf(stderr, "[dsv41-v2] PF_MOE_FP4 enabled: %d MXFP4 TMA W13 maps (2768B agF + Blackwell mxf4 W13/W2)\n", fp4_maps);
    if (pc_load) packed = scaled;
    v2.weights_packed = true;
    fprintf(stderr, "[dsv41-v2] %s %d routed layers, %d TMA W13 maps, "
            "%d decode scale tables (%.3f GiB), weights=%.2f GiB persistent\n",
            pc_load ? "FASTBOOT restored" : "packed once (in place)", packed, maps, scaled,
            double(scale_bytes) / (1024.0 * 1024.0 * 1024.0),
            double(packed) * (2.0 * wbytes + w2bytes) / (1024.0 * 1024.0 * 1024.0));
    return true;
}

cudaError_t v2_prof_report(int rows, int layers, cudaStream_t s, float total_ms) {
    float elapsed[V2State::P_TOTAL] = {};
    for (const auto& ev : v2.prof) {
        float ms = 0.f;
        cudaError_t e = cudaEventElapsedTime(&ms, ev.a, ev.b);
        if (e != cudaSuccess) return e;
        if (ev.stage >= 0 && ev.stage < V2State::P_TOTAL) elapsed[ev.stage] += ms;
    }
    fprintf(stderr,
            "[V2_PREFILL_PROF] M=%d layers=%d sp64_attn_ms=%.3f kv_ag_ms=%.3f fp8_ag_ms=%.3f "
            "tma_moe_ms=%.3f rs_finish_ms=%.3f engram_ms=%.3f idx_ms=%.3f total_ms=%.3f tok_s=%.1f\n",
            rows, layers, elapsed[V2State::P_ATTN], elapsed[V2State::P_KV], elapsed[V2State::P_FP8],
            elapsed[V2State::P_TMA], elapsed[V2State::P_RS], elapsed[V2State::P_ENGRAM],
            elapsed[V2State::P_IDX], total_ms,
            total_ms > 0.f ? 1000.0 * double(rows) / total_ms : 0.0);
    return cudaSuccess;
}

v2_moe::W2Maps* v2_w2maps_for(int layer, const uint8_t* w2, int m) {
    for (auto& c : v2.w2_cache)
        if (c.layer == layer && c.m == m) return &c.maps;
    if (v2.w2_cache.size() >= 512) v2.w2_cache.clear();
    V2State::W2CacheEntry ent;
    ent.layer = layer;
    ent.m = m;
    if (v2_moe::prepare_w2(ent.maps, v2.y, w2, m, v2_moe::tile_y_group() != 0) != cudaSuccess) return nullptr;
    v2.w2_cache.push_back(ent);
    return &v2.w2_cache.back().maps;
}

v2_moe_fp4::W2Fp4Maps* v2_w2fp4maps_for(int layer, const uint8_t* w2, int m) {
    for (auto& c : v2.w2_fp4_cache)
        if (c.layer == layer && c.m == m) return &c.maps;
    if (v2.w2_fp4_cache.size() >= 512) v2.w2_fp4_cache.clear();
    V2State::W2Fp4CacheEntry ent;
    ent.layer = layer;
    ent.m = m;
    if (v2_moe_fp4::prepare_w2_fp4(ent.maps, v2.y, w2, m) != cudaSuccess) return nullptr;
    v2.w2_fp4_cache.push_back(ent);
    return &v2.w2_fp4_cache.back().maps;
}

// Native MXFP4 Higham CSA2 indexer for V2 token-owner cyclic rows
// (row_stride=4). Matches select_index_rows selection semantics while
// scoring pages with E2M1xE2M1 m16n8k64 MMA.
cudaError_t v2_index_mxfp4(int layer_id, const LayerAttnWeights& attn, int chunk_start,
                           int tp_rank, int M, int local_valid, bool keys_only,
                           bool index_bound, cudaStream_t s, int row_skip = 0,
                           int local_row_off = 0, bool need_cand_mask = true) {
    if (!attn.has_indexer || keys_only || local_valid <= 0) return cudaSuccess;
    if (checkpoint_prefill) return cudaErrorInvalidValue;
    const NsaMhcState::V2IndexView view = nsa_state.v2_index_view(layer_id);
    if (!view.iq || !view.iw || !view.index_k || !view.scores || !view.topk ||
        !view.cand_mask || !view.cand_local || view.tp_size != 4)
        return cudaErrorInvalidValue;
    const int ratio = attn.compress_ratio;
    const int last_pos = chunk_start + v2.rank_map.local_to_global(tp_rank, local_valid - 1);
    const int last_vis = std::min(view.max_seq_len, (last_pos + 1) / ratio);
    const bool mxfp4 = v2.mxfp4_idx && ratio > 0 && last_vis > INDEX_TOPK &&
                       last_vis <= v2_idx::XML_MAX_KEYS && view.max_seq_len > 0;
    if (!mxfp4) {
        return nsa_state.v2_index_legacy(layer_id, attn, chunk_start, tp_rank, M,
                                         local_valid, keys_only, index_bound, s, row_skip,
                                         chunk_start + M, local_row_off);
    }
    // Skipped prefix rows keep the L20 global-row mask layout. M is the
    // distance from this slice's chunk_start to the full chunk end so the
    // mask pitch matches the single-pass layer layout.
    const int mask_bytes = ((chunk_start + M + 127) / 128) * 16;
    uint8_t* cand_mask = view.cand_mask + (size_t)row_skip * mask_bytes;
    const __nv_bfloat16* iq = view.iq + (size_t)local_row_off * INDEX_HEADS * INDEX_HEAD_DIM;
    const float* iw = view.iw + (size_t)local_row_off * INDEX_HEADS;
    int32_t* topk = view.topk + (size_t)local_row_off * INDEX_TOPK;
    v2_idx::Mxfp4Scratch sc;
    sc.raw = v2.idx_raw;
    sc.pk = v2.idx_pk;
    sc.ks = v2.idx_ks;
    sc.sq = v2.idx_sq;
    sc.thr = v2.idx_thr;
    sc.env = v2.idx_env;
    sc.pq = v2.idx_pq;
    sc.reject = v2.idx_reject;
    sc.tile_cap = v2.idx_tile_cap;
    sc.bits_global = v2.idx_bits;
    sc.bkey_global = v2.idx_bkey;
    sc.bits_words = v2.idx_bits_words;
    sc.bkey_words = v2.idx_bkey_words;
    return v2_idx::run_mxfp4_index(
        iq, iw, view.index_k, view.scores, view.score_words,
        cand_mask, view.cand_local, topk, view.max_seq_len,
        tp_rank, view.tp_size, layer_id, ratio, chunk_start, M, local_valid,
        index_bound, sc, s, &v2.rank_map, chunk_start, need_cand_mask);
}

bool prefill_v2_impl(int M, int chunk_start, int omit, int prompt_rows, bool last_chunk,
                     int tail_start, int tail_rows,
                     bool verify_all_normed = false,
                     __nv_bfloat16* out_all_normed = nullptr,
                     bool echo_logprobs = false,
                     int boundary_target = -1) {
    if (!v2_enabled || !v2.ring || !v2.weights_packed) return false;
    if (M <= 0 || M > max_rows || chunk_start < 0) return false;
    if (verify_all_normed && !out_all_normed) return false;
    if (omit < 0 || omit > NUM_LAYERS - 1 - CANDIDATE_SOURCE_L || (last_chunk && omit)) return false;
    CheckpointScope no_checkpoint(nullptr);
    dsv41_v2::Ring& ring = *v2.ring;
    cudaStream_t s = stream;
    const int rank = cfg.tp_rank;
    const char* ab_env = std::getenv("DSV41_V2_AB_ATTN");
    const bool ab_attn_env = ab_env && ab_env[0] == '1' && !ab_env[1];
    static const int w2_bands_env = [] {
        const char* v = std::getenv("DSV41_V2_W2_BANDS");
        if (!v || !v[0]) return 0;
        int b = std::atoi(v);
        if (b == 4 || b == 8) return b;
        fprintf(stderr, "[dsv41-v2] unsupported DSV41_V2_W2_BANDS=%d (auto; TMA tile supports 4/8)\n", b);
        return 0;
    }();
    // Wave 26: direct RX reads are cudaHostAlloc-mapped (C2C); opt-in only.
    // The gathered HBM fp8_full path is faster for W13's 6x activation reuse.
    static const int ag_zerocopy = [] {
        const char* v = std::getenv("DSV41_V2_AG_ZEROCOPY");
        if (!v || !v[0]) return 0;
        return std::atoi(v) != 0 ? 1 : 0;
    }();
    static const int fp8_ag_slices = [] {
        const char* v = std::getenv("DSV41_V2_FP8_AG_SLICES");
        int n = (v && v[0]) ? std::atoi(v) : 1;
        return n >= 2 ? 2 : 1;
    }();
    // Wave 24-B: 544 B/row MXFP8 KV allgather on L2..L38 (bit-exact decode).
    static const int kv_ag_fp8_env = [] {
        const char* v = std::getenv("DSV41_V2_KV_AG_FP8");
        if (!v || !v[0]) return 1;
        return std::atoi(v) != 0 ? 1 : 0;
    }();
    // Wave 24-B: mhc_post emits MXFP4 straight into packed ring TX rows; only
    // the 48 B route trailer is patched (deletes the 42 MB x_l re-read pack).
    static const int mhc_mx_direct_env = [] {
        const char* v = std::getenv("DSV41_V2_MHC_MXDIRECT");
        if (!v || !v[0]) return 1;
        return std::atoi(v) != 0 ? 1 : 0;
    }();
    // Wave 21: DSV41_V2_RS_FP8=0 off (BF16 default), =1 MXFP8 on L2..L38
    // (L0/L1/L39 stay BF16), =2 MXFP8 on all layers.
    static const bool fuse_rs_mhc = [] {
        const char* v = std::getenv("DSV41_V2_FUSE_RS_MHC");
        return v && v[0] == '1' && !v[1];
    }();
    static const int rs_fp8_mode = [] {
        const char* v = std::getenv("DSV41_V2_RS_FP8");
        return (v && v[0]) ? std::atoi(v) : 0;
    }();
    static const bool align_gathers = [] {
        const char* v = std::getenv("DSV41_W54_PREFILL_ALIGN");
        return v && v[0] == '1' && !v[1];
    }();
    const V2RankMap& rmap = v2.rank_map;
    const bool asym = !rmap.balanced;
    const int M_pad = (M + 3) & ~3;
    const int local_pad = asym ? v2_rank_map_loc_pad(rmap, M_pad) : M_pad / 4;
    const int local_valid = rmap.local_rows(rank, M);
    if (M_pad > v2.cap || local_valid > v2.local_cap || (asym && local_pad > v2_rank_map_loc_pad(rmap, M_pad))) return false;
    const NsaMhcState::V2Buffers nv = nsa_state.v2_buffers();
    if (!nv.kv_local || !nv.kv_full || !nv.ag_local || !nv.ag_full ||
        nv.local_cap < local_valid || nv.max_rows_pad < M_pad) {
        fprintf(stderr, "[dsv41-v2] NsaMhcState V2 buffers missing or too small\n");
        return false;
    }
    struct W2L2Scope {
        cudaStream_t s;
        size_t lim;
        W2L2Scope(cudaStream_t st, float* tmp, int cap) : s(st), lim(0) {
            if (tmp && cap > 0) (void)v2_moe::reserve_w2_persist_l2(cap, &lim);
        }
        ~W2L2Scope() { if (lim) (void)v2_moe::clear_w2_persist_l2(s); }
    } w2_l2(s, v2.tmp, M_pad);
    const bool prof = v2.profile;
    v2_prof_clear();
    cudaEvent_t tot_a = nullptr, tot_b = nullptr;
    if (prof) {
        if (!cuda_ok(cudaEventCreate(&tot_a), "v2 prof total a")) return false;
        if (!cuda_ok(cudaEventCreate(&tot_b), "v2 prof total b")) return false;
        if (!cuda_ok(cudaEventRecord(tot_a, s), "v2 prof total record")) return false;
    }
    auto pbegin = [&](int stage) -> bool { return cuda_ok(v2_prof_begin(stage, s), "v2 prof begin"); };
    auto pend = [&]() -> bool { return cuda_ok(v2_prof_end(s), "v2 prof end"); };

#define V2_CALL(call) do { if (!cuda_ok((call), #call)) return false; } while (0)
#define V2_RING(call) do { (call); } while (0)

    const int layers_run = cfg.num_layers - omit;
    if (layers_run <= 0 || layers_run > TOTAL_LAYERS) return false;
    // P3: start Engram L1/L14 lookup + RDMA RS on a dedicated stream/worker
    // at the very beginning of the chunk (token IDs are already known).
    const LayerEngramWeights* eng_w1 =
        (layers_run > 1 && cfg.num_layers > 1 && weights.layers[1].engram.active)
            ? &weights.layers[1].engram : nullptr;
    const LayerEngramWeights* eng_w14 =
        (layers_run > 14 && cfg.num_layers > 14 && weights.layers[14].engram.active)
            ? &weights.layers[14].engram : nullptr;
    bool eng_async[2] = {false, false};
    bool eng_pre_kicked[2] = {false, false};
    struct EngForkEvents {
        cudaEvent_t rs = nullptr, wkv = nullptr;
        ~EngForkEvents() {
            if (rs) cudaEventDestroy(rs);
            if (wkv) cudaEventDestroy(wkv);
        }
    } eng_ev;
    bool eng_pre_forked[2] = {false, false};
    if (local_valid > 0 && (eng_w1 || eng_w14)) {
        (void)engram.kick_project_pair_async(eng_w1, eng_w14, comm, chunk_start, M,
                                             local_valid, layers_run);
        // W6: L1's CPU NVMe lookup + patch/dequant starts now at chunk entry,
        // overlapping Layer 0 attention/prep/W13; only the 1.5 ms Engram RS
        // runs at L0 W13. L14 starts after L1 gate_sp below.
        if (!checkpoint_prefill && eng_w1 && layers_run > 1 &&
            engram.kick_prepare_sp_async(0, chunk_start, M, s)) {
            eng_async[0] = true;
            eng_pre_kicked[0] = true;
        }
    }
    // Wave 15-B: create the fork events on EVERY rank that will fork the
    // engram RS. A rank with zero owned rows (M < 4, loc_rows == 0) still
    // participates in the ring RS and must record eng_ev.rs/wkv so its main
    // stream orders the engram RS before the W2 RS exactly like every peer.
    if (eng_w1 || eng_w14) {
        V2_CALL(cudaEventCreateWithFlags(&eng_ev.rs, cudaEventDisableTiming));
        V2_CALL(cudaEventCreateWithFlags(&eng_ev.wkv, cudaEventDisableTiming));
    }
    bool cached_attn = false; // fused-mHC only: attn coeffs already projected by prev FFN post
    bool x_mx_next = false;   // Wave 21: prev FFN post emitted MXFP4 x_norm for next wqkv_a
    const char* fmenv = std::getenv("DSV41_V2_FUSED_MHC");
    const bool fused_mhc = fmenv && fmenv[0] == '1' && !fmenv[1];
    __nv_bfloat16* x_abs = x_norm;
    __nv_bfloat16* attn_out = attn_partial;
    __nv_bfloat16* ffn_out = ffn_allred;

    if (local_valid > 0) {
        if (asym) {
            k_embed_expand_prefill_map<<<local_valid, 256, 0, s>>>(
                weights.embed, d_prefill_tokens, h_buf_a, local_valid, rank, rmap);
        } else {
            k_embed_expand_prefill<<<local_valid, 256, 0, s>>>(
                weights.embed, d_prefill_tokens, h_buf_a, local_valid, rank, 4);
        }
        V2_CALL(cudaGetLastError());
        V2_CALL(nsa_state.init_identity_pre_mix(pre_buf0, local_valid, s));
    }
    float* current = pre_buf0;
    float* attpre = pre_buf1;
    float* ffnpre = pre_buf2;
    const int tap_base = asym ? (tail_start / 128) * 128 : (tail_start / 4) * 4;
    const int tap_n = tail_rows ? (M - tap_base) : 0;
    const int tap_j0 = asym ? rmap.local_rows(rank, tap_base) : tap_base / 4;
    const int local_tap = tail_rows && local_valid > tap_j0 ? local_valid - tap_j0 : 0;

    // D2 prefill: absolute local-row indexing for persistent state buffers
    // (h_buf_a/b, pre_mix buffers, x_norm); per-layer projections and MoE
    // operate on the retained compact suffix [skip, M) described by
    // prefill_rows::skip (V1 contract, cyclic ownership preserved since
    // skip is a multiple of 256).
    // L21-23, 25-27, 29-31, 33-35 and 37-39 reuse the rows selected at L20, 24,
    // 28, 32 and 36. Address those lists in full chunk coordinates (as V1 does),
    // since each later layer keeps a shorter suffix.
    struct ListRowReset {
        NsaMhcState& state;
        ~ListRowReset() { state.v2_set_list_row(0); }
    } list_row_reset{nsa_state};
    bool norm_pending = false;
    for (int l = 0; l < layers_run; ++l) {
        const auto& w = weights.layers[l];
        const int skip = prefill_rows::skip(l, prompt_rows, chunk_start, M);
        const int rows = M - skip;
        const int rows_pad = (rows + 3) & ~3;
        const int w2_bands = w2_bands_env ? w2_bands_env : (rows_pad <= 8192 ? 8 : 4);
        const int j_off = asym ? rmap.local_rows(rank, skip) : skip / 4;
        const int loc_rows = local_valid - j_off;
        nsa_state.v2_set_list_row(j_off);
        const int loc_pad = asym ? v2_rank_map_loc_pad(rmap, rows_pad) : rows_pad / 4;
        const bool keys_only = prompt_rows && !last_chunk && l >= CANDIDATE_SOURCE_L && l + 1 == layers_run;
        const bool x_preq = x_mx_next;
        x_mx_next = false;
        const bool engnext = (l + 1 < layers_run) && weights.layers[l + 1].engram.active;
        bool eng_pre_forked_now = false;
        if (w.engram.active) {
            if (prof && !pbegin(V2State::P_ENGRAM)) return false;
            const int eslot = layer_engram_slot(l);
            // The forked engram RS + WKV GEMM was issued on shared_stream in
            // the previous layer for EVERY rank (including zero-row ranks);
            // join its completion event on every rank so the GPU stream order
            // stays identical across the 4 TP ranks.
            if (eslot >= 0 && eng_pre_forked[eslot]) {
                V2_CALL(cudaStreamWaitEvent(s, eng_ev.wkv, 0));
                eng_pre_forked[eslot] = false;
            }
            if (local_valid > 0) {
                V2_CALL(engram.gate_sp(w.engram, h_buf_a, local_valid, s));
                // W6: start L14 prepare immediately after L1 gate_sp is enqueued.
                // The event recorded on s orders proj_stream after the L1 wait.
                if (!checkpoint_prefill && eslot == 0 && eng_w14 && layers_run > 14 &&
                    !eng_pre_kicked[1] &&
                    engram.kick_prepare_sp_async(1, chunk_start, M, s)) {
                    eng_async[1] = true;
                    eng_pre_kicked[1] = true;
                }
            }
            norm_pending = false;
            if (prof && !pend()) return false;
        }
        __nv_bfloat16* h_a = h_buf_a + (size_t)j_off * HC_FLAT_DIM;
        __nv_bfloat16* h_b = h_buf_b + (size_t)j_off * HC_FLAT_DIM;
        float* cur_l = current + (size_t)j_off * HC_MULT;
        float* attpre_l = attpre + (size_t)j_off * HC_MULT;
        float* ffnpre_l = ffnpre + (size_t)j_off * HC_MULT;
        __nv_bfloat16* x_l = x_abs + (size_t)j_off * HIDDEN_DIM;
        // mHC collapse + RMSNorm on retained cyclic rows (may be fused from
        // the previous layer's mHC post expand).
        if (loc_rows > 0 && !norm_pending) {
            V2_CALL(nsa_state.mhc_collapse_rmsnorm(h_a, cur_l, w.attn_norm, x_l, loc_rows, s));
        }
        if (tail_rows && l >= 37 && l <= 39 && local_tap > 0) {
            V2_CALL(nsa_state.extract_dspark_tap(
                h_buf_a + (size_t)tap_j0 * HC_FLAT_DIM, v2.taps, l - 37, local_tap, s));
        }
        // ---- Attention sublayer ----
        const int cw_comp = w.attn.compress_ratio == 2 ? 4096 : 2048;
        // Wave 15-B: the shared-expert path (and therefore the FP8 gather
        // width / W2 shared pointer) must be identical on all 4 ranks even
        // when M < 4 leaves rank 3 with loc_rows == 0. Decide from the map
        // minimum across ranks, never from this rank's own loc_rows.
        int min_loc_rows = 1 << 30;
        for (int rr = 0; rr < 4; ++rr) {
            const int rj = rmap.local_rows(rr, skip);
            const int rl = rmap.local_rows(rr, M) - rj;
            if (rl < min_loc_rows) min_loc_rows = rl;
        }
        const bool all_ranks_have_rows = min_loc_rows > 0;
        const bool use_shared_full = all_ranks_have_rows &&
            w.moe.shared_w13_full.weight != nullptr && w.moe.shared_w2_full.weight != nullptr;
        bool mhc_ffn_forked = false;
        bool shared_forked = false;
        bool quant_done = false;
        bool q_precomputed = false;
        // H must be a multiple of 1024: H_ab is aligned to 256-row GEMM blocks
        // globally and locA = H_ab/4 is aligned to 256-row local GEMM blocks,
        // so every A/B row matches the single-pass blocked GEMM exactly.
        const int H_ab = ((rows / 2) & ~1023);
        const bool ab_use = ab_attn_env && !fused_mhc && !checkpoint_prefill && !keys_only &&
                            !asym && rows >= 4096 && H_ab >= 2048 && (rows - H_ab) >= 1024;
        const bool use_pf_fp4 = v2.pf_moe_fp4 && !checkpoint_prefill && !ab_use && use_shared_full && rows > 64 && l < (int)v2.w13_fp4_ready.size() && v2.w13_fp4_ready[l];
        const bool rs_fp8_layer = rs_fp8_mode == 2 || (rs_fp8_mode == 1 && l >= 2 && l <= 38);
        const bool use_rs_fp8 = rs_fp8_mode > 0 && rs_fp8_layer && use_pf_fp4 && !asym &&
                                !checkpoint_prefill && rows >= 2048 && loc_pad > 0 &&
                                !v2_moe_fp4::w2detail::w2_red_on();
        // Wave 13: 2-slice bndA -> MXFP4 agF overlap (DSV41_V2_FP8_AG_SLICES=2).
        const bool slice_ag = use_pf_fp4 && fp8_ag_slices >= 2 && !fused_mhc && !asym &&
                              !checkpoint_prefill && rows >= 2048 && all_ranks_have_rows && loc_pad >= 16;
        const bool zero_copy_ag = ag_zerocopy && use_pf_fp4 && !slice_ag && !asym &&
                                  !checkpoint_prefill && rows > 64 && loc_pad > 0;
        const bool kv_save_active = nsa_state.v2_verify_save_active();
        const int kv_w = (kv_ag_fp8_env && !ab_attn_env && !kv_save_active && l >= 2 && l <= 38 &&
                          loc_pad <= v2.local_cap) ? 544 : 1024;
        // Ring::kick_allgather pipelines four bands for >=1 MiB and a
        // 64-byte *local byte stride*. Pad only packed wire rows. Both
        // packers zero the tail. Keep GEMM, KV state, routing and RS at
        // the original extents (in particular, never route padding).
        const bool align_wire = align_gathers && !asym && !ab_use && !checkpoint_prefill;
        const int ag_w = use_pf_fp4 ? 2768 : 5328;
        const int ag_aligned = (loc_pad + 3) & ~3;
        const int ag_pad = align_wire && loc_pad * ag_w >= (1 << 20) &&
            ag_aligned <= v2.local_cap && 4 * ag_aligned <= v2.cap ? ag_aligned : loc_pad;
        const int kv_aligned = (loc_pad + 1) & ~1;
        const int kv_pad = align_wire && kv_w == 544 && loc_pad * kv_w >= (1 << 20) &&
            kv_aligned <= std::min(v2.local_cap, nv.local_cap) &&
            4 * kv_aligned <= nv.max_rows_pad ? kv_aligned : loc_pad;
        const bool mx_direct = mhc_mx_direct_env && use_pf_fp4 && !slice_ag && !fused_mhc &&
                               !checkpoint_prefill && !asym && loc_rows > 0 && (loc_rows == loc_pad || align_wire);
        if (!ab_use) {
        if (prof && !pbegin(V2State::P_ATTN)) return false;
        __nv_bfloat16* kv_tx = reinterpret_cast<__nv_bfloat16*>(ring.tx_mr());
        // Wave 17: DSV41_V2_KVAG_OVERLAP=1 splits v2_attn_prep so the KV
        // allgather RDMA runs concurrently with comp_wkv + idx_wq_b + wq_b.
        static const bool kvag_overlap = [] {
            const char* e = std::getenv("DSV41_V2_KVAG_OVERLAP");
            return e && e[0] == '1' && !e[1];
        }();
        const bool kvag_split = kvag_overlap && use_pf_fp4 && !asym && !checkpoint_prefill;
        // Wave 37B: pure-native split prep + wq_b overlap (lossless: identical
        // GEMMs, only the stream schedule changes). Hide KV/comp allgather
        // RDMA behind wq_b and the compressor/indexer projections.
        static const bool wqb_overlap_cfg = [] {
            const char* e = std::getenv("DSV41_V2_WQB_OVERLAP");
            return !e || std::atoi(e) != 0;
        }();
        const bool pn_split = wqb_overlap_cfg && !use_pf_fp4 && !kvag_split && !asym &&
                              !checkpoint_prefill && !ab_attn_env;
        dsv41_v2::Ring::AgHandle h_kv_ov{};
        bool kv_kicked = false;
        if (kvag_split) {
            V2_CALL(nsa_state.v2_attn_prep_kv(l, w.attn, fp8_ws, chunk_start + skip, rank, loc_rows,
                                              kv_pad, keys_only, x_l, s, kv_tx, 0,
                                              x_preq ? v2.qfp8 : nullptr,
                                              x_preq ? v2.qsc : nullptr));
            h_kv_ov = ring.kick_allgather(ring.tx_mr(), 4 * kv_pad, kv_w, s);
            kv_kicked = true;
        } else if (pn_split) {
            V2_CALL(nsa_state.v2_attn_prep_kv(l, w.attn, fp8_ws, chunk_start + skip, rank, loc_rows,
                                              kv_pad, keys_only, x_l, s, kv_tx, 0,
                                              x_preq ? v2.qfp8 : nullptr,
                                              x_preq ? v2.qsc : nullptr));
            h_kv_ov = ring.kick_allgather(ring.tx_mr(), 4 * kv_pad, kv_w, s);
            kv_kicked = true;
        } else {
            V2_CALL(nsa_state.v2_attn_prep(l, w.attn, fp8_ws, chunk_start + skip, rank, loc_rows,
                                           kv_pad, keys_only, x_l, s, kv_tx, 0,
                                           x_preq ? v2.qfp8 : nullptr,
                                           x_preq ? v2.qsc : nullptr));
        }
        if (prof && !pend()) return false;

        // Overlap the mHC attention coefficient projection (h_a only) behind
        // the KV allgather and attention state/indexer/apply.
        bool mhc_attn_forked = false;
        if (loc_rows > 0 && !cached_attn) {
            V2_CALL(cudaEventRecord(ev_mhc_fork, s));
            V2_CALL(cudaStreamWaitEvent(mhc_stream, ev_mhc_fork, 0));
            V2_CALL(nsa_state.mhc_compute_coeffs(
                h_a, w.mhc.hc_attn_fn, w.mhc.hc_attn_scale, w.mhc.hc_attn_base,
                attpre_l, v2.post_a + (size_t)j_off * HC_MULT,
                v2.comb_a + (size_t)j_off * 16, loc_rows, mhc_stream));
            V2_CALL(cudaEventRecord(ev_mhc_join, mhc_stream));
            mhc_attn_forked = true;
        }

        if (kvag_split) {
            // KV RDMA is already in flight; hide compressor locals, indexer
            // Q/weights and the full Q projection behind it.
            V2_CALL(nsa_state.v2_attn_prep_rest(l, w.attn, fp8_ws, chunk_start + skip, rank,
                                                loc_rows, loc_pad, keys_only, x_l, s));
            if (loc_rows > 0 && !keys_only) {
                bool wq_safe = !w.attn.has_indexer;
                if (!wq_safe) {
                    const NsaMhcState::V2IndexView view = nsa_state.v2_index_view(l);
                    const int ratio = w.attn.compress_ratio;
                    if (v2.mxfp4_idx && ratio > 0 && view.max_seq_len > 0) {
                        const int last_pos = (chunk_start + skip) +
                            v2.rank_map.local_to_global(rank, loc_rows - 1);
                        const int last_vis = std::min(view.max_seq_len, (last_pos + 1) / ratio);
                        wq_safe = last_vis > INDEX_TOPK && last_vis <= v2_idx::XML_MAX_KEYS;
                    }
                }
                if (wq_safe) {
                    V2_CALL(nsa_state.v2_attn_wq_b(l, w.attn, fp8_ws, chunk_start + skip, rank,
                                                   loc_rows, s));
                    q_precomputed = true;
                }
            }
        }
        else if (pn_split) {
            // Pure-native: prep_rest (compressor + indexer projections) and
            // the wq_b Q projection overlap the in-flight KV allgather; the
            // compressor allgather below overlaps wq_b on compressor layers.
            V2_CALL(nsa_state.v2_attn_prep_rest(l, w.attn, fp8_ws, chunk_start + skip, rank,
                                                loc_rows, loc_pad, keys_only, x_l, s));
            if (loc_rows > 0 && !keys_only) {
                bool wq_safe = !w.attn.has_indexer;
                if (!wq_safe) {
                    const NsaMhcState::V2IndexView view = nsa_state.v2_index_view(l);
                    const int ratio = w.attn.compress_ratio;
                    if (v2.mxfp4_idx && ratio > 0 && view.max_seq_len > 0) {
                        const int last_pos = (chunk_start + skip) +
                            v2.rank_map.local_to_global(rank, loc_rows - 1);
                        const int last_vis = std::min(view.max_seq_len, (last_pos + 1) / ratio);
                        wq_safe = last_vis > INDEX_TOPK && last_vis <= v2_idx::XML_MAX_KEYS;
                    }
                }
                if (wq_safe && !w.attn.has_compressor) {
                    V2_CALL(nsa_state.v2_attn_wq_b(l, w.attn, fp8_ws, chunk_start + skip, rank,
                                                   loc_rows, s));
                    q_precomputed = true;
                }
            }
        }
        if (prof && !pbegin(V2State::P_KV)) return false;
        if (kv_kicked)
            ring.finish_allgather(h_kv_ov, nv.kv_full, s);
        else if (asym)
            V2_RING(ring.allgather_map(ring.tx_mr(), nv.kv_full, rows, rows_pad, loc_pad, kv_w, s, rmap));
        else
            V2_RING(ring.allgather(ring.tx_mr(), nv.kv_full, 4 * kv_pad, kv_w, s));
        if (w.attn.has_compressor) {
            const int ratio = w.attn.compress_ratio;
            V2_CALL(nsa_state.v2_comp_pack4(ratio, loc_rows, loc_pad, ring.tx_mr(), s));
            if (pn_split && !asym) {
                dsv41_v2::Ring::AgHandle h_comp =
                    ring.kick_allgather(ring.tx_mr(), rows_pad, cw_comp, s);
                if (loc_rows > 0 && !keys_only && !q_precomputed) {
                    bool wq_safe = !w.attn.has_indexer;
                    if (!wq_safe) {
                        const NsaMhcState::V2IndexView view = nsa_state.v2_index_view(l);
                        const int lratio = w.attn.compress_ratio;
                        if (v2.mxfp4_idx && lratio > 0 && view.max_seq_len > 0) {
                            const int last_pos = (chunk_start + skip) +
                                v2.rank_map.local_to_global(rank, loc_rows - 1);
                            const int last_vis =
                                std::min(view.max_seq_len, (last_pos + 1) / lratio);
                            wq_safe = last_vis > INDEX_TOPK && last_vis <= v2_idx::XML_MAX_KEYS;
                        }
                    }
                    if (wq_safe) {
                        V2_CALL(nsa_state.v2_attn_wq_b(l, w.attn, fp8_ws, chunk_start + skip,
                                                       rank, loc_rows, s));
                        q_precomputed = true;
                    }
                }
                ring.finish_allgather(h_comp, nv.ag_full, s);
            } else if (asym)
                V2_RING(ring.allgather_map(ring.tx_mr(), nv.ag_full, rows, rows_pad, loc_pad, cw_comp, s, rmap));
            else
                V2_RING(ring.allgather(ring.tx_mr(), nv.ag_full, rows_pad, cw_comp, s));
            V2_CALL(nsa_state.v2_comp_unpack4(ratio, rows, rows_pad, s));
        }
        if (prof && !pend()) return false;

        if (prof && !pbegin(V2State::P_ATTN)) return false;
        V2_CALL(nsa_state.v2_attn_state(l, w.attn, fp8_ws, chunk_start + skip, rank, rows, rows_pad,
                                        loc_rows, loc_pad, keys_only, true, s));
        if (prof && !pend()) return false;
        if (keys_only) {
            if (mhc_attn_forked) V2_CALL(cudaStreamWaitEvent(s, ev_mhc_join, 0));
            break;
        }

        if (prof && !pbegin(V2State::P_IDX)) return false;
        if (w.attn.has_indexer && loc_rows > 0) {
            if (v2.mxfp4_idx)
                V2_CALL(v2_index_mxfp4(l, w.attn, chunk_start + skip, rank, rows, loc_rows,
                                       keys_only, true, s, skip, 0, layers_run > 24));
            else
                V2_CALL(nsa_state.v2_index_legacy(l, w.attn, chunk_start + skip, rank, rows,
                                                  loc_rows, keys_only, true, s, skip));
        }
        if (prof && !pend()) return false;

        if (prof && !pbegin(V2State::P_ATTN)) return false;
        if (loc_rows > 0) {
            V2_CALL(nsa_state.v2_attn_apply(l, w.attn, fp8_ws, chunk_start + skip, rank,
                                            loc_rows, attn_out, s, 0, q_precomputed));
            if (!cached_attn) {
                if (mhc_attn_forked) {
                    V2_CALL(cudaStreamWaitEvent(s, ev_mhc_join, 0));
                } else {
                    V2_CALL(nsa_state.mhc_compute_coeffs(
                        h_a, w.mhc.hc_attn_fn, w.mhc.hc_attn_scale, w.mhc.hc_attn_base,
                        attpre_l, v2.post_a + (size_t)j_off * HC_MULT,
                        v2.comb_a + (size_t)j_off * 16, loc_rows, s));
                }
            }
            cached_attn = false;
            const float* attn_post = v2.post_a + (size_t)j_off * HC_MULT;
            const float* attn_comb = v2.comb_a + (size_t)j_off * 16;
            const bool fuse_quant = !checkpoint_prefill;
            if (fused_mhc) {
                V2_CALL(nsa_state.mhc_post_and_next_coeffs(
                    attn_out, h_a, attn_post, attn_comb, h_b,
                    attpre_l, w.ffn_norm, x_l, nullptr, -1,
                    w.mhc.hc_ffn_fn, w.mhc.hc_ffn_scale, w.mhc.hc_ffn_base,
                    ffnpre_l, v2.post_b + (size_t)j_off * HC_MULT,
                    v2.comb_b + (size_t)j_off * 16, loc_rows, s, nullptr,
                    fuse_quant ? v2.qfp8 : nullptr, fuse_quant ? v2.qsc : nullptr));
                quant_done = fuse_quant;
            } else if (!slice_ag) {
                if (mx_direct) {
                    // Wave 24-B: emit MXFP4 straight into the 2768 B ring TX rows
                    // while x_l is in registers; only the 48 B route trailer is
                    // patched later (no 42 MB x_l re-read in pack_mxfp4_route).
                    V2_CALL(nsa_state.mhc_post_and_next_collapse(
                        attn_out, h_a, attn_post, attn_comb, h_b,
                        attpre_l, w.ffn_norm, x_l, nullptr, -1, loc_rows, s, nullptr,
                        fuse_quant ? v2.qfp8 : nullptr, fuse_quant ? v2.qsc : nullptr,
                        reinterpret_cast<uint8_t*>(ring.tx_mr()), nullptr, 2768));
                } else {
                    V2_CALL(nsa_state.mhc_post_and_next_collapse(
                        attn_out, h_a, attn_post, attn_comb, h_b,
                        attpre_l, w.ffn_norm, x_l, nullptr, -1, loc_rows, s, nullptr,
                        fuse_quant ? v2.qfp8 : nullptr, fuse_quant ? v2.qsc : nullptr));
                }
                quant_done = fuse_quant;
            }
        }
        if (prof && !pend()) return false;

        // ---- FFN (MoE) sublayer: quantize + route retained rows ----
        if (prof && !pbegin(V2State::P_TMA)) return false;
        if (slice_ag) {
            // Wave 13: 2-slice mhc_post/route/pack -> MXFP4 agF overlap.
            // Slice 0 packs into ring TX and kicks; slice 1 computes into
            // v2.fp8_local while slice 0 transfers; slice 1 agF overlaps the
            // forked shared expert + mHC FFN coeffs.
            const int b1 = (loc_pad / 2) & ~3;
            const int len1 = ag_pad - b1;
            const int v0 = std::min(loc_rows, b1);
            const int v1 = std::max(0, loc_rows - b1);
            if (b1 <= 0 || len1 <= 0) return cuda_ok(cudaErrorInvalidValue, "slice_ag split");
            const float* attn_post = v2.post_a + (size_t)j_off * HC_MULT;
            const float* attn_comb = v2.comb_a + (size_t)j_off * 16;
            auto post_slice = [&](int b, int vr) -> bool {
                if (vr <= 0) return true;
                return cuda_ok(nsa_state.mhc_post_and_next_collapse(
                    attn_out + (size_t)b * HIDDEN_DIM,
                    h_a + (size_t)b * HC_FLAT_DIM,
                    attn_post + (size_t)b * HC_MULT,
                    attn_comb + (size_t)b * 16,
                    h_b + (size_t)b * HC_FLAT_DIM,
                    attpre_l + (size_t)b * HC_MULT,
                    w.ffn_norm, x_l + (size_t)b * HIDDEN_DIM,
                    nullptr, -1, vr, s, nullptr,
                    v2.qfp8 + (size_t)b * HIDDEN_DIM,
                    v2.qsc + (size_t)b * (HIDDEN_DIM / 32)),
                    "slice mhc_post_and_next_collapse");
            };
            if (!post_slice(0, v0)) return false;
            if (v0 > 0)
                V2_CALL(moe_ws.route_sp(x_l, w.moe, v2.routes_local, v0, s, 2048));
            V2_CALL(v2_moe_fp4::launch_pack_mxfp4_route(
                x_l, v2.routes_local, reinterpret_cast<uint8_t*>(ring.tx_mr()),
                v0, b1, 0, 0, s));
            dsv41_v2::Ring::AgHandle h_ag0 = ring.kick_allgather(ring.tx_mr(), 4 * b1, 2768, s);
            if (!post_slice(b1, v1)) return false;
            if (v1 > 0)
                V2_CALL(moe_ws.route_sp(
                    x_l + (size_t)b1 * HIDDEN_DIM, w.moe,
                    reinterpret_cast<uint8_t*>(v2.routes_local) + (size_t)b1 * 48,
                    v1, s, 2048));
            V2_CALL(v2_moe_fp4::launch_pack_mxfp4_route(
                x_l, v2.routes_local, v2.fp8_local,
                v1, len1, b1, 0, s));
            // Wave 19: plain non-banded completion (rank-interleaved gather:
            // full row 4*j+r = rank r local row j, so slice0 rows 0..4*b1-1
            // map exactly to global tokens and slice1 at +4*b1 rows maps
            // global rows 4*(b1+j)+r, bit-identical to SLICES=1).
            ring.finish_allgather(h_ag0, v2.fp8_full, s);
            if (prof && !pend()) return false;
            if (prof && !pbegin(V2State::P_FP8)) return false;
            dsv41_v2::Ring::AgHandle h_ag1 = ring.kick_allgather(v2.fp8_local, 4 * len1, 2768, s);
            if (use_shared_full) {
                V2_CALL(cudaEventRecord(ev_shared_fork, s));
                V2_CALL(cudaStreamWaitEvent(shared_stream, ev_shared_fork, 0));
                V2_CALL(moe_ws.v2_shared_full_bf16(v2.qfp8, v2.qsc, w.moe, fp8_ws,
                                                   v2.shared_local, loc_rows, shared_stream));
                V2_CALL(cudaEventRecord(ev_shared_done, shared_stream));
                shared_forked = true;
            }
            if (!fused_mhc && loc_rows > 0) {
                V2_CALL(cudaEventRecord(ev_mhc_fork, s));
                V2_CALL(cudaStreamWaitEvent(mhc_stream, ev_mhc_fork, 0));
                V2_CALL(nsa_state.mhc_compute_coeffs(
                    h_b, w.mhc.hc_ffn_fn, w.mhc.hc_ffn_scale, w.mhc.hc_ffn_base,
                    ffnpre_l, v2.post_b + (size_t)j_off * HC_MULT,
                    v2.comb_b + (size_t)j_off * 16, loc_rows, mhc_stream));
                V2_CALL(cudaEventRecord(ev_mhc_join, mhc_stream));
                mhc_ffn_forked = true;
            }
            ring.finish_allgather(h_ag1, v2.fp8_full + (size_t)(4 * b1) * 2768, s);
            if (prof && !pend()) return false;
            if (shared_forked) {
                V2_CALL(cudaStreamWaitEvent(s, ev_shared_done, 0));
                shared_forked = false;
            }
            if (mhc_ffn_forked) {
                V2_CALL(cudaStreamWaitEvent(s, ev_mhc_join, 0));
                mhc_ffn_forked = false;
            }
        } else {
        // Wave 26: keep the shared-expert fork right before the FP8 ring
        // allgather (r37 schedule). Forking it before route_sp contends with
        // route_sp/patch inside the timed TMA window; the shared expert is
        // shorter than fp8_ag so earlier launch adds no overlap benefit.
        if (loc_rows > 0) {
            if (!quant_done)
                V2_CALL(fp8_ws.quantize_act(x_l, v2.qfp8, v2.qsc, loc_rows, HIDDEN_DIM, s));
            V2_CALL(moe_ws.route_sp(x_l, w.moe, v2.routes_local, loc_rows, s, 2048));
        }
        if (use_pf_fp4) {
            if (mx_direct) {
                V2_CALL(v2_moe_fp4::launch_patch_route_mxfp4(
                    reinterpret_cast<uint8_t*>(ring.tx_mr()), v2.routes_local,
                    loc_rows, ag_pad, 0, 0, s));
            } else {
                V2_CALL(v2_moe_fp4::launch_pack_mxfp4_route(
                    x_l, v2.routes_local, reinterpret_cast<uint8_t*>(ring.tx_mr()),
                    loc_rows, ag_pad, 0, 0, s));
            }
        } else {
            v2_prefill_detail::k_pack_fp8_route<<<ag_pad, 256, 0, s>>>(
                v2.qfp8, v2.qsc, v2.routes_local, reinterpret_cast<uint8_t*>(ring.tx_mr()),
                loc_rows, ag_pad);
            V2_CALL(cudaGetLastError());
        }
        if (prof && !pend()) return false;

        if (use_shared_full && !shared_forked) {
            V2_CALL(cudaEventRecord(ev_shared_fork, s));
            V2_CALL(cudaStreamWaitEvent(shared_stream, ev_shared_fork, 0));
            V2_CALL(moe_ws.v2_shared_full_bf16(v2.qfp8, v2.qsc, w.moe, fp8_ws,
                                               v2.shared_local, loc_rows, shared_stream));
            V2_CALL(cudaEventRecord(ev_shared_done, shared_stream));
            shared_forked = true;
        }
        if (!fused_mhc && loc_rows > 0) {
            V2_CALL(cudaEventRecord(ev_mhc_fork, s));
            V2_CALL(cudaStreamWaitEvent(mhc_stream, ev_mhc_fork, 0));
            V2_CALL(nsa_state.mhc_compute_coeffs(
                h_b, w.mhc.hc_ffn_fn, w.mhc.hc_ffn_scale, w.mhc.hc_ffn_base,
                ffnpre_l, v2.post_b + (size_t)j_off * HC_MULT,
                v2.comb_b + (size_t)j_off * 16, loc_rows, mhc_stream));
            V2_CALL(cudaEventRecord(ev_mhc_join, mhc_stream));
            mhc_ffn_forked = true;
        }
        if (prof && !pbegin(V2State::P_FP8)) return false;
        if (asym)
            V2_RING(ring.allgather_map(ring.tx_mr(), v2.fp8_full, rows, rows_pad, loc_pad, ag_w, s, rmap));
        else if (zero_copy_ag) {
            dsv41_v2::Ring::AgHandle h_ag = ring.kick_allgather(ring.tx_mr(), 4 * ag_pad, ag_w, s);
            ring.finish_allgather_rx(h_ag, s);
        } else
            V2_RING(ring.allgather(ring.tx_mr(), v2.fp8_full, 4 * ag_pad, ag_w, s));
        if (prof && !pend()) return false;
        // Finish the full shared expert and mHC FFN coefficients before W13
        // so they do not contend with TMA MoE on the SMs. shared_full is
        // shorter than fp8_ag, so this adds no wait on the critical path.
        if (shared_forked) {
            V2_CALL(cudaStreamWaitEvent(s, ev_shared_done, 0));
            shared_forked = false;
        }
        if (mhc_ffn_forked) {
            V2_CALL(cudaStreamWaitEvent(s, ev_mhc_join, 0));
            mhc_ffn_forked = false;
        }
        }
        } else {
        // ---- A/B split attention: 2 x H attention halves + 1 x rows MoE ----
        const int rowsB = rows - H_ab;
        const int rowsB_pad = (rowsB + 3) & ~3;
        const int locA = H_ab / 4;
        const int locB = loc_rows - locA;
        const int locB_pad = rowsB_pad / 4;
        const int startA = chunk_start + skip;
        const int startB = startA + H_ab;
        __nv_bfloat16* const kv_tx = reinterpret_cast<__nv_bfloat16*>(ring.tx_mr());
        __nv_bfloat16* const xB = x_l + (size_t)locA * HIDDEN_DIM;
        __nv_bfloat16* const attn_outB = attn_out + (size_t)locA * HIDDEN_DIM;
        __nv_bfloat16* const h_aB = h_a + (size_t)locA * HC_FLAT_DIM;
        __nv_bfloat16* const h_bB = h_b + (size_t)locA * HC_FLAT_DIM;
        float* const post_aA = v2.post_a + (size_t)j_off * HC_MULT;
        float* const comb_aA = v2.comb_a + (size_t)j_off * 16;
        float* const post_aB = post_aA + (size_t)locA * HC_MULT;
        float* const comb_aB = comb_aA + (size_t)locA * 16;
        float* const attpreA = attpre_l;
        float* const attpreB = attpre_l + (size_t)locA * HC_MULT;
        if (prof && !pbegin(V2State::P_ATTN)) return false;

        // 1. Prep A into TX; publish kv_A non-blocking.
        V2_CALL(nsa_state.v2_attn_prep(l, w.attn, fp8_ws, startA, rank, locA, locA,
                                       keys_only, x_l, s, kv_tx, 0));
        bool mhc_attn_forked = false;
        if (loc_rows > 0 && !cached_attn) {
            V2_CALL(cudaEventRecord(ev_mhc_fork, s));
            V2_CALL(cudaStreamWaitEvent(mhc_stream, ev_mhc_fork, 0));
            V2_CALL(nsa_state.mhc_compute_coeffs(
                h_a, w.mhc.hc_attn_fn, w.mhc.hc_attn_scale, w.mhc.hc_attn_base,
                attpre_l, post_aA, comb_aA, loc_rows, mhc_stream));
            V2_CALL(cudaEventRecord(ev_mhc_join, mhc_stream));
            mhc_attn_forked = true;
        }
        dsv41_v2::Ring::AgHandle h_kvA = ring.kick_allgather(ring.tx_mr(), H_ab, 1024, s);

        // 2. While NIC sends kv_A, prep B into its device staging buffer.
        V2_CALL(nsa_state.v2_attn_prep(l, w.attn, fp8_ws, startB, rank, locB, locB_pad,
                                       keys_only, xB, s, nv.kv_stage, locA));

        dsv41_v2::Ring::AgHandle h_kvB{};
        dsv41_v2::Ring::AgHandle h_cA{}, h_cB{};
        if (!w.attn.has_compressor) {
            // 3. Gather kv_A -> kv_full[0..H), then publish kv_B.
            ring.finish_allgather(h_kvA, nv.kv_full, s);
            h_kvB = ring.kick_allgather(nv.kv_stage, rowsB_pad, 1024, s);

            // 4. While NIC sends kv_B: full A attention + mHC + quant/route/pack(A).
            V2_CALL(nsa_state.v2_attn_state(l, w.attn, fp8_ws, startA, rank, H_ab, H_ab,
                                            locA, locA, keys_only, true, s, 0, 0));
            if (w.attn.has_indexer && locA > 0) {
                if (v2.mxfp4_idx)
                    V2_CALL(v2_index_mxfp4(l, w.attn, startA, rank, rows, locA,
                                           keys_only, true, s, skip, 0, layers_run > 24));
                else
                    V2_CALL(nsa_state.v2_index_legacy(l, w.attn, startA, rank, rows,
                                                      locA, keys_only, true, s, skip,
                                                      startA + rows, 0));
            }
            V2_CALL(nsa_state.v2_attn_apply(l, w.attn, fp8_ws, startA, rank,
                                            locA, attn_out, s, 0));
            if (mhc_attn_forked) V2_CALL(cudaStreamWaitEvent(s, ev_mhc_join, 0));
            V2_CALL(nsa_state.mhc_post_and_next_collapse(
                attn_out, h_a, post_aA, comb_aA, h_b,
                attpreA, w.ffn_norm, x_l, nullptr, -1, locA, s, nullptr,
                v2.qfp8, v2.qsc));
            V2_CALL(moe_ws.route_sp(x_l, w.moe, v2.routes_local, locA, s, 2048));
            v2_prefill_detail::k_pack_fp8_route<<<locA, 256, 0, s>>>(
                v2.qfp8, v2.qsc, v2.routes_local, v2.fp8_local, locA, locA, 0, 0);
            V2_CALL(cudaGetLastError());

            // 5. Gather kv_B, publish fp8_A; hide fp8_A behind the full B pipeline.
            ring.finish_allgather(h_kvB, reinterpret_cast<uint8_t*>(nv.kv_full) +
                                  (size_t)H_ab * 1024, s);
            dsv41_v2::Ring::AgHandle h_fp8A = ring.kick_allgather(v2.fp8_local, H_ab, 5328, s);

            V2_CALL(nsa_state.v2_attn_state(l, w.attn, fp8_ws, startB, rank, rowsB, rowsB_pad,
                                            locB, locB_pad, keys_only, true, s, H_ab, H_ab));
            if (w.attn.has_indexer && locB > 0) {
                if (v2.mxfp4_idx)
                    V2_CALL(v2_index_mxfp4(l, w.attn, startB, rank, rowsB, locB,
                                           keys_only, true, s, skip + H_ab, locA, layers_run > 24));
                else
                    V2_CALL(nsa_state.v2_index_legacy(l, w.attn, startB, rank, rowsB,
                                                      locB, keys_only, true, s, skip + H_ab,
                                                      startB + rowsB, locA));
            }
            V2_CALL(nsa_state.v2_attn_apply(l, w.attn, fp8_ws, startB, rank,
                                            locB, attn_outB, s, locA));
            V2_CALL(nsa_state.mhc_post_and_next_collapse(
                attn_outB, h_aB, post_aB, comb_aB, h_bB,
                attpreB, w.ffn_norm, xB, nullptr, -1, locB, s, nullptr,
                v2.qfp8 + (size_t)locA * HIDDEN_DIM,
                v2.qsc + (size_t)locA * (HIDDEN_DIM / 32)));
            if (!fused_mhc) {
                V2_CALL(cudaEventRecord(ev_mhc_fork, s));
                V2_CALL(cudaStreamWaitEvent(mhc_stream, ev_mhc_fork, 0));
                V2_CALL(nsa_state.mhc_compute_coeffs(
                    h_b, w.mhc.hc_ffn_fn, w.mhc.hc_ffn_scale, w.mhc.hc_ffn_base,
                    ffnpre_l, v2.post_b + (size_t)j_off * HC_MULT,
                    v2.comb_b + (size_t)j_off * 16, loc_rows, mhc_stream));
                V2_CALL(cudaEventRecord(ev_mhc_join, mhc_stream));
                mhc_ffn_forked = true;
            }
            V2_CALL(moe_ws.route_sp(xB, w.moe,
                                    reinterpret_cast<uint8_t*>(v2.routes_local) +
                                        (size_t)locA * 48, locB, s, 2048));
            v2_prefill_detail::k_pack_fp8_route<<<locB_pad, 256, 0, s>>>(
                v2.qfp8, v2.qsc, v2.routes_local, v2.fp8_local, locB, locB_pad, locA, locA);
            V2_CALL(cudaGetLastError());

            ring.finish_allgather(h_fp8A, v2.fp8_full, s);
            dsv41_v2::Ring::AgHandle h_fp8B = ring.kick_allgather(
                v2.fp8_local + (size_t)locA * 5328, rowsB_pad, 5328, s);
            if (use_shared_full) {
                V2_CALL(moe_ws.v2_shared_full_bf16(v2.qfp8, v2.qsc, w.moe, fp8_ws,
                                                   v2.shared_local, loc_rows, s));
            }
            ring.finish_allgather(h_fp8B, v2.fp8_full + (size_t)H_ab * 5328, s);
        } else {
            // Compressor layers: kv_A -> comp_A -> kv_B -> A -> comp_B -> B.
            const int ratio = w.attn.compress_ratio;
            ring.finish_allgather(h_kvA, nv.kv_full, s);
            V2_CALL(nsa_state.v2_comp_pack4(ratio, locA, locA, ring.tx_mr(), s, 0));
            h_cA = ring.kick_allgather(ring.tx_mr(), H_ab, cw_comp, s);
            // While comp_A is sent, pack B compressor rows into staging.
            V2_CALL(nsa_state.v2_comp_pack4(ratio, locB, locB_pad, nv.comp_stage, s, locA));
            ring.finish_allgather(h_cA, nv.ag_full, s);
            V2_CALL(nsa_state.v2_comp_unpack4(ratio, H_ab, H_ab, s, 0));
            h_kvB = ring.kick_allgather(nv.kv_stage, rowsB_pad, 1024, s);

            // A pipeline while kv_B sends.
            V2_CALL(nsa_state.v2_attn_state(l, w.attn, fp8_ws, startA, rank, H_ab, H_ab,
                                            locA, locA, keys_only, true, s, 0, 0));
            if (w.attn.has_indexer && locA > 0) {
                if (v2.mxfp4_idx)
                    V2_CALL(v2_index_mxfp4(l, w.attn, startA, rank, rows, locA,
                                           keys_only, true, s, skip, 0, layers_run > 24));
                else
                    V2_CALL(nsa_state.v2_index_legacy(l, w.attn, startA, rank, rows,
                                                      locA, keys_only, true, s, skip,
                                                      startA + rows, 0));
            }
            V2_CALL(nsa_state.v2_attn_apply(l, w.attn, fp8_ws, startA, rank,
                                            locA, attn_out, s, 0));
            if (mhc_attn_forked) V2_CALL(cudaStreamWaitEvent(s, ev_mhc_join, 0));
            V2_CALL(nsa_state.mhc_post_and_next_collapse(
                attn_out, h_a, post_aA, comb_aA, h_b,
                attpreA, w.ffn_norm, x_l, nullptr, -1, locA, s, nullptr,
                v2.qfp8, v2.qsc));
            V2_CALL(moe_ws.route_sp(x_l, w.moe, v2.routes_local, locA, s, 2048));
            v2_prefill_detail::k_pack_fp8_route<<<locA, 256, 0, s>>>(
                v2.qfp8, v2.qsc, v2.routes_local, v2.fp8_local, locA, locA, 0, 0);
            V2_CALL(cudaGetLastError());

            ring.finish_allgather(h_kvB, reinterpret_cast<uint8_t*>(nv.kv_full) +
                                  (size_t)H_ab * 1024, s);
            h_cB = ring.kick_allgather(nv.comp_stage, rowsB_pad, cw_comp, s);
            ring.finish_allgather(h_cB, nv.ag_full, s);
            V2_CALL(nsa_state.v2_comp_unpack4(ratio, rowsB, rowsB_pad, s, H_ab));

            // B pipeline.
            V2_CALL(nsa_state.v2_attn_state(l, w.attn, fp8_ws, startB, rank, rowsB, rowsB_pad,
                                            locB, locB_pad, keys_only, true, s, H_ab, H_ab));
            if (w.attn.has_indexer && locB > 0) {
                if (v2.mxfp4_idx)
                    V2_CALL(v2_index_mxfp4(l, w.attn, startB, rank, rowsB, locB,
                                           keys_only, true, s, skip + H_ab, locA, layers_run > 24));
                else
                    V2_CALL(nsa_state.v2_index_legacy(l, w.attn, startB, rank, rowsB,
                                                      locB, keys_only, true, s, skip + H_ab,
                                                      startB + rowsB, locA));
            }
            V2_CALL(nsa_state.v2_attn_apply(l, w.attn, fp8_ws, startB, rank,
                                            locB, attn_outB, s, locA));
            V2_CALL(nsa_state.mhc_post_and_next_collapse(
                attn_outB, h_aB, post_aB, comb_aB, h_bB,
                attpreB, w.ffn_norm, xB, nullptr, -1, locB, s, nullptr,
                v2.qfp8 + (size_t)locA * HIDDEN_DIM,
                v2.qsc + (size_t)locA * (HIDDEN_DIM / 32)));
            if (!fused_mhc) {
                V2_CALL(cudaEventRecord(ev_mhc_fork, s));
                V2_CALL(cudaStreamWaitEvent(mhc_stream, ev_mhc_fork, 0));
                V2_CALL(nsa_state.mhc_compute_coeffs(
                    h_b, w.mhc.hc_ffn_fn, w.mhc.hc_ffn_scale, w.mhc.hc_ffn_base,
                    ffnpre_l, v2.post_b + (size_t)j_off * HC_MULT,
                    v2.comb_b + (size_t)j_off * 16, loc_rows, mhc_stream));
                V2_CALL(cudaEventRecord(ev_mhc_join, mhc_stream));
                mhc_ffn_forked = true;
            }
            V2_CALL(moe_ws.route_sp(xB, w.moe,
                                    reinterpret_cast<uint8_t*>(v2.routes_local) +
                                        (size_t)locA * 48, locB, s, 2048));
            v2_prefill_detail::k_pack_fp8_route<<<locB_pad, 256, 0, s>>>(
                v2.qfp8, v2.qsc, v2.routes_local, v2.fp8_local, locB, locB_pad, locA, locA);
            V2_CALL(cudaGetLastError());

            // A packed rows -> fp8 gather A; hide behind shared expert.
            dsv41_v2::Ring::AgHandle h_fp8A = ring.kick_allgather(v2.fp8_local, H_ab, 5328, s);
            if (use_shared_full) {
                V2_CALL(moe_ws.v2_shared_full_bf16(v2.qfp8, v2.qsc, w.moe, fp8_ws,
                                                   v2.shared_local, loc_rows, s));
            }
            ring.finish_allgather(h_fp8A, v2.fp8_full, s);
            dsv41_v2::Ring::AgHandle h_fp8B = ring.kick_allgather(
                v2.fp8_local + (size_t)locA * 5328, rowsB_pad, 5328, s);
            ring.finish_allgather(h_fp8B, v2.fp8_full + (size_t)H_ab * 5328, s);
        }
        cached_attn = false;
        if (prof && !pend()) return false;
        }

        // ---- TMA W13 + shared expert ----
        if (prof && !pbegin(V2State::P_TMA)) return false;
        const int64_t mpairs = (int64_t)rows * v2_moe::K;
        const int pblocks_e = (int)((mpairs + 255) / 256);
        const bool fast_rows = rows > 64;
        if (!fast_rows) {
            V2_CALL(cudaMemsetAsync(v2.counts, 0, (size_t)v2_moe::E * sizeof(int32_t), s));
            v2_prefill_detail::k_unpack_fp8_route<<<rows, 256, 0, s>>>(
                v2.fp8_full, v2.x_fp8, v2.x_scale, rows);
            V2_CALL(cudaGetLastError());
        }
        V2_CALL(cudaMemsetAsync(v2.counts, 0, (size_t)v2_moe::E * sizeof(int32_t), s));
        if (use_pf_fp4) {
            if (zero_copy_ag) {
                V2_CALL(v2_moe_fp4::launch_count_experts_compact_fp4_rx(
                    reinterpret_cast<const uint8_t*>(ring.tx_mr()),
                    (uint32_t)ring.bank_bytes(),
                    reinterpret_cast<const uint32_t*>(ring.ctrl_dev()),
                    (uint32_t)ag_pad * 2768u,
                    v2.routes_full, v2.counts, rows, s));
            } else {
                V2_CALL(v2_moe_fp4::launch_count_experts_compact_fp4(
                    v2.fp8_full, v2.routes_full, v2.counts, rows, s));
            }
        } else {
            v2_prefill_detail::k_count_experts_compact<<<pblocks_e, 256, 0, s>>>(
                v2.fp8_full, v2.routes_full, v2.counts, rows);
            V2_CALL(cudaGetLastError());
        }
        v2_prefill_detail::k_prefix_tiles<<<1, 512, 0, s>>>(
            v2.counts, v2.offsets, v2.cursor, v2.tile_offsets, v2.tiles, v2.nt_dev);
        V2_CALL(cudaGetLastError());
        if (use_pf_fp4) {
            V2_CALL(v2_moe_fp4::launch_scatter_pairs_compact_fp4(
                v2.routes_full, v2.cursor, v2.tokens, v2.weights, v2.pair, rows, s));
        } else {
            v2_prefill_detail::k_scatter_pairs_compact<<<pblocks_e, 256, 0, s>>>(
                v2.routes_full, v2.cursor, v2.tokens, v2.weights, v2.pair, rows);
            V2_CALL(cudaGetLastError());
        }
        if (!v2.w13_ready[l]) return false;
        if (!use_shared_full) {
            if (fast_rows)
                V2_CALL(moe_ws.v2_shared_fp32_rows(v2.fp8_full, 5328, 5120, w.moe, fp8_ws,
                                                   v2.shared, rows, s));
            else
                V2_CALL(moe_ws.v2_shared_fp32(v2.x_fp8, v2.x_scale, w.moe, fp8_ws, v2.shared, rows, s));
        }
        bool eng_fork_now = false;
        int eng_fork_slot = -1;
        // Wave 15-B: this decision is intentionally independent of loc_rows /
        // local_valid so every rank forks its engram RS at the same point.
        // Previously rank 3 (loc_rows == 0 at M=3) skipped the fork, executed
        // W2 RS first and only then its project_sp engram RS, while ranks 0..2
        // executed engram RS (gated by eng_ev.rs) before W2 RS -> RDMA seq
        // wire mismatch at the first M < 4 reply-prefill chunk.
        if (!checkpoint_prefill && engnext && l + 1 < 15) {
            const int nslot = layer_engram_slot(l + 1);
            if (nslot >= 0 && weights.layers[l + 1].engram.active &&
                prefill_rows::skip(l + 1, prompt_rows, chunk_start, M) == 0) {
                eng_fork_now = true;
                eng_fork_slot = nslot;
            }
        }
        if (eng_fork_now) V2_CALL(cudaEventRecord(ev_shared_fork, s));
        static const int w13_blocks = [] {
            const char* v = std::getenv("DSV41_V2_W13_BLOCKS");
            int b = 48;
            if (v && v[0]) b = std::atoi(v);
            return b > 0 ? b : 48;
        }();
        if (use_pf_fp4) {
            if (zero_copy_ag)
                V2_CALL(v2_moe_fp4::launch_v2_tma_w13_fp4_dev(
                    v2.w13_fp4[l], v2.fp8_full, v2.fp8_full + 2560,
                    v2.tiles, v2.nt_dev, v2.tokens, v2.weights,
                    v2.y, v2.ys, 2768, 2768, w13_blocks, s,
                    reinterpret_cast<const uint8_t*>(ring.tx_mr()),
                    (uint32_t)ring.bank_bytes(),
                    reinterpret_cast<const uint32_t*>(ring.ctrl_dev()),
                    (uint32_t)ag_pad * 2768u));
            else
                V2_CALL(v2_moe_fp4::launch_v2_tma_w13_fp4_dev(
                    v2.w13_fp4[l], v2.fp8_full, v2.fp8_full + 2560,
                    v2.tiles, v2.nt_dev, v2.tokens, v2.weights,
                    v2.y, v2.ys, 2768, 2768, w13_blocks, s));
        } else if (fast_rows)
            V2_CALL(v2_moe::launch_v2_tma_w13_dev(v2.w13[l], v2.fp8_full, v2.fp8_full + 5120,
                                                  v2.tiles, v2.nt_dev, v2.tokens, v2.weights,
                                                  v2.y, v2.ys, 5328, 5328, w13_blocks, s));
        else
            V2_CALL(v2_moe::launch_v2_tma_w13_dev(v2.w13[l], v2.x_fp8, v2.x_scale,
                                                  v2.tiles, v2.nt_dev, v2.tokens, v2.weights,
                                                  v2.y, v2.ys, HIDDEN_DIM, HIDDEN_DIM / 32, w13_blocks, s));
        if (eng_fork_now) {
            const int nslot = eng_fork_slot;
            const auto& ew = weights.layers[l + 1].engram;
            V2_CALL(cudaStreamWaitEvent(shared_stream, ev_shared_fork, 0));
            const bool prepared = eng_pre_kicked[nslot] && eng_async[nslot];
            if (prepared) {
                // d_embed_local was filled on proj_stream during earlier
                // layers; shared_stream only runs the ~1.5 ms RDMA RS.
                V2_CALL(engram.wait_prepare_sp(nslot, shared_stream));
                V2_CALL(engram.reduce_scatter_sp(nslot, comm, M, local_valid,
                                                 shared_stream, &ring));
                eng_async[nslot] = false;
            } else {
                // Zero-row ranks and checkpoint paths prepare locally then
                // join the same ring RS on shared_stream (collective-safe:
                // reduce_scatter_sp always calls the ring for M > 0).
                V2_CALL(engram.project_sp_rs(nslot, ew, fp8_ws, comm, chunk_start, M, local_valid,
                                             shared_stream, &ring));
            }
            V2_CALL(cudaEventRecord(eng_ev.rs, shared_stream));
            V2_CALL(engram.wkv_gemm_sp(ew, fp8_ws, local_valid, shared_stream));
            V2_CALL(cudaEventRecord(eng_ev.wkv, shared_stream));
            eng_pre_forked[nslot] = true;
            eng_pre_forked_now = true;
        }
        if (prof && !pend()) return false;

        // ---- Direct-MR W2 + ring ReduceScatter ----
        if (prof && !pbegin(V2State::P_RS)) return false;
        v2_moe::W2Maps* w2maps = nullptr;
        v2_moe_fp4::W2Fp4Maps* w2fp4maps = nullptr;
        if (use_pf_fp4) {
            w2fp4maps = v2_w2fp4maps_for(l, w.moe.routed.w2_weight, rows_pad);
            if (!w2fp4maps) return cuda_ok(cudaErrorInvalidValue, "v2 prepare_w2_fp4");
        } else {
            w2maps = v2_w2maps_for(l, w.moe.routed.w2_weight, rows_pad);
            if (!w2maps) return cuda_ok(cudaErrorInvalidValue, "v2 prepare_w2");
        }
        if (eng_pre_forked_now) V2_CALL(cudaStreamWaitEvent(s, eng_ev.rs, 0));
        auto rs = asym ? ring.begin_rs_map(rows_pad, loc_pad, rows, w2_bands, s, rmap)
                       : (use_rs_fp8 ? ring.begin_rs_mxfp8(rows_pad, w2_bands, s)
                                     : ring.begin_rs(rows_pad, w2_bands, s));
        if (w2_l2.lim) (void)v2_moe::enable_w2_persist_l2(v2.tmp, rows_pad, w2_l2.lim, s);
        if (use_pf_fp4) {
            V2_CALL(v2_moe_fp4::launch_v2_directmr_w2_fp4_dev(
                *w2fp4maps, v2.ys, w.moe.routed.w2_scale, v2.tiles, v2.nt_dev, v2.pair, rows_pad,
                use_shared_full ? nullptr : v2.shared, v2.tmp,
                reinterpret_cast<__nv_bfloat16*>(rs.tx_mr),
                rs.band_ready, 0, w2_bands, s, rs.ready_value,
                -1, &rmap, loc_pad, use_rs_fp8));
        } else {
            V2_CALL(v2_moe::launch_v2_directmr_w2_dev(
                *w2maps, v2.ys, w.moe.routed.w2_scale, v2.tiles, v2.nt_dev, v2.pair, rows_pad,
                use_shared_full ? nullptr : v2.shared, v2.tmp,
                reinterpret_cast<__nv_bfloat16*>(rs.tx_mr),
                rs.band_ready, 0, w2_bands, s, rs.ready_value,
                checkpoint_prefill ? 0 : -1, &rmap, loc_pad,
                v2.y, v2_moe::tile_y_group()));
        }
        if (w2_l2.lim) (void)v2_moe::disable_w2_persist_l2(s);
        const bool fuse_next = (l + 1 < layers_run) && !weights.layers[l + 1].engram.active &&
                               loc_rows > 0;
        // Only replace the existing mode 0/5 collapse. Coefficient fusion,
        // Engram boundaries, checkpoint and terminal expand keep finish_rs.
        const bool direct_rs = fuse_rs_mhc && use_rs_fp8 && fuse_next && !fused_mhc;
        if (direct_rs) ring.wait_rs_mxfp8(rs, s);
        else ring.finish_rs(rs, ffn_out, s);
        if (shared_forked) V2_CALL(cudaStreamWaitEvent(s, ev_shared_done, 0));
        if (mhc_ffn_forked) V2_CALL(cudaStreamWaitEvent(s, ev_mhc_join, 0));
        if (prof && !pend()) return false;

        // ---- mHC post-FFN expand (+ fused next-layer attn collapse) ----
        if (prof && !pbegin(V2State::P_ATTN)) return false;
        const __nv_bfloat16* shared_add = use_shared_full ? v2.shared_local : nullptr;
        bool mx_next = false;
        if (loc_rows > 0) {
            const float* ffn_post = v2.post_b + (size_t)j_off * HC_MULT;
            const float* ffn_comb = v2.comb_b + (size_t)j_off * 16;
            if (fuse_next) {
                const int next_skip = prefill_rows::skip(l + 1, prompt_rows, chunk_start, M);
                const bool next_keys_only = prompt_rows && !last_chunk &&
                    (l + 1) >= CANDIDATE_SOURCE_L && (l + 1) + 1 == layers_run;
                const auto& na = weights.layers[l + 1].attn;
                mx_next = !checkpoint_prefill && !ab_attn_env && !asym && !next_keys_only &&
                          next_skip == skip && loc_rows > 64 &&
                          (l + 1) < (int)v2.w13_fp4_ready.size() &&
                          na.pf_dense_fp4 && na.pf_dense_fp4->active &&
                          (!fused_mhc || (!na.has_indexer && !na.has_compressor));
                uint8_t* mq4 = mx_next ? v2.qfp8 : nullptr;
                uint8_t* mqs = mx_next ? v2.qsc : nullptr;
                if (direct_rs) {
                    V2_CALL(ring.post_rs_mhc(rs, h_b, ffn_post, ffn_comb, h_a, ffnpre_l,
                                            weights.layers[l + 1].attn_norm, x_l, loc_rows, s,
                                            shared_add, mq4, mqs));
                } else if (fused_mhc) {
                    V2_CALL(nsa_state.mhc_post_and_next_coeffs(
                        ffn_out, h_b, ffn_post, ffn_comb, h_a, ffnpre_l,
                        weights.layers[l + 1].attn_norm, x_l, nullptr, -1,
                        weights.layers[l + 1].mhc.hc_attn_fn,
                        weights.layers[l + 1].mhc.hc_attn_scale,
                        weights.layers[l + 1].mhc.hc_attn_base,
                        cur_l, v2.post_a + (size_t)j_off * HC_MULT,
                        v2.comb_a + (size_t)j_off * 16, loc_rows, s, shared_add,
                        nullptr, nullptr, mq4, mqs));
                } else {
                    V2_CALL(nsa_state.mhc_post_and_next_collapse(
                        ffn_out, h_b, ffn_post, ffn_comb, h_a, ffnpre_l,
                        weights.layers[l + 1].attn_norm, x_l, nullptr, -1,
                        loc_rows, s, shared_add,
                        nullptr, nullptr, mq4, mqs));
                }
            } else {
                V2_CALL(nsa_state.mhc_post_expand(ffn_out, h_b, ffn_post, ffn_comb, h_a,
                                                  loc_rows, s, shared_add));
            }
        }
        x_mx_next = mx_next;
        norm_pending = fuse_next;
        cached_attn = fuse_next && fused_mhc;
        if (prof && !pend()) return false;

        if (engnext) {
            const int nslot = layer_engram_slot(l + 1);
            const bool async_next = (nslot >= 0 && eng_async[nslot] && l + 1 < 15);
            const bool forked_next = (nslot >= 0 && eng_pre_forked[nslot]);
            if (!async_next && !forked_next) {
                if (prof && !pbegin(V2State::P_ENGRAM)) return false;
                V2_CALL(engram.project_sp(nslot, weights.layers[l + 1].engram,
                                          fp8_ws, comm, chunk_start, M, local_valid, s, &ring));
                if (prof && !pend()) return false;
            }
        }
        float* old = current;
        current = ffnpre;
        ffnpre = attpre;
        attpre = old;
    }

    // Join any preforked Engram WKV GEMM on shared_stream before tail work.
    for (int q = 0; q < 2; ++q) {
        if (eng_pre_forked[q]) {
            V2_CALL(cudaStreamWaitEvent(s, eng_ev.wkv, 0));
            eng_pre_forked[q] = false;
        }
    }
    // P3: join the async Engram worker/stream before any legacy RDMA
    // collective from the main stream (tail taps / final norm).
    V2_CALL(engram.join_project_async());
    if (tail_rows) {
        if (asym) {
            const int tap_rows_pad = (tap_n + 3) & ~3;
            const int tap_loc_pad = v2_rank_map_loc_pad(rmap, tap_rows_pad);
            const size_t tap_row_bytes = 15360u * 2u;
            if (local_tap > 0)
                V2_CALL(cudaMemcpyAsync(ring.tx_mr(), v2.taps,
                                        (size_t)local_tap * tap_row_bytes,
                                        cudaMemcpyDeviceToDevice, s));
            if (local_tap < tap_loc_pad)
                V2_CALL(cudaMemsetAsync(reinterpret_cast<uint8_t*>(ring.tx_mr()) +
                                            (size_t)local_tap * tap_row_bytes,
                                        0, (size_t)(tap_loc_pad - local_tap) * tap_row_bytes, s));
            V2_RING(ring.allgather_map(ring.tx_mr(), d_tail_taps, tap_n, tap_rows_pad,
                                       tap_loc_pad, 15360 * 2, s, rmap));
        } else {
            V2_CALL(comm.allgather_rows(v2.taps, d_tail_taps, tap_n, 15360 * 2, s));
        }
        V2_CALL(dspark.seed_rings(d_tail_taps + (size_t)(tail_start - tap_base) * 15360,
                                  weights, nsa_state, fp8_ws, chunk_start + tail_start,
                                  tail_rows, s));
    }

    if (echo_logprobs) {
        // Wave 31: exact chunked prompt_logprobs from the final post-L39
        // residual state, reusing wide_normed + wide_logits (zero extra VRAM).
        if (!wide_normed || !wide_logits) return false;
        cudaError_t le = w31::prompt_logprobs_chunk_balanced(
            nsa_state, h_buf_a, current, weights.final_norm, weights.lm_head_bf16_tp,
            tp_vocab_shard(cfg.tp_size), vocab_offset, valid_rows_shard,
            cfg.tp_rank, &ring, wide_normed, wide_logits, M, chunk_start,
            d_prefill_tokens, boundary_target, s);
        if (!cuda_ok(le, "prompt_logprobs_chunk")) return false;
    }

    if (verify_all_normed) {
        // Wave 24: prefill-backed wide CopySam verification needs the final
        // normalized hidden row for every verified token in global order.
        if (local_valid > 0) {
            V2_CALL(nsa_state.mhc_collapse_rmsnorm(
                h_buf_a, current, weights.final_norm, x_abs, local_valid, s));
        }
        if (asym)
            V2_RING(ring.allgather_map(x_abs, out_all_normed, M, M_pad, local_pad,
                                       HIDDEN_DIM * 2, s, rmap));
        else
            V2_RING(ring.allgather(x_abs, out_all_normed, M_pad, HIDDEN_DIM * 2, s));
    } else if (last_chunk) {
        const int owner = rmap.global_to_owner(M - 1);
        const int local_j = rmap.global_to_local(M - 1);
        if (rank == owner && local_j < local_valid) {
            V2_CALL(nsa_state.mhc_collapse_rmsnorm(
                h_buf_a + (size_t)local_j * HC_FLAT_DIM, current + (size_t)local_j * HC_MULT,
                weights.final_norm, x_abs, 1, s));
        }
        __nv_bfloat16* full4 = x_abs + (size_t)8 * HIDDEN_DIM;
        V2_CALL(comm.allgather_rows(x_abs, full4, 4, 2 * HIDDEN_DIM, s));
        V2_CALL(cudaMemcpyAsync(final_normed, full4 + (size_t)owner * HIDDEN_DIM,
                                HIDDEN_DIM * 2, cudaMemcpyDeviceToDevice, s));
    }

    if (prof) {
        V2_CALL(cudaEventRecord(tot_b, s));
        V2_CALL(cudaEventSynchronize(tot_b));
        float total_ms = 0.f;
        V2_CALL(cudaEventElapsedTime(&total_ms, tot_a, tot_b));
        V2_CALL(v2_prof_report(M, layers_run, s, total_ms));
        cudaEventDestroy(tot_a);
        cudaEventDestroy(tot_b);
        v2_prof_clear();
    }
    return true;
#undef V2_CALL
#undef V2_RING
}

bool prefill_v2(int M, int chunk_start, int omit, int prompt_rows, bool last_chunk,
                int tail_start, int tail_rows,
                bool verify_all_normed = false,
                __nv_bfloat16* out_all_normed = nullptr,
                bool echo_logprobs = false,
                int boundary_target = -1) {
    try {
        return prefill_v2_impl(M, chunk_start, omit, prompt_rows, last_chunk, tail_start, tail_rows,
                               verify_all_normed, out_all_normed, echo_logprobs, boundary_target);
    } catch (const std::exception& ex) {
        fprintf(stderr, "[dsv41-v2] prefill exception: %s\n", ex.what());
        return false;
    }
}


// The scalar launch in Impl immediately below this include has a fixed
// <<<1,512>>> configuration. Select its kernel at enqueue/capture time,
// then restore the original name on this single expansion. The hybrid
// and TMA launches as well as direct users of v2_decode_plan are unchanged.
#pragma push_macro("k_v2_build_decode_plan")
#define k_v2_build_decode_plan _Pragma("pop_macro(\"k_v2_build_decode_plan\")") \
    (v2_decode_moe::plan_builder(M, ::aldrise_dsv41::k_v2_build_decode_plan))
