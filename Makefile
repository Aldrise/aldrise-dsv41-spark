# ALDRISE Engine DSV41 — Pure C++17 / CUDA 13 Build (NVIDIA DGX Spark GB10 sm_121a)
CUDA_HOME    ?= /usr/local/cuda
SM_ARCH      ?= sm_121a
COMPUTE_ARCH := $(patsubst sm_%,compute_%,$(SM_ARCH))
NVCC         ?= $(CUDA_HOME)/bin/nvcc
CXX          ?= g++
BUILD_DIR    ?= build
BIN_DIR      ?= bin

CXXFLAGS  := -O3 -std=c++17 -Wall -Wextra -Wno-unused-parameter -Iinclude -I$(CUDA_HOME)/include -pthread
NVCCFLAGS := -O3 -gencode arch=$(COMPUTE_ARCH),code=$(SM_ARCH) -std=c++17 --use_fast_math \
             -Iinclude -Xcompiler "-Wall -Wextra -Wno-unused-parameter -pthread"
LDFLAGS   := -L$(CUDA_HOME)/lib64 -lcublasLt -lcublas -lcuda -lcudart -libverbs -lpthread -ldl

CU_OBJS := \
	$(BUILD_DIR)/rdma_tp3_dsv41.o \
	$(BUILD_DIR)/head_screen.o \
	$(BUILD_DIR)/kernels_fp8_sm12x.o \
	$(BUILD_DIR)/kernels_mxfp4_moe.o \
	$(BUILD_DIR)/kernels_nsa_mhc.o \
	$(BUILD_DIR)/engram_tp3.o \
	$(BUILD_DIR)/dspark_drafter.o \
	$(BUILD_DIR)/dspark16_pool.o \
	$(BUILD_DIR)/engine_tp3.o

CPP_OBJS := \
	$(BUILD_DIR)/weight_loader_tp3.o \
	$(BUILD_DIR)/dual_sam.o \
	$(BUILD_DIR)/http_server.o \
	$(BUILD_DIR)/main.o

HEADERS := \
	include/dsv41_aldrise.cuh \
	include/mhc_kernels_impl.cuh \
	include/nsa_rope_quant_impl.cuh \
	include/checkpoint_math.cuh \
	include/v2_rank_map.cuh \
	include/v2_mem_log.h \
	include/v2_pdl.cuh \
	include/suffix_tree.h \
	include/comp_gemm_w10.cuh \
	include/mxfp4_draft_gemv.cuh \
	include/v2_tma_moe_fp4.cuh \
	include/v2_dec_fp4.cuh \
	include/v2_fp8x.cuh \
	include/v2_fp8h.cuh \
	include/v2_router_bf16x.cuh \
	include/v2_decode_moe.cuh \
	include/w22_decode_opt.cuh \
	include/w22_router_opt.cuh \
	include/copy_sam_w11.h \
	include/v2_pf_dense_fp4.cuh \
	include/cf_mlp_w12.h \
	include/v2_prefix_pool.h \
	include/v2_batch_scheduler.h \
	include/v2_packed_cache.h \
	include/v2_mtp_overlay.h \
	include/v2_json_utf8.h \
	include/v2_dspark16_pool.cuh \
	include/v2_packed_cache_flags.h \
	include/v2_fp4_kv_decode.cuh \
	include/v2_sparse_attn_mma.cuh \
	include/v2_topk_par_radix.cuh \
	include/v2_sparse_attn_union.cuh \
	include/v2_l2_lmhead.cuh \
	include/v2_decode_moe_tc.cuh \
	include/v2_slot_sam.h \
	include/v2_tree_spec.h \
	include/v2_dp_tree_spec.h \
	include/v2_direct_tx.cuh \
	include/v2_w72_decode_opt.cuh \
	include/v2_w72_kv_nvfp4.cuh \
	include/v2_w72_mega_mhc_fp8.cuh \
	include/v2_w73_mxfp8_gemm.cuh

all: $(BIN_DIR)/aldrise_dsv41_v2 $(BIN_DIR)/pack_engram

$(BUILD_DIR) $(BIN_DIR):
	mkdir -p $@

$(BUILD_DIR)/http_server.o: CXXFLAGS += -march=native
$(BUILD_DIR)/http_server.o: include/neon_bpe_dsv41.hpp include/v2_chat_template.h
$(BUILD_DIR)/kernels_fp8_sm12x.o: src/tp4_fast_dense.cuh include/v2_w73_mxfp8_gemm.cuh
$(BUILD_DIR)/kernels_mxfp4_moe.o: src/tp4_fast_moe.cuh
# Compile the host view where NsaMhcState::Impl is complete. The original
# attention source stays unchanged and is compiled exactly once.
$(BUILD_DIR)/kernels_nsa_mhc.o: src/kernels_nsa_mhc.cu src/tp4_fast_attn.cuh include/v2_sp64_attn.cuh src/engine_tp3.cu $(HEADERS) | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -DDSV41_NSA_PREFIX_VIEW -c src/engine_tp3.cu -o $@
$(BUILD_DIR)/head_screen.o $(BUILD_DIR)/engine_tp3.o: include/head_screen.cuh
$(BUILD_DIR)/engine_tp3.o: include/draft_width.h include/prefill_rows.h src/sp_prefill.inl src/v2_prefill.inl src/batch_engine.inl src/v2_prefill_kernels.cuh src/fork.inl src/sample.inl include/shared_gumbel.cuh include/v2_tma_moe.cuh include/v2_decode_moe.cuh include/v2_decode_plan.cuh include/v2_lean_rdma.cuh include/v2_top1_cand.cuh include/v2_sp64_attn.cuh include/v2_mxfp4_index.cuh include/v2_decode_tma.cuh include/compact.cuh include/higham_csa2.cuh include/v2_packed_anchor.cuh
$(BUILD_DIR)/engine_tp3.o $(BUILD_DIR)/engram_tp3.o $(BUILD_DIR)/rdma_tp3_dsv41.o: include/prefill_plan.h
$(BUILD_DIR)/engine_tp3.o $(BUILD_DIR)/engram_tp3.o: include/engram_layout.h
$(BUILD_DIR)/engram_tp3.o: include/v2_lean_rdma.cuh

$(BIN_DIR)/d1_unit: tests/d1_unit.cu src/kernels_nsa_mhc.cu src/kernels_mxfp4_moe.cu src/kernels_fp8_sm12x.cu $(BUILD_DIR)/kernels_nsa_mhc.o $(BUILD_DIR)/kernels_mxfp4_moe.o $(BUILD_DIR)/kernels_fp8_sm12x.o $(BUILD_DIR)/rdma_tp3_dsv41.o $(HEADERS) include/v2_decode_moe.cuh include/v2_decode_plan.cuh include/v2_top1_cand.cuh | $(BIN_DIR)
	$(NVCC) $(NVCCFLAGS) $< $(filter %.o,$^) -o $@ $(LDFLAGS)

$(BIN_DIR)/w2b_ring_test: tests/w2b_ring_test.cu include/v2_lean_rdma.cuh | $(BIN_DIR)
	$(NVCC) $(NVCCFLAGS) $< -o $@ $(LDFLAGS)

$(BIN_DIR)/test_v2_rank_map: tests/test_v2_rank_map.cu include/v2_rank_map.cuh include/v2_lean_rdma.cuh include/v2_sp64_attn.cuh include/v2_tma_moe.cuh | $(BIN_DIR)
	$(NVCC) $(NVCCFLAGS) $< -o $@ $(LDFLAGS)

$(BIN_DIR)/w2b_tma_memcheck: tests/w2b_tma_memcheck.cu include/v2_decode_tma.cuh include/v2_tma_moe.cuh include/v2_decode_moe.cuh $(HEADERS) | $(BIN_DIR)
	$(NVCC) $(NVCCFLAGS) $< -o $@ $(LDFLAGS)

$(BIN_DIR)/test_prefill_plan: tests/test_prefill_plan.cpp include/prefill_plan.h | $(BIN_DIR)
	$(CXX) $(CXXFLAGS) $< -o $@

$(BIN_DIR)/test_prefill_rows: tests/test_prefill_rows.cpp include/prefill_rows.h | $(BIN_DIR)
	$(CXX) $(CXXFLAGS) $< -o $@

$(BIN_DIR)/test_engram_layout: tests/test_engram_layout.cpp include/engram_layout.h | $(BIN_DIR)
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD_DIR)/%.o: src/%.cu $(HEADERS) | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(BUILD_DIR)/%.o: src/%.cpp $(HEADERS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BIN_DIR)/aldrise_dsv41_v2: $(CU_OBJS) $(CPP_OBJS) | $(BIN_DIR)
	$(NVCC) -O3 -gencode arch=$(COMPUTE_ARCH),code=$(SM_ARCH) -std=c++17 \
		$(CU_OBJS) $(CPP_OBJS) -o $@ $(LDFLAGS)

$(BIN_DIR)/pack_engram: tools/pack_engram.cpp | $(BIN_DIR)
	$(CXX) -O3 -std=c++17 -Wall -Wextra $< -o $@

clean:
	rm -rf $(BUILD_DIR) $(BIN_DIR)

.PHONY: all clean

# Build only. Run bin/test_determinism on an idle, reserved GPU.
$(BIN_DIR)/test_determinism: tests/test_determinism.cu src/tp4_fast_moe.cuh src/tp4_fast_attn.cuh src/kernels_nsa_mhc.cu src/kernels_mxfp4_moe.cu $(HEADERS) $(BUILD_DIR)/kernels_fp8_sm12x.o $(BUILD_DIR)/rdma_tp3_dsv41.o | $(BIN_DIR)
	$(NVCC) $(NVCCFLAGS) $< $(BUILD_DIR)/kernels_fp8_sm12x.o $(BUILD_DIR)/rdma_tp3_dsv41.o -o $@ $(LDFLAGS)

$(BIN_DIR)/test_head_screen: tests/test_head_screen.cu $(BUILD_DIR)/kernels_fp8_sm12x.o $(BUILD_DIR)/head_screen.o $(HEADERS) include/head_screen.cuh include/svd.cuh | $(BIN_DIR)
	$(NVCC) $(NVCCFLAGS) $< $(BUILD_DIR)/kernels_fp8_sm12x.o $(BUILD_DIR)/head_screen.o -o $@ $(LDFLAGS)

$(BIN_DIR)/test_fp8_decode: tests/test_fp8_decode.cu src/tp4_fast_dense.cuh src/kernels_fp8_sm12x.cu $(HEADERS) | $(BIN_DIR)
	$(NVCC) $(NVCCFLAGS) $< -o $@ $(LDFLAGS)

$(BIN_DIR)/test_v2_unified_e2e: tests/test_v2_unified_e2e.cu include/v2_decode_moe.cuh include/v2_tma_moe.cuh include/v2_mxfp4_index.cuh include/v2_decode_tma.cuh include/compact.cuh include/higham_csa2.cuh include/v2_sp64_attn.cuh $(BUILD_DIR)/kernels_nsa_mhc.o $(BUILD_DIR)/kernels_fp8_sm12x.o $(BUILD_DIR)/rdma_tp3_dsv41.o $(HEADERS) | $(BIN_DIR)
	$(NVCC) $(NVCCFLAGS) $< $(filter %.o,$^) -o $@ $(LDFLAGS)

# Requires a three-rank RDMA hub. Building this target does not launch it.
$(BIN_DIR)/test_hub_w2: tests/test_hub_w2.cu $(BUILD_DIR)/rdma_tp3_dsv41.o $(HEADERS) | $(BIN_DIR)
	$(NVCC) $(NVCCFLAGS) $< $(BUILD_DIR)/rdma_tp3_dsv41.o -o $@ $(LDFLAGS)

$(BIN_DIR)/test_b3_moe: tests/test_b3_moe.cu $(BUILD_DIR)/kernels_mxfp4_moe.o $(BUILD_DIR)/kernels_fp8_sm12x.o $(BUILD_DIR)/rdma_tp3_dsv41.o $(HEADERS) | $(BIN_DIR)
	$(NVCC) $(NVCCFLAGS) $< $(filter %.o,$^) -o $@ $(LDFLAGS)

$(BIN_DIR)/test_draft_width: tests/test_draft_width.cpp include/draft_width.h | $(BIN_DIR)
	$(CXX) $(CXXFLAGS) $< -o $@
$(BIN_DIR)/test_draft_width_chain: tests/test_draft_width_chain.cpp include/draft_width.h | $(BIN_DIR)
	$(CXX) $(CXXFLAGS) $< -o $@

$(BIN_DIR)/w4b_v2_test: tests/w4b_v2_test.cu $(BUILD_DIR)/kernels_nsa_mhc.o $(BUILD_DIR)/kernels_mxfp4_moe.o $(BUILD_DIR)/kernels_fp8_sm12x.o $(BUILD_DIR)/rdma_tp3_dsv41.o $(HEADERS) include/v2_mxfp4_index.cuh include/v2_decode_moe.cuh include/v2_decode_plan.cuh include/v2_top1_cand.cuh | $(BIN_DIR)
	$(NVCC) $(NVCCFLAGS) $< $(filter %.o,$^) -o $@ $(LDFLAGS)
$(BUILD_DIR)/dspark_drafter.o: include/shared_gumbel.cuh include/svd.cuh include/v2_lean_rdma.cuh

# W37A specialist-pool reference parity was verified without --use_fast_math.
$(BUILD_DIR)/dspark16_pool.o: NVCCFLAGS := -O3 -gencode arch=$(COMPUTE_ARCH),code=$(SM_ARCH) -std=c++17 \
	-Iinclude -Xcompiler "-Wall -Wextra -Wno-unused-parameter -pthread"

$(BIN_DIR)/test_mhc_rows: tests/test_mhc_rows.cu include/mhc_kernels_impl.cuh | $(BIN_DIR)
	$(NVCC) $(NVCCFLAGS) $< -o $@

$(BIN_DIR)/test_shared_gumbel: tests/test_shared_gumbel.cu include/shared_gumbel.cuh src/sample.inl include/dsv41_aldrise.cuh | $(BIN_DIR)
	$(NVCC) $(NVCCFLAGS) $< -o $@

# Single-device TP4 expert regression. Also run with DSV41_SCALE3=0.
$(BIN_DIR)/test_ep: tests/test_ep.cu $(BUILD_DIR)/kernels_mxfp4_moe.o $(BUILD_DIR)/kernels_fp8_sm12x.o $(BUILD_DIR)/rdma_tp3_dsv41.o $(HEADERS) | $(BIN_DIR)
	$(NVCC) $(NVCCFLAGS) $< $(filter %.o,$^) -o $@ $(LDFLAGS)

$(BIN_DIR)/test_tp4_prefill: tests/test_tp4_prefill.cu tests/tp4_test.cuh src/kernels_nsa_mhc.cu src/tp4_fast_attn.cuh $(HEADERS) $(BUILD_DIR)/kernels_fp8_sm12x.o $(BUILD_DIR)/rdma_tp3_dsv41.o | $(BIN_DIR)
	$(NVCC) $(NVCCFLAGS) $< $(filter %.o,$^) -o $@ $(LDFLAGS)

# Simulate all four ranks, using the actual gather kernels on one device.
$(BIN_DIR)/test_sp_indexer: tests/test_sp_indexer.cu tests/tp4_test.cuh src/kernels_nsa_mhc.cu src/tp4_fast_attn.cuh src/rdma_tp3_dsv41.cu include/prefill_plan.h $(HEADERS) $(BUILD_DIR)/kernels_fp8_sm12x.o | $(BIN_DIR)
	$(NVCC) $(NVCCFLAGS) $< $(filter %.o,$^) -o $@ $(LDFLAGS)

$(BIN_DIR)/test_r46_attention_batch: tests/test_r46_attention_batch.cu src/kernels_nsa_mhc.cu build/kernels_fp8_sm12x.o build/rdma_tp3_dsv41.o $(HEADERS) | $(BIN_DIR)
	$(NVCC) $(NVCCFLAGS) $< build/kernels_fp8_sm12x.o build/rdma_tp3_dsv41.o -o $@ $(LDFLAGS)

$(BIN_DIR)/test_w37b_packed_prefill: tests/test_w37b_packed_prefill.cu src/kernels_nsa_mhc.cu build/kernels_fp8_sm12x.o build/rdma_tp3_dsv41.o $(HEADERS) include/v2_packed_anchor.cuh | $(BIN_DIR)
	$(NVCC) $(NVCCFLAGS) $< build/kernels_fp8_sm12x.o build/rdma_tp3_dsv41.o -o $@ $(LDFLAGS)

$(BIN_DIR)/w37b_kvpack_check: tests/w37b_kvpack_check.cu include/v2_sp64_attn.cuh include/dsv41_aldrise.cuh build/kernels_fp8_sm12x.o | $(BIN_DIR)
	$(NVCC) $(NVCCFLAGS) $< build/kernels_fp8_sm12x.o -o $@ $(LDFLAGS)

$(BIN_DIR)/w37b_seed_real_check: tests/w37b_seed_real_check.cu build/kernels_fp8_sm12x.o build/rdma_tp3_dsv41.o $(HEADERS) | $(BIN_DIR)
	$(NVCC) $(NVCCFLAGS) $< build/kernels_fp8_sm12x.o build/rdma_tp3_dsv41.o -o $@ $(LDFLAGS)

$(BIN_DIR)/test_w36_lp_nan: tests/test_w36_lp_nan.cu include/v2_prompt_logprobs.cuh include/dsv41_aldrise.cuh include/v2_lean_rdma.cuh | $(BIN_DIR)
	$(NVCC) $(NVCCFLAGS) $< -o $@ $(LDFLAGS)

$(BIN_DIR)/test_r46_fixes: tests/test_r46_fixes.cpp include/v2_batch_scheduler.h include/v2_json_utf8.h | $(BIN_DIR)
	$(CXX) $(CXXFLAGS) $< -o $@

$(BIN_DIR)/test_r46_dspark_batch: tests/test_r46_dspark_batch.cu src/dspark_drafter.cu $(HEADERS) | $(BIN_DIR)
	$(NVCC) $(NVCCFLAGS) $< -o $@ $(LDFLAGS)

$(BIN_DIR)/test_dspark16_pool: tests/test_dspark16_pool.cu $(BUILD_DIR)/dspark16_pool.o $(HEADERS) | $(BIN_DIR)
	$(NVCC) $(NVCCFLAGS) $< $(BUILD_DIR)/dspark16_pool.o -o $@ $(LDFLAGS)

$(BIN_DIR)/test_w38_integration: tests/test_w38_integration.cu $(BUILD_DIR)/dspark16_pool.o $(HEADERS) | $(BIN_DIR)
	$(NVCC) $(NVCCFLAGS) $< $(BUILD_DIR)/dspark16_pool.o -o $@ $(LDFLAGS)

$(BIN_DIR)/test_v2_chat_template: tests/test_v2_chat_template.cpp include/v2_chat_template.h include/v2_json_utf8.h | $(BIN_DIR)
	$(CXX) $(CXXFLAGS) $< -o $@

$(BIN_DIR)/test_w61_serving_hooks: tests/test_w61_serving_hooks.cu $(BUILD_DIR)/kernels_fp8_sm12x.o include/v2_prompt_logprobs.cuh include/dsv41_aldrise.cuh include/v2_batch_scheduler.h include/v2_lean_rdma.cuh | $(BIN_DIR)
	$(NVCC) $(NVCCFLAGS) $< $(BUILD_DIR)/kernels_fp8_sm12x.o -o $@ $(LDFLAGS)

$(BIN_DIR)/test_w62_temp_prefix: tests/test_w62_temp_prefix.cu $(BUILD_DIR)/head_screen.o $(BUILD_DIR)/kernels_fp8_sm12x.o src/sample.inl include/head_screen.cuh include/shared_gumbel.cuh include/v2_batch_scheduler.h include/dsv41_aldrise.cuh | $(BIN_DIR)
	$(NVCC) $(NVCCFLAGS) $< $(BUILD_DIR)/head_screen.o $(BUILD_DIR)/kernels_fp8_sm12x.o -o $@ $(LDFLAGS)

$(BIN_DIR)/test_w70_sievetok_serving: tests/test_w70_sievetok_serving.cpp include/neon_bpe_dsv41.hpp include/v2_chat_template.h include/v2_prefix_pool.h include/v2_lean_rdma.cuh include/dsv41_aldrise.cuh | $(BIN_DIR)
	$(CXX) $(CXXFLAGS) -march=native $< -o $@ -libverbs -lpthread
