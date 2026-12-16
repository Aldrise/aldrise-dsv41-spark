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
	$(BUILD_DIR)/kernels_fp8_sm12x.o \
	$(BUILD_DIR)/kernels_mxfp4_moe.o \
	$(BUILD_DIR)/kernels_nsa_mhc.o \
	$(BUILD_DIR)/engram_tp3.o \
	$(BUILD_DIR)/dspark_drafter.o \
	$(BUILD_DIR)/engine_tp3.o

CPP_OBJS := \
	$(BUILD_DIR)/weight_loader_tp3.o \
	$(BUILD_DIR)/dual_sam.o \
	$(BUILD_DIR)/http_server.o \
	$(BUILD_DIR)/main.o

HEADERS := \
	include/dsv41_aldrise.cuh \
	include/mhc_kernels_impl.cuh \
	include/nsa_rope_quant_impl.cuh

all: $(BIN_DIR)/aldrise_dsv41 $(BIN_DIR)/pack_engram

$(BUILD_DIR) $(BIN_DIR):
	mkdir -p $@

$(BUILD_DIR)/%.o: src/%.cu $(HEADERS) | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(BUILD_DIR)/%.o: src/%.cpp $(HEADERS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BIN_DIR)/aldrise_dsv41: $(CU_OBJS) $(CPP_OBJS) | $(BIN_DIR)
	$(NVCC) -O3 -gencode arch=$(COMPUTE_ARCH),code=$(SM_ARCH) -std=c++17 \
		$(CU_OBJS) $(CPP_OBJS) -o $@ $(LDFLAGS)

$(BIN_DIR)/pack_engram: tools/pack_engram.cpp | $(BIN_DIR)
	$(CXX) -O3 -std=c++17 -Wall -Wextra $< -o $@

clean:
	rm -rf $(BUILD_DIR) $(BIN_DIR)

.PHONY: all clean
