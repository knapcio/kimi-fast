# Makefile for libkimi_fast.so (Blackwell GB10 sm_121a)
CUDA_HOME ?= /usr/local/cuda
NVCC      ?= $(CUDA_HOME)/bin/nvcc
CUDA_INC  ?= $(CUDA_HOME)/include
CUDA_LIB  ?= $(CUDA_HOME)/lib64
CXX       ?= g++
ARCH      ?= compute_121a
CODE      ?= sm_121a
NVCCFLAGS := -O3 -std=c++17 -gencode arch=$(ARCH),code=$(CODE) -Iinclude -Idspark_tree -Ispec_boost_v7 -Ikernels_v5 -Ictx_v6 -Icomm_v5 -Isched_v7 -Invme_cache_v8 --expt-relaxed-constexpr \
             --ptxas-options=-v -Xcompiler -fPIC -lineinfo
LINKARCH  := -gencode arch=$(ARCH),code=$(CODE)
CXXFLAGS  := -O3 -std=c++17 -Iinclude -Idspark_tree -Ispec_boost_v7 -Ikernels_v5 -Ictx_v6 -Icomm_v5 -Isched_v7 -Invme_cache_v8 -Ipack_v6 -I$(CUDA_INC) -fPIC -Wall -Wextra
LDFLAGS   := -L$(CUDA_LIB) -lcuda -libverbs -lpthread -lgomp

KIMI_PREFILL_V7 ?= 1
ifneq ($(KIMI_PREFILL_V7),0)
NVCCFLAGS += -DKIMI_HAS_PREFILL_V7 -Iprefill_v7
CXXFLAGS  += -DKIMI_HAS_PREFILL_V7 -Iprefill_v7
endif

CU_SRCS := \
	src/kernels_attnres_router.cu \
	src/kernels_dense_fp8.cu \
	src/kernels_kda_mla.cu \
	src/kernels_moe_trellis.cu \
	src/kernels_extra_dspark.cu \
	src/kimi_comm_v5_ext.cu \
	src/engine_decode.cu \
	src/engine_prefill.cu \
	src/engine_batch.cu \
	src/engine_api.cu

CPP_SRCS := \
	src/kimi_loader.cpp \
	src/kimi_pack_bridge.cpp

DSPARK_LIB       := dspark_tree/libdspark_tree.a
SPEC_BOOST_LIB   := spec_boost_v7/libkimi_spec_boost_v7.a
V5K_LIB          := kernels_v5/build/libkimi_v5_kernels.a
CTX_LIB          := ctx_v6/libkimi_ctx_v6.a
COMM_LIB         := comm_v5/build/libkimi_comm_v5.a
PACK_LIB         := pack_v6/libkimi_pack_v6.a
SCHED_LIB        := sched_v7/libkimi_sched_v7.a
NVME_CACHE_LIB   := nvme_cache_v8/libkimi_nvme_cache_v8.a
ALL_LIBS         := $(DSPARK_LIB) $(SPEC_BOOST_LIB) $(V5K_LIB) $(CTX_LIB) $(COMM_LIB) $(PACK_LIB) $(SCHED_LIB) $(NVME_CACHE_LIB)

ifneq ($(KIMI_PREFILL_V7),0)
CU_SRCS        += src/kimi_prefill_v7_bridge.cu
PREFILL_V7_LIB := prefill_v7/build/libkimi_prefill_v7.a
ALL_LIBS       += $(PREFILL_V7_LIB)
endif

LIB_OBJS   := $(CU_SRCS:.cu=.o) $(CPP_SRCS:.cpp=.o)

.PHONY: all clean bench dspark_lib

all: build/libkimi_fast.so build/bench_layer1 build/test_gumbel_golden

build:
	mkdir -p build

$(DSPARK_LIB): dspark_tree/kimi_dspark_tree.h dspark_tree/dspark_kernels.cuh dspark_tree/dspark_kernels.cu dspark_tree/dspark_tree_builder.cpp include/kimi_fast.h include/kimi_loader.h
	$(MAKE) -C dspark_tree CUDA_HOME="$(CUDA_HOME)" NVCC="$(NVCC)" libdspark_tree.a

$(SPEC_BOOST_LIB): spec_boost_v7/kimi_spec_boost_v7.h spec_boost_v7/sam_grace.hpp spec_boost_v7/sam_grace.cpp spec_boost_v7/dspark_online_ttt.cuh spec_boost_v7/dspark_online_ttt.cu include/kimi_fast.h dspark_tree/kimi_dspark_tree.h
	$(MAKE) -C spec_boost_v7 CUDA_HOME="$(CUDA_HOME)" NVCC="$(NVCC)" libkimi_spec_boost_v7.a

$(V5K_LIB): kernels_v5/kda_mla_v5.cu kernels_v5/moe_prefill_full.cu
	$(MAKE) -C kernels_v5 CUDA_HOME="$(CUDA_HOME)" NVCC="$(NVCC)" build/libkimi_v5_kernels.a

$(CTX_LIB): ctx_v6/kimi_ctx_v6.h ctx_v6/dsa_indexer.cu ctx_v6/tree_mla_paged.cu
	$(MAKE) -C ctx_v6 CUDA_HOME="$(CUDA_HOME)" NVCC="$(NVCC)" CUDA_LIB="$(CUDA_LIB)" libkimi_ctx_v6.a

$(COMM_LIB): comm_v5/kimi_comm_v5.h comm_v5/comm_ptx_v5.cuh comm_v5/comm_proxy_v5.cpp comm_v5/comm_decode_v5.cu comm_v5/comm_prefill_v5.cu
	$(MAKE) -C comm_v5 build/libkimi_comm_v5.a

$(PACK_LIB): pack_v6/kimi_pack_v6.h pack_v6/kimi_packer_v6.cpp pack_v6/kimi_fast_load_v6.cpp
	$(MAKE) -C pack_v6 CUDA_HOME="$(CUDA_HOME)" NVCC="$(NVCC)" CUDA_INC="$(CUDA_INC)" CUDA_LIB="$(CUDA_LIB)" libkimi_pack_v6.a

$(SCHED_LIB): sched_v7/sched_v7.h sched_v7/sched_internal.h sched_v7/seq_pool.cpp sched_v7/prefix_cache.cpp sched_v7/batch_sched.cpp sched_v7/batched_kda_swap.cu
	$(MAKE) -C sched_v7 CUDA_HOME="$(CUDA_HOME)" NVCC="$(NVCC)" CUDA_INC="$(CUDA_INC)" CUDA_LIB="$(CUDA_LIB)" libkimi_sched_v7.a

$(NVME_CACHE_LIB): nvme_cache_v8/kimi_nvme_cache.h nvme_cache_v8/nvme_cache.cpp
	$(MAKE) -C nvme_cache_v8 libkimi_nvme_cache_v8.a

ifneq ($(KIMI_PREFILL_V7),0)
$(PREFILL_V7_LIB): $(wildcard prefill_v7/*.cu prefill_v7/*.h prefill_v7/*.cuh) include/kimi_fast.h include/kimi_ptx.cuh
	$(MAKE) -C prefill_v7 CUDA_HOME="$(CUDA_HOME)" NVCC="$(NVCC)" build/libkimi_prefill_v7.a
endif

src/%.o: src/%.cu src/engine_state.h src/kimi_prefill_v7_bridge.h include/kimi_fast.h include/kimi_fast_batch.h include/kimi_ptx.cuh include/kimi_kernels.cuh include/kimi_loader.h include/kimi_comm_v5_ext.h include/kimi_pack_bridge.h dspark_tree/kimi_dspark_tree.h spec_boost_v7/kimi_spec_boost_v7.h comm_v5/kimi_comm_v5.h comm_v5/comm_ptx_v5.cuh comm_v5/comm_decode_v5.cuh sched_v7/sched_v7.h nvme_cache_v8/kimi_nvme_cache.h $(wildcard prefill_v7/*.cuh)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

src/%.o: src/%.cpp include/kimi_fast.h include/kimi_loader.h include/kimi_pack_bridge.h
	$(CXX) $(CXXFLAGS) -c $< -o $@

build/libkimi_fast.so: $(LIB_OBJS) $(ALL_LIBS) | build
	$(NVCC) $(LINKARCH) -shared $(LIB_OBJS) $(ALL_LIBS) $(LDFLAGS) -o $@

build/bench_layer1: bench/bench_layer1.cu $(LIB_OBJS) $(ALL_LIBS) | build
	$(NVCC) $(NVCCFLAGS) bench/bench_layer1.cu $(LIB_OBJS) $(ALL_LIBS) $(LDFLAGS) -o $@

build/test_parity: bench/test_parity_real_layers.cu $(LIB_OBJS) $(ALL_LIBS) | build
	$(NVCC) $(NVCCFLAGS) bench/test_parity_real_layers.cu $(LIB_OBJS) $(ALL_LIBS) $(LDFLAGS) -o $@

build/test_v5_prefill: bench/test_v5_prefill.cu $(LIB_OBJS) $(ALL_LIBS) | build
	$(NVCC) $(NVCCFLAGS) bench/test_v5_prefill.cu $(LIB_OBJS) $(ALL_LIBS) $(LDFLAGS) -o $@

build/test_v8_batch: bench/test_v8_batch.cu $(LIB_OBJS) $(ALL_LIBS) | build
	$(NVCC) $(NVCCFLAGS) bench/test_v8_batch.cu $(LIB_OBJS) $(ALL_LIBS) $(LDFLAGS) -o $@

build/test_gumbel_golden: bench/test_gumbel_golden.cu src/kernels_extra_dspark.o | build
	$(NVCC) $(NVCCFLAGS) bench/test_gumbel_golden.cu src/kernels_extra_dspark.o $(LDFLAGS) -o $@

bench: build/bench_layer1
	./build/bench_layer1

clean:
	rm -rf build src/*.o
	$(MAKE) -C dspark_tree clean
	$(MAKE) -C spec_boost_v7 clean
	$(MAKE) -C kernels_v5 clean
	$(MAKE) -C ctx_v6 clean
	$(MAKE) -C comm_v5 clean
	$(MAKE) -C pack_v6 clean
	$(MAKE) -C sched_v7 clean
	$(MAKE) -C nvme_cache_v8 clean
	$(MAKE) -C prefill_v7 clean
