# Self-contained Makefile for prefill_v7 (Blackwell GB10 sm_121a)
# Strictly isolated inside prefill_v7/ — builds build/libkimi_prefill_v7.a and build/test_prefill_v7
CUDA_HOME ?= /usr/local/cuda
NVCC      ?= $(CUDA_HOME)/bin/nvcc
CXX       ?= g++
AR        ?= ar
ARCH      ?= compute_121a
CODE      ?= sm_121a

NVCCFLAGS := -O3 -std=c++17 -gencode arch=$(ARCH),code=$(CODE) -I. -I../include -I../kernels_v5 \
             --expt-relaxed-constexpr --ptxas-options=-v -Xcompiler "-fPIC -Wall -Wextra" -lineinfo
CXXFLAGS  := -O3 -std=c++17 -I. -I../include -I$(CUDA_HOME)/include -fPIC -Wall -Wextra
LDFLAGS   := -L$(CUDA_HOME)/lib64 -L$(CUDA_HOME)/lib64/stubs -L$(CUDA_HOME)/lib -L$(CUDA_HOME)/lib/stubs -lcuda -lpthread

V7_SRCS := \
	dense_mxfp8_v7.cu \
	kda_wy_v7.cu \
	dsa_tc_prefill_v7.cu \
	flash_mla_unabsorbed_v7.cu \
	shared_k2_prefill_v7.cu \
	moe_prefill_v7.cu

V7_OBJS := $(addprefix build/,$(V7_SRCS:.cu=.o))

# Read-only reference objects compiled into prefill_v7/build/ for head-to-head parity & benchmarking
REF_CU_OBJS := \
	build/ref_dense_fp8.o \
	build/ref_kda_mla.o \
	build/ref_v5_kda_mla.o

REF_CPP_OBJS := build/ref_loader.o

REF_HDRS := ../include/kimi_fast.h ../include/kimi_ptx.cuh ../include/kimi_kernels.cuh ../include/kimi_loader.h ../include/kimi_turbo.cuh ../include/kimi_z2b_hooks.cuh

.PHONY: all clean test

all: build/libkimi_prefill_v7.a build/test_prefill_v7

build:
	mkdir -p build

MOE_LAYOUT_HDRS := ../include/kimi_moe_layout.cuh ../include/kimi_moe_compact_scales.h

build/%.o: %.cu %.cuh ../include/kimi_fast.h ../include/kimi_ptx.cuh ../include/kimi_kernels.cuh ../include/kimi_turbo.cuh ../include/kimi_z2b_hooks.cuh $(MOE_LAYOUT_HDRS) | build
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

build/dsa_tc_prefill_v7.o: override NVCCFLAGS += $(DSA_FLAGS)
build/dsa_tc_prefill_v7.o: build/dsa_flags.stamp ../sched_v7/sched_page.h

build/libkimi_prefill_v7.a: $(V7_OBJS) | build
	$(AR) rcs $@ $(V7_OBJS)

build/ref_dense_fp8.o: ../src/kernels_dense_fp8.cu $(REF_HDRS) | build
	$(NVCC) -O3 -std=c++17 -gencode arch=$(ARCH),code=$(CODE) -I../include --expt-relaxed-constexpr -Xcompiler -fPIC -c $< -o $@

build/ref_kda_mla.o: ../src/kernels_kda_mla.cu $(REF_HDRS) | build
	$(NVCC) -O3 -std=c++17 -gencode arch=$(ARCH),code=$(CODE) -I../include --expt-relaxed-constexpr -Xcompiler -fPIC -c $< -o $@

build/ref_v5_kda_mla.o: ../kernels_v5/kda_mla_v5.cu ../kernels_v5/kda_mla_v5.cuh $(REF_HDRS) | build
	$(NVCC) -O3 -std=c++17 -gencode arch=$(ARCH),code=$(CODE) -I../include -I../kernels_v5 --expt-relaxed-constexpr -Xcompiler -fPIC -c $< -o $@

build/ref_loader.o: ../src/kimi_loader.cpp $(REF_HDRS) | build
	$(CXX) $(CXXFLAGS) -ffunction-sections -fdata-sections -c $< -o $@

DSA_FLAGS := $(filter -DKIMI_DSA_PERSIST_BOUNDS% -DKIMI_DSA_ADAPTIVE_STAGE2%,$(EXTRA_CXXFLAGS))
ifneq ($(filter -DKIMI_DSA_PERSIST_BOUNDS=1 -DKIMI_DSA_PERSIST_BOUNDS,$(DSA_FLAGS)),)
MODEL_DIR ?= $(HOME)/models/Kimi-K3.1-Pro-exlr8-k1p5
TEST_ARGS := "$(MODEL_DIR)"
endif
ifneq ($(filter -DKIMI_DSA_ADAPTIVE_STAGE2=1 -DKIMI_DSA_ADAPTIVE_STAGE2,$(DSA_FLAGS)),)
MESH_OBJ := build/stage2_bridge.o
MESH_LIB := ../comm_v5/build/libkimi_comm_v5.a
MESH_LDLIBS := -libverbs

$(MESH_OBJ): ../src/kimi_prefill_v7_bridge.cu build/dsa_flags.stamp | build
	$(NVCC) $(NVCCFLAGS) $(DSA_FLAGS) -Xcompiler -ffunction-sections,-fdata-sections -MMD -MF build/stage2_bridge.d -c $< -o $@
-include build/stage2_bridge.d

$(MESH_LIB): FORCE
	$(MAKE) -C ../comm_v5 build/libkimi_comm_v5.a
endif

build/test_prefill_v7: test_prefill_v7.cu dsa_pack_shard.cuh dense_mxfp8_v7.cuh kda_wy_v7.cuh dsa_tc_prefill_v7.cuh flash_mla_unabsorbed_v7.cuh ../include/kimi_postwht_pack.cuh \
                       $(MESH_OBJ) $(MESH_LIB) build/libkimi_prefill_v7.a $(REF_CU_OBJS) $(REF_CPP_OBJS) | build
	$(NVCC) $(DSA_FLAGS) -O3 -std=c++17 -gencode arch=$(ARCH),code=$(CODE) -I. -I../include -I../kernels_v5 --expt-relaxed-constexpr \
		-Xcompiler "-Wall -Wextra" -Xlinker --gc-sections \
		test_prefill_v7.cu $(MESH_OBJ) build/libkimi_prefill_v7.a $(REF_CU_OBJS) $(REF_CPP_OBJS) $(MESH_LIB) $(MESH_LDLIBS) $(LDFLAGS) -o $@

test: build/test_prefill_v7
	./build/test_prefill_v7 $(TEST_ARGS)

.PHONY: FORCE
FORCE:
build/dsa_flags.stamp: FORCE | build
	@printf '%s\n' '$(DSA_FLAGS)' | cmp -s - $@ || printf '%s\n' '$(DSA_FLAGS)' > $@

clean:
	rm -rf build
