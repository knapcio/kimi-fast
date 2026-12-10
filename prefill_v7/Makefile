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

# Keep compiler argument pairs and their order identical to the engine build.
DOWN_FLAGS := $(EXTRA_CXXFLAGS)
DOWN_STAMP := build/down_flags.stamp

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

.PHONY: all clean test FORCE

all: build/libkimi_prefill_v7.a build/test_prefill_v7

build:
	mkdir -p build

FORCE:
$(DOWN_STAMP): FORCE | build
	@printf '%s\n' '$(DOWN_FLAGS)' | cmp -s - $@ || printf '%s\n' '$(DOWN_FLAGS)' > $@

build/moe_prefill_v7.o build/test_prefill_v7: moe_down_plan.h $(DOWN_STAMP)
build/moe_prefill_v7.o: NVCCFLAGS += $(DOWN_FLAGS)

MOE_LAYOUT_HDRS := ../include/kimi_moe_layout.cuh ../include/kimi_moe_compact_scales.h

build/%.o: %.cu %.cuh ../include/kimi_fast.h ../include/kimi_ptx.cuh ../include/kimi_kernels.cuh ../include/kimi_turbo.cuh ../include/kimi_z2b_hooks.cuh $(MOE_LAYOUT_HDRS) | build
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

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

# Only the enabled test binary links the simulated mesh. Match the last -D/-U
# for the switch, including the compiler's two-argument spellings.
empty :=
space := $(empty) $(empty)
joined_defs := $(subst -U$(space),-U,$(subst -D$(space),-D,$(strip $(EXTRA_CXXFLAGS))))
down_define := -DKIMI_PREFILL_DOWN_TWO_PASS
down_setting := $(lastword $(filter $(down_define) $(down_define)=% -UKIMI_PREFILL_DOWN_TWO_PASS,$(joined_defs)))
ifneq ($(filter $(down_define) $(down_define)=1,$(down_setting)),)
MESH_OBJS := build/ref_extra_dspark.o build/ref_attnres_router.o ../comm_v5/build/libkimi_comm_v5.a
MESH_LIBS := -libverbs

../comm_v5/build/libkimi_comm_v5.a: FORCE
	$(MAKE) -C ../comm_v5 build/libkimi_comm_v5.a

build/ref_extra_dspark.o build/ref_attnres_router.o: build/ref_%.o: ../src/kernels_%.cu $(REF_HDRS) | build
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

build/test_prefill_v7: ../src/moe_rs_overlap.cuh $(MESH_OBJS)
endif

build/test_prefill_v7: test_prefill_v7.cu dense_mxfp8_v7.cuh kda_wy_v7.cuh dsa_tc_prefill_v7.cuh flash_mla_unabsorbed_v7.cuh ../include/kimi_postwht_pack.cuh \
                       build/libkimi_prefill_v7.a $(REF_CU_OBJS) $(REF_CPP_OBJS) | build
	$(NVCC) $(DOWN_FLAGS) -O3 -std=c++17 -gencode arch=$(ARCH),code=$(CODE) -I. -I../include -I../kernels_v5 --expt-relaxed-constexpr \
		-Xcompiler "-Wall -Wextra" -Xlinker --gc-sections \
		test_prefill_v7.cu build/libkimi_prefill_v7.a $(REF_CU_OBJS) $(REF_CPP_OBJS) $(MESH_OBJS) $(LDFLAGS) $(MESH_LIBS) -o $@

test: build/test_prefill_v7
	./build/test_prefill_v7

clean:
	rm -rf build
