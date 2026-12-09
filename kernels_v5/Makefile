# Self-contained Makefile for kernels_v5 (Blackwell GB10 sm_121a)
# Strictly isolated inside kernels_v5/ — builds build/libkimi_v5_kernels.a and build/test_kernels_v5
CUDA_HOME ?= /usr/local/cuda
NVCC      ?= $(CUDA_HOME)/bin/nvcc
CXX       ?= g++
AR        ?= ar
ARCH      ?= compute_121a
CODE      ?= sm_121a

NVCCFLAGS := -O3 -std=c++17 -gencode arch=$(ARCH),code=$(CODE) -I. -I../include \
             --expt-relaxed-constexpr --ptxas-options=-v -Xcompiler -fPIC -lineinfo
CXXFLAGS  := -O3 -std=c++17 -I. -I../include -I$(CUDA_HOME)/include -fPIC -Wall -Wextra
LDFLAGS   := -L$(CUDA_HOME)/lib64 -L$(CUDA_HOME)/lib64/stubs -L$(CUDA_HOME)/lib -L$(CUDA_HOME)/lib/stubs -lcuda -lpthread

V5_SRCS := \
	kda_mla_v5.cu \
	moe_prefill_full.cu

V5_OBJS := $(addprefix build/,$(V5_SRCS:.cu=.o))

# Read-only baseline objects compiled into kernels_v5/build/ for head-to-head parity & benchmarking
REF_CU_OBJS := \
	build/ref_dense_fp8.o \
	build/ref_kda_mla.o \
	build/ref_attnres_router.o \
	build/ref_moe_trellis.o

REF_CPP_OBJS := build/ref_loader.o

.PHONY: all clean test

all: build/libkimi_v5_kernels.a build/test_kernels_v5

build:
	mkdir -p build

build/%.o: %.cu %.cuh ../include/kimi_fast.h ../include/kimi_ptx.cuh ../include/kimi_moe_layout.cuh ../include/kimi_moe_compact_scales.h | build
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

build/libkimi_v5_kernels.a: $(V5_OBJS) | build
	$(AR) rcs $@ $(V5_OBJS)

REF_HDRS := ../include/kimi_fast.h ../include/kimi_ptx.cuh ../include/kimi_kernels.cuh ../include/kimi_loader.h ../include/kimi_turbo.cuh ../include/kimi_z2b_hooks.cuh

build/ref_dense_fp8.o: ../src/kernels_dense_fp8.cu $(REF_HDRS) | build
	$(NVCC) -O3 -std=c++17 -gencode arch=$(ARCH),code=$(CODE) -I../include --expt-relaxed-constexpr -Xcompiler -fPIC -c $< -o $@

build/ref_kda_mla.o: ../src/kernels_kda_mla.cu $(REF_HDRS) | build
	$(NVCC) -O3 -std=c++17 -gencode arch=$(ARCH),code=$(CODE) -I../include --expt-relaxed-constexpr -Xcompiler -fPIC -c $< -o $@

build/ref_attnres_router.o: ../src/kernels_attnres_router.cu $(REF_HDRS) | build
	$(NVCC) -O3 -std=c++17 -gencode arch=$(ARCH),code=$(CODE) -I../include --expt-relaxed-constexpr -Xcompiler -fPIC -c $< -o $@

build/ref_moe_trellis.o: ../src/kernels_moe_trellis.cu $(REF_HDRS) | build
	$(NVCC) -O3 -std=c++17 -gencode arch=$(ARCH),code=$(CODE) -I../include --expt-relaxed-constexpr -Xcompiler -fPIC -c $< -o $@

build/ref_loader.o: ../src/kimi_loader.cpp $(REF_HDRS) | build
	$(CXX) $(CXXFLAGS) -c $< -o $@

build/test_kernels_v5: test_kernels_v5.cu build/libkimi_v5_kernels.a $(REF_CU_OBJS) $(REF_CPP_OBJS) | build
	$(NVCC) -O3 -std=c++17 -gencode arch=$(ARCH),code=$(CODE) -I. -I../include --expt-relaxed-constexpr \
		test_kernels_v5.cu build/libkimi_v5_kernels.a $(REF_CU_OBJS) $(REF_CPP_OBJS) $(LDFLAGS) -o $@

test: build/test_kernels_v5
	./build/test_kernels_v5

clean:
	rm -rf build
