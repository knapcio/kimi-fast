# Makefile for standalone vision_v1 (MoonViT-3D + patchmergerv2, one rank, BF16)
CUDA_HOME ?= /usr/local/cuda
NVCC      ?= $(CUDA_HOME)/bin/nvcc
CUDA_LIB  ?= $(CUDA_HOME)/lib64
CXX       ?= g++
ARCH      ?= compute_121a
CODE      ?= sm_121a

NVCCFLAGS := -O3 -std=c++17 -gencode arch=$(ARCH),code=$(CODE) -I. -I../include -I../pack_v6 \
             --expt-relaxed-constexpr --ptxas-options=-v -Xcompiler -fPIC -lineinfo $(EXTRA_CXXFLAGS)
CXXFLAGS  := -O3 -std=c++17 -Wall -Wextra -fPIC -I. -I../include -I../pack_v6 $(EXTRA_CXXFLAGS)
HOST_CXXFLAGS := -O2 -std=c++17 -Wall -Wextra -DKIMI_VISION_HOST_ONLY -I. -I../spec_boost_v7/host_stubs -I../include -I../pack_v6 $(EXTRA_CXXFLAGS)
LDFLAGS   := -L$(CUDA_LIB) -lcudart -lcublas

.PHONY: all lib test_host test_fixtures clean FORCE

all: lib test_vision_parity

# Keep object timestamps when repeated invocations use the same toolchain and flags.
build/vision-flags.stamp: FORCE
	@mkdir -p $(@D)
	@printf '%s\n' '$(ARCH)' '$(CODE)' '$(NVCC)' '$(NVCCFLAGS)' '$(CXX)' '$(CXXFLAGS)' '$(CUDA_HOME)' | cmp -s - $@ || \
	    printf '%s\n' '$(ARCH)' '$(CODE)' '$(NVCC)' '$(NVCCFLAGS)' '$(CXX)' '$(CXXFLAGS)' '$(CUDA_HOME)' > $@

vision_loader.o vision_kernels.o: build/vision-flags.stamp

vision_loader.o: vision_loader.cpp kimi_vision.h ../pack_v6/kimi_pack_v6.h
	$(CXX) $(CXXFLAGS) -I$(CUDA_HOME)/include -c $< -o $@

vision_kernels.o: vision_kernels.cu kimi_vision.h vision_clip_forward.cuh ../include/kimi_ptx.cuh
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

libkimi_vision.a: vision_loader.o vision_kernels.o
	ar rcs $@ $^

lib: libkimi_vision.a

test_vision_parity: test_vision_parity.cu libkimi_vision.a kimi_vision.h vision_clip_forward.cuh test_vision_metrics.h
	$(NVCC) $(NVCCFLAGS) test_vision_parity.cu libkimi_vision.a $(LDFLAGS) -o $@

# Directory containing vision.kimi and the ref/ fixture binaries.
VISION_FIXTURES ?= .
fixture_case = $(1):ref/$(1)_patches.bin:ref/$(1)_ref_fp32.bin:ref/$(1)_ref_bf16.bin:$(2)
test_fixtures: test_vision_parity
	cd "$(VISION_FIXTURES)" && "$(abspath test_vision_parity)" --self-test --pack vision.kimi --vt-eps 1.192092896e-07 \
	    --case $(call fixture_case,colors_rgb_900x300,22:66) \
	    --case $(call fixture_case,alpha_text_800x300,22:58) \
	    --case $(call fixture_case,grid3x3_840x840,60:60) \
	    --clip-case $(call fixture_case,clip4_16x24,4:16:24)

test_vision_pack_host: test_vision_pack_host.cpp vision_loader.cpp kimi_vision.h ../pack_v6/kimi_pack_v6.h
	$(CXX) $(HOST_CXXFLAGS) test_vision_pack_host.cpp vision_loader.cpp -o $@

test_vision_metrics_host: test_vision_metrics_host.cpp test_vision_metrics.h
	$(CXX) $(HOST_CXXFLAGS) $< -o $@

test_host: test_vision_pack_host test_vision_metrics_host
	./test_vision_metrics_host
	./test_vision_pack_host
	python3 ../scripts/fetch_and_pack_vision.py --self-test

clean:
	rm -f build/vision-flags.stamp *.o libkimi_vision.a test_vision_parity test_vision_pack_host test_vision_metrics_host
