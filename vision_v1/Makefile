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

.PHONY: all lib test_host clean

all: lib test_vision_parity

vision_loader.o: vision_loader.cpp kimi_vision.h ../pack_v6/kimi_pack_v6.h
	$(CXX) $(CXXFLAGS) -I$(CUDA_HOME)/include -c $< -o $@

vision_kernels.o: vision_kernels.cu kimi_vision.h vision_clip_forward.cuh ../include/kimi_ptx.cuh
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

libkimi_vision.a: vision_loader.o vision_kernels.o
	ar rcs $@ $^

lib: libkimi_vision.a

test_vision_parity: test_vision_parity.cu libkimi_vision.a kimi_vision.h vision_clip_forward.cuh test_vision_metrics.h
	$(NVCC) $(NVCCFLAGS) test_vision_parity.cu libkimi_vision.a $(LDFLAGS) -o $@

test_vision_pack_host: test_vision_pack_host.cpp vision_loader.cpp kimi_vision.h ../pack_v6/kimi_pack_v6.h
	$(CXX) $(HOST_CXXFLAGS) test_vision_pack_host.cpp vision_loader.cpp -o $@

test_vision_metrics_host: test_vision_metrics_host.cpp test_vision_metrics.h
	$(CXX) $(HOST_CXXFLAGS) $< -o $@

test_host: test_vision_pack_host test_vision_metrics_host
	./test_vision_metrics_host
	./test_vision_pack_host
	python3 ../scripts/fetch_and_pack_vision.py --self-test

clean:
	rm -f *.o libkimi_vision.a test_vision_parity test_vision_pack_host test_vision_metrics_host
