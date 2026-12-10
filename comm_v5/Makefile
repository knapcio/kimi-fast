# Self-contained Makefile for kimi-fast/comm_v5 (Blackwell GB10 sm_121a)
CUDA_HOME ?= /usr/local/cuda
NVCC      ?= $(CUDA_HOME)/bin/nvcc
HOST_CXX  ?= g++
HOST_CC   ?= gcc
AR        ?= ar
ARCH      ?= compute_121a
CODE      ?= sm_121a

NVCCFLAGS := -O3 -std=c++17 -gencode arch=$(ARCH),code=$(CODE) -I. --expt-relaxed-constexpr \
             --ptxas-options=-v -Xcompiler -fPIC -Xcompiler -Wall -Xcompiler -Wextra -lineinfo
CXXFLAGS  := -O3 -std=c++17 -I. -I$(CUDA_HOME)/include -fPIC -Wall -Wextra
LDFLAGS   := -L$(CUDA_HOME)/lib64 -L$(CUDA_HOME)/lib64/stubs -lcuda -libverbs -lpthread

LIB_OBJS   := build/comm_proxy_v5.o build/comm_decode_v5.o build/comm_prefill_v5.o
TARGET_LIB := build/libkimi_comm_v5.a
TARGET_TST := build/test_comm_v5

.PHONY: all test check-c17 clean

all: $(TARGET_LIB) $(TARGET_TST)

build:
	mkdir -p build

SUPERCHUNK_FLAG := $(lastword $(filter -DKIMI_PREFILL_SUPERCHUNK -DKIMI_PREFILL_SUPERCHUNK=%,$(EXTRA_CXXFLAGS)))
.PHONY: FORCE
build/prefill_flags.stamp: FORCE | build
	@printf '%s\n' '$(SUPERCHUNK_FLAG)' | cmp -s - $@ || printf '%s\n' '$(SUPERCHUNK_FLAG)' > $@

build/comm_proxy_v5.o: comm_proxy_v5.cpp kimi_comm_v5.h prefill_reservation.h build/prefill_flags.stamp | build
	$(HOST_CXX) $(CXXFLAGS) $(SUPERCHUNK_FLAG) -c $< -o $@

build/comm_decode_v5.o: comm_decode_v5.cu comm_decode_v5.cuh kimi_comm_v5.h comm_ptx_v5.cuh ../include/kimi_ptx.cuh | build
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

build/comm_prefill_v5.o: comm_prefill_v5.cu comm_prefill_v5.cuh ../sched_v7/sched_page.h kimi_comm_v5.h comm_ptx_v5.cuh ../include/kimi_ptx.cuh ../include/kimi_postwht_pack.cuh | build
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(TARGET_LIB): $(LIB_OBJS) | build
	$(AR) rcs $@ $(LIB_OBJS)

$(TARGET_TST): test_comm_v5.cu $(TARGET_LIB) kimi_comm_v5.h comm_ptx_v5.cuh comm_prefill_v5.cuh ../include/kimi_ptx.cuh | build
	$(NVCC) $(NVCCFLAGS) test_comm_v5.cu $(TARGET_LIB) $(LDFLAGS) -o $@

check-c17: kimi_comm_v5.h comm_prefill_v5.cuh
	printf '#include "kimi_comm_v5.h"\n' | $(HOST_CC) -std=c17 -Wall -Wextra -Werror -I. -I$(CUDA_HOME)/include -x c -fsyntax-only -
	printf '#include "comm_prefill_v5.cuh"\n' | $(HOST_CC) -std=c17 -Wall -Wextra -Werror -I. -I$(CUDA_HOME)/include -x c -fsyntax-only -

test: $(TARGET_TST)
	./$(TARGET_TST)

clean:
	rm -rf build
