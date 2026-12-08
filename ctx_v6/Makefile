# Makefile — Standalone sm_121a build for kimi-fast/ctx_v6/
# Builds libkimi_ctx_v6.a + test_ctx_v6 with zero conflicts outside ctx_v6/.

CUDA_HOME ?= /usr/local/cuda
NVCC      ?= $(CUDA_HOME)/bin/nvcc
CUDA_LIB  ?= $(CUDA_HOME)/lib64
AR        ?= ar

ARCH      := -gencode arch=compute_121a,code=sm_121a
NVCCFLAGS := -O3 -std=c++17 $(ARCH) -I. -I../include --expt-relaxed-constexpr \
             --ptxas-options=-v -Xcompiler -fPIC -lineinfo
LDFLAGS   := -L$(CUDA_LIB) -lcudart -lpthread -lgomp

OBJS      := dsa_indexer.o tree_mla_paged.o

.PHONY: all lib test bench clean

all: lib test

lib: libkimi_ctx_v6.a

libkimi_ctx_v6.a: $(OBJS)
	$(AR) rcs $@ $(OBJS)

dsa_indexer.o: dsa_indexer.cu ctx_v6_bounds.cuh kimi_ctx_v6.h ../include/kimi_fast.h
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

tree_mla_paged.o: tree_mla_paged.cu ctx_v6_bounds.cuh kimi_ctx_v6.h ../include/kimi_fast.h
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

test: test_ctx_v6

bench: bench_ctx_v6_prune

bench_ctx_v6_prune: bench_ctx_v6_prune.cu libkimi_ctx_v6.a
	$(NVCC) $(NVCCFLAGS) -Xcompiler -fopenmp bench_ctx_v6_prune.cu libkimi_ctx_v6.a $(LDFLAGS) -o $@

test_ctx_v6: test_ctx_v6.cu libkimi_ctx_v6.a
	$(NVCC) $(NVCCFLAGS) -Xcompiler -fopenmp test_ctx_v6.cu libkimi_ctx_v6.a $(LDFLAGS) -o $@

clean:
	rm -f $(OBJS) libkimi_ctx_v6.a test_ctx_v6 bench_ctx_v6_prune
