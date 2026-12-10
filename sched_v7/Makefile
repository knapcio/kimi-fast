# Makefile — Standalone sm_121a build for kimi-fast/sched_v7/
# Builds libkimi_sched_v7.a + test_sched_v7 with zero conflicts outside sched_v7/.

CUDA_HOME ?= /usr/local/cuda
NVCC      ?= $(CUDA_HOME)/bin/nvcc
CUDA_INC  ?= $(CUDA_HOME)/include
CUDA_LIB  ?= $(CUDA_HOME)/lib64
CXX       ?= g++
AR        ?= ar

ARCH      := -gencode arch=compute_121a,code=sm_121a
NVCCFLAGS := -O3 -std=c++17 $(ARCH) -I. -I../include -I../ctx_v6 --expt-relaxed-constexpr \
             --ptxas-options=-v -Xcompiler -fPIC -lineinfo
CXXFLAGS  := -O3 -std=c++17 -I. -I../include -I../ctx_v6 -I$(CUDA_INC) -fPIC -Wall -Wextra
LDFLAGS   := -L$(CUDA_LIB) -lcudart -lpthread

OBJS      := seq_pool.o prefix_cache.o batch_sched.o batched_kda_swap.o

.PHONY: all lib test test_host clean

all: lib test

lib: libkimi_sched_v7.a

libkimi_sched_v7.a: $(OBJS)
	$(AR) rcs $@ $(OBJS)

seq_pool.o: seq_pool.cpp sched_internal.h sched_v7.h sched_page.h
	$(CXX) $(CXXFLAGS) -c $< -o $@

prefix_cache.o: prefix_cache.cpp sched_internal.h sched_v7.h sched_page.h
	$(CXX) $(CXXFLAGS) -c $< -o $@

batch_sched.o: batch_sched.cpp sched_internal.h sched_v7.h sched_page.h
	$(CXX) $(CXXFLAGS) -c $< -o $@

batched_kda_swap.o: batched_kda_swap.cu sched_internal.h sched_v7.h sched_page.h ../include/kimi_ptx.cuh ../include/kimi_kda_tree.cuh ../include/kimi_kda_tree_dfs.cuh ../include/kimi_kernels.cuh ../include/kimi_fast.h
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

test: test_sched_v7

# The unit test reads sched_v7 KV slabs back through the ctx_v6 strided readers.
CTX_LIB   := ../ctx_v6/libkimi_ctx_v6.a

$(CTX_LIB): ../ctx_v6/kimi_ctx_v6.h ../ctx_v6/dsa_indexer.cu ../ctx_v6/tree_mla_paged.cu
	$(MAKE) -C ../ctx_v6 CUDA_HOME="$(CUDA_HOME)" NVCC="$(NVCC)" CUDA_LIB="$(CUDA_LIB)" libkimi_ctx_v6.a

test_sched_v7: test_sched_v7.cu libkimi_sched_v7.a $(CTX_LIB)
	$(NVCC) $(NVCCFLAGS) test_sched_v7.cu libkimi_sched_v7.a $(CTX_LIB) $(LDFLAGS) -o $@

# Host-only unit tests of the concurrent prefill slice choice (prefill_pick.h) and the C=1 prefill chunk plan
# (prefill_plan.h); they need no CUDA toolkit.
HOST_CXX      ?= $(CXX)
HOST_CXXFLAGS := -O2 -std=c++17 -I. -Wall -Wextra -Werror

test_prefill_pick_host: test_prefill_pick_host.cpp prefill_pick.h
	$(HOST_CXX) $(HOST_CXXFLAGS) $< -o $@

test_prefill_plan_host: test_prefill_plan_host.cpp prefill_plan.h
	$(HOST_CXX) $(HOST_CXXFLAGS) $< -o $@

# Scheduler test of the one-pass prefill plan on the metadata-only scheduler: needs the CUDA toolkit (headers,
# cudart) but no GPU.
test_onepass_sched_host: test_onepass_sched_host.cpp prefill_plan.h libkimi_sched_v7.a
	$(CXX) $(CXXFLAGS) $< libkimi_sched_v7.a $(LDFLAGS) -o $@

# Scheduler test of replicated head pages (eviction of cached replicated leaves at admission) on the metadata-only
# scheduler: needs the CUDA toolkit (headers, cudart) but no GPU.
test_repl_head_sched_host: test_repl_head_sched_host.cpp libkimi_sched_v7.a
	$(CXX) $(CXXFLAGS) $< libkimi_sched_v7.a $(LDFLAGS) -o $@

ifeq ($(HOST_STUBS),1)
# Compile the production page allocator, radix cache and scheduler with device calls trapped.
test_kv_admission_cpu: test_repl_head_sched_host.cpp seq_pool.cpp prefix_cache.cpp batch_sched.cpp \
                       test_cuda_stubs.h sched_internal.h sched_v7.h sched_page.h
	$(HOST_CXX) $(HOST_CXXFLAGS) -I../spec_boost_v7/host_stubs -D__host__= -D__device__= \
	    -include test_cuda_stubs.h $(filter %.cpp,$^) -o $@

test_host: test_kv_admission_cpu
endif

test_host: test_prefill_pick_host test_prefill_plan_host
	./test_prefill_pick_host
	./test_prefill_plan_host
ifeq ($(HOST_STUBS),1)
	./test_kv_admission_cpu --kv-admission
endif

clean:
	rm -f $(OBJS) libkimi_sched_v7.a test_sched_v7 test_prefill_pick_host test_prefill_plan_host test_onepass_sched_host \
	      test_repl_head_sched_host test_kv_admission_cpu
