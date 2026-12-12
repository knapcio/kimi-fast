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

# The top-level EXTRA_CXXFLAGS reach every object and every test binary of this directory: the Tree-DFS schedule
# switches (-DKIMI_KDA_LINEAR_FAST*, ../include/kimi_kda_tree_dfs.cuh) change batched_kda_swap.o,
# KIMI_TURBO_PREFILL_DYNK (../include/kimi_prefill_dynk.h) changes prefix_cache.o, the scheduler and decision-policy
# switches (sched_v7.h, sched_policy_version.h) and the lone-decoder switch (prefill_pick.h) change the host objects
# and the host tests. The stamp is rewritten only when the flags differ from the last build, so everything that reads
# them rebuilds exactly then.
EXTRA_CXXFLAGS ?=
NVCCFLAGS += $(EXTRA_CXXFLAGS)
CXXFLAGS  += $(EXTRA_CXXFLAGS)
FLAGS_STAMP := extra_cxxflags.stamp

OBJS      := seq_pool.o prefix_cache.o batch_sched.o batched_kda_swap.o

.PHONY: all lib test test_host clean FORCE

$(FLAGS_STAMP): FORCE
	@printf '%s\n' '$(EXTRA_CXXFLAGS)' | cmp -s - $@ || printf '%s\n' '$(EXTRA_CXXFLAGS)' > $@
FORCE:

.DEFAULT_GOAL := all
$(OBJS): $(FLAGS_STAMP)

all: lib test

# sched_v7.h includes cold_prefix.h and sched_policy_version.h.
$(OBJS) test_sched_v7 test_onepass_sched_host test_onepass_sched_near_tail_host test_repl_head_sched_host: cold_prefix.h sched_policy_version.h

lib: libkimi_sched_v7.a

libkimi_sched_v7.a: $(OBJS)
	$(AR) rcs $@ $(OBJS)

SCHED_HDRS := ../include/kimi_wide_copy_switch.h ../include/kimi_prefix_images.h sched_internal.h ../include/kimi_retained_memory.h sched_v7.h sched_policy_version.h cold_prefix.h sched_page.h ../include/kimi_dspark_tip.h

seq_pool.o: seq_pool.cpp $(SCHED_HDRS) $(FLAGS_STAMP)
	$(CXX) $(CXXFLAGS) -c $< -o $@

prefix_cache.o: prefix_cache.cpp restore_ancestors.h $(SCHED_HDRS) ../include/kimi_prefill_dynk.h $(FLAGS_STAMP)
	$(CXX) $(CXXFLAGS) -c $< -o $@

batch_sched.o: batch_sched.cpp $(SCHED_HDRS) $(FLAGS_STAMP)
	$(CXX) $(CXXFLAGS) -c $< -o $@

batched_kda_swap.o: batched_kda_swap.cu $(SCHED_HDRS) ../include/kimi_ptx.cuh ../include/kimi_kda_tree.cuh ../include/kimi_kda_tree_dfs.cuh ../include/kimi_kda_tree_dfs_opt.cuh ../include/kimi_kernels.cuh ../include/kimi_fast.h $(FLAGS_STAMP)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

test: test_sched_v7

# The unit test reads sched_v7 KV slabs back through the ctx_v6 strided readers.
CTX_LIB   := ../ctx_v6/libkimi_ctx_v6.a

$(CTX_LIB): FORCE ../ctx_v6/kimi_ctx_v6.h ../ctx_v6/dsa_indexer.cu ../ctx_v6/tree_mla_paged.cu
	$(MAKE) -C ../ctx_v6 CUDA_HOME="$(CUDA_HOME)" NVCC="$(NVCC)" CUDA_LIB="$(CUDA_LIB)" EXTRA_CXXFLAGS="$(EXTRA_CXXFLAGS)" libkimi_ctx_v6.a

# test_sched_v7 runs the WY KDA prefill kernel for the near-tail checkpoint check (same EXTRA_CXXFLAGS).
KDA_WY_OBJ := ../prefill_v7/build/kda_wy_v7.o
$(KDA_WY_OBJ): ../prefill_v7/kda_wy_v7.cu ../prefill_v7/kda_wy_v7.cuh ../include/kimi_fast.h ../include/kimi_ptx.cuh FORCE
	$(MAKE) -C ../prefill_v7 CUDA_HOME="$(CUDA_HOME)" NVCC="$(NVCC)" EXTRA_CXXFLAGS="$(EXTRA_CXXFLAGS)" build/kda_wy_v7.o

test_sched_v7: test_sched_v7.cu prefill_plan.h libkimi_sched_v7.a $(CTX_LIB) $(KDA_WY_OBJ) $(FLAGS_STAMP)
	$(NVCC) $(NVCCFLAGS) test_sched_v7.cu libkimi_sched_v7.a $(CTX_LIB) $(KDA_WY_OBJ) $(LDFLAGS) -o $@

# Host-only unit tests of the concurrent prefill slice choice (prefill_pick.h) and the C=1 prefill chunk plan
# (prefill_plan.h); they need no CUDA toolkit.
HOST_CXX      ?= $(CXX)
HOST_CXXFLAGS := -O2 -std=c++17 -I. -Wall -Wextra -Werror $(EXTRA_CXXFLAGS)

test_prefill_pick_host: test_prefill_pick_host.cpp prefill_pick.h ../include/kimi_fast_batch.h cold_prefix.h page_restore.h $(FLAGS_STAMP)
	$(HOST_CXX) $(HOST_CXXFLAGS) $< -o $@

# KIMI_PACKED_PREFILL: the plan test also covers the packed KDA root planning (packed_roots.h -> sched_internal.h,
# which includes the CUDA runtime header), so it builds against the host stubs.
PACKED_HOST_FLAGS := $(if $(filter -DKIMI_PACKED_PREFILL=1,$(EXTRA_CXXFLAGS)),-I../spec_boost_v7/host_stubs -D__host__= -D__device__=)
test_prefill_plan_host: test_prefill_plan_host.cpp prefill_plan.h ../comm_v5/prefill_reservation.h ../src/packed_prefill.h ../src/short_suffix.h ../include/kimi_fast.h packed_roots.h $(FLAGS_STAMP)
	$(HOST_CXX) $(HOST_CXXFLAGS) $(PACKED_HOST_FLAGS) $< -o $@

test_prefill_plan_near_tail_host: test_prefill_plan_host.cpp prefill_plan.h ../comm_v5/prefill_reservation.h ../src/packed_prefill.h ../src/short_suffix.h ../include/kimi_fast.h packed_roots.h $(FLAGS_STAMP)
	$(HOST_CXX) $(HOST_CXXFLAGS) $(PACKED_HOST_FLAGS) -DKIMI_PREFILL_NEAR_TAIL_CKPT=1 $< -o $@

# Scheduler test of the one-pass prefill plan on the metadata-only scheduler: needs the CUDA toolkit (headers,
# cudart) but no GPU.
test_onepass_sched_host: test_onepass_sched_host.cpp prefill_plan.h libkimi_sched_v7.a $(FLAGS_STAMP)
	$(CXX) $(CXXFLAGS) $< libkimi_sched_v7.a $(LDFLAGS) -o $@

test_onepass_sched_near_tail_host: test_onepass_sched_host.cpp prefill_plan.h libkimi_sched_v7.a $(FLAGS_STAMP)
	$(CXX) $(CXXFLAGS) -DKIMI_PREFILL_NEAR_TAIL_CKPT=1 $< libkimi_sched_v7.a $(LDFLAGS) -o $@

# Scheduler test of replicated head pages (eviction of cached replicated leaves at admission) on the metadata-only
# scheduler: needs the CUDA toolkit (headers, cudart) but no GPU.
test_repl_head_sched_host: test_repl_head_sched_host.cpp ../src/wide_copy_step.h ../src/remote_kv_cache.h ../spec_boost_v7/copy_index.hpp ../src/batch_step_control.h ../src/engine_ctrl.h ../comm_v5/kimi_comm_v5.h prefill_pick.h restore_ancestors.h tip_retry.h libkimi_sched_v7.a $(FLAGS_STAMP)
	$(CXX) $(CXXFLAGS) $< libkimi_sched_v7.a $(LDFLAGS) -o $@

ifeq ($(HOST_STUBS),1)
# Compile the production page allocator, radix cache and scheduler with device calls trapped.
test_kv_admission_cpu: test_repl_head_sched_host.cpp ../src/wide_copy_step.h ../src/remote_kv_cache.h ../spec_boost_v7/copy_index.hpp ../src/batch_step_control.h ../src/engine_ctrl.h ../comm_v5/kimi_comm_v5.h prefill_pick.h tip_retry.h restore_ancestors.h seq_pool.cpp prefix_cache.cpp batch_sched.cpp \
                       test_cuda_stubs.h sched_internal.h ../include/kimi_retained_memory.h sched_v7.h sched_page.h cold_prefix.h sched_policy_version.h $(FLAGS_STAMP)
	$(HOST_CXX) $(HOST_CXXFLAGS) -I../spec_boost_v7/host_stubs -D__host__= -D__device__= \
	    -include test_cuda_stubs.h $(filter %.cpp,$^) -o $@

test_host: test_kv_admission_cpu

# Exercise partial-tip restore, image prefix identity and mixed image/text scheduling on the same stubs.
test_dynk_tip_cpu: test_onepass_sched_host.cpp restore_ancestors.h seq_pool.cpp prefix_cache.cpp batch_sched.cpp prefill_plan.h \
                   ../include/kimi_vision_inject.h ../include/kimi_prefill_dynk.h test_cuda_stubs.h sched_internal.h ../include/kimi_retained_memory.h sched_v7.h sched_page.h \
                   cold_prefix.h sched_policy_version.h $(FLAGS_STAMP)
	$(HOST_CXX) $(filter-out -DKIMI_TURBO_PREFILL_DYNK% -DKIMI_PARTIAL_TIP_CACHE% -DKIMI_VISION%,$(HOST_CXXFLAGS)) \
	    -DKIMI_TURBO_PREFILL_DYNK=1 -DKIMI_PARTIAL_TIP_CACHE=1 -DKIMI_VISION=1 \
	    -I../spec_boost_v7/host_stubs -D__host__= -D__device__= -include test_cuda_stubs.h $(filter %.cpp,$^) -o $@

test_dynk_tip_cpu test_kv_admission_cpu: ../include/kimi_prefix_images.h

test_host: test_dynk_tip_cpu
endif

test_host: test_prefill_pick_host test_prefill_plan_host test_prefill_plan_near_tail_host
	./test_prefill_pick_host
	./test_prefill_plan_host
	./test_prefill_plan_near_tail_host
ifeq ($(HOST_STUBS),1)
	./test_kv_admission_cpu
	./test_kv_admission_cpu --kv-admission
	./test_dynk_tip_cpu --dynk-tip
	./test_dynk_tip_cpu --image-prefix
	./test_dynk_tip_cpu --image-concurrency
endif


clean:
	rm -f $(OBJS) libkimi_sched_v7.a test_sched_v7 test_prefill_pick_host test_prefill_plan_host \
	      test_prefill_plan_near_tail_host test_onepass_sched_host test_onepass_sched_near_tail_host \
	      test_repl_head_sched_host test_kv_admission_cpu test_dynk_tip_cpu $(FLAGS_STAMP)
