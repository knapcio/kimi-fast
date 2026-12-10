# Standalone Makefile for dspark_tree (Blackwell GB10 sm_121a)
CUDA_HOME ?= /usr/local/cuda
NVCC      ?= $(CUDA_HOME)/bin/nvcc
CXX       ?= g++
ARCH      ?= compute_121a
CODE      ?= sm_121a
NVCCFLAGS := -O3 -std=c++17 -gencode arch=$(ARCH),code=$(CODE) -I. -I../include -I../spec_boost_v7 \
             --expt-relaxed-constexpr --ptxas-options=-v -Xcompiler -fPIC -lineinfo
CXXFLAGS  := -O3 -std=c++17 -I. -I../include -I../spec_boost_v7 -I$(CUDA_HOME)/include -fPIC -Wall -Wextra -fopenmp
# EXTRA_CXXFLAGS (e.g. -DKIMI_SPEC_PASSES=2, see dspark_passes.h; the warm prior, see kimi_dspark_tree.h) reach the
# host objects. This directory keeps its own flag stamp, rewritten whenever the flags differ from the last build of
# these objects (standalone or from the top-level build, which always recurses here), so libdspark_tree.a is always
# built with the flags of the latest invocation.
EXTRA_CXXFLAGS ?=
FLAGS_STAMP    := extra_cxxflags.stamp
CXXFLAGS  += $(EXTRA_CXXFLAGS)
LDFLAGS   := -L$(CUDA_HOME)/lib64 -lcudart -lpthread -lgomp

# Host-only unit tests: HOST_STUBS=1 builds without a CUDA toolkit (header stand-ins from spec_boost_v7).
HOST_STUBS ?= 0
ifeq ($(HOST_STUBS),1)
TIP_HOST_QUALIFIERS := -D__host__= -D__device__=
HOST_CXXFLAGS := -O2 -std=c++17 -I../spec_boost_v7/host_stubs -I. -I../include -I../spec_boost_v7 -Wall -Wextra
else
HOST_CXXFLAGS := -O2 -std=c++17 -I. -I../include -I../spec_boost_v7 -I$(CUDA_HOME)/include -Wall -Wextra
endif

OBJS            := dspark_kernels.o dspark_w6_quant.o dspark_tree_builder.o dspark_verify_host.o dspark_margin_irls.o
SPEC_BOOST_LIB  := ../spec_boost_v7/libkimi_spec_boost_v7.a
SPEC_BOOST_DEPS := kimi_dspark_tree.h ../include/kimi_fast.h \
                   ../spec_boost_v7/kimi_spec_boost_v7.h \
                   ../spec_boost_v7/sam_grace.hpp ../spec_boost_v7/sam_grace.cpp \
                   ../spec_boost_v7/skeleton_sam.hpp ../spec_boost_v7/skeleton_sam.cpp \
                   ../spec_boost_v7/draft_rls.cpp ../spec_boost_v7/spec_coupled.cpp \
                   ../spec_boost_v7/dspark_online_ttt.cuh ../spec_boost_v7/dspark_online_ttt.cu \
                   ../spec_boost_v7/Makefile

.PHONY: all clean test test_host FORCE

all: libdspark_tree.a test_dspark_tree test_coupled_gumbel_gpu

FORCE:
$(FLAGS_STAMP): FORCE
	@printf '%s\n' '$(EXTRA_CXXFLAGS)' | cmp -s - $@ || printf '%s\n' '$(EXTRA_CXXFLAGS)' > $@

dspark_kernels.o: dspark_kernels.cu dspark_kernels.cuh dspark_margin_math.cuh kimi_dspark_tree.h ../include/kimi_fast.h ../include/kimi_ptx.cuh \
                 ../include/kimi_turbo.cuh ../include/kimi_turbo_w6a8.cuh
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

dspark_w6_quant.o: dspark_w6_quant.cu dspark_kernels.cuh kimi_dspark_tree.h ../include/kimi_fast.h \
                  ../include/kimi_turbo.cuh ../include/kimi_turbo_w6a8.cuh
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

dspark_tree_builder.o: dspark_tree_builder.cpp tip_window.hpp tip_window_copy.hpp ../include/kimi_dspark_tip.h kimi_dspark_tree.h dspark_kernels.cuh dspark_margin_math.cuh dspark_passes.h ../include/kimi_fast.h ../include/kimi_loader.h ../spec_boost_v7/kimi_spec_boost_v7.h $(FLAGS_STAMP)
	$(CXX) $(CXXFLAGS) -c $< -o $@

dspark_verify_host.o: dspark_verify_host.cpp kimi_dspark_tree.h ../include/kimi_fast.h $(FLAGS_STAMP)
	$(CXX) $(CXXFLAGS) -c $< -o $@

dspark_margin_irls.o: dspark_margin_irls.cpp kimi_dspark_tree.h dspark_margin_math.cuh ../include/kimi_fast.h $(FLAGS_STAMP)
	$(CXX) $(CXXFLAGS) -c $< -o $@

libdspark_tree.a: $(OBJS)
	ar rcs $@ $(OBJS)

$(SPEC_BOOST_LIB): $(SPEC_BOOST_DEPS)
	$(MAKE) -C ../spec_boost_v7 CUDA_HOME="$(CUDA_HOME)" NVCC="$(NVCC)" libkimi_spec_boost_v7.a

target_head_test.o: ../src/kernels_dense_fp8.cu ../include/kimi_kernels.cuh ../include/kimi_ptx.cuh ../include/kimi_turbo.cuh ../include/kimi_z2b_hooks.cuh ../comm_v5/comm_ptx_v5.cuh
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

test_dspark_tree: tip_window.hpp tip_window_copy.hpp target_head_test.o test_dspark_tree.cu $(OBJS) $(SPEC_BOOST_LIB) kimi_dspark_tree.h dspark_kernels.cuh dspark_margin_math.cuh ../spec_boost_v7/spec_horizon.hpp
	$(NVCC) $(NVCCFLAGS) $(filter -DKIMI_DSPARK_CTX_WITH_TIP -DKIMI_DSPARK_CTX_WITH_TIP=%,$(EXTRA_CXXFLAGS)) -Xcompiler -fopenmp test_dspark_tree.cu target_head_test.o $(OBJS) $(SPEC_BOOST_LIB) $(LDFLAGS) -o $@

# Weight-free GPU check of the coupled Gumbel-Max shortlist kernel (C=1 and batched launchers).
test_coupled_gumbel_gpu: test_coupled_gumbel_gpu.cu dspark_kernels.o dspark_verify_host.o dspark_kernels.cuh kimi_dspark_tree.h
	$(NVCC) $(NVCCFLAGS) test_coupled_gumbel_gpu.cu dspark_kernels.o dspark_verify_host.o $(LDFLAGS) -o $@

# The build configuration the library reports (dspark_tree_build_config, dspark_acceptance_estimator_build_prior)
# equals the macros of the same flags. Links the CUDA objects but runs without a GPU.
test_build_config: test_build_config.cpp libdspark_tree.a $(SPEC_BOOST_LIB) kimi_dspark_tree.h dspark_passes.h $(FLAGS_STAMP)
	$(NVCC) $(NVCCFLAGS) $(EXTRA_CXXFLAGS) -Xcompiler -fopenmp test_build_config.cpp libdspark_tree.a $(SPEC_BOOST_LIB) \
		$(LDFLAGS) -o $@

# Margin-IRLS estimator scope: per-sequence reproducibility of widths and step boundaries (no GPU).
test_irls_host: test_irls_host.cpp dspark_margin_irls.cpp kimi_dspark_tree.h dspark_margin_math.cuh \
                ../include/kimi_fast.h ../spec_boost_v7/spec_horizon.hpp ../spec_boost_v7/seq_irls.hpp
	$(CXX) $(HOST_CXXFLAGS) test_irls_host.cpp dspark_margin_irls.cpp -o $@

test: test_dspark_tree test_coupled_gumbel_gpu test_irls_host
	./test_coupled_gumbel_gpu
	./test_irls_host
	./test_dspark_tree

test_tip_window_host: test_tip_window_host.cpp tip_window.hpp ../sched_v7/draft_tip.hpp ../sched_v7/sched_internal.h ../sched_v7/sched_v7.h ../include/kimi_dspark_tip.h
	$(CXX) $(HOST_CXXFLAGS) $(TIP_HOST_QUALIFIERS) -DKIMI_DSPARK_CTX_WITH_TIP=1 $< -o $@

test_host: test_irls_host test_tip_window_host
	./test_irls_host
	./test_tip_window_host

clean:
	rm -f target_head_test.o $(OBJS) libdspark_tree.a test_dspark_tree test_coupled_gumbel_gpu test_irls_host \
	      test_build_config test_tip_window_host $(FLAGS_STAMP)
