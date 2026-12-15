# Standalone Makefile for dspark_tree (Blackwell GB10 sm_121a)
CUDA_HOME ?= /usr/local/cuda
NVCC      ?= $(CUDA_HOME)/bin/nvcc
CXX       ?= g++
ARCH      ?= compute_121a
CODE      ?= sm_121a
NVCCFLAGS := -O3 -std=c++17 -gencode arch=$(ARCH),code=$(CODE) -I. -I../include -I../spec_boost \
             --expt-relaxed-constexpr --ptxas-options=-v -Xcompiler -fPIC -lineinfo
CXXFLAGS  := -O3 -std=c++17 -I. -I../include -I../spec_boost -I$(CUDA_HOME)/include -fPIC -Wall -Wextra -fopenmp
# EXTRA_CXXFLAGS (e.g. -DKIMI_SPEC_PASSES=2, see dspark_passes.h; the warm prior, see kimi_dspark_tree.h; the DSpark
# step variants below) reach every host and CUDA object and every test
# here. This directory keeps its own flag stamp, rewritten whenever the flags differ from the last build of these
# objects (standalone or from the top-level build, which always recurses here), so libdspark_tree.a is always built
# with the flags of the latest invocation.
EXTRA_CXXFLAGS ?=
FLAGS_STAMP    := extra_cxxflags.stamp
CXXFLAGS  += $(EXTRA_CXXFLAGS)
NVCCFLAGS += $(EXTRA_CXXFLAGS)
# DSpark step variants (dspark_step_variants.h); their kernels are in dspark_step_kernels.cu:
#   KIMI_DSPARK_KV_ONE_CALL=1      context K/V rows in the block's fused Q/K/V GEMV (bit-identical; default 1)
#   KIMI_DSPARK_GQA_TILED=1|2      tiled window attention: 1 bit-identical (default), 2 split window (draft arithmetic
#                                  changes)
#   KIMI_DSPARK_EPILOGUE_FUSED=1   TP residual add + next RMSNorm/quant in one kernel (bit-identical; default 1)
# Every CUDA object and test program of this directory gets the full EXTRA_CXXFLAGS (one flag set for the whole
# build); dspark_step_kernels.o is always linked (with every variant at 0 it holds no kernels).
LDFLAGS   := -L$(CUDA_HOME)/lib64 -lcudart -lpthread -lgomp

# Host-only unit tests: HOST_STUBS=1 builds without a CUDA toolkit (header stand-ins from spec_boost).
HOST_STUBS ?= 0
ifeq ($(HOST_STUBS),1)
HOST_CXXFLAGS := -O2 -std=c++17 -I../spec_boost/host_stubs -I. -I../include -I../spec_boost -Wall -Wextra
else
HOST_CXXFLAGS := -O2 -std=c++17 -I. -I../include -I../spec_boost -I$(CUDA_HOME)/include -Wall -Wextra
endif
HOST_CXXFLAGS += $(EXTRA_CXXFLAGS)

OBJS            := dspark_kernels.o dspark_w6_quant.o dspark_tree_builder.o dspark_verify_host.o dspark_margin_irls.o
OBJS            += dspark_step_kernels.o
SPEC_BOOST_LIB  := ../spec_boost/libkimi_spec_boost_v7.a
SPEC_BOOST_DEPS := kimi_dspark_tree.h dspark_step_variants.h ../include/kimi_fast.h \
                   ../spec_boost/kimi_spec_boost_v7.h \
                   ../spec_boost/sam_grace.hpp ../spec_boost/sam_grace.cpp \
                   ../spec_boost/skeleton_sam.hpp ../spec_boost/skeleton_sam.cpp \
                   ../spec_boost/draft_rls.cpp ../spec_boost/spec_coupled.cpp \
                   ../spec_boost/dspark_online_ttt.cuh ../spec_boost/dspark_online_ttt.cu \
                   ../spec_boost/Makefile

.PHONY: all clean test test_host FORCE

all: libdspark_tree.a test_dspark_tree test_coupled_gumbel_gpu

FORCE:
$(FLAGS_STAMP): FORCE
	@printf '%s\n' '$(EXTRA_CXXFLAGS)' | cmp -s - $@ || printf '%s\n' '$(EXTRA_CXXFLAGS)' > $@

dspark_kernels.o: dspark_kernels.cu d2_sibling.h dspark_kernels.cuh dspark_margin_math.cuh kimi_dspark_tree.h ../include/kimi_fast.h ../include/kimi_ptx.cuh \
                 ../include/kimi_turbo.cuh ../include/kimi_turbo_w6a8.cuh dspark_step_variants.h $(FLAGS_STAMP)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

dspark_w6_quant.o: dspark_w6_quant.cu dspark_kernels.cuh kimi_dspark_tree.h ../include/kimi_fast.h \
                  ../include/kimi_turbo.cuh ../include/kimi_turbo_w6a8.cuh dspark_step_variants.h $(FLAGS_STAMP)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

dspark_step_kernels.o: dspark_step_kernels.cu dspark_kernels.cuh kimi_dspark_tree.h dspark_step_variants.h \
                      ../include/kimi_fast.h ../include/kimi_ptx.cuh ../include/kimi_turbo_w6a8.cuh $(FLAGS_STAMP)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

dspark_tree_builder.o: dspark_tree_builder.cpp ast_resident_head.h d2_sibling.h kimi_dspark_tree.h dspark_step_variants.h dspark_kernels.cuh dspark_margin_math.cuh dspark_passes.h ../include/kimi_fast.h ../include/kimi_loader.h ../spec_boost/kimi_spec_boost_v7.h $(FLAGS_STAMP)
	$(CXX) $(CXXFLAGS) -c $< -o $@

dspark_verify_host.o: dspark_verify_host.cpp kimi_dspark_tree.h ../include/kimi_fast.h $(FLAGS_STAMP)
	$(CXX) $(CXXFLAGS) -c $< -o $@

dspark_margin_irls.o: dspark_margin_irls.cpp kimi_dspark_tree.h dspark_margin_math.cuh ../include/kimi_fast.h $(FLAGS_STAMP)
	$(CXX) $(CXXFLAGS) -c $< -o $@

libdspark_tree.a: $(OBJS) $(FLAGS_STAMP)
	rm -f $@
	ar rcs $@ $(OBJS)

# Always recurses with this build's flags (spec_boost keeps its own flag stamp).
$(SPEC_BOOST_LIB): FORCE $(SPEC_BOOST_DEPS)
	$(MAKE) -C ../spec_boost CUDA_HOME="$(CUDA_HOME)" NVCC="$(NVCC)" EXTRA_CXXFLAGS="$(EXTRA_CXXFLAGS)" libkimi_spec_boost_v7.a

target_head_test.o: ../src/kernels_dense_fp8.cu ../include/kimi_kernels.cuh ../include/kimi_ptx.cuh ../include/kimi_turbo.cuh ../include/kimi_z2b_hooks.cuh ../comm/comm_ptx_v5.cuh $(FLAGS_STAMP)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

test_dspark_tree: target_head_test.o test_dspark_tree.cu $(OBJS) $(SPEC_BOOST_LIB) kimi_dspark_tree.h dspark_kernels.cuh dspark_margin_math.cuh ../spec_boost/spec_horizon.hpp $(FLAGS_STAMP)
	$(NVCC) $(NVCCFLAGS) -Xcompiler -fopenmp test_dspark_tree.cu target_head_test.o $(OBJS) $(SPEC_BOOST_LIB) $(LDFLAGS) -o $@

# Weight-free GPU check of the coupled Gumbel-Max shortlist kernel (C=1 and batched launchers).
test_coupled_gumbel_gpu: test_coupled_gumbel_gpu.cu dspark_kernels.o dspark_verify_host.o dspark_kernels.cuh kimi_dspark_tree.h \
                         ../include/kimi_dspark_shortlist.h ../src/dspark_shortlist.cuh ../comm/comm_ptx_v5.cuh ../comm/kimi_comm_v5.h \
                         test_shortlist_merge.cuh test_shortlist_cases.h $(FLAGS_STAMP)
	$(NVCC) $(NVCCFLAGS) test_coupled_gumbel_gpu.cu dspark_kernels.o dspark_verify_host.o $(LDFLAGS) -o $@

# The build configuration the library reports (dspark_tree_build_config, dspark_acceptance_estimator_build_prior)
# equals the macros of the same flags. Links the CUDA objects but runs without a GPU.
test_build_config: test_build_config.cpp libdspark_tree.a $(SPEC_BOOST_LIB) kimi_dspark_tree.h dspark_passes.h $(FLAGS_STAMP)
	$(NVCC) $(NVCCFLAGS) -Xcompiler -fopenmp test_build_config.cpp libdspark_tree.a $(SPEC_BOOST_LIB) \
		$(LDFLAGS) -o $@

# Margin-IRLS estimator scope: per-sequence reproducibility of widths and step boundaries (no GPU).
IRLS_HOST_DEPS := test_irls_host.cpp dspark_margin_irls.cpp kimi_dspark_tree.h dspark_margin_math.cuh \
                  ../include/kimi_fast.h ../spec_boost/spec_horizon.hpp ../spec_boost/seq_irls.hpp
test_irls_host: $(IRLS_HOST_DEPS) $(FLAGS_STAMP)
	$(CXX) $(HOST_CXXFLAGS) test_irls_host.cpp dspark_margin_irls.cpp -o $@

# The same checks without the short-prompt prior and the early first refit (both default on since v1.5.1,
# kimi_dspark_tree.h): the v1.5.0 estimator.
IRLS_VARIANT_FLAGS ?= -DKIMI_IRLS_SHORT_PRIOR=0 -DKIMI_IRLS_FIRST_REFIT=0
test_irls_host_variant: $(IRLS_HOST_DEPS) FORCE
	$(CXX) $(HOST_CXXFLAGS) $(IRLS_VARIANT_FLAGS) test_irls_host.cpp dspark_margin_irls.cpp -o $@

test: test_dspark_tree test_coupled_gumbel_gpu test_irls_host
	./test_coupled_gumbel_gpu
	./test_irls_host
	./test_dspark_tree

test_shortlist_host: test_shortlist_host.cpp test_shortlist_cases.h ../include/kimi_dspark_shortlist.h
	$(CXX) $(HOST_CXXFLAGS) -DKIMI_DSPARK_SHORTLIST_MERGE=1 $< -o $@

test_host: test_irls_host test_irls_host_variant test_shortlist_host
	./test_irls_host
	./test_irls_host_variant
	./test_shortlist_host

clean:
	rm -f target_head_test.o $(OBJS) dspark_step_kernels.o \
	      libdspark_tree.a test_dspark_tree test_coupled_gumbel_gpu test_irls_host test_irls_host_variant test_build_config \
	      test_shortlist_host $(FLAGS_STAMP)
