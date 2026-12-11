# Standalone Makefile for kimi-fast/spec_boost_v7 (Blackwell GB10 sm_121a + Grace ARM64)
CUDA_HOME ?= /usr/local/cuda
NVCC      ?= $(CUDA_HOME)/bin/nvcc
CXX       ?= g++
ARCH      ?= compute_121a
CODE      ?= sm_121a
NVCCFLAGS := -O3 -std=c++17 -gencode arch=$(ARCH),code=$(CODE) -I. -I../include -I../dspark_tree \
             --expt-relaxed-constexpr --ptxas-options=-v -Xcompiler -fPIC,-Wall,-Wextra -lineinfo
CXXFLAGS  := -O3 -std=c++17 -I. -I../include -I../dspark_tree -I$(CUDA_HOME)/include \
             -fPIC -Wall -Wextra
LDFLAGS   := -L$(CUDA_HOME)/lib64 -lcudart -lpthread

# Host-only unit tests: HOST_STUBS=1 builds without a CUDA toolkit (header stand-ins only).
HOST_STUBS ?= 0
ifeq ($(HOST_STUBS),1)
HOST_CXXFLAGS := -O2 -std=c++17 -Ihost_stubs -I. -I../include -I../dspark_tree -Wall -Wextra
else
HOST_CXXFLAGS := -O2 -std=c++17 -I. -I../include -I../dspark_tree -I$(CUDA_HOME)/include -Wall -Wextra
endif

# The top-level build passes its EXTRA_CXXFLAGS (e.g. -DKIMI_HORIZON_STEP_MS=84.6, -DKIMI_BATCH_SAM_SKELETON_FLOOR=1)
# to every object and test here, with one exception: test_spec_horizon_host stays the frozen default-model regression
# (no EXTRA_CXXFLAGS); test_spec_horizon_selected_host is the same test built with them. The flag stamp lives here and
# is rewritten whenever the flags differ from the last build, standalone or from the top level, so every object and
# binary matches the flags of the latest invocation.
EXTRA_CXXFLAGS ?=
FLAGS_STAMP    := extra_cxxflags.stamp
CXXFLAGS       += $(EXTRA_CXXFLAGS)
NVCCFLAGS      += $(EXTRA_CXXFLAGS)
# Host tests built with the flags (all but test_spec_horizon_host).
HOST_SEL_CXXFLAGS = $(HOST_CXXFLAGS) $(EXTRA_CXXFLAGS)

HDRS := kimi_spec_boost_v7.h ../include/kimi_fast.h ../dspark_tree/kimi_dspark_tree.h $(FLAGS_STAMP)
OBJS := sam_grace.o skeleton_sam.o draft_rls.o spec_coupled.o dspark_online_ttt.o
WAVE_L2_HOST_SRCS := test_wave_l2_host.cpp sam_grace.cpp skeleton_sam.cpp draft_rls.cpp spec_coupled.cpp \
                     ../dspark_tree/dspark_verify_host.cpp
HORIZON_HOST_SRCS := test_spec_horizon_host.cpp sam_grace.cpp skeleton_sam.cpp
HISTORY_HOST_SRCS := test_sam_history_host.cpp sam_grace.cpp skeleton_sam.cpp
BATCH_SAM_HOST_SRCS := test_batch_sam_host.cpp sam_grace.cpp skeleton_sam.cpp

.PHONY: all clean test test_host FORCE

all: libkimi_spec_boost_v7.a test_spec_boost_v7 test_wave_l2_host test_spec_horizon_host \
     test_spec_horizon_selected_host test_c1_prime_host test_sam_history_host test_batch_sam_host

FORCE:
$(FLAGS_STAMP): FORCE
	@printf '%s\n' '$(EXTRA_CXXFLAGS)' | cmp -s - $@ || printf '%s\n' '$(EXTRA_CXXFLAGS)' > $@

sam_grace.o: sam_grace.cpp sam_grace.hpp skeleton_sam.hpp $(HDRS)
	$(CXX) $(CXXFLAGS) -c $< -o $@

skeleton_sam.o: skeleton_sam.cpp skeleton_sam.hpp $(HDRS)
	$(CXX) $(CXXFLAGS) -c $< -o $@

draft_rls.o: draft_rls.cpp $(HDRS)
	$(CXX) $(CXXFLAGS) -c $< -o $@

spec_coupled.o: spec_coupled.cpp $(HDRS)
	$(CXX) $(CXXFLAGS) -c $< -o $@

dspark_online_ttt.o: dspark_online_ttt.cu dspark_online_ttt.cuh $(HDRS)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

libkimi_spec_boost_v7.a: $(OBJS)
	ar rcs $@ $(OBJS)

test_spec_boost_v7: test_spec_boost_v7.cu libkimi_spec_boost_v7.a kimi_spec_boost_v7.h sam_grace.hpp dspark_online_ttt.cuh
	$(NVCC) $(NVCCFLAGS) test_spec_boost_v7.cu libkimi_spec_boost_v7.a $(LDFLAGS) -o $@

test_wave_l2_host: $(WAVE_L2_HOST_SRCS) skeleton_sam.hpp $(HDRS)
	$(CXX) $(HOST_SEL_CXXFLAGS) $(WAVE_L2_HOST_SRCS) -lpthread -o $@

test_spec_horizon_host: $(HORIZON_HOST_SRCS) spec_horizon.hpp sam_grace.hpp skeleton_sam.hpp $(HDRS)
	$(CXX) $(HOST_CXXFLAGS) $(HORIZON_HOST_SRCS) -o $@

test_spec_horizon_selected_host: ../dspark_tree/d2_sibling.h $(HORIZON_HOST_SRCS) spec_horizon.hpp sam_grace.hpp skeleton_sam.hpp $(HDRS) $(FLAGS_STAMP)
	$(CXX) $(HOST_SEL_CXXFLAGS) -DKIMI_HORIZON_TEST_SELECTED_MODEL=1 $(HORIZON_HOST_SRCS) -o $@

test_c1_prime_host: test_c1_prime_host.cpp c1_draft_prime.hpp $(FLAGS_STAMP)
	$(CXX) $(HOST_SEL_CXXFLAGS) test_c1_prime_host.cpp -o $@

test_sam_history_host: $(HISTORY_HOST_SRCS) session_history.hpp sam_grace.hpp skeleton_sam.hpp $(HDRS)
	$(CXX) $(HOST_SEL_CXXFLAGS) $(HISTORY_HOST_SRCS) -o $@

test_batch_sam_host: $(BATCH_SAM_HOST_SRCS) seq_sam.hpp session_history.hpp sam_grace.hpp skeleton_sam.hpp $(HDRS)
	$(CXX) $(HOST_SEL_CXXFLAGS) $(BATCH_SAM_HOST_SRCS) -o $@

# Host cost of the per-sequence SAM indexes in batched steps (not part of the test targets).
bench_batch_sam_host: bench_batch_sam_host.cpp sam_grace.cpp skeleton_sam.cpp seq_sam.hpp session_history.hpp sam_grace.hpp skeleton_sam.hpp $(HDRS)
	$(CXX) $(HOST_SEL_CXXFLAGS) bench_batch_sam_host.cpp sam_grace.cpp skeleton_sam.cpp -o $@

test_wide_copy: ../include/kimi_wide_copy_switch.h ../src/batch_plan_digest.h wide_copy_policy.hpp wide_copy_model.hpp spec_horizon.hpp test_wide_copy.cpp copy_index.hpp sam_grace.o skeleton_sam.o
	$(CXX) $(CXXFLAGS) test_wide_copy.cpp sam_grace.o skeleton_sam.o -o $@

test: test_wide_copy test_spec_boost_v7 test_wave_l2_host test_spec_horizon_host test_spec_horizon_selected_host \
      test_c1_prime_host test_sam_history_host test_batch_sam_host
	./test_wide_copy
	./test_wave_l2_host
	./test_spec_horizon_host
	./test_spec_horizon_selected_host
	./test_c1_prime_host
	./test_sam_history_host
	./test_batch_sam_host
	./test_spec_boost_v7

# KIMI_WIDE_COPY_ADAPTIVE defaults to 1 (../include/kimi_wide_copy_switch.h): run unless the build turns it off.
ifeq ($(filter -DKIMI_WIDE_COPY_ADAPTIVE=0,$(EXTRA_CXXFLAGS)),)
test_host: test_wide_policy_host
test_wide_policy_host: ../include/kimi_wide_copy_switch.h ../src/batch_plan_digest.h test_wide_copy.cpp copy_index.hpp wide_copy_policy.hpp wide_copy_model.hpp spec_horizon.hpp $(HDRS) sam_grace.cpp skeleton_sam.cpp
	$(CXX) $(HOST_SEL_CXXFLAGS) $(if $(filter 1,$(HOST_STUBS)),-D__host__= -D__device__=) test_wide_copy.cpp sam_grace.cpp skeleton_sam.cpp -o $@
	./$@
.PHONY: test_wide_policy_host
endif

test_host: test_wave_l2_host test_spec_horizon_host test_spec_horizon_selected_host test_c1_prime_host \
           test_sam_history_host test_batch_sam_host
	./test_wave_l2_host
	./test_spec_horizon_host
	./test_spec_horizon_selected_host
	./test_c1_prime_host
	./test_sam_history_host
	./test_batch_sam_host

clean:
	rm -f $(OBJS) libkimi_spec_boost_v7.a test_spec_boost_v7 test_wave_l2_host test_spec_horizon_host test_wide_copy \
	      test_spec_horizon_selected_host test_c1_prime_host test_sam_history_host test_batch_sam_host \
	      test_wide_policy_host bench_batch_sam_host extra_cxxflags.stamp
