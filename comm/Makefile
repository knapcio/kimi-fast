# Self-contained Makefile for kimi-fast/comm (Blackwell GB10 sm_121a)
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
# Build switches shared with libkimi_fast (passed by the top-level Makefile: -DKIMI_MOE_DOWN_Q1417=1 selects the
# Q14.17 routed c_ms fold). A change of EXTRA_CXXFLAGS rebuilds the CUDA objects (build/extra_cxxflags.stamp).
# EXTRA_CXXFLAGS reach the CUDA objects and the test, e.g. the --turbo BF16-wire c_ms limits:
#   make EXTRA_CXXFLAGS=-DKIMI_TURBO_CMS_WIDE=1  (up to 100 BF16 rows per call on the FP32 routed c_ms grid; default 0:
#        16 rows on min(rows, 4) CTAs; kimi_comm_v5.h)
# The top-level build passes its own EXTRA_CXXFLAGS and always recurses here; the flag stamp is rewritten whenever the
# flags differ from the last build, so the objects are rebuilt exactly on a flag change.
EXTRA_CXXFLAGS ?=
NVCCFLAGS += $(EXTRA_CXXFLAGS)
CXXFLAGS  += $(EXTRA_CXXFLAGS)
FLAGS_STAMP := build/extra_cxxflags.stamp

LIB_OBJS   := build/comm_proxy_v5.o build/comm_decode_v5.o build/comm_prefill_v5.o
TARGET_LIB := build/libkimi_comm_v5.a
TARGET_TST := build/test_comm_v5
TARGET_VIS_TST := build/test_vision_inject
TARGET_PF_OPT_TST := build/test_prefill_comm_opt

.PHONY: all test check-c17 clean FORCE

all: $(TARGET_LIB) $(TARGET_TST) $(TARGET_VIS_TST) $(TARGET_PF_OPT_TST)

build:
	mkdir -p build

$(FLAGS_STAMP): FORCE | build
	@printf '%s\n' '$(EXTRA_CXXFLAGS)' | cmp -s - $@ || printf '%s\n' '$(EXTRA_CXXFLAGS)' > $@
FORCE:

build/comm_proxy_v5.o: comm_proxy_v5.cpp kimi_comm_v5.h vision_frame.h vision_socket.h vision_upload.h ../include/kimi_fast_batch.h prefill_reservation.h ../include/kimi_vision_switch.h $(FLAGS_STAMP) | build
	$(HOST_CXX) $(CXXFLAGS) -c $< -o $@

build/comm_decode_v5.o: comm_decode_v5.cu comm_decode_v5.cuh kimi_comm_v5.h comm_ptx_v5.cuh ../src/decode_l2_prefetch.h ../include/kimi_ptx.cuh ../pack/kimi_shard_geometry.h $(FLAGS_STAMP) | build
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

build/comm_prefill_v5.o: comm_prefill_v5.cu prefill_comm_opt.h router_rows.h comm_prefill_v5.cuh ../prefill/dsa_dispatch.h ../sched/sched_page.h kimi_comm_v5.h comm_ptx_v5.cuh ../src/decode_l2_prefetch.h ../include/kimi_ptx.cuh ../include/kimi_postwht_pack.cuh $(FLAGS_STAMP) | build
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(TARGET_LIB): $(LIB_OBJS) | build
	$(AR) rcs $@ $(LIB_OBJS)

$(TARGET_TST): test_comm_v5.cu $(TARGET_LIB) kimi_comm_v5.h kimi_router_geometry.h ../pack/kimi_shard_geometry.h comm_ptx_v5.cuh comm_prefill_v5.cuh ../include/kimi_ptx.cuh $(FLAGS_STAMP) | build
	$(NVCC) $(NVCCFLAGS) test_comm_v5.cu $(TARGET_LIB) $(LDFLAGS) -o $@

$(TARGET_VIS_TST): test_vision_inject.cu $(TARGET_LIB) kimi_comm_v5.h ../include/kimi_vision_inject.h ../src/vision_broadcast.h ../src/prefill_slots.h $(FLAGS_STAMP) | build
	$(NVCC) $(filter-out -DKIMI_VISION=%,$(NVCCFLAGS)) -DKIMI_VISION=1 test_vision_inject.cu $(TARGET_LIB) $(LDFLAGS) -o $@

$(TARGET_PF_OPT_TST): test_prefill_comm_opt.cu $(TARGET_LIB) kimi_comm_v5.h comm_prefill_v5.cuh prefill_comm_opt.h router_rows.h ../sched/sched_page.h ../prefill/dsa_threshold.h $(FLAGS_STAMP) | build
	$(NVCC) $(filter-out -DKIMI_PREFILL_COMM_OPT=%,$(NVCCFLAGS)) -DKIMI_PREFILL_COMM_OPT=1 test_prefill_comm_opt.cu $(TARGET_LIB) $(LDFLAGS) -o $@

check-c17: kimi_comm_v5.h comm_prefill_v5.cuh
	printf '#include "kimi_comm_v5.h"\n' | $(HOST_CC) -std=c17 -Wall -Wextra -Werror -I. -I$(CUDA_HOME)/include -x c -fsyntax-only -
	printf '#include "comm_prefill_v5.cuh"\n' | $(HOST_CC) -std=c17 -Wall -Wextra -Werror -I. -I$(CUDA_HOME)/include -x c -fsyntax-only -

test: $(TARGET_TST) $(TARGET_VIS_TST) $(TARGET_PF_OPT_TST)
	./$(TARGET_TST)
	./$(TARGET_VIS_TST)
	./$(TARGET_PF_OPT_TST)

clean:
	rm -rf build
