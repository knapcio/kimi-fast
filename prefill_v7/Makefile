# Self-contained Makefile for prefill_v7 (Blackwell GB10 sm_121a)
# Strictly isolated inside prefill_v7/ — builds build/libkimi_prefill_v7.a and build/test_prefill_v7
CUDA_HOME ?= /usr/local/cuda
NVCC      ?= $(CUDA_HOME)/bin/nvcc
CXX       ?= g++
AR        ?= ar
ARCH      ?= compute_121a
CODE      ?= sm_121a

NVCCFLAGS := -O3 -std=c++17 -gencode arch=$(ARCH),code=$(CODE) -I. -I../include -I../kernels_v5 \
             --expt-relaxed-constexpr --ptxas-options=-v -Xcompiler "-fPIC -Wall -Wextra" -lineinfo
# Build-time switches of the library objects (the top-level Makefile passes its EXTRA_CXXFLAGS), e.g.
#   make EXTRA_CXXFLAGS="-DKIMI_PREFILL_TILE_REUSE=1 -DKIMI_PREFILL_DOWN_TRANSPOSED=1"
#   KIMI_PREFILL_TILE_REUSE=1      pre-WHT BM=80 MoE FC1 scales the x_wht tile by alpha once per kb in SMEM (full
#                                  expert layout; +40,960 B SMEM); default 0
#   KIMI_PREFILL_DOWN_TRANSPOSED=1 post-WHT BM=80 MoE Down issues each Q14.17 red.add row as one 128 B token-row
#                                  segment via a 4,352 B SMEM stage per half; default 0
# Both are byte-identical to 0 (moe_prefill_v7.cu). test_prefill_v7 tests 12-14 build every setting themselves.
# Extra flags for every object and the test binary (e.g. -DKIMI_PREFILL_GROUP_PARALLEL=1, -DKIMI_TURBO_PREFILL_FP8=1,
# or -DKIMI_TURBO_KDA_FP16=1: single-pass FP16 --turbo KDA WY prefill, kda_wy_v7.cu; see ../Makefile); a change
# rebuilds them (build/extra_cxxflags.stamp).
EXTRA_CXXFLAGS ?=
NVCCFLAGS_AB := $(NVCCFLAGS)
NVCCFLAGS    += $(EXTRA_CXXFLAGS)
FLAGS_STAMP  := build/extra_cxxflags.stamp
CXXFLAGS  := -O3 -std=c++17 -I. -I../include -I$(CUDA_HOME)/include -fPIC -Wall -Wextra
CXXFLAGS  += $(EXTRA_CXXFLAGS)
LDFLAGS   := -L$(CUDA_HOME)/lib64 -L$(CUDA_HOME)/lib64/stubs -L$(CUDA_HOME)/lib -L$(CUDA_HOME)/lib/stubs -lcuda -lpthread

V7_SRCS := \
	dense_mxfp8_v7.cu \
	kda_wy_v7.cu \
	dsa_tc_prefill_v7.cu \
	flash_mla_unabsorbed_v7.cu \
	shared_k2_prefill_v7.cu \
	moe_prefill_v7.cu

V7_OBJS := $(addprefix build/,$(V7_SRCS:.cu=.o))

# Read-only reference objects compiled into prefill_v7/build/ for head-to-head parity & benchmarking
REF_CU_OBJS := \
	build/ref_dense_fp8.o \
	build/ref_kda_mla.o \
	build/ref_v5_kda_mla.o

REF_CPP_OBJS := build/ref_loader.o

REF_HDRS := ../include/kimi_fast.h ../include/kimi_ptx.cuh ../include/kimi_kernels.cuh ../include/kimi_loader.h ../include/kimi_turbo.cuh ../include/kimi_z2b_hooks.cuh

.PHONY: all clean test FORCE

all: build/libkimi_prefill_v7.a build/test_prefill_v7

build:
	mkdir -p build

# Rewritten only when EXTRA_CXXFLAGS differs from the last build, so the objects rebuild exactly on a flag change.
$(FLAGS_STAMP): FORCE | build
	@printf '%s\n' '$(EXTRA_CXXFLAGS)' | cmp -s - $@ || printf '%s\n' '$(EXTRA_CXXFLAGS)' > $@
FORCE:

build/dsa_tc_prefill_v7.o: dsa_threshold.h

MOE_LAYOUT_HDRS := ../include/kimi_moe_layout.cuh ../include/kimi_moe_compact_scales.h

build/kda_wy_v7.o: kda_wy_intra_exact_opt.cuh

build/%.o: %.cu %.cuh ../include/kimi_fast.h ../include/kimi_ptx.cuh ../include/kimi_kernels.cuh ../include/kimi_turbo.cuh ../include/kimi_z2b_hooks.cuh $(MOE_LAYOUT_HDRS) $(FLAGS_STAMP) | build
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

build/kda_wy_v7.o: kda_wy_fp16.cuh

# moe_prefill_v7.cu once per switch setting, each in its own namespace (test_moe_ab.cu), for tests 12-14.
MOE_AB_OBJS := build/moe_ab_off.o build/moe_ab_reuse.o build/moe_ab_rowt.o build/moe_ab_both.o
build/moe_ab_off.o:   AB_FLAGS := -DKIMI_MOE_AB_NS=moe_ab_off   -DKIMI_PREFILL_TILE_REUSE=0 -DKIMI_PREFILL_DOWN_TRANSPOSED=0
build/moe_ab_reuse.o: AB_FLAGS := -DKIMI_MOE_AB_NS=moe_ab_reuse -DKIMI_PREFILL_TILE_REUSE=1 -DKIMI_PREFILL_DOWN_TRANSPOSED=0
build/moe_ab_rowt.o:  AB_FLAGS := -DKIMI_MOE_AB_NS=moe_ab_rowt  -DKIMI_PREFILL_TILE_REUSE=0 -DKIMI_PREFILL_DOWN_TRANSPOSED=1
build/moe_ab_both.o:  AB_FLAGS := -DKIMI_MOE_AB_NS=moe_ab_both  -DKIMI_PREFILL_TILE_REUSE=1 -DKIMI_PREFILL_DOWN_TRANSPOSED=1
$(MOE_AB_OBJS): build/moe_ab_%.o: test_moe_ab.cu test_moe_ab.cuh moe_prefill_v7.cu moe_prefill_v7.cuh ../include/kimi_fast.h ../include/kimi_ptx.cuh $(MOE_LAYOUT_HDRS) | build
	$(NVCC) $(NVCCFLAGS_AB) $(AB_FLAGS) -c $< -o $@

build/libkimi_prefill_v7.a: $(V7_OBJS) | build
	$(AR) rcs $@ $(V7_OBJS)

build/ref_dense_fp8.o: ../src/kernels_dense_fp8.cu $(REF_HDRS) | build
	$(NVCC) -O3 -std=c++17 -gencode arch=$(ARCH),code=$(CODE) -I../include --expt-relaxed-constexpr -Xcompiler -fPIC -c $< -o $@

build/ref_kda_mla.o: ../src/kernels_kda_mla.cu $(REF_HDRS) | build
	$(NVCC) -O3 -std=c++17 -gencode arch=$(ARCH),code=$(CODE) -I../include --expt-relaxed-constexpr -Xcompiler -fPIC -c $< -o $@

build/ref_v5_kda_mla.o: ../kernels_v5/kda_mla_v5.cu ../kernels_v5/kda_mla_v5.cuh $(REF_HDRS) | build
	$(NVCC) -O3 -std=c++17 -gencode arch=$(ARCH),code=$(CODE) -I../include -I../kernels_v5 --expt-relaxed-constexpr -Xcompiler -fPIC -c $< -o $@

build/ref_loader.o: ../src/kimi_loader.cpp $(REF_HDRS) | build
	$(CXX) $(CXXFLAGS) -ffunction-sections -fdata-sections -c $< -o $@

# Test 16 (KIMI_TURBO_PREFILL_DYNK) also dispatches the v5 routed MoE: link its reference object only in such builds.
ifneq ($(filter-out -DKIMI_TURBO_PREFILL_DYNK=0,$(filter -DKIMI_TURBO_PREFILL_DYNK -DKIMI_TURBO_PREFILL_DYNK=%,$(EXTRA_CXXFLAGS))),)
REF_CU_OBJS += build/ref_v5_moe.o
endif

build/ref_v5_moe.o: ../kernels_v5/moe_prefill_full.cu ../kernels_v5/moe_prefill_full.cuh $(REF_HDRS) $(MOE_LAYOUT_HDRS) $(FLAGS_STAMP) | build
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

# KIMI_DSA_GLOBAL_THRESHOLD=1 builds: test 24 replays the serving bridge over six simulated ranks, so the binary is
# linked by the top-level Makefile against the engine objects (with this directory's archive and switch objects).
ifeq ($(filter -DKIMI_DSA_GLOBAL_THRESHOLD=1,$(EXTRA_CXXFLAGS)),)
build/test_prefill_v7: test_prefill_v7.cu test_moe_ab.cuh dense_mxfp8_v7.cuh kda_wy_v7.cuh dsa_tc_prefill_v7.cuh flash_mla_unabsorbed_v7.cuh ../include/kimi_postwht_pack.cuh \
                       ../src/prefill_moe_dispatch.cuh ../include/kimi_prefill_dynk.cuh ../include/kimi_prefill_dynk.h \
                       dsa_threshold.h build/libkimi_prefill_v7.a $(MOE_AB_OBJS) $(REF_CU_OBJS) $(REF_CPP_OBJS) $(FLAGS_STAMP) | build
	$(NVCC) -O3 -std=c++17 -gencode arch=$(ARCH),code=$(CODE) -I. -I../include -I../kernels_v5 --expt-relaxed-constexpr \
		-Xcompiler "-Wall -Wextra" -Xlinker --gc-sections $(EXTRA_CXXFLAGS) \
		test_prefill_v7.cu build/libkimi_prefill_v7.a $(MOE_AB_OBJS) $(REF_CU_OBJS) $(REF_CPP_OBJS) $(LDFLAGS) -o $@
else
build/test_prefill_v7: FORCE
	$(MAKE) -C .. EXTRA_CXXFLAGS="$(EXTRA_CXXFLAGS)" prefill_v7/build/test_prefill_v7
endif

# The test forces KIMI_TURBO_KDA_FP16=1 itself; the other switches come from EXTRA_CXXFLAGS like every test here.
build/test_kda_fp16_ab: test_kda_fp16_ab.cu kda_wy_v7.cu kda_wy_v7.cuh kda_wy_fp16.cuh ../include/kimi_fast.h ../include/kimi_ptx.cuh \
                        $(FLAGS_STAMP) | build
	$(NVCC) -O3 -std=c++17 -gencode arch=$(ARCH),code=$(CODE) -I. -I../include --expt-relaxed-constexpr \
		-Xcompiler "-Wall -Wextra" $(EXTRA_CXXFLAGS) test_kda_fp16_ab.cu $(LDFLAGS) -o $@

# kda_wy_v7.cu once per KIMI_PREFILL_KDA_SMEM_OPT setting, each in its own namespace (test_kda_ab_inst.cu). Both
# copies and the test get every other switch of this build's EXTRA_CXXFLAGS; each copy fixes the A/B switch itself.
KDA_AB_EXTRA := $(filter-out -DKIMI_PREFILL_KDA_SMEM_OPT=%,$(EXTRA_CXXFLAGS))
KDA_AB_OBJS := build/kda_ab_off.o build/kda_ab_opt.o
build/kda_ab_off.o: KDA_AB_FLAGS := -DKIMI_KDA_AB_NS=kda_ab_off -DKIMI_PREFILL_KDA_SMEM_OPT=0
build/kda_ab_opt.o: KDA_AB_FLAGS := -DKIMI_KDA_AB_NS=kda_ab_opt -DKIMI_PREFILL_KDA_SMEM_OPT=1
$(KDA_AB_OBJS): build/kda_ab_%.o: test_kda_ab_inst.cu test_kda_ab_inst.cuh kda_wy_v7.cu kda_wy_v7.cuh kda_wy_intra_exact_opt.cuh kda_wy_fp16.cuh ../include/kimi_fast.h ../include/kimi_ptx.cuh $(FLAGS_STAMP) | build
	$(NVCC) $(NVCCFLAGS_AB) $(KDA_AB_EXTRA) $(KDA_AB_FLAGS) -c $< -o $@

build/test_kda_prefill_exact_ab: test_kda_prefill_exact_ab.cu test_kda_ab_inst.cuh $(KDA_AB_OBJS) $(FLAGS_STAMP) | build
	$(NVCC) $(NVCCFLAGS_AB) $(KDA_AB_EXTRA) test_kda_prefill_exact_ab.cu $(KDA_AB_OBJS) $(LDFLAGS) -o $@

test: build/test_prefill_v7
	./build/test_prefill_v7

clean:
	rm -rf build
