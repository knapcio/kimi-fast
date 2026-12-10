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
#   KIMI_PREFILL_DOWN_LOCAL_AGG=1  post-WHT BM=80 MoE Down aggregates Q14.17 per-CTA into private non-atomic shard
#                                  buffers (zero global red.add atomics) with a 512 B SMEM touched-token bitmap and a
#                                  coalesced shard-reduce (+ fused WHT); byte-identical to 0; default 0
# All three are byte-identical to 0 (moe_prefill_v7.cu). test_prefill_v7 tests 12-14/25 build every setting themselves.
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
build/moe_prefill_v7.o build/test_prefill_v7: moe_down_plan.h moe_prewht_mma.cuh

build/kda_wy_v7.o: kda_wy_intra_exact_opt.cuh

build/%.o: %.cu %.cuh ../include/kimi_fast.h ../include/kimi_ptx.cuh ../include/kimi_kernels.cuh ../include/kimi_turbo.cuh ../include/kimi_z2b_hooks.cuh $(MOE_LAYOUT_HDRS) $(FLAGS_STAMP) | build
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

build/kda_wy_v7.o: kda_wy_fp16.cuh

# moe_prefill_v7.cu once per switch setting, each in its own namespace (test_moe_ab.cu), for tests 12-14/25.
MOE_AB_OBJS := build/moe_ab_off.o build/moe_ab_reuse.o build/moe_ab_rowt.o build/moe_ab_both.o build/moe_ab_lagg.o
build/moe_ab_off.o:   AB_FLAGS := -DKIMI_MOE_AB_NS=moe_ab_off   -DKIMI_PREFILL_TILE_REUSE=0 -DKIMI_PREFILL_DOWN_TRANSPOSED=0 -DKIMI_PREFILL_DOWN_LOCAL_AGG=0
build/moe_ab_reuse.o: AB_FLAGS := -DKIMI_MOE_AB_NS=moe_ab_reuse -DKIMI_PREFILL_TILE_REUSE=1 -DKIMI_PREFILL_DOWN_TRANSPOSED=0 -DKIMI_PREFILL_DOWN_LOCAL_AGG=0
build/moe_ab_rowt.o:  AB_FLAGS := -DKIMI_MOE_AB_NS=moe_ab_rowt  -DKIMI_PREFILL_TILE_REUSE=0 -DKIMI_PREFILL_DOWN_TRANSPOSED=1 -DKIMI_PREFILL_DOWN_LOCAL_AGG=0
build/moe_ab_both.o:  AB_FLAGS := -DKIMI_MOE_AB_NS=moe_ab_both  -DKIMI_PREFILL_TILE_REUSE=1 -DKIMI_PREFILL_DOWN_TRANSPOSED=1 -DKIMI_PREFILL_DOWN_LOCAL_AGG=0
build/moe_ab_lagg.o:  AB_FLAGS := -DKIMI_MOE_AB_NS=moe_ab_lagg  -DKIMI_PREFILL_TILE_REUSE=0 -DKIMI_PREFILL_DOWN_TRANSPOSED=0 -DKIMI_PREFILL_DOWN_LOCAL_AGG=1
$(MOE_AB_OBJS): build/moe_ab_%.o: test_moe_ab.cu test_moe_ab.cuh moe_prefill_v7.cu moe_prefill_v7.cuh moe_down_plan.h moe_prewht_mma.cuh ../include/kimi_fast.h ../include/kimi_ptx.cuh $(MOE_LAYOUT_HDRS) | build
	$(NVCC) $(NVCCFLAGS_AB) $(AB_FLAGS) -c $< -o $@

# Standalone A/B of KIMI_PREFILL_DOWN_LOCAL_AGG (its two moe_prefill_v7 copies pin their switches; the test program
# gets this build's EXTRA_CXXFLAGS); ../Makefile test-unit-build builds it when the switch is on.
build/test_down_local_agg_ab: test_down_local_agg_ab.cu test_moe_ab.cuh moe_prefill_v7.cuh build/moe_ab_rowt.o build/moe_ab_lagg.o $(FLAGS_STAMP) | build
	$(NVCC) -O3 -std=c++17 -gencode arch=$(ARCH),code=$(CODE) -I. -I../include -I../kernels_v5 --expt-relaxed-constexpr \
		-Xcompiler "-Wall -Wextra" $(EXTRA_CXXFLAGS) test_down_local_agg_ab.cu build/moe_ab_rowt.o build/moe_ab_lagg.o $(LDFLAGS) -o $@

build/dsa_tc_prefill_v7.o: ../sched_v7/sched_page.h

build/libkimi_prefill_v7.a: $(V7_OBJS) | build
	$(AR) rcs $@ $(V7_OBJS)

build/ref_dense_fp8.o: ../src/kernels_dense_fp8.cu $(REF_HDRS) | build
	$(NVCC) -O3 -std=c++17 -gencode arch=$(ARCH),code=$(CODE) -I../include --expt-relaxed-constexpr -Xcompiler -fPIC $(EXTRA_CXXFLAGS) -c $< -o $@

build/ref_kda_mla.o: ../src/kernels_kda_mla.cu $(REF_HDRS) | build
	$(NVCC) -O3 -std=c++17 -gencode arch=$(ARCH),code=$(CODE) -I../include --expt-relaxed-constexpr -Xcompiler -fPIC $(EXTRA_CXXFLAGS) -c $< -o $@

build/ref_v5_kda_mla.o: ../kernels_v5/kda_mla_v5.cu ../kernels_v5/kda_mla_v5.cuh $(REF_HDRS) | build
	$(NVCC) -O3 -std=c++17 -gencode arch=$(ARCH),code=$(CODE) -I../include -I../kernels_v5 --expt-relaxed-constexpr -Xcompiler -fPIC $(EXTRA_CXXFLAGS) -c $< -o $@

build/ref_loader.o: ../src/kimi_loader.cpp $(REF_HDRS) | build
	$(CXX) $(CXXFLAGS) $(EXTRA_CXXFLAGS) -ffunction-sections -fdata-sections -c $< -o $@

# Switch-specific test objects of build/test_prefill_v7 (only when EXTRA_CXXFLAGS turns the switch on, so the
# default test binary is unchanged). $(call kimi_switch_on,NAME): see ../Makefile.
kimi_empty :=
kimi_space := $(kimi_empty) $(kimi_empty)
kimi_flag_words = $(subst -U$(kimi_space),-U,$(subst -D$(kimi_space),-D,$(strip $(EXTRA_CXXFLAGS))))
kimi_switch_on = $(if $(filter -D$(1) -D$(1)=1,$(lastword $(filter -D$(1) -D$(1)=% -U$(1),$(kimi_flag_words)))),1)
MESH_TEST_OBJS :=
MESH_TEST_LIBS :=
MESH_TEST_DEPS :=
# KIMI_PREFILL_DOWN_OWNER_ROWS: test 17 runs the bridge-level owner Down (test_down_owner.cu) on a single-GPU mesh.
ifeq ($(call kimi_switch_on,KIMI_PREFILL_DOWN_OWNER_ROWS),1)
MESH_TEST_OBJS += build/test_down_owner.o
MESH_TEST_DEPS += down_owner_rows.cuh ../src/prefill_down_owner.h
NEED_MESH := 1
endif
# KIMI_PREFILL_DOWN_TWO_PASS: test 18 runs the production ReduceScatter overlap (../src/moe_rs_overlap.cuh) on a mesh.
ifeq ($(call kimi_switch_on,KIMI_PREFILL_DOWN_TWO_PASS),1)
MESH_TEST_OBJS += build/ref_extra_dspark.o
MESH_TEST_DEPS += ../src/moe_rs_overlap.cuh
NEED_MESH := 1
endif
# KIMI_DSA_PERSIST_BOUNDS: test 20 scores paged keys (dsa_pack_shard.cuh); with the opt-in KIMI_DSA_ADAPTIVE_STAGE2 it
# also runs the production bridge's adaptive stage-2 DSA gather on a single-GPU mesh.
ifeq ($(call kimi_switch_on,KIMI_DSA_PERSIST_BOUNDS),1)
MESH_TEST_DEPS += dsa_pack_shard.cuh
endif
ifeq ($(call kimi_switch_on,KIMI_DSA_ADAPTIVE_STAGE2),1)
MESH_TEST_DEPS += ../src/kimi_prefill_v7_bridge.h
NEED_BRIDGE := 1
NEED_MESH := 1
endif
# KIMI_PREFILL_KDA_L2: test 21 runs whole layers through the production bridge, so the test also links the engine:
# ENGINE_TEST_LINK, passed by ../Makefile test-unit-build (an archive of libkimi_fast's objects, then its libraries;
# the reference objects above come first, so the archive only supplies what they leave undefined).
ifeq ($(call kimi_switch_on,KIMI_PREFILL_KDA_L2),1)
MESH_TEST_DEPS += ../src/kimi_prefill_v7_bridge.h $(firstword $(ENGINE_TEST_LINK))
NEED_ENGINE := 1
NEED_MESH := 1
endif
# KIMI_PACKED_PREFILL: test 22 (test_packed_prefill.cuh) runs packed and serial prefills through the engine bridge.
ifeq ($(call kimi_switch_on,KIMI_PACKED_PREFILL),1)
MESH_TEST_DEPS += test_packed_prefill.cuh ../src/kimi_prefill_v7_bridge.h $(firstword $(ENGINE_TEST_LINK))
NEED_ENGINE := 1
NEED_MESH := 1
endif
# KIMI_DSA_GLOBAL_THRESHOLD: test 24 replays the serving bridge's DSA stage one over six simulated ranks, so the test
# links the engine like test 21 (ENGINE_TEST_LINK).
ifeq ($(call kimi_switch_on,KIMI_DSA_GLOBAL_THRESHOLD),1)
MESH_TEST_DEPS += dsa_threshold.h ../src/kimi_prefill_v7_bridge.h $(firstword $(ENGINE_TEST_LINK))
NEED_ENGINE := 1
NEED_MESH := 1
endif
# One copy of the production bridge: test_down_owner.o includes it (with the replica TU) when that switch is on,
# otherwise the engine archive provides it, otherwise build/test_bridge.o.
ifeq ($(NEED_BRIDGE)|$(NEED_ENGINE)|$(call kimi_switch_on,KIMI_PREFILL_DOWN_OWNER_ROWS),1||)
MESH_TEST_OBJS += build/test_bridge.o
endif
ifeq ($(NEED_ENGINE),1)
MESH_TEST_LIBS += $(ENGINE_TEST_LINK)
endif
ifeq ($(NEED_MESH),1)
MESH_TEST_OBJS += build/ref_attnres_router.o
MESH_TEST_LIBS += ../comm_v5/build/libkimi_comm_v5.a -libverbs
MESH_TEST_DEPS += ../comm_v5/build/libkimi_comm_v5.a
-include $(MESH_TEST_OBJS:.o=.d)

../comm_v5/build/libkimi_comm_v5.a: FORCE
	$(MAKE) -C ../comm_v5 CUDA_HOME="$(CUDA_HOME)" NVCC="$(NVCC)" EXTRA_CXXFLAGS="$(EXTRA_CXXFLAGS)" build/libkimi_comm_v5.a

# These two compile engine translation units (../src), which the engine build compiles without -Wextra.
ENGINE_TU_FLAGS := -Xcompiler=-ffunction-sections,-fdata-sections,-Wno-unused-parameter
build/test_down_owner.o: test_down_owner.cu $(FLAGS_STAMP) | build
	$(NVCC) $(NVCCFLAGS) $(ENGINE_TU_FLAGS) -MMD -MF $(@:.o=.d) -MT $@ -c $< -o $@

build/test_bridge.o: ../src/kimi_prefill_v7_bridge.cu $(FLAGS_STAMP) | build
	$(NVCC) $(NVCCFLAGS) $(ENGINE_TU_FLAGS) -MMD -MF $(@:.o=.d) -MT $@ -c $< -o $@

build/ref_attnres_router.o build/ref_extra_dspark.o: build/ref_%.o: ../src/kernels_%.cu $(REF_HDRS) $(FLAGS_STAMP) | build
	$(NVCC) $(NVCCFLAGS) -MMD -MF $(@:.o=.d) -MT $@ -c $< -o $@
endif

# Test 16 (KIMI_TURBO_PREFILL_DYNK) also dispatches the v5 routed MoE: link its reference object only in such builds.
ifneq ($(filter-out -DKIMI_TURBO_PREFILL_DYNK=0,$(filter -DKIMI_TURBO_PREFILL_DYNK -DKIMI_TURBO_PREFILL_DYNK=%,$(EXTRA_CXXFLAGS))),)
REF_CU_OBJS += build/ref_v5_moe.o
endif

build/ref_v5_moe.o: ../kernels_v5/moe_prefill_full.cu ../kernels_v5/moe_prefill_full.cuh $(REF_HDRS) $(MOE_LAYOUT_HDRS) $(FLAGS_STAMP) | build
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

build/test_prefill_v7: test_prefill_v7.cu test_moe_ab.cuh dense_mxfp8_v7.cuh kda_wy_v7.cuh dsa_tc_prefill_v7.cuh flash_mla_unabsorbed_v7.cuh ../include/kimi_postwht_pack.cuh \
                       ../src/prefill_moe_dispatch.cuh ../include/kimi_prefill_dynk.cuh ../include/kimi_prefill_dynk.h dsa_threshold.h \
                       build/libkimi_prefill_v7.a $(MOE_AB_OBJS) $(REF_CU_OBJS) $(REF_CPP_OBJS) $(MESH_TEST_OBJS) $(MESH_TEST_DEPS) $(FLAGS_STAMP) | build
	@if [ "$(NEED_ENGINE)" = "1" ] && [ -z "$(strip $(ENGINE_TEST_LINK))" ]; then \
		echo "test_prefill_v7 with KIMI_PREFILL_KDA_L2=1, KIMI_PACKED_PREFILL=1 or KIMI_DSA_GLOBAL_THRESHOLD=1 links the engine: make 'EXTRA_CXXFLAGS=...' test-unit-build at the top level" >&2; \
		exit 1; \
	fi
	$(NVCC) -O3 -std=c++17 -gencode arch=$(ARCH),code=$(CODE) -I. -I../include -I../kernels_v5 --expt-relaxed-constexpr \
		-Xcompiler "-Wall -Wextra" -Xlinker --gc-sections $(EXTRA_CXXFLAGS) \
		test_prefill_v7.cu $(MESH_TEST_OBJS) build/libkimi_prefill_v7.a $(MOE_AB_OBJS) $(REF_CU_OBJS) $(REF_CPP_OBJS) $(MESH_TEST_LIBS) $(LDFLAGS) -o $@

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
	./build/test_prefill_v7 $(if $(MODEL_DIR),"$(MODEL_DIR)")
ifeq ($(call kimi_switch_on,KIMI_PREFILL_SUPERCHUNK),1)
	./build/test_prefill_v7 "$(or $(MODEL_DIR),/path/to/models/Kimi-K3.1-Pro-exlr8-k1p5)" 19
endif

clean:
	rm -rf build
