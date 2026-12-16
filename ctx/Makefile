# Makefile — Standalone sm_121a build for kimi-fast/ctx/
# Builds libkimi_ctx_v6.a + test_ctx_v6 with zero conflicts outside ctx/.

CUDA_HOME ?= /usr/local/cuda
NVCC      ?= $(CUDA_HOME)/bin/nvcc
CUDA_LIB  ?= $(CUDA_HOME)/lib64
AR        ?= ar

ARCH      := -gencode arch=compute_121a,code=sm_121a
NVCCFLAGS := -O3 -std=c++17 $(ARCH) -I. -I../include --expt-relaxed-constexpr \
             --ptxas-options=-v -Xcompiler -fPIC -lineinfo
LDFLAGS   := -L$(CUDA_LIB) -lcudart -lpthread -lgomp
# EXTRA_CXXFLAGS reach both kernel objects (kernel layout switches, see the top-level Makefile). The flag stamp is
# rewritten whenever the flags differ from the last build of these objects, standalone or from the top-level build.
EXTRA_CXXFLAGS ?=
FLAGS_STAMP    := extra_cxxflags.stamp
NVCCFLAGS += $(EXTRA_CXXFLAGS)

OBJS      := dsa_indexer.o tree_mla_paged.o

.PHONY: all lib test bench clean FORCE

all: lib test

lib: libkimi_ctx_v6.a

FORCE:
$(FLAGS_STAMP): FORCE
	@printf '%s\n' '$(EXTRA_CXXFLAGS)' | cmp -s - $@ || printf '%s\n' '$(EXTRA_CXXFLAGS)' > $@

libkimi_ctx_v6.a: $(OBJS)
	$(AR) rcs $@ $(OBJS)

dsa_indexer.o: dsa_indexer.cu ctx_v6_bounds.cuh kimi_ctx_v6.h ../include/kimi_fast.h ../include/kimi_turbo_tc.h ../include/kimi_ptx.cuh $(FLAGS_STAMP)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

tree_mla_paged.o: tree_mla_paged.cu ctx_v6_bounds.cuh kimi_ctx_v6.h ../include/kimi_fast.h ../include/kimi_mla_smem.cuh \
                  ../include/kimi_mla_key_tiles.cuh ../include/kimi_mla_tc.cuh ../include/kimi_turbo_tc.h ../include/kimi_ptx.cuh ../pack/kimi_shard_geometry.h $(FLAGS_STAMP)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

test: test_ctx_v6

bench: bench_ctx_v6_prune

bench_ctx_v6_prune: bench_ctx_v6_prune.cu libkimi_ctx_v6.a
	$(NVCC) $(NVCCFLAGS) -Xcompiler -fopenmp bench_ctx_v6_prune.cu libkimi_ctx_v6.a $(LDFLAGS) -o $@

test_ctx_v6: test_ctx_v6.cu libkimi_ctx_v6.a
	$(NVCC) $(NVCCFLAGS) -Xcompiler -fopenmp test_ctx_v6.cu libkimi_ctx_v6.a $(LDFLAGS) -o $@

test_ctx_v6_mla_tp5: test_ctx_v6_mla_tp5.cu libkimi_ctx_v6.a ../pack/kimi_shard_geometry.h
	$(NVCC) $(NVCCFLAGS) $< libkimi_ctx_v6.a $(LDFLAGS) -o $@

# Every variant of the MLA attention kernels and of the strided DSA scorer in one binary (compiles the kernel
# sources itself, independent of EXTRA_CXXFLAGS): bit-equality and per-launch timing at serving shapes.
test_ctx_v6_smem_ab: test_ctx_v6_smem_ab.cu dsa_indexer.cu tree_mla_paged.cu ../src/kernels_kda_mla.cu ctx_v6_bounds.cuh \
                     kimi_ctx_v6.h ../include/kimi_fast.h ../include/kimi_mla_smem.cuh ../include/kimi_mla_key_tiles.cuh
	$(NVCC) $(NVCCFLAGS) test_ctx_v6_smem_ab.cu $(LDFLAGS) -o $@

test_ctx_v6_mla_tc_ab: test_ctx_v6_mla_tc_ab.cu tree_mla_paged.cu ../src/kernels_kda_mla.cu ctx_v6_bounds.cuh \
                       kimi_ctx_v6.h ../include/kimi_fast.h ../include/kimi_mla_smem.cuh \
                       ../include/kimi_mla_key_tiles.cuh ../include/kimi_mla_tc.cuh ../include/kimi_turbo_tc.h ../include/kimi_ptx.cuh $(FLAGS_STAMP)
	$(NVCC) $(NVCCFLAGS) test_ctx_v6_mla_tc_ab.cu $(LDFLAGS) -o $@

test_ctx_v6_dsa_tc_ab: test_ctx_v6_dsa_tc_ab.cu dsa_indexer.cu ctx_v6_bounds.cuh kimi_ctx_v6.h ../include/kimi_fast.h \
                       ../include/kimi_ptx.cuh $(FLAGS_STAMP)
	$(NVCC) $(NVCCFLAGS) test_ctx_v6_dsa_tc_ab.cu $(LDFLAGS) -o $@

clean:
	rm -f $(OBJS) libkimi_ctx_v6.a test_ctx_v6 test_ctx_v6_mla_tp5 test_ctx_v6_smem_ab test_ctx_v6_mla_tc_ab test_ctx_v6_dsa_tc_ab bench_ctx_v6_prune $(FLAGS_STAMP)
