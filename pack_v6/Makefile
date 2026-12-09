# Makefile for kimi-fast/pack_v6/ — Strictly self-contained (zero edits outside pack_v6/)
CUDA_HOME ?= /usr/local/cuda
NVCC      ?= $(CUDA_HOME)/bin/nvcc
CXX       ?= g++
CUDA_INC  ?= $(CUDA_HOME)/include
CUDA_LIB  ?= $(CUDA_HOME)/lib64
ARCH      ?= -gencode arch=compute_121a,code=sm_121a

CXXFLAGS  := -O3 -std=c++17 -pthread -fPIC -Wall -Wextra -I$(CUDA_INC) -I.
NVFLAGS   := -O3 -std=c++17 $(ARCH) -Xcompiler "-pthread -fPIC -Wall" -I.
LDFLAGS   := -L$(CUDA_LIB) -lcudart -lcuda -lpthread

all: libkimi_pack_v6.a kimi_pack_v6 kimi_pack_compact test_pack_v6

PACK_HDRS := kimi_pack_v6.h ../include/kimi_moe_compact_scales.h

kimi_packer_v6.o: kimi_packer_v6.cpp $(PACK_HDRS)
	$(CXX) $(CXXFLAGS) -fPIC -c $< -o $@

kimi_fast_load_v6.o: kimi_fast_load_v6.cpp $(PACK_HDRS)
	$(CXX) $(CXXFLAGS) -fPIC -c $< -o $@

kimi_pack_compact.o: kimi_pack_compact.cpp $(PACK_HDRS)
	$(CXX) $(CXXFLAGS) -fPIC -c $< -o $@

libkimi_pack_v6.a: kimi_packer_v6.o kimi_fast_load_v6.o kimi_pack_compact.o
	ar rcs $@ $^

kimi_pack_v6: kimi_pack_v6_main.cpp libkimi_pack_v6.a $(PACK_HDRS)
	$(CXX) $(CXXFLAGS) $< libkimi_pack_v6.a -o $@ $(LDFLAGS)

kimi_pack_compact: kimi_pack_compact_main.cpp libkimi_pack_v6.a $(PACK_HDRS)
	$(CXX) $(CXXFLAGS) $< libkimi_pack_v6.a -o $@ $(LDFLAGS)

test_pack_v6: test_pack_v6.cu libkimi_pack_v6.a $(PACK_HDRS)
	$(NVCC) $(NVFLAGS) $< libkimi_pack_v6.a -o $@ $(LDFLAGS)

clean:
	rm -f *.o libkimi_pack_v6.a kimi_pack_v6 kimi_pack_compact test_pack_v6

.PHONY: all clean
