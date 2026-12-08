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

OBJS := sam_grace.o dspark_online_ttt.o

.PHONY: all clean test

all: libkimi_spec_boost_v7.a test_spec_boost_v7

sam_grace.o: sam_grace.cpp sam_grace.hpp kimi_spec_boost_v7.h ../include/kimi_fast.h ../dspark_tree/kimi_dspark_tree.h
	$(CXX) $(CXXFLAGS) -c $< -o $@

dspark_online_ttt.o: dspark_online_ttt.cu dspark_online_ttt.cuh kimi_spec_boost_v7.h ../include/kimi_fast.h ../dspark_tree/kimi_dspark_tree.h
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

libkimi_spec_boost_v7.a: $(OBJS)
	ar rcs $@ $(OBJS)

test_spec_boost_v7: test_spec_boost_v7.cu libkimi_spec_boost_v7.a kimi_spec_boost_v7.h sam_grace.hpp dspark_online_ttt.cuh
	$(NVCC) $(NVCCFLAGS) test_spec_boost_v7.cu libkimi_spec_boost_v7.a $(LDFLAGS) -o $@

test_wide_copy: test_wide_copy.cpp copy_index.hpp sam_grace.o
	$(CXX) $(CXXFLAGS) test_wide_copy.cpp sam_grace.o -o $@

test: test_wide_copy test_spec_boost_v7
	./test_wide_copy
	./test_spec_boost_v7

clean:
	rm -f $(OBJS) libkimi_spec_boost_v7.a test_spec_boost_v7 test_wide_copy
