# Standalone Makefile for dspark_tree (Blackwell GB10 sm_121a)
CUDA_HOME ?= /usr/local/cuda
NVCC      ?= $(CUDA_HOME)/bin/nvcc
CXX       ?= g++
ARCH      ?= compute_121a
CODE      ?= sm_121a
NVCCFLAGS := -O3 -std=c++17 -gencode arch=$(ARCH),code=$(CODE) -I. -I../include \
             --expt-relaxed-constexpr --ptxas-options=-v -Xcompiler -fPIC -lineinfo
CXXFLAGS  := -O3 -std=c++17 -I. -I../include -I$(CUDA_HOME)/include -fPIC -Wall -Wextra -fopenmp
LDFLAGS   := -L$(CUDA_HOME)/lib64 -lcudart -lpthread -lgomp

OBJS := dspark_kernels.o dspark_tree_builder.o

.PHONY: all clean test

all: libdspark_tree.a test_dspark_tree

dspark_kernels.o: dspark_kernels.cu dspark_kernels.cuh kimi_dspark_tree.h ../include/kimi_fast.h ../include/kimi_ptx.cuh
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

dspark_tree_builder.o: dspark_tree_builder.cpp kimi_dspark_tree.h dspark_kernels.cuh ../include/kimi_fast.h ../include/kimi_loader.h
	$(CXX) $(CXXFLAGS) -c $< -o $@

libdspark_tree.a: $(OBJS)
	ar rcs $@ $(OBJS)

test_dspark_tree: test_dspark_tree.cu $(OBJS) kimi_dspark_tree.h dspark_kernels.cuh
	$(NVCC) $(NVCCFLAGS) -Xcompiler -fopenmp test_dspark_tree.cu $(OBJS) $(LDFLAGS) -o $@

test: test_dspark_tree
	./test_dspark_tree

clean:
	rm -f $(OBJS) libdspark_tree.a test_dspark_tree
