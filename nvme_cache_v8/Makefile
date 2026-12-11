# Makefile — Standalone build for kimi-fast/nvme_cache_v8/
# Builds libkimi_nvme_cache_v8.a + test_nvme_cache with zero warnings (-Wall -Wextra).

CXX      ?= g++
AR       ?= ar
CXXFLAGS := -O3 -std=c++17 -fPIC -Wall -Wextra -pthread

.PHONY: all lib test clean

all: lib test

lib: libkimi_nvme_cache_v8.a

nvme_cache.o: nvme_cache.cpp kimi_nvme_cache.h ../include/kimi_retained_memory.h ../include/kimi_prefix_images.h
	$(CXX) $(CXXFLAGS) -c $< -o $@

libkimi_nvme_cache_v8.a: nvme_cache.o
	$(AR) rcs $@ $<

test_nvme_cache: test_nvme_cache.cpp libkimi_nvme_cache_v8.a
	$(CXX) $(CXXFLAGS) test_nvme_cache.cpp libkimi_nvme_cache_v8.a -lpthread -o $@

test: test_nvme_cache
	./test_nvme_cache

clean:
	rm -f nvme_cache.o libkimi_nvme_cache_v8.a test_nvme_cache
