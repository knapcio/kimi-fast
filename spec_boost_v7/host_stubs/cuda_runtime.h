// Host-only stand-in for <cuda_runtime.h>, used ONLY by the CPU unit-test target
// (make -C spec_boost_v7 test_wave_l2_host HOST_STUBS=1) on machines without a CUDA toolkit.
// It declares the opaque handle types that the public headers mention; it provides no runtime.
#pragma once
#include <stddef.h>
#include <stdint.h>
typedef struct CUstream_st* cudaStream_t;
typedef struct CUevent_st* cudaEvent_t;
typedef struct CUgraph_st* cudaGraph_t;
typedef struct CUgraphExec_st* cudaGraphExec_t;
typedef int cudaError_t;
