// Exercise the real bitmap setup with a host stub for CUDA's per-thread last error.
#include <cuda_runtime.h>
#include <cassert>
#include <cstdlib>
#include <cstring>

enum { cudaSuccess, cudaErrorMemoryAllocation, cudaErrorInvalidValue };
static cudaError_t malloc_result, memset_result, sync_result, last_error;
static unsigned clears;
static cudaError_t cudaGetLastError() {
    const auto err = last_error;
    last_error = cudaSuccess;
    ++clears;
    return err;
}
static cudaError_t cudaMalloc(void** p, size_t bytes) {
    if (malloc_result != cudaSuccess) return last_error = malloc_result;
    *p = std::malloc(bytes);
    assert(*p);
    return cudaSuccess;
}
static cudaError_t cudaMemsetAsync(void* p, int value, size_t bytes, cudaStream_t) {
    if (memset_result != cudaSuccess) return last_error = memset_result;
    std::memset(p, value, bytes);
    return cudaSuccess;
}
static cudaError_t cudaStreamSynchronize(cudaStream_t) {
    if (sync_result != cudaSuccess) return last_error = sync_result;
    return cudaSuccess;
}
static void cudaFree(void* p) { std::free(p); }

#include "uu_bitmap.h"

int main() {
    using namespace kimi::ubm;
    State state;
    auto alloc = [&] { return state.alloc(6, 8, 4, 1, 16, 16, nullptr); };
    malloc_result = cudaErrorMemoryAllocation;
    assert(alloc() == AllocResult::unavailable && !state.ready(6));
    assert(clears == 1 && cudaGetLastError() == cudaSuccess);

    malloc_result = cudaErrorInvalidValue;
    assert(alloc() == AllocResult::error && !state.ready(6));
    assert(cudaGetLastError() == cudaErrorInvalidValue);

    malloc_result = cudaSuccess;
    memset_result = cudaErrorMemoryAllocation;
    assert(alloc() == AllocResult::error && !state.ready(6));
    assert(cudaGetLastError() == cudaErrorMemoryAllocation);
    memset_result = cudaSuccess;
    sync_result = cudaErrorInvalidValue;
    assert(alloc() == AllocResult::error && !state.ready(6));
    assert(cudaGetLastError() == cudaErrorInvalidValue);

    sync_result = cudaSuccess;
    assert(alloc() == AllocResult::ready && state.ready(6));
    state.release();
}
