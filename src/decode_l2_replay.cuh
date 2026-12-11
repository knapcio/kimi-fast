#pragma once
#include "decode_l2_prefetch.h"
#include "../comm_v5/comm_ptx_v5.cuh"

namespace kimi::decode_l2 {

// A demand load from every sector of a disjoint allocation larger than GB10 L2.
static __global__ void flush_cache(uint32_t* arena) {
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t sum = 0;
    for (uint32_t i = tid; i < cold_bytes / sizeof(uint32_t); i += blockDim.x * gridDim.x) {
        uint32_t value;
        asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(value) : "l"(arena + i));
        sum += value;
    }
    arena[tid] = sum;
}

// Model a bounded collective wait on one GPU with the serving CTA size and polling warp.
template<unsigned PollEvery = 1u>
static __global__ void idle_window(Range target, uint32_t wait_ns) {
    __shared__ uint32_t done;
    if (threadIdx.x == 0) kimi_comm_v5::PollFlag(done).store(0u, cuda::std::memory_order_relaxed);
    __syncthreads();
    if (threadIdx.x == 0) {
        const uint64_t start = kimi_comm_v5::globaltimer_ns();
        while (kimi_comm_v5::globaltimer_ns() - start < wait_ns) __nanosleep(64);
        kimi_comm_v5::PollFlag(done).store(1u, cuda::std::memory_order_relaxed);
    } else {
        kimi_comm_v5::prefetch_wait_slice<PollEvery>(static_cast<const uint8_t*>(target.ptr), target.bytes, &done);
    }
    __syncthreads();
}

}  // namespace kimi::decode_l2
