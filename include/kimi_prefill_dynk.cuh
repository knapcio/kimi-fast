#pragma once
#include "kimi_prefill_dynk.h"

#if KIMI_TURBO_PREFILL_DYNK
#include "kimi_kernels.cuh"
#include <cuda_runtime.h>

namespace kimi::prefill_dynk {

static_assert(KIMI_TOP_K == 16u, "one half warp per token");

// All arithmetic is round-to-nearest-even FP32. Sum in original slot order with butterfly
// distances 8, 4, 2, 1, zeroing excluded slots. Compare against the rounded 7/8 total.
// When the mass changes, round the division before multiplying by the original total.
static __device__ __forceinline__ float row_sum(uint32_t mask, float v) {
#pragma unroll
    for (int d = 8; d; d >>= 1) v = __fadd_rn(v, __shfl_down_sync(mask, v, d, 16));
    return __shfl_sync(mask, v, 0, 16);
}

// Prefill tokens have unit path probability. Rank the merged, unbiased gate contributions,
// leaving surviving picks in their original slots. Grouping omits every sentinel from its tiles.
static __global__ void filter_routes(uint32_t* ids, float* gates, uint32_t rows) {
    const uint32_t p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p / 16u >= rows) return;
    const uint32_t slot = threadIdx.x & 15u;
    const uint32_t mask = (threadIdx.x & 16u) ? 0xffff0000u : 0xffffu;
    const uint32_t id = ids[p];
    const float g = gates[p];
    if (!__all_sync(mask, id < KIMI_EXPERTS && isfinite(g) && g >= 0.0f)) return;
    uint32_t rank = 0u;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const float other = __shfl_sync(mask, g, i, 16);
        const uint32_t other_id = __shfl_sync(mask, id, i, 16);
        rank += other > g || (other == g && (other_id < id || (other_id == id && uint32_t(i) < slot)));
    }
    const float total = row_sum(mask, g);
    if (!(total > 0.0f) || !isfinite(total)) return;
    const float mass4 = row_sum(mask, rank < 4u ? g : 0.0f);
    const float mass8 = row_sum(mask, rank < 8u ? g : 0.0f);
    const uint32_t k = keep_count(mass4, mass8, total);
    if (k == 16u) return;
    if (rank < k) {
        const float kept = k == 4u ? mass4 : mass8;
        gates[p] = kept == total ? g : __fmul_rn(__fdiv_rn(g, kept), total);
    } else {
        ids[p] = UINT32_MAX;
        gates[p] = 0.0f;
    }
}

static inline bool filter(uint32_t* ids, float* gates, uint32_t rows, uint32_t layer, cudaStream_t stream) {
    if (!rows || !eligible_layer(layer)) return true;
    filter_routes<<<(rows + 7u) / 8u, 128, 0, stream>>>(ids, gates, rows);
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace kimi::prefill_dynk
#endif
