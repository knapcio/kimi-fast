#pragma once
#include <cstdint>

#ifndef KIMI_B18_SLAB
#define KIMI_B18_SLAB 0
#endif
#if KIMI_B18_SLAB && KIMI_B18_SLAB != 1
#error "KIMI_B18_SLAB must be 0 or 1"
#endif

namespace kimi::slab18 {
constexpr uint32_t half_cols = 1792u;
constexpr uint32_t blocks = half_cols / 128u;
constexpr uint32_t vote = 1u << 30;

#ifdef __CUDACC__
__host__ __device__
#endif
constexpr uint32_t task(uint32_t local, uint32_t phase) {
    return local + (local / blocks + phase) * blocks;
}

// In both staging arrays pack [2][rows][1792]. The final RMSNorm still
// walks the 3584 columns in the original order, including its FMA chains.
#ifdef __CUDACC__
__host__ __device__
#endif
constexpr uint32_t index(uint32_t rows, uint32_t row, uint32_t col) {
    return ((col / half_cols) * rows + row) * half_cols + col % half_cols;
}
}
