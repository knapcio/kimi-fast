#pragma once
#include <cstdint>

// Prune confident routes in --turbo prefill (lossy, opt-in).
#ifndef KIMI_TURBO_PREFILL_DYNK
#define KIMI_TURBO_PREFILL_DYNK 0
#endif
static_assert((KIMI_TURBO_PREFILL_DYNK) == 0 || (KIMI_TURBO_PREFILL_DYNK) == 1,
              "KIMI_TURBO_PREFILL_DYNK must be 0 or 1");

namespace kimi::prefill_dynk {

// Keep the final 256 known prompt positions at full width, including across chunk boundaries.
constexpr uint32_t eligible_rows(bool turbo, uint32_t rows, uint32_t remaining) {
    if (!(KIMI_TURBO_PREFILL_DYNK) || !turbo || remaining <= 256u) return 0u;
    return rows < remaining - 256u ? rows : remaining - 256u;
}

constexpr uint32_t sequence_rows(bool is_prefill, uint32_t rows, uint32_t pos, uint32_t prompt_len) {
    return eligible_rows(is_prefill, rows, prompt_len > pos ? prompt_len - pos : 0u);
}

// Only complete checkpoints within this prefix can be shared across prompt lengths.
// Unrestricted sequences may also publish decode checkpoints.
constexpr uint32_t cache_limit(bool turbo, uint32_t prompt_len) {
    return (KIMI_TURBO_PREFILL_DYNK && turbo) ? eligible_rows(true, prompt_len, prompt_len) : UINT32_MAX;
}

#ifdef __CUDACC__
__host__ __device__
#endif
constexpr uint32_t keep_count(float mass4, float mass8, float total) {
    const float threshold = 0.875f * total;
    if (total <= 0.0f) return 16u;
    if (mass4 >= threshold) return 4u;
    if (mass8 >= threshold) return 8u;
    return 16u;
}

constexpr bool eligible_layer(uint32_t layer) { return layer >= 9u && layer <= 84u; }

}  // namespace kimi::prefill_dynk
