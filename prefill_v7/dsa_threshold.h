#pragma once
#include <cfloat>
#include <cstdint>
#include <limits>

// Use disjoint 256-key seed groups to certify the global top-2048 pruning floor.
#ifndef KIMI_DSA_GLOBAL_THRESHOLD
#define KIMI_DSA_GLOBAL_THRESHOLD 1
#endif
// Compare globally merged positions with the local-floor selector during serving.
#ifndef KIMI_DSA_GLOBAL_THRESHOLD_CHECK
#define KIMI_DSA_GLOBAL_THRESHOLD_CHECK 0
#endif
static_assert(KIMI_DSA_GLOBAL_THRESHOLD == 0 || KIMI_DSA_GLOBAL_THRESHOLD == 1);
static_assert(KIMI_DSA_GLOBAL_THRESHOLD_CHECK == 0 ||
              (KIMI_DSA_GLOBAL_THRESHOLD_CHECK == 1 && KIMI_DSA_GLOBAL_THRESHOLD == 1));

namespace kimi_v7 {
// Normalize once, before seed ranking, subpage maxima and threshold comparisons.
// An overflowed certificate says nothing about the finite scores on that page.
#ifdef __CUDACC__
__host__ __device__
#endif
inline float dsa_pruning_bound(float bound) {
    return bound >= -FLT_MAX && bound <= FLT_MAX ? bound : std::numeric_limits<float>::infinity();
}
}  // namespace kimi_v7

#if KIMI_DSA_GLOBAL_THRESHOLD
namespace kimi_v7 {
constexpr uint8_t dsa_threshold_bit = 2;
constexpr uint8_t dsa_check_bit = 4;
constexpr uint8_t dsa_threshold_vote = dsa_threshold_bit | (KIMI_DSA_GLOBAL_THRESHOLD_CHECK ? dsa_check_bit : 0);
constexpr unsigned dsa_sample_count = 8;
constexpr unsigned dsa_group_size = 256;
constexpr unsigned dsa_threshold_ranks = 6;

// Equal scores can still win on logical position, so include the entire tie.
#ifdef __CUDACC__
__host__ __device__
#endif
inline unsigned dsa_prefix_width(const float* sorted, float floor) {
    unsigned lo = 0, hi = dsa_sample_count * dsa_group_size;
    while (lo < hi) {
        unsigned mid = (lo + hi) / 2;
        if (sorted[mid] >= floor) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

// Each endpoint in a sorted row certifies a distinct group of 256 keys at or above
// its score. The eighth largest endpoint therefore certifies 2048 keys. Padded
// endpoints have score -FLT_MAX, so a short causal seed row cannot inflate the count.
#ifdef __CUDACC__
__host__ __device__
#endif
inline float dsa_seed_floor(const float* first_row, unsigned rank_stride) {
    unsigned consumed[dsa_threshold_ranks]{};
    float floor = -FLT_MAX;
    for (unsigned group = 0; group < dsa_sample_count; ++group) {
        floor = -FLT_MAX;
        unsigned best = 0;
        for (unsigned r = 0; r < dsa_threshold_ranks; ++r) {
            float s = first_row[r * rank_stride + consumed[r]];
            if (s > floor) {
                floor = s;
                best = r;
            }
        }
        ++consumed[best];
    }
    return floor;
}
}  // namespace kimi_v7
#endif
