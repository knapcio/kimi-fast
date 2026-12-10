#pragma once
#include "kimi_dspark_shortlist.h"
#include <algorithm>
#include <array>
#include <limits>
#include <random>

namespace shortlist_test {
using namespace kimi::shortlist;
constexpr uint32_t kRanks = 6;
using List = std::array<Entry, kCount>;
using Lists = std::array<List, kRanks>;

// Each token belongs to one shard. Include ties within and across shards,
// signed zeros, infinities, and rows left partly or entirely empty by NaN filtering.
inline Lists inputs(uint32_t seed, unsigned pattern) {
    std::mt19937 rng(seed);
    Lists lists;
    for (unsigned rk = 0; rk < kRanks; rk++) {
        const unsigned offset = rk < 4 ? rk * 27312 : 4 * 27312 + (rk - 4) * 27296;
        for (unsigned i = 0; i < kCount; i++) {
            // An odd multiplier permutes the low 14 bits, so every valid id is unique.
            unsigned id = offset + ((i * 383 + seed) & 16383u);
            float score = float(int(rng() % 129u) - 64);
            switch (pattern) {
            case 1: score = (id & 1u) ? -0.0f : 0.0f; break;
            case 2: score = rk == seed % kRanks ? std::numeric_limits<float>::infinity() : -4.0f; break;
            case 3:
            case 4:
            case 5: {
                const unsigned valid = pattern == 3 ? 7 : (pattern == 5 && rk == 0 ? 255 : 0);
                if (i >= valid) {
                    id = UINT32_MAX;
                    score = kSpent;
                }
                break;
            }
            case 6:
                if (i >= 42) score = kSpent;
                break;
            default: break;
            }
            lists[rk][i] = {id, score};
        }
        std::sort(lists[rk].begin(), lists[rk].end(), precedes);
    }
    return lists;
}
}  // namespace shortlist_test
