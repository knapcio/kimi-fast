#include "dsa_threshold.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <functional>
#include <random>
#include <utility>
#include <vector>

// One query from the first slab of an 8192 -> 12288 pass. The outlier
// overflows a zero-weight head. Another head assigns its neighbors score 2.
static bool test_overflow_page() {
    using kimi_v7::dsa_pruning_bound;
    constexpr unsigned page_size = 256, keep = 2048, length = 12288, query = 8192 + 63;
    constexpr float big = 0x1p80f;
    const float overflow = big * big;
    const float page_bound = 2.0f + 0.0f * overflow;
    if (!std::isnan(page_bound)) return false;
    for (float v : {page_bound, INFINITY, -INFINITY})
        if (dsa_pruning_bound(v) != INFINITY) return false;
    for (float v : {-FLT_MAX, -1.0f, 0.0f, 1.0f, FLT_MAX})
        if (dsa_pruning_bound(v) != v) return false;

    // Page 27 is eligible for the seed. Page 32 is only partially causal and
    // must pass the survivor filter even with sixteen earlier seed pages.
    for (unsigned hot : {27u, 32u}) {
        auto topk = [&](bool prune, bool sharded) {
            std::vector<std::pair<float, unsigned>> row;
            for (unsigned pos = 0; pos <= query && pos < length; ++pos) {
                unsigned page = pos / page_size;
                if (sharded && page % 6 == 5) continue;
                float bound = page == hot ? page_bound : 1.0f;
                if (prune && !(dsa_pruning_bound(bound) >= 1.0f)) continue;
                float key = pos == hot * page_size ? big : 0.0f;
                float score = std::fma(0.0f, big * key, page == hot && key == 0 ? 2.0f : 1.0f);
                if (std::isfinite(score)) row.emplace_back(-score, pos);
            }
            std::partial_sort(row.begin(), row.begin() + keep, row.end());
            row.resize(keep);
            return row;
        };
        for (bool sharded : {false, true}) {
            auto exact = topk(false, sharded);
            if (exact.front().second != hot * page_size + 1 || topk(true, sharded) != exact) return false;
        }
    }
    return true;
}

int main() {
    if (!test_overflow_page()) {
        std::fputs("FAIL: overflow page lost finite winners\n", stderr);
        return 1;
    }
    std::puts("PASS: non-finite page bounds retain the exhaustive top-2048");
    using namespace kimi_v7;
    constexpr unsigned k = dsa_group_size * dsa_sample_count;
    std::mt19937 rng(957);
    // Non-unit row stride catches sampling the next query as the next rank.
    constexpr unsigned stride = 3 * dsa_sample_count;
    std::array<float, dsa_threshold_ranks * stride> samples{};
    for (unsigned trial = 0; trial < 400; ++trial) {
        samples.fill(FLT_MAX);
        std::array<std::vector<float>, dsa_threshold_ranks> sorted;
        std::vector<float> pooled, endpoints;
        float local_floor = -FLT_MAX;
        for (unsigned r = 0; r < dsa_threshold_ranks; ++r) {
            unsigned n = rng() % (2 * k);
            if (trial < 3) n = trial == 0 ? 0 : (r == 0 ? k - 2 + trial : 0);
            auto& row = sorted[r];
            row.resize(n);
            for (float& x : row) x = float(int(rng() % 101) - 70);
            pooled.insert(pooled.end(), row.begin(), row.end());
            std::sort(row.begin(), row.end(), std::greater<float>());
            row.resize(k, -FLT_MAX);
            local_floor = std::max(local_floor, row.back());
            for (unsigned i = 0; i < dsa_sample_count; ++i) {
                float v = row[(i + 1) * dsa_group_size - 1];
                samples[r * stride + i] = v;
                endpoints.push_back(v);
            }
        }
        std::sort(endpoints.begin(), endpoints.end(), std::greater<float>());
        pooled.resize(std::max<size_t>(k, pooled.size()), -FLT_MAX);
        std::nth_element(pooled.begin(), pooled.begin() + k - 1, pooled.end(), std::greater<float>());
        float floor = dsa_seed_floor(samples.data(), stride);
        for (const auto& row : sorted) {
            unsigned width = unsigned(std::count_if(row.begin(), row.end(), [floor](float v) { return v >= floor; }));
            if (dsa_prefix_width(row.data(), floor) != width) return 1;
        }
        if (floor != endpoints[dsa_sample_count - 1] || floor < local_floor || floor > pooled[k - 1]) {
            std::fprintf(stderr, "trial %u: local=%g floor=%g global=%g\n", trial, local_floor, floor, pooled[k - 1]);
            return 1;
        }
    }
    std::puts("PASS: 400 six-shard seed certificates");
}
