#include "dsa_threshold.h"
#include <algorithm>
#include <array>
#include <cstdio>
#include <functional>
#include <random>
#include <vector>

int main() {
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
