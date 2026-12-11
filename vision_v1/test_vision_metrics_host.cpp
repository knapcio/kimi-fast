#include "test_vision_metrics.h"

#include <cstdio>

#define CHECK(condition) do { \
    if (!(condition)) { \
        std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #condition); \
        return 1; \
    } \
} while (false)

int main() {
    using namespace vision_parity;
    // Ties straddle the top-five cutoff. Row 2 has twice the norm of the others.
    const std::vector<float> ref = {1,0, 1,0, 0,2, 1,0, 1,0, 1,0, 1,0};
    const std::vector<float> got = {1,0, 0,1, 0,-2, 1,0, 0,1, 1,0, -1,0};
    const Metrics m = compare_rows(got, ref, 7, 2);
    CHECK(m.all_finite && m.rows[2].ref_norm == 2 && m.rows[2].cosine == -1);
    CHECK(m.min_cos == -1 && m.med_cos == 0 && m.max_abs == 4);
    CHECK(std::fabs(m.rel_l2 - std::sqrt(24.0 / 10.0)) < 1e-12);
    CHECK((m.worst_first == std::vector<uint32_t>{2, 6, 1, 4, 0, 3, 5}));
    CHECK(m.in_worst_five(0) && !m.in_worst_five(3));
    CHECK(!passes_bf16(m));

    CHECK(passes_bf16(compare_rows(ref, ref, 7, 2)));
    const Metrics zero = compare_rows({1}, {0}, 1, 1);
    CHECK(zero.in_worst_five(0));
    CHECK(zero.min_cos == 0 && std::isinf(zero.rel_l2) && !passes_bf16(zero));
    auto invalid_ref = ref;
    invalid_ref[4] = std::numeric_limits<float>::quiet_NaN();
    const Metrics invalid = compare_rows(got, invalid_ref, 7, 2);
    CHECK(!invalid.all_finite && invalid.worst_first.front() == 2 && !passes_bf16(invalid));

    // The global L2 and median cosine can pass while a single small reference row fails.
    auto small = ref;
    small[0] = 0.001f;
    auto flipped = small;
    flipped[0] = -small[0];
    const Metrics tail = compare_rows(flipped, small, 7, 2);
    CHECK(tail.rel_l2 < 5e-2 && tail.med_cos == 1 && tail.min_cos == -1 && !passes_bf16(tail));
    // A small number of rotated unit vectors can meet the calibrated floor.
    // Check the count independently of global L2, median and worst cosine.
    std::vector<float> units(512, 0);
    for (std::size_t i = 0; i < units.size(); i += 2) units[i] = 1;
    auto rotated = units;
    const Bf16Limits limits{0.055, 0.97, 2};
    for (int i = 0; i < 3; ++i) {
        rotated[2*i] = 0.975f;
        rotated[2*i+1] = std::sqrt(1.0f - 0.975f*0.975f);
        auto sample = compare_rows(rotated, units, 256, 2);
        CHECK(!passes_bf16(sample) && passes_bf16(sample, limits) == (i < 2));
    }
    CHECK(!passes_bf16(tail, limits) && !passes_bf16(invalid, limits));
    std::puts("PASS: test_vision_metrics_host");
}
