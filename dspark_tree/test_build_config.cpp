// test_build_config.cpp — The build configuration libdspark_tree reports equals the macros of the same EXTRA_CXXFLAGS.
//
// The engine's startup digest advertises dspark_tree_build_config() (pass count, pass-2 band) and
// dspark_acceptance_estimator_build_prior() (margin warm prior, refit interval, warm counts and curvature), which the
// library's own translation units fill from the values they run with. Built with the same flags as the archive (one
// flag stamp in this directory), this test checks those reports against the macros and against a freshly
// warm-started estimator. Links the CUDA objects but needs no GPU.
//
// Build: make -C dspark_tree test_build_config [EXTRA_CXXFLAGS=...]
#include "kimi_dspark_tree.h"
#include "dspark_passes.h"

#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {

int g_fail = 0;

#define CHECK(cond, ...)                                                   \
    do {                                                                   \
        if (!(cond)) {                                                     \
            std::printf("  [FAIL] %s:%d: ", __FILE__, __LINE__);           \
            std::printf(__VA_ARGS__);                                      \
            std::printf("\n");                                             \
            g_fail++;                                                      \
        }                                                                  \
    } while (0)

bool same_bits(float a, float b) { return std::memcmp(&a, &b, sizeof(float)) == 0; }

void test_passes() {
    uint32_t passes = 0u, lo = 0u, hi = 0u;
    dspark_tree_build_config(&passes, &lo, &hi);
    std::printf("[TEST] dspark_tree_build_config: passes %u, pass-2 band [%u, %u]\n", passes, lo, hi);
    CHECK(passes == uint32_t(KIMI_SPEC_PASSES) && lo == uint32_t(KIMI_SPEC_PASS2_BAND_LO) &&
              hi == uint32_t(KIMI_SPEC_PASS2_BAND_HI),
          "library reports %u [%u, %u], this build defines %u [%u, %u]", passes, lo, hi, uint32_t(KIMI_SPEC_PASSES),
          uint32_t(KIMI_SPEC_PASS2_BAND_LO), uint32_t(KIMI_SPEC_PASS2_BAND_HI));
}

void test_prior() {
    DSparkEstimatorBuildPrior p{};
    dspark_acceptance_estimator_build_prior(&p);
    std::printf("[TEST] dspark_acceptance_estimator_build_prior: slope %.9g, intercepts %.9g %.9g %.9g %.9g %.9g, "
                "refit %u, counts %.9g, curvature %.9g\n", double(p.margin_slope), double(p.margin_intercepts[0]),
                double(p.margin_intercepts[1]), double(p.margin_intercepts[2]), double(p.margin_intercepts[3]),
                double(p.margin_intercepts[4]), p.refit_interval, double(p.warm_counts), double(p.warm_curvature));
    CHECK(same_bits(p.margin_slope, float(DSPARK_WARM_MARGIN_SLOPE)), "slope differs from DSPARK_WARM_MARGIN_SLOPE");
    CHECK(p.refit_interval == uint32_t(DSPARK_IRLS_REFIT_INTERVAL), "refit interval %u", p.refit_interval);
    CHECK(same_bits(p.warm_counts, float(DSPARK_IRLS_WARM_COUNTS)), "warm counts differ");
    CHECK(same_bits(p.warm_curvature, float(DSPARK_IRLS_WARM_CURVATURE)), "warm curvature differs");
#ifdef DSPARK_WARM_MARGIN_B0
    const float b[DSPARK_IRLS_NUM_BINS] = {DSPARK_WARM_MARGIN_B0, DSPARK_WARM_MARGIN_B1, DSPARK_WARM_MARGIN_B2,
                                           DSPARK_WARM_MARGIN_B3, DSPARK_WARM_MARGIN_B4};
    for (uint32_t k = 0u; k < DSPARK_IRLS_NUM_BINS; k++) {
        CHECK(same_bits(p.margin_intercepts[k], b[k]), "intercept %u differs from DSPARK_WARM_MARGIN_B%u", k, k);
    }
#endif
    // The report equals what a warm-started margin estimator actually starts from.
    DSparkAcceptanceEstimator est;
    dspark_acceptance_estimator_init(&est, 1u, 1u);
    CHECK(same_bits(est.slope, p.margin_slope) && est.refit_interval == p.refit_interval,
          "estimator starts from slope %.9g / refit %u", double(est.slope), est.refit_interval);
    for (uint32_t k = 0u; k < DSPARK_IRLS_NUM_BINS; k++) {
        CHECK(same_bits(est.intercepts[k], p.margin_intercepts[k]) && same_bits(est.counts[k], p.warm_counts) &&
                  same_bits(est.info[k][2], p.warm_curvature),
              "estimator bin %u differs from the reported prior", k);
    }
}

}  // namespace

int main() {
    test_passes();
    test_prior();
    if (g_fail) {
        std::printf("test_build_config: %d check(s) FAILED\n", g_fail);
        return 1;
    }
    std::printf("test_build_config: all checks passed\n");
    return 0;
}
