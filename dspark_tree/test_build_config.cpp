// test_build_config.cpp — The build configuration libdspark_tree reports equals the macros of the same EXTRA_CXXFLAGS.
//
// The engine's startup digest advertises dspark_tree_build_config() (pass count, pass-2 band) and
// dspark_acceptance_estimator_build_prior() (margin warm prior, refit interval, warm counts and curvature, early first
// refit, short-prompt prior), which the
// library's own translation units fill from the values they run with. Built with the same flags as the archive (one
// flag stamp in this directory), this test checks those reports against the macros and against a freshly
// warm-started estimator. Links the CUDA objects but needs no GPU.
//
// Build: make -C dspark_tree test_build_config [EXTRA_CXXFLAGS=...]
#include "kimi_dspark_tree.h"
#include "dspark_passes.h"
#include "d2_sibling.h"
#include "deep_chain.hpp"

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

    // Early first refit and short-prompt prior.
    std::printf("[TEST] first refit %u, short prior %u (prompts <= %u): slope %.9g, intercepts %.9g %.9g %.9g %.9g "
                "%.9g\n", p.first_refit, p.short_prior, p.short_prompt_tokens, double(p.short_margin_slope),
                double(p.short_margin_intercepts[0]), double(p.short_margin_intercepts[1]),
                double(p.short_margin_intercepts[2]), double(p.short_margin_intercepts[3]),
                double(p.short_margin_intercepts[4]));
    CHECK(p.first_refit == uint32_t(KIMI_IRLS_FIRST_REFIT) && est.first_refit == p.first_refit,
          "first refit: reported %u, estimator %u, macro %u", p.first_refit, est.first_refit,
          uint32_t(KIMI_IRLS_FIRST_REFIT));
    CHECK(p.short_prior == uint32_t(KIMI_IRLS_SHORT_PRIOR), "short prior switch %u", p.short_prior);
    CHECK(p.short_prompt_tokens == DSPARK_WARM_SHORT_PROMPT_TOKENS, "short prompt limit %u", p.short_prompt_tokens);
    const float sb[DSPARK_IRLS_NUM_BINS] = {DSPARK_WARM_MARGIN_SHORT_B0, DSPARK_WARM_MARGIN_SHORT_B1,
                                            DSPARK_WARM_MARGIN_SHORT_B2, DSPARK_WARM_MARGIN_SHORT_B3,
                                            DSPARK_WARM_MARGIN_SHORT_B4};
    CHECK(same_bits(p.short_margin_slope, float(DSPARK_WARM_MARGIN_SHORT_SLOPE)), "short slope differs");
    for (uint32_t k = 0u; k < DSPARK_IRLS_NUM_BINS; k++) {
        CHECK(same_bits(p.short_margin_intercepts[k], sb[k]), "short intercept %u differs", k);
    }
    // What a short and a long prompt actually start from.
    DSparkAcceptanceEstimator s_est, l_est;
    dspark_acceptance_estimator_init_for_prompt(&s_est, p.short_prompt_tokens);
    dspark_acceptance_estimator_init_for_prompt(&l_est, p.short_prompt_tokens + 1u);
    CHECK(std::memcmp(&l_est, &est, sizeof(est)) == 0, "a long prompt does not start from the default prior");
    const float want_slope = p.short_prior ? p.short_margin_slope : p.margin_slope;
    const float* want_b = p.short_prior ? p.short_margin_intercepts : p.margin_intercepts;
    CHECK(same_bits(s_est.slope, want_slope), "short prompt starts from slope %.9g", double(s_est.slope));
    for (uint32_t k = 0u; k < DSPARK_IRLS_NUM_BINS; k++) {
        CHECK(same_bits(s_est.intercepts[k], want_b[k]), "short prompt bin %u starts from %.9g", k,
              double(s_est.intercepts[k]));
    }
}

}  // namespace

int main() {
    {
        uint32_t expected[4], linked[4];
        kimi::dspark::d2_build_config(expected);
        dspark_tree_d2_build_config(linked);
        CHECK(!std::memcmp(expected, linked, sizeof(expected)), "linked kernel has different depth-2 settings");
    }
#if KIMI_TREE_DEEP_CHAIN
    uint32_t rows, depth;
    float survival, prior[4];
    kimi::dspark::deep_builder_limits(rows, depth, survival);
    kimi::dspark::deep_build_prior(prior);
    CHECK(rows == KIMI_TREE_DEEP_CHAIN_MAX_ROWS && depth == KIMI_TREE_DEEP_CHAIN_MAX_DEPTH &&
          same_bits(survival, KIMI_TREE_DEEP_CHAIN_CONT_Q), "linked continuation limits differ");
    const float expected[] = {KIMI_TREE_DEEP_CHAIN_B3, KIMI_TREE_DEEP_CHAIN_B4,
                              KIMI_TREE_DEEP_CHAIN_B5, KIMI_TREE_DEEP_CHAIN_B6};
    CHECK(std::memcmp(expected, prior, sizeof(prior)) == 0, "linked continuation prior differs");
#endif
    test_passes();
    test_prior();
    if (g_fail) {
        std::printf("test_build_config: %d check(s) FAILED\n", g_fail);
        return 1;
    }
    std::printf("test_build_config: all checks passed\n");
    return 0;
}
