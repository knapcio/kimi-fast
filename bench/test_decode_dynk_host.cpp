// test_decode_dynk_host.cpp — Host-only checks of the --turbo decode dynamic-K rule (include/kimi_decode_dynk.h).
//
//   1. The integer-fraction rule at 7/8 equals the prefill rule (prefill_dynk::keep_count) bit for bit: 2M random
//      (mass4, mass8, total) triples, both masses on either side of RN(0.875 * total) to one ulp, and edge totals.
//   2. The decode threshold (KIMI_TURBO_DECODE_DYNK_PCT, default 85): its boundary to one ulp, the comparison in
//      integers (mass * 100 >= total * PCT) against the exact rational comparison in double away from rounding ties,
//      monotonicity in the masses, and that it never keeps fewer experts than the 7/8 rule when PCT <= 87.
//   3. Rows and layers: mode 1 filters only draft rows 1..M-1 of a tree verify, mode 2 every row; launch_mode is 0
//      without --turbo and outside layers 9..84; the counter index of each kept count.
//   4. Renormalization of a cut row (the filter's (g / kept) * total) keeps the row's gate sum within 16 ulp.
// Build: make build/host/test_decode_dynk (always with KIMI_TURBO_DECODE_DYNK=1; _MODE / _PCT from EXTRA_CXXFLAGS).
#include "kimi_decode_dynk.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>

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

using namespace kimi;

void test_seven_eighths_is_prefill_rule() {
    std::printf("[TEST] keep_count_frac(7, 8) == prefill_dynk::keep_count\n");
    std::mt19937 rng(7u);
    std::uniform_real_distribution<float> u(0.0f, 1.0f);
    uint32_t bad = 0u, n = 0u;
    auto one = [&](float m4, float m8, float t) {
        n++;
        if (decode_dynk::keep_count_frac(m4, m8, t, 7u, 8u) != prefill_dynk::keep_count(m4, m8, t)) bad++;
        if (decode_dynk::keep_count(2u, m4, m8, t) != prefill_dynk::keep_count(m4, m8, t)) bad++;
    };
    for (uint32_t i = 0; i < 2000000u; i++) {
        const float t = std::ldexp(0.5f + u(rng), int(rng() % 40u) - 20);
        const float m8 = t * u(rng), m4 = m8 * u(rng);
        one(m4, m8, t);
        const float th = 0.875f * t;
        one(std::nextafter(th, 0.0f), th, t);
        one(th, th, t);
        one(std::nextafter(th, 1e30f), std::nextafter(th, 0.0f), t);
        one(0.0f, std::nextafter(th, 0.0f), t);
    }
    for (float t : {0.0f, -1.0f, 1e-38f, 1e-30f, 1.0f, 3.0e30f}) one(t, t, t);
    CHECK(bad == 0u, "%u of %u triples differ from the prefill rule", bad, n);
}

void test_decode_threshold() {
    const uint32_t pct = decode_dynk::kPct;
    std::printf("[TEST] decode threshold %u%%: boundary, integer comparison, monotonicity\n", pct);
    // Boundary at total 1: the smallest float mass whose RN(mass * 100) reaches RN(pct) keeps 4, the one below keeps 8.
    float lo = 0.0f, hi = 1.0f;
    for (int i = 0; i < 200; i++) {
        const float mid = 0.5f * (lo + hi);
        if (mid * 100.0f >= float(pct)) hi = mid; else lo = mid;
    }
    const float below = std::nextafter(hi, 0.0f);
    CHECK(decode_dynk::keep_count(1u, hi, 1.0f, 1.0f) == 4u && decode_dynk::keep_count(1u, below, 1.0f, 1.0f) == 8u &&
              decode_dynk::keep_count(1u, below, below, 1.0f) == 16u,
          "boundary at %.9g (below %.9g)", double(hi), double(below));
    CHECK(std::fabs(double(hi) - pct / 100.0) <= 1e-6, "boundary %.9g is not %u%%", double(hi), pct);
    std::mt19937 rng(85u);
    std::uniform_real_distribution<float> u(0.0f, 1.0f);
    uint32_t mismatch = 0u, mono = 0u, looser = 0u;
    for (uint32_t i = 0; i < 1000000u; i++) {
        const float t = 0.25f + u(rng);
        const float m8 = t * u(rng), m4 = m8 * u(rng);
        const uint32_t k = decode_dynk::keep_count(1u, m4, m8, t);
        // Exact rational comparison; skip values within 1e-6 relative of the threshold (product rounding).
        const double th = double(t) * pct / 100.0;
        const bool clear4 = std::fabs(double(m4) - th) > 1e-6 * th, clear8 = std::fabs(double(m8) - th) > 1e-6 * th;
        if (clear4 && clear8) {
            const uint32_t want = double(m4) >= th ? 4u : (double(m8) >= th ? 8u : 16u);
            mismatch += (k != want) ? 1u : 0u;
        }
        const float m4b = std::fmin(m8, m4 * 1.01f);
        mono += (decode_dynk::keep_count(1u, m4b, m8, t) > k) ? 1u : 0u;
        if (pct <= 87u) looser += (k > prefill_dynk::keep_count(m4, m8, t)) ? 1u : 0u;
    }
    CHECK(mismatch == 0u, "%u integer-fraction decisions differ from the rational comparison", mismatch);
    CHECK(mono == 0u, "%u decisions keep more experts for a larger top-4 mass", mono);
    CHECK(looser == 0u, "%u rows keep more experts at %u%% than at 7/8", looser, pct);
    CHECK(decode_dynk::keep_count_frac(1.0f, 1.0f, 1.0f, 100u, 100u) == 4u &&
              decode_dynk::keep_count_frac(std::nextafter(1.0f, 0.0f), 1.0f, 1.0f, 100u, 100u) == 8u &&
              decode_dynk::keep_count_frac(0.5f, 0.5f, 0.0f, 85u, 100u) == 16u,
          "100%% / zero-total edges");
}

void test_rows_layers() {
    std::printf("[TEST] filtered rows (mode %u build), layers 9..84, counters\n", decode_dynk::kMode);
    using decode_dynk::row_filtered;
    CHECK(!row_filtered(1u, 0u, 8u, true) && row_filtered(1u, 1u, 8u, true) && row_filtered(1u, 7u, 8u, true) &&
              !row_filtered(1u, 8u, 8u, true) && !row_filtered(1u, 3u, 8u, false) && !row_filtered(1u, 0u, 1u, true),
          "mode 1 rows");
    CHECK(row_filtered(2u, 0u, 1u, false) && row_filtered(2u, 0u, 8u, true) && row_filtered(2u, 7u, 8u, false) &&
              !row_filtered(2u, 8u, 8u, true),
          "mode 2 rows");
    CHECK(!row_filtered(0u, 1u, 8u, true), "mode 0 filters a row");
    CHECK(decode_dynk::launch_mode(false, 40u) == 0u && decode_dynk::launch_mode(true, 8u) == 0u &&
              decode_dynk::launch_mode(true, 85u) == 0u && decode_dynk::launch_mode(true, 9u) == decode_dynk::kMode &&
              decode_dynk::launch_mode(true, 84u) == decode_dynk::kMode,
          "launch mode");
    CHECK(decode_dynk::keep_counter(4u) == decode_dynk::kCountKeep4 && decode_dynk::keep_counter(8u) == decode_dynk::kCountKeep8 &&
              decode_dynk::keep_counter(16u) == decode_dynk::kCountKeep16 && decode_dynk::kCounters == 5u,
          "counter indices");
}

void test_renorm_sum() {
    std::printf("[TEST] renormalized row keeps its gate sum\n");
    std::mt19937 rng(16u);
    std::uniform_real_distribution<float> u(0.01f, 1.0f);
    uint32_t bad = 0u;
    for (uint32_t i = 0; i < 100000u; i++) {
        float g[16], total = 0.0f;
        for (float& v : g) { v = u(rng); total += v; }
        for (uint32_t keep : {4u, 8u}) {
            float kept = 0.0f;
            for (uint32_t k = 0; k < keep; k++) kept += g[k];
            float sum = 0.0f;
            for (uint32_t k = 0; k < keep; k++) sum += (g[k] / kept) * total;
            const float ulp = std::nextafter(total, 1e30f) - total;
            bad += std::fabs(sum - total) > 16.0f * ulp ? 1u : 0u;
        }
    }
    CHECK(bad == 0u, "%u renormalized rows off by more than 16 ulp", bad);
}

}  // namespace

int main() {
    test_seven_eighths_is_prefill_rule();
    test_decode_threshold();
    test_rows_layers();
    test_renorm_sum();
    std::printf("%s (%d failure(s))\n", g_fail ? "FAILED" : "test_decode_dynk_host: passed", g_fail);
    return g_fail ? 1 : 0;
}
