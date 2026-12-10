// test_irls_host.cpp — Host-only checks of the margin-IRLS acceptance estimator scope.
//
// A synthetic C=1 decode loop drives the real estimator and the real C=1 verify horizon: at every step the
// calibrated top-1 probabilities become step_conf and path_prob of a backbone chain, spec_horizon_rows picks the
// verify width, the accepted prefix decides where the next step starts, and the verified path feeds the estimator.
// What the target accepts is a fixed function of (request, position, depth), as it is for a real target.
//
//   1. observe_step = observe_tree + step_end, and a step without an observation does not advance the refit clock.
//   2. Per-sequence scope: the same request gives identical widths, step boundaries and estimator bits whatever
//      ran before it, and a sequence that shared the engine with another one keeps its own estimator.
//   3. Engine-wide scope (the old behaviour) is not reproducible in this model: earlier traffic changes the widths.
//   4. A request shorter than one refit interval runs entirely on the warm prior.
//   5. The engine's estimator table (spec_boost_v7/seq_irls.hpp): scheduler sequences get their own slot, acquire
//      resets a reused slot to the prior, and only single-session callers or the engine-wide build get null.
//   6. Prior selection by prompt length: up to DSPARK_WARM_SHORT_PROMPT_TOKENS (16,384 in the default build) prompt
//      tokens select the short-prompt prior and one token more the default one in a KIMI_IRLS_SHORT_PRIOR=1 build (the
//      default); without it every prompt starts from exactly the default prior.
//   7. Early first refit: it runs after exactly `first_refit` observed steps, then every refit interval; steps without
//      an observation do not count; it waits for DSPARK_IRLS_FIRST_REFIT_MIN_OBS observations; a value outside
//      (0, refit interval) keeps the regular schedule; the default build refits first after 24 steps.
//   8. Early-refit stability (the bounds of test_dspark_tree 1d-2): a single confident outlier moves b0 by at most 0.05
//      and the slope by at most 0.10; with the minimum observation count every parameter stays finite, in bounds and
//      within the trust region, and bins without observations keep their intercepts; alternating regimes swing b0
//      by less than 0.25 per refit; on a stationary stream the early refit moves every observed bin toward the truth
//      without overshooting it.
//
// Checks 1 and 4 follow the build's refit schedule, so the same source also runs as the variant build without the
// short-prompt prior and the early first refit (`-DKIMI_IRLS_SHORT_PRIOR=0 -DKIMI_IRLS_FIRST_REFIT=0`, the v1.5.0
// estimator, test_irls_host_variant).
//
// Build: make -C dspark_tree test_irls_host                (CUDA headers from CUDA_HOME)
//        make -C dspark_tree test_irls_host HOST_STUBS=1   (no CUDA toolkit required)
#include "kimi_dspark_tree.h"
#include "dspark_margin_math.cuh"
#include "seq_irls.hpp"
#include "spec_horizon.hpp"
#include "deep_chain.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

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

constexpr uint32_t kChain = DSPARK_BLOCK_SIZE;  // backbone depths 0..6
constexpr uint32_t kRowCap = 12u;               // C=1 spec_cap at B=12
constexpr uint32_t kBuildFirstRefit = uint32_t(KIMI_IRLS_FIRST_REFIT);
constexpr uint32_t kLongPrompt = DSPARK_WARM_SHORT_PROMPT_TOKENS + 1u;

// Refits after `steps` observed steps under this build's schedule.
uint32_t expected_refits(uint32_t steps) {
    const uint32_t interval = DSPARK_IRLS_REFIT_INTERVAL;
    if (kBuildFirstRefit == 0u) return steps / interval;
    return (steps < kBuildFirstRefit) ? 0u : 1u + (steps - kBuildFirstRefit) / interval;
}

// Observed steps before the first refit under this build's schedule.
uint32_t steps_on_prior() { return kBuildFirstRefit ? kBuildFirstRefit : uint32_t(DSPARK_IRLS_REFIT_INTERVAL); }

uint64_t mix(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

double unit(uint64_t seed, uint64_t pos, uint64_t depth, uint64_t lane) {
    return double(mix(mix(mix(seed) ^ pos) ^ (depth << 8u) ^ lane) >> 11) * (1.0 / 9007199254740992.0);
}

// What the drafter sees and what the target accepts at anchor `pos`, depth `d` of one request.
struct Request {
    uint64_t seed;
    uint32_t length;
    float    true_slope;
    float    true_bias;

    float raw_conf(uint32_t pos, uint32_t d) const { return float(0.15 + 0.8 * unit(seed, pos, d, 1u)); }
    float margin(uint32_t pos, uint32_t d) const { return float(6.0 * unit(seed, pos, d, 2u)); }
    bool accepted(uint32_t pos, uint32_t d) const {
        const double f = dspark_margin_feature(raw_conf(pos, d), margin(pos, d));
        const double q = 1.0 / (1.0 + std::exp(-(true_slope * f + true_bias - 0.3 * d)));
        return unit(seed, pos, d, 3u) < q;
    }
    uint32_t token(uint32_t pos) const { return uint32_t(mix(seed ^ (uint64_t(pos) << 20u)) % 160000u); }
};

struct Step {
    uint32_t anchor, rows, n_draft;
    bool operator==(const Step& o) const { return anchor == o.anchor && rows == o.rows && n_draft == o.n_draft; }
};

// Backbone chain with IRLS-calibrated probabilities, as the GPU builder writes it for a greedy tree.
DSparkDraftTree build_tree(const Request& r, uint32_t pos, const DSparkAcceptanceEstimator& est) {
    DSparkDraftTree t{};
    t.num_nodes = 1u;
    t.tokens[0] = r.token(pos);
    t.parents[0] = -1;
    t.ancestor_mask[0] = 1u;
    t.draft_prob[0] = 1.0f;
    t.path_prob[0] = 1.0f;
    for (uint32_t i = 0u; i < DSPARK_BLOCK_SIZE; i++) t.step_conf[i] = -1.0f;
    for (uint32_t i = 0u; i < DSPARK_MAX_TREE_NODES; i++) {
        t.parent_top1_tok[i] = 0xFFFFFFFFu;
        t.parent_cal_prob[i] = -1.0f;
    }
    for (uint32_t d = 0u; d < kChain; d++) {
        const float feat = dspark_margin_feature(r.raw_conf(pos, d), r.margin(pos, d));
        const float p = dspark_acceptance_estimator_predict(&est, feat, d);
        const uint32_t c = t.num_nodes++;
        t.tokens[c] = r.token(pos + d + 1u);
        t.parents[c] = int32_t(d);
        t.depths[c] = d + 1u;
        t.ancestor_mask[c] = t.ancestor_mask[d] | (1u << c);
        t.draft_prob[c] = p;
        t.path_prob[c] = t.path_prob[d] * p;
        t.parent_top1_tok[d] = t.tokens[c];
        t.parent_feature[d] = feat;
        t.parent_cal_prob[d] = p;
        t.step_conf[d] = p;
    }
    return t;
}

// One C=1 speculative step from `pos`: draft, pick the width, verify, feed the estimator. Returns the step.
Step run_step(const Request& r, uint32_t pos, DSparkAcceptanceEstimator& est) {
    DSparkDraftTree t = build_tree(r, pos, est);
    kimi::spec_boost::SpecHorizonPolicy policy{};
    policy.low_conf = 0.35f;   // KimiEngine::spec_dyn_m4_conf
    policy.deep_conf = 0.80f;  // KimiEngine::spec_dyn_m8_conf
    const uint32_t rows = kimi::spec_boost::spec_horizon_rows(t, true, kRowCap, policy);
    t.num_nodes = rows;
    uint32_t n_draft = 0u;
    while (n_draft + 1u < rows && r.accepted(pos, n_draft)) n_draft++;
    uint32_t acc_draft[DSPARK_MAX_TREE_NODES] = {};
    uint32_t acc_path[DSPARK_MAX_TREE_NODES] = {};
    for (uint32_t k = 0u; k <= n_draft; k++) acc_path[k] = k;
    for (uint32_t k = 0u; k < n_draft; k++) acc_draft[k] = t.tokens[k + 1u];
    const uint32_t top1 = r.token(pos + n_draft + 1u);
    const uint32_t bonus = r.accepted(pos, n_draft) ? top1 : top1 + 1u;
    dspark_acceptance_estimator_observe_step(&est, &t, acc_draft, acc_path, n_draft, bonus, 0u);
    return {pos, rows, n_draft};
}

// Runs a whole request on `est`; returns its steps. Each step commits n_draft + 1 tokens.
std::vector<Step> run_request(const Request& r, DSparkAcceptanceEstimator& est) {
    std::vector<Step> steps;
    for (uint32_t pos = 0u; pos < r.length;) {
        steps.push_back(run_step(r, pos, est));
        pos += steps.back().n_draft + 1u;
    }
    return steps;
}

DSparkAcceptanceEstimator prior() { return kimi::spec_boost::margin_irls_prior(); }

const Request kTarget{7u, 1200u, 0.9f, 0.8f};
const Request kEarlier[] = {
    {101u, 700u, 0.5f, -2.0f},
    {102u, 700u, 0.5f, -1.5f},
    {103u, 700u, 0.6f, -2.5f},
};

void test_observe_step() {
    std::printf("[1] observe_step = observe_tree + step_end\n");
    const Request& r = kTarget;
    DSparkAcceptanceEstimator a = prior(), b = prior();
    for (uint32_t pos = 0u, i = 0u; i < 250u; i++) {
        DSparkDraftTree t = build_tree(r, pos, a);
        uint32_t acc_draft[DSPARK_MAX_TREE_NODES] = {}, acc_path[DSPARK_MAX_TREE_NODES] = {};
        uint32_t n = 0u;
        while (n + 1u < kChain && r.accepted(pos, n)) n++;
        for (uint32_t k = 0u; k <= n; k++) acc_path[k] = k;
        for (uint32_t k = 0u; k < n; k++) acc_draft[k] = t.tokens[k + 1u];
        const uint32_t bonus = r.accepted(pos, n) ? r.token(pos + n + 1u) : r.token(pos + n + 1u) + 1u;
        // Every other step is fully SAM-masked: no observation, so the refit clock must not move.
        const uint32_t mask = (i & 1u) ? 0xFFFFFFFFu : 0u;
        const uint32_t got = dspark_acceptance_estimator_observe_step(&a, &t, acc_draft, acc_path, n, bonus, mask);
        const uint32_t want = dspark_acceptance_estimator_observe_tree(&b, &t, acc_draft, acc_path, n, bonus, mask);
        if (want > 0u) dspark_acceptance_estimator_step_end(&b);
        CHECK(got == want, "step %u: %u observations, expected %u", i, got, want);
        CHECK(mask == 0u || got == 0u, "step %u: a SAM-masked path produced observations", i);
        pos += n + 1u;
    }
    CHECK(std::memcmp(&a, &b, sizeof(a)) == 0, "estimator state differs from observe_tree + step_end");
    CHECK(a.refits == expected_refits(125u), "125 observed steps must refit %u time(s), got %u",
          expected_refits(125u), a.refits);
}

void test_per_sequence_scope() {
    std::printf("[2] per-sequence estimator: same request, different earlier and concurrent traffic\n");
    // Run 1: the request is the first one served.
    DSparkAcceptanceEstimator est1 = prior();
    const std::vector<Step> s1 = run_request(kTarget, est1);

    // Run 2: three other requests ran first, each on its own estimator.
    for (const Request& e : kEarlier) {
        DSparkAcceptanceEstimator own = prior();
        run_request(e, own);
    }
    DSparkAcceptanceEstimator est2 = prior();
    const std::vector<Step> s2 = run_request(kTarget, est2);

    // Run 3: another request decodes concurrently, its steps interleaved with the target's.
    DSparkAcceptanceEstimator est3 = prior(), other = prior();
    std::vector<Step> s3;
    uint32_t pos = 0u, opos = 0u;
    while (pos < kTarget.length) {
        if (opos < kEarlier[0].length) opos += run_step(kEarlier[0], opos, other).n_draft + 1u;
        s3.push_back(run_step(kTarget, pos, est3));
        pos += s3.back().n_draft + 1u;
    }

    CHECK(s1.size() > 2u * DSPARK_IRLS_REFIT_INTERVAL, "request too short to refit twice (%zu steps)", s1.size());
    CHECK(est1.refits >= 2u, "expected at least two refits inside the request, got %u", est1.refits);
    CHECK(s1 == s2, "widths / step boundaries depend on earlier traffic");
    CHECK(s1 == s3, "widths / step boundaries depend on concurrent traffic");
    CHECK(std::memcmp(&est1, &est2, sizeof(est1)) == 0, "estimator bits depend on earlier traffic");
    CHECK(std::memcmp(&est1, &est3, sizeof(est1)) == 0, "estimator bits depend on concurrent traffic");
    CHECK(other.refits > 0u, "the concurrent sequence did not refit its own estimator");
    uint32_t tokens = 0u;
    for (const Step& s : s1) tokens += s.n_draft + 1u;
    std::printf("  %zu steps, %u tokens, %u refits, slope %.4f, b0 %.4f\n", s1.size(), tokens, est1.refits,
                double(est1.slope), double(est1.intercepts[0]));
}

void test_engine_wide_scope_is_history_dependent() {
    std::printf("[3] engine-wide estimator: earlier traffic changes the same request's steps\n");
    DSparkAcceptanceEstimator fresh = prior();
    const std::vector<Step> s1 = run_request(kTarget, fresh);
    DSparkAcceptanceEstimator shared = prior();
    for (const Request& e : kEarlier) run_request(e, shared);
    const std::vector<Step> s2 = run_request(kTarget, shared);
    uint32_t first = 0u;
    while (first < s1.size() && first < s2.size() && s1[first] == s2[first]) first++;
    CHECK(!(s1 == s2), "the model is insensitive to history, so check [2] proves nothing");
    std::printf("  first differing step %u of %zu (steps %zu vs %zu)\n", first, s1.size(), s1.size(), s2.size());
}

void test_short_request_runs_on_prior() {
    std::printf("[4] a request runs on the prior until its first refit (%u observed steps)\n", steps_on_prior());
    const Request shortr{9u, 160u, 0.9f, 0.8f};
    DSparkAcceptanceEstimator learning = prior();
    const std::vector<Step> s = run_request(shortr, learning);
    DSparkAcceptanceEstimator frozen = prior();
    std::vector<Step> f;
    for (uint32_t pos = 0u; pos < shortr.length;) {
        DSparkAcceptanceEstimator scratch = frozen;
        f.push_back(run_step(shortr, pos, scratch));
        pos += f.back().n_draft + 1u;
    }
    CHECK(s.size() < DSPARK_IRLS_REFIT_INTERVAL, "%zu steps", s.size());
    CHECK(learning.refits == expected_refits(uint32_t(s.size())), "%u refit(s) inside a %zu-step request, want %u",
          learning.refits, s.size(), expected_refits(uint32_t(s.size())));
    const size_t on_prior = std::min<size_t>(s.size(), steps_on_prior());
    CHECK(s.size() == f.size() || on_prior < s.size(), "step counts differ on the prior alone");
    CHECK(std::equal(s.begin(), s.begin() + on_prior, f.begin()), "steps before the first refit differ from the prior");
    if (kBuildFirstRefit == 0u) CHECK(s == f, "a sub-interval request differs from the frozen prior");
    std::printf("  %zu steps, %u refit(s), the first %zu identical to the frozen prior\n", s.size(), learning.refits,
                on_prior);
}

bool same(const DSparkAcceptanceEstimator& a, const DSparkAcceptanceEstimator& b) {
    return std::memcmp(&a, &b, sizeof(a)) == 0;
}

void test_engine_table() {
    std::printf("[5] engine estimator table: selection, acquire reset, no cross-sequence feeding\n");
    constexpr uint32_t kSeqs = 64u;  // SCHED_MAX_SEQS
    DSparkAcceptanceEstimator warm{};
    dspark_acceptance_estimator_init(&warm, 1u, 1u);  // what kimi_fast_init enables in the DSpark context
    kimi::spec_boost::SeqIrlsTable<kSeqs> table;
    for (uint32_t sid = 0u; sid < kSeqs; sid++) {
        DSparkAcceptanceEstimator* e = table.select(true, true, sid);
        CHECK(e != nullptr, "scheduler sequence %u selects the context estimator", sid);
        if (!e) continue;
        CHECK(same(*e, warm), "slot %u does not start from the boot prior", sid);
        CHECK(sid == 0u || e != table.select(true, true, sid - 1u), "slots %u and %u share an estimator", sid, sid - 1u);
        CHECK(table.select(false, true, sid) == nullptr, "engine-wide build selected slot %u", sid);
        CHECK(table.select(true, false, sid) == nullptr, "single-session caller selected slot %u", sid);
    }
    CHECK(table.select(true, true, kSeqs) == nullptr, "out-of-range sequence id selected a slot");

    // A request reuses slot 3 after another request trained it; acquire must hand it the prior again.
    DSparkAcceptanceEstimator solo = prior();
    const std::vector<Step> want = run_request(kTarget, solo);
    run_request(kEarlier[0], *table.select(true, true, 3u));
    DSparkAcceptanceEstimator* reused = table.select(true, true, 3u);
    CHECK(!same(*reused, warm), "the previous occupant did not move slot 3, so the reset check proves nothing");
    std::vector<Step> stale_steps;
    {
        DSparkAcceptanceEstimator stale = *reused;
        stale_steps = run_request(kTarget, stale);
    }
    table.reset(3u, kLongPrompt, false);
    CHECK(same(*reused, warm), "acquire did not restore the prior");
    CHECK(run_request(kTarget, *reused) == want, "a reused slot gives different steps than a fresh one");
    CHECK(same(*reused, solo), "a reused slot ends with different estimator bits than a fresh one");
    CHECK(!(stale_steps == want), "skipping the acquire reset would go unnoticed");
    CHECK(same(*table.select(true, true, 4u), warm), "resetting slot 3 or training it touched slot 4");

    // Two sequences decode in alternation, each feeding the slot its own id selects.
    DSparkAcceptanceEstimator* a = table.select(true, true, 1u);
    DSparkAcceptanceEstimator* b = table.select(true, true, 2u);
    std::vector<Step> sa;
    for (uint32_t pos = 0u, opos = 0u; pos < kTarget.length;) {
        if (opos < kEarlier[1].length) opos += run_step(kEarlier[1], opos, *b).n_draft + 1u;
        sa.push_back(run_step(kTarget, pos, *a));
        pos += sa.back().n_draft + 1u;
    }
    CHECK(sa == want && same(*a, solo), "a concurrently decoding sequence changed this sequence's steps");
    DSparkAcceptanceEstimator crossed = prior();
    std::vector<Step> sc;
    for (uint32_t pos = 0u, opos = 0u; pos < kTarget.length;) {
        if (opos < kEarlier[1].length) opos += run_step(kEarlier[1], opos, crossed).n_draft + 1u;
        sc.push_back(run_step(kTarget, pos, crossed));
        pos += sc.back().n_draft + 1u;
    }
    CHECK(!(sc == want), "feeding another sequence's steps into this estimator would go unnoticed");
}

void test_prior_selection() {
    constexpr uint32_t kLimit = DSPARK_WARM_SHORT_PROMPT_TOKENS;
    std::printf("[6] prior selection by prompt length (KIMI_IRLS_SHORT_PRIOR=%u, limit %u tokens)\n",
                uint32_t(KIMI_IRLS_SHORT_PRIOR), kLimit);
    CHECK(kLimit == 16384u, "short prompt limit %u, default 16,384", kLimit);
    CHECK(dspark_warm_prior_is_short(kLimit, 1u) == 1u && dspark_warm_prior_is_short(1u, 1u) == 1u,
          "a prompt of %u tokens must select the short prior", kLimit);
    CHECK(dspark_warm_prior_is_short(kLimit + 1u, 1u) == 0u, "a prompt of %u tokens must keep the default prior",
          kLimit + 1u);
    CHECK(dspark_warm_prior_is_short(kLimit, 0u) == 0u, "the short prior applies only when enabled");

    DSparkAcceptanceEstimator warm{};
    dspark_acceptance_estimator_init(&warm, 1u, 1u);
    const DSparkAcceptanceEstimator at_limit = kimi::spec_boost::margin_irls_prior_for_prompt(kLimit);
    const DSparkAcceptanceEstimator above = kimi::spec_boost::margin_irls_prior_for_prompt(kLimit + 1u);
    CHECK(same(above, warm), "a prompt of %u tokens does not start from the default prior", kLimit + 1u);
    CHECK(same(kimi::spec_boost::margin_irls_prior_for_prompt(1048576u), warm), "a long prompt left the default prior");
    if (KIMI_IRLS_SHORT_PRIOR == 0) {
        CHECK(same(at_limit, warm), "build without the short prior: a short prompt must start from exactly the default prior");
    } else {
        const float b[DSPARK_IRLS_NUM_BINS] = {DSPARK_WARM_MARGIN_SHORT_B0, DSPARK_WARM_MARGIN_SHORT_B1,
                                               DSPARK_WARM_MARGIN_SHORT_B2, DSPARK_WARM_MARGIN_SHORT_B3,
                                               DSPARK_WARM_MARGIN_SHORT_B4};
        DSparkAcceptanceEstimator want = warm;  // same curvature, counts and schedule; other starting point
        want.slope = DSPARK_WARM_MARGIN_SHORT_SLOPE;
        for (uint32_t k = 0u; k < DSPARK_IRLS_NUM_BINS; k++) want.intercepts[k] = b[k];
        CHECK(same(at_limit, want), "a prompt of %u tokens does not start from the short prior", kLimit);
        CHECK(!same(at_limit, above), "the short and the default prior are equal, so selection proves nothing");
    }
    // The table seeds a slot from the prompt length of each acquire, whatever the slot held before.
    kimi::spec_boost::SeqIrlsTable<4u> table;
    table.reset(1u, kLimit, false);
    CHECK(same(*table.select(true, true, 1u), at_limit), "acquire with %u tokens seeds another prior", kLimit);
    table.reset(1u, kLimit + 1u, false);
    CHECK(same(*table.select(true, true, 1u), above), "acquire with %u tokens seeds another prior", kLimit + 1u);
    table.reset(1u, kLimit, false);
    CHECK(same(*table.select(true, true, 1u), at_limit), "a slot keeps the prior of its previous occupant");
    CHECK(same(*table.select(true, true, 0u), warm), "resetting slot 1 touched slot 0");

    // A turbo acquire must restore every byte of the long prior with early refitting disabled.
    DSparkAcceptanceEstimator regular = warm;
    regular.first_refit = 0u;
    for (uint32_t length : {1u, kLimit, kLimit + 1u}) {
        table.reset(1u, length, true);
        auto& turbo = *table.select(true, true, 1u);
        CHECK(same(turbo, regular), "turbo acquire at %u tokens differs from the regular long prior", length);
        DSparkAcceptanceEstimator reference = regular;
        CHECK(run_request(kTarget, turbo) == run_request(kTarget, reference) && same(turbo, reference),
              "turbo refit behaviour differs at %u tokens", length);
    }

    // Same request, same prompt length: identical steps and estimator bits.
    DSparkAcceptanceEstimator r1 = at_limit, r2 = kimi::spec_boost::margin_irls_prior_for_prompt(kLimit);
    CHECK(run_request(kTarget, r1) == run_request(kTarget, r2) && same(r1, r2),
          "the same request from the same prompt length is not reproducible");
}

// Observes one chain step: depths 0..n_obs-1 accepted except the last, features `feat`.
void observe_chain(DSparkAcceptanceEstimator& est, uint32_t n_obs, float feat, uint32_t mask = 0u) {
    DSparkDraftTree t{};
    t.num_nodes = 1u + n_obs;
    for (uint32_t i = 0u; i < DSPARK_MAX_TREE_NODES; i++) {
        t.parent_top1_tok[i] = 0xFFFFFFFFu;
        t.parent_cal_prob[i] = -1.0f;
    }
    uint32_t acc_draft[DSPARK_MAX_TREE_NODES] = {}, acc_path[DSPARK_MAX_TREE_NODES] = {};
    for (uint32_t d = 0u; d < n_obs; d++) {
        t.tokens[d + 1u] = 100u + d;
        t.parents[d + 1u] = int32_t(d);
        t.depths[d] = d;
        t.parent_top1_tok[d] = 100u + d;
        t.parent_feature[d] = feat;
        t.parent_cal_prob[d] = dspark_acceptance_estimator_predict(&est, feat, d);
    }
    const uint32_t n_draft = n_obs - 1u;
    for (uint32_t k = 0u; k <= n_draft; k++) acc_path[k] = k;
    for (uint32_t k = 0u; k < n_draft; k++) acc_draft[k] = 100u + k;
    dspark_acceptance_estimator_observe_step(&est, &t, acc_draft, acc_path, n_draft, 7u, mask);
}

void test_early_refit_trigger() {
    std::printf("[7] early first refit: trigger and schedule (build KIMI_IRLS_FIRST_REFIT=%u)\n", kBuildFirstRefit);
    CHECK(prior().first_refit == kBuildFirstRefit, "init seeds first_refit %u", prior().first_refit);
    const float feat = dspark_margin_feature(0.6f, 1.0f);

    // first_refit 24: refits after observed steps 24, 124, 224; masked steps do not count.
    DSparkAcceptanceEstimator e = prior();
    e.first_refit = 24u;
    uint32_t observed = 0u, at[4] = {}, n_at = 0u;
    for (uint32_t i = 0u; observed < 230u; i++) {
        const uint32_t before = e.refits;
        const bool masked = (i % 3u) == 2u;
        observe_chain(e, 2u, feat, masked ? 0xFFFFFFFFu : 0u);
        if (!masked) observed++;
        CHECK(!masked || e.refits == before, "a step without observations triggered a refit");
        if (e.refits != before && n_at < 4u) at[n_at++] = observed;
    }
    CHECK(n_at == 3u && at[0] == 24u && at[1] == 124u && at[2] == 224u, "refits after %u: %u %u %u, want 24 124 224",
          n_at, at[0], at[1], at[2]);

    // Fewer than DSPARK_IRLS_FIRST_REFIT_MIN_OBS observations: the early refit waits for them.
    DSparkAcceptanceEstimator w = prior();
    w.first_refit = 24u;
    for (uint32_t i = 0u; i < 30u; i++) dspark_acceptance_estimator_step_end(&w);
    CHECK(w.refits == 0u && w.total_observations == 0u, "an early refit ran without observations");
    for (uint32_t i = 0u; i + 1u < DSPARK_IRLS_FIRST_REFIT_MIN_OBS; i++) {
        dspark_acceptance_estimator_accumulate_obs(&w, 0u, feat, dspark_acceptance_estimator_predict(&w, feat, 0u), 1u);
    }
    dspark_acceptance_estimator_step_end(&w);
    CHECK(w.refits == 0u, "an early refit ran with %u observations", w.total_observations);
    dspark_acceptance_estimator_accumulate_obs(&w, 0u, feat, dspark_acceptance_estimator_predict(&w, feat, 0u), 1u);
    dspark_acceptance_estimator_step_end(&w);
    CHECK(w.refits == 1u && w.total_observations == DSPARK_IRLS_FIRST_REFIT_MIN_OBS,
          "the early refit did not run at %u observations (refits %u)", w.total_observations, w.refits);

    // first_refit 0 or >= the interval: the regular schedule exactly.
    for (uint32_t fr : {0u, uint32_t(DSPARK_IRLS_REFIT_INTERVAL), 500u}) {
        DSparkAcceptanceEstimator r = prior(), ref = prior();
        r.first_refit = fr;
        ref.first_refit = 0u;
        for (uint32_t i = 0u; i < 250u; i++) {
            observe_chain(r, 1u + (i % 4u), feat);
            observe_chain(ref, 1u + (i % 4u), feat);
        }
        r.first_refit = 0u;
        CHECK(same(r, ref) && ref.refits == 2u, "first_refit %u changed the regular schedule", fr);
    }
}

void test_early_refit_stability() {
    std::printf("[8] early first refit: stability bounds\n");
    constexpr uint32_t kMin = DSPARK_IRLS_FIRST_REFIT_MIN_OBS;
    // (a) One confidently wrong observation, then the early refit (1d-2 outlier bound).
    {
        DSparkAcceptanceEstimator e = prior();
        e.first_refit = 1u;
        const float b0 = e.intercepts[0], w0 = e.slope;
        const float f = dspark_margin_feature(0.99f, 20.0f);
        dspark_acceptance_estimator_accumulate_obs(&e, 0u, f, dspark_acceptance_estimator_predict(&e, f, 0u), 0u);
        dspark_acceptance_estimator_refit(&e);
        CHECK(std::fabs(e.intercepts[0] - b0) <= 0.05f && std::fabs(e.slope - w0) <= 0.10f,
              "single outlier moved b0 %.4f, slope %.4f", double(e.intercepts[0] - b0), double(e.slope - w0));
    }
    // (b) The minimum count, all one outcome, at the most and least confident features: finite, in bounds, within the
    // trust region, and unobserved bins unchanged.
    for (uint32_t y = 0u; y <= 1u; y++) {
        for (float conf : {0.01f, 0.5f, 0.999f}) {
            DSparkAcceptanceEstimator e = prior();
            e.first_refit = 1u;
            const DSparkAcceptanceEstimator start = e;
            const float f = dspark_margin_feature(conf, conf > 0.9f ? 64.0f : 0.0f);
            for (uint32_t i = 0u; i < kMin; i++) {
                dspark_acceptance_estimator_accumulate_obs(&e, 0u, f, dspark_acceptance_estimator_predict(&e, f, 0u), y);
            }
            dspark_acceptance_estimator_step_end(&e);
            CHECK(e.refits == 1u, "no early refit at the minimum count");
            CHECK(std::isfinite(e.slope) && e.slope >= 0.0f && e.slope <= DSPARK_IRLS_MAX_SLOPE &&
                      std::fabs(e.slope - start.slope) <= DSPARK_IRLS_MAX_STEP,
                  "y=%u conf=%.3f: slope %.4f", y, double(conf), double(e.slope));
            for (uint32_t k = 0u; k < DSPARK_IRLS_NUM_BINS; k++) {
                CHECK(std::isfinite(e.intercepts[k]) && std::fabs(e.intercepts[k]) <= DSPARK_IRLS_MAX_INTERCEPT &&
                          std::fabs(e.intercepts[k] - start.intercepts[k]) <= DSPARK_IRLS_MAX_STEP,
                      "y=%u conf=%.3f: b%u %.4f", y, double(conf), k, double(e.intercepts[k]));
                CHECK(k == 0u || e.intercepts[k] == start.intercepts[k], "y=%u conf=%.3f: unobserved b%u moved", y,
                      double(conf), k);
            }
        }
    }
    // (c) Alternating code / prose regimes, one C=1 chain per step, switching at every refit: b0 swings < 0.25.
    // (d) Stationary short-prompt regime: the early refit moves every observed bin toward the truth, no overshoot.
    const double p_code[5] = {0.75, 0.65, 0.58, 0.55, 0.52};
    const double p_prose[5] = {0.55, 0.45, 0.40, 0.38, 0.35};
    const float feat = dspark_margin_feature(0.75f, 1.5f);
    uint64_t rng = 0x5EED123456789ABCull;
    auto next_u = [&]() {
        rng = rng * 6364136223846793005ull + 1442695040888963407ull;
        return double((rng >> 11u) & ((1ull << 53u) - 1ull)) / double(1ull << 53u);
    };
    auto chain_step = [&](DSparkAcceptanceEstimator& e, const double* pt) {
        for (uint32_t d = 0u; d < 5u; d++) {
            const uint32_t ok = (next_u() < pt[d]) ? 1u : 0u;
            dspark_acceptance_estimator_accumulate_obs(&e, d, feat, dspark_acceptance_estimator_predict(&e, feat, d),
                                                       ok);
            if (!ok) break;
        }
        return dspark_acceptance_estimator_step_end(&e);
    };
    float max_swing = 0.0f;
    for (uint32_t fr : {20u, 24u}) {
        DSparkAcceptanceEstimator e = prior();
        e.first_refit = fr;
        float prev_b0 = e.intercepts[0];
        uint32_t regime = 0u;
        for (uint32_t step = 0u; step < 8u * DSPARK_IRLS_REFIT_INTERVAL; step++) {
            if (chain_step(e, regime ? p_prose : p_code)) {
                max_swing = std::max(max_swing, std::fabs(e.intercepts[0] - prev_b0));
                prev_b0 = e.intercepts[0];
                regime ^= 1u;
            }
        }
        CHECK(e.refits >= 8u, "first_refit %u: only %u refits", fr, e.refits);
    }
    CHECK(max_swing < 0.25f, "alternating regimes swing b0 by %.4f >= 0.25", double(max_swing));

    const double p_short[5] = {0.85, 0.80, 0.75, 0.72, 0.70};
    double worst_gain = 1.0;
    for (uint32_t trial = 0u; trial < 32u; trial++) {
        DSparkAcceptanceEstimator e = prior();
        e.first_refit = 24u;
        double before[5], after[5];
        for (uint32_t d = 0u; d < 5u; d++) before[d] = dspark_acceptance_estimator_predict(&e, feat, d);
        uint32_t n_bin[5] = {};
        for (uint32_t step = 0u; step < 24u; step++) {
            const uint32_t obs0 = e.total_observations;
            chain_step(e, p_short);
            for (uint32_t d = 0u; d < e.total_observations - obs0; d++) n_bin[d]++;
        }
        CHECK(e.refits == 1u, "trial %u: no refit after 24 steps", trial);
        for (uint32_t d = 0u; d < 5u; d++) {
            after[d] = dspark_acceptance_estimator_predict(&e, feat, d);
            if (n_bin[d] == 0u) continue;
            CHECK(after[d] > before[d] && after[d] <= p_short[d] + 0.02,
                  "trial %u depth %u: %.3f -> %.3f, truth %.2f", trial, d, before[d], after[d], p_short[d]);
            worst_gain = std::min(worst_gain, (after[d] - before[d]) / (p_short[d] - before[d]));
        }
    }
    std::printf("  max alternating swing %.4f, smallest fraction of the gap closed at an observed bin %.3f\n",
                double(max_swing), worst_gain);
}

#if KIMI_TREE_DEEP_CHAIN
void test_deep_prior() {
    const float prior_b[] = {KIMI_TREE_DEEP_CHAIN_B3, KIMI_TREE_DEEP_CHAIN_B4,
                             KIMI_TREE_DEEP_CHAIN_B5, KIMI_TREE_DEEP_CHAIN_B6};
    for (unsigned k = 0; k < 4; ++k) {
        kimi::dspark::DeepFit e;
        kimi::dspark::init_deep_fit(e, UINT32_MAX);
        for (unsigned d = 0; d < 14; ++d) {
            const float want = d < 3u ? e.intercepts[d] : prior_b[std::min(d - 3u, 3u)];
            CHECK(kimi::dspark::deep_intercept(e, d) == want, "wrong initial C=1 intercept at depth %u", d);
        }
        const uint32_t depth = k == 3 ? 12 : 3 + k;
        DSparkDraftTree t{};
        t.num_nodes = depth + 1u;
        uint32_t path[DSPARK_MAX_TREE_NODES]{};
        for (unsigned i = 0; i <= depth; ++i) {
            path[i] = t.depths[i] = i;
            t.parents[i] = int32_t(i) - 1;
            t.tokens[i] = 100u + i;
            t.parent_top1_tok[i] = t.tokens[i] + 1u;
        }
        t.parent_cal_prob[depth] = 0.5f;
        t.parent_feature[depth] = 2.f;
        e.refit_interval = 100;
        e.first_refit = 0;
        const float initial_slope = e.slope;
        for (unsigned n = 0; n < 100; ++n)
            kimi::dspark::observe_deep_step(e, t, t.tokens + 1, path, depth, t.parent_top1_tok[depth], 0);
        CHECK(e.refits == 1 && e.slope > initial_slope, "deep likelihood must update its own slope");
        for (unsigned i = 0; i < 4; ++i) {
            CHECK(i == k ? e.intercepts[i + 3u] > prior_b[i] : e.intercepts[i + 3u] == prior_b[i],
                  "observations at depth %u moved the wrong intercept %u", depth, i);
        }
        kimi::dspark::init_deep_fit(e, UINT32_MAX);
        e.intercepts[k + 3u] = -2.f * e.slope;
        e.refit_interval = 2;
        e.first_refit = 0;
        const auto calibrated = e;
        for (uint32_t y : {0u, 1u})
            kimi::dspark::observe_deep_step(e, t, t.tokens + 1, path, depth, t.parent_top1_tok[depth] + y, 0);
        CHECK(e.refits == 1 && e.slope == calibrated.slope && e.intercepts[k + 3u] == calibrated.intercepts[k + 3u],
              "balanced observations at p=.5 must leave slope and intercept fixed");
    }
}

void test_deep_chain_candidates() {
    constexpr unsigned block = DSPARK_BLOCK_SIZE;
    DSparkDraftTree first{}, chain{};
    first.num_nodes = block + 2;
    // Row one is a sibling. Only the calibrated top-1 child at row two may continue.
    first.tokens[1] = 100;
    for (unsigned i = 0; i < block; ++i) {
        const unsigned p = i ? i + 1 : 0;
        first.parents[i + 2] = int(p);
        first.parent_top1_tok[p] = first.tokens[i + 2] = 10 + i;
        first.parent_cal_prob[p] = first.draft_prob[i + 2] = 1.f;
    }
    CHECK(dspark_on_top1_chain(first, block + 1) && !dspark_on_top1_chain(first, 1),
          "only descendants of the calibrated top-1 token use the tail prior");
    kimi::dspark::DeepFit fit{};
    std::fill_n(fit.intercepts, 7, 8.f);
    CHECK(kimi::dspark::deep_chain_prefix(first, block, fit, .8f, chain), "certain block should continue");
    for (unsigned i = 1; i <= block; ++i) {
        CHECK(chain.parents[i] == int(i) - 1 && chain.ancestor_mask[i] == (2u << i) - 1 &&
              chain.tokens[i] == 9u + i && chain.depths[i] == i, "repacked node %u", i);
    }
    first.parent_cal_prob[0] = 0.f;
    CHECK(!kimi::dspark::deep_chain_prefix(first, block, fit, 0.f, chain), "invalid calibration must close gate");
    first.parent_cal_prob[0] = 1.f;
    std::fill_n(fit.intercepts, 7, 0.f);
    CHECK(kimi::dspark::deep_chain_prefix(first, block, fit, 1.f / 128.f, chain), "inclusive survival threshold");
    CHECK(!kimi::dspark::deep_chain_prefix(first, block, fit, .01f, chain), "whole-block gate");
    DSparkDraftTree base{};
    base.num_nodes = block + 1;
    std::fill_n(base.path_prob, base.num_nodes, 1.f);
    chain.num_nodes = 13;
    std::fill_n(chain.path_prob, chain.num_nodes, 1.f);
    using kimi::spec_boost::spec_horizon_continuation;
    if (kimi::spec_boost::spec_horizon_cost_is_default() && KIMI_TREE_DEEP_CHAIN_MAX_ROWS >= 13) {
        CHECK(spec_horizon_continuation(base, chain, block, true) == 12, "13 rows launch the 16-row graph");
        CHECK(spec_horizon_continuation(base, chain, block, false) == 13, "dynamic rows reach depth 12");
    }
    if (kimi::spec_boost::spec_horizon_cost_is_default() && KIMI_TREE_DEEP_CHAIN_MAX_ROWS >= 10) {
        chain.num_nodes = 10;
        chain.path_prob[8] = .8f;
        chain.path_prob[9] = .02f;
        CHECK(spec_horizon_continuation(base, chain, block, false) == 9, "profitable ninth row");
        CHECK(!spec_horizon_continuation(base, chain, block, true), "static ninth row pays for ten");
        chain.num_nodes = 8;
        CHECK(!kimi::spec_boost::continuation_pays(base, chain, 8, true), "unprofitable second pass");
        chain.num_nodes = 10;
    }
    std::fill(chain.path_prob + base.num_nodes, chain.path_prob + chain.num_nodes, 0.f);
    for (bool buckets : {false, true})
        CHECK(spec_horizon_continuation(base, chain, block, buckets) == 0, "weak tail displaced incumbent");
}
#endif

}  // namespace

int main() {
#if KIMI_TREE_DEEP_CHAIN
    test_deep_prior();
    test_deep_chain_candidates();
#endif
    test_observe_step();
    test_per_sequence_scope();
    test_engine_wide_scope_is_history_dependent();
    test_short_request_runs_on_prior();
    test_engine_table();
    test_prior_selection();
    test_early_refit_trigger();
    test_early_refit_stability();
    if (g_fail) {
        std::printf("test_irls_host: %d check(s) FAILED\n", g_fail);
        return 1;
    }
    std::printf("test_irls_host: all checks passed\n");
    return 0;
}
