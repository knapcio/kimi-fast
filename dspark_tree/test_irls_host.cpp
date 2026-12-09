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
//
// Build: make -C dspark_tree test_irls_host                (CUDA headers from CUDA_HOME)
//        make -C dspark_tree test_irls_host HOST_STUBS=1   (no CUDA toolkit required)
#include "kimi_dspark_tree.h"
#include "dspark_margin_math.cuh"
#include "seq_irls.hpp"
#include "spec_horizon.hpp"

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
    CHECK(a.refits == 1u, "125 observed steps must refit once, got %u", a.refits);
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
    std::printf("[4] a request shorter than one refit interval runs on the prior\n");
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
    CHECK(learning.refits == 0u, "refit inside a %zu-step request", s.size());
    CHECK(s == f, "a sub-interval request differs from the frozen prior");
    std::printf("  %zu steps, 0 refits, identical to the frozen prior\n", s.size());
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
    table.reset(3u);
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

}  // namespace

int main() {
    test_observe_step();
    test_per_sequence_scope();
    test_engine_wide_scope_is_history_dependent();
    test_short_request_runs_on_prior();
    test_engine_table();
    if (g_fail) {
        std::printf("test_irls_host: %d check(s) FAILED\n", g_fail);
        return 1;
    }
    std::printf("test_irls_host: all checks passed\n");
    return 0;
}
