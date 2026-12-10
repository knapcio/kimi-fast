// test_spec_horizon_host.cpp — Host-only unit tests for the C=1 adaptive verify horizon and the
// SAM-Grace fusion / feedback fixes.
//
//   1. SAM fusion: a consensus boost of a shared parent re-scores its existing descendants before
//      best-first selection, and the output tree reports which rows SAM introduced.
//   2. SAM feedback: the acceptance EMA counts only committed rows that SAM introduced.
//   3. Adaptive horizon: low-confidence early exit, path-gated deep extension, legacy equivalence
//      of the confidence-gated path, and strict clamping to the remaining context / max_tokens.
//   4. Cost model: the default decision table is unchanged (golden fingerprint) and only row_ms / step_ms matters.
//
// Build: make -C spec_boost_v7 test_spec_horizon_host                (CUDA headers from CUDA_HOME)
//        make -C spec_boost_v7 test_spec_horizon_host HOST_STUBS=1   (no CUDA toolkit required)
// test_spec_horizon_host always tests the frozen default model (built without EXTRA_CXXFLAGS).
// test_spec_horizon_selected_host is the same source built with EXTRA_CXXFLAGS and KIMI_HORIZON_TEST_SELECTED_MODEL=1:
// it checks the cost model selected for the engine (startup bits, policies, ratio invariance) and runs the
// default-width tests only when that model is the default one.
// Offline decision table for another cost model (no tests run):
//        ./test_spec_horizon_host --table STEP_MS ROW_MS [TURBO_STEP_MS TURBO_ROW_MS]
#include "kimi_spec_boost_v7.h"
#include "spec_horizon.hpp"
#if KIMI_TREE_D2_SIBLING
#include "../dspark_tree/d2_sibling.h"
#endif

#ifndef KIMI_HORIZON_TEST_SELECTED_MODEL
#define KIMI_HORIZON_TEST_SELECTED_MODEL 0
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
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

using kimi::spec_boost::SpecHorizonPolicy;
using kimi::spec_boost::spec_horizon_policy_for_cost;
using kimi::spec_boost::spec_horizon_row_cap;
using kimi::spec_boost::spec_horizon_rows;
using kimi::spec_boost::spec_horizon_turbo_edv_policy;

// Appends node (token, parent, draft_prob) to t and keeps depths / ancestor_mask / path_prob valid.
uint32_t add_node(DSparkDraftTree& t, uint32_t token, int32_t parent, float draft_prob) {
    const uint32_t i = t.num_nodes++;
    t.tokens[i] = token;
    t.parents[i] = parent;
    t.draft_prob[i] = draft_prob;
    if (parent < 0) {
        t.depths[i] = 0u;
        t.ancestor_mask[i] = 1u;
        t.path_prob[i] = 1.0f;
    } else {
        t.depths[i] = t.depths[parent] + 1u;
        t.ancestor_mask[i] = t.ancestor_mask[parent] | (1u << i);
        t.path_prob[i] = t.path_prob[parent] * draft_prob;
    }
    return i;
}

int32_t find_child(const DSparkDraftTree& t, int32_t parent, uint32_t token) {
    for (uint32_t i = 1u; i < t.num_nodes; i++) {
        if (t.parents[i] == parent && t.tokens[i] == token) return int32_t(i);
    }
    return -1;
}

#if KIMI_TREE_D2_SIBLING
void test_d2_sibling() {
    static_assert(sizeof(DSparkDraftTree) == 684, "C ABI tree size");
    static_assert(sizeof(void*) != 8 || sizeof(DSparkDraftConfig) == 80, "64-bit C ABI config size");
    using namespace kimi::dspark;
    const auto run = [](float p1, float p2, uint32_t cap, bool want_leaf) {
        DSparkDraftTree t{};
        add_node(t, 11u, -1, 1.f);
        add_node(t, 13u, 0, std::min(p1, .9999f));
        t.expected_accepted = t.path_prob[1];
        t.parent_top1_tok[0] = 13u;
        t.step_conf[0] = p1;
        const float alt_path = t.path_prob[1] * .001f;
        const uint32_t tokens[] = {17u, 0u};
        const float probs[] = {std::min(p2, .9999f), .001f};
        const bool added = reserve_d2_pair(t, cap, 1u, p1, p2, tokens, probs);
        CHECK(added == want_leaf && t.num_nodes == (want_leaf ? 4u : 2u), "p1=%g p2=%g cap=%u rows=%u", p1, p2, cap, t.num_nodes);
        if (!added) {
            return;
        }
        CHECK(d2_verified_row(t, 1u) == 3u && t.parents[3] == 1 && t.depths[3] == 2u && t.ancestor_mask[3] == 11u &&
              t.tokens[3] == 0u && t.path_prob[3] == alt_path && t.draft_prob[3] == .001f &&
              t.expected_accepted == (t.path_prob[1] + t.path_prob[2]) + alt_path, "invalid sibling metadata");
        SpecHorizonPolicy policy{};
        policy.default_rows = 4;
        policy.low_conf = 0.f;
        policy.static_buckets = false;
        CHECK(spec_horizon_rows(t, true, cap, policy) == 3u, "dynamic verify should save one paid row");
        policy.static_buckets = true;
        CHECK(spec_horizon_rows(t, true, cap, policy) == 4u, "static verify should keep the sibling in its paid bucket");
        t.num_nodes = 3u;
        CHECK(d2_verified_row(t, 1u) == 0u, "trimmed sibling reported as verified");
    };
    run(.99998f, kD2P2Lo, 4u, .99998f >= kD2MinP1);
    run(kD2MinP1, kD2P2Lo, 4u, true);
    run(1.f, kD2P2Hi, 4u, true);
    run(std::nextafter(kD2MinP1, -1.f), kD2P2Lo, 4u, false);
    run(1.f, std::nextafter(kD2P2Lo, -1.f), 4u, false);
    run(1.f, std::nextafter(kD2P2Hi, 2.f), 4u, false);
    run(1.f, kD2P2Hi, 3u, false);
    run(1.f, std::numeric_limits<float>::quiet_NaN(), 4u, false);
}
#endif

// ---------------------------------------------------------------------------------------------
// 1. SAM fusion: parent boost re-scores descendants; sam_node_mask marks SAM-only rows.
// ---------------------------------------------------------------------------------------------
constexpr uint32_t kRoot = 7u, kA = 100u, kB = 200u, kA1 = 101u, kB1 = 201u, kSam = 150u;

// DSpark tree:  root -> A (0.50) -> A1 (0.80)     path(A1) = 0.400
//               root -> B (0.45) -> B1 (0.95)     path(B1) = 0.4275
// SAM agrees on root -> A (consensus boost to ~0.71) and proposes A -> 150. After the boost,
// path(A1) is ~0.57 > path(B) = 0.45 > path(B1): with a 5-row budget the fresh ranking keeps A1
// and drops B1. A stale descendant score (0.400 < 0.4275) would keep B1 and drop A1.
DSparkDraftTree make_shared_parent_tree() {
    DSparkDraftTree t{};
    add_node(t, kRoot, -1, 1.0f);
    const uint32_t a = add_node(t, kA, 0, 0.50f);
    const uint32_t b = add_node(t, kB, 0, 0.45f);
    add_node(t, kA1, int32_t(a), 0.80f);
    add_node(t, kB1, int32_t(b), 0.95f);
    t.root_kv_len = 64u;
    t.beam_passes_used = 1u;
    for (uint32_t d = 0u; d < DSPARK_BLOCK_SIZE; d++) t.step_conf[d] = 0.6f;
    return t;
}

void test_sam_parent_boost_rescores_descendants() {
    std::printf("[TEST] SAM fusion: parent consensus boost re-scores existing descendants\n");
    SamGraceCtx* sam = nullptr;
    CHECK(sam_grace_init(nullptr, &sam) == KIMI_FAST_OK && sam, "sam_grace_init failed");
    if (!sam) return;
    // Session history: the 6-token context followed by root -> A -> 150 (match length 7 at root).
    const std::vector<uint32_t> hist = {11u, 12u, 13u, 14u, 15u, 16u, kRoot, kA, kSam};
    CHECK(sam_grace_ingest_session(sam, hist.data(), uint32_t(hist.size())) == KIMI_FAST_OK, "ingest failed");
    const uint32_t tail[] = {11u, 12u, 13u, 14u, 15u, 16u};

    DSparkDraftTree t = make_shared_parent_tree();
    SamFuseStats fs{};
    CHECK(sam_grace_fuse_tree(sam, tail, 6u, 5u, 1u, &t, nullptr, &fs) == KIMI_FAST_OK, "fuse failed");
    CHECK(t.num_nodes == 5u, "fused tree has %u rows, want 5", t.num_nodes);
    const int32_t a = find_child(t, 0, kA);
    const int32_t a1 = (a >= 0) ? find_child(t, a, kA1) : -1;
    const int32_t s = (a >= 0) ? find_child(t, a, kSam) : -1;
    const int32_t b = find_child(t, 0, kB);
    const int32_t b1 = (b >= 0) ? find_child(t, b, kB1) : -1;
    CHECK(a >= 0 && s >= 0, "SAM branch root->A->150 missing (A=%d, 150=%d)", a, s);
    CHECK(a1 >= 0, "boosted parent's descendant A1 was dropped (stale descendant score)");
    CHECK(b >= 0 && b1 < 0, "B1 (0.4275) outranked the re-scored A1 (B=%d, B1=%d)", b, b1);
    if (a >= 0 && a1 >= 0) {
        CHECK(t.draft_prob[a] > 0.70f && t.draft_prob[a] < 0.75f, "A boost %.4f", t.draft_prob[a]);
        CHECK(std::fabs(t.path_prob[a1] - t.path_prob[a] * 0.80f) < 1e-6f,
              "A1 path %.4f != A path * 0.80", t.path_prob[a1]);
        CHECK(t.path_prob[a1] > 0.55f, "A1 path %.4f, want > 0.55 (was 0.40 before the boost)", t.path_prob[a1]);
    }
    // Only the SAM-introduced row carries a mask bit; the consensus row A stays DSpark-origin.
    CHECK(s >= 0 && fs.sam_node_mask == (1u << uint32_t(s)),
          "sam_node_mask 0x%x, want only row %d", fs.sam_node_mask, s);
    CHECK(fs.sam_nodes_added == 1u && fs.stitched_nodes == 0u, "stats added=%u stitched=%u",
          fs.sam_nodes_added, fs.stitched_nodes);
    for (uint32_t i = 1u; i < t.num_nodes; i++) {
        CHECK(t.parents[i] >= 0 && uint32_t(t.parents[i]) < i, "row %u not topological", i);
    }

    // Deep boost: descendants two levels below the boosted node are refreshed too, so a boosted
    // grandchild chain still outranks a competitor that only beat its stale score.
    DSparkDraftTree d{};
    add_node(d, kRoot, -1, 1.0f);
    const uint32_t da = add_node(d, kA, 0, 0.50f);
    const uint32_t da1 = add_node(d, kA1, int32_t(da), 0.90f);   // 0.450 stale
    add_node(d, 102u, int32_t(da1), 0.90f);                      // 0.405 stale
    const uint32_t db = add_node(d, kB, 0, 0.47f);
    add_node(d, kB1, int32_t(db), 0.92f);                        // 0.4324
    for (uint32_t k = 0u; k < DSPARK_BLOCK_SIZE; k++) d.step_conf[k] = 0.6f;
    SamFuseStats dfs{};
    CHECK(sam_grace_fuse_tree(sam, tail, 6u, 5u, 1u, &d, nullptr, &dfs) == KIMI_FAST_OK, "deep fuse failed");
    const int32_t ga = find_child(d, 0, kA);
    const int32_t ga1 = (ga >= 0) ? find_child(d, ga, kA1) : -1;
    const int32_t ga2 = (ga1 >= 0) ? find_child(d, ga1, 102u) : -1;
    CHECK(ga2 >= 0, "grandchild of the boosted node lost to a stale-score competitor");
    sam_grace_free(sam);
}

void test_sam_bypass_mask() {
    std::printf("[TEST] SAM bypass: every non-root row is SAM-origin\n");
    SamGraceCtx* sam = nullptr;
    CHECK(sam_grace_init(nullptr, &sam) == KIMI_FAST_OK && sam, "sam_grace_init failed");
    if (!sam) return;
    std::vector<uint32_t> hist;
    for (uint32_t rep = 0u; rep < 3u; rep++) {
        for (uint32_t k = 0u; k < 24u; k++) hist.push_back(300u + k);
    }
    sam_grace_ingest_session(sam, hist.data(), uint32_t(hist.size()));
    DSparkDraftTree t{};
    SamFuseStats fs{};
    uint32_t bypassed = 0u;
    CHECK(sam_grace_try_bypass(sam, hist.data(), 10u, 310u, 128u, 8u, 1u, &t, nullptr, &fs, &bypassed) ==
          KIMI_FAST_OK, "bypass failed");
    CHECK(bypassed == 1u && t.num_nodes >= 3u, "no bypass on a 3x repeated span (rows %u)", t.num_nodes);
    const uint32_t want = ((1u << t.num_nodes) - 1u) & ~1u;
    CHECK(fs.sam_node_mask == want, "bypass mask 0x%x, want 0x%x", fs.sam_node_mask, want);
    sam_grace_free(sam);
}

// ---------------------------------------------------------------------------------------------
// 2. SAM feedback attribution.
// ---------------------------------------------------------------------------------------------
void test_sam_path_attribution() {
    std::printf("[TEST] SAM feedback: only committed SAM-introduced rows count as SAM hits\n");
    uint32_t prop = 0u, acc = 0u;
    // Rows 1..3 DSpark, rows 4..5 SAM (mask 0b110000). DSpark path 0 -> 1 -> 2 accepted.
    const uint32_t dspark_path[] = {0u, 1u, 2u};
    sam_grace_count_path_hits(0x30u, 6u, dspark_path, 2u, &prop, &acc);
    CHECK(prop == 2u && acc == 0u, "DSpark-only acceptance credited to SAM (prop %u acc %u)", prop, acc);
    // Stitched SAM rows below a DSpark parent: 0 -> 1 (DSpark) -> 4 -> 5 (SAM).
    const uint32_t mixed_path[] = {0u, 1u, 4u, 5u};
    sam_grace_count_path_hits(0x30u, 6u, mixed_path, 3u, &prop, &acc);
    CHECK(prop == 2u && acc == 2u, "mixed path prop %u acc %u, want 2/2", prop, acc);
    // A max_tokens cut commits only the first two drafted rows.
    sam_grace_count_path_hits(0x30u, 6u, mixed_path, 2u, &prop, &acc);
    CHECK(prop == 2u && acc == 1u, "truncated path prop %u acc %u, want 2/1", prop, acc);
    // Root bit, bits of trimmed rows (>= num_nodes) and out-of-range path entries are ignored.
    const uint32_t odd_path[] = {0u, 3u, 9u};
    sam_grace_count_path_hits(0xFFFFFFFFu, 4u, odd_path, 2u, &prop, &acc);
    CHECK(prop == 3u && acc == 1u, "masking prop %u acc %u, want 3/1", prop, acc);
    sam_grace_count_path_hits(0u, 6u, mixed_path, 3u, &prop, &acc);
    CHECK(prop == 0u && acc == 0u, "empty mask prop %u acc %u", prop, acc);
    sam_grace_count_path_hits(0x30u, 6u, nullptr, 3u, &prop, &acc);
    CHECK(prop == 2u && acc == 0u, "null path prop %u acc %u", prop, acc);

    SamGraceCtx* sam = nullptr;
    CHECK(sam_grace_init(nullptr, &sam) == KIMI_FAST_OK && sam, "sam_grace_init failed");
    if (!sam) return;
    const float e0 = sam_grace_ema_acceptance(sam);
    // The pre-fix attribution credited min(n_draft, sam_prop) = 1 here and raised the EMA.
    sam_grace_observe_path(sam, 0x20u, 6u, dspark_path, 2u);
    const float e1 = sam_grace_ema_acceptance(sam);
    CHECK(std::fabs(e1 - 0.85f * e0) < 1e-6f, "EMA %.5f after a SAM miss, want %.5f", e1, 0.85f * e0);
    // No verified SAM row: EMA untouched.
    sam_grace_observe_path(sam, 0u, 6u, dspark_path, 2u);
    CHECK(sam_grace_ema_acceptance(sam) == e1, "EMA moved without SAM rows");
    sam_grace_observe_path(sam, 0x30u, 6u, mixed_path, 3u);
    const float e2 = sam_grace_ema_acceptance(sam);
    CHECK(std::fabs(e2 - (0.85f * e1 + 0.15f)) < 1e-6f, "EMA %.5f after a full SAM hit", e2);
    sam_grace_free(sam);
}

// ---------------------------------------------------------------------------------------------
// 3. Adaptive horizon.
// ---------------------------------------------------------------------------------------------
// Verbatim v1.2.0 KimiEngine::choose_verify_budget (before the adaptive horizon).
uint32_t legacy_budget(const DSparkDraftTree& tree, bool has_confidence) {
    const auto valid = [](float p) { return p >= 0.0f && p <= 1.0f; };
    if (!has_confidence || !valid(tree.step_conf[0])) return 6;
    if (tree.step_conf[0] < 0.35f) return 4;
    if (!valid(tree.step_conf[1]) || !valid(tree.step_conf[2]) ||
        tree.step_conf[0] * tree.step_conf[1] * tree.step_conf[2] < 0.80f) return 6;
    constexpr float row_ms = 7.0f;
    float step_ms = 94.6f;
    float tokens = 1.0f;
    const uint32_t nodes = std::min(tree.num_nodes, 12u);
    for (uint32_t i = 1; i < std::min(nodes, 6u); ++i) {
        if (!valid(tree.path_prob[i])) return 6;
        tokens += tree.path_prob[i];
    }
    uint32_t cap = 6;
    while (cap < nodes) {
        float gain = 0.0f;
        for (uint32_t i = cap; i < std::min(cap + 2, nodes); ++i) {
            if (!valid(tree.path_prob[i])) return cap;
            gain += tree.path_prob[i];
        }
        if (gain * step_ms <= tokens * (2 * row_ms)) break;
        cap += 2;
        tokens += gain;
        step_ms += 2 * row_ms;
    }
    return cap;
}

// Best-first-ordered tree from a list of path probabilities (row 0 = root).
DSparkDraftTree tree_from_paths(const std::vector<float>& paths, float c0, float c1, float c2) {
    DSparkDraftTree t{};
    t.beam_passes_used = 1u;
    t.num_nodes = uint32_t(paths.size());
    for (uint32_t i = 0u; i < t.num_nodes; i++) {
        t.tokens[i] = 1000u + i;
        t.parents[i] = (i == 0u) ? -1 : 0;
        t.path_prob[i] = paths[i];
        t.draft_prob[i] = paths[i];
    }
    t.step_conf[0] = c0;
    t.step_conf[1] = c1;
    t.step_conf[2] = c2;
    for (uint32_t d = 3u; d < DSPARK_BLOCK_SIZE; d++) t.step_conf[d] = c2;
    return t;
}

void test_horizon_conf_floor() {
    // Use fixed costs so the boundary cases also run in alternative cost-model builds.
    auto p = spec_horizon_policy_for_cost(94.6f, 7.0f);
    p.static_buckets = false;
    DSparkDraftTree chain{};
    chain.beam_passes_used = 1u;
    chain.step_conf[0] = .2f;
    add_node(chain, 1000u, -1, 1.f);
    add_node(chain, 1001u, 0, .04f);
    add_node(chain, 1002u, 1, .05f);
    const auto chain_rows = [&] { return spec_horizon_rows(chain, true, 12u, p); };
    CHECK(chain_rows() == (KIMI_HORIZON_CONF_FLOOR ? 1u : 4u), "short weak chain chose %u", chain_rows());
    chain.path_prob[2] = std::numeric_limits<float>::quiet_NaN();
    CHECK(chain_rows() == 4u, "short chain with unknown suffix chose %u", chain_rows());
    auto t = tree_from_paths({1.f, .04f, .02f, .01f}, .2f, .8f, .8f);
    const auto rows = [&] { return spec_horizon_rows(t, true, 4u, p); };
    const uint32_t root_only = KIMI_HORIZON_CONF_FLOOR ? 1u : 3u;
    CHECK(rows() == root_only, "weak root chose %u", rows());
    for (uint32_t cap = 1u; cap <= 4u; ++cap)
        CHECK(spec_horizon_rows(t, true, cap, p) == std::min(cap, root_only), "weak root cap %u", cap);
    p.static_buckets = true;
    CHECK(rows() == 4u, "static tree root uses the four-row bucket");
    p.static_buckets = false;
    t.beam_passes_used = 0u;
    CHECK(rows() == 3u, "SAM bypass has no DSpark root probability");
    t.beam_passes_used = 2u;
    CHECK(spec_horizon_rows(t, false, 4u, p) == 4u, "missing confidence head");
    t.step_conf[0] = std::numeric_limits<float>::quiet_NaN();
    CHECK(rows() == 4u, "invalid confidence head");
    t.step_conf[0] = .2f;
    // A likely grandchild behind a weak root still has low cumulative survival.
    t.parents[2] = 1;
    t.draft_prob[2] = .5f;
    CHECK(rows() == root_only, "grandchild counted as a root proposal");
    t.path_prob[1] = t.draft_prob[1] = std::nextafter(.30f, 0.f);
    t.draft_prob[2] = t.path_prob[2] / t.path_prob[1];
    CHECK(rows() == (KIMI_HORIZON_CONF_FLOOR ? 2u : 3u), "retain useful first child");
    for (float q : {.30f, .31f, -1.f, std::numeric_limits<float>::quiet_NaN()}) {
        // This root sibling lies beyond the capped verify prefix.
        t.parents[4] = 0;
        t.draft_prob[4] = t.path_prob[4] = q;
        t.num_nodes = 5u;
        CHECK(rows() == 3u, "strong or invalid root sibling ignored (q=%g)", double(q));
    }
}

void test_horizon_early_exit() {
    std::printf("[TEST] Horizon: low-confidence early exit (floor M=3, cost-model guarded)\n");
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const auto healthy = tree_from_paths({1.f, .7f, .5f, .4f, .3f, .25f, .2f, .15f}, .6f, .6f, .6f);
    CHECK(spec_horizon_rows(healthy, true, 16u) == 6u, "healthy tree should stay at M=6");
    CHECK(spec_horizon_rows(healthy, false, 16u) == 6u, "no confidence head -> M=6");
    auto t = healthy;
    t.step_conf[0] = nan;
    CHECK(spec_horizon_rows(t, true, 16u) == 6u, "NaN step_conf -> M=6");

    // Static graph buckets ({4,6,8,10,12}) vs dynamic DSA (exact row counts):
    SpecHorizonPolicy dyn{};
    dyn.static_buckets = false;

    // Astra regression case: single weak trailing row (0.08) with row4=0.13 >= 0.12.
    // On static buckets M=5 shares the M=6 graph (0 ms saved) -> keep M=6!
    // On dynamic DSA M=5 saves 1 * row_ms -> exit to M=5.
    t = tree_from_paths({1.f, .60f, .40f, .25f, .13f, .08f}, .6f, .6f, .6f);
    CHECK(spec_horizon_rows(t, true, 16u) == 6u, "static bucket must not drop M=6->5 for 0 ms saved, got %u",
          spec_horizon_rows(t, true, 16u));
    CHECK(spec_horizon_rows(t, true, 16u, dyn) == 5u, "dynamic DSA exits M=6->5, got %u",
          spec_horizon_rows(t, true, 16u, dyn));

    // Weak depth-1 confidence -> M=4 on static buckets (M=3 shares the M=4 graph); dynamic DSA exits to M=3.
    t = tree_from_paths({1.f, .3f, .2f, .15f, .1f, .08f}, .2f, .5f, .5f);
    CHECK(spec_horizon_rows(t, true, 16u) == 4u, "low conf with row3=0.15 -> M=4, got %u",
          spec_horizon_rows(t, true, 16u));
    t = tree_from_paths({1.f, .3f, .2f, .05f, .04f, .03f}, .2f, .5f, .5f);
    CHECK(spec_horizon_rows(t, true, 16u) == 4u, "static bucket low conf row3=0.05 stays M=4, got %u",
          spec_horizon_rows(t, true, 16u));
    CHECK(spec_horizon_rows(t, true, 16u, dyn) == 3u, "dynamic DSA low conf row3=0.05 -> M=3, got %u",
          spec_horizon_rows(t, true, 16u, dyn));

    // Confident head but a thin tail: rows 4 and 5 (0.10, 0.08) are BOTH weak -> drops to M=4 on both modes.
    t = tree_from_paths({1.f, .6f, .4f, .25f, .10f, .08f, .05f}, .6f, .6f, .6f);
    CHECK(spec_horizon_rows(t, true, 16u) == 4u, "thin tail static -> M=4, got %u", spec_horizon_rows(t, true, 16u));
    CHECK(spec_horizon_rows(t, true, 16u, dyn) == 4u, "thin tail dyn -> M=4, got %u", spec_horizon_rows(t, true, 16u, dyn));
    // Capped 5-row candidate at row_cap=5: dropping a weak 5th row (0.05) moves bucket 6 -> bucket 4!
    t = tree_from_paths({1.f, .60f, .40f, .25f, .05f}, .6f, .6f, .6f);
    CHECK(spec_horizon_rows(t, true, 5u) == 4u, "capped 5-row static tree must drop weak 5th row -> M=4, got %u",
          spec_horizon_rows(t, true, 5u));
    CHECK(spec_horizon_rows(t, true, 5u, dyn) == 4u, "capped 5-row dyn tree must drop weak 5th row -> M=4, got %u",
          spec_horizon_rows(t, true, 5u, dyn));

    // Static tree graphs still launch four rows. Exact DSA rows can reach the weak-root floor.
    t = tree_from_paths({1.f, .05f, .04f, .03f, .02f, .01f}, .6f, .6f, .6f);
    CHECK(spec_horizon_rows(t, true, 16u) == 4u, "static floor M=4, got %u", spec_horizon_rows(t, true, 16u));
    CHECK(spec_horizon_rows(t, true, 16u, dyn) == (KIMI_HORIZON_CONF_FLOOR ? 1u : 3u), "dynamic weak-root floor");
    // A strong later row blocks the exit (only a suffix of weak rows may be dropped).
    t = tree_from_paths({1.f, .6f, .5f, .4f, .05f, .30f}, .6f, .6f, .6f);
    CHECK(spec_horizon_rows(t, true, 16u) == 6u, "strong last row must keep M=6");
    // Cost-model guard: with nearly free rows the exit is refused even for weak rows.
    SpecHorizonPolicy cheap{};
    cheap.row_ms = 0.5f;
    t = tree_from_paths({1.f, .6f, .4f, .25f, .10f, .08f}, .6f, .6f, .6f);
    CHECK(spec_horizon_rows(t, true, 16u, cheap) == 6u, "cheap rows must not exit early");
    // Missing rows (small tree) keep the default budget so recycling / SAM fusion can fill it.
    t = tree_from_paths({1.f, .05f, .04f}, .6f, .6f, .6f);
    CHECK(spec_horizon_rows(t, true, 16u) == 6u, "3-row tree keeps the 6-row budget");
    // Invalid probabilities disable the exit.
    t = tree_from_paths({1.f, .6f, .4f, .25f, nan, .08f}, .6f, .6f, .6f);
    CHECK(spec_horizon_rows(t, true, 16u) == 6u, "NaN row must not trigger an exit");
}

void test_horizon_deep_extend() {
    std::printf("[TEST] Horizon: path-gated deep extension, floor and M<=12 ceiling\n");
    // Confidence product 0.343 < 0.80 (v1.2 stays at 6); row 5 survival 0.60 opens extension.
    // tokens(6) = 4.85: rows 6-7 gain 1.05 (extend), 8-9 gain 0.85 (extend), 10-11 gain 0.65 (stop).
    const auto t = tree_from_paths({1.f, .9f, .85f, .8f, .7f, .6f, .55f, .5f, .45f, .4f, .35f, .3f, .25f},
                                   .7f, .7f, .7f);
    CHECK(legacy_budget(t, true) == 6u, "legacy reference changed");
    CHECK(spec_horizon_rows(t, true, 16u) == 10u, "path-gated extension -> M=10, got %u",
          spec_horizon_rows(t, true, 16u));
    // Below the entry threshold the path gate stays closed.
    const auto closed = tree_from_paths({1.f, .6f, .5f, .45f, .4f, .3f, .3f, .3f}, .7f, .7f, .7f);
    CHECK(spec_horizon_rows(closed, true, 16u) == 6u, "row5=0.30 must not open extension");
    // Low confidence never extends.
    auto low = t;
    low.step_conf[0] = 0.3f;
    CHECK(spec_horizon_rows(low, true, 16u) == 4u, "low confidence must not extend");
    // Floor: a pair whose best row is below 0.22 stops extension even when rows are cheap.
    SpecHorizonPolicy cheap{};
    cheap.row_ms = 0.5f;
    const auto weak_pair = tree_from_paths({1.f, .9f, .85f, .8f, .7f, .6f, .21f, .2f, .5f}, .95f, .95f, .95f);
    CHECK(spec_horizon_rows(weak_pair, true, 16u, cheap) == 6u, "floor 0.22 ignored");
    // Odd final row on dynamic DSA pays 1 * row_ms (accepted), whereas static bucket pays 2 * row_ms (rejected).
    // tokens(6) = 3.50, step_ms = 94.6: 1*row_ms needs gain > 3.5*7/94.6 = 0.259; 2*row_ms needs gain > 0.518.
    const auto odd7 = tree_from_paths({1.f, .6f, .55f, .5f, .45f, .4f, .40f}, .95f, .95f, .95f);
    SpecHorizonPolicy dyn{};
    dyn.static_buckets = false;
    CHECK(spec_horizon_rows(odd7, true, 16u) == 6u, "static odd 7th row (0.40) rejected under 2-row bucket");
    CHECK(spec_horizon_rows(odd7, true, 16u, dyn) == 7u, "dynamic DSA odd 7th row (0.40) accepted under 1-row cost");
    // 8-row input capped at row_cap=7 on dynamic DSA must price only row 6 (1 * row_ms), not rows 6..7.
    const auto cap7_from8 = tree_from_paths({1.f, .6f, .55f, .5f, .45f, .4f, .40f, .01f}, .95f, .95f, .95f);
    CHECK(spec_horizon_rows(cap7_from8, true, 7u, dyn) == 7u,
          "dynamic DSA 8-row tree capped at 7 must price 7th row alone -> M=7");
    CHECK(spec_horizon_rows(cap7_from8, true, 7u) == 6u,
          "static 8-row tree capped at 7 still pays bucket 8 -> M=6");

    // Ceiling: never beyond M=12, even with a 16-row, near-certain tree and free rows.
    std::vector<float> sure(16u, 0.99f);
    sure[0] = 1.0f;
    const auto deep = tree_from_paths(sure, .99f, .99f, .99f);
    CHECK(spec_horizon_rows(deep, true, 16u, cheap) == 12u, "ceiling M=12, got %u",
          spec_horizon_rows(deep, true, 16u, cheap));
}

void test_horizon_caps() {
    std::printf("[TEST] Horizon: strict clamps to tree budget, context and max_tokens\n");
    const auto t = tree_from_paths({1.f, .9f, .85f, .8f, .7f, .6f, .55f, .5f, .45f, .4f, .35f, .3f, .25f},
                                   .95f, .95f, .95f);
    const uint32_t free_m = spec_horizon_rows(t, true, 16u);
    CHECK(free_m >= 8u && free_m <= 12u, "unclamped deep tree M=%u", free_m);
    for (uint32_t cap = 0u; cap <= 20u; cap++) {
        const uint32_t m = spec_horizon_rows(t, true, cap);
        CHECK(m >= 1u && m <= std::max(cap, 1u) && m <= free_m,
              "row_cap %u -> M=%u (free %u)", cap, m, free_m);
        if (cap == 0u || (cap & 1u) == 0u || cap >= free_m) {
            CHECK(m == std::max(1u, std::min(free_m, cap)),
                  "even/uncapped row_cap %u -> M=%u (free %u)", cap, m, free_m);
        }
        SpecHorizonPolicy dyn{};
        dyn.static_buckets = false;
        const uint32_t md = spec_horizon_rows(t, true, cap, dyn);
        CHECK(md == std::max(1u, std::min(free_m, cap)),
              "dyn row_cap %u -> M=%u (free %u)", cap, md, free_m);
        const auto lowt = tree_from_paths({1.f, .3f, .2f, .05f, .04f, .03f}, .2f, .5f, .5f);
        CHECK(spec_horizon_rows(lowt, true, cap) == std::max(1u, std::min(4u, cap)),
              "row_cap %u on static early exit", cap);
        CHECK(spec_horizon_rows(lowt, true, cap, dyn) == std::max(1u, std::min(3u, cap)),
              "row_cap %u on dynamic early exit", cap);
    }
    // spec_horizon_row_cap: tree budget, remaining positions, pre-DSA window and max_tokens.
    CHECK(spec_horizon_row_cap(12u, 100u, 1u << 20, 2048u, 0u) == 12u, "budget");
    CHECK(spec_horizon_row_cap(12u, 2040u, 1u << 20, 2048u, 0u) == 8u, "pre-DSA window");
    CHECK(spec_horizon_row_cap(12u, 2048u, 1u << 20, 2048u, 0u) == 12u, "past the pre-DSA window");
    CHECK(spec_horizon_row_cap(16u, 4096u, 1u << 20, 2048u, 0u) == KIMI_MAX_DECODE_M, "dynamic DSA cap");
    CHECK(spec_horizon_row_cap(12u, 4090u, 4096u, 2048u, 0u) == 6u, "remaining context");
    CHECK(spec_horizon_row_cap(12u, 4096u, 4096u, 2048u, 0u) == 0u, "full context");
    CHECK(spec_horizon_row_cap(12u, 5000u, 4096u, 2048u, 0u) == 0u, "beyond context");
    CHECK(spec_horizon_row_cap(12u, 100u, 1u << 20, 2048u, 3u) == 3u, "remaining max_tokens");
    CHECK(spec_horizon_row_cap(12u, 100u, 1u << 20, 2048u, 1u) == 1u, "last token: no speculation");
    // Every (kv_len, max_tokens) pair: M never exceeds remaining positions or max_tokens.
    for (uint32_t kv = 4070u; kv <= 4100u; kv++) {
        for (uint32_t rem = 0u; rem <= 14u; rem++) {
            const uint32_t cap = spec_horizon_row_cap(12u, kv, 4096u, 2048u, rem);
            const uint32_t m = spec_horizon_rows(t, true, cap);
            const uint32_t room = (kv < 4096u) ? 4096u - kv : 0u;
            if (cap >= 2u) {
                CHECK(m <= room && (rem == 0u || m <= rem) && kv + m <= 4096u,
                      "kv %u rem %u -> M=%u", kv, rem, m);
            }
        }
    }
}

uint64_t g_rng = 0x9E3779B97F4A7C15ull;
float rnd() {
    g_rng ^= g_rng << 13; g_rng ^= g_rng >> 7; g_rng ^= g_rng << 17;
    return float(g_rng >> 40) * (1.0f / float(1u << 24));
}

void test_horizon_legacy_equivalence() {
    std::printf("[TEST] Horizon: v1.2 equivalence when no new rule fires (100k random trees)\n");
    uint32_t equal_cases = 0u, le_cases = 0u, bad_eq = 0u, bad_le = 0u, bad_range = 0u;
    for (uint32_t it = 0u; it < 100000u; it++) {
        const uint32_t n = 1u + uint32_t(rnd() * 15.99f);
        std::vector<float> paths(n);
        paths[0] = 1.0f;
        float p = 1.0f;
        for (uint32_t i = 1u; i < n; i++) {
            p *= 0.55f + 0.45f * rnd();
            paths[i] = p;
        }
        if (rnd() < 0.3f) std::sort(paths.begin() + 1, paths.end(), [](float a, float b) { return a > b; });
        const float c0 = rnd(), c1 = 0.5f + 0.5f * rnd(), c2 = 0.5f + 0.5f * rnd();
        const auto t = tree_from_paths(paths, c0, c1, c2);
        const uint32_t cap = 1u + uint32_t(rnd() * 15.99f);
        const uint32_t now = spec_horizon_rows(t, true, cap);
        const uint32_t old = std::min(cap, legacy_budget(t, true));
        if (now < 1u || now > cap || now > 12u) bad_range++;
        const bool path_gate = n >= 6u && paths[5] >= 0.35f;
        if (path_gate) continue;
        // Without the path gate the new rules (early exit, 0.22 floor) can only shrink M.
        le_cases++;
        if (now > old) bad_le++;
        // With every row >= 0.22 neither the exit nor the floor can fire: identical to v1.2.
        bool all_strong = true;
        for (uint32_t i = 1u; i < n; i++) all_strong = all_strong && paths[i] >= 0.22f;
        if (all_strong) {
            equal_cases++;
            if (now != old) bad_eq++;
        }
    }
    CHECK(bad_range == 0u, "%u results outside [1, min(cap, 12)]", bad_range);
    CHECK(bad_le == 0u, "%u / %u gate-closed trees grew beyond v1.2", bad_le, le_cases);
    CHECK(bad_eq == 0u, "%u / %u strong trees differ from v1.2", bad_eq, equal_cases);
    CHECK(equal_cases > 1000u && le_cases > 10000u, "weak coverage (eq %u, le %u)", equal_cases, le_cases);
}

// --turbo Foveated-EDV cost profile: the default policy is untouched, the EDV profile carries the fitted --turbo
// costs and break-even-scaled gates, extends where the default stops, trims less, and never grows a tree past its
// row cap or the M=12 ceiling. On 100k random trees it never verifies fewer rows than the default policy.
void test_horizon_turbo_edv() {
    std::printf("[TEST] Horizon: --turbo Foveated-EDV cost profile\n");
    const SpecHorizonPolicy def{};
    CHECK(def.step_ms == 94.6f && def.row_ms == 7.0f && def.exit_path_p == 0.12f && def.deep_entry_p == 0.35f &&
          def.deep_floor_p == 0.22f && def.default_rows == 6u && def.max_rows == 12u,
          "default policy changed (non---turbo horizon must stay bit-identical)");
    const SpecHorizonPolicy edv = spec_horizon_turbo_edv_policy();
    const float scale = (4.05f / 75.3f) / (7.0f / 94.6f);
    CHECK(edv.step_ms == 75.3f && edv.row_ms == 4.05f, "EDV costs %.2f / %.2f", edv.step_ms, edv.row_ms);
    CHECK(std::fabs(scale - 0.7268f) < 1e-3f, "gate scale %.4f", scale);
    CHECK(std::fabs(edv.exit_path_p - 0.12f * scale) < 1e-6f && std::fabs(edv.deep_entry_p - 0.35f * scale) < 1e-6f &&
          std::fabs(edv.deep_floor_p - 0.22f * scale) < 1e-6f,
          "EDV gates %.4f / %.4f / %.4f", edv.exit_path_p, edv.deep_entry_p, edv.deep_floor_p);
    CHECK(edv.default_rows == def.default_rows && edv.low_conf_rows == def.low_conf_rows &&
          edv.min_rows == def.min_rows && edv.max_rows == def.max_rows && edv.low_conf == def.low_conf &&
          edv.deep_conf == def.deep_conf && edv.static_buckets == def.static_buckets, "EDV changed a row shape");

    // Path gate 0.30: closed for the default (< 0.35), open for EDV (>= 0.254). tokens(6) = 3.65 at 75.3 ms:
    // rows 6-7 gain 0.48 (best 0.26 >= 0.160) > 3.65 * 8.1 / 75.3 = 0.393 -> M=8; rows 8-9 gain 0.33 < 4.13 * 8.1 /
    // 83.4 = 0.401 -> stop.
    const auto mid = tree_from_paths({1.f, .8f, .65f, .5f, .4f, .30f, .26f, .22f, .18f, .15f, .12f, .1f}, .7f, .7f, .7f);
    CHECK(spec_horizon_rows(mid, true, 16u) == 6u, "default must stay at M=6, got %u", spec_horizon_rows(mid, true, 16u));
    CHECK(spec_horizon_rows(mid, true, 16u, edv) == 8u, "EDV must extend to M=8, got %u",
          spec_horizon_rows(mid, true, 16u, edv));
    // The deep tree of test_horizon_deep_extend: default M=10, EDV goes to the M=12 ceiling.
    const auto deep = tree_from_paths({1.f, .9f, .85f, .8f, .7f, .6f, .55f, .5f, .45f, .4f, .35f, .3f, .25f},
                                      .7f, .7f, .7f);
    CHECK(spec_horizon_rows(deep, true, 16u, edv) == 12u, "EDV deep tree -> M=12, got %u",
          spec_horizon_rows(deep, true, 16u, edv));
    CHECK(spec_horizon_rows(deep, true, 10u, edv) == 10u, "EDV respects row_cap 10");
    // Thin tail: the default trims to M=4; EDV keeps M=6 (row 5 = 0.08 is below 0.087, but M=5 shares the M=6
    // graph, and row 4 = 0.10 is above the EDV exit gate).
    const auto thin = tree_from_paths({1.f, .6f, .4f, .25f, .10f, .08f, .05f}, .6f, .6f, .6f);
    CHECK(spec_horizon_rows(thin, true, 16u) == 4u, "default thin tail -> M=4");
    CHECK(spec_horizon_rows(thin, true, 16u, edv) == 6u, "EDV thin tail keeps M=6, got %u",
          spec_horizon_rows(thin, true, 16u, edv));
    // Low confidence and missing confidence behave as in the default policy.
    auto low = deep;
    low.step_conf[0] = 0.3f;
    CHECK(spec_horizon_rows(low, true, 16u, edv) == 4u, "EDV low confidence -> M=4");
    CHECK(spec_horizon_rows(deep, false, 16u, edv) == 6u, "EDV without confidence head -> M=6");

    uint32_t bad_range = 0u, fewer = 0u, more = 0u;
    for (uint32_t it = 0u; it < 100000u; it++) {
        const uint32_t n = 1u + uint32_t(rnd() * 15.99f);
        std::vector<float> paths(n);
        paths[0] = 1.0f;
        float p = 1.0f;
        for (uint32_t i = 1u; i < n; i++) {
            p *= 0.45f + 0.55f * rnd();
            paths[i] = p;
        }
        if (rnd() < 0.3f) std::sort(paths.begin() + 1, paths.end(), [](float a, float b) { return a > b; });
        const auto t = tree_from_paths(paths, rnd(), 0.5f + 0.5f * rnd(), 0.5f + 0.5f * rnd());
        const uint32_t cap = 1u + uint32_t(rnd() * 15.99f);
        for (bool static_buckets : {true, false}) {
            SpecHorizonPolicy d = def, e = edv;
            d.static_buckets = e.static_buckets = static_buckets;
            const uint32_t md = spec_horizon_rows(t, true, cap, d);
            const uint32_t me = spec_horizon_rows(t, true, cap, e);
            if (me < 1u || me > cap || me > 12u) bad_range++;
            fewer += (me < md) ? 1u : 0u;
            more += (me > md) ? 1u : 0u;
        }
    }
    CHECK(bad_range == 0u, "%u EDV results outside [1, min(cap, 12)]", bad_range);
    CHECK(fewer == 0u, "%u random trees verify fewer rows under EDV than under the default policy", fewer);
    CHECK(more > 1000u, "EDV profile rarely changes the horizon (%u / 200000)", more);
    std::printf("  EDV profile: %u / 200000 random (tree, cap, bucket mode) cases verify more rows, 0 fewer\n", more);
}

// ---------------------------------------------------------------------------------------------
// 4. Cost model: decision table fingerprint and offline tables.
// ---------------------------------------------------------------------------------------------
struct HorizonCase {
    DSparkDraftTree tree;
    uint32_t cap;
};

// Deterministic corpus: geometric chains (path_prob[i] = a^i) at four confidence levels and eight row caps, plus
// 20k random trees drawn like the legacy-equivalence test.
std::vector<HorizonCase> horizon_corpus() {
    std::vector<HorizonCase> cases;
    uint64_t s = 0x2545F4914F6CDD1Dull;
    const auto r = [&s]() {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        return float(s >> 40) * (1.0f / float(1u << 24));
    };
    for (uint32_t ai = 0u; ai < 40u; ai++) {
        std::vector<float> paths(16u, 1.0f);
        for (uint32_t i = 1u; i < 16u; i++) paths[i] = paths[i - 1u] * (0.20f + 0.02f * float(ai));
        for (float c : {0.2f, 0.5f, 0.75f, 0.95f}) {
            for (uint32_t cap : {16u, 12u, 8u, 7u, 6u, 5u, 4u, 3u}) {
                cases.push_back({tree_from_paths(paths, c, c, c), cap});
            }
        }
    }
    for (uint32_t it = 0u; it < 20000u; it++) {
        const uint32_t n = 1u + uint32_t(r() * 15.99f);
        std::vector<float> paths(n);
        paths[0] = 1.0f;
        float p = 1.0f;
        for (uint32_t i = 1u; i < n; i++) {
            p *= 0.45f + 0.55f * r();
            paths[i] = p;
        }
        if (r() < 0.3f) std::sort(paths.begin() + 1, paths.end(), [](float a, float b) { return a > b; });
        const float c0 = r(), c1 = 0.5f + 0.5f * r(), c2 = 0.5f + 0.5f * r();
        const uint32_t cap = 1u + uint32_t(r() * 15.99f);
        cases.push_back({tree_from_paths(paths, c0, c1, c2), cap});
    }
    return cases;
}

// FNV-1a over every chosen width: default and --turbo EDV policies, static buckets and exact (dynamic DSA) rows.
uint64_t horizon_fingerprint(const std::vector<HorizonCase>& cases, const SpecHorizonPolicy& def,
                             const SpecHorizonPolicy& edv) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (const auto& c : cases) {
        for (const SpecHorizonPolicy* base : {&def, &edv}) {
            for (bool static_buckets : {true, false}) {
                SpecHorizonPolicy p = *base;
                p.static_buckets = static_buckets;
                h ^= uint64_t(spec_horizon_rows(c.tree, true, c.cap, p));
                h *= 0x100000001b3ull;
            }
        }
    }
    return h;
}

// Decision table of the v1.4 default build (step 94.6 / row 7.0, --turbo 75.3 / 4.05), recorded before the cost
// constants became compile-time parameters.
constexpr uint64_t kHorizonGoldenFingerprint = KIMI_HORIZON_CONF_FLOOR ? 0x41d1a9c7d87f6299ull : 0x68f336560c09cf19ull;

void test_horizon_cost_model() {
    std::printf("[TEST] Horizon: default cost model decision table and ratio invariance\n");
    using namespace kimi::spec_boost;
    CHECK(spec_horizon_cost_is_default(), "frozen default test built with a non-default cost model");
    CHECK(kHorizonGateScale == 1.0f, "default gate scale %.9g", double(kHorizonGateScale));
    const SpecHorizonCostBits bits = spec_horizon_cost_bits();
    CHECK(bits.step_ms == 0x42bd3333u && bits.row_ms == 0x40e00000u && bits.turbo_step_ms == 0x4296999au &&
              bits.turbo_row_ms == 0x4081999au,
          "default startup cost bits 0x%08x 0x%08x 0x%08x 0x%08x", bits.step_ms, bits.row_ms, bits.turbo_step_ms,
          bits.turbo_row_ms);
    const SpecHorizonPolicy def{};
    const SpecHorizonPolicy rebuilt = spec_horizon_policy_for_cost(94.6f, 7.0f);
    CHECK(rebuilt.exit_path_p == def.exit_path_p && rebuilt.deep_entry_p == def.deep_entry_p &&
          rebuilt.deep_floor_p == def.deep_floor_p, "policy_for_cost(default pair) differs from the default");

    const auto cases = horizon_corpus();
    const uint64_t fp = horizon_fingerprint(cases, def, spec_horizon_turbo_edv_policy());
    CHECK(fp == kHorizonGoldenFingerprint, "decision table fingerprint 0x%016llx, golden 0x%016llx",
          (unsigned long long)fp, (unsigned long long)kHorizonGoldenFingerprint);
    // Scaling both costs by a power of two is exact in float: identical decisions show that only the ratio matters.
    for (float k : {0.5f, 2.0f}) {
        const uint64_t fk = horizon_fingerprint(cases, spec_horizon_policy_for_cost(94.6f * k, 7.0f * k),
                                                spec_horizon_policy_for_cost(75.3f * k, 4.05f * k));
        CHECK(fk == fp, "costs x%.1f change the decision table", double(k));
    }
}

uint32_t float_bits(float v) {
    uint32_t b = 0u;
    std::memcpy(&b, &v, sizeof(b));
    return b;
}

// The cost model this binary was built with (the flag-stamped build passes EXTRA_CXXFLAGS, so it is the model the
// engine objects use): the startup bits are exactly the selected constants, the default and --turbo policies run
// those costs with gates scaled from them, and only the row / step ratio matters.
void test_horizon_selected_model() {
    using namespace kimi::spec_boost;
    std::printf("[TEST] Horizon: selected cost model step %.9g / row %.9g, --turbo step %.9g / row %.9g (%s)\n",
                double(kHorizonStepMs), double(kHorizonRowMs), double(kHorizonTurboStepMs),
                double(kHorizonTurboRowMs), spec_horizon_cost_is_default() ? "default" : "variant");
    const SpecHorizonCostBits bits = spec_horizon_cost_bits();
    CHECK(bits.step_ms == float_bits(float(KIMI_HORIZON_STEP_MS)) && bits.row_ms == float_bits(float(KIMI_HORIZON_ROW_MS)) &&
              bits.turbo_step_ms == float_bits(float(KIMI_HORIZON_TURBO_STEP_MS)) &&
              bits.turbo_row_ms == float_bits(float(KIMI_HORIZON_TURBO_ROW_MS)),
          "startup cost bits do not match the KIMI_HORIZON_* constants of this build");
    const bool default_bits = bits.step_ms == float_bits(94.6f) && bits.row_ms == float_bits(7.0f) &&
                              bits.turbo_step_ms == float_bits(75.3f) && bits.turbo_row_ms == float_bits(4.05f);
    CHECK(default_bits == spec_horizon_cost_is_default(), "startup bits and the default-model test disagree");

    const SpecHorizonPolicy def{};
    const SpecHorizonPolicy want = spec_horizon_policy_for_cost(kHorizonStepMs, kHorizonRowMs);
    CHECK(def.step_ms == kHorizonStepMs && def.row_ms == kHorizonRowMs, "default policy costs %.9g / %.9g",
          double(def.step_ms), double(def.row_ms));
    CHECK(def.exit_path_p == want.exit_path_p && def.deep_entry_p == want.deep_entry_p &&
              def.deep_floor_p == want.deep_floor_p,
          "default policy gates %.9g/%.9g/%.9g, expected %.9g/%.9g/%.9g", double(def.exit_path_p),
          double(def.deep_entry_p), double(def.deep_floor_p), double(want.exit_path_p), double(want.deep_entry_p),
          double(want.deep_floor_p));
    const SpecHorizonPolicy edv = spec_horizon_turbo_edv_policy();
    CHECK(edv.step_ms == kHorizonTurboStepMs && edv.row_ms == kHorizonTurboRowMs, "--turbo policy costs %.9g / %.9g",
          double(edv.step_ms), double(edv.row_ms));

    const auto cases = horizon_corpus();
    const uint64_t fp = horizon_fingerprint(cases, def, edv);
    for (float k : {0.5f, 2.0f}) {
        const uint64_t fk = horizon_fingerprint(cases, spec_horizon_policy_for_cost(kHorizonStepMs * k, kHorizonRowMs * k),
                                                spec_horizon_policy_for_cost(kHorizonTurboStepMs * k,
                                                                             kHorizonTurboRowMs * k));
        CHECK(fk == fp, "selected costs x%.1f change the decision table", double(k));
    }
    if (spec_horizon_cost_is_default()) {
        CHECK(fp == kHorizonGoldenFingerprint, "default decision table fingerprint 0x%016llx, golden 0x%016llx",
              (unsigned long long)fp, (unsigned long long)kHorizonGoldenFingerprint);
    } else {
        std::printf("   decision table fingerprint 0x%016llx (default model 0x%016llx)\n", (unsigned long long)fp,
                    (unsigned long long)kHorizonGoldenFingerprint);
    }
}

// "a>b" when the candidate picks b rows where the baseline picks a, "a" when both agree.
std::string horizon_cell(uint32_t a, uint32_t b) {
    char buf[16];
    if (a == b) std::snprintf(buf, sizeof(buf), "%u", a);
    else std::snprintf(buf, sizeof(buf), "%u>%u", a, b);
    return buf;
}

void print_horizon_table(const char* name, const SpecHorizonPolicy& base, const SpecHorizonPolicy& cand,
                         const std::vector<HorizonCase>& cases) {
    std::printf("\n== %s: baseline step %.2f / row %.2f (row/step %.4f) -> candidate step %.2f / row %.2f "
                "(row/step %.4f)\n", name, double(base.step_ms), double(base.row_ms),
                double(base.row_ms / base.step_ms), double(cand.step_ms), double(cand.row_ms),
                double(cand.row_ms / cand.step_ms));
    std::printf("   gates exit/entry/floor %.3f/%.3f/%.3f -> %.3f/%.3f/%.3f\n", double(base.exit_path_p),
                double(base.deep_entry_p), double(base.deep_floor_p), double(cand.exit_path_p),
                double(cand.deep_entry_p), double(cand.deep_floor_p));
    std::printf("   chain path_prob[i] = a^i, 16 rows, row cap 16; columns static (<=2K) | exact rows (>2K)\n");
    std::printf("   %5s | %-22s | %-22s | %-22s\n", "a", "conf 0.30 (low)", "conf 0.75 (path gate)",
                "conf 0.95 (conf gate)");
    for (float a : {0.40f, 0.50f, 0.60f, 0.65f, 0.70f, 0.75f, 0.80f, 0.85f, 0.90f, 0.95f}) {
        std::vector<float> paths(16u, 1.0f);
        for (uint32_t i = 1u; i < 16u; i++) paths[i] = paths[i - 1u] * a;
        std::printf("   %5.2f", double(a));
        for (float c : {0.30f, 0.75f, 0.95f}) {
            const auto t = tree_from_paths(paths, c, c, c);
            std::string cell;
            for (bool static_buckets : {true, false}) {
                SpecHorizonPolicy b = base, k = cand;
                b.static_buckets = k.static_buckets = static_buckets;
                cell += horizon_cell(spec_horizon_rows(t, true, 16u, b), spec_horizon_rows(t, true, 16u, k));
                if (static_buckets) cell += " | ";
            }
            std::printf(" | %-22s", cell.c_str());
        }
        std::printf("\n");
    }
    SpecHorizonPolicy fixed_gates = cand;  // candidate costs with the baseline gates
    fixed_gates.exit_path_p = base.exit_path_p;
    fixed_gates.deep_entry_p = base.deep_entry_p;
    fixed_gates.deep_floor_p = base.deep_floor_p;
    for (bool static_buckets : {true, false}) {
        for (const SpecHorizonPolicy* k : {&cand, static_cast<const SpecHorizonPolicy*>(&fixed_gates)}) {
            uint64_t sb = 0u, sk = 0u, more = 0u, fewer = 0u, n = 0u;
            uint64_t moves[17][17] = {};
            for (const auto& c : cases) {
                SpecHorizonPolicy b = base, kk = *k;
                b.static_buckets = kk.static_buckets = static_buckets;
                const uint32_t mb = spec_horizon_rows(c.tree, true, c.cap, b);
                const uint32_t mk = spec_horizon_rows(c.tree, true, c.cap, kk);
                sb += mb; sk += mk; n++;
                more += (mk > mb) ? 1u : 0u;
                fewer += (mk < mb) ? 1u : 0u;
                moves[std::min(mb, 16u)][std::min(mk, 16u)]++;
            }
            std::printf("   corpus %zu cases, %-11s %-20s: mean M %.3f -> %.3f, more %.1f%%, fewer %.1f%%:",
                        cases.size(), static_buckets ? "static" : "exact rows",
                        k == &cand ? "(build: gates scaled)" : "(gates fixed)", double(sb) / double(n),
                        double(sk) / double(n), 100.0 * double(more) / double(n), 100.0 * double(fewer) / double(n));
            for (uint32_t i = 0u; i <= 16u; i++) {
                for (uint32_t j = 0u; j <= 16u; j++) {
                    if (i != j && moves[i][j]) std::printf(" %u>%u %.2f%%", i, j, 100.0 * double(moves[i][j]) / double(n));
                }
            }
            std::printf("\n");
        }
    }
}

int run_table(int argc, char** argv) {
    if (argc != 4 && argc != 6) {
        std::printf("usage: %s --table STEP_MS ROW_MS [TURBO_STEP_MS TURBO_ROW_MS]\n", argv[0]);
        return 2;
    }
    const auto cases = horizon_corpus();
    const float step = std::strtof(argv[2], nullptr), row = std::strtof(argv[3], nullptr);
    if (!kimi::spec_boost::spec_horizon_cost_sane(step, row)) {
        std::printf("cost pair %.3f / %.3f out of range\n", double(step), double(row));
        return 2;
    }
    print_horizon_table("default", SpecHorizonPolicy{}, spec_horizon_policy_for_cost(step, row), cases);
    if (argc == 6) {
        const float ts = std::strtof(argv[4], nullptr), tr = std::strtof(argv[5], nullptr);
        if (!kimi::spec_boost::spec_horizon_cost_sane(ts, tr)) {
            std::printf("turbo cost pair %.3f / %.3f out of range\n", double(ts), double(tr));
            return 2;
        }
        print_horizon_table("--turbo EDV", spec_horizon_turbo_edv_policy(), spec_horizon_policy_for_cost(ts, tr),
                            cases);
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc > 1 && std::strcmp(argv[1], "--table") == 0) return run_table(argc, argv);
    test_sam_parent_boost_rescores_descendants();
    test_sam_bypass_mask();
    test_sam_path_attribution();
    test_horizon_selected_model();
    test_horizon_conf_floor();
#if KIMI_TREE_D2_SIBLING
    test_d2_sibling();
#endif
    // The remaining horizon tests encode the default model's widths. The frozen build always runs them (and fails on a
    // non-default model); the flag-stamped build runs them only when the selected model is the default.
    const bool default_model_tests =
        !KIMI_HORIZON_TEST_SELECTED_MODEL || kimi::spec_boost::spec_horizon_cost_is_default();
    if (!default_model_tests) std::printf("[SKIP] default-model horizon width tests (variant cost model)\n");
    if (default_model_tests) {
        test_horizon_early_exit();
        test_horizon_deep_extend();
        test_horizon_caps();
        test_horizon_legacy_equivalence();
        test_horizon_turbo_edv();
        test_horizon_cost_model();
    }
    if (g_fail) {
        std::printf("test_spec_horizon_host: %d check(s) FAILED\n", g_fail);
        return 1;
    }
    std::printf("test_spec_horizon_host: all checks passed\n");
    return 0;
}
