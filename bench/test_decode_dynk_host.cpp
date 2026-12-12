// Host checks for the same threshold comparisons and expert priorities used by the dispatch.
#include "kimi_decode_dynk.h"
#include "decode_dynk_reference.h"
#include "../src/edv_special.h"
#if KIMI_TURBO_CONTROL_VETO
#include "../src/wide_copy_step.h"
#endif
#include <cassert>
#include <cmath>
#include <cstdio>
#include <initializer_list>
#include <random>

void test_overlap() {
    using namespace dynk_test;
    for (uint32_t M : {2u, 3u}) {
        const auto input = overlap_routes(M);
        for (uint32_t pct : {75u, 80u, 85u}) {
            const auto gate = reference(input, M, pct, false);
            const auto aware = reference(input, M, pct, true);
            assert(unique_experts(gate.ids, M) == (M == 2u ? 17u : 33u));
            const uint32_t expected = M == 2u ? 16u : (pct == 75u ? 29u : (pct == 80u ? 30u : 31u));
            assert(unique_experts(aware.ids, M) == expected);
            for (uint32_t r = 1u; r < M; ++r) {
                if (M == 3u && pct == 75u) {
                    assert(aware.ids[r * K] == input.ids[r * K]);
                    for (uint32_t k = 1; k < K; ++k)
                        assert(aware.ids[r * K + k] == (k <= 11u ? input.ids[r * K + k] : DROP));
                } else assert(aware.ids[r * K] == DROP);
            }
        }
    }
    const auto input = top_four_routes();
    for (uint32_t pct : {75u, 80u, 85u}) {
        assert(unique_experts(reference(input, 2u, pct, false).ids, 2u) == 20u);
        assert(unique_experts(reference(input, 2u, pct, true).ids, 2u) == 19u);
    }
    const auto nine = top_four_routes(9u);
    const auto gate = reference(nine, 9u, 85u, false);
    const auto aware = reference(nine, 9u, 85u, true);
    assert(unique_experts(gate.ids, 9u) == 20u && group_count(gate.ids, 9u) == 20u);
    assert(aware.ids == gate.ids && aware.g == gate.g);
}

// Quantized gates exercise ties and post-EDV holes, including zero-total rows.
void test_mass_and_union() {
    using namespace dynk_test;
    std::mt19937 rng(31u);
    for (uint32_t M = 1u; M <= MAXM; ++M) {
        for (uint32_t context = 0; context < 32u; ++context) {
            Routing input;
            for (uint32_t r = 0; r < M; ++r) {
                uint32_t offset = rng() % 32u;
                for (uint32_t k = 0; k < K; ++k) {
                    const bool live = rng() % 4u != 0u;
                    input.ids.push_back(live ? (offset + 7u * k) % 37u : DROP);
                    input.g.push_back(live && context ? float(rng() % 8u) / 64.0f : 0.0f);
                }
            }
            for (uint32_t pct : {1u, 75u, 80u, 85u, 100u}) {
                const auto gate = reference(input, M, pct, false);
                const auto aware = reference(input, M, pct, true);
                assert(std::equal(input.ids.begin(), input.ids.begin() + K, aware.ids.begin()));
                assert(!std::memcmp(input.g.data(), aware.g.data(), K * sizeof(float)));
                assert(group_count(aware.ids, M) <= group_count(gate.ids, M));
                bool available[E]{};
                for (uint32_t e : gate.ids) if (e < E) available[e] = true;
                for (uint32_t r = 0; r < M; ++r) {
                    double total = 0.0, kept = 0.0, renorm = 0.0;
                    for (uint32_t k = 0; k < K; ++k) {
                        const uint32_t i = r * K + k, e = aware.ids[i];
                        total += input.g[i];
                        if (e < E) {
                            assert(e == input.ids[i] && available[e]);
                            kept += input.g[i];
                        }
                        renorm += aware.g[i];
                    }
                    assert(kept * 100.0 >= total * pct && std::abs(renorm - total) <= 1e-6);
                }
            }
        }
    }
}

#if KIMI_TURBO_EDV_SPECIAL_GUARD
void test_guard_budget() {
    // Root, three disjoint markers, three ordinary drafts. Each draft
    // pins slot zero and also shares a low-ranked slot with a full row.
    constexpr unsigned K = KIMI_TOP_K, cap = 36;
    const uint32_t tokens[] = {23, 7, 42, 900, 11, 12, 13};
    const int32_t parents[] = {-1, 0, 0, 0, 0, 0, 0};
    const auto exact = kimi::edv_exact_rows({7, 42, 900}, tokens, parents, 7);
    assert(exact == 15u);
    uint32_t rows[7 * K]{};
    bool mandatory[7 * K]{};
    for (unsigned r = 0; r < 7; ++r) {
        for (unsigned k = 0; k < K; ++k) {
            unsigned e = r * K + k;
            if (r >= 4 && k == 15) e = (r - 4) * K;
            rows[e] |= 1u << r;
            mandatory[e] |= (exact >> r & 1u) || k == 0;
        }
    }
    const uint32_t free_rows = kimi::edv_free_rows(exact);
    unsigned legacy = 0, charged = 0, full = 0;
    for (unsigned e = 0; e < 7 * K; ++e) {
        legacy += mandatory[e];
        const bool paid = rows[e] & free_rows;
        full += paid;
        charged += kimi::edv_charge_pin(true, mandatory[e], rows[e], exact);
        assert(!kimi::edv_charge_pin(false, mandatory[e], rows[e], exact));
    }
    assert(legacy == 67 && legacy > cap);
    assert(full == 64 && cap - charged == 33);
    assert((free_rows & 0x11u) && (free_rows & 0x22u) && !(free_rows & 0x70u));
    assert(kimi::edv_free_rows(1) == 0 && kimi::edv_free_rows(0) == 0);
    assert(kimi::edv_charge_pin(true, true, 1, 1));
    assert(kimi::edv_free_rows(1, true) == 1 && kimi::edv_free_rows(2, true) == 2);
}

void test_special_rows() {
    // Noncontiguous children of node 1, an ordinary grandchild, and a marker at the last slot.
    KimiStepState tree{};
    const std::vector<uint32_t> ids{7, 42, 900};
    std::fill_n(tree.tree_parent, KIMI_MAX_DECODE_M, 0);
    tree.tree_parent[0] = -1;
    tree.tokens[1] = 900;
    tree.flags = 3;
    tree.tree_parent[3] = tree.tree_parent[6] = 1;
    tree.tree_parent[4] = 3;
    tree.tokens[15] = 42;
    auto mask = [&](uint32_t rows) {
        return kimi::edv_exact_rows(ids, tree.tokens, tree.tree_parent, rows);
    };
    assert(mask(16) == 0x804bu && mask(4) == 0xbu);
    tree.active_rows = 4;
    assert(kimi::edv_step_flags(ids, tree) == ((0xbu << 16) | tree.flags));
    tree.tokens[0] = 7;
    assert(mask(16) == 0xffefu);
    assert(kimi::edv_exact_rows({}, tree.tokens, tree.tree_parent, 16) == 1u);
}
#endif

#if KIMI_TURBO_CONTROL_VETO
void test_manual_commit() {
    kimi::SingleControlVeto v;
    kimi::ControlVetoStats stats;
    const uint32_t path[] = {11, 12, 42};
    auto verify = [&]() {
        v.begin(10, 3);
        v.limit = v.staged.limit({42}, path, 3, 42, v.delta);
        assert(v.limit == 2 && !v.retry(12) && stats.attempted == 0);
    };
    verify();
    v.commit(1, stats);
    assert(!v.retry(11) && !v.retry(12) && !stats.attempted);
    verify();
    verify();
    v.commit(2, stats);
    assert(v.retry(12) && !v.retry(11) && stats.attempted == 1);
    for (unsigned winner : {42u, 13u}) {
        v.begin(12, 1);
        assert(v.staged.limit({42}, nullptr, 1, winner, v.delta) == 1);
        assert(v.retry(12) && !stats.resolved && !stats.changed);
    }
    v.commit(1, stats);
    assert(!v.retry(12) && stats.resolved == 1 && stats.changed == 1);
}

void test_control_veto() {
    const std::vector<uint32_t> ids{7, 42, 900};
    kimi::ControlVeto a, b;
    kimi::ControlVetoStats stats;
    const uint32_t drafts[] = {7, 8, 42, 900};
    uint32_t n = 5, matched = 4, bonus = 11;
    a.trim_tree(ids, drafts, n, matched, bonus, stats);
    assert(n == 2 && matched == 1 && bonus == 8 && a.pending == 42);  // root 7 allowed
    assert(!b.retry());
    n = 2; matched = 1; bonus = 900;
    b.trim_tree(ids, drafts, n, matched, bonus, stats);
    assert(n == 1 && !matched && bonus == 7 && b.pending == 900);  // bonus veto
    assert(a.limit(ids, nullptr, 1, 42, stats) == 1 && !a.retry());
    assert(b.limit(ids, nullptr, 1, 13, stats) == 1 && !b.retry());
    assert(stats.attempted == 2 && stats.resolved == 2 && stats.changed == 1);

    SchedRowDesc rows[SCHED_MAX_BATCH_ROWS]{};
    uint32_t samples[SCHED_MAX_BATCH_ROWS]{}, emitted[SCHED_MAX_BATCH_ROWS]{};
    for (uint32_t i = 0; i < SCHED_MAX_BATCH_ROWS; ++i) {
        samples[i] = i == 31 ? 42 : 100 + i;
        rows[i].token_id = i ? samples[i - 1] : 3;
        rows[i].kda_out_slot = 1000 + i;
    }
    SchedSeqCommitReq c{};
    n = kimi::commit_copy_prefix(rows, 0, SCHED_MAX_BATCH_ROWS, samples, c, emitted);
    assert(n == 64);
    matched = n - 1;
    a.trim_batch(ids, emitted, n, matched, c, rows, stats);
    assert(n == 31 && matched == 30 && a.retry() && c.accepted_count == n);
    assert(c.winning_kda_slot == 1030 && c.bonus_token == samples[30]);
    // The next step can use a different execution path.
    n = 1; matched = 0; bonus = 7;
    a.trim_tree(ids, nullptr, n, matched, bonus, stats);
    assert(stats.changed == 2 && !a.retry());
    c.accepted_rows[0] = 4; c.accepted_rows[1] = 9; c.accepted_rows[2] = 12;
    c.accepted_count = n = 3; matched = 2; c.bonus_token = 900;
    b.trim_batch(ids, emitted, n, matched, c, rows, stats);
    assert(n == 2 && matched == 1 && c.winning_kda_slot == 1009 && c.bonus_token == emitted[1]);
    assert(stats.attempted == 4 && stats.resolved == 3 && stats.changed == 2);
    // Even a caller-supplied tree on the retry may emit only the root.
    assert(b.limit(ids, drafts, 5, 11, stats) == 1 && !b.retry());
    assert(stats.attempted == 4 && stats.resolved == 4 && stats.changed == 3);
    assert(b.limit(ids, samples, 16, samples[15], stats) == 16 && !b.retry());
}
#endif

void test_policy_and_plan() {
    using namespace kimi::decode_dynk;
    Policy prose, copy;
    assert(prose.level == kInitialLevel && percent(kStart) == 75);
    for (unsigned i = 0; i < kHalfLifeSteps; ++i) copy.commit(4);
    if constexpr (kFixedLevel < 0) {
        assert(std::abs(copy.ema - 3 * kScale) < 10);
        assert(copy.level > prose.level);
        for (int i = 0; i < 80; ++i) copy.commit(4);
        assert(copy.level == 5);
        for (int i = 0; i < 80; ++i) copy.commit(0);
        assert(copy.level == 0);
        // Same EMA on opposite sides of the previous decision: both hold in the dead band.
        for (uint8_t from : {2, 3}) {
            Policy p;
            p.level = from;
            p.ema = kBreaks[2] * (kScale / 100);
            p.commit(2);
            assert(p.level == from);
        }
    } else assert(copy.level == kFixedLevel && prose.level == kFixedLevel);

    // Noncontiguous siblings, plus a wide copy whose marker guards a child in the next CTA.
    const int32_t parents[] = {-1, 0, 1, 0};
    int32_t chain[17];
    for (int i = 0; i < 17; ++i) chain[i] = i - 1;
    Segment plan[3];
    assert(append_segments(plan, 0, 4, prose.level, parents, 0) == 1);
    assert(append_segments(plan + 1, 4, 17, copy.level, chain, 1ull << 15) == 2);
    assert(plan[0].level == prose.level && plan[1].level == copy.level);
    assert(plan[0].exact == 1 && plan[0].deeper == 4 && plan[1].exact == 0x8001);
    assert(plan[2].start == 20 && plan[2].rows == 1 && plan[2].exact == 1 && plan[2].deeper == 1);
    assert(row_level(5, true) == 5 && row_level(2, false) == 2);
    assert(row_level(2, true) == (kFixedLevel < 0 ? 3 : 2));

    auto digest = [](const Segment* segs) {
        uint64_t h = 14695981039346656037ull;
        for (unsigned i = 0; i < 3; ++i) h = mix_plan_segment(h, segs[i]);
        return h;
    };
    const auto root_digest = digest(plan);
    for (unsigned rank = 1; rank < 6; ++rank) {
        Policy replica;
        for (unsigned i = 0; i < kHalfLifeSteps; ++i) replica.commit(4);
        if constexpr (kFixedLevel < 0) {
            for (int i = 0; i < 80; ++i) replica.commit(4);
            for (int i = 0; i < 80; ++i) replica.commit(0);
        }
        append_segments(plan + 1, 4, 17, replica.level, chain, 1ull << 15);
        assert(digest(plan) == root_digest);
    }
    plan[1].level ^= 1;
    assert(digest(plan) != root_digest);
}

int main() {
    test_policy_and_plan();
#if KIMI_TURBO_EDV_SPECIAL_GUARD
    test_special_rows();
    test_guard_budget();
#endif
#if KIMI_TURBO_CONTROL_VETO
    test_manual_commit();
    test_control_veto();
#endif
    using namespace kimi::decode_dynk;
    for (uint32_t pct : {1u, 75u, 80u, 85u, 100u, percent(kInitialLevel)}) {
        const float total = 100.0f, edge = float(pct);
        float below = std::nextafter(edge, 0.0f);
        while (below * 100.0f >= total * pct) below = std::nextafter(below, 0.0f);
        assert(keep_count(edge, edge, total, pct) == 4u);
        assert(keep_count(below, edge, total, pct) == 8u);
        assert(keep_count(below, below, total, pct) == 16u);
        assert(!enough(0.0f, total, pct));
    }
    for (uint32_t rows = 0; rows <= 0xffffu; ++rows) {
        const uint32_t n = __builtin_popcount(rows);
        const uint32_t p = priority(rows, n);
        assert((p == 0u) == (rows == 0u));
        if (rows & 1u) assert(p > priority(0xfffeu, 15u));
        if (!(rows & 1u) && rows != 0u) assert(p > priority(rows & (rows - 1u), n - 1u));
    }
    const uint32_t root = priority(1u, 1u), shared = priority(6u, 2u), single = priority(2u, 1u);
    assert(precedes(root, 0.1f, 9u, 1u, shared, 0.9f, 0u, 0u));
    assert(precedes(shared, 0.1f, 9u, 1u, single, 0.9f, 0u, 0u));
    assert(precedes(single, 0.9f, 9u, 1u, single, 0.1f, 0u, 0u));
    assert(precedes(single, 0.1f, 1u, 1u, single, 0.1f, 8u, 0u));
    assert(precedes(single, 0.1f, 1u, 0u, single, 0.1f, 1u, 1u));
    assert(!precedes(single, 0.1f, 1u, 1u, single, 0.1f, 1u, 1u));
    for (uint32_t layer = 0; layer < 93u; ++layer) {
        assert(!launch_enabled(false, layer));
        assert(launch_enabled(true, layer) == (kEnabled && layer >= 9u && layer <= 84u));
    }
    test_overlap();
    test_mass_and_union();
    std::puts("test_decode_dynk_host: passed");
}
