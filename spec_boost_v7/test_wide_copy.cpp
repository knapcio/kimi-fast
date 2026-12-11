#include "copy_index.hpp"
#include "kimi_spec_boost_v7.h"
#include <algorithm>
#include <array>
#include <cstdio>
#include <numeric>

static bool check_copy_sources() {
    std::vector<uint32_t> source(96);
    std::iota(source.begin(), source.end(), 100u);
    auto history = source;
    history.push_back(9999);
    history.insert(history.end(), source.begin(), source.begin() + 8);
    kimi::spec_boost::CopyIndex index;
    uint32_t offset = 0;
    SamGraceCtx* sam = nullptr;
    if (sam_grace_init(nullptr, &sam) != KIMI_FAST_OK) return false;
    bool ok = true;
    for (bool corpus : {false, true}) {
        sam_grace_reset_session(sam);
        auto ingest = corpus ? sam_grace_ingest_corpus : sam_grace_ingest_session;
        ok &= ingest(sam, source.data(), source.size()) == KIMI_FAST_OK;
        for (uint32_t rows : {16u, 17u, 24u, 32u, 48u, 64u, 65u}) {
            std::array<uint32_t, 65> copy;
            copy.fill(UINT32_MAX);
            auto count = sam_grace_wide_copy(sam, history.data(), history.size(), copy.data() + 1, rows - 1, !corpus,
                                             nullptr);
            auto n = index.propose(history, rows, offset);
            auto expected = rows > 16 ? std::min(rows, 64u) : 0u;
            ok &= n == expected && count == (expected ? expected - 1 : 0);
            ok &= copy.front() == UINT32_MAX && copy[count + 1] == UINT32_MAX;
            if (n) ok &= offset == 8 && std::equal(copy.begin() + 1, copy.begin() + 1 + count,
                                                   history.begin() + offset);
        }
    }
    history.push_back(999999);
    uint32_t copy[63]{};
    ok &= index.propose(history, 64, offset) == 0;
    ok &= sam_grace_wide_copy(sam, history.data(), history.size(), copy, 63, 1, nullptr) == 0;
    kimi::spec_boost::CopyIndex repeat_index;
    const std::vector<uint32_t> repeated(100, 7);
    ok &= repeat_index.propose(repeated, 64, offset) == 64;
    // Adding the bucket modulus to a token preserves the low hash bits but changes the suffix.
    history = source;
    for (uint32_t j = 0; j < 8; ++j) history.push_back(source[j] + 2048);
    kimi::spec_boost::CopyIndex collision;
    ok &= !collision.propose(history, 64, offset);
    sam_grace_free(sam);
    return ok;
}

// A 513-token engine still has a 2048-token physical KV floor. Copies must stop
// at the advertised context, not at the physical capacity.
static bool check_logical_cap() {
    using kimi::spec_boost::copy_row_limit;
    constexpr uint32_t page = 256, dense = 2048, open = UINT32_MAX;
    const uint32_t physical = 2048, logical = std::min(physical, 513u);
    bool ok = copy_row_limit(512, logical, 64, page, dense, open) == 1;
    ok &= copy_row_limit(513, logical, 64, page, dense, open) == 0;
    ok &= copy_row_limit(448, logical, 64, page, dense, open) == 64;
    ok &= copy_row_limit(560, 600, 64, page, dense, open) == 40;
    ok &= copy_row_limit(560, physical, 64, page, dense, open) == 64;
    ok &= copy_row_limit(250, 4096, 64, page, dense, open) == 6;
    ok &= copy_row_limit(2040, 4096, 64, page, dense, open) == 8;
    ok &= copy_row_limit(100, 4096, 64, page, dense, 20) == 20;
    ok &= copy_row_limit(100, 4096, 64, page, dense, 0) == 0;
    return ok;
}

// TP ranks decide SAM bypass locally. A corpus present on one rank only must
// not change a session-only query.
static bool check_session_only() {
    std::vector<uint32_t> corpus(96);
    std::iota(corpus.begin(), corpus.end(), 500u);
    SamGraceCtx* sam = nullptr;
    if (sam_grace_init(nullptr, &sam) != KIMI_FAST_OK) return false;
    bool ok = sam_grace_ingest_corpus(sam, corpus.data(), corpus.size()) == KIMI_FAST_OK;
    SamQueryResult with{}, without{};
    ok &= sam_grace_query(sam, corpus.data(), 12, &with) == KIMI_FAST_OK && with.num_branches > 0;
    sam_grace_set_session_only(sam, 1);
    ok &= sam_grace_query(sam, corpus.data(), 12, &without) == KIMI_FAST_OK && without.num_branches == 0;
    sam_grace_free(sam);
    return ok;
}

// The gate's decision table (spec_boost::copy_gate_rows): a proposal is verified wide only with a match of at least
// copy_gate_min_match tokens, from either source; with the gate off every proposal keeps its rows.
static bool check_gate_table() {
    using kimi::spec_boost::CopyBet;
    using kimi::spec_boost::copy_gate_min_match;
    using kimi::spec_boost::copy_gate_rows;
    bool ok = copy_gate_min_match == uint32_t(KIMI_WIDE_COPY_MIN_MATCH);
    for (auto source : {CopyBet::index, CopyBet::sam}) {
        for (uint32_t match : {0u, 8u, 15u, 16u, 17u, 64u}) {
            for (uint32_t rows : {0u, 17u, 64u}) {
                CopyBet on{rows, match, rows ? source : CopyBet::none, false}, off = on;
                const bool open = match >= copy_gate_min_match;
                ok &= copy_gate_rows(on, true) == (open ? rows : 0u) && on.held == (rows && !open);
                ok &= copy_gate_rows(off, false) == rows && !off.held;
            }
        }
    }
    return ok;
}

static bool check_back_match() {
    using kimi::spec_boost::copy_back_match;
    const std::vector<uint32_t> h = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 0, 7, 3, 4, 5, 6, 7, 8, 9, 10};
    bool ok = copy_back_match(h.data(), uint32_t(h.size()), 10, 64) == 8;  // "3..10" twice, preceded by 2 vs 7
    ok &= copy_back_match(h.data(), uint32_t(h.size()), 10, 4) == 4;      // capped
    ok &= copy_back_match(h.data(), uint32_t(h.size()), 3, 64) == 0;      // history[2] != history[19]
    const std::vector<uint32_t> r(40, 5);
    ok &= copy_back_match(r.data(), 40, 6, 64) == 6;                      // stops at the start of history
    return ok;
}

// What copy_rows() decides from the index alone (no SAM, no row limit): the bet's rows after the gate.
static uint32_t index_bet(kimi::spec_boost::CopyIndex& index, const std::vector<uint32_t>& history, bool gate_on,
                          kimi::spec_boost::CopyBet* out = nullptr) {
    using namespace kimi::spec_boost;
    CopyBet bet{};
    uint32_t src = 0;
    bet.rows = index.propose(history, 64, src);
    if (bet.rows) {
        bet.source = CopyBet::index;
        bet.match = copy_back_match(history.data(), uint32_t(history.size()), src, CopyIndex::max_rows);
    }
    const uint32_t rows = copy_gate_rows(bet, gate_on);
    if (out) *out = bet;
    return rows;
}

// "Repeat this file with one change": the answer copies a 300-token file from the prompt, with one token changed at
// offset 150. No bet is placed before 16 tokens follow the source (8 of them past the index match); from there on
// every position where the index offers the copy keeps its bet (a copy the target follows is never de-escalated), and
// after the change the bet returns 16 tokens later. Positions where a hash collision hides the source get no proposal
// with or without the gate. The verdict depends on the history only: an index that saw every step and a fresh one
// (a new sequence after acquire) agree, and the gate keeps no state of its own that would need a reset.
static bool check_gate_on_copy() {
    // Token ids from a fixed LCG: consecutive ids would collide in the index's 2048 buckets far more than text does.
    std::vector<uint32_t> file(300);
    uint32_t x = 12345u;
    for (auto& t : file) {
        x = x * 1664525u + 1013904223u;
        t = 1000u + (x >> 8) % 150000u;
    }
    std::vector<uint32_t> answer = file;
    answer[150] = 77u;
    std::vector<uint32_t> history = {1, 2, 3, 4};
    history.insert(history.end(), file.begin(), file.end());
    history.insert(history.end(), {5, 6, 7, 8});
    kimi::spec_boost::CopyIndex stepped, off;
    bool ok = true;
    uint32_t open_runs = 0, proposals = 0, eligible = 0;
    bool was_open = false;
    for (size_t i = 0; i < answer.size(); ++i) {
        history.push_back(answer[i]);
        const size_t copied = i + 1;  // answer tokens in the history, the live root included
        const size_t match = copied > 151 ? copied - 151 : copied;
        kimi::spec_boost::CopyBet bet{};
        const uint32_t rows = index_bet(stepped, history, true, &bet);
        const uint32_t ungated = index_bet(off, history, false);
        ok &= ungated == bet.rows && (ungated == 0u || ungated > 16u);
        ok &= !ungated || bet.match == std::min<size_t>(match, 64u);
        ok &= rows == (match >= 16 ? ungated : 0u) && bet.held == (ungated && match < 16);
        if (match >= 16) {
            eligible++;
            proposals += ungated != 0u;
        }
        open_runs += rows && !was_open;
        was_open = rows != 0u || (was_open && !ungated && match >= 16);
        if (copied == 120) {
            kimi::spec_boost::CopyIndex fresh;
            ok &= index_bet(fresh, history, true) == rows;
        }
    }
    // Two stretches of bets (before and after the change); the index offers most eligible positions (251 of 270).
    ok &= open_runs == 2 && proposals * 10 >= eligible * 9;
    return ok;
}

// The SAM fallback reports the suffix length its copy matched: the gate's input for SAM copies.
static bool check_sam_match_len() {
    std::vector<uint32_t> source(96);
    std::iota(source.begin(), source.end(), 100u);
    SamGraceCtx* sam = nullptr;
    if (sam_grace_init(nullptr, &sam) != KIMI_FAST_OK) return false;
    bool ok = sam_grace_ingest_session(sam, source.data(), source.size()) == KIMI_FAST_OK;
    for (uint32_t len : {8u, 20u}) {
        std::vector<uint32_t> tail = {9999u};
        tail.insert(tail.end(), source.begin(), source.begin() + len);
        uint32_t copy[63]{}, match = 12345u;
        ok &= sam_grace_wide_copy(sam, tail.data(), uint32_t(tail.size()), copy, 63, 1, &match) > 0 && match == len;
    }
    const uint32_t none[2] = {424242u, 434343u};
    uint32_t copy[63]{}, match = 12345u;
    ok &= sam_grace_wide_copy(sam, none, 2, copy, 63, 1, &match) == 0 && match == 0;
    sam_grace_free(sam);
    return ok;
}

#if KIMI_WIDE_COPY_ADAPTIVE
#include "wide_copy_policy.hpp"
#include "../src/batch_plan_digest.h"

static bool check_wide_policy() {
    using namespace kimi::spec_boost;
    WideHistory h{};
    if (h.narrow_rate != 3.0 / kHorizonStepMs) return false;
    double narrow = 0.03;
    auto choice = [&](uint32_t kv, uint32_t available, uint32_t cap) {
        return choose_wide(h, kv, available, cap, copy_gate_min_match, narrow, 0);
    };
    // A pure copy runs the same legal rows as fixed-64, from cold start and through
    // partial pages in every cost band. No narrow draft is needed on these steps.
    for (auto kv : {513u, 8192u, 32768u}) {
        for (uint32_t rows = 17; rows <= 64; ++rows) {
            if (!h.full_width_probe() || choice(kv, rows, 0).rows != rows ||
                choice(kv, rows, 64).rows != rows || choice(kv, rows, 32).rows != std::min(rows, 32u)) return false;
            h.observe(rows, rows - 1);
        }
    }
    h = {};
    for (uint32_t cap : {0u, 32u, 64u}) {
        if (choose_wide(h, 20480, 64, cap, copy_gate_min_match - 1, narrow, 0).rows) return false;
    }
    // At k=1 half fail. The survivor is censored at 23 and carries KM=0.5 into the tail.
    h.observe(24, 23);
    h.observe(32, 0);
    const double prior_sum = 4 + 20 * .6 + 7 * .05;
    const auto mixed = choice(20480, 64, 64);
    if (std::abs(mixed.rate * wide_ms(64, 20480) - (1 + (prior_sum + 63 * .5) / 2)) > 1e-8) return false;
    // After censoring at 23 only the 64-row trial is at risk; its failure at 32 takes survival to zero.
    h = {};
    h.observe(24, 23);
    h.observe(64, 31);
    const auto censored = choice(20480, 64, 64);
    if (std::abs(censored.rate * wide_ms(64, 20480) - (1 + (prior_sum + 31) / 2)) > 1e-8) return false;
    for (unsigned i = 0; i < 8; ++i) h.observe(24, 23);
    if (h.size != 8 || h.next != 2 || choice(20480, 64, 0).rows != 64) return false;
    for (unsigned i = 0; i < 8; ++i) h.observe(64, 0);
    if (!choice(20480, 64, 0).lost_to_narrow || choice(20480, 64, 0).rows) return false;
    // Price against scalar decode. Only completed narrow steps age the stale observations.
    h.narrow_rate = h.horizon_rate(1, 1, nullptr, 0);
    for (unsigned i = 0; i < wide_model.reprobe_after; ++i) {
        if (!choose_wide(h, 32768, 63, 0, copy_gate_min_match, h.narrow_rate, wide_draft_ms).lost_to_narrow)
            return false;
        h.narrow(1, 1, nullptr, 1);
    }
    if (choice(32768, 63, 0).rows != 63) return false;
    h.observe(63, 62);
    if (h.narrow_steps || choice(32768, 64, 0).rows != 64) return false;

    h = {};
    h.observe(64, 23);
    auto best = choice(20480, 64, 0);
    narrow = best.rate / 1.049;
    if (!choice(20480, 64, 0).lost_to_narrow) return false;
    narrow = best.rate / 1.051;
    if (choice(20480, 64, 0).rows != best.rows) return false;

    // A cached loss cannot override a current winning horizon. Charging the
    // same candidate to a wide step can also reverse a near-break-even bet.
    h.narrow_rate = 0.03;
    if (choose_wide(h, 20480, 64, 0, copy_gate_min_match, best.rate * 2, 0).rows) return false;
    if (choose_wide(h, 20480, 64, 0, copy_gate_min_match, best.rate / 1.051, wide_draft_ms).rows) return false;

    DSparkDraftTree tree{};
    tree.num_nodes = 3;
    tree.path_prob[1] = .75f;
    tree.path_prob[2] = .5f;
    h.narrow(3, 8, &tree, 1);
    if (h.narrow_rate != 2.25 / spec_horizon_step_cost(8, SpecHorizonPolicy{})) return false;
    WideCounters stats{};
    stats.commit(24, 23, 500);
    stats.commit(24, 0, 100);
    stats.commit(64, 31, 1000);
    if (stats.bets[0] != 2 || stats.kept[0] != 23 || stats.bets[4] != 1 || stats.kept[4] != 31 ||
        stats.censored != 1 || stats.elapsed_us != 1600) return false;

    stats.commit(63, 62, 200);
    if (stats.bets[4] != 2 || stats.kept[4] != 93 || stats.elapsed_us != 1800) return false;
    // The exact available width also competes on the scored (non-probe) route.
    for (unsigned i = 0; i < 8; ++i) h.observe(64, 62);
    if (h.full_width_probe() || choice(8192, 63, 0).rows != 63) return false;
    return true;
}

static bool check_wide_plan_digest() {
    using namespace kimi::spec_boost;
    BatchedStepDescriptor batch{};
    batch.num_rows = batch.seqs[0].row_count = 64;
    batch.num_seqs = 1;
    batch.seqs[0].seq_id = 3;
    for (uint32_t i = 0; i < batch.num_rows; ++i) {
        batch.rows[i].seq_id = 3;
        batch.rows[i].parent_row = int32_t(i) - 1;
        batch.rows[i].abs_pos = 20480 + i;
        batch.rows[i].kv_page_off = i;
        batch.rows[i].token_id = 1000 + i;
    }
    uint32_t counts[SCHED_MAX_SEQS]{};
    uint64_t hashes[wide_levels_n + 1]{};
    for (unsigned i = 0; i <= wide_levels_n; ++i) {
        const uint32_t rows = i ? wide_levels[i - 1] : 0;
        counts[3] = rows;
        hashes[i] = kimi::build_batch_plan_digest(batch, SCHED_OK, 0, {}, false, true, counts,
                                                  [](uint32_t, auto) {}, [](uint64_t&, auto) {}).plan_hash;
        if (std::find(hashes, hashes + i, hashes[i]) != hashes + i) return false;
    }
    return true;
}
#endif

int main() {
#if KIMI_WIDE_COPY_ADAPTIVE
    if (!check_wide_policy()) { std::fputs("Adaptive wide copy policy failed\n", stderr); return 1; }
    if (!check_wide_plan_digest()) { std::fputs("Copy width missing from plan digest\n", stderr); return 1; }
    std::puts("Adaptive wide copy history, levels, gate, counters and plan digest passed");
#endif
    if (!check_copy_sources()) {
        std::fputs("Wide copy proposal mismatch\n", stderr);
        return 1;
    }
    if (!check_logical_cap()) {
        std::fputs("Wide copy exceeded the logical context\n", stderr);
        return 1;
    }
    if (!check_session_only()) {
        std::fputs("Session-only SAM consulted the corpus\n", stderr);
        return 1;
    }
    if (!check_gate_table() || !check_back_match()) {
        std::fputs("Wide copy gate decision table mismatch\n", stderr);
        return 1;
    }
    if (!check_gate_on_copy()) {
        std::fputs("Wide copy gate starved or mis-timed a verbatim copy\n", stderr);
        return 1;
    }
    if (!check_sam_match_len()) {
        std::fputs("SAM wide copy match length mismatch\n", stderr);
        return 1;
    }
    std::puts("Wide CopyIndex, SAM bounds and wide copy gate passed");
}
