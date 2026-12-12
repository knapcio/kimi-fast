// Fixed-size index of earlier continuations in one sequence's committed token history.
#pragma once
#include "../include/kimi_wide_copy_switch.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

namespace kimi::spec_boost {

// Rows a copy anchored at `pos` may occupy. `context` is the logical context
// length the engine advertises, never the page-rounded physical KV capacity.
// Rows also stay inside one KV page, the dense attention window and the
// remaining generation budget.
inline uint32_t copy_row_limit(uint32_t pos, uint32_t context, uint32_t limit, uint32_t page_tokens,
                               uint32_t dense_window, uint32_t remaining) {
    if (pos >= context || !remaining || !page_tokens) return 0;
    limit = std::min({limit, context - pos, page_tokens - pos % page_tokens, remaining});
    if (pos < dense_window) limit = std::min(limit, dense_window - pos);
    return limit;
}

// Only matching draft tokens can take verification past a sampled stop. A differing
// target sample already ends the chain. Count the row that emits the stop (its input is
// the preceding token), so KV, recurrent state and next input agree with scalar decode.
inline uint32_t copy_commit_limit(const uint32_t* drafts, uint32_t rows,
                                  const uint32_t* stops, uint32_t n_stops) {
    for (uint32_t i = 0; n_stops && i + 1 < rows; ++i)
        if (std::find(stops, stops + n_stops, drafts[i]) != stops + n_stops) return i + 1;
    return rows;
}

// Tokens the live tail shares with the text that precedes a copy source: the length of the common suffix of
// history[0, n) and history[0, src), counted up to `cap`. A source CopyIndex::propose() returns shares at least its
// eight index tokens.
inline uint32_t copy_back_match(const uint32_t* history, uint32_t n, uint32_t src, uint32_t cap) {
    uint32_t k = 0;
    while (k < cap && k < src && history[n - 1 - k] == history[src - 1 - k]) ++k;
    return k;
}

// Gate for wide copy bets (compile time, KIMI_WIDE_COPY_GATE). A copy longer than 16 rows is verified by one wide
// batched step that is not graph-replayed: at 73-105K context it costs about 100 ms + 8.6 ms per row, a 64-row bet
// as much as six narrow steps, so it pays only when most of it is accepted. The bare match is a poor predictor:
// tool-call markup that repeats in every turn matches the index and diverges 3-9 tokens later. A bet is placed only
// once the committed tail has followed its source for at least copy_gate_min_match tokens; until then the step stays
// narrow, and the next step asks again with a longer match if the target kept copying. Index copies measure the
// match against their source (copy_back_match), SAM fallback copies use the SAM's longest-suffix length.
// The decision is a function of the committed tokens alone, so it needs no state of its own: rank 0 decides and
// broadcasts the bet as before.
// The threshold is a build constant (-DKIMI_WIDE_COPY_MIN_MATCH=<8..64>, default 16); builds with different values
// propose different steps, so the scheduler's decision-policy version depends on it (sched_v7/sched_v7.h).
#ifndef KIMI_WIDE_COPY_MIN_MATCH
#define KIMI_WIDE_COPY_MIN_MATCH 16
#endif
static_assert((KIMI_WIDE_COPY_MIN_MATCH) >= 8 && (KIMI_WIDE_COPY_MIN_MATCH) <= 64,
              "KIMI_WIDE_COPY_MIN_MATCH must be within 8..64");
constexpr uint32_t copy_gate_min_match = (KIMI_WIDE_COPY_MIN_MATCH);

// One root position's copy proposal and the gate's verdict on it (kept for the step log).
struct CopyBet {
    enum Source : uint8_t { none = 0, index = 1, sam = 2 };
    uint32_t rows = 0;      // rows the proposal would verify (root included), before the gate; 0 = no proposal
    uint32_t match = 0;     // tokens the tail shares with the source (index: back match, SAM: match length)
    Source   source = none;
    bool     held = false;  // the gate kept this proposal narrow
#if KIMI_WIDE_COPY_ADAPTIVE
    uint32_t cap{};
    double rate{}, narrow{};
#endif
};

// Rows to verify for `bet` (0 = an ordinary narrow step). Records the verdict in `bet`.
inline uint32_t copy_gate_rows(CopyBet& bet, bool gate_on) {
    bet.held = gate_on && bet.rows && bet.match < copy_gate_min_match;
    return bet.held ? 0u : bet.rows;
}

class CopyIndex {
public:
    static constexpr uint32_t max_rows = 64;
    static constexpr uint32_t min_draft = 16;

    // Returns a source offset into history (including the anchor at the live tail).
    // Only completed eight-token matches with at least 16 recorded successors qualify.
    uint32_t propose(const std::vector<uint32_t>& history, uint32_t limit, uint32_t& src) {
        const size_t n = history.size();
        if (limit <= min_draft || n < suffix + min_draft || n > UINT32_MAX) return 0;

        for (; indexed + min_draft <= n; ++indexed) {
            auto& entry = positions[bucket(history.data() + indexed - suffix)];
            if (!entry.first) entry.first = uint32_t(indexed);
            entry.recent = uint32_t(indexed);
        }
        const auto& entry = positions[bucket(history.data() + n - suffix)];
        for (uint32_t pos : {entry.first, entry.recent}) {
            if (pos >= suffix && pos + size_t(min_draft) <= n &&
                std::equal(history.end() - suffix, history.end(), history.begin() + pos - suffix)) {
                src = pos;
                return std::min({limit, max_rows, uint32_t(n - pos + 1)});
            }
        }
        return 0;
    }

private:
    static constexpr uint32_t suffix = 8, buckets = 2048;
    struct Entry { uint32_t first, recent; };
    size_t indexed = suffix;
    std::array<Entry, buckets> positions{};

    static uint32_t bucket(const uint32_t* tokens) {
        uint32_t hash = 2166136261u;
        for (uint32_t j = 0; j < suffix; ++j) hash = (hash ^ tokens[j]) * 16777619u;
        return hash & (buckets - 1);
    }
};
}
