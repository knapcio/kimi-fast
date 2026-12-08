// Fixed-size index of earlier continuations in one sequence's committed token history.
#pragma once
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
