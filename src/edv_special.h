#pragma once

#include "../include/kimi_fast.h"
#if KIMI_TURBO_EDV_SPECIAL_GUARD || KIMI_TURBO_CONTROL_VETO
#include <algorithm>
#include <vector>

namespace kimi {

#if KIMI_TURBO_EDV_SPECIAL_GUARD
// A guarded window pays only for private draft experts. With just the
// implicit root, preserve the original root-inclusive budget and priorities.
#ifdef __CUDACC__
__host__ __device__
#endif
constexpr uint32_t edv_free_rows(uint32_t exact, bool continuation = false) {
    // In a later wide-copy tile, local row zero is itself a draft.
    if (continuation) return exact;
    return (exact & ~1u) ? (exact | 1u) : 0u;
}

#ifdef __CUDACC__
__host__ __device__
#endif
constexpr bool edv_charge_pin(bool owner, bool pinned, uint32_t rows, uint32_t exact) {
    return owner && pinned && !(rows & edv_free_rows(exact));
}

// The row consuming a marker predicts the first token after it. Its children
// consume that token. Other branches stay eligible for filtering.
inline uint32_t edv_exact_rows(const std::vector<uint32_t>& ids, const uint32_t* tokens,
                               const int32_t* parents, uint32_t rows) {
    static_assert(KIMI_MAX_DECODE_M <= 16, "exact rows occupy the upper half of the device step flags");
    uint32_t markers = 0u, exact = 1u;
    for (uint32_t r = 0; r < rows; ++r) {
        const uint32_t bit = 1u << r;
        if (std::binary_search(ids.begin(), ids.end(), tokens[r])) {
            markers |= bit;
            exact |= bit;
        } else if (uint32_t(parents[r]) < r && (markers & (1u << parents[r]))) {
            exact |= bit;
        }
    }
    return exact;
}

inline uint32_t edv_step_flags(const std::vector<uint32_t>& ids, const KimiStepState& s) {
    const uint32_t rows = std::min<uint32_t>(s.active_rows, KIMI_MAX_DECODE_M);
    return (s.flags & 0xffffu) | (edv_exact_rows(ids, s.tokens, s.tree_parent, rows) << 16);
}

#endif

#if KIMI_TURBO_CONTROL_VETO
struct ControlVetoStats {
    uint64_t attempted = 0, resolved = 0, changed = 0;
};

struct ControlVeto {
    uint32_t pending = UINT32_MAX;
    bool retry() const { return pending != UINT32_MAX; }

    // Predictions are in accepted path order, with the final winner passed
    // separately for trees. Cutting before winner i also excludes its input
    // row from KV/KDA. Winner i-1 becomes the next full-routing root input.
    uint32_t limit(const std::vector<uint32_t>& ids, const uint32_t* tokens, uint32_t count,
                   uint32_t bonus, ControlVetoStats& stats) {
        if (!count) return 0u;
        if (retry()) {
            ++stats.resolved;
            stats.changed += (count == 1 ? bonus : tokens[0]) != pending;
            pending = UINT32_MAX;
            return 1u;
        }
        for (uint32_t i = 1; i < count; ++i) {
            const uint32_t winner = i + 1 == count ? bonus : tokens[i];
            if (std::binary_search(ids.begin(), ids.end(), winner)) {
                pending = winner;
                ++stats.attempted;
                return i;
            }
        }
        return count;
    }

    void trim_tree(const std::vector<uint32_t>& ids, const uint32_t* drafts, uint32_t& count,
                   uint32_t& matched, uint32_t& bonus, ControlVetoStats& stats) {
        const uint32_t keep = limit(ids, drafts, count, bonus, stats);
        if (keep < count) {
            count = keep;
            matched = keep - 1;
            bonus = drafts[matched];
        }
    }

    // Batch commits already contain the winning path (including wide copies).
    template<class Commit, class Row>
    void trim_batch(const std::vector<uint32_t>& ids, const uint32_t* emitted, uint32_t& count,
                    uint32_t& matched, Commit& commit, const Row* rows, ControlVetoStats& stats) {
        const uint32_t keep = limit(ids, emitted, count, commit.bonus_token, stats);
        if (keep < count) {
            commit.accepted_count = count = keep;
            matched = keep - 1;
            commit.bonus_token = emitted[matched];
            commit.winning_kda_slot = rows[commit.accepted_rows[matched]].kda_out_slot;
        }
    }
};

// Manual trees may be replaced before commit. Only publish a veto if the
// caller actually reaches the cut. In-place roots and DSpark commit at verify.
struct SingleControlVeto {
    ControlVeto committed, staged;
    ControlVetoStats delta;
    uint32_t position = 0, start = 0, limit = KIMI_MAX_DECODE_M;

    bool retry(uint32_t pos) const { return pos == position && committed.retry(); }
    void begin(uint32_t pos, uint32_t rows) {
        start = pos;
        limit = rows;
        staged = retry(pos) ? committed : ControlVeto{};
        delta = {};
    }
    void commit(uint32_t count, ControlVetoStats& stats) {
        position = start + count;
        committed = count == limit ? staged : ControlVeto{};
        if (count == limit) {
            stats.attempted += delta.attempted;
            stats.resolved += delta.resolved;
            stats.changed += delta.changed;
        }
    }
};
#endif

// FNV-1a on little-endian uint32 IDs, independent of host byte order.
inline uint32_t edv_special_hash(const std::vector<uint32_t>& ids) {
    uint32_t hash = 2166136261u;
    for (uint32_t id : ids) {
        for (unsigned shift = 0; shift < 32; shift += 8)
            hash = (hash ^ ((id >> shift) & 255u)) * 16777619u;
    }
    return hash;
}

}  // namespace kimi
#endif
