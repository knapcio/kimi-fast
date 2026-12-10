// sam_grace.hpp — Internal C++17 Grace L3 Suffix-Automaton (SAM) & Copy-Tree Fusion header
#pragma once

#include "kimi_spec_boost_v7.h"
#include <cstdint>
#include <vector>

namespace kimi::spec_boost {

// Compact open-addressed edge table + Suffix Automaton designed to stay resident in Grace L3.
// For max_tokens = 32768 (max_states = 65536):
//   states   : 65536 * 32 B = 2.00 MiB
//   edge_map : 262144 * 12 B = 3.00 MiB  (load factor <= 0.5 for ~1.2 probes/lookup!)
//   history  : 32768 * 4 B   = 0.125 MiB
//   Total    : ~5.13 MiB -> 100% Grace Cortex-X925 L3 resident!
class CompactSam {
public:
    static constexpr uint32_t EMPTY_KEY   = 0xFFFFFFFFu;
    static constexpr uint32_t MAX_OCC_REC = 4u;  // Track 4 most recent end-positions per state

    struct State {
        int32_t  link;
        uint32_t len;
        uint32_t freq;
        uint32_t occ_count;
        uint32_t occ_pos[MAX_OCC_REC];  // Ring of most recent occurrence end indices in history_
    };

    struct EdgeSlot {
        uint64_t key;    // (uint64_t(state) << 32) | uint64_t(token); UINT64_MAX = empty
        int32_t  next;
    };

    explicit CompactSam(uint32_t max_tokens);

    void reset();
    void append(uint32_t token);
    void append_batch(const uint32_t* tokens, uint32_t count);

    // Finds longest suffix of tail[0..tail_len) present in SAM and extracts up to 2 branches.
    void query(const uint32_t* tail, uint32_t tail_len, float prior_scale,
               SamQueryResult& out, uint32_t* copy = nullptr, uint32_t capacity = 0,
               uint32_t* copied = nullptr) const;

    uint32_t size() const { return static_cast<uint32_t>(history_.size()); }
    size_t   memory_bytes() const;

    // Token-by-token appends from an empty SAM rebuild at fixed absolute positions: the ring reaches max_tokens at
    // token index max_tokens and every max_tokens / 2 after it, and each rebuild keeps the last max_tokens / 2. (The
    // state and transition limits in append() cannot fire first: a SAM of n tokens has at most 2n - 1 states and
    // 3n - 4 transitions.) seed() builds the state such appends reach after tokens[0, n) by appending only the window
    // that survives (from the last rebuild point), so a prefix handed over in one piece equals one ingested token by
    // token. Allocation-free.
    void seed(const uint32_t* tokens, uint32_t n);
    // Hash of everything a query reads (history window, states, transitions, last state).
    uint64_t digest() const;

private:
    static constexpr uint64_t EMPTY_EDGE = 0xFFFFFFFFFFFFFFFFull;

    inline int32_t find_edge(uint32_t state, uint32_t tok) const;
    inline void    set_edge(uint32_t state, uint32_t tok, int32_t next_state);
    void           clone_edges(uint32_t src_state, uint32_t dst_state);
    void           record_occ(uint32_t state, uint32_t pos);
    void           rebuild_recent_half();

    uint32_t              max_tokens_;
    uint32_t              edge_mask_;
    int32_t               last_;
    std::vector<uint32_t> history_;
    std::vector<State>    states_;
    std::vector<EdgeSlot> edges_;
    // Small adjacency list of outgoing tokens per state (for O(deg) clone on split!)
    // Stored in a flat arena: head[state] -> edge_pool[idx].
    struct AdjNode {
        uint32_t tok;
        int32_t  next_state;
        int32_t  next_adj;
    };
    std::vector<int32_t>  adj_head_;
    std::vector<AdjNode>  adj_pool_;
    std::vector<uint32_t> rebuild_buf_;  // Recent half kept by rebuild_recent_half (reserved: appends never allocate)
    // Edge slots filled since the last reset (reserved), so a reset after a short history empties only those slots
    // instead of sweeping the whole table; the same state as a full fill.
    std::vector<uint32_t> used_slots_;
    bool                  used_slots_overflow_ = false;
};

}  // namespace kimi::spec_boost
