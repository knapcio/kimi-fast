// skeleton_sam.hpp — Identifier-agnostic "Skeleton" copy index for Grace-side drafting.
//
// Exact-token SAM fails as soon as a repeated structure uses renamed identifiers:
//     def get_user(self, user_id):   return self.db.get(user_id)
//     def get_order(self, order_id): return self.db.get(order_id)
// The skeleton index matches token windows under a consistent renaming of "parameter" tokens
// (Baker's parameterized string matching): every token is encoded either as itself (structural
// token) or as the distance back to its previous occurrence inside the window (parameter token;
// 0 if it is the first occurrence). Two windows with equal encodings are identical up to a
// bijective renaming of parameters. The continuation of a matched history window is then
// replayed with every parameter mapped through that renaming, which predicts exact continuation
// tokens for the renamed code / JSON / tool-call pattern.
//
// Structural vs parameter classes are tokenizer-free: a token is structural when it is frequent
// in the session history (count >= max(6, N / 192)), which captures punctuation, keywords,
// indentation and JSON keys while leaving local identifiers and values as parameters. Classes are
// frozen per epoch and the index is rebuilt deterministically at epoch boundaries, so every TP
// rank (which ingests the identical committed stream) holds an identical index.
//
// Proposals are ordinary draft tokens verified by the target: KL = 0.0.
#pragma once

#include "kimi_spec_boost_v7.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace kimi::spec_boost {

struct SkeletonHit {
    uint32_t window;                              // Matched window length (16, 10 or 6)
    uint32_t renamed;                             // Parameter positions whose identity differs
    uint32_t chain_len;                           // Continuation tokens produced (1..15)
    float    prob;                                // Prior acceptance estimate for the first token
    uint32_t tokens[SPEC_BOOST_SAM_MAX_CHAIN];
};

class SkeletonSam {
public:
    static constexpr uint32_t NUM_WIN = 3u;
    static constexpr uint32_t WINDOWS[NUM_WIN] = {16u, 10u, 6u};
    static constexpr uint32_t NONE = 0xFFFFFFFFu;

    explicit SkeletonSam(uint32_t max_tokens = 8192u, uint32_t vocab = KIMI_VOCAB);

    void reset();
    void append(uint32_t token);
    void append_batch(const uint32_t* tokens, uint32_t count);

    // Optional explicit class table (e.g. from a tokenizer): 1 = structural, 2 = parameter,
    // 0 = use the frequency rule. Triggers an index rebuild.
    void set_class_override(const uint8_t* classes, uint32_t n);

    // tail = committed context ending with the root token. Returns true on a verified match.
    bool query(const uint32_t* tail, uint32_t tail_len, SkeletonHit& out) const;

    uint32_t size() const { return static_cast<uint32_t>(hist_.size()); }
    size_t   memory_bytes() const;
    uint64_t rebuilds() const { return rebuilds_; }

    // append() token by token from an empty index rebases at fixed absolute positions (token index max_tokens and
    // every max_tokens / 2 after it, keeping the last max_tokens / 2 plus the new token, then rebuilding) and
    // rebuilds at epochs counted from there. seed() builds the state those appends reach after tokens[0, n): the
    // window and rebuild of the last rebase point, then token-by-token appends of the rest. Allocation-free.
    void seed(const uint32_t* tokens, uint32_t n);
    // Hash of everything a query reads (window, previous occurrences, classes, slots, next epoch).
    uint64_t digest() const;

private:
    struct Slot {
        uint64_t key;      // 0 = empty
        uint32_t end_pos;  // Window end index in hist_
        uint32_t window;
    };

    bool     structural(uint32_t tok) const;
    uint64_t code_at(uint32_t pos, uint32_t win_start) const;
    uint64_t window_key(uint32_t end, uint32_t win) const;
    void     index_window(uint32_t end, uint32_t win);
    void     index_windows_ending_at(uint32_t end);
    void     push_token(uint32_t token);
    void     rebuild();
    void     rebase_keep_recent_half();
    // Empty every slot / every per-token entry. Both visit only what was written since the last clear when that is
    // small (used_slots_; the tokens of hist_, the only ones with a last position or count), so a reset after a short
    // sequence does not sweep the vocabulary-sized tables. Same state as a full fill.
    void     clear_slots();
    void     clear_token_stats();
    bool     verify_window(const uint32_t* tail, uint32_t tail_len, uint32_t end, uint32_t win) const;
    uint32_t map_beyond_window(const uint32_t* tail, uint32_t tail_len, uint32_t end,
                               uint32_t pp) const;
    bool     replay(const uint32_t* tail, uint32_t tail_len, uint32_t end, uint32_t win,
                    SkeletonHit& out) const;

    uint32_t              max_tokens_;
    uint32_t              vocab_;
    uint32_t              slot_mask_;
    uint32_t              next_epoch_;
    uint64_t              rebuilds_ = 0u;
    std::vector<uint32_t> hist_;
    std::vector<uint32_t> prev_;       // Previous occurrence of hist_[i] (NONE if first)
    std::vector<uint32_t> last_pos_;   // [vocab] last occurrence index
    std::vector<uint32_t> count_;      // [vocab] occurrences in hist_
    std::vector<uint8_t>  struct_;     // [vocab] frozen structural class for this epoch
    std::vector<uint8_t>  override_;   // [vocab] optional explicit class
    std::vector<Slot>     slots_;
    std::vector<uint32_t> rebase_buf_;  // Recent half kept by rebase_keep_recent_half (reserved: never allocates)
    std::vector<uint32_t> used_slots_;  // Slots filled since the last clear (reserved: never allocates)
    bool                  used_slots_overflow_ = false;
};

}  // namespace kimi::spec_boost
