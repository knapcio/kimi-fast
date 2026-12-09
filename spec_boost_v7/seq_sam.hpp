// seq_sam.hpp — Per-sequence SAM copy indexes for batched drafting and the C=1 path (header-only, host-testable).
//
// Every scheduler sequence owns one index: a session-only SamGraceCtx (exact-token SAM + skeleton SAM) and its
// SessionHistory, both holding exactly the sequence's committed tokens (session_history.hpp convention; the pending
// root is never ingested, queries append it). Batched steps fuse the index's continuation into the sequence's DSpark
// tree with the C=1 scoring (sam_grace_fuse_tree) at the rows the step allotted it. The C=1 path reads and feeds
// the same index, so a C=1 <-> C>=2 transition only appends the tokens committed since the index was last fed.
//
// Lockstep: every rank feeds an index from the same committed tokens at the same points (acquire, batched commit,
// C=1 commit, C=1 switch) and the fusion is host arithmetic on rank-identical inputs, so every rank builds the same
// tree. Contexts are allocated only before an acquire's all-rank fence (reserve_spare); nothing later allocates one.
#pragma once

#include "kimi_spec_boost_v7.h"
#include "session_history.hpp"

#include <algorithm>
#include <cstdint>
#include <new>
#include <vector>

namespace kimi::spec_boost {

// A batched step always ingests a sequence's own commits of that step (at most a wide copy). A longer lag (prompt
// tokens, a prefix-cache hit, time-sliced prefill chunks) is ingested in slices of an equal share of
// kSeqSamCatchupTokens per sequence of the step (at least kSeqSamMinShare), so one step spends at most about
// max(kSeqSamCatchupTokens, n_seqs * kSeqSamMinShare) appends on catching up, and a sequence's slices do not depend on
// the order in which the step lists its sequences.
static constexpr uint32_t kSeqSamStepTokens    = 64u;
static constexpr uint32_t kSeqSamCatchupTokens = 8192u;
static constexpr uint32_t kSeqSamMinShare      = 512u;
// A time-sliced prefill chunk (seconds of GPU work per 2048 prompt tokens) ingests up to this many tokens.
static constexpr uint32_t kSeqSamPrefillTokens = 32768u;

inline uint32_t seq_sam_step_allowance(uint32_t lag, uint32_t n_seqs) {
    if (lag <= kSeqSamStepTokens) return lag;
    const uint32_t share = std::max(kSeqSamMinShare, kSeqSamCatchupTokens / std::max(n_seqs, 1u));
    return std::min(lag, share);
}

// Restricts SAM stats to SAM nodes that survived trimming, i.e. the ones that are actually
// verified. A final node is DSpark-origin if its root path exists in the pre-fuse tree.
// Also remaps DSpark parent margin/IRLS metadata after any SAM node reordering.
inline void clamp_sam_stats_to_tree(const DSparkDraftTree& pre_fuse, DSparkDraftTree& t, SamFuseStats& stats) {
    if (stats.sam_nodes_added == 0u && stats.stitched_nodes == 0u) return;
    int32_t to_pre[DSPARK_MAX_TREE_NODES];
    const uint32_t n = std::min<uint32_t>(t.num_nodes, DSPARK_MAX_TREE_NODES);
    const uint32_t pn = std::min<uint32_t>(pre_fuse.num_nodes, DSPARK_MAX_TREE_NODES);
    uint32_t kept = 0u;
    if (n > 0u) {
        to_pre[0] = 0;
        t.parent_top1_tok[0] = pre_fuse.parent_top1_tok[0];
        t.parent_margin[0]   = pre_fuse.parent_margin[0];
        t.parent_feature[0]  = pre_fuse.parent_feature[0];
        t.parent_cal_prob[0] = pre_fuse.parent_cal_prob[0];
    }
    for (uint32_t k = 1u; k < n; k++) {
        const int32_t p = t.parents[k];
        const int32_t pp = (p >= 0 && uint32_t(p) < k) ? to_pre[p] : -1;
        to_pre[k] = -1;
        for (uint32_t c = 1u; pp >= 0 && c < pn; c++) {
            if (pre_fuse.parents[c] == pp && pre_fuse.tokens[c] == t.tokens[k]) { to_pre[k] = int32_t(c); break; }
        }
        if (to_pre[k] >= 0) {
            const uint32_t o = uint32_t(to_pre[k]);
            t.parent_top1_tok[k] = pre_fuse.parent_top1_tok[o];
            t.parent_margin[k]   = pre_fuse.parent_margin[o];
            t.parent_feature[k]  = pre_fuse.parent_feature[o];
            t.parent_cal_prob[k] = pre_fuse.parent_cal_prob[o];
        } else {
            t.parent_top1_tok[k] = 0xFFFFFFFFu;
            t.parent_margin[k]   = 0.0f;
            t.parent_feature[k]  = 0.0f;
            t.parent_cal_prob[k] = -1.0f;
            kept++;
        }
    }
    stats.sam_nodes_added = std::min(stats.sam_nodes_added, kept);
    stats.stitched_nodes  = std::min(stats.stitched_nodes, kept - stats.sam_nodes_added);
    stats.sam_node_mask  &= (n >= 32u) ? 0xFFFFFFFFu : ((1u << n) - 1u);  // Drop trimmed rows.
}

// One sequence's index. `sam` is null while the slot is unattached.
struct SeqSam {
    SamGraceCtx*   sam = nullptr;
    SessionHistory history{true};

    uint32_t size() const { return uint32_t(history.tokens().size()); }

    // Appends all_tokens[size(), committed), at most `max_new` of them. A history that is longer than `committed`
    // or does not end like all_tokens[0, size()) is rebuilt from scratch. True when it holds exactly the committed
    // tokens afterwards.
    bool sync(const std::vector<uint32_t>& all_tokens, uint32_t committed, uint32_t max_new = UINT32_MAX) {
        committed = uint32_t(std::min<size_t>(committed, all_tokens.size()));
        uint32_t have = size();
        if (have > committed || (have > 0u && history.tokens().back() != all_tokens[have - 1u])) {
            history.reset(sam);
            have = 0u;
        }
        const uint32_t n = std::min(committed - have, max_new);
        history.append(sam, all_tokens.data() + have, n);
        return have + n == committed;
    }

    // Batched-step update of a step with `n_seqs` sequences (seq_sam_step_allowance).
    bool sync_step(const std::vector<uint32_t>& all_tokens, uint32_t committed, uint32_t n_seqs) {
        const uint32_t have = size();
        const uint32_t lag = committed >= have ? committed - have : committed;  // A shorter target rebuilds.
        return sync(all_tokens, committed, seq_sam_step_allowance(lag, n_seqs));
    }
};

// Fuses the sequence's SAM / skeleton-SAM continuations into its drafted tree with the C=1 scoring
// (sam_grace_fuse_tree: best-first selection over the DSpark nodes plus the SAM branches and the leaf stitch), keeping
// at most `rows` nodes, then restores the DSpark nodes' IRLS metadata. `committed` is the step's anchor position; an
// index that is not caught up to it proposes nothing. Returns the SAM-only node mask (0: the tree is unchanged).
inline uint32_t fuse_seq_draft(const SeqSam* s, uint32_t committed, uint32_t rows, DSparkDraftTree& tree) {
    if (!s || !s->sam || rows < 2u || tree.num_nodes == 0u || tree.num_nodes > rows || s->size() != committed) {
        return 0u;
    }
    uint32_t h_len = 0u;
    const uint32_t* h_tail = s->history.tail(64u, &h_len);
    if (h_len == 0u) return 0u;
    const DSparkDraftTree pre_fuse = tree;
    SamFuseStats stats{};
    if (sam_grace_fuse_tree(s->sam, h_tail, h_len, rows, 1u, &tree, nullptr, &stats) != KIMI_FAST_OK) {
        tree = pre_fuse;
        return 0u;
    }
    clamp_sam_stats_to_tree(pre_fuse, tree, stats);
    return stats.sam_node_mask;
}

// Indexes of the scheduler slots. Disabled (get() always null) unless enable() ran at boot.
template <uint32_t N>
class SeqSamTable {
public:
    SeqSamTable() = default;
    SeqSamTable(const SeqSamTable&) = delete;
    SeqSamTable& operator=(const SeqSamTable&) = delete;
    ~SeqSamTable() {
        for (auto& s : slots_) sam_grace_free(s.sam);
        for (auto* c : idle_) sam_grace_free(c);
    }

    void enable(const SamGraceConfig& cfg) {
        cfg_ = cfg;
        idle_.reserve(1u);
        enabled_ = true;
    }
    bool enabled() const { return enabled_; }

    // Called before an acquire's all-rank fence: makes sure one idle context exists. False only when it could not
    // be allocated; the fence then rejects the request on every rank.
    bool reserve_spare() {
        if (!enabled_ || !idle_.empty()) return true;
        SamGraceCtx* c = nullptr;
        try {
            if (sam_grace_init_session(&cfg_, &c) != KIMI_FAST_OK) return false;
        } catch (const std::bad_alloc&) {
            return false;
        }
        idle_.push_back(c);  // Capacity reserved in enable().
        return true;
    }

    // After the acquire created `sid`: hands it the spare, empty. Without a spare the slot stays unattached.
    void attach(uint32_t sid) {
        if (!enabled_ || sid >= N || idle_.empty()) return;
        detach(sid);
        SeqSam& s = slots_[sid];
        s.sam = idle_.back();
        idle_.pop_back();
        s.history.reset(s.sam);
    }

    // Release: the context becomes the spare (reset when it is attached again), or is freed if a spare exists, so
    // memory follows the active sequences plus one.
    void detach(uint32_t sid) {
        if (sid >= N || !slots_[sid].sam) return;
        if (idle_.empty()) {
            idle_.push_back(slots_[sid].sam);
        } else {
            sam_grace_free(slots_[sid].sam);
        }
        slots_[sid].sam = nullptr;
        slots_[sid].history.reset(nullptr);
    }

    SeqSam* get(uint32_t sid) { return (enabled_ && sid < N && slots_[sid].sam) ? &slots_[sid] : nullptr; }
    const SeqSam* get(uint32_t sid) const {
        return (enabled_ && sid < N && slots_[sid].sam) ? &slots_[sid] : nullptr;
    }
    size_t idle() const { return idle_.size(); }

private:
    SamGraceConfig cfg_{};
    bool enabled_ = false;
    SeqSam slots_[N];
    std::vector<SamGraceCtx*> idle_;
};

}  // namespace kimi::spec_boost
