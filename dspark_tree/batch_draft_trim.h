// Trim ancestor-closed prefixes of admitted, SAM-fused decode trees.
#pragma once
#include "kimi_dspark_tree.h"
#include "../sched_v7/sched_v7.h"

namespace kimi {

// Logged slices reserve one KDA output slot per sequence, independently of the prefix length.
inline bool trim_admitted_drafts(BatchedStepDescriptor& batch, DSparkDraftTree* trees,
                                 const int32_t* tree_idx, uint32_t* sam_mask, bool graph) {
    const uint32_t streams = batch.num_seqs;
    if (!batch.tree_log_decode || streams < 2 || streams > DSPARK_MULTI_KV_SLOTS) return false;
    uint32_t total = batch.num_rows;
    const bool wide = total > 16;
    if ((graph && total <= 8) || (streams == 2 && total <= 12)) return false;
    // Greedy trees pay for dropped proposals only at a graph bucket boundary. Eager rows
    // save work individually. Keep the two-stream fill and the wide MoE arithmetic class.
    uint32_t floor = streams == 2 ? 12 : 0;
    if (wide) floor = 17;
    else if (graph) floor = total > 12 ? 12 : total > 10 ? 10 : 8;
    const float cutoff = wide ? 0.10f : 0.20f;
    uint32_t keep[DSPARK_MULTI_KV_SLOTS];
    for (uint32_t i = 0; i < streams; ++i) keep[i] = batch.seqs[i].row_count;

    while (total > floor) {
        uint32_t best = streams;
        float weakest = cutoff;
        for (uint32_t i = 0; i < streams; ++i) {
            const uint32_t sid = batch.seqs[i].seq_id;
            if (keep[i] <= 2 || tree_idx[sid] < 0) continue;
            const float p = trees[tree_idx[sid]].path_prob[keep[i] - 1];
            if (!(p >= 0.0f && p < cutoff)) continue;
            if (best == streams || p < weakest || (p == weakest && sid < batch.seqs[best].seq_id)) {
                weakest = p;
                best = i;
            }
        }
        if (best == streams) break;
        --keep[best];
        --total;
    }
    if (total == batch.num_rows || (graph && !wide && total != floor)) return false;

    uint32_t dst = 0;
    for (uint32_t i = 0; i < streams; ++i) {
        auto& slice = batch.seqs[i];
        const uint32_t sid = slice.seq_id;
        const uint32_t shift = slice.row_start - dst;
        for (uint32_t j = 0; shift && j < keep[i]; ++j) {
            auto& row = batch.rows[dst + j];
            row = batch.rows[slice.row_start + j];
            if (row.parent_row >= 0) row.parent_row -= int32_t(shift);
        }
        slice.row_start = dst;
        slice.row_count = slice.draft_budget = keep[i];
        dst += keep[i];
        if (tree_idx[sid] < 0) continue;
        auto& tree = trees[tree_idx[sid]];
        if (tree.num_nodes > keep[i]) {
            tree.num_nodes = keep[i];
            tree.expected_accepted = 0.0f;
            for (uint32_t j = 1; j < keep[i]; ++j) tree.expected_accepted += tree.path_prob[j];
        }
        sam_mask[sid] &= (1u << keep[i]) - 1u;
    }
    batch.num_rows = dst;
    return true;
}

}  // namespace kimi
