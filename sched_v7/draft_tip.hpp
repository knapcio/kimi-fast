#pragma once
#include "sched_internal.h"

namespace kimi::sched {

// A pinned node ID names the exact token chain even after its KV page or KDA
// slot is recycled. Resolve in logical block order, without touching cache LRU.
inline uint64_t draft_checkpoint(const SchedEngine& eng, uint32_t sid, uint32_t end) {
    if (!end || end % SCHED_PAGE_TOKENS || sid >= eng.seqs.size()) return 0;
    const auto& seq = eng.seqs[sid];
    const uint32_t depth = end / SCHED_PAGE_TOKENS;
    // EDV freezes this list before the first inexact row is committed.
    if (depth > seq.pinned_prefix_nodes.size()) return 0;
    const uint64_t id = seq.pinned_prefix_nodes[depth - 1];
    const auto it = eng.prefix_cache.nodes.find(id);
    return it != eng.prefix_cache.nodes.end() && it->second->kda_ckpt_slot != SCHED_INVALID_SLOT ? id : 0;
}

}  // namespace kimi::sched
