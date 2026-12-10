#pragma once

#include "../include/kimi_fast.h"
#include "../sched_v7/prefill_plan.h"

namespace kimi {

constexpr uint32_t short_suffix_rows(bool replicated, uint32_t pos, uint32_t end, uint32_t page) {
    if (replicated || pos >= end || end - pos > KIMI_MAX_DECODE_M) return 0u;
    const uint32_t room = page - pos % page;
    return end - pos < room ? end - pos : room;
}

// A merge may combine prefill chunks up to the start of the final decode slice.
inline uint32_t plan_short_suffix(SchedV7C1PrefillPass& pass, bool replicated, uint32_t pos, uint32_t end) {
    constexpr uint32_t page = SCHED_V7_PLAN_PAGE_TOKENS;
    const uint32_t rows = short_suffix_rows(replicated, pos, end, page);
    if (rows) {
        pass = {rows, rows, 0u, {0u}};
    } else if (pass.n_ckpt && short_suffix_rows(replicated, pass.ckpt[pass.n_ckpt - 1], end, page)) {
        --pass.n_ckpt;
        pass.len = pass.ckpt[pass.n_ckpt] - pos;
    }
    return rows;
}

// Every row is a known prompt token. Commit the entire chain regardless of the head's predictions.
inline KimiStepState short_suffix_state(uint32_t sid, const uint32_t* tokens, uint32_t rows, uint32_t pos) {
    static_assert(KIMI_MAX_DECODE_M == 16u, "16-row decode buffers and ancestor masks");
    KimiStepState state{};
    state.seq_id = sid;
    state.kv_len = pos;
    state.active_rows = rows;
    for (uint32_t i = 0u; i < rows; ++i) {
        state.tokens[i] = tokens[i];
        state.positions[i] = pos + i;
        state.tree_parent[i] = int32_t(i) - 1;
        state.ancestor_mask[i] = (2u << i) - 1u;
        state.accepted_path[i] = i;
    }
    return state;
}

}  // namespace kimi
