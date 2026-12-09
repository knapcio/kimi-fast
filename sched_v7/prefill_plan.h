// prefill_plan.h — chunk plan of a single-sequence (C=1) prefill.
//
// The engine's C=1 prefill (exec_batch_c1_fast_prefill in src/engine_api.cu) advances a prompt in chunks and returns to
// the caller after every chunk that ends on a page boundary. A chunk that ends on a page boundary registers every
// completed 256-token block of the sequence in the prefix cache, with the KDA checkpoint at its end; a chunk that ends
// inside a page registers nothing. The plan is a pure function of the position, the prompt length and the engine's
// fixed chunk bounds, so every rank takes the same chunks, and it can be tested on the host.
//
// From a page-aligned start (every position an undisturbed prompt reaches) the plan is the original one:
//   - replicated path (`replicated`, the first kv_cap tokens of a fresh prompt or any prompt of non-sharded KV):
//     up to `max_chunk` tokens rounded down to a page boundary, or the rest of `limit` when less than a page is left;
//   - sharded path: up to `max_chunk` tokens rounded down to a page boundary, or the rest of the prompt when less than
//     a page is left;
//   - near-tail cap: for prompts of 32K tokens or more, the chunk that would reach the last page boundary of the prompt
//     stops one page before it, so the last full page gets its own checkpoint.
// Every chunk but a prompt's last then ends on a page boundary.
//
// A start inside a page (a sequence moved back to C=1 after another path advanced it by a few tokens) ends its chunk
// at a page boundary too: the first page boundary for the sharded path, the last one within the chunk for the
// replicated path, and also for the prompt's tail, where the original plan ran to the prompt end in one chunk and so
// left a completed block unregistered (for example 4,353 tokens restarted at 4,112: chunks 4,112..4,352 and
// 4,352..4,353 instead of one chunk 4,112..4,353).
#pragma once

#include <stdint.h>

#define SCHED_V7_PLAN_PAGE_TOKENS 256u

// Length of the next C=1 prefill chunk at `pos` (< limit <= n_prompt). `limit` is the end of the replicated range for
// the replicated path and n_prompt for the sharded path.
static inline uint32_t sched_v7_c1_prefill_chunk(uint32_t pos, uint32_t n_prompt, uint32_t limit, uint32_t max_chunk,
                                                 bool replicated) {
    const uint32_t page = SCHED_V7_PLAN_PAGE_TOKENS;
    const uint32_t rem = limit - pos;
    const uint32_t to_blk = page - (pos & (page - 1u));
    uint32_t chunk = 0u;
    if (replicated) {
        chunk = rem;
        if (rem >= page) {
            const uint32_t cap = rem < max_chunk ? rem : max_chunk;
            const uint32_t aligned_end = (pos + cap) & ~(page - 1u);
            chunk = (aligned_end > pos) ? aligned_end - pos : (rem < to_blk ? rem : to_blk);
        }
    } else {
        chunk = rem < max_chunk ? rem : max_chunk;
        if (rem >= page) {
            if (to_blk < page) {
                chunk = rem < to_blk ? rem : to_blk;
            } else {
                chunk = (chunk / page) * page;
                if (chunk == 0u) chunk = rem < page ? rem : page;
            }
        }
    }
    const uint32_t end_aligned = n_prompt & ~(page - 1u);
    if (n_prompt >= 32768u && end_aligned >= 32768u && pos < end_aligned - page && pos + chunk >= end_aligned) {
        chunk = (end_aligned - page) - pos;
    }
    // A chunk that ends inside a page stops at the last page boundary it crosses (only possible from an unaligned
    // start), so the blocks it completes are registered.
    const uint32_t end = pos + chunk;
    if ((end & (page - 1u)) != 0u) {
        const uint32_t cut = end & ~(page - 1u);
        if (cut > pos) chunk = cut - pos;
    }
    return chunk;
}
