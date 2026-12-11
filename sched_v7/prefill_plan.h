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
//   - near-tail cap: for eligible prompts (32K tokens by default), stop one page before the last full page
//     so both boundaries receive a checkpoint.
// Every chunk but a prompt's last then ends on a page boundary.
//
// A start inside a page (a sequence moved back to C=1 after another path advanced it by a few tokens) ends its chunk
// at a page boundary too: the first page boundary for the sharded path, the last one within the chunk for the
// replicated path, and also for the prompt's tail, where the original plan ran to the prompt end in one chunk and so
// left a completed block unregistered (for example 4,353 tokens restarted at 4,112: chunks 4,112..4,352 and
// 4,352..4,353 instead of one chunk 4,112..4,353).
//
// One-pass plan (sched_v7_c1_prefill_pass, KIMI_PREFILL_ONE_PASS=1): on the sharded path, once the rest of the prompt
// fits in one chunk, the chunks above that would cover it run as ONE forward pass. A short near-tail cut can also
// merge up to the original chunk end when only the final partial page falls outside the limits. The boundaries where those
// chunks would have ended become interior checkpoints of the pass: the KDA kernel ends a slab there and copies the
// recurrent state and conv history into a checkpoint slot, and the blocks up to each of them are registered with that
// slot, exactly as if a chunk had ended there. Checkpoint positions and registered blocks are those of the chunk plan;
// only the number of forward passes falls (a follow-up turn [k*256, 256, tail] becomes one pass). The merge is only
// offered where every chunk it replaces takes the same attention path as the merged pass (SchedV7C1MergeLimits); the
// engine takes it only if the scheduler can hold the extra checkpoint slots and pages without evicting or rejecting
// anything (otherwise the pass is the chunk), and keeps its result only if no row-coupled fallback ran in it.
#pragma once

#include <stdint.h>

#if KIMI_DSA_PERSIST_BOUNDS
inline bool sched_v7_gather_selected(uint32_t active, uint32_t prefix, uint32_t capacity, bool full_fits = true) {
    return active && active <= capacity && (!full_fits || active <= prefix / 2u);
}

// Returns an upper bound producing exactly the wire wave count, or zero to read the owner histogram.
inline uint32_t sched_v7_selected_wave_bound(uint32_t active, uint32_t world, uint32_t owner_pages,
                                             uint32_t peer_bytes) {
    uint32_t cap = peer_bytes / 1152u;
    if (cap > 65535u) cap = 65535u;
    if (!active || !world || !cap || active > 0xfffffu) return 0u;
    const uint32_t lower = 1u + (active - 1u) / world;
    const uint32_t upper = uint64_t(owner_pages) * 256u < active ? owner_pages * 256u : active;
    if (upper < lower || (lower - 1u) / cap != (upper - 1u) / cap) return 0u;
    return upper;
}
#endif


#define SCHED_V7_PLAN_PAGE_TOKENS 256u
// Interior checkpoints a pass can carry: an unaligned start (first page boundary), the page-aligned body end, the
// near-tail page and, without a tail, nothing more (the prompt end is the pass end).
#define SCHED_V7_PLAN_MAX_CKPTS 3u

// Checkpoint the penultimate full page on prompts shorter than 32K too.
#ifndef KIMI_PREFILL_NEAR_TAIL_CKPT
#define KIMI_PREFILL_NEAR_TAIL_CKPT 0
#endif
#if KIMI_PREFILL_NEAR_TAIL_CKPT != 0 && KIMI_PREFILL_NEAR_TAIL_CKPT != 1
#error "KIMI_PREFILL_NEAR_TAIL_CKPT must be 0 or 1"
#endif
// Concurrent slices stop at the next page boundary (default also in sched_v7/sched_policy_version.h).
#ifndef KIMI_PARTIAL_TIP_CACHE
#define KIMI_PARTIAL_TIP_CACHE 0
#endif

template <bool near_tail = KIMI_PREFILL_NEAR_TAIL_CKPT>
static inline uint32_t sched_v7_cap_near_tail(uint32_t pos, uint32_t n_prompt, uint32_t chunk) {
    constexpr uint32_t page = SCHED_V7_PLAN_PAGE_TOKENS;
    const uint32_t end_aligned = n_prompt & ~(page - 1u);
    if (end_aligned >= (near_tail ? 2u * page : 32768u) && pos < end_aligned - page && pos + chunk >= end_aligned) {
        return end_aligned - page - pos;
    }
    return chunk;
}

// Concurrent slices round their end down to a full page when at least a page remains.
template <bool near_tail = KIMI_PREFILL_NEAR_TAIL_CKPT>
static inline uint32_t sched_v7_concurrent_prefill_chunk(uint32_t pos, uint32_t n_prompt, uint32_t max_chunk) {
    constexpr uint32_t page = SCHED_V7_PLAN_PAGE_TOKENS;
    const uint32_t rem = n_prompt - pos;
    uint32_t chunk = rem < max_chunk ? rem : max_chunk;
    if (rem >= page) {
        const uint32_t aligned_end = (pos + chunk) & ~(page - 1u);
        chunk = aligned_end > pos ? aligned_end - pos : page - (pos & (page - 1u));
    }
    return sched_v7_cap_near_tail<near_tail>(pos, n_prompt, chunk);
}

// Length of the next C=1 prefill chunk at `pos` (< limit <= n_prompt). `limit` is the end of the replicated range for
// the replicated path and n_prompt for the sharded path.
template <bool near_tail = KIMI_PREFILL_NEAR_TAIL_CKPT>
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
    chunk = sched_v7_cap_near_tail<near_tail>(pos, n_prompt, chunk);
    // A chunk that ends inside a page stops at the last page boundary it crosses (only possible from an unaligned
    // start), so the blocks it completes are registered.
    const uint32_t end = pos + chunk;
    if ((end & (page - 1u)) != 0u) {
        const uint32_t cut = end & ~(page - 1u);
        if (cut > pos) chunk = cut - pos;
    }
    return chunk;
}

// A concurrent slice honors its workspace cap and stops at a crossed checkpoint boundary.
static inline uint32_t sched_v7_concurrent_prefill_chunk(uint32_t pos, uint32_t n_prompt, uint32_t max_chunk) {
    const uint32_t page = SCHED_V7_PLAN_PAGE_TOKENS;
    const uint32_t rem = n_prompt - pos;
    if (rem >= page) return sched_v7_c1_prefill_chunk(pos, n_prompt, n_prompt, max_chunk, true);
    const uint32_t chunk = rem < max_chunk ? rem : max_chunk;
#if KIMI_PARTIAL_TIP_CACHE
    const uint32_t to_block = page - (pos % page);
    return chunk < to_block ? chunk : to_block;
#else
    return chunk;
#endif
}

// One C=1 prefill forward pass: `len` tokens from the position it was planned at, and the page boundaries strictly
// inside it (absolute positions, ascending) whose KDA state is checkpointed during the pass. `chunk` is the chunk
// plan's next chunk at that position (equal to `len` when nothing was merged): the pass to take instead when the merge
// cannot be admitted.
typedef struct SchedV7C1PrefillPass {
    uint32_t len;
    uint32_t chunk;
    uint32_t n_ckpt;
    uint32_t ckpt[SCHED_V7_PLAN_MAX_CKPTS];
} SchedV7C1PrefillPass;

// Where a merged pass would run another attention path than one of the chunks it replaces (the sharded prefill picks
// the path from the pass's start and end): no merge for a pass that starts below `min_start` (rows attending fewer
// than the DSA top-k keys run dense attention), that ends above `max_end` (selected-key MLA with a slab-composition
// fallback), or whose first replaced chunk ends at or below `path_split` while the pass ends above it (one-stage vs
// two-stage sharded attention).
typedef struct SchedV7C1MergeLimits {
    uint32_t min_start;
    uint32_t path_split;
    uint32_t max_end;
} SchedV7C1MergeLimits;

// Merge through the prompt end when possible. If the short near-tail cut split an otherwise eligible
// sharded chunk, merge just through its last full page and leave the partial page to the next pass.
template <bool near_tail = KIMI_PREFILL_NEAR_TAIL_CKPT>
static inline SchedV7C1PrefillPass sched_v7_c1_prefill_pass(uint32_t pos, uint32_t n_prompt, uint32_t limit,
                                                            uint32_t max_chunk, bool replicated,
                                                            const SchedV7C1MergeLimits* merge) {
    const uint32_t chunk = sched_v7_c1_prefill_chunk<near_tail>(pos, n_prompt, limit, max_chunk, replicated);
    const SchedV7C1PrefillPass pass = {chunk, chunk, 0u, {0u}};
    if (!merge || replicated || limit != n_prompt || pos < merge->min_start) return pass;
    auto fits = [&](uint32_t end) {
        return end - pos <= max_chunk && end <= merge->max_end &&
               (pos + chunk > merge->path_split || end <= merge->path_split);
    };
    uint32_t pass_end = n_prompt;
    if (!fits(pass_end)) {
        if constexpr (!near_tail) return pass;
        pass_end = pos + sched_v7_c1_prefill_chunk<false>(pos, n_prompt, limit, max_chunk, false);
        if (pass_end <= pos + chunk || !fits(pass_end)) return pass;
    }
    SchedV7C1PrefillPass merged = {pass_end - pos, chunk, 0u, {0u}};
    uint32_t end = pos + chunk;
    while (end < pass_end) {
        if (merged.n_ckpt == SCHED_V7_PLAN_MAX_CKPTS || (end & (SCHED_V7_PLAN_PAGE_TOKENS - 1u)) != 0u) return pass;
        merged.ckpt[merged.n_ckpt++] = end;
        const uint32_t next = sched_v7_c1_prefill_chunk<near_tail>(end, n_prompt, n_prompt, max_chunk, false);
        if (next == 0u || next > pass_end - end) return pass;
        end += next;
    }
    return merged;
}

#if KIMI_PREFILL_SUPERCHUNK
// Extend an eligible 4K sharded pass with whole chunks from the original schedule.
// All intermediate ends remain checkpoints. The short near-tail chunks continue
// through the ordinary one-pass planner.
static inline SchedV7C1PrefillPass sched_v7_c1_superchunk(SchedV7C1PrefillPass pass, uint32_t pos,
                                                          uint32_t n_prompt, uint32_t chunk_m,
                                                          const SchedV7C1MergeLimits& lim) {
    if (chunk_m != 4096u || pass.len != chunk_m || pass.n_ckpt || pos < lim.min_start ||
        pos % SCHED_V7_PLAN_PAGE_TOKENS != 0u) return pass;
    const uint32_t first_end = pos + chunk_m;
    const uint32_t limit = first_end <= lim.path_split && lim.path_split < lim.max_end
                               ? lim.path_split : lim.max_end;
    uint32_t end = first_end;
    while (pass.n_ckpt < SCHED_V7_PLAN_MAX_CKPTS && end < limit && limit - end >= chunk_m &&
           end < n_prompt && sched_v7_c1_prefill_chunk(end, n_prompt, n_prompt, chunk_m, false) == chunk_m) {
        pass.ckpt[pass.n_ckpt++] = end;
        pass.len += chunk_m;
        end += chunk_m;
    }
    return pass;
}
#endif
