// prefill_pick.h — which prefilling sequence receives the next concurrent prefill slice.
//
// At C >= 2 the engine gives one sequence at a time a prefill slice (one chunk of its prompt), with decode and
// short-tail peers stepped between slices. This header holds the choice of that sequence as a pure function, so every
// rank takes the same decision from the same inputs and the rule can be tested on the host.
//
// Rule (shortest remaining first with aging):
//   - A candidate is "overdue" once it has watched `age` slices go to other sequences since its own last slice.
//   - If any candidate is overdue, the one that has waited longest is served (then fewer remaining tokens, then the
//     lower sequence id).
//   - Otherwise the candidate with the fewest remaining prompt tokens is served (then the longer wait, then the lower
//     sequence id).
//   - After a slice, the served candidate's wait restarts at 0 and every other candidate's wait grows by 1.
//
// Rejection: the chosen candidate's slice can be refused before any forward pass (its pages or KDA root cannot be
// reserved; the refusal is agreed on every rank). The caller then picks again by the same rule among the candidates
// not yet refused in this step, and reports a refusal only when every candidate was refused (then nothing changes).
// When a slice did run, each candidate refused in that step is deferred: for the next `age` served slices it ranks
// behind every candidate that is not deferred (it is still tried, last, if all of those are refused). A refusal is not
// service: the refused candidate's wait is not reset and grows like any other candidate's that watched the slice go
// elsewhere. So a refused shortest prompt cannot keep the head and block a runnable longer one, and once deferral ends
// it has waited at least `age` slices and is overdue.
//
// Properties:
//   - Pure: the result depends only on the (seq_id, remaining, waited, deferred) values and on which candidates were
//     refused in this step, never on time or on rank-local data.
//   - Independent of input order: the comparison is a strict total order over distinct sequence ids.
//   - Short first: a follow-up with a few thousand uncached tokens is served before a long cold prompt, which waits at
//     most `age` slices before it is overdue.
//   - No starvation: a candidate that is overdue and not deferred is served after at most N - 1 further slices, where
//     N is the number of candidates present when it became overdue (every slice in between goes to a candidate that is
//     not deferred and has waited at least as long, whose wait then restarts below its own). So a candidate that is
//     never refused waits at most age + N - 1 slices in a row; a refused one is retried at the head at most `age`
//     served slices after its refusal and, if it can run then, served within N - 1 more.
//
// The caller passes distinct sequence ids; waits saturate instead of wrapping.
#pragma once

#include <stdint.h>
#include "../include/kimi_fast_batch.h"

// Slices a prefilling sequence may watch go to shorter prompts before it is served regardless of length, and the
// number of served slices a refused candidate stays deferred. With the default 2,048-token concurrent chunk this lets
// follow-ups of up to 16K uncached tokens finish first.
#define SCHED_V7_PREFILL_AGE_SLICES 8u


typedef struct SchedPrefillCand {
    uint32_t seq_id;
    uint32_t remaining;  // prompt tokens not yet prefilled
    uint32_t waited;     // slices granted to other sequences since this sequence's last slice
    uint32_t deferred;   // served slices left before a refused candidate ranks with the others again
} SchedPrefillCand;

// True when `a` is served before `b`.
static inline bool sched_v7_prefill_before(const SchedPrefillCand& a, const SchedPrefillCand& b, uint32_t age) {
    const bool deferred_a = a.deferred != 0u;
    const bool deferred_b = b.deferred != 0u;
    if (deferred_a != deferred_b) return deferred_b;
    const bool overdue_a = a.waited >= age;
    const bool overdue_b = b.waited >= age;
    if (overdue_a != overdue_b) return overdue_a;
    if (overdue_a) {
        if (a.waited != b.waited) return a.waited > b.waited;
        if (a.remaining != b.remaining) return a.remaining < b.remaining;
    } else {
        if (a.remaining != b.remaining) return a.remaining < b.remaining;
        if (a.waited != b.waited) return a.waited > b.waited;
    }
    return a.seq_id < b.seq_id;
}

// Index into `cands` of the sequence that receives the next slice, skipping candidates refused in this step (nonzero
// entry in `refused`, which may be null); `n` when no candidate is left.
static inline uint32_t sched_v7_prefill_pick_runnable(const SchedPrefillCand* cands, uint32_t n, uint32_t age,
                                                      const uint8_t* refused) {
    uint32_t best = n;
    for (uint32_t i = 0u; i < n; i++) {
        if (refused && refused[i] != 0u) continue;
        if (best == n || sched_v7_prefill_before(cands[i], cands[best], age)) best = i;
    }
    return best;
}

static inline uint32_t sched_v7_prefill_pick(const SchedPrefillCand* cands, uint32_t n, uint32_t age) {
    return sched_v7_prefill_pick_runnable(cands, n, age, nullptr);
}

// Accounts for a slice granted to cands[served]: its wait and deferral restart; every other candidate's wait grows by
// one; a candidate refused in this step (nonzero in `refused`, may be null) is deferred for `age` served slices and
// any other deferral counts down.
static inline void sched_v7_prefill_charge(SchedPrefillCand* cands, uint32_t n, uint32_t served, uint32_t age,
                                           const uint8_t* refused = nullptr) {
    for (uint32_t i = 0u; i < n; i++) {
        if (i == served) {
            cands[i].waited   = 0u;
            cands[i].deferred = 0u;
            continue;
        }
        if (cands[i].waited != UINT32_MAX) cands[i].waited++;
        if (refused && refused[i] != 0u) {
            cands[i].deferred = age;
        } else if (cands[i].deferred != 0u) {
            cands[i].deferred--;
        }
    }
}

#ifndef KIMI_B18_PREFILL
#define KIMI_B18_PREFILL 0
#endif
static_assert(KIMI_B18_PREFILL == 0 || KIMI_B18_PREFILL == 1, "KIMI_B18_PREFILL must be 0 or 1");

#if KIMI_B18_PREFILL
// The caller has already checked sequence ids, sharded v7 readiness and the
// existing long, image and tip routes. Preserve those and any mixed tail group.
// Only the fresh 32..127-token group takes one whole prompt per v7 slice.
// All inputs affecting the decision must be replicated scheduling metadata.
template<class Sequence>
static inline bool sched_v7_b18_candidates(const Sequence* seqs, uint32_t active, uint32_t decoding,
                                            uint32_t slices, uint32_t count, const uint32_t* ids,
                                            const uint32_t* remaining, SchedPrefillCand* candidates) {
    if (slices || !count || active < 2u || active > KIMI_BATCH_MAX_CONCURRENCY ||
        count > active || decoding != active - count) return false;
    for (uint32_t j = 0; j < count; ++j) {
        const auto& m = seqs[ids[j]];
        if (remaining[j] < 32u || remaining[j] >= 128u || m.prefill_pos || m.prefix_hit_tokens ||
            m.temp != 0.0f || m.top_logprobs) return false;
    }
    for (uint32_t j = 0; j < count; ++j) {
        const auto& m = seqs[ids[j]];
        candidates[j] = {ids[j], remaining[j], m.pf_waited, m.pf_deferred};
    }
    return true;
}
#endif

// Both callbacks return a rank-agreed status before another subset can run.
template<class Prefill, class Burst>
static inline int32_t sched_v7_run_slices(uint32_t budget, uint32_t burst_count,
                                         Prefill prefill, Burst burst) {
    if (!burst_count) return prefill();
    if (budget) {
        const int32_t rc = burst();
        return rc == KIMI_BATCH_ERR_ADMISSION ? prefill() : rc;
    }
    const int32_t rc = prefill();
    return rc == KIMI_BATCH_ERR_ADMISSION ? burst() : rc;
}

#if KIMI_B18_PREFILL
// The first slice can create the first decoder. Alternate from then on, even
// when inheriting a longer outstanding burst budget from a prior long slice.
// Only successful calls spend or replenish the budget.
template<class Prefill, class Burst>
static inline int32_t sched_v7_b18_run(uint32_t& budget, uint32_t decoders, Prefill prefill, Burst burst) {
    return sched_v7_run_slices(budget, decoders, [&] {
        const int32_t rc = prefill();
        if (rc == KIMI_BATCH_OK) budget = 1u;
        return rc;
    }, [&] {
        const int32_t rc = burst();
        if (rc == KIMI_BATCH_OK) budget = 0u;
        return rc;
    });
}
#endif
