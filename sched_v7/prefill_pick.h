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
// Properties:
//   - Pure: the result depends only on the (seq_id, remaining, waited) triples, never on time or on rank-local data.
//   - Independent of input order: the comparison is a strict total order over distinct sequence ids.
//   - Short first: a follow-up with a few thousand uncached tokens is served before a long cold prompt, which waits at
//     most `age` slices before it is overdue.
//   - No starvation: a candidate that is overdue is served after at most N - 1 further slices, where N is the number
//     of candidates present when it became overdue (every slice in between goes to a sequence that has waited at least
//     as long, whose wait then restarts below its own). So no candidate waits more than age + N - 1 slices in a row.
//
// The caller passes distinct sequence ids; waits saturate instead of wrapping.
#pragma once

#include <stdint.h>

// Slices a prefilling sequence may watch go to shorter prompts before it is served regardless of length. With the
// default 2,048-token concurrent chunk this lets follow-ups of up to 16K uncached tokens finish first.
#define SCHED_V7_PREFILL_AGE_SLICES 8u

typedef struct SchedPrefillCand {
    uint32_t seq_id;
    uint32_t remaining;  // prompt tokens not yet prefilled
    uint32_t waited;     // slices granted to other sequences since this sequence's last slice
} SchedPrefillCand;

// True when `a` is served before `b`.
static inline bool sched_v7_prefill_before(const SchedPrefillCand& a, const SchedPrefillCand& b, uint32_t age) {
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

// Index into `cands` of the sequence that receives the next slice; `n` when there is no candidate.
static inline uint32_t sched_v7_prefill_pick(const SchedPrefillCand* cands, uint32_t n, uint32_t age) {
    uint32_t best = n;
    for (uint32_t i = 0u; i < n; i++) {
        if (best == n || sched_v7_prefill_before(cands[i], cands[best], age)) best = i;
    }
    return best;
}

// Accounts for a slice granted to cands[served]: its wait restarts, every other candidate's wait grows by one.
static inline void sched_v7_prefill_charge(SchedPrefillCand* cands, uint32_t n, uint32_t served) {
    for (uint32_t i = 0u; i < n; i++) {
        if (i == served) {
            cands[i].waited = 0u;
        } else if (cands[i].waited != UINT32_MAX) {
            cands[i].waited++;
        }
    }
}
