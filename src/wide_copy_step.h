#pragma once
#include "../sched_v7/sched_v7.h"
#include "../include/kimi_fast_batch.h"

namespace kimi::ctrl {

// A proposal carries its optional earlier stop row and whether a narrow horizon is still needed.
struct WideCopyPlan {
    uint32_t rows, commit_limit;
    bool needs_horizon;

    uint32_t word() const {
        return rows | ((commit_limit < rows ? commit_limit : 0u) << 8) | (uint32_t(needs_horizon) << 16);
    }
    static bool decode(uint32_t word, WideCopyPlan& p) {
        p = {word & 255u, (word >> 8) & 255u, bool(word & (1u << 16))};
        if (!p.commit_limit) p.commit_limit = p.rows;
        return word < (2u << 16) && p.rows > KIMI_MAX_DECODE_M && p.rows <= KIMI_MAX_VERIFY_ROWS &&
               p.commit_limit <= p.rows;
    }
};

// The outer C=1 ticket covers both the probe and whichever target pass it selects.
template<class Verify, class Copy>
int32_t verify_or_handoff_copy(SchedEngine* sched, uint32_t sid, uint32_t pages_before,
                               bool& take_copy, Verify verify, Copy copy) {
    int32_t rc = verify();
    if (rc != KIMI_BATCH_OK || !take_copy) return rc;
    rc = copy();
    if (rc == KIMI_BATCH_ERR_ADMISSION) {
        // Neither target ran. Return only pages attached by the provisional C=1 reserve.
        sched_v7_c1_unprepare_prefill_pass(sched, sid, pages_before, nullptr, 0);
    }
    return rc;
}

template<class Ticket, class Run>
int32_t run_with_decode_ticket(Ticket ticket, Run run) {
    const int32_t rc = run();
    ticket.finish(rc == KIMI_BATCH_OK, rc == KIMI_BATCH_ERR_ADMISSION);
    return rc;
}

}  // namespace kimi::ctrl

namespace kimi {

inline uint32_t commit_copy_prefix(const SchedRowDesc* rows, uint32_t first, uint32_t limit,
                                   const uint32_t* samples, SchedSeqCommitReq& commit, uint32_t* emitted) {
    uint32_t count = 0;
    do {
        const uint32_t row = first + count;
        commit.accepted_rows[count] = row;
        commit.accepted_tokens[count] = rows[row].token_id;
        commit.winning_kda_slot = rows[row].kda_out_slot;
        commit.bonus_token = emitted[count] = samples[count];
        ++count;
    } while (count < limit && rows[first + count].token_id == commit.bonus_token);
    commit.accepted_count = count;
    return count;
}

}  // namespace kimi
