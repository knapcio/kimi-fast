#pragma once

#include "engine_ctrl.h"
#include "../comm_v5/kimi_comm_v5.h"
#include "../sched_v7/tip_retry.h"
#include <algorithm>

namespace kimi::ctrl {

// Rank zero owns the copy proposal. All ranks enter the same target path even
// when only rank zero has a corpus match. The small no-copy packet stays fixed.
template<class Engine>
bool broadcast_batch_step(Engine& e, const uint32_t* ids, uint32_t count) {
    struct {
        CtrlCmd cmd;
        uint32_t words[KIMI_BATCH_MAX_CONCURRENCY + 4u * KIMI_MAX_VERIFY_ROWS];
    } packet;
    packet.cmd = {CTRL_BATCH_STEP, 0, count, uint32_t(e.wide_results)};
    std::copy_n(ids, count, packet.words);
    size_t words = count;
    if (e.wide_results) {
        for (uint32_t i = 0; i < count; ++i) {
            uint32_t rows = e.copy_rows(ids[i], KIMI_MAX_VERIFY_ROWS);
            if (!rows) continue;
            packet.cmd.seq_id |= 1u << i;
            packet.words[words++] = rows;
            std::copy_n(e.batch_seqs[ids[i]].copy_tokens, rows - 1, packet.words + words);
            words += rows - 1;
        }
    }
    return kimi_comm_v5_bcast_ctrl(e.comm, &packet, sizeof(CtrlCmd) + words * sizeof(uint32_t)) != 0;
}

// Non-destructive cross-rank agreement for operations that may return recoverable KIMI_BATCH_ERR_ADMISSION.
// Uses ctrl_allreduce_and_bytes (never closes ctrl_fds on unanimous OK or unanimous ADMISSION) and
// falls through to fatal sync_ctrl_status only on hard errors or cross-rank disagreement.
template<class Engine>
int32_t agree_recoverable_status(Engine* eng, int32_t local_rc) {
    if (!eng || !eng->has_ctrl) return local_rc;
    local_rc = eng->with_sched_fault(local_rc);
    uint8_t local_b = (local_rc == KIMI_BATCH_OK) ? 1u
                    : ((local_rc == KIMI_BATCH_ERR_ADMISSION) ? 2u : 0u);
    uint8_t global_b = 0u;
    if (kimi_comm_v5_ctrl_allreduce_and_bytes(eng->comm, &local_b, &global_b, 1u) == 0) {
        return (local_rc != KIMI_BATCH_OK && local_rc != KIMI_BATCH_ERR_ADMISSION)
                   ? local_rc : KIMI_BATCH_ERR_RDMA;
    }
    if (global_b == 1u) return KIMI_BATCH_OK;
    if (global_b == 2u) return KIMI_BATCH_ERR_ADMISSION;
    int32_t non_adm_rc = (local_rc != KIMI_BATCH_OK && local_rc != KIMI_BATCH_ERR_ADMISSION)
                             ? local_rc : KIMI_BATCH_ERR_STATE;
    int32_t fatal_rc = eng->sync_ctrl_status(non_adm_rc);
    return (fatal_rc != KIMI_BATCH_OK && fatal_rc != KIMI_BATCH_ERR_ADMISSION)
               ? fatal_rc : KIMI_BATCH_ERR_STATE;
}

// ADMISSION here is a pre-forward decision. C=1 context limits use the committed
// position; allocation-capable C=1 plans agree the cap/status, prefill agrees its
// prepare, and batched decode agrees a refused plan before returning it. Thus only
// an already agreed refusal can enter the tip vote. A hard local error must wake
// peers in their current collective, including peers waiting for that vote.
template<class Engine, class Step>
int32_t run_reservation(Engine* eng, Step attempt) {
    auto step = [&] {
        const int32_t result = attempt();
        // On refusal all ranks join, including one whose sticky fault vetoes the retry.
        int32_t rc = result == KIMI_BATCH_ERR_ADMISSION && eng->has_ctrl
            ? agree_recoverable_status(eng, result) : eng->with_sched_fault(result);
        if (rc == KIMI_BATCH_OK && eng->has_ctrl && kimi_comm_v5_get_error(eng->comm) != COMM_V5_OK)
            rc = KIMI_BATCH_ERR_RDMA;
        if (rc != KIMI_BATCH_OK && rc != KIMI_BATCH_ERR_ADMISSION) stop_control_mesh(eng, rc);
        return rc;
    };
#if KIMI_PARTIAL_TIP_CACHE
    return kimi::sched::step_with_tip_retry(eng->sched, step, [&](uint8_t local, uint8_t& agreed) {
        return !eng->has_ctrl || kimi_comm_v5_ctrl_allreduce_and_bytes(eng->comm, &local, &agreed, 1);
    }, [&] {
        bool ok = eng->wait_pending_side_commit(eng->stream_main, true) &&
                  cudaStreamSynchronize(eng->stream_main) == cudaSuccess;
        if (ok) sched_v7_reclaim_retired_slots(eng->sched, sched_v7_current_epoch(eng->sched));
        return eng->sync_ctrl_status(eng->with_sched_fault(ok ? KIMI_BATCH_OK : KIMI_BATCH_ERR_CUDA));
    });
#else
    return step();
#endif
}

}  // namespace kimi::ctrl
