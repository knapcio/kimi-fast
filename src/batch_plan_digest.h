#pragma once
#include "../sched_v7/sched_v7.h"

namespace kimi {

struct BatchPlanDigest {
    int32_t  bst;
    int32_t  prep_rc;
    uint32_t num_rows;
    uint32_t num_seqs;
    uint32_t eff_flags;
    uint32_t reserved;
    uint64_t plan_hash;
};

template<class SequenceState, class Extra>
inline BatchPlanDigest build_batch_plan_digest(const BatchedStepDescriptor& batch, SchedStatus bst, int32_t rc,
                                               const SchedMemUsage& rmu_d, bool sharded, bool spec,
#if KIMI_WIDE_COPY_ADAPTIVE
                                               const uint32_t* copy_count,
#endif
                                               SequenceState mix_sequence, Extra mix_extra) {
    constexpr uint32_t fixed_flags = (3u << 1) | (0x7Fu << 4) | (1u << 13);
    const uint32_t flags = fixed_flags | uint32_t(sharded) | (uint32_t(spec) << 11);
    uint64_t h = 14695981039346656037ull;
    auto mix = [&](uint32_t v) { h = (h ^ v) * 1099511628211ull; };
    if (bst == SCHED_OK) {
        mix(batch.tree_log_decode);
        mix(rmu_d.kv_pages_used);
        mix(rmu_d.kda_slots_used);
        for (uint32_t si = 0u; si < batch.num_seqs; si++) {
            uint32_t sid = batch.seqs[si].seq_id;
            mix(sid);
            mix(batch.seqs[si].row_start);
            mix(batch.seqs[si].row_count);
#if KIMI_WIDE_COPY_ADAPTIVE
            mix(copy_count[sid]);
#endif
            mix(batch.seqs[si].is_prefill);
            if (!batch.seqs[si].is_prefill) mix(batch.rows[batch.seqs[si].row_start].decode_page);
            mix_sequence(sid, mix);
        }
        mix_extra(h, mix);
        for (uint32_t r = 0u; r < batch.num_rows; r++) {
            mix(batch.rows[r].seq_id);
            mix(batch.rows[r].abs_pos);
            mix(batch.rows[r].token_id);
            mix(batch.rows[r].flags);
            mix(batch.rows[r].ancestor_mask);
            mix(batch.rows[r].kv_page_off);
            if (sharded) mix(batch.rows[r].kv_phys_page);
        }
    }
    return {int32_t(bst), rc, bst == SCHED_OK ? batch.num_rows : 0u,
            bst == SCHED_OK ? batch.num_seqs : 0u, flags, 0u, h};
}
}  // namespace kimi
