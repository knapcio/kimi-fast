#pragma once

#include "../comm_v5/comm_prefill_v5.cuh"
#include "../prefill_v7/moe_prefill_v7.cuh"
#include "../include/kimi_kernels.cuh"

namespace kimi_prefill_v7 {

inline uint32_t collect_prefill_slots(uint32_t pf_slot_cur, uint32_t forbid_mask, uint32_t want,
                                      uint32_t* out_slots) {
    uint32_t got = 0u;
    for (uint32_t off = 0u; off < COMM_V5_PREFILL_SLOTS && got < want; off++) {
        uint32_t cand = (pf_slot_cur + off) & (COMM_V5_PREFILL_SLOTS - 1u);
        if ((forbid_mask & (1u << cand)) == 0u) {
            out_slots[got++] = cand;
        }
    }
    return got;
}

#if KIMI_PREFILL_DOWN_TWO_PASS && KIMI_PREFILL_DOWN_TWO_PASS_CHECK
static __global__ void store_down_failure(float* vote, bool failed) {
    *vote = failed ? 1.f : 0.f;
}

template<class Slots>
uint32_t send_down_check_vote(Slots& slots, const CommV5DevMem* mem, float* vote, bool local_ok, cudaStream_t st) {
    uint32_t slot = 0u;
    if (!slots.collect_clean_slots(slots.sc_live_mask, 1u, &slot)) {
        slots.fire_pf_barrier(st);
        slots.collect_clean_slots(slots.sc_live_mask, 1u, &slot);
    }
    store_down_failure<<<1, 1, 0, st>>>(vote, !local_ok);
    kimi_comm_v5_prefill_scatter_send_f32(mem, vote, 1u, 1u, slot, st);
    return slot;
}

template<class Slots>
void finish_down_check_vote(Slots& slots, const CommV5DevMem* mem, float* vote, uint32_t slot, cudaStream_t st) {
    kimi_comm_v5_prefill_gather_wait_f32(mem, vote, 1u, 1u, slot, st);
    slots.sc_live_mask = 0u;
    slots.ga_live_mask = 1u << slot;
    slots.pf_slot_cur = (slot + 1u) & (COMM_V5_PREFILL_SLOTS - 1u);
}

template<class Slots>
void vote_down_check(Slots& slots, const CommV5DevMem* mem, float* vote, bool local_ok, cudaStream_t st) {
    const uint32_t slot = send_down_check_vote(slots, mem, vote, local_ok, st);
    kimi_comm_v5_prefill_owner_reduce_send_f32(mem, nullptr, 1u, 1u, slot, st);
    finish_down_check_vote(slots, mem, vote, slot, st);
}
#endif

struct MoeRsOverlapState {
    using CollectFn = uint32_t (*)(void*, uint32_t, uint32_t, uint32_t*);
    using BarrierFn = void (*)(void*, cudaStream_t);

    const CommV5DevMem* comm_mem     = nullptr;
    const float*        moe_f32      = nullptr;
    float*              owner_rt     = nullptr;
    uint32_t            M            = 0u;
    uint32_t            my_rt_rows   = 0u;
    cudaEvent_t         ev_join      = nullptr;
    bool*               side_pending = nullptr;
    uint32_t*           pf_slot_cur  = nullptr;
    uint32_t*           sc_live_mask = nullptr;
    uint32_t*           ga_live_mask = nullptr;
    void*               collect_ctx  = nullptr;
    CollectFn           collect_fn   = nullptr;
    void*               barrier_ctx  = nullptr;
    BarrierFn           barrier_fn   = nullptr;
    uint32_t            prev_slot    = 0u;
    uint32_t            prev_col0    = 0u;
    uint32_t            prev_slice_c = 0u;
    bool                has_prev     = false;
    uint32_t            prev2_slot   = 0u;
    bool                has_prev2    = false;
    cudaError_t         join_err     = cudaSuccess;
    // The side stream carries a shared reduction collective. When it only computes (row-owner shared K2
    // replica or a non-overlapped shared K2), its join stays at the post-MoE point that first needs it.
    bool                side_has_comm = true;
    // Set by pack_postwht: the Down accumulator still holds Q14.17 and is finalized straight into staging.
    const kimi_v7::MoeV7SignMeta* postwht = nullptr;
#if KIMI_PREFILL_SUPERCHUNK_CHECK
    // Test hook (KIMI_PREFILL_SUPERCHUNK_CHECK): sees the reduced owner rows in finish() before routed normalization.
    using ReducedFn = void (*)(void*, const float* owner_rows, uint32_t rows, cudaStream_t);
    void*               reduced_ctx  = nullptr;
    ReducedFn           reduced_fn   = nullptr;
#endif

    void send_slice(uint32_t col0, uint32_t cols, uint32_t slot, cudaStream_t cst) const {
        if (postwht) {
            // moe_f32 is dead after this pack (the owner reduce reads staging only; every later user of the
            // region writes it first), so its consumed lines are dropped from L2 instead of written back.
            kimi_comm_v5_prefill_postwht_scatter_send(comm_mem, moe_f32, &postwht->sign_out_ok,
                                                      postwht->sign_out_mask, M, KIMI_ROUTED_HIDDEN,
                                                      col0, cols, 1u, slot, cst);
        } else {
            kimi_comm_v5_prefill_row_col_scatter_send_f32(comm_mem, moe_f32, M, KIMI_ROUTED_HIDDEN,
                                                          col0, cols, slot, cst);
        }
    }

    static void pack_postwht(void* user, uint32_t pass, uint32_t n_passes, uint32_t ob0, uint32_t ob_cnt,
                             const kimi_v7::MoeV7SignMeta* meta, cudaStream_t cst) {
        static_cast<MoeRsOverlapState*>(user)->postwht = meta;
        on_pass_done(user, pass, n_passes, ob0, ob_cnt, cst);
    }

    static void on_pass_done(void* user, uint32_t pass, uint32_t /*n_passes*/,
                             uint32_t ob0, uint32_t ob_cnt, cudaStream_t cst) {
        auto* s = static_cast<MoeRsOverlapState*>(user);
        if (s->join_err != cudaSuccess) return;

        constexpr uint32_t kSlotMask = COMM_V5_PREFILL_SLOTS - 1u;
        const uint32_t col0          = ob0 * 128u;
        const uint32_t slice_cols    = ob_cnt * 128u;

        if (pass == 0u) {
            // Drain a side stream that holds shared_col_reduce right before Send(0), after Down(0) completes,
            // giving shared_col_reduce an entire extra Down pass of overlap. Compute-only side work keeps
            // running under Down(1..n-1) and is joined after the MoE call.
            if (*(s->side_pending) && s->side_has_comm) {
                cudaError_t ce = cudaStreamWaitEvent(cst, s->ev_join, 0);
                if (ce != cudaSuccess) {
                    s->join_err = ce;
                    return;
                }
                *(s->side_pending) = false;
            }
            uint32_t cur_slot = 0u;
            if (s->collect_fn(s->collect_ctx, *(s->sc_live_mask), 1u, &cur_slot) == 0u) {
                s->barrier_fn(s->barrier_ctx, cst);
                (void)s->collect_fn(s->collect_ctx, *(s->sc_live_mask), 1u, &cur_slot);
            }
            s->send_slice(col0, slice_cols, cur_slot, cst);
            *(s->sc_live_mask) |= (1u << cur_slot);
            *(s->pf_slot_cur)   = (cur_slot + 1u) & kSlotMask;

            s->prev_slot    = cur_slot;
            s->prev_col0    = col0;
            s->prev_slice_c = slice_cols;
            s->has_prev     = true;
            s->prev2_slot   = 0u;
            s->has_prev2    = false;
            return;
        }

        // 3-slot retirement window: acquire a clean slot and post Send(pass) FIRST so the NIC stays busy
        // during Wait(pass - 1), then complete owner_reduce(pass - 1). Because peers post Send(p - 1)
        // BEFORE Wait(p - 2), completing Wait(p - 1) proves retirement of everything prior to p - 2,
        // leaving at most 3 slots potentially live: {prev2_slot, prev_slot, cur_slot}.
        uint32_t cur_slot = 0u;
        if (s->collect_fn(s->collect_ctx, *(s->sc_live_mask), 1u, &cur_slot) > 0u) {
            s->send_slice(col0, slice_cols, cur_slot, cst);
            *(s->sc_live_mask) |= (1u << cur_slot);
            *(s->pf_slot_cur)   = (cur_slot + 1u) & kSlotMask;

            kimi_comm_v5_prefill_row_col_owner_reduce_f32(
                s->comm_mem,
                s->my_rt_rows ? s->owner_rt : nullptr,
                s->M, KIMI_ROUTED_HIDDEN,
                s->prev_col0, s->prev_slice_c,
                s->prev_slot, cst);
            *(s->sc_live_mask) = (1u << s->prev_slot) | (1u << cur_slot) |
                                 (s->has_prev2 ? (1u << s->prev2_slot) : 0u);
            *(s->ga_live_mask) = 0u;
        } else {
            // Safe fallback if all 8 slots were live at pass == 1 (shared_col_reduce filled 7 + pass 0 took 1):
            // retire prior slots via owner_reduce(pass - 1) first so >= 6 clean slots open without a barrier.
            kimi_comm_v5_prefill_row_col_owner_reduce_f32(
                s->comm_mem,
                s->my_rt_rows ? s->owner_rt : nullptr,
                s->M, KIMI_ROUTED_HIDDEN,
                s->prev_col0, s->prev_slice_c,
                s->prev_slot, cst);
            *(s->sc_live_mask) = (1u << s->prev_slot) |
                                 (s->has_prev2 ? (1u << s->prev2_slot) : 0u);
            *(s->ga_live_mask) = 0u;
            (void)s->collect_fn(s->collect_ctx, *(s->sc_live_mask), 1u, &cur_slot);
            s->send_slice(col0, slice_cols, cur_slot, cst);
            *(s->sc_live_mask) |= (1u << cur_slot);
            *(s->pf_slot_cur)   = (cur_slot + 1u) & kSlotMask;
        }

        s->prev2_slot   = s->prev_slot;
        s->has_prev2    = true;
        s->prev_slot    = cur_slot;
        s->prev_col0    = col0;
        s->prev_slice_c = slice_cols;
        s->has_prev     = true;
    }

    template<class Slots>
    kimi_v7::MoeDownPassCallbacks callbacks(Slots& slots, uint32_t width) {
        pf_slot_cur = &slots.pf_slot_cur;
        sc_live_mask = &slots.sc_live_mask;
        ga_live_mask = &slots.ga_live_mask;
        collect_ctx = barrier_ctx = &slots;
        collect_fn = [](void* p, uint32_t forbid, uint32_t want, uint32_t* out) {
            return static_cast<Slots*>(p)->collect_clean_slots(forbid, want, out);
        };
        barrier_fn = [](void* p, cudaStream_t st) { static_cast<Slots*>(p)->fire_pf_barrier(st); };
        kimi_v7::MoeDownPassCallbacks cb{};
        cb.user = this;
        cb.on_pass_done = &on_pass_done;
        cb.pack_postwht = &pack_postwht;
        cb.ob_step_override = width;
        return cb;
    }

    uint32_t send_gather(const __nv_bfloat16* norm, uint8_t* owner_fp8, uint8_t* owner_sc,
                         uint32_t max_owner_rows, cudaStream_t st) {
        kimi_comm_v5_prefill_row_col_owner_reduce_f32(
            comm_mem,
            my_rt_rows ? owner_rt : nullptr,
            M, KIMI_ROUTED_HIDDEN,
            prev_col0, prev_slice_c,
            prev_slot, st);
        *sc_live_mask = (1u << prev_slot) |
                       (has_prev2 ? (1u << prev2_slot) : 0u);
        *ga_live_mask = 0u;
#if KIMI_PREFILL_SUPERCHUNK_CHECK
        if (reduced_fn) reduced_fn(reduced_ctx, owner_rt, my_rt_rows, st);
#endif
        if (my_rt_rows > 0u) {
            kimi::launch_routed_norm_quant(
                owner_rt, norm, owner_fp8, owner_sc,
                nullptr, my_rt_rows, st);
        }
        uint32_t ag_slot = 0u;
        if (collect_fn(collect_ctx, *ga_live_mask, 1u, &ag_slot) == 0u) {
            barrier_fn(barrier_ctx, st);
            (void)collect_fn(collect_ctx, *ga_live_mask, 1u, &ag_slot);
        }
        kimi_comm_v5_prefill_sp_ag_mxfp8_send(
            comm_mem,
            my_rt_rows ? owner_fp8 : nullptr,
            my_rt_rows ? owner_sc  : nullptr,
            M, KIMI_ROUTED_HIDDEN, 0u, max_owner_rows, ag_slot, st);
        return ag_slot;
    }

    void wait_gather(uint8_t* routed_fp8, uint8_t* routed_sc, uint32_t max_owner_rows,
                     uint32_t ag_slot, cudaStream_t st) {
        kimi_comm_v5_prefill_sp_ag_mxfp8_wait(
            comm_mem,
            routed_fp8, routed_sc,
            M, KIMI_ROUTED_HIDDEN, 0u, max_owner_rows, ag_slot, st);
        *sc_live_mask = 0u;
        *ga_live_mask = (1u << ag_slot);
        *pf_slot_cur  = (ag_slot + 1u) & (COMM_V5_PREFILL_SLOTS - 1u);
    }

    void finish(const __nv_bfloat16* norm, uint8_t* owner_fp8, uint8_t* owner_sc, uint8_t* routed_fp8,
                uint8_t* routed_sc, uint32_t max_owner_rows, cudaStream_t st) {
        const uint32_t slot = send_gather(norm, owner_fp8, owner_sc, max_owner_rows, st);
        wait_gather(routed_fp8, routed_sc, max_owner_rows, slot, st);
    }
};

}  // namespace kimi_prefill_v7
