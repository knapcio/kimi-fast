#pragma once

#include "../comm/comm_prefill_v5.cuh"
#include "prefill_slots.h"
#include "../prefill/moe_prefill_v7.cuh"
#include "../include/kimi_kernels.cuh"

namespace kimi_prefill_v7 {


extern "C" void kimi_ast_postwht_zip_send_split(
    const CommV5DevMem* mem, const float* accum_q14,
    const uint32_t* sign_ok, const uint32_t* sign_mask,
    uint32_t total_rows, uint32_t split_rows, uint32_t total_cols,
    uint32_t col_off, uint32_t slice_cols, uint32_t discard_accum,
    uint32_t prefill_slot, cudaStream_t stream, const uint32_t* zip_sums);

struct MoeRsOverlapState {
    using CollectFn = uint32_t (*)(void*, uint32_t, uint32_t, uint32_t*);
    using BarrierFn = void (*)(void*, cudaStream_t);

    const CommV5DevMem* comm_mem     = nullptr;
    const float*        moe_f32      = nullptr;
    float*              owner_rt     = nullptr;
    uint32_t            M            = 0u;
    uint32_t            split_rows   = 0u;  // 0: flat [0..M); >0: split-half [0..split_rows) + [split_rows..M)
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
    const uint32_t* zip_sums = nullptr;

    void send_slice(uint32_t col0, uint32_t cols, uint32_t slot, cudaStream_t cst) const {
        if (postwht) {
            // moe_f32 is dead after this pack (the owner reduce reads staging only; every later user of the
            // region writes it first), so its consumed lines are dropped from L2 instead of written back.
            if (split_rows != 0u) {
                if (zip_sums) {
                    kimi_ast_postwht_zip_send_split(comm_mem, moe_f32, &postwht->sign_out_ok,
                                                   postwht->sign_out_mask, M, split_rows,
                                                   KIMI_ROUTED_HIDDEN, col0, cols, 1u, slot, cst, zip_sums);
                    return;
                }
                kimi_comm_v5_prefill_postwht_scatter_send_split(comm_mem, moe_f32, &postwht->sign_out_ok,
                                                                postwht->sign_out_mask, M, split_rows,
                                                                KIMI_ROUTED_HIDDEN, col0, cols, 1u, slot, cst);
            } else {
                kimi_comm_v5_prefill_postwht_scatter_send(comm_mem, moe_f32, &postwht->sign_out_ok,
                                                          postwht->sign_out_mask, M, KIMI_ROUTED_HIDDEN,
                                                          col0, cols, 1u, slot, cst);
            }
        } else {
            if (split_rows != 0u) {
                kimi_comm_v5_prefill_row_col_scatter_send_f32_split(comm_mem, moe_f32, M, split_rows,
                                                                    KIMI_ROUTED_HIDDEN, col0, cols, slot, cst);
            } else {
                kimi_comm_v5_prefill_row_col_scatter_send_f32(comm_mem, moe_f32, M, KIMI_ROUTED_HIDDEN,
                                                              col0, cols, slot, cst);
            }
        }
    }

    void reduce_slice(uint32_t col0, uint32_t cols, uint32_t slot, cudaStream_t cst) const {
        float* dst = my_rt_rows ? owner_rt : nullptr;
        if (split_rows != 0u) {
            kimi_comm_v5_prefill_row_col_owner_reduce_f32_split(comm_mem, dst, M, split_rows,
                                                                KIMI_ROUTED_HIDDEN, col0, cols, slot, cst);
        } else {
            kimi_comm_v5_prefill_row_col_owner_reduce_f32(comm_mem, dst, M, KIMI_ROUTED_HIDDEN,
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

            s->reduce_slice(s->prev_col0, s->prev_slice_c, s->prev_slot, cst);
            *(s->sc_live_mask) = (1u << s->prev_slot) | (1u << cur_slot) |
                                 (s->has_prev2 ? (1u << s->prev2_slot) : 0u);
            *(s->ga_live_mask) = 0u;
        } else {
            // Safe fallback if all 8 slots were live at pass == 1 (shared_col_reduce filled 7 + pass 0 took 1):
            // retire prior slots via owner_reduce(pass - 1) first so >= 6 clean slots open without a barrier.
            s->reduce_slice(s->prev_col0, s->prev_slice_c, s->prev_slot, cst);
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
        if (split_rows && split_rows < M) cb.ast_zip_slot = &zip_sums;
        return cb;
    }

    uint32_t send_gather(const __nv_bfloat16* norm, uint8_t* owner_fp8, uint8_t* owner_sc,
                         uint32_t max_owner_rows, cudaStream_t st) {
        reduce_slice(prev_col0, prev_slice_c, prev_slot, st);
        *sc_live_mask = (1u << prev_slot) |
                       (has_prev2 ? (1u << prev2_slot) : 0u);
        *ga_live_mask = 0u;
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

    // Split-half finish: reduce pass 3, normalize + gather H0 on `st` so up_proj(H0) starts immediately,
    // then caller runs finish_split_h1() on `st_side` concurrently with up_proj(H0).
    void finish_split_h0(const __nv_bfloat16* norm, uint8_t* owner_fp8, uint8_t* owner_sc,
                         uint8_t* routed_fp8, uint8_t* routed_sc,
                         uint32_t pp_m0, uint32_t my_h0, uint32_t max_h0, cudaStream_t st) {
        reduce_slice(prev_col0, prev_slice_c, prev_slot, st);
        *sc_live_mask = (1u << prev_slot) | (has_prev2 ? (1u << prev2_slot) : 0u);
        *ga_live_mask = 0u;
        if (my_h0 > 0u) {
            kimi::launch_routed_norm_quant(owner_rt, norm, owner_fp8, owner_sc, nullptr, my_h0, st);
        }
        uint32_t ag_slot = 0u;
        if (collect_fn(collect_ctx, *ga_live_mask, 1u, &ag_slot) == 0u) {
            barrier_fn(barrier_ctx, st);
            (void)collect_fn(collect_ctx, *ga_live_mask, 1u, &ag_slot);
        }
        kimi_comm_v5_prefill_sp_ag_mxfp8_send(
            comm_mem, my_h0 ? owner_fp8 : nullptr, my_h0 ? owner_sc : nullptr,
            pp_m0, KIMI_ROUTED_HIDDEN, 0u, max_h0, ag_slot, st);
        kimi_comm_v5_prefill_sp_ag_mxfp8_wait(
            comm_mem, routed_fp8, routed_sc,
            pp_m0, KIMI_ROUTED_HIDDEN, 0u, max_h0, ag_slot, st);
        *sc_live_mask = 0u;
        *ga_live_mask = (1u << ag_slot);
        *pf_slot_cur  = (ag_slot + 1u) & (COMM_V5_PREFILL_SLOTS - 1u);
    }

    void finish_split_h1(const __nv_bfloat16* norm, uint8_t* owner_fp8, uint8_t* owner_sc,
                         uint8_t* routed_fp8, uint8_t* routed_sc,
                         uint32_t pp_m0, uint32_t pp_m1, uint32_t my_h0, uint32_t my_h1,
                         uint32_t max_h1, cudaStream_t st_side) {
        uint8_t* o_fp8 = owner_fp8 + uint64_t(my_h0) * KIMI_ROUTED_HIDDEN;
        uint8_t* o_sc  = owner_sc  + uint64_t(my_h0) * (KIMI_ROUTED_HIDDEN / 32u);
        if (my_h1 > 0u) {
            kimi::launch_routed_norm_quant(owner_rt + uint64_t(my_h0) * KIMI_ROUTED_HIDDEN,
                                           norm, o_fp8, o_sc, nullptr, my_h1, st_side);
        }
        uint32_t ag_slot = 0u;
        if (collect_fn(collect_ctx, *ga_live_mask, 1u, &ag_slot) == 0u) {
            barrier_fn(barrier_ctx, st_side);
            (void)collect_fn(collect_ctx, *ga_live_mask, 1u, &ag_slot);
        }
        kimi_comm_v5_prefill_sp_ag_mxfp8_send(
            comm_mem, my_h1 ? o_fp8 : nullptr, my_h1 ? o_sc : nullptr,
            pp_m1, KIMI_ROUTED_HIDDEN, 0u, max_h1, ag_slot, st_side);
        kimi_comm_v5_prefill_sp_ag_mxfp8_wait(
            comm_mem,
            routed_fp8 + uint64_t(pp_m0) * KIMI_ROUTED_HIDDEN,
            routed_sc  + uint64_t(pp_m0) * (KIMI_ROUTED_HIDDEN / 32u),
            pp_m1, KIMI_ROUTED_HIDDEN, 0u, max_h1, ag_slot, st_side);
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
