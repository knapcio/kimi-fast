// engine_api.cu — KimiEngine lifecycle/allocation, single-stream/batch dispatch & C ABI entrypoints
#include "engine_state.h"
#include "verbs_rails.h"
#include "l18_finch.h"
#include "t18_rides.h"
#include "tl18.h"
#include "slab18.h"
#include "b18_batch.h"
#if KIMI_C18_CREDIT || KIMI_C18_ARENA
#include "c18_credit.h"
#endif
#include "short_routed.cuh"
#include "spec_horizon.hpp"
#include "ast_rate.h"
#if KIMI_AST_STAGE_CREDIT
#include "ast_resident_head.h"
#endif
#include "../include/kimi_policy_switch.h"
#if KIMI_POLICY_FILE
#include "kimi_policy.h"
#endif
#if KIMI_STEP_TRACE
#include "kimi_trace.h"
#endif
#include "d2_sibling.h"
#include "dspark_passes.h"
#include "b18_policy.h"
#include "../sched/sched_internal.h"
#include "../sched/prefill_pick.h"
#include "../sched/restore_ancestors.h"
#include "batch_step_control.h"
#if KIMI_VISION
#include "vision_transport.h"
#endif
#include "../sched/prefill_plan.h"
#if KIMI_TM18 && KIMI_PREFILL_ONE_PASS_FORCE_REDO == 1
#include "tm18_check.h"
#endif

static_assert(SCHED_V7_PLAN_PAGE_TOKENS == SCHED_PAGE_TOKENS, "prefill_plan.h assumes the scheduler page size");
static_assert(int32_t(SCHED_ERR_KV_CAP) == KIMI_BATCH_ERR_KV_CAP, "acquire passes the KV-cap refusal through unchanged");

#include <cstddef>
#include <memory>
#if defined(KIMI_HAS_PREFILL_V7) && KIMI_PACKED_PREFILL
#include "../sched/packed_roots.h"
#endif
#if KIMI_DSPARK_CTX_WITH_TIP
#include "../sched/draft_tip.hpp"
#include "../dspark_tree/tip_window.hpp"
#endif

// Rank-0 trace of the first N speculative steps for draft A/Bs (`-DKIMI_SPEC_STEP_LOG=N`, default 0 = off): C=1
// steps here (P2STEP / P2TREE), batched steps in engine_batch.cu (P2BSTEP / P2BTREE).
#ifndef KIMI_SPEC_STEP_LOG
#define KIMI_SPEC_STEP_LOG 0
#endif

namespace kimi {

#if KIMI_SPEC_STEP_LOG > 0
// Steps logged so far: the C=1 and batched logs share this budget and number their lines from it.
uint64_t g_spec_step_log_steps = 0u;
#endif

KimiFastStatus run_dynamic_ctx_v6_sharded_pass_ex(
    KimiEngine* eng, uint32_t sid, const KimiStepState& eff_state, bool with_head,
    bool scratch_already_synced, ProfileAcc* prof);
#if KIMI_SHORT_SUFFIX_DECODE_PASS
KimiFastStatus run_short_suffix_pass(KimiEngine& e, const KimiStepState& state, bool with_head);
#endif
uint32_t get_synced_dsa_scr_cap(const BatchExecArena* ba);
uint32_t get_synced_dsa_scr_rows(const BatchExecArena* ba);
void     note_synced_dsa_scr(const BatchExecArena* ba, uint32_t need_keys, uint32_t need_rows);
void     reset_synced_dsa_scr(const BatchExecArena* ba);
bool     decode_graph_cache_legacy();
#if KIMI_UU_OVERLAP_PROBE
void     uu_overlap_probe_release(uint32_t rank, uint32_t sid);
void     uu_overlap_probe_shutdown(uint32_t rank);
#endif

// Host storage retained outside the device workspace estimates. Refresh at the reservation
// sites and on cold lazy admission, since scheduler token storage and result vectors can grow.
void KimiEngine::charge_serving_buffers() {
    using Plan = mla_mirror::RamPlan;
    uint64_t bytes = Plan::buffer_bytes(follower_tok_buf) + Plan::buffer_bytes(session.tokens()) +
                     Plan::buffer_bytes(batch_arena.tmp_pages_buf) + Plan::buffer_bytes(batch_graphs) +
                     Plan::buffer_bytes(last_step_logprobs);
    for (const auto& seq : batch_seqs) bytes += Plan::buffer_bytes(seq.last_logprobs);
    if (batch_arena.h_staging) bytes += sizeof(*batch_arena.h_staging);
    if (profile) bytes += Plan::buffer_bytes(profile->pool) + Plan::buffer_bytes(profile->spans);
    // superchunk_reservation() already includes pf_super_{sr,pg,off,lps}.
    ram_plan.set(Plan::serving_host, bytes);
}

// Host tables allocated by sched_v7_init, separately from its device slab / arena plan.
static uint64_t scheduler_host_bytes(const SchedEngine& s) {
    using Plan = mla_mirror::RamPlan;
    const auto& kv = s.kv_pool;
    const auto& kda = s.kda_pool;
    const auto& c = s.prefix_cache;
    const auto& scan = c.reclaim_scan;
    uint64_t bytes = sizeof(s) + Plan::buffer_bytes(s.seqs) + Plan::buffer_bytes(kv.refcount) +
                     Plan::buffer_bytes(kv.in_prefix_cache) + Plan::buffer_bytes(kv.repl_free) +
                     Plan::buffer_bytes(kv.alias_last_use) +
                     Plan::buffer_bytes(kv.owner_free) + Plan::buffer_bytes(kda.refcount) +
                     Plan::buffer_bytes(kda.generation) + Plan::buffer_bytes(kda.last_gpu_use_epoch) +
                     Plan::buffer_bytes(kda.in_prefix_cache) + Plan::buffer_bytes(kda.free_list) +
                     Plan::buffer_bytes(c.quote_nodes) + Plan::buffer_bytes(c.quote_free) +
                     Plan::buffer_bytes(c.quote_paths) + Plan::buffer_bytes(c.match_scratch) + Plan::buffer_bytes(c.repl_heap) +
                     Plan::buffer_bytes(scan.roots) + Plan::buffer_bytes(scan.order) +
                     Plan::buffer_bytes(scan.depth) + Plan::buffer_bytes(scan.parent_idx) +
                     Plan::buffer_bytes(scan.prev_ckpt_depth) + Plan::buffer_bytes(scan.ckpt_anc) +
                     Plan::buffer_bytes(scan.next_ckpt) + Plan::buffer_bytes(scan.below) + Plan::buffer_bytes(scan.branch);
    for (const auto& pages : kv.owner_free) bytes += Plan::buffer_bytes(pages);
#if KIMI_REPL_HEAD_DEMOTE
    bytes += Plan::buffer_bytes(s.demotions);
#endif
    return bytes;
}

void KimiEngine::charge_sequence_buffers() {
    using Plan = mla_mirror::RamPlan;
    uint64_t bytes = 0;
    for (const auto& seq : batch_seqs)
        bytes += Plan::buffer_bytes(seq.prompt_tokens) + Plan::buffer_bytes(seq.all_tokens);
    if (sched) {
        bytes += Plan::buffer_bytes(sched->prompt_stage) + sched->queue_memory.bytes() +
                 sched->kv_pool.queue_memory.bytes() + sched->kda_pool.queue_memory.bytes();
        // super_growth already reserves the full prefix node pool when superchunk is enabled.
#if defined(KIMI_HAS_PREFILL_V7) && KIMI_PREFILL_SUPERCHUNK
        if (!pf_super_enabled)
#endif
            bytes += sched_v7_prefix_reservation_bytes(sched->prefix_cache.nodes.size());

        for (const auto& seq : sched->seqs) {
            bytes += Plan::buffer_bytes(seq.tokens) + Plan::buffer_bytes(seq.kv_pages) +
                     Plan::buffer_bytes(seq.pinned_prefix_nodes) + Plan::buffer_bytes(seq.pending_spec_kda_slots) +
                     Plan::buffer_bytes(seq.pending_spec_kda_gens);
        }
    }
    ram_plan.set(Plan::sequence_host, bytes);
    ram_plan.set(Plan::sequence_sams, seq_sams.reserved_bytes());
}

static int32_t stop_control_mesh(KimiEngine* eng, int32_t local_rc) {
    return eng ? abort_step(*eng, eng->has_ctrl && eng->comm ? KIMI_BATCH_ERR_RDMA : local_rc) : local_rc;
}

#if KIMI_L2_PF_WIDE && KIMI_L2_PF_WIDE_CHECK
bool KimiEngine::l2_check_report(bool release, bool launched) {
    if (!l2_counts) return true;
    if (!release) ++l2_steps;
    decode_l2::CheckCounts vote[COMM_V5_MAX_RANKS];
    std::memset(vote, 0xff, sizeof(vote));
    auto& local = vote[has_ctrl ? cfg.rank : 0u];
    local = {};
    unsigned long long h[2]{};
    local.valid = launched && cudaStreamSynchronize(stream_main) == cudaSuccess &&
                  cudaMemcpy(h, l2_counts, sizeof(h), cudaMemcpyDeviceToHost) == cudaSuccess;
    local.bytes = h[0];
    local.mismatches = h[1];
    if (local.valid) {
        local.step_bytes = h[0] - l2_last_bytes;
        l2_last_bytes = h[0];
    }
    auto* raw = reinterpret_cast<uint8_t*>(vote);
    if (has_ctrl && !kimi_comm_v5_ctrl_allreduce_and_bytes(comm, raw, raw, sizeof(vote))) {
        stop_control_mesh(this, KIMI_FAST_ERR_RDMA);
        return false;
    }
    const unsigned ranks = has_ctrl ? cfg.world_size : 1u;
    const decode_l2::CheckReport report(vote, ranks);
    const auto& total = report.total;
    const bool ok = report.ok(ranks);
    if (!cfg.rank && (release || l2_steps == 1 || !(l2_steps % 64) || !ok))
        std::fprintf(stderr, "[l2-pf-check] %s steps=%llu bytes=%llu mismatches=%llu step_bytes=%llu "
                     "compared_ranks=%u/%u valid_ranks=%llu\n", release ? "release" : "step", l2_steps,
                     total.bytes, total.mismatches, total.step_bytes, report.compared_ranks, ranks, total.valid);
    if (!ok) stop_control_mesh(this, KIMI_FAST_ERR_CUDA);
    return ok;
}
#endif

#if KIMI_TURBO_DECODE_DYNK
void KimiEngine::report_dynk_steps(const char* when) const {
    if (cfg.rank || !turbo) return;
    std::fprintf(stderr, "[turbo r0] dynk_sequence_steps %s", when);
    for (unsigned i = 0; i < decode_dynk::kLevels; ++i)
        std::fprintf(stderr, " pct%u=%llu", decode_dynk::percent(i), (unsigned long long)dynk_steps[i]);
    std::fputc('\n', stderr);
}
#endif

#if KIMI_TURBO_DECODE_DYNK && KIMI_TURBO_DECODE_DYNK_STATS
// Rank 0 reports the actual surviving picks per eligible draft row and distinct experts per filtered layer.
void KimiEngine::decode_dynk_report(const char* when) {
    if (cfg.rank != 0u || !d_dynk_counts) return;
    unsigned long long c[decode_dynk::kCounters]{};
    if (cudaStreamSynchronize(stream_main) != cudaSuccess ||
        cudaMemcpy(c, d_dynk_counts, sizeof(c), cudaMemcpyDeviceToHost) != cudaSuccess) {
        std::fprintf(stderr, "[turbo r0] decode dynamic K counters unreadable (%s)\n", when);
        return;
    }
    const auto rows = c[decode_dynk::kCountRows], launches = c[decode_dynk::kCountLaunches];
    std::fprintf(stderr, "[turbo r0] decode dynamic K (%s): rows=%llu mean_kept=%.2f launches=%llu mean_union=%.1f\n",
                 when, rows, rows ? double(c[decode_dynk::kCountPicks]) / double(rows) : 0.0, launches,
                 launches ? double(c[decode_dynk::kCountUnion]) / double(launches) : 0.0);
}
#endif

#if KIMI_DSPARK_SHORTLIST_MERGE_CHECK
KimiFastStatus KimiEngine::shortlist_check_report(bool release) {
    if (!release) {
        ++shortlist_check_steps;
        if (shortlist_check_steps != 1 && shortlist_check_steps % 64 != 0) return KIMI_FAST_OK;
    }
    shortlist::CheckCounters h{};
    if (cudaStreamSynchronize(stream_main) != cudaSuccess ||
        cudaMemcpy(&h, d_shortlist_check, sizeof(h), cudaMemcpyDeviceToHost) != cudaSuccess) {
        std::fprintf(stderr, "[shortlist-check] rank=%u counters unavailable\n", cfg.rank);
        return KimiFastStatus(stop_control_mesh(this, KIMI_FAST_ERR_CUDA));
    }
    if (cfg.rank == 0u || h.mismatches != 0) {
        std::fprintf(stderr, "[shortlist-check] %s rank=%u steps=%llu rows=%llu mismatches=%llu\n",
                     release ? "release" : "step", cfg.rank, shortlist_check_steps, h.rows, h.mismatches);
    }
    if (h.mismatches != 0) return KimiFastStatus(stop_control_mesh(this, KIMI_FAST_ERR_CUDA));
    return KIMI_FAST_OK;
}
#endif

#if KIMI_W6A8_REG80 && KIMI_W6A8_REG80_CHECK
bool KimiEngine::w6_check_report(bool release) {
    if (!release && ++w6_check_steps != 1 && w6_check_steps % 64 != 0) return true;
    W6CheckCounts draft{}, turbo{};
    auto rc = cudaStreamSynchronize(stream_main);
    if (rc == cudaSuccess && stream_side) rc = cudaStreamSynchronize(stream_side);
    if (rc == cudaSuccess) rc = ::kimi::dspark::draft_w6_check_counts(&draft);
    if (rc == cudaSuccess) rc = turbo_w6_check_counts(&turbo);
    if (rc != cudaSuccess) {
        std::fprintf(stderr, "[w6a8-check] r%u counters unavailable: %s\n", cfg.rank, cudaGetErrorString(rc));
        return false;
    }
    if (cfg.rank != 0u && !draft.mismatches && !turbo.mismatches) return true;
    std::fprintf(stderr, "[w6a8-check] r%u %s steps=%llu draft_outputs=%llu draft_mismatches=%llu "
                 "turbo_outputs=%llu turbo_mismatches=%llu\n", cfg.rank, release ? "release" : "step",
                 (unsigned long long)w6_check_steps, draft.outputs, draft.mismatches, turbo.outputs, turbo.mismatches);
    return true;
}
#endif

KimiEngine::~KimiEngine() {
#if KIMI_TM18
    if (turbo) tm18_stats.report(cfg.rank);
#endif
#if KIMI_STEP_TRACE
    trace::close(stderr, "[kimi_fast r0]");
#endif
    if (comm) kimi_comm_v5_inject_error(comm, COMM_V5_ERR_STOPPED);
    if (stream_main) cudaStreamSynchronize(stream_main);
    if (stream_side) cudaStreamSynchronize(stream_side);
#if KIMI_VISION
    vision.release();
#endif
#if KIMI_W6A8_REG80 && KIMI_W6A8_REG80_CHECK
    if (stream_main) w6_check_report(true);
#endif
#if KIMI_UU_OVERLAP_PROBE
    uu_overlap_probe_shutdown(cfg.rank);
#endif
#if KIMI_DSPARK_SHORTLIST_MERGE_CHECK
    if (d_shortlist_check) {
        if (shortlist_check_steps) shortlist_check_report(true);
        cudaFree(d_shortlist_check);
    }
#endif
#if KIMI_MOE_DOWN_PIPELINED
    pipeline.free();
#endif
    if (sam_ctx) { sam_grace_free(sam_ctx); sam_ctx = nullptr; }
    if (c1_graph_stats.captures + c1_graph_stats.replays + batch_graph_stats.captures + batch_graph_stats.replays > 0u) {
        std::fprintf(stderr,
                     "[kimi_fast r%u] graph cache totals: c1 captures=%llu replays=%llu capture_ms=%.1f, "
                     "batch captures=%llu replays=%llu capture_ms=%.1f\n",
                     cfg.rank, (unsigned long long)c1_graph_stats.captures,
                     (unsigned long long)c1_graph_stats.replays, double(c1_graph_stats.capture_us) / 1000.0,
                     (unsigned long long)batch_graph_stats.captures, (unsigned long long)batch_graph_stats.replays,
                     double(batch_graph_stats.capture_us) / 1000.0);
    }
    invalidate_batch_decode_graphs();
    if (nvme_cache) { nvme_cache_close(nvme_cache); nvme_cache = nullptr; }
    if (sched) { sched_v7_free(sched); sched = nullptr; }
    batch_arena.free();
    if (dspark_ctx) { dspark_tree_free(dspark_ctx); dspark_ctx = nullptr; }
    if (comm) { kimi_comm_v5_shutdown(comm); comm = nullptr; }
    for (auto& mode : verify_graphs) {
        for (auto& slot : mode) {
#if KIMI_C1_SHORT_UNFUSED
            if (slot.short_exec) cudaGraphExecDestroy(slot.short_exec);
#endif
            if (slot.exec) cudaGraphExecDestroy(slot.exec);
            if (slot.graph) cudaGraphDestroy(slot.graph);
        }
    }
    if (graph_prefill_exec) cudaGraphExecDestroy(graph_prefill_exec);
    if (graph_prefill) cudaGraphDestroy(graph_prefill);
    pf_ws.free();
    moe_dec_wht.release();
#ifdef KIMI_HAS_PREFILL_V7
    pf_v7_ws.free();
#if KIMI_PACKED_PREFILL
    packed_pf_ws.free();
#endif
    pf_replicas.free();
#endif
    if (ctx_scratch_ok) {
        ctx_v6_dsa_scratch_free(&dsa_scratch);
        ctx_v6_mla_scratch_free(&mla_scratch);
        ctx_scratch_ok = false;
    }
    for (auto& pool : ctx_pools) ctx_v6_pool_free(&pool);
    ctx_pools.clear();
    if (h_pinned_lp_shards) cudaFreeHost(h_pinned_lp_shards);
    if (h_pinned_lp_row_idx) cudaFreeHost(h_pinned_lp_row_idx);
    if (h_pinned_acc_path) cudaFreeHost(h_pinned_acc_path);
    if (h_pinned_abs_pos) cudaFreeHost(h_pinned_abs_pos);
    if (h_pinned_depths) cudaFreeHost(h_pinned_depths);
    if (h_pinned_tokens) cudaFreeHost(h_pinned_tokens);
    if (d_out_tokens) cudaFree(d_out_tokens);
    if (h_pinned_edv_path_prob) cudaFreeHost(h_pinned_edv_path_prob);
    if (d_edv_path_prob) cudaFree(d_edv_path_prob);
#if KIMI_TURBO_BATCH_EDV
    if (d_edv_segs) cudaFree(d_edv_segs);
#endif
#if KIMI_TURBO_DECODE_DYNK && KIMI_TURBO_DECODE_DYNK_STATS
    if (d_dynk_counts) cudaFree(d_dynk_counts);
#endif
#if KIMI_C1_RESIDUAL_FUSED_CHECK
    if (h_residual_mismatches) cudaFreeHost(h_residual_mismatches);
#endif
    if (h_pinned_state) cudaFreeHost(h_pinned_state);
    if (d_state) cudaFree(d_state);
    if (act_dev_ptr) cudaFree(act_dev_ptr);
    if (state_dev_ptr) cudaFree(state_dev_ptr);
    if (ev_tap_join) cudaEventDestroy(ev_tap_join);
    if (ev_tap_split) cudaEventDestroy(ev_tap_split);
    if (ev_commit_done) cudaEventDestroy(ev_commit_done);
    if (ev_state_dma) cudaEventDestroy(ev_state_dma);
    if (ev_t1) cudaEventDestroy(ev_t1);
    if (ev_t0) cudaEventDestroy(ev_t0);
    if (ev_join) cudaEventDestroy(ev_join);
    if (ev_split) cudaEventDestroy(ev_split);
    if (turbo) {  // before the streams go away: the expansion scratch is keyed by them
        turbo_release(*turbo);
        delete turbo;
        turbo = nullptr;
    }
    if (z2b) {  // before the streams go away (decode scratch) and before the pack slabs are freed
        z2b_release(*z2b);
        delete z2b;
        z2b = nullptr;
    }
    if (stream_side) cudaStreamDestroy(stream_side);
    if (stream_main) cudaStreamDestroy(stream_main);
    dspark.free();
    if (pack_v6_handle) {
        // Clear non-owning pointer aliases before freeing pack_v6 VMM slabs!
        for (auto& L : layers) L.moe_tp6_buf.ptr = nullptr;
        embed_buf.free();
        free_pack_v6_bridge(pack_v6_handle);
        pack_v6_handle = nullptr;
    } else {
        lm_head_buf.free();
        embed_buf.free();
        for (auto& L : layers) {
            L.moe_tp6_buf.free();
            L.shared_k2_buf.free();
            L.dense_buf.free();
        }
    }
}

int KimiEngine::dspark_allreduce_cb(void* user, __nv_bfloat16* buf, uint32_t rows, uint32_t cols, cudaStream_t st) {
    auto* eng = static_cast<KimiEngine*>(user);
    if (!eng || !eng->rdma_enabled) return 0;
    kimi_comm_v5_ar_bf16_fused(&eng->comm_mem, buf, buf, rows * cols, COMM_V5_SLOT_AUX, nullptr, 0u, st);
    return 0;
}

int KimiEngine::dspark_shortlist_merge_cb(void* user, uint32_t* short_ids, float* short_vals,
                                     float* short_lse, uint32_t rows, cudaStream_t st) {
    auto* eng = static_cast<KimiEngine*>(user);
    if (!eng || !eng->rdma_enabled) return 0;
    launch_comm_v5_shortlist_merge(eng->comm_mem, short_ids, short_vals, short_lse, rows, COMM_V5_SLOT_AUX,
#if KIMI_DSPARK_SHORTLIST_MERGE_CHECK
                                   eng->d_shortlist_check,
#endif
                                   st);
    return 0;
}

int KimiEngine::dspark_fc_allgather_cb(void* user, const __nv_bfloat16* local_in, uint32_t local_cols,
                                       __nv_bfloat16* full_out, uint32_t rows, cudaStream_t st) {
    auto* eng = static_cast<KimiEngine*>(user);
    if (!eng || !eng->rdma_enabled) return 0;
    launch_comm_v5_up_allgather_add_residual_f32(
        eng->comm_mem, local_in, local_cols, nullptr, full_out,
        nullptr, rows, COMM_V5_SLOT_AUX, st, 3);
    return 0;
}

bool KimiEngine::alloc_activations_and_state(uint32_t max_ctx_tokens) {
    kv_cap = std::max<uint32_t>(max_ctx_tokens, 2048u);
    if (kv_cap > 262144u) kv_cap = 262144u;
    // Round kv_cap up to CTX_V6_PAGE_TOKENS (256) so paged layout is 100% aligned
    kv_cap = (kv_cap + CTX_V6_PAGE_TOKENS - 1u) & ~(CTX_V6_PAGE_TOKENS - 1u);

    // GPU-local activation arena (88 MiB pure device memory, includes 3.67 MiB deterministic MoE partials!)
#if KIMI_L2_PF_WIDE && KIMI_L2_PF_WIDE_CHECK
    const size_t standard_act_bytes = (88ull << 20) + l2_check_bytes;
#else
    const size_t standard_act_bytes = 88ull << 20;
#endif
#if KIMI_AST_GLINT
    const size_t act_bytes=standard_act_bytes+(128ull<<10u);
#else
    const size_t act_bytes=standard_act_bytes;
#endif
    if (cudaMalloc(&act_dev_ptr, act_bytes) != cudaSuccess) return false;
    if (cudaMemsetAsync(act_dev_ptr, 0, act_bytes, stream_main) != cudaSuccess ||
        cudaStreamSynchronize(stream_main) != cudaSuccess) return false;
    uint8_t* p = static_cast<uint8_t*>(act_dev_ptr);
    size_t off = 0;
    auto bump = [&](size_t n) -> void* {
        off = (off + 255ull) & ~255ull;
        if (off + n > act_bytes) return nullptr;
        void* r = p + off;
        off += n;
        return r;
    };

    for (int b = 0; b <= KIMI_MAX_BANK + 1; b++) {
        attn_bank[b] = static_cast<__nv_bfloat16*>(bump(16ull * KIMI_HIDDEN * 2ull));
    }
    norm_bf16  = static_cast<__nv_bfloat16*>(bump(16ull * KIMI_HIDDEN * 2ull));
    norm_fp8   = static_cast<uint8_t*>(bump(16ull * KIMI_HIDDEN));
    norm_sc    = static_cast<uint8_t*>(bump(16ull * (KIMI_HIDDEN / 32u)));
    qkvg_out   = static_cast<__nv_bfloat16*>(bump(16ull * 8192ull * 2ull));
    fa_out     = static_cast<__nv_bfloat16*>(bump(16ull * 128ull * 2ull));
    fa_fp8     = static_cast<uint8_t*>(bump(16ull * 128ull));
    fa_sc      = static_cast<uint8_t*>(bump(16ull * 4ull));
    fb_out     = static_cast<__nv_bfloat16*>(bump(16ull * 2048ull * 2ull));
    b_out      = static_cast<__nv_bfloat16*>(bump(16ull * 16ull * 2ull));
    kda_y_f32.y = static_cast<float*>(bump(size_t(KIMI_MAX_DECODE_M) * KIMI_KDA_OUT_TP6 * sizeof(float)));
    kda_y_f32.arrivals = static_cast<uint32_t*>(bump(KIMI_HEADS_TP6 * sizeof(uint32_t)));
    if (!kda_y_f32.y || !kda_y_f32.arrivals) return false;
    attn_out   = static_cast<__nv_bfloat16*>(bump(16ull * 2048ull * 2ull));
    attn_fp8   = static_cast<uint8_t*>(bump(16ull * 2048ull));
    attn_sc    = static_cast<uint8_t*>(bump(16ull * 64ull));
    proj_out   = static_cast<__nv_bfloat16*>(bump(16ull * KIMI_HIDDEN * 2ull));
    ar_out     = static_cast<__nv_bfloat16*>(bump(16ull * KIMI_HIDDEN * 2ull));
    ms_pack_in_f32 = static_cast<float*>(bump(16ull * KIMI_MOE_SHARED_COLS * 4ull));
    ms_pack_ar_f32 = static_cast<float*>(bump(16ull * KIMI_MOE_SHARED_COLS * 4ull));
    down_lat_local = static_cast<__nv_bfloat16*>(bump(16ull * 608ull * 2ull));
    down_lat   = static_cast<__nv_bfloat16*>(bump(16ull * KIMI_ROUTED_HIDDEN * 2ull));
    up_local   = static_cast<__nv_bfloat16*>(bump(16ull * 1216ull * 2ull));
    router_local_cands = static_cast<RouterCand*>(bump(16ull * KIMI_TOP_K * sizeof(RouterCand)));
    moe_accum    = static_cast<float*>(bump(16ull * KIMI_ROUTED_HIDDEN * 4ull));
    moe_partials = static_cast<float*>(bump(16ull * KIMI_TOP_K * KIMI_ROUTED_HIDDEN * 4ull));
    routed_fp8   = static_cast<uint8_t*>(bump(16ull * KIMI_ROUTED_HIDDEN));
    routed_sc  = static_cast<uint8_t*>(bump(16ull * (KIMI_ROUTED_HIDDEN / 32u)));
    shared_out = static_cast<float*>(bump(16ull * KIMI_HIDDEN * 4ull));
    shared_part = static_cast<float*>(bump(KIMI_SHARED_K2_PART_FLOATS * sizeof(float)));
    shared_bt  = static_cast<uint32_t*>(bump(8ull * 512ull * 4ull));
    router_scr = static_cast<float*>(bump(16ull * KIMI_EXPERTS * 4ull));
    topk_ids   = static_cast<uint32_t*>(bump(16ull * KIMI_TOP_K * 4ull));
    topk_gates = static_cast<float*>(bump(16ull * KIMI_TOP_K * 4ull));
    moe_groups = static_cast<ActiveExpertGroup*>(bump(256ull * sizeof(ActiveExpertGroup)));
    d_num_groups = static_cast<uint32_t*>(bump(256ull));
    down_btab  = static_cast<uint32_t*>(bump(256ull * 4ull * 512ull * 4ull));
    dense_gate = static_cast<__nv_bfloat16*>(bump(16ull * 5632ull * 2ull));
    dense_up   = static_cast<__nv_bfloat16*>(bump(16ull * 5632ull * 2ull));
    dense_fp8  = static_cast<uint8_t*>(bump(16ull * 5632ull));
    dense_sc   = static_cast<uint8_t*>(bump(16ull * 176ull));
    mla_qa_out = static_cast<__nv_bfloat16*>(bump(16ull * 1536ull * 2ull));
    mla_qr_fp8 = static_cast<uint8_t*>(bump(16ull * 1536ull));
    mla_qr_sc  = static_cast<uint8_t*>(bump(16ull * 48ull));
    mla_qb_out = static_cast<__nv_bfloat16*>(bump(16ull * 3072ull * 2ull));
    mla_kva_out = static_cast<__nv_bfloat16*>(bump(16ull * 576ull * 2ull));
    mla_q_nope = static_cast<__nv_bfloat16*>(bump(16ull * 16ull * 512ull * 2ull));
    mla_q_rope = static_cast<__nv_bfloat16*>(bump(16ull * 16ull * 64ull * 2ull));
    mla_out_lat = static_cast<__nv_bfloat16*>(bump(16ull * 16ull * 512ull * 2ull));
    mla_part_acc = static_cast<float*>(bump(16ull * 8ull * 16ull * 512ull * 4ull));
    mla_part_ml  = static_cast<float*>(bump(16ull * 8ull * 16ull * 2ull * 4ull));
    dsa_q_out    = static_cast<__nv_bfloat16*>(bump(16ull * 4096ull * 2ull));
    dsa_k_out    = static_cast<__nv_bfloat16*>(bump(16ull * 128ull * 2ull));
    dsa_w_out    = static_cast<__nv_bfloat16*>(bump(16ull * 32ull * 2ull));
    dsa_topk_slots  = static_cast<uint32_t*>(bump(16ull * KIMI_IDX_KEEP * 4ull));
    dsa_topk_pos    = static_cast<uint32_t*>(bump(16ull * KIMI_IDX_KEEP * 4ull));
    dsa_topk_scores = static_cast<float*>(bump(16ull * KIMI_IDX_KEEP * 4ull));
    dsa_topk_counts = static_cast<uint32_t*>(bump(16ull * 4ull));
    d_node_depths   = static_cast<uint32_t*>(bump(16ull * 4ull));
    dspark_taps          = static_cast<__nv_bfloat16*>(bump(5ull * 16ull * KIMI_HIDDEN * 2ull));
    dspark_acc_taps      = static_cast<__nv_bfloat16*>(bump(5ull * 16ull * KIMI_HIDDEN * 2ull));
    dspark_fc_tap_q      = static_cast<uint8_t*>(bump(16ull * KIMI_HIDDEN));
    dspark_fc_tap_s      = static_cast<uint8_t*>(bump(16ull * (KIMI_HIDDEN / 32u)));
    dspark_fc_acc_f32    = static_cast<float*>(bump(16ull * KIMI_HIDDEN * 4ull));
    dspark_fc_local_bf16 = static_cast<__nv_bfloat16*>(bump(16ull * 1216ull * 2ull));
    dspark_ctx_all_bf16  = static_cast<__nv_bfloat16*>(bump(16ull * KIMI_HIDDEN * 2ull));
    dspark_acc_ctx_bf16  = static_cast<__nv_bfloat16*>(bump(16ull * KIMI_HIDDEN * 2ull));
    logits_local = static_cast<__nv_bfloat16*>(bump(16ull * 27312ull * 2ull));
    argmax_val = static_cast<float*>(bump(16ull * 4ull));
    argmax_id  = static_cast<uint32_t*>(bump(16ull * 4ull));
    d_abs_pos  = static_cast<uint64_t*>(bump(16ull * 8ull));
    d_acc_path = static_cast<uint32_t*>(bump(KIMI_MAX_DECODE_M * 4ull));
    d_gumbel_pairs_f64 = static_cast<KimiLmHeadArgmaxPairF64*>(bump(16ull * sizeof(KimiLmHeadArgmaxPairF64)));
    d_lp_row_idx       = static_cast<uint32_t*>(bump(KIMI_MAX_DECODE_M * 4ull));
    d_lp_local_shards  = static_cast<KimiLogprobShard*>(bump(KIMI_MAX_DECODE_M * sizeof(KimiLogprobShard)));
    d_lp_all_shards    = static_cast<KimiLogprobShard*>(bump(KIMI_TP_RANKS * KIMI_MAX_DECODE_M * sizeof(KimiLogprobShard)));
    if (!d_gumbel_pairs_f64 || !d_lp_all_shards) return false;
#if KIMI_C1_RESIDUAL_FUSED_CHECK
    residual_mismatches = static_cast<unsigned long long*>(bump(sizeof(*residual_mismatches)));
    if (!residual_mismatches ||
        cudaMallocHost(&h_residual_mismatches, sizeof(*h_residual_mismatches)) != cudaSuccess) return false;
#endif
#if KIMI_C1_SHORT_UNFUSED_CHECK
    short_ref = static_cast<uint8_t*>(bump(kShortRefBytes));
    short_counts = static_cast<unsigned long long*>(bump(2 * sizeof(*short_counts)));
    if (!short_ref || !short_counts) return false;
#endif

#if KIMI_L2_PF_WIDE
#if KIMI_AST_GLINT
    constexpr size_t packet=8u*352u*sizeof(__nv_bfloat16);
    static_assert(7u*packet+sizeof(decode_l2::Plan)*KIMI_NUM_LAYERS+768u<=(128u<<10u));
    ast_glint_local=static_cast<__nv_bfloat16*>(bump(packet));
    ast_glint_all=static_cast<__nv_bfloat16*>(bump(6u*packet));
    if(!ast_glint_local || !ast_glint_all)return false;
#endif
    auto* plans = static_cast<decode_l2::Plan*>(bump(sizeof(decode_l2::Plan) * l2_layouts * KIMI_NUM_LAYERS));
    if (!plans || !init_attn_windows(plans)) return false;
#endif
#if KIMI_L2_PF_WIDE && KIMI_L2_PF_WIDE_CHECK
    l2_ref = static_cast<__nv_bfloat16*>(bump(l2_ref_bytes));
    l2_counts = static_cast<unsigned long long*>(bump(2u * sizeof(*l2_counts)));
    l2_cold = static_cast<uint32_t*>(bump(decode_l2::cold_bytes));
    if (!l2_ref || !l2_counts || !l2_cold) return false;
#endif

    // GPU-local KDA state arena (69 KDA layers, v7 Log-Structured Tree-KDA saves 1.05 GiB/rank!) + zero-copy ctx_v6 pools!
    uint32_t n_kda = 0, n_mla = 0;
    for (uint32_t l = 0; l < num_layers; l++) {
        if (layers[l].is_mla) n_mla++; else n_kda++;
    }
    size_t kda_one       = 16ull * 128ull * 128ull * 4ull;   // 1 MiB committed root
    size_t log_one       = KIMI_KDA_LOG_LAYER_BYTES;         // 397 KiB compact tree log (vs 16 MiB!)
    size_t conv_one      = 3ull * 3ull * 2048ull * 2ull;     // 36 KiB
    size_t conv_tree_one = 16ull * conv_one;                 // 576 KiB
    // The scheduler owns the committed roots after the C=1 mirror is flushed.
    // Wide verify overlays that idle per-layer slab with update logs and raw Q/K/V.
    const size_t legacy_stride = kda_one + log_one + conv_one + conv_tree_one;
    const size_t wide_stride = SCHED_MAX_BATCH_ROWS * (log_one / KIMI_MAX_DECODE_M + conv_one / 3u);
    const size_t layer_stride = std::max(legacy_stride, wide_stride);
    wide_kda_extra_per_layer = layer_stride - legacy_stride;
    size_t total_st = uint64_t(n_kda) * (layer_stride + 4096ull) + (4ull << 20);
    if (cudaMalloc(&state_dev_ptr, total_st) != cudaSuccess) return false;
    cudaMemset(state_dev_ptr, 0, total_st);

    uint8_t* sp = static_cast<uint8_t*>(state_dev_ptr);
    size_t soff = 0;
    auto sbump = [&](size_t n) -> void* {
        soff = (soff + 255ull) & ~255ull;
        void* r = sp + soff;
        soff += n;
        return r;
    };
    kda_states.resize(n_kda);
    kda_tree_logs.resize(n_kda);
    conv_hist.resize(n_kda);
    conv_tree_hist.resize(n_kda);
    for (uint32_t i = 0; i < n_kda; i++) {
        kda_states[i]     = static_cast<float*>(sbump(kda_one));
        kda_tree_logs[i]  = static_cast<float*>(sbump(log_one));
        conv_hist[i]      = static_cast<__nv_bfloat16*>(sbump(conv_one));
        conv_tree_hist[i] = static_cast<__nv_bfloat16*>(sbump(conv_tree_one));
        soff += layer_stride - legacy_stride;
    }

    // Allocate replicated ctx_v6 pools (world_size=1 -> flat contiguous d_mla_pages == mla_kv_cache!)
    ctx_pools.resize(n_mla);
    dsa_bounds_dirty.assign(n_mla, false);
    CtxV6PoolConfig pcfg{};
    pcfg.max_context   = kv_cap;
    pcfg.rank          = 0u;
    pcfg.world_size    = 1u;
    pcfg.enable_bounds = 1u;
    for (uint32_t i = 0; i < n_mla; i++) {
        if (ctx_v6_pool_init(&pcfg, &ctx_pools[i]) != KIMI_FAST_OK) return false;
    }
    if (n_mla > 0u) {
        uint32_t max_pages = (kv_cap + CTX_V6_PAGE_TOKENS - 1u) >> CTX_V6_PAGE_SHIFT;
        if (ctx_v6_dsa_scratch_init(max_pages, CTX_V6_MAX_M, &dsa_scratch) != KIMI_FAST_OK ||
            ctx_v6_mla_scratch_init(CTX_V6_MAX_M, &mla_scratch) != KIMI_FAST_OK) {
            return false;
        }
        ctx_scratch_ok = true;
    }

    // Upload flat device pointer tables once into state_dev_ptr (for 1-kernel C1 slab sync!)
    d_eng_kda_ptrs       = static_cast<float**>(sbump(std::max<size_t>(n_kda, 1u) * sizeof(float*)));
    d_eng_conv_ptrs      = static_cast<__nv_bfloat16**>(sbump(std::max<size_t>(n_kda, 1u) * sizeof(__nv_bfloat16*)));
    d_ctx_mla_ptrs       = static_cast<__nv_bfloat16**>(sbump(std::max<size_t>(n_mla, 1u) * sizeof(__nv_bfloat16*)));
    d_ctx_dsa_ptrs       = static_cast<__nv_bfloat16**>(sbump(std::max<size_t>(n_mla, 1u) * sizeof(__nv_bfloat16*)));
    d_ctx_stage_mla_ptrs = static_cast<__nv_bfloat16**>(sbump(std::max<size_t>(n_mla, 1u) * sizeof(__nv_bfloat16*)));
    d_ctx_stage_dsa_ptrs = static_cast<__nv_bfloat16**>(sbump(std::max<size_t>(n_mla, 1u) * sizeof(__nv_bfloat16*)));
    if (n_kda > 0u) {
        if (cudaMemcpy(d_eng_kda_ptrs, kda_states.data(), n_kda * sizeof(float*), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(d_eng_conv_ptrs, conv_hist.data(), n_kda * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice) != cudaSuccess) {
            return false;
        }
    }
    if (n_mla > 0u) {
        std::vector<__nv_bfloat16*> h_mla(n_mla), h_dsa(n_mla), h_smla(n_mla), h_sdsa(n_mla);
        for (uint32_t i = 0; i < n_mla; i++) {
            h_mla[i]  = ctx_pools[i].d_mla_pages;
            h_dsa[i]  = ctx_pools[i].d_dsa_pages;
            h_smla[i] = ctx_pools[i].d_stage_mla;
            h_sdsa[i] = ctx_pools[i].d_stage_dsa;
        }
        if (cudaMemcpy(d_ctx_mla_ptrs, h_mla.data(), n_mla * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(d_ctx_dsa_ptrs, h_dsa.data(), n_mla * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(d_ctx_stage_mla_ptrs, h_smla.data(), n_mla * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(d_ctx_stage_dsa_ptrs, h_sdsa.data(), n_mla * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice) != cudaSuccess) {
            return false;
        }
    }
    return true;
}


#if KIMI_STEP_TRACE
// Modelled tokens per ms of verifying rows [0, m) under `p` (0 when a probability on the way is unknown).
static float trace_horizon_j(const DSparkDraftTree& t, uint32_t m, const spec_boost::SpecHorizonPolicy& p) {
    if (m == 0u || m > t.num_nodes || m > DSPARK_MAX_TREE_NODES) return 0.0f;
    float tok = 1.0f;
    for (uint32_t i = 1u; i < m; ++i) {
        if (!spec_boost::spec_horizon_valid_prob(t.path_prob[i])) return 0.0f;
        tok += t.path_prob[i];
    }
    const float cost = spec_boost::spec_horizon_step_cost(m, p);
    return cost > 0.0f ? tok / cost : 0.0f;
}

// Rank 0 with a trace open: the candidate tree before the trim and the horizon's choice (kimi_trace.h, C=1).
static void trace_note_horizon(const DSparkDraftTree& tree, bool has_confidence, bool turbo_edv,
                               const spec_boost::SpecHorizonPolicy& policy, uint32_t rows, uint8_t band) {
    auto& c = trace::state().c1;
    c = trace::Capture{};
    c.valid = true;
    c.path = trace::kPathNarrow;
    c.horizon_rows = uint8_t(rows);
    c.band = band;
    c.flags = uint8_t((policy.static_buckets ? trace::kFlagStaticBuckets : 0u) |
                      (has_confidence ? trace::kFlagConfHead : 0u) | (turbo_edv ? trace::kFlagTurboEdv : 0u));
    trace::capture_tree(c, tree, rows);
    c.j_chosen = trace_horizon_j(tree, rows, policy);
    c.j_default = trace_horizon_j(tree, policy.default_rows, policy);
}
#endif

uint32_t KimiEngine::choose_verify_budget(const DSparkDraftTree& tree, bool has_confidence,
                                          uint32_t row_cap, bool static_buckets, bool turbo_edv,
                                          [[maybe_unused]] uint32_t kv_len) {
#if KIMI_POLICY_FILE
    // The run-time parameters (kimi_policy.h); without a policy file they equal the constant form below.
    // With KIMI_HORIZON_CTX_BANDS and horizon.bands=1 the step's context band picks the cost table.
    [[maybe_unused]] const uint8_t band = policy::horizon_band(turbo_edv, kv_len);
    spec_boost::SpecHorizonPolicy policy = policy::horizon_policy(turbo_edv, band);
#else
    spec_boost::SpecHorizonPolicy policy = turbo_edv ? spec_boost::spec_horizon_turbo_edv_policy()
                                                     : spec_boost::SpecHorizonPolicy{};
    policy.low_conf       = spec_dyn_m4_conf;
    policy.deep_conf      = spec_dyn_m8_conf;
    [[maybe_unused]] constexpr uint8_t band = 0xFF;
#endif
    policy.static_buckets = static_buckets;
#if KIMI_STEP_TRACE
    const uint32_t rows = spec_boost::spec_horizon_rows(tree, has_confidence, row_cap, policy);
    if (trace::active()) trace_note_horizon(tree, has_confidence, turbo_edv, policy, rows, band);
    return rows;
#else
    return spec_boost::spec_horizon_rows(tree, has_confidence, row_cap, policy);
#endif
}

#if KIMI_STEP_TRACE
// ---- Rank-0 step trace (kimi_trace.h): one STEP record per sequence per kimi_fast_batch_step call. ----
// Start of a step: what the records need from before the step (context, dynamic K level, the wide-copy proposal).
// copy_rows() caches its answer per history length and broadcast_batch_step already asked it, so asking here changes
// nothing the step decides (the P2WIDE trace relies on the same).
static void trace_step_begin(KimiEngine* eng, const uint32_t* ids, uint32_t n) {
    auto& s = trace::state();
    s.c1 = trace::Capture{};
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t sid = ids[i];
        if (sid >= trace::kMaxSeqs) continue;
        auto& m = eng->batch_seqs[sid];
        s.kv_before[sid] = m.committed_pos();
#if KIMI_TURBO_DECODE_DYNK
        s.dynk_before[sid] = eng->turbo ? m.dynk.level : uint8_t(0xFF);
#else
        s.dynk_before[sid] = 0xFF;
#endif
        const uint32_t rows = eng->wide_results ? eng->copy_rows(sid, SCHED_MAX_BATCH_ROWS) : 0u;
        const bool fresh = eng->wide_results && m.copy_history_len == m.all_tokens.size();
        s.wide_rows[sid] = uint16_t(rows);
        s.wide_src[sid] = fresh ? uint8_t(m.copy_bet.source) : 0u;
        s.wide_held[sid] = fresh && m.copy_bet.held ? 1u : 0u;
        s.wide_bet[sid] = fresh ? uint16_t(m.copy_bet.rows) : 0u;
        s.wide_match[sid] = fresh ? uint16_t(m.copy_bet.match) : 0u;
    }
}

static void trace_step_end(KimiEngine* eng, const uint32_t* ids, uint32_t n, const KimiBatchSeqResult* res,
                           int32_t rc, uint64_t t0_us) {
    auto& s = trace::state();
    const auto a0 = std::chrono::steady_clock::now();
    const uint64_t t_end = trace::now_us();
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t sid = ids[i];
        if (sid >= trace::kMaxSeqs) continue;
        const KimiBatchSeqResult& r = res[i];
        trace::StepRecord h{};
        h.step = s.step;
        h.t_us = t_end;
        h.step_us = uint32_t(t_end - t0_us);
        h.seq = sid;
        h.kv = s.kv_before[sid];
        h.n_seqs = uint8_t(n);
        h.band = 0xFF;
        h.dynk_level = s.dynk_before[sid];
        h.step_conf[0] = h.step_conf[1] = h.step_conf[2] = 0xFFFF;
        h.wide_src = s.wide_src[sid];
        h.wide_held = s.wide_held[sid];
        h.wide_bet = s.wide_bet[sid];
        h.wide_match = s.wide_match[sid];
        const bool ok = rc == KIMI_BATCH_OK && r.status >= 0;
        uint8_t flags = uint8_t(((r.flags & KIMI_BATCH_RES_FINISHED) ? trace::kFlagFinished : 0u) |
                                (ok ? 0u : trace::kFlagStatusError));
        const trace::Capture* cap = nullptr;
        if (r.flags & KIMI_BATCH_RES_PREFILLING) {
            h.path = trace::kPathPrefill;
        } else if (s.c1.valid && s.c1.seq == sid) {
            cap = &s.c1;
        } else if (s.wide_rows[sid]) {
            h.path = trace::kPathWide;
            h.rows = uint8_t(std::min<uint32_t>(s.wide_rows[sid], 255u));
            h.n_acc = uint8_t(r.accepted_draft_tokens);
        } else if (s.batched_stamp[sid] == s.step + 1u) {
            cap = &s.batched[sid];
        }
        if (cap) {
            h.path = cap->path;
            h.rows = cap->rows;
            h.n_acc = cap->n_acc;
            h.horizon_rows = cap->horizon_rows;
            h.band = cap->band;
            flags |= cap->flags;
            h.recycled = cap->recycled;
            h.sam_nodes = cap->sam_nodes;
            h.sam_mask = cap->sam_mask;
            h.j_chosen = cap->j_chosen;
            h.j_default = cap->j_default;
            std::copy_n(cap->step_conf, 3, h.step_conf);
        }
        h.flags = flags;
        uint32_t toks[trace::kMaxOut];
        const uint32_t n_out = ok ? std::min<uint32_t>(r.num_tokens, trace::kMaxOut) : 0u;
        const uint32_t head = std::min<uint32_t>(n_out, KIMI_BATCH_MAX_STEP_TOKENS);
        std::copy_n(r.tokens, head, toks);
        if (n_out > head) std::copy_n(eng->result_tail[sid], n_out - head, toks + head);
        trace::write_step(h, cap ? cap->cand : nullptr, cap ? cap->n_cand : 0u, toks, n_out);
    }
    s.writer.commit();
    ++s.step;
    s.append_ns += uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now() - a0).count());
}

// REQ record: event 0 after a successful acquire, 1 before a release (the slot still holds the request).
static void trace_request(const KimiEngine* eng, uint32_t sid, uint8_t event) {
    if (sid >= SCHED_MAX_SEQS || !eng->batch_seqs[sid].active) return;
    const auto& m = eng->batch_seqs[sid];
    const uint32_t n_prompt = uint32_t(m.prompt_tokens.size());
    trace::write_req(sid, event, n_prompt, m.prefix_hit_tokens, m.generated, m.max_tokens, m.temp,
                     trace::token_hash(m.prompt_tokens.data(), n_prompt));
}
#endif

#if defined(KIMI_HAS_PREFILL_V7) || KIMI_MLA_LOCAL_MIRROR
// Prefer Linux MemAvailable on unified-memory hosts.
cudaError_t host_mem_available_bytes(uint64_t& available) {
    if (FILE* f = std::fopen("/proc/meminfo", "r")) {
        char line[256];
        unsigned long long kb = 0ull;
        bool found = false;
        while (!found && std::fgets(line, sizeof(line), f)) {
            found = (std::sscanf(line, "MemAvailable: %llu kB", &kb) == 1);
        }
        std::fclose(f);
        if (found) {
            available = uint64_t(kb) << 10u;
            return cudaSuccess;
        }
    }
    size_t free_b = 0u, total_b = 0u;
    const cudaError_t rc = cudaMemGetInfo(&free_b, &total_b);
    if (rc == cudaSuccess) available = free_b;
    return rc;
}
#endif

}  // namespace kimi

namespace {

using kimi::VerbsRails;
using kimi::parse_verbs;

// Largest CTRL_PREFILL chunk a follower accepts.
constexpr uint32_t kFollowerPrefillMaxTokens = 262144u;

#if KIMI_LONE_DECODER_FAST_PATH
static uint32_t lone_scratch_keys(uint32_t pages, uint32_t world, uint32_t physical_pages) {
    // Bound a skewed page map as well as the per-rank estimate used by C=1.
    const uint32_t busiest = std::min(pages, physical_pages);
    const uint32_t estimate = (pages + world - 1u) / world + 2u;
    return kimi::dsa_blks_bucket(std::max(busiest, estimate) + 1u) * SCHED_PAGE_TOKENS;
}
#endif

#if defined(KIMI_HAS_PREFILL_V7) && KIMI_DSA_PERSIST_BOUNDS
// Readiness-vote bits of KIMI_DSA_PERSIST_BOUNDS (bit 0 is the vote itself; bits 1..4 belong to
// KIMI_DSA_GLOBAL_THRESHOLD and KIMI_LONGCTX_CTRL_SLIM).
// Bit 7: KIMI_DSA_ADAPTIVE_STAGE2 (opt-in adaptive Stage-2 selected-key gather; the paged bounds run without it).
constexpr uint8_t kDsaBoundsVote = 32u, kDsaBoundsCheckVote = 64u, kDsaAdaptiveVote = 128u;
#if KIMI_DSA_GLOBAL_THRESHOLD
static_assert(((kDsaBoundsVote | kDsaBoundsCheckVote | kDsaAdaptiveVote) & (1u | kimi_v7::dsa_threshold_bit | kimi_v7::dsa_check_bit)) == 0u,
              "readiness vote capability bits must be disjoint");
#endif
#if KIMI_LONGCTX_CTRL_SLIM
static_assert(((kDsaBoundsVote | kDsaBoundsCheckVote | kDsaAdaptiveVote) & (kimi::longctx::slim_bit | kimi::longctx::check_bit)) == 0u,
              "readiness vote capability bits must be disjoint");
#endif
#endif

struct EngineInit {
    kimi::KimiEngine* eng;
    const KimiFastConfig* cfg;
    uint32_t enable_turbo = 0u;  // KimiFastInitOptions.enable_turbo (kimi_fast_init_v2 only; legacy init = 0)

    uint32_t load_threads = 8u;
    bool is_loopback{};
    uint32_t loader_world{};
    uint64_t env_pool_toks = 0ull;
    uint32_t spec_B = 12u, spec_W = 4u, spec_D = 7u;
#if KIMI_TREE_DEEP_CHAIN
    uint32_t deep_B{};
#endif
    uint32_t cache_budget = 6u, cache_depth = 5u, cache_pool_tokens{};
    static constexpr uint32_t spec_passes = KIMI_SPEC_PASSES;
    uint32_t lib_passes{}, lib_band_lo{}, lib_band_hi{};  // dspark_tree_build_config() of the linked drafter
    uint32_t lib_d2_policy[4]{};
    const char* nvme_dir_env{};
    bool nvme_dir_set{};
    kimi::StartupDigest local_d{};
    kimi::StartupDigestShortPrior local_short_prior{};  // exchanged only if local_d advertises the short prior
    // Node RAM plan from init_scheduler (rank-uniform inputs), consumed by the prefill replica headroom check.
#if KIMI_VISION
    std::string vision_pack;
    uint64_t vision_bytes{};
    kimi::vision::PackOffer offers[KIMI_TP_RANKS]{};
    kimi::mla_mirror::PrefillBudget vision_prefill{};

    bool discover_vision() {
        auto& tower = eng->vision;
        if (!eng->has_ctrl && cfg->world_size != 1) return true;
        auto& local = offers[cfg->rank];
        if (kimi::host_mem_available_bytes(local.available) != cudaSuccess) local.available = 0;
        if (eng->use_prefill_v7) {
            try {
                vision_pack = vision_pack.empty() ? std::string(cfg->pack_path) + "/vision.kimi"
                    : vision_pack.substr(0, vision_pack.rfind('/') + 1) + "vision.kimi";
                tower.probe(vision_pack, local);
            } catch (const std::exception&) { local.reservation = 0; }
        }
        if (eng->has_ctrl && !kimi_comm_v5_vision_startup_gather(eng->comm, offers, sizeof(local))) return false;
        uint64_t available[KIMI_TP_RANKS]{};
        for (uint32_t r = 0; r < cfg->world_size; ++r) available[r] = offers[r].available;
        tower.preferred_rank = kimi::vision::preferred_rank(available, cfg->world_size);
        return true;
    }

    using TowerBudget = kimi::vision::TowerBudget;
    TowerBudget budgets[KIMI_TP_RANKS]{};
    uint32_t planned_pages{};
    bool vision_plan_available{};

    bool plan_vision(uint64_t ceiling, uint64_t floor, uint64_t total, uint64_t fixed, uint64_t page,
                     const SchedConfig& sc) {
        auto& tower = eng->vision;
        const auto rank = cfg->rank;
        auto& b = budgets[rank];
        const bool automatic = !env_pool_toks;
        auto pages = [&](uint64_t charge) {
            if (total + charge > ceiling && (fixed + charge > ceiling || floor > ceiling - fixed - charge)) return 0u;
            return kimi::vision::plan_pages(ceiling, total + charge, fixed + charge, page,
                                            sc.world_size, sc.kv_phys_pages, automatic);
        };
        const auto cost = offers[rank].reservation + (rank ? tower.input_bytes : 0);
        b = {kimi::vision::reservation_room(ceiling, total, fixed, floor, automatic),
             offers[rank].available, pages(0), pages(cost), b.cache_tokens};
        if (eng->has_ctrl && !kimi_comm_v5_vision_startup_gather(eng->comm, budgets, sizeof(b))) return false;
        tower.rank = kimi::vision::tower_rank(offers, cfg->world_size, budgets, tower.input_bytes);
        planned_pages = kimi::vision::shared_pages(budgets, cfg->world_size, tower.rank);
        for (uint32_t r = 0; r < cfg->world_size; ++r)
            cache_pool_tokens = std::min(cache_pool_tokens, budgets[r].cache_tokens);
        vision_bytes = rank == tower.rank ? cost : 0;
        if (tower.rank == UINT32_MAX && !rank) {
            std::fprintf(stderr, "[vision] refused: memory plan cannot fit the tower and KV floor\n");
        }
        return true;
    }

    bool select_live_tower(uint64_t& available) {
        auto& tower = eng->vision;
        if (!vision_plan_available) return true;
        const auto rank = cfg->rank;
        const auto keep = (256ull << 20) +
            vision_prefill.outstanding(eng->pf_v7_ws.initialized, legacy_prefill_ready());
        auto& b = budgets[rank];
        b.upload_room = kimi::host_mem_available_bytes(available) == cudaSuccess && available > keep
                            ? available - keep : 0;
        available = b.upload_room;
        b.room = kimi::vision::final_tower_room(eng->ram_plan.ceiling, eng->ram_plan.total(), vision_bytes,
                                                b.owner_pages, planned_pages);
        if (eng->has_ctrl && !kimi_comm_v5_vision_startup_gather(eng->comm, budgets, sizeof(b))) return false;
        tower.rank = kimi::vision::tower_rank(offers, cfg->world_size, budgets, tower.input_bytes);
        return true;
    }

    KimiFastStatus init_vision() {
        auto& tower = eng->vision;
        uint64_t available{};
        if (!select_live_tower(available)) return KIMI_FAST_ERR_RDMA;
        const bool serving = eng->graphs_captured && eng->use_prefill_v7 && eng->sched &&
            (cfg->world_size == 1 || (eng->has_ctrl && eng->rdma_enabled && !eng->comm_mem.loopback_mode));
        while (tower.rank != UINT32_MAX) {
            tower.pack_checksum = offers[tower.rank].checksum;
            bool ready = serving;
            bool loaded = true;
            try {
                tower.plan.dst_bank_rows.reserve(tower.max_rows);
            } catch (const std::bad_alloc&) { ready = false; }
            if (ready && cfg->rank == tower.rank) {
                try {
                    const auto staging = tower.rank ? tower.input_bytes : 0;
                    if (staging) tower.received.reset(new float[staging / sizeof(float)]);
                    loaded = tower.load(vision_pack, offers[tower.rank].reservation, available - staging,
                                        eng->stream_main) && tower.encoder.weights().pack_checksum == tower.pack_checksum;
                    if (loaded && tower.rank) loaded = tower.start_receiver(eng->comm);
                } catch (const std::exception&) { loaded = false; }
            }
            struct Loaded { uint64_t checksum, cookie; uint32_t rank; uint16_t ready, loaded; };
            Loaded votes[KIMI_TP_RANKS]{};
            votes[cfg->rank] = {tower.pack_checksum, tower.upload_cookie, tower.rank, ready, loaded};
            if (eng->has_ctrl && !kimi_comm_v5_vision_startup_gather(eng->comm, votes, sizeof(Loaded)))
                return KIMI_FAST_ERR_RDMA;
            if (!std::all_of(votes, votes + cfg->world_size, [&](const Loaded& peer) {
                    return peer.ready && peer.rank == tower.rank && peer.checksum == tower.pack_checksum;
                })) break;
            if (votes[tower.rank].loaded) {
                tower.upload_cookie = votes[tower.rank].cookie;
                tower.enabled = true;
                break;
            }
            if (cfg->rank == tower.rank) tower.release();
            tower.rank = kimi::vision::retry_tower(offers, cfg->world_size, budgets, tower.input_bytes, tower.rank);
        }
        if (!tower.enabled) {
            tower.release();
            tower.rank = UINT32_MAX;
        }
        const auto text_charge = eng->ram_plan.charged(Charge::startup) - vision_bytes;
        vision_bytes = cfg->rank == tower.rank ? offers[tower.rank].reservation +
                      (tower.rank ? tower.input_bytes : 0) : 0;
        eng->ram_plan.set(Charge::startup, text_charge + vision_bytes);
        if (eng->has_ctrl && (!tower.enabled || !tower.rank)) kimi_comm_v5_close_vision_listener(eng->comm);
        if (!cfg->rank)
            std::fprintf(stderr, "[kimi_fast] vision: %s preferred_rank=%d tower_rank=%d (rank-0 patch input)\n",
                         tower.enabled ? "on" : "off", tower.preferred_rank == UINT32_MAX ? -1 : int(tower.preferred_rank),
                         tower.enabled ? int(tower.rank) : -1);
        if (tower.enabled && cfg->rank == tower.rank)
            std::fprintf(stderr, "[vision r%u] loaded checksum=%016llx weights=%.1f MiB lazy_workspace=%.1f MiB\n",
                         cfg->rank, static_cast<unsigned long long>(tower.pack_checksum),
                         double(tower.encoder.weights().slab_bytes) / (1u << 20), double(tower.workspace_bytes()) / (1u << 20));
        return KIMI_FAST_OK;
    }
#endif
    bool     ram_plan_ok{};
    using Charge = kimi::mla_mirror::RamPlan;
    uint64_t ram_plan_lazy{};     // planned bytes allocated after the replica vote (workspaces, graphs, draft head)

#if KIMI_AST_STAGE_CREDIT
    uint64_t planned_head{};
#if KIMI_C18_CREDIT
    kimi::c18::Charges c18{};
#if KIMI_C18_ARENA
    uint64_t c18_transport{};
#endif
#endif
#endif
    int mesh_plan_vote = KIMI_MLA_LOCAL_MIRROR && kimi::mla_mirror::custom_window;
#if KIMI_MLA_LOCAL_MIRROR
    kimi::mla_mirror::PrefillBudget mirror_prefill_budget{};
#endif

    KimiFastStatus init_streams_and_buffers() {
        uint32_t r = cfg->rank;
        eng->vocab_offset = (r < 4u) ? (r * 27312u) : (4u * 27312u + (r - 4u) * 27296u);
        eng->vocab_count  = (r < 4u) ? 27312u : 27296u;

        int prio_lo = 0, prio_hi = 0;
        (void)cudaDeviceGetStreamPriorityRange(&prio_lo, &prio_hi);
        if (cudaStreamCreateWithFlags(&eng->stream_main, cudaStreamNonBlocking) != cudaSuccess ||
            cudaStreamCreateWithPriority(&eng->stream_side, cudaStreamNonBlocking, prio_hi) != cudaSuccess ||
            cudaEventCreateWithFlags(&eng->ev_split, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&eng->ev_join, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&eng->ev_state_dma, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&eng->ev_commit_done, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&eng->ev_tap_split, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&eng->ev_tap_join, cudaEventDisableTiming) != cudaSuccess ||
#if KIMI_MOE_DOWN_PIPELINED
            !eng->pipeline.init() ||
#endif
            cudaEventCreate(&eng->ev_t0) != cudaSuccess ||
            cudaEventCreate(&eng->ev_t1) != cudaSuccess) {
            delete eng;
            return KIMI_FAST_ERR_CUDA;
        }
#if KIMI_DSPARK_SHORTLIST_MERGE_CHECK
        if (cudaMalloc(&eng->d_shortlist_check, sizeof(kimi::shortlist::CheckCounters)) != cudaSuccess ||
            cudaMemsetAsync(eng->d_shortlist_check, 0, sizeof(kimi::shortlist::CheckCounters), eng->stream_main) != cudaSuccess ||
            cudaStreamSynchronize(eng->stream_main) != cudaSuccess) {
            delete eng;
            return KIMI_FAST_ERR_CUDA;
        }
#endif
        if (cudaMalloc(&eng->d_state, sizeof(KimiStepState)) != cudaSuccess ||
            cudaHostAlloc(&eng->h_pinned_state, sizeof(KimiStepState), cudaHostAllocDefault) != cudaSuccess ||
            cudaMalloc(&eng->d_out_tokens, KIMI_MAX_DECODE_M * sizeof(uint32_t)) != cudaSuccess ||
            cudaHostAlloc(&eng->h_pinned_tokens, KIMI_MAX_DECODE_M * sizeof(uint32_t), cudaHostAllocDefault) != cudaSuccess ||
            cudaHostAlloc(&eng->h_pinned_depths, KIMI_MAX_DECODE_M * sizeof(uint32_t), cudaHostAllocDefault) != cudaSuccess ||
            cudaHostAlloc(&eng->h_pinned_abs_pos, KIMI_MAX_DECODE_M * sizeof(uint64_t), cudaHostAllocDefault) != cudaSuccess ||
            cudaHostAlloc(&eng->h_pinned_acc_path, KIMI_MAX_DECODE_M * sizeof(uint32_t), cudaHostAllocDefault) != cudaSuccess ||
            cudaHostAlloc(&eng->h_pinned_lp_row_idx, KIMI_MAX_DECODE_M * sizeof(uint32_t), cudaHostAllocDefault) != cudaSuccess ||
            cudaHostAlloc(&eng->h_pinned_lp_shards, KIMI_TP_RANKS * KIMI_MAX_DECODE_M * sizeof(kimi::KimiLogprobShard), cudaHostAllocDefault) != cudaSuccess) {
            delete eng;
            return KIMI_FAST_ERR_OOM;
        }
        return KIMI_FAST_OK;
    }

#if KIMI_POLICY_FILE || KIMI_STEP_TRACE
    // Run-time policy file (every rank) and the rank-0 step trace file, before any collective: a bad policy file or
    // an unwritable trace path fails this rank's boot at once.
    KimiFastStatus init_policy_and_trace() {
#if KIMI_POLICY_FILE
        kimi::policy::PolicyParams params{};
        const char* path = std::getenv("KIMI_FAST_POLICY");
        const bool from_file = path && path[0] != '\0';
        if (from_file) {
            std::string err;
            if (!kimi::policy::load_file(path, params, &err)) {
                std::fprintf(stderr, "[kimi_fast r%u] policy file %s: %s\n", cfg->rank, path, err.c_str());
                return KIMI_FAST_ERR_INVALID_ARG;
            }
        }
        kimi::policy::apply(params, from_file);
#if KIMI_TURBO_DECODE_DYNK
        eng->single_dynk = {};  // constructed with the engine, before the tuning was installed
#endif
        if (cfg->rank == 0u) {
            kimi::policy::echo(stderr, "[kimi_fast r0]", params, from_file ? path : "compiled defaults");
        } else {
            std::fprintf(stderr, "[kimi_fast r%u] policy hash=0x%016llx (%s)\n", cfg->rank,
                         (unsigned long long)kimi::policy::hash(params), from_file ? path : "compiled defaults");
        }
#endif
#if KIMI_STEP_TRACE
        const char* trace_path = std::getenv("KIMI_FAST_TRACE");
        if (cfg->rank == 0u && trace_path && trace_path[0] != '\0') {
            if (!kimi::trace::open_file(trace_path)) {
                std::fprintf(stderr, "[kimi_fast r0] step trace %s: cannot open: %s\n", trace_path, std::strerror(errno));
                return KIMI_FAST_ERR_INVALID_ARG;
            }
            std::fprintf(stderr, "[kimi_fast r0] step trace -> %s (KIMI_FAST_TRACE)\n", trace_path);
        }
#endif
        return KIMI_FAST_OK;
    }
#endif

#if KIMI_STEP_TRACE
    // Rank 0 after the startup agreement: the trace header (policy hash, digest hash as the build id, drafter limits).
    void start_step_trace() {
        if (cfg->rank != 0u || !kimi::trace::state().writer.is_open()) return;
        kimi::trace::FileHeader h{};
#if KIMI_POLICY_FILE
        h.policy_hash = kimi::policy::hash(kimi::policy::active().params);
        h.switches |= kimi::trace::kSwPolicyFile | (kimi::policy::active().from_file ? kimi::trace::kSwPolicyFromFile : 0u);
        if (KIMI_HORIZON_CTX_BANDS && kimi::policy::active().params.bands.enable) h.switches |= kimi::trace::kSwHorizonBands;
#endif
        const auto* b = reinterpret_cast<const unsigned char*>(&local_d);
        uint64_t id = 0xcbf29ce484222325ull;
        for (size_t i = 0; i < sizeof(local_d); ++i) id = (id ^ b[i]) * 0x100000001b3ull;
        h.build_id = id;
        h.start_unix_us = uint64_t(std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count());
        if (eng->turbo) h.switches |= kimi::trace::kSwTurbo;
        h.world_size = cfg->world_size;
        h.spec_budget_B = spec_B;
        h.spec_width_W = spec_W;
        h.spec_depth_D = spec_D;
        kimi::trace::start(h);
    }
#endif

    KimiFastStatus init_profile() {
        const char* value = std::getenv("KIMI_FAST_PROFILE_EVERY");
        uint32_t every = 0;
        if (!kimi::parse_profile_every(value, every)) {
            std::fprintf(stderr, "[kimi_fast r%u] KIMI_FAST_PROFILE_EVERY='%s' requires an integer in [1, 4294967295]\n",
                         cfg->rank, value);
            return KIMI_FAST_ERR_INVALID_ARG;
        }
        const char* enabled = std::getenv("KIMI_FAST_PROFILE");
        if (!enabled || enabled[0] != '1' || (!every && cfg->rank != 0u)) return KIMI_FAST_OK;
        if (cfg->pack_path && cfg->pack_path[0]) {
            eng->profile = std::make_unique<kimi::ProfileAcc>();
            eng->profile->every = every;
        }
        return KIMI_FAST_OK;
    }

    KimiFastStatus read_options() {
        const char* env_layers = std::getenv("KIMI_FAST_LAYERS");
        if (env_layers) {
            uint32_t n = static_cast<uint32_t>(std::atoi(env_layers));
            if (n > 0 && n <= KIMI_NUM_LAYERS) eng->num_layers = n;
        }

        if (const char* env_t = std::getenv("KIMI_FAST_LOAD_THREADS")) {
            uint32_t t = static_cast<uint32_t>(std::atoi(env_t));
            if (t >= 1u && t <= 16u) load_threads = t;
        }

        is_loopback = (cfg->peers && std::strcmp(cfg->peers, "loopback") == 0);
        loader_world = is_loopback ? 2u : cfg->world_size;

        // Resolve sampling and draft settings before loading DSpark and computing the startup digest.
        if (cfg->enable_ec_mxfp8 != 0u) {
            std::fprintf(stderr, "[kimi_fast r%u] WARNING: enable_ec_mxfp8 is deprecated and ignored (using raw L1 MXFP8)\n", cfg->rank);
        }
        if (const char* esam = std::getenv("KIMI_FAST_SAM"); esam && esam[0] == '0') {
            eng->sam_enabled = false;
        }
        if (const char* esb = std::getenv("KIMI_FAST_SAM_BYPASS"); esb && esb[0] == '0') {
            eng->sam_bypass_enabled = false;
        }
        if (const char* et = std::getenv("KIMI_FAST_TEMPERATURE"); et && et[0] != '\0') {
            char* endp = nullptr;
            float t = std::strtof(et, &endp);
            if (endp == et || !std::isfinite(t) || t < 0.0f || t >= 100.0f) {
                std::fprintf(stderr, "[kimi_fast r%u] Invalid KIMI_FAST_TEMPERATURE='%s'\n", cfg->rank, et);
                delete eng;
                return KIMI_FAST_ERR_INVALID_ARG;
            }
            eng->sampling_temp = t;
        }
        if (const char* es = std::getenv("KIMI_FAST_SEED"); es && es[0] != '\0') {
            eng->sampling_seed = std::strtoull(es, nullptr, 10);
        }
        if (const char* eb = std::getenv("KIMI_FAST_DEBUG_BCAST_TREE"); eb && eb[0] == '1') {
            eng->debug_bcast_tree = true;
        }
        if (const char* ec = std::getenv("KIMI_FAST_MAX_CONCURRENCY")) {
            uint32_t c = static_cast<uint32_t>(std::atoi(ec));
            if (c >= 1u && c <= KIMI_BATCH_MAX_CONCURRENCY) eng->max_concurrency = c;
        }
        uint32_t req_ctx = (cfg->max_context > 0u) ? cfg->max_context : 2048u;

        if (const char* ekp = std::getenv("KIMI_FAST_KV_POOL_TOKENS")) {
            uint64_t kp = std::strtoull(ekp, nullptr, 10);
            if (kp >= 2048ull && kp <= 4194304ull) env_pool_toks = kp;
        }
        eng->max_context_tokens = req_ctx;
        // P0 #6 + longctx 128K fix: Auto-enable 6-way sharded KV whenever world_size == 6
        // (non-loopback) and requested max_context OR KIMI_FAST_KV_POOL_TOKENS >= 65,536 tokens.
        // Shrinks legacy ctx_pools from 8.25 GiB -> 0.13 GiB and provides a 2M-token exact BF16
        // sharded KV pool (~11.0 GiB/rank) while keeping <=32K replicated tests replicated.
        eng->sharded_kv = (cfg->world_size == 6u && !is_loopback &&
                           (req_ctx >= 65536u || env_pool_toks >= 65536ull));
        if (const char* esk = std::getenv("KIMI_FAST_SHARDED_KV")) {
            if (esk[0] == '1' && cfg->world_size > 1u && !is_loopback) eng->sharded_kv = true;
            else if (esk[0] == '0') eng->sharded_kv = false;
        }
        uint32_t default_pool = eng->sharded_kv
            ? std::max<uint32_t>(req_ctx, 2097152u)
            : ((eng->num_layers >= 64u && req_ctx >= 262144u) ? 131072u : std::max<uint32_t>(req_ctx, 4096u));
        eng->kv_pool_tokens = (env_pool_toks > 0ull) ? uint32_t(env_pool_toks) : default_pool;
        cache_pool_tokens = eng->kv_pool_tokens;
        if (eng->sharded_kv && eng->kv_pool_tokens > eng->max_context_tokens) {
            eng->max_context_tokens = eng->kv_pool_tokens;
        } else if (!eng->sharded_kv && eng->max_context_tokens > eng->kv_pool_tokens) {
            eng->max_context_tokens = eng->kv_pool_tokens;
        }
        eng->max_seq_pages = std::max<uint32_t>(
            (eng->max_context_tokens + SCHED_PAGE_TOKENS - 1u) >> SCHED_PAGE_SHIFT, 16u);
#ifdef KIMI_HAS_PREFILL_V7
        eng->use_prefill_v7 = true;
        if (const char* ep7 = std::getenv("KIMI_FAST_PREFILL_V7"); ep7 && ep7[0] == '0') {
            eng->use_prefill_v7 = false;
        }
        eng->opt_kda_inter48 = true;
        eng->opt_moe_prewht_fc1 = true;
        eng->opt_moe_postwht_4pass = true;
#if KIMI_PREFILL_ALPHA_ON_WEIGHTS
        eng->pf_v7_ws.moe_sc.scale_block_accum =
            kimi::prefill_alpha_active(enable_turbo != 0u, eng->use_prefill_v7, eng->opt_moe_prewht_fc1);
#endif
#endif
        kimi::set_mla_multirow_enabled(true);

#if KIMI_TREE_DEEP_CHAIN
        kimi::dspark::deep_builder_limits(deep_B, eng->deep_depth, eng->deep_survival);
#endif
        if (const char* sb = std::getenv("KIMI_FAST_SPEC_BUDGET")) {
            uint32_t b = static_cast<uint32_t>(std::atoi(sb));
            if (b >= 1u && b <= 16u) {
                cache_budget = spec_B = b;
#if KIMI_TREE_DEEP_CHAIN
                deep_B = std::min(deep_B, b);
#endif
            }
        }
        if (const char* sw = std::getenv("KIMI_FAST_SPEC_WIDTH")) {
            uint32_t w = static_cast<uint32_t>(std::atoi(sw));
            if (w >= 1u && w <= DSPARK_TOPK_PER_PARENT) spec_W = w;
        }
        if (const char* sd = std::getenv("KIMI_FAST_SPEC_DEPTH")) {
            uint32_t d = static_cast<uint32_t>(std::atoi(sd));
            if (d >= 1u && d <= 7u) cache_depth = spec_D = d;
        }
        eng->batch_digest_interval    = kimi::engine_env_u32("KIMI_FAST_BATCH_DIGEST_INTERVAL", 64u);
        eng->opt_batch_spec           = kimi::engine_env_flag("KIMI_FAST_BATCH_SPEC", true);
        const uint32_t def_bs_win     = (eng->sharded_kv && eng->kv_pool_tokens >= 2097152u) ? 1024u : 2048u;
        eng->batch_spec_window        = std::min<uint32_t>(DSPARK_SLIDING_WINDOW,
                                            std::max<uint32_t>(256u, def_bs_win));
        eng->opt_v8_profile           = kimi::engine_env_flag("KIMI_FAST_V8_PROFILE", false);
        eng->opt_kda_slots            = kimi::engine_env_u32("KIMI_FAST_KDA_SLOTS", 0u);
        uint32_t default_pf_m         = (eng->sharded_kv && eng->kv_pool_tokens > 2097152u) ? 1536u : 4096u;
        uint32_t env_pf_m             = kimi::engine_env_u32("KIMI_FAST_PF_V7_CHUNK_M", default_pf_m);
        eng->pf_v7_chunk_m            = std::min<uint32_t>(4096u, std::max<uint32_t>(256u, env_pf_m));
        {
            uint32_t raw_c = std::min(2048u, eng->pf_v7_chunk_m);
            raw_c = (raw_c / SCHED_PAGE_TOKENS) * SCHED_PAGE_TOKENS;
            if (raw_c < SCHED_PAGE_TOKENS) raw_c = SCHED_PAGE_TOKENS;
            eng->conc_pf_chunk = raw_c;
        }
        return check_dspark_build_config();
    }

    // The drafter's pass count and pass-2 band are compiled into libdspark_tree (dspark_tree_builder.cpp); the engine
    // passes its own pass count in DSparkDraftConfig. A library built with other flags than this object (a separate
    // standalone build) would run a mixed configuration, so it is rejected; the digest advertises the library's values.
    KimiFastStatus check_dspark_build_config() {
        dspark_tree_build_config(&lib_passes, &lib_band_lo, &lib_band_hi);
        uint32_t local[4];
        kimi::dspark::d2_build_config(local);
        dspark_tree_d2_build_config(lib_d2_policy);
        if (std::memcmp(local, lib_d2_policy, sizeof(local)) != 0) {
            std::fprintf(stderr, "[kimi_fast r%u] engine and drafter depth-2 sibling policies differ\n", cfg->rank);
            delete eng;
            return KIMI_FAST_ERR_INVALID_ARG;
        }
        if (lib_passes == spec_passes) return KIMI_FAST_OK;
        std::fprintf(stderr, "[kimi_fast r%u] libdspark_tree was built with KIMI_SPEC_PASSES=%u (band [%u, %u]) but the "
                     "engine with KIMI_SPEC_PASSES=%u; rebuild both with the same EXTRA_CXXFLAGS\n",
                     cfg->rank, lib_passes, lib_band_lo, lib_band_hi, spec_passes);
        delete eng;
        return KIMI_FAST_ERR_INVALID_ARG;
    }

    KimiFastStatus load_weights_and_state() {
        // Claim singleton --turbo ownership before loading ~92 GiB of weights so a duplicate
        // turbo init fails fast without consuming the live engine's unified RAM headroom.
        if (enable_turbo != 0u) {
            if (eng->weights_v7_repacked) {
                std::fprintf(stderr, "[kimi_fast r%u] --turbo requires L1-tiled dense weights (v7 repack active)\n", cfg->rank);
                delete eng;
                return KIMI_FAST_ERR_INVALID_ARG;
            }
            eng->turbo = new (std::nothrow) kimi::TurboBootState();
            if (!eng->turbo) {
                delete eng;
                return KIMI_FAST_ERR_OOM;
            }
            if (!kimi::turbo_claim(eng->turbo)) {
                delete eng;
                return KIMI_FAST_ERR_INVALID_ARG;
            }
        }

        // 1. Optional pack_v6 O_DIRECT-to-VMM ~12s fast boot (auto-detects rank{r}.kimi). A pack file that is
        //    present but does not load or validate fails init: the rank must not boot in another configuration.
        if (!is_loopback && loader_world == 6u) {
            std::string pack_file;
            eng->used_pack_v6 = kimi::try_load_pack_v6_bridge(
                cfg->pack_path, cfg->rank, cfg->world_size, eng->num_layers,
                (cfg->enable_dspark != 0u), &eng->pack_v6_handle,
                eng->layers, eng->embed_buf,
                &eng->w_lm_head, &eng->s_lm_head,
                &eng->final_norm, &eng->out_res_norm, &eng->out_res_proj,
                eng->dspark, &pack_file);
#if KIMI_VISION
            vision_pack = pack_file;
#endif
            if (!eng->used_pack_v6 && !pack_file.empty()) {
                std::fprintf(stderr, "[kimi_fast r%u] pack %s is present but failed to load or validate (reason above); "
                             "not falling back to safetensors. Re-pack and --verify it, remove it, or set "
                             "KIMI_FAST_PACK_DIR=off\n", cfg->rank, pack_file.c_str());
                delete eng;
                return KIMI_FAST_ERR_IO;
            }
        }

        // 2. No pack file for this rank: stream the safetensors with Exlr8Loader
        if (!eng->used_pack_v6) {
            kimi::Exlr8Loader loader(cfg->pack_path, cfg->rank, loader_world);
            if (!loader.load_layers_parallel(eng->layers, eng->num_layers, load_threads, true)) {
                delete eng;
                return KIMI_FAST_ERR_IO;
            }
            if (!loader.load_vocab(eng->embed_buf, eng->lm_head_buf, &eng->w_lm_head, &eng->s_lm_head,
                                   &eng->final_norm, &eng->out_res_norm, &eng->out_res_proj)) {
                delete eng;
                return KIMI_FAST_ERR_IO;
            }
        }

        if (eng->glp) {
            const uint64_t manifest = kimi::pack_v6_manifest_hash(eng->pack_v6_handle);
            std::fprintf(stderr, "[glp r%u] pack manifest %016llx (zero if unpacked)\n",
                         cfg->rank, static_cast<unsigned long long>(manifest));
            if (!kimi_glp::matches_manifest(eng->glp->host.manifests, cfg->rank, manifest)) {
                std::fprintf(stderr, "[glp r%u] vector and local pack manifest disagree\n", cfg->rank);
                delete eng;
                return KIMI_FAST_ERR_INVALID_ARG;
            }
        }

        // Opt-in --turbo: requantize dense decode weights to W4/W6 on GPU (compile-time profile, turbo_boot.h)
        // and release the MXFP8 copies. Default mode: compress KDA qkvg / f_a / b, the MLA input projections
        // (q_a / kv_a / g / indexer wk), o_proj, the TP6 MoE up_proj and the layer-0 dense gate / up to lossless
        // Z2B-MXFP8 (lm_head follows after DSpark init). The two are mutually exclusive.
        if (enable_turbo != 0u) {
            auto rc = enable_turbo_weights();
            if (rc != KIMI_FAST_OK) return rc;
        } else {
            auto rc = enable_z2b_dense_weights();
            if (rc != KIMI_FAST_OK) return rc;
        }

        // Load MXFP8 DSpark from KIMI_FAST_DSPARK
        if (cfg->enable_dspark && !eng->has_dspark_loaded()) {
            if (const char* dspark_dir = std::getenv("KIMI_FAST_DSPARK")) {
                if (dspark_dir[0] != '\0') {
                    kimi::Exlr8Loader::load_dspark(dspark_dir, eng->dspark, cfg->rank, loader_world);
                }
            }
        }

        // Keep legacy ctx_pools at 4096 tokens (~130 MiB total across 24 MLA layers) whenever sharded_kv is active!
        uint32_t legacy_ctx_cap = cfg->max_context;
        if (eng->sharded_kv) {
            legacy_ctx_cap = 4096u;
        }
        if (!eng->alloc_activations_and_state(legacy_ctx_cap)) {
            delete eng;
            return KIMI_FAST_ERR_OOM;
        }
        return init_moe_decode_wht();
    }

    KimiFastStatus enable_turbo_weights() {
        // Converts and registers the W4/W6 weights (and the W6 lm_head in profiles 1 and 2), then reserves the
        // prefill expansion scratch of both engine streams up front so an allocation failure stops boot instead of
        // the first prefill.
        const cudaStream_t streams[2] = {eng->stream_main, eng->stream_side};
        if (!kimi::turbo_convert_layers(eng->layers, eng->num_layers,
                                        eng->used_pack_v6 ? eng->pack_v6_handle : nullptr,
                                        cfg->rank, *eng->turbo, eng->stream_main) ||
            (eng->w_lm_head && !kimi::turbo_convert_lm_head(eng->w_lm_head, eng->s_lm_head, eng->vocab_count,
                                                            cfg->rank, *eng->turbo, eng->stream_main)) ||
            !kimi::turbo_reserve_expansion_scratch(*eng->turbo, streams, eng->stream_side ? 2u : 1u)) {
            std::fprintf(stderr, "[kimi_fast r%u] --turbo dense weight conversion failed\n", cfg->rank);
            delete eng;
            return KIMI_FAST_ERR_OOM;
        }
        // BF16-wire c_ms: each rank sends its routed MoE partial as BF16 (half the FP32 bytes) and every rank sums
        // the six copies in FP32 in rank order 0..5 before the routed RMSNorm + MXFP8 (E4M3) quantization.
        eng->cms_bf16 = true;
        if (cfg->rank == 0u) {
            std::fprintf(stderr, "[turbo r0] BF16-wire c_ms ON (lossy, opt-in): routed MoE AllReduce sends BF16, "
                         "sums in FP32 in rank order\n");
        }
        // Foveated-EDV MoE path_prob staging (64 B device + 64 B pinned); disarmed until a speculative verify.
        const uint32_t edv_max_u = kimi::turbo_edv_max_u();
        if (edv_max_u > 0u) {
            if (cudaMalloc(&eng->d_edv_path_prob, KIMI_MAX_DECODE_M * sizeof(float)) != cudaSuccess ||
                cudaMemset(eng->d_edv_path_prob, 0, KIMI_MAX_DECODE_M * sizeof(float)) != cudaSuccess ||
                cudaHostAlloc(&eng->h_pinned_edv_path_prob, KIMI_MAX_DECODE_M * sizeof(float),
                              cudaHostAllocDefault) != cudaSuccess) {
                std::fprintf(stderr, "[kimi_fast r%u] --turbo Foveated-EDV staging allocation failed\n", cfg->rank);
                delete eng;
                return KIMI_FAST_ERR_OOM;
            }
            eng->edv_max_u = edv_max_u;
            eng->edv_renorm = kimi::turbo_edv_renorm();
            if (cfg->rank == 0u) {
#if KIMI_TURBO_EDV_SPECIAL_GUARD
                std::fprintf(stderr, "[turbo r0] Foveated-EDV MoE ON: target %u experts/layer, %zu control token IDs. "
                             "In guarded windows full rows are outside the target.\n",
                             edv_max_u, eng->edv_special_ids.size());
#else
                std::fprintf(stderr, "[turbo r0] Foveated-EDV MoE ON (lossy draft rows, opt-in): <= %u unique "
                             "experts/layer in C=1 tree verify (default 36, valid 31..255), draft-row gates %s; "
                             "row 0 exact; EDV-aware C=1 verify horizon; requests that commit a filtered draft row "
                             "skip the prefix caches\n", edv_max_u, eng->edv_renorm ? "renormalized" : "not renormalized");
#endif
            }
#if KIMI_TURBO_BATCH_EDV
            // Batched-step table of armed streams (zeroed: no stream armed until a batched step uploads one).
            if (cudaMalloc(&eng->d_edv_segs, sizeof(kimi::MoeEdvSegments)) != cudaSuccess ||
                cudaMemset(eng->d_edv_segs, 0, sizeof(kimi::MoeEdvSegments)) != cudaSuccess) {
                std::fprintf(stderr, "[kimi_fast r%u] --turbo batched Foveated-EDV table allocation failed\n", cfg->rank);
                delete eng;
                return KIMI_FAST_ERR_OOM;
            }
            if (cfg->rank == 0u) {
                std::fprintf(stderr, "[turbo r0] batched Foveated-EDV ON (KIMI_TURBO_BATCH_EDV=1): each drafted stream "
                             "of a batched step gets the C=1 filter on its own rows (cap %u per stream), root rows exact\n",
                             edv_max_u);
            }
#endif
        }
#if KIMI_TURBO_CMS_WIDE
        if (cfg->rank == 0u) {
            std::fprintf(stderr, "[turbo r0] BF16-wire c_ms wide (KIMI_TURBO_CMS_WIDE=1): up to %u rows per call on the "
                         "FP32 routed c_ms grid\n", COMM_V5_MS_BF16W_MAX_ROWS);
        }
#endif
#if KIMI_TURBO_DECODE_DYNK
        if (cfg->rank == 0u) {
            std::fprintf(stderr, "[turbo r0] decode dynamic K %s, initial mass %u%%, layers 9..84\n",
                         kimi::decode_dynk::kFixedLevel < 0 ? "adaptive" : "fixed",
#if KIMI_POLICY_FILE
                         kimi::decode_dynk::percent(kimi::decode_dynk::Policy{}.level));
#else
                         kimi::decode_dynk::percent(kimi::decode_dynk::kInitialLevel));
#endif
            eng->report_dynk_steps("boot");
        }
#if KIMI_TURBO_DECODE_DYNK_STATS
        if (!enable_decode_dynk()) return KIMI_FAST_ERR_OOM;
#endif
#endif
        return KIMI_FAST_OK;
    }

#if KIMI_TURBO_DECODE_DYNK && KIMI_TURBO_DECODE_DYNK_STATS
    // --turbo decode dynamic K: the counters the C=1 MoE dispatch accumulates (decode_dynk::kCounters, zeroed).
    bool enable_decode_dynk() {
        const size_t bytes = kimi::decode_dynk::kCounters * sizeof(unsigned long long);
        if (cudaMalloc(&eng->d_dynk_counts, bytes) != cudaSuccess || cudaMemset(eng->d_dynk_counts, 0, bytes) != cudaSuccess) {
            std::fprintf(stderr, "[kimi_fast r%u] --turbo decode dynamic-K counter allocation failed\n", cfg->rank);
            delete eng;
            return false;
        }
        return true;
    }
#endif

    // Lossless Z2B-MXFP8 for the large-N dense decode tensors (0 ULP vs MXFP8, fewer bytes per decode step). Only
    // with pack_v6, where the MXFP8 slabs can be released; any tensor that cannot be compressed and verified stays
    // MXFP8. Fails init only when a VMM release left the pack in an unknown state.
    KimiFastStatus enable_z2b_dense_weights() {
        if (!eng->used_pack_v6 || !eng->pack_v6_handle || eng->weights_v7_repacked) return KIMI_FAST_OK;
        eng->z2b = new (std::nothrow) kimi::Z2bBootState();
        if (!eng->z2b) return KIMI_FAST_OK;  // keep MXFP8
        if (!kimi::z2b_compress_layers(eng->layers, eng->num_layers, eng->pack_v6_handle, cfg->rank, *eng->z2b,
                                       eng->stream_main)) {
            std::fprintf(stderr, "[kimi_fast r%u] Z2B dense weight compression failed\n", cfg->rank);
            delete eng;
            return KIMI_FAST_ERR_CUDA;
        }
        return KIMI_FAST_OK;
    }

    // lm_head runs after DSpark init (its draft head is packed from the raw lm_head bytes) and before graph capture.
    // A compression problem before the SEC_VOCAB release keeps lm_head MXFP8 (z2b_compress_lm_head returns true);
    // only a failure after it is fatal. Every rank votes (ranks without Z2B vote ready), so such a failure aborts
    // startup on all ranks in lockstep instead of leaving the peers ready while this rank tears down.
    KimiFastStatus enable_z2b_lm_head() {
        bool ok = true;
        if (eng->z2b && eng->w_lm_head && eng->vocab_count != 0u) {
            __nv_bfloat16** const reloc[3] = {&eng->final_norm, &eng->out_res_norm, &eng->out_res_proj};
            ok = kimi::z2b_compress_lm_head(eng->pack_v6_handle, eng->w_lm_head, eng->s_lm_head, eng->vocab_count,
                                            reloc, 3u, cfg->rank, *eng->z2b, eng->stream_main);
            if (!ok) std::fprintf(stderr, "[kimi_fast r%u] Z2B lm_head compression failed\n", cfg->rank);
        }
        uint8_t local_ok = ok ? 1u : 0u;
        uint8_t all_ok   = local_ok;
        if (eng->has_ctrl && kimi_comm_v5_ctrl_allreduce_and_bytes(eng->comm, &local_ok, &all_ok, 1u) == 0) {
            delete eng;
            return KIMI_FAST_ERR_RDMA;
        }
        if (all_ok == 0u) {
            if (ok) std::fprintf(stderr, "[kimi_fast r%u] peer rank failed Z2B lm_head compression; aborting\n", cfg->rank);
            if (eng->comm) kimi_comm_v5_inject_error(eng->comm, COMM_V5_ERR_CUDA);
            delete eng;
            return KIMI_FAST_ERR_CUDA;
        }
        return KIMI_FAST_OK;
    }

    // Decode MoE sign factoring (Pre-WHT FC1 / Post-WHT Down) on every layer whose expert scales pass the
    // bitwise v7 sign verification; a layer that fails verification keeps the baseline kernels. A CUDA error while
    // building the table (allocation, verification launch, copy) fails init: the other ranks would otherwise run
    // factored arithmetic on layers where this one runs the baseline. The per-layer result enters the startup digest.
    KimiFastStatus init_moe_decode_wht() {
        const uint8_t* blobs[KIMI_NUM_LAYERS] = {};
        kimi::MoeLayout layouts[KIMI_NUM_LAYERS] = {};
        const uint32_t nl = std::min<uint32_t>(eng->num_layers, KIMI_NUM_LAYERS);
        for (uint32_t l = 0u; l < nl; l++) {
            const auto& L = eng->layers[l];
            const size_t min_bytes = (L.moe_layout == kimi::MoeLayout::Compact)
                ? size_t(kimi::moe_cs::kCompactLayerBytes) : size_t(KIMI_EXPERTS) * KIMI_EXPERT_STRIDE_BYTES;
            if (L.moe_tp6_buf.ptr && L.moe_tp6_buf.bytes >= min_bytes) blobs[l] = static_cast<const uint8_t*>(L.moe_tp6_buf.ptr);
            layouts[l] = L.moe_layout;
        }
        kimi::MoeDecodeWhtTable& t = eng->moe_dec_wht;
        if (!t.build(blobs, nl, eng->opt_moe_prewht_fc1, eng->opt_moe_postwht_4pass, eng->stream_main, layouts)) {
            const cudaError_t err = t.error;
            std::fprintf(stderr, "[kimi_fast r%u] decode MoE sign factoring table build failed (%s); aborting init\n",
                         cfg->rank, cudaGetErrorString(err));
            delete eng;
            return (err == cudaErrorMemoryAllocation) ? KIMI_FAST_ERR_OOM : KIMI_FAST_ERR_CUDA;
        }
        if (t.n_moe > 0u) {
            std::fprintf(stderr, "[kimi_fast] decode MoE sign factoring: Pre-WHT FC1 %u/%u, Post-WHT Down %u/%u layers, %.2f MiB\n",
                         t.n_in_ok, t.n_moe, t.n_out_ok, t.n_moe, double(t.bytes) / 1048576.0);
        }
        return KIMI_FAST_OK;
    }

#if defined(KIMI_HAS_PREFILL_V7) && KIMI_PREFILL_SUPERCHUNK
    uint32_t mesh_super_mib = 0;

    // All participants learn the largest requested reservation in the transport bootstrap.
    // A zero entry (including older ranks) keeps ordinary geometry without another control round.
    uint32_t local_super_mib() const {
        if (!KIMI_PREFILL_ONE_PASS || !eng->use_prefill_v7 || !eng->sharded_kv || enable_turbo ||
            cfg->world_size != 6u || eng->pf_v7_chunk_m != kimi_v7::MOE_V7_MAX_M ||
            !eng->sam_enabled || !eng->has_dspark_loaded() || !kimi::kBatchSamDraft) return 0;
        const uint32_t pages = ((eng->kv_pool_tokens + SCHED_PAGE_TOKENS - 1u) >> SCHED_PAGE_SHIFT) + 64u;
        const uint64_t bytes = kimi_prefill_v7::superchunk_reservation(eng->has_dspark_loaded()) +
                               sched_v7_prefix_reservation_bytes(pages);
        return uint32_t((bytes + (1u << 20) - 1u) >> 20);
    }

    bool agree_super_plan(bool fits) {
        if (!mesh_super_mib) return true;
        const uint8_t ready = fits && wants_superchunk() && eng->seq_sams.enabled();
        uint8_t all_ready = 0;
        if (!kimi_comm_v5_ctrl_allreduce_and_bytes(eng->comm, &ready, &all_ready, 1)) return false;
        eng->pf_super_enabled = all_ready != 0;
        return true;
    }
#endif

    KimiFastStatus init_communication() {
        // 3. Initialize comm_v5 Dual-Rail CX-7 Mesh!
        // Real peers need --verbs (empty fails the two-entry check); native loopback without devices skips comm.
        const bool no_verbs = !cfg->rdma_devs || cfg->rdma_devs[0] == '\0';
        if (cfg->world_size > 1 && cfg->peers && cfg->peers[0] != '\0' &&
            !(no_verbs && std::strcmp(cfg->peers, "loopback") == 0)) {
            const char* verbs = no_verbs ? "" : cfg->rdma_devs;
            VerbsRails rails;
            std::string verr;
            if (!parse_verbs(verbs, rails, verr)) {
                std::fprintf(stderr, "[kimi_fast] invalid --verbs \"%s\": %s\n", verbs, verr.c_str());
                delete eng;
                return KIMI_FAST_ERR_INVALID_ARG;
            }
            CommV5Config ccfg{};
            ccfg.rank               = cfg->rank;
            ccfg.world_size         = cfg->world_size;
            ccfg.dev0               = rails.dev[0].c_str();
            ccfg.dev1               = rails.dev[1].c_str();
            ccfg.gid_idx            = rails.gid[0];
            ccfg.gid_idx1           = rails.gid[1];
            ccfg.gid_idx1_set       = 1u;
            ccfg.peers_csv          = cfg->peers;
            ccfg.max_send_wr        = 64u;
            ccfg.signal_interval    = 1u;  // v6: signal every collective WR (zero 0-byte tail-flush doorbells!)
            ccfg.single_rail_thresh = COMM_V5_DEFAULT_SINGLE_RAIL;
            ccfg.prefill_peer_bytes = COMM_V5_DEFAULT_PREFILL_PEER;
            ccfg.timeout_ms         = 30000ull;
            ccfg.initial_seq        = 0ull;
            // Avoid core contention in local 127.0.0.1 2-proc tests; auto-detect Cortex-X925 on cluster!
            if (std::strncmp(cfg->peers, "127.0.0.1:", 10) == 0) {
                ccfg.proxy_cores[0] = 16 + int((cfg->rank * 2u) % 4u);
                ccfg.proxy_cores[1] = 16 + int((cfg->rank * 2u + 1u) % 4u);
            } else {
                ccfg.proxy_cores[0] = -1;
                ccfg.proxy_cores[1] = -1;
            }
#if defined(KIMI_HAS_PREFILL_V7) && KIMI_PREFILL_SUPERCHUNK
            const auto status = kimi_comm_v5_init_engine(&ccfg, &eng->comm, local_super_mib(),
                                                        &mesh_super_mib, &mesh_plan_vote);
#else
            const auto status = kimi_comm_v5_init_engine(&ccfg, &eng->comm, 0u, nullptr, &mesh_plan_vote);
#endif
            if (status != COMM_V5_OK || !eng->comm) {
                delete eng;
                return KIMI_FAST_ERR_RDMA;
            }
            eng->comm_mem     = kimi_comm_v5_dev_mem(eng->comm);
            eng->rdma_enabled = true;
            eng->has_ctrl     = (eng->comm_mem.loopback_mode == 0u);
        }

        eng->tp6_sharded_moe_dense = (cfg->world_size == 6u && eng->rdma_enabled && eng->comm_mem.loopback_mode == 0u);
        eng->dr_desc = kimi::make_kimi_down_router_desc(cfg->world_size);
        return KIMI_FAST_OK;
    }

#if defined(KIMI_HAS_PREFILL_V7) && KIMI_DSA_PERSIST_BOUNDS
    bool bounds_fit{};

    void plan_optional_bounds(uint32_t world) {
        if (!eng->use_prefill_v7 || !eng->sharded_kv || !eng->has_ctrl) return;
        const uint32_t check_rows = KIMI_DSA_ADAPTIVE_STAGE2 ? eng->pf_v7_chunk_m : 0u;
        const size_t bytes = kimi_v7::DsaBoundPool::reservation_bytes(bound_page_capacity(),
            KIMI_NUM_MLA_LAYERS, 1024u, world, check_rows);
        bounds_fit = ram_plan_ok && eng->ram_plan.total() <= eng->ram_plan.ceiling &&
                     bytes <= eng->ram_plan.ceiling - eng->ram_plan.total();
        if (bounds_fit) {
            eng->ram_plan.set(Charge::bounds, bytes);
            ram_plan_lazy += bytes;
        }
    }

    uint32_t bound_page_capacity() const {
        return (std::min(1048576u, std::max(81920u, eng->max_context_tokens)) + 255u) / 256u;
    }
#endif

    KimiFastStatus agree_ram_plan(bool fits) {
        const auto rc = kimi::mla_mirror::agree_plan(mesh_plan_vote && eng->has_ctrl, fits,
            [&](const uint8_t* local, uint8_t* all) {
                return kimi_comm_v5_ctrl_allreduce_and_bytes(eng->comm, local, all, 1u);
            });
        if (rc != KIMI_FAST_OK) {
            if (mesh_plan_vote && rc == KIMI_FAST_ERR_OOM)
                std::fprintf(stderr, "[kimi_fast r%u] startup refused: a rank cannot fit the MLA mirror RAM plan\n",
                             cfg->rank);
            delete eng;
        }
        return rc;
    }

    uint64_t prefill_check_reservation() const {
        if (!eng->use_prefill_v7) return 0;
        uint64_t bytes = 0;
#if defined(KIMI_HAS_PREFILL_V7) && KIMI_PREFILL_DOWN_TWO_PASS && KIMI_PREFILL_DOWN_TWO_PASS_CHECK
        bytes += kimi_v7::MoeV7Scratch::down_check_bytes;
#endif
#if defined(KIMI_HAS_PREFILL_V7) && KIMI_PREFILL_DSA_THRESH_CHECK
        const auto per_workspace = kimi_prefill_v7::threshold_check_bytes(eng->pf_v7_chunk_m);
        bytes += per_workspace;
#if KIMI_PACKED_PREFILL
        if (eng->packed_prefill_enabled()) bytes += per_workspace;
#endif
#endif
        return bytes;
    }

    uint64_t projection_memory() const {
        if (eng->glp_collector) {
            // Device BF16 rows plus two host buffers including per-layer ownership masks.
            return uint64_t(KIMI_NUM_LAYERS) * (KIMI_HIDDEN * 6ull + 2ull);
        }
        return eng->glp ? uint64_t(eng->num_layers) * KIMI_HIDDEN * sizeof(float) : 0;
    }

    // KIMI_PREFILL_COMM_OPT host page tables of the prefix bulk split (PrefillPrefixPageMaps). The RAM plan charges
    // them like transport, so the NVMe pool key stays that of a build without them.
    uint64_t prefill_prefix_map_reservation() const {
#if defined(KIMI_HAS_PREFILL_V7) && KIMI_PREFILL_COMM_OPT
        if (eng->use_prefill_v7 && eng->sharded_kv) return kimi_comm_v5::PrefillPrefixPageMaps::bytes;
#endif
        return 0;
    }

    void set_pool_pages(SchedConfig& sc, uint32_t max_fit_pages) {
        sc.kv_phys_pages    = max_fit_pages;
        eng->kv_pool_tokens = max_fit_pages * SCHED_PAGE_TOKENS;
        if (eng->max_context_tokens > eng->kv_pool_tokens) {
            eng->max_context_tokens = eng->kv_pool_tokens;
        }
        eng->max_seq_pages = std::max<uint32_t>(
            (eng->max_context_tokens + SCHED_PAGE_TOKENS - 1u) >> SCHED_PAGE_SHIFT, sc.kv_phys_pages);
        sc.max_seq_pages   = eng->max_seq_pages;
    }

    SchedConfig scheduler_config() {
        SchedConfig sc = sched_v7_default_config(SCHED_KV_BF16_EXACT);
        sc.max_seqs               = std::max<uint32_t>(eng->max_concurrency * 2u, 16u);
        sc.max_batch_rows         = SCHED_MAX_BATCH_ROWS;
        sc.world_size             = (eng->sharded_kv && eng->rdma_enabled && eng->comm_mem.loopback_mode == 0u)
                                        ? cfg->world_size : 1u;
        sc.tree_log_decode        = 1u;
        sc.repl_kv_pages           = sc.world_size > 1u ? 64u : 0u;
        sc.rank                   = (sc.world_size > 1u) ? cfg->rank : 0u;
        sc.num_kda_layers         = uint32_t(eng->kda_states.size());
        sc.num_mla_layers         = uint32_t(eng->ctx_pools.size());
        sc.kv_precision           = SCHED_KV_BF16_EXACT;
        sc.kv_phys_pages          = std::max<uint32_t>((eng->kv_pool_tokens + SCHED_PAGE_TOKENS - 1u) >> SCHED_PAGE_SHIFT, 16u);
        eng->max_seq_pages        = std::max<uint32_t>(eng->max_seq_pages, sc.kv_phys_pages);
        sc.max_seq_pages          = eng->max_seq_pages;
        if (eng->opt_kda_slots > 0u) {
            sc.kda_slab_slots = std::max<uint32_t>(eng->opt_kda_slots, 2u);
        } else if (eng->num_layers >= 64u) {
            sc.kda_slab_slots = std::max<uint32_t>(eng->max_concurrency + 6u, 22u);
        } else {
            sc.kda_slab_slots = std::max<uint32_t>(eng->max_concurrency * 2u + 16u, 32u);
        }
        sc.allocate_gpu_slabs     = 1u;
        sc.gpu_kv_pages_cap       = 0u;
        sc.resident_weights_bytes = 0ull;
        sc.arena_bytes            = 0ull;
        sc.reserve_bytes          = 0ull;
        sc.usable_mem_bytes       = 128ull << 30;
        sc.model_precision_id     = 0x4B33314B315035ull ^ uint64_t(eng->num_layers);
        return sc;
    }

    void init_session_sam() {
        if (eng->sam_enabled && eng->has_dspark_loaded()) {
            SamGraceConfig scfg = sam_grace_default_config();
            scfg.enable_bypass = eng->sam_bypass_enabled ? 1u : 0u;
            scfg.history_excludes_root = kimi::kSamCommittedHistory ? 1u : 0u;
            if (sam_grace_init(&scfg, &eng->sam_ctx) != KIMI_FAST_OK) {
                eng->sam_ctx = nullptr;
            } else if (cfg->world_size > 1u && !eng->debug_bcast_tree) {
                // Every rank recomputes C=1 SAM bypass and fuse from its own context.
                // Restrict them to the session SAM, which all ranks build from the
                // same committed tokens, so they always pick the same path.
                sam_grace_set_session_only(eng->sam_ctx, 1u);
            }
            if (kimi::kBatchSamDraft && eng->sam_ctx) {
                eng->seq_sams.enable(scfg);
                // Prefix-cache hits are ingested on the table's helper thread, off the communicator's proxy cores.
                int proxy_cores[2] = {-1, -1};
                if (eng->comm) kimi_comm_v5_get_proxy_cores(eng->comm, proxy_cores);
                (void)eng->seq_sams.start_worker(proxy_cores);
            }
        }
    }

    KimiFastStatus init_scheduler() {
        init_session_sam();
        {
            SchedConfig sc = scheduler_config();

#if KIMI_MLA_LOCAL_MIRROR
            const uint64_t mirror_bytes = eng->mirror_reservation_bytes();
#endif
            // Node RAM OOM guard (default 116 GiB ceiling on 128 GB DGX Spark):
            // computes exact sched_v7 slab + weights + peak prefill/batch lazy workspaces!
            SchedPhysicalPlan plan{};
            const bool have_plan = sched_v7_compute_physical_plan(&sc, &plan) == SCHED_OK;
#if KIMI_VISION
            if (kimi::vision::tower_rank(offers, cfg->world_size) != UINT32_MAX) {
                uint8_t local = have_plan, all = local;
                if (eng->has_ctrl && !kimi_comm_v5_ctrl_allreduce_and_bytes(eng->comm, &local, &all, 1)) {
                    delete eng;
                    return KIMI_FAST_ERR_RDMA;
                }
                vision_plan_available = all;
            }
#endif
            if (have_plan) {
                // Use the largest TP6 vocabulary shard for a rank-uniform admission decision.
                const uint64_t draft_head_bytes = eng->has_dspark_loaded()
                    ? 27312ull * (DSPARK_HIDDEN / 32) * 18 +
                      uint64_t(KIMI_MAX_DECODE_M) * (DSPARK_HIDDEN + (DSPARK_HIDDEN / 32) * sizeof(float2))
                    : 0;
                const uint64_t est_weights = (eng->num_layers >= 64u)
                    ? (96500ull << 20) : (uint64_t(eng->num_layers) * (1024ull << 20));
                const uint64_t est_graphs  = (eng->num_layers >= 64u)
                    ? (1100ull << 20) : (128ull << 20);
                const bool sh_bulk_tmp = eng->sharded_kv;
                const uint64_t est_checks = prefill_check_reservation();
                uint64_t est_pf_v7_extra = est_checks + prefill_prefix_map_reservation();
#ifdef KIMI_HAS_PREFILL_V7
                if (sh_bulk_tmp) {
                    const uint32_t eff_mla_cap = std::min<uint32_t>(
                        std::max<uint32_t>(eng->max_context_tokens, 81920u), kimi_prefill_v7::SH_TMP_MLA_CAP);
                    if (eng->pf_v7_chunk_m <= 1536u) {
                        if (eff_mla_cap > 81920u) {
                            est_pf_v7_extra += uint64_t(eff_mla_cap - 81920u) * 576ull * sizeof(__nv_bfloat16);
                        }
                    } else if (eff_mla_cap > 262144u) {
                        est_pf_v7_extra += uint64_t(eff_mla_cap - 262144u) * 576ull * sizeof(__nv_bfloat16);
                    }
                    if (eng->rdma_enabled) {
                        const uint32_t est_dsa_slab = ((std::min<uint32_t>(1024u, eng->pf_v7_chunk_m) + 63u) / 64u) * 64u;
                        est_pf_v7_extra += uint64_t(est_dsa_slab) * KIMI_IDX_KEEP * sizeof(float);
                    }
                }
#endif
                uint64_t est_pf_v7   = eng->use_prefill_v7
                    ? (((eng->pf_v7_chunk_m <= 1536u)
                           ? ((sh_bulk_tmp ? 760ull : 660ull) << 20)
                           : (1536ull << 20)) + est_pf_v7_extra)
                    : 0ull;
                const uint64_t est_pf_ws   = (eng->sharded_kv || !eng->use_prefill_v7)
                    ? (eng->use_prefill_v7 ? (210ull << 20) : (400ull << 20))
                    : 0ull;
                const uint64_t est_legacy  = uint64_t(eng->ctx_pools.size()) * uint64_t(eng->kv_cap) *
                                             (576ull + KIMI_IDX_DIM) * 2ull;
                uint64_t est_dsa_scr = 0ull;
                if ((eng->sharded_kv || eng->max_concurrency > 1u) && eng->max_context_tokens > KIMI_IDX_KEEP) {
                    uint32_t peak_rows = CTX_V6_MAX_TREE_M;
                    uint32_t blocks = (eng->max_seq_pages + sc.world_size - 1u) / sc.world_size + 4u;
#if KIMI_SHORT_SUFFIX_DECODE_PASS
                    if (eng->sharded_kv && eng->rdma_enabled) {
                        blocks = suffix_scratch_pages(plan.gpu_kv_pages_allocated, sc.world_size);
                        // Scalar v7 prefill shares the suffix buffer and can request a full 64-row wave.
                        peak_rows = kimi::BatchExecArena::MAX_B;
                    }
#endif
                    uint32_t peak_bkt = kimi::dsa_blks_bucket(blocks);
                    uint32_t peak_cap = std::max<uint32_t>(4096u, ((peak_bkt * SCHED_PAGE_TOKENS) + 1023u) & ~1023u);
#if KIMI_LONE_DECODER_FAST_PATH
                    if (eng->sharded_kv) {
                        const uint32_t keys = lone_scratch_keys(sc.max_seq_pages, cfg->world_size, plan.gpu_kv_pages_allocated);
                        peak_cap = std::max(peak_cap, (keys + 1023u) & ~1023u);
                    }
#endif
                    est_dsa_scr = 3ull * uint64_t(peak_rows) * uint64_t(peak_cap) * sizeof(uint32_t);
                }
                uint64_t est_batch_spec = 0ull;
                if (eng->opt_batch_spec && eng->has_dspark_loaded()) {
                    // Use worst-case per-rank KV heads so all TP ranks compute identical OOM budgets
                    // (kimi_loader shards 16 KV heads as 3/2 only for TP6 and loads all 16 otherwise).
                    const uint32_t kvh = (cfg->world_size == 6u) ? 3u : DSPARK_KV_HEADS;
                    est_batch_spec = 2ull * DSPARK_MULTI_MAX_SLOTS * DSPARK_NUM_LAYERS *
                                     uint64_t(eng->batch_spec_window) * uint64_t(kvh) * DSPARK_HEAD_DIM * 2ull +
                                     uint64_t(DSPARK_NUM_TAPS) * KIMI_HIDDEN * sizeof(__nv_bfloat16) *
                                     (SCHED_MAX_BATCH_ROWS + DSPARK_MULTI_KV_SLOTS * DSPARK_MULTI_MAX_TAPS_PER_SLOT);
                }
                // Additional draft memory since KIMIV807, including the larger batched workspace.
                uint64_t draft_growth = draft_head_bytes + (est_batch_spec ? (1ull << 20) : 0ull);
#if KIMI_DSPARK_CTX_WITH_TIP
                if (eng->has_dspark_loaded() && cfg->enable_dspark) {
                    const uint32_t kvh = loader_world == 6u ? 3u : DSPARK_KV_HEADS;
                    const size_t rows = kimi::dspark::TipDirectory::slots * DSPARK_SLIDING_WINDOW + SCHED_PAGE_TOKENS;
                    draft_growth += rows * 2ull * DSPARK_NUM_LAYERS * kvh * DSPARK_HEAD_DIM * sizeof(__nv_bfloat16);
                }
#endif
                // Transport-only reservations (remote-KV cache, MLA mirror, packed-prefill arena, decode pipeline scratch)
                // count against live admission and RAM clipping and are excluded from the historical pool size used in
                // the disk fingerprint. KIMI_MLA_RANK_PARTIAL_LSE on the full TP mesh attends by per-rank partials: no KV
                // cache pool (except in the KV cache check build) and no MLA mirror (BatchExecArena::rkv_wanted /
                // mirror_wanted).
                uint64_t est_rkv = (kimi::rkv::kEnabled && sc.world_size > 1u
#if KIMI_MLA_RANK_PARTIAL_LSE && !KIMI_REMOTE_KV_CACHE_CHECK
                                    && sc.world_size != KIMI_TP_RANKS
#endif
                                   )
                    ? kimi::rkv::ArenaView::arena_bytes(uint32_t(eng->ctx_pools.size())) : 0ull;
#if KIMI_MLA_LOCAL_MIRROR
                est_rkv += mirror_bytes;
#endif
#if KIMI_L2_PF_WIDE && KIMI_L2_PF_WIDE_CHECK
                constexpr uint64_t resident_check = kimi::KimiEngine::l2_check_bytes;
#else
                constexpr uint64_t resident_check = 0;
#endif
                const uint64_t est_transport =
#if defined(KIMI_HAS_PREFILL_V7) && KIMI_PACKED_PREFILL
                    (eng->packed_prefill_enabled() ? (1544ull << 20) : 0ull) +
#endif
                    est_rkv;
                const uint64_t est_wide = sc.num_kda_layers * eng->wide_kda_extra_per_layer;
                const uint64_t est_batch   = ((eng->sharded_kv || eng->max_concurrency > 1u) ? (280ull << 20) : (150ull << 20)) +
                                             (128ull << 20) +
                                             est_dsa_scr + est_batch_spec + est_wide +
                                             est_transport
#if KIMI_UNION_BITMAP
                                             // the union bitmap's own allocation (BatchExecArena::uu_bm)
                                             + kimi::ubm::State::bytes(cfg->world_size, plan.gpu_kv_pages_allocated,
                                                                       kimi::BatchExecArena::MAX_B, KIMI_IDX_KEEP,
                                                                       CTX_V6_MAX_TREE_M * KIMI_IDX_KEEP)
#endif
                                             ;
#if KIMI_MOE_DOWN_PIPELINED
                // KIMI_MOE_DOWN_PIPELINED: the decode pipeline's resident scratch, transport only like the KV cache.
                const uint64_t est_pipe = kimi::DecodePipeline::resident_bytes;
#else
                constexpr uint64_t est_pipe = 0ull;
#endif
                uint64_t transport_bytes = est_rkv + est_pipe + resident_check + prefill_prefix_map_reservation();
                const uint64_t est_sched   = plan.mla_kv_slab_bytes + plan.dsa_kv_slab_bytes +
                                             plan.kda_slab_bytes + plan.arena_and_tables_bytes +
                                             uint64_t(plan.gpu_kv_pages_allocated) * plan.local_bounds_page_bytes;
                // Keep GLP resident even if KV admission shrinks the pool or the vision vote changes its size.
                const uint64_t fixed_runtime = est_weights + projection_memory() + draft_growth + est_graphs +
                                               est_pf_v7 + est_pf_ws + est_legacy + resident_check + est_batch + est_pipe;
                uint64_t est_total = fixed_runtime + est_sched;
                const uint64_t ceiling_gib = std::max<uint32_t>(kimi::engine_env_u32("KIMI_FAST_NODE_RAM_CEILING_GIB", 116u), 16u);
                const uint64_t NODE_RAM_CEILING = ceiling_gib << 30;
                uint64_t base_fixed = fixed_runtime + plan.kda_slab_bytes + plan.arena_and_tables_bytes +
                                      sc.repl_kv_pages * plan.local_total_page_bytes;
                const uint64_t per_local_page = plan.local_total_page_bytes;
#if KIMI_MLA_LOCAL_MIRROR
                const uint64_t min_local_pages = kimi::mla_mirror::min_local_kv_pages(
                    mirror_bytes ? kimi::mla_mirror::first_length : 0u, sc.world_size);
#elif KIMI_VISION || (defined(KIMI_HAS_PREFILL_V7) && KIMI_PREFILL_SUPERCHUNK)
                const uint64_t min_local_pages = (16u + sc.world_size - 1u) / sc.world_size;
#endif
#if defined(KIMI_HAS_PREFILL_V7) && KIMI_PREFILL_SUPERCHUNK
                uint64_t super_growth = uint64_t(mesh_super_mib) << 20;
#if KIMI_PACKED_PREFILL && KIMI_PREFILL_DSA_THRESH_CHECK
                if (super_growth && eng->packed_prefill_enabled())
                    super_growth += kimi_prefill_v7::threshold_check_bytes(kimi_v7::MOE_V7_SUPER_M - eng->pf_v7_chunk_m);
#endif
                const bool fits = est_total + super_growth <= NODE_RAM_CEILING ||
                    (!env_pool_toks && per_local_page &&
                     base_fixed + super_growth + min_local_pages * per_local_page <= NODE_RAM_CEILING);
                if (!agree_super_plan(fits)) { delete eng; return KIMI_FAST_ERR_RDMA; }
                if (!eng->pf_super_enabled) super_growth = 0;
                est_total += super_growth;
                base_fixed += super_growth;
                est_pf_v7 += super_growth;
#endif
#if KIMI_MLA_LOCAL_MIRROR
                if (mirror_bytes && kimi::mla_mirror::custom_window)
                    mirror_prefill_budget = {est_pf_v7, est_pf_ws};
#endif
                ram_plan_lazy = est_graphs + est_pf_v7 + est_pf_ws + est_batch + draft_growth;
#if KIMI_AST_STAGE_CREDIT
                planned_head = draft_head_bytes;
#if KIMI_C18_CREDIT
                c18 = {est_pf_ws, est_wide};
#if KIMI_C18_ARENA
                c18_transport = est_rkv;
#endif
#endif
#endif
#if KIMI_VISION
                vision_prefill = {est_pf_v7, est_pf_ws};
                if (vision_plan_available) {
                    const auto cache_transport = transport_bytes + est_checks
#if defined(KIMI_HAS_PREFILL_V7) && KIMI_PREFILL_SUPERCHUNK
                        + super_growth
#endif
                        ;
                    budgets[cfg->rank].cache_tokens = est_total <= NODE_RAM_CEILING || !per_local_page ? cache_pool_tokens :
                        kimi::startup_digest_cache_pool_tokens(cache_pool_tokens, NODE_RAM_CEILING, est_total, base_fixed,
                            draft_growth, cache_transport, per_local_page, sc.world_size, SCHED_PAGE_TOKENS);
                    if (!plan_vision(NODE_RAM_CEILING, min_local_pages * per_local_page, est_total, base_fixed,
                                     per_local_page, sc)) { delete eng; return KIMI_FAST_ERR_RDMA; }
                }
#endif
                eng->ram_plan.set(Charge::startup, std::min<uint64_t>(est_total, NODE_RAM_CEILING));
                ram_plan_ok      = true;
                eng->ram_plan.ceiling = NODE_RAM_CEILING;
#if KIMI_VISION
                if (vision_plan_available) {
                    if (planned_pages < 16u) return agree_ram_plan(false);
                    if (planned_pages < sc.kv_phys_pages) {
                        set_pool_pages(sc, planned_pages);
                        est_total = base_fixed + ((planned_pages + sc.world_size - 1) / sc.world_size) * per_local_page;
                    }
                    ram_plan_lazy += vision_bytes;
                    eng->ram_plan.set(Charge::startup, est_total + vision_bytes);
                } else
#endif
                if (est_total > NODE_RAM_CEILING) {
#if KIMI_MLA_LOCAL_MIRROR
                    // Fixed reservations survive automatic KV pool sizing. Leave enough pages to enter the window.
                    if (mirror_bytes && (env_pool_toks || !per_local_page ||
                        base_fixed + min_local_pages * per_local_page > NODE_RAM_CEILING)) {
                        std::fprintf(stderr, "[kimi_fast r%u] RAM plan cannot fit %.3f MiB MLA mirror and KV pool\n",
                                     cfg->rank, double(mirror_bytes) / (1u << 20));
                        return agree_ram_plan(false);
                    }
#endif
                    if (env_pool_toks > 0ull || base_fixed >= NODE_RAM_CEILING || per_local_page == 0ull) {
                        std::fprintf(stderr, "[kimi_fast r%u] Pool OOM guard triggered: est_total=%.2f GiB > %llu GiB "
                                     "(kv_pool=%u, sharded=%d, world=%u, kda_slots=%u)\n",
                                     cfg->rank, double(est_total) / double(1ull << 30),
                                     (unsigned long long)ceiling_gib,
                                     eng->kv_pool_tokens, int(eng->sharded_kv), sc.world_size, sc.kda_slab_slots);
                        return agree_ram_plan(false);
                    }
                    uint32_t max_fit_pages = uint32_t((NODE_RAM_CEILING - base_fixed) / per_local_page) * sc.world_size;
                    if (max_fit_pages < 16u) {
                        std::fprintf(stderr, "[kimi_fast r%u] Pool OOM guard: insufficient headroom for KV pool!\n", cfg->rank);
                        return agree_ram_plan(false);
                    }
                    // Reproduce H-2 admission for the disk key, including TP page rounding.
                    // The live pool and startup agreement still use the full draft (and KV cache) reservation.
                    cache_pool_tokens = kimi::startup_digest_cache_pool_tokens(
                        cache_pool_tokens, NODE_RAM_CEILING, est_total, base_fixed, draft_growth,
#if defined(KIMI_HAS_PREFILL_V7) && KIMI_PREFILL_SUPERCHUNK
                        transport_bytes + est_checks + super_growth,
#else
                        transport_bytes + est_checks,
#endif
                        per_local_page, sc.world_size, SCHED_PAGE_TOKENS);
                    set_pool_pages(sc, max_fit_pages);
                }
            }
#if defined(KIMI_HAS_PREFILL_V7) && KIMI_PREFILL_SUPERCHUNK
            else if (!agree_super_plan(false)) { delete eng; return KIMI_FAST_ERR_RDMA; }
#endif
#if defined(KIMI_HAS_PREFILL_V7) && KIMI_DSA_PERSIST_BOUNDS
            plan_optional_bounds(sc.world_size);
#endif
#if KIMI_MLA_LOCAL_MIRROR
            if (mirror_bytes && !ram_plan_ok) {
                std::fprintf(stderr, "[kimi_fast r%u] no memory plan for %.3f MiB MLA mirror\n",
                             cfg->rank, double(mirror_bytes) / (1u << 20));
                return agree_ram_plan(false);
            }
#endif
            const auto plan_status = agree_ram_plan(true);
            if (plan_status != KIMI_FAST_OK) return plan_status;
            sc.admission_context = eng->kv_admission_cap ? eng->max_context_tokens : 0u;
            if (sched_v7_init(&sc, &eng->sched) != SCHED_OK) {
                std::fprintf(stderr, "[kimi_fast r%u] sched_v7_init failed (pages=%u, kda_slots=%u, world=%u); batch ABI disabled\n",
                             cfg->rank, sc.kv_phys_pages, sc.kda_slab_slots, sc.world_size);
                eng->sched = nullptr;
            } else {
#if KIMI_TURBO_PREFILL_DYNK
                if (eng->turbo) sched_v7_enable_dynk_prefill(eng->sched);
#endif
                eng->ram_plan.set(Charge::scheduler_host, kimi::scheduler_host_bytes(*eng->sched));
                eng->charge_sequence_buffers();
                sched_v7_set_inplace_non_speculative(eng->sched, 1u);
                sched_v7_set_lockstep_reclaim(eng->sched, eng->has_ctrl ? 1u : 0u);
            }
        }
        return KIMI_FAST_OK;
    }

    KimiFastStatus agree_startup_digest() {
        // 4. Cross-rank Startup Config Digest Handshake + Follower Reverse ACK (prevents silent collective desync!)
        nvme_dir_env = std::getenv("KIMI_FAST_NVME_CACHE_DIR");
        nvme_dir_set  = !eng->glp_collector && (nvme_dir_env && nvme_dir_env[0] != '\0');

        {
            uint32_t temp_bits = 0u;
            std::memcpy(&temp_bits, &eng->sampling_temp, sizeof(uint32_t));
            const float dspark_2pass_c0 = 0.45f;
            uint32_t dspark_2pass_c0_bits = 0u;
            std::memcpy(&dspark_2pass_c0_bits, &dspark_2pass_c0, sizeof(uint32_t));
            // Keep the wire size and all legacy fields. Reserve a distinct GLP protocol
            // by toggling the high bit of the ASCII version. Never alias policy bits.
            local_d.magic = kimi::startup_glp_magic(bool(eng->glp), eng->glp_collector);
            local_d.world_size            = cfg->world_size;
            local_d.num_layers            = eng->num_layers;
            local_d.tp6_sharded_moe_dense = eng->tp6_sharded_moe_dense ? 1u : 0u;
#if KIMI_AST_GLINT
            // The extra prefill-slot gather must be a uniform choice. Lock
            // eligibility before graph capture and compare it on all ranks.
            eng->ast_glint_ready=eng->cfg.world_size==6u && eng->tp6_sharded_moe_dense &&
                !eng->weights_v7_repacked && !eng->turbo && !eng->cms_bf16 &&
                eng->rdma_enabled && eng->has_ctrl && eng->comm_mem.ranks==6u &&
                eng->cfg.rank==eng->comm_mem.rank && !eng->comm_mem.loopback_mode &&
                eng->comm_mem.ctl && eng->comm_mem.prefill_peer_bytes>=8u*352u*2u &&
                eng->comm_mem.gpu_ctl && eng->comm_mem.prefill_send && eng->comm_mem.prefill_recv &&
                eng->comm_mem.flags && eng->stream_side!=eng->stream_main &&
                eng->stream_side && eng->ev_split && eng->ev_join && eng->d_state &&
                eng->ast_glint_local && eng->ast_glint_all;
            std::fprintf(stderr,"[ast-glint] enabled=%u arm=%d\n",unsigned(eng->ast_glint_ready),int(KIMI_AST_GLINT));
#endif
            local_d.dspark_loaded         = (eng->has_dspark_loaded() ? 1u : 0u) |
                                            (uint32_t(KIMI_AST_ALIAS_CAP)<<12u) | (1u<<24u) | (1u<<10u) |
                                            (eng->dspark.conf_w ? 2u : 0u) | (eng->dspark.conf_b ? 4u : 0u);
            local_d.dspark_loaded |= kimi::kStartupBindingReclaim;
            local_d.max_context           = eng->kv_cap;
            local_d.dspark_loaded |= (kimi::ast_rate::variant<<7u) | kimi::ast_rate::kernel_tag;
            local_d.dspark_loaded |= 1u<<5u;  // SIFT 1
            local_d.spec_budget_B         = spec_B;
            local_d.spec_width_W          = spec_W;
            local_d.spec_depth_D          = spec_D;
            // Draft pass count and pass-2 root band as compiled into the linked drafter (dspark_tree_build_config),
            // every legal combination distinct.
            local_d.spec_beam_passes      = kimi::startup_digest_spec_passes(lib_passes, lib_band_lo, lib_band_hi);
            // The one-pass and two-pass fields stop at bit 28. Agree on the boot order
            // before any rank issues a draft or replica vote. Cache canonicalization removes it.
            static_assert(kimi::startup_digest_spec_passes(255u,1023u,1023u) == ((1u << 29u) - 1u));
            local_d.spec_beam_passes |= 1u << 29u;
            local_d.dspark_nvfp4          = dspark_2pass_c0_bits;
            local_d.mla_mirror_window     = 0u;
            // Same target arithmetic. Distinguish proposal algorithms at startup only.
            local_d.dspark_loaded |= 1u << 11;  // short greedy root v2, no overlap with rate or binding
            local_d.sam_enabled           = eng->sam_enabled ? 1u : 0u;
            local_d.sam_bypass            = kimi::kStartupCopyStopLimit | uint32_t(eng->sam_bypass_enabled);
#if KIMI_WIDE_COPY_ADAPTIVE
            local_d.sam_bypass |= kimi::startup_copy_policy_bits(KIMI_WIDE_COPY_FIXED_CAP);
#endif
            local_d.sam_ready             = (eng->sam_ctx != nullptr) ? 1u : 0u;
#if KIMI_S18_SHARED
            // sam_ready 31 and 7 identify the two schedule changes, also in the disk key.
            local_d.sam_ready |= kimi::s18::vote(KIMI_S18_SHARED);
#endif
#if KIMI_AST_GLINT
            static_assert(KIMI_AST_GLINT == 1 || KIMI_AST_GLINT == 2);
            static_assert((kimi::kGlintMask & kimi::b18::vote) == 0u);
            local_d.sam_ready |= kimi::startup_glint(KIMI_AST_GLINT, eng->ast_glint_ready);
#endif
#if KIMI_B18_PREFILL
            local_d.sam_ready |= kimi::kStartupShortPrefill;
#endif
#if KIMI_B18_SLAB
            // Two AR operations per selected layer. Keep this in the NVMe fingerprint too.
            local_d.sam_ready |= kimi::slab18::vote;
#endif
            local_d.sam_ready |= 51u<<8u;   // FLUX schedule 51
            local_d.sam_ready |= 15u<<20u;  // WEFT 15
#if KIMI_AST_ALTO
            static_assert(KIMI_AST_ALTO==1 || KIMI_AST_ALTO==2);
            local_d.sam_ready |= uint32_t(KIMI_AST_ALTO)<<26u;
#endif
#if KIMI_B18_ALTO || KIMI_B18_FINCH
            local_d.sam_ready |= kimi::b18::vote;
#endif
            local_d.temp_bits             = temp_bits;
            local_d.seed_lo               = uint32_t(eng->sampling_seed & 0xFFFFFFFFull);
            local_d.seed_hi               = uint32_t(eng->sampling_seed >> 32);
            // Agree on head vote before replicas.
            local_d.sam_ready |= 1u << 6u;
            // These fixed fields retain the existing wire layout and the KIMIV807 cache key.
            // Pack actual allocated prefill_peer_bytes MiB (matches comm_proxy_v5.cpp even on bad env strings!)
            const uint32_t pf_peer_mb       = eng->rdma_enabled
                ? (eng->comm_mem.prefill_peer_bytes >> 20u)
                : (COMM_V5_DEFAULT_PREFILL_PEER >> 20u);
#if KIMI_AST_TIDE
            // sam_ready bit 0 remains the runtime state, 1..4 select this MLA graph.
            static_assert(KIMI_AST_TIDE >= 10 && KIMI_AST_TIDE <= 12);
            local_d.sam_ready |= uint32_t(KIMI_AST_TIDE) << 1u;
#endif
#if KIMI_B18_SLOTS
            // A different grouping issues different collectives. Keep the experiment's disk key separate.
            local_d.sam_ready |= 1u << 24u;
#endif
            local_d.use_prefill_v7 =
#ifdef KIMI_HAS_PREFILL_V7
                (eng->use_prefill_v7 ? 1u : 0u) |
                (eng->opt_moe_postwht_4pass ? (1u << 31) : 0u) |  // RS overlap
#endif
                (7u << 5) |                      // dual-OB Down, BF16 residual, near-tail checkpoint
                // One-pass C=1 prefill plan (KIMI_PREFILL_ONE_PASS): other forward passes and an extra vote, so
                // ranks must agree. It publishes the chunk plan's states (a pass with a row-coupled fallback is
                // redone), so the NVMe fingerprint masks it.
                (KIMI_PREFILL_ONE_PASS ? (1u << 1) : 0u) |
                // --turbo lossy routed-MoE FC1 in prefill (KIMI_TURBO_PREFILL_FP8); 0 without --turbo. Other prefill
                // arithmetic, so the NVMe fingerprint keeps these bits.
                ((eng->turbo_prefill_fp8() << kimi::kStartupPrefillTurboFp8Shift) & kimi::kStartupPrefillTurboFp8Mask) |
                // --turbo single-pass FP16 KDA WY prefill (KIMI_TURBO_KDA_FP16); 0 without --turbo.
                (eng->turbo_kda_fp16() ? kimi::kStartupPrefillTurboKdaFp16 : 0u) |
                ((pf_peer_mb & 0xFFu) << 8) |
                (1u << 16) | (3u << 17) |        // SMEM btab and Q14.17 scatter mode
                (7u << 19) |                     // ping-pong, grouped GEMM, fused routed AR
                (15u << 25) | (1u << 30);        // sort, concurrent prefill, HGRP16, absorbed MLA, S1 overlap
            // Bits 17..18 record the compiled prefill wire schedule (shared direct-row owner, DSA owner merge;
            // PrefillV7RunArgs defaults); bits 19..20 record the compiled prefill replica schedule (row-owner
            // shared K2 and row-owner router, agreed per boot by init_prefill_replicas); bit 21 records the
            // {8, 8, 8, 4} MoE Down ReduceScatter pass plan (slice widths are part of the RS wire layout). They are
            // bit-identical (KL = 0.0), so the NVMe fingerprint masks them, but every rank must run the same collectives.
            constexpr uint32_t pf_wire_cut_bits =
#ifdef KIMI_HAS_PREFILL_V7
                (1u << 17) | (1u << 18) | (1u << 19) | (1u << 20) | (1u << 21);
#else
                0u;
#endif
            local_d.sched_ready = (eng->sched ? 1u : 0u) | (1u << 2) |  // optimized batch budget
                                  (eng->turbo_mla_tc() ? kimi::kStartupSchedTurboMlaTc : 0u) |
                                  (eng->weights_v7_repacked   ? (1u << 11) : 0u) |
                                  (eng->opt_kda_inter48       ? (1u << 12) : 0u) |
                                  (eng->opt_moe_prewht_fc1    ? (1u << 13) : 0u) |
                                  (eng->opt_moe_postwht_4pass ? (1u << 14) : 0u) |
                                  (eng->turbo                 ? (1u << 15) : 0u) |  // lossy --turbo
                                  (eng->turbo_dsa_tc()        ? kimi::kStartupSchedTurboDsaTc : 0u) |
                                  // --turbo weight profile (0 W4, 1 W6, 2 HYBRID); 0 without --turbo
                                  (eng->turbo ? ((kimi::turbo_profile() & 3u) << 22) : 0u) |
                                  // --turbo Foveated-EDV MoE unique-expert cap (0 = off); 0 without --turbo
                                  (eng->turbo ? ((kimi::turbo_edv_max_u() & 0xFFu) << 3) : 0u) |
                                  // --turbo Foveated-EDV draft-row gates NOT renormalized (KIMI_TURBO_EDV_RENORM=0);
                                  // 0 without --turbo, with the filter off or with renormalization (the default)
                                  ((eng->turbo && kimi::turbo_edv_max_u() > 0u && !kimi::turbo_edv_renorm())
                                       ? (1u << 25) : 0u) |
                                  // --turbo EDV-aware C=1 verify horizon (v1.4; spec_horizon_turbo_edv_policy):
                                  // v1.3.0 --turbo ranks pick other verify widths, so they must not mix
                                  ((eng->turbo && eng->edv_max_u > 0u) ? (1u << 26) : 0u) |
                                  // --turbo BF16-wire c_ms (routed MoE AllReduce, kimi_comm_v5_ar_bf16w_*)
                                  (eng->cms_bf16 ? (1u << 27) : 0u) |
                                  // startup-only: draft-only W6A8 DSpark layers (no KV / output change)
                                  (kimi::KIMI_DSPARK_DRAFT_W6A8 ? (1u << 24) : 0u) |
                                  // draft arithmetic of the DSpark step variants (dspark_step_variants.h): split
                                  // window attention, W6 w_fc (no KV / output change)
                                  ((KIMI_DSPARK_GQA_TILED == 2) ? (1u << 28) : 0u) |
                                  (KIMI_DSPARK_FC_W6A8 ? (1u << 29) : 0u) |
                                  (eng->turbo_fc1_btab() ? kimi::kStartupSchedTurboFc1Btab : 0u) |
                                  pf_wire_cut_bits;
            local_d.max_concurrency       = eng->max_concurrency;
            constexpr uint32_t tmp_mla_code = (262144u - 81920u) >> 8u;
            local_d.sharded_kv = (eng->sharded_kv ? 1u : 0u) |
                                 ((kimi::SHARDED_PF_2STAGE_MIN_KV & 0x1FFFFu) << 1u) |
                                 (tmp_mla_code << 18u);
            local_d.kv_pool_tokens = eng->kv_pool_tokens;
            local_d.debug_bcast_tree = (eng->debug_bcast_tree ? 1u : 0u) |
                                       (7u << 1) | (1u << 5) |  // skip sync, multirow, sequence parallel, bulk KV
                                       (7u << 8) | (1u << 15) | // two-stage prefill, DSA, C1 graph, decode overlap
                                       ((CTX_V6_MAX_TREE_M & 0xFFu) << 16u) |
                                       ((kimi::BatchExecArena::MAX_B & 0xFFu) << 24u);
            uint32_t kda_slots_cfg = 0u;
            if (eng->sched) {
                SchedMemUsage su{};
                sched_v7_get_mem_usage(eng->sched, &su);
                kda_slots_cfg = su.kda_slots_total;
            }
            // Preserve all baked option bits. Bit 10: per-sequence SAM copy
            // drafting (kBatchSamDraft): other draft trees and verify rows, so ranks must agree; draft-only, so the
            // NVMe fingerprint masks it.
            constexpr uint32_t fixed_opt_flags = 0x3FFu | (0x3FFu << 11) |
                                                 (0xFu << 22) | (7u << 27) | (1u << 31);
            static_assert((fixed_opt_flags & kimi::kStartupOptPrefillSplitMoeRs) == 0u);
            local_d.opt_flags = fixed_opt_flags | (eng->opt_batch_spec ? (1u << 21) : 0u) |
                                (nvme_dir_set ? (1u << 26) : 0u) | (kimi::kBatchSamDraft ? (1u << 10) : 0u);
            local_d.pf_v7_chunk_m         = eng->pf_v7_chunk_m;
#if KIMI_L18_FINCH
            if (!eng->turbo) local_d.pf_v7_chunk_m |= kimi::l18::vote;
#endif
#if KIMI_T18_RIDES
            if (eng->turbo) local_d.pf_v7_chunk_m |= kimi::t18::vote(KIMI_T18_RIDES);
#endif
#if KIMI_TM18
            local_d.pf_v7_chunk_m |= kimi::tm18::vote(eng->turbo != nullptr);
#endif
#if KIMI_TL18
            local_d.pf_v7_chunk_m |= kimi::tl18::chunk_vote(eng->turbo != nullptr);
#endif
#ifdef KIMI_HAS_PREFILL_V7
            // The archive owns the selected implementation. Keep separate disk
            // keys until the full output comparison has passed on TP6.
            if (eng->turbo && eng->use_prefill_v7) {
                const auto fp8 = eng->turbo_prefill_fp8() ? kimi_v7::moe_prefill_v7_fp8_schedule() : 0u;
                kimi::startup_prefill_trials(local_d, fp8, KIMI_P18_ROUTER != 0);
                if (eng->opt_kda_inter48 && kimi_v7::kda_wy_v7_turbo_reuse()) {
                    local_d.pf_v7_chunk_m |= kimi::kStartupKda18;
                    std::fprintf(stderr, "[kda18 r%u] Turbo FP16 reuse slab=192 enabled\n", cfg->rank);
                }
#if KIMI_P18_SHARED
                local_d.pf_v7_chunk_m |= kimi::kStartupSharedPrefix;
#endif
            }
#endif
            local_d.kda_slab_slots        = kda_slots_cfg;
            // Bit 27: the acquire fence is the one-byte AND vote (agree_acquire_fence), so ranks with the older
            // status-broadcast fence refuse to start together. Control protocol only: the NVMe fingerprint keeps
            // just bit 0 of this field.
            local_d.spec_dyn_m            = 1u |
                                            (((eng->conc_pf_chunk >> SCHED_PAGE_SHIFT) & 0x1Fu) << 1u) |
                                            ((eng->conc_pf_min_rem & 0x1FFFu) << 6u) |
                                            ((eng->conc_pf_dec_burst & 0x7Fu) << 19u) |
                                            (kimi::kIrlsPerSeq ? (1u << 26u) : 0u) |
                                            (1u << 27u) |
                                            // Per-kind decode graph cache: ranks with different eviction
                                            // policies disagree on hits and stall in the capture status exchange.
                                            (kimi::decode_graph_cache_legacy() ? 0u : (1u << 28u)) |
                                            (kimi::kC1ResumeDraft ? (1u << 29u) : 0u) |
                                            (1u << 30u) |  // boot batch-arena vote (reserve_copy_arena)
                                            (kimi::kSamCommittedHistory ? (1u << 31u) : 0u);
            std::memcpy(&local_d.spec_dyn_m4_bits, &eng->spec_dyn_m4_conf, sizeof(uint32_t));
            std::memcpy(&local_d.spec_dyn_m8_bits, &eng->spec_dyn_m8_conf, sizeof(uint32_t));
            local_d.decode_split_shared   = eng->opt_decode_split_shared;
            local_d.batch_digest_interval = eng->batch_digest_interval;
            local_d.batch_spec_cfg        = (eng->batch_spec_max_bseq & 0xFFu) |
                                            ((eng->batch_spec_max_rows & 0xFFu) << 8u) |
                                            ((eng->batch_spec_window & 0xFFFFu) << 16u);
#if KIMI_B18_POLICY
            static_assert(kimi::KimiEngine::batch_spec_max_bseq < 16u);
            // Agreed on the wire. Fingerprint projects fixed limits over the low 16 bits.
            local_d.batch_spec_cfg |= kimi::b18::startup_tag(eng->turbo != nullptr);
#endif
        }
        fill_digest_extension();
        return exchange_startup_digest();
    }

    // Agreement fields after the KIMIV807 prefix (startup_digest.h); startup_digest_fingerprint_input projects the
    // arithmetic-changing switch bits into the fingerprint copy.
    void fill_digest_extension() {
        // Compile-time horizon cost model (KIMI_HORIZON_*): ranks must pick the same verify widths. spec_horizon.hpp is
        // header-only and this translation unit is the only one in the library that instantiates it
        // (choose_verify_budget), so the advertised constants are the ones the decision uses.
        const kimi::spec_boost::SpecHorizonCostBits hb = kimi::spec_boost::spec_horizon_cost_bits();
        local_d.horizon_step_ms_bits       = hb.step_ms;
        local_d.horizon_row_ms_bits        = hb.row_ms;
        local_d.horizon_turbo_step_ms_bits = hb.turbo_step_ms;
        local_d.horizon_turbo_row_ms_bits  = hb.turbo_row_ms;
        local_d.sched_policy_version       = sched_v7_decision_policy_version(eng->kv_admission_cap ? 1u : 0u);
        // Request validation and copy limits use the logical limit; the page table bounds every sequence.
        local_d.max_context_tokens         = eng->max_context_tokens;
        local_d.max_seq_pages              = eng->max_seq_pages;
        // Configured switches whose effective state is compared elsewhere: enable_dspark gates C=1 drafting and the
        // wide-copy dispatch (copy_rows) even on ranks without a loaded drafter.
#ifdef KIMI_HAS_PREFILL_V7
        if (eng->use_prefill_v7 && eng->sharded_kv) local_d.switch_flags |= kimi::kStartupPrefillGeometry;
        constexpr auto down_mode = kimi_v7::kDownBuild;
#else
        constexpr auto down_mode = kimi_v7::DownBuild::Single;
#endif
        local_d.config_flags = (cfg->enable_dspark != 0u) ? kimi::kStartupConfigEnableDspark : 0u;
        local_d.switch_flags |= kimi::startup_down_switch_flags(down_mode);
#if defined(KIMI_HAS_PREFILL_V7) && KIMI_PREFILL_SKIP_PLACEHOLDER_ROWS
        local_d.switch_flags |= kimi::startup_router_row_flags(KIMI_PREFILL_SKIP_PLACEHOLDER_ROWS,
                                                               KIMI_PREFILL_SKIP_PLACEHOLDER_ROWS_CHECK);
#endif
#if defined(KIMI_HAS_PREFILL_V7) && KIMI_PACKED_PREFILL
        local_d.switch_flags |= kimi::kStartupSwitchPackedPrefill;
#endif
#if KIMI_SHORT_SUFFIX_DECODE_PASS
        // Decode arithmetic in published prefill state: in the NVMe fingerprint, with the effective WHT masks.
        local_d.switch_flags |= kimi::kStartupSwitchShortSuffixDecode;
#endif
#if KIMI_PARTIAL_TIP_CACHE
        // RAM-only tips: their caches never key the entries of a build without them (NVMe fingerprint).
        local_d.switch_flags |= kimi::kStartupSwitchPartialTip;
#endif
#if KIMI_PREFILL_NEAR_TAIL_CKPT
        // Near-tail cut from two full pages on: other rows share a chunk-wide MoE fallback (NVMe fingerprint).
        local_d.switch_flags |= kimi::kStartupSwitchNearTailCkpt;
#endif
#if defined(KIMI_HAS_PREFILL_V7) && KIMI_PREFILL_ALPHA_ON_WEIGHTS
        kimi::startup_digest_prefill_alpha(local_d, eng->pf_v7_ws.moe_sc.scale_block_accum);
#endif
#if KIMI_TURBO_PREFILL_DYNK
        local_d.config_flags |= kimi::startup_prefill_dynk_flag(eng->turbo != nullptr);
#endif
#if KIMI_TURBO_DECODE_DYNK
        // The effective policy and threshold enter the NVMe fingerprint only under --turbo.
        local_d.switch_flags |= kimi::startup_decode_dynk_flags(eng->turbo != nullptr);
#endif
#if KIMI_L2_PF_WIDE && KIMI_L2_PF_WIDE_CHECK
        if (eng->l2_counts) local_d.switch_flags |= kimi::kStartupSwitchL2PrefetchCheck;
#endif
#if KIMI_VISION
        local_d.switch_flags |= kimi::kStartupSwitchVision;
#endif
#ifdef KIMI_HAS_PREFILL_V7
        kimi::startup_digest_prefill_comm(local_d, KIMI_PREFILL_COMM_OPT, KIMI_PREFILL_SUPERCHUNK_CHECK);
#endif
#if KIMI_MOE_DOWN_PIPELINED
        local_d.switch_flags |= kimi::kStartupSwitchDecodePipeline;
        if (KIMI_MOE_DOWN_PIPELINED_CHECK) local_d.switch_flags |= kimi::kStartupSwitchDecodePipelineCheck;
#endif
#if KIMI_LONE_DECODER_FAST_PATH
        // Static C=1 MLA with the paged kernel's softmax sentinel: stored decode state can differ (NVMe fingerprint).
        local_d.switch_flags |= kimi::kStartupSwitchLoneDecoder;
#endif
        // Build switches that change the C=1 sharded pass's KV gather payloads (remote_kv_cache.h).
#if KIMI_MLA_LOCAL_MIRROR
        local_d.mla_mirror_window = kimi::startup_digest_mirror_window(kimi::mla_mirror::first_length,
                                                                      kimi::mla_mirror::capacity);
        local_d.switch_flags |= kimi::kStartupSwitchMlaMirror;
        if (KIMI_MLA_LOCAL_MIRROR_CHECK) local_d.switch_flags |= kimi::kStartupSwitchMlaMirrorCheck;
        if (KIMI_MLA_MIRROR_COMPACT) local_d.switch_flags |= kimi::kStartupSwitchMlaMirrorCompact;
#endif
        if (kimi::rkv::kEnabled) local_d.config_flags |= kimi::kStartupConfigRemoteKvCache;
        if (kimi::rkv::kCheck) local_d.config_flags |= kimi::kStartupConfigRemoteKvCacheCheck;
        if (kimi::rkv::kCheckCorrupt) local_d.config_flags |= kimi::kStartupConfigRemoteKvCacheCorrupt;
        // Decode MoE Down in Q14.17 (KIMI_MOE_DOWN_Q1417): other arithmetic, so ranks must agree and the NVMe
        // fingerprint separates it (startup_digest_fingerprint_input).
#if KIMI_MOE_DOWN_Q1417
        local_d.config_flags |= kimi::kStartupConfigMoeDownQ1417;
#endif
#if KIMI_WIDE_DECODE_FAST
        // Wide decode forms (KIMI_WIDE_DECODE_FAST): other arithmetic for 17..64-row steps, so ranks must agree and
        // the NVMe fingerprint keeps the bit.
        local_d.use_prefill_v7 |= kimi::kStartupPrefillWideDecodeFast;
#endif
#if KIMI_WIDE_DECODE_ROWEXACT
        // Position-ordered all-fit DSA rows in the sharded decode passes: other arithmetic just below 2048 tokens, so
        // ranks must agree and the NVMe fingerprint keeps the bit.
        local_d.use_prefill_v7 |= kimi::kStartupPrefillWideDecodeRowExact;
#endif
#if KIMI_C1_SHORT_UNFUSED_CHECK
        local_d.switch_flags |= kimi::kStartupSwitchShortUnfusedCheck;
#endif
        // Per-rank partial MLA attention merged by log-sum-exp (KIMI_MLA_RANK_PARTIAL_LSE): other arithmetic, so ranks
        // must agree and the NVMe fingerprint separates it (startup_digest_fingerprint_input).
#if KIMI_MLA_RANK_PARTIAL_LSE
        local_d.switch_flags |= kimi::kStartupSwitchMlaRankPartialLse;
#endif
        if (KIMI_PREFILL_ONE_PASS_FORCE_REDO) {
            local_d.config_flags |= kimi::kStartupConfigOnePassForceRedo |
                                    (uint32_t(KIMI_PREFILL_ONE_PASS_FORCE_REDO) << kimi::kStartupConfigOnePassForceRedoShift);
        }
#if KIMI_TURBO_CMS_WIDE
        // --turbo BF16-wire c_ms call shape (rows per call, grid): other collectives, same output bits.
        if (eng->cms_bf16) local_d.config_flags |= kimi::kStartupConfigTurboCmsWide;
#endif
#if KIMI_TURBO_EDV_SPECIAL_GUARD || KIMI_TURBO_CONTROL_VETO
        kimi::startup_apply_control_policy(local_d, eng->control_policy());
#endif
#if KIMI_TURBO_BATCH_EDV
        // --turbo batched Foveated-EDV: other draft-row outputs and a per-layer filter launch in batched steps.
        if (eng->turbo && eng->edv_max_u > 0u) local_d.config_flags |= kimi::kStartupConfigTurboBatchEdv;
#endif
#ifdef KIMI_HAS_PREFILL_V7
        // Lossy --turbo routed-MoE FC1 compiled into the prefill library (KIMI_TURBO_PREFILL_FP8), with or without
        // --turbo: ranks built with different variants refuse to start together.
        const uint32_t pf_fp8_built = kimi_v7::moe_prefill_v7_turbo_fp8_variant();
        local_d.config_flags |= (pf_fp8_built << kimi::kStartupConfigTurboPrefillFp8Shift) &
                                kimi::kStartupConfigTurboPrefillFp8Mask;
        if (kimi_v7::kda_wy_v7_turbo_fp16_variant() != 0u) {
            local_d.config_flags |= kimi::kStartupConfigTurboKdaFp16;
        }
#endif
        if (ctx_v6_mla_tc_compiled() != 0u
#if defined(KIMI_TURBO_MLA_TC) && KIMI_TURBO_MLA_TC
            || true
#endif
        ) {
            local_d.config_flags |= kimi::kStartupConfigTurboMlaTc;
        }
        if (ctx_v6_dsa_tc_compiled() != 0u
#if defined(KIMI_TURBO_DSA_TC) && KIMI_TURBO_DSA_TC
            || true
#endif
        ) {
            local_d.config_flags |= kimi::kStartupConfigTurboDsaTc;
        }
#if KIMI_TURBO_FC1_BTAB
        local_d.config_flags |= kimi::kStartupConfigTurboFc1Btab;
#endif
        const kimi::MoeDecodeWhtTable& wht = eng->moe_dec_wht;
        const uint32_t nl = std::min<uint32_t>(eng->num_layers, KIMI_NUM_LAYERS);
        for (uint32_t l = 0u; l < nl; l++) {
            const kimi::MoeDecodeWht* w = wht.get(l);
            if (!w) continue;
            if (w->sign_in_mask) local_d.moe_wht_in_layers[l >> 5u] |= 1u << (l & 31u);
            if (w->sign_out_mask) local_d.moe_wht_out_layers[l >> 5u] |= 1u << (l & 31u);
        }
        kimi::startup_digest_set_profile(local_d, eng->profile.get());
        fill_digest_dspark_prior();
    }

    // Margin-IRLS warm prior as compiled into the linked estimator (dspark_margin_irls.cpp reports the values it seeds
    // every estimator with, so a separately built library cannot advertise one prior and run another).
    void fill_digest_dspark_prior() {
        DSparkEstimatorBuildPrior prior{};
        dspark_acceptance_estimator_build_prior(&prior);
        static_assert(DSPARK_IRLS_NUM_BINS == kimi::kStartupDigestPriorBins, "one digest word per warm-prior intercept");
        local_d.dspark_warm_margin_slope_bits = kimi::startup_digest_float_bits(prior.margin_slope);
        for (uint32_t k = 0u; k < DSPARK_IRLS_NUM_BINS; k++) {
            local_d.dspark_warm_margin_intercept_bits[k] = kimi::startup_digest_float_bits(prior.margin_intercepts[k]);
        }
        local_d.dspark_irls_refit_interval      = prior.refit_interval;
        local_d.dspark_irls_warm_counts_bits    = kimi::startup_digest_float_bits(prior.warm_counts);
        local_d.dspark_irls_warm_curvature_bits = kimi::startup_digest_float_bits(prior.warm_curvature);
        local_d.dspark_irls_variant =
            kimi::startup_digest_irls_variant(prior.first_refit, prior.short_prior, eng->turbo != nullptr);
        local_short_prior.magic               = kimi::KIMI_SHORT_PRIOR_DIGEST_MAGIC;
        local_short_prior.short_prompt_tokens = prior.short_prompt_tokens;
        local_short_prior.slope_bits          = kimi::startup_digest_float_bits(prior.short_margin_slope);
        for (uint32_t k = 0u; k < DSPARK_IRLS_NUM_BINS; k++) {
            local_short_prior.intercept_bits[k] = kimi::startup_digest_float_bits(prior.short_margin_intercepts[k]);
        }
        local_short_prior.reserved_zero = 0u;
    }

    KimiFastStatus exchange_startup_digest() {
        if (!eng->has_ctrl) return KIMI_FAST_OK;
#if KIMI_PREFILL_DSA_THRESH
        KimiFastStatus st = kimi::exchange_dispatch_digest(local_d, kimi::compiled_dispatch_record,
            [&](const char* name, const auto& record, auto diff) { return exchange_startup_record(name, record, diff); });
#else
        KimiFastStatus st = exchange_startup_record("digest", local_d, kimi::startup_digest_print_diff);
#endif
#if KIMI_TURBO_DECODE_DYNK
        if (st == KIMI_FAST_OK && eng->turbo) {
            using namespace kimi::decode_dynk;
            // A startup record after the digest (switch_flags is full): reject mixed tuning sweeps before
            // consuming committed history locally.
            constexpr unsigned header = 5;
#if KIMI_POLICY_FILE
            // The values in force (the policy file's, else the compiled ones); the policy record follows anyway.
            const Tuning& t = kimi::decode_dynk::tuning();
            uint32_t tuning[header + kLevels + std::size(kBreaks)] = {
                t.initial_level, uint32_t(t.initial_ema), kScale, uint32_t(tuned_weight()), uint32_t(t.hysteresis)};
            for (unsigned i = 0; i < kLevels; ++i) tuning[header + i] = percent(i);
            std::copy(std::begin(t.breaks), std::end(t.breaks), tuning + header + kLevels);
#else
            uint32_t tuning[header + kLevels + std::size(kBreaks)] = {
                kInitialLevel, kInitialEma, kScale, uint32_t(ema_weight()), kHysteresis};
            for (unsigned i = 0; i < kLevels; ++i) tuning[header + i] = percent(i);
            std::copy(std::begin(kBreaks), std::end(kBreaks), tuning + header + kLevels);
#endif
            st = exchange_startup_record("dynamic K policy", tuning, [](FILE* f, const char* prefix,
                                                                        const auto&, const auto&) {
                std::fprintf(f, "%s dynamic K policy parameters differ\n", prefix);
            });
        }
#endif
#if KIMI_TURBO_EDV_SPECIAL_GUARD || KIMI_TURBO_CONTROL_VETO
        if (st == KIMI_FAST_OK && (local_d.switch_flags & kimi::kStartupSwitchEdvSpecial)) {
            // Confirm membership exactly before serving, even for ID lists with the same cache hash.
            uint32_t bitmap[1 + (KIMI_VOCAB + 31u) / 32u]{eng->control_policy()};
            for (uint32_t id : eng->edv_special_ids) bitmap[1 + id / 32u] |= 1u << (id % 32u);
            st = exchange_startup_record("EDV control tokens", bitmap,
                [](FILE* f, const char* prefix, const auto& local, const auto& root) {
                    for (size_t i = 0; i < std::size(local); ++i) {
                        if (local[i] != root[i]) {
                            std::fprintf(f, "%s turbo control record word %zu (policy at 0): local=%08x root=%08x\n",
                                         prefix, i, local[i], root[i]);
                            break;
                        }
                    }
                });
        }
#endif
        // The digest just agreed on dspark_irls_variant, so either every rank sends the short prior or none does.
        if (st == KIMI_FAST_OK && (local_d.dspark_irls_variant & kimi::kStartupIrlsShortPrior) != 0u) {
            st = exchange_startup_record("short-prompt prior", local_short_prior,
                                         kimi::startup_short_prior_print_diff);
        }
#if KIMI_TREE_D2_SIBLING
        if (st == KIMI_FAST_OK) {
            st = exchange_startup_record("depth-2 sibling policy", lib_d2_policy,
                [](FILE* f, const char* prefix, const auto& local, const auto& root) {
                    std::fprintf(f, "%s switch/p1/p2_lo/p2_hi bits %u/%08x/%08x/%08x vs %u/%08x/%08x/%08x\n",
                                 prefix, local[0], local[1], local[2], local[3], root[0], root[1], root[2], root[3]);
                });
        }
#endif
#if KIMI_TREE_DEEP_CHAIN
        if (st == KIMI_FAST_OK) {
            using kimi::startup_digest_float_bits;
            struct DeepConfig { uint32_t words[7]; };
            float prior[4];
            kimi::dspark::deep_build_prior(prior);
            const DeepConfig local{{deep_B, eng->deep_depth, startup_digest_float_bits(eng->deep_survival),
                startup_digest_float_bits(prior[0]), startup_digest_float_bits(prior[1]),
                startup_digest_float_bits(prior[2]), startup_digest_float_bits(prior[3])}};
            st = exchange_startup_record("deep chain", local, [](FILE* f, const char* prefix,
                                         const DeepConfig& a, const DeepConfig& b) {
                for (unsigned i = 0; i < 7; ++i) if (a.words[i] != b.words[i])
                    std::fprintf(f, "%s deep chain word %u local=%x root=%x\n", prefix, i, a.words[i], b.words[i]);
            });
        }
#endif
        // The KIMIPL01 policy record (kimi_policy.h), seventh of the post-digest records (startup_digest.h lists the
        // order), follows exactly when the digest just agreed carries the policy-file revision (sched_policy_version.h).
        // An engine whose KIMI_POLICY_FILE differs from the linked scheduler's refuses here rather than skip or send it.
        if (st == KIMI_FAST_OK && kimi::startup_policy_record_follows(local_d) != (KIMI_POLICY_FILE != 0)) {
            std::fprintf(stderr, "[kimi_fast r%u] KIMI_POLICY_FILE=%d engine linked with a scheduler whose decision-policy "
                         "version 0x%08x says otherwise\n", cfg->rank, int(KIMI_POLICY_FILE), local_d.sched_policy_version);
            st = KIMI_FAST_ERR_INVALID_ARG;
        }
#if KIMI_POLICY_FILE
        if (st == KIMI_FAST_OK) {
            const kimi::policy::PolicyRecord record = kimi::policy::make_record(kimi::policy::active().params);
            st = exchange_startup_record("policy", record, [](FILE* f, const char* prefix,
                                                              const kimi::policy::PolicyRecord& a,
                                                              const kimi::policy::PolicyRecord& b) {
                kimi::policy::print_diff(f, prefix, a, b);
            });
        }
#endif
        if (st == KIMI_FAST_OK && eng->glp) {
            const auto& v = eng->glp->host;
            uint8_t digest[64];
            std::memcpy(digest, v.stack_sha256, 32);
            std::memcpy(digest + 32, v.content_sha256, 32);
            st = exchange_startup_record("GLP", digest, [](FILE* f, const char* prefix, const auto&, const auto&) {
                std::fprintf(f, "%s GLP direction content or effective parameters differ\n", prefix);
            });
        }
        if (st != KIMI_FAST_OK) delete eng;
        return st;
    }

    // Rank 0 sends `local`; every follower compares it byte for byte with its own and acks; any mismatch fails all.
    template <typename Record, typename PrintDiff>
    KimiFastStatus exchange_startup_record(const char* what, const Record& local, PrintDiff print_diff) {
        if (cfg->rank == 0u) {
            if (kimi_comm_v5_bcast_ctrl(eng->comm, &local, sizeof(local)) == 0 ||
                kimi_comm_v5_ctrl_ack(eng->comm, 0u) == 0) {
                std::fprintf(stderr, "[kimi_fast r0] Startup config %s rejected by follower rank! "
                             "(the rejecting rank logs the differing fields)\n", what);
                return KIMI_FAST_ERR_INVALID_ARG;
            }
            return KIMI_FAST_OK;
        }
        Record r0{};
        const bool received = kimi_comm_v5_recv_ctrl(eng->comm, &r0, sizeof(r0)) != 0;
        const bool ok = received && kimi::startup_records_match(local, r0);
        kimi_comm_v5_ctrl_ack(eng->comm, ok ? 0u : 1u);
        if (!ok) {
            if (!received) {
                std::fprintf(stderr, "[kimi_fast r%u] Startup config %s not received from rank 0\n", cfg->rank, what);
            } else {
                char prefix[32];
                std::snprintf(prefix, sizeof(prefix), "[kimi_fast r%u]", cfg->rank);
                std::fprintf(stderr, "%s Startup config %s MISMATCH vs rank 0, differing fields:\n", prefix, what);
                print_diff(stderr, prefix, local, r0);
            }
            return KIMI_FAST_ERR_INVALID_ARG;
        }
        return KIMI_FAST_OK;
    }

#if KIMI_P18_SHARED && defined(KIMI_HAS_PREFILL_V7)
#ifndef KIMI_P18_SHARED_CAP
#define KIMI_P18_SHARED_CAP KIMI_NUM_LAYERS
#endif
    static_assert(KIMI_P18_SHARED_CAP >= 0 && KIMI_P18_SHARED_CAP <= KIMI_NUM_LAYERS);
    // Last tier only. Keep the agreed order of MoE indices. Truncating a copy
    // limits both the gather and the pointer bindings to complete TP6 layers.
    KimiFastStatus build_partial_shared(const kimi_prefill_v7::PrefillReplicaLayout& plan,
                                        uint32_t rk, uint64_t& payload, uint32_t& elected) {
        auto partial = plan;
        partial.router_prefix = 0u;
        // Keep both temporary CUDA gather buffers outside the retained budget
        // as well as respecting the original future allocations and 2 GiB floor.
        constexpr uint64_t blob = kimi_prefill_v7::REP_SH_BLOB_BYTES;
        constexpr uint64_t page = KIMI_HUGEPAGE_ALIGN;
        const auto rounded = [](uint64_t n) { return (n + page - 1u) & ~(page - 1u); };
        const uint64_t stage = rounded(blob) + rounded(rk * blob);
        partial.max_retained = plan.max_retained > stage ? plan.max_retained - stage : 0u;
        uint8_t local[KIMI_NUM_LAYERS]{}, agreed[KIMI_NUM_LAYERS]{};
        const uint32_t limit = std::min(plan.count, uint32_t(KIMI_P18_SHARED_CAP));
        for (uint32_t n = 1u; n <= limit; ++n) {
            partial.count = n;
            local[n-1u] = partial.fits_retained(partial.peer_bytes(rk, false));
        }
        if (!kimi_comm_v5_ctrl_allreduce_and_bytes(eng->comm, local, agreed, sizeof(local)))
            return KIMI_FAST_ERR_RDMA;
        elected = 0u;
        while (elected < limit && agreed[elected]) ++elected;
        partial.count = elected;
        payload = partial.peer_bytes(rk, false);
        if (!elected) return KIMI_FAST_OK;
        return kimi_prefill_v7::build_prefill_replicas(eng->comm, &eng->comm_mem, eng->layers.data(),
                                                       partial, false, eng->stream_main, eng->pf_replicas);
    }
#endif

#if KIMI_C18_ARENA
    uint64_t c18_arena_due(uint64_t due) {
        auto& arena = eng->batch_arena;
        if (!KIMI_WIDE_DECODE_FAST || !eng->sched || arena.initialized || arena.moe_sc_ready ||
            arena.borrowed || arena.dev_ptr || eng->ctx_pools.size() != KIMI_NUM_MLA_LAYERS) return due;
        const auto pages = std::max<uint32_t>(64u, std::max<uint32_t>(eng->max_seq_pages,
            (eng->max_context_tokens + SCHED_PAGE_TOKENS - 1u) >> SCHED_PAGE_SHIFT));
        const auto base = arena.storage_bytes(cfg->world_size, uint32_t(eng->ctx_pools.size()), pages, 0, 0, 0);
        const auto plan = kimi::c18::ArenaPlan::make(due, base, sizeof(kimi::BatchHostStaging), c18_transport,
                                                     kimi_v5::MoePrefillScratch::total_bytes());
        arena.c18_limit = plan.limit;
#if KIMI_AST_CREDIT_CHECK
        std::fprintf(stderr, "[c18-plan r%u] base=%zu host=%zu transport=%llu credit=%llu limit=%zu\n",
                     unsigned(cfg->rank), base, sizeof(kimi::BatchHostStaging), (unsigned long long)c18_transport,
                     (unsigned long long)plan.credit, arena.c18_limit);
#endif
        return due - plan.credit;
    }
#endif

    // 4a. Prefill-only replicated shared K2 + router shards, after the digest proved identical builds. Tier 0
    //     replicates shared K2 and the router, tier 1 shared K2 only. A tier is used only when every rank has
    //     the RAM for it (lockstep AND); otherwise all ranks keep the zero-RAM shared direct-row schedule.
    KimiFastStatus init_prefill_replicas() {
#ifdef KIMI_HAS_PREFILL_V7
        eng->pf_replicas.free();
        if (!eng->use_prefill_v7 || !eng->rdma_enabled || !eng->has_ctrl || !eng->tp6_sharded_moe_dense ||
            cfg->world_size != 6u || eng->comm_mem.loopback_mode != 0u) {
            return KIMI_FAST_OK;
        }
        const uint32_t rk = eng->comm_mem.ranks;
        kimi_prefill_v7::PrefillReplicaLayout layout;
        const KimiFastStatus layout_rc = kimi_prefill_v7::agree_prefill_replica_layout(
            eng->comm, eng->layers.data(), eng->num_layers, layout);
        if (layout_rc != KIMI_FAST_OK) {
            delete eng;
            return layout_rc;
        }
        uint64_t need[2] = {layout.peer_bytes(rk, true), layout.peer_bytes(rk, false)};
#if KIMI_AST_STAGE_CREDIT
        // The global RAM plan still charges the entire head. This is only
        // the additional memory yet to be allocated after MemAvailable.
        const uint64_t packed = kimi::dspark::resident_head_bytes(eng->dspark_ctx,eng->vocab_count);
        const uint64_t lazy_before = ram_plan_lazy;
        uint64_t vote_lazy = ram_plan_ok ? kimi::dspark::remaining_at_vote(lazy_before,planned_head,packed) : lazy_before;
#if KIMI_C18_CREDIT
        // Local budget only. The existing unanimous fit vote and retained-page
        // recheck still choose the standard wire layout on every rank.
        const uint64_t due = c18.outstanding(*eng, ram_plan_ok, enable_turbo != 0u, vote_lazy);
#if KIMI_AST_CREDIT_CHECK
        std::fprintf(stderr, "[c18 r%u] before=%llu legacy=%llu wide=%llu credit=%llu due=%llu\n",
                     unsigned(cfg->rank), (unsigned long long)vote_lazy, (unsigned long long)c18.legacy,
                     (unsigned long long)c18.wide, (unsigned long long)(vote_lazy - due), (unsigned long long)due);
#endif
#if KIMI_C18_ARENA
        vote_lazy = due < vote_lazy ? c18_arena_due(due) : due;
#else
        vote_lazy = due;
#endif
#endif
#else
        const uint64_t vote_lazy = ram_plan_lazy;
#endif
        uint64_t avail = 0;
        const cudaError_t headroom_rc = kimi::host_mem_available_bytes(avail);
        constexpr uint64_t margin = 2ull << 30;
#if KIMI_AST_STAGE_CREDIT && KIMI_AST_CREDIT_CHECK
        std::fprintf(stderr,
            "[ast-credit r%u] vocab=%u reserved=%llu packed=%llu original=%llu remaining=%llu available=%llu "
            "full=%llu shared=%llu total=%llu ceiling=%llu floor=%llu\n",
            unsigned(cfg->rank),unsigned(eng->vocab_count),(unsigned long long)planned_head,
            (unsigned long long)packed,(unsigned long long)lazy_before,(unsigned long long)vote_lazy,
            (unsigned long long)avail,(unsigned long long)need[0],(unsigned long long)need[1],
            (unsigned long long)eng->ram_plan.total(),(unsigned long long)eng->ram_plan.ceiling,
            (unsigned long long)margin);
#endif
#if KIMI_AST_PAGE_VOTE
        layout.max_retained=ram_plan_ok && headroom_rc==cudaSuccess ?
            layout.remaining(eng->ram_plan.ceiling,eng->ram_plan.total(),avail,vote_lazy,margin):0ull;
#endif
        // Vote on query success alongside both tiers so every rank sees a query fault.
        uint8_t fits[3] = {0u, 0u, uint8_t(headroom_rc == cudaSuccess)};
        uint8_t all_fit[3] = {};
#if KIMI_AST_ROUTER_PREFIX
#if KIMI_PREFILL_DOWN_OWNER_ROWS
#error "Prefix and owner-Down are separate replica layouts"
#endif
#ifndef KIMI_AST_ROUTER_CAP
#define KIMI_AST_ROUTER_CAP KIMI_NUM_LAYERS
#endif
        static_assert(KIMI_AST_ROUTER_PREFIX==1);
        static_assert(KIMI_AST_ROUTER_CAP >= 0 && KIMI_AST_ROUTER_CAP <= KIMI_NUM_LAYERS);
        // Bit 0 keeps the existing query result. Bit 1 requires unanimous support.
        const bool allow_prefix = !eng->turbo || KIMI_P18_ROUTER;
        if (fits[2] && allow_prefix) fits[2] |= 2u;
#if KIMI_P18_SHARED
        if (fits[2] && eng->turbo) fits[2] |= 4u;
#if KIMI_MC18
        // Bit 3 is an opt-in to a local storage change. Older ranks send
        // zero here. Cache identity already includes the actual bound layers.
        auto split = layout;
        split.split = true;
        constexpr uint64_t blob = kimi_prefill_v7::REP_SH_BLOB_BYTES + kimi_prefill_v7::REP_RT_BLOB_BYTES;
        constexpr uint64_t page = KIMI_HUGEPAGE_ALIGN;
        const auto rounded = [](uint64_t n) { return (n + page - 1u) & ~(page - 1u); };
        const uint64_t stage = rounded(blob) + rounded(rk * blob);
        split.max_retained = layout.max_retained > stage ? layout.max_retained - stage : 0u;
        const uint64_t cold = split.split_bytes(rk);
        if (eng->turbo && fits[2] && layout.count > layout.first_layers &&
            layout.count <= uint32_t(KIMI_AST_ROUTER_CAP) && layout.count <= uint32_t(KIMI_P18_SHARED_CAP) &&
            need[0] > cold && split.fits_retained(need[0] - cold) &&
            kimi::gb10_carveout_align(cold) <= kimi::gb10_carveout_remaining_bytes()) fits[2] |= 8u;
#endif
#endif
#endif
        for (int t = 0; t < 2; t++) {
#if KIMI_AST_PAGE_VOTE
            fits[t] = layout.fits_retained(need[t]) ? 1u : 0u;
#else
            fits[t] = (need[t] > 0ull && ram_plan_ok && eng->ram_plan.total() + need[t] <= eng->ram_plan.ceiling &&
                       avail >= need[t] + vote_lazy + margin) ? 1u : 0u;
#endif
        }
#if KIMI_P18_SHARED
        // An optional qualification cap can only reduce the feasible set.
        if (eng->turbo && layout.count > uint32_t(KIMI_P18_SHARED_CAP)) fits[0] = fits[1] = 0u;
#endif
#if KIMI_PREFILL_DOWN_OWNER_ROWS
        layout.down = true;
        layout.weights_v7 = eng->weights_v7_repacked;
        const uint64_t down_need = layout.peer_bytes(rk, true);
        const bool down_fits = !eng->turbo && eng->ram_plan.total() + down_need <= eng->ram_plan.ceiling &&
                               avail >= down_need + vote_lazy + margin;
        fits[0] = kimi_prefill_v7::owner_down::router_vote(fits[0], down_fits);
#endif
        if (kimi_comm_v5_ctrl_allreduce_and_bytes(eng->comm, fits, all_fit, sizeof(fits)) == 0) {
            delete eng;
            return KIMI_FAST_ERR_RDMA;
        }
        if (!(all_fit[2] & 1u)) {
            delete eng;
            return KIMI_FAST_ERR_CUDA;
        }
#if KIMI_PREFILL_DOWN_OWNER_ROWS
        if (all_fit[0] & kimi_prefill_v7::owner_down::tier_bit) {
            const auto rc = kimi_prefill_v7::build_prefill_replicas(
                eng->comm, &eng->comm_mem, eng->layers.data(), layout, true, eng->stream_main, eng->pf_replicas);
            if (rc != KIMI_FAST_OK && rc != KIMI_FAST_ERR_OOM) {
                delete eng;
                return rc;
            }
        }
        layout.down = false;
        if (cfg->rank == 0u) {
            std::fprintf(stderr, "[prefill] owner Down enabled=%d extra=%.3f GiB/rank\n", int(eng->pf_replicas.down),
                         eng->pf_replicas.down ? double(down_need - need[0]) / double(1ull << 30) : 0.0);
        }
#endif
#if KIMI_AST_ROUTER_PREFIX
#if KIMI_MC18
        if (all_fit[2] & 8u) {
            const auto rc = kimi_prefill_v7::build_prefill_replicas(eng->comm, &eng->comm_mem, eng->layers.data(),
                split, true, eng->stream_main, eng->pf_replicas);
            if (rc != KIMI_FAST_OK && rc != KIMI_FAST_ERR_OOM) {
                delete eng;
                return rc;
            }
            if (rc == KIMI_FAST_OK) all_fit[0] = all_fit[1] = 1u;
            std::fprintf(stderr, "[mc18 r%u] rc=%d outside=%llu host=%llu limit=%llu\n", unsigned(cfg->rank),
                int(rc), (unsigned long long)eng->pf_replicas.display.alloc_bytes,
                (unsigned long long)eng->pf_replicas.buf.alloc_bytes, (unsigned long long)split.max_retained);
        }
#endif
        const unsigned full_fits = all_fit[0];
        if (!eng->pf_replicas.shared && (all_fit[2] & 2u) && all_fit[1]) {
            // Fixed-size bitwise AND over feasible prefix lengths. Preserve both RAM limits.
            uint8_t local[KIMI_NUM_LAYERS] = {}, agreed[KIMI_NUM_LAYERS] = {};
            for (uint32_t n = 1u; n <= layout.count && n <= uint32_t(KIMI_AST_ROUTER_CAP); ++n) {
                const uint64_t bytes = need[1] + uint64_t(n) * (rk - 1u) * kimi_prefill_v7::REP_RT_BLOB_BYTES;
#if KIMI_AST_PAGE_VOTE
                local[n-1u] = layout.fits_retained(bytes) ? 1u : 0u;
#else
                local[n-1u] = ram_plan_ok && eng->ram_plan.total() + bytes <= eng->ram_plan.ceiling &&
                              avail >= bytes + vote_lazy + margin;
#endif
            }
            if (!kimi_comm_v5_ctrl_allreduce_and_bytes(eng->comm, local, agreed, sizeof(local))) {
                delete eng;
                return KIMI_FAST_ERR_RDMA;
            }
            layout.router_prefix = 0;
            while (layout.router_prefix < layout.count && agreed[layout.router_prefix]) ++layout.router_prefix;
            all_fit[0] = layout.router_prefix != 0u;
            // Keep the post-vote allocation and accounting on exactly the same geometry.
            if(all_fit[0])need[0] = layout.peer_bytes(rk,true);
        }
#endif
        for (int t = 0; t < 2 && !eng->pf_replicas.shared; t++) {
            if (all_fit[t] == 0u) continue;
            const KimiFastStatus rc = kimi_prefill_v7::build_prefill_replicas(
                eng->comm, &eng->comm_mem, eng->layers.data(), layout, t == 0, eng->stream_main,
                eng->pf_replicas);
            if (rc != KIMI_FAST_OK && rc != KIMI_FAST_ERR_OOM) {
                std::fprintf(stderr, "[kimi_fast r%u] prefill replica gather failed (rc=%d)\n", cfg->rank, int(rc));
                delete eng;
                return rc;
            }
        }
#if KIMI_P18_SHARED
        if (all_fit[2] & 4u) {
            uint32_t elected = all_fit[1] ? layout.count : 0u;
            if (!all_fit[1] && !eng->pf_replicas.shared) {
                const auto rc = build_partial_shared(layout, rk, need[1], elected);
                if (rc != KIMI_FAST_OK && rc != KIMI_FAST_ERR_OOM) {
                    delete eng;
                    return rc;
                }
            }
            uint32_t actual = 0u;
            for (uint32_t i = 0; i < layout.count; ++i) {
                const auto& R = eng->pf_replicas.layers[layout.indices[i]];
                uint32_t complete = 0u;
                for (uint32_t r = 0; r < rk; ++r) complete += R.shared_k2[r] != nullptr;
                actual += complete == rk;
            }
            std::fprintf(stderr, "[p18-shared r%u] full=%u elected=%u count=%u actual=%u limit=%llu alloc=%llu\n",
                         unsigned(cfg->rank), unsigned(all_fit[1]), elected, layout.count, actual,
                         (unsigned long long)layout.max_retained, (unsigned long long)eng->pf_replicas.buf.alloc_bytes);
            if (cfg->rank == 0u && actual && actual < layout.count)
                std::fprintf(stderr, "[kimi_fast r0] partial prefill replicas: shared_k2_layers=%u/%u router=0 "
                             "(+%.2f GiB/rank; MemAvailable %.2f GiB)\n", actual, layout.count,
                             double(need[1]) / double(1ull << 30), double(avail) / double(1ull << 30));
        }
#endif
        eng->ram_plan.set(Charge::replicas, eng->pf_replicas.buf.alloc_bytes);
#if KIMI_AST_ROUTER_PREFIX
        if (allow_prefix) {
            unsigned actual=0;
            for(unsigned i=0;i<layout.count;i++){
                const auto& R=eng->pf_replicas.layers[layout.indices[i]];
                unsigned complete=0;
                for(uint32_t r=0;r<rk;r++)
                    complete+=R.router_w[r] && R.router_bias[r] && R.router_cnt[r]!=0;
                actual+=complete==rk;
            }
            std::fprintf(stderr,
                "[ast-prefix r%u] agreed=%u full=%u shared=%u elected=%u count=%u actual=%u payload=%llu alloc=%llu\n",
                unsigned(cfg->rank),unsigned((all_fit[2]&2u)!=0u),full_fits,unsigned(all_fit[1]),
                all_fit[0]?unsigned(std::min(layout.router_prefix,layout.count)):0u,unsigned(layout.count),actual,
                (unsigned long long)(!eng->pf_replicas.shared?0ull:need[eng->pf_replicas.router?0:1]),
                (unsigned long long)eng->pf_replicas.buf.alloc_bytes);
        }
#endif
#if KIMI_AST_ROUTER_PREFIX
        all_fit[0] = uint8_t(full_fits);  // preserve historical printed fit, not the experimental cap
#endif
        if (cfg->rank == 0u) {
#if KIMI_AST_ROUTER_PREFIX
#if KIMI_P18_SHARED
            if (eng->pf_replicas.shared && !all_fit[1]) return KIMI_FAST_OK;  // partial tier logged above
#endif
            if (eng->pf_replicas.router && layout.router_prefix<layout.count) {
                std::fprintf(stderr,"[kimi_fast r0] partial prefill replicas: shared_k2=1 router_layers=%u/%u "
                    "(+%.2f GiB/rank; MemAvailable %.2f GiB; fit all/shared=%u/%u)\n",
                    layout.router_prefix,layout.count,double(need[0])/double(1ull<<30),
                    double(avail)/double(1ull<<30),full_fits,unsigned(all_fit[1]));
                return KIMI_FAST_OK;
            }
#endif
            const int t = eng->pf_replicas.router ? 0 : 1;
            std::fprintf(stderr, "[kimi_fast r0] prefill replicas: shared_k2=%d router=%d (+%.2f GiB/rank; "
                         "MemAvailable %.2f GiB; fit all/shared=%u/%u)\n",
                         int(eng->pf_replicas.shared), int(eng->pf_replicas.router),
                         eng->pf_replicas.shared ? double(need[t]) / double(1ull << 30) : 0.0,
                         double(avail) / double(1ull << 30), unsigned(all_fit[0]), unsigned(all_fit[1]));
        }
#endif
        return KIMI_FAST_OK;
    }

    KimiFastStatus open_nvme_cache() {
        // 4b. Opt-in L2 NVMe Prefix-Tree Block Cache (zero dirs created and zero overhead unless env var is set)
        if (nvme_dir_set && eng->sched != nullptr) {
            // Canonical KIMIV807 fingerprint input (masks and their rationale: startup_digest_fingerprint_input).
            // Full unmasked local_d is checked across ranks under KIMI_V8_DIGEST_MAGIC ("KIMIV819" or its GLP variants).
            kimi::StartupDigestCacheKey key{};
#if KIMI_TURBO_EDV_SPECIAL_GUARD || KIMI_TURBO_CONTROL_VETO
            key.control_policy = eng->control_policy();
            if (local_d.switch_flags & kimi::kStartupSwitchEdvSpecial)
                key.edv_special_hash = kimi::edv_special_hash(eng->edv_special_ids);
#endif
            key.kv_pool_tokens = cache_pool_tokens;
            key.spec_budget_B  = cache_budget;
            key.spec_depth_D   = cache_depth;
            key.max_decode_m   = KIMI_MAX_DECODE_M;
            key.kda_slab_slots = (eng->opt_kda_slots == 0u && eng->num_layers >= 64u && eng->sched != nullptr)
                                     ? std::max<uint32_t>(eng->max_concurrency + 6u, 22u) : 0u;
            const kimi::StartupDigest fp_d = kimi::startup_digest_fingerprint_input(local_d, key);
            uint64_t fp = uint64_t(nvme_cache_crc32c(&fp_d, kimi::startup_digest_fingerprint_bytes(local_d), 0x517CC1B7u)) << 32;
            fp ^= uint64_t(nvme_cache_crc32c(
                cfg->pack_path, std::strlen(cfg->pack_path),
                cfg->rank ^ (eng->sharded_kv ? 0x9E37u : 0u)));
#if KIMI_P18_SHARED && defined(KIMI_HAS_PREFILL_V7)
            // Startup agreed the feature before the memory vote. Isolate disk
            // checkpoints by the actual bound layers too, including OOM fallback.
            if (local_d.pf_v7_chunk_m & kimi::kStartupSharedPrefix) {
                uint8_t geometry[KIMI_NUM_LAYERS]{};
                for (uint32_t l = 0; l < KIMI_NUM_LAYERS; ++l) {
                    const auto& R = eng->pf_replicas.layers[l];
                    geometry[l] = (R.shared_k2[0] ? 1u : 0u) | (R.router_w[0] ? 2u : 0u);
                }
                fp ^= uint64_t(nvme_cache_crc32c(geometry, sizeof(geometry), 0x50313853u));
            }
#endif
            eng->nvme_env_fingerprint = fp;
            NvmeCacheConfig ncfg{};
            std::string glp_dir;
            ncfg.cache_dir = nvme_dir_env;
            if (eng->glp) {
                glp_dir = kimi_glp::cache_directory(nvme_dir_env, bool(eng->turbo), eng->glp->host,
                                                     kimi::pack_v6_manifest_hash(eng->pack_v6_handle));
                ncfg.cache_dir = glp_dir.c_str();
            }
            ncfg.env_fingerprint   = fp;
            ncfg.max_disk_bytes    = kimi::engine_env_u64("KIMI_FAST_NVME_CACHE_MAX_GIB", 200ull) << 30;
            ncfg.min_free_bytes    = kimi::engine_env_u64("KIMI_FAST_NVME_MIN_FREE_GIB", 150ull) << 30;
            ncfg.ttl_seconds       = kimi::engine_env_u64("KIMI_FAST_NVME_TTL_HOURS", 72ull) * 3600ull;
            ncfg.hard_max_age_secs = kimi::engine_env_u64("KIMI_FAST_NVME_MAX_AGE_DAYS", 30ull) * 86400ull;
            ncfg.min_prompt_tokens = eng->nvme_min_prompt_toks;
            eng->nvme_cache = nvme_cache_open(&ncfg);
            eng->ram_plan.set(Charge::nvme_cache_host, nvme_cache_reserved_bytes(eng->nvme_cache));
            if (!eng->nvme_cache) {
                std::fprintf(stderr, "[kimi_fast r%u] WARNING: failed to open L2 NVMe cache at '%s'; disabling across cluster\n",
                             cfg->rank, nvme_dir_env);
            }
            uint8_t local_open = eng->nvme_cache ? 1u : 0u;
#if KIMI_PREFILL_NEAR_TAIL_CKPT
            if (local_open) {
                SchedPhysicalPlan plan{};
                sched_v7_get_physical_plan(eng->sched, &plan);
                try {
                    eng->ram_plan.resize(Charge::nvme_pages, eng->nvme_spill_pages, eng->max_seq_pages);
                    eng->resize_nvme_staging(plan);
                } catch (const std::bad_alloc&) {
                    local_open = 0u;
                }
            }
#endif
            uint8_t all_open   = local_open;
            if (eng->has_ctrl && kimi_comm_v5_ctrl_allreduce_and_bytes(eng->comm, &local_open, &all_open, 1u) == 0) {
                delete eng;
                return KIMI_FAST_ERR_RDMA;
            }
            if (!all_open && eng->nvme_cache) {
                std::fprintf(stderr, "[kimi_fast r%u] WARNING: peer rank failed to open L2 NVMe cache; disabling in lockstep\n",
                             cfg->rank);
                nvme_cache_close(eng->nvme_cache);
                eng->nvme_cache = nullptr;
                eng->ram_plan.set(Charge::nvme_cache_host, 0);
            }
        }
        return KIMI_FAST_OK;
    }

    // pack_v6 DSpark tensors the engine no longer reads (pack_v6_release_dspark_slabs releases their slabs).
    std::vector<const void*> dspark_dropped;

    // TP6-sharded fc: each rank reads only its fc rows, so the head (this rank's w_fc / s_fc rows, both norms, the
    // confidence and Markov heads) moves into one compact cudaMalloc arena and the original head storage is
    // returned: the safetensors head arena, or every pack_v6 SEC_DSPARK slab holding only head tensors (the slab
    // shared with the layers follows in release_dspark_mxfp8_layers). Byte-identical copies, so drafts are
    // unchanged. Best effort: if the arena cannot be allocated the full head stays in place.
    KimiFastStatus compact_dspark_head() {
        auto& d = eng->dspark;
        const void* old[] = {d.w_fc, d.s_fc, d.hidden_norm, d.final_norm, d.conf_w, d.conf_b, d.markov_w1, d.markov_w2};
        const uint32_t row0 = kimi::dspark_fc_tp6_offset(cfg->rank), rows = kimi::dspark_fc_tp6_count(cfg->rank);
        if (!d.compact_head(row0, rows)) {
#if KIMI_DSPARK_FC_W6A8
            // The W6 w_fc is part of the draft arithmetic: a rank must not fall back to the MXFP8 rows alone.
            std::fprintf(stderr, "[kimi_fast r%u] DSpark head compaction to W6 w_fc failed\n", cfg->rank);
            return KIMI_FAST_ERR_CUDA;
#else
            std::fprintf(stderr, "[kimi_fast r%u] DSpark head compaction skipped (allocation or copy failed); the "
                         "full w_fc stays in place\n", cfg->rank);
            return KIMI_FAST_OK;
#endif
        }
        uint64_t released = 0ull;
        if (d.buf.ptr) {
            released = d.buf.alloc_bytes;
            if (!d.buf.free()) {
                std::fprintf(stderr, "[kimi_fast r%u] freeing the DSpark head arena failed\n", cfg->rank);
                return KIMI_FAST_ERR_CUDA;
            }
        } else if (eng->pack_v6_handle) {
            dspark_dropped.insert(dspark_dropped.end(), std::begin(old), std::end(old));
            if (!kimi::pack_v6_release_dspark_slabs(eng->pack_v6_handle, dspark_dropped, &released)) {
                std::fprintf(stderr, "[kimi_fast r%u] releasing the DSpark head slabs failed\n", cfg->rank);
                return KIMI_FAST_ERR_CUDA;
            }
        }
        std::fprintf(stderr, "[kimi_fast r%u] DSpark head compacted (w_fc TP6 rows [%u, %u), 0-ULP): %.1f MiB arena, "
                     "%.1f MiB released\n", cfg->rank, row0, row0 + rows, double(d.head_dev_bytes) / 1048576.0,
                     double(released) / 1048576.0);
        return KIMI_FAST_OK;
    }

    // The DSpark context holds W6 copies of its layer weights and norms (draft_w6a8_layers): return the MXFP8 layer
    // storage (the safetensors layer arena, or the pack's SEC_DSPARK slabs that hold only dropped tensors) and clear
    // the now dangling layer pointers.
    KimiFastStatus release_dspark_mxfp8_layers() {
        uint64_t released = 0ull;
        if (eng->dspark.layer_buf.ptr) {
            released = eng->dspark.layer_buf.alloc_bytes;
            if (!eng->dspark.layer_buf.free()) {
                std::fprintf(stderr, "[kimi_fast r%u] freeing the MXFP8 DSpark layer arena failed\n", cfg->rank);
                return KIMI_FAST_ERR_CUDA;
            }
        } else if (eng->pack_v6_handle) {
            for (const auto& L : eng->dspark.layers) {
                dspark_dropped.insert(dspark_dropped.end(),
                                      {L.input_ln, L.post_ln, L.q_norm, L.k_norm, L.w_q, L.s_q, L.w_k, L.s_k, L.w_v,
                                       L.s_v, L.w_o, L.s_o, L.w_gate, L.s_gate, L.w_up, L.s_up, L.w_down, L.s_down});
            }
            if (!kimi::pack_v6_release_dspark_slabs(eng->pack_v6_handle, dspark_dropped, &released)) {
                std::fprintf(stderr, "[kimi_fast r%u] releasing the MXFP8 DSpark layer slabs failed\n", cfg->rank);
                return KIMI_FAST_ERR_CUDA;
            }
        }
        for (auto& L : eng->dspark.layers) L = kimi::LoadedDSparkLayer{};
        std::fprintf(stderr, "[kimi_fast r%u] DSpark W6A8 draft layers (draft-only, lossless): %.1f MiB of MXFP8 "
                     "layer weights released\n", cfg->rank, double(released) / 1048576.0);
        return KIMI_FAST_OK;
    }

    KimiFastStatus init_draft() {
        // 5. Initialize the TP6 DSpark SpecTree runtime (draft-only W6A8 layers)
        if (eng->dspark.loaded) {
            const KimiFastStatus head_status = eng->dspark_fc_tp6_sharded() ? compact_dspark_head() : KIMI_FAST_OK;
            DSparkWeightsRef dref{};
            kimi::dspark::fill_weights_from_loaded(
                eng->dspark,
                static_cast<const __nv_bfloat16*>(eng->embed_buf.ptr),
                eng->w_lm_head, eng->s_lm_head,
                eng->vocab_offset, eng->vocab_count, dref);
            if (eng->dspark_fc_tp6_sharded()) {
                dref.allreduce_fn         = &kimi::KimiEngine::dspark_allreduce_cb;
                dref.allreduce_user       = eng;
                dref.shortlist_merge_fn   = &kimi::KimiEngine::dspark_shortlist_merge_cb;
                dref.shortlist_merge_user = eng;
                dref.fc_out_offset     = kimi::dspark_fc_tp6_offset(cfg->rank);
                dref.fc_out_count      = kimi::dspark_fc_tp6_count(cfg->rank);
                dref.fc_allgather_fn   = &kimi::KimiEngine::dspark_fc_allgather_cb;
                dref.fc_allgather_user = eng;
                dref.callbacks_graph_safe = 1u;
                dref.agree_batch_launch_user = eng;
                dref.check_draft_status = [](void* user, KimiFastStatus status) {
                    // Happy path is a local atomic read (no TCP); a peer's failure surfaces here as a
                    // GPU collective timeout recorded in the local comm error state.
                    auto* engine = static_cast<kimi::KimiEngine*>(user);
                    if (status == KIMI_FAST_OK && kimi_comm_v5_get_error(engine->comm) == COMM_V5_OK)
                        return KIMI_FAST_OK;
                    // Fail closed: the poisoned fault flag aborts local GPU waits, and the faulted
                    // allreduce closes ctrl sockets without blocking, so peers in ctrl ops wake at once.
                    kimi_comm_v5_inject_error(engine->comm, COMM_V5_ERR_STOPPED);
                    uint8_t abort_b = 0u;
                    if (engine->has_ctrl) (void)kimi_comm_v5_ctrl_allreduce_and_bytes(engine->comm, &abort_b, &abort_b, 1u);
                    return status == KIMI_FAST_OK ? KIMI_FAST_ERR_RDMA : status;
                };
                dref.agree_batch_launch = [](void* user, KimiFastStatus status, uint8_t* use_graph) {
                    auto* engine = static_cast<kimi::KimiEngine*>(user);
                    uint8_t local[] = {uint8_t(status == KIMI_FAST_OK), *use_graph};
                    uint8_t agreed[2] = {};
                    if (!kimi_comm_v5_ctrl_allreduce_and_bytes(engine->comm, local, agreed, sizeof(local)))
                        return KIMI_FAST_ERR_RDMA;
                    *use_graph = agreed[1];
                    return agreed[0] ? KIMI_FAST_OK : KIMI_FAST_ERR_CUDA;
                };
            }
            // Draft-only W6A8 layers: lossless (the target verifies every draft token) and the context keeps its
            // own copies, so the MXFP8 layer storage is released before the ranks agree on the init status.
            dref.draft_w6a8_layers = kimi::KIMI_DSPARK_DRAFT_W6A8 ? 1u : 0u;
            uint32_t ring_rows = DSPARK_SLIDING_WINDOW;
#if KIMI_DSPARK_CTX_WITH_TIP
            // The last checkpoint can precede release by a partial page. GQA still attends at most 2048 positions.
            if (eng->sched && cfg->enable_dspark) ring_rows += SCHED_PAGE_TOKENS;
#endif
            auto init_status = (head_status == KIMI_FAST_OK)
                                   ? dspark_tree_init(&dref, ring_rows, &eng->dspark_ctx)
                                   : head_status;
            if (init_status == KIMI_FAST_OK && dref.draft_w6a8_layers) init_status = release_dspark_mxfp8_layers();
            if (dref.agree_batch_launch) {
                uint8_t ready = 1;
                init_status = dref.agree_batch_launch(eng, init_status, &ready);
            }
            if (init_status != KIMI_FAST_OK) {
                delete eng;
                return init_status;
            }
            if (eng->dspark.conf_w != nullptr) {
                kimi::dspark::enable_margin_irls(eng->dspark_ctx, 1u, 1u, eng->turbo != nullptr);
            }
            eng->dspark_cfg = dspark_tree_default_config();
            eng->dspark_cfg.budget_B    = spec_B;
#if KIMI_TREE_DEEP_CHAIN
            eng->deep_rows = deep_B;
            kimi::dspark::init_deep_fit(eng->deep_fits[SCHED_MAX_SEQS], UINT32_MAX);
#endif
            eng->dspark_cfg.width_W     = spec_W;
            eng->dspark_cfg.depth_D     = spec_D;
            eng->dspark_cfg.beam_passes = spec_passes;
            eng->dspark_cfg.verify_mode = (eng->sampling_temp > 0.0f) ? DSPARK_VERIFY_GUMBEL_MAX : DSPARK_VERIFY_GREEDY;
            eng->dspark_cfg.temperature = eng->sampling_temp;
            eng->dspark_cfg.seed        = eng->sampling_seed;
            eng->dspark_cfg.adaptive    = 1u;
        }

        // Every rank has finished packing its DSpark draft head from the raw
        // vocabulary shard. Reclaim SEC_VOCAB before measuring free host memory.
        // Keep the entire RAM reservation and the fallback if Z2B cannot fit.
        return enable_z2b_lm_head();
    }

    KimiFastStatus capture_after_replicas() {
        int32_t captured = eng->capture_graphs() ? KIMI_BATCH_OK : KIMI_BATCH_ERR_CUDA;
#if KIMI_TREE_DEEP_CHAIN || KIMI_TURBO_CONTROL_VETO
        // All ranks must finish capturing the additional buckets before serving.
        if (eng->has_ctrl && (KIMI_TREE_DEEP_CHAIN || eng->turbo)) captured = eng->sync_ctrl_status(captured);
#endif
        if (captured != KIMI_BATCH_OK) {
            delete eng;
            return KIMI_FAST_ERR_CUDA;
        }
        if (const char* tm = std::getenv("KIMI_FAST_TIMING"); tm && tm[0] == '1') {
            eng->timing_on = true;
            std::fprintf(stderr, "[kimi_fast r%u] v7 init OK: layers=%u, pack_v6=%d, pv7=%d, tp6_moe_dense=%d, dspark=%s(B=%u,W=%u,D=%u,p=%u,dyn_m=%d[%.2f,%.2f]), sam=%d(bypass=%d), T=%.3f, seed=%llu, ctx_cap=%u, comm_v5_fused=%d\n",
                         cfg->rank, eng->num_layers, int(eng->used_pack_v6), int(eng->use_prefill_v7),
                         int(eng->tp6_sharded_moe_dense),
                         eng->dspark_ctx ? "mxfp8+int4-head" : "off",
                         spec_B, spec_W, spec_D, spec_passes, 1,
                         eng->spec_dyn_m4_conf, eng->spec_dyn_m8_conf,
                         int(eng->sam_ctx != nullptr), int(eng->sam_bypass_enabled),
                         eng->sampling_temp, (unsigned long long)eng->sampling_seed, eng->kv_cap, int(eng->rdma_enabled));
        }
        return KIMI_FAST_OK;
    }

    // The batched drafter's buffers: the tap slab (5 taps x (64 step rows + 16 slots x 8 pending) x 7168 BF16 =
    // 13.1 MiB) and the eight-slot drafter KV pool (2 x 8 slots x 5 layers x batch_spec_window x local KV dim BF16:
    // 30 MiB at window 1024 with three local KV heads, 60 MiB at 2048). The first batched step that drafts
    // (prepare_draft_slots) used to allocate them, inside a step that every rank must complete; a step with no copy
    // proposal or with a held one could be that step. The RAM plan already counts both (est_batch_spec). A pool grown
    // to sixteen slots at C>=9 is still resized in the step, as before.
    bool reserve_batch_draft() {
#if KIMI_DSPARK_CTX_WITH_TIP
        if (eng->has_dspark_ctx() && eng->cfg.enable_dspark && dspark_tree_reserve_tips(eng->dspark_ctx) != KIMI_FAST_OK)
            return false;
#endif
        if (!eng->opt_batch_spec || !eng->has_dspark_ctx() || eng->cfg.enable_dspark == 0u) return true;
        return eng->batch_arena.ensure_batch_dspark_taps() &&
               dspark_tree_init_multi_slots(eng->dspark_ctx, DSPARK_MULTI_MAX_SLOTS, eng->batch_spec_window) ==
                   KIMI_FAST_OK;
    }

#if defined(KIMI_HAS_PREFILL_V7) && KIMI_PREFILL_SUPERCHUNK
    bool wants_superchunk() const {
        return KIMI_PREFILL_ONE_PASS && eng->use_prefill_v7 && eng->sharded_kv &&
            eng->has_ctrl && eng->rdma_enabled && eng->tp6_sharded_moe_dense && cfg->world_size == 6u &&
            !enable_turbo && eng->opt_moe_prewht_fc1 && eng->opt_moe_postwht_4pass &&
            eng->pf_v7_chunk_m == kimi_v7::MOE_V7_MAX_M && eng->comm_mem.loopback_mode == 0u;
    }

    bool reserve_superchunk() {
        eng->pf_super_sr.reserve(kimi_v7::MOE_V7_SUPER_M);
        eng->pf_super_pg.reserve(kimi_v7::MOE_V7_SUPER_M);
        eng->pf_super_off.reserve(kimi_v7::MOE_V7_SUPER_M);
        eng->pf_super_lps.reserve(kimi_comm_v5::PrefillPrefixPageMaps::sharded_capacity);
        eng->batch_arena.tmp_pages_buf.reserve(size_t(eng->max_seq_pages) + 2u);
        return sched_v7_reserve_prefill_prefix(eng->sched) == SCHED_OK &&
               eng->ensure_pf_v7_ws() && eng->pf_v7_ws.cfg.superchunk;
    }

    // Only peers which agreed on spare headroom participate in this vote.
    KimiFastStatus agree_super_workspace(uint8_t& base_ready) {
        uint8_t wide = 0u, all_wide = 0u;
        try {
            wide = base_ready && eng->sched && reserve_superchunk();
        } catch (const std::bad_alloc&) {
            wide = 0u;
        }
        if (!kimi_comm_v5_ctrl_allreduce_and_bytes(eng->comm, &wide, &all_wide, 1u))
            return KIMI_FAST_ERR_RDMA;
        if (!all_wide) {
            eng->pf_super_enabled = false;
            eng->pf_v7_ws.free();
            sched_v7_release_prefill_prefix(eng->sched);
            std::vector<uint32_t>().swap(eng->pf_super_sr);
            std::vector<uint32_t>().swap(eng->pf_super_pg);
            std::vector<uint32_t>().swap(eng->pf_super_off);
            std::vector<uint32_t>().swap(eng->pf_super_lps);
            (void)cudaGetLastError();  // consume the optional allocation's error before the retry
            try {
                if (base_ready && eng->sched && !eng->ensure_pf_v7_ws()) base_ready = 0u;
            } catch (const std::bad_alloc&) {
                base_ready = 0u;
            }
        }
        return KIMI_FAST_OK;
    }
#endif

#if KIMI_SHORT_SUFFIX_DECODE_PASS
    // The full local pool bounds a skewed page table. The prefill workspace also uses
    // a padded mean ownership bound before it reads that table.
    uint32_t suffix_scratch_pages(uint32_t local_pages, uint32_t world) const {
        const uint32_t avg = (eng->max_seq_pages + world - 1u) / world;
        return std::max(local_pages + 3u, avg + 4u);
    }

    bool reserve_short_suffix() {
        if (!eng->sched || !eng->sharded_kv || !eng->rdma_enabled || eng->max_context_tokens <= KIMI_IDX_KEEP) return true;
        auto& ba = eng->batch_arena;
        const uint32_t pages = sched_v7_get_gpu_kv_pages_allocated(eng->sched);
        const uint32_t blocks = suffix_scratch_pages(pages, eng->cfg.world_size);
        const uint32_t keys = kimi::dsa_blks_bucket(blocks) * SCHED_PAGE_TOKENS;
        ba.tmp_pages_buf.resize(size_t(ba.max_lpt_pages) + 2u);
        if (eng->cfg.rank == 0u) {
            eng->last_step_logprobs.reserve(1u);
            for (auto& m : eng->batch_seqs) m.last_logprobs.reserve(1u);
        }
        return ba.ensure_dsa_score_scratch(keys, kimi::BatchExecArena::MAX_B, nullptr, eng->stream_main);
    }
#endif

#if KIMI_LONE_DECODER_FAST_PATH
    bool reserve_lone_scratch(uint32_t& keys) {
        if (!eng->sharded_kv || eng->max_context_tokens <= KIMI_IDX_KEEP) return true;
        keys = lone_scratch_keys(eng->max_seq_pages, cfg->world_size, sched_v7_get_gpu_kv_pages_allocated(eng->sched));
        return eng->batch_arena.ensure_dsa_score_scratch(keys, CTX_V6_MAX_TREE_M, nullptr, eng->stream_main);
    }
#endif

#if KIMI_MLA_LOCAL_MIRROR || KIMI_VISION
    bool legacy_prefill_ready() const {
        const uint32_t rows = eng->use_prefill_v7 ? 256u : kimi::PF_CHUNK_MAX;
        return eng->pf_ws.initialized && eng->pf_ws.max_m_cap >= rows &&
               (eng->pf_ws.has_taps || !eng->has_dspark_loaded());
    }
#endif

#if KIMI_MLA_LOCAL_MIRROR
    bool mirror_prefill_fits() const {
        bool v7_ready = false;
#ifdef KIMI_HAS_PREFILL_V7
        v7_ready = eng->pf_v7_ws.initialized;
#endif
        uint64_t available = 0u;
        if (mirror_prefill_budget.fits(v7_ready, legacy_prefill_ready(), [&] {
                if (kimi::host_mem_available_bytes(available) != cudaSuccess)
                    std::fprintf(stderr, "[kimi_fast r%u] cannot query prefill workspace headroom\n", cfg->rank);
                return available;
            })) return true;
        std::fprintf(stderr, "[kimi_fast r%u] MLA mirror leaves %.3f MiB for prefill workspaces requiring %.3f MiB\n",
                     cfg->rank, double(available) / (1u << 20),
                     double(mirror_prefill_budget.outstanding(v7_ready, legacy_prefill_ready())) / (1u << 20));
        return false;
    }
#endif

#ifdef KIMI_HAS_PREFILL_V7
    KimiFastStatus agree_prefill_geometry() {
        auto allocated = [](const kimi_prefill_v7::PrefillV7Workspace& ws) -> kimi_v7::PrefillWorkspaceGeometry {
            if (!ws.initialized) return {};
            return {ws.sh_tmp_cap, ws.sh_tmp_dsa_cap, ws.cfg.dsa_slab_m, ws.cfg.dsa_wave_pages,
                    ws.cfg.max_chunk_m, ws.cfg.max_kv_len};
        };
        kimi::StartupPrefillGeometry local{};
        local.primary = eng->pf_v7_ws.initialized ? allocated(eng->pf_v7_ws)
            : kimi_prefill_v7::plan_prefill_workspace(eng->pf_v7_config());
#if KIMI_PACKED_PREFILL
        local.packed = allocated(eng->packed_pf_ws);
#endif
        const auto vote = kimi::startup_geometry_vote(local);
        kimi::StartupPrefillGeometryVote agreed{};
        if (!kimi_comm_v5_ctrl_allreduce_and_bytes(eng->comm, reinterpret_cast<const uint8_t*>(&vote),
                reinterpret_cast<uint8_t*>(&agreed), sizeof(vote))) return KIMI_FAST_ERR_RDMA;
        if (agreed.unanimous()) return KIMI_FAST_OK;
        auto report = [&](const char* name, const kimi_v7::PrefillWorkspaceGeometry& ws) {
            std::fprintf(stderr, "[kimi_fast r%u] inconsistent sharded prefill geometry: %s local "
                         "MLA/DSA tokens=%u/%u slab rows=%u wave pages=%u chunk rows=%u KV tokens=%u\n",
                         cfg->rank, name, ws.mla_tokens, ws.dsa_tokens, ws.slab_rows, ws.wave_pages,
                         ws.chunk_rows, ws.kv_tokens);
        };
        report("primary", local.primary);
        report("packed", local.packed);
        return KIMI_FAST_ERR_INVALID_ARG;
    }
#endif

    // A C=1 wide copy runs only on an existing batch arena and otherwise falls back to narrow decode, whose MoE
    // arithmetic differs. Allocated lazily, the arena would exist only after an earlier concurrent request (or a
    // sharded-KV C=1 one), so the same request could take either path. It also must exist on every rank or on none:
    // several step paths decide from the local arena state whether to join a status exchange, and a lazy allocation
    // that failed on one rank (the step then failed everywhere) would leave it on the others only. So whenever the
    // scheduler exists the arena is reserved here, once, and kept until shutdown; the lazy allocations in the step
    // paths are then no-ops. The RAM plan already counts it (est_batch), and with the drafter and SAM bypass on (the
    // default) it was reserved here before as well.
    // Runs after the startup digest: the allocation condition uses only digested values, and every rank with the
    // control channel votes (a rank with nothing to allocate votes success). StartupDigest spec_dyn_m bit 30 keeps
    // builds without this vote out of the cluster.
    // The readiness vote carries the remaining serving allocations: the public handle
    // (`host_ok`), a follower's command payload buffer and the engine session history.
    KimiFastStatus reserve_copy_arena(bool host_ok) {
        const bool reserve_arena = eng->sched != nullptr;
        try {
            if (host_ok && eng->profile && !eng->cfg.rank)
                host_ok = eng->profile->reserve(eng->num_layers);
            if (host_ok && eng->cfg.rank != 0u && eng->has_ctrl) {
                eng->follower_tok_buf.reserve(std::max<uint32_t>(eng->max_context_tokens, kFollowerPrefillMaxTokens));
            }
            // The engine session history holds the committed tokens of the single-session API (below kv_cap) and,
            // without per-sequence indexes, of the C=1 batch sequence (up to seq_token_bound): appends never allocate.
            size_t session_cap = size_t(eng->kv_cap) + KIMI_MAX_DECODE_M;
            if (!eng->seq_sams.enabled()) {
                session_cap = std::max<size_t>(session_cap, size_t(eng->seq_token_bound(0u)) + KIMI_MAX_DECODE_M);
            }
            if (host_ok) eng->session.reserve(session_cap);
#if defined(KIMI_HAS_PREFILL_V7) && KIMI_PREFILL_COMM_OPT
            if (host_ok && reserve_arena && eng->use_prefill_v7 && eng->sharded_kv) eng->pf_prefix_maps.reserve();
#endif
#if KIMI_MLA_LOCAL_MIRROR
            if (eng->mirror_reservation_bytes() && !reserve_arena) host_ok = false;
            if (host_ok && reserve_arena && eng->sharded_kv) eng->reserve_mirror_host_state();
#endif
#if KIMI_LONE_DECODER_FAST_PATH || KIMI_COALESCE_COLD_PREFIX
            if (host_ok && eng->cfg.rank == 0u) {
                eng->last_step_logprobs.reserve(KIMI_MAX_DECODE_M);
                for (auto& m : eng->batch_seqs) m.last_logprobs.reserve(KIMI_MAX_DECODE_M);
            }
#endif
        } catch (const std::bad_alloc&) {
            host_ok = false;
        }
        eng->charge_serving_buffers();
        uint8_t ready = (host_ok && (!reserve_arena || (eng->ensure_batch_arena_ready(false) &&
                                                        reserve_batch_draft()))) ? 1u : 0u;
        // The one-byte readiness vote (AND over ranks) also carries optional transport capabilities, one bit each:
        // bit 0 ready, bits 1 / 2 KIMI_DSA_GLOBAL_THRESHOLD (+ _CHECK), bits 3 / 4 KIMI_LONGCTX_CTRL_SLIM (+ _CHECK),
        // bits 5 / 6 / 7 KIMI_DSA_PERSIST_BOUNDS (bounds pool reserved, + _CHECK, + KIMI_DSA_ADAPTIVE_STAGE2). ready_vote
        // rebuilds the byte from bit 0, so it runs before the bits that are ORed in; every later reservation clears the
        // whole byte on failure and leaves it unchanged on success, so no step drops another switch's capability bits.
#if KIMI_LONGCTX_CTRL_SLIM
        const bool mesh = reserve_arena && eng->sharded_kv && eng->has_ctrl && cfg->world_size > 1u;
        bool check = false;
#if KIMI_LONGCTX_CTRL_SLIM_CHECK
        if (ready && mesh && ram_plan_ok &&
            eng->ram_plan.total() + kimi::BatchExecArena::ctrl_check_bytes <= eng->ram_plan.ceiling) {
            const cudaError_t rc = eng->batch_arena.reserve_ctrl_check(eng->stream_main);
            check = rc == cudaSuccess;
            if (check) eng->ram_plan.set(Charge::ctrl_check, kimi::BatchExecArena::ctrl_check_bytes);
            if (rc == cudaErrorMemoryAllocation) (void)cudaGetLastError();
            else if (!check) ready = 0u;
        }
#endif
        ready = kimi::longctx::ready_vote(ready, mesh, check);
#endif
#if defined(KIMI_HAS_PREFILL_V7) && KIMI_DSA_GLOBAL_THRESHOLD
        // Legacy peers vote 1 on success. An allocation failure must always vote
        // zero, including capability bits. The wire transaction stays one byte.
        if (ready && eng->tp6_sharded_moe_dense && eng->use_prefill_v7 && eng->sharded_kv) {
            ready |= kimi_v7::dsa_threshold_vote;
        }
#endif
#if defined(KIMI_HAS_PREFILL_V7) && KIMI_DSA_GLOBAL_THRESHOLD && KIMI_LONGCTX_CTRL_SLIM
        static_assert(((kimi_v7::dsa_threshold_bit | kimi_v7::dsa_check_bit) &
                       (kimi::longctx::slim_bit | kimi::longctx::check_bit | 1u)) == 0u,
                      "readiness vote capability bits must be disjoint");
#endif
#if defined(KIMI_HAS_PREFILL_V7) && KIMI_PREFILL_DOWN_TWO_PASS && KIMI_PREFILL_DOWN_TWO_PASS_CHECK
        if (ready && eng->use_prefill_v7 && !eng->ensure_pf_v7_ws()) ready = 0u;
#endif
#if defined(KIMI_HAS_PREFILL_V7) && KIMI_PREFILL_SUPERCHUNK
        if (eng->pf_super_enabled) {
            const auto rc = agree_super_workspace(ready);
            if (rc != KIMI_FAST_OK) { delete eng; return rc; }
        }
#endif
#if defined(KIMI_HAS_PREFILL_V7) && KIMI_PACKED_PREFILL
        // A failed reservation fails the vote like the arena; the optional DSA bounds add bits 5 / 6 below.
        if (ready && reserve_arena && !eng->reserve_packed_prefill()) ready = 0u;
#endif
#if defined(KIMI_HAS_PREFILL_V7) && KIMI_DSA_PERSIST_BOUNDS
        if (ready && bounds_fit && reserve_arena) {
            const uint32_t check_rows = KIMI_DSA_ADAPTIVE_STAGE2 ? eng->pf_v7_chunk_m : 0u;
            const cudaError_t rc = eng->pf_bounds.emplace().reserve(bound_page_capacity(), KIMI_NUM_MLA_LAYERS,
                                                                   1024u, eng->cfg.world_size, check_rows);
            if (rc == cudaSuccess) {
                ready |= kDsaBoundsVote | (KIMI_DSA_PERSIST_BOUNDS_CHECK ? kDsaBoundsCheckVote : 0u) |
                         (KIMI_DSA_ADAPTIVE_STAGE2 ? kDsaAdaptiveVote : 0u);
            } else {
                // Memory for bounds is optional. Preserve the mandatory arena vote (and the other bits) on OOM.
                const cudaError_t pending = cudaGetLastError();
                if (!(rc == cudaErrorMemoryAllocation && (pending == cudaSuccess || pending == rc))) ready = 0u;
                eng->pf_bounds.reset();
            }
        }
#endif
#if KIMI_SHORT_SUFFIX_DECODE_PASS
        try {
            if (ready && !reserve_short_suffix()) ready = 0u;
        } catch (const std::bad_alloc&) {
            ready = 0u;
        }
#endif
#if KIMI_LONE_DECODER_FAST_PATH
        uint32_t keys = 0u;
        if (ready && reserve_arena && !reserve_lone_scratch(keys)) ready = 0u;
#endif
        // A custom-window mesh also reports workspace headroom so every rank can diagnose a refusal.
#if defined(KIMI_HAS_PREFILL_V7) && KIMI_PREFILL_DSA_THRESH
        // Reserve before the final startup AND. Both workspaces have independent optional score slabs.
        if (ready && eng->use_prefill_v7 && eng->sharded_kv && !eng->ensure_pf_v7_ws()) ready = 0;
        const bool streams = eng->stream_side && eng->ev_split && eng->ev_join;
        uint8_t local[3] = {ready, 1u, eng->pf_v7_ws.overlap_capability(streams)};
#if KIMI_PACKED_PREFILL
        local[2] |= eng->packed_pf_ws.overlap_capability(streams) << 2;
#endif
#else
        uint8_t local[2] = {ready, 1u};
#endif
#if KIMI_MLA_LOCAL_MIRROR
        if (mesh_plan_vote && ready && !mirror_prefill_fits()) local[0] = local[1] = 0u;
#endif
#if defined(KIMI_HAS_PREFILL_V7) && KIMI_PREFILL_DSA_THRESH
        uint8_t agreed[3] = {local[0], local[1], local[2]};
        constexpr unsigned vote_bytes = 3;
#else
        uint8_t agreed[2] = {local[0], local[1]};
        const unsigned vote_bytes = mesh_plan_vote ? 2u : 1u;
#endif
        if (eng->has_ctrl && !kimi_comm_v5_ctrl_allreduce_and_bytes(eng->comm, local, agreed, vote_bytes)) {
            delete eng;
            return KIMI_FAST_ERR_RDMA;
        }
        if (!agreed[1]) {
            std::fprintf(stderr, "[kimi_fast r%u] startup refused: insufficient prefill workspace headroom "
                                 "after MLA mirror reservation\n", cfg->rank);
            delete eng;
            return KIMI_FAST_ERR_OOM;
        }
#if defined(KIMI_HAS_PREFILL_V7) && KIMI_PREFILL_DSA_THRESH
        eng->pf_v7_ws.dsa_overlap = agreed[2] & 3u;
#if KIMI_PACKED_PREFILL
        eng->packed_pf_ws.dsa_overlap = agreed[2] >> 2;
#endif
#endif
        eng->charge_serving_buffers();  // includes optional superchunk and short-suffix reservations
        const uint8_t all_ready = agreed[0];
#if defined(KIMI_HAS_PREFILL_V7) && KIMI_DSA_PERSIST_BOUNDS
        if (all_ready & kDsaBoundsVote) {
            eng->pf_bounds->selected_gather = (all_ready & kDsaAdaptiveVote) != 0u;
            eng->pf_bounds->check_enabled = (all_ready & kDsaBoundsCheckVote) != 0u;
        } else {
            eng->pf_bounds.reset();
            eng->ram_plan.set(Charge::bounds, 0);
        }
#if KIMI_DSA_PERSIST_BOUNDS_CHECK
        if ((!(all_ready & kDsaBoundsVote) || !(all_ready & kDsaBoundsCheckVote)) && eng->use_prefill_v7 && eng->sharded_kv)
            std::fprintf(stderr, "[dsa-bounds-check r%u] verification disabled by startup vote\n", cfg->rank);
#endif
#endif
#if KIMI_MLA_LOCAL_MIRROR
        if (!cfg->rank && eng->mirror_reservation_bytes()) {
            std::fprintf(stderr, "[mla-mirror] %s %.3f MiB/rank for %u..%u committed tokens\n",
                         all_ready & 1u ? "reserved" : "failed to reserve arena including",
                         double(eng->mirror_reservation_bytes()) / (1u << 20),
                         kimi::mla_mirror::first_length, kimi::mla_mirror::capacity);
        }
#endif
        if (!(all_ready & 1u)) {
            std::fprintf(stderr, "[kimi_fast r%u] batch arena reservation failed\n", cfg->rank);
            delete eng;
            return KIMI_FAST_ERR_OOM;
        }
#ifdef KIMI_HAS_PREFILL_V7
        if (eng->has_ctrl && (local_d.switch_flags & kimi::kStartupPrefillGeometry)) {
            const auto rc = agree_prefill_geometry();
            if (rc != KIMI_FAST_OK) { delete eng; return rc; }
        }
#endif
#if defined(KIMI_HAS_PREFILL_V7) && KIMI_DSA_GLOBAL_THRESHOLD
        eng->pf_v7_ws.dsa_threshold_vote = all_ready;
#endif
#if KIMI_LONGCTX_CTRL_SLIM
        eng->longctx_mode = all_ready;
#if KIMI_LONGCTX_CTRL_SLIM_CHECK
        if (!(all_ready & kimi::longctx::check_bit)) {
            eng->batch_arena.free_ctrl_check();
            eng->ram_plan.set(Charge::ctrl_check, 0);
        }
#endif
#endif
#if KIMI_LONE_DECODER_FAST_PATH
        if (keys) kimi::note_synced_dsa_scr(&eng->batch_arena, keys, CTX_V6_MAX_TREE_M);
#endif

        return KIMI_FAST_OK;
    }
};

}  // namespace

// Shared body of kimi_fast_init and kimi_fast_init_v2. The engine never interprets KimiFastConfig padding;
// versioned options are validated before initialization.
static KimiFastStatus kimi_fast_init_impl(const KimiFastConfig* cfg, uint32_t enable_turbo, bool kv_admission_cap,
                                          KimiFastHandle** out_handle, const KimiFastGlpOptions* glp_opts = nullptr,
                                          bool collector = false
#if KIMI_TURBO_EDV_SPECIAL_GUARD || KIMI_TURBO_CONTROL_VETO
                                          , const uint32_t* ids = nullptr, uint32_t count = 0u
#endif
                                          ) {
    kimi::KimiEngine* eng = nullptr;
    try {
        if (!cfg || !out_handle || cfg->world_size == 0 || cfg->world_size > KIMI_TP_RANKS ||
            cfg->rank >= cfg->world_size) {
            return KIMI_FAST_ERR_INVALID_ARG;
        }
#ifdef KIMI_HAS_PREFILL_V7
        // Check before constructing the engine: checked scratch has extra members.
        if (kimi_v7::linked_down_build() != kimi_v7::kDownBuild) {
            std::fprintf(stderr, "[kimi_fast r%u] incompatible prefill archive Down configuration\n", cfg->rank);
            return KIMI_FAST_ERR_INVALID_ARG;
        }
#endif
#if KIMI_TURBO_EDV_SPECIAL_GUARD || KIMI_TURBO_CONTROL_VETO
        if (enable_turbo && (KIMI_TURBO_CONTROL_VETO || kimi::turbo_edv_max_u() || kimi::decode_dynk::kEnabled) && !ids) {
            std::fprintf(stderr, "[kimi_fast] guarded turbo routing requires tokenizer special IDs at init\n");
            return KIMI_FAST_ERR_INVALID_ARG;
        }
#endif
        eng = new (std::nothrow) kimi::KimiEngine();
        if (!eng) return KIMI_FAST_ERR_OOM;
#if KIMI_TURBO_EDV_SPECIAL_GUARD || KIMI_TURBO_CONTROL_VETO
        if (count) eng->edv_special_ids.assign(ids, ids + count);
#endif
        eng->cfg = *cfg;
        eng->glp_collector = collector;
        eng->kv_admission_cap = kv_admission_cap;
        EngineInit init{eng, cfg, enable_turbo};
        // Allocated before the final startup vote (reserve_copy_arena), which then also covers it.
        std::unique_ptr<KimiFastHandle> h(new (std::nothrow) KimiFastHandle{eng});
        auto rc = init.init_profile();
        if (rc != KIMI_FAST_OK) { delete eng; return rc; }
#if KIMI_POLICY_FILE || KIMI_STEP_TRACE
        rc = init.init_policy_and_trace();
        if (rc != KIMI_FAST_OK) { delete eng; return rc; }
#endif
        rc = init.init_streams_and_buffers();
        if (rc != KIMI_FAST_OK) return rc;

        if (cfg->pack_path && cfg->pack_path[0] != '\0') {
            rc = init.read_options();
            if (rc != KIMI_FAST_OK) return rc;
            if (glp_opts) {
                eng->glp = std::make_unique<kimi_glp::Runtime>();
                rc = eng->glp->load(*glp_opts, eng->num_layers, *cfg);
                if (rc != KIMI_FAST_OK) { delete eng; return rc; }
                std::memcpy(&eng->glp_namespace, eng->glp->host.stack_sha256, sizeof(uint64_t));
                if (!eng->glp_namespace) eng->glp_namespace = 1;
            }
            rc = init.load_weights_and_state();
            if (rc != KIMI_FAST_OK) return rc;
            rc = init.init_communication();
            if (rc != KIMI_FAST_OK) return rc;
#if KIMI_VISION
            if (!init.discover_vision()) { delete eng; return KIMI_FAST_ERR_RDMA; }
#endif
            rc = init.init_scheduler();
            if (rc != KIMI_FAST_OK) return rc;
            rc = init.agree_startup_digest();
            if (rc != KIMI_FAST_OK) return rc;
#if KIMI_STEP_TRACE
            init.start_step_trace();
#endif
            // The ready draft owns the compact head and W6 layers. The original, temporary
            // MXFP8 slabs have been released. Only now measure actual MemAvailable on each
            // rank. Keep the RAM ceiling, all future allocations and 2 GiB floor.
            rc = init.init_draft();
            if (rc != KIMI_FAST_OK) return rc;
            rc = init.init_prefill_replicas();
            if (rc != KIMI_FAST_OK) return rc;
            rc = init.open_nvme_cache();
            if (rc != KIMI_FAST_OK) return rc;
            rc = init.capture_after_replicas();
            if (rc != KIMI_FAST_OK) return rc;
            rc = init.reserve_copy_arena(h != nullptr);
            if (rc != KIMI_FAST_OK) return rc;
#if KIMI_VISION
            rc = init.init_vision();
            if (rc != KIMI_FAST_OK) { delete eng; return rc; }
#endif
        }

        if (!h) { delete eng; return KIMI_FAST_ERR_OOM; }
#if KIMI_WIDE_COPY_ADAPTIVE
        eng->adaptive_wide = KIMI_WIDE_DECODE_FAST && !enable_turbo;
#if KIMI_MLA_RANK_PARTIAL_LSE
        // A narrow verify would change the softmax reduction order on this mesh.
        eng->adaptive_wide = eng->adaptive_wide && !eng->uses_rank_partial_lse(1u);
#endif
        if (!cfg->rank) eng->wide_stats.report("boot", SCHED_INVALID_SEQ, KIMI_WIDE_COPY_FIXED_CAP);
#endif
        *out_handle = h.release();
        return KIMI_FAST_OK;
    } catch (const std::bad_alloc&) {
        std::fprintf(stderr, "[kimi_fast] C++ std::bad_alloc in kimi_fast_init\n");
        delete eng;
        return KIMI_FAST_ERR_OOM;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[kimi_fast] C++ exception in kimi_fast_init: %s\n", e.what());
        delete eng;
        return KIMI_FAST_ERR_CUDA;
    } catch (...) {
        std::fprintf(stderr, "[kimi_fast] Unknown C++ exception in kimi_fast_init\n");
        delete eng;
        return KIMI_FAST_ERR_CUDA;
    }
}

// ============================================================================
// Public C ABI Entry Points
// ============================================================================
extern "C" {

KimiFastStatus kimi_fast_init(const KimiFastConfig* cfg, KimiFastHandle** out_handle) {
    return kimi_fast_init_impl(cfg, 0u, false, out_handle);
}

#if KIMI_TURBO_EDV_SPECIAL_GUARD || KIMI_TURBO_CONTROL_VETO
static bool valid_edv_ids(const uint32_t* ids, uint32_t count) {
    if (!ids || count > KIMI_VOCAB) return false;
    for (uint32_t i = 0; i < count; ++i) {
        if (ids[i] >= KIMI_VOCAB || (i && ids[i - 1] >= ids[i])) return false;
    }
    return true;
}

KimiFastStatus kimi_fast_init_edv_special(const KimiFastConfig* cfg, uint32_t cap, const uint32_t* ids,
                                         uint32_t count, KimiFastHandle** out_handle) {
    if (cap > 1u || !valid_edv_ids(ids, count)) return KIMI_FAST_ERR_INVALID_ARG;
    return kimi_fast_init_impl(cfg, 1u, cap != 0u, out_handle, nullptr, false, ids, count);
}
#endif

KimiFastStatus kimi_fast_init_collector(const KimiFastConfig* cfg, KimiFastHandle** out_handle,
                                       uint64_t manifests[KIMI_TP_RANKS]) {
    if (!cfg || !cfg->pack_path || !*cfg->pack_path || cfg->enable_dspark || !manifests ||
        cfg->world_size != KIMI_TP_RANKS) return KIMI_FAST_ERR_INVALID_ARG;
    auto rc = kimi_fast_init_impl(cfg, 0u, false, out_handle, nullptr, true);
    if (rc != KIMI_FAST_OK) return rc;
    auto* e = (*out_handle)->eng;
    uint64_t local[KIMI_TP_RANKS];
    std::memset(local, 255, sizeof(local));
    local[cfg->rank] = kimi::pack_v6_manifest_hash(e->pack_v6_handle);
    if (!e->has_ctrl || !kimi_comm_v5_ctrl_allreduce_and_bytes(e->comm, reinterpret_cast<uint8_t*>(local),
            reinterpret_cast<uint8_t*>(manifests), sizeof(local))) {
        kimi_fast_free(*out_handle);
        *out_handle = nullptr;
        return KIMI_FAST_ERR_RDMA;
    }
    return KIMI_FAST_OK;
}

static bool valid_glp_init(const KimiFastConfig* cfg, const KimiFastInitOptions* opts,
                           const KimiFastGlpOptions* glp, uint32_t turbo) {
    return cfg && cfg->pack_path && *cfg->pack_path && opts && opts->struct_size == sizeof(*opts) &&
           opts->enable_turbo == turbo && opts->kv_admission_cap <= 1 && glp && glp->struct_size == sizeof(*glp) &&
           glp->flags <= 1 && !glp->reserved && glp->base_ack && *glp->base_ack && glp->path && *glp->path;
}

KimiFastStatus kimi_fast_init_v3(const KimiFastConfig* cfg, const KimiFastInitOptions* opts,
                                 const KimiFastGlpOptions* glp, KimiFastHandle** out_handle) {
    if (!valid_glp_init(cfg, opts, glp, 0u)) return KIMI_FAST_ERR_INVALID_ARG;
    return kimi_fast_init_impl(cfg, 0u, opts->kv_admission_cap != 0u, out_handle, glp);
}

KimiFastStatus kimi_fast_init_glp_turbo(const KimiFastConfig* cfg, const KimiFastInitOptions* opts,
                                        const KimiFastGlpOptions* glp, const uint32_t* ids,
                                        uint32_t count, KimiFastHandle** out_handle) {
    if (!valid_glp_init(cfg, opts, glp, 1u)) return KIMI_FAST_ERR_INVALID_ARG;
#if KIMI_TURBO_EDV_SPECIAL_GUARD || KIMI_TURBO_CONTROL_VETO
    if (!count || !valid_edv_ids(ids, count)) return KIMI_FAST_ERR_INVALID_ARG;
    return kimi_fast_init_impl(cfg, 1u, opts->kv_admission_cap != 0u, out_handle, glp, false, ids, count);
#else
    if (ids || count) return KIMI_FAST_ERR_INVALID_ARG;
    return kimi_fast_init_impl(cfg, 1u, opts->kv_admission_cap != 0u, out_handle, glp);
#endif
}

KimiFastStatus kimi_fast_init_v2(const KimiFastConfig* cfg, const KimiFastInitOptions* opts,
                                 KimiFastHandle** out_handle) {
    // The options struct without kv_admission_cap (the original layout) is accepted with the cap off.
    const uint32_t cap = (opts && opts->struct_size == sizeof(KimiFastInitOptions)) ? opts->kv_admission_cap : 0u;
    if (!opts || (opts->struct_size != offsetof(KimiFastInitOptions, kv_admission_cap) &&
                  opts->struct_size != sizeof(KimiFastInitOptions)) || opts->enable_turbo > 1u || cap > 1u) {
        std::fprintf(stderr, "[kimi_fast] kimi_fast_init_v2: invalid options (struct_size=%u, expected %zu or %zu; "
                     "enable_turbo=%u, kv_admission_cap=%u, expected 0 or 1)\n",
                     opts ? opts->struct_size : 0u, offsetof(KimiFastInitOptions, kv_admission_cap),
                     sizeof(KimiFastInitOptions), opts ? opts->enable_turbo : 0u, cap);
        return KIMI_FAST_ERR_INVALID_ARG;
    }
    return kimi_fast_init_impl(cfg, opts->enable_turbo, cap != 0u, out_handle);
}

namespace {

using namespace kimi::ctrl;

bool receive_batch_step(kimi::KimiEngine& e, const CtrlCmd& cmd, uint32_t* ids) {
    if (cmd.start_pos > 1 || (cmd.seq_id >> cmd.count) ||
        ((cmd.start_pos || cmd.seq_id) && cmd.count > 1) || (cmd.seq_id && !cmd.start_pos)) return false;
    if (!kimi_comm_v5_recv_ctrl(e.comm, ids, cmd.count * sizeof(uint32_t))) return false;
    e.wide_results = cmd.start_pos != 0;
#if KIMI_WIDE_COPY_ADAPTIVE
    e.copy_needs_horizon = false;
#endif
    for (uint32_t i = 0; i < cmd.count && e.wide_results; ++i) {
        if (ids[i] >= SCHED_MAX_SEQS) return false;
        auto& m = e.batch_seqs[ids[i]];
        m.copy_history_len = uint32_t(m.all_tokens.size());
        m.copy_count = 0;
        if (!(cmd.seq_id & (1u << i))) continue;
        uint32_t word;
        WideCopyPlan plan{};
        if (!kimi_comm_v5_recv_ctrl(e.comm, &word, sizeof(word)) || !WideCopyPlan::decode(word, plan) ||
            !kimi_comm_v5_recv_ctrl(e.comm, m.copy_tokens, (plan.rows - 1u) * sizeof(uint32_t))) return false;
        e.wide_commit_limit = plan.commit_limit;
#if KIMI_WIDE_COPY_ADAPTIVE
        if (plan.needs_horizon && (!e.adaptive_wide || KIMI_WIDE_COPY_FIXED_CAP)) return false;
        e.copy_needs_horizon = plan.needs_horizon;
#else
        if (plan.needs_horizon) return false;
#endif
        m.copy_count = plan.rows;
    }
    return true;
}

struct CtrlBatchAcquireHdr {
    uint64_t seed;
    float    temp;
    float    top_p;
    uint32_t n_prompt;
    uint32_t max_tokens;
};

// Lossless Draft Recycling: splices matching child chain from previous draft tree
// into current draft_tree up to budget_B, preserving strict topological order & zero duplicates!
uint32_t recycle_prev_draft_tree(const DSparkDraftTree& prev, DSparkDraftTree& cur, uint32_t budget_B) {
    if (prev.num_nodes <= 1u || cur.num_nodes == 0u || cur.num_nodes >= budget_B) return 0u;
    uint32_t B = std::min<uint32_t>(budget_B, DSPARK_MAX_TREE_NODES);
    // Find highest-prob non-root node in prev matching cur.tokens[0]
    int32_t match_u = -1;
    float best_p = -1.0f;
    for (uint32_t i = 1u; i < prev.num_nodes; i++) {
        if (prev.tokens[i] == cur.tokens[0] && prev.path_prob[i] > best_p) {
            best_p = prev.path_prob[i];
            match_u = int32_t(i);
        }
    }
    if (match_u < 0) return 0u;

    uint32_t added = 0u;
    uint32_t cur_parent = 0u;
    uint32_t prev_u = uint32_t(match_u);
    for (uint32_t hop = 0u; hop < DSPARK_BLOCK_SIZE && cur.num_nodes < B; hop++) {
        // Pick highest-prob direct child of prev_u in prev
        int32_t best_c = -1;
        float best_cp = -1.0f;
        for (uint32_t j = prev_u + 1u; j < prev.num_nodes; j++) {
            if (prev.parents[j] == int32_t(prev_u) && prev.draft_prob[j] > best_cp) {
                best_cp = prev.draft_prob[j];
                best_c = int32_t(j);
            }
        }
        if (best_c < 0) break;
        uint32_t tok = prev.tokens[best_c];
        // Check if cur_parent already has a child with tok
        int32_t existing = -1;
        for (uint32_t j = cur_parent + 1u; j < cur.num_nodes; j++) {
            if (cur.parents[j] == int32_t(cur_parent) && cur.tokens[j] == tok) {
                existing = int32_t(j);
                break;
            }
        }
        if (existing >= 0) {
            cur_parent = uint32_t(existing);
        } else {
            uint32_t nd = cur.depths[cur_parent] + 1u;
            if (nd > DSPARK_BLOCK_SIZE) break;
            uint32_t idx = cur.num_nodes++;
            cur.tokens[idx]        = tok;
            cur.parents[idx]       = int32_t(cur_parent);
            cur.depths[idx]        = nd;
            cur.ancestor_mask[idx] = cur.ancestor_mask[cur_parent] | (1u << idx);
            cur.draft_prob[idx]    = std::max(0.05f, prev.draft_prob[best_c] * 0.85f);
            cur.path_prob[idx]     = cur.path_prob[cur_parent] * cur.draft_prob[idx];
            cur.parent_top1_tok[idx] = 0xFFFFFFFFu;
            cur.parent_margin[idx]   = 0.0f;
            cur.parent_feature[idx]  = 0.0f;
            cur.parent_cal_prob[idx] = -1.0f;
            cur_parent = idx;
            added++;
        }
        prev_u = uint32_t(best_c);
    }
    return added;
}

// Strict tree topology validator (prevents OOB parent reads or cycles in Tree-KDA / Tree-MLA!)
bool validate_tree_topology(const KimiStepState& s) {
    if (s.active_rows == 0u || s.active_rows > KIMI_MAX_DECODE_M) return false;
    if (s.tree_parent[0] != -1) return false;
    for (uint32_t i = 1u; i < s.active_rows; i++) {
        if (s.tree_parent[i] < 0 || uint32_t(s.tree_parent[i]) >= i) return false;
    }
    return true;
}

// Strict pre-mutation commit validator (checks generation, bounds, path chain, and MLA staging BEFORE mutating KDA/MLA!)
bool validate_commit_args(const kimi::KimiEngine* eng, const uint32_t* idx, uint32_t count,
                          bool commit_mla_kv, bool is_continuation = false) {
    if (!eng || !idx || count == 0u || count > KIMI_MAX_DECODE_M) return false;
    if (!eng->graphs_captured) return true;
    if (!eng->has_pending_tree_commit) return false;
    uint32_t ar = eng->last_host_state.active_rows;
    if (ar == 0u || ar > KIMI_MAX_DECODE_M || count > ar) return false;
    if (!is_continuation && idx[0] != 0u) return false;
    for (uint32_t i = 0u; i < count; i++) {
        if (idx[i] >= ar) return false;
        if (i > 0u && eng->last_host_state.tree_parent[idx[i]] != int32_t(idx[i - 1u])) return false;
    }
    if (commit_mla_kv) {
        for (const auto& pool : eng->ctx_pools) {
            if (pool.staged_count < count || pool.committed_kv_len + count > eng->kv_cap) return false;
        }
    }
    return true;
}

void copy_dspark_accepted_taps(kimi::KimiEngine* eng, const uint32_t* accepted_node_indices, uint32_t count) {
    if (!eng || !eng->has_dspark_ctx() || !accepted_node_indices || count == 0u) return;
    if (eng->last_verify_tap_preproj && eng->dspark_ctx_all_bf16 && eng->dspark_acc_ctx_bf16) {
        if (eng->d_acc_path && eng->h_pinned_acc_path && count <= KIMI_MAX_DECODE_M &&
            eng->wait_h2d_pinned()) {
            for (uint32_t k = 0u; k < count; k++) eng->h_pinned_acc_path[k] = accepted_node_indices[k];
            if (cudaMemcpyAsync(eng->d_acc_path, eng->h_pinned_acc_path, count * sizeof(uint32_t),
                                cudaMemcpyHostToDevice, eng->stream_main) == cudaSuccess &&
                eng->mark_h2d_pinned(eng->stream_main)) {
                kimi::launch_c1_copy_dspark_ctx_bf16(
                    eng->dspark_ctx_all_bf16, eng->dspark_acc_ctx_bf16, eng->d_acc_path, count, eng->stream_main);
                eng->pending_dspark_taps = count;
                eng->pending_dspark_ctx_preproj = true;
                return;
            }
        }
        for (uint32_t k = 0u; k < count; k++) {
            uint32_t node = accepted_node_indices[k];
            cudaMemcpyAsync(eng->dspark_acc_ctx_bf16 + uint64_t(k) * KIMI_HIDDEN,
                            eng->dspark_ctx_all_bf16 + uint64_t(node) * KIMI_HIDDEN,
                            KIMI_HIDDEN * 2ull, cudaMemcpyDeviceToDevice, eng->stream_main);
        }
        eng->pending_dspark_taps = count;
        eng->pending_dspark_ctx_preproj = true;
        return;
    }
    if (eng->d_acc_path && eng->h_pinned_acc_path && count <= KIMI_MAX_DECODE_M &&
        eng->wait_h2d_pinned()) {
        for (uint32_t k = 0u; k < count; k++) eng->h_pinned_acc_path[k] = accepted_node_indices[k];
        if (cudaMemcpyAsync(eng->d_acc_path, eng->h_pinned_acc_path, count * sizeof(uint32_t),
                            cudaMemcpyHostToDevice, eng->stream_main) == cudaSuccess &&
            eng->mark_h2d_pinned(eng->stream_main)) {
            kimi::launch_c1_copy_dspark_taps(
                eng->dspark_taps, eng->dspark_acc_taps, eng->d_acc_path, count, eng->stream_main);
            eng->pending_dspark_taps = count;
            eng->pending_dspark_ctx_preproj = false;
            return;
        }
    }
    for (uint32_t ti = 0; ti < 5u; ti++) {
        const __nv_bfloat16* src_t = eng->dspark_taps + uint64_t(ti) * 16ull * KIMI_HIDDEN;
        __nv_bfloat16* dst_t = eng->dspark_acc_taps + uint64_t(ti) * 16ull * KIMI_HIDDEN;
        for (uint32_t k = 0; k < count; k++) {
            uint32_t node = accepted_node_indices[k];
            cudaMemcpyAsync(dst_t + uint64_t(k) * KIMI_HIDDEN,
                            src_t + uint64_t(node) * KIMI_HIDDEN,
                            KIMI_HIDDEN * 2ull, cudaMemcpyDeviceToDevice, eng->stream_main);
        }
    }
    eng->pending_dspark_taps = count;
    eng->pending_dspark_ctx_preproj = false;
}

#if KIMI_PARTIAL_TIP_CACHE
// Single-session commands share the working buffers with batch decode on every rank.
static KimiFastStatus yield_batch_mirror(kimi::KimiEngine* eng) {
    if (eng->c1_mirror_seq_id == SCHED_INVALID_SEQ) return KIMI_FAST_OK;
    const int32_t rc = eng->sync_ctrl_status(eng->flush_c1_mirror_to_sched(eng->stream_main));
    return rc == KIMI_BATCH_OK ? KIMI_FAST_OK : KIMI_FAST_ERR_CUDA;
}
#endif

// Commits Log-Structured Tree-KDA (replays accepted_path onto S_root!) + Conv + ctx_v6 MLA+DSA + DSpark taps!
// `keep_staged=true` preserves staged_*_count & has_pending_tree_commit for exact 256-boundary split-commit!
KimiFastStatus exec_commit_local(kimi::KimiEngine* eng, const uint32_t* accepted_node_indices,
                                 uint32_t count, bool commit_mla_kv,
                                 bool keep_staged = false, bool is_continuation = false,
                                 bool copy_dspark_taps = true,
                                 cudaStream_t commit_st = nullptr) {
    eng->touch_c1_draft_work();
    if (!validate_commit_args(eng, accepted_node_indices, count, commit_mla_kv, is_continuation)) {
        return KIMI_FAST_ERR_INVALID_ARG;
    }
    // Never commit KDA/KV state from a pass whose AttnRes launch failed (e.g. dynamic M=1 verify).
    if (kimi::attn_res_take_launch_error() != cudaSuccess) return KIMI_FAST_ERR_CUDA;
    if (!eng->graphs_captured) return KIMI_FAST_OK;
    cudaStream_t st = commit_st ? commit_st : eng->stream_main;
    if (st == eng->stream_main && !eng->wait_pending_side_commit(eng->stream_main)) {
        return KIMI_FAST_ERR_CUDA;
    }
    KimiStepState cs = eng->last_host_state;
    cs.accepted_count = count;
    for (uint32_t i = 0; i < count; i++) cs.accepted_path[i] = accepted_node_indices[i];
    if (commit_mla_kv) {
        // Prevalidate EVERY MLA pool's capacity & staged indices BEFORE queuing any mutating KDA commit!
        uint32_t seen_mask = 0u;
        for (uint32_t i = 0u; i < count; i++) {
            uint32_t node = accepted_node_indices[i];
            if (node >= CTX_V6_MAX_TREE_M) return KIMI_FAST_ERR_INVALID_ARG;
            uint32_t bit = 1u << node;
            if (seen_mask & bit) return KIMI_FAST_ERR_INVALID_ARG;
            seen_mask |= bit;
        }
        for (const auto& pool : eng->ctx_pools) {
            uint32_t sl = (pool.staged_count < CTX_V6_MAX_TREE_M) ? pool.staged_count : CTX_V6_MAX_TREE_M;
            if (sl == 0u || count > sl) return KIMI_FAST_ERR_INVALID_ARG;
            for (uint32_t i = 0u; i < count; i++) {
                if (accepted_node_indices[i] >= sl) return KIMI_FAST_ERR_INVALID_ARG;
            }
            KimiFastStatus cap_st = ctx_v6_check_capacity(&pool, count);
            if (cap_st != KIMI_FAST_OK) return cap_st;
        }
    }
    if (!eng->upload_step_state_on(cs, st, nullptr, true)) return KIMI_FAST_ERR_CUDA;
    const size_t n_kda = eng->kda_states.size();
    bool kda_strided = (n_kda >= 2u);
    uint64_t kda_stride = 0ull;
    if (kda_strided) {
        const uint8_t* s0 = reinterpret_cast<const uint8_t*>(eng->kda_states[0]);
        const uint8_t* l0 = reinterpret_cast<const uint8_t*>(eng->kda_tree_logs[0]);
        const uint8_t* c0 = reinterpret_cast<const uint8_t*>(eng->conv_hist[0]);
        const uint8_t* ct0 = reinterpret_cast<const uint8_t*>(eng->conv_tree_hist[0]);
        const uint8_t* s1 = reinterpret_cast<const uint8_t*>(eng->kda_states[1]);
        if (s1 > s0) {
            kda_stride = static_cast<uint64_t>(s1 - s0);
            for (size_t i = 1u; i < n_kda; i++) {
                if (reinterpret_cast<const uint8_t*>(eng->kda_states[i])     != s0  + i * kda_stride ||
                    reinterpret_cast<const uint8_t*>(eng->kda_tree_logs[i])  != l0  + i * kda_stride ||
                    reinterpret_cast<const uint8_t*>(eng->conv_hist[i])      != c0  + i * kda_stride ||
                    reinterpret_cast<const uint8_t*>(eng->conv_tree_hist[i]) != ct0 + i * kda_stride) {
                    kda_strided = false;
                    break;
                }
            }
        } else {
            kda_strided = false;
        }
    }
    if (kda_strided) {
        if (kimi::launch_kda_commit_log_multi(
                eng->kda_tree_logs[0], eng->kda_states[0],
                eng->conv_tree_hist[0], eng->conv_hist[0],
                kda_stride, static_cast<uint32_t>(n_kda),
                eng->d_state, st) != cudaSuccess) {
            eng->has_pending_tree_commit = false;
            return KIMI_FAST_ERR_CUDA;
        }
    } else {
        for (size_t i = 0; i < n_kda; i++) {
            if (kimi::launch_kda_commit_log(eng->kda_tree_logs[i], eng->kda_states[i],
                                            eng->d_state, st,
                                            eng->conv_tree_hist[i], eng->conv_hist[i]) != cudaSuccess) {
                eng->has_pending_tree_commit = false;
                return KIMI_FAST_ERR_CUDA;
            }
        }
    }
    if (commit_mla_kv && !eng->ctx_pools.empty()) {
        const uint32_t n_mla = static_cast<uint32_t>(eng->ctx_pools.size());
        const bool skip_bounds = (!keep_staged &&
                                  eng->ctx_pools[0].committed_kv_len + count <= KIMI_IDX_KEEP);
        if (!keep_staged) {
            KimiFastStatus rc = ctx_v6_commit_tree_path_multi(
                eng->ctx_pools.data(), n_mla, accepted_node_indices, count,
                skip_bounds ? 1u : 0u, st);
            if (rc != KIMI_FAST_OK) {
                eng->has_pending_tree_commit = false;
                return rc;
            }
            if (skip_bounds) {
                for (uint32_t i = 0u; i < n_mla; i++) eng->dsa_bounds_dirty[i] = true;
            }
        } else {
            for (size_t i = 0; i < eng->ctx_pools.size(); i++) {
                auto& pool = eng->ctx_pools[i];
                uint32_t saved_sm = pool.staged_mla_count;
                uint32_t saved_sd = pool.staged_dsa_count;
                uint32_t saved_sc = pool.staged_count;
                KimiFastStatus rc = ctx_v6_commit_tree_path(
                    &pool, accepted_node_indices, count, 0u, st);
                if (rc != KIMI_FAST_OK) {
                    eng->has_pending_tree_commit = false;
                    return rc;
                }
                pool.staged_mla_count = saved_sm;
                pool.staged_dsa_count = saved_sd;
                pool.staged_count     = saved_sc;
            }
        }
    }
    if (!keep_staged) {
        eng->has_pending_tree_commit = false;
    }
    if (copy_dspark_taps && !keep_staged) {
        copy_dspark_accepted_taps(eng, accepted_node_indices, count);
    }
    return KIMI_FAST_OK;
}

#if KIMI_SPEC_STEP_LOG > 0
// P2STEP: per-step draft facts; P2TREE: the verified tree, accepted path and committed tokens (measure/ scripts).
// Rank 0 only, at most KIMI_SPEC_STEP_LOG steps per process. passes: 0 = no DSpark candidate (SAM bypass).
struct SpecStepTrace {
    uint32_t cand_passes = 0u, cand_nodes = 0u;
#if KIMI_TREE_DEEP_CHAIN
    uint32_t continuation_nodes = 0u, survived = 0u;
    double continuation_us = 0.;
#endif
    float    root_p1 = -1.0f, root_p2 = -1.0f;
    double   draft_us = 0.0;
};
SpecStepTrace g_spec_trace;

void trace_spec_candidate(const DSparkDraftTree& t, double draft_us) {
    auto& tr = g_spec_trace;
    tr.cand_passes = t.beam_passes_used;
    tr.cand_nodes  = t.num_nodes;
    tr.root_p1 = tr.root_p2 = -1.0f;
    for (uint32_t i = 1u; i < t.num_nodes && i < DSPARK_MAX_TREE_NODES; i++) {
        if (t.parents[i] != 0) continue;
        const float p = t.draft_prob[i];
        if (p > tr.root_p1) {
            tr.root_p2 = tr.root_p1;
            tr.root_p1 = p;
        } else if (p > tr.root_p2) {
            tr.root_p2 = p;
        }
    }
    tr.draft_us = draft_us;
}

// P2IRLS: the acceptance estimator this sequence drafts with, printed whenever it has refitted (and once at its
// first traced step), so a converged fit can be read off a representative run.
void trace_spec_estimator(const KimiStepState* hs, const DSparkAcceptanceEstimator* est) {
    static uint32_t last_seq = 0xFFFFFFFFu, last_refits = 0xFFFFFFFFu;
    if (!est || kimi::g_spec_step_log_steps >= uint64_t(KIMI_SPEC_STEP_LOG)) return;
    if (hs->seq_id == last_seq && est->refits == last_refits) return;
    last_seq    = hs->seq_id;
    last_refits = est->refits;
    std::fprintf(stderr,
                 "P2IRLS seq=%u kv=%u refits=%u obs=%u slope=%.5f b=%.5f,%.5f,%.5f,%.5f,%.5f "
                 "n=%.1f,%.1f,%.1f,%.1f,%.1f\n",
                 hs->seq_id, hs->kv_len, est->refits, est->total_observations, est->slope, est->intercepts[0],
                 est->intercepts[1], est->intercepts[2], est->intercepts[3], est->intercepts[4], est->counts[0],
                 est->counts[1], est->counts[2], est->counts[3], est->counts[4]);
}

// P2WIDE: one line per copy proposal of more than 16 rows for a sequence stepped alone, from its own budget of
// KIMI_SPEC_STEP_LOG lines. gate=open|off: a wide step ran (bet = rows proposed, rows = rows verified after the page /
// budget limit, out = tokens it emitted, elapsed_us = host time of the batched forward); gate=hold: the gate kept the
// proposal narrow and the ordinary step ran instead (route=c1 prints its own P2STEP line). kv is the root position as
// in P2STEP; src and match are the gate's inputs (index: tokens the tail shares with the source, sam: SAM match
// length). route=c1: the only active sequence (exec_isolated_copy / the C=1 path); route=batched: one stepped
// sequence while others are active (exec_batched_forward_v8 with one sequence).
uint64_t g_wide_trace_lines = 0u;

void trace_wide_copy(uint32_t sid, uint32_t kv, const kimi::spec_boost::CopyBet& bet, uint32_t rows, uint32_t out,
                     double elapsed_us, const char* route) {
    if (g_wide_trace_lines >= uint64_t(KIMI_SPEC_STEP_LOG)) return;
    const unsigned long long n = g_wide_trace_lines++;
    const long long t_us = std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    const char* src = bet.source == kimi::spec_boost::CopyBet::index ? "index" :
                      bet.source == kimi::spec_boost::CopyBet::sam ? "sam" : "none";
    const char* gate = bet.held ? "hold" : (kimi::kWideCopyGate ? "open" : "off");
    std::fprintf(stderr, "P2WIDE n=%llu seq=%u kv=%u t_us=%lld src=%s match=%u bet=%u rows=%u out=%u elapsed_us=%.0f "
#if KIMI_WIDE_COPY_ADAPTIVE
                 "gate=%s route=%s cap=%u J=%.7f Jn=%.7f\n",
#else
                 "gate=%s route=%s\n",
#endif
                 n, sid, kv, t_us, src, bet.match, bet.rows, rows, out, elapsed_us, gate, route
#if KIMI_WIDE_COPY_ADAPTIVE
                 , bet.cap, bet.rate, bet.narrow
#endif
    );
}

// Rank 0, before an ordinary step: a proposal the gate held at this history length gets its P2WIDE line.
void trace_wide_hold(const kimi::KimiEngine* eng, uint32_t sid, uint32_t kv, const char* route) {
    const auto& m = eng->batch_seqs[sid];
    if (eng->cfg.rank == 0u && m.copy_bet.held && m.copy_history_len == m.all_tokens.size())
        trace_wide_copy(sid, kv, m.copy_bet, 0u, 0u, 0.0, route);
}

// Rank 0, the batched route with one stepped sequence while others are active (wide_results is set only then): the
// wide copy it verifies, or the proposal the gate held, gets its P2WIDE line. copy_rows() caches its answer per history
// length, so asking here first changes nothing the step decides.
int32_t exec_batched_traced(kimi::KimiEngine* eng, uint32_t sid, KimiBatchSeqResult* dst) {
    const auto& m = eng->batch_seqs[sid];
    uint32_t rows = eng->copy_rows(sid, SCHED_MAX_BATCH_ROWS);
    if (!rows) {
        if (!m.all_tokens.empty()) trace_wide_hold(eng, sid, uint32_t(m.all_tokens.size() - 1u), "batched");
        return eng->exec_batched_forward_v8(&sid, 1, dst);
    }
    const uint32_t kv = uint32_t(m.all_tokens.size() - 1u);
    const auto t0 = std::chrono::steady_clock::now();
    const int32_t rc = eng->exec_batched_forward_v8(&sid, 1, dst);
#if KIMI_WIDE_COPY_ADAPTIVE
    if (eng->adaptive_wide) rows = m.copy_count;
    if (!rows) {
        trace_wide_copy(sid, kv, m.copy_bet, 0, 0, 0, "batched");
        return rc;
    }
#endif
    trace_wide_copy(sid, kv, m.copy_bet, rows, rc == KIMI_BATCH_OK ? dst->num_tokens : 0u,
                    std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count(), "batched");
    return rc;
}

void trace_spec_step(
#if KIMI_TREE_D2_SIBLING
                     uint32_t sibling_plus_one,
#endif
                     const KimiStepState* hs, const DSparkDraftTree& t, const uint32_t* acc_draft,
                     const uint32_t* acc_path, uint32_t n_draft, uint32_t total_out, uint32_t bonus,
                     uint32_t sam_bypassed, const SamFuseStats& sam) {
    auto& tr = g_spec_trace;
    if (kimi::g_spec_step_log_steps < uint64_t(KIMI_SPEC_STEP_LOG)) {
#if KIMI_TREE_D2_SIBLING
        const uint32_t d2_row = kimi::dspark::d2_verified_row(t, sibling_plus_one);
#endif
        const unsigned long long n = kimi::g_spec_step_log_steps++;
        const long long t_us = std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
        std::fprintf(stderr,
                     "P2STEP n=%llu seq=%u kv=%u t_us=%lld passes=%u p1=%.4f p2=%.4f cand=%u rows=%u nacc=%u out=%u "
#if KIMI_TREE_DEEP_CHAIN
                     "survived=%u cont_nodes=%u cont_us=%.0f depth=%u "
#endif
                     "bypass=%u sam=%u draft_us=%.0f"
#if KIMI_TREE_D2_SIBLING
                     " d2_reserved=%u d2_verified=%u d2_rescue=%u"
#endif
                     "\n",
                     n, hs->seq_id, hs->kv_len, t_us, tr.cand_passes, tr.root_p1, tr.root_p2, tr.cand_nodes,
                     t.num_nodes, n_draft, total_out,
#if KIMI_TREE_DEEP_CHAIN
                     tr.survived, tr.continuation_nodes, tr.continuation_us, *std::max_element(t.depths, t.depths + t.num_nodes),
#endif
                     sam_bypassed, sam.sam_nodes_added, tr.draft_us
#if KIMI_TREE_D2_SIBLING
                     , unsigned(sibling_plus_one != 0u), unsigned(d2_row != 0u),
                     unsigned(d2_row != 0u && n_draft >= 2u && acc_path[2] == d2_row)
#endif
                     );
        const uint32_t nodes = std::min<uint32_t>(t.num_nodes, DSPARK_MAX_TREE_NODES);
        char buf[2048];
        int len = std::snprintf(buf, sizeof(buf), "P2TREE n=%llu seq=%u kv=%u sammask=0x%x", n, hs->seq_id,
                                hs->kv_len, sam_bypassed ? 0xFFFFFFFFu : sam.sam_node_mask);
        const auto room = [&]() { return (len > 0 && size_t(len) < sizeof(buf)) ? sizeof(buf) - size_t(len) : 0u; };
        for (uint32_t i = 0u; i < nodes && room(); i++) {
            len += std::snprintf(buf + len, room(), i ? ",%u" : " tok=%u", t.tokens[i]);
        }
        for (uint32_t i = 0u; i < nodes && room(); i++) {
            len += std::snprintf(buf + len, room(), i ? ",%d" : " par=%d", t.parents[i]);
        }
        for (uint32_t i = 0u; i < nodes && room(); i++) {
            len += std::snprintf(buf + len, room(), i ? ",%.4f" : " pp=%.4f", double(t.path_prob[i]));
        }
        for (uint32_t i = 0u; i <= n_draft && i < KIMI_MAX_DECODE_M && room(); i++) {
            len += std::snprintf(buf + len, room(), i ? ",%u" : " acc=%u", acc_path[i]);
        }
        if (room()) len += std::snprintf(buf + len, room(), " commit=%u", hs->tokens[0]);
        for (uint32_t i = 0u; i < n_draft && i + 1u < total_out && room(); i++) {
            len += std::snprintf(buf + len, room(), ",%u", acc_draft[i]);
        }
        if (room()) len += std::snprintf(buf + len, room(), " bonus=%u", bonus);
        if (room()) std::fprintf(stderr, "%s\n", buf);
    }
#if KIMI_TREE_DEEP_CHAIN
    tr.survived = tr.continuation_nodes = 0u;
    tr.continuation_us = 0.;
#endif
    tr.cand_passes = tr.cand_nodes = 0u;
    tr.root_p1 = tr.root_p2 = -1.0f;
    tr.draft_us = 0.0;
}
#endif

static inline float recompute_expected_accepted(DSparkDraftTree& t) {
    float exp_acc = 0.0f;
    for (uint32_t i = 1u; i < t.num_nodes; i++) {
        exp_acc += t.path_prob[i];
    }
    t.expected_accepted = exp_acc;
    return exp_acc;
}

static inline bool trim_draft_tree(DSparkDraftTree& t, uint32_t max_nodes) {
    if (max_nodes >= 1u && t.num_nodes > max_nodes) {
        t.num_nodes = max_nodes;
        recompute_expected_accepted(t);
        return true;
    }
    return false;
}

// Zero-GPU SAM bypass: runs locally on every rank unless rank-zero tree broadcast debugging is on.
static KimiFastStatus c1_try_sam_bypass(kimi::KimiEngine* eng, const KimiStepState* host_state,
                                        const uint32_t* h_tail, uint32_t h_len, uint32_t spec_cap,
                                        uint32_t greedy_flag, KimiStepState& eff_state,
                                        DSparkDraftTree& draft_tree, SamFuseStats& sam_stats,
                                        uint32_t& sam_bypassed) {
    const bool use_local_sam = !eng->debug_bcast_tree;
    const uint32_t sam_cap = std::min<uint32_t>(spec_cap, 8u);
    if (use_local_sam || !eng->has_ctrl || eng->cfg.rank == 0u) {
        KimiFastStatus brc = sam_grace_try_bypass(
            eng->c1_sam(), h_tail, h_len, host_state->tokens[0], host_state->kv_len,
            sam_cap, greedy_flag, &draft_tree, &eff_state, &sam_stats, &sam_bypassed);
        if (brc != KIMI_FAST_OK) sam_bypassed = 0u;
        if (sam_bypassed) {
            // Exact-match trees carry the suffix match confidence in step_conf.
            const bool static_buckets = !(eng->graphs_captured && !eng->ctx_pools.empty() &&
                                          host_state->kv_len >= KIMI_IDX_KEEP);
            const auto budget = eng->choose_verify_budget(draft_tree, true, sam_cap, static_buckets,
                                                          eng->edv_max_u > 0u, host_state->kv_len);
#if KIMI_STEP_TRACE
            if (kimi::trace::active()) kimi::trace::state().c1.path = kimi::trace::kPathSam;
#endif
            if (trim_draft_tree(draft_tree, budget)) {
                if (spec_boost_sync_step_state(&draft_tree, greedy_flag, &eff_state) != KIMI_FAST_OK) {
                    sam_bypassed = 0u;
                }
            }
        }
        if (!use_local_sam && eng->has_ctrl) {
            uint8_t sam_mode = sam_bypassed ? 1u : 0u;
            if (kimi_comm_v5_bcast_ctrl(eng->comm, &sam_mode, sizeof(sam_mode)) == 0) {
                return KIMI_FAST_ERR_RDMA;
            }
            if (sam_mode != 0u &&
                kimi_comm_v5_bcast_ctrl(eng->comm, &draft_tree, sizeof(draft_tree)) == 0) {
                return KIMI_FAST_ERR_RDMA;
            }
        }
    } else {
        uint8_t sam_mode = 0u;
        if (kimi_comm_v5_recv_ctrl(eng->comm, &sam_mode, sizeof(sam_mode)) == 0) {
            return KIMI_FAST_ERR_RDMA;
        }
        sam_bypassed = (sam_mode != 0u) ? 1u : 0u;
        if (sam_bypassed) {
            if (kimi_comm_v5_recv_ctrl(eng->comm, &draft_tree, sizeof(draft_tree)) == 0) {
                return KIMI_FAST_ERR_RDMA;
            }
            KimiFastStatus ssrc = spec_boost_sync_step_state(&draft_tree, greedy_flag, &eff_state);
            if (ssrc != KIMI_FAST_OK) return ssrc;
        }
    }
    if (sam_bypassed && eng->pending_dspark_taps > 0u) {
        uint32_t flush_pos = (host_state->kv_len >= eng->pending_dspark_taps)
            ? (host_state->kv_len - eng->pending_dspark_taps) : 0u;
        KimiFastStatus frc = eng->flush_pending_dspark_taps(flush_pos, eng->stream_main);
        if (frc != KIMI_FAST_OK) return frc;
    }
    return KIMI_FAST_OK;
}

// GPU DSpark candidate tree (spec_cap nodes). At T > 0 the builder couples its ranking with the
// target's Philox Gumbel draws (draft-only, verification unchanged).
static KimiFastStatus c1_dspark_candidate_tree(kimi::KimiEngine* eng, const KimiStepState* host_state,
                                               uint32_t spec_cap, bool is_gumbel,
                                               KimiStepState& eff_state, DSparkDraftTree& draft_tree) {
    const __nv_bfloat16* tap_ptrs[5];
    for (uint32_t ti = 0; ti < 5u; ti++) {
        tap_ptrs[ti] = eng->dspark_acc_taps + uint64_t(ti) * 16ull * KIMI_HIDDEN;
    }
    DSparkDraftConfig step_cfg = eng->dspark_cfg;
    step_cfg.budget_B    = spec_cap;
    step_cfg.verify_mode = is_gumbel ? DSPARK_VERIFY_GUMBEL_MAX : DSPARK_VERIFY_GREEDY;
    step_cfg.temperature = eng->sampling_temp;
    step_cfg.seed        = eng->sampling_seed;
    step_cfg.step_pos    = host_state->kv_len;
    step_cfg.adaptive    = 1u;
    step_cfg.acceptance_est = eng->c1_irls;
    KimiFastStatus drc = KIMI_FAST_OK;
    if (eng->pending_dspark_ctx_preproj && eng->pending_dspark_taps > 0u) {
        drc = dspark_tree_draft_step_ctx_bf16(
            eng->dspark_ctx, eng->dspark_acc_ctx_bf16, eng->pending_dspark_taps,
            host_state->kv_len, host_state->tokens[0],
            &step_cfg, &eff_state, &draft_tree, nullptr, eng->stream_main);
    } else {
        drc = dspark_tree_draft_step_5ptrs(
            eng->dspark_ctx, tap_ptrs, eng->pending_dspark_taps,
            host_state->kv_len, host_state->tokens[0],
            &step_cfg, &eff_state, &draft_tree, nullptr, eng->stream_main);
    }
    if (drc != KIMI_FAST_OK) return drc;
    eng->pending_dspark_taps = 0u;
    eng->pending_dspark_ctx_preproj = false;
    return KIMI_FAST_OK;
}

// Rank-identical refinement of the candidate tree: confidence-driven budget trim, draft recycling
// into the freed rows, SAM / Skeleton fusion, then the hard spec_cap trim.
static KimiFastStatus c1_refine_draft_tree(kimi::KimiEngine* eng, const uint32_t* h_tail, uint32_t h_len,
                                           uint32_t spec_cap, uint32_t greedy_flag, bool static_buckets,
                                           uint32_t kv_len, KimiStepState& eff_state, DSparkDraftTree& draft_tree,
                                           SamFuseStats& sam_stats, bool& out_changed) {
    const uint32_t orig_nodes = draft_tree.num_nodes;
    const bool confidence_head = eng->dspark.conf_w && eng->dspark.conf_b;
    auto eff_budget = eng->choose_verify_budget(draft_tree, confidence_head, spec_cap, static_buckets,
                                                      eng->edv_max_u > 0u, kv_len);
#if !KIMI_POLICY_FILE && !KIMI_HORIZON_CTX_BANDS
    if (!eng->turbo && !eng->edv_max_u && greedy_flag && static_buckets && confidence_head &&
        spec_cap>=2u && spec_cap<=12u && draft_tree.root_kv_len<=KIMI_IDX_KEEP-spec_cap) {
        bool used=false;
        eff_budget=kimi::ast_rate::width(draft_tree,spec_cap,eff_budget,&used);
#if KIMI_STEP_TRACE
        if (used && kimi::trace::active()) {
            kimi::spec_boost::SpecHorizonPolicy policy{};
            policy.static_buckets=static_buckets;
            kimi::trace_note_horizon(draft_tree,true,false,policy,eff_budget,0xffu);
            auto& capture=kimi::trace::state().c1;
            capture.flags|=kimi::trace::kFlagRateTable;
            capture.j_chosen=kimi::ast_rate::trace_rate(draft_tree,eff_budget);
            capture.j_default=kimi::ast_rate::trace_rate(draft_tree,policy.default_rows);
        }
#endif
    }
#endif
    const bool dyn_trimmed = trim_draft_tree(draft_tree, eff_budget);
    uint32_t recycled = 0u;
    if (eng->has_prev_draft_tree && draft_tree.num_nodes < eff_budget) {
        recycled = recycle_prev_draft_tree(eng->prev_draft_tree, draft_tree, eff_budget);
    }
    const DSparkDraftTree pre_fuse = draft_tree;
    if (eng->c1_sam() && h_len > 0u) {
        sam_grace_fuse_tree(eng->c1_sam(), h_tail, h_len, eff_budget, greedy_flag,
                            &draft_tree, nullptr, &sam_stats);
    }
    const bool trimmed = trim_draft_tree(draft_tree, spec_cap);
#if KIMI_STEP_TRACE
    if (kimi::trace::active()) {
        auto& c = kimi::trace::state().c1;
        c.recycled = uint8_t(recycled);
        c.sam_nodes = uint8_t(sam_stats.sam_nodes_added);
    }
#endif
    out_changed = trimmed || dyn_trimmed || recycled > 0u || sam_stats.sam_nodes_added > 0u ||
                  sam_stats.stitched_nodes > 0u || draft_tree.num_nodes != orig_nodes;
    kimi::spec_boost::clamp_sam_stats_to_tree(pre_fuse, draft_tree, sam_stats);
    if (!out_changed) return KIMI_FAST_OK;
    recompute_expected_accepted(draft_tree);
    return spec_boost_sync_step_state(&draft_tree, greedy_flag, &eff_state);
}

#if KIMI_TREE_DEEP_CHAIN
static bool c1_share_tree(kimi::KimiEngine* eng, DSparkDraftTree& tree) {
    return !eng->debug_bcast_tree || !eng->has_ctrl || (eng->cfg.rank == 0u ?
        kimi_comm_v5_bcast_ctrl(eng->comm, &tree, sizeof(tree)) :
        kimi_comm_v5_recv_ctrl(eng->comm, &tree, sizeof(tree))) != 0;
}

static KimiFastStatus c1_try_continuation(kimi::KimiEngine* eng, const DSparkDraftTree& first, uint32_t cap,
                                          DSparkDraftTree& incumbent, KimiStepState& state, SamFuseStats& sam) {
    using namespace kimi::spec_boost;
    const bool buckets = !(eng->graphs_captured && !eng->ctx_pools.empty() && state.kv_len >= KIMI_IDX_KEEP);
    const uint32_t block = eng->dspark.block_size ? eng->dspark.block_size : DSPARK_BLOCK_SIZE;
    if (buckets) cap = std::min(cap, KIMI_ROUTED_FUSE_MAX_ROWS);
    if (cap <= block + 1u || eng->dspark_cfg.depth_D < block) return KIMI_FAST_OK;
    const auto depth = std::min({cap - 1u, eng->deep_depth, 2u * block});
    if (depth <= block) return KIMI_FAST_OK;
    DSparkDraftTree chain{};
    const bool decide = !eng->debug_bcast_tree || !eng->has_ctrl || eng->cfg.rank == 0u;
    if (decide) {
        const bool survived = kimi::dspark::deep_chain_prefix(first, block, *eng->deep_fit, eng->deep_survival, chain);
#if KIMI_SPEC_STEP_LOG > 0
        g_spec_trace.survived = survived;
#endif
        if (!survived || !continuation_pays(incumbent, chain, depth, buckets)) chain.num_nodes = 0u;
    }
    if (!c1_share_tree(eng, chain)) return KIMI_FAST_ERR_RDMA;
    if (!chain.num_nodes) return KIMI_FAST_OK;
#if KIMI_SPEC_STEP_LOG > 0
    const auto started = std::chrono::steady_clock::now();
#endif
    auto rc = kimi::dspark::continue_chain(eng->dspark_ctx, *eng->deep_fit, depth, chain, eng->stream_main);
    if (rc != KIMI_FAST_OK) return rc;
#if KIMI_SPEC_STEP_LOG > 0
    g_spec_trace.continuation_nodes = chain.num_nodes;
    g_spec_trace.continuation_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - started).count();
    g_spec_trace.draft_us += g_spec_trace.continuation_us;
#endif
    if (decide) chain.num_nodes = spec_horizon_continuation(incumbent, chain, block, buckets);
    if (!c1_share_tree(eng, chain)) return KIMI_FAST_ERR_RDMA;
    if (!chain.num_nodes) return KIMI_FAST_OK;
    recompute_expected_accepted(chain);
    incumbent = chain;
    eng->deep_verify = true;
    kimi::dspark::expect_continuation_taps(eng->dspark_ctx);
    sam = {};
    return spec_boost_sync_step_state(&incumbent, 1u, &state);
}
#endif

// Builds the C=1 speculative tree (SAM bypass or DSpark candidate + refinement) identically on
// every rank, or on rank 0 with a broadcast when tree-broadcast debugging is enabled.
static KimiFastStatus c1_build_spec_draft(kimi::KimiEngine* eng, const KimiStepState* host_state,
#if KIMI_TREE_DEEP_CHAIN
                                          uint32_t deep_cap,
#endif
                                          uint32_t spec_cap, bool is_gumbel,
                                          KimiStepState& eff_state, DSparkDraftTree& draft_tree,
                                          SamFuseStats& sam_stats, uint32_t& sam_bypassed,
                                          double* out_draft_ms) {
    const uint32_t greedy_flag = is_gumbel ? 0u : 1u;
    auto td0 = eng->timing_on ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    uint32_t h_len = 0u;
    const uint32_t* h_tail = eng->c1_history().tail(64u, &h_len);
    const bool use_local_sam = !eng->debug_bcast_tree;

    if (eng->c1_sam() && eng->sam_bypass_enabled && h_len > 0u) {
        KimiFastStatus brc = c1_try_sam_bypass(eng, host_state, h_tail, h_len, spec_cap, greedy_flag,
                                               eff_state, draft_tree, sam_stats, sam_bypassed);
        if (brc != KIMI_FAST_OK) return brc;
    }

    if (!sam_bypassed) {
#if KIMI_SPEC_STEP_LOG > 0
        const auto tc0 = std::chrono::steady_clock::now();
#endif
        KimiFastStatus drc = c1_dspark_candidate_tree(eng, host_state, spec_cap, is_gumbel, eff_state, draft_tree);
        if (drc != KIMI_FAST_OK) return drc;
#if KIMI_SPEC_STEP_LOG > 0
        if (eng->cfg.rank == 0u) {
            trace_spec_candidate(draft_tree, std::chrono::duration<double, std::micro>(
                std::chrono::steady_clock::now() - tc0).count());
        }
#endif
#if KIMI_TREE_DEEP_CHAIN
        const DSparkDraftTree first = draft_tree;
#endif
        if (use_local_sam || !eng->has_ctrl || eng->cfg.rank == 0u) {
            bool changed = false;
            const bool static_buckets = !(eng->graphs_captured && !eng->ctx_pools.empty() &&
                                          host_state->kv_len >= KIMI_IDX_KEEP);
            KimiFastStatus rrc = c1_refine_draft_tree(eng, h_tail, h_len, spec_cap, greedy_flag, static_buckets,
                                                      host_state->kv_len, eff_state, draft_tree, sam_stats, changed);
            if (rrc != KIMI_FAST_OK) return rrc;
            if (!use_local_sam && eng->has_ctrl) {
                uint8_t tree_ov = (eng->debug_bcast_tree || changed) ? 1u : 0u;
                if (kimi_comm_v5_bcast_ctrl(eng->comm, &tree_ov, sizeof(tree_ov)) == 0) {
                    return KIMI_FAST_ERR_RDMA;
                }
                if (tree_ov != 0u) {
                    if (kimi_comm_v5_bcast_ctrl(eng->comm, &draft_tree, sizeof(draft_tree)) == 0 ||
                        kimi_comm_v5_bcast_ctrl(eng->comm, &sam_stats.sam_node_mask, sizeof(sam_stats.sam_node_mask)) == 0) {
                        return KIMI_FAST_ERR_RDMA;
                    }
                }
            }
        } else {
            uint8_t tree_ov = 0u;
            if (kimi_comm_v5_recv_ctrl(eng->comm, &tree_ov, sizeof(tree_ov)) == 0) {
                return KIMI_FAST_ERR_RDMA;
            }
            if (tree_ov != 0u) {
                if (kimi_comm_v5_recv_ctrl(eng->comm, &draft_tree, sizeof(draft_tree)) == 0 ||
                    kimi_comm_v5_recv_ctrl(eng->comm, &sam_stats.sam_node_mask, sizeof(sam_stats.sam_node_mask)) == 0) {
                    return KIMI_FAST_ERR_RDMA;
                }
                KimiFastStatus ssrc = spec_boost_sync_step_state(&draft_tree, greedy_flag, &eff_state);
                if (ssrc != KIMI_FAST_OK) return ssrc;
            }
        }
#if KIMI_TREE_DEEP_CHAIN
        if (deep_cap && eng->deep_fit) {
            drc = c1_try_continuation(eng, first, deep_cap, draft_tree, eff_state, sam_stats);
            if (drc != KIMI_FAST_OK) return drc;
        }
#endif
    }

    eff_state.seq_id   = host_state->seq_id;
    eff_state.step_seq = host_state->step_seq;
    eng->prev_draft_tree = draft_tree;
    eng->has_prev_draft_tree = true;
    if (out_draft_ms && eng->timing_on) {
        *out_draft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
    }
    return KIMI_FAST_OK;
}

// The decode/prefill recorders cannot return per-launch AttnRes errors, so the launcher latches
// the first one. Fail the step closed if any launch_attn_res_norm call inside `pass` failed.
extern "C++" {
template <class Pass>
static KimiFastStatus run_ares_checked(Pass&& pass) {
    (void)kimi::attn_res_take_launch_error();  // drop errors latched before this step
    const KimiFastStatus rc = pass();
    const cudaError_t ares_err = kimi::attn_res_take_launch_error();
    return (rc == KIMI_FAST_OK && ares_err != cudaSuccess) ? KIMI_FAST_ERR_CUDA : rc;
}

// A failed verify (including a latched AttnRes launch error) must not leave a commit pending:
// drop the pending tree commit, staged rows and in-place marker so a later commit fails closed.
template <bool SingleStep = false, class Pass>
static KimiFastStatus run_verify_ares_checked(kimi::KimiEngine* eng, Pass&& pass, bool verify_command = false) {
    KimiFastStatus rc = run_ares_checked(pass);
#if KIMI_L2_PF_WIDE && KIMI_L2_PF_WIDE_CHECK
    if (verify_command && !eng->l2_check_report(false, rc == KIMI_FAST_OK)) rc = KIMI_FAST_ERR_CUDA;
#endif
#if !KIMI_MOE_DOWN_PIPELINED_CHECK
    (void)verify_command;
#endif
#if KIMI_DSPARK_SHORTLIST_MERGE_CHECK
    // Batch verifies report once at the outer step boundary.
    if constexpr (SingleStep) {
        if (rc == KIMI_FAST_OK && eng->graphs_captured) rc = eng->shortlist_check_report(false);
    }
#endif
#if KIMI_MOE_DOWN_PIPELINED_CHECK
    if (verify_command) {
        // report synchronizes the follower stream and votes once for every CTRL_VERIFY.
        if (!eng->report_pipeline(false, rc == KIMI_FAST_OK) && rc == KIMI_FAST_OK)
            rc = KIMI_FAST_ERR_CUDA;
    }
#endif
#if KIMI_TURBO_CONTROL_VETO
    if constexpr (SingleStep) {
        if (rc == KIMI_FAST_OK && eng->turbo && eng->last_verify_inplace)
            eng->single_veto.commit(eng->single_veto.limit, eng->veto_stats);
    }
#endif
    if (rc != KIMI_FAST_OK) {
        eng->has_pending_tree_commit = false;
        eng->last_verify_inplace = false;
        eng->last_verify_tap_preproj = false;
        for (auto& pool : eng->ctx_pools) {
            pool.staged_mla_count = 0u;
            pool.staged_dsa_count = 0u;
            pool.staged_count     = 0u;
        }
    }
    return rc;
}
}  // extern "C++"

static void stage_pending_c1_irls(kimi::KimiEngine* eng, const DSparkDraftTree& draft_tree,
                                  const uint32_t* acc_draft, const uint32_t* acc_path,
                                  uint32_t n_draft, uint32_t bonus, uint32_t sam_node_mask) {
    if (!eng || !eng->dspark_ctx) return;
    auto& p = eng->pending_c1_irls;
    p.valid         = true;
    p.est           = eng->c1_irls;
    p.tree          = draft_tree;
    p.n_draft       = n_draft;
    p.bonus         = bonus;
    p.sam_node_mask = sam_node_mask;
    for (uint32_t i = 0u; i < n_draft && i < KIMI_MAX_DECODE_M; i++) p.acc_draft[i] = acc_draft[i];
    for (uint32_t i = 0u; i <= n_draft && i < KIMI_MAX_DECODE_M; i++) p.acc_path[i] = acc_path[i];
}

static void flush_pending_c1_irls(kimi::KimiEngine* eng) {
    if (!eng || !eng->pending_c1_irls.valid) return;
    eng->pending_c1_irls.valid = false;
    if (!eng->dspark_ctx) return;
    const auto& p = eng->pending_c1_irls;
#if KIMI_TREE_DEEP_CHAIN
    if (eng->deep_fit) kimi::dspark::observe_deep_step(*eng->deep_fit, p.tree, p.acc_draft, p.acc_path,
                                                      p.n_draft, p.bonus, p.sam_node_mask);
    if (eng->deep_verify) return;  // A continuation observation belongs to the C=1 fit.
#endif
    dspark_tree_observe_step(eng->dspark_ctx, p.est, &p.tree, p.acc_draft, p.acc_path,
                             p.n_draft, p.bonus, p.sam_node_mask);
}

static int32_t fail_c1_post_verify(kimi::KimiEngine* eng, int32_t rc) {
    eng->pending_c1_irls.valid = false;
    return abort_step(*eng, rc == KIMI_BATCH_ERR_ADMISSION ? KIMI_BATCH_ERR_STATE : rc);
}

#if KIMI_STEP_TRACE
// Rank 0 with a trace open: what the C=1 speculative step whose horizon choice was captured committed.
static void trace_note_c1_commit([[maybe_unused]] const kimi::KimiEngine* eng, const KimiStepState* host_state,
                                 const DSparkDraftTree& tree, uint32_t n_draft, uint32_t sam_bypassed,
                                 const SamFuseStats& sam_stats) {
    auto& c = kimi::trace::state().c1;
    if (!kimi::trace::active() || !c.valid) return;
    c.seq = host_state->seq_id;
    c.rows = uint8_t(tree.num_nodes);
    c.n_acc = uint8_t(n_draft);
    c.sam_mask = sam_bypassed ? kimi::spec_boost::sam_tree_rows_mask(tree.num_nodes) : sam_stats.sam_node_mask;
#if KIMI_TREE_DEEP_CHAIN
    if (eng->deep_verify) c.flags |= kimi::trace::kFlagDeepChain;
#endif
}
#endif

// Post-verify bookkeeping kept identical on all ranks: session history, SAM ingest/feedback and
// the TTT hook. IRLS updates are staged and flushed only after commit/finalization succeeds.
// SAM feedback counts only committed nodes that SAM itself introduced (sam_node_mask); rows
// that DSpark proposed, including SAM-agreeing consensus rows, never feed the SAM EMA.
static void c1_note_spec_commit(kimi::KimiEngine* eng, const KimiStepState* host_state,
                                const DSparkDraftTree& draft_tree, const uint32_t* acc_draft,
                                const uint32_t* acc_path, uint32_t n_draft, uint32_t total_out,
                                uint32_t bonus, uint32_t sam_bypassed, const SamFuseStats& sam_stats) {
    uint32_t committed_toks[KIMI_MAX_DECODE_M];
    committed_toks[0] = host_state->tokens[0];
    for (uint32_t i = 0; i < n_draft && (i + 1u) < total_out; i++) committed_toks[i + 1u] = acc_draft[i];
    // Bypass trees are SAM-only by construction (also on ranks that only received the tree): every non-root row.
    const uint32_t sam_mask = sam_bypassed ? kimi::spec_boost::sam_tree_rows_mask(draft_tree.num_nodes)
                                           : sam_stats.sam_node_mask;
    if (eng->c1_has_seq_sam()) {
        // A sequence's own index and SAM acceptance are fed once the scheduler commit succeeded (c1_step_committed).
        eng->pending_c1_sam.stage(sam_mask, draft_tree.num_nodes, acc_path, n_draft);
    } else {
        eng->session.append(eng->sam_ctx, committed_toks, total_out);
        if (eng->sam_ctx) sam_grace_observe_path(eng->sam_ctx, sam_mask, draft_tree.num_nodes, acc_path, n_draft);
    }
    if (!sam_bypassed && eng->dspark_ctx && total_out > 0u && total_out <= KIMI_MAX_DECODE_M) {
        stage_pending_c1_irls(eng, draft_tree, acc_draft, acc_path, n_draft, bonus, sam_stats.sam_node_mask);
        uint32_t ttt_toks[KIMI_MAX_DECODE_M];
        for (uint32_t i = 0; i < n_draft && i < KIMI_MAX_DECODE_M; i++) ttt_toks[i] = acc_draft[i];
        if (n_draft < KIMI_MAX_DECODE_M) ttt_toks[n_draft] = bonus;
        dspark_tree_ttt_update_async(eng->dspark_ctx, ttt_toks, total_out, eng->stream_side);
    }
#if KIMI_STEP_TRACE
    trace_note_c1_commit(eng, host_state, draft_tree, n_draft, sam_bypassed, sam_stats);
#endif
}

// exec_verify_local drafts exactly when this holds; the drafted tree's rows (kv_len + depth, below pos_cap by
// spec_cap) then replace the caller's row positions. Shared with the pre-broadcast check of kimi_fast_step_verify.
static bool verify_drafts(const kimi::KimiEngine* eng, const KimiStepState* host_state, bool allow_dspark,
                          uint32_t spec_cap) {
    return allow_dspark && eng->graphs_captured && eng->has_dspark_ctx() && eng->cfg.enable_dspark != 0u &&
           host_state->active_rows == 1u && spec_cap >= 2u;
}

#if KIMI_TURBO_CONTROL_VETO
static uint32_t single_verify_cap(const kimi::KimiEngine* eng, const KimiStepState& state) {
    return eng->turbo && eng->single_veto.retry(state.kv_len) ? 1u : 0u;
}
#endif

// Per-step C=1 verify state: drafter work stamp, pending estimator / SAM updates and the step's IRLS (and deep-chain)
// fit.
static void begin_c1_verify(kimi::KimiEngine* eng, const KimiStepState* host_state, bool scheduler_backed) {
    eng->touch_c1_draft_work();
    if (eng->cfg.rank == 0u) eng->last_step_logprobs.clear();
    eng->last_verify_tree_filtered = false;
    eng->pending_c1_irls.valid = false;
    eng->pending_c1_sam.valid = false;
    eng->c1_irls = eng->irls_table.select(kimi::kIrlsPerSeq, scheduler_backed, host_state->seq_id);
#if KIMI_TREE_DEEP_CHAIN
    eng->deep_verify = false;
    eng->deep_fit = eng->deep_rows && !eng->turbo && eng->sampling_temp == 0.f
        ? &eng->deep_fits[eng->c1_irls ? host_state->seq_id : SCHED_MAX_SEQS] : nullptr;
#endif
#if KIMI_TURBO_CONTROL_VETO
    if (!scheduler_backed && eng->turbo) eng->single_veto.begin(host_state->kv_len, host_state->active_rows);
#endif
    if (!scheduler_backed) eng->c1_sam_sid = SCHED_INVALID_SEQ;
}

struct C1DraftArgs {
    const KimiStepState* host_state;
    bool scheduler_backed;
    uint32_t pos_cap, max_accept_cap, spec_cap;
    bool is_gumbel;
    double* out_draft_ms;
};

// The C=1 speculative draft of one verify step (tree switches set up first), timed as the profile's draft stage.
static KimiFastStatus c1_verify_draft(kimi::KimiEngine* eng, const C1DraftArgs& a, kimi::ProfileAcc* prof,
                                      KimiStepState& eff_state, DSparkDraftTree& draft_tree, SamFuseStats& sam_stats,
                                      uint32_t& sam_bypassed) {
#if KIMI_TREE_D2_SIBLING
    // A later scheduler call can supply a wide result buffer for this same request.
    const bool can_copy = a.scheduler_backed && eng->sam_enabled && eng->sam_bypass_enabled;
    dspark_tree_enable_d2_sibling(eng->dspark_ctx, !eng->edv_max_u && !can_copy);
#endif
    auto draft_start = prof ? prof->mark(eng->stream_main) : nullptr;
    const KimiFastStatus drc = c1_build_spec_draft(eng, a.host_state,
#if KIMI_TREE_DEEP_CHAIN
        eng->deep_allowed(a.scheduler_backed, a.host_state->seq_id) ? kimi::spec_boost::spec_horizon_row_cap(
            eng->deep_rows, a.host_state->kv_len, a.pos_cap, KIMI_IDX_KEEP, a.max_accept_cap) : 0u,
#endif
        a.spec_cap, a.is_gumbel, eff_state, draft_tree, sam_stats, sam_bypassed, a.out_draft_ms);
    if (drc == KIMI_FAST_OK) kimi::ProfileAcc::cut(prof, draft_start, eng->stream_main, kimi::ProfileAcc::B_DRAFT);
    return drc;
}

static bool upload_verify_plan(kimi::KimiEngine* eng, KimiStepState& eff_state, const DSparkDraftTree& draft_tree,
                               bool run_dspark_spec, [[maybe_unused]] bool scheduler_backed) {
    // --turbo Foveated-EDV: arm the MoE filter with the tree's path_prob for a speculative verify, else disarm.
    eng->last_verify_tree_filtered = run_dspark_spec && eng->d_edv_path_prob != nullptr && eng->edv_max_u > 0u;
#if KIMI_TURBO_DECODE_DYNK
    if (eng->turbo && eff_state.active_rows >= 2u && (eff_state.flags & 2u)) {
        const auto& policy = scheduler_backed ? eng->batch_seqs[eff_state.seq_id].dynk : eng->single_dynk;
        eff_state.flags = kimi::decode_dynk::step_flags(eff_state.flags, policy.level);
        eng->last_verify_tree_filtered = true;
    }
#endif
    return eng->upload_step_state(eff_state, run_dspark_spec ? draft_tree.path_prob : nullptr);
}

#if KIMI_WIDE_COPY_ADAPTIVE
static KimiFastStatus compare_c1_copy(kimi::KimiEngine* eng, const KimiStepState& state,
                                      const DSparkDraftTree* tree, bool bypassed, bool& take_copy) {
    const bool buckets = !(eng->graphs_captured && !eng->ctx_pools.empty() && state.kv_len >= KIMI_IDX_KEEP);
    const uint32_t rows = state.active_rows;
    const uint32_t launch = kimi::spec_boost::spec_horizon_launch_rows(rows, buckets);
    const double draft_ms = !tree ? 0.0 : bypassed ? kimi::spec_boost::wide_model.bypass_us * .001
                                                  : kimi::spec_boost::wide_draft_ms;
    if (!eng->finish_copy_choice(state.seq_id, rows, launch, tree, draft_ms)) return KIMI_FAST_ERR_RDMA;
    take_copy = eng->batch_seqs[state.seq_id].copy_count != 0;
    if (take_copy) return KIMI_FAST_OK;
#if KIMI_SPEC_STEP_LOG > 0
    trace_wide_hold(eng, state.seq_id, state.kv_len, "c1");
#endif
    return KIMI_FAST_OK;
}
#endif

static bool valid_verify_rows(const KimiStepState& state, bool captured, uint32_t cap) {
    if (!validate_tree_topology(state)) return false;
    for (uint32_t i = 0; captured && i < state.active_rows; ++i)
        if (state.positions[i] >= cap) return false;
    return true;
}

// A caller-supplied tree uses the same path order as a drafted tree.
static uint32_t match_verify_rows(const kimi::KimiEngine* eng, const KimiStepState& state,
                                  uint32_t* path, uint32_t* tokens) {
    uint32_t count = 1u, cur = 0u;
    path[0] = 0u;
    tokens[0] = eng->graphs_captured ? eng->h_pinned_tokens[0] : state.tokens[0];
    for (uint32_t i = 1u; eng->graphs_captured && i < state.active_rows; ++i) {
        if (state.tree_parent[i] != int32_t(cur) || state.tokens[i] != tokens[count - 1u]) continue;
        path[count] = cur = i;
        tokens[count++] = eng->h_pinned_tokens[i];
    }
    return count;
}

KimiFastStatus exec_verify_local(kimi::KimiEngine* eng, const KimiStepState* host_state,
                                 uint32_t* out_accepted_tokens, uint32_t* out_num_accepted,
                                 double* out_draft_ms = nullptr,
                                 uint32_t* out_drafted = nullptr,
                                 uint32_t* out_acc_draft = nullptr,
                                 bool allow_dspark = true,
                                 bool defer_spec_commit = false,
                                 uint32_t* out_acc_path = nullptr,
                                 uint32_t max_accept_cap = 0u,
                                 bool* out_used_sharded_dyn = nullptr,
                                 uint32_t top_logprobs = 0u,
                                 bool scheduler_backed = false,
                                 bool sharded_scratch_synced = false
#if KIMI_WIDE_COPY_ADAPTIVE
                                 , bool* take_copy = nullptr
#endif
                                 ) {
#if KIMI_PARTIAL_TIP_CACHE
    if (!scheduler_backed && yield_batch_mirror(eng) != KIMI_FAST_OK) return KIMI_FAST_ERR_CUDA;
#endif
    begin_c1_verify(eng, host_state, scheduler_backed);
#if KIMI_TURBO_CONTROL_VETO
    auto& veto = scheduler_backed ? eng->batch_seqs[host_state->seq_id].veto : eng->single_veto.staged;
    auto& stats = scheduler_backed ? eng->veto_stats : eng->single_veto.delta;
    const bool root_retry = eng->turbo && veto.retry();
    // The scheduler already reserved a single row. Manual retries must
    // pass the same root-only check before broadcast on rank zero.
    if (!scheduler_backed) max_accept_cap = single_verify_cap(eng, *host_state);
    // Followers also need the winner for caller-supplied trees and root retries.
    const bool veto_readback = root_retry || (eng->turbo && host_state->active_rows > 1u);
#else
    constexpr bool veto_readback = false;
#endif
    if (out_used_sharded_dyn) *out_used_sharded_dyn = false;
    const uint32_t pos_cap = (scheduler_backed && eng->sharded_kv) ? eng->max_context_tokens : eng->kv_cap;
    const uint32_t spec_cap = kimi::spec_boost::spec_horizon_row_cap(
        eng->dspark_budget_B(), host_state->kv_len, pos_cap, KIMI_IDX_KEEP, max_accept_cap);
    bool run_dspark_spec = verify_drafts(eng, host_state, allow_dspark, spec_cap);

    KimiStepState eff_state = *host_state;
    DSparkDraftTree draft_tree{};
    SamFuseStats sam_stats{};
    uint32_t sam_bypassed = 0u;
    const bool is_gumbel = (eng->sampling_temp > 0.0f);

    auto* profile = eng->profile.get();
    kimi::ProfileAcc* prof = nullptr;
    if (eng->graphs_captured && profile && profile->every && profile->advance()) {
        prof = profile;
        prof->begin("c1");
    }
    if (run_dspark_spec) {
        const C1DraftArgs args{host_state, scheduler_backed, pos_cap, max_accept_cap, spec_cap, is_gumbel, out_draft_ms};
        const KimiFastStatus drc = c1_verify_draft(eng, args, prof, eff_state, draft_tree, sam_stats, sam_bypassed);
        if (drc != KIMI_FAST_OK) return drc;
    }

#if KIMI_WIDE_COPY_ADAPTIVE
    if (take_copy && eng->copy_needs_horizon) {
        const auto rc = compare_c1_copy(eng, eff_state, run_dspark_spec ? &draft_tree : nullptr, sam_bypassed, *take_copy);
        if (rc != KIMI_FAST_OK || *take_copy) return rc;
    }
#endif
    if (!valid_verify_rows(eff_state, eng->graphs_captured, pos_cap)) return KIMI_FAST_ERR_INVALID_ARG;
    if (!eng->wait_pending_side_commit(eng->stream_main)) {
        return KIMI_FAST_ERR_CUDA;
    }
    if (!upload_verify_plan(eng, eff_state, draft_tree, run_dspark_spec, scheduler_backed))
        return KIMI_FAST_ERR_CUDA;

    bool use_dynamic_dsa = (eng->graphs_captured && !eng->ctx_pools.empty() &&
                            (eff_state.kv_len + eff_state.active_rows > KIMI_IDX_KEEP));
    bool use_sharded_dyn = (scheduler_backed && use_dynamic_dsa && eng->sharded_kv && eng->rdma_enabled);
    if (out_used_sharded_dyn) *out_used_sharded_dyn = use_sharded_dyn;
    bool use_m1_inplace  = (!use_dynamic_dsa && !run_dspark_spec && eff_state.active_rows == 1u);
    eng->last_verify_inplace = (use_m1_inplace || run_dspark_spec || (use_dynamic_dsa && eff_state.active_rows == 1u));

    if (!run_dspark_spec && allow_dspark && eng->graphs_captured && eng->has_dspark_ctx() &&
        eng->cfg.enable_dspark != 0u && eff_state.active_rows == 1u &&
        eng->pending_dspark_taps > 0u && host_state->kv_len >= eng->pending_dspark_taps) {
        KimiFastStatus frc = eng->flush_pending_dspark_taps(
            host_state->kv_len - eng->pending_dspark_taps, eng->stream_main);
        if (frc != KIMI_FAST_OK) return frc;
    }

    if (eng->graphs_captured) {
        if (eng->timing_on && out_accepted_tokens) cudaEventRecord(eng->ev_t0, eng->stream_main);
        if (use_dynamic_dsa) {
            // Long-context (> 2048): exact ctx_v6 causal Top-2048 DSA (sharded sched_v7 OR replicated pool)!
            KimiFastStatus drc = use_sharded_dyn
                ? kimi::run_dynamic_ctx_v6_sharded_pass_ex(eng, eff_state.seq_id, eff_state, true, sharded_scratch_synced, prof)
                : eng->run_dynamic_ctx_v6_pass(eff_state, true, prof);
            if (drc != KIMI_FAST_OK) return drc;
            eng->last_verify_tap_preproj = eng->dspark_tap_overlap_active_for_pass(true);
            eng->has_pending_tree_commit = true;
        } else {
            cudaGraphExec_t ge = nullptr;
            const bool short_decode = KIMI_C1_SHORT_UNFUSED &&
                kimi::short_decode_shape(1u, false, eff_state.active_rows, eff_state.kv_len);
            if (!eng->ensure_static_graph_synced(eff_state.active_rows, use_m1_inplace, is_gumbel, &ge, short_decode)) {
                return KIMI_FAST_ERR_CUDA;
            }
            if (profile && !profile->every && profile->advance()) {
                prof = profile;
                prof->begin("c1");
            }
            KimiFastStatus launch_rc = KIMI_FAST_OK;
            if (prof) {
                launch_rc = eng->run_profiled_pass(eff_state.active_rows, use_m1_inplace, !use_m1_inplace, !is_gumbel, prof,
                                                   short_decode);
            } else if (cudaGraphLaunch(ge, eng->stream_main) != cudaSuccess) {
                launch_rc = KIMI_FAST_ERR_CUDA;
            }
#if KIMI_C1_SHORT_UNFUSED_CHECK
            if (short_decode && !eng->short_check_report(false, launch_rc == KIMI_FAST_OK)) return KIMI_FAST_ERR_CUDA;
#endif
            if (launch_rc != KIMI_FAST_OK) return launch_rc;
            eng->last_verify_tap_preproj = eng->dspark_tap_overlap_active_for_pass(true);
            if (use_m1_inplace) {
                for (size_t i = 0; i < eng->ctx_pools.size(); i++) {
                    if (eff_state.kv_len + 1u > eng->ctx_pools[i].committed_kv_len) {
                        eng->ctx_pools[i].committed_kv_len = eff_state.kv_len + 1u;
                    }
                    eng->dsa_bounds_dirty[i] = true;
                }
                if (allow_dspark && eng->has_dspark_ctx() && eng->cfg.enable_dspark != 0u) {
                    uint32_t p0[1] = {0u};
                    copy_dspark_accepted_taps(eng, p0, 1u);
                }
                eng->has_pending_tree_commit = false;
            } else {
                // Static tree graphs stage into pool.d_stage_mla & pool.d_stage_dsa on GPU; mirror host staged_count for ctx_v6_commit_tree_path!
                for (auto& pool : eng->ctx_pools) {
                    pool.staged_mla_count = eff_state.active_rows;
                    pool.staged_dsa_count = eff_state.active_rows;
                    pool.staged_count     = eff_state.active_rows;
                }
                eng->has_pending_tree_commit = true;
            }
        }
        if (prof) {
            prof->context = eff_state.kv_len;
            prof->streams = 1u;
            prof->rows = eff_state.active_rows;
            prof->cap = use_dynamic_dsa ? prof->rows : eng->verify_caps[eng->verify_bucket(prof->rows, use_m1_inplace)];
        }
        // v7 Zero-RDMA Sharded FP64 Philox4x32 Gumbel-Max (T > 0, output-identical to no-draft decode)
        // P0 #1 FIX: Philox RNG position MUST be kv_len + depth[i] (NOT positions[i] == kv_len + row_index!)
        // so sibling nodes at depth d share the exact coupled draw for position kv_len + d!
        kimi::ProfileStages sampling{is_gumbel ? prof : nullptr, eng->stream_main};
        if (is_gumbel) {
            uint64_t rng_pos[KIMI_MAX_DECODE_M] = {};
            if (!spec_tree_rng_positions(eff_state.tree_parent, eff_state.active_rows, eff_state.kv_len, rng_pos)) {
                return KIMI_FAST_ERR_INVALID_ARG;
            }
            KimiFastStatus grc = eng->apply_gumbel_sampling_if_needed(rng_pos, eff_state.active_rows, eng->stream_main);
            if (grc != KIMI_FAST_OK) return grc;
        }
        if (eng->timing_on && out_accepted_tokens) cudaEventRecord(eng->ev_t1, eng->stream_main);
        // A failed submission would leave the previous step's tokens in the pinned buffer for the accept decision.
        if ((out_accepted_tokens || run_dspark_spec || top_logprobs > 0u || veto_readback) &&
            cudaMemcpyAsync(eng->h_pinned_tokens, eng->d_out_tokens, eff_state.active_rows * sizeof(uint32_t),
                            cudaMemcpyDeviceToHost, eng->stream_main) != cudaSuccess) {
            return KIMI_FAST_ERR_CUDA;
        }
        sampling.cut(kimi::ProfileAcc::B_SAMPLE);
    }

    if (run_dspark_spec) {
        if (cudaStreamSynchronize(eng->stream_main) != cudaSuccess) return KIMI_FAST_ERR_CUDA;
        if (eng->comm && kimi_comm_v5_get_error(eng->comm) != COMM_V5_OK) return KIMI_FAST_ERR_RDMA;

        uint32_t acc_draft[KIMI_MAX_DECODE_M]{}, acc_path[KIMI_MAX_DECODE_M]{};
        uint32_t n_draft = 0u, bonus = 0u;
        // Greedy or coupled Gumbel-Max winners at kv_len + depth, shared by every rank.
        KimiFastStatus vrc = dspark_tree_verify_lossless(
            nullptr, eng->h_pinned_tokens, KIMI_VOCAB, &draft_tree,
            DSPARK_VERIFY_GREEDY, 0.0f, 1.0f, 0u, 0ull, host_state->kv_len,
            acc_draft, acc_path, &n_draft, &bonus);
        if (vrc != KIMI_FAST_OK) return vrc;
        uint32_t total_out = std::min<uint32_t>(n_draft + 1u, KIMI_MAX_DECODE_M);
        if (max_accept_cap > 0u && total_out > max_accept_cap) {
            total_out = max_accept_cap;
            if (n_draft >= total_out) {
                bonus = acc_draft[total_out - 1u];
                n_draft = total_out - 1u;
            }
        }

#if KIMI_TURBO_CONTROL_VETO
        if (eng->turbo) {
            veto.trim_tree(eng->edv_special_ids, acc_draft, total_out, n_draft, bonus, stats);
            if (!scheduler_backed) eng->single_veto.limit = total_out;
        }
#endif
        if (top_logprobs > 0u && eng->graphs_captured && eng->w_lm_head && eng->final_norm) {
            KimiFastStatus lrc = eng->enqueue_extract_logprobs(acc_path, total_out, top_logprobs, eng->stream_main);
            if (lrc != KIMI_FAST_OK) return lrc;
            if (cudaStreamSynchronize(eng->stream_main) != cudaSuccess) return KIMI_FAST_ERR_CUDA;
            if (eng->comm && kimi_comm_v5_get_error(eng->comm) != COMM_V5_OK) return KIMI_FAST_ERR_RDMA;
            uint32_t em_toks[KIMI_MAX_DECODE_M] = {};
            uint32_t ks[KIMI_MAX_DECODE_M] = {};
            for (uint32_t i = 0u; i < total_out; i++) {
                em_toks[i] = (i < n_draft) ? acc_draft[i] : bonus;
                ks[i]      = top_logprobs;
            }
            KimiFastStatus flp = eng->finalize_logprobs_synced(total_out, ks, em_toks, &eng->last_step_logprobs);
            if (flp != KIMI_FAST_OK) return flp;
        }

        c1_note_spec_commit(eng, host_state, draft_tree, acc_draft, acc_path, n_draft, total_out,
                            bonus, sam_bypassed, sam_stats);
#if KIMI_SPEC_STEP_LOG > 0
        if (eng->cfg.rank == 0u) {
            DSparkAcceptanceEstimator ctx_est{};
            const DSparkAcceptanceEstimator* est = eng->c1_irls;
            if (!est && eng->dspark_ctx) {
                dspark_tree_get_acceptance_estimator(eng->dspark_ctx, &ctx_est);
                est = &ctx_est;
            }
            trace_spec_estimator(host_state, est);
            trace_spec_step(
#if KIMI_TREE_D2_SIBLING
                            sam_bypassed ? 0u : dspark_tree_reserved_d2_token(eng->dspark_ctx),
#endif
                            host_state, draft_tree, acc_draft, acc_path, n_draft, total_out, bonus, sam_bypassed,
                            sam_stats);
        }
#endif

        if (out_acc_path) {
            for (uint32_t i = 0; i < total_out; i++) out_acc_path[i] = acc_path[i];
        }
        if (!defer_spec_commit) {
            KimiFastStatus crc = exec_commit_local(eng, acc_path, total_out, !use_sharded_dyn);
            if (crc != KIMI_FAST_OK) {
                eng->pending_c1_irls.valid = false;
                if (eng->has_ctrl && eng->comm) kimi_comm_v5_inject_error(eng->comm, COMM_V5_ERR_STOPPED);
                return crc;
            }
#if KIMI_TURBO_DECODE_DYNK
            if (!scheduler_backed && eng->turbo && draft_tree.num_nodes > 1u)
                eng->commit_dynk(eng->single_dynk, n_draft);
#endif
            flush_pending_c1_irls(eng);
        }
        if (out_accepted_tokens && out_num_accepted) {
            for (uint32_t i = 0; i < n_draft; i++) out_accepted_tokens[i] = acc_draft[i];
            out_accepted_tokens[n_draft] = bonus;
            *out_num_accepted = total_out;
        }
        if (out_drafted)   *out_drafted   = (draft_tree.num_nodes > 1u) ? (draft_tree.num_nodes - 1u) : 0u;
        if (out_acc_draft) *out_acc_draft = n_draft;
        return KIMI_FAST_OK;
    }

    // For undrafted M=1 in dynamic DSA mode (> 2048), auto-commit node 0 into KDA(+MLA+DSA)!
    if (use_dynamic_dsa && eff_state.active_rows == 1u) {
        uint32_t p0[1] = {0u};
        if (out_acc_path) out_acc_path[0] = 0u;
        KimiFastStatus crc = exec_commit_local(eng, p0, 1u, !use_sharded_dyn);
        if (crc != KIMI_FAST_OK) return crc;
    }
    // A one-row step commits its root (in place, or just above).
    if (kimi::kSamCommittedHistory && eff_state.active_rows == 1u && !eng->c1_has_seq_sam()) {
        eng->session.append(eng->sam_ctx, eff_state.tokens, 1u);
    }

    if ((out_accepted_tokens && out_num_accepted) || (top_logprobs > 0u && eng->graphs_captured) || out_acc_path || veto_readback) {
        if (cudaStreamSynchronize(eng->stream_main) != cudaSuccess) return KIMI_FAST_ERR_CUDA;
        if (eng->comm && kimi_comm_v5_get_error(eng->comm) != COMM_V5_OK) return KIMI_FAST_ERR_RDMA;
        uint32_t path_buf[KIMI_MAX_DECODE_M] = {};
        uint32_t em_toks[KIMI_MAX_DECODE_M] = {};
        uint32_t acc = match_verify_rows(eng, eff_state, path_buf, em_toks);
#if KIMI_TURBO_CONTROL_VETO
        if (veto_readback) {
            acc = veto.limit(eng->edv_special_ids, em_toks, acc, em_toks[acc - 1u], stats);
            if (!scheduler_backed && (root_retry || veto.retry())) eng->single_veto.limit = acc;
        }
#endif
        if (top_logprobs > 0u && eng->graphs_captured && eng->w_lm_head && eng->final_norm) {
            KimiFastStatus lrc = eng->enqueue_extract_logprobs(path_buf, acc, top_logprobs, eng->stream_main);
            if (lrc != KIMI_FAST_OK) return lrc;
            if (cudaStreamSynchronize(eng->stream_main) != cudaSuccess) return KIMI_FAST_ERR_CUDA;
            if (eng->comm && kimi_comm_v5_get_error(eng->comm) != COMM_V5_OK) return KIMI_FAST_ERR_RDMA;
            uint32_t ks[KIMI_MAX_DECODE_M] = {};
            for (uint32_t i = 0u; i < acc; i++) ks[i] = top_logprobs;
            KimiFastStatus flp = eng->finalize_logprobs_synced(acc, ks, em_toks, &eng->last_step_logprobs);
            if (flp != KIMI_FAST_OK) return flp;
        }
        if (out_acc_path) {
            for (uint32_t i = 0u; i < acc; i++) out_acc_path[i] = path_buf[i];
        }
        if (out_accepted_tokens && out_num_accepted) {
            for (uint32_t i = 0u; i < acc; i++) out_accepted_tokens[i] = em_toks[i];
            *out_num_accepted = acc;
        }
    }
    return KIMI_FAST_OK;
}

static bool use_chunk_prefill(const kimi::KimiEngine* eng, [[maybe_unused]] uint32_t start_pos, uint32_t rows
#if KIMI_TURBO_PREFILL_DYNK
                              , uint32_t prompt_remaining
#endif
                              ) {
    bool bulk = rows > 8u;
#if KIMI_VISION
    bulk = bulk || kimi::vision::chunk_needs_injection(eng->pending_vision_inject, start_pos, rows);
#endif
#if KIMI_TURBO_PREFILL_DYNK
    bulk |= kimi::prefill_dynk::eligible_rows(eng->turbo != nullptr, rows, prompt_remaining) != 0u;
#endif
    return bulk && !(eng->rdma_enabled && eng->comm_mem.loopback_mode != 0u);
}

KimiFastStatus exec_prefill_local(kimi::KimiEngine* eng, uint32_t seq_id, const uint32_t* tokens,
                                  uint32_t num_tokens, uint32_t start_pos, uint32_t* out_next_token,
                                  uint32_t top_logprobs
#if KIMI_TURBO_PREFILL_DYNK
                                  , uint32_t prompt_remaining
#endif
#if KIMI_COALESCE_COLD_PREFIX
                                  , const kimi::PrefillKdaCkpts* ckpts = nullptr
#endif
                                  ) {
#if KIMI_PARTIAL_TIP_CACHE
    if (yield_batch_mirror(eng) != KIMI_FAST_OK) return KIMI_FAST_ERR_CUDA;
#endif
    eng->touch_c1_draft_work();
    if (eng->cfg.rank == 0u) eng->last_step_logprobs.clear();
    if (!eng->graphs_captured) {
        if (out_next_token) *out_next_token = tokens[num_tokens - 1];
        return KIMI_FAST_OK;
    }
    if (uint64_t(start_pos) + uint64_t(num_tokens) > uint64_t(eng->kv_cap)) {
        return KIMI_FAST_ERR_INVALID_ARG;
    }
    if (!eng->wait_pending_side_commit(eng->stream_main)) {
        return KIMI_FAST_ERR_CUDA;
    }
    if (start_pos == 0u) {
        cudaStreamSynchronize(eng->stream_main);
        constexpr size_t kda_one  = 16ull * 128ull * 128ull * 4ull;
        constexpr size_t conv_one = 9ull * 2048ull * 2ull;
        for (size_t k = 0; k < eng->kda_states.size(); k++) {
            cudaMemsetAsync(eng->kda_states[k], 0, kda_one, eng->stream_main);
            cudaMemsetAsync(eng->conv_hist[k],  0, conv_one, eng->stream_main);
        }
        for (size_t i = 0; i < eng->ctx_pools.size(); i++) {
            ctx_v6_pool_reset(&eng->ctx_pools[i]);
            eng->dsa_bounds_dirty[i] = false;
        }
        if (eng->has_dspark_ctx()) {
            eng->reset_dspark_ctx();
        }
#if KIMI_TURBO_CONTROL_VETO
        eng->single_veto = {};
#endif
#if KIMI_TURBO_DECODE_DYNK
        eng->single_dynk = {};
#endif
        if (!eng->c1_has_seq_sam()) eng->session.reset(eng->sam_ctx);
        eng->has_prev_draft_tree = false;
        eng->has_pending_tree_commit = false;
    } else if (eng->has_dspark_ctx() && eng->pending_dspark_taps > 0u) {
        // P2 #5: Flush pending DSpark taps from prior external chunk before continuing prefill!
        uint32_t flush_pos = (start_pos >= eng->pending_dspark_taps) ? (start_pos - eng->pending_dspark_taps) : 0u;
        KimiFastStatus frc = eng->flush_pending_dspark_taps(flush_pos, eng->stream_main);
        if (frc != KIMI_FAST_OK) return frc;
    }

    // Track exact prompt history identically across all ranks for Grace L3 SAM (a sequence's own index catches up
    // when the scheduler finalizes the chunk)!
    if (!eng->c1_has_seq_sam()) eng->session.append(eng->sam_ctx, tokens, num_tokens);

    // Use blazing-fast v7/v5 Chunked Prefill for all real prompts (> 8 tokens)
    // whenever not in loopback mode (comm_v5 prefill owner-reduce requires real mesh or world=1)!
    const bool can_chunk_prefill = use_chunk_prefill(eng, start_pos, num_tokens
#if KIMI_TURBO_PREFILL_DYNK
                                                    , prompt_remaining
#endif
                                                    );
#ifdef KIMI_HAS_PREFILL_V7
    if (can_chunk_prefill && eng->use_prefill_v7) {
        auto tp0 = eng->timing_on ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        uint32_t pv7_next = tokens[num_tokens - 1u];
        bool need_head = (out_next_token != nullptr || eng->rdma_enabled || top_logprobs > 0u);
        KimiFastStatus pv7_rc = eng->exec_prefill_v7_all(tokens, num_tokens, start_pos, need_head,
                                                         out_next_token ? &pv7_next : nullptr,
#if KIMI_TURBO_PREFILL_DYNK
                                                         prompt_remaining,
#endif
                                                         top_logprobs
#if KIMI_COALESCE_COLD_PREFIX
                                                         , ckpts
#endif
                                                         );
        if (pv7_rc != KIMI_FAST_OK) return pv7_rc;
        if (eng->timing_on && eng->cfg.rank == 0u) {
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
            std::fprintf(stderr, "[kimi_fast v7 prefill] %u toks in %.1f ms (%.1f tok/s)\n",
                         num_tokens, ms, (double(num_tokens) * 1000.0) / std::max(ms, 1e-3));
        }
        eng->last_verify_inplace = false;
        if (out_next_token) *out_next_token = pv7_next;
        return KIMI_FAST_OK;
    }
#endif
#if KIMI_VISION
    if (kimi::vision::chunk_needs_injection(eng->pending_vision_inject, start_pos, num_tokens))
        return KIMI_FAST_ERR_INVALID_ARG;
#endif
    if (can_chunk_prefill) {
        auto tp0 = eng->timing_on ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        uint32_t pos = start_pos;
        uint32_t last_pred = tokens[num_tokens - 1u];
        for (uint32_t off = 0; off < num_tokens; off += kimi::PF_CHUNK_MAX) {
            uint32_t m = std::min<uint32_t>(kimi::PF_CHUNK_MAX, num_tokens - off);
            bool is_last = (off + m >= num_tokens);
            bool need_head = is_last && (out_next_token != nullptr || eng->rdma_enabled || top_logprobs > 0u);
            KimiFastStatus rc = run_ares_checked([&] {
                return eng->exec_prefill_chunk_v5(tokens + off, m, pos, is_last, need_head,
                                                  is_last ? &last_pred : nullptr,
#if KIMI_TURBO_PREFILL_DYNK
                                                  kimi::prefill_dynk::eligible_rows(eng->turbo != nullptr, m, prompt_remaining - off),
#endif
                                                  is_last ? top_logprobs : 0u);
            });
            if (rc != KIMI_FAST_OK) return rc;
            pos += m;
        }
        if (eng->timing_on && eng->cfg.rank == 0u) {
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
            std::fprintf(stderr, "[kimi_fast v5 prefill] %u toks in %.1f ms (%.1f tok/s)\n",
                         num_tokens, ms, (double(num_tokens) * 1000.0) / std::max(ms, 1e-3));
        }
        eng->last_verify_inplace = false;
        if (out_next_token) *out_next_token = last_pred;
        return KIMI_FAST_OK;
    }

    // Ultra-low-latency micro-prefill path for tiny prompts (<= 8 tokens) or loopback tests.
    constexpr uint32_t PREFILL_MICRO_MAX = 8u;
    const uint32_t prefill_micro = PREFILL_MICRO_MAX;
    uint32_t pos = start_pos;
    uint32_t last_pred = tokens[num_tokens - 1];
    for (uint32_t off = 0; off < num_tokens; off += prefill_micro) {
        uint32_t m = std::min<uint32_t>(prefill_micro, num_tokens - off);
        bool is_last_chunk = (off + m >= num_tokens);
        bool need_head = is_last_chunk && (out_next_token != nullptr || eng->rdma_enabled || top_logprobs > 0u);
        KimiStepState s{};
        s.active_rows = m;
        s.seq_id = seq_id;
        s.kv_len = pos;
        for (uint32_t i = 0; i < m; i++) {
            s.tokens[i] = tokens[off + i];
            s.positions[i] = pos + i;
            s.tree_parent[i] = (i == 0) ? -1 : int32_t(i - 1);
            s.ancestor_mask[i] = (1u << (i + 1u)) - 1u;
        }
        if (!eng->upload_step_state(s)) return KIMI_FAST_ERR_CUDA;
        bool use_dyn = (!eng->ctx_pools.empty() && (pos + m > KIMI_IDX_KEEP));
        if (use_dyn) {
            KimiFastStatus rc = run_ares_checked([&] { return eng->run_dynamic_ctx_v6_pass(s, need_head); });
            if (rc != KIMI_FAST_OK) return rc;
            eng->last_verify_tap_preproj = eng->dspark_tap_overlap_active_for_pass(need_head);
            eng->has_pending_tree_commit = true;
            cudaStreamSynchronize(eng->stream_main);
            uint32_t path[PREFILL_MICRO_MAX];
            for (uint32_t i = 0; i < m; i++) path[i] = i;
            KimiFastStatus crc = exec_commit_local(eng, path, m, true);
            if (crc != KIMI_FAST_OK) return crc;
            if (!is_last_chunk && eng->has_dspark_ctx() && eng->pending_dspark_taps > 0u) {
                KimiFastStatus frc = eng->flush_pending_dspark_taps(pos, eng->stream_main);
                if (frc != KIMI_FAST_OK) return frc;
            }
        } else {
            bool micro_gumbel = (is_last_chunk && need_head && eng->sampling_temp > 0.0f);
            if (!need_head && !eng->ensure_prefill_graph_synced()) return KIMI_FAST_ERR_CUDA;
            cudaGraphExec_t ge = nullptr;
            if (need_head) {
                if (!eng->ensure_static_graph_synced(m, (m == 1u), micro_gumbel, &ge)) return KIMI_FAST_ERR_CUDA;
            } else {
                ge = eng->graph_prefill_exec;
            }
            if (cudaGraphLaunch(ge, eng->stream_main) != cudaSuccess) return KIMI_FAST_ERR_CUDA;
            eng->last_verify_tap_preproj = eng->dspark_tap_overlap_active_for_pass(need_head);
            if (!(need_head && m == 1u)) {
                for (auto& pool : eng->ctx_pools) {
                    pool.staged_mla_count = m;
                    pool.staged_dsa_count = m;
                    pool.staged_count     = m;
                }
                eng->has_pending_tree_commit = true;
                cudaStreamSynchronize(eng->stream_main);
                uint32_t path[PREFILL_MICRO_MAX];
                for (uint32_t i = 0; i < m; i++) path[i] = i;
                KimiFastStatus crc = exec_commit_local(eng, path, m, true);
                if (crc != KIMI_FAST_OK) return crc;
                if (!is_last_chunk && eng->has_dspark_ctx() && eng->pending_dspark_taps > 0u) {
                    KimiFastStatus irc = eng->flush_pending_dspark_taps(pos, eng->stream_main);
                    if (irc != KIMI_FAST_OK) return irc;
                }
            } else {
                for (size_t i = 0; i < eng->ctx_pools.size(); i++) {
                    if (pos + 1u > eng->ctx_pools[i].committed_kv_len) eng->ctx_pools[i].committed_kv_len = pos + 1u;
                    eng->dsa_bounds_dirty[i] = true;
                }
                if (eng->has_dspark_ctx()) {
                    uint32_t p0[1] = {0u};
                    copy_dspark_accepted_taps(eng, p0, 1u);
                }
            }
        }
        if (is_last_chunk && need_head && eng->sampling_temp > 0.0f) {
            uint64_t pos_u64[PREFILL_MICRO_MAX];
            for (uint32_t i = 0; i < m; i++) pos_u64[i] = uint64_t(pos + i);
            KimiFastStatus grc = eng->apply_gumbel_sampling_if_needed(pos_u64, m, eng->stream_main);
            if (grc != KIMI_FAST_OK) return grc;
        }
        const bool extract_lp = (is_last_chunk && need_head && top_logprobs > 0u && eng->w_lm_head && eng->final_norm);
        if (extract_lp) {
            uint32_t row_idx = m - 1u;
            KimiFastStatus lrc = eng->enqueue_extract_logprobs(&row_idx, 1u, top_logprobs, eng->stream_main);
            if (lrc != KIMI_FAST_OK) return lrc;
        }
        const bool want_pred_r0 = is_last_chunk && (out_next_token != nullptr || (extract_lp && eng->cfg.rank == 0u));
        if (want_pred_r0 && cudaMemcpyAsync(eng->h_pinned_tokens, eng->d_out_tokens, m * sizeof(uint32_t),
                                            cudaMemcpyDeviceToHost, eng->stream_main) != cudaSuccess) {
            return KIMI_FAST_ERR_CUDA;
        }
        if (cudaStreamSynchronize(eng->stream_main) != cudaSuccess) return KIMI_FAST_ERR_CUDA;
        if (eng->comm && kimi_comm_v5_get_error(eng->comm) != COMM_V5_OK) return KIMI_FAST_ERR_RDMA;
        if (want_pred_r0) {
            last_pred = eng->h_pinned_tokens[m - 1u];
        }
        if (extract_lp) {
            KimiFastStatus flp = eng->finalize_logprobs_synced(1u, &top_logprobs, &last_pred, &eng->last_step_logprobs);
            if (flp != KIMI_FAST_OK) return flp;
        }
        pos += m;
    }
    eng->last_verify_inplace = false;
    if (out_next_token) *out_next_token = last_pred;
    return KIMI_FAST_OK;
}

// ============================================================================
// v8 Batch Serving Local Handlers (Lockstep across Rank 0..world-1!)
// ============================================================================
void spill_prefill_blocks_to_nvme(
    kimi::KimiEngine* eng,
    uint32_t sid,
    kimi::BatchSeqMeta& m,
    uint32_t end_pos,
    uint32_t kda_sync_slot)
{
    if (!eng || !eng->nvme_cache || !eng->sched || kda_sync_slot == SCHED_INVALID_SLOT) return;
#if KIMI_PARTIAL_TIP_CACHE
    if (sched_v7_seq_tip_derived(eng->sched, sid)) return;
#endif
    // A sequence that committed --turbo Foveated-EDV draft rows never spills (its KV / KDA state are not exact).
    if (sched_v7_seq_prefix_publish_allowed(eng->sched, sid) == 0u) return;
    const uint32_t n_prompt = uint32_t(m.prompt_tokens.size());
    if (n_prompt < eng->nvme_min_prompt_toks) return;
#if KIMI_TURBO_PREFILL_DYNK
    if (end_pos > kimi::prefill_dynk::cache_limit(eng->turbo != nullptr, n_prompt)) return;
#endif
    if ((end_pos & (SCHED_PAGE_TOKENS - 1u)) != 0u) return;
    const uint32_t new_blocks = end_pos >> SCHED_PAGE_SHIFT;
    if (new_blocks <= m.nvme_spilled_blocks ||
        size_t(new_blocks) * SCHED_PAGE_TOKENS > m.prompt_tokens.size()) {
        return;
    }

    SchedPhysicalPlan plan{};
    sched_v7_get_physical_plan(eng->sched, &plan);
    const uint32_t world      = plan.world_size ? plan.world_size : 1u;
    const uint32_t sched_rank = (world > 1u) ? eng->cfg.rank : 0u;
    const uint8_t* mla_slab   = reinterpret_cast<const uint8_t*>(sched_v7_get_mla_kv_slab(eng->sched));
    const uint8_t* dsa_slab   = reinterpret_cast<const uint8_t*>(sched_v7_get_dsa_kv_slab(eng->sched));
    const uint8_t* bnd_slab   = reinterpret_cast<const uint8_t*>(sched_v7_get_kv_page_bounds_slab(eng->sched));
    const uint8_t* kda_st     = reinterpret_cast<const uint8_t*>(sched_v7_get_kda_state_slab(eng->sched));
    const uint8_t* kda_cv     = reinterpret_cast<const uint8_t*>(sched_v7_get_kda_conv_slab(eng->sched));
    if (!mla_slab || !dsa_slab || !bnd_slab || !kda_st || !kda_cv) return;

    const size_t st_b = size_t(eng->kda_states.size()) * SCHED_KDA_STATE_FLOATS * sizeof(float);
    const size_t cv_b = size_t(eng->kda_states.size()) * SCHED_KDA_CONV_ELEMS * sizeof(__nv_bfloat16);
    if (st_b + cv_b != plan.kda_slot_bytes) return;

#if KIMI_PREFILL_NEAR_TAIL_CKPT
    auto& host_pages = eng->nvme_spill_pages;
    if (new_blocks > host_pages.size()) return;
#else
    std::vector<uint32_t> host_pages(new_blocks, SCHED_INVALID_SLOT);
#endif
    uint32_t np = 0u;
    if (sched_v7_get_seq_pages_host(eng->sched, sid, host_pages.data(), new_blocks, &np) != SCHED_OK ||
        np < new_blocks) {
        return;
    }

#if !KIMI_PREFILL_NEAR_TAIL_CKPT
    eng->resize_nvme_staging(plan);
#endif

    NvmeBlockKey parent{0ull, 0ull};
    for (uint32_t b = 0u; b < new_blocks; b++) {
        const uint32_t* tok = m.prompt_tokens.data() + size_t(b) * SCHED_PAGE_TOKENS;
        NvmeBlockKey key = nvme_cache_image_chain_key(parent, tok, eng->nvme_env_fingerprint, eng->glp_namespace,
                                                    m.cache_images.get(), b * SCHED_PAGE_TOKENS);
        if (b >= m.nvme_spilled_blocks) {
            const uint32_t gpage = host_pages[b];
            if (gpage == SCHED_INVALID_SLOT || sched_page_owner(gpage, b, world) != (b % world)) break;
            uint32_t lp = 0;
            const bool is_owner = sched_page_decode_local(gpage, b, sched_rank, world, false, &lp);
            const bool is_tip   = (b + 1u == new_blocks);
            bool copy_ok = true;
            if (is_owner) {
                if (lp >= plan.gpu_kv_pages_allocated) break;
                uint8_t* dst = eng->nvme_stage_kv.data();
                if (cudaMemcpyAsync(dst, mla_slab + uint64_t(lp) * plan.local_mla_page_bytes,
                                    plan.local_mla_page_bytes, cudaMemcpyDeviceToHost, eng->stream_main) != cudaSuccess ||
                    cudaMemcpyAsync(dst + plan.local_mla_page_bytes,
                                    dsa_slab + uint64_t(lp) * plan.local_dsa_page_bytes,
                                    plan.local_dsa_page_bytes, cudaMemcpyDeviceToHost, eng->stream_main) != cudaSuccess ||
                    cudaMemcpyAsync(dst + plan.local_mla_page_bytes + plan.local_dsa_page_bytes,
                                    bnd_slab + uint64_t(lp) * plan.local_bounds_page_bytes,
                                    plan.local_bounds_page_bytes, cudaMemcpyDeviceToHost, eng->stream_main) != cudaSuccess) {
                    copy_ok = false;
                }
            }
            if (copy_ok && is_tip) {
                if (cudaMemcpyAsync(eng->nvme_stage_kda.data(), kda_st + uint64_t(kda_sync_slot) * st_b,
                                    st_b, cudaMemcpyDeviceToHost, eng->stream_main) != cudaSuccess ||
                    cudaMemcpyAsync(eng->nvme_stage_kda.data() + st_b, kda_cv + uint64_t(kda_sync_slot) * cv_b,
                                    cv_b, cudaMemcpyDeviceToHost, eng->stream_main) != cudaSuccess) {
                    copy_ok = false;
                }
            }
            if (!copy_ok) break;
            if ((is_owner || is_tip) && cudaStreamSynchronize(eng->stream_main) != cudaSuccess) break;
            nvme_cache_spill_async(
                eng->nvme_cache, parent, key, tok, eng->glp_namespace,
                is_owner ? eng->nvme_stage_kv.data() : nullptr,
                is_owner ? plan.local_total_page_bytes : 0u,
                is_tip ? eng->nvme_stage_kda.data() : nullptr,
                is_tip ? plan.kda_slot_bytes : 0u);
            m.nvme_spilled_blocks = b + 1u;
        }
        parent = key;
    }
}

// The short near-tail policy commits metadata before queueing an optional NVMe payload.
// An interior slot stays reserved until its spill has finished reading it. (A template: C++ linkage inside the
// surrounding extern "C" block.)
extern "C++" template<bool concurrent = false>
void finish_finalized_prefill(kimi::KimiEngine* eng, uint32_t sid, kimi::BatchSeqMeta& m, uint32_t count,
                             uint32_t spill_slot, uint32_t* held_slot = nullptr) {
    const uint32_t end = m.prefill_pos + count;
    if constexpr (KIMI_PREFILL_NEAR_TAIL_CKPT) eng->prefill_chunk_committed(m, count);
    if (spill_slot != SCHED_INVALID_SLOT) {
        if constexpr (concurrent || KIMI_PREFILL_NEAR_TAIL_CKPT) {
            try {
                spill_prefill_blocks_to_nvme(eng, sid, m, end, spill_slot);
            } catch (...) {
                // A failed best-effort write must never escape a finalized step.
            }
        } else {
            spill_prefill_blocks_to_nvme(eng, sid, m, end, spill_slot);
        }
    }
    if (held_slot) {
        sched_v7_c1_release_kda_ckpts(eng->sched, held_slot, 1u);
        *held_slot = SCHED_INVALID_SLOT;
    }
    if constexpr (!KIMI_PREFILL_NEAR_TAIL_CKPT) eng->prefill_chunk_committed(m, count);
}

// Acquire fence: one bitwise AND over {stream ready, host buffers allocated}. A CUDA failure on any
// rank is fatal everywhere; a host allocation failure rejects only this request, on every rank,
// before any rank has created state, and keeps the control channel and follower loops alive.
int32_t agree_acquire_fence(kimi::KimiEngine* eng, bool ready, bool host_ok) {
    const uint8_t local_b = uint8_t((ready ? 1u : 0u) | (host_ok ? 2u : 0u));
    uint8_t global_b = local_b;
    if (eng->has_ctrl && kimi_comm_v5_ctrl_allreduce_and_bytes(eng->comm, &local_b, &global_b, 1u) == 0) {
        return KIMI_BATCH_ERR_RDMA;
    }
    if ((global_b & 1u) == 0u) return KIMI_BATCH_ERR_CUDA;
    return (global_b & 2u) ? KIMI_BATCH_OK : KIMI_BATCH_ERR_HOST_OOM;
}

// A fresh scheduler slot's metadata, estimator fits and SAM context.
static kimi::BatchSeqMeta& reset_batch_seq(kimi::KimiEngine* eng, uint32_t sid, uint32_t n_prompt) {
    auto& m = eng->batch_seqs[sid];
#if KIMI_SHORT_SUFFIX_DECODE_PASS || KIMI_LONE_DECODER_FAST_PATH || KIMI_COALESCE_COLD_PREFIX
    // Keep the slot's reserved head result storage across release/reacquire.
    auto result_storage = std::move(m.last_logprobs);
    result_storage.clear();
#endif
    m = kimi::BatchSeqMeta{};
#if KIMI_SHORT_SUFFIX_DECODE_PASS || KIMI_LONE_DECODER_FAST_PATH || KIMI_COALESCE_COLD_PREFIX
    m.last_logprobs = std::move(result_storage);
#endif
    eng->irls_table.reset(sid, n_prompt, eng->turbo != nullptr);
#if KIMI_TREE_DEEP_CHAIN
    kimi::dspark::init_deep_fit(eng->deep_fits[sid], n_prompt);
#endif
    eng->seq_sams.attach(sid);
    return m;
}

struct AcquireDigest {
    int32_t  rc;
    uint32_t seq_id;
    uint32_t prefix_hit;
    uint32_t reserved;
#if KIMI_COALESCE_COLD_PREFIX
    uint64_t cold_producers;
#endif
};

// The RAM checkpoint and disk search limits determine whether the next operation is a bitmap vote.
static int32_t agree_restore_range(kimi::KimiEngine* eng, uint32_t start, uint32_t floor, uint32_t limit) {
    if (!eng->has_ctrl) return KIMI_BATCH_OK;
    const uint32_t local[] = {start, ~start, floor, ~floor, limit, ~limit};
    uint32_t agreed[6]{};
    if (!kimi_comm_v5_ctrl_allreduce_and_bytes(eng->comm, reinterpret_cast<const uint8_t*>(local),
                                               reinterpret_cast<uint8_t*>(agreed), sizeof(local)))
        return KIMI_BATCH_ERR_RDMA;
    for (unsigned i = 0; i < 6; i += 2)
        if (agreed[i] != ~agreed[i + 1]) return KIMI_BATCH_ERR_STATE;
    return KIMI_BATCH_OK;
}

// All probes and restore use the same metadata until creation transfers a reference to the sequence.
struct AcquireImageScope {
    SchedEngine* sched;
    std::shared_ptr<const kimi::prefix::Images> images;
    void bind(kimi::KimiEngine* eng, uint32_t image_rows) {
#if KIMI_VISION
        if (image_rows) {
            images = std::make_shared<const kimi::prefix::Images>(eng->vision.cache_images);
            sched_v7_set_acquire_images(sched, images);
        }
#else
        (void)eng; (void)image_rows;
#endif
    }
    ~AcquireImageScope() { if (images) sched_v7_set_acquire_images(sched, nullptr); }
};

int32_t exec_batch_acquire_local(
    kimi::KimiEngine* eng,
    const uint32_t* prompt_tokens, uint32_t n_prompt,
    uint64_t seed, float temp, float top_p, uint32_t max_tokens,
    uint32_t* out_seq_id, uint32_t* out_prefix_hit_tokens, uint32_t image_rows = 0)
{
    if (!eng || !eng->sched) return KIMI_BATCH_ERR_STATE;
    AcquireImageScope acquire{eng->sched, {}};
    const bool nvme_probe = eng->nvme_cache && n_prompt >= eng->nvme_min_prompt_toks;
    uint32_t probe_len = n_prompt;
#if KIMI_TURBO_PREFILL_DYNK
    // Both probes leave one token beyond their deepest candidate checkpoint.
    if (eng->turbo) probe_len = kimi::prefill_dynk::cache_limit(true, n_prompt) + 1u;
#endif
    uint32_t max_blks = nvme_probe
        ? std::min<uint32_t>((probe_len - 1u) >> SCHED_PAGE_SHIFT, eng->max_seq_pages) : 0u;
    const size_t bm_bytes = (max_blks + 7u) >> 3u;
    // Host buffers are allocated before any rank creates state, so a failed allocation is agreed in
    // the fence below instead of leaving a sequence or a restore reservation held on the other ranks.
    std::vector<uint32_t> prompt_copy, all_copy, pages;
    std::vector<uint8_t> has_kda, local_bm, agreed_bm;
    bool host_ok = true;
    // Every return before attach() (a rejected fence, restore or admission) frees a SAM context reserve_spare()
    // constructed for this request; after attach() it is a no-op.
    struct SpareRelease {
        kimi::KimiEngine* e;
        ~SpareRelease() {
            e->seq_sams.release_spare();
            e->charge_sequence_buffers();
        }
    } spare_release{eng};
    try {
        acquire.bind(eng, image_rows);
        prompt_copy.assign(prompt_tokens, prompt_tokens + n_prompt);
        all_copy.reserve(size_t(eng->seq_token_bound(n_prompt)) + 1u);  // commits never reallocate
        all_copy = prompt_copy;
        has_kda.resize(max_blks, 0u);
        local_bm.resize(bm_bytes, 0u);
        agreed_bm.resize(bm_bytes, 0u);
        pages.reserve(max_blks);
        host_ok = eng->seq_sams.reserve_spare(eng->seq_token_bound(n_prompt));
        // The scheduler's copy of the prompt (sched_v7_seq_create), so creation after the fence does not allocate.
        if (sched_v7_reserve_prompt_tokens(eng->sched, n_prompt) != SCHED_OK) host_ok = false;
    } catch (const std::bad_alloc&) {
        host_ok = false;
    }
    const bool reclaim = eng->has_ctrl || eng->side_commit_fence != kimi::KimiEngine::SideCommitFence::idle;
    bool ready = eng->wait_pending_side_commit(eng->stream_main) &&
                 (!reclaim || cudaStreamSynchronize(eng->stream_main) == cudaSuccess);
    // Reclaim before the fence (the stream is idle once `ready`), so a scheduler fault it raises fails the fence on
    // every rank instead of reaching the restore votes or sequence creation.
    if (ready && reclaim) sched_v7_reclaim_retired_slots(eng->sched, sched_v7_current_epoch(eng->sched));
#if KIMI_COALESCE_COLD_PREFIX
    ready = ready && (!eng->comm || kimi_comm_v5_get_error(eng->comm) == COMM_V5_OK);
#endif
    ready = ready && eng->with_sched_fault(KIMI_BATCH_OK) == KIMI_BATCH_OK;
    // Agree before entering either prefix restore or the acquire digest.
    int32_t fence_rc = agree_acquire_fence(eng, ready, host_ok);
    if (fence_rc != KIMI_BATCH_OK) return fence_rc;

    if (nvme_probe) {
        uint32_t l1_blks = 0;
        const uint32_t ram_tokens = sched_v7_probe_restore(eng->sched, prompt_tokens, n_prompt, &l1_blks, &max_blks);
        const uint32_t min_disk_blocks = ram_tokens >> SCHED_PAGE_SHIFT;
        if (int32_t rc = agree_restore_range(eng, l1_blks, min_disk_blocks, max_blks)) return rc;
        if (max_blks > min_disk_blocks) {
            uint32_t local_tot = 0u;
            nvme_cache_probe_image_prefix(
                eng->nvme_cache, prompt_tokens, probe_len, eng->glp_namespace,
                &local_tot, has_kda.data(), max_blks, acquire.images.get());
            for (uint32_t b = min_disk_blocks; b < local_tot && b < max_blks; b++) {
                if (has_kda[b]) local_bm[b >> 3u] |= uint8_t(1u << (b & 7u));
            }
            if (eng->has_ctrl) {
                if (!kimi_comm_v5_ctrl_allreduce_and_bytes(
                        eng->comm, local_bm.data(), agreed_bm.data(), bm_bytes)) {
                    return KIMI_BATCH_ERR_RDMA;
                }
            } else {
                agreed_bm = local_bm;
            }
            uint32_t agreed_end = l1_blks;
            for (uint32_t b = max_blks; b > min_disk_blocks; b--) {
                if (agreed_bm[(b - 1u) >> 3u] & uint8_t(1u << ((b - 1u) & 7u))) {
                    agreed_end = b;
                    break;
                }
            }
            if (agreed_end > l1_blks) {
                const uint32_t n_res = agreed_end - l1_blks;
                pages.assign(n_res, SCHED_INVALID_SLOT);  // n_res <= max_blks: within the reserved capacity
                uint32_t kda_slot = SCHED_INVALID_SLOT;
                SchedPhysicalPlan plan{};
                sched_v7_get_physical_plan(eng->sched, &plan);
                const uint32_t world      = plan.world_size ? plan.world_size : 1u;
                const uint32_t sched_rank = (world > 1u) ? eng->cfg.rank : 0u;
                const size_t st_b = size_t(eng->kda_states.size()) * SCHED_KDA_STATE_FLOATS * sizeof(float);
                const size_t cv_b = size_t(eng->kda_states.size()) * SCHED_KDA_CONV_ELEMS * sizeof(__nv_bfloat16);
                uint8_t* mla_slab = reinterpret_cast<uint8_t*>(sched_v7_get_mla_kv_slab(eng->sched));
                uint8_t* dsa_slab = reinterpret_cast<uint8_t*>(sched_v7_get_dsa_kv_slab(eng->sched));
                uint8_t* bnd_slab = reinterpret_cast<uint8_t*>(sched_v7_get_kv_page_bounds_slab(eng->sched));
                uint8_t* kda_st   = reinterpret_cast<uint8_t*>(sched_v7_get_kda_state_slab(eng->sched));
                uint8_t* kda_cv   = reinterpret_cast<uint8_t*>(sched_v7_get_kda_conv_slab(eng->sched));
                kimi::sched::RestoreAncestors ancestors(eng->sched);
                uint8_t local_ok  = (mla_slab && dsa_slab && bnd_slab && kda_st && kda_cv &&
                                     (st_b + cv_b == plan.kda_slot_bytes) &&
                                     ancestors.prepare(
                                         prompt_tokens, n_prompt, l1_blks, agreed_end, pages.data(), &kda_slot) == SCHED_OK)
                                        ? 1u : 0u;
                if (local_ok) {
                    try {
                        eng->resize_nvme_staging(plan);
                    } catch (const std::bad_alloc&) {
                        local_ok = 0u;  // every rank then aborts the restore after the all_ok reduction
                    }
                }
                // Compute chained keys [0..agreed_end-1] and read+CRC-verify [l1_blks..agreed_end-1]
                // (non-tip blocks pass kda_buf=nullptr, kda_cap=0 -> full CRC32C still verified!)
                bool fence_ok = true;
                NvmeBlockKey parent{0ull, 0ull};
                for (uint32_t b = 0u; b < agreed_end && local_ok; b++) {
                    const uint32_t* tok = prompt_tokens + size_t(b) * SCHED_PAGE_TOKENS;
                    NvmeBlockKey key = nvme_cache_image_chain_key(parent, tok, eng->nvme_env_fingerprint, eng->glp_namespace,
                                                                acquire.images.get(), b * SCHED_PAGE_TOKENS);
                    parent = key;
                    if (b < l1_blks) continue;
                    const uint32_t page = pages[b - l1_blks];
                    if (page == SCHED_INVALID_SLOT || (page & SCHED_PAGE_REPL_BIT) || page % world != b % world) {
                        local_ok = 0u;
                        break;
                    }
                    uint32_t lp = 0u;
                    const bool is_owner = sched_page_decode_local(page, b, sched_rank, world, false, &lp);
                    const bool is_tip   = (b + 1u == agreed_end);
                    size_t got_kv = 0u, got_kda = 0u;
                    int rc = nvme_cache_read_block(
                        eng->nvme_cache, key, tok, eng->glp_namespace,
                        is_owner ? eng->nvme_stage_kv.data() : nullptr,
                        is_owner ? eng->nvme_stage_kv.size() : 0u, &got_kv,
                        is_tip ? eng->nvme_stage_kda.data() : nullptr,
                        is_tip ? eng->nvme_stage_kda.size() : 0u, &got_kda);
                    if (rc != 0 ||
                        (is_owner && got_kv != plan.local_total_page_bytes) ||
                        (is_tip && got_kda != plan.kda_slot_bytes)) {
                        local_ok = 0u;
                        break;
                    }
                    if (is_owner) {
                        if (lp >= plan.gpu_kv_pages_allocated) { local_ok = 0u; break; }
                        const uint8_t* src = eng->nvme_stage_kv.data();
                        if (cudaMemcpyAsync(mla_slab + uint64_t(lp) * plan.local_mla_page_bytes,
                                            src, plan.local_mla_page_bytes,
                                            cudaMemcpyHostToDevice, eng->stream_main) != cudaSuccess ||
                            cudaMemcpyAsync(dsa_slab + uint64_t(lp) * plan.local_dsa_page_bytes,
                                            src + plan.local_mla_page_bytes, plan.local_dsa_page_bytes,
                                            cudaMemcpyHostToDevice, eng->stream_main) != cudaSuccess ||
                            cudaMemcpyAsync(bnd_slab + uint64_t(lp) * plan.local_bounds_page_bytes,
                                            src + plan.local_mla_page_bytes + plan.local_dsa_page_bytes,
                                            plan.local_bounds_page_bytes,
                                            cudaMemcpyHostToDevice, eng->stream_main) != cudaSuccess) {
                            local_ok = 0u;
                            break;
                        }
                    }
                    if (is_tip) {
                        if (cudaMemcpyAsync(kda_st + uint64_t(kda_slot) * st_b,
                                            eng->nvme_stage_kda.data(), st_b,
                                            cudaMemcpyHostToDevice, eng->stream_main) != cudaSuccess ||
                            cudaMemcpyAsync(kda_cv + uint64_t(kda_slot) * cv_b,
                                            eng->nvme_stage_kda.data() + st_b, cv_b,
                                            cudaMemcpyHostToDevice, eng->stream_main) != cudaSuccess) {
                            local_ok = 0u;
                            break;
                        }
                    }
                    // The next disk read reuses the host staging buffers. The final block fences at the vote.
                    if (is_owner && !is_tip && cudaStreamSynchronize(eng->stream_main) != cudaSuccess) {
                        fence_ok = false;
                        local_ok = 0u;
                        break;
                    }
                }
                auto abort = [&] { sched_v7_prefix_cache_abort_restore(eng->sched, n_res, pages.data(), kda_slot); };
                const auto outcome = kimi::sched::finish_disk_restore(
                    local_ok && eng->with_sched_fault(KIMI_BATCH_OK) == KIMI_BATCH_OK,
                    [&] { return fence_ok && cudaStreamSynchronize(eng->stream_main) == cudaSuccess; },
                    [&](uint8_t local, uint8_t& agreed) {
                        return !eng->has_ctrl || kimi_comm_v5_ctrl_allreduce_and_bytes(eng->comm, &local, &agreed, 1u);
                    }, abort);
                using kimi::sched::DiskRestore;
                if (outcome == DiskRestore::cuda_error) return KIMI_BATCH_ERR_CUDA;
                if (outcome == DiskRestore::comm_error) return KIMI_BATCH_ERR_RDMA;
                if (outcome == DiskRestore::commit && sched_v7_prefix_cache_commit_restore(
                        eng->sched, prompt_tokens, l1_blks, agreed_end, pages.data(), kda_slot) != SCHED_OK) abort();
            }
        }
    }

    uint32_t sid = SCHED_INVALID_SEQ;
    SchedPrefixMatch pm{};
    int32_t local_rc;
#if KIMI_COALESCE_COLD_PREFIX
    uint64_t decoding = 0;
    const uint32_t producer = sched_v7_cold_prefix_overlap(eng->sched, prompt_tokens, n_prompt, &decoding);
    if (producer != SCHED_INVALID_SEQ) {
        local_rc = KIMI_BATCH_ERR_PREFIX_WAIT;
    } else
#endif
    {
        SchedStatus st = sched_v7_seq_create(
            eng->sched, prompt_tokens, n_prompt, max_tokens, seed, 1, &sid, &pm);
        local_rc = (st == SCHED_OK) ? KIMI_BATCH_OK
                 : ((st == SCHED_ERR_ADMISSION) ? KIMI_BATCH_ERR_ADMISSION : int32_t(st));
    }
    local_rc = eng->with_sched_fault(local_rc);
    // sched_v7_seq_create zeros a fresh kda_root_slot on stream 0; sync stream 0 before the
    // non-blocking eng->stream_main reads the slot, and before the digest so a failure is agreed.
    const bool sync_acquire = pm.matched_tokens == 0u || (KIMI_PARTIAL_TIP_CACHE && pm.matched_tokens % SCHED_PAGE_TOKENS);
    if (local_rc == KIMI_BATCH_OK && sync_acquire && cudaStreamSynchronize(0) != cudaSuccess) {
        local_rc = KIMI_BATCH_ERR_CUDA;
    }

    // P0 #3: Cross-rank lockstep AcquireDigest + reverse ACK (fails closed on ANY rank mismatch!)
    if (eng->has_ctrl) {
        AcquireDigest local_ad{
            local_rc,
            (local_rc == KIMI_BATCH_OK) ? sid : SCHED_INVALID_SEQ,
            (local_rc == KIMI_BATCH_OK) ? pm.matched_tokens : 0u,
            0u,
#if KIMI_COALESCE_COLD_PREFIX
            local_rc == KIMI_BATCH_OK ? decoding : 0u,
#endif
        };
#if KIMI_COALESCE_COLD_PREFIX
        if (local_rc == KIMI_BATCH_ERR_PREFIX_WAIT) {
            local_ad.seq_id = producer;
            local_ad.reserved = sched_v7_cold_boundary(eng->sched, producer);
        }
#endif
        if (eng->cfg.rank == 0u) {
            if (kimi_comm_v5_bcast_ctrl(eng->comm, &local_ad, sizeof(local_ad)) == 0 ||
                kimi_comm_v5_ctrl_ack(eng->comm, 0u) == 0) {
                std::fprintf(stderr, "[kimi_fast r0] CTRL_BATCH_ACQUIRE digest rejected by follower!\n");
                return KIMI_BATCH_ERR_RDMA;  // the control channel is closed: fatal, not per-request
            }
        } else {
            AcquireDigest r0_ad{};
            bool ok = (kimi_comm_v5_recv_ctrl(eng->comm, &r0_ad, sizeof(r0_ad)) != 0 &&
                       std::memcmp(&r0_ad, &local_ad, sizeof(local_ad)) == 0);
            kimi_comm_v5_ctrl_ack(eng->comm, ok ? 0u : 1u);
            if (!ok) {
                std::fprintf(stderr, "[kimi_fast r%u] CTRL_BATCH_ACQUIRE digest MISMATCH vs r0!\n", eng->cfg.rank);
                return KIMI_BATCH_ERR_STATE;
            }
        }
    }
#if KIMI_COALESCE_COLD_PREFIX
    if (local_rc == KIMI_BATCH_ERR_PREFIX_WAIT && out_seq_id) *out_seq_id = producer;
#endif
    if (local_rc != KIMI_BATCH_OK) return local_rc;

    auto& m = reset_batch_seq(eng, sid, n_prompt);
    m.cache_images = acquire.images;
#if KIMI_VISION
    if (image_rows) eng->vision.begin_batch_image(sid, image_rows, pm.matched_tokens);
#endif
    m.active            = true;
    m.seq_id            = sid;
    m.temp              = temp;
    m.top_p             = top_p;
    m.seed              = seed;
    m.max_tokens        = eng->kv_admission_cap
        ? sched_v7_serving_max_tokens(n_prompt, max_tokens, eng->max_context_tokens) : max_tokens;
    m.generated         = 0u;
    m.prefix_hit_tokens = pm.matched_tokens;
#if KIMI_COALESCE_COLD_PREFIX
    m.cold_producers = decoding;
#endif
#if KIMI_DSPARK_CTX_WITH_TIP
    m.previous_draft_tip = pm.cache_node_id;
#endif
    m.prefill_pos       = pm.matched_tokens;
    m.in_decode         = false;
    m.dspark_slot        = -1;
    m.dspark_kv_min_pos  = pm.matched_tokens;
    m.dspark_kv_len      = pm.matched_tokens;
    m.dspark_pending_n   = 0u;
    m.dspark_pending_pos = pm.matched_tokens;
    m.prompt_tokens     = std::move(prompt_copy);
    m.all_tokens        = std::move(all_copy);
    // The cached prefix enters the sequence's SAM index on the helper thread while the prefill pass runs; the first
    // access to the index joins it. The prompt storage stays unchanged until release, which joins first.
    eng->seq_sams.ingest_prefix_async(sid, m.prompt_tokens.data(), m.prefill_pos);

    if (out_seq_id) *out_seq_id = sid;
    if (out_prefix_hit_tokens) *out_prefix_hit_tokens = pm.matched_tokens;
    return KIMI_BATCH_OK;
}

#if KIMI_DSPARK_CTX_WITH_TIP
// Save once when a C=1 ring is relinquished. A turn ending on or just
// beyond a page may still hold its last accepted rows as unprojected taps.
static int32_t save_c1_draft_tip(kimi::KimiEngine* eng, uint64_t incoming = 0) {
    const uint32_t sid = std::exchange(eng->draft_tip_owner, SCHED_INVALID_SEQ);
    if (sid == SCHED_INVALID_SEQ || !eng->dspark_ctx || !eng->cfg.enable_dspark) return KIMI_BATCH_OK;
    const uint32_t pos = eng->draft_tip_pos;
    uint32_t end = pos - pos % SCHED_PAGE_TOKENS;
    uint64_t node = 0;
    while (end && pos - end < DSPARK_SLIDING_WINDOW + SCHED_PAGE_TOKENS) {
        node = kimi::sched::draft_checkpoint(*eng->sched, sid, end);
        if (node) break;
        end -= SCHED_PAGE_TOKENS;
    }
    if (!node) return KIMI_BATCH_OK;
    const uint32_t pending = eng->pending_dspark_taps;
    int32_t rc = KIMI_BATCH_OK;
    if (pending && pending <= pos && end > pos - pending) {
        // Raw taps can enter a TP projection. All ranks must pass the side-stream fence first.
        if (!eng->wait_pending_side_commit(eng->stream_main)) rc = KIMI_BATCH_ERR_CUDA;
        if (eng->has_ctrl) rc = eng->sync_ctrl_status(rc);
        if (rc != KIMI_BATCH_OK) return rc;
        // Publication can also happen at the EDV boundary while the sequence continues.
        const bool projected = eng->pending_dspark_ctx_preproj;
        rc = eng->flush_pending_dspark_taps(pos - pending, eng->stream_main);
        eng->pending_dspark_taps = pending;
        eng->pending_dspark_ctx_preproj = projected;
    }
    if (rc == KIMI_BATCH_OK) {
        rc = dspark_tree_save_tip(eng->dspark_ctx, &eng->batch_seqs[sid].previous_draft_tip, node, end,
                                  incoming, eng->stream_main);
    }
    return eng->has_ctrl ? eng->sync_ctrl_status(rc) : rc;
}

// The anchor takes one attention position. A longer suffix has no use for a cached row.
static uint64_t prefill_draft_node(kimi::KimiEngine* eng, const kimi::BatchSeqMeta& m) {
    if (!m.prefill_pos || m.prompt_tokens.size() - m.prefill_pos >= DSPARK_SLIDING_WINDOW - 1) return 0;
    return m.prefill_pos == m.prefix_hit_tokens ? m.previous_draft_tip :
           kimi::sched::draft_checkpoint(*eng->sched, m.seq_id, m.prefill_pos);
}

static bool has_prefill_draft_tip(kimi::KimiEngine* eng, const kimi::BatchSeqMeta& m) {
    if (!eng->cfg.enable_dspark || !eng->dspark_ctx) return false;
    return eng->holds_draft_tip(m.seq_id, m.prefill_pos) ||
           dspark_tree_has_tip(eng->dspark_ctx, prefill_draft_node(eng, m), m.prefill_pos);
}

// Called after the suffix chunk is admitted, before it writes the ring or pending taps.
static int32_t prepare_prefill_draft(kimi::KimiEngine* eng, const kimi::BatchSeqMeta& m) {
    if (!eng->dspark_ctx || eng->holds_draft_tip(m.seq_id, m.prefill_pos)) return KIMI_BATCH_OK;
    const uint64_t node = prefill_draft_node(eng, m);
    if (int rc = save_c1_draft_tip(eng, node)) return rc;
    if (!m.prefill_pos) return KIMI_BATCH_OK;  // the fresh prefill resets the ring
    eng->reset_dspark_ctx();
    dspark_tree_set_kv_min_pos(eng->dspark_ctx, m.prefill_pos);
    if (!dspark_tree_has_tip(eng->dspark_ctx, node, m.prefill_pos)) return KIMI_BATCH_OK;
    int32_t rc = dspark_tree_restore_tip(eng->dspark_ctx, node, m.prefill_pos, eng->stream_main);
    return eng->has_ctrl ? eng->sync_ctrl_status(rc) : rc;
}
#endif  // KIMI_DSPARK_CTX_WITH_TIP

// Agree on the KDA copy and arena allocation, then agree on page staging before gathering. Both outcomes are voted,
// so a failure fails the request on every rank and the engine keeps serving: the caller has already flushed the
// previous C=1 owner (c1_mirror_seq_id is invalid until a restore succeeds), and a held compact-mirror Tier 1 is
// retired by the next mirror step of another sequence (begin_mirror_step), so nothing here needs abort_step.
static int32_t restore_c1_target(kimi::KimiEngine* eng, uint32_t sid, uint32_t root_slot, uint32_t pos,
                                 bool restore_pages) {
    int32_t rc = eng->sync_kda_slot_to_engine(root_slot, eng->stream_main) ? KIMI_BATCH_OK : KIMI_BATCH_ERR_CUDA;
    if (rc == KIMI_BATCH_OK && restore_pages && eng->sharded_kv && !eng->ensure_batch_arena_ready(false))
        rc = KIMI_BATCH_ERR_OOM;
    rc = eng->sync_ctrl_status(rc);
    if (rc != KIMI_BATCH_OK) return rc;
    const bool restored = eng->sync_sched_pages_to_ctx_pools(sid, pos, eng->stream_main, restore_pages);
    return eng->sync_ctrl_status(restored ? KIMI_BATCH_OK : KIMI_BATCH_ERR_CUDA);
}

// A C=1 prefill that starts at m.prefill_pos > 0 (prefix hit, or a sequence entering C=1 mid-prefill after a
// concurrent C>=2 peer finished) restores the engine-owned working state from the scheduler: the exact KDA/conv
// state of the root slot, the cached MLA pages when the replicated ctx_pools path will read them, and a fresh drafter
// context and SAM session from the prompt prefix.
int32_t c1_prefill_restore(kimi::KimiEngine* eng, uint32_t sid, const kimi::BatchSeqMeta& m,
                           const SchedSeqInfo& info, bool use_ctx_pf_whole) {
    if (int rc = restore_c1_target(eng, sid, info.kda_root_slot, m.prefill_pos, use_ctx_pf_whole)) return rc;
#if !KIMI_DSPARK_CTX_WITH_TIP  // with it, prepare_prefill_draft resets or restores the drafter window
    if (eng->has_dspark_ctx()) {
        eng->reset_dspark_ctx();
        if (eng->dspark_ctx) dspark_tree_set_kv_min_pos(eng->dspark_ctx, m.prefill_pos);
    }
#endif
    eng->c1_sam_prompt_prefix(m);
    eng->has_prev_draft_tree = false;
    eng->has_pending_tree_commit = false;
    return KIMI_BATCH_OK;
}

// Largest C=1 prefill chunk. It is read once when a C=1 run starts (KimiEngine::C1PrefillRun), as the single-call
// loop did, so the chunk plan cannot depend on how many calls the run takes.
uint32_t c1_prefill_max_chunk(const kimi::KimiEngine* eng) {
    uint32_t max_pf_chunk = eng->use_prefill_v7 ? eng->pf_v7_chunk_m : kimi::PF_CHUNK_MAX;
#ifdef KIMI_HAS_PREFILL_V7
    if (eng->use_prefill_v7 && eng->pf_v7_ws.initialized) {
        max_pf_chunk = eng->pf_v7_ws.cfg.max_chunk_m;
    }
#endif
    return max_pf_chunk;
}

static void publish_c1_logprobs(kimi::KimiEngine* eng, kimi::BatchSeqMeta& m) {
    if (m.top_logprobs && eng->cfg.rank == 0u) {
#if KIMI_LONE_DECODER_FAST_PATH || KIMI_SHORT_SUFFIX_DECODE_PASS || KIMI_COALESCE_COLD_PREFIX
        // The engine and the sequence retain storage for one head result after each transfer.
        m.last_logprobs.swap(eng->last_step_logprobs);
#else
        m.last_logprobs = std::move(eng->last_step_logprobs);
#endif
        eng->last_step_logprobs.clear();
    } else {
        m.last_logprobs.clear();
    }
}

// Result of a C=1 prefill step that returns between chunks: the report the concurrent path gives a sequence that is
// still prefilling (no token, kv_pos = prefill position).
int32_t c1_prefill_yield(kimi::BatchSeqMeta& m, uint32_t sid, KimiBatchSeqResult* out_res) {
    m.last_logprobs.clear();
    if (out_res) {
        std::memset(out_res, 0, sizeof(*out_res));
        out_res->seq_id = sid;
        out_res->kv_pos = m.prefill_pos;
        out_res->status = KIMI_BATCH_OK;
        out_res->flags  = KIMI_BATCH_RES_PREFILLING;
        if (m.prefix_hit_tokens > 0u) out_res->flags |= KIMI_BATCH_RES_PREFIX_HIT;
    }
    return KIMI_BATCH_OK;
}

// The prompt's last chunk committed with first token `tok0`: the sequence enters C=1 decode.
int32_t c1_prefill_finish(kimi::KimiEngine* eng, uint32_t sid, kimi::BatchSeqMeta& m, uint32_t tok0,
                          uint32_t init_prefill_pos, KimiBatchSeqResult* out_res) {
    const uint32_t n_prompt = uint32_t(m.prompt_tokens.size());
    m.in_decode        = true;
    m.next_input_token = tok0;
    m.generated       += 1u;
    m.all_tokens.push_back(tok0);
    publish_c1_logprobs(eng, m);
    eng->c1_mirror_seq_id = sid;
#if KIMI_PARTIAL_TIP_CACHE
    m.tip_mirror_gen = eng->c1_work_gen;
    m.tip_root_current = false;
#endif
    if ((init_prefill_pos == 0u && eng->has_dspark_ctx()) ||
        (init_prefill_pos > 0u && eng->dspark_ctx != nullptr)) {
        eng->c1_prime.prime(sid, n_prompt);
    } else {
        eng->invalidate_dspark_prime();
    }

    if (out_res) {
        std::memset(out_res, 0, sizeof(*out_res));
        out_res->seq_id     = sid;
        out_res->num_tokens = 1u;
        out_res->tokens[0]  = tok0;
        out_res->kv_pos     = n_prompt;
        out_res->status     = KIMI_BATCH_OK;
        if (m.prefix_hit_tokens > 0u) out_res->flags |= KIMI_BATCH_RES_PREFIX_HIT;
        if (m.max_tokens > 0u && m.generated >= m.max_tokens) out_res->flags |= KIMI_BATCH_RES_FINISHED;
    }
    return KIMI_BATCH_OK;
}

int32_t c1_map_sched_err(SchedStatus st) {
    if (st == SCHED_OK) return KIMI_BATCH_OK;
    if (st == SCHED_ERR_ADMISSION) return KIMI_BATCH_ERR_ADMISSION;
    if (st == SCHED_ERR_OOM) return KIMI_BATCH_ERR_OOM;
    if (st == SCHED_ERR_CUDA) return KIMI_BATCH_ERR_CUDA;
    return KIMI_BATCH_ERR_STATE;
}

// Workspace of a replicated-path C=1 chunk, agreed on every rank before any reservation.
int32_t c1_ensure_replicated_ws(kimi::KimiEngine* eng, uint32_t start_pos, uint32_t chunk
#if KIMI_TURBO_PREFILL_DYNK
                                , uint32_t prompt_remaining
#endif
                                ) {
    int32_t ws_rc = KIMI_BATCH_OK;
    if (use_chunk_prefill(eng, start_pos, chunk
#if KIMI_TURBO_PREFILL_DYNK
                          , prompt_remaining
#endif
                          )) {
#ifdef KIMI_HAS_PREFILL_V7
        if (eng->use_prefill_v7) {
            if (!eng->ensure_pf_v7_ws()) ws_rc = KIMI_BATCH_ERR_OOM;
        } else
#endif
        if (!eng->pf_ws.alloc(eng->has_dspark_loaded(), kimi::PF_CHUNK_MAX)) {
            ws_rc = KIMI_BATCH_ERR_OOM;
        }
    }
    if (eng->has_ctrl) ws_rc = eng->sync_ctrl_status(ws_rc);
    return ws_rc;
}

// Workspace, batch arena and DSA scratch of a sharded-path C=1 chunk ending at end_pos, agreed on every rank before
// any reservation.
int32_t c1_ensure_sharded_ws(kimi::KimiEngine* eng, uint32_t end_pos, bool sh_use_v7) {
    int32_t ws_rc = KIMI_BATCH_OK;
    uint32_t pre_pf_need_cap = 0u;
    const uint32_t n_lp_e = (end_pos + SCHED_PAGE_TOKENS - 1u) >> SCHED_PAGE_SHIFT;
    bool ws_ok = false;
    if (sh_use_v7) {
#ifdef KIMI_HAS_PREFILL_V7
        ws_ok = eng->ensure_pf_v7_ws();
#endif
    } else {
        ws_ok = eng->pf_ws.alloc(eng->has_dspark_loaded(), 256u);
    }
    if (!ws_ok || !eng->ensure_batch_arena_ready(false)) {
        ws_rc = KIMI_BATCH_ERR_OOM;
    } else if (n_lp_e > eng->batch_arena.max_lpt_pages) {
        ws_rc = KIMI_BATCH_ERR_INVALID_ARG;
    } else {
        const uint32_t kv_w = eng->cfg.world_size;
        const uint32_t est_own = (kv_w > 1u) ? ((n_lp_e + kv_w - 1u) / kv_w + 3u) : n_lp_e;
        const uint32_t blks_bkt = kimi::dsa_blks_bucket(est_own + 1u);
        pre_pf_need_cap = blks_bkt * SCHED_PAGE_TOKENS;
        const uint32_t prev_synced_cap  = kimi::get_synced_dsa_scr_cap(&eng->batch_arena);
        const uint32_t prev_synced_rows = kimi::get_synced_dsa_scr_rows(&eng->batch_arena);
        if (eng->batch_arena.needs_dsa_score_scratch_realloc(pre_pf_need_cap, CTX_V6_MAX_TREE_M) ||
            pre_pf_need_cap > prev_synced_cap ||
            CTX_V6_MAX_TREE_M > prev_synced_rows) {
            eng->invalidate_batch_decode_graphs();
        }
        if (!eng->batch_arena.ensure_dsa_score_scratch(pre_pf_need_cap, CTX_V6_MAX_TREE_M, nullptr, eng->stream_main)) {
            ws_rc = KIMI_BATCH_ERR_OOM;
        }
    }
    if (eng->has_ctrl) ws_rc = eng->sync_ctrl_status(ws_rc);
    if (ws_rc != KIMI_BATCH_OK) {
        eng->invalidate_batch_decode_graphs();
        kimi::reset_synced_dsa_scr(&eng->batch_arena);
        return ws_rc;
    }
    if (pre_pf_need_cap > 0u) {
        kimi::note_synced_dsa_scr(&eng->batch_arena, pre_pf_need_cap, CTX_V6_MAX_TREE_M);
    }
    return KIMI_BATCH_OK;
}

// Post-forward part of a C=1 prefill chunk on this rank: the replicated path's KV range into the scheduler pages, the
// KDA state into the root at a page boundary (stream synchronized there), and the scheduler finalize, which registers
// the completed blocks at a page boundary. Returns the local status; the caller agrees it on every rank.
int32_t c1_prefill_commit_chunk(kimi::KimiEngine* eng, uint32_t sid, kimi::BatchSeqMeta& m, uint32_t chunk,
                                uint32_t reg_prefix, uint32_t kda_sync_slot, bool replicated
#if defined(KIMI_HAS_PREFILL_V7) && KIMI_PREFILL_SUPERCHUNK
                                , bool defer_spill = false
#endif
                                ) {
    if (replicated && !eng->sync_ctx_pools_range_to_sched(sid, m.prefill_pos, chunk, eng->stream_main)) {
        return KIMI_BATCH_ERR_CUDA;
    }
    if (reg_prefix != 0u && kda_sync_slot != SCHED_INVALID_SLOT) {
        if (!eng->sync_engine_to_kda_slot(kda_sync_slot, eng->stream_main)) {
            return KIMI_BATCH_ERR_CUDA;
        }
    }
    if (cudaGetLastError() != cudaSuccess) return KIMI_BATCH_ERR_CUDA;
    if (reg_prefix != 0u) {
        if (cudaStreamSynchronize(eng->stream_main) != cudaSuccess) return KIMI_BATCH_ERR_CUDA;
        if (eng->comm && kimi_comm_v5_get_error(eng->comm) != COMM_V5_OK) return KIMI_BATCH_ERR_RDMA;
        sched_v7_reclaim_retired_slots(eng->sched, sched_v7_current_epoch(eng->sched));
    }
    SchedStatus fst = sched_v7_c1_finalize_step(
        eng->sched, sid, nullptr, chunk, 1u, reg_prefix, kda_sync_slot, eng->stream_main);
    if (fst != SCHED_OK) return c1_map_sched_err(fst);
    uint32_t spill_slot = reg_prefix != 0u ? kda_sync_slot : SCHED_INVALID_SLOT;
#if defined(KIMI_HAS_PREFILL_V7) && KIMI_PREFILL_SUPERCHUNK
    if (defer_spill) spill_slot = SCHED_INVALID_SLOT;
#endif
    finish_finalized_prefill(eng, sid, m, chunk, spill_slot);
    return KIMI_BATCH_OK;
}

// One prefill pass per follow-up turn (sched/prefill_plan.h). A merged pass runs the chunks the plan would run
// from its start as one forward pass, takes their KDA checkpoints inside the pass, and is published only after every
// rank agreed it ran with no row-coupled fallback; otherwise it is redone with the chunk plan. So every state it
// publishes is the one the chunk plan publishes.
constexpr bool kPrefillOnePass = KIMI_PREFILL_ONE_PASS != 0;
static_assert(SCHED_V7_PLAN_MAX_CKPTS == kimi::PrefillKdaCkpts::kMax &&
                  SCHED_V7_C1_MAX_KDA_CKPTS == kimi::PrefillKdaCkpts::kMax,
              "one interior checkpoint bound");

// Merge limits of the one-pass plan for this pass (SchedV7C1MergeLimits), or false where no pass may merge: the
// switch is off, the sharded prefill_v7 workspace (which fixes the attention paths) is not set up yet, the MoE
// fallback trace is missing, --turbo outside the guarded HYBRID trial, the C=1 SAM session is the
// engine's (a redone pass would append the prompt twice), or this run already redid a merged pass.
bool c1_merge_limits(kimi::KimiEngine* eng, bool sh_use_v7, bool no_merge, SchedV7C1MergeLimits& lim) {
#ifdef KIMI_HAS_PREFILL_V7
    if (eng->turbo) {
#if KIMI_TM18
        // Only QKVG is W4 in HYBRID. Both the <256-row direct QKVG path
        // and the staged path expand it to MXFP8 before the dot product.
        if (kimi::turbo_profile() != kimi::kTurboProfileHybrid || eng->weights_v7_repacked ||
            !eng->rdma_enabled || !eng->tp6_sharded_moe_dense || !eng->has_ctrl || eng->cfg.world_size != 6u ||
            !eng->opt_moe_prewht_fc1 || !eng->opt_moe_postwht_4pass || !eng->turbo_prefill_fp8() ||
            eng->glp || eng->glp_collector || eng->glp_capture || eng->num_layers != KIMI_NUM_LAYERS) return false;
#else
        return false;
#endif
    }
    if (!kPrefillOnePass || !sh_use_v7 || no_merge || !eng->pf_v7_ws.initialized ||
        !eng->pf_v7_ws.moe_sign_trace || eng->c1_seq_sam() == nullptr) {
        return false;
    }
    const uint32_t one_stage_cap = std::min(eng->pf_v7_ws.sh_tmp_cap, eng->pf_v7_ws.sh_tmp_dsa_cap);
    lim.min_start  = KIMI_IDX_KEEP;
    lim.path_split = std::min(kimi::SHARDED_PF_2STAGE_MIN_KV, one_stage_cap);
    lim.max_end    = eng->pf_v7_ws.sh_tmp_cap;
    return true;
#else
    (void)eng; (void)sh_use_v7; (void)no_merge; (void)lim;
    return false;
#endif
}

// The checkpoint slots and extra pages a merged pass holds from its prepare to its commit. Every way out of the pass
// (returns and exceptions) releases the slots it did not finalize: after its forward the stream is synchronized
// first, since a failed forward may still be copying into them. The reservation never outlives one native call, so
// no sequence release can meet one.
struct C1MergedPass {
    kimi::KimiEngine* eng;
    uint32_t sid;
    kimi::PrefillKdaCkpts ck{};
    uint32_t pages_before = 0u;
    C1MergedPass(kimi::KimiEngine* e, uint32_t s) : eng(e), sid(s) {}
    C1MergedPass(const C1MergedPass&) = delete;
    C1MergedPass& operator=(const C1MergedPass&) = delete;
#if defined(KIMI_HAS_PREFILL_V7) && KIMI_PREFILL_SUPERCHUNK
    bool staged_prefix = false;
#endif
    ~C1MergedPass() {
#if defined(KIMI_HAS_PREFILL_V7) && KIMI_PREFILL_SUPERCHUNK
        if (staged_prefix) sched_v7_discard_staged_prefix(eng->sched);
#endif
        release();
    }
    void release() {
        if (ck.n == 0u) return;
        (void)cudaStreamSynchronize(eng->stream_main);
        sched_v7_c1_release_kda_ckpts(eng->sched, ck.slots, ck.n);
        ck.n = 0u;
    }
    // A merged prepare that not every rank agreed: its slots and pages go back, the sequence is as before.
    void unprepare() { shrink_to(0u); }
    // Back to what the chunk plan's prepare holds for a chunk ending at `keep_end`: the checkpoint slots and the pages
    // past that chunk return to their pools in the reverse order of their allocation, so the pools are exactly as if
    // only the chunk had been prepared (0 = as before the prepare). The forward that wrote them, if it ran, is done.
    void shrink_to(uint32_t keep_end) {
        if (ck.n == 0u) return;
        (void)cudaStreamSynchronize(eng->stream_main);
        const uint32_t keep_pages = std::max(pages_before, (keep_end + SCHED_PAGE_TOKENS - 1u) >> SCHED_PAGE_SHIFT);
        sched_v7_c1_unprepare_prefill_pass(eng->sched, sid, keep_pages, ck.slots, ck.n);
        ck.n = 0u;
    }
};

// Prepare agreement of a pass the plan merged: the one byte agree_recoverable_status exchanges (so ranks whose plan
// did not merge, which call that function, take part in the same exchange), with bit 2 set by a rank whose prepare
// took the merge. The AND tells every rank whether all of them did; a rank that merged alone shrinks back to the
// plan's chunk, so every rank runs the same forward pass.
int32_t agree_merged_prepare(kimi::KimiEngine* eng, int32_t local_rc, bool merged_local, bool& merged_all) {
    merged_all = false;
    if (!eng->has_ctrl) {
        merged_all = merged_local && local_rc == KIMI_BATCH_OK;
        return local_rc;
    }
    local_rc = eng->with_sched_fault(local_rc);
    uint8_t local_b = (local_rc == KIMI_BATCH_OK) ? uint8_t(1u | (merged_local ? 4u : 0u))
                    : ((local_rc == KIMI_BATCH_ERR_ADMISSION) ? 2u : 0u);
    uint8_t global_b = 0u;
    if (kimi_comm_v5_ctrl_allreduce_and_bytes(eng->comm, &local_b, &global_b, 1u) == 0) {
        return (local_rc != KIMI_BATCH_OK && local_rc != KIMI_BATCH_ERR_ADMISSION) ? local_rc : KIMI_BATCH_ERR_RDMA;
    }
    if ((global_b & 3u) == 1u) {
        merged_all = (global_b & 4u) != 0u;
        return KIMI_BATCH_OK;
    }
    if (global_b == 2u) return KIMI_BATCH_ERR_ADMISSION;
    const int32_t non_adm_rc = (local_rc != KIMI_BATCH_OK && local_rc != KIMI_BATCH_ERR_ADMISSION)
                                   ? local_rc : KIMI_BATCH_ERR_STATE;
    const int32_t fatal_rc = eng->sync_ctrl_status(non_adm_rc);
    return (fatal_rc != KIMI_BATCH_OK && fatal_rc != KIMI_BATCH_ERR_ADMISSION) ? fatal_rc : KIMI_BATCH_ERR_STATE;
}

// Prepare step of a pass the plan merged: the scheduler admits the merge only if its extra pages and slots are free
// now; otherwise it prepares the plan's chunk and `pass` becomes that chunk.
SchedStatus c1_prepare_merged_pass(kimi::KimiEngine* eng, SchedV7C1PrefillPass& pass, uint32_t pos,
                                   C1MergedPass& held, uint32_t* kda_sync_slot, uint32_t* need_kda_sync) {
    uint32_t slots[kimi::PrefillKdaCkpts::kMax] = {};
    uint32_t merged = 0u, pages_before = 0u;
    const SchedStatus st = sched_v7_c1_prepare_prefill_pass(
        eng->sched, held.sid, pos + pass.chunk, pos + pass.len, pass.n_ckpt, kda_sync_slot, need_kda_sync, slots,
        &merged, &pages_before, eng->stream_main);
    if (st != SCHED_OK || merged == 0u) {
        pass = SchedV7C1PrefillPass{pass.chunk, pass.chunk, 0u, {0u}};
        return st;
    }
    held.pages_before = pages_before;
    held.ck.n = pass.n_ckpt;
    for (uint32_t i = 0u; i < held.ck.n; i++) {
        held.ck.rows[i]  = pass.ckpt[i] - pos;
        held.ck.slots[i] = slots[i];
    }
#if defined(KIMI_HAS_PREFILL_V7) && KIMI_PREFILL_SUPERCHUNK
    if (pass.len > kimi_v7::MOE_V7_MAX_M) {
        const auto status = sched_v7_stage_prefill_prefix(eng->sched, held.sid, pos + pass.len);
        held.staged_prefix = status == SCHED_OK;
        return status;
    }
#endif
    return SCHED_OK;
}

// No row of the merged pass on this rank depends on rows after it through a pass-wide decision: no MLA layer took a
// row-coupled path and no routed-MoE layer tripped its chunk-wide fallback (a flag set at the launch's setup and clear
// at its end, PrefillV7RunArgs::moe_sign_trace). The stream is synchronized.
bool c1_merged_pass_row_local(kimi::KimiEngine* eng, bool& read_ok) {
#ifdef KIMI_HAS_PREFILL_V7
    if (eng->pf_row_coupled != 0u || !eng->pf_v7_ws.moe_sign_trace) return false;
    uint32_t tr[KIMI_NUM_LAYERS * 4u];
    if (cudaMemcpy(tr, eng->pf_v7_ws.moe_sign_trace, sizeof(tr), cudaMemcpyDeviceToHost) != cudaSuccess) {
        read_ok = false;
        return false;
    }
    for (uint32_t l = 0u; l < KIMI_NUM_LAYERS; l++) {
        const uint32_t* t = tr + 4u * l;
#if KIMI_TM18
        if (eng->turbo && !eng->layers[l].is_dense_ffn && !kimi::tm18::certified(t)) return false;
#endif
#if KIMI_PREFILL_SUPERCHUNK
        if (eng->pf_segmented_flags) {
            if ((t[2] & ~t[0]) || (t[3] & ~t[1])) return false;
            continue;  // Cleared bits recomputed only their own original slice.
        }
#endif
        if ((t[0] != 0u && t[2] == 0u) || (t[1] != 0u && t[3] == 0u)) return false;
    }
    return true;
#else
    (void)eng; (void)read_ok;
    return false;
#endif
}

#if KIMI_PREFILL_ONE_PASS_FORCE_REDO
// Test build: every KIMI_PREFILL_ONE_PASS_FORCE_REDO-th agreed merged pass counts as row-coupled, exactly where the
// traced fallback flags enter the vote below (after they were read). The counters only move once the vote agreed,
// so they stay equal on every rank.
bool c1_force_redo_due(const kimi::KimiEngine* eng) {
    return (eng->pf_merged_passes + 1u) % uint64_t(KIMI_PREFILL_ONE_PASS_FORCE_REDO) == 0u;
}
void c1_force_redo_count(kimi::KimiEngine* eng, bool forced) {
    ++eng->pf_merged_passes;
    if (!forced) return;
    ++eng->pf_forced_redos;
    if (eng->cfg.rank == 0u) {
        std::fprintf(stderr, "[one-pass] forced redo #%llu seq=%u tokens=%u\n",
                     (unsigned long long)eng->pf_forced_redos, eng->pf_vote_sid, eng->pf_vote_len);
    }
}
#endif

// One AND vote over every rank's {forward, stream and comm OK} and {pass row-local}, before anything of the merged
// pass is published. Returns the agreed failure, or OK with `row_local_all`.
int32_t c1_merged_pass_vote(kimi::KimiEngine* eng, KimiFastStatus frc, bool& row_local_all,
                            bool merged = true) {
    int32_t local = (frc == KIMI_FAST_OK) ? KIMI_BATCH_OK : int32_t(frc);
    if (local == KIMI_BATCH_OK &&
        (cudaGetLastError() != cudaSuccess || cudaStreamSynchronize(eng->stream_main) != cudaSuccess)) {
        local = KIMI_BATCH_ERR_CUDA;
    }
    if (local == KIMI_BATCH_OK && eng->comm && kimi_comm_v5_get_error(eng->comm) != COMM_V5_OK) {
        local = KIMI_BATCH_ERR_RDMA;
    }
#if defined(KIMI_HAS_PREFILL_V7) && KIMI_PREFILL_SUPERCHUNK
    if (eng->pf_segmented_flags && local == KIMI_BATCH_OK) {
        sched_v7_reclaim_retired_slots(eng->sched, sched_v7_current_epoch(eng->sched));
        local = eng->with_sched_fault(local);
    }
#endif
    bool read_ok = true;
#if KIMI_PREFILL_ONE_PASS_FORCE_REDO
    const bool forced = merged && c1_force_redo_due(eng);
#else
    (void)merged;
    constexpr bool forced = false;
#endif
    const bool certified = (local == KIMI_BATCH_OK) && c1_merged_pass_row_local(eng, read_ok);
    const bool row_local = certified && !forced;
    if (!read_ok) local = KIMI_BATCH_ERR_CUDA;
    uint8_t local_b = uint8_t((local == KIMI_BATCH_OK ? 1u : 0u) | (row_local ? 2u : 0u));
#if KIMI_TM18
    // Carry the actual vote separately so a forced retry can validate
    // precisely the passes that the timing build would publish.
    if (eng->turbo && certified) local_b |= 8u;
#endif
#if defined(KIMI_HAS_PREFILL_V7) && KIMI_PREFILL_SUPERCHUNK
    // Bit 2 reports byte parity on debug ranks. Release ranks have no comparison to fail.
    local_b |= 4u;
#if KIMI_PREFILL_SUPERCHUNK_CHECK
    auto& check = eng->pf_v7_ws.moe_sc;
    if (eng->pf_segmented_flags && check.super_diffs != check.reported_diffs)
        local_b &= uint8_t(~6u);  // Redo on every rank through the usual row-local vote.
#endif
#endif
    uint8_t global_b = local_b;
    if (eng->has_ctrl && kimi_comm_v5_ctrl_allreduce_and_bytes(eng->comm, &local_b, &global_b, 1u) == 0) {
        return (local != KIMI_BATCH_OK) ? local : KIMI_BATCH_ERR_RDMA;
    }
    if ((global_b & 1u) == 0u) return (local != KIMI_BATCH_OK) ? local : KIMI_BATCH_ERR_STATE;
#if defined(KIMI_HAS_PREFILL_V7) && KIMI_PREFILL_SUPERCHUNK_CHECK
    if (eng->pf_segmented_flags) check.finish_super_step((global_b & 4u) != 0u);
#endif
    row_local_all = (global_b & 2u) != 0u;
#if KIMI_TM18
    if (eng->turbo) eng->tm18_stats.clean_vote = (global_b & 8u) != 0u;
#endif
#if KIMI_PREFILL_ONE_PASS_FORCE_REDO
    if (merged) c1_force_redo_count(eng, forced);
#endif
    return KIMI_BATCH_OK;
}

// A merged pass some rank ran with a row-coupled fallback is redone with the chunk plan from its start: the root
// slot holds the KDA state and conv history at the start (copied before the forward); nothing of the pass was
// published (that waits for the vote). The reservation shrinks to what the chunk plan's first pass holds (its pages,
// no checkpoint slot), so the pools match the chunk plan's from here. The drafter keeps its context: the chunk plan's
// passes ingest the same tap positions again, overwriting the merged pass's, and only the last row the merged pass
// held back for the first draft step is dropped, so the chunk plan's first pass does not flush it at the wrong
// position. The local outcome is agreed on every rank (this path only).
int32_t c1_redo_merged_pass(kimi::KimiEngine* eng, kimi::BatchSeqMeta& m, uint32_t root_slot, uint32_t first_end,
                            C1MergedPass& held) {
    held.shrink_to(first_end);  // the chunk plan's first pass holds the pages up to its end, no checkpoint slot
    int32_t rc = eng->sync_kda_slot_to_engine(root_slot, eng->stream_main) ? KIMI_BATCH_OK : KIMI_BATCH_ERR_CUDA;
#if KIMI_DSPARK_CTX_WITH_TIP
    dspark_tree_rewind_tip_range(eng->dspark_ctx, m.prefill_pos);
#endif
    eng->pending_dspark_taps = 0u;
    eng->pending_dspark_ctx_preproj = false;
    eng->last_step_logprobs.clear();  // the discarded head's logprobs (the chunk plan's last pass makes its own)
    m.last_logprobs.clear();
    if (rc == KIMI_BATCH_OK && cudaStreamSynchronize(eng->stream_main) != cudaSuccess) rc = KIMI_BATCH_ERR_CUDA;
    if (eng->has_ctrl) rc = eng->sync_ctrl_status(rc);
    return rc;
}

// Interior checkpoints of an agreed merged pass, in order: the prefill advances to the checkpoint's page boundary and
// registers the blocks it completed with the checkpoint's slot, exactly as a chunk ending there does with the root
// (c1_prefill_commit_chunk: finalize, NVMe spill, SAM sync), then the pass drops its reference to the slot.
int32_t c1_prefill_commit_ckpts(kimi::KimiEngine* eng, uint32_t sid, kimi::BatchSeqMeta& m, kimi::PrefillKdaCkpts& ck
#if defined(KIMI_HAS_PREFILL_V7) && KIMI_PREFILL_SUPERCHUNK
                                , bool defer_spill = false
#endif
                                ) {
    sched_v7_reclaim_retired_slots(eng->sched, sched_v7_current_epoch(eng->sched));
    const uint32_t start = m.prefill_pos;
    for (uint32_t i = 0u; i < ck.n; i++) {
        const uint32_t count = start + ck.rows[i] - m.prefill_pos;
        const SchedStatus fst = sched_v7_c1_finalize_prefill_ckpt(eng->sched, sid, count, ck.slots[i]);
        if (fst != SCHED_OK) return c1_map_sched_err(fst);
        uint32_t spill_slot = ck.slots[i];
#if defined(KIMI_HAS_PREFILL_V7) && KIMI_PREFILL_SUPERCHUNK
        if (defer_spill) spill_slot = SCHED_INVALID_SLOT;
#endif
        finish_finalized_prefill(eng, sid, m, count, spill_slot, &ck.slots[i]);
    }
    ck.n = 0u;
    return KIMI_BATCH_OK;
}

// Post-forward part of a merged pass: the vote, then either the redo (`redo` set) or the publication of the
// interior checkpoints followed by the rest of the pass as a chunk (c1_prefill_commit_chunk).
int32_t c1_commit_merged_pass(kimi::KimiEngine* eng, kimi::BatchSeqMeta& m, KimiFastStatus frc, uint32_t len,
                              uint32_t chunk, uint32_t reg_prefix, uint32_t kda_sync_slot, C1MergedPass& held,
                              bool& redo
#if KIMI_TM18 && KIMI_PREFILL_ONE_PASS_FORCE_REDO == 1
                              , const uint32_t& next_token
#endif
                              ) {
    bool row_local_all = false;
#if KIMI_PREFILL_ONE_PASS_FORCE_REDO
    eng->pf_vote_sid = held.sid;
    eng->pf_vote_len = len;
#endif
    const int32_t vrc = c1_merged_pass_vote(eng, frc, row_local_all);
    if (vrc != KIMI_BATCH_OK) return vrc;
#if KIMI_TM18
    if (eng->turbo) {
        auto& stats = eng->tm18_stats;
        ++stats.admitted;
        if (stats.clean_vote) ++stats.clean;
#if KIMI_PREFILL_ONE_PASS_FORCE_REDO == 1
        if (row_local_all) return KIMI_BATCH_ERR_STATE;
        if (stats.clean_vote) {
            const bool saved = kimi::tm18::remember(*eng, m, held.ck, len, next_token);
            const int32_t rc = eng->sync_ctrl_status(saved ? KIMI_BATCH_OK : KIMI_BATCH_ERR_CUDA);
            if (rc != KIMI_BATCH_OK) return rc;
        }
#endif
        if (!row_local_all) ++stats.redo;
    }
#endif
    if (!row_local_all) {
        redo = true;
        return c1_redo_merged_pass(eng, m, kda_sync_slot, m.prefill_pos + chunk, held);
    }
    const uint32_t start = m.prefill_pos;
#if defined(KIMI_HAS_PREFILL_V7) && KIMI_PREFILL_SUPERCHUNK
    if (held.staged_prefix) {
        const auto ck = held.ck;
        int32_t rc = c1_prefill_commit_ckpts(eng, held.sid, m, held.ck, true);
        if (rc != KIMI_BATCH_OK) return rc;
        rc = c1_prefill_commit_chunk(eng, held.sid, m, len - (m.prefill_pos - start), reg_prefix,
                                     kda_sync_slot, false, true);
        if (rc != KIMI_BATCH_OK) return rc;
        // Finalization can release a checkpoint reference. Its slab contents remain intact
        // until another step allocates a slot, so all disk I/O can follow the scheduler commit.
        try {
            for (uint32_t i = 0; i < ck.n; ++i)
                spill_prefill_blocks_to_nvme(eng, held.sid, m, start + ck.rows[i], ck.slots[i]);
            spill_prefill_blocks_to_nvme(eng, held.sid, m, start + len, kda_sync_slot);
        } catch (const std::bad_alloc&) {
            // The cache write is optional. The committed step still owns its result.
        }
        return KIMI_BATCH_OK;
    }
#endif
    const int32_t crc = c1_prefill_commit_ckpts(eng, held.sid, m, held.ck);
    if (crc != KIMI_BATCH_OK) return crc;
    return c1_prefill_commit_chunk(eng, held.sid, m, len - (m.prefill_pos - start), reg_prefix, kda_sync_slot, false);
}

#if KIMI_COALESCE_COLD_PREFIX
// A page-aligned boundary also ends a complete 64-row WY tile. Preserve the chunk plan's
// checkpoints when the producer was already going to run a merged pass.
bool c1_add_cold_checkpoint(const kimi::KimiEngine* eng, uint32_t sid, uint32_t pos, SchedV7C1PrefillPass& pass) {
    const uint32_t target = sched_v7_cold_boundary(eng->sched, sid);
    if (target <= pos || target >= pos + pass.len || (target - pos) % SCHED_PAGE_TOKENS != 0u) return false;
    auto* const end = pass.ckpt + pass.n_ckpt;
    auto* const at = std::lower_bound(pass.ckpt, end, target);
    if (at != end && *at == target) return false;
    if (pass.n_ckpt == SCHED_V7_PLAN_MAX_CKPTS) return false;
    std::copy_backward(at, end, end + 1);
    *at = target;
    ++pass.n_ckpt;
    return true;
}

// Capture inside the ordinary v7 pass, keeping the producer's forward shape. A pass that ran
// a row-coupled fallback still commits its normal result, discarding the speculative snapshot.
int32_t c1_commit_cold_snapshot(kimi::KimiEngine* eng, kimi::BatchSeqMeta& m, KimiFastStatus frc,
                                uint32_t len, uint32_t reg, uint32_t root, C1MergedPass& held, bool replicated) {
    const uint32_t count = held.ck.rows[0];
    if (frc == KIMI_FAST_OK && replicated &&
        !eng->sync_ctx_pools_range_to_sched(held.sid, m.prefill_pos, len, eng->stream_main)) {
        frc = KIMI_FAST_ERR_CUDA;
    }
    bool exact = false;
    const int32_t rc = c1_merged_pass_vote(eng, frc, exact, false);
    if (rc != KIMI_BATCH_OK) return rc;
    if (exact) {
        const SchedStatus st = sched_v7_c1_finalize_prefill_ckpt(eng->sched, held.sid, count, held.ck.slots[0]);
        if (st != SCHED_OK) return c1_map_sched_err(st);
        m.prefill_pos += count;
        len -= count;
    }
    held.release();
    // The full replicated KV range was copied before the vote.
    return c1_prefill_commit_chunk(eng, held.sid, m, len, reg, root, false);
}
#endif

// End of a C=1 prefill call after its last chunk. One status agreement over that chunk's forward, KV and KDA
// writeback, synchronization and finalize on every rank (sync_ctrl_status: rank 0 broadcasts its status, every follower
// acks, rank 0 broadcasts GO), so rank 0 never reports progress or a first token a follower does not share. On a
// failed agreement the run record is dropped on every rank. Then the sequence yields, still prefilling, or enters
// decode.
int32_t c1_prefill_settle(kimi::KimiEngine* eng, uint32_t sid, kimi::BatchSeqMeta& m, int32_t crc, uint32_t tok0,
                          uint32_t init_prefill_pos, KimiBatchSeqResult* out_res) {
    if (crc == KIMI_BATCH_OK && eng->comm && kimi_comm_v5_get_error(eng->comm) != COMM_V5_OK) crc = KIMI_BATCH_ERR_RDMA;
    if (crc == KIMI_BATCH_ERR_ADMISSION) crc = KIMI_BATCH_ERR_STATE;  // after a forward nothing is recoverable
    if (eng->has_ctrl) crc = eng->sync_ctrl_status(crc);
    if (crc != KIMI_BATCH_OK) {
        eng->c1_pf_run = kimi::KimiEngine::C1PrefillRun{};
        return (crc == KIMI_BATCH_ERR_ADMISSION) ? KIMI_BATCH_ERR_STATE : crc;
    }
#if KIMI_DSPARK_CTX_WITH_TIP
    eng->note_draft_tip(sid, m.prefill_pos);
#endif
    if (m.prefill_pos < uint32_t(m.prompt_tokens.size())) return c1_prefill_yield(m, sid, out_res);
    eng->c1_pf_run = kimi::KimiEngine::C1PrefillRun{};
    return c1_prefill_finish(eng, sid, m, tok0, init_prefill_pos, out_res);
}

#if KIMI_SHORT_SUFFIX_DECODE_PASS
// Preserve the prefill drafter contract. Ingest all rows up to the prompt tip, holding only the
// final row for the first draft. A page-boundary yield ingests the entire slice.
static KimiFastStatus short_suffix_taps(kimi::KimiEngine& e, const KimiStepState& s, bool final) {
    if (!e.has_dspark_ctx()) return KIMI_FAST_OK;
    const __nv_bfloat16* taps[5];
    constexpr size_t stride = size_t(KIMI_MAX_DECODE_M) * KIMI_HIDDEN;
    for (unsigned t = 0; t < 5; ++t) taps[t] = e.dspark_taps + t * stride;
    const uint32_t ingest = s.active_rows - uint32_t(final);
    auto rc = e.ingest_dspark_taps(taps, ingest, s.kv_len, e.stream_main);
    if (rc != KIMI_FAST_OK) return rc;
    if (final) {
        for (unsigned t = 0; t < 5; ++t) {
            if (cudaMemcpyAsync(e.dspark_acc_taps + t * stride, taps[t] + size_t(ingest) * KIMI_HIDDEN,
                                KIMI_HIDDEN * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice,
                                e.stream_main) != cudaSuccess) return KIMI_FAST_ERR_CUDA;
        }
    }
    e.pending_dspark_taps = uint32_t(final);
    e.pending_dspark_ctx_preproj = false;
    return KIMI_FAST_OK;
}

static KimiFastStatus enqueue_short_suffix_head(kimi::KimiEngine& e, const KimiStepState& s, uint32_t k) {
    if (!e.w_lm_head || !e.final_norm) return KIMI_FAST_ERR_INVALID_ARG;
    const uint32_t last = s.active_rows - 1u;
    if (e.sampling_temp > 0.0f) {
        uint64_t pos[KIMI_MAX_DECODE_M];
        for (uint32_t i = 0u; i <= last; ++i) pos[i] = s.positions[i];
        auto rc = e.apply_gumbel_sampling_if_needed(pos, s.active_rows, e.stream_main);
        if (rc != KIMI_FAST_OK) return rc;
    }
    if (k) {
        auto rc = e.enqueue_extract_logprobs(&last, 1u, k, e.stream_main);
        if (rc != KIMI_FAST_OK) return rc;
    }
    return cudaMemcpyAsync(e.h_pinned_tokens, e.d_out_tokens + last, sizeof(uint32_t), cudaMemcpyDeviceToHost,
                           e.stream_main) == cudaSuccess ? KIMI_FAST_OK : KIMI_FAST_ERR_CUDA;
}

static KimiFastStatus short_suffix_writeback(kimi::KimiEngine& e, const KimiStepState& s) {
    auto* mla = sched_v7_get_mla_kv_slab(e.sched);
    auto* dsa = sched_v7_get_dsa_kv_slab(e.sched);
    const auto* pt = sched_v7_get_seq_page_table_dev(e.sched, s.seq_id);
    if (!mla || !dsa || !pt) return KIMI_FAST_ERR_INVALID_ARG;
    e.has_pending_tree_commit = true;
    auto rc = exec_commit_local(&e, s.accepted_path, s.active_rows, false, false, false, false);
    if (rc != KIMI_FAST_OK) return rc;
    // exec_commit_local uploaded the identity path to d_state and replayed the KDA log onto the working root.
#if KIMI_MLA_LOCAL_MIRROR
    // KIMI_MLA_LOCAL_MIRROR: the suffix rows extend a materialized mirror like any C=1 commit (or retire it).
    auto& ba = e.batch_arena;
    const bool append = ba.mirror_state.append(e.c1_pass_state, s.seq_id, ba.mirror_cap, s.kv_len, s.active_rows);
#endif
    kimi::launch_c1_commit_staged_kv_to_sched(e.d_ctx_stage_mla_ptrs, e.d_ctx_stage_dsa_ptrs,
        e.d_state->accepted_path, pt, s.kv_len, s.active_rows, uint32_t(e.ctx_pools.size()),
        e.cfg.world_size, e.cfg.rank, sched_v7_get_gpu_kv_pages_allocated(e.sched),
#if KIMI_MLA_LOCAL_MIRROR
        append ? ba.mirror : nullptr,
#endif
        mla, dsa, e.stream_main
#if KIMI_MLA_LOCAL_MIRROR
        , ba.mirror_cap
#endif
        );
#if KIMI_MLA_LOCAL_MIRROR_CHECK
    if (append && ba.mirror_state.len && e.check_mirror_append(pt, s.kv_len, s.active_rows, e.stream_main) != cudaSuccess)
        return KIMI_FAST_ERR_CUDA;
#endif
    if (cudaGetLastError() != cudaSuccess || cudaStreamSynchronize(e.stream_main) != cudaSuccess)
        return KIMI_FAST_ERR_CUDA;
    return kimi_comm_v5_get_error(e.comm) == COMM_V5_OK ? KIMI_FAST_OK : KIMI_FAST_ERR_RDMA;
}

static KimiFastStatus exec_short_suffix(kimi::KimiEngine& e, uint32_t sid, const uint32_t* tokens,
                                         uint32_t rows, uint32_t pos, bool final, uint32_t k, uint32_t& token) {
    const auto s = kimi::short_suffix_state(sid, tokens, rows, pos);
    e.touch_c1_draft_work();  // the pass writes drafter taps (KIMI_DSPARK_CTX_WITH_TIP: the saved ring is stale)
    auto rc = run_ares_checked([&] { return kimi::run_short_suffix_pass(e, s, final); });
    if (rc == KIMI_FAST_OK) rc = short_suffix_taps(e, s, final);
    if (rc == KIMI_FAST_OK && final) rc = enqueue_short_suffix_head(e, s, k);
    if (rc == KIMI_FAST_OK) rc = short_suffix_writeback(e, s);
    if (rc == KIMI_FAST_OK && final) {
        token = e.h_pinned_tokens[0];
        if (k) rc = e.finalize_logprobs_host(1u, &k, &token, &e.last_step_logprobs);
    }
    if (rc != KIMI_FAST_OK) abort_step(e, rc);
    // The pages and working KDA root remain private until every rank completed writeback and the head.
    if (e.has_ctrl) rc = static_cast<KimiFastStatus>(e.sync_ctrl_status(rc));
    if (rc == KIMI_FAST_OK && !e.c1_has_seq_sam()) e.session.append(e.sam_ctx, tokens, rows);
    e.has_pending_tree_commit = false;
    e.last_verify_inplace = false;
    e.last_verify_tap_preproj = false;
    for (auto& pool : e.ctx_pools) pool.staged_count = pool.staged_mla_count = pool.staged_dsa_count = 0u;
    return rc;
}
#endif

#if KIMI_VISION
struct BatchInjectionScope {
    kimi::KimiEngine& e;
    uint32_t sid;

    BatchInjectionScope(kimi::KimiEngine& engine, uint32_t sequence) : e(engine), sid(sequence) {
        if (e.vision.lease.owner == sid) e.pending_vision_inject = e.vision.lease.rows;
    }
    ~BatchInjectionScope() {
        e.clear_prefill_vision_inject();
        e.vision.lease.committed(sid, e.batch_seqs[sid].prefill_pos);
    }
};
#endif

// Fast-path C=1 Prefill (prefill_v7 / sharded_v8 + exact 256-tok Radix Prefix Cache registration!)
// One call runs the prompt's chunks (sched/prefill_plan.h) up to and including the next one that ends on a page
// boundary (every chunk but a prompt's last does), agrees the outcome on every rank, then returns with the sequence
// still prefilling, so the caller can admit, cancel or probe between chunks. `run` is the record the previous step
// left (KimiEngine::C1PrefillRun); when it names `sid` and the working-state stamp is still the one that run left,
// this call continues the run where it stopped, so an undisturbed prompt gets the same chunks, kernels, KDA syncs and
// prefix-cache publications as a single call running every chunk. Otherwise the working state is restored from the
// scheduler, as for any sequence entering C=1 mid-prefill.
int32_t exec_batch_c1_fast_prefill(kimi::KimiEngine* eng, uint32_t sid, const kimi::KimiEngine::C1PrefillRun& run,
                                   KimiBatchSeqResult* out_res) {
#if KIMI_VISION
    BatchInjectionScope injection(*eng, sid);
#endif
    auto& m = eng->batch_seqs[sid];
    // A continued run needs no mirror flush (done when the run started; any later C=1 user would have moved the
    // stamp) and no state restore.
    const bool resume = (run.sid == sid && run.work_gen == eng->c1_work_gen);
    if (!resume) {
        int32_t frc = eng->flush_c1_mirror_to_sched(eng->stream_main);
        frc = agree_recoverable_status(eng, frc);
        if (frc != KIMI_BATCH_OK) return frc;
    }
    eng->invalidate_dspark_prime();
    SchedSeqInfo info{};
    if (sched_v7_seq_info(eng->sched, sid, &info) != SCHED_OK) return KIMI_BATCH_ERR_STATE;
    eng->bind_seq_sam(sid);

    eng->sampling_temp = m.temp;
    eng->sampling_seed = m.seed;

    const uint32_t n_prompt         = uint32_t(m.prompt_tokens.size());
    const uint32_t init_prefill_pos = resume ? run.origin_pos : m.prefill_pos;
    // Note: a sequence may also enter C=1 mid-prefill (init_prefill_pos > 0, prefix_hit_tokens == 0)
    // after a concurrent C>=2 peer finishes; under sharded_kv, only fresh pos==0 or <=2K prompts can
    // use the replicated ctx_pools prefill path safely!
    if (!resume && m.prefill_pos > 0u) {
        const bool use_ctx_pf_whole = !eng->sharded_kv ||
                                      (init_prefill_pos == 0u && n_prompt <= eng->kv_cap) ||
                                      (n_prompt <= KIMI_IDX_KEEP);
        const int32_t rrc = c1_prefill_restore(eng, sid, m, info, use_ctx_pf_whole);
        if (rrc != KIMI_BATCH_OK) return rrc;
    }

    const uint32_t max_pf_chunk = resume ? run.max_chunk : c1_prefill_max_chunk(eng);
    // The engine state matches m.prefill_pos here and at every chunk boundary, so the run can be continued after any
    // return that leaves the sequence consistent: a yield, or an agreed pre-forward rejection.
    bool no_merge = resume && run.no_merge;
    eng->c1_pf_run = kimi::KimiEngine::C1PrefillRun{sid, init_prefill_pos, max_pf_chunk, eng->c1_work_gen, no_merge};
    const uint32_t ctx_pf_limit = eng->sharded_kv ? std::min<uint32_t>(n_prompt, eng->kv_cap) : n_prompt;
#ifdef KIMI_HAS_PREFILL_V7
    const bool sh_use_v7 = eng->use_prefill_v7;
#else
    const bool sh_use_v7 = false;
#endif
    const uint32_t sh_max_chunk = sh_use_v7 ? eng->pf_v7_chunk_m : 256u;
    auto sync_retired_if_ctrl = [&]() -> bool {
        if (!eng->has_ctrl) return true;
        SchedMemUsage rmu{};
        sched_v7_get_mem_usage(eng->sched, &rmu);
        if (rmu.kv_pages_retired_pending > 0u ||
            rmu.kda_slots_retired_pending > 0u ||
            rmu.seqs_retired_pending > 0u) {
            if (cudaStreamSynchronize(eng->stream_main) != cudaSuccess) return false;
            sched_v7_reclaim_retired_slots(eng->sched, sched_v7_current_epoch(eng->sched));
        }
        return true;
    };

    uint32_t tok0 = 0u;
    int32_t crc = KIMI_BATCH_OK;
#if KIMI_DSPARK_CTX_WITH_TIP
    bool draft_ready = false;
#endif
    while (m.prefill_pos < n_prompt) {
        // Replicated ctx_pools path for the first kv_cap tokens of a fresh prompt (or non-sharded KV); otherwise the
        // sharded >4K suffix / prefix-hit >2K path: unified prefill_v7 (M <= pf_v7_chunk_m) directly on sched_v7!
        const bool can_ctx_pf = !eng->sharded_kv ||
            (init_prefill_pos == 0u && m.prefill_pos < ctx_pf_limit) ||
            (n_prompt <= KIMI_IDX_KEEP);
        SchedV7C1MergeLimits lim{};
        bool may_merge = !can_ctx_pf && c1_merge_limits(eng, sh_use_v7, no_merge, lim);
#if KIMI_TM18
        if (eng->turbo) {
            may_merge = may_merge && !m.cache_images &&
                kimi::tm18::candidate(m.prefill_pos, m.prefix_hit_tokens, n_prompt, sh_max_chunk) &&
                sched_v7_seq_prefix_publish_allowed(eng->sched, sid);
#if KIMI_PARTIAL_TIP_CACHE
            may_merge = may_merge && !sched_v7_seq_tip_derived(eng->sched, sid);
#endif
        }
#endif
        SchedV7C1PrefillPass pass = can_ctx_pf
            ? sched_v7_c1_prefill_pass(m.prefill_pos, n_prompt, ctx_pf_limit, max_pf_chunk, true, nullptr)
            : sched_v7_c1_prefill_pass(m.prefill_pos, n_prompt, n_prompt, sh_max_chunk, false,
                                       may_merge ? &lim : nullptr);

#if defined(KIMI_HAS_PREFILL_V7) && KIMI_PREFILL_SUPERCHUNK
        if (may_merge && eng->pf_super_enabled && m.prefill_pos < lim.max_end) {
            // The two-stage MLA path also needs space for all new DSA rows.
            lim.max_end = m.prefill_pos + std::min(lim.max_end - m.prefill_pos, eng->pf_v7_ws.sh_tmp_dsa_cap);
            pass = sched_v7_c1_superchunk(pass, m.prefill_pos, n_prompt, sh_max_chunk, lim);
        }
#endif
#if KIMI_SHORT_SUFFIX_DECODE_PASS
        uint32_t suffix = 0u;
        if (eng->rdma_enabled && eng->graphs_captured) {
            auto candidate = pass;
            suffix = kimi::plan_short_suffix(candidate, can_ctx_pf, m.prefill_pos, n_prompt);
#if KIMI_VISION
            if (kimi::vision::chunk_needs_injection(eng->pending_vision_inject, m.prefill_pos, suffix)) {
                suffix = 0u;
            } else
#endif
            {
                pass = candidate;
            }
        }
#endif
        // P0 #4: Pre-ensure workspace (and batch_arena + DSA scratch on the sharded path) + cross-rank agreement
        // BEFORE scheduler reserve/forward!
#if KIMI_SHORT_SUFFIX_DECODE_PASS
        if (suffix) {
            const int32_t rc = sync_retired_if_ctrl() ? KIMI_BATCH_OK : KIMI_BATCH_ERR_CUDA;
            const int32_t agreed = eng->sync_ctrl_status(rc);
            if (agreed != KIMI_BATCH_OK) {
                eng->c1_pf_run = kimi::KimiEngine::C1PrefillRun{};
                return agreed;
            }
        } else
#endif
        {
            const int32_t ws_rc = can_ctx_pf ? c1_ensure_replicated_ws(eng, m.prefill_pos, pass.len
#if KIMI_TURBO_PREFILL_DYNK
                                                                    , n_prompt - m.prefill_pos
#endif
                                                                    )
                                             : c1_ensure_sharded_ws(eng, m.prefill_pos + pass.len, sh_use_v7);
            if (ws_rc != KIMI_BATCH_OK || !sync_retired_if_ctrl()) {
                eng->c1_pf_run = kimi::KimiEngine::C1PrefillRun{};
                return (ws_rc != KIMI_BATCH_OK) ? ws_rc : KIMI_BATCH_ERR_CUDA;
            }
        }
#if KIMI_COALESCE_COLD_PREFIX && defined(KIMI_HAS_PREFILL_V7)
        const bool snapshot = sh_use_v7 && !eng->turbo && eng->graphs_captured &&
            !(eng->rdma_enabled && eng->comm_mem.loopback_mode) && eng->pf_v7_ws.initialized &&
            pass.len <= eng->pf_v7_ws.cfg.max_chunk_m && c1_add_cold_checkpoint(eng, sid, m.prefill_pos, pass) &&
            pass.len == pass.chunk;
#endif
        uint32_t kda_sync_slot = SCHED_INVALID_SLOT;
        uint32_t need_kda_sync = 0u;
        C1MergedPass held{eng, sid};
        {
            // Always reserve writable KDA root & check KDA slot admission upfront. A merged pass falls back to the
            // plan's chunk here unless its extra pages and checkpoint slots are free.
            const bool planned_merge = pass.n_ckpt > 0u;
#if KIMI_TM18
            if (planned_merge && eng->turbo) ++eng->tm18_stats.planned;
#endif
            const SchedStatus pst = planned_merge
                ? c1_prepare_merged_pass(eng, pass, m.prefill_pos, held, &kda_sync_slot, &need_kda_sync)
                : sched_v7_c1_prepare_step(eng->sched, sid, m.prefill_pos + pass.len, 1u, 1u, &kda_sync_slot,
                                           &need_kda_sync, eng->stream_main);
            bool merged_all = false;
            const int32_t prep_rc = planned_merge
                ? agree_merged_prepare(eng, c1_map_sched_err(pst), held.ck.n > 0u, merged_all)
                : agree_recoverable_status(eng, c1_map_sched_err(pst));
            if (prep_rc == KIMI_BATCH_OK && held.ck.n > 0u && !merged_all) {
                held.shrink_to(m.prefill_pos + pass.chunk);
#if defined(KIMI_HAS_PREFILL_V7) && KIMI_PREFILL_SUPERCHUNK
                if (held.staged_prefix) {
                    sched_v7_discard_staged_prefix(eng->sched);
                    held.staged_prefix = false;
                }
#endif
                pass = SchedV7C1PrefillPass{pass.chunk, pass.chunk, 0u, {0u}};
            }
            if (prep_rc != KIMI_BATCH_OK) {
                held.unprepare();
                if (prep_rc != KIMI_BATCH_ERR_ADMISSION) eng->c1_pf_run = kimi::KimiEngine::C1PrefillRun{};
                return prep_rc;
            }
        }
#if KIMI_DSPARK_CTX_WITH_TIP
        if (!draft_ready) {
            if (int rc = prepare_prefill_draft(eng, m)) return rc;
            draft_ready = true;
        }
#endif
        const uint32_t chunk      = pass.len;
        const bool is_final       = (m.prefill_pos + chunk >= n_prompt);
        const uint32_t end_pos    = m.prefill_pos + chunk;
        const uint32_t reg_prefix = ((end_pos & (SCHED_PAGE_TOKENS - 1u)) == 0u) ? 1u : 0u;

        // A merged pass keeps the KDA state at its start in its writable root, in case it has to be redone.
        const bool snap_ok = held.ck.n == 0u ||
#if KIMI_COALESCE_COLD_PREFIX && defined(KIMI_HAS_PREFILL_V7)
                             snapshot ||
#endif
                             eng->sync_engine_to_kda_slot(kda_sync_slot, eng->stream_main);
        const uint32_t* toks = m.prompt_tokens.data() + m.prefill_pos;
#if KIMI_COALESCE_COLD_PREFIX
        m.c1_prefill_rows += chunk;
#endif
        KimiFastStatus frc =
#if KIMI_SHORT_SUFFIX_DECODE_PASS
            suffix ? exec_short_suffix(*eng, sid, toks, chunk, m.prefill_pos, is_final, m.top_logprobs, tok0) :
#endif
            can_ctx_pf
            ? exec_prefill_local(eng, sid, toks, chunk, m.prefill_pos,
                                 is_final ? &tok0 : nullptr, is_final ? m.top_logprobs : 0u
#if KIMI_TURBO_PREFILL_DYNK
                                 , n_prompt - m.prefill_pos
#endif
#if KIMI_COALESCE_COLD_PREFIX
                                 , held.ck.n ? &held.ck : nullptr
#endif
                                 )
            : eng->exec_prefill_sharded_v8(sid, toks, chunk, m.prefill_pos, is_final, is_final,
                                           is_final ? &tok0 : nullptr, is_final ? m.top_logprobs : 0u,
                                           kimi::KimiEngine::kCaptureC1, (held.ck.n > 0u) ? &held.ck : nullptr);
        if (!snap_ok && frc == KIMI_FAST_OK) frc = KIMI_FAST_ERR_CUDA;
        bool redo = false;
#if KIMI_COALESCE_COLD_PREFIX && defined(KIMI_HAS_PREFILL_V7)
        if (held.ck.n && snapshot) {
            crc = c1_commit_cold_snapshot(eng, m, frc, chunk, reg_prefix, kda_sync_slot, held, can_ctx_pf);
        } else
#endif
        if (held.ck.n > 0u) {
            crc = c1_commit_merged_pass(eng, m, frc, chunk, pass.chunk, reg_prefix, kda_sync_slot, held, redo
#if KIMI_TM18 && KIMI_PREFILL_ONE_PASS_FORCE_REDO == 1
                                        , tok0
#endif
                                        );
#if KIMI_TM18
            if (eng->turbo && crc == KIMI_BATCH_OK) {
                if (!redo) ++eng->tm18_stats.committed;
                if (!eng->cfg.rank) eng->tm18_stats.report(0);
            }
#endif
        } else {
#if KIMI_TM18 && KIMI_PREFILL_ONE_PASS_FORCE_REDO == 1
            if (eng->turbo && m.tm18_probe.active()) {
                const bool ok = frc == KIMI_FAST_OK && kimi::tm18::verify(*eng, m, chunk, tok0);
                const auto check = eng->sync_ctrl_status(ok ? KIMI_BATCH_OK : KIMI_BATCH_ERR_CUDA);
                if (check != KIMI_BATCH_OK) return check;
            }
#endif
            crc = (frc == KIMI_FAST_OK)
                ? c1_prefill_commit_chunk(eng, sid, m, chunk, reg_prefix, kda_sync_slot, can_ctx_pf)
                : int32_t(frc);
        }
        if (crc == KIMI_BATCH_OK && redo) {
            // Same position, same engine state as before the merged pass: the rest takes the chunk plan.
            no_merge = true;
            eng->c1_pf_run = kimi::KimiEngine::C1PrefillRun{sid, init_prefill_pos, max_pf_chunk, eng->c1_work_gen,
                                                            no_merge};
            continue;
        }
        if (crc != KIMI_BATCH_OK || is_final) break;
        // The run's own writes for this chunk are done: record the working-state stamp they left.
        eng->c1_pf_run = kimi::KimiEngine::C1PrefillRun{sid, init_prefill_pos, max_pf_chunk, eng->c1_work_gen,
                                                        no_merge};
        // Page boundary with the KDA state in the scheduler root: any path can take the sequence over here.
        if (reg_prefix != 0u && kda_sync_slot != SCHED_INVALID_SLOT) break;
    }
    return c1_prefill_settle(eng, sid, m, crc, tok0, init_prefill_pos, out_res);
}

// Fast-path C=1 Speculative Decode (full v8 DSpark + Grace L3 SAM + CUDA Graph / Sharded >2K!)
namespace {
struct C1DecodeStep {
    kimi::KimiEngine* eng;
    uint32_t sid;
    KimiBatchSeqResult* out_res;
    kimi::BatchSeqMeta& m = eng->batch_seqs[sid];
    SchedSeqInfo info{};
    uint32_t prev_pos{}, step_accept_cap{}, k_to_blk{}, rem_gen{};
#if KIMI_WIDE_COPY_ADAPTIVE
    bool take_copy = false;
#endif
    bool allow_dspark{}, allow_dspark_step{}, sharded_dyn_step{}, det_need_ctrl_sync{};

#if KIMI_LONE_DECODER_FAST_PATH || KIMI_COALESCE_COLD_PREFIX
    const bool multi_resident = eng->active_seq_count() > 1u;
    bool reserve_writeback = false;
#endif

    static int32_t map_sched_err(SchedStatus st) {
        if (st == SCHED_OK) return KIMI_BATCH_OK;
        if (st == SCHED_ERR_ADMISSION) return KIMI_BATCH_ERR_ADMISSION;
        if (st == SCHED_ERR_OOM) return KIMI_BATCH_ERR_OOM;
        if (st == SCHED_ERR_CUDA) return KIMI_BATCH_ERR_CUDA;
        return KIMI_BATCH_ERR_STATE;
    }

    int32_t prepare() {
        const bool switched_seq = (eng->c1_mirror_seq_id != sid);
        if (switched_seq) {
            int32_t frc = eng->flush_c1_mirror_to_sched(eng->stream_main);
            // Before any mutation: a failed flush (no copy-on-write KDA slot) leaves the previous mirror in place.
            if (eng->has_ctrl) frc = eng->sync_ctrl_status(frc, true);
            if (frc != KIMI_BATCH_OK) return frc;
        }
        if (sched_v7_seq_info(eng->sched, sid, &info) != SCHED_OK) return KIMI_BATCH_ERR_STATE;

#if KIMI_LONE_DECODER_FAST_PATH || KIMI_COALESCE_COLD_PREFIX
        reserve_writeback = multi_resident && (switched_seq || info.committed_pos != m.lone_writeback_pos);
#endif
        if (eng->c1_mirror_seq_id != sid) {
            eng->invalidate_dspark_prime();
            if (m.dspark_slot >= 0) {
                eng->free_dspark_slot(m.dspark_slot);
                m.dspark_pending_n = 0u;
            }
            const bool pages = !eng->sharded_kv || info.committed_pos <= KIMI_IDX_KEEP;
            if (int rc = restore_c1_target(eng, sid, info.kda_root_slot, info.committed_pos, pages)) return rc;
            if (eng->has_dspark_ctx()) {
#if KIMI_DSPARK_CTX_WITH_TIP
                if (eng->holds_draft_tip(sid, info.committed_pos)) {
                    eng->c1_prime.prime(sid, info.committed_pos);
                    m.resume_c1 = false;
                } else {
                    (void)eng->c1_prime.switch_to_seq(sid, info, m, kimi::kC1ResumeDraft);
                }
#else
                eng->reset_dspark_ctx();
                dspark_tree_set_kv_min_pos(eng->dspark_ctx,
                                           eng->c1_prime.switch_to_seq(sid, info, m, kimi::kC1ResumeDraft));
#endif
            }
            // A sequence's own index is not rebuilt: it catches up at this sequence's commits.
            if (!eng->bind_seq_sam(sid)) eng->session.rebuild(eng->sam_ctx, m.all_tokens, info.committed_pos);
            eng->has_prev_draft_tree = false;
            eng->has_pending_tree_commit = false;
            // A refused first reservation leaves the clean restored mirror unowned (KIMI_LONE_DECODER_FAST_PATH).
#if KIMI_LONE_DECODER_FAST_PATH || KIMI_COALESCE_COLD_PREFIX
            if (!multi_resident)
#endif
            {
                eng->c1_mirror_seq_id = sid;
#if KIMI_PARTIAL_TIP_CACHE
                m.tip_mirror_gen = eng->c1_work_gen;
#endif
            }
        }

        prev_pos = info.committed_pos;
        const uint32_t pos_cap  = eng->sharded_kv ? eng->max_context_tokens : eng->kv_cap;
        if (prev_pos >= pos_cap) return KIMI_BATCH_ERR_ADMISSION;

        allow_dspark = eng->c1_prime.may_draft(sid, prev_pos);
        k_to_blk = SCHED_PAGE_TOKENS - (prev_pos & (SCHED_PAGE_TOKENS - 1u));
        rem_gen  = (m.max_tokens > 0u && m.generated < m.max_tokens)
                                      ? (m.max_tokens - m.generated)
                                      : 0u;
        const uint32_t pre_dsa_rem = (prev_pos < KIMI_IDX_KEEP) ? (KIMI_IDX_KEEP - prev_pos) : KIMI_MAX_DECODE_M;
        const uint32_t rem_to_cap  = (pos_cap > prev_pos) ? (pos_cap - prev_pos) : 0u;
        allow_dspark_step = allow_dspark && eng->graphs_captured && eng->has_dspark_ctx() &&
                                       eng->cfg.enable_dspark != 0u && (rem_to_cap >= 1u);

        // P0 #3 & #4: Reserve KV pages + writable KDA root + sharded dynamic arena BEFORE executing in-place KDA!
        step_accept_cap = (allow_dspark_step && pre_dsa_rem >= 2u && rem_to_cap >= 2u) ? KIMI_MAX_DECODE_M : 1u;
#if KIMI_TURBO_CONTROL_VETO
        if (eng->turbo && m.veto.retry()) step_accept_cap = 1u;
#endif
        if (rem_gen > 0u && step_accept_cap > rem_gen) step_accept_cap = rem_gen;
        if (step_accept_cap > rem_to_cap) step_accept_cap = rem_to_cap;
        if (prev_pos < KIMI_IDX_KEEP && step_accept_cap > pre_dsa_rem) step_accept_cap = pre_dsa_rem;
        if (step_accept_cap == 0u) return KIMI_BATCH_ERR_ADMISSION;

        // Deterministic cross-rank gate for the pre-step 3-hop TCP sync_ctrl_status barrier.
        // Every input below is proven rank-identical (StartupDigest + CTRL_BATCH_STEP + deterministic
        // token commits). When det_need_ctrl_sync == false:
        //   1) C1 uses GPU synchronization (no LRU eviction / no unconditional KDA CoW path),
        //   2) page_off > 0 and page_off + init_accept_cap <= SCHED_PAGE_TOKENS -> prev_pos already
        //      commits into page (prev_pos / SCHED_PAGE_TOKENS), so info.num_kv_pages is guaranteed
        //      >= (prev_pos / SCHED_PAGE_TOKENS) + 1 and new_kv_pages == 0 on every rank (independent
        //      of rank-local pre-reserved extra pages),
        //   3) k_to_blk > init_accept_cap -> prepare_writable_kda == 0 inside sched_v7_c1_prepare_step
        //      (zero KDA CoW allocations, zero GPU kernels/events),
        //   4) For sharded >2K steps: batch_arena is already initialized/bound and
        //      dsa_blks_bucket(est_own + 1) * 256 <= ba.dsa_scr_cap (deterministically rank-uniform
        //      from prev_pos + global page table -> zero arena/scratch reallocations),
        //   5) switched_seq == false and m.generated > 1u (past first post-prefill decode step).
        // Hence zero allocations and zero rank-local failure points exist before DSpark/target forward.
        const uint32_t init_accept_cap = step_accept_cap;
        const uint32_t page_off        = prev_pos % SCHED_PAGE_TOKENS;
        sharded_dyn_step =
            (eng->sharded_kv && eng->rdma_enabled && eng->graphs_captured &&
             !eng->ctx_pools.empty() && ((prev_pos + KIMI_MAX_DECODE_M) > KIMI_IDX_KEEP));
        const bool base_need_ctrl_sync =
#if KIMI_LONE_DECODER_FAST_PATH || KIMI_COALESCE_COLD_PREFIX
            reserve_writeback ||
#endif
            switched_seq ||
            (m.generated <= 1u) ||
            (page_off == 0u) ||
            ((page_off + init_accept_cap) > SCHED_PAGE_TOKENS) ||
            (k_to_blk <= init_accept_cap);
        bool sharded_need_scr_sync = false;
        if (sharded_dyn_step && !base_need_ctrl_sync) {
            const auto& ba = eng->batch_arena;
            const uint32_t n_lp_dsa    = (prev_pos + SCHED_PAGE_TOKENS - 1u) >> SCHED_PAGE_SHIFT;
            const uint32_t synced_cap  = kimi::get_synced_dsa_scr_cap(&ba);
            const uint32_t synced_rows = kimi::get_synced_dsa_scr_rows(&ba);
            if (!ba.initialized || !eng->batch_arena_ptrs_bound ||
                n_lp_dsa > ba.max_lpt_pages || ba.dsa_scr_ptr == nullptr ||
                synced_cap == 0u || synced_rows < CTX_V6_MAX_TREE_M) {
                sharded_need_scr_sync = true;
            } else if (n_lp_dsa > 0u) {
                const uint32_t kv_w = eng->cfg.world_size;
                if (eng->batch_arena.tmp_pages_buf.size() < n_lp_dsa + 2u) {
                    eng->batch_arena.tmp_pages_buf.resize(n_lp_dsa + 2u);
                }
                uint32_t np = 0u, own_cnt = 0u;
                if (sched_v7_get_seq_pages_host(eng->sched, sid, eng->batch_arena.tmp_pages_buf.data(), n_lp_dsa + 2u, &np) != SCHED_OK ||
                    np < n_lp_dsa) {
                    // Fail closed directly instead of unilaterally entering a TCP allreduce that healthy peers skip!
                    std::fprintf(stderr, "[kimi_fast r%u] C1 steady-state incomplete page map (sid=%u np=%u < n_lp=%u)\n",
                                 eng->cfg.rank, sid, np, n_lp_dsa);
                    return KIMI_BATCH_ERR_STATE;
                }
                uint32_t rk_pages[8] = {};
                for (uint32_t i = 0u; i < n_lp_dsa; i++) {
                    uint32_t gp = eng->batch_arena.tmp_pages_buf[i];
                    if (gp == SCHED_INVALID_SLOT) {
                        std::fprintf(stderr, "[kimi_fast r%u] C1 steady-state invalid page slot at lp=%u (sid=%u)\n",
                                     eng->cfg.rank, i, sid);
                        return KIMI_BATCH_ERR_STATE;
                    }
                    rk_pages[sched_page_owner(gp, i, kv_w)]++;
                }
                for (uint32_t r = 0u; r < kv_w; r++) {
                    if (rk_pages[r] > own_cnt) own_cnt = rk_pages[r];
                }
                const uint32_t est_own = std::max<uint32_t>(
                    own_cnt, (kv_w > 1u) ? ((n_lp_dsa + kv_w - 1u) / kv_w + 2u) : n_lp_dsa);
                const uint32_t need_cap = kimi::dsa_blks_bucket(est_own + 1u) * SCHED_PAGE_TOKENS;
                if (need_cap > synced_cap) {
                    sharded_need_scr_sync = true;
                }
            }
        }
        det_need_ctrl_sync = base_need_ctrl_sync || sharded_need_scr_sync;
        return KIMI_BATCH_OK;
    }

    int32_t reserve() {
        int32_t pre_rc = KIMI_BATCH_OK;
        SchedMemUsage mu{};
        sched_v7_get_mem_usage(eng->sched, &mu);
        if (mu.kv_pages_retired_pending > 0u ||
            mu.kda_slots_retired_pending > 0u ||
            mu.seqs_retired_pending > 0u) {
            if (!eng->wait_pending_side_commit(eng->stream_main)) {
                pre_rc = KIMI_BATCH_ERR_CUDA;
            } else if (eng->has_ctrl && cudaStreamSynchronize(eng->stream_main) != cudaSuccess) {
                pre_rc = KIMI_BATCH_ERR_CUDA;
            } else {
                sched_v7_reclaim_retired_slots(eng->sched, sched_v7_current_epoch(eng->sched));
                sched_v7_get_mem_usage(eng->sched, &mu);
            }
        }
        bool wait_before_reserve = k_to_blk <= step_accept_cap || !allow_dspark_step;
#if KIMI_LONE_DECODER_FAST_PATH || KIMI_COALESCE_COLD_PREFIX
        wait_before_reserve |= reserve_writeback;
#endif
        if (pre_rc == KIMI_BATCH_OK && wait_before_reserve) {
            if (!eng->wait_pending_side_commit(eng->stream_main)) {
                pre_rc = KIMI_BATCH_ERR_CUDA;
            }
        }

        if (pre_rc == KIMI_BATCH_OK) {
            auto try_reserve = [&](uint32_t cap) -> SchedStatus {
                uint32_t kslot = SCHED_INVALID_SLOT, need_k = 0u;
                bool writable = k_to_blk <= cap;
#if KIMI_LONE_DECODER_FAST_PATH || KIMI_COALESCE_COLD_PREFIX
                // Reserve pages and any CoW root together, before in-place verification.
                writable |= reserve_writeback;
#endif
                return sched_v7_c1_prepare_step(
                    eng->sched, sid, prev_pos + cap, 0u,
                    writable ? 1u : 0u,
                    &kslot, &need_k, eng->stream_main);
            };
            SchedStatus pst = try_reserve(step_accept_cap);
            if (pst == SCHED_ERR_ADMISSION && step_accept_cap > 1u) {
                if (step_accept_cap >= k_to_blk && k_to_blk > 1u) {
                    uint32_t fallback_cap = k_to_blk - 1u;
                    pst = try_reserve(fallback_cap);
                    if (pst == SCHED_OK) step_accept_cap = fallback_cap;
                }
                if (pst == SCHED_ERR_ADMISSION) {
                    pst = try_reserve(1u);
                    if (pst == SCHED_OK) step_accept_cap = 1u;
                }
            }
            pre_rc = map_sched_err(pst);
        }

        bool     ran_sharded_scr_ensure = false;
        uint32_t sharded_scr_need_cap   = 0u;
        if (pre_rc == KIMI_BATCH_OK && det_need_ctrl_sync && sharded_dyn_step) {
            if (!eng->ensure_batch_arena_ready(false)) {
                pre_rc = KIMI_BATCH_ERR_OOM;
            } else {
                const uint32_t n_lp_dsa = (prev_pos + SCHED_PAGE_TOKENS - 1u) >> SCHED_PAGE_SHIFT;
                if (n_lp_dsa > eng->batch_arena.max_lpt_pages) {
                    pre_rc = KIMI_BATCH_ERR_INVALID_ARG;
                } else {
                    const uint32_t kv_w = eng->cfg.world_size;
                    uint32_t own_cnt = 0u;
                    if (n_lp_dsa > 0u) {
                        if (eng->batch_arena.tmp_pages_buf.size() < n_lp_dsa + 2u) {
                            eng->batch_arena.tmp_pages_buf.resize(n_lp_dsa + 2u);
                        }
                        uint32_t np = 0u;
                        if (sched_v7_get_seq_pages_host(eng->sched, sid, eng->batch_arena.tmp_pages_buf.data(), n_lp_dsa + 2u, &np) != SCHED_OK ||
                            np < n_lp_dsa) {
                            std::fprintf(stderr,
                                         "[kimi_fast r%u] exec_batch_c1_fast_decode: incomplete page map for sid=%u (np=%u < n_lp=%u prev_pos=%u)\n",
                                         eng->cfg.rank, sid, np, n_lp_dsa, prev_pos);
                            pre_rc = KIMI_BATCH_ERR_STATE;
                        } else {
                            uint32_t rk_pages[8] = {};
                            bool bad_slot = false;
                            for (uint32_t i = 0u; i < n_lp_dsa; i++) {
                                uint32_t gp = eng->batch_arena.tmp_pages_buf[i];
                                if (gp == SCHED_INVALID_SLOT) { bad_slot = true; break; }
                                rk_pages[sched_page_owner(gp, i, kv_w)]++;
                            }
                            if (bad_slot) {
                                std::fprintf(stderr,
                                             "[kimi_fast r%u] exec_batch_c1_fast_decode: invalid page slot for sid=%u (n_lp=%u)\n",
                                             eng->cfg.rank, sid, n_lp_dsa);
                                pre_rc = KIMI_BATCH_ERR_STATE;
                            } else {
                                for (uint32_t r = 0u; r < kv_w; r++) {
                                    if (rk_pages[r] > own_cnt) own_cnt = rk_pages[r];
                                }
                            }
                        }
                    }
                    if (pre_rc == KIMI_BATCH_OK) {
                        const uint32_t est_own  = std::max<uint32_t>(
                            own_cnt, (kv_w > 1u) ? ((n_lp_dsa + kv_w - 1u) / kv_w + 2u) : n_lp_dsa);
                        const uint32_t blks_bkt = kimi::dsa_blks_bucket(est_own + 1u);
                        sharded_scr_need_cap    = blks_bkt * SCHED_PAGE_TOKENS;
                        const uint32_t prev_synced_cap  = kimi::get_synced_dsa_scr_cap(&eng->batch_arena);
                        const uint32_t prev_synced_rows = kimi::get_synced_dsa_scr_rows(&eng->batch_arena);
                        if (eng->batch_arena.needs_dsa_score_scratch_realloc(sharded_scr_need_cap, CTX_V6_MAX_TREE_M) ||
                            sharded_scr_need_cap > prev_synced_cap ||
                            CTX_V6_MAX_TREE_M > prev_synced_rows) {
                            eng->invalidate_batch_decode_graphs();
                        }
                        if (!eng->batch_arena.ensure_dsa_score_scratch(sharded_scr_need_cap, CTX_V6_MAX_TREE_M, nullptr, eng->stream_main)) {
                            pre_rc = KIMI_BATCH_ERR_OOM;
                        } else {
                            ran_sharded_scr_ensure = true;
                        }
                    }
                }
            }
        }
        pre_rc = eng->with_sched_fault(pre_rc);
        if (eng->has_ctrl && det_need_ctrl_sync) {
            // Agree on both status (OK iff global_cap > 0) AND exact min(step_accept_cap) across all
            // ranks in a single 2-byte unary-mask allreduce-AND so asymmetric admission fallback never
            // enters mismatched decode graphs!
            const uint32_t local_cap = (pre_rc == KIMI_BATCH_OK)
                ? std::min<uint32_t>(step_accept_cap, KIMI_MAX_DECODE_M) : 0u;
            const uint16_t lmask = (local_cap >= 16u) ? 0xFFFFu : uint16_t((1u << local_cap) - 1u);
            uint8_t local_m[2]  = {uint8_t(lmask & 0xFFu), uint8_t(lmask >> 8u)};
            uint8_t global_m[2] = {};
            if (kimi_comm_v5_ctrl_allreduce_and_bytes(eng->comm, local_m, global_m, sizeof(local_m)) == 0) {
                // The control channel failed (and is closed): fatal, never a recoverable ADMISSION.
                pre_rc = (pre_rc != KIMI_BATCH_OK && pre_rc != KIMI_BATCH_ERR_ADMISSION) ? pre_rc : KIMI_BATCH_ERR_RDMA;
            } else {
                const uint32_t gmask = uint32_t(global_m[0]) | (uint32_t(global_m[1]) << 8u);
                uint32_t global_cap = 0u;
                while (global_cap < KIMI_MAX_DECODE_M && ((gmask >> global_cap) & 1u) != 0u) {
                    global_cap++;
                }
                if (global_cap == 0u) {
                    // Some rank failed. A unanimous ADMISSION (no rank could reserve even one row) is a clean
                    // rejection: nothing has run, failed reservations were rolled back, and the switch above (if
                    // any) is identical everywhere. Leaves evicted before the reservation failed stay evicted:
                    // acceptable only because eviction is deterministic and identical on every rank (Test 10f).
                    // Any other outcome is fatal on every rank.
                    pre_rc = eng->sync_ctrl_status(pre_rc, true);
                    if (pre_rc == KIMI_BATCH_OK) pre_rc = KIMI_BATCH_ERR_STATE;
                } else {
                    step_accept_cap = global_cap;
                }
            }
        }
        if (pre_rc != KIMI_BATCH_OK) {
#if KIMI_LONE_DECODER_FAST_PATH || KIMI_COALESCE_COLD_PREFIX
            // A concurrent prefill writes back its final root. An unaligned C=1 suffix can
            // still have its only current copy in the mirror when the first decode is refused.
            bool saved_prefill = m.generated == 1u;
#if KIMI_COALESCE_COLD_PREFIX
            saved_prefill &= !m.c1_prefill_rows || m.prefill_pos % SCHED_PAGE_TOKENS == 0u;
#endif
            if (reserve_writeback && saved_prefill && pre_rc == KIMI_BATCH_ERR_ADMISSION)
                eng->c1_mirror_seq_id = SCHED_INVALID_SEQ;
#endif
            if (det_need_ctrl_sync && sharded_dyn_step) {
                eng->invalidate_batch_decode_graphs();
                kimi::reset_synced_dsa_scr(&eng->batch_arena);
            }
            if (!det_need_ctrl_sync && eng->has_ctrl && eng->comm) {
                // This plan needs neither a new page nor a writable root. An unexpected
                // refusal is a fault, never permission to enter the collective tip retry.
                kimi::stop_control_mesh(eng, pre_rc);
                if (pre_rc == KIMI_BATCH_ERR_ADMISSION) return KIMI_BATCH_ERR_STATE;
            }
            return pre_rc;
        }
        if (ran_sharded_scr_ensure) {
            kimi::note_synced_dsa_scr(&eng->batch_arena, sharded_scr_need_cap, CTX_V6_MAX_TREE_M);
        }

#if KIMI_LONE_DECODER_FAST_PATH || KIMI_COALESCE_COLD_PREFIX
        if (multi_resident) eng->c1_mirror_seq_id = sid;
#endif
        return KIMI_BATCH_OK;
    }

    KimiStepState root_state() const {
        eng->sampling_temp = m.temp;
        eng->sampling_seed = m.seed;

        KimiStepState s{};
        s.active_rows      = 1u;
        s.seq_id           = sid;
        s.kv_len           = prev_pos;
        s.tokens[0]        = m.next_input_token;
        s.positions[0]     = prev_pos;
        s.tree_parent[0]   = -1;
        s.ancestor_mask[0] = 1u;
        s.flags            = (m.temp > 0.0f) ? 0u : 1u;
        return s;
    }

    int32_t verify_and_commit() {
#if KIMI_DSPARK_CTX_WITH_TIP
        if (eng->dspark_ctx && !eng->holds_draft_tip(sid, prev_pos)) {
            if (int rc = save_c1_draft_tip(eng)) return rc;
            eng->reset_dspark_ctx();
            dspark_tree_set_kv_min_pos(eng->dspark_ctx, allow_dspark ? prev_pos : m.prefill_pos);
        }
#endif
        KimiStepState s = root_state();

        const bool may_straddle = (allow_dspark_step && step_accept_cap > 1u && k_to_blk < step_accept_cap);
        const bool try_commit_overlap = (allow_dspark_step && step_accept_cap > 1u && !may_straddle);
        const uint32_t eff_cap = (rem_gen > 0u) ? std::min<uint32_t>(rem_gen, step_accept_cap) : step_accept_cap;
        uint32_t acc_toks[KIMI_MAX_DECODE_M] = {};
        uint32_t acc_path[KIMI_MAX_DECODE_M] = {};
        uint32_t n_acc = 0u, drafted = 0u, acc_draft = 0u;
        bool used_sharded_dyn = false;
        KimiFastStatus vrc = run_verify_ares_checked(eng, [&] { return exec_verify_local(
            eng, &s, acc_toks, &n_acc, nullptr, &drafted, &acc_draft,
            allow_dspark_step, (may_straddle || try_commit_overlap), acc_path, eff_cap, &used_sharded_dyn,
            m.top_logprobs, true, sharded_dyn_step
#if KIMI_WIDE_COPY_ADAPTIVE
            , &take_copy
#endif
            ); });
#if KIMI_WIDE_COPY_ADAPTIVE
        if (vrc == KIMI_FAST_OK && take_copy) {
#if KIMI_PARTIAL_TIP_CACHE
            // Drafting advanced the work generation without writing target KV or KDA.
            m.tip_mirror_gen = eng->c1_work_gen;
#endif
            eng->has_prev_draft_tree = false;
            eng->invalidate_dspark_prime();
            return KIMI_BATCH_OK;
        }
#endif
        if (vrc != KIMI_FAST_OK || n_acc == 0u) return int32_t(vrc != KIMI_FAST_OK ? vrc : KIMI_FAST_ERR_CUDA);
        publish_c1_logprobs(eng, m);

        uint32_t comm_t[KIMI_MAX_DECODE_M] = {};
        comm_t[0] = m.next_input_token;
        for (uint32_t i = 1u; i < n_acc; i++) comm_t[i] = acc_toks[i - 1u];

        // Committing any draft row of an EDV- or dynamic-K-filtered verify makes this sequence's
        // KV pages and KDA state depend on its draft tree, so it stops publishing to the exact prefix caches (RAM
        // radix and NVMe) before the commit below could register a block. This conservative policy includes guarded draft rows. A straddling
        // commit whose first slice holds only row 0 still registers that block boundary. n_acc and the arming are
        // identical on every rank, so the radix caches stay in lockstep.
        const bool tree_taint = eng->last_verify_tree_filtered && n_acc > 1u;
#if KIMI_DSPARK_CTX_WITH_TIP
        const bool first_tree_taint = tree_taint && sched_v7_seq_prefix_publish_allowed(eng->sched, sid);
#endif
        auto taint_tree = [&]() -> int32_t {
            if (!tree_taint || sched_v7_seq_prefix_publish_allowed(eng->sched, sid) == 0u) return KIMI_BATCH_OK;
            return sched_v7_seq_disable_prefix_publish(eng->sched, sid) == SCHED_OK ? KIMI_BATCH_OK
                                                                                   : KIMI_BATCH_ERR_STATE;
        };
        if (!(may_straddle && eng->has_pending_tree_commit && k_to_blk < n_acc && k_to_blk <= 1u)) {
            const int32_t trc = taint_tree();
            if (trc != KIMI_BATCH_OK) return fail_c1_post_verify(eng, trc);
        }

        auto commit_kv_from_staged_or_ctx = [&](uint32_t slice_pos, uint32_t slice_cnt,
                                                const uint32_t* staged_acc_path,
                                                cudaStream_t st) -> bool {
            if (!used_sharded_dyn) {
                return eng->sync_ctx_pools_range_to_sched(sid, slice_pos, slice_cnt, st);
            }
            if (!staged_acc_path || !eng->d_acc_path || !eng->h_pinned_acc_path || slice_cnt > KIMI_MAX_DECODE_M) {
                return false;
            }
            __nv_bfloat16* mla_slab = sched_v7_get_mla_kv_slab(eng->sched);
            __nv_bfloat16* dsa_slab = sched_v7_get_dsa_kv_slab(eng->sched);
            const uint32_t* sched_pt = sched_v7_get_seq_page_table_dev(eng->sched, sid);
            const uint32_t max_lp = sched_v7_get_gpu_kv_pages_allocated(eng->sched);
            const uint32_t n_mla = uint32_t(eng->ctx_pools.size());
            if (!mla_slab || !sched_pt || !eng->d_ctx_stage_mla_ptrs) return false;
            if (!eng->wait_h2d_pinned()) return false;
            for (uint32_t k = 0u; k < slice_cnt; k++) eng->h_pinned_acc_path[k] = staged_acc_path[k];
            if (cudaMemcpyAsync(eng->d_acc_path, eng->h_pinned_acc_path, slice_cnt * sizeof(uint32_t),
                                cudaMemcpyHostToDevice, st) != cudaSuccess ||
                !eng->mark_h2d_pinned(st)) {
                return false;
            }
#if KIMI_MLA_LOCAL_MIRROR
            auto& ba = eng->batch_arena;
            const bool append = ba.mirror_state.append(eng->c1_pass_state, sid, ba.mirror_cap, slice_pos, slice_cnt);
#endif
            kimi::launch_c1_commit_staged_kv_to_sched(
                eng->d_ctx_stage_mla_ptrs, eng->d_ctx_stage_dsa_ptrs,
                eng->d_acc_path, sched_pt,
                slice_pos, slice_cnt, n_mla,
                eng->cfg.world_size, eng->cfg.rank, max_lp,
#if KIMI_MLA_LOCAL_MIRROR
                append ? ba.mirror : nullptr,
#endif
                mla_slab, dsa_slab, st
#if KIMI_MLA_LOCAL_MIRROR
                , ba.mirror_cap
#endif
                );
#if KIMI_MLA_LOCAL_MIRROR_CHECK
            if (append && ba.mirror_state.len && eng->check_mirror_append(sched_pt, slice_pos, slice_cnt, st) != cudaSuccess)
                return false;
#endif
            return cudaGetLastError() == cudaSuccess;
        };

        auto commit_sched_slice = [&](uint32_t slice_pos, const uint32_t* slice_toks, uint32_t slice_cnt,
                                      uint32_t bonus_tok, bool snapshot_kda,
                                      const uint32_t* staged_acc_path,
                                      cudaStream_t st = nullptr) -> int32_t {
            cudaStream_t cst = st ? st : eng->stream_main;
            if (eng->has_ctrl) {
                SchedMemUsage rmu{};
                sched_v7_get_mem_usage(eng->sched, &rmu);
                if (rmu.kv_pages_retired_pending > 0u ||
                    rmu.kda_slots_retired_pending > 0u ||
                    rmu.seqs_retired_pending > 0u) {
                    if (cudaStreamSynchronize(cst) != cudaSuccess) return KIMI_BATCH_ERR_CUDA;
                    sched_v7_reclaim_retired_slots(eng->sched, sched_v7_current_epoch(eng->sched));
                }
            }
            uint32_t kda_sync_slot = SCHED_INVALID_SLOT;
            uint32_t need_kda_sync = 0u;
            SchedStatus pst = sched_v7_c1_prepare_step(
                eng->sched, sid, slice_pos + slice_cnt, 0u, snapshot_kda ? 1u : 0u,
                &kda_sync_slot, &need_kda_sync, cst);
            if (pst != SCHED_OK) return map_sched_err(pst);
            if (snapshot_kda && kda_sync_slot != SCHED_INVALID_SLOT) {
                if (!eng->sync_engine_to_kda_slot(kda_sync_slot, cst)) {
                    return KIMI_BATCH_ERR_CUDA;
                }
            }
            if (!commit_kv_from_staged_or_ctx(slice_pos, slice_cnt, staged_acc_path, cst)) {
                return KIMI_BATCH_ERR_CUDA;
            }
            if (cudaGetLastError() != cudaSuccess) return KIMI_BATCH_ERR_CUDA;
            if (snapshot_kda) {
                if (cudaStreamSynchronize(cst) != cudaSuccess) return KIMI_BATCH_ERR_CUDA;
                if (eng->comm && kimi_comm_v5_get_error(eng->comm) != COMM_V5_OK) return KIMI_BATCH_ERR_RDMA;
            }
            SchedStatus fst = sched_v7_c1_finalize_step(
                eng->sched, sid, slice_toks, slice_cnt, 0u, snapshot_kda ? 1u : 0u,
                kda_sync_slot, cst);
            if (fst != SCHED_OK) return map_sched_err(fst);
            return KIMI_BATCH_OK;
            uint32_t done = 0u;
            while (done < slice_cnt) {
                if (eng->has_ctrl) {
                    if (cudaStreamSynchronize(cst) != cudaSuccess) return KIMI_BATCH_ERR_CUDA;
                    sched_v7_reclaim_retired_slots(eng->sched, sched_v7_current_epoch(eng->sched));
                }
                uint32_t rem = slice_cnt - done;
                uint32_t seq_tree_nodes[SCHED_MAX_SEQS] = {};
                const int32_t*  seq_parents_ptrs[SCHED_MAX_SEQS] = {};
                const uint32_t* seq_tokens_ptrs[SCHED_MAX_SEQS]  = {};
                int32_t lin_p[KIMI_MAX_DECODE_M] = {};
                for (uint32_t i = 0u; i < rem; i++) lin_p[i] = (i == 0u) ? -1 : int32_t(i - 1u);
                seq_tree_nodes[sid]   = rem;
                seq_parents_ptrs[sid] = lin_p;
                seq_tokens_ptrs[sid]  = slice_toks + done;

                BatchedStepDescriptor sb{};
                if (sched_v7_build_batch_active(eng->sched, &sid, 1u, seq_tree_nodes, seq_parents_ptrs, seq_tokens_ptrs, 1u, 0.7f, &sb, cst) != SCHED_OK ||
                    sb.num_seqs == 0u || sb.seqs[0].row_count == 0u) {
                    return KIMI_BATCH_ERR_STATE;
                }
                uint32_t take = std::min<uint32_t>(rem, sb.seqs[0].row_count);
                bool at_end = (done + take == slice_cnt);
                SchedSeqCommitReq cm{};
                cm.seq_id         = sid;
                cm.accepted_count = take;
                for (uint32_t i = 0u; i < take; i++) {
                    cm.accepted_rows[i]   = sb.seqs[0].row_start + i;
                    cm.accepted_tokens[i] = slice_toks[done + i];
                }
                cm.winning_kda_slot = sb.rows[sb.seqs[0].row_start + take - 1u].kda_out_slot;
                cm.bonus_token      = at_end ? bonus_tok : slice_toks[done + take];
                if (at_end && snapshot_kda) {
                    if (!eng->sync_engine_to_kda_slot(cm.winning_kda_slot, cst)) return KIMI_BATCH_ERR_CUDA;
                }
                if (!commit_kv_from_staged_or_ctx(slice_pos + done, take, staged_acc_path ? (staged_acc_path + done) : nullptr, cst)) {
                    return KIMI_BATCH_ERR_CUDA;
                }
                uint32_t reg_pfx = (at_end && snapshot_kda) ? 1u : 0u;
                if (cudaGetLastError() != cudaSuccess) return KIMI_BATCH_ERR_CUDA;
                if (reg_pfx != 0u) {
                    if (cudaStreamSynchronize(cst) != cudaSuccess) return KIMI_BATCH_ERR_CUDA;
                    if (eng->comm && kimi_comm_v5_get_error(eng->comm) != COMM_V5_OK) return KIMI_BATCH_ERR_RDMA;
                }
                if (sched_v7_commit_batch(eng->sched, &sb, &cm, 1u, reg_pfx, cst) != SCHED_OK) {
                    return KIMI_BATCH_ERR_STATE;
                }
                done += take;
            }
            return KIMI_BATCH_OK;
        };

        const uint32_t* sh_path = used_sharded_dyn ? acc_path : nullptr;
        if (may_straddle && eng->has_pending_tree_commit) {
            if (k_to_blk < n_acc) {
                if (exec_commit_local(eng, acc_path, k_to_blk, !used_sharded_dyn, true, false, false) != KIMI_FAST_OK) {
                    return fail_c1_post_verify(eng, KIMI_BATCH_ERR_CUDA);
                }
                int32_t rc1 = commit_sched_slice(prev_pos, comm_t, k_to_blk, comm_t[k_to_blk], true, sh_path);
                if (rc1 != KIMI_BATCH_OK) return fail_c1_post_verify(eng, rc1);
                const int32_t trc = taint_tree();  // no-op if already tainted above (k_to_blk >= 2)
                if (trc != KIMI_BATCH_OK) return fail_c1_post_verify(eng, trc);
                if (exec_commit_local(eng, acc_path + k_to_blk, n_acc - k_to_blk, !used_sharded_dyn, false, true, false) != KIMI_FAST_OK) {
                    return fail_c1_post_verify(eng, KIMI_BATCH_ERR_CUDA);
                }
                copy_dspark_accepted_taps(eng, acc_path, n_acc);
                bool hit_blk2 = (((prev_pos + n_acc) & (SCHED_PAGE_TOKENS - 1u)) == 0u);
                int32_t rc2 = commit_sched_slice(prev_pos + k_to_blk, comm_t + k_to_blk, n_acc - k_to_blk,
                                                 acc_toks[n_acc - 1u], hit_blk2,
                                                 sh_path ? (sh_path + k_to_blk) : nullptr);
                if (rc2 != KIMI_BATCH_OK) return fail_c1_post_verify(eng, rc2);
            } else {
                if (exec_commit_local(eng, acc_path, n_acc, !used_sharded_dyn, false, false, true) != KIMI_FAST_OK) {
                    return fail_c1_post_verify(eng, KIMI_BATCH_ERR_CUDA);
                }
                bool hit_blk = (((prev_pos + n_acc) & (SCHED_PAGE_TOKENS - 1u)) == 0u);
                int32_t rc1 = commit_sched_slice(prev_pos, comm_t, n_acc, acc_toks[n_acc - 1u], hit_blk, sh_path);
                if (rc1 != KIMI_BATCH_OK) return fail_c1_post_verify(eng, rc1);
            }
        } else if (try_commit_overlap && eng->has_pending_tree_commit) {
            bool hit_blk = (((prev_pos + n_acc) & (SCHED_PAGE_TOKENS - 1u)) == 0u);
            if (!hit_blk) {
                // Overlap KDA + MLA/sharded-sched_v7 commit on stream_side behind Rust SSE + next step's DSpark!
                copy_dspark_accepted_taps(eng, acc_path, n_acc);
                if (cudaEventRecord(eng->ev_split, eng->stream_main) != cudaSuccess ||
                    cudaStreamWaitEvent(eng->stream_side, eng->ev_split, 0) != cudaSuccess) {
                    return fail_c1_post_verify(eng, KIMI_BATCH_ERR_CUDA);
                }
                eng->side_commit_fence = kimi::KimiEngine::SideCommitFence::drain_stream;
                if (exec_commit_local(eng, acc_path, n_acc, !used_sharded_dyn, false, false, false, eng->stream_side) != KIMI_FAST_OK) {
                    eng->wait_pending_side_commit(eng->stream_main);
                    return fail_c1_post_verify(eng, KIMI_BATCH_ERR_CUDA);
                }
                int32_t rc1 = commit_sched_slice(prev_pos, comm_t, n_acc, acc_toks[n_acc - 1u], false, sh_path, eng->stream_side);
                if (!eng->finish_side_commit()) return fail_c1_post_verify(eng, KIMI_BATCH_ERR_CUDA);
                if (rc1 != KIMI_BATCH_OK) return fail_c1_post_verify(eng, rc1);
            } else {
                if (exec_commit_local(eng, acc_path, n_acc, !used_sharded_dyn, false, false, true) != KIMI_FAST_OK) {
                    return fail_c1_post_verify(eng, KIMI_BATCH_ERR_CUDA);
                }
                int32_t rc1 = commit_sched_slice(prev_pos, comm_t, n_acc, acc_toks[n_acc - 1u], hit_blk, sh_path);
                if (rc1 != KIMI_BATCH_OK) return fail_c1_post_verify(eng, rc1);
            }
        } else {
            bool hit_blk = (((prev_pos + n_acc) & (SCHED_PAGE_TOKENS - 1u)) == 0u);
            int32_t rc1 = commit_sched_slice(prev_pos, comm_t, n_acc, acc_toks[n_acc - 1u], hit_blk, sh_path);
            if (rc1 != KIMI_BATCH_OK) return fail_c1_post_verify(eng, rc1);
        }

        flush_pending_c1_irls(eng);
#if KIMI_WIDE_COPY_ADAPTIVE
        if (eng->adaptive_wide) {
            const bool buckets = !(eng->graphs_captured && !eng->ctx_pools.empty() && prev_pos >= KIMI_IDX_KEEP);
            const auto launched = kimi::spec_boost::spec_horizon_launch_rows(drafted + 1u, buckets);
            m.wide_history.narrow(drafted + 1u, launched, drafted ? &eng->prev_draft_tree : nullptr, n_acc);
        }
#endif
#if KIMI_TURBO_DECODE_DYNK
        if (eng->turbo && drafted) eng->commit_dynk(m.dynk, acc_draft);
#endif
        eng->c1_prime.advance(allow_dspark, prev_pos, n_acc);
#if KIMI_DSPARK_CTX_WITH_TIP
        if (allow_dspark_step) eng->note_draft_tip(sid, prev_pos + n_acc);
        if (first_tree_taint) {
            if (int rc = save_c1_draft_tip(eng)) return fail_c1_post_verify(eng, rc);
            if (allow_dspark_step) eng->note_draft_tip(sid, prev_pos + n_acc);
        }
#endif
        for (uint32_t i = 0u; i < n_acc; i++) m.all_tokens.push_back(acc_toks[i]);
        eng->c1_step_committed(sid);
#if KIMI_LONE_DECODER_FAST_PATH || KIMI_COALESCE_COLD_PREFIX
        m.lone_writeback_pos = multi_resident ? prev_pos + n_acc : UINT32_MAX;
#endif
        m.next_input_token = acc_toks[n_acc - 1u];
        m.generated       += n_acc;

        if (out_res) {
            std::memset(out_res, 0, sizeof(*out_res));
            out_res->seq_id                = sid;
            out_res->num_tokens            = n_acc;
            for (uint32_t i = 0u; i < n_acc; i++) out_res->tokens[i] = acc_toks[i];
            out_res->drafted_tokens        = drafted;
            out_res->accepted_draft_tokens = acc_draft;
            out_res->kv_pos                = prev_pos + n_acc;
            out_res->status                = KIMI_BATCH_OK;
            if (m.prefix_hit_tokens > 0u) out_res->flags |= KIMI_BATCH_RES_PREFIX_HIT;
            if (m.max_tokens > 0u && m.generated >= m.max_tokens) out_res->flags |= KIMI_BATCH_RES_FINISHED;
        }
        return KIMI_BATCH_OK;
    }

};
}  // namespace

// KIMI_BATCH_ERR_ADMISSION from this step is the same on every rank and comes before any forward pass: the sequence
// is unchanged on every rank (scheduler position, pages, KDA root, token history, next input token, generated count;
// at most the C=1 mirror now holds this sequence's committed state, identically everywhere) and stays active. It may
// be stepped again later, which repeats the reservation (it succeeds once pages or KDA slots are free), or released.
// When the sequence has reached its context capacity the rejection repeats forever: release it.
#if KIMI_REMOTE_KV_CACHE || KIMI_MLA_LOCAL_MIRROR || KIMI_MLA_RANK_PARTIAL_LSE
static void c1_stop_mesh(void* ctx) {
    abort_step(*static_cast<kimi::KimiEngine*>(ctx), KIMI_BATCH_ERR_CUDA);
}
#endif

int32_t exec_isolated_copy(kimi::KimiEngine*, uint32_t, uint32_t, KimiBatchSeqResult*);

static int32_t run_c1_decode(kimi::KimiEngine* eng, uint32_t sid, KimiBatchSeqResult* out) {
    C1DecodeStep step{eng, sid, out};
    int32_t rc = step.prepare();
    if (rc != KIMI_BATCH_OK) return rc;
    rc = step.reserve();
    if (rc != KIMI_BATCH_OK) return rc;
#if KIMI_MLA_LOCAL_MIRROR_CHECK
    const bool mirrored = step.sharded_dyn_step && eng->mirror_active(sid, step.prev_pos);
#endif
#if KIMI_WIDE_COPY_ADAPTIVE
    rc = kimi::ctrl::verify_or_handoff_copy(eng->sched, sid, step.info.num_kv_pages, step.take_copy,
        [&] { return step.verify_and_commit(); },
        [&] { return exec_isolated_copy(eng, sid, step.prev_pos, out); });
    if (step.take_copy) return rc;  // the batched verifier checks its own mirror
#else
    rc = step.verify_and_commit();
#endif
#if KIMI_MLA_LOCAL_MIRROR_CHECK
    if (rc == KIMI_BATCH_OK && mirrored && eng->mirror_report(false) != KIMI_FAST_OK) rc = KIMI_BATCH_ERR_CUDA;
#endif
    return rc;
}

int32_t exec_batch_c1_fast_decode(kimi::KimiEngine* eng, uint32_t sid, KimiBatchSeqResult* out,
                                  uint32_t copy_pos = UINT32_MAX) {
    auto run = [&] {
        return copy_pos == UINT32_MAX ? run_c1_decode(eng, sid, out) : exec_isolated_copy(eng, sid, copy_pos, out);
    };
#if KIMI_MLA_LOCAL_MIRROR
    return kimi::ctrl::run_with_decode_ticket(eng->begin_mirror_step(sid, c1_stop_mesh), run);
#elif KIMI_REMOTE_KV_CACHE || KIMI_MLA_RANK_PARTIAL_LSE
    return kimi::ctrl::run_with_decode_ticket(
        kimi::rkv::TicketStep(eng->c1_pass_state, sid, &eng->c1_work_gen, c1_stop_mesh, eng), run);
#else
    return run();
#endif
}

// A concurrent prefill borrows the engine's sampling settings for its forward.
struct SamplingGuard {
    kimi::KimiEngine* e;
    float             saved_temp;
    uint64_t          saved_seed;
    SamplingGuard(kimi::KimiEngine* eng_, float temp_, uint64_t seed_)
        : e(eng_), saved_temp(eng_->sampling_temp), saved_seed(eng_->sampling_seed) {
        e->sampling_temp = temp_;
        e->sampling_seed = seed_;
    }
    ~SamplingGuard() {
        e->sampling_temp = saved_temp;
        e->sampling_seed = saved_seed;
    }
};

static void idle_prefill_peer(kimi::KimiEngine* eng, uint32_t sid, KimiBatchSeqResult& result) {
    const auto& m = eng->batch_seqs[sid];
    result = {};
    result.seq_id = sid;
    result.kv_pos = m.committed_pos();
    result.flags = m.in_decode ? 0u : KIMI_BATCH_RES_PREFILLING;
}

// Time-sliced single-slot prefill_v7 chunk during concurrent C >= 2 serving.
// Executes ONE page-aligned sharded prefill_v7 chunk on sid_pf = active_seqs[pf_idx] with
// optional tap capture for a saved drafter tip,
// unconditionally round-tripping sid_pf's KDA state between sched_v7 and engine scratch.
int32_t exec_batch_conc_pf_v7_chunk(
    kimi::KimiEngine* eng,
    const uint32_t* active_seqs,
    uint32_t n_active,
    uint32_t pf_idx,
    uint32_t n_dec,
    uint32_t n_short_pf,
    KimiBatchSeqResult* out_results)
{
    const uint32_t sid_pf = active_seqs[pf_idx];
#if KIMI_VISION
    BatchInjectionScope injection(*eng, sid_pf);
#endif
    auto& m = eng->batch_seqs[sid_pf];
    const uint32_t n_prompt = static_cast<uint32_t>(m.prompt_tokens.size());
    if (m.in_decode || m.prefill_pos >= n_prompt || n_prompt > eng->max_context_tokens) {
        return KIMI_BATCH_ERR_STATE;
    }

    // 1 & 2. Drain any pending overlapped C=1 side-stream commit and flush any lingering C=1 mirror
    //        back to sched_v7 (agreed across all 6 ranks without tearing down ctrl_fds on admission
    //        backpressure!), then clear c1_mirror_seq_id and invalidate C=1 DSpark prime.
    {
        int32_t frc = eng->wait_pending_side_commit(eng->stream_main, true) ? KIMI_BATCH_OK : KIMI_BATCH_ERR_CUDA;
        if (frc == KIMI_BATCH_OK && eng->c1_mirror_seq_id != SCHED_INVALID_SEQ) {
            frc = eng->flush_c1_mirror_to_sched(eng->stream_main);
        }
        frc = agree_recoverable_status(eng, frc);
        if (frc != KIMI_BATCH_OK) return frc;
    }
    eng->c1_mirror_seq_id = SCHED_INVALID_SEQ;
    eng->invalidate_dspark_prime();

    // Compute page-aligned chunk bounded by conc_pf_chunk & pf_v7_chunk_m (with near-tail checkpoint cap).
    uint32_t max_chunk = std::min<uint32_t>(eng->conc_pf_chunk, eng->pf_v7_chunk_m);
#ifdef KIMI_HAS_PREFILL_V7
    if (eng->pf_v7_ws.initialized) {
        max_chunk = std::min<uint32_t>(max_chunk, eng->pf_v7_ws.cfg.max_chunk_m);
    }
#endif
    const uint32_t chunk = sched_v7_concurrent_prefill_chunk(m.prefill_pos, n_prompt, max_chunk);

    const bool is_final = (m.prefill_pos + chunk >= n_prompt);
    const uint32_t end_pos = m.prefill_pos + chunk;
    const uint32_t reg_prefix = ((end_pos & (SCHED_PAGE_TOKENS - 1u)) == 0u) ? 1u : 0u;

    // 3. Pre-ensure pf_v7_ws, batch_arena, and DSA scratch (synced across all 6 ranks!).
    const int32_t ws_rc = c1_ensure_sharded_ws(eng, end_pos, true);
    if (ws_rc != KIMI_BATCH_OK) return ws_rc;

    // 4 & 5a. Reclaim retired slots (if ctrl), prepare KV pages + writable KDA root for sid_pf,
    //         and unconditionally load sid_pf's KDA state into engine scratch (zeroed on pos==0,
    //         exact state on pos>0). Uses agree_recoverable_status so unanimous SCHED_ERR_ADMISSION
    //         returns cleanly WITHOUT closing control sockets!
#if KIMI_COALESCE_COLD_PREFIX
    C1MergedPass held{eng, sid_pf};
    SchedV7C1PrefillPass pass{chunk, chunk, 0u, {0u}};
    const bool snapshot = !eng->turbo && c1_add_cold_checkpoint(eng, sid_pf, m.prefill_pos, pass);
#endif
    uint32_t kda_sync_slot = SCHED_INVALID_SLOT;
    uint32_t need_kda_sync = 0u;
    {
        int32_t prep_rc = KIMI_BATCH_OK;
        if (eng->has_ctrl) {
            SchedMemUsage rmu{};
            sched_v7_get_mem_usage(eng->sched, &rmu);
            if (rmu.kv_pages_retired_pending > 0u ||
                rmu.kda_slots_retired_pending > 0u ||
                rmu.seqs_retired_pending > 0u) {
                if (cudaStreamSynchronize(eng->stream_main) != cudaSuccess) {
                    prep_rc = KIMI_BATCH_ERR_CUDA;
                } else {
                    sched_v7_reclaim_retired_slots(eng->sched, sched_v7_current_epoch(eng->sched));
                }
            }
        }
        if (prep_rc == KIMI_BATCH_OK) {
            SchedStatus pst = SCHED_OK;
            try {
#if KIMI_COALESCE_COLD_PREFIX
                if (snapshot) pst = c1_prepare_merged_pass(eng, pass, m.prefill_pos, held, &kda_sync_slot, &need_kda_sync);
                else
#endif
                pst = sched_v7_c1_prepare_step(
                    eng->sched, sid_pf, end_pos, 1u, 1u,
                    &kda_sync_slot, &need_kda_sync, eng->stream_main);
            } catch (const std::bad_alloc&) {
                pst = SCHED_ERR_OOM;
            }
            (void)need_kda_sync;
            prep_rc = c1_map_sched_err(pst);
        }
        if (prep_rc == KIMI_BATCH_OK) {
            if (kda_sync_slot == SCHED_INVALID_SLOT ||
                !eng->sync_kda_slot_to_engine(kda_sync_slot, eng->stream_main)) {
                prep_rc = KIMI_BATCH_ERR_CUDA;
            }
        }
#if KIMI_COALESCE_COLD_PREFIX
        if (snapshot) {
            bool all = false;
            prep_rc = agree_merged_prepare(eng, prep_rc, held.ck.n > 0u, all);
            if (!all) held.release();
        } else
#endif
        prep_rc = agree_recoverable_status(eng, prep_rc);
        if (prep_rc != KIMI_BATCH_OK) return prep_rc;
    }

    auto capture = kimi::KimiEngine::kSkipDraft;
    // Keep the admitted tip and the new suffix rows together across concurrent slices.
#if KIMI_DSPARK_CTX_WITH_TIP
    if (has_prefill_draft_tip(eng, m)) {
        capture = kimi::KimiEngine::kCaptureConcurrentTip;
        if (int rc = prepare_prefill_draft(eng, m)) return rc;
    }
#endif
    uint32_t tok0 = 0u;
    KimiFastStatus src = KIMI_FAST_OK;
    {
        SamplingGuard sg(eng, m.temp, m.seed);
        src = eng->exec_prefill_sharded_v8(
            sid_pf, m.prompt_tokens.data() + m.prefill_pos, chunk, m.prefill_pos,
            is_final, is_final, is_final ? &tok0 : nullptr, is_final ? m.top_logprobs : 0u,
            capture
#if KIMI_COALESCE_COLD_PREFIX
            , held.ck.n ? &held.ck : nullptr
#endif
            );
    }

    // 6a. Confirm forward pass succeeded globally on all 6 ranks BEFORE mutating kda_sync_slot or finalizing!
    int32_t fwd_rc = (src == KIMI_FAST_OK) ? KIMI_BATCH_OK : int32_t(src);
#if KIMI_COALESCE_COLD_PREFIX
    if (held.ck.n) {
        bool exact = false;
        fwd_rc = c1_merged_pass_vote(eng, src, exact, false);
        if (!exact) held.release();
    } else
#endif
    if (fwd_rc == KIMI_BATCH_OK) {
        if (cudaGetLastError() != cudaSuccess ||
            cudaStreamSynchronize(eng->stream_main) != cudaSuccess) {
            fwd_rc = KIMI_BATCH_ERR_CUDA;
        } else if (eng->comm && kimi_comm_v5_get_error(eng->comm) != COMM_V5_OK) {
            fwd_rc = KIMI_BATCH_ERR_RDMA;
        }
    }
    if (eng->has_ctrl) fwd_rc = eng->sync_ctrl_status(fwd_rc);
    if (fwd_rc != KIMI_BATCH_OK) return fwd_rc;

    // 6b. Pre-reserve m.all_tokens on is_final (guaranteeing noexcept Stage 7 commit!),
    //     unconditionally write updated KDA state back to kda_sync_slot, sync stream, and
    //     agree globally BEFORE committing scheduler state!
    int32_t wb_rc = KIMI_BATCH_OK;
    if (is_final) {
        try {
            m.all_tokens.reserve(m.all_tokens.size() + 1u);
        } catch (const std::bad_alloc&) {
            wb_rc = KIMI_BATCH_ERR_OOM;
        }
    }
    if (wb_rc == KIMI_BATCH_OK) {
        if (!eng->sync_engine_to_kda_slot(kda_sync_slot, eng->stream_main) ||
            cudaGetLastError() != cudaSuccess ||
            cudaStreamSynchronize(eng->stream_main) != cudaSuccess) {
            wb_rc = KIMI_BATCH_ERR_CUDA;
        }
    }
    if (eng->has_ctrl) wb_rc = eng->sync_ctrl_status(wb_rc);
    if (wb_rc != KIMI_BATCH_OK) return wb_rc;

    // 6c. Finalize scheduler state (agreed globally so any rank-local bad_alloc fails closed cleanly!)
    //     and perform best-effort L2 NVMe spill (must never throw past finalize).
    sched_v7_reclaim_retired_slots(eng->sched, sched_v7_current_epoch(eng->sched));
    SchedStatus fst = SCHED_OK;
    try {
        uint32_t remaining = chunk;
#if KIMI_COALESCE_COLD_PREFIX
        if (held.ck.n) {
            fst = sched_v7_c1_finalize_prefill_ckpt(eng->sched, sid_pf, held.ck.rows[0], held.ck.slots[0]);
            remaining -= held.ck.rows[0];
        }
        if (fst == SCHED_OK)
#endif
            fst = sched_v7_c1_finalize_step(
                eng->sched, sid_pf, nullptr, remaining, 1u, reg_prefix, kda_sync_slot, eng->stream_main);
    } catch (const std::bad_alloc&) {
        fst = SCHED_ERR_OOM;
    }
    int32_t fin_rc = fst == SCHED_ERR_ADMISSION ? KIMI_BATCH_ERR_STATE : c1_map_sched_err(fst);
    if (eng->has_ctrl) fin_rc = eng->sync_ctrl_status(fin_rc);
    if (fin_rc != KIMI_BATCH_OK) {
        if (eng->comm) kimi_comm_v5_inject_error(eng->comm, COMM_V5_ERR_STOPPED);
        return fin_rc;
    }
    // 7. Commit sid_pf metadata, out_results[0..n_active-1], and burst budget ONLY AFTER finalize succeeds!
    finish_finalized_prefill<true>(eng, sid_pf, m, chunk, reg_prefix ? kda_sync_slot : SCHED_INVALID_SLOT);
#if KIMI_DSPARK_CTX_WITH_TIP
    if (capture == kimi::KimiEngine::kCaptureConcurrentTip) eng->note_draft_tip(sid_pf, end_pos);
#endif
    if (is_final) {
        m.in_decode        = true;
        m.next_input_token = tok0;
        m.generated       += 1u;
        m.all_tokens.push_back(tok0);
        publish_c1_logprobs(eng, m);
    } else {
        m.last_logprobs.clear();
    }

    for (uint32_t i = 0u; i < n_active; i++) {
        if (i != pf_idx) {
            eng->batch_seqs[active_seqs[i]].last_logprobs.clear();
        }
    }

    if (out_results) {
        for (uint32_t i = 0u; i < n_active; i++) {
            auto& res = out_results[i];
            std::memset(&res, 0, sizeof(res));
            const uint32_t sid_i = active_seqs[i];
            res.seq_id = sid_i;
            res.status = KIMI_BATCH_OK;
            if (i == pf_idx) {
                res.kv_pos = m.prefill_pos;
                if (m.prefix_hit_tokens > 0u) res.flags |= KIMI_BATCH_RES_PREFIX_HIT;
                if (is_final) {
                    res.num_tokens = 1u;
                    res.tokens[0]  = tok0;
                    if (m.max_tokens > 0u && m.generated >= m.max_tokens) {
                        res.flags |= KIMI_BATCH_RES_FINISHED;
                    }
                } else {
                    res.flags |= KIMI_BATCH_RES_PREFILLING;
                }
            } else {
                idle_prefill_peer(eng, sid_i, res);
            }
        }
    }

    eng->conc_pf_dec_budget = (n_dec > 0u) ? eng->conc_pf_dec_burst
                            : ((n_short_pf > 0u) ? 1u : 0u);
    return KIMI_BATCH_OK;
}

// Returns borrowed prefill activations once all work queued on them has
// completed. Reports false if any completion status failed.
bool release_borrowed_arena(kimi::KimiEngine* eng) {
    if (!eng->batch_arena.borrowed) return true;
    bool ok = eng->wait_pending_side_commit(eng->stream_main, true);
    ok = cudaStreamSynchronize(eng->stream_main) == cudaSuccess && ok;
    ok = cudaStreamSynchronize(eng->stream_side) == cudaSuccess && ok;
    eng->invalidate_batch_decode_graphs();
#if KIMI_MLA_MIRROR_COMPACT
    if (eng->batch_arena.needs_mirror_hi_release()) eng->release_mirror_hi();
#endif
    eng->batch_arena.free();
    eng->batch_arena_ptrs_bound = false;
    return ok;
}

// Borrows idle prefill activations for one forward + commit. The tail of the
// storage holds the DSA score scratch for a single tree.
bool borrow_prefill_arena(kimi::KimiEngine* eng, uint32_t pos) {
    auto& ba = eng->batch_arena;
    void* storage = eng->pf_ws.dev_ptr;
    size_t bytes = eng->pf_ws.arena_bytes;
#ifdef KIMI_HAS_PREFILL_V7
    if (eng->pf_v7_ws.arena_bytes > bytes) {
        bytes = eng->pf_v7_ws.arena_bytes;
        storage = eng->pf_v7_ws.dev_arena;
    }
#endif
    const uint32_t pages = (pos + SCHED_PAGE_TOKENS - 1u) >> SCHED_PAGE_SHIFT;
    const uint32_t cap = pos < KIMI_IDX_KEEP ? 0u :
        std::max(4096u, kimi::dsa_blks_bucket(pages + 3u) * SCHED_PAGE_TOKENS);
    const size_t plane = size_t(cap) * CTX_V6_MAX_TREE_M;
    bytes &= ~size_t(255);
    const size_t scratch = 3u * plane * sizeof(uint32_t);
    const uint32_t max_pages = std::max(eng->max_seq_pages,
        (eng->max_context_tokens + SCHED_PAGE_TOKENS - 1u) >> SCHED_PAGE_SHIFT);
    if (!storage || bytes <= scratch || !ba.alloc(eng->cfg.world_size, uint32_t(eng->ctx_pools.size()),
                                                  max_pages, false, storage, bytes - scratch, eng->stream_main))
        return false;
    if (cap) {
        auto* p = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(storage) + bytes - scratch);
        ba.dsa_scr_ptr = ba.dsa_scr_scores = reinterpret_cast<float*>(p);
        ba.dsa_scr_pos = p + plane;
        ba.dsa_scr_slots = p + 2 * plane;
        ba.dsa_scr_rows = CTX_V6_MAX_TREE_M;
        ba.dsa_scr_cap = cap;
    }
    return true;
}

// The batch arena exists from boot whenever the scheduler does (reserve_copy_arena), so the borrow and the
// narrow fallback are not taken in serving. Every rank still votes, so all ranks enter the same collectives
// whichever way it goes.
int32_t exec_isolated_copy(kimi::KimiEngine* eng, uint32_t sid, uint32_t pos, KimiBatchSeqResult* out) {
    KimiBatchSeqResult local{};
    KimiBatchSeqResult* res = out ? out : &local;
    struct Unwind {
        kimi::KimiEngine* eng;
        bool armed = true;
        ~Unwind() {
            if (armed) {
                abort_step(*eng, KIMI_BATCH_ERR_CUDA);
                release_borrowed_arena(eng);
            }
        }
    } unwind{eng};
    bool ready = eng->batch_arena.initialized || borrow_prefill_arena(eng, pos);
    if (eng->has_ctrl) {
        // A scheduler fault votes "not ready"; the status vote below then fails on every rank.
        uint8_t mine = (ready && eng->with_sched_fault(KIMI_BATCH_OK) == KIMI_BATCH_OK) ? 1u : 0u, all = 0;
        if (!kimi_comm_v5_ctrl_allreduce_and_bytes(eng->comm, &mine, &all, 1)) return KIMI_BATCH_ERR_RDMA;
        ready = all != 0;
    }
    if (!ready) {
        // Fence the stream-ordered zeroing before prefill reclaims the storage.
        int32_t rc = release_borrowed_arena(eng) ? KIMI_BATCH_OK : KIMI_BATCH_ERR_CUDA;
        unwind.armed = false;
        if (eng->has_ctrl) rc = eng->sync_ctrl_status(rc);
        return rc == KIMI_BATCH_OK ? run_c1_decode(eng, sid, out) : abort_step(*eng, rc);
    }
#if KIMI_SPEC_STEP_LOG > 0
    const uint32_t rows = eng->copy_rows(sid, SCHED_MAX_BATCH_ROWS);
    const auto t0 = std::chrono::steady_clock::now();
#endif
    int32_t rc = eng->exec_batched_forward_v8(&sid, 1, res);
    unwind.armed = false;
    // An asynchronous commit failure must never surface as accepted tokens.
    if (!release_borrowed_arena(eng) && (rc == KIMI_BATCH_OK || rc == KIMI_BATCH_ERR_ADMISSION))
        rc = KIMI_BATCH_ERR_CUDA;
    if (rc != KIMI_BATCH_OK) res->num_tokens = 0;
#if KIMI_SPEC_STEP_LOG > 0
    if (eng->cfg.rank == 0u) {
        trace_wide_copy(sid, pos, eng->batch_seqs[sid].copy_bet, rows, res->num_tokens,
                        std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count(), "c1");
    }
#endif
    return rc;
}

// One concurrent prefill slice. The candidate the rule chooses (sched/prefill_pick.h) runs; when its reservation is
// refused before any forward (KIMI_BATCH_ERR_ADMISSION, agreed on every rank, nothing changed), the next candidate by
// the same rule is tried in the same step, so the order of attempts is the same on every rank. ADMISSION is returned
// only when every candidate was refused. After a slice ran, the waits and deferrals are charged, refused candidates
// deferred.
int32_t run_prefill_slice(kimi::KimiEngine* eng, const uint32_t* active_seqs, uint32_t n_active,
                          SchedPrefillCand* pf_cands, const uint32_t* pf_orig_idx, uint32_t n_pf,
                          uint32_t n_dec, uint32_t n_short_pf, KimiBatchSeqResult* out_results) {
    uint8_t refused[KIMI_BATCH_MAX_CONCURRENCY] = {};
    int32_t rc = KIMI_BATCH_ERR_ADMISSION;
    for (uint32_t attempt = 0u; attempt < n_pf; attempt++) {
        const uint32_t pick = sched_v7_prefill_pick_runnable(pf_cands, n_pf, SCHED_V7_PREFILL_AGE_SLICES, refused);
        if (pick >= n_pf) break;
        rc = run_reservation(eng, [&] {
            return exec_batch_conc_pf_v7_chunk(eng, active_seqs, n_active, pf_orig_idx[pick], n_dec, n_short_pf, out_results);
        });
        if (rc == KIMI_BATCH_OK) {
            sched_v7_prefill_charge(pf_cands, n_pf, pick, SCHED_V7_PREFILL_AGE_SLICES, refused);
            for (uint32_t k = 0u; k < n_pf; k++) {
                auto& mk = eng->batch_seqs[pf_cands[k].seq_id];
                mk.pf_waited   = pf_cands[k].waited;
                mk.pf_deferred = pf_cands[k].deferred;
            }
            return rc;
        }
        if (rc != KIMI_BATCH_ERR_ADMISSION) return rc;
        refused[pick] = 1u;
    }
    return rc;
}

#if defined(KIMI_HAS_PREFILL_V7) && KIMI_PACKED_PREFILL
struct PackedBatchMember {
    kimi_prefill_v7::PrefillV7RunArgs args{};
    CtxV6LayerPool pools[KIMI_NUM_MLA_LAYERS]{};
    float* recurrent[KIMI_NUM_KDA_LAYERS]{};
    __nv_bfloat16* conv[KIMI_NUM_KDA_LAYERS]{};
    uint32_t root = SCHED_INVALID_SLOT;
    uint32_t page = SCHED_INVALID_SLOT;
    uint32_t token = 0u;

    kimi::ShardedMlaV7Ctx ctx{};
    kimi_prefill_v7::ShardedBulkKvArgs bulk{};
    uint32_t rows{}, start{};

    int32_t bind(kimi::KimiEngine& e, unsigned index, uint32_t sid) {
        SchedSeqInfo info{};
        uint32_t np = 0u;
        auto& map = e.packed_maps[index];
        const auto& m = e.batch_seqs[sid];
        const uint32_t end = uint32_t(m.prompt_tokens.size());
        start = m.prefill_pos;
        rows = end - start;
        if (sched_v7_seq_info(e.sched, sid, &info) != SCHED_OK || info.state != SCHED_SEQ_PREFILL ||
            info.committed_pos != start || info.prefill_done != start || info.prompt_len != end ||
            info.num_kv_pages != (end + SCHED_PAGE_TOKENS - 1u) / SCHED_PAGE_TOKENS ||
            info.kda_root_slot == SCHED_INVALID_SLOT || info.num_kv_pages > map.max_pages ||
            sched_v7_get_seq_pages_host(e.sched, sid, map.pages, map.max_pages, &np) != SCHED_OK ||
            np != info.num_kv_pages) return KIMI_BATCH_ERR_STATE;
        page = map.pages[np - 1u];  // global id of the private, as yet unwritten tail
        if (page == SCHED_INVALID_SLOT) return KIMI_BATCH_ERR_STATE;
        if (!start && !(page & SCHED_PAGE_REPL_BIT)) return KIMI_BATCH_ERR_ADMISSION;
        const uint32_t local = sched_page_local_index(page, e.cfg.world_size);
        if (local >= sched_v7_get_gpu_kv_pages_allocated(e.sched)) return KIMI_BATCH_ERR_STATE;
        auto* mla = sched_v7_get_mla_kv_slab(e.sched);
        auto* dsa = sched_v7_get_dsa_kv_slab(e.sched);
        auto* kda = sched_v7_get_kda_state_slab(e.sched);
        auto* hist = sched_v7_get_kda_conv_slab(e.sched);
        if (!mla || !dsa || !kda || !hist || e.ctx_pools.size() > KIMI_NUM_MLA_LAYERS ||
            e.kda_states.size() > KIMI_NUM_KDA_LAYERS) return KIMI_BATCH_ERR_STATE;
        root = info.kda_root_slot;
        if (!e.sched->seqs[sid].pending_spec_kda_slots.empty()) return KIMI_BATCH_ERR_STATE;
        if (start) {
            if (!e.bind_packed_bulk(sid, start, rows, map, index ? e.packed_pf_ws : e.pf_v7_ws, ctx, bulk, args))
                return KIMI_BATCH_ERR_STATE;
        } else {
            for (size_t l = 0; l < e.ctx_pools.size(); ++l) {
                const size_t row = (size_t(local) * e.ctx_pools.size() + l) * SCHED_PAGE_TOKENS;
                pools[l].cfg.world_size = 1u;
                pools[l].cfg.max_context = SCHED_PAGE_TOKENS;
                pools[l].d_mla_pages = mla + row * 576u;
                pools[l].d_dsa_pages = dsa + row * KIMI_IDX_DIM;
            }
            args.ctx_pools = pools;
        }
        args.layers = e.layers.data();
        args.glp = e.glp.get();
        args.num_layers = e.num_layers;
        args.embed_table = static_cast<const __nv_bfloat16*>(e.embed_buf.ptr);
        args.w_lm_head = e.w_lm_head;
        args.s_lm_head = e.s_lm_head;
        args.final_norm = e.final_norm;
        args.out_res_norm = e.out_res_norm;
        args.out_res_proj = e.out_res_proj;
        args.vocab_offset = e.vocab_offset;
        args.vocab_count = e.vocab_count;
        args.logits_local = e.logits_local;  // head scratch on main; each workspace owns its token readback
        args.comm = e.comm;
        args.comm_mem = &e.comm_mem;
        args.dr_desc = &e.dr_desc;
        args.decode_split_shared = e.opt_decode_split_shared;
        args.stream_main = e.stream_main;
        args.weights_v7_repacked = e.weights_v7_repacked;
        args.opt_kda_inter48 = e.opt_kda_inter48 ? 1 : 0;
        return KIMI_BATCH_OK;
    }
    void bind_root(kimi::KimiEngine& e) {
        auto* kda = sched_v7_get_kda_state_slab(e.sched);
        auto* hist = sched_v7_get_kda_conv_slab(e.sched);
        for (size_t l = 0; l < e.kda_states.size(); ++l) {
            const size_t slot = size_t(root) * e.kda_states.size() + l;
            recurrent[l] = kda + slot * SCHED_KDA_STATE_FLOATS;
            conv[l] = hist + slot * SCHED_KDA_CONV_ELEMS;
        }
        args.kda_states = recurrent;
        args.conv_hist = conv;
    }
};

bool can_pack_prefills(kimi::KimiEngine& e, const uint32_t* ids) {
    if (!e.packed_prefill_enabled() || e.c1_mirror_seq_id != SCHED_INVALID_SEQ) return false;
#if KIMI_VISION
    if (e.vision.lease.owner == ids[0] || e.vision.lease.owner == ids[1]) return false;
#endif
    uint32_t rows[2];
    for (uint32_t i = 0; i < 2; ++i) {
        const auto& m = e.batch_seqs[ids[i]];
        rows[i] = uint32_t(m.prompt_tokens.size()) - m.prefill_pos;
        if (m.in_decode) return false;
        if (kimi_prefill_v7::packed_fresh_member(m.prefill_pos, rows[i], SCHED_PAGE_TOKENS, e.kv_cap,
                                                 m.temp, m.top_logprobs)) continue;
        // Both members must stay on the standalone full-prefix two-stage MLA
        // path, including the original DSA slab and attention weight staging.
        const uint32_t cap = std::min(e.pf_v7_ws.sh_tmp_cap, e.packed_pf_ws.sh_tmp_cap);
        if (!kimi_prefill_v7::packed_cached_member(m.prefill_pos, m.prefix_hit_tokens, rows[i], SCHED_PAGE_TOKENS,
                                                   cap, m.temp, m.top_logprobs)) return false;
        if (e.comm_mem.prefill_peer_bytes < 256u * 1408u || e.pf_v7_ws.sh_tmp_dsa_cap < 4096u ||
            e.packed_pf_ws.sh_tmp_dsa_cap < 4096u) return false;
    }
    return kimi_prefill_v7::packed_pair_fits(rows[0], rows[1], e.pf_v7_ws.cfg.max_chunk_m);
}

// The scheduler is single-threaded through publication. Stage copies in the next free
// slots, leaving the free list and both sequence roots untouched on a declined forward.
int32_t stage_packed_roots(kimi::KimiEngine& e, PackedBatchMember (&s)[2]) {
    const uint32_t src[2] = {s[0].root, s[1].root};
    uint32_t dst[2], clones;
    auto rc = kimi::sched::plan_packed_roots(e.sched->kda_pool, src, dst, clones);
    if (rc != SCHED_OK) return c1_map_sched_err(rc);
    if (!e.sched->admission_fits(0u, clones)) return KIMI_BATCH_ERR_ADMISSION;
    for (unsigned i = 0; i < 2; ++i) {
        if (src[i] != dst[i] &&
            sched_v7_launch_kda_slot_copy(e.sched, dst[i], src[i], e.stream_main) != SCHED_OK)
            return KIMI_BATCH_ERR_CUDA;
        s[i].root = dst[i];
        s[i].bind_root(e);
    }
    return KIMI_BATCH_OK;
}

int32_t publish_packed_roots(kimi::KimiEngine& e, const uint32_t* ids, const PackedBatchMember (&s)[2]) {
    uint32_t changed[2], slots[2], n = 0;
    for (unsigned i = 0; i < 2; ++i) {
        if (e.sched->seqs[ids[i]].kda_root_slot != s[i].root) {
            changed[n] = ids[i];
            slots[n++] = s[i].root;
        }
    }
    if (!n) return KIMI_BATCH_OK;
    bool ok = sched_v7_launch_pointer_swap_commit(e.sched, changed, slots, n, e.stream_main) == SCHED_OK;
    ok = cudaStreamSynchronize(e.stream_main) == cudaSuccess && ok;
    int32_t rc = agree_recoverable_status(&e, ok ? KIMI_BATCH_OK : KIMI_BATCH_ERR_CUDA);
    if (rc != KIMI_BATCH_OK) return rc;
    auto& pool = e.sched->kda_pool;
    for (unsigned i = 0; i < n; ++i) {
        auto& seq = e.sched->seqs[changed[i]];
        // The stream fence covers the source read. The cached reference stays live.
        pool.release_safe(seq.kda_root_slot, e.sched->completed_epoch);
        seq.kda_root_slot = pool.alloc_slot(&seq.kda_root_gen);
    }
    return KIMI_BATCH_OK;
}

int32_t exec_packed_prefills(kimi::KimiEngine& e, const uint32_t* ids, KimiBatchSeqResult* results) {
    PackedBatchMember s[2];
    int32_t rc = e.wait_pending_side_commit(e.stream_main, true) ? KIMI_BATCH_OK : KIMI_BATCH_ERR_CUDA;
    for (unsigned i = 0; i < 2 && rc == KIMI_BATCH_OK; ++i) {
        const auto& m = e.batch_seqs[ids[i]];
        rc = m.all_tokens.size() < m.all_tokens.capacity() ? s[i].bind(e, i, ids[i]) : KIMI_BATCH_ERR_STATE;
    }
    if (rc == KIMI_BATCH_OK && s[0].page == s[1].page) rc = KIMI_BATCH_ERR_STATE;
    if (rc == KIMI_BATCH_OK) rc = stage_packed_roots(e, s);
    if (cudaStreamSynchronize(e.stream_main) != cudaSuccess) rc = KIMI_BATCH_ERR_CUDA;
    rc = agree_recoverable_status(&e, rc);
    if (rc != KIMI_BATCH_OK) return rc;
    auto member = [&](uint32_t i) -> kimi_prefill_v7::PackedPrefillMember {
        const auto& tokens = e.batch_seqs[ids[i]].prompt_tokens;
        return {i ? e.packed_pf_ws : e.pf_v7_ws, s[i].args, tokens.data() + s[i].start, s[i].rows,
                s[i].start, true, &s[i].token};
    };
    bool unsupported = false;
    auto status = kimi_prefill_v7::exec_packed_prefill_pair_v7(member(0), member(1), &unsupported);
    if (unsupported) return KIMI_BATCH_ERR_ADMISSION;
    if (status != KIMI_FAST_OK) {
        // The private roots may already contain partial layers. Fail the mesh
        // before any future step can reuse those roots.
        kimi_comm_v5_inject_error(e.comm, COMM_V5_ERR_STOPPED);
        return status == KIMI_FAST_ERR_RDMA ? KIMI_BATCH_ERR_RDMA : KIMI_BATCH_ERR_CUDA;
    }
    e.touch_c1_work();
    e.invalidate_dspark_prime();
    rc = publish_packed_roots(e, ids, s);
    if (rc != KIMI_BATCH_OK) {
        // A device indirection may have changed before a peer's swap failed.
        kimi_comm_v5_inject_error(e.comm, COMM_V5_ERR_STOPPED);
        kimi_comm_v5_close_ctrl(e.comm);
        return rc;
    }
    // Both page maps cover these non-boundary advances. A partial page
    // neither registers a prefix nor appends scheduler token storage.
    for (unsigned i = 0; i < 2; ++i) {
        if (sched_v7_c1_finalize_step(e.sched, ids[i], nullptr, s[i].rows, 1u, 0u, s[i].root, e.stream_main) != SCHED_OK) {
            kimi_comm_v5_inject_error(e.comm, COMM_V5_ERR_STOPPED);
            return KIMI_BATCH_ERR_STATE;
        }
    }
    for (unsigned i = 0; i < 2; ++i) {
        auto& m = e.batch_seqs[ids[i]];
        e.prefill_chunk_committed(m, s[i].rows);
        m.pf_waited = m.pf_deferred = 0u;
        m.in_decode = true;
        m.next_input_token = s[i].token;
        ++m.generated;
        m.all_tokens.push_back(s[i].token);
        m.last_logprobs.clear();
        if (results) {
            auto& r = results[i];
            r = {};
            r.status = KIMI_BATCH_OK;
            r.seq_id = ids[i];
            r.num_tokens = 1u;
            r.tokens[0] = s[i].token;
            r.kv_pos = m.prefill_pos;
            if (m.prefix_hit_tokens) r.flags |= KIMI_BATCH_RES_PREFIX_HIT;
            if (m.max_tokens && m.generated >= m.max_tokens) r.flags |= KIMI_BATCH_RES_FINISHED;
        }
    }
    e.conc_pf_dec_budget = e.conc_pf_short_rr = 0u;
    return KIMI_BATCH_OK;
}
#endif

#if KIMI_LONE_DECODER_FAST_PATH
// The slice scheduler has already chosen the sequences that may advance. A wide proposal
// sent in CTRL_BATCH_STEP still goes through the batched verifier with its original tail.
static bool use_lone_decoder(kimi::KimiEngine* eng, uint32_t sid, uint32_t count) {
    if (count != 1u || sid >= SCHED_MAX_SEQS || !eng->batch_seqs[sid].active || !eng->graphs_captured) return false;
    const auto& m = eng->batch_seqs[sid];
    const uint32_t remaining = !m.max_tokens ? UINT32_MAX : m.max_tokens - std::min(m.max_tokens, m.generated);
    SchedSeqInfo info{};
    const uint32_t cap = eng->sharded_kv ? eng->max_context_tokens : std::min(eng->kv_cap, eng->max_context_tokens);
    if (sched_v7_seq_info(eng->sched, sid, &info) != SCHED_OK || info.state != SCHED_SEQ_DECODE ||
        !sched_v7_lone_decode_eligible(count, m.in_decode, eng->turbo != nullptr, info.committed_pos, cap,
                                      KIMI_MAX_DECODE_M, remaining, SCHED_PAGE_TOKENS) ||
        (eng->copy_rows(sid, SCHED_MAX_BATCH_ROWS)
#if KIMI_WIDE_COPY_ADAPTIVE
         && !eng->copy_needs_horizon
#endif
        )) return false;
    if (eng->sharded_kv && info.committed_pos + KIMI_MAX_DECODE_M > KIMI_IDX_KEEP) {
        const uint32_t pages = (info.committed_pos + SCHED_PAGE_TOKENS - 1u) >> SCHED_PAGE_SHIFT;
        const uint32_t keys = lone_scratch_keys(pages, eng->cfg.world_size, sched_v7_get_gpu_kv_pages_allocated(eng->sched));
        if (eng->batch_arena.synced_keys < keys || eng->batch_arena.synced_rows < CTX_V6_MAX_TREE_M) return false;
    }
#if KIMI_SPEC_STEP_LOG > 0
    if (eng->wide_results) trace_wide_hold(eng, sid, info.committed_pos, "c1");
#endif
    return true;
}
#endif

static int32_t run_decode_subset(kimi::KimiEngine* eng, const uint32_t* ids, uint32_t count,
                                 KimiBatchSeqResult* results) {
#if KIMI_LONE_DECODER_FAST_PATH
    if (count == 1u) {
        uint8_t local = use_lone_decoder(eng, ids[0], count), agreed = local;
        if (eng->has_ctrl && !kimi_comm_v5_ctrl_allreduce_and_bytes(eng->comm, &local, &agreed, 1))
            return KIMI_BATCH_ERR_RDMA;
        if (agreed) return exec_batch_c1_fast_decode(eng, ids[0], results);
    }
#endif
#if KIMI_SPEC_STEP_LOG > 0
    if (count == 1u && eng->wide_results && eng->cfg.rank == 0u) return exec_batched_traced(eng, ids[0], results);
#endif
    return eng->exec_batched_forward_v8(ids, count, results);
}

static int32_t exec_batch_step_group(uint32_t total_active,
    kimi::KimiEngine* eng,
    const uint32_t* active_seqs, uint32_t n_active,
    KimiBatchSeqResult* out_results)
{
    if (!eng || !eng->sched || !active_seqs || n_active == 0u || n_active > eng->max_concurrency) {
        return KIMI_BATCH_ERR_INVALID_ARG;
    }
#if KIMI_COALESCE_COLD_PREFIX
    const bool ordinary = active_seqs[0] < SCHED_MAX_SEQS && !eng->batch_seqs[active_seqs[0]].cold_producers;
    kimi::sched::begin_slice(ordinary, n_active, eng->conc_pf_dec_budget, eng->conc_pf_short_rr);
#else
    if (n_active < 2u) {
        eng->conc_pf_dec_budget = 0u;
        eng->conc_pf_short_rr   = 0u;
    }
#endif
    // Every step ends a C=1 prefill run unless it is that run's next chunk (KimiEngine::C1PrefillRun).
    const kimi::KimiEngine::C1PrefillRun c1_run = std::exchange(eng->c1_pf_run, kimi::KimiEngine::C1PrefillRun{});
    // C == 1 ultra-fast path (both replicated ctx_pools AND 2M-4M 6-way sharded KV!)
    if (n_active == 1u && total_active == 1u) {
        uint32_t sid = active_seqs[0];
        if (sid >= SCHED_MAX_SEQS || !eng->batch_seqs[sid].active) return KIMI_BATCH_ERR_NOT_FOUND;
        auto& m = eng->batch_seqs[sid];
        const uint32_t c1_cap = eng->sharded_kv ? eng->max_context_tokens : eng->kv_cap;
        if (!m.in_decode && m.prompt_tokens.size() <= c1_cap) {
            m.pf_waited = m.pf_deferred = 0u;  // served alone: no concurrent prefill is waiting on it
            return exec_batch_c1_fast_prefill(eng, sid, c1_run, out_results ? &out_results[0] : nullptr);
        }
        SchedSeqInfo info{};
        if (m.in_decode && sched_v7_seq_info(eng->sched, sid, &info) == SCHED_OK &&
            info.committed_pos + KIMI_MAX_DECODE_M < c1_cap) {
            if (eng->copy_rows(sid, SCHED_MAX_BATCH_ROWS)
#if KIMI_WIDE_COPY_ADAPTIVE
                && !eng->copy_needs_horizon
#endif
            )
                return exec_batch_c1_fast_decode(eng, sid, out_results, info.committed_pos);
#if KIMI_SPEC_STEP_LOG > 0
            trace_wide_hold(eng, sid, info.committed_pos, "c1");
#endif
            return exec_batch_c1_fast_decode(eng, sid, out_results);
        }
    }
    // Time-sliced single-slot prefill_v7 chunking for concurrent C >= 2
    bool concurrent_prefill = n_active >= 2u;
#if KIMI_VISION
    concurrent_prefill |= eng->vision.lease.owner == active_seqs[0] && total_active > 1u;
#endif
    if (concurrent_prefill && eng->sharded_kv &&
        eng->rdma_enabled && eng->comm_mem.loopback_mode == 0u &&
        eng->use_prefill_v7 &&
        eng->graphs_captured && !eng->ctx_pools.empty()) {
        uint8_t seen[SCHED_MAX_SEQS] = {};
        uint32_t dec_seqs[KIMI_BATCH_MAX_CONCURRENCY]       = {};
        uint32_t dec_orig_idx[KIMI_BATCH_MAX_CONCURRENCY]   = {};
        uint32_t short_seqs[KIMI_BATCH_MAX_CONCURRENCY]     = {};
        uint32_t short_orig_idx[KIMI_BATCH_MAX_CONCURRENCY] = {};
        uint32_t short_rem[KIMI_BATCH_MAX_CONCURRENCY]      = {};
        SchedPrefillCand pf_cands[KIMI_BATCH_MAX_CONCURRENCY]   = {};
        uint32_t pf_orig_idx[KIMI_BATCH_MAX_CONCURRENCY]        = {};
        uint32_t n_dec = 0u;
        uint32_t n_short_pf = 0u;
        uint32_t n_pf = 0u;
        for (uint32_t i = 0u; i < n_active; i++) {
            const uint32_t sid = active_seqs[i];
            if (sid >= SCHED_MAX_SEQS || !eng->batch_seqs[sid].active) return KIMI_BATCH_ERR_NOT_FOUND;
            if (seen[sid] != 0u) return KIMI_BATCH_ERR_INVALID_ARG;
            seen[sid] = 1u;
            const auto& m = eng->batch_seqs[sid];
            if (m.in_decode) {
                dec_seqs[n_dec]     = sid;
                dec_orig_idx[n_dec] = i;
                n_dec++;
            } else {
                const uint32_t n_prompt = static_cast<uint32_t>(m.prompt_tokens.size());
                if (m.prefill_pos < n_prompt && n_prompt <= eng->max_context_tokens) {
                    const uint32_t rem = n_prompt - m.prefill_pos;
                    bool slice = rem >= eng->conc_pf_min_rem;
#if KIMI_VISION
                    slice |= eng->vision.lease.owner == sid;  // the short-row decode path cannot inject
#endif
#if KIMI_DSPARK_CTX_WITH_TIP
                    slice |= has_prefill_draft_tip(eng, m);
#endif
                    if (slice) {
                        pf_cands[n_pf]    = SchedPrefillCand{sid, rem, m.pf_waited, m.pf_deferred};
                        pf_orig_idx[n_pf] = i;
                        n_pf++;
                    } else {
                        short_seqs[n_short_pf]     = sid;
                        short_orig_idx[n_short_pf] = i;
                        short_rem[n_short_pf]      = rem;
                        n_short_pf++;
                    }
                }
            }
        }
#if defined(KIMI_HAS_PREFILL_V7) && KIMI_PACKED_PREFILL
        if (n_active == 2u && total_active == 2u && n_pf + n_short_pf == 2u && can_pack_prefills(*eng, active_seqs)) {
            int32_t rc = exec_packed_prefills(*eng, active_seqs, out_results);
            if (rc != KIMI_BATCH_ERR_ADMISSION) return rc;
        }
#endif
#if KIMI_B18_PREFILL
        // Preserve the packed pair and long, warm, image and draft-tip paths.
        const bool short_v7 = total_active == n_active && eng->cfg.world_size == 6u && eng->has_ctrl &&
            sched_v7_b18_candidates(eng->batch_seqs, n_active, n_dec, n_pf, n_short_pf,
                                    short_seqs, short_rem, pf_cands);
        if (short_v7) {
            for (uint32_t i = 0; i < n_short_pf; ++i) pf_orig_idx[i] = short_orig_idx[i];
            n_pf = n_short_pf;
            n_short_pf = 0u;
        }
#endif
        // The prefill slice goes to the shortest remaining prompt unless one is overdue (sched/prefill_pick.h): a
        // pure function of per-sequence state that is identical on every rank, whatever order active_seqs lists.
        const bool any_long_pf = n_pf > 0u;
        // Build burst subset: all decoding peers plus round-robin short-prompt / short-tail peers
        // (capped to <= 16 estimated rows when decoding peers are present, always including
        // at least 1 short peer in round-robin order so short prompts never starve regardless of
        // active_seqs ordering!).
        uint32_t burst_seqs[KIMI_BATCH_MAX_CONCURRENCY]     = {};
        uint32_t burst_orig_idx[KIMI_BATCH_MAX_CONCURRENCY] = {};
        uint32_t n_burst = 0u;
        bool admitted_short = false;
        for (uint32_t j = 0u; j < n_dec; j++) {
            burst_seqs[n_burst]     = dec_seqs[j];
            burst_orig_idx[n_burst] = dec_orig_idx[j];
            n_burst++;
        }
        if (n_short_pf > 0u) {
            uint32_t est_rows = n_dec;
            const uint32_t row_cap = (n_dec > 0u) ? KIMI_MAX_DECODE_M : SCHED_MAX_BATCH_ROWS;
            const uint32_t rr_start = eng->conc_pf_short_rr % n_short_pf;
            for (uint32_t k = 0u; k < n_short_pf && n_burst < KIMI_BATCH_MAX_CONCURRENCY; k++) {
                const uint32_t idx = (rr_start + k) % n_short_pf;
                const uint32_t add_r = std::min<uint32_t>(short_rem[idx], KIMI_MAX_DECODE_M);
                if (k > 0u && est_rows + add_r > row_cap) break;
                burst_seqs[n_burst]     = short_seqs[idx];
                burst_orig_idx[n_burst] = short_orig_idx[idx];
                n_burst++;
                est_rows += add_r;
                admitted_short = true;
            }
        }
        if (!any_long_pf) {
            eng->conc_pf_dec_budget = 0u;
            eng->conc_pf_short_rr   = 0u;
        }
        auto burst = [&]() -> int32_t {
            KimiBatchSeqResult burst_res[KIMI_BATCH_MAX_CONCURRENCY];
            const int32_t rc = run_reservation(eng, [&] {
                return run_decode_subset(eng, burst_seqs, n_burst, burst_res);
            });
            if (admitted_short && (rc == KIMI_BATCH_OK || rc == KIMI_BATCH_ERR_ADMISSION)) {
                eng->conc_pf_short_rr++;
            }
            if (rc != KIMI_BATCH_OK) return rc;
            if (eng->conc_pf_dec_budget) --eng->conc_pf_dec_budget;
            uint8_t stepped[KIMI_BATCH_MAX_CONCURRENCY] = {};
            for (uint32_t j = 0u; j < n_burst; j++) stepped[burst_orig_idx[j]] = 1u;
            for (uint32_t i = 0u; i < n_active; i++) {
                if (!stepped[i]) {
                    eng->batch_seqs[active_seqs[i]].last_logprobs.clear();
                }
            }
            if (out_results) {
                for (uint32_t i = 0u; i < n_active; i++) {
                    if (stepped[i]) continue;
                    auto& res = out_results[i];
                    std::memset(&res, 0, sizeof(res));
                    const uint32_t sid = active_seqs[i];
                    const auto& mi = eng->batch_seqs[sid];
                    res.seq_id     = sid;
                    res.num_tokens = 0u;
                    res.kv_pos     = mi.committed_pos();
                    res.status     = KIMI_BATCH_OK;
                    res.flags      = KIMI_BATCH_RES_PREFILLING;
                }
                for (uint32_t j = 0u; j < n_burst; j++) {
                    out_results[burst_orig_idx[j]] = burst_res[j];
                }
            }
            return KIMI_BATCH_OK;
        };
#if KIMI_B18_PREFILL
        if (short_v7) {
            const int32_t rc = sched_v7_b18_run(eng->conc_pf_dec_budget, n_burst, [&] {
                return run_prefill_slice(eng, active_seqs, n_active, pf_cands, pf_orig_idx,
                                         n_pf, n_dec, 0u, out_results);
            }, burst);
            // Only a unanimous pre-forward refusal may retry the original mixed
            // plan below. Never retry a forward, a hard error or a committed step.
            if (rc != KIMI_BATCH_ERR_ADMISSION) return rc;
        } else
#endif
        if (any_long_pf) return sched_v7_run_slices(eng->conc_pf_dec_budget, n_burst, [&] {
            return run_prefill_slice(eng, active_seqs, n_active, pf_cands, pf_orig_idx, n_pf, n_dec, n_short_pf,
                                     out_results);
        }, burst);
    }
#if KIMI_VISION
    // The generic mixed-row forward cannot overwrite embeddings. Take one replicated
    // prefill slice on configurations without the concurrent sharded path above.
    for (uint32_t i = 0; eng->vision.lease.owner != UINT32_MAX && i < n_active; ++i) {
        if (active_seqs[i] != eng->vision.lease.owner) continue;
        for (uint32_t j = 0; j < n_active; ++j) {
            if (j == i) continue;
            const auto sid = active_seqs[j];
            eng->batch_seqs[sid].last_logprobs.clear();
            if (out_results) idle_prefill_peer(eng, sid, out_results[j]);
        }
        return exec_batch_c1_fast_prefill(eng, active_seqs[i], c1_run, out_results ? out_results + i : nullptr);
    }
#endif
    // True heterogeneous C=1..16 continuous batching + 1M-3M 6-way sharded BF16 KV path!
    KimiBatchSeqResult local_res[KIMI_BATCH_MAX_CONCURRENCY];
    KimiBatchSeqResult* dst = out_results ? out_results : local_res;
    return run_decode_subset(eng, active_seqs, n_active, dst);
}

// A follower released by a decoding producer gets the same passes as a serial request.
// Time-slice it with the original batch; each successful call commits only one group.
int32_t exec_batch_step_local(kimi::KimiEngine* eng, const uint32_t* ids, uint32_t count, KimiBatchSeqResult* out) {
    if (!eng || !eng->sched || !ids || !count || count > eng->max_concurrency) return KIMI_BATCH_ERR_INVALID_ARG;
    auto run_group = [&](uint32_t resident, const uint32_t* subset, uint32_t n, KimiBatchSeqResult* results) {
        return run_reservation(eng, [&] { return exec_batch_step_group(resident, eng, subset, n, results); });
    };
#if KIMI_COALESCE_COLD_PREFIX
    uint32_t ordinary = 0, followers = 0;
    for (const auto& m : eng->batch_seqs) {
        if (!m.active) continue;
        if (m.cold_producers) ++followers;
        else ++ordinary;
    }
    if (!followers) return run_group(ordinary, ids, count, out);

    constexpr uint32_t group_count = SCHED_MAX_SEQS + 1u;
    uint32_t groups[KIMI_BATCH_MAX_CONCURRENCY];
    for (uint32_t i = 0; i < count; ++i) {
        if (ids[i] >= SCHED_MAX_SEQS || !eng->batch_seqs[ids[i]].active) return KIMI_BATCH_ERR_NOT_FOUND;
        groups[i] = eng->batch_seqs[ids[i]].cold_producers ? ids[i] : SCHED_MAX_SEQS;
    }
    for (uint32_t offset = 0; offset < group_count; ++offset) {
        const uint32_t group = (eng->cold_slice_cursor + offset) % group_count;
        uint32_t subset[KIMI_BATCH_MAX_CONCURRENCY], n = 0;
        for (uint32_t i = 0; i < count; ++i)
            if (groups[i] == group) subset[n++] = ids[i];
        if (!n) continue;
        KimiBatchSeqResult results[KIMI_BATCH_MAX_CONCURRENCY]{};
        const uint32_t resident = group == SCHED_MAX_SEQS ? ordinary : 1u;
        const int32_t rc = run_group(resident, subset, n, out ? results : nullptr);
        if (rc == KIMI_BATCH_ERR_ADMISSION) continue;
        if (rc != KIMI_BATCH_OK) return rc;
        eng->cold_slice_cursor = (group + 1u) % group_count;
        for (uint32_t i = 0, j = 0; i < count; ++i) {
            if (groups[i] == group) {
                if (out) out[i] = results[j++];
                continue;
            }
            auto& m = eng->batch_seqs[ids[i]];
            m.last_logprobs.clear();
            if (out) {
                out[i] = {};
                out[i].seq_id = ids[i];
                out[i].kv_pos = m.committed_pos();
                if (!m.in_decode) out[i].flags = KIMI_BATCH_RES_PREFILLING;
                if (m.prefix_hit_tokens) out[i].flags |= KIMI_BATCH_RES_PREFIX_HIT;
            }
        }
        return KIMI_BATCH_OK;
    }
    return KIMI_BATCH_ERR_ADMISSION;
#else
    uint32_t resident = 0;
    for (const auto& m : eng->batch_seqs) resident += m.active;
    return run_group(resident, ids, count, out);
#endif
}

// Releases a sequence on this rank. The scheduler releases first (it cannot fail for want of an epoch event: it
// falls back to a stream synchronize, see sched_v7_seq_release) and either retires everything or nothing; the engine
// forgets the sequence only after that. The caller votes the result on every rank (CTRL_BATCH_RELEASE is followed
// by one sync_ctrl_status exchange): any non-OK result is fatal for the cluster, so no rank serves on with
// ownership state the others do not share.
int32_t exec_batch_release_local(kimi::KimiEngine* eng, uint32_t seq_id) {
    if (!eng || !eng->sched) return KIMI_BATCH_ERR_STATE;
#if KIMI_TURBO_CONTROL_VETO
    eng->report_control_veto("release");
#endif
#if KIMI_TURBO_DECODE_DYNK
    eng->report_dynk_steps("release");
#endif
#if KIMI_TURBO_DECODE_DYNK && KIMI_TURBO_DECODE_DYNK_STATS
    eng->decode_dynk_report("release");
#endif
#if KIMI_L2_PF_WIDE && KIMI_L2_PF_WIDE_CHECK
    if (!eng->l2_check_report(true)) return KIMI_BATCH_ERR_CUDA;
#endif
#if KIMI_W6A8_REG80 && KIMI_W6A8_REG80_CHECK
    if (!eng->w6_check_report(true)) return KIMI_BATCH_ERR_CUDA;
#endif
#if KIMI_MOE_DOWN_PIPELINED_CHECK
    if (!eng->report_pipeline(true))
        return KIMI_BATCH_ERR_CUDA;
#endif
#if KIMI_DSPARK_SHORTLIST_MERGE_CHECK
    const auto check_rc = eng->shortlist_check_report(true);
    if (check_rc != KIMI_FAST_OK) return check_rc;
#endif
#if KIMI_MLA_LOCAL_MIRROR_CHECK
    if (eng->mirror_report(true) != KIMI_FAST_OK) return KIMI_BATCH_ERR_CUDA;
#endif
#if KIMI_REMOTE_KV_CACHE || KIMI_MLA_LOCAL_MIRROR
#if KIMI_MLA_LOCAL_MIRROR
    if (eng->batch_arena.mirror_state.release_sequence(seq_id)) {
#if KIMI_MLA_MIRROR_COMPACT
        eng->release_mirror_hi();
#endif
    }
#endif
    eng->c1_pass_state.release(seq_id);  // its pages and its id may come back with other rows
#endif
#if KIMI_TM18
    if (eng->turbo && !eng->cfg.rank && eng->batch_seqs[seq_id].prefix_hit_tokens)
        eng->tm18_stats.report(0);
#endif
#if KIMI_C1_SHORT_UNFUSED_CHECK
    if (!eng->short_check_report(true)) return KIMI_BATCH_ERR_CUDA;
#endif
#if defined(KIMI_HAS_PREFILL_V7) && KIMI_PREFILL_DSA_THRESH_CHECK
    if (eng->cfg.rank == 0) eng->pf_v7_ws.report_threshold_check("release");
#endif
#if defined(KIMI_HAS_PREFILL_V7) && KIMI_DSA_GLOBAL_THRESHOLD_CHECK
    if (eng->cfg.rank == 0 && (eng->pf_v7_ws.dsa_threshold_vote & kimi_v7::dsa_check_bit))
        eng->pf_v7_ws.report_dsa_check("release");
#endif
#if KIMI_LONGCTX_CTRL_SLIM_CHECK
    if (eng->ctrl_check_report(true) != KIMI_FAST_OK) return KIMI_BATCH_ERR_CUDA;
#endif
#if defined(KIMI_HAS_PREFILL_V7) && KIMI_DSA_PERSIST_BOUNDS && KIMI_DSA_PERSIST_BOUNDS_CHECK
    if (!eng->report_dsa_bounds(true)) return KIMI_BATCH_ERR_CUDA;
#endif
#if defined(KIMI_HAS_PREFILL_V7) && KIMI_PREFILL_DOWN_OWNER_ROWS_CHECK
    const auto report = eng->pf_replicas.report_down(eng->comm, eng->cfg.rank, true);
    if (report != KIMI_FAST_OK) return report == KIMI_FAST_ERR_RDMA ? KIMI_BATCH_ERR_RDMA : KIMI_BATCH_ERR_CUDA;
#endif
#if defined(KIMI_HAS_PREFILL_V7) && KIMI_PREFILL_SKIP_PLACEHOLDER_ROWS_CHECK
    if (!eng->pf_v7_ws.report_router_check(eng->cfg.rank, true)) return KIMI_BATCH_ERR_CUDA;
#endif
#if KIMI_REMOTE_KV_CACHE_CHECK
    if (eng->rkv_check_report("release", true) != KIMI_FAST_OK) return KIMI_BATCH_ERR_CUDA;
#endif
#if KIMI_UNION_BITMAP_CHECK || KIMI_KDA_LINEAR_FAST_CHECK
    if (eng->decode_check_report("release", true) != KIMI_FAST_OK) return KIMI_BATCH_ERR_CUDA;
#endif
#if defined(KIMI_HAS_PREFILL_V7) && KIMI_PREFILL_GROUP_PARALLEL_CHECK
    if (!kimi_v7::moe_v7_group_check_report(eng->cfg.rank, "release", true, eng->stream_main)) {
        return KIMI_BATCH_ERR_CUDA;
    }

#endif
#if defined(KIMI_HAS_PREFILL_V7) && KIMI_PREFILL_DOWN_TWO_PASS && KIMI_PREFILL_DOWN_TWO_PASS_CHECK
    if (!eng->pf_v7_ws.moe_sc.report_down_check(eng->cfg.rank, true)) return KIMI_BATCH_ERR_CUDA;
#endif
#if KIMI_C1_RESIDUAL_FUSED_CHECK
    if (eng->residual_check_report(true) != KIMI_FAST_OK) return KIMI_BATCH_ERR_CUDA;
#endif
    if (seq_id >= SCHED_MAX_SEQS || !eng->batch_seqs[seq_id].active) return KIMI_BATCH_ERR_NOT_FOUND;
#if KIMI_UU_OVERLAP_PROBE
    kimi::uu_overlap_probe_release(eng->cfg.rank, seq_id);
#endif
#if KIMI_DSPARK_CTX_WITH_TIP
    if (eng->draft_tip_owner == seq_id) {
        if (int rc = save_c1_draft_tip(eng)) return rc;
    }
#endif
    // Wait on any pending overlapped side commit BEFORE mutating seq metadata or releasing pages!
    if (!eng->wait_pending_side_commit(eng->stream_main)) {
        if (cudaStreamSynchronize(eng->stream_side) != cudaSuccess) return KIMI_BATCH_ERR_CUDA;
        eng->side_commit_fence = kimi::KimiEngine::SideCommitFence::idle;
    }
    if (cudaStreamSynchronize(eng->stream_main) != cudaSuccess) return KIMI_BATCH_ERR_CUDA;
#if defined(KIMI_HAS_PREFILL_V7) && KIMI_PREFILL_KDA_L2_CHECK
    if (eng->pf_v7_ws.initialized && !eng->pf_v7_ws.kda_check.report("release"))
        return KIMI_BATCH_ERR_CUDA;
#endif
#if KIMI_REMOTE_KV_CACHE
    // No layer state outlives a release, whichever sequence built it: its pages may come back with other rows, and a
    // header that is never reused cannot meet its epoch again. Stream-ordered before any later pass.
    const auto& rkv_arena = eng->batch_arena.rkv;
    if (rkv_arena.layers > 0u &&
        cudaMemsetAsync(rkv_arena.hdr, 0, rkv_arena.layers * sizeof(kimi::rkv::LayerHdr), eng->stream_main) !=
            cudaSuccess) {
        return KIMI_BATCH_ERR_CUDA;
    }
#endif
#if KIMI_PARTIAL_TIP_CACHE
    const bool mirrored = eng->c1_mirror_seq_id == seq_id;
    const auto& meta = eng->batch_seqs[seq_id];
    const bool current = mirrored ? meta.tip_mirror_gen == eng->c1_work_gen : meta.tip_root_current;
    bool save_tip = meta.in_decode && current && sched_v7_seq_can_cache_tip(eng->sched, seq_id);
    if (save_tip && mirrored) {
        const int32_t rc = eng->flush_c1_mirror_to_sched(eng->stream_main);
        if (rc == KIMI_BATCH_ERR_ADMISSION) save_tip = false;
        else if (rc != KIMI_BATCH_OK) return rc;
    }
    SchedStatus st = save_tip ? sched_v7_seq_release_with_tip(eng->sched, seq_id, eng->stream_main)
                              : sched_v7_seq_release(eng->sched, seq_id, eng->stream_main);
#else
    SchedStatus st = sched_v7_seq_release(eng->sched, seq_id, eng->stream_main);
#endif
    if (st != SCHED_OK) return int32_t(st);
#if KIMI_WIDE_COPY_ADAPTIVE
    if (!eng->cfg.rank) eng->batch_seqs[seq_id].wide_stats.report("release", seq_id, KIMI_WIDE_COPY_FIXED_CAP);
#endif
    if (eng->c1_pf_run.sid == seq_id) eng->c1_pf_run = kimi::KimiEngine::C1PrefillRun{};
    if (eng->c1_mirror_seq_id == seq_id) {
        eng->c1_mirror_seq_id = SCHED_INVALID_SEQ;
    }
    if (eng->c1_prime.primed_for(seq_id)) {
        eng->invalidate_dspark_prime();
    }
    eng->free_dspark_slot(eng->batch_seqs[seq_id].dspark_slot);
    eng->batch_seqs[seq_id].dspark_pending_n = 0u;
    if (eng->c1_sam_sid == seq_id) eng->c1_sam_sid = SCHED_INVALID_SEQ;
    eng->seq_sams.detach(seq_id);
#if KIMI_COALESCE_COLD_PREFIX
    for (auto& m : eng->batch_seqs) m.cold_producers &= ~(uint64_t{1} << seq_id);
#endif
#if KIMI_VISION
    if (eng->batch_seqs[seq_id].cache_images)
        eng->vision.finish_batch_image(seq_id);
    else
        eng->vision.lease.release(seq_id);
#endif
    eng->batch_seqs[seq_id].cache_images.reset();
    eng->charge_sequence_buffers();
    eng->batch_seqs[seq_id].active = false;
    eng->batch_seqs[seq_id].top_logprobs = 0u;
    eng->batch_seqs[seq_id].last_logprobs.clear();
    eng->batch_seqs[seq_id].prompt_tokens.clear();
    eng->batch_seqs[seq_id].all_tokens.clear();
    if (cudaStreamSynchronize(eng->stream_main) != cudaSuccess) return KIMI_BATCH_ERR_CUDA;
    sched_v7_reclaim_retired_slots(eng->sched, sched_v7_current_epoch(eng->sched));
    return (sched_v7_fault_status(eng->sched) == SCHED_OK) ? KIMI_BATCH_OK : KIMI_BATCH_ERR_CUDA;
}

// Rank 0, after a release: the scheduler's replicated head-page counters (lockstep state, equal on every rank) when
// they changed. A new shortage-sharded head page is always logged; otherwise the first 16 changes, then every 64th.
void log_repl_head_pages(kimi::KimiEngine* eng) {
    uint64_t evictions = 0u, sharded = 0u, long_prompt = 0u;
    sched_v7_get_repl_head_stats(eng->sched, &evictions, &sharded, &long_prompt);
    if (evictions == eng->repl_logged_evictions && sharded == eng->repl_logged_fallbacks &&
        long_prompt == eng->repl_logged_long) {
        return;
    }
    const bool new_sharded = sharded != eng->repl_logged_fallbacks;
    eng->repl_logged_evictions = evictions;
    eng->repl_logged_fallbacks = sharded;
    eng->repl_logged_long      = long_prompt;
    const uint64_t n = ++eng->repl_log_changes;
    if (!new_sharded && n > 16u && n % 64u != 0u) return;
    std::fprintf(stderr, "[kimi_fast r0] replicated head pages: cache evictions=%llu sharded head pages=%llu "
                 "long-prompt head pages=%llu\n",
                 (unsigned long long)evictions, (unsigned long long)sharded, (unsigned long long)long_prompt);
}

}  // namespace

#if defined(KIMI_HAS_PREFILL_V7) && KIMI_PREFILL_SUPERCHUNK_CHECK
// The TP6 parity fixture drives the same C=1 handlers on all six ranks and inspects
// the published pages before releasing the sequence. Each arm starts from a cold cache.
bool kimi_test_superchunk_prompt(kimi::KimiEngine* eng, const uint32_t* tokens, uint32_t n,
                                 uint32_t start, uint32_t rows, bool wide,
                                 bool (*inspect)(void*, kimi::KimiEngine*, uint32_t), void* user) {
    uint32_t sid = SCHED_INVALID_SEQ, hit = 0;
    auto agree = [&](bool ok) {
        const uint8_t in = ok;
        uint8_t out = 0;
        return kimi_comm_v5_ctrl_allreduce_and_bytes(eng->comm, &in, &out, 1) && out != 0;
    };
    eng->pf_super_enabled = false;
    if (!agree(exec_batch_acquire_local(eng, tokens, n, 42, 0.f, 1.f, 2, &sid, &hit) == KIMI_BATCH_OK && !hit))
        return false;
    uint32_t pos = 0;
    while (pos < start + rows) {
        eng->pf_super_enabled = wide && pos == start;
        KimiBatchSeqResult result{};
        if (!agree(exec_batch_step_local(eng, &sid, 1u, &result) == KIMI_BATCH_OK)) return false;
        const uint32_t next = eng->batch_seqs[sid].prefill_pos;
        if (!agree(next > pos && (pos < start ? next <= start : next - pos == (wide ? rows : 4096u))))
            return false;
        pos = next;
    }
    const bool ok = inspect(user, eng, sid);
    if (exec_batch_release_local(eng, sid) != KIMI_BATCH_OK) return false;
    sched_v7_prefix_cache_evict_lru(eng->sched, UINT64_MAX);
    return ok && sched_v7_prefix_cache_num_blocks(eng->sched) == 0;
}
#endif

static int32_t acquire_exception_status(KimiFastHandle* h, int32_t local_rc);

// A single-stream call that throws on rank 0 after its command was broadcast leaves the followers in a different
// state: stop the mesh and close the control channel so they leave their loop instead of waiting idle.
static KimiFastStatus single_stream_exception_status(KimiFastHandle* h, KimiFastStatus local_rc) {
    return KimiFastStatus(acquire_exception_status(h, int32_t(local_rc)));
}

#if KIMI_WIDE_COPY_ADAPTIVE
KimiFastStatus kimi_fast_wide_copy_histogram(KimiFastHandle* h, uint64_t out[10]) {
    if (!h || !h->eng || !out) return KIMI_FAST_ERR_INVALID_ARG;
    const auto& stats = h->eng->wide_stats;
    static_assert(kimi::spec_boost::wide_levels_n == 5);
    std::copy_n(stats.bets, 5, out);
    std::copy_n(stats.kept, 5, out + 5);
    return KIMI_FAST_OK;
}
#endif

#if KIMI_TURBO_DECODE_DYNK
KimiFastStatus kimi_fast_decode_dynk_histogram(KimiFastHandle* h, uint64_t out[6]) {
    if (!h || !h->eng || !out) return KIMI_FAST_ERR_INVALID_ARG;
    static_assert(kimi::decode_dynk::kLevels == 6);
    std::copy_n(h->eng->dynk_steps, 6, out);
    return KIMI_FAST_OK;
}
#endif

KimiFastStatus kimi_fast_step_verify(KimiFastHandle* h, const KimiStepState* host_state,
                                     uint32_t* out_accepted_tokens, uint32_t* out_num_accepted) {
    try {
    if (!h || !h->eng) return KIMI_FAST_ERR_INVALID_ARG;
    auto* eng = h->eng;
    if (eng->profile) eng->profile->start_wall();
    if (!host_state || !validate_tree_topology(*host_state)) return KIMI_FAST_ERR_INVALID_ARG;
    // exec_verify_local rejects a verified row at or past the context capacity; followers treat that as fatal, so
    // reject before broadcasting. The caller's positions are verified only when the step does not draft.
    uint32_t accept_cap = 0u;
#if KIMI_TURBO_CONTROL_VETO
    accept_cap = single_verify_cap(eng, *host_state);
    if (accept_cap && host_state->active_rows > accept_cap) return KIMI_FAST_ERR_INVALID_ARG;
#endif
    const uint32_t ss_spec_cap = kimi::spec_boost::spec_horizon_row_cap(
        eng->dspark_budget_B(), host_state->kv_len, eng->kv_cap, KIMI_IDX_KEEP, accept_cap);
    for (uint32_t i = 0u; i < host_state->active_rows && !verify_drafts(eng, host_state, true, ss_spec_cap); i++) {
        if (eng->graphs_captured && host_state->positions[i] >= eng->kv_cap) return KIMI_FAST_ERR_INVALID_ARG;
    }
    auto t0 = eng->timing_on ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    if (eng->cfg.rank == 0 && eng->has_ctrl) {
        CtrlCmd cmd{CTRL_VERIFY, host_state->seq_id, host_state->active_rows, host_state->kv_len};
        uint8_t frame[sizeof(CtrlCmd) + sizeof(KimiStepState)];
        std::memcpy(frame, &cmd, sizeof(CtrlCmd));
        std::memcpy(frame + sizeof(CtrlCmd), host_state, sizeof(KimiStepState));
        if (kimi_comm_v5_bcast_ctrl(eng->comm, frame, sizeof(frame)) == 0) {
            return KIMI_FAST_ERR_RDMA;
        }
    }
    auto t1 = eng->timing_on ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    double draft_ms = 0.0;
    KimiFastStatus rc = run_verify_ares_checked<true>(eng, [&] { return exec_verify_local(
        eng, host_state, out_accepted_tokens, out_num_accepted, &draft_ms,
        nullptr, nullptr, true, false, nullptr, 0u, nullptr, eng->single_top_logprobs); }, true);
#if KIMI_W6A8_REG80 && KIMI_W6A8_REG80_CHECK
    if (rc == KIMI_FAST_OK && !eng->w6_check_report(false))
        return single_stream_exception_status(h, KIMI_FAST_ERR_CUDA);
#endif
    if (eng->timing_on && eng->cfg.rank == 0 && rc == KIMI_FAST_OK) {
        auto t2 = std::chrono::steady_clock::now();
        float gpu_ms = 0.0f;
        if (eng->graphs_captured && out_accepted_tokens) cudaEventElapsedTime(&gpu_ms, eng->ev_t0, eng->ev_t1);
        eng->sum_ctrl_ms  += std::chrono::duration<double, std::milli>(t1 - t0).count();
        eng->sum_draft_ms += draft_ms;
        eng->sum_wall_ms  += std::chrono::duration<double, std::milli>(t2 - t1).count();
        eng->sum_gpu_ms   += double(gpu_ms);
        eng->sum_tokens   += (out_num_accepted ? uint64_t(*out_num_accepted) : 1ull);
        eng->timing_steps++;
        if (eng->timing_steps % 10u == 0u) {
            double n = double(eng->timing_steps);
            double tot = (eng->sum_ctrl_ms + eng->sum_wall_ms + eng->sum_commit_ms) / n;
            double avg_toks = double(eng->sum_tokens) / n;
            std::fprintf(stderr, "[kimi_fast v7 @%u steps] draft=%.2f ms | verify_gpu=%.2f ms | wall=%.2f ms | avg_toks=%.2f | eff=%.1f tok/s\n",
                         eng->timing_steps, eng->sum_draft_ms / n, eng->sum_gpu_ms / n, tot,
                         avg_toks, (avg_toks * 1000.0) / tot);
        }
    }
    if (rc == KIMI_FAST_OK && eng->profile && !eng->profile->report(eng->stream_main, eng->stream_side)) {
        if (out_num_accepted) *out_num_accepted = 0;
        return single_stream_exception_status(h, KIMI_FAST_ERR_CUDA);
    }
    return rc;
    } catch (const std::bad_alloc&) {
        std::fprintf(stderr, "[kimi_fast] C++ std::bad_alloc in kimi_fast_step_verify\n");
        return single_stream_exception_status(h, KIMI_FAST_ERR_OOM);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[kimi_fast] C++ exception in kimi_fast_step_verify: %s\n", e.what());
        return single_stream_exception_status(h, KIMI_FAST_ERR_CUDA);
    } catch (...) {
        std::fprintf(stderr, "[kimi_fast] Unknown C++ exception in kimi_fast_step_verify\n");
        return single_stream_exception_status(h, KIMI_FAST_ERR_CUDA);
    }
}

// Dedicated collector. Use a fresh single-stream prefill, bypassing both
// scheduler caches. All ranks vote before compute and before any data leaves.
static KimiFastStatus collect_last(kimi::KimiEngine* e, const uint32_t* tokens, uint32_t n, uint16_t* out) {
    constexpr size_t bytes = size_t(KIMI_NUM_LAYERS) * KIMI_HIDDEN * sizeof(uint16_t);
    static_assert(KIMI_TP_RANKS <= 8);
    kimi_glp::Capture capture{};
    capture.rank = e->cfg.rank;
    struct Scope {
        kimi::KimiEngine* eng;
        kimi_glp::Capture& state;
        ~Scope() {
            eng->glp_capture = nullptr;
            if (state.last) cudaFree(state.last);
        }
    } scope{e, capture};
    std::unique_ptr<uint8_t[]> local(new (std::nothrow) uint8_t[bytes + KIMI_NUM_LAYERS]);
    std::unique_ptr<uint8_t[]> global(new (std::nothrow) uint8_t[bytes + KIMI_NUM_LAYERS]);
    const bool ready = e->glp_collector && !e->glp && !e->turbo && e->graphs_captured &&
        e->num_layers == KIMI_NUM_LAYERS && n > 8 && n <= e->kv_cap &&
#ifdef KIMI_HAS_PREFILL_V7
        e->use_prefill_v7 &&
#else
        false &&
#endif
        !(e->rdma_enabled && e->comm_mem.loopback_mode) && local && global &&
        cudaMalloc(&capture.last, bytes) == cudaSuccess;
    if (e->sync_ctrl_status(ready ? 0 : -1)) return KIMI_FAST_ERR_INVALID_ARG;
    e->glp_capture = &capture;
    e->c1_sam_sid = SCHED_INVALID_SEQ;
    auto rc = exec_prefill_local(e, 0, tokens, n, 0, nullptr, 0
#if KIMI_TURBO_PREFILL_DYNK
                                 , n
#endif
                                 );
    if (rc == KIMI_FAST_OK &&
        (cudaMemcpyAsync(local.get(), capture.last, bytes, cudaMemcpyDeviceToHost, e->stream_main) != cudaSuccess ||
         cudaStreamSynchronize(e->stream_main) != cudaSuccess)) rc = KIMI_FAST_ERR_CUDA;
    if (e->sync_ctrl_status(int(rc))) return KIMI_FAST_ERR_CUDA;
    // AND with ff copies the unique owner's payload. Append inverted owner
    // bits so missing or overlapping owners invalidate the entire record.
    for (unsigned l = 0; l < KIMI_NUM_LAYERS; ++l) {
        if (!capture.seen[l]) std::memset(local.get() + size_t(l) * KIMI_HIDDEN * 2, 255, KIMI_HIDDEN * 2);
        local[bytes + l] = capture.seen[l] ? uint8_t(~(1u << capture.rank)) : 255;
    }
    if (e->has_ctrl) {
        if (!kimi_comm_v5_ctrl_allreduce_and_bytes(e->comm, local.get(), global.get(), bytes + KIMI_NUM_LAYERS))
            return KIMI_FAST_ERR_RDMA;
    } else {
        global.swap(local);
    }
    for (unsigned l = 0; l < KIMI_NUM_LAYERS; ++l) {
        unsigned mask = global[bytes + l] ^ 255u;
        if (!mask || (mask & (mask - 1))) return KIMI_FAST_ERR_CUDA;
    }
    if (out) std::memcpy(out, global.get(), bytes);
    return KIMI_FAST_OK;
}

KimiFastStatus kimi_fast_capture_last(KimiFastHandle* h, const uint32_t* tokens, uint32_t n,
                                       uint16_t* out, uint64_t elements) {
    if (!h || !h->eng || !h->eng->glp_collector || h->eng->cfg.rank ||
        !tokens || n <= 8 || n > kFollowerPrefillMaxTokens || n > h->eng->kv_cap ||
        !out || elements != uint64_t(KIMI_NUM_LAYERS) * KIMI_HIDDEN) return KIMI_FAST_ERR_INVALID_ARG;
    for (uint32_t i = 0; i < n; ++i) if (tokens[i] >= KIMI_VOCAB) return KIMI_FAST_ERR_INVALID_ARG;
    auto* e = h->eng;
    try {
        CtrlCmd cmd{CTRL_GLP_CAPTURE, 0, n, 0};
        if (e->has_ctrl && (!kimi_comm_v5_bcast_ctrl(e->comm, &cmd, sizeof(cmd)) ||
                            !kimi_comm_v5_bcast_ctrl(e->comm, tokens, size_t(n) * sizeof(*tokens))))
            return KIMI_FAST_ERR_RDMA;
        return collect_last(e, tokens, n, out);
    } catch (...) {
        return single_stream_exception_status(h, KIMI_FAST_ERR_CUDA);
    }
}

KimiFastStatus kimi_fast_prefill_chunk(KimiFastHandle* h, uint32_t seq_id, const uint32_t* tokens,
                                       uint32_t num_tokens, uint32_t start_pos,
                                       uint32_t* out_next_token) {
#if KIMI_TURBO_PREFILL_DYNK
    return kimi_fast_prefill_chunk_remaining(h, seq_id, tokens, num_tokens, start_pos, num_tokens, out_next_token);
}

KimiFastStatus kimi_fast_prefill_chunk_remaining(KimiFastHandle* h, uint32_t seq_id, const uint32_t* tokens,
                                                uint32_t num_tokens, uint32_t start_pos, uint32_t prompt_remaining,
                                                uint32_t* out_next_token) {
    if (prompt_remaining < num_tokens || uint64_t(start_pos) + prompt_remaining > UINT32_MAX)
        return KIMI_FAST_ERR_INVALID_ARG;
#endif
    try {
    if (!h || !h->eng || !tokens || num_tokens == 0) return KIMI_FAST_ERR_INVALID_ARG;
    auto* eng = h->eng;
    // Reject what a follower would reject (its CTRL_PREFILL bound, exec_prefill_local's range check) before the
    // broadcast: followers treat a failed chunk as fatal.
    if ((eng->has_ctrl && num_tokens > kFollowerPrefillMaxTokens) ||
        (eng->graphs_captured && uint64_t(start_pos) + uint64_t(num_tokens) > uint64_t(eng->kv_cap))) {
        return KIMI_FAST_ERR_INVALID_ARG;
    }
    if (eng->cfg.rank == 0 && eng->has_ctrl) {
        CtrlCmd cmd{CTRL_PREFILL, seq_id, num_tokens, start_pos};
#if KIMI_TURBO_PREFILL_DYNK
        if (eng->turbo && prompt_remaining != num_tokens) cmd.op = CTRL_PREFILL_REMAINING;
#endif
        if (kimi_comm_v5_bcast_ctrl(eng->comm, &cmd, sizeof(cmd)) == 0 ||
#if KIMI_TURBO_PREFILL_DYNK
            (cmd.op == CTRL_PREFILL_REMAINING &&
             !kimi_comm_v5_bcast_ctrl(eng->comm, &prompt_remaining, sizeof(prompt_remaining))) ||
#endif
            kimi_comm_v5_bcast_ctrl(eng->comm, tokens, uint64_t(num_tokens) * sizeof(uint32_t)) == 0) {
            return KIMI_FAST_ERR_RDMA;
        }
    }
    eng->c1_sam_sid = SCHED_INVALID_SEQ;
    return exec_prefill_local(eng, seq_id, tokens, num_tokens, start_pos, out_next_token, eng->single_top_logprobs
#if KIMI_TURBO_PREFILL_DYNK
                              , prompt_remaining
#endif
                              );
    } catch (const std::bad_alloc&) {
        std::fprintf(stderr, "[kimi_fast] C++ std::bad_alloc in kimi_fast_prefill_chunk\n");
        return single_stream_exception_status(h, KIMI_FAST_ERR_OOM);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[kimi_fast] C++ exception in kimi_fast_prefill_chunk: %s\n", e.what());
        return single_stream_exception_status(h, KIMI_FAST_ERR_CUDA);
    } catch (...) {
        std::fprintf(stderr, "[kimi_fast] Unknown C++ exception in kimi_fast_prefill_chunk\n");
        return single_stream_exception_status(h, KIMI_FAST_ERR_CUDA);
    }
}

KimiFastStatus kimi_fast_commit(KimiFastHandle* h, uint32_t seq_id,
                                const uint32_t* accepted_node_indices, uint32_t count) {
    try {
    (void)seq_id;
    if (!h || !h->eng || !accepted_node_indices || count == 0 || count > KIMI_MAX_DECODE_M) {
        return KIMI_FAST_ERR_INVALID_ARG;
    }
    auto* eng = h->eng;
    if (eng->last_verify_inplace) {
        eng->last_verify_inplace = false;
        return KIMI_FAST_OK;
    }
#if KIMI_TURBO_CONTROL_VETO
    if (eng->turbo && count > eng->single_veto.limit) return KIMI_FAST_ERR_INVALID_ARG;
#endif
    if (!validate_commit_args(eng, accepted_node_indices, count, true)) {
        return KIMI_FAST_ERR_INVALID_ARG;
    }
    auto t0 = eng->timing_on ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    if (eng->cfg.rank == 0 && eng->has_ctrl) {
        CtrlCmd cmd{CTRL_COMMIT, seq_id, count, 0u};
        if (kimi_comm_v5_bcast_ctrl(eng->comm, &cmd, sizeof(cmd)) == 0 ||
            kimi_comm_v5_bcast_ctrl(eng->comm, accepted_node_indices, uint64_t(count) * sizeof(uint32_t)) == 0) {
            return KIMI_FAST_ERR_RDMA;
        }
    }
#if KIMI_PARTIAL_TIP_CACHE
    if (yield_batch_mirror(eng) != KIMI_FAST_OK) return KIMI_FAST_ERR_CUDA;
#endif
    KimiFastStatus rc = exec_commit_local(eng, accepted_node_indices, count, true);
#if KIMI_TURBO_CONTROL_VETO
    if (rc == KIMI_FAST_OK && eng->turbo) eng->single_veto.commit(count, eng->veto_stats);
#endif
#if KIMI_TURBO_DECODE_DYNK
    if (rc == KIMI_FAST_OK && eng->turbo && eng->last_verify_tree_filtered)
        eng->commit_dynk(eng->single_dynk, count - 1u);
#endif
    if (eng->timing_on && eng->cfg.rank == 0) {
        auto t1 = std::chrono::steady_clock::now();
        eng->sum_commit_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
    return rc;
    } catch (const std::bad_alloc&) {
        std::fprintf(stderr, "[kimi_fast] C++ std::bad_alloc in kimi_fast_commit\n");
        return single_stream_exception_status(h, KIMI_FAST_ERR_OOM);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[kimi_fast] C++ exception in kimi_fast_commit: %s\n", e.what());
        return single_stream_exception_status(h, KIMI_FAST_ERR_CUDA);
    } catch (...) {
        std::fprintf(stderr, "[kimi_fast] Unknown C++ exception in kimi_fast_commit\n");
        return single_stream_exception_status(h, KIMI_FAST_ERR_CUDA);
    }
}

// A step that returns ADMISSION promises that no forward ran, every sequence is unchanged and the cluster is intact
// (all ranks agreed on it), so callers may retry it. An admission failure after the forward has stopped the
// communicator instead; that step must not look retryable on any rank.
static int32_t step_status_after_fault(kimi::KimiEngine* eng, int32_t rc) {
    if (rc != KIMI_BATCH_OK) {
        if (rc != KIMI_BATCH_ERR_ADMISSION) return abort_step(*eng, rc);
        if (eng->comm && kimi_comm_v5_get_error(eng->comm) != COMM_V5_OK)
            return abort_step(*eng, KIMI_BATCH_ERR_STATE);
    }
#if KIMI_L2_PF_WIDE && KIMI_L2_PF_WIDE_CHECK
    if (!eng->l2_check_report(false, true)) return abort_step(*eng, KIMI_BATCH_ERR_CUDA);
#endif
#if KIMI_MOE_DOWN_PIPELINED_CHECK
    if (!eng->report_pipeline(false, true)) {
        return abort_step(*eng, KIMI_BATCH_ERR_CUDA);
    }
#endif
#if KIMI_DSPARK_SHORTLIST_MERGE_CHECK
    if (rc == KIMI_BATCH_OK) return eng->shortlist_check_report(false);
#endif
    return rc;
}

#if (KIMI_L2_PF_WIDE && KIMI_L2_PF_WIDE_CHECK) || KIMI_MOE_DOWN_PIPELINED_CHECK
static bool report_shutdown_checks(kimi::KimiEngine* eng) {
#if KIMI_L2_PF_WIDE && KIMI_L2_PF_WIDE_CHECK
    if (!eng->l2_check_report(true)) return false;
#endif
#if KIMI_MOE_DOWN_PIPELINED_CHECK
    if (!eng->report_pipeline(true)) return false;
#endif
    return true;
}
#endif

KimiFastStatus kimi_fast_run_follower(KimiFastHandle* h) {
    try {
    if (!h || !h->eng) return KIMI_FAST_ERR_INVALID_ARG;
    auto* eng = h->eng;
    if (eng->cfg.rank == 0 || !eng->has_ctrl) return KIMI_FAST_OK;

    // Sized once for the largest payload a command may carry, so receiving a prompt never allocates. Reserved at
    // startup before the final vote; the reserve here only covers an engine that skipped that vote.
    std::vector<uint32_t>& tok_buf = eng->follower_tok_buf;
    tok_buf.reserve(std::max<uint32_t>(eng->max_context_tokens, kFollowerPrefillMaxTokens));
    while (true) {
        CtrlCmd cmd{};
        // Only the top-level command header waits indefinitely while the cluster is idle;
        // all subsequent payload reads use bounded kimi_comm_v5_recv_ctrl() (30s deadline).
        if (kimi_comm_v5_recv_ctrl_idle(eng->comm, &cmd, sizeof(cmd)) == 0)
            return abort_step(*eng, KIMI_FAST_ERR_RDMA);
        if (cmd.op == CTRL_SHUTDOWN) {
#if (KIMI_L2_PF_WIDE && KIMI_L2_PF_WIDE_CHECK) || KIMI_MOE_DOWN_PIPELINED_CHECK
            if (!report_shutdown_checks(eng)) return KIMI_FAST_ERR_CUDA;
#endif
            break;
        }
#if KIMI_VISION
        if (cmd.op == CTRL_SINGLE_VISION || cmd.op == CTRL_VISION_PLAN) {
            const int rc = kimi::vision::receive_vision(*eng, cmd);
            if (rc && !kimi::vision::projection_needs_release(rc))
                return KIMI_FAST_ERR_RDMA;
            continue;
        }
#endif
        if (cmd.op == CTRL_GLP_CAPTURE) {
            if (!eng->glp_collector || cmd.count <= 8 || cmd.count > kFollowerPrefillMaxTokens)
                return KIMI_FAST_ERR_INVALID_ARG;
            tok_buf.resize(cmd.count);
            if (!kimi_comm_v5_recv_ctrl(eng->comm, tok_buf.data(), size_t(cmd.count) * sizeof(uint32_t)))
                return KIMI_FAST_ERR_RDMA;
            auto rc = collect_last(eng, tok_buf.data(), cmd.count, nullptr);
            if (rc != KIMI_FAST_OK) return rc;
            continue;
        }
        if (cmd.op == CTRL_PREFILL
#if KIMI_TURBO_PREFILL_DYNK
            || cmd.op == CTRL_PREFILL_REMAINING
#endif
        ) {
            if (cmd.count == 0 || cmd.count > kFollowerPrefillMaxTokens) return KIMI_FAST_ERR_INVALID_ARG;
#if KIMI_TURBO_PREFILL_DYNK
            uint32_t prompt_remaining = cmd.count;
            if (cmd.op == CTRL_PREFILL_REMAINING &&
                !kimi_comm_v5_recv_ctrl(eng->comm, &prompt_remaining, sizeof(prompt_remaining))) return KIMI_FAST_ERR_RDMA;
            if (prompt_remaining < cmd.count || uint64_t(cmd.start_pos) + prompt_remaining > UINT32_MAX)
                return KIMI_FAST_ERR_INVALID_ARG;
#endif
            tok_buf.resize(cmd.count);
            if (kimi_comm_v5_recv_ctrl(eng->comm, tok_buf.data(), uint64_t(cmd.count) * sizeof(uint32_t)) == 0) {
                return KIMI_FAST_ERR_RDMA;
            }
            eng->c1_sam_sid = SCHED_INVALID_SEQ;
            KimiFastStatus prc = exec_prefill_local(eng, cmd.seq_id, tok_buf.data(), cmd.count, cmd.start_pos, nullptr,
                                                    eng->single_top_logprobs
#if KIMI_TURBO_PREFILL_DYNK
                                                    , prompt_remaining
#endif
                                                    );
            if (prc != KIMI_FAST_OK) {
                std::fprintf(stderr, "[kimi_fast r%u] follower CTRL_PREFILL failed: prc=%d (seq=%u cnt=%u start=%u)\n",
                             eng->cfg.rank, int(prc), cmd.seq_id, cmd.count, cmd.start_pos);
                return KIMI_FAST_ERR_CUDA;
            }
        } else if (cmd.op == CTRL_VERIFY) {
            KimiStepState s{};
            if (kimi_comm_v5_recv_ctrl(eng->comm, &s, sizeof(s)) == 0) return KIMI_FAST_ERR_RDMA;
            if (s.active_rows == 0u || s.active_rows > KIMI_MAX_DECODE_M) return KIMI_FAST_ERR_INVALID_ARG;
            KimiFastStatus vrc = run_verify_ares_checked<true>(eng, [&] {
                return exec_verify_local(eng, &s, nullptr, nullptr, nullptr, nullptr, nullptr,
                                         true, false, nullptr, 0u, nullptr, eng->single_top_logprobs);
            }, true);
#if KIMI_W6A8_REG80 && KIMI_W6A8_REG80_CHECK
            if (vrc == KIMI_FAST_OK && !eng->w6_check_report(false))
                return single_stream_exception_status(h, KIMI_FAST_ERR_CUDA);
#endif
            if (vrc != KIMI_FAST_OK) {
                std::fprintf(stderr, "[kimi_fast r%u] follower CTRL_VERIFY failed: vrc=%d (rows=%u kv_len=%u)\n",
                             eng->cfg.rank, int(vrc), s.active_rows, s.kv_len);
                return KIMI_FAST_ERR_CUDA;
            }
#if !KIMI_MOE_DOWN_PIPELINED_CHECK
            cudaError_t se = cudaStreamSynchronize(eng->stream_main);
            if (se != cudaSuccess) {
                std::fprintf(stderr, "[kimi_fast r%u] follower CTRL_VERIFY sync failed: %s (rows=%u kv_len=%u)\n",
                             eng->cfg.rank, cudaGetErrorString(se), s.active_rows, s.kv_len);
                return KIMI_FAST_ERR_CUDA;
            }
            // Rank 0 reads the same latched status after its own sync in exec_verify_local.
            if (kimi_comm_v5_get_error(eng->comm) != COMM_V5_OK) {
                std::fprintf(stderr, "[kimi_fast r%u] follower CTRL_VERIFY comm fault (rows=%u kv_len=%u)\n",
                             eng->cfg.rank, s.active_rows, s.kv_len);
                return KIMI_FAST_ERR_RDMA;
            }
#endif
        } else if (cmd.op == CTRL_COMMIT) {
            if (cmd.count == 0 || cmd.count > KIMI_MAX_DECODE_M) return KIMI_FAST_ERR_INVALID_ARG;
            uint32_t path[KIMI_MAX_DECODE_M] = {};
            if (kimi_comm_v5_recv_ctrl(eng->comm, path, uint64_t(cmd.count) * sizeof(uint32_t)) == 0) {
                return KIMI_FAST_ERR_RDMA;
            }
#if KIMI_PARTIAL_TIP_CACHE
            if (yield_batch_mirror(eng) != KIMI_FAST_OK) return KIMI_FAST_ERR_CUDA;
#endif
            KimiFastStatus crc = exec_commit_local(eng, path, cmd.count, true);
#if KIMI_TURBO_CONTROL_VETO
            if (crc == KIMI_FAST_OK && eng->turbo) eng->single_veto.commit(cmd.count, eng->veto_stats);
#endif
#if KIMI_TURBO_DECODE_DYNK
            if (crc == KIMI_FAST_OK && eng->turbo && eng->last_verify_tree_filtered)
                eng->commit_dynk(eng->single_dynk, cmd.count - 1u);
#endif
            if (crc != KIMI_FAST_OK) {
                std::fprintf(stderr, "[kimi_fast r%u] follower CTRL_COMMIT failed: crc=%d (cnt=%u)\n",
                             eng->cfg.rank, int(crc), cmd.count);
                return KIMI_FAST_ERR_CUDA;
            }
            cudaError_t se = cudaStreamSynchronize(eng->stream_main);
            if (se != cudaSuccess) {
                std::fprintf(stderr, "[kimi_fast r%u] follower CTRL_COMMIT sync failed: %s (cnt=%u)\n",
                             eng->cfg.rank, cudaGetErrorString(se), cmd.count);
                return KIMI_FAST_ERR_CUDA;
            }
        } else if (cmd.op == CTRL_SET_SAMPLING) {
            float temp = 0.0f;
            std::memcpy(&temp, &cmd.count, sizeof(float));
            uint64_t seed = (uint64_t(cmd.start_pos) << 32) | uint64_t(cmd.seq_id);
            if (!std::isfinite(temp) || temp < 0.0f || temp >= 100.0f) return KIMI_FAST_ERR_INVALID_ARG;
            eng->sampling_temp = temp;
            eng->sampling_seed = seed;
        } else if (cmd.op == CTRL_BATCH_ACQUIRE) {
            CtrlBatchAcquireHdr hdr{};
            if (kimi_comm_v5_recv_ctrl(eng->comm, &hdr, sizeof(hdr)) == 0) return KIMI_FAST_ERR_RDMA;
            if (hdr.n_prompt == 0u || hdr.n_prompt > eng->max_context_tokens) return KIMI_FAST_ERR_INVALID_ARG;
            tok_buf.resize(hdr.n_prompt);
            if (kimi_comm_v5_recv_ctrl(eng->comm, tok_buf.data(), uint64_t(hdr.n_prompt) * sizeof(uint32_t)) == 0) {
                return KIMI_FAST_ERR_RDMA;
            }
#if KIMI_VISION
            uint32_t image_sid{}, image_hit{};
            if (cmd.start_pos && (cmd.start_pos != eng->vision.patch_plan.rows ||
                !eng->vision.bind(tok_buf.data(), hdr.n_prompt, cmd.start_pos) || !eng->vision.bind_cache_images()))
                return KIMI_FAST_ERR_INVALID_ARG;
#endif
            int32_t arc = exec_batch_acquire_local(eng, tok_buf.data(), hdr.n_prompt,
                                                   hdr.seed, hdr.temp, hdr.top_p, hdr.max_tokens,
#if KIMI_VISION
                                                   &image_sid, &image_hit, cmd.start_pos);
            if (!arc && cmd.start_pos) {
                arc = kimi::vision::project_batch(*eng, image_sid, image_hit, nullptr);
                // Rank zero releases the admitted sequence on a projection failure.
                if (kimi::vision::projection_needs_release(arc)) continue;
            }
#else
                                                   nullptr, nullptr, cmd.start_pos);
#endif
#if KIMI_COALESCE_COLD_PREFIX
            if (arc == KIMI_BATCH_ERR_PREFIX_WAIT) continue;
#endif
            if (arc != KIMI_BATCH_OK && arc != KIMI_BATCH_ERR_ADMISSION &&
                arc != KIMI_BATCH_ERR_KV_CAP && arc != KIMI_BATCH_ERR_HOST_OOM) {
                std::fprintf(stderr, "[kimi_fast r%u] follower CTRL_BATCH_ACQUIRE failed: arc=%d (n_prompt=%u max_tokens=%u)\n",
                             eng->cfg.rank, arc, hdr.n_prompt, hdr.max_tokens);
                return KIMI_FAST_ERR_CUDA;
            }
        } else if (cmd.op == CTRL_BATCH_STEP) {
            uint32_t n_act = cmd.count;
            if (n_act == 0u || n_act > KIMI_BATCH_MAX_CONCURRENCY)
                return abort_step(*eng, KIMI_FAST_ERR_INVALID_ARG);
            uint32_t sids[KIMI_BATCH_MAX_CONCURRENCY] = {};
            if (!receive_batch_step(*eng, cmd, sids)) {
                return abort_step(*eng, KIMI_FAST_ERR_RDMA);
            }
            int32_t brc = step_status_after_fault(eng, exec_batch_step_local(eng, sids, n_act, nullptr));
#if KIMI_UNION_BITMAP_CHECK || KIMI_KDA_LINEAR_FAST_CHECK
            if (brc == KIMI_BATCH_OK && eng->decode_check_report("step", false) != KIMI_FAST_OK) brc = abort_step(*eng, KIMI_BATCH_ERR_CUDA);
#endif
#if KIMI_W6A8_REG80 && KIMI_W6A8_REG80_CHECK
            if (brc == KIMI_BATCH_OK && !eng->w6_check_report(false))
                return single_stream_exception_status(h, KIMI_FAST_ERR_CUDA);
#endif
            if (brc != KIMI_BATCH_OK && brc != KIMI_BATCH_ERR_ADMISSION) {
                std::fprintf(stderr, "[kimi_fast r%u] follower CTRL_BATCH_STEP failed: brc=%d (n_act=%u s0=%u cuda=%s)\n",
                             eng->cfg.rank, brc, n_act, sids[0], cudaGetErrorString(cudaPeekAtLastError()));
                return KIMI_FAST_ERR_CUDA;
            }
        } else if (cmd.op == CTRL_BATCH_RELEASE) {
            // Rank 0 broadcasts only a sequence it holds active, so NOT_FOUND here is a divergence. Every rank's
            // release result goes into one status vote; any failure is fatal everywhere.
            int32_t rrc = exec_batch_release_local(eng, cmd.seq_id);
            rrc = eng->sync_ctrl_status(rrc);
            if (rrc != KIMI_BATCH_OK) {
                std::fprintf(stderr, "[kimi_fast r%u] follower CTRL_BATCH_RELEASE failed: rrc=%d (seq_id=%u)\n",
                             eng->cfg.rank, rrc, cmd.seq_id);
                kimi_comm_v5_inject_error(eng->comm, COMM_V5_ERR_STOPPED);
                return KIMI_FAST_ERR_CUDA;
            }
        } else if (cmd.op == CTRL_SET_LOGPROBS) {
            if (cmd.count > KIMI_MAX_TOP_LOGPROBS) return KIMI_FAST_ERR_INVALID_ARG;
            eng->single_top_logprobs = cmd.count;
            eng->last_step_logprobs.clear();
        } else if (cmd.op == CTRL_BATCH_SET_LOGPROBS) {
            if (cmd.seq_id >= SCHED_MAX_SEQS || !eng->batch_seqs[cmd.seq_id].active ||
                cmd.count > KIMI_MAX_TOP_LOGPROBS) {
                return KIMI_FAST_ERR_INVALID_ARG;
            }
            eng->batch_seqs[cmd.seq_id].top_logprobs = cmd.count;
            eng->batch_seqs[cmd.seq_id].last_logprobs.clear();
        } else {
            return KIMI_FAST_ERR_INVALID_ARG;
        }
    }
    // Report a failed drain instead of a clean shutdown.
    if (cudaStreamSynchronize(eng->stream_main) != cudaSuccess) {
        std::fprintf(stderr, "[kimi_fast r%u] follower CTRL_SHUTDOWN: stream drain failed\n", eng->cfg.rank);
        return KIMI_FAST_ERR_CUDA;
    }
    return KIMI_FAST_OK;
    } catch (const std::bad_alloc&) {
        kimi::stop_control_mesh(h ? h->eng : nullptr, KIMI_BATCH_ERR_OOM);
        std::fprintf(stderr, "[kimi_fast] C++ std::bad_alloc in kimi_fast_run_follower\n");
        return KIMI_FAST_ERR_OOM;
    } catch (const std::exception& e) {
        kimi::stop_control_mesh(h ? h->eng : nullptr, KIMI_BATCH_ERR_CUDA);
        std::fprintf(stderr, "[kimi_fast] C++ exception in kimi_fast_run_follower: %s\n", e.what());
        return KIMI_FAST_ERR_CUDA;
    } catch (...) {
        kimi::stop_control_mesh(h ? h->eng : nullptr, KIMI_BATCH_ERR_CUDA);
        std::fprintf(stderr, "[kimi_fast] Unknown C++ exception in kimi_fast_run_follower\n");
        return KIMI_FAST_ERR_CUDA;
    }
}

// ============================================================================
// v8 Exported Batched Serving C17 ABI (include/kimi_fast_batch.h)
// ============================================================================
int32_t kimi_fast_query_caps(KimiFastHandle* h, KimiFastCaps* out_caps) {
    try {
    if (!h || !h->eng || !out_caps) return KIMI_BATCH_ERR_INVALID_ARG;
    auto* eng = h->eng;
    std::memset(out_caps, 0, sizeof(*out_caps));
    out_caps->abi_version           = KIMI_BATCH_ABI_VERSION;
    out_caps->max_context_tokens    = eng->max_context_tokens;
    out_caps->max_concurrency       = eng->sched ? eng->max_concurrency : 1u;
    out_caps->supports_t_gt_0       = 1u;
    out_caps->supports_batching     = eng->sched ? 1u : 0u;
    out_caps->supports_prefix_cache = eng->sched ? 1u : 0u;
    out_caps->kv_precision          = 0u;  // Exact BF16
#if KIMI_VISION
    out_caps->reserved[0] = eng->vision.enabled;
    if (eng->vision.preferred_rank != UINT32_MAX) out_caps->reserved[1] = eng->vision.preferred_rank + 1u;
    out_caps->reserved[2] = eng->vision.enabled ? eng->vision.rank + 1u : 0u;
#endif
    out_caps->supports_logprobs     = 1u;
    out_caps->kv_pool_tokens        = eng->sched ? uint64_t(eng->kv_pool_tokens) : uint64_t(eng->kv_cap);
    return KIMI_BATCH_OK;
    } catch (const std::bad_alloc&) {
        std::fprintf(stderr, "[kimi_fast] C++ std::bad_alloc in kimi_fast_query_caps\n");
        return KIMI_BATCH_ERR_OOM;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[kimi_fast] C++ exception in kimi_fast_query_caps: %s\n", e.what());
        return KIMI_BATCH_ERR_STATE;
    } catch (...) {
        std::fprintf(stderr, "[kimi_fast] Unknown C++ exception in kimi_fast_query_caps\n");
        return KIMI_BATCH_ERR_STATE;
    }
}

// Every allocation that can fail before the acquire fence is agreed there, so an exception that
// escapes an acquire comes from after it and may leave rank 0 and the followers out of step: stop
// the mesh, close the control channel so followers fail their pending read at once, and return a
// status the front treats as fatal. Release and the single-stream calls use it the same way for a failure after
// their command was broadcast.
static int32_t acquire_exception_status(KimiFastHandle* h, int32_t local_rc) {
    return kimi::stop_control_mesh(h ? h->eng : nullptr, local_rc);
}

static int32_t acquire_batch(
    KimiFastHandle* h,
    const uint32_t* prompt_tokens,
    uint32_t n_prompt,
    uint64_t seed,
    float temp,
    float top_p,
    uint32_t max_tokens,
    uint32_t* out_seq_id,
    uint32_t* out_prefix_hit_tokens, uint32_t image_rows)
{
    try {
    if (!h || !h->eng || !prompt_tokens || n_prompt == 0u || !out_seq_id || !out_prefix_hit_tokens ||
        !std::isfinite(temp) || temp < 0.0f || temp >= 100.0f ||
        !std::isfinite(top_p) || top_p <= 0.0f || top_p > 1.0f ||
        (temp > 0.0f && top_p < (1.0f - 1e-6f))) {
        return KIMI_BATCH_ERR_INVALID_ARG;
    }
    auto* eng = h->eng;
    if (!eng->sched) return KIMI_BATCH_ERR_STATE;
    if (n_prompt > eng->max_context_tokens) return KIMI_BATCH_ERR_INVALID_ARG;
#if KIMI_VISION
    if (eng->vision.single_active) return KIMI_BATCH_ERR_ADMISSION;
#endif
    if (eng->cfg.rank == 0u && eng->has_ctrl) {
        CtrlCmd cmd{CTRL_BATCH_ACQUIRE, 0u, n_prompt, image_rows};
        CtrlBatchAcquireHdr hdr{seed, temp, top_p, n_prompt, max_tokens};
        if (kimi_comm_v5_bcast_ctrl(eng->comm, &cmd, sizeof(cmd)) == 0 ||
            kimi_comm_v5_bcast_ctrl(eng->comm, &hdr, sizeof(hdr)) == 0 ||
            kimi_comm_v5_bcast_ctrl(eng->comm, prompt_tokens, uint64_t(n_prompt) * sizeof(uint32_t)) == 0) {
            return KIMI_BATCH_ERR_RDMA;
        }
    }
#if KIMI_STEP_TRACE
    const int32_t arc = exec_batch_acquire_local(eng, prompt_tokens, n_prompt, seed, temp, top_p, max_tokens,
                                                 out_seq_id, out_prefix_hit_tokens, image_rows);
    if (arc == KIMI_BATCH_OK && kimi::trace::active()) kimi::trace_request(eng, *out_seq_id, 0u);
    return arc;
#else
    return exec_batch_acquire_local(eng, prompt_tokens, n_prompt, seed, temp, top_p, max_tokens,
                                    out_seq_id, out_prefix_hit_tokens, image_rows);
#endif
    } catch (const std::bad_alloc&) {
        std::fprintf(stderr, "[kimi_fast] C++ std::bad_alloc in kimi_fast_seq_acquire\n");
        return acquire_exception_status(h, KIMI_BATCH_ERR_OOM);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[kimi_fast] C++ exception in kimi_fast_seq_acquire: %s\n", e.what());
        return acquire_exception_status(h, KIMI_BATCH_ERR_CUDA);
    } catch (...) {
        std::fprintf(stderr, "[kimi_fast] Unknown C++ exception in kimi_fast_seq_acquire\n");
        return acquire_exception_status(h, KIMI_BATCH_ERR_CUDA);
    }
}

#if KIMI_VISION
int kimi_fast_upload_images(KimiFastHandle* h, const KimiVisionImage* images, uint32_t count,
                            uint64_t* ticket, int (*cancel)(const void*), const void* context) {
    if (!h || !h->eng || !ticket) return -1;
    auto& e = *h->eng;
    if (e.cfg.rank || !e.vision.enabled || !e.vision.rank || !e.vision.validate(images, count)) return -1;
    return kimi::vision::upload(e, images, count, *ticket, {cancel, context});
}

void kimi_fast_set_image_upload(KimiFastHandle* h, uint64_t ticket) {
    h->eng->vision.upload_ticket = ticket;
}

void kimi_fast_set_image_cancel(KimiFastHandle* h, int (*cancel)(const void*), const void* context) {
    h->eng->vision.cancel = cancel;
    h->eng->vision.cancel_context = context;
}

int32_t kimi_fast_single_images(KimiFastHandle* h, const uint32_t* tokens, uint32_t n,
                                const KimiVisionImage* images, uint32_t count) {
    if (!h || !h->eng) return KIMI_BATCH_ERR_INVALID_ARG;
    auto& e = *h->eng;
    auto& v = e.vision;
    if (e.cfg.rank || !v.enabled || e.active_seq_count() || n > e.kv_cap) return KIMI_BATCH_ERR_INVALID_ARG;
    const auto rows = v.validate(images, count);
    kimi::vision::LocalUpload lease;
    if (count) {
        if (!v.bind(tokens, n, rows)) return KIMI_BATCH_ERR_INVALID_ARG;
        const int rc = kimi::vision::send_plan(e, images, count, rows, nullptr, lease);
        if (rc) return rc;
    }
    CtrlCmd cmd{CTRL_SINGLE_VISION, 0, rows, 0};
    if (e.has_ctrl && (!kimi_comm_v5_bcast_ctrl(e.comm, &cmd, sizeof(cmd)) ||
        (rows && !kimi_comm_v5_bcast_ctrl(e.comm, v.positions, size_t(rows) * sizeof(uint32_t)))))
        return acquire_exception_status(h, KIMI_BATCH_ERR_RDMA);
    return kimi::vision::install_single(e, rows, images);
}

int32_t kimi_fast_seq_acquire_images(KimiFastHandle* h, const uint32_t* tokens, uint32_t n, uint64_t seed,
                                     float temp, float top_p, uint32_t max_tokens, uint32_t* sid, uint32_t* hit,
                                     const KimiVisionImage* images, uint32_t count) {
    return kimi_fast_seq_acquire_images_hashed(h, tokens, n, seed, temp, top_p, max_tokens, sid, hit,
                                               images, count, nullptr);
}

int32_t kimi_fast_seq_acquire_images_hashed(KimiFastHandle* h, const uint32_t* tokens, uint32_t n, uint64_t seed,
                                     float temp, float top_p, uint32_t max_tokens, uint32_t* sid, uint32_t* hit,
                                     const KimiVisionImage* images, uint32_t count, const uint64_t (*hashes)[2]) {
    if (!h || !h->eng || !sid || !hit || !tokens) return KIMI_BATCH_ERR_INVALID_ARG;
    auto& e = *h->eng;
    auto& v = e.vision;
    if (e.cfg.rank || !v.enabled || n > e.max_context_tokens || (!e.sharded_kv && n > e.kv_cap)) return KIMI_BATCH_ERR_INVALID_ARG;
    if (v.lease.owner != UINT32_MAX) {
        *sid = v.lease.owner;
        return KIMI_BATCH_ERR_PREFIX_WAIT;  // front retries on this sequence's next progress or release
    }
    const auto rows = v.validate(images, count);
    if (!v.bind(tokens, n, rows)) return KIMI_BATCH_ERR_INVALID_ARG;
    kimi::vision::LocalUpload lease;
    int32_t rc = kimi::vision::send_plan(e, images, count, rows, hashes, lease);
    if (rc) return rc;
    if (!v.bind_cache_images()) return KIMI_BATCH_ERR_INVALID_ARG;
    rc = acquire_batch(h, tokens, n, seed, temp, top_p, max_tokens, sid, hit, rows);
    if (rc) return rc;
    rc = kimi::vision::project_batch(e, *sid, *hit, images);
    if (!kimi::vision::projection_needs_release(rc)) return rc;
    const int release = kimi_fast_seq_release(h, *sid);
    return release ? (release == KIMI_BATCH_ERR_RDMA ? release : KIMI_BATCH_ERR_CUDA) : rc;
}
#endif

int32_t kimi_fast_seq_acquire(
    KimiFastHandle* h,
    const uint32_t* prompt_tokens,
    uint32_t n_prompt,
    uint64_t seed,
    float temp,
    float top_p,
    uint32_t max_tokens,
    uint32_t* out_seq_id,
    uint32_t* out_prefix_hit_tokens)
{
    return acquire_batch(h, prompt_tokens, n_prompt, seed, temp, top_p, max_tokens,
                         out_seq_id, out_prefix_hit_tokens, 0);
}

int32_t kimi_fast_batch_step_wide_stops(
    KimiFastHandle* h,
    const uint32_t* active_seqs,
    uint32_t n_active,
    KimiBatchSeqResult* out_results, uint32_t (*tail)[KIMI_BATCH_TAIL_TOKENS],
    const uint32_t* stop_ids, uint32_t n_stops)
{
    if (n_stops && !stop_ids) return KIMI_BATCH_ERR_INVALID_ARG;
    try {
    if (!h || !h->eng) return KIMI_BATCH_ERR_INVALID_ARG;
    auto* eng = h->eng;
#if KIMI_STEP_TRACE
    const uint64_t trace_t0 = kimi::trace::active() ? kimi::trace::now_us() : 0u;
#endif
    if (eng->profile) eng->profile->start_wall();
    if (!active_seqs || !out_results || !eng->sched || n_active == 0u ||
        n_active > KIMI_BATCH_MAX_CONCURRENCY || n_active > eng->max_concurrency) return KIMI_BATCH_ERR_INVALID_ARG;
    uint8_t seen_seq[SCHED_MAX_SEQS] = {};
    for (uint32_t i = 0u; i < n_active; i++) {
        uint32_t sid = active_seqs[i];
        if (sid >= SCHED_MAX_SEQS || !eng->batch_seqs[sid].active) {
            return KIMI_BATCH_ERR_NOT_FOUND;
        }
        // A finished handle still owns its pages until release. Reject before issuing CTRL_BATCH_STEP.
        if (eng->kv_admission_cap && eng->batch_seqs[sid].generated >= eng->batch_seqs[sid].max_tokens) {
            return KIMI_BATCH_ERR_STATE;
        }
        if (seen_seq[sid] != 0u) {
            return KIMI_BATCH_ERR_INVALID_ARG;
        }
        seen_seq[sid] = 1u;
    }
    // Wide copies (B=17..64) run only at C=1. C=2..8 then stay at B <= 16 on the graphed
    // decode path (a C=4 copy step spilled past 16 rows onto the slower ungraphed path).
    eng->wide_results = tail && n_active == 1u &&
        std::all_of(active_seqs, active_seqs + n_active, [&](uint32_t sid) { return eng->batch_seqs[sid].in_decode; });
#if KIMI_WIDE_COPY_ADAPTIVE
    eng->copy_needs_horizon = false;
    eng->committed_wide_rows = 0;
    const auto wide_start = eng->adaptive_wide && eng->wide_results ? std::chrono::steady_clock::now()
                                                                   : std::chrono::steady_clock::time_point{};
#endif
#if KIMI_LONE_DECODER_FAST_PATH || KIMI_WIDE_COPY_ADAPTIVE
    // A peer may have arrived or left since a refused step at the same history length.
    if (eng->cfg.rank == 0u && eng->wide_results) eng->batch_seqs[active_seqs[0]].copy_history_len = 0u;
#endif
    WideCopyPlan plan{};
    if (eng->wide_results) {
        const auto sid = active_seqs[0];
        plan.rows = eng->copy_rows(sid, KIMI_MAX_VERIFY_ROWS);
        plan.commit_limit = kimi::spec_boost::copy_commit_limit(eng->batch_seqs[sid].copy_tokens, plan.rows,
                                                                stop_ids, n_stops);
        eng->wide_commit_limit = plan.commit_limit;
#if KIMI_WIDE_COPY_ADAPTIVE
        plan.needs_horizon = eng->copy_needs_horizon;
#endif
    }
    if (eng->cfg.rank == 0u && eng->has_ctrl && !broadcast_batch_step(*eng, active_seqs, n_active, plan))
        return abort_step(*eng, KIMI_BATCH_ERR_RDMA);
#if KIMI_STEP_TRACE
    const bool tracing = kimi::trace::active();
    if (tracing) kimi::trace_step_begin(eng, active_seqs, n_active);
#endif
    int32_t rc = step_status_after_fault(eng, exec_batch_step_local(eng, active_seqs, n_active, out_results));
#if KIMI_UNION_BITMAP_CHECK || KIMI_KDA_LINEAR_FAST_CHECK
    if (rc == KIMI_BATCH_OK && eng->decode_check_report("step", false) != KIMI_FAST_OK) rc = abort_step(*eng, KIMI_BATCH_ERR_CUDA);
#endif
#if KIMI_W6A8_REG80 && KIMI_W6A8_REG80_CHECK
    if (rc == KIMI_BATCH_OK && !eng->w6_check_report(false))
        return acquire_exception_status(h, KIMI_BATCH_ERR_CUDA);
#endif
    if (rc == KIMI_BATCH_OK && tail) {
        for (uint32_t i = 0; i < n_active; ++i) {
            uint32_t count = out_results[i].num_tokens;
            if (count > KIMI_BATCH_MAX_STEP_TOKENS)
                std::copy_n(eng->result_tail[active_seqs[i]], count - KIMI_BATCH_MAX_STEP_TOKENS, tail[i]);
        }
    }
#if KIMI_STEP_TRACE
    if (tracing) kimi::trace_step_end(eng, active_seqs, n_active, out_results, rc, trace_t0);
#endif
    if (rc == KIMI_BATCH_OK) {
        for (uint32_t i = 0; i < n_active; ++i) {
            uint64_t* gs = out_results[i].graph_stats;
            gs[KIMI_BATCH_GSTAT_C1_CAPTURES]    = eng->c1_graph_stats.captures;
            gs[KIMI_BATCH_GSTAT_C1_REPLAYS]     = eng->c1_graph_stats.replays;
            gs[KIMI_BATCH_GSTAT_BATCH_CAPTURES] = eng->batch_graph_stats.captures;
            gs[KIMI_BATCH_GSTAT_BATCH_REPLAYS]  = eng->batch_graph_stats.replays;
        }
    }
    if (rc == KIMI_BATCH_OK && eng->profile && !eng->profile->report(eng->stream_main, eng->stream_side)) {
        rc = acquire_exception_status(h, KIMI_BATCH_ERR_CUDA);
        for (uint32_t i = 0; i < n_active; ++i) {
            out_results[i].num_tokens = 0;
            out_results[i].status = rc;
        }
    }
#if KIMI_WIDE_COPY_ADAPTIVE
    if (rc == KIMI_BATCH_OK && eng->committed_wide_rows && !eng->cfg.rank) {
        const auto us = std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - wide_start).count();
        auto& m = eng->batch_seqs[active_seqs[0]];
        m.wide_stats.commit(eng->committed_wide_rows, eng->committed_wide_kept, us);
        eng->wide_stats.commit(eng->committed_wide_rows, eng->committed_wide_kept, us);
    }
#endif
    return rc;
    } catch (const std::bad_alloc&) {
        kimi::stop_control_mesh(h ? h->eng : nullptr, KIMI_BATCH_ERR_OOM);
        std::fprintf(stderr, "[kimi_fast] C++ std::bad_alloc in kimi_fast_batch_step\n");
        return KIMI_BATCH_ERR_OOM;
    } catch (const std::exception& e) {
        kimi::stop_control_mesh(h ? h->eng : nullptr, KIMI_BATCH_ERR_CUDA);
        std::fprintf(stderr, "[kimi_fast] C++ exception in kimi_fast_batch_step: %s\n", e.what());
        return KIMI_BATCH_ERR_CUDA;
    } catch (...) {
        kimi::stop_control_mesh(h ? h->eng : nullptr, KIMI_BATCH_ERR_CUDA);
        std::fprintf(stderr, "[kimi_fast] Unknown C++ exception in kimi_fast_batch_step\n");
        return KIMI_BATCH_ERR_CUDA;
    }
}

int32_t kimi_fast_batch_step_wide(KimiFastHandle* h, const uint32_t* ids, uint32_t count,
                                 KimiBatchSeqResult* out, uint32_t (*tail)[KIMI_BATCH_TAIL_TOKENS]) {
    return kimi_fast_batch_step_wide_stops(h, ids, count, out, tail, nullptr, 0);
}

int32_t kimi_fast_batch_step(KimiFastHandle* h, const uint32_t* seqs, uint32_t count, KimiBatchSeqResult* results) {
    return kimi_fast_batch_step_wide(h, seqs, count, results, nullptr);
}

int32_t kimi_fast_seq_release(KimiFastHandle* h, uint32_t seq_id) {
    try {
    if (!h || !h->eng) return KIMI_BATCH_ERR_INVALID_ARG;
    auto* eng = h->eng;
    if (!eng->sched) return KIMI_BATCH_ERR_STATE;
    // After a fatal failure (a release that failed late included) a retry must not read as an accepted release.
    if (eng->has_ctrl && eng->comm && kimi_comm_v5_get_error(eng->comm) != COMM_V5_OK) return KIMI_BATCH_ERR_RDMA;
    if (seq_id >= SCHED_MAX_SEQS || !eng->batch_seqs[seq_id].active) return KIMI_BATCH_ERR_NOT_FOUND;
#if KIMI_STEP_TRACE
    if (kimi::trace::active()) kimi::trace_request(eng, seq_id, 1u);
#endif
    if (eng->cfg.rank == 0u && eng->has_ctrl) {
        CtrlCmd cmd{CTRL_BATCH_RELEASE, seq_id, 0u, 0u};
        if (kimi_comm_v5_bcast_ctrl(eng->comm, &cmd, sizeof(cmd)) == 0) {
            return KIMI_BATCH_ERR_RDMA;
        }
    }
    // The followers have been told to release. Every rank's result goes into one status vote, so rank 0 reports OK
    // only for a release all six completed; any failure is fatal (stop the mesh, close control).
    int32_t rrc = exec_batch_release_local(eng, seq_id);
    if (eng->has_ctrl) rrc = eng->sync_ctrl_status(rrc);
    if (rrc != KIMI_BATCH_OK) {
        std::fprintf(stderr, "[kimi_fast r%u] seq_release(%u) failed: rc=%d\n", eng->cfg.rank, seq_id, rrc);
        return acquire_exception_status(h, rrc);
    }
    if (eng->cfg.rank == 0u) log_repl_head_pages(eng);
    return KIMI_BATCH_OK;
    } catch (const std::bad_alloc&) {
        std::fprintf(stderr, "[kimi_fast] C++ std::bad_alloc in kimi_fast_seq_release\n");
        return acquire_exception_status(h, KIMI_BATCH_ERR_OOM);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[kimi_fast] C++ exception in kimi_fast_seq_release: %s\n", e.what());
        return acquire_exception_status(h, KIMI_BATCH_ERR_CUDA);
    } catch (...) {
        std::fprintf(stderr, "[kimi_fast] Unknown C++ exception in kimi_fast_seq_release\n");
        return acquire_exception_status(h, KIMI_BATCH_ERR_CUDA);
    }
}

int32_t kimi_fast_seq_set_logprobs(KimiFastHandle* h, uint32_t seq_id, uint32_t top_logprobs) {
    try {
    if (!h || !h->eng || top_logprobs > KIMI_MAX_TOP_LOGPROBS) return KIMI_BATCH_ERR_INVALID_ARG;
    auto* eng = h->eng;
    if (!eng->sched) return KIMI_BATCH_ERR_STATE;
    if (seq_id >= SCHED_MAX_SEQS || !eng->batch_seqs[seq_id].active) return KIMI_BATCH_ERR_NOT_FOUND;
    eng->batch_seqs[seq_id].last_logprobs.clear();
    if (eng->batch_seqs[seq_id].top_logprobs == top_logprobs) {
        return KIMI_BATCH_OK;
    }
    eng->batch_seqs[seq_id].top_logprobs = top_logprobs;
    if (eng->cfg.rank == 0u && eng->has_ctrl) {
        CtrlCmd cmd{CTRL_BATCH_SET_LOGPROBS, seq_id, top_logprobs, 0u};
        if (kimi_comm_v5_bcast_ctrl(eng->comm, &cmd, sizeof(cmd)) == 0) {
            return KIMI_BATCH_ERR_RDMA;
        }
    }
    return KIMI_BATCH_OK;
    } catch (const std::bad_alloc&) {
        std::fprintf(stderr, "[kimi_fast] C++ std::bad_alloc in kimi_fast_seq_set_logprobs\n");
        return KIMI_BATCH_ERR_OOM;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[kimi_fast] C++ exception in kimi_fast_seq_set_logprobs: %s\n", e.what());
        return KIMI_BATCH_ERR_CUDA;
    } catch (...) {
        std::fprintf(stderr, "[kimi_fast] Unknown C++ exception in kimi_fast_seq_set_logprobs\n");
        return KIMI_BATCH_ERR_CUDA;
    }
}

int32_t kimi_fast_seq_step_logprobs(
    KimiFastHandle* h,
    uint32_t seq_id,
    KimiTokenLogprob* out_logprobs,
    uint32_t max_tokens,
    uint32_t* out_count)
{
    try {
    if (!h || !h->eng || !out_count || (max_tokens > 0u && !out_logprobs)) {
        return KIMI_BATCH_ERR_INVALID_ARG;
    }
    auto* eng = h->eng;
    if (!eng->sched) return KIMI_BATCH_ERR_STATE;
    if (seq_id >= SCHED_MAX_SEQS || !eng->batch_seqs[seq_id].active) return KIMI_BATCH_ERR_NOT_FOUND;
    const auto& lps = eng->batch_seqs[seq_id].last_logprobs;
    uint32_t n = std::min<uint32_t>(max_tokens, static_cast<uint32_t>(lps.size()));
    if (n > 0u) {
        std::memcpy(out_logprobs, lps.data(), size_t(n) * sizeof(KimiTokenLogprob));
    }
    *out_count = n;
    return KIMI_BATCH_OK;
    } catch (const std::bad_alloc&) {
        std::fprintf(stderr, "[kimi_fast] C++ std::bad_alloc in kimi_fast_seq_step_logprobs\n");
        return KIMI_BATCH_ERR_OOM;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[kimi_fast] C++ exception in kimi_fast_seq_step_logprobs: %s\n", e.what());
        return KIMI_BATCH_ERR_CUDA;
    } catch (...) {
        std::fprintf(stderr, "[kimi_fast] Unknown C++ exception in kimi_fast_seq_step_logprobs\n");
        return KIMI_BATCH_ERR_CUDA;
    }
}

KimiFastStatus kimi_fast_set_top_logprobs(KimiFastHandle* h, uint32_t top_logprobs) {
    try {
    if (!h || !h->eng || top_logprobs > KIMI_MAX_TOP_LOGPROBS) return KIMI_FAST_ERR_INVALID_ARG;
    auto* eng = h->eng;
    eng->last_step_logprobs.clear();
    if (eng->single_top_logprobs == top_logprobs) {
        return KIMI_FAST_OK;
    }
    eng->single_top_logprobs = top_logprobs;
    if (eng->cfg.rank == 0 && eng->has_ctrl) {
        CtrlCmd cmd{CTRL_SET_LOGPROBS, 0u, top_logprobs, 0u};
        if (kimi_comm_v5_bcast_ctrl(eng->comm, &cmd, sizeof(cmd)) == 0) {
            return KIMI_FAST_ERR_RDMA;
        }
    }
    return KIMI_FAST_OK;
    } catch (const std::bad_alloc&) {
        std::fprintf(stderr, "[kimi_fast] C++ std::bad_alloc in kimi_fast_set_top_logprobs\n");
        return KIMI_FAST_ERR_OOM;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[kimi_fast] C++ exception in kimi_fast_set_top_logprobs: %s\n", e.what());
        return KIMI_FAST_ERR_CUDA;
    } catch (...) {
        std::fprintf(stderr, "[kimi_fast] Unknown C++ exception in kimi_fast_set_top_logprobs\n");
        return KIMI_FAST_ERR_CUDA;
    }
}

KimiFastStatus kimi_fast_get_step_logprobs(
    KimiFastHandle* h, KimiTokenLogprob* out_logprobs, uint32_t max_tokens, uint32_t* out_count)
{
    try {
    if (!h || !h->eng || !out_count || (max_tokens > 0u && !out_logprobs)) {
        return KIMI_FAST_ERR_INVALID_ARG;
    }
    auto* eng = h->eng;
    uint32_t n = std::min<uint32_t>(max_tokens, static_cast<uint32_t>(eng->last_step_logprobs.size()));
    if (n > 0u) {
        std::memcpy(out_logprobs, eng->last_step_logprobs.data(), size_t(n) * sizeof(KimiTokenLogprob));
    }
    *out_count = n;
    return KIMI_FAST_OK;
    } catch (const std::bad_alloc&) {
        std::fprintf(stderr, "[kimi_fast] C++ std::bad_alloc in kimi_fast_get_step_logprobs\n");
        return KIMI_FAST_ERR_OOM;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[kimi_fast] C++ exception in kimi_fast_get_step_logprobs: %s\n", e.what());
        return KIMI_FAST_ERR_CUDA;
    } catch (...) {
        std::fprintf(stderr, "[kimi_fast] Unknown C++ exception in kimi_fast_get_step_logprobs\n");
        return KIMI_FAST_ERR_CUDA;
    }
}

KimiFastStatus kimi_fast_set_sampling(KimiFastHandle* h, float temperature, uint64_t seed) {
    try {
    if (!h || !h->eng || !std::isfinite(temperature) || temperature < 0.0f || temperature >= 100.0f) {
        return KIMI_FAST_ERR_INVALID_ARG;
    }
    auto* eng = h->eng;
    eng->sampling_temp = temperature;
    eng->sampling_seed = seed;
    if (eng->cfg.rank == 0 && eng->has_ctrl) {
        uint32_t tbits = 0u;
        std::memcpy(&tbits, &temperature, sizeof(uint32_t));
        CtrlCmd cmd{CTRL_SET_SAMPLING, uint32_t(seed & 0xFFFFFFFFull), tbits, uint32_t(seed >> 32)};
        if (kimi_comm_v5_bcast_ctrl(eng->comm, &cmd, sizeof(cmd)) == 0) {
            return KIMI_FAST_ERR_RDMA;
        }
    }
    return KIMI_FAST_OK;
    } catch (const std::bad_alloc&) {
        std::fprintf(stderr, "[kimi_fast] C++ std::bad_alloc in kimi_fast_set_sampling\n");
        return KIMI_FAST_ERR_OOM;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[kimi_fast] C++ exception in kimi_fast_set_sampling: %s\n", e.what());
        return KIMI_FAST_ERR_CUDA;
    } catch (...) {
        std::fprintf(stderr, "[kimi_fast] Unknown C++ exception in kimi_fast_set_sampling\n");
        return KIMI_FAST_ERR_CUDA;
    }
}

void kimi_fast_free(KimiFastHandle* h) {
    if (!h) return;
    try {
        if (auto* eng = h->eng) {
#if KIMI_PREFILL_ONE_PASS_FORCE_REDO
            if (eng->cfg.rank == 0) {
                std::fprintf(stderr, "[one-pass] forced redos: %llu of %llu merged passes (period %d)\n",
                             (unsigned long long)eng->pf_forced_redos, (unsigned long long)eng->pf_merged_passes,
                             int(KIMI_PREFILL_ONE_PASS_FORCE_REDO));
            }
#endif
#if KIMI_TURBO_CONTROL_VETO
            eng->report_control_veto("shutdown");
#endif
#if KIMI_TURBO_DECODE_DYNK
            eng->report_dynk_steps("shutdown");
#endif
#if KIMI_WIDE_COPY_ADAPTIVE
            if (!eng->cfg.rank) eng->wide_stats.report("shutdown", SCHED_INVALID_SEQ, KIMI_WIDE_COPY_FIXED_CAP);
#endif
#if KIMI_TURBO_DECODE_DYNK && KIMI_TURBO_DECODE_DYNK_STATS
            eng->decode_dynk_report("shutdown");
#endif
            if (eng->cfg.rank == 0 && eng->has_ctrl) {
                CtrlCmd bye{CTRL_SHUTDOWN, 0u, 0u, 0u};
#if (KIMI_L2_PF_WIDE && KIMI_L2_PF_WIDE_CHECK) || KIMI_MOE_DOWN_PIPELINED_CHECK
                if (kimi_comm_v5_bcast_ctrl(eng->comm, &bye, sizeof(bye))) (void)report_shutdown_checks(eng);
#else
                kimi_comm_v5_bcast_ctrl(eng->comm, &bye, sizeof(bye));
#endif
            }
#if KIMI_L2_PF_WIDE && KIMI_L2_PF_WIDE_CHECK
            if (!eng->has_ctrl) eng->l2_check_report(true);
#endif
            delete eng;
            h->eng = nullptr;
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[kimi_fast] C++ exception in kimi_fast_free: %s\n", e.what());
    } catch (...) {
        std::fprintf(stderr, "[kimi_fast] Unknown C++ exception in kimi_fast_free\n");
    }
    delete h;
}

const char* kimi_fast_version(void) {
    return "libkimi_fast/1.0.0-sm121a-v8-batch16-shardedkv-prefix-fastdr";
}

}  // extern "C"

#if KIMI_SHORT_SUFFIX_DECODE_PASS
namespace kimi {
int32_t KimiEngine::acquire_local(const uint32_t* tokens, uint32_t n, float temp, uint32_t max_tokens,
                                  uint32_t& sid, uint32_t& hit) {
    return exec_batch_acquire_local(this, tokens, n, 42, temp, 1.0f, max_tokens, &sid, &hit);
}
int32_t KimiEngine::step_local(uint32_t sid, KimiBatchSeqResult& result) {
    return exec_batch_step_local(this, &sid, 1, &result);
}
int32_t KimiEngine::release_local(uint32_t sid) {
    return sync_ctrl_status(exec_batch_release_local(this, sid));
}
}  // namespace kimi
#endif
