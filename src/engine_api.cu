// engine_api.cu — KimiEngine lifecycle/allocation, single-stream/batch dispatch & C ABI entrypoints
#include "engine_state.h"

namespace kimi {

KimiFastStatus run_dynamic_ctx_v6_sharded_pass_ex(
    KimiEngine* eng, uint32_t sid, const KimiStepState& eff_state, bool with_head,
    bool scratch_already_synced);
uint32_t get_synced_dsa_scr_cap(const BatchExecArena* ba);
uint32_t get_synced_dsa_scr_rows(const BatchExecArena* ba);
void     note_synced_dsa_scr(const BatchExecArena* ba, uint32_t need_keys, uint32_t need_rows);
void     reset_synced_dsa_scr(const BatchExecArena* ba);

KimiEngine::~KimiEngine() {
    if (comm) kimi_comm_v5_inject_error(comm, COMM_V5_ERR_STOPPED);
    if (stream_main) cudaStreamSynchronize(stream_main);
    if (stream_side) cudaStreamSynchronize(stream_side);
    if (sam_ctx) { sam_grace_free(sam_ctx); sam_ctx = nullptr; }
    invalidate_batch_decode_graphs();
    if (nvme_cache) { nvme_cache_close(nvme_cache); nvme_cache = nullptr; }
    if (sched) { sched_v7_free(sched); sched = nullptr; }
    batch_arena.free();
    if (dspark_ctx) { dspark_tree_free(dspark_ctx); dspark_ctx = nullptr; }
    if (comm) { kimi_comm_v5_shutdown(comm); comm = nullptr; }
    if (graph_m1_exec) cudaGraphExecDestroy(graph_m1_exec);
    if (graph_m1) cudaGraphDestroy(graph_m1);
    if (graph_m4_exec) cudaGraphExecDestroy(graph_m4_exec);
    if (graph_m4) cudaGraphDestroy(graph_m4);
    if (graph_m6_exec) cudaGraphExecDestroy(graph_m6_exec);
    if (graph_m6) cudaGraphDestroy(graph_m6);
    if (graph_m8_exec) cudaGraphExecDestroy(graph_m8_exec);
    if (graph_m8) cudaGraphDestroy(graph_m8);
    if (graph_m12_exec) cudaGraphExecDestroy(graph_m12_exec);
    if (graph_m12) cudaGraphDestroy(graph_m12);
    if (graph_prefill_exec) cudaGraphExecDestroy(graph_prefill_exec);
    if (graph_prefill) cudaGraphDestroy(graph_prefill);
    if (graph_m1_noarg_exec) cudaGraphExecDestroy(graph_m1_noarg_exec);
    if (graph_m1_noarg) cudaGraphDestroy(graph_m1_noarg);
    if (graph_m4_noarg_exec) cudaGraphExecDestroy(graph_m4_noarg_exec);
    if (graph_m4_noarg) cudaGraphDestroy(graph_m4_noarg);
    if (graph_m6_noarg_exec) cudaGraphExecDestroy(graph_m6_noarg_exec);
    if (graph_m6_noarg) cudaGraphDestroy(graph_m6_noarg);
    if (graph_m8_noarg_exec) cudaGraphExecDestroy(graph_m8_noarg_exec);
    if (graph_m8_noarg) cudaGraphDestroy(graph_m8_noarg);
    if (graph_m12_noarg_exec) cudaGraphExecDestroy(graph_m12_noarg_exec);
    if (graph_m12_noarg) cudaGraphDestroy(graph_m12_noarg);
    pf_ws.free();
#ifdef KIMI_HAS_PREFILL_V7
    pf_v7_ws.free();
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
    if (stream_side) cudaStreamDestroy(stream_side);
    if (stream_main) cudaStreamDestroy(stream_main);
    if (pack_v6_handle) {
        // Clear non-owning pointer aliases before freeing pack_v6 VMM slabs!
        for (auto& L : layers) L.moe_tp6_buf.ptr = nullptr;
        embed_buf.free();
        free_pack_v6_bridge(pack_v6_handle);
        pack_v6_handle = nullptr;
    } else {
        dspark.free();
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
    launch_comm_v5_shortlist_merge(eng->comm_mem, short_ids, short_vals, short_lse, rows, COMM_V5_SLOT_AUX, st);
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
    const size_t act_bytes = 88ull << 20;
    if (cudaMalloc(&act_dev_ptr, act_bytes) != cudaSuccess) return false;
    cudaMemset(act_dev_ptr, 0, act_bytes);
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
    kda_y_f32  = static_cast<float*>(bump(16ull * 2048ull * 4ull));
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
    shared_part = static_cast<float*>(bump(114688ull * 4ull));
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

    // GPU-local KDA state arena (69 KDA layers, v7 Log-Structured Tree-KDA saves 1.05 GiB/rank!) + zero-copy ctx_v6 pools!
    uint32_t n_kda = 0, n_mla = 0;
    for (uint32_t l = 0; l < num_layers; l++) {
        if (layers[l].is_mla) n_mla++; else n_kda++;
    }
    size_t kda_one       = 16ull * 128ull * 128ull * 4ull;   // 1 MiB committed root
    size_t log_one       = KIMI_KDA_LOG_LAYER_BYTES;         // 397 KiB compact tree log (vs 16 MiB!)
    size_t conv_one      = 3ull * 3ull * 2048ull * 2ull;     // 36 KiB
    size_t conv_tree_one = 16ull * conv_one;                 // 576 KiB
    size_t total_st = uint64_t(n_kda) * (kda_one + log_one + conv_one + conv_tree_one + 4096ull) + (4ull << 20);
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


}  // namespace kimi

// ============================================================================
// Public C ABI Entry Points
// ============================================================================
extern "C" {

KimiFastStatus kimi_fast_init(const KimiFastConfig* cfg, KimiFastHandle** out_handle) {
    kimi::KimiEngine* eng = nullptr;
    try {
    if (!cfg || !out_handle || cfg->world_size == 0 || cfg->world_size > KIMI_TP_RANKS ||
        cfg->rank >= cfg->world_size) {
        return KIMI_FAST_ERR_INVALID_ARG;
    }
    eng = new (std::nothrow) kimi::KimiEngine();
    if (!eng) return KIMI_FAST_ERR_OOM;
    eng->cfg = *cfg;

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
        cudaEventCreate(&eng->ev_t0) != cudaSuccess ||
        cudaEventCreate(&eng->ev_t1) != cudaSuccess) {
        delete eng;
        return KIMI_FAST_ERR_CUDA;
    }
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

    if (cfg->pack_path && cfg->pack_path[0] != '\0') {
        const char* env_layers = std::getenv("KIMI_FAST_LAYERS");
        if (env_layers) {
            uint32_t n = static_cast<uint32_t>(std::atoi(env_layers));
            if (n > 0 && n <= KIMI_NUM_LAYERS) eng->num_layers = n;
        }
        uint32_t load_threads = 8u;
        if (const char* env_t = std::getenv("KIMI_FAST_LOAD_THREADS")) {
            uint32_t t = static_cast<uint32_t>(std::atoi(env_t));
            if (t >= 1u && t <= 16u) load_threads = t;
        }

        bool is_loopback = (cfg->peers && std::strcmp(cfg->peers, "loopback") == 0);
        uint32_t loader_world = is_loopback ? 2u : cfg->world_size;

        // Parse ALL speculative, SAM, sampling, & profiling env knobs BEFORE loading DSpark AND StartupDigest!
        if (const char* sn = std::getenv("KIMI_FAST_DSPARK_NVFP4"); sn && sn[0] == '1') {
            std::fprintf(stderr, "[kimi_fast r%u] WARNING: KIMI_FAST_DSPARK_NVFP4 was removed (using exact MXFP8 dspark_tree)\n", cfg->rank);
        }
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
        if (const char* ep = std::getenv("KIMI_FAST_PROFILE"); ep && ep[0] == '1') {
            eng->profile_on = true;
        }
        if (const char* eb = std::getenv("KIMI_FAST_DEBUG_BCAST_TREE"); eb && eb[0] == '1') {
            eng->debug_bcast_tree = true;
        }
        if (const char* ec = std::getenv("KIMI_FAST_MAX_CONCURRENCY")) {
            uint32_t c = static_cast<uint32_t>(std::atoi(ec));
            if (c >= 1u && c <= KIMI_BATCH_MAX_CONCURRENCY) eng->max_concurrency = c;
        }
        uint32_t req_ctx = (cfg->max_context > 0u) ? cfg->max_context : 2048u;
        uint64_t env_pool_toks = 0ull;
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
        eng->opt_boot_repack_v7    = kimi::engine_env_flag("KIMI_FAST_BOOT_REPACK_V7", false);
        eng->opt_kda_inter48       = kimi_v7::kda_wy_v7_inter48_env();
        eng->opt_moe_prewht_fc1    = kimi_v7::moe_prefill_v7_prewht_fc1_env();
        eng->opt_moe_postwht_4pass = kimi_v7::moe_prefill_v7_postwht_4pass_env();
#endif
        eng->opt_spec_dyn_m   = kimi::engine_env_flag("KIMI_FAST_SPEC_DYN_M", true);
        eng->opt_spec_adaptive = kimi::engine_env_flag("KIMI_FAST_SPEC_ADAPTIVE", true);
        eng->opt_commit_overlap     = kimi::engine_env_flag("KIMI_FAST_COMMIT_OVERLAP", true);
        eng->opt_local_sam          = kimi::engine_env_flag("KIMI_FAST_LOCAL_SAM", true);
        eng->opt_prefill_micro      = kimi::engine_env_flag("KIMI_FAST_PREFILL_MICRO", false);
        eng->opt_rtr_overlap        = kimi::engine_env_flag("KIMI_FAST_RTR_OVERLAP", true);
        eng->opt_dspark_shard_fc    = kimi::engine_env_flag("KIMI_FAST_DSPARK_SHARD_FC", true);
        eng->opt_dspark_tap_overlap = kimi::engine_env_flag("KIMI_FAST_DSPARK_TAP_OVERLAP", true);
        eng->opt_skip_ctrl_sync     = kimi::engine_env_flag("KIMI_FAST_SKIP_CTRL_SYNC", true);
        eng->opt_mla_multirow       = kimi::engine_env_flag("KIMI_FAST_MLA_MULTIROW", true);
        kimi::set_mla_multirow_enabled(eng->opt_mla_multirow);
        {
            int32_t raw_dss = kimi::engine_env_i32("KIMI_COMM_V5_DECODE_SPLIT_SHARED", 1);
            eng->opt_decode_split_shared = (raw_dss == 2) ? 2 : ((raw_dss != 0) ? 1 : 0);
        }
        eng->spec_dyn_m4_conf = std::min(1.0f, std::max(0.0f, kimi::engine_env_f32("KIMI_FAST_DYN_M4_CONF", 0.35f)));
        eng->spec_dyn_m8_conf = std::min(1.0f, std::max(0.0f, kimi::engine_env_f32("KIMI_FAST_DYN_M8_CONF", 1.0f)));
        uint32_t spec_B = (eng->opt_spec_dyn_m && eng->spec_dyn_m8_conf < 1.0f) ? 8u : 6u;
        uint32_t spec_W = 4u, spec_D = 5u, spec_passes = 1u;
        if (const char* sb = std::getenv("KIMI_FAST_SPEC_BUDGET")) {
            uint32_t b = static_cast<uint32_t>(std::atoi(sb));
            if (b >= 1u && b <= 16u) spec_B = b;
        }
        if (const char* sw = std::getenv("KIMI_FAST_SPEC_WIDTH")) {
            uint32_t w = static_cast<uint32_t>(std::atoi(sw));
            if (w >= 1u && w <= DSPARK_TOPK_PER_PARENT) spec_W = w;
        }
        if (const char* sd = std::getenv("KIMI_FAST_SPEC_DEPTH")) {
            uint32_t d = static_cast<uint32_t>(std::atoi(sd));
            if (d >= 1u && d <= 7u) spec_D = d;
        }
        if (const char* sp = std::getenv("KIMI_FAST_DSPARK_PASSES")) {
            uint32_t p = static_cast<uint32_t>(std::atoi(sp));
            if (p >= 1u && p <= 2u) spec_passes = p;
        }
        uint32_t spec_dink = (spec_passes >= 2u) ? 1u : 0u;
        if (const char* sdk = std::getenv("KIMI_FAST_DSPARK_DINKELBACH")) {
            spec_dink = (sdk[0] != '0') ? 1u : 0u;
        }

        // Parse modular optimization toggles (all independently toggleable for 1-lever A/B gating!)
        eng->opt_inplace_kda_batch    = kimi::engine_env_flag("KIMI_FAST_INPLACE_KDA_BATCH", true);
        eng->opt_lazy_pf_v7           = kimi::engine_env_flag("KIMI_FAST_LAZY_PF_V7", true);
        eng->opt_lazy_batch_moe_sc    = kimi::engine_env_flag("KIMI_FAST_LAZY_BATCH_MOE_SC", true);
        eng->opt_skip_pf_graph        = kimi::engine_env_flag("KIMI_FAST_SKIP_PF_GRAPH", true);
        eng->opt_lazy_tree_graphs     = kimi::engine_env_flag("KIMI_FAST_LAZY_TREE_GRAPHS", true);
        eng->opt_c1_gpu_sync          = kimi::engine_env_flag("KIMI_FAST_C1_GPU_SYNC", true);
        eng->opt_c1_sharded           = kimi::engine_env_flag("KIMI_FAST_C1_SHARDED", true);
        eng->opt_sharded_pf_v8        = kimi::engine_env_flag("KIMI_FAST_SHARDED_PF_V8", true);
        eng->opt_sharded_pf_v7        = kimi::engine_env_flag("KIMI_FAST_SHARDED_PF_V7", true);
        eng->opt_union_kv_ag          = kimi::engine_env_flag("KIMI_FAST_UNION_KV_AG", true);
        eng->opt_compact_kv_ag        = kimi::engine_env_flag("KIMI_FAST_COMPACT_KV_AG", true);
        eng->opt_kv_ag_bulk           = kimi::engine_env_flag("KIMI_FAST_KV_AG_BULK", false);
        eng->opt_kda_splitv           = kimi::engine_env_flag("KIMI_FAST_KDA_SPLITV", true);
        eng->opt_batch_fused_kv_write = kimi::engine_env_flag("KIMI_FAST_BATCH_FUSED_KV_WRITE", true);
        eng->opt_batch_graph          = kimi::engine_env_flag("KIMI_FAST_BATCH_GRAPH", true);
        eng->opt_batch_sharded_graph  = kimi::engine_env_flag("KIMI_FAST_BATCH_SHARDED_GRAPH", true);
        eng->opt_batch_fast_ctrl      = kimi::engine_env_flag("KIMI_FAST_BATCH_FAST_CTRL", true);
        eng->opt_batch_bucket_b       = kimi::engine_env_flag("KIMI_FAST_BATCH_BUCKET_B", true);
        eng->opt_batch_async_kv_write = kimi::engine_env_flag("KIMI_FAST_BATCH_ASYNC_KV_WRITE", true);
        eng->batch_digest_interval    = kimi::engine_env_u32("KIMI_FAST_BATCH_DIGEST_INTERVAL", 64u);
        eng->opt_batch_full_page_hash = kimi::engine_env_flag("KIMI_FAST_BATCH_FULL_PAGE_HASH", false);
        eng->opt_batch_spec           = kimi::engine_env_flag("KIMI_FAST_BATCH_SPEC", true);
        eng->batch_spec_max_bseq      = std::min<uint32_t>(6u, std::max<uint32_t>(2u, kimi::engine_env_u32("KIMI_FAST_BATCH_SPEC_MAX_BSEQ", 6u)));
        eng->batch_spec_max_rows      = std::min<uint32_t>(16u, std::max<uint32_t>(4u, kimi::engine_env_u32("KIMI_FAST_BATCH_SPEC_MAX_ROWS", 16u)));
        const uint32_t def_bs_win     = (eng->sharded_kv && eng->kv_pool_tokens >= 2097152u) ? 1024u : 2048u;
        eng->batch_spec_window        = std::min<uint32_t>(DSPARK_SLIDING_WINDOW,
                                            std::max<uint32_t>(256u, kimi::engine_env_u32("KIMI_FAST_BATCH_SPEC_WINDOW", def_bs_win)));
        eng->opt_batch_fast30         = kimi::engine_env_flag("KIMI_FAST_BATCH_FAST30", false);
        eng->opt_batch_opt_budget     = kimi::engine_env_flag("KIMI_FAST_BATCH_OPT_BUDGET", true);
        eng->opt_batch_shkv_seqdedup  = kimi::engine_env_flag("KIMI_FAST_BATCH_SHKV_SEQDEDUP", false);
        {
            uint32_t raw_c2k = kimi::engine_env_u32("KIMI_FAST_BATCH_C2_K", 0u);
            eng->batch_c2_k = (raw_c2k == 0u) ? 0u : std::min<uint32_t>(6u, std::max<uint32_t>(2u, raw_c2k));
            uint32_t raw_c4k = kimi::engine_env_u32("KIMI_FAST_BATCH_C4_K", 0u);
            eng->batch_c4_k = (raw_c4k == 0u) ? 0u : std::min<uint32_t>(4u, std::max<uint32_t>(2u, raw_c4k));
        }
        eng->opt_v8_profile           = kimi::engine_env_flag("KIMI_FAST_V8_PROFILE", false);
        eng->opt_kda_slots            = kimi::engine_env_u32("KIMI_FAST_KDA_SLOTS", 0u);
        uint32_t default_pf_m         = (eng->sharded_kv && eng->kv_pool_tokens > 2097152u) ? 1536u : 4096u;
        uint32_t env_pf_m             = kimi::engine_env_u32("KIMI_FAST_PF_V7_CHUNK_M", default_pf_m);
        eng->pf_v7_chunk_m            = std::min<uint32_t>(4096u, std::max<uint32_t>(256u, env_pf_m));
        eng->opt_conc_pf_v7           = kimi::engine_env_flag("KIMI_FAST_CONC_PF_V7", true);
        {
            uint32_t raw_c = kimi::engine_env_u32("KIMI_FAST_CONC_PF_CHUNK", 2048u);
            raw_c = std::min<uint32_t>(4096u, std::max<uint32_t>(512u, raw_c));
            if (raw_c > eng->pf_v7_chunk_m) raw_c = eng->pf_v7_chunk_m;
            raw_c = (raw_c / SCHED_PAGE_TOKENS) * SCHED_PAGE_TOKENS;
            if (raw_c < SCHED_PAGE_TOKENS) raw_c = SCHED_PAGE_TOKENS;
            eng->conc_pf_chunk = raw_c;
        }
        eng->conc_pf_min_rem          = std::min<uint32_t>(4096u, std::max<uint32_t>(16u, kimi::engine_env_u32("KIMI_FAST_CONC_PF_MIN_REM", 128u)));
        eng->conc_pf_dec_burst        = std::min<uint32_t>(64u, std::max<uint32_t>(1u, kimi::engine_env_u32("KIMI_FAST_CONC_PF_DEC_BURST", 4u)));

        // 1. Optional pack_v6 O_DIRECT-to-VMM ~12s fast boot (auto-detects rank{r}.kimi, fail-closed fallback!)
        if (!is_loopback && loader_world == 6u) {
            eng->used_pack_v6 = kimi::try_load_pack_v6_bridge(
                cfg->pack_path, cfg->rank, cfg->world_size, eng->num_layers,
                (cfg->enable_dspark != 0u), &eng->pack_v6_handle,
                eng->layers, eng->embed_buf,
                &eng->w_lm_head, &eng->s_lm_head,
                &eng->final_norm, &eng->out_res_norm, &eng->out_res_proj,
                eng->dspark);
        }

        // 2. Fallback to streaming safetensors Exlr8Loader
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

#ifdef KIMI_HAS_PREFILL_V7
        // 2b. Optional zero-RAM boot-time in-place repack of LoadedLayer dense MXFP8 weights to v7 layout
        //     (excludes w_lm_head and dspark.* — prefill never GEMMs them).
        if (eng->opt_boot_repack_v7 && eng->use_prefill_v7 && !eng->layers.empty()) {
            struct RepackItem {
                uint8_t* w;
                uint8_t* s;
                uint32_t N;
                uint32_t K;
                uint32_t layer_idx;
            };
            struct ByteInterval {
                uintptr_t start;
                uintptr_t end;
            };
            std::vector<RepackItem> items;
            items.reserve(eng->layers.size() * 10u);
            auto add_item = [&](uint32_t lidx, uint8_t* w, uint8_t* s, uint32_t N, uint32_t K) {
                if (w || s) items.push_back({w, s, N, K, lidx});
            };
            for (uint32_t l = 0u; l < eng->num_layers && l < eng->layers.size(); l++) {
                auto& L = eng->layers[l];
                add_item(l, L.w_o, L.s_o, KIMI_HIDDEN, 2048u);
                if (!L.is_mla) {
                    add_item(l, L.w_qkvg, L.s_qkvg, 8192u, KIMI_HIDDEN);
                    add_item(l, L.w_fa,   L.s_fa,   128u,  KIMI_HIDDEN);
                    add_item(l, L.w_fb,   L.s_fb,   2048u, 128u);
                    add_item(l, L.w_b,    L.s_b,    16u,   KIMI_HIDDEN);
                } else {
                    add_item(l, L.w_qa,  L.s_qa,  1536u, KIMI_HIDDEN);
                    add_item(l, L.w_qb,  L.s_qb,  3072u, 1536u);
                    add_item(l, L.w_kva, L.s_kva, 576u,  KIMI_HIDDEN);
                    add_item(l, L.w_g,   L.s_g,   2048u, KIMI_HIDDEN);
                    if (L.w_idx_wq || L.s_idx_wq) add_item(l, L.w_idx_wq, L.s_idx_wq, 4096u, 1536u);
                    if (L.w_idx_wk || L.s_idx_wk) add_item(l, L.w_idx_wk, L.s_idx_wk, 128u,  KIMI_HIDDEN);
                    if (L.w_idx_w  || L.s_idx_w)  add_item(l, L.w_idx_w,  L.s_idx_w,  32u,   KIMI_HIDDEN);
                }
                if (L.is_dense_ffn) {
                    add_item(l, L.w_dense_gate, L.s_dense_gate, 5632u,       KIMI_HIDDEN);
                    add_item(l, L.w_dense_up,   L.s_dense_up,   5632u,       KIMI_HIDDEN);
                    add_item(l, L.w_dense_down, L.s_dense_down, KIMI_HIDDEN, 5632u);
                } else {
                    add_item(l, L.w_down_proj, L.s_down_proj, L.down_count, KIMI_HIDDEN);
                    add_item(l, L.w_up_proj,   L.s_up_proj,   L.up_count,   KIMI_ROUTED_HIDDEN);
                }
            }

            constexpr size_t REPACK_TMP_BYTES = 64ull << 20;
            constexpr uintptr_t kMaxAddr = ~uintptr_t(0);
            bool preflight_ok = !items.empty();
            std::vector<ByteInterval> intervals;
            intervals.reserve(eng->layers.size() * 36u + 64u);
            auto add_interval = [&](const void* ptr, size_t nbytes) -> bool {
                if (!ptr) return true;
                if (nbytes == 0u) return false;
                const uintptr_t s = reinterpret_cast<uintptr_t>(ptr);
                if (s > kMaxAddr - nbytes) return false;
                intervals.push_back({s, s + nbytes});
                return true;
            };
            auto check_buf_containment = [&](const kimi::HostNumaBuf& buf, const void* ptr, size_t nbytes) -> bool {
                if (!buf.ptr || buf.bytes == 0u || !ptr) return true;
                const uintptr_t bs = reinterpret_cast<uintptr_t>(buf.ptr);
                if (bs > kMaxAddr - buf.bytes) return false;
                const uintptr_t be = bs + buf.bytes;
                const uintptr_t ps = reinterpret_cast<uintptr_t>(ptr);
                if (ps > kMaxAddr - nbytes) return false;
                const uintptr_t pe = ps + nbytes;
                if (ps >= bs && ps < be && pe > be) return false;
                return true;
            };

            // 1. Validate every candidate repacked dense MXFP8 tensor and record its [start, end) byte intervals.
            for (const auto& it : items) {
                if (!it.w || !it.s || it.N == 0u || it.K == 0u ||
                    (it.N & 7u) != 0u || (it.K & 63u) != 0u ||
                    ((reinterpret_cast<uintptr_t>(it.w) & 15u) != 0u) ||
                    ((reinterpret_cast<uintptr_t>(it.s) & 15u) != 0u)) {
                    preflight_ok = false;
                    break;
                }
                const uint64_t w_bytes64 = uint64_t(it.N) * uint64_t(it.K);
                if (w_bytes64 == 0ull || w_bytes64 > uint64_t(REPACK_TMP_BYTES)) {
                    preflight_ok = false;
                    break;
                }
                const size_t w_bytes = static_cast<size_t>(w_bytes64);
                const size_t w_al    = (w_bytes + 255ull) & ~255ull;
                const size_t s_bytes = w_bytes >> 5u;
                if (w_al > REPACK_TMP_BYTES || s_bytes > (REPACK_TMP_BYTES - w_al) ||
                    (w_bytes + s_bytes) > REPACK_TMP_BYTES) {
                    preflight_ok = false;
                    break;
                }
                const auto& L = eng->layers[it.layer_idx];
                if (!check_buf_containment(L.dense_buf, it.w, w_bytes) ||
                    !check_buf_containment(L.dense_buf, it.s, s_bytes) ||
                    !add_interval(it.w, w_bytes) ||
                    !add_interval(it.s, s_bytes)) {
                    preflight_ok = false;
                    break;
                }
            }

            // 2. Record EVERY excluded / non-repacked live tensor across all layers and global weights.
            if (preflight_ok) {
                constexpr size_t SH_CODES_B  = 8ull * 56ull * 4096ull;
                constexpr size_t SH_SCALES_B = (7168ull + 1024ull + 7168ull + 1024ull + 1024ull + 7168ull) * sizeof(__half);
                for (size_t l = 0u; l < eng->layers.size() && preflight_ok; l++) {
                    const auto& L = eng->layers[l];
                    preflight_ok = preflight_ok
                        && add_interval(L.attn_res_norm, size_t(KIMI_HIDDEN) * sizeof(__nv_bfloat16))
                        && add_interval(L.attn_res_proj, size_t(KIMI_HIDDEN) * sizeof(__nv_bfloat16))
                        && add_interval(L.input_ln,      size_t(KIMI_HIDDEN) * sizeof(__nv_bfloat16))
                        && add_interval(L.mlp_res_norm,  size_t(KIMI_HIDDEN) * sizeof(__nv_bfloat16))
                        && add_interval(L.mlp_res_proj,  size_t(KIMI_HIDDEN) * sizeof(__nv_bfloat16))
                        && add_interval(L.post_attn_ln,  size_t(KIMI_HIDDEN) * sizeof(__nv_bfloat16));
                    if (!L.is_mla) {
                        preflight_ok = preflight_ok
                            && add_interval(L.conv_q,  2048ull * 4ull * sizeof(__nv_bfloat16))
                            && add_interval(L.conv_k,  2048ull * 4ull * sizeof(__nv_bfloat16))
                            && add_interval(L.conv_v,  2048ull * 4ull * sizeof(__nv_bfloat16))
                            && add_interval(L.dt_bias, 2048ull * sizeof(float))
                            && add_interval(L.a_log,   16ull * sizeof(float))
                            && add_interval(L.o_norm,  128ull * sizeof(__nv_bfloat16));
                    } else {
                        const size_t wuk_rows = size_t(L.wuk_stride_rows ? L.wuk_stride_rows : 256u);
                        preflight_ok = preflight_ok
                            && add_interval(L.q_norm,      1536ull * sizeof(__nv_bfloat16))
                            && add_interval(L.kv_norm,     512ull * sizeof(__nv_bfloat16))
                            && add_interval(L.w_kvb,       4096ull * 512ull)
                            && add_interval(L.s_kvb,       4096ull * (512ull / 32ull))
                            && add_interval(L.kv_b_bf16,   16ull * wuk_rows * 512ull * sizeof(__nv_bfloat16))
                            && add_interval(L.wuv_packed,  16ull * 256ull * 128ull * sizeof(__nv_bfloat162))
                            && add_interval(L.idx_knorm_w, 128ull * sizeof(__nv_bfloat16))
                            && add_interval(L.idx_knorm_b, 128ull * sizeof(__nv_bfloat16));
                    }
                    if (!L.is_dense_ffn) {
                        const size_t moe_bytes = L.moe_tp6_buf.bytes
                            ? L.moe_tp6_buf.bytes
                            : (size_t(KIMI_EXPERTS) * KIMI_EXPERT_STRIDE_BYTES);
                        preflight_ok = preflight_ok
                            && add_interval(L.w_router,       size_t(L.router_count) * KIMI_HIDDEN * sizeof(__nv_bfloat16))
                            && add_interval(L.router_bias,    size_t(L.router_count) * sizeof(float))
                            && add_interval(L.routed_norm,    size_t(KIMI_ROUTED_HIDDEN) * sizeof(__nv_bfloat16))
                            && add_interval(L.moe_tp6_buf.ptr, moe_bytes)
                            && add_interval(L.shared_gate_k2, SH_CODES_B)
                            && add_interval(L.shared_up_k2,   SH_CODES_B)
                            && add_interval(L.shared_down_k2, SH_CODES_B)
                            && add_interval(L.shared_scales,  SH_SCALES_B);
                    }
                }

                // Global vocab / final-norm weights (never repacked)
                const size_t emb_bytes = eng->embed_buf.bytes
                    ? eng->embed_buf.bytes
                    : (size_t(KIMI_VOCAB) * KIMI_HIDDEN * sizeof(__nv_bfloat16));
                preflight_ok = preflight_ok
                    && add_interval(eng->embed_buf.ptr, emb_bytes)
                    && add_interval(eng->w_lm_head,    size_t(eng->vocab_count) * KIMI_HIDDEN)
                    && add_interval(eng->s_lm_head,    size_t(eng->vocab_count) * (KIMI_HIDDEN / 32u))
                    && add_interval(eng->final_norm,   size_t(KIMI_HIDDEN) * sizeof(__nv_bfloat16))
                    && add_interval(eng->out_res_norm, size_t(KIMI_HIDDEN) * sizeof(__nv_bfloat16))
                    && add_interval(eng->out_res_proj, size_t(KIMI_HIDDEN) * sizeof(__nv_bfloat16));

                // DSpark weights (if already loaded, e.g. via pack_v6; never repacked)
                if (preflight_ok && (eng->dspark.loaded || eng->dspark.buf.ptr != nullptr || eng->dspark.w_fc != nullptr)) {
                    if (eng->dspark.buf.ptr != nullptr && eng->dspark.buf.bytes > 0u) {
                        preflight_ok = preflight_ok && add_interval(eng->dspark.buf.ptr, eng->dspark.buf.bytes);
                    } else {
                        const auto& ds = eng->dspark;
                        const size_t q_dim  = size_t(ds.local_q_heads) * 64ull;
                        const size_t kv_dim = size_t(ds.local_kv_heads) * 64ull;
                        const size_t inter  = size_t(ds.local_inter);
                        preflight_ok = preflight_ok
                            && add_interval(ds.w_fc,        7168ull * 35840ull)
                            && add_interval(ds.s_fc,        7168ull * (35840ull / 32ull))
                            && add_interval(ds.hidden_norm, 7168ull * sizeof(__nv_bfloat16))
                            && add_interval(ds.final_norm,  7168ull * sizeof(__nv_bfloat16))
                            && add_interval(ds.conf_w,      7680ull * sizeof(__nv_bfloat16))
                            && add_interval(ds.conf_b,      1ull * sizeof(__nv_bfloat16))
                            && add_interval(ds.markov_w1,   size_t(KIMI_VOCAB) * 512ull * sizeof(__nv_bfloat16))
                            && add_interval(ds.markov_w2,   size_t(KIMI_VOCAB) * 512ull * sizeof(__nv_bfloat16));
                        for (uint32_t di = 0u; di < 5u && preflight_ok; di++) {
                            const auto& dl = ds.layers[di];
                            preflight_ok = preflight_ok
                                && add_interval(dl.input_ln, 7168ull * sizeof(__nv_bfloat16))
                                && add_interval(dl.post_ln,  7168ull * sizeof(__nv_bfloat16))
                                && add_interval(dl.q_norm,   64ull * sizeof(__nv_bfloat16))
                                && add_interval(dl.k_norm,   64ull * sizeof(__nv_bfloat16))
                                && add_interval(dl.w_q,      q_dim * 7168ull)
                                && add_interval(dl.s_q,      q_dim * (7168ull / 32ull))
                                && add_interval(dl.w_k,      kv_dim * 7168ull)
                                && add_interval(dl.s_k,      kv_dim * (7168ull / 32ull))
                                && add_interval(dl.w_v,      kv_dim * 7168ull)
                                && add_interval(dl.s_v,      kv_dim * (7168ull / 32ull))
                                && add_interval(dl.w_o,      7168ull * q_dim)
                                && add_interval(dl.s_o,      7168ull * (q_dim / 32ull))
                                && add_interval(dl.w_gate,   inter * 7168ull)
                                && add_interval(dl.s_gate,   inter * (7168ull / 32ull))
                                && add_interval(dl.w_up,     inter * 7168ull)
                                && add_interval(dl.s_up,     inter * (7168ull / 32ull))
                                && add_interval(dl.w_down,   7168ull * inter)
                                && add_interval(dl.s_down,   7168ull * (inter / 32ull));
                        }
                    }
                }
            }

            // 3. Sort all live byte intervals and verify strict non-overlap before mutating ANY tensor.
            if (preflight_ok) {
                std::sort(intervals.begin(), intervals.end(),
                          [](const ByteInterval& a, const ByteInterval& b) {
                              return (a.start != b.start) ? (a.start < b.start) : (a.end < b.end);
                          });
                for (size_t i = 0u; i + 1u < intervals.size(); i++) {
                    if (intervals[i].end > intervals[i + 1u].start) {
                        std::fprintf(stderr,
                                     "[kimi_fast r%u] WARNING: KIMI_FAST_BOOT_REPACK_V7 interval overlap detected "
                                     "[0x%llx, 0x%llx) vs [0x%llx, 0x%llx); keeping L1-tiled weights\n",
                                     cfg->rank,
                                     (unsigned long long)intervals[i].start,
                                     (unsigned long long)intervals[i].end,
                                     (unsigned long long)intervals[i + 1u].start,
                                     (unsigned long long)intervals[i + 1u].end);
                        preflight_ok = false;
                        break;
                    }
                }
            }

            void* tmp_buf = nullptr;
            if (preflight_ok) {
                cudaError_t ce = cudaMalloc(&tmp_buf, REPACK_TMP_BYTES);
                if (ce != cudaSuccess) {
                    (void)cudaGetLastError();  // clear sticky CUDA runtime error state
                    tmp_buf = nullptr;
                    if (ce == cudaErrorMemoryAllocation) {
                        std::fprintf(stderr,
                                     "[kimi_fast r%u] WARNING: KIMI_FAST_BOOT_REPACK_V7 staging alloc (64 MiB) OOM; keeping L1-tiled weights\n",
                                     cfg->rank);
                        preflight_ok = false;
                    } else {
                        std::fprintf(stderr,
                                     "[kimi_fast r%u] ERROR: KIMI_FAST_BOOT_REPACK_V7 staging cudaMalloc fatal error: %s\n",
                                     cfg->rank, cudaGetErrorString(ce));
                        delete eng;
                        return KIMI_FAST_ERR_CUDA;
                    }
                }
            }
            if (!preflight_ok) {
                std::fprintf(stderr,
                             "[kimi_fast r%u] WARNING: KIMI_FAST_BOOT_REPACK_V7 preflight failed; keeping L1-tiled weights\n",
                             cfg->rank);
                eng->weights_v7_repacked = false;
            } else {
                auto t_rp0 = std::chrono::steady_clock::now();
                uint8_t* tmp_u8 = static_cast<uint8_t*>(tmp_buf);
                size_t total_bytes = 0u;
                bool repack_ok = true;
                for (const auto& it : items) {
                    const size_t w_bytes = size_t(it.N) * size_t(it.K);
                    const size_t w_al    = (w_bytes + 255ull) & ~255ull;
                    const size_t s_bytes = w_bytes >> 5u;
                    kimi_v7::Mxfp8WeightV7 tmp_wv7{};
                    tmp_wv7.N   = it.N;
                    tmp_wv7.K   = it.K;
                    tmp_wv7.d_w = reinterpret_cast<uint2*>(tmp_u8);
                    tmp_wv7.d_s = reinterpret_cast<uint16_t*>(tmp_u8 + w_al);
                    if (!kimi_v7::launch_repack_mxfp8_v7(it.w, it.s, tmp_wv7, eng->stream_main) ||
                        cudaMemcpyAsync(it.w, tmp_wv7.d_w, w_bytes, cudaMemcpyDefault, eng->stream_main) != cudaSuccess ||
                        cudaMemcpyAsync(it.s, tmp_wv7.d_s, s_bytes, cudaMemcpyDefault, eng->stream_main) != cudaSuccess) {
                        repack_ok = false;
                        break;
                    }
                    total_bytes += w_bytes + s_bytes;
                }
                if (repack_ok && cudaStreamSynchronize(eng->stream_main) != cudaSuccess) {
                    repack_ok = false;
                }
                cudaFree(tmp_buf);
                if (!repack_ok) {
                    std::fprintf(stderr, "[kimi_fast r%u] ERROR: KIMI_FAST_BOOT_REPACK_V7 failed during repack\n",
                                 cfg->rank);
                    delete eng;
                    return KIMI_FAST_ERR_CUDA;
                }
                eng->weights_v7_repacked = true;
                double rp_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t_rp0).count();
                std::fprintf(stderr,
                             "[kimi_fast r%u] Boot in-place v7 MXFP8 repack OK: %zu matrices (%.2f GiB) in %.1f ms (0 B steady-state RAM)\n",
                             cfg->rank, items.size(), double(total_bytes) / double(1ull << 30), rp_ms);
            }
        }
#endif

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

        // 3. Initialize comm_v5 Dual-Rail CX-7 Mesh!
        if (cfg->world_size > 1 && cfg->rdma_devs && cfg->rdma_devs[0] != '\0' &&
            cfg->peers && cfg->peers[0] != '\0') {
            std::string dev0 = "rocep1s0f0", dev1 = "roceP2p1s0f0";
            int gid = 3;
            std::string rd(cfg->rdma_devs);
            auto comma = rd.find(',');
            if (comma != std::string::npos) {
                std::string p0 = rd.substr(0, comma);
                std::string p1 = rd.substr(comma + 1);
                auto c0 = p0.find(':');
                if (c0 != std::string::npos) { dev0 = p0.substr(0, c0); gid = std::atoi(p0.substr(c0 + 1).c_str()); }
                else dev0 = p0;
                auto c1 = p1.find(':');
                dev1 = (c1 != std::string::npos) ? p1.substr(0, c1) : p1;
            }
            CommV5Config ccfg{};
            ccfg.rank               = cfg->rank;
            ccfg.world_size         = cfg->world_size;
            ccfg.dev0               = dev0.c_str();
            ccfg.dev1               = dev1.c_str();
            ccfg.gid_idx            = gid;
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
            if (kimi_comm_v5_init(&ccfg, &eng->comm) != COMM_V5_OK || !eng->comm) {
                delete eng;
                return KIMI_FAST_ERR_RDMA;
            }
            eng->comm_mem     = kimi_comm_v5_dev_mem(eng->comm);
            eng->rdma_enabled = true;
            eng->has_ctrl     = (eng->comm_mem.loopback_mode == 0u);
        }

        eng->tp6_sharded_moe_dense = (cfg->world_size == 6u && eng->rdma_enabled && eng->comm_mem.loopback_mode == 0u);
        eng->dr_desc = kimi::make_kimi_tp6_down_router_desc(cfg->world_size);

        // 3b. Initialize Grace L3 SAM, sched_v7 Continuous Batching Pool, & prefill_v7 BEFORE StartupDigest
        //     so all 6 ranks agree on ACTUAL readiness before entering any collective!
        if (eng->sam_enabled && eng->has_dspark_loaded()) {
            SamGraceConfig scfg = sam_grace_default_config();
            scfg.enable_bypass = eng->sam_bypass_enabled ? 1u : 0u;
            if (sam_grace_init(&scfg, &eng->sam_ctx) != KIMI_FAST_OK) {
                eng->sam_ctx = nullptr;
            }
        }
        {
            SchedConfig sc = sched_v7_default_config(SCHED_KV_BF16_EXACT);
            sc.max_seqs               = std::max<uint32_t>(eng->max_concurrency * 2u, 16u);
            sc.max_batch_rows         = SCHED_MAX_BATCH_ROWS;
            sc.world_size             = (eng->sharded_kv && eng->rdma_enabled && eng->comm_mem.loopback_mode == 0u)
                                            ? cfg->world_size : 1u;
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
                sc.kda_slab_slots = eng->opt_inplace_kda_batch
                    ? (eng->opt_batch_opt_budget
                           ? std::max<uint32_t>(eng->max_concurrency + 18u, 34u)
                           : std::max<uint32_t>(eng->max_concurrency + 6u, 22u))
                    : std::min<uint32_t>(std::max<uint32_t>(eng->max_concurrency * 2u + 8u, 32u), 40u);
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

            // Node RAM OOM guard (default 116 GiB ceiling on 128 GB DGX Spark):
            // computes exact sched_v7 slab + weights + peak prefill/batch lazy workspaces!
            SchedPhysicalPlan plan{};
            if (sched_v7_compute_physical_plan(&sc, &plan) == SCHED_OK) {
                const uint64_t est_weights = (eng->num_layers >= 64u)
                    ? (96500ull << 20) : (uint64_t(eng->num_layers) * (1024ull << 20));
                const uint64_t est_graphs  = (eng->num_layers >= 64u)
                    ? ((eng->opt_lazy_tree_graphs ? 1100ull : 4100ull) << 20) : (128ull << 20);
                const bool opt_sharded_pf_bulk_kv = kimi::engine_env_flag("KIMI_FAST_SHARDED_PF_BULK_KV", true);
                const bool sh_bulk_tmp = eng->sharded_kv && opt_sharded_pf_bulk_kv;
                uint64_t est_pf_v7_extra = 0ull;
#ifdef KIMI_HAS_PREFILL_V7
                if (sh_bulk_tmp) {
                    const uint32_t mla_cap_env = kimi_prefill_v7::pf_sh_tmp_mla_cap_env();
                    const uint32_t eff_mla_cap = std::min<uint32_t>(
                        std::max<uint32_t>(eng->max_context_tokens, 81920u), mla_cap_env);
                    if (eng->pf_v7_chunk_m <= 1536u) {
                        if (eff_mla_cap > 81920u) {
                            est_pf_v7_extra += uint64_t(eff_mla_cap - 81920u) * 576ull * sizeof(__nv_bfloat16);
                        }
                    } else if (eff_mla_cap > 262144u) {
                        est_pf_v7_extra += uint64_t(eff_mla_cap - 262144u) * 576ull * sizeof(__nv_bfloat16);
                    }
                    if (kimi_prefill_v7::pf_sh_w_batch4_env()) {
                        est_pf_v7_extra += 4ull << 20;
                    }
                    const bool opt_sharded_pf_2stage_est = kimi::engine_env_flag("KIMI_FAST_SHARDED_PF_2STAGE", true);
                    if (eng->rdma_enabled && opt_sharded_pf_2stage_est && kimi_prefill_v7::pf_2stage_s1_overlap_env()) {
                        const uint32_t est_dsa_slab = ((std::min<uint32_t>(1024u, eng->pf_v7_chunk_m) + 63u) / 64u) * 64u;
                        est_pf_v7_extra += uint64_t(est_dsa_slab) * KIMI_IDX_KEEP * sizeof(float);
                    }
                }
#endif
                const uint64_t est_pf_v7   = eng->use_prefill_v7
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
                    uint32_t peak_rows = (eng->max_concurrency > 1u) ? kimi::BatchExecArena::MAX_B : CTX_V6_MAX_TREE_M;
                    uint32_t own_p = (eng->max_seq_pages + sc.world_size - 1u) / sc.world_size + 3u;
                    uint32_t peak_bkt = kimi::dsa_blks_bucket(own_p + 1u);
                    uint32_t peak_cap = std::max<uint32_t>(4096u, ((peak_bkt * SCHED_PAGE_TOKENS) + 1023u) & ~1023u);
                    est_dsa_scr = 3ull * uint64_t(peak_rows) * uint64_t(peak_cap) * sizeof(uint32_t);
                }
                uint64_t est_batch_spec = 0ull;
                if (eng->opt_batch_spec && eng->has_dspark_loaded()) {
                    // Use worst-case per-rank KV heads so all TP ranks compute identical OOM budgets
                    // (kimi_loader shards 16 KV heads as 3/2 only for TP6 and loads all 16 otherwise).
                    const uint32_t kvh = (cfg->world_size == 6u) ? 3u : DSPARK_KV_HEADS;
                    est_batch_spec = 2ull * DSPARK_MULTI_MAX_SLOTS * DSPARK_NUM_LAYERS *
                                     uint64_t(eng->batch_spec_window) * uint64_t(kvh) * DSPARK_HEAD_DIM * 2ull +
                                     (5ull << 20);
                }
                const uint64_t est_batch   = ((eng->sharded_kv || eng->max_concurrency > 1u) ? (280ull << 20) : (150ull << 20)) +
                                             (eng->opt_batch_opt_budget ? (128ull << 20) : 0ull) +
                                             est_dsa_scr + est_batch_spec;
                const uint64_t est_sched   = plan.mla_kv_slab_bytes + plan.dsa_kv_slab_bytes +
                                             plan.kda_slab_bytes + plan.arena_and_tables_bytes +
                                             uint64_t(plan.gpu_kv_pages_allocated) * plan.local_bounds_page_bytes;
                const uint64_t est_total   = est_weights + est_graphs + est_pf_v7 + est_pf_ws +
                                             est_legacy + est_batch + est_sched;
                const uint64_t ceiling_gib = std::max<uint32_t>(kimi::engine_env_u32("KIMI_FAST_NODE_RAM_CEILING_GIB", 116u), 16u);
                const uint64_t NODE_RAM_CEILING = ceiling_gib << 30;
                if (est_total > NODE_RAM_CEILING) {
                    const uint64_t base_fixed = est_weights + est_graphs + est_pf_v7 + est_pf_ws +
                                                est_legacy + est_batch +
                                                plan.kda_slab_bytes + plan.arena_and_tables_bytes;
                    const uint64_t per_logical_page = (plan.local_total_page_bytes + sc.world_size - 1u) / sc.world_size;
                    if (env_pool_toks > 0ull || base_fixed >= NODE_RAM_CEILING || per_logical_page == 0ull) {
                        std::fprintf(stderr, "[kimi_fast r%u] Pool OOM guard triggered: est_total=%.2f GiB > %llu GiB "
                                     "(kv_pool=%u, sharded=%d, world=%u, kda_slots=%u)\n",
                                     cfg->rank, double(est_total) / double(1ull << 30),
                                     (unsigned long long)ceiling_gib,
                                     eng->kv_pool_tokens, int(eng->sharded_kv), sc.world_size, sc.kda_slab_slots);
                        delete eng;
                        return KIMI_FAST_ERR_OOM;
                    }
                    uint32_t max_fit_pages = uint32_t((NODE_RAM_CEILING - base_fixed) / per_logical_page);
                    if (max_fit_pages < 16u) {
                        std::fprintf(stderr, "[kimi_fast r%u] Pool OOM guard: insufficient headroom for KV pool!\n", cfg->rank);
                        delete eng;
                        return KIMI_FAST_ERR_OOM;
                    }
                    sc.kv_phys_pages    = max_fit_pages;
                    eng->kv_pool_tokens = max_fit_pages * SCHED_PAGE_TOKENS;
                    if (eng->max_context_tokens > eng->kv_pool_tokens) {
                        eng->max_context_tokens = eng->kv_pool_tokens;
                    }
                    eng->max_seq_pages = std::max<uint32_t>(
                        (eng->max_context_tokens + SCHED_PAGE_TOKENS - 1u) >> SCHED_PAGE_SHIFT, sc.kv_phys_pages);
                    sc.max_seq_pages   = eng->max_seq_pages;
                }
            }
            if (sched_v7_init(&sc, &eng->sched) != SCHED_OK) {
                std::fprintf(stderr, "[kimi_fast r%u] sched_v7_init failed (pages=%u, kda_slots=%u, world=%u); batch ABI disabled\n",
                             cfg->rank, sc.kv_phys_pages, sc.kda_slab_slots, sc.world_size);
                eng->sched = nullptr;
            } else {
                sched_v7_set_inplace_non_speculative(eng->sched, eng->opt_inplace_kda_batch ? 1u : 0u);
                sched_v7_set_lockstep_reclaim(eng->sched, eng->has_ctrl ? 1u : 0u);
            }
        }
#ifdef KIMI_HAS_PREFILL_V7
        if (eng->use_prefill_v7 && !eng->opt_lazy_pf_v7) {
            if (!eng->ensure_pf_v7_ws()) {
                std::fprintf(stderr, "[kimi_fast r%u] prefill_v7 workspace alloc failed; disabling prefill_v7\n", cfg->rank);
                eng->use_prefill_v7 = false;
            }
        }
#endif

        // 4. Cross-rank Startup Config Digest Handshake + Follower Reverse ACK (prevents silent collective desync!)
        const char* nvme_dir_env = std::getenv("KIMI_FAST_NVME_CACHE_DIR");
        const bool nvme_dir_set  = (nvme_dir_env && nvme_dir_env[0] != '\0');
        kimi::StartupDigest local_d{};
        {
            uint32_t temp_bits = 0u;
            std::memcpy(&temp_bits, &eng->sampling_temp, sizeof(uint32_t));
            const float dspark_2pass_c0 = std::min(1.0f, std::max(
                0.0f, kimi::engine_env_f32("KIMI_FAST_DSPARK_2PASS_C0", 0.45f)));
            uint32_t dspark_2pass_c0_bits = 0u;
            std::memcpy(&dspark_2pass_c0_bits, &dspark_2pass_c0, sizeof(uint32_t));
            local_d.magic                 = kimi::KIMI_V8_DIGEST_MAGIC;  // "KIMIV810"
            local_d.world_size            = cfg->world_size;
            local_d.num_layers            = eng->num_layers;
            local_d.tp6_sharded_moe_dense = eng->tp6_sharded_moe_dense ? 1u : 0u;
            local_d.dspark_loaded         = eng->has_dspark_loaded() ? 1u : 0u;
            local_d.max_context           = eng->kv_cap;
            local_d.spec_budget_B         = spec_B;
            local_d.spec_width_W          = spec_W;
            local_d.spec_depth_D          = spec_D;
            local_d.spec_beam_passes      = spec_passes;
            local_d.dspark_nvfp4          = dspark_2pass_c0_bits;
            local_d.dspark_dinkelbach     = spec_dink;
            local_d.sam_enabled           = eng->sam_enabled ? 1u : 0u;
            local_d.sam_bypass            = eng->sam_bypass_enabled ? 1u : 0u;
            local_d.sam_ready             = (eng->sam_ctx != nullptr) ? 1u : 0u;
            local_d.temp_bits             = temp_bits;
            local_d.seed_lo               = uint32_t(eng->sampling_seed & 0xFFFFFFFFull);
            local_d.seed_hi               = uint32_t(eng->sampling_seed >> 32);
            const bool opt_pf_mla_mask_skip = kimi::engine_env_flag("KIMI_PF_MLA_MASK_SKIP", false);
            const bool opt_pf_v7_l1_direct  = kimi::engine_env_flag("KIMI_PF_V7_L1_DIRECT", false);
            const bool opt_pf_moe_fc1_bm80  = kimi::engine_env_flag("KIMI_PF_MOE_FC1_BM80", false);
            // Match prefill_v7/moe_prefill_v7.cu exact resolution (unset vs explicit 0 cannot collide!)
            const int moe_scatter_mode = []() -> int {
                const char* s = std::getenv("KIMI_PF_MOE_SCATTER_MODE");
                if (s && s[0]) {
                    long v = std::atol(s);
                    if (v == 0 || v == 2 || v == 3) return int(v);
                }
                return 3;
            }();
            const bool opt_pf_moe_down_smem_btab = [&]() -> bool {
                const char* s = std::getenv("KIMI_PF_MOE_DOWN_SMEM_BTAB");
                if (s && s[0]) return std::atol(s) != 0;
                return (moe_scatter_mode == 3);
            }();
            const bool opt_pf_moe_down_2xob = []() -> bool {
                const char* s = std::getenv("KIMI_PF_MOE_DOWN_2XOB");
                if (s && s[0]) return std::atol(s) != 0;
                return true;
            }();
            const bool opt_ar_bf16_residual   = kimi::engine_env_flag("KIMI_COMM_V5_AR_BF16_RESIDUAL", true);
            const bool opt_near_tail_ckpt     = kimi::engine_env_flag("KIMI_FAST_NEAR_TAIL_CKPT", true);
            // Wave C runtime knobs (read directly from env so digest has zero header coupling across tracks)
            const bool opt_pf_v7_pingpong     = kimi::engine_env_flag("KIMI_PF_V7_PINGPONG", true);
            const bool opt_pf_v7_multi_gemm   = kimi::engine_env_flag("KIMI_PF_V7_MULTI_GEMM", true);
            const bool opt_ar_f32_routed_fuse = kimi::engine_env_flag("KIMI_COMM_V5_AR_F32_ROUTED_FUSE", true);
            const bool opt_dec_direct_stage   = kimi::engine_env_flag("KIMI_FAST_DEC_DIRECT_STAGE", false);
            const bool opt_kda_fb_bf16_fuse   = kimi::engine_env_flag("KIMI_FAST_KDA_FB_BF16_FUSE", false);
            const bool opt_kda_onorm_fuse     = kimi::engine_env_flag("KIMI_FAST_KDA_ONORM_FUSE", false);
            const bool opt_moe_sort_experts   = kimi::engine_env_flag("KIMI_FAST_MOE_SORT_EXPERTS", true);
            // Wave D runtime knobs (3 verified hardware winners default on; 2 non-winners opt-in default 0)
            const bool     opt_pf_mla_hgrp16          = kimi::engine_env_flag("KIMI_PF_MLA_HGRP16", true);
            const bool     opt_pf_mla_absorbed_sparse = kimi::engine_env_flag("KIMI_PF_MLA_ABSORBED_SPARSE", true);
            const bool     opt_comm_v5_pf_wait_1cta   = kimi::engine_env_flag("KIMI_COMM_V5_PF_WAIT_1CTA", false);
            const bool     opt_pf_2stage_s1_overlap   = kimi::engine_env_flag("KIMI_PF_2STAGE_S1_OVERLAP", true);
#ifdef KIMI_HAS_PREFILL_V7
            const bool     opt_pf_moe_rs_overlap      = kimi_prefill_v7::pf_moe_rs_overlap_env(eng->opt_moe_postwht_4pass);
#else
            const bool     opt_pf_moe_rs_overlap      = false;
#endif
            const uint32_t opt_sh_pf_2stage_min_kv    = kimi::engine_sharded_pf_2stage_min_kv();
            // Pack actual allocated prefill_peer_bytes MiB (matches comm_proxy_v5.cpp even on bad env strings!)
            const uint32_t pf_peer_mb       = eng->rdma_enabled
                ? (eng->comm_mem.prefill_peer_bytes >> 20u)
                : (COMM_V5_DEFAULT_PREFILL_PEER >> 20u);
            local_d.use_prefill_v7 =
#ifdef KIMI_HAS_PREFILL_V7
                (eng->use_prefill_v7 ? (1u << 0) : 0u) |
#endif
                (eng->opt_prefill_micro     ? (1u << 1)  : 0u) |
                (opt_pf_mla_mask_skip       ? (1u << 2)  : 0u) |
                (opt_pf_v7_l1_direct        ? (1u << 3)  : 0u) |
                (opt_pf_moe_fc1_bm80        ? (1u << 4)  : 0u) |
                (opt_pf_moe_down_2xob       ? (1u << 5)  : 0u) |
                (opt_ar_bf16_residual       ? (1u << 6)  : 0u) |
                (opt_near_tail_ckpt         ? (1u << 7)  : 0u) |
                ((pf_peer_mb & 0xFFu) << 8u) |
                (opt_pf_moe_down_smem_btab  ? (1u << 16) : 0u) |
                ((static_cast<uint32_t>(moe_scatter_mode) & 3u) << 17u) |
                (opt_pf_v7_pingpong         ? (1u << 19) : 0u) |
                (opt_pf_v7_multi_gemm       ? (1u << 20) : 0u) |
                (opt_ar_f32_routed_fuse     ? (1u << 21) : 0u) |
                (opt_dec_direct_stage       ? (1u << 22) : 0u) |
                (opt_kda_fb_bf16_fuse       ? (1u << 23) : 0u) |
                (opt_kda_onorm_fuse         ? (1u << 24) : 0u) |
                (opt_moe_sort_experts       ? (1u << 25) : 0u) |
                (eng->opt_conc_pf_v7        ? (1u << 26) : 0u) |
                (opt_pf_mla_hgrp16          ? (1u << 27) : 0u) |
                (opt_pf_mla_absorbed_sparse ? (1u << 28) : 0u) |
                (opt_comm_v5_pf_wait_1cta   ? (1u << 29) : 0u) |
                (opt_pf_2stage_s1_overlap   ? (1u << 30) : 0u) |
                (opt_pf_moe_rs_overlap      ? (1u << 31u) : 0u);
            // Pack Wave H (bits 1..10) + Wave F (bits 11..14) levers into sched_ready.
            // Bits 1..11 are 0-ULP and masked out of fp_d; bits 12..14 alter arithmetic and are retained in fp_d!
            const bool opt_batch_dspark_graph    = kimi::engine_env_flag("KIMI_FAST_BATCH_DSPARK_GRAPH", false);
            local_d.sched_ready           = ((eng->sched != nullptr)      ? (1u << 0)  : 0u) |
                                            (eng->opt_batch_fast30        ? (1u << 1)  : 0u) |
                                            (eng->opt_batch_opt_budget    ? (1u << 2)  : 0u) |
                                            (eng->opt_batch_shkv_seqdedup ? (1u << 3)  : 0u) |
                                            (opt_batch_dspark_graph       ? (1u << 4)  : 0u) |
                                            ((eng->batch_c2_k & 0x7u) << 5u) |
                                            ((eng->batch_c4_k & 0x7u) << 8u) |
                                            (eng->weights_v7_repacked     ? (1u << 11) : 0u) |
                                            (eng->opt_kda_inter48         ? (1u << 12) : 0u) |
                                            (eng->opt_moe_prewht_fc1      ? (1u << 13) : 0u) |
                                            (eng->opt_moe_postwht_4pass   ? (1u << 14) : 0u);
            local_d.max_concurrency       = eng->max_concurrency;
#ifdef KIMI_HAS_PREFILL_V7
            const uint32_t opt_pf_sh_tmp_mla_cap   = kimi_prefill_v7::pf_sh_tmp_mla_cap_env();
            const bool     opt_pf_sh_w_batch4      = kimi_prefill_v7::pf_sh_w_batch4_env();
            const uint32_t opt_pf_moe_down_ob_step = kimi_v7::moe_prefill_v7_down_ob_step_override();
#else
            const uint32_t opt_pf_sh_tmp_mla_cap   = 262144u;
            const bool     opt_pf_sh_w_batch4      = false;
            const uint32_t opt_pf_moe_down_ob_step = 0u;
#endif
            const uint32_t opt_pf_sh_tmp_mla_code  = (opt_pf_sh_tmp_mla_cap >= 81920u)
                ? (((opt_pf_sh_tmp_mla_cap - 81920u) >> 8u) & 0x7FFu)
                : 0u;
            local_d.sharded_kv            = (eng->sharded_kv ? 1u : 0u) |
                                            ((opt_sh_pf_2stage_min_kv & 0x1FFFFu) << 1u) |
                                            (opt_pf_sh_tmp_mla_code << 18u) |
                                            (opt_pf_sh_w_batch4 ? (1u << 29u) : 0u);
            local_d.kv_pool_tokens        = eng->kv_pool_tokens;
            const bool opt_pf_v7_seq_parallel = []() {
                const char* v = std::getenv("KIMI_PF_V7_SEQ_PARALLEL");
                if (v && v[0]) return std::atoi(v) != 0;
                return kimi::engine_env_flag("KIMI_PF_SEQ_PARALLEL_BANK", true);
            }();
            const bool opt_dspark_active_m    = kimi::engine_env_flag("KIMI_FAST_DSPARK_ACTIVE_M", false);
            const bool opt_sharded_pf_bulk_kv = kimi::engine_env_flag("KIMI_FAST_SHARDED_PF_BULK_KV", true);
            const bool opt_pf_v7_sp_bf16_only = kimi::engine_env_flag("KIMI_PF_V7_SP_BF16_ONLY", false);
            const bool opt_pf_v7_up_a2a_f32   = kimi::engine_env_flag("KIMI_PF_V7_UP_A2A_F32_FUSE", false);
            const bool opt_sharded_pf_2stage  = kimi::engine_env_flag("KIMI_FAST_SHARDED_PF_2STAGE", true);
            const bool opt_sharded_dsa_fast   = kimi::engine_env_flag("KIMI_FAST_SHARDED_DSA_FAST", true);
            const bool opt_sharded_c1_graph   = kimi::engine_env_flag("KIMI_FAST_SHARDED_C1_GRAPH", true);
            const bool opt_sam_unclamp        = []() {
                const char* v = std::getenv("KIMI_FAST_SAM_UNCLAMP");
                return v && v[0] && v[0] != '0';
            }();
            const bool opt_dspark_gated_2pass = kimi::engine_env_flag("KIMI_FAST_DSPARK_GATED_2PASS", false);
            const bool opt_dspark_ttt         = kimi::engine_env_flag("KIMI_FAST_DSPARK_TTT", false);
            const bool opt_dspark_graph       = kimi::engine_env_flag("KIMI_FAST_DSPARK_GRAPH", false);
            const bool opt_decode_sh_overlap  = []() {
                if (const char* s = std::getenv("KIMI_FAST_DECODE_SH_OVERLAP"); s && s[0] != '\0') {
                    return std::atoi(s) != 0;
                }
                return kimi::engine_env_flag("KIMI_COMM_V5_DECODE_SH_OVERLAP", true);
            }();
            uint32_t mixed_pf_cap = kimi::engine_env_u32("KIMI_FAST_MIXED_PF_CAP", CTX_V6_MAX_TREE_M);
            if (mixed_pf_cap < CTX_V6_MAX_TREE_M) mixed_pf_cap = CTX_V6_MAX_TREE_M;
            if (mixed_pf_cap >= SCHED_MAX_BATCH_ROWS) mixed_pf_cap = SCHED_MAX_BATCH_ROWS - 1u;
            uint32_t sharded_pf_wave = CTX_V6_MAX_TREE_M;
            if (eng->opt_compact_kv_ag) {
                sharded_pf_wave = kimi::engine_env_u32("KIMI_FAST_SHARDED_PF_WAVE", kimi::BatchExecArena::MAX_B);
                if (sharded_pf_wave < CTX_V6_MAX_TREE_M) sharded_pf_wave = CTX_V6_MAX_TREE_M;
                if (sharded_pf_wave > kimi::BatchExecArena::MAX_B) sharded_pf_wave = kimi::BatchExecArena::MAX_B;
            }
            local_d.debug_bcast_tree      = (eng->debug_bcast_tree    ? (1u << 0)  : 0u) |
                                            (eng->opt_skip_ctrl_sync  ? (1u << 1)  : 0u) |
                                            (eng->opt_mla_multirow    ? (1u << 2)  : 0u) |
                                            (opt_pf_v7_seq_parallel   ? (1u << 3)  : 0u) |
                                            (opt_dspark_active_m      ? (1u << 4)  : 0u) |
                                            (opt_sharded_pf_bulk_kv   ? (1u << 5)  : 0u) |
                                            (opt_pf_v7_sp_bf16_only   ? (1u << 6)  : 0u) |
                                            (opt_pf_v7_up_a2a_f32     ? (1u << 7)  : 0u) |
                                            (opt_sharded_pf_2stage    ? (1u << 8)  : 0u) |
                                            (opt_sharded_dsa_fast     ? (1u << 9)  : 0u) |
                                            (opt_sharded_c1_graph     ? (1u << 10) : 0u) |
                                            (opt_sam_unclamp          ? (1u << 11) : 0u) |
                                            (opt_dspark_gated_2pass   ? (1u << 12) : 0u) |
                                            (opt_dspark_ttt           ? (1u << 13) : 0u) |
                                            (opt_dspark_graph         ? (1u << 14) : 0u) |
                                            (opt_decode_sh_overlap    ? (1u << 15) : 0u) |
                                            ((mixed_pf_cap & 0xFFu) << 16u) |
                                            ((sharded_pf_wave & 0xFFu) << 24u);
            uint32_t kda_slots_cfg = 0u;
            if (eng->sched) {
                SchedMemUsage su{};
                sched_v7_get_mem_usage(eng->sched, &su);
                kda_slots_cfg = su.kda_slots_total;
            }
            local_d.opt_flags =
                (eng->opt_inplace_kda_batch    ? (1u << 0)  : 0u) |
                (eng->opt_lazy_pf_v7           ? (1u << 1)  : 0u) |
                (eng->opt_lazy_batch_moe_sc    ? (1u << 2)  : 0u) |
                (eng->opt_skip_pf_graph        ? (1u << 3)  : 0u) |
                (eng->opt_lazy_tree_graphs     ? (1u << 4)  : 0u) |
                (eng->opt_c1_gpu_sync          ? (1u << 5)  : 0u) |
                (eng->opt_c1_sharded           ? (1u << 6)  : 0u) |
                (eng->opt_sharded_pf_v8        ? (1u << 7)  : 0u) |
                (eng->opt_union_kv_ag          ? (1u << 8)  : 0u) |
                (eng->opt_compact_kv_ag        ? (1u << 9)  : 0u) |
                (eng->opt_kv_ag_bulk           ? (1u << 10) : 0u) |
                (eng->opt_kda_splitv           ? (1u << 11) : 0u) |
                (eng->opt_batch_fused_kv_write ? (1u << 12) : 0u) |
                (eng->opt_batch_graph          ? (1u << 13) : 0u) |
                (eng->opt_batch_sharded_graph  ? (1u << 14) : 0u) |
                (kimi::engine_env_flag("KIMI_COMM_V5_PF_BULK_AG", true)        ? (1u << 15) : 0u) |
                (kimi::engine_env_flag("KIMI_COMM_V5_PF_SPLIT_SHARED", true)   ? (1u << 16) : 0u) |
                (kimi::engine_env_flag("KIMI_COMM_V5_PF_ROUTED_NORM_AG", true)? (1u << 17) : 0u) |
                (kimi::engine_env_flag("KIMI_COMM_V5_PF_SH_COMM_OVERLAP", true)? (1u << 18) : 0u) |
                (eng->opt_spec_adaptive                                       ? (1u << 19) : 0u) |
                (eng->opt_spec_dyn_m                                          ? (1u << 20) : 0u) |
                (eng->opt_batch_spec                                          ? (1u << 21) : 0u) |
                (eng->opt_local_sam                                           ? (1u << 22) : 0u) |
                (eng->opt_rtr_overlap                                         ? (1u << 23) : 0u) |
                (eng->opt_dspark_shard_fc                                     ? (1u << 24) : 0u) |
                (eng->opt_sharded_pf_v7                                       ? (1u << 25) : 0u) |
                (nvme_dir_set                                                 ? (1u << 26) : 0u) |
                (eng->opt_batch_fast_ctrl                                     ? (1u << 27) : 0u) |
                (eng->opt_batch_bucket_b                                      ? (1u << 28) : 0u) |
                (eng->opt_batch_async_kv_write                                ? (1u << 29) : 0u) |
                (eng->opt_batch_full_page_hash                                ? (1u << 30) : 0u) |
                (eng->opt_dspark_tap_overlap                                  ? (1u << 31) : 0u);
            local_d.pf_v7_chunk_m         = eng->pf_v7_chunk_m;
            local_d.kda_slab_slots        = kda_slots_cfg;
            local_d.spec_dyn_m            = (eng->opt_spec_dyn_m ? (1u << 0) : 0u) |
                                            (((eng->conc_pf_chunk >> SCHED_PAGE_SHIFT) & 0x1Fu) << 1u) |
                                            ((eng->conc_pf_min_rem & 0x1FFFu) << 6u) |
                                            ((eng->conc_pf_dec_burst & 0x7Fu) << 19u) |
                                            ((opt_pf_moe_down_ob_step & 0x1Fu) << 26u);
            std::memcpy(&local_d.spec_dyn_m4_bits, &eng->spec_dyn_m4_conf, sizeof(uint32_t));
            std::memcpy(&local_d.spec_dyn_m8_bits, &eng->spec_dyn_m8_conf, sizeof(uint32_t));
            local_d.decode_split_shared   = eng->opt_decode_split_shared;
            local_d.batch_digest_interval = eng->batch_digest_interval;
            local_d.batch_spec_cfg        = (eng->batch_spec_max_bseq & 0xFFu) |
                                            ((eng->batch_spec_max_rows & 0xFFu) << 8u) |
                                            ((eng->batch_spec_window & 0xFFFFu) << 16u);
        }
        if (eng->has_ctrl) {
            if (cfg->rank == 0u) {
                if (kimi_comm_v5_bcast_ctrl(eng->comm, &local_d, sizeof(local_d)) == 0 ||
                    kimi_comm_v5_ctrl_ack(eng->comm, 0u) == 0) {
                    std::fprintf(stderr, "[kimi_fast r0] Startup config digest rejected by follower rank!\n");
                    delete eng;
                    return KIMI_FAST_ERR_INVALID_ARG;
                }
            } else {
                kimi::StartupDigest r0_d{};
                bool ok = (kimi_comm_v5_recv_ctrl(eng->comm, &r0_d, sizeof(r0_d)) != 0 &&
                           std::memcmp(&r0_d, &local_d, sizeof(local_d)) == 0);
                kimi_comm_v5_ctrl_ack(eng->comm, ok ? 0u : 1u);
                if (!ok) {
                    std::fprintf(stderr, "[kimi_fast r%u] Startup config digest MISMATCH vs rank 0! "
                                 "(local dspark=%u c0=0x%x sam=%u/%u/%u temp=0x%x seed=%llu pv7=0x%x sr=0x%x shkv=0x%x B=%u W=%u D=%u p=%u dynm=0x%x layers=%u ctx=%u opt=0x%x dbg=0x%x pfm=%u kda=%u dss=%d "
                                 "vs r0 dspark=%u c0=0x%x sam=%u/%u/%u temp=0x%x seed=%llu pv7=0x%x sr=0x%x shkv=0x%x B=%u W=%u D=%u p=%u dynm=0x%x layers=%u ctx=%u opt=0x%x dbg=0x%x pfm=%u kda=%u dss=%d)\n",
                                 cfg->rank, local_d.dspark_loaded, local_d.dspark_nvfp4,
                                 local_d.sam_enabled, local_d.sam_bypass, local_d.sam_ready,
                                 local_d.temp_bits, (unsigned long long)eng->sampling_seed, local_d.use_prefill_v7, local_d.sched_ready, local_d.sharded_kv,
                                 local_d.spec_budget_B, local_d.spec_width_W, local_d.spec_depth_D,
                                 local_d.spec_beam_passes, local_d.spec_dyn_m, local_d.num_layers, local_d.max_context,
                                 local_d.opt_flags, local_d.debug_bcast_tree, local_d.pf_v7_chunk_m, local_d.kda_slab_slots, local_d.decode_split_shared,
                                 r0_d.dspark_loaded, r0_d.dspark_nvfp4,
                                 r0_d.sam_enabled, r0_d.sam_bypass, r0_d.sam_ready,
                                 r0_d.temp_bits,
                                 (unsigned long long)((uint64_t(r0_d.seed_hi) << 32) | uint64_t(r0_d.seed_lo)),
                                 r0_d.use_prefill_v7, r0_d.sched_ready, r0_d.sharded_kv,
                                 r0_d.spec_budget_B, r0_d.spec_width_W, r0_d.spec_depth_D,
                                 r0_d.spec_beam_passes, r0_d.spec_dyn_m, r0_d.num_layers, r0_d.max_context,
                                 r0_d.opt_flags, r0_d.debug_bcast_tree, r0_d.pf_v7_chunk_m, r0_d.kda_slab_slots, r0_d.decode_split_shared);
                    delete eng;
                    return KIMI_FAST_ERR_INVALID_ARG;
                }
            }
        }

        // 4b. Opt-in L2 NVMe Prefix-Tree Block Cache (zero dirs created and zero overhead unless env var is set)
        if (nvme_dir_set && eng->sched != nullptr) {
            // Mask off 0-ULP scheduling-only knobs (concurrent-prefill + Wave D HGRP16 / WAIT_1CTA /
            // S1_OVERLAP / 2STAGE_MIN_KV + Wave E1-A/B MOE_RS_OVERLAP / MOE_DOWN_OB_STEP / SH_W_BATCH4 +
            // Wave F bit 11 BOOT_REPACK_V7) and keep persistent cache magic at KIMIV807 so upgrades &
            // 0-ULP toggles preserve on-disk L2 NVMe cache. Retain bit 28 (KIMI_PF_MLA_ABSORBED_SPARSE),
            // sharded_kv bits 18..28 (SH_TMP_MLA_CAP), and sched_ready bits 12..14 (KIMI_PF_KDA_INTER48,
            // KIMI_PF_MOE_PREWHT_FC1, KIMI_PF_MOE_POSTWHT_4PASS) because they can alter arithmetic/state.
            // Full unmasked local_d is checked across ranks in KIMIV810.
            kimi::StartupDigest fp_d = local_d;
            fp_d.magic          = kimi::KIMI_V8_NVME_FP_MAGIC;
            fp_d.use_prefill_v7 &= ~((1u << 26u) | (1u << 27u) | (1u << 29u) | (1u << 30u) | (1u << 31u));
            fp_d.spec_dyn_m     &= 1u;
            fp_d.sharded_kv     &= (1u | (0x7FFu << 18u));
            fp_d.sched_ready    &= (1u | (1u << 12u) | (1u << 13u) | (1u << 14u));
            if (eng->opt_batch_opt_budget && eng->opt_kda_slots == 0u &&
                eng->num_layers >= 64u && eng->opt_inplace_kda_batch && eng->sched != nullptr) {
                fp_d.kda_slab_slots = std::max<uint32_t>(eng->max_concurrency + 6u, 22u);
            }
            uint64_t fp = uint64_t(nvme_cache_crc32c(&fp_d, sizeof(fp_d), 0x517CC1B7u)) << 32;
            fp ^= uint64_t(nvme_cache_crc32c(
                cfg->pack_path, std::strlen(cfg->pack_path),
                cfg->rank ^ (eng->sharded_kv ? 0x9E37u : 0u)));
            eng->nvme_env_fingerprint = fp;
            NvmeCacheConfig ncfg{};
            ncfg.cache_dir         = nvme_dir_env;
            ncfg.env_fingerprint   = fp;
            ncfg.max_disk_bytes    = kimi::engine_env_u64("KIMI_FAST_NVME_CACHE_MAX_GIB", 200ull) << 30;
            ncfg.min_free_bytes    = kimi::engine_env_u64("KIMI_FAST_NVME_MIN_FREE_GIB", 150ull) << 30;
            ncfg.ttl_seconds       = kimi::engine_env_u64("KIMI_FAST_NVME_TTL_HOURS", 72ull) * 3600ull;
            ncfg.hard_max_age_secs = kimi::engine_env_u64("KIMI_FAST_NVME_MAX_AGE_DAYS", 30ull) * 86400ull;
            ncfg.min_prompt_tokens = eng->nvme_min_prompt_toks;
            eng->nvme_cache = nvme_cache_open(&ncfg);
            if (!eng->nvme_cache) {
                std::fprintf(stderr, "[kimi_fast r%u] WARNING: failed to open L2 NVMe cache at '%s'; disabling across cluster\n",
                             cfg->rank, nvme_dir_env);
            }
            uint8_t local_open = eng->nvme_cache ? 1u : 0u;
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
            }
        }

        // 5. Initialize TP6 MXFP8 DSpark SpecTree runtime
        if (eng->dspark.loaded) {
            DSparkWeightsRef dref{};
            kimi::dspark::fill_weights_from_loaded(
                eng->dspark,
                static_cast<const __nv_bfloat16*>(eng->embed_buf.ptr),
                eng->w_lm_head, eng->s_lm_head,
                eng->vocab_offset, eng->vocab_count, dref);
            if (eng->rdma_enabled && cfg->world_size == 6u && eng->comm_mem.loopback_mode == 0u) {
                dref.allreduce_fn         = &kimi::KimiEngine::dspark_allreduce_cb;
                dref.allreduce_user       = eng;
                dref.shortlist_merge_fn   = &kimi::KimiEngine::dspark_shortlist_merge_cb;
                dref.shortlist_merge_user = eng;
                if (eng->opt_dspark_shard_fc) {
                    const uint32_t r = cfg->rank;
                    dref.fc_out_offset     = (r < 2u) ? (r * 1216u) : (2432u + (r - 2u) * 1184u);
                    dref.fc_out_count      = (r < 2u) ? 1216u : 1184u;
                    dref.fc_allgather_fn   = &kimi::KimiEngine::dspark_fc_allgather_cb;
                    dref.fc_allgather_user = eng;
                }
                dref.callbacks_graph_safe = 1u;
            }
            if (dspark_tree_init(&dref, DSPARK_SLIDING_WINDOW, &eng->dspark_ctx) != KIMI_FAST_OK) {
                delete eng;
                return KIMI_FAST_ERR_CUDA;
            }
            eng->dspark_cfg = dspark_tree_default_config();
            eng->dspark_cfg.budget_B    = spec_B;
            eng->dspark_cfg.width_W     = spec_W;
            eng->dspark_cfg.depth_D     = spec_D;
            eng->dspark_cfg.beam_passes = spec_passes;
            eng->dspark_cfg.verify_mode = (eng->sampling_temp > 0.0f) ? DSPARK_VERIFY_GUMBEL_MAX : DSPARK_VERIFY_GREEDY;
            eng->dspark_cfg.temperature = eng->sampling_temp;
            eng->dspark_cfg.seed        = eng->sampling_seed;
            eng->dspark_cfg.adaptive    = eng->opt_spec_adaptive ? 1u : 0u;
        }

        if (!eng->capture_graphs()) {
            delete eng;
            return KIMI_FAST_ERR_CUDA;
        }
        if (eng->sampling_temp > 0.0f && !eng->ensure_gumbel_graphs()) {
            delete eng;
            return KIMI_FAST_ERR_CUDA;
        }
        if (const char* tm = std::getenv("KIMI_FAST_TIMING"); tm && tm[0] == '1') {
            eng->timing_on = true;
            std::fprintf(stderr, "[kimi_fast r%u] v7 init OK: layers=%u, pack_v6=%d, pv7=%d, tp6_moe_dense=%d, dspark=%s(B=%u,W=%u,D=%u,p=%u,dyn_m=%d[%.2f,%.2f]), sam=%d(bypass=%d), T=%.3f, seed=%llu, ctx_cap=%u, comm_v5_fused=%d\n",
                         cfg->rank, eng->num_layers, int(eng->used_pack_v6), int(eng->use_prefill_v7),
                         int(eng->tp6_sharded_moe_dense),
                         eng->dspark_ctx ? "mxfp8" : "off",
                         spec_B, spec_W, spec_D, spec_passes, int(eng->opt_spec_dyn_m),
                         eng->spec_dyn_m4_conf, eng->spec_dyn_m8_conf,
                         int(eng->sam_ctx != nullptr), int(eng->sam_bypass_enabled),
                         eng->sampling_temp, (unsigned long long)eng->sampling_seed, eng->kv_cap, int(eng->rdma_enabled));
        }
    }

    auto* h = new (std::nothrow) KimiFastHandle{eng};
    if (!h) { delete eng; return KIMI_FAST_ERR_OOM; }
    *out_handle = h;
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

namespace {

enum CtrlOp : uint32_t {
    CTRL_PREFILL            = 1u,
    CTRL_VERIFY             = 2u,
    CTRL_COMMIT             = 3u,
    CTRL_SHUTDOWN           = 4u,
    CTRL_SET_SAMPLING       = 5u,
    CTRL_BATCH_ACQUIRE      = 6u,
    CTRL_BATCH_STEP         = 7u,
    CTRL_BATCH_RELEASE      = 8u,
    CTRL_SET_LOGPROBS       = 9u,
    CTRL_BATCH_SET_LOGPROBS = 10u,
};

struct CtrlCmd {
    uint32_t op;
    uint32_t seq_id;
    uint32_t count;
    uint32_t start_pos;
};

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
        if (eng->opt_c1_gpu_sync && eng->d_acc_path && eng->h_pinned_acc_path && count <= KIMI_MAX_DECODE_M &&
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
    if (eng->opt_c1_gpu_sync && eng->d_acc_path && eng->h_pinned_acc_path && count <= KIMI_MAX_DECODE_M &&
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

// Commits Log-Structured Tree-KDA (replays accepted_path onto S_root!) + Conv + ctx_v6 MLA+DSA + DSpark taps!
// `keep_staged=true` preserves staged_*_count & has_pending_tree_commit for exact 256-boundary split-commit!
KimiFastStatus exec_commit_local(kimi::KimiEngine* eng, const uint32_t* accepted_node_indices,
                                 uint32_t count, bool commit_mla_kv,
                                 bool keep_staged = false, bool is_continuation = false,
                                 bool copy_dspark_taps = true,
                                 cudaStream_t commit_st = nullptr) {
    if (!validate_commit_args(eng, accepted_node_indices, count, commit_mla_kv, is_continuation)) {
        return KIMI_FAST_ERR_INVALID_ARG;
    }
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
    if (!eng->upload_step_state_on(cs, st)) return KIMI_FAST_ERR_CUDA;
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
                                 bool sharded_scratch_synced = false) {
    if (eng->cfg.rank == 0u) eng->last_step_logprobs.clear();
    if (out_used_sharded_dyn) *out_used_sharded_dyn = false;
    const uint32_t pos_cap = (scheduler_backed && eng->sharded_kv) ? eng->max_context_tokens : eng->kv_cap;
    const uint32_t rem_pos = (host_state->kv_len < pos_cap) ? (pos_cap - host_state->kv_len) : 0u;
    const uint32_t rem_pre_dsa = (host_state->kv_len < KIMI_IDX_KEEP)
        ? (KIMI_IDX_KEEP - host_state->kv_len) : KIMI_MAX_DECODE_M;
    uint32_t spec_cap = std::min<uint32_t>(eng->dspark_budget_B(), std::min<uint32_t>(rem_pos, rem_pre_dsa));
    if (max_accept_cap > 0u) spec_cap = std::min<uint32_t>(spec_cap, max_accept_cap);
    bool run_dspark_spec = (allow_dspark && eng->graphs_captured && eng->has_dspark_ctx() &&
                            eng->cfg.enable_dspark != 0u && host_state->active_rows == 1u &&
                            spec_cap >= 2u);

    KimiStepState eff_state = *host_state;
    DSparkDraftTree draft_tree{};
    SamFuseStats sam_stats{};
    uint32_t sam_bypassed = 0u;
    const bool is_gumbel = (eng->sampling_temp > 0.0f);
    const uint32_t greedy_flag = is_gumbel ? 0u : 1u;

    if (run_dspark_spec) {
        auto td0 = eng->timing_on ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        const __nv_bfloat16* tap_ptrs[5];
        for (uint32_t ti = 0; ti < 5u; ti++) {
            tap_ptrs[ti] = eng->dspark_acc_taps + uint64_t(ti) * 16ull * KIMI_HIDDEN;
        }
        const uint32_t h_len = static_cast<uint32_t>(std::min<size_t>(eng->session_tokens.size(), 64u));
        const uint32_t* h_tail = (h_len > 0u) ? (eng->session_tokens.data() + eng->session_tokens.size() - h_len) : nullptr;
        static const bool sam_unclamp = []() {
            const char* v = std::getenv("KIMI_FAST_SAM_UNCLAMP");
            return v && v[0] && v[0] != '0';
        }();
        uint32_t sam_cap = eng->opt_spec_dyn_m ? std::min<uint32_t>(spec_cap, 8u) : spec_cap;
        if (sam_unclamp) {
            uint32_t hard_cap = std::min<uint32_t>(12u, std::min<uint32_t>(rem_pos, rem_pre_dsa));
            if (max_accept_cap > 0u) hard_cap = std::min<uint32_t>(hard_cap, max_accept_cap);
            sam_cap = std::max<uint32_t>(spec_cap, hard_cap);
        }
        const bool use_local_sam = (eng->opt_local_sam && !eng->debug_bcast_tree);

        // SAM bypass: run deterministically on all 6 ranks when KIMI_FAST_LOCAL_SAM=1 (0 TCP bcasts!),
        // or broadcast from rank 0 when KIMI_FAST_LOCAL_SAM=0 / KIMI_FAST_DEBUG_BCAST_TREE=1.
        if (eng->sam_ctx && eng->sam_bypass_enabled && h_len > 0u) {
            if (use_local_sam || !eng->has_ctrl || eng->cfg.rank == 0u) {
                KimiFastStatus brc = sam_grace_try_bypass(
                    eng->sam_ctx, h_tail, h_len, host_state->tokens[0], host_state->kv_len,
                    sam_cap, greedy_flag, &draft_tree, &eff_state, &sam_stats, &sam_bypassed);
                if (brc != KIMI_FAST_OK) sam_bypassed = 0u;
                if (sam_bypassed) {
                    if (trim_draft_tree(draft_tree, sam_cap)) {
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
        }

        if (!sam_bypassed) {
            DSparkDraftConfig step_cfg = eng->dspark_cfg;
            step_cfg.budget_B    = spec_cap;
            step_cfg.verify_mode = is_gumbel ? DSPARK_VERIFY_GUMBEL_MAX : DSPARK_VERIFY_GREEDY;
            step_cfg.temperature = eng->sampling_temp;
            step_cfg.seed        = eng->sampling_seed;
            step_cfg.step_pos    = host_state->kv_len;
            step_cfg.adaptive    = eng->opt_spec_adaptive ? 1u : 0u;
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

            // Dynamic budget, draft recycling, and SAM fusion run identically on all 6 ranks when
            // KIMI_FAST_LOCAL_SAM=1 (0 TCP bcasts!), or broadcast from rank 0 otherwise.
            if (use_local_sam || !eng->has_ctrl || eng->cfg.rank == 0u) {
                const uint32_t orig_nodes = draft_tree.num_nodes;
                uint32_t eff_budget = spec_cap;
                bool dyn_trimmed = false;
                if (eng->opt_spec_dyn_m) {
                    const float c0 = draft_tree.step_conf[0];
                    const float c1 = draft_tree.step_conf[1];
                    const float c2 = draft_tree.step_conf[2];
                    const bool has_conf_head = (eng->dspark.conf_w != nullptr);
                    const bool c0_valid = std::isfinite(c0) && c0 >= 0.0f;
                    const bool c1_valid = std::isfinite(c1) && c1 >= 0.0f;
                    const bool c2_valid = std::isfinite(c2) && c2 >= 0.0f;
                    uint32_t dyn_m = 6u;
                    if (has_conf_head && c0_valid) {
                        if (c0 < eng->spec_dyn_m4_conf) {
                            dyn_m = 4u;
                        } else if (eng->spec_dyn_m8_conf < 1.0f && c1_valid && c2_valid &&
                                   (c0 * c1 * c2 >= eng->spec_dyn_m8_conf)) {
                            dyn_m = 8u;
                        }
                    }
                    eff_budget = std::min<uint32_t>(eff_budget, dyn_m);
                    if (trim_draft_tree(draft_tree, eff_budget)) {
                        dyn_trimmed = true;
                    }
                }
                uint32_t recycled = 0u;
                if (eng->has_prev_draft_tree && draft_tree.num_nodes < eff_budget) {
                    recycled = recycle_prev_draft_tree(eng->prev_draft_tree, draft_tree, eff_budget);
                }
                if (eng->sam_ctx && h_len > 0u) {
                    sam_grace_fuse_tree(eng->sam_ctx, h_tail, h_len, eff_budget, greedy_flag,
                                        &draft_tree, &eff_state, &sam_stats);
                }
                if (trim_draft_tree(draft_tree, spec_cap) ||
                    dyn_trimmed || recycled > 0u || draft_tree.num_nodes != orig_nodes) {
                    recompute_expected_accepted(draft_tree);
                    KimiFastStatus ssrc = spec_boost_sync_step_state(&draft_tree, greedy_flag, &eff_state);
                    if (ssrc != KIMI_FAST_OK) return ssrc;
                }
                if (!use_local_sam && eng->has_ctrl) {
                    uint8_t tree_ov = (eng->debug_bcast_tree || dyn_trimmed ||
                                       sam_stats.sam_nodes_added > 0u ||
                                       sam_stats.stitched_nodes > 0u || recycled > 0u ||
                                       draft_tree.num_nodes != orig_nodes) ? 1u : 0u;
                    if (kimi_comm_v5_bcast_ctrl(eng->comm, &tree_ov, sizeof(tree_ov)) == 0) {
                        return KIMI_FAST_ERR_RDMA;
                    }
                    if (tree_ov != 0u &&
                        kimi_comm_v5_bcast_ctrl(eng->comm, &draft_tree, sizeof(draft_tree)) == 0) {
                        return KIMI_FAST_ERR_RDMA;
                    }
                }
            } else {
                uint8_t tree_ov = 0u;
                if (kimi_comm_v5_recv_ctrl(eng->comm, &tree_ov, sizeof(tree_ov)) == 0) {
                    return KIMI_FAST_ERR_RDMA;
                }
                if (tree_ov != 0u) {
                    if (kimi_comm_v5_recv_ctrl(eng->comm, &draft_tree, sizeof(draft_tree)) == 0) {
                        return KIMI_FAST_ERR_RDMA;
                    }
                    KimiFastStatus ssrc = spec_boost_sync_step_state(&draft_tree, greedy_flag, &eff_state);
                    if (ssrc != KIMI_FAST_OK) return ssrc;
                }
            }
        }

        eff_state.seq_id   = host_state->seq_id;
        eff_state.step_seq = host_state->step_seq;
        eng->prev_draft_tree = draft_tree;
        eng->has_prev_draft_tree = true;
        if (out_draft_ms && eng->timing_on) {
            *out_draft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
        }
    }

    if (!validate_tree_topology(eff_state)) {
        return KIMI_FAST_ERR_INVALID_ARG;
    }
    for (uint32_t i = 0; i < eff_state.active_rows; i++) {
        if (eng->graphs_captured && eff_state.positions[i] >= pos_cap) {
            return KIMI_FAST_ERR_INVALID_ARG;
        }
    }
    if (!eng->wait_pending_side_commit(eng->stream_main)) {
        return KIMI_FAST_ERR_CUDA;
    }
    if (!eng->upload_step_state(eff_state)) {
        return KIMI_FAST_ERR_CUDA;
    }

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
        if (is_gumbel && !use_dynamic_dsa && !eng->ensure_gumbel_graphs_synced()) {
            return KIMI_FAST_ERR_CUDA;
        }
        if (eng->timing_on && out_accepted_tokens) cudaEventRecord(eng->ev_t0, eng->stream_main);
        if (use_dynamic_dsa) {
            // Long-context (> 2048): exact ctx_v6 causal Top-2048 DSA (sharded sched_v7 OR replicated pool)!
            KimiFastStatus drc = use_sharded_dyn
                ? kimi::run_dynamic_ctx_v6_sharded_pass_ex(eng, eff_state.seq_id, eff_state, true, sharded_scratch_synced)
                : eng->run_dynamic_ctx_v6_pass(eff_state, true);
            if (drc != KIMI_FAST_OK) return drc;
            eng->last_verify_tap_preproj = eng->dspark_tap_overlap_active_for_pass(true);
            eng->has_pending_tree_commit = true;
        } else {
            cudaGraphExec_t ge = nullptr;
            if (!eng->ensure_static_graph_synced(eff_state.active_rows, use_m1_inplace, is_gumbel, &ge)) {
                return KIMI_FAST_ERR_CUDA;
            }
            bool do_profile = (eng->profile_on && !eng->profile_done && eng->cfg.rank == 0u &&
                               eng->profile_step_cnt == 3u);
            if (eng->profile_on && !eng->profile_done && eng->cfg.rank == 0u) eng->profile_step_cnt++;
            if (do_profile) {
                KimiFastStatus prc = eng->run_profiled_pass(eff_state.active_rows, use_m1_inplace, !use_m1_inplace, !is_gumbel);
                eng->profile_done = true;
                if (prc != KIMI_FAST_OK) return prc;
            } else {
                if (cudaGraphLaunch(ge, eng->stream_main) != cudaSuccess) {
                    return KIMI_FAST_ERR_CUDA;
                }
            }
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
        // v7 Zero-RDMA Sharded FP64 Philox4x32 Gumbel-Max (T > 0, output-identical to no-draft decode)
        // P0 #1 FIX: Philox RNG position MUST be kv_len + depth[i] (NOT positions[i] == kv_len + row_index!)
        // so sibling nodes at depth d share the exact coupled draw for position kv_len + d!
        if (is_gumbel) {
            uint32_t depths[KIMI_MAX_DECODE_M] = {};
            uint64_t rng_pos[KIMI_MAX_DECODE_M] = {};
            depths[0]  = 0u;
            rng_pos[0] = uint64_t(eff_state.kv_len);
            for (uint32_t i = 1u; i < eff_state.active_rows; i++) {
                depths[i]  = depths[uint32_t(eff_state.tree_parent[i])] + 1u;
                rng_pos[i] = uint64_t(eff_state.kv_len) + uint64_t(depths[i]);
            }
            KimiFastStatus grc = eng->apply_gumbel_sampling_if_needed(rng_pos, eff_state.active_rows, eng->stream_main);
            if (grc != KIMI_FAST_OK) return grc;
        }
        if (eng->timing_on && out_accepted_tokens) cudaEventRecord(eng->ev_t1, eng->stream_main);
        if (out_accepted_tokens || run_dspark_spec || top_logprobs > 0u) {
            cudaMemcpyAsync(eng->h_pinned_tokens, eng->d_out_tokens,
                            eff_state.active_rows * sizeof(uint32_t),
                            cudaMemcpyDeviceToHost, eng->stream_main);
        }
    }

    if (run_dspark_spec) {
        if (cudaStreamSynchronize(eng->stream_main) != cudaSuccess) return KIMI_FAST_ERR_CUDA;
        if (eng->comm && kimi_comm_v5_get_error(eng->comm) != COMM_V5_OK) return KIMI_FAST_ERR_RDMA;

        uint32_t acc_draft[KIMI_MAX_DECODE_M] = {};
        uint32_t acc_path[KIMI_MAX_DECODE_M]  = {};
        uint32_t n_draft = 0u, bonus = 0u;
        // Note: h_pinned_tokens already holds exact greedy argmax (T=0) OR exact coupled FP64
        // Philox4x32 Gumbel-Max argmax (T>0) at each tree node's exact abs_pos = kv_len + depth!
        // Matching children against h_pinned_tokens[cur] is output-identical to no-draft target decode.
        KimiFastStatus vrc = dspark_tree_verify_lossless(
            nullptr, eng->h_pinned_tokens, KIMI_VOCAB, &draft_tree,
            DSPARK_VERIFY_GREEDY, 0.0f, 1.0f, 0u, 0ull, host_state->kv_len,
            acc_draft, acc_path, &n_draft, &bonus);
        if (vrc != KIMI_FAST_OK) return vrc;
        uint32_t total_out = n_draft + 1u;
        if (total_out > KIMI_MAX_DECODE_M) total_out = KIMI_MAX_DECODE_M;
        if (max_accept_cap > 0u && total_out > max_accept_cap) {
            total_out = max_accept_cap;
            if (n_draft >= total_out) {
                bonus = acc_draft[total_out - 1u];
                n_draft = total_out - 1u;
            }
        }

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

        // Keep session_tokens + Grace L3 SAM 100% identical across all 6 ranks!
        uint32_t committed_toks[KIMI_MAX_DECODE_M];
        committed_toks[0] = host_state->tokens[0];
        for (uint32_t i = 0; i < n_draft && (i + 1u) < total_out; i++) committed_toks[i + 1u] = acc_draft[i];
        eng->session_tokens.insert(eng->session_tokens.end(), committed_toks, committed_toks + total_out);
        if (eng->sam_ctx) {
            sam_grace_ingest_session(eng->sam_ctx, committed_toks, total_out);
            uint32_t sam_prop = sam_bypassed
                ? ((draft_tree.num_nodes > 1u) ? (draft_tree.num_nodes - 1u) : 0u)
                : (sam_stats.sam_nodes_added + sam_stats.stitched_nodes);
            if (sam_prop > 0u) {
                uint32_t sam_acc = sam_bypassed ? n_draft : std::min<uint32_t>(n_draft, sam_prop);
                sam_grace_observe(eng->sam_ctx, sam_prop, sam_acc);
            }
        }
        if (!sam_bypassed && eng->dspark_ctx && total_out > 0u && total_out <= KIMI_MAX_DECODE_M) {
            uint32_t ttt_toks[KIMI_MAX_DECODE_M];
            for (uint32_t i = 0; i < n_draft && i < KIMI_MAX_DECODE_M; i++) ttt_toks[i] = acc_draft[i];
            if (n_draft < KIMI_MAX_DECODE_M) ttt_toks[n_draft] = bonus;
            dspark_tree_ttt_update_async(eng->dspark_ctx, ttt_toks, total_out, eng->stream_side);
        }

        if (out_acc_path) {
            for (uint32_t i = 0; i < total_out; i++) out_acc_path[i] = acc_path[i];
        }
        if (!defer_spec_commit) {
            KimiFastStatus crc = exec_commit_local(eng, acc_path, total_out, !use_sharded_dyn);
            if (crc != KIMI_FAST_OK) return crc;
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

    if ((out_accepted_tokens && out_num_accepted) || (top_logprobs > 0u && eng->graphs_captured) || out_acc_path) {
        if (cudaStreamSynchronize(eng->stream_main) != cudaSuccess) return KIMI_FAST_ERR_CUDA;
        if (eng->comm && kimi_comm_v5_get_error(eng->comm) != COMM_V5_OK) return KIMI_FAST_ERR_RDMA;
        uint32_t acc = 1u;
        uint32_t path_buf[KIMI_MAX_DECODE_M] = {};
        uint32_t em_toks[KIMI_MAX_DECODE_M] = {};
        uint32_t cur = 0u;
        path_buf[0] = 0u;
        em_toks[0]  = eng->graphs_captured ? eng->h_pinned_tokens[0] : eff_state.tokens[0];
        while (eng->graphs_captured && acc < eff_state.active_rows) {
            const uint32_t pred = em_toks[acc - 1u];
            int32_t match_idx = -1;
            for (uint32_t ci = cur + 1u; ci < eff_state.active_rows; ci++) {
                if (eff_state.tree_parent[ci] == int32_t(cur) && eff_state.tokens[ci] == pred) {
                    match_idx = int32_t(ci);
                    break;
                }
            }
            if (match_idx < 0) break;
            cur = uint32_t(match_idx);
            path_buf[acc] = cur;
            em_toks[acc]  = eng->h_pinned_tokens[cur];
            acc++;
        }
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

KimiFastStatus exec_prefill_local(kimi::KimiEngine* eng, uint32_t seq_id, const uint32_t* tokens,
                                  uint32_t num_tokens, uint32_t start_pos, uint32_t* out_next_token,
                                  uint32_t top_logprobs = 0u) {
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
        eng->session_tokens.clear();
        eng->has_prev_draft_tree = false;
        eng->has_pending_tree_commit = false;
        if (eng->sam_ctx) sam_grace_reset_session(eng->sam_ctx);
    } else if (eng->has_dspark_ctx() && eng->pending_dspark_taps > 0u) {
        // P2 #5: Flush pending DSpark taps from prior external chunk before continuing prefill!
        uint32_t flush_pos = (start_pos >= eng->pending_dspark_taps) ? (start_pos - eng->pending_dspark_taps) : 0u;
        KimiFastStatus frc = eng->flush_pending_dspark_taps(flush_pos, eng->stream_main);
        if (frc != KIMI_FAST_OK) return frc;
    }

    // Track exact prompt history identically across all ranks for Grace L3 SAM!
    eng->session_tokens.insert(eng->session_tokens.end(), tokens, tokens + num_tokens);
    if (eng->sam_ctx) {
        sam_grace_ingest_session(eng->sam_ctx, tokens, num_tokens);
    }

    // Use blazing-fast v7/v5 Chunked Prefill for all real prompts (> 8 tokens)
    // whenever not in loopback mode (comm_v5 prefill owner-reduce requires real mesh or world=1)!
    bool force_micro = eng->opt_prefill_micro;
    bool can_chunk_prefill = (!force_micro && num_tokens > 8u && !(eng->rdma_enabled && eng->comm_mem.loopback_mode != 0u));
#ifdef KIMI_HAS_PREFILL_V7
    if (can_chunk_prefill && eng->use_prefill_v7) {
        auto tp0 = eng->timing_on ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        uint32_t pv7_next = tokens[num_tokens - 1u];
        bool need_head = (out_next_token != nullptr || eng->rdma_enabled || top_logprobs > 0u);
        KimiFastStatus pv7_rc = eng->exec_prefill_v7_all(tokens, num_tokens, start_pos, need_head,
                                                         out_next_token ? &pv7_next : nullptr,
                                                         top_logprobs);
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
    if (can_chunk_prefill) {
        auto tp0 = eng->timing_on ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        uint32_t pos = start_pos;
        uint32_t last_pred = tokens[num_tokens - 1u];
        for (uint32_t off = 0; off < num_tokens; off += kimi::PF_CHUNK_MAX) {
            uint32_t m = std::min<uint32_t>(kimi::PF_CHUNK_MAX, num_tokens - off);
            bool is_last = (off + m >= num_tokens);
            bool need_head = is_last && (out_next_token != nullptr || eng->rdma_enabled || top_logprobs > 0u);
            KimiFastStatus rc = eng->exec_prefill_chunk_v5(tokens + off, m, pos, is_last, need_head,
                                                           is_last ? &last_pred : nullptr,
                                                           is_last ? top_logprobs : 0u);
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

    // Ultra-low-latency micro-prefill path for tiny prompts (<= 8 tokens), loopback tests, or KIMI_FAST_PREFILL_MICRO=1!
    constexpr uint32_t PREFILL_MICRO_MAX = 8u;
    const uint32_t prefill_micro = force_micro ? 1u : PREFILL_MICRO_MAX;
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
            KimiFastStatus rc = eng->run_dynamic_ctx_v6_pass(s, need_head);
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
            if (micro_gumbel && !eng->ensure_gumbel_graphs_synced()) return KIMI_FAST_ERR_CUDA;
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
        if (want_pred_r0) {
            cudaMemcpyAsync(eng->h_pinned_tokens, eng->d_out_tokens, m * sizeof(uint32_t),
                            cudaMemcpyDeviceToHost, eng->stream_main);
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
    const uint32_t n_prompt = uint32_t(m.prompt_tokens.size());
    if (n_prompt < eng->nvme_min_prompt_toks) return;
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

    std::vector<uint32_t> host_pages(new_blocks, SCHED_INVALID_SLOT);
    uint32_t np = 0u;
    if (sched_v7_get_seq_pages_host(eng->sched, sid, host_pages.data(), new_blocks, &np) != SCHED_OK ||
        np < new_blocks) {
        return;
    }

    eng->nvme_stage_kv.resize(plan.local_total_page_bytes);
    eng->nvme_stage_kda.resize(plan.kda_slot_bytes);

    NvmeBlockKey parent{0ull, 0ull};
    for (uint32_t b = 0u; b < new_blocks; b++) {
        const uint32_t* tok = m.prompt_tokens.data() + size_t(b) * SCHED_PAGE_TOKENS;
        NvmeBlockKey key = nvme_cache_chain_key(parent, tok, eng->nvme_env_fingerprint, 0ull);
        if (b >= m.nvme_spilled_blocks) {
            const uint32_t gpage = host_pages[b];
            if (gpage == SCHED_INVALID_SLOT || (gpage % world) != (b % world)) break;
            const bool is_owner = ((b % world) == sched_rank);
            const bool is_tip   = (b + 1u == new_blocks);
            bool copy_ok = true;
            if (is_owner) {
                const uint32_t lp = gpage / world;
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
                eng->nvme_cache, parent, key, tok, 0ull,
                is_owner ? eng->nvme_stage_kv.data() : nullptr,
                is_owner ? plan.local_total_page_bytes : 0u,
                is_tip ? eng->nvme_stage_kda.data() : nullptr,
                is_tip ? plan.kda_slot_bytes : 0u);
            m.nvme_spilled_blocks = b + 1u;
        }
        parent = key;
    }
}

int32_t exec_batch_acquire_local(
    kimi::KimiEngine* eng,
    const uint32_t* prompt_tokens, uint32_t n_prompt,
    uint64_t seed, float temp, float top_p, uint32_t max_tokens,
    uint32_t* out_seq_id, uint32_t* out_prefix_hit_tokens)
{
    if (!eng || !eng->sched) return KIMI_BATCH_ERR_STATE;
    if (eng->has_ctrl) {
        if (cudaStreamSynchronize(eng->stream_main) != cudaSuccess) return KIMI_BATCH_ERR_CUDA;
        sched_v7_reclaim_retired_slots(eng->sched, sched_v7_current_epoch(eng->sched));
    }

    // Opt-in 6-rank lockstep L2 NVMe prefix restore into L1 RAM radix cache
    if (eng->nvme_cache && n_prompt >= eng->nvme_min_prompt_toks) {
        const uint32_t raw_blks = (n_prompt - 1u) >> SCHED_PAGE_SHIFT;
        const uint32_t max_blks = std::min<uint32_t>(raw_blks, eng->max_seq_pages);
        const uint32_t l1_blks  = sched_v7_prefix_cache_probe_blocks(eng->sched, prompt_tokens, n_prompt);
        if (max_blks > l1_blks) {
            std::vector<uint8_t> has_kda(max_blks, 0u);
            uint32_t local_tot = 0u;
            nvme_cache_probe_prefix(
                eng->nvme_cache, prompt_tokens, n_prompt, 0ull,
                &local_tot, has_kda.data(), max_blks);
            const size_t bm_bytes = (max_blks + 7u) >> 3u;
            std::vector<uint8_t> local_bm(bm_bytes, 0u), agreed_bm(bm_bytes, 0u);
            for (uint32_t b = l1_blks; b < local_tot && b < max_blks; b++) {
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
            for (uint32_t b = max_blks; b > l1_blks; b--) {
                if (agreed_bm[(b - 1u) >> 3u] & uint8_t(1u << ((b - 1u) & 7u))) {
                    agreed_end = b;
                    break;
                }
            }
            if (agreed_end > l1_blks) {
                const uint32_t n_res = agreed_end - l1_blks;
                std::vector<uint32_t> pages(n_res, SCHED_INVALID_SLOT);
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
                uint8_t local_ok  = (mla_slab && dsa_slab && bnd_slab && kda_st && kda_cv &&
                                     (st_b + cv_b == plan.kda_slot_bytes) &&
                                     sched_v7_prefix_cache_prepare_restore(
                                         eng->sched, l1_blks, agreed_end, pages.data(), &kda_slot) == SCHED_OK)
                                        ? 1u : 0u;
                if (local_ok) {
                    eng->nvme_stage_kv.resize(plan.local_total_page_bytes);
                    eng->nvme_stage_kda.resize(plan.kda_slot_bytes);
                }
                // Compute chained keys [0..agreed_end-1] and read+CRC-verify [l1_blks..agreed_end-1]
                // (non-tip blocks pass kda_buf=nullptr, kda_cap=0 -> full CRC32C still verified!)
                NvmeBlockKey parent{0ull, 0ull};
                for (uint32_t b = 0u; b < agreed_end && local_ok; b++) {
                    const uint32_t* tok = prompt_tokens + size_t(b) * SCHED_PAGE_TOKENS;
                    NvmeBlockKey key = nvme_cache_chain_key(parent, tok, eng->nvme_env_fingerprint, 0ull);
                    parent = key;
                    if (b < l1_blks) continue;
                    const bool is_owner = ((b % world) == sched_rank);
                    const bool is_tip   = (b + 1u == agreed_end);
                    size_t got_kv = 0u, got_kda = 0u;
                    int rc = nvme_cache_read_block(
                        eng->nvme_cache, key, tok, 0ull,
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
                        const uint32_t lp = pages[b - l1_blks] / world;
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
                    if ((is_owner || is_tip) && cudaStreamSynchronize(eng->stream_main) != cudaSuccess) {
                        local_ok = 0u;
                        break;
                    }
                }
                if (local_ok && cudaStreamSynchronize(eng->stream_main) != cudaSuccess) local_ok = 0u;
                uint8_t all_ok = local_ok;
                if (eng->has_ctrl &&
                    !kimi_comm_v5_ctrl_allreduce_and_bytes(eng->comm, &local_ok, &all_ok, 1u)) {
                    sched_v7_prefix_cache_abort_restore(eng->sched, n_res, pages.data(), kda_slot);
                    return KIMI_BATCH_ERR_RDMA;
                }
                if (all_ok) {
                    if (sched_v7_prefix_cache_commit_restore(
                            eng->sched, prompt_tokens, l1_blks, agreed_end, pages.data(), kda_slot) != SCHED_OK) {
                        sched_v7_prefix_cache_abort_restore(eng->sched, n_res, pages.data(), kda_slot);
                    }
                } else {
                    sched_v7_prefix_cache_abort_restore(eng->sched, n_res, pages.data(), kda_slot);
                }
            }
        }
    }

    uint32_t sid = SCHED_INVALID_SEQ;
    SchedPrefixMatch pm{};
    SchedStatus st = sched_v7_seq_create(
        eng->sched, prompt_tokens, n_prompt, max_tokens, seed, 1u, &sid, &pm);
    int32_t local_rc = (st == SCHED_OK) ? KIMI_BATCH_OK
                     : ((st == SCHED_ERR_ADMISSION) ? KIMI_BATCH_ERR_ADMISSION : int32_t(st));

    // P0 #3: Cross-rank lockstep AcquireDigest + reverse ACK (fails closed on ANY rank mismatch!)
    if (eng->has_ctrl) {
        struct AcquireDigest {
            int32_t  rc;
            uint32_t seq_id;
            uint32_t prefix_hit;
            uint32_t reserved;
        };
        AcquireDigest local_ad{
            local_rc,
            (local_rc == KIMI_BATCH_OK) ? sid : SCHED_INVALID_SEQ,
            (local_rc == KIMI_BATCH_OK) ? pm.matched_tokens : 0u,
            0u
        };
        if (eng->cfg.rank == 0u) {
            if (kimi_comm_v5_bcast_ctrl(eng->comm, &local_ad, sizeof(local_ad)) == 0 ||
                kimi_comm_v5_ctrl_ack(eng->comm, 0u) == 0) {
                std::fprintf(stderr, "[kimi_fast r0] CTRL_BATCH_ACQUIRE digest rejected by follower!\n");
                return KIMI_BATCH_ERR_STATE;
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
    if (local_rc != KIMI_BATCH_OK) return local_rc;
    // sched_v7_seq_create zeros fresh kda_root_slot on stream 0; sync stream 0 before
    // non-blocking eng->stream_main reads the slot (eliminates cross-stream WAR/RAW race!).
    if (pm.matched_tokens == 0u) {
        if (cudaStreamSynchronize(0) != cudaSuccess) return KIMI_BATCH_ERR_CUDA;
    }

    auto& m = eng->batch_seqs[sid];
    m = kimi::BatchSeqMeta{};
    m.active            = true;
    m.seq_id            = sid;
    m.temp              = temp;
    m.top_p             = top_p;
    m.seed              = seed;
    m.max_tokens        = max_tokens;
    m.generated         = 0u;
    m.prefix_hit_tokens = pm.matched_tokens;
    m.prefill_pos       = pm.matched_tokens;
    m.in_decode         = false;
    m.dspark_slot        = -1;
    m.dspark_kv_min_pos  = pm.matched_tokens;
    m.dspark_kv_len      = pm.matched_tokens;
    m.dspark_pending_n   = 0u;
    m.dspark_pending_pos = pm.matched_tokens;
    m.prompt_tokens.assign(prompt_tokens, prompt_tokens + n_prompt);
    m.all_tokens.assign(prompt_tokens, prompt_tokens + n_prompt);

    if (out_seq_id) *out_seq_id = sid;
    if (out_prefix_hit_tokens) *out_prefix_hit_tokens = pm.matched_tokens;
    return KIMI_BATCH_OK;
}

// Non-destructive cross-rank agreement for operations that may return recoverable KIMI_BATCH_ERR_ADMISSION.
// Uses ctrl_allreduce_and_bytes (never closes ctrl_fds on unanimous OK or unanimous ADMISSION) and
// falls through to fatal sync_ctrl_status only on hard errors or cross-rank disagreement.
int32_t agree_recoverable_status(kimi::KimiEngine* eng, int32_t local_rc) {
    if (!eng || !eng->has_ctrl) return local_rc;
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

// Fast-path C=1 Prefill (prefill_v7 / sharded_v8 + exact 256-tok Radix Prefix Cache registration!)
int32_t exec_batch_c1_fast_prefill(kimi::KimiEngine* eng, uint32_t sid, KimiBatchSeqResult* out_res) {
    auto map_sched_err = [](SchedStatus st) -> int32_t {
        if (st == SCHED_OK) return KIMI_BATCH_OK;
        if (st == SCHED_ERR_ADMISSION) return KIMI_BATCH_ERR_ADMISSION;
        if (st == SCHED_ERR_OOM) return KIMI_BATCH_ERR_OOM;
        if (st == SCHED_ERR_CUDA) return KIMI_BATCH_ERR_CUDA;
        return KIMI_BATCH_ERR_STATE;
    };
    auto& m = eng->batch_seqs[sid];
    {
        int32_t frc = eng->flush_c1_mirror_to_sched(eng->stream_main);
        frc = agree_recoverable_status(eng, frc);
        if (frc != KIMI_BATCH_OK) return frc;
    }
    eng->invalidate_dspark_prime();
    SchedSeqInfo info{};
    if (sched_v7_seq_info(eng->sched, sid, &info) != SCHED_OK) return KIMI_BATCH_ERR_STATE;

    eng->sampling_temp = m.temp;
    eng->sampling_seed = m.seed;

    const uint32_t n_prompt         = uint32_t(m.prompt_tokens.size());
    const uint32_t init_prefill_pos = m.prefill_pos;
    // Note: a sequence may also enter C=1 mid-prefill (init_prefill_pos > 0, prefix_hit_tokens == 0)
    // after a concurrent C>=2 peer finishes; under sharded_kv, only fresh pos==0 or <=2K prompts can
    // use the replicated ctx_pools prefill path safely!
    const bool use_ctx_pf_whole = !eng->sharded_kv ||
                                  (init_prefill_pos == 0u && n_prompt <= eng->kv_cap) ||
                                  (n_prompt <= KIMI_IDX_KEEP);

    // Restore cached 256-token prefix blocks (exact KDA checkpoint + optional <=2K MLA pages) if hit!
    if (m.prefill_pos > 0u) {
        if (!eng->sync_kda_slot_to_engine(info.kda_root_slot, eng->stream_main)) {
            return KIMI_BATCH_ERR_CUDA;
        }
        if (use_ctx_pf_whole) {
            if (eng->sharded_kv) {
                int32_t arc = eng->ensure_batch_arena_ready(false) ? KIMI_BATCH_OK : KIMI_BATCH_ERR_OOM;
                if (eng->has_ctrl) arc = eng->sync_ctrl_status(arc);
                if (arc != KIMI_BATCH_OK) return arc;
            }
            if (!eng->sync_sched_pages_to_ctx_pools(sid, m.prefill_pos, eng->stream_main)) {
                return KIMI_BATCH_ERR_CUDA;
            }
        }
        if (eng->has_dspark_ctx()) {
            eng->reset_dspark_ctx();
            if (eng->dspark_ctx) dspark_tree_set_kv_min_pos(eng->dspark_ctx, m.prefill_pos);
        }
        eng->session_tokens.assign(m.prompt_tokens.begin(), m.prompt_tokens.begin() + m.prefill_pos);
        eng->has_prev_draft_tree = false;
        eng->has_pending_tree_commit = false;
        if (eng->sam_ctx) {
            sam_grace_reset_session(eng->sam_ctx);
            sam_grace_ingest_session(eng->sam_ctx, m.prompt_tokens.data(), m.prefill_pos);
        }
    }

    uint32_t max_pf_chunk = eng->use_prefill_v7 ? eng->pf_v7_chunk_m : kimi::PF_CHUNK_MAX;
#ifdef KIMI_HAS_PREFILL_V7
    if (eng->use_prefill_v7 && eng->pf_v7_ws.initialized) {
        max_pf_chunk = eng->pf_v7_ws.cfg.max_chunk_m;
    }
#endif
    uint32_t tok0 = 0u;
    const uint32_t ctx_pf_limit = eng->sharded_kv ? std::min<uint32_t>(n_prompt, eng->kv_cap) : n_prompt;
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

    const bool near_tail_ckpt  = kimi::engine_env_flag("KIMI_FAST_NEAR_TAIL_CKPT", true);
    const uint32_t end_aligned = n_prompt & ~(SCHED_PAGE_TOKENS - 1u);
    auto apply_near_tail_cap = [&](uint32_t& chunk) {
        if (near_tail_ckpt && n_prompt >= 32768u && end_aligned >= 32768u &&
            m.prefill_pos < (end_aligned - SCHED_PAGE_TOKENS) &&
            (m.prefill_pos + chunk) >= end_aligned) {
            chunk = (end_aligned - SCHED_PAGE_TOKENS) - m.prefill_pos;
        }
    };

    while (m.prefill_pos < n_prompt) {
        const bool can_ctx_pf = !eng->sharded_kv ||
            (init_prefill_pos == 0u && m.prefill_pos < ctx_pf_limit) ||
            (n_prompt <= KIMI_IDX_KEEP);
        if (can_ctx_pf) {
            uint32_t rem   = ctx_pf_limit - m.prefill_pos;
            uint32_t chunk = rem;
            if (rem >= SCHED_PAGE_TOKENS) {
                uint32_t cap = std::min<uint32_t>(rem, max_pf_chunk);
                uint32_t aligned_end = (m.prefill_pos + cap) & ~(SCHED_PAGE_TOKENS - 1u);
                if (aligned_end > m.prefill_pos) {
                    chunk = aligned_end - m.prefill_pos;
                } else {
                    uint32_t to_blk = SCHED_PAGE_TOKENS - (m.prefill_pos & (SCHED_PAGE_TOKENS - 1u));
                    chunk = std::min<uint32_t>(rem, to_blk);
                }
            }
            apply_near_tail_cap(chunk);
            bool is_final = (m.prefill_pos + chunk >= n_prompt);

            // P0 #4: Pre-ensure lazy prefill workspace + cross-rank agreement BEFORE scheduler reserve/forward!
            {
                int32_t ws_rc = KIMI_BATCH_OK;
                if (chunk > 8u && !(eng->rdma_enabled && eng->comm_mem.loopback_mode != 0u)) {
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
                if (ws_rc != KIMI_BATCH_OK) return ws_rc;
            }

            if (!sync_retired_if_ctrl()) return KIMI_BATCH_ERR_CUDA;
            uint32_t kda_sync_slot = SCHED_INVALID_SLOT;
            uint32_t need_kda_sync = 0u;
            const uint32_t end_pos    = m.prefill_pos + chunk;
            const uint32_t reg_prefix = ((end_pos & (SCHED_PAGE_TOKENS - 1u)) == 0u) ? 1u : 0u;
            {
                // Always reserve writable KDA root & check KDA slot admission upfront (even when C1_GPU_SYNC=0).
                int32_t prep_rc = KIMI_BATCH_OK;
                if (!eng->opt_c1_gpu_sync && !eng->opt_inplace_kda_batch) {
                    SchedMemUsage mu{};
                    sched_v7_get_mem_usage(eng->sched, &mu);
                    uint32_t fk = (mu.kda_slots_total > mu.kda_slots_used) ? (mu.kda_slots_total - mu.kda_slots_used) : 0u;
                    if (fk < 1u) {
                        sched_v7_prefix_cache_evict_lru(eng->sched, 1ull << 30);
                        sched_v7_reclaim_retired_slots(eng->sched, sched_v7_current_epoch(eng->sched));
                        sched_v7_get_mem_usage(eng->sched, &mu);
                        fk = (mu.kda_slots_total > mu.kda_slots_used) ? (mu.kda_slots_total - mu.kda_slots_used) : 0u;
                    }
                    if (fk < 1u) prep_rc = KIMI_BATCH_ERR_ADMISSION;
                }
                if (prep_rc == KIMI_BATCH_OK) {
                    SchedStatus pst = sched_v7_c1_prepare_step(
                        eng->sched, sid, end_pos, 1u, 1u,
                        eng->opt_c1_gpu_sync ? &kda_sync_slot : nullptr,
                        eng->opt_c1_gpu_sync ? &need_kda_sync : nullptr,
                        eng->stream_main);
                    prep_rc = map_sched_err(pst);
                }
                prep_rc = agree_recoverable_status(eng, prep_rc);
                if (prep_rc != KIMI_BATCH_OK) return prep_rc;
            }

            KimiFastStatus prc = exec_prefill_local(
                eng, sid, m.prompt_tokens.data() + m.prefill_pos, chunk, m.prefill_pos,
                is_final ? &tok0 : nullptr, is_final ? m.top_logprobs : 0u);
            if (prc != KIMI_FAST_OK) return int32_t(prc);

            if (eng->opt_c1_gpu_sync) {
                if (!eng->sync_ctx_pools_range_to_sched(sid, m.prefill_pos, chunk, eng->stream_main)) {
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
                if (fst != SCHED_OK) return map_sched_err(fst);
                if (reg_prefix != 0u) {
                    spill_prefill_blocks_to_nvme(eng, sid, m, end_pos, kda_sync_slot);
                }
            } else {
                uint32_t pos_left = chunk;
                uint32_t cur_p    = m.prefill_pos;
                while (pos_left > 0u) {
                    if (eng->has_ctrl) {
                        if (cudaStreamSynchronize(eng->stream_main) != cudaSuccess) return KIMI_BATCH_ERR_CUDA;
                        sched_v7_reclaim_retired_slots(eng->sched, sched_v7_current_epoch(eng->sched));
                    }
                    uint32_t step_c = std::min<uint32_t>(pos_left, SCHED_MAX_BATCH_ROWS);
                    BatchedStepDescriptor sb{};
                    if (sched_v7_build_batch_active(eng->sched, &sid, 1u, nullptr, nullptr, nullptr, step_c, 0.7f, &sb, eng->stream_main) != SCHED_OK ||
                        sb.num_seqs == 0u) {
                        return KIMI_BATCH_ERR_STATE;
                    }
                    uint32_t take = sb.seqs[0].row_count;
                    if (!eng->sync_ctx_pools_range_to_sched(sid, cur_p, take, eng->stream_main)) {
                        return KIMI_BATCH_ERR_CUDA;
                    }
                    uint32_t target_kda_slot = sb.rows[sb.num_rows - 1u].kda_out_slot;
                    bool at_chunk_end = (take == pos_left);
                    if (at_chunk_end) {
                        if (!eng->sync_engine_to_kda_slot(target_kda_slot, eng->stream_main)) {
                            return KIMI_BATCH_ERR_CUDA;
                        }
                    }
                    uint32_t reg_p = (at_chunk_end && ((cur_p + take) & (SCHED_PAGE_TOKENS - 1u)) == 0u) ? 1u : 0u;
                    if (cudaGetLastError() != cudaSuccess) return KIMI_BATCH_ERR_CUDA;
                    if (reg_p != 0u) {
                        if (cudaStreamSynchronize(eng->stream_main) != cudaSuccess) return KIMI_BATCH_ERR_CUDA;
                        if (eng->comm && kimi_comm_v5_get_error(eng->comm) != COMM_V5_OK) return KIMI_BATCH_ERR_RDMA;
                    }
                    SchedSeqCommitReq cm{};
                    cm.seq_id         = sid;
                    cm.accepted_count = take;
                    for (uint32_t k = 0u; k < cm.accepted_count; k++) {
                        cm.accepted_rows[k]   = sb.seqs[0].row_start + k;
                        cm.accepted_tokens[k] = sb.rows[sb.seqs[0].row_start + k].token_id;
                    }
                    cm.winning_kda_slot = target_kda_slot;
                    cm.bonus_token      = (is_final && at_chunk_end) ? tok0 : 0u;
                    if (sched_v7_commit_batch(eng->sched, &sb, &cm, 1u, reg_p, eng->stream_main) != SCHED_OK) {
                        return KIMI_BATCH_ERR_STATE;
                    }
                    if (reg_p != 0u) {
                        spill_prefill_blocks_to_nvme(eng, sid, m, cur_p + take, target_kda_slot);
                    }
                    cur_p    += take;
                    pos_left -= take;
                }
            }
            m.prefill_pos += chunk;
        } else {
            // Sharded >4K suffix or prefix-hit >2K: unified prefill_v7 (M <= pf_v7_chunk_m) directly on sched_v7!
            uint32_t rem = n_prompt - m.prefill_pos;
#ifdef KIMI_HAS_PREFILL_V7
            const bool sh_use_v7 = eng->use_prefill_v7 && eng->opt_sharded_pf_v8 && eng->opt_sharded_pf_v7;
#else
            const bool sh_use_v7 = false;
#endif
            const uint32_t sh_max_chunk = sh_use_v7 ? eng->pf_v7_chunk_m : 256u;
            uint32_t chunk = std::min<uint32_t>(rem, sh_max_chunk);
            if (rem >= SCHED_PAGE_TOKENS) {
                uint32_t to_blk = SCHED_PAGE_TOKENS - (m.prefill_pos & (SCHED_PAGE_TOKENS - 1u));
                if (to_blk < SCHED_PAGE_TOKENS) {
                    chunk = std::min<uint32_t>(rem, to_blk);
                } else {
                    chunk = (chunk / SCHED_PAGE_TOKENS) * SCHED_PAGE_TOKENS;
                    if (chunk == 0u) chunk = std::min<uint32_t>(rem, SCHED_PAGE_TOKENS);
                }
            }
            apply_near_tail_cap(chunk);
            bool is_final = (m.prefill_pos + chunk >= n_prompt);
            const uint32_t end_pos = m.prefill_pos + chunk;
            const uint32_t reg_prefix = ((end_pos & (SCHED_PAGE_TOKENS - 1u)) == 0u) ? 1u : 0u;

            // P0 #4: Pre-ensure workspace + batch_arena + DSA scratch BEFORE reserving pages/slots!
            {
                int32_t ws_rc = KIMI_BATCH_OK;
                uint32_t pre_pf_need_cap = 0u;
                const uint32_t n_lp_e = (end_pos + SCHED_PAGE_TOKENS - 1u) >> SCHED_PAGE_SHIFT;
                bool ws_ok = false;
#ifdef KIMI_HAS_PREFILL_V7
                if (sh_use_v7) {
                    ws_ok = eng->ensure_pf_v7_ws();
                } else
#endif
                {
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
            }

            if (!sync_retired_if_ctrl()) return KIMI_BATCH_ERR_CUDA;
            uint32_t kda_sync_slot = SCHED_INVALID_SLOT;
            uint32_t need_kda_sync = 0u;
            {
                SchedStatus pst = sched_v7_c1_prepare_step(
                    eng->sched, sid, end_pos, 1u, 1u,
                    &kda_sync_slot, &need_kda_sync, eng->stream_main);
                int32_t prep_rc = agree_recoverable_status(eng, map_sched_err(pst));
                if (prep_rc != KIMI_BATCH_OK) return prep_rc;
            }

            KimiFastStatus src = eng->exec_prefill_sharded_v8(
                sid, m.prompt_tokens.data() + m.prefill_pos, chunk, m.prefill_pos,
                is_final, is_final, is_final ? &tok0 : nullptr, is_final ? m.top_logprobs : 0u);
            if (src != KIMI_FAST_OK) return int32_t(src);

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
            if (fst != SCHED_OK) return map_sched_err(fst);
            if (reg_prefix != 0u) {
                spill_prefill_blocks_to_nvme(eng, sid, m, end_pos, kda_sync_slot);
            }
            m.prefill_pos += chunk;
        }
    }

    m.in_decode        = true;
    m.next_input_token = tok0;
    m.generated       += 1u;
    m.all_tokens.push_back(tok0);
    if (m.top_logprobs > 0u && eng->cfg.rank == 0u) {
        m.last_logprobs = std::move(eng->last_step_logprobs);
        eng->last_step_logprobs.clear();
    } else {
        m.last_logprobs.clear();
    }
    eng->c1_mirror_seq_id = sid;
    if ((init_prefill_pos == 0u && eng->has_dspark_ctx()) ||
        (init_prefill_pos > 0u && eng->dspark_ctx != nullptr)) {
        eng->dspark_primed_seq_id = sid;
        eng->dspark_primed_kv_len = n_prompt;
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

// Fast-path C=1 Speculative Decode (full v8 DSpark + Grace L3 SAM + CUDA Graph / Sharded >2K!)
int32_t exec_batch_c1_fast_decode(kimi::KimiEngine* eng, uint32_t sid, KimiBatchSeqResult* out_res) {
    auto map_sched_err = [](SchedStatus st) -> int32_t {
        if (st == SCHED_OK) return KIMI_BATCH_OK;
        if (st == SCHED_ERR_ADMISSION) return KIMI_BATCH_ERR_ADMISSION;
        if (st == SCHED_ERR_OOM) return KIMI_BATCH_ERR_OOM;
        if (st == SCHED_ERR_CUDA) return KIMI_BATCH_ERR_CUDA;
        return KIMI_BATCH_ERR_STATE;
    };
    auto& m = eng->batch_seqs[sid];
    const bool switched_seq = (eng->c1_mirror_seq_id != sid);
    if (switched_seq) {
        int32_t frc = eng->flush_c1_mirror_to_sched(eng->stream_main);
        if (eng->has_ctrl) frc = eng->sync_ctrl_status(frc);
        if (frc != KIMI_BATCH_OK) return frc;
    }
    SchedSeqInfo info{};
    if (sched_v7_seq_info(eng->sched, sid, &info) != SCHED_OK) return KIMI_BATCH_ERR_STATE;

    if (eng->c1_mirror_seq_id != sid) {
        eng->invalidate_dspark_prime();
        if (m.dspark_slot >= 0) {
            eng->free_dspark_slot(m.dspark_slot);
            m.dspark_pending_n = 0u;
        }
        if (!eng->sync_kda_slot_to_engine(info.kda_root_slot, eng->stream_main)) {
            return KIMI_BATCH_ERR_CUDA;
        }
        if (!eng->sharded_kv || info.committed_pos <= KIMI_IDX_KEEP) {
            if (eng->sharded_kv) {
                int32_t arc = eng->ensure_batch_arena_ready(false) ? KIMI_BATCH_OK : KIMI_BATCH_ERR_OOM;
                if (eng->has_ctrl) arc = eng->sync_ctrl_status(arc);
                if (arc != KIMI_BATCH_OK) return arc;
            }
            if (!eng->sync_sched_pages_to_ctx_pools(sid, info.committed_pos, eng->stream_main)) {
                return KIMI_BATCH_ERR_CUDA;
            }
        }
        if (eng->has_dspark_ctx()) {
            eng->reset_dspark_ctx();
            if (eng->dspark_ctx) dspark_tree_set_kv_min_pos(eng->dspark_ctx, m.prefill_pos);
        }
        eng->session_tokens = m.all_tokens;
        eng->has_prev_draft_tree = false;
        eng->has_pending_tree_commit = false;
        if (eng->sam_ctx) {
            sam_grace_reset_session(eng->sam_ctx);
            if (!m.all_tokens.empty()) {
                sam_grace_ingest_session(eng->sam_ctx, m.all_tokens.data(), uint32_t(m.all_tokens.size()));
            }
        }
        eng->c1_mirror_seq_id = sid;
    }

    const uint32_t prev_pos = info.committed_pos;
    const uint32_t pos_cap  = eng->sharded_kv ? eng->max_context_tokens : eng->kv_cap;
    if (prev_pos >= pos_cap) return KIMI_BATCH_ERR_ADMISSION;

    const bool allow_dspark = (eng->dspark_primed_seq_id == sid && eng->dspark_primed_kv_len == prev_pos);
    const uint32_t k_to_blk = SCHED_PAGE_TOKENS - (prev_pos & (SCHED_PAGE_TOKENS - 1u));
    const uint32_t rem_gen  = (m.max_tokens > 0u && m.generated < m.max_tokens)
                                  ? (m.max_tokens - m.generated)
                                  : 0u;
    const uint32_t pre_dsa_rem = (prev_pos < KIMI_IDX_KEEP) ? (KIMI_IDX_KEEP - prev_pos) : KIMI_MAX_DECODE_M;
    const uint32_t rem_to_cap  = (pos_cap > prev_pos) ? (pos_cap - prev_pos) : 0u;
    const bool allow_dspark_step = allow_dspark && eng->graphs_captured && eng->has_dspark_ctx() &&
                                   eng->cfg.enable_dspark != 0u && (rem_to_cap >= 1u);

    // P0 #3 & #4: Reserve KV pages + writable KDA root + sharded dynamic arena BEFORE executing in-place KDA!
    uint32_t step_accept_cap = (allow_dspark_step && pre_dsa_rem >= 2u && rem_to_cap >= 2u) ? KIMI_MAX_DECODE_M : 1u;
    if (rem_gen > 0u && step_accept_cap > rem_gen) step_accept_cap = rem_gen;
    if (step_accept_cap > rem_to_cap) step_accept_cap = rem_to_cap;
    if (prev_pos < KIMI_IDX_KEEP && step_accept_cap > pre_dsa_rem) step_accept_cap = pre_dsa_rem;
    if (step_accept_cap == 0u) return KIMI_BATCH_ERR_ADMISSION;

    // Deterministic cross-rank gate for the pre-step 3-hop TCP sync_ctrl_status barrier.
    // Every input below is proven rank-identical (StartupDigest + CTRL_BATCH_STEP + deterministic
    // token commits). When det_need_ctrl_sync == false:
    //   1) opt_c1_gpu_sync == true (no LRU eviction / no unconditional KDA CoW path),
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
    const bool sharded_dyn_step =
        (eng->sharded_kv && eng->rdma_enabled && eng->graphs_captured &&
         !eng->ctx_pools.empty() && ((prev_pos + KIMI_MAX_DECODE_M) > KIMI_IDX_KEEP));
    const bool base_need_ctrl_sync =
        !eng->opt_skip_ctrl_sync ||
        !eng->opt_c1_gpu_sync ||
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
                if (eng->has_ctrl && eng->comm) kimi_comm_v5_inject_error(eng->comm, COMM_V5_ERR_STOPPED);
                std::fprintf(stderr, "[kimi_fast r%u] C1 steady-state incomplete page map (sid=%u np=%u < n_lp=%u)\n",
                             eng->cfg.rank, sid, np, n_lp_dsa);
                return KIMI_BATCH_ERR_STATE;
            }
            uint32_t rk_pages[8] = {};
            for (uint32_t i = 0u; i < n_lp_dsa; i++) {
                uint32_t gp = eng->batch_arena.tmp_pages_buf[i];
                if (gp == SCHED_INVALID_SLOT) {
                    if (eng->has_ctrl && eng->comm) kimi_comm_v5_inject_error(eng->comm, COMM_V5_ERR_STOPPED);
                    std::fprintf(stderr, "[kimi_fast r%u] C1 steady-state invalid page slot at lp=%u (sid=%u)\n",
                                 eng->cfg.rank, i, sid);
                    return KIMI_BATCH_ERR_STATE;
                }
                rk_pages[gp % kv_w]++;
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
    const bool det_need_ctrl_sync = base_need_ctrl_sync || sharded_need_scr_sync;

    {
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
        if (pre_rc == KIMI_BATCH_OK && (k_to_blk <= step_accept_cap || !allow_dspark_step)) {
            if (!eng->wait_pending_side_commit(eng->stream_main)) {
                pre_rc = KIMI_BATCH_ERR_CUDA;
            }
        }

        if (pre_rc == KIMI_BATCH_OK && eng->opt_c1_gpu_sync) {
            auto try_reserve = [&](uint32_t cap) -> SchedStatus {
                uint32_t kslot = SCHED_INVALID_SLOT, need_k = 0u;
                return sched_v7_c1_prepare_step(
                    eng->sched, sid, prev_pos + cap, 0u,
                    (k_to_blk <= cap) ? 1u : 0u,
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
        } else if (pre_rc == KIMI_BATCH_OK) {
            uint32_t need_pages = ((prev_pos + step_accept_cap) > info.num_kv_pages * SCHED_PAGE_TOKENS) ? 1u : 0u;
            const uint32_t max_ephemeral = (mu.kda_slots_total > 1u) ? (mu.kda_slots_total - 1u) : 1u;
            uint32_t need_kda = (step_accept_cap > 1u)
                ? std::min<uint32_t>(step_accept_cap + 1u, max_ephemeral)
                : (eng->opt_inplace_kda_batch ? 0u : 1u);
            auto has_room = [&](uint32_t np, uint32_t nk) {
                uint32_t fp = (mu.kv_pages_total > mu.kv_pages_used) ? (mu.kv_pages_total - mu.kv_pages_used) : 0u;
                uint32_t fk = (mu.kda_slots_total > mu.kda_slots_used) ? (mu.kda_slots_total - mu.kda_slots_used) : 0u;
                return (fp >= np && fk >= nk);
            };
            if (!has_room(need_pages, need_kda)) {
                sched_v7_prefix_cache_evict_lru(eng->sched, 1ull << 30);
                sched_v7_reclaim_retired_slots(eng->sched, sched_v7_current_epoch(eng->sched));
                sched_v7_get_mem_usage(eng->sched, &mu);
                if (!has_room(need_pages, need_kda) && step_accept_cap > 1u) {
                    if (k_to_blk > 1u && has_room(0u, std::min<uint32_t>(k_to_blk, need_kda))) {
                        step_accept_cap = std::min<uint32_t>(step_accept_cap, k_to_blk - 1u);
                    } else {
                        step_accept_cap = 1u;
                    }
                    need_pages = ((prev_pos + step_accept_cap) > info.num_kv_pages * SCHED_PAGE_TOKENS) ? 1u : 0u;
                    need_kda   = (step_accept_cap > 1u)
                        ? std::min<uint32_t>(step_accept_cap + 1u, max_ephemeral)
                        : (eng->opt_inplace_kda_batch ? 0u : 1u);
                }
                if (!has_room(need_pages, need_kda)) pre_rc = KIMI_BATCH_ERR_ADMISSION;
            }
            if (pre_rc == KIMI_BATCH_OK) {
                // Ensure writable KDA root & KV pages BEFORE forward so commit_sched_slice never hits post-forward admission failure!
                SchedStatus pst = sched_v7_c1_prepare_step(
                    eng->sched, sid, prev_pos + step_accept_cap, 0u, 1u,
                    nullptr, nullptr, eng->stream_main);
                if (pst == SCHED_ERR_ADMISSION && step_accept_cap > 1u) {
                    uint32_t fallback_cap = (k_to_blk > 1u) ? (k_to_blk - 1u) : 1u;
                    pst = sched_v7_c1_prepare_step(
                        eng->sched, sid, prev_pos + fallback_cap, 0u, 1u,
                        nullptr, nullptr, eng->stream_main);
                    if (pst == SCHED_OK) step_accept_cap = fallback_cap;
                }
                pre_rc = map_sched_err(pst);
            }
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
                                rk_pages[gp % kv_w]++;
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
                pre_rc = (pre_rc != KIMI_BATCH_OK) ? pre_rc : KIMI_BATCH_ERR_STATE;
            } else {
                const uint32_t gmask = uint32_t(global_m[0]) | (uint32_t(global_m[1]) << 8u);
                uint32_t global_cap = 0u;
                while (global_cap < KIMI_MAX_DECODE_M && ((gmask >> global_cap) & 1u) != 0u) {
                    global_cap++;
                }
                if (global_cap == 0u) {
                    // Propagate exact error code across ranks cleanly.
                    pre_rc = eng->sync_ctrl_status(pre_rc);
                    if (pre_rc == KIMI_BATCH_OK) pre_rc = KIMI_BATCH_ERR_STATE;
                } else {
                    step_accept_cap = global_cap;
                }
            }
        }
        if (pre_rc != KIMI_BATCH_OK) {
            if (det_need_ctrl_sync && sharded_dyn_step) {
                eng->invalidate_batch_decode_graphs();
                kimi::reset_synced_dsa_scr(&eng->batch_arena);
            }
            if (!det_need_ctrl_sync && eng->has_ctrl && eng->comm) {
                // Fail-closed: poison local RDMA fault_flag and immediately close TCP ctrl sockets
                // (allreduce_and_bytes sees ctl_has_fault and closes ctrl_fds without blocking) so
                // healthy peers fail fast instead of hanging.
                kimi_comm_v5_inject_error(eng->comm, COMM_V5_ERR_STOPPED);
                uint8_t abort_b = 0u;
                (void)kimi_comm_v5_ctrl_allreduce_and_bytes(eng->comm, &abort_b, &abort_b, 1u);
            }
            return pre_rc;
        }
        if (ran_sharded_scr_ensure) {
            kimi::note_synced_dsa_scr(&eng->batch_arena, sharded_scr_need_cap, CTX_V6_MAX_TREE_M);
        }
    }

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

    const bool may_straddle = (allow_dspark_step && step_accept_cap > 1u && k_to_blk < step_accept_cap);
    const bool try_commit_overlap = (eng->opt_commit_overlap && eng->opt_c1_gpu_sync &&
                                     allow_dspark_step && step_accept_cap > 1u && !may_straddle);
    const uint32_t eff_cap = (rem_gen > 0u) ? std::min<uint32_t>(rem_gen, step_accept_cap) : step_accept_cap;
    uint32_t acc_toks[KIMI_MAX_DECODE_M] = {};
    uint32_t acc_path[KIMI_MAX_DECODE_M] = {};
    uint32_t n_acc = 0u, drafted = 0u, acc_draft = 0u;
    bool used_sharded_dyn = false;
    KimiFastStatus vrc = exec_verify_local(
        eng, &s, acc_toks, &n_acc, nullptr, &drafted, &acc_draft,
        allow_dspark_step, (may_straddle || try_commit_overlap), acc_path, eff_cap, &used_sharded_dyn,
        m.top_logprobs, true, sharded_dyn_step);
    if (vrc != KIMI_FAST_OK || n_acc == 0u) return int32_t(vrc != KIMI_FAST_OK ? vrc : KIMI_FAST_ERR_CUDA);
    if (m.top_logprobs > 0u && eng->cfg.rank == 0u) {
        m.last_logprobs = std::move(eng->last_step_logprobs);
        eng->last_step_logprobs.clear();
    } else {
        m.last_logprobs.clear();
    }

    uint32_t comm_t[KIMI_MAX_DECODE_M] = {};
    comm_t[0] = m.next_input_token;
    for (uint32_t i = 1u; i < n_acc; i++) comm_t[i] = acc_toks[i - 1u];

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
        kimi::launch_c1_commit_staged_kv_to_sched(
            eng->d_ctx_stage_mla_ptrs, eng->d_ctx_stage_dsa_ptrs,
            eng->d_acc_path, sched_pt,
            slice_pos, slice_cnt, n_mla,
            eng->cfg.world_size, eng->cfg.rank, max_lp,
            mla_slab, dsa_slab, st);
        return cudaGetLastError() == cudaSuccess;
    };

    auto commit_sched_slice = [&](uint32_t slice_pos, const uint32_t* slice_toks, uint32_t slice_cnt,
                                  uint32_t bonus_tok, bool snapshot_kda,
                                  const uint32_t* staged_acc_path,
                                  cudaStream_t st = nullptr) -> int32_t {
        cudaStream_t cst = st ? st : eng->stream_main;
        if (eng->opt_c1_gpu_sync) {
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
        }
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
                return KIMI_BATCH_ERR_CUDA;
            }
            int32_t rc1 = commit_sched_slice(prev_pos, comm_t, k_to_blk, comm_t[k_to_blk], true, sh_path);
            if (rc1 != KIMI_BATCH_OK) return rc1;
            if (exec_commit_local(eng, acc_path + k_to_blk, n_acc - k_to_blk, !used_sharded_dyn, false, true, false) != KIMI_FAST_OK) {
                return KIMI_BATCH_ERR_CUDA;
            }
            copy_dspark_accepted_taps(eng, acc_path, n_acc);
            bool hit_blk2 = (((prev_pos + n_acc) & (SCHED_PAGE_TOKENS - 1u)) == 0u);
            int32_t rc2 = commit_sched_slice(prev_pos + k_to_blk, comm_t + k_to_blk, n_acc - k_to_blk,
                                             acc_toks[n_acc - 1u], hit_blk2,
                                             sh_path ? (sh_path + k_to_blk) : nullptr);
            if (rc2 != KIMI_BATCH_OK) return rc2;
        } else {
            if (exec_commit_local(eng, acc_path, n_acc, !used_sharded_dyn, false, false, true) != KIMI_FAST_OK) {
                return KIMI_BATCH_ERR_CUDA;
            }
            bool hit_blk = (((prev_pos + n_acc) & (SCHED_PAGE_TOKENS - 1u)) == 0u);
            int32_t rc1 = commit_sched_slice(prev_pos, comm_t, n_acc, acc_toks[n_acc - 1u], hit_blk, sh_path);
            if (rc1 != KIMI_BATCH_OK) return rc1;
        }
    } else if (try_commit_overlap && eng->has_pending_tree_commit) {
        bool hit_blk = (((prev_pos + n_acc) & (SCHED_PAGE_TOKENS - 1u)) == 0u);
        if (!hit_blk) {
            // Overlap KDA + MLA/sharded-sched_v7 commit on stream_side behind Rust SSE + next step's DSpark!
            copy_dspark_accepted_taps(eng, acc_path, n_acc);
            if (cudaEventRecord(eng->ev_split, eng->stream_main) != cudaSuccess ||
                cudaStreamWaitEvent(eng->stream_side, eng->ev_split, 0) != cudaSuccess) {
                return KIMI_BATCH_ERR_CUDA;
            }
            if (exec_commit_local(eng, acc_path, n_acc, !used_sharded_dyn, false, false, false, eng->stream_side) != KIMI_FAST_OK) {
                cudaStreamSynchronize(eng->stream_side);
                return KIMI_BATCH_ERR_CUDA;
            }
            int32_t rc1 = commit_sched_slice(prev_pos, comm_t, n_acc, acc_toks[n_acc - 1u], false, sh_path, eng->stream_side);
            if (rc1 != KIMI_BATCH_OK) {
                cudaStreamSynchronize(eng->stream_side);
                return rc1;
            }
            if (cudaEventRecord(eng->ev_commit_done, eng->stream_side) == cudaSuccess) {
                eng->commit_pending_on_side = true;
            } else {
                // Fallback: synchronize side commit synchronously so commit & BatchSeqMeta stay consistent!
                if (cudaStreamSynchronize(eng->stream_side) != cudaSuccess) return KIMI_BATCH_ERR_CUDA;
                eng->commit_pending_on_side = false;
            }
        } else {
            if (exec_commit_local(eng, acc_path, n_acc, !used_sharded_dyn, false, false, true) != KIMI_FAST_OK) {
                return KIMI_BATCH_ERR_CUDA;
            }
            int32_t rc1 = commit_sched_slice(prev_pos, comm_t, n_acc, acc_toks[n_acc - 1u], hit_blk, sh_path);
            if (rc1 != KIMI_BATCH_OK) return rc1;
        }
    } else {
        bool hit_blk = (((prev_pos + n_acc) & (SCHED_PAGE_TOKENS - 1u)) == 0u);
        int32_t rc1 = commit_sched_slice(prev_pos, comm_t, n_acc, acc_toks[n_acc - 1u], hit_blk, sh_path);
        if (rc1 != KIMI_BATCH_OK) return rc1;
    }

    if (allow_dspark) {
        eng->dspark_primed_kv_len = prev_pos + n_acc;
    }
    for (uint32_t i = 0u; i < n_acc; i++) m.all_tokens.push_back(acc_toks[i]);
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

// Time-sliced single-slot prefill_v7 chunk during concurrent C >= 2 serving (KIMI_FAST_CONC_PF_V7=1).
// Executes ONE page-aligned sharded prefill_v7 chunk on sid_pf = active_seqs[pf_idx] with
// capture_dspark=false (leaving C=1 DSpark/SAM untouched & skipping 5 tap AllGathers/chunk),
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
    auto map_sched_err = [](SchedStatus st) -> int32_t {
        if (st == SCHED_OK) return KIMI_BATCH_OK;
        if (st == SCHED_ERR_ADMISSION) return KIMI_BATCH_ERR_ADMISSION;
        if (st == SCHED_ERR_OOM) return KIMI_BATCH_ERR_OOM;
        if (st == SCHED_ERR_CUDA) return KIMI_BATCH_ERR_CUDA;
        return KIMI_BATCH_ERR_STATE;
    };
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

    const uint32_t sid_pf = active_seqs[pf_idx];
    auto& m = eng->batch_seqs[sid_pf];
    const uint32_t n_prompt = static_cast<uint32_t>(m.prompt_tokens.size());
    if (m.in_decode || m.prefill_pos >= n_prompt || n_prompt > eng->max_context_tokens) {
        return KIMI_BATCH_ERR_STATE;
    }

    // 1 & 2. Drain any pending overlapped C=1 side-stream commit and flush any lingering C=1 mirror
    //        back to sched_v7 (agreed across all 6 ranks without tearing down ctrl_fds on admission
    //        backpressure!), then clear c1_mirror_seq_id and invalidate C=1 DSpark prime.
    {
        int32_t frc = eng->wait_pending_side_commit(eng->stream_main) ? KIMI_BATCH_OK : KIMI_BATCH_ERR_CUDA;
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
    const uint32_t rem = n_prompt - m.prefill_pos;
    uint32_t chunk = std::min<uint32_t>(rem, max_chunk);
    if (rem >= SCHED_PAGE_TOKENS) {
        const uint32_t to_blk = SCHED_PAGE_TOKENS - (m.prefill_pos & (SCHED_PAGE_TOKENS - 1u));
        if (to_blk < SCHED_PAGE_TOKENS) {
            const uint32_t aligned_end = (m.prefill_pos + chunk) & ~(SCHED_PAGE_TOKENS - 1u);
            chunk = (aligned_end > m.prefill_pos) ? (aligned_end - m.prefill_pos) : std::min<uint32_t>(rem, to_blk);
        } else {
            chunk = (chunk / SCHED_PAGE_TOKENS) * SCHED_PAGE_TOKENS;
            if (chunk == 0u) chunk = std::min<uint32_t>(rem, SCHED_PAGE_TOKENS);
        }
    }
    const bool near_tail_ckpt  = kimi::engine_env_flag("KIMI_FAST_NEAR_TAIL_CKPT", true);
    const uint32_t end_aligned = n_prompt & ~(SCHED_PAGE_TOKENS - 1u);
    if (near_tail_ckpt && n_prompt >= 32768u && end_aligned >= 32768u &&
        m.prefill_pos < (end_aligned - SCHED_PAGE_TOKENS) &&
        (m.prefill_pos + chunk) >= end_aligned) {
        chunk = (end_aligned - SCHED_PAGE_TOKENS) - m.prefill_pos;
    }

    const bool is_final = (m.prefill_pos + chunk >= n_prompt);
    const uint32_t end_pos = m.prefill_pos + chunk;
    const uint32_t reg_prefix = ((end_pos & (SCHED_PAGE_TOKENS - 1u)) == 0u) ? 1u : 0u;

    // 3. Pre-ensure pf_v7_ws, batch_arena, and DSA scratch (synced across all 6 ranks!).
    {
        int32_t ws_rc = KIMI_BATCH_OK;
        uint32_t pre_pf_need_cap = 0u;
        const uint32_t n_lp_e = (end_pos + SCHED_PAGE_TOKENS - 1u) >> SCHED_PAGE_SHIFT;
        bool ws_ok = false;
#ifdef KIMI_HAS_PREFILL_V7
        ws_ok = eng->ensure_pf_v7_ws();
#endif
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
    }

    // 4 & 5a. Reclaim retired slots (if ctrl), prepare KV pages + writable KDA root for sid_pf,
    //         and unconditionally load sid_pf's KDA state into engine scratch (zeroed on pos==0,
    //         exact state on pos>0). Uses agree_recoverable_status so unanimous SCHED_ERR_ADMISSION
    //         returns cleanly WITHOUT closing control sockets!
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
                pst = sched_v7_c1_prepare_step(
                    eng->sched, sid_pf, end_pos, 1u, 1u,
                    &kda_sync_slot, &need_kda_sync, eng->stream_main);
            } catch (const std::bad_alloc&) {
                pst = SCHED_ERR_OOM;
            }
            (void)need_kda_sync;
            prep_rc = map_sched_err(pst);
        }
        if (prep_rc == KIMI_BATCH_OK) {
            if (kda_sync_slot == SCHED_INVALID_SLOT ||
                !eng->sync_kda_slot_to_engine(kda_sync_slot, eng->stream_main)) {
                prep_rc = KIMI_BATCH_ERR_CUDA;
            }
        }
        prep_rc = agree_recoverable_status(eng, prep_rc);
        if (prep_rc != KIMI_BATCH_OK) return prep_rc;
    }

    // 5b. RAII save/restore C=1 sampling_temp & sampling_seed and execute single-slot sharded prefill_v7
    //     with capture_dspark=false (never mutates C=1 DSpark/SAM and skips 5 tap AllGathers/chunk).
    uint32_t tok0 = 0u;
    KimiFastStatus src = KIMI_FAST_OK;
    {
        SamplingGuard sg(eng, m.temp, m.seed);
        src = eng->exec_prefill_sharded_v8(
            sid_pf, m.prompt_tokens.data() + m.prefill_pos, chunk, m.prefill_pos,
            is_final, is_final, is_final ? &tok0 : nullptr, is_final ? m.top_logprobs : 0u,
            /*capture_dspark=*/false);
    }

    // 6a. Confirm forward pass succeeded globally on all 6 ranks BEFORE mutating kda_sync_slot or finalizing!
    int32_t fwd_rc = (src == KIMI_FAST_OK) ? KIMI_BATCH_OK : int32_t(src);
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
        fst = sched_v7_c1_finalize_step(
            eng->sched, sid_pf, nullptr, chunk, 1u, reg_prefix, kda_sync_slot, eng->stream_main);
    } catch (const std::bad_alloc&) {
        fst = SCHED_ERR_OOM;
    }
    int32_t fin_rc = map_sched_err(fst);
    if (eng->has_ctrl) fin_rc = eng->sync_ctrl_status(fin_rc);
    if (fin_rc != KIMI_BATCH_OK) {
        if (eng->comm) kimi_comm_v5_inject_error(eng->comm, COMM_V5_ERR_STOPPED);
        return fin_rc;
    }
    if (reg_prefix != 0u) {
        try {
            spill_prefill_blocks_to_nvme(eng, sid_pf, m, end_pos, kda_sync_slot);
        } catch (...) {
            // Best-effort L2 spill must never propagate bad_alloc after finalize and diverge ranks.
        }
    }

    // 7. Commit sid_pf metadata, out_results[0..n_active-1], and burst budget ONLY AFTER finalize succeeds!
    m.prefill_pos += chunk;
    if (is_final) {
        m.in_decode        = true;
        m.next_input_token = tok0;
        m.generated       += 1u;
        m.all_tokens.push_back(tok0);
        if (m.top_logprobs > 0u && eng->cfg.rank == 0u) {
            m.last_logprobs = std::move(eng->last_step_logprobs);
            eng->last_step_logprobs.clear();
        } else {
            m.last_logprobs.clear();
        }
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
            const auto& mi = eng->batch_seqs[sid_i];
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
                res.num_tokens = 0u;
                if (mi.in_decode) {
                    SchedSeqInfo ii{};
                    res.kv_pos = (sched_v7_seq_info(eng->sched, sid_i, &ii) == SCHED_OK)
                                     ? ii.committed_pos
                                     : mi.prefill_pos;
                    res.flags = 0u;
                } else {
                    res.kv_pos = mi.prefill_pos;
                    res.flags  = KIMI_BATCH_RES_PREFILLING;
                }
            }
        }
    }

    eng->conc_pf_dec_budget = (n_dec > 0u) ? eng->conc_pf_dec_burst
                            : ((n_short_pf > 0u) ? 1u : 0u);
    return KIMI_BATCH_OK;
}

int32_t exec_batch_step_local(
    kimi::KimiEngine* eng,
    const uint32_t* active_seqs, uint32_t n_active,
    KimiBatchSeqResult* out_results)
{
    if (!eng || !eng->sched || !active_seqs || n_active == 0u || n_active > eng->max_concurrency) {
        return KIMI_BATCH_ERR_INVALID_ARG;
    }
    if (n_active < 2u) {
        eng->conc_pf_dec_budget = 0u;
        eng->conc_pf_short_rr   = 0u;
    }
    // C == 1 ultra-fast path (both replicated ctx_pools AND 2M-4M 6-way sharded KV!)
    uint32_t total_active = 0u;
    for (uint32_t s = 0u; s < SCHED_MAX_SEQS; s++) {
        if (eng->batch_seqs[s].active) total_active++;
    }
    if (n_active == 1u && total_active == 1u && (!eng->sharded_kv || eng->opt_c1_sharded)) {
        uint32_t sid = active_seqs[0];
        if (sid >= SCHED_MAX_SEQS || !eng->batch_seqs[sid].active) return KIMI_BATCH_ERR_NOT_FOUND;
        auto& m = eng->batch_seqs[sid];
        const uint32_t c1_cap = eng->sharded_kv ? eng->max_context_tokens : eng->kv_cap;
        const bool can_sharded_pf = !eng->sharded_kv || eng->opt_sharded_pf_v8 ||
                                    (m.prompt_tokens.size() <= eng->kv_cap && m.prefill_pos == 0u) ||
                                    (m.prompt_tokens.size() <= KIMI_IDX_KEEP);
        if (!m.in_decode && can_sharded_pf && m.prompt_tokens.size() <= c1_cap) {
            return exec_batch_c1_fast_prefill(eng, sid, out_results ? &out_results[0] : nullptr);
        }
        SchedSeqInfo info{};
        if (m.in_decode && sched_v7_seq_info(eng->sched, sid, &info) == SCHED_OK &&
            info.committed_pos + KIMI_MAX_DECODE_M < c1_cap) {
            return exec_batch_c1_fast_decode(eng, sid, out_results ? &out_results[0] : nullptr);
        }
    }
    // Time-sliced single-slot prefill_v7 chunking for concurrent C >= 2 (KIMI_FAST_CONC_PF_V7=1)
    if (eng->opt_conc_pf_v7 && n_active >= 2u && eng->sharded_kv &&
        eng->rdma_enabled && eng->comm_mem.loopback_mode == 0u &&
        eng->use_prefill_v7 && eng->opt_sharded_pf_v8 && eng->opt_sharded_pf_v7 &&
        eng->graphs_captured && !eng->ctx_pools.empty()) {
        uint8_t seen[SCHED_MAX_SEQS] = {};
        uint32_t dec_seqs[KIMI_BATCH_MAX_CONCURRENCY]       = {};
        uint32_t dec_orig_idx[KIMI_BATCH_MAX_CONCURRENCY]   = {};
        uint32_t short_seqs[KIMI_BATCH_MAX_CONCURRENCY]     = {};
        uint32_t short_orig_idx[KIMI_BATCH_MAX_CONCURRENCY] = {};
        uint32_t short_rem[KIMI_BATCH_MAX_CONCURRENCY]      = {};
        uint32_t n_dec = 0u;
        uint32_t n_short_pf = 0u;
        int32_t  pf_idx = -1;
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
                    if (rem >= eng->conc_pf_min_rem) {
                        if (pf_idx < 0) pf_idx = int32_t(i);
                    } else {
                        short_seqs[n_short_pf]     = sid;
                        short_orig_idx[n_short_pf] = i;
                        short_rem[n_short_pf]      = rem;
                        n_short_pf++;
                    }
                }
            }
        }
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
        if (pf_idx < 0) {
            eng->conc_pf_dec_budget = 0u;
            eng->conc_pf_short_rr   = 0u;
        } else if (n_burst > 0u && eng->conc_pf_dec_budget > 0u) {
            if (!eng->wait_pending_side_commit(eng->stream_main)) {
                if (eng->has_ctrl && eng->comm) {
                    kimi_comm_v5_inject_error(eng->comm, COMM_V5_ERR_STOPPED);
                    uint8_t abort_b = 0u;
                    (void)kimi_comm_v5_ctrl_allreduce_and_bytes(eng->comm, &abort_b, &abort_b, 1u);
                }
                return KIMI_BATCH_ERR_CUDA;
            }
            KimiBatchSeqResult burst_res[KIMI_BATCH_MAX_CONCURRENCY];
            int32_t rc = eng->exec_batched_forward_v8(burst_seqs, n_burst, burst_res);
            if (admitted_short && (rc == KIMI_BATCH_OK || rc == KIMI_BATCH_ERR_ADMISSION)) {
                eng->conc_pf_short_rr++;
            }
            if (rc != KIMI_BATCH_OK) return rc;
            eng->conc_pf_dec_budget--;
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
                    res.kv_pos     = mi.prefill_pos;
                    res.status     = KIMI_BATCH_OK;
                    res.flags      = KIMI_BATCH_RES_PREFILLING;
                }
                for (uint32_t j = 0u; j < n_burst; j++) {
                    out_results[burst_orig_idx[j]] = burst_res[j];
                }
            }
            return KIMI_BATCH_OK;
        } else {
            return exec_batch_conc_pf_v7_chunk(
                eng, active_seqs, n_active, uint32_t(pf_idx), n_dec, n_short_pf, out_results);
        }
    }
    // True heterogeneous C=1..16 continuous batching + 1M-3M 6-way sharded BF16 KV path!
    if (!eng->wait_pending_side_commit(eng->stream_main)) {
        if (eng->has_ctrl && eng->comm) {
            kimi_comm_v5_inject_error(eng->comm, COMM_V5_ERR_STOPPED);
            uint8_t abort_b = 0u;
            (void)kimi_comm_v5_ctrl_allreduce_and_bytes(eng->comm, &abort_b, &abort_b, 1u);
        }
        return KIMI_BATCH_ERR_CUDA;
    }
    KimiBatchSeqResult local_res[KIMI_BATCH_MAX_CONCURRENCY];
    KimiBatchSeqResult* dst = out_results ? out_results : local_res;
    return eng->exec_batched_forward_v8(active_seqs, n_active, dst);
}

int32_t exec_batch_release_local(kimi::KimiEngine* eng, uint32_t seq_id) {
    if (!eng || !eng->sched) return KIMI_BATCH_ERR_STATE;
    if (seq_id >= SCHED_MAX_SEQS || !eng->batch_seqs[seq_id].active) return KIMI_BATCH_ERR_NOT_FOUND;
    // Wait on any pending overlapped side commit BEFORE mutating seq metadata or releasing pages!
    if (!eng->wait_pending_side_commit(eng->stream_main)) {
        cudaStreamSynchronize(eng->stream_side);
        eng->commit_pending_on_side = false;
    }
    if (eng->c1_mirror_seq_id == seq_id) {
        eng->c1_mirror_seq_id = SCHED_INVALID_SEQ;
    }
    if (eng->dspark_primed_seq_id == seq_id) {
        eng->invalidate_dspark_prime();
    }
    eng->free_dspark_slot(eng->batch_seqs[seq_id].dspark_slot);
    eng->batch_seqs[seq_id].dspark_pending_n = 0u;
    eng->batch_seqs[seq_id].active = false;
    eng->batch_seqs[seq_id].top_logprobs = 0u;
    eng->batch_seqs[seq_id].last_logprobs.clear();
    eng->batch_seqs[seq_id].prompt_tokens.clear();
    eng->batch_seqs[seq_id].all_tokens.clear();
    // P0 #3: Synchronize stream BEFORE & AFTER sched_v7_seq_release and reclaim retired slots
    // immediately so all 6 ranks stay 100% deterministic in lockstep!
    if (cudaStreamSynchronize(eng->stream_main) != cudaSuccess) return KIMI_BATCH_ERR_CUDA;
    SchedStatus st = sched_v7_seq_release(eng->sched, seq_id, eng->stream_main);
    if (cudaStreamSynchronize(eng->stream_main) != cudaSuccess) return KIMI_BATCH_ERR_CUDA;
    sched_v7_reclaim_retired_slots(eng->sched, sched_v7_current_epoch(eng->sched));
    return (st == SCHED_OK) ? KIMI_BATCH_OK : int32_t(st);
}

}  // namespace

KimiFastStatus kimi_fast_step_verify(KimiFastHandle* h, const KimiStepState* host_state,
                                     uint32_t* out_accepted_tokens, uint32_t* out_num_accepted) {
    try {
    if (!h || !h->eng || !host_state || !validate_tree_topology(*host_state)) {
        return KIMI_FAST_ERR_INVALID_ARG;
    }
    auto* eng = h->eng;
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
    KimiFastStatus rc = exec_verify_local(
        eng, host_state, out_accepted_tokens, out_num_accepted, &draft_ms,
        nullptr, nullptr, true, false, nullptr, 0u, nullptr, eng->single_top_logprobs);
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
    return rc;
    } catch (const std::bad_alloc&) {
        std::fprintf(stderr, "[kimi_fast] C++ std::bad_alloc in kimi_fast_step_verify\n");
        return KIMI_FAST_ERR_OOM;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[kimi_fast] C++ exception in kimi_fast_step_verify: %s\n", e.what());
        return KIMI_FAST_ERR_CUDA;
    } catch (...) {
        std::fprintf(stderr, "[kimi_fast] Unknown C++ exception in kimi_fast_step_verify\n");
        return KIMI_FAST_ERR_CUDA;
    }
}

KimiFastStatus kimi_fast_prefill_chunk(KimiFastHandle* h, uint32_t seq_id, const uint32_t* tokens,
                                       uint32_t num_tokens, uint32_t start_pos,
                                       uint32_t* out_next_token) {
    try {
    if (!h || !h->eng || !tokens || num_tokens == 0) return KIMI_FAST_ERR_INVALID_ARG;
    auto* eng = h->eng;
    if (eng->cfg.rank == 0 && eng->has_ctrl) {
        CtrlCmd cmd{CTRL_PREFILL, seq_id, num_tokens, start_pos};
        if (kimi_comm_v5_bcast_ctrl(eng->comm, &cmd, sizeof(cmd)) == 0 ||
            kimi_comm_v5_bcast_ctrl(eng->comm, tokens, uint64_t(num_tokens) * sizeof(uint32_t)) == 0) {
            return KIMI_FAST_ERR_RDMA;
        }
    }
    return exec_prefill_local(eng, seq_id, tokens, num_tokens, start_pos, out_next_token, eng->single_top_logprobs);
    } catch (const std::bad_alloc&) {
        std::fprintf(stderr, "[kimi_fast] C++ std::bad_alloc in kimi_fast_prefill_chunk\n");
        return KIMI_FAST_ERR_OOM;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[kimi_fast] C++ exception in kimi_fast_prefill_chunk: %s\n", e.what());
        return KIMI_FAST_ERR_CUDA;
    } catch (...) {
        std::fprintf(stderr, "[kimi_fast] Unknown C++ exception in kimi_fast_prefill_chunk\n");
        return KIMI_FAST_ERR_CUDA;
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
    KimiFastStatus rc = exec_commit_local(eng, accepted_node_indices, count, true);
    if (eng->timing_on && eng->cfg.rank == 0) {
        auto t1 = std::chrono::steady_clock::now();
        eng->sum_commit_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
    return rc;
    } catch (const std::bad_alloc&) {
        std::fprintf(stderr, "[kimi_fast] C++ std::bad_alloc in kimi_fast_commit\n");
        return KIMI_FAST_ERR_OOM;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[kimi_fast] C++ exception in kimi_fast_commit: %s\n", e.what());
        return KIMI_FAST_ERR_CUDA;
    } catch (...) {
        std::fprintf(stderr, "[kimi_fast] Unknown C++ exception in kimi_fast_commit\n");
        return KIMI_FAST_ERR_CUDA;
    }
}

KimiFastStatus kimi_fast_run_follower(KimiFastHandle* h) {
    try {
    if (!h || !h->eng) return KIMI_FAST_ERR_INVALID_ARG;
    auto* eng = h->eng;
    if (eng->cfg.rank == 0 || !eng->has_ctrl) return KIMI_FAST_OK;

    std::vector<uint32_t> tok_buf;
    while (true) {
        CtrlCmd cmd{};
        // Only the top-level command header waits indefinitely while the cluster is idle;
        // all subsequent payload reads use bounded kimi_comm_v5_recv_ctrl() (30s deadline).
        if (kimi_comm_v5_recv_ctrl_idle(eng->comm, &cmd, sizeof(cmd)) == 0) return KIMI_FAST_ERR_RDMA;
        if (cmd.op == CTRL_SHUTDOWN) break;
        if (cmd.op == CTRL_PREFILL) {
            if (cmd.count == 0 || cmd.count > 262144u) return KIMI_FAST_ERR_INVALID_ARG;
            tok_buf.resize(cmd.count);
            if (kimi_comm_v5_recv_ctrl(eng->comm, tok_buf.data(), uint64_t(cmd.count) * sizeof(uint32_t)) == 0) {
                return KIMI_FAST_ERR_RDMA;
            }
            KimiFastStatus prc = exec_prefill_local(eng, cmd.seq_id, tok_buf.data(), cmd.count, cmd.start_pos, nullptr,
                                                    eng->single_top_logprobs);
            if (prc != KIMI_FAST_OK) {
                std::fprintf(stderr, "[kimi_fast r%u] follower CTRL_PREFILL failed: prc=%d (seq=%u cnt=%u start=%u)\n",
                             eng->cfg.rank, int(prc), cmd.seq_id, cmd.count, cmd.start_pos);
                return KIMI_FAST_ERR_CUDA;
            }
        } else if (cmd.op == CTRL_VERIFY) {
            KimiStepState s{};
            if (kimi_comm_v5_recv_ctrl(eng->comm, &s, sizeof(s)) == 0) return KIMI_FAST_ERR_RDMA;
            if (s.active_rows == 0u || s.active_rows > KIMI_MAX_DECODE_M) return KIMI_FAST_ERR_INVALID_ARG;
            KimiFastStatus vrc = exec_verify_local(eng, &s, nullptr, nullptr, nullptr, nullptr, nullptr,
                                                   true, false, nullptr, 0u, nullptr, eng->single_top_logprobs);
            if (vrc != KIMI_FAST_OK) {
                std::fprintf(stderr, "[kimi_fast r%u] follower CTRL_VERIFY failed: vrc=%d (rows=%u kv_len=%u)\n",
                             eng->cfg.rank, int(vrc), s.active_rows, s.kv_len);
                return KIMI_FAST_ERR_CUDA;
            }
            cudaError_t se = cudaStreamSynchronize(eng->stream_main);
            if (se != cudaSuccess) {
                std::fprintf(stderr, "[kimi_fast r%u] follower CTRL_VERIFY sync failed: %s (rows=%u kv_len=%u)\n",
                             eng->cfg.rank, cudaGetErrorString(se), s.active_rows, s.kv_len);
                return KIMI_FAST_ERR_CUDA;
            }
        } else if (cmd.op == CTRL_COMMIT) {
            if (cmd.count == 0 || cmd.count > KIMI_MAX_DECODE_M) return KIMI_FAST_ERR_INVALID_ARG;
            uint32_t path[KIMI_MAX_DECODE_M] = {};
            if (kimi_comm_v5_recv_ctrl(eng->comm, path, uint64_t(cmd.count) * sizeof(uint32_t)) == 0) {
                return KIMI_FAST_ERR_RDMA;
            }
            KimiFastStatus crc = exec_commit_local(eng, path, cmd.count, true);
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
            int32_t arc = exec_batch_acquire_local(eng, tok_buf.data(), hdr.n_prompt,
                                                   hdr.seed, hdr.temp, hdr.top_p, hdr.max_tokens,
                                                   nullptr, nullptr);
            if (arc != KIMI_BATCH_OK && arc != KIMI_BATCH_ERR_ADMISSION) {
                std::fprintf(stderr, "[kimi_fast r%u] follower CTRL_BATCH_ACQUIRE failed: arc=%d (n_prompt=%u max_tokens=%u)\n",
                             eng->cfg.rank, arc, hdr.n_prompt, hdr.max_tokens);
                return KIMI_FAST_ERR_CUDA;
            }
        } else if (cmd.op == CTRL_BATCH_STEP) {
            uint32_t n_act = cmd.count;
            if (n_act == 0u || n_act > KIMI_BATCH_MAX_CONCURRENCY) return KIMI_FAST_ERR_INVALID_ARG;
            uint32_t sids[KIMI_BATCH_MAX_CONCURRENCY] = {};
            if (kimi_comm_v5_recv_ctrl(eng->comm, sids, uint64_t(n_act) * sizeof(uint32_t)) == 0) {
                return KIMI_FAST_ERR_RDMA;
            }
            int32_t brc = exec_batch_step_local(eng, sids, n_act, nullptr);
            if (brc != KIMI_BATCH_OK && brc != KIMI_BATCH_ERR_ADMISSION) {
                std::fprintf(stderr, "[kimi_fast r%u] follower CTRL_BATCH_STEP failed: brc=%d (n_act=%u s0=%u cuda=%s)\n",
                             eng->cfg.rank, brc, n_act, sids[0], cudaGetErrorString(cudaPeekAtLastError()));
                return KIMI_FAST_ERR_CUDA;
            }
            if (!eng->opt_batch_async_kv_write) {
                cudaError_t se = cudaStreamSynchronize(eng->stream_main);
                if (se != cudaSuccess) {
                    std::fprintf(stderr, "[kimi_fast r%u] follower CTRL_BATCH_STEP sync failed: %s (n_act=%u s0=%u)\n",
                                 eng->cfg.rank, cudaGetErrorString(se), n_act, sids[0]);
                    return KIMI_FAST_ERR_CUDA;
                }
            }
        } else if (cmd.op == CTRL_BATCH_RELEASE) {
            int32_t rrc = exec_batch_release_local(eng, cmd.seq_id);
            if (rrc != KIMI_BATCH_OK && rrc != KIMI_BATCH_ERR_NOT_FOUND) {
                std::fprintf(stderr, "[kimi_fast r%u] follower CTRL_BATCH_RELEASE failed: rrc=%d (seq_id=%u)\n",
                             eng->cfg.rank, rrc, cmd.seq_id);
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
    cudaStreamSynchronize(eng->stream_main);
    return KIMI_FAST_OK;
    } catch (const std::bad_alloc&) {
        std::fprintf(stderr, "[kimi_fast] C++ std::bad_alloc in kimi_fast_run_follower\n");
        return KIMI_FAST_ERR_OOM;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[kimi_fast] C++ exception in kimi_fast_run_follower: %s\n", e.what());
        return KIMI_FAST_ERR_CUDA;
    } catch (...) {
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
    if (eng->cfg.rank == 0u && eng->has_ctrl) {
        CtrlCmd cmd{CTRL_BATCH_ACQUIRE, 0u, n_prompt, 0u};
        CtrlBatchAcquireHdr hdr{seed, temp, top_p, n_prompt, max_tokens};
        if (kimi_comm_v5_bcast_ctrl(eng->comm, &cmd, sizeof(cmd)) == 0 ||
            kimi_comm_v5_bcast_ctrl(eng->comm, &hdr, sizeof(hdr)) == 0 ||
            kimi_comm_v5_bcast_ctrl(eng->comm, prompt_tokens, uint64_t(n_prompt) * sizeof(uint32_t)) == 0) {
            return KIMI_BATCH_ERR_RDMA;
        }
    }
    return exec_batch_acquire_local(eng, prompt_tokens, n_prompt, seed, temp, top_p, max_tokens,
                                    out_seq_id, out_prefix_hit_tokens);
    } catch (const std::bad_alloc&) {
        std::fprintf(stderr, "[kimi_fast] C++ std::bad_alloc in kimi_fast_seq_acquire\n");
        return KIMI_BATCH_ERR_OOM;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[kimi_fast] C++ exception in kimi_fast_seq_acquire: %s\n", e.what());
        return KIMI_BATCH_ERR_CUDA;
    } catch (...) {
        std::fprintf(stderr, "[kimi_fast] Unknown C++ exception in kimi_fast_seq_acquire\n");
        return KIMI_BATCH_ERR_CUDA;
    }
}

int32_t kimi_fast_batch_step(
    KimiFastHandle* h,
    const uint32_t* active_seqs,
    uint32_t n_active,
    KimiBatchSeqResult* out_results)
{
    try {
    if (!h || !h->eng || !active_seqs || n_active == 0u || n_active > KIMI_BATCH_MAX_CONCURRENCY || !out_results) {
        return KIMI_BATCH_ERR_INVALID_ARG;
    }
    auto* eng = h->eng;
    if (!eng->sched || n_active > eng->max_concurrency) return KIMI_BATCH_ERR_INVALID_ARG;
    uint8_t seen_seq[SCHED_MAX_SEQS] = {};
    for (uint32_t i = 0u; i < n_active; i++) {
        uint32_t sid = active_seqs[i];
        if (sid >= SCHED_MAX_SEQS || !eng->batch_seqs[sid].active) {
            return KIMI_BATCH_ERR_NOT_FOUND;
        }
        if (seen_seq[sid] != 0u) {
            return KIMI_BATCH_ERR_INVALID_ARG;
        }
        seen_seq[sid] = 1u;
    }
    if (eng->cfg.rank == 0u && eng->has_ctrl) {
        struct {
            CtrlCmd  cmd;
            uint32_t sids[KIMI_BATCH_MAX_CONCURRENCY];
        } pkt{};
        pkt.cmd = CtrlCmd{CTRL_BATCH_STEP, 0u, n_active, 0u};
        std::memcpy(pkt.sids, active_seqs, size_t(n_active) * sizeof(uint32_t));
        const size_t pkt_bytes = sizeof(CtrlCmd) + size_t(n_active) * sizeof(uint32_t);
        if (kimi_comm_v5_bcast_ctrl(eng->comm, &pkt, pkt_bytes) == 0) {
            return KIMI_BATCH_ERR_RDMA;
        }
    }
    return exec_batch_step_local(eng, active_seqs, n_active, out_results);
    } catch (const std::bad_alloc&) {
        std::fprintf(stderr, "[kimi_fast] C++ std::bad_alloc in kimi_fast_batch_step\n");
        return KIMI_BATCH_ERR_OOM;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[kimi_fast] C++ exception in kimi_fast_batch_step: %s\n", e.what());
        return KIMI_BATCH_ERR_CUDA;
    } catch (...) {
        std::fprintf(stderr, "[kimi_fast] Unknown C++ exception in kimi_fast_batch_step\n");
        return KIMI_BATCH_ERR_CUDA;
    }
}

int32_t kimi_fast_seq_release(KimiFastHandle* h, uint32_t seq_id) {
    try {
    if (!h || !h->eng) return KIMI_BATCH_ERR_INVALID_ARG;
    auto* eng = h->eng;
    if (!eng->sched) return KIMI_BATCH_ERR_STATE;
    if (seq_id >= SCHED_MAX_SEQS || !eng->batch_seqs[seq_id].active) return KIMI_BATCH_ERR_NOT_FOUND;
    if (eng->cfg.rank == 0u && eng->has_ctrl) {
        CtrlCmd cmd{CTRL_BATCH_RELEASE, seq_id, 0u, 0u};
        if (kimi_comm_v5_bcast_ctrl(eng->comm, &cmd, sizeof(cmd)) == 0) {
            return KIMI_BATCH_ERR_RDMA;
        }
    }
    return exec_batch_release_local(eng, seq_id);
    } catch (const std::bad_alloc&) {
        std::fprintf(stderr, "[kimi_fast] C++ std::bad_alloc in kimi_fast_seq_release\n");
        return KIMI_BATCH_ERR_OOM;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[kimi_fast] C++ exception in kimi_fast_seq_release: %s\n", e.what());
        return KIMI_BATCH_ERR_CUDA;
    } catch (...) {
        std::fprintf(stderr, "[kimi_fast] Unknown C++ exception in kimi_fast_seq_release\n");
        return KIMI_BATCH_ERR_CUDA;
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
            if (eng->cfg.rank == 0 && eng->has_ctrl) {
                CtrlCmd bye{CTRL_SHUTDOWN, 0u, 0u, 0u};
                kimi_comm_v5_bcast_ctrl(eng->comm, &bye, sizeof(bye));
            }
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
