// engine_prefill.cu — PrefillWorkspace, chunked v5/v7 prefill & sharded v8 prefill
#include "engine_state.h"
#include "prefill_moe_dispatch.cuh"

namespace kimi {

// 1-Kernel Setup of UU Wave Mode/Comm & Gathered Descriptor in Sharded Prefill v8
__global__ __launch_bounds__(64, 1)
void fill_sh_pf_wave_kernel(
    uint32_t* __restrict__ uu_row_mode,
    uint32_t* __restrict__ uu_row_comm,
    CtxV6BatchGatheredSeqDesc* __restrict__ gath_desc,
    const __nv_bfloat16* d_kv_base,
    const __nv_bfloat16* d_stage_mla,
    const uint32_t* d_topk_slots,
    const uint32_t* d_topk_counts,
    uint32_t rw,
    uint32_t mode,
    uint32_t comm_len,
    uint32_t unique_cap,
    uint32_t keep_k,
    uint32_t staged_mla_cnt,
    uint32_t gath_mode = CTX_V6_GATH_UNIQUE_INDEXED)
{
    uint32_t i = threadIdx.x;
    if (i < rw) {
        uu_row_mode[i] = mode;
        uu_row_comm[i] = comm_len;
    }
    if (i == 0u && gath_desc) {
        CtxV6BatchGatheredSeqDesc gd{};
        gd.d_kv_base        = d_kv_base;
        gd.d_stage_mla      = d_stage_mla;
        gd.d_topk_slots     = d_topk_slots;
        gd.d_topk_counts    = d_topk_counts;
        gd.d_ancestor_mask  = nullptr;
        gd.row_start        = 0u;
        gd.row_count        = rw;
        gd.committed_kv_len = unique_cap;
        gd.staged_mla_count = staged_mla_cnt;
        gd.keep_k           = keep_k;
        gd.mode             = gath_mode;
        gath_desc[0]        = gd;
    }
}

// Scatter committed unique-union keys into logical order [0..comm_len-1] in ba.shared_kv
// for single-wave <=64-row causal dense sharded prefill (CTX_V6_GATH_SHARED_PLUS_STAGED).
__global__ __launch_bounds__(128, 4)
void scatter_uu_to_shared_kv_kernel(
    const __nv_bfloat16* __restrict__ gathered_kv,
    const uint32_t* __restrict__ remap_row0,
    const uint32_t* __restrict__ uu_meta,
    uint32_t comm_len,
    __nv_bfloat16* __restrict__ out_shared_kv)
{
    const uint32_t tid = threadIdx.x;
    const uint32_t U   = uu_meta ? uu_meta[0] : 0xFFFFFFFFu;
    for (uint32_t k = blockIdx.x; k < comm_len; k += gridDim.x) {
        uint32_t uidx = remap_row0[k];
        if (tid < 72u && uidx != CTX_V6_INVALID_SLOT &&
            (uidx & CTX_V6_STAGED_BIT) == 0u && uidx < U) {
            reinterpret_cast<uint4*>(out_shared_kv + uint64_t(k) * 576ull)[tid] =
                reinterpret_cast<const uint4*>(gathered_kv + uint64_t(uidx) * 576ull)[tid];
        }
    }
}


bool PrefillWorkspace::alloc(bool need_taps, uint32_t req_m) {
    if (initialized && max_m_cap >= req_m && (!need_taps || has_taps)) return true;
    if (initialized) free();
    if (!kda_sc.alloc() || !moe_sc.alloc()) { free(); return false; }

    const uint64_t M = std::max<uint32_t>(req_m, 256u);
    max_m_cap = uint32_t(M);
    has_taps  = need_taps;
    size_t total = 0;
    auto add = [&](size_t n) { total = (total + 255ull) & ~255ull; total += n; };
    for (int b = 0; b <= KIMI_MAX_BANK + 1; b++) add(M * KIMI_HIDDEN * 2ull);
    add(M * KIMI_HIDDEN * 2ull);              // norm_bf16
    add(M * KIMI_HIDDEN);                     // norm_fp8
    add(M * (KIMI_HIDDEN / 32u));             // norm_sc
    add(4ull * M * 2048ull * 2ull);           // q,k,v,g
    add(M * 128ull * 2ull);                   // fa_out
    add(M * 128ull); add(M * 4ull);           // fa_fp8, fa_sc
    add(M * 2048ull * 2ull);                  // fb_out
    add(M * 16ull * 2ull);                    // b_out
    add(M * 2048ull * 2ull);                  // attn_out
    add(M * 2048ull); add(M * 64ull);         // attn_fp8, attn_sc
    add(M * KIMI_HIDDEN * 2ull);              // proj_out
    add(M * KIMI_HIDDEN * 2ull);              // ar_out
    add(M * 1536ull * 2ull);                  // mla_qa
    add(M * 1536ull); add(M * 48ull);         // mla_qr_fp8, mla_qr_sc
    add(M * 3072ull * 2ull);                  // mla_qb
    add(M * 576ull * 2ull);                   // mla_kva
    add(M * 16ull * 512ull * 2ull);           // mla_q_abs
    add(M * 16ull * 64ull * 2ull);            // mla_q_pe
    add(M * 16ull * 512ull * 2ull);           // mla_out
    add(M * 4096ull * 2ull);                  // idx_q
    add(M * 128ull * 2ull);                   // idx_k
    add(M * 32ull * 2ull);                    // idx_w
    add(M * 5632ull * 2ull);                  // dense_gate
    add(M * 5632ull * 2ull);                  // dense_up
    add(M * 5632ull); add(M * 176ull);        // dense_fp8, dense_sc
    add(M * 608ull * 2ull);                   // down_loc
    add(M * KIMI_ROUTED_HIDDEN * 2ull);       // down_lat
    add(M * 1216ull * 2ull);                  // up_loc
    add(M * KIMI_TOP_K * sizeof(RouterCand)); // r_cands
    add(M * KIMI_EXPERTS * 4ull);             // r_scr
    add(M * KIMI_TOP_K * 4ull);               // topk_ids
    add(M * KIMI_TOP_K * 4ull);               // topk_gates
    add(M * KIMI_ROUTED_HIDDEN * 4ull);       // moe_f32
    add(M * KIMI_HIDDEN * 4ull);              // shared_f32
    add(M * KIMI_MOE_SHARED_COLS * 4ull);     // ms_in_f32
    add(M * KIMI_MOE_SHARED_COLS * 4ull);     // ms_ar_f32
    add(M * KIMI_ROUTED_HIDDEN);              // routed_fp8
    add(M * (KIMI_ROUTED_HIDDEN / 32u));      // routed_sc
    if (need_taps) {
        for (int ti = 0; ti < 5; ti++) add(M * KIMI_HIDDEN * 2ull);
    }
    add(M * 4ull);                            // d_toks
    add(M * 576ull * 2ull);                   // sh_stage_mla
    add(M * KIMI_IDX_DIM * 2ull);             // sh_stage_dsa
    add(3ull * M * 4ull);                     // sh_pf_sr, sh_pf_pg, sh_pf_off
    total += 4096ull;

    if (cudaMalloc(&dev_ptr, total) != cudaSuccess) { free(); return false; }
    arena_bytes = total;
    uint8_t* p = static_cast<uint8_t*>(dev_ptr);
    size_t off = 0;
    auto bump = [&](size_t n) -> void* {
        off = (off + 255ull) & ~255ull;
        void* r = p + off;
        off += n;
        return r;
    };
    for (int b = 0; b <= KIMI_MAX_BANK + 1; b++) bank[b] = static_cast<__nv_bfloat16*>(bump(M * KIMI_HIDDEN * 2ull));
    norm_bf16  = static_cast<__nv_bfloat16*>(bump(M * KIMI_HIDDEN * 2ull));
    norm_fp8   = static_cast<uint8_t*>(bump(M * KIMI_HIDDEN));
    norm_sc    = static_cast<uint8_t*>(bump(M * (KIMI_HIDDEN / 32u)));
    q_raw      = static_cast<__nv_bfloat16*>(bump(M * 2048ull * 2ull));
    k_raw      = static_cast<__nv_bfloat16*>(bump(M * 2048ull * 2ull));
    v_raw      = static_cast<__nv_bfloat16*>(bump(M * 2048ull * 2ull));
    g_raw      = static_cast<__nv_bfloat16*>(bump(M * 2048ull * 2ull));
    fa_out     = static_cast<__nv_bfloat16*>(bump(M * 128ull * 2ull));
    fa_fp8     = static_cast<uint8_t*>(bump(M * 128ull));
    fa_sc      = static_cast<uint8_t*>(bump(M * 4ull));
    fb_out     = static_cast<__nv_bfloat16*>(bump(M * 2048ull * 2ull));
    b_out      = static_cast<__nv_bfloat16*>(bump(M * 16ull * 2ull));
    attn_out   = static_cast<__nv_bfloat16*>(bump(M * 2048ull * 2ull));
    attn_fp8   = static_cast<uint8_t*>(bump(M * 2048ull));
    attn_sc    = static_cast<uint8_t*>(bump(M * 64ull));
    proj_out   = static_cast<__nv_bfloat16*>(bump(M * KIMI_HIDDEN * 2ull));
    ar_out     = static_cast<__nv_bfloat16*>(bump(M * KIMI_HIDDEN * 2ull));
    mla_qa     = static_cast<__nv_bfloat16*>(bump(M * 1536ull * 2ull));
    mla_qr_fp8 = static_cast<uint8_t*>(bump(M * 1536ull));
    mla_qr_sc  = static_cast<uint8_t*>(bump(M * 48ull));
    mla_qb     = static_cast<__nv_bfloat16*>(bump(M * 3072ull * 2ull));
    mla_kva    = static_cast<__nv_bfloat16*>(bump(M * 576ull * 2ull));
    mla_q_abs  = static_cast<__nv_bfloat16*>(bump(M * 16ull * 512ull * 2ull));
    mla_q_pe   = static_cast<__nv_bfloat16*>(bump(M * 16ull * 64ull * 2ull));
    mla_out    = static_cast<__nv_bfloat16*>(bump(M * 16ull * 512ull * 2ull));
    idx_q      = static_cast<__nv_bfloat16*>(bump(M * 4096ull * 2ull));
    idx_k      = static_cast<__nv_bfloat16*>(bump(M * 128ull * 2ull));
    idx_w      = static_cast<__nv_bfloat16*>(bump(M * 32ull * 2ull));
    dense_gate = static_cast<__nv_bfloat16*>(bump(M * 5632ull * 2ull));
    dense_up   = static_cast<__nv_bfloat16*>(bump(M * 5632ull * 2ull));
    dense_fp8  = static_cast<uint8_t*>(bump(M * 5632ull));
    dense_sc   = static_cast<uint8_t*>(bump(M * 176ull));
    down_loc   = static_cast<__nv_bfloat16*>(bump(M * 608ull * 2ull));
    down_lat   = static_cast<__nv_bfloat16*>(bump(M * KIMI_ROUTED_HIDDEN * 2ull));
    up_loc     = static_cast<__nv_bfloat16*>(bump(M * 1216ull * 2ull));
    r_cands    = static_cast<RouterCand*>(bump(M * KIMI_TOP_K * sizeof(RouterCand)));
    r_scr      = static_cast<float*>(bump(M * KIMI_EXPERTS * 4ull));
    topk_ids   = static_cast<uint32_t*>(bump(M * KIMI_TOP_K * 4ull));
    topk_gates = static_cast<float*>(bump(M * KIMI_TOP_K * 4ull));
    moe_f32    = static_cast<float*>(bump(M * KIMI_ROUTED_HIDDEN * 4ull));
    shared_f32 = static_cast<float*>(bump(M * KIMI_HIDDEN * 4ull));
    ms_in_f32  = static_cast<float*>(bump(M * KIMI_MOE_SHARED_COLS * 4ull));
    ms_ar_f32  = static_cast<float*>(bump(M * KIMI_MOE_SHARED_COLS * 4ull));
    routed_fp8 = static_cast<uint8_t*>(bump(M * KIMI_ROUTED_HIDDEN));
    routed_sc  = static_cast<uint8_t*>(bump(M * (KIMI_ROUTED_HIDDEN / 32u)));
    if (need_taps) {
        for (int ti = 0; ti < 5; ti++) taps[ti] = static_cast<__nv_bfloat16*>(bump(M * KIMI_HIDDEN * 2ull));
    } else {
        for (int ti = 0; ti < 5; ti++) taps[ti] = nullptr;
    }
    d_toks       = static_cast<uint32_t*>(bump(M * 4ull));
    sh_stage_mla = static_cast<__nv_bfloat16*>(bump(M * 576ull * 2ull));
    sh_stage_dsa = static_cast<__nv_bfloat16*>(bump(M * KIMI_IDX_DIM * 2ull));
    sh_pf_sr     = static_cast<uint32_t*>(bump(M * 4ull));
    sh_pf_pg     = static_cast<uint32_t*>(bump(M * 4ull));
    sh_pf_off    = static_cast<uint32_t*>(bump(M * 4ull));
    initialized  = true;
    return true;
}

void PrefillWorkspace::free() {
    arena_bytes = 0;
    if (dev_ptr) { cudaFree(dev_ptr); dev_ptr = nullptr; }
    moe_sc.free();
    kda_sc.free();
    initialized = false;
    has_taps    = false;
    max_m_cap   = 0u;
}

#ifdef KIMI_HAS_PREFILL_V7
#if KIMI_DSA_PERSIST_BOUNDS && KIMI_DSA_PERSIST_BOUNDS_CHECK
bool KimiEngine::report_dsa_bounds(bool release) {
    if (!pf_bounds || !pf_bounds->check_enabled) return true;
    auto& pool = *pf_bounds;
    if (!release && ++pool.steps % 64u) return true;
    unsigned long long counters[COMM_V5_MAX_RANKS][2];
    std::memset(counters, 0xff, sizeof(counters));
    const bool read = cudaMemcpy(counters[cfg.rank], pool.mismatches, sizeof(counters[0]),
                                 cudaMemcpyDeviceToHost) == cudaSuccess;
    if (!read) counters[cfg.rank][0] = ~0ull;
    // Each rank supplies its counters and leaves other slots as the identity of bitwise AND.
    if (!kimi_comm_v5_ctrl_allreduce_and_bytes(comm, reinterpret_cast<const uint8_t*>(counters),
            reinterpret_cast<uint8_t*>(counters), sizeof(counters))) return false;
    unsigned long long pairs = 0ull, mla = 0ull;
    for (uint32_t r = 0; r < cfg.world_size; ++r) {
        if (counters[r][0] == ~0ull) return false;
        pairs += counters[r][0];
        mla += counters[r][1];
    }
    if (cfg.rank == 0u) {
        if (pool.selected_gather) {
            std::fprintf(stderr,
                "[dsa-bounds-check] %s steps=%llu ranks=%u pair_mismatches=%llu mla_mismatches=%llu\n",
                release ? "release" : "periodic", (unsigned long long)pool.steps, cfg.world_size, pairs, mla);
        } else {
            std::fprintf(stderr,
                "[dsa-bounds-check] %s steps=%llu ranks=%u pair_mismatches=%llu mla_check=disabled\n",
                release ? "release" : "periodic", (unsigned long long)pool.steps, cfg.world_size, pairs);
        }
    }
    return true;
}
#endif

kimi_prefill_v7::PrefillV7Config KimiEngine::pf_v7_config() const {
    kimi_prefill_v7::PrefillV7Config pcfg{};
    uint32_t pf_kv_len         = kv_cap;
    if (sharded_kv) {
        const uint32_t target = std::min<uint32_t>(std::max<uint32_t>(max_context_tokens, 81920u), 1048576u);
        pf_kv_len = std::max(pf_kv_len, target);
    }
    pcfg.max_chunk_m           = pf_v7_chunk_m;
    pcfg.max_kv_len            = pf_kv_len;
    pcfg.rdma_enabled          = rdma_enabled;
    pcfg.tp6_sharded_moe_dense = tp6_sharded_moe_dense;
    pcfg.need_dspark_taps      = has_dspark_loaded();
#if KIMI_PREFILL_KDA_L2_CHECK
    pcfg.check_rank = cfg.rank;
#endif
    pcfg.world_size            = cfg.world_size;
    pcfg.sharded_kv_bulk_tmp   = sharded_kv;
#if KIMI_PREFILL_SUPERCHUNK
    pcfg.superchunk = pf_super_enabled;
#endif
    return pcfg;
}

bool KimiEngine::ensure_pf_v7_ws() {
    pf_v7_ws.replicas = pf_replicas.shared ? &pf_replicas : nullptr;
    if (pf_v7_ws.initialized) return true;
#if KIMI_PREFILL_SUPERCHUNK && KIMI_PREFILL_SUPERCHUNK_CHECK
    pf_v7_ws.moe_sc.check_rank = cfg.rank;
#endif
    return pf_v7_ws.alloc(pf_v7_config());
}

#if KIMI_PACKED_PREFILL
bool KimiEngine::reserve_packed_prefill() {
    if (!packed_prefill_enabled()) return true;
    if (!ensure_pf_v7_ws()) return false;
    auto config = pf_v7_ws.cfg;
    // Keep the GEMM staging capacity, MLA head grouping, and replica schedule
    // of a standalone pass. The second member has its own sharded KV staging.
    config.max_kv_len = std::min(config.max_kv_len, kimi_prefill_v7::packed_context_cap);
    config.need_dspark_taps = false;
    if (!packed_pf_ws.alloc(config)) return false;
    packed_pf_ws.replicas = pf_v7_ws.replicas;
    return packed_pf_ws.cfg.dsa_slab_m == config.dsa_slab_m &&
           packed_pf_ws.dsa_sc.wave_cap_keys == pf_v7_ws.dsa_sc.wave_cap_keys &&
           packed_pf_ws.w_stage_attn_bytes == pf_v7_ws.w_stage_attn_bytes;
}
#endif

// Each interior checkpoint's destination: its scheduler KDA slot (all KDA layers, the slab's slot layout). `rows`:
// the pass's row count (KIMI_PREFILL_SUPERCHUNK passes above one MoE slice trace their fallback flags per slice).
static void set_prefill_kda_ckpts(KimiEngine& engine, const PrefillKdaCkpts* kda_ckpts,
                                  kimi_prefill_v7::PrefillV7RunArgs& pargs, cudaStream_t st, uint32_t rows) {
#if !KIMI_PREFILL_SUPERCHUNK
    (void)rows;
#endif
    static_assert(PrefillKdaCkpts::kMax == kimi_prefill_v7::PrefillV7RunArgs::kKdaCkptMax &&
                      kimi_prefill_v7::PrefillV7RunArgs::kKdaCkptStateFloats == SCHED_KDA_STATE_FLOATS &&
                      kimi_prefill_v7::PrefillV7RunArgs::kKdaCkptConvElems == SCHED_KDA_CONV_ELEMS,
                  "interior KDA checkpoints use the scheduler's KDA slot layout");
    if (!kda_ckpts || kda_ckpts->n == 0u) return;
    float* st_slab = sched_v7_get_kda_state_slab(engine.sched);
    __nv_bfloat16* cv_slab = sched_v7_get_kda_conv_slab(engine.sched);
    const uint64_t nk = engine.kda_states.size();
    pargs.kda_ckpt_count = kda_ckpts->n;
    // The pass is kept only if no row-coupled fallback ran in it: trace the MoE fallback flags and the MLA paths.
    engine.pf_row_coupled = 0u;
#if KIMI_PREFILL_SUPERCHUNK
    engine.pf_segmented_flags = rows > kimi_v7::MOE_V7_MAX_M;
#endif
    pargs.out_row_coupled = &engine.pf_row_coupled;
    if (engine.pf_v7_ws.moe_sign_trace &&
        cudaMemsetAsync(engine.pf_v7_ws.moe_sign_trace, 0, size_t(KIMI_NUM_LAYERS) * 4u * sizeof(uint32_t),
                        st) == cudaSuccess) {
        pargs.moe_sign_trace = engine.pf_v7_ws.moe_sign_trace;
    } else {
        engine.pf_row_coupled = 1u;  // untraced: counts as coupled, so the pass is redone
    }
    for (uint32_t i = 0u; i < kda_ckpts->n; i++) {
        pargs.kda_ckpt_rows[i]  = kda_ckpts->rows[i];
        pargs.kda_ckpt_state[i] = st_slab ? st_slab + uint64_t(kda_ckpts->slots[i]) * nk * SCHED_KDA_STATE_FLOATS
                                          : nullptr;
        pargs.kda_ckpt_conv[i]  = cv_slab ? cv_slab + uint64_t(kda_ckpts->slots[i]) * nk * SCHED_KDA_CONV_ELEMS
                                          : nullptr;
    }
}

// High-throughput v7 Chunked Prefill (M <= 4096) via kimi_prefill_v7::exec_prefill_chunk_v7!
KimiFastStatus KimiEngine::exec_prefill_v7_all(const uint32_t* tokens, uint32_t num_tokens, uint32_t start_pos,
                                               bool need_head_last, uint32_t* out_next_token,
#if KIMI_TURBO_PREFILL_DYNK
                                               uint32_t prompt_remaining,
#endif
                                               uint32_t top_logprobs
#if KIMI_COALESCE_COLD_PREFIX
                                               , const PrefillKdaCkpts* ckpts
#endif
                                               ) {
    auto abort_dist_v7 = [&]() {
        if (rdma_enabled && comm) {
            kimi_comm_v5_inject_error(comm, COMM_V5_ERR_STOPPED);
        }
    };
    if (!ensure_pf_v7_ws()) {
        abort_dist_v7();
        return KIMI_FAST_ERR_OOM;
    }
    kimi_prefill_v7::PrefillV7RunArgs pargs{};
#if KIMI_COALESCE_COLD_PREFIX
    if (ckpts) set_prefill_kda_ckpts(*this, ckpts, pargs, stream_main, num_tokens);
#endif
    pargs.layers              = layers.data();
    pargs.num_layers          = num_layers;
    pargs.embed_table         = static_cast<const __nv_bfloat16*>(embed_buf.ptr);
#if KIMI_VISION
    pargs.vision_inject       = pending_vision_inject;
#endif
    pargs.w_lm_head           = w_lm_head;
    pargs.s_lm_head           = s_lm_head;
    pargs.final_norm          = final_norm;
    pargs.out_res_norm        = out_res_norm;
    pargs.out_res_proj        = out_res_proj;
    pargs.vocab_offset        = vocab_offset;
    pargs.vocab_count         = vocab_count;
    pargs.kda_states          = kda_states.data();
    pargs.conv_hist           = conv_hist.data();
    pargs.ctx_pools           = ctx_pools.data();
    pargs.dsa_bounds_dirty    = nullptr;
    pargs.comm                = comm;
    pargs.comm_mem            = rdma_enabled ? &comm_mem : nullptr;
    pargs.dr_desc             = tp6_sharded_moe_dense ? &dr_desc : nullptr;
    pargs.decode_split_shared = opt_decode_split_shared;
    pargs.capture_dspark_taps = has_dspark_loaded();
    if (has_dspark_loaded()) {
        for (uint32_t ti = 0u; ti < 5u; ti++) {
            uint32_t tl = dspark_tap_layer(ti);
            if (tl == 0u) tl = 1u;
            if (tl > num_layers) tl = num_layers;
            pargs.dspark_tap_layers[ti] = tl;
        }
    }
    pargs.stream_main         = stream_main;
    pargs.stream_side         = stream_side;
    pargs.ev_split            = ev_split;
    pargs.ev_join             = ev_join;
    pargs.logits_local        = logits_local;
    pargs.emit_logits_only    = (sampling_temp > 0.0f);
    pargs.argmax_val          = argmax_val;
    pargs.argmax_id           = argmax_id;
    pargs.d_out_token         = d_out_tokens;
    pargs.h_pinned_token        = h_pinned_tokens;
    pargs.weights_v7_repacked   = weights_v7_repacked;
    pargs.opt_kda_inter48       = opt_kda_inter48 ? 1 : 0;
    pargs.opt_moe_prewht_fc1    = opt_moe_prewht_fc1 ? 1 : 0;
    pargs.opt_moe_postwht_4pass = opt_moe_postwht_4pass ? 1 : 0;
    pargs.moe_turbo_fp8         = turbo_prefill_fp8();
    pargs.kda_turbo_fp16        = turbo_kda_fp16();

    uint32_t pos = start_pos;
    const uint32_t end_pos = start_pos + num_tokens;
    uint32_t dspark_win_start = (end_pos > DSPARK_SLIDING_WINDOW) ? (end_pos - DSPARK_SLIDING_WINDOW) : 0u;
#if KIMI_DSPARK_CTX_WITH_TIP
    if (sched && cfg.enable_dspark) dspark_win_start -= dspark_win_start % SCHED_PAGE_TOKENS;
#endif
    uint32_t last_pred = tokens[num_tokens - 1u];
    const uint32_t max_c = pf_v7_ws.cfg.max_chunk_m;
    const bool want_pred_r0 = (out_next_token != nullptr) || (top_logprobs > 0u && cfg.rank == 0u);
    for (uint32_t off = 0u; off < num_tokens; off += max_c) {
        uint32_t m = std::min<uint32_t>(max_c, num_tokens - off);
        bool is_last = (off + m >= num_tokens);
        bool need_head = is_last && need_head_last;
        const bool chunk_in_dspark_win = (pos + m > dspark_win_start);
        pargs.capture_dspark_taps = has_dspark_loaded() && chunk_in_dspark_win;
#if KIMI_MLA_MIRROR_COMPACT
        if (batch_arena.mirror == pf_v7_ws.dev_arena) batch_arena.mirror_state.len = 0u;
#endif
        KimiFastStatus rc = kimi_prefill_v7::exec_prefill_chunk_v7(
            pf_v7_ws, pargs, tokens + off, m, pos, is_last, need_head,
            (is_last && want_pred_r0) ? &last_pred : nullptr
#if KIMI_TURBO_PREFILL_DYNK
            , prefill_dynk::eligible_rows(turbo != nullptr, m, prompt_remaining - off)
#endif
            );
        if (rc != KIMI_FAST_OK) {
            abort_dist_v7();
            return rc;
        }
        for (size_t i = 0; i < dsa_bounds_dirty.size(); i++) dsa_bounds_dirty[i] = true;

        // Ingest captured target taps into DSpark sliding-window KV cache (skip pre-window tokens!)
        if (has_dspark_ctx() && pf_v7_ws.cfg.need_dspark_taps && chunk_in_dspark_win) {
            const uint32_t skip = (pos < dspark_win_start) ? (dspark_win_start - pos) : 0u;
            const uint32_t live = m - skip;
            const __nv_bfloat16* t5[5] = {
                pf_v7_ws.taps[0] + uint64_t(skip) * KIMI_HIDDEN,
                pf_v7_ws.taps[1] + uint64_t(skip) * KIMI_HIDDEN,
                pf_v7_ws.taps[2] + uint64_t(skip) * KIMI_HIDDEN,
                pf_v7_ws.taps[3] + uint64_t(skip) * KIMI_HIDDEN,
                pf_v7_ws.taps[4] + uint64_t(skip) * KIMI_HIDDEN
            };
            if (!is_last) {
                if (live > 0u) {
                    KimiFastStatus irc = ingest_dspark_taps(t5, live, pos + skip, stream_main);
                    if (irc != KIMI_FAST_OK) {
                        abort_dist_v7();
                        return irc;
                    }
                }
                pending_dspark_taps = 0u;
                pending_dspark_ctx_preproj = false;
            } else {
                if (live > 1u) {
                    KimiFastStatus irc = ingest_dspark_taps(t5, live - 1u, pos + skip, stream_main);
                    if (irc != KIMI_FAST_OK) {
                        abort_dist_v7();
                        return irc;
                    }
                }
                for (uint32_t ti = 0u; ti < 5u; ti++) {
                    cudaMemcpyAsync(dspark_acc_taps + uint64_t(ti) * 16ull * KIMI_HIDDEN,
                                    pf_v7_ws.taps[ti] + uint64_t(m - 1u) * KIMI_HIDDEN,
                                    KIMI_HIDDEN * 2ull, cudaMemcpyDeviceToDevice, stream_main);
                }
                pending_dspark_taps = 1u;
                pending_dspark_ctx_preproj = false;
            }
        }
        // If T > 0, apply exact FP64 Philox4x32 Gumbel-Max on final token logits_local!
        const bool gumbel_last = (is_last && need_head && sampling_temp > 0.0f && w_lm_head && final_norm);
        if (gumbel_last) {
            uint64_t last_pos = uint64_t(pos) + uint64_t(m - 1u);
            KimiFastStatus grc = apply_gumbel_sampling_if_needed(&last_pos, 1u, stream_main);
            if (grc != KIMI_FAST_OK) {
                abort_dist_v7();
                return grc;
            }
            if (want_pred_r0) {
                cudaMemcpyAsync(h_pinned_tokens, d_out_tokens, sizeof(uint32_t),
                                cudaMemcpyDeviceToHost, stream_main);
            }
        }
        const bool extract_lp = (is_last && need_head && top_logprobs > 0u && w_lm_head && final_norm);
        if (extract_lp) {
            KimiFastStatus lrc = enqueue_extract_logprobs(nullptr, 1u, top_logprobs, stream_main);
            if (lrc != KIMI_FAST_OK) {
                abort_dist_v7();
                return lrc;
            }
        }
        if (gumbel_last || extract_lp || has_dspark_ctx()) {
            if (cudaStreamSynchronize(stream_main) != cudaSuccess) {
                abort_dist_v7();
                return KIMI_FAST_ERR_CUDA;
            }
        }
        if (gumbel_last && want_pred_r0) {
            last_pred = h_pinned_tokens[0];
        }
        if (extract_lp) {
            if (comm && kimi_comm_v5_get_error(comm) != COMM_V5_OK) {
                abort_dist_v7();
                return KIMI_FAST_ERR_RDMA;
            }
            KimiFastStatus flp = finalize_logprobs_synced(1u, &top_logprobs, &last_pred, &last_step_logprobs);
            if (flp != KIMI_FAST_OK) {
                abort_dist_v7();
                return flp;
            }
        }
        pos += m;
    }
    if (out_next_token) *out_next_token = last_pred;
    return KIMI_FAST_OK;
}
#endif

// MLA attention of the v5 prefill chunk: the --turbo tensor-core kernels when KIMI_TURBO_MLA_TC is compiled in and the
// engine runs with --turbo, otherwise the exact kernels with the same arguments.
static void v5_mla_prefill_causal(const KimiEngine& e, const __nv_bfloat16* q_abs, const __nv_bfloat16* q_pe,
                                  const __nv_bfloat16* kv_pages, uint32_t start_pos, uint32_t M, __nv_bfloat16* out,
                                  cudaStream_t st) {
#if defined(KIMI_TURBO_MLA_TC) && KIMI_TURBO_MLA_TC
    if (e.turbo_mla_tc()) {
        launch_mla_prefill_causal_tc(q_abs, q_pe, kv_pages, start_pos, M, out, st);
        return;
    }
#else
    (void)e;
#endif
    launch_mla_prefill_causal(q_abs, q_pe, kv_pages, start_pos, M, out, st);
}

static KimiFastStatus v5_tree_mla_attend(KimiEngine& e, const CtxV6LayerPool* pool, const __nv_bfloat16* q_abs,
                                         const __nv_bfloat16* q_pe, const uint32_t* topk_slots,
                                         const uint32_t* topk_counts, uint32_t M, __nv_bfloat16* out, cudaStream_t st) {
#if defined(KIMI_TURBO_MLA_TC) && KIMI_TURBO_MLA_TC
    if (e.turbo_mla_tc()) {
        return ctx_v6_tree_mla_attend_tc(pool, &e.mla_scratch, q_abs, q_pe, nullptr, topk_slots, topk_counts,
                                         KIMI_IDX_KEEP, M, out, st);
    }
#endif
    return ctx_v6_tree_mla_attend(pool, &e.mla_scratch, q_abs, q_pe, nullptr, topk_slots, topk_counts, KIMI_IDX_KEEP,
                                  M, out, st);
}

static inline bool run_prefill_moe_v5(const LoadedLayer& layer, PrefillWorkspace& pf, uint32_t M,
#if KIMI_TURBO_PREFILL_DYNK
                                      uint32_t l, uint32_t eligible_rows,
#endif
                                      cudaStream_t stream) {
    return kimi_v5::launch_moe_prefill_full(
#if KIMI_TURBO_PREFILL_DYNK
        l, eligible_rows,
#endif
        pf.down_lat, pf.topk_ids, pf.topk_gates, static_cast<const uint8_t*>(layer.moe_tp6_buf.ptr),
        pf.moe_f32, M, pf.moe_sc, stream, nullptr, layer.moe_layout);
}

// High-throughput v5 Chunked Prefill (M <= 1024):
//   128x128 MXFP8 GEMM + chronological KDA prefill + coalesced W_uv MLA + exact ctx_v6 DSA (>2048)
//   + bm=64 deterministic MoE prefill + comm_v5 3x-lighter Owner-Reduce + single-row lm_head!
KimiFastStatus KimiEngine::exec_prefill_chunk_v5(const uint32_t* tokens, uint32_t M, uint32_t start_pos,
                                                 bool is_last_chunk, bool need_head, uint32_t* out_next_token,
#if KIMI_TURBO_PREFILL_DYNK
                                                 uint32_t dynk_rows,
#endif
                                                 uint32_t top_logprobs) {
    if (!pf_ws.alloc(has_dspark_loaded())) return KIMI_FAST_ERR_OOM;
    (void)attn_res_take_launch_error();  // drop errors latched before this chunk
    cudaStream_t st = stream_main;
    auto& pf = pf_ws;

    cudaMemcpyAsync(pf.d_toks, tokens, uint64_t(M) * sizeof(uint32_t), cudaMemcpyHostToDevice, st);
    if (embed_buf.ptr) {
        launch_embed_gather(static_cast<const __nv_bfloat16*>(embed_buf.ptr),
                            pf.bank[0], nullptr, pf.d_toks, M, st);
    }

    uint32_t kda_idx = 0, mla_idx = 0, bank_cnt = 0;

    auto comm_pf_ar_bf16 = [&](const __nv_bfloat16* in_p, __nv_bfloat16* out_p, uint32_t rows, uint32_t cols, uint32_t pslot) {
        // BF16 cols=7168 -> <= 1024-row slices keep owner slice <= 171 * 14336 B = 2.45 MiB <= 4 MiB!
        constexpr uint32_t MAX_BF16_R = 1024u;
        for (uint32_t r0 = 0; r0 < rows; r0 += MAX_BF16_R) {
            uint32_t rc = std::min<uint32_t>(MAX_BF16_R, rows - r0);
            kimi_comm_v5_prefill_scatter_send_bf16(&comm_mem, in_p + uint64_t(r0) * cols, rc, cols, pslot, st);
            kimi_comm_v5_prefill_owner_reduce_send_bf16(&comm_mem, nullptr, rc, cols, pslot, st);
            kimi_comm_v5_prefill_gather_wait_bf16(&comm_mem, out_p + uint64_t(r0) * cols, rc, cols, pslot, st);
        }
    };

    auto comm_pf_ar_f32 = [&](const float* in_p, float* out_p, uint32_t rows, uint32_t cols, uint32_t pslot) {
        // FP32 cols=10752 -> split into <= 512-row halves so owner slice <= 86*10752*4 = 3.69 MiB <= 4 MiB!
        constexpr uint32_t MAX_F32_R = 512u;
        for (uint32_t r0 = 0; r0 < rows; r0 += MAX_F32_R) {
            uint32_t rc = std::min<uint32_t>(MAX_F32_R, rows - r0);
            kimi_comm_v5_prefill_scatter_send_f32(&comm_mem, in_p + uint64_t(r0) * cols, rc, cols, pslot, st);
            kimi_comm_v5_prefill_owner_reduce_send_f32(&comm_mem, nullptr, rc, cols, pslot, st);
            kimi_comm_v5_prefill_gather_wait_f32(&comm_mem, out_p + uint64_t(r0) * cols, rc, cols, pslot, st);
        }
    };

    auto fail_v5_gemm = [&](const char* where, uint32_t layer) -> KimiFastStatus {
        std::fprintf(stderr, "[kimi_fast r%u] exec_prefill_chunk_v5 GEMM failed at %s (l=%u M=%u v7=%d)\n",
                     cfg.rank, where, layer, M, int(weights_v7_repacked));
        if (rdma_enabled && comm) {
            kimi_comm_v5_inject_error(comm, COMM_V5_ERR_STOPPED);
        }
        if (stream_side && stream_side != st) (void)cudaStreamSynchronize(stream_side);
        (void)cudaStreamSynchronize(st);
        return KIMI_FAST_ERR_CUDA;
    };

    for (uint32_t l = 0; l < num_layers; l++) {
        const LoadedLayer& L = layers[l];
        const bool writes = ((l % KIMI_ATTN_RES_BLOCK) == 0u);

        AttnResPtrs ap_attn{};
        ap_attn.num_cands = bank_cnt + 1u;
        for (uint32_t b = 0; b < ap_attn.num_cands; b++) ap_attn.cands[b] = pf.bank[b];
        launch_attn_res_norm(ap_attn, L.attn_res_norm, L.attn_res_proj, L.input_ln,
                             pf.norm_bf16, pf.norm_fp8, pf.norm_sc, nullptr, M, st);
        if (writes && bank_cnt < KIMI_MAX_BANK) {
            bank_cnt++;
            cudaMemsetAsync(pf.bank[bank_cnt], 0, uint64_t(M) * KIMI_HIDDEN * 2ull, st);
        }
        __nv_bfloat16* prefix_ptr = pf.bank[bank_cnt];

        if (!L.is_mla) {
            if (!launch_mxfp8_prefill_gemm(pf.norm_fp8, pf.norm_sc, L.w_qkvg,                         L.s_qkvg,                         pf.q_raw, M, 2048u, KIMI_HIDDEN, st, weights_v7_repacked) ||
                !launch_mxfp8_prefill_gemm(pf.norm_fp8, pf.norm_sc, L.w_qkvg + 2048ull * 7168ull,     L.s_qkvg + 2048ull * 224ull,      pf.k_raw, M, 2048u, KIMI_HIDDEN, st, weights_v7_repacked) ||
                !launch_mxfp8_prefill_gemm(pf.norm_fp8, pf.norm_sc, L.w_qkvg + 4096ull * 7168ull,     L.s_qkvg + 4096ull * 224ull,      pf.v_raw, M, 2048u, KIMI_HIDDEN, st, weights_v7_repacked) ||
                !launch_mxfp8_prefill_gemm(pf.norm_fp8, pf.norm_sc, L.w_qkvg + 6144ull * 7168ull,     L.s_qkvg + 6144ull * 224ull,      pf.g_raw, M, 2048u, KIMI_HIDDEN, st, weights_v7_repacked) ||
                !launch_mxfp8_prefill_gemm(pf.norm_fp8, pf.norm_sc, L.w_fa, L.s_fa, pf.fa_out, M, 128u, KIMI_HIDDEN, st, weights_v7_repacked) ||
                !launch_mxfp8_prefill_gemm(pf.norm_fp8, pf.norm_sc, L.w_b,  L.s_b,  pf.b_out,  M, 16u,  KIMI_HIDDEN, st, weights_v7_repacked)) {
                return fail_v5_gemm("kda_in", l);
            }
            launch_act_quant_bf16_to_mxfp8(pf.fa_out, pf.fa_fp8, pf.fa_sc, M, 128u, nullptr, st);
            if (!launch_mxfp8_prefill_gemm(pf.fa_fp8, pf.fa_sc, L.w_fb, L.s_fb, pf.fb_out, M, 2048u, 128u, st, weights_v7_repacked)) {
                return fail_v5_gemm("kda_fb", l);
            }

            __nv_bfloat16* ch = conv_hist[kda_idx];
            kimi_v5::launch_kda_prefill_chronological(
                pf.q_raw, pf.k_raw, pf.v_raw, pf.g_raw, pf.fb_out, pf.b_out,
                L.conv_q, L.conv_k, L.conv_v, L.dt_bias, L.a_log, L.o_norm,
                ch, ch + 3u * 2048u, ch + 6u * 2048u,
                kda_states[kda_idx], pf.attn_out, pf.attn_fp8, pf.attn_sc, M, pf.kda_sc, st);
            kda_idx++;
        } else {
            auto& pool = ctx_pools[mla_idx];
            if (!launch_mxfp8_prefill_gemm(pf.norm_fp8, pf.norm_sc, L.w_qa,  L.s_qa,  pf.mla_qa,  M, 1536u, KIMI_HIDDEN, st, weights_v7_repacked) ||
                !launch_mxfp8_prefill_gemm(pf.norm_fp8, pf.norm_sc, L.w_kva, L.s_kva, pf.mla_kva, M, 576u,  KIMI_HIDDEN, st, weights_v7_repacked) ||
                !launch_mxfp8_prefill_gemm(pf.norm_fp8, pf.norm_sc, L.w_g,   L.s_g,   pf.g_raw,   M, 2048u, KIMI_HIDDEN, st, weights_v7_repacked) ||
                (L.w_idx_wk && !launch_mxfp8_prefill_gemm(pf.norm_fp8, pf.norm_sc, L.w_idx_wk, L.s_idx_wk, pf.idx_k, M, 128u, KIMI_HIDDEN, st, weights_v7_repacked)) ||
                (L.w_idx_w  && !launch_mxfp8_prefill_gemm(pf.norm_fp8, pf.norm_sc, L.w_idx_w,  L.s_idx_w,  pf.idx_w, M, 32u,  KIMI_HIDDEN, st, weights_v7_repacked))) {
                return fail_v5_gemm("mla_in", l);
            }

            launch_rms_norm_quant(pf.mla_qa, L.q_norm, nullptr, pf.mla_qr_fp8, pf.mla_qr_sc, 1536u, nullptr, M, st);
            if (!launch_mxfp8_prefill_gemm(pf.mla_qr_fp8, pf.mla_qr_sc, L.w_qb, L.s_qb, pf.mla_qb, M, 3072u, 1536u, st, weights_v7_repacked)) {
                return fail_v5_gemm("mla_qb", l);
            }
            launch_mla_absorb_q(pf.mla_qb, L.kv_b_bf16, pf.mla_q_abs, pf.mla_q_pe, nullptr, M, st, L.wuk_stride_rows);

            if (start_pos + M <= KIMI_IDX_KEEP) {
                // Fast exact dense causal MLA prefill (mathematically identical to DSA Top-2048!)
                launch_mla_kv_norm_append(pf.mla_kva, L.kv_norm, pool.d_mla_pages, start_pos, kv_cap, nullptr, M, st, nullptr);
                if (L.w_idx_wk && L.idx_knorm_w && L.idx_knorm_b) {
                    launch_dsa_k_norm_append(pf.idx_k, L.idx_knorm_w, L.idx_knorm_b, pool.d_dsa_pages,
                                             start_pos, kv_cap, nullptr, M, st, nullptr);
                }
                pool.committed_kv_len = start_pos + M;
                dsa_bounds_dirty[mla_idx] = true;
                v5_mla_prefill_causal(*this, pf.mla_q_abs, pf.mla_q_pe, pool.d_mla_pages, start_pos, M, pf.mla_out, st);
            } else {
                // Long-context (> 2048) EXACT causal Top-2048 DSA + certified page pruning via ctx_v6!
                if (L.w_idx_wq) {
                    if (!launch_mxfp8_prefill_gemm(pf.mla_qr_fp8, pf.mla_qr_sc, L.w_idx_wq, L.s_idx_wq, pf.idx_q, M, 4096u, 1536u, st, weights_v7_repacked)) {
                        return fail_v5_gemm("mla_idx_wq", l);
                    }
                }
                if (dsa_bounds_dirty[mla_idx]) {
                    KimiFastStatus brc = ctx_v6_dsa_rebuild_bounds(&pool, pool.committed_kv_len, st);
                    if (brc != KIMI_FAST_OK) return brc;
                    dsa_bounds_dirty[mla_idx] = false;
                }
                const uint32_t seq_path[16] = {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15};
                for (uint32_t b0 = 0; b0 < M; b0 += 16u) {
                    uint32_t bm = std::min<uint32_t>(16u, M - b0);
                    KimiFastStatus rc = ctx_v6_mla_stage_kv(&pool, pf.mla_kva + uint64_t(b0) * 576u, L.kv_norm, bm, st);
                    if (rc != KIMI_FAST_OK) return rc;
                    if (L.w_idx_wk && L.idx_knorm_w && L.idx_knorm_b) {
                        rc = ctx_v6_dsa_stage_keys(&pool, pf.idx_k + uint64_t(b0) * 128u, L.idx_knorm_w, L.idx_knorm_b, bm, st);
                        if (rc != KIMI_FAST_OK) return rc;
                    }
                    if (pool.committed_kv_len + bm <= KIMI_IDX_KEEP) {
                        rc = v5_tree_mla_attend(*this, &pool, pf.mla_q_abs + uint64_t(b0) * 16u * 512u,
                                                pf.mla_q_pe + uint64_t(b0) * 16u * 64u, nullptr, nullptr, bm,
                                                pf.mla_out + uint64_t(b0) * 16u * 512u, st);
                    } else {
                        rc = ctx_v6_dsa_select_topk(
                            &pool, &dsa_scratch, pf.idx_q + uint64_t(b0) * 4096u,
                            pf.idx_w + uint64_t(b0) * 32u, nullptr, nullptr, nullptr,
                            bm, KIMI_IDX_KEEP, 1u, 1u,
                            dsa_topk_slots, dsa_topk_pos, dsa_topk_scores, dsa_topk_counts, nullptr, st);
                        if (rc != KIMI_FAST_OK) return rc;
                        rc = v5_tree_mla_attend(*this, &pool, pf.mla_q_abs + uint64_t(b0) * 16u * 512u,
                                                pf.mla_q_pe + uint64_t(b0) * 16u * 64u, dsa_topk_slots,
                                                dsa_topk_counts, bm, pf.mla_out + uint64_t(b0) * 16u * 512u, st);
                    }
                    if (rc != KIMI_FAST_OK) return rc;
                    rc = ctx_v6_commit_tree_path(&pool, seq_path, bm, 0u, st);
                    if (rc != KIMI_FAST_OK) return rc;
                }
            }

            if (L.wuv_packed) {
                kimi_v5::launch_mla_unabsorb_v_coalesced(
                    pf.mla_out, L.wuv_packed, pf.g_raw, pf.attn_out, pf.attn_fp8, pf.attn_sc, M, st);
            } else {
                launch_mla_unabsorb_v_gate_quant(pf.mla_out, L.kv_b_bf16, pf.g_raw,
                                                 pf.attn_out, pf.attn_fp8, pf.attn_sc, nullptr, M, st);
            }
            mla_idx++;
        }

        // o_proj + comm_v5 3x-lighter Prefill Owner-Reduce / AllGather!
        if (!launch_mxfp8_prefill_gemm(pf.attn_fp8, pf.attn_sc, L.w_o, L.s_o, pf.proj_out, M, KIMI_HIDDEN, 2048u, st, weights_v7_repacked)) {
            return fail_v5_gemm("o_proj", l);
        }
        if (rdma_enabled) comm_pf_ar_bf16(pf.proj_out, pf.ar_out, M, KIMI_HIDDEN, 0u);
        launch_add_residual_bf16(prefix_ptr, rdma_enabled ? pf.ar_out : pf.proj_out, nullptr, KIMI_HIDDEN, nullptr, M, st);

        // Sub-layer B: Block AttnRes + post_attention_layernorm
        AttnResPtrs ap_mlp{};
        ap_mlp.num_cands = bank_cnt + 1u;
        for (uint32_t b = 0; b < ap_mlp.num_cands; b++) ap_mlp.cands[b] = pf.bank[b];
        launch_attn_res_norm(ap_mlp, L.mlp_res_norm, L.mlp_res_proj, L.post_attn_ln,
                             pf.norm_bf16, pf.norm_fp8, pf.norm_sc, nullptr, M, st);

        if (L.is_dense_ffn) {
            if (!launch_mxfp8_prefill_gemm(pf.norm_fp8, pf.norm_sc, L.w_dense_gate, L.s_dense_gate, pf.dense_gate, M, 5632u, KIMI_HIDDEN, st, weights_v7_repacked) ||
                !launch_mxfp8_prefill_gemm(pf.norm_fp8, pf.norm_sc, L.w_dense_up,   L.s_dense_up,   pf.dense_up,   M, 5632u, KIMI_HIDDEN, st, weights_v7_repacked)) {
                return fail_v5_gemm("dense_gate_up", l);
            }
            launch_situ_quant(pf.dense_gate, pf.dense_up, pf.dense_fp8, pf.dense_sc, 5632u, nullptr, M, st);
            if (!launch_mxfp8_prefill_gemm(pf.dense_fp8, pf.dense_sc, L.w_dense_down, L.s_dense_down, pf.proj_out, M, KIMI_HIDDEN, 5632u, st, weights_v7_repacked)) {
                return fail_v5_gemm("dense_down", l);
            }
            if (rdma_enabled) comm_pf_ar_bf16(pf.proj_out, pf.ar_out, M, KIMI_HIDDEN, 1u);
            launch_add_residual_bf16(prefix_ptr, rdma_enabled ? pf.ar_out : pf.proj_out, nullptr, KIMI_HIDDEN, nullptr, M, st);
        } else {
            // Fork Shared k2 in 16-row slices on stream_side!
            cudaEventRecord(ev_split, st);
            cudaStreamWaitEvent(stream_side, ev_split, 0);
            if (L.shared_gate_k2) {
                for (uint32_t r0 = 0; r0 < M; r0 += 16u) {
                    uint32_t rm = std::min<uint32_t>(16u, M - r0);
                    launch_shared_k2_mlp(pf.norm_bf16 + uint64_t(r0) * KIMI_HIDDEN,
                                         L.shared_gate_k2, L.shared_up_k2, L.shared_down_k2,
                                         L.shared_scales, shared_bt,
                                         pf.shared_f32 + uint64_t(r0) * KIMI_HIDDEN,
                                         nullptr, rm, stream_side, shared_part);
                }
            }
            cudaEventRecord(ev_join, stream_side);

            if (tp6_sharded_moe_dense) {
                launch_router_bf16_local_topk16(pf.norm_bf16, L.w_router, L.router_bias,
                                                L.router_offset, L.router_count,
                                                pf.r_cands, pf.r_scr, nullptr, M, st);
                if (!launch_mxfp8_prefill_gemm(pf.norm_fp8, pf.norm_sc, L.w_down_proj, L.s_down_proj,
                                               pf.down_loc, M, L.down_count, KIMI_HIDDEN, st, weights_v7_repacked)) {
                    return fail_v5_gemm("down_proj_tp6", l);
                }
                // Sub-batched 256-row ragged down_proj + router AllGather (360 KiB <= 704 KiB!)
                for (uint32_t r0 = 0; r0 < M; r0 += 256u) {
                    uint32_t rm = std::min<uint32_t>(256u, M - r0);
                    kimi_comm_v5_allgather_down_router_send(
                        &comm_mem, &dr_desc, pf.down_loc + uint64_t(r0) * L.down_count,
                        reinterpret_cast<const CommV5RouterCand*>(pf.r_cands + uint64_t(r0) * KIMI_TOP_K),
                        rm, COMM_V5_SLOT_DOWN_ROUTER_AG, st);
                    kimi_comm_v5_allgather_down_router_wait(
                        &comm_mem, &dr_desc, pf.down_lat + uint64_t(r0) * KIMI_ROUTED_HIDDEN,
                        nullptr, nullptr, pf.topk_gates + uint64_t(r0) * KIMI_TOP_K,
                        pf.topk_ids + uint64_t(r0) * KIMI_TOP_K,
                        rm, COMM_V5_SLOT_DOWN_ROUTER_AG, st);
                }
            } else {
                launch_router_bf16_topk16(pf.norm_bf16, L.w_router, L.router_bias,
                                          pf.topk_ids, pf.topk_gates, pf.r_scr, nullptr, M, st);
                if (!launch_mxfp8_prefill_gemm(pf.norm_fp8, pf.norm_sc, L.w_down_proj, L.s_down_proj,
                                               pf.down_lat, M, KIMI_ROUTED_HIDDEN, KIMI_HIDDEN, st, weights_v7_repacked)) {
                    return fail_v5_gemm("down_proj", l);
                }
            }

            // Complete deterministic bm=64 Trellis k1p5 MoE prefill (kernels_v5!)
            if (L.moe_tp6_buf.ptr) {
                if (!run_prefill_moe_v5(L, pf, M,
#if KIMI_TURBO_PREFILL_DYNK
                                        l, dynk_rows,
#endif
                                        st)) {
                    return fail_v5_gemm("moe_prefill_full", l);
                }
            } else {
                cudaMemsetAsync(pf.moe_f32, 0, uint64_t(M) * KIMI_ROUTED_HIDDEN * 4ull, st);
            }

            cudaStreamWaitEvent(st, ev_join, 0);
            launch_pack_moe_shared_f32(pf.moe_f32, L.shared_gate_k2 ? pf.shared_f32 : nullptr,
                                       pf.ms_in_f32, nullptr, M, st);
            const float* ms_full = pf.ms_in_f32;
            if (rdma_enabled) {
                comm_pf_ar_f32(pf.ms_in_f32, pf.ms_ar_f32, M, KIMI_MOE_SHARED_COLS, 2u);
                ms_full = pf.ms_ar_f32;
            }
            launch_routed_norm_quant_packed_f32(ms_full, L.routed_norm, pf.routed_fp8, pf.routed_sc, nullptr, M, st);

            if (tp6_sharded_moe_dense) {
                if (!launch_mxfp8_prefill_gemm(pf.routed_fp8, pf.routed_sc, L.w_up_proj, L.s_up_proj,
                                               pf.up_loc, M, L.up_count, KIMI_ROUTED_HIDDEN, st, weights_v7_repacked)) {
                    return fail_v5_gemm("up_proj_tp6", l);
                }
                for (uint32_t r0 = 0; r0 < M; r0 += 256u) {
                    uint32_t rm = std::min<uint32_t>(256u, M - r0);
                    launch_comm_v5_up_allgather_add_residual_f32(
                        comm_mem, pf.up_loc + uint64_t(r0) * L.up_count, L.up_count,
                        ms_full + uint64_t(r0) * KIMI_MOE_SHARED_COLS,
                        prefix_ptr + uint64_t(r0) * KIMI_HIDDEN,
                        nullptr, rm, COMM_V5_SLOT_UP_AG, st, opt_decode_split_shared);
                }
            } else {
                if (!launch_mxfp8_prefill_gemm(pf.routed_fp8, pf.routed_sc, L.w_up_proj, L.s_up_proj,
                                               pf.proj_out, M, KIMI_HIDDEN, KIMI_ROUTED_HIDDEN, st, weights_v7_repacked)) {
                    return fail_v5_gemm("up_proj", l);
                }
                launch_add_routed_shared_residual_f32(prefix_ptr, pf.proj_out, ms_full, nullptr, M, st);
            }
        }

        if (has_dspark_loaded()) {
            uint32_t layer_1b = l + 1u;
            for (uint32_t ti = 0; ti < 5u; ti++) {
                if (layer_1b == dspark_tap_layer(ti)) {
                    cudaMemcpyAsync(pf.taps[ti], prefix_ptr, uint64_t(M) * KIMI_HIDDEN * 2ull,
                                    cudaMemcpyDeviceToDevice, st);
                }
            }
        }
    }

    return finish_prefill_chunk_v5(M, start_pos, bank_cnt, is_last_chunk, need_head, out_next_token,
                                   top_logprobs);
}

// A failed prefill lm_head GEMV launch leaves logits_local stale: fault comm_v5 so no rank samples or gathers
// from it (peers blocked in the argmax / logprob collectives abort), drain the stream and fail the request.
static KimiFastStatus fail_prefill_lm_head(KimiEngine& e, const char* where, cudaStream_t st) {
    std::fprintf(stderr, "[kimi_fast r%u] %s lm_head GEMV launch failed\n", e.cfg.rank, where);
    if (e.rdma_enabled && e.comm) kimi_comm_v5_inject_error(e.comm, COMM_V5_ERR_CUDA);
    (void)cudaStreamSynchronize(st);
    return KIMI_FAST_ERR_CUDA;
}

// exec_prefill_chunk_v5 tail: DSpark tap ingest, single-row lm_head on the final prompt token,
// stream sync and comm_v5 error check.
KimiFastStatus KimiEngine::finish_prefill_chunk_v5(uint32_t M, uint32_t start_pos, uint32_t bank_cnt,
                                                   bool is_last_chunk, bool need_head, uint32_t* out_next_token,
                                                   uint32_t top_logprobs) {
    cudaStream_t st = stream_main;
    auto& pf = pf_ws;

    // Ingest target taps into DSpark sliding-window KV cache (supports both NVFP4 & MXFP8 DSpark)!
    if (has_dspark_ctx()) {
        const __nv_bfloat16* t5[5] = {pf.taps[0], pf.taps[1], pf.taps[2], pf.taps[3], pf.taps[4]};
        if (!is_last_chunk) {
            KimiFastStatus irc = ingest_dspark_taps(t5, M, start_pos, st);
            if (irc != KIMI_FAST_OK) return irc;
            pending_dspark_taps = 0u;
            pending_dspark_ctx_preproj = false;
        } else {
            if (M > 1u) {
                KimiFastStatus irc = ingest_dspark_taps(t5, M - 1u, start_pos, st);
                if (irc != KIMI_FAST_OK) return irc;
            }
            for (uint32_t ti = 0; ti < 5u; ti++) {
                cudaMemcpyAsync(dspark_acc_taps + uint64_t(ti) * 16ull * KIMI_HIDDEN,
                                pf.taps[ti] + uint64_t(M - 1u) * KIMI_HIDDEN,
                                KIMI_HIDDEN * 2ull, cudaMemcpyDeviceToDevice, st);
            }
            pending_dspark_taps = 1u;
            pending_dspark_ctx_preproj = false;
        }
    }

    // Compute lm_head ONLY on the SINGLE final prompt token (M - 1)!
    if (is_last_chunk && need_head && w_lm_head && final_norm) {
        for (uint32_t b = 0; b <= bank_cnt; b++) {
            cudaMemcpyAsync(attn_bank[b], pf.bank[b] + uint64_t(M - 1u) * KIMI_HIDDEN,
                            KIMI_HIDDEN * 2ull, cudaMemcpyDeviceToDevice, st);
        }
        AttnResPtrs ap_out{};
        ap_out.num_cands = bank_cnt + 1u;
        for (uint32_t b = 0; b < ap_out.num_cands; b++) ap_out.cands[b] = attn_bank[b];
        launch_attn_res_norm(ap_out, out_res_norm, out_res_proj, final_norm,
                             norm_bf16, norm_fp8, norm_sc, nullptr, 1u, st);
        Fp8Seg lm_seg = {w_lm_head, s_lm_head, logits_local, vocab_count};
        if (!launch_mxfp8_gemv_multi(norm_fp8, norm_sc, &lm_seg, 1u, KIMI_HIDDEN, nullptr, 1u, nullptr, st)) {
            return fail_prefill_lm_head(*this, "exec_prefill_chunk_v5", st);
        }
        if (sampling_temp > 0.0f) {
            uint64_t last_pos = uint64_t(start_pos) + uint64_t(M - 1u);
            KimiFastStatus grc = apply_gumbel_sampling_if_needed(&last_pos, 1u, st);
            if (grc != KIMI_FAST_OK) return grc;
        } else {
            launch_vocab_local_argmax(logits_local, vocab_offset, vocab_count,
                                      argmax_val, argmax_id, nullptr, 1u, st);
            if (attn_res_take_launch_error() != cudaSuccess) {
                if (rdma_enabled && comm) {
                    kimi_comm_v5_inject_error(comm, COMM_V5_ERR_STOPPED);
                }
                (void)cudaStreamSynchronize(st);
                return KIMI_FAST_ERR_CUDA;
            }
            if (rdma_enabled) {
                launch_comm_v5_argmax_allgather(comm_mem, argmax_val, argmax_id,
                                                nullptr, 1u, d_out_tokens, COMM_V5_SLOT_ARGMAX_AG, st);
            } else {
                cudaMemcpyAsync(d_out_tokens, argmax_id, sizeof(uint32_t), cudaMemcpyDeviceToDevice, st);
            }
        }
        const bool extract_lp = (top_logprobs > 0u);
        if (extract_lp) {
            KimiFastStatus lrc = enqueue_extract_logprobs(nullptr, 1u, top_logprobs, st);
            if (lrc != KIMI_FAST_OK) return lrc;
        }
        const bool want_pred_r0 = (out_next_token != nullptr) || (extract_lp && cfg.rank == 0u);
        if (want_pred_r0) {
            cudaMemcpyAsync(h_pinned_tokens, d_out_tokens, sizeof(uint32_t), cudaMemcpyDeviceToHost, st);
        }
        cudaError_t serr = cudaStreamSynchronize(st);
        if (serr != cudaSuccess) {
            std::fprintf(stderr, "[kimi_fast r%u] prefill cudaStreamSynchronize failed: %s\n",
                         cfg.rank, cudaGetErrorString(serr));
            return KIMI_FAST_ERR_CUDA;
        }
        if (extract_lp) {
            if (comm && kimi_comm_v5_get_error(comm) != COMM_V5_OK) return KIMI_FAST_ERR_RDMA;
            uint32_t tok_pred = h_pinned_tokens[0];
            KimiFastStatus flp = finalize_logprobs_synced(1u, &top_logprobs, &tok_pred, &last_step_logprobs);
            if (flp != KIMI_FAST_OK) return flp;
        }
        if (out_next_token) *out_next_token = h_pinned_tokens[0];
    } else {
        cudaError_t serr = cudaStreamSynchronize(st);
        if (serr != cudaSuccess) {
            std::fprintf(stderr, "[kimi_fast r%u] prefill cudaStreamSynchronize failed: %s\n",
                         cfg.rank, cudaGetErrorString(serr));
            return KIMI_FAST_ERR_CUDA;
        }
    }
    if (comm) {
        CommV5Status cerr = kimi_comm_v5_get_error(comm);
        if (cerr != COMM_V5_OK) {
            std::fprintf(stderr, "[kimi_fast r%u] prefill comm_v5 error=%d (first=%llu err=%llu gpu=%llu stop=%llu M=%u start=%u)\n",
                         cfg.rank, int(cerr),
                         (unsigned long long)(comm_mem.ctl ? comm_mem.ctl->first_err : 0ull),
                         (unsigned long long)(comm_mem.ctl ? comm_mem.ctl->err : 0ull),
                         (unsigned long long)(comm_mem.ctl ? comm_mem.ctl->gpu_err : 0ull),
                         (unsigned long long)(comm_mem.ctl ? comm_mem.ctl->stop : 0ull),
                         M, start_pos);
            return KIMI_FAST_ERR_RDMA;
        }
    }
    return KIMI_FAST_OK;
}

// ========================================================================
// v8 Continuous Batching (C=1..16) + 1M-3M 6-Way Sharded BF16 KV + Prefix Cache

#ifdef KIMI_HAS_PREFILL_V7
static KimiFastStatus sharded_mla_v7_cb(
    void* user,
    uint32_t mla_idx,
    const LoadedLayer& L,
    const __nv_bfloat16* mla_qb,
    const __nv_bfloat16* mla_kva,
    const __nv_bfloat16* idx_k,
    const __nv_bfloat16* idx_q,
    const __nv_bfloat16* idx_w,
    const __nv_bfloat16* g_raw,
    uint32_t kv_start_pos,
    uint32_t sub_m,
    __nv_bfloat16* attn_out,
    uint8_t* attn_fp8,
    uint8_t* attn_sc,
    cudaStream_t st)
{
    auto* ctx = static_cast<ShardedMlaV7Ctx*>(user);
    KimiEngine& e = *ctx->eng;
    auto& ba = e.batch_arena;

    const __nv_bfloat16* mla_base = nullptr;
    uint64_t page_stride = 0ull;
    if (sched_v7_get_mla_layer_view(e.sched, mla_idx, &mla_base, &page_stride) != SCHED_OK) {
        return KIMI_FAST_ERR_INVALID_ARG;
    }
    const __nv_bfloat16* dsa_layer_base = ctx->dsa_slab + uint64_t(mla_idx) * SCHED_PAGE_TOKENS * KIMI_IDX_DIM;
    const uint64_t dsa_page_stride = uint64_t(ctx->n_mla_total) * SCHED_PAGE_TOKENS * KIMI_IDX_DIM;
    const uint32_t wave_m = std::min<uint32_t>(std::max<uint32_t>(ctx->wave_m, CTX_V6_MAX_TREE_M), BatchExecArena::MAX_B);
    // COMM_V5_DECODE_SLOT_BYTES (720,896 B) / row_bytes (24,592 B) = 29 max rows; 24 keeps clean 3-round split for W=64!
    constexpr uint32_t DSA_AG_MAX_ROWS = 24u;

    for (uint32_t r0 = 0u; r0 < sub_m; r0 += wave_m) {
        const uint32_t rw = std::min<uint32_t>(wave_m, sub_m - r0);
        const uint32_t wave_comm_len = kv_start_pos + r0;
        const uint32_t wave_lp = (wave_comm_len + SCHED_PAGE_TOKENS - 1u) >> SCHED_PAGE_SHIFT;
        uint32_t wave_own = 0u;
        for (uint32_t lp = 0u; lp < wave_lp; lp++) {
            if (ctx->seq_pages[lp] != SCHED_INVALID_SLOT && sched_page_owner(ctx->seq_pages[lp], lp, ctx->kv_world) == ctx->kv_rank) {
                wave_own++;
            }
        }
        const bool wave_dsa = (wave_comm_len + rw > KIMI_IDX_KEEP);

        launch_mla_kv_norm_append(mla_kva + uint64_t(r0) * 576ull, L.kv_norm,
                                  nullptr, 0u, rw, nullptr, rw, st, ba.kv_normed);
        if (L.w_idx_wk && L.idx_knorm_w && L.idx_knorm_b) {
            launch_dsa_k_norm_append(idx_k + uint64_t(r0) * KIMI_IDX_DIM,
                                     L.idx_knorm_w, L.idx_knorm_b,
                                     nullptr, 0u, rw, nullptr, rw, st, ba.dsa_normed);
        }
        launch_mla_absorb_q(mla_qb + uint64_t(r0) * 3072ull, L.kv_b_bf16,
                            ba.mla_q_abs, ba.mla_q_pe, nullptr, rw, st, L.wuk_stride_rows);

        if (wave_dsa) {
            KimiFastStatus dsa_st =
#if defined(KIMI_TURBO_DSA_TC) && KIMI_TURBO_DSA_TC
                e.turbo_dsa_tc()
                    ? ctx_v6_dsa_select_topk_strided_tc(
                          dsa_layer_base, dsa_page_stride, ctx->max_local_kv_pages,
                          ba.d_lpt, wave_lp, ba.d_owned, wave_own,
                          wave_comm_len, ba.dsa_normed, rw, ctx->include_staged,
                          idx_q + uint64_t(r0) * 4096ull,
                          idx_w + uint64_t(r0) * 32ull, nullptr,
                          nullptr, nullptr, rw, KIMI_IDX_KEEP,
                          ba.dsa_scr_scores, ba.dsa_scr_pos, ba.dsa_scr_slots, ba.dsa_scr_cap,
                          ba.dsa_hist, ba.dsa_meta,
                          ba.dsa_loc_slots, ba.dsa_loc_pos, ba.dsa_loc_scores, ba.dsa_loc_counts, st)
                    :
#endif
                ctx_v6_dsa_select_topk_strided(
                    dsa_layer_base, dsa_page_stride, ctx->max_local_kv_pages,
                    ba.d_lpt, wave_lp, ba.d_owned, wave_own,
                    wave_comm_len, ba.dsa_normed, rw, ctx->include_staged,
                    idx_q + uint64_t(r0) * 4096ull,
                    idx_w + uint64_t(r0) * 32ull, nullptr,
                    nullptr, nullptr, rw, KIMI_IDX_KEEP,
                    ba.dsa_scr_scores, ba.dsa_scr_pos, ba.dsa_scr_slots, ba.dsa_scr_cap,
                    ba.dsa_hist, ba.dsa_meta,
                    ba.dsa_loc_slots, ba.dsa_loc_pos, ba.dsa_loc_scores, ba.dsa_loc_counts, st);
            if (dsa_st != KIMI_FAST_OK) return dsa_st;

            for (uint32_t s0 = 0u; s0 < rw; s0 += DSA_AG_MAX_ROWS) {
                const uint32_t sm = std::min<uint32_t>(DSA_AG_MAX_ROWS, rw - s0);
                launch_comm_v5_dsa_topk_allgather(
                    e.comm_mem,
                    ba.dsa_loc_scores + uint64_t(s0) * KIMI_IDX_KEEP,
                    ba.dsa_loc_pos    + uint64_t(s0) * KIMI_IDX_KEEP,
                    ba.dsa_loc_slots  + uint64_t(s0) * KIMI_IDX_KEEP,
                    ba.dsa_loc_counts + s0,
                    sm, KIMI_IDX_KEEP,
                    ba.dsa_rk_scores  + uint64_t(s0) * ctx->kv_world * KIMI_IDX_KEEP,
                    ba.dsa_rk_pos     + uint64_t(s0) * ctx->kv_world * KIMI_IDX_KEEP,
                    ba.dsa_rk_slots   + uint64_t(s0) * ctx->kv_world * KIMI_IDX_KEEP,
                    ba.dsa_rk_counts  + uint64_t(s0) * ctx->kv_world,
                    COMM_V5_SLOT_AUX, st);
            }
            for (uint32_t s0 = 0u; s0 < rw; s0 += CTX_V6_MAX_M) {
                const uint32_t sm = std::min<uint32_t>(CTX_V6_MAX_M, rw - s0);
                if (ctx_v6_dsa_merge_ranks_topk(
                        ba.dsa_rk_scores  + uint64_t(s0) * ctx->kv_world * KIMI_IDX_KEEP,
                        ba.dsa_rk_pos     + uint64_t(s0) * ctx->kv_world * KIMI_IDX_KEEP,
                        ba.dsa_rk_slots   + uint64_t(s0) * ctx->kv_world * KIMI_IDX_KEEP,
                        ba.dsa_rk_counts  + uint64_t(s0) * ctx->kv_world,
                        sm, ctx->kv_world, KIMI_IDX_KEEP,
                        ba.dsa_glb_slots  + uint64_t(s0) * KIMI_IDX_KEEP,
                        ba.dsa_glb_pos    + uint64_t(s0) * KIMI_IDX_KEEP,
                        ba.dsa_glb_scores + uint64_t(s0) * KIMI_IDX_KEEP,
                        ba.dsa_glb_counts + s0, st) != KIMI_FAST_OK) {
                    return KIMI_FAST_ERR_CUDA;
                }
            }

            // Unique-Union buffers (uu_buf_A/B, uu_unique_keys, gathered_kv) are bounded at CTX_V6_MAX_TREE_M (16)
            // rows = 32,768 worst-case unique keys; sub-slice UU+attend by <=16 while passing full rw-row ba.kv_normed!
            for (uint32_t s0 = 0u; s0 < rw; s0 += CTX_V6_MAX_TREE_M) {
                const uint32_t sm = std::min<uint32_t>(CTX_V6_MAX_TREE_M, rw - s0);
                fill_sh_pf_wave_kernel<<<1, 64, 0, st>>>(
                    ba.uu_row_mode, ba.uu_row_comm,
                    ba.d_batch_gath_descs,
                    ba.gathered_kv, ba.kv_normed, ba.uu_remap_slots, ba.uu_row_out_cnts,
                    sm, 0u, wave_comm_len,
                    CTX_V6_MAX_TREE_M * KIMI_IDX_KEEP, KIMI_IDX_KEEP,
                    rw, CTX_V6_GATH_UNIQUE_INDEXED);
                e.launch_uu_and_compact_kv(
                    mla_base, page_stride, ctx->max_local_kv_pages,
                    0u, sm, 0u,
                    ba.dsa_glb_slots + uint64_t(s0) * KIMI_IDX_KEEP,
                    ba.dsa_glb_counts + s0,
                    nullptr,
                    sm * KIMI_IDX_KEEP, false, ba.gathered_kv, st);
                KimiFastStatus gath_st =
#if defined(KIMI_TURBO_MLA_TC) && KIMI_TURBO_MLA_TC
                    e.turbo_mla_tc()
                        ? ctx_v6_mla_attend_gathered_batched_tc(
                              ba.d_batch_gath_descs, ba.d_row_seq_map, 1u, sm, KIMI_IDX_KEEP,
                              &e.mla_scratch,
                              ba.mla_q_abs + uint64_t(s0) * 16ull * 512ull,
                              ba.mla_q_pe  + uint64_t(s0) * 16ull * 64ull,
                              ba.mla_out   + uint64_t(s0) * 16ull * 512ull, st)
                        :
#endif
                    ctx_v6_mla_attend_gathered_batched_with_layout(CTX_V6_DESC_KEYS_ALIGNED16,
                        ba.d_batch_gath_descs, ba.d_row_seq_map, 1u, sm, KIMI_IDX_KEEP,
                        &e.mla_scratch,
                        ba.mla_q_abs + uint64_t(s0) * 16ull * 512ull,
                        ba.mla_q_pe  + uint64_t(s0) * 16ull * 64ull,
                        ba.mla_out   + uint64_t(s0) * 16ull * 512ull, st);
                if (gath_st != KIMI_FAST_OK) {
                    return KIMI_FAST_ERR_CUDA;
                }
            }
        } else if (wave_m > CTX_V6_MAX_TREE_M) {
            // Single-wave wide dense causal attention (<=64 rows, <=2048 committed keys) via SHARED_PLUS_STAGED!
            fill_sh_pf_wave_kernel<<<1, 64, 0, st>>>(
                ba.uu_row_mode, ba.uu_row_comm,
                ba.d_batch_gath_descs,
                (wave_comm_len > 0u) ? ba.shared_kv : nullptr, ba.kv_normed,
                nullptr, nullptr,
                rw, 1u, wave_comm_len,
                wave_comm_len, KIMI_IDX_KEEP,
                rw, CTX_V6_GATH_SHARED_PLUS_STAGED);
            if (wave_comm_len > 0u) {
                e.launch_uu_and_compact_kv(
                    mla_base, page_stride, ctx->max_local_kv_pages,
                    0u, 1u, 0u,
                    nullptr, nullptr, nullptr,
                    wave_comm_len, false, ba.gathered_kv, st);
                scatter_uu_to_shared_kv_kernel<<<std::min<uint32_t>(wave_comm_len, 128u), 128, 0, st>>>(
                    ba.gathered_kv, ba.uu_remap_slots, ba.uu_meta, wave_comm_len, ba.shared_kv);
            }
            KimiFastStatus gath_st =
#if defined(KIMI_TURBO_MLA_TC) && KIMI_TURBO_MLA_TC
                e.turbo_mla_tc()
                    ? ctx_v6_mla_attend_gathered_batched_tc(
                          ba.d_batch_gath_descs, ba.d_row_seq_map, 1u, rw, KIMI_IDX_KEEP,
                          &e.mla_scratch, ba.mla_q_abs, ba.mla_q_pe, ba.mla_out, st)
                    :
#endif
                ctx_v6_mla_attend_gathered_batched_with_layout(CTX_V6_DESC_KEYS_ALIGNED16,
                    ba.d_batch_gath_descs, ba.d_row_seq_map, 1u, rw, KIMI_IDX_KEEP,
                    &e.mla_scratch, ba.mla_q_abs, ba.mla_q_pe, ba.mla_out, st);
            if (gath_st != KIMI_FAST_OK) {
                return KIMI_FAST_ERR_CUDA;
            }
        } else {
            fill_sh_pf_wave_kernel<<<1, 64, 0, st>>>(
                ba.uu_row_mode, ba.uu_row_comm,
                ba.d_batch_gath_descs,
                ba.gathered_kv, ba.kv_normed, ba.uu_remap_slots, ba.uu_row_out_cnts,
                rw, 1u, wave_comm_len,
                CTX_V6_MAX_TREE_M * KIMI_IDX_KEEP, KIMI_IDX_KEEP,
                rw, CTX_V6_GATH_UNIQUE_INDEXED);
            e.launch_uu_and_compact_kv(
                mla_base, page_stride, ctx->max_local_kv_pages,
                0u, rw, 0u,
                nullptr, nullptr, ba.d_kda_st,
                wave_comm_len, false, ba.gathered_kv, st);
            KimiFastStatus gath_st =
#if defined(KIMI_TURBO_MLA_TC) && KIMI_TURBO_MLA_TC
                e.turbo_mla_tc()
                    ? ctx_v6_mla_attend_gathered_batched_tc(
                          ba.d_batch_gath_descs, ba.d_row_seq_map, 1u, rw, KIMI_IDX_KEEP,
                          &e.mla_scratch, ba.mla_q_abs, ba.mla_q_pe, ba.mla_out, st)
                    :
#endif
                ctx_v6_mla_attend_gathered_batched_with_layout(CTX_V6_DESC_KEYS_ALIGNED16,
                    ba.d_batch_gath_descs, ba.d_row_seq_map, 1u, rw, KIMI_IDX_KEEP,
                    &e.mla_scratch, ba.mla_q_abs, ba.mla_q_pe, ba.mla_out, st);
            if (gath_st != KIMI_FAST_OK) {
                return KIMI_FAST_ERR_CUDA;
            }
        }

        if (L.wuv_packed) {
            kimi_v5::launch_mla_unabsorb_v_coalesced(
                ba.mla_out, L.wuv_packed,
                g_raw    + uint64_t(r0) * 2048ull,
                attn_out + uint64_t(r0) * 2048ull,
                attn_fp8 + uint64_t(r0) * 2048ull,
                attn_sc  + uint64_t(r0) * 64ull,
                rw, st);
        } else {
            launch_mla_unabsorb_v_gate_quant(
                ba.mla_out, L.kv_b_bf16,
                g_raw    + uint64_t(r0) * 2048ull,
                attn_out + uint64_t(r0) * 2048ull,
                attn_fp8 + uint64_t(r0) * 2048ull,
                attn_sc  + uint64_t(r0) * 64ull,
                nullptr, rw, st);
        }

        // Commit wave's normalized MLA KV & DSA K into 6-way sharded sched_v7 pages (zero H2D copies!)
        if (sched_v7_launch_batched_mla_kv_write_dev(
                e.sched, mla_idx, ba.kv_normed,
                ctx->d_sh_pf_sr, ctx->d_sh_pf_pg + r0, ctx->d_sh_pf_off + r0, rw, st) != SCHED_OK) {
            return KIMI_FAST_ERR_CUDA;
        }
        if (L.w_idx_wk) {
            launch_batched_dsa_kv_write(
                ba.dsa_normed, ctx->d_sh_pf_sr, ctx->d_sh_pf_pg + r0, ctx->d_sh_pf_off + r0,
                rw, mla_idx, ctx->n_mla_total, ctx->kv_rank, ctx->kv_world,
                ctx->max_local_kv_pages, ctx->dsa_slab, st);
        }
    }
    return (cudaGetLastError() == cudaSuccess) ? KIMI_FAST_OK : KIMI_FAST_ERR_CUDA;
}

static KimiFastStatus sharded_bulk_layer_view_cb(
    void* user,
    uint32_t mla_idx,
    const __nv_bfloat16** out_mla_base,
    uint64_t* out_mla_page_stride,
    const __nv_bfloat16** out_dsa_base,
    uint64_t* out_dsa_page_stride,
    cudaStream_t /*st*/)
{
    auto* ctx = static_cast<ShardedMlaV7Ctx*>(user);
    KimiEngine& e = *ctx->eng;
    if (sched_v7_get_mla_layer_view(e.sched, mla_idx, out_mla_base, out_mla_page_stride) != SCHED_OK) {
        return KIMI_FAST_ERR_INVALID_ARG;
    }
    if (out_dsa_base) {
        *out_dsa_base = ctx->dsa_slab
            ? (ctx->dsa_slab + uint64_t(mla_idx) * SCHED_PAGE_TOKENS * KIMI_IDX_DIM)
            : nullptr;
    }
    if (out_dsa_page_stride) {
        *out_dsa_page_stride = uint64_t(ctx->n_mla_total) * SCHED_PAGE_TOKENS * KIMI_IDX_DIM;
    }
    return KIMI_FAST_OK;
}

static KimiFastStatus sharded_bulk_commit_cb(
    void* user,
    uint32_t mla_idx,
    const __nv_bfloat16* contig_mla_chunk,
    const __nv_bfloat16* contig_dsa_chunk,
    uint32_t sub_m,
    cudaStream_t st)
{
    auto* ctx = static_cast<ShardedMlaV7Ctx*>(user);
    KimiEngine& e = *ctx->eng;
    if (sched_v7_launch_batched_mla_kv_write_dev(
            e.sched, mla_idx, contig_mla_chunk,
            ctx->d_sh_pf_sr, ctx->d_sh_pf_pg, ctx->d_sh_pf_off, sub_m, st) != SCHED_OK) {
        return KIMI_FAST_ERR_CUDA;
    }
    if (contig_dsa_chunk) {
        launch_batched_dsa_kv_write(
            contig_dsa_chunk, ctx->d_sh_pf_sr, ctx->d_sh_pf_pg, ctx->d_sh_pf_off,
            sub_m, mla_idx, ctx->n_mla_total, ctx->kv_rank, ctx->kv_world,
            ctx->max_local_kv_pages, ctx->dsa_slab, st);
    }
    return (cudaGetLastError() == cudaSuccess) ? KIMI_FAST_OK : KIMI_FAST_ERR_CUDA;
}
#if KIMI_PACKED_PREFILL
bool KimiEngine::bind_packed_bulk(uint32_t sid, uint32_t start, uint32_t rows, PackedPageMap& map,
                                  kimi_prefill_v7::PrefillV7Workspace& ws, ShardedMlaV7Ctx& ctx,
                                  kimi_prefill_v7::ShardedBulkKvArgs& bulk, kimi_prefill_v7::PrefillV7RunArgs& args) {
    const uint32_t world = cfg.world_size;
    if (world != KIMI_TP_RANKS || !ws.d_sh_bulk_rank_lps || !ws.d_sh_bulk_rank_cnts) return false;
    const uint32_t local_cap = sched_v7_get_gpu_kv_pages_allocated(sched);
    const uint32_t stride = map.partition(start, rows, [&](uint32_t gp, uint32_t lp) {
        return gp == SCHED_INVALID_SLOT || sched_page_local_index(gp, world) >= local_cap
            ? world : sched_page_owner(gp, lp, world);
    });
    if (!stride) return false;
    auto upload = [&](uint32_t* dst, const uint32_t* src, uint32_t n) {
        return cudaMemcpyAsync(dst, src, size_t(n) * sizeof(uint32_t), cudaMemcpyHostToDevice, stream_main) == cudaSuccess;
    };
    if (!upload(ws.d_sh_bulk_rank_lps, map.logical, world * stride) ||
        !upload(ws.d_sh_bulk_rank_cnts, map.counts, world) || !upload(ws.d_sh_pf_sr, map.rows, rows) ||
        !upload(ws.d_sh_pf_pg, map.dest, rows) || !upload(ws.d_sh_pf_off, map.offsets, rows)) return false;
    ctx.eng = this;
    ctx.kv_world = world;
    ctx.kv_rank = cfg.rank;
    ctx.max_local_kv_pages = sched_v7_get_gpu_kv_pages_allocated(sched);
    ctx.n_mla_total = uint32_t(ctx_pools.size());
    ctx.dsa_slab = sched_v7_get_dsa_kv_slab(sched);
    ctx.d_sh_pf_sr = ws.d_sh_pf_sr;
    ctx.d_sh_pf_pg = ws.d_sh_pf_pg;
    ctx.d_sh_pf_off = ws.d_sh_pf_off;
    bulk.user = &ctx;
    bulk.layer_view_fn = sharded_bulk_layer_view_cb;
    bulk.commit_fn = sharded_bulk_commit_cb;
    bulk.seq_gpages_dev = sched_v7_get_seq_page_table_dev(sched, sid);
    bulk.rank_lps_dev = ws.d_sh_bulk_rank_lps;
    bulk.rank_own_cnts_dev = ws.d_sh_bulk_rank_cnts;
    bulk.max_own_stride = bulk.max_own_pages = stride;
    bulk.max_local_pages = ctx.max_local_kv_pages;
#if KIMI_PREFILL_DSA_THRESH
    const uint32_t tail_lp = (start + rows - 1u) >> SCHED_PAGE_SHIFT;
    bulk.min_own_keys = kimi_v7::dsa_min_shard_keys(map.counts, world,
        sched_page_owner(map.pages[tail_lp], tail_lp, world), start + rows);
#endif
    // The pair checks two-stage dispatch for every MLA layer before entering
    // any forward. The callback's single-sequence batch arena is never used.
    args.sharded_mla_fn = sharded_mla_v7_cb;
    args.sharded_mla_user = &ctx;
    args.sharded_bulk_kv = &bulk;
    return bulk.seq_gpages_dev != nullptr;
}
#endif
#endif

// High-Speed Chunked Sharded Prefill Directly Over 6-Way Sharded sched_v7 KV!
// Routes through unified prefill_v7 (M <= pf_v7_chunk_m, WY KDA + TC dense + v7 MoE + sharded MLA hook)
// when use_prefill_v7; falls back to legacy M <= 256 path otherwise.
extern uint32_t get_synced_dsa_scr_cap(const BatchExecArena* ba);
extern uint32_t get_synced_dsa_scr_rows(const BatchExecArena* ba);
extern void     note_synced_dsa_scr(const BatchExecArena* ba, uint32_t need_keys, uint32_t need_rows);
extern void     reset_synced_dsa_scr(const BatchExecArena* ba);

namespace {
struct ShardedPrefillStep {
    KimiEngine& engine;
    uint32_t sid;
    const uint32_t* tokens;
    uint32_t M, start_pos;
    bool is_last_chunk, need_head;
    uint32_t* out_next_token;
    uint32_t top_logprobs;
    KimiEngine::ShardedDraftCapture draft_capture;
    bool sh_use_v7;
    const PrefillKdaCkpts* kda_ckpts;  // nullable: interior KDA checkpoints of this pass (v7 path only)
    const bool capture_dspark = draft_capture != KimiEngine::kSkipDraft;
    const uint32_t* seq_pages{};
    bool agreed{};  // every rank passed prepare()'s status agreement
    cudaStream_t st = engine.stream_main;
    PrefillWorkspace& pf = engine.pf_ws;
    BatchExecArena& ba = engine.batch_arena;

    const uint32_t kv_world = engine.cfg.world_size;
    const uint32_t kv_rank  = engine.cfg.rank;
    const uint32_t include_staged = (kv_rank == 0u) ? 1u : 0u;
    const uint32_t n_mla_total = uint32_t(engine.ctx_pools.size());
    const uint32_t max_local_kv_pages = sched_v7_get_gpu_kv_pages_allocated(engine.sched);
    __nv_bfloat16* mla_slab = sched_v7_get_mla_kv_slab(engine.sched);
    __nv_bfloat16* dsa_slab = sched_v7_get_dsa_kv_slab(engine.sched);

    const uint32_t end_pos = start_pos + M;
    uint32_t prompt_end() const {
        return (sid < SCHED_MAX_SEQS && engine.batch_seqs[sid].prompt_tokens.size() >= end_pos)
            ? static_cast<uint32_t>(engine.batch_seqs[sid].prompt_tokens.size()) : end_pos;
    }

    const uint32_t n_lp    = (end_pos + SCHED_PAGE_TOKENS - 1u) >> SCHED_PAGE_SHIFT;

    uint32_t pf_wave_req_used = CTX_V6_MAX_TREE_M;
    uint32_t pf_need_keys_cap = 0u;
    bool     pf_scr_grew      = false;
#ifdef KIMI_HAS_PREFILL_V7
    bool use_bulk_kv = false;
    kimi_prefill_v7::ShardedBulkKvArgs bulk_kv{};
    uint32_t h_rank_cnts[COMM_V5_MAX_RANKS] = {};
#if KIMI_PREFILL_SUPERCHUNK
    std::vector<uint32_t>& h_rank_lps_vec = engine.pf_super_lps;
    std::vector<uint32_t>& v_sr = engine.pf_super_sr;
    std::vector<uint32_t>& v_pg = engine.pf_super_pg;
    std::vector<uint32_t>& v_off = engine.pf_super_off;
#else
    std::vector<uint32_t> h_rank_lps_vec;
    std::vector<uint32_t> v_sr, v_pg, v_off;
#endif
#endif
    uint32_t pf_sr[256] = {}, pf_pg[256] = {}, pf_off[256] = {};

#ifdef KIMI_HAS_PREFILL_V7
#if KIMI_PREFILL_DSA_THRESH
    uint32_t stage_limit() const {
        return kimi_prefill_v7::prefill_table_limit(engine.pf_v7_ws, kv_world, start_pos, M,
                                                    kimi_v7::prefill_dsa_dispatch);
    }
#else
    static constexpr uint32_t stage_limit() { return SHARDED_PF_2STAGE_MIN_KV; }
#endif

    void prepare_bulk(const uint32_t* pages, int32_t& prep_rc) {
        v_sr.resize(M);
        v_pg.resize(M);
        v_off.resize(M);
        for (uint32_t k = 0u; k < M; k++) {
            uint32_t pos = start_pos + k;
            v_sr[k]  = k;
            v_pg[k]  = pages[pos >> SCHED_PAGE_SHIFT];
            v_off[k] = pos & (SCHED_PAGE_TOKENS - 1u);
        }
        if (cudaMemcpyAsync(engine.pf_v7_ws.d_sh_pf_sr,  v_sr.data(),  uint64_t(M) * 4ull, cudaMemcpyHostToDevice, st) != cudaSuccess ||
            cudaMemcpyAsync(engine.pf_v7_ws.d_sh_pf_pg,  v_pg.data(),  uint64_t(M) * 4ull, cudaMemcpyHostToDevice, st) != cudaSuccess ||
            cudaMemcpyAsync(engine.pf_v7_ws.d_sh_pf_off, v_off.data(), uint64_t(M) * 4ull, cudaMemcpyHostToDevice, st) != cudaSuccess) {
            prep_rc = KIMI_BATCH_ERR_CUDA;
#if KIMI_PREFILL_DSA_THRESH
            return;
        }
        auto rc = kimi_prefill_v7::prepare_bulk_page_table(engine.pf_v7_ws, bulk_kv, engine.comm_mem,
            kv_world, pages, start_pos, M, kimi_v7::prefill_dsa_dispatch, h_rank_cnts, h_rank_lps_vec, st);
        if (rc != KIMI_FAST_OK) {
            prep_rc = rc == KIMI_FAST_ERR_CUDA ? KIMI_BATCH_ERR_CUDA : KIMI_BATCH_ERR_INVALID_ARG;
            return;
        }
        if (!bulk_kv.rank_own_cnts_dev) return;
        bulk_kv.layer_view_fn = sharded_bulk_layer_view_cb;
        bulk_kv.commit_fn = sharded_bulk_commit_cb;
        bulk_kv.seq_gpages_dev = ba.d_gpages;
        bulk_kv.max_local_pages = max_local_kv_pages;
#if KIMI_DSA_PERSIST_BOUNDS
        if (engine.pf_bounds && end_pos > std::min({stage_limit(), engine.pf_v7_ws.sh_tmp_cap, engine.pf_v7_ws.sh_tmp_dsa_cap})) {
            auto& pool = *engine.pf_bounds;
            if (n_lp > pool.pages) { prep_rc = KIMI_BATCH_ERR_INVALID_ARG; return; }
            // A rejected prepare may return before its table upload has drained.
            if (cudaEventSynchronize(pool.ids_uploaded) != cudaSuccess) {
                prep_rc = KIMI_BATCH_ERR_CUDA;
                return;
            }
            sched_v7_prefix_bound_ids(engine.sched, sid, start_pos / 256u, pool.host_nodes, n_lp);
            if (cudaMemcpyAsync(pool.nodes, pool.host_nodes, n_lp * sizeof(uint64_t),
                                cudaMemcpyHostToDevice, st) != cudaSuccess ||
                cudaEventRecord(pool.ids_uploaded, st) != cudaSuccess) {
                (void)cudaStreamSynchronize(st);
                prep_rc = KIMI_BATCH_ERR_CUDA;
                return;
            }
            bulk_kv.bounds = &pool;
            bulk_kv.local_pages = h_rank_cnts[kv_rank];
            if (bulk_kv.local_pages)
                bulk_kv.last_lp = h_rank_lps_vec[size_t(kv_rank) * bulk_kv.max_own_stride + bulk_kv.local_pages - 1u];
        }
#endif
        use_bulk_kv = true;
#else
        } else {
            const uint32_t sh_1stage_cap     = std::min(engine.pf_v7_ws.sh_tmp_cap, engine.pf_v7_ws.sh_tmp_dsa_cap);
            const uint32_t eff_2stage_min_kv = std::min(SHARDED_PF_2STAGE_MIN_KV, sh_1stage_cap);
            const bool bulk_hw_ok  =
                (engine.pf_v7_ws.sh_tmp_mla != nullptr) &&
                (engine.pf_v7_ws.sh_tmp_dsa != nullptr) &&
                (engine.pf_v7_ws.d_sh_bulk_rank_lps != nullptr) &&
                (engine.pf_v7_ws.d_sh_bulk_rank_cnts != nullptr) &&
                (end_pos <= engine.pf_v7_ws.cfg.max_kv_len) &&
                (kv_world >= 1u && kv_world <= COMM_V5_MAX_RANKS) &&
                (engine.comm_mem.prefill_peer_bytes >= 256u * 1408u);
            const bool use_2stage = end_pos > eff_2stage_min_kv;
            const bool use_bulk_kv_1stage =
                bulk_hw_ok && !use_2stage && (end_pos <= sh_1stage_cap);
            const bool want_bulk_kv_2stage =
                use_2stage && bulk_hw_ok &&
                (end_pos <= 1048576u) &&
                (start_pos >= KIMI_IDX_KEEP) &&
                (engine.pf_v7_ws.sh_tmp_cap >= 4096u) &&
                (engine.pf_v7_ws.sh_tmp_dsa_cap >= 4096u) &&
                (kv_world >= 2u) &&
                (end_pos <= engine.pf_v7_ws.su_sc.max_kv_len) &&
                (engine.comm_mem.prefill_peer_bytes >= KIMI_IDX_KEEP * 8u) &&
                (n_lp <= 4096u);
            if (use_bulk_kv_1stage) {
                uint32_t max_own_pages = 0u;
                uint32_t lp_stride     = 1u;
                if (start_pos > 0u) {
                    const uint32_t prefix_lp = (start_pos + SCHED_PAGE_TOKENS - 1u) >> SCHED_PAGE_SHIFT;
                    for (uint32_t lp = 0u; lp < prefix_lp; lp++) {
                        const uint32_t gp = pages[lp];
                        if (gp != SCHED_INVALID_SLOT) {
                            h_rank_cnts[sched_page_owner(gp, lp, kv_world)]++;
                        }
                    }
                    for (uint32_t r = 0u; r < kv_world; r++) {
                        if (h_rank_cnts[r] > max_own_pages) max_own_pages = h_rank_cnts[r];
                    }
                    lp_stride = std::max<uint32_t>(max_own_pages, 1u);
                    if (lp_stride > 4096u) {
                        prep_rc = KIMI_BATCH_ERR_INVALID_ARG;
                    } else {
                        h_rank_lps_vec.assign(size_t(kv_world) * lp_stride, 0u);
                        uint32_t cur_cnts[COMM_V5_MAX_RANKS] = {};
                        for (uint32_t lp = 0u; lp < prefix_lp; lp++) {
                            const uint32_t gp = pages[lp];
                            if (gp != SCHED_INVALID_SLOT) {
                                const uint32_t r = sched_page_owner(gp, lp, kv_world);
                                h_rank_lps_vec[size_t(r) * lp_stride + cur_cnts[r]++] = lp;
                            }
                        }
                        if (cudaMemcpyAsync(engine.pf_v7_ws.d_sh_bulk_rank_lps, h_rank_lps_vec.data(),
                                            uint64_t(kv_world) * lp_stride * sizeof(uint32_t),
                                            cudaMemcpyHostToDevice, st) != cudaSuccess ||
                            cudaMemcpyAsync(engine.pf_v7_ws.d_sh_bulk_rank_cnts, h_rank_cnts,
                                            uint64_t(kv_world) * sizeof(uint32_t),
                                            cudaMemcpyHostToDevice, st) != cudaSuccess) {
                            prep_rc = KIMI_BATCH_ERR_CUDA;
                        }
                    }
                }
                if (prep_rc == KIMI_BATCH_OK) {
                    bulk_kv.layer_view_fn     = sharded_bulk_layer_view_cb;
                    bulk_kv.commit_fn         = sharded_bulk_commit_cb;
                    bulk_kv.seq_gpages_dev    = ba.d_gpages;
                    bulk_kv.rank_lps_dev      = engine.pf_v7_ws.d_sh_bulk_rank_lps;
                    bulk_kv.rank_own_cnts_dev = engine.pf_v7_ws.d_sh_bulk_rank_cnts;
                    bulk_kv.max_own_stride    = lp_stride;
                    bulk_kv.max_own_pages     = max_own_pages;
                    bulk_kv.max_local_pages   = max_local_kv_pages;
                    use_bulk_kv               = true;
                }
            } else if (want_bulk_kv_2stage) {
                // 2-Stage Tiled Sharded Bulk Path (>eff_2stage_min_kv..1M): partition ALL pages [0..n_lp-1] (prefix + chunk)
                // in strictly ascending logical-page order within each canonical owner.
                uint32_t max_own_pages = 0u;
                for (uint32_t lp = 0u; lp < n_lp; lp++) {
                    const uint32_t gp = pages[lp];
                    if (gp != SCHED_INVALID_SLOT) {
                        h_rank_cnts[sched_page_owner(gp, lp, kv_world)]++;
                    }
                }
                for (uint32_t r = 0u; r < kv_world; r++) {
                    if (h_rank_cnts[r] > max_own_pages) max_own_pages = h_rank_cnts[r];
                }
                const uint32_t max_loc_dsa_pg = static_cast<uint32_t>(
                    (size_t(engine.pf_v7_ws.sh_tmp_cap) * 576ull) / (size_t(KIMI_IDX_DIM) * 256ull));
                if (max_own_pages <= max_loc_dsa_pg &&
                    max_own_pages <= engine.pf_v7_ws.dsa_sc.max_pages &&
                    max_own_pages <= 4096u) {
                    const uint32_t lp_stride = std::max<uint32_t>(max_own_pages, 1u);
                    h_rank_lps_vec.assign(size_t(kv_world) * lp_stride, 0u);
                    uint32_t cur_cnts[COMM_V5_MAX_RANKS] = {};
                    for (uint32_t lp = 0u; lp < n_lp; lp++) {
                        const uint32_t gp = pages[lp];
                        if (gp != SCHED_INVALID_SLOT) {
                            const uint32_t r = sched_page_owner(gp, lp, kv_world);
                            h_rank_lps_vec[size_t(r) * lp_stride + cur_cnts[r]++] = lp;
                        }
                    }
                    if (cudaMemcpyAsync(engine.pf_v7_ws.d_sh_bulk_rank_lps, h_rank_lps_vec.data(),
                                        uint64_t(kv_world) * lp_stride * sizeof(uint32_t),
                                        cudaMemcpyHostToDevice, st) != cudaSuccess ||
                        cudaMemcpyAsync(engine.pf_v7_ws.d_sh_bulk_rank_cnts, h_rank_cnts,
                                        uint64_t(kv_world) * sizeof(uint32_t),
                                        cudaMemcpyHostToDevice, st) != cudaSuccess) {
                        prep_rc = KIMI_BATCH_ERR_CUDA;
                    } else {
#if KIMI_DSA_GLOBAL_THRESHOLD
                        bulk_kv.min_own_pages = *std::min_element(h_rank_cnts, h_rank_cnts + kv_world);
#endif
                        bulk_kv.layer_view_fn     = sharded_bulk_layer_view_cb;
                        bulk_kv.commit_fn         = sharded_bulk_commit_cb;
                        bulk_kv.seq_gpages_dev    = ba.d_gpages;
                        bulk_kv.rank_lps_dev      = engine.pf_v7_ws.d_sh_bulk_rank_lps;
                        bulk_kv.rank_own_cnts_dev = engine.pf_v7_ws.d_sh_bulk_rank_cnts;
                        bulk_kv.max_own_stride    = lp_stride;
                        bulk_kv.max_own_pages     = max_own_pages;
                        bulk_kv.max_local_pages   = max_local_kv_pages;
#if KIMI_DSA_PERSIST_BOUNDS
                        if (engine.pf_bounds) {
                            auto& pool = *engine.pf_bounds;
                            if (n_lp > pool.pages) { prep_rc = KIMI_BATCH_ERR_INVALID_ARG; return; }
                            // A rejected prepare may return before its table upload has drained.
                            if (cudaEventSynchronize(pool.ids_uploaded) != cudaSuccess) {
                                prep_rc = KIMI_BATCH_ERR_CUDA;
                                return;
                            }
                            sched_v7_prefix_bound_ids(engine.sched, sid, start_pos / 256u, pool.host_nodes, n_lp);
                            if (cudaMemcpyAsync(pool.nodes, pool.host_nodes, n_lp * sizeof(uint64_t),
                                                cudaMemcpyHostToDevice, st) != cudaSuccess ||
                                cudaEventRecord(pool.ids_uploaded, st) != cudaSuccess) {
                                (void)cudaStreamSynchronize(st);
                                prep_rc = KIMI_BATCH_ERR_CUDA;
                                return;
                            }
                            bulk_kv.bounds = &pool;
                            bulk_kv.local_pages = h_rank_cnts[kv_rank];
                            if (bulk_kv.local_pages)
                                bulk_kv.last_lp = h_rank_lps_vec[size_t(kv_rank) * lp_stride + bulk_kv.local_pages - 1u];
                        }
#endif
                        use_bulk_kv               = true;
                    }
                }
            }
        }
#endif
    }

#endif

    KimiFastStatus prepare() {
        int32_t prep_rc = KIMI_BATCH_OK;
        bool ws_ok = false;
#ifdef KIMI_HAS_PREFILL_V7
        if (sh_use_v7) {
            ws_ok = engine.ensure_pf_v7_ws();
        } else
#endif
        {
            ws_ok = engine.pf_ws.alloc(engine.has_dspark_loaded(), 256u);
        }
        if (!mla_slab || !dsa_slab || n_lp > ba.max_lpt_pages) {
            prep_rc = KIMI_BATCH_ERR_INVALID_ARG;
        } else if (!ws_ok || !engine.ensure_batch_arena_ready(false)) {
            prep_rc = KIMI_BATCH_ERR_OOM;
        } else {
            try {
            if (ba.tmp_pages_buf.size() < n_lp + 2u) ba.tmp_pages_buf.resize(n_lp + 2u);
            uint32_t np = 0u;
            if (sched_v7_get_seq_pages_host(engine.sched, sid, ba.tmp_pages_buf.data(), n_lp + 2u, &np) != SCHED_OK ||
                np < n_lp) {
                prep_rc = KIMI_BATCH_ERR_INVALID_ARG;
            } else {
                const uint32_t* seq_pages = ba.tmp_pages_buf.data();
                uint32_t own_per_rank[COMM_V5_MAX_RANKS] = {};
                bool has_page_hole = false;
                for (uint32_t lp = 0u; lp < n_lp; lp++) {
                    if (seq_pages[lp] == SCHED_INVALID_SLOT) {
                        has_page_hole = true;
                        std::fprintf(stderr, "[kimi_fast r%u] exec_prefill_sharded_v8 invalid page slot at lp=%u (sid=%u n_lp=%u)\n",
                                     engine.cfg.rank, lp, sid, n_lp);
                        break;
                    }
                    const uint32_t r = sched_page_owner(seq_pages[lp], lp, kv_world);
                    if (r < COMM_V5_MAX_RANKS) own_per_rank[r]++;
                }
                if (has_page_hole) {
                    prep_rc = KIMI_BATCH_ERR_STATE;
                }
                uint32_t max_own_all = 0u;
                for (uint32_t r = 0u; !has_page_hole && r < kv_world && r < COMM_V5_MAX_RANKS; r++) {
                    if (own_per_rank[r] > max_own_all) max_own_all = own_per_rank[r];
                }
                if (!has_page_hole) {
                bool expect_bulk_pf = false;
#ifdef KIMI_HAS_PREFILL_V7
                if (sh_use_v7 &&
                    engine.pf_v7_ws.sh_tmp_mla != nullptr && engine.pf_v7_ws.sh_tmp_dsa != nullptr &&
                    engine.pf_v7_ws.d_sh_bulk_rank_lps != nullptr && engine.pf_v7_ws.d_sh_bulk_rank_cnts != nullptr &&
                    end_pos <= engine.pf_v7_ws.cfg.max_kv_len &&
                    kv_world >= 1u && kv_world <= COMM_V5_MAX_RANKS &&
                    engine.comm_mem.prefill_peer_bytes >= 256u * 1408u) {
                    const uint32_t sh_1stage_cap     = std::min(engine.pf_v7_ws.sh_tmp_cap, engine.pf_v7_ws.sh_tmp_dsa_cap);
                    const uint32_t eff_2stage_min_kv = std::min(stage_limit(), sh_1stage_cap);
                    const bool use_2stage = end_pos > eff_2stage_min_kv;
                    if (!use_2stage && end_pos <= sh_1stage_cap) {
                        expect_bulk_pf = true;
                    } else if (use_2stage &&
                               end_pos <= 1048576u &&
                               start_pos >= KIMI_IDX_KEEP &&
                               engine.pf_v7_ws.sh_tmp_cap >= 4096u &&
                               engine.pf_v7_ws.sh_tmp_dsa_cap >= 4096u &&
                               kv_world >= 2u &&
                               end_pos <= engine.pf_v7_ws.su_sc.max_kv_len &&
                               engine.comm_mem.prefill_peer_bytes >= KIMI_IDX_KEEP * 8u &&
                               n_lp <= 4096u) {
                        const uint32_t max_loc_dsa_pg = static_cast<uint32_t>(
                            (size_t(engine.pf_v7_ws.sh_tmp_cap) * 576ull) / (size_t(KIMI_IDX_DIM) * 256ull));
                        if (max_own_all <= max_loc_dsa_pg &&
                            max_own_all <= engine.pf_v7_ws.dsa_sc.max_pages &&
                            max_own_all <= 4096u) {
                            expect_bulk_pf = true;
                        }
                    }
                }
#endif
                const uint32_t est_own_pages = std::max<uint32_t>(max_own_all, (n_lp + kv_world - 1u) / kv_world + 2u);
                const uint32_t blks_bkt = kimi::dsa_blks_bucket(est_own_pages + 1u);
                const uint32_t need_keys_cap = blks_bkt * SCHED_PAGE_TOKENS;
                // Avoid blowing +144 MiB on 64-row scalar DSA scratch at 1M when 1-stage/2-stage bulk TC path runs!
                const uint32_t pf_wave_req = (sh_use_v7 && !expect_bulk_pf)
                    ? BatchExecArena::MAX_B
                    : CTX_V6_MAX_TREE_M;
                pf_wave_req_used = pf_wave_req;
                pf_need_keys_cap = need_keys_cap;
                const uint32_t prev_synced_cap  = get_synced_dsa_scr_cap(&ba);
                const uint32_t prev_synced_rows = get_synced_dsa_scr_rows(&ba);
                pf_scr_grew = ba.needs_dsa_score_scratch_realloc(need_keys_cap, pf_wave_req) ||
                              (need_keys_cap > prev_synced_cap) ||
                              (pf_wave_req > prev_synced_rows);
                if (pf_scr_grew) {
                    engine.invalidate_batch_decode_graphs();
                }
                if (!ba.ensure_dsa_score_scratch(need_keys_cap, pf_wave_req, nullptr)) {
                    prep_rc = KIMI_BATCH_ERR_OOM;
                }

                // Stage ALL page-table / bulk-KV host-to-device uploads BEFORE cross-rank sync_ctrl_status
                // so no rank can ever fail locally and return early after peers enter collectives!
                if (prep_rc == KIMI_BATCH_OK) {
                    const uint32_t* sched_pt = sched_v7_get_seq_page_table_dev(engine.sched, sid);
                    if (!sched_pt) {
                        prep_rc = KIMI_BATCH_ERR_STATE;
                    } else {
                        launch_build_c1_sharded_page_tables(
                            sched_pt, n_lp, kv_world, kv_rank, ba.d_lpt, ba.d_owned, ba.d_gpages, ba.d_c1_owned_cnt, st);
                        const uint32_t* gp_p = ba.d_gpages;
                        uint32_t zeros[BatchExecArena::MAX_B] = {};
                        uint32_t zero = 0u;
                        if (cudaMemcpyAsync(ba.uu_seq_gpages_ptrs, &gp_p, sizeof(const uint32_t*), cudaMemcpyHostToDevice, st) != cudaSuccess ||
                            cudaMemcpyAsync(ba.uu_seq_n_gp, &n_lp, sizeof(uint32_t), cudaMemcpyHostToDevice, st) != cudaSuccess ||
                            cudaMemcpyAsync(ba.d_row_seq_map, zeros, sizeof(zeros), cudaMemcpyHostToDevice, st) != cudaSuccess ||
                            cudaMemcpyAsync(ba.uu_row_seq, zeros, sizeof(zeros), cudaMemcpyHostToDevice, st) != cudaSuccess ||
                            cudaMemcpyAsync(ba.d_kda_st, &zero, sizeof(uint32_t), cudaMemcpyHostToDevice, st) != cudaSuccess ||
                            cudaGetLastError() != cudaSuccess) {
                            prep_rc = KIMI_BATCH_ERR_CUDA;
                        }
                    }
                }
#ifdef KIMI_HAS_PREFILL_V7
                if (prep_rc == KIMI_BATCH_OK && sh_use_v7) prepare_bulk(seq_pages, prep_rc);
#endif
                if (prep_rc == KIMI_BATCH_OK && !sh_use_v7) {
#if KIMI_VISION
                    if (kimi::vision::chunk_needs_injection(engine.pending_vision_inject, start_pos, M)) {
                        prep_rc = KIMI_BATCH_ERR_INVALID_ARG;
                    } else
#endif
                    {
                    for (uint32_t k = 0u; k < M; k++) {
                        uint32_t pos = start_pos + k;
                        pf_sr[k]  = k;
                        pf_pg[k]  = seq_pages[pos >> SCHED_PAGE_SHIFT];
                        pf_off[k] = pos & (SCHED_PAGE_TOKENS - 1u);
                    }
                    if (cudaMemcpyAsync(pf.d_toks, tokens, uint64_t(M) * 4ull, cudaMemcpyHostToDevice, st) != cudaSuccess ||
                        cudaMemcpyAsync(pf.sh_pf_sr, pf_sr, uint64_t(M) * 4ull, cudaMemcpyHostToDevice, st) != cudaSuccess ||
                        cudaMemcpyAsync(pf.sh_pf_pg, pf_pg, uint64_t(M) * 4ull, cudaMemcpyHostToDevice, st) != cudaSuccess ||
                        cudaMemcpyAsync(pf.sh_pf_off, pf_off, uint64_t(M) * 4ull, cudaMemcpyHostToDevice, st) != cudaSuccess) {
                        prep_rc = KIMI_BATCH_ERR_CUDA;
                    }
                    }
                }
#if KIMI_VISION
                // Validate vision injection descriptor (including rank-0 d_embeds_r0 != nullptr) BEFORE
                // sync_ctrl_status so a rank-0-only error fails unanimously without stranding peers.
                if (prep_rc == KIMI_BATCH_OK && engine.pending_vision_inject.num_embeds > 0u) {
                    kimi::vision::ChunkInjectLayout vchk_lay{};
                    kimi::vision::ChunkInjectPlan local_plan{};
                    auto* scratch = engine.pending_vision_inject.scratch;
                    auto& vchk_plan = scratch ? *scratch : local_plan;
                    const bool is_src = !engine.rdma_enabled || (engine.cfg.rank == 0u);
                    if (!kimi::vision::plan_chunk_injection(tokens, M, start_pos,
                                                            engine.pending_vision_inject,
                                                            vchk_lay, is_src, vchk_plan)) {
                        prep_rc = KIMI_BATCH_ERR_INVALID_ARG;
                    }
                }
#endif
                }  // !has_page_hole
            }
            } catch (const std::bad_alloc&) {
                prep_rc = KIMI_BATCH_ERR_OOM;
            }
        }
        if (engine.has_ctrl) {
            prep_rc = engine.sync_ctrl_status(prep_rc);
        }
        if (prep_rc != KIMI_BATCH_OK) {
            engine.invalidate_batch_decode_graphs();
            reset_synced_dsa_scr(&ba);
            if (prep_rc == KIMI_BATCH_ERR_OOM) return KIMI_FAST_ERR_OOM;
            if (prep_rc == KIMI_BATCH_ERR_INVALID_ARG) return KIMI_FAST_ERR_INVALID_ARG;
            if (prep_rc == KIMI_BATCH_ERR_CUDA) return KIMI_FAST_ERR_CUDA;
            return KIMI_FAST_ERR_RDMA;
        }
        agreed = true;
        if (pf_need_keys_cap > 0u) {
            note_synced_dsa_scr(&ba, pf_need_keys_cap, pf_wave_req_used);
        }
        seq_pages = ba.tmp_pages_buf.data();

        // Flush any pending DSpark tap & mirror prompt history into the SAM session history ONLY for C=1!
        if (capture_dspark) {
            if (engine.has_dspark_ctx() && engine.pending_dspark_taps > 0u) {
                uint32_t flush_pos = (start_pos >= engine.pending_dspark_taps) ? (start_pos - engine.pending_dspark_taps) : 0u;
                KimiFastStatus frc = engine.flush_pending_dspark_taps(flush_pos, st);
                if (frc != KIMI_FAST_OK) return frc;
            }
            if (draft_capture == KimiEngine::kCaptureC1 && !engine.c1_has_seq_sam())
                engine.session.append(engine.sam_ctx, tokens, M);
        }
        return KIMI_FAST_OK;
    }

#ifdef KIMI_HAS_PREFILL_V7
    // A final pass with logprobs ends with rank 0's logprob finalizer and its status exchange. Every rank that passed
    // prepare()'s agreement takes part, whatever its own outcome since (a failed rank brings its failure into the same
    // exchange), so all ranks run the same control rounds and a local failure becomes an agreed stop.
    KimiFastStatus finish_logprob_head(KimiFastStatus rc) {
        const bool lp_head = agreed && is_last_chunk && need_head && engine.w_lm_head && engine.final_norm &&
                             top_logprobs > 0u;
        if (!lp_head) return rc;
        if (rc != KIMI_FAST_OK) {
            if (engine.has_ctrl) (void)engine.sync_ctrl_status(int32_t(rc));
            return rc;
        }
        uint32_t tok_pred = engine.h_pinned_tokens[0];
        const KimiFastStatus flp =
            engine.finalize_logprobs_synced(1u, &top_logprobs, &tok_pred, &engine.last_step_logprobs);
        if (flp != KIMI_FAST_OK) return flp;
        if (out_next_token) *out_next_token = tok_pred;
        return KIMI_FAST_OK;
    }

    KimiFastStatus run_v7() {
        ShardedMlaV7Ctx mla_ctx{};
        mla_ctx.eng                = &engine;
        mla_ctx.seq_pages          = seq_pages;
        mla_ctx.kv_world           = kv_world;
        mla_ctx.kv_rank            = kv_rank;
        mla_ctx.include_staged     = include_staged;
        mla_ctx.n_mla_total        = n_mla_total;
        mla_ctx.max_local_kv_pages = max_local_kv_pages;
        mla_ctx.wave_m             = pf_wave_req_used;
        mla_ctx.dsa_slab           = dsa_slab;
        mla_ctx.d_sh_pf_sr         = engine.pf_v7_ws.d_sh_pf_sr;
        mla_ctx.d_sh_pf_pg         = engine.pf_v7_ws.d_sh_pf_pg;
        mla_ctx.d_sh_pf_off        = engine.pf_v7_ws.d_sh_pf_off;
        if (use_bulk_kv) {
            bulk_kv.user = &mla_ctx;
        }

        const uint32_t final_prompt_end = prompt_end();
        uint32_t dspark_win_start =
            (final_prompt_end > DSPARK_SLIDING_WINDOW) ? (final_prompt_end - DSPARK_SLIDING_WINDOW) : 0u;
#if KIMI_DSPARK_CTX_WITH_TIP
        if (engine.cfg.enable_dspark) dspark_win_start -= dspark_win_start % SCHED_PAGE_TOKENS;
#endif
        const bool chunk_in_dspark_win = is_last_chunk || (end_pos > dspark_win_start);

        kimi_prefill_v7::PrefillV7RunArgs pargs{};
        pargs.layers              = engine.layers.data();
        pargs.num_layers          = engine.num_layers;
        pargs.embed_table         = static_cast<const __nv_bfloat16*>(engine.embed_buf.ptr);
#if KIMI_VISION
        pargs.vision_inject       = engine.pending_vision_inject;
#endif
        pargs.w_lm_head           = engine.w_lm_head;
        pargs.s_lm_head           = engine.s_lm_head;
        pargs.final_norm          = engine.final_norm;
        pargs.out_res_norm        = engine.out_res_norm;
        pargs.out_res_proj        = engine.out_res_proj;
        pargs.vocab_offset        = engine.vocab_offset;
        pargs.vocab_count         = engine.vocab_count;
        pargs.kda_states          = engine.kda_states.data();
        pargs.conv_hist           = engine.conv_hist.data();
        pargs.ctx_pools           = nullptr;
        pargs.comm                = engine.comm;
        pargs.comm_mem            = &engine.comm_mem;
        pargs.dr_desc             = engine.tp6_sharded_moe_dense ? &engine.dr_desc : nullptr;
        pargs.decode_split_shared = engine.opt_decode_split_shared;
        const bool do_dspark_taps = capture_dspark && engine.has_dspark_ctx() &&
                                    engine.pf_v7_ws.cfg.need_dspark_taps && chunk_in_dspark_win;
        pargs.capture_dspark_taps = do_dspark_taps;
        for (uint32_t ti = 0u; ti < 5u; ti++) pargs.dspark_tap_layers[ti] = engine.dspark_tap_layer(ti);
        pargs.stream_main         = st;
        pargs.stream_side         = engine.stream_side;
        pargs.ev_split            = engine.ev_split;
        pargs.ev_join             = engine.ev_join;
        pargs.logits_local        = engine.logits_local;
        const bool custom_head    = (engine.sampling_temp > 0.0f || top_logprobs > 0u);
        pargs.emit_logits_only    = custom_head;
        pargs.argmax_val          = engine.argmax_val;
        pargs.argmax_id           = engine.argmax_id;
        pargs.d_out_token         = engine.d_out_tokens;
        pargs.h_pinned_token      = engine.h_pinned_tokens;
        pargs.sharded_mla_fn      = sharded_mla_v7_cb;
        pargs.sharded_mla_user    = &mla_ctx;
        pargs.sharded_bulk_kv       = use_bulk_kv ? &bulk_kv : nullptr;
        pargs.weights_v7_repacked   = engine.weights_v7_repacked;
        pargs.opt_kda_inter48       = engine.opt_kda_inter48 ? 1 : 0;
        pargs.opt_moe_prewht_fc1    = engine.opt_moe_prewht_fc1 ? 1 : 0;
        pargs.opt_moe_postwht_4pass = engine.opt_moe_postwht_4pass ? 1 : 0;
        pargs.moe_turbo_fp8         = engine.turbo_prefill_fp8();
        pargs.kda_turbo_fp16        = engine.turbo_kda_fp16();
        set_prefill_kda_ckpts(engine, kda_ckpts, pargs, st, M);

#if KIMI_MLA_MIRROR_COMPACT
        if (engine.batch_arena.mirror == engine.pf_v7_ws.dev_arena) engine.batch_arena.mirror_state.len = 0u;
#endif
        const bool do_head = (is_last_chunk && need_head && engine.w_lm_head && engine.final_norm);
        KimiFastStatus rc = kimi_prefill_v7::exec_prefill_chunk_v7(
            engine.pf_v7_ws, pargs, tokens, M, start_pos, is_last_chunk, do_head,
            custom_head ? nullptr : out_next_token
#if KIMI_TURBO_PREFILL_DYNK
            , prefill_dynk::eligible_rows(engine.turbo != nullptr, M, final_prompt_end - start_pos)
#endif
            );
        if (rc != KIMI_FAST_OK) {
            if (engine.rdma_enabled && engine.comm) {
                kimi_comm_v5_inject_error(engine.comm, COMM_V5_ERR_STOPPED);
            }
            return rc;
        }

        if (do_dspark_taps) {
            const uint32_t skip = (start_pos < dspark_win_start) ? (dspark_win_start - start_pos) : 0u;
            const uint32_t live = M - skip;
            const __nv_bfloat16* t5[5] = {
                engine.pf_v7_ws.taps[0] + uint64_t(skip) * KIMI_HIDDEN,
                engine.pf_v7_ws.taps[1] + uint64_t(skip) * KIMI_HIDDEN,
                engine.pf_v7_ws.taps[2] + uint64_t(skip) * KIMI_HIDDEN,
                engine.pf_v7_ws.taps[3] + uint64_t(skip) * KIMI_HIDDEN,
                engine.pf_v7_ws.taps[4] + uint64_t(skip) * KIMI_HIDDEN
            };
            if (!is_last_chunk) {
                if (live > 0u) {
                    KimiFastStatus irc = engine.ingest_dspark_taps(t5, live, start_pos + skip, st);
                    if (irc != KIMI_FAST_OK) return irc;
                }
                engine.pending_dspark_taps = 0u;
                engine.pending_dspark_ctx_preproj = false;
            } else {
                if (live > 1u) {
                    KimiFastStatus irc = engine.ingest_dspark_taps(t5, live - 1u, start_pos + skip, st);
                    if (irc != KIMI_FAST_OK) return irc;
                }
                for (uint32_t ti = 0u; ti < 5u; ti++) {
                    cudaMemcpyAsync(engine.dspark_acc_taps + uint64_t(ti) * 16ull * KIMI_HIDDEN,
                                    engine.pf_v7_ws.taps[ti] + uint64_t(M - 1u) * KIMI_HIDDEN,
                                    KIMI_HIDDEN * 2ull, cudaMemcpyDeviceToDevice, st);
                }
                engine.pending_dspark_taps = 1u;
                engine.pending_dspark_ctx_preproj = false;
            }
        }

        if (do_head && custom_head) {
            if (engine.sampling_temp > 0.0f) {
                uint64_t last_pos = uint64_t(start_pos) + uint64_t(M - 1u);
                KimiFastStatus grc = engine.apply_gumbel_sampling_if_needed(&last_pos, 1u, st);
                if (grc != KIMI_FAST_OK) {
                    if (engine.rdma_enabled && engine.comm) {
                        kimi_comm_v5_inject_error(engine.comm, COMM_V5_ERR_STOPPED);
                    }
                    return grc;
                }
            } else {
                launch_vocab_local_argmax(engine.logits_local, engine.vocab_offset, engine.vocab_count,
                                          engine.argmax_val, engine.argmax_id, nullptr, 1u, st);
                if (attn_res_take_launch_error() != cudaSuccess) {
                    if (engine.rdma_enabled && engine.comm) {
                        kimi_comm_v5_inject_error(engine.comm, COMM_V5_ERR_STOPPED);
                    }
                    return KIMI_FAST_ERR_CUDA;
                }
                launch_comm_v5_argmax_allgather(engine.comm_mem, engine.argmax_val, engine.argmax_id,
                                                nullptr, 1u, engine.d_out_tokens, COMM_V5_SLOT_ARGMAX_AG, st);
            }
            const bool extract_lp = (top_logprobs > 0u);
            if (extract_lp) {
                KimiFastStatus lrc = engine.enqueue_extract_logprobs(nullptr, 1u, top_logprobs, st);
                if (lrc != KIMI_FAST_OK) return lrc;
            }
            const bool want_pred_r0 = (out_next_token != nullptr) || (extract_lp && engine.cfg.rank == 0u);
            if (want_pred_r0) {
                cudaMemcpyAsync(engine.h_pinned_tokens, engine.d_out_tokens, sizeof(uint32_t), cudaMemcpyDeviceToHost, st);
            }
            if (cudaStreamSynchronize(st) != cudaSuccess) return KIMI_FAST_ERR_CUDA;
            if (engine.comm && kimi_comm_v5_get_error(engine.comm) != COMM_V5_OK) return KIMI_FAST_ERR_RDMA;
            // With logprobs, finish_logprob_head() runs the finalizer and writes the token on every rank.
            if (!extract_lp && out_next_token) *out_next_token = engine.h_pinned_tokens[0];
        } else if (do_dspark_taps) {
            if (cudaStreamSynchronize(st) != cudaSuccess) return KIMI_FAST_ERR_CUDA;
            if (engine.comm && kimi_comm_v5_get_error(engine.comm) != COMM_V5_OK) return KIMI_FAST_ERR_RDMA;
        }
        return KIMI_FAST_OK;
    }

#endif

    KimiFastStatus fail_sh_gemm(const char* where, uint32_t layer) {
        std::fprintf(stderr, "[kimi_fast r%u] exec_prefill_sharded_v8 GEMM failed at %s (l=%u M=%u v7=%d)\n",
                     engine.cfg.rank, where, layer, M, int(engine.weights_v7_repacked));
        if (engine.rdma_enabled && engine.comm) {
            kimi_comm_v5_inject_error(engine.comm, COMM_V5_ERR_STOPPED);
        }
        if (engine.stream_side && engine.stream_side != st) (void)cudaStreamSynchronize(engine.stream_side);
        (void)cudaStreamSynchronize(st);
        return KIMI_FAST_ERR_CUDA;
    }

    KimiFastStatus attention(const LoadedLayer& L, uint32_t l, uint32_t& kda_idx, uint32_t& mla_idx) {
        if (!L.is_mla) {
            if (!launch_mxfp8_prefill_gemm(pf.norm_fp8, pf.norm_sc, L.w_qkvg,                         L.s_qkvg,                         pf.q_raw, M, 2048u, KIMI_HIDDEN, st, engine.weights_v7_repacked) ||
                !launch_mxfp8_prefill_gemm(pf.norm_fp8, pf.norm_sc, L.w_qkvg + 2048ull * 7168ull,     L.s_qkvg + 2048ull * 224ull,      pf.k_raw, M, 2048u, KIMI_HIDDEN, st, engine.weights_v7_repacked) ||
                !launch_mxfp8_prefill_gemm(pf.norm_fp8, pf.norm_sc, L.w_qkvg + 4096ull * 7168ull,     L.s_qkvg + 4096ull * 224ull,      pf.v_raw, M, 2048u, KIMI_HIDDEN, st, engine.weights_v7_repacked) ||
                !launch_mxfp8_prefill_gemm(pf.norm_fp8, pf.norm_sc, L.w_qkvg + 6144ull * 7168ull,     L.s_qkvg + 6144ull * 224ull,      pf.g_raw, M, 2048u, KIMI_HIDDEN, st, engine.weights_v7_repacked) ||
                !launch_mxfp8_prefill_gemm(pf.norm_fp8, pf.norm_sc, L.w_fa, L.s_fa, pf.fa_out, M, 128u, KIMI_HIDDEN, st, engine.weights_v7_repacked) ||
                !launch_mxfp8_prefill_gemm(pf.norm_fp8, pf.norm_sc, L.w_b,  L.s_b,  pf.b_out,  M, 16u,  KIMI_HIDDEN, st, engine.weights_v7_repacked)) {
                return fail_sh_gemm("kda_in", l);
            }
            launch_act_quant_bf16_to_mxfp8(pf.fa_out, pf.fa_fp8, pf.fa_sc, M, 128u, nullptr, st);
            if (!launch_mxfp8_prefill_gemm(pf.fa_fp8, pf.fa_sc, L.w_fb, L.s_fb, pf.fb_out, M, 2048u, 128u, st, engine.weights_v7_repacked)) {
                return fail_sh_gemm("kda_fb", l);
            }

            __nv_bfloat16* ch = engine.conv_hist[kda_idx];
            kimi_v5::launch_kda_prefill_chronological(
                pf.q_raw, pf.k_raw, pf.v_raw, pf.g_raw, pf.fb_out, pf.b_out,
                L.conv_q, L.conv_k, L.conv_v, L.dt_bias, L.a_log, L.o_norm,
                ch, ch + 3u * 2048u, ch + 6u * 2048u,
                engine.kda_states[kda_idx], pf.attn_out, pf.attn_fp8, pf.attn_sc, M, pf.kda_sc, st);
            kda_idx++;
        } else {
            if (!launch_mxfp8_prefill_gemm(pf.norm_fp8, pf.norm_sc, L.w_qa,  L.s_qa,  pf.mla_qa,  M, 1536u, KIMI_HIDDEN, st, engine.weights_v7_repacked) ||
                !launch_mxfp8_prefill_gemm(pf.norm_fp8, pf.norm_sc, L.w_kva, L.s_kva, pf.mla_kva, M, 576u,  KIMI_HIDDEN, st, engine.weights_v7_repacked) ||
                !launch_mxfp8_prefill_gemm(pf.norm_fp8, pf.norm_sc, L.w_g,   L.s_g,   pf.g_raw,   M, 2048u, KIMI_HIDDEN, st, engine.weights_v7_repacked) ||
                (L.w_idx_wk && !launch_mxfp8_prefill_gemm(pf.norm_fp8, pf.norm_sc, L.w_idx_wk, L.s_idx_wk, pf.idx_k, M, 128u, KIMI_HIDDEN, st, engine.weights_v7_repacked)) ||
                (L.w_idx_w  && !launch_mxfp8_prefill_gemm(pf.norm_fp8, pf.norm_sc, L.w_idx_w,  L.s_idx_w,  pf.idx_w, M, 32u,  KIMI_HIDDEN, st, engine.weights_v7_repacked))) {
                return fail_sh_gemm("mla_in", l);
            }

            launch_rms_norm_quant(pf.mla_qa, L.q_norm, nullptr, pf.mla_qr_fp8, pf.mla_qr_sc, 1536u, nullptr, M, st);
            if (!launch_mxfp8_prefill_gemm(pf.mla_qr_fp8, pf.mla_qr_sc, L.w_qb, L.s_qb, pf.mla_qb, M, 3072u, 1536u, st, engine.weights_v7_repacked)) {
                return fail_sh_gemm("mla_qb", l);
            }
            if (L.w_idx_wq) {
                if (!launch_mxfp8_prefill_gemm(pf.mla_qr_fp8, pf.mla_qr_sc, L.w_idx_wq, L.s_idx_wq, pf.idx_q, M, 4096u, 1536u, st, engine.weights_v7_repacked)) {
                    return fail_sh_gemm("mla_idx_wq", l);
                }
            }
            launch_mla_absorb_q(pf.mla_qb, L.kv_b_bf16, pf.mla_q_abs, pf.mla_q_pe, nullptr, M, st, L.wuk_stride_rows);

            // Normalize all M rows into pf.sh_stage_mla / pf.sh_stage_dsa & write directly to sched_v7!
            launch_mla_kv_norm_append(pf.mla_kva, L.kv_norm, nullptr, 0u, M, nullptr, M, st, pf.sh_stage_mla);
            if (L.w_idx_wk && L.idx_knorm_w && L.idx_knorm_b) {
                launch_dsa_k_norm_append(pf.idx_k, L.idx_knorm_w, L.idx_knorm_b, nullptr, 0u, M, nullptr, M, st, pf.sh_stage_dsa);
            }
            for (uint32_t k0 = 0u; k0 < M; k0 += SCHED_MAX_BATCH_ROWS) {
                uint32_t wk = std::min<uint32_t>(SCHED_MAX_BATCH_ROWS, M - k0);
                if (sched_v7_launch_batched_mla_kv_write(
                        engine.sched, mla_idx, pf.sh_stage_mla,
                        pf_sr + k0, pf_pg + k0, pf_off + k0, wk, st) != SCHED_OK) {
                    return KIMI_FAST_ERR_CUDA;
                }
            }
            if (L.w_idx_wk) {
                launch_batched_dsa_kv_write(
                    pf.sh_stage_dsa, pf.sh_pf_sr, pf.sh_pf_pg, pf.sh_pf_off,
                    M, mla_idx, n_mla_total, kv_rank, kv_world, max_local_kv_pages, dsa_slab, st);
            }

            const __nv_bfloat16* mla_base = nullptr;
            uint64_t page_stride = 0ull;
            if (sched_v7_get_mla_layer_view(engine.sched, mla_idx, &mla_base, &page_stride) != SCHED_OK) {
                return KIMI_FAST_ERR_INVALID_ARG;
            }
            const __nv_bfloat16* dsa_layer_base = dsa_slab + uint64_t(mla_idx) * SCHED_PAGE_TOKENS * KIMI_IDX_DIM;
            const uint64_t dsa_page_stride = uint64_t(n_mla_total) * SCHED_PAGE_TOKENS * KIMI_IDX_DIM;

            // Causal 16-row sub-waves over [start_pos .. end_pos - 1]
            for (uint32_t r0 = 0u; r0 < M; r0 += CTX_V6_MAX_TREE_M) {
                uint32_t rw = std::min<uint32_t>(CTX_V6_MAX_TREE_M, M - r0);
                uint32_t wave_comm_len = start_pos + r0;
                uint32_t wave_lp = (wave_comm_len + SCHED_PAGE_TOKENS - 1u) >> SCHED_PAGE_SHIFT;
                uint32_t wave_own = 0u;
                for (uint32_t lp = 0u; lp < wave_lp; lp++) {
                    if (seq_pages[lp] != SCHED_INVALID_SLOT && sched_page_owner(seq_pages[lp], lp, kv_world) == kv_rank) {
                        wave_own++;
                    }
                }
                bool wave_dsa = (wave_comm_len + rw > KIMI_IDX_KEEP);

                const __nv_bfloat16* w_q_abs   = pf.mla_q_abs + uint64_t(r0) * 16ull * 512ull;
                const __nv_bfloat16* w_q_pe    = pf.mla_q_pe  + uint64_t(r0) * 16ull * 64ull;
                const __nv_bfloat16* w_stage_m = pf.sh_stage_mla + uint64_t(r0) * 576ull;
                const __nv_bfloat16* w_stage_d = pf.sh_stage_dsa + uint64_t(r0) * KIMI_IDX_DIM;
                __nv_bfloat16*       w_out     = pf.mla_out   + uint64_t(r0) * 16ull * 512ull;

                fill_sh_pf_wave_kernel<<<1, 64, 0, st>>>(
                    ba.uu_row_mode, ba.uu_row_comm,
                    ba.d_batch_gath_descs,
                    ba.gathered_kv, w_stage_m, ba.uu_remap_slots, ba.uu_row_out_cnts,
                    rw, wave_dsa ? 0u : 1u, wave_comm_len,
                    CTX_V6_MAX_TREE_M * KIMI_IDX_KEEP, KIMI_IDX_KEEP,
                    rw, CTX_V6_GATH_UNIQUE_INDEXED);

                if (wave_dsa) {
                    KimiFastStatus dsa_st =
#if defined(KIMI_TURBO_DSA_TC) && KIMI_TURBO_DSA_TC
                        engine.turbo_dsa_tc()
                            ? ctx_v6_dsa_select_topk_strided_tc(
                                  dsa_layer_base, dsa_page_stride, max_local_kv_pages,
                                  ba.d_lpt, wave_lp, ba.d_owned, wave_own,
                                  wave_comm_len, w_stage_d, rw, include_staged,
                                  pf.idx_q + uint64_t(r0) * 4096ull,
                                  pf.idx_w + uint64_t(r0) * 32ull, nullptr,
                                  nullptr, nullptr, rw, KIMI_IDX_KEEP,
                                  ba.dsa_scr_scores, ba.dsa_scr_pos, ba.dsa_scr_slots, ba.dsa_scr_cap,
                                  ba.dsa_hist, ba.dsa_meta,
                                  ba.dsa_loc_slots, ba.dsa_loc_pos, ba.dsa_loc_scores, ba.dsa_loc_counts, st)
                            :
#endif
                        ctx_v6_dsa_select_topk_strided(
                            dsa_layer_base, dsa_page_stride, max_local_kv_pages,
                            ba.d_lpt, wave_lp, ba.d_owned, wave_own,
                            wave_comm_len, w_stage_d, rw, include_staged,
                            pf.idx_q + uint64_t(r0) * 4096ull,
                            pf.idx_w + uint64_t(r0) * 32ull, nullptr,
                            nullptr, nullptr, rw, KIMI_IDX_KEEP,
                            ba.dsa_scr_scores, ba.dsa_scr_pos, ba.dsa_scr_slots, ba.dsa_scr_cap,
                            ba.dsa_hist, ba.dsa_meta,
                            ba.dsa_loc_slots, ba.dsa_loc_pos, ba.dsa_loc_scores, ba.dsa_loc_counts, st);
                    if (engine.has_ctrl) {
                        int32_t dsa_chk = engine.sync_ctrl_status((dsa_st == KIMI_FAST_OK) ? KIMI_BATCH_OK : int32_t(dsa_st));
                        if (dsa_chk != KIMI_BATCH_OK) {
                            return (dsa_st != KIMI_FAST_OK) ? dsa_st : KIMI_FAST_ERR_RDMA;
                        }
                    } else if (dsa_st != KIMI_FAST_OK) {
                        return dsa_st;
                    }
                    launch_comm_v5_dsa_topk_allgather(
                        engine.comm_mem, ba.dsa_loc_scores, ba.dsa_loc_pos, ba.dsa_loc_slots, ba.dsa_loc_counts,
                        rw, KIMI_IDX_KEEP,
                        ba.dsa_rk_scores, ba.dsa_rk_pos, ba.dsa_rk_slots, ba.dsa_rk_counts,
                        COMM_V5_SLOT_AUX, st);
                    if (ctx_v6_dsa_merge_ranks_topk(
                            ba.dsa_rk_scores, ba.dsa_rk_pos, ba.dsa_rk_slots, ba.dsa_rk_counts,
                            rw, kv_world, KIMI_IDX_KEEP,
                            ba.dsa_glb_slots, ba.dsa_glb_pos, ba.dsa_glb_scores, ba.dsa_glb_counts, st) != KIMI_FAST_OK) {
                        return KIMI_FAST_ERR_CUDA;
                    }
                }

                uint32_t upper_keys = wave_dsa ? (rw * KIMI_IDX_KEEP) : wave_comm_len;
                engine.launch_uu_and_compact_kv(
                    mla_base, page_stride, max_local_kv_pages,
                    0u, rw, 0u,
                    wave_dsa ? ba.dsa_glb_slots : nullptr,
                    wave_dsa ? ba.dsa_glb_counts : nullptr,
                    wave_dsa ? nullptr : ba.d_kda_st,
                    upper_keys, false, ba.gathered_kv, st);
                KimiFastStatus gath_st =
#if defined(KIMI_TURBO_MLA_TC) && KIMI_TURBO_MLA_TC
                    engine.turbo_mla_tc()
                        ? ctx_v6_mla_attend_gathered_batched_tc(
                              ba.d_batch_gath_descs, ba.d_row_seq_map, 1u, rw, KIMI_IDX_KEEP,
                              &engine.mla_scratch, w_q_abs, w_q_pe, w_out, st)
                        :
#endif
                    ctx_v6_mla_attend_gathered_batched_with_layout(CTX_V6_DESC_KEYS_ALIGNED16,
                        ba.d_batch_gath_descs, ba.d_row_seq_map, 1u, rw, KIMI_IDX_KEEP,
                        &engine.mla_scratch, w_q_abs, w_q_pe, w_out, st);
                if (gath_st != KIMI_FAST_OK) {
                    return KIMI_FAST_ERR_CUDA;
                }
            }

            if (L.wuv_packed) {
                kimi_v5::launch_mla_unabsorb_v_coalesced(
                    pf.mla_out, L.wuv_packed, pf.g_raw, pf.attn_out, pf.attn_fp8, pf.attn_sc, M, st);
            } else {
                launch_mla_unabsorb_v_gate_quant(pf.mla_out, L.kv_b_bf16, pf.g_raw,
                                                 pf.attn_out, pf.attn_fp8, pf.attn_sc, nullptr, M, st);
            }
            mla_idx++;
        }
        return KIMI_FAST_OK;
    }

    KimiFastStatus run_legacy() {
        if (engine.embed_buf.ptr) {
            launch_embed_gather(static_cast<const __nv_bfloat16*>(engine.embed_buf.ptr),
                                pf.bank[0], nullptr, pf.d_toks, M, st);
        }

        auto comm_pf_ar_bf16 = [&](const __nv_bfloat16* in_p, __nv_bfloat16* out_p, uint32_t rows, uint32_t cols, uint32_t pslot) {
            constexpr uint32_t MAX_BF16_R = 1024u;
            for (uint32_t r0 = 0; r0 < rows; r0 += MAX_BF16_R) {
                uint32_t rc = std::min<uint32_t>(MAX_BF16_R, rows - r0);
                kimi_comm_v5_prefill_scatter_send_bf16(&engine.comm_mem, in_p + uint64_t(r0) * cols, rc, cols, pslot, st);
                kimi_comm_v5_prefill_owner_reduce_send_bf16(&engine.comm_mem, nullptr, rc, cols, pslot, st);
                kimi_comm_v5_prefill_gather_wait_bf16(&engine.comm_mem, out_p + uint64_t(r0) * cols, rc, cols, pslot, st);
            }
        };
        auto comm_pf_ar_f32 = [&](const float* in_p, float* out_p, uint32_t rows, uint32_t cols, uint32_t pslot) {
            constexpr uint32_t MAX_F32_R = 512u;
            for (uint32_t r0 = 0; r0 < rows; r0 += MAX_F32_R) {
                uint32_t rc = std::min<uint32_t>(MAX_F32_R, rows - r0);
                kimi_comm_v5_prefill_scatter_send_f32(&engine.comm_mem, in_p + uint64_t(r0) * cols, rc, cols, pslot, st);
                kimi_comm_v5_prefill_owner_reduce_send_f32(&engine.comm_mem, nullptr, rc, cols, pslot, st);
                kimi_comm_v5_prefill_gather_wait_f32(&engine.comm_mem, out_p + uint64_t(r0) * cols, rc, cols, pslot, st);
            }
        };

        uint32_t kda_idx = 0u, mla_idx = 0u, bank_cnt = 0u;
        for (uint32_t l = 0u; l < engine.num_layers; l++) {
            const LoadedLayer& L = engine.layers[l];
            const bool writes = ((l % KIMI_ATTN_RES_BLOCK) == 0u);

            AttnResPtrs ap_attn{};
            ap_attn.num_cands = bank_cnt + 1u;
            for (uint32_t b = 0u; b < ap_attn.num_cands; b++) ap_attn.cands[b] = pf.bank[b];
            if (launch_attn_res_norm(ap_attn, L.attn_res_norm, L.attn_res_proj, L.input_ln,
                                     pf.norm_bf16, pf.norm_fp8, pf.norm_sc, nullptr, M, st) != cudaSuccess) {
                return KIMI_FAST_ERR_CUDA;
            }
            if (writes && bank_cnt < KIMI_MAX_BANK) {
                bank_cnt++;
                cudaMemsetAsync(pf.bank[bank_cnt], 0, uint64_t(M) * KIMI_HIDDEN * 2ull, st);
            }
            __nv_bfloat16* prefix_ptr = pf.bank[bank_cnt];

            auto rc = attention(L, l, kda_idx, mla_idx);
            if (rc != KIMI_FAST_OK) return rc;
            if (!launch_mxfp8_prefill_gemm(pf.attn_fp8, pf.attn_sc, L.w_o, L.s_o, pf.proj_out, M, KIMI_HIDDEN, 2048u, st, engine.weights_v7_repacked)) {
                return fail_sh_gemm("o_proj", l);
            }
            comm_pf_ar_bf16(pf.proj_out, pf.ar_out, M, KIMI_HIDDEN, 0u);
            launch_add_residual_bf16(prefix_ptr, pf.ar_out, nullptr, KIMI_HIDDEN, nullptr, M, st);

            AttnResPtrs ap_mlp{};
            ap_mlp.num_cands = bank_cnt + 1u;
            for (uint32_t b = 0u; b < ap_mlp.num_cands; b++) ap_mlp.cands[b] = pf.bank[b];
            if (launch_attn_res_norm(ap_mlp, L.mlp_res_norm, L.mlp_res_proj, L.post_attn_ln,
                                     pf.norm_bf16, pf.norm_fp8, pf.norm_sc, nullptr, M, st) != cudaSuccess) {
                return KIMI_FAST_ERR_CUDA;
            }

            if (L.is_dense_ffn) {
                if (!launch_mxfp8_prefill_gemm(pf.norm_fp8, pf.norm_sc, L.w_dense_gate, L.s_dense_gate, pf.dense_gate, M, 5632u, KIMI_HIDDEN, st, engine.weights_v7_repacked) ||
                    !launch_mxfp8_prefill_gemm(pf.norm_fp8, pf.norm_sc, L.w_dense_up,   L.s_dense_up,   pf.dense_up,   M, 5632u, KIMI_HIDDEN, st, engine.weights_v7_repacked)) {
                    return fail_sh_gemm("dense_gate_up", l);
                }
                launch_situ_quant(pf.dense_gate, pf.dense_up, pf.dense_fp8, pf.dense_sc, 5632u, nullptr, M, st);
                if (!launch_mxfp8_prefill_gemm(pf.dense_fp8, pf.dense_sc, L.w_dense_down, L.s_dense_down, pf.proj_out, M, KIMI_HIDDEN, 5632u, st, engine.weights_v7_repacked)) {
                    return fail_sh_gemm("dense_down", l);
                }
                comm_pf_ar_bf16(pf.proj_out, pf.ar_out, M, KIMI_HIDDEN, 1u);
                launch_add_residual_bf16(prefix_ptr, pf.ar_out, nullptr, KIMI_HIDDEN, nullptr, M, st);
            } else {
                cudaEventRecord(engine.ev_split, st);
                cudaStreamWaitEvent(engine.stream_side, engine.ev_split, 0);
                if (L.shared_gate_k2) {
                    for (uint32_t r0 = 0u; r0 < M; r0 += 16u) {
                        uint32_t rm = std::min<uint32_t>(16u, M - r0);
                        launch_shared_k2_mlp(pf.norm_bf16 + uint64_t(r0) * KIMI_HIDDEN,
                                             L.shared_gate_k2, L.shared_up_k2, L.shared_down_k2,
                                             L.shared_scales, engine.shared_bt,
                                             pf.shared_f32 + uint64_t(r0) * KIMI_HIDDEN,
                                             nullptr, rm, engine.stream_side, engine.shared_part);
                    }
                }
                cudaEventRecord(engine.ev_join, engine.stream_side);

                if (engine.tp6_sharded_moe_dense) {
                    launch_router_bf16_local_topk16(pf.norm_bf16, L.w_router, L.router_bias,
                                                    L.router_offset, L.router_count,
                                                    pf.r_cands, pf.r_scr, nullptr, M, st);
                    if (!launch_mxfp8_prefill_gemm(pf.norm_fp8, pf.norm_sc, L.w_down_proj, L.s_down_proj,
                                                   pf.down_loc, M, L.down_count, KIMI_HIDDEN, st, engine.weights_v7_repacked)) {
                        return fail_sh_gemm("down_proj_tp6", l);
                    }
                    for (uint32_t r0 = 0u; r0 < M; r0 += 256u) {
                        uint32_t rm = std::min<uint32_t>(256u, M - r0);
                        kimi_comm_v5_allgather_down_router_send(
                            &engine.comm_mem, &engine.dr_desc, pf.down_loc + uint64_t(r0) * L.down_count,
                            reinterpret_cast<const CommV5RouterCand*>(pf.r_cands + uint64_t(r0) * KIMI_TOP_K),
                            rm, COMM_V5_SLOT_DOWN_ROUTER_AG, st);
                        kimi_comm_v5_allgather_down_router_wait(
                            &engine.comm_mem, &engine.dr_desc, pf.down_lat + uint64_t(r0) * KIMI_ROUTED_HIDDEN,
                            nullptr, nullptr, pf.topk_gates + uint64_t(r0) * KIMI_TOP_K,
                            pf.topk_ids + uint64_t(r0) * KIMI_TOP_K,
                            rm, COMM_V5_SLOT_DOWN_ROUTER_AG, st);
                    }
                } else {
                    launch_router_bf16_topk16(pf.norm_bf16, L.w_router, L.router_bias,
                                              pf.topk_ids, pf.topk_gates, pf.r_scr, nullptr, M, st);
                    if (!launch_mxfp8_prefill_gemm(pf.norm_fp8, pf.norm_sc, L.w_down_proj, L.s_down_proj,
                                                   pf.down_lat, M, KIMI_ROUTED_HIDDEN, KIMI_HIDDEN, st, engine.weights_v7_repacked)) {
                        return fail_sh_gemm("down_proj", l);
                    }
                }

                if (L.moe_tp6_buf.ptr) {
                    if (!run_prefill_moe_v5(L, pf, M,
#if KIMI_TURBO_PREFILL_DYNK
                                            l, prefill_dynk::eligible_rows(engine.turbo != nullptr, M, prompt_end() - start_pos),
#endif
                                            st)) {
                        return fail_sh_gemm("moe_prefill_full", l);
                    }
                } else {
                    cudaMemsetAsync(pf.moe_f32, 0, uint64_t(M) * KIMI_ROUTED_HIDDEN * 4ull, st);
                }

                cudaStreamWaitEvent(st, engine.ev_join, 0);
                launch_pack_moe_shared_f32(pf.moe_f32, L.shared_gate_k2 ? pf.shared_f32 : nullptr,
                                           pf.ms_in_f32, nullptr, M, st);
                comm_pf_ar_f32(pf.ms_in_f32, pf.ms_ar_f32, M, KIMI_MOE_SHARED_COLS, 2u);
                const float* ms_full = pf.ms_ar_f32;
                launch_routed_norm_quant_packed_f32(ms_full, L.routed_norm, pf.routed_fp8, pf.routed_sc, nullptr, M, st);

                if (engine.tp6_sharded_moe_dense) {
                    if (!launch_mxfp8_prefill_gemm(pf.routed_fp8, pf.routed_sc, L.w_up_proj, L.s_up_proj,
                                                   pf.up_loc, M, L.up_count, KIMI_ROUTED_HIDDEN, st, engine.weights_v7_repacked)) {
                        return fail_sh_gemm("up_proj_tp6", l);
                    }
                    for (uint32_t r0 = 0u; r0 < M; r0 += 256u) {
                        uint32_t rm = std::min<uint32_t>(256u, M - r0);
                        launch_comm_v5_up_allgather_add_residual_f32(
                            engine.comm_mem, pf.up_loc + uint64_t(r0) * L.up_count, L.up_count,
                            ms_full + uint64_t(r0) * KIMI_MOE_SHARED_COLS,
                            prefix_ptr + uint64_t(r0) * KIMI_HIDDEN,
                            nullptr, rm, COMM_V5_SLOT_UP_AG, st, engine.opt_decode_split_shared);
                    }
                } else {
                    if (!launch_mxfp8_prefill_gemm(pf.routed_fp8, pf.routed_sc, L.w_up_proj, L.s_up_proj,
                                                   pf.proj_out, M, KIMI_HIDDEN, KIMI_ROUTED_HIDDEN, st, engine.weights_v7_repacked)) {
                        return fail_sh_gemm("up_proj", l);
                    }
                    launch_add_routed_shared_residual_f32(prefix_ptr, pf.proj_out, ms_full, nullptr, M, st);
                }
            }

            if (capture_dspark && engine.has_dspark_loaded()) {
                uint32_t layer_1b = l + 1u;
                for (uint32_t ti = 0u; ti < 5u; ti++) {
                    if (layer_1b == engine.dspark_tap_layer(ti)) {
                        cudaMemcpyAsync(pf.taps[ti], prefix_ptr, uint64_t(M) * KIMI_HIDDEN * 2ull,
                                        cudaMemcpyDeviceToDevice, st);
                    }
                }
            }
        }

        if (capture_dspark && engine.has_dspark_ctx()) {
            const __nv_bfloat16* t5[5] = {pf.taps[0], pf.taps[1], pf.taps[2], pf.taps[3], pf.taps[4]};
            if (!is_last_chunk) {
                KimiFastStatus irc = engine.ingest_dspark_taps(t5, M, start_pos, st);
                if (irc != KIMI_FAST_OK) return irc;
                engine.pending_dspark_taps = 0u;
                engine.pending_dspark_ctx_preproj = false;
            } else {
                if (M > 1u) {
                    KimiFastStatus irc = engine.ingest_dspark_taps(t5, M - 1u, start_pos, st);
                    if (irc != KIMI_FAST_OK) return irc;
                }
                for (uint32_t ti = 0u; ti < 5u; ti++) {
                    cudaMemcpyAsync(engine.dspark_acc_taps + uint64_t(ti) * 16ull * KIMI_HIDDEN,
                                    pf.taps[ti] + uint64_t(M - 1u) * KIMI_HIDDEN,
                                    KIMI_HIDDEN * 2ull, cudaMemcpyDeviceToDevice, st);
                }
                engine.pending_dspark_taps = 1u;
                engine.pending_dspark_ctx_preproj = false;
            }
        }

        if (is_last_chunk && need_head && engine.w_lm_head && engine.final_norm) {
            for (uint32_t b = 0u; b <= bank_cnt; b++) {
                cudaMemcpyAsync(engine.attn_bank[b], pf.bank[b] + uint64_t(M - 1u) * KIMI_HIDDEN,
                                KIMI_HIDDEN * 2ull, cudaMemcpyDeviceToDevice, st);
            }
            AttnResPtrs ap_out{};
            ap_out.num_cands = bank_cnt + 1u;
            for (uint32_t b = 0u; b < ap_out.num_cands; b++) ap_out.cands[b] = engine.attn_bank[b];
            if (launch_attn_res_norm(ap_out, engine.out_res_norm, engine.out_res_proj, engine.final_norm,
                                     engine.norm_bf16, engine.norm_fp8, engine.norm_sc, nullptr, 1u, st) != cudaSuccess) {
                return KIMI_FAST_ERR_CUDA;
            }
            Fp8Seg lm_seg = {engine.w_lm_head, engine.s_lm_head, engine.logits_local, engine.vocab_count};
            if (!launch_mxfp8_gemv_multi(engine.norm_fp8, engine.norm_sc, &lm_seg, 1u, KIMI_HIDDEN, nullptr, 1u, nullptr, st)) {
                return fail_prefill_lm_head(engine, "exec_prefill_sharded_v8", st);
            }
            if (engine.sampling_temp > 0.0f) {
                uint64_t last_pos = uint64_t(start_pos) + uint64_t(M - 1u);
                KimiFastStatus grc = engine.apply_gumbel_sampling_if_needed(&last_pos, 1u, st);
                if (grc != KIMI_FAST_OK) return grc;
            } else {
                launch_vocab_local_argmax(engine.logits_local, engine.vocab_offset, engine.vocab_count,
                                          engine.argmax_val, engine.argmax_id, nullptr, 1u, st);
                if (attn_res_take_launch_error() != cudaSuccess) {
                    if (engine.rdma_enabled && engine.comm) {
                        kimi_comm_v5_inject_error(engine.comm, COMM_V5_ERR_STOPPED);
                    }
                    return KIMI_FAST_ERR_CUDA;
                }
                launch_comm_v5_argmax_allgather(engine.comm_mem, engine.argmax_val, engine.argmax_id,
                                                nullptr, 1u, engine.d_out_tokens, COMM_V5_SLOT_ARGMAX_AG, st);
            }
            const bool extract_lp = (top_logprobs > 0u);
            if (extract_lp) {
                KimiFastStatus lrc = engine.enqueue_extract_logprobs(nullptr, 1u, top_logprobs, st);
                if (lrc != KIMI_FAST_OK) return lrc;
            }
            const bool want_pred_r0 = (out_next_token != nullptr) || (extract_lp && engine.cfg.rank == 0u);
            if (want_pred_r0) {
                cudaMemcpyAsync(engine.h_pinned_tokens, engine.d_out_tokens, sizeof(uint32_t), cudaMemcpyDeviceToHost, st);
            }
            if (cudaStreamSynchronize(st) != cudaSuccess) return KIMI_FAST_ERR_CUDA;
            if (engine.comm && kimi_comm_v5_get_error(engine.comm) != COMM_V5_OK) return KIMI_FAST_ERR_RDMA;
            if (extract_lp) {
                uint32_t tok_pred = engine.h_pinned_tokens[0];
                KimiFastStatus flp = engine.finalize_logprobs_synced(1u, &top_logprobs, &tok_pred, &engine.last_step_logprobs);
                if (flp != KIMI_FAST_OK) return flp;
            }
            if (out_next_token) *out_next_token = engine.h_pinned_tokens[0];
        } else if (cudaStreamSynchronize(st) != cudaSuccess) {
            return KIMI_FAST_ERR_CUDA;
        }
        if (engine.comm && kimi_comm_v5_get_error(engine.comm) != COMM_V5_OK) return KIMI_FAST_ERR_RDMA;
        return KIMI_FAST_OK;
    }

};
}  // namespace

KimiFastStatus KimiEngine::exec_prefill_sharded_v8(uint32_t sid, const uint32_t* tokens, uint32_t M,
                                                   uint32_t start_pos, bool is_last_chunk,
                                                   bool need_head, uint32_t* out_next_token,
                                                   uint32_t top_logprobs,
                                                   ShardedDraftCapture draft_capture,
                                                   const PrefillKdaCkpts* kda_ckpts) {
#if KIMI_DSPARK_CTX_WITH_TIP
    if (draft_capture != kSkipDraft) touch_c1_draft_work();
    else touch_c1_work();
#else
    touch_c1_work();
#endif
#ifdef KIMI_HAS_PREFILL_V7
    const bool sh_use_v7 = use_prefill_v7;
#else
    const bool sh_use_v7 = false;
#endif
    uint32_t max_sh_m = sh_use_v7 ? pf_v7_chunk_m : 256u;
#if defined(KIMI_HAS_PREFILL_V7) && KIMI_PREFILL_SUPERCHUNK
    if (pf_super_enabled && M > max_sh_m && kda_ckpts && M <= kimi_v7::MOE_V7_SUPER_M &&
        M % kimi_v7::MOE_V7_MAX_M == 0u && kda_ckpts->n + 1u == M / kimi_v7::MOE_V7_MAX_M) {
        max_sh_m = M;
    }
#endif
    if (!sched || !rdma_enabled || ctx_pools.empty() || M == 0u || M > max_sh_m ||
        (kda_ckpts && kda_ckpts->n > 0u && (!sh_use_v7 || kda_ckpts->n > PrefillKdaCkpts::kMax))) {
        return KIMI_FAST_ERR_INVALID_ARG;
    }
    ShardedPrefillStep step{*this, sid, tokens, M, start_pos, is_last_chunk, need_head,
                            out_next_token, top_logprobs, draft_capture, sh_use_v7, kda_ckpts};
    auto rc = step.prepare();
#ifdef KIMI_HAS_PREFILL_V7
    if (sh_use_v7) {
        if (rc == KIMI_FAST_OK) rc = step.run_v7();
        rc = step.finish_logprob_head(rc);
#if KIMI_DSA_PERSIST_BOUNDS && KIMI_DSA_PERSIST_BOUNDS_CHECK
        if (!report_dsa_bounds(false)) return KIMI_FAST_ERR_CUDA;
#endif
        return rc;
    }
#endif
    if (rc != KIMI_FAST_OK) return rc;
    return step.run_legacy();
}


}  // namespace kimi
