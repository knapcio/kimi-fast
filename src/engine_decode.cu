// engine_decode.cu — Decode forward pass, CUDA graph capture, Gumbel/logprobs & dynamic ctx_v6 pass
#include "engine_state.h"
#include "../comm_v5/comm_decode_v5.cuh"

namespace kimi {

// Forward declaration for extended c_up launcher with L2 weight prefetch (defined in kimi_comm_v5_ext.cu)
void launch_comm_v5_up_allgather_add_residual_f32_pf(
    const CommV5DevMem& mem, const __nv_bfloat16* local_up_bf16, uint32_t up_count,
    const float* ms_full_f32, __nv_bfloat16* dst_prefix, const KimiStepState* d_state,
    uint32_t explicit_m, uint32_t slot, cudaStream_t stream, int split_shared,
    const void* prefetch_ptr, uint32_t prefetch_bytes);

static uint32_t decode_l2_prefetch_cap_bytes() {
    static const uint32_t cached = []() -> uint32_t {
        if (!engine_env_flag("KIMI_COMM_V5_L2_PREFETCH", true)) return 0u;
        const char* kb_s = std::getenv("KIMI_COMM_V5_L2_PREFETCH_KB");
        uint32_t kb = 4096u;
        if (kb_s && kb_s[0] != '\0') {
            unsigned long v = std::strtoul(kb_s, nullptr, 10);
            kb = (v > 65536ul) ? 65536u : static_cast<uint32_t>(v);
        }
        return kb * 1024u;
    }();
    return cached;
}

static bool decode_sh_overlap_enabled() {
    static const bool cached = []() -> bool {
        if (const char* s = std::getenv("KIMI_FAST_DECODE_SH_OVERLAP"); s && s[0] != '\0') {
            return std::atoi(s) != 0;
        }
        return engine_env_flag("KIMI_COMM_V5_DECODE_SH_OVERLAP", true);
    }();
    return cached;
}

static bool decode_ar_bf16_residual_enabled() {
    static const bool cached = []() -> bool {
        return engine_env_flag("KIMI_COMM_V5_AR_BF16_RESIDUAL", true);
    }();
    return cached;
}

static bool decode_ar_routed_fuse_enabled() {
    static const bool cached = []() -> bool {
        return engine_env_flag("KIMI_COMM_V5_AR_F32_ROUTED_FUSE", true);
    }();
    return cached;
}

static bool decode_direct_stage_enabled() {
    static const bool cached = []() -> bool {
        return engine_env_flag("KIMI_FAST_DEC_DIRECT_STAGE", false);
    }();
    return cached;
}

static bool decode_kda_fb_bf16_fuse_enabled() {
    static const bool cached = []() -> bool {
        return engine_env_flag("KIMI_FAST_KDA_FB_BF16_FUSE", false);
    }();
    return cached;
}

static constexpr uint32_t KIMI_SH_K2_PREFETCH_BYTES = 3u * 8u * 56u * 4096u; // 5,505,024 B (gate+up+down)

__global__ void extract_gumbel_f64_ids_kernel(
    const KimiLmHeadArgmaxPairF64* __restrict__ pairs,
    uint32_t* __restrict__ out_ids,
    uint32_t M)
{
    uint32_t i = threadIdx.x;
    if (i < M) out_ids[i] = pairs[i].global_id;
}

void launch_extract_gumbel_f64_ids(
    const KimiLmHeadArgmaxPairF64* pairs, uint32_t* out_ids, uint32_t M, cudaStream_t st)
{
    extract_gumbel_f64_ids_kernel<<<1, 16, 0, st>>>(pairs, out_ids, M);
}

// Record exact 93-layer forward pass into a static CUDA Graph (kv_len + M <= 2048)!
// Uses comm_v5 split-phase 0-SM decode RDMA + coalesced W_uv MLA (331x faster) + DSA key staging!
void KimiEngine::record_pass(cudaStream_t st, uint32_t max_m, uint32_t max_groups,
                             bool inplace_kda, bool tree_mla, bool with_head,
                             ProfileAcc* prof, bool with_greedy_argmax) {
    auto mk = [&](cudaStream_t s) -> cudaEvent_t { return prof ? prof->mark(s) : nullptr; };
    auto ad = [&](cudaEvent_t a, cudaEvent_t b, ProfileAcc::Bucket bk, bool side = false) {
        if (prof && a && b) prof->add(a, b, bk, side);
    };

    cudaEvent_t e_cur = mk(st);
    if (embed_buf.ptr) {
        launch_embed_gather(static_cast<const __nv_bfloat16*>(embed_buf.ptr),
                            attn_bank[0], d_state, nullptr, max_m, st);
    }
    { cudaEvent_t e_nxt = mk(st); ad(e_cur, e_nxt, ProfileAcc::B_EMBED); e_cur = e_nxt; }

    const uint32_t pf_cap          = decode_l2_prefetch_cap_bytes();
    const bool opt_sh_ov           = decode_sh_overlap_enabled();
    const bool opt_ar_res          = decode_ar_bf16_residual_enabled();
    const bool opt_ar_routed_fuse  = decode_ar_routed_fuse_enabled();
    const bool opt_dec_direct_stage = decode_direct_stage_enabled();
    const bool opt_kda_fb_bf16_fuse = decode_kda_fb_bf16_fuse_enabled();
    const bool opt_tap_ov          = dspark_tap_overlap_active_for_pass(with_head);
    const bool fc_sharded  = (opt_tap_ov && opt_dspark_shard_fc && rdma_enabled &&
                              cfg.world_size == 6u && comm_mem.loopback_mode == 0u);
    const uint32_t fc_off  = fc_sharded ? ((cfg.rank < 2u) ? (cfg.rank * 1216u) : (2432u + (cfg.rank - 2u) * 1184u)) : 0u;
    const uint32_t fc_cnt  = fc_sharded ? ((cfg.rank < 2u) ? 1216u : 1184u) : KIMI_HIDDEN;
    const uint8_t* w_fc_sl = opt_tap_ov ? (dspark.w_fc + uint64_t(fc_off) * DSPARK_TAP_CONCAT) : nullptr;
    const uint8_t* s_fc_sl = opt_tap_ov ? (dspark.s_fc + uint64_t(fc_off) * (DSPARK_TAP_CONCAT >> 5u)) : nullptr;

    uint32_t kda_idx = 0, mla_idx = 0;
    uint32_t bank_cnt = 0;

    for (uint32_t l = 0; l < num_layers; l++) {
        const LoadedLayer& L = layers[l];
        const bool writes = ((l % KIMI_ATTN_RES_BLOCK) == 0u);
        const void* pf_next_attn   = nullptr;
        uint32_t    pf_next_attn_b = 0u;
        if (pf_cap > 0u) {
            if (l + 1u < num_layers) {
                const LoadedLayer& NL = layers[l + 1u];
                if (NL.is_mla && NL.w_qa) {
                    pf_next_attn   = static_cast<const void*>(NL.w_qa);
                    pf_next_attn_b = std::min<uint32_t>(pf_cap, 1536u * KIMI_HIDDEN);
                } else if (!NL.is_mla && NL.w_qkvg) {
                    pf_next_attn   = static_cast<const void*>(NL.w_qkvg);
                    pf_next_attn_b = std::min<uint32_t>(pf_cap, 8192u * KIMI_HIDDEN);
                }
            } else if (with_head && w_lm_head && vocab_count > 0u) {
                pf_next_attn   = static_cast<const void*>(w_lm_head);
                pf_next_attn_b = static_cast<uint32_t>(
                    std::min<uint64_t>(pf_cap, uint64_t(vocab_count) * KIMI_HIDDEN));
            }
        }

        // --- Sub-layer A: Block AttnRes + input_layernorm + MXFP8 quant ---
        AttnResPtrs ap_attn{};
        ap_attn.num_cands = bank_cnt + 1u;
        for (uint32_t b = 0; b < ap_attn.num_cands; b++) ap_attn.cands[b] = attn_bank[b];
        launch_attn_res_norm(ap_attn, L.attn_res_norm, L.attn_res_proj, L.input_ln,
                             norm_bf16, norm_fp8, norm_sc, d_state, max_m, st);

        if (writes && bank_cnt < KIMI_MAX_BANK) {
            bank_cnt++;
            cudaMemsetAsync(attn_bank[bank_cnt], 0, uint64_t(max_m) * KIMI_HIDDEN * 2ull, st);
        }
        __nv_bfloat16* prefix_ptr = attn_bank[bank_cnt];
        { cudaEvent_t e_nxt = mk(st); ad(e_cur, e_nxt, ProfileAcc::B_ATTN_RES); e_cur = e_nxt; }

        // --- Attention Mixing (KDA or Coalesced NoPE MLA-DSA) ---
        if (!L.is_mla) {
            Fp8Seg segs[6] = {
                {L.w_qkvg,                         L.s_qkvg,                         qkvg_out,                2048u},
                {L.w_qkvg + 2048ull * 7168ull,     L.s_qkvg + 2048ull * 224ull,      qkvg_out + 16u * 2048u,  2048u},
                {L.w_qkvg + 4096ull * 7168ull,     L.s_qkvg + 4096ull * 224ull,      qkvg_out + 32u * 2048u,  2048u},
                {L.w_qkvg + 6144ull * 7168ull,     L.s_qkvg + 6144ull * 224ull,      qkvg_out + 48u * 2048u,  2048u},
                {L.w_fa,                           L.s_fa,                           fa_out,                  128u},
                {L.w_b,                            L.s_b,                            b_out,                   16u},
            };
            launch_mxfp8_gemv_multi(norm_fp8, norm_sc, segs, 6u, KIMI_HIDDEN, d_state, max_m, nullptr, st, weights_v7_repacked);
            if (opt_kda_fb_bf16_fuse) {
                launch_mxfp8_gemv_bf16_in_k128(fa_out, L.w_fb, L.s_fb, fb_out, 2048u, d_state, max_m, st, weights_v7_repacked);
            } else {
                launch_act_quant_bf16_to_mxfp8(fa_out, fa_fp8, fa_sc, max_m, 128u, d_state, st);
                Fp8Seg fb_seg = {L.w_fb, L.s_fb, fb_out, 2048u};
                launch_mxfp8_gemv_multi(fa_fp8, fa_sc, &fb_seg, 1u, 128u, d_state, max_m, nullptr, st, weights_v7_repacked);
            }
            { cudaEvent_t e_nxt = mk(st); ad(e_cur, e_nxt, ProfileAcc::B_KDA_DENSE); e_cur = e_nxt; }

            __nv_bfloat16* ch = conv_hist[kda_idx];
            if (inplace_kda) {
                launch_kda_fused_decode(
                    qkvg_out, qkvg_out + 16u * 2048u, qkvg_out + 32u * 2048u, qkvg_out + 48u * 2048u,
                    fb_out, b_out, L.conv_q, L.conv_k, L.conv_v, L.dt_bias, L.a_log, L.o_norm,
                    ch, ch + 3u * 2048u, ch + 6u * 2048u,
                    kda_states[kda_idx], nullptr,
                    attn_out, attn_fp8, attn_sc, d_state, max_m, st,
                    nullptr, kda_y_f32);
            } else {
                launch_kda_tree_log_decode(
                    qkvg_out, qkvg_out + 16u * 2048u, qkvg_out + 32u * 2048u, qkvg_out + 48u * 2048u,
                    fb_out, b_out, L.conv_q, L.conv_k, L.conv_v, L.dt_bias, L.a_log, L.o_norm,
                    ch, ch + 3u * 2048u, ch + 6u * 2048u,
                    kda_states[kda_idx], kda_tree_logs[kda_idx], conv_tree_hist[kda_idx], kda_y_f32,
                    attn_out, attn_fp8, attn_sc, d_state, max_m, st);
            }
            { cudaEvent_t e_nxt = mk(st); ad(e_cur, e_nxt, ProfileAcc::B_KDA_CORE); e_cur = e_nxt; }
            kda_idx++;
        } else {
            auto& pool = ctx_pools[mla_idx];
            // Fuse q_a, kv_a, g, AND dsa_wk into ONE multi-segment MXFP8 GEMV!
            Fp8Seg mla_in_segs[4] = {
                {L.w_qa,     L.s_qa,     mla_qa_out,  1536u},
                {L.w_kva,    L.s_kva,    mla_kva_out, 576u},
                {L.w_g,      L.s_g,      qkvg_out,    2048u},
                {L.w_idx_wk, L.s_idx_wk, dsa_k_out,   128u},
            };
            uint32_t n_in = (L.w_idx_wk != nullptr) ? 4u : 3u;
            launch_mxfp8_gemv_multi(norm_fp8, norm_sc, mla_in_segs, n_in, KIMI_HIDDEN, d_state, max_m, nullptr, st, weights_v7_repacked);
            launch_rms_norm_quant(mla_qa_out, L.q_norm, nullptr, mla_qr_fp8, mla_qr_sc, 1536u, d_state, max_m, st);
            Fp8Seg qb_seg = {L.w_qb, L.s_qb, mla_qb_out, 3072u};
            launch_mxfp8_gemv_multi(mla_qr_fp8, mla_qr_sc, &qb_seg, 1u, 1536u, d_state, max_m, nullptr, st, weights_v7_repacked);
            { cudaEvent_t e_nxt = mk(st); ad(e_cur, e_nxt, ProfileAcc::B_MLA_DENSE); e_cur = e_nxt; }

            launch_mla_absorb_q(mla_qb_out, L.kv_b_bf16, mla_q_nope, mla_q_rope, d_state, max_m, st, L.wuk_stride_rows);

            __nv_bfloat16* tkv  = tree_mla ? pool.d_stage_mla : nullptr;
            __nv_bfloat16* tdsa = tree_mla ? pool.d_stage_dsa : nullptr;
            launch_mla_kv_norm_append(mla_kva_out, L.kv_norm, pool.d_mla_pages, 0u, kv_cap,
                                      d_state, max_m, st, tkv);
            if (L.w_idx_wk && L.idx_knorm_w && L.idx_knorm_b) {
                launch_dsa_k_norm_append(dsa_k_out, L.idx_knorm_w, L.idx_knorm_b, pool.d_dsa_pages,
                                         0u, kv_cap, d_state, max_m, st, tdsa);
            }
            launch_mla_dsa_decode(mla_q_nope, mla_q_rope, pool.d_mla_pages, qkvg_out,
                                  nullptr, kv_cap, KIMI_IDX_KEEP, mla_out_lat, d_state, max_m, st,
                                  mla_part_acc, mla_part_ml, tkv);
            if (L.wuv_packed) {
                // v5 coalesced W_uv (331x faster W_uv, 0-ULP parity!)
                launch_mla_unabsorb_v_coalesced_state(mla_out_lat, L.wuv_packed, qkvg_out,
                                                      attn_out, attn_fp8, attn_sc, d_state, max_m, st);
            } else {
                launch_mla_unabsorb_v_gate_quant(mla_out_lat, L.kv_b_bf16, qkvg_out,
                                                 attn_out, attn_fp8, attn_sc, d_state, max_m, st);
            }
            { cudaEvent_t e_nxt = mk(st); ad(e_cur, e_nxt, ProfileAcc::B_MLA_ATTN); e_cur = e_nxt; }
            mla_idx++;
        }

        // o_proj [7168, 2048] + fused 1-kernel comm_v5 AllReduce + interruptible L2 weight prefetch
        const bool use_direct_o = (opt_dec_direct_stage && rdma_enabled);
        if (use_direct_o) {
            launch_mxfp8_gemv_direct_stage(attn_fp8, attn_sc, L.w_o, L.s_o, KIMI_HIDDEN, 2048u,
                                           KIMI_HIDDEN, &comm_mem, COMM_V5_SLOT_ATTN_AR, d_state, max_m, st, weights_v7_repacked);
        } else {
            Fp8Seg oseg = {L.w_o, L.s_o, proj_out, KIMI_HIDDEN};
            launch_mxfp8_gemv_multi(attn_fp8, attn_sc, &oseg, 1u, 2048u, d_state, max_m, nullptr, st, weights_v7_repacked);
        }
        { cudaEvent_t e_nxt = mk(st); ad(e_cur, e_nxt, ProfileAcc::B_O_PROJ); e_cur = e_nxt; }
        if (rdma_enabled) {
            const void* pf_next = L.is_dense_ffn
                ? static_cast<const void*>(L.w_dense_gate)
                : static_cast<const void*>(L.w_down_proj);
            const uint32_t pf_raw_b = L.is_dense_ffn
                ? (5632u * KIMI_HIDDEN)
                : ((L.down_count ? L.down_count : KIMI_ROUTED_HIDDEN) * KIMI_HIDDEN);
            const uint32_t pf_b = (pf_next && pf_cap > 0u) ? std::min<uint32_t>(pf_cap, pf_raw_b) : 0u;
            const __nv_bfloat16* o_ar_in = use_direct_o ? nullptr : proj_out;
            if (opt_ar_res) {
                kimi_comm_v5_ar_bf16_fused_add_residual(&comm_mem, o_ar_in, prefix_ptr, max_m * KIMI_HIDDEN,
                                                        KIMI_HIDDEN, d_state ? &d_state->active_rows : nullptr,
                                                        COMM_V5_SLOT_ATTN_AR, pf_b ? pf_next : nullptr, pf_b, st);
            } else {
                kimi_comm_v5_ar_bf16_fused(&comm_mem, o_ar_in, ar_out, max_m * KIMI_HIDDEN,
                                           COMM_V5_SLOT_ATTN_AR, pf_b ? pf_next : nullptr, pf_b, st);
            }
        }
        { cudaEvent_t e_nxt = mk(st); ad(e_cur, e_nxt, ProfileAcc::B_COMM_ATTN); e_cur = e_nxt; }
        if (!rdma_enabled || !opt_ar_res) {
            launch_add_residual_bf16(prefix_ptr, rdma_enabled ? ar_out : proj_out, nullptr,
                                     KIMI_HIDDEN, d_state, max_m, st);
        }
        { cudaEvent_t e_nxt = mk(st); ad(e_cur, e_nxt, ProfileAcc::B_OTHER); e_cur = e_nxt; }

        // --- Sub-layer B: Block AttnRes + post_attention_layernorm ---
        AttnResPtrs ap_mlp{};
        ap_mlp.num_cands = bank_cnt + 1u;
        for (uint32_t b = 0; b < ap_mlp.num_cands; b++) ap_mlp.cands[b] = attn_bank[b];
        launch_attn_res_norm(ap_mlp, L.mlp_res_norm, L.mlp_res_proj, L.post_attn_ln,
                             norm_bf16, norm_fp8, norm_sc, d_state, max_m, st);
        { cudaEvent_t e_nxt = mk(st); ad(e_cur, e_nxt, ProfileAcc::B_ATTN_RES); e_cur = e_nxt; }

        if (L.is_dense_ffn) {
            Fp8Seg ffn_segs[2] = {
                {L.w_dense_gate, L.s_dense_gate, dense_gate, 5632u},
                {L.w_dense_up,   L.s_dense_up,   dense_up,   5632u},
            };
            launch_mxfp8_gemv_multi(norm_fp8, norm_sc, ffn_segs, 2u, KIMI_HIDDEN, d_state, max_m, nullptr, st, weights_v7_repacked);
            launch_situ_quant(dense_gate, dense_up, dense_fp8, dense_sc, 5632u, d_state, max_m, st);
            Fp8Seg dn_seg = {L.w_dense_down, L.s_dense_down, proj_out, KIMI_HIDDEN};
            launch_mxfp8_gemv_multi(dense_fp8, dense_sc, &dn_seg, 1u, 5632u, d_state, max_m, nullptr, st, weights_v7_repacked);
            { cudaEvent_t e_nxt = mk(st); ad(e_cur, e_nxt, ProfileAcc::B_DENSE_FFN); e_cur = e_nxt; }
            if (rdma_enabled) {
                if (opt_ar_res) {
                    kimi_comm_v5_ar_bf16_fused_add_residual(&comm_mem, proj_out, prefix_ptr, max_m * KIMI_HIDDEN,
                                                            KIMI_HIDDEN, d_state ? &d_state->active_rows : nullptr,
                                                            COMM_V5_SLOT_MOE_SHARED_AR,
                                                            pf_next_attn_b ? pf_next_attn : nullptr, pf_next_attn_b, st);
                } else {
                    kimi_comm_v5_ar_bf16_fused(&comm_mem, proj_out, ar_out, max_m * KIMI_HIDDEN,
                                               COMM_V5_SLOT_MOE_SHARED_AR,
                                               pf_next_attn_b ? pf_next_attn : nullptr, pf_next_attn_b, st);
                }
            }
            { cudaEvent_t e_nxt = mk(st); ad(e_cur, e_nxt, ProfileAcc::B_COMM_MS); e_cur = e_nxt; }
            if (!rdma_enabled || !opt_ar_res) {
                launch_add_residual_bf16(prefix_ptr, rdma_enabled ? ar_out : proj_out, nullptr,
                                         KIMI_HIDDEN, d_state, max_m, st);
            }
            { cudaEvent_t e_nxt = mk(st); ad(e_cur, e_nxt, ProfileAcc::B_OTHER); e_cur = e_nxt; }
        } else {
            // v8: Run router + down_proj + c_dr BEFORE forking shared_k2 so c_dr runs with ZERO SM contention!
            // (MoE takes 33.3 ms vs sh_side 7.2 ms -> shared_k2 stays 100% hidden inside MoE!)
            if (tp6_sharded_moe_dense) {
                const uint32_t dp_top_k  = (dr_desc.top_k == 0u) ? COMM_V5_ROUTER_TOP_K : dr_desc.top_k;
                const uint32_t dp_row_b  = ((L.down_count * 2u + 7u) & ~7u) + dp_top_k * uint32_t(sizeof(CommV5RouterCand));
                const bool use_direct_dp = (opt_dec_direct_stage && rdma_enabled &&
                                            L.down_count > 0u && ((dp_row_b & 1u) == 0u));
                if (opt_rtr_overlap) {
                    cudaEventRecord(ev_split, st);
                    cudaStreamWaitEvent(stream_side, ev_split, 0);
                    launch_router_bf16_local_topk16(norm_bf16, L.w_router, L.router_bias,
                                                    L.router_offset, L.router_count,
                                                    router_local_cands, router_scr, d_state, max_m, stream_side);
                    cudaEventRecord(ev_join, stream_side);
                    if (use_direct_dp) {
                        launch_mxfp8_gemv_direct_stage(norm_fp8, norm_sc, L.w_down_proj, L.s_down_proj,
                                                       L.down_count, KIMI_HIDDEN, dp_row_b >> 1u,
                                                       &comm_mem, COMM_V5_SLOT_DOWN_ROUTER_AG, d_state, max_m, st, weights_v7_repacked);
                    } else {
                        Fp8Seg dp_seg = {L.w_down_proj, L.s_down_proj, down_lat_local, L.down_count};
                        launch_mxfp8_gemv_multi(norm_fp8, norm_sc, &dp_seg, 1u, KIMI_HIDDEN, d_state, max_m, nullptr, st, weights_v7_repacked);
                    }
                    cudaStreamWaitEvent(st, ev_join, 0);
                } else {
                    launch_router_bf16_local_topk16(norm_bf16, L.w_router, L.router_bias,
                                                    L.router_offset, L.router_count,
                                                    router_local_cands, router_scr, d_state, max_m, st);
                    if (use_direct_dp) {
                        launch_mxfp8_gemv_direct_stage(norm_fp8, norm_sc, L.w_down_proj, L.s_down_proj,
                                                       L.down_count, KIMI_HIDDEN, dp_row_b >> 1u,
                                                       &comm_mem, COMM_V5_SLOT_DOWN_ROUTER_AG, d_state, max_m, st, weights_v7_repacked);
                    } else {
                        Fp8Seg dp_seg = {L.w_down_proj, L.s_down_proj, down_lat_local, L.down_count};
                        launch_mxfp8_gemv_multi(norm_fp8, norm_sc, &dp_seg, 1u, KIMI_HIDDEN, d_state, max_m, nullptr, st, weights_v7_repacked);
                    }
                }
                { cudaEvent_t e_nxt = mk(st); ad(e_cur, e_nxt, ProfileAcc::B_RTR_DOWN); e_cur = e_nxt; }
                const uint32_t pf_sh_b = (L.shared_gate_k2 && pf_cap > 0u)
                    ? std::min<uint32_t>(pf_cap, KIMI_SH_K2_PREFETCH_BYTES) : 0u;
                kimi_comm_v5_down_router_ag_fused_pf(
                    &comm_mem, &dr_desc, use_direct_dp ? nullptr : down_lat_local,
                    reinterpret_cast<const CommV5RouterCand*>(router_local_cands),
                    down_lat, nullptr, nullptr, topk_gates, topk_ids,
                    max_m, COMM_V5_SLOT_DOWN_ROUTER_AG,
                    pf_sh_b ? static_cast<const void*>(L.shared_gate_k2) : nullptr, pf_sh_b, st);
                { cudaEvent_t e_nxt = mk(st); ad(e_cur, e_nxt, ProfileAcc::B_COMM_DR); e_cur = e_nxt; }
            } else {
                launch_router_bf16_topk16(norm_bf16, L.w_router, L.router_bias,
                                          topk_ids, topk_gates, router_scr, d_state, max_m, st);
                Fp8Seg dp_seg = {L.w_down_proj, L.s_down_proj, down_lat, KIMI_ROUTED_HIDDEN};
                launch_mxfp8_gemv_multi(norm_fp8, norm_sc, &dp_seg, 1u, KIMI_HIDDEN, d_state, max_m, nullptr, st, weights_v7_repacked);
                { cudaEvent_t e_nxt = mk(st); ad(e_cur, e_nxt, ProfileAcc::B_RTR_DOWN); e_cur = e_nxt; }
            }

            // Lever A2: when enabled, overlap shared_k2 + shared_col_reduce_f32 (AUX slot) on stream_side
            // while MoE + routed-only c_ms + routed_norm + up_proj run on main stream; join right before c_up.
            const bool use_sh_ov = (opt_sh_ov && tp6_sharded_moe_dense && rdma_enabled &&
                                    opt_decode_split_shared >= 0 && L.shared_gate_k2 != nullptr &&
                                    uint64_t(max_m) * KIMI_HIDDEN * 4ull <= COMM_V5_DECODE_SLOT_BYTES);
            const bool use_ar_routed_fuse = (use_sh_ov && opt_ar_routed_fuse &&
                                             L.moe_tp6_buf.ptr != nullptr && moe_partials != nullptr &&
                                             max_m >= 1u && max_m <= 8u);

            // Fork Shared k2 AFTER c_dr so it overlaps 100% inside MoE (33.3 ms >> 7.2 ms) with ZERO c_dr preemption!
            cudaEventRecord(ev_split, st);
            cudaStreamWaitEvent(stream_side, ev_split, 0);
            cudaEvent_t es0 = mk(stream_side);
            if (L.shared_gate_k2) {
                launch_shared_k2_mlp(norm_bf16, L.shared_gate_k2, L.shared_up_k2, L.shared_down_k2,
                                     L.shared_scales, shared_bt, shared_out, d_state, max_m,
                                     stream_side, shared_part);
                if (use_sh_ov) {
                    kimi_comm_v5_shared_col_reduce_f32(
                        &comm_mem, shared_out, ms_pack_in_f32, max_m, COMM_V5_SLOT_AUX, stream_side);
                }
            }
            cudaEvent_t es1 = mk(stream_side);
            ad(es0, es1, ProfileAcc::B_OTHER, true);
            cudaEventRecord(ev_join, stream_side);

            launch_moe_group_dispatch(topk_ids, topk_gates, moe_groups, d_num_groups, d_state, max_m, st);

            if (L.moe_tp6_buf.ptr) {
                launch_moe_tp6_k1p5_fc1_fused(
                    down_lat, static_cast<const uint8_t*>(L.moe_tp6_buf.ptr),
                    moe_groups, d_num_groups, max_groups, down_btab, st);
                launch_moe_tp6_k1p5_down_quadob(
                    down_btab, static_cast<const uint8_t*>(L.moe_tp6_buf.ptr),
                    moe_groups, d_num_groups, max_groups, moe_accum, st,
                    moe_partials, d_state, max_m, topk_ids, use_ar_routed_fuse);
            } else {
                cudaMemsetAsync(moe_accum, 0, uint64_t(max_m) * KIMI_ROUTED_HIDDEN * 4ull, st);
            }
            { cudaEvent_t e_nxt = mk(st); ad(e_cur, e_nxt, ProfileAcc::B_MOE); e_cur = e_nxt; }

            const void* pf_up    = static_cast<const void*>(L.w_up_proj);
            const uint32_t pf_up_raw_b = (L.up_count ? L.up_count : KIMI_HIDDEN) * KIMI_ROUTED_HIDDEN;
            const uint32_t pf_up_b     = (pf_up && pf_cap > 0u) ? std::min<uint32_t>(pf_cap, pf_up_raw_b) : 0u;

            if (use_sh_ov) {
                if (use_ar_routed_fuse) {
                    // Fused topk16 partial reduce + 3584-col FP32 AllReduce + routed RMSNorm + MXFP8 quant!
                    kimi_comm_v5_ar_f32_routed_norm_quant_fused(
                        &comm_mem, moe_partials, topk_ids, L.routed_norm, routed_fp8, routed_sc,
                        max_m, d_state ? &d_state->active_rows : nullptr,
                        COMM_V5_SLOT_MOE_SHARED_AR, pf_up_b ? pf_up : nullptr, pf_up_b, st);
                    { cudaEvent_t e_nxt = mk(st); ad(e_cur, e_nxt, ProfileAcc::B_COMM_MS); e_cur = e_nxt; }
                } else {
                    // Routed-only 3584-col FP32 AllReduce (3x smaller payload, no pack_moe_shared_f32!)
                    kimi_comm_v5_ar_f32_plain_fused(
                        &comm_mem, moe_accum, ms_pack_ar_f32, max_m * KIMI_ROUTED_HIDDEN,
                        COMM_V5_SLOT_MOE_SHARED_AR, pf_up_b ? pf_up : nullptr, pf_up_b, st);
                    { cudaEvent_t e_nxt = mk(st); ad(e_cur, e_nxt, ProfileAcc::B_COMM_MS); e_cur = e_nxt; }
                    launch_routed_norm_quant(ms_pack_ar_f32, L.routed_norm, routed_fp8, routed_sc, d_state, max_m, st);
                }
                Fp8Seg up_seg = {L.w_up_proj, L.s_up_proj, up_local, L.up_count};
                launch_mxfp8_gemv_multi(routed_fp8, routed_sc, &up_seg, 1u, KIMI_ROUTED_HIDDEN, d_state, max_m, nullptr, st, weights_v7_repacked);
                { cudaEvent_t e_nxt = mk(st); ad(e_cur, e_nxt, ProfileAcc::B_UP_PROJ); e_cur = e_nxt; }
                // Join shared_col_reduce_f32 right before c_up (owner_fuse_mode=2 via split_shared=4)
                cudaStreamWaitEvent(st, ev_join, 0);
                launch_comm_v5_up_allgather_add_residual_f32_pf(
                    comm_mem, up_local, L.up_count, ms_pack_in_f32, prefix_ptr, d_state, max_m,
                    COMM_V5_SLOT_UP_AG, st, 4, pf_next_attn_b ? pf_next_attn : nullptr, pf_next_attn_b);
                { cudaEvent_t e_nxt = mk(st); ad(e_cur, e_nxt, ProfileAcc::B_COMM_UP); e_cur = e_nxt; }
            } else {
                // Pure-FP32 combined [moe(3584) || shared(7168)] fused 1-kernel AllReduce!
                cudaStreamWaitEvent(st, ev_join, 0);
                launch_pack_moe_shared_f32(moe_accum, L.shared_gate_k2 ? shared_out : nullptr,
                                           ms_pack_in_f32, d_state, max_m, st);
                { cudaEvent_t e_nxt = mk(st); ad(e_cur, e_nxt, ProfileAcc::B_OTHER); e_cur = e_nxt; }
                const float* ms_full = ms_pack_in_f32;
                if (rdma_enabled) {
                    if (tp6_sharded_moe_dense && opt_decode_split_shared != 0) {
                        kimi_comm_v5_ar_f32_owner_fused(&comm_mem, ms_pack_in_f32, ms_pack_ar_f32,
                                                        max_m * KIMI_MOE_SHARED_COLS, COMM_V5_SLOT_MOE_SHARED_AR,
                                                        pf_up_b ? pf_up : nullptr, pf_up_b, st);
                    } else {
                        kimi_comm_v5_ar_f32_fused(&comm_mem, ms_pack_in_f32, ms_pack_ar_f32,
                                                  max_m * KIMI_MOE_SHARED_COLS, COMM_V5_SLOT_MOE_SHARED_AR,
                                                  pf_up_b ? pf_up : nullptr, pf_up_b, st);
                    }
                    ms_full = ms_pack_ar_f32;
                }
                { cudaEvent_t e_nxt = mk(st); ad(e_cur, e_nxt, ProfileAcc::B_COMM_MS); e_cur = e_nxt; }
                launch_routed_norm_quant_packed_f32(ms_full, L.routed_norm, routed_fp8, routed_sc, d_state, max_m, st);

                if (tp6_sharded_moe_dense) {
                    Fp8Seg up_seg = {L.w_up_proj, L.s_up_proj, up_local, L.up_count};
                    launch_mxfp8_gemv_multi(routed_fp8, routed_sc, &up_seg, 1u, KIMI_ROUTED_HIDDEN, d_state, max_m, nullptr, st, weights_v7_repacked);
                    { cudaEvent_t e_nxt = mk(st); ad(e_cur, e_nxt, ProfileAcc::B_UP_PROJ); e_cur = e_nxt; }
                    launch_comm_v5_up_allgather_add_residual_f32_pf(
                        comm_mem, up_local, L.up_count, ms_full, prefix_ptr, d_state, max_m,
                        COMM_V5_SLOT_UP_AG, st, opt_decode_split_shared,
                        pf_next_attn_b ? pf_next_attn : nullptr, pf_next_attn_b);
                    { cudaEvent_t e_nxt = mk(st); ad(e_cur, e_nxt, ProfileAcc::B_COMM_UP); e_cur = e_nxt; }
                } else {
                    Fp8Seg up_seg = {L.w_up_proj, L.s_up_proj, proj_out, KIMI_HIDDEN};
                    launch_mxfp8_gemv_multi(routed_fp8, routed_sc, &up_seg, 1u, KIMI_ROUTED_HIDDEN, d_state, max_m, nullptr, st, weights_v7_repacked);
                    { cudaEvent_t e_nxt = mk(st); ad(e_cur, e_nxt, ProfileAcc::B_UP_PROJ); e_cur = e_nxt; }
                    launch_add_routed_shared_residual_f32(prefix_ptr, proj_out, ms_full, d_state, max_m, st);
                    { cudaEvent_t e_nxt = mk(st); ad(e_cur, e_nxt, ProfileAcc::B_OTHER); e_cur = e_nxt; }
                }
            }
        }

        // Capture DSpark target taps at 1-based layers {76, 80, 84, 88, 92}
        if (has_dspark_loaded()) {
            uint32_t layer_1b = l + 1u;
            for (uint32_t ti = 0; ti < 5u; ti++) {
                if (layer_1b == dspark_tap_layer(ti)) {
                    if (opt_tap_ov) {
                        // Incremental side-stream overlap of DSpark tap w_fc slices across target layers
                        // {76, 80, 84, 88, 92} (design inspired by kindlingai/tessera PR #2367 by mmastrac).
                        dspark_tree_quant_single_tap_state(
                            prefix_ptr, dspark_fc_tap_q, dspark_fc_tap_s, d_state, max_m, st);
                        cudaEventRecord(ev_tap_split, st);
                        cudaStreamWaitEvent(stream_side, ev_tap_split, 0);
                        dspark_tree_fc_kslice_state(
                            dspark_fc_tap_q, dspark_fc_tap_s, w_fc_sl, s_fc_sl,
                            dspark_fc_acc_f32,
                            fc_sharded ? dspark_fc_local_bf16 : dspark_ctx_all_bf16,
                            d_state, max_m, fc_cnt, ti, stream_side);
                    } else {
                        cudaMemcpyAsync(dspark_taps + uint64_t(ti) * 16ull * KIMI_HIDDEN,
                                        prefix_ptr, uint64_t(max_m) * KIMI_HIDDEN * 2ull,
                                        cudaMemcpyDeviceToDevice, st);
                    }
                }
            }
            { cudaEvent_t e_nxt = mk(st); ad(e_cur, e_nxt, ProfileAcc::B_OTHER); e_cur = e_nxt; }
        }
    }

    // --- Final Output AttnRes + Final Norm + Sharded lm_head + Argmax AllGather ---
    if (with_head && w_lm_head && final_norm) {
        if (opt_tap_ov && fc_sharded) {
            // Overlap fc_allgather (COMM_V5_SLOT_AUX) on stream_side with final_norm + lm_head + argmax
            // (design inspired by kindlingai/tessera PR #2367 by mmastrac).
            cudaEventRecord(ev_tap_split, st);
            cudaStreamWaitEvent(stream_side, ev_tap_split, 0);
            launch_comm_v5_up_allgather_add_residual_f32(
                comm_mem, dspark_fc_local_bf16, fc_cnt, nullptr, dspark_ctx_all_bf16,
                d_state, max_m, COMM_V5_SLOT_AUX, stream_side, 3);
        }
        if (opt_tap_ov) {
            cudaEventRecord(ev_tap_join, stream_side);
        }
        AttnResPtrs ap_out{};
        ap_out.num_cands = bank_cnt + 1u;
        for (uint32_t b = 0; b < ap_out.num_cands; b++) ap_out.cands[b] = attn_bank[b];
        launch_attn_res_norm(ap_out, out_res_norm, out_res_proj, final_norm,
                             norm_bf16, norm_fp8, norm_sc, d_state, max_m, st);
        Fp8Seg lm_seg = {w_lm_head, s_lm_head, logits_local, vocab_count};
        launch_mxfp8_gemv_multi(norm_fp8, norm_sc, &lm_seg, 1u, KIMI_HIDDEN, d_state, max_m, nullptr, st);
        if (with_greedy_argmax) {
            launch_vocab_local_argmax(logits_local, vocab_offset, vocab_count,
                                      argmax_val, argmax_id, d_state, max_m, st);
            if (rdma_enabled) {
                launch_comm_v5_argmax_allgather(comm_mem, argmax_val, argmax_id,
                                                d_state, max_m, d_out_tokens, COMM_V5_SLOT_ARGMAX_AG, st);
            } else {
                cudaMemcpyAsync(d_out_tokens, argmax_id, uint64_t(max_m) * sizeof(uint32_t),
                                cudaMemcpyDeviceToDevice, st);
            }
        }
        if (opt_tap_ov) {
            // Mandatory fork-join closure before cudaStreamEndCapture
            cudaStreamWaitEvent(st, ev_tap_join, 0);
        }
        { cudaEvent_t e_nxt = mk(st); ad(e_cur, e_nxt, ProfileAcc::B_LM_HEAD); e_cur = e_nxt; }
    }
}

KimiFastStatus KimiEngine::apply_gumbel_sampling_if_needed(const uint64_t* abs_positions, uint32_t M, cudaStream_t st) {
    if (sampling_temp <= 0.0f || M == 0u || M > KIMI_MAX_DECODE_M || !w_lm_head || !final_norm) {
        return KIMI_FAST_OK;
    }
    if (!wait_h2d_pinned()) return KIMI_FAST_ERR_CUDA;
    for (uint32_t i = 0; i < M; i++) h_pinned_abs_pos[i] = abs_positions[i];
    if (cudaMemcpyAsync(d_abs_pos, h_pinned_abs_pos, uint64_t(M) * sizeof(uint64_t),
                        cudaMemcpyHostToDevice, st) != cudaSuccess) {
        return KIMI_FAST_ERR_CUDA;
    }
    if (!mark_h2d_pinned(st)) return KIMI_FAST_ERR_CUDA;
    KimiLmHeadCertStatus st_g = kimi_lmhead_sharded_gumbel_argmax_f64(
        reinterpret_cast<const uint16_t*>(logits_local), M, vocab_count, vocab_offset,
        sampling_temp, sampling_seed, d_abs_pos, d_gumbel_pairs_f64, st);
    if (st_g != KIMI_LMHEAD_CERT_OK) return KIMI_FAST_ERR_CUDA;
    if (rdma_enabled) {
        launch_comm_v5_argmax_f64_allgather(comm_mem, d_gumbel_pairs_f64, nullptr, M,
                                            d_out_tokens, COMM_V5_SLOT_ARGMAX_AG, st);
    } else {
        extract_gumbel_f64_ids_kernel<<<1, 16, 0, st>>>(d_gumbel_pairs_f64, d_out_tokens, M);
    }
    return KIMI_FAST_OK;
}

KimiFastStatus KimiEngine::enqueue_extract_logprobs(
    const uint32_t* row_indices, uint32_t count, uint32_t top_k, cudaStream_t st)
{
    if (count == 0u || top_k == 0u || !w_lm_head || !final_norm) return KIMI_FAST_OK;
    if (count > KIMI_MAX_DECODE_M) return KIMI_FAST_ERR_INVALID_ARG;
    uint32_t k_eff = std::min<uint32_t>(top_k, KIMI_MAX_TOP_LOGPROBS);

    const uint32_t* d_rows_ptr = nullptr;
    if (row_indices) {
        if (!wait_h2d_pinned()) return KIMI_FAST_ERR_CUDA;
        for (uint32_t i = 0u; i < count; i++) h_pinned_lp_row_idx[i] = row_indices[i];
        if (cudaMemcpyAsync(d_lp_row_idx, h_pinned_lp_row_idx, uint64_t(count) * sizeof(uint32_t),
                            cudaMemcpyHostToDevice, st) != cudaSuccess ||
            !mark_h2d_pinned(st)) {
            return KIMI_FAST_ERR_CUDA;
        }
        d_rows_ptr = d_lp_row_idx;
    }

    launch_vocab_local_logprobs(
        logits_local, vocab_offset, vocab_count,
        d_rows_ptr, d_out_tokens, count, k_eff, d_lp_local_shards, st);

    const uint32_t merge_ranks = rdma_enabled ? comm_mem.ranks : 1u;
    if (rdma_enabled) {
        launch_comm_v5_logprobs_allgather(
            comm_mem, d_lp_local_shards,
            (cfg.rank == 0u) ? static_cast<void*>(d_lp_all_shards) : nullptr,
            count, COMM_V5_SLOT_AUX, st);
    }
    if (cfg.rank == 0u) {
        const KimiLogprobShard* src = rdma_enabled ? d_lp_all_shards : d_lp_local_shards;
        if (cudaMemcpyAsync(h_pinned_lp_shards, src,
                            uint64_t(merge_ranks) * uint64_t(count) * sizeof(KimiLogprobShard),
                            cudaMemcpyDeviceToHost, st) != cudaSuccess) {
            return KIMI_FAST_ERR_CUDA;
        }
    }
    return (cudaGetLastError() == cudaSuccess) ? KIMI_FAST_OK : KIMI_FAST_ERR_CUDA;
}

KimiFastStatus KimiEngine::finalize_logprobs_host(
    uint32_t count, const uint32_t* row_top_ks, const uint32_t* chosen_tokens,
    std::vector<KimiTokenLogprob>* out_vec) const
{
    if (!out_vec || cfg.rank != 0u) return KIMI_FAST_OK;
    out_vec->clear();
    if (count == 0u) return KIMI_FAST_OK;
    out_vec->reserve(count);

    const uint32_t merge_ranks = rdma_enabled ? comm_mem.ranks : 1u;
    struct Cand {
        uint32_t id;
        float    logit;
    };
    Cand cands[KIMI_TP_RANKS * KIMI_MAX_TOP_LOGPROBS];

    for (uint32_t i = 0u; i < count; i++) {
        uint64_t total_inf = 0ull;
        double g_max = -INFINITY;
        uint32_t chosen_owners = 0u;
        uint32_t chosen_valid_state = 0u;
        float chosen_logit_val = -INFINITY;

        for (uint32_t rk = 0u; rk < merge_ranks; rk++) {
            const KimiLogprobShard& sh = h_pinned_lp_shards[size_t(rk) * count + i];
            total_inf += uint64_t(sh.inf_count);
            if (sh.shard_sum > 0.0 && std::isfinite(sh.local_max) && double(sh.local_max) > g_max) {
                g_max = double(sh.local_max);
            }
            if (sh.chosen_valid != 0u) {
                chosen_owners++;
                chosen_valid_state = sh.chosen_valid;
                chosen_logit_val   = sh.chosen_logit;
            }
        }
        if (chosen_owners != 1u || chosen_valid_state != 1u) {
            out_vec->clear();
            return KIMI_FAST_ERR_FORMAT;
        }

        uint32_t nc = 0u;
        for (uint32_t rk = 0u; rk < merge_ranks; rk++) {
            const KimiLogprobShard& sh = h_pinned_lp_shards[size_t(rk) * count + i];
            const uint32_t sk = std::min<uint32_t>(sh.top_k, KIMI_MAX_TOP_LOGPROBS);
            for (uint32_t j = 0u; j < sk; j++) {
                const uint32_t tid = sh.top_ids[j];
                const float    lv  = sh.top_logits[j];
                if (tid < KIMI_VOCAB && !std::isnan(lv) && !(std::isinf(lv) && lv > 0.0f && total_inf == 0ull)) {
                    cands[nc++] = {tid, lv};
                }
            }
        }
        std::sort(cands, cands + nc, [](const Cand& a, const Cand& b) {
            if (a.logit != b.logit) return a.logit > b.logit;
            return a.id < b.id;
        });

        auto clamp_lp = [](double val) -> float {
            float f = static_cast<float>(val);
            if (f >= 0.0f || f == 0.0f) return 0.0f;
            return f;
        };

        float chosen_lp = -INFINITY;
        double log_sum = 0.0;
        double inf_share_lp = 0.0;
        if (total_inf > 0ull) {
            inf_share_lp = (total_inf == 1ull) ? 0.0 : -std::log(double(total_inf));
            chosen_lp = (std::isinf(chosen_logit_val) && chosen_logit_val > 0.0f)
                ? clamp_lp(inf_share_lp)
                : -INFINITY;
        } else {
            double g_sum_exp = 0.0;
            if (std::isfinite(g_max)) {
                for (uint32_t rk = 0u; rk < merge_ranks; rk++) {
                    const KimiLogprobShard& sh = h_pinned_lp_shards[size_t(rk) * count + i];
                    if (sh.shard_sum > 0.0 && std::isfinite(sh.local_max)) {
                        g_sum_exp += sh.shard_sum * std::exp(double(sh.local_max) - g_max);
                    }
                }
            }
            if (!std::isfinite(g_max) || !std::isfinite(g_sum_exp) || !(g_sum_exp > 0.0)) {
                out_vec->clear();
                return KIMI_FAST_ERR_FORMAT;
            }
            log_sum = std::log(g_sum_exp);
            if (std::isfinite(chosen_logit_val)) {
                chosen_lp = clamp_lp((double(chosen_logit_val) - g_max) - log_sum);
            } else {
                chosen_lp = -INFINITY;
            }
        }

        KimiTokenLogprob rec{};
        rec.token_id = chosen_tokens[i];
        rec.logprob  = chosen_lp;
        const uint32_t req_k = std::min<uint32_t>(row_top_ks[i], KIMI_MAX_TOP_LOGPROBS);
        rec.top_k    = std::min<uint32_t>(req_k, nc);
        for (uint32_t j = 0u; j < rec.top_k; j++) {
            rec.top_token_ids[j] = cands[j].id;
            if (total_inf > 0ull) {
                rec.top_logprobs[j] = (std::isinf(cands[j].logit) && cands[j].logit > 0.0f)
                    ? clamp_lp(inf_share_lp)
                    : -INFINITY;
            } else if (std::isfinite(cands[j].logit)) {
                rec.top_logprobs[j] = clamp_lp((double(cands[j].logit) - g_max) - log_sum);
            } else {
                rec.top_logprobs[j] = -INFINITY;
            }
        }
        out_vec->push_back(rec);
    }
    return KIMI_FAST_OK;
}

KimiFastStatus KimiEngine::finalize_logprobs_synced(
    uint32_t count, const uint32_t* row_top_ks, const uint32_t* chosen_tokens,
    std::vector<KimiTokenLogprob>* out_vec)
{
    int32_t rc = KIMI_FAST_OK;
    if (cfg.rank == 0u) {
        rc = int32_t(finalize_logprobs_host(count, row_top_ks, chosen_tokens, out_vec));
    }
    if (has_ctrl) {
        rc = sync_ctrl_status(rc);
    }
    return static_cast<KimiFastStatus>(rc);
}

KimiFastStatus KimiEngine::run_profiled_pass(uint32_t active_m, bool inplace_kda, bool tree_mla, bool with_greedy_argmax) {
    uint32_t max_m = inplace_kda ? 1u : ((active_m <= 4u) ? 4u : ((active_m <= 6u) ? 6u : ((active_m <= 8u) ? 8u : 16u)));
    uint32_t max_groups = max_m * KIMI_TOP_K;
    ProfileAcc prof{};
    prof.pool.reserve(2048);
    prof.spans.reserve(1600);
    prof.side_spans.reserve(128);
    record_pass(stream_main, max_m, max_groups, inplace_kda, tree_mla, true, &prof, with_greedy_argmax);
    cudaError_t serr = cudaStreamSynchronize(stream_main);
    if (serr != cudaSuccess) {
        for (auto e : prof.pool) cudaEventDestroy(e);
        return KIMI_FAST_ERR_CUDA;
    }
    prof.report_and_free(cfg.rank, max_m, active_m);
    return KIMI_FAST_OK;
}

bool KimiEngine::capture_one(cudaGraph_t& g, cudaGraphExec_t& ge, uint32_t max_m, uint32_t max_groups,
                             bool inplace_kda, bool tree_mla, bool with_head, bool with_greedy_argmax) {
    if (cudaStreamBeginCapture(stream_main, cudaStreamCaptureModeRelaxed) != cudaSuccess) return false;
    record_pass(stream_main, max_m, max_groups, inplace_kda, tree_mla, with_head, nullptr, with_greedy_argmax);
    if (cudaStreamEndCapture(stream_main, &g) != cudaSuccess) {
        if (g) { cudaGraphDestroy(g); g = nullptr; }
        return false;
    }
    bool ok = (cudaGraphInstantiate(&ge, g, 0) == cudaSuccess);
    cudaGraphDestroy(g);
    g = nullptr;
    if (!ok && ge) { cudaGraphExecDestroy(ge); ge = nullptr; }
    return ok;
}

bool KimiEngine::capture_graphs() {
    if (graphs_captured) return true;
    if (!capture_one(graph_m1, graph_m1_exec, 1u, 16u, true, false, true, true)) return false;
    if (!opt_lazy_tree_graphs) {
        if (!capture_one(graph_m4,  graph_m4_exec,  4u,  64u,  false, true, true, true)) return false;
        if (!capture_one(graph_m6,  graph_m6_exec,  6u,  96u,  false, true, true, true)) return false;
        if (!capture_one(graph_m8,  graph_m8_exec,  8u,  128u, false, true, true, true)) return false;
        if (!capture_one(graph_m12, graph_m12_exec, 16u, 256u, false, true, true, true)) return false;
    }
    if (!opt_skip_pf_graph) {
        if (!capture_one(graph_prefill, graph_prefill_exec, 8u, 128u, false, true, false, false)) return false;
    }
    graphs_captured = true;
    return true;
}

bool KimiEngine::ensure_prefill_graph_synced() {
    if (graph_prefill_exec) return true;
    bool ok = capture_one(graph_prefill, graph_prefill_exec, 8u, 128u, false, true, false, false);
    if (has_ctrl) {
        int32_t rc = sync_ctrl_status(ok ? KIMI_BATCH_OK : KIMI_BATCH_ERR_CUDA);
        if (rc != KIMI_BATCH_OK) {
            if (graph_prefill_exec) { cudaGraphExecDestroy(graph_prefill_exec); graph_prefill_exec = nullptr; }
            if (graph_prefill) { cudaGraphDestroy(graph_prefill); graph_prefill = nullptr; }
            return false;
        }
        return true;
    }
    if (!ok) {
        if (graph_prefill_exec) { cudaGraphExecDestroy(graph_prefill_exec); graph_prefill_exec = nullptr; }
        if (graph_prefill) { cudaGraphDestroy(graph_prefill); graph_prefill = nullptr; }
    }
    return ok;
}

bool KimiEngine::ensure_gumbel_graphs() {
    if (gumbel_graphs_captured) return true;
    if (!opt_lazy_tree_graphs) {
        bool ok = capture_one(graph_m1_noarg,  graph_m1_noarg_exec,  1u,  16u,  true,  false, true, false) &&
                  capture_one(graph_m4_noarg,  graph_m4_noarg_exec,  4u,  64u,  false, true,  true, false) &&
                  capture_one(graph_m6_noarg,  graph_m6_noarg_exec,  6u,  96u,  false, true,  true, false) &&
                  capture_one(graph_m8_noarg,  graph_m8_noarg_exec,  8u,  128u, false, true,  true, false) &&
                  capture_one(graph_m12_noarg, graph_m12_noarg_exec, 16u, 256u, false, true,  true, false);
        if (!ok) {
            auto drop = [](cudaGraph_t& gg, cudaGraphExec_t& ge) {
                if (ge) { cudaGraphExecDestroy(ge); ge = nullptr; }
                if (gg) { cudaGraphDestroy(gg); gg = nullptr; }
            };
            drop(graph_m1_noarg, graph_m1_noarg_exec);
            drop(graph_m4_noarg, graph_m4_noarg_exec);
            drop(graph_m6_noarg, graph_m6_noarg_exec);
            drop(graph_m8_noarg, graph_m8_noarg_exec);
            drop(graph_m12_noarg, graph_m12_noarg_exec);
            return false;
        }
    }
    gumbel_graphs_captured = true;
    return true;
}

bool KimiEngine::ensure_gumbel_graphs_synced() {
    if (gumbel_graphs_captured) return true;
    bool ok = ensure_gumbel_graphs();
    if (!opt_lazy_tree_graphs && has_ctrl) {
        int32_t rc = sync_ctrl_status(ok ? KIMI_BATCH_OK : KIMI_BATCH_ERR_CUDA);
        if (rc != KIMI_BATCH_OK) {
            auto drop = [](cudaGraph_t& gg, cudaGraphExec_t& ge) {
                if (ge) { cudaGraphExecDestroy(ge); ge = nullptr; }
                if (gg) { cudaGraphDestroy(gg); gg = nullptr; }
            };
            drop(graph_m1_noarg, graph_m1_noarg_exec);
            drop(graph_m4_noarg, graph_m4_noarg_exec);
            drop(graph_m6_noarg, graph_m6_noarg_exec);
            drop(graph_m8_noarg, graph_m8_noarg_exec);
            drop(graph_m12_noarg, graph_m12_noarg_exec);
            gumbel_graphs_captured = false;
            return false;
        }
    }
    return ok;
}

bool KimiEngine::ensure_static_graph_synced(uint32_t active_rows, bool inplace_m1, bool is_gumbel, cudaGraphExec_t* out_ge) {
    if (!out_ge) return false;
    *out_ge = nullptr;
    cudaGraph_t* g_ptr = nullptr;
    cudaGraphExec_t* ge_ptr = nullptr;
    uint32_t max_m = 1u, max_groups = 16u;
    bool inplace = false, tree_mla = false, with_greedy = !is_gumbel;
    if (is_gumbel) {
        if (inplace_m1) {
            g_ptr = &graph_m1_noarg; ge_ptr = &graph_m1_noarg_exec;
            max_m = 1u; max_groups = 16u; inplace = true; tree_mla = false;
        } else if (active_rows <= 4u) {
            g_ptr = &graph_m4_noarg; ge_ptr = &graph_m4_noarg_exec;
            max_m = 4u; max_groups = 64u; inplace = false; tree_mla = true;
        } else if (active_rows <= 6u) {
            g_ptr = &graph_m6_noarg; ge_ptr = &graph_m6_noarg_exec;
            max_m = 6u; max_groups = 96u; inplace = false; tree_mla = true;
        } else if (active_rows <= 8u) {
            g_ptr = &graph_m8_noarg; ge_ptr = &graph_m8_noarg_exec;
            max_m = 8u; max_groups = 128u; inplace = false; tree_mla = true;
        } else {
            g_ptr = &graph_m12_noarg; ge_ptr = &graph_m12_noarg_exec;
            max_m = 16u; max_groups = 256u; inplace = false; tree_mla = true;
        }
    } else {
        if (inplace_m1) {
            g_ptr = &graph_m1; ge_ptr = &graph_m1_exec;
            max_m = 1u; max_groups = 16u; inplace = true; tree_mla = false;
        } else if (active_rows <= 4u) {
            g_ptr = &graph_m4; ge_ptr = &graph_m4_exec;
            max_m = 4u; max_groups = 64u; inplace = false; tree_mla = true;
        } else if (active_rows <= 6u) {
            g_ptr = &graph_m6; ge_ptr = &graph_m6_exec;
            max_m = 6u; max_groups = 96u; inplace = false; tree_mla = true;
        } else if (active_rows <= 8u) {
            g_ptr = &graph_m8; ge_ptr = &graph_m8_exec;
            max_m = 8u; max_groups = 128u; inplace = false; tree_mla = true;
        } else {
            g_ptr = &graph_m12; ge_ptr = &graph_m12_exec;
            max_m = 16u; max_groups = 256u; inplace = false; tree_mla = true;
        }
    }
    if (*ge_ptr != nullptr) {
        *out_ge = *ge_ptr;
        return true;
    }
    bool ok = capture_one(*g_ptr, *ge_ptr, max_m, max_groups, inplace, tree_mla, true, with_greedy);
    if (has_ctrl) {
        int32_t rc = sync_ctrl_status(ok ? KIMI_BATCH_OK : KIMI_BATCH_ERR_CUDA);
        if (rc != KIMI_BATCH_OK) {
            if (*ge_ptr) { cudaGraphExecDestroy(*ge_ptr); *ge_ptr = nullptr; }
            if (*g_ptr)  { cudaGraphDestroy(*g_ptr); *g_ptr = nullptr; }
            return false;
        }
        *out_ge = *ge_ptr;
        return (*out_ge != nullptr);
    }
    if (!ok) {
        if (*ge_ptr) { cudaGraphExecDestroy(*ge_ptr); *ge_ptr = nullptr; }
        if (*g_ptr)  { cudaGraphDestroy(*g_ptr); *g_ptr = nullptr; }
        return false;
    }
    *out_ge = *ge_ptr;
    return (*out_ge != nullptr);
}

// Dynamic eager forward pass for kv_len + M > 2048 using exact ctx_v6 causal Top-2048 DSA
// + 4.17x certified lossless page pruning + Tree-Causal Paged MLA!
KimiFastStatus KimiEngine::run_dynamic_ctx_v6_pass(const KimiStepState& eff_state, bool with_head) {
    cudaStream_t st = stream_main;
    const uint32_t M = eff_state.active_rows;
    const uint32_t max_groups = std::min<uint32_t>(256u, M * KIMI_TOP_K);

    // Compute tree node depths [0..M-1] into pinned host buffer (event-gated: zero overwrite race!)
    if (!wait_h2d_pinned()) return KIMI_FAST_ERR_CUDA;
    for (uint32_t i = 0; i < M; i++) {
        int32_t p = eff_state.tree_parent[i];
        h_pinned_depths[i] = (p >= 0 && uint32_t(p) < i) ? (h_pinned_depths[p] + 1u) : 0u;
    }
    if (cudaMemcpyAsync(d_node_depths, h_pinned_depths, M * sizeof(uint32_t),
                        cudaMemcpyHostToDevice, st) != cudaSuccess) {
        return KIMI_FAST_ERR_CUDA;
    }
    if (!mark_h2d_pinned(st)) return KIMI_FAST_ERR_CUDA;

    // Flush any dirty certified page bounds from earlier <= 2048 in-place steps!
    for (size_t i = 0; i < ctx_pools.size(); i++) {
        if (dsa_bounds_dirty[i]) {
            KimiFastStatus rc = ctx_v6_dsa_rebuild_bounds(&ctx_pools[i], ctx_pools[i].committed_kv_len, st);
            if (rc != KIMI_FAST_OK) return rc;
            dsa_bounds_dirty[i] = false;
        }
    }

    if (embed_buf.ptr) {
        launch_embed_gather(static_cast<const __nv_bfloat16*>(embed_buf.ptr),
                            attn_bank[0], d_state, nullptr, M, st);
    }

    const uint32_t pf_cap          = decode_l2_prefetch_cap_bytes();
    const bool opt_sh_ov           = decode_sh_overlap_enabled();
    const bool opt_ar_res          = decode_ar_bf16_residual_enabled();
    const bool opt_ar_routed_fuse  = decode_ar_routed_fuse_enabled();
    const bool opt_dec_direct_stage = decode_direct_stage_enabled();
    const bool opt_kda_fb_bf16_fuse = decode_kda_fb_bf16_fuse_enabled();
    const bool opt_tap_ov          = dspark_tap_overlap_active_for_pass(with_head);
    const bool fc_sharded  = (opt_tap_ov && opt_dspark_shard_fc && rdma_enabled &&
                              cfg.world_size == 6u && comm_mem.loopback_mode == 0u);
    const uint32_t fc_off  = fc_sharded ? ((cfg.rank < 2u) ? (cfg.rank * 1216u) : (2432u + (cfg.rank - 2u) * 1184u)) : 0u;
    const uint32_t fc_cnt  = fc_sharded ? ((cfg.rank < 2u) ? 1216u : 1184u) : KIMI_HIDDEN;
    const uint8_t* w_fc_sl = opt_tap_ov ? (dspark.w_fc + uint64_t(fc_off) * DSPARK_TAP_CONCAT) : nullptr;
    const uint8_t* s_fc_sl = opt_tap_ov ? (dspark.s_fc + uint64_t(fc_off) * (DSPARK_TAP_CONCAT >> 5u)) : nullptr;

    uint32_t kda_idx = 0, mla_idx = 0, bank_cnt = 0;
    for (uint32_t l = 0; l < num_layers; l++) {
        const LoadedLayer& L = layers[l];
        const bool writes = ((l % KIMI_ATTN_RES_BLOCK) == 0u);
        const void* pf_next_attn   = nullptr;
        uint32_t    pf_next_attn_b = 0u;
        if (pf_cap > 0u) {
            if (l + 1u < num_layers) {
                const LoadedLayer& NL = layers[l + 1u];
                if (NL.is_mla && NL.w_qa) {
                    pf_next_attn   = static_cast<const void*>(NL.w_qa);
                    pf_next_attn_b = std::min<uint32_t>(pf_cap, 1536u * KIMI_HIDDEN);
                } else if (!NL.is_mla && NL.w_qkvg) {
                    pf_next_attn   = static_cast<const void*>(NL.w_qkvg);
                    pf_next_attn_b = std::min<uint32_t>(pf_cap, 8192u * KIMI_HIDDEN);
                }
            } else if (with_head && w_lm_head && vocab_count > 0u) {
                pf_next_attn   = static_cast<const void*>(w_lm_head);
                pf_next_attn_b = static_cast<uint32_t>(
                    std::min<uint64_t>(pf_cap, uint64_t(vocab_count) * KIMI_HIDDEN));
            }
        }

        AttnResPtrs ap_attn{};
        ap_attn.num_cands = bank_cnt + 1u;
        for (uint32_t b = 0; b < ap_attn.num_cands; b++) ap_attn.cands[b] = attn_bank[b];
        launch_attn_res_norm(ap_attn, L.attn_res_norm, L.attn_res_proj, L.input_ln,
                             norm_bf16, norm_fp8, norm_sc, d_state, M, st);
        if (writes && bank_cnt < KIMI_MAX_BANK) {
            bank_cnt++;
            cudaMemsetAsync(attn_bank[bank_cnt], 0, uint64_t(M) * KIMI_HIDDEN * 2ull, st);
        }
        __nv_bfloat16* prefix_ptr = attn_bank[bank_cnt];

        if (!L.is_mla) {
            Fp8Seg segs[6] = {
                {L.w_qkvg,                         L.s_qkvg,                         qkvg_out,                2048u},
                {L.w_qkvg + 2048ull * 7168ull,     L.s_qkvg + 2048ull * 224ull,      qkvg_out + 16u * 2048u,  2048u},
                {L.w_qkvg + 4096ull * 7168ull,     L.s_qkvg + 4096ull * 224ull,      qkvg_out + 32u * 2048u,  2048u},
                {L.w_qkvg + 6144ull * 7168ull,     L.s_qkvg + 6144ull * 224ull,      qkvg_out + 48u * 2048u,  2048u},
                {L.w_fa,                           L.s_fa,                           fa_out,                  128u},
                {L.w_b,                            L.s_b,                            b_out,                   16u},
            };
            launch_mxfp8_gemv_multi(norm_fp8, norm_sc, segs, 6u, KIMI_HIDDEN, d_state, M, nullptr, st, weights_v7_repacked);
            if (opt_kda_fb_bf16_fuse) {
                launch_mxfp8_gemv_bf16_in_k128(fa_out, L.w_fb, L.s_fb, fb_out, 2048u, d_state, M, st, weights_v7_repacked);
            } else {
                launch_act_quant_bf16_to_mxfp8(fa_out, fa_fp8, fa_sc, M, 128u, d_state, st);
                Fp8Seg fb_seg = {L.w_fb, L.s_fb, fb_out, 2048u};
                launch_mxfp8_gemv_multi(fa_fp8, fa_sc, &fb_seg, 1u, 128u, d_state, M, nullptr, st, weights_v7_repacked);
            }

            __nv_bfloat16* ch = conv_hist[kda_idx];
            launch_kda_tree_log_decode(
                qkvg_out, qkvg_out + 16u * 2048u, qkvg_out + 32u * 2048u, qkvg_out + 48u * 2048u,
                fb_out, b_out, L.conv_q, L.conv_k, L.conv_v, L.dt_bias, L.a_log, L.o_norm,
                ch, ch + 3u * 2048u, ch + 6u * 2048u,
                kda_states[kda_idx], kda_tree_logs[kda_idx], conv_tree_hist[kda_idx], kda_y_f32,
                attn_out, attn_fp8, attn_sc, d_state, M, st);
            kda_idx++;
        } else {
            auto& pool = ctx_pools[mla_idx];
            Fp8Seg mla_in[5] = {
                {L.w_qa,     L.s_qa,     mla_qa_out,  1536u},
                {L.w_kva,    L.s_kva,    mla_kva_out, 576u},
                {L.w_g,      L.s_g,      qkvg_out,    2048u},
                {L.w_idx_wk, L.s_idx_wk, dsa_k_out,   128u},
                {L.w_idx_w,  L.s_idx_w,  dsa_w_out,   32u},
            };
            launch_mxfp8_gemv_multi(norm_fp8, norm_sc, mla_in, 4u, KIMI_HIDDEN, d_state, M, nullptr, st, weights_v7_repacked);
            if (L.w_idx_w) {
                launch_mxfp8_gemv_multi(norm_fp8, norm_sc, &mla_in[4], 1u, KIMI_HIDDEN, d_state, M, nullptr, st, weights_v7_repacked);
            }
            launch_rms_norm_quant(mla_qa_out, L.q_norm, nullptr, mla_qr_fp8, mla_qr_sc, 1536u, d_state, M, st);
            Fp8Seg q_segs[2] = {
                {L.w_qb,     L.s_qb,     mla_qb_out, 3072u},
                {L.w_idx_wq, L.s_idx_wq, dsa_q_out,  4096u},
            };
            launch_mxfp8_gemv_multi(mla_qr_fp8, mla_qr_sc, q_segs, L.w_idx_wq ? 2u : 1u, 1536u, d_state, M, nullptr, st, weights_v7_repacked);
            launch_mla_absorb_q(mla_qb_out, L.kv_b_bf16, mla_q_nope, mla_q_rope, d_state, M, st, L.wuk_stride_rows);

            // Stage speculative MLA KV + DSA keys into ctx_v6 pool!
            KimiFastStatus rc = ctx_v6_mla_stage_kv(&pool, mla_kva_out, L.kv_norm, M, st);
            if (rc != KIMI_FAST_OK) return rc;
            if (L.w_idx_wk && L.idx_knorm_w && L.idx_knorm_b) {
                rc = ctx_v6_dsa_stage_keys(&pool, dsa_k_out, L.idx_knorm_w, L.idx_knorm_b, M, st);
                if (rc != KIMI_FAST_OK) return rc;
            }
            // Exact causal Top-2048 DSA with certified lossless page pruning!
            const uint32_t* d_amask = &d_state->ancestor_mask[0];
            rc = ctx_v6_dsa_select_topk(
                &pool, &dsa_scratch, dsa_q_out, dsa_w_out, nullptr,
                d_amask, d_node_depths, M, KIMI_IDX_KEEP, 1u, 1u,
                dsa_topk_slots, dsa_topk_pos, dsa_topk_scores, dsa_topk_counts, nullptr, st);
            if (rc != KIMI_FAST_OK) return rc;
            rc = ctx_v6_tree_mla_attend(
                &pool, &mla_scratch, mla_q_nope, mla_q_rope, d_amask,
                dsa_topk_slots, dsa_topk_counts, KIMI_IDX_KEEP, M, mla_out_lat, st);
            if (rc != KIMI_FAST_OK) return rc;

            if (L.wuv_packed) {
                launch_mla_unabsorb_v_coalesced_state(
                    mla_out_lat, L.wuv_packed, qkvg_out, attn_out, attn_fp8, attn_sc, d_state, M, st);
            } else {
                launch_mla_unabsorb_v_gate_quant(mla_out_lat, L.kv_b_bf16, qkvg_out,
                                                 attn_out, attn_fp8, attn_sc, d_state, M, st);
            }
            mla_idx++;
        }

        const bool use_direct_o = (opt_dec_direct_stage && rdma_enabled);
        if (use_direct_o) {
            launch_mxfp8_gemv_direct_stage(attn_fp8, attn_sc, L.w_o, L.s_o, KIMI_HIDDEN, 2048u,
                                           KIMI_HIDDEN, &comm_mem, COMM_V5_SLOT_ATTN_AR, d_state, M, st, weights_v7_repacked);
        } else {
            Fp8Seg oseg = {L.w_o, L.s_o, proj_out, KIMI_HIDDEN};
            launch_mxfp8_gemv_multi(attn_fp8, attn_sc, &oseg, 1u, 2048u, d_state, M, nullptr, st, weights_v7_repacked);
        }
        if (rdma_enabled) {
            const void* pf_next = L.is_dense_ffn
                ? static_cast<const void*>(L.w_dense_gate)
                : static_cast<const void*>(L.w_down_proj);
            const uint32_t pf_raw_b = L.is_dense_ffn
                ? (5632u * KIMI_HIDDEN)
                : ((L.down_count ? L.down_count : KIMI_ROUTED_HIDDEN) * KIMI_HIDDEN);
            const uint32_t pf_b = (pf_next && pf_cap > 0u) ? std::min<uint32_t>(pf_cap, pf_raw_b) : 0u;
            const __nv_bfloat16* o_ar_in = use_direct_o ? nullptr : proj_out;
            if (opt_ar_res) {
                kimi_comm_v5_ar_bf16_fused_add_residual(&comm_mem, o_ar_in, prefix_ptr, M * KIMI_HIDDEN,
                                                        KIMI_HIDDEN, d_state ? &d_state->active_rows : nullptr,
                                                        COMM_V5_SLOT_ATTN_AR, pf_b ? pf_next : nullptr, pf_b, st);
            } else {
                kimi_comm_v5_ar_bf16_fused(&comm_mem, o_ar_in, ar_out, M * KIMI_HIDDEN,
                                           COMM_V5_SLOT_ATTN_AR, pf_b ? pf_next : nullptr, pf_b, st);
            }
        }
        if (!rdma_enabled || !opt_ar_res) {
            launch_add_residual_bf16(prefix_ptr, rdma_enabled ? ar_out : proj_out, nullptr,
                                     KIMI_HIDDEN, d_state, M, st);
        }

        AttnResPtrs ap_mlp{};
        ap_mlp.num_cands = bank_cnt + 1u;
        for (uint32_t b = 0; b < ap_mlp.num_cands; b++) ap_mlp.cands[b] = attn_bank[b];
        launch_attn_res_norm(ap_mlp, L.mlp_res_norm, L.mlp_res_proj, L.post_attn_ln,
                             norm_bf16, norm_fp8, norm_sc, d_state, M, st);

        if (L.is_dense_ffn) {
            Fp8Seg ffn_segs[2] = {
                {L.w_dense_gate, L.s_dense_gate, dense_gate, 5632u},
                {L.w_dense_up,   L.s_dense_up,   dense_up,   5632u},
            };
            launch_mxfp8_gemv_multi(norm_fp8, norm_sc, ffn_segs, 2u, KIMI_HIDDEN, d_state, M, nullptr, st, weights_v7_repacked);
            launch_situ_quant(dense_gate, dense_up, dense_fp8, dense_sc, 5632u, d_state, M, st);
            Fp8Seg dn_seg = {L.w_dense_down, L.s_dense_down, proj_out, KIMI_HIDDEN};
            launch_mxfp8_gemv_multi(dense_fp8, dense_sc, &dn_seg, 1u, 5632u, d_state, M, nullptr, st, weights_v7_repacked);
            if (rdma_enabled) {
                if (opt_ar_res) {
                    kimi_comm_v5_ar_bf16_fused_add_residual(&comm_mem, proj_out, prefix_ptr, M * KIMI_HIDDEN,
                                                            KIMI_HIDDEN, d_state ? &d_state->active_rows : nullptr,
                                                            COMM_V5_SLOT_MOE_SHARED_AR,
                                                            pf_next_attn_b ? pf_next_attn : nullptr, pf_next_attn_b, st);
                } else {
                    kimi_comm_v5_ar_bf16_fused(&comm_mem, proj_out, ar_out, M * KIMI_HIDDEN,
                                               COMM_V5_SLOT_MOE_SHARED_AR,
                                               pf_next_attn_b ? pf_next_attn : nullptr, pf_next_attn_b, st);
                }
            }
            if (!rdma_enabled || !opt_ar_res) {
                launch_add_residual_bf16(prefix_ptr, rdma_enabled ? ar_out : proj_out, nullptr,
                                         KIMI_HIDDEN, d_state, M, st);
            }
        } else {
            // v8: Run router + down_proj + c_dr BEFORE forking shared_k2 (zero SM preemption on c_dr!)
            if (tp6_sharded_moe_dense) {
                const uint32_t dp_top_k  = (dr_desc.top_k == 0u) ? COMM_V5_ROUTER_TOP_K : dr_desc.top_k;
                const uint32_t dp_row_b  = ((L.down_count * 2u + 7u) & ~7u) + dp_top_k * uint32_t(sizeof(CommV5RouterCand));
                const bool use_direct_dp = (opt_dec_direct_stage && rdma_enabled &&
                                            L.down_count > 0u && ((dp_row_b & 1u) == 0u));
                launch_router_bf16_local_topk16(norm_bf16, L.w_router, L.router_bias,
                                                L.router_offset, L.router_count,
                                                router_local_cands, router_scr, d_state, M, st);
                if (use_direct_dp) {
                    launch_mxfp8_gemv_direct_stage(norm_fp8, norm_sc, L.w_down_proj, L.s_down_proj,
                                                   L.down_count, KIMI_HIDDEN, dp_row_b >> 1u,
                                                   &comm_mem, COMM_V5_SLOT_DOWN_ROUTER_AG, d_state, M, st, weights_v7_repacked);
                } else {
                    Fp8Seg dp_seg = {L.w_down_proj, L.s_down_proj, down_lat_local, L.down_count};
                    launch_mxfp8_gemv_multi(norm_fp8, norm_sc, &dp_seg, 1u, KIMI_HIDDEN, d_state, M, nullptr, st, weights_v7_repacked);
                }
                const uint32_t pf_sh_b = (L.shared_gate_k2 && pf_cap > 0u)
                    ? std::min<uint32_t>(pf_cap, KIMI_SH_K2_PREFETCH_BYTES) : 0u;
                kimi_comm_v5_down_router_ag_fused_pf(
                    &comm_mem, &dr_desc, use_direct_dp ? nullptr : down_lat_local,
                    reinterpret_cast<const CommV5RouterCand*>(router_local_cands),
                    down_lat, nullptr, nullptr, topk_gates, topk_ids,
                    M, COMM_V5_SLOT_DOWN_ROUTER_AG,
                    pf_sh_b ? static_cast<const void*>(L.shared_gate_k2) : nullptr, pf_sh_b, st);
            } else {
                launch_router_bf16_topk16(norm_bf16, L.w_router, L.router_bias,
                                          topk_ids, topk_gates, router_scr, d_state, M, st);
                Fp8Seg dp_seg = {L.w_down_proj, L.s_down_proj, down_lat, KIMI_ROUTED_HIDDEN};
                launch_mxfp8_gemv_multi(norm_fp8, norm_sc, &dp_seg, 1u, KIMI_HIDDEN, d_state, M, nullptr, st, weights_v7_repacked);
            }

            const bool use_sh_ov = (opt_sh_ov && tp6_sharded_moe_dense && rdma_enabled &&
                                    opt_decode_split_shared >= 0 && L.shared_gate_k2 != nullptr &&
                                    uint64_t(M) * KIMI_HIDDEN * 4ull <= COMM_V5_DECODE_SLOT_BYTES);
            const bool use_ar_routed_fuse = (use_sh_ov && opt_ar_routed_fuse &&
                                             L.moe_tp6_buf.ptr != nullptr && moe_partials != nullptr &&
                                             M >= 1u && M <= 8u);

            cudaEventRecord(ev_split, st);
            cudaStreamWaitEvent(stream_side, ev_split, 0);
            if (L.shared_gate_k2) {
                launch_shared_k2_mlp(norm_bf16, L.shared_gate_k2, L.shared_up_k2, L.shared_down_k2,
                                     L.shared_scales, shared_bt, shared_out, d_state, M,
                                     stream_side, shared_part);
                if (use_sh_ov) {
                    kimi_comm_v5_shared_col_reduce_f32(
                        &comm_mem, shared_out, ms_pack_in_f32, M, COMM_V5_SLOT_AUX, stream_side);
                }
            }
            cudaEventRecord(ev_join, stream_side);

            launch_moe_group_dispatch(topk_ids, topk_gates, moe_groups, d_num_groups, d_state, M, st);
            if (L.moe_tp6_buf.ptr) {
                launch_moe_tp6_k1p5_fc1_fused(down_lat, static_cast<const uint8_t*>(L.moe_tp6_buf.ptr),
                                              moe_groups, d_num_groups, max_groups, down_btab, st);
                launch_moe_tp6_k1p5_down_quadob(down_btab, static_cast<const uint8_t*>(L.moe_tp6_buf.ptr),
                                                moe_groups, d_num_groups, max_groups, moe_accum, st,
                                                moe_partials, d_state, M, topk_ids, use_ar_routed_fuse);
            } else {
                cudaMemsetAsync(moe_accum, 0, uint64_t(M) * KIMI_ROUTED_HIDDEN * 4ull, st);
            }

            const void* pf_up    = static_cast<const void*>(L.w_up_proj);
            const uint32_t pf_up_raw_b = (L.up_count ? L.up_count : KIMI_HIDDEN) * KIMI_ROUTED_HIDDEN;
            const uint32_t pf_up_b     = (pf_up && pf_cap > 0u) ? std::min<uint32_t>(pf_cap, pf_up_raw_b) : 0u;

            if (use_sh_ov) {
                if (use_ar_routed_fuse) {
                    kimi_comm_v5_ar_f32_routed_norm_quant_fused(
                        &comm_mem, moe_partials, topk_ids, L.routed_norm, routed_fp8, routed_sc,
                        M, d_state ? &d_state->active_rows : nullptr,
                        COMM_V5_SLOT_MOE_SHARED_AR, pf_up_b ? pf_up : nullptr, pf_up_b, st);
                } else {
                    kimi_comm_v5_ar_f32_plain_fused(
                        &comm_mem, moe_accum, ms_pack_ar_f32, M * KIMI_ROUTED_HIDDEN,
                        COMM_V5_SLOT_MOE_SHARED_AR, pf_up_b ? pf_up : nullptr, pf_up_b, st);
                    launch_routed_norm_quant(ms_pack_ar_f32, L.routed_norm, routed_fp8, routed_sc, d_state, M, st);
                }
                Fp8Seg up_seg = {L.w_up_proj, L.s_up_proj, up_local, L.up_count};
                launch_mxfp8_gemv_multi(routed_fp8, routed_sc, &up_seg, 1u, KIMI_ROUTED_HIDDEN, d_state, M, nullptr, st, weights_v7_repacked);
                cudaStreamWaitEvent(st, ev_join, 0);
                launch_comm_v5_up_allgather_add_residual_f32_pf(
                    comm_mem, up_local, L.up_count, ms_pack_in_f32, prefix_ptr, d_state, M,
                    COMM_V5_SLOT_UP_AG, st, 4, pf_next_attn_b ? pf_next_attn : nullptr, pf_next_attn_b);
            } else {
                cudaStreamWaitEvent(st, ev_join, 0);
                launch_pack_moe_shared_f32(moe_accum, L.shared_gate_k2 ? shared_out : nullptr,
                                           ms_pack_in_f32, d_state, M, st);
                const float* ms_full = ms_pack_in_f32;
                if (rdma_enabled) {
                    if (tp6_sharded_moe_dense && opt_decode_split_shared != 0) {
                        kimi_comm_v5_ar_f32_owner_fused(&comm_mem, ms_pack_in_f32, ms_pack_ar_f32,
                                                        M * KIMI_MOE_SHARED_COLS, COMM_V5_SLOT_MOE_SHARED_AR,
                                                        pf_up_b ? pf_up : nullptr, pf_up_b, st);
                    } else {
                        kimi_comm_v5_ar_f32_fused(&comm_mem, ms_pack_in_f32, ms_pack_ar_f32,
                                                  M * KIMI_MOE_SHARED_COLS, COMM_V5_SLOT_MOE_SHARED_AR,
                                                  pf_up_b ? pf_up : nullptr, pf_up_b, st);
                    }
                    ms_full = ms_pack_ar_f32;
                }
                launch_routed_norm_quant_packed_f32(ms_full, L.routed_norm, routed_fp8, routed_sc, d_state, M, st);

                if (tp6_sharded_moe_dense) {
                    Fp8Seg up_seg = {L.w_up_proj, L.s_up_proj, up_local, L.up_count};
                    launch_mxfp8_gemv_multi(routed_fp8, routed_sc, &up_seg, 1u, KIMI_ROUTED_HIDDEN, d_state, M, nullptr, st, weights_v7_repacked);
                    launch_comm_v5_up_allgather_add_residual_f32_pf(
                        comm_mem, up_local, L.up_count, ms_full, prefix_ptr, d_state, M,
                        COMM_V5_SLOT_UP_AG, st, opt_decode_split_shared,
                        pf_next_attn_b ? pf_next_attn : nullptr, pf_next_attn_b);
                } else {
                    Fp8Seg up_seg = {L.w_up_proj, L.s_up_proj, proj_out, KIMI_HIDDEN};
                    launch_mxfp8_gemv_multi(routed_fp8, routed_sc, &up_seg, 1u, KIMI_ROUTED_HIDDEN, d_state, M, nullptr, st, weights_v7_repacked);
                    launch_add_routed_shared_residual_f32(prefix_ptr, proj_out, ms_full, d_state, M, st);
                }
            }
        }

        if (has_dspark_loaded()) {
            uint32_t layer_1b = l + 1u;
            for (uint32_t ti = 0; ti < 5u; ti++) {
                if (layer_1b == dspark_tap_layer(ti)) {
                    if (opt_tap_ov) {
                        // Incremental side-stream overlap of DSpark tap w_fc slices across target layers
                        // {76, 80, 84, 88, 92} (design inspired by kindlingai/tessera PR #2367 by mmastrac).
                        dspark_tree_quant_single_tap_state(
                            prefix_ptr, dspark_fc_tap_q, dspark_fc_tap_s, d_state, M, st);
                        cudaEventRecord(ev_tap_split, st);
                        cudaStreamWaitEvent(stream_side, ev_tap_split, 0);
                        dspark_tree_fc_kslice_state(
                            dspark_fc_tap_q, dspark_fc_tap_s, w_fc_sl, s_fc_sl,
                            dspark_fc_acc_f32,
                            fc_sharded ? dspark_fc_local_bf16 : dspark_ctx_all_bf16,
                            d_state, M, fc_cnt, ti, stream_side);
                    } else {
                        cudaMemcpyAsync(dspark_taps + uint64_t(ti) * 16ull * KIMI_HIDDEN,
                                        prefix_ptr, uint64_t(M) * KIMI_HIDDEN * 2ull,
                                        cudaMemcpyDeviceToDevice, st);
                    }
                }
            }
        }
    }

    if (with_head && w_lm_head && final_norm) {
        if (opt_tap_ov && fc_sharded) {
            // Overlap fc_allgather (COMM_V5_SLOT_AUX) on stream_side with final_norm + lm_head + argmax
            // (design inspired by kindlingai/tessera PR #2367 by mmastrac).
            cudaEventRecord(ev_tap_split, st);
            cudaStreamWaitEvent(stream_side, ev_tap_split, 0);
            launch_comm_v5_up_allgather_add_residual_f32(
                comm_mem, dspark_fc_local_bf16, fc_cnt, nullptr, dspark_ctx_all_bf16,
                d_state, M, COMM_V5_SLOT_AUX, stream_side, 3);
        }
        if (opt_tap_ov) {
            cudaEventRecord(ev_tap_join, stream_side);
        }
        AttnResPtrs ap_out{};
        ap_out.num_cands = bank_cnt + 1u;
        for (uint32_t b = 0; b < ap_out.num_cands; b++) ap_out.cands[b] = attn_bank[b];
        launch_attn_res_norm(ap_out, out_res_norm, out_res_proj, final_norm,
                             norm_bf16, norm_fp8, norm_sc, d_state, M, st);
        Fp8Seg lm_seg = {w_lm_head, s_lm_head, logits_local, vocab_count};
        launch_mxfp8_gemv_multi(norm_fp8, norm_sc, &lm_seg, 1u, KIMI_HIDDEN, d_state, M, nullptr, st);
        if (sampling_temp <= 0.0f) {
            launch_vocab_local_argmax(logits_local, vocab_offset, vocab_count,
                                      argmax_val, argmax_id, d_state, M, st);
            if (rdma_enabled) {
                launch_comm_v5_argmax_allgather(comm_mem, argmax_val, argmax_id,
                                                d_state, M, d_out_tokens, COMM_V5_SLOT_ARGMAX_AG, st);
            } else {
                cudaMemcpyAsync(d_out_tokens, argmax_id, uint64_t(M) * sizeof(uint32_t),
                                cudaMemcpyDeviceToDevice, st);
            }
        }
        if (opt_tap_ov) {
            cudaStreamWaitEvent(st, ev_tap_join, 0);
        }
    }
    return KIMI_FAST_OK;
}


}  // namespace kimi
