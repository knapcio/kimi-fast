// engine_decode.cu — Decode forward pass, CUDA graph capture, Gumbel/logprobs & dynamic ctx_v6 pass
#include "engine_state.h"
#include "t18_rides.h"
#if KIMI_T18_RIDES
#include "kimi_turbo_w6a8.cuh"
#endif
#if KIMI_S18_SHARED
static_assert(KIMI_C1_SHORT_UNFUSED);
static_assert(8ull * KIMI_HIDDEN * sizeof(float) <= COMM_V5_DECODE_SLOT_BYTES);
#endif
#include "short_routed.cuh"
#include "slab18.h"
#include "tl18.h"
#if KIMI_L2_PF_WIDE
#include "decode_l2_weights.cuh"
#endif
#include "../comm/comm_decode_v5.cuh"
#include "kimi_z2b_mxfp8_cuda.h"
extern "C" void kimi_ast_ar_bf16_fused_add_residual(
    const CommV5DevMem* mem,
    const comm_v5_bf16_t* local_in,
    comm_v5_bf16_t* residual_inout,
    uint32_t num_elems,
    uint32_t row_stride,
    const uint32_t* d_active_rows,
    uint32_t slot,
    const void* l2_prefetch_ptr,
    uint32_t l2_prefetch_bytes,
    cudaStream_t stream);
namespace kimi {
void ast_rides_block(const AttnResPtrs& ap,
    const __nv_bfloat16* rn, const __nv_bfloat16* rp, const __nv_bfloat16* on,
    __nv_bfloat16* x, uint8_t* xq, uint8_t* xs, const KimiStepState* state,
    uint32_t m, cudaStream_t st, Fp8Seg dp, const __nv_bfloat16* wr,
    const float* bias, uint32_t offset,uint32_t count,RouterCand* top,float* scratch);
}



#include "ast_jet_scope.h"
#if KIMI_AST_GLINT
#include "ast_glint.cuh"
#endif

#if KIMI_L2_PF_WIDE && KIMI_L2_PF_WIDE_CHECK
#include "decode_l2_check.cuh"
#endif

namespace kimi {

#if KIMI_L18_FINCH && KIMI_L2_PF_WIDE && KIMI_L2_PF_WIDE_CHECK
// Attention inputs already have a separate stock check. Compare the other
// two eligible projection shapes before their outputs enter a collective.
void KimiEngine::check_long_output(const uint8_t* x, const uint8_t* scales, const Fp8Seg& seg,
                                   uint32_t k, uint32_t rows, cudaStream_t st) {
    if (!ast_jet_tag().long_c1) return;
    if (!rows || rows>8 || !seg.N || seg.N>decode_l2::max_projection_cols || !l2_ref || !l2_counts) {
        latch_launch_error(cudaErrorInvalidValue);
        return;
    }
    AstJetScope stock;
    Fp8Seg ref=seg;
    ref.out=l2_ref;
    if (!launch_mxfp8_gemv_multi(x,scales,&ref,1u,k,d_state,rows,nullptr,st,weights_v7_repacked)) {
        latch_launch_error(cudaErrorLaunchFailure);
        return;
    }
    const uint32_t bytes=seg.N*sizeof(__nv_bfloat16);
    compare_projection<<<dim3((bytes+255u)/256u,rows),256,0,st>>>(
        reinterpret_cast<const uint8_t*>(seg.out),reinterpret_cast<const uint8_t*>(ref.out),bytes,d_state,l2_counts);
    latch_launch_error(cudaPeekAtLastError());
}
#endif

// Forward declaration for extended c_up launcher with L2 weight prefetch (defined in kimi_comm_v5_ext.cu)
void launch_comm_v5_up_allgather_add_residual_f32_pf(
    const CommV5DevMem& mem, const __nv_bfloat16* local_up_bf16, uint32_t up_count,
    const float* ms_full_f32, __nv_bfloat16* dst_prefix, const KimiStepState* d_state,
    uint32_t explicit_m, uint32_t slot, cudaStream_t stream, int split_shared,
    const void* prefetch_ptr, uint32_t prefetch_bytes);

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


#if KIMI_L2_PF_WIDE
bool KimiEngine::init_attn_windows(decode_l2::Plan* device) {
    decode_l2::Plan plans[l2_layouts][KIMI_NUM_LAYERS]{};
    for (uint32_t layout = 0; layout < l2_layouts; ++layout) {
        for (uint32_t l = 0; l < num_layers; ++l) {
            auto& plan = plans[layout][l];
            const bool sharded = layout >= base_layouts;
            plan = decode_l2::attention_plan(layers[l], cfg.rank, sharded, weights_v7_repacked,
                                             DECODE_L2_PREFETCH_BYTES);
            if (layout != 0u) plan.configure_short();
            attn_windows[layout][l] = plan.windows(device + layout * KIMI_NUM_LAYERS + l);
        }
    }
    return cudaMemcpyAsync(device, plans, sizeof(plans), cudaMemcpyHostToDevice, stream_main) == cudaSuccess &&
           cudaStreamSynchronize(stream_main) == cudaSuccess;
}
#endif

void KimiEngine::next_attn_prefetch(uint32_t l, bool with_head, uint32_t pf_cap,
                                    const void*& p, uint32_t& bytes) const {
    p = nullptr;
    bytes = 0u;
    if (pf_cap == 0u) return;
    if (l + 1u < num_layers) {
        const LoadedLayer& NL = layers[l + 1u];
        if (NL.is_mla && NL.w_qa) {
            p     = static_cast<const void*>(NL.w_qa);
            bytes = std::min<uint32_t>(pf_cap, 1536u * KIMI_HIDDEN);
        } else if (!NL.is_mla && NL.w_qkvg) {
            p     = static_cast<const void*>(NL.w_qkvg);
            bytes = std::min<uint32_t>(pf_cap, 8192u * KIMI_HIDDEN);
        }
    } else if (with_head && w_lm_head && vocab_count > 0u) {
        p     = static_cast<const void*>(w_lm_head);
        bytes = static_cast<uint32_t>(std::min<uint64_t>(pf_cap, uint64_t(vocab_count) * KIMI_HIDDEN));
    }
    turbo_l2_prefetch_target(p, bytes);
}

void KimiEngine::post_attn_prefetch(const LoadedLayer& L, uint32_t pf_cap, const void*& p, uint32_t& bytes) const {
    p = L.is_dense_ffn ? static_cast<const void*>(L.w_dense_gate) : static_cast<const void*>(L.w_down_proj);
    const uint32_t raw = L.is_dense_ffn ? (5632u * KIMI_HIDDEN)
                                        : ((L.down_count ? L.down_count : KIMI_ROUTED_HIDDEN) * KIMI_HIDDEN);
    bytes = (p && pf_cap > 0u) ? std::min<uint32_t>(pf_cap, raw) : 0u;
    turbo_l2_prefetch_target(p, bytes);
}

#if KIMI_C1_SHORT_UNFUSED_CHECK
bool KimiEngine::short_check_report(bool release, bool launched) {
    struct {
        unsigned long long counts[COMM_V5_MAX_RANKS][2];
        uint8_t ok, compared;
    } vote;
    std::memset(&vote, 0xff, sizeof(vote));
    auto& local = vote.counts[cfg.rank];
    vote.ok = launched && cudaStreamSynchronize(stream_main) == cudaSuccess &&
              cudaMemcpy(local, short_counts, sizeof(local), cudaMemcpyDeviceToHost) == cudaSuccess;
#if KIMI_T18_RIDES == 2
    if (turbo && vote.ok && local[1] != 0u) {
        std::fprintf(stderr, "[t18-check] rank=%u bytes=%llu mismatches=%llu\n", cfg.rank, local[0], local[1]);
        vote.ok = 0;
    }
#endif
    vote.compared = vote.ok && local[0] > short_last_bytes;
#if KIMI_TL18
    if (turbo && vote.ok && local[1] != 0u) {
        std::fprintf(stderr, "[tl18-check] rank=%u bytes=%llu mismatches=%llu\n", cfg.rank, local[0], local[1]);
        vote.ok = 0;
    }
#endif
    auto* bytes = reinterpret_cast<uint8_t*>(&vote);
    if ((has_ctrl && !kimi_comm_v5_ctrl_allreduce_and_bytes(comm, bytes, bytes, sizeof(vote))) || !vote.ok) {
        if (has_ctrl && comm) kimi_comm_v5_inject_error(comm, COMM_V5_ERR_STOPPED);
        return false;
    }
    short_last_bytes = local[0];
    if (!short_check_due(release, vote.compared, short_steps)) return true;
    if (cfg.rank == 0) {
        unsigned long long checked = 0, mismatches = 0;
        for (unsigned r = 0; r < (has_ctrl ? cfg.world_size : 1u); ++r) {
            checked += vote.counts[r][0];
            mismatches += vote.counts[r][1];
        }
        std::fprintf(stderr, "[short-unfused-check] %s steps=%llu bytes=%llu mismatches=%llu\n",
                     release ? "release" : "step", short_steps, checked, mismatches);
    }
    return true;
}
#endif

// Shared-expert fork + routed MoE (dispatch, FC1, Down) + MoE/shared AllReduce + up_proj + residual for one
// MoE layer of a decode pass. Called by record_pass (graph capture, optional profiling), run_dynamic_ctx_v6_pass
// and the C1 sharded pass (prof == nullptr); `rows` is the launch row bound, active rows come from d_state.
// policy.routed == false keeps the unfused routed c_ms chain (reduce -> AR -> norm/quant) at every row count.
#if !KIMI_C1_SHORT_UNFUSED
#error "SLAB C1 requires the short FP32 verify path"
#endif
#if KIMI_B18_SLAB
void slab18_down(const uint32_t* bt, const uint8_t* blobs, const ActiveExpertGroup* groups,
                 const uint32_t* ng, uint32_t rows, cudaStream_t st, float* part,
                 const MoeDecodeWht* wht, MoeLayout layout, const uint32_t* ids, float* fold,
                 const KimiStepState* state, bool second, bool calc);
void slab18_norm(const float* x, const __nv_bfloat16* norm, uint8_t* q, uint8_t* sc,
                 const KimiStepState* state, uint32_t rows, cudaStream_t st);
#endif
void ast_slab_c1(
    const uint32_t* bt,const uint8_t* blobs,const ActiveExpertGroup* groups,
    const uint32_t* ng,uint32_t mg,cudaStream_t st,float* part,const MoeDecodeWht* wht,MoeLayout layout);

void
KimiEngine::record_moe_ffn_tail(const LoadedLayer& L, uint32_t l, cudaStream_t st, uint32_t rows,
                                uint32_t max_groups, __nv_bfloat16* prefix_ptr, const void* pf_next_attn,
                                uint32_t pf_next_attn_b, ProfileAcc* prof, cudaEvent_t& e_cur,
                                C1Fusion policy
                                , bool short_decode, bool ast_static
#if KIMI_S18_SHARED
                                , bool shared_forked
#endif
                                )
{
    (void)ast_static;
#if !KIMI_C1_SHORT_UNFUSED
    (void)short_decode;  // only the KIMI_C1_SHORT_UNFUSED path reads it
#endif
    auto mk = [&](cudaStream_t s) -> cudaEvent_t { return prof ? prof->mark(s) : nullptr; };
    auto ad = [&](cudaEvent_t a, cudaEvent_t b, ProfileAcc::Bucket bk, bool side = false) {
        if (prof && a && b) prof->add(a, b, bk, side);
    };
    const uint32_t pf_cap = DECODE_L2_PREFETCH_BYTES;
    // Lever A2: when enabled, overlap shared_k2 + shared_col_reduce_f32 (AUX slot) on stream_side
    // while MoE + routed-only c_ms + routed_norm + up_proj run on main stream; join right before c_up.
    const bool use_sh_ov = (tp6_sharded_moe_dense && rdma_enabled &&
                            opt_decode_split_shared >= 0 && L.shared_gate_k2 != nullptr &&
                            uint64_t(rows) * KIMI_HIDDEN * 4ull <= COMM_V5_DECODE_SLOT_BYTES);
    const auto routed_path = c1_routed_path(policy, cms_bf16, rows,
        use_sh_ov && L.moe_tp6_buf.ptr != nullptr && moe_partials != nullptr);


    // The local K2 MLP can start with the pre-c_dr dependency. AUX must
    // still depend on c_dr completion, even when the MLP finishes first.
#if KIMI_S18_SHARED
    if (!shared_forked)
#endif
    {
        cudaEventRecord(ev_split, st);
        cudaStreamWaitEvent(stream_side, ev_split, 0);
    }
    cudaEvent_t es0 = mk(stream_side);
    if (L.shared_gate_k2) {
        launch_shared_k2_mlp(norm_bf16, L.shared_gate_k2, L.shared_up_k2, L.shared_down_k2,
                             L.shared_scales, shared_bt, shared_out, d_state, rows,
                             stream_side, shared_part);
#if KIMI_S18_SHARED
        if (shared_forked) {
            latch_launch_error(cudaEventRecord(ev_split, st));
            latch_launch_error(cudaStreamWaitEvent(stream_side, ev_split, 0));
        }
#endif
        if (use_sh_ov) {
            kimi_comm_v5_shared_col_reduce_f32(
                &comm_mem, shared_out, ms_pack_in_f32, rows, COMM_V5_SLOT_AUX, stream_side);
        }
    }
    cudaEvent_t es1 = mk(stream_side);
    ad(es0, es1, ProfileAcc::B_OTHER, true);
    cudaEventRecord(ev_join, stream_side);

    const MoeDecodeWht* moe_wht = moe_dec_wht.get(l);
    const auto fc1_mode = moe_wht;
    launch_moe_group_dispatch(topk_ids, topk_gates, moe_groups, d_num_groups, d_state, rows, st,
                              fc1_mode, down_lat, d_edv_path_prob, edv_max_u, edv_renorm
#if KIMI_TURBO_DECODE_DYNK
                              // --turbo decode dynamic K on layers 9..84 (after EDV, on the picks it kept)
                              , decode_dynk::launch_enabled(turbo != nullptr, l)
#if KIMI_TURBO_DECODE_DYNK_STATS
                              , d_dynk_counts
#endif
#endif
                              );

#if KIMI_B18_SLAB
    // Transport must be selected by the same graph shape on every rank.
    // A missing local WHT table may change how Down is computed, never the number of ARs.
    const bool split_wire = ast_static && short_decode && !prof && !turbo && !cms_bf16 &&
        cfg.world_size == 6u && use_sh_ov && (rows == 4u || rows == 6u || rows == 8u) &&
        c1_collective_folds(routed_path);
    bool split_slab = false;
#endif
    if (L.moe_tp6_buf.ptr) {
        launch_moe_tp6_k1p5_fc1_fused(
            down_lat, static_cast<const uint8_t*>(L.moe_tp6_buf.ptr),
            moe_groups, d_num_groups, max_groups, down_btab, st, fc1_mode, L.moe_layout, moe_partials, rows);
        if(ast_static && short_decode && !prof && !turbo && !cms_bf16 &&
           !weights_v7_repacked && use_sh_ov && cfg.world_size==6u && d_state &&
           (rows==4u || rows==6u || rows==8u) && max_groups==rows*KIMI_TOP_K &&
           c1_collective_folds(routed_path) && moe_partials && moe_wht &&
           moe_dec_postwht_mask(moe_wht) && moe_wht->mags) {
#if KIMI_B18_SLAB
            split_slab = true;
#else
            ast_slab_c1(down_btab,static_cast<const uint8_t*>(L.moe_tp6_buf.ptr),
                        moe_groups,d_num_groups,max_groups,st,moe_partials,moe_wht,L.moe_layout);
#endif
        } else
        launch_moe_tp6_k1p5_down_quadob(
            down_btab, static_cast<const uint8_t*>(L.moe_tp6_buf.ptr),
            moe_groups, d_num_groups, max_groups, moe_accum, st,
            moe_partials, d_state, rows, topk_ids, c1_collective_folds(routed_path), moe_wht, L.moe_layout);
    } else {
        cudaMemsetAsync(moe_accum, 0, uint64_t(rows) * KIMI_ROUTED_HIDDEN * 4ull, st);
    }
    { cudaEvent_t e_nxt = mk(st); ad(e_cur, e_nxt, ProfileAcc::B_MOE); e_cur = e_nxt; }

#if KIMI_B18_SLAB
    if (split_wire) {
        auto half = [&](bool second) {
            slab18_down(down_btab, static_cast<const uint8_t*>(L.moe_tp6_buf.ptr),
                        moe_groups, d_num_groups, rows, st, moe_partials, moe_wht, L.moe_layout,
                        topk_ids, moe_accum, d_state, second, split_slab);
        };
        // Reuse the two events, after the previous side wait was enqueued.
        // This AR runs after the shared expert's AUX collective on stream_side.
        // Both ARs use the same MOE slot. The main stream must join before
        // issuing the second AR, regardless of the runtime active row count.
        half(false);
        latch_launch_error(cudaEventRecord(ev_split, st));
        latch_launch_error(cudaStreamWaitEvent(stream_side, ev_split, 0));
        kimi_comm_v5_ar_f32_plain_fused(&comm_mem, moe_accum, ms_pack_ar_f32, rows * slab18::half_cols,
                                        COMM_V5_SLOT_MOE_SHARED_AR, nullptr, 0u, stream_side);
        latch_launch_error(cudaEventRecord(ev_join, stream_side));
        half(true);
        latch_launch_error(cudaStreamWaitEvent(st, ev_join, 0));
    }
#endif
    const void* pf_up    = static_cast<const void*>(L.w_up_proj);
    const uint32_t pf_up_raw_b = (L.up_count ? L.up_count : KIMI_HIDDEN) * KIMI_ROUTED_HIDDEN;
    uint32_t       pf_up_b     = (pf_up && pf_cap > 0u) ? std::min<uint32_t>(pf_cap, pf_up_raw_b) : 0u;
#if KIMI_L2_PF_WIDE
#if KIMI_AST_GLINT
    if (pf_next_attn && l + 1u < num_layers && pf_next_attn_b == decode_l2::second_window &&
        pf_next_attn == attn_windows[glint_layout][l + 1u].up.ptr)
        attn_windows[glint_layout][l + 1u].ms.assign(pf_up, pf_up_b);
    else
#endif
    // Use exactly the cursor set chosen for c_up by the caller.
    if (l+1u<num_layers && pf_next_attn_b==decode_l2::second_window &&
        pf_next_attn==attn_windows[1][l+1u].up.ptr)
        attn_windows[1][l+1u].ms.assign(pf_up,pf_up_b);
    else
    if (const auto* windows = moe_lookahead(l, rows)) windows->ms.assign(pf_up, pf_up_b);
    else
#endif
    turbo_l2_prefetch_target(pf_up, pf_up_b);

    if (use_sh_ov) {
#if KIMI_C1_SHORT_UNFUSED
        // A folding collective (1..12 rows, FP32 or BF16 wire) takes the short path's routed form: the standalone fold
        // on short single-sequence steps, else the fused fold.
        if (c1_collective_folds(routed_path)) {
            RoutedPartials routed{comm_mem, moe_partials, topk_ids, moe_wht, moe_accum, ms_pack_ar_f32,
                                  L.routed_norm, routed_fp8, routed_sc, d_state, rows, st};
#if KIMI_C1_SHORT_UNFUSED_CHECK
            routed.ref = short_ref;
            routed.counts = short_counts;
#endif
#if KIMI_B18_SLAB
            if (split_wire) {
                const uint32_t n = rows * slab18::half_cols;
                kimi_comm_v5_ar_f32_plain_fused(&comm_mem, moe_accum + n, ms_pack_ar_f32 + n, n,
                                                COMM_V5_SLOT_MOE_SHARED_AR, pf_up_b ? pf_up : nullptr, pf_up_b, st);
                slab18_norm(ms_pack_ar_f32, L.routed_norm, routed_fp8, routed_sc, d_state, rows, st);
#if KIMI_C1_SHORT_UNFUSED_CHECK
                // Recompute the unsplit Down as well as fold/AR/norm. Comparing
                // against the candidate's own partials would miss an indexing bug.
                if (split_slab)
                    ast_slab_c1(down_btab, static_cast<const uint8_t*>(L.moe_tp6_buf.ptr),
                                moe_groups, d_num_groups, max_groups, st, moe_partials, moe_wht, L.moe_layout);
                RoutedPartials ref{comm_mem, moe_partials, topk_ids, moe_wht, moe_accum, ms_pack_ar_f32,
                                   L.routed_norm, short_ref, short_ref + kShortRefScaleOffset, d_state, rows, st};
                ref.launch(true, false, nullptr, 0u);
                launch_compare_short_routed(short_ref, routed_fp8, routed_sc, d_state, rows, short_counts, st);
#endif
            } else
#endif
            routed.launch(short_decode, cms_bf16, pf_up_b ? pf_up : nullptr, pf_up_b);
            { cudaEvent_t e_nxt = mk(st); ad(e_cur, e_nxt, ProfileAcc::B_COMM_MS); e_cur = e_nxt; }
        } else
#endif
        {
            c1_reduce_routed(routed_path, comm_mem, moe_partials, topk_ids, moe_dec_postwht_mask(moe_wht),
                             moe_accum, ms_pack_ar_f32, L.routed_norm, routed_fp8, routed_sc, rows, d_state,
                             pf_up_b ? pf_up : nullptr, pf_up_b, st, [&] {
                cudaEvent_t e_nxt = mk(st);
                ad(e_cur, e_nxt, ProfileAcc::B_COMM_MS);
                e_cur = e_nxt;
            });
        }
        Fp8Seg up_seg = {L.w_up_proj, L.s_up_proj, up_local, L.up_count};
        launch_mxfp8_gemv_multi(routed_fp8, routed_sc, &up_seg, 1u, KIMI_ROUTED_HIDDEN, d_state, rows, nullptr, st, weights_v7_repacked);
#if KIMI_L18_FINCH && KIMI_L2_PF_WIDE && KIMI_L2_PF_WIDE_CHECK
            check_long_output(routed_fp8, routed_sc, up_seg, KIMI_ROUTED_HIDDEN, rows, st);
#endif
        { cudaEvent_t e_nxt = mk(st); ad(e_cur, e_nxt, ProfileAcc::B_UP_PROJ); e_cur = e_nxt; }
        // Join shared_col_reduce_f32 right before c_up (owner_fuse_mode=2 via split_shared=4)
        cudaStreamWaitEvent(st, ev_join, 0);
        launch_comm_v5_up_allgather_add_residual_f32_pf(
            comm_mem, up_local, L.up_count, ms_pack_in_f32, prefix_ptr, d_state, rows,
            COMM_V5_SLOT_UP_AG, st, 4, pf_next_attn_b ? pf_next_attn : nullptr, pf_next_attn_b);
        { cudaEvent_t e_nxt = mk(st); ad(e_cur, e_nxt, ProfileAcc::B_COMM_UP); e_cur = e_nxt; }
    } else {
        // Pure-FP32 combined [moe(3584) || shared(7168)] fused 1-kernel AllReduce!
        cudaStreamWaitEvent(st, ev_join, 0);
        launch_pack_moe_shared_f32(moe_accum, L.shared_gate_k2 ? shared_out : nullptr,
                                   ms_pack_in_f32, d_state, rows, st);
        { cudaEvent_t e_nxt = mk(st); ad(e_cur, e_nxt, ProfileAcc::B_OTHER); e_cur = e_nxt; }
        const float* ms_full = ms_pack_in_f32;
        if (rdma_enabled) {
            if (tp6_sharded_moe_dense && opt_decode_split_shared != 0) {
                kimi_comm_v5_ar_f32_owner_fused(&comm_mem, ms_pack_in_f32, ms_pack_ar_f32,
                                                rows * KIMI_MOE_SHARED_COLS, COMM_V5_SLOT_MOE_SHARED_AR,
                                                pf_up_b ? pf_up : nullptr, pf_up_b, st);
            } else {
                kimi_comm_v5_ar_f32_fused(&comm_mem, ms_pack_in_f32, ms_pack_ar_f32,
                                          rows * KIMI_MOE_SHARED_COLS, COMM_V5_SLOT_MOE_SHARED_AR,
                                          pf_up_b ? pf_up : nullptr, pf_up_b, st);
            }
            ms_full = ms_pack_ar_f32;
        }
        { cudaEvent_t e_nxt = mk(st); ad(e_cur, e_nxt, ProfileAcc::B_COMM_MS); e_cur = e_nxt; }
        launch_routed_norm_quant_packed_f32(ms_full, L.routed_norm, routed_fp8, routed_sc, d_state, rows, st);

        if (tp6_sharded_moe_dense) {
            Fp8Seg up_seg = {L.w_up_proj, L.s_up_proj, up_local, L.up_count};
            launch_mxfp8_gemv_multi(routed_fp8, routed_sc, &up_seg, 1u, KIMI_ROUTED_HIDDEN, d_state, rows, nullptr, st, weights_v7_repacked);
#if KIMI_L18_FINCH && KIMI_L2_PF_WIDE && KIMI_L2_PF_WIDE_CHECK
            check_long_output(routed_fp8, routed_sc, up_seg, KIMI_ROUTED_HIDDEN, rows, st);
#endif
            { cudaEvent_t e_nxt = mk(st); ad(e_cur, e_nxt, ProfileAcc::B_UP_PROJ); e_cur = e_nxt; }
            launch_comm_v5_up_allgather_add_residual_f32_pf(
                comm_mem, up_local, L.up_count, ms_full, prefix_ptr, d_state, rows,
                COMM_V5_SLOT_UP_AG, st, opt_decode_split_shared,
                pf_next_attn_b ? pf_next_attn : nullptr, pf_next_attn_b);
            { cudaEvent_t e_nxt = mk(st); ad(e_cur, e_nxt, ProfileAcc::B_COMM_UP); e_cur = e_nxt; }
        } else {
            Fp8Seg up_seg = {L.w_up_proj, L.s_up_proj, proj_out, KIMI_HIDDEN};
            launch_mxfp8_gemv_multi(routed_fp8, routed_sc, &up_seg, 1u, KIMI_ROUTED_HIDDEN, d_state, rows, nullptr, st, weights_v7_repacked);
            { cudaEvent_t e_nxt = mk(st); ad(e_cur, e_nxt, ProfileAcc::B_UP_PROJ); e_cur = e_nxt; }
            launch_add_routed_shared_residual_f32(prefix_ptr, proj_out, ms_full, d_state, rows, st);
            { cudaEvent_t e_nxt = mk(st); ad(e_cur, e_nxt, ProfileAcc::B_OTHER); e_cur = e_nxt; }
        }
    }
}

// DSpark target taps of 1-based layer l + 1 (layers {76, 80, 84, 88, 92}): with the tap overlap, quantize the row
// state and run this tap's w_fc k-slice on the side stream; otherwise copy the rows into the tap slab.
static void record_dspark_taps(KimiEngine& e, uint32_t l, __nv_bfloat16* prefix_ptr, uint32_t rows, bool opt_tap_ov,
                               bool fc_sharded, const uint8_t* w_fc_sl, const uint8_t* s_fc_sl, uint32_t fc_cnt,
                               cudaStream_t st) {
    const uint32_t layer_1b = l + 1u;
    for (uint32_t ti = 0; ti < 5u; ti++) {
        if (layer_1b != e.dspark_tap_layer(ti)) continue;
        if (opt_tap_ov) {
            // Incremental side-stream overlap of DSpark tap w_fc slices across target layers
            // {76, 80, 84, 88, 92} (design inspired by kindlingai/tessera PR #2367 by mmastrac).
            // fc_tap_q is reused per tap: the previous tap's k-slice must have read it first.
            if (ti) cudaStreamWaitEvent(st, e.ev_tap_join, 0);
            dspark_tree_quant_single_tap_state(
                prefix_ptr, e.dspark_fc_tap_q, e.dspark_fc_tap_s, e.d_state, rows, st);
            cudaEventRecord(e.ev_tap_split, st);
            cudaStreamWaitEvent(e.stream_side, e.ev_tap_split, 0);
            dspark_fc_kslice_fn(e.dspark)(
                e.dspark_fc_tap_q, e.dspark_fc_tap_s, w_fc_sl, s_fc_sl,
                e.dspark_fc_acc_f32,
                fc_sharded ? e.dspark_fc_local_bf16 : e.dspark_ctx_all_bf16,
                e.d_state, rows, fc_cnt, ti, e.stream_side);
            cudaEventRecord(e.ev_tap_join, e.stream_side);
        } else {
            cudaMemcpyAsync(e.dspark_taps + uint64_t(ti) * 16ull * KIMI_HIDDEN,
                            prefix_ptr, uint64_t(rows) * KIMI_HIDDEN * 2ull,
                            cudaMemcpyDeviceToDevice, st);
        }
    }
}

static inline void launch_kda_fa_fb_step(
    const __nv_bfloat16* fa_out, uint8_t* fa_fp8, uint8_t* fa_sc,
    const uint8_t* w_fb, const uint8_t* s_fb, __nv_bfloat16* fb_out,
    const KimiStepState* d_state, uint32_t m, cudaStream_t st, bool is_v7)
{
    launch_act_quant_bf16_to_mxfp8(fa_out, fa_fp8, fa_sc, m, 128u, d_state, st);
    Fp8Seg fb_seg = {w_fb, s_fb, fb_out, 2048u};
    launch_mxfp8_gemv_multi(fa_fp8, fa_sc, &fb_seg, 1u, 128u, d_state, m, nullptr, st, is_v7);
}

static inline cudaError_t launch_attn_res_norm_with_bank_zero(
    const AttnResPtrs& ap, const LoadedLayer& L,
    __nv_bfloat16* norm_bf16, uint8_t* norm_fp8, uint8_t* norm_sc,
    __nv_bfloat16* zero_dst, const KimiStepState* d_state, uint32_t m, cudaStream_t st)
{
#if KIMI_STATIC_ROW_FUSE
    return launch_attn_res_norm(ap, L.attn_res_norm, L.attn_res_proj, L.input_ln,
                                norm_bf16, norm_fp8, norm_sc, d_state, m, st,
                                AttnResImpl::Auto, zero_dst, zero_dst ? m : 0u);
#else
    if (zero_dst) cudaMemsetAsync(zero_dst, 0, uint64_t(m) * KIMI_HIDDEN * 2ull, st);
    return launch_attn_res_norm(ap, L.attn_res_norm, L.attn_res_proj, L.input_ln,
                                norm_bf16, norm_fp8, norm_sc, d_state, m, st);
#endif
}

cudaEvent_t KimiEngine::record_embedding(cudaStream_t st, uint32_t max_m, ProfileAcc* prof) {
    cudaEvent_t start = prof ? prof->mark(st) : nullptr;
    if (embed_buf.ptr) {
        launch_embed_gather(static_cast<const __nv_bfloat16*>(embed_buf.ptr),
                            attn_bank[0], d_state, nullptr, max_m, st);
    }
    cudaEvent_t end = prof ? prof->mark(st) : nullptr;
    if (prof && start && end) prof->add(start, end, ProfileAcc::B_EMBED, false);
    return end;
}

// Both the combined RIDES path and the explicit router join have produced
// norm_bf16 here. Submit c_dr before the local MLP in record_moe_ffn_tail.
// The early fork allows overlap, with no promise of concurrent residency.
static inline bool record_static_dr(KimiEngine& e, const LoadedLayer& l, uint32_t m,
                                  cudaStream_t st, uint32_t pf_cap, bool short_greedy) {
    uint32_t bytes = l.shared_gate_k2 ? std::min(pf_cap, KIMI_SH_K2_PREFETCH_BYTES) : 0u;
    bool forked = false;
#if KIMI_S18_SHARED
    const auto plan = s18::plan(e, l, m, st && st == e.stream_main && short_greedy);
    if (plan.skip_prefetch) bytes = 0u;
    forked = plan.early;
    if (forked) {
        latch_launch_error(cudaEventRecord(e.ev_split, st));
        latch_launch_error(cudaStreamWaitEvent(e.stream_side, e.ev_split, 0));
    }
#else
    (void)short_greedy;
#endif
    kimi_comm_v5_down_router_ag_fused_pf(
        &e.comm_mem, &e.dr_desc, e.down_lat_local,
        reinterpret_cast<const CommV5RouterCand*>(e.router_local_cands),
        e.down_lat, nullptr, nullptr, e.topk_gates, e.topk_ids, m, COMM_V5_SLOT_DOWN_ROUTER_AG,
        bytes ? static_cast<const void*>(l.shared_gate_k2) : nullptr, bytes, st);
    return forked;
}

// All input segments are consumed at launch. In the unchecked GLINT path
// the side stream still joins after QB, before V reconstruction.
static bool record_mla_projection(KimiEngine& e, const LoadedLayer& L, uint32_t max_m, cudaStream_t st,
                                  [[maybe_unused]] bool unprofiled, [[maybe_unused]] bool glide) {
    Fp8Seg mla_in_segs[4] = {
        {L.w_qa,     L.s_qa,     e.mla_qa_out,  1536u},
        {L.w_kva,    L.s_kva,    e.mla_kva_out, 576u},
        {L.w_g,      L.s_g,      e.qkvg_out,    2048u},
        {L.w_idx_wk, L.s_idx_wk, e.dsa_k_out,   128u},
    };
    uint32_t n_in = (L.w_idx_wk != nullptr) ? 4u : 3u;
#if KIMI_AST_GLINT
    if(glide) ast_glint::launch(e,mla_in_segs,n_in,max_m,st);
    else
#endif
    launch_mxfp8_gemv_multi(e.norm_fp8, e.norm_sc, mla_in_segs, n_in, KIMI_HIDDEN, e.d_state, max_m, nullptr, st, e.weights_v7_repacked);
#if KIMI_L2_PF_WIDE && KIMI_L2_PF_WIDE_CHECK
#if KIMI_AST_GLINT
    if(glide) ast_glint::join(e,st);
#endif
    e.check_attn_projection(e.norm_fp8, e.norm_sc, mla_in_segs, n_in, e.d_state, max_m, st);
#endif
    return true;
}

#if KIMI_T18_RIDES == 2
#include "t18_check.cuh"
#endif
#if KIMI_T18_RIDES
#include "t18_launch.cuh"
#endif

struct StaticRides {
    bool combine = false;
    bool trigger = false;
#if KIMI_T18_RIDES
    bool w6 = false;
    Fp8Seg resolved{};
#endif
};

static inline StaticRides static_rides(KimiEngine& e, const LoadedLayer& l, uint32_t cap,
                                       bool greedy, bool short_decode) {
    StaticRides plan{};
    if (!greedy || e.weights_v7_repacked || !e.d_state || !e.tp6_sharded_moe_dense ||
        !e.rdma_enabled || e.cfg.world_size != 6u || l.is_dense_ffn ||
        (cap != 4u && cap != 6u && cap != 8u) || (l.down_count != 608u && l.down_count != 576u) ||
        (l.router_count != 150u && l.router_count != 148u) || !l.w_router || !l.router_bias ||
        !l.w_down_proj || !l.s_down_proj || !e.router_local_cands || !e.router_scr || !e.down_lat_local)
        return plan;
    if (e.turbo) {
#if KIMI_T18_RIDES
        plan.w6 = t18::resolve(e, l, cap, plan.resolved);
        plan.combine = plan.trigger = plan.w6;
#endif
    } else if (short_decode) {
        kimi_z2b::Z2bView raw{};
        if (z2b_resolve(l.w_down_proj,l.s_down_proj,l.down_count,KIMI_HIDDEN,&raw) == 0) {
            plan.combine = plan.trigger = true;
        }
    }
    return plan;
}

// Record exact 93-layer forward pass into a static CUDA Graph (kv_len + M <= 2048)!
// Uses comm_v5 split-phase 0-SM decode RDMA + coalesced W_uv MLA (331x faster) + DSA key staging!
void KimiEngine::record_pass(cudaStream_t st, uint32_t max_m, uint32_t max_groups,
                             bool inplace_kda, bool tree_mla, bool with_head,
                             ProfileAcc* prof, bool with_greedy_argmax, bool short_decode) {
    const bool ast_jet_short=st && d_state && short_decode && !prof && !inplace_kda &&
        with_head && with_greedy_argmax && !turbo && !cms_bf16 && !weights_v7_repacked &&
        tp6_sharded_moe_dense && rdma_enabled && cfg.world_size==6u &&
        (max_m==4u || max_m==6u || max_m==8u);
    AstJetScope ast_jet_scope(ast_jet_short ? AstJetTag{st,d_state,max_m} : AstJetTag{});
    auto mk = [&](cudaStream_t s) -> cudaEvent_t { return prof ? prof->mark(s) : nullptr; };
    auto ad = [&](cudaEvent_t a, cudaEvent_t b, ProfileAcc::Bucket bk, bool side = false) {
        if (prof && a && b) prof->add(a, b, bk, side);
    };

#if KIMI_AST_GLINT
    // The collective choice must never depend on the local profiler or weight representation.
    const bool glide = ast_glint_ready && short_decode && tree_mla && !inplace_kda &&
        with_head && with_greedy_argmax && (max_m == 4u || max_m == 6u || max_m == 8u);
#else
    constexpr bool glide = false;
#endif
    cudaEvent_t e_cur = record_embedding(st, max_m, prof);

    const uint32_t pf_cap          = DECODE_L2_PREFETCH_BYTES;
    const bool opt_tap_ov          = dspark_tap_overlap_active_for_pass(with_head);
    const bool fc_sharded  = opt_tap_ov && dspark_fc_tp6_sharded();
    const uint32_t fc_off  = fc_sharded ? dspark_fc_tp6_offset(cfg.rank) : 0u;
    const uint32_t fc_cnt  = fc_sharded ? dspark_fc_tp6_count(cfg.rank) : KIMI_HIDDEN;
    const uint8_t* w_fc_sl = opt_tap_ov ? dspark.fc_w_rows(fc_off) : nullptr;
    const uint8_t* s_fc_sl = opt_tap_ov ? dspark.fc_s_rows(fc_off) : nullptr;

    uint32_t kda_idx = 0, mla_idx = 0;
    uint32_t bank_cnt = 0;

    for (uint32_t l = 0; l < num_layers; l++) {
        const LoadedLayer& L = layers[l];
        const bool writes = ((l % KIMI_ATTN_RES_BLOCK) == 0u);
        const void* pf_next_attn   = nullptr;
        uint32_t    pf_next_attn_b = 0u;
#if KIMI_L2_PF_WIDE
        next_decode_window(l, with_head, max_m, pf_next_attn, pf_next_attn_b);
        if (ast_jet_short && pf_next_attn_b==decode_l2::second_window &&
            l+1u<num_layers && attn_windows[1][l+1u].up.ptr)
            attn_windows[1][l+1u].up.assign(pf_next_attn, pf_next_attn_b);
#if KIMI_AST_GLINT
        if (glide && !L.is_dense_ffn && l + 1u < num_layers && layers[l + 1u].is_mla)
            attn_windows[glint_layout][l + 1u].up.assign(pf_next_attn, pf_next_attn_b);
#endif
#else
        next_attn_prefetch(l, with_head, pf_cap, pf_next_attn, pf_next_attn_b);
#endif

        // --- Sub-layer A: Block AttnRes + input_layernorm + MXFP8 quant ---
        AttnResPtrs ap_attn{};
        ap_attn.num_cands = bank_cnt + 1u;
        for (uint32_t b = 0; b < ap_attn.num_cands; b++) ap_attn.cands[b] = attn_bank[b];
        __nv_bfloat16* zero_dst = (writes && bank_cnt < KIMI_MAX_BANK) ? attn_bank[++bank_cnt] : nullptr;
        launch_attn_res_norm_with_bank_zero(ap_attn, L, norm_bf16, norm_fp8, norm_sc, zero_dst, d_state, max_m, st);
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
#if KIMI_L2_PF_WIDE && KIMI_L2_PF_WIDE_CHECK
            check_attn_projection(norm_fp8, norm_sc, segs, 6u, d_state, max_m, st);
#endif
            launch_kda_fa_fb_step(fa_out, fa_fp8, fa_sc, L.w_fb, L.s_fb, fb_out, d_state, max_m, st, weights_v7_repacked);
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
            if (!record_mla_projection(*this, L, max_m, st, prof == nullptr, glide)) return;
            __nv_bfloat16* tkv  = tree_mla ? pool.d_stage_mla : nullptr;
            __nv_bfloat16* tdsa = tree_mla ? pool.d_stage_dsa : nullptr;
#if KIMI_STATIC_ROW_FUSE
            const bool has_dsa_k = (L.w_idx_wk != nullptr && L.idx_knorm_w != nullptr && L.idx_knorm_b != nullptr);
            launch_mla_post_in_norms_fused(
                mla_qa_out, L.q_norm, mla_qr_fp8, mla_qr_sc,
                mla_kva_out, L.kv_norm, pool.d_mla_pages, tkv,
                has_dsa_k ? dsa_k_out : nullptr, L.idx_knorm_w, L.idx_knorm_b, pool.d_dsa_pages, tdsa,
                0u, kv_cap, d_state, max_m, st);
#else
            launch_rms_norm_quant(mla_qa_out, L.q_norm, nullptr, mla_qr_fp8, mla_qr_sc, 1536u, d_state, max_m, st);
#endif
            Fp8Seg qb_seg = {L.w_qb, L.s_qb, mla_qb_out, 3072u};
            launch_mxfp8_gemv_multi(mla_qr_fp8, mla_qr_sc, &qb_seg, 1u, 1536u, d_state, max_m, nullptr, st, weights_v7_repacked);
            { cudaEvent_t e_nxt = mk(st); ad(e_cur, e_nxt, ProfileAcc::B_MLA_DENSE); e_cur = e_nxt; }

#if KIMI_AST_GLINT && !KIMI_L2_PF_WIDE_CHECK
            // G is first consumed by V reconstruction, which TIDE may fuse.
            // Join immediately after QB so this covers both paths.
            if(glide) ast_glint::join(*this,st);
#endif
#if !KIMI_STATIC_ROW_FUSE
#error "TIDE requires the fused MLA append"
#endif
            const bool tidal = ast_jet_short && tree_mla &&
                launch_ast_tide(mla_qb_out, L.kv_b_bf16, L.wuk_stride_rows, mla_q_nope, mla_q_rope,
                                pool.d_mla_pages, tkv, kv_cap, mla_part_acc, mla_part_ml, mla_out_lat,
                                L.wuv_packed, qkvg_out, attn_out, attn_fp8, attn_sc, d_state, max_m, st);
            if (!tidal) {
            launch_mla_absorb_q(mla_qb_out, L.kv_b_bf16, mla_q_nope, mla_q_rope, d_state, max_m, st, L.wuk_stride_rows);

#if !KIMI_STATIC_ROW_FUSE
            launch_mla_kv_norm_append(mla_kva_out, L.kv_norm, pool.d_mla_pages, 0u, kv_cap,
                                      d_state, max_m, st, tkv);
            if (L.w_idx_wk && L.idx_knorm_w && L.idx_knorm_b) {
                launch_dsa_k_norm_append(dsa_k_out, L.idx_knorm_w, L.idx_knorm_b, pool.d_dsa_pages,
                                         0u, kv_cap, d_state, max_m, st, tdsa);
            }
#endif
#if defined(KIMI_TURBO_MLA_TC) && KIMI_TURBO_MLA_TC
            if (turbo_mla_tc()) {
                launch_mla_dsa_decode_tc(mla_q_nope, mla_q_rope, pool.d_mla_pages, qkvg_out,
                                         nullptr, kv_cap, KIMI_IDX_KEEP, mla_out_lat, d_state, max_m, st,
                                         mla_part_acc, mla_part_ml, tkv);
            } else
#endif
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
            }
            { cudaEvent_t e_nxt = mk(st); ad(e_cur, e_nxt, ProfileAcc::B_MLA_ATTN); e_cur = e_nxt; }
            mla_idx++;
        }

        const auto rides = static_rides(*this, L, max_m,
            with_head && with_greedy_argmax && !prof && !inplace_kda, short_decode);
        const bool ast_combine = rides.combine;
        // o_proj [7168, 2048] + fused 1-kernel comm_v5 AllReduce + interruptible L2 weight prefetch
        Fp8Seg oseg = {L.w_o, L.s_o, proj_out, KIMI_HIDDEN};
        launch_mxfp8_gemv_multi(attn_fp8, attn_sc, &oseg, 1u, 2048u, d_state, max_m, nullptr, st, weights_v7_repacked);
        { cudaEvent_t e_nxt = mk(st); ad(e_cur, e_nxt, ProfileAcc::B_O_PROJ); e_cur = e_nxt; }
        if (rdma_enabled) {
            const void* pf_next = nullptr;
            uint32_t    pf_b    = 0u;
            post_attn_prefetch(L, pf_cap, pf_next, pf_b);
            if (rides.trigger) {
                pf_next=nullptr; pf_b=0u;
                kimi_ast_ar_bf16_fused_add_residual(&comm_mem, proj_out, prefix_ptr, max_m * KIMI_HIDDEN,
                                                        KIMI_HIDDEN, d_state ? &d_state->active_rows : nullptr,
                                                        COMM_V5_SLOT_ATTN_AR, pf_b ? pf_next : nullptr, pf_b, st);
            } else
            kimi_comm_v5_ar_bf16_fused_add_residual(&comm_mem, proj_out, prefix_ptr, max_m * KIMI_HIDDEN,
                                                    KIMI_HIDDEN, d_state ? &d_state->active_rows : nullptr,
                                                    COMM_V5_SLOT_ATTN_AR, pf_b ? pf_next : nullptr, pf_b, st);
        }
        { cudaEvent_t e_nxt = mk(st); ad(e_cur, e_nxt, ProfileAcc::B_COMM_ATTN); e_cur = e_nxt; }
        if (!rdma_enabled) {
            launch_add_residual_bf16(prefix_ptr, rdma_enabled ? ar_out : proj_out, nullptr,
                                     KIMI_HIDDEN, d_state, max_m, st);
        }
        { cudaEvent_t e_nxt = mk(st); ad(e_cur, e_nxt, ProfileAcc::B_OTHER); e_cur = e_nxt; }

        // --- Sub-layer B: Block AttnRes + post_attention_layernorm ---
        AttnResPtrs ap_mlp{};
        ap_mlp.num_cands = bank_cnt + 1u;
        for (uint32_t b = 0; b < ap_mlp.num_cands; b++) ap_mlp.cands[b] = attn_bank[b];
#if KIMI_T18_RIDES
        if (rides.w6) {
            t18::run(*this, L, ap_mlp, max_m, st, rides.resolved);
        } else
#endif
        if(ast_combine) {
            Fp8Seg dp={L.w_down_proj,L.s_down_proj,down_lat_local,L.down_count};
            ast_rides_block(ap_mlp,L.mlp_res_norm,L.mlp_res_proj,L.post_attn_ln,
                norm_bf16,norm_fp8,norm_sc,d_state,max_m,st,dp,L.w_router,L.router_bias,
                L.router_offset,L.router_count,router_local_cands,router_scr);
        } else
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
                kimi_comm_v5_ar_bf16_fused_add_residual(&comm_mem, proj_out, prefix_ptr, max_m * KIMI_HIDDEN,
                                                        KIMI_HIDDEN, d_state ? &d_state->active_rows : nullptr,
                                                        COMM_V5_SLOT_MOE_SHARED_AR,
                                                        pf_next_attn_b ? pf_next_attn : nullptr, pf_next_attn_b, st);
            }
            { cudaEvent_t e_nxt = mk(st); ad(e_cur, e_nxt, ProfileAcc::B_COMM_MS); e_cur = e_nxt; }
            if (!rdma_enabled) {
                launch_add_residual_bf16(prefix_ptr, rdma_enabled ? ar_out : proj_out, nullptr,
                                         KIMI_HIDDEN, d_state, max_m, st);
            }
            { cudaEvent_t e_nxt = mk(st); ad(e_cur, e_nxt, ProfileAcc::B_OTHER); e_cur = e_nxt; }
        } else {
            [[maybe_unused]] bool shared_forked = false;
            if (tp6_sharded_moe_dense) {
                if(!ast_combine) {
                    cudaEventRecord(ev_split, st);
                    cudaStreamWaitEvent(stream_side, ev_split, 0);
                    launch_router_bf16_local_topk16(norm_bf16, L.w_router, L.router_bias,
                                                    L.router_offset, L.router_count,
                                                    router_local_cands, router_scr, d_state, max_m, stream_side);
                    cudaEventRecord(ev_join, stream_side);
                    Fp8Seg dp_seg = {L.w_down_proj, L.s_down_proj, down_lat_local, L.down_count};
                    launch_mxfp8_gemv_multi(norm_fp8, norm_sc, &dp_seg, 1u, KIMI_HIDDEN, d_state, max_m, nullptr, st, weights_v7_repacked);
                    cudaStreamWaitEvent(st, ev_join, 0);
                }
                { cudaEvent_t e_nxt = mk(st); ad(e_cur, e_nxt, ProfileAcc::B_RTR_DOWN); e_cur = e_nxt; }
                shared_forked = record_static_dr(*this, L, max_m, st, pf_cap,
                    !prof && with_head && with_greedy_argmax && !inplace_kda && short_decode);
                { cudaEvent_t e_nxt = mk(st); ad(e_cur, e_nxt, ProfileAcc::B_COMM_DR); e_cur = e_nxt; }
            } else {
                launch_router_bf16_topk16(norm_bf16, L.w_router, L.router_bias,
                                          topk_ids, topk_gates, router_scr, d_state, max_m, st);
                Fp8Seg dp_seg = {L.w_down_proj, L.s_down_proj, down_lat, KIMI_ROUTED_HIDDEN};
                launch_mxfp8_gemv_multi(norm_fp8, norm_sc, &dp_seg, 1u, KIMI_HIDDEN, d_state, max_m, nullptr, st, weights_v7_repacked);
                { cudaEvent_t e_nxt = mk(st); ad(e_cur, e_nxt, ProfileAcc::B_RTR_DOWN); e_cur = e_nxt; }
            }

            record_moe_ffn_tail(L, l, st, max_m, max_groups, prefix_ptr, pf_next_attn, pf_next_attn_b, prof, e_cur,
                                c1_fusion(false, false), short_decode, with_head && with_greedy_argmax && !inplace_kda
#if KIMI_S18_SHARED
                                , shared_forked
#endif
                                );
        }

        // Capture DSpark target taps at 1-based layers {76, 80, 84, 88, 92}
        if (glp) glp->apply(l, prefix_ptr, max_m, d_state, st);
        if (has_dspark_loaded()) {
            record_dspark_taps(*this, l, prefix_ptr, max_m, opt_tap_ov, fc_sharded, w_fc_sl, s_fc_sl, fc_cnt, st);
            { cudaEvent_t e_nxt = mk(st); ad(e_cur, e_nxt, ProfileAcc::B_OTHER); e_cur = e_nxt; }
        }
    }

    if (with_head && w_lm_head && final_norm)
        record_output_head(st, max_m, bank_cnt, opt_tap_ov, fc_sharded, fc_cnt, with_greedy_argmax, prof, e_cur);
}

void KimiEngine::record_output_head(cudaStream_t st, uint32_t max_m, uint32_t bank_cnt,
                                    bool opt_tap_ov, bool fc_sharded, uint32_t fc_cnt,
                                    bool with_greedy_argmax, ProfileAcc* prof, cudaEvent_t e_cur) {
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
        if (prof != nullptr) {
            const cudaError_t err = attn_res_take_launch_error();
            if (err != cudaSuccess) {
                latch_launch_error(err);
                if (rdma_enabled && comm) {
                    kimi_comm_v5_inject_error(comm, COMM_V5_ERR_STOPPED);
                }
                if (opt_tap_ov) {
                    cudaStreamWaitEvent(st, ev_tap_join, 0);
                }
                return;
            }
        }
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
    if (prof) {
        cudaEvent_t e_nxt = prof->mark(st);
        if (e_cur && e_nxt) prof->add(e_cur, e_nxt, ProfileAcc::B_LM_HEAD, false);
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
    const uint32_t* row_indices, const uint32_t* d_winners, uint32_t count, uint32_t top_k, cudaStream_t st)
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
        d_rows_ptr, d_winners, count, k_eff, d_lp_local_shards, st);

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

KimiFastStatus KimiEngine::run_profiled_pass(uint32_t active_m, bool inplace_kda, bool tree_mla, bool with_greedy_argmax, ProfileAcc* prof,
                                             bool short_decode) {
    const uint32_t max_m = verify_caps[verify_bucket(active_m, inplace_kda)];
    uint32_t max_groups = max_m * KIMI_TOP_K;
    (void)attn_res_take_launch_error();  // drop errors latched before this pass
    record_pass(stream_main, max_m, max_groups, inplace_kda, tree_mla, true, prof, with_greedy_argmax, short_decode);
    const cudaError_t ares_err = attn_res_take_launch_error();
    if (ares_err != cudaSuccess && rdma_enabled && comm) {
        kimi_comm_v5_inject_error(comm, COMM_V5_ERR_STOPPED);
    }
    cudaError_t serr = cudaStreamSynchronize(stream_main);
    if (serr != cudaSuccess || ares_err != cudaSuccess) {
        if (rdma_enabled && comm) {
            kimi_comm_v5_inject_error(comm, COMM_V5_ERR_STOPPED);
        }
        if (stream_side && stream_side != stream_main) {
            (void)cudaStreamSynchronize(stream_side);
        }
        return KIMI_FAST_ERR_CUDA;
    }
    return KIMI_FAST_OK;
}

bool KimiEngine::capture_one(cudaGraph_t& g, cudaGraphExec_t& ge, uint32_t max_m, uint32_t max_groups,
                             bool inplace_kda, bool tree_mla, bool with_head, bool with_greedy_argmax, bool short_decode) {
    if (cudaStreamBeginCapture(stream_main, cudaStreamCaptureModeRelaxed) != cudaSuccess) return false;
    (void)attn_res_take_launch_error();  // drop errors latched before this capture
    record_pass(stream_main, max_m, max_groups, inplace_kda, tree_mla, with_head, nullptr, with_greedy_argmax, short_decode);
    // record_pass cannot return launch errors; a graph missing an AttnRes norm must not be kept.
    const bool ares_ok = attn_res_take_launch_error() == cudaSuccess;
    if (cudaStreamEndCapture(stream_main, &g) != cudaSuccess || !ares_ok) {
        if (g) { cudaGraphDestroy(g); g = nullptr; }
        return false;
    }
    bool ok = (cudaGraphInstantiate(&ge, g, KIMI_GRAPH_INSTANTIATE_FLAGS) == cudaSuccess);
    cudaGraphDestroy(g);
    g = nullptr;
    if (!ok && ge) { cudaGraphExecDestroy(ge); ge = nullptr; }
    return ok;
}

// c1_routed_path (src/c1_residual_fusion.h, also built by host tests without kimi_fast.h) folds up to 12 rows.
static_assert(KIMI_ROUTED_FUSE_MAX_ROWS == 12u, "routed fuse row limit differs from c1_routed_path");

// A bucket has one cache miss and one readiness vote, including on mixed release builds.
bool KimiEngine::capture_verify_bucket(StaticGraph& slot, uint32_t cap, bool inplace, bool gumbel) {
    if (!capture_one(slot.graph, slot.exec, cap, cap * KIMI_TOP_K, inplace, !inplace, true, !gumbel)) return false;
#if KIMI_C1_SHORT_UNFUSED
    if (cap <= KIMI_ROUTED_FUSE_MAX_ROWS && !cms_bf16)
        return capture_one(slot.graph, slot.short_exec, cap, cap * KIMI_TOP_K, inplace, !inplace, true, !gumbel, true);
#endif
    return true;
}

bool KimiEngine::capture_graphs() {
    if (graphs_captured) return true;
    if (!capture_verify_bucket(verify_graphs[0][0], 1u, true, false)) return false;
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

bool KimiEngine::ensure_static_graph_synced(uint32_t active_rows, bool inplace_m1, bool is_gumbel, cudaGraphExec_t* out_ge, bool short_decode) {
    if (!out_ge) return false;
    *out_ge = nullptr;
    // Slot zero uses in-place KDA. A single speculative root still uses tree KDA.
    const size_t index = verify_bucket(active_rows, inplace_m1);
    auto& slot = verify_graphs[is_gumbel][index];
    if (!slot.exec) {
        const auto cap = verify_caps[index];
        bool ok = capture_verify_bucket(slot, cap, inplace_m1, is_gumbel);
        if (has_ctrl) ok = sync_ctrl_status(ok ? KIMI_BATCH_OK : KIMI_BATCH_ERR_CUDA) == KIMI_BATCH_OK;
        if (!ok) {
#if KIMI_C1_SHORT_UNFUSED
            if (slot.short_exec) cudaGraphExecDestroy(slot.short_exec);
#endif
            if (slot.exec) cudaGraphExecDestroy(slot.exec);
            if (slot.graph) cudaGraphDestroy(slot.graph);
            slot = {};
            return false;
        }
    }
    *out_ge = slot.exec;
#if KIMI_C1_SHORT_UNFUSED
    if (short_decode && !cms_bf16) *out_ge = slot.short_exec;
#endif
    return *out_ge != nullptr;
}

// Dynamic eager forward pass for kv_len + M > 2048 using exact ctx_v6 causal Top-2048 DSA
// + 4.17x certified lossless page pruning + Tree-Causal Paged MLA!
KimiFastStatus KimiEngine::run_dynamic_ctx_v6_pass(const KimiStepState& eff_state, bool with_head, ProfileAcc* prof) {
    cudaStream_t st = stream_main;
    const uint32_t M = eff_state.active_rows;
    const uint32_t max_groups = std::min<uint32_t>(256u, M * KIMI_TOP_K);

    ProfileStages stages{prof, st};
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

    stages.cut(ProfileAcc::B_OTHER);
    if (embed_buf.ptr) {
        launch_embed_gather(static_cast<const __nv_bfloat16*>(embed_buf.ptr),
                            attn_bank[0], d_state, nullptr, M, st);
    }

    stages.cut(ProfileAcc::B_EMBED);
    const uint32_t pf_cap          = DECODE_L2_PREFETCH_BYTES;
    const bool opt_tap_ov          = dspark_tap_overlap_active_for_pass(with_head);
    const bool fc_sharded  = opt_tap_ov && dspark_fc_tp6_sharded();
    const uint32_t fc_off  = fc_sharded ? dspark_fc_tp6_offset(cfg.rank) : 0u;
    const uint32_t fc_cnt  = fc_sharded ? dspark_fc_tp6_count(cfg.rank) : KIMI_HIDDEN;
    const uint8_t* w_fc_sl = opt_tap_ov ? dspark.fc_w_rows(fc_off) : nullptr;
    const uint8_t* s_fc_sl = opt_tap_ov ? dspark.fc_s_rows(fc_off) : nullptr;

    uint32_t kda_idx = 0, mla_idx = 0, bank_cnt = 0;
    for (uint32_t l = 0; l < num_layers; l++) {
        const LoadedLayer& L = layers[l];
        const bool writes = ((l % KIMI_ATTN_RES_BLOCK) == 0u);
        const void* pf_next_attn   = nullptr;
        uint32_t    pf_next_attn_b = 0u;
#if KIMI_L2_PF_WIDE
        next_decode_window(l, with_head, M, pf_next_attn, pf_next_attn_b);
#else
        next_attn_prefetch(l, with_head, pf_cap, pf_next_attn, pf_next_attn_b);
#endif

        AttnResPtrs ap_attn{};
        ap_attn.num_cands = bank_cnt + 1u;
        for (uint32_t b = 0; b < ap_attn.num_cands; b++) ap_attn.cands[b] = attn_bank[b];
        __nv_bfloat16* zero_dst = (writes && bank_cnt < KIMI_MAX_BANK) ? attn_bank[++bank_cnt] : nullptr;
        launch_attn_res_norm_with_bank_zero(ap_attn, L, norm_bf16, norm_fp8, norm_sc, zero_dst, d_state, M, st);
        stages.cut(ProfileAcc::B_ATTN_RES);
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
#if KIMI_L2_PF_WIDE && KIMI_L2_PF_WIDE_CHECK
            check_attn_projection(norm_fp8, norm_sc, segs, 6u, d_state, M, st);
#endif
            launch_kda_fa_fb_step(fa_out, fa_fp8, fa_sc, L.w_fb, L.s_fb, fb_out, d_state, M, st, weights_v7_repacked);

            stages.cut(ProfileAcc::B_KDA_DENSE);
            __nv_bfloat16* ch = conv_hist[kda_idx];
            launch_kda_tree_log_decode(
                qkvg_out, qkvg_out + 16u * 2048u, qkvg_out + 32u * 2048u, qkvg_out + 48u * 2048u,
                fb_out, b_out, L.conv_q, L.conv_k, L.conv_v, L.dt_bias, L.a_log, L.o_norm,
                ch, ch + 3u * 2048u, ch + 6u * 2048u,
                kda_states[kda_idx], kda_tree_logs[kda_idx], conv_tree_hist[kda_idx], kda_y_f32,
                attn_out, attn_fp8, attn_sc, d_state, M, st);
            stages.cut(ProfileAcc::B_KDA_CORE);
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
#if KIMI_L2_PF_WIDE && KIMI_L2_PF_WIDE_CHECK
            check_attn_projection(norm_fp8, norm_sc, mla_in, 4u, d_state, M, st);
#endif
            if (L.w_idx_w) {
                launch_mxfp8_gemv_multi(norm_fp8, norm_sc, &mla_in[4], 1u, KIMI_HIDDEN, d_state, M, nullptr, st, weights_v7_repacked);
            }
            launch_rms_norm_quant(mla_qa_out, L.q_norm, nullptr, mla_qr_fp8, mla_qr_sc, 1536u, d_state, M, st);
            Fp8Seg q_segs[2] = {
                {L.w_qb,     L.s_qb,     mla_qb_out, 3072u},
                {L.w_idx_wq, L.s_idx_wq, dsa_q_out,  4096u},
            };
            launch_mxfp8_gemv_multi(mla_qr_fp8, mla_qr_sc, q_segs, L.w_idx_wq ? 2u : 1u, 1536u, d_state, M, nullptr, st, weights_v7_repacked);
            stages.cut(ProfileAcc::B_MLA_DENSE);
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
#if defined(KIMI_TURBO_MLA_TC) && KIMI_TURBO_MLA_TC
            if (turbo_mla_tc()) {
                rc = ctx_v6_tree_mla_attend_tc(
                    &pool, &mla_scratch, mla_q_nope, mla_q_rope, d_amask,
                    dsa_topk_slots, dsa_topk_counts, KIMI_IDX_KEEP, M, mla_out_lat, st);
            } else
#endif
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
            stages.cut(ProfileAcc::B_MLA_ATTN);
            mla_idx++;
        }

        Fp8Seg oseg = {L.w_o, L.s_o, proj_out, KIMI_HIDDEN};
        launch_mxfp8_gemv_multi(attn_fp8, attn_sc, &oseg, 1u, 2048u, d_state, M, nullptr, st, weights_v7_repacked);
        stages.cut(ProfileAcc::B_O_PROJ);
        if (rdma_enabled) {
            const void* pf_next = nullptr;
            uint32_t    pf_b    = 0u;
            post_attn_prefetch(L, pf_cap, pf_next, pf_b);
            kimi_comm_v5_ar_bf16_fused_add_residual(&comm_mem, proj_out, prefix_ptr, M * KIMI_HIDDEN,
                                                    KIMI_HIDDEN, d_state ? &d_state->active_rows : nullptr,
                                                    COMM_V5_SLOT_ATTN_AR, pf_b ? pf_next : nullptr, pf_b, st);
        }
        if (!rdma_enabled) {
            launch_add_residual_bf16(prefix_ptr, rdma_enabled ? ar_out : proj_out, nullptr,
                                     KIMI_HIDDEN, d_state, M, st);
        }

        stages.cut(rdma_enabled ? ProfileAcc::B_COMM_ATTN : ProfileAcc::B_OTHER);
        AttnResPtrs ap_mlp{};
        ap_mlp.num_cands = bank_cnt + 1u;
        for (uint32_t b = 0; b < ap_mlp.num_cands; b++) ap_mlp.cands[b] = attn_bank[b];
        launch_attn_res_norm(ap_mlp, L.mlp_res_norm, L.mlp_res_proj, L.post_attn_ln,
                             norm_bf16, norm_fp8, norm_sc, d_state, M, st);

        stages.cut(ProfileAcc::B_ATTN_RES);
        if (L.is_dense_ffn) {
            Fp8Seg ffn_segs[2] = {
                {L.w_dense_gate, L.s_dense_gate, dense_gate, 5632u},
                {L.w_dense_up,   L.s_dense_up,   dense_up,   5632u},
            };
            launch_mxfp8_gemv_multi(norm_fp8, norm_sc, ffn_segs, 2u, KIMI_HIDDEN, d_state, M, nullptr, st, weights_v7_repacked);
            launch_situ_quant(dense_gate, dense_up, dense_fp8, dense_sc, 5632u, d_state, M, st);
            Fp8Seg dn_seg = {L.w_dense_down, L.s_dense_down, proj_out, KIMI_HIDDEN};
            launch_mxfp8_gemv_multi(dense_fp8, dense_sc, &dn_seg, 1u, 5632u, d_state, M, nullptr, st, weights_v7_repacked);
            stages.cut(ProfileAcc::B_DENSE_FFN);
            if (rdma_enabled) {
                kimi_comm_v5_ar_bf16_fused_add_residual(&comm_mem, proj_out, prefix_ptr, M * KIMI_HIDDEN,
                                                        KIMI_HIDDEN, d_state ? &d_state->active_rows : nullptr,
                                                        COMM_V5_SLOT_MOE_SHARED_AR,
                                                        pf_next_attn_b ? pf_next_attn : nullptr, pf_next_attn_b, st);
            }
            if (!rdma_enabled) {
                launch_add_residual_bf16(prefix_ptr, rdma_enabled ? ar_out : proj_out, nullptr,
                                         KIMI_HIDDEN, d_state, M, st);
            }
            stages.cut(rdma_enabled ? ProfileAcc::B_COMM_MS : ProfileAcc::B_OTHER);
        } else {
            // v8: Run router + down_proj + c_dr BEFORE forking shared_k2 (zero SM preemption on c_dr!)
            if (tp6_sharded_moe_dense) {
                launch_router_bf16_local_topk16(norm_bf16, L.w_router, L.router_bias,
                                                L.router_offset, L.router_count,
                                                router_local_cands, router_scr, d_state, M, st);
                Fp8Seg dp_seg = {L.w_down_proj, L.s_down_proj, down_lat_local, L.down_count};
                launch_mxfp8_gemv_multi(norm_fp8, norm_sc, &dp_seg, 1u, KIMI_HIDDEN, d_state, M, nullptr, st, weights_v7_repacked);
                stages.cut(ProfileAcc::B_RTR_DOWN);
                const uint32_t pf_sh_b = (L.shared_gate_k2 && pf_cap > 0u)
                    ? std::min<uint32_t>(pf_cap, KIMI_SH_K2_PREFETCH_BYTES) : 0u;
                kimi_comm_v5_down_router_ag_fused_pf(
                    &comm_mem, &dr_desc, down_lat_local,
                    reinterpret_cast<const CommV5RouterCand*>(router_local_cands),
                    down_lat, nullptr, nullptr, topk_gates, topk_ids,
                    M, COMM_V5_SLOT_DOWN_ROUTER_AG,
                    pf_sh_b ? static_cast<const void*>(L.shared_gate_k2) : nullptr, pf_sh_b, st);
                stages.cut(ProfileAcc::B_COMM_DR);
            } else {
                launch_router_bf16_topk16(norm_bf16, L.w_router, L.router_bias,
                                          topk_ids, topk_gates, router_scr, d_state, M, st);
                Fp8Seg dp_seg = {L.w_down_proj, L.s_down_proj, down_lat, KIMI_ROUTED_HIDDEN};
                launch_mxfp8_gemv_multi(norm_fp8, norm_sc, &dp_seg, 1u, KIMI_HIDDEN, d_state, M, nullptr, st, weights_v7_repacked);
                stages.cut(ProfileAcc::B_RTR_DOWN);
            }
            record_moe_ffn_tail(L, l, st, M, max_groups, prefix_ptr, pf_next_attn, pf_next_attn_b, prof, stages.prev);
        }

        if (glp) glp->apply(l, prefix_ptr, M, d_state, st);
        if (has_dspark_loaded()) {
            record_dspark_taps(*this, l, prefix_ptr, M, opt_tap_ov, fc_sharded, w_fc_sl, s_fc_sl, fc_cnt, st);
            stages.cut(ProfileAcc::B_OTHER);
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
            if (attn_res_take_launch_error() != cudaSuccess) {
                if (rdma_enabled && comm) {
                    kimi_comm_v5_inject_error(comm, COMM_V5_ERR_STOPPED);
                }
                if (opt_tap_ov) {
                    (void)cudaStreamSynchronize(stream_side);
                }
                (void)cudaStreamSynchronize(st);
                return KIMI_FAST_ERR_CUDA;
            }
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
        stages.cut(ProfileAcc::B_LM_HEAD);
    }
    return KIMI_FAST_OK;
}


}  // namespace kimi
