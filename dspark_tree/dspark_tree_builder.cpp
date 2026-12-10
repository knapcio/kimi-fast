// dspark_tree_builder.cpp — GPU DSpark 5-Layer Orchestrator + Best-First Parent-Conditioned
// SpecTree Builder (1-pass & 2-pass Causal Beam-Tree) + 100% Lossless (KL = 0.0) Verifiers.
#include "kimi_dspark_tree.h"
#include "dspark_kernels.cuh"
#include "dspark_margin_math.cuh"
#include "dspark_passes.h"
#include "d2_sibling.h"
#include "deep_chain.hpp"
#if KIMI_DSPARK_CTX_WITH_TIP
#include "tip_window_copy.hpp"
#endif
#include "../include/kimi_loader.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
#include <numeric>
#include <queue>
#include <vector>

namespace kimi::dspark {

void fill_weights_from_loaded(
    const kimi::LoadedDSpark& loaded,
    const __nv_bfloat16* embed_tokens,
    const uint8_t* lm_head_w,
    const uint8_t* lm_head_s,
    uint32_t vocab_offset,
    uint32_t local_vocab,
    DSparkWeightsRef& out)
{
    std::memset(&out, 0, sizeof(out));
    out.local_q_heads  = loaded.local_q_heads  ? loaded.local_q_heads  : DSPARK_Q_HEADS;
    out.local_kv_heads = loaded.local_kv_heads ? loaded.local_kv_heads : DSPARK_KV_HEADS;
    out.local_inter    = loaded.local_inter    ? loaded.local_inter    : DSPARK_INTERMEDIATE;
    out.local_fc_in    = DSPARK_TAP_CONCAT;
    out.vocab_offset   = vocab_offset;
    out.local_vocab    = local_vocab ? local_vocab : DSPARK_VOCAB;
    out.full_vocab     = DSPARK_VOCAB;
    out.block_size     = loaded.block_size ? loaded.block_size : DSPARK_BLOCK_SIZE;
    out.mask_token_id  = loaded.mask_token_id ? loaded.mask_token_id : DSPARK_MASK_TOKEN;
    out.w_fc           = loaded.w_fc;
    out.s_fc           = loaded.s_fc;
    // A compacted head holds only the TP6 rows [fc_row0, fc_row0 + fc_rows); the caller sets the matching
    // fc_out_offset / fc_out_count and the sharded fc_allgather_fn (dspark_tree_init validates them).
    out.fc_rows_sliced = loaded.fc_sliced() ? 1u : 0u;
#if KIMI_DSPARK_FC_W6A8
    out.fc_w6          = loaded.fc_w6 ? 1u : 0u;
#endif
    out.hidden_norm    = loaded.hidden_norm;
    out.final_norm     = loaded.final_norm;
    out.conf_w         = loaded.conf_w;
    out.conf_b         = loaded.conf_b;
    out.markov_w1      = loaded.markov_w1;
    out.markov_w2      = loaded.markov_w2;
    out.embed_tokens   = embed_tokens;
    out.lm_head_w      = lm_head_w;
    out.lm_head_s      = lm_head_s;
    for (uint32_t l = 0; l < DSPARK_NUM_LAYERS; l++) {
        out.layers[l].input_ln = loaded.layers[l].input_ln;
        out.layers[l].post_ln  = loaded.layers[l].post_ln;
        out.layers[l].q_norm   = loaded.layers[l].q_norm;
        out.layers[l].k_norm   = loaded.layers[l].k_norm;
        out.layers[l].w_q      = loaded.layers[l].w_q;
        out.layers[l].s_q      = loaded.layers[l].s_q;
        out.layers[l].w_k      = loaded.layers[l].w_k;
        out.layers[l].s_k      = loaded.layers[l].s_k;
        out.layers[l].w_v      = loaded.layers[l].w_v;
        out.layers[l].s_v      = loaded.layers[l].s_v;
        out.layers[l].w_o      = loaded.layers[l].w_o;
        out.layers[l].s_o      = loaded.layers[l].s_o;
        out.layers[l].w_gate   = loaded.layers[l].w_gate;
        out.layers[l].s_gate   = loaded.layers[l].s_gate;
        out.layers[l].w_up     = loaded.layers[l].w_up;
        out.layers[l].s_up     = loaded.layers[l].s_up;
        out.layers[l].w_down   = loaded.layers[l].w_down;
        out.layers[l].s_down   = loaded.layers[l].s_down;
    }
}

namespace {

// Calibrates shortlist softmax probs q[0..K-1] against confidence_head output c in (0, 1].
// Guarantees P_hat(top1) == c and preserves calibrated non-top1 probabilities without top-8 tail blowup.
static void calibrate_probs(const float* raw_probs, uint32_t k, float conf,
                            bool use_conf, bool adaptive, float* out_cal) {
    if (k == 0u) return;
    if (!use_conf || !(conf > 0.0f && conf <= 1.0f)) {
        float s = 0.0f;
        for (uint32_t i = 0; i < k; i++) {
            out_cal[i] = std::max(0.0f, raw_probs[i]);
            s += out_cal[i];
        }
        if (s > 1.0f) {
            for (uint32_t i = 0; i < k; i++) out_cal[i] /= s;
        }
        return;
    }
    float p0_raw = std::max(raw_probs[0], 1e-6f);
    float c = std::min(std::max(conf, 1e-4f), 0.9999f);
    out_cal[0] = c;
    if (adaptive) {
        float rem_raw = std::max(1.0f - p0_raw, 1e-6f);
        float scale = std::min((1.0f - c) / rem_raw, c / p0_raw);
        for (uint32_t i = 1; i < k; i++) {
            out_cal[i] = std::max(0.0f, raw_probs[i]) * scale;
        }
        return;
    }
    float tail = 0.0f;
    for (uint32_t i = 1; i < k; i++) tail += std::max(0.0f, raw_probs[i]);
    if (tail > 1e-7f) {
        float scale = (1.0f - c) / tail;
        for (uint32_t i = 1; i < k; i++) {
            out_cal[i] = std::max(0.0f, raw_probs[i]) * scale;
        }
    } else {
        for (uint32_t i = 1; i < k; i++) out_cal[i] = 0.0f;
    }
}

static constexpr uint32_t MAX_TAP_CHUNK           = 64u;
static constexpr uint32_t MAX_BLK_ROWS            = DSPARK_MAX_TREE_NODES;  // 16 (supports 2*7 = 14)
static constexpr uint32_t MAX_BATCH_DSPARK_ROWS   = MAX_BLK_ROWS;           // 16
static constexpr uint32_t MAX_MK_QUERIES          = 32u;

// dspark_passes.h: with two passes, pass 1 replays the single-pass graph and its tree stands unless pass 2 runs.
static constexpr bool kPass1Graph = KIMI_SPEC_PASSES == 2;

static inline bool pass2_root_in_band(float root_top1) {
    return !KIMI_SPEC_PASS2_BANDED ||
           (root_top1 >= KIMI_SPEC_PASS2_BAND_LO * 1e-3f && root_top1 <= KIMI_SPEC_PASS2_BAND_HI * 1e-3f);
}

}  // namespace

}  // namespace kimi::dspark

// ============================================================================
// Context Struct Holding GPU Scratch, Sliding-Window KV Cache, & Pinned Staging
// ============================================================================
struct SingleDraftResult {
    DSparkDraftTree tree;
#if KIMI_TREE_D2_SIBLING
    uint32_t sibling_plus_one;
#endif
};

struct DSparkTreeCtx {
#if KIMI_TREE_D2_SIBLING
    bool reserve_d2_sibling = true;
#endif
    DSparkWeightsRef w{};
#if KIMI_TREE_DEEP_CHAIN
    bool continuation_taps = false;
#endif
    uint32_t max_kv_len = DSPARK_SLIDING_WINDOW;
    uint32_t kv_committed = 0u;
    uint32_t kv_min_pos = 0u;
    uint32_t q_dim = DSPARK_Q_DIM;
    uint32_t kv_dim = DSPARK_KV_DIM;
    uint32_t inter_dim = DSPARK_INTERMEDIATE;
    uint32_t fc_in = DSPARK_TAP_CONCAT;
    uint32_t local_vocab = DSPARK_VOCAB;

    // Sliding-window KV cache: 5 layers x [max_kv_len, local_kv_heads, 64] BF16
    __nv_bfloat16* d_k_cache[DSPARK_NUM_LAYERS] = {};
    __nv_bfloat16* d_v_cache[DSPARK_NUM_LAYERS] = {};

#if KIMI_DSPARK_CTX_WITH_TIP
    kimi::dspark::TipDirectory tip_directory;
    kimi::dspark::TipRange resident;
    __nv_bfloat16* tip_storage = nullptr;
    size_t tip_elems() const { return size_t(2 * DSPARK_NUM_LAYERS) * DSPARK_SLIDING_WINDOW * kv_dim; }
#endif

    void record_ingest(uint32_t start, uint32_t end) {
#if KIMI_DSPARK_CTX_WITH_TIP
        resident.wrote(start, end, max_kv_len);
#else
        (void)start;
#endif
        kv_committed = end;
    }

    // Device scratch buffers
    uint8_t*       d_tap_q = nullptr;       // [MAX_TAP_CHUNK, fc_in]
    uint8_t*       d_tap_s = nullptr;       // [MAX_TAP_CHUNK, fc_in/32]
    __nv_bfloat16* d_ctx_bf16 = nullptr;    // [MAX_TAP_CHUNK, 7168]
    uint8_t*       d_ctx_q = nullptr;       // [MAX_TAP_CHUNK, 7168]
    uint8_t*       d_ctx_s = nullptr;       // [MAX_TAP_CHUNK, 224]
    __nv_bfloat16* d_k_ctx_tmp = nullptr;   // [MAX_TAP_CHUNK, kv_dim]
    __nv_bfloat16* d_v_ctx_tmp = nullptr;   // [MAX_TAP_CHUNK, kv_dim]
    uint32_t*      d_ctx_pos = nullptr;     // [MAX_TAP_CHUNK]

    __nv_bfloat16* d_x = nullptr;           // [MAX_BLK_ROWS, 7168]
    __nv_bfloat16* d_x_norm = nullptr;      // [MAX_BLK_ROWS, 7168]
    uint8_t*       d_x_q = nullptr;         // [MAX_BLK_ROWS, 7168]
    uint8_t*       d_x_s = nullptr;         // [MAX_BLK_ROWS, 224]
    __nv_bfloat16* d_q = nullptr;           // [MAX_BLK_ROWS, q_dim]
    __nv_bfloat16* d_k_blk = nullptr;       // [MAX_BLK_ROWS, kv_dim]
    __nv_bfloat16* d_v_blk = nullptr;       // [MAX_BLK_ROWS, kv_dim]
    uint8_t*       d_attn_q = nullptr;      // [MAX_BLK_ROWS, q_dim]
    uint8_t*       d_attn_s = nullptr;      // [MAX_BLK_ROWS, q_dim/32]
    __nv_bfloat16* d_gate = nullptr;        // [MAX_BLK_ROWS, inter_dim]
    __nv_bfloat16* d_up = nullptr;          // [MAX_BLK_ROWS, inter_dim]
    uint8_t*       d_mlp_q = nullptr;       // [MAX_BLK_ROWS, inter_dim]
    uint8_t*       d_mlp_s = nullptr;       // [MAX_BLK_ROWS, inter_dim/32]
    __nv_bfloat16* d_tp_tmp = nullptr;      // [MAX_BLK_ROWS, 7168] (for TP>1 allreduce)
    uint32_t*      d_blk_toks = nullptr;    // [MAX_BLK_ROWS]
    uint32_t*      d_blk_pos = nullptr;     // [MAX_BLK_ROWS]

    uint8_t*       d_layer_arena = nullptr; // Draft-only W6 layer weights + per-layer norm copies
    bool           layers_w6 = false;       // Layer GEMMs read d_layer_arena (draft_w6a8_layers)
#if KIMI_DSPARK_STEP_VARIANTS
    uint32_t       step_variants = DSPARK_STEP_KV_ONE_CALL | DSPARK_STEP_GQA_TILED | DSPARK_STEP_EPILOGUE;
#endif
#if KIMI_DSPARK_GQA_TILED == 2
    float*         d_gqa_partials = nullptr;  // [MAX_BLK_ROWS, q_heads, splits, 66] split partials
    uint32_t*      d_gqa_counters = nullptr;  // [MAX_BLK_ROWS, q_heads] split arrival counters (kept zero)
#endif

    uint4*         draft_weights = nullptr;
    uint16_t*      draft_params = nullptr;
    int8_t*        draft_act = nullptr;
    float2*        draft_factors = nullptr;
    __nv_bfloat16* d_logits = nullptr;      // [MAX_BLK_ROWS, local_vocab]
    uint32_t*      d_st1_ids = nullptr;     // [MAX_BLK_ROWS, 64 * 16]
    float*         d_st1_vals = nullptr;    // [MAX_BLK_ROWS, 64 * 16]
    float*         d_st1_max = nullptr;     // [MAX_BLK_ROWS, 64]
    float*         d_st1_sum = nullptr;     // [MAX_BLK_ROWS, 64]
    uint32_t*      d_short_ids = nullptr;   // [MAX_BLK_ROWS, 256]
    float*         d_short_vals = nullptr;  // [MAX_BLK_ROWS, 256]
    float*         d_short_lse = nullptr;   // [MAX_BLK_ROWS]
    float*         d_base_conf = nullptr;   // [MAX_BLK_ROWS]

    kimi::dspark::MarkovQuery* d_mk_q = nullptr;  // [MAX_MK_QUERIES]
    uint32_t*      d_mk_ids = nullptr;            // [MAX_MK_QUERIES, 8]
    float*         d_mk_logits = nullptr;         // [MAX_MK_QUERIES, 8]
    float*         d_mk_probs = nullptr;          // [MAX_MK_QUERIES, 8]
    float*         d_mk_conf = nullptr;           // [MAX_MK_QUERIES]
    SingleDraftResult* d_out_tree = nullptr;        // [1] GPU Best-First SpecTree output
    kimi::dspark::DSparkGraphState* d_gstate = nullptr;  // [1] dynamic per-step graph params

    // Pinned host staging (zero page-fault overhead!)
    uint32_t*      h_blk_toks = nullptr;
    uint32_t*      h_blk_pos = nullptr;
    uint32_t*      h_ctx_pos = nullptr;
    kimi::dspark::MarkovQuery* h_mk_q = nullptr;
    uint32_t*      h_mk_ids = nullptr;
    float*         h_mk_logits = nullptr;
    float*         h_mk_probs = nullptr;
    float*         h_mk_conf = nullptr;
    SingleDraftResult* h_out_tree = nullptr;
    kimi::dspark::DSparkGraphState* h_gstate = nullptr;

    // Lazy multi-sequence KV pool + batched 1-pass staging (0 B when unused)
    uint32_t       multi_num_slots = 0u;
    uint32_t       multi_kv_window = 0u;
    uint32_t       multi_slot_kv_min[DSPARK_MULTI_KV_SLOTS]    = {};
    uint32_t       multi_slot_valid_end[DSPARK_MULTI_KV_SLOTS] = {};
    __nv_bfloat16* d_slot_k_slab   = nullptr;  // [multi_num_slots, 5, multi_kv_window, local_kv_heads, 64]
    __nv_bfloat16* d_slot_v_slab   = nullptr;
    kimi::dspark::DSparkBatchMeta* d_batch_meta      = nullptr;
    kimi::dspark::DSparkBatchMeta* h_batch_meta      = nullptr;
    DSparkDraftTree*               d_batch_out_trees = nullptr;  // [DSPARK_MULTI_MAX_SLOTS]
    DSparkDraftTree*               h_batch_out_trees = nullptr;  // [DSPARK_MULTI_MAX_SLOTS]

    // CUDA events for microsecond per-stage profiling
    cudaEvent_t ev[7] = {};
    bool events_ok = false;

    // Warm-started 6-parameter Damped Newton-IRLS acceptance estimator (rank-identical, lossless)
    DSparkAcceptanceEstimator acceptance_est{};
    bool margin_irls_enabled = false;
    bool turbo = false;

    struct GraphEntry {
        uint32_t rows, requests, taps;
        bool projected;
        cudaGraphExec_t exec;
    };
    struct GraphCache {
        std::vector<GraphEntry> entries;
        uint64_t captures = 0, replays = 0;
        void clear() {
            for (auto& entry : entries) cudaGraphExecDestroy(entry.exec);
            entries.clear();
        }
    };
    GraphCache single_graphs, batch_graphs;
    void release() {
#if KIMI_DSPARK_CTX_WITH_TIP
        if (tip_storage) cudaFree(tip_storage);
#endif
        single_graphs.clear();
        batch_graphs.clear();
        for (uint32_t l = 0; l < DSPARK_NUM_LAYERS; l++) {
            if (d_k_cache[l]) { cudaFree(d_k_cache[l]); d_k_cache[l] = nullptr; }
            if (d_v_cache[l]) { cudaFree(d_v_cache[l]); d_v_cache[l] = nullptr; }
        }
        auto dfree = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        auto hfree = [](auto*& p) { if (p) { cudaFreeHost(p); p = nullptr; } };
        dfree(d_tap_q); dfree(d_tap_s); dfree(d_ctx_bf16); dfree(d_ctx_q); dfree(d_ctx_s);
        dfree(d_k_ctx_tmp); dfree(d_v_ctx_tmp); dfree(d_ctx_pos);
        dfree(d_x); dfree(d_x_norm); dfree(d_x_q); dfree(d_x_s);
        dfree(d_q); dfree(d_k_blk); dfree(d_v_blk); dfree(d_attn_q); dfree(d_attn_s);
        dfree(d_gate); dfree(d_up); dfree(d_mlp_q); dfree(d_mlp_s); dfree(d_tp_tmp);
        dfree(d_blk_toks); dfree(d_blk_pos);
        dfree(d_layer_arena);
        layers_w6 = false;
#if KIMI_DSPARK_GQA_TILED == 2
        dfree(d_gqa_partials); dfree(d_gqa_counters);
#endif
        dfree(draft_weights); dfree(draft_params); dfree(draft_act); dfree(draft_factors);
        dfree(d_logits); dfree(d_st1_ids); dfree(d_st1_vals); dfree(d_st1_max); dfree(d_st1_sum);
        dfree(d_short_ids); dfree(d_short_vals); dfree(d_short_lse); dfree(d_base_conf);
        dfree(d_mk_q); dfree(d_mk_ids); dfree(d_mk_logits); dfree(d_mk_probs); dfree(d_mk_conf);
        dfree(d_out_tree); dfree(d_gstate);
        hfree(h_blk_toks); hfree(h_blk_pos); hfree(h_ctx_pos);
        hfree(h_mk_q); hfree(h_mk_ids); hfree(h_mk_logits); hfree(h_mk_probs); hfree(h_mk_conf);
        hfree(h_out_tree); hfree(h_gstate);
        dfree(d_slot_k_slab); dfree(d_slot_v_slab);
        dfree(d_batch_meta);  dfree(d_batch_out_trees);
        hfree(h_batch_meta);  hfree(h_batch_out_trees);
        multi_num_slots = 0u;
        multi_kv_window = 0u;
        if (events_ok) {
            for (int i = 0; i < 7; i++) if (ev[i]) { cudaEventDestroy(ev[i]); ev[i] = nullptr; }
            events_ok = false;
        }
    }
};

// Rank-local health check: free on the happy path, fail-closed (peers wake) on any local error.
static KimiFastStatus check_draft(const DSparkTreeCtx* ctx, KimiFastStatus status) {
    return ctx->w.check_draft_status ? ctx->w.check_draft_status(ctx->w.agree_batch_launch_user, status) : status;
}

static void fill_margin_irls_params(const DSparkTreeCtx* ctx, const DSparkAcceptanceEstimator* est,
                                    kimi::dspark::GpuTreeBuildParams& gp) {
    gp.root_top1_tok = 0xFFFFFFFFu;
    gp.root_margin   = 0.0f;
    gp.root_feature  = 0.0f;
    gp.root_cal_prob = -1.0f;
    if (ctx && ctx->margin_irls_enabled && gp.use_conf && !(gp.gumbel_temp > 0.0f)) {
        const DSparkAcceptanceEstimator& e = est ? *est : ctx->acceptance_est;
        gp.use_margin_irls = 1u;
        gp.irls_slope      = e.slope;
        for (uint32_t k = 0u; k < DSPARK_IRLS_NUM_BINS; k++) {
            gp.irls_intercepts[k] = e.intercepts[k];
        }
    } else {
        gp.use_margin_irls = 0u;
        gp.irls_slope      = DSPARK_WARM_HEAD_SLOPE;
        for (uint32_t k = 0u; k < DSPARK_IRLS_NUM_BINS; k++) gp.irls_intercepts[k] = 0.0f;
    }
}

// Layer GEMMs (q/k/v/o/gate/up/down) read the context's W6 tiles once draft_w6a8_layers converted them.
static void layer_gemv(const DSparkTreeCtx* ctx, const uint8_t* xq, const uint8_t* xs,
                       const kimi::dspark::Mxfp8Seg* segs, uint32_t num_segs, uint32_t M, uint32_t K,
                       cudaStream_t stream) {
    if (ctx->layers_w6) kimi::dspark::launch_dspark_w6a8_gemv(xq, xs, segs, num_segs, M, K, stream);
    else                kimi::dspark::launch_dspark_mxfp8_gemv(xq, xs, segs, num_segs, M, K, stream);
}

// The compile-time step variants a context runs (dspark_step_variants.h; the test hooks may clear them).
static inline bool step_variant(const DSparkTreeCtx* ctx, uint32_t bit) {
#if KIMI_DSPARK_STEP_VARIANTS
    return (ctx->step_variants & bit) != 0u;
#else
    (void)ctx;
    (void)bit;
    return false;
#endif
}

// KIMI_DSPARK_KV_ONE_CALL: when the num_ctx new context rows and the M_blk block rows fit one 16-row GEMV tile, the
// context rows are quantized into d_x_q / d_x_s rows [M_blk, M_blk + num_ctx) and ride in the block's fused Q/K/V
// launch (their Q rows land unused in d_q). Producers and run_dspark_backbone use the same predicate.
static inline bool kv_one_call(const DSparkTreeCtx* ctx, uint32_t num_ctx, uint32_t M_blk) {
    return KIMI_DSPARK_KV_ONE_CALL && step_variant(ctx, DSPARK_STEP_KV_ONE_CALL) && num_ctx > 0u &&
           M_blk + num_ctx <= kimi::dspark::MAX_BLK_ROWS;
}
struct CtxRows {
    uint8_t* q;
    uint8_t* s;
};
static inline CtxRows ctx_rows(const DSparkTreeCtx* ctx, uint32_t num_ctx, uint32_t M_blk) {
    if (!kv_one_call(ctx, num_ctx, M_blk)) return {ctx->d_ctx_q, ctx->d_ctx_s};
    return {ctx->d_x_q + uint64_t(M_blk) * DSPARK_HIDDEN, ctx->d_x_s + uint64_t(M_blk) * (DSPARK_HIDDEN >> 5u)};
}

static void launch_gqa(const DSparkTreeCtx* ctx, uint32_t l, const uint32_t* positions, uint32_t ctx_kv_len,
                       uint32_t num_branches, uint32_t branch_len, cudaStream_t stream,
                       const kimi::dspark::DSparkGraphState* state) {
    using namespace kimi::dspark;
#if KIMI_DSPARK_GQA_TILED
    if (step_variant(ctx, DSPARK_STEP_GQA_TILED)) {
#if KIMI_DSPARK_GQA_TILED == 2
        float* partials = ctx->d_gqa_partials;
        uint32_t* counters = ctx->d_gqa_counters;
#else
        float* partials = nullptr;
        uint32_t* counters = nullptr;
#endif
        launch_dspark_gqa_tiled_quant(
            ctx->d_q, ctx->d_k_blk, ctx->d_v_blk, ctx->d_k_cache[l], ctx->d_v_cache[l],
            positions, ctx_kv_len, ctx->max_kv_len, num_branches, branch_len,
            ctx->w.local_q_heads, ctx->w.local_kv_heads, ctx->d_attn_q, ctx->d_attn_s, stream, ctx->kv_min_pos,
            state ? &state->kv_len : nullptr, state ? &state->kv_min_pos : nullptr, partials, counters);
        return;
    }
#endif
    launch_dspark_gqa_causal_quant(
        ctx->d_q, ctx->d_k_blk, ctx->d_v_blk,
        ctx->d_k_cache[l], ctx->d_v_cache[l],
        positions, ctx_kv_len, ctx->max_kv_len,
        num_branches, branch_len,
        ctx->w.local_q_heads, ctx->w.local_kv_heads,
        ctx->d_attn_q, ctx->d_attn_s, stream, ctx->kv_min_pos,
        state ? &state->kv_len : nullptr, state ? &state->kv_min_pos : nullptr);
}

// TP residual epilogue after an o_proj / down_proj all-reduce: x += tmp, then RMSNorm(x, norm) -> x_q / x_s (and
// out_bf16). Returns false when the variant is off: the caller then runs the residual add alone and its own norm.
static bool fused_residual_norm(const DSparkTreeCtx* ctx, uint32_t rows, const __nv_bfloat16* norm,
                                __nv_bfloat16* out_bf16, cudaStream_t stream) {
#if KIMI_DSPARK_EPILOGUE_FUSED
    if (step_variant(ctx, DSPARK_STEP_EPILOGUE)) {
        kimi::dspark::launch_dspark_add_rmsnorm_quant(ctx->d_x, ctx->d_tp_tmp, norm, out_bf16, ctx->d_x_q,
                                                      ctx->d_x_s, rows, DSPARK_HIDDEN, stream);
        return true;
    }
#else
    (void)ctx; (void)rows; (void)norm; (void)out_bf16; (void)stream;
#endif
    return false;
}

static cudaGraphExec_t find_draft_graph(const DSparkTreeCtx::GraphCache& cache,
                                        const DSparkTreeCtx::GraphEntry& key) {
    for (const auto& entry : cache.entries) {
        if (entry.rows == key.rows && entry.requests == key.requests && entry.taps == key.taps &&
            entry.projected == key.projected) return entry.exec;
    }
    return nullptr;
}

// Only a cache miss votes. Entries are inserted only after a unanimous vote and evicted FIFO,
// and the key and graph eligibility come from rank-uniform inputs, so every rank holds the same
// cache and all ranks hit together. A hit replays without the host vote; a rank that cannot
// replay a hit must fail closed because its peers are already running the graph, not voting.
// Rank-local capture only records work. No rank submits a collective until the vote completes.
template<class Record>
static KimiFastStatus launch_draft_graph(DSparkTreeCtx* ctx, DSparkTreeCtx::GraphCache& cache,
                                         DSparkTreeCtx::GraphEntry key, KimiFastStatus status,
                                         cudaStream_t stream, Record record, bool allow_graph = true) {
    const bool callbacks = ctx->w.fc_allgather_fn || ctx->w.allreduce_fn || ctx->w.shortlist_merge_fn;
    uint8_t use_graph = allow_graph && stream && stream != cudaStreamLegacy && stream != cudaStreamPerThread &&
                        (!callbacks || (ctx->w.callbacks_graph_safe && ctx->w.agree_batch_launch && ctx->w.check_draft_status));
#if KIMI_TREE_DEEP_CHAIN
    const bool eager_on_miss = &cache == &ctx->single_graphs && ctx->continuation_taps;
    if (&cache == &ctx->single_graphs) ctx->continuation_taps = false;
#endif
    cudaGraphExec_t exec = use_graph ? find_draft_graph(cache, key) : nullptr;
    if (exec) {
        if (status != KIMI_FAST_OK) {
            status = check_draft(ctx, status);
            cudaStreamSynchronize(stream);  // Pinned staging may be reused on retry.
            return status;
        }
        status = check_draft(ctx, cudaGraphLaunch(exec, stream) == cudaSuccess ? KIMI_FAST_OK : KIMI_FAST_ERR_CUDA);
        if (status == KIMI_FAST_OK) ++cache.replays;
        return status;
    }
#if KIMI_TREE_DEEP_CHAIN
    if (eager_on_miss) use_graph = 0u;
#endif
    cudaGraphExec_t cold = nullptr;
    if (status == KIMI_FAST_OK && use_graph) {
        try {
            cache.entries.reserve(16);
        } catch (const std::bad_alloc&) {
            status = KIMI_FAST_ERR_OOM;
        }
        if (status == KIMI_FAST_OK) {
            cudaGraph_t graph = nullptr;
            if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed) != cudaSuccess) {
                status = KIMI_FAST_ERR_CUDA;
            } else {
                status = record();
                const auto end = cudaStreamEndCapture(stream, &graph);
                if (status == KIMI_FAST_OK && (end != cudaSuccess || !graph ||
                    cudaGraphInstantiate(&cold, graph, 0) != cudaSuccess)) status = KIMI_FAST_ERR_CUDA;
                if (graph) cudaGraphDestroy(graph);
            }
        }
    }
    if (ctx->w.agree_batch_launch)
        status = ctx->w.agree_batch_launch(ctx->w.agree_batch_launch_user, status, &use_graph);
    if (status != KIMI_FAST_OK || !use_graph) {
        if (cold) cudaGraphExecDestroy(cold);
        if (status == KIMI_FAST_OK) {
            // Eager callbacks may fail on one rank only; peers must not wait on the missing collective.
            status = record();
            return status == KIMI_FAST_OK ? status : check_draft(ctx, status);
        }
        cudaStreamSynchronize(stream);  // Pinned staging may be reused on retry.
        return status;
    }
    if (!cold) {
        // Unanimous graph vote without a local capture cannot happen; fail closed if it does.
        return check_draft(ctx, KIMI_FAST_ERR_CUDA);
    }
    if (cache.entries.size() == 16) {
        cudaGraphExecDestroy(cache.entries.front().exec);
        cache.entries.erase(cache.entries.begin());
    }
    key.exec = cold;
    cache.entries.push_back(key);
    ++cache.captures;
    return check_draft(ctx, cudaGraphLaunch(cold, stream) == cudaSuccess ? KIMI_FAST_OK : KIMI_FAST_ERR_CUDA);
}

// Runs the draft backbone and computes the shortlist for each block row.
static KimiFastStatus run_dspark_backbone(
    DSparkTreeCtx* ctx,
    uint32_t num_ctx,
    uint32_t ctx_start_pos,
    uint32_t ctx_kv_len_after,
    const uint32_t* blk_toks_host,
    const uint32_t* blk_pos_host,
    uint32_t num_branches,
    uint32_t branch_len,
    bool record_events,
    cudaStream_t stream,
    const kimi::dspark::DSparkGraphState* state = nullptr
#if KIMI_TREE_DEEP_CHAIN
    , uint32_t first_output = 0u
#endif
    )
{
    using namespace kimi::dspark;
    uint32_t M_blk = num_branches * branch_len;
    if (M_blk == 0u || M_blk > MAX_BLK_ROWS) return KIMI_FAST_ERR_INVALID_ARG;
#if KIMI_TREE_DEEP_CHAIN
    if (first_output >= M_blk) return KIMI_FAST_ERR_INVALID_ARG;
    const uint32_t out_rows = M_blk - first_output;
#else
    const uint32_t out_rows = M_blk;
#endif

    const auto* positions = state ? state->blk_pos : ctx->d_blk_pos;
    if (!state) {
        std::memcpy(ctx->h_blk_toks, blk_toks_host, M_blk * sizeof(uint32_t));
        std::memcpy(ctx->h_blk_pos,  blk_pos_host,  M_blk * sizeof(uint32_t));
#if KIMI_TREE_DEEP_CHAIN
        if (cudaMemcpyAsync(ctx->d_blk_toks, ctx->h_blk_toks, M_blk * sizeof(uint32_t), cudaMemcpyHostToDevice, stream) != cudaSuccess ||
            cudaMemcpyAsync(ctx->d_blk_pos, ctx->h_blk_pos, M_blk * sizeof(uint32_t), cudaMemcpyHostToDevice, stream) != cudaSuccess)
            return KIMI_FAST_ERR_CUDA;
#else
        cudaMemcpyAsync(ctx->d_blk_toks, ctx->h_blk_toks, M_blk * sizeof(uint32_t), cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(ctx->d_blk_pos,  ctx->h_blk_pos,  M_blk * sizeof(uint32_t), cudaMemcpyHostToDevice, stream);
#endif
    }

    // Embed lookup for block tokens -> d_x [M_blk, 7168] BF16
    launch_dspark_embed_gather(ctx->w.embed_tokens, state ? state->blk_toks : ctx->d_blk_toks, ctx->d_x, M_blk, stream);

    bool use_tp = (ctx->w.allreduce_fn != nullptr);
    // Context rows in the block's Q/K/V launch (KIMI_DSPARK_KV_ONE_CALL): already quantized into d_x_q rows
    // [M_blk, M_blk + num_ctx); their K / V land in d_k_blk / d_v_blk rows [M_blk, M_blk + num_ctx).
    const bool kv_one = kv_one_call(ctx, num_ctx, M_blk);
    // d_x_q / d_x_s already hold the next norm of d_x (the fused TP residual epilogue produced them).
    bool x_q_ready = false;

    // 5 Qwen3 Transformer Layers
    for (uint32_t l = 0; l < DSPARK_NUM_LAYERS; l++) {
        const auto& L = ctx->w.layers[l];

        // 1) Context K, V projection + QK-norm + RoPE + sliding-window KV cache append
        if (num_ctx > 0u && !kv_one) {
            Mxfp8Seg kv_segs[2] = {
                {L.w_k, L.s_k, ctx->d_k_ctx_tmp, ctx->kv_dim, 0u},
                {L.w_v, L.s_v, ctx->d_v_ctx_tmp, ctx->kv_dim, 0u}
            };
            layer_gemv(ctx, ctx->d_ctx_q, ctx->d_ctx_s, kv_segs, 2u, num_ctx, DSPARK_HIDDEN, stream);
            launch_dspark_qk_norm_rope(
                ctx->d_k_ctx_tmp, L.k_norm, nullptr,
                num_ctx, ctx->w.local_kv_heads,
                ctx->d_k_cache[l], ctx->d_v_ctx_tmp, ctx->d_v_cache[l],
                ctx->max_kv_len, stream, ctx_start_pos, state ? &state->ctx_pos0 : nullptr);
        }

        // 2) Input RMSNorm + MXFP8 act_quant -> fused Q + K_blk + V_blk GEMV
        if (!x_q_ready) {
            launch_dspark_rmsnorm_quant(ctx->d_x, L.input_ln, nullptr, ctx->d_x_q, ctx->d_x_s,
                                        M_blk, DSPARK_HIDDEN, stream);
        }
        Mxfp8Seg qkv_segs[3] = {
            {L.w_q, L.s_q, ctx->d_q,     ctx->q_dim,  0u},
            {L.w_k, L.s_k, ctx->d_k_blk, ctx->kv_dim, 0u},
            {L.w_v, L.s_v, ctx->d_v_blk, ctx->kv_dim, 0u}
        };
        layer_gemv(ctx, ctx->d_x_q, ctx->d_x_s, qkv_segs, 3u, kv_one ? M_blk + num_ctx : M_blk, DSPARK_HIDDEN,
                   stream);
        if (kv_one) {
            launch_dspark_qk_norm_rope(
                ctx->d_k_blk + uint64_t(M_blk) * ctx->kv_dim, L.k_norm, nullptr,
                num_ctx, ctx->w.local_kv_heads,
                ctx->d_k_cache[l], ctx->d_v_blk + uint64_t(M_blk) * ctx->kv_dim, ctx->d_v_cache[l],
                ctx->max_kv_len, stream, ctx_start_pos, state ? &state->ctx_pos0 : nullptr);
        }

        // 3) Per-head QK-RMSNorm + RoPE on Q and ephemeral K_blk
        launch_dspark_qk_norm_rope(
            ctx->d_q, L.q_norm, positions, M_blk, ctx->w.local_q_heads,
            nullptr, nullptr, nullptr, 0u, stream);
        launch_dspark_qk_norm_rope(
            ctx->d_k_blk, L.k_norm, positions, M_blk, ctx->w.local_kv_heads,
            nullptr, nullptr, nullptr, 0u, stream);

        // 4) Causal Sliding-Window GQA + fused MXFP8 act_quant for o_proj
        launch_gqa(ctx, l, positions, ctx_kv_len_after, num_branches, branch_len, stream, state);

        // 5) o_proj + residual add (with optional TP AllReduce hook)
        bool post_ready = false;
        if (!use_tp) {
            Mxfp8Seg o_seg = {L.w_o, L.s_o, ctx->d_x, DSPARK_HIDDEN, 1u};
            layer_gemv(ctx, ctx->d_attn_q, ctx->d_attn_s, &o_seg, 1u, M_blk, ctx->q_dim, stream);
        } else {
            Mxfp8Seg o_seg = {L.w_o, L.s_o, ctx->d_tp_tmp, DSPARK_HIDDEN, 0u};
            layer_gemv(ctx, ctx->d_attn_q, ctx->d_attn_s, &o_seg, 1u, M_blk, ctx->q_dim, stream);
            int rc = ctx->w.allreduce_fn(ctx->w.allreduce_user, ctx->d_tp_tmp, M_blk, DSPARK_HIDDEN, stream);
            if (rc != 0) return KIMI_FAST_ERR_RDMA;
            post_ready = fused_residual_norm(ctx, M_blk, L.post_ln, nullptr, stream);
            if (!post_ready) launch_dspark_add_residual(ctx->d_x, ctx->d_tp_tmp, M_blk, DSPARK_HIDDEN, stream);
        }

        // 6) Post-Attention RMSNorm -> fused Gate + Up GEMV -> SwiGLU + quant -> Down + residual
        if (!post_ready) {
            launch_dspark_rmsnorm_quant(ctx->d_x, L.post_ln, nullptr, ctx->d_x_q, ctx->d_x_s,
                                        M_blk, DSPARK_HIDDEN, stream);
        }
        Mxfp8Seg mlp1[2] = {
            {L.w_gate, L.s_gate, ctx->d_gate, ctx->inter_dim, 0u},
            {L.w_up,   L.s_up,   ctx->d_up,   ctx->inter_dim, 0u}
        };
        layer_gemv(ctx, ctx->d_x_q, ctx->d_x_s, mlp1, 2u, M_blk, DSPARK_HIDDEN, stream);
        launch_dspark_swiglu_quant(ctx->d_gate, ctx->d_up, ctx->d_mlp_q, ctx->d_mlp_s,
                                   M_blk, ctx->inter_dim, stream);
        x_q_ready = false;
        if (!use_tp) {
            Mxfp8Seg d_seg = {L.w_down, L.s_down, ctx->d_x, DSPARK_HIDDEN, 1u};
            layer_gemv(ctx, ctx->d_mlp_q, ctx->d_mlp_s, &d_seg, 1u, M_blk, ctx->inter_dim, stream);
        } else {
            Mxfp8Seg d_seg = {L.w_down, L.s_down, ctx->d_tp_tmp, DSPARK_HIDDEN, 0u};
            layer_gemv(ctx, ctx->d_mlp_q, ctx->d_mlp_s, &d_seg, 1u, M_blk, ctx->inter_dim, stream);
            int rc = ctx->w.allreduce_fn(ctx->w.allreduce_user, ctx->d_tp_tmp, M_blk, DSPARK_HIDDEN, stream);
            if (rc != 0) return KIMI_FAST_ERR_RDMA;
            // The next norm: the next layer's input norm, or the final norm (with its BF16 output) after layer 4.
            const bool last = l + 1u == DSPARK_NUM_LAYERS;
            x_q_ready = fused_residual_norm(ctx, M_blk, last ? ctx->w.final_norm : ctx->w.layers[l + 1u].input_ln,
                                            last ? ctx->d_x_norm : nullptr, stream);
            if (!x_q_ready) launch_dspark_add_residual(ctx->d_x, ctx->d_tp_tmp, M_blk, DSPARK_HIDDEN, stream);
        }
    }

    const __nv_bfloat16* x_out_in  = ctx->d_x;
    __nv_bfloat16* x_norm_dst      = ctx->d_x_norm;
    auto* head_q = ctx->d_x_q;
    auto* head_s = ctx->d_x_s;
#if KIMI_TREE_DEEP_CHAIN
    x_out_in += uint64_t(first_output) * DSPARK_HIDDEN;
    x_norm_dst += uint64_t(first_output) * DSPARK_HIDDEN;
    head_q += uint64_t(first_output) * DSPARK_HIDDEN;
    head_s += uint64_t(first_output) * (DSPARK_HIDDEN / 32u);
#endif
    uint32_t*      short_ids_dst   = ctx->d_short_ids;
    float*         short_vals_dst  = ctx->d_short_vals;
    float*         short_lse_dst   = ctx->d_short_lse;
    float*         base_conf_dst   = ctx->d_base_conf;

    // Final RMSNorm -> x_norm_dst (for conf_head & TTT) + d_x_q/d_x_s (for lm_head)
    if (!x_q_ready) {
        launch_dspark_rmsnorm_quant(x_out_in, ctx->w.final_norm, x_norm_dst,
                                    head_q, head_s, out_rows, DSPARK_HIDDEN, stream);
    }
    if (record_events && ctx->events_ok) cudaEventRecord(ctx->ev[2], stream);

    // Draft-only INT4 GEMV -> [out_rows, local_vocab] BF16
    launch_draft_int4_head(ctx->draft_weights, ctx->draft_params, head_q, head_s,
                           ctx->draft_act, ctx->draft_factors, ctx->d_logits, out_rows, ctx->local_vocab, stream);
    if (record_events && ctx->events_ok) cudaEventRecord(ctx->ev[3], stream);

    // Exact 2-stage Top-256 shortlist + full-vocab LSE + optional TP6 global shortlist merge
    launch_dspark_vocab_top256(
        ctx->d_logits, out_rows, ctx->w.vocab_offset, ctx->local_vocab,
        ctx->d_st1_ids, ctx->d_st1_vals, ctx->d_st1_max, ctx->d_st1_sum,
        short_ids_dst, short_vals_dst, short_lse_dst, stream);
    if (ctx->w.shortlist_merge_fn) {
        int mrc = ctx->w.shortlist_merge_fn(ctx->w.shortlist_merge_user,
                                            short_ids_dst, short_vals_dst,
                                            short_lse_dst, out_rows, stream);
        if (mrc != 0) return KIMI_FAST_ERR_RDMA;
    }

    if (ctx->w.conf_w) {
        launch_dspark_conf_base(x_norm_dst, ctx->w.conf_w, ctx->w.conf_b,
                                base_conf_dst, out_rows, stream);
    }
    if (record_events && ctx->events_ok) cudaEventRecord(ctx->ev[4], stream);
    return KIMI_FAST_OK;
}

// Evaluates a batch of (step_idx, parent_tok) Markov+Conf queries on GPU and reads back Top-8.
static KimiFastStatus eval_markov_queries(
    DSparkTreeCtx* ctx,
    const kimi::dspark::MarkovQuery* queries,
    uint32_t nq,
    cudaStream_t stream)
{
    using namespace kimi::dspark;
    if (nq == 0u) return KIMI_FAST_OK;
    if (nq > MAX_MK_QUERIES) return KIMI_FAST_ERR_INVALID_ARG;
    std::memcpy(ctx->h_mk_q, queries, nq * sizeof(MarkovQuery));
    // Every submission is checked: a failed copy with a successful sync would leave stale host scores behind.
    cudaError_t err = cudaMemcpyAsync(ctx->d_mk_q, ctx->h_mk_q, nq * sizeof(MarkovQuery),
                                      cudaMemcpyHostToDevice, stream);
    if (err == cudaSuccess) {
        launch_dspark_markov_shortlist_batch(
            ctx->d_mk_q, nq,
            ctx->d_short_ids, ctx->d_short_vals,
            ctx->w.markov_w1, ctx->w.markov_w2,
            ctx->w.conf_w, ctx->w.conf_w ? ctx->d_base_conf : nullptr,
            ctx->d_mk_ids, ctx->d_mk_logits, ctx->d_mk_probs, ctx->d_mk_conf, stream);
    }
    if (err == cudaSuccess) err = cudaMemcpyAsync(ctx->h_mk_ids,    ctx->d_mk_ids,    nq * DSPARK_TOPK_PER_PARENT * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream);
    if (err == cudaSuccess) err = cudaMemcpyAsync(ctx->h_mk_logits, ctx->d_mk_logits, nq * DSPARK_TOPK_PER_PARENT * sizeof(float),    cudaMemcpyDeviceToHost, stream);
    if (err == cudaSuccess) err = cudaMemcpyAsync(ctx->h_mk_probs,  ctx->d_mk_probs,  nq * DSPARK_TOPK_PER_PARENT * sizeof(float),    cudaMemcpyDeviceToHost, stream);
    if (err == cudaSuccess) err = cudaMemcpyAsync(ctx->h_mk_conf,   ctx->d_mk_conf,   nq * sizeof(float),                            cudaMemcpyDeviceToHost, stream);
    const cudaError_t sync = cudaStreamSynchronize(stream);
    return (err == cudaSuccess && sync == cudaSuccess) ? KIMI_FAST_OK : KIMI_FAST_ERR_CUDA;
}

static inline bool is_sharded_fc_active(const DSparkTreeCtx* ctx, uint32_t rows) {
    return ctx->w.fc_allgather_fn != nullptr &&
           ctx->w.fc_out_count > 0u && ctx->w.fc_out_count < DSPARK_HIDDEN &&
           (ctx->w.fc_out_offset & 7u) == 0u && (ctx->w.fc_out_count & 7u) == 0u &&
           uint64_t(ctx->w.fc_out_offset) + uint64_t(ctx->w.fc_out_count) <= DSPARK_HIDDEN &&
           uint64_t(rows) * uint64_t(ctx->w.fc_out_count) <= uint64_t(kimi::dspark::MAX_BLK_ROWS) * DSPARK_HIDDEN;
}

// Helper: run w_fc [7168, 35840] either TP6 row-sharded (43.5 MB/rank + 25 us AllGather) or replicated.
static KimiFastStatus run_dspark_fc_project(
    DSparkTreeCtx* ctx, uint32_t rows, cudaStream_t stream,
    const uint32_t* M_dev = nullptr)
{
    using namespace kimi::dspark;
    if (is_sharded_fc_active(ctx, rows)) {
        const uint64_t row0 = ctx->w.fc_rows_sliced ? 0ull : uint64_t(ctx->w.fc_out_offset);
        const uint8_t* w_slice = ctx->w.w_fc + row0 * ctx->fc_in;
        const uint8_t* s_slice = ctx->w.s_fc + row0 * (ctx->fc_in >> 5u);
        Mxfp8Seg fc_seg = {w_slice, s_slice, ctx->d_tp_tmp, ctx->w.fc_out_count, 0u};
#if KIMI_DSPARK_FC_W6A8
        if (ctx->w.fc_w6) {  // sliced W6 rows (init requires fc_rows_sliced): row0 == 0
            launch_dspark_w6a8_gemv(ctx->d_tap_q, ctx->d_tap_s, &fc_seg, 1u, rows, ctx->fc_in, stream, M_dev);
        } else
#endif
        launch_dspark_mxfp8_gemv(ctx->d_tap_q, ctx->d_tap_s, &fc_seg, 1u, rows, ctx->fc_in, stream, M_dev);
        int rc = ctx->w.fc_allgather_fn(ctx->w.fc_allgather_user, ctx->d_tp_tmp,
                                        ctx->w.fc_out_count, ctx->d_ctx_bf16, rows, stream);
        if (rc != 0) return KIMI_FAST_ERR_RDMA;
        return KIMI_FAST_OK;
    }
    if (ctx->w.fc_rows_sliced) return KIMI_FAST_ERR_INVALID_ARG;  // the other ranks' rows are not held here
    Mxfp8Seg fc_seg = {ctx->w.w_fc, ctx->w.s_fc, ctx->d_ctx_bf16, DSPARK_HIDDEN, 0u};
    launch_dspark_mxfp8_gemv(ctx->d_tap_q, ctx->d_tap_s, &fc_seg, 1u, rows, ctx->fc_in, stream, M_dev);
    return KIMI_FAST_OK;
}

KimiFastStatus dspark_tree_ingest_taps_5ptrs(
    DSparkTreeCtx* ctx,
    const __nv_bfloat16* const target_taps[DSPARK_NUM_TAPS],
    uint32_t num_taps,
    uint32_t start_pos,
    cudaStream_t stream)
{
    using namespace kimi::dspark;
    if (!ctx || !target_taps) return KIMI_FAST_ERR_INVALID_ARG;
    if (num_taps == 0u) return KIMI_FAST_OK;
    uint32_t max_chunk = std::max(1u, std::min(MAX_TAP_CHUNK, ctx->max_kv_len));
    uint32_t done = 0u;
    while (done < num_taps) {
        uint32_t chunk = std::min(num_taps - done, max_chunk);
        const __nv_bfloat16* p5[DSPARK_NUM_TAPS];
        for (uint32_t t = 0; t < DSPARK_NUM_TAPS; t++) {
            p5[t] = target_taps[t] ? (target_taps[t] + uint64_t(done) * DSPARK_HIDDEN) : nullptr;
        }
        launch_dspark_taps5_quant(p5[0], p5[1], p5[2], p5[3], p5[4],
                                  ctx->d_tap_q, ctx->d_tap_s, chunk, 0u, ctx->fc_in, stream);
        KimiFastStatus fcrc = run_dspark_fc_project(ctx, chunk, stream);
        if (fcrc != KIMI_FAST_OK) return fcrc;
        launch_dspark_rmsnorm_quant(ctx->d_ctx_bf16, ctx->w.hidden_norm, nullptr,
                                    ctx->d_ctx_q, ctx->d_ctx_s, chunk, DSPARK_HIDDEN, stream);
        for (uint32_t l = 0; l < DSPARK_NUM_LAYERS; l++) {
            const auto& L = ctx->w.layers[l];
            Mxfp8Seg kv_segs[2] = {
                {L.w_k, L.s_k, ctx->d_k_ctx_tmp, ctx->kv_dim, 0u},
                {L.w_v, L.s_v, ctx->d_v_ctx_tmp, ctx->kv_dim, 0u}
            };
            layer_gemv(ctx, ctx->d_ctx_q, ctx->d_ctx_s, kv_segs, 2u, chunk, DSPARK_HIDDEN, stream);
            launch_dspark_qk_norm_rope(
                ctx->d_k_ctx_tmp, L.k_norm, nullptr, chunk, ctx->w.local_kv_heads,
                ctx->d_k_cache[l], ctx->d_v_ctx_tmp, ctx->d_v_cache[l],
                ctx->max_kv_len, stream, start_pos + done);
        }
        done += chunk;
    }
    ctx->record_ingest(start_pos, start_pos + num_taps);
    return KIMI_FAST_OK;
}

static KimiFastStatus read_single_draft_tree(DSparkTreeCtx* ctx, cudaStream_t stream, bool do_time) {
    auto err = cudaMemcpyAsync(ctx->h_out_tree, ctx->d_out_tree, sizeof(SingleDraftResult),
                               cudaMemcpyDeviceToHost, stream);
    if (err == cudaSuccess) {
        if (do_time) cudaEventRecord(ctx->ev[6], stream);
        err = cudaStreamSynchronize(stream);
    }
    return check_draft(ctx, err == cudaSuccess ? KIMI_FAST_OK : KIMI_FAST_ERR_CUDA);
}

#if KIMI_TREE_DEEP_CHAIN
namespace kimi::dspark {
void deep_builder_limits(uint32_t& rows, uint32_t& depth, float& survival) {
    rows = KIMI_TREE_DEEP_CHAIN_MAX_ROWS;
    depth = KIMI_TREE_DEEP_CHAIN_MAX_DEPTH;
    survival = KIMI_TREE_DEEP_CHAIN_CONT_Q;
}

KimiFastStatus continue_chain(DSparkTreeCtx* ctx, const DeepFit& fit, uint32_t depth,
                              DSparkDraftTree& prefix, cudaStream_t stream) {
    const uint32_t block = ctx->w.block_size;
    if (prefix.num_nodes != block + 1u || depth <= block || depth > 2u * block ||
        depth >= MAX_BLK_ROWS) return KIMI_FAST_ERR_INVALID_ARG;
    // Replay the actual top-1 prefix as ephemeral causal rows. Only the original committed
    // positions exist in the ring: ingest zero taps and keep its end at the first anchor.
    uint32_t tokens[MAX_BLK_ROWS], pos[MAX_BLK_ROWS];
    for (uint32_t i = 0; i < depth; ++i) {
        tokens[i] = i <= block ? prefix.tokens[i] : ctx->w.mask_token_id;
        pos[i] = prefix.root_kv_len + i;
    }
    auto rc = run_dspark_backbone(ctx, 0u, prefix.root_kv_len, prefix.root_kv_len,
                                  tokens, pos, 1u, depth, false, stream, nullptr, block);
    if (rc != KIMI_FAST_OK) return check_draft(ctx, rc);
    GpuTreeBuildParams gp{};
    gp.root_token = tokens[block];
    gp.root_kv_len = pos[block];
    gp.block_size = gp.depth_D = depth - block;
    gp.budget_B = gp.depth_D + 1u;
    gp.width_W = 1;
    gp.full_vocab = ctx->w.full_vocab;
    gp.use_conf = gp.adaptive = gp.use_margin_irls = 1u;
    gp.irls_slope = fit.slope;
    for (unsigned i = 0; i < DSPARK_IRLS_NUM_BINS; ++i) gp.irls_intercepts[i] = deep_intercept(fit, block + i);
    launch_dspark_build_spectree_gpu(gp, ctx->d_short_ids, ctx->d_short_vals,
        ctx->w.markov_w1, ctx->w.markov_w2, ctx->w.conf_w, ctx->d_base_conf, &ctx->d_out_tree->tree, stream);
    rc = read_single_draft_tree(ctx, stream, false);
    if (rc != KIMI_FAST_OK) return rc;
    const auto& tail = ctx->h_out_tree->tree;
    if (tail.num_nodes <= 1u) return KIMI_FAST_OK;
    // The local root is the original leaf. Its incoming edge belongs to the first block.
    prefix.parent_top1_tok[block] = tail.parent_top1_tok[0];
    prefix.parent_cal_prob[block] = tail.parent_cal_prob[0];
    prefix.parent_margin[block] = tail.parent_margin[0];
    prefix.parent_feature[block] = tail.parent_feature[0];
    for (uint32_t j = 1; j < tail.num_nodes; ++j) copy_chain_node(prefix, block + j, tail, j, tail.draft_prob[j]);
    prefix.num_nodes = block + tail.num_nodes;
    return KIMI_FAST_OK;
}

void expect_continuation_taps(DSparkTreeCtx* ctx) {
    ctx->continuation_taps = true;
}

// Independent full-head replay and scalar Markov queries for the single-GPU regression.
bool check_suffix(DSparkTreeCtx* ctx, const DeepFit& fit, const DSparkDraftTree& chain, cudaStream_t stream) {
    const unsigned block = ctx->w.block_size, depth = chain.num_nodes - 1u;
    if (depth <= block || depth >= MAX_BLK_ROWS) return false;
    uint32_t tokens[MAX_BLK_ROWS], positions[MAX_BLK_ROWS];
    MarkovQuery queries[DSPARK_BLOCK_SIZE];
    for (unsigned d = 0; d < depth; ++d) {
        tokens[d] = d <= block ? chain.tokens[d] : ctx->w.mask_token_id;
        positions[d] = chain.root_kv_len + d;
        if (d >= block) queries[d - block] = {d, chain.tokens[d]};
    }
    if (run_dspark_backbone(ctx, 0, chain.root_kv_len, chain.root_kv_len, tokens, positions, 1, depth,
                            false, stream) != KIMI_FAST_OK ||
        eval_markov_queries(ctx, queries, depth - block, stream) != KIMI_FAST_OK) return false;
    for (unsigned d = 0; d < depth; ++d) {
        float feature = chain.parent_feature[d];
        if (d >= block) {
            const unsigned row = d - block, k = row * DSPARK_TOPK_PER_PARENT;
            const float margin = dspark_extract_top2_margin(ctx->h_mk_logits[k], ctx->h_mk_logits[k + 1u]);
            feature = dspark_margin_feature(ctx->h_mk_conf[row], margin);
            if (ctx->h_mk_ids[k] != chain.tokens[d + 1u] ||
                !(std::abs(feature - chain.parent_feature[d]) < 0.001f)) return false;
        }
        const float q = dspark_irls_predict_raw(feature, 0, fit.slope, &fit.intercepts[std::min(d, 6u)]);
        const float edge = std::clamp(q, 1e-4f, 0.9999f);
        if (chain.parent_top1_tok[d] != chain.tokens[d + 1u] ||
            !(std::abs(q - chain.parent_cal_prob[d]) < 1e-5f) ||
            !(std::abs(edge - chain.draft_prob[d + 1u]) < 1e-5f)) return false;
    }
    return true;
}
}  // namespace kimi::dspark
#endif

// Shared implementation for concatenated taps, 5-pointer taps, and pre-projected ctx_bf16.
static KimiFastStatus draft_step_impl(
    DSparkTreeCtx* ctx,
    const __nv_bfloat16* concat_taps,
    const __nv_bfloat16* const taps5[DSPARK_NUM_TAPS],
    uint32_t num_new_taps,
    uint32_t kv_len,
    uint32_t root_token,
    const DSparkDraftConfig* cfg_in,
    KimiStepState* out_step_state,
    DSparkDraftTree* out_draft_tree,
    DSparkStepTiming* out_timing,
    cudaStream_t stream,
    const __nv_bfloat16* preproj_ctx_bf16 = nullptr)
{
    using namespace kimi::dspark;
    if (!ctx || !out_draft_tree) return KIMI_FAST_ERR_INVALID_ARG;

    DSparkDraftConfig cfg = cfg_in ? *cfg_in : dspark_tree_default_config();
    uint32_t block = ctx->w.block_size;
    if (block < 1u || block > DSPARK_BLOCK_SIZE) return KIMI_FAST_ERR_INVALID_ARG;
    uint32_t B = std::min(std::max(cfg.budget_B, 1u), DSPARK_MAX_TREE_NODES);
    uint32_t W = std::min(std::max(cfg.width_W,  1u), DSPARK_TOPK_PER_PARENT);
    uint32_t D = std::min(std::max(cfg.depth_D,  1u), block);
    const uint32_t active_M = block;
    bool use_conf = (cfg.use_confidence != 0u) && (ctx->w.conf_w != nullptr);
    bool do_time = (out_timing != nullptr) && ctx->events_ok;

    uint32_t ctx_pos0 = (kv_len >= num_new_taps) ? (kv_len - num_new_taps) : 0u;
    uint32_t max_chunk = std::max(1u, std::min(MAX_TAP_CHUNK, ctx->max_kv_len));

    GpuTreeBuildParams gp{};
    gp.root_token  = root_token;
    gp.root_kv_len = kv_len;
    gp.budget_B    = B;
    gp.width_W     = W;
    gp.depth_D     = D;
    gp.block_size  = active_M;
    gp.full_vocab  = ctx->w.full_vocab;
    gp.use_conf    = use_conf ? 1u : 0u;
#if KIMI_TREE_D2_SIBLING
    gp.reserve_d2_sibling = ctx->reserve_d2_sibling ? &ctx->d_out_tree->sibling_plus_one : nullptr;
#endif
    gp.adaptive    = cfg.adaptive ? 1u : 0u;
    if (cfg.verify_mode != DSPARK_VERIFY_GREEDY && cfg.temperature > 0.0f && std::isfinite(cfg.temperature)) {
        gp.gumbel_temp    = cfg.temperature;
        gp.gumbel_seed_lo = static_cast<uint32_t>(cfg.seed);
        gp.gumbel_seed_hi = static_cast<uint32_t>(cfg.seed >> 32u);
    }
    fill_margin_irls_params(ctx, cfg.acceptance_est, gp);

    const bool want_beam2 = cfg.beam_passes >= 2u && B >= 6u && D >= 2u && W >= 2u && active_M >= 2u;

    const bool single_pass = (kPass1Graph || !want_beam2) && num_new_taps <= max_chunk;
    DSparkDraftTree tree{};
    if (do_time) cudaEventRecord(ctx->ev[0], stream);

    // 1) Project new target taps -> fc -> hidden_norm -> MXFP8 ctx_q/ctx_s (or the rows after the block, ctx_rows)
    //    If num_new_taps > MAX_TAP_CHUNK (long prefill), process in chunks of MAX_TAP_CHUNK.
    const CtxRows crows = ctx_rows(ctx, num_new_taps, active_M);
    if (num_new_taps > max_chunk) {
        // Chunked context KV ingestion (bounded by max_kv_len to avoid ring modulo races)
        uint32_t done = 0u;
        while (done < num_new_taps) {
            uint32_t chunk = std::min(num_new_taps - done, max_chunk);
            if (preproj_ctx_bf16 != nullptr) {
                launch_dspark_rmsnorm_quant(preproj_ctx_bf16 + uint64_t(done) * DSPARK_HIDDEN,
                                            ctx->w.hidden_norm, nullptr,
                                            ctx->d_ctx_q, ctx->d_ctx_s, chunk, DSPARK_HIDDEN, stream);
            } else {
                if (taps5) {
                    const __nv_bfloat16* p5[DSPARK_NUM_TAPS];
                    for (uint32_t t = 0; t < DSPARK_NUM_TAPS; t++) {
                        p5[t] = taps5[t] ? (taps5[t] + uint64_t(done) * DSPARK_HIDDEN) : nullptr;
                    }
                    launch_dspark_taps5_quant(p5[0], p5[1], p5[2], p5[3], p5[4],
                                              ctx->d_tap_q, ctx->d_tap_s, chunk, 0u, ctx->fc_in, stream);
                } else if (concat_taps) {
                    launch_dspark_act_quant(concat_taps + uint64_t(done) * ctx->fc_in,
                                            ctx->d_tap_q, ctx->d_tap_s, chunk, ctx->fc_in, stream);
                }
                KimiFastStatus fcrc = run_dspark_fc_project(ctx, chunk, stream);
                if (fcrc != KIMI_FAST_OK) return check_draft(ctx, fcrc);
                launch_dspark_rmsnorm_quant(ctx->d_ctx_bf16, ctx->w.hidden_norm, nullptr,
                                            ctx->d_ctx_q, ctx->d_ctx_s, chunk, DSPARK_HIDDEN, stream);
            }
            for (uint32_t l = 0; l < DSPARK_NUM_LAYERS; l++) {
                const auto& L = ctx->w.layers[l];
                Mxfp8Seg kv_segs[2] = {
                    {L.w_k, L.s_k, ctx->d_k_ctx_tmp, ctx->kv_dim, 0u},
                    {L.w_v, L.s_v, ctx->d_v_ctx_tmp, ctx->kv_dim, 0u}
                };
                layer_gemv(ctx, ctx->d_ctx_q, ctx->d_ctx_s, kv_segs, 2u, chunk, DSPARK_HIDDEN, stream);
                launch_dspark_qk_norm_rope(
                    ctx->d_k_ctx_tmp, L.k_norm, nullptr, chunk, ctx->w.local_kv_heads,
                    ctx->d_k_cache[l], ctx->d_v_ctx_tmp, ctx->d_v_cache[l],
                    ctx->max_kv_len, stream, ctx_pos0 + done);
            }
            done += chunk;
        }
        num_new_taps = 0u;  // Already ingested into KV cache!
    } else if (num_new_taps > 0u) {
        if (preproj_ctx_bf16 != nullptr) {
            launch_dspark_rmsnorm_quant(preproj_ctx_bf16, ctx->w.hidden_norm, nullptr,
                                        crows.q, crows.s, num_new_taps, DSPARK_HIDDEN, stream);
        } else {
            if (taps5) {
                launch_dspark_taps5_quant(taps5[0], taps5[1], taps5[2], taps5[3], taps5[4],
                                          ctx->d_tap_q, ctx->d_tap_s, num_new_taps, 0u, ctx->fc_in, stream);
            } else if (concat_taps) {
                launch_dspark_act_quant(concat_taps, ctx->d_tap_q, ctx->d_tap_s,
                                        num_new_taps, ctx->fc_in, stream);
            }
            if (!single_pass) {
                KimiFastStatus fcrc = run_dspark_fc_project(ctx, num_new_taps, stream);
                if (fcrc != KIMI_FAST_OK) return check_draft(ctx, fcrc);
                launch_dspark_rmsnorm_quant(ctx->d_ctx_bf16, ctx->w.hidden_norm, nullptr,
                                            crows.q, crows.s, num_new_taps, DSPARK_HIDDEN, stream);
            }
        }
    }
    if (do_time && !single_pass) cudaEventRecord(ctx->ev[1], stream);

    // 2) Pass 1: 5-layer DSpark forward on [root_token, mask, ..., mask] (active_M rows)
    uint32_t blk_toks[DSPARK_BLOCK_SIZE];
    uint32_t blk_pos[DSPARK_BLOCK_SIZE];
    blk_toks[0] = root_token;
    blk_pos[0]  = kv_len;
    for (uint32_t i = 1; i < active_M; i++) {
        blk_toks[i] = ctx->w.mask_token_id;
        blk_pos[i]  = kv_len + i;
    }

    KimiFastStatus st;
    if (single_pass) {
        auto& h = *ctx->h_gstate;
        h = {};
        h.ctx_pos0 = ctx_pos0;
        h.kv_len = kv_len;
        h.kv_min_pos = ctx->kv_min_pos;
        h.tree_params = gp;
        std::copy_n(blk_toks, active_M, h.blk_toks);
        std::copy_n(blk_pos, active_M, h.blk_pos);
        auto upload = cudaMemcpyAsync(ctx->d_gstate, &h, sizeof(h), cudaMemcpyHostToDevice, stream);
        const bool projected = preproj_ctx_bf16 != nullptr;
        auto record = [&]() {
            if (num_new_taps && !projected) {
                auto rc = run_dspark_fc_project(ctx, num_new_taps, stream);
                if (rc != KIMI_FAST_OK) return rc;
                launch_dspark_rmsnorm_quant(ctx->d_ctx_bf16, ctx->w.hidden_norm, nullptr, crows.q,
                                            crows.s, num_new_taps, DSPARK_HIDDEN, stream);
            }
            if (do_time) cudaEventRecord(ctx->ev[1], stream);
            auto rc = run_dspark_backbone(ctx, num_new_taps, 0, 0, nullptr, nullptr,
                                          1, active_M, do_time, stream, ctx->d_gstate);
            if (rc != KIMI_FAST_OK) return rc;
            // Graph-replay safe: Gumbel params are read from the per-step device state (no-op at T=0).
            launch_dspark_coupled_gumbel_shortlist_batched(&ctx->d_gstate->tree_params, 1u,
                ctx->d_short_ids, ctx->d_short_vals, stream);
            launch_dspark_build_spectree_gpu_dev(&ctx->d_gstate->tree_params, ctx->d_short_ids,
                ctx->d_short_vals, ctx->w.markov_w1, ctx->w.markov_w2, ctx->w.conf_w,
                ctx->w.conf_w ? ctx->d_base_conf : nullptr, &ctx->d_out_tree->tree, stream);
            return KIMI_FAST_OK;
        };
        st = launch_draft_graph(ctx, ctx->single_graphs, {active_M, 1, num_new_taps, projected, nullptr},
                                upload == cudaSuccess ? KIMI_FAST_OK : KIMI_FAST_ERR_CUDA, stream, record, !do_time);
    } else {
        st = run_dspark_backbone(ctx, num_new_taps, ctx_pos0, kv_len,
                                 blk_toks, blk_pos, 1u, active_M, do_time, stream);
    }
    if (st != KIMI_FAST_OK) return single_pass ? st : check_draft(ctx, st);  // Graph path already checked.

    // 3) Single-CTA Zero-Sync GPU Best-First Parent-Conditioned SpecTree Builder!
    if (want_beam2) {
        // Evaluate root step-0 Markov query to pick top-2 depth-1 beam forks
        MarkovQuery q0{0u, root_token};
        st = eval_markov_queries(ctx, &q0, 1u, stream);
        if (st != KIMI_FAST_OK) return check_draft(ctx, st);

        float cal0[DSPARK_TOPK_PER_PARENT];
        const bool is_greedy = !(gp.gumbel_temp > 0.0f);
        const float root_margin = is_greedy ? dspark_extract_top2_margin(ctx->h_mk_logits[0], ctx->h_mk_logits[1]) : 0.0f;
        float eff_root_conf = ctx->h_mk_conf[0];
        if (std::isfinite(eff_root_conf) && eff_root_conf >= 0.0f && eff_root_conf <= 1.0f) {
            eff_root_conf = std::min(std::max(eff_root_conf, DSPARK_CONF_EPS), 1.0f - DSPARK_CONF_EPS);
        }
        if (use_conf && eff_root_conf > 0.0f && eff_root_conf <= 1.0f) {
            gp.root_feature = dspark_margin_feature(eff_root_conf, root_margin);
            if (gp.use_margin_irls) {
                eff_root_conf    = dspark_irls_predict_raw(gp.root_feature, 0u, gp.irls_slope, gp.irls_intercepts);
                gp.root_cal_prob = eff_root_conf;
            }
        }
        gp.root_top1_tok = ctx->h_mk_ids[0];
        gp.root_margin   = root_margin;
        calibrate_probs(ctx->h_mk_probs, DSPARK_TOPK_PER_PARENT, eff_root_conf, use_conf, gp.adaptive != 0u, cal0);
        gp.root_conf = eff_root_conf;
        for (uint32_t k = 0u; k < DSPARK_TOPK_PER_PARENT; k++) {
            gp.seed_ids[k] = ctx->h_mk_ids[k];
            gp.seed_cal[k] = cal0[k];
        }

        uint32_t want_f = pass2_root_in_band(cal0[0]) ? std::min(std::max(cfg.beam_forks, 2u), DSPARK_MAX_BEAM_FORKS) : 0u;
        for (uint32_t k = 0u; k < want_f && k < DSPARK_TOPK_PER_PARENT; k++) {
            if (ctx->h_mk_ids[k] < ctx->w.full_vocab && cal0[k] >= 0.05f) {
                gp.beam_forks[gp.num_forks++] = ctx->h_mk_ids[k];
            }
        }
        if (gp.num_forks >= 2u) {
            uint32_t p2_toks[DSPARK_MAX_BEAM_FORKS * DSPARK_BLOCK_SIZE];
            uint32_t p2_pos[DSPARK_MAX_BEAM_FORKS * DSPARK_BLOCK_SIZE];
            for (uint32_t f = 0u; f < gp.num_forks; f++) {
                p2_toks[f * active_M + 0u] = root_token;
                p2_toks[f * active_M + 1u] = gp.beam_forks[f];
                p2_pos[f * active_M + 0u]  = kv_len;
                p2_pos[f * active_M + 1u]  = kv_len + 1u;
                for (uint32_t i = 2u; i < active_M; i++) {
                    p2_toks[f * active_M + i] = ctx->w.mask_token_id;
                    p2_pos[f * active_M + i]  = kv_len + i;
                }
            }
            if (do_time) cudaEventRecord(ctx->ev[5], stream);
            // Re-uses cached context KV (num_ctx = 0!) without mutating KV cache!
            st = run_dspark_backbone(
                ctx, 0u, kv_len, kv_len,
                p2_toks, p2_pos, gp.num_forks, active_M, false, stream);
            if (st != KIMI_FAST_OK) return check_draft(ctx, st);
            gp.ran_beam2 = 1u;
        }
    }

    if (!single_pass || (kPass1Graph && gp.ran_beam2)) {
        // T > 0: couple draft ranking with the target's own Philox Gumbel draw (draft-only, lossless).
        launch_dspark_coupled_gumbel_shortlist(
            gp, gp.ran_beam2 ? (gp.num_forks * active_M) : active_M,
            ctx->d_short_ids, ctx->d_short_vals, stream);
        launch_dspark_build_spectree_gpu(gp, ctx->d_short_ids, ctx->d_short_vals,
            ctx->w.markov_w1, ctx->w.markov_w2, ctx->w.conf_w,
            ctx->w.conf_w ? ctx->d_base_conf : nullptr, &ctx->d_out_tree->tree, stream);
    }

    st = read_single_draft_tree(ctx, stream, do_time);
    if (st != KIMI_FAST_OK) return st;

    ctx->record_ingest(ctx_pos0, kv_len);
    tree = ctx->h_out_tree->tree;
    if (do_time) {
        float t_fc = 0.f, t_layers = 0.f, t_lm = 0.f, t_short = 0.f, t_rest = 0.f, t_tot = 0.f;
        cudaEventElapsedTime(&t_fc,     ctx->ev[0], ctx->ev[1]);
        cudaEventElapsedTime(&t_layers, ctx->ev[1], ctx->ev[2]);
        cudaEventElapsedTime(&t_lm,     ctx->ev[2], ctx->ev[3]);
        cudaEventElapsedTime(&t_short,  ctx->ev[3], ctx->ev[4]);
        cudaEventElapsedTime(&t_rest,   ctx->ev[4], ctx->ev[6]);
        cudaEventElapsedTime(&t_tot,    ctx->ev[0], ctx->ev[6]);
        out_timing->fc_us          = t_fc * 1000.0f;
        out_timing->layers_us      = t_layers * 1000.0f;
        out_timing->lm_head_us     = t_lm * 1000.0f;
        out_timing->shortlist_us   = t_short * 1000.0f;
        if (tree.beam_passes_used >= 2u) {
            float t_b2 = 0.f;
            cudaEventElapsedTime(&t_b2, ctx->ev[5], ctx->ev[6]);
            out_timing->beam_pass2_us  = t_b2 * 1000.0f;
            out_timing->markov_tree_us = std::max(0.0f, t_rest - t_b2) * 1000.0f;
        } else {
            out_timing->beam_pass2_us  = 0.0f;
            out_timing->markov_tree_us = t_rest * 1000.0f;
        }
        out_timing->total_us = t_tot * 1000.0f;
    }

    *out_draft_tree = tree;

    // 4) Populate KimiStepState directly for Kimi-K3.1-Pro Tree-KDA + Tree-MLA verify!
    if (out_step_state) {
        out_step_state->active_rows = tree.num_nodes;
        out_step_state->kv_len      = kv_len;
        out_step_state->dspark_branches = tree.beam_passes_used;
        out_step_state->flags |= (1u << 1);  // bit1: tree_mode
        if (cfg.verify_mode == DSPARK_VERIFY_GREEDY || cfg.temperature <= 0.0f) {
            out_step_state->flags |= 1u;     // bit0: greedy
        } else {
            out_step_state->flags &= ~1u;
        }
        for (uint32_t i = 0; i < DSPARK_MAX_TREE_NODES; i++) {
            if (i < tree.num_nodes) {
                out_step_state->tokens[i]        = tree.tokens[i];
                // Kimi-K3.1-Pro uses Gated NoPE MLA: positions[i] is physical KV slot index!
                out_step_state->positions[i]     = kv_len + i;
                out_step_state->tree_parent[i]   = tree.parents[i];
                out_step_state->ancestor_mask[i] = tree.ancestor_mask[i];
            } else {
                out_step_state->tokens[i]        = 0u;
                out_step_state->positions[i]     = kv_len;
                out_step_state->tree_parent[i]   = -1;
                out_step_state->ancestor_mask[i] = 1u;
            }
        }
    }

    return KIMI_FAST_OK;
}

void kimi::dspark::enable_margin_irls(DSparkTreeCtx* ctx, uint32_t enable, uint32_t warm_start, bool turbo) {
    if (!ctx) return;
    ctx->turbo = turbo;
    dspark_tree_enable_margin_irls(ctx, enable, warm_start);
}

// ============================================================================
// Public C API Definitions
// ============================================================================
extern "C" {

#if KIMI_TREE_D2_SIBLING
void dspark_tree_enable_d2_sibling(DSparkTreeCtx* ctx, bool enabled) {
    ctx->reserve_d2_sibling = enabled;
}

uint32_t dspark_tree_reserved_d2_token(const DSparkTreeCtx* ctx) {
    return ctx->reserve_d2_sibling ? ctx->h_out_tree->sibling_plus_one : 0u;
}
#endif

DSparkDraftConfig dspark_tree_default_config(void) {
    DSparkDraftConfig c{};
    c.budget_B       = 12u;
    c.width_W        = 4u;
    c.depth_D        = 7u;
    c.beam_passes    = 1u;
    c.beam_forks     = 2u;
    c.use_confidence = 1u;
    c.verify_mode    = DSPARK_VERIFY_GREEDY;
    c.temperature    = 0.0f;
    c.top_p          = 1.0f;
    c.top_k          = 0u;
    c.gumbel_tau     = 0.55f;
    c.seed           = 42ull;
    c.step_pos       = 0ull;
    c.adaptive       = 1u;
    return c;
}

void dspark_tree_build_config(uint32_t* out_passes, uint32_t* out_band_lo, uint32_t* out_band_hi) {
    // The same macros kPass1Graph and pass2_root_in_band use in this translation unit.
    if (out_passes) *out_passes = uint32_t(KIMI_SPEC_PASSES);
    if (out_band_lo) *out_band_lo = uint32_t(KIMI_SPEC_PASS2_BAND_LO);
    if (out_band_hi) *out_band_hi = uint32_t(KIMI_SPEC_PASS2_BAND_HI);
}

// Requantizes the five layers' MXFP8 GEMM weights to draft-only W6 tiles in one context-owned arena and copies the
// per-layer norms beside them, so the context never reads the caller's layer storage again (the caller may release
// it). Lossless: the target verifies every draft token. Rejects NaN weights or reserved scales.
static KimiFastStatus convert_layers_w6(DSparkTreeCtx* ctx) {
    using namespace kimi::dspark;
    struct Conv { const uint8_t** w; const uint8_t** s; uint32_t N, K; uint64_t w6_off, s6_off; };
    struct Norm { const __nv_bfloat16** p; uint32_t n; uint64_t off; };
    constexpr uint32_t kPerLayer = 7u;
    Conv cv[DSPARK_NUM_LAYERS * kPerLayer];
    Norm nm[DSPARK_NUM_LAYERS * 4u];
    const uint32_t q = ctx->q_dim, kv = ctx->kv_dim, ff = ctx->inter_dim, H = DSPARK_HIDDEN;
    if ((ff & 63u) != 0u) return KIMI_FAST_ERR_INVALID_ARG;  // down_proj K and the 8-row W6 groups
    uint64_t total = 0u;
    auto take = [&](uint64_t bytes) { const uint64_t off = total; total += (bytes + 255u) & ~uint64_t(255); return off; };
    for (uint32_t l = 0; l < DSPARK_NUM_LAYERS; l++) {
        auto& L = ctx->w.layers[l];
        const Conv lc[kPerLayer] = {{&L.w_q, &L.s_q, q, H, 0, 0},       {&L.w_k, &L.s_k, kv, H, 0, 0},
                                    {&L.w_v, &L.s_v, kv, H, 0, 0},      {&L.w_o, &L.s_o, H, q, 0, 0},
                                    {&L.w_gate, &L.s_gate, ff, H, 0, 0}, {&L.w_up, &L.s_up, ff, H, 0, 0},
                                    {&L.w_down, &L.s_down, H, ff, 0, 0}};
        for (uint32_t i = 0; i < kPerLayer; i++) {
            Conv c = lc[i];
            if (!*c.w || !*c.s) return KIMI_FAST_ERR_INVALID_ARG;
            c.w6_off = take(uint64_t(c.N) * c.K / 4u * 3u);
            c.s6_off = take(uint64_t(c.N) * (c.K >> 5u));
            cv[l * kPerLayer + i] = c;
        }
        const Norm ln[4] = {{&L.input_ln, H, 0}, {&L.post_ln, H, 0}, {&L.q_norm, DSPARK_HEAD_DIM, 0},
                            {&L.k_norm, DSPARK_HEAD_DIM, 0}};
        for (uint32_t i = 0; i < 4u; i++) {
            Norm n = ln[i];
            if (!*n.p) return KIMI_FAST_ERR_INVALID_ARG;
            n.off = take(uint64_t(n.n) * sizeof(__nv_bfloat16));
            nm[l * 4u + i] = n;
        }
    }
    uint32_t* d_bad = nullptr;
    if (cudaMalloc(reinterpret_cast<void**>(&ctx->d_layer_arena), total) != cudaSuccess) {
        ctx->d_layer_arena = nullptr;
        return KIMI_FAST_ERR_OOM;
    }
    if (cudaMalloc(reinterpret_cast<void**>(&d_bad), sizeof(uint32_t)) != cudaSuccess) return KIMI_FAST_ERR_OOM;
    uint8_t* base = ctx->d_layer_arena;
    bool ok = cudaMemset(d_bad, 0, sizeof(uint32_t)) == cudaSuccess;
    for (const Conv& c : cv) {
        ok = ok && launch_dspark_quant_w6(*c.w, *c.s, base + c.w6_off, base + c.s6_off, c.N, c.K, d_bad, nullptr);
    }
    for (const Norm& n : nm) {
        ok = ok && cudaMemcpyAsync(base + n.off, *n.p, uint64_t(n.n) * sizeof(__nv_bfloat16), cudaMemcpyDefault,
                                   nullptr) == cudaSuccess;
    }
    uint32_t bad = 1u;
    ok = (cudaStreamSynchronize(nullptr) == cudaSuccess) && ok &&
         cudaMemcpy(&bad, d_bad, sizeof(bad), cudaMemcpyDeviceToHost) == cudaSuccess;
    cudaFree(d_bad);
    if (!ok) return KIMI_FAST_ERR_CUDA;
    if (bad != 0u) {
        std::fprintf(stderr, "[dspark_tree] layer weights hold E4M3 NaN bytes or reserved UE8M0 scales; "
                     "refusing the W6A8 draft layers\n");
        return KIMI_FAST_ERR_FORMAT;
    }
    for (const Conv& c : cv) {
        *c.w = base + c.w6_off;
        *c.s = base + c.s6_off;
    }
    for (const Norm& n : nm) *n.p = reinterpret_cast<const __nv_bfloat16*>(base + n.off);
    ctx->layers_w6 = true;
    return KIMI_FAST_OK;
}

KimiFastStatus dspark_tree_init(
    const DSparkWeightsRef* weights, uint32_t max_kv_len, DSparkTreeCtx** out_ctx)
{
    using namespace kimi::dspark;
    if (!weights || !out_ctx) return KIMI_FAST_ERR_INVALID_ARG;
    *out_ctx = nullptr;
    if (!weights->lm_head_w || !weights->lm_head_s) return KIMI_FAST_ERR_INVALID_ARG;

    auto* ctx = new (std::nothrow) DSparkTreeCtx();
    if (!ctx) return KIMI_FAST_ERR_OOM;

    ctx->w = *weights;
    if (ctx->w.local_q_heads == 0u)  ctx->w.local_q_heads  = DSPARK_Q_HEADS;
    if (ctx->w.local_kv_heads == 0u) ctx->w.local_kv_heads = DSPARK_KV_HEADS;
    if (ctx->w.local_q_heads < ctx->w.local_kv_heads ||
        (ctx->w.local_q_heads % ctx->w.local_kv_heads) != 0u) {
        delete ctx;
        return KIMI_FAST_ERR_INVALID_ARG;
    }
    if (ctx->w.local_inter == 0u)    ctx->w.local_inter    = DSPARK_INTERMEDIATE;
    if (ctx->w.local_fc_in == 0u)    ctx->w.local_fc_in    = DSPARK_TAP_CONCAT;
    if (ctx->w.local_vocab == 0u)    ctx->w.local_vocab    = DSPARK_VOCAB;
    if (ctx->w.full_vocab == 0u)     ctx->w.full_vocab     = DSPARK_VOCAB;
    if (ctx->w.block_size == 0u)     ctx->w.block_size     = DSPARK_BLOCK_SIZE;
    if (ctx->w.block_size < 1u || ctx->w.block_size > DSPARK_BLOCK_SIZE) {
        delete ctx;
        return KIMI_FAST_ERR_INVALID_ARG;
    }
    if (ctx->w.mask_token_id == 0u)  ctx->w.mask_token_id  = DSPARK_MASK_TOKEN;
    // A row-sliced w_fc is only usable through the sharded projection (every chunk of <= MAX_TAP_CHUNK rows
    // fits is_sharded_fc_active's scratch bound for a TP6 slice).
    if (ctx->w.fc_rows_sliced &&
        (!ctx->w.fc_allgather_fn || ctx->w.fc_out_count == 0u || ctx->w.fc_out_count >= DSPARK_HIDDEN ||
         (ctx->w.fc_out_offset & 7u) != 0u || (ctx->w.fc_out_count & 7u) != 0u ||
         uint64_t(ctx->w.fc_out_offset) + ctx->w.fc_out_count > DSPARK_HIDDEN ||
         uint64_t(MAX_TAP_CHUNK) * ctx->w.fc_out_count > uint64_t(MAX_BLK_ROWS) * DSPARK_HIDDEN)) {
        delete ctx;
        return KIMI_FAST_ERR_INVALID_ARG;
    }
#if KIMI_DSPARK_FC_W6A8
    // W6 w_fc tiles hold only the TP6 rows (the engine requantizes the compacted head).
    if (ctx->w.fc_w6 && (!ctx->w.fc_rows_sliced || (ctx->w.local_fc_in & 63u) != 0u)) {
        delete ctx;
        return KIMI_FAST_ERR_INVALID_ARG;
    }
#endif

    ctx->max_kv_len  = max_kv_len ? max_kv_len : DSPARK_SLIDING_WINDOW;
    ctx->q_dim       = ctx->w.local_q_heads * DSPARK_HEAD_DIM;
    ctx->kv_dim      = ctx->w.local_kv_heads * DSPARK_HEAD_DIM;
    ctx->inter_dim   = ctx->w.local_inter;
    ctx->fc_in       = ctx->w.local_fc_in;
    ctx->local_vocab = ctx->w.local_vocab;

    auto dalloc = [](auto*& ptr, size_t count) -> bool {
        return cudaMalloc(reinterpret_cast<void**>(&ptr), count * sizeof(*ptr)) == cudaSuccess;
    };
    auto halloc = [](auto*& ptr, size_t count) -> bool {
        return cudaMallocHost(reinterpret_cast<void**>(&ptr), count * sizeof(*ptr)) == cudaSuccess;
    };

    bool ok = true;
    size_t kv_elems = size_t(ctx->max_kv_len) * ctx->kv_dim;
    for (uint32_t l = 0; l < DSPARK_NUM_LAYERS; l++) {
        ok = ok && dalloc(ctx->d_k_cache[l], kv_elems) && dalloc(ctx->d_v_cache[l], kv_elems);
    }
    ok = ok && dalloc(ctx->d_tap_q, size_t(MAX_TAP_CHUNK) * ctx->fc_in);
    ok = ok && dalloc(ctx->d_tap_s, size_t(MAX_TAP_CHUNK) * (ctx->fc_in >> 5u));
    ok = ok && dalloc(ctx->d_ctx_bf16, size_t(MAX_TAP_CHUNK) * DSPARK_HIDDEN);
    ok = ok && dalloc(ctx->d_ctx_q, size_t(MAX_TAP_CHUNK) * DSPARK_HIDDEN);
    ok = ok && dalloc(ctx->d_ctx_s, size_t(MAX_TAP_CHUNK) * (DSPARK_HIDDEN >> 5u));
    ok = ok && dalloc(ctx->d_k_ctx_tmp, size_t(MAX_TAP_CHUNK) * ctx->kv_dim);
    ok = ok && dalloc(ctx->d_v_ctx_tmp, size_t(MAX_TAP_CHUNK) * ctx->kv_dim);
    ok = ok && dalloc(ctx->d_ctx_pos, MAX_TAP_CHUNK);

    ok = ok && dalloc(ctx->d_x, size_t(MAX_BLK_ROWS) * DSPARK_HIDDEN);
    ok = ok && dalloc(ctx->d_x_norm, size_t(MAX_BLK_ROWS) * DSPARK_HIDDEN);
    ok = ok && dalloc(ctx->d_x_q, size_t(MAX_BLK_ROWS) * DSPARK_HIDDEN);
    ok = ok && dalloc(ctx->d_x_s, size_t(MAX_BLK_ROWS) * (DSPARK_HIDDEN >> 5u));
    ok = ok && dalloc(ctx->d_q, size_t(MAX_BLK_ROWS) * ctx->q_dim);
    ok = ok && dalloc(ctx->d_k_blk, size_t(MAX_BLK_ROWS) * ctx->kv_dim);
    ok = ok && dalloc(ctx->d_v_blk, size_t(MAX_BLK_ROWS) * ctx->kv_dim);
    ok = ok && dalloc(ctx->d_attn_q, size_t(MAX_BLK_ROWS) * ctx->q_dim);
    ok = ok && dalloc(ctx->d_attn_s, size_t(MAX_BLK_ROWS) * (ctx->q_dim >> 5u));
    ok = ok && dalloc(ctx->d_gate, size_t(MAX_BLK_ROWS) * ctx->inter_dim);
    ok = ok && dalloc(ctx->d_up, size_t(MAX_BLK_ROWS) * ctx->inter_dim);
    ok = ok && dalloc(ctx->d_mlp_q, size_t(MAX_BLK_ROWS) * ctx->inter_dim);
    ok = ok && dalloc(ctx->d_mlp_s, size_t(MAX_BLK_ROWS) * (ctx->inter_dim >> 5u));
    ok = ok && dalloc(ctx->d_tp_tmp, size_t(MAX_BLK_ROWS) * DSPARK_HIDDEN);
    ok = ok && dalloc(ctx->d_blk_toks, MAX_BLK_ROWS);
    ok = ok && dalloc(ctx->d_blk_pos, MAX_BLK_ROWS);

    const size_t groups = size_t(ctx->local_vocab) * (DSPARK_HIDDEN / 32);
    ok = ok && dalloc(ctx->draft_weights, groups) && dalloc(ctx->draft_params, groups);
    ok = ok && dalloc(ctx->draft_act, size_t(MAX_BLK_ROWS) * DSPARK_HIDDEN);
    ok = ok && dalloc(ctx->draft_factors, size_t(MAX_BLK_ROWS) * (DSPARK_HIDDEN / 32));
    ok = ok && dalloc(ctx->d_logits, size_t(MAX_BLK_ROWS) * ctx->local_vocab);
    ok = ok && dalloc(ctx->d_st1_ids, size_t(MAX_BLK_ROWS) * 64u * 16u);
    ok = ok && dalloc(ctx->d_st1_vals, size_t(MAX_BLK_ROWS) * 64u * 16u);
    ok = ok && dalloc(ctx->d_st1_max, size_t(MAX_BLK_ROWS) * 64u);
    ok = ok && dalloc(ctx->d_st1_sum, size_t(MAX_BLK_ROWS) * 64u);
    ok = ok && dalloc(ctx->d_short_ids, size_t(MAX_BLK_ROWS) * DSPARK_SHORTLIST_K);
    ok = ok && dalloc(ctx->d_short_vals, size_t(MAX_BLK_ROWS) * DSPARK_SHORTLIST_K);
    ok = ok && dalloc(ctx->d_short_lse, MAX_BLK_ROWS);
    ok = ok && dalloc(ctx->d_base_conf, MAX_BLK_ROWS);

    ok = ok && dalloc(ctx->d_mk_q, MAX_MK_QUERIES);
    ok = ok && dalloc(ctx->d_mk_ids, size_t(MAX_MK_QUERIES) * DSPARK_TOPK_PER_PARENT);
    ok = ok && dalloc(ctx->d_mk_logits, size_t(MAX_MK_QUERIES) * DSPARK_TOPK_PER_PARENT);
    ok = ok && dalloc(ctx->d_mk_probs, size_t(MAX_MK_QUERIES) * DSPARK_TOPK_PER_PARENT);
    ok = ok && dalloc(ctx->d_mk_conf, MAX_MK_QUERIES);
    ok = ok && dalloc(ctx->d_out_tree, 1u);
    ok = ok && dalloc(ctx->d_gstate, 1u);

    ok = ok && halloc(ctx->h_blk_toks, MAX_BLK_ROWS);
    ok = ok && halloc(ctx->h_blk_pos, MAX_BLK_ROWS);
    ok = ok && halloc(ctx->h_ctx_pos, MAX_TAP_CHUNK);
    ok = ok && halloc(ctx->h_mk_q, MAX_MK_QUERIES);
    ok = ok && halloc(ctx->h_mk_ids, size_t(MAX_MK_QUERIES) * DSPARK_TOPK_PER_PARENT);
    ok = ok && halloc(ctx->h_mk_logits, size_t(MAX_MK_QUERIES) * DSPARK_TOPK_PER_PARENT);
    ok = ok && halloc(ctx->h_mk_probs, size_t(MAX_MK_QUERIES) * DSPARK_TOPK_PER_PARENT);
    ok = ok && halloc(ctx->h_mk_conf, MAX_MK_QUERIES);
    ok = ok && halloc(ctx->h_out_tree, 1u);
    ok = ok && halloc(ctx->h_gstate, 1u);
#if KIMI_DSPARK_GQA_TILED == 2
    ok = ok && dalloc(ctx->d_gqa_partials, dspark_gqa_tiled_partial_floats(MAX_BLK_ROWS, ctx->w.local_q_heads));
    ok = ok && dalloc(ctx->d_gqa_counters, dspark_gqa_tiled_counter_count(MAX_BLK_ROWS, ctx->w.local_q_heads));
    ok = ok && cudaMemset(ctx->d_gqa_counters, 0,
                          dspark_gqa_tiled_counter_count(MAX_BLK_ROWS, ctx->w.local_q_heads) * sizeof(uint32_t)) ==
                   cudaSuccess;
#endif

    if (ok) {
        ok = (cudaMemset(ctx->d_tp_tmp, 0, size_t(MAX_BLK_ROWS) * DSPARK_HIDDEN * sizeof(__nv_bfloat16)) == cudaSuccess);
    }
    if (ok) {
        ctx->events_ok = true;
        for (int i = 0; i < 7; i++) {
            if (cudaEventCreate(&ctx->ev[i]) != cudaSuccess) {
                ctx->events_ok = false;
                break;
            }
        }
    }
    if (!ok) {
        ctx->release();
        delete ctx;
        return KIMI_FAST_ERR_OOM;
    }
    launch_pack_draft_head(ctx->w.lm_head_w, ctx->w.lm_head_s, ctx->draft_weights,
                           ctx->draft_params, ctx->local_vocab, nullptr);
    KimiFastStatus st = (cudaGetLastError() == cudaSuccess && cudaStreamSynchronize(nullptr) == cudaSuccess)
                            ? KIMI_FAST_OK : KIMI_FAST_ERR_CUDA;
    if (st == KIMI_FAST_OK && ctx->w.draft_w6a8_layers) st = convert_layers_w6(ctx);
    if (st != KIMI_FAST_OK) {
        ctx->release();
        delete ctx;
        return st;
    }
    dspark_acceptance_estimator_init(&ctx->acceptance_est, 1u, 1u);
    ctx->margin_irls_enabled = false;
    *out_ctx = ctx;
    return KIMI_FAST_OK;
}

void dspark_tree_reset(DSparkTreeCtx* ctx) {
    if (!ctx) return;
#if KIMI_DSPARK_CTX_WITH_TIP
    ctx->resident = {};
#endif
    ctx->kv_committed = 0u;
    ctx->kv_min_pos   = 0u;
}

void dspark_tree_set_kv_min_pos(DSparkTreeCtx* ctx, uint32_t min_pos) {
    if (!ctx) return;
    ctx->kv_min_pos = min_pos;
}

#if KIMI_DSPARK_CTX_WITH_TIP
KimiFastStatus dspark_tree_reserve_tips(DSparkTreeCtx* ctx) {
    if (!ctx || ctx->max_kv_len < DSPARK_SLIDING_WINDOW) return KIMI_FAST_ERR_INVALID_ARG;
    if (ctx->tip_storage) return KIMI_FAST_OK;
    size_t bytes = ctx->tip_directory.slots * ctx->tip_elems() * sizeof(*ctx->tip_storage);
    return cudaMalloc(reinterpret_cast<void**>(&ctx->tip_storage), bytes) == cudaSuccess ? KIMI_FAST_OK : KIMI_FAST_ERR_OOM;
}

uint32_t dspark_tree_has_tip(const DSparkTreeCtx* ctx, uint64_t node, uint32_t end) {
    return ctx && ctx->tip_directory.find(node, end) >= 0;
}

void dspark_tree_rewind_tip_range(DSparkTreeCtx* ctx, uint32_t pos) {
    if (ctx) ctx->resident.wrote(pos, pos, ctx->max_kv_len);
}

KimiFastStatus dspark_tree_save_tip(DSparkTreeCtx* ctx, uint64_t* previous, uint64_t node,
                                    uint32_t end, uint64_t incoming, cudaStream_t stream) {
    if (!ctx || !ctx->tip_storage || !previous) return KIMI_FAST_ERR_INVALID_ARG;
    auto rows = ctx->resident.at(end, DSPARK_SLIDING_WINDOW);
    rows.first = std::max(rows.first, ctx->kv_min_pos);
    const int slot = ctx->tip_directory.destination(node, rows, *previous, incoming);
    if (slot >= 0) {
        ctx->tip_directory.entries[slot] = {};
        auto rc = kimi::dspark::copy_tip_planes(ctx->d_k_cache, ctx->d_v_cache, ctx->max_kv_len, ctx->kv_dim,
            rows, ctx->tip_storage + size_t(slot) * ctx->tip_elems(), false, stream);
        if (rc != cudaSuccess) return KIMI_FAST_ERR_CUDA;
    }
    // The stream also holds any final tap projections. Publish only after all
    // writes to this snapshot have completed successfully.
    if (cudaGetLastError() != cudaSuccess || cudaStreamSynchronize(stream) != cudaSuccess)
        return KIMI_FAST_ERR_CUDA;
    if (slot >= 0) {
        ctx->tip_directory.entries[slot] = {node, rows};
        *previous = node;
    }
    return KIMI_FAST_OK;
}

KimiFastStatus dspark_tree_restore_tip(DSparkTreeCtx* ctx, uint64_t node, uint32_t end, cudaStream_t stream) {
    if (!ctx) return KIMI_FAST_ERR_INVALID_ARG;
    int slot = ctx->tip_directory.find(node, end);
    if (slot < 0) return KIMI_FAST_OK;
    auto rows = ctx->tip_directory.entries[slot].rows;
    auto rc = kimi::dspark::copy_tip_planes(ctx->d_k_cache, ctx->d_v_cache, ctx->max_kv_len, ctx->kv_dim,
        rows, ctx->tip_storage + size_t(slot) * ctx->tip_elems(), true, stream);
    if (rc != cudaSuccess || cudaStreamSynchronize(stream) != cudaSuccess) return KIMI_FAST_ERR_CUDA;
    ctx->resident = rows;
    ctx->kv_min_pos = rows.first;
    ctx->kv_committed = end;
    return KIMI_FAST_OK;
}
#endif

void dspark_tree_free(DSparkTreeCtx* ctx) {
    if (!ctx) return;
    ctx->release();
    delete ctx;
}

#if KIMI_DSPARK_STEP_VARIANTS
void dspark_tree_set_step_variants(DSparkTreeCtx* ctx, uint32_t mask) {
    if (!ctx) return;
    ctx->single_graphs.clear();
    ctx->batch_graphs.clear();
    ctx->step_variants = mask;
}

KimiFastStatus dspark_tree_read_step_outputs(DSparkTreeCtx* ctx, uint32_t rows, uint16_t* logits,
                                             uint32_t* short_ids, float* short_vals, float* short_lse,
                                             float* base_conf, cudaStream_t stream) {
    using namespace kimi::dspark;
    if (!ctx || rows == 0u || rows > MAX_BLK_ROWS) return KIMI_FAST_ERR_INVALID_ARG;
    cudaError_t err = cudaSuccess;
    auto get = [&](void* dst, const void* src, size_t bytes) {
        if (dst && err == cudaSuccess) err = cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, stream);
    };
    get(logits, ctx->d_logits, size_t(rows) * ctx->local_vocab * sizeof(uint16_t));
    get(short_ids, ctx->d_short_ids, size_t(rows) * DSPARK_SHORTLIST_K * sizeof(uint32_t));
    get(short_vals, ctx->d_short_vals, size_t(rows) * DSPARK_SHORTLIST_K * sizeof(float));
    get(short_lse, ctx->d_short_lse, size_t(rows) * sizeof(float));
    get(base_conf, ctx->d_base_conf, size_t(rows) * sizeof(float));
    if (err == cudaSuccess) err = cudaStreamSynchronize(stream);
    return err == cudaSuccess ? KIMI_FAST_OK : KIMI_FAST_ERR_CUDA;
}
#endif

KimiFastStatus dspark_tree_draft_step(
    DSparkTreeCtx* ctx,
    const __nv_bfloat16* target_taps_concat,
    uint32_t num_new_taps,
    uint32_t kv_len,
    uint32_t root_token,
    const DSparkDraftConfig* cfg,
    KimiStepState* out_step_state,
    DSparkDraftTree* out_draft_tree,
    DSparkStepTiming* out_timing,
    cudaStream_t stream)
{
    return draft_step_impl(ctx, target_taps_concat, nullptr, num_new_taps, kv_len,
                           root_token, cfg, out_step_state, out_draft_tree, out_timing, stream);
}

KimiFastStatus dspark_tree_draft_step_5ptrs(
    DSparkTreeCtx* ctx,
    const __nv_bfloat16* const target_taps[DSPARK_NUM_TAPS],
    uint32_t num_new_taps,
    uint32_t kv_len,
    uint32_t root_token,
    const DSparkDraftConfig* cfg,
    KimiStepState* out_step_state,
    DSparkDraftTree* out_draft_tree,
    DSparkStepTiming* out_timing,
    cudaStream_t stream)
{
    return draft_step_impl(ctx, nullptr, target_taps, num_new_taps, kv_len,
                           root_token, cfg, out_step_state, out_draft_tree, out_timing, stream);
}

void dspark_tree_quant_single_tap_state(
    const __nv_bfloat16* tap_bf16,
    uint8_t* out_q,
    uint8_t* out_s,
    const KimiStepState* d_state,
    uint32_t max_m,
    cudaStream_t stream)
{
    if (!tap_bf16 || !out_q || !out_s || max_m == 0u) return;
    kimi::dspark::launch_dspark_act_quant_state(
        tap_bf16, out_q, out_s, d_state, max_m, DSPARK_HIDDEN, stream);
}

void dspark_tree_fc_kslice_state(
    const uint8_t* xq,
    const uint8_t* xs,
    const uint8_t* w_fc_slice,
    const uint8_t* s_fc_slice,
    float* acc_f32,
    __nv_bfloat16* out_bf16,
    const KimiStepState* d_state,
    uint32_t max_m,
    uint32_t N_rows,
    uint32_t tap_idx,
    cudaStream_t stream)
{
    if (!xq || !xs || !w_fc_slice || !s_fc_slice || !acc_f32 ||
        max_m == 0u || N_rows == 0u || tap_idx >= DSPARK_NUM_TAPS) {
        return;
    }
    const uint32_t mode = (tap_idx == 0u) ? 0u : ((tap_idx + 1u == DSPARK_NUM_TAPS) ? 2u : 1u);
    if (mode == 2u && !out_bf16) return;
    kimi::dspark::launch_dspark_mxfp8_gemv_kslice(
        xq, xs, w_fc_slice, s_fc_slice, acc_f32, out_bf16,
        d_state, max_m, N_rows,
        DSPARK_HIDDEN, DSPARK_TAP_CONCAT, tap_idx * DSPARK_HIDDEN, mode, stream);
}

#if KIMI_DSPARK_FC_W6A8
void dspark_tree_fc_w6_kslice_state(
    const uint8_t* xq,
    const uint8_t* xs,
    const uint8_t* w6_fc_slice,
    const uint8_t* s_fc_slice,
    float* acc_f32,
    __nv_bfloat16* out_bf16,
    const KimiStepState* d_state,
    uint32_t max_m,
    uint32_t N_rows,
    uint32_t tap_idx,
    cudaStream_t stream)
{
    if (!xq || !xs || !w6_fc_slice || !s_fc_slice || !acc_f32 ||
        max_m == 0u || N_rows == 0u || tap_idx >= DSPARK_NUM_TAPS) {
        return;
    }
    const uint32_t mode = (tap_idx == 0u) ? 0u : ((tap_idx + 1u == DSPARK_NUM_TAPS) ? 2u : 1u);
    if (mode == 2u && !out_bf16) return;
    kimi::dspark::launch_dspark_w6a8_gemv_kslice(
        xq, xs, w6_fc_slice, s_fc_slice, acc_f32, out_bf16,
        d_state, max_m, N_rows,
        DSPARK_HIDDEN, DSPARK_TAP_CONCAT, tap_idx * DSPARK_HIDDEN, mode, stream);
}
#endif

KimiFastStatus dspark_tree_ingest_ctx_bf16(
    DSparkTreeCtx* ctx,
    const __nv_bfloat16* ctx_bf16,
    uint32_t num_taps,
    uint32_t start_pos,
    cudaStream_t stream)
{
    using namespace kimi::dspark;
    if (!ctx) return KIMI_FAST_ERR_INVALID_ARG;
    if (num_taps == 0u) return KIMI_FAST_OK;
    if (!ctx_bf16) return KIMI_FAST_ERR_INVALID_ARG;

    uint32_t max_chunk = std::max(1u, std::min(MAX_TAP_CHUNK, ctx->max_kv_len));
    uint32_t done = 0u;
    while (done < num_taps) {
        uint32_t chunk = std::min(num_taps - done, max_chunk);
        launch_dspark_rmsnorm_quant(ctx_bf16 + uint64_t(done) * DSPARK_HIDDEN,
                                    ctx->w.hidden_norm, nullptr,
                                    ctx->d_ctx_q, ctx->d_ctx_s, chunk, DSPARK_HIDDEN, stream);
        for (uint32_t l = 0u; l < DSPARK_NUM_LAYERS; l++) {
            const auto& L = ctx->w.layers[l];
            Mxfp8Seg kv_segs[2] = {
                {L.w_k, L.s_k, ctx->d_k_ctx_tmp, ctx->kv_dim, 0u},
                {L.w_v, L.s_v, ctx->d_v_ctx_tmp, ctx->kv_dim, 0u}
            };
            layer_gemv(ctx, ctx->d_ctx_q, ctx->d_ctx_s, kv_segs, 2u, chunk, DSPARK_HIDDEN, stream);
            launch_dspark_qk_norm_rope(
                ctx->d_k_ctx_tmp, L.k_norm, nullptr, chunk, ctx->w.local_kv_heads,
                ctx->d_k_cache[l], ctx->d_v_ctx_tmp, ctx->d_v_cache[l],
                ctx->max_kv_len, stream, start_pos + done);
        }
        done += chunk;
    }
    ctx->record_ingest(start_pos, start_pos + num_taps);
    return KIMI_FAST_OK;
}

KimiFastStatus dspark_tree_draft_step_ctx_bf16(
    DSparkTreeCtx* ctx,
    const __nv_bfloat16* ctx_bf16,
    uint32_t num_new_taps,
    uint32_t kv_len,
    uint32_t root_token,
    const DSparkDraftConfig* cfg,
    KimiStepState* out_step_state,
    DSparkDraftTree* out_draft_tree,
    DSparkStepTiming* out_timing,
    cudaStream_t stream)
{
    return draft_step_impl(ctx, nullptr, nullptr, num_new_taps, kv_len,
                           root_token, cfg, out_step_state, out_draft_tree, out_timing, stream, ctx_bf16);
}

void dspark_tree_ttt_update_async(
    DSparkTreeCtx*, const uint32_t*, uint32_t, cudaStream_t)
{
    // Retained for callers of the draft-tree ABI.
}

void dspark_tree_enable_margin_irls(
    DSparkTreeCtx* ctx, uint32_t enable, uint32_t warm_start)
{
    if (!ctx) return;
    kimi::dspark::init_estimator(&ctx->acceptance_est, warm_start, 1u, ctx->turbo);
    ctx->margin_irls_enabled = (enable != 0u);
}

void dspark_tree_get_acceptance_estimator(
    const DSparkTreeCtx* ctx, DSparkAcceptanceEstimator* out_est)
{
    if (!ctx || !out_est) return;
    *out_est = ctx->acceptance_est;
}

void dspark_tree_set_acceptance_estimator(
    DSparkTreeCtx* ctx, const DSparkAcceptanceEstimator* est, uint32_t enable)
{
    if (!ctx) return;
    if (est) ctx->acceptance_est = *est;
    ctx->margin_irls_enabled = (enable != 0u);
}

uint32_t dspark_tree_observe_verify(
    DSparkTreeCtx* ctx,
    const DSparkDraftTree* tree,
    const uint32_t* acc_draft,
    const uint32_t* acc_path,
    uint32_t n_draft,
    uint32_t bonus_token,
    uint32_t sam_node_mask)
{
    if (!ctx || !ctx->margin_irls_enabled) return 0u;
    return dspark_acceptance_estimator_observe_tree(
        &ctx->acceptance_est, tree, acc_draft, acc_path, n_draft, bonus_token, sam_node_mask);
}

uint32_t dspark_tree_step_irls(DSparkTreeCtx* ctx)
{
    if (!ctx || !ctx->margin_irls_enabled) return 0u;
    return dspark_acceptance_estimator_step_end(&ctx->acceptance_est);
}

uint32_t dspark_tree_observe_step(
    DSparkTreeCtx* ctx,
    DSparkAcceptanceEstimator* est,
    const DSparkDraftTree* tree,
    const uint32_t* acc_draft,
    const uint32_t* acc_path,
    uint32_t n_draft,
    uint32_t bonus_token,
    uint32_t sam_node_mask)
{
    if (!ctx || !ctx->margin_irls_enabled) return 0u;
    return dspark_acceptance_estimator_observe_step(
        est ? est : &ctx->acceptance_est, tree, acc_draft, acc_path, n_draft, bonus_token, sam_node_mask);
}

void dspark_tree_reset_acceptance_estimator(DSparkTreeCtx* ctx)
{
    if (!ctx) return;
    kimi::dspark::init_estimator(&ctx->acceptance_est, ctx->acceptance_est.warm_started,
                                 ctx->acceptance_est.with_margin, ctx->turbo);
}

KimiFastStatus dspark_tree_init_multi_slots(
    DSparkTreeCtx* ctx, uint32_t num_slots, uint32_t slot_kv_window)
{
    using namespace kimi::dspark;
    if (!ctx || num_slots == 0u || num_slots > DSPARK_MULTI_KV_SLOTS ||
        slot_kv_window < 64u || slot_kv_window > DSPARK_SLIDING_WINDOW) {
        return KIMI_FAST_ERR_INVALID_ARG;
    }
    if (ctx->d_slot_k_slab != nullptr &&
        ctx->multi_num_slots >= num_slots &&
        ctx->multi_kv_window >= slot_kv_window) {
        return KIMI_FAST_OK;
    }
    ctx->batch_graphs.clear();
    if (ctx->d_slot_k_slab)     { cudaFree(ctx->d_slot_k_slab);         ctx->d_slot_k_slab     = nullptr; }
    if (ctx->d_slot_v_slab)     { cudaFree(ctx->d_slot_v_slab);         ctx->d_slot_v_slab     = nullptr; }
    if (ctx->d_batch_meta)      { cudaFree(ctx->d_batch_meta);          ctx->d_batch_meta      = nullptr; }
    if (ctx->d_batch_out_trees) { cudaFree(ctx->d_batch_out_trees);     ctx->d_batch_out_trees = nullptr; }
    if (ctx->h_batch_meta)      { cudaFreeHost(ctx->h_batch_meta);      ctx->h_batch_meta      = nullptr; }
    if (ctx->h_batch_out_trees) { cudaFreeHost(ctx->h_batch_out_trees); ctx->h_batch_out_trees = nullptr; }
    ctx->multi_num_slots = 0u;
    ctx->multi_kv_window = 0u;

    const size_t slab_elems = size_t(num_slots) * DSPARK_NUM_LAYERS * size_t(slot_kv_window) * size_t(ctx->kv_dim);
    bool ok =
        (cudaMalloc(reinterpret_cast<void**>(&ctx->d_slot_k_slab), slab_elems * sizeof(__nv_bfloat16)) == cudaSuccess) &&
        (cudaMalloc(reinterpret_cast<void**>(&ctx->d_slot_v_slab), slab_elems * sizeof(__nv_bfloat16)) == cudaSuccess) &&
        (cudaMalloc(reinterpret_cast<void**>(&ctx->d_batch_meta), sizeof(DSparkBatchMeta)) == cudaSuccess) &&
        (cudaMalloc(reinterpret_cast<void**>(&ctx->d_batch_out_trees), size_t(std::min(num_slots, DSPARK_MULTI_MAX_SLOTS)) * sizeof(DSparkDraftTree)) == cudaSuccess) &&
        (cudaMallocHost(reinterpret_cast<void**>(&ctx->h_batch_meta), sizeof(DSparkBatchMeta)) == cudaSuccess) &&
        (cudaMallocHost(reinterpret_cast<void**>(&ctx->h_batch_out_trees), size_t(std::min(num_slots, DSPARK_MULTI_MAX_SLOTS)) * sizeof(DSparkDraftTree)) == cudaSuccess);
    if (!ok) {
        if (ctx->d_slot_k_slab)     { cudaFree(ctx->d_slot_k_slab);         ctx->d_slot_k_slab     = nullptr; }
        if (ctx->d_slot_v_slab)     { cudaFree(ctx->d_slot_v_slab);         ctx->d_slot_v_slab     = nullptr; }
        if (ctx->d_batch_meta)      { cudaFree(ctx->d_batch_meta);          ctx->d_batch_meta      = nullptr; }
        if (ctx->d_batch_out_trees) { cudaFree(ctx->d_batch_out_trees);     ctx->d_batch_out_trees = nullptr; }
        if (ctx->h_batch_meta)      { cudaFreeHost(ctx->h_batch_meta);      ctx->h_batch_meta      = nullptr; }
        if (ctx->h_batch_out_trees) { cudaFreeHost(ctx->h_batch_out_trees); ctx->h_batch_out_trees = nullptr; }
        return KIMI_FAST_ERR_OOM;
    }
    ctx->multi_num_slots = num_slots;
    ctx->multi_kv_window = slot_kv_window;
    for (uint32_t s = 0u; s < DSPARK_MULTI_KV_SLOTS; s++) {
        ctx->multi_slot_kv_min[s]    = 0u;
        ctx->multi_slot_valid_end[s] = 0u;
    }
    return KIMI_FAST_OK;
}

void dspark_tree_reset_slot(DSparkTreeCtx* ctx, uint32_t slot_id, uint32_t kv_min_pos) {
    if (!ctx || slot_id >= DSPARK_MULTI_KV_SLOTS) return;
    ctx->multi_slot_kv_min[slot_id]    = kv_min_pos;
    ctx->multi_slot_valid_end[slot_id] = kv_min_pos;
}

void dspark_tree_get_batch_graph_stats(
    const DSparkTreeCtx* ctx,
    uint64_t* out_captures,
    uint64_t* out_replays,
    uint32_t* out_cached)
{
    if (out_captures) *out_captures = ctx ? ctx->batch_graphs.captures : 0ull;
    if (out_replays) *out_replays = ctx ? ctx->batch_graphs.replays : 0ull;
    if (out_cached) *out_cached = ctx ? uint32_t(ctx->batch_graphs.entries.size()) : 0u;
}

static KimiFastStatus record_batch_drafts(DSparkTreeCtx* ctx, uint32_t total_blk_rows, uint32_t num_reqs,
                                         uint32_t total_tap_rows, bool projected, cudaStream_t stream) {
    using namespace kimi::dspark;
    auto ingest = [&](uint32_t start, uint32_t count) {
        auto rows = ctx->d_batch_meta->tap_rows + start;
        if (projected) {
            launch_dspark_projected_taps(rows, ctx->w.hidden_norm, ctx->d_ctx_q, ctx->d_ctx_s, count, stream);
        } else {
            launch_dspark_taps5_quant_batched(rows, ctx->d_tap_q, ctx->d_tap_s, count, 0u, ctx->fc_in, stream);
            auto status = run_dspark_fc_project(ctx, count, stream);
            if (status != KIMI_FAST_OK) return status;
            launch_dspark_rmsnorm_quant(ctx->d_ctx_bf16, ctx->w.hidden_norm, nullptr, ctx->d_ctx_q,
                                        ctx->d_ctx_s, count, DSPARK_HIDDEN, stream);
        }
        return KIMI_FAST_OK;
    };
    // 1) Batched tap ingestion across all streams (<=16 rows fused into layer loop; >16 chunked upfront)
    uint32_t inline_ctx_rows = 0u;
    if (total_tap_rows > MAX_BLK_ROWS) {
        uint32_t done = 0u;
        while (done < total_tap_rows) {
            uint32_t chunk = std::min<uint32_t>(total_tap_rows - done, MAX_BLK_ROWS);
            auto status = ingest(done, chunk);
            if (status != KIMI_FAST_OK) return status;
            for (uint32_t l = 0u; l < DSPARK_NUM_LAYERS; l++) {
                const auto& L = ctx->w.layers[l];
                Mxfp8Seg kv_segs[2] = {
                    {L.w_k, L.s_k, ctx->d_k_ctx_tmp, ctx->kv_dim, 0u},
                    {L.w_v, L.s_v, ctx->d_v_ctx_tmp, ctx->kv_dim, 0u}
                };
                layer_gemv(ctx, ctx->d_ctx_q, ctx->d_ctx_s, kv_segs, 2u, chunk, DSPARK_HIDDEN, stream);
                launch_dspark_qk_norm_rope_scatter(
                    ctx->d_k_ctx_tmp, L.k_norm, ctx->d_batch_meta->tap_rows + done,
                    chunk, ctx->w.local_kv_heads, l, ctx->multi_kv_window,
                    ctx->d_slot_k_slab, ctx->d_v_ctx_tmp, ctx->d_slot_v_slab, stream);
            }
            done += chunk;
        }
    } else if (total_tap_rows > 0u) {
        auto status = ingest(0u, total_tap_rows);
        if (status != KIMI_FAST_OK) return status;
        inline_ctx_rows = total_tap_rows;
    }

    // 2) Batched 1-pass eager 5-layer DSpark backbone across all total_blk_rows <= 16
    launch_dspark_embed_gather(ctx->w.embed_tokens, ctx->d_batch_meta->blk_toks, ctx->d_x, total_blk_rows, stream);
    const bool use_tp = (ctx->w.allreduce_fn != nullptr);
    bool x_q_ready = false;  // d_x_q / d_x_s already hold the next norm of d_x (fused TP residual epilogue)

    for (uint32_t l = 0u; l < DSPARK_NUM_LAYERS; l++) {
        const auto& L = ctx->w.layers[l];

        if (inline_ctx_rows > 0u) {
            Mxfp8Seg kv_segs[2] = {
                {L.w_k, L.s_k, ctx->d_k_ctx_tmp, ctx->kv_dim, 0u},
                {L.w_v, L.s_v, ctx->d_v_ctx_tmp, ctx->kv_dim, 0u}
            };
            layer_gemv(ctx, ctx->d_ctx_q, ctx->d_ctx_s, kv_segs, 2u, inline_ctx_rows, DSPARK_HIDDEN, stream);
            launch_dspark_qk_norm_rope_scatter(
                ctx->d_k_ctx_tmp, L.k_norm, ctx->d_batch_meta->tap_rows,
                inline_ctx_rows, ctx->w.local_kv_heads, l, ctx->multi_kv_window,
                ctx->d_slot_k_slab, ctx->d_v_ctx_tmp, ctx->d_slot_v_slab, stream);
        }

        if (!x_q_ready) {
            launch_dspark_rmsnorm_quant(ctx->d_x, L.input_ln, nullptr, ctx->d_x_q, ctx->d_x_s,
                                        total_blk_rows, DSPARK_HIDDEN, stream);
        }
        Mxfp8Seg qkv_segs[3] = {
            {L.w_q, L.s_q, ctx->d_q,     ctx->q_dim,  0u},
            {L.w_k, L.s_k, ctx->d_k_blk, ctx->kv_dim, 0u},
            {L.w_v, L.s_v, ctx->d_v_blk, ctx->kv_dim, 0u}
        };
        layer_gemv(ctx, ctx->d_x_q, ctx->d_x_s, qkv_segs, 3u, total_blk_rows, DSPARK_HIDDEN, stream);

        launch_dspark_qk_norm_rope(
            ctx->d_q, L.q_norm, ctx->d_batch_meta->blk_pos, total_blk_rows, ctx->w.local_q_heads,
            nullptr, nullptr, nullptr, 0u, stream);
        launch_dspark_qk_norm_rope(
            ctx->d_k_blk, L.k_norm, ctx->d_batch_meta->blk_pos, total_blk_rows, ctx->w.local_kv_heads,
            nullptr, nullptr, nullptr, 0u, stream);

        launch_dspark_gqa_causal_quant_batched(
            ctx->d_q, ctx->d_k_blk, ctx->d_v_blk,
            ctx->d_slot_k_slab, ctx->d_slot_v_slab,
            l, ctx->multi_kv_window,
            ctx->d_batch_meta->gqa_descs, ctx->d_batch_meta->row_to_req,
            ctx->d_batch_meta->blk_pos, total_blk_rows,
            ctx->w.local_q_heads, ctx->w.local_kv_heads,
            ctx->d_attn_q, ctx->d_attn_s, stream);

        bool post_ready = false;
        if (!use_tp) {
            Mxfp8Seg o_seg = {L.w_o, L.s_o, ctx->d_x, DSPARK_HIDDEN, 1u};
            layer_gemv(ctx, ctx->d_attn_q, ctx->d_attn_s, &o_seg, 1u, total_blk_rows, ctx->q_dim, stream);
        } else {
            Mxfp8Seg o_seg = {L.w_o, L.s_o, ctx->d_tp_tmp, DSPARK_HIDDEN, 0u};
            layer_gemv(ctx, ctx->d_attn_q, ctx->d_attn_s, &o_seg, 1u, total_blk_rows, ctx->q_dim, stream);
            if (ctx->w.allreduce_fn(ctx->w.allreduce_user, ctx->d_tp_tmp, total_blk_rows, DSPARK_HIDDEN, stream) != 0) {
                return KIMI_FAST_ERR_RDMA;
            }
            post_ready = fused_residual_norm(ctx, total_blk_rows, L.post_ln, nullptr, stream);
            if (!post_ready) launch_dspark_add_residual(ctx->d_x, ctx->d_tp_tmp, total_blk_rows, DSPARK_HIDDEN, stream);
        }

        if (!post_ready) {
            launch_dspark_rmsnorm_quant(ctx->d_x, L.post_ln, nullptr, ctx->d_x_q, ctx->d_x_s,
                                        total_blk_rows, DSPARK_HIDDEN, stream);
        }
        Mxfp8Seg mlp1[2] = {
            {L.w_gate, L.s_gate, ctx->d_gate, ctx->inter_dim, 0u},
            {L.w_up,   L.s_up,   ctx->d_up,   ctx->inter_dim, 0u}
        };
        layer_gemv(ctx, ctx->d_x_q, ctx->d_x_s, mlp1, 2u, total_blk_rows, DSPARK_HIDDEN, stream);
        launch_dspark_swiglu_quant(ctx->d_gate, ctx->d_up, ctx->d_mlp_q, ctx->d_mlp_s,
                                   total_blk_rows, ctx->inter_dim, stream);
        x_q_ready = false;
        if (!use_tp) {
            Mxfp8Seg d_seg = {L.w_down, L.s_down, ctx->d_x, DSPARK_HIDDEN, 1u};
            layer_gemv(ctx, ctx->d_mlp_q, ctx->d_mlp_s, &d_seg, 1u, total_blk_rows, ctx->inter_dim, stream);
        } else {
            Mxfp8Seg d_seg = {L.w_down, L.s_down, ctx->d_tp_tmp, DSPARK_HIDDEN, 0u};
            layer_gemv(ctx, ctx->d_mlp_q, ctx->d_mlp_s, &d_seg, 1u, total_blk_rows, ctx->inter_dim, stream);
            if (ctx->w.allreduce_fn(ctx->w.allreduce_user, ctx->d_tp_tmp, total_blk_rows, DSPARK_HIDDEN, stream) != 0) {
                return KIMI_FAST_ERR_RDMA;
            }
            const bool last = l + 1u == DSPARK_NUM_LAYERS;
            x_q_ready = fused_residual_norm(ctx, total_blk_rows,
                                            last ? ctx->w.final_norm : ctx->w.layers[l + 1u].input_ln,
                                            last ? ctx->d_x_norm : nullptr, stream);
            if (!x_q_ready) launch_dspark_add_residual(ctx->d_x, ctx->d_tp_tmp, total_blk_rows, DSPARK_HIDDEN, stream);
        }
    }

    // 3) Final Norm + LM Head + Top-256 Shortlist Merge + Base Conf + Multi-CTA SpecTree Build
    if (!x_q_ready) {
        launch_dspark_rmsnorm_quant(ctx->d_x, ctx->w.final_norm, ctx->d_x_norm,
                                    ctx->d_x_q, ctx->d_x_s, total_blk_rows, DSPARK_HIDDEN, stream);
    }
    launch_draft_int4_head(ctx->draft_weights, ctx->draft_params, ctx->d_x_q, ctx->d_x_s,
                           ctx->draft_act, ctx->draft_factors, ctx->d_logits, total_blk_rows, ctx->local_vocab, stream);
    launch_dspark_vocab_top256(
        ctx->d_logits, total_blk_rows, ctx->w.vocab_offset, ctx->local_vocab,
        ctx->d_st1_ids, ctx->d_st1_vals, ctx->d_st1_max, ctx->d_st1_sum,
        ctx->d_short_ids, ctx->d_short_vals, ctx->d_short_lse, stream);
    if (ctx->w.shortlist_merge_fn) {
        if (ctx->w.shortlist_merge_fn(ctx->w.shortlist_merge_user,
                                      ctx->d_short_ids, ctx->d_short_vals,
                                      ctx->d_short_lse, total_blk_rows, stream) != 0) {
            return KIMI_FAST_ERR_RDMA;
        }
    }
    if (ctx->w.conf_w) {
        launch_dspark_conf_base(ctx->d_x_norm, ctx->w.conf_w, ctx->w.conf_b,
                                ctx->d_base_conf, total_blk_rows, stream);
    }

    launch_dspark_coupled_gumbel_shortlist_batched(
        ctx->d_batch_meta->tree_params, num_reqs, ctx->d_short_ids, ctx->d_short_vals, stream);
    launch_dspark_build_spectree_gpu_batched(
        ctx->d_batch_meta->tree_params, num_reqs,
        ctx->d_short_ids, ctx->d_short_vals,
        ctx->w.markov_w1, ctx->w.markov_w2,
        ctx->w.conf_w, ctx->w.conf_w ? ctx->d_base_conf : nullptr,
        ctx->d_batch_out_trees, stream);

    return KIMI_FAST_OK;
}

static KimiFastStatus prepare_batch_drafts(
    DSparkTreeCtx* ctx, const DSparkBatchSeqReq* reqs, uint32_t num_reqs,
    uint32_t use_confidence, uint32_t adaptive, uint32_t* new_valid_end,
    bool projected, cudaStream_t stream)
{
    using namespace kimi::dspark;
    if (!reqs || num_reqs == 0u || num_reqs > DSPARK_MULTI_MAX_SLOTS || num_reqs > ctx->multi_num_slots ||
        !ctx->d_slot_k_slab || !ctx->d_slot_v_slab || !ctx->d_batch_meta || !ctx->h_batch_meta) {
        return KIMI_FAST_ERR_INVALID_ARG;
    }

    BatchDSparkGraphState& hm = *ctx->h_batch_meta;
    std::memset(&hm, 0, sizeof(hm));

    uint32_t total_blk_rows = 0u;
    uint32_t total_tap_rows = 0u;
    uint32_t used_slot_mask = 0u;
    const bool use_conf = (use_confidence != 0u) && (ctx->w.conf_w != nullptr);

    for (uint32_t q = 0u; q < num_reqs; q++) {
        const auto& r = reqs[q];
        if (r.slot_id >= ctx->multi_num_slots || r.draft_len == 0u ||
            r.draft_len > ctx->w.block_size || total_blk_rows + r.draft_len > MAX_BLK_ROWS ||
            r.n_pending_taps > DSPARK_MULTI_MAX_TAPS_PER_SLOT ||
            total_tap_rows + r.n_pending_taps > DSPARK_BATCH_MAX_TAPS ||
            (used_slot_mask & (1u << r.slot_id)) != 0u) {
            return KIMI_FAST_ERR_INVALID_ARG;
        }
        used_slot_mask |= (1u << r.slot_id);
        const uint32_t eff_kv_min = std::max(r.kv_min_pos, ctx->multi_slot_kv_min[r.slot_id]);
        const uint32_t cur_valid  = std::max(ctx->multi_slot_valid_end[r.slot_id], eff_kv_min);
        if (r.n_pending_taps > 0u) {
            if ((projected && !r.d_taps[0]) || r.tap_start_pos > cur_valid) {
                return KIMI_FAST_ERR_INVALID_ARG;
            }
            new_valid_end[q] = std::max(cur_valid, r.tap_start_pos + r.n_pending_taps);
        } else {
            new_valid_end[q] = cur_valid;
        }
        if (r.anchor_pos > new_valid_end[q]) {
            return KIMI_FAST_ERR_INVALID_ARG;
        }
        for (uint32_t k = 0u; k < r.n_pending_taps; k++) {
            auto& tr = hm.tap_rows[total_tap_rows++];
            for (uint32_t ti = 0u; ti < DSPARK_NUM_TAPS; ti++) {
                tr.p[ti] = r.d_taps[ti] ? (r.d_taps[ti] + uint64_t(k) * DSPARK_HIDDEN) : nullptr;
            }
            tr.slot_id = r.slot_id;
            tr.abs_pos = r.tap_start_pos + k;
        }

        const uint32_t r0 = total_blk_rows;
        hm.gqa_descs[q].slot_id    = r.slot_id;
        hm.gqa_descs[q].row_start  = r0;
        hm.gqa_descs[q].row_count  = r.draft_len;
        hm.gqa_descs[q].ctx_kv_len = r.anchor_pos;
        hm.gqa_descs[q].ctx_kv_min = eff_kv_min;

        hm.blk_toks[r0]   = r.anchor_token;
        hm.blk_pos[r0]    = r.anchor_pos;
        hm.row_to_req[r0] = q;
        for (uint32_t i = 1u; i < r.draft_len; i++) {
            hm.blk_toks[r0 + i]   = ctx->w.mask_token_id;
            hm.blk_pos[r0 + i]    = r.anchor_pos + i;
            hm.row_to_req[r0 + i] = q;
        }
        total_blk_rows += r.draft_len;

        uint32_t B_q = std::min(std::max(r.tree_budget, 1u), DSPARK_MAX_TREE_NODES);
        uint32_t W_q = std::min(std::max(r.width_W, 1u), DSPARK_TOPK_PER_PARENT);
        uint32_t D_q = std::min(std::max(r.max_depth, 1u), r.draft_len);
        auto& gp = hm.tree_params[q];
        gp.root_token           = r.anchor_token;
        gp.root_kv_len          = r.anchor_pos;
        gp.budget_B             = B_q;
        gp.width_W              = W_q;
        gp.depth_D              = D_q;
        gp.block_size           = r.draft_len;
        gp.full_vocab           = ctx->w.full_vocab;
        gp.use_conf             = use_conf ? 1u : 0u;
        gp.ran_beam2            = 0u;
        gp.num_forks            = 0u;
        gp.adaptive             = adaptive ? 1u : 0u;
        gp.shortlist_row_offset = r0;
        if (r.temperature > 0.0f && std::isfinite(r.temperature)) {
            gp.gumbel_temp    = r.temperature;
            gp.gumbel_seed_lo = static_cast<uint32_t>(r.seed);
            gp.gumbel_seed_hi = static_cast<uint32_t>(r.seed >> 32u);
        }
        fill_margin_irls_params(ctx, r.acceptance_est, gp);
    }

    hm.total_tap_rows = total_tap_rows;
    hm.total_blk_rows = total_blk_rows;
    hm.num_reqs       = num_reqs;

    if (cudaMemcpyAsync(ctx->d_batch_meta, ctx->h_batch_meta, sizeof(DSparkBatchMeta),
                        cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        return KIMI_FAST_ERR_CUDA;
    }

    return KIMI_FAST_OK;
}

static KimiFastStatus build_batch_drafts(
    DSparkTreeCtx* ctx, const DSparkBatchSeqReq* reqs, uint32_t num_reqs,
    uint32_t use_confidence, uint32_t adaptive, DSparkDraftTree* out_trees,
    bool projected, cudaStream_t stream)
{
    if (!ctx) return KIMI_FAST_ERR_INVALID_ARG;
    uint32_t new_valid_end[DSPARK_MULTI_MAX_SLOTS] = {};
    auto status = out_trees ? prepare_batch_drafts(ctx, reqs, num_reqs, use_confidence, adaptive,
                                                  new_valid_end, projected, stream) : KIMI_FAST_ERR_INVALID_ARG;
    // Request validation is replicated, so invalid requests miss the cache on every rank and vote.
    // A staging upload failure is rank-local and peers may already be replaying: fail closed.
    if (status == KIMI_FAST_ERR_CUDA) return check_draft(ctx, status);
    const auto* meta = ctx->h_batch_meta;
    const auto rows = status == KIMI_FAST_OK ? meta->total_blk_rows : 0u;
    const auto taps = status == KIMI_FAST_OK ? meta->total_tap_rows : 0u;
    status = launch_draft_graph(ctx, ctx->batch_graphs, {rows, num_reqs, taps, projected, nullptr},
                                status, stream, [&]() {
        return record_batch_drafts(ctx, rows, num_reqs, taps, projected, stream);
    });
    if (status != KIMI_FAST_OK) return status;
    if (cudaMemcpyAsync(ctx->h_batch_out_trees, ctx->d_batch_out_trees,
                        size_t(num_reqs) * sizeof(DSparkDraftTree),
                        cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
        cudaStreamSynchronize(stream) != cudaSuccess) {
        return check_draft(ctx, KIMI_FAST_ERR_CUDA);
    }
    // A peer fault raised during graph execution must veto slot advancement and tree publication.
    status = check_draft(ctx, KIMI_FAST_OK);
    if (status != KIMI_FAST_OK) return status;
    for (uint32_t q = 0u; q < num_reqs; q++) {
        ctx->multi_slot_valid_end[reqs[q].slot_id] = new_valid_end[q];
    }
    std::memcpy(out_trees, ctx->h_batch_out_trees, size_t(num_reqs) * sizeof(DSparkDraftTree));
    return KIMI_FAST_OK;
}

KimiFastStatus dspark_tree_build_batched_1pass(
    DSparkTreeCtx* ctx,
    const DSparkBatchSeqReq* reqs,
    uint32_t num_reqs,
    uint32_t use_confidence,
    uint32_t adaptive,
    DSparkDraftTree* out_trees,
    cudaStream_t stream)
{
    return build_batch_drafts(ctx, reqs, num_reqs, use_confidence, adaptive, out_trees, false, stream);
}

KimiFastStatus dspark_tree_build_batched_projected_1pass(
    DSparkTreeCtx* ctx,
    const DSparkBatchSeqReq* reqs,
    uint32_t num_reqs,
    uint32_t use_confidence,
    uint32_t adaptive,
    DSparkDraftTree* out_trees,
    cudaStream_t stream)
{
    return build_batch_drafts(ctx, reqs, num_reqs, use_confidence, adaptive, out_trees, true, stream);
}

}  // extern "C"
