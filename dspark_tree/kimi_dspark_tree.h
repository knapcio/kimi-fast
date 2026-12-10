// kimi_dspark_tree.h — Standalone GPU DSpark + Top-256 Markov + Best-First SpecTree
// + 100% Lossless (KL = 0.0) Tree Verifier for Kimi-K3.1-Pro on Blackwell GB10 (sm_121a).
//
// Zero-conflict module under dspark_tree/: reads KimiStepState / LoadedDSpark from
// ../include/kimi_fast.h and ../include/kimi_loader.h without modifying src/ or include/.
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>
#include "../include/kimi_fast.h"
#include "dspark_step_variants.h"
#include "../include/kimi_dspark_tip.h"

// Reserve a one-pass C=1 verify row for the main depth-2 token's runner-up.
#ifndef KIMI_TREE_D2_SIBLING
#define KIMI_TREE_D2_SIBLING 0
#endif
#if KIMI_TREE_D2_SIBLING != 0 && KIMI_TREE_D2_SIBLING != 1
#error "KIMI_TREE_D2_SIBLING must be 0 or 1"
#endif

#ifdef __cplusplus
extern "C" {
#endif

// ============================================================================
// Kimi-K3.1-Pro-DSpark Architecture Constants
// ============================================================================
#define DSPARK_HIDDEN           7168u
#define DSPARK_NUM_TAPS         5u
#define DSPARK_TAP_CONCAT       35840u   // 5 * 7168
#define DSPARK_NUM_LAYERS       5u
#define DSPARK_Q_HEADS          96u
#define DSPARK_KV_HEADS         16u
#define DSPARK_HEAD_DIM         64u
#define DSPARK_Q_DIM            6144u    // 96 * 64
#define DSPARK_KV_DIM           1024u    // 16 * 64
#define DSPARK_INTERMEDIATE     14336u
#define DSPARK_VOCAB            163840u
#define DSPARK_BLOCK_SIZE       7u       // 1 anchor + 6 mask tokens (sample_from_anchor=true)
#define DSPARK_MASK_TOKEN       163839u
#define DSPARK_MARKOV_RANK      512u
#define DSPARK_CONF_IN_DIM      7680u    // 7168 + 512
#define DSPARK_SHORTLIST_K      256u
#define DSPARK_SLIDING_WINDOW   2048u
#define DSPARK_MAX_TREE_NODES   KIMI_MAX_DECODE_M  // 16
#define DSPARK_MAX_BEAM_FORKS   2u       // Pass 2 batches 2 forks x 7 = 14 <= 16 rows
#define DSPARK_TOPK_PER_PARENT  8u
#define DSPARK_RMS_EPS          1e-5f
#define DSPARK_ROPE_THETA       10000.0f
#define DSPARK_MULTI_MAX_SLOTS         8u   // Maximum requests in one draft launch
#define DSPARK_MULTI_KV_SLOTS          16u  // Two groups of eight requests share the same KV budget
#define DSPARK_MULTI_MAX_TAPS_PER_SLOT 8u   // Max pending accepted taps per slot (B_seq <= 8)

// ============================================================================
// Top-2 Logit Margin + Warm-Started 6-Parameter Damped Newton-IRLS Constants
// ============================================================================
#define DSPARK_IRLS_NUM_BINS         5u      // 1 shared slope + 5 depth intercepts (0..3, 4+) = 6 params
#define DSPARK_MARGIN_GAIN           2.0f    // logit(p_head) + 2.0 * log(1 + margin)
#define DSPARK_MARGIN_CAP            64.0f   // upper clamp on top1 - top2 logit margin
#define DSPARK_MAX_LOG_ODDS          40.0f   // symmetric feature clamp [-40, 40]
#define DSPARK_CONF_EPS              1e-6f   // raw head probability clamp [1e-6, 1 - 1e-6]
// Measurement: 1 = every rank prints the observations fed to the acceptance estimator ("P2OBS" lines on stderr).
#ifndef DSPARK_IRLS_OBS_LOG
#define DSPARK_IRLS_OBS_LOG 0
#endif
#ifndef DSPARK_IRLS_REFIT_INTERVAL
#define DSPARK_IRLS_REFIT_INTERVAL   100u    // decode steps between Newton-IRLS refits
#endif
#define DSPARK_IRLS_DAMPING          50.0f   // n / (n + 50) per-round step damping
#define DSPARK_IRLS_L2               1e-3f   // ridge regularization on arrowhead Newton solve
#define DSPARK_IRLS_INFO_RETENTION   0.75f   // exponential Fisher curvature retention (~400-step horizon)
#ifndef DSPARK_IRLS_WARM_CURVATURE
#define DSPARK_IRLS_WARM_CURVATURE   40.0f   // warm prior diagonal Fisher curvature on intercepts
#endif
#ifndef DSPARK_IRLS_WARM_COUNTS
#define DSPARK_IRLS_WARM_COUNTS      200.0f  // warm prior observation counts per depth bin
#endif
#define DSPARK_IRLS_MAX_STEP         1.0f    // trust-region max delta per refit
#define DSPARK_IRLS_MAX_SLOPE        4.0f    // slope upper bound [0, 4]
#define DSPARK_IRLS_MAX_INTERCEPT    8.0f    // intercept bounds [-8, 8]
// Warm prior of the margin estimator: the state every sequence starts from when estimators are per sequence, so it
// decides draft widths for the first refit interval of every request. Build-time overridable for calibration A/Bs
// (all ranks must use the same values: they change the verify shape).
#ifndef DSPARK_WARM_MARGIN_SLOPE
#define DSPARK_WARM_MARGIN_SLOPE     0.67f   // warm-start shared slope for logit(p) + 2*log1p(margin)
#endif
#ifndef DSPARK_WARM_MARGIN_B0
#define DSPARK_WARM_MARGIN_B0        -1.41f  // warm-start intercepts per depth bin (0..3, 4+)
#define DSPARK_WARM_MARGIN_B1        -1.79f
#define DSPARK_WARM_MARGIN_B2        -2.25f
#define DSPARK_WARM_MARGIN_B3        -2.25f
#define DSPARK_WARM_MARGIN_B4        -2.23f
#endif
#define DSPARK_WARM_HEAD_SLOPE       1.0f    // warm-start shared slope for logit(p) alone

// C=1 greedy drafting can continue a high-confidence top-1 chain into a second block.
#ifndef KIMI_TREE_DEEP_CHAIN
#define KIMI_TREE_DEEP_CHAIN 0
#endif
#if KIMI_TREE_DEEP_CHAIN
#ifndef KIMI_TREE_DEEP_CHAIN_MAX_ROWS
#define KIMI_TREE_DEEP_CHAIN_MAX_ROWS 16
#endif
#ifndef KIMI_TREE_DEEP_CHAIN_MAX_DEPTH
#define KIMI_TREE_DEEP_CHAIN_MAX_DEPTH 12
#endif
#ifndef KIMI_TREE_DEEP_CHAIN_CONT_Q
#define KIMI_TREE_DEEP_CHAIN_CONT_Q 0.80f
#endif
// IRLS indexes the *parent*: surviving three edges buys a prediction for edge four.
// b = logit(mean(short,long conditional acceptance)) - slope * median observed feature.
// Parent depths 3,4,5 use (.794+.646)/2, (.745+.782)/2, (.942+.789)/2.
// At 6+ extrapolate the last measured rate, with the observed depth-six feature median.
#ifndef KIMI_TREE_DEEP_CHAIN_B3
#define KIMI_TREE_DEEP_CHAIN_B3 (0.944462f - DSPARK_WARM_MARGIN_SLOPE * 2.65199f)
#endif
#ifndef KIMI_TREE_DEEP_CHAIN_B4
#define KIMI_TREE_DEEP_CHAIN_B4 (1.171965f - DSPARK_WARM_MARGIN_SLOPE * 2.78669f)
#endif
#ifndef KIMI_TREE_DEEP_CHAIN_B5
#define KIMI_TREE_DEEP_CHAIN_B5 (1.861743f - DSPARK_WARM_MARGIN_SLOPE * 3.79376f)
#endif
#ifndef KIMI_TREE_DEEP_CHAIN_B6
#define KIMI_TREE_DEEP_CHAIN_B6 (1.861743f - DSPARK_WARM_MARGIN_SLOPE * 6.140395f)
#endif
#ifdef __cplusplus
static_assert(KIMI_TREE_DEEP_CHAIN_MAX_ROWS >= 1 && KIMI_TREE_DEEP_CHAIN_MAX_ROWS <= KIMI_MAX_DECODE_M,
              "deep verification must fit the short decode buffers");
static_assert(KIMI_TREE_DEEP_CHAIN_MAX_DEPTH >= 1 && KIMI_TREE_DEEP_CHAIN_MAX_DEPTH <= 2 * DSPARK_BLOCK_SIZE,
              "one initial block and at most one continuation");
static_assert(KIMI_TREE_DEEP_CHAIN_CONT_Q >= 0 && KIMI_TREE_DEEP_CHAIN_CONT_Q <= 1, "invalid survival probability");
#endif
#endif

// Lossless-mode short-prompt warm prior (compile time, `-DKIMI_IRLS_SHORT_PRIOR=0|1`, default 1). 1: a per-sequence estimator whose
// prompt has at most DSPARK_WARM_SHORT_PROMPT_TOKENS tokens (the full prompt, including a prefix-cache hit) starts
// from the prior below; longer prompts and the DSpark context's own estimator keep the prior above. The prior is
// chosen once, when the sequence is created. Short prompts accept deeper drafts than long contexts at the same
// feature, so the long-context prior underestimates them. Changes draft trees and verify widths: every rank must
// build the same values (StartupDigest dspark_irls_variant and the short-prior record).
#ifndef KIMI_IRLS_SHORT_PRIOR
#define KIMI_IRLS_SHORT_PRIOR 1
#endif
// Build-time overridable for calibration A/Bs like the intercepts (all ranks must use the same value).
#ifndef DSPARK_WARM_SHORT_PROMPT_TOKENS
#define DSPARK_WARM_SHORT_PROMPT_TOKENS 16384u
#endif
#ifndef DSPARK_WARM_MARGIN_SHORT_SLOPE
#define DSPARK_WARM_MARGIN_SHORT_SLOPE  0.769f
#endif
#ifndef DSPARK_WARM_MARGIN_SHORT_B0
#define DSPARK_WARM_MARGIN_SHORT_B0     -1.503f
#define DSPARK_WARM_MARGIN_SHORT_B1     -1.582f
#define DSPARK_WARM_MARGIN_SHORT_B2     -1.533f
#define DSPARK_WARM_MARGIN_SHORT_B3     -1.730f
#define DSPARK_WARM_MARGIN_SHORT_B4     -1.854f
#endif
// Lossless-mode early first refit (compile time, `-DKIMI_IRLS_FIRST_REFIT=<steps>`, default 24, 0 = none): an estimator refits for the
// first time after this many of its own observed steps, then every refit interval after that refit. A step counts
// only if it produced an observation, and the early refit also waits for DSPARK_IRLS_FIRST_REFIT_MIN_OBS
// observations (one per fitted parameter), so it never solves from fewer. Valid values: 0, or
// DSPARK_IRLS_FIRST_REFIT_MIN_OBS .. DSPARK_IRLS_REFIT_INTERVAL - 1. Changes draft trees and verify widths
// (StartupDigest dspark_irls_variant).
#ifndef KIMI_IRLS_FIRST_REFIT
#define KIMI_IRLS_FIRST_REFIT 24
#endif
#define DSPARK_IRLS_FIRST_REFIT_MIN_OBS (DSPARK_IRLS_NUM_BINS + 1u)  // 1 shared slope + 5 intercepts

// ============================================================================
// Lossless Verification Modes (all mathematically KL = 0.0)
// ============================================================================
typedef enum DSparkVerifyMode {
    DSPARK_VERIFY_GREEDY             = 0,  // Deterministic argmax (T == 0)
    DSPARK_VERIFY_GUMBEL_MAX         = 1,  // Philox4x32 Gumbel-Max coupled sampling
    DSPARK_VERIFY_RESIDUAL_REJECTION = 2   // Exact SpecInfer residual rejection sampling
} DSparkVerifyMode;

// ============================================================================
// Optional TP AllReduce Hook (for TP=6 6x DGX Spark mode; nullptr = single GPU)
// ============================================================================
typedef int (*DSparkAllReduceFn)(void* user_data, __nv_bfloat16* buf,
                                 uint32_t rows, uint32_t cols, cudaStream_t stream);

// Optional TP Shortlist Merge Hook (merges 6 ranks' local [rows, 256] shortlists -> global Top-256!)
typedef int (*DSparkShortlistMergeFn)(void* user_data, uint32_t* short_ids, float* short_vals,
                                      float* short_lse, uint32_t rows, cudaStream_t stream);

// Optional TP6 Column AllGather Hook (gathers local [rows, fc_out_count] -> full [rows, 7168] BF16!)
typedef int (*DSparkAllGatherColsFn)(void* user_data, const __nv_bfloat16* local_in,
                                     uint32_t local_cols, __nv_bfloat16* full_out,
                                     uint32_t rows, cudaStream_t stream);

// ============================================================================
// Attached DSpark + Shared Target Vocab Weights (Zero-Copy Reference)
// ============================================================================
typedef struct DSparkLayerWeightsRef {
    const __nv_bfloat16* input_ln;  // [7168]
    const __nv_bfloat16* post_ln;   // [7168]
    const __nv_bfloat16* q_norm;    // [64]
    const __nv_bfloat16* k_norm;    // [64]
    // L1 tile-packed MXFP8 weights [N/8][K/64][8][64] + per-row UE8M0 scales [N][K/32]
    const uint8_t* w_q;    const uint8_t* s_q;    // [local_q_dim, 7168]
    const uint8_t* w_k;    const uint8_t* s_k;    // [local_kv_dim, 7168]
    const uint8_t* w_v;    const uint8_t* s_v;    // [local_kv_dim, 7168]
    const uint8_t* w_o;    const uint8_t* s_o;    // [7168, local_q_dim]
    const uint8_t* w_gate; const uint8_t* s_gate; // [local_inter, 7168]
    const uint8_t* w_up;   const uint8_t* s_up;   // [local_inter, 7168]
    const uint8_t* w_down; const uint8_t* s_down; // [7168, local_inter]
} DSparkLayerWeightsRef;

typedef struct DSparkWeightsRef {
    // Geometry (defaults to full unsharded Kimi-K3.1-Pro-DSpark when 0)
    uint32_t local_q_heads;     // 96 (TP1) or 16 (TP6)
    uint32_t local_kv_heads;    // 16 (TP1) or 16/ceil (if TP6 sharded: e.g. 2/3 or replicated 16)
    uint32_t local_inter;       // 14336 (TP1) or 2384..2400 (TP6, multiple of 64)
    uint32_t local_fc_in;       // 35840 (TP1) or sharded K (multiple of 64)
    uint32_t vocab_offset;      // 0 (TP1) or uneven TP6 vocab offset
    uint32_t local_vocab;       // 163840 (TP1) or 27312/27296 (TP6)
    uint32_t full_vocab;        // 163840
    uint32_t block_size;        // 7
    uint32_t mask_token_id;     // 163839

    // Tap projection & norms
    const uint8_t*       w_fc;        // L1 MXFP8 [7168, local_fc_in]
    const uint8_t*       s_fc;        // UE8M0 [7168, local_fc_in/32]
    const __nv_bfloat16* hidden_norm; // [7168]
    const __nv_bfloat16* final_norm;  // [7168]

    // Confidence head & Markov head (exact BF16)
    const __nv_bfloat16* conf_w;      // [7680] (7168 hidden + 512 markov)
    const __nv_bfloat16* conf_b;      // [1]
    const __nv_bfloat16* markov_w1;   // [163840, 512]
    const __nv_bfloat16* markov_w2;   // [163840, 512]

    // Shared target embeddings & LM head
    const __nv_bfloat16* embed_tokens;// [163840, 7168] BF16 (pinned HOST_NUMA or GPU)
    const uint8_t*       lm_head_w;   // L1 MXFP8 [local_vocab, 7168]
    const uint8_t*       lm_head_s;   // UE8M0 [local_vocab, 224]

    // 5 Qwen3 layers
    DSparkLayerWeightsRef layers[DSPARK_NUM_LAYERS];

    // Optional TP all-reduce, vocab shortlist merge, & TP6 w_fc column allgather callbacks
    DSparkAllReduceFn      allreduce_fn;
    void*                  allreduce_user;
    DSparkShortlistMergeFn shortlist_merge_fn;
    void*                  shortlist_merge_user;
    uint32_t               fc_out_offset;      // 0 (replicated) or TP6 row offset (multiple of 8)
    uint32_t               fc_out_count;       // 0/7168 (replicated) or TP6 row count (1216 / 1184)
    DSparkAllGatherColsFn  fc_allgather_fn;
    void*                  fc_allgather_user;
    uint32_t               callbacks_graph_safe; // Callbacks can be recorded in a CUDA graph
    // Host collective called before a new draft graph capture or an eager draft. Replays of a cached
    // graph skip it, so graph eligibility and graph keys must be identical on all ranks. Return a
    // common error if any rank failed preparation, and clear use_graph on all ranks if any rank
    // requires eager execution.
    KimiFastStatus (*agree_batch_launch)(void* user, KimiFastStatus local_status, uint8_t* use_graph);
    void*                  agree_batch_launch_user;
    // Rank-local check (no collective) after graph submission, after a failed eager draft, and
    // after C=1 tree readback, and instead of the vote when a cached graph cannot be replayed.
    // Returns OK only if local_status and the communicator are healthy; otherwise fails closed so
    // blocked peers wake up. Uses agree_batch_launch_user.
    KimiFastStatus (*check_draft_status)(void* user, KimiFastStatus local_status);
    // 1 = dspark_tree_init requantizes the 5 layers' q/k/v/o/gate/up/down MXFP8 weights to draft-only W6A8 tiles
    // (MXFP6 E2M3 x MXFP8 activations, 6.25 bits/weight) in a context-owned arena and copies the per-layer norms
    // beside them. Lossless (KL = 0): the target verifies every draft token. After a successful init the context
    // no longer reads layers[], so the caller may release that storage. w_fc stays MXFP8. 0 = MXFP8 layers.
    uint32_t               draft_w6a8_layers;
    // 1 = w_fc / s_fc hold only this rank's TP6 rows [fc_out_offset, fc_out_offset + fc_out_count): row 0 of the
    // pointers is global row fc_out_offset. Requires fc_allgather_fn and a valid TP6 slice (init returns
    // KIMI_FAST_ERR_INVALID_ARG otherwise); a projection that cannot run sharded then fails instead of reading the
    // missing rows. Bit-identical to the full tensor (the sharded path reads only these rows). 0 = all 7168 rows.
    uint32_t               fc_rows_sliced;
#if KIMI_DSPARK_FC_W6A8
    // 1 = w_fc / s_fc are draft-only W6 tiles [rows/8][local_fc_in/64][384 B] + UE8M0 [rows][local_fc_in/32]
    // (launch_dspark_quant_w6 of the MXFP8 rows); requires fc_rows_sliced. 0 = L1 MXFP8.
    uint32_t               fc_w6;
#endif
} DSparkWeightsRef;

typedef struct DSparkAcceptanceEstimator DSparkAcceptanceEstimator;

// ============================================================================
// Draft Configuration, Output SpecTree, and Per-Stage Microsecond Timing
// ============================================================================
typedef struct DSparkDraftConfig {
    uint32_t budget_B;          // Total tree nodes including root (4..16, default 12)
    uint32_t width_W;           // Max children per parent node (1..4, default 4)
    uint32_t depth_D;           // Max speculative depth beyond root (1..7, default 7)
    uint32_t beam_passes;       // 1 = single-pass Markov SpecTree; 2 = 2-pass Causal Beam-Tree
    uint32_t beam_forks;        // 2 (max 2: 2 * 7 = 14 <= 16 rows in single m16n8k32 pass!)
    uint32_t use_confidence;    // 1 = calibrate branch probabilities with confidence_head
    uint32_t verify_mode;       // DSparkVerifyMode (0=greedy, 1=gumbel, 2=residual)
    float    temperature;       // 0.0f for greedy
    float    top_p;             // 1.0f = disabled
    uint32_t top_k;             // 0 = disabled
    float    gumbel_tau;        // Logit-drift scale for Gumbel tree ranking (default 0.55f)
    uint64_t seed;              // Deterministic seed for coupled Gumbel-Max drafting
    uint64_t step_pos;          // Position counter for Philox4x32 Gumbel-Max
    uint32_t adaptive;          // 1 = adaptive EAGLE-2 residual calibration + W>=4 (0 = off)
    const DSparkAcceptanceEstimator* acceptance_est;  // Margin-IRLS calibration source (null = the context's own)
} DSparkDraftConfig;

typedef struct DSparkDraftTree {
    uint32_t num_nodes;                          // B in 1..16 (strict topological order)
    uint32_t root_kv_len;                        // Target kv_len at root node 0
    uint32_t tokens[DSPARK_MAX_TREE_NODES];      // Node token IDs (tokens[0] = root_token)
    int32_t  parents[DSPARK_MAX_TREE_NODES];     // Parent index (-1 for root, 0 <= p < i)
    uint32_t depths[DSPARK_MAX_TREE_NODES];      // Tree depth (0 for root, 1..7)
    uint32_t ancestor_mask[DSPARK_MAX_TREE_NODES];// Bitmask of ancestors including self
    float    draft_prob[DSPARK_MAX_TREE_NODES];  // Conditional proposal prob q(tok[i] | parent)
    float    path_prob[DSPARK_MAX_TREE_NODES];   // Cumulative root-to-node acceptance prob
    float    step_conf[DSPARK_BLOCK_SIZE];       // Backbone confidence head output per depth
    float    expected_accepted;                  // Predicted E[accepted tokens] = sum_{i>0} path_prob[i]
    uint32_t beam_passes_used;                   // 1 or 2
    uint32_t parent_top1_tok[DSPARK_MAX_TREE_NODES];  // Top-1 DSpark child token at parent i (0xFFFFFFFF if unexpanded)
    float    parent_margin[DSPARK_MAX_TREE_NODES];    // Top-2 logit margin z1 - z2 at parent i (clamped [0, 64])
    float    parent_feature[DSPARK_MAX_TREE_NODES];   // Calibrated feature logit(p) + 2*log1p(margin) at parent i
    float    parent_cal_prob[DSPARK_MAX_TREE_NODES];  // IRLS-calibrated P(accept top1 | parent i), -1 if unexpanded
} DSparkDraftTree;

// Online 6-parameter Arrowhead Damped Newton-IRLS acceptance estimator (1 shared slope + 5 depth intercepts).
// Strictly deterministic across all TP ranks when driven from rank-identical verified trees.
struct DSparkAcceptanceEstimator {
    float    slope;                               // Shared slope w in [0, 4]
    float    intercepts[DSPARK_IRLS_NUM_BINS];    // Per-depth intercepts b_0..b_4 in [-8, 8]
    float    info[DSPARK_IRLS_NUM_BINS][3];       // Arrowhead Fisher info X^T W X: [a_k, b_k, c_k]
    float    grad[DSPARK_IRLS_NUM_BINS][2];       // Score gradient X^T (y - p): [g0_k, g1_k]
    float    counts[DSPARK_IRLS_NUM_BINS];        // Decayed observation count n_k per depth bin
    uint32_t refit_interval;                      // Steps between refits (default 100)
    uint32_t steps_since_refit;                   // Steps elapsed since last refit
    uint32_t refits;                              // Total completed refits
    uint32_t warm_started;                        // 1 if initialized with warm prior
    uint32_t with_margin;                         // 1 if feature includes 2 * log1p(margin)
    uint32_t total_observations;                  // Cumulative observed parent decisions
    uint32_t first_refit;                         // Steps before an early first refit (0 = none; KIMI_IRLS_FIRST_REFIT)
};

typedef struct DSparkBatchSeqReq {
    uint32_t slot_id;                            // 0 .. DSPARK_MULTI_KV_SLOTS - 1
    uint32_t anchor_token;                       // Last accepted/committed token for this seq
    uint32_t anchor_pos;                         // Absolute logical position of anchor_token
    uint32_t draft_len;                          // Branch length L (1..7), sum(L) <= 16
    uint32_t tree_budget;                        // Target SpecTree node budget B_seq (2..8)
    uint32_t width_W;                            // Max children per parent (1..4)
    uint32_t max_depth;                          // Max SpecTree depth (1..draft_len)
    uint32_t n_pending_taps;                     // Pending accepted taps to ingest (0..8)
    uint32_t tap_start_pos;                      // Absolute pos of first pending tap
    uint32_t kv_min_pos;                         // Sliding-window lower bound (prefix-cache/reset safe)
    const __nv_bfloat16* d_taps[DSPARK_NUM_TAPS];// 5 device pointers, each [n_pending_taps, 7168] BF16
    float    temperature;                        // Sequence sampling temperature (0 = greedy drafting)
    uint32_t reserved0;
    uint64_t seed;                               // Sequence Philox seed (coupled Gumbel-Max drafting)
    const DSparkAcceptanceEstimator* acceptance_est;  // Margin-IRLS calibration source (null = the context's own)
} DSparkBatchSeqReq;

typedef struct DSparkStepTiming {
    float fc_us;
    float layers_us;
    float lm_head_us;
    float shortlist_us;
    float markov_tree_us;
    float beam_pass2_us;
    float total_us;
} DSparkStepTiming;

typedef struct DSparkTreeCtx DSparkTreeCtx;

// ============================================================================
// Public C API
// ============================================================================

// Initializes DSpark GPU workspace and sliding-window KV cache (default max_kv_len = 2048).
KimiFastStatus dspark_tree_init(const DSparkWeightsRef* weights,
                                uint32_t max_kv_len,
                                DSparkTreeCtx** out_ctx);

// Resets cached context KV state for a new request/sequence.
void dspark_tree_reset(DSparkTreeCtx* ctx);

// Sets the earliest valid KV position (inclusive) in DSpark's sliding-window ring buffer.
// Allows lossless speculative drafting after a prefix-cache hit without reading stale KV below min_pos.
void dspark_tree_set_kv_min_pos(DSparkTreeCtx* ctx, uint32_t min_pos);
#if KIMI_DSPARK_CTX_WITH_TIP
// Reserve once at boot. Save the resident suffix ending at the exact radix node;
// previous starts at the matched ancestor and advances on publication. Protect
// incoming if another sequence is about to restore that node.
KimiFastStatus dspark_tree_reserve_tips(DSparkTreeCtx* ctx);
KimiFastStatus dspark_tree_save_tip(DSparkTreeCtx* ctx, uint64_t* previous, uint64_t node,
                                    uint32_t end, uint64_t incoming, cudaStream_t stream);
// After reset and set_kv_min_pos(end), a miss leaves the suffix-only floor in place.
KimiFastStatus dspark_tree_restore_tip(DSparkTreeCtx* ctx, uint64_t node, uint32_t end, cudaStream_t stream);
uint32_t dspark_tree_has_tip(const DSparkTreeCtx* ctx, uint64_t node, uint32_t end);
void dspark_tree_rewind_tip_range(DSparkTreeCtx* ctx, uint32_t pos);
#endif

// Frees all GPU & pinned host resources owned by ctx (does NOT free attached weights).
void dspark_tree_free(DSparkTreeCtx* ctx);

// Step-variant bits of dspark_tree_set_step_variants.
#define DSPARK_STEP_KV_ONE_CALL 1u
#define DSPARK_STEP_GQA_TILED   2u
#define DSPARK_STEP_EPILOGUE    4u
#if KIMI_DSPARK_STEP_VARIANTS
// Single-GPU A/B hooks of the compiled-in step variants (dspark_step_variants.h). A context starts with every
// compiled-in variant on; clearing a bit runs the original path for that stage. Changing the mask drops the cached
// draft graphs.
void dspark_tree_set_step_variants(DSparkTreeCtx* ctx, uint32_t mask);
// Copies the last C=1 step's first `rows` draft rows to host (synchronizes `stream`): BF16 local logits
// [rows, local_vocab], shortlist ids / base logits [rows, 256], full-vocab LSE [rows], base confidence [rows]
// (any pointer may be null).
KimiFastStatus dspark_tree_read_step_outputs(DSparkTreeCtx* ctx, uint32_t rows, uint16_t* logits,
                                             uint32_t* short_ids, float* short_vals, float* short_lse,
                                             float* base_conf, cudaStream_t stream);
#endif

// Returns a default DSparkDraftConfig (B=12, W=4, D=7, beam_passes=1, greedy).
DSparkDraftConfig dspark_tree_default_config(void);

// Compile-time C=1 draft pass count and pass-2 root band [band_lo, band_hi] permille (dspark_passes.h) that this
// library was built with, reported by the translation unit that runs them. The engine advertises these values in its
// startup digest and refuses to start when its own pass count differs.
void dspark_tree_build_config(uint32_t* out_passes, uint32_t* out_band_lo, uint32_t* out_band_hi);

// Runs full GPU DSpark forward pass + Top-256 Shortlist Markov + Best-First SpecTree builder
// using concatenated target taps [num_new_taps, 35840] BF16 (device pointer).
// Populates out_step_state (ready for Kimi-K3.1-Pro verify!) and out_draft_tree.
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
    cudaStream_t stream);

// Ingests a chunk of target taps (5 separate [num_taps, 7168] BF16 pointers) directly into
// DSpark's sliding-window KV cache at positions [start_pos .. start_pos + num_taps - 1].
// Used during multi-chunk prompt prefill so DSpark sees 100% of prompt context!
KimiFastStatus dspark_tree_ingest_taps_5ptrs(
    DSparkTreeCtx* ctx,
    const __nv_bfloat16* const target_taps[DSPARK_NUM_TAPS],
    uint32_t num_taps,
    uint32_t start_pos,
    cudaStream_t stream);

// Same as dspark_tree_draft_step, taking 5 separate target tap pointers
// target_taps[0..4] (each [num_new_taps, 7168] BF16) with fused zero-copy quant!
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
    cudaStream_t stream);

// Incremental side-stream overlap of DSpark tap w_fc slices across target layers
// {76, 80, 84, 88, 92} and fc_allgather across final_norm + lm_head + argmax
// (design inspired by kindlingai/tessera PR #2367 by mmastrac).

// Quantizes a single target tap [active_rows, 7168] BF16 -> MXFP8 E4M3 + UE8M0,
// reading runtime active_rows from d_state (CUDA Graph safe).
void dspark_tree_quant_single_tap_state(
    const __nv_bfloat16* tap_bf16,
    uint8_t* out_q,
    uint8_t* out_s,
    const KimiStepState* d_state,
    uint32_t max_m,
    cudaStream_t stream);

// Computes 1/5 K-slice (k_off = tap_idx * 7168, K_slice = 7168) of L1-MXFP8 w_fc [N_rows, 35840]
// with stride K_full = 35840:
//   tap_idx == 0:   acc_f32 = partial
//   tap_idx 1..3:   acc_f32 += partial
//   tap_idx == 4:   out_bf16 = bf16(acc_f32 + partial)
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
    cudaStream_t stream);

#if KIMI_DSPARK_FC_W6A8
// dspark_tree_fc_kslice_state on draft-only W6 w_fc rows (DSparkWeightsRef::fc_w6 layout, row stride 26880 B).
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
    cudaStream_t stream);
#endif

// Ingests pre-projected context states [num_taps, 7168] BF16 directly into DSpark's
// 5-layer sliding-window KV cache (skipping taps5_quant, w_fc, and fc_allgather).
KimiFastStatus dspark_tree_ingest_ctx_bf16(
    DSparkTreeCtx* ctx,
    const __nv_bfloat16* ctx_bf16,
    uint32_t num_taps,
    uint32_t start_pos,
    cudaStream_t stream);

// Same as dspark_tree_draft_step_5ptrs, consuming pre-projected ctx_bf16 [num_new_taps, 7168]
// (skipping taps5_quant, w_fc, and fc_allgather inside the captured DSpark CUDA Graph).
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
    cudaStream_t stream);

// Compatibility entry point. Returns immediately without updating draft state.
void dspark_tree_ttt_update_async(
    DSparkTreeCtx* ctx,
    const uint32_t* accepted_tokens,
    uint32_t n_accepted,
    cudaStream_t side_stream);

// ============================================================================
// Top-2 Margin + Warm-Started 6-Parameter Damped Newton-IRLS Estimator API
// ============================================================================

// Warm prior of the margin estimator as compiled into this library (the values dspark_acceptance_estimator_init seeds
// with warm_start=1, with_margin=1, and the refit interval every estimator starts with).
typedef struct DSparkEstimatorBuildPrior {
    float    margin_slope;
    float    margin_intercepts[DSPARK_IRLS_NUM_BINS];
    uint32_t refit_interval;
    float    warm_counts;
    float    warm_curvature;
    uint32_t first_refit;                     // KIMI_IRLS_FIRST_REFIT (0 = none)
    uint32_t short_prior;                     // KIMI_IRLS_SHORT_PRIOR (the short-prompt fields below apply only if 1)
    uint32_t short_prompt_tokens;             // DSPARK_WARM_SHORT_PROMPT_TOKENS
    float    short_margin_slope;
    float    short_margin_intercepts[DSPARK_IRLS_NUM_BINS];
} DSparkEstimatorBuildPrior;
void dspark_acceptance_estimator_build_prior(DSparkEstimatorBuildPrior* out);

// 1 if a sequence with a prompt of prompt_tokens tokens starts from the short-prompt prior when it is enabled.
static inline uint32_t dspark_warm_prior_is_short(uint32_t prompt_tokens, uint32_t short_prior_enabled) {
    return (short_prior_enabled != 0u && prompt_tokens <= DSPARK_WARM_SHORT_PROMPT_TOKENS) ? 1u : 0u;
}

// Initializes the 6-parameter acceptance estimator (warm_start=1 seeds calibrated prior + Fisher curvature).
void dspark_acceptance_estimator_init(
    DSparkAcceptanceEstimator* est,
    uint32_t warm_start,
    uint32_t with_margin);

// Initializes the warm-started margin estimator of a sequence whose prompt has prompt_tokens tokens: the short-prompt
// prior when this library is built with KIMI_IRLS_SHORT_PRIOR=1 and dspark_warm_prior_is_short() holds, otherwise
// exactly dspark_acceptance_estimator_init(est, 1, 1).
void dspark_acceptance_estimator_init_for_prompt(
    DSparkAcceptanceEstimator* est,
    uint32_t prompt_tokens);

// Predicts calibrated P(accept top1 | feature, depth) = sigmoid(slope * feature + intercepts[min(depth, 4)]).
float dspark_acceptance_estimator_predict(
    const DSparkAcceptanceEstimator* est,
    float feature,
    uint32_t depth);

// Accumulates a single verified parent decision (depth, feature, predicted prob, accepted in {0, 1}).
void dspark_acceptance_estimator_accumulate_obs(
    DSparkAcceptanceEstimator* est,
    uint32_t depth,
    float feature,
    float pred,
    uint32_t accepted);

// Solves the 6-parameter arrowhead damped Newton-IRLS update with exponential Fisher retention (0.75).
uint32_t dspark_acceptance_estimator_refit(DSparkAcceptanceEstimator* est);

// Walks the verified winning path acc_path[0..n_draft] of a DSparkDraftTree, skipping SAM-masked nodes
// and unexpanded parents, and accumulates unbiased top-1 acceptance observations into est.
uint32_t dspark_acceptance_estimator_observe_tree(
    DSparkAcceptanceEstimator* est,
    const DSparkDraftTree* tree,
    const uint32_t* acc_draft,
    const uint32_t* acc_path,
    uint32_t n_draft,
    uint32_t bonus_token,
    uint32_t sam_node_mask);

// Marks the end of one decode step and triggers refit when steps_since_refit >= refit_interval, or, before the first
// refit, when steps_since_refit >= first_refit (if 0 < first_refit < refit_interval) and the estimator holds at least
// DSPARK_IRLS_FIRST_REFIT_MIN_OBS observations.
uint32_t dspark_acceptance_estimator_step_end(DSparkAcceptanceEstimator* est);

// One verified step of one estimator: observe_tree, then step_end if the step produced an observation.
// Returns the number of observations.
uint32_t dspark_acceptance_estimator_observe_step(
    DSparkAcceptanceEstimator* est,
    const DSparkDraftTree* tree,
    const uint32_t* acc_draft,
    const uint32_t* acc_path,
    uint32_t n_draft,
    uint32_t bonus_token,
    uint32_t sam_node_mask);

// Enables or disables margin+IRLS calibration inside DSparkTreeCtx (lossless, CUDA-Graph safe, rank-identical).
void dspark_tree_enable_margin_irls(
    DSparkTreeCtx* ctx,
    uint32_t enable,
    uint32_t warm_start);

// Copies the context's acceptance estimator state (for diagnostics/tests).
void dspark_tree_get_acceptance_estimator(
    const DSparkTreeCtx* ctx,
    DSparkAcceptanceEstimator* out_est);

// Loads an acceptance estimator state into DSparkTreeCtx and sets enable flag.
void dspark_tree_set_acceptance_estimator(
    DSparkTreeCtx* ctx,
    const DSparkAcceptanceEstimator* est,
    uint32_t enable);

// Accumulates verified tree observations into ctx's acceptance estimator (no-op when disabled).
uint32_t dspark_tree_observe_verify(
    DSparkTreeCtx* ctx,
    const DSparkDraftTree* tree,
    const uint32_t* acc_draft,
    const uint32_t* acc_path,
    uint32_t n_draft,
    uint32_t bonus_token,
    uint32_t sam_node_mask);

// Advances ctx's estimator by one decode step and triggers refit if due (returns 1 if refit ran).
uint32_t dspark_tree_step_irls(DSparkTreeCtx* ctx);

// dspark_acceptance_estimator_observe_step on est (null = ctx's estimator); no-op when calibration is disabled.
uint32_t dspark_tree_observe_step(
    DSparkTreeCtx* ctx,
    DSparkAcceptanceEstimator* est,
    const DSparkDraftTree* tree,
    const uint32_t* acc_draft,
    const uint32_t* acc_path,
    uint32_t n_draft,
    uint32_t bonus_token,
    uint32_t sam_node_mask);

// Restores ctx's estimator to the prior it was enabled with; the enable flag is unchanged.
void dspark_tree_reset_acceptance_estimator(DSparkTreeCtx* ctx);

// Lazily allocates multi-sequence sliding-window KV slots inside an existing DSparkTreeCtx
// (reuses all attached weights & scratch buffers; safe to call repeatedly as a no-op once allocated).
KimiFastStatus dspark_tree_init_multi_slots(
    DSparkTreeCtx* ctx,
    uint32_t num_slots,
    uint32_t slot_kv_window);

// Resets a single multi-sequence KV slot (sets kv_min_pos so stale ring entries are never attended).
void dspark_tree_reset_slot(
    DSparkTreeCtx* ctx,
    uint32_t slot_id,
    uint32_t kv_min_pos);

// Batched 1-Pass DSpark Forward + Multi-CTA GPU SpecTree Build across num_reqs streams (1..8)
// in ONE M_blk = sum(reqs[q].draft_len) <= 16 pass! Writes out_trees[0..num_reqs-1].
KimiFastStatus dspark_tree_build_batched_1pass(
    DSparkTreeCtx* ctx,
    const DSparkBatchSeqReq* reqs,
    uint32_t num_reqs,
    uint32_t use_confidence,
    uint32_t adaptive,
    DSparkDraftTree* out_trees,
    cudaStream_t stream);

// Returns zero for each requested counter. Batched drafts run eagerly.
// Projected mode reads each request's precomputed BF16 context from d_taps[0].
KimiFastStatus dspark_tree_build_batched_projected_1pass(
    DSparkTreeCtx* ctx,
    const DSparkBatchSeqReq* reqs,
    uint32_t num_reqs,
    uint32_t use_confidence,
    uint32_t adaptive,
    DSparkDraftTree* out_trees,
    cudaStream_t stream);

void dspark_tree_get_batch_graph_stats(
    const DSparkTreeCtx* ctx,
    uint64_t* out_captures,
    uint64_t* out_replays,
    uint32_t* out_cached);

// 100% Lossless (KL = 0.0) Tree Verifier:
// - GREEDY: uses target_tokens[num_nodes] (fast path) OR argmax of target_logits[num_nodes, vocab].
// - GUMBEL_MAX: exact 10-round Philox4x32 coupled Gumbel-Max matching sequential decode bit-for-bit.
// - RESIDUAL_REJECTION: exact SpecInfer residual rejection sampling (KL = 0.0 for arbitrary draft q).
//
// Outputs:
// - out_accepted_tokens[0..*out_num_accepted - 1]: accepted draft tokens along winning branch
//   (NOT including root_token, NOT including bonus_token; count is 0..depth_D).
// - out_accepted_path[0..*out_num_accepted]: node indices [0, n_1, ..., n_L] (length = *out_num_accepted + 1)
//   for exact Tree-KDA leaf commit & MLA KV compaction!
// - *out_bonus_token: exact target token sampled at winning leaf n_L (next step's root_token!).
KimiFastStatus dspark_tree_verify_lossless(
    const float* target_logits,
    const uint32_t* target_tokens,
    uint32_t vocab_size,
    const DSparkDraftTree* draft_tree,
    uint32_t verify_mode,
    float temperature,
    float top_p,
    uint32_t top_k,
    uint64_t seed,
    uint64_t step_pos,
    uint32_t* out_accepted_tokens,
    uint32_t* out_accepted_path,
    uint32_t* out_num_accepted,
    uint32_t* out_bonus_token);

// Exact 10-round Philox4x32 Gumbel(0, 1) helper (bit-exact match to Tessera gumbel/mod.rs).
double dspark_philox_uniform(uint64_t seed, uint64_t pos, uint32_t id);
double dspark_philox_gumbel(uint64_t seed, uint64_t pos, uint32_t id);

// Helper to bind a kimi::LoadedDSpark (C++ only) into DSparkWeightsRef.
#ifdef __cplusplus
}  // extern "C"

namespace kimi {
struct LoadedDSpark;
}
namespace kimi::dspark {
// Turbo uses the long prior and the regular refit interval at every prompt length.
void init_estimator(DSparkAcceptanceEstimator* est, uint32_t warm_start, uint32_t with_margin, bool turbo);
void init_estimator_for_prompt(DSparkAcceptanceEstimator* est, uint32_t prompt_tokens, bool turbo);
void enable_margin_irls(DSparkTreeCtx* ctx, uint32_t enable, uint32_t warm_start, bool turbo);
void fill_weights_from_loaded(
    const kimi::LoadedDSpark& loaded,
    const __nv_bfloat16* embed_tokens,
    const uint8_t* lm_head_w,
    const uint8_t* lm_head_s,
    uint32_t vocab_offset,
    uint32_t local_vocab,
    DSparkWeightsRef& out);
}  // namespace kimi::dspark
#endif
