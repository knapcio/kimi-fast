// kimi_spec_boost_v7.h — Lossless (KL = 0.0) E[accepted] Boosters for Kimi-K3.1-Pro + DSpark
//
// Zero-conflict standalone module under kimi-fast/spec_boost_v7/:
//   Booster 1: Grace L3 Suffix-Automaton (SAM) + Copy-Tree Fusion & Tail-Stitching
//              (+ identifier-agnostic Skeleton SAM branch, see skeleton_sam.hpp)
//   Booster 2: Online Lossless DSpark Calibration (Bigram/Conf) + Rank-16 LoRA Hidden/Shortlist TTT
//   Booster 3: Online teacher-label RLS draft calibration + best-first subtree re-selection
//   Helpers  : Coupled Gumbel-Max (T > 0) Philox draws and tree RNG positions
//
// Every booster changes ONLY which draft tokens are proposed. Target verification is untouched,
// so the emitted token stream is identical to non-speculative decoding (KL = 0.0).
//
// Reads ../include/kimi_fast.h and ../dspark_tree/kimi_dspark_tree.h without modifying any external file.
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>
#include "../include/kimi_fast.h"
#include "../dspark_tree/kimi_dspark_tree.h"

#ifdef __cplusplus
extern "C" {
#endif

// ============================================================================
// Constants
// ============================================================================
#define SPEC_BOOST_SAM_DEFAULT_CAP     32768u  // L3-bounded token ring (~5 MiB total)
#define SPEC_BOOST_SAM_MAX_BRANCHES    2u      // Top-2 suffix continuation branches
#define SPEC_BOOST_SAM_MAX_CHAIN       15u     // Max continuation tokens per branch
#define SPEC_BOOST_TTT_RANK            16u     // Rank-16 LoRA bottleneck
#define SPEC_BOOST_TTT_BIGRAM_SLOTS    4096u   // Power-of-2 L2-resident bigram hash table
#define SPEC_BOOST_TTT_MAX_BATCH       16u     // Max verified rows per async TTT update

// ============================================================================
// Booster 1: Grace L3 Suffix-Automaton (SAM) + Copy-Tree Fusion
// ============================================================================
typedef struct SamGraceConfig {
    uint32_t max_tokens;          // Ring capacity (default 32768; keeps SAM inside Grace L3)
    uint32_t bypass_min_len;      // Min exact suffix match length for zero-drafter bypass (default 4)
    uint32_t stitch_min_len;      // Min exact suffix match length for leaf tail-stitching (default 3)
    uint32_t fuse_min_len;        // Min exact suffix match length for hybrid tree branch injection (default 2)
    uint32_t max_bypass_depth;    // Max bypass draft depth (default 12, <= 15)
    uint32_t max_stitch_tokens;   // Max extra tokens stitched onto DSpark leaf (default 8)
    float    bypass_min_conf;     // Min estimated match prob to trigger bypass (default 0.78f)
    float    sam_prior_scale;     // Conservative cap on SAM branch confidence (default 0.92f)
    uint32_t enable_bypass;       // 1 = allow zero-GPU-cost SAM bypass on strong matches
    uint32_t enable_tail_stitch;  // 1 = stretch DSpark leaf with exact suffix tail
    uint32_t enable_tree_fusion;  // 1 = inject top-2 SAM branches into DSpark SpecTree PQ
    // 1 = history_tail (try_bypass / fuse_tree) never contains the root: the query is always tail + root, so a
    // tail that ends in a token equal to the root is real history. 0 (default) = append the root unless the tail
    // already ends with it.
    uint32_t history_excludes_root;
} SamGraceConfig;

typedef struct SamBranch {
    uint32_t match_len;                             // Exact matched suffix length
    uint32_t chain_len;                             // Continuation length (1..15)
    uint32_t freq;                                  // Occurrence count in history/corpus
    float    prob;                                  // Calibrated step-1 continuation probability
    uint32_t tokens[SPEC_BOOST_SAM_MAX_CHAIN];      // Continuation token IDs
} SamBranch;

typedef struct SamQueryResult {
    uint32_t  num_branches;                         // 0..2 distinct continuation branches
    uint32_t  best_match_len;                       // Longest suffix match length found
    uint32_t  from_corpus;                          // 1 if best match came from shared corpus SAM
    SamBranch branches[SPEC_BOOST_SAM_MAX_BRANCHES];
} SamQueryResult;

typedef struct SamFuseStats {
    uint32_t sam_nodes_added;     // Nodes injected into SpecTree by SAM branch fusion
    uint32_t stitched_nodes;      // Nodes stitched onto DSpark leaf
    uint32_t bypassed;            // 1 if DSpark GPU forward was bypassed completely
    uint32_t match_len;           // Longest suffix match length used
    float    lookup_us;           // Grace CPU lookup + fusion latency in microseconds
    uint32_t sam_node_mask;       // Bit i set: output tree node i was proposed by SAM only
                                  // (fused/stitched/bypass rows absent from the DSpark tree)
} SamFuseStats;

typedef struct SamGraceCtx SamGraceCtx;

SamGraceConfig sam_grace_default_config(void);

KimiFastStatus sam_grace_init(const SamGraceConfig* cfg, SamGraceCtx** out_ctx);
// A context for one sequence's session only: no corpus table is reserved and queries never read a corpus.
KimiFastStatus sam_grace_init_session(const SamGraceConfig* cfg, SamGraceCtx** out_ctx);
void           sam_grace_reset_session(SamGraceCtx* ctx);
uint64_t       sam_grace_reserved_bytes(const SamGraceCtx* ctx);
void           sam_grace_free(SamGraceCtx* ctx);

// Appends committed tokens to per-session SAM (O(1) amortized, <0.5 us/tok on Grace).
KimiFastStatus sam_grace_ingest_session(SamGraceCtx* ctx, const uint32_t* tokens, uint32_t count);

// Resets the session and builds the state that ingesting tokens[0, n) token by token would reach (same SAM window,
// same skeleton window, classes and rebuild phase), reading at most the last 32768 tokens. For session-only
// contexts, whose ingest is canonical: a prefix handed over in one piece then equals any ingest of it.
KimiFastStatus sam_grace_seed_session(SamGraceCtx* ctx, const uint32_t* tokens, uint32_t n);

// Hash of everything a session query reads (exact SAM, skeleton, acceptance EMA): equal hashes, equal proposals.
uint64_t sam_grace_session_digest(const SamGraceCtx* ctx);

// Appends shared cross-turn corpus tokens (e.g. repo files / system prompt).
KimiFastStatus sam_grace_ingest_corpus(SamGraceCtx* ctx, const uint32_t* tokens, uint32_t count);

// Restricts sam_grace_query, bypass and fuse to the session SAM. Ranks that
// decide locally must not consult a corpus that only some ranks ingested.
void sam_grace_set_session_only(SamGraceCtx* ctx, uint32_t session_only);

// Copy up to 63 observed successors of a high-confidence suffix into caller storage. When match_len is not null it
// receives the matched suffix length of the returned copy (0 when nothing is copied). The match_len parameter was
// added with the wide-copy gate (decision policy 6): callers built against the six-argument version must be rebuilt.
uint32_t sam_grace_wide_copy(const SamGraceCtx* ctx, const uint32_t* tail, uint32_t length,
                             uint32_t* tokens, uint32_t capacity, uint32_t use_session, uint32_t* match_len);

// Queries session SAM (and optional corpus SAM) for top-2 suffix continuation branches.
KimiFastStatus sam_grace_query(const SamGraceCtx* ctx,
                               const uint32_t* suffix_tail,
                               uint32_t tail_len,
                               SamQueryResult* out_result);

// Mode 1A (Bypass): If suffix match is strong (len >= bypass_min_len && prob >= bypass_min_conf),
// builds a complete lossless DSparkDraftTree + KimiStepState without running DSpark GPU!
// Returns 1 in *out_bypassed if bypassed, 0 otherwise.
KimiFastStatus sam_grace_try_bypass(const SamGraceCtx* ctx,
                                    const uint32_t* history_tail,
                                    uint32_t tail_len,
                                    uint32_t root_token,
                                    uint32_t kv_len,
                                    uint32_t budget_B,
                                    uint32_t greedy_flag,
                                    DSparkDraftTree* out_tree,
                                    KimiStepState* out_step_state,
                                    SamFuseStats* out_stats,
                                    uint32_t* out_bypassed);

// Mode 1B (Hybrid Fusion + Tail-Stitching):
// Injects SAM top-2 branches into DSpark's Best-First SpecTree PQ (deduped by (parent, tok))
// AND stitches exact suffix tail onto the highest-prob leaf up to budget_B (<= 16).
// Preserves strict topological ordering, valid depths, valid ancestor_mask, and KL = 0.0!
KimiFastStatus sam_grace_fuse_tree(const SamGraceCtx* ctx,
                                   const uint32_t* history_tail,
                                   uint32_t tail_len,
                                   uint32_t budget_B,
                                   uint32_t greedy_flag,
                                   DSparkDraftTree* in_out_tree,
                                   KimiStepState* out_step_state,
                                   SamFuseStats* out_stats);

// sam_grace_fuse_tree with a floor on the skeleton branch: a structural match over a window shorter than
// skeleton_min_window tokens proposes nothing (0: every window, i.e. sam_grace_fuse_tree). The exact-token branches
// and the tail stitch are unchanged.
KimiFastStatus sam_grace_fuse_tree_skeleton_floor(const SamGraceCtx* ctx,
                                                  const uint32_t* history_tail,
                                                  uint32_t tail_len,
                                                  uint32_t budget_B,
                                                  uint32_t greedy_flag,
                                                  DSparkDraftTree* in_out_tree,
                                                  KimiStepState* out_step_state,
                                                  SamFuseStats* out_stats,
                                                  uint32_t skeleton_min_window);

// Feeds back verified acceptance of SAM-proposed tokens to adapt L_min / bypass confidence.
void sam_grace_observe(SamGraceCtx* ctx, uint32_t sam_proposed, uint32_t sam_accepted);

// Counts the SAM-originated proposals and committed hits of one verify step.
// sam_node_mask: SamFuseStats.sam_node_mask (bits >= num_nodes and the root bit are ignored).
// acc_path[0..n_committed]: committed tree node indices, acc_path[0] == 0 (root).
// Only committed nodes whose own bit is set count as SAM hits; DSpark rows never do.
void sam_grace_count_path_hits(uint32_t sam_node_mask, uint32_t num_nodes,
                               const uint32_t* acc_path, uint32_t n_committed,
                               uint32_t* out_proposed, uint32_t* out_accepted);

// sam_grace_count_path_hits + sam_grace_observe (no-op when no SAM row was verified).
void sam_grace_observe_path(SamGraceCtx* ctx, uint32_t sam_node_mask, uint32_t num_nodes,
                            const uint32_t* acc_path, uint32_t n_committed);

// Current online SAM acceptance EMA (diagnostics and tests).
float sam_grace_ema_acceptance(const SamGraceCtx* ctx);

// Synchronizes any valid DSparkDraftTree into a KimiStepState ready for Tree-KDA + Tree-MLA verify.
KimiFastStatus spec_boost_sync_step_state(const DSparkDraftTree* tree,
                                          uint32_t greedy_flag,
                                          KimiStepState* out_step_state);

// ============================================================================
// Booster 2: Online Lossless DSpark Calibration & Rank-16 Hidden/Shortlist TTT
// ============================================================================
typedef struct DSparkOnlineTttConfig {
    uint32_t rank;                // Low-rank bottleneck (fixed <= 16, default 16)
    float    lr;                  // AdamW learning rate (default 2e-3f)
    float    weight_decay;        // AdamW weight decay (default 1e-2f)
    float    grad_clip;           // L2 gradient norm clip (default 1.0f)
    float    beta1;               // Adam beta1 (default 0.9f)
    float    beta2;               // Adam beta2 (default 0.999f)
    float    eps;                 // Adam eps (default 1e-6f)
    float    lora_scale;          // Output scaling alpha / rank (default 1.0f)
    float    bigram_bias_scale;   // Max online bigram logit boost on shortlist (default 1.25f)
    float    bigram_decay;        // Per-step exponential decay on bigram counts (default 0.985f)
    float    rollback_margin;     // Rollback if loss_ttt > loss_base + margin (default 0.35f)
    float    rollback_decay;      // Multiplier applied to B weights on topic shift (default 0.25f)
    uint32_t rollback_patience;   // Consecutive bad steps before rollback (default 3)
    uint32_t enable_lora;         // 1 = enable Rank-16 GPU LoRA residual
    uint32_t enable_bigram_cal;   // 1 = enable online bigram logit-bias + confidence calibration
    uint32_t enable_hidden_lora;  // 1 = also maintain 7168 -> 16 -> 7168 pre-lm_head residual
} DSparkOnlineTttConfig;

typedef struct DSparkTttCalibAdvice {
    uint32_t recommended_B;       // Dynamic SpecTree budget (6..16)
    uint32_t recommended_W;       // Dynamic branching width (1..4)
    uint32_t recommended_D;       // Dynamic tree depth (3..7)
    float    conf_temp;           // Calibrated confidence temperature multiplier
    float    ema_acc_rate;        // Recent empirical acceptance rate
    float    ema_loss_base;       // Baseline shortlist cross-entropy EMA
    float    ema_loss_ttt;        // TTT-adapted shortlist cross-entropy EMA
    uint32_t rollbacks;           // Number of topic-shift rollbacks triggered
    uint64_t update_steps;        // Total async TTT gradient steps completed
} DSparkTttCalibAdvice;

typedef struct DSparkOnlineTttCtx DSparkOnlineTttCtx;

DSparkOnlineTttConfig dspark_online_ttt_default_config(void);

// Initializes Rank-16 GPU LoRA weights (A: [16, 7168], B_m: [512, 16], optional B_h: [7168, 16]),
// AdamW moments, bigram table, and dedicated non-blocking side CUDA stream.
KimiFastStatus dspark_online_ttt_init(const DSparkOnlineTttConfig* cfg,
                                      uint32_t full_vocab,
                                      DSparkOnlineTttCtx** out_ctx);

// Resets session LoRA adapters (B -> 0, exact identity!) and online calibrators for a new prompt.
KimiFastStatus dspark_online_ttt_reset(DSparkOnlineTttCtx* ctx, cudaStream_t stream);

void dspark_online_ttt_free(DSparkOnlineTttCtx* ctx);

// Forward A (Pre-LM-Head Hidden Residual, <18 us):
//   h_out[m] = h_in[m] + lora_scale * B_h * (A * h_in[m])   (7168 -> 16 -> 7168 BF16)
// Safe no-op (copy if h_out != h_in) when enable_hidden_lora == 0 or B_h is zero.
KimiFastStatus dspark_online_ttt_apply_hidden(
    DSparkOnlineTttCtx* ctx,
    const __nv_bfloat16* d_h_in,     // [M, 7168] BF16
    __nv_bfloat16* d_h_out,          // [M, 7168] BF16 (may alias d_h_in)
    uint32_t M,
    cudaStream_t main_stream);

// Forward B (Shortlist Logit Residual + Online Bigram Bias, <15 us):
//   short_vals[m, k] += lora_scale * <B_m * (A * h[m]), markov_w2[short_ids[m, k]]>
//                     + bigram_bias(prev_tokens[m] -> short_ids[m, k])
// Modifies d_short_vals [M, 256] in-place on main_stream (100% L2-resident, zero sync!).
KimiFastStatus dspark_online_ttt_apply_shortlist(
    DSparkOnlineTttCtx* ctx,
    const __nv_bfloat16* d_h_norm,       // [M, 7168] BF16
    const __nv_bfloat16* d_markov_w2,    // [full_vocab, 512] BF16 (real DSpark weight)
    const uint32_t* d_short_ids,         // [M, 256] uint32
    float* d_short_vals,                 // [M, 256] float32 (updated in-place)
    const uint32_t* h_prev_tokens,       // [M] host prev token IDs (optional, nullptr skips bigram)
    uint32_t M,
    cudaStream_t main_stream);

// Asynchronous Side-Stream Update (<25 us, ZERO blocking on main_stream!):
// Uses already-verified (d_h_verified [N, 7168], d_short_ids [N, 256], d_short_vals_base [N, 256],
// h_target_tokens [N]) to run 1 clipped AdamW step on (A, B_m, optional B_h) on ctx's side stream,
// plus updates online bigram transitions and topic-shift rollback detector.
KimiFastStatus dspark_online_ttt_update_async(
    DSparkOnlineTttCtx* ctx,
    const __nv_bfloat16* d_h_verified,      // [N, 7168] BF16 (verified DSpark hidden states)
    const __nv_bfloat16* d_markov_w2,       // [full_vocab, 512] BF16
    const uint32_t* d_short_ids,            // [N, 256] uint32
    const float* d_short_vals_base,         // [N, 256] float32 (pre-TTT base shortlist logits)
    const uint32_t* h_prev_tokens,          // [N] verified predecessor tokens
    const uint32_t* h_target_tokens,        // [N] verified ground-truth target tokens
    uint32_t N,
    cudaStream_t main_stream);

// Updates online confidence/acceptance calibration from verified step outcome & returns advice.
void dspark_online_ttt_observe_verify(
    DSparkOnlineTttCtx* ctx,
    uint32_t drafted_tokens,
    uint32_t accepted_tokens,
    const float* step_conf,
    uint32_t conf_len,
    DSparkTttCalibAdvice* out_advice);

// Synchronizes the side TTT stream (used in benchmarks/tests or before reading exact metrics).
KimiFastStatus dspark_online_ttt_sync(DSparkOnlineTttCtx* ctx);

// Reads current calibration advice & loss telemetry without launching kernels.
void dspark_online_ttt_get_advice(const DSparkOnlineTttCtx* ctx, DSparkTttCalibAdvice* out_advice);

// ============================================================================
// Booster 3: Online Teacher-Label RLS Draft Calibration (host, per sequence)
// ============================================================================
// Every verified step yields a target ("teacher") token for EVERY tree row, including rows on
// rejected branches. For each non-root node c with parent p, the label is
//     y_c = 1  iff  target_token[p] == token[c]
// i.e. the target's own decision at p. A 65-dim feature vector phi_c (draft prob, depth, conf,
// recency/bigram history hits, coupled-Gumbel score at T > 0, 42 hashed token buckets) is
// regressed onto y_c by exponentially-weighted Recursive Least Squares (Sherman-Morrison rank-1
// updates of P = (sum lambda^k phi phi^T + delta I)^-1). The calibrated acceptance estimate
// p_hat = clamp(w . phi) re-ranks a larger draft candidate tree into the best-first subtree that is
// actually verified. Only draft proposals change; verification is untouched (KL = 0.0).
//
// Determinism: the update is single-threaded IEEE-754 double arithmetic over inputs that are
// identical on every TP rank (tree, target tokens, history), so all ranks hold bit-identical state.
#define SPEC_RLS_DIM        65u
#define SPEC_RLS_HIST_SCAN  256u    // History tokens scanned for recency/bigram features

typedef struct SpecRlsState {
    double   P[SPEC_RLS_DIM * SPEC_RLS_DIM];  // Symmetric PSD inverse-covariance
    double   w[SPEC_RLS_DIM];                 // Regression weights (init: p_hat = draft prob)
    uint64_t updates;                         // Rank-1 updates applied
    uint64_t observed_steps;                  // Verified steps observed
    double   ema_top1_draft;                  // EMA: draft-ranked best child == teacher token
    double   ema_top1_rls;                    // EMA: RLS-ranked best child == teacher token
    uint32_t initialized;                     // 0 = fresh (zero-initialized state is valid)
    uint32_t reserved;
} SpecRlsState;                               // 34,360 B per sequence

typedef struct SpecRlsContext {
    const uint32_t* history;          // Committed tokens, oldest -> newest (may be NULL)
    uint32_t        history_len;
    uint32_t        history_has_root; // 1 if history already ends with tree.tokens[0]
    float           temperature;      // > 0 enables coupled-Gumbel features
    uint32_t        reserved;
    uint64_t        seed;             // Sampling seed (coupled-Gumbel features)
} SpecRlsContext;

// Resets to the prior (p_hat == draft prob, P = delta^-1 I). Call on sequence start / prefix switch.
void spec_rls_reset(SpecRlsState* st);

// Calibrated acceptance probability of node `node` (>= 1) of `tree` (for tests / telemetry).
double spec_rls_predict(const SpecRlsState* st, const SpecRlsContext* cx,
                        const DSparkDraftTree* tree, uint32_t node);

// Re-ranks `tree` with calibrated path probabilities and keeps the best-first, ancestor-closed
// subtree of at most `budget` nodes (strict topological order, depths/masks recomputed, raw
// draft_prob preserved, path_prob := calibrated path). Returns 1 if the tree changed.
uint32_t spec_rls_select(const SpecRlsState* st, const SpecRlsContext* cx,
                         DSparkDraftTree* tree, uint32_t budget);

// Applies one RLS update per non-root node whose parent row was verified (parents < n_rows).
// target_tokens[i] is the target's token following node i. Returns the number of updates.
uint32_t spec_rls_observe(SpecRlsState* st, const SpecRlsContext* cx,
                          const DSparkDraftTree* tree, const uint32_t* target_tokens,
                          uint32_t n_rows);

// ============================================================================
// Coupled Gumbel-Max helpers (T > 0)
// ============================================================================
// Bit-identical to the target sampler's Philox4x32-10 draw (dspark_philox_gumbel).
double spec_coupled_gumbel(uint64_t seed, uint64_t pos, uint32_t id);

// RNG position of every tree row: out_pos[i] = kv_len + depth(i). Sibling rows share their draw,
// which makes tree verification output-identical to sequential sampling. Returns 0 on bad topology.
uint32_t spec_tree_rng_positions(const int32_t* parents, uint32_t n, uint64_t kv_len,
                                 uint64_t* out_pos);

#ifdef __cplusplus
}  // extern "C"
#endif
