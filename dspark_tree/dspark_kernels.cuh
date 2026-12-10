// dspark_kernels.cuh — Internal Blackwell sm_121a kernel declarations for dspark_tree
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include "kimi_dspark_tree.h"
#include "../include/kimi_w6a8_reg80.cuh"

namespace kimi::dspark {

struct Mxfp8Seg {
    const uint8_t* w;
    const uint8_t* s;
    __nv_bfloat16* out;
    uint32_t N;
    uint32_t add_residual;  // 0 = store, 1 = out += sum
};

struct MarkovQuery {
    uint32_t step_idx;   // 0..block_size-1
    uint32_t parent_tok; // Token ID u in [0, vocab)
};

// 1. Fuse 5 target tap pointers [num_rows, 7168] each -> [num_rows, 35840] MXFP8 E4M3 + UE8M0
void launch_dspark_taps5_quant(
    const __nv_bfloat16* tap0,
    const __nv_bfloat16* tap1,
    const __nv_bfloat16* tap2,
    const __nv_bfloat16* tap3,
    const __nv_bfloat16* tap4,
    uint8_t* out_q,
    uint8_t* out_s,
    uint32_t num_rows,
    uint32_t tap_col_offset,
    uint32_t total_k,
    cudaStream_t stream);

#if KIMI_W6A8_REG80
void launch_dspark_w6_reference(const uint8_t* xq, const uint8_t* xs, const Mxfp8Seg* segs, uint32_t num_segs,
                                uint32_t M, uint32_t K, cudaStream_t stream, const uint32_t* M_dev = nullptr);
#endif

// 2. Standalone BF16 -> MXFP8 act_quant for arbitrary [M, K] (K multiple of 32)
void launch_dspark_act_quant(
    const __nv_bfloat16* x,
    uint8_t* out_q,
    uint8_t* out_s,
    uint32_t M,
    uint32_t K,
    cudaStream_t stream);

// 2b. CUDA-Graph-safe BF16 -> MXFP8 act_quant reading active_rows from d_state
//     (incremental tap overlap inspired by kindlingai/tessera PR #2367 by mmastrac).
void launch_dspark_act_quant_state(
    const __nv_bfloat16* x,
    uint8_t* out_q,
    uint8_t* out_s,
    const KimiStepState* d_state,
    uint32_t max_m,
    uint32_t K,
    cudaStream_t stream);

// 3. Token embedding gather [M] token IDs -> [M, 7168] BF16
void launch_dspark_embed_gather(
    const __nv_bfloat16* embed_table,
    const uint32_t* token_ids,
    __nv_bfloat16* out_h,
    uint32_t M,
    cudaStream_t stream);

// 4. Fused RMSNorm (eps=1e-5) -> optional BF16 output + optional MXFP8 quantized output
void launch_dspark_rmsnorm_quant(
    const __nv_bfloat16* x_in,
    const __nv_bfloat16* norm_w,
    __nv_bfloat16* out_bf16,
    uint8_t* out_q,
    uint8_t* out_s,
    uint32_t M,
    uint32_t D,
    cudaStream_t stream,
    const uint32_t* M_dev = nullptr);

// 5. Blackwell sm_121a L1-tiled MXFP8 m16n8k32 GEMV (M = 1..16, up to 3 fused segments!)
// Private draft-head representation. Each group of 32 uses 18 bytes.
void launch_pack_draft_head(const uint8_t* weights, const uint8_t* scales, uint4* packed,
                            uint16_t* params, uint32_t vocab, cudaStream_t stream);
void launch_draft_int4_head(const uint4* weights, const uint16_t* params, const uint8_t* x,
                            const uint8_t* scales, int8_t* act, float2* factors, __nv_bfloat16* out,
                            uint32_t rows, uint32_t vocab, cudaStream_t stream);
cudaError_t draft_int4_head_local_bytes(size_t* bytes);

void launch_dspark_mxfp8_gemv(
    const uint8_t* xq,
    const uint8_t* xs,
    const Mxfp8Seg* segs,
    uint32_t num_segs,
    uint32_t M,
    uint32_t K,
    cudaStream_t stream,
    const uint32_t* M_dev = nullptr);

// 5a. Same GEMV on draft-only W6 weights (MXFP6 E2M3 tiles of include/kimi_turbo_w6a8.cuh, UE8M0 [N][K/32] scales)
//     with MXFP8 activations: 0-ULP identical to launch_dspark_mxfp8_gemv on the exactly expanded weights.
void launch_dspark_w6a8_gemv(
    const uint8_t* xq,
    const uint8_t* xs,
    const Mxfp8Seg* segs,   // w/s = W6 tiles and scales
    uint32_t num_segs,
    uint32_t M,
    uint32_t K,
    cudaStream_t stream,
    const uint32_t* M_dev = nullptr);

// Draft-only boot quantizer: L1 MXFP8 [N, K] -> W6 tiles [N/8][K/64][384 B] + UE8M0 [N][K/32] (N % 8 == 0,
// K % 64 == 0, w8 16-byte and w6 8-byte aligned). Any E4M3 NaN byte or reserved 0xff scale sets *d_bad to 1.
// Returns false on invalid arguments or a launch error.
bool launch_dspark_quant_w6(const uint8_t* w8, const uint8_t* s8, uint8_t* w6, uint8_t* s6,
                            uint32_t N, uint32_t K, uint32_t* d_bad, cudaStream_t stream);

// 5b. Strided-K L1-MXFP8 GEMV for incremental w_fc tap slices (K_slice = 7168, K_full = 35840).
//     mode == 0: acc_f32 = sum; mode == 1: acc_f32 += sum; mode == 2: out_bf16 = bf16(acc_f32 + sum).
//     Design inspired by kindlingai/tessera PR #2367 by mmastrac.
void launch_dspark_mxfp8_gemv_kslice(
    const uint8_t* xq,
    const uint8_t* xs,
    const uint8_t* w_fc_slice,
    const uint8_t* s_fc_slice,
    float* acc_f32,
    __nv_bfloat16* out_bf16,
    const KimiStepState* d_state,
    uint32_t max_m,
    uint32_t N_rows,
    uint32_t K_slice,
    uint32_t K_full,
    uint32_t k_off,
    uint32_t mode,
    cudaStream_t stream);

// 6. Fused Qwen3 SwiGLU (SiLU(gate) * up) + MXFP8 act_quant for down_proj
void launch_dspark_swiglu_quant(
    const __nv_bfloat16* gate,
    const __nv_bfloat16* up,
    uint8_t* out_q,
    uint8_t* out_s,
    uint32_t M,
    uint32_t width,
    cudaStream_t stream);

// 6b. Residual BF16 add: dst += delta (for TP > 1 after AllReduce)
void launch_dspark_add_residual(
    __nv_bfloat16* dst,
    const __nv_bfloat16* delta,
    uint32_t M,
    uint32_t D,
    cudaStream_t stream);

// 7. Fused per-head QK-RMSNorm (D=64, eps=1e-5) + RoPE (Pairs::Halves, theta=10000)
//    Optional store to circular sliding-window KV cache (when kv_cache_k != nullptr)
void launch_dspark_qk_norm_rope(
    __nv_bfloat16* q_or_k,         // [M, num_heads, 64] in-place
    const __nv_bfloat16* norm_w,   // [64]
    const uint32_t* positions,     // [M] (nullable: uses pos_base + row when nullptr!)
    uint32_t M,
    uint32_t num_heads,
    __nv_bfloat16* kv_cache_k,     // optional [cache_cap, num_heads, 64]
    const __nv_bfloat16* v_in,     // optional [M, num_heads, 64]
    __nv_bfloat16* kv_cache_v,     // optional [cache_cap, num_heads, 64]
    uint32_t cache_cap,
    cudaStream_t stream,
    uint32_t pos_base = 0u,
    const uint32_t* pos_base_dev = nullptr,
    const uint32_t* M_dev = nullptr);

// 8. Fused Causal Sliding-Window GQA (head_dim=64, window=2048) + output MXFP8 act_quant
//    Supports num_branches >= 1 (branch_len = 7): each branch attends to committed context KV
//    [max(0, p-2047) .. ctx_kv_len) PLUS its own branch's causal block KV [0 .. r_in_branch]!
void launch_dspark_gqa_causal_quant(
    const __nv_bfloat16* q,           // [M_blk, q_heads, 64]
    const __nv_bfloat16* k_blk,       // [M_blk, kv_heads, 64]
    const __nv_bfloat16* v_blk,       // [M_blk, kv_heads, 64]
    const __nv_bfloat16* k_ctx_cache, // [cache_cap, kv_heads, 64]
    const __nv_bfloat16* v_ctx_cache, // [cache_cap, kv_heads, 64]
    const uint32_t* blk_positions,    // [M_blk]
    uint32_t ctx_kv_len,
    uint32_t cache_cap,
    uint32_t num_branches,
    uint32_t branch_len,
    uint32_t q_heads,
    uint32_t kv_heads,
    uint8_t* out_q,                   // [M_blk, q_heads * 64] MXFP8
    uint8_t* out_s,                   // [M_blk, (q_heads * 64)/32] UE8M0
    cudaStream_t stream,
    uint32_t ctx_kv_min = 0u,
    const uint32_t* ctx_kv_len_dev = nullptr,
    const uint32_t* ctx_kv_min_dev = nullptr);

#if KIMI_DSPARK_GQA_TILED
// 8b. Tiled form of launch_dspark_gqa_causal_quant (dspark_step_kernels.cu, KIMI_DSPARK_GQA_TILED): =1 bit-identical,
//     =2 window split into fixed key ranges. The split form needs `partials` (dspark_gqa_tiled_partial_floats) and
//     zeroed `counters` (dspark_gqa_tiled_counter_count, left zeroed by every launch); =1 takes nullptr for both.
size_t dspark_gqa_tiled_partial_floats(uint32_t max_rows, uint32_t q_heads);
size_t dspark_gqa_tiled_counter_count(uint32_t max_rows, uint32_t q_heads);
void launch_dspark_gqa_tiled_quant(
    const __nv_bfloat16* q, const __nv_bfloat16* k_blk, const __nv_bfloat16* v_blk,
    const __nv_bfloat16* k_ctx_cache, const __nv_bfloat16* v_ctx_cache,
    const uint32_t* blk_positions,
    uint32_t ctx_kv_len, uint32_t cache_cap,
    uint32_t num_branches, uint32_t branch_len,
    uint32_t q_heads, uint32_t kv_heads,
    uint8_t* out_q, uint8_t* out_s, cudaStream_t stream, uint32_t ctx_kv_min,
    const uint32_t* ctx_kv_len_dev, const uint32_t* ctx_kv_min_dev,
    float* partials, uint32_t* counters);
#endif

#if KIMI_DSPARK_EPILOGUE_FUSED
// 6c. x += delta (BF16), then RMSNorm(x) -> optional BF16 out_bf16 + MXFP8 out_q / out_s (KIMI_DSPARK_EPILOGUE_FUSED):
//     bit-identical to launch_dspark_add_residual followed by launch_dspark_rmsnorm_quant. D even.
void launch_dspark_add_rmsnorm_quant(
    __nv_bfloat16* x,
    const __nv_bfloat16* delta,
    const __nv_bfloat16* norm_w,
    __nv_bfloat16* out_bf16,
    uint8_t* out_q,
    uint8_t* out_s,
    uint32_t M,
    uint32_t D,
    cudaStream_t stream);
#endif

#if KIMI_DSPARK_FC_W6A8
// 5c. launch_dspark_mxfp8_gemv_kslice on draft-only W6 w_fc tiles (launch_dspark_quant_w6 layout over K_full).
void launch_dspark_w6a8_gemv_kslice(
    const uint8_t* xq,
    const uint8_t* xs,
    const uint8_t* w6_fc_slice,
    const uint8_t* s_fc_slice,
    float* acc_f32,
    __nv_bfloat16* out_bf16,
    const KimiStepState* d_state,
    uint32_t max_m,
    uint32_t N_rows,
    uint32_t K_slice,
    uint32_t K_full,
    uint32_t k_off,
    uint32_t mode,
    cudaStream_t stream);
#endif

// 9. Exact 2-stage Warp-Parallel Top-256 Shortlist + Full-Vocab LogSumExp over [M, local_vocab]
void launch_dspark_vocab_top256(
    const __nv_bfloat16* logits,   // [M, local_vocab]
    uint32_t M,
    uint32_t vocab_offset,
    uint32_t local_vocab,
    uint32_t* stage1_ids,          // scratch [M, 64 * 32]
    float*    stage1_vals,         // scratch [M, 64 * 32]
    float*    stage1_max,          // scratch [M, 64]
    float*    stage1_sum,          // scratch [M, 64]
    uint32_t* out_ids,             // [M, 256] sorted descending
    float*    out_vals,            // [M, 256] base logits
    float*    out_lse,             // [M] exact full-vocab log_sum_exp
    cudaStream_t stream);

// 10. Precompute base confidence term: base_conf[i] = dot(conf_w[0..7168], draft_h[i]) + conf_b[0]
void launch_dspark_conf_base(
    const __nv_bfloat16* draft_h,  // [M, 7168]
    const __nv_bfloat16* conf_w,   // [7680]
    const __nv_bfloat16* conf_b,   // [1]
    float* out_base_conf,          // [M]
    uint32_t M,
    cudaStream_t stream);

// 11. Batched L2-Resident Top-256 Markov + Confidence Head (<100 us!)
//     For each query q = (step_idx, parent_tok):
//       z[tid] = shortlist_base[step_idx, tid] + dot(W1[parent_tok], W2[shortlist_id[step_idx, tid]])
//       conf[q] = sigmoid(base_conf[step_idx] + dot(conf_w[7168..7680], W1[parent_tok]))
//       Outputs top-K (K=8) sorted (id, repaired_logit, softmax_prob) + conf[q]!
void launch_dspark_markov_shortlist_batch(
    const MarkovQuery* queries,        // [num_queries]
    uint32_t num_queries,
    const uint32_t* shortlist_ids,     // [num_steps, 256]
    const float*    shortlist_base,    // [num_steps, 256]
    const __nv_bfloat16* markov_w1,    // [163840, 512]
    const __nv_bfloat16* markov_w2,    // [163840, 512]
    const __nv_bfloat16* conf_w,       // [7680] (nullable)
    const float*    base_conf,         // [num_steps] (nullable)
    uint32_t* out_top_ids,             // [num_queries, DSPARK_TOPK_PER_PARENT]
    float*    out_top_logits,          // [num_queries, DSPARK_TOPK_PER_PARENT]
    float*    out_top_probs,           // [num_queries, DSPARK_TOPK_PER_PARENT]
    float*    out_conf,                // [num_queries]
    cudaStream_t stream);

// 12. Single-CTA Zero-Sync GPU Best-First Markov SpecTree Builder (<120 us!)
//     Runs the entire Best-First Parent-Conditioned SpecTree expansion on GPU with
//     ZERO host-GPU round-trips, writing DSparkDraftTree directly to device memory.
struct GpuTreeBuildParams {
    uint32_t root_token;
    uint32_t root_kv_len;
    uint32_t budget_B;
    uint32_t width_W;
    uint32_t depth_D;
    uint32_t block_size;
    uint32_t full_vocab;
    uint32_t use_conf;
    uint32_t ran_beam2;
    uint32_t num_forks;
    uint32_t beam_forks[DSPARK_MAX_BEAM_FORKS];
    uint32_t seed_ids[DSPARK_TOPK_PER_PARENT];
    float    seed_cal[DSPARK_TOPK_PER_PARENT];
    float    root_conf;
    uint32_t adaptive;
    uint32_t shortlist_row_offset;  // Starting row in d_short_ids/vals/base_conf (0 for C=1)
    // Coupled Gumbel-Max drafting (T > 0). gumbel_temp == 0 disables it (greedy drafting).
    // Row r of this request is perturbed with the target's own Philox draw at
    // root_kv_len + (r % block_size), i.e. the RNG position of the node's parent depth.
    float    gumbel_temp;
    uint32_t gumbel_seed_lo;
    uint32_t gumbel_seed_hi;
    // Top-2 Logit Margin + 6-Parameter Damped Newton-IRLS calibration parameters (CUDA Graph safe).
    uint32_t use_margin_irls;
    float    irls_slope;
    float    irls_intercepts[DSPARK_IRLS_NUM_BINS];
    // Root parent metadata for 2-pass beam mode (ran_beam2 == 1).
    uint32_t root_top1_tok;
    float    root_margin;
    float    root_feature;
    float    root_cal_prob;
#if KIMI_TREE_D2_SIBLING
    uint32_t* reserve_d2_sibling;  // Optional private C=1 output: reserved token + 1, or zero.
#endif
};
static_assert((sizeof(GpuTreeBuildParams) & 3u) == 0u, "GpuTreeBuildParams must be 4-byte multiple");

// Per-step dynamic parameter block uploaded once via H2D memcpy before CUDA Graph replay
struct DSparkGraphState {
    uint32_t kv_len;
    uint32_t ctx_pos0;
    uint32_t kv_min_pos;
    uint32_t num_new_taps;
    uint32_t blk_toks[DSPARK_MAX_TREE_NODES];
    uint32_t blk_pos[DSPARK_MAX_TREE_NODES];
    GpuTreeBuildParams tree_params;
};

void launch_dspark_build_spectree_gpu(
    const GpuTreeBuildParams& params,
    const uint32_t* shortlist_ids,     // [num_steps, 256]
    const float*    shortlist_base,    // [num_steps, 256]
    const __nv_bfloat16* markov_w1,    // [163840, 512]
    const __nv_bfloat16* markov_w2,    // [163840, 512]
    const __nv_bfloat16* conf_w,       // [7680] (nullable)
    const float*    base_conf,         // [num_steps] (nullable)
    DSparkDraftTree* out_tree_dev,     // [1] device output
    cudaStream_t stream);

// Coupled Gumbel-Max shortlist perturbation (draft-only, lossless): for every active shortlist
// row r, vals[r, k] += T * Gumbel(seed, root_kv_len + r % block_size, ids[r, k]) using the exact
// Philox4x32-10 counter layout of the target sampler. The SpecTree builder then ranks children by
// logit / T + g, which is the draft's estimate of the target's own Gumbel-Max argmax.
// No-op when params.gumbel_temp <= 0.
void launch_dspark_coupled_gumbel_shortlist(
    const GpuTreeBuildParams& params,
    uint32_t num_rows,                 // rows starting at params.shortlist_row_offset
    const uint32_t* shortlist_ids,     // [rows, 256]
    float* shortlist_vals,             // [rows, 256] (updated in-place)
    cudaStream_t stream);

// CUDA-Graph-safe batched variant: reads params_arr_dev[q] at run time (q < num_reqs) and perturbs
// rows [shortlist_row_offset, shortlist_row_offset + block_size) of every request with T > 0.
void launch_dspark_coupled_gumbel_shortlist_batched(
    const GpuTreeBuildParams* params_arr_dev,
    uint32_t num_reqs,
    const uint32_t* shortlist_ids,
    float* shortlist_vals,
    cudaStream_t stream);

void launch_dspark_build_spectree_gpu_dev(
    const GpuTreeBuildParams* params_dev,  // [1] device-resident params (CUDA Graph safe!)
    const uint32_t* shortlist_ids,
    const float*    shortlist_base,
    const __nv_bfloat16* markov_w1,
    const __nv_bfloat16* markov_w2,
    const __nv_bfloat16* conf_w,
    const float*    base_conf,
    DSparkDraftTree* out_tree_dev,
    cudaStream_t stream);

// ============================================================================
// Batched Multi-Sequence DSpark Descriptors & Kernel Launchers (C=2..8)
// ============================================================================
struct DSparkBatchTapRow {
    const __nv_bfloat16* p[DSPARK_NUM_TAPS]; // Exact row pointers [7168] BF16 for taps 0..4
    uint32_t slot_id;                        // Destination KV slot (0..DSPARK_MULTI_KV_SLOTS-1)
    uint32_t abs_pos;                        // Absolute token pos for RoPE & ring slot (pos % W)
};

struct DSparkBatchGqaDesc {
    uint32_t slot_id;       // KV slot index in d_slot_k_slab / d_slot_v_slab
    uint32_t row_start;     // Starting row in [0..M_blk-1]
    uint32_t row_count;     // Number of block rows L for this request
    uint32_t ctx_kv_len;    // Exclusive upper bound of committed context KV (= anchor_pos)
    uint32_t ctx_kv_min;    // Inclusive lower bound of valid context KV
    uint32_t _pad[3];
};

static constexpr uint32_t DSPARK_BATCH_MAX_TAPS = 64u;

struct DSparkBatchMeta {
    DSparkBatchTapRow  tap_rows[DSPARK_BATCH_MAX_TAPS];
    DSparkBatchGqaDesc gqa_descs[DSPARK_MULTI_MAX_SLOTS];
    uint32_t           row_to_req[DSPARK_MAX_TREE_NODES];
    uint32_t           blk_toks[DSPARK_MAX_TREE_NODES];
    uint32_t           blk_pos[DSPARK_MAX_TREE_NODES];
    GpuTreeBuildParams tree_params[DSPARK_MULTI_MAX_SLOTS];
    uint32_t           total_tap_rows;  // Dynamic active tap count for CUDA Graph replay (0..16)
    uint32_t           total_blk_rows;  // Active block rows (1..16)
    uint32_t           num_reqs;        // Active requests (1..8)
    uint32_t           _pad;
};
using BatchDSparkGraphState = DSparkBatchMeta;

// 13. Batched 5-tap gather + MXFP8 act_quant across packed tap_rows[0..num_rows-1]
void launch_dspark_projected_taps(const DSparkBatchTapRow* rows, const __nv_bfloat16* norm,
                                  uint8_t* q, uint8_t* scales, uint32_t count, cudaStream_t stream);

void launch_dspark_taps5_quant_batched(
    const DSparkBatchTapRow* tap_rows_dev,
    uint8_t* out_q,
    uint8_t* out_s,
    uint32_t num_rows,
    uint32_t tap_col_offset,
    uint32_t total_k,
    cudaStream_t stream,
    const uint32_t* num_rows_dev = nullptr);

// 14. Batched QK-RMSNorm + RoPE + multi-slot ring scatter into contiguous [slots, 5, W, kv_heads, 64]
void launch_dspark_qk_norm_rope_scatter(
    __nv_bfloat16* k_in,
    const __nv_bfloat16* norm_w,
    const DSparkBatchTapRow* tap_rows_dev,
    uint32_t M,
    uint32_t num_heads,
    uint32_t layer,
    uint32_t slot_kv_window,
    __nv_bfloat16* slot_k_slab,
    const __nv_bfloat16* v_in,
    __nv_bfloat16* slot_v_slab,
    cudaStream_t stream,
    const uint32_t* M_dev = nullptr);

// 15. Batched Causal Sliding-Window GQA across isolated multi-seq KV slots + fused MXFP8 act_quant
void launch_dspark_gqa_causal_quant_batched(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k_blk,
    const __nv_bfloat16* v_blk,
    const __nv_bfloat16* slot_k_slab,
    const __nv_bfloat16* slot_v_slab,
    uint32_t layer,
    uint32_t slot_kv_window,
    const DSparkBatchGqaDesc* gqa_descs_dev,
    const uint32_t* row_to_req_dev,
    const uint32_t* blk_positions_dev,
    uint32_t M_blk,
    uint32_t q_heads,
    uint32_t kv_heads,
    uint8_t* out_q,
    uint8_t* out_s,
    cudaStream_t stream);

// 16. Multi-CTA (num_reqs x 1024) Zero-Sync GPU Best-First Markov SpecTree Builder
void launch_dspark_build_spectree_gpu_batched(
    const GpuTreeBuildParams* params_arr_dev,
    uint32_t num_reqs,
    const uint32_t* shortlist_ids,
    const float* shortlist_base,
    const __nv_bfloat16* markov_w1,
    const __nv_bfloat16* markov_w2,
    const __nv_bfloat16* conf_w,
    const float* base_conf,
    DSparkDraftTree* out_trees_dev,
    cudaStream_t stream);

}  // namespace kimi::dspark
