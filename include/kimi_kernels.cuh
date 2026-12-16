// kimi_kernels.cuh — Internal launcher declarations for Phase 1 sm_121a kernels
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include "kimi_fast.h"
#include "kimi_moe_layout.cuh"
#include "kimi_turbo_tc.h"
#include "kimi_decode_dynk.h"

// Short single-sequence FP32 decode can stage its top-16 fold before the routed all-reduce.
#ifndef KIMI_C1_SHORT_UNFUSED
#define KIMI_C1_SHORT_UNFUSED 1
#endif
#ifndef KIMI_C1_SHORT_UNFUSED_CHECK
#define KIMI_C1_SHORT_UNFUSED_CHECK 0
#endif
static_assert(KIMI_C1_SHORT_UNFUSED == 0 || KIMI_C1_SHORT_UNFUSED == 1);
static_assert(KIMI_C1_SHORT_UNFUSED_CHECK == 0 ||
              (KIMI_C1_SHORT_UNFUSED_CHECK == 1 && KIMI_C1_SHORT_UNFUSED == 1));

struct CommV5DevMem;

namespace kimi {

// ============================================================================
// 1. Fused Block AttnRes + RmsNorm (+ optional MXFP8 act_quant epilogue)
// ============================================================================
struct AttnResPtrs {
    const __nv_bfloat16* cands[KIMI_MAX_BANK + 1];  // bank[0..n-2], prefix = cands[n-1]
    uint32_t num_cands;                             // 1..9
};

// Auto: launched rows <= 6 (explicit_m, or KIMI_MAX_DECODE_M when explicit_m == 0) use the
// 7-CTA thread-block-cluster kernel (one row spread over 7 SMs, 42 CTAs = one wave on 48 SMs);
// larger M uses the 448-thread kernel. Legacy forces the latter (parity tests).
// Both produce bit-identical outputs.
enum class AttnResImpl : uint32_t { Auto = 0u, Legacy = 1u };

// Exact (0-ULP) static barrier-free row-wise kernel fusions for decode. KIMI_STATIC_ROW_FUSE (default 1 since v1.5.2)
// turns on chains 2 and 3; chain 1 also needs KIMI_STATIC_ROW_FUSE_FB (default 0: slower from 8 rows up, +40 % at 16):
//   Chain #1 (69x/step): act_quant(128) + fb_gemv(2048x128) -> launch_mxfp8_gemv_bf16_in_k128 (with PDL)
//   Chain #2 (24x/step): rms_norm_quant(1536) + mla_kv_norm_append(576) + dsa_k_norm_append(128) -> 1 kernel (-48 launches)
//   Chain #3 (12x/step): cudaMemsetAsync(attn_bank) + launch_attn_res_norm -> fused zero_bank_dst (-12 memsets)
// Same output bits and collectives either way, so no StartupDigest bit.
#ifndef KIMI_STATIC_ROW_FUSE
#define KIMI_STATIC_ROW_FUSE 1
#endif
#ifndef KIMI_STATIC_ROW_FUSE_FB
#define KIMI_STATIC_ROW_FUSE_FB 0
#endif
#if KIMI_STATIC_ROW_FUSE != 0 && KIMI_STATIC_ROW_FUSE != 1
#error "KIMI_STATIC_ROW_FUSE must be 0 or 1"
#endif
#if KIMI_STATIC_ROW_FUSE_FB != 0 && !(KIMI_STATIC_ROW_FUSE_FB == 1 && KIMI_STATIC_ROW_FUSE == 1)
#error "KIMI_STATIC_ROW_FUSE_FB must be 0, or 1 with KIMI_STATIC_ROW_FUSE=1"
#endif

cudaError_t launch_attn_res_norm(
    const AttnResPtrs& ptrs,
    const __nv_bfloat16* res_norm,   // [7168]
    const __nv_bfloat16* res_proj,   // [7168]
    const __nv_bfloat16* out_norm,   // [7168]
    __nv_bfloat16* out_bf16,         // [M, 7168]
    uint8_t* out_fp8,                // optional [M, 7168] E4M3 (nullptr to skip)
    uint8_t* out_fp8_scales,         // optional [M, 224] UE8M0
    const KimiStepState* d_state,    // nullptr for explicit M (prefill)
    uint32_t explicit_m,
    cudaStream_t stream,
    AttnResImpl impl = AttnResImpl::Auto,
    __nv_bfloat16* zero_bank_dst = nullptr,  // optional [zero_rows, 7168] bank to zero in parallel
    uint32_t zero_rows = 0u);

// True when this device accepts the 7-CTA cluster launch used by AttnResImpl::Auto
// (selected only when the launched row count is <= 6: one 42-CTA wave on 48 SMs).
bool attn_res_cluster_active();

// Returns and clears the first launch_attn_res_norm error on this host thread. Capture and
// step boundaries call it to fail closed when a recorder could not propagate the error.
cudaError_t attn_res_take_launch_error();

// Latches `err` (if it is the first error on this host thread) for attn_res_take_launch_error(). Used by
// launchers that cannot return a result to their recorder, e.g. a failed --turbo W4/W6 GEMV dispatch.
void latch_launch_error(cudaError_t err);

// ============================================================================
// 2. Fused BF16 Router GEMV + Sigmoid + Bias + Top-16 + Unit-Sum
// ============================================================================
struct RouterCand {
    float    biased;
    float    sig;
    uint32_t id;
};

void launch_router_bf16_topk16(
    const __nv_bfloat16* x,          // [M, 7168]
    const __nv_bfloat16* w_router,   // [num_experts_local, 7168] (896 full or 152 TP6-sharded)
    const float* bias,               // [896]
    uint32_t* out_ids,               // [M, 16]
    float* out_gates,                // [M, 16]
    float* d_logits_scratch,         // [M, 896] scratch
    const KimiStepState* d_state,    // nullptr for explicit M
    uint32_t explicit_m,
    cudaStream_t stream,
    uint32_t num_experts_local = KIMI_EXPERTS);

void launch_router_bf16_local_topk16(
    const __nv_bfloat16* x,          // [M, 7168] BF16
    const __nv_bfloat16* w_router,   // [router_count, 7168] BF16
    const float* bias,               // [router_count] FP32
    uint32_t router_offset,
    uint32_t router_count,
    RouterCand* out_local_cands,     // [M, 16] local Top-16 candidates
    float* d_logits_scratch,         // [M, 896] FP32 scratch
    const KimiStepState* d_state,
    uint32_t explicit_m,
    cudaStream_t stream);

// ============================================================================
// 3. Blackwell sm_121a L1 Tile-Packed MXFP8 Dense GEMV (M=1..16) & Prefill GEMM
// ============================================================================
struct Fp8Seg {
    const uint8_t* w;      // L1 tiled [N/8][K/64][8][64] E4M3
    const uint8_t* s;      // [N/32][K/32] UE8M0
    __nv_bfloat16* out;    // [M, N]
    uint32_t N;
};

struct RdmaQuarterHook {
    __nv_bfloat16* stage_buf;        // Direct-stage RDMA send slot (nullptr = disabled)
    uint32_t* quarter_counters;      // [4] atomic completion counters
    uint64_t* proxy_doorbell;        // [4] sys-scope doorbell words for dual-rail proxy
    uint32_t seq;
};

// Returns false when nothing (or not everything) was launched: invalid arguments, or a failed opt-in --turbo W4/W6
// dispatch (which is also latched for attn_res_take_launch_error(), so recorders that ignore the result still
// fail closed at their capture or step boundary).
bool launch_mxfp8_gemv_multi(
    const uint8_t* xq,               // [M, K] E4M3
    const uint8_t* xs,               // [M, K/32] UE8M0
    const Fp8Seg* segs,
    uint32_t num_segs,
    uint32_t K,
    const KimiStepState* d_state,    // reads active_rows on device (1..16)
    uint32_t explicit_m,
    const RdmaQuarterHook* rdma,     // optional quarter-tile RDMA staging
    cudaStream_t stream,
    bool is_v7 = false);

// L1-packed projection of up to 16 tokens, with FP32 output for a distributed reduction.
cudaError_t launch_mxfp8_gemv_root_fp32(
    const uint8_t* xq, const uint8_t* xs, const uint8_t* weight, const uint8_t* scales,
    uint32_t n, uint32_t k, float* out, cudaStream_t stream, uint32_t rows = 1u);

// Direct-to-decode_send GEMV epilogue (16B aligned uint4 stores over NVLink-C2C) with
// race-free dynamic bank resolution and prior NIC DMA send-credit wait (CUDA Graph safe).
void launch_mxfp8_gemv_direct_stage(
    const uint8_t* xq,               // [M, K] E4M3
    const uint8_t* xs,               // [M, K/32] UE8M0
    const uint8_t* w_tiled,          // L1 tiled [N/8][K/64][8][64] or v7 repacked E4M3
    const uint8_t* ws,               // [N][K/32] or v7 repacked UE8M0
    uint32_t N,
    uint32_t K,
    uint32_t out_row_stride_bf16,    // row stride in BF16 elements inside decode_send
    const ::CommV5DevMem* comm_mem,  // comm_v5 transport descriptor
    uint32_t comm_slot,              // logical decode slot (e.g. ATTN_AR or DOWN_ROUTER_AG)
    const KimiStepState* d_state,
    uint32_t explicit_m,
    cudaStream_t stream,
    bool is_v7 = false);

// Fused BF16->MXFP8 prologue + K=128 MXFP8 GEMV (for KDA w_fb [N=2048, K=128], M=1..16).
// 0-ULP bit-exact with launch_act_quant_bf16_to_mxfp8 + launch_mxfp8_gemv_multi!
// Returns false on invalid args or launch failure (latches error for decode recorders).
bool launch_mxfp8_gemv_bf16_in_k128(
    const __nv_bfloat16* x_bf16,     // [M, 128] BF16
    const uint8_t* w_tiled,          // L1 tiled [N/8][2][8][64] or v7 repacked E4M3
    const uint8_t* ws,               // [N][4] or v7 repacked UE8M0
    __nv_bfloat16* out,              // [M, N] BF16
    uint32_t N,
    const KimiStepState* d_state,
    uint32_t explicit_m,
    cudaStream_t stream,
    bool is_v7 = false);

bool launch_mxfp8_prefill_gemm(
    const uint8_t* xq,               // [M, K] E4M3
    const uint8_t* xs,               // [M, K/32] UE8M0
    const uint8_t* w_tiled,          // L1 tiled [N/8][K/64][8][64] or v7 repacked E4M3
    const uint8_t* ws,               // [N][K/32] or v7 repacked UE8M0
    __nv_bfloat16* out,              // [M, N]
    uint32_t M, uint32_t N, uint32_t K,
    cudaStream_t stream,
    bool is_v7 = false);

void launch_act_quant_bf16_to_mxfp8(
    const __nv_bfloat16* x,
    uint8_t* xq,
    uint8_t* xs,
    uint32_t M, uint32_t K,
    const KimiStepState* d_state,
    cudaStream_t stream);

// ============================================================================
// 7. Auxiliary 93-Layer Runtime & DSpark Kernels
// ============================================================================
struct ArgmaxPair {
    float    val;
    uint32_t id;
};

void launch_embed_gather(
    const __nv_bfloat16* embed_table, __nv_bfloat16* out_h,
    const KimiStepState* d_state, const uint32_t* explicit_tokens,
    uint32_t explicit_m, cudaStream_t stream);

void launch_situ_quant(
    const __nv_bfloat16* gate, const __nv_bfloat16* up,
    uint8_t* out_q, uint8_t* out_s, uint32_t width,
    const KimiStepState* d_state, uint32_t explicit_m, cudaStream_t stream);

void launch_routed_norm_quant(
    const float* x_in, const __nv_bfloat16* norm_w,
    uint8_t* out_q, uint8_t* out_s,
    const KimiStepState* d_state, uint32_t explicit_m, cudaStream_t stream);

void launch_vocab_local_argmax(
    const __nv_bfloat16* logits, uint32_t vocab_offset, uint32_t local_vocab,
    float* out_val, uint32_t* out_id,
    const KimiStepState* d_state, uint32_t explicit_m, cudaStream_t stream);

#ifndef KIMI_LOGPROB_SHARD_DEFINED
#define KIMI_LOGPROB_SHARD_DEFINED
struct alignas(16) KimiLogprobShard {
    double   shard_sum;
    float    local_max;
    float    chosen_logit;
    uint32_t top_k;
    uint32_t inf_count;
    uint32_t chosen_valid;   // 0 = non-owner rank, 1 = finite/-Inf, 2 = NaN
    uint32_t reserved0;
    uint32_t top_ids[KIMI_MAX_TOP_LOGPROBS];
    float    top_logits[KIMI_MAX_TOP_LOGPROBS];
};
static_assert(sizeof(KimiLogprobShard) == 192u, "KimiLogprobShard size mismatch");
static_assert(alignof(KimiLogprobShard) == 16u, "KimiLogprobShard align mismatch");
#endif

void launch_vocab_local_logprobs(
    const __nv_bfloat16* logits,
    uint32_t vocab_offset,
    uint32_t local_vocab,
    const uint32_t* d_row_indices,
    const uint32_t* d_chosen_tokens,
    uint32_t num_rows,
    uint32_t top_k,
    KimiLogprobShard* out_shards,
    cudaStream_t stream);

void launch_dspark_markov_shortlist(
    const uint32_t* shortlist_ids, const float* shortlist_base,
    const __nv_bfloat16* markov_w1, const __nv_bfloat16* markov_w2,
    uint32_t prev_tok, float* out_scores, uint32_t* out_best_tok,
    cudaStream_t stream);

void launch_kda_commit_leaf(
    const float* kda_tree_states, float* kda_committed_state,
    const KimiStepState* d_state, cudaStream_t stream,
    const __nv_bfloat16* conv_tree_hist = nullptr,
    __nv_bfloat16* conv_committed_hist = nullptr);

// v7 Log-Structured Tree-KDA: compact (k, v, dec, rate) log per (node, head) = 388 floats = 1552 B
// Saves 1.05 GiB/rank (26.7 MiB vs 1,104 MiB) & cuts tree-KDA DRAM traffic 4.7x!
static constexpr uint32_t KIMI_KDA_LOG_STRIDE = 388u;  // k[128], v[128], dec[128], rate[1], pad[3]
static constexpr size_t   KIMI_KDA_LOG_LAYER_BYTES =
    size_t(KIMI_MAX_DECODE_M) * size_t(KIMI_HEADS_TP6) * size_t(KIMI_KDA_LOG_STRIDE) * sizeof(float);

// Tree-KDA implementation selector. Dfs48 is production; the others exist for parity tests:
// Dfs48Replay disables SMEM checkpoints (exact path replay), Paths64 is the pre-K-2a
// 64-CTA per-path kernel followed by a separate o_norm launch.
enum class KdaTreeImpl : uint32_t { Dfs48 = 0u, Dfs48Replay = 1u, Paths64 = 2u };

// Host-side view of one unbatched workspace. Each concurrently used y buffer owns
// 16 counters, initially zero. A caller supplying only y can still run Paths64.
struct KdaTreeScratch {
    float* y;
    uint32_t* arrivals;
    KdaTreeScratch(float* y = nullptr, uint32_t* arrivals = nullptr) : y(y), arrivals(arrivals) {}
    operator float*() const { return y; }  // split-V decode only consumes y
};

void launch_kda_tree_log_decode(
    const __nv_bfloat16* q_raw, const __nv_bfloat16* k_raw,
    const __nv_bfloat16* v_raw, const __nv_bfloat16* g_raw,
    const __nv_bfloat16* fb_raw, const __nv_bfloat16* b_raw,
    const __nv_bfloat16* conv_q, const __nv_bfloat16* conv_k, const __nv_bfloat16* conv_v,
    const float* dt_bias, const float* a_log, const __nv_bfloat16* o_norm,
    __nv_bfloat16* conv_hist_q, __nv_bfloat16* conv_hist_k, __nv_bfloat16* conv_hist_v,
    const float* kda_state,          // [16, 128, 128] read-only committed root!
    float* kda_tree_log,             // [16, 16, 388] compact per-node log!
    __nv_bfloat16* conv_tree_hist,   // [16, 9 * 2048] post-node conv history
    KdaTreeScratch scratch,          // [16, 2048] FP32 y, optional [16] arrival counters
    __nv_bfloat16* out_bf16, uint8_t* out_fp8, uint8_t* out_fp8_scales,
    const KimiStepState* d_state, uint32_t explicit_m, cudaStream_t stream,
    KdaTreeImpl impl = KdaTreeImpl::Dfs48);

cudaError_t launch_kda_commit_log(
    const float* kda_tree_log,       // [16, 16, 388]
    float* kda_committed_state,      // [16, 128, 128] updated in-place along accepted_path!
    const KimiStepState* d_state,
    cudaStream_t stream,
    const __nv_bfloat16* conv_tree_hist = nullptr,
    __nv_bfloat16* conv_committed_hist = nullptr);

cudaError_t launch_kda_commit_log_multi(
    const float* kda_tree_log0,
    float* kda_committed_state0,
    const __nv_bfloat16* conv_tree_hist0,
    __nv_bfloat16* conv_committed_hist0,
    uint64_t layer_stride_bytes,
    uint32_t num_layers,
    const KimiStepState* d_state,
    cudaStream_t stream);

void launch_add_residual_bf16(
    __nv_bfloat16* dst_prefix, const __nv_bfloat16* delta_a, const float* delta_b_f32,
    uint32_t width, const KimiStepState* d_state, uint32_t explicit_m, cudaStream_t stream);

// Pack [moe_accum_f32(3584) || shared_f32(7168)] -> [M, 10752] BF16 for 1 combined FFN AllReduce!
static constexpr uint32_t KIMI_MOE_SHARED_COLS = KIMI_ROUTED_HIDDEN + KIMI_HIDDEN;  // 10,752

void launch_pack_moe_shared_bf16(
    const float* moe_accum_f32, const float* shared_f32,
    __nv_bfloat16* packed_out, const KimiStepState* d_state, uint32_t explicit_m, cudaStream_t stream);

// Exact post-AllReduce routed_norm on full [M, 3584] inside packed [M, 10752] -> MXFP8 for up_proj!
void launch_routed_norm_quant_packed_bf16(
    const __nv_bfloat16* packed_full, const __nv_bfloat16* norm_w,
    uint8_t* out_q, uint8_t* out_s,
    const KimiStepState* d_state, uint32_t explicit_m, cudaStream_t stream);

// Final FFN residual add: prefix += up_proj_out + packed_full[:, 3584..10752]
void launch_add_routed_shared_residual(
    __nv_bfloat16* dst_prefix, const __nv_bfloat16* up_proj_out, const __nv_bfloat16* packed_full,
    const KimiStepState* d_state, uint32_t explicit_m, cudaStream_t stream);

// Pure-FP32 variants (zero intermediate BF16 rounding before routed_norm or shared residual add!)
void launch_pack_moe_shared_f32(
    const float* moe_accum_f32, const float* shared_f32, float* packed_out_f32,
    const KimiStepState* d_state, uint32_t explicit_m, cudaStream_t stream);

void launch_routed_norm_quant_packed_f32(
    const float* packed_full_f32, const __nv_bfloat16* norm_w,
    uint8_t* out_q, uint8_t* out_s,
    const KimiStepState* d_state, uint32_t explicit_m, cudaStream_t stream);

void launch_add_routed_shared_residual_f32(
    __nv_bfloat16* dst_prefix, const __nv_bfloat16* up_proj_out, const float* packed_full_f32,
    const KimiStepState* d_state, uint32_t explicit_m, cudaStream_t stream);

// ============================================================================
// 4. Fused KDA (Conv1d + SiLU + RMS + Decay + Tree-KDA + O-Norm*Gate)
// ============================================================================
void launch_kda_fused_decode(
    const __nv_bfloat16* q_raw,      // [M, 2048]
    const __nv_bfloat16* k_raw,      // [M, 2048]
    const __nv_bfloat16* v_raw,      // [M, 2048]
    const __nv_bfloat16* g_raw,      // [M, 2048]
    const __nv_bfloat16* fb_raw,     // [M, 2048]
    const __nv_bfloat16* b_raw,      // [M, 16]
    const __nv_bfloat16* conv_q,     // [2048, 4]
    const __nv_bfloat16* conv_k,     // [2048, 4]
    const __nv_bfloat16* conv_v,     // [2048, 4]
    const float* dt_bias,            // [2048]
    const float* a_log,              // [16]
    const __nv_bfloat16* o_norm,     // [128]
    __nv_bfloat16* conv_hist_q,      // [3, 2048] committed history
    __nv_bfloat16* conv_hist_k,      // [3, 2048]
    __nv_bfloat16* conv_hist_v,      // [3, 2048]
    float* kda_state,                // [16, 128, 128] FP32 recurrent state (committed)
    float* kda_tree_states,          // [16, 16, 128, 128] per-node scratch states
    __nv_bfloat16* out_bf16,         // [M, 2048]
    uint8_t* out_fp8,                // [M, 2048] fused act_quant for o_proj
    uint8_t* out_fp8_scales,         // [M, 64]
    const KimiStepState* d_state,
    uint32_t explicit_m,
    cudaStream_t stream,
    __nv_bfloat16* conv_tree_hist = nullptr,   // optional [16, 3, 3, 2048] post-node conv history
    float* kda_y_scratch = nullptr);           // optional [16, 2048] FP32 scratch -> enables 64-CTA split-V KDA!

// One target-only decode row at TP5. Per-head buffers have 24 packed heads.
// The active heads advance in place, and the unused columns produce zero.
cudaError_t launch_kda_fused_root_tp5(
    const __nv_bfloat16* q_raw, const __nv_bfloat16* k_raw, const __nv_bfloat16* v_raw,
    const __nv_bfloat16* g_raw, const __nv_bfloat16* fb_raw, const __nv_bfloat16* b_raw,
    const __nv_bfloat16* conv_q, const __nv_bfloat16* conv_k, const __nv_bfloat16* conv_v,
    const float* dt_bias, const float* a_log, const __nv_bfloat16* o_norm,
    __nv_bfloat16* conv_hist_q, __nv_bfloat16* conv_hist_k, __nv_bfloat16* conv_hist_v,
    float* kda_state, __nv_bfloat16* out_bf16, uint8_t* out_fp8, uint8_t* out_fp8_scales,
    uint32_t rank, cudaStream_t stream);

// v8 Heterogeneous Batched Tree-KDA + Fused FP32->MXFP8 Act-Quant (0-ULP match to single-stream KDA!)
void launch_batched_kda_step_quant(
    const uint32_t* d_row_in_slots,  // [B] KDA slab input slot per row
    const uint32_t* d_row_out_slots, // [B] KDA slab output slot per row
    const uint32_t* d_seq_starts,    // [num_seqs] starting row index per seq
    const uint32_t* d_seq_counts,    // [num_seqs] row count per seq
    uint32_t num_seqs,
    uint32_t layer,
    uint32_t num_kda_layers,
    const __nv_bfloat16* q_raw,      // [B, 2048]
    const __nv_bfloat16* k_raw,      // [B, 2048]
    const __nv_bfloat16* v_raw,      // [B, 2048]
    const __nv_bfloat16* g_raw,      // [B, 2048]
    const __nv_bfloat16* fb_raw,     // [B, 2048]
    const __nv_bfloat16* b_raw,      // [B, 16]
    const __nv_bfloat16* conv_q,     // [2048, 4]
    const __nv_bfloat16* conv_k,     // [2048, 4]
    const __nv_bfloat16* conv_v,     // [2048, 4]
    const float* dt_bias,            // [2048]
    const float* a_log,              // [16]
    const __nv_bfloat16* o_norm,     // [128]
    float* kda_state_slab,           // [slots, num_kda_layers, 16, 128, 128] FP32
    __nv_bfloat16* kda_conv_slab,    // [slots, num_kda_layers, 9, 2048] BF16
    __nv_bfloat16* out_bf16,         // [B, 2048]
    uint8_t* out_fp8,                // [B, 2048] fused FP32->MXFP8 act_quant for o_proj
    uint8_t* out_fp8_scales,         // [B, 64]
    cudaStream_t stream);

// v8 Strided Batched Exact Causal DSA Top-2048 (0-ULP match to ctx_v6 over sched_v7 d_dsa_kv_slab!)
// Supports both replicated (world=1) and 6-way sharded (rank scores owned pages + rank 0 scores staged).
void launch_batched_dsa_select_topk_strided(
    const __nv_bfloat16* d_dsa_layer_base,  // sched_v7 dsa_slab + mla_idx * 256 * 128
    uint64_t dsa_page_stride_elems,         // num_mla_layers * 256 * 128
    uint32_t max_local_pages,
    const uint32_t* d_local_page_table,     // [max_logical_pages] -> local phys page or 0xFFFFFFFF
    uint32_t max_logical_pages,
    const uint32_t* d_owned_logical_pages,  // [num_owned_pages] ascending logical page IDs owned here
    uint32_t num_owned_pages,
    uint32_t committed_kv_len,
    const __nv_bfloat16* d_stage_dsa,       // [M, 128] or nullptr
    uint32_t include_staged,                // 1 on rank 0 / replicated; 0 on sharded ranks 1..5
    const __nv_bfloat16* d_q_idx,           // [M, 32, 128]
    const __nv_bfloat16* d_head_w_bf16,     // [M, 32]
    uint32_t M,                             // 1..16
    uint32_t keep_k,                        // 2048
    float* d_scr_scores,                    // [M, max_keys_cap]
    uint32_t* d_scr_pos,                    // [M, max_keys_cap]
    uint32_t* d_scr_slots,                  // [M, max_keys_cap]
    uint32_t max_keys_cap,
    uint32_t* d_scr_hist,                   // [M, 2048]
    uint32_t* d_scr_meta,                   // [M, 4]
    uint32_t* d_out_slots,                  // [M, keep_k]
    uint32_t* d_out_pos,                    // [M, keep_k]
    float* d_out_scores,                    // [M, keep_k]
    uint32_t* d_out_counts,                 // [M]
    cudaStream_t stream);

// Helper: populate [0..committed_kv_len-1] identity slots for shared committed KV gather
void launch_build_identity_slots(uint32_t* d_slots, uint32_t count, cudaStream_t stream);

// Helper: broadcast shared gathered committed KV [committed_kv_len, 576] + causal staged [0..row]
// into per-row [M, keep_k, 576] + d_counts[M] ready for ctx_v6_mla_attend_gathered!
void launch_broadcast_shared_kv_with_staged(
    const __nv_bfloat16* d_shared_committed_kv,  // [committed_kv_len, 576] (nullable if 0)
    uint32_t committed_kv_len,
    const __nv_bfloat16* d_stage_mla,            // [M, 576]
    uint32_t M,
    uint32_t keep_k,
    __nv_bfloat16* d_out_gathered_kv,            // [M, keep_k, 576]
    uint32_t* d_out_counts,                      // [M]
    cudaStream_t stream);

// ============================================================================
// 5. Fused MLA-DSA Tree Attention (Index + Top-2048 + Absorbed MLA64 + Gate)
// ============================================================================
void launch_mla_dsa_decode(
    const __nv_bfloat16* q_nope,     // [M, 16, 512] absorbed q_nope @ W_uk
    const __nv_bfloat16* q_rope,     // [M, 16, 64]
    const __nv_bfloat16* kv_cache,   // [kv_len, 576] latent(512) + rope(64)
    const __nv_bfloat16* g_raw,      // [M, 2048]
    const uint32_t* topk_idx,        // [M, keep] selected KV indices (nullptr = full kv_len)
    uint32_t kv_len,
    uint32_t keep_k,
    __nv_bfloat16* out_latent,       // [M, 16, 512]
    const KimiStepState* d_state,
    uint32_t explicit_m,
    cudaStream_t stream,
    float* partial_acc = nullptr,
    float* partial_ml  = nullptr,
    const __nv_bfloat16* tree_kv = nullptr);  // optional [16, 576] node-staged tree KV!

#if defined(KIMI_TURBO_MLA_TC) && KIMI_TURBO_MLA_TC
void launch_mla_dsa_decode_tc(
    const __nv_bfloat16* q_nope,
    const __nv_bfloat16* q_rope,
    const __nv_bfloat16* kv_cache,
    const __nv_bfloat16* g_raw,
    const uint32_t* topk_idx,
    uint32_t kv_len,
    uint32_t keep_k,
    __nv_bfloat16* out_latent,
    const KimiStepState* d_state,
    uint32_t explicit_m,
    cudaStream_t stream,
    float* partial_acc = nullptr,
    float* partial_ml  = nullptr,
    const __nv_bfloat16* tree_kv = nullptr);
#endif

void launch_rms_norm_quant(
    const __nv_bfloat16* x_in, const __nv_bfloat16* norm_w,
    __nv_bfloat16* out_bf16, uint8_t* out_q, uint8_t* out_s,
    uint32_t D, const KimiStepState* d_state, uint32_t explicit_m, cudaStream_t stream);

#if KIMI_AST_TIDE
bool launch_ast_tide(
    const __nv_bfloat16* qb, const __nv_bfloat16* wuk, unsigned stride,
    __nv_bfloat16* qnope, __nv_bfloat16* qrope, const __nv_bfloat16* kv,
    const __nv_bfloat16* tree, unsigned kvcap, float* pac, float* pml, __nv_bfloat16* lat,
    const __nv_bfloat162* wuv, const __nv_bfloat16* gate, __nv_bfloat16* out,
    uint8_t* xq, uint8_t* xs, const KimiStepState* state, unsigned m, cudaStream_t st);
#endif

void launch_mla_absorb_q(
    const __nv_bfloat16* q_b_out, const __nv_bfloat16* kv_b_w,
    __nv_bfloat16* out_q_abs, __nv_bfloat16* out_q_pe,
    const KimiStepState* d_state, uint32_t explicit_m, cudaStream_t stream,
    uint32_t wuk_stride_rows = 256u);

void launch_mla_kv_norm_append(
    const __nv_bfloat16* kv_a_out, const __nv_bfloat16* kv_norm_w,
    __nv_bfloat16* kv_cache, uint32_t start_pos, uint32_t kv_cap,
    const KimiStepState* d_state, uint32_t explicit_m, cudaStream_t stream,
    __nv_bfloat16* tree_kv = nullptr);

// Centered affine DSA k_norm + append into dsa_cache[pos] (M=1 in-place) OR stage_dsa[row] (tree)!
void launch_dsa_k_norm_append(
    const __nv_bfloat16* k_proj,      // [M, 128]
    const __nv_bfloat16* k_norm_w,    // [128]
    const __nv_bfloat16* k_norm_b,    // [128]
    __nv_bfloat16* dsa_cache,         // [kv_cap, 128]
    uint32_t start_pos, uint32_t kv_cap,
    const KimiStepState* d_state, uint32_t explicit_m, cudaStream_t stream,
    __nv_bfloat16* stage_dsa = nullptr);

// Barrier-free static fusion of the 3 row-wise post-mla_in norms (0-ULP bit-identical):
//   q_norm_quant (1536) + mla_kv_norm_append (576) + optional dsa_k_norm_append (128) in 1 grid.
cudaError_t launch_mla_post_in_norms_fused(
    const __nv_bfloat16* qa_in,       // [M, 1536]
    const __nv_bfloat16* q_norm_w,    // [1536]
    uint8_t* qr_fp8,                  // [M, 1536]
    uint8_t* qr_sc,                   // [M, 48]
    const __nv_bfloat16* kva_in,      // [M, 576]
    const __nv_bfloat16* kv_norm_w,   // [512]
    __nv_bfloat16* kv_cache,          // [kv_cap, 576] (used when tree_kv == nullptr)
    __nv_bfloat16* tree_kv,           // optional [M, 576]
    const __nv_bfloat16* dsa_k_in,    // optional [M, 128] (nullptr skips DSA branch)
    const __nv_bfloat16* dsa_knorm_w, // [128]
    const __nv_bfloat16* dsa_knorm_b, // [128]
    __nv_bfloat16* dsa_cache,         // [kv_cap, 128] (used when stage_dsa == nullptr)
    __nv_bfloat16* stage_dsa,         // optional [M, 128]
    uint32_t start_pos, uint32_t kv_cap,
    const KimiStepState* d_state, uint32_t explicit_m, cudaStream_t stream);

// Fused v5 coalesced W_uv unabsorb * sigmoid(g) + optional MXFP8 act_quant (supports d_state inside CUDA Graph!)
// TP5 projections over 24 packed heads, with 19 or 20 live heads by rank.
cudaError_t launch_mla_tp5_absorb_q(
    const __nv_bfloat16* qb, const __nv_bfloat16* wuk, __nv_bfloat16* q_abs, __nv_bfloat16* q_rope,
    uint32_t rows, uint32_t rank, uint32_t wuk_stride_rows, cudaStream_t stream);
cudaError_t launch_mla_tp5_unabsorb_v(
    const __nv_bfloat16* latent, const __nv_bfloat162* wuv, const __nv_bfloat16* gate,
    __nv_bfloat16* out_bf16, uint8_t* out_fp8, uint8_t* out_scales,
    uint32_t rows, uint32_t rank, cudaStream_t stream);

void launch_mla_unabsorb_v_coalesced_state(
    const __nv_bfloat16* out_latent,      // [M, 16, 512]
    const __nv_bfloat162* wuv_packed,     // [16, 256, 128] bf16x2
    const __nv_bfloat16* g_raw,           // [M, 2048]
    __nv_bfloat16* out_bf16, uint8_t* out_q, uint8_t* out_s,
    const KimiStepState* d_state, uint32_t explicit_m, cudaStream_t stream);

// Fast causal MLA prefill for start_pos + M <= 2048 (1 CTA per token row, 16 heads share SMEM KV, 0 spills!)
void launch_mla_prefill_causal(
    const __nv_bfloat16* q_nope,          // [M, 16, 512]
    const __nv_bfloat16* q_rope,          // [M, 16, 64]
    const __nv_bfloat16* kv_cache,        // [kv_cap, 576] (already contains [0 .. start_pos + M - 1])
    uint32_t start_pos,
    uint32_t M,
    __nv_bfloat16* out_latent,            // [M, 16, 512]
    cudaStream_t stream);

#if defined(KIMI_TURBO_MLA_TC) && KIMI_TURBO_MLA_TC
void launch_mla_prefill_causal_tc(
    const __nv_bfloat16* q_nope,
    const __nv_bfloat16* q_rope,
    const __nv_bfloat16* kv_cache,
    uint32_t start_pos,
    uint32_t M,
    __nv_bfloat16* out_latent,
    cudaStream_t stream);
#endif

void launch_mla_commit_kv_path(
    const __nv_bfloat16* tree_kv,
    __nv_bfloat16* kv_cache,
    uint32_t kv_cap,
    const KimiStepState* d_state,
    cudaStream_t stream);

void launch_mla_unabsorb_v_gate_quant(
    const __nv_bfloat16* out_latent, const __nv_bfloat16* kv_b_w,
    const __nv_bfloat16* g_raw, __nv_bfloat16* out_bf16,
    uint8_t* out_q, uint8_t* out_s,
    const KimiStepState* d_state, uint32_t explicit_m, cudaStream_t stream);

void launch_dsa_indexer_score_topk(
    const __nv_bfloat16* q_idx,      // [M, 32, 128]
    const __nv_bfloat16* k_cache,    // [kv_len, 128]
    const float* head_weights,       // [M, 32]
    uint32_t kv_len,
    uint32_t keep_k,
    uint32_t* out_topk_idx,          // [M, keep_k]
    const KimiStepState* d_state,
    uint32_t explicit_m,
    cudaStream_t stream);

// ============================================================================
// 6. Contiguous TP6 k1p5 MoE (Fused FC1 + QUAD-ob Down + Prefill bm=64 PF_WT_DB)
//    & Fast trellis_k2 Shared MLP
// ============================================================================
struct ActiveExpertGroup {
    uint32_t expert_id;              // 0..895
    uint32_t nr;                     // 1..8 active rows in this group
    uint32_t row_ids[8];             // token row index in 0..M-1
    float    gates[8];               // routing weight per row
    uint8_t  k_slots[8];             // top-k rank index in 0..15 for deterministic partial reduction!
};

// Lossless sign-factored decode MoE for one layer (Pre-WHT FC1 / Post-WHT Down, same algebra as the
// prefill v7 path). gate_su/up_su (signs.in) and down_sv (signs.out) are, for every expert e and 128-block b,
// m_e[b] * s[k] with one layer-wide sign vector s, so WHT128(x * su) = m[b] * WHT128(x * s) and
// sum_e g_e * down_sv_e * WHT128(y_e) = s_out * WHT128(sum_e g_e * m_e[b] * y_e). gate_sv/up_sv/down_su are
// still read from the expert blob (full 24,576 B scales or the compact 3,328 B record, see MoeLayout).
// A null mask selects the baseline per-expert WHT path for that side (fail-closed sign verification).
struct MoeDecodeWht {
    const uint32_t* sign_in_mask  = nullptr;  // [112] signs.in bitmask, or nullptr (FC1 baseline)
    const uint32_t* sign_out_mask = nullptr;  // [112] signs.out bitmask, or nullptr (Down baseline)
    const __half*   mags          = nullptr;  // [896, MOE_DEC_MAG_STRIDE] signed per-block magnitudes
    float*          x_wht         = nullptr;  // [16, 3584] FP32 scratch: WHT128(x * signs.in) / sqrt(128)
};
// Per-expert magnitude record (halves): [0, 56) = half2 {gate_su, up_su} block b0 for kb = 0..27,
// [64, 92) = down_sv block b0 for ob = 0..27. 192 B/expert, 168 KiB/layer.
static constexpr uint32_t MOE_DEC_MAG_STRIDE = 96u;
static constexpr uint32_t MOE_DEC_MAG_DOWN   = 64u;

// Post-WHT is active only when both the mask and the magnitude table exist; every producer and
// consumer of pre-WHT Down partials must use this predicate so they always agree.
inline const uint32_t* moe_dec_postwht_mask(const MoeDecodeWht* w) {
    return (w != nullptr && w->mags != nullptr) ? w->sign_out_mask : nullptr;
}
inline bool moe_dec_prewht_on(const MoeDecodeWht* w) {
    return w != nullptr && w->mags != nullptr && w->x_wht != nullptr && w->sign_in_mask != nullptr;
}

// --turbo Foveated-EDV draft-row gate arithmetic, shared by the dispatch kernel and its host reference
// (bench/test_edv_moe). A non-finite or negative gate counts as 0 in every EDV sum and is written back as 0.
__host__ __device__ __forceinline__ float moe_edv_sanitize_gate(float g) {
    return (g >= 0.0f && g <= 3.40282346639e+38f) ? g : 0.0f;  // NaN, +-Inf and negatives -> 0
}
// Kept gate g (sanitized) of a draft row whose sanitized kept / original sums are kept_sum / orig_sum: rescaled
// as (g / kept_sum) * orig_sum, which cannot overflow (0 <= g <= kept_sum). A fully kept row (kept_sum ==
// orig_sum), an empty kept set or a non-finite sum leaves g unscaled.
__host__ __device__ __forceinline__ float moe_edv_renorm_gate(float g, float kept_sum, float orig_sum) {
    const bool ok = kept_sum > 0.0f && kept_sum <= 3.40282346639e+38f && orig_sum >= 0.0f &&
                    orig_sum <= 3.40282346639e+38f && kept_sum != orig_sum;
    return ok ? (g / kept_sum) * orig_sum : g;
}

// Build grouped expert dispatch table on GPU from router outputs (M <= 16).
// When moe_dec_prewht_on(wht), extra CTAs also write wht->x_wht = WHT128(x_latent * signs.in) for the
// launched rows (same kernel launch, no extra graph node).
// Opt-in --turbo Foveated-EDV (edv_path_prob != nullptr, edv_max_u > 0, d_state != nullptr, launch bound >= 2
// rows): when d_state is a tree-mode verify (flags bit1) with >= 2 active rows and edv_path_prob[0] == 1.0f,
// the dispatch caps unique experts at edv_max_u. With guarded drafts, full rows including row 0 are free to reuse.
// Row 0 and each draft row's largest-gate pick are always kept, the rest by expected draft value.
// The filter rewrites topk_ids / topk_gates in place: dropped draft-row
// picks become id 0xFFFFFFFF / gate 0 and kept draft-row gates are sanitized (moe_edv_sanitize_gate) and, with
// edv_renorm, renormalized (moe_edv_renorm_gate); without it they keep their sanitized router value (the dropped
// mass is simply lost). Row 0 stays bit-identical to full top-16. edv_max_u must stay below 2^31.
// Turbo dynamic K filters tree draft rows after EDV. Statistics count actual surviving picks and unique experts.
void launch_moe_group_dispatch(
    const uint32_t* topk_ids,        // [M, 16]
    const float* topk_gates,         // [M, 16]
    ActiveExpertGroup* groups,       // [max_groups]
    uint32_t* d_num_groups,          // [1]
    const KimiStepState* d_state,
    uint32_t explicit_m,
    cudaStream_t stream,
    const MoeDecodeWht* wht = nullptr,
    const __nv_bfloat16* x_latent = nullptr,   // [M, 3584], required when moe_dec_prewht_on(wht)
    const float* edv_path_prob = nullptr,      // opt-in --turbo Foveated-EDV: device [16] path_prob
    uint32_t edv_max_u = 0u,                   // ... unique-expert cap; 0 / nullptr = default dispatch
    bool edv_renorm = true                     // ... rescale kept draft-row gates to the original row sum
#if KIMI_TURBO_DECODE_DYNK
    , bool dynk = false
#if KIMI_TURBO_DECODE_DYNK_STATS
    , unsigned long long* dynk_counts = nullptr
#endif
#endif
    );

// Extract the MoeDecodeWht magnitude record of all 896 experts of one layer (block b0 of gate_su,
// up_su and down_sv). Meaningful only for the sides whose sign verification passed.
void launch_moe_decode_extract_mags(const uint8_t* moe_blobs, __half* mags, cudaStream_t stream,
                                    MoeLayout layout = MoeLayout::Full);

// Lossless wide-decode acceleration (compile time, default 1 since v1.5.2; make EXTRA_CXXFLAGS=-DKIMI_WIDE_DECODE_FAST=0).
// For 17..64-row decode/verify steps:
//   1. Fused single-launch wide dispatch + Pre-WHT (CTA 0 dispatches groups while CTAs 1..N run moe_dec_prewht_warp
//      in parallel) + factored Pre-WHT FC1 / Post-WHT Down / Post-WHT routed c_ms (matches narrow <= 16-row bits).
//   2. Single-pass multi-tile (ks=4) Z2B dense decode for small-N segments (sum_n <= 768) instead of 2-4x serial ks=8.
//   3. Batched mixed/wide steps (17..64 rows) use decode GEMV + wide factored MoE instead of prefill fallback.
// Changes wide-step MoE arithmetic to match narrow factored MoE, so it sets StartupDigest use_prefill_v7 bit 4,
// which the NVMe fingerprint keeps.
#ifndef KIMI_WIDE_DECODE_FAST
#define KIMI_WIDE_DECODE_FAST 1
#endif
#if !(KIMI_WIDE_DECODE_FAST == 0 || KIMI_WIDE_DECODE_FAST == 1)
#error "KIMI_WIDE_DECODE_FAST must be 0 or 1"
#endif

// Row-exact sharded DSA key order (compile time, default 0; make EXTRA_CXXFLAGS=-DKIMI_WIDE_DECODE_ROWEXACT=1).
// A step runs DSA when committed + rows > 2048, so the switch depends on the step's row count. A row whose
// candidates all fit the top-2048 list (committed + row + 1 <= 2048) then reads its keys in score order in a DSA
// step and in position order in a step without DSA. Within about 64 tokens below 2048 the same row thus gets other
// bits in a wide step than in narrow steps, and in narrow steps of different sizes. With the switch, the sharded
// decode passes (C=1 and batched) put such rows' merged lists in position order (src/dsa_allfit_order.cuh), the
// order of the no-DSA kernels. Other arithmetic only in that band: StartupDigest use_prefill_v7 bit 29, kept by the
// NVMe fingerprint (src/startup_digest.h).
#ifndef KIMI_WIDE_DECODE_ROWEXACT
#define KIMI_WIDE_DECODE_ROWEXACT 0
#endif
#if !(KIMI_WIDE_DECODE_ROWEXACT == 0 || KIMI_WIDE_DECODE_ROWEXACT == 1)
#error "KIMI_WIDE_DECODE_ROWEXACT must be 0 or 1"
#endif

// Wide verification (17..64 rows): one expert grouping for all rows, so an expert's
// weights stream once per 8 picking rows, not once per 16-row tile. Partials use global
// rows: [M, 16, 3584].
constexpr uint32_t KIMI_MOE_WIDE_ROWS       = KIMI_MAX_VERIFY_ROWS;
constexpr uint32_t KIMI_MOE_XWHT_ROWS       = KIMI_WIDE_DECODE_FAST ? KIMI_MOE_WIDE_ROWS : KIMI_MAX_DECODE_M;
constexpr uint32_t KIMI_MOE_WIDE_MAX_GROUPS = KIMI_MOE_WIDE_ROWS * KIMI_TOP_K;  // one per pick at most
constexpr uint32_t KIMI_SHARED_K2_SPLIT_K = 7u;
constexpr uint64_t KIMI_SHARED_K2_PART_FLOATS = KIMI_SHARED_K2_SPLIT_K * 2ull * 8u * 8u * 128u;
constexpr uint64_t KIMI_SHARED_WIDE_PART_FLOATS = (KIMI_MOE_WIDE_ROWS / 8u) * KIMI_SHARED_K2_PART_FLOATS;
constexpr uint64_t KIMI_SHARED_WIDE_BTAB_WORDS  = (KIMI_MOE_WIDE_ROWS / 8u) * 8ull * 512ull;
void launch_moe_group_dispatch_wide(
    const uint32_t* topk_ids,        // [M, 16]
    const float* topk_gates,         // [M, 16]
    ActiveExpertGroup* groups,       // [KIMI_MOE_WIDE_MAX_GROUPS]
    uint32_t* d_num_groups,          // [1]
    uint32_t m,                      // 1..KIMI_MOE_WIDE_ROWS
    cudaStream_t stream,
    const MoeDecodeWht* wht = nullptr,         // optional Pre-WHT metadata (fused into extra CTAs when KIMI_WIDE_DECODE_FAST=1)
    const __nv_bfloat16* x_latent = nullptr);  // [M, 3584] required when wht != nullptr

#if KIMI_WIDE_DECODE_FAST
// Separate Pre-WHT launch for 1..KIMI_MOE_WIDE_ROWS (matches narrow moe_dec_prewht_warp; exposed for A/B comparison).
void launch_moe_dec_prewht_rows(
    const __nv_bfloat16* x_latent,   // [M, 3584]
    const MoeDecodeWht* wht,
    uint32_t m,
    cudaStream_t stream);
#endif

#if KIMI_TURBO_DECODE_DYNK
void launch_moe_dynk_segments(uint32_t* ids, float* gates, const decode_dynk::Segment* segments,
                              const uint32_t* count, uint32_t grid, cudaStream_t stream);
#endif

// --turbo Foveated-EDV for batched steps (compile time, default 1, make EXTRA_CXXFLAGS=-DKIMI_TURBO_BATCH_EDV=0 turns
// it off; only with --turbo and KIMI_TURBO_EDV_MAX_U > 0). Each armed stream's rows go through the C=1 filter of the
// dispatch kernel on their own, the stream's root row as row 0 and its own unique-expert cap, so its picks come out
// bit for bit as a C=1 verify of the same rows leaves them; the root rows stay full top-16.
#ifndef KIMI_TURBO_BATCH_EDV
#define KIMI_TURBO_BATCH_EDV 1
#endif
#if !(KIMI_TURBO_BATCH_EDV == 0 || KIMI_TURBO_BATCH_EDV == 1)
#error "KIMI_TURBO_BATCH_EDV must be 0 or 1"
#endif
#if KIMI_TURBO_BATCH_EDV
constexpr uint32_t KIMI_MOE_EDV_MAX_SEGS = KIMI_MOE_WIDE_ROWS / 2u;  // armed streams have >= 2 rows
// Per-step device table of the armed streams (uploaded with the step, read by every MoE layer of it).
struct MoeEdvSegments {
#if KIMI_TURBO_EDV_SPECIAL_GUARD
    uint16_t exact_rows[KIMI_MOE_EDV_MAX_SEGS];       // segment-relative bits
#endif
    uint32_t n_seg;                                   // armed streams, <= KIMI_MOE_EDV_MAX_SEGS
    uint32_t row_start[KIMI_MOE_EDV_MAX_SEGS];        // the stream's root row
    uint32_t row_count[KIMI_MOE_EDV_MAX_SEGS];        // its rows, 2..KIMI_MAX_DECODE_M
    // Per batch row: 1.0f at an armed root, the tree's path_prob at its draft rows, 0 elsewhere. The tail keeps the
    // filter's 16-entry read of the last stream in bounds.
    float    path_prob[KIMI_MOE_WIDE_ROWS + KIMI_MAX_DECODE_M];
};

// Rewrites the armed streams' picks in topk_ids / topk_gates ([rows, 16] over the step's rows) in place, exactly as
// launch_moe_group_dispatch's EDV filter does for a C=1 verify; launch it before the (default) dispatch of the same
// rows. max_segs (<= KIMI_MOE_EDV_MAX_SEGS) bounds the grid, one CTA per armed stream; CTAs past segs->n_seg exit.
void launch_moe_edv_filter_segments(
    uint32_t* topk_ids, float* topk_gates, const MoeEdvSegments* segs, uint32_t max_segs, uint32_t edv_max_u,
    bool edv_renorm, bool pdl, cudaStream_t stream);
#endif

// Single-CTA Fused TP6 k1p5 FC1 (gate + up + situ_join + wht128 -> compact down_btab)
// Weight blob per expert: [gate_k1p5(344064B) | up_k1p5(344064B) | down_k1p5(344064B) | f16_scales(24576B)],
// or the CompactExpertScales layout (kimi_moe_compact_scales.h) when layout == MoeLayout::Compact. Both layouts
// give bit-identical results on every path; the blob layout of each layer comes from LoadedLayer::moe_layout.
void launch_moe_tp6_k1p5_fc1_fused(
    const __nv_bfloat16* x_latent,   // [M, 3584]
    const uint8_t* moe_blobs,        // [896 * KIMI_EXPERT_STRIDE_BYTES] contiguous
    const ActiveExpertGroup* groups,
    const uint32_t* d_num_groups,
    uint32_t max_groups,
    uint32_t* down_btab,             // [max_groups, 4, 512] compact f16 B-fragments
    cudaStream_t stream,
    const MoeDecodeWht* wht = nullptr,   // Pre-WHT when moe_dec_prewht_on(wht) (x_wht from dispatch)
    MoeLayout layout = MoeLayout::Full,
    float* moe_partials = nullptr,   // KIMI_MOE_DOWN_Q1417 builds: the partials slab the following Down launch
    uint32_t partial_rows = 0u);     // accumulates into; rows [0, partial_rows) are cleared (ignored otherwise)

#if KIMI_C1_SHORT_UNFUSED_CHECK
constexpr uint32_t kShortRefScaleOffset = 12u * KIMI_ROUTED_HIDDEN;
constexpr uint32_t kShortRefBytes = kShortRefScaleOffset + kShortRefScaleOffset / 32u;
void launch_compare_short_routed(const uint8_t* ref, const uint8_t* quant, const uint8_t* scales,
                                 const KimiStepState* state, uint32_t rows, unsigned long long* counts,
                                 cudaStream_t stream);
#endif

#if KIMI_C1_SHORT_UNFUSED
void launch_short_routed_fold(const float* partials, const uint32_t* ids, float* out, const KimiStepState* state,
                              uint32_t rows, uint32_t max_groups, const uint32_t* signs, cudaStream_t stream);
#endif

// QUAD-ob (4 output blocks = 512 cols/CTA) TP6 k1p5 Down with L2::evict_first
// When moe_partials != nullptr ([M, 16, 3584] L2-resident), writes non-atomic float4 partials
// and reduces k=0..15 in exact fixed order (100% deterministic, zero atomicAdd, zero memset!).
// With moe_partials and moe_dec_postwht_mask(wht) != nullptr the partials are PRE-WHT
// (g * m_e[ob] * y); the reduce (or, with skip_reduce, the consumer of moe_partials) must apply
// signs.out * WHT128 per 128-column block after the k-sum.
// KIMI_MOE_DOWN_Q1417 builds: moe_partials instead holds per-row Q14.17 accumulators (kimi_ptx.cuh), which the
// FC1 launch before this one must have cleared (its moe_partials / partial_rows arguments); the reduce and every
// consumer read them with moe_dec_q1417_fold.
void launch_moe_tp6_k1p5_down_quadob(
    const uint32_t* down_btab,       // [max_groups, 4, 512]
    const uint8_t* moe_blobs,        // [896 * KIMI_EXPERT_STRIDE_BYTES] contiguous
    const ActiveExpertGroup* groups,
    const uint32_t* d_num_groups,
    uint32_t max_groups,
    float* out_accum,                // [M, 3584] FP32
    cudaStream_t stream,
    float* moe_partials = nullptr,   // optional [16, 16, 3584] FP32 deterministic partials
    const KimiStepState* d_state = nullptr,
    uint32_t explicit_m = 0u,
    const uint32_t* topk_ids = nullptr,
    bool skip_reduce = false,
    const MoeDecodeWht* wht = nullptr,
    MoeLayout layout = MoeLayout::Full);

#if KIMI_MOE_DOWN_Q1417
// KIMI_MOE_DOWN_Q1417 builds, tests only: the default build's Down + top-16 reduce (FP32 partials in each pick's
// slot, k-ordered FP32 fold), as the reference the Q14.17 form is compared with.
void launch_moe_tp6_k1p5_down_quadob_f32ref(
    const uint32_t* down_btab, const uint8_t* moe_blobs, const ActiveExpertGroup* groups,
    const uint32_t* d_num_groups, uint32_t max_groups, float* out_accum, cudaStream_t stream, float* moe_partials,
    const KimiStepState* d_state, uint32_t explicit_m, const uint32_t* topk_ids, const MoeDecodeWht* wht,
    MoeLayout layout, bool skip_reduce);
#endif
// The default build's top-16 FP32 fold of the Down partials (the reduce launch_moe_tp6_k1p5_down_quadob runs unless
// skip_reduce), for callers that fold the partials themselves.
void launch_moe_reduce_topk16_f32(const float* partials, const uint32_t* ids, float* accum,
                                 const KimiStepState* state, uint32_t rows, const uint32_t* mask,
                                 uint32_t max_groups, cudaStream_t stream);

// Partition deterministic Down groups by their earliest output row, then reduce each ready row range.
#ifndef KIMI_MOE_DOWN_PIPELINED
#define KIMI_MOE_DOWN_PIPELINED 0
#endif
#ifndef KIMI_MOE_DOWN_PIPELINED_CHECK
#define KIMI_MOE_DOWN_PIPELINED_CHECK 0
#endif
static_assert(!KIMI_MOE_DOWN_PIPELINED_CHECK || KIMI_MOE_DOWN_PIPELINED, "pipeline check requires pipeline");
// With KIMI_MOE_DOWN_PIPELINED the short single-sequence path runs inside the pipeline (its unfused form), where the
// short-path check has no fused reference to compare with; KIMI_MOE_DOWN_PIPELINED_CHECK checks that combination.
static_assert(!(KIMI_C1_SHORT_UNFUSED_CHECK && KIMI_MOE_DOWN_PIPELINED),
              "KIMI_C1_SHORT_UNFUSED_CHECK does not cover KIMI_MOE_DOWN_PIPELINED builds: use KIMI_MOE_DOWN_PIPELINED_CHECK");

#if KIMI_MOE_DOWN_PIPELINED
struct DownPiece {
    uint32_t slots[1u + KIMI_MOE_WIDE_MAX_GROUPS];  // count, followed by original FC1 group indices
    KimiStepState state;                            // only active_rows is consumed
};
struct DownInputs {
    const uint32_t* btab;
    const uint8_t* blobs;
    const ActiveExpertGroup* groups;
    const uint32_t* ng;
    uint32_t max_groups;
    float* partials;
    const uint32_t* ids;
    const MoeDecodeWht* wht;
    MoeLayout layout;
};
void launch_down_partition(const DownInputs&, DownPiece*, const KimiStepState*, uint32_t rows, cudaStream_t);
void launch_down_piece(const DownInputs&, const DownPiece*, cudaStream_t);
void launch_down_half_fold(const DownInputs&, uint32_t half, float*, const KimiStepState*, cudaStream_t);
void launch_down_piece_fold(const DownInputs&, const DownPiece*, uint32_t off, uint32_t rows, float*, cudaStream_t);
#endif

// Fast trellis_k2 (K2=4) Shared MLP (FFN_TP6 = 1024, HIDDEN = 7168, supports M=1..16!)
void launch_shared_k2_mlp(
    const __nv_bfloat16* x_ffn,      // [M, 7168]
    const uint8_t* gate_k2,          // [8 * 56 * 64 * 64B] = 1,835,008 B
    const uint8_t* up_k2,            // 1,835,008 B
    const uint8_t* down_k2,          // 1,835,008 B
    const __half* scales_f16,        // gate_su[7168], gate_sv[1024], up_su[7168], up_sv[1024], down_su[1024], down_sv[7168]
    uint32_t* btab_scratch,          // [8 * 512]
    float* out_hidden,               // [M, 7168] FP32
    const KimiStepState* d_state,
    uint32_t explicit_m,
    cudaStream_t stream,
    float* partial_scratch = nullptr);  // KIMI_SHARED_K2_PART_FLOATS (448 KiB); required for M > 8.
                                       // With nullptr, out_hidden also serves as the scratch buffer.

// Shared expert contribution for TP5 [rows, 7168], before the FP32 rank reduction.
// weights is the packed shared_k2 tensor and workspace holds the B tables and split-K partials.
size_t tp5_shared_k2_workspace_bytes(uint32_t rank);
cudaError_t launch_tp5_shared_k2_mlp(const __nv_bfloat16* input, const uint8_t* weights, size_t weight_bytes,
                                    uint32_t rank, uint32_t rows, void* workspace, size_t workspace_bytes,
                                    float* output, cudaStream_t stream);

// Shared MLP for 1..KIMI_MOE_WIDE_ROWS explicit rows that streams each shared weight once
// for all rows. Bit-identical per row to launch_shared_k2_mlp. Returns false on bad args
// or a launch error.
bool launch_shared_k2_mlp_wide(
    const __nv_bfloat16* x_ffn,      // [rows, 7168]
    const uint8_t* gate_k2, const uint8_t* up_k2, const uint8_t* down_k2,
    const __half* scales_f16,
    uint32_t* btab_scratch,          // [KIMI_SHARED_WIDE_BTAB_WORDS]
    float* partial_scratch,          // [KIMI_SHARED_WIDE_PART_FLOATS]
    float* out_hidden,               // [rows, 7168] FP32
    uint32_t rows,
    cudaStream_t stream);

// Prefill TP6 k1p5 MoE (bm = 64 WITH PF_WT_DB = true!). Bench-only; full expert layout only.
void launch_moe_tp6_k1p5_prefill(
    const uint32_t* xpre_btab,       // [num_tiles, 28, 8 * 512] pre-WHT'd f16 B-frags (bm=64)
    const uint32_t* tile_expert_id,  // [num_tiles]
    const uint32_t* tile_active_ti,  // [num_tiles] (1..8 active 8-row sub-tiles)
    const uint8_t* moe_blobs,        // [896 * KIMI_EXPERT_STRIDE_BYTES]
    uint32_t num_tiles,
    uint32_t* down_pre_btab,         // [num_tiles, 4, 8 * 512]
    float* out_tile_buf,             // [num_tiles, 64, 3584]
    cudaStream_t stream);

}  // namespace kimi

// Exact sharded FP64 Philox4x32-10 Gumbel-Max argmax (inlined from lmhead_cert)
typedef enum KimiLmHeadCertStatus {
    KIMI_LMHEAD_CERT_OK              = 0,
    KIMI_LMHEAD_CERT_ERR_INVALID_ARG = -1,
    KIMI_LMHEAD_CERT_ERR_CUDA        = -2,
    KIMI_LMHEAD_CERT_ERR_OOM         = -3,
    KIMI_LMHEAD_CERT_ERR_UNSUPPORTED = -4
} KimiLmHeadCertStatus;

typedef struct KimiLmHeadArgmaxPairF64 {
    double   score;
    uint32_t global_id;
    uint32_t _pad;
} KimiLmHeadArgmaxPairF64;

static_assert(sizeof(KimiLmHeadArgmaxPairF64) == 16u, "KimiLmHeadArgmaxPairF64 must be 16 bytes");

extern "C" KimiLmHeadCertStatus kimi_lmhead_sharded_gumbel_argmax_f64(
    const uint16_t*          d_bf16_logits,
    uint32_t                 M,
    uint32_t                 N_local,
    uint32_t                 vocab_offset,
    float                    temperature,
    uint64_t                 seed,
    const uint64_t*          d_abs_pos,
    KimiLmHeadArgmaxPairF64* d_out_pairs,
    cudaStream_t             stream);
