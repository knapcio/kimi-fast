// dspark_online_ttt.cuh — Internal Blackwell sm_121a CUDA kernel declarations for Booster 2
#pragma once

#include "kimi_spec_boost_v7.h"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace kimi::spec_boost {

// 64-byte POD passed directly by value in CUDA constant param space (zero H2D DMA copy-engine contention!)
struct TokBatch16 {
    uint32_t tok[SPEC_BOOST_TTT_MAX_BATCH];
};

// Device-resident online bigram table slot (power-of-2 open-addressed hash table, 4096 slots = 64 KiB L2!)
struct BigramSlot {
    uint64_t key;    // (uint64_t(prev_tok) << 32) | uint64_t(next_tok); 0xFFFFFFFFFFFFFFFF = empty
    float    score;  // Exponentially decayed transition count
    uint32_t stamp;  // Last step updated (for lazy exponential decay!)
};

// Per-row deterministic CE / hit metrics written by k_ttt_ce_and_grad_dm (zero float atomics!)
struct TttRowMetric {
    float    loss_base;
    float    loss_ttt;
    uint32_t valid;
    uint32_t hit_base;
    uint32_t hit_ttt;
};

// Device-resident deterministic rollback/EMA state (100% GPU-side -> bit-identical across TP6!)
struct TttDeviceRollbackState {
    float    ema_loss_base;
    float    ema_loss_ttt;
    uint32_t bad_streak;
    uint32_t rollbacks;
    uint32_t has_loss_ema;
};

static constexpr uint32_t SPEC_BOOST_TTT_NORM_A_BLOCKS = (DSPARK_HIDDEN + 255u) / 256u;
static constexpr uint32_t SPEC_BOOST_TTT_MAX_NORM_PARTIALS =
    1u + SPEC_BOOST_TTT_RANK * SPEC_BOOST_TTT_NORM_A_BLOCKS;

// Device-resident telemetry block updated deterministically by TTT reduce kernel
struct TttDeviceMetrics {
    float    loss_base_sum;
    float    loss_ttt_sum;
    float    grad_norm_sq;
    uint32_t valid_rows;
    uint32_t top1_base_hits;
    uint32_t top1_ttt_hits;
    uint32_t rollback_flag;  // Set to 1 if topic-shift decay triggered on GPU
    uint32_t step_count;
    float    ema_loss_base;
    float    ema_loss_ttt;
    uint32_t rollbacks;
};

// 1. Pre-LM-Head Rank-16 Hidden Residual:
//    h_out[m] = h_in[m] + lora_scale * B_h * (A * h_in[m])   (7168 -> 16 -> 7168 BF16)
void launch_ttt_apply_hidden(
    const __nv_bfloat16* h_in,     // [M, 7168]
    const float*         A,        // [16, 7168]
    const float*         B_h,      // [7168, 16]
    float*               r_buf,    // [M, 16] scratch
    __nv_bfloat16*       h_out,    // [M, 7168]
    float                lora_scale,
    uint32_t             M,
    uint32_t             rank,
    cudaStream_t         stream);

// 2. Shortlist Logit Residual + Online Bigram Bias (100% L2-resident, <15 us on GB10!):
//    r[m] = A * h_norm[m]                                     ([M, 16])
//    d_m[m] = lora_scale * (B_m * r[m])                       ([M, 512])
//    short_vals[m, k] += <d_m[m], markov_w2[short_ids[m, k]]> + bigram_bias(prev[m] -> id_k)
void launch_ttt_apply_shortlist(
    const __nv_bfloat16* h_norm,       // [M, 7168]
    const __nv_bfloat16* markov_w2,    // [full_vocab, 512]
    const float*         A,            // [16, 7168]
    const float*         B_m,          // [512, 16]
    float*               r_buf,        // [M, 16] scratch
    float*               dm_buf,       // [M, 512] scratch
    const uint32_t*      short_ids,    // [M, 256]
    float*               short_vals,   // [M, 256] (in-place!)
    TokBatch16           prev_toks,    // [M] passed by value (zero H2D DMA!)
    uint32_t             has_prev_toks,
    const BigramSlot*    bigram_tbl,   // [4096] optional
    uint32_t             bigram_step,
    float                bigram_decay,
    float                bigram_scale,
    float                lora_scale,
    uint32_t             M,
    uint32_t             rank,
    uint32_t             full_vocab,
    cudaStream_t         stream);

// 3. Async Side-Stream Clipped AdamW Update for (A [16, 7168], B_m [512, 16], optional B_h [7168, 16]):
//    100% deterministic across TP6 ranks: ZERO float atomicAdd, GPU-side rollback check & scaling.
void launch_ttt_adamw_update(
    const __nv_bfloat16*    h_verified,       // [N, 7168]
    const __nv_bfloat16*    markov_w2,        // [full_vocab, 512]
    const uint32_t*         short_ids,        // [N, 256]
    const float*            short_vals_base,  // [N, 256]
    TokBatch16              target_tokens,    // [N] passed by value (zero H2D DMA!)
    float*                  A,                // [16, 7168]
    float*                  A_m1,             // [16, 7168]
    float*                  A_m2,             // [16, 7168]
    float*                  B_m,              // [512, 16]
    float*                  B_m_m1,           // [512, 16]
    float*                  B_m_m2,           // [512, 16]
    float*                  B_h,              // [7168, 16] (optional, nullptr if disabled)
    float*                  B_h_m1,           // [7168, 16] (optional)
    float*                  B_h_m2,           // [7168, 16] (optional)
    float*                  r_buf,            // [N, 16] scratch
    float*                  dm_buf,           // [N, 512] scratch
    float*                  g_dm_buf,         // [N, 512] scratch
    float*                  g_r_buf,          // [N, 16] scratch
    float*                  g_A_buf,          // [16, 7168] scratch
    float*                  g_Bm_buf,         // [512, 16] scratch
    TttRowMetric*           row_metrics,      // [SPEC_BOOST_TTT_MAX_BATCH] deterministic per-row scratch
    float*                  norm_partials,    // [SPEC_BOOST_TTT_MAX_NORM_PARTIALS] deterministic norm scratch
    TttDeviceRollbackState* rb_state,         // [1] persistent GPU rollback/EMA state
    TttDeviceMetrics*       d_metrics,        // [1] output telemetry
    float                   lr,
    float                   weight_decay,
    float                   grad_clip,
    float                   beta1,
    float                   beta2,
    float                   eps,
    float                   lora_scale,
    float                   rollback_margin,
    float                   rollback_decay,
    uint32_t                rollback_patience,
    uint32_t                N,
    uint32_t                rank,
    uint32_t                full_vocab,
    uint32_t                step_num,
    cudaStream_t            stream);

// 4. Scale B_m (and optional B_h) in-place on topic-shift rollback.
void launch_ttt_scale_adapters(
    float*       B_m,
    float*       B_h,
    float        decay,
    uint32_t     rank,
    cudaStream_t stream);

// 5. Update device-resident online bigram hash table on side stream (zero H2D DMA!).
void launch_ttt_bigram_update(
    BigramSlot*     bigram_tbl,
    TokBatch16      prev_toks,
    TokBatch16      target_toks,
    uint32_t        N,
    uint32_t        step_num,
    float           bigram_decay,
    cudaStream_t    stream);

// Internal read-only device state view for bit-exact TP6 determinism unit tests.
struct TttDebugStateView {
    const float*      d_A;
    const float*      d_A_m1;
    const float*      d_A_m2;
    const float*      d_Bm;
    const float*      d_Bm_m1;
    const float*      d_Bm_m2;
    const float*      d_Bh;
    const float*      d_Bh_m1;
    const float*      d_Bh_m2;
    const BigramSlot* d_bigram;
    uint32_t          rank;
};

bool debug_get_ttt_state_view(const DSparkOnlineTttCtx* ctx, TttDebugStateView* out);

}  // namespace kimi::spec_boost
