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

// Device-resident telemetry block updated by TTT loss kernel (read asynchronously by host)
struct TttDeviceMetrics {
    float    loss_base_sum;
    float    loss_ttt_sum;
    float    grad_norm_sq;
    uint32_t valid_rows;
    uint32_t top1_base_hits;
    uint32_t top1_ttt_hits;
    uint32_t rollback_flag;  // Set to 1 if topic-shift decay triggered
    uint32_t step_count;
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
//    Computes exact CE gradient over 256-token shortlist, updates A, B_m, optional B_h,
//    and writes per-step base vs TTT loss & top-1 hit telemetry to d_metrics.
void launch_ttt_adamw_update(
    const __nv_bfloat16* h_verified,       // [N, 7168]
    const __nv_bfloat16* markov_w2,        // [full_vocab, 512]
    const uint32_t*      short_ids,        // [N, 256]
    const float*         short_vals_base,  // [N, 256]
    TokBatch16           target_tokens,    // [N] passed by value (zero H2D DMA!)
    float*               A,                // [16, 7168]
    float*               A_m1,             // [16, 7168]
    float*               A_m2,             // [16, 7168]
    float*               B_m,              // [512, 16]
    float*               B_m_m1,           // [512, 16]
    float*               B_m_m2,           // [512, 16]
    float*               B_h,              // [7168, 16] (optional, nullptr if disabled)
    float*               B_h_m1,           // [7168, 16] (optional)
    float*               B_h_m2,           // [7168, 16] (optional)
    float*               r_buf,            // [N, 16] scratch
    float*               dm_buf,           // [N, 512] scratch
    float*               g_dm_buf,         // [N, 512] scratch
    float*               g_r_buf,          // [N, 16] scratch
    float*               g_A_buf,          // [16, 7168] scratch
    float*               g_Bm_buf,         // [512, 16] scratch
    TttDeviceMetrics*    d_metrics,        // [1] output telemetry
    float                lr,
    float                weight_decay,
    float                grad_clip,
    float                beta1,
    float                beta2,
    float                eps,
    float                lora_scale,
    uint32_t             N,
    uint32_t             rank,
    uint32_t             full_vocab,
    uint32_t             step_num,
    cudaStream_t         stream);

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

}  // namespace kimi::spec_boost
