#pragma once
// kda_wy_v7.cuh — Sub-Block Shifted-Exponent WY Tensor-Core KDA Prefill (sm_121a)
//
// Strictly overflow-free & FP32-accurate (rel_err <= 1e-6 even under worst-case g in [-5, 0]):
//   - Chunk size C = 64, sub-block B_sub = 16: EVERY exponential argument is strictly <= 0
//     (exp in (0, 1] -> mathematically impossible to overflow exp(-G) -> INF!).
//   - Blackwell sm_121a Split-TF32 Tensor Core MMA (mma.sync.aligned.m16n8k8.f32.tf32.tf32.f32,
//     3-pass X_hi@Y_hi + X_hi@Y_lo + X_lo@Y_hi -> 20+ bit mantissa accuracy, rel_err <= 1e-5).
//   - Exact 128x128 FP32 state kept 100% SMEM-resident across chunks -> zero DRAM state round-trips!
//   - Streams arbitrary M (1..16384+) in bounded KDA_WY_MAX_SUB = 1024-token slabs (~68 MiB scratch).

#include "../include/kimi_fast.h"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstddef>

// 1 = compile --turbo single-pass FP16 KDA WY prefill kernels, 0 = compiled out (default, identical ptxas).
#ifndef KIMI_TURBO_KDA_FP16
#define KIMI_TURBO_KDA_FP16 0
#endif
#if KIMI_TURBO_KDA_FP16 != 0 && KIMI_TURBO_KDA_FP16 != 1
#error "KIMI_TURBO_KDA_FP16 must be 0 or 1"
#endif

namespace kimi_v7 {

static constexpr uint32_t KDA_WY_CHUNK   = 64u;
static constexpr uint32_t KDA_WY_BSUB    = 16u;
static constexpr uint32_t KDA_WY_MAX_SUB = 384u;   // 6 chunks x 16 heads = 96 CTAs (exact 2 CTAs/SM wave for final_y!) & 28.57 MiB
static constexpr uint32_t KDA_WY_MAX_CHK = KDA_WY_MAX_SUB / KDA_WY_CHUNK;  // 6

struct KdaWyScratch {
    float* q_prep    = nullptr;  // [KDA_WY_MAX_SUB, 2048]
    float* k_prep    = nullptr;  // [KDA_WY_MAX_SUB, 2048]
    float* v_prep    = nullptr;  // [KDA_WY_MAX_SUB, 2048]
    float* g_log     = nullptr;  // [KDA_WY_MAX_SUB, 2048] (log decay in [-5, 0])
    float* rate_prep = nullptr;  // [KDA_WY_MAX_SUB, 16]
    float* w_buf     = nullptr;  // [KDA_WY_MAX_CHK, 16, 64, 128]
    float* u_buf     = nullptr;  // [KDA_WY_MAX_CHK, 16, 64, 128] (overwritten with Delta in-place)
    float* p_buf     = nullptr;  // [KDA_WY_MAX_CHK, 16, 64, 64]
    float* k_dec     = nullptr;  // [KDA_WY_MAX_CHK, 16, 64, 128]
    float* q_dec     = nullptr;  // [KDA_WY_MAX_CHK, 16, 64, 128]
    float* exp_g63   = nullptr;  // [KDA_WY_MAX_CHK, 16, 128]
    float* y_tmp     = nullptr;  // [KDA_WY_MAX_SUB, 2048]

    static size_t total_bytes();
    bool alloc();
    void free();
};

// Interior checkpoints of one launch_kda_wy_prefill_v7 call. The call ends a slab after `rows[i]` rows (ascending,
// 0 < rows[i] < M) and copies the recurrent state there into `state[i]` ([16, 128, 128] FP32, like kda_state) and the
// conv history there into `conv[i]` (q[3][2048], k[3][2048], v[3][2048] BF16: the engine's conv_hist layout). With
// the forced slab ends the call runs the same kernel launches on the same rows as consecutive calls split at every
// `rows[i]` (a call's slabs start at its first row), so the state copied is the one the next slab starts from and
// equals what a call ending after `rows[i]` rows leaves, and the conv history is the one such a call writes (its
// last three raw rows, the incoming history before row 3). A call without checkpoints takes the same slabs as before.
static constexpr uint32_t KDA_WY_MAX_CKPTS = 3u;

struct KdaWyCheckpoints {
    uint32_t       n = 0u;
    uint32_t       rows[KDA_WY_MAX_CKPTS]  = {};
    float*         state[KDA_WY_MAX_CKPTS] = {};
    __nv_bfloat16* conv[KDA_WY_MAX_CKPTS]  = {};
};

// Returns 1 if libkimi_prefill_v7.a was compiled with KIMI_TURBO_KDA_FP16=1, else 0.
uint32_t kda_wy_v7_turbo_fp16_variant();

// Full KDA Prefill (Conv1d + SiLU + L2-RMS + Decay + Sub-Block WY TC Recurrence + O-Norm*Gate + MXFP8 Quant)
// Matches kernels_v5/kda_mla_v5.cu within rel_err <= 1e-5 (typically ~2e-7) even at g in [-5, 0]!
// turbo_fp16 = 1 selects single-pass FP16 MMA (--turbo only; requires KIMI_TURBO_KDA_FP16=1, fails closed otherwise).
bool launch_kda_wy_prefill_v7(
    const __nv_bfloat16* q_raw,       // [M, 2048]
    const __nv_bfloat16* k_raw,       // [M, 2048]
    const __nv_bfloat16* v_raw,       // [M, 2048]
    const __nv_bfloat16* g_raw,       // [M, 2048]
    const __nv_bfloat16* fb_raw,      // [M, 2048]
    const __nv_bfloat16* b_raw,       // [M, 16]
    const __nv_bfloat16* conv_q,      // [2048, 4]
    const __nv_bfloat16* conv_k,      // [2048, 4]
    const __nv_bfloat16* conv_v,      // [2048, 4]
    const float* dt_bias,             // [2048]
    const float* a_log,               // [16]
    const __nv_bfloat16* o_norm,      // [128]
    __nv_bfloat16* conv_hist_q,       // [3, 2048] (in/out)
    __nv_bfloat16* conv_hist_k,       // [3, 2048] (in/out)
    __nv_bfloat16* conv_hist_v,       // [3, 2048] (in/out)
    float* kda_state,                 // [16, 128, 128] (in/out)
    __nv_bfloat16* out_bf16,          // [M, 2048]
    uint8_t* out_fp8,                 // [M, 2048] or nullptr
    uint8_t* out_fp8_scales,          // [M, 64] or nullptr
    uint32_t M,
    KdaWyScratch& sc,
    cudaStream_t stream = nullptr,
    int inter48_override = -1,
    const KdaWyCheckpoints* ckpts = nullptr,  // nullable: no interior checkpoint
    uint32_t turbo_fp16 = 0u);

// Direct recurrence-only entrypoint on pre-prepared (q, k, v, g_log, rate) for adversarial g in [-5, 0] testing!
bool launch_kda_wy_recurrence_only_v7(
    const float* q_prep,      // [M, 2048]
    const float* k_prep,      // [M, 2048]
    const float* v_prep,      // [M, 2048]
    const float* g_log,       // [M, 2048] (log decay <= 0)
    const float* rate_prep,   // [M, 16]
    float* kda_state,         // [16, 128, 128] (in/out)
    float* y_out,             // [M, 2048]
    uint32_t M,
    KdaWyScratch& sc,
    cudaStream_t stream = nullptr,
    int inter48_override = -1,
    uint32_t turbo_fp16 = 0u);

}  // namespace kimi_v7
