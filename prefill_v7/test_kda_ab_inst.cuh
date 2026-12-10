#pragma once
// prefill_v7/test_kda_ab_inst.cuh — Side-by-side declaration of baseline (0) and opt (1) KDA prefill builds.
// Intentionally does NOT include kda_wy_v7.cuh so test_kda_ab_inst.cu can include kda_wy_v7.cu
// cleanly under #define kimi_v7 KIMI_KDA_AB_NS without #pragma once skipping kda_wy_v7.cuh.
#include "../include/kimi_fast.h"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

static constexpr uint32_t KDA_AB_CHUNK   = 64u;
static constexpr uint32_t KDA_AB_MAX_SUB = 384u;

struct KdaAbScratch {
    float* q_prep    = nullptr;
    float* k_prep    = nullptr;
    float* v_prep    = nullptr;
    float* g_log     = nullptr;
    float* rate_prep = nullptr;
    float* w_buf     = nullptr;
    float* u_buf     = nullptr;
    float* p_buf     = nullptr;
    float* k_dec     = nullptr;
    float* q_dec     = nullptr;
    float* exp_g63   = nullptr;
    float* y_tmp     = nullptr;
};

struct KdaPrefillAbOps {
    const char* label;
    bool (*alloc_sc)(KdaAbScratch& sc);
    void (*free_sc)(KdaAbScratch& sc);
    bool (*report_and_init)();
    bool (*run_prep_and_intra)(
        const __nv_bfloat16* q_raw, const __nv_bfloat16* k_raw, const __nv_bfloat16* v_raw,
        const __nv_bfloat16* fb_raw, const __nv_bfloat16* b_raw,
        const __nv_bfloat16* conv_q, const __nv_bfloat16* conv_k, const __nv_bfloat16* conv_v,
        const float* dt_bias, const float* a_log,
        const __nv_bfloat16* hist_q, const __nv_bfloat16* hist_k, const __nv_bfloat16* hist_v,
        KdaAbScratch& sc, uint32_t M_sub, bool do_prep, cudaStream_t st);
    bool (*run_prefill_e2e)(
        const __nv_bfloat16* q_raw, const __nv_bfloat16* k_raw,
        const __nv_bfloat16* v_raw, const __nv_bfloat16* g_raw,
        const __nv_bfloat16* fb_raw, const __nv_bfloat16* b_raw,
        const __nv_bfloat16* conv_q, const __nv_bfloat16* conv_k, const __nv_bfloat16* conv_v,
        const float* dt_bias, const float* a_log, const __nv_bfloat16* o_norm,
        __nv_bfloat16* hist_q, __nv_bfloat16* hist_k, __nv_bfloat16* hist_v,
        float* kda_state, __nv_bfloat16* out_bf16, uint8_t* out_fp8, uint8_t* out_sc,
        uint32_t M, KdaAbScratch& sc, cudaStream_t st);
};

const KdaPrefillAbOps& kda_prefill_ab_off();
const KdaPrefillAbOps& kda_prefill_ab_opt();
