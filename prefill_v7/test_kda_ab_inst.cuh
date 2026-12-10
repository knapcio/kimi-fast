#pragma once
// prefill_v7/test_kda_ab_inst.cuh — Side-by-side declaration of baseline (0) and opt (1) KDA prefill builds.
#include "kda_wy_v7.cuh"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

struct KdaPrefillAbOps {
    const char* label;
    bool (*alloc_sc)(kimi_v7::KdaWyScratch& sc);
    void (*free_sc)(kimi_v7::KdaWyScratch& sc);
    bool (*report_and_init)();
    bool (*run_prep_and_intra)(
        const __nv_bfloat16* q_raw, const __nv_bfloat16* k_raw, const __nv_bfloat16* v_raw,
        const __nv_bfloat16* fb_raw, const __nv_bfloat16* b_raw,
        const __nv_bfloat16* conv_q, const __nv_bfloat16* conv_k, const __nv_bfloat16* conv_v,
        const float* dt_bias, const float* a_log,
        const __nv_bfloat16* hist_q, const __nv_bfloat16* hist_k, const __nv_bfloat16* hist_v,
        kimi_v7::KdaWyScratch& sc, uint32_t M_sub, bool do_prep, cudaStream_t st);
    bool (*run_prefill_e2e)(
        const __nv_bfloat16* q_raw, const __nv_bfloat16* k_raw,
        const __nv_bfloat16* v_raw, const __nv_bfloat16* g_raw,
        const __nv_bfloat16* fb_raw, const __nv_bfloat16* b_raw,
        const __nv_bfloat16* conv_q, const __nv_bfloat16* conv_k, const __nv_bfloat16* conv_v,
        const float* dt_bias, const float* a_log, const __nv_bfloat16* o_norm,
        __nv_bfloat16* hist_q, __nv_bfloat16* hist_k, __nv_bfloat16* hist_v,
        float* kda_state, __nv_bfloat16* out_bf16, uint8_t* out_fp8, uint8_t* out_sc,
        uint32_t M, kimi_v7::KdaWyScratch& sc, cudaStream_t st);
};

const KdaPrefillAbOps& kda_prefill_ab_off();
const KdaPrefillAbOps& kda_prefill_ab_opt();
