// prefill_v7/test_kda_ab_inst.cu — Compiled twice (-DKIMI_PREFILL_KDA_SMEM_OPT=0 and =1) so one
// A/B binary links both production launch_kda_wy_prefill_v7 paths side by side.
#include "test_kda_ab_inst.cuh"
#include <cstdio>

#ifndef KIMI_KDA_AB_NS
#error "KIMI_KDA_AB_NS must name the namespace of this copy"
#endif

// Re-route kda_wy_v7.cu's definitions into KIMI_KDA_AB_NS while preserving kimi_v7::KdaWyScratch layout.
#define kimi_v7 KIMI_KDA_AB_NS
#include "kda_wy_v7.cu"
#undef kimi_v7

namespace KIMI_KDA_AB_NS {
namespace {

static_assert(sizeof(KdaWyScratch) == sizeof(::kimi_v7::KdaWyScratch), "KdaWyScratch layout match");

KdaWyScratch& as_local(::kimi_v7::KdaWyScratch& sc) {
    return *reinterpret_cast<KdaWyScratch*>(&sc);
}

bool alloc_sc_impl(::kimi_v7::KdaWyScratch& sc) { return as_local(sc).alloc(); }
void free_sc_impl(::kimi_v7::KdaWyScratch& sc)  { as_local(sc).free(); }

bool report_and_init_impl() {
    if (!ensure_kda_wy_smem_attrs(true)) return false;
#if KIMI_PREFILL_KDA_SMEM_OPT
    const void* fn = reinterpret_cast<const void*>(kda_wy_intra_chunk_opt_kernel);
    const size_t smem = sizeof(WyIntraSmemOpt);
    const char* name = "kda_wy_intra_chunk_opt_kernel";
#else
    const void* fn = reinterpret_cast<const void*>(kda_wy_intra_chunk_kernel);
    const size_t smem = sizeof(WyIntraSmem);
    const char* name = "kda_wy_intra_chunk_kernel";
#endif
    cudaFuncAttributes attr{};
    if (cudaFuncGetAttributes(&attr, fn) != cudaSuccess) return false;
    int active_blocks = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active_blocks, fn, 256, smem) != cudaSuccess) return false;
    std::printf("  %-32s dyn_smem=%5zu B  regs=%3d  local=%4zu B  active_ctas/SM=%d\n",
                name, smem, attr.numRegs, attr.localSizeBytes, active_blocks);
    return true;
}

bool run_prep_and_intra_impl(
    const __nv_bfloat16* q_raw, const __nv_bfloat16* k_raw, const __nv_bfloat16* v_raw,
    const __nv_bfloat16* fb_raw, const __nv_bfloat16* b_raw,
    const __nv_bfloat16* conv_q, const __nv_bfloat16* conv_k, const __nv_bfloat16* conv_v,
    const float* dt_bias, const float* a_log,
    const __nv_bfloat16* hist_q, const __nv_bfloat16* hist_k, const __nv_bfloat16* hist_v,
    ::kimi_v7::KdaWyScratch& sc, uint32_t M_sub, bool do_prep, cudaStream_t st)
{
    if (M_sub == 0u || M_sub > KDA_WY_MAX_SUB) return false;
    const uint32_t n_chk = (M_sub + KDA_WY_CHUNK - 1u) / KDA_WY_CHUNK;
    if (do_prep) {
        const uint32_t prep_y = (M_sub + 7u) / 8u;
        kda_wy_prep_kernel<<<dim3(KIMI_HEADS_TP6, prep_y), 128, 0, st>>>(
            q_raw, k_raw, v_raw, fb_raw, b_raw,
            conv_q, conv_k, conv_v, dt_bias, a_log,
            hist_q, hist_k, hist_v,
            sc.q_prep, sc.k_prep, sc.v_prep, sc.g_log, sc.rate_prep, 0u, M_sub);
        if (cudaGetLastError() != cudaSuccess) return false;
    }
#if KIMI_PREFILL_KDA_SMEM_OPT
    kda_wy_intra_chunk_opt_kernel<<<dim3(n_chk, KIMI_HEADS_TP6), 256, sizeof(WyIntraSmemOpt), st>>>(
        sc.q_prep, sc.k_prep, sc.v_prep, sc.g_log, sc.rate_prep,
        sc.w_buf, sc.u_buf, sc.p_buf, sc.k_dec, sc.q_dec, sc.exp_g63, M_sub, n_chk);
#else
    kda_wy_intra_chunk_kernel<<<dim3(n_chk, KIMI_HEADS_TP6), 256, sizeof(WyIntraSmem), st>>>(
        sc.q_prep, sc.k_prep, sc.v_prep, sc.g_log, sc.rate_prep,
        sc.w_buf, sc.u_buf, sc.p_buf, sc.k_dec, sc.q_dec, sc.exp_g63, M_sub, n_chk);
#endif
    return cudaGetLastError() == cudaSuccess;
}

bool run_prefill_e2e_impl(
    const __nv_bfloat16* q_raw, const __nv_bfloat16* k_raw,
    const __nv_bfloat16* v_raw, const __nv_bfloat16* g_raw,
    const __nv_bfloat16* fb_raw, const __nv_bfloat16* b_raw,
    const __nv_bfloat16* conv_q, const __nv_bfloat16* conv_k, const __nv_bfloat16* conv_v,
    const float* dt_bias, const float* a_log, const __nv_bfloat16* o_norm,
    __nv_bfloat16* hist_q, __nv_bfloat16* hist_k, __nv_bfloat16* hist_v,
    float* kda_state, __nv_bfloat16* out_bf16, uint8_t* out_fp8, uint8_t* out_sc,
    uint32_t M, ::kimi_v7::KdaWyScratch& sc, cudaStream_t st)
{
    return launch_kda_wy_prefill_v7(
        q_raw, k_raw, v_raw, g_raw, fb_raw, b_raw,
        conv_q, conv_k, conv_v, dt_bias, a_log, o_norm,
        hist_q, hist_k, hist_v, kda_state,
        out_bf16, out_fp8, out_sc, M, as_local(sc), st, 1, nullptr);
}

}  // namespace
}  // namespace KIMI_KDA_AB_NS

#if KIMI_PREFILL_KDA_SMEM_OPT
const KdaPrefillAbOps& kda_prefill_ab_opt() {
    static const KdaPrefillAbOps ops = {
        "opt_48KB_2cta",
        KIMI_KDA_AB_NS::alloc_sc_impl,
        KIMI_KDA_AB_NS::free_sc_impl,
        KIMI_KDA_AB_NS::report_and_init_impl,
        KIMI_KDA_AB_NS::run_prep_and_intra_impl,
        KIMI_KDA_AB_NS::run_prefill_e2e_impl,
    };
    return ops;
}
#else
const KdaPrefillAbOps& kda_prefill_ab_off() {
    static const KdaPrefillAbOps ops = {
        "base_93KB_1cta",
        KIMI_KDA_AB_NS::alloc_sc_impl,
        KIMI_KDA_AB_NS::free_sc_impl,
        KIMI_KDA_AB_NS::report_and_init_impl,
        KIMI_KDA_AB_NS::run_prep_and_intra_impl,
        KIMI_KDA_AB_NS::run_prefill_e2e_impl,
    };
    return ops;
}
#endif
