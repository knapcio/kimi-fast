// prefill_v7/test_kda_ab_inst.cu — Compiled twice (-DKIMI_PREFILL_KDA_SMEM_OPT=0 and =1) so one
// A/B binary links both production launch_kda_wy_prefill_v7 paths side by side.
#include "test_kda_ab_inst.cuh"
#include <cstdio>

#ifndef KIMI_KDA_AB_NS
#error "KIMI_KDA_AB_NS must name the namespace of this copy"
#endif

// Re-route kda_wy_v7.cuh and kda_wy_v7.cu definitions into KIMI_KDA_AB_NS (test_kda_ab_inst.cuh
// intentionally did not include kda_wy_v7.cuh).
#define kimi_v7 KIMI_KDA_AB_NS
#include "kda_wy_v7.cu"
#undef kimi_v7

namespace KIMI_KDA_AB_NS {
namespace {

static_assert(KDA_WY_CHUNK == KDA_AB_CHUNK, "chunk size mismatch");
static_assert(KDA_WY_MAX_SUB == KDA_AB_MAX_SUB, "max sub mismatch");
static_assert(sizeof(KdaWyScratch) == sizeof(KdaAbScratch), "scratch layout mismatch");

KdaWyScratch to_local(const KdaAbScratch& s) {
    KdaWyScratch out{};
    out.q_prep = s.q_prep; out.k_prep = s.k_prep; out.v_prep = s.v_prep;
    out.g_log = s.g_log; out.rate_prep = s.rate_prep;
    out.w_buf = s.w_buf; out.u_buf = s.u_buf; out.p_buf = s.p_buf;
    out.k_dec = s.k_dec; out.q_dec = s.q_dec; out.exp_g63 = s.exp_g63;
    out.y_tmp = s.y_tmp;
    return out;
}

void from_local(const KdaWyScratch& s, KdaAbScratch& out) {
    out.q_prep = s.q_prep; out.k_prep = s.k_prep; out.v_prep = s.v_prep;
    out.g_log = s.g_log; out.rate_prep = s.rate_prep;
    out.w_buf = s.w_buf; out.u_buf = s.u_buf; out.p_buf = s.p_buf;
    out.k_dec = s.k_dec; out.q_dec = s.q_dec; out.exp_g63 = s.exp_g63;
    out.y_tmp = s.y_tmp;
}

bool alloc_sc_impl(KdaAbScratch& sc) {
    KdaWyScratch tmp = to_local(sc);
    const bool ok = tmp.alloc();
    from_local(tmp, sc);
    return ok;
}

void free_sc_impl(KdaAbScratch& sc) {
    KdaWyScratch tmp = to_local(sc);
    tmp.free();
    from_local(tmp, sc);
}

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
    KdaAbScratch& sc, uint32_t M_sub, bool do_prep, cudaStream_t st)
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
    uint32_t M, KdaAbScratch& sc, cudaStream_t st)
{
    KdaWyScratch tmp = to_local(sc);
    return launch_kda_wy_prefill_v7(
        q_raw, k_raw, v_raw, g_raw, fb_raw, b_raw,
        conv_q, conv_k, conv_v, dt_bias, a_log, o_norm,
        hist_q, hist_k, hist_v, kda_state,
        out_bf16, out_fp8, out_sc, M, tmp, st, 1, nullptr);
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
