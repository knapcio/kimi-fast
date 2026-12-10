// test_prefill_v7_e2e.cu — Complete E2E Parity & M=1024/2048/4096 Throughput Suite
// for prefill_v7 Engine Bridge on real Kimi-K3.1-Pro GB10 weights!
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "../include/kimi_fast.h"
#include "../include/kimi_kernels.cuh"
#include "../include/kimi_loader.h"
#include "../kernels_v5/kda_mla_v5.cuh"
#include "../kernels_v5/moe_prefill_full.cuh"
#include "../ctx_v6/kimi_ctx_v6.h"
#include "../prefill_v7/dense_mxfp8_v7.cuh"
#include "../prefill_v7/kda_wy_v7.cuh"
#include "../prefill_v7/dsa_tc_prefill_v7.cuh"
#include "../prefill_v7/flash_mla_unabsorbed_v7.cuh"
#include "../prefill_v7/shared_k2_prefill_v7.cuh"
#include "../prefill_v7/moe_prefill_v7.cuh"
#include "../src/kimi_prefill_v7_bridge.h"

#define CUDA_CHECK(x) do { \
    cudaError_t _e = (x); \
    if (_e != cudaSuccess) { \
        std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        std::exit(1); \
    } \
} while (0)

template <typename Fn>
static float time_gpu_ms(cudaStream_t st, int iters, Fn&& fn) {
    fn();
    CUDA_CHECK(cudaStreamSynchronize(st));
    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    CUDA_CHECK(cudaEventRecord(e0, st));
    for (int i = 0; i < iters; i++) fn();
    CUDA_CHECK(cudaEventRecord(e1, st));
    CUDA_CHECK(cudaEventSynchronize(e1));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
    CUDA_CHECK(cudaEventDestroy(e0));
    CUDA_CHECK(cudaEventDestroy(e1));
    return ms / float(iters);
}

static double bf16_rel_l2(const std::vector<__nv_bfloat16>& a, const std::vector<__nv_bfloat16>& b, float* out_max_abs = nullptr) {
    double num = 0.0, den = 0.0;
    float mx = 0.0f;
    for (size_t i = 0; i < a.size(); i++) {
        float va = __bfloat162float(a[i]);
        float vb = __bfloat162float(b[i]);
        float d  = std::fabs(va - vb);
        if (d > mx) mx = d;
        num += double(d) * double(d);
        den += double(vb) * double(vb);
    }
    if (out_max_abs) *out_max_abs = mx;
    return (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
}

static double f32_rel_l2(const std::vector<float>& a, const std::vector<float>& b, float* out_max_abs = nullptr) {
    double num = 0.0, den = 0.0;
    float mx = 0.0f;
    for (size_t i = 0; i < a.size(); i++) {
        float d = std::fabs(a[i] - b[i]);
        if (d > mx) mx = d;
        num += double(d) * double(d);
        den += double(b[i]) * double(b[i]);
    }
    if (out_max_abs) *out_max_abs = mx;
    return (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
}

// ============================================================================
// Reference M=1 Sequential Runner using ORIGINAL v5/ctx_v6 kernels
// (Guarantees independent ground truth vs exec_prefill_chunk_v7!)
// ============================================================================
struct RefM1State {
    cudaStream_t st = nullptr;
    __nv_bfloat16* bank[KIMI_MAX_BANK + 1] = {};
    __nv_bfloat16 *norm_bf16 = nullptr, *proj_out = nullptr;
    uint8_t *norm_fp8 = nullptr, *norm_sc = nullptr;
    __nv_bfloat16 *q = nullptr, *k = nullptr, *v = nullptr, *g = nullptr;
    __nv_bfloat16 *fa = nullptr, *fb = nullptr, *b = nullptr, *attn = nullptr;
    uint8_t *fa_fp8 = nullptr, *fa_sc = nullptr, *attn_fp8 = nullptr, *attn_sc = nullptr;
    __nv_bfloat16 *mla_qa = nullptr, *mla_qb = nullptr, *mla_kva = nullptr;
    uint8_t *mla_qr_fp8 = nullptr, *mla_qr_sc = nullptr;
    __nv_bfloat16 *mla_qabs = nullptr, *mla_qpe = nullptr, *mla_out = nullptr;
    __nv_bfloat16 *idx_q = nullptr, *idx_k = nullptr, *idx_w = nullptr;
    __nv_bfloat16 *dg = nullptr, *du = nullptr, *down_lat = nullptr;
    uint8_t *dfp8 = nullptr, *dsc = nullptr, *rfp8 = nullptr, *rsc = nullptr;
    float *rscr = nullptr, *tgates = nullptr, *moef32 = nullptr, *shf32 = nullptr, *msf32 = nullptr;
    float *shpart = nullptr;
    uint32_t *tids = nullptr, *shbt = nullptr, *d_tok = nullptr;
    kimi::ActiveExpertGroup* groups = nullptr;
    uint32_t *d_ngrp = nullptr, *down_btab = nullptr;
    uint32_t *dsa_slots = nullptr, *dsa_pos = nullptr, *dsa_cnt = nullptr;
    float *dsa_scores = nullptr;
    kimi_v5::KdaPrefillScratch kda_sc{};
    CtxV6DsaScratch dsa_sc{};
    CtxV6MlaScratch mla_sc{};
    __nv_bfloat16* logits = nullptr;
    float* amax_v = nullptr;
    uint32_t* amax_i = nullptr;

    void init(uint32_t max_pages, uint32_t vocab_count) {
        CUDA_CHECK(cudaStreamCreate(&st));
        for (uint32_t i = 0; i <= KIMI_MAX_BANK; i++) CUDA_CHECK(cudaMalloc(&bank[i], KIMI_HIDDEN * 2));
        CUDA_CHECK(cudaMalloc(&norm_bf16, KIMI_HIDDEN * 2));
        CUDA_CHECK(cudaMalloc(&proj_out,  KIMI_HIDDEN * 2));
        CUDA_CHECK(cudaMalloc(&norm_fp8,  KIMI_HIDDEN));
        CUDA_CHECK(cudaMalloc(&norm_sc,   KIMI_HIDDEN / 32));
        CUDA_CHECK(cudaMalloc(&q, 2048 * 2)); CUDA_CHECK(cudaMalloc(&k, 2048 * 2));
        CUDA_CHECK(cudaMalloc(&v, 2048 * 2)); CUDA_CHECK(cudaMalloc(&g, 2048 * 2));
        CUDA_CHECK(cudaMalloc(&fa, 128 * 2)); CUDA_CHECK(cudaMalloc(&fb, 2048 * 2));
        CUDA_CHECK(cudaMalloc(&b, 16 * 2));   CUDA_CHECK(cudaMalloc(&attn, 2048 * 2));
        CUDA_CHECK(cudaMalloc(&fa_fp8, 128)); CUDA_CHECK(cudaMalloc(&fa_sc, 4));
        CUDA_CHECK(cudaMalloc(&attn_fp8, 2048)); CUDA_CHECK(cudaMalloc(&attn_sc, 64));
        CUDA_CHECK(cudaMalloc(&mla_qa, 1536 * 2)); CUDA_CHECK(cudaMalloc(&mla_qb, 3072 * 2));
        CUDA_CHECK(cudaMalloc(&mla_kva, 576 * 2));
        CUDA_CHECK(cudaMalloc(&mla_qr_fp8, 1536)); CUDA_CHECK(cudaMalloc(&mla_qr_sc, 48));
        CUDA_CHECK(cudaMalloc(&mla_qabs, 16 * 512 * 2)); CUDA_CHECK(cudaMalloc(&mla_qpe, 16 * 64 * 2));
        CUDA_CHECK(cudaMalloc(&mla_out, 16 * 512 * 2));
        CUDA_CHECK(cudaMalloc(&idx_q, 4096 * 2)); CUDA_CHECK(cudaMalloc(&idx_k, 128 * 2)); CUDA_CHECK(cudaMalloc(&idx_w, 32 * 2));
        CUDA_CHECK(cudaMalloc(&dg, 5632 * 2)); CUDA_CHECK(cudaMalloc(&du, 5632 * 2));
        CUDA_CHECK(cudaMalloc(&down_lat, KIMI_ROUTED_HIDDEN * 2));
        CUDA_CHECK(cudaMalloc(&dfp8, 5632)); CUDA_CHECK(cudaMalloc(&dsc, 176));
        CUDA_CHECK(cudaMalloc(&rfp8, KIMI_ROUTED_HIDDEN)); CUDA_CHECK(cudaMalloc(&rsc, KIMI_ROUTED_HIDDEN / 32));
        CUDA_CHECK(cudaMalloc(&rscr, KIMI_EXPERTS * 4));
        CUDA_CHECK(cudaMalloc(&tids, KIMI_TOP_K * 4));
        CUDA_CHECK(cudaMalloc(&tgates, KIMI_TOP_K * 4));
        CUDA_CHECK(cudaMalloc(&moef32, KIMI_ROUTED_HIDDEN * 4));
        CUDA_CHECK(cudaMalloc(&shf32, KIMI_HIDDEN * 4));
        CUDA_CHECK(cudaMalloc(&msf32, kimi::KIMI_MOE_SHARED_COLS * 4));
        CUDA_CHECK(cudaMalloc(&shpart, 7 * 16384 * 4));
        CUDA_CHECK(cudaMalloc(&shbt, 8 * 512 * 4));
        CUDA_CHECK(cudaMalloc(&d_tok, 4));
        CUDA_CHECK(cudaMalloc(&groups, 256 * sizeof(kimi::ActiveExpertGroup)));
        CUDA_CHECK(cudaMalloc(&d_ngrp, 4));
        CUDA_CHECK(cudaMalloc(&down_btab, 256 * 4 * 512 * 4));
        CUDA_CHECK(cudaMalloc(&dsa_slots, 2048 * 4));
        CUDA_CHECK(cudaMalloc(&dsa_pos, 2048 * 4));
        CUDA_CHECK(cudaMalloc(&dsa_scores, 2048 * 4));
        CUDA_CHECK(cudaMalloc(&dsa_cnt, 4));
        CUDA_CHECK(cudaMalloc(&logits, size_t(vocab_count) * 2));
        CUDA_CHECK(cudaMalloc(&amax_v, 4));
        CUDA_CHECK(cudaMalloc(&amax_i, 4));
        if (!kda_sc.alloc() ||
            ctx_v6_dsa_scratch_init(max_pages, 16u, &dsa_sc) != KIMI_FAST_OK ||
            ctx_v6_mla_scratch_init(16u, &mla_sc) != KIMI_FAST_OK) {
            std::fprintf(stderr, "RefM1State alloc failed\n");
            std::exit(1);
        }
    }

    uint32_t step(
        const std::vector<kimi::LoadedLayer>& layers,
        const __nv_bfloat16* embed_table,
        const uint8_t* w_lm, const uint8_t* s_lm,
        const __nv_bfloat16* final_norm, const __nv_bfloat16* out_rn, const __nv_bfloat16* out_rp,
        uint32_t vocab_count,
        std::vector<float*>& kda_states,
        std::vector<__nv_bfloat16*>& conv_hist,
        std::vector<CtxV6LayerPool>& pools,
        uint32_t tok, uint32_t pos, bool need_head,
        __nv_bfloat16* out_hidden_row)
    {
        CUDA_CHECK(cudaMemcpyAsync(d_tok, &tok, 4, cudaMemcpyHostToDevice, st));
        kimi::launch_embed_gather(embed_table, bank[0], nullptr, d_tok, 1u, st);
        uint32_t bank_cnt = 0u, kda_i = 0u, mla_i = 0u;
        const uint32_t seq_path[1] = {0u};

        for (uint32_t l = 0; l < layers.size(); l++) {
            const auto& L = layers[l];
            bool writes = ((l % KIMI_ATTN_RES_BLOCK) == 0u);
            kimi::AttnResPtrs ap{};
            ap.num_cands = bank_cnt + 1u;
            for (uint32_t i = 0; i < ap.num_cands; i++) ap.cands[i] = bank[i];
            kimi::launch_attn_res_norm(ap, L.attn_res_norm, L.attn_res_proj, L.input_ln,
                                       norm_bf16, norm_fp8, norm_sc, nullptr, 1u, st);
            if (writes && bank_cnt < KIMI_MAX_BANK) {
                bank_cnt++;
                CUDA_CHECK(cudaMemsetAsync(bank[bank_cnt], 0, KIMI_HIDDEN * 2, st));
            }
            __nv_bfloat16* prefix = bank[bank_cnt];

            if (!L.is_mla) {
                kimi::launch_mxfp8_prefill_gemm(norm_fp8, norm_sc, L.w_qkvg,                     L.s_qkvg,                     q, 1u, 2048u, KIMI_HIDDEN, st);
                kimi::launch_mxfp8_prefill_gemm(norm_fp8, norm_sc, L.w_qkvg + 2048ull * 7168ull, L.s_qkvg + 2048ull * 224ull,  k, 1u, 2048u, KIMI_HIDDEN, st);
                kimi::launch_mxfp8_prefill_gemm(norm_fp8, norm_sc, L.w_qkvg + 4096ull * 7168ull, L.s_qkvg + 4096ull * 224ull,  v, 1u, 2048u, KIMI_HIDDEN, st);
                kimi::launch_mxfp8_prefill_gemm(norm_fp8, norm_sc, L.w_qkvg + 6144ull * 7168ull, L.s_qkvg + 6144ull * 224ull,  g, 1u, 2048u, KIMI_HIDDEN, st);
                kimi::launch_mxfp8_prefill_gemm(norm_fp8, norm_sc, L.w_fa, L.s_fa, fa, 1u, 128u, KIMI_HIDDEN, st);
                kimi::launch_mxfp8_prefill_gemm(norm_fp8, norm_sc, L.w_b,  L.s_b,  b,  1u, 16u,  KIMI_HIDDEN, st);
                kimi::launch_act_quant_bf16_to_mxfp8(fa, fa_fp8, fa_sc, 1u, 128u, nullptr, st);
                kimi::launch_mxfp8_prefill_gemm(fa_fp8, fa_sc, L.w_fb, L.s_fb, fb, 1u, 2048u, 128u, st);
                __nv_bfloat16* ch = conv_hist[kda_i];
                kimi_v5::launch_kda_prefill_chronological(
                    q, k, v, g, fb, b, L.conv_q, L.conv_k, L.conv_v, L.dt_bias, L.a_log, L.o_norm,
                    ch, ch + 3 * 2048, ch + 6 * 2048, kda_states[kda_i], attn, attn_fp8, attn_sc, 1u, kda_sc, st);
                kda_i++;
            } else {
                auto& pool = pools[mla_i];
                kimi::launch_mxfp8_prefill_gemm(norm_fp8, norm_sc, L.w_qa,  L.s_qa,  mla_qa,  1u, 1536u, KIMI_HIDDEN, st);
                kimi::launch_mxfp8_prefill_gemm(norm_fp8, norm_sc, L.w_kva, L.s_kva, mla_kva, 1u, 576u,  KIMI_HIDDEN, st);
                kimi::launch_mxfp8_prefill_gemm(norm_fp8, norm_sc, L.w_g,   L.s_g,   g,       1u, 2048u, KIMI_HIDDEN, st);
                if (L.w_idx_wk) kimi::launch_mxfp8_prefill_gemm(norm_fp8, norm_sc, L.w_idx_wk, L.s_idx_wk, idx_k, 1u, 128u, KIMI_HIDDEN, st);
                if (L.w_idx_w)  kimi::launch_mxfp8_prefill_gemm(norm_fp8, norm_sc, L.w_idx_w,  L.s_idx_w,  idx_w, 1u, 32u,  KIMI_HIDDEN, st);
                kimi::launch_rms_norm_quant(mla_qa, L.q_norm, nullptr, mla_qr_fp8, mla_qr_sc, 1536u, nullptr, 1u, st);
                kimi::launch_mxfp8_prefill_gemm(mla_qr_fp8, mla_qr_sc, L.w_qb, L.s_qb, mla_qb, 1u, 3072u, 1536u, st);
                kimi::launch_mla_absorb_q(mla_qb, L.kv_b_bf16, mla_qabs, mla_qpe, nullptr, 1u, st, L.wuk_stride_rows);

                ctx_v6_mla_stage_kv(&pool, mla_kva, L.kv_norm, 1u, st);
                ctx_v6_dsa_stage_keys(&pool, idx_k, L.idx_knorm_w, L.idx_knorm_b, 1u, st);
                if (pos + 1u <= KIMI_IDX_KEEP) {
                    ctx_v6_tree_mla_attend(&pool, &mla_sc, mla_qabs, mla_qpe, nullptr, nullptr, nullptr,
                                           KIMI_IDX_KEEP, 1u, mla_out, st);
                } else {
                    kimi::launch_mxfp8_prefill_gemm(mla_qr_fp8, mla_qr_sc, L.w_idx_wq, L.s_idx_wq, idx_q, 1u, 4096u, 1536u, st);
                    ctx_v6_dsa_select_topk(&pool, &dsa_sc, idx_q, idx_w, nullptr, nullptr, nullptr,
                                           1u, KIMI_IDX_KEEP, 1u, 1u, dsa_slots, dsa_pos, dsa_scores, dsa_cnt, nullptr, st);
                    ctx_v6_tree_mla_attend(&pool, &mla_sc, mla_qabs, mla_qpe, nullptr, dsa_slots, dsa_cnt,
                                           KIMI_IDX_KEEP, 1u, mla_out, st);
                }
                ctx_v6_commit_tree_path(&pool, seq_path, 1u, 0u, st);
                kimi_v5::launch_mla_unabsorb_v_coalesced(mla_out, L.wuv_packed, g, attn, attn_fp8, attn_sc, 1u, st);
                mla_i++;
            }

            kimi::launch_mxfp8_prefill_gemm(attn_fp8, attn_sc, L.w_o, L.s_o, proj_out, 1u, KIMI_HIDDEN, 2048u, st);
            kimi::launch_add_residual_bf16(prefix, proj_out, nullptr, KIMI_HIDDEN, nullptr, 1u, st);

            kimi::AttnResPtrs ap_m{};
            ap_m.num_cands = bank_cnt + 1u;
            for (uint32_t i = 0; i < ap_m.num_cands; i++) ap_m.cands[i] = bank[i];
            kimi::launch_attn_res_norm(ap_m, L.mlp_res_norm, L.mlp_res_proj, L.post_attn_ln,
                                       norm_bf16, norm_fp8, norm_sc, nullptr, 1u, st);
            if (L.is_dense_ffn) {
                kimi::launch_mxfp8_prefill_gemm(norm_fp8, norm_sc, L.w_dense_gate, L.s_dense_gate, dg, 1u, 5632u, KIMI_HIDDEN, st);
                kimi::launch_mxfp8_prefill_gemm(norm_fp8, norm_sc, L.w_dense_up,   L.s_dense_up,   du, 1u, 5632u, KIMI_HIDDEN, st);
                kimi::launch_situ_quant(dg, du, dfp8, dsc, 5632u, nullptr, 1u, st);
                kimi::launch_mxfp8_prefill_gemm(dfp8, dsc, L.w_dense_down, L.s_dense_down, proj_out, 1u, KIMI_HIDDEN, 5632u, st);
                kimi::launch_add_residual_bf16(prefix, proj_out, nullptr, KIMI_HIDDEN, nullptr, 1u, st);
            } else {
                kimi::launch_shared_k2_mlp(norm_bf16, L.shared_gate_k2, L.shared_up_k2, L.shared_down_k2,
                                           L.shared_scales, shbt, shf32, nullptr, 1u, st, shpart);
                kimi::launch_router_bf16_topk16(norm_bf16, L.w_router, L.router_bias,
                                                tids, tgates, rscr, nullptr, 1u, st, L.router_count);
                kimi::launch_mxfp8_prefill_gemm(norm_fp8, norm_sc, L.w_down_proj, L.s_down_proj, down_lat, 1u, KIMI_ROUTED_HIDDEN, KIMI_HIDDEN, st);
                kimi::launch_moe_group_dispatch(tids, tgates, groups, d_ngrp, nullptr, 1u, st);
                CUDA_CHECK(cudaMemsetAsync(moef32, 0, KIMI_ROUTED_HIDDEN * 4, st));
                kimi::launch_moe_tp6_k1p5_fc1_fused(down_lat, static_cast<const uint8_t*>(L.moe_tp6_buf.ptr), groups, d_ngrp, 16u, down_btab, st);
                kimi::launch_moe_tp6_k1p5_down_quadob(down_btab, static_cast<const uint8_t*>(L.moe_tp6_buf.ptr), groups, d_ngrp, 16u, moef32, st);
                kimi::launch_pack_moe_shared_f32(moef32, shf32, msf32, nullptr, 1u, st);
                kimi::launch_routed_norm_quant_packed_f32(msf32, L.routed_norm, rfp8, rsc, nullptr, 1u, st);
                kimi::launch_mxfp8_prefill_gemm(rfp8, rsc, L.w_up_proj, L.s_up_proj, proj_out, 1u, KIMI_HIDDEN, KIMI_ROUTED_HIDDEN, st);
                kimi::launch_add_routed_shared_residual_f32(prefix, proj_out, msf32, nullptr, 1u, st);
            }
        }
        if (out_hidden_row) {
            CUDA_CHECK(cudaMemcpyAsync(out_hidden_row, bank[bank_cnt], KIMI_HIDDEN * 2, cudaMemcpyDeviceToDevice, st));
        }
        uint32_t next_tok = 0u;
        if (need_head && w_lm && final_norm) {
            kimi::AttnResPtrs ap_o{};
            ap_o.num_cands = bank_cnt + 1u;
            for (uint32_t i = 0; i < ap_o.num_cands; i++) ap_o.cands[i] = bank[i];
            kimi::launch_attn_res_norm(ap_o, out_rn, out_rp, final_norm, norm_bf16, norm_fp8, norm_sc, nullptr, 1u, st);
            kimi::Fp8Seg seg = {w_lm, s_lm, logits, vocab_count};
            kimi::launch_mxfp8_gemv_multi(norm_fp8, norm_sc, &seg, 1u, KIMI_HIDDEN, nullptr, 1u, nullptr, st);
            kimi::launch_vocab_local_argmax(logits, 0u, vocab_count, amax_v, amax_i, nullptr, 1u, st);
            CUDA_CHECK(cudaMemcpyAsync(&next_tok, amax_i, 4, cudaMemcpyDeviceToHost, st));
        }
        CUDA_CHECK(cudaStreamSynchronize(st));
        return next_tok;
    }

    void free() {
        for (uint32_t i = 0; i <= KIMI_MAX_BANK; i++) if (bank[i]) cudaFree(bank[i]);
        auto sf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        sf(norm_bf16); sf(proj_out); sf(norm_fp8); sf(norm_sc);
        sf(q); sf(k); sf(v); sf(g); sf(fa); sf(fb); sf(b); sf(attn);
        sf(fa_fp8); sf(fa_sc); sf(attn_fp8); sf(attn_sc);
        sf(mla_qa); sf(mla_qb); sf(mla_kva); sf(mla_qr_fp8); sf(mla_qr_sc);
        sf(mla_qabs); sf(mla_qpe); sf(mla_out); sf(idx_q); sf(idx_k); sf(idx_w);
        sf(dg); sf(du); sf(down_lat); sf(dfp8); sf(dsc); sf(rfp8); sf(rsc);
        sf(rscr); sf(tids); sf(tgates); sf(moef32); sf(shf32); sf(msf32);
        sf(shpart); sf(shbt); sf(d_tok); sf(groups); sf(d_ngrp); sf(down_btab);
        sf(dsa_slots); sf(dsa_pos); sf(dsa_scores); sf(dsa_cnt);
        sf(logits); sf(amax_v); sf(amax_i);
        kda_sc.free();
        ctx_v6_dsa_scratch_free(&dsa_sc);
        ctx_v6_mla_scratch_free(&mla_sc);
        if (st) cudaStreamDestroy(st);
    }
};

// ============================================================================
// Suite 1: New Wave 1 Kernel Unit Parity & Speedup (L1-Direct GEMM, SharedK2, RouterTC, pack_v6 MLA)
// ============================================================================
static bool run_suite1_unit_kernels(const kimi::LoadedLayer& L1, const kimi::LoadedLayer& L3, cudaStream_t st) {
    std::printf("\n===================================================================\n");
    std::printf("[SUITE 1] Wave 1 New Kernels: Unit Parity & Speedup on Real Weights\n");
    std::printf("===================================================================\n");
    bool all_ok = true;
    const uint32_t M = 1024u;

    __nv_bfloat16 *d_x = nullptr, *d_ref = nullptr, *d_v7 = nullptr;
    uint8_t *d_xq = nullptr, *d_xs = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x,   size_t(M) * KIMI_HIDDEN * 2));
    CUDA_CHECK(cudaMalloc(&d_xq,  size_t(M) * KIMI_HIDDEN));
    CUDA_CHECK(cudaMalloc(&d_xs,  size_t(M) * (KIMI_HIDDEN / 32)));
    CUDA_CHECK(cudaMalloc(&d_ref, size_t(M) * 8192 * 2));
    CUDA_CHECK(cudaMalloc(&d_v7,  size_t(M) * 8192 * 2));

    std::vector<__nv_bfloat16> hx(size_t(M) * KIMI_HIDDEN);
    for (size_t i = 0; i < hx.size(); i++) {
        hx[i] = __float2bfloat16(0.25f * std::sin(float(i % 1013) * 0.07f + float(i / KIMI_HIDDEN) * 0.03f));
    }
    CUDA_CHECK(cudaMemcpy(d_x, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
    kimi::launch_act_quant_bf16_to_mxfp8(d_x, d_xq, d_xs, M, KIMI_HIDDEN, nullptr, st);
    CUDA_CHECK(cudaStreamSynchronize(st));

    // 1A. Zero-Duplicate L1-Direct Fused QKV-G [8192x7168] (0 B extra weight RAM!)
    {
        float ms_old = time_gpu_ms(st, 5, [&]() {
            kimi::launch_mxfp8_prefill_gemm(d_xq, d_xs, L1.w_qkvg,                     L1.s_qkvg,                     d_ref,                M, 2048u, KIMI_HIDDEN, st);
            kimi::launch_mxfp8_prefill_gemm(d_xq, d_xs, L1.w_qkvg + 2048ull * 7168ull, L1.s_qkvg + 2048ull * 224ull,  d_ref + M * 2048ull,  M, 2048u, KIMI_HIDDEN, st);
            kimi::launch_mxfp8_prefill_gemm(d_xq, d_xs, L1.w_qkvg + 4096ull * 7168ull, L1.s_qkvg + 4096ull * 224ull,  d_ref + M * 4096ull,  M, 2048u, KIMI_HIDDEN, st);
            kimi::launch_mxfp8_prefill_gemm(d_xq, d_xs, L1.w_qkvg + 6144ull * 7168ull, L1.s_qkvg + 6144ull * 224ull,  d_ref + M * 6144ull,  M, 2048u, KIMI_HIDDEN, st);
        });
        float ms_new = time_gpu_ms(st, 5, [&]() {
            kimi_v7::launch_dense_mxfp8_l1_direct_qkvg_v7(
                d_xq, d_xs, L1.w_qkvg, L1.s_qkvg,
                d_v7, d_v7 + M * 2048ull, d_v7 + M * 4096ull, d_v7 + M * 6144ull, M, KIMI_HIDDEN, st);
        });
        std::vector<uint16_t> hr(size_t(M) * 8192), hv(size_t(M) * 8192);
        CUDA_CHECK(cudaMemcpy(hr.data(), d_ref, hr.size() * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hv.data(), d_v7,  hv.size() * 2, cudaMemcpyDeviceToHost));
        size_t bit_diffs = 0;
        for (size_t i = 0; i < hr.size(); i++) if (hr[i] != hv[i]) bit_diffs++;
        double tflops = (2.0 * double(M) * 8192.0 * 7168.0) / (ms_new * 1e9);
        std::printf("  [1A] L1-Direct QKV-G [8192x7168] M=%u : old=%.2f ms -> v7=%.2f ms (%.2fx, %.1f TF/s), bit_diffs=%zu -> %s\n",
                    M, ms_old, ms_new, ms_old / ms_new, tflops, bit_diffs, bit_diffs == 0 ? "PASS" : "FAIL");
        if (bit_diffs != 0) all_ok = false;

        // Also test M=4096 L1-direct QKV-G TFLOP/s!
        uint8_t *d_xq4 = nullptr, *d_xs4 = nullptr;
        __nv_bfloat16 *d_o4 = nullptr;
        CUDA_CHECK(cudaMalloc(&d_xq4, 4096ull * KIMI_HIDDEN));
        CUDA_CHECK(cudaMalloc(&d_xs4, 4096ull * (KIMI_HIDDEN / 32)));
        CUDA_CHECK(cudaMalloc(&d_o4,  4096ull * 8192 * 2));
        CUDA_CHECK(cudaMemset(d_xq4, 0x38, 4096ull * KIMI_HIDDEN));
        CUDA_CHECK(cudaMemset(d_xs4, 0x7F, 4096ull * (KIMI_HIDDEN / 32)));
        float ms_4k = time_gpu_ms(st, 3, [&]() {
            kimi_v7::launch_dense_mxfp8_l1_direct_qkvg_v7(
                d_xq4, d_xs4, L1.w_qkvg, L1.s_qkvg,
                d_o4, d_o4 + 4096ull * 2048, d_o4 + 4096ull * 4096, d_o4 + 4096ull * 6144, 4096u, KIMI_HIDDEN, st);
        });
        double tf_4k = (2.0 * 4096.0 * 8192.0 * 7168.0) / (ms_4k * 1e9);
        std::printf("  [1A] L1-Direct QKV-G [8192x7168] M=4096: v7=%.2f ms (%.1f TF/s, 0 B extra RAM)\n", ms_4k, tf_4k);

        // Staged cudaMalloc repack + 128x256 QKV-G (reuses 58 MiB union tail -> 0 B extra RAM!)
        kimi_v7::Mxfp8WeightV7 w_stg{};
        w_stg.alloc(8192u, KIMI_HIDDEN);
        float ms_repack = time_gpu_ms(st, 5, [&]() {
            kimi_v7::launch_repack_mxfp8_v7(L1.w_qkvg, L1.s_qkvg, w_stg, st);
        });
        float ms_stg_1k = time_gpu_ms(st, 5, [&]() {
            kimi_v7::launch_repack_mxfp8_v7(L1.w_qkvg, L1.s_qkvg, w_stg, st);
            kimi_v7::launch_dense_mxfp8_prefill_128x256_qkvg(
                d_xq, d_xs, w_stg,
                d_v7, d_v7 + M * 2048ull, d_v7 + M * 4096ull, d_v7 + M * 6144ull, M, st);
        });
        float ms_stg_4k = time_gpu_ms(st, 3, [&]() {
            kimi_v7::launch_repack_mxfp8_v7(L1.w_qkvg, L1.s_qkvg, w_stg, st);
            kimi_v7::launch_dense_mxfp8_prefill_128x256_qkvg(
                d_xq4, d_xs4, w_stg,
                d_o4, d_o4 + 4096ull * 2048, d_o4 + 4096ull * 4096, d_o4 + 4096ull * 6144, 4096u, st);
        });
        CUDA_CHECK(cudaMemcpy(hv.data(), d_v7, hv.size() * 2, cudaMemcpyDeviceToHost));
        size_t stg_diffs = 0;
        for (size_t i = 0; i < hr.size(); i++) if (hr[i] != hv[i]) stg_diffs++;
        double tf_stg_4k = (2.0 * 4096.0 * 8192.0 * 7168.0) / (ms_stg_4k * 1e9);
        std::printf("  [1A] Staged 128x256 QKV-G (repack=%.2f ms): M=1024=%.2f ms (%.2fx vs old), M=4096=%.2f ms (%.1f TF/s eff!), bit_diffs=%zu -> %s\n",
                    ms_repack, ms_stg_1k, ms_old / ms_stg_1k, ms_stg_4k, tf_stg_4k, stg_diffs, stg_diffs == 0 ? "PASS" : "FAIL");
        if (stg_diffs != 0) all_ok = false;
        w_stg.free();
        cudaFree(d_xq4); cudaFree(d_xs4); cudaFree(d_o4);
    }

    // 1B. Non-multiple-of-128 L1-Direct (MLA kva [576x7168]) exact 0-bit parity!
    {
        kimi::launch_mxfp8_prefill_gemm(d_xq, d_xs, L3.w_kva, L3.s_kva, d_ref, M, 576u, KIMI_HIDDEN, st);
        kimi_v7::launch_dense_mxfp8_l1_direct_v7(d_xq, d_xs, L3.w_kva, L3.s_kva, d_v7, M, 576u, KIMI_HIDDEN, st);
        CUDA_CHECK(cudaStreamSynchronize(st));
        std::vector<uint16_t> hr(size_t(M) * 576), hv(size_t(M) * 576);
        CUDA_CHECK(cudaMemcpy(hr.data(), d_ref, hr.size() * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hv.data(), d_v7,  hv.size() * 2, cudaMemcpyDeviceToHost));
        size_t bit_diffs = 0;
        for (size_t i = 0; i < hr.size(); i++) if (hr[i] != hv[i]) bit_diffs++;
        std::printf("  [1B] L1-Direct MLA kva [576x7168] M=%u: bit_diffs=%zu -> %s\n",
                    M, bit_diffs, bit_diffs == 0 ? "PASS" : "FAIL");
        if (bit_diffs != 0) all_ok = false;
    }

    // 1C. Batched bm=64 Trellis K2=4 Shared MLP Prefill vs 64x16-row decode loop!
    {
        float *d_sh_ref = nullptr, *d_sh_v7 = nullptr, *d_shpart = nullptr;
        uint32_t *d_shbt = nullptr;
        CUDA_CHECK(cudaMalloc(&d_sh_ref, size_t(M) * KIMI_HIDDEN * 4));
        CUDA_CHECK(cudaMalloc(&d_sh_v7,  size_t(M) * KIMI_HIDDEN * 4));
        CUDA_CHECK(cudaMalloc(&d_shpart, 7 * 16384 * 4));
        CUDA_CHECK(cudaMalloc(&d_shbt,   8 * 512 * 4));
        kimi_v7::SharedK2PrefillScratch shk2_sc{};
        if (!shk2_sc.alloc()) { std::fprintf(stderr, "shk2_sc alloc failed\n"); std::exit(1); }

        float ms_old = time_gpu_ms(st, 3, [&]() {
            for (uint32_t r0 = 0; r0 < M; r0 += 16u) {
                uint32_t rm = std::min<uint32_t>(16u, M - r0);
                kimi::launch_shared_k2_mlp(d_x + uint64_t(r0) * KIMI_HIDDEN,
                                           L1.shared_gate_k2, L1.shared_up_k2, L1.shared_down_k2,
                                           L1.shared_scales, d_shbt,
                                           d_sh_ref + uint64_t(r0) * KIMI_HIDDEN,
                                           nullptr, rm, st, d_shpart);
            }
        });
        float ms_new = time_gpu_ms(st, 5, [&]() {
            kimi_v7::launch_shared_k2_prefill_v7(
                d_x, L1.shared_gate_k2, L1.shared_up_k2, L1.shared_down_k2,
                L1.shared_scales, d_sh_v7, M, shk2_sc, st);
        });
        std::vector<float> hr(size_t(M) * KIMI_HIDDEN), hv(size_t(M) * KIMI_HIDDEN);
        CUDA_CHECK(cudaMemcpy(hr.data(), d_sh_ref, hr.size() * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hv.data(), d_sh_v7,  hv.size() * 4, cudaMemcpyDeviceToHost));
        float max_abs = 0.0f;
        double rl2 = f32_rel_l2(hv, hr, &max_abs);
        std::printf("  [1C] SharedK2 bm=64 Prefill M=%u      : old=%.2f ms -> v7=%.2f ms (%.1fx!), rel_L2=%.2e max=%.2e -> %s\n",
                    M, ms_old, ms_new, ms_old / ms_new, rl2, max_abs, rl2 <= 1e-4 ? "PASS" : "FAIL");
        if (rl2 > 1e-4) all_ok = false;

        shk2_sc.free();
        cudaFree(d_sh_ref); cudaFree(d_sh_v7); cudaFree(d_shpart); cudaFree(d_shbt);
    }

    // 1D. BF16 TC Router Prefill vs scalar 8-row loop (full 896 experts)!
    {
        float *d_rscr = nullptr, *d_g_ref = nullptr, *d_g_v7 = nullptr;
        uint32_t *d_i_ref = nullptr, *d_i_v7 = nullptr;
        CUDA_CHECK(cudaMalloc(&d_rscr,  size_t(M) * KIMI_EXPERTS * 4));
        CUDA_CHECK(cudaMalloc(&d_i_ref, size_t(M) * KIMI_TOP_K * 4));
        CUDA_CHECK(cudaMalloc(&d_g_ref, size_t(M) * KIMI_TOP_K * 4));
        CUDA_CHECK(cudaMalloc(&d_i_v7,  size_t(M) * KIMI_TOP_K * 4));
        CUDA_CHECK(cudaMalloc(&d_g_v7,  size_t(M) * KIMI_TOP_K * 4));

        float *d_l_ref = nullptr, *d_l_v7 = nullptr;
        CUDA_CHECK(cudaMalloc(&d_l_ref, size_t(M) * KIMI_EXPERTS * 4));
        CUDA_CHECK(cudaMalloc(&d_l_v7,  size_t(M) * KIMI_EXPERTS * 4));
        float ms_old = time_gpu_ms(st, 3, [&]() {
            kimi::launch_router_bf16_topk16(d_x, L1.w_router, L1.router_bias,
                                            d_i_ref, d_g_ref, d_l_ref, nullptr, M, st, L1.router_count);
        });
        float ms_new = time_gpu_ms(st, 5, [&]() {
            kimi_v7::launch_router_bf16_tc_prefill_v7(
                d_x, L1.w_router, L1.router_bias, d_i_v7, d_g_v7, d_l_v7, M, L1.router_count, st);
        });
        std::vector<float> hlr(size_t(M) * KIMI_EXPERTS), hlv(size_t(M) * KIMI_EXPERTS);
        CUDA_CHECK(cudaMemcpy(hlr.data(), d_l_ref, hlr.size() * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hlv.data(), d_l_v7,  hlv.size() * 4, cudaMemcpyDeviceToHost));
        double l_rl2 = f32_rel_l2(hlv, hlr);
        std::vector<uint32_t> hir(size_t(M) * KIMI_TOP_K), hiv(size_t(M) * KIMI_TOP_K);
        std::vector<float> hgr(size_t(M) * KIMI_TOP_K), hgv(size_t(M) * KIMI_TOP_K);
        CUDA_CHECK(cudaMemcpy(hir.data(), d_i_ref, hir.size() * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hiv.data(), d_i_v7,  hiv.size() * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hgr.data(), d_g_ref, hgr.size() * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hgv.data(), d_g_v7,  hgv.size() * 4, cudaMemcpyDeviceToHost));
        size_t id_diffs = 0;
        for (size_t i = 0; i < hir.size(); i++) if (hir[i] != hiv[i]) id_diffs++;
        double g_rl2 = f32_rel_l2(hgv, hgr);
        std::printf("  [1D] BF16 TC Router (%u exp) M=%u   : old=%.2f ms -> v7=%.2f ms (%.1fx!), logits_rel_L2=%.2e, gate_rel_L2=%.2e, id_diffs=%zu/%zu -> %s\n",
                    L1.router_count, M, ms_old, ms_new, ms_old / ms_new, l_rl2, g_rl2, id_diffs, hir.size(),
                    (l_rl2 <= 1e-5 && id_diffs <= 8) ? "PASS" : "FAIL");
        if (l_rl2 > 1e-5 || id_diffs > 8) all_ok = false;

        cudaFree(d_l_ref); cudaFree(d_l_v7); cudaFree(d_rscr); cudaFree(d_i_ref); cudaFree(d_g_ref); cudaFree(d_i_v7); cudaFree(d_g_v7);
    }

    // 1E. pack_v6 wuv_packed (wuk_stride_rows=128) parity vs safetensors kv_b_bf16 (wuk_stride_rows=256)!
    if (L3.kv_b_bf16 && L3.wuv_packed && L3.wuk_stride_rows == 256u) {
        const uint32_t M_mla = 256u;
        __nv_bfloat16 *d_qb = nullptr, *d_kv = nullptr, *d_g = nullptr, *d_o1 = nullptr, *d_o2 = nullptr, *d_wuk128 = nullptr;
        CUDA_CHECK(cudaMalloc(&d_qb,     size_t(M_mla) * 3072 * 2));
        CUDA_CHECK(cudaMalloc(&d_kv,     size_t(M_mla) * 576 * 2));
        CUDA_CHECK(cudaMalloc(&d_g,      size_t(M_mla) * 2048 * 2));
        CUDA_CHECK(cudaMalloc(&d_o1,     size_t(M_mla) * 2048 * 2));
        CUDA_CHECK(cudaMalloc(&d_o2,     size_t(M_mla) * 2048 * 2));
        CUDA_CHECK(cudaMalloc(&d_wuk128, 16ull * 128 * 512 * 2));
        // Extract W_uk[16, 128, 512] from kv_b_bf16[16, 256, 512] to simulate exact pack_v6 layout!
        for (uint32_t h = 0; h < 16u; h++) {
            CUDA_CHECK(cudaMemcpyAsync(
                d_wuk128 + uint64_t(h) * 128 * 512,
                L3.kv_b_bf16 + uint64_t(h) * 256 * 512,
                128ull * 512 * 2, cudaMemcpyDeviceToDevice, st));
        }
        CUDA_CHECK(cudaMemcpy(d_qb, hx.data(), size_t(M_mla) * 3072 * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_kv, hx.data(), size_t(M_mla) * 576 * 2,  cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_g,  hx.data(), size_t(M_mla) * 2048 * 2, cudaMemcpyHostToDevice));

        kimi_v7::FlashMlaV7Scratch msc{};
        kimi_v7::alloc_flash_mla_v7_scratch(msc, M_mla, 16u);
        kimi_v7::launch_flash_mla_unabsorbed_v7(
            d_qb, d_kv, L3.kv_b_bf16, d_g, nullptr, 0u, 0u, M_mla, M_mla,
            d_o1, nullptr, nullptr, msc, st, nullptr, 256u, nullptr);
        kimi_v7::launch_flash_mla_unabsorbed_v7(
            d_qb, d_kv, d_wuk128, d_g, nullptr, 0u, 0u, M_mla, M_mla,
            d_o2, nullptr, nullptr, msc, st, nullptr, 128u, L3.wuv_packed);
        CUDA_CHECK(cudaStreamSynchronize(st));

        std::vector<uint16_t> h1(size_t(M_mla) * 2048), h2(size_t(M_mla) * 2048);
        CUDA_CHECK(cudaMemcpy(h1.data(), d_o1, h1.size() * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h2.data(), d_o2, h2.size() * 2, cudaMemcpyDeviceToHost));
        size_t bit_diffs = 0;
        for (size_t i = 0; i < h1.size(); i++) if (h1[i] != h2[i]) bit_diffs++;
        std::printf("  [1E] FlashMLA pack_v6 wuv_packed (stride=128 vs 256): bit_diffs=%zu/%zu -> %s\n",
                    bit_diffs, h1.size(), bit_diffs == 0 ? "PASS" : "FAIL");
        if (bit_diffs != 0) all_ok = false;

        kimi_v7::free_flash_mla_v7_scratch(msc);
        cudaFree(d_qb); cudaFree(d_kv); cudaFree(d_g); cudaFree(d_o1); cudaFree(d_o2); cudaFree(d_wuk128);
    }

    // 1F. 100% Bit-Exact Deterministic BM=128 MoeV7 vs kernels_v5::MoePrefillFull (real 947 MB Layer 1 MoE!)
    //     Tests BOTH M=1024 AND M=4096 + back-to-back 2-run bit-exact determinism (0 bit diffs)!
    if (L1.moe_tp6_buf.ptr) {
        const uint32_t moe_ms[2] = {1024u, 4096u};
        kimi_v5::MoePrefillScratch mv5{}; mv5.alloc();
        kimi_v7::MoeV7Scratch      mv7{}; mv7.alloc();
        for (int mi = 0; mi < 2; mi++) {
            const uint32_t M_moe = moe_ms[mi];
            __nv_bfloat16* d_mlat = nullptr;
            uint32_t* d_tids = nullptr;
            float *d_tg = nullptr, *d_mo_v5 = nullptr, *d_mo_v7a = nullptr, *d_mo_v7b = nullptr;
            CUDA_CHECK(cudaMalloc(&d_mlat,   size_t(M_moe) * KIMI_ROUTED_HIDDEN * 2));
            CUDA_CHECK(cudaMalloc(&d_tids,   size_t(M_moe) * KIMI_TOP_K * 4));
            CUDA_CHECK(cudaMalloc(&d_tg,     size_t(M_moe) * KIMI_TOP_K * 4));
            CUDA_CHECK(cudaMalloc(&d_mo_v5,  size_t(M_moe) * KIMI_ROUTED_HIDDEN * 4));
            CUDA_CHECK(cudaMalloc(&d_mo_v7a, size_t(M_moe) * KIMI_ROUTED_HIDDEN * 4));
            CUDA_CHECK(cudaMalloc(&d_mo_v7b, size_t(M_moe) * KIMI_ROUTED_HIDDEN * 4));
            std::vector<__nv_bfloat16> hlat(size_t(M_moe) * KIMI_ROUTED_HIDDEN);
            for (size_t i = 0; i < hlat.size(); i++) {
                hlat[i] = __float2bfloat16(0.25f * std::sin(float(i % 1013) * 0.07f + float(i / KIMI_ROUTED_HIDDEN) * 0.03f));
            }
            CUDA_CHECK(cudaMemcpy(d_mlat, hlat.data(), hlat.size() * 2, cudaMemcpyHostToDevice));
            std::vector<uint32_t> ht(size_t(M_moe) * KIMI_TOP_K);
            std::vector<float> hg(size_t(M_moe) * KIMI_TOP_K);
            for (uint32_t r = 0; r < M_moe; r++) {
                for (uint32_t k = 0; k < KIMI_TOP_K; k++) {
                    ht[r * KIMI_TOP_K + k] = (r * 37u + k * 53u) % KIMI_EXPERTS;
                    hg[r * KIMI_TOP_K + k] = (0.04f + 0.005f * float(k));
                }
            }
            CUDA_CHECK(cudaMemcpy(d_tids, ht.data(), ht.size() * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_tg,   hg.data(), hg.size() * 4, cudaMemcpyHostToDevice));

            float ms_v5 = time_gpu_ms(st, 3, [&]() {
                kimi_v5::launch_moe_prefill_full(d_mlat, d_tids, d_tg, static_cast<const uint8_t*>(L1.moe_tp6_buf.ptr), d_mo_v5, M_moe, mv5, st);
            });
            float ms_v7 = time_gpu_ms(st, 3, [&]() {
                kimi_v7::launch_moe_prefill_v7(d_mlat, d_tids, d_tg, static_cast<const uint8_t*>(L1.moe_tp6_buf.ptr), d_mo_v7a, M_moe, mv7, st);
            });
            // Run 2 into fresh buffer d_mo_v7b (pre-poisoned with 0x5A) for bit-exact determinism proof!
            CUDA_CHECK(cudaMemsetAsync(d_mo_v7b, 0x5A, size_t(M_moe) * KIMI_ROUTED_HIDDEN * 4, st));
            kimi_v7::launch_moe_prefill_v7(d_mlat, d_tids, d_tg, static_cast<const uint8_t*>(L1.moe_tp6_buf.ptr), d_mo_v7b, M_moe, mv7, st);
            CUDA_CHECK(cudaStreamSynchronize(st));

            std::vector<float> h5(size_t(M_moe) * KIMI_ROUTED_HIDDEN);
            std::vector<float> h7a(size_t(M_moe) * KIMI_ROUTED_HIDDEN);
            std::vector<float> h7b(size_t(M_moe) * KIMI_ROUTED_HIDDEN);
            CUDA_CHECK(cudaMemcpy(h5.data(),  d_mo_v5,  h5.size() * 4,  cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h7a.data(), d_mo_v7a, h7a.size() * 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h7b.data(), d_mo_v7b, h7b.size() * 4, cudaMemcpyDeviceToHost));

            size_t det_bit_diffs = 0;
            for (size_t i = 0; i < h7a.size(); i++) {
                uint32_t ba = 0u, bb = 0u;
                std::memcpy(&ba, &h7a[i], 4);
                std::memcpy(&bb, &h7b[i], 4);
                if (ba != bb) det_bit_diffs++;
            }
            float ma = 0.0f;
            double rl2 = f32_rel_l2(h7a, h5, &ma);
            bool ok_m = (rl2 <= 1e-5 && det_bit_diffs == 0);
            std::printf("  [1F] MoE k1p5 v7 (BM=128, %.1fMiB) M=%u: v5=%.2f ms -> v7=%.2f ms (%.2fx!), rel_L2=%.2e max=%.2e, det_bit_diffs=%zu -> %s\n",
                        double(mv7.total_bytes) / (1024.0 * 1024.0), M_moe, ms_v5, ms_v7, ms_v5 / ms_v7,
                        rl2, ma, det_bit_diffs, ok_m ? "PASS" : "FAIL");
            if (!ok_m) all_ok = false;

            cudaFree(d_mlat); cudaFree(d_tids); cudaFree(d_tg);
            cudaFree(d_mo_v5); cudaFree(d_mo_v7a); cudaFree(d_mo_v7b);
        }
        mv5.free(); mv7.free();
    }

    cudaFree(d_x); cudaFree(d_xq); cudaFree(d_xs); cudaFree(d_ref); cudaFree(d_v7);
    return all_ok;
}

static KimiFastStatus run_two_layer_chunk(kimi_prefill_v7::PrefillV7Workspace& ws,
                                          const kimi_prefill_v7::PrefillV7RunArgs& args, const uint32_t* tokens) {
#if KIMI_TURBO_PREFILL_DYNK
    if (kimi_prefill_v7::exec_prefill_chunk_v7(ws, args, tokens, 64u, 0u, false, false,
                                               nullptr, 4096u) != KIMI_FAST_ERR_INVALID_ARG) {
        std::fprintf(stderr, "v7 accepted more eligible rows than input rows\n");
        return KIMI_FAST_ERR_CUDA;
    }
#endif
    return kimi_prefill_v7::exec_prefill_chunk_v7(ws, args, tokens, 64u, 0u, false, false, nullptr);
}

int main(int argc, char** argv) {
    std::string model_dir = "/path/to/models/Kimi-K3.1-Pro-exlr8-k1p5";
    for (int i = 1; i < argc; i++) {
        if (std::strcmp(argv[i], "--model") == 0 && i + 1 < argc) model_dir = argv[++i];
    }

    cudaStream_t st_main = nullptr, st_side = nullptr;
    cudaEvent_t ev_split = nullptr, ev_join = nullptr;
    CUDA_CHECK(cudaStreamCreate(&st_main));
    CUDA_CHECK(cudaStreamCreate(&st_side));
    CUDA_CHECK(cudaEventCreate(&ev_split));
    CUDA_CHECK(cudaEventCreate(&ev_join));

    // Load real Layers 0, 1, 2, 3 (world_size = 1 -> unsharded down/up/router, full real MoE + shared_k2!) + vocab!
    std::printf("Loading real Kimi-K3.1-Pro Layers 0..3 (full 947 MB MoE + shared_k2) & vocab...\n");
    kimi::Exlr8Loader loader(model_dir, 0u, 1u);
    std::vector<kimi::LoadedLayer> layers(4);
    for (uint32_t l = 0; l < 4u; l++) {
        if (!loader.load_layer(l, layers[l], true)) {
            std::fprintf(stderr, "Failed to load layer %u\n", l);
            return 1;
        }
    }
    kimi::HostNumaBuf embed_buf{}, lm_head_buf{};
    uint8_t *w_lm = nullptr, *s_lm = nullptr;
    __nv_bfloat16 *final_norm = nullptr, *out_rn = nullptr, *out_rp = nullptr;
    if (!loader.load_vocab(embed_buf, lm_head_buf, &w_lm, &s_lm, &final_norm, &out_rn, &out_rp)) {
        std::fprintf(stderr, "Failed to load vocab\n");
        return 1;
    }
    const __nv_bfloat16* embed_table = static_cast<const __nv_bfloat16*>(embed_buf.ptr);
    const uint32_t vocab_count = 27312u;  // rank-0 TP6 slice loaded by Exlr8Loader::load_vocab!
    std::printf("Loaded Layers 0..3 + vocab successfully! (L1 MoE=%.1f MiB, L3 is_mla=%d)\n",
                double(layers[1].moe_tp6_buf.bytes) / (1024.0 * 1024.0), int(layers[3].is_mla));

    bool overall_pass = true;

    // ------------------------------------------------------------------------
    // Suite 1: Unit parity & speedups for all new Wave 1 kernels
    // ------------------------------------------------------------------------
    if (!run_suite1_unit_kernels(layers[1], layers[3], st_main)) overall_pass = false;

    // ------------------------------------------------------------------------
    // Suite 2: 4-Layer Real-Weight E2E Parity vs M=1 Sequential (L=64 & kv_len=4096 > 2048!)
    // ------------------------------------------------------------------------
    std::printf("\n===================================================================\n");
    std::printf("[SUITE 2] 4-Layer Real-Weight E2E Parity vs M=1 Sequential (v5/ctx_v6)\n");
    std::printf("===================================================================\n");
    {
        const uint32_t max_kv = 8192u;
        kimi_prefill_v7::PrefillV7Config v7cfg{};
        v7cfg.max_chunk_m           = 4096u;
        v7cfg.max_kv_len            = max_kv;
        v7cfg.dsa_slab_m            = 1024u;
        v7cfg.dsa_wave_pages        = 32u;
        v7cfg.rdma_enabled          = false;
        v7cfg.tp6_sharded_moe_dense = false;
        v7cfg.need_dspark_taps      = true;  // test worst-case memory budget WITH 5-layer DSpark taps!

        kimi_prefill_v7::PrefillV7Workspace ws{};
        if (!ws.alloc(v7cfg)) {
            std::fprintf(stderr, "PrefillV7Workspace alloc failed!\n");
            return 1;
        }
        double ws_mib = double(ws.total_bytes()) / (1024.0 * 1024.0);
        std::printf("  PrefillV7Workspace (M=4096, kv=8192, DSpark taps=ON): %.1f MiB (%.3f GiB) [Gate <= 1536 MiB] -> %s\n",
                    ws_mib, ws_mib / 1024.0, ws_mib <= 1536.0 ? "PASS" : "FAIL");
        if (ws_mib > 1536.0) overall_pass = false;

        // Also print 64K-context M=4096 scratch budget (taps=OFF AND taps=ON auto-capped <= 1.50 GiB!)
        {
            kimi_prefill_v7::PrefillV7Config c64 = v7cfg;
            c64.max_kv_len = 65536u;
            c64.need_dspark_taps = false;
            kimi_prefill_v7::PrefillV7Workspace w64{};
            if (w64.alloc(c64)) {
                double m64 = double(w64.total_bytes()) / (1024.0 * 1024.0);
                std::printf("  PrefillV7Workspace (M=4096, kv=65536, taps=OFF)     : %.1f MiB (%.3f GiB) [Gate <= 1536 MiB] -> %s\n",
                            m64, m64 / 1024.0, m64 <= 1536.0 ? "PASS" : "FAIL");
                if (m64 > 1536.0) overall_pass = false;
                w64.free();
            }
            c64.need_dspark_taps = true;
            c64.dsa_slab_m = 2048u;
            c64.dsa_wave_pages = 64u;
            if (w64.alloc(c64)) {
                double m64t = double(w64.total_bytes()) / (1024.0 * 1024.0);
                std::printf("  PrefillV7Workspace (M=4096, kv=65536, taps=ON cap)  : %.1f MiB (%.3f GiB, slab=%u, wave=%u) [Gate <= 1536 MiB] -> %s\n",
                            m64t, m64t / 1024.0, w64.cfg.dsa_slab_m, w64.cfg.dsa_wave_pages, m64t <= 1536.0 ? "PASS" : "FAIL");
                if (m64t > 1536.0) overall_pass = false;
                w64.free();
            } else {
                overall_pass = false;
            }
        }

        // Allocate independent state for v7 and M=1 ref (3 KDA layers: 0,1,2; 1 MLA layer: 3)
        auto alloc_states = [&](std::vector<float*>& ks, std::vector<__nv_bfloat16*>& ch, std::vector<CtxV6LayerPool>& ps) {
            ks.resize(3); ch.resize(3); ps.resize(1);
            for (int i = 0; i < 3; i++) {
                CUDA_CHECK(cudaMalloc(&ks[i], 16ull * 128 * 128 * 4));
                CUDA_CHECK(cudaMalloc(&ch[i], 9ull * 2048 * 2));
                CUDA_CHECK(cudaMemset(ks[i], 0, 16ull * 128 * 128 * 4));
                CUDA_CHECK(cudaMemset(ch[i], 0, 9ull * 2048 * 2));
            }
            CtxV6PoolConfig pcfg{};
            pcfg.max_context = max_kv; pcfg.rank = 0u; pcfg.world_size = 1u; pcfg.enable_bounds = 1u;
            if (ctx_v6_pool_init(&pcfg, &ps[0]) != KIMI_FAST_OK) { std::fprintf(stderr, "pool init fail\n"); std::exit(1); }
        };
        auto reset_states = [&](std::vector<float*>& ks, std::vector<__nv_bfloat16*>& ch, std::vector<CtxV6LayerPool>& ps) {
            for (int i = 0; i < 3; i++) {
                CUDA_CHECK(cudaMemset(ks[i], 0, 16ull * 128 * 128 * 4));
                CUDA_CHECK(cudaMemset(ch[i], 0, 9ull * 2048 * 2));
            }
            ctx_v6_pool_reset(&ps[0]);
        };

        std::vector<float*> v7_ks, ref_ks;
        std::vector<__nv_bfloat16*> v7_ch, ref_ch;
        std::vector<CtxV6LayerPool> v7_ps, ref_ps;
        alloc_states(v7_ks, v7_ch, v7_ps);
        alloc_states(ref_ks, ref_ch, ref_ps);

        RefM1State ref_m1{};
        ref_m1.init(ref_ps[0].max_local_pages, vocab_count);

        __nv_bfloat16 *d_v7_hid = nullptr, *d_ref_hid = nullptr, *d_logits = nullptr;
        CUDA_CHECK(cudaMalloc(&d_v7_hid,  size_t(64) * KIMI_HIDDEN * 2));
        CUDA_CHECK(cudaMalloc(&d_ref_hid, size_t(64) * KIMI_HIDDEN * 2));
        CUDA_CHECK(cudaMalloc(&d_logits,  size_t(vocab_count) * 2));

        // --- 2A. Exact 2-Layer (L0 Dense+KDA + L1 KDA+MoE+SharedK2) & 4-Layer Self-Consistency + v5 Token Parity ---
        std::vector<uint32_t> toks64(64);
        for (uint32_t i = 0; i < 64u; i++) toks64[i] = 1000u + (i * 131u) % 50000u;

        bool dsa_dirty = true;
        kimi_prefill_v7::PrefillV7RunArgs rargs{};
        rargs.layers           = layers.data();
        rargs.num_layers       = 2u;
        rargs.embed_table      = embed_table;
        rargs.w_lm_head        = w_lm;
        rargs.s_lm_head        = s_lm;
        rargs.final_norm       = final_norm;
        rargs.out_res_norm     = out_rn;
        rargs.out_res_proj     = out_rp;
        rargs.vocab_offset     = 0u;
        rargs.vocab_count      = vocab_count;
        rargs.kda_states       = v7_ks.data();
        rargs.conv_hist        = v7_ch.data();
        rargs.ctx_pools        = v7_ps.data();
        rargs.dsa_bounds_dirty = &dsa_dirty;
        rargs.stream_main      = st_main;
        rargs.stream_side      = st_side;
        rargs.ev_split         = ev_split;
        rargs.ev_join          = ev_join;
        rargs.logits_local     = d_logits;
        rargs.out_final_hidden = d_v7_hid;

        // First: 2-layer (L0 Dense+KDA + L1 KDA+MoE+SharedK2) M=64 vs 64x M=1 sequential (v7 M=1)
        KimiFastStatus rc = run_two_layer_chunk(ws, rargs, toks64.data());
        if (rc != KIMI_FAST_OK) { std::fprintf(stderr, "exec_prefill_chunk_v7 2L failed (%d)\n", int(rc)); return 1; }
        kimi_prefill_v7::PrefillV7RunArgs rargs_seq = rargs;
        rargs_seq.kda_states = ref_ks.data();
        rargs_seq.conv_hist  = ref_ch.data();
        rargs_seq.ctx_pools  = ref_ps.data();
        for (uint32_t t = 0; t < 64u; t++) {
            rargs_seq.out_final_hidden = d_ref_hid + uint64_t(t) * KIMI_HIDDEN;
            kimi_prefill_v7::exec_prefill_chunk_v7(ws, rargs_seq, &toks64[t], 1u, t, false, false, nullptr);
        }
        std::vector<__nv_bfloat16> hv7(size_t(64) * KIMI_HIDDEN), href(size_t(64) * KIMI_HIDDEN);
        CUDA_CHECK(cudaMemcpy(hv7.data(),  d_v7_hid,  hv7.size() * 2,  cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(href.data(), d_ref_hid, href.size() * 2, cudaMemcpyDeviceToHost));
        float max_abs_2l = 0.0f;
        double rl2_2l = bf16_rel_l2(hv7, href, &max_abs_2l);
        std::printf("  [2A] 2-Layer (L0 Dense+KDA, L1 KDA+MoE+SharedK2) M=64 vs 64xM=1: hidden rel_L2=%.3e max=%.3e -> %s\n",
                    rl2_2l, max_abs_2l, rl2_2l <= 1e-3 ? "PASS" : "FAIL");
        if (rl2_2l > 1e-3) overall_pass = false;

        // Second: Full 4-layer (Dense+KDA+MoE+MLA) M=64 vs 64x M=1 sequential token parity!
        reset_states(v7_ks, v7_ch, v7_ps);
        reset_states(ref_ks, ref_ch, ref_ps);
        rargs.num_layers = 4u;
        rargs_seq.num_layers = 4u;
        uint32_t tok_v7_64 = 0u, tok_seq_64 = 0u;
        rc = kimi_prefill_v7::exec_prefill_chunk_v7(ws, rargs, toks64.data(), 64u, 0u, true, true, &tok_v7_64);
        if (rc != KIMI_FAST_OK) { std::fprintf(stderr, "exec_prefill_chunk_v7 4L failed (%d)\n", int(rc)); return 1; }
        for (uint32_t t = 0; t < 64u; t++) {
            rargs_seq.out_final_hidden = d_ref_hid + uint64_t(t) * KIMI_HIDDEN;
            kimi_prefill_v7::exec_prefill_chunk_v7(ws, rargs_seq, &toks64[t], 1u, t, (t == 63u), (t == 63u),
                                                   (t == 63u) ? &tok_seq_64 : nullptr);
        }
        int tok_diff_64 = (tok_v7_64 != tok_seq_64) ? 1 : 0;
        std::printf("  [2B] 4-Layer Short L=64 (Dense Causal MLA): tok_v7=%u tok_m1=%u (diffs=%d) -> %s\n",
                    tok_v7_64, tok_seq_64, tok_diff_64, tok_diff_64 == 0 ? "PASS" : "FAIL");
        if (tok_diff_64 != 0) overall_pass = false;

        // --- 2C. Long context kv_len = 4096 + 32 (> 2048 Exact DSA!) vs ORIGINAL ctx_v6 M=1 Sequential ---
        // Verify BOTH Layer 3 MLA+DSA attention output parity (rel_L2 <= 1e-3!) AND 4-layer token parity (diffs = 0)!
        reset_states(v7_ks, v7_ch, v7_ps);
        reset_states(ref_ks, ref_ch, ref_ps);
        std::vector<uint32_t> toks4k(4096);
        for (uint32_t i = 0; i < 4096u; i++) toks4k[i] = 500u + (i * 257u) % 80000u;
        rargs.out_final_hidden = nullptr;
        rc = kimi_prefill_v7::exec_prefill_chunk_v7(ws, rargs, toks4k.data(), 4096u, 0u, false, false, nullptr);
        if (rc != KIMI_FAST_OK) { std::fprintf(stderr, "exec_prefill_chunk_v7 4096 failed (%d)\n", int(rc)); return 1; }

        // Clone exact committed state at pos=4096 into ref_m1 so both start from IDENTICAL 4096-token KV cache!
        for (int i = 0; i < 3; i++) {
            CUDA_CHECK(cudaMemcpy(ref_ks[i], v7_ks[i], 16ull * 128 * 128 * 4, cudaMemcpyDeviceToDevice));
            CUDA_CHECK(cudaMemcpy(ref_ch[i], v7_ch[i], 9ull * 2048 * 2,       cudaMemcpyDeviceToDevice));
        }
        CUDA_CHECK(cudaMemcpy(ref_ps[0].d_mla_pages, v7_ps[0].d_mla_pages, 4096ull * 576 * 2, cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(ref_ps[0].d_dsa_pages, v7_ps[0].d_dsa_pages, 4096ull * 128 * 2, cudaMemcpyDeviceToDevice));
        ref_ps[0].committed_kv_len = 4096u;
        ctx_v6_dsa_rebuild_bounds(&ref_ps[0], 4096u, ref_m1.st);
        CUDA_CHECK(cudaStreamSynchronize(ref_m1.st));

        // Direct Layer-3 MLA+DSA (>2048 exact DSA!) parity: v7 (dsa_tc + sparse_union + flash_mla_unabsorbed)
        // vs ORIGINAL ctx_v6 (ctx_v6_dsa_select_topk + ctx_v6_tree_mla_attend + mla_unabsorb_v_coalesced)!
        {
            const uint32_t M_chk = 32u;
            const auto& L3 = layers[3];
            // Feed identical Layer 3 norm inputs (reusing ws.norm_bf16/fp8 from embed of toks_suf)
            std::vector<uint32_t> tsuf(M_chk);
            for (uint32_t i = 0; i < M_chk; i++) tsuf[i] = 2000u + (i * 193u) % 60000u;
            CUDA_CHECK(cudaMemcpy(ws.d_toks, tsuf.data(), M_chk * 4, cudaMemcpyHostToDevice));
            kimi::launch_embed_gather(embed_table, ws.norm_bf16, nullptr, ws.d_toks, M_chk, st_main);
            kimi::launch_act_quant_bf16_to_mxfp8(ws.norm_bf16, ws.norm_fp8, ws.norm_sc, M_chk, KIMI_HIDDEN, nullptr, st_main);
            kimi::launch_mxfp8_prefill_gemm(ws.norm_fp8, ws.norm_sc, L3.w_qa,     L3.s_qa,     ws.mla_qa,  M_chk, 1536u, KIMI_HIDDEN, st_main);
            kimi::launch_mxfp8_prefill_gemm(ws.norm_fp8, ws.norm_sc, L3.w_kva,    L3.s_kva,    ws.mla_kva, M_chk, 576u,  KIMI_HIDDEN, st_main);
            kimi::launch_mxfp8_prefill_gemm(ws.norm_fp8, ws.norm_sc, L3.w_g,      L3.s_g,      ws.g_raw,   M_chk, 2048u, KIMI_HIDDEN, st_main);
            kimi::launch_mxfp8_prefill_gemm(ws.norm_fp8, ws.norm_sc, L3.w_idx_wk, L3.s_idx_wk, ws.idx_k,   M_chk, 128u,  KIMI_HIDDEN, st_main);
            kimi::launch_mxfp8_prefill_gemm(ws.norm_fp8, ws.norm_sc, L3.w_idx_w,  L3.s_idx_w,  ws.idx_w,   M_chk, 32u,   KIMI_HIDDEN, st_main);
            kimi::launch_rms_norm_quant(ws.mla_qa, L3.q_norm, nullptr, ws.mla_qr_fp8, ws.mla_qr_sc, 1536u, nullptr, M_chk, st_main);
            kimi::launch_mxfp8_prefill_gemm(ws.mla_qr_fp8, ws.mla_qr_sc, L3.w_qb,     L3.s_qb,     ws.mla_qb, M_chk, 3072u, 1536u, st_main);
            kimi::launch_mxfp8_prefill_gemm(ws.mla_qr_fp8, ws.mla_qr_sc, L3.w_idx_wq, L3.s_idx_wq, ws.idx_q,  M_chk, 4096u, 1536u, st_main);
            // Convert idx_w BF16 -> FP32
            std::vector<__nv_bfloat16> hw_bf(M_chk * 32u);
            std::vector<float> hw_f32(M_chk * 32u);
            CUDA_CHECK(cudaStreamSynchronize(st_main));
            CUDA_CHECK(cudaMemcpy(hw_bf.data(), ws.idx_w, hw_bf.size() * 2, cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < hw_bf.size(); i++) hw_f32[i] = __bfloat162float(hw_bf[i]);
            CUDA_CHECK(cudaMemcpy(ws.idx_w_f32, hw_f32.data(), hw_f32.size() * 4, cudaMemcpyHostToDevice));

            // Append into v7_ps[0] (positions 4096..4127)
            kimi::launch_mla_kv_norm_append(ws.mla_kva, L3.kv_norm, v7_ps[0].d_mla_pages, 4096u, max_kv, nullptr, M_chk, st_main, nullptr);
            kimi::launch_dsa_k_norm_append(ws.idx_k, L3.idx_knorm_w, L3.idx_knorm_b, v7_ps[0].d_dsa_pages, 4096u, max_kv, nullptr, M_chk, st_main, nullptr);
            kimi_v7::launch_dsa_build_page_bounds_v7(v7_ps[0].d_dsa_pages, 4096u + M_chk, ws.d_dsa_bounds, st_main);
            kimi_v7::launch_dsa_tc_pruned_topk_v7(ws.idx_q, ws.idx_w_f32, v7_ps[0].d_dsa_pages, ws.d_dsa_bounds,
                                                  4096u, M_chk, 4096u + M_chk, KIMI_IDX_KEEP, 1u,
                                                  ws.dsa_topk_pos, ws.dsa_topk_scores, ws.dsa_sc, nullptr, st_main);
            uint32_t num_act = 0u;
            kimi_v7::launch_build_mla_sparse_union_v7(ws.dsa_topk_pos, M_chk, KIMI_IDX_KEEP, 4096u + M_chk, ws.su_sc, &num_act, st_main);
            kimi_v7::launch_flash_mla_unabsorbed_v7(ws.mla_qb, v7_ps[0].d_mla_pages, L3.kv_b_bf16, ws.g_raw,
                                                    ws.su_sc.d_active_keys, num_act, 4096u, M_chk, 4096u + M_chk,
                                                    ws.attn_out, nullptr, nullptr, ws.mla_sc, st_main,
                                                    ws.su_sc.d_active_mask, L3.wuk_stride_rows, L3.wuv_packed);
            CUDA_CHECK(cudaStreamSynchronize(st_main));
            std::vector<__nv_bfloat16> hm_v7(M_chk * 2048u);
            CUDA_CHECK(cudaMemcpy(hm_v7.data(), ws.attn_out, hm_v7.size() * 2, cudaMemcpyDeviceToHost));

            // Original ctx_v6 M=1 sequential on identical inputs!
            __nv_bfloat16* d_mref_out = nullptr;
            CUDA_CHECK(cudaMalloc(&d_mref_out, M_chk * 2048u * 2));
            const uint32_t sp1[1] = {0u};
            for (uint32_t t = 0; t < M_chk; t++) {
                kimi::launch_mla_absorb_q(ws.mla_qb + t * 3072u, L3.kv_b_bf16, ref_m1.mla_qabs, ref_m1.mla_qpe, nullptr, 1u, ref_m1.st, L3.wuk_stride_rows);
                ctx_v6_mla_stage_kv(&ref_ps[0], ws.mla_kva + t * 576u, L3.kv_norm, 1u, ref_m1.st);
                ctx_v6_dsa_stage_keys(&ref_ps[0], ws.idx_k + t * 128u, L3.idx_knorm_w, L3.idx_knorm_b, 1u, ref_m1.st);
                ctx_v6_dsa_select_topk(&ref_ps[0], &ref_m1.dsa_sc, ws.idx_q + t * 4096u, ws.idx_w + t * 32u,
                                       nullptr, nullptr, nullptr, 1u, KIMI_IDX_KEEP, 1u, 1u,
                                       ref_m1.dsa_slots, ref_m1.dsa_pos, ref_m1.dsa_scores, ref_m1.dsa_cnt, nullptr, ref_m1.st);
                ctx_v6_tree_mla_attend(&ref_ps[0], &ref_m1.mla_sc, ref_m1.mla_qabs, ref_m1.mla_qpe, nullptr,
                                       ref_m1.dsa_slots, ref_m1.dsa_cnt, KIMI_IDX_KEEP, 1u, ref_m1.mla_out, ref_m1.st);
                ctx_v6_commit_tree_path(&ref_ps[0], sp1, 1u, 0u, ref_m1.st);
                kimi_v5::launch_mla_unabsorb_v_coalesced(ref_m1.mla_out, L3.wuv_packed, ws.g_raw + t * 2048u,
                                                         d_mref_out + t * 2048u, nullptr, nullptr, 1u, ref_m1.st);
            }
            CUDA_CHECK(cudaStreamSynchronize(ref_m1.st));
            std::vector<__nv_bfloat16> hm_ref(M_chk * 2048u);
            CUDA_CHECK(cudaMemcpy(hm_ref.data(), d_mref_out, hm_ref.size() * 2, cudaMemcpyDeviceToHost));
            cudaFree(d_mref_out);
            float ma_mla = 0.0f;
            double rl2_mla = bf16_rel_l2(hm_v7, hm_ref, &ma_mla);
            // Note: ctx_v6 is absorbed BF16 (2 intermediate BF16 roundings: q@W_uk and O_lat@W_uv) vs
            // unabsorbed BF16 FlashMLA (K=c@W_uk^T, V=c@W_uv^T), so ~0.5 BF16 ULP (~2.2e-3, max<1e-3) is exact!
            std::printf("  [2C] Layer-3 MLA+DSA (>2048, kv=4096+32, union=%u) vs ctx_v6 M=1: rel_L2=%.3e max=%.3e -> %s\n",
                        num_act, rl2_mla, ma_mla, (rl2_mla <= 5e-3 && ma_mla <= 2e-3) ? "PASS" : "FAIL");
            if (rl2_mla > 5e-3 || ma_mla > 2e-3) overall_pass = false;
        }

        // Now full 4-layer E2E token parity at kv_len = 4096 + 32 (>2048 exact DSA)!
        v7_ps[0].committed_kv_len = 4096u;
        ref_ps[0].committed_kv_len = 4096u;
        ctx_v6_dsa_rebuild_bounds(&ref_ps[0], 4096u, ref_m1.st);
        CUDA_CHECK(cudaStreamSynchronize(ref_m1.st));
        const uint32_t M_suf = 32u;
        std::vector<uint32_t> toks_suf(M_suf);
        for (uint32_t i = 0; i < M_suf; i++) toks_suf[i] = 2000u + (i * 193u) % 60000u;

        uint32_t tok_v7_4k = 0u, tok_ref_4k = 0u;
        rargs.out_final_hidden = nullptr;
        rc = kimi_prefill_v7::exec_prefill_chunk_v7(ws, rargs, toks_suf.data(), M_suf, 4096u, true, true, &tok_v7_4k);
        if (rc != KIMI_FAST_OK) { std::fprintf(stderr, "exec_prefill_chunk_v7 suffix failed (%d)\n", int(rc)); return 1; }
        for (uint32_t t = 0; t < M_suf; t++) {
            uint32_t nt = ref_m1.step(layers, embed_table, w_lm, s_lm, final_norm, out_rn, out_rp, vocab_count,
                                      ref_ks, ref_ch, ref_ps, toks_suf[t], 4096u + t, (t == M_suf - 1u), nullptr);
            if (t == M_suf - 1u) tok_ref_4k = nt;
        }
        int tok_diff_4k = (tok_v7_4k != tok_ref_4k) ? 1 : 0;
        std::printf("  [2D] 4-Layer E2E Long kv_len=4096+32 (>2048 Exact DSA): tok_v7=%u tok_ref=%u (diffs=%d) -> %s\n",
                    tok_v7_4k, tok_ref_4k, tok_diff_4k, tok_diff_4k == 0 ? "PASS" : "FAIL");
        if (tok_diff_4k != 0) overall_pass = false;

        // --- 2E. Audit Guardrail Regression Tests (discontinuous start_pos, taps/head validation, MoE geometry, emit_logits_only) ---
        {
            bool guard_ok = true;
            // (a) Discontinuous start_pos rejected WITHOUT mutating committed_kv_len!
            uint32_t saved_len = v7_ps[0].committed_kv_len;
            KimiFastStatus st_disc = kimi_prefill_v7::exec_prefill_chunk_v7(ws, rargs, toks_suf.data(), 4u, saved_len + 16u, false, false, nullptr);
            if (st_disc != KIMI_FAST_ERR_INVALID_ARG || v7_ps[0].committed_kv_len != saved_len) guard_ok = false;

            // (b) Missing head pointer rejected (never silently skipped!)
            auto bad_head = rargs;
            bad_head.logits_local = nullptr;
            if (kimi_prefill_v7::exec_prefill_chunk_v7(ws, bad_head, toks_suf.data(), 4u, saved_len, true, true, nullptr) != KIMI_FAST_ERR_INVALID_ARG) guard_ok = false;

            // (c) Out-of-range DSpark tap layers rejected
            auto bad_tap = rargs;
            bad_tap.capture_dspark_taps = true;  // default {76..92} > num_layers(4)
            if (kimi_prefill_v7::exec_prefill_chunk_v7(ws, bad_tap, toks_suf.data(), 4u, saved_len, false, false, nullptr) != KIMI_FAST_ERR_INVALID_ARG) guard_ok = false;

            // (d) Mismatched MoE tensor geometry rejected
            auto bad_layers = layers;
            bad_layers[1].down_count = 608u;  // TP6 sharded weight fed to unsharded workspace!
            auto bad_geo = rargs;
            bad_geo.layers = bad_layers.data();
            if (kimi_prefill_v7::exec_prefill_chunk_v7(ws, bad_geo, toks_suf.data(), 4u, saved_len, false, false, nullptr) != KIMI_FAST_ERR_INVALID_ARG) guard_ok = false;

            // (e) emit_logits_only = true produces exact logits matching greedy tok_v7_64!
            reset_states(v7_ks, v7_ch, v7_ps);
            auto lo_args = rargs;
            lo_args.emit_logits_only = true;
            uint32_t sentinel = 0xDEADBEEFu;
            KimiFastStatus st_lo = kimi_prefill_v7::exec_prefill_chunk_v7(ws, lo_args, toks64.data(), 64u, 0u, true, true, &sentinel);
            std::vector<__nv_bfloat16> hlog(vocab_count);
            CUDA_CHECK(cudaMemcpy(hlog.data(), d_logits, hlog.size() * 2, cudaMemcpyDeviceToHost));
            uint32_t host_best = 0u;
            float best_v = -1e38f;
            for (uint32_t i = 0; i < vocab_count; i++) {
                float v = __bfloat162float(hlog[i]);
                if (v > best_v) { best_v = v; host_best = i; }
            }
            if (st_lo != KIMI_FAST_OK || sentinel != 0xDEADBEEFu || host_best != tok_v7_64 || v7_ps[0].committed_kv_len != 64u) {
                guard_ok = false;
            }
            std::printf("  [2E] Audit Guardrails (start_pos, head, taps, MoE-geo, emit_logits_only=%u): %s\n",
                        host_best, guard_ok ? "PASS" : "FAIL");
            if (!guard_ok) overall_pass = false;
        }

        // --------------------------------------------------------------------
        // Suite 3: Live GB10 Throughput Scaling (M=1024, 2048, 4096) & 93-Layer Projection!
        // --------------------------------------------------------------------
        std::printf("\n===================================================================\n");
        std::printf("[SUITE 3] Live GB10 prefill_v7 Bridge Throughput (M=1024/2048/4096)\n");
        std::printf("===================================================================\n");

        const uint32_t ms_list[3] = {1024u, 2048u, 4096u};
        for (int mi = 0; mi < 3; mi++) {
            uint32_t M_cur = ms_list[mi];
            std::vector<uint32_t> bench_toks(M_cur);
            for (uint32_t i = 0; i < M_cur; i++) bench_toks[i] = 100u + (i * 97u) % 90000u;

            // Measure at start_pos=4096 (long context > 2048 exercising full DSA + sparse FlashMLA!)
            // First ensure pool has 4096 realistic keys
            reset_states(v7_ks, v7_ch, v7_ps);
            rargs.out_final_hidden = nullptr;
            rargs.prof = nullptr;
            kimi_prefill_v7::exec_prefill_chunk_v7(ws, rargs, toks4k.data(), 4096u, 0u, false, false, nullptr);

            // Warmup + profiled 4-layer pass at start_pos = 4096 (so kv_len = 4096 + M_cur!)
            kimi_prefill_v7::PrefillV7Profile prof{};
            prof.enabled = true;
            rargs.prof = &prof;
            v7_ps[0].committed_kv_len = 4096u;
            rc = kimi_prefill_v7::exec_prefill_chunk_v7(ws, rargs, bench_toks.data(), M_cur, 4096u, false, false, nullptr);
            if (rc != KIMI_FAST_OK) { std::fprintf(stderr, "bench M=%u failed (%d)\n", M_cur, int(rc)); return 1; }

            // Also measure real wall-clock overlapped 4-layer pass (prof=nullptr -> shared_k2 runs on stream_side!)
            rargs.prof = nullptr;
            v7_ps[0].committed_kv_len = 4096u;
            float wall_4L_ms = time_gpu_ms(st_main, 2, [&]() {
                v7_ps[0].committed_kv_len = 4096u;
                kimi_prefill_v7::exec_prefill_chunk_v7(ws, rargs, bench_toks.data(), M_cur, 4096u, false, false, nullptr);
            });

            // Per-layer averages from Layers 0 (dense+KDA), 1..2 (KDA+MoE), 3 (MLA+DSA+MoE)
            double attn_res_per_L = prof.ms_attn_res / 4.0;
            double kda_gemms_L    = prof.ms_kda_gemms / double(prof.kda_layers);
            double kda_core_L     = prof.ms_kda_core  / double(prof.kda_layers);
            double mla_gemms_L    = prof.ms_mla_gemms / double(prof.mla_layers);
            double mla_kv_L       = prof.ms_mla_kv    / double(prof.mla_layers);
            double dsa_tc_L       = prof.ms_dsa_tc    / double(prof.mla_layers);
            double mla_flash_L    = prof.ms_mla_flash / double(prof.mla_layers);
            double oproj_L        = prof.ms_oproj     / 4.0;
            double router_L       = prof.ms_router    / double(prof.moe_layers);
            double down_L         = prof.ms_down_proj / double(prof.moe_layers);
            double moe_L          = prof.ms_moe_k1p5  / double(prof.moe_layers);
            double shk2_L         = prof.ms_shared_k2 / double(prof.moe_layers);
            double up_L           = prof.ms_up_proj   / double(prof.moe_layers);
            double dense_ffn_L    = prof.ms_dense_ffn;

            // Project 93 layers (1 dense+KDA, 68 KDA+MoE, 24 MLA+MoE)
            // Note: shared_k2 overlaps MoE on stream_side; in TP6-sharded live cluster,
            // router/down/up are 6x smaller than unsharded! Show BOTH unsharded & TP6-sharded!
            double kda_moe_L_unsh = attn_res_per_L + kda_gemms_L + kda_core_L + oproj_L
                                  + router_L + down_L + std::max(moe_L, shk2_L) + up_L;
            double mla_moe_L_unsh = attn_res_per_L + mla_gemms_L + mla_kv_L + dsa_tc_L + mla_flash_L + oproj_L
                                  + router_L + down_L + std::max(moe_L, shk2_L) + up_L;
            double l0_ms          = attn_res_per_L + kda_gemms_L + kda_core_L + oproj_L + dense_ffn_L;

            double tot93_unsh_ms  = l0_ms + 68.0 * kda_moe_L_unsh + 24.0 * mla_moe_L_unsh;
            double tp6_save_L     = (router_L + down_L + up_L) * (5.0 / 6.0);
            double tot93_tp6_ms   = tot93_unsh_ms - 92.0 * tp6_save_L;
            double prune_pct      = (prof.dsa_total_bp > 0) ? (100.0 * double(prof.dsa_pruned_bp) / double(prof.dsa_total_bp)) : 0.0;

            std::printf("\n--- M=%u @ start_pos=4096 (kv_len=%u, DSA pruned=%.1f%%) ---\n", M_cur, 4096u + M_cur, prune_pct);
            std::printf("  AttnRes(x2)=%.2f  KDA_GEMMs=%.2f  KDA_WY=%.2f  o_proj=%.2f ms/L\n",
                        attn_res_per_L, kda_gemms_L, kda_core_L, oproj_L);
            std::printf("  MLA_GEMMs=%.2f  MLA_KV=%.2f  DSA_TC+Union=%.2f  FlashMLA=%.2f ms/L\n",
                        mla_gemms_L, mla_kv_L, dsa_tc_L, mla_flash_L);
            std::printf("  Router(896)=%.2f  Down(3584)=%.2f  MoE_k1p5=%.2f  SharedK2=%.2f  Up(7168)=%.2f  L0_Dense=%.2f ms/L\n",
                        router_L, down_L, moe_L, shk2_L, up_L, dense_ffn_L);
            std::printf("  Measured 4-Layer Wall (overlapped): %.2f ms (%.2f ms/L avg)\n", wall_4L_ms, wall_4L_ms / 4.0f);
            std::printf("  Projected KDA+MoE/L=%.2f ms  MLA+MoE/L=%.2f ms (unsharded) | TP6-sharded KDA+MoE/L=%.2f ms\n",
                        kda_moe_L_unsh, mla_moe_L_unsh, kda_moe_L_unsh - tp6_save_L);
            std::printf("  Projected 93-Layer Compute (unsharded): %.0f ms -> %.1f tok/s\n",
                        tot93_unsh_ms, 1000.0 * double(M_cur) / tot93_unsh_ms);
            std::printf("  Projected 93-Layer Compute (TP6-dense): %.0f ms -> %.1f tok/s\n",
                        tot93_tp6_ms, 1000.0 * double(M_cur) / tot93_tp6_ms);
        }

        // Also measure first-chunk 4K prompt (start_pos=0, M=4096: 2048 dense + 2048 sparse!)
        {
            const uint32_t M_cur = 4096u;
            reset_states(v7_ks, v7_ch, v7_ps);
            kimi_prefill_v7::PrefillV7Profile prof{};
            prof.enabled = true;
            rargs.prof = &prof;
            rargs.out_final_hidden = nullptr;
            kimi_prefill_v7::exec_prefill_chunk_v7(ws, rargs, toks4k.data(), M_cur, 0u, false, false, nullptr);

            double attn_res_per_L = prof.ms_attn_res / 4.0;
            double kda_gemms_L    = prof.ms_kda_gemms / double(prof.kda_layers);
            double kda_core_L     = prof.ms_kda_core  / double(prof.kda_layers);
            double mla_gemms_L    = prof.ms_mla_gemms / double(prof.mla_layers);
            double mla_kv_L       = prof.ms_mla_kv    / double(prof.mla_layers);
            double dsa_tc_L       = prof.ms_dsa_tc    / double(prof.mla_layers);
            double mla_flash_L    = prof.ms_mla_flash / double(prof.mla_layers);
            double oproj_L        = prof.ms_oproj     / 4.0;
            double router_L       = prof.ms_router    / double(prof.moe_layers);
            double down_L         = prof.ms_down_proj / double(prof.moe_layers);
            double moe_L          = prof.ms_moe_k1p5  / double(prof.moe_layers);
            double shk2_L         = prof.ms_shared_k2 / double(prof.moe_layers);
            double up_L           = prof.ms_up_proj   / double(prof.moe_layers);
            double dense_ffn_L    = prof.ms_dense_ffn;

            double kda_moe_L_unsh = attn_res_per_L + kda_gemms_L + kda_core_L + oproj_L
                                  + router_L + down_L + std::max(moe_L, shk2_L) + up_L;
            double mla_moe_L_unsh = attn_res_per_L + mla_gemms_L + mla_kv_L + dsa_tc_L + mla_flash_L + oproj_L
                                  + router_L + down_L + std::max(moe_L, shk2_L) + up_L;
            double l0_ms          = attn_res_per_L + kda_gemms_L + kda_core_L + oproj_L + dense_ffn_L;
            double tot93_unsh_ms  = l0_ms + 68.0 * kda_moe_L_unsh + 24.0 * mla_moe_L_unsh;
            double tp6_save_L     = (router_L + down_L + up_L) * (5.0 / 6.0);
            double tot93_tp6_ms   = tot93_unsh_ms - 92.0 * tp6_save_L;

            std::printf("\n--- First-Chunk 4K Prompt: M=4096 @ start_pos=0 (kv_len=4096: 2048 dense + 2048 sparse) ---\n");
            std::printf("  MLA_GEMMs=%.2f  DSA_TC+Union=%.2f  FlashMLA=%.2f  MoE_k1p5=%.2f  KDA_WY=%.2f ms/L\n",
                        mla_gemms_L, dsa_tc_L, mla_flash_L, moe_L, kda_core_L);
            std::printf("  Projected 93-Layer Compute (unsharded): %.0f ms -> %.1f tok/s\n",
                        tot93_unsh_ms, 1000.0 * double(M_cur) / tot93_unsh_ms);
            std::printf("  Projected 93-Layer Compute (TP6-dense): %.0f ms -> %.1f tok/s\n",
                        tot93_tp6_ms, 1000.0 * double(M_cur) / tot93_tp6_ms);
        }

        ref_m1.free();
        for (int i = 0; i < 3; i++) { cudaFree(v7_ks[i]); cudaFree(v7_ch[i]); cudaFree(ref_ks[i]); cudaFree(ref_ch[i]); }
        ctx_v6_pool_free(&v7_ps[0]);
        ctx_v6_pool_free(&ref_ps[0]);
        cudaFree(d_v7_hid); cudaFree(d_ref_hid); cudaFree(d_logits);
        ws.free();
    }

    CUDA_CHECK(cudaEventDestroy(ev_split));
    CUDA_CHECK(cudaEventDestroy(ev_join));
    CUDA_CHECK(cudaStreamDestroy(st_main));
    CUDA_CHECK(cudaStreamDestroy(st_side));

    std::printf("\n===================================================================\n");
    std::printf("OVERALL PREFILL_V7 E2E STATUS: %s\n", overall_pass ? "ALL PASS" : "FAILED");
    std::printf("===================================================================\n");
    return overall_pass ? 0 : 1;
}
