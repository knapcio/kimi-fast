// kda_mla_v5.cuh — Register-Resident Chronological KDA Prefill + Coalesced W_uv MLA
// Strictly BITWISE IDENTICAL (0 ULP) to sequential token-by-token KDA decode and strided W_uv MLA.
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include "../include/kimi_fast.h"

namespace kimi_v5 {

// Bounded scratch for chronological KDA prefill (sub-chunked at KDA_PF_MAX_SUB = 512 tokens -> ~20 MiB total)
static constexpr uint32_t KDA_PF_MAX_SUB = 512u;

struct KdaPrefillScratch {
    float* q_prep    = nullptr;  // [KDA_PF_MAX_SUB, 2048]
    float* k_prep    = nullptr;  // [KDA_PF_MAX_SUB, 2048]
    float* v_prep    = nullptr;  // [KDA_PF_MAX_SUB, 2048]
    float* dec_prep  = nullptr;  // [KDA_PF_MAX_SUB, 2048]
    float* rate_prep = nullptr;  // [KDA_PF_MAX_SUB, 16]
    float* y_tmp     = nullptr;  // [KDA_PF_MAX_SUB, 2048]

    static size_t total_bytes() {
        return size_t(KDA_PF_MAX_SUB) * (5ull * KIMI_KDA_OUT_TP6 + KIMI_HEADS_TP6) * sizeof(float);
    }
    bool alloc();
    void free();
};

// Register-resident chronological KDA prefill for arbitrary M >= 1 (e.g. M = 128..3072).
// Updates conv_hist_{q,k,v} [3, 2048] and kda_state [16, 128, 128] in-place to exact post-M state,
// and emits out_bf16 [M, 2048] (+ optional out_fp8 [M, 2048] and out_fp8_scales [M, 64]).
// Bitwise identical to running kimi_kda_fused_decode_kernel sequentially for r = 0..M-1!
void launch_kda_prefill_chronological(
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
    const KdaPrefillScratch& scratch,
    cudaStream_t stream);

// Exact byte permutation of W_uv from kv_b_w[16, 256, 512] (rows 128..255) into coalesced layout:
//   wuv_packed[head=16][latent_pair=256][out_ch=128] of __nv_bfloat162 (2,097,152 B exact!)
void pack_wuv_coalesced_host(
    const __nv_bfloat16* kv_b_w_host,      // [16, 256, 512]
    __nv_bfloat162* wuv_packed_host);      // [16, 256, 128]

void launch_pack_wuv_coalesced(
    const __nv_bfloat16* kv_b_w,           // [16, 256, 512] on device
    __nv_bfloat162* wuv_packed,            // [16, 256, 128] on device
    cudaStream_t stream);

// Coalesced MLA V-unabsorb * sigmoid(g) (+ optional fused MXFP8 act_quant).
// Supports BOTH decode (M=1..16) and tiled prefill (M=17..3072, BM=8 token reuse) with 0-ULP parity!
void launch_mla_unabsorb_v_coalesced(
    const __nv_bfloat16* out_latent,       // [M, 16, 512]
    const __nv_bfloat162* wuv_packed,      // [16, 256, 128]
    const __nv_bfloat16* g_raw,            // [M, 2048]
    __nv_bfloat16* out_bf16,               // [M, 2048] or nullptr
    uint8_t* out_q,                        // [M, 2048] or nullptr
    uint8_t* out_s,                        // [M, 64] or nullptr
    uint32_t M,
    cudaStream_t stream);

}  // namespace kimi_v5
