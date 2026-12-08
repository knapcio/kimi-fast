// flash_mla_unabsorbed_v7.cuh — Unabsorbed 256-Key L2-Tiled FlashMLA Prefill (sm_121a)
// On-the-fly 256-key L2-resident kv_b BF16 TC expansion (K_nope[128] || V[128] <= 2.0 MiB)
// + 64x64 BF16 Tensor-Core FlashAttention with warp-register online softmax & fused gate/quant.
// Strictly lossless parity against Kimi-K3.1-Pro Layer 3 MLA FP32 reference, 0 B spills.
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace kimi_v7 {

static constexpr uint32_t MLA_V7_HEADS      = 16u;
static constexpr uint32_t MLA_V7_NOPE_DIM   = 128u;
static constexpr uint32_t MLA_V7_ROPE_DIM   = 64u;
static constexpr uint32_t MLA_V7_Q_DIM      = 192u;  // 128 nope + 64 rope
static constexpr uint32_t MLA_V7_KV_LATENT  = 512u;
static constexpr uint32_t MLA_V7_KV_STRIDE  = 576u;  // 512 latent + 64 rope
static constexpr uint32_t MLA_V7_V_DIM      = 128u;
static constexpr uint32_t MLA_V7_TILE_KEYS  = 256u;  // 256-key L2-tiled expansion
static constexpr uint32_t MLA_V7_BQ         = 64u;
static constexpr uint32_t MLA_V7_BK         = 64u;
static constexpr float    MLA_V7_SCALE      = 0.07216878364870323f;  // 1 / sqrt(192)

struct FlashMlaV7Scratch {
    uint32_t max_m          = 0u;
    uint32_t max_hgrp       = 0u;    // <= 16 (typically 16 for M<=1536, 4 for M<=4224)
    size_t   total_bytes    = 0u;

    // 256-key L2-resident expanded KV buffers (<= 2.03 MiB total!)
    __nv_bfloat16* d_exp_k  = nullptr;  // [max_hgrp, 256, 128] BF16
    __nv_bfloat16* d_exp_v  = nullptr;  // [max_hgrp, 256, 128] BF16
    __nv_bfloat16* d_exp_kr = nullptr;  // [256, 64] BF16

    // L2-resident running FlashAttention state for active head group (<= 8.7 MiB!)
    float* d_o_acc          = nullptr;  // [max_hgrp, max_m, 128] FP32
    float* d_m_row          = nullptr;  // [max_hgrp, max_m] FP32
    float* d_l_row          = nullptr;  // [max_hgrp, max_m] FP32
};

// Allocate / free reusable scratch (choose max_hgrp=16 for M<=1536 or 8/4 for large M)
bool alloc_flash_mla_v7_scratch(FlashMlaV7Scratch& sc, uint32_t max_m, uint32_t max_hgrp = 16u);
void free_flash_mla_v7_scratch(FlashMlaV7Scratch& sc);

// Full unabsorbed 256-key L2-tiled FlashMLA prefill + fused sigmoid(g_raw) + optional MXFP8 quant.
// Inputs:
//   q_b_out:         [M, 16, 192] BF16 (128 q_nope || 64 q_rope per head)
//   kv_cache:        [kv_len, 576] BF16 (512 c_kv || 64 k_rope)
//   kv_b_bf16:       [16, wuk_stride_rows, 512] BF16 (wuk_stride_rows=256: rows 0..127=W_uk, 128..255=W_uv;
//                    wuk_stride_rows=128 (pack_v6): rows 0..127=W_uk, and W_uv comes from wuv_packed!)
//   wuv_packed:      optional [16, 256, 128] bf16x2 (required when wuk_stride_rows == 128)
//   g_raw:           [M, 2048] BF16 (nullable -> skip sigmoid gate if nullptr)
//   active_keys:     optional [num_active_keys] sorted ascending logical positions for sparse DSA union;
//                    if nullptr, attends causally to [0 .. kv_len-1].
//   active_key_mask: optional [M, ceil(num_active_keys / 64)] per-query membership bitset over active_keys!
//                    Bit (k & 63) of word (k >> 6) = 1 iff query q selected active_keys[k] in its Top-K.
//                    If nullptr when active_keys != nullptr, every active_key with pos <= q_pos is eligible.
//                    Queries with 0 eligible causal/member keys always emit canonical zero outputs!
//                    Env toggle KIMI_PF_MLA_MASK_SKIP (opt-in, default 0) enables 100% bit-exact 256-key CTA-skip
//                    and 64-key sub-step skip whenever all queries in a 64-query block have zero mask bits.
//   kv_is_compact_active: if true (requires active_keys != nullptr), kv_cache is stored compactly
//                    as [num_active_keys, 576] BF16 in exact active_keys[0..num_active_keys-1] order
//                    (tile expander reads kv_cache[k] directly while causal mask compares active_keys[k] <= q_pos).
// Outputs:
//   out_bf16:        [M, 2048] BF16 (nullable if only quantizing)
//   out_q/out_s:     optional MXFP8 [M, 2048] / [M, 64]
bool launch_flash_mla_unabsorbed_v7(
    const __nv_bfloat16* q_b_out,
    const __nv_bfloat16* kv_cache,
    const __nv_bfloat16* kv_b_bf16,
    const __nv_bfloat16* g_raw,
    const uint32_t* active_keys,
    uint32_t num_active_keys,
    uint32_t q_start_pos,
    uint32_t M,
    uint32_t kv_len,
    __nv_bfloat16* out_bf16,
    uint8_t* out_q,
    uint8_t* out_s,
    FlashMlaV7Scratch& sc,
    cudaStream_t stream,
    const uint64_t* active_key_mask = nullptr,
    uint32_t wuk_stride_rows = 256u,
    const __nv_bfloat162* wuv_packed = nullptr,
    bool kv_is_compact_active = false);

}  // namespace kimi_v7
