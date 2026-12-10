#pragma once
// moe_prefill_full.cuh — Complete Production-Ready bm=64 Trellis k1p5 MoE Prefill Pipeline
//
// Hybrid Reused-WHT + Dual-OB Down + Active-Token Batch-Invariant Scatter (~63 MiB Scratch):
//   1. Deterministic 8-warp token->expert grouping + hot-expert (>64 rows) multi-tile overflow
//      (skips invalid expert IDs >= 896).
//   2. Separate exact gate_su & up_su expert-scale WHT128 prep computed ONCE per tile and
//      reused 4x across all 4 FC1 output blocks (no redundant WHT128!).
//   3. Complete bm=64 double-buffered FC1 Gate + Fused Up/WHT/SiTU/down_su/WHT -> down_pre_btab.
//   4. DUAL-OB Complete bm=64 Down GEMM (256 cols/CTA -> halves down_pre_btab reads!).
//   5. Active-token bitmask + Batch-Invariant Deterministic FP32 Scatter-Reduce:
//      sums each token's active experts in strict ascending expert_id order (100% deterministic
//      and invariant to MOE_PF_BATCH_TILES!).
//
// Alignment & Lifetime Contract:
//   - x_latent: 8-byte aligned; moe_blobs: 16-byte aligned; out_f32: 16-byte aligned.
//   - MoePrefillScratch is stream-exclusive until the stream completes.

#include "../include/kimi_fast.h"
#include "../include/kimi_moe_compact_scales.h"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstddef>

namespace kimi_v5 {

static constexpr uint32_t MOE_PF_BM          = 64u;
static constexpr uint32_t MOE_PF_MAX_M       = 4096u;
static constexpr uint32_t MOE_PF_MAX_PAIRS   = MOE_PF_MAX_M * KIMI_TOP_K;              // 65,536
static constexpr uint32_t MOE_PF_MAX_TILES   = KIMI_EXPERTS + MOE_PF_MAX_PAIRS / 64u + 16u;  // 1,936
static constexpr uint32_t MOE_PF_BATCH_TILES = 64u;  // 64 tiles -> 124.8 MiB bounded scratch, max SM wave fill!

struct MoePrefillTile {
    uint32_t expert_id;
    uint32_t start_off;
    uint32_t nr;
};

struct MoePrefillScratch {
    uint32_t*       sorted_tok    = nullptr;
    float*          sorted_gate   = nullptr;
    uint32_t*       pair_loc      = nullptr;
    MoePrefillTile* tiles         = nullptr;
    uint32_t*       d_num_tiles   = nullptr;
    uint32_t*       batch_toks    = nullptr;
    uint32_t*       d_n_active    = nullptr;
    uint32_t*       xpre_gate     = nullptr;  // [32, 28, 4096]  (14.00 MiB)
    uint32_t*       xpre_up       = nullptr;  // [32, 28, 4096]  (14.00 MiB)
    float*          gate_raw      = nullptr;  // [32, 64, 512]   ( 4.00 MiB)
    uint32_t*       down_pre_btab = nullptr;  // [32,  4, 4096]  ( 2.00 MiB)
    float*          tile_out      = nullptr;  // [32, 64, 3584]  (29.36 MiB)

    static size_t total_bytes();
    bool alloc();
    void free();
};

bool launch_moe_prefill_full(
    const __nv_bfloat16* x_latent,
    const uint32_t* topk_ids,
    const float* topk_gates,
    const uint8_t* moe_blobs,
    float* out_f32,
    uint32_t M,
    MoePrefillScratch& sc,
    cudaStream_t stream = nullptr,
    uint32_t* out_num_tiles = nullptr,
    kimi::MoeLayout layout = kimi::MoeLayout::Full,
    cudaEvent_t grouped = nullptr);  // optional timing boundary after expert grouping

}  // namespace kimi_v5
