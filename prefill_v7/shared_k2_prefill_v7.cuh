// shared_k2_prefill_v7.cuh — Wave 1+ Prefill Acceleration Kernels (sm_121a, 0 B spills):
//   1. Fast DEV-staged 2-CTA/SM bm=64 Trellis K2=4 Shared MLP Prefill (32-tile slabs, 0-inner-barrier epilogue)
//   2. Fused DEV-staged 64x160 3-Stage BF16 TC Router + Warp-Shuffle Top-16 (~2.9x faster, id_diff=0!)
//   3. Fast GPU Sparse-Union + Per-Query uint64_t Bitmask Builder for Unabsorbed FlashMLA (up to 1M ctx!)
#pragma once

#include "../include/kimi_fast.h"
#include "../include/kimi_kernels.cuh"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace kimi_v7 {

// ============================================================================
// 1. Batched bm=64 Trellis K2=4 Shared MLP Prefill (77.5 MiB reusable scratch)
// ============================================================================
static constexpr uint32_t SHK2_BM          = 64u;
static constexpr uint32_t SHK2_BATCH_TILES = 32u;  // 2048 tokens/slab -> ONLY 2 slabs @ M=4096 (0-tail 256-CTA waves!)

struct SharedK2PrefillScratch {
    uint32_t* xpre_gate   = nullptr;   // [32, 56, 4096] uint32 (28.0 MiB)
    uint32_t* xpre_up     = nullptr;   // [32, 56, 4096] uint32 (28.0 MiB)
    float*    gate_raw    = nullptr;   // [32, 64, 1024] float  ( 8.0 MiB)
    uint32_t* down_btab   = nullptr;   // [32, 8,  4096] uint32 ( 4.0 MiB)
    uint8_t*  w_stage     = nullptr;   // 5.30 MiB DEV L2-cached staging for (gate, up, down, scales)
    size_t    total_bytes = 0u;

    bool alloc();
    void free();
};

bool launch_shared_k2_prefill_v7(
    const __nv_bfloat16* x_ffn,      // [M, 7168] BF16
    const uint8_t* gate_k2,          // [8, 56, 4096] B
    const uint8_t* up_k2,            // [8, 56, 4096] B
    const uint8_t* down_k2,          // [56, 8, 4096] B
    const __half* scales_f16,        // [24576] F16: gate_su/sv, up_su/sv, down_su/sv
    float* out_f32,                  // [M, 7168] FP32
    uint32_t M,
    SharedK2PrefillScratch& sc,
    cudaStream_t stream);

// Prefill-only replicated shared MLP: same kernels as launch_shared_k2_prefill_v7 for one TP6 shard, but the
// down epilogue folds into acc_f32 (first_shard: acc = 0.f + p; otherwise acc = acc + p, both _rn). Calling
// it for shards 0..5 in rank order on a row owner's rows yields exactly the comm_v5 owner reduce of the six
// TP6 partials, (((((0 + p0) + p1) + p2) + p3) + p4) + p5, with no shared FFN traffic on the wire.
bool launch_shared_k2_prefill_v7_fold(
    const __nv_bfloat16* x_ffn,      // [M, 7168] BF16 (owner rows)
    const uint8_t* gate_k2,          // shard r [8, 56, 4096] B
    const uint8_t* up_k2,            // shard r [8, 56, 4096] B
    const uint8_t* down_k2,          // shard r [56, 8, 4096] B
    const __half* scales_f16,        // shard r [24576] F16
    float* acc_f32,                  // [M, 7168] FP32 running fold
    uint32_t M,
    bool first_shard,
    SharedK2PrefillScratch& sc,
    cudaStream_t stream);

// ============================================================================
// 2. BF16 Tensor-Core Router Prefill GEMM + Exact FP32 Top-16 (Full & TP6-Local)
// ============================================================================
// Full 896-expert router (unsharded mode): writes topk_ids[M, 16] and unit-sum topk_gates[M, 16]
bool launch_router_bf16_tc_prefill_v7(
    const __nv_bfloat16* x,          // [M, 7168] BF16
    const __nv_bfloat16* w_router,   // [num_experts, 7168] BF16
    const float* bias,               // [num_experts] FP32
    uint32_t* out_ids,               // [M, 16]
    float* out_gates,                // [M, 16]
    float* d_logits_scratch,         // [M, 896] FP32
    uint32_t M,
    uint32_t num_experts,
    cudaStream_t stream);

// TP6-sharded local router (150 or 148 local experts): writes local RouterCand[M, 16]
bool launch_router_bf16_tc_local_prefill_v7(
    const __nv_bfloat16* x,          // [M, 7168] BF16
    const __nv_bfloat16* w_router,   // [router_count, 7168] BF16
    const float* bias,               // [router_count] FP32
    uint32_t router_offset,
    uint32_t router_count,
    kimi::RouterCand* out_cands,     // [M, 16]
    float* d_logits_scratch,         // [M, 896] FP32
    uint32_t M,
    cudaStream_t stream);

// Prefill-only replicated router: every TP shard's local candidates for the same rows in one launch
// (shard s -> out_cands[s, M, 16]), computed by the same per-tile code as the single-shard launcher.
struct RouterShardsV7 {
    const __nv_bfloat16* w[KIMI_TP_RANKS];       // [count[s], 7168] BF16
    const float*         bias[KIMI_TP_RANKS];    // [count[s]] FP32
    uint32_t             offset[KIMI_TP_RANKS];  // first global expert id of shard s
    uint32_t             count[KIMI_TP_RANKS];   // experts in shard s (<= 256)
};

bool launch_router_bf16_tc_local_multi_prefill_v7(
    const __nv_bfloat16* x,          // [M, 7168] BF16
    const RouterShardsV7& shards,
    uint32_t n_shards,               // <= KIMI_TP_RANKS
    kimi::RouterCand* out_cands,     // [n_shards, M, 16]
    float* d_logits_scratch,         // [M, 896] FP32 (per-shard fallback path only)
    uint32_t M,
    cudaStream_t stream);

// ============================================================================
// 3. Fast GPU Sparse-Union + Per-Query uint64_t Bitmask Builder (MLA+DSA)
// ============================================================================
struct MlaSparseUnionScratch {
    uint32_t max_kv_len     = 0u;
    size_t   max_mask_u64   = 0u;         // adaptive mask capacity (e.g. 1M uint64 = 8 MiB!)
    size_t   total_bytes    = 0u;

    uint32_t* d_word_bitmap   = nullptr;  // [ceil(max_kv_len / 32)]
    uint32_t* d_block_counts  = nullptr;  // [ceil(num_words / 1024)]
    uint32_t* d_block_offsets = nullptr;  // [ceil(num_words / 1024)]
    uint32_t* d_num_active    = nullptr;  // [1]
    uint32_t* d_pos_to_uidx   = nullptr;  // [max_kv_len]
    uint32_t* d_active_keys   = nullptr;  // [max_kv_len]
    uint64_t* d_active_mask   = nullptr;  // [max_mask_u64] (M_slab * mask_words <= max_mask_u64)
    uint32_t* h_num_active    = nullptr;  // pinned host scalar [1]

    bool alloc(uint32_t max_kv_len, size_t max_mask_u64 = 1024ull * 1024ull);
    void free();
};

// Builds sorted ascending d_active_keys[0..*out_num_active-1] and per-query membership bitmap
// d_active_mask[M_slab, ceil(U/64)] from DSA topk_pos[M_slab, keep_k].
// Synchronizes on `stream` ONLY to return `*out_num_active` (4-byte pinned D2H).
// If `max_active_cap > 0` and `*out_num_active > max_active_cap`, returns true early without
// building d_active_mask so callers can auto-halve M_slab cleanly.
bool launch_build_mla_sparse_union_v7(
    const uint32_t* d_topk_pos,      // [M_slab, keep_k] (invalid slots = 0xFFFFFFFFu)
    uint32_t M_slab,
    uint32_t keep_k,
    uint32_t kv_len,
    MlaSparseUnionScratch& sc,
    uint32_t* out_num_active,
    cudaStream_t stream,
    uint32_t max_active_cap = 0u);

}  // namespace kimi_v7
