// kimi_ctx_v6.h — Exact Kimi-K3.1-Pro Causal Top-2048 DSA Indexer (Replicated +
// 6-Way Token-Page Sharded 1M Context + Certified Lossless Sub-Page Pruning) &
// Node-Staged Tree-Causal Paged MLA Attention + Accepted-Path Commit.
//
// Target: NVIDIA GB10 (sm_121a), 0 register spills / 0 stack frame.
// Zero-conflict standalone library: ctx/libkimi_ctx_v6.a
#pragma once

#include "../include/kimi_fast.h"
#include "../include/kimi_turbo_tc.h"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// ============================================================================
// Architecture & Paging Constants
// ============================================================================
#define CTX_V6_PAGE_SHIFT       8u
#define CTX_V6_PAGE_TOKENS      256u                    // 256 tokens/page (power of 2)
#define CTX_V6_PAGE_MASK        (CTX_V6_PAGE_TOKENS - 1u)
#define CTX_V6_MLA_DIM          (KIMI_KV_LATENT + KIMI_ROPE_DIM)  // 576 BF16
#define CTX_V6_DSA_DIM          KIMI_IDX_DIM            // 128 BF16
#define CTX_V6_DSA_HEADS        KIMI_IDX_HEADS          // 32
#define CTX_V6_DSA_KEEP         KIMI_IDX_KEEP           // 2048
#define CTX_V6_MAX_M            KIMI_MAX_DECODE_M       // 16
#define CTX_V6_MAX_TREE_M       CTX_V6_MAX_M            // 16
#define CTX_V6_MAX_SPLITS       16u
#define CTX_V6_MAX_RANKS        KIMI_TP_RANKS           // 6

// Tag bit in packed key slots: bit 31 = 1 indicates speculative staged node (slot & 0xF)
#define CTX_V6_STAGED_BIT       0x80000000u
#define CTX_V6_INVALID_SLOT     0xFFFFFFFFu

// Certified DSA pruning granularity: 64-token sub-pages (4 per 256-token page).
#define CTX_V6_SUB_SHIFT        6u
#define CTX_V6_SUB_TOKENS       64u
#define CTX_V6_SUBS_PER_PAGE    (CTX_V6_PAGE_TOKENS / CTX_V6_SUB_TOKENS)  // 4

// Certified per-page key bounds (1544 B/page -> only 24.6 MiB/rank at 1M sharded!)
// Exact coordinate box [k_min, k_max] + L2 ball (center, radius). The page box is also the
// decode frame of the 4 CtxV6SubBounds of the same page.
typedef struct alignas(16) CtxV6PageBounds {
    float    k_min[CTX_V6_DSA_DIM];   // Exact coordinate minimum across valid keys
    float    k_max[CTX_V6_DSA_DIM];   // Exact coordinate maximum across valid keys
    float    center[CTX_V6_DSA_DIM];  // Page mean key vector
    float    radius;                  // Conservative max_i ||k_i - center||_2 * (1 + 1e-4)
    uint32_t valid_count;             // Number of committed keys in this page (0..256)
} CtxV6PageBounds;

// Certified per-sub-page (64-token) key bounds, 400 B/sub-page = 1600 B/page.
// Coordinates are 8-bit codes inside the owning page box: dec(c) = fmaf(c, step, k_min) with
// step = (k_max - k_min) / 255 rounded up. The builder verifies every code against the exact
// device decode, so dec(lo_code) <= every key coordinate <= dec(hi_code) holds bit-for-bit.
// The ball is centered at dec(c_code) and radius is a rounded-up max ||k_i - dec(c)||_2.
// Pruning uses min(box_ub, ball_ub) per head with conservative FP32 slack.
typedef struct alignas(16) CtxV6SubBounds {
    uint8_t  lo_code[CTX_V6_DSA_DIM]; // Conservative (floor) coordinate minimum code
    uint8_t  hi_code[CTX_V6_DSA_DIM]; // Conservative (ceil) coordinate maximum code
    uint8_t  c_code[CTX_V6_DSA_DIM];  // Ball center code (any point is valid)
    float    radius;                  // Rounded-up ball radius; +INF => non-finite key (never pruned)
    uint32_t valid_count;             // Number of committed keys in this sub-page (0..64)
    uint32_t reserved[2];             // Zero
} CtxV6SubBounds;

// Configuration for one MLA+DSA layer's paged KV pool
typedef struct CtxV6PoolConfig {
    uint32_t max_context;     // Max logical sequence length (e.g., 8192, 65536, 262144, 1048576)
    uint32_t rank;            // 0 .. world_size - 1
    uint32_t world_size;      // 1 = replicated, 6 = 6-way token-page sharded (5.5 GiB/rank @ 1M!)
    uint32_t enable_bounds;   // 1 = allocate & maintain certified per-page bounds
} CtxV6PoolConfig;

// Per-layer paged MLA + DSA KV pool (explicit bounds, zero silent clamping!)
typedef struct CtxV6LayerPool {
    CtxV6PoolConfig cfg;
    uint32_t max_logical_pages;  // ceil(max_context / 256)
    uint32_t max_local_pages;    // ceil(max_logical_pages / world_size)
    uint32_t committed_kv_len;   // Current committed logical sequence length (0..max_context)
    uint32_t staged_count;       // Valid staged node count ready for commit (min of MLA & DSA)
    uint32_t staged_mla_count;   // Nodes staged by last ctx_v6_mla_stage_kv (0..CTX_V6_MAX_TREE_M)
    uint32_t staged_dsa_count;   // Nodes staged by last ctx_v6_dsa_stage_keys (0..CTX_V6_MAX_TREE_M)

    // Physical slabs owned by this rank
    __nv_bfloat16*   d_mla_pages;    // [max_local_pages, 256, 576] BF16 (or strided via mla_page_stride_elems)
    __nv_bfloat16*   d_dsa_pages;    // [max_local_pages, 256, 128] BF16
    CtxV6PageBounds* d_page_bounds;  // [max_local_pages] (nullable if enable_bounds == 0)
    uint64_t         mla_page_stride_elems; // 0 => default contiguous (256 * 576 BF16); >0 => custom layer stride!

    // Logical -> local physical page table (stable address for CUDA graphs!)
    // Entry is local physical page index if owned by this rank, else CTX_V6_INVALID_SLOT.
    uint32_t*        d_page_table;   // [max_logical_pages]
    // Compact list of owned logical page indices for fast local DSA page iteration
    uint32_t*        d_owned_pages;  // [max_local_pages]

    // Dedicated per-node speculative staging slots (M <= 16 — NEVER overwrites siblings!)
    __nv_bfloat16*   d_stage_mla;    // [16, 576] BF16
    __nv_bfloat16*   d_stage_dsa;    // [16, 128] BF16

    // Certified DSA page bounds validity flag (0 if any commit skipped bounds rebuild)
    uint32_t         bounds_valid;

    // Certified 64-token sub-page bounds (maintained together with d_page_bounds)
    CtxV6SubBounds*  d_sub_bounds;   // [max_local_pages * 4] (nullable if enable_bounds == 0)
} CtxV6LayerPool;

// Reusable device scratch buffers for Exact DSA Top-2048 + Certified Pruning
typedef struct CtxV6DsaScratch {
    uint32_t max_local_keys;     // max_local_pages * 256 + CTX_V6_MAX_M
    uint32_t max_local_pages;
    uint32_t max_m;              // up to CTX_V6_MAX_M (16)

    // Scored key arrays: [max_m, max_local_keys]
    float*    d_scores;          // Exact FP32 DSA scores
    uint32_t* d_logical_pos;     // Exact logical pos for deterministic tie-break
    uint32_t* d_phys_slots;      // Physical slot (logical_pos OR CTX_V6_STAGED_BIT | node)

    // Certified sub-page pruning buffers: [max_m, max_local_pages * 4] (64-token sub-pages)
    float*    d_page_ub;         // Certified FP32 upper bound U(S) per local sub-page
    uint32_t* d_page_order;      // [max_m, max_local_pages * 4 + 1] compact scoring work list
    uint32_t* d_page_flags;      // 1 = seed, 2 = must score, 0 = certified pruned / empty
    uint32_t* d_pruned_count;    // [max_m] wave-2 (survivor) work-list length
    uint32_t* d_active_count;    // [max_m] wave-1 (seed + staged) work-list length
    float*    d_seed_tau;        // [max_m] threshold tau_2048 from seed wave

    // 3-pass Exact 32-bit FP32 Radix-Bucket Top-2048 scratch (ZERO bit truncation!)
    uint32_t* d_hist1;           // [max_m, 2048] bits 31..21
    uint32_t* d_hist2;           // [max_m, 2048] bits 20..10
    uint32_t* d_hist3;           // [max_m, 1024] bits 9..0
    uint32_t* d_pivot_u;         // [max_m] exact 32-bit ordered threshold u_thresh
    uint32_t* d_cnt_gt;          // [max_m] count strictly > u_thresh
    uint32_t* d_gt_write;        // [max_m] atomic write cursor for > u_thresh
    uint32_t* d_eq_per_blk;      // [max_m, max_local_pages * 4 + 1] exact tie counts per sub-page
    uint32_t* d_eq_prefix;       // [max_m, max_local_pages * 4 + 1] exclusive scan of tie counts

    // [max_m, 32] (unused: query norms are computed inside the sub-page bound kernel)
    float*    d_q_norms;

    // 6-rank global Top-2048 merge staging: [max_m, 6, 2048]
    float*    d_merge_scores;
    uint32_t* d_merge_pos;
    uint32_t* d_merge_slots;
} CtxV6DsaScratch;

// Reusable device scratch for Dynamic Split-K Tree-Causal MLA Attention
typedef struct CtxV6MlaScratch {
    uint32_t max_m;
    float*   d_partial_acc;      // [max_m, CTX_V6_MAX_SPLITS, 16, 512]
    float*   d_partial_ml;       // [max_m, CTX_V6_MAX_SPLITS, 16, 2]
} CtxV6MlaScratch;

// Scratch reserved for the 24 packed heads of the five-rank target attention.
typedef struct CtxV6MlaScratchTp5 {
    CtxV6MlaScratch storage;
} CtxV6MlaScratchTp5;

// A BF16 output batch uses eight splits when it fits the scratch or has enough keys to
// justify chunking. Gathered waves inherit this choice from the full paged batch.
static inline CtxV6MlaScratch* ctx_v6_batched_latent_scratch(
    CtxV6MlaScratch* scratch, uint32_t batch_rows, uint32_t max_eff_keys) {
    return scratch && scratch->max_m && (scratch->max_m >= batch_rows || max_eff_keys >= 2048u)
               ? scratch : NULL;
}

// Diagnostic statistics from a certified DSA pruning run
typedef struct CtxV6DsaStats {
    uint32_t total_pages;        // Committed local pages
    uint32_t scored_pages;       // Mean per row: pages with >= 1 scored sub-page
    uint32_t pruned_pages;       // Mean per row: pages whose sub-pages were all pruned
    float    prune_ratio;        // pruned_subpages / total_subpages (fraction of key blocks skipped)
    uint32_t total_subpages;     // Non-empty committed local 64-token sub-pages
    uint32_t pruned_subpages;    // Mean per row: certified-pruned non-empty sub-pages
} CtxV6DsaStats;

// ============================================================================
// 1. Lifecycle & Capacity Management (Explicit Bounds — Zero Silent Clamping!)
// ============================================================================
KimiFastStatus ctx_v6_pool_init(const CtxV6PoolConfig* cfg, CtxV6LayerPool* out_pool);
void           ctx_v6_pool_free(CtxV6LayerPool* pool);
KimiFastStatus ctx_v6_pool_reset(CtxV6LayerPool* pool);

KimiFastStatus ctx_v6_dsa_scratch_init(uint32_t max_local_pages, uint32_t max_m,
                                       CtxV6DsaScratch* out_scratch);
void           ctx_v6_dsa_scratch_free(CtxV6DsaScratch* scratch);

KimiFastStatus ctx_v6_mla_scratch_init(uint32_t max_m, CtxV6MlaScratch* out_scratch);
void           ctx_v6_mla_scratch_free(CtxV6MlaScratch* scratch);
KimiFastStatus ctx_v6_mla_scratch_init_tp5(uint32_t max_m, CtxV6MlaScratchTp5* out_scratch);
void           ctx_v6_mla_scratch_free_tp5(CtxV6MlaScratchTp5* scratch);

// Explicit capacity admission check — returns KIMI_FAST_ERR_OOM if new_len > max_context.
static inline KimiFastStatus ctx_v6_check_capacity(const CtxV6LayerPool* pool, uint32_t add_tokens) {
    if (!pool) return KIMI_FAST_ERR_INVALID_ARG;
    if (add_tokens > pool->cfg.max_context ||
        pool->committed_kv_len > pool->cfg.max_context - add_tokens) {
        return KIMI_FAST_ERR_OOM;
    }
    return KIMI_FAST_OK;
}

// ============================================================================
// 2. Kimi-K3.1-Pro DSA Indexer
// ============================================================================

// Computes exact centered affine index keys (LayerNorm):
//   k_idx = rms_norm(center(k_proj), k_norm_w, eps=1e-5) + k_norm_b
// and writes [M, 128] BF16 into pool->d_stage_dsa[0..M-1].
KimiFastStatus ctx_v6_dsa_stage_keys(
    CtxV6LayerPool* pool,
    const __nv_bfloat16* d_k_proj,    // [M, 128] BF16 (output of h @ indexer.wk)
    const __nv_bfloat16* d_k_norm_w,  // [128] BF16 (indexer.k_norm.weight)
    const __nv_bfloat16* d_k_norm_b,  // [128] BF16 (indexer.k_norm.bias)
    uint32_t M,
    cudaStream_t stream);

// Bulk-ingests committed DSA index keys [num_tokens, 128] BF16 starting at logical pos
// `start_pos` (already normalized) into this rank's owned pages and computes certified
// per-page bounds (k_min, k_max, center, radius) + sub-page bounds. Rejects out-of-bounds cleanly!
KimiFastStatus ctx_v6_dsa_ingest_committed(
    CtxV6LayerPool* pool,
    const __nv_bfloat16* d_k_idx,     // [num_tokens, 128] BF16
    uint32_t start_pos,
    uint32_t num_tokens,
    cudaStream_t stream);

// Recomputes exact certified per-page and per-sub-page bounds for all committed owned pages.
KimiFastStatus ctx_v6_dsa_rebuild_bounds(
    CtxV6LayerPool* pool,
    uint32_t committed_kv_len,
    cudaStream_t stream);

// Exact Kimi-K3.1-Pro Causal / Tree-Causal Top-2048 DSA Indexer (Exhaustive OR Certified Pruned!)
//   - When committed_kv_len + popcount(ancestor_mask[r]) <= keep_k (2048) AND world_size == 1:
//     identity fast path (ZERO scoring!) writing exact committed + staged ancestor slots.
//   - Otherwise: computes exact FP32 weighted-ReLU scores across all 32 heads, runs 3-pass
//     exact 32-bit FP32 radix-bucket Top-2048 (ZERO mantissa truncation, deterministic pos tie-break),
//     outputting sorted (score DESC, logical_pos ASC):
//       out_topk_slots[M, keep_k]  : physical slot (logical_pos OR CTX_V6_STAGED_BIT | node)
//       out_topk_pos[M, keep_k]    : exact logical pos (committed pos OR committed_kv_len + depth[node])
//       out_topk_scores[M, keep_k] : exact FP32 DSA score
//       out_topk_counts[M]         : number of valid entries written (<= keep_k)
//   - If `enable_certified_pruning != 0` and the pool has valid page + sub-page bounds:
//     scores the top sub-pages by certified upper bound U(S) first (seed wave), derives the exact
//     seed threshold tau, then skips every 64-token sub-page with U(S) < tau (lossless, 0-diff).
KimiFastStatus ctx_v6_dsa_select_topk(
    const CtxV6LayerPool* pool,
    CtxV6DsaScratch* scratch,
    const __nv_bfloat16* d_q_idx,       // [M, 32, 128] BF16 (output of qr @ indexer.wq_b)
    const __nv_bfloat16* d_head_w_bf16, // [M, 32] BF16 (output of h @ indexer.weights_proj) — OR nullptr
    const float*         d_head_w_f32,  // [M, 32] FP32 — used if d_head_w_bf16 == nullptr
    const uint32_t*      d_ancestor_mask, // [M] bitmask of speculative ancestors (nullptr => causal 0..r)
    const uint32_t*      d_node_depths,   // [M] tree depth per node (nullptr => 0..M-1)
    uint32_t M,
    uint32_t keep_k,                    // typically CTX_V6_DSA_KEEP (2048)
    uint32_t include_staged,            // 1 on rank 0 (or replicated); 0 on ranks 1..5 in sharded mode
    uint32_t enable_certified_pruning,  // 0 = exhaustive oracle, 1 = certified lossless page pruning
    uint32_t* out_topk_slots,           // [M, keep_k]
    uint32_t* out_topk_pos,             // [M, keep_k]
    float*    out_topk_scores,          // [M, keep_k]
    uint32_t* out_topk_counts,          // [M]
    CtxV6DsaStats* out_stats_host,      // optional host stats (syncs only if non-null!)
    cudaStream_t stream);

// Exact 6-Rank Global Top-2048 Merge for Sharded 1M Context!
// Merges `num_ranks` (<= 6) sorted local Top-2048 lists under exact (score DESC, logical_pos ASC).
KimiFastStatus ctx_v6_dsa_merge_ranks_topk(
    const float*    d_rank_scores,      // [M, num_ranks, keep_k]
    const uint32_t* d_rank_pos,         // [M, num_ranks, keep_k]
    const uint32_t* d_rank_slots,       // [M, num_ranks, keep_k]
    const uint32_t* d_rank_counts,      // [M, num_ranks]
    uint32_t M,
    uint32_t num_ranks,                 // 2..6
    uint32_t keep_k,                    // 2048
    uint32_t* out_global_slots,         // [M, keep_k]
    uint32_t* out_global_pos,           // [M, keep_k]
    float*    out_global_scores,        // [M, keep_k]
    uint32_t* out_global_counts,        // [M]
    cudaStream_t stream);

// ============================================================================
// 3. Node-Staged Tree-Causal Paged MLA Attention & Accepted-Path Commit
// ============================================================================

// Normalizes speculative MLA latent KV [M, 576] -> [rms_norm(latent, kv_norm_w, 1e-5) || shared_pe]
// and writes into dedicated per-node staging slots pool->d_stage_mla[0..M-1] (zero sibling overwrite!).
KimiFastStatus ctx_v6_mla_stage_kv(
    CtxV6LayerPool* pool,
    const __nv_bfloat16* d_kv_a_out,    // [M, 576] BF16
    const __nv_bfloat16* d_kv_norm_w,   // [512] BF16
    uint32_t M,
    cudaStream_t stream);

// Bulk-ingests already-normalized committed MLA latent KV [num_tokens, 576] BF16 into owned pages.
// Rejects out-of-bounds cleanly with KIMI_FAST_ERR_OOM!
KimiFastStatus ctx_v6_mla_ingest_committed(
    CtxV6LayerPool* pool,
    const __nv_bfloat16* d_kv_normed,   // [num_tokens, 576] BF16
    uint32_t start_pos,
    uint32_t num_tokens,
    cudaStream_t stream);

// Dynamic Split-K Tree-Causal Paged MLA Attention (16 local heads x 512 latent + 64 pe):
//   - If d_topk_slots != nullptr: attends over exact d_topk_slots[row, 0..topk_counts[row]-1]
//     (where each entry is a committed paged slot OR CTX_V6_STAGED_BIT | staged_node).
//   - If d_topk_slots == nullptr: attends over ALL committed paged slots [0..committed_kv_len-1]
//     PLUS all speculative staged nodes j where (d_ancestor_mask[row] >> j) & 1 != 0!
//   - Selects Split-K dynamically from actual eligible_len (never fixed 8 splits!).
KimiFastStatus ctx_v6_tree_mla_attend(
    const CtxV6LayerPool* pool,
    CtxV6MlaScratch* scratch,
    const __nv_bfloat16* d_q_abs,       // [M, 16, 512] BF16 (absorbed q_nope @ W_uk)
    const __nv_bfloat16* d_q_pe,        // [M, 16, 64]  BF16
    const uint32_t* d_ancestor_mask,    // [M] (used when d_topk_slots == nullptr; nullptr => causal 0..r)
    const uint32_t* d_topk_slots,       // [M, keep_k] or nullptr
    const uint32_t* d_topk_counts,      // [M] or nullptr
    uint32_t keep_k,
    uint32_t M,
    __nv_bfloat16* d_out_latent,        // [M, 16, 512] BF16
    cudaStream_t stream);

// Gathers selected BF16 latent KV entries from a 6-way sharded set of pools (or local rank's owned
// slots) into a compact [M, keep_k, 576] buffer for selected-KV exchange / attention.
KimiFastStatus ctx_v6_mla_attend_gathered(
    CtxV6MlaScratch* scratch,
    const __nv_bfloat16* d_q_abs,       // [M, 16, 512] BF16
    const __nv_bfloat16* d_q_pe,        // [M, 16, 64]  BF16
    const __nv_bfloat16* d_gathered_kv, // [M, keep_k, 576] BF16 (in exact logical order!)
    const uint32_t* d_counts,           // [M] number of valid keys per row (<= keep_k)
    uint32_t keep_k,
    uint32_t M,
    __nv_bfloat16* d_out_latent,        // [M, 16, 512] BF16
    cudaStream_t stream);

// Exact Accepted-Path Commit (MLA latent KV + DSA index keys + Certified Page Bounds!):
// Commits ONLY `accepted_path[0..accepted_count-1]` from per-node staging slots into
// logical positions `pool->committed_kv_len .. pool->committed_kv_len + accepted_count - 1`.
// Rejects out-of-bounds cleanly with KIMI_FAST_ERR_OOM without modifying pool state!
KimiFastStatus ctx_v6_commit_tree_path(
    CtxV6LayerPool* pool,
    const uint32_t* h_or_d_accepted_path, // accepted node indices (0..M-1)
    uint32_t accepted_count,              // 1..M
    uint32_t path_is_device_ptr,          // 0 = host array, 1 = device array
    cudaStream_t stream);

// Batched multi-layer tree-path commit (1 MLA launch + optional 1 bounds launch across all layers!).
// When `skip_bounds != 0`, skips incremental DSA page-bounds rebuild (caller marks dsa_bounds_dirty).
KimiFastStatus ctx_v6_commit_tree_path_multi(
    CtxV6LayerPool* pools,
    uint32_t num_layers,
    const uint32_t* h_accepted_path,
    uint32_t accepted_count,
    uint32_t skip_bounds,
    cudaStream_t stream);

// Utility: Gather selected KV rows for 1 rank (or all 6 simulated ranks in single-node test)
// from paged pool(s) + staged slots into contiguous [M, keep_k, 576] BF16 buffer.
KimiFastStatus ctx_v6_mla_gather_selected_kv(
    const CtxV6LayerPool* const* pools_by_rank, // [num_ranks]
    uint32_t num_ranks,
    const uint32_t* d_global_slots,             // [M, keep_k]
    const uint32_t* d_global_counts,            // [M]
    uint32_t keep_k,
    uint32_t M,
    __nv_bfloat16* d_out_gathered_kv,           // [M, keep_k, 576]
    cudaStream_t stream);

// ============================================================================
// 4. 6-Way Sharded 1M-4M Exact BF16 KV Online-Softmax Split-KV Attention & Merge
//    Only 32.1 KiB/row/layer RDMA payload per rank (vs 2.36 MiB raw KV gather = 71x less!)
// ============================================================================

// Computes THIS rank's exact local unnormalized FP32 attention partial (out_acc, out_ml)
// over ONLY KV slots owned by `pool` (+ speculative staged nodes when include_staged != 0).
// Supports BOTH sparse global Top-2048 (`d_topk_slots != nullptr`, skipping non-owned slots)
// AND dense sharded (`d_topk_slots == nullptr`, scanning ONLY pool->d_owned_pages!).
// Ranks owning 0 selected keys for a row output m=-INFINITY, l=0, acc=0 cleanly.
KimiFastStatus ctx_v6_tree_mla_attend_partial(
    const CtxV6LayerPool* pool,
    CtxV6MlaScratch* scratch,
    const __nv_bfloat16* d_q_abs,       // [M, 16, 512] BF16
    const __nv_bfloat16* d_q_pe,        // [M, 16, 64]  BF16
    const uint32_t* d_ancestor_mask,    // [M] (used when d_topk_slots == nullptr && include_staged != 0)
    const uint32_t* d_topk_slots,       // [M, keep_k] or nullptr
    const uint32_t* d_topk_counts,      // [M] or nullptr
    uint32_t keep_k,
    uint32_t M,
    uint32_t include_staged,            // 1 on rank 0 (or replicated); 0 on ranks 1..5
    float* d_out_acc,                   // [M, 16, 512] FP32 (32 KiB/row)
    float* d_out_ml,                    // [M, 16, 2]   FP32 (128 B/row: {m, l})
    cudaStream_t stream);

// Zero-copy strided variant operating directly on sched_v7 multi-layer KV slabs
// ([local_page, num_mla_layers, 256, 576]) with arbitrary rank-local page tables!
//   - `d_mla_layer_base`: layer pointer from sched_v7_get_mla_layer_view()
//   - `kv_page_stride_elems`: 0 => contiguous (256*576), else num_mla_layers*256*576
//   - `d_local_page_table`: [max_logical_pages] -> rank-local phys page or CTX_V6_INVALID_SLOT
//   - `d_owned_logical_pages`: [num_owned_pages] compact list of logical pages owned by this rank
KimiFastStatus ctx_v6_tree_mla_attend_partial_strided(
    const __nv_bfloat16* d_mla_layer_base,
    uint64_t kv_page_stride_elems,
    const uint32_t* d_local_page_table,
    uint32_t max_logical_pages,
    const uint32_t* d_owned_logical_pages,
    uint32_t num_owned_pages,
    uint32_t committed_kv_len,
    const __nv_bfloat16* d_stage_mla,   // [16, 576] or nullptr when include_staged == 0
    uint32_t staged_mla_count,
    CtxV6MlaScratch* scratch,
    const __nv_bfloat16* d_q_abs,       // [M, 16, 512] BF16
    const __nv_bfloat16* d_q_pe,        // [M, 16, 64]  BF16
    const uint32_t* d_ancestor_mask,    // [M] or nullptr
    const uint32_t* d_topk_slots,       // [M, keep_k] or nullptr
    const uint32_t* d_topk_counts,      // [M] or nullptr
    uint32_t keep_k,
    uint32_t M,
    uint32_t include_staged,
    float* d_out_acc,                   // [M, 16, 512] FP32
    float* d_out_ml,                    // [M, 16, 2]   FP32
    cudaStream_t stream);

// Online-Softmax Split-KV Merge across R (1..6) Sharded Ranks -> Exact BF16 Output!
// Combines per-rank unnormalized FP32 (acc, m, l) partials from 6-way sharded 1M-4M KV:
//   g_m = max_{r: l_r > 0} m_r
//   g_l = sum_{r: l_r > 0} l_r * exp(m_r - g_m)
//   out = bf16_rn((sum_{r: l_r > 0} acc_r * exp(m_r - g_m)) / g_l)
// `row_major_ranks == 0`: d_rank_acc is [num_ranks, M, 16, 512], d_rank_ml is [num_ranks, M, 16, 2] (AllGather layout).
// `row_major_ranks != 0`: d_rank_acc is [M, num_ranks, 16, 512], d_rank_ml is [M, num_ranks, 16, 2].
KimiFastStatus ctx_v6_sharded_mla_merge_f32(
    const float* d_rank_acc,
    const float* d_rank_ml,
    uint32_t num_ranks,
    uint32_t M,
    uint32_t row_major_ranks,
    __nv_bfloat16* d_out_latent,        // [M, 16, 512] BF16
    cudaStream_t stream);

// ============================================================================
// 5. Multi-Sequence Batched Paged & Gathered/Unique-Indexed MLA Attention
//    Eliminates per-sequence host descriptor uploads & 24*C kernel launches!
// ============================================================================

// Per-sequence descriptor on device for batched multi-seq paged MLA across C sequences.
typedef struct CtxV6BatchSeqMlaDesc {
    const uint32_t*      d_local_page_table;     // [max_logical_pages] -> rank-local phys page or INVALID
    const uint32_t*      d_owned_logical_pages;  // [num_owned_pages] or nullptr (nullptr => identity 0..n-1)
    const __nv_bfloat16* d_stage_mla;            // [staged_mla_count, 576] or nullptr
    const uint32_t*      d_ancestor_mask;        // [row_count] or nullptr (nullptr => causal 0..r_in_seq)
    const uint32_t*      d_topk_slots;           // [row_count, keep_k] or nullptr
    const uint32_t*      d_topk_counts;          // [row_count] or nullptr
    uint32_t             row_start;              // Start row in [0..total_rows)
    uint32_t             row_count;              // Number of rows for this sequence
    uint32_t             max_logical_pages;
    uint32_t             num_owned_pages;
    uint32_t             committed_kv_len;
    uint32_t             staged_mla_count;
    uint32_t             include_staged;
    uint32_t             keep_k;
} CtxV6BatchSeqMlaDesc;

// Launches a single batched paged MLA kernel across ALL `total_rows` of `num_seqs` sequences:
//   - When `d_out_latent != nullptr` (replicated / 1-rank mode): outputs normalized [total_rows, 16, 512] BF16 directly!
//   - When `d_out_latent == nullptr` (`d_out_acc`, `d_out_ml` non-null): outputs FP32 partials [total_rows, 16, 512] / [total_rows, 16, 2].
KimiFastStatus ctx_v6_tree_mla_attend_partial_batched(
    const __nv_bfloat16* d_mla_layer_base,
    uint64_t kv_page_stride_elems,
    const CtxV6BatchSeqMlaDesc* d_seq_descs,     // [num_seqs] on device
    const uint32_t* d_row_seq_map,               // [total_rows] -> seq idx 0..num_seqs-1
    uint32_t num_seqs,
    uint32_t total_rows,
    uint32_t max_eff_keys,                       // upper bound across batch for dynamic Split-K sizing
    CtxV6MlaScratch* scratch,                    // used for Split-K when total_rows <= scratch->max_m
    const __nv_bfloat16* d_q_abs,                // [total_rows, 16, 512] BF16
    const __nv_bfloat16* d_q_pe,                 // [total_rows, 16, 64]  BF16
    __nv_bfloat16* d_out_latent,                 // [total_rows, 16, 512] BF16 OR nullptr for partial mode
    float* d_out_acc,                            // [total_rows, 16, 512] FP32 OR nullptr when d_out_latent != nullptr
    float* d_out_ml,                             // [total_rows, 16, 2]   FP32 OR nullptr when d_out_latent != nullptr
    cudaStream_t stream);

// Host guarantee for key bases embedded in device descriptors. The engine's aligned slabs
// contain whole 576-BF16 rows. The paged launcher checks its separate layer base and stride.
typedef enum CtxV6DescKeyAlignment {
    CTX_V6_DESC_KEYS_UNCHECKED,
    CTX_V6_DESC_KEYS_ALIGNED16
} CtxV6DescKeyAlignment;

KimiFastStatus ctx_v6_tree_mla_attend_partial_batched_with_layout(
    CtxV6DescKeyAlignment alignment, const __nv_bfloat16* d_mla_layer_base, uint64_t kv_page_stride_elems,
    const CtxV6BatchSeqMlaDesc* d_seq_descs, const uint32_t* d_row_seq_map, uint32_t num_seqs,
    uint32_t total_rows, uint32_t max_eff_keys, CtxV6MlaScratch* scratch, const __nv_bfloat16* d_q_abs,
    const __nv_bfloat16* d_q_pe, __nv_bfloat16* d_out_latent, float* d_out_acc, float* d_out_ml, cudaStream_t stream);

typedef enum CtxV6GatheredMode {
    CTX_V6_GATH_SHARED_PLUS_STAGED = 0, // d_kv_base[0..committed_kv_len-1] + d_stage_mla (causal or d_ancestor_mask)
    CTX_V6_GATH_PER_ROW            = 1, // direct d_kv_base[r_in_seq, 0..cnt-1, 576]
    CTX_V6_GATH_UNIQUE_INDEXED     = 2  // unique pool d_kv_base[0..U-1, 576] + d_stage_mla via d_topk_slots[r_in_seq, k]
} CtxV6GatheredMode;

typedef struct CtxV6BatchGatheredSeqDesc {
    const __nv_bfloat16* d_kv_base;              // shared [committed_kv_len, 576], per-row [row_count, keep_k, 576], or unique [cap, 576]
    const __nv_bfloat16* d_stage_mla;            // [staged_mla_count, 576] or nullptr
    const uint32_t*      d_topk_slots;           // [row_count, keep_k] for UNIQUE_INDEXED (idx or CTX_V6_STAGED_BIT|snode)
    const uint32_t*      d_topk_counts;          // [row_count] or nullptr
    const uint32_t*      d_ancestor_mask;        // [row_count] optional for SHARED_PLUS_STAGED (nullptr => causal 0..r_in_seq)
    uint32_t             row_start;              // Start row in [0..total_rows)
    uint32_t             row_count;
    uint32_t             committed_kv_len;       // SHARED_PLUS_STAGED: shared len; UNIQUE_INDEXED: unique buffer capacity
    uint32_t             staged_mla_count;       // Number of valid staged rows in d_stage_mla
    uint32_t             keep_k;                 // Stride/max keys per row
    uint32_t             mode;                   // CtxV6GatheredMode
} CtxV6BatchGatheredSeqDesc;

// Launches a single batched gathered / shared+staged / unique-indexed MLA attention pass
// across ALL `total_rows` of `num_seqs` sequences -> [total_rows, 16, 512] BF16.
KimiFastStatus ctx_v6_mla_attend_gathered_batched(
    const CtxV6BatchGatheredSeqDesc* d_seq_descs,// [num_seqs] on device
    const uint32_t* d_row_seq_map,               // [total_rows] -> seq idx 0..num_seqs-1
    uint32_t num_seqs,
    uint32_t total_rows,
    uint32_t max_eff_keys,
    CtxV6MlaScratch* scratch,
    const __nv_bfloat16* d_q_abs,                // [total_rows, 16, 512] BF16
    const __nv_bfloat16* d_q_pe,                 // [total_rows, 16, 64]  BF16
    __nv_bfloat16* d_out_latent,                 // [total_rows, 16, 512] BF16
    cudaStream_t stream);

KimiFastStatus ctx_v6_mla_attend_gathered_batched_with_layout(
    CtxV6DescKeyAlignment alignment, const CtxV6BatchGatheredSeqDesc* d_seq_descs, const uint32_t* d_row_seq_map,
    uint32_t num_seqs, uint32_t total_rows, uint32_t max_eff_keys, CtxV6MlaScratch* scratch,
    const __nv_bfloat16* d_q_abs, const __nv_bfloat16* d_q_pe, __nv_bfloat16* d_out_latent, cudaStream_t stream);

// The same selected-key descriptors with 24 packed query and output heads per row.
// rank is 0..4 and selects which 19 or 20 head slots are active.
KimiFastStatus ctx_v6_mla_attend_gathered_batched_tp5(
    CtxV6DescKeyAlignment alignment, const CtxV6BatchGatheredSeqDesc* d_seq_descs, const uint32_t* d_row_seq_map,
    uint32_t num_seqs, uint32_t total_rows, uint32_t rank, CtxV6MlaScratchTp5* scratch,
    const __nv_bfloat16* d_q_abs, const __nv_bfloat16* d_q_pe, __nv_bfloat16* d_out_latent, cudaStream_t stream);

// Returns 1 if libkimi_ctx_v6.a was compiled with KIMI_TURBO_MLA_TC=1, else 0.
uint32_t ctx_v6_mla_tc_compiled(void);

#if defined(KIMI_TURBO_MLA_TC) && KIMI_TURBO_MLA_TC
KimiFastStatus ctx_v6_tree_mla_attend_tc(
    const CtxV6LayerPool* pool,
    CtxV6MlaScratch* scratch,
    const __nv_bfloat16* d_q_abs,
    const __nv_bfloat16* d_q_pe,
    const uint32_t* d_ancestor_mask,
    const uint32_t* d_topk_slots,
    const uint32_t* d_topk_counts,
    uint32_t keep_k,
    uint32_t M,
    __nv_bfloat16* d_out_latent,
    cudaStream_t stream);

KimiFastStatus ctx_v6_mla_attend_gathered_tc(
    CtxV6MlaScratch* scratch,
    const __nv_bfloat16* d_q_abs,
    const __nv_bfloat16* d_q_pe,
    const __nv_bfloat16* d_gathered_kv,
    const uint32_t* d_counts,
    uint32_t keep_k,
    uint32_t M,
    __nv_bfloat16* d_out_latent,
    cudaStream_t stream);

KimiFastStatus ctx_v6_tree_mla_attend_partial_tc(
    const CtxV6LayerPool* pool,
    CtxV6MlaScratch* scratch,
    const __nv_bfloat16* d_q_abs,
    const __nv_bfloat16* d_q_pe,
    const uint32_t* d_ancestor_mask,
    const uint32_t* d_topk_slots,
    const uint32_t* d_topk_counts,
    uint32_t keep_k,
    uint32_t M,
    uint32_t include_staged,
    float* d_out_acc,
    float* d_out_ml,
    cudaStream_t stream);

KimiFastStatus ctx_v6_tree_mla_attend_partial_strided_tc(
    const __nv_bfloat16* d_mla_layer_base,
    uint64_t kv_page_stride_elems,
    const uint32_t* d_local_page_table,
    uint32_t max_logical_pages,
    const uint32_t* d_owned_logical_pages,
    uint32_t num_owned_pages,
    uint32_t committed_kv_len,
    const __nv_bfloat16* d_stage_mla,
    uint32_t staged_mla_count,
    CtxV6MlaScratch* scratch,
    const __nv_bfloat16* d_q_abs,
    const __nv_bfloat16* d_q_pe,
    const uint32_t* d_ancestor_mask,
    const uint32_t* d_topk_slots,
    const uint32_t* d_topk_counts,
    uint32_t keep_k,
    uint32_t M,
    uint32_t include_staged,
    float* d_out_acc,
    float* d_out_ml,
    cudaStream_t stream);

KimiFastStatus ctx_v6_tree_mla_attend_partial_batched_tc(
    const __nv_bfloat16* d_mla_layer_base,
    uint64_t kv_page_stride_elems,
    const CtxV6BatchSeqMlaDesc* d_seq_descs,
    const uint32_t* d_row_seq_map,
    uint32_t num_seqs,
    uint32_t total_rows,
    uint32_t max_eff_keys,
    CtxV6MlaScratch* scratch,
    const __nv_bfloat16* d_q_abs,
    const __nv_bfloat16* d_q_pe,
    __nv_bfloat16* d_out_latent,
    float* d_out_acc,
    float* d_out_ml,
    cudaStream_t stream);

KimiFastStatus ctx_v6_mla_attend_gathered_batched_tc(
    const CtxV6BatchGatheredSeqDesc* d_seq_descs,
    const uint32_t* d_row_seq_map,
    uint32_t num_seqs,
    uint32_t total_rows,
    uint32_t max_eff_keys,
    CtxV6MlaScratch* scratch,
    const __nv_bfloat16* d_q_abs,
    const __nv_bfloat16* d_q_pe,
    __nv_bfloat16* d_out_latent,
    cudaStream_t stream);
#endif

// ============================================================================
// 6. Strided Single-Sequence & Multi-Sequence Batched DSA Top-2048 Selector
//    Operates zero-copy on sched_v7 multi-layer DSA slabs with full
//    SpecTree ancestor_mask + node_depths + caller-owned scratch (0 spills!).
// ============================================================================
KimiFastStatus ctx_v6_dsa_select_topk_strided(
    const __nv_bfloat16* d_dsa_layer_base,
    uint64_t dsa_page_stride_elems,              // 0 => 256 * 128
    uint32_t max_local_pages,
    const uint32_t* d_local_page_table,          // [max_logical_pages]
    uint32_t max_logical_pages,
    const uint32_t* d_owned_logical_pages,       // [num_owned_pages] or nullptr (identity)
    uint32_t num_owned_pages,
    uint32_t committed_kv_len,
    const __nv_bfloat16* d_stage_dsa,            // [staged_count, 128] or nullptr
    uint32_t staged_count,
    uint32_t include_staged,
    const __nv_bfloat16* d_q_idx,                // [M, 32, 128] BF16
    const __nv_bfloat16* d_head_w_bf16,          // [M, 32] BF16 or nullptr
    const float*         d_head_w_f32,           // [M, 32] FP32 or nullptr
    const uint32_t*      d_ancestor_mask,        // [M] or nullptr (causal 0..r)
    const uint32_t*      d_node_depths,          // [M] or nullptr (0..staged_count-1)
    uint32_t M,
    uint32_t keep_k,                             // <= CTX_V6_DSA_KEEP (2048)
    float*    d_scr_scores,                      // [M, max_keys_cap]
    uint32_t* d_scr_pos,                         // [M, max_keys_cap]
    uint32_t* d_scr_slots,                       // [M, max_keys_cap]
    uint32_t  max_keys_cap,
    uint32_t* d_scr_hist,                        // [M, 2048]
    uint32_t* d_scr_meta,                        // [M, 4]
    uint32_t* d_out_slots,                       // [M, keep_k]
    uint32_t* d_out_pos,                         // [M, keep_k]
    float*    d_out_scores,                      // [M, keep_k]
    uint32_t* d_out_counts,                      // [M]
    cudaStream_t stream);

typedef struct CtxV6BatchDsaSeqDesc {
    const uint32_t*      d_local_page_table;     // [max_logical_pages]
    const uint32_t*      d_owned_logical_pages;  // [num_owned_pages] or nullptr (identity)
    const __nv_bfloat16* d_stage_dsa;            // [staged_count, 128] or nullptr
    const uint32_t*      d_ancestor_mask;        // [row_count] or nullptr (causal 0..r_in_seq)
    const uint32_t*      d_node_depths;          // [row_count] or nullptr
    uint32_t             row_start;              // Start row in [0..total_rows)
    uint32_t             row_count;
    uint32_t             max_logical_pages;
    uint32_t             num_owned_pages;
    uint32_t             committed_kv_len;
    uint32_t             staged_count;
    uint32_t             include_staged;
    uint32_t             need_dsa;               // 0 => skip (out_counts[row] = 0)
} CtxV6BatchDsaSeqDesc;

KimiFastStatus ctx_v6_dsa_select_topk_strided_batched(
    const __nv_bfloat16* d_dsa_layer_base,
    uint64_t dsa_page_stride_elems,              // 0 => 256 * 128
    uint32_t max_local_pages,
    const CtxV6BatchDsaSeqDesc* d_seq_descs,     // [num_seqs] on device
    const uint32_t* d_row_seq_map,               // [total_rows] -> seq idx 0..num_seqs-1
    uint32_t num_seqs,
    uint32_t total_rows,
    uint32_t max_blks,                           // max across active seqs (num_owned + staged_blks)
    const __nv_bfloat16* d_q_idx,                // [total_rows, 32, 128] BF16
    const __nv_bfloat16* d_head_w_bf16,          // [total_rows, 32] BF16 or nullptr
    const float*         d_head_w_f32,           // [total_rows, 32] FP32 or nullptr
    uint32_t keep_k,                             // <= CTX_V6_DSA_KEEP (2048)
    float*    d_scr_scores,                      // [min(total_rows, 16), max_keys_cap]
    uint32_t* d_scr_pos,                         // [min(total_rows, 16), max_keys_cap]
    uint32_t* d_scr_slots,                       // [min(total_rows, 16), max_keys_cap]
    uint32_t  max_keys_cap,
    uint32_t* d_scr_hist,                        // [min(total_rows, 16), 2048]
    uint32_t* d_scr_meta,                        // [min(total_rows, 16), 4]
    uint32_t* d_out_slots,                       // [total_rows, keep_k]
    uint32_t* d_out_pos,                         // [total_rows, keep_k]
    float*    d_out_scores,                      // [total_rows, keep_k]
    uint32_t* d_out_counts,                      // [total_rows]
    cudaStream_t stream);

// Returns 1 if libkimi_ctx_v6.a was compiled with KIMI_TURBO_DSA_TC=1, else 0.
uint32_t ctx_v6_dsa_tc_compiled(void);

#if defined(KIMI_TURBO_DSA_TC) && KIMI_TURBO_DSA_TC
KimiFastStatus ctx_v6_dsa_select_topk_strided_tc(
    const __nv_bfloat16* d_dsa_layer_base,
    uint64_t dsa_page_stride_elems,
    uint32_t max_local_pages,
    const uint32_t* d_local_page_table,
    uint32_t max_logical_pages,
    const uint32_t* d_owned_logical_pages,
    uint32_t num_owned_pages,
    uint32_t committed_kv_len,
    const __nv_bfloat16* d_stage_dsa,
    uint32_t staged_count,
    uint32_t include_staged,
    const __nv_bfloat16* d_q_idx,
    const __nv_bfloat16* d_head_w_bf16,
    const float*         d_head_w_f32,
    const uint32_t*      d_ancestor_mask,
    const uint32_t*      d_node_depths,
    uint32_t M,
    uint32_t keep_k,
    float*    d_scr_scores,
    uint32_t* d_scr_pos,
    uint32_t* d_scr_slots,
    uint32_t  max_keys_cap,
    uint32_t* d_scr_hist,
    uint32_t* d_scr_meta,
    uint32_t* d_out_slots,
    uint32_t* d_out_pos,
    float*    d_out_scores,
    uint32_t* d_out_counts,
    cudaStream_t stream);

KimiFastStatus ctx_v6_dsa_select_topk_strided_batched_tc(
    const __nv_bfloat16* d_dsa_layer_base,
    uint64_t dsa_page_stride_elems,
    uint32_t max_local_pages,
    const CtxV6BatchDsaSeqDesc* d_seq_descs,
    const uint32_t* d_row_seq_map,
    uint32_t num_seqs,
    uint32_t total_rows,
    uint32_t max_blks,
    const __nv_bfloat16* d_q_idx,
    const __nv_bfloat16* d_head_w_bf16,
    const float*         d_head_w_f32,
    uint32_t keep_k,
    float*    d_scr_scores,
    uint32_t* d_scr_pos,
    uint32_t* d_scr_slots,
    uint32_t  max_keys_cap,
    uint32_t* d_scr_hist,
    uint32_t* d_scr_meta,
    uint32_t* d_out_slots,
    uint32_t* d_out_pos,
    float*    d_out_scores,
    uint32_t* d_out_counts,
    cudaStream_t stream);
#endif

#ifdef __cplusplus
}
#endif
