#pragma once
// dsa_tc_prefill_v7.cuh — Blackwell sm_121a Tensor-Core 64x64 Causal DSA +
// Query-Block (B_q=64) Certified Lossless Page Pruning (0/2048 diff vs exhaustive!)
//
// Highlights:
//   - 64x64 BF16 Tensor-Core scoring kernel (mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32):
//     48 KB SMEM (2 CTAs/SM!), loads K[64,128] ONCE and reuses across all 32 indexer heads,
//     2-stage cp.async double-buffered XOR-swizzled Q[2][64,128], in-register ReLU*w accumulation!
//   - Query-Block (B_q=64) Dual-Ball ∩ Dual-Box Certified Lossless Page Pruning:
//     computes uniform upper bound U_block(B, P) >= max_{q in B, k in P} S(q, k) at 1/64th cost,
//     scores seed wave (top-16 pages >= 4096 keys) to establish block safety floor tau_B = min_q tau_q,
//     skips all pages with U_block(B, P) < tau_B (0 DRAM reads, 0 TC ops, 0/2048 diff!).

#include "../include/kimi_fast.h"
#include "dsa_threshold.h"
#include "dsa_dispatch.h"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

// Cache immutable prefix-node certificates for sharded TC prefill.
#ifndef KIMI_DSA_PERSIST_BOUNDS
#define KIMI_DSA_PERSIST_BOUNDS 0
#endif
#ifndef KIMI_DSA_PERSIST_BOUNDS_CHECK
#define KIMI_DSA_PERSIST_BOUNDS_CHECK 0
#endif
// Opt-in adaptive Stage-2 selected-key gather (default 0: whole-tile union + sync
// regressed absorbed Stage-2 MLA latency on single-GPU SimMesh).
#ifndef KIMI_DSA_ADAPTIVE_STAGE2
#define KIMI_DSA_ADAPTIVE_STAGE2 0
#endif
static_assert(!KIMI_DSA_ADAPTIVE_STAGE2 || KIMI_DSA_PERSIST_BOUNDS,
              "KIMI_DSA_ADAPTIVE_STAGE2 requires KIMI_DSA_PERSIST_BOUNDS");

namespace kimi_v7 {

static constexpr uint32_t DSA_V7_BQ          = 64u;
static constexpr uint32_t DSA_V7_BK          = 64u;
static constexpr uint32_t DSA_V7_PAGE_TOKENS = 256u;
static constexpr uint32_t DSA_V7_PAGE_SHIFT  = 8u;
static constexpr uint32_t DSA_V7_HEADS       = KIMI_IDX_HEADS;  // 32
static constexpr uint32_t DSA_V7_DIM         = KIMI_IDX_DIM;    // 128
static constexpr uint32_t DSA_V7_KEEP        = KIMI_IDX_KEEP;   // 2048
static constexpr uint32_t DSA_V7_SEED_PAGES  = 16u;             // 16 * 256 = 4096 >= 2048 keys

// Per-page key bounds (256 keys/page) — compatible with CtxV6PageBounds
struct alignas(16) DsaPageBoundsV7 {
    float    k_min[DSA_V7_DIM];
    float    k_max[DSA_V7_DIM];
    float    center[DSA_V7_DIM];
    float    center_norm;
    float    radius;
    uint32_t valid_count;
    uint32_t pad;
};

#if KIMI_DSA_PERSIST_BOUNDS
struct DsaPagedKeys {
    const uint32_t* gpages{};
    uint64_t stride{};  // BF16 elements per physical page
    uint32_t world{}, local_pages{};
};

struct DsaBoundLayer {
    DsaPageBoundsV7* cache{};
    DsaPageBoundsV7* overflow{};
    uint64_t* tags{};             // one immutable node ID per 64-key certificate
    const uint64_t* nodes{};      // indexed by logical page
    float* sub_ub{};
    uint32_t cache_pages{}, page_capacity{}, qblock_capacity{};
    DsaPagedKeys keys{};
};

struct DsaBoundPool {
    uint32_t pages{}, cache_pages{}, layers{}, rows{};
    bool selected_gather{}, check_enabled{};
    DsaPageBoundsV7 *cache{}, *overflow{};
    uint64_t *tags{}, *nodes{}, *host_nodes{};
    float* sub_ub{};
    cudaEvent_t ids_uploaded{}, union_begin{}, union_end{};
#if KIMI_DSA_PERSIST_BOUNDS_CHECK
    uint32_t* ref_pos{};
    float* ref_scores{};
    unsigned long long* mismatches{};
    uint64_t steps{};
#endif
    static size_t reservation_bytes(uint32_t page_count, uint32_t layer_count, uint32_t slab_rows,
                                    uint32_t world, uint32_t chunk_rows);
    cudaError_t reserve(uint32_t page_count, uint32_t layer_count, uint32_t slab_rows, uint32_t world,
                        uint32_t chunk_rows = 0u);
    bool alloc(uint32_t page_count, uint32_t layer_count, uint32_t slab_rows, uint32_t world,
               uint32_t chunk_rows = 0u) {
        return reserve(page_count, layer_count, slab_rows, world, chunk_rows) == cudaSuccess;
    }
    DsaBoundLayer layer(uint32_t i, DsaPagedKeys keys) const;
    DsaBoundPool() = default;
    DsaBoundPool(const DsaBoundPool&) = delete;
    DsaBoundPool& operator=(const DsaBoundPool&) = delete;
    ~DsaBoundPool();
};

bool launch_dsa_sub_bounds(const __nv_bfloat16* keys, const uint32_t* lps, uint32_t n,
                           DsaBoundLayer layer, cudaStream_t stream);
#endif

// Query-block (64 queries) envelope per head (32 heads)
struct alignas(16) DsaQBlockEnv {
    float q_min[DSA_V7_HEADS][DSA_V7_DIM];
    float q_max[DSA_V7_HEADS][DSA_V7_DIM];
    float q_cen[DSA_V7_HEADS][DSA_V7_DIM];
    float q_cen_norm[DSA_V7_HEADS];
    float q_rad[DSA_V7_HEADS];
    float w_min[DSA_V7_HEADS];
    float w_max[DSA_V7_HEADS];
};

struct DsaPruneStats {
    uint64_t total_block_pages;
    uint64_t scored_block_pages;
    uint64_t pruned_block_pages;
    double   prune_ratio;
};

struct DsaTcScratch {
#if KIMI_PREFILL_DSA_THRESH
    DsaPathCounts* trace{};
#endif
    uint32_t       max_qblocks = 0u;
    uint32_t       max_pages   = 0u;
    DsaQBlockEnv*  d_qenv      = nullptr;  // [max_qblocks]
    float*         d_page_ub   = nullptr;  // [max_qblocks, max_pages]
    uint32_t*      d_seed_ids  = nullptr;  // [max_qblocks, DSA_V7_SEED_PAGES + 2]
    uint32_t*      d_seed_cnt  = nullptr;  // [max_qblocks]
    uint32_t*      d_surv_ids  = nullptr;  // [max_qblocks, max_pages]
    uint32_t*      d_surv_cnt  = nullptr;  // [max_qblocks]
    uint32_t*      d_tot_surv  = nullptr;  // [max_qblocks]
    float*         d_tau_q     = nullptr;  // [max_qblocks * 64]
    float*         d_tau_b     = nullptr;  // [max_qblocks]
    // Streaming wave score slab (processes 1 qblock or wave of pages without [M, L] OOM!)
    float*         d_wave_scores = nullptr; // [max_qblocks * 64, wave_keys] (capped cleanly)
    uint32_t*      d_wave_pos    = nullptr; // [max_qblocks * 64, wave_keys]
    uint32_t       wave_cap_keys = 0u;

#if KIMI_DSA_GLOBAL_THRESHOLD || KIMI_DSA_PERSIST_BOUNDS || KIMI_PREFILL_DSA_THRESH
    // Pinned readback of the surviving-page counts (extra, total) and the page list: 4096 logical pages and 64 query
    // blocks cover every two-stage serving slab (the 1M context / 1024-row slab and the global-threshold slabs).
    static constexpr size_t host_count_capacity = 4096 + 2 * 64;
    uint32_t inline_counts[host_count_capacity];
    uint32_t* host_counts{};  // larger standalone scratch shapes
#endif
#if KIMI_DSA_PERSIST_BOUNDS
    DsaBoundLayer paged{};
#endif
    bool alloc(uint32_t max_m, uint32_t max_kv_len, uint32_t wave_pages = 256u);
    void free();
};

// 1. Build certified per-page key bounds for committed K[0..kv_len-1, 128] BF16
bool launch_dsa_build_page_bounds_v7(
    const __nv_bfloat16* k_idx,   // [kv_len, 128] BF16
    uint32_t kv_len,
    DsaPageBoundsV7* out_bounds,  // [ceil(kv_len / 256)]
    cudaStream_t stream = nullptr);

// 2. Raw 64x64 BF16 Tensor-Core Causal DSA Scoring (scores all causal pairs [M, L] into out_scores)
//    Used for exact exhaustive oracle & raw BF16 TC TFLOP/s roofline measurement!
bool launch_dsa_tc_score_exhaustive_v7(
    const __nv_bfloat16* q_idx,    // [M, 32, 128] BF16
    const float* head_w,           // [M, 32] FP32
    const __nv_bfloat16* k_idx,    // [kv_len, 128] BF16
    uint32_t q_start_pos,          // logical position of query row 0
    uint32_t M,
    uint32_t kv_len,
    float* out_scores,             // [M, kv_len] FP32 (causal masked to -FLT_MAX)
    cudaStream_t stream = nullptr);

#if KIMI_DSA_GLOBAL_THRESHOLD
// Two calls on the same slab and scratch. Between them all owners exchange the
// sorted seed endpoints and write the shared row floors into sc.d_tau_q.
enum class DsaSeedPhase { local, seed, finish, reference };
bool launch_dsa_seed_samples(const float* sorted, uint32_t rows, float* samples, cudaStream_t stream);
bool launch_dsa_wire_width(const float* scores, const float* floor, unsigned rows, unsigned* out, cudaStream_t st);
bool launch_dsa_seed_floor(const float* rank_samples, uint32_t rows, float* floor, cudaStream_t stream);
#endif

// 3. Complete Query-Block (B_q=64) Certified Lossless Page Pruning + TC Scoring + Exact Top-K!
//    Guarantees 0/keep_k index diff vs exhaustive scoring while pruning dead pages before TC compute!
//    Optional `page_lps` ([ceil(kv_len / 256)], strictly ascending logical page IDs):
//      - When nullptr (default): key index k in [0..kv_len-1] is its own global logical position.
//      - When non-null: k_idx holds locally-packed owned 256-token pages (only the last local page
//        may be partial), where local key (pg << 8) + off maps to global position
//        (page_lps[pg] << 8) + off for BOTH exact causal masking and output out_topk_pos!
bool launch_dsa_tc_pruned_topk_v7(
    const __nv_bfloat16* q_idx,         // [M, 32, 128] BF16
    const float* head_w,                // [M, 32] FP32
    const __nv_bfloat16* k_idx,         // [kv_len, 128] BF16
    const DsaPageBoundsV7* page_bounds, // [ceil(kv_len / 256)]
    uint32_t q_start_pos,
    uint32_t M,
    uint32_t kv_len,
    uint32_t keep_k,                    // typically 2048
    uint32_t enable_pruning,            // 0 = exhaustive TC oracle, 1 = certified B_q=64 page pruning
    uint32_t* out_topk_pos,             // [M, keep_k] (sorted score DESC, pos ASC)
    float* out_topk_scores,             // [M, keep_k]
    DsaTcScratch& sc,
    DsaPruneStats* out_stats_host = nullptr,
    cudaStream_t stream = nullptr,
    const uint32_t* page_lps = nullptr
#if KIMI_DSA_GLOBAL_THRESHOLD
    , DsaSeedPhase phase = DsaSeedPhase::local, uint32_t max_shard_pages = 0
#endif
#if KIMI_PREFILL_DSA_THRESH
    , uint32_t schedule_pages = 0
#endif
    );

// Packed 8-byte (score, global_pos) pair for pipelined multi-rank Top-K AllGather & merge
struct alignas(8) DsaScorePosV7 {
    float    score;
    uint32_t pos;
};
static_assert(sizeof(DsaScorePosV7) == 8u, "DsaScorePosV7 must be exactly 8 bytes");

// 4. Batched Multi-Rank Exact Top-2048 Bitonic Merge (handles arbitrary M, num_ranks >= 1, keep_k <= 2048)
//    Input `rank_pairs` is rank-major [num_ranks, M, keep_k], where each rank's [keep_k] row is
//    already sorted by (score DESC, pos ASC) with (-FLT_MAX, 0xFFFFFFFFu) sentinel padding.
//    Produces exact global Top-K sorted by (score DESC, pos ASC) matching dsa_tc_pruned_topk_v7!
bool launch_dsa_merge_ranks_topk_v7(
    const DsaScorePosV7* rank_pairs,    // [num_ranks, M, keep_k]
    uint32_t num_ranks,
    uint32_t M,
    uint32_t keep_k,                    // <= DSA_V7_KEEP (2048)
    uint32_t* out_pos,                  // [M, keep_k]
    float* out_scores = nullptr,        // optional [M, keep_k]
    cudaStream_t stream = nullptr
#if KIMI_DSA_GLOBAL_THRESHOLD
    , uint32_t result_k = 0  // 0 uses keep_k; a compact wire row can produce a full 2048-entry result
#endif
    );

}  // namespace kimi_v7
