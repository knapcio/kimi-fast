// sched_v7.h — Multi-Concurrency (C=1..16) Continuous Batching Scheduler,
// Strict Ownership Separation (SequencePool / Shared ExecutionArena / Admission),
// 4M-7M Sharded Refcounted KV Pool, 0-Byte Pointer-Swap KDA Commit, and
// Exact Lossless Multi-Turn Prefix-Tree Cache for kimi-fast (sm_121a).
//
// Zero-conflict standalone library: sched_v7/libkimi_sched_v7.a
#pragma once

#ifdef __cplusplus
#include "../include/kimi_prefix_images.h"
#include <memory>
#endif
#include "cold_prefix.h"
#include "sched_policy_version.h"
#include "sched_page.h"
#include "../include/kimi_fast.h"
#include "../ctx_v6/kimi_ctx_v6.h"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// ============================================================================
// Constants & Error Codes
// ============================================================================
#define SCHED_MAX_SEQS            64u
#define SCHED_MAX_BATCH_ROWS      KIMI_MAX_VERIFY_ROWS     // B_MAX = 64 heterogeneous rows per step!
#define SCHED_MAX_TREE_PER_SEQ    16u
#define SCHED_PAGE_TOKENS         CTX_V6_PAGE_TOKENS  // 256 tokens/page
#define SCHED_PAGE_SHIFT          CTX_V6_PAGE_SHIFT   // 8
#define SCHED_KV_FP8_MLA_BYTES    594u                // 576 FP8 E4M3 + 18 UE8M0 block-32 scales per token
#define SCHED_INVALID_SLOT        0xFFFFFFFFu
#define SCHED_INVALID_SEQ         0xFFFFFFFFu

// Version of the scheduler's cross-rank decision policies. Every rank runs its own scheduler and must take the same
// admission, eviction, KDA checkpoint reclaim and chunk-planning decisions for the same inputs (they decide prefix-hit
// lengths, page placement and which collectives run), so the engine compares this value at startup and ranks with
// different values refuse to start together. Bump it whenever any of those decisions changes for the same inputs,
// even if the stored KV / KDA format is unchanged. 1: KDA reclaim spares branch checkpoints on its first pass.
// 2: an admission that only lacks a KDA root detaches a cache-owned checkpoint instead of evicting KV leaves.
// 3: a registration whose last block already has a checkpoint (or is not registered) detaches none in a full cache.
// 4: the concurrent prefill slice goes to the shortest remaining prompt with aging, falling back past refused
//    candidates (prefill_pick.h); a C=1 prefill returns to the caller after every page-aligned chunk with one status
//    vote per call, and an unaligned C=1 start stops at a page boundary (prefill_plan.h). Taken by the engine.
// 5: after a prefix-cache hit the per-sequence copy index holds the cached prefix from the first decode step (it
//    used to catch up over many steps), which changes the draft trees every rank verifies. Taken by the engine.
// 6: the per-sequence copy index is a pure function of the committed tokens (token-by-token skeleton ingest, seeds
//    at the absolute rebuild phase), so cold and warm runs of a request propose the same drafts. Taken by the engine.
// 7: wide-copy gate (KIMI_WIDE_COPY_GATE=1): a copy becomes a wide 17..64-row verify step only once the committed
//    tail follows its source for 16 tokens (spec_boost_v7/copy_index.hpp), which changes the verify shapes every
//    rank executes. A build with the gate off keeps 6, so the two settings refuse to start together. Taken by the
//    engine.
// 8: a head page (logical page < 8) that finds the replicated pool short evicts the oldest unpinned prefix-cache
//    leaves whose replicated page only the cache references (SchedEngine::ensure_admission), so cached short requests
//    no longer keep later sequences on sharded head pages; a sequence whose prompt exceeds 2,048 tokens takes its head
//    pages from the sharded pool (it runs the sharded attention path anyway), so cached long conversations do not hold
//    replicated pages. 9: the same with the wide-copy gate off (not 7, which the gate-on build without these uses).
// 10 / 11: agree on C=1 restore preparation before gathering and protect RAM ancestors during disk restore.
#ifndef KIMI_WIDE_COPY_GATE
#define KIMI_WIDE_COPY_GATE 1
#endif
// 12 / 13: retry refused subsets, fence partial plans, and quote reclaimable replica heads.
// 14 / 15: reserve staged decode KV during planning, fence restores and credit matching head leaves before publication.
// 18 / 19: use the pre-forward admission decision without a second status vote after every step.
// Build switches (and the run-time KV admission cap) that change proposals or scheduling decisions add one bit each
// above bit 7, so a build with all of them off uses 18 / 19: SCHED_V7_DECISION_POLICY_VERSION is defined in
// sched_policy_version.h (included above, outside the C linkage block), with the one switch table of all packages.
//
// One prefill pass per follow-up turn (compile time, `-DKIMI_PREFILL_ONE_PASS=0|1`, default 1; prefill_plan.h).
// 1: once the rest of a sharded-path prompt fits in one chunk it runs as one forward pass, with the KDA checkpoints of
// the chunks it replaces taken inside the pass; same checkpoint positions, and a pass in which a row-coupled fallback
// ran is redone with the chunk plan, so every published state equals the chunk plan's. Only the engine reads it; it
// changes which collectives run, so ranks agree on it through StartupDigest.use_prefill_v7 bit 1, not through this
// version (which stays a plain counter for the scheduler's own decisions).
#ifndef KIMI_PREFILL_ONE_PASS
#define KIMI_PREFILL_ONE_PASS 1
#endif
#if KIMI_PREFILL_ONE_PASS != 0 && KIMI_PREFILL_ONE_PASS != 1
#error "KIMI_PREFILL_ONE_PASS must be 0 or 1"
#endif

// KDA per-layer TP6 tensor sizes (matches kimi_fast.h & kernels_kda_mla.cu)
#define SCHED_KDA_HEADS_TP6       KIMI_HEADS_TP6      // 16
#define SCHED_KDA_HEAD_DIM        KIMI_HEAD_DIM       // 128
#define SCHED_KDA_STATE_FLOATS    (SCHED_KDA_HEADS_TP6 * SCHED_KDA_HEAD_DIM * SCHED_KDA_HEAD_DIM) // 262,144 floats = 1 MiB/layer
#define SCHED_KDA_CONV_ELEMS      (3u * 3u * KIMI_KDA_OUT_TP6) // 3 tensors (q,k,v) x 3 lags x 2048 BF16 = 36 KiB/layer

typedef enum SchedStatus {
    SCHED_OK              = 0,
    SCHED_ERR_INVALID_ARG = -1,
    SCHED_ERR_OOM         = -2,
    SCHED_ERR_CUDA        = -3,
    SCHED_ERR_ADMISSION   = -10,  // Explicit memory admission rejection (never OOMs GB10!)
    SCHED_ERR_NOT_FOUND   = -11,
    SCHED_ERR_STATE       = -12,
    SCHED_ERR_KV_CAP      = -15   // The requested lifetime KV budget cannot be guaranteed (= KIMI_BATCH_ERR_KV_CAP)
} SchedStatus;

typedef enum SchedKvPrecision {
    SCHED_KV_BF16_EXACT       = 0,  // 4.0M tokens @ ~22.1 GiB/rank (6-way sharded, 24 MLA layers)
    SCHED_KV_FP8_MLA_BF16_DSA = 1   // 7.0M tokens @ ~22.5 GiB/rank (6-way sharded, 24 MLA layers)
} SchedKvPrecision;

typedef enum SchedSeqLifecycle {
    SCHED_SEQ_FREE      = 0,
    SCHED_SEQ_QUEUED    = 1,
    SCHED_SEQ_PREFILL   = 2,
    SCHED_SEQ_DECODE    = 3,
    SCHED_SEQ_FINISHED  = 4,
    SCHED_SEQ_CANCELLED = 5,
    SCHED_SEQ_RETIRED   = 6   // Released; waiting for GPU stream event/epoch before slot reuse!
} SchedSeqLifecycle;

// ============================================================================
// Configuration & Explicit Memory Admission Accounting
// ============================================================================
typedef struct SchedConfig {
    uint32_t max_seqs;             // Up to SCHED_MAX_SEQS (64)
    uint32_t max_batch_rows;       // Up to SCHED_MAX_BATCH_ROWS (64)
    uint32_t world_size;           // 1 (replicated) or 6 (6-way sharded)
    uint32_t rank;                 // 0 .. world_size - 1
    uint32_t num_kda_layers;       // 69 in production (configurable for fast unit tests!)
    uint32_t num_mla_layers;       // 24 in production (configurable for fast unit tests!)
    uint32_t kv_precision;         // SchedKvPrecision (BF16_EXACT or FP8_MLA_BF16_DSA)

    // Physical pool capacities (per rank)
    uint32_t kv_phys_pages;        // Total physical 256-token KV pages in shared global pool
    uint32_t kda_slab_slots;       // Total KDA+conv slab slots (active roots + spec scratch + prefix ckpts)
    uint32_t max_seq_pages;        // Max logical pages per single sequence (e.g., 4096 for 1M)

    // Virtual accounting mode: if 1, allocates small GPU slab for active test pages while enforcing
    // full production byte accounting (4M BF16 / 7M FP8) in the Admission Controller!
    uint32_t allocate_gpu_slabs;   // 1 = allocate real GPU memory for slabs, 0 = metadata-only soak
    uint32_t gpu_kv_pages_cap;     // Max local GPU KV pages, sharded first then replicated (0 = uncapped); a cap
                                   // below the local sharded pages is rejected (SCHED_ERR_INVALID_ARG)

    // Explicit Admission Controller budget (bytes per rank):
    //   W_resident + S_arena + sum(S_seq) + S_prefix + S_reserve <= M_usable
    uint64_t usable_mem_bytes;     // M_usable (e.g., 120 GiB on DGX Spark GB10)
    uint64_t resident_weights_bytes; // W_resident (e.g., ~93.6 GiB)
    uint64_t arena_bytes;          // S_arena (1 shared ExecutionArena!)
    uint64_t reserve_bytes;        // S_reserve (headroom for OS/RDMA/workspace)
    uint64_t model_precision_id;   // Exact model+precision fingerprint for prefix cache isolation
    uint32_t tree_log_decode;      // Caller consumes row logs and commits the accepted path
    uint32_t repl_kv_pages;        // Additional replicated physical pages per sharded rank
    uint32_t admission_context;    // Serving KV cap context in tokens (zero disables the cap)
} SchedConfig;

typedef struct SchedMemUsage {
    uint64_t usable_bytes;
    uint64_t resident_weights_bytes;
    uint64_t arena_bytes;
    uint64_t reserve_bytes;
    uint64_t active_seq_bytes;
    uint64_t prefix_cache_bytes;
    uint64_t total_committed_bytes;
    uint64_t free_admission_bytes;
    uint32_t kv_pages_total;
    uint32_t kv_pages_used;
    uint32_t kv_pages_prefix_cached;
    uint32_t kda_slots_total;
    uint32_t kda_slots_used;
    uint32_t kda_slots_retired_pending;
    uint32_t active_seqs;
    uint32_t queued_seqs;
    uint32_t kv_pages_retired_pending;
    uint32_t seqs_retired_pending;
} SchedMemUsage;

// Unified physical allocation plan & memory-ceiling ledger
typedef struct SchedPhysicalPlan {
    uint32_t world_size;
    uint32_t local_phys_pages;
    uint32_t gpu_kv_pages_allocated;
    uint64_t kv_page_bytes_per_logical;    // Sharded accounting bytes per logical page
    uint64_t local_mla_page_bytes;         // Exact physical MLA bytes per local page (BF16 or FP8+UE8M0)
    uint64_t local_dsa_page_bytes;         // Exact physical BF16 DSA bytes per local page
    uint64_t local_bounds_page_bytes;      // Exact CtxV6PageBounds bytes per local page
    uint64_t local_total_page_bytes;       // local_mla + local_dsa + local_bounds
    uint64_t kda_slot_bytes;               // Exact KDA state + conv bytes per slot
    uint64_t arena_and_tables_bytes;       // Actual ExecutionArena + per-seq d_page_table GPU bytes
    uint64_t effective_arena_bytes;        // max(cfg->arena_bytes, arena_and_tables_bytes)
    uint64_t kda_slab_bytes;               // kda_slab_slots * kda_slot_bytes
    uint64_t mla_kv_slab_bytes;            // gpu_kv_pages_allocated * local_mla_page_bytes
    uint64_t dsa_kv_slab_bytes;            // gpu_kv_pages_allocated * local_dsa_page_bytes
    uint64_t bounds_slab_bytes;            // gpu_kv_pages_allocated * local_bounds_page_bytes
    uint64_t total_kv_slab_bytes;          // mla + dsa + bounds
    uint64_t total_allocated_gpu_bytes;    // arena_and_tables + kda_slab + total_kv_slab
    uint64_t total_budget_committed_bytes; // resident + effective_arena + reserve + kda_slab + total_kv_slab
} SchedPhysicalPlan;

// ============================================================================
// Layer-Coalesced Heterogeneous Batch Descriptor (Up to B_MAX = 64 Rows!)
// ============================================================================
typedef struct alignas(32) SchedRowDesc {
    uint32_t seq_id;             // Owning sequence slot (0..max_seqs-1)
    uint32_t node_id;            // Node index inside sequence's SpecTree (0..15) or prefill chunk
    int32_t  parent_row;         // -1 = read seq's committed KDA root; >= 0 = batch row index
    uint32_t abs_pos;            // Exact absolute logical token position
    uint32_t token_id;           // Input token ID for this row
    uint32_t kda_in_slot;        // Exact KDA slab slot to read (committed root or parent's out slot)
    uint32_t kda_out_slot;       // Exact KDA slab slot to write (ephemeral or promoted via 0-byte swap!)
    uint32_t ancestor_mask;      // Exact causal tree ancestor bitmask within this sequence's nodes
    uint32_t kv_phys_page;       // Physical 256-token KV page for abs_pos (or SCHED_INVALID_SLOT if staged)
    uint32_t kv_page_off;        // Offset 0..255 inside kv_phys_page
    uint32_t flags;              // bit0: is_prefill, bit1: is_tree_node, bit2: write_kv_direct
    union {
        uint32_t reserved;
        uint32_t decode_page;    // Next page reserved for this decode slice, or SCHED_INVALID_SLOT
    };
    uint64_t kv_page_table_ptr;  // Device pointer to sequence's logical->physical KV page table
} SchedRowDesc;

typedef struct SchedSeqBatchSlice {
    uint32_t seq_id;
    uint32_t row_start;          // First row in BatchedStepDescriptor belonging to this sequence
    uint32_t row_count;          // Number of rows for this sequence (1..16)
    uint32_t is_prefill;         // 1 = chunked prefill slice, 0 = decode/SpecTree verify slice
    uint32_t draft_budget;       // Adaptive SpecTree(C) budget assigned to this sequence
    uint32_t kda_root_slot_in;   // Sequence's committed KDA root slot at start of step
} SchedSeqBatchSlice;

typedef struct BatchedStepDescriptor {
    uint64_t           step_epoch;                          // Monotonic step epoch for safe slot retirement
    uint32_t           num_rows;                            // Total heterogeneous rows in batch (0..64)
    uint32_t           num_seqs;                            // Number of distinct sequences in batch (0..16+)
    uint32_t           concurrency_C;                       // Live active decode+prefill concurrency C
    uint32_t           tree_log_decode;                     // Each decode slice shares one accepted output slot
    SchedRowDesc       rows[SCHED_MAX_BATCH_ROWS];          // Per-row execution metadata
    SchedSeqBatchSlice seqs[SCHED_MAX_SEQS];                // Per-sequence slices in this batch
} BatchedStepDescriptor;

// Adaptive SpecTree(C) decision details (for telemetry & testing)
typedef struct SchedAdaptivePlan {
    uint32_t concurrency_C;
    uint32_t budget_per_seq;     // B_seq: C=1->6..12, C=2..4->2..4, C=5..8->1..2, C>8->1
    uint32_t total_batch_rows;   // C * budget_per_seq (clamped <= B_MAX)
    float    est_expert_union;   // Expected unique experts out of 896 for total_batch_rows
} SchedAdaptivePlan;

// Per-sequence verification / commit request for one step
typedef struct SchedSeqCommitReq {
    uint32_t seq_id;
    uint32_t accepted_count;                         // 1..row_count (0 = reject/no-op)
    uint32_t accepted_rows[SCHED_MAX_BATCH_ROWS];    // Batch row indices along winning path or prefill chunk
    uint32_t accepted_tokens[SCHED_MAX_BATCH_ROWS];  // Exact accepted tokens (for prefix cache insertion!)
    uint32_t winning_kda_slot;                       // Final accepted row's kda_out_slot -> 0-BYTE POINTER SWAP!
    uint32_t bonus_token;                            // Next anchor token for next decode step
    uint32_t finish_seq;                             // 1 if EOS/max_tokens reached
} SchedSeqCommitReq;

// Prefix-cache lookup result
typedef struct SchedPrefixMatch {
    uint32_t matched_blocks;     // Number of exact 256-token blocks matched
    uint32_t matched_tokens;     // Full-block tokens plus the restored partial tip, if any
    uint32_t kda_ckpt_slot;      // Exact KDA+conv checkpoint slot at matched_tokens (or INVALID if 0)
    uint64_t cache_node_id;      // Internal radix node id of deepest matched block
} SchedPrefixMatch;

// Per-sequence public snapshot (read-only inspection)
typedef struct SchedSeqInfo {
    uint32_t          seq_id;
    SchedSeqLifecycle state;
    uint32_t          committed_pos;
    uint32_t          prompt_len;
    uint32_t          prefill_done;
    uint32_t          generated_tokens;
    uint32_t          kda_root_slot;
    uint64_t          kda_root_gen;
    uint32_t          num_kv_pages;
    uint64_t          rng_seed;
    uint64_t          rng_step;
    uint32_t          prefix_cached_tokens;
    uint32_t          all_pages_replicated;
} SchedSeqInfo;

typedef struct SchedEngine SchedEngine;

// ============================================================================
// 1. Engine & Ownership Lifecycle
// ============================================================================
// SCHED_V7_DECISION_POLICY_VERSION of the linked scheduler, including the admission bit and quote revision when the cap is on.
uint32_t sched_v7_decision_policy_version(uint32_t kv_admission_cap);
SchedConfig sched_v7_default_config(uint32_t kv_precision);
SchedStatus sched_v7_compute_physical_plan(const SchedConfig* cfg, SchedPhysicalPlan* out_plan);
SchedStatus sched_v7_init(const SchedConfig* cfg, SchedEngine** out_eng);
void        sched_v7_free(SchedEngine* eng);
void        sched_v7_get_mem_usage(const SchedEngine* eng, SchedMemUsage* out_usage);
// Replicated head-page counters, O(1), lockstep state (equal on every rank), all 0 without a replicated pool:
//   out_evictions:     prefix-cache leaves evicted to give a head page (logical page < 8) a replicated page;
//   out_sharded_heads: head pages allocated sharded by a shortage: the replicated pool was empty, or an NVMe restore
//                      (which restores sharded pages only);
//   out_long_prompt:   head pages allocated sharded by design for a sequence whose prompt exceeds 2,048 tokens.
void        sched_v7_get_repl_head_stats(const SchedEngine* eng, uint64_t* out_evictions, uint64_t* out_sharded_heads,
                                         uint64_t* out_long_prompt);
void        sched_v7_get_physical_plan(const SchedEngine* eng, SchedPhysicalPlan* out_plan);

// Computes per-page byte footprint for 24 MLA layers (sharded across world_size).
uint64_t    sched_v7_kv_page_bytes(uint32_t num_mla_layers, uint32_t world_size, uint32_t kv_precision);
uint64_t    sched_v7_kda_slot_bytes(uint32_t num_kda_layers);

// ============================================================================
// 2. Sequence Lifecycle, Admission Control & Independent Philox4x32 RNG
// ============================================================================

#if KIMI_TURBO_PREFILL_DYNK
// Set once on an empty scheduler, before the first acquire or restore.
void sched_v7_enable_dynk_prefill(SchedEngine* eng);
#endif

// Admits a new sequence (with optional exact prefix-tree cache lookup!).
// Returns SCHED_ERR_ADMISSION cleanly if memory admission cannot be satisfied even after LRU eviction.
SchedStatus sched_v7_seq_create(
    SchedEngine* eng,
    const uint32_t* prompt_tokens,
    uint32_t prompt_len,
    uint32_t max_new_tokens,
    uint64_t rng_seed,
    uint32_t enable_prefix_cache,
    uint32_t* out_seq_id,
    SchedPrefixMatch* out_prefix_match);

// For an admitted prompt, prefill emits the first output before decode consumes another KV position.
static inline uint32_t sched_v7_serving_max_tokens(uint32_t prompt_len, uint32_t requested, uint32_t context_limit) {
    return requested ? requested : context_limit - prompt_len + 1u;
}

// Read-only at the serving acquire fence. Zero output limit charges KV through the engine's enforced context limit.
SchedStatus sched_v7_check_acquire_capacity(SchedEngine* eng, const uint32_t* prompt,
                                            uint32_t prompt_len, uint32_t max_tokens, uint32_t enable_prefix_cache);
// Can an optional strict-owner restore occupy this many shards while incumbents keep their budgets?
// prepare_restore checks the individual owner buckets.
uint32_t sched_v7_restore_capacity_fits(SchedEngine* eng, uint32_t pages);

// Cancels/finishes a sequence, immediately releasing its KV page refs and retiring its KDA root slot
// safely at the current GPU epoch (zero leaks, zero in-flight reader corruption!).
// If the retirement event cannot be created or recorded, waits for `stream` instead. Any other non-OK result
// (a failed wait, a host allocation failure while queueing the retirements) means nothing was released.
SchedStatus sched_v7_seq_release(SchedEngine* eng, uint32_t seq_id, cudaStream_t stream);
#if KIMI_PARTIAL_TIP_CACHE
// Undo pending output slots before forward. Prepared KV table capacity stays attached.
uint32_t sched_v7_plan_needs_tip_fence(const SchedEngine* eng);
void sched_v7_discard_unlaunched_batch(SchedEngine* eng, const BatchedStepDescriptor* batch);
uint32_t sched_v7_has_pending_tip(const SchedEngine* eng);
uint32_t sched_v7_seq_tip_derived(const SchedEngine* eng, uint32_t sid);
// A serving caller with a live KDA mirror must flush it before requesting tip publication.
uint32_t sched_v7_seq_can_cache_tip(const SchedEngine* eng, uint32_t seq_id);
SchedStatus sched_v7_seq_release_with_tip(SchedEngine* eng, uint32_t seq_id, cudaStream_t stream);
#endif

// Returns the usable RAM match in tokens, its deepest full checkpoint, and a compatible disk search limit.
uint32_t sched_v7_probe_restore(SchedEngine* eng, const uint32_t* tokens, uint32_t len,
                                uint32_t* full_blocks, uint32_t* disk_limit);

// Inspects a sequence's immutable metadata snapshot.
SchedStatus sched_v7_seq_info(const SchedEngine* eng, uint32_t seq_id, SchedSeqInfo* out_info);

// Stops a live sequence from publishing anything further to the exact prefix caches: no later commit, decode or
// prefill of it registers KV pages or KDA checkpoints in the RAM radix cache, and
// sched_v7_seq_prefix_publish_allowed() turns 0 so the engine skips its NVMe spill too. Blocks registered before the
// call stay valid (they were computed exactly). Sticky until the sequence is released; a new sequence in the same
// slot starts publishable. Used for opt-in --turbo Foveated-EDV: once a C=1 verify commits a draft row computed with
// the filtered (lossy) MoE, the sequence's KV and KDA state depend on that request's draft tree and must never be
// served to another request as an exact prefix. Must be called in lockstep on every rank (same seq, same step).
SchedStatus sched_v7_seq_disable_prefix_publish(SchedEngine* eng, uint32_t seq_id);

// 1 if the sequence may still publish to the exact prefix caches (RAM radix / NVMe), 0 after
// sched_v7_seq_disable_prefix_publish or for an invalid / free sequence.
uint32_t    sched_v7_seq_prefix_publish_allowed(const SchedEngine* eng, uint32_t seq_id);

// Advances GPU completion fence and reclaims all retired KDA slots with retire_epoch <= completed_epoch.
// In lockstep reclaim mode a failed wait on an epoch event sets the sticky fault (sched_v7_fault_status).
uint32_t    sched_v7_reclaim_retired_slots(SchedEngine* eng, uint64_t completed_epoch);

// SCHED_OK, or the first error that may have left this rank's scheduler state different from its peers' (a failed
// epoch-event wait in lockstep reclaim, a host allocation failure in a prefix-cache reclaim scan).
// Sticky: afterwards sched_v7_seq_create, sched_v7_c1_prepare_step, sched_v7_build_batch[_active] and
// sched_v7_prepare_writable_kda_root return SCHED_ERR_CUDA. The engine must treat it as fatal on every rank.
SchedStatus sched_v7_fault_status(const SchedEngine* eng);

// Reserves scheduler-owned storage for a prompt of `prompt_len` tokens (SCHED_ERR_OOM on host allocation failure,
// nothing changed) unless the slot the next sched_v7_seq_create will take already has room. That creation then
// allocates nothing for the prompt, so a caller can reserve before a cross-rank vote and create after it.
SchedStatus sched_v7_reserve_prompt_tokens(SchedEngine* eng, uint32_t prompt_len);
uint64_t    sched_v7_current_epoch(const SchedEngine* eng);

// Independent per-sequence 10-round Philox4x32 RNG (bit-exact match to dspark_tree & Tessera!).
double      sched_v7_philox_uniform(uint64_t seed, uint64_t pos, uint32_t id);
double      sched_v7_philox_gumbel(uint64_t seed, uint64_t pos, uint32_t id);
uint32_t    sched_v7_seq_sample_gumbel(SchedEngine* eng, uint32_t seq_id,
                                       const float* logits, uint32_t vocab, float temperature);

// ============================================================================
// 3. Adaptive SpecTree(C) Policy & Layer-Coalesced Continuous Batching
// ============================================================================

// Computes optimal per-sequence SpecTree budget B(C, alpha) for live concurrency C on GB10.
// Host-side fixed point estimates. Acceptance is Q8, marginal experts are Q4.
typedef struct SchedDraftHistory {
    uint32_t acceptance_q8;
    uint32_t experts_q4;
    uint32_t extension_rows;
    // Raw router IDs as bitsets from the most recent verified step.
    uint32_t root_mask[(KIMI_EXPERTS + 31) / 32];
    // Only the first extension_rows masks are current, in batch row order.
    uint32_t extension_masks[SCHED_MAX_TREE_PER_SEQ - 1][(KIMI_EXPERTS + 31) / 32];
} SchedDraftHistory;
typedef struct SchedDraftCandidate {
    uint32_t seq_id;
    uint32_t max_rows;  // Includes the mandatory root.
    SchedDraftHistory history;
} SchedDraftCandidate;

// Global router IDs from one routed layer, in the committed decode batch's row order.
void sched_v7_update_draft_history(const BatchedStepDescriptor* batch, const SchedSeqCommitReq* commits,
                                   const uint32_t* topk_ids, SchedDraftHistory* histories, uint32_t max_seqs);
// Pass all active decode streams, with max_rows = 1 for root-only peers.
// extra_rows is the budget remaining after reserving their roots.
void sched_v7_waterfill(const SchedDraftCandidate* candidates, uint32_t count,
                        uint32_t concurrency, uint32_t extra_rows, uint32_t* rows);

SchedAdaptivePlan sched_v7_adaptive_tree_budget(uint32_t concurrency_C, float ema_accept_rate,
                                                uint32_t max_batch_rows);

// Builds one heterogeneous BatchedStepDescriptor (up to B_MAX=64 rows) coalescing active
// decode SpecTrees + chunked-prefill sequences, allocating ephemeral KDA scratch slots &
// uploading row descriptors to the shared ExecutionArena on GPU!
// Optional per-sequence draft trees: if seq_draft_trees[seq_id] != nullptr, uses its exact
// SpecTree topology; otherwise builds a linear draft / single decode row of length budget_per_seq.
SchedStatus sched_v7_build_batch(
    SchedEngine* eng,
    const uint32_t* seq_tree_nodes,     // Optional [max_seqs] explicit tree node count (or nullptr for adaptive)
    const int32_t* const* seq_parents,  // Optional [max_seqs] -> int32_t[nodes] tree parents
    const uint32_t* const* seq_tokens,  // Optional [max_seqs] -> uint32_t[nodes] candidate tokens
    uint32_t max_prefill_chunk_per_seq, // e.g., 16..32 in mixed prefill+decode batches
    float ema_accept_rate,
    BatchedStepDescriptor* out_batch,
    cudaStream_t stream);

// Same as sched_v7_build_batch, but restricts scheduling exclusively to the caller's
// `active_seq_ids[0..num_active_seqs-1]` subset (omitted live sequences are untouched).
SchedStatus sched_v7_build_batch_active(
    SchedEngine* eng,
    const uint32_t* active_seq_ids,
    uint32_t num_active_seqs,
    const uint32_t* seq_tree_nodes,
    const int32_t* const* seq_parents,
    const uint32_t* const* seq_tokens,
    uint32_t max_prefill_chunk_per_seq,
    float ema_accept_rate,
    BatchedStepDescriptor* out_batch,
    cudaStream_t stream);

typedef struct SchedStagedKv {
    const __nv_bfloat16* mla;
    const __nv_bfloat16* dsa;
    uint32_t row_stride;
} SchedStagedKv;

// Commits winning paths for all sequences in the batch:
//   - Performs 0-BYTE POINTER-SWAP KDA commit (promoting winning_kda_slot -> seq's new root,
//     retiring old root with generation safety, returning rejected speculative slots to free pool!),
//   - Commits newly completed 256-token prefix blocks (refcounted KV page + exact KDA checkpoint!)
//     into the Exact Prefix-Tree Cache when `insert_prefix_cache != 0`!
// Write accepted decode rows to their reserved pages on the commit stream.
SchedStatus sched_v7_commit_staged_batch(
    SchedEngine* eng, const BatchedStepDescriptor* batch, const SchedSeqCommitReq* commits,
    uint32_t num_commits, uint32_t insert_prefix_cache, const SchedStagedKv* kv,
    const float* logs, const __nv_bfloat16* histories, uint64_t stride, cudaStream_t stream);

// Commit is atomic: every rejection, including SCHED_ERR_ADMISSION and
// SCHED_ERR_OOM, leaves the batch's pending KDA slots intact so the caller can
// retry with fewer accepted rows. A caller that drops the step instead must
// call sched_v7_abandon_batch, which retires those slots behind the step epoch
// on `stream` so the sequences can be planned again. It returns SCHED_ERR_STATE
// without changes when an unlogged slice ran in place, because that root has
// already advanced; release such sequences instead.
SchedStatus sched_v7_abandon_batch(SchedEngine* eng, const BatchedStepDescriptor* batch, cudaStream_t stream);

SchedStatus sched_v7_commit_batch_with_logs(
    SchedEngine* eng,
    const BatchedStepDescriptor* batch,
    const SchedSeqCommitReq* commits,
    uint32_t num_commits,
    uint32_t insert_prefix_cache,
    const float* logs, const __nv_bfloat16* histories, uint64_t stride, cudaStream_t stream);

SchedStatus sched_v7_commit_batch(
    SchedEngine* eng,
    const BatchedStepDescriptor* batch,
    const SchedSeqCommitReq* commits,
    uint32_t num_commits,
    uint32_t insert_prefix_cache,
    cudaStream_t stream);

// ============================================================================
// 4. Exact Lossless Multi-Turn Prefix-Tree Cache Controls
// ============================================================================

// Evicts unreferenced LRU leaf blocks until at least `target_free_bytes` are freed (or cache empty).
// Returns total bytes reclaimed.
uint64_t    sched_v7_prefix_cache_evict_lru(SchedEngine* eng, uint64_t target_free_bytes);

// Deterministically reclaims up to `target_slots` exclusively-owned KDA checkpoints from the prefix
// cache while keeping KV pages intact: interior hierarchical thinning first, then the oldest unpinned
// checkpoints, then branch checkpoints (the deepest checkpoint at or above a node with >= 2 children), and only
// then the remaining unpinned checkpoints: one whose slot GPU work may still read (it frees once that work
// completes) or one whose detach would leave a pinned checkpoint in that state without a descendant.
// Returns the number of KDA checkpoint slots released/retired.
uint32_t    sched_v7_prefix_cache_reclaim_kda_slots(SchedEngine* eng, uint32_t target_slots);

// Returns 1 if `seq_id` is eligible for zero-slot in-place non-speculative KDA on the next decode step.
uint32_t    sched_v7_seq_can_inplace_kda(const SchedEngine* eng, uint32_t seq_id);

// Returns count of currently cached 256-token prefix blocks.
uint32_t    sched_v7_prefix_cache_num_blocks(const SchedEngine* eng);

#if KIMI_COALESCE_COLD_PREFIX
// Called after rank-agreed restore. A waiter requests a snapshot on the matching producer.
// Also identifies live decoders whose published boundary releases this follower.
uint32_t sched_v7_cold_prefix_overlap(SchedEngine* eng, const uint32_t* prompt, uint32_t count, uint64_t* decoding);
uint32_t sched_v7_cold_boundary(const SchedEngine* eng, uint32_t sid);
uint32_t sched_v7_cold_prefix_producer(SchedEngine* eng, const uint32_t* prompt, uint32_t count);
#endif

// Probes L1 RAM prefix cache WITHOUT pinning, mutating LRU ticks, or allocating;
// returns deepest matched block count ending on a valid exact KDA checkpoint.
uint32_t    sched_v7_prefix_cache_probe_blocks(
    const SchedEngine* eng,
    const uint32_t* prompt_tokens,
    uint32_t prompt_len);

// Reserves owner-pinned KV pages (logical block b -> global page with gpage % world == b % world)
// and 1 KDA checkpoint slot for restoring blocks [start_block .. end_block-1] from L2 NVMe.
// Reserved pages/slot remain invisible to L1 lookups/eviction until committed or aborted.
// For an NVMe suffix with RAM ancestors, use RestoreAncestors::prepare to hold those ancestors across the reservation.
SchedStatus sched_v7_prefix_cache_prepare_restore(
    SchedEngine* eng,
    uint32_t start_block,
    uint32_t end_block,
    uint32_t* out_kv_pages,
    uint32_t* out_kda_slot);

// Atomically publishes a verified, H2D-uploaded NVMe block chain [start_block .. end_block-1]
// into the L1 radix prefix tree (attaching `kda_slot` at tip block `end_block - 1`).
// On failure (e.g., ancestor block missing), leaves L1 unchanged; caller must call abort_restore.
SchedStatus sched_v7_prefix_cache_commit_restore(
    SchedEngine* eng,
    const uint32_t* prompt_tokens,
    uint32_t start_block,
    uint32_t end_block,
    const uint32_t* kv_pages,
    uint32_t kda_slot);

// Rolls back an uncommitted `sched_v7_prefix_cache_prepare_restore` reservation with zero leaks.
void        sched_v7_prefix_cache_abort_restore(
    SchedEngine* eng,
    uint32_t num_blocks,
    const uint32_t* kv_pages,
    uint32_t kda_slot);

// ============================================================================
// 5. GPU Slab Accessors & Zero-Spill Batched KDA / Pointer-Swap / KV Kernels
// ============================================================================

// Returns device pointer to KDA state slab [kda_slab_slots, num_kda_layers, 16, 128, 128] FP32.
float*         sched_v7_get_kda_state_slab(SchedEngine* eng);
// Returns device pointer to KDA conv_hist slab [kda_slab_slots, num_kda_layers, 9, 2048] BF16.
__nv_bfloat16* sched_v7_get_kda_conv_slab(SchedEngine* eng);
// Returns device pointer to MLA KV page slab [gpu_kv_pages, num_mla_layers, 256, 576] BF16 (nullptr in FP8 mode).
__nv_bfloat16*   sched_v7_get_mla_kv_slab(SchedEngine* eng);
// Returns device pointer to FP8+UE8M0 MLA KV page slab [gpu_kv_pages, num_mla_layers, 256, 594] B (nullptr in BF16 mode).
uint8_t*         sched_v7_get_mla_kv_slab_fp8(SchedEngine* eng);
// Returns device pointer to exact BF16 DSA key slab [gpu_kv_pages, num_mla_layers, 256, 128] BF16.
__nv_bfloat16*   sched_v7_get_dsa_kv_slab(SchedEngine* eng);
// Returns device pointer to certified page bounds slab [gpu_kv_pages, num_mla_layers] CtxV6PageBounds.
CtxV6PageBounds* sched_v7_get_kv_page_bounds_slab(SchedEngine* eng);
uint32_t         sched_v7_get_gpu_kv_pages_allocated(const SchedEngine* eng);
// Returns device pointer to device-resident root indirection table [max_seqs] uint32_t.
uint32_t*      sched_v7_get_seq_kda_roots_dev(SchedEngine* eng);
// Returns device pointer to shared ExecutionArena row descriptors [max_batch_rows].
const SchedRowDesc* sched_v7_get_arena_rows_dev(const SchedEngine* eng);
// Returns device pointer to a sequence's logical->physical KV page table [max_seq_pages].
const uint32_t* sched_v7_get_seq_page_table_dev(const SchedEngine* eng, uint32_t seq_id);
// Returns host copy of a sequence's logical->physical page IDs.
#if KIMI_DSA_PERSIST_BOUNDS
void sched_v7_prefix_bound_ids(const SchedEngine* eng, uint32_t sid, uint32_t full_prefix,
                               uint64_t* ids, uint32_t pages);
#endif
SchedStatus    sched_v7_get_seq_pages_host(const SchedEngine* eng, uint32_t seq_id,
                                           uint32_t* out_pages, uint32_t max_pages, uint32_t* out_n);

// Zero-copy bridge from sched_v7 multi-layer KV slabs to ctx_v6_tree_mla_attend_partial_strided:
//   - Returns base pointer for `mla_layer` inside d_mla_kv_slab ([local_page, num_mla_layers, 256, 576])
//     and exact per-local-page stride in BF16 elements (num_mla_layers * 256 * 576).
SchedStatus    sched_v7_get_mla_layer_view(const SchedEngine* eng, uint32_t mla_layer,
                                           const __nv_bfloat16** out_base,
                                           uint64_t* out_page_stride_elems);
// Translates a sequence's global physical KV page table into a rank-local page table
// Replicas are included only on the canonical owner of the logical page.
// and compact list of logical page indices owned by this rank (`out_owned_logical[0..*out_num_owned-1]`).
SchedStatus    sched_v7_build_rank_local_page_table(const SchedEngine* eng, uint32_t seq_id,
                                                    uint32_t* out_local_pt, uint32_t max_logical_pages,
                                                    uint32_t* out_num_logical,
                                                    uint32_t* out_owned_logical,
                                                    uint32_t* out_num_owned);

// Zero-Spill GPU Kernel: Heterogeneous Batched Tree-KDA + Conv1d across C=1..16 sequences!
// Executes exact Kimi-K3.1-Pro KDA delta-rule recurrence for `layer` across ALL rows in `batch`,
// reading kda_slab[row.kda_in_slot] and writing kda_slab[row.kda_out_slot] with zero cross-seq leaks!
SchedStatus sched_v7_launch_batched_kda_layer(
    SchedEngine* eng,
    const BatchedStepDescriptor* batch,
    uint32_t layer,
    const __nv_bfloat16* d_q_raw,      // [B, 2048]
    const __nv_bfloat16* d_k_raw,      // [B, 2048]
    const __nv_bfloat16* d_v_raw,      // [B, 2048]
    const __nv_bfloat16* d_g_raw,      // [B, 2048]
    const __nv_bfloat16* d_fb_raw,     // [B, 2048]
    const __nv_bfloat16* d_b_raw,      // [B, 16]
    const __nv_bfloat16* d_conv_q,     // [2048, 4]
    const __nv_bfloat16* d_conv_k,     // [2048, 4]
    const __nv_bfloat16* d_conv_v,     // [2048, 4]
    const float*         d_dt_bias,    // [2048]
    const float*         d_a_log,      // [16]
    const __nv_bfloat16* d_o_norm,     // [128]
    __nv_bfloat16*       d_out_bf16,   // [B, 2048]
    cudaStream_t         stream);

// Zero-Spill GPU Kernel: 0-Byte Pointer-Swap KDA Root Commit (updates d_seq_kda_roots[seq_id] = slot!).
SchedStatus sched_v7_launch_pointer_swap_commit(
    SchedEngine* eng,
    const uint32_t* h_seq_ids,
    const uint32_t* h_new_root_slots,
    uint32_t num_swaps,
    cudaStream_t stream);

// Zero-Spill GPU Kernel: Copy/Snapshot one KDA+conv slab slot -> another (used ONLY when initializing
// a fresh zeroed root or cloning a read-only prefix checkpoint on divergence).
SchedStatus sched_v7_launch_kda_slot_zero(
    SchedEngine* eng,
    uint32_t slot,
    cudaStream_t stream);

SchedStatus sched_v7_launch_kda_slot_copy(
    SchedEngine* eng,
    uint32_t dst_slot,
    uint32_t src_slot,
    cudaStream_t stream);

// Zero-Spill GPU Kernel: Write staged MLA KV rows [B, 576] into each accepted row's physical KV page!
SchedStatus sched_v7_launch_batched_mla_kv_write(
    SchedEngine* eng,
    uint32_t mla_layer,
    const __nv_bfloat16* d_kv_rows,    // [B, 576]
    const uint32_t* h_row_indices,     // [num_writes] source row in d_kv_rows
    const uint32_t* h_phys_pages,      // [num_writes] destination physical KV page
    const uint32_t* h_page_offs,       // [num_writes] destination offset 0..255
    uint32_t num_writes,
    cudaStream_t stream);

// Device-pointer variant of batched MLA KV write (zero per-wave H2D copies, arbitrary num_writes)
SchedStatus sched_v7_launch_batched_mla_kv_write_dev(
    SchedEngine* eng,
    uint32_t mla_layer,
    const __nv_bfloat16* d_kv_rows,    // [>= max(d_row_indices)+1, 576]
    const uint32_t* d_row_indices,     // [num_writes] device array
    const uint32_t* d_phys_pages,      // [num_writes] device array
    const uint32_t* d_page_offs,       // [num_writes] device array
    uint32_t num_writes,
    cudaStream_t stream);

// Opt-in in-place KDA update when a sequence runs single-node non-speculative steps
// (`want_nodes == 1`, `!in_prefix_cache`, `refcount == 1`). Eliminates spare out-slots!
SchedStatus sched_v7_set_inplace_non_speculative(SchedEngine* eng, uint32_t enable);
uint32_t    sched_v7_get_inplace_non_speculative(const SchedEngine* eng);

// Multi-rank lockstep reclamation mode: disables asynchronous cudaEventQuery() polling
// inside build/commit/admission/evict so completed_epoch, free_list/owner_free LIFO order,
// and LRU eviction stay 100% deterministic across all TP ranks. completed_epoch only
// advances at explicit synchronized sched_v7_reclaim_retired_slots() calls.
SchedStatus sched_v7_set_lockstep_reclaim(SchedEngine* eng, uint32_t enable);
uint32_t    sched_v7_get_lockstep_reclaim(const SchedEngine* eng);

// Ensures `seq_id`'s `kda_root_slot` is uniquely owned and NOT pinned in the prefix cache
// (cloning slot ownership if currently shared), so C=1 mirror flushes/checkpoints never
// overwrite shared prefix-cache KDA checkpoints.
SchedStatus sched_v7_prepare_writable_kda_root(
    SchedEngine* eng,
    uint32_t seq_id,
    uint32_t* out_writable_slot,
    cudaStream_t stream);

// Ultra-low-overhead C=1 mirror commit (0 speculative KDA slot allocs, 0 heap allocs):
// reserves any new KV pages, updates d_page_table, advances sequence positions/tokens,
// and optionally snapshots a 256-token prefix block boundary if `register_prefix_block != 0`.
SchedStatus sched_v7_fast_c1_commit(
    SchedEngine* eng,
    uint32_t seq_id,
    const uint32_t* tokens,
    uint32_t count,
    uint32_t is_prefill,
    uint32_t register_prefix_block,
    uint32_t* out_kda_sync_slot,
    uint32_t* out_need_kda_sync,
    cudaStream_t stream);

// Two-phase C=1 resource preparation & post-write commit/prefix publication:
//   1) `sched_v7_c1_prepare_step`: reserves KV pages up to `target_end_pos` and prepares a writable
//      KDA root BEFORE forward execution / KDA mutation (never advances positions or registers prefix).
//   2) `sched_v7_c1_finalize_step`: advances positions/tokens and registers prefix checkpoints ONLY
//      AFTER forward, KV slab writes, and KDA state copies succeed.
SchedStatus sched_v7_c1_prepare_step(
    SchedEngine* eng,
    uint32_t seq_id,
    uint32_t target_end_pos,
    uint32_t is_prefill,
    uint32_t prepare_writable_kda,
    uint32_t* out_kda_sync_slot,
    uint32_t* out_need_kda_sync,
    cudaStream_t stream);

SchedStatus sched_v7_c1_finalize_step(
    SchedEngine* eng,
    uint32_t seq_id,
    const uint32_t* tokens,
    uint32_t count,
    uint32_t is_prefill,
    uint32_t register_prefix_block,
    uint32_t kda_sync_slot,
    cudaStream_t stream);

// Interior KDA checkpoints of one merged C=1 prefill pass (sched_v7/prefill_plan.h, KIMI_PREFILL_ONE_PASS):
//   1) `sched_v7_c1_prepare_prefill_pass` in place of sched_v7_c1_prepare_step: if the pass's extra KV pages (to
//      `pass_end`), its `n_ckpt` checkpoint slots and a copy-on-write root are all free now, without reclaiming any
//      prefix-cache entry, it prepares the step to `pass_end` and allocates the slots (`*out_merged` = 1);
//      otherwise it prepares the step to `chunk_end` exactly as sched_v7_c1_prepare_step does (`*out_merged` = 0),
//      so the merge never needs more than the chunk plan at that moment. The decision reads only pool state, which
//      is identical on every rank. `*out_pages_before` is the page count before the call.
//   2) `sched_v7_c1_unprepare_prefill_pass`: shrinks a merged prepare: the slots and the pages beyond `pages_before`
//      return to their pools in reverse allocation order, so the pools are exactly as if only the first
//      `pages_before` pages had been prepared. Used for a prepare not agreed by every rank (back to the pages before
//      it), a merge not taken by every rank and a redone pass (back to the plan's first chunk). The root's
//      copy-on-write stays (same state, private slot), as the chunk's own prepare makes it.
//   3) `sched_v7_c1_finalize_prefill_ckpt`, after the pass was agreed, once per checkpoint in order: advances the
//      prefill by `count` tokens to the checkpoint's page boundary and registers the completed blocks with
//      `ckpt_slot` as their KDA checkpoint (what sched_v7_c1_finalize_step does there with the root). The pass then
//      finalizes its last part with sched_v7_c1_finalize_step as before.
//   4) `sched_v7_c1_release_kda_ckpts`: drops the pass's reference to each slot (the prefix cache keeps its own on
//      a registered one; any other returns to the free list), after its finalize or when the pass did not get there.
//      The forward that wrote the slots, if it ran, has been synchronized.
#define SCHED_V7_C1_MAX_KDA_CKPTS 3u
SchedStatus sched_v7_c1_prepare_prefill_pass(SchedEngine* eng, uint32_t seq_id, uint32_t chunk_end, uint32_t pass_end,
                                             uint32_t n_ckpt, uint32_t* out_kda_sync_slot, uint32_t* out_need_kda_sync,
                                             uint32_t* out_ckpt_slots, uint32_t* out_merged,
                                             uint32_t* out_pages_before, cudaStream_t stream);
void sched_v7_c1_unprepare_prefill_pass(SchedEngine* eng, uint32_t seq_id, uint32_t pages_before,
                                        const uint32_t* ckpt_slots, uint32_t n_ckpt);
uint64_t sched_v7_prefix_reservation_bytes(uint32_t pages);
#if KIMI_PREFILL_SUPERCHUNK
SchedStatus sched_v7_reserve_prefill_prefix(SchedEngine* eng);
void sched_v7_release_prefill_prefix(SchedEngine* eng);
SchedStatus sched_v7_stage_prefill_prefix(SchedEngine* eng, uint32_t seq_id, uint32_t end);
void sched_v7_discard_staged_prefix(SchedEngine* eng);
#endif
SchedStatus sched_v7_c1_finalize_prefill_ckpt(SchedEngine* eng, uint32_t seq_id, uint32_t count, uint32_t ckpt_slot);
void sched_v7_c1_release_kda_ckpts(SchedEngine* eng, const uint32_t* slots, uint32_t n);

// Narrow commit descriptor for steps of at most 16 rows. Its 256-byte layout is
// part of the existing scheduler ABI and must not change.
typedef struct SchedKdaLogSeq {
    uint32_t sid, in_slot, out_slot, row_mask;
} SchedKdaLogSeq;
typedef struct SchedKdaLogBatch {
    SchedKdaLogSeq seqs[KIMI_MAX_DECODE_M];
} SchedKdaLogBatch;

// Wide commit descriptor for steps of 17..64 rows. Row bits index global batch rows.
typedef struct SchedKdaLogSeqWide {
    uint32_t sid, in_slot, out_slot, reserved;
    uint64_t row_mask;
} SchedKdaLogSeqWide;
typedef struct SchedKdaLogBatchWide {
    SchedKdaLogSeqWide seqs[KIMI_MAX_DECODE_M];
} SchedKdaLogBatchWide;
#ifdef __cplusplus
static_assert(sizeof(SchedKdaLogBatch) == 256u, "SchedKdaLogBatch ABI must remain 256 bytes");
static_assert(sizeof(SchedKdaLogBatchWide) == 384u, "SchedKdaLogBatchWide ABI is 384 bytes");
#endif

// Above 16 rows histories holds three [64, 2048] planes of raw Q/K/V.
// A sequence with more than 16 rows must be linear. Logs are indexed by global row.
SchedStatus sched_v7_launch_batched_kda_tree_log(
    SchedEngine* eng,
    const uint32_t* ids,
    const int32_t* parents,
    const uint32_t* d_seq_starts,
    const uint32_t* d_seq_counts,
    uint32_t num_seqs,
    uint32_t total_rows,
    uint32_t layer,
    const __nv_bfloat16* q_raw,
    const __nv_bfloat16* k_raw,
    const __nv_bfloat16* v_raw,
    const __nv_bfloat16* g_raw,
    const __nv_bfloat16* fb_raw,
    const __nv_bfloat16* b_raw,
    const __nv_bfloat16* conv_q,
    const __nv_bfloat16* conv_k,
    const __nv_bfloat16* conv_v,
    const float*         dt_bias,
    const float*         a_log,
    const __nv_bfloat16* o_norm,
    float*               d_kda_y_scratch,
    __nv_bfloat16*       out_bf16,
    uint8_t*             out_fp8,
    uint8_t*             out_fp8_scales,
    float* logs, __nv_bfloat16* histories, cudaStream_t stream);

SchedStatus sched_v7_launch_batched_kda_commit_log(
    SchedEngine* eng, const SchedKdaLogBatch* batch, uint32_t n,
    const float* logs, const __nv_bfloat16* histories, uint64_t layer_stride, cudaStream_t stream);

// Commits logs written by a step of more than 16 rows. The histories use the
// compact three-plane layout and each layer stride covers all 64 rows.
SchedStatus sched_v7_launch_kda_commit_tree_logs_wide(
    SchedEngine* eng, const SchedKdaLogBatchWide* batch, uint32_t n,
    const float* logs, const __nv_bfloat16* histories, uint64_t layer_stride, cudaStream_t stream);

// Single-kernel Split-V=4 single-read Batched KDA + fused O-norm * sigmoid(g) + MXFP8 quant!
SchedStatus sched_v7_launch_batched_kda_step_quant_splitv(
    SchedEngine* eng,
    const uint32_t* d_row_in_slots,
    const uint32_t* d_row_out_slots,
    const uint32_t* d_seq_starts,
    const uint32_t* d_seq_counts,
    uint32_t num_seqs,
    uint32_t total_rows,
    uint32_t layer,
    const __nv_bfloat16* q_raw,      // [B, 2048]
    const __nv_bfloat16* k_raw,      // [B, 2048]
    const __nv_bfloat16* v_raw,      // [B, 2048]
    const __nv_bfloat16* g_raw,      // [B, 2048]
    const __nv_bfloat16* fb_raw,     // [B, 2048]
    const __nv_bfloat16* b_raw,      // [B, 16]
    const __nv_bfloat16* conv_q,     // [2048, 4]
    const __nv_bfloat16* conv_k,     // [2048, 4]
    const __nv_bfloat16* conv_v,     // [2048, 4]
    const float*         dt_bias,    // [2048]
    const float*         a_log,      // [16]
    const __nv_bfloat16* o_norm,     // [128]
    float*               d_kda_y_scratch, // [total_rows, 2048] FP32
    __nv_bfloat16*       out_bf16,   // [B, 2048]
    uint8_t*             out_fp8,    // [B, 2048] (nullable)
    uint8_t*             out_fp8_scales, // [B, 64] (nullable)
    cudaStream_t         stream);

// Single-CTA-per-(head, seq) Batched KDA + fused O-norm * sigmoid(g) + MXFP8 quant
// using exact C=1 4x32 reduction order.
SchedStatus sched_v7_launch_batched_kda_step_quant_exact(
    SchedEngine* eng,
    const uint32_t* d_row_in_slots,
    const uint32_t* d_row_out_slots,
    const uint32_t* d_seq_starts,
    const uint32_t* d_seq_counts,
    uint32_t num_seqs,
    uint32_t total_rows,
    uint32_t layer,
    const __nv_bfloat16* q_raw,
    const __nv_bfloat16* k_raw,
    const __nv_bfloat16* v_raw,
    const __nv_bfloat16* g_raw,
    const __nv_bfloat16* fb_raw,
    const __nv_bfloat16* b_raw,
    const __nv_bfloat16* conv_q,
    const __nv_bfloat16* conv_k,
    const __nv_bfloat16* conv_v,
    const float*         dt_bias,
    const float*         a_log,
    const __nv_bfloat16* o_norm,
    __nv_bfloat16*       out_bf16,
    uint8_t*             out_fp8,
    uint8_t*             out_fp8_scales,
    cudaStream_t         stream);

// Single-CTA-per-(head, seq) Batched KDA + fused O-norm * sigmoid(g) + MXFP8 quant
// using exact ascending 0..127 linear FMA order (matches v5/v7 prefill for B > 16).
SchedStatus sched_v7_launch_batched_kda_step_quant_linear(
    SchedEngine* eng,
    const uint32_t* d_row_in_slots,
    const uint32_t* d_row_out_slots,
    const uint32_t* d_seq_starts,
    const uint32_t* d_seq_counts,
    uint32_t num_seqs,
    uint32_t total_rows,
    uint32_t layer,
    const __nv_bfloat16* q_raw,
    const __nv_bfloat16* k_raw,
    const __nv_bfloat16* v_raw,
    const __nv_bfloat16* g_raw,
    const __nv_bfloat16* fb_raw,
    const __nv_bfloat16* b_raw,
    const __nv_bfloat16* conv_q,
    const __nv_bfloat16* conv_k,
    const __nv_bfloat16* conv_v,
    const float*         dt_bias,
    const float*         a_log,
    const __nv_bfloat16* o_norm,
    __nv_bfloat16*       out_bf16,
    uint8_t*             out_fp8,
    uint8_t*             out_fp8_scales,
    cudaStream_t         stream);

// Fused multi-layer MLA + DSA KV slab write in ONE single kernel launch across all MLA layers!
SchedStatus sched_v7_launch_batched_all_mla_dsa_kv_write(
    SchedEngine* eng,
    const __nv_bfloat16* d_stage_mla_all, // [num_mla_layers, stage_row_stride, 576]
    const __nv_bfloat16* d_stage_dsa_all, // [num_mla_layers, stage_row_stride, 128] (nullable)
    uint32_t stage_row_stride,
    const uint32_t* h_or_d_row_indices,
    const uint32_t* h_or_d_phys_pages,
    const uint32_t* h_or_d_page_offs,
    uint32_t num_writes,
    uint32_t ptrs_are_device,
    cudaStream_t stream);

#ifdef __cplusplus
}
// The engine serializes acquire. The scope covers admission, RAM and disk probes,
// restore, and creation. Published nodes retain only the intersecting metadata.
void sched_v7_set_acquire_images(SchedEngine* eng, std::shared_ptr<const kimi::prefix::Images> images);
#endif
