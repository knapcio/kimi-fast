// kimi_fast.h — Clean C ABI for libkimi_fast.so (Bespoke Kimi-K3.1-Pro + DSpark Engine)
// Target: Kimi-K3.1-Pro (2.8T, exlr8-k1p5) + DSpark on 6x NVIDIA DGX Spark (GB10 sm_121a)
#pragma once

// Route a short C=1 sharded prompt tail through the target's linear decode tree.
#ifndef KIMI_SHORT_SUFFIX_DECODE_PASS
#define KIMI_SHORT_SUFFIX_DECODE_PASS 0
#endif

// In turbo EDV and decode dynamic K, pin every expert for a control token and its direct children (default 1 since
// v1.6.0; acts only with --turbo).
#ifndef KIMI_TURBO_EDV_SPECIAL_GUARD
#define KIMI_TURBO_EDV_SPECIAL_GUARD 1
#endif
#if KIMI_TURBO_EDV_SPECIAL_GUARD != 0 && KIMI_TURBO_EDV_SPECIAL_GUARD != 1
#error "KIMI_TURBO_EDV_SPECIAL_GUARD must be 0 or 1"
#endif

// Under --turbo, defer draft-row control winners to a full-routing root step.
// Off by default because each deferral can cost another target pass.
#ifndef KIMI_TURBO_CONTROL_VETO
#define KIMI_TURBO_CONTROL_VETO 0
#endif
#if KIMI_TURBO_CONTROL_VETO != 0 && KIMI_TURBO_CONTROL_VETO != 1
#error "KIMI_TURBO_CONTROL_VETO must be 0 or 1"
#endif

#include "kimi_wide_copy_switch.h"

#include <stddef.h>
#include <stdint.h>

#if defined(__cplusplus)
#define KIMI_FAST_ALIGN(n) alignas(n)
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
#define KIMI_FAST_ALIGN(n) _Alignas(n)
#else
#define KIMI_FAST_ALIGN(n) __attribute__((aligned(n)))
#endif

#ifdef __cplusplus
extern "C" {
#endif

// ============================================================================
// Fixed Kimi-K3.1-Pro Architecture Constants (TP=6 per-rank geometry)
// ============================================================================
#define KIMI_HIDDEN          7168u
#define KIMI_ROUTED_HIDDEN   3584u
#define KIMI_NUM_LAYERS      93u
#define KIMI_NUM_KDA_LAYERS  69u
#define KIMI_NUM_MLA_LAYERS  24u
#define KIMI_NUM_MOE_LAYERS  92u
#define KIMI_EXPERTS         896u
#define KIMI_TOP_K           16u
#define KIMI_FFN_FULL        3072u
#define KIMI_TP_RANKS        6u
#define KIMI_FFN_TP6         512u   // 3072 / 6 = 512 (exact 4 x 128 blocks)
#define KIMI_SHARED_FFN_FULL 6144u
#define KIMI_SHARED_FFN_TP6  1024u  // 6144 / 6 = 1024 (exact 8 x 128 blocks)
#define KIMI_DENSE_FFN_FULL  33792u
#define KIMI_DENSE_FFN_TP6   5632u  // 33792 / 6 = 5632
#define KIMI_HEADS_FULL      96u
#define KIMI_HEADS_TP6       16u    // 96 / 6 = 16
#define KIMI_HEAD_DIM        128u
#define KIMI_KDA_OUT_TP6     2048u  // 16 * 128
#define KIMI_CONV_WINDOW     4u
#define KIMI_Q_LATENT        1536u
#define KIMI_KV_LATENT       512u
#define KIMI_NOPE_DIM        128u
#define KIMI_ROPE_DIM        64u
#define KIMI_IDX_HEADS       32u
#define KIMI_IDX_DIM         128u
#define KIMI_IDX_KEEP        2048u
#define KIMI_ATTN_RES_BLOCK  12u
#define KIMI_MAX_BANK        8u
#define KIMI_VOCAB           163840u
#define KIMI_MAX_DECODE_M    16u
#define KIMI_ROUTED_FUSE_MAX_ROWS 12u
#define KIMI_MAX_VERIFY_ROWS 64u  // Batched target rows, including anchors
#define KIMI_RDMA_QUARTERS   4u     // 7168 / 4 = 1792 cols per quarter

// Numeric hyperparameters (Kimi-K3.1-Pro exlr8-k1p5 specification)
#define KIMI_RMS_EPS         1e-5f
#define KIMI_L2_EPS          1e-6f
#define KIMI_ROUTE_SCALE     1.0f
#define KIMI_GATE_LB         (-5.0f)
#define KIMI_SITU_BETA       4.0f
#define KIMI_SITU_LIN_BETA   25.0f

// ============================================================================
// kimi-pack Binary Shard Format (2 MiB HOST_NUMA hugepage aligned)
// ============================================================================
#define KIMI_PACK_MAGIC      0x4B494D495041434Bull  // "KIMIPACK"
#define KIMI_PACK_VERSION    1u
#define KIMI_HUGEPAGE_ALIGN  (2ull * 1024ull * 1024ull)

// Contiguous TP6 expert blob size (exact byte layout per expert per rank):
//   gate_k1p5 : 4 * 28 * 64 tiles * 48 B = 344,064 B (336 KiB)
//   up_k1p5   : 4 * 28 * 64 tiles * 48 B = 344,064 B (336 KiB)
//   down_k1p5 : 28 * 4 * 64 tiles * 48 B = 344,064 B (336 KiB)
//   f16 scales: (3584+512)*2 (gate) + (3584+512)*2 (up) + (512+3584)*2 (down) = 24,576 B (24 KiB)
//   Total     : 1,056,768 B (1,032 KiB — 4 KiB aligned!)
#define KIMI_EXPERT_CODES_BYTES   344064u
#define KIMI_EXPERT_SCALES_BYTES  24576u
#define KIMI_EXPERT_STRIDE_BYTES  1056768u

typedef struct KimiPackHeader {
    uint64_t magic;
    uint32_t version;
    uint32_t rank;
    uint32_t world_size;      // 6
    uint32_t num_layers;      // 93
    uint32_t flags;           // bit0: ec_mxfp8, bit1: tp6_contiguous_moe, bit2: int4_dspark
    uint32_t reserved;
    uint64_t total_bytes;     // 2 MiB aligned
    uint64_t dense_off;       // L1 tile-packed MXFP8 / EC-MXFP8 dense weights
    uint64_t shared_k2_off;   // 92x trellis_k2_pmul1x_f16 shared MLP weights
    uint64_t moe_tp6_off;     // 92x [896] contiguous TP6 expert blobs (1,056,768 B each)
    uint64_t dspark_off;      // INT4 DSpark + BF16 Markov shortlist tables
    uint64_t layer_table_off; // Array of 93 KimiLayerOffsets
} KimiPackHeader;

typedef struct KimiLayerOffsets {
    uint32_t is_mla;          // 0 = KDA, 1 = MLA-DSA
    uint32_t is_dense_ffn;    // 1 = layer 0 dense FFN, 0 = MoE
    uint64_t attn_off;        // Offset within dense_off
    uint64_t shared_off;      // Offset within shared_k2_off
    uint64_t moe_off;         // Offset within moe_tp6_off
} KimiLayerOffsets;

// ============================================================================
// Device-Resident StepState (Drives 1 Single Static CUDA Graph — Zero Recapture!)
// ============================================================================
typedef struct KimiStepState {
    KIMI_FAST_ALIGN(64) uint32_t active_rows; // M in 1..16 (runtime dynamic!)
    uint32_t seq_id;                          // Session slot index
    uint32_t kv_len;                          // Current committed KV length (up to 1,048,576)
    uint32_t step_seq;                        // Monotonic step counter for host-one-step-ahead
    uint32_t tokens[KIMI_MAX_DECODE_M];       // Candidate token IDs for verify rows
    uint32_t positions[KIMI_MAX_DECODE_M];    // Absolute position per tree node
    int32_t  tree_parent[KIMI_MAX_DECODE_M];  // Parent index (-1 = committed root) for Tree-KDA
    uint32_t ancestor_mask[KIMI_MAX_DECODE_M];// Bitmask of causal tree ancestors for Tree-MLA
    uint32_t accepted_path[KIMI_MAX_DECODE_M];// Output: accepted tree node indices
    uint32_t accepted_count;                  // Output: number of accepted tokens (1..M)
    uint32_t bonus_token;                     // Output: next anchor token sampled on device
    uint32_t dspark_branches;                 // 1..3 for multi-pass Beam-Tree DSpark
    uint32_t flags;                           // bit0: greedy, bit1: tree_mode, bit2: run_dspark
                                              // device bits 3..5: decode dynamic K level
                                              // device bits 16..31: guarded EDV / decode dynamic K exact-row mask
    uint64_t kv_block_table_ptr;              // Device pointer to paged KV block table
    uint64_t rdma_ctl_ptr;                    // Device pointer to dual-rail IB-verbs control ring
} KimiStepState;

// ============================================================================
// Public C ABI for kimi-serve Frontend Integration
// ============================================================================
typedef struct KimiFastHandle KimiFastHandle;

typedef struct KimiFastConfig {
    uint32_t    rank;
    uint32_t    world_size;          // 6
    uint32_t    max_context;         // up to 1048576 (1M)
    uint32_t    max_batch_rows;      // prefill chunk size (1536 or 3072)
    uint32_t    enable_ec_mxfp8;     // 1 = lossless Huffman MXFP8
    uint32_t    enable_dspark;       // 1 = GPU-resident Beam-Tree DSpark
    uint32_t    enable_l2_prefetch;  // 1 = RDMA-wait paced L2 prefetch
    const char* pack_path;           // Path to rank{r}.kimi (2 MiB aligned)
    const char* rdma_devs;           // e.g. "rocep1s0f0:3,roceP2p1s0f0:3"
    const char* peers;               // Comma-separated peer endpoints
} KimiFastConfig;

typedef enum KimiFastStatus {
    KIMI_FAST_OK               = 0,
    KIMI_FAST_ERR_INVALID_ARG  = -1,
    KIMI_FAST_ERR_OOM          = -2,
    KIMI_FAST_ERR_CUDA         = -3,
    KIMI_FAST_ERR_RDMA         = -4,
    KIMI_FAST_ERR_IO           = -5,
    KIMI_FAST_ERR_FORMAT       = -6
} KimiFastStatus;

KimiFastStatus kimi_fast_init(const KimiFastConfig* cfg, KimiFastHandle** out_handle);

// Versioned init options for kimi_fast_init_v2. Fields are only ever appended; set struct_size to
// sizeof(KimiFastInitOptions) as compiled by the caller (the library rejects sizes it does not know).
typedef struct KimiFastInitOptions {
    uint32_t struct_size;   // sizeof(KimiFastInitOptions)
    uint32_t enable_turbo;  // 1 = opt-in LOSSY W4A8/W6A8 dense decode weights (--turbo; build profile); 0 = MXFP8
    uint32_t kv_admission_cap;  // 1 = guarantee serving KV budgets at acquire, default 0
} KimiFastInitOptions;

// Experimental GLP. Borrowed strings live through init. Bit 0 overrides file alpha.
typedef struct KimiFastGlpOptions {
    uint32_t struct_size, flags;
    float alpha;
    uint32_t reserved;
    const char* path;
    const char* base_ack;  // file-declared organization/name, optionally @revision
} KimiFastGlpOptions;

KimiFastStatus kimi_fast_init_v3(const KimiFastConfig* cfg, const KimiFastInitOptions* opts,
                                 const KimiFastGlpOptions* glp, KimiFastHandle** out_handle);

// GLP + turbo. Pass the same sorted tokenizer IDs as kimi_fast_init_edv_special
// when that symbol is present, otherwise pass nullptr and zero.
KimiFastStatus kimi_fast_init_glp_turbo(const KimiFastConfig* cfg, const KimiFastInitOptions* opts,
                                        const KimiFastGlpOptions* glp, const uint32_t* ids,
                                        uint32_t count, KimiFastHandle** out_handle);

// Dedicated lab handles only. Every rank initializes a collector, followers
// enter kimi_fast_run_follower. Rank zero submits one complete cold prompt
// per call and receives [KIMI_NUM_LAYERS, KIMI_HIDDEN] raw BF16 words.
// No HTTP admission, decode, prefix lookup, publication or GLP projection.
KimiFastStatus kimi_fast_init_collector(const KimiFastConfig* cfg, KimiFastHandle** out_handle,
                                       uint64_t manifests[KIMI_TP_RANKS]);
KimiFastStatus kimi_fast_capture_last(KimiFastHandle* h, const uint32_t* tokens, uint32_t n,
                                       uint16_t* out_bf16, uint64_t out_elements);

// kimi_fast_init plus explicit options. kimi_fast_init(cfg, out) behaves exactly like
// kimi_fast_init_v2(cfg, &{sizeof, 0}, out); it never reads anything beyond the KimiFastConfig fields.
// Callers that need --turbo must resolve this symbol and fail when it is missing (older library).
KimiFastStatus kimi_fast_init_v2(const KimiFastConfig* cfg, const KimiFastInitOptions* opts,
                                 KimiFastHandle** out_handle);

#if KIMI_TURBO_EDV_SPECIAL_GUARD || KIMI_TURBO_CONTROL_VETO
// Turbo init with the tokenizer's sorted, distinct special IDs. Copies the list before returning.
KimiFastStatus kimi_fast_init_edv_special(const KimiFastConfig* cfg, uint32_t kv_admission_cap,
                                         const uint32_t* ids, uint32_t count, KimiFastHandle** out_handle);
#endif

#if KIMI_WIDE_COPY_ADAPTIVE
// Committed bets by row-count upper bound (24, 32, 40, 48, 64), followed by accepted drafts in those buckets.
KimiFastStatus kimi_fast_wide_copy_histogram(KimiFastHandle* h, uint64_t out[10]);
#endif

#if KIMI_TURBO_DECODE_DYNK
// Cumulative committed filtered sequence-steps in base-level order (85, 80, 75, 70, 65, 60).
KimiFastStatus kimi_fast_decode_dynk_histogram(KimiFastHandle* h, uint64_t out[6]);
#endif

// Launches the single static CUDA graph for M in 1..16 verify (+ optional DSpark).
// Supports host-one-step-ahead: returns immediately after updating StepState & launching graph.
// With turbo control veto, retry a rejected multirow step at the same position
// with just its root. A pending veto requires active_rows == 1.
KimiFastStatus kimi_fast_step_verify(KimiFastHandle* h, const KimiStepState* host_state,
                                     uint32_t* out_accepted_tokens, uint32_t* out_num_accepted);

// Runs one prefill chunk (M up to max_batch_rows, aligned to multiple of 6).
KimiFastStatus kimi_fast_prefill_chunk(KimiFastHandle* h, uint32_t seq_id, const uint32_t* tokens,
                                       uint32_t num_tokens, uint32_t start_pos,
                                       uint32_t* out_next_token);

// Optional greedy single-stream prefix checkpoint. A hit rewinds to the exact saved prompt.
// On a miss, out_cached_tokens is zero and out_next_token is unchanged.
KimiFastStatus kimi_fast_single_lookup_prefix(KimiFastHandle* h, const uint32_t* tokens, uint32_t count,
                                              uint32_t* out_cached_tokens, uint32_t* out_next_token);
KimiFastStatus kimi_fast_single_save_prefix(KimiFastHandle* h, const uint32_t* tokens, uint32_t count,
                                            uint32_t next_token);

// Optional variant with the number of prompt tokens from start_pos through the final chunk.
// The TP5 runtime commits a nonfinal chunk without projecting an output token and returns UINT32_MAX.
KimiFastStatus kimi_fast_prefill_chunk_remaining(KimiFastHandle* h, uint32_t seq_id, const uint32_t* tokens,
                                                uint32_t num_tokens, uint32_t start_pos, uint32_t prompt_remaining,
                                                uint32_t* out_next_token);

// Commits the accepted branch of Tree-KDA / Conv / MLA KV state on device.
KimiFastStatus kimi_fast_commit(KimiFastHandle* h, uint32_t seq_id,
                                const uint32_t* accepted_node_indices, uint32_t count);

// Follower ranks (rank 1..world-1): enters lockstep command loop serving rank 0's
// prefill/verify/commit calls until rank 0 sends SHUTDOWN in kimi_fast_free().
KimiFastStatus kimi_fast_run_follower(KimiFastHandle* h);

// Optional v7 additive sampling control (T == 0 -> greedy; T > 0 -> Zero-RDMA FP64 Philox4x32 Gumbel-Max).
// Call on rank 0; broadcasts in lockstep to followers automatically.
KimiFastStatus kimi_fast_set_sampling(KimiFastHandle* h, float temperature, uint64_t seed);

#ifndef KIMI_TOKEN_LOGPROB_DEFINED
#define KIMI_TOKEN_LOGPROB_DEFINED
#define KIMI_MAX_TOP_LOGPROBS 20u

typedef struct KimiTokenLogprob {
    uint32_t token_id;
    float    logprob;
    uint32_t top_k;
    uint32_t reserved;
    uint32_t top_token_ids[KIMI_MAX_TOP_LOGPROBS];
    float    top_logprobs[KIMI_MAX_TOP_LOGPROBS];
} KimiTokenLogprob;
#endif

// Opt-in exact full-vocab top-K logprobs (0 = disabled with zero overhead; 1..20 enabled).
// Set on rank 0 (broadcasts in lockstep to followers); read on rank 0 after prefill_chunk or step_verify.
KimiFastStatus kimi_fast_set_top_logprobs(KimiFastHandle* h, uint32_t top_logprobs);
KimiFastStatus kimi_fast_get_step_logprobs(KimiFastHandle* h, KimiTokenLogprob* out_logprobs,
                                           uint32_t max_tokens, uint32_t* out_count);

void kimi_fast_free(KimiFastHandle* h);

#ifdef __cplusplus
}
#endif
