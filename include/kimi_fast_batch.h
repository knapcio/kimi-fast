// kimi_fast_batch.h — Clean C17 / C++17 Batched Multi-Sequence Serving ABI for libkimi_fast.so
//
// Plug-and-play extension on top of include/kimi_fast.h enabling:
//   - Heterogeneous continuous batching (C = 1..16 concurrent prefill + decode sequences)
//   - Exact 256-token Radix Prefix-Tree Cache (instant TTFT skip via sched_v7)
//   - Per-sequence independent Philox4x32 stochastic sampling (T >= 0, top_p)
//   - Deferred GPU-epoch-safe sequence release (sched_v7_seq_release)
//   - Runtime capability discovery (kimi_fast_query_caps) so frontends never diverge from native limits
//
// Backward compatibility:
//   Frontends probe these symbols dynamically via dlsym(). Older single-stream libkimi_fast.so
//   builds without these symbols continue working identically through include/kimi_fast.h.
#pragma once

#include "kimi_vision_switch.h"

#include <stddef.h>
#include <stdint.h>

#if defined(__cplusplus)
#define KIMI_BATCH_ALIGN(n) alignas(n)
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
#define KIMI_BATCH_ALIGN(n) _Alignas(n)
#else
#define KIMI_BATCH_ALIGN(n) __attribute__((aligned(n)))
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define KIMI_BATCH_ABI_VERSION      1u
#define KIMI_BATCH_MAX_CONCURRENCY  16u
#define KIMI_BATCH_MAX_STEP_TOKENS  16u

// Extended status codes (0 = OK; -1..-6 match KimiFastStatus in kimi_fast.h)
#define KIMI_BATCH_OK               0
#define KIMI_BATCH_ERR_INVALID_ARG  (-1)
#define KIMI_BATCH_ERR_OOM          (-2)
#define KIMI_BATCH_ERR_CUDA         (-3)
#define KIMI_BATCH_ERR_RDMA         (-4)
#define KIMI_BATCH_ERR_IO           (-5)
#define KIMI_BATCH_ERR_FORMAT       (-6)
#define KIMI_BATCH_ERR_ADMISSION    (-10)  // Transient KV/slot admission backpressure
#define KIMI_BATCH_ERR_NOT_FOUND    (-11)  // Unknown or already-released seq_id
#define KIMI_BATCH_ERR_STATE        (-12)  // Invalid sequence lifecycle state
#define KIMI_BATCH_ERR_HOST_OOM     (-13)  // A rank could not allocate host memory for this request;
                                           // every rank rejected it before creating any state.
                                           // Added without an ABI version bump: a front must treat it
                                           // as a per-request rejection (not fatal), so deploy the
                                           // front and this library together.
#define KIMI_BATCH_ERR_PREFIX_WAIT  (-14)  // Retry acquire after producer progress or release
#define KIMI_BATCH_ERR_KV_CAP       (-15)  // Lifetime KV budget refused at acquire (per-request overload);
                                           // equals SCHED_ERR_KV_CAP, which acquire passes through.
#define KIMI_BATCH_ERR_VISION_WORKSPACE (-16)  // Retryable image workspace reservation failure.
#if KIMI_VISION
#define KIMI_BATCH_ERR_VISION_PROJECTION (-18) // Projection rejected, CUDA stream successfully drained.
#define KIMI_BATCH_ERR_VISION_TRANSFER  (-17)  // Request-local patch connection, plan or content mismatch.
#endif

// Opaque native engine handle (matches include/kimi_fast.h)
typedef struct KimiFastHandle KimiFastHandle;

// Runtime capabilities returned by kimi_fast_query_caps() (64 bytes, 64-byte aligned)
#define KIMI_CAP_SINGLE_NATIVE_CONTEXT UINT64_C(0x8000000000000000)
typedef struct KimiFastCaps {
    KIMI_BATCH_ALIGN(64) uint32_t abi_version;  // KIMI_BATCH_ABI_VERSION (1)
    uint32_t max_context_tokens;    // Real per-sequence max context (e.g. 262144 or 1048576)
    uint32_t max_concurrency;       // Real max concurrent sequences C (1..KIMI_BATCH_MAX_CONCURRENCY)
    uint32_t supports_t_gt_0;       // 1 = stochastic T > 0 / top_p enabled via per-seq Philox4x32
    uint32_t supports_batching;     // 1 = heterogeneous C=1..16 continuous batching enabled
    uint32_t supports_prefix_cache; // 1 = exact 256-token Radix Prefix-Tree Cache enabled
    uint32_t kv_precision;          // 0 = BF16 exact, 1 = FP8-MLA + BF16-DSA
    uint32_t supports_logprobs;     // 1 = exact full-vocab top-K logprobs (0..20) enabled
    uint64_t kv_pool_tokens;        // Real cluster KV pool capacity in tokens (e.g. 1M..4M BF16 / 7M FP8)
    uint64_t reserved[3];           // [0] vision bit 0, bit 63 native single-stream context; [1..2] vision ranks + 1
} KimiFastCaps;

#if KIMI_VISION
// Host patch storage stays valid through acquire. Rows are contiguous FP32 [gh*gw,3,14,14].
typedef struct KimiVisionImage {
    const float* patches;
    uint64_t num_floats;
    uint32_t gh, gw;
} KimiVisionImage;
// Rank zero may upload concurrently with serving. Keep the returned fd open through
// projection, then close it (also on cancellation). A negative fd rejects only this request.
int kimi_fast_upload_images(KimiFastHandle*, const KimiVisionImage*, uint32_t, uint64_t* ticket,
                            int (*cancel)(const void*), const void* context);
// Under exclusive handle ownership, select the prepared ticket for the next image call, then reset to zero.
void kimi_fast_set_image_upload(KimiFastHandle*, uint64_t ticket);
// Under exclusive handle ownership, borrow a cancellation probe for the synchronous image call.
void kimi_fast_set_image_cancel(KimiFastHandle*, int (*cancel)(const void*), const void* context);
// Single-stream callers install images under the generation lock and clear them with count=0.
int32_t kimi_fast_single_images(KimiFastHandle*, const uint32_t*, uint32_t, const KimiVisionImage*, uint32_t);
// A busy projection slab returns PREFIX_WAIT with its current owner in out_seq_id.
int32_t kimi_fast_seq_acquire_images(KimiFastHandle*, const uint32_t*, uint32_t, uint64_t,
                                     float, float, uint32_t, uint32_t*, uint32_t*,
                                     const KimiVisionImage*, uint32_t);
// hashes[i] is XXH64 of FP32 patch bytes seeded with (gh << 32 | gw) and its complement.
int32_t kimi_fast_seq_acquire_images_hashed(KimiFastHandle*, const uint32_t*, uint32_t, uint64_t,
                                     float, float, uint32_t, uint32_t*, uint32_t*,
                                     const KimiVisionImage*, uint32_t, const uint64_t (*hashes)[2]);
#endif

// Per-sequence result flags in KimiBatchSeqResult::flags
#define KIMI_BATCH_RES_PREFILLING   (1u << 0)  // Sequence executed a prefill chunk (no decode tokens yet)
#define KIMI_BATCH_RES_FINISHED     (1u << 1)  // Sequence reached EOS or max_tokens inside native engine
#define KIMI_BATCH_RES_PREFIX_HIT   (1u << 2)  // Sequence reused prefix-cached blocks on acquire

// Per-sequence result returned by kimi_fast_batch_step() (128 bytes, 64-byte aligned)
typedef struct KimiBatchSeqResult {
    KIMI_BATCH_ALIGN(64) uint32_t seq_id;         // Sequence slot ID
    uint32_t num_tokens;                          // Accepted decode tokens emitted this step (0..16)
    uint32_t tokens[KIMI_BATCH_MAX_STEP_TOKENS];  // Accepted token IDs
    uint32_t drafted_tokens;                      // Speculative draft tokens proposed for this seq
    uint32_t accepted_draft_tokens;               // Speculative draft tokens accepted for this seq
    uint32_t kv_pos;                              // Current committed KV position after this step
    uint32_t flags;                               // KIMI_BATCH_RES_* bitmask
    int32_t  status;                              // 0 = OK, < 0 = per-sequence error
    uint32_t reserved0;
    uint64_t graph_stats[4];                      // KIMI_BATCH_GSTAT_* (0 from older libraries)
} KimiBatchSeqResult;

// KimiBatchSeqResult::graph_stats: cumulative decode CUDA-graph cache counters of the stepping rank, the same in every
// result of a successful step. Observability only.
#define KIMI_BATCH_GSTAT_C1_CAPTURES    0u  // C=1 sharded (> 2048 keys) pass: graphs captured
#define KIMI_BATCH_GSTAT_C1_REPLAYS     1u  // C=1 sharded pass: cached graphs replayed
#define KIMI_BATCH_GSTAT_BATCH_CAPTURES 2u  // batched decode body: graphs captured
#define KIMI_BATCH_GSTAT_BATCH_REPLAYS  3u  // batched decode body: cached graphs replayed

#ifndef KIMI_TOKEN_LOGPROB_DEFINED
#define KIMI_TOKEN_LOGPROB_DEFINED
#define KIMI_MAX_TOP_LOGPROBS 20u

// Exact full-vocab top-K logprob record per generated token (176 bytes).
typedef struct KimiTokenLogprob {
    uint32_t token_id;
    float    logprob;
    uint32_t top_k;
    uint32_t reserved;
    uint32_t top_token_ids[KIMI_MAX_TOP_LOGPROBS];
    float    top_logprobs[KIMI_MAX_TOP_LOGPROBS];
} KimiTokenLogprob;
#endif

#if defined(__cplusplus)
static_assert(sizeof(KimiFastCaps) == 64, "KimiFastCaps ABI size must be 64 bytes");
static_assert(alignof(KimiFastCaps) == 64, "KimiFastCaps ABI align must be 64 bytes");
static_assert(sizeof(KimiBatchSeqResult) == 128, "KimiBatchSeqResult ABI size must be 128 bytes");
static_assert(alignof(KimiBatchSeqResult) == 64, "KimiBatchSeqResult ABI align must be 64 bytes");
static_assert(sizeof(KimiTokenLogprob) == 176, "KimiTokenLogprob ABI size must be 176 bytes");
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(KimiFastCaps) == 64, "KimiFastCaps ABI size must be 64 bytes");
_Static_assert(_Alignof(KimiFastCaps) == 64, "KimiFastCaps ABI align must be 64 bytes");
_Static_assert(sizeof(KimiBatchSeqResult) == 128, "KimiBatchSeqResult ABI size must be 128 bytes");
_Static_assert(_Alignof(KimiBatchSeqResult) == 64, "KimiBatchSeqResult ABI align must be 64 bytes");
_Static_assert(sizeof(KimiTokenLogprob) == 176, "KimiTokenLogprob ABI size must be 176 bytes");
#endif

// Queries real native engine capacity and enabled features.
int32_t kimi_fast_query_caps(KimiFastHandle* h, KimiFastCaps* out_caps);

// Admits a new sequence into sched_v7, querying the exact 256-token Radix Prefix-Tree Cache.
// Returns KIMI_BATCH_OK (0) on success, KIMI_BATCH_ERR_ADMISSION (-10) under temporary KV/slot
// backpressure, KIMI_BATCH_ERR_PREFIX_WAIT (-14) while a matching producer is active (other prompts
// may still be admitted, out_seq_id identifies the producer to watch), KIMI_BATCH_ERR_HOST_OOM (-13)
// when some rank could not allocate this request's host buffers (the request is rejected on every
// rank and the engine stays usable), KIMI_BATCH_ERR_KV_CAP (-15) when the request would overbook
// the shared KV pool, or < 0 on hard error.
int32_t kimi_fast_seq_acquire(
    KimiFastHandle* h,
    const uint32_t* prompt_tokens,
    uint32_t n_prompt,
    uint64_t seed,
    float temp,
    float top_p,
    uint32_t max_tokens,
    uint32_t* out_seq_id,
    uint32_t* out_prefix_hit_tokens);

// Executes ONE heterogeneous continuous-batching step across up to KIMI_BATCH_MAX_CONCURRENCY (16)
// active sequences (mixing chunked prefill slices and SpecTree/decode rows in a single forward pass).
// Writes one KimiBatchSeqResult per active sequence into out_results[0..n_active-1].
int32_t kimi_fast_batch_step(
    KimiFastHandle* h,
    const uint32_t* active_seqs,
    uint32_t n_active,
    KimiBatchSeqResult* out_results);

// Optional wide result extension. The first 16 tokens remain inline. When
// num_tokens exceeds 16, tail[i] contains the remaining tokens for result i.
#define KIMI_BATCH_TAIL_TOKENS 48u
// For a single stepped sequence, cap wide commits at the first sampled stop ID, included in the result.
int32_t kimi_fast_batch_step_wide_stops(KimiFastHandle* h, const uint32_t* active_seqs, uint32_t n_active,
                                       KimiBatchSeqResult* out_results, uint32_t (*tail)[KIMI_BATCH_TAIL_TOKENS],
                                       const uint32_t* stop_ids, uint32_t n_stops);
int32_t kimi_fast_batch_step_wide(KimiFastHandle* h, const uint32_t* active_seqs, uint32_t n_active,
                                 KimiBatchSeqResult* out_results, uint32_t (*tail)[KIMI_BATCH_TAIL_TOKENS]);

// Releases a finished or cancelled sequence via deferred GPU-safe epoch retirement (sched_v7_seq_release).
int32_t kimi_fast_seq_release(KimiFastHandle* h, uint32_t seq_id);

// Configures opt-in exact top-K logprobs for seq_id (0 = disabled, 1..20 = top-K).
int32_t kimi_fast_seq_set_logprobs(KimiFastHandle* h, uint32_t seq_id, uint32_t top_logprobs);

// Reads exact top-K logprobs emitted by the most recent kimi_fast_batch_step() for seq_id.
int32_t kimi_fast_seq_step_logprobs(
    KimiFastHandle* h,
    uint32_t seq_id,
    KimiTokenLogprob* out_logprobs,
    uint32_t max_tokens,
    uint32_t* out_count);

#ifdef __cplusplus
}
#endif
