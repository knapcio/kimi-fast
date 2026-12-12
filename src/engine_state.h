#pragma once
// engine_state.h — Shared internal state, workspaces, and declarations for libkimi_fast.so
#include "kimi_fast.h"
#include "kimi_fast_batch.h"
#include "kimi_kernels.cuh"
#include "moe_fc1_btab.cuh"
#include "decode_pipeline.h"
#include "decode_l2_prefetch.h"
#include "kimi_moe_decode_wht.h"
#include "kimi_loader.h"
#include "kimi_comm_v5_ext.h"
#include "kimi_pack_bridge.h"
#include "turbo_boot.h"
#include "z2b_boot.h"
#include "edv_special.h"
#include "startup_digest.h"
#include "short_suffix.h"
#include "remote_kv_cache.h"
#include "uu_bitmap.h"
#include "c1_residual_fusion.h"
#include "longctx_ctrl.h"
#include "mla_local_mirror.h"
#include "kimi_turbo.cuh"
#include "kimi_w6a8_reg80.cuh"
#include "kimi_dspark_tree.h"
#if KIMI_TREE_DEEP_CHAIN
#include "../dspark_tree/deep_chain.hpp"
#endif
#include "kimi_spec_boost_v7.h"
#include "../spec_boost_v7/c1_draft_prime.hpp"
#include "../spec_boost_v7/copy_index.hpp"
#include "../spec_boost_v7/seq_irls.hpp"
#include "../spec_boost_v7/seq_sam.hpp"
#include "../spec_boost_v7/session_history.hpp"
#include "../kernels_v5/kda_mla_v5.cuh"
#include "../kernels_v5/moe_prefill_full.cuh"
#include "../ctx_v6/kimi_ctx_v6.h"
#include "../comm_v5/kimi_comm_v5.h"
#include "../comm_v5/comm_ptx_v5.cuh"
#include "../sched_v7/sched_v7.h"
#if KIMI_WIDE_COPY_ADAPTIVE
#include "../spec_boost_v7/wide_copy_policy.hpp"
#endif
#include "../nvme_cache_v8/kimi_nvme_cache.h"
#ifdef KIMI_HAS_PREFILL_V7
#include "kimi_prefill_v7_bridge.h"
#if KIMI_VISION
#include "vision_serving.h"
#endif
#endif

#include <algorithm>
#include <chrono>
#include <memory>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <iterator>
#include <new>
#include <optional>
#include <string>
#include <type_traits>
#include <vector>

namespace kimi {

#if KIMI_L2_PF_WIDE
static constexpr uint32_t DECODE_L2_PREFETCH_BYTES = KIMI_L2_PF_BYTES;
#else
static constexpr uint32_t DECODE_L2_PREFETCH_BYTES = 4u * 1024u * 1024u;
#endif
static constexpr uint32_t PF_CHUNK_MAX = 1024u;

static inline bool engine_env_flag(const char* name, bool def_val) {
    const char* v = std::getenv(name);
    if (!v || !v[0]) return def_val;
    return std::atoi(v) != 0;
}

static inline uint32_t engine_env_u32(const char* name, uint32_t def_val) {
    const char* v = std::getenv(name);
    if (!v || !v[0]) return def_val;
    char* endp = nullptr;
    unsigned long val = std::strtoul(v, &endp, 10);
    return (endp == v) ? def_val : static_cast<uint32_t>(val);
}

static inline uint64_t engine_env_u64(const char* name, uint64_t def_val) {
    const char* v = std::getenv(name);
    if (!v || !v[0]) return def_val;
    char* endp = nullptr;
    unsigned long long val = std::strtoull(v, &endp, 10);
    return (endp == v) ? def_val : static_cast<uint64_t>(val);
}

// Historical boundary of the chunk plan. Exact selector tuning keeps its row grouping.
static constexpr uint32_t SHARDED_PF_2STAGE_MIN_KV = kimi_v7::legacy_dsa_dispatch.two_stage;

// The 5 DSpark draft layers run as draft-only W6A8 (DSparkWeightsRef::draft_w6a8_layers). Draft-side only, so the
// served distribution and the KV cache are unchanged, but every rank must run the same draft format (the draft
// tree and its collectives are rank-replicated): StartupDigest sched_ready bit 24, masked from the NVMe fingerprint.
static constexpr bool KIMI_DSPARK_DRAFT_W6A8 = true;

// Scope of the DSpark margin-IRLS acceptance estimator (compile time, `-DKIMI_IRLS_PER_SEQ=0|1`, default 1).
// 1: every scheduler sequence owns an estimator that starts from the warm prior at acquire and learns only from its
// own verified steps, so a C=1 request's draft trees, verify widths and step boundaries depend only on its own tokens.
// 0: one estimator in the DSpark context is fed by every request (and refit once per batch step at C>1).
// Drafting only; StartupDigest spec_dyn_m bit 26, masked from the NVMe fingerprint.
#ifndef KIMI_IRLS_PER_SEQ
#define KIMI_IRLS_PER_SEQ 1
#endif
constexpr auto kRawIrlsPerSeq = (KIMI_IRLS_PER_SEQ);
static_assert(std::is_integral<std::remove_cv_t<decltype(kRawIrlsPerSeq)>>::value &&
                  !std::is_same<std::remove_cv_t<decltype(kRawIrlsPerSeq)>, bool>::value &&
                  (kRawIrlsPerSeq == 0 || kRawIrlsPerSeq == 1),
              "KIMI_IRLS_PER_SEQ must be the integer constant 0 or 1");
static constexpr bool kIrlsPerSeq = kRawIrlsPerSeq != 0;

// C=1 drafting after a sequence was not alone (compile time, `-DKIMI_C1_RESUME_DRAFT=0|1`, default 1). 1: when a
// sequence returns to the C=1 fast path, its drafter context restarts empty at the committed position and DSpark
// drafting continues. 0: it restarts only after a C=1 wide copy, otherwise the sequence decodes one token per step
// for the rest of the request. Changes verify widths, so StartupDigest spec_dyn_m bit 29 (masked from the NVMe
// fingerprint).
#ifndef KIMI_C1_RESUME_DRAFT
#define KIMI_C1_RESUME_DRAFT 1
#endif
constexpr auto kRawC1ResumeDraft = (KIMI_C1_RESUME_DRAFT);
static_assert(std::is_integral<std::remove_cv_t<decltype(kRawC1ResumeDraft)>>::value &&
                  !std::is_same<std::remove_cv_t<decltype(kRawC1ResumeDraft)>, bool>::value &&
                  (kRawC1ResumeDraft == 0 || kRawC1ResumeDraft == 1),
              "KIMI_C1_RESUME_DRAFT must be the integer constant 0 or 1");
static constexpr bool kC1ResumeDraft = kRawC1ResumeDraft != 0;

// C=1 SAM history convention (compile time, `-DKIMI_SAM_COMMITTED_HISTORY=0|1`, default 1). 1: the session history
// holds exactly the committed tokens (spec_boost_v7/session_history.hpp); one-row steps append their root, a return
// to C=1 rebuilds without the pending root, and SAM queries always append the root. 0: the older history (the
// rebuild ingests the pending root, one-row steps append nothing, queries skip a root equal to the last token).
// Changes draft proposals, so StartupDigest spec_dyn_m bit 31 (masked from the NVMe fingerprint).
#ifndef KIMI_SAM_COMMITTED_HISTORY
#define KIMI_SAM_COMMITTED_HISTORY 1
#endif
constexpr auto kRawSamCommittedHistory = (KIMI_SAM_COMMITTED_HISTORY);
static_assert(std::is_integral<std::remove_cv_t<decltype(kRawSamCommittedHistory)>>::value &&
                  !std::is_same<std::remove_cv_t<decltype(kRawSamCommittedHistory)>, bool>::value &&
                  (kRawSamCommittedHistory == 0 || kRawSamCommittedHistory == 1),
              "KIMI_SAM_COMMITTED_HISTORY must be the integer constant 0 or 1");
static constexpr bool kSamCommittedHistory = kRawSamCommittedHistory != 0;

// Per-sequence SAM copy drafting (compile time, `-DKIMI_BATCH_SAM_DRAFT=0|1`, default 1; spec_boost_v7/seq_sam.hpp).
// 1: every scheduler sequence owns a SAM / skeleton-SAM index of its committed tokens. Batched steps (C=2..16) fuse
// its continuation into the sequence's DSpark tree with the C=1 scoring at the rows the step allotted it, and the
// C=1 path reads and feeds the same index, so a return to C=1 no longer rebuilds the session from the whole history.
// 0: batched steps draft DSpark rows only and the C=1 path keeps one engine session, rebuilt at every switch. Needs
// the committed-only history (KIMI_SAM_COMMITTED_HISTORY=1); otherwise off. Changes draft trees and therefore
// verify rows, so StartupDigest opt_flags bit 10 (masked from the NVMe fingerprint).
#ifndef KIMI_BATCH_SAM_DRAFT
#define KIMI_BATCH_SAM_DRAFT 1
#endif
constexpr auto kRawBatchSamDraft = (KIMI_BATCH_SAM_DRAFT);
static_assert(std::is_integral<std::remove_cv_t<decltype(kRawBatchSamDraft)>>::value &&
                  !std::is_same<std::remove_cv_t<decltype(kRawBatchSamDraft)>, bool>::value &&
                  (kRawBatchSamDraft == 0 || kRawBatchSamDraft == 1),
              "KIMI_BATCH_SAM_DRAFT must be the integer constant 0 or 1");
static constexpr bool kBatchSamDraft = kRawBatchSamDraft != 0 && kSamCommittedHistory;
// The skeleton floor of batched copy drafting (`-DKIMI_BATCH_SAM_SKELETON_FLOOR=0|1`) has its default in two headers;
// the decision-policy version (sched_v7.h) and the fusion (seq_sam.hpp) must see the same setting.
static_assert((spec_boost::kSeqSamSkeletonMinWindow != 0u) == (KIMI_BATCH_SAM_SKELETON_FLOOR != 0),
              "KIMI_BATCH_SAM_SKELETON_FLOOR differs between sched_v7.h and seq_sam.hpp");

// Wide-copy gate (compile time, `-DKIMI_WIDE_COPY_GATE=0|1`, default in sched_v7/sched_v7.h): 1 verifies a copy as
// a wide 17..64-row step only once the committed tail follows its source for spec_boost::copy_gate_min_match tokens
// (spec_boost_v7/copy_index.hpp); 0 bets on every proposal as before. Changes the verify shapes every rank executes,
// so SCHED_V7_DECISION_POLICY_VERSION differs between the settings.
constexpr auto kRawWideCopyGate = (KIMI_WIDE_COPY_GATE);
static_assert(std::is_integral<std::remove_cv_t<decltype(kRawWideCopyGate)>>::value &&
                  !std::is_same<std::remove_cv_t<decltype(kRawWideCopyGate)>, bool>::value &&
                  (kRawWideCopyGate == 0 || kRawWideCopyGate == 1),
              "KIMI_WIDE_COPY_GATE must be the integer constant 0 or 1");
static constexpr bool kWideCopyGate = kRawWideCopyGate != 0;

// Checks of the per-sequence SAM wiring at the engine call sites (`-DKIMI_SEQ_SAM_CHECKS=1`; default 0 compiles them
// out): fusion only on an index that holds exactly the committed tokens, SAM masks only on rows of the tree, the
// bound C=1 index belongs to the sequence being stepped.
#ifndef KIMI_SEQ_SAM_CHECKS
#define KIMI_SEQ_SAM_CHECKS 0
#endif
#if KIMI_SEQ_SAM_CHECKS
#define KIMI_SEQ_SAM_CHECK(cond)                                                                       \
    do {                                                                                               \
        if (!(cond)) {                                                                                 \
            std::fprintf(stderr, "[kimi_fast] per-sequence SAM check failed: %s (%s:%d)\n", #cond,     \
                         __FILE__, __LINE__);                                                          \
            std::abort();                                                                              \
        }                                                                                              \
    } while (0)
#else
#define KIMI_SEQ_SAM_CHECK(cond) do { (void)sizeof(cond); } while (0)
#endif

// TP6 DSpark fc row split of the sharded projection + fc_allgather: ranks 0..1 own 1216 rows, ranks 2..5 own 1184.
inline uint32_t dspark_fc_tp6_offset(uint32_t rank) { return (rank < 2u) ? rank * 1216u : 2432u + (rank - 2u) * 1184u; }
inline uint32_t dspark_fc_tp6_count(uint32_t rank) { return (rank < 2u) ? 1216u : 1184u; }
// The w_fc k-slice tap projection for the head's stored format (draft-only W6 tiles after a KIMI_DSPARK_FC_W6A8
// compact_head, MXFP8 otherwise).
inline auto dspark_fc_kslice_fn(const LoadedDSpark& d) {
#if KIMI_DSPARK_FC_W6A8
    return d.fc_w6 ? &dspark_tree_fc_w6_kslice_state : &dspark_tree_fc_kslice_state;
#else
    (void)d;
    return &dspark_tree_fc_kslice_state;
#endif
}

// Startup cross-rank handshake digest and NVMe fingerprint input: StartupDigest in startup_digest.h.
static_assert(KIMI_NUM_LAYERS <= 32u * kStartupDigestLayerWords, "StartupDigest per-layer bitmaps are too small");

// Captured decode graphs fork work onto the high-priority stream_side. With flags = 0 a graph runs every node at
// the priority of its launch stream (stream_main) and ignores the per-node priorities recorded at capture.
// Scheduling only; outputs are unchanged.
static constexpr unsigned long long KIMI_GRAPH_INSTANTIATE_FLAGS = cudaGraphInstantiateFlagUseNodePriority;

// Lazily allocated chunked-prefill workspace (supports req_m=256 ~85 MiB or 1024 ~330 MiB, reused across prompts!)
struct PrefillWorkspace {
    bool initialized = false;
    bool has_taps    = false;
    uint32_t max_m_cap = 0u;
    void* dev_ptr = nullptr;
    size_t arena_bytes = 0;
    kimi_v5::KdaPrefillScratch kda_sc;
    kimi_v5::MoePrefillScratch moe_sc;

    __nv_bfloat16* bank[KIMI_MAX_BANK + 2] = {};  // [10][M, 7168]
    __nv_bfloat16* norm_bf16  = nullptr;          // [M, 7168]
    uint8_t*       norm_fp8   = nullptr;          // [M, 7168]
    uint8_t*       norm_sc    = nullptr;          // [M, 224]
    __nv_bfloat16* q_raw      = nullptr;          // [M, 2048]
    __nv_bfloat16* k_raw      = nullptr;          // [M, 2048]
    __nv_bfloat16* v_raw      = nullptr;          // [M, 2048]
    __nv_bfloat16* g_raw      = nullptr;          // [M, 2048]
    __nv_bfloat16* fa_out     = nullptr;          // [M, 128]
    uint8_t*       fa_fp8     = nullptr;          // [M, 128]
    uint8_t*       fa_sc      = nullptr;          // [M, 4]
    __nv_bfloat16* fb_out     = nullptr;          // [M, 2048]
    __nv_bfloat16* b_out      = nullptr;          // [M, 16]
    __nv_bfloat16* attn_out   = nullptr;          // [M, 2048]
    uint8_t*       attn_fp8   = nullptr;          // [M, 2048]
    uint8_t*       attn_sc    = nullptr;          // [M, 64]
    __nv_bfloat16* proj_out   = nullptr;          // [M, 7168]
    __nv_bfloat16* ar_out     = nullptr;          // [M, 7168]
    __nv_bfloat16* mla_qa     = nullptr;          // [M, 1536]
    uint8_t*       mla_qr_fp8 = nullptr;          // [M, 1536]
    uint8_t*       mla_qr_sc  = nullptr;          // [M, 48]
    __nv_bfloat16* mla_qb     = nullptr;          // [M, 3072]
    __nv_bfloat16* mla_kva    = nullptr;          // [M, 576]
    __nv_bfloat16* mla_q_abs  = nullptr;          // [M, 16, 512]
    __nv_bfloat16* mla_q_pe   = nullptr;          // [M, 16, 64]
    __nv_bfloat16* mla_out    = nullptr;          // [M, 16, 512]
    __nv_bfloat16* idx_q      = nullptr;          // [M, 4096]
    __nv_bfloat16* idx_k      = nullptr;          // [M, 128]
    __nv_bfloat16* idx_w      = nullptr;          // [M, 32]
    __nv_bfloat16* dense_gate = nullptr;          // [M, 5632]
    __nv_bfloat16* dense_up   = nullptr;          // [M, 5632]
    uint8_t*       dense_fp8  = nullptr;          // [M, 5632]
    uint8_t*       dense_sc   = nullptr;          // [M, 176]
    __nv_bfloat16* down_loc   = nullptr;          // [M, 608]
    __nv_bfloat16* down_lat   = nullptr;          // [M, 3584]
    __nv_bfloat16* up_loc     = nullptr;          // [M, 1216]
    RouterCand*    r_cands    = nullptr;          // [M, 16]
    float*         r_scr      = nullptr;          // [M, 896]
    uint32_t*      topk_ids   = nullptr;          // [M, 16]
    float*         topk_gates = nullptr;          // [M, 16]
    float*         moe_f32    = nullptr;          // [M, 3584]
    float*         shared_f32 = nullptr;          // [M, 7168]
    float*         ms_in_f32  = nullptr;          // [M, 10752]
    float*         ms_ar_f32  = nullptr;          // [M, 10752]
    uint8_t*       routed_fp8 = nullptr;          // [M, 3584]
    uint8_t*       routed_sc  = nullptr;          // [M, 112]
    __nv_bfloat16* taps[5]    = {};               // [5][M, 7168]
    uint32_t*      d_toks     = nullptr;          // [M]
    __nv_bfloat16* sh_stage_mla = nullptr;        // [M, 576] (normalized MLA KV for sharded prefill)
    __nv_bfloat16* sh_stage_dsa = nullptr;        // [M, 128] (normalized DSA K for sharded prefill)
    uint32_t*      sh_pf_sr     = nullptr;        // [M]
    uint32_t*      sh_pf_pg     = nullptr;        // [M]
    uint32_t*      sh_pf_off    = nullptr;        // [M]


    bool alloc(bool need_taps, uint32_t req_m = PF_CHUNK_MAX);
    void free();
};

// ============================================================================
// v8.3 Shared Infrastructure: Host Staging, 1-Kernel C1 Sync, Batch Page Builder,
// Unique-Union Key Deduplication, and Compact Selected-KV RDMA (SLOT_AUX + BULK)
// ============================================================================
static_assert(KIMI_BATCH_MAX_STEP_TOKENS + KIMI_BATCH_TAIL_TOKENS == SCHED_MAX_BATCH_ROWS);
struct BatchStepGpuMeta {
    int32_t tree_parent[SCHED_MAX_BATCH_ROWS];
    uint32_t num_seqs;
    uint32_t total_rows;
    uint32_t kv_world;
    uint32_t kv_rank;
    uint32_t include_staged;
    uint32_t n_mla_total;
    uint32_t max_lpt_pages;
    uint32_t dsa_needed_any;
    uint32_t uu_num_rows;
    uint32_t sample_count;
    uint32_t max_b_stride;
    uint32_t uu_unique_cap;
    uint32_t seq_id[SCHED_MAX_SEQS];
    uint32_t row_start[SCHED_MAX_SEQS];
    uint32_t row_count[SCHED_MAX_SEQS];
    uint32_t prev_pos[SCHED_MAX_SEQS];
    uint32_t n_lp[SCHED_MAX_SEQS];
    uint32_t need_dsa_seq[SCHED_MAX_SEQS];
    uint32_t is_prefill[SCHED_MAX_SEQS];
    uint32_t sample_rows[SCHED_MAX_BATCH_ROWS];
    uint32_t b_cap;
    uint32_t s_cap;
    uint32_t has_tree_spec;
    uint32_t c1_kv_epoch;  // C=1 sharded pass with KIMI_REMOTE_KV_CACHE: cache epoch (remote_kv_cache.h), else 0
#if KIMI_TURBO_DECODE_DYNK
    uint32_t dynk_count;
    decode_dynk::Segment dynk_segments[SCHED_MAX_BATCH_ROWS / 2];
#endif
};


// Per-sequence serving metadata tracked alongside sched_v7
struct BatchSeqMeta {
#if KIMI_TURBO_CONTROL_VETO
    ControlVeto veto;
#endif
    std::shared_ptr<const prefix::Images> cache_images;
#if KIMI_TURBO_DECODE_DYNK
    decode_dynk::Policy dynk;
#endif
    bool                  active = false;
    uint32_t              seq_id = SCHED_INVALID_SEQ;
    float                 temp = 0.0f;
    float                 top_p = 1.0f;
    uint64_t              seed = 42ull;
    uint32_t              max_tokens = 0u;
    uint32_t              generated = 0u;
    uint32_t              prefix_hit_tokens = 0u;
#if KIMI_DSPARK_CTX_WITH_TIP
    uint64_t              previous_draft_tip = 0u;
#endif
    uint32_t              prefill_pos = 0u;
#if KIMI_COALESCE_COLD_PREFIX
    uint64_t              cold_producers = 0u;  // Live slots whose decode overlaps this follower.
    uint64_t              c1_prefill_rows = 0u;  // rows dispatched, including any redone pass
#endif
    // Concurrent prefill slices granted to other sequences since this sequence's last prefill slice (identical on
    // every rank; sched_v7/prefill_pick.h).
    uint32_t              pf_waited = 0u;
    // Served concurrent prefill slices left before a refused prefill candidate ranks with the others again.
    uint32_t              pf_deferred = 0u;
    uint32_t              nvme_spilled_blocks = 0u;
    uint32_t              next_input_token = 0u;
    uint32_t              top_logprobs = 0u;
    bool                  in_decode = false;
#if KIMI_PARTIAL_TIP_CACHE
    // A mirrored commit makes the scheduler snapshot stale until its writeback succeeds.
    uint64_t              tip_mirror_gen = 0;
    bool                  tip_root_current = true;
#endif
    std::vector<uint32_t> prompt_tokens;
    std::vector<uint32_t> all_tokens;
    uint32_t committed_pos() const {
        return in_decode ? uint32_t(all_tokens.size() - 1u) : prefill_pos;
    }
    std::vector<KimiTokenLogprob> last_logprobs;
    SchedDraftHistory draft_history{176u, 12u * 16u};
    spec_boost::CopyIndex copy_index;
    uint32_t copy_tokens[KIMI_MAX_VERIFY_ROWS - 1u]{};
    uint32_t copy_history_len = 0, copy_count = 0;
    // Proposal and gate verdict at copy_history_len (rank 0; the step log prints it). Derived from all_tokens like
    // copy_count, so nothing here needs carrying across the C=1 / batched paths.
    spec_boost::CopyBet copy_bet{};
#if KIMI_WIDE_COPY_ADAPTIVE
    spec_boost::WideHistory wide_history{};
    spec_boost::WideCounters wide_stats{};
    uint32_t wide_probe_pos = UINT32_MAX;
#endif
#if KIMI_LONE_DECODER_FAST_PATH || KIMI_COALESCE_COLD_PREFIX
    uint32_t lone_writeback_pos = UINT32_MAX;  // Position with a private root after a multi-resident C=1 commit.
#endif
    bool resume_c1 = false;
    bool     projected_taps = false;
    int32_t  dspark_slot        = -1;   // -1 = unallocated; 0..DSPARK_MULTI_KV_SLOTS-1
    uint32_t dspark_kv_min_pos  = 0u;   // Earliest valid KV pos in DSpark multi-slot ring
    uint32_t dspark_kv_len      = 0u;   // Next expected tap pos in DSpark multi-slot
    uint32_t dspark_pending_n   = 0u;   // Pending accepted taps in ba.dspark_acc_taps[dspark_slot] (0..8)
    uint32_t dspark_pending_pos = 0u;   // Absolute pos of first pending tap
};

// Keep the final global router IDs adjacent to the sampled tokens. A single
// DMA can return either the token prefix or both arrays at the existing fence.
struct BatchReadback {
    uint32_t tokens[SCHED_MAX_SEQS];
    uint32_t router_ids[SCHED_MAX_BATCH_ROWS * KIMI_TOP_K];
};

// Pinned host staging block (eliminates unpinned pageable copies & per-array DMA overhead)
struct BatchHostStaging {
    BatchStepGpuMeta meta;
    uint32_t sampled[SCHED_MAX_BATCH_ROWS];
    uint32_t lp_rows[KIMI_BATCH_MAX_CONCURRENCY];
    KimiStepState    step_state;
    uint32_t toks[SCHED_MAX_BATCH_ROWS];
    uint32_t kda_in[SCHED_MAX_BATCH_ROWS];
    uint32_t kda_out[SCHED_MAX_BATCH_ROWS];
    uint32_t kda_st[SCHED_MAX_SEQS];
    uint32_t kda_cnt[SCHED_MAX_SEQS];
    uint32_t pf_sr[SCHED_MAX_BATCH_ROWS];
    uint32_t pf_pg[SCHED_MAX_BATCH_ROWS];
    uint32_t pf_off[SCHED_MAX_BATCH_ROWS];
    const uint32_t* sched_pt_ptrs[SCHED_MAX_SEQS];
    __nv_bfloat16*  sample_src_banks[KIMI_MAX_BANK + 2];
    __nv_bfloat16*  sample_dst_banks[KIMI_MAX_BANK + 2];
    uint32_t ancestor_mask[SCHED_MAX_BATCH_ROWS];
    uint32_t node_depths[SCHED_MAX_BATCH_ROWS];
    uint32_t tap_src_row[SCHED_MAX_BATCH_ROWS];
    uint32_t tap_dst_slot[SCHED_MAX_BATCH_ROWS];
    uint32_t tap_dst_pos[SCHED_MAX_BATCH_ROWS];
    BatchReadback readback;
#if KIMI_TURBO_BATCH_EDV
    MoeEdvSegments edv_segs;  // --turbo batched EDV table of the step (BatchStep::stage_edv_segments)
#endif
};

static inline uint32_t dsa_blks_bucket(uint32_t blks) {
    if (blks == 0u) return 0u;
    if (blks <= 8u)  return 8u;
    if (blks <= 16u) return 16u;
    if (blks <= 32u) return 32u;
    if (blks <= 64u) return 64u;
    return (blks + 31u) & ~31u;
}

struct C1OwnerCounts {
    uint32_t pages[8]{}, lengths[8]{};
    uint32_t peak_pages{}, peak_tokens{};
    uint32_t graph_bound(uint32_t rows) const;
    void add(uint32_t gp, uint32_t lp, uint32_t tokens, uint32_t world);
};

#if defined(KIMI_HAS_PREFILL_V7) || KIMI_MLA_LOCAL_MIRROR
cudaError_t host_mem_available_bytes(uint64_t& available);
#endif

// Lazily allocated continuous-batching GPU scratch (B <= 64 rows, lazy moe_sc saves 124.8 MiB!)
struct BatchExecArena {
    static constexpr uint32_t MAX_B = SCHED_MAX_BATCH_ROWS;  // 64
    static constexpr uint32_t MAX_LOCAL_VOCAB = 27312u;      // largest per-rank LM-head shard
    bool     initialized = false;
    bool     borrowed = false;
    bool     moe_sc_ready = false;
    bool     h2d_dma_pending = false;
    void*    dev_ptr     = nullptr;
    void*    dsa_scr_ptr = nullptr;
#if KIMI_LONE_DECODER_FAST_PATH
    mutable uint32_t synced_keys = 0u, synced_rows = 0u;  // Watermarks published at rank agreement.
#endif
    uint32_t dsa_scr_cap = 0u;
    uint32_t dsa_scr_rows = 0u;
    uint32_t max_lpt_pages = 0u;
    uint32_t pt_seqs       = SCHED_MAX_SEQS;
    uint32_t world_size    = 1u;
    uint32_t num_mla       = 0u;

    BatchHostStaging* h_staging  = nullptr;
    cudaEvent_t       ev_h2d_dma = nullptr;
    std::vector<uint32_t> tmp_pages_buf;

    kimi_v5::MoePrefillScratch moe_sc;

    __nv_bfloat16* bank[KIMI_MAX_BANK + 2] = {};  // [10][64, 7168]
    __nv_bfloat16* norm_bf16  = nullptr;          // [64, 7168]
    uint8_t*       norm_fp8   = nullptr;          // [64, 7168]
    uint8_t*       norm_sc    = nullptr;          // [64, 224]
    __nv_bfloat16* q_raw      = nullptr;          // [64, 2048]
    __nv_bfloat16* k_raw      = nullptr;          // [64, 2048]
    __nv_bfloat16* v_raw      = nullptr;          // [64, 2048]
    __nv_bfloat16* g_raw      = nullptr;          // [64, 2048]
    __nv_bfloat16* fa_out     = nullptr;          // [64, 128]
    uint8_t*       fa_fp8     = nullptr;          // [64, 128]
    uint8_t*       fa_sc      = nullptr;          // [64, 4]
    __nv_bfloat16* fb_out     = nullptr;          // [64, 2048]
    __nv_bfloat16* b_out      = nullptr;          // [64, 16]
    float*         kda_y_f32  = nullptr;          // [64, 2048] FP32 scratch for split-V=4 KDA
    __nv_bfloat16* attn_out   = nullptr;          // [64, 2048]
    uint8_t*       attn_fp8   = nullptr;          // [64, 2048]
    uint8_t*       attn_sc    = nullptr;          // [64, 64]
    __nv_bfloat16* proj_out   = nullptr;          // [64, 7168]
    __nv_bfloat16* ar_out     = nullptr;          // [64, 7168]
    __nv_bfloat16* mla_qa     = nullptr;          // [64, 1536]
    uint8_t*       mla_qr_fp8 = nullptr;          // [64, 1536]
    uint8_t*       mla_qr_sc  = nullptr;          // [64, 48]
    __nv_bfloat16* mla_qb     = nullptr;          // [64, 3072]
    __nv_bfloat16* mla_kva    = nullptr;          // [64, 576]
    __nv_bfloat16* mla_q_abs  = nullptr;          // [64, 16, 512]
    __nv_bfloat16* mla_q_pe   = nullptr;          // [64, 16, 64]
    __nv_bfloat16* mla_out    = nullptr;          // [64, 16, 512]
    __nv_bfloat16* kv_normed  = nullptr;          // [64, 576]
    __nv_bfloat16* dsa_k_raw  = nullptr;          // [64, 128]
    __nv_bfloat16* dsa_normed = nullptr;          // [64, 128]
    __nv_bfloat16* dsa_q      = nullptr;          // [64, 4096]
    __nv_bfloat16* dsa_w      = nullptr;          // [64, 32]
    __nv_bfloat16* stage_mla  = nullptr;          // [num_mla, 64, 576]
    __nv_bfloat16* stage_dsa  = nullptr;          // [num_mla, 64, 128]
    float*         part_acc   = nullptr;          // [64, 16, 512]
    float*         part_ml    = nullptr;          // [64, 16, 2]
    __nv_bfloat16* shared_kv   = nullptr;         // [2048, 576]
    __nv_bfloat16* gathered_kv = nullptr;         // [16 * 2048, 576] (unique pool up to 32,768 keys)
    uint32_t*      id_slots    = nullptr;         // [2048]
    uint32_t*      dsa_loc_slots  = nullptr;      // [64, 2048]
    uint32_t*      dsa_loc_pos    = nullptr;      // [64, 2048]
    float*         dsa_loc_scores = nullptr;      // [64, 2048]
    uint32_t*      dsa_loc_counts = nullptr;      // [64]
#if KIMI_LONGCTX_CTRL_SLIM_CHECK
    static constexpr size_t ctrl_row_bytes = size_t(rkv::kUniqueRows) * rkv::kRowBytes;
    static constexpr size_t ctrl_check_bytes = ctrl_row_bytes + sizeof(longctx::CheckCounts);
    cudaError_t reserve_ctrl_check(cudaStream_t stream);
    void free_ctrl_check();
    __nv_bfloat16* ctrl_ref = nullptr;
    longctx::CheckCounts* ctrl_counts = nullptr;
    uint64_t ctrl_passes = 0;
#endif
    uint32_t*      dsa_rk_slots   = nullptr;      // [64, world, 2048]
    uint32_t*      dsa_rk_pos     = nullptr;      // [64, world, 2048]
    float*         dsa_rk_scores  = nullptr;      // [64, world, 2048]
    uint32_t*      dsa_rk_counts  = nullptr;      // [64, world]
    uint32_t*      dsa_glb_slots  = nullptr;      // [64, 2048]
    uint32_t*      dsa_glb_pos    = nullptr;      // [64, 2048]
    float*         dsa_glb_scores = nullptr;      // [64, 2048]
    uint32_t*      dsa_glb_counts = nullptr;      // [64]
    uint32_t*      dsa_hist       = nullptr;      // [64, 2048]
    uint32_t*      dsa_meta       = nullptr;      // [64, 4]
    float*         dsa_scr_scores = nullptr;      // [dsa_scr_rows, dsa_scr_cap] (lazy >2K DSA)
    uint32_t*      dsa_scr_pos    = nullptr;      // [dsa_scr_rows, dsa_scr_cap]
    uint32_t*      dsa_scr_slots  = nullptr;      // [dsa_scr_rows, dsa_scr_cap]
    __nv_bfloat16* dense_gate = nullptr;          // [64, 5632]
    __nv_bfloat16* dense_up   = nullptr;          // [64, 5632]
    uint8_t*       dense_fp8  = nullptr;          // [64, 5632]
    uint8_t*       dense_sc   = nullptr;          // [64, 176]
    __nv_bfloat16* down_loc   = nullptr;          // [64, 608]
    __nv_bfloat16* down_lat   = nullptr;          // [64, 3584]
    __nv_bfloat16* up_loc     = nullptr;          // [64, 1216]
    RouterCand*    r_cands    = nullptr;          // [64, 16]
    float*         r_scr      = nullptr;          // [64, 896]
    BatchReadback* readback = nullptr;
    float*         topk_gates = nullptr;          // [64, 16]
    float*         moe_f32    = nullptr;          // [64, 3584]
    float*         shared_f32 = nullptr;          // [64, 7168]
    float*         ms_in_f32  = nullptr;          // [64, 10752]
    float*         ms_ar_f32  = nullptr;          // [64, 10752]
    uint8_t*       routed_fp8 = nullptr;          // [64, 3584]
    uint8_t*       routed_sc  = nullptr;          // [64, 112]
    // Wide verification (17..64 rows): one expert grouping and one shared MLP pass per layer.
    ActiveExpertGroup* wide_groups   = nullptr;   // [KIMI_MOE_WIDE_MAX_GROUPS]
    uint32_t*      wide_num_groups   = nullptr;   // [1]
    uint32_t*      wide_btab         = nullptr;   // [KIMI_MOE_WIDE_MAX_GROUPS, 4, 512]
    float*         wide_partials     = nullptr;   // [64, 16, 3584] FP32
    float*         wide_sh_part      = nullptr;   // [KIMI_SHARED_WIDE_PART_FLOATS]
    uint32_t*      wide_sh_btab      = nullptr;   // [KIMI_SHARED_WIDE_BTAB_WORDS]
    __nv_bfloat16* wide_logits       = nullptr;   // [64, MAX_LOCAL_VOCAB] one LM-head pass for all rows
    uint32_t*      d_toks     = nullptr;          // [64]
    uint32_t*      d_lpt      = nullptr;          // [max_lpt_pages] (C=1 scratch)
    uint32_t*      d_owned    = nullptr;          // [max_lpt_pages]
    uint32_t*      d_gpages   = nullptr;          // [max_lpt_pages]
    uint32_t*      d_dsa_sr   = nullptr;          // [64]
    uint32_t*      d_dsa_pg   = nullptr;          // [64]
    uint32_t*      d_dsa_off  = nullptr;          // [64]
    uint32_t*      d_kda_in   = nullptr;          // [64]
    uint32_t*      d_kda_out  = nullptr;          // [64]
    uint32_t*      d_kda_st   = nullptr;          // [64]
    uint32_t*      d_kda_cnt  = nullptr;          // [64]

    // Unique-Union + Batch GPU Metadata & Page Builder Arrays
    uint64_t* uu_buf_A            = nullptr;      // [16, 2048]
    uint64_t* uu_buf_B            = nullptr;      // [16, 2048]
    uint32_t* uu_cnt_A            = nullptr;      // [16]
    uint32_t* uu_cnt_B            = nullptr;      // [16]
    uint64_t* uu_unique_keys      = nullptr;      // [16 * 2048]
    uint32_t* uu_owner_offs       = nullptr;      // [8]
    uint32_t* uu_owner_cnts       = nullptr;      // [8]
    uint32_t* uu_meta             = nullptr;      // [8]
    const uint32_t** uu_seq_gpages_ptrs = nullptr; // [SCHED_MAX_SEQS]
    uint32_t* uu_seq_n_gp         = nullptr;      // [SCHED_MAX_SEQS]
    uint32_t* uu_row_seq          = nullptr;      // [64]
    uint32_t* uu_row_mode         = nullptr;      // [64]
    uint32_t* uu_row_comm         = nullptr;      // [64]
    uint32_t* uu_remap_slots      = nullptr;      // [64, 2048]
    uint32_t* uu_row_out_cnts     = nullptr;      // [64]
    const uint32_t** d_sched_pt_ptrs = nullptr;   // [SCHED_MAX_SEQS]
    uint32_t* d_batch_lpt         = nullptr;      // [pt_seqs, max_lpt_pages]
    uint32_t* d_batch_owned       = nullptr;      // [pt_seqs, max_lpt_pages]
    uint32_t* d_batch_gpages      = nullptr;      // [pt_seqs, max_lpt_pages]
    CtxV6BatchSeqMlaDesc*      d_batch_mla_descs  = nullptr; // [num_mla, SCHED_MAX_SEQS]
    CtxV6BatchDsaSeqDesc*      d_batch_dsa_descs  = nullptr; // [num_mla, SCHED_MAX_SEQS]
    CtxV6BatchGatheredSeqDesc* d_batch_gath_descs = nullptr; // [num_mla, SCHED_MAX_SEQS]
    uint32_t* d_row_seq_map       = nullptr;      // [64]
    BatchStepGpuMeta* d_step_meta = nullptr;
    KimiStepState* d_batch_state  = nullptr;      // Dynamic active_rows / tokens for bucketed CUDA Graphs!
    uint32_t* d_sample_rows       = nullptr;      // [MAX_B]
    __nv_bfloat16** d_sample_src_banks = nullptr; // [10]
    __nv_bfloat16** d_sample_dst_banks = nullptr; // [10]
    uint32_t* d_c1_owned_cnt      = nullptr;      // [1]
    uint32_t* d_ancestor_mask     = nullptr;      // [64]
    uint32_t* d_node_depths       = nullptr;      // [64]
    uint32_t* d_tap_src_row       = nullptr;      // [16]
    uint32_t* d_tap_dst_slot      = nullptr;      // [16]
    uint32_t* d_tap_dst_pos       = nullptr;      // [16]
#if KIMI_MLA_LOCAL_MIRROR
    bool mirror_wanted = false;
    __nv_bfloat16* mirror = nullptr;
    mla_mirror::MirrorState mirror_state;
#if KIMI_MLA_MIRROR_COMPACT
    __nv_bfloat16* mirror_lo = nullptr;       // Tier 0 (<=16K), shares gathered_kv + kUniqueRows (162 MiB RKV pool)
    __nv_bfloat16* mirror_hi = nullptr;       // Tier 1 (>16K..32K): borrowed pf_v7_ws.dev_arena or lazy cudaMalloc
    uint32_t       mirror_cap = mla_mirror::base_capacity;
    // A cached address in the prefill arena costs no storage once mirror points back to tier 0.
    bool needs_mirror_hi_release() const { return mirror != mirror_lo || mirror_state.owned_by != UINT32_MAX; }
    uint64_t       mirror_layer_elems() const { return mla_mirror::layer_elems_for(mirror_cap); }
#else
    static constexpr uint32_t mirror_cap = mla_mirror::capacity;
    static constexpr uint64_t mirror_layer_elems() { return mla_mirror::layer_elems; }
#endif
#if KIMI_MLA_LOCAL_MIRROR_CHECK
    unsigned long long* mirror_counts = nullptr;
    uint64_t mirror_passes = 0;
#endif
#endif
#if KIMI_REMOTE_KV_CACHE
    // C=1 sharded pass KV cache: pool rows follow the unique rows in gathered_kv, state block after the above.
    // rkv_wanted is set by the engine before alloc (a sharded multi-rank mesh, where the C=1 sharded pass runs).
    rkv::ArenaView rkv;
    bool           rkv_wanted = false;
#endif
#if KIMI_UNION_BITMAP
    // Bitmap form of the union (uu_bitmap.h): its own allocation, only in an arena of its own. The engine sets the
    // pool's local pages per owner and first replicated local index before alloc (0 = no bitmap).
    ubm::State uu_bm;
    uint32_t   uu_bm_local_pages = 0u;
    uint32_t   uu_bm_repl_base   = 0u;
#endif
    void*          dspark_taps_ptr = nullptr;     // 13.1 MiB slab, reserved at startup (0 B when KIMI_FAST_BATCH_SPEC=0)
    __nv_bfloat16* dspark_taps     = nullptr;     // [5, 16, 7168] BF16 (1.09 MiB)
    __nv_bfloat16* dspark_acc_taps = nullptr;     // [8, 5, 8, 7168] BF16 (4.38 MiB)

    bool wait_h2d_dma() {
        if (h2d_dma_pending && ev_h2d_dma) {
            if (cudaEventSynchronize(ev_h2d_dma) != cudaSuccess) return false;
            h2d_dma_pending = false;
        }
        return true;
    }

    bool mark_h2d_dma(cudaStream_t st) {
        if (!ev_h2d_dma) return true;
        if (cudaEventRecord(ev_h2d_dma, st) != cudaSuccess) return false;
        h2d_dma_pending = true;
        return true;
    }

    bool ensure_moe_sc() {
        if (moe_sc_ready) return true;
        if (!moe_sc.alloc()) return false;
        moe_sc_ready = true;
        return true;
    }


#if KIMI_MLA_LOCAL_MIRROR
    void compute_mirror_layout(uint64_t uniq_rows, uint64_t rkv_rows, bool has_storage,
                               uint64_t& extra_rows, uint64_t& row_off, size_t& tail_bytes) const;
    bool bind_mirror_storage(void* raw_tail, uint64_t mirror_row_off, bool has_storage, cudaStream_t stream);
#endif
    bool alloc(uint32_t ws_ranks, uint32_t n_mla, uint32_t max_seq_pages,
               bool alloc_moe_sc_eager = false, void* storage = nullptr, size_t capacity = 0,
               cudaStream_t stream = nullptr);
    bool needs_dsa_score_scratch_realloc(uint32_t need_keys, uint32_t need_rows = CTX_V6_MAX_TREE_M) const {
        uint32_t rows = std::max<uint32_t>(need_rows, CTX_V6_MAX_TREE_M);
        if (rows > MAX_B) rows = MAX_B;
        return (dsa_scr_ptr == nullptr || need_keys > dsa_scr_cap || rows > dsa_scr_rows);
    }

    bool ensure_dsa_score_scratch(uint32_t need_keys, uint32_t need_rows = CTX_V6_MAX_TREE_M,
                                  bool* out_realloced = nullptr, cudaStream_t sync_stream = nullptr);
    bool ensure_batch_dspark_taps();
    void free();
};

struct ProfileAcc : ProfileSchedule {
    enum Bucket : uint32_t {
        B_EMBED = 0, B_ATTN_RES, B_KDA_DENSE, B_KDA_CORE, B_MLA_DENSE, B_MLA_ATTN,
        B_O_PROJ, B_COMM_ATTN, B_DENSE_FFN, B_RTR_DOWN, B_COMM_DR, B_MOE,
        B_COMM_MS, B_UP_PROJ, B_COMM_UP, B_LM_HEAD, B_OTHER,
#if KIMI_MOE_DOWN_PIPELINED
        B_DOWN_CMS,
#endif
        B_DISPATCH, B_DRAFT, B_KV_KDA_COMMIT, B_SAMPLE, B_SHARED_SIDE, B_COUNT
    };
    using Clock = std::chrono::steady_clock;
    struct Span { cudaEvent_t a; cudaEvent_t b; Bucket bucket; };
    std::vector<cudaEvent_t> pool;
    std::vector<Span> spans;
    size_t used = 0;
    bool overflow = false;
    cudaError_t event_error = cudaSuccess;
    double draft_host_ms = 0, mirror_host_ms = 0;
    Clock::time_point started{};
    uint32_t rows = 0, cap = 0, streams = 0, context = 0;
    const char* path = nullptr;

    ~ProfileAcc() { for (auto e : pool) if (e) cudaEventDestroy(e); }

    bool reserve(uint32_t layers) {
        // Per-layer main and side boundaries, plus the drafter, upload, head and commit.
        // The last two events are reserved for step completion even if stage storage fills.
        pool.resize(32u * layers + 128u);
        spans.reserve(pool.size());
        for (auto& e : pool) if (cudaEventCreate(&e) != cudaSuccess) return false;
        return true;
    }

    void start_wall() {
        path = nullptr;
        draft_host_ms = mirror_host_ms = 0;
        if (due() && !pool.empty()) started = Clock::now();
    }

    Clock::time_point preparation_start() const {
        return every && due() && !pool.empty() ? Clock::now() : Clock::time_point{};
    }

    void begin(const char* label) {
        path = label;
        used = 0;
        spans.clear();
        overflow = false;
        event_error = cudaSuccess;
    }

    cudaEvent_t next_event() {
        if (pool.empty()) return nullptr;  // follower runs the same eager body
        if (used == pool.size() - 2) {
            overflow = true;
            return nullptr;
        }
        return pool[used++];
    }
    cudaEvent_t mark(cudaStream_t st) {
        auto e = next_event();
        if (e) {
            const auto rc = cudaEventRecord(e, st);
            if (rc != cudaSuccess) { event_error = rc; return nullptr; }
        }
        return e;
    }
    void add(cudaEvent_t a, cudaEvent_t b, Bucket bk, bool side = false) {
        if (a && b) spans.push_back({a, b, side ? B_SHARED_SIDE : bk});
    }
    static void cut(ProfileAcc* p, cudaEvent_t& prev, cudaStream_t st, Bucket bk) {
        if (p) {
            auto next = p->mark(st);
            p->add(prev, next, bk);
            prev = next;
        }
    }

    bool timing_error(cudaError_t rc) const {
        std::fprintf(stderr, "[kimi_fast r0] profiling %s step failed: %s\n", path, cudaGetErrorString(rc));
        return false;
    }

    bool report(cudaStream_t main, cudaStream_t side) {
        if (!path || pool.empty()) return true;
        const auto end_main = pool[pool.size() - 2], end_side = pool.back();
        auto rc = event_error;
        if (rc == cudaSuccess) rc = cudaEventRecord(end_main, main);
        if (rc == cudaSuccess) rc = cudaEventRecord(end_side, side);
        if (rc == cudaSuccess) rc = cudaEventSynchronize(end_main);
        if (rc == cudaSuccess) rc = cudaEventSynchronize(end_side);
        if (rc != cudaSuccess) return timing_error(rc);
        if (overflow) {
            std::fprintf(stderr, "[kimi_fast r0] profile event capacity exceeded for %s step\n", path);
            return true;
        }
        const double wall = std::chrono::duration<double, std::milli>(Clock::now() - started).count();
        double ms[B_COUNT] = {};
        for (const auto& s : spans) {
            float dt = 0.0f;
            rc = cudaEventElapsedTime(&dt, s.a, s.b);
            if (rc != cudaSuccess) return timing_error(rc);
            ms[s.bucket] += double(dt);
        }
        double tot = 0.0;
        for (uint32_t i = 0; i < B_SHARED_SIDE; i++) tot += ms[i];
        std::fprintf(stderr,
            "[kimi_fast r%u v7 profile M=%u(cap=%u)] sum=%.2f ms | ares=%.2f kda_d=%.2f kda=%.2f mla_d=%.2f mla=%.2f o=%.2f c_attn=%.2f | "
            "rtr_dn=%.2f c_dr=%.2f moe=%.2f (sh_side=%.2f) c_ms=%.2f "
#if KIMI_MOE_DOWN_PIPELINED
            "down+c_ms_wall=%.2f "
#endif
            "up=%.2f c_up=%.2f dffn=%.2f | lm=%.2f emb=%.2f oth=%.2f"
            " | path=%s streams=%u ctx=%u wall_ms=%.2f dispatch=%.2f draft=%.2f kv_kda_commit=%.2f sample=%.2f draft_host_ms=%.2f mirror_host_ms=%.2f\n",
            0u, rows, cap, tot,
            ms[B_ATTN_RES], ms[B_KDA_DENSE], ms[B_KDA_CORE], ms[B_MLA_DENSE], ms[B_MLA_ATTN],
            ms[B_O_PROJ], ms[B_COMM_ATTN],
            ms[B_RTR_DOWN], ms[B_COMM_DR], ms[B_MOE], ms[B_SHARED_SIDE], ms[B_COMM_MS],
#if KIMI_MOE_DOWN_PIPELINED
            ms[B_DOWN_CMS],
#endif
            ms[B_UP_PROJ], ms[B_COMM_UP], ms[B_DENSE_FFN],
            ms[B_LM_HEAD], ms[B_EMBED], ms[B_OTHER], path, streams, context, wall,
            ms[B_DISPATCH], ms[B_DRAFT], ms[B_KV_KDA_COMMIT], ms[B_SAMPLE], draft_host_ms, mirror_host_ms);
        return true;
    }
};


struct ProfileStages {
    ProfileAcc* prof;
    cudaStream_t st;
    cudaEvent_t prev = prof ? prof->mark(st) : nullptr;
    void cut(ProfileAcc::Bucket bucket) { ProfileAcc::cut(prof, prev, st, bucket); }
};

// Cross-TU CUDA kernel launch wrappers (defined in the TU that owns each device kernel)
void set_mla_multirow_enabled(bool enabled);

void launch_extract_gumbel_f64_ids(
    const KimiLmHeadArgmaxPairF64* pairs, uint32_t* out_ids, uint32_t M, cudaStream_t st);

void launch_batched_dsa_kv_write(
    const __nv_bfloat16* d_dsa_rows, const uint32_t* src_rows,
    const uint32_t* dst_pages, const uint32_t* dst_offs,
    uint32_t num_writes, uint32_t mla_layer, uint32_t num_mla_layers,
    uint32_t rank, uint32_t world_size, uint32_t max_local_pages,
    __nv_bfloat16* d_dsa_slab, cudaStream_t st);

void launch_build_c1_sharded_page_tables(
    const uint32_t* sched_pt, uint32_t num_logical_pages,
    uint32_t world_size, uint32_t rank,
    uint32_t* out_lpt, uint32_t* out_owned,
    uint32_t* out_gpages, uint32_t* out_num_owned, cudaStream_t st);

void launch_c1_copy_dspark_taps(
    const __nv_bfloat16* dspark_taps, __nv_bfloat16* dspark_acc_taps,
    const uint32_t* accepted_path, uint32_t count, cudaStream_t st);

void launch_c1_copy_dspark_ctx_bf16(
    const __nv_bfloat16* src_all, __nv_bfloat16* dst_acc,
    const uint32_t* accepted_path, uint32_t count, cudaStream_t st);

void launch_c1_commit_staged_kv_to_sched(
    __nv_bfloat16* const* stage_mla_ptrs, __nv_bfloat16* const* stage_dsa_ptrs,
    const uint32_t* accepted_path, const uint32_t* seq_page_table,
    uint32_t start_pos, uint32_t count, uint32_t num_mla_layers,
    uint32_t world_size, uint32_t rank, uint32_t max_local_pages,
#if KIMI_MLA_LOCAL_MIRROR
    __nv_bfloat16* mirror,
#endif
    __nv_bfloat16* mla_slab, __nv_bfloat16* dsa_slab, cudaStream_t st
#if KIMI_MLA_LOCAL_MIRROR
    , uint32_t mirror_cap = mla_mirror::capacity
#endif
    );

// Interior KDA checkpoints of one C=1 prefill pass (sched_v7_c1_prefill_pass, sched_v7/prefill_plan.h): after `rows[i]`
// rows of the pass, the recurrent state and conv history of every KDA layer are copied into scheduler KDA slot
// `slots[i]`, reserved before the pass on every rank.
struct PrefillKdaCkpts {
    static constexpr uint32_t kMax = 3u;
    uint32_t n = 0u;
    uint32_t rows[kMax]  = {};
    uint32_t slots[kMax] = {};
};

// Test only (`-DKIMI_PREFILL_ONE_PASS_FORCE_REDO=N`, default 0 = compiled out; needs KIMI_PREFILL_ONE_PASS=1): every
// N-th merged C=1 prefill pass counts as row-coupled on every rank, so the engine redoes it with the chunk plan. The
// count is of merged passes, which run in lockstep, so all ranks force the same passes. Rank 0 logs each forced redo
// and the total at kimi_fast_free. StartupDigest config_flags bit 4 and N in bits 16..31.
#ifndef KIMI_PREFILL_ONE_PASS_FORCE_REDO
#define KIMI_PREFILL_ONE_PASS_FORCE_REDO 0
#endif
static_assert(KIMI_PREFILL_ONE_PASS_FORCE_REDO >= 0 && KIMI_PREFILL_ONE_PASS_FORCE_REDO <= 65535,
              "KIMI_PREFILL_ONE_PASS_FORCE_REDO must be 0 or a period N in 1..65535 (StartupDigest config_flags)");
#if KIMI_PREFILL_ONE_PASS_FORCE_REDO && !KIMI_PREFILL_ONE_PASS
#error "KIMI_PREFILL_ONE_PASS_FORCE_REDO needs KIMI_PREFILL_ONE_PASS=1"
#endif

#ifdef KIMI_HAS_PREFILL_V7
struct KimiEngine;
struct ShardedMlaV7Ctx {
    KimiEngine*     eng;
    const uint32_t* seq_pages;
    uint32_t        kv_world;
    uint32_t        kv_rank;
    uint32_t        include_staged;
    uint32_t        n_mla_total;
    uint32_t        max_local_kv_pages;
    uint32_t        wave_m;
    __nv_bfloat16*  dsa_slab;
    const uint32_t* d_sh_pf_sr;
    const uint32_t* d_sh_pf_pg;
    const uint32_t* d_sh_pf_off;
};

#endif

struct KimiEngine {
    KimiFastConfig cfg{};
    uint32_t num_layers = KIMI_NUM_LAYERS;
    uint32_t vocab_offset = 0;
    uint32_t vocab_count  = 0;
    bool rdma_enabled = false;
    bool tp6_sharded_moe_dense = false;
    bool last_verify_inplace = false;
    bool has_pending_tree_commit = false;
    bool used_pack_v6 = false;
    bool use_prefill_v7 = false;
    bool opt_kda_inter48 = false;
    bool opt_moe_prewht_fc1 = false;
    bool opt_moe_postwht_4pass = false;
    bool weights_v7_repacked = false;
    bool debug_bcast_tree = false;
    TurboBootState* turbo = nullptr;  // non-null only with the opt-in --turbo W4A8/W6A8 dense weights
    Z2bBootState*   z2b   = nullptr;  // default mode (pack_v6, no --turbo): lossless Z2B-MXFP8 dense decode weights

    uint32_t batch_digest_interval = 64u;
    bool     opt_batch_spec           = true;   // KIMI_FAST_BATCH_SPEC (batched DSpark for C=2..16)
    static constexpr uint32_t batch_spec_max_bseq = 8u;
    // C=2..8 verify at most KIMI_MAX_DECODE_M rows (graphed); C=9..16 use the wide path.
    static constexpr uint32_t batch_spec_max_rows = SCHED_MAX_BATCH_ROWS;
    uint32_t batch_spec_window        = 2048u;  // 1024 for sharded pools of at least 2M tokens, otherwise 2048
    uint32_t batch_dspark_slots = 0u;
    uint8_t  dspark_slot_used[DSPARK_MULTI_KV_SLOTS] = {};
    bool opt_v8_profile           = false;
    bool opt_v8_profile_done      = false;
    uint32_t pf_v7_chunk_m        = 4096u;
    uint32_t opt_kda_slots        = 0u;
    static constexpr int32_t opt_decode_split_shared = 1;
    static constexpr float spec_dyn_m4_conf = 0.35f;
    static constexpr float spec_dyn_m8_conf = 0.80f;
    // C=1 adaptive verify horizon (spec_boost_v7/spec_horizon.hpp); never exceeds row_cap. turbo_edv (edv_max_u > 0,
    // --turbo only) prices rows with the Foveated-EDV cost profile; false keeps the default policy unchanged.
    static uint32_t choose_verify_budget(const DSparkDraftTree& tree, bool has_confidence,
                                         uint32_t row_cap, bool static_buckets = true, bool turbo_edv = false);
    uint32_t conc_pf_chunk        = 2048u;  // Page-aligned, bounded by pf_v7_chunk_m and 2048 rows
    static constexpr uint32_t conc_pf_min_rem = 128u;
    static constexpr uint32_t conc_pf_dec_burst = 4u;
    uint32_t conc_pf_dec_budget   = 0u;     // Lockstep decode-burst counter across all ranks
#if KIMI_COALESCE_COLD_PREFIX
    uint32_t cold_slice_cursor = 0u;
#endif
    uint32_t conc_pf_short_rr     = 0u;     // Lockstep round-robin cursor for short-tail peers
    // A C=1 prefill returns to the caller after every page-aligned chunk. Between two such calls the engine-owned
    // single-sequence working state (KDA/conv scratch, ctx_pools, the C=1 DSpark context and SAM session, pending
    // drafter taps) still holds exactly what the sequence's own earlier chunks left, so the next call continues the
    // same run: same chunk plan, same kernels, no state restore. The record is identical on every rank (set and
    // cleared only by lockstep operations): every batch step clears it on entry and only a C=1 prefill of `sid` that
    // returns before the end of the prompt (or with an agreed pre-forward rejection) sets it again; releasing `sid`
    // clears it. Admitting another sequence leaves it alone: acquire touches scheduler pools and the new sequence's
    // tables only.
    // The run does not rely on those clears alone: it also records the working-state stamp (c1_work_gen) it left, and
    // continues only if the stamp is unchanged, i.e. no writer of that state ran on this rank since it paused.
    struct C1PrefillRun {
        uint32_t sid        = SCHED_INVALID_SEQ;
        uint32_t origin_pos = 0u;  // prefill position at which the run's first call started
        uint32_t max_chunk  = 0u;  // chunk bound fixed at that first call
        uint64_t work_gen   = 0u;  // c1_work_gen after the run's last write
        bool     no_merge   = false;  // a merged pass of this run was redone: the rest takes the chunk plan
    };
    C1PrefillRun c1_pf_run;
    // MLA layers of the last pass with interior KDA checkpoints that ran a row-coupled path (PrefillV7RunArgs::
    // out_row_coupled); reset by that pass.
    uint32_t pf_row_coupled = 0u;
#if defined(KIMI_HAS_PREFILL_V7) && KIMI_PREFILL_SUPERCHUNK
    bool pf_super_enabled = false;
    bool pf_segmented_flags = false;
    // The row/page maps live through the sharded forward's asynchronous copies.
    std::vector<uint32_t> pf_super_sr, pf_super_pg, pf_super_off, pf_super_lps;
#endif
    // Scheduler replicated head-page counters last seen by the rank-0 release log, and the number of changes seen.
    uint64_t repl_logged_evictions = 0u;
    uint64_t repl_logged_fallbacks = 0u;
    uint64_t repl_logged_long      = 0u;
    uint64_t repl_log_changes      = 0u;
#if KIMI_PREFILL_ONE_PASS_FORCE_REDO
    uint64_t pf_merged_passes = 0u;   // merged passes voted on so far (lockstep on every rank)
    uint64_t pf_forced_redos  = 0u;   // of those, forced to count as row-coupled
    uint32_t pf_vote_sid      = 0u;   // sequence and length of the merged pass being voted on (for the log)
    uint32_t pf_vote_len      = 0u;
#endif
    // Stamp of the single-sequence working state. Every function that writes it calls touch_c1_work() first: the
    // forwards (exec_prefill_local, exec_verify_local, exec_commit_local, exec_prefill_sharded_v8,
    // exec_batched_forward_v8) and the restores (sync_kda_slot_to_engine, sync_sched_pages_to_ctx_pools,
    // reset_dspark_ctx). That covers the single-session API (prefill / verify / commit, on rank 0 and on followers),
    // C=1 decode, wide and isolated copies, the concurrent prefill slice, decode bursts and batched steps. These run
    // in lockstep, so whether the stamp moved since a run paused is the same on every rank.
    uint64_t c1_work_gen = 0u;
#if KIMI_W6A8_REG80 && KIMI_W6A8_REG80_CHECK
    uint64_t w6_check_steps = 0;
    bool w6_check_report(bool release);
#endif
#if KIMI_REMOTE_KV_CACHE || KIMI_MLA_LOCAL_MIRROR || KIMI_MLA_RANK_PARTIAL_LSE
    // C=1 sharded pass state across consecutive C=1 decode steps of one sequence with no other writer of the working
    // state in between (remote_kv_cache.h): the KV cache ticket (which also keys the KIMI_MLA_LOCAL_MIRROR contents),
    // or only the post-launch failure fence of a KIMI_MLA_RANK_PARTIAL_LSE build without either.
    rkv::C1PassState c1_pass_state;
#endif
#if KIMI_DSPARK_CTX_WITH_TIP
    // The live single-slot ring and its pending taps survive writes to target-only scratch.
    uint32_t draft_tip_owner = SCHED_INVALID_SEQ;
    uint32_t draft_tip_pos = 0;
    bool holds_draft_tip(uint32_t sid, uint32_t pos) const {
        return draft_tip_owner == sid && draft_tip_pos == pos;
    }
    void note_draft_tip(uint32_t sid, uint32_t pos) {
        draft_tip_owner = sid;
        draft_tip_pos = pos;
    }
#endif
    void touch_c1_draft_work() {
#if KIMI_DSPARK_CTX_WITH_TIP
        draft_tip_owner = SCHED_INVALID_SEQ;
#endif
        touch_c1_work();
    }
    void touch_c1_work() {
        ++c1_work_gen;
        c1_pf_run = C1PrefillRun{};
    }

    // v8 Continuous Batching (C=1..16) + 1M-3M 6-Way Sharded BF16 KV + 256-Tok Radix Prefix Cache!
    SchedEngine*   sched = nullptr;
#if KIMI_LONGCTX_CTRL_SLIM
    uint8_t longctx_mode = 0u;  // common capabilities from the boot reservation vote
#endif
    BatchExecArena batch_arena;
    bool           batch_arena_ptrs_bound = false;
    BatchSeqMeta   batch_seqs[SCHED_MAX_SEQS];
    spec_boost::SeqIrlsTable<SCHED_MAX_SEQS> irls_table;  // Used only with kIrlsPerSeq
    uint32_t       max_concurrency      = KIMI_BATCH_MAX_CONCURRENCY;
    uint32_t       kv_pool_tokens       = 262144u;
    bool           kv_admission_cap = false;
    uint32_t       max_context_tokens   = 262144u;
    uint32_t       max_seq_pages        = 1024u;
    bool           sharded_kv           = false;
    uint32_t       c1_mirror_seq_id     = SCHED_INVALID_SEQ;
    spec_boost::C1DraftPrime c1_prime;
    uint64_t       batch_step_seq       = 0ull;

    // Opt-in L2 NVMe Prefix-Tree Block Cache (disabled unless KIMI_FAST_NVME_CACHE_DIR is set)
    NvmeCacheHandle*     nvme_cache           = nullptr;
    uint64_t             nvme_env_fingerprint = 0ull;
    uint32_t             nvme_min_prompt_toks = 2048u;
#if defined(KIMI_PREFILL_NEAR_TAIL_CKPT) && KIMI_PREFILL_NEAR_TAIL_CKPT
    std::vector<uint32_t> nvme_spill_pages;
#endif
    std::vector<uint8_t> nvme_stage_kv;
    std::vector<uint8_t> nvme_stage_kda;
    mla_mirror::RamPlan ram_plan;

    void charge_serving_buffers();
    void charge_sequence_buffers();
    void resize_nvme_staging(const SchedPhysicalPlan& plan) {
        ram_plan.resize(mla_mirror::RamPlan::nvme_kv, nvme_stage_kv, plan.local_total_page_bytes);
        ram_plan.resize(mla_mirror::RamPlan::nvme_kda, nvme_stage_kda, plan.kda_slot_bytes);
    }

    struct BatchGraphKey {
        bool all_pages_replicated = false;
        uint32_t s_cap        = 0u;
        uint32_t b_cap        = 0u;
        uint32_t any_dsa      = 0u;
        uint32_t sharded_mode = 0u;
        uint32_t max_blks_bkt = 0u;
        uint32_t max_eff_bkt  = 0u;
        uint32_t max_own_bkt  = 0u;
        uint32_t dsa_scr_cap  = 0u;
        uint32_t dsa_scr_rows = 0u;
        uint32_t flags_bits   = 0u;  // bit0=kda_splitv, bit1=rtr_overlap, bit2=bucket_b, bit3..4=decode_split_shared, bit5=tree_spec, bit6=capture_taps, bit7=short routed decode, bit9=tree_log_decode
        bool operator==(const BatchGraphKey& o) const {
            return all_pages_replicated == o.all_pages_replicated &&
                   s_cap == o.s_cap && b_cap == o.b_cap && any_dsa == o.any_dsa &&
                   sharded_mode == o.sharded_mode && max_blks_bkt == o.max_blks_bkt &&
                   max_eff_bkt == o.max_eff_bkt && max_own_bkt == o.max_own_bkt &&
                   dsa_scr_cap == o.dsa_scr_cap && dsa_scr_rows == o.dsa_scr_rows &&
                   flags_bits == o.flags_bits;
        }
    };
    struct BatchDecodeGraphEntry {
        BatchGraphKey   key{};
        cudaGraph_t     graph = nullptr;
        cudaGraphExec_t exec  = nullptr;
        uint64_t        last_use = 0ull;
    };
    std::vector<BatchDecodeGraphEntry> batch_graphs;
    uint64_t batch_graph_tick = 0ull;
    // Rank-local observability only: no cache, sync or launch decision reads these.
    struct GraphCacheStats {
        uint64_t captures   = 0ull;
        uint64_t replays    = 0ull;
        uint64_t capture_us = 0ull;  // host time in stream capture + instantiate
    };
    GraphCacheStats c1_graph_stats;     // C1ShardedPass (C=1, > 2048 keys)
    GraphCacheStats batch_graph_stats;  // batched decode body

    void invalidate_batch_decode_graphs() {
        for (auto& e : batch_graphs) {
            if (e.exec) cudaGraphExecDestroy(e.exec);
            if (e.graph) cudaGraphDestroy(e.graph);
        }
        batch_graphs.clear();
    }

    void invalidate_dspark_prime() { c1_prime.invalidate(); }

    size_t wide_kda_extra_per_layer = 0u;
    uint32_t wide_commit_limit = KIMI_MAX_VERIFY_ROWS;
    bool wide_results = false;
    uint32_t result_tail[SCHED_MAX_SEQS][KIMI_BATCH_TAIL_TOKENS]{};

#if KIMI_WIDE_COPY_ADAPTIVE
    // Enabled at boot when narrow and wide verification use the same target arithmetic.
    bool adaptive_wide = false;
    spec_boost::WideCounters wide_stats{};

    bool copy_needs_horizon = false;
    uint32_t committed_wide_rows = 0;
    uint32_t committed_wide_kept = 0;

    void record_copy_choice(BatchSeqMeta& m, const spec_boost::WideChoice& choice) {
        m.copy_bet.cap = m.copy_count = choice.rows;
        m.copy_bet.held = !choice.rows;
        m.copy_bet.rate = choice.rate;
        m.copy_bet.narrow = choice.narrow;
        if (!cfg.rank && m.wide_probe_pos != m.committed_pos()) {
            m.wide_probe_pos = m.committed_pos();
            ++m.wide_stats.proposals;
            ++wide_stats.proposals;
            m.wide_stats.refused += choice.lost_to_narrow;
            wide_stats.refused += choice.lost_to_narrow;
        }
    }

    // CTRL_BATCH_STEP carries the available continuation. Rank zero sends the
    // selected width once the verifier has formed its actual narrow alternative.
    bool finish_copy_choice(uint32_t sid, uint32_t logical, uint32_t launched,
                            const DSparkDraftTree* tree, double draft_ms) {
        auto& m = batch_seqs[sid];
        const uint32_t available = m.copy_count;
        uint32_t rows = 0;
        if (!cfg.rank) {
            const double rate = m.wide_history.horizon_rate(logical, launched, tree, m.wide_history.narrow_rate);
            const auto choice = spec_boost::choose_wide(m.wide_history, m.committed_pos(), available, 0,
                                                        m.copy_bet.match, rate, draft_ms);
            record_copy_choice(m, choice);
            rows = choice.rows;
        }
        if (has_ctrl && !(cfg.rank ? kimi_comm_v5_recv_ctrl(comm, &rows, sizeof(rows))
                                   : kimi_comm_v5_bcast_ctrl(comm, &rows, sizeof(rows)))) return false;
        if (rows > available || (rows && rows != available && std::find(std::begin(spec_boost::wide_levels),
                std::end(spec_boost::wide_levels), rows) == std::end(spec_boost::wide_levels))) return false;
        m.copy_count = rows;
        copy_needs_horizon = false;
        return true;
    }

    void stage_copy_choice(BatchSeqMeta& m, uint32_t limit) {
        if (!adaptive_wide || !m.copy_bet.rows) return;
        const auto& bet = m.copy_bet;
        m.copy_count = std::min(bet.rows, limit);
        if (m.wide_history.full_width_probe() || bet.match < spec_boost::copy_gate_min_match ||
            KIMI_WIDE_COPY_FIXED_CAP) {
            record_copy_choice(m, spec_boost::choose_wide(m.wide_history, m.committed_pos(), m.copy_count,
                KIMI_WIDE_COPY_FIXED_CAP, bet.match, m.wide_history.narrow_rate, 0));
        } else {
            copy_needs_horizon = true;
        }
    }
#endif

    uint32_t copy_rows(uint32_t sid, uint32_t limit) {
        auto& m = batch_seqs[sid];
#if KIMI_TURBO_CONTROL_VETO
        if (turbo && m.veto.retry()) return 0u;
#endif
        if (!wide_results || !sam_enabled || !sam_bypass_enabled || !cfg.enable_dspark || !m.in_decode ||
            m.top_logprobs || m.all_tokens.empty()) return 0u;
        const uint32_t pos = uint32_t(m.all_tokens.size() - 1u);
        // kv_cap is the physical page-rounded floor (>= 2048). Never copy past the
        // logical context length advertised through kimi_fast_query_caps.
        const uint32_t cap = std::min(sharded_kv ? max_context_tokens : kv_cap, max_context_tokens);
        const uint32_t remaining = !m.max_tokens ? UINT32_MAX :
            (m.generated < m.max_tokens ? m.max_tokens - m.generated : 0u);
        limit = spec_boost::copy_row_limit(pos, cap, limit, SCHED_PAGE_TOKENS, KIMI_IDX_KEEP, remaining);
        if (limit <= KIMI_MAX_DECODE_M) return 0;
        if (m.copy_history_len != m.all_tokens.size()) {
            uint32_t src = 0;
            m.copy_history_len = uint32_t(m.all_tokens.size());
            m.copy_bet = {};
            m.copy_bet.rows = m.copy_index.propose(m.all_tokens, SCHED_MAX_BATCH_ROWS, src);
            if (m.copy_bet.rows) {
                std::copy_n(m.all_tokens.data() + src, m.copy_bet.rows - 1, m.copy_tokens);
                m.copy_bet.source = spec_boost::CopyBet::index;
                m.copy_bet.match = spec_boost::copy_back_match(m.all_tokens.data(), m.copy_history_len, src,
                                                               spec_boost::CopyIndex::max_rows);
            } else {
#if KIMI_LONE_DECODER_FAST_PATH
                // With peers, retain the shared batch policy (index and corpus). In isolation a
                // caught-up sequence index can supply the session independently of the last verifier.
                auto* session_sam = active_seq_count() == 1u
                    ? spec_boost::seq_sam_c1_query(seq_sams, sid, m.in_decode, m.all_tokens.size()) : nullptr;
                const bool own = session_sam != nullptr;
                const auto* source = own ? session_sam : sam_ctx;
#else
                const bool own = c1_mirror_seq_id == sid;
                const auto* source = own ? c1_sam() : sam_ctx;
#endif
                const uint32_t n = sam_grace_wide_copy(source, m.all_tokens.data(),
                                                      m.copy_history_len, m.copy_tokens, SCHED_MAX_BATCH_ROWS - 1u, own,
                                                      &m.copy_bet.match);
                if (n) m.copy_bet = {n + 1u, m.copy_bet.match, spec_boost::CopyBet::sam, false};
            }
            // A held index proposal does not fall back to SAM: the step stays narrow.
            m.copy_count = spec_boost::copy_gate_rows(m.copy_bet, kWideCopyGate);
#if KIMI_WIDE_COPY_ADAPTIVE
            stage_copy_choice(m, limit);
#endif
        }
        return std::min(limit, m.copy_count);
    }

    int32_t alloc_dspark_slot(uint32_t kv_min_pos) {
        for (uint32_t s = 0u; s < batch_dspark_slots; s++) {
            if (dspark_slot_used[s] == 0u) {
                dspark_slot_used[s] = 1u;
                if (dspark_ctx) dspark_tree_reset_slot(dspark_ctx, s, kv_min_pos);
                return int32_t(s);
            }
        }
        return -1;
    }

    void free_dspark_slot(int32_t& slot) {
        if (slot >= 0 && uint32_t(slot) < DSPARK_MULTI_KV_SLOTS) {
            dspark_slot_used[slot] = 0u;
        }
        slot = -1;
    }

#if KIMI_MOE_DOWN_PIPELINED
    DecodePipeline pipeline;
#if KIMI_MOE_DOWN_PIPELINED_CHECK
    bool report_pipeline(bool release, bool local_ok = true) {
        if (pipeline.report(cfg.rank, cfg.world_size, has_ctrl ? comm : nullptr, stream_main, release, local_ok)) return true;
        if (has_ctrl && comm) {
            kimi_comm_v5_inject_error(comm, COMM_V5_ERR_STOPPED);
            kimi_comm_v5_close_ctrl(comm);
        }
        return false;
    }
#endif
    bool pipeline_failure(bool in_graph) {
        latch_launch_error(cudaErrorLaunchFailure);
        if (!in_graph) {
            if (comm) {
                kimi_comm_v5_inject_error(comm, COMM_V5_ERR_STOPPED);
                kimi_comm_v5_close_ctrl(comm);
            }
            cudaStreamSynchronize(pipeline.wire);
        }
        return false;
    }
    bool sharded_mla_input(uint32_t rows) const {
        return tp6_sharded_moe_dense && !turbo && comm_mem.prefill_peer_bytes >= rows * MlaInputShard::max_packet_cols * 2u;
    }
    bool mla_input(const uint8_t* x, const uint8_t* xs, const Fp8Seg* segs, uint32_t n,
                   const KimiStepState* state, uint32_t rows, cudaStream_t st, bool in_graph) {
        bool ok;
        if (sharded_mla_input(rows))
            ok = pipeline.mla(comm_mem, x, xs, segs, n, state, rows, st, weights_v7_repacked);
        else
            ok = launch_mxfp8_gemv_multi(x, xs, segs, n, KIMI_HIDDEN, state, rows, nullptr, st, weights_v7_repacked);
        return ok || pipeline_failure(in_graph);
    }
#endif
    cudaStream_t stream_main  = nullptr;
    cudaStream_t stream_side  = nullptr;
    cudaEvent_t  ev_split     = nullptr;
    cudaEvent_t  ev_join      = nullptr;
    cudaEvent_t  ev_t0        = nullptr;
    cudaEvent_t  ev_t1        = nullptr;
    cudaEvent_t  ev_state_dma = nullptr;
    cudaEvent_t  ev_commit_done = nullptr;
    cudaEvent_t  ev_tap_split   = nullptr;
    cudaEvent_t  ev_tap_join    = nullptr;
    bool         state_dma_pending = false;
    // Non-null while a pinned H2D fence could be neither recorded nor drained: wait_h2d_pinned() must drain this
    // stream (ev_state_dma may hold an older, completed record) before any pinned buffer is reused.
    cudaStream_t state_dma_drain = nullptr;
    enum class SideCommitFence { idle, drain_stream, event };
    SideCommitFence side_commit_fence = SideCommitFence::idle;

    // Device & pinned StepState + sampling & dynamic depth staging
    KimiStepState  last_host_state{};
#if KIMI_C1_RESIDUAL_FUSED_CHECK
    unsigned long long* residual_mismatches = nullptr;
    unsigned long long* h_residual_mismatches = nullptr;
    unsigned long long residual_check_passes = 0;
    KimiFastStatus residual_check_report(bool release);
#endif
#if KIMI_DSPARK_SHORTLIST_MERGE_CHECK
    shortlist::CheckCounters* d_shortlist_check = nullptr;
    unsigned long long shortlist_check_steps = 0;
    KimiFastStatus shortlist_check_report(bool release);
#endif
    KimiStepState* d_state = nullptr;
    KimiStepState* h_pinned_state = nullptr;
    // Opt-in --turbo Foveated-EDV MoE (null / 0 without --turbo or with KIMI_TURBO_EDV_MAX_U=0): device [16]
    // draft-row path_prob read by the MoE dispatch. [0] == 1.0f arms the filter for the uploaded tree verify,
    // 0 disarms it; written only together with the step state (same pinned-buffer generation).
    float*         d_edv_path_prob = nullptr;
    float*         h_pinned_edv_path_prob = nullptr;
#if KIMI_TURBO_EDV_SPECIAL_GUARD || KIMI_TURBO_CONTROL_VETO
    std::vector<uint32_t> edv_special_ids;
    uint32_t control_policy() const {
        return startup_control_policy(turbo != nullptr, KIMI_TURBO_EDV_SPECIAL_GUARD &&
                                      (edv_max_u || decode_dynk::kEnabled), KIMI_TURBO_CONTROL_VETO);
    }
#endif
#if KIMI_TURBO_CONTROL_VETO
    SingleControlVeto single_veto;
    ControlVetoStats veto_stats;
    void report_control_veto(const char* when) const {
        if (!cfg.rank && turbo)
            std::fprintf(stderr, "[turbo r0] control-veto %s attempted=%llu resolved=%llu changed=%llu\n", when,
                         (unsigned long long)veto_stats.attempted, (unsigned long long)veto_stats.resolved,
                         (unsigned long long)veto_stats.changed);
    }
#endif
    uint32_t       edv_max_u = 0u;
    bool           edv_renorm = true;  // kimi::turbo_edv_renorm() of this build (meaningful only with edv_max_u > 0)
#if KIMI_TURBO_BATCH_EDV
    // --turbo batched Foveated-EDV (null without --turbo or with KIMI_TURBO_EDV_MAX_U=0): the armed streams of the
    // current batched step, uploaded with its step metadata; every MoE layer of the step filters them.
    MoeEdvSegments* d_edv_segs = nullptr;
#endif
#if KIMI_TURBO_DECODE_DYNK
    decode_dynk::Policy single_dynk;  // legacy single-stream API owns one KV session
    uint64_t dynk_steps[decode_dynk::kLevels]{};
    void commit_dynk(decode_dynk::Policy& policy, uint32_t accepted_drafts) {
        ++dynk_steps[policy.level];
        policy.commit(accepted_drafts);
    }
    void report_dynk_steps(const char* when) const;
#endif
#if KIMI_TURBO_DECODE_DYNK && KIMI_TURBO_DECODE_DYNK_STATS
    // --turbo decode dynamic K (null without --turbo): device [decode_dynk::kCounters], cumulative since boot.
    unsigned long long* d_dynk_counts = nullptr;
    void decode_dynk_report(const char* when);  // rank 0 logs the counters (stream sync + copy)
#endif
    // --turbo only: the routed c_ms AllReduce (COMM_V5_SLOT_MOE_SHARED_AR) sends BF16 instead of FP32
    // (kimi_comm_v5_ar_bf16w_routed_norm_quant_fused); false keeps the default FP32 wire and kernels.
    bool           cms_bf16 = false;
    bool           edv_armed = false;
    // Set by exec_verify_local: the last verify used EDV or dynamic K, so its accepted draft rows (rows >= 1)
    // may carry lossy state. The C=1 batch commit then calls sched_v7_seq_disable_prefix_publish before committing n_acc > 1.
    bool           last_verify_tree_filtered = false;
    uint32_t*      d_out_tokens = nullptr;
    uint32_t*      h_pinned_tokens = nullptr;
    uint32_t*      h_pinned_depths = nullptr;
    uint64_t*      h_pinned_abs_pos = nullptr;
    uint32_t*      h_pinned_acc_path = nullptr;
    uint32_t*      d_acc_path = nullptr;
    uint64_t*      d_abs_pos = nullptr;
    KimiLmHeadArgmaxPairF64* d_gumbel_pairs_f64 = nullptr;

    // Opt-in exact full-vocab top-K logprobs staging (0 overhead when top_logprobs == 0!)
    uint32_t*          d_lp_row_idx       = nullptr;
    uint32_t*          h_pinned_lp_row_idx = nullptr;
    KimiLogprobShard*  d_lp_local_shards  = nullptr;
    KimiLogprobShard*  d_lp_all_shards    = nullptr;
    KimiLogprobShard*  h_pinned_lp_shards = nullptr;
    uint32_t           single_top_logprobs = 0u;
    std::vector<KimiTokenLogprob> last_step_logprobs;
    // Follower command payload buffer, reserved before the final startup vote (kimi_fast_run_follower).
    std::vector<uint32_t> follower_tok_buf;

    float**         d_eng_kda_ptrs = nullptr;
    __nv_bfloat16** d_eng_conv_ptrs = nullptr;
    __nv_bfloat16** d_ctx_mla_ptrs = nullptr;
    __nv_bfloat16** d_ctx_dsa_ptrs = nullptr;
    __nv_bfloat16** d_ctx_stage_mla_ptrs = nullptr;
    __nv_bfloat16** d_ctx_stage_dsa_ptrs = nullptr;

    // Sampling controls (T=0 greedy default; T>0 uses Zero-RDMA FP64 Philox4x32 Gumbel-Max!)
    float    sampling_temp = 0.0f;
    uint64_t sampling_seed = 42ull;

    // Loaded weights (2 MiB HOST_NUMA VMM — either pack_v6 or Exlr8Loader!)
    PackV6OwnedHandle* pack_v6_handle = nullptr;
    std::vector<LoadedLayer> layers;
    LoadedDSpark           dspark;
    DSparkTreeCtx*         dspark_ctx = nullptr;
#if KIMI_TREE_DEEP_CHAIN
    uint32_t deep_rows{}, deep_depth{};
    float deep_survival{};
    dspark::DeepFit deep_fits[SCHED_MAX_SEQS + 1]{};
    dspark::DeepFit* deep_fit = nullptr;
    bool deep_verify = false;

    bool deep_allowed(bool scheduled, uint32_t sid) const {
        if (!deep_rows || sampling_temp != 0.f || turbo) return false;
        if (!scheduled || !sam_enabled || !sam_bypass_enabled) return true;
        // A future wide copy can change the routed-MoE arithmetic. Preserve its step boundaries
        // until the remaining output limit makes every subsequent wide launch impossible.
        const auto& seq = batch_seqs[sid];
        return kIrlsPerSeq && seq.max_tokens && seq.max_tokens - std::min(seq.max_tokens, seq.generated) <= KIMI_MAX_DECODE_M;
    }
#endif
    DSparkDraftConfig      dspark_cfg{};
    uint32_t               pending_dspark_taps = 0;
    bool                   pending_dspark_ctx_preproj = false;
    bool                   last_verify_tap_preproj = false;

    // v7 Speculative Boosters: Grace L3 SAM (48 ns copy-tree fusion + bypass) & Draft Recycling
    SamGraceCtx*          sam_ctx = nullptr;
    bool                  sam_enabled = true;
    bool                  sam_bypass_enabled = true;
    spec_boost::SessionHistory session{kSamCommittedHistory};
    // kBatchSamDraft: one index per scheduler sequence (batched drafting and the C=1 path); c1_sam_sid is the
    // sequence whose index the C=1 path reads and feeds, SCHED_INVALID_SEQ for the engine session above.
    spec_boost::SeqSamTable<SCHED_MAX_SEQS> seq_sams;
    uint32_t              c1_sam_sid = SCHED_INVALID_SEQ;
    spec_boost::SeqSamObs pending_c1_sam{};  // C=1 SAM observation, fed at the step's scheduler commit
    DSparkDraftTree       prev_draft_tree{};
    bool                  has_prev_draft_tree = false;
    // Margin-IRLS estimator the current C=1 draft reads and its verify feeds (null = the DSpark context's own).
    DSparkAcceptanceEstimator* c1_irls = nullptr;
    struct PendingC1IrlsObs {
        bool            valid = false;
        DSparkAcceptanceEstimator* est = nullptr;
        DSparkDraftTree tree{};
        uint32_t        acc_draft[KIMI_MAX_DECODE_M] = {};
        uint32_t        acc_path[KIMI_MAX_DECODE_M]  = {};
        uint32_t        n_draft = 0u;
        uint32_t        bonus = 0u;
        uint32_t        sam_node_mask = 0u;
    };
    PendingC1IrlsObs      pending_c1_irls{};

    bool has_dspark_loaded() const { return dspark.loaded; }
    // Routed-MoE FC1 variant of the prefill_v7 passes (kimi_v7::launch_moe_prefill_v7 turbo_fp8): the linked library's
    // KIMI_TURBO_PREFILL_FP8 with --turbo, prefill_v7 and the pre-WHT FC1 it replaces; 0 (exact) otherwise.
    uint32_t turbo_prefill_fp8() const {
#ifdef KIMI_HAS_PREFILL_V7
        return (turbo && use_prefill_v7 && opt_moe_prewht_fc1) ? kimi_v7::moe_prefill_v7_turbo_fp8_variant() : 0u;
#else
        return 0u;
#endif
    }
    // --turbo Tensor-Core MLA attention (KIMI_TURBO_MLA_TC): active only when compiled in and running with --turbo.
    bool turbo_mla_tc() const {
#if defined(KIMI_TURBO_MLA_TC) && KIMI_TURBO_MLA_TC
        return turbo && (ctx_v6_mla_tc_compiled() != 0u);
#else
        return false;
#endif
    }
    // --turbo Tensor-Core DSA scoring (KIMI_TURBO_DSA_TC): active only when compiled in and running with --turbo.
    bool turbo_dsa_tc() const {
#if defined(KIMI_TURBO_DSA_TC) && KIMI_TURBO_DSA_TC
        return turbo && (ctx_v6_dsa_tc_compiled() != 0u);
#else
        return false;
#endif
    }
    // Single-pass FP16 KDA WY prefill (KIMI_TURBO_KDA_FP16): active only with --turbo and prefill_v7; 0 (exact) otherwise.
    uint32_t turbo_kda_fp16() const {
#ifdef KIMI_HAS_PREFILL_V7
        return (turbo && use_prefill_v7) ? kimi_v7::kda_wy_v7_turbo_fp16_variant() : 0u;
#else
        return 0u;
#endif
    }
    // Algebraic FP16 B-table decode MoE FC1 (KIMI_TURBO_FC1_BTAB): active only when compiled in and running with --turbo.
    bool turbo_fc1_btab() const {
#if KIMI_TURBO_FC1_BTAB
        return turbo;
#else
        return false;
#endif
    }
    bool has_dspark_ctx() const { return dspark_ctx != nullptr; }
    // The DSpark fc projection runs TP6 row-sharded (each rank its fc rows + fc_allgather).
    bool dspark_fc_tp6_sharded() const {
        return rdma_enabled && cfg.world_size == 6u && comm_mem.loopback_mode == 0u;
    }
    uint32_t dspark_tap_layer(uint32_t ti) const { return dspark.tap_layers[ti]; }
    uint32_t dspark_budget_B() const { return dspark_cfg.budget_B; }
    DSparkAcceptanceEstimator* seq_irls(uint32_t sid) { return irls_table.select(kIrlsPerSeq, true, sid); }

    // The bound sequence's own index (kBatchSamDraft), or null for the engine session. Joins its prefix ingest.
    spec_boost::SeqSam* c1_seq_sam() { return seq_sams.get(c1_sam_sid); }
    // Whether the bound sequence has its own index, without waiting for its prefix ingest (the C=1 writers of the
    // engine session only need to know they are not in use; a prefill pass must not wait for the ingest).
    bool c1_has_seq_sam() const { return seq_sams.attached(c1_sam_sid); }
    // The SAM context the C=1 path queries (bypass, fusion, wide-copy fallback). A sequence's own index is queried
    // only while it holds exactly the committed tokens (all_tokens minus the pending root); during a catch-up the
    // C=1 path drafts without SAM. Both sides of the test are identical on every rank.
    SamGraceCtx* c1_sam() {
        if (!c1_has_seq_sam()) return sam_ctx;
        const auto& m = batch_seqs[c1_sam_sid];
        return spec_boost::seq_sam_c1_query(seq_sams, c1_sam_sid, m.in_decode, m.all_tokens.size());
    }
    spec_boost::SessionHistory& c1_history() {
        auto* s = c1_seq_sam();
        return s ? s->history : session;
    }
    // Scheduler sequence `sid` enters the C=1 path: from now on it queries the sequence's own index. False (the
    // engine session stays in use) when the sequence has none.
    bool bind_seq_sam(uint32_t sid) {
        c1_sam_sid = seq_sams.attached(sid) ? sid : SCHED_INVALID_SEQ;
        return c1_sam_sid != SCHED_INVALID_SEQ;
    }
    // A C=1 prefill that starts at m.prefill_pos > 0 (prefix hit, or entry mid-prefill): the engine session is
    // re-ingested from the prompt prefix; a sequence's own index got its cached prefix at acquire (helper thread) and
    // the rest at the prefill commits.
    void c1_sam_prompt_prefix(const BatchSeqMeta& m) {
        if (c1_has_seq_sam()) return;
        session.reset(sam_ctx);
        session.append(sam_ctx, m.prompt_tokens.data(), m.prefill_pos);
    }
    // A prefill chunk of `m` was finalized by the scheduler: advance the prefill position and catch the sequence's
    // own index up (at most kSeqSamPrefillTokens per chunk, against seconds of GPU work). The first call joins the
    // prefix ingest queued at acquire, which ran during the pass.
    void prefill_chunk_committed(BatchSeqMeta& m, uint32_t chunk) {
        m.prefill_pos += chunk;
        if (auto* s = seq_sams.get(m.seq_id)) s->sync(m.prompt_tokens, m.prefill_pos, spec_boost::kSeqSamPrefillTokens);
    }
    // A C=1 decode step of `sid` committed in the scheduler and all_tokens holds its tokens: feed the staged SAM
    // observation and ingest the new tokens plus one C=1 slice of any older lag.
    void c1_step_committed(uint32_t sid) {
#if KIMI_PARTIAL_TIP_CACHE
        batch_seqs[sid].tip_mirror_gen = c1_work_gen;
        batch_seqs[sid].tip_root_current = false;
#endif
        auto* s = seq_sams.get(sid);
        KIMI_SEQ_SAM_CHECK(!s || c1_sam_sid == sid);
        KIMI_SEQ_SAM_CHECK(!pending_c1_sam.valid || spec_boost::sam_mask_in_tree(pending_c1_sam.mask,
                                                                                 pending_c1_sam.num_nodes));
        if (s) spec_boost::seq_sam_c1_commit(*s, pending_c1_sam, batch_seqs[sid].all_tokens,
                                             uint32_t(batch_seqs[sid].all_tokens.size() - 1u));
        pending_c1_sam.valid = false;
    }
    // The highest position the sequence can commit (spec_boost::seq_committed_bound): the SAM history holds at most
    // this many tokens and all_tokens one more, both reserved at acquire.
    uint32_t seq_token_bound(uint32_t n_prompt) const {
        return spec_boost::seq_committed_bound(n_prompt, max_seq_pages, SCHED_PAGE_TOKENS);
    }
    uint32_t active_seq_count() const {
        uint32_t n = 0u;
        for (const auto& m : batch_seqs) n += m.active ? 1u : 0u;
        return n;
    }

    // Event-gated H2D staging (waits before overwriting ANY pinned H2D buffer: state, depths, abs_pos!)
    bool wait_h2d_pinned() {
        if (state_dma_pending) {
            if (state_dma_drain != nullptr) {
                if (cudaStreamSynchronize(state_dma_drain) != cudaSuccess) return false;
            } else if (cudaEventSynchronize(ev_state_dma) != cudaSuccess) {
                return false;
            }
            state_dma_pending = false;
            state_dma_drain = nullptr;
        }
        return true;
    }

    // Fences every pinned H2D copy queued on st: records ev_state_dma, else drains st. If neither succeeds the copy
    // may still be reading the pinned buffers, so the fence stays pending on st and wait_h2d_pinned() fails closed
    // until st drains; no retry can overwrite a pinned buffer in flight.
    bool mark_h2d_pinned(cudaStream_t st) {
        if (cudaEventRecord(ev_state_dma, st) == cudaSuccess) {
            state_dma_pending = true;
            state_dma_drain = nullptr;
            return true;
        }
        if (cudaStreamSynchronize(st) == cudaSuccess) {
            state_dma_pending = false;
            state_dma_drain = nullptr;
            return true;
        }
        state_dma_pending = true;
        state_dma_drain = st;
        return false;
    }

    bool finish_side_commit() {
        if (cudaEventRecord(ev_commit_done, stream_side) == cudaSuccess) {
            side_commit_fence = SideCommitFence::event;
            return true;
        }
        if (cudaStreamSynchronize(stream_side) != cudaSuccess) return false;
        side_commit_fence = SideCommitFence::idle;
        return true;
    }

    bool wait_pending_side_commit(cudaStream_t st, bool before_host_reuse = false) {
        if (side_commit_fence == SideCommitFence::idle) return true;
        if (side_commit_fence == SideCommitFence::drain_stream) {
            if (cudaStreamSynchronize(stream_side) != cudaSuccess) return false;
        } else {
            if (cudaStreamWaitEvent(st, ev_commit_done, 0) != cudaSuccess) return false;
            if (before_host_reuse && cudaEventSynchronize(ev_commit_done) != cudaSuccess) return false;
        }
        side_commit_fence = SideCommitFence::idle;
        return true;
    }

    // edv_path_prob (--turbo Foveated-EDV only): the C=1 speculative tree's per-node path_prob arms the MoE filter
    // for this state; nullptr disarms it unless edv_keep (commit uploads, which run no forward pass).
    bool upload_step_state_on(const KimiStepState& s, cudaStream_t st, const float* edv_path_prob = nullptr,
                              bool edv_keep = false) {
        if (!wait_h2d_pinned()) return false;
        last_host_state = s;
        std::memcpy(h_pinned_state, &s, sizeof(KimiStepState));
#if KIMI_TURBO_EDV_SPECIAL_GUARD
        if (s.active_rows >= 2u && (s.flags & 2u) &&
            ((turbo && decode_dynk::kEnabled) || (d_edv_path_prob && edv_path_prob))) {
            h_pinned_state->flags = edv_step_flags(edv_special_ids, s);
        }
#endif
        bool copied = cudaMemcpyAsync(d_state, h_pinned_state, sizeof(KimiStepState),
                                      cudaMemcpyHostToDevice, st) == cudaSuccess;
        if (copied && d_edv_path_prob != nullptr && (edv_path_prob != nullptr || (edv_armed && !edv_keep))) {
            const uint32_t rows = std::min<uint32_t>(s.active_rows, KIMI_MAX_DECODE_M);
            for (uint32_t i = 0u; i < KIMI_MAX_DECODE_M; i++) {
                h_pinned_edv_path_prob[i] = (edv_path_prob != nullptr && i < rows) ? edv_path_prob[i] : 0.0f;
            }
            if (edv_path_prob != nullptr) h_pinned_edv_path_prob[0] = 1.0f;
            copied = cudaMemcpyAsync(d_edv_path_prob, h_pinned_edv_path_prob, KIMI_MAX_DECODE_M * sizeof(float),
                                     cudaMemcpyHostToDevice, st) == cudaSuccess;
            // On failure edv_armed keeps its old value, so the next upload retries the disarm.
            if (copied) edv_armed = (edv_path_prob != nullptr);
        }
        // One fence for whatever was queued from the pinned buffers (d_state and the optional path_prob), on success
        // and on failure alike: event, else stream drain, else the fence stays pending (see mark_h2d_pinned).
        const bool fenced = mark_h2d_pinned(st);
        return copied && fenced;
    }

    bool upload_step_state(const KimiStepState& s, const float* edv_path_prob = nullptr) {
        return upload_step_state_on(s, stream_main, edv_path_prob);
    }

    // Called on every C=1 session start / prefix switch.
    void reset_dspark_ctx() {
        touch_c1_draft_work();
        if (dspark_ctx) dspark_tree_reset(dspark_ctx);
        // Scheduler sequences carry their own estimator; the context's serves single-session API callers.
        if (dspark_ctx && kIrlsPerSeq) dspark_tree_reset_acceptance_estimator(dspark_ctx);
#if KIMI_TREE_DEEP_CHAIN
        if (kIrlsPerSeq) dspark::init_deep_fit(deep_fits[SCHED_MAX_SEQS], UINT32_MAX);
#endif
        pending_dspark_taps = 0u;
        pending_dspark_ctx_preproj = false;
        last_verify_tap_preproj = false;
    }

    // Pure const predicate shared by capture_one/record_pass, dynamic passes, and replay!
    // Incremental side-stream overlap of DSpark tap w_fc slices across target layers {76,80,84,88,92}
    // and fc_allgather across final_norm + lm_head + argmax
    // (design inspired by kindlingai/tessera PR #2367 by mmastrac).
    bool dspark_tap_overlap_active_for_pass(bool with_head) const {
        if (!with_head || !w_lm_head || !final_norm ||
            !has_dspark_ctx() || !dspark.w_fc || !dspark.s_fc ||
            (dspark.fc_sliced() && !dspark_fc_tp6_sharded()) ||  // a compacted head holds only the TP6 rows
            !dspark_fc_tap_q || !dspark_ctx_all_bf16 ||
            !ev_tap_split || !ev_tap_join || !stream_side) {
            return false;
        }
        for (uint32_t ti = 0u; ti < 5u; ti++) {
            uint32_t tl = dspark_tap_layer(ti);
            if (tl == 0u || tl >= num_layers) return false;
            if (ti > 0u && tl <= dspark_tap_layer(ti - 1u)) return false;
        }
        return true;
    }

    KimiFastStatus flush_pending_dspark_taps(uint32_t start_pos, cudaStream_t st) {
        if (pending_dspark_taps == 0u || !has_dspark_ctx()) {
            pending_dspark_taps = 0u;
            pending_dspark_ctx_preproj = false;
            return KIMI_FAST_OK;
        }
        KimiFastStatus rc = KIMI_FAST_OK;
        if (pending_dspark_ctx_preproj) {
            rc = dspark_tree_ingest_ctx_bf16(dspark_ctx, dspark_acc_ctx_bf16, pending_dspark_taps, start_pos, st);
        } else {
            const __nv_bfloat16* t5[5];
            for (uint32_t ti = 0u; ti < 5u; ti++) {
                t5[ti] = dspark_acc_taps + uint64_t(ti) * 16ull * KIMI_HIDDEN;
            }
            rc = dspark_tree_ingest_taps_5ptrs(dspark_ctx, t5, pending_dspark_taps, start_pos, st);
        }
        if (rc == KIMI_FAST_OK) {
            pending_dspark_taps = 0u;
            pending_dspark_ctx_preproj = false;
        }
        return rc;
    }

    KimiFastStatus ingest_dspark_taps(const __nv_bfloat16* const t5[5], uint32_t count,
                                      uint32_t start_pos, cudaStream_t st) {
        if (count == 0u) return KIMI_FAST_OK;
        if (dspark_ctx) {
            return dspark_tree_ingest_taps_5ptrs(dspark_ctx, t5, count, start_pos, st);
        }
        return KIMI_FAST_OK;
    }

    HostNumaBuf embed_buf;
    HostNumaBuf lm_head_buf;
    uint8_t*       w_lm_head = nullptr;
    uint8_t*       s_lm_head = nullptr;
    __nv_bfloat16* final_norm = nullptr;
    __nv_bfloat16* out_res_norm = nullptr;
    __nv_bfloat16* out_res_proj = nullptr;

    // comm_v5 Dual-Rail CX-7 Collective Engine (split-phase 0-SM decode + 3x-lighter prefill!)
    CommV5Handle*        comm = nullptr;
    CommV5DevMem         comm_mem{};
    CommV5DownRouterDesc dr_desc{};
    bool                 has_ctrl = false;

    // GPU-local activation & scratch arena (pure device memory, static addresses for CUDA Graphs!)
    void*          act_dev_ptr = nullptr;
    __nv_bfloat16* attn_bank[KIMI_MAX_BANK + 2] = {};  // [10][16 * 7168]
    __nv_bfloat16* norm_bf16  = nullptr;               // [16 * 7168]
    uint8_t*       norm_fp8   = nullptr;               // [16 * 7168]
    uint8_t*       norm_sc    = nullptr;               // [16 * 224]
    __nv_bfloat16* qkvg_out   = nullptr;               // [16 * 8192]
    __nv_bfloat16* fa_out     = nullptr;               // [16 * 128]
    uint8_t*       fa_fp8     = nullptr;               // [16 * 128]
    uint8_t*       fa_sc      = nullptr;               // [16 * 4]
    __nv_bfloat16* fb_out     = nullptr;               // [16 * 2048]
    __nv_bfloat16* b_out      = nullptr;               // [16 * 16]
    KdaTreeScratch kda_y_f32;                          // split-V / Tree-DFS workspace
    __nv_bfloat16* attn_out   = nullptr;               // [16 * 2048]
    uint8_t*       attn_fp8   = nullptr;               // [16 * 2048]
    uint8_t*       attn_sc    = nullptr;               // [16 * 64]
    __nv_bfloat16* proj_out   = nullptr;               // [16 * 7168]
    __nv_bfloat16* ar_out     = nullptr;               // [16 * 7168]
    float*         ms_pack_in_f32 = nullptr;           // [16 * 10752] FP32
    float*         ms_pack_ar_f32 = nullptr;           // [16 * 10752] FP32
    __nv_bfloat16* down_lat_local = nullptr;           // [16 * 608]
    __nv_bfloat16* down_lat   = nullptr;               // [16 * 3584]
    __nv_bfloat16* up_local   = nullptr;               // [16 * 1216]
    RouterCand*    router_local_cands = nullptr;       // [16 * 16]
    float*         moe_accum    = nullptr;             // [16 * 3584]
    float*         moe_partials = nullptr;             // [16 * 16 * 3584] 3.67 MiB deterministic L2-resident partials!
    MoeDecodeWhtTable moe_dec_wht;                     // per-layer decode Pre-/Post-WHT state (15.4 MiB when all 92 layers verify)
    uint8_t*       routed_fp8   = nullptr;             // [16 * 3584]
    uint8_t*       routed_sc  = nullptr;               // [16 * 112]
    float*         shared_out = nullptr;               // [16 * 7168]
    float*         shared_part = nullptr;              // [7 * 16384] deterministic 448 KiB
    uint32_t*      shared_bt  = nullptr;               // [8 * 512]
    float*         router_scr = nullptr;               // [16 * 896]
    uint32_t*      topk_ids   = nullptr;               // [16 * 16]
    float*         topk_gates = nullptr;               // [16 * 16]
    ActiveExpertGroup* moe_groups = nullptr;           // [256]
    uint32_t*      d_num_groups   = nullptr;           // [1]
    uint32_t*      down_btab      = nullptr;           // [256 * 4 * 512]
    __nv_bfloat16* dense_gate     = nullptr;           // [16 * 5632]
    __nv_bfloat16* dense_up       = nullptr;           // [16 * 5632]
    uint8_t*       dense_fp8      = nullptr;           // [16 * 5632]
    uint8_t*       dense_sc       = nullptr;           // [16 * 176]
    // MLA + DSA intermediates
    __nv_bfloat16* mla_qa_out     = nullptr;           // [16 * 1536]
    uint8_t*       mla_qr_fp8     = nullptr;           // [16 * 1536]
    uint8_t*       mla_qr_sc      = nullptr;           // [16 * 48]
    __nv_bfloat16* mla_qb_out     = nullptr;           // [16 * 3072]
    __nv_bfloat16* mla_kva_out    = nullptr;           // [16 * 576]
    __nv_bfloat16* mla_q_nope     = nullptr;           // [16 * 16 * 512]
    __nv_bfloat16* mla_q_rope     = nullptr;           // [16 * 16 * 64]
    __nv_bfloat16* mla_out_lat    = nullptr;           // [16 * 16 * 512]
    float*         mla_part_acc   = nullptr;           // [16 * 8 * 16 * 512]
    float*         mla_part_ml    = nullptr;           // [16 * 8 * 16 * 2]
    __nv_bfloat16* dsa_q_out      = nullptr;           // [16 * 4096]
    __nv_bfloat16* dsa_k_out      = nullptr;           // [16 * 128]
    __nv_bfloat16* dsa_w_out      = nullptr;           // [16 * 32]
    uint32_t*      dsa_topk_slots = nullptr;           // [16 * 2048]
    uint32_t*      dsa_topk_pos   = nullptr;           // [16 * 2048]
    float*         dsa_topk_scores = nullptr;          // [16 * 2048]
    uint32_t*      dsa_topk_counts = nullptr;          // [16]
    uint32_t*      d_node_depths  = nullptr;           // [16]
    // DSpark captured target taps [5][16 * 7168] + compacted accepted taps [5][16 * 7168]
    // + incremental side-stream w_fc / fc_allgather overlap scratch (1.05 MiB inside act_dev_ptr)
    __nv_bfloat16* dspark_taps          = nullptr;          // [5 * 16 * 7168]
    __nv_bfloat16* dspark_acc_taps      = nullptr;          // [5 * 16 * 7168]
    uint8_t*       dspark_fc_tap_q      = nullptr;          // [16 * 7168]
    uint8_t*       dspark_fc_tap_s      = nullptr;          // [16 * 224]
    float*         dspark_fc_acc_f32    = nullptr;          // [16 * 7168]
    __nv_bfloat16* dspark_fc_local_bf16 = nullptr;          // [16 * 1216]
    __nv_bfloat16* dspark_ctx_all_bf16  = nullptr;          // [16 * 7168]
    __nv_bfloat16* dspark_acc_ctx_bf16  = nullptr;          // [16 * 7168]
    __nv_bfloat16* logits_local   = nullptr;           // [16 * 27312]
    float*         argmax_val     = nullptr;           // [16]
    uint32_t*      argmax_id      = nullptr;           // [16]

    // GPU-local KDA state arena (v7 Log-Structured Tree-KDA saves 1.05 GiB/rank!) + zero-copy ctx_v6 pools!
    void*                       state_dev_ptr = nullptr;
    std::vector<float*>         kda_states;       // [num_kda] -> [16, 128, 128] committed
    std::vector<float*>         kda_tree_logs;    // [num_kda] -> [16, 16, 388] compact log (26.7 MiB total vs 1.1 GiB!)
    std::vector<__nv_bfloat16*> conv_hist;        // [num_kda] -> [9 * 2048] committed
    std::vector<__nv_bfloat16*> conv_tree_hist;   // [num_kda] -> [16 * 9 * 2048]
    std::vector<CtxV6LayerPool> ctx_pools;        // [num_mla] owns d_mla_pages + d_dsa_pages + bounds + stage!
    std::vector<bool>           dsa_bounds_dirty; // [num_mla]
    CtxV6DsaScratch             dsa_scratch{};
    CtxV6MlaScratch             mla_scratch{};
    bool                        ctx_scratch_ok = false;
    uint32_t                    kv_cap = 2048;

    // Lazy chunked-prefill workspaces (allocated on first prompt > 8 tokens!)
    PrefillWorkspace pf_ws;
#ifdef KIMI_HAS_PREFILL_V7
#if KIMI_DSA_PERSIST_BOUNDS
    std::optional<kimi_v7::DsaBoundPool> pf_bounds;
#if KIMI_DSA_PERSIST_BOUNDS_CHECK
    bool report_dsa_bounds(bool release);
#endif
#endif
    kimi_prefill_v7::PrefillV7Config pf_v7_config() const;
    kimi_prefill_v7::PrefillV7Workspace pf_v7_ws;
#if KIMI_VISION
    kimi::vision::ServingTower vision;
    kimi::vision::InjectDesc pending_vision_inject{};
    void set_prefill_vision_inject(const kimi::vision::InjectDesc& desc) { pending_vision_inject = desc; }
    void clear_prefill_vision_inject() { pending_vision_inject = kimi::vision::InjectDesc{}; }
#endif
#if KIMI_PACKED_PREFILL
    kimi_prefill_v7::PrefillV7Workspace packed_pf_ws;
    bool packed_prefill_enabled() const {
        return !turbo && use_prefill_v7 && sharded_kv && rdma_enabled && tp6_sharded_moe_dense &&
               max_concurrency >= 2u && cfg.world_size == 6u && comm_mem.loopback_mode == 0u &&
               opt_moe_prewht_fc1 && opt_moe_postwht_4pass;
    }
    bool reserve_packed_prefill();
    // Live through the async page-map uploads and the paired forward on main.
    using PackedPageMap = kimi_prefill_v7::PackedPageMap<KIMI_TP_RANKS, SCHED_PAGE_TOKENS>;
    PackedPageMap packed_maps[2];
    bool bind_packed_bulk(uint32_t sid, uint32_t start, uint32_t rows, PackedPageMap& map,
                          kimi_prefill_v7::PrefillV7Workspace& ws, ShardedMlaV7Ctx& ctx,
                          kimi_prefill_v7::ShardedBulkKvArgs& bulk, kimi_prefill_v7::PrefillV7RunArgs& args);
#endif
    kimi_prefill_v7::PrefillReplicaSet  pf_replicas;  // prefill-only replicated shared K2 / router shards
#endif

    // Cached Static CUDA Graphs (for kv_len + M <= 2048!) + Lazy T>0 Gumbel Graphs (1 LM-head collective!)
    struct StaticGraph {
#if KIMI_C1_SHORT_UNFUSED
        cudaGraphExec_t short_exec = nullptr;
#endif
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
    };
    static constexpr uint32_t verify_caps[] = {1, 4, 6, 8, 10, 12, 16};
#if KIMI_TREE_DEEP_CHAIN
    static_assert(verify_caps[std::size(verify_caps) - 2u] == KIMI_ROUTED_FUSE_MAX_ROWS,
                  "the last fused static bucket must match routed reduce/AR/norm dispatch");
#endif
    StaticGraph verify_graphs[2][std::size(verify_caps)]{};
    static size_t verify_bucket(uint32_t rows, bool inplace) {
        if (inplace) return 0;
        const auto last = std::end(verify_caps) - 1;
        return std::lower_bound(verify_caps + 1, last, rows) - verify_caps;
    }
    cudaGraph_t     graph_prefill = nullptr;
    cudaGraphExec_t graph_prefill_exec = nullptr;
    bool            graphs_captured = false;

    // Lightweight KIMI_FAST_TIMING=1 & KIMI_FAST_PROFILE=1 counters
    bool     timing_on = false;
    std::unique_ptr<ProfileAcc> profile;
    uint32_t timing_steps = 0;
    uint64_t sum_tokens = 0;
    double   sum_ctrl_ms = 0.0;
    double   sum_draft_ms = 0.0;
    double   sum_gpu_ms  = 0.0;
    double   sum_wall_ms = 0.0;
    double   sum_commit_ms = 0.0;


    // Lifecycle & allocation (src/engine_api.cu)
    ~KimiEngine();
    static int dspark_allreduce_cb(void* user, __nv_bfloat16* buf, uint32_t rows, uint32_t cols, cudaStream_t st);
    static int dspark_shortlist_merge_cb(void* user, uint32_t* short_ids, float* short_vals,
                                         float* short_lse, uint32_t rows, cudaStream_t st);
    static int dspark_fc_allgather_cb(void* user, const __nv_bfloat16* local_in, uint32_t local_cols,
                                      __nv_bfloat16* full_out, uint32_t rows, cudaStream_t st);
    bool alloc_activations_and_state(uint32_t max_ctx_tokens);

    // Decode, CUDA graphs, logprobs & dynamic ctx_v6 pass (src/engine_decode.cu)
    // Decode L2 weight prefetch targets: the next layer's attention input weights (lm_head after the last
    // layer), and the dense FFN / MoE down_proj weights after o_proj. --turbo retargets converted tensors to
    // their W4 / W6 tiles (turbo_l2_prefetch_target); bytes == 0 means no prefetch.
#if KIMI_L2_PF_WIDE
#if KIMI_L2_PF_WIDE_CHECK
    static constexpr size_t l2_ref_bytes = sizeof(__nv_bfloat16) * KIMI_MAX_VERIFY_ROWS * decode_l2::max_projection_cols;
    static constexpr size_t l2_check_bytes = decode_l2::cold_bytes + l2_ref_bytes + 256u;
    uint32_t* l2_cold = nullptr;
    __nv_bfloat16* l2_ref = nullptr;
    unsigned long long* l2_counts = nullptr;  // compared bytes and mismatching bytes
    unsigned long long l2_steps = 0;
    unsigned long long l2_last_bytes = 0;
    bool l2_check_report(bool release, bool launched = true);
    void check_attn_projection(const uint8_t* x, const uint8_t* scales, const Fp8Seg* segs,
                               uint32_t n, const KimiStepState* state, uint32_t rows, cudaStream_t st);
#endif
    static constexpr unsigned l2_layouts = 1u + (KIMI_MOE_DOWN_PIPELINED != 0);
    decode_l2::Windows attn_windows[l2_layouts][KIMI_NUM_LAYERS]{};
    bool init_attn_windows(decode_l2::Plan* device);
    const decode_l2::Windows* moe_lookahead(uint32_t l, uint32_t rows) const {
        if (!rdma_enabled || !tp6_sharded_moe_dense || l + 1u >= num_layers) return nullptr;
#if KIMI_MOE_DOWN_PIPELINED
        return &attn_windows[sharded_mla_input(rows)][l + 1u];
#else
        (void)rows;
        return &attn_windows[0][l + 1u];
#endif
    }
    void next_decode_window(uint32_t l, bool with_head, uint32_t rows, const void*& p, uint32_t& bytes) const {
        if (!layers[l].is_dense_ffn) {
            if (const auto* windows = moe_lookahead(l, rows)) {
                windows->up.assign(p, bytes);
                return;
            }
        }
        next_attn_prefetch(l, with_head, DECODE_L2_PREFETCH_BYTES, p, bytes);
    }
#endif
    void next_attn_prefetch(uint32_t l, bool with_head, uint32_t pf_cap, const void*& p, uint32_t& bytes) const;
    void post_attn_prefetch(const LoadedLayer& L, uint32_t pf_cap, const void*& p, uint32_t& bytes) const;
#if KIMI_MOE_DOWN_PIPELINED
    bool record_moe_ffn_tail(const LoadedLayer& L, uint32_t l, cudaStream_t st, uint32_t rows, uint32_t max_groups,
                             __nv_bfloat16* prefix_ptr, const void* pf_next_attn, uint32_t pf_next_attn_b,
                             ProfileAcc* prof, cudaEvent_t& e_cur, C1Fusion policy = c1_fusion(false, false),
                             bool in_graph = false,
                             bool short_decode = false);
#else
    void record_moe_ffn_tail(const LoadedLayer& L, uint32_t l, cudaStream_t st, uint32_t rows, uint32_t max_groups,
                             __nv_bfloat16* prefix_ptr, const void* pf_next_attn, uint32_t pf_next_attn_b,
                             ProfileAcc* prof, cudaEvent_t& e_cur, C1Fusion policy = c1_fusion(false, false),
                             bool short_decode = false);  // short_decode: KIMI_C1_SHORT_UNFUSED
#endif
#if KIMI_C1_SHORT_UNFUSED_CHECK
    uint8_t* short_ref = nullptr;  // [12, 3584] quantized bytes followed by [12, 112] scales
    unsigned long long* short_counts = nullptr;  // bytes checked, differing bytes
    unsigned long long short_last_bytes = 0;
    unsigned long long short_steps = 0;
    bool short_check_report(bool release, bool launched = true);
#endif
    void record_pass(cudaStream_t st, uint32_t max_m, uint32_t max_groups,
                     bool inplace_kda, bool tree_mla, bool with_head,
                     ProfileAcc* prof = nullptr, bool with_greedy_argmax = true, bool short_decode = false);
    KimiFastStatus apply_gumbel_sampling_if_needed(const uint64_t* abs_positions, uint32_t M, cudaStream_t st);
    KimiFastStatus enqueue_extract_logprobs(
        const uint32_t* row_indices, const uint32_t* d_winners, uint32_t count, uint32_t top_k, cudaStream_t st);
    KimiFastStatus enqueue_extract_logprobs(
        const uint32_t* row_indices, uint32_t count, uint32_t top_k, cudaStream_t st) {
        return enqueue_extract_logprobs(row_indices, d_out_tokens, count, top_k, st);
    }
    KimiFastStatus finalize_logprobs_host(
        uint32_t count, const uint32_t* row_top_ks, const uint32_t* chosen_tokens,
        std::vector<KimiTokenLogprob>* out_vec) const;
    KimiFastStatus finalize_logprobs_synced(
        uint32_t count, const uint32_t* row_top_ks, const uint32_t* chosen_tokens,
        std::vector<KimiTokenLogprob>* out_vec);
    KimiFastStatus run_profiled_pass(uint32_t active_m, bool inplace_kda, bool tree_mla, bool with_greedy_argmax, ProfileAcc* prof,
                                     bool short_decode = false);
    bool capture_one(cudaGraph_t& g, cudaGraphExec_t& ge, uint32_t max_m, uint32_t max_groups,
                     bool inplace_kda, bool tree_mla, bool with_head, bool with_greedy_argmax = true, bool short_decode = false);
    bool capture_verify_bucket(StaticGraph& slot, uint32_t cap, bool inplace, bool gumbel);
    bool capture_graphs();
    bool ensure_prefill_graph_synced();
    bool ensure_static_graph_synced(uint32_t active_rows, bool inplace_m1, bool is_gumbel, cudaGraphExec_t* out_ge, bool short_decode = false);
    KimiFastStatus run_dynamic_ctx_v6_pass(const KimiStepState& eff_state, bool with_head, ProfileAcc* prof = nullptr);

    // Chunked & sharded prefill (src/engine_prefill.cu)
    bool ensure_pf_v7_ws();
    KimiFastStatus exec_prefill_v7_all(const uint32_t* tokens, uint32_t num_tokens, uint32_t start_pos,
                                       bool need_head_last, uint32_t* out_next_token,
#if KIMI_TURBO_PREFILL_DYNK
                                       uint32_t prompt_remaining,
#endif
                                       uint32_t top_logprobs = 0u
#if KIMI_COALESCE_COLD_PREFIX
                                       , const PrefillKdaCkpts* ckpts = nullptr
#endif
                                       );
    KimiFastStatus exec_prefill_chunk_v5(const uint32_t* tokens, uint32_t M, uint32_t start_pos,
                                         bool is_last_chunk, bool need_head, uint32_t* out_next_token,
#if KIMI_TURBO_PREFILL_DYNK
                                         uint32_t dynk_rows,
#endif
                                         uint32_t top_logprobs = 0u);
    KimiFastStatus finish_prefill_chunk_v5(uint32_t M, uint32_t start_pos, uint32_t bank_cnt,
                                           bool is_last_chunk, bool need_head, uint32_t* out_next_token,
                                           uint32_t top_logprobs);
#if KIMI_DSPARK_CTX_WITH_TIP
    enum ShardedDraftCapture { kSkipDraft, kCaptureC1, kCaptureConcurrentTip };
#else
    using ShardedDraftCapture = bool;
    static constexpr bool kSkipDraft = false, kCaptureC1 = true;
#endif
    KimiFastStatus exec_prefill_sharded_v8(uint32_t sid, const uint32_t* tokens, uint32_t M,
                                           uint32_t start_pos, bool is_last_chunk,
                                           bool need_head, uint32_t* out_next_token,
                                           uint32_t top_logprobs = 0u,
                                           ShardedDraftCapture draft_capture = kCaptureC1,
                                           const PrefillKdaCkpts* kda_ckpts = nullptr);

    // Continuous batching, sched_v7 sync & sharded KV decode (src/engine_batch.cu)
#if KIMI_LONGCTX_CTRL_SLIM_CHECK
    KimiFastStatus ctrl_check_report(bool release);
#endif
    bool ensure_batch_arena_ready(bool need_moe_sc = false);
    uint32_t sched_v7_max_seqs_bound() const {
        return std::min<uint32_t>(SCHED_MAX_SEQS, std::max<uint32_t>(max_concurrency * 2u, 16u));
    }
#if KIMI_MLA_LOCAL_MIRROR
    rkv::TicketStep<rkv::C1PassState> begin_mirror_step(uint32_t sid,
                                                        rkv::TicketStep<rkv::C1PassState>::StopFn stop) {
#if KIMI_MLA_MIRROR_COMPACT
        if (batch_arena.mirror_state.retire_before_step(sid)) release_mirror_hi();
#endif
        if (!c1_pass_state.continues(sid, c1_work_gen)) batch_arena.mirror_state.len = 0;
        return rkv::TicketStep<rkv::C1PassState>(c1_pass_state, sid, &c1_work_gen, stop, this);
    }
    bool mirror_active(uint32_t sid, uint32_t rows) const {
        return batch_arena.mirror_wanted && mla_mirror::in_window(rows) && c1_pass_state.open &&
               c1_pass_state.sid == sid;
    }
    KimiFastStatus prepare_mirror(uint32_t rows);
    KimiFastStatus fill_mirror(uint32_t rows);
#if KIMI_MLA_MIRROR_COMPACT
    uint64_t lazy_ram_total();
    KimiFastStatus agree_mirror_preparation(KimiFastStatus rc);
    KimiFastStatus acquire_mirror_tier(uint32_t rows);
    void release_mirror_hi();
#endif
    cudaError_t append_copy_mirror(uint32_t sid, uint32_t pos, uint32_t count, uint32_t layers, cudaStream_t st);
    void patch_copy_wave(uint32_t layer, uint32_t first, uint32_t n, uint32_t total, bool direct);
    KimiFastStatus attend_copy_mirror(uint32_t layer, uint32_t rows, const __nv_bfloat16* base,
                                     uint64_t stride, uint32_t max_pages, uint32_t owner_bound);
#if KIMI_MLA_LOCAL_MIRROR_CHECK
    cudaError_t check_mirror_append(const uint32_t* pages, uint32_t start, uint32_t count, cudaStream_t st);
    void check_mirror_selection(uint32_t layer, uint32_t first, uint32_t rows, cudaStream_t st);
#endif
    uint64_t mirror_reservation_bytes() const {
        if (!sharded_kv || !rdma_enabled || comm_mem.loopback_mode != 0u || cfg.world_size <= 1u ||
            max_context_tokens <= mla_mirror::first_length) return 0u;
#if KIMI_MLA_RANK_PARTIAL_LSE
        if (cfg.world_size == KIMI_TP_RANKS) return 0u;
#endif
#if KIMI_MLA_MIRROR_COMPACT
        const uint32_t n_mla = uint32_t(ctx_pools.size());
        const uint64_t rkv_pool_b =
#if KIMI_REMOTE_KV_CACHE && !KIMI_REMOTE_KV_CACHE_CHECK
            rkv::ArenaView::pool_bytes(n_mla);
#else
            0ull;
#endif
        return mla_mirror::arena_extra_bytes(n_mla, rkv_pool_b);
#else
        return mla_mirror::bytes(uint32_t(ctx_pools.size()));
#endif
    }
    void reserve_mirror_host_state();
    uint32_t plan_mirror_fill(uint32_t first, uint32_t rows, cudaStream_t st);
    void fill_mirror_layer(const __nv_bfloat16* base, uint64_t stride, uint32_t max_pages,
                           uint32_t layer, uint32_t peak, cudaStream_t st);
#endif
    KimiFastStatus attend_wide_gathered_mla(const __nv_bfloat16* pages, uint64_t stride,
        uint32_t local_pages, CtxV6BatchGatheredSeqDesc* descs, uint32_t seq, uint32_t seqs,
        uint32_t first_row, uint32_t rows, uint32_t committed, uint32_t peak_tokens, bool dsa, cudaStream_t st,
        CtxV6MlaScratch* scratch
#if KIMI_MLA_LOCAL_MIRROR
        , uint32_t copy_sid = SCHED_INVALID_SEQ, uint32_t layer = 0u, uint32_t mirror_bound = 0u
#endif
        );
    KimiFastStatus attend_c1_selected_mla(const __nv_bfloat16* pages, uint64_t stride, uint32_t layer,
                                         uint32_t rows, cudaStream_t st);
    void build_c1_sharded_descs(const uint32_t* ancestor_mask, uint32_t layers, cudaStream_t st
#if KIMI_MLA_LOCAL_MIRROR
                                , const __nv_bfloat16* mirror = nullptr
#endif
                                );
#if KIMI_MLA_RANK_PARTIAL_LSE
    bool uses_rank_partial_lse(uint32_t rows) const;
    KimiFastStatus launch_rank_partial_lse(const __nv_bfloat16* pages, uint64_t page_stride,
                                          uint32_t mla_idx, uint32_t rows, cudaStream_t st);
#endif
    void launch_uu_and_compact_kv(
        const __nv_bfloat16* mla_base, uint64_t page_stride, uint32_t max_local_pages,
        uint32_t r0, uint32_t n_rows, uint32_t row_base,
        const uint32_t* d_in_slots, const uint32_t* d_in_counts,
        const uint32_t* d_seq_row_starts,
        uint32_t upper_keys_bound, bool in_graph,
        __nv_bfloat16* out_unique_kv, cudaStream_t st,
        const uint32_t* d_ancestor_mask = nullptr);
    void launch_uu_union(
        uint32_t r0, uint32_t n_rows, uint32_t row_base,
        const uint32_t* d_in_slots, const uint32_t* d_in_counts,
        const uint32_t* d_seq_row_starts, cudaStream_t st,
        const uint32_t* d_ancestor_mask);
#if KIMI_UNION_BITMAP
    // launch_uu_union's bitmap form (uu_union.cuh), taken when the arena holds the bitmap.
    void launch_uu_union_bitmap_rows(
        uint32_t r0, uint32_t n_rows, uint32_t row_base,
        const uint32_t* d_in_slots, const uint32_t* d_in_counts,
        const uint32_t* d_seq_row_starts, cudaStream_t st,
        const uint32_t* d_ancestor_mask);
#endif
#if KIMI_REMOTE_KV_CACHE
    // C=1 sharded pass: union, cache plan, gather of the misses into the pool and remap translation (one MLA layer).
    cudaError_t launch_uu_delta_kv(
        const __nv_bfloat16* mla_base, uint64_t page_stride, uint32_t max_local_pages,
        uint32_t n_rows, const uint32_t* d_in_slots, const uint32_t* d_in_counts,
        uint32_t upper_keys_bound, uint32_t mla_idx, cudaStream_t st);
#endif
#if KIMI_REMOTE_KV_CACHE_CHECK
    // Check build: waits for the stream and prints the device check counters (src/engine_batch.cu). Fails (and
    // stops the mesh) when the counters cannot be read.
    KimiFastStatus rkv_check_report(const char* why, bool force);
#endif
#if KIMI_UNION_BITMAP_CHECK || KIMI_KDA_LINEAR_FAST_CHECK
    // Check builds of the union bitmap / linear KDA schedule: waits for the stream and prints the device counters
    // after the first step, every 64 steps, on every new mismatch and when `force` is set. Fails (and stops the
    // mesh) when the counters cannot be read.
    KimiFastStatus decode_check_report(const char* why, bool force);
#endif
#if KIMI_MLA_LOCAL_MIRROR_CHECK
    KimiFastStatus mirror_report(bool release);
#endif
    bool sync_kda_slot_to_engine(uint32_t slot, cudaStream_t st);
    bool sync_engine_to_kda_slot(uint32_t slot, cudaStream_t st);
    bool prepare_sharded_page_restore(uint32_t seq_id, uint32_t num_tokens, cudaStream_t st,
                                     const __nv_bfloat16** layers, uint64_t& page_stride);
    bool sync_sched_pages_to_ctx_pools(uint32_t seq_id, uint32_t num_tokens, cudaStream_t st,
                                     bool restore_pages);
    bool sync_ctx_pools_range_to_sched(uint32_t seq_id, uint32_t start_pos, uint32_t count, cudaStream_t st);
    int32_t flush_c1_mirror_to_sched(cudaStream_t st);
    int32_t sync_ctrl_status(int32_t local_status, bool admission_recoverable = false);
    // A sticky scheduler fault (sched_v7_fault_status) turns a local OK or ADMISSION into KIMI_BATCH_ERR_CUDA. Every
    // runtime cross-rank agreement passes its local status through this, so none can succeed on a rank whose
    // scheduler state may differ from its peers'.
    int32_t with_sched_fault(int32_t rc) const {
        const bool soft = (rc == KIMI_BATCH_OK || rc == KIMI_BATCH_ERR_ADMISSION
#if KIMI_COALESCE_COLD_PREFIX
                           || rc == KIMI_BATCH_ERR_PREFIX_WAIT
#endif
                           );
        return (soft && sched && sched_v7_fault_status(sched) != SCHED_OK) ? int32_t(KIMI_BATCH_ERR_CUDA) : rc;
    }
    KimiFastStatus run_dynamic_ctx_v6_sharded_pass(uint32_t sid, const KimiStepState& eff_state, bool with_head);
    int32_t exec_batched_forward_v8(const uint32_t* active_seqs, uint32_t n_active,
                                    KimiBatchSeqResult* out_results);
#if KIMI_SHORT_SUFFIX_DECODE_PASS
    // Rank-local entry points for lockstep mesh tests that inspect each rank's device state between steps.
    int32_t acquire_local(const uint32_t* tokens, uint32_t n, float temp, uint32_t max_tokens,
                          uint32_t& sid, uint32_t& hit);
    int32_t step_local(uint32_t sid, KimiBatchSeqResult& result);
    int32_t release_local(uint32_t sid);
#endif
};

}  // namespace kimi

struct KimiFastHandle {
    kimi::KimiEngine* eng;
};
