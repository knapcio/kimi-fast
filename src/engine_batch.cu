// engine_batch.cu — Continuous batching, sched_v7 sync, sharded KV & Unique-Union compact RDMA
#include "engine_state.h"
#include "wide_copy_step.h"
#include "batch_plan_digest.h"
#include "../sched_v7/page_restore.h"
#include "../sched_v7/tip_retry.h"
#include "engine_ctrl.h"
#include "../include/kimi_prefill_dynk.cuh"
#include "short_routed.cuh"
#include "longctx_collectives.cuh"
#if KIMI_BATCH_DRAFT_TRIM
#include "../dspark_tree/batch_draft_trim.h"
#endif
#include "../comm_v5/comm_decode_v5.cuh"

#include <cuda.h>
#include <mutex>
#include <type_traits>
#include <unordered_map>
#include <utility>

// Compile-time A/B of the decode graph cache policy: make EXTRA_CXXFLAGS=-DKIMI_GRAPH_CACHE_LEGACY=1 restores one
// shared LRU of 3 entries (4 below a 2M-token pool) for C1 captures and 4 for batched captures.
#ifndef KIMI_GRAPH_CACHE_LEGACY
#define KIMI_GRAPH_CACHE_LEGACY 0
#endif
constexpr auto kRawGraphCacheLegacy = (KIMI_GRAPH_CACHE_LEGACY);
using RawGraphCacheLegacyType = std::remove_cv_t<decltype(kRawGraphCacheLegacy)>;
static_assert(std::is_integral<RawGraphCacheLegacyType>::value && !std::is_same<RawGraphCacheLegacyType, bool>::value,
              "KIMI_GRAPH_CACHE_LEGACY must be the integer constant 0 or 1");
static_assert(kRawGraphCacheLegacy == 0 || kRawGraphCacheLegacy == 1, "KIMI_GRAPH_CACHE_LEGACY must be 0 or 1");

// Measurement build: make EXTRA_CXXFLAGS=-DKIMI_UU_OVERLAP_PROBE=1 logs, on rank 0, the step-to-step overlap of the
// C=1 sharded Unique-Union key sets ("[i1ovl]" lines on stderr, see src/uu_overlap_probe.h). Synchronizes the
// stream after every sharded pass; results, decisions and collectives are unchanged.
#ifndef KIMI_UU_OVERLAP_PROBE
#define KIMI_UU_OVERLAP_PROBE 0
#endif
constexpr auto kRawUuOverlapProbe = (KIMI_UU_OVERLAP_PROBE);
using RawUuOverlapProbeType = std::remove_cv_t<decltype(kRawUuOverlapProbe)>;
static_assert(std::is_integral<RawUuOverlapProbeType>::value && !std::is_same<RawUuOverlapProbeType, bool>::value,
              "KIMI_UU_OVERLAP_PROBE must be the integer constant 0 or 1");
static_assert(kRawUuOverlapProbe == 0 || kRawUuOverlapProbe == 1, "KIMI_UU_OVERLAP_PROBE must be 0 or 1");
#if KIMI_UU_OVERLAP_PROBE
#include "uu_overlap_probe.h"
#endif
// Rank-0 batched step log under -DKIMI_SPEC_STEP_LOG=N (shared budget with the C=1 log in engine_api.cu): one P2BSTEP
// line per batched decode step and one P2BTREE line per decoding stream (measure/ scripts). Default 0 = off.
#ifndef KIMI_SPEC_STEP_LOG
#define KIMI_SPEC_STEP_LOG 0
#endif
// Measurement only, needs the step log: -DKIMI_BATCH_OVERDRAFT_LOG=1 drafts every drafted stream a second time to its
// per-stream row cap after the verified trees are final and logs that tree (P2BOD). The verify batch is unchanged;
// the step pays for a second draft call (logged as od_us). Default 0 = off.
#ifndef KIMI_BATCH_OVERDRAFT_LOG
#define KIMI_BATCH_OVERDRAFT_LOG 0
#endif
static_assert(KIMI_BATCH_OVERDRAFT_LOG == 0 || (KIMI_BATCH_OVERDRAFT_LOG == 1 && KIMI_SPEC_STEP_LOG > 0),
              "KIMI_BATCH_OVERDRAFT_LOG=1 needs KIMI_SPEC_STEP_LOG > 0");
#if KIMI_SPEC_STEP_LOG > 0
#include <cstdarg>
#endif

namespace kimi {

#if KIMI_SPEC_STEP_LOG > 0
extern uint64_t g_spec_step_log_steps;  // engine_api.cu
#endif

// The C1 key holds the exact verify row count, which the horizon changes from step to step: keep one graph per
// possible width so a width change never evicts a graph that is still in use.
static constexpr size_t KIMI_C1_GRAPH_CACHE_CAP    = KIMI_MAX_DECODE_M;
static constexpr size_t KIMI_BATCH_GRAPH_CACHE_CAP = 4u;
static constexpr uint32_t KIMI_C1_GRAPH_KEY_BIT    = 0x100u;  // BatchGraphKey::sharded_mode of C1ShardedPass graphs

bool decode_graph_cache_legacy() { return kRawGraphCacheLegacy != 0; }

// Insertion never reallocates: an executable instantiated and agreed on by all ranks cannot be stranded by a
// throwing push_back. Per kind at most cap entries (legacy: at most 4 in total).
static void reserve_batch_graphs(KimiEngine& e) {
    e.batch_graphs.reserve(KIMI_C1_GRAPH_CACHE_CAP + KIMI_BATCH_GRAPH_CACHE_CAP);
}

#if KIMI_MLA_LOCAL_MIRROR
void KimiEngine::reserve_mirror_host_state() {
    reserve_batch_graphs(*this);
    batch_arena.tmp_pages_buf.reserve(size_t(max_seq_pages) + 2u);
}
#endif

// Frees room for one more graph of the capturing path's kind (C1 or batched; legacy: any kind) by evicting the
// least recently used entries. Every rank sees the same key/invalidation sequence and therefore the same ticks,
// so every rank evicts the same entries.
static void evict_batch_graphs_for_capture(KimiEngine& e, bool c1, size_t cap) {
    for (;;) {
        size_t n = 0u, vic = 0u;
        for (size_t i = 0u; i < e.batch_graphs.size(); i++) {
            const bool is_c1 = (e.batch_graphs[i].key.sharded_mode & KIMI_C1_GRAPH_KEY_BIT) != 0u;
            if (kRawGraphCacheLegacy == 0 && is_c1 != c1) continue;
            if (n == 0u || e.batch_graphs[i].last_use < e.batch_graphs[vic].last_use) vic = i;
            n++;
        }
        if (n < cap) return;
        if (e.batch_graphs[vic].exec)  cudaGraphExecDestroy(e.batch_graphs[vic].exec);
        if (e.batch_graphs[vic].graph) cudaGraphDestroy(e.batch_graphs[vic].graph);
        e.batch_graphs.erase(e.batch_graphs.begin() + long(vic));
    }
}

// Logs every capture up to the 16th, then every 64th, so a thrashing cache cannot flood stderr.
static bool graph_capture_logged(uint64_t capture_no) {
    return capture_no <= 16u || (capture_no % 64u) == 0u;
}

// Diagnostics go through the driver API so that a failed probe neither sets nor clears the runtime's last-error
// state that the engine's launch checks read. -1 / 0 mean "not available".
static int64_t device_free_bytes() {
    size_t free_b = 0u, total_b = 0u;
    return (cuMemGetInfo(&free_b, &total_b) == CUDA_SUCCESS) ? int64_t(free_b) : int64_t(-1);
}

static size_t graph_node_count(cudaGraph_t g) {
    size_t n = 0u;
    return (cuGraphGetNodes(g, nullptr, &n) == CUDA_SUCCESS) ? n : size_t(0u);
}

static void log_graph_capture(const KimiEngine& e, const char* which, const KimiEngine::GraphCacheStats& s,
                              const KimiEngine::BatchGraphKey& k, size_t nodes, uint64_t capture_us,
                              int64_t free_before, int64_t free_after) {
    char nodes_s[24] = "n/a", free_s[32] = "n/a";
    if (nodes > 0u) std::snprintf(nodes_s, sizeof(nodes_s), "%zu", nodes);
    if (free_before >= 0 && free_after >= 0) {
        std::snprintf(free_s, sizeof(free_s), "%+.1f MiB", double(free_after - free_before) / 1048576.0);
    }
    std::fprintf(stderr,
                 "[kimi_fast r%u] %s graph capture #%llu: rows=%u seqs=%u blks=%u send_k=%u own=%u nodes=%s "
                 "cached=%zu %.1f ms, replays=%llu, device free change %s\n",
                 e.cfg.rank, which, (unsigned long long)s.captures, k.b_cap, k.s_cap, k.max_blks_bkt, k.max_eff_bkt,
                 k.max_own_bkt, nodes_s, e.batch_graphs.size(), double(capture_us) / 1000.0,
                 (unsigned long long)s.replays, free_s);
}

#if !KIMI_LONE_DECODER_FAST_PATH
// Rank-uniform synced DSA scratch watermark keyed by BatchExecArena*.
// Updated ONLY at cross-rank lockstep agreement points so det_need_ctrl_sync,
// graph-cache invalidation, and BatchGraphKey stay strictly identical across all ranks.
static std::mutex g_synced_dsa_scr_mu;
static std::unordered_map<const BatchExecArena*, std::pair<uint32_t, uint32_t>> g_synced_dsa_scr_map;
#endif

uint32_t aligned_dsa_scr_cap(uint32_t need_keys) {
    uint32_t cap = std::max<uint32_t>(4096u, need_keys);
    return (cap + 1023u) & ~1023u;
}

uint32_t aligned_dsa_scr_rows(uint32_t need_rows) {
    uint32_t rows = std::max<uint32_t>(need_rows, CTX_V6_MAX_TREE_M);
    return std::min<uint32_t>(rows, BatchExecArena::MAX_B);
}

#if KIMI_LONE_DECODER_FAST_PATH
uint32_t get_synced_dsa_scr_cap(const BatchExecArena* ba) { return ba->synced_keys; }
uint32_t get_synced_dsa_scr_rows(const BatchExecArena* ba) { return ba->synced_rows; }

void note_synced_dsa_scr(const BatchExecArena* ba, uint32_t need_keys, uint32_t need_rows) {
    ba->synced_keys = std::max(ba->synced_keys, aligned_dsa_scr_cap(need_keys));
    ba->synced_rows = std::max(ba->synced_rows, aligned_dsa_scr_rows(need_rows));
}

void reset_synced_dsa_scr(const BatchExecArena* ba) {
    ba->synced_keys = ba->synced_rows = 0u;
}
#else
uint32_t get_synced_dsa_scr_cap(const BatchExecArena* ba) {
    std::lock_guard<std::mutex> lk(g_synced_dsa_scr_mu);
    auto it = g_synced_dsa_scr_map.find(ba);
    return (it != g_synced_dsa_scr_map.end()) ? it->second.first : 0u;
}

uint32_t get_synced_dsa_scr_rows(const BatchExecArena* ba) {
    std::lock_guard<std::mutex> lk(g_synced_dsa_scr_mu);
    auto it = g_synced_dsa_scr_map.find(ba);
    return (it != g_synced_dsa_scr_map.end()) ? it->second.second : 0u;
}

void note_synced_dsa_scr(const BatchExecArena* ba, uint32_t need_keys, uint32_t need_rows) {
    const uint32_t cap  = aligned_dsa_scr_cap(need_keys);
    const uint32_t rows = aligned_dsa_scr_rows(need_rows);
    std::lock_guard<std::mutex> lk(g_synced_dsa_scr_mu);
    auto& e = g_synced_dsa_scr_map[ba];
    if (cap  > e.first)  e.first  = cap;
    if (rows > e.second) e.second = rows;
}

void reset_synced_dsa_scr(const BatchExecArena* ba) {
    std::lock_guard<std::mutex> lk(g_synced_dsa_scr_mu);
    g_synced_dsa_scr_map.erase(ba);
}
#endif

// Extended comm_v5_ext launchers (defined in src/kimi_comm_v5_ext.cu)
void launch_comm_v5_up_allgather_add_residual_f32_pf(
    const CommV5DevMem& mem, const __nv_bfloat16* local_up_bf16, uint32_t up_count,
    const float* ms_full_f32, __nv_bfloat16* dst_prefix, const KimiStepState* d_state,
    uint32_t explicit_m, uint32_t slot, cudaStream_t stream, int split_shared,
    const void* prefetch_ptr, uint32_t prefetch_bytes);

void launch_comm_v5_dsa_topk_allgather_capped(
    const CommV5DevMem& mem,
    const float* d_local_scores,
    const uint32_t* d_local_pos,
    const uint32_t* d_local_slots,
    const uint32_t* d_local_counts,
    uint32_t M,
    uint32_t keep_k,
    uint32_t send_k,
    float* d_out_rank_scores,
    uint32_t* d_out_rank_pos,
    uint32_t* d_out_rank_slots,
    uint32_t* d_out_rank_counts,
    uint32_t slot,
    cudaStream_t stream);


static constexpr uint32_t KIMI_BATCH_SH_K2_PREFETCH_BYTES = 3u * 8u * 56u * 4096u; // 5,505,024 B (gate+up+down)

// Rows per call when `rows` are split into the fewest balanced pieces of at most `slot_rows`.
static inline uint32_t balanced_piece_rows(uint32_t rows, uint32_t slot_rows) {
    const uint32_t pieces = (rows + slot_rows - 1u) / slot_rows;
    return (pieces <= 1u) ? rows : (rows + pieces - 1u) / pieces;
}
static_assert(COMM_V5_MS_ROUTED_SLOT_ROWS >= KIMI_MAX_DECODE_M, "a routed c_ms slot must hold 16 rows");
static_assert(COMM_V5_AUX_SHARED_SLOT_ROWS >= KIMI_MAX_DECODE_M, "a shared c_aux slot must hold 16 rows");

static inline uint32_t c1_dsa_blks_bucket(uint32_t blks) {
    if (blks == 0u) return 0u;
    if (blks <= 4u) return 4u;
    if (blks <= 8u) return 8u;
    return dsa_blks_bucket(blks);
}

static inline uint32_t dsa_send_k_bucket(uint32_t k) {
    if (k <= 544u)  return 544u;   // <= 2 owned pages + 16 staged (3.8x less RDMA)
    if (k <= 800u)  return 800u;   // <= 3 owned pages + 16 staged (2.6x less RDMA)
    if (k <= 1056u) return 1056u;  // <= 4 owned pages + 16 staged (1.9x less RDMA)
    if (k <= 1568u) return 1568u;  // <= 6 owned pages + 16 staged (1.3x less RDMA)
    return KIMI_IDX_KEEP;
}

uint32_t C1OwnerCounts::graph_bound(uint32_t rows) const {
    const uint32_t k = std::min(rows * KIMI_IDX_KEEP, std::max(1u, peak_tokens));
    if (k <= 608u)   return 608u;    // 1 AUX round/layer
    if (k <= 1216u)  return 1216u;   // 2 AUX rounds/layer
    if (k <= 2432u)  return 2432u;   // 4 AUX rounds/layer
    if (k <= 4864u)  return 4864u;   // 8 AUX rounds/layer
    if (k <= 9728u)  return 9728u;   // 16 AUX rounds/layer
    if (k <= 19456u) return 19456u;  // 32 AUX rounds/layer
    return 32768u;                   // 54 AUX rounds/layer
}

// Count committed pages and valid tokens by canonical owner, including a partial final page.
void C1OwnerCounts::add(uint32_t gp, uint32_t lp, uint32_t tokens, uint32_t world) {
    const uint32_t owner = sched_page_owner(gp, lp, world);
    peak_pages = std::max(peak_pages, ++pages[owner]);
    lengths[owner] += std::min<uint32_t>(SCHED_PAGE_TOKENS, tokens - lp * SCHED_PAGE_TOKENS);
    peak_tokens = std::max(peak_tokens, lengths[owner]);
}

__global__ __launch_bounds__(128, 4)
void batched_dsa_kv_write_kernel(
    const __nv_bfloat16* __restrict__ d_dsa_rows,
    const uint32_t* __restrict__ src_rows,
    const uint32_t* __restrict__ dst_pages,
    const uint32_t* __restrict__ dst_offs,
    uint32_t num_writes,
    uint32_t mla_layer,
    uint32_t num_mla_layers,
    uint32_t rank,
    uint32_t world_size,
    uint32_t max_local_pages,
    __nv_bfloat16* __restrict__ d_dsa_slab)
{
    uint32_t w = blockIdx.x;
    if (w >= num_writes) return;
    uint32_t gp = dst_pages[w];
    uint32_t lp;
    if (!sched_page_decode_local(gp, 0u, rank, world_size, true, &lp)) return;
    if (lp >= max_local_pages) return;
    uint32_t off = dst_offs[w];
    if (off >= SCHED_PAGE_TOKENS) return;
    uint32_t sr = src_rows[w];
    uint32_t tid = threadIdx.x;
    if (tid < KIMI_IDX_DIM) {
        uint64_t dst_idx = ((uint64_t(lp) * num_mla_layers + mla_layer) * SCHED_PAGE_TOKENS + off) * KIMI_IDX_DIM + tid;
        d_dsa_slab[dst_idx] = d_dsa_rows[uint64_t(sr) * KIMI_IDX_DIM + tid];
    }
}


// 1-Kernel Patch of C1 Sharded Descriptors across all MLA layers (replaces 96 H2D memcpys)
__global__ __launch_bounds__(32, 1)
void patch_c1_sharded_descs_kernel(
    CtxV6BatchDsaSeqDesc* __restrict__ dsa_descs,
    CtxV6BatchGatheredSeqDesc* __restrict__ gath_descs,
    __nv_bfloat16* const* __restrict__ stage_dsa_ptrs,
    __nv_bfloat16* const* __restrict__ stage_mla_ptrs,
    const uint32_t* __restrict__ d_ancestor_mask,
    const uint32_t* __restrict__ d_node_depths,
#if KIMI_MLA_LOCAL_MIRROR
    const __nv_bfloat16* mirror, uint64_t mirror_layer_elems, const uint32_t* slots, const uint32_t* counts,
    const KimiStepState* state,
#endif
#if KIMI_MLA_RANK_PARTIAL_LSE
    CtxV6BatchSeqMlaDesc* mla_descs, const uint32_t* owner_slots,
    const uint32_t* global_counts,
#endif
    uint32_t num_mla_layers)
{
    uint32_t ml = threadIdx.x;
    if (ml >= num_mla_layers) return;
    uint64_t idx = uint64_t(ml) * SCHED_MAX_SEQS;
    dsa_descs[idx].d_stage_dsa      = stage_dsa_ptrs[ml];
    dsa_descs[idx].d_ancestor_mask  = d_ancestor_mask;
    dsa_descs[idx].d_node_depths    = d_node_depths;
#if KIMI_MLA_LOCAL_MIRROR
    if (mirror) {
        gath_descs[idx].d_kv_base = mirror + ml * mirror_layer_elems;
        gath_descs[idx].d_topk_slots = slots;
        gath_descs[idx].d_topk_counts = counts;
        gath_descs[idx].committed_kv_len = state->kv_len;
    }
#endif
    gath_descs[idx].d_stage_mla     = stage_mla_ptrs[ml];
#if KIMI_MLA_RANK_PARTIAL_LSE
    mla_descs[idx].d_topk_slots  = owner_slots;
    mla_descs[idx].d_topk_counts = global_counts;
    mla_descs[idx].d_stage_mla   = stage_mla_ptrs[ml];
    mla_descs[idx].include_staged = 1u;
#endif
}

// 1-Warp Sub-Slice Descriptor Patch for >16-row Prefill Sequences in Sharded Batched UU+MLA
__global__ __launch_bounds__(32, 1)
void patch_batch_gath_subslice_kernel(
    CtxV6BatchGatheredSeqDesc* __restrict__ gath_desc,
    const uint32_t* __restrict__ topk_slots,
    const uint32_t* __restrict__ topk_counts,
    uint32_t slice_row_count,
    uint32_t full_staged_count
#if KIMI_MLA_LOCAL_MIRROR
    , const __nv_bfloat16* mirror_base = nullptr, const BatchStepGpuMeta* meta = nullptr
#endif
    )
{
    if (threadIdx.x == 0u) {
#if KIMI_MLA_LOCAL_MIRROR
        if (mirror_base) {
            gath_desc->d_kv_base = mirror_base;
            gath_desc->committed_kv_len = meta->prev_pos[0];
            full_staged_count = meta->row_count[0];
            slice_row_count = min(slice_row_count, full_staged_count);
        }
#endif
        gath_desc->d_topk_slots     = topk_slots;
        gath_desc->d_topk_counts    = topk_counts;
        gath_desc->row_start        = 0u;
        gath_desc->row_count        = slice_row_count;
        gath_desc->staged_mla_count = full_staged_count;
    }
}


// 1-Kernel C1 DSpark Accepted Taps Compaction (replaces 5 * 16 cudaMemcpyAsync calls!)
__global__ __launch_bounds__(256, 4)
void c1_copy_dspark_taps_kernel(
    const __nv_bfloat16* __restrict__ dspark_taps,     // [5, 16, 7168]
    __nv_bfloat16* __restrict__ dspark_acc_taps,       // [5, 16, 7168]
    const uint32_t* __restrict__ accepted_path,
    uint32_t count)
{
    uint32_t k  = blockIdx.x;
    uint32_t ti = blockIdx.y;
    if (k >= count || ti >= 5u) return;
    uint32_t node = accepted_path[k];
    if (node >= KIMI_MAX_DECODE_M) return;
    constexpr uint32_t HIDDEN_V4 = KIMI_HIDDEN / 8u;  // 896 uint4s
    const uint4* src = reinterpret_cast<const uint4*>(
        dspark_taps + (uint64_t(ti) * 16ull + node) * KIMI_HIDDEN);
    uint4* dst = reinterpret_cast<uint4*>(
        dspark_acc_taps + (uint64_t(ti) * 16ull + k) * KIMI_HIDDEN);
    for (uint32_t i = threadIdx.x; i < HIDDEN_V4; i += 256u) {
        dst[i] = src[i];
    }
}

// 1-Kernel C1 Pre-Projected DSpark Context Compaction (5x fewer bytes than raw 5-tap copy!)
__global__ __launch_bounds__(256, 4)
void c1_copy_dspark_ctx_bf16_kernel(
    const __nv_bfloat16* __restrict__ src_all,         // [16, 7168]
    __nv_bfloat16* __restrict__ dst_acc,               // [16, 7168]
    const uint32_t* __restrict__ accepted_path,
    uint32_t count)
{
    uint32_t k = blockIdx.x;
    if (k >= count) return;
    uint32_t node = accepted_path[k];
    if (node >= KIMI_MAX_DECODE_M) return;
    constexpr uint32_t HIDDEN_V4 = KIMI_HIDDEN / 8u;   // 896 uint4s
    const uint4* src = reinterpret_cast<const uint4*>(src_all + uint64_t(node) * KIMI_HIDDEN);
    uint4* dst = reinterpret_cast<uint4*>(dst_acc + uint64_t(k) * KIMI_HIDDEN);
    for (uint32_t i = threadIdx.x; i < HIDDEN_V4; i += 256u) {
        dst[i] = src[i];
    }
}

// 1-Kernel Batched Multi-Slot Accepted Tap Compaction (0 spills!)
// Copies n_copies accepted target rows from ba.dspark_taps[ti, src_row, :] into
// ba.dspark_acc_taps[dst_slot, ti, dst_pos, :] across all 5 tap layers in parallel.
__global__ __launch_bounds__(256, 4)
void batch_copy_dspark_taps_kernel(
    const __nv_bfloat16* __restrict__ dspark_taps,     // [5, 64, 7168]
    __nv_bfloat16* __restrict__ dspark_acc_taps,       // [16, 5, 8, 7168]
    const uint32_t* __restrict__ src_rows,             // [n_copies]
    const uint32_t* __restrict__ dst_slots,            // [n_copies]
    const uint32_t* __restrict__ dst_positions,        // [n_copies]
    uint32_t n_copies)
{
    uint32_t k  = blockIdx.x;
    uint32_t ti = blockIdx.y;
    if (k >= n_copies || ti >= DSPARK_NUM_TAPS) return;
    uint32_t sr   = src_rows[k];
    uint32_t slot = dst_slots[k];
    uint32_t dp   = dst_positions[k];
    if (sr >= SCHED_MAX_BATCH_ROWS || slot >= DSPARK_MULTI_KV_SLOTS || dp >= DSPARK_MULTI_MAX_TAPS_PER_SLOT) return;
    constexpr uint32_t HIDDEN_V4 = KIMI_HIDDEN / 8u;
    const uint4* src = reinterpret_cast<const uint4*>(
        dspark_taps + (uint64_t(ti) * SCHED_MAX_BATCH_ROWS + sr) * KIMI_HIDDEN);
    uint4* dst = reinterpret_cast<uint4*>(
        dspark_acc_taps + ((uint64_t(slot) * DSPARK_NUM_TAPS + ti) * DSPARK_MULTI_MAX_TAPS_PER_SLOT + dp) * KIMI_HIDDEN);
    for (uint32_t i = threadIdx.x; i < HIDDEN_V4; i += 256u) {
        dst[i] = src[i];
    }
}

// 1-Kernel C1 KDA + Conv Slab Sync (replaces 69 * 2 = 138 cudaMemcpyAsync calls!)
// dir = 0: eng -> sched_slab[slot]; dir = 1: sched_slab[slot] -> eng
__global__ __launch_bounds__(256, 4)
void c1_copy_kda_slab_kernel(
    float* __restrict__ kda_slab,
    __nv_bfloat16* __restrict__ conv_slab,
    float* const* __restrict__ eng_kda_ptrs,
    __nv_bfloat16* const* __restrict__ eng_conv_ptrs,
    uint32_t slot,
    uint32_t num_kda_layers,
    uint32_t dir)
{
    uint32_t kl = blockIdx.x;
    uint32_t h  = blockIdx.y;
    if (kl >= num_kda_layers || h >= SCHED_KDA_HEADS_TP6) return;
    constexpr uint32_t HEAD_F4 = (SCHED_KDA_HEAD_DIM * SCHED_KDA_HEAD_DIM) >> 2u;  // 4096 float4s
    float* slab_k = kda_slab + ((uint64_t(slot) * num_kda_layers + kl) * SCHED_KDA_HEADS_TP6 + h)
                  * (SCHED_KDA_HEAD_DIM * SCHED_KDA_HEAD_DIM);
    float* eng_k  = eng_kda_ptrs[kl] + uint64_t(h) * (SCHED_KDA_HEAD_DIM * SCHED_KDA_HEAD_DIM);
    const float4* src_k = reinterpret_cast<const float4*>((dir == 0u) ? eng_k : slab_k);
    float4*       dst_k = reinterpret_cast<float4*>((dir == 0u) ? slab_k : eng_k);
    for (uint32_t i = threadIdx.x; i < HEAD_F4; i += 256u) {
        dst_k[i] = src_k[i];
    }
    if (h == 0u) {
        constexpr uint32_t CONV_V4 = SCHED_KDA_CONV_ELEMS >> 3u;  // 2304 uint4s
        __nv_bfloat16* slab_c = conv_slab + (uint64_t(slot) * num_kda_layers + kl) * SCHED_KDA_CONV_ELEMS;
        __nv_bfloat16* eng_c  = eng_conv_ptrs[kl];
        const uint4* src_c = reinterpret_cast<const uint4*>((dir == 0u) ? eng_c : slab_c);
        uint4*       dst_c = reinterpret_cast<uint4*>((dir == 0u) ? slab_c : eng_c);
        for (uint32_t i = threadIdx.x; i < CONV_V4; i += 256u) {
            dst_c[i] = src_c[i];
        }
    }
}

// 1-Kernel C1 Range Copy: ctx_pools[] [start_pos .. start_pos + count - 1] -> sched_v7 sharded/replicated slabs
__global__ __launch_bounds__(256, 4)
void c1_copy_ctx_range_to_sched_kernel(
    __nv_bfloat16* const* __restrict__ ctx_mla_ptrs,
    __nv_bfloat16* const* __restrict__ ctx_dsa_ptrs,
    const uint32_t* __restrict__ seq_page_table,
    uint32_t start_pos,
    uint32_t count,
    uint32_t num_mla_layers,
    uint32_t world_size,
    uint32_t rank,
    uint32_t max_local_pages,
    __nv_bfloat16* __restrict__ mla_slab,
    __nv_bfloat16* __restrict__ dsa_slab)
{
    uint32_t ml = blockIdx.y;
    if (ml >= num_mla_layers) return;
    const __nv_bfloat16* src_mla_l = ctx_mla_ptrs[ml];
    const __nv_bfloat16* src_dsa_l = ctx_dsa_ptrs[ml];
    uint32_t tid = threadIdx.x;
    for (uint32_t r = blockIdx.x; r < count; r += gridDim.x) {
        uint32_t pos = start_pos + r;
        uint32_t lp  = pos >> SCHED_PAGE_SHIFT;
        uint32_t off = pos & (SCHED_PAGE_TOKENS - 1u);
        uint32_t gp  = seq_page_table[lp];
        uint32_t local_p;
        if (!sched_page_decode_local(gp, lp, rank, world_size, true, &local_p)) continue;
        if (local_p >= max_local_pages) continue;
        uint64_t slab_tok = (uint64_t(local_p) * num_mla_layers + ml) * SCHED_PAGE_TOKENS + off;
        if (tid < 72u) {  // 576 BF16 = 72 uint4s
            reinterpret_cast<uint4*>(mla_slab + slab_tok * 576ull)[tid] =
                reinterpret_cast<const uint4*>(src_mla_l + uint64_t(pos) * 576ull)[tid];
        }
        if (dsa_slab && src_dsa_l && tid < 16u) {  // 128 BF16 = 16 uint4s
            reinterpret_cast<uint4*>(dsa_slab + slab_tok * KIMI_IDX_DIM)[tid] =
                reinterpret_cast<const uint4*>(src_dsa_l + uint64_t(pos) * KIMI_IDX_DIM)[tid];
        }
    }
}

// 1-Kernel C1 Direct Staged->Sched Commit (for sharded_kv > 2K SpecTree dynamic verify!)
__global__ __launch_bounds__(256, 4)
void c1_commit_staged_kv_to_sched_kernel(
    __nv_bfloat16* const* __restrict__ stage_mla_ptrs,
    __nv_bfloat16* const* __restrict__ stage_dsa_ptrs,
    const uint32_t* __restrict__ accepted_path,
    const uint32_t* __restrict__ seq_page_table,
    uint32_t start_pos,
    uint32_t count,
    uint32_t num_mla_layers,
    uint32_t world_size,
    uint32_t rank,
    uint32_t max_local_pages,
#if KIMI_MLA_LOCAL_MIRROR
    __nv_bfloat16* __restrict__ mirror,
    uint32_t mirror_cap,
#endif
    __nv_bfloat16* __restrict__ mla_slab,
    __nv_bfloat16* __restrict__ dsa_slab)
{
    uint32_t k  = blockIdx.x;
    uint32_t ml = blockIdx.y;
    if (k >= count || ml >= num_mla_layers) return;
    uint32_t pos = start_pos + k;
#if KIMI_MLA_LOCAL_MIRROR
    if (mirror && pos < mirror_cap && threadIdx.x < 72u) {
        const uint32_t src = accepted_path[k];
        if (src < KIMI_MAX_DECODE_M) {
            auto* dst = mirror + ml * mla_mirror::layer_elems_for(mirror_cap) + uint64_t(pos) * mla_mirror::width;
            reinterpret_cast<uint4*>(dst)[threadIdx.x] =
                reinterpret_cast<const uint4*>(stage_mla_ptrs[ml] + uint64_t(src) * mla_mirror::width)[threadIdx.x];
        }
    }
#endif
    uint32_t lp  = pos >> SCHED_PAGE_SHIFT;
    uint32_t off = pos & (SCHED_PAGE_TOKENS - 1u);
    uint32_t gp  = seq_page_table[lp];
    uint32_t local_p;
    if (!sched_page_decode_local(gp, lp, rank, world_size, true, &local_p)) return;
    if (local_p >= max_local_pages) return;
    uint32_t node = accepted_path[k];
    if (node >= KIMI_MAX_DECODE_M) return;
    uint64_t slab_tok = (uint64_t(local_p) * num_mla_layers + ml) * SCHED_PAGE_TOKENS + off;
    uint32_t tid = threadIdx.x;
    if (tid < 72u) {
        reinterpret_cast<uint4*>(mla_slab + slab_tok * 576ull)[tid] =
            reinterpret_cast<const uint4*>(stage_mla_ptrs[ml] + uint64_t(node) * 576ull)[tid];
    }
    if (dsa_slab && stage_dsa_ptrs && stage_dsa_ptrs[ml] && tid < 16u) {
        reinterpret_cast<uint4*>(dsa_slab + slab_tok * KIMI_IDX_DIM)[tid] =
            reinterpret_cast<const uint4*>(stage_dsa_ptrs[ml] + uint64_t(node) * KIMI_IDX_DIM)[tid];
    }
}

// 1-Kernel Replicated Restore: sched_v7 -> ctx_pools[] [0..num_tokens-1]
__global__ __launch_bounds__(256, 4)
void c1_copy_sched_pages_to_ctx_kernel(
    const __nv_bfloat16* __restrict__ mla_slab,
    const __nv_bfloat16* __restrict__ dsa_slab,
    const uint32_t* __restrict__ seq_page_table,
    uint32_t num_tokens,
    uint32_t num_mla_layers,
    uint32_t max_local_pages,
    __nv_bfloat16* const* __restrict__ ctx_mla_ptrs,
    __nv_bfloat16* const* __restrict__ ctx_dsa_ptrs)
{
    uint32_t ml = blockIdx.y;
    if (ml >= num_mla_layers) return;
    __nv_bfloat16* dst_mla_l = ctx_mla_ptrs[ml];
    __nv_bfloat16* dst_dsa_l = ctx_dsa_ptrs[ml];
    uint32_t tid = threadIdx.x;
    for (uint32_t pos = blockIdx.x; pos < num_tokens; pos += gridDim.x) {
        uint32_t lp = pos >> SCHED_PAGE_SHIFT;
        uint32_t off = pos & (SCHED_PAGE_TOKENS - 1u);
        uint32_t gp = sched_page_local_index(seq_page_table[lp], 1u);
        if (gp >= max_local_pages) continue;
        uint64_t slab_tok = (uint64_t(gp) * num_mla_layers + ml) * SCHED_PAGE_TOKENS + off;
        if (tid < 72u) {
            reinterpret_cast<uint4*>(dst_mla_l + uint64_t(pos) * 576ull)[tid] =
                reinterpret_cast<const uint4*>(mla_slab + slab_tok * 576ull)[tid];
        }
        if (dsa_slab && dst_dsa_l && tid < 16u) {
            reinterpret_cast<uint4*>(dst_dsa_l + uint64_t(pos) * KIMI_IDX_DIM)[tid] =
                reinterpret_cast<const uint4*>(dsa_slab + slab_tok * KIMI_IDX_DIM)[tid];
        }
    }
}

// 1-Kernel C1 Page-Table / Owned Builder from sched_v7 d_page_table
__global__ __launch_bounds__(256, 2)
void build_c1_sharded_page_tables_kernel(
    const uint32_t* __restrict__ sched_pt,
    uint32_t num_logical_pages,
    uint32_t world_size,
    uint32_t rank,
    uint32_t* __restrict__ out_lpt,
    uint32_t* __restrict__ out_owned,
    uint32_t* __restrict__ out_gpages,
    uint32_t* __restrict__ out_num_owned)
{
    uint32_t tid  = threadIdx.x;
    uint32_t warp = tid >> 5u;
    uint32_t lane = tid & 31u;
    __shared__ uint32_t sm_wtot[8];
    __shared__ uint32_t sm_wbase[8];
    __shared__ uint32_t sm_tot;
    if (tid == 0u) sm_tot = 0u;
    __syncthreads();

    for (uint32_t base = 0u; base < num_logical_pages; base += 256u) {
        uint32_t lp = base + tid;
        uint32_t gp = (lp < num_logical_pages) ? sched_pt[lp] : SCHED_INVALID_SLOT;
        uint32_t local_p;
        bool own = sched_page_decode_local(gp, lp, rank, world_size, false, &local_p);
        if (lp < num_logical_pages) {
            if (out_gpages) out_gpages[lp] = gp;
            if (out_lpt)    out_lpt[lp]    = own ? local_p : CTX_V6_INVALID_SLOT;
        }
        uint32_t m    = __ballot_sync(0xFFFFFFFFu, own);
        uint32_t loff = __popc(m & ((1u << lane) - 1u));
        if (lane == 31u) sm_wtot[warp] = loff + (own ? 1u : 0u);
        __syncthreads();
        if (tid == 0u) {
            uint32_t s = sm_tot;
            for (uint32_t w = 0u; w < 8u; w++) { sm_wbase[w] = s; s += sm_wtot[w]; }
            sm_tot = s;
        }
        __syncthreads();
        if (own && out_owned) out_owned[sm_wbase[warp] + loff] = lp;
        __syncthreads();
    }
    if (tid == 0u && out_num_owned) *out_num_owned = sm_tot;
}

// 1-Kernel Per-Step Batch Page-Table & Multi-Layer Descriptor Builder (replaces 1,152 H2D uploads!)
__global__ __launch_bounds__(256, 2)
void build_batch_seq_page_tables_kernel(
    const BatchStepGpuMeta* __restrict__ meta,
    const uint32_t* const* __restrict__ sched_pt_ptrs,
    uint32_t* __restrict__ batch_lpt,
    uint32_t* __restrict__ batch_owned,
    uint32_t* __restrict__ batch_gpages,
    const uint32_t** __restrict__ uu_seq_gpages_ptrs,
    uint32_t* __restrict__ uu_seq_n_gp,
    uint32_t* __restrict__ d_row_seq_map,
    uint32_t* __restrict__ d_sample_rows,
    uint32_t* __restrict__ uu_row_seq,
    uint32_t* __restrict__ uu_row_mode,
    uint32_t* __restrict__ uu_row_comm,
    const __nv_bfloat16* __restrict__ stage_mla_all,
    const __nv_bfloat16* __restrict__ stage_dsa_all,
    const uint32_t* __restrict__ dsa_loc_slots,
    const uint32_t* __restrict__ dsa_loc_counts,
    __nv_bfloat16* __restrict__ gathered_kv,
    const uint32_t* __restrict__ uu_remap_slots,
    const uint32_t* __restrict__ uu_row_out_cnts,
    const uint32_t* __restrict__ d_ancestor_mask,
    const uint32_t* __restrict__ d_node_depths,
    CtxV6BatchSeqMlaDesc* __restrict__ d_mla_descs,
    CtxV6BatchDsaSeqDesc* __restrict__ d_dsa_descs,
    CtxV6BatchGatheredSeqDesc* __restrict__ d_gath_descs)
{
    uint32_t si = blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5u;
    uint32_t lane = tid & 31u;
    if (si == 0u) {
        for (uint32_t r = meta->total_rows + tid; r < meta->b_cap; r += blockDim.x) {
            d_row_seq_map[r] = SCHED_INVALID_SEQ;
            uu_row_seq[r] = 0u;
            uu_row_mode[r] = 2u;
            uu_row_comm[r] = 0u;
        }
    }
    if (si >= meta->num_seqs) {
        if (tid == 0u) {
            uu_seq_gpages_ptrs[si] = nullptr;
            uu_seq_n_gp[si]        = 0u;
        }
        for (uint32_t ml = tid; ml < meta->n_mla_total; ml += 256u) {
            d_mla_descs[uint64_t(ml) * SCHED_MAX_SEQS + si]  = CtxV6BatchSeqMlaDesc{};
            d_dsa_descs[uint64_t(ml) * SCHED_MAX_SEQS + si]  = CtxV6BatchDsaSeqDesc{};
            d_gath_descs[uint64_t(ml) * SCHED_MAX_SEQS + si] = CtxV6BatchGatheredSeqDesc{};
        }
        return;
    }

    __shared__ uint32_t sm_wtot[8];
    __shared__ uint32_t sm_wbase[8];
    __shared__ uint32_t sm_own_tot;
    if (tid == 0u) sm_own_tot = 0u;
    __syncthreads();

    uint32_t sid     = meta->seq_id[si];
    uint32_t n_lp    = meta->n_lp[si];
    uint32_t world   = meta->kv_world;
    uint32_t rank    = meta->kv_rank;
    uint32_t max_lpt = meta->max_lpt_pages;
    const uint32_t* spt = sched_pt_ptrs[sid];
    uint32_t* lpt = batch_lpt    + uint64_t(si) * max_lpt;
    uint32_t* own = batch_owned  + uint64_t(si) * max_lpt;
    uint32_t* gp  = batch_gpages + uint64_t(si) * max_lpt;

    for (uint32_t base = 0u; base < n_lp; base += 256u) {
        uint32_t lp = base + tid;
        uint32_t g  = (lp < n_lp && spt) ? spt[lp] : SCHED_INVALID_SLOT;
        uint32_t local_p;
        bool is_own = sched_page_decode_local(g, lp, rank, world, world == 1u, &local_p);
        if (lp < n_lp) {
            gp[lp]  = g;
            lpt[lp] = is_own ? local_p : CTX_V6_INVALID_SLOT;
        }
        uint32_t m    = __ballot_sync(0xFFFFFFFFu, is_own);
        uint32_t loff = __popc(m & ((1u << lane) - 1u));
        if (lane == 31u) sm_wtot[warp] = loff + (is_own ? 1u : 0u);
        __syncthreads();
        if (tid == 0u) {
            uint32_t s = sm_own_tot;
            for (uint32_t w = 0u; w < 8u; w++) { sm_wbase[w] = s; s += sm_wtot[w]; }
            sm_own_tot = s;
        }
        __syncthreads();
        if (is_own) own[sm_wbase[warp] + loff] = lp;
        __syncthreads();
    }

    uint32_t rs       = meta->row_start[si];
    uint32_t rc       = meta->row_count[si];
    uint32_t prev_pos = meta->prev_pos[si];
    uint32_t need_dsa = meta->need_dsa_seq[si];
    uint32_t n_own    = sm_own_tot;
    uint32_t n_mla    = meta->n_mla_total;
    uint32_t max_b    = meta->max_b_stride;

    // Greedy <=16-row whole-sequence wave packing so Unique-Union works up to B=64 rows!
    uint32_t wave_r0  = rs;
    if (tid == 0u) {
        uint32_t cur_r0  = meta->row_start[0];
        uint32_t cur_sum = 0u;
        for (uint32_t k = 0u; k <= si; k++) {
            uint32_t k_rc = meta->row_count[k];
            if (k > 0u && cur_sum + k_rc > CTX_V6_MAX_TREE_M) {
                cur_r0  = meta->row_start[k];
                cur_sum = k_rc;
            } else {
                cur_sum += k_rc;
            }
            if (k == si) wave_r0 = cur_r0;
        }
    }
    wave_r0 = __shfl_sync(0xFFFFFFFFu, wave_r0, 0);

    for (uint32_t k = tid; k < rc; k += 256u) {
        uint32_t r = rs + k;
        d_row_seq_map[r] = si;
        if (r < max_b) {
            uu_row_seq[r]  = si;
            uu_row_mode[r] = need_dsa ? 0u : 1u;
            uu_row_comm[r] = prev_pos;
        }
    }
    if (tid == 0u) {
        uu_seq_gpages_ptrs[si] = gp;
        uu_seq_n_gp[si]        = n_lp;
    }
    if (si == 0u) {
        for (uint32_t k = tid; k < meta->sample_count; k += 256u) {
            d_sample_rows[k] = meta->sample_rows[k];
        }
        for (uint32_t k = meta->sample_count + tid; k < meta->b_cap; k += 256u) {
            d_sample_rows[k] = 0u;
        }
    }

    const uint32_t rel_rs = rs - wave_r0;
    const bool seq_tree = (meta->has_tree_spec != 0u && meta->is_prefill[si] == 0u && rc > 1u && rc <= CTX_V6_MAX_TREE_M);
    // The C1 sharded pass passes no stage buffers (it patches the DSA and gathered stage pointers afterwards), so a
    // null base stays null instead of becoming an offset from null.
    for (uint32_t ml = tid; ml < n_mla; ml += 256u) {
        CtxV6BatchSeqMlaDesc md{};
        md.d_local_page_table    = lpt;
        md.d_owned_logical_pages = (world > 1u) ? own : nullptr;
        md.d_stage_mla           = stage_mla_all ? stage_mla_all + (uint64_t(ml) * max_b + rs) * 576ull : nullptr;
        md.d_ancestor_mask       = (seq_tree && d_ancestor_mask) ? (d_ancestor_mask + rs) : nullptr;
        md.d_topk_slots          = need_dsa ? (dsa_loc_slots + uint64_t(rs) * KIMI_IDX_KEEP) : nullptr;
        md.d_topk_counts         = need_dsa ? (dsa_loc_counts + rs) : nullptr;
        md.row_start             = rs;
        md.row_count             = rc;
        md.max_logical_pages     = n_lp;
        md.num_owned_pages       = (world > 1u) ? n_own : 0u;
        md.committed_kv_len      = prev_pos;
        md.staged_mla_count      = rc;
        md.include_staged        = 1u;
        md.keep_k                = KIMI_IDX_KEEP;
        d_mla_descs[uint64_t(ml) * SCHED_MAX_SEQS + si] = md;

        CtxV6BatchDsaSeqDesc dd{};
        dd.d_local_page_table    = lpt;
        dd.d_owned_logical_pages = own;
        dd.d_stage_dsa           = stage_dsa_all ? stage_dsa_all + (uint64_t(ml) * max_b + rs) * KIMI_IDX_DIM : nullptr;
        dd.d_ancestor_mask       = (seq_tree && d_ancestor_mask) ? (d_ancestor_mask + rs) : nullptr;
        dd.d_node_depths         = (seq_tree && d_node_depths)   ? (d_node_depths   + rs) : nullptr;
        dd.row_start             = rs;
        dd.row_count             = rc;
        dd.max_logical_pages     = n_lp;
        dd.num_owned_pages       = n_own;
        dd.committed_kv_len      = prev_pos;
        dd.staged_count          = rc;
        dd.include_staged        = meta->include_staged;
        dd.need_dsa              = need_dsa;
        d_dsa_descs[uint64_t(ml) * SCHED_MAX_SEQS + si] = dd;

        CtxV6BatchGatheredSeqDesc gd{};
        gd.d_kv_base        = gathered_kv;
        gd.d_stage_mla      = stage_mla_all ? stage_mla_all + (uint64_t(ml) * max_b + rs) * 576ull : nullptr;
        gd.d_topk_slots     = uu_remap_slots + uint64_t(rs) * KIMI_IDX_KEEP;
        gd.d_topk_counts    = uu_row_out_cnts + rs;
        gd.d_ancestor_mask  = (seq_tree && d_ancestor_mask) ? (d_ancestor_mask + rs) : nullptr;
        gd.row_start        = rel_rs;
        gd.row_count        = rc;
        gd.committed_kv_len = meta->uu_unique_cap;
        gd.staged_mla_count = rc;
        gd.keep_k           = KIMI_IDX_KEEP;
        gd.mode             = CTX_V6_GATH_UNIQUE_INDEXED;
        d_gath_descs[uint64_t(ml) * SCHED_MAX_SEQS + si] = gd;
    }
}

// 1-Kernel Batched Sample Bank Row Gather (replaces up to 160 cudaMemcpyAsync D2D calls!)
__global__ __launch_bounds__(256, 4)
void batch_gather_sample_banks_kernel(
    __nv_bfloat16* const* __restrict__ src_banks,
    __nv_bfloat16* const* __restrict__ dst_banks,
    const uint32_t* __restrict__ sample_rows,
    uint32_t num_banks,
    uint32_t n_sample,
    const KimiStepState* __restrict__ d_state = nullptr)
{
    uint32_t i = blockIdx.x;
    uint32_t b = blockIdx.y;
    uint32_t eff_n = d_state ? d_state->active_rows : n_sample;
    if (i >= eff_n || b >= num_banks) return;
    uint32_t sr = sample_rows[i];
    constexpr uint32_t HIDDEN_V4 = KIMI_HIDDEN / 8u;
    const uint4* src = reinterpret_cast<const uint4*>(src_banks[b] + uint64_t(sr) * KIMI_HIDDEN);
    uint4*       dst = reinterpret_cast<uint4*>(dst_banks[b] + uint64_t(i) * KIMI_HIDDEN);
    for (uint32_t c = threadIdx.x; c < HIDDEN_V4; c += 256u) {
        dst[c] = src[c];
    }
}

}  // namespace kimi
#include "uu_union.cuh"
namespace kimi {

// Scatter U gathered unique BF16 vectors (plus STAGED_BIT entries) back to sequential order via uu_remap_slots
__global__ __launch_bounds__(256, 4)
void scatter_remapped_kv_to_shared_kernel(
    const __nv_bfloat16* __restrict__ gathered_unique_kv,
    const __nv_bfloat16* __restrict__ stage_mla,
    uint32_t staged_count,
    const uint32_t* __restrict__ remap_row,
    const uint32_t* __restrict__ row_count_ptr,
    const uint32_t* __restrict__ uu_meta,
    uint32_t max_count,
    __nv_bfloat16* __restrict__ out_shared_kv)
{
    uint32_t tid   = threadIdx.x;
    uint32_t U     = uu_meta ? uu_meta[0] : 0xFFFFFFFFu;
    uint32_t count = row_count_ptr ? min(max_count, *row_count_ptr) : max_count;
    for (uint32_t k = blockIdx.x; k < count; k += gridDim.x) {
        uint32_t uidx = remap_row[k];
        if (uidx == CTX_V6_INVALID_SLOT) continue;
        const __nv_bfloat16* src = nullptr;
        if ((uidx & CTX_V6_STAGED_BIT) != 0u) {
            uint32_t snode = uidx & 0x7FFFFFFFu;
            if (stage_mla && snode < staged_count) {
                src = stage_mla + uint64_t(snode) * 576ull;
            }
        } else if (uidx < U) {
            src = gathered_unique_kv + uint64_t(uidx) * 576ull;
        }
        if (src && tid < 72u) {
            reinterpret_cast<uint4*>(out_shared_kv + uint64_t(k) * 576ull)[tid] =
                reinterpret_cast<const uint4*>(src)[tid];
        }
    }
}

// Broadcast shared logical [0..count-1] into ctx_pools[ml] pages for <= 2K sharded prefix restore
__global__ __launch_bounds__(256, 4)
void scatter_remapped_kv_to_ctx_pool_kernel(
    const __nv_bfloat16* __restrict__ gathered_unique_kv,
    const uint32_t* __restrict__ remap_row0,
    const uint32_t* __restrict__ row_count_ptr,
    const uint32_t* __restrict__ uu_meta,
    uint32_t max_count,
    __nv_bfloat16* __restrict__ ctx_mla_pages)
{
    uint32_t tid   = threadIdx.x;
    uint32_t U     = uu_meta ? uu_meta[0] : 0xFFFFFFFFu;
    uint32_t count = row_count_ptr ? min(max_count, *row_count_ptr) : max_count;
    for (uint32_t k = blockIdx.x; k < count; k += gridDim.x) {
        uint32_t uidx = remap_row0[k];
        if (tid < 72u && uidx != CTX_V6_INVALID_SLOT &&
            (uidx & CTX_V6_STAGED_BIT) == 0u && uidx < U) {
            reinterpret_cast<uint4*>(ctx_mla_pages + uint64_t(k) * 576ull)[tid] =
                reinterpret_cast<const uint4*>(gathered_unique_kv + uint64_t(uidx) * 576ull)[tid];
        }
    }
}

// ============================================================================
// Compact Owner-Packed Selected-KV RDMA Collectives (SLOT_AUX + ALLGATHER_BULK)
// ============================================================================
namespace shkv_comm {
using namespace kimi_comm_v5;

static constexpr uint32_t SHKV_SLOT_IDLE    = 0u;
static constexpr uint32_t SHKV_SLOT_SENDING = 1u;
static constexpr uint32_t SHKV_SLOT_STAGING = 2u;
static constexpr uint32_t SHKV_SLOT_WAITING = 3u;

static constexpr uint32_t SHKV_PF_IDLE        = 0u;
static constexpr uint32_t SHKV_PF_SC_CLAIM    = 1u;
static constexpr uint32_t SHKV_PF_GATHER_SENT = 4u;
static constexpr uint32_t SHKV_PF_GA_CLAIM    = 5u;

__device__ __forceinline__ uint32_t* shkv_ptr_valid(const CommV5DevMem& m, uint32_t s) {
    return m.gpu_ctl ? &m.gpu_ctl->fused_valid[s] : &m.ctl->split_pending_valid[s];
}
__device__ __forceinline__ uint32_t* shkv_ptr_bytes(const CommV5DevMem& m, uint32_t s) {
    return m.gpu_ctl ? &m.gpu_ctl->fused_bytes[s] : &m.ctl->split_pending_bytes[s];
}
__device__ __forceinline__ uint64_t* shkv_ptr_seq(const CommV5DevMem& m, uint32_t s) {
    return m.gpu_ctl ? &m.gpu_ctl->fused_seq[s] : &m.ctl->split_pending_seq[s];
}
__device__ __forceinline__ uint32_t* shkv_ptr_grid(const CommV5DevMem& m, uint32_t s) {
    return m.gpu_ctl ? &m.gpu_ctl->fused_grid[s] : &m.ctl->fused_active_grid[s];
}
__device__ __forceinline__ uint64_t* shkv_ptr_mask(const CommV5DevMem& m, uint32_t s) {
    return m.gpu_ctl ? &m.gpu_ctl->fused_follower_mask[s] : &m.ctl->fused_follower_mask[s];
}
__device__ __forceinline__ const uint8_t* shkv_recv_ptr(
    const CommV5DevMem& m, uint32_t s, uint32_t parity, uint32_t peer)
{
    const uint64_t bank = uint64_t(s) * COMM_V5_DECODE_PARITIES + parity;
    return m.decode_recv + (bank * COMM_V5_MAX_RANKS + peer) * COMM_V5_DECODE_SLOT_BYTES;
}

__device__ __forceinline__ bool shkv_begin_slot(
    const CommV5DevMem& mem, uint32_t slot, uint32_t tid,
    uint64_t& sm_idx, uint64_t& sm_seq, uint32_t& sm_ok,
    bool use_credit_fast = false)
{
    if (use_credit_fast && mem.credit_fast != 0u) {
        if (tid < 32u) {
            uint64_t ridx = 0ull, rseq = 0ull;
            bool ok = begin_decode_credit_warp0(
                mem, slot, shkv_ptr_valid(mem, slot), SHKV_SLOT_IDLE, SHKV_SLOT_SENDING, ridx, rseq);
            if (tid == 0u) {
                sm_ok  = ok ? 1u : 0u;
                sm_idx = ridx;
                sm_seq = rseq;
            }
        }
    } else if (tid == 0u) {
        if (check_fault(mem) || slot >= COMM_V5_DECODE_SLOTS) {
            sm_ok = 0u;
        } else if (atomic_cas_gpu_u32(shkv_ptr_valid(mem, slot), SHKV_SLOT_IDLE, SHKV_SLOT_SENDING) != SHKV_SLOT_IDLE) {
            set_gpu_err(mem, COMM_V5_ERR_INVALID_ARG);
            sm_ok = 0u;
        } else {
            const uint64_t seq      = mem.ctl->decode_slot_seq[slot] + 1ull;
            mem.ctl->decode_slot_seq[slot] = seq;
            const uint32_t gslot    = decode_gslot(slot, seq);
            const bool has_prev     = (*ptr_slot_has_sent(mem, gslot) != 0u);
            const uint64_t prev_seq = *ptr_slot_last_seq(mem, gslot);
            const uint64_t idx = reserve_ring_idx(mem);
            sm_ok  = wait_ring_and_slot_credit(mem, idx, has_prev, gslot, prev_seq) ? 1u : 0u;
            sm_idx = idx;
            sm_seq = seq;
        }
    }
    __syncthreads();
    return sm_ok != 0u;
}

__device__ __forceinline__ bool shkv_follower_wait_seq(
    const CommV5DevMem& mem, uint32_t slot, uint32_t expected_bytes, uint64_t& out_seq)
{
    __shared__ uint64_t sm_fseq;
    __shared__ uint32_t sm_fok;
    if (threadIdx.x == 0u) {
        uint32_t ok = (slot < COMM_V5_DECODE_SLOTS && blockIdx.x < 64u && !check_fault(mem)) ? 1u : 0u;
        uint64_t sq = 0ull;
        if (ok != 0u) {
            const uint64_t t0  = (mem.timeout_ns != 0ull) ? globaltimer_ns() : 0ull;
            uint32_t spin      = 0u;
            const bool use_gpu = (mem.gpu_ctl != nullptr);
            uint32_t* valid_p  = shkv_ptr_valid(mem, slot);
            for (;;) {
                if (spin != 0u && (spin & 63u) == 0u && check_fault(mem)) { ok = 0u; break; }
                uint32_t st = use_gpu ? ld_acq_gpu_u32(valid_p) : ld_vol_global_u32(valid_p);
                if (st == SHKV_SLOT_WAITING || st == SHKV_SLOT_STAGING) {
                    if (!use_gpu) st = ld_acq_gpu_u32(valid_p);
                    if (st == SHKV_SLOT_WAITING || st == SHKV_SLOT_STAGING) {
                        uint32_t g_act = *shkv_ptr_grid(mem, slot);
                        uint32_t b_a   = *shkv_ptr_bytes(mem, slot);
                        sq             = *shkv_ptr_seq(mem, slot);
                        if (g_act != gridDim.x || b_a != expected_bytes) {
                            set_gpu_err(mem, COMM_V5_ERR_INVALID_ARG);
                            ok = 0u;
                            break;
                        }
                        unsigned long long bit  = 1ull << blockIdx.x;
                        unsigned long long prev = atomicOr(
                            reinterpret_cast<unsigned long long*>(shkv_ptr_mask(mem, slot)), bit);
                        uint32_t st_chk = ld_acq_gpu_u32(valid_p);
                        if ((prev & bit) != 0ull ||
                            !(st_chk == SHKV_SLOT_WAITING || st_chk == SHKV_SLOT_STAGING)) {
                            set_gpu_err(mem, COMM_V5_ERR_INVALID_ARG);
                            ok = 0u;
                            break;
                        }
                        break;
                    }
                }
                if (++spin >= (use_gpu ? 256u : 2048u)) {
                    if (mem.timeout_ns != 0ull && (globaltimer_ns() - t0) > mem.timeout_ns) {
                        set_gpu_err(mem, COMM_V5_ERR_GPU_TIMEOUT);
                        ok = 0u;
                        break;
                    }
                    sleep_ns(32u);
                }
            }
        }
        sm_fseq = sq;
        sm_fok  = ok;
    }
    __syncthreads();
    out_seq = sm_fseq;
    return sm_fok != 0u;
}

__device__ __forceinline__ bool shkv_stage_barrier(const CommV5DevMem& mem, uint32_t gslot, uint32_t tid) {
    if (gridDim.x <= 1u) { __syncthreads(); return !check_fault(mem); }
    __syncthreads();
    __shared__ uint32_t sm_go;
    uint32_t* cnt_p = mem.gpu_ctl ? &mem.gpu_ctl->copy_done_cnt[gslot] : &mem.ctl->cta_done_cnt[gslot];
    if (tid == 0u) {
        if (blockIdx.x == 0u) {
            const uint64_t t0  = (mem.timeout_ns != 0ull) ? globaltimer_ns() : 0ull;
            uint32_t spin = 0u, ok = 1u;
            const bool use_gpu = (mem.gpu_ctl != nullptr);
            for (;;) {
                if (spin != 0u && (spin & 63u) == 0u && check_fault(mem)) { ok = 0u; break; }
                uint32_t c = use_gpu ? ld_acq_gpu_u32(cnt_p) : ld_vol_global_u32(cnt_p);
                if (c >= (gridDim.x - 1u)) {
                    if (!use_gpu) (void)ld_acq_gpu_u32(cnt_p);
                    *cnt_p = 0u;
                    break;
                }
                if (++spin >= (use_gpu ? 256u : 2048u)) {
                    if (mem.timeout_ns != 0ull && (globaltimer_ns() - t0) > mem.timeout_ns) {
                        set_gpu_err(mem, COMM_V5_ERR_GPU_TIMEOUT);
                        ok = 0u;
                        break;
                    }
                    sleep_ns(32u);
                }
            }
            sm_go = ok;
        } else {
            atomic_add_gpu_u32(cnt_p, 1u);
            sm_go = check_fault(mem) ? 0u : 1u;
        }
    }
    __syncthreads();
    return sm_go != 0u;
}

__device__ __forceinline__ void shkv_end_slot_multi(const CommV5DevMem& mem, uint32_t slot, uint64_t seq, uint32_t tid) {
    __syncthreads();
    if (tid == 0u) {
        const uint32_t gslot = decode_gslot(slot, seq);
        uint32_t arrived = (gridDim.x == 1u) ? 0u : atomic_add_gpu_u32(ptr_cta_done_cnt(mem, gslot), 1u);
        if (arrived + 1u == gridDim.x) {
            *ptr_cta_enter_cnt(mem, gslot) = 0u;
            if (gridDim.x > 1u) *ptr_cta_done_cnt(mem, gslot) = 0u;
            st_rel_gpu_u32(shkv_ptr_valid(mem, slot), SHKV_SLOT_IDLE);
        }
    }
}

__device__ __forceinline__ uint64_t shkv_pf_layout_tag(
    uint32_t op, uint32_t chunk_rows, uint32_t cols, uint32_t elem_size)
{
    uint64_t h = 14695981039346656037ull;
    auto mix = [&](uint32_t v) { h ^= uint64_t(v); h *= 1099511628211ull; };
    mix(op); mix(chunk_rows); mix(cols); mix(elem_size);
    return (h == 0ull) ? 1ull : h;
}

__device__ __forceinline__ bool shkv_pf_claim_and_gate_send(
    const CommV5DevMem& mem, uint32_t pslot, uint64_t& out_target_gen)
{
    const uint32_t gslot_sc   = COMM_V5_DECODE_GSLOTS + pslot * 2u;
    const uint32_t gslot_ga   = gslot_sc + 1u;
    const uint64_t target_gen = mem.ctl->prefill_scatter_gen[pslot] + 1ull;
    out_target_gen            = target_gen;
    __shared__ uint32_t sm_ok;
    const uint32_t tid   = threadIdx.x;
    const bool use_gpu   = (mem.gpu_ctl != nullptr);
    uint64_t* gate_cnt_p = ptr_scatter_gate_cnt(mem, pslot);
    uint32_t* gate_ok_p  = ptr_scatter_gate_ok(mem, pslot);

    if (blockIdx.x == 0u) {
        if (tid == 0u) {
            bool ok = false;
            if (!check_fault(mem)) {
                if (atomic_cas_gpu_u32(&mem.ctl->prefill_phase[pslot], SHKV_PF_IDLE, SHKV_PF_SC_CLAIM) != SHKV_PF_IDLE) {
                    set_gpu_err(mem, COMM_V5_ERR_INVALID_ARG);
                } else {
                    ok = true;
                    if (mem.ctl->slot_has_sent[gslot_sc] != 0u) {
                        ok = wait_slot_send_credit(mem, true, gslot_sc, mem.ctl->slot_last_seq[gslot_sc]);
                    }
                    if (ok && mem.ctl->slot_has_sent[gslot_ga] != 0u) {
                        ok = wait_slot_send_credit(mem, true, gslot_ga, mem.ctl->slot_last_seq[gslot_ga]);
                    }
                    ok = ok && !check_fault(mem);
                }
            }
            sm_ok = ok ? 1u : 0u;
            if (gridDim.x > 1u) {
                *gate_ok_p = sm_ok;
                st_rel_gpu_u64(gate_cnt_p, target_gen);
            }
        }
        __syncthreads();
    } else {
        if (tid == 0u) {
            const uint64_t t0 = (mem.timeout_ns != 0ull) ? globaltimer_ns() : 0ull;
            uint32_t ok = 1u, spin = 0u;
            for (;;) {
                if (spin != 0u && (spin & 63u) == 0u && check_fault(mem)) { ok = 0u; break; }
                uint64_t v = use_gpu ? ld_acq_gpu_u64(gate_cnt_p) : ld_vol_global_u64(gate_cnt_p);
                if (v == target_gen) {
                    if (!use_gpu) (void)ld_acq_sys_u64(gate_cnt_p);
                    ok = (*gate_ok_p != 0u && !check_fault(mem)) ? 1u : 0u;
                    break;
                }
                if (++spin >= (use_gpu ? 128u : 2048u)) {
                    if (mem.timeout_ns != 0ull && (globaltimer_ns() - t0) > mem.timeout_ns) {
                        set_gpu_err(mem, COMM_V5_ERR_GPU_TIMEOUT);
                        ok = 0u;
                        break;
                    }
                    sleep_ns(32u);
                }
            }
            sm_ok = ok;
        }
        __syncthreads();
    }
    return sm_ok != 0u;
}

__device__ __forceinline__ bool shkv_pf_claim_phase(
    const CommV5DevMem& mem, uint32_t pslot, uint32_t expect_phase, uint32_t claim_phase,
    uint32_t chunk_rows, uint32_t cols, uint32_t ebytes)
{
    __shared__ uint32_t sm_claim_ok;
    if (threadIdx.x == 0u) {
        bool ok = !check_fault(mem) &&
                  (mem.ctl->prefill_pending_rows[pslot] == chunk_rows) &&
                  (mem.ctl->prefill_pending_cols[pslot] == cols) &&
                  (mem.ctl->prefill_pending_ebytes[pslot] == ebytes);
        if (ok && blockIdx.x == 0u) {
            if (atomic_cas_gpu_u32(&mem.ctl->prefill_phase[pslot], expect_phase, claim_phase) != expect_phase) {
                ok = false;
            }
        }
        if (!ok && !check_fault(mem)) set_gpu_err(mem, COMM_V5_ERR_INVALID_ARG);
        sm_claim_ok = ok ? 1u : 0u;
    }
    __syncthreads();
    return sm_claim_ok != 0u;
}

__device__ __forceinline__ void shkv_pf_publish_last_cta(
    const CommV5DevMem& mem, uint32_t pslot, uint32_t gslot_ga,
    uint32_t chunk_rows, uint32_t cols, uint32_t ebytes,
    uint32_t wi_bytes, uint64_t layout_tag, uint64_t target_gen)
{
    if (threadIdx.x != 0u) return;
    fence_sys();
    uint32_t arrived = (gridDim.x == 1u) ? 0u : atomic_add_gpu_u32(ptr_cta_done_cnt(mem, gslot_ga), 1u);
    if (arrived + 1u == gridDim.x) {
        if (gridDim.x > 1u) *ptr_cta_done_cnt(mem, gslot_ga) = 0u;
        const uint64_t seq  = mem.ctl->prefill_slot_seq[pslot] + 1ull;
        mem.ctl->prefill_slot_seq[pslot] = seq;
        const uint64_t ridx = reserve_ring_idx(mem);
        if (!wait_ring_and_slot_credit(mem, ridx, false, 0u, 0ull)) return;
        CommV5WorkItem* wi = &mem.ctl->ring[ridx % COMM_V5_RING_CAP];
        wi->epoch      = mem.epoch;
        wi->seq        = seq;
        wi->layout_tag = layout_tag;
        wi->op         = COMM_V5_OP_ALLGATHER_BULK;
        wi->slot       = pslot;
        wi->bytes      = wi_bytes;
        wi->flags      = 1u | (chunk_rows << 16u);
        wi->aux0       = cols;
        wi->aux1       = ebytes;
        mem.ctl->slot_last_seq[gslot_ga]       = seq;
        mem.ctl->slot_has_sent[gslot_ga]       = 1u;
        mem.ctl->prefill_pending_seq[pslot]    = seq;
        mem.ctl->prefill_pending_rows[pslot]   = chunk_rows;
        mem.ctl->prefill_pending_cols[pslot]   = cols;
        mem.ctl->prefill_pending_ebytes[pslot] = ebytes;
        if (target_gen != 0ull) mem.ctl->prefill_scatter_gen[pslot] = target_gen;
        st_rel_gpu_u32(&mem.ctl->prefill_phase[pslot], SHKV_PF_GATHER_SENT);
        st_rel_sys_u64(&wi->tag, ridx);
    }
}

__device__ __forceinline__ void shkv_pf_finish_idle(
    const CommV5DevMem& mem, uint32_t pslot, uint32_t gslot, uint32_t tid)
{
    __syncthreads();
    if (tid == 0u) {
        uint32_t arrived = (gridDim.x == 1u) ? 0u : atomic_add_gpu_u32(ptr_cta_done_cnt(mem, gslot), 1u);
        if (arrived + 1u == gridDim.x) {
            *ptr_cta_enter_cnt(mem, gslot) = 0u;
            if (gridDim.x > 1u) *ptr_cta_done_cnt(mem, gslot) = 0u;
            st_rel_gpu_u32(&mem.ctl->prefill_phase[pslot], SHKV_PF_IDLE);
        }
    }
}

}  // namespace shkv_comm

#if KIMI_MLA_RANK_PARTIAL_LSE
namespace {
constexpr uint32_t kLseAcc = KIMI_HEADS_TP6 * KIMI_KV_LATENT;
constexpr uint32_t kLseML = KIMI_HEADS_TP6 * 2u;
constexpr uint32_t kLseQ = kLseAcc + KIMI_HEADS_TP6 * KIMI_ROPE_DIM;
constexpr uint32_t kLsePartial = kLseAcc + kLseML;
constexpr uint32_t kLseSlot = 0u;
// Immediately after DSA, shared_kv holds the sending rank's packed query. The unused unique-row
// region holds all query slices, outgoing destination-major partials and incoming source-major planes.
static_assert(CTX_V6_MAX_TREE_M * kLseQ <= KIMI_IDX_KEEP * CTX_V6_MLA_DIM);
static_assert(KIMI_TP_RANKS * (2u * kLseQ + 8u * kLsePartial) <= KIMI_IDX_KEEP * CTX_V6_MLA_DIM * 2u);
static_assert(CTX_V6_MAX_TREE_M * kLsePartial * sizeof(float) <= COMM_V5_DEFAULT_PREFILL_PEER);

// DSA scores staged nodes once on rank zero. Its merged logical positions already include tree
// depth. Keep the global slot order (and thus the split-K boundaries) on both sides of a commit.
__global__ void select_owner_staged_slots(const BatchStepGpuMeta* meta, const uint32_t* const* page_tables,
    const uint32_t* slots, const uint32_t* positions, const uint32_t* counts, uint32_t* owner_slots) {
    const uint32_t row = blockIdx.y;
    const uint32_t k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= counts[row] || k >= KIMI_IDX_KEEP) return;
    const uint32_t i = row * KIMI_IDX_KEEP + k;
    uint32_t slot = slots[i];
    if (slot != CTX_V6_INVALID_SLOT && (slot & CTX_V6_STAGED_BIT)) {
        const uint32_t lp = positions[i] >> SCHED_PAGE_SHIFT;
        const uint32_t gp = page_tables[meta->seq_id[0]][lp];
        if (sched_page_owner(gp, lp, meta->kv_world) != meta->kv_rank) slot = CTX_V6_INVALID_SLOT;
    }
    owner_slots[i] = slot;
}

// Completes prefill_scatter_send_f32. Each peer sent this query owner exactly M rows' worth
// of FP32 data, laid out as acc[M,H,512] followed by ml[M,H,2]. Preserve the source rank index.
__global__ void mla_partial_scatter_wait(CommV5DevMem mem, uint32_t rows, float* acc, float* ml) {
    constexpr uint32_t scatter_sent = 2u, reduce_claim = 3u;
    const uint32_t wire_rows = rows * mem.ranks;
    const uint32_t gslot = COMM_V5_DECODE_GSLOTS + 2u * kLseSlot;
    if (!shkv_comm::shkv_pf_claim_phase(mem, kLseSlot, scatter_sent, reduce_claim, wire_rows, kLsePartial, 4u)) return;
    const uint64_t tag = shkv_comm::shkv_pf_layout_tag(COMM_V5_OP_PREFILL_SCATTER, wire_rows, kLsePartial, 4u);
    if (!kimi_comm_v5::multi_cta_wait_peers(mem, gslot, mem.ctl->prefill_pending_seq[kLseSlot],
                                            tag, mem.active_rails, nullptr, 0u)) return;
    const uint32_t acc_vecs = rows * kLseAcc / 4u;
    const uint32_t ml_vecs = rows * kLseML / 4u;
    for (uint32_t r = 0; r < mem.ranks; ++r) {
        const uint8_t* src = r == mem.rank
            ? mem.prefill_send + uint64_t(kLseSlot * COMM_V5_MAX_RANKS + r) * mem.prefill_peer_bytes
            : mem.prefill_recv + uint64_t(2u * kLseSlot * COMM_V5_MAX_RANKS + r) * mem.prefill_peer_bytes;
        const float4* plane = reinterpret_cast<const float4*>(src);
        for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < acc_vecs; i += gridDim.x * blockDim.x)
            reinterpret_cast<float4*>(acc)[r * acc_vecs + i] = plane[i];
        for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < ml_vecs; i += gridDim.x * blockDim.x)
            reinterpret_cast<float4*>(ml)[r * ml_vecs + i] = plane[acc_vecs + i];
    }
    shkv_comm::shkv_pf_finish_idle(mem, kLseSlot, gslot, threadIdx.x);
}
}  // namespace

KimiFastStatus KimiEngine::launch_rank_partial_lse(const __nv_bfloat16* pages, uint64_t page_stride,
                                                  uint32_t mla_idx, uint32_t rows, cudaStream_t st) {
    auto& ba = batch_arena;
    if (rows == 0u || rows > CTX_V6_MAX_TREE_M || comm_mem.ranks != KIMI_TP_RANKS ||
        comm_mem.loopback_mode || mla_idx >= ba.num_mla ||
        uint64_t(rows) * kLsePartial * sizeof(float) > comm_mem.prefill_peer_bytes)
        return KIMI_FAST_ERR_INVALID_ARG;
    const uint32_t wire_rows = rows * KIMI_TP_RANKS;
    const uint32_t latent = rows * kLseAcc;
    __nv_bfloat16* queries = ba.gathered_kv;
    float* send = reinterpret_cast<float*>(queries + wire_rows * kLseQ);
    float* recv_acc = send + wire_rows * kLsePartial;
    float* recv_ml = recv_acc + wire_rows * kLseAcc;

    // The rank-major DSA inputs are free after the global merge.
    select_owner_staged_slots<<<dim3((KIMI_IDX_KEEP + 255u) / 256u, rows), 256, 0, st>>>(
        ba.d_step_meta, ba.d_sched_pt_ptrs, ba.dsa_glb_slots, ba.dsa_glb_pos, ba.dsa_glb_counts, ba.dsa_rk_slots);
    if (cudaGetLastError() != cudaSuccess) return KIMI_FAST_ERR_CUDA;
    if (cudaMemcpyAsync(ba.shared_kv, mla_q_nope, latent * 2u, cudaMemcpyDeviceToDevice, st) != cudaSuccess ||
        cudaMemcpyAsync(ba.shared_kv + latent, mla_q_rope, rows * (kLseQ - kLseAcc) * 2u,
                        cudaMemcpyDeviceToDevice, st) != cudaSuccess) return KIMI_FAST_ERR_CUDA;
    // Each rank owns M consecutive transport rows. The block contains both complete query planes.
    kimi_comm_v5_prefill_sp_ag_bf16_send(&comm_mem, ba.shared_kv, nullptr, nullptr, wire_rows, kLseQ,
                                         0u, rows, kLseSlot, st);
    kimi_comm_v5_prefill_sp_ag_bf16_wait(&comm_mem, queries, nullptr, nullptr, wire_rows, kLseQ,
                                         0u, rows, kLseSlot, st);
    const auto* desc = ba.d_batch_mla_descs + mla_idx * SCHED_MAX_SEQS;
    for (uint32_t dest = 0; dest < KIMI_TP_RANKS; ++dest) {
        const auto* q = queries + dest * rows * kLseQ;
        float* partial = send + dest * rows * kLsePartial;
        auto rc = ctx_v6_tree_mla_attend_partial_batched_with_layout(CTX_V6_DESC_KEYS_ALIGNED16,
            pages, page_stride, desc, ba.d_row_seq_map, 1u, rows, KIMI_IDX_KEEP, &mla_scratch, q, q + latent, nullptr, partial, partial + latent, st);
        if (rc != KIMI_FAST_OK) return rc;
    }
    kimi_comm_v5_prefill_scatter_send_f32(&comm_mem, send, wire_rows, kLsePartial, kLseSlot, st);
    const uint32_t grid = std::min(8u, std::max(1u, comm_mem.max_wait_ctas));
    mla_partial_scatter_wait<<<grid, 256, 0, st>>>(comm_mem, rows, recv_acc, recv_ml);
    if (cudaGetLastError() != cudaSuccess) return KIMI_FAST_ERR_CUDA;
    return ctx_v6_sharded_mla_merge_f32(recv_acc, recv_ml, KIMI_TP_RANKS, rows, 0u, mla_out_lat, st);
}
#endif

// Compact Owner-Packed KV AllGather on COMM_V5_SLOT_AUX (<= 608 keys/rank/round, CUDA-Graph & loopback safe!)
__global__ __launch_bounds__(256, 2)
void comm_v5_compact_kv_ag_aux_kernel(
    CommV5DevMem mem,
    const __nv_bfloat16* __restrict__ mla_layer_base,
    uint64_t kv_page_stride_elems,
    uint32_t max_local_pages,
    const uint64_t* __restrict__ unique_keys,
    const uint32_t* __restrict__ owner_offs,
    const uint32_t* __restrict__ owner_cnts,
    const uint32_t* __restrict__ uu_meta,
    uint32_t c0,
    uint32_t slice_cap,
    __nv_bfloat16* __restrict__ out_unique_kv,
    uint32_t slot,
    uint32_t use_credit_fast = 0u)
{
    uint32_t max_own = uu_meta[1];
    if (c0 >= max_own) return;
    uint32_t round_keys = max_own - c0;
    if (round_keys > slice_cap) round_keys = slice_cap;
    const uint32_t tid   = threadIdx.x;
    const uint32_t bytes = round_keys * 1152u;
    if (bytes == 0u || bytes > COMM_V5_DECODE_SLOT_BYTES) {
        if (blockIdx.x == 0u && tid == 0u) kimi_comm_v5::set_gpu_err(mem, COMM_V5_ERR_GPU_OVERFLOW);
        return;
    }

    const uint64_t tag      = (0xE500ull << 48u) | (17ull << 32u) | uint64_t(bytes);
    uint64_t wait_seq       = 0ull;
    __shared__ uint64_t sm_idx;
    __shared__ uint64_t sm_seq;
    __shared__ uint32_t sm_ok;

    if (blockIdx.x == 0u) {
        if (!shkv_comm::shkv_begin_slot(mem, slot, tid, sm_idx, sm_seq, sm_ok, use_credit_fast != 0u)) return;
        if (tid == 0u && gridDim.x > 1u) {
            *shkv_comm::shkv_ptr_mask(mem, slot)  = 0ull;
            *shkv_comm::shkv_ptr_grid(mem, slot)  = gridDim.x;
            *shkv_comm::shkv_ptr_bytes(mem, slot) = bytes;
            *shkv_comm::shkv_ptr_seq(mem, slot)   = sm_seq;
            kimi_comm_v5::st_rel_gpu_u32(shkv_comm::shkv_ptr_valid(mem, slot), shkv_comm::SHKV_SLOT_STAGING);
        }
        __syncthreads();
        wait_seq = sm_seq;
    } else {
        if (!shkv_comm::shkv_follower_wait_seq(mem, slot, bytes, wait_seq)) return;
    }

    uint8_t* send_dst      = kimi_comm_v5::decode_send_ptr(mem, slot, wait_seq);
    const uint32_t my_tot  = owner_cnts[mem.rank];
    const uint32_t my_off0 = owner_offs[mem.rank] + c0;
    const uint32_t my_cnt  = (my_tot > c0) ? min(round_keys, my_tot - c0) : 0u;
    // A key whose page lies outside this rank's slab (a corrupt page table) still counts as a row of this round:
    // record an overflow, which fails the step, instead of silently sending what the bank held before. The
    // collective itself completes so that peers do not wait on this rank.
    bool bad_page = false;
    for (uint32_t j = blockIdx.x; j < my_cnt; j += gridDim.x) {
        uint64_t key64   = unique_keys[my_off0 + j];
        uint32_t gp      = uint32_t((key64 >> 8u) & 0xFFFFFFFFull);
        uint32_t off     = uint32_t(key64 & 255u);
        uint32_t local_p = sched_page_local_index(gp, mem.ranks);
        if (local_p >= max_local_pages) {
            bad_page = true;
        } else if (tid < 72u) {
            const uint4* src = reinterpret_cast<const uint4*>(
                mla_layer_base + uint64_t(local_p) * kv_page_stride_elems + uint64_t(off) * 576ull);
            uint4* dst = reinterpret_cast<uint4*>(send_dst + uint64_t(j) * 1152ull);
            dst[tid]   = src[tid];
        }
    }

    if (bad_page && tid == 0u) kimi_comm_v5::set_gpu_err(mem, COMM_V5_ERR_GPU_OVERFLOW);
    const uint32_t gslot = kimi_comm_v5::decode_gslot(slot, wait_seq);
    if (!shkv_comm::shkv_stage_barrier(mem, gslot, tid)) return;

    const uint32_t ar_rails = kimi_comm_v5::active_rails_for(mem, bytes);
    if (blockIdx.x == 0u) {
        if (tid == 0u) {
            CommV5WorkItem* wi = &mem.ctl->ring[sm_idx % COMM_V5_RING_CAP];
            if (use_credit_fast != 0u && mem.credit_fast != 0u) {
                wi->epoch      = mem.epoch;
                wi->seq        = wait_seq;
                wi->layout_tag = tag;
                wi->op         = COMM_V5_OP_ALLREDUCE;
                wi->slot       = slot;
                wi->bytes      = bytes;
                wi->flags      = COMM_V5_WFLAG_DEC_PARITY_SEND;
                wi->aux0       = bytes;
                wi->aux1       = 2u;
                *kimi_comm_v5::ptr_slot_last_seq(mem, gslot) = wait_seq;
                *kimi_comm_v5::ptr_slot_has_sent(mem, gslot) = kimi_comm_v5::slot_sent_flag_for_rails(ar_rails);
                if (gridDim.x == 1u) {
                    *shkv_comm::shkv_ptr_mask(mem, slot)  = 0ull;
                    *shkv_comm::shkv_ptr_grid(mem, slot)  = gridDim.x;
                    *shkv_comm::shkv_ptr_bytes(mem, slot) = bytes;
                    *shkv_comm::shkv_ptr_seq(mem, slot)   = wait_seq;
                }
                kimi_comm_v5::fence_sys();
                kimi_comm_v5::st_rel_sys_u64(&wi->tag, sm_idx);
                kimi_comm_v5::st_rel_gpu_u32(shkv_comm::shkv_ptr_valid(mem, slot), shkv_comm::SHKV_SLOT_WAITING);
            } else {
                kimi_comm_v5::fence_sys();
                wi->epoch      = mem.epoch;
                wi->seq        = wait_seq;
                wi->layout_tag = tag;
                wi->op         = COMM_V5_OP_ALLREDUCE;
                wi->slot       = slot;
                wi->bytes      = bytes;
                wi->flags      = COMM_V5_WFLAG_DEC_PARITY_SEND;
                wi->aux0       = bytes;
                wi->aux1       = 2u;
                *kimi_comm_v5::ptr_slot_last_seq(mem, gslot) = wait_seq;
                *kimi_comm_v5::ptr_slot_has_sent(mem, gslot) = 1u;
                mem.ctl->decode_last_send_seq[slot]          = wait_seq;
                mem.ctl->decode_has_sent[slot]               = 1u;
                if (gridDim.x == 1u) {
                    *shkv_comm::shkv_ptr_mask(mem, slot)  = 0ull;
                    *shkv_comm::shkv_ptr_grid(mem, slot)  = gridDim.x;
                    *shkv_comm::shkv_ptr_bytes(mem, slot) = bytes;
                    *shkv_comm::shkv_ptr_seq(mem, slot)   = wait_seq;
                }
                kimi_comm_v5::st_rel_gpu_u32(shkv_comm::shkv_ptr_valid(mem, slot), shkv_comm::SHKV_SLOT_WAITING);
                kimi_comm_v5::st_rel_sys_u64(&wi->tag, sm_idx);
            }
        }
        __syncthreads();
    }

    if (!kimi_comm_v5::multi_cta_wait_peers(mem, gslot, wait_seq, tag, ar_rails, nullptr, 0u)) return;

    const uint32_t parity = static_cast<uint32_t>(wait_seq & 1ull);
    for (uint32_t rk = 0u; rk < mem.ranks; rk++) {
        uint32_t rk_tot  = owner_cnts[rk];
        uint32_t rk_take = (rk_tot > c0) ? min(round_keys, rk_tot - c0) : 0u;
        uint32_t dst_off = owner_offs[rk] + c0;
        const uint8_t* src_rk = (rk == mem.rank) ? send_dst : shkv_comm::shkv_recv_ptr(mem, slot, parity, rk);
        for (uint32_t j = blockIdx.x; j < rk_take; j += gridDim.x) {
            if (tid < 72u) {
                reinterpret_cast<uint4*>(out_unique_kv + uint64_t(dst_off + j) * 576ull)[tid] =
                    reinterpret_cast<const uint4*>(src_rk + uint64_t(j) * 1152ull)[tid];
            }
        }
    }
    shkv_comm::shkv_end_slot_multi(mem, slot, wait_seq, tid);
}

#if KIMI_REMOTE_KV_CACHE || KIMI_MLA_LOCAL_MIRROR
// Indexed AUX gather. The owner's packed row i lands at out_rows[i], which selects a row-cache slot
// for a miss or the logical position for a mirror fill. The wire protocol matches the compact gather.
__global__ __launch_bounds__(256, 2)
void comm_v5_compact_kv_ag_aux_rows_kernel(
    CommV5DevMem mem,
    const __nv_bfloat16* __restrict__ mla_layer_base,
    uint64_t kv_page_stride_elems,
    uint32_t max_local_pages,
    const uint64_t* __restrict__ unique_keys,
    const uint32_t* __restrict__ owner_offs,
    const uint32_t* __restrict__ owner_cnts,
    const uint32_t* __restrict__ uu_meta,
    uint32_t c0,
    uint32_t slice_cap,
    __nv_bfloat16* __restrict__ out_unique_kv,
    const uint32_t* __restrict__ out_rows,
    uint32_t slot,
    uint32_t use_credit_fast)
{
    uint32_t max_own = uu_meta[1];
    if (c0 >= max_own) return;
    uint32_t round_keys = max_own - c0;
    if (round_keys > slice_cap) round_keys = slice_cap;
    const uint32_t tid   = threadIdx.x;
    const uint32_t bytes = round_keys * 1152u;
    if (bytes == 0u || bytes > COMM_V5_DECODE_SLOT_BYTES) {
        if (blockIdx.x == 0u && tid == 0u) kimi_comm_v5::set_gpu_err(mem, COMM_V5_ERR_GPU_OVERFLOW);
        return;
    }

    const uint64_t tag      = (0xE500ull << 48u) | (17ull << 32u) | uint64_t(bytes);
    uint64_t wait_seq       = 0ull;
    __shared__ uint64_t sm_idx;
    __shared__ uint64_t sm_seq;
    __shared__ uint32_t sm_ok;

    if (blockIdx.x == 0u) {
        if (!shkv_comm::shkv_begin_slot(mem, slot, tid, sm_idx, sm_seq, sm_ok, use_credit_fast != 0u)) return;
        if (tid == 0u && gridDim.x > 1u) {
            *shkv_comm::shkv_ptr_mask(mem, slot)  = 0ull;
            *shkv_comm::shkv_ptr_grid(mem, slot)  = gridDim.x;
            *shkv_comm::shkv_ptr_bytes(mem, slot) = bytes;
            *shkv_comm::shkv_ptr_seq(mem, slot)   = sm_seq;
            kimi_comm_v5::st_rel_gpu_u32(shkv_comm::shkv_ptr_valid(mem, slot), shkv_comm::SHKV_SLOT_STAGING);
        }
        __syncthreads();
        wait_seq = sm_seq;
    } else {
        if (!shkv_comm::shkv_follower_wait_seq(mem, slot, bytes, wait_seq)) return;
    }

    uint8_t* send_dst      = kimi_comm_v5::decode_send_ptr(mem, slot, wait_seq);
    const uint32_t my_tot  = owner_cnts[mem.rank];
    const uint32_t my_off0 = owner_offs[mem.rank] + c0;
    const uint32_t my_cnt  = (my_tot > c0) ? min(round_keys, my_tot - c0) : 0u;
    // A key whose page lies outside this rank's slab (a corrupt page table) still counts as a row of this round:
    // record an overflow, which fails the step, instead of silently sending what the bank held before. The
    // collective itself completes so that peers do not wait on this rank.
    bool bad_page = false;
    for (uint32_t j = blockIdx.x; j < my_cnt; j += gridDim.x) {
        uint64_t key64   = unique_keys[my_off0 + j];
        uint32_t gp      = uint32_t((key64 >> 8u) & 0xFFFFFFFFull);
        uint32_t off     = uint32_t(key64 & 255u);
        uint32_t local_p = sched_page_local_index(gp, mem.ranks);
        if (local_p >= max_local_pages) {
            bad_page = true;
        } else if (tid < 72u) {
            const uint4* src = reinterpret_cast<const uint4*>(
                mla_layer_base + uint64_t(local_p) * kv_page_stride_elems + uint64_t(off) * 576ull);
            uint4* dst = reinterpret_cast<uint4*>(send_dst + uint64_t(j) * 1152ull);
            dst[tid]   = src[tid];
        }
    }

    if (bad_page && tid == 0u) kimi_comm_v5::set_gpu_err(mem, COMM_V5_ERR_GPU_OVERFLOW);
    const uint32_t gslot = kimi_comm_v5::decode_gslot(slot, wait_seq);
    if (!shkv_comm::shkv_stage_barrier(mem, gslot, tid)) return;

    const uint32_t ar_rails = kimi_comm_v5::active_rails_for(mem, bytes);
    if (blockIdx.x == 0u) {
        if (tid == 0u) {
            CommV5WorkItem* wi = &mem.ctl->ring[sm_idx % COMM_V5_RING_CAP];
            if (use_credit_fast != 0u && mem.credit_fast != 0u) {
                wi->epoch      = mem.epoch;
                wi->seq        = wait_seq;
                wi->layout_tag = tag;
                wi->op         = COMM_V5_OP_ALLREDUCE;
                wi->slot       = slot;
                wi->bytes      = bytes;
                wi->flags      = COMM_V5_WFLAG_DEC_PARITY_SEND;
                wi->aux0       = bytes;
                wi->aux1       = 2u;
                *kimi_comm_v5::ptr_slot_last_seq(mem, gslot) = wait_seq;
                *kimi_comm_v5::ptr_slot_has_sent(mem, gslot) = kimi_comm_v5::slot_sent_flag_for_rails(ar_rails);
                if (gridDim.x == 1u) {
                    *shkv_comm::shkv_ptr_mask(mem, slot)  = 0ull;
                    *shkv_comm::shkv_ptr_grid(mem, slot)  = gridDim.x;
                    *shkv_comm::shkv_ptr_bytes(mem, slot) = bytes;
                    *shkv_comm::shkv_ptr_seq(mem, slot)   = wait_seq;
                }
                kimi_comm_v5::fence_sys();
                kimi_comm_v5::st_rel_sys_u64(&wi->tag, sm_idx);
                kimi_comm_v5::st_rel_gpu_u32(shkv_comm::shkv_ptr_valid(mem, slot), shkv_comm::SHKV_SLOT_WAITING);
            } else {
                kimi_comm_v5::fence_sys();
                wi->epoch      = mem.epoch;
                wi->seq        = wait_seq;
                wi->layout_tag = tag;
                wi->op         = COMM_V5_OP_ALLREDUCE;
                wi->slot       = slot;
                wi->bytes      = bytes;
                wi->flags      = COMM_V5_WFLAG_DEC_PARITY_SEND;
                wi->aux0       = bytes;
                wi->aux1       = 2u;
                *kimi_comm_v5::ptr_slot_last_seq(mem, gslot) = wait_seq;
                *kimi_comm_v5::ptr_slot_has_sent(mem, gslot) = 1u;
                mem.ctl->decode_last_send_seq[slot]          = wait_seq;
                mem.ctl->decode_has_sent[slot]               = 1u;
                if (gridDim.x == 1u) {
                    *shkv_comm::shkv_ptr_mask(mem, slot)  = 0ull;
                    *shkv_comm::shkv_ptr_grid(mem, slot)  = gridDim.x;
                    *shkv_comm::shkv_ptr_bytes(mem, slot) = bytes;
                    *shkv_comm::shkv_ptr_seq(mem, slot)   = wait_seq;
                }
                kimi_comm_v5::st_rel_gpu_u32(shkv_comm::shkv_ptr_valid(mem, slot), shkv_comm::SHKV_SLOT_WAITING);
                kimi_comm_v5::st_rel_sys_u64(&wi->tag, sm_idx);
            }
        }
        __syncthreads();
    }

    if (!kimi_comm_v5::multi_cta_wait_peers(mem, gslot, wait_seq, tag, ar_rails, nullptr, 0u)) return;

    const uint32_t parity = static_cast<uint32_t>(wait_seq & 1ull);
    for (uint32_t rk = 0u; rk < mem.ranks; rk++) {
        uint32_t rk_tot  = owner_cnts[rk];
        uint32_t rk_take = (rk_tot > c0) ? min(round_keys, rk_tot - c0) : 0u;
        uint32_t dst_off = owner_offs[rk] + c0;
        const uint8_t* src_rk = (rk == mem.rank) ? send_dst : shkv_comm::shkv_recv_ptr(mem, slot, parity, rk);
        for (uint32_t j = blockIdx.x; j < rk_take; j += gridDim.x) {
            if (tid < 72u) {
                const uint32_t dst_row = out_rows[dst_off + j];
                reinterpret_cast<uint4*>(out_unique_kv + uint64_t(dst_row) * 576ull)[tid] =
                    reinterpret_cast<const uint4*>(src_rk + uint64_t(j) * 1152ull)[tid];
            }
        }
    }
    shkv_comm::shkv_end_slot_multi(mem, slot, wait_seq, tid);
}

#endif

#if KIMI_LONGCTX_CTRL_SLIM
// The C=1 gather always uses the ordinary (non-warp-credit) AUX claim. Keep the same work item,
// tag and parity banks as an ordinary round. Only the single CTA that owns the tail uses this path.
__device__ __forceinline__ void publish_kv_tail(const CommV5DevMem& mem, uint64_t idx, uint64_t seq,
                                                uint32_t bytes, uint64_t tag) {
    using namespace kimi_comm_v5;
    constexpr uint32_t slot = COMM_V5_SLOT_AUX;
    const uint32_t gslot = decode_gslot(slot, seq);
    fence_sys();
    CommV5WorkItem& wi = mem.ctl->ring[idx % COMM_V5_RING_CAP];
    wi.epoch = mem.epoch;
    wi.seq = seq;
    wi.layout_tag = tag;
    wi.op = COMM_V5_OP_ALLREDUCE;
    wi.slot = slot;
    wi.bytes = bytes;
    wi.aux0 = bytes;
    wi.flags = COMM_V5_WFLAG_DEC_PARITY_SEND;
    wi.aux1 = 2u;
    *ptr_slot_last_seq(mem, gslot) = seq;
    *ptr_slot_has_sent(mem, gslot) = 1u;
    mem.ctl->decode_last_send_seq[slot] = seq;
    mem.ctl->decode_has_sent[slot] = 1u;
    *shkv_comm::shkv_ptr_mask(mem, slot) = 0ull;
    *shkv_comm::shkv_ptr_grid(mem, slot) = 1u;
    *shkv_comm::shkv_ptr_bytes(mem, slot) = bytes;
    *shkv_comm::shkv_ptr_seq(mem, slot) = seq;
    st_rel_gpu_u32(shkv_comm::shkv_ptr_valid(mem, slot), shkv_comm::SHKV_SLOT_WAITING);
    st_rel_sys_u64(&wi.tag, idx);
}

__global__ __launch_bounds__(256)
void compact_kv_tail_kernel(CommV5DevMem mem, longctx::KvGather a, uint32_t upper) {
    using namespace kimi_comm_v5;
    constexpr uint32_t slot = COMM_V5_SLOT_AUX;
    constexpr uint32_t vectors = 72u;  // 576 BF16
    static_assert(longctx::round_rows * vectors * sizeof(uint4) <= COMM_V5_DECODE_SLOT_BYTES);
    const uint32_t max_owner = a.meta[1];
    const uint32_t end = min(max_owner, upper);
    const uint32_t tid = threadIdx.x;
    __shared__ uint64_t idx, seq;
    __shared__ uint32_t ok;
    for (uint32_t c0 = longctx::tail_start; c0 < end; c0 += longctx::round_rows) {
        const uint32_t rows = min(max_owner - c0, longctx::round_rows);
        const uint32_t bytes = rows * vectors * sizeof(uint4);
        const uint64_t tag = (0xE500ull << 48u) | (17ull << 32u) | bytes;
        if (!shkv_comm::shkv_begin_slot(mem, slot, tid, idx, seq, ok)) return;
        uint4* send = reinterpret_cast<uint4*>(decode_send_ptr(mem, slot, seq));
        const uint32_t mine = min(rows, a.counts[mem.rank] - min(c0, a.counts[mem.rank]));
        for (uint32_t i = tid; i < mine * vectors; i += blockDim.x) {
            const uint64_t key = a.keys[a.offs[mem.rank] + c0 + i / vectors];
            const uint32_t page = sched_page_local_index(uint32_t(key >> 8u), mem.ranks);
            if (page >= a.pages) {
                if (i % vectors == 0u) set_gpu_err(mem, COMM_V5_ERR_GPU_OVERFLOW);
                continue;
            }
            const auto* src = a.slab + uint64_t(page) * a.page_stride + (key & 255ull) * 576u;
            send[i] = reinterpret_cast<const uint4*>(src)[i % vectors];
        }
        __syncthreads();
        if (tid == 0u) publish_kv_tail(mem, idx, seq, bytes, tag);
        __syncthreads();
        if (!multi_cta_wait_peers(mem, decode_gslot(slot, seq), seq, tag,
                                  active_rails_for(mem, bytes), nullptr, 0u)) return;
        for (uint32_t rk = 0; rk < mem.ranks; ++rk) {
            const uint32_t take = min(rows, a.counts[rk] - min(c0, a.counts[rk]));
            const uint4* src = rk == mem.rank ? send : reinterpret_cast<const uint4*>(
                shkv_comm::shkv_recv_ptr(mem, slot, seq & 1u, rk));
            for (uint32_t i = tid; i < take * vectors; i += blockDim.x) {
                const uint32_t u = a.offs[rk] + c0 + i / vectors;
                const uint32_t dst = a.out_rows ? a.out_rows[u] : u;
                reinterpret_cast<uint4*>(a.out)[uint64_t(dst) * vectors + i % vectors] = src[i];
            }
        }
        // All readers have finished before the IDLE release. No follower can enter a stale generation.
        shkv_comm::shkv_end_slot_multi(mem, slot, seq, tid);
        __syncthreads();
    }
}
#endif

// Compact Owner-Packed KV ALLGATHER_BULK (<= 3,640 keys/rank/chunk, ZERO padding under skew!)
// Matches comm_proxy_v5.cpp:935, 1060-1091 (`pf_phase = 1`, `gslot = DECODE_GSLOTS + pslot*2 + 1`).
__global__ __launch_bounds__(256, 2)
void comm_v5_compact_kv_bulk_send_kernel(
    CommV5DevMem mem,
    const __nv_bfloat16* __restrict__ mla_layer_base,
    uint64_t kv_page_stride_elems,
    uint32_t max_local_pages,
    const uint64_t* __restrict__ unique_keys,
    const uint32_t* __restrict__ owner_offs,
    const uint32_t* __restrict__ owner_cnts,
    const uint32_t* __restrict__ uu_meta,
    uint32_t c0,
    uint32_t slice_cap,
    uint32_t pslot)
{
    uint32_t max_own = uu_meta[1];
    if (c0 >= max_own) return;
    if (mem.loopback_mode != 0u || pslot >= COMM_V5_PREFILL_SLOTS ||
        uint64_t(slice_cap) * 1152ull > uint64_t(mem.prefill_peer_bytes)) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) kimi_comm_v5::set_gpu_err(mem, COMM_V5_ERR_GPU_OVERFLOW);
        return;
    }

    uint64_t target_gen = 0ull;
    if (!shkv_comm::shkv_pf_claim_and_gate_send(mem, pslot, target_gen)) return;

    const uint32_t tid     = threadIdx.x;
    const uint32_t my_tot  = owner_cnts[mem.rank];
    const uint32_t my_off0 = owner_offs[mem.rank] + c0;
    const uint32_t my_cnt  = (my_tot > c0) ? min(slice_cap, my_tot - c0) : 0u;
    // As in the AUX gather: an out-of-slab page still publishes its row, so record an overflow (fails the step).
    bool bad_page = false;
    uint8_t* my_buf = mem.prefill_send +
        (uint64_t(pslot) * COMM_V5_MAX_RANKS + mem.rank) * mem.prefill_peer_bytes;

    for (uint32_t j = blockIdx.x; j < my_cnt; j += gridDim.x) {
        uint64_t key64   = unique_keys[my_off0 + j];
        uint32_t gp      = uint32_t((key64 >> 8u) & 0xFFFFFFFFull);
        uint32_t off     = uint32_t(key64 & 255u);
        uint32_t local_p = sched_page_local_index(gp, mem.ranks);
        if (local_p >= max_local_pages) {
            bad_page = true;
        } else if (tid < 72u) {
            const uint4* src = reinterpret_cast<const uint4*>(
                mla_layer_base + uint64_t(local_p) * kv_page_stride_elems + uint64_t(off) * 576ull);
            uint4* dst = reinterpret_cast<uint4*>(my_buf + uint64_t(j) * 1152ull);
            dst[tid]   = src[tid];
        }
    }
    if (bad_page && tid == 0u) kimi_comm_v5::set_gpu_err(mem, COMM_V5_ERR_GPU_OVERFLOW);
    __syncthreads();

    const uint32_t chunk_tag = ((c0 / slice_cap) & 0xFFFFu) + 1u;
    const uint32_t my_bytes  = my_cnt * 1152u;
    const uint64_t tag       = shkv_comm::shkv_pf_layout_tag(COMM_V5_OP_ALLGATHER_BULK, chunk_tag, slice_cap, 2u);
    const uint32_t gslot_ga  = COMM_V5_DECODE_GSLOTS + pslot * 2u + 1u;
    shkv_comm::shkv_pf_publish_last_cta(
        mem, pslot, gslot_ga, chunk_tag, slice_cap, 2u, my_bytes, tag, target_gen);
}

__global__ __launch_bounds__(256, 2)
void comm_v5_compact_kv_bulk_wait_kernel(
    CommV5DevMem mem,
    const uint32_t* __restrict__ owner_offs,
    const uint32_t* __restrict__ owner_cnts,
    const uint32_t* __restrict__ uu_meta,
    uint32_t c0,
    uint32_t slice_cap,
    uint32_t pslot,
    __nv_bfloat16* __restrict__ out_unique_kv)
{
    uint32_t max_own = uu_meta[1];
    if (c0 >= max_own) return;
    if (mem.loopback_mode != 0u || pslot >= COMM_V5_PREFILL_SLOTS) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) kimi_comm_v5::set_gpu_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }

    const uint32_t chunk_tag = ((c0 / slice_cap) & 0xFFFFu) + 1u;
    if (!shkv_comm::shkv_pf_claim_phase(
            mem, pslot, shkv_comm::SHKV_PF_GATHER_SENT, shkv_comm::SHKV_PF_GA_CLAIM,
            chunk_tag, slice_cap, 2u)) {
        return;
    }

    const uint32_t gslot_ga   = COMM_V5_DECODE_GSLOTS + pslot * 2u + 1u;
    const uint64_t gather_seq = mem.ctl->prefill_pending_seq[pslot];
    const uint64_t ga_tag     = shkv_comm::shkv_pf_layout_tag(COMM_V5_OP_ALLGATHER_BULK, chunk_tag, slice_cap, 2u);

    if (!kimi_comm_v5::multi_cta_wait_peers(mem, gslot_ga, gather_seq, ga_tag, mem.active_rails, nullptr, 0u)) {
        return;
    }

    const uint32_t tid    = threadIdx.x;
    const uint8_t* self_p = mem.prefill_send +
        (uint64_t(pslot) * COMM_V5_MAX_RANKS + mem.rank) * mem.prefill_peer_bytes;
    for (uint32_t rk = 0u; rk < mem.ranks; rk++) {
        uint32_t rk_tot  = owner_cnts[rk];
        uint32_t rk_take = (rk_tot > c0) ? min(slice_cap, rk_tot - c0) : 0u;
        uint32_t dst_off = owner_offs[rk] + c0;
        const uint8_t* src_rk = (rk == mem.rank)
            ? self_p
            : (mem.prefill_recv + (uint64_t(pslot * 2u + 1u) * COMM_V5_MAX_RANKS + rk) * mem.prefill_peer_bytes);
        for (uint32_t j = blockIdx.x; j < rk_take; j += gridDim.x) {
            if (tid < 72u) {
                reinterpret_cast<uint4*>(out_unique_kv + uint64_t(dst_off + j) * 576ull)[tid] =
                    reinterpret_cast<const uint4*>(src_rk + uint64_t(j) * 1152ull)[tid];
            }
        }
    }
    shkv_comm::shkv_pf_finish_idle(mem, pslot, gslot_ga, tid);
}



void launch_batched_dsa_kv_write(
    const __nv_bfloat16* d_dsa_rows, const uint32_t* src_rows,
    const uint32_t* dst_pages, const uint32_t* dst_offs,
    uint32_t num_writes, uint32_t mla_layer, uint32_t num_mla_layers,
    uint32_t rank, uint32_t world_size, uint32_t max_local_pages,
    __nv_bfloat16* d_dsa_slab, cudaStream_t st)
{
    batched_dsa_kv_write_kernel<<<num_writes, 128, 0, st>>>(
        d_dsa_rows, src_rows, dst_pages, dst_offs,
        num_writes, mla_layer, num_mla_layers, rank, world_size, max_local_pages, d_dsa_slab);
}

void launch_build_c1_sharded_page_tables(
    const uint32_t* sched_pt, uint32_t num_logical_pages,
    uint32_t world_size, uint32_t rank,
    uint32_t* out_lpt, uint32_t* out_owned,
    uint32_t* out_gpages, uint32_t* out_num_owned, cudaStream_t st)
{
    build_c1_sharded_page_tables_kernel<<<1, 256, 0, st>>>(
        sched_pt, num_logical_pages, world_size, rank, out_lpt, out_owned, out_gpages, out_num_owned);
}

void launch_c1_copy_dspark_taps(
    const __nv_bfloat16* dspark_taps, __nv_bfloat16* dspark_acc_taps,
    const uint32_t* accepted_path, uint32_t count, cudaStream_t st)
{
    c1_copy_dspark_taps_kernel<<<dim3(count, 5u), 256, 0, st>>>(
        dspark_taps, dspark_acc_taps, accepted_path, count);
}

void launch_c1_copy_dspark_ctx_bf16(
    const __nv_bfloat16* src_all, __nv_bfloat16* dst_acc,
    const uint32_t* accepted_path, uint32_t count, cudaStream_t st)
{
    c1_copy_dspark_ctx_bf16_kernel<<<count, 256, 0, st>>>(
        src_all, dst_acc, accepted_path, count);
}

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
    , uint32_t mirror_cap
#endif
    )
{
    c1_commit_staged_kv_to_sched_kernel<<<dim3(count, num_mla_layers), 256, 0, st>>>(
        stage_mla_ptrs, stage_dsa_ptrs, accepted_path, seq_page_table,
        start_pos, count, num_mla_layers, world_size, rank, max_local_pages,
#if KIMI_MLA_LOCAL_MIRROR
        mirror, mirror_cap,
#endif
        mla_slab, dsa_slab);
}

#if KIMI_MLA_LOCAL_MIRROR
void BatchExecArena::compute_mirror_layout(uint64_t uniq_rows, uint64_t rkv_rows, bool has_storage,
                                           uint64_t& extra_rows, uint64_t& row_off, size_t& tail_bytes) const {
    extra_rows = rkv_rows;
    row_off    = uniq_rows;
    tail_bytes = 0u;
    if (has_storage || !mirror_wanted) return;
#if KIMI_MLA_MIRROR_COMPACT
    const uint64_t m_rows = uint64_t(num_mla) * mla_mirror::base_capacity;
#if KIMI_REMOTE_KV_CACHE && KIMI_REMOTE_KV_CACHE_CHECK
    extra_rows = rkv_rows + m_rows;
    row_off    = uniq_rows + rkv_rows;
#else
    extra_rows = std::max(rkv_rows, m_rows);
    row_off    = uniq_rows;
#endif
    tail_bytes = KIMI_MLA_LOCAL_MIRROR_CHECK ? 256u : 0u;
#else
    tail_bytes = mla_mirror::bytes(num_mla);
#endif
}

bool BatchExecArena::bind_mirror_storage(void* raw_tail, uint64_t mirror_row_off, bool has_storage, cudaStream_t stream) {
    if (has_storage || !mirror_wanted) return true;
#if KIMI_MLA_MIRROR_COMPACT
    mirror_lo       = gathered_kv + mirror_row_off * 576ull;
    mirror          = mirror_lo;
    mirror_hi       = nullptr;
    mirror_state.owned_by = UINT32_MAX;
    mirror_cap      = mla_mirror::base_capacity;
#if KIMI_MLA_LOCAL_MIRROR_CHECK
    mirror_counts = static_cast<unsigned long long*>(raw_tail);
    if (cudaMemsetAsync(mirror_counts, 0, 2 * sizeof(*mirror_counts), stream) != cudaSuccess) return false;
#else
    (void)raw_tail;
    (void)stream;
#endif
#else
    (void)mirror_row_off;
    mirror = static_cast<__nv_bfloat16*>(raw_tail);
#if KIMI_MLA_LOCAL_MIRROR_CHECK
    mirror_counts = reinterpret_cast<unsigned long long*>(mirror + num_mla * mla_mirror::layer_elems);
    if (cudaMemsetAsync(mirror_counts, 0, 2 * sizeof(*mirror_counts), stream) != cudaSuccess) return false;
#else
    (void)stream;
#endif
#endif
    return true;
}
#endif

static_assert(BatchExecArena::MAX_B <= KIMI_MOE_WIDE_ROWS, "wide MoE scratch must cover every batch row");

bool BatchExecArena::alloc(uint32_t ws_ranks, uint32_t n_mla, uint32_t max_seq_pages,
                           bool alloc_moe_sc_eager, void* storage, size_t capacity, cudaStream_t stream) {
    if (initialized) return true;
    if (alloc_moe_sc_eager && !ensure_moe_sc()) { free(); return false; }
    if (!ev_h2d_dma && cudaEventCreateWithFlags(&ev_h2d_dma, cudaEventDisableTiming) != cudaSuccess) {
        free();
        return false;
    }
    if (!h_staging && cudaHostAlloc(&h_staging, sizeof(BatchHostStaging), cudaHostAllocDefault) != cudaSuccess) {
        free();
        return false;
    }
    std::memset(h_staging, 0, sizeof(BatchHostStaging));

    world_size    = std::max<uint32_t>(ws_ranks, 1u);
    num_mla       = std::max<uint32_t>(n_mla, 1u);
    max_lpt_pages = std::max<uint32_t>(max_seq_pages, 64u);
#if KIMI_MLA_RANK_PARTIAL_LSE
    if (ws_ranks == KIMI_TP_RANKS) {
        try {
            tmp_pages_buf.resize(size_t(max_lpt_pages) + 2u);
        } catch (const std::bad_alloc&) {
            free();
            return false;
        }
    }
#endif
    pt_seqs       = SCHED_MAX_SEQS;

    const uint64_t M  = MAX_B;
    const uint64_t TM = CTX_V6_MAX_TREE_M;
    const uint64_t KK = KIMI_IDX_KEEP;
#if KIMI_REMOTE_KV_CACHE
    // The C=1 sharded pass's KV cache (remote_kv_cache.h): a pool after the unique rows of gathered_kv and a state
    // block, only in an arena of its own on a sharded mesh (rkv_wanted; never in borrowed prefill storage).
    const uint32_t rkv_layers = (storage == nullptr && rkv_wanted && world_size > 1u) ? num_mla : 0u;
    const uint64_t rkv_rows   = uint64_t(rkv_layers) * rkv::kPoolRows;
#else
    constexpr uint64_t rkv_rows = 0u;
#endif
#if KIMI_MLA_LOCAL_MIRROR
    uint64_t gathered_extra_rows = rkv_rows, mirror_row_off = TM * KK;
    size_t   mirror_bytes = 0u;
    compute_mirror_layout(TM * KK, rkv_rows, storage != nullptr, gathered_extra_rows, mirror_row_off, mirror_bytes);
#else
    const uint64_t gathered_extra_rows = rkv_rows;
#endif
    size_t total = 0;
    auto add = [&](size_t n) { total = (total + 255ull) & ~255ull; total += n; };
    for (int b = 0; b <= KIMI_MAX_BANK + 1; b++) add(M * KIMI_HIDDEN * 2ull);
    add(M * KIMI_HIDDEN * 2ull);
    add(M * KIMI_HIDDEN);
    add(M * (KIMI_HIDDEN / 32u));
    add(4ull * M * 2048ull * 2ull);
    add(M * 128ull * 2ull); add(M * 128ull); add(M * 4ull);
    add(M * 2048ull * 2ull); add(M * 16ull * 2ull);
    add(M * 2048ull * 4ull);  // kda_y_f32
    add(M * 2048ull * 2ull); add(M * 2048ull); add(M * 64ull);
    add(M * KIMI_HIDDEN * 2ull); add(M * KIMI_HIDDEN * 2ull);
    add(M * 1536ull * 2ull); add(M * 1536ull); add(M * 48ull);
    add(M * 3072ull * 2ull); add(M * 576ull * 2ull);
    add(M * 16ull * 512ull * 2ull); add(M * 16ull * 64ull * 2ull); add(M * 16ull * 512ull * 2ull);
    add(M * 576ull * 2ull); add(M * 128ull * 2ull); add(M * 128ull * 2ull);
    add(M * 4096ull * 2ull); add(M * 32ull * 2ull);
    add(uint64_t(num_mla) * M * 576ull * 2ull);
    add(uint64_t(num_mla) * M * 128ull * 2ull);
    add(M * 16ull * 512ull * 4ull); add(M * 16ull * 2ull * 4ull);
    add(KK * 576ull * 2ull);
    add((TM * KK + gathered_extra_rows) * 576ull * 2ull);
    add(KK * 4ull);
    add(M * KK * 4ull); add(M * KK * 4ull); add(M * KK * 4ull); add(M * 4ull);
    add(M * uint64_t(world_size) * KK * 4ull);
    add(M * uint64_t(world_size) * KK * 4ull);
    add(M * uint64_t(world_size) * KK * 4ull);
    add(M * uint64_t(world_size) * 4ull);
    add(M * KK * 4ull); add(M * KK * 4ull); add(M * KK * 4ull); add(M * 4ull);
    add(M * 2048ull * 4ull); add(M * 4ull * 4ull);
    add(M * 5632ull * 2ull); add(M * 5632ull * 2ull); add(M * 5632ull); add(M * 176ull);
    add(M * 608ull * 2ull); add(M * KIMI_ROUTED_HIDDEN * 2ull); add(M * 1216ull * 2ull);
    add(M * KIMI_TOP_K * sizeof(RouterCand)); add(M * KIMI_EXPERTS * 4ull);
    add(sizeof(BatchReadback)); add(M * KIMI_TOP_K * 4ull);
    add(M * KIMI_ROUTED_HIDDEN * 4ull); add(M * KIMI_HIDDEN * 4ull);
    add(M * KIMI_MOE_SHARED_COLS * 4ull); add(M * KIMI_MOE_SHARED_COLS * 4ull);
    add(M * KIMI_ROUTED_HIDDEN); add(M * (KIMI_ROUTED_HIDDEN / 32u));
    add(KIMI_MOE_WIDE_MAX_GROUPS * sizeof(ActiveExpertGroup)); add(16ull);
    add(KIMI_MOE_WIDE_MAX_GROUPS * 4ull * 512ull * 4ull);
    add(M * KIMI_TOP_K * KIMI_ROUTED_HIDDEN * 4ull);
    add(KIMI_SHARED_WIDE_PART_FLOATS * 4ull); add(KIMI_SHARED_WIDE_BTAB_WORDS * 4ull);
    add(M * MAX_LOCAL_VOCAB * 2ull);
    add(M * 4ull);
    add(uint64_t(max_lpt_pages) * 4ull);
    add(uint64_t(max_lpt_pages) * 4ull);
    add(uint64_t(max_lpt_pages) * 4ull);
    add(3ull * M * 4ull);
    add(4ull * M * 4ull);
    // UU & batch metadata
    add(TM * KK * 8ull); add(TM * KK * 8ull); add(TM * 4ull); add(TM * 4ull);
    add(TM * KK * 8ull); add(8ull * 4ull); add(8ull * 4ull); add(8ull * 4ull);
    add(uint64_t(pt_seqs) * sizeof(const uint32_t*));
    add(uint64_t(pt_seqs) * 4ull);
    add(M * 4ull); add(M * 4ull); add(M * 4ull);
    add(M * KK * 4ull); add(M * 4ull);
    add(uint64_t(pt_seqs) * sizeof(const uint32_t*));
    add(3ull * uint64_t(pt_seqs) * uint64_t(max_lpt_pages) * 4ull);
    add(uint64_t(num_mla) * uint64_t(pt_seqs) * sizeof(CtxV6BatchSeqMlaDesc));
    add(uint64_t(num_mla) * uint64_t(pt_seqs) * sizeof(CtxV6BatchDsaSeqDesc));
    add(uint64_t(num_mla) * uint64_t(pt_seqs) * sizeof(CtxV6BatchGatheredSeqDesc));
    add(M * 4ull);
    add(sizeof(BatchStepGpuMeta));
    add(sizeof(KimiStepState));
    add(uint64_t(pt_seqs) * 4ull);
    add(uint64_t(KIMI_MAX_BANK + 2) * sizeof(__nv_bfloat16*));
    add(uint64_t(KIMI_MAX_BANK + 2) * sizeof(__nv_bfloat16*));
    add(16ull);
    add(2ull * M * 4ull);
    add(3ull * SCHED_MAX_BATCH_ROWS * 4ull);
#if KIMI_REMOTE_KV_CACHE
    add(rkv::ArenaView::state_bytes(rkv_layers));
#endif
#if KIMI_MLA_LOCAL_MIRROR
    if (mirror_bytes) add(mirror_bytes);
#endif
    total += 4096ull;

    if (storage) {
        if (total > capacity) { free(); return false; }
        dev_ptr = storage;
        borrowed = true;
    } else if (cudaMalloc(&dev_ptr, total) != cudaSuccess) { free(); return false; }
    uint8_t* p = static_cast<uint8_t*>(dev_ptr);
    size_t off = 0;
    auto bump = [&](size_t n) -> void* {
        off = (off + 255ull) & ~255ull;
        void* r = p + off;
        off += n;
        return r;
    };
    for (int b = 0; b <= KIMI_MAX_BANK + 1; b++) bank[b] = static_cast<__nv_bfloat16*>(bump(M * KIMI_HIDDEN * 2ull));
    norm_bf16  = static_cast<__nv_bfloat16*>(bump(M * KIMI_HIDDEN * 2ull));
    norm_fp8   = static_cast<uint8_t*>(bump(M * KIMI_HIDDEN));
    norm_sc    = static_cast<uint8_t*>(bump(M * (KIMI_HIDDEN / 32u)));
    q_raw      = static_cast<__nv_bfloat16*>(bump(M * 2048ull * 2ull));
    k_raw      = static_cast<__nv_bfloat16*>(bump(M * 2048ull * 2ull));
    v_raw      = static_cast<__nv_bfloat16*>(bump(M * 2048ull * 2ull));
    g_raw      = static_cast<__nv_bfloat16*>(bump(M * 2048ull * 2ull));
    fa_out     = static_cast<__nv_bfloat16*>(bump(M * 128ull * 2ull));
    fa_fp8     = static_cast<uint8_t*>(bump(M * 128ull));
    fa_sc      = static_cast<uint8_t*>(bump(M * 4ull));
    fb_out     = static_cast<__nv_bfloat16*>(bump(M * 2048ull * 2ull));
    b_out      = static_cast<__nv_bfloat16*>(bump(M * 16ull * 2ull));
    kda_y_f32  = static_cast<float*>(bump(M * 2048ull * 4ull));
    attn_out   = static_cast<__nv_bfloat16*>(bump(M * 2048ull * 2ull));
    attn_fp8   = static_cast<uint8_t*>(bump(M * 2048ull));
    attn_sc    = static_cast<uint8_t*>(bump(M * 64ull));
    proj_out   = static_cast<__nv_bfloat16*>(bump(M * KIMI_HIDDEN * 2ull));
    ar_out     = static_cast<__nv_bfloat16*>(bump(M * KIMI_HIDDEN * 2ull));
    mla_qa     = static_cast<__nv_bfloat16*>(bump(M * 1536ull * 2ull));
    mla_qr_fp8 = static_cast<uint8_t*>(bump(M * 1536ull));
    mla_qr_sc  = static_cast<uint8_t*>(bump(M * 48ull));
    mla_qb     = static_cast<__nv_bfloat16*>(bump(M * 3072ull * 2ull));
    mla_kva    = static_cast<__nv_bfloat16*>(bump(M * 576ull * 2ull));
    mla_q_abs  = static_cast<__nv_bfloat16*>(bump(M * 16ull * 512ull * 2ull));
    mla_q_pe   = static_cast<__nv_bfloat16*>(bump(M * 16ull * 64ull * 2ull));
    mla_out    = static_cast<__nv_bfloat16*>(bump(M * 16ull * 512ull * 2ull));
    kv_normed  = static_cast<__nv_bfloat16*>(bump(M * 576ull * 2ull));
    dsa_k_raw  = static_cast<__nv_bfloat16*>(bump(M * 128ull * 2ull));
    dsa_normed = static_cast<__nv_bfloat16*>(bump(M * 128ull * 2ull));
    dsa_q      = static_cast<__nv_bfloat16*>(bump(M * 4096ull * 2ull));
    dsa_w      = static_cast<__nv_bfloat16*>(bump(M * 32ull * 2ull));
    stage_mla  = static_cast<__nv_bfloat16*>(bump(uint64_t(num_mla) * M * 576ull * 2ull));
    stage_dsa  = static_cast<__nv_bfloat16*>(bump(uint64_t(num_mla) * M * 128ull * 2ull));
    part_acc   = static_cast<float*>(bump(M * 16ull * 512ull * 4ull));
    part_ml    = static_cast<float*>(bump(M * 16ull * 2ull * 4ull));
    shared_kv      = static_cast<__nv_bfloat16*>(bump(KK * 576ull * 2ull));
    gathered_kv    = static_cast<__nv_bfloat16*>(bump((TM * KK + gathered_extra_rows) * 576ull * 2ull));
    id_slots       = static_cast<uint32_t*>(bump(KK * 4ull));
    dsa_loc_slots  = static_cast<uint32_t*>(bump(M * KK * 4ull));
    dsa_loc_pos    = static_cast<uint32_t*>(bump(M * KK * 4ull));
    dsa_loc_scores = static_cast<float*>(bump(M * KK * 4ull));
    dsa_loc_counts = static_cast<uint32_t*>(bump(M * 4ull));
    dsa_rk_slots   = static_cast<uint32_t*>(bump(M * uint64_t(world_size) * KK * 4ull));
    dsa_rk_pos     = static_cast<uint32_t*>(bump(M * uint64_t(world_size) * KK * 4ull));
    dsa_rk_scores  = static_cast<float*>(bump(M * uint64_t(world_size) * KK * 4ull));
    dsa_rk_counts  = static_cast<uint32_t*>(bump(M * uint64_t(world_size) * 4ull));
    dsa_glb_slots  = static_cast<uint32_t*>(bump(M * KK * 4ull));
    dsa_glb_pos    = static_cast<uint32_t*>(bump(M * KK * 4ull));
    dsa_glb_scores = static_cast<float*>(bump(M * KK * 4ull));
    dsa_glb_counts = static_cast<uint32_t*>(bump(M * 4ull));
    dsa_hist       = static_cast<uint32_t*>(bump(M * 2048ull * 4ull));
    dsa_meta       = static_cast<uint32_t*>(bump(M * 4ull * 4ull));
    dense_gate = static_cast<__nv_bfloat16*>(bump(M * 5632ull * 2ull));
    dense_up   = static_cast<__nv_bfloat16*>(bump(M * 5632ull * 2ull));
    dense_fp8  = static_cast<uint8_t*>(bump(M * 5632ull));
    dense_sc   = static_cast<uint8_t*>(bump(M * 176ull));
    down_loc   = static_cast<__nv_bfloat16*>(bump(M * 608ull * 2ull));
    down_lat   = static_cast<__nv_bfloat16*>(bump(M * KIMI_ROUTED_HIDDEN * 2ull));
    up_loc     = static_cast<__nv_bfloat16*>(bump(M * 1216ull * 2ull));
    r_cands    = static_cast<RouterCand*>(bump(M * KIMI_TOP_K * sizeof(RouterCand)));
    r_scr      = static_cast<float*>(bump(M * KIMI_EXPERTS * 4ull));
    readback   = static_cast<BatchReadback*>(bump(sizeof(BatchReadback)));
    topk_gates = static_cast<float*>(bump(M * KIMI_TOP_K * 4ull));
    moe_f32    = static_cast<float*>(bump(M * KIMI_ROUTED_HIDDEN * 4ull));
    shared_f32 = static_cast<float*>(bump(M * KIMI_HIDDEN * 4ull));
    ms_in_f32  = static_cast<float*>(bump(M * KIMI_MOE_SHARED_COLS * 4ull));
    ms_ar_f32  = static_cast<float*>(bump(M * KIMI_MOE_SHARED_COLS * 4ull));
    routed_fp8 = static_cast<uint8_t*>(bump(M * KIMI_ROUTED_HIDDEN));
    routed_sc  = static_cast<uint8_t*>(bump(M * (KIMI_ROUTED_HIDDEN / 32u)));
    wide_groups     = static_cast<ActiveExpertGroup*>(bump(KIMI_MOE_WIDE_MAX_GROUPS * sizeof(ActiveExpertGroup)));
    wide_num_groups = static_cast<uint32_t*>(bump(16ull));
    wide_btab       = static_cast<uint32_t*>(bump(KIMI_MOE_WIDE_MAX_GROUPS * 4ull * 512ull * 4ull));
    wide_partials   = static_cast<float*>(bump(M * KIMI_TOP_K * KIMI_ROUTED_HIDDEN * 4ull));
    wide_sh_part    = static_cast<float*>(bump(KIMI_SHARED_WIDE_PART_FLOATS * 4ull));
    wide_sh_btab    = static_cast<uint32_t*>(bump(KIMI_SHARED_WIDE_BTAB_WORDS * 4ull));
    wide_logits     = static_cast<__nv_bfloat16*>(bump(M * MAX_LOCAL_VOCAB * 2ull));
    d_toks     = static_cast<uint32_t*>(bump(M * 4ull));
    d_lpt      = static_cast<uint32_t*>(bump(uint64_t(max_lpt_pages) * 4ull));
    d_owned    = static_cast<uint32_t*>(bump(uint64_t(max_lpt_pages) * 4ull));
    d_gpages   = static_cast<uint32_t*>(bump(uint64_t(max_lpt_pages) * 4ull));
    d_dsa_sr   = static_cast<uint32_t*>(bump(M * 4ull));
    d_dsa_pg   = static_cast<uint32_t*>(bump(M * 4ull));
    d_dsa_off  = static_cast<uint32_t*>(bump(M * 4ull));
    d_kda_in   = static_cast<uint32_t*>(bump(M * 4ull));
    d_kda_out  = static_cast<uint32_t*>(bump(M * 4ull));
    d_kda_st   = static_cast<uint32_t*>(bump(M * 4ull));
    d_kda_cnt  = static_cast<uint32_t*>(bump(M * 4ull));
    uu_buf_A   = static_cast<uint64_t*>(bump(TM * KK * 8ull));
    uu_buf_B   = static_cast<uint64_t*>(bump(TM * KK * 8ull));
    uu_cnt_A   = static_cast<uint32_t*>(bump(TM * 4ull));
    uu_cnt_B   = static_cast<uint32_t*>(bump(TM * 4ull));
    uu_unique_keys = static_cast<uint64_t*>(bump(TM * KK * 8ull));
    uu_owner_offs  = static_cast<uint32_t*>(bump(8ull * 4ull));
    uu_owner_cnts  = static_cast<uint32_t*>(bump(8ull * 4ull));
    uu_meta        = static_cast<uint32_t*>(bump(8ull * 4ull));
    uu_seq_gpages_ptrs = static_cast<const uint32_t**>(bump(uint64_t(pt_seqs) * sizeof(const uint32_t*)));
    uu_seq_n_gp        = static_cast<uint32_t*>(bump(uint64_t(pt_seqs) * 4ull));
    uu_row_seq         = static_cast<uint32_t*>(bump(M * 4ull));
    uu_row_mode        = static_cast<uint32_t*>(bump(M * 4ull));
    uu_row_comm        = static_cast<uint32_t*>(bump(M * 4ull));
    uu_remap_slots     = static_cast<uint32_t*>(bump(M * KK * 4ull));
    uu_row_out_cnts    = static_cast<uint32_t*>(bump(M * 4ull));
    d_sched_pt_ptrs    = static_cast<const uint32_t**>(bump(uint64_t(pt_seqs) * sizeof(const uint32_t*)));
    d_batch_lpt        = static_cast<uint32_t*>(bump(uint64_t(pt_seqs) * uint64_t(max_lpt_pages) * 4ull));
    d_batch_owned      = static_cast<uint32_t*>(bump(uint64_t(pt_seqs) * uint64_t(max_lpt_pages) * 4ull));
    d_batch_gpages     = static_cast<uint32_t*>(bump(uint64_t(pt_seqs) * uint64_t(max_lpt_pages) * 4ull));
    d_batch_mla_descs  = static_cast<CtxV6BatchSeqMlaDesc*>(bump(uint64_t(num_mla) * uint64_t(pt_seqs) * sizeof(CtxV6BatchSeqMlaDesc)));
    d_batch_dsa_descs  = static_cast<CtxV6BatchDsaSeqDesc*>(bump(uint64_t(num_mla) * uint64_t(pt_seqs) * sizeof(CtxV6BatchDsaSeqDesc)));
    d_batch_gath_descs = static_cast<CtxV6BatchGatheredSeqDesc*>(bump(uint64_t(num_mla) * uint64_t(pt_seqs) * sizeof(CtxV6BatchGatheredSeqDesc)));
    d_row_seq_map      = static_cast<uint32_t*>(bump(M * 4ull));
    d_step_meta        = static_cast<BatchStepGpuMeta*>(bump(sizeof(BatchStepGpuMeta)));
    d_batch_state      = static_cast<KimiStepState*>(bump(sizeof(KimiStepState)));
    d_sample_rows      = static_cast<uint32_t*>(bump(uint64_t(pt_seqs) * 4ull));
    d_sample_src_banks = static_cast<__nv_bfloat16**>(bump(uint64_t(KIMI_MAX_BANK + 2) * sizeof(__nv_bfloat16*)));
    d_sample_dst_banks = static_cast<__nv_bfloat16**>(bump(uint64_t(KIMI_MAX_BANK + 2) * sizeof(__nv_bfloat16*)));
    d_c1_owned_cnt     = static_cast<uint32_t*>(bump(16ull));
    d_ancestor_mask    = static_cast<uint32_t*>(bump(M * 4ull));
    d_node_depths      = static_cast<uint32_t*>(bump(M * 4ull));
    d_tap_src_row      = static_cast<uint32_t*>(bump(SCHED_MAX_BATCH_ROWS * 4ull));
    d_tap_dst_slot     = static_cast<uint32_t*>(bump(SCHED_MAX_BATCH_ROWS * 4ull));
    d_tap_dst_pos      = static_cast<uint32_t*>(bump(SCHED_MAX_BATCH_ROWS * 4ull));
#if KIMI_REMOTE_KV_CACHE
    rkv.bind(rkv_layers ? bump(rkv::ArenaView::state_bytes(rkv_layers)) : nullptr, rkv_layers);
    // Every layer header starts at epoch 0, which no step uses: the cache starts empty.
    if (rkv.layers > 0u &&
        (cudaMemsetAsync(rkv.hdr, 0, rkv.layers * sizeof(rkv::LayerHdr), stream) != cudaSuccess ||
         (rkv.check != nullptr && cudaMemsetAsync(rkv.check, 0, sizeof(rkv::CheckCounters), stream) != cudaSuccess))) {
        free();
        return false;
    }
#endif
#if KIMI_MLA_LOCAL_MIRROR
    if (!bind_mirror_storage(mirror_bytes ? bump(mirror_bytes) : nullptr, mirror_row_off, storage != nullptr, stream)) {
        free();
        return false;
    }
#endif
    // Zero KDA split-V scratch, g_raw & shared_f32 once so padded bucket rows never read uninitialized floats.
    // Borrowed storage passes its working stream so the zeroing is ordered with every later use.
    if (cudaMemsetAsync(kda_y_f32,  0, M * 2048ull * 4ull, stream) != cudaSuccess ||
        cudaMemsetAsync(g_raw,      0, M * 2048ull * 2ull, stream) != cudaSuccess ||
        cudaMemsetAsync(shared_f32, 0, M * KIMI_HIDDEN * 4ull, stream) != cudaSuccess) {
        free();
        return false;
    }
#if KIMI_UNION_BITMAP
    // OOM can use the byte-identical sorted union locally. CUDA setup failures fail the readiness vote.
    if (!storage && uu_bm_local_pages && uu_bm.alloc(world_size, uu_bm_local_pages, uu_bm_repl_base,
            uint32_t(M), uint32_t(KK), uint32_t(TM * KK), stream) == ubm::AllocResult::error) {
        free();
        return false;
    }
#endif
    initialized = true;
    return true;
}

bool BatchExecArena::ensure_dsa_score_scratch(uint32_t need_keys, uint32_t need_rows,
                                              bool* out_realloced, cudaStream_t sync_stream) {
    if (out_realloced) *out_realloced = false;
    uint32_t rows = std::max<uint32_t>(need_rows, CTX_V6_MAX_TREE_M);
    if (rows > MAX_B) rows = MAX_B;
    if (need_keys <= dsa_scr_cap && rows <= dsa_scr_rows && dsa_scr_ptr != nullptr) return true;
    if (borrowed) return false;
    // Phase 2a G4: Ensure in-flight async kernels/KV-writes on sync_stream complete before cudaFree!
    if (dsa_scr_ptr != nullptr && sync_stream != nullptr) {
        if (cudaStreamSynchronize(sync_stream) != cudaSuccess) return false;
    }
    uint32_t cap = std::max<uint32_t>(4096u, std::max<uint32_t>(need_keys, dsa_scr_cap));
    cap = (cap + 1023u) & ~1023u;
    rows = std::max<uint32_t>(rows, dsa_scr_rows);
    if (dsa_scr_ptr) { cudaFree(dsa_scr_ptr); dsa_scr_ptr = nullptr; dsa_scr_cap = 0u; dsa_scr_rows = 0u; }
    size_t one = (uint64_t(rows) * uint64_t(cap) * 4ull + 255ull) & ~255ull;
    if (cudaMalloc(&dsa_scr_ptr, 3ull * one) != cudaSuccess) {
        dsa_scr_ptr = nullptr;
        return false;
    }
    uint8_t* p = static_cast<uint8_t*>(dsa_scr_ptr);
    dsa_scr_scores = reinterpret_cast<float*>(p);
    dsa_scr_pos    = reinterpret_cast<uint32_t*>(p + one);
    dsa_scr_slots  = reinterpret_cast<uint32_t*>(p + 2ull * one);
    dsa_scr_cap    = cap;
    dsa_scr_rows   = rows;
    if (out_realloced) *out_realloced = true;
    return true;
}

bool BatchExecArena::ensure_batch_dspark_taps() {
    if (dspark_taps_ptr != nullptr) return true;
    const size_t taps_bytes = (uint64_t(DSPARK_NUM_TAPS) * SCHED_MAX_BATCH_ROWS * KIMI_HIDDEN * 2ull + 255ull) & ~255ull;
    const size_t acc_bytes  = (uint64_t(DSPARK_MULTI_KV_SLOTS) * DSPARK_NUM_TAPS *
                               DSPARK_MULTI_MAX_TAPS_PER_SLOT * KIMI_HIDDEN * 2ull + 255ull) & ~255ull;
    if (cudaMalloc(&dspark_taps_ptr, taps_bytes + acc_bytes) != cudaSuccess) {
        dspark_taps_ptr = nullptr;
        return false;
    }
    uint8_t* p = static_cast<uint8_t*>(dspark_taps_ptr);
    dspark_taps     = reinterpret_cast<__nv_bfloat16*>(p);
    dspark_acc_taps = reinterpret_cast<__nv_bfloat16*>(p + taps_bytes);
    return true;
}

#if KIMI_LONGCTX_CTRL_SLIM_CHECK
cudaError_t BatchExecArena::reserve_ctrl_check(cudaStream_t stream) {
    cudaError_t rc = cudaMalloc(&ctrl_ref, ctrl_check_bytes);
    if (rc != cudaSuccess) return rc;
    ctrl_counts = reinterpret_cast<longctx::CheckCounts*>(reinterpret_cast<char*>(ctrl_ref) + ctrl_row_bytes);
    rc = cudaMemsetAsync(ctrl_counts, 0, sizeof(*ctrl_counts), stream);
    return rc == cudaSuccess ? cudaStreamSynchronize(stream) : rc;
}

void BatchExecArena::free_ctrl_check() {
    if (ctrl_ref) cudaFree(ctrl_ref);
    ctrl_ref = nullptr;
    ctrl_counts = nullptr;
    ctrl_passes = 0;
}
#endif

void BatchExecArena::free() {
    wait_h2d_dma();
    reset_synced_dsa_scr(this);
    if (dspark_taps_ptr) { cudaFree(dspark_taps_ptr); dspark_taps_ptr = nullptr; dspark_taps = nullptr; dspark_acc_taps = nullptr; }
    if (!borrowed) {
        if (dsa_scr_ptr) cudaFree(dsa_scr_ptr);
        if (dev_ptr) cudaFree(dev_ptr);
    }
    borrowed = false;
    dsa_scr_ptr = dev_ptr = nullptr;
    dsa_scr_cap = dsa_scr_rows = 0;
    if (h_staging) { cudaFreeHost(h_staging); h_staging = nullptr; }
    if (ev_h2d_dma) { cudaEventDestroy(ev_h2d_dma); ev_h2d_dma = nullptr; }
    moe_sc.free();
    moe_sc_ready = false;
#if KIMI_REMOTE_KV_CACHE
    rkv = rkv::ArenaView{};
#endif
#if KIMI_UNION_BITMAP
    uu_bm.release();
#endif
#if KIMI_LONGCTX_CTRL_SLIM_CHECK
    free_ctrl_check();
#endif
#if KIMI_MLA_LOCAL_MIRROR
#if KIMI_MLA_MIRROR_COMPACT
    if (mirror_hi && mirror_state.owned_by != UINT32_MAX) cudaFree(mirror_hi);
    mirror_lo       = nullptr;
    mirror_hi       = nullptr;
    mirror_cap      = mla_mirror::base_capacity;
#endif
    mirror = nullptr;
    mirror_state = {};
#if KIMI_MLA_LOCAL_MIRROR_CHECK
    mirror_counts = nullptr;
    mirror_passes = 0;
#endif
#endif
    initialized = false;
}

// ========================================================================
bool KimiEngine::ensure_batch_arena_ready(bool need_moe_sc) {
    const uint32_t enforced_pages = std::max<uint32_t>(
        max_seq_pages, (max_context_tokens + SCHED_PAGE_TOKENS - 1u) >> SCHED_PAGE_SHIFT);
#if KIMI_REMOTE_KV_CACHE
    // Same condition as the RAM plan's est_rkv (the scheduler's world size > 1).
    batch_arena.rkv_wanted = sharded_kv && rdma_enabled && comm_mem.loopback_mode == 0u;
#if KIMI_MLA_RANK_PARTIAL_LSE && !KIMI_REMOTE_KV_CACHE_CHECK
    if (cfg.world_size == KIMI_TP_RANKS) batch_arena.rkv_wanted = false;
#endif
#endif
#if KIMI_UNION_BITMAP
    if (sched && !batch_arena.initialized) {
        SchedPhysicalPlan plan{};
        sched_v7_get_physical_plan(sched, &plan);
        batch_arena.uu_bm_local_pages = plan.gpu_kv_pages_allocated;
        batch_arena.uu_bm_repl_base   = plan.local_phys_pages;
    }
#endif
#if KIMI_MLA_LOCAL_MIRROR
    batch_arena.mirror_wanted = mirror_reservation_bytes() != 0u;
#endif
    if (!batch_arena.alloc(cfg.world_size, uint32_t(ctx_pools.size()), enforced_pages,
                           need_moe_sc)) {
        return false;
    }
    if (need_moe_sc && !batch_arena.ensure_moe_sc()) return false;
    if (!batch_arena_ptrs_bound && sched) {
#if KIMI_LONE_DECODER_FAST_PATH
        // The boot arena vote covers host storage needed on a cold C=1 mirror or graph switch.
        try {
            batch_arena.tmp_pages_buf.resize(size_t(enforced_pages) + 2u);
            reserve_batch_graphs(*this);
        } catch (const std::bad_alloc&) {
            return false;
        }
#endif
        auto& hs = *batch_arena.h_staging;
        for (uint32_t s = 0u; s < SCHED_MAX_SEQS; s++) {
            hs.sched_pt_ptrs[s] = (s < sched_v7_max_seqs_bound())
                ? sched_v7_get_seq_page_table_dev(sched, s)
                : nullptr;
        }
        for (int b = 0; b <= KIMI_MAX_BANK + 1; b++) {
            hs.sample_src_banks[b] = batch_arena.bank[b];
            hs.sample_dst_banks[b] = attn_bank[b];
        }
        if (cudaMemcpy(batch_arena.d_sched_pt_ptrs, hs.sched_pt_ptrs,
                       SCHED_MAX_SEQS * sizeof(const uint32_t*), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(batch_arena.d_sample_src_banks, hs.sample_src_banks,
                       (KIMI_MAX_BANK + 2) * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(batch_arena.d_sample_dst_banks, hs.sample_dst_banks,
                       (KIMI_MAX_BANK + 2) * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice) != cudaSuccess) {
            return false;
        }
        batch_arena_ptrs_bound = true;
    }
    return true;
}

// Launches ceil(upper_keys_bound / 608) rounds of the owner-packed AUX gather of the keys `keys` (owner partition
// `offs` / `cnts`, meta[1] = busiest owner's rows; rounds past it exit at once). With `out_rows`, row i of the key list
// lands at out_kv row out_rows[i], otherwise at row i.
static void launch_compact_kv_rounds(
    const CommV5DevMem& mem, const __nv_bfloat16* mla_base, uint64_t page_stride, uint32_t max_local_pages,
    const uint64_t* keys, const uint32_t* offs, const uint32_t* cnts, const uint32_t* meta, const uint32_t* out_rows,
    uint32_t upper_keys_bound, uint32_t kv_world, uint32_t use_credit_fast, __nv_bfloat16* out_kv, cudaStream_t st)
{
    const uint32_t cap = std::min<uint32_t>(
        8u, (mem.max_wait_ctas > 0u) ? mem.max_wait_ctas : 8u);
    constexpr uint32_t AUX_CAP = 608u;  // 608 * 1152 = 700,416 B <= 704 KiB!
#if KIMI_LONGCTX_CTRL_SLIM
    static_assert(AUX_CAP == longctx::round_rows);
#endif
    const uint32_t per_rk_est = std::max<uint32_t>(1u, (upper_keys_bound + kv_world - 1u) / kv_world);
    const uint32_t grid = std::min<uint32_t>(cap, per_rk_est);
    for (uint32_t c0 = 0u; c0 < upper_keys_bound; c0 += AUX_CAP) {
#if KIMI_REMOTE_KV_CACHE || KIMI_MLA_LOCAL_MIRROR
        if (out_rows != nullptr) {
            comm_v5_compact_kv_ag_aux_rows_kernel<<<grid, 256, 0, st>>>(
                mem, mla_base, page_stride, max_local_pages,
                keys, offs, cnts, meta, c0, AUX_CAP, out_kv, out_rows, COMM_V5_SLOT_AUX, use_credit_fast);
            continue;
        }
#else
        (void)out_rows;
#endif
        comm_v5_compact_kv_ag_aux_kernel<<<grid, 256, 0, st>>>(
            mem, mla_base, page_stride, max_local_pages,
            keys, offs, cnts, meta, c0, AUX_CAP, out_kv, COMM_V5_SLOT_AUX, use_credit_fast);
    }
}

#if KIMI_LONGCTX_CTRL_SLIM
void longctx::gather_kv(const CommV5DevMem& mem, KvGather a, uint32_t upper, bool slim, cudaStream_t st) {
    const uint32_t ordinary = slim ? std::min(upper, tail_start) : upper;
    launch_compact_kv_rounds(mem, a.slab, a.page_stride, a.pages, a.keys, a.offs, a.counts, a.meta, a.out_rows,
                             ordinary, mem.ranks, 0u, a.out, st);
    if (ordinary < upper) compact_kv_tail_kernel<<<1, 256, 0, st>>>(mem, a, upper);
}
#endif

// Unique-Union of the rows' selections: sorted unique keys, owner partition, uu_meta and the per-row remap
// (uu_remap_slots[r0..r0+n_rows-1] index uu_unique_keys; uu_row_out_cnts[r0..r0+n_rows-1]).
void KimiEngine::launch_uu_union(
    uint32_t r0, uint32_t n_rows, uint32_t row_base,
    const uint32_t* d_in_slots, const uint32_t* d_in_counts,
    const uint32_t* d_seq_row_starts, cudaStream_t st,
    const uint32_t* d_ancestor_mask)
{
    auto& ba = batch_arena;
    const uint32_t kv_world = sharded_kv ? cfg.world_size : 1u;
#if KIMI_UNION_BITMAP
    if (ba.uu_bm.ready(kv_world)) {
        launch_uu_union_bitmap_rows(r0, n_rows, row_base, d_in_slots, d_in_counts, d_seq_row_starts, st,
                                    d_ancestor_mask);
        return;
    }
#endif
    uu_build_and_sort_rows_kernel<<<n_rows, 1024, 0, st>>>(
        ba.uu_seq_gpages_ptrs, ba.uu_seq_n_gp,
        ba.uu_row_seq + r0, ba.uu_row_mode + r0, ba.uu_row_comm + r0,
        d_in_slots, d_in_counts, KIMI_IDX_KEEP, kv_world,
        ba.uu_buf_A, ba.uu_cnt_A, d_seq_row_starts != nullptr);

    uint64_t* cur_buf = ba.uu_buf_A;
    uint32_t* cur_cnt = ba.uu_cnt_A;
    uint64_t* alt_buf = ba.uu_buf_B;
    uint32_t* alt_cnt = ba.uu_cnt_B;
    for (uint32_t stride = 1u; stride < n_rows; stride <<= 1u) {
        uint32_t n_pairs = (n_rows + 2u * stride - 1u) / (2u * stride);
        uint32_t max_out = std::min<uint32_t>(n_rows, 2u * stride) * KIMI_IDX_KEEP;
        uint32_t grid_k  = (max_out + 255u) / 256u;
        uu_merge_pairs_kernel<<<dim3(grid_k, n_pairs), 256, 0, st>>>(
            cur_buf, cur_cnt, alt_buf, alt_cnt, n_rows, stride);
        std::swap(cur_buf, alt_buf);
        std::swap(cur_cnt, alt_cnt);
    }

    uu_dedup_owner_partition_kernel<<<1, 256, 0, st>>>(
        cur_buf, cur_cnt, kv_world,
        ba.uu_unique_keys, ba.uu_owner_offs, ba.uu_owner_cnts, ba.uu_meta);

    uu_remap_rows_kernel<<<n_rows, 256, 0, st>>>(
        ba.uu_unique_keys, ba.uu_meta,
        ba.uu_seq_gpages_ptrs, ba.uu_seq_n_gp,
        ba.uu_row_seq + r0, ba.uu_row_mode + r0, ba.uu_row_comm + r0,
        d_seq_row_starts, d_in_slots, d_in_counts, KIMI_IDX_KEEP, kv_world,
        ba.uu_remap_slots + uint64_t(r0) * KIMI_IDX_KEEP,
        ba.uu_row_out_cnts + r0, row_base, d_ancestor_mask);
}

#if KIMI_UNION_BITMAP
// launch_uu_union with the bitmap (uu_union.cuh); the check build also builds the default form and compares.
void KimiEngine::launch_uu_union_bitmap_rows(
    uint32_t r0, uint32_t n_rows, uint32_t row_base,
    const uint32_t* d_in_slots, const uint32_t* d_in_counts,
    const uint32_t* d_seq_row_starts, cudaStream_t st,
    const uint32_t* d_ancestor_mask)
{
    auto& ba = batch_arena;
    UuUnionIo io{};
    io.seq_gpages     = ba.uu_seq_gpages_ptrs;
    io.seq_n_gp       = ba.uu_seq_n_gp;
    io.row_seq        = ba.uu_row_seq + r0;
    io.row_mode       = ba.uu_row_mode + r0;
    io.row_comm       = ba.uu_row_comm + r0;
    io.seq_row_starts = d_seq_row_starts;
    io.in_slots       = d_in_slots;
    io.in_counts      = d_in_counts;
    io.ancestor_mask  = d_ancestor_mask;
    io.n_rows         = n_rows;
    io.row_base       = row_base;
    io.world          = sharded_kv ? cfg.world_size : 1u;
    io.keys           = ba.uu_unique_keys;
    io.offs           = ba.uu_owner_offs;
    io.cnts           = ba.uu_owner_cnts;
    io.meta           = ba.uu_meta;
    io.remap          = ba.uu_remap_slots + uint64_t(r0) * KIMI_IDX_KEEP;
    io.row_cnts       = ba.uu_row_out_cnts + r0;
    launch_uu_union_bitmap(ba.uu_bm, io, st);
#if KIMI_UNION_BITMAP_CHECK
    launch_uu_union_check(ba.uu_bm, io, ba.uu_buf_A, ba.uu_cnt_A, ba.uu_buf_B, ba.uu_cnt_B, r0, st);
#endif
}
#endif

// Unique-Union + Owner-Packed Compact Selected-KV RDMA Collective (SLOT_AUX + ALLGATHER_BULK)
// Produces gathered_kv[0..U-1] + uu_remap_slots[r0..r0+n_rows-1] + uu_row_out_cnts[r0..r0+n_rows-1]!
void KimiEngine::launch_uu_and_compact_kv(
    const __nv_bfloat16* mla_base, uint64_t page_stride, uint32_t max_local_pages,
    uint32_t r0, uint32_t n_rows, uint32_t row_base,
    const uint32_t* d_in_slots, const uint32_t* d_in_counts,
    const uint32_t* d_seq_row_starts,
    uint32_t upper_keys_bound, bool in_graph,
    __nv_bfloat16* out_unique_kv, cudaStream_t st,
    const uint32_t* d_ancestor_mask)
{
    auto& ba = batch_arena;
    const uint32_t kv_world = sharded_kv ? cfg.world_size : 1u;
    launch_uu_union(r0, n_rows, row_base, d_in_slots, d_in_counts, d_seq_row_starts, st, d_ancestor_mask);
    launch_compact_kv_rounds(comm_mem, mla_base, page_stride, max_local_pages,
                             ba.uu_unique_keys, ba.uu_owner_offs, ba.uu_owner_cnts, ba.uu_meta, nullptr,
                             upper_keys_bound, kv_world, d_seq_row_starts != nullptr, out_unique_kv, st);
}

// `scratch`: the split-K scratch of the step (KIMI_REPL_HEAD_DEMOTE passes the batched latent scratch, which may be
// null; otherwise mla_scratch).
KimiFastStatus KimiEngine::attend_wide_gathered_mla(const __nv_bfloat16* pages, uint64_t stride,
    uint32_t local_pages, CtxV6BatchGatheredSeqDesc* descs, uint32_t seq, uint32_t seqs,
    uint32_t first_row, uint32_t rows, uint32_t committed, uint32_t peak_tokens, bool dsa, cudaStream_t st,
    CtxV6MlaScratch* scratch
#if KIMI_MLA_LOCAL_MIRROR
    , uint32_t copy_sid, uint32_t layer, uint32_t mirror_bound
#endif
    ) {
#if KIMI_MLA_LOCAL_MIRROR
    if (copy_sid != SCHED_INVALID_SEQ && mirror_active(copy_sid, committed))
        return attend_copy_mirror(layer, rows, pages, stride, local_pages, mirror_bound);
#endif
    auto& ba = batch_arena;
    for (uint32_t off = 0; off < rows; off += CTX_V6_MAX_TREE_M) {
        const uint32_t n = std::min<uint32_t>(CTX_V6_MAX_TREE_M, rows - off);
        const uint32_t r = first_row + off;
        const uint32_t bound = std::min(n * std::min<uint32_t>(KIMI_IDX_KEEP, committed), std::max(peak_tokens, 1u));
        launch_uu_and_compact_kv(pages, stride, local_pages, r, n, r,
            dsa ? ba.dsa_glb_slots + uint64_t(r) * KIMI_IDX_KEEP : nullptr, dsa ? ba.dsa_glb_counts + r : nullptr,
            ba.d_kda_st, bound, false, ba.gathered_kv, st);
        patch_batch_gath_subslice_kernel<<<1, 32, 0, st>>>(descs + seq,
            ba.uu_remap_slots + uint64_t(r) * KIMI_IDX_KEEP, ba.uu_row_out_cnts + r, n, rows);
        const auto rc =
#if defined(KIMI_TURBO_MLA_TC) && KIMI_TURBO_MLA_TC
            turbo_mla_tc()
                ? ctx_v6_mla_attend_gathered_batched_tc(descs, ba.d_row_seq_map + r, seqs, n, KIMI_IDX_KEEP,
                      scratch, ba.mla_q_abs + uint64_t(r) * KIMI_HEADS_TP6 * KIMI_KV_LATENT,
                      ba.mla_q_pe + uint64_t(r) * KIMI_HEADS_TP6 * KIMI_ROPE_DIM,
                      ba.mla_out + uint64_t(r) * KIMI_HEADS_TP6 * KIMI_KV_LATENT, st)
                :
#endif
            ctx_v6_mla_attend_gathered_batched_with_layout(CTX_V6_DESC_KEYS_ALIGNED16,
            descs, ba.d_row_seq_map + r, seqs, n, KIMI_IDX_KEEP,
            scratch, ba.mla_q_abs + uint64_t(r) * KIMI_HEADS_TP6 * KIMI_KV_LATENT,
            ba.mla_q_pe + uint64_t(r) * KIMI_HEADS_TP6 * KIMI_ROPE_DIM,
            ba.mla_out + uint64_t(r) * KIMI_HEADS_TP6 * KIMI_KV_LATENT, st);
        if (rc != KIMI_FAST_OK) return rc;
    }
    return KIMI_FAST_OK;
}

#if KIMI_REMOTE_KV_CACHE
static_assert(rkv::kUniqueRows == CTX_V6_MAX_TREE_M * KIMI_IDX_KEEP, "pool rows start after the unique rows");
static_assert(rkv::kStagedBit == CTX_V6_STAGED_BIT && (CTX_V6_INVALID_SLOT & CTX_V6_STAGED_BIT) != 0u,
              "remap entries the translation leaves alone");
static_assert(rkv::kRowElems == 576u && rkv::kRowBytes == 1152u, "MLA KV row");

// One layer's cache plan (remote_kv_cache.h): the same steps the host model runs, one CTA barrier after each.
__global__ __launch_bounds__(rkv::kThreads, 1)
void rkv_plan_kernel(rkv::PlanArgs a)
{
    using Plan = rkv::EnginePlan;
    __shared__ Plan::Shared sh;
    Plan::Thread th;
    const uint32_t tid = threadIdx.x;
#pragma unroll
    for (uint32_t s = 0u; s < Plan::kNumSteps; s++) {
        if (!Plan::step_used(s)) continue;
        Plan::step(s, tid, a, sh, th);
        __syncthreads();
    }
}

// Points every committed remap entry at its key's pool row (identity path: nothing to do). Order and staged entries
// are unchanged, so the attention kernel consumes the same keys in the same order.
__global__ __launch_bounds__(256, 4)
void rkv_translate_kernel(
    uint32_t* __restrict__ remap,
    const uint32_t* __restrict__ row_cnts,
    const uint32_t* __restrict__ miss_meta,
    const uint32_t* __restrict__ row_of_u)
{
    if (miss_meta[rkv::kMetaIdentity] != 0u) return;
    const uint32_t union_rows = miss_meta[rkv::kMetaUnion];
    const uint32_t r   = blockIdx.x;
    const uint32_t cnt = min(row_cnts[r], KIMI_IDX_KEEP);
    uint32_t* row = remap + uint64_t(r) * KIMI_IDX_KEEP;
    for (uint32_t k = threadIdx.x; k < cnt; k += blockDim.x) {
        row[k] = rkv::translate_slot(row[k], union_rows, row_of_u);
    }
}

#if KIMI_REMOTE_KV_CACHE_CHECK
// Check build. The reference is a second gather of the whole union with today's kernel into separate scratch
// (check_ref, never read by the attention), so a hit, a miss and the identity path are all compared against rows
// that the cache path did not write.
__device__ __forceinline__ bool rkv_rows_differ(const __nv_bfloat16* a, const void* b, uint32_t lane) {
    const uint4* x = reinterpret_cast<const uint4*>(a);
    const uint4* y = static_cast<const uint4*>(b);
    bool diff = false;
    for (uint32_t q = lane; q < 72u; q += 32u) {
        const uint4 p = x[q], o = y[q];
        diff = diff || p.x != o.x || p.y != o.y || p.z != o.z || p.w != o.w;
    }
    return __any_sync(0xFFFFFFFFu, diff);
}

// Every attention input entry: staged / invalid entries unchanged, committed entries read (at their translated row)
// the reference row of their union index.
__global__ __launch_bounds__(256, 4)
void rkv_check_entries_kernel(
    const __nv_bfloat16* __restrict__ kv,
    const unsigned char* __restrict__ ref,
    const uint32_t* __restrict__ remap_before,
    const uint32_t* __restrict__ remap_after,
    const uint32_t* __restrict__ row_cnts,
    const uint32_t* __restrict__ miss_meta,
    uint32_t pool_lo,
    rkv::CheckCounters* __restrict__ chk)
{
    const uint32_t union_rows = miss_meta[rkv::kMetaUnion];
    const bool identity = miss_meta[rkv::kMetaIdentity] != 0u;
    const uint32_t r = blockIdx.x, warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    const uint32_t cnt = min(row_cnts[r], KIMI_IDX_KEEP);
    unsigned long long n = 0ull, bad = 0ull;
    for (uint32_t k = blockIdx.y * 8u + warp; k < cnt; k += gridDim.y * 8u) {
        const uint32_t v = remap_before[uint64_t(r) * KIMI_IDX_KEEP + k];
        const uint32_t t = remap_after[uint64_t(r) * KIMI_IDX_KEEP + k];
        const uint32_t cls = rkv::check_entry(v, t, union_rows, identity, pool_lo);
        bool diff = (cls == rkv::kCheckEntryBad);
        if (cls == rkv::kCheckEntryCompare) {
            diff = rkv_rows_differ(kv + uint64_t(t) * 576ull, ref + uint64_t(v) * rkv::kRowBytes, lane);
        }
        n++;
        bad += diff ? 1ull : 0ull;
    }
    if (lane == 0u && n > 0ull) atomicAdd(&chk->entries, n);
    if (lane == 0u && bad > 0ull) atomicAdd(&chk->entry_mismatches, bad);
}

// Every union row: the row the attention reads for it equals its reference row. Also the per-plan totals.
__global__ __launch_bounds__(256, 4)
void rkv_check_rows_kernel(
    const __nv_bfloat16* __restrict__ kv,
    const unsigned char* __restrict__ ref,
    const uint32_t* __restrict__ miss_meta,
    const uint32_t* __restrict__ row_of_u,
    const uint64_t* __restrict__ u_keys,
    uint32_t layer,
    uint32_t pool_lo,
    rkv::CheckCounters* __restrict__ chk)
{
    const uint32_t union_rows = miss_meta[rkv::kMetaUnion];
    const bool identity = miss_meta[rkv::kMetaIdentity] != 0u;
    const uint32_t warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    for (uint32_t u = blockIdx.x * 8u + warp; u < union_rows; u += gridDim.x * 8u) {
        const uint32_t row = rkv::check_union_row(u, identity, row_of_u);
        bool diff = !identity && (row < pool_lo || row >= pool_lo + rkv::kPoolRows);
        if (!diff) diff = rkv_rows_differ(kv + uint64_t(row) * 576ull, ref + uint64_t(u) * rkv::kRowBytes, lane);
        if (diff && lane == 0u && atomicAdd(&chk->row_mismatches, 1ull) == 0ull) {
            chk->first_key   = u_keys[u];
            chk->first_layer = layer;
            chk->first_row   = row;
        }
    }
    if (blockIdx.x == 0u && threadIdx.x == 0u) {
        const uint32_t gathered = miss_meta[rkv::kMetaRows];
        atomicAdd(&chk->rows, (unsigned long long)union_rows);
        atomicAdd(&chk->gathered_rows, (unsigned long long)gathered);
        atomicAdd(&chk->hit_rows, (unsigned long long)(identity ? 0u : union_rows - gathered));
        atomicAdd(&chk->layer_plans, 1ull);
        if (identity) atomicAdd(&chk->identity, 1ull);
    }
}

#if KIMI_REMOTE_KV_CACHE_CHECK == 2
// Positive control: every kCheckCorruptEvery layer plans, flip one bit of the row the attention reads for union row 0
// (a pool row on the cache path, row 0 on the identity path). Same row and plan count on every rank, so the ranks stay
// in lockstep; the check kernels that follow must report it.
__global__ void rkv_corrupt_kernel(
    __nv_bfloat16* __restrict__ kv,
    const uint32_t* __restrict__ miss_meta,
    const uint32_t* __restrict__ row_of_u,
    rkv::CheckCounters* __restrict__ chk)
{
    if (threadIdx.x != 0u || miss_meta[rkv::kMetaUnion] == 0u) return;
    if ((chk->layer_plans % rkv::kCheckCorruptEvery) != 0ull) return;
    const uint32_t row = rkv::check_union_row(0u, miss_meta[rkv::kMetaIdentity] != 0u, row_of_u);
    reinterpret_cast<uint32_t*>(kv + uint64_t(row) * 576ull)[0] ^= 1u;
    chk->injected++;
}
#endif

// Check build: reference gather, pre-translation remap copy (before the translation), then the comparisons (after
// it, and after the positive-control corruption, before the attention).
static cudaError_t rkv_check_reference(KimiEngine& e, const __nv_bfloat16* mla_base, uint64_t page_stride,
                                       uint32_t max_local_pages, uint32_t n_rows, uint32_t upper_keys_bound,
                                       uint32_t kv_world, cudaStream_t st);
static cudaError_t rkv_check_compare(KimiEngine& e, uint32_t n_rows, uint32_t mla_idx, cudaStream_t st);
#endif

// C=1 sharded pass, one MLA layer: the union as today, the cache plan, the gather of the misses into their pool rows
// (same rounds, same collective slot), then the remap translation. The check build also gathers the full union into
// separate scratch the old way and compares every union row and attention input entry with it.
cudaError_t KimiEngine::launch_uu_delta_kv(
    const __nv_bfloat16* mla_base, uint64_t page_stride, uint32_t max_local_pages,
    uint32_t n_rows, const uint32_t* d_in_slots, const uint32_t* d_in_counts,
    uint32_t upper_keys_bound, uint32_t mla_idx, cudaStream_t st)
{
    auto& ba = batch_arena;
    const rkv::ArenaView& c = ba.rkv;
    const uint32_t kv_world = sharded_kv ? cfg.world_size : 1u;
    launch_uu_union(0u, n_rows, 0u, d_in_slots, d_in_counts, nullptr, st, nullptr);
    rkv_plan_kernel<<<1, rkv::kThreads, 0, st>>>(c.plan_args(
        mla_idx, ba.uu_unique_keys, ba.uu_meta, ba.uu_owner_offs, ba.uu_owner_cnts,
        reinterpret_cast<const uint32_t*>(reinterpret_cast<const char*>(ba.d_step_meta) +
                                          offsetof(BatchStepGpuMeta, c1_kv_epoch)),
        ba.gathered_kv, kv_world));
#if KIMI_LONGCTX_CTRL_SLIM
    longctx::KvGather misses{mla_base, page_stride, max_local_pages, c.miss_keys, c.miss_offs,
                             c.miss_cnts, c.miss_meta, c.miss_rows, ba.gathered_kv};
    longctx::gather_kv(comm_mem, misses, upper_keys_bound, longctx_mode & longctx::slim_bit, st);
#else
    launch_compact_kv_rounds(comm_mem, mla_base, page_stride, max_local_pages,
                             c.miss_keys, c.miss_offs, c.miss_cnts, c.miss_meta, c.miss_rows,
                             upper_keys_bound, kv_world, 0u, ba.gathered_kv, st);
#endif
#if KIMI_REMOTE_KV_CACHE_CHECK
    const cudaError_t ref_rc = rkv_check_reference(*this, mla_base, page_stride, max_local_pages, n_rows,
                                                   upper_keys_bound, kv_world, st);
    if (ref_rc != cudaSuccess) return ref_rc;
#endif
    rkv_translate_kernel<<<n_rows, 256, 0, st>>>(ba.uu_remap_slots, ba.uu_row_out_cnts, c.miss_meta, c.row_of_u);
#if KIMI_REMOTE_KV_CACHE_CHECK
    return rkv_check_compare(*this, n_rows, mla_idx, st);
#else
    return cudaSuccess;
#endif
}

#if KIMI_REMOTE_KV_CACHE_CHECK
static cudaError_t rkv_check_reference(KimiEngine& e, const __nv_bfloat16* mla_base, uint64_t page_stride,
                                       uint32_t max_local_pages, uint32_t n_rows, uint32_t upper_keys_bound,
                                       uint32_t kv_world, cudaStream_t st) {
    auto& ba = e.batch_arena;
    const rkv::ArenaView& c = ba.rkv;
    launch_compact_kv_rounds(e.comm_mem, mla_base, page_stride, max_local_pages,
                             ba.uu_unique_keys, ba.uu_owner_offs, ba.uu_owner_cnts, ba.uu_meta, nullptr,
                             upper_keys_bound, kv_world, 0u, static_cast<__nv_bfloat16*>(c.check_ref), st);
    const cudaError_t rc = cudaMemcpyAsync(c.check_remap, ba.uu_remap_slots, uint64_t(n_rows) * KIMI_IDX_KEEP * 4ull,
                                           cudaMemcpyDeviceToDevice, st);
    return (rc != cudaSuccess) ? rc : cudaPeekAtLastError();
}

static cudaError_t rkv_check_compare(KimiEngine& e, uint32_t n_rows, uint32_t mla_idx, cudaStream_t st) {
    auto& ba = e.batch_arena;
    const rkv::ArenaView& c = ba.rkv;
    const uint32_t pool_lo = rkv::kUniqueRows + mla_idx * rkv::kPoolRows;
#if KIMI_REMOTE_KV_CACHE_CHECK == 2
    rkv_corrupt_kernel<<<1, 32, 0, st>>>(ba.gathered_kv, c.miss_meta, c.row_of_u, c.check);
#endif
    const auto* ref = static_cast<const unsigned char*>(c.check_ref);
    rkv_check_entries_kernel<<<dim3(n_rows, 16u), 256, 0, st>>>(
        ba.gathered_kv, ref, c.check_remap, ba.uu_remap_slots, ba.uu_row_out_cnts, c.miss_meta, pool_lo, c.check);
    rkv_check_rows_kernel<<<64, 256, 0, st>>>(
        ba.gathered_kv, ref, c.miss_meta, c.row_of_u, ba.uu_unique_keys, mla_idx, pool_lo, c.check);
    return cudaPeekAtLastError();
}
#endif
#endif

bool KimiEngine::sync_kda_slot_to_engine(uint32_t slot, cudaStream_t st) {
    touch_c1_work();
    if (!sched || slot == SCHED_INVALID_SLOT) return false;
    float* kda_slab = sched_v7_get_kda_state_slab(sched);
    __nv_bfloat16* conv_slab = sched_v7_get_kda_conv_slab(sched);
    if (!kda_slab || !conv_slab) return false;
    const size_t nk = kda_states.size();
    if (nk > 0u && d_eng_kda_ptrs && d_eng_conv_ptrs) {
        c1_copy_kda_slab_kernel<<<dim3(uint32_t(nk), SCHED_KDA_HEADS_TP6), 256, 0, st>>>(
            kda_slab, conv_slab, d_eng_kda_ptrs, d_eng_conv_ptrs, slot, uint32_t(nk), 1u);
        return cudaGetLastError() == cudaSuccess;
    }
    for (size_t i = 0; i < nk; i++) {
        const float* src_s = kda_slab + (uint64_t(slot) * nk + i) * SCHED_KDA_STATE_FLOATS;
        const __nv_bfloat16* src_c = conv_slab + (uint64_t(slot) * nk + i) * SCHED_KDA_CONV_ELEMS;
        if (cudaMemcpyAsync(kda_states[i], src_s, SCHED_KDA_STATE_FLOATS * sizeof(float),
                            cudaMemcpyDeviceToDevice, st) != cudaSuccess ||
            cudaMemcpyAsync(conv_hist[i], src_c, SCHED_KDA_CONV_ELEMS * sizeof(__nv_bfloat16),
                            cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
            return false;
        }
    }
    return true;
}

bool KimiEngine::sync_engine_to_kda_slot(uint32_t slot, cudaStream_t st) {
    if (!sched || slot == SCHED_INVALID_SLOT) return false;
    float* kda_slab = sched_v7_get_kda_state_slab(sched);
    __nv_bfloat16* conv_slab = sched_v7_get_kda_conv_slab(sched);
    if (!kda_slab || !conv_slab) return false;
    const size_t nk = kda_states.size();
    if (nk > 0u && d_eng_kda_ptrs && d_eng_conv_ptrs) {
        c1_copy_kda_slab_kernel<<<dim3(uint32_t(nk), SCHED_KDA_HEADS_TP6), 256, 0, st>>>(
            kda_slab, conv_slab, d_eng_kda_ptrs, d_eng_conv_ptrs, slot, uint32_t(nk), 0u);
        return cudaGetLastError() == cudaSuccess;
    }
    for (size_t i = 0; i < nk; i++) {
        float* dst_s = kda_slab + (uint64_t(slot) * nk + i) * SCHED_KDA_STATE_FLOATS;
        __nv_bfloat16* dst_c = conv_slab + (uint64_t(slot) * nk + i) * SCHED_KDA_CONV_ELEMS;
        if (cudaMemcpyAsync(dst_s, kda_states[i], SCHED_KDA_STATE_FLOATS * sizeof(float),
                            cudaMemcpyDeviceToDevice, st) != cudaSuccess ||
            cudaMemcpyAsync(dst_c, conv_hist[i], SCHED_KDA_CONV_ELEMS * sizeof(__nv_bfloat16),
                            cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
            return false;
        }
    }
    return true;
}

// Everything that can reject the local page map runs before the restore vote.
bool KimiEngine::prepare_sharded_page_restore(uint32_t seq_id, uint32_t num_tokens, cudaStream_t st,
                                             const __nv_bfloat16** layers, uint64_t& page_stride) {
    if (ctx_pools.size() > KIMI_NUM_LAYERS) return false;
    for (size_t ml = 0; ml < ctx_pools.size(); ++ml) {
        if (sched_v7_get_mla_layer_view(sched, uint32_t(ml), &layers[ml], &page_stride) != SCHED_OK) return false;
    }
    const uint32_t n_lp = (num_tokens + SCHED_PAGE_TOKENS - 1u) >> SCHED_PAGE_SHIFT;
    const uint32_t* sched_pt = sched_v7_get_seq_page_table_dev(sched, seq_id);
    if (!sched_pt) return false;
    auto& ba = batch_arena;
    if (!ba.wait_h2d_dma()) return false;
    ba.h_staging->meta.n_lp[0] = n_lp;
    const uint32_t* gpages_ptr = ba.d_gpages;
    uint32_t zero = 0u, one = 1u;
    if (cudaMemcpyAsync(ba.uu_seq_gpages_ptrs, &gpages_ptr, sizeof(const uint32_t*), cudaMemcpyHostToDevice, st) != cudaSuccess ||
        cudaMemcpyAsync(ba.uu_seq_n_gp, &n_lp, sizeof(uint32_t), cudaMemcpyHostToDevice, st) != cudaSuccess ||
        cudaMemcpyAsync(ba.uu_row_seq, &zero, sizeof(uint32_t), cudaMemcpyHostToDevice, st) != cudaSuccess ||
        cudaMemcpyAsync(ba.uu_row_mode, &one, sizeof(uint32_t), cudaMemcpyHostToDevice, st) != cudaSuccess ||
        cudaMemcpyAsync(ba.uu_row_comm, &num_tokens, sizeof(uint32_t), cudaMemcpyHostToDevice, st) != cudaSuccess)
        return false;
    if (!ba.mark_h2d_dma(st)) return false;

    build_c1_sharded_page_tables_kernel<<<1, 256, 0, st>>>(
        sched_pt, n_lp, cfg.world_size, cfg.rank,
        ba.d_lpt, ba.d_owned, ba.d_gpages, ba.d_c1_owned_cnt);

    uu_build_and_sort_rows_kernel<<<1, 1024, 0, st>>>(
        ba.uu_seq_gpages_ptrs, ba.uu_seq_n_gp,
        ba.uu_row_seq, ba.uu_row_mode, ba.uu_row_comm,
        nullptr, nullptr, KIMI_IDX_KEEP, cfg.world_size,
        ba.uu_buf_A, ba.uu_cnt_A);
    uu_dedup_owner_partition_kernel<<<1, 256, 0, st>>>(
        ba.uu_buf_A, ba.uu_cnt_A, cfg.world_size,
        ba.uu_unique_keys, ba.uu_owner_offs, ba.uu_owner_cnts, ba.uu_meta);
    uu_remap_rows_kernel<<<1, 256, 0, st>>>(
        ba.uu_unique_keys, ba.uu_meta,
        ba.uu_seq_gpages_ptrs, ba.uu_seq_n_gp,
        ba.uu_row_seq, ba.uu_row_mode, ba.uu_row_comm,
        nullptr, nullptr, nullptr, KIMI_IDX_KEEP, cfg.world_size,
        ba.uu_remap_slots, ba.uu_row_out_cnts, 0u);
    return cudaGetLastError() == cudaSuccess && cudaStreamSynchronize(st) == cudaSuccess;
}

// Copy cached KV pages [0..num_tokens-1] from sched_v7 -> ctx_pools[].
bool KimiEngine::sync_sched_pages_to_ctx_pools(uint32_t seq_id, uint32_t num_tokens, cudaStream_t st,
                                             bool restore_pages) {
    using kimi::sched::PageRestore;
    if (restore_pages) touch_c1_work();
    SchedSeqInfo info{};
    const size_t n_mla = ctx_pools.size();
    bool ready = !restore_pages || (sched && n_mla &&
                 (!sharded_kv || sched_v7_seq_info(sched, seq_id, &info) == SCHED_OK));
    const bool sharded_pages = sharded_kv && !info.all_pages_replicated;
    const bool gather = restore_pages && sharded_pages && num_tokens && num_tokens <= KIMI_IDX_KEEP;
    const __nv_bfloat16* layers[KIMI_NUM_LAYERS]{};
    uint64_t page_stride = 0;
    if (ready && gather) ready = prepare_sharded_page_restore(seq_id, num_tokens, st, layers, page_stride);
    const auto prepared = !ready ? PageRestore::failed : !restore_pages ? PageRestore::skip :
                          gather ? PageRestore::gather : PageRestore::local;
    const auto local_vote = kimi::sched::page_restore_vote(prepared, num_tokens, uint32_t(n_mla));
    auto reduce = [&](const auto& local, auto& agreed) {
        return !has_ctrl || kimi_comm_v5_ctrl_allreduce_and_bytes(comm, reinterpret_cast<const uint8_t*>(local.data()),
                                   reinterpret_cast<uint8_t*>(agreed.data()), sizeof(local));
    };
    const uint32_t max_lp = sched_v7_get_gpu_kv_pages_allocated(sched);
    if (!kimi::sched::restore_prepared_pages(local_vote, reduce, [&] {
        auto& ba = batch_arena;
        const uint32_t cap = std::min<uint32_t>(
            8u, (comm_mem.max_wait_ctas > 0u) ? comm_mem.max_wait_ctas : 8u);
        const uint32_t per_rk = std::max<uint32_t>(1u, (num_tokens + cfg.world_size - 1u) / cfg.world_size);
        const uint32_t grid = std::min<uint32_t>(cap, per_rk);
        constexpr uint32_t slice_cap = 608u;
        uint32_t sc_grid = std::min<uint32_t>(num_tokens, 256u);

        for (size_t ml = 0; ml < n_mla; ml++) {
            for (uint32_t c0 = 0u; c0 < num_tokens; c0 += slice_cap) {
                comm_v5_compact_kv_ag_aux_kernel<<<grid, 256, 0, st>>>(
                    comm_mem, layers[ml], page_stride, max_lp,
                    ba.uu_unique_keys, ba.uu_owner_offs, ba.uu_owner_cnts, ba.uu_meta,
                    c0, slice_cap, ba.gathered_kv, COMM_V5_SLOT_AUX);
            }
            scatter_remapped_kv_to_ctx_pool_kernel<<<sc_grid, 256, 0, st>>>(
                ba.gathered_kv, ba.uu_remap_slots, ba.uu_row_out_cnts, ba.uu_meta,
                num_tokens, ctx_pools[ml].d_mla_pages);
        }
    }, [&] {
        const auto launch = cudaGetLastError();
        const auto completion = cudaStreamSynchronize(st);
        return launch == cudaSuccess && completion == cudaSuccess && (!comm || kimi_comm_v5_get_error(comm) == COMM_V5_OK);
    })) return false;
    if (!restore_pages) return true;
    if (sharded_pages) {
        if (num_tokens > KIMI_IDX_KEEP) return true;  // reads sched_v7 directly
        for (size_t ml = 0; ml < n_mla; ++ml) {
            ctx_pools[ml].committed_kv_len = num_tokens;
            ctx_pools[ml].staged_count = ctx_pools[ml].staged_mla_count = ctx_pools[ml].staged_dsa_count = 0;
            dsa_bounds_dirty[ml] = true;
        }
        return true;
    }
    __nv_bfloat16* mla_slab = sched_v7_get_mla_kv_slab(sched);
    __nv_bfloat16* dsa_slab = sched_v7_get_dsa_kv_slab(sched);
    if (!mla_slab || !dsa_slab) return false;
    if (num_tokens > 0u && d_ctx_mla_ptrs && d_ctx_dsa_ptrs) {
        const uint32_t* sched_pt = sched_v7_get_seq_page_table_dev(sched, seq_id);
        if (!sched_pt) return false;
        uint32_t gx = std::min<uint32_t>(num_tokens, 256u);
        c1_copy_sched_pages_to_ctx_kernel<<<dim3(gx, uint32_t(n_mla)), 256, 0, st>>>(
            mla_slab, dsa_slab, sched_pt, num_tokens, uint32_t(n_mla), max_lp,
            d_ctx_mla_ptrs, d_ctx_dsa_ptrs);
    } else {
        uint32_t need_pages = (num_tokens + SCHED_PAGE_TOKENS - 1u) >> SCHED_PAGE_SHIFT;
        std::vector<uint32_t> pages;
        try {
            pages.resize(need_pages + 4u);
        } catch (const std::bad_alloc&) {
            return false;
        }
        uint32_t np = 0u;
        if (sched_v7_get_seq_pages_host(sched, seq_id, pages.data(), uint32_t(pages.size()), &np) != SCHED_OK) {
            return false;
        }
        if (np < need_pages) return false;
        for (size_t ml = 0; ml < n_mla; ml++) {
            auto& pool = ctx_pools[ml];
            for (uint32_t lp = 0u; lp < need_pages; lp++) {
                uint32_t gp = sched_page_local_index(pages[lp], 1u);
                if (gp >= max_lp) return false;
                uint32_t rows = std::min<uint32_t>(SCHED_PAGE_TOKENS, num_tokens - lp * SCHED_PAGE_TOKENS);
                const __nv_bfloat16* src_m = mla_slab + (uint64_t(gp) * n_mla + ml) * SCHED_PAGE_TOKENS * 576ull;
                const __nv_bfloat16* src_d = dsa_slab + (uint64_t(gp) * n_mla + ml) * SCHED_PAGE_TOKENS * KIMI_IDX_DIM;
                __nv_bfloat16* dst_m = pool.d_mla_pages + uint64_t(lp) * SCHED_PAGE_TOKENS * 576ull;
                __nv_bfloat16* dst_d = pool.d_dsa_pages + uint64_t(lp) * SCHED_PAGE_TOKENS * KIMI_IDX_DIM;
                if (cudaMemcpyAsync(dst_m, src_m, uint64_t(rows) * 576ull * 2ull, cudaMemcpyDeviceToDevice, st) != cudaSuccess ||
                    cudaMemcpyAsync(dst_d, src_d, uint64_t(rows) * KIMI_IDX_DIM * 2ull, cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
                    return false;
                }
            }
        }
    }
    return kimi::sched::finish_page_copy([&] { return cudaGetLastError() == cudaSuccess; },
                                        [&] { return cudaStreamSynchronize(st) == cudaSuccess; }, [&] {
        for (size_t ml = 0; ml < n_mla; ++ml) {
            auto& pool = ctx_pools[ml];
            pool.committed_kv_len = num_tokens;
            pool.staged_count = pool.staged_mla_count = pool.staged_dsa_count = 0u;
            dsa_bounds_dirty[ml] = true;
        }
    });
}

// Copy [start_pos .. start_pos + count - 1] from ctx_pools[] -> seq_id's sched_v7 physical pages!
bool KimiEngine::sync_ctx_pools_range_to_sched(uint32_t seq_id, uint32_t start_pos, uint32_t count, cudaStream_t st) {
    if (!sched || count == 0u || ctx_pools.empty()) return true;
    __nv_bfloat16* mla_slab = sched_v7_get_mla_kv_slab(sched);
    __nv_bfloat16* dsa_slab = sched_v7_get_dsa_kv_slab(sched);
    if (!mla_slab || !dsa_slab) return false;
    const size_t n_mla    = ctx_pools.size();
    const uint32_t world  = sharded_kv ? cfg.world_size : 1u;
    const uint32_t my_rk  = sharded_kv ? cfg.rank : 0u;
    const uint32_t max_lp = sched_v7_get_gpu_kv_pages_allocated(sched);
    if (d_ctx_mla_ptrs && d_ctx_dsa_ptrs) {
        const uint32_t* sched_pt = sched_v7_get_seq_page_table_dev(sched, seq_id);
        if (!sched_pt) return false;
        uint32_t gx = std::min<uint32_t>(count, 256u);
        c1_copy_ctx_range_to_sched_kernel<<<dim3(gx, uint32_t(n_mla)), 256, 0, st>>>(
            d_ctx_mla_ptrs, d_ctx_dsa_ptrs, sched_pt,
            start_pos, count, uint32_t(n_mla), world, my_rk, max_lp, mla_slab, dsa_slab);
        return cudaGetLastError() == cudaSuccess;
    }
    uint32_t end_pos    = start_pos + count;
    uint32_t need_pages = (end_pos + SCHED_PAGE_TOKENS - 1u) >> SCHED_PAGE_SHIFT;
    std::vector<uint32_t> pages(need_pages + 4u);
    uint32_t np = 0u;
    if (sched_v7_get_seq_pages_host(sched, seq_id, pages.data(), uint32_t(pages.size()), &np) != SCHED_OK) {
        return false;
    }
    if (np < need_pages) return false;
    uint32_t cur = start_pos;
    while (cur < end_pos) {
        uint32_t lp   = cur >> SCHED_PAGE_SHIFT;
        uint32_t off  = cur & (SCHED_PAGE_TOKENS - 1u);
        uint32_t take = std::min<uint32_t>(SCHED_PAGE_TOKENS - off, end_pos - cur);
        uint32_t gp   = pages[lp];
        uint32_t local_p;
        if (sched_page_decode_local(gp, lp, my_rk, world, true, &local_p)) {
            if (local_p >= max_lp) return false;
            for (size_t ml = 0; ml < n_mla; ml++) {
                const auto& pool = ctx_pools[ml];
                const __nv_bfloat16* src_m = pool.d_mla_pages + uint64_t(cur) * 576ull;
                const __nv_bfloat16* src_d = pool.d_dsa_pages + uint64_t(cur) * KIMI_IDX_DIM;
                __nv_bfloat16* dst_m = mla_slab + ((uint64_t(local_p) * n_mla + ml) * SCHED_PAGE_TOKENS + off) * 576ull;
                __nv_bfloat16* dst_d = dsa_slab + ((uint64_t(local_p) * n_mla + ml) * SCHED_PAGE_TOKENS + off) * KIMI_IDX_DIM;
                if (cudaMemcpyAsync(dst_m, src_m, uint64_t(take) * 576ull * 2ull, cudaMemcpyDeviceToDevice, st) != cudaSuccess ||
                    cudaMemcpyAsync(dst_d, src_d, uint64_t(take) * KIMI_IDX_DIM * 2ull, cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
                    return false;
                }
            }
        }
        cur += take;
    }
    return true;
}

// Commits any pending C=1 fast-path state back into sched_v7 before switching to C>=2 or another seq!
// Never clears c1_mirror_seq_id or overwrites shared prefix checkpoints on CoW/copy failure.
int32_t KimiEngine::flush_c1_mirror_to_sched(cudaStream_t st) {
    if (!wait_pending_side_commit(st, true)) return KIMI_BATCH_ERR_CUDA;
    if (c1_mirror_seq_id == SCHED_INVALID_SEQ || !sched) return KIMI_BATCH_OK;
    uint32_t sid = c1_mirror_seq_id;
    if (sid >= SCHED_MAX_SEQS || !batch_seqs[sid].active) {
        c1_mirror_seq_id = SCHED_INVALID_SEQ;
        return KIMI_BATCH_OK;
    }
#if KIMI_PARTIAL_TIP_CACHE
    if (batch_seqs[sid].tip_mirror_gen != c1_work_gen) return KIMI_BATCH_ERR_STATE;
#endif
    uint32_t writable_slot = SCHED_INVALID_SLOT;
    SchedStatus wst = sched_v7_prepare_writable_kda_root(sched, sid, &writable_slot, st);
    if (wst != SCHED_OK || writable_slot == SCHED_INVALID_SLOT) {
        if (wst == SCHED_ERR_ADMISSION) return KIMI_BATCH_ERR_ADMISSION;
        return (wst == SCHED_ERR_CUDA) ? KIMI_BATCH_ERR_CUDA : KIMI_BATCH_ERR_STATE;
    }
    if (!sync_engine_to_kda_slot(writable_slot, st)) {
        return KIMI_BATCH_ERR_CUDA;
    }
#if KIMI_PARTIAL_TIP_CACHE
    batch_seqs[sid].tip_root_current = true;
#endif
    c1_mirror_seq_id = SCHED_INVALID_SEQ;
    return KIMI_BATCH_OK;
}

// Status vote: rank 0 broadcasts its status, every follower acks (nonzero = bad, which makes rank 0 close every
// control socket), then rank 0 broadcasts GO. A follower whose own status is OK adopts a failing rank-0 status.
// With admission_recoverable a follower also acks 0 when it and rank 0 both hold KIMI_BATCH_ERR_ADMISSION, so a
// unanimous admission rejection returns ADMISSION on every rank with the control channel open; any split involving
// ADMISSION (one rank admitted, another did not) is acked bad and returns a fatal status (never OK or ADMISSION).
// The message sequence is the same in both modes.
int32_t KimiEngine::sync_ctrl_status(int32_t local_status, bool admission_recoverable) {
    if (!has_ctrl) return local_status;
    local_status = with_sched_fault(local_status);
    auto fatal = [admission_recoverable](int32_t rc) {
        return (admission_recoverable && (rc == KIMI_BATCH_OK || rc == KIMI_BATCH_ERR_ADMISSION))
                   ? int32_t(KIMI_BATCH_ERR_STATE) : rc;
    };
    if (cfg.rank == 0u) {
        int32_t r0_st = local_status;
        if (kimi_comm_v5_bcast_ctrl(comm, &r0_st, sizeof(r0_st)) == 0) return KIMI_BATCH_ERR_STATE;
        if (kimi_comm_v5_ctrl_ack(comm, 0u) == 0) return fatal((r0_st != 0) ? r0_st : KIMI_BATCH_ERR_STATE);
        uint8_t go = (r0_st == 0) ? 1u : 0u;
        if (kimi_comm_v5_bcast_ctrl(comm, &go, sizeof(go)) == 0) return KIMI_BATCH_ERR_STATE;
        return r0_st;
    } else {
        int32_t r0_st = 0;
        if (kimi_comm_v5_recv_ctrl(comm, &r0_st, sizeof(r0_st)) == 0) return KIMI_BATCH_ERR_STATE;
        uint32_t bad = (local_status != 0) ? 1u : 0u;
        if (admission_recoverable) {
            bad = (local_status == KIMI_BATCH_ERR_ADMISSION) ? uint32_t(r0_st != KIMI_BATCH_ERR_ADMISSION)
                                                             : uint32_t(bad != 0u || r0_st == KIMI_BATCH_ERR_ADMISSION);
        }
        if (kimi_comm_v5_ctrl_ack(comm, bad) == 0) {
            return fatal((local_status != 0) ? local_status : ((r0_st != 0) ? r0_st : KIMI_BATCH_ERR_STATE));
        }
        uint8_t go = 0u;
        if (kimi_comm_v5_recv_ctrl(comm, &go, sizeof(go)) == 0) {
            return fatal((local_status != 0) ? local_status : KIMI_BATCH_ERR_STATE);
        }
        if (r0_st != 0) return r0_st;
        return (go != 0u) ? local_status : KIMI_BATCH_ERR_STATE;
    }
}

#if KIMI_UU_OVERLAP_PROBE
// Rank 0 only. The pass's graph copies every MLA layer's unique keys, uu_meta and merged per-row selections into
// pinned buffers (the device buffers are reused by the next layer); uu_probe_observe reads them after synchronizing
// the stream.
static constexpr uint64_t kUuProbeLayerKeys = uint64_t(CTX_V6_MAX_TREE_M) * KIMI_IDX_KEEP;
struct UuProbeBuffers {
    uint64_t* keys   = nullptr;  // [layers][CTX_V6_MAX_TREE_M * KIMI_IDX_KEEP]
    uint32_t* meta   = nullptr;  // [layers][8], [0] = U
    uint32_t* slots  = nullptr;  // [layers][CTX_V6_MAX_TREE_M * KIMI_IDX_KEEP], dsa_glb_slots
    uint32_t* counts = nullptr;  // [layers][CTX_V6_MAX_TREE_M], dsa_glb_counts
    uint32_t  layers = 0u;
    bool      failed = false;
    uu_probe::OverlapProbe probe;
    std::vector<uint64_t>  fresh;

    uint64_t pinned_bytes() const {
        return layers * (kUuProbeLayerKeys * (sizeof(*keys) + sizeof(*slots)) +
                         8u * sizeof(*meta) + CTX_V6_MAX_TREE_M * sizeof(*counts));
    }
};

static UuProbeBuffers& uu_probe_state() {
    static UuProbeBuffers s;
    return s;
}

// Allocated before the first sharded pass, outside any capture; never freed because captured graphs point at it.
static void uu_probe_reserve(KimiEngine& engine, uint32_t n_mla) {
    UuProbeBuffers& p = uu_probe_state();
    if (engine.cfg.rank != 0u || p.keys || p.failed || n_mla == 0u) return;
    const bool clean = (cudaPeekAtLastError() == cudaSuccess);
    const auto alloc = [n_mla](auto*& ptr, uint64_t per_layer) {
        return cudaHostAlloc(reinterpret_cast<void**>(&ptr), n_mla * per_layer * sizeof(*ptr),
                             cudaHostAllocDefault) == cudaSuccess;
    };
    if (!alloc(p.keys, kUuProbeLayerKeys) || !alloc(p.meta, 8u) || !alloc(p.slots, kUuProbeLayerKeys) ||
        !alloc(p.counts, CTX_V6_MAX_TREE_M)) {
        if (clean) (void)cudaGetLastError();
        for (void* ptr : {static_cast<void*>(p.keys), static_cast<void*>(p.meta), static_cast<void*>(p.slots),
                          static_cast<void*>(p.counts)}) {
            if (ptr) cudaFreeHost(ptr);
        }
        p.keys = nullptr;
        p.meta = nullptr;
        p.slots = nullptr;
        p.counts = nullptr;
        p.failed = true;
        std::fprintf(stderr, "[i1ovl] pinned buffer allocation failed, probe disabled\n");
        return;
    }
    std::memset(p.meta, 0, n_mla * 8ull * 4ull);
    p.layers = n_mla;
    engine.ram_plan.set(mla_mirror::RamPlan::probe_pinned, p.pinned_bytes());
}

static void uu_probe_copy(const BatchExecArena& ba, uint32_t rank, uint32_t mla_idx, uint32_t rows, cudaStream_t st) {
    UuProbeBuffers& p = uu_probe_state();
    if (rank != 0u || !p.keys || mla_idx >= p.layers) return;
    cudaMemcpyAsync(p.keys + uint64_t(mla_idx) * kUuProbeLayerKeys, ba.uu_unique_keys,
                    uint64_t(rows) * KIMI_IDX_KEEP * 8ull, cudaMemcpyDeviceToHost, st);
    cudaMemcpyAsync(p.meta + uint64_t(mla_idx) * 8ull, ba.uu_meta, 8ull * 4ull, cudaMemcpyDeviceToHost, st);
    cudaMemcpyAsync(p.slots + uint64_t(mla_idx) * kUuProbeLayerKeys, ba.dsa_glb_slots,
                    uint64_t(rows) * KIMI_IDX_KEEP * 4ull, cudaMemcpyDeviceToHost, st);
    cudaMemcpyAsync(p.counts + uint64_t(mla_idx) * CTX_V6_MAX_TREE_M, ba.dsa_glb_counts, uint64_t(rows) * 4ull,
                    cudaMemcpyDeviceToHost, st);
}

static void uu_probe_observe(KimiEngine& e, uint32_t sid, const KimiStepState& s, cudaStream_t st) {
    UuProbeBuffers& p = uu_probe_state();
    if (e.cfg.rank != 0u || !p.keys || cudaStreamSynchronize(st) != cudaSuccess) return;
    const uint32_t rows = s.active_rows, kv = s.kv_len, world = e.cfg.world_size;
    const uint32_t acc = p.probe.begin_step(sid, kv, rows, world, e.cfg.rank, p.layers);
    if (acc > 0u) {
        // Positions committed by the previous step; same key encoding as uu_build_and_sort_rows_kernel.
        const auto& pages = e.batch_arena.tmp_pages_buf;
        p.fresh.clear();
        for (uint32_t pos = kv - acc; pos < kv; pos++) {
            const uint32_t lp = pos >> SCHED_PAGE_SHIFT;
            if (lp >= pages.size()) break;
            const uint32_t gp = pages[lp];
            p.fresh.push_back((uint64_t(sched_page_owner(gp, lp, world)) << 40u) | (uint64_t(gp) << 8u) |
                              uint64_t(pos & (SCHED_PAGE_TOKENS - 1u)));
        }
        p.probe.set_fresh(p.fresh.data(), p.fresh.size());
    }
    for (uint32_t l = 0u; l < p.layers; l++) {
        const uint32_t U = std::min<uint32_t>(p.meta[uint64_t(l) * 8ull], rows * KIMI_IDX_KEEP);
        p.probe.layer(l, p.keys + uint64_t(l) * kUuProbeLayerKeys, U, p.slots + uint64_t(l) * kUuProbeLayerKeys,
                      p.counts + uint64_t(l) * CTX_V6_MAX_TREE_M, KIMI_IDX_KEEP);
    }
    p.probe.end_step();
}

void uu_overlap_probe_release(uint32_t rank, uint32_t sid) {
    UuProbeBuffers& p = uu_probe_state();
    if (rank == 0u && p.probe.active_for(sid)) p.probe.flush("release");
}

void uu_overlap_probe_shutdown(uint32_t rank) {
    if (rank == 0u) uu_probe_state().probe.flush("shutdown");
}
#endif

void KimiEngine::build_c1_sharded_descs(const uint32_t* ancestor_mask, uint32_t n_mla_total, cudaStream_t st
#if KIMI_MLA_LOCAL_MIRROR
                                        , const __nv_bfloat16* mirror
#endif
                                        ) {
    auto& ba = batch_arena;
    // Build per-rank page tables + batch DSA/Gathered descriptors on GPU using ctx_pools stage_mla/stage_dsa!
    build_batch_seq_page_tables_kernel<<<1, 256, 0, st>>>(
        ba.d_step_meta, ba.d_sched_pt_ptrs,
        ba.d_batch_lpt, ba.d_batch_owned, ba.d_batch_gpages,
        ba.uu_seq_gpages_ptrs, ba.uu_seq_n_gp, ba.d_row_seq_map, ba.d_sample_rows,
        ba.uu_row_seq, ba.uu_row_mode, ba.uu_row_comm,
        nullptr, nullptr,
        ba.dsa_loc_slots, ba.dsa_loc_counts,
        ba.gathered_kv, ba.uu_remap_slots, ba.uu_row_out_cnts,
        nullptr, nullptr,
        ba.d_batch_mla_descs, ba.d_batch_dsa_descs, ba.d_batch_gath_descs);
    patch_c1_sharded_descs_kernel<<<1, 32, 0, st>>>(
        ba.d_batch_dsa_descs, ba.d_batch_gath_descs,
        d_ctx_stage_dsa_ptrs, d_ctx_stage_mla_ptrs,
        ancestor_mask, d_node_depths,
#if KIMI_MLA_LOCAL_MIRROR
        mirror, ba.mirror_layer_elems(), ba.dsa_glb_slots, ba.dsa_glb_counts, d_state,
#endif
#if KIMI_MLA_RANK_PARTIAL_LSE
        ba.d_batch_mla_descs, ba.dsa_rk_slots, ba.dsa_glb_counts,
#endif
        n_mla_total);
}

#if KIMI_MLA_RANK_PARTIAL_LSE
bool KimiEngine::uses_rank_partial_lse(uint32_t rows) const {
    return rows > 0u && rows <= CTX_V6_MAX_TREE_M && cfg.world_size == KIMI_TP_RANKS &&
           sharded_kv && rdma_enabled && comm_mem.loopback_mode == 0u;
}
#endif

KimiFastStatus KimiEngine::attend_c1_selected_mla(const __nv_bfloat16* pages, uint64_t stride,
                                                  uint32_t layer, uint32_t rows, cudaStream_t st) {
#if KIMI_MLA_RANK_PARTIAL_LSE
    if (uses_rank_partial_lse(rows)) return launch_rank_partial_lse(pages, stride, layer, rows, st);
#endif
    const auto* desc = batch_arena.d_batch_gath_descs + layer * SCHED_MAX_SEQS;
#if defined(KIMI_TURBO_MLA_TC) && KIMI_TURBO_MLA_TC
    // --turbo tensor-core MLA on the gathered rows; the rank-partial path above keeps its own exact kernels.
    if (turbo_mla_tc()) {
        return ctx_v6_mla_attend_gathered_batched_tc(desc, batch_arena.d_row_seq_map, 1u, rows, KIMI_IDX_KEEP,
            &mla_scratch, mla_q_nope, mla_q_rope, mla_out_lat, st);
    }
#endif
    return ctx_v6_mla_attend_gathered_batched_with_layout(CTX_V6_DESC_KEYS_ALIGNED16,
        desc, batch_arena.d_row_seq_map, 1u, rows, KIMI_IDX_KEEP, &mla_scratch, mla_q_nope, mla_q_rope, mla_out_lat, st);
}

// Full-speed C=1 Long-Context (>2K) Dynamic Forward Pass directly over 6-way sharded sched_v7 KV!
// Includes Fast-30 92-layer MoE/Comm overlap + 4 MiB L2 prefetch, tight DSA/compact-KV bounds,
// optional skip of redundant ctrl sync when caller pre-validated scratch, and bucketed CUDA Graph!
#if KIMI_MLA_LOCAL_MIRROR
static_assert(mla_mirror::page_size == SCHED_PAGE_TOKENS);
static_assert(mla_mirror::chunk_rows <= CTX_V6_MAX_TREE_M * KIMI_IDX_KEEP);
__global__ void mirror_fill_keys(mla_mirror::FillPlan plan, uint32_t rows, uint32_t world, uint64_t* keys,
                                 uint32_t* dst, uint32_t* offs, uint32_t* counts, uint32_t* meta) {
    const uint32_t page = blockIdx.x, off = threadIdx.x;
    if (page == 0 && off < 8u) {
        offs[off] = plan.offsets[off];
        counts[off] = plan.counts[off];
        if (off == 0) meta[0] = rows;
        if (off == 1) meta[1] = plan.peak;
    }
    const uint32_t pos = page * mla_mirror::page_size + off;
    if (pos >= rows) return;
    const uint32_t packed = plan.packed[page] + off;
    const uint32_t gp = plan.gp[page];
    keys[packed] = (uint64_t(sched_page_owner(gp, plan.first_page + page, world)) << 40u) | (uint64_t(gp) << 8u) | off;
    dst[packed] = plan.first_page * mla_mirror::page_size + pos;
}
// The index and row buffers are dead until the next DSA selection. All layers share one fill plan.
uint32_t KimiEngine::plan_mirror_fill(uint32_t first, uint32_t rows, cudaStream_t st) {
    mla_mirror::FillPlan plan{};
    plan.build(batch_arena.tmp_pages_buf.data(), first / mla_mirror::page_size, rows, cfg.world_size, sched_page_owner);
    auto& ba = batch_arena;
    mirror_fill_keys<<<plan.pages, mla_mirror::page_size, 0, st>>>(
        plan, rows, cfg.world_size, ba.uu_unique_keys, ba.uu_remap_slots, ba.uu_owner_offs, ba.uu_owner_cnts, ba.uu_meta);
    return plan.peak;
}

void KimiEngine::fill_mirror_layer(const __nv_bfloat16* base, uint64_t stride, uint32_t max_pages,
                                   uint32_t layer, uint32_t peak, cudaStream_t st) {
    auto& ba = batch_arena;
    launch_compact_kv_rounds(comm_mem, base, stride, max_pages, ba.uu_unique_keys, ba.uu_owner_offs,
                             ba.uu_owner_cnts, ba.uu_meta, ba.uu_remap_slots, peak, cfg.world_size, 0u,
                             ba.mirror + layer * ba.mirror_layer_elems(), st);
}

#if KIMI_MLA_MIRROR_COMPACT
KimiFastStatus KimiEngine::agree_mirror_preparation(KimiFastStatus rc) {
    if (!has_ctrl) return rc;
    return mla_mirror::agree_prepared(rc, [&](const uint8_t* local, uint8_t* all) {
        return kimi_comm_v5_ctrl_allreduce_and_bytes(comm, local, all, 1u);
    });
}

void KimiEngine::release_mirror_hi() {
    auto& ba = batch_arena;
    if (ba.mirror_hi && ba.mirror_state.owned_by != UINT32_MAX) {
        if (side_commit_fence != SideCommitFence::idle) (void)cudaStreamSynchronize(stream_side);
        (void)cudaStreamSynchronize(stream_main);
        // Evict any Tier-1 CUDA graphs referencing the soon-to-be-freed lazy mirror_hi pointer.
        for (size_t i = 0u; i < batch_graphs.size(); ) {
            if ((batch_graphs[i].key.flags_bits & (1u << 14u)) != 0u) {
                if (batch_graphs[i].exec) cudaGraphExecDestroy(batch_graphs[i].exec);
                if (batch_graphs[i].graph) cudaGraphDestroy(batch_graphs[i].graph);
                batch_graphs.erase(batch_graphs.begin() + ptrdiff_t(i));
            } else {
                ++i;
            }
        }
        cudaFree(ba.mirror_hi);
        ba.mirror_hi       = nullptr;
        ba.mirror_state.owned_by = UINT32_MAX;
        ram_plan.set(mla_mirror::RamPlan::tier_one, 0);
    }
    if (ba.mirror != ba.mirror_lo) {
        ba.mirror     = ba.mirror_lo;
        ba.mirror_cap = mla_mirror::base_capacity;
        ba.mirror_state.len = 0u;
    }
}

uint64_t KimiEngine::lazy_ram_total() {
    using Plan = mla_mirror::RamPlan;
    charge_serving_buffers();
    charge_sequence_buffers();
    ram_plan.set(Plan::nvme_cache_host, nvme_cache_reserved_bytes(nvme_cache));
#if KIMI_UU_OVERLAP_PROBE
    const auto& probe = uu_probe_state();  // pinned buffers outlive individual engines
    ram_plan.set(Plan::probe_pinned, probe.pinned_bytes());
    ram_plan.set(Plan::probe_host, probe.probe.reserved_bytes() + Plan::buffer_bytes(probe.fresh));
#endif
#ifndef NDEBUG
    assert(ram_plan.charged(Plan::nvme_kv) == Plan::buffer_bytes(nvme_stage_kv));
    assert(ram_plan.charged(Plan::nvme_kda) == Plan::buffer_bytes(nvme_stage_kda));
#if KIMI_PREFILL_NEAR_TAIL_CKPT
    assert(ram_plan.charged(Plan::nvme_pages) == Plan::buffer_bytes(nvme_spill_pages));
#endif
#ifdef KIMI_HAS_PREFILL_V7
    assert(ram_plan.charged(Plan::replicas) == pf_replicas.buf.alloc_bytes);
#if KIMI_DSA_PERSIST_BOUNDS
    assert(ram_plan.charged(Plan::bounds) == (pf_bounds ? pf_bounds->reservation_bytes(
        pf_bounds->pages, pf_bounds->layers, pf_bounds->rows, cfg.world_size,
        KIMI_DSA_ADAPTIVE_STAGE2 ? pf_v7_chunk_m : 0u) : 0u));
#endif
#endif
#if KIMI_LONGCTX_CTRL_SLIM_CHECK
    assert(ram_plan.charged(Plan::ctrl_check) == (batch_arena.ctrl_ref ? BatchExecArena::ctrl_check_bytes : 0u));
#endif
    assert(ram_plan.charged(Plan::tier_one) == (batch_arena.mirror_state.owned_by != UINT32_MAX ?
        mla_mirror::full_bytes(uint32_t(ctx_pools.size())) : 0u));
#endif
    return ram_plan.total();
}

KimiFastStatus KimiEngine::acquire_mirror_tier(uint32_t rows) {
    auto& ba = batch_arena;
    if (!mla_mirror::in_window(rows)) return abort_step(*this, KIMI_FAST_ERR_CUDA);
    if (rows <= mla_mirror::base_capacity) {
        if (!ba.mirror_lo) return abort_step(*this, KIMI_FAST_ERR_CUDA);
        if (ba.needs_mirror_hi_release()) {
            release_mirror_hi();
        }
        return KIMI_FAST_OK;
    }
    // Tier 1 (>16K..capacity): borrow idle pf_v7_ws.dev_arena (+0 B) if all ranks agree, else lazy cudaMalloc
    // within the startup RAM ceiling. Uses ctrl_allreduce_and_bytes (preserves sockets on unanimous OOM and
    // propagates RDMA transport failures instead of collapsing them to OOM).
    const uint64_t full_b = mla_mirror::full_bytes(uint32_t(ctx_pools.size()));
    if (ba.mirror_hi == nullptr) {
        if (cfg.world_size > 1u && !has_ctrl) return KIMI_FAST_ERR_OOM;
        auto reduce = [&](const uint8_t* local, uint8_t* all) {
            return kimi_comm_v5_ctrl_allreduce_and_bytes(comm, local, all, 1u);
        };
        bool local_borrow = false;
#ifdef KIMI_HAS_PREFILL_V7
        local_borrow = pf_v7_ws.initialized && pf_v7_ws.dev_arena != nullptr &&
                       !ba.borrowed && pf_v7_ws.dev_arena != ba.dev_ptr &&
                       pf_v7_ws.arena_bytes >= full_b;
#endif
        const KimiFastStatus brc = mla_mirror::agree_plan(has_ctrl, local_borrow, reduce);
        if (brc == KIMI_FAST_ERR_RDMA) return abort_step(*this, brc);
        if (brc == KIMI_FAST_OK) {
#ifdef KIMI_HAS_PREFILL_V7
            ba.mirror_hi       = static_cast<__nv_bfloat16*>(pf_v7_ws.dev_arena);
            ba.mirror_state.owned_by = UINT32_MAX;
#endif
        } else {
            uint64_t available = 0;
            const cudaError_t query = host_mem_available_bytes(available);
            KimiFastStatus status = query == cudaSuccess ? KIMI_FAST_ERR_OOM : KIMI_FAST_ERR_CUDA;
            __nv_bfloat16* p = nullptr;
            if (query == cudaSuccess &&
                mla_mirror::lazy_fits(lazy_ram_total(), ram_plan.ceiling, available, full_b)) {
                const cudaError_t ce = cudaMalloc(&p, full_b);
                status = mla_mirror::allocation_status(ce, cudaSuccess, cudaErrorMemoryAllocation,
                                                       [] { return cudaGetLastError(); });
            }
            status = mla_mirror::agree_allocation(has_ctrl, status, reduce, [&] { if (p) cudaFree(p); });
            if (status != KIMI_FAST_OK) return status == KIMI_FAST_ERR_OOM ? status : abort_step(*this, status);
            ba.mirror_hi       = p;
            ba.mirror_state.owned_by = c1_pass_state.sid;
            ram_plan.set(mla_mirror::RamPlan::tier_one, full_b);
        }
    }
    if (ba.mirror != ba.mirror_hi) {
        ba.mirror     = ba.mirror_hi;
        ba.mirror_cap = mla_mirror::capacity;
        ba.mirror_state.len = 0u;
    }
    return KIMI_FAST_OK;
}
#endif

KimiFastStatus KimiEngine::prepare_mirror(uint32_t rows) {
    auto& ba = batch_arena;
    if (!mla_mirror::in_window(rows)) return abort_step(*this, KIMI_FAST_ERR_CUDA);
#if KIMI_MLA_MIRROR_COMPACT
    const KimiFastStatus trc = acquire_mirror_tier(rows);
    if (trc != KIMI_FAST_OK) return trc;
#endif
    c1_pass_state.pass_launched();
    if (ba.mirror_state.len == rows && ba.mirror_state.matches(c1_pass_state, c1_pass_state.sid))
        return KIMI_FAST_OK;
    ba.mirror_state.len = 0;
    auto rc = fill_mirror(rows);
#if KIMI_MLA_MIRROR_COMPACT
    rc = agree_mirror_preparation(rc);
    if (rc != KIMI_FAST_OK) return abort_step(*this, rc);
#endif
    if (rc == KIMI_FAST_OK) {
        ba.mirror_state.sid = c1_pass_state.sid;
        ba.mirror_state.epoch = c1_pass_state.epoch;
        ba.mirror_state.len = rows;
    }
    return rc;
}

KimiFastStatus KimiEngine::fill_mirror(uint32_t rows) {
    auto& ba = batch_arena;
    // The scheduler slab is [page, layer, token, column]. Validate its extent before any fill launch.
    constexpr uint64_t layer_page = uint64_t(mla_mirror::page_size) * mla_mirror::width;
    const __nv_bfloat16* base = nullptr;
    uint64_t stride = 0;
    const bool ready = ba.mirror && sched_v7_get_mla_layer_view(sched, 0, &base, &stride) == SCHED_OK &&
                       ctx_pools.size() <= stride / layer_page;
    auto rc = ready ? KIMI_FAST_OK : KIMI_FAST_ERR_CUDA;
#if KIMI_MLA_MIRROR_COMPACT
    rc = agree_mirror_preparation(rc);
#endif
    if (rc != KIMI_FAST_OK) return rc;
#if KIMI_MLA_MIRROR_COMPACT && KIMI_REMOTE_KV_CACHE && !KIMI_REMOTE_KV_CACHE_CHECK
    // Tier 0 shares the RKV pool at gathered_kv + kUniqueRows: bump epoch so RKV never reads overwritten rows later.
    if (ba.mirror == ba.mirror_lo) c1_pass_state.next_epoch();
#endif
    const uint32_t max_pages = sched_v7_get_gpu_kv_pages_allocated(sched);
    for (uint32_t first = 0; first < rows; first += mla_mirror::chunk_rows) {
        const uint32_t count = std::min(rows - first, mla_mirror::chunk_rows);
        const uint32_t peak = plan_mirror_fill(first, count, stream_main);
        for (uint32_t l = 0; l < ctx_pools.size(); ++l) {
            fill_mirror_layer(base + l * layer_page, stride, max_pages, l, peak, stream_main);
        }
    }
    if (cudaGetLastError() != cudaSuccess) return KIMI_FAST_ERR_CUDA;
    return KIMI_FAST_OK;
}

// Isolated copy verification commits a prefix of a single chain starting at batch row zero.
cudaError_t KimiEngine::append_copy_mirror(uint32_t sid, uint32_t pos, uint32_t count, uint32_t layers, cudaStream_t st) {
    auto& ba = batch_arena;
    if (!ba.mirror_state.append(c1_pass_state, sid, ba.mirror_cap, pos, count)) return cudaErrorInvalidValue;
    if (!ba.mirror_state.len) return cudaSuccess;  // the accepted prefix has left the active tier / window
    const size_t row_bytes = mla_mirror::width * sizeof(__nv_bfloat16);
    return cudaMemcpy2DAsync(ba.mirror + size_t(pos) * mla_mirror::width, size_t(ba.mirror_cap) * row_bytes,
                             ba.stage_mla, BatchExecArena::MAX_B * row_bytes,
                             count * row_bytes, layers,
                             cudaMemcpyDeviceToDevice, st);
}
#endif

#if KIMI_MLA_LOCAL_MIRROR_CHECK
// A commit has at most 64 rows. Give each owner its own fixed slice of the existing key scratch.
__global__ void mirror_append_keys(const uint32_t* pages, uint32_t start, uint32_t count, uint32_t world,
                                   uint64_t* keys, uint32_t* dst, uint32_t* offs, uint32_t* counts, uint32_t* meta) {
    uint32_t owned[8]{}, peak = 0;
    for (uint32_t k = 0; k < count; ++k) {
        const uint32_t pos = start + k, lp = pos / SCHED_PAGE_TOKENS, gp = pages[lp];
        const uint32_t r = sched_page_owner(gp, lp, world);
        const uint32_t index = r * count + owned[r]++;
        keys[index] = (uint64_t(r) << 40u) | (uint64_t(gp) << 8u) | (pos % SCHED_PAGE_TOKENS);
        dst[index] = k;
        peak = max(peak, owned[r]);
    }
    for (uint32_t r = 0; r < world; ++r) {
        offs[r] = r * count;
        counts[r] = owned[r];
    }
    meta[0] = count;
    meta[1] = peak;
}

__global__ void mirror_compare_append(const uint32_t* rows, const uint32_t* canonical, unsigned long long* totals) {
    constexpr uint32_t words = mla_mirror::width / 2u;
    bool bad = false;
    for (uint32_t j = threadIdx.x; j < words; j += blockDim.x) {
        const uint32_t index = blockIdx.x * words + j;
        bad |= rows[index] != canonical[index];
    }
    const int mismatch = __syncthreads_or(bad);
    if (!threadIdx.x) {
        atomicAdd(totals, 1ull);
        if (mismatch) atomicAdd(totals + 1, 1ull);
    }
}

// Read the scheduler slab after the accepted writes, including rows DSA never selects again.
cudaError_t KimiEngine::check_mirror_append(const uint32_t* pages, uint32_t start, uint32_t count, cudaStream_t st) {
    auto& ba = batch_arena;
    if (!pages || !count || count > BatchExecArena::MAX_B) return cudaErrorInvalidValue;
    mirror_append_keys<<<1, 1, 0, st>>>(pages, start, count, cfg.world_size, ba.uu_unique_keys, ba.uu_remap_slots,
                                       ba.uu_owner_offs, ba.uu_owner_cnts, ba.uu_meta);
    const uint32_t max_pages = sched_v7_get_gpu_kv_pages_allocated(sched);
    for (uint32_t l = 0; l < ctx_pools.size(); ++l) {
        const __nv_bfloat16* base = nullptr;
        uint64_t stride = 0;
        if (sched_v7_get_mla_layer_view(sched, l, &base, &stride) != SCHED_OK) return cudaErrorInvalidValue;
        launch_compact_kv_rounds(comm_mem, base, stride, max_pages, ba.uu_unique_keys, ba.uu_owner_offs, ba.uu_owner_cnts,
                                 ba.uu_meta, ba.uu_remap_slots, count, cfg.world_size, 0u, ba.gathered_kv, st);
        const auto* rows = ba.mirror + l * ba.mirror_layer_elems() + uint64_t(start) * mla_mirror::width;
        mirror_compare_append<<<count, 128, 0, st>>>(reinterpret_cast<const uint32_t*>(rows),
                              reinterpret_cast<const uint32_t*>(ba.gathered_kv), ba.mirror_counts);
    }
    return cudaGetLastError();
}

// One warp per selected entry. Staged and invalid slots refer to the same descriptor storage on both paths.
__global__ void mirror_compare(const CtxV6BatchGatheredSeqDesc* desc, const uint32_t* remap,
                               const uint32_t* counts, const uint32_t* meta, const __nv_bfloat16* gathered,
                               const __nv_bfloat16* expected_base, const uint32_t* slots, const uint32_t* selected_counts,
                               const BatchStepGpuMeta* step, uint32_t first, unsigned long long* totals) {
    if (first + blockIdx.y >= step->row_count[0]) return;
    if (desc->d_kv_base != expected_base || desc->d_topk_slots != slots ||
        desc->d_topk_counts != selected_counts || desc->committed_kv_len != step->prev_pos[0]) {
        if (!blockIdx.x && !threadIdx.x) {
            atomicAdd(totals, 1ull);
            atomicAdd(totals + 1, 1ull);
        }
        return;
    }
    const uint32_t row = blockIdx.y, lane = threadIdx.x % 32u;
    const uint32_t k = blockIdx.x * 8u + threadIdx.x / 32u;
    const bool direct_live = k < desc->d_topk_counts[row], ref_live = k < counts[row];
    if (!direct_live && !ref_live) return;
    const uint32_t i = row * KIMI_IDX_KEEP + k;
    const uint32_t slot = direct_live ? desc->d_topk_slots[i] : CTX_V6_INVALID_SLOT;
    const uint32_t ref = ref_live ? remap[i] : CTX_V6_INVALID_SLOT;
    bool bad = direct_live != ref_live;
    if (slot & CTX_V6_STAGED_BIT) bad |= slot != ref;
    else if (slot >= desc->committed_kv_len || ref >= meta[0]) bad = true;
    else {
        const auto* a = reinterpret_cast<const uint32_t*>(desc->d_kv_base + uint64_t(slot) * 576u);
        const auto* b = reinterpret_cast<const uint32_t*>(gathered + uint64_t(ref) * 576u);
        for (uint32_t j = lane; j < 288u; j += 32u) bad |= a[j] != b[j];
    }
    const bool mismatch = __any_sync(0xffffffffu, bad);
    if (!lane) {
        atomicAdd(totals, 1ull);
        if (mismatch) atomicAdd(totals + 1, 1ull);
    }
}
void KimiEngine::check_mirror_selection(uint32_t layer, uint32_t first, uint32_t rows, cudaStream_t st) {
    auto& ba = batch_arena;
    const size_t offset = size_t(first) * KIMI_IDX_KEEP;
    mirror_compare<<<dim3(KIMI_IDX_KEEP / 8u, rows), 256, 0, st>>>(
        ba.d_batch_gath_descs + layer * SCHED_MAX_SEQS, ba.uu_remap_slots + offset, ba.uu_row_out_cnts + first,
        ba.uu_meta, ba.gathered_kv, ba.mirror + layer * ba.mirror_layer_elems(),
        ba.dsa_glb_slots + offset, ba.dsa_glb_counts + first, ba.d_step_meta, first, ba.mirror_counts);
}
#endif

#if KIMI_MLA_LOCAL_MIRROR
void KimiEngine::patch_copy_wave(uint32_t layer, uint32_t first, uint32_t n, uint32_t total, bool direct) {
    auto& ba = batch_arena;
    const auto* slots = direct ? ba.dsa_glb_slots : ba.uu_remap_slots;
    const auto* counts = direct ? ba.dsa_glb_counts : ba.uu_row_out_cnts;
    patch_batch_gath_subslice_kernel<<<1, 32, 0, stream_main>>>(ba.d_batch_gath_descs + layer * SCHED_MAX_SEQS,
        slots + size_t(first) * KIMI_IDX_KEEP, counts + first, n, total,
        direct ? ba.mirror + layer * ba.mirror_layer_elems() : nullptr, ba.d_step_meta);
}

// Keep the original sub-slice width, staged row numbers and split-K scratch of the batched verifier.
KimiFastStatus KimiEngine::attend_copy_mirror(uint32_t layer, uint32_t rows, const __nv_bfloat16* base,
                                             uint64_t stride, uint32_t max_pages, uint32_t owner_bound) {
    auto& ba = batch_arena;
    auto* desc = ba.d_batch_gath_descs + layer * SCHED_MAX_SEQS;
    for (uint32_t first = 0; first < rows; first += CTX_V6_MAX_TREE_M) {
        const uint32_t n = std::min(rows - first, uint32_t(CTX_V6_MAX_TREE_M));
        patch_copy_wave(layer, first, n, rows, true);
#if KIMI_MLA_LOCAL_MIRROR_CHECK
        launch_uu_and_compact_kv(base, stride, max_pages, first, n, first,
                                 ba.dsa_glb_slots + size_t(first) * KIMI_IDX_KEEP, ba.dsa_glb_counts + first,
                                 ba.d_kda_st, std::min(n * KIMI_IDX_KEEP, owner_bound), false, ba.gathered_kv, stream_main);
        check_mirror_selection(layer, first, n, stream_main);
#endif
        const size_t head_offset = size_t(first) * KIMI_HEADS_TP6;
        auto rc =
#if defined(KIMI_TURBO_MLA_TC) && KIMI_TURBO_MLA_TC
            turbo_mla_tc()
                ? ctx_v6_mla_attend_gathered_batched_tc(desc, ba.d_row_seq_map + first, 1u, n, KIMI_IDX_KEEP,
                      &mla_scratch, ba.mla_q_abs + head_offset * 512u, ba.mla_q_pe + head_offset * 64u,
                      ba.mla_out + head_offset * 512u, stream_main)
                :
#endif
            ctx_v6_mla_attend_gathered_batched_with_layout(CTX_V6_DESC_KEYS_ALIGNED16,
                  desc, ba.d_row_seq_map + first, 1u, n, KIMI_IDX_KEEP,
                  &mla_scratch, ba.mla_q_abs + head_offset * 512u, ba.mla_q_pe + head_offset * 64u,
                  ba.mla_out + head_offset * 512u, stream_main);
        if (rc != KIMI_FAST_OK) return rc;
    }
    return KIMI_FAST_OK;
}
#endif

namespace {
#if KIMI_C1_RESIDUAL_FUSED_CHECK
// The next use of this slot on main follows the check. Peers must finish that next
// exchange before they can send again into this parity bank.
__global__ void residual_check_sum_kernel(CommV5DevMem mem, uint32_t slot, __nv_bfloat16* sum) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t seq = *kimi_comm_v5::ptr_decode_slot_seq(mem, slot);
    float acc = 0.0f;
    for (uint32_t r = 0; r < mem.ranks; ++r) {
        const uint8_t* src = r == mem.rank ? kimi_comm_v5::decode_send_ptr(mem, slot, seq)
                                           : shkv_comm::shkv_recv_ptr(mem, slot, seq & 1u, r);
        acc += __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(src)[i]);
    }
    sum[i] = __float2bfloat16_rn(acc);
}

__global__ void residual_check_compare_kernel(const __nv_bfloat16* got, const __nv_bfloat16* ref,
                                               unsigned long long* mismatches) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int bad = __ballot_sync(0xffffffffu, __bfloat16_as_ushort(got[i]) != __bfloat16_as_ushort(ref[i]));
    if ((threadIdx.x & 31u) == 0u && bad) atomicAdd(mismatches, static_cast<unsigned long long>(__popc(bad)));
}
static_assert(KIMI_HIDDEN % 256u == 0u);
#endif
#if KIMI_LONGCTX_CTRL_SLIM_CHECK
__global__ void ctrl_check_keys(longctx::DsaOutput out, longctx::DsaOutput ref, uint32_t send,
                                longctx::CheckCounts* counters) {
    const uint32_t row = blockIdx.x;
    const uint32_t base = row * KIMI_IDX_KEEP;
    unsigned bad = threadIdx.x == 0 && out.counts[row] != ref.counts[row];
    for (uint32_t j = threadIdx.x; j < send; j += blockDim.x) {
        const uint32_t i = base + j;
        bad += (__float_as_uint(out.scores[i]) != __float_as_uint(ref.scores[i]) ||
                out.pos[i] != ref.pos[i] || out.slots[i] != ref.slots[i]);
    }
    if (bad) atomicAdd(&counters->key_mismatches, (unsigned long long)bad);
    if (!threadIdx.x) atomicAdd(&counters->keys, (unsigned long long)send);
}

__global__ void ctrl_check_kv(const uint32_t* meta, const uint32_t* miss_meta, const uint32_t* row_of_u,
                              const __nv_bfloat16* out, const __nv_bfloat16* ref, uint32_t pool_lo,
                              longctx::CheckCounts* counters) {
    const bool pool = miss_meta && !miss_meta[rkv::kMetaIdentity];
    for (uint32_t u = blockIdx.x; u < meta[0]; u += gridDim.x) {
        const uint32_t row = pool ? row_of_u[u] : u;
        bool bad = pool && (row < pool_lo || row - pool_lo >= rkv::kPoolRows);
        for (uint32_t j = threadIdx.x; !bad && j < rkv::kRowBytes / 4; j += blockDim.x) {
            bad = reinterpret_cast<const uint32_t*>(out)[uint64_t(row) * (rkv::kRowBytes / 4) + j] !=
                  reinterpret_cast<const uint32_t*>(ref)[uint64_t(u) * (rkv::kRowBytes / 4) + j];
        }
        const int diffs = __syncthreads_count(bad);
        if (!threadIdx.x && diffs) atomicAdd(&counters->row_mismatches, 1ull);
    }
    if (!blockIdx.x && !threadIdx.x) atomicAdd(&counters->rows, (unsigned long long)meta[0]);
}
#endif

struct C1ShardedPass {
    KimiEngine& e;
    uint32_t sid;
    const KimiStepState& eff_state;
    bool with_head;
    bool scratch_already_synced;
#if KIMI_SHORT_SUFFIX_DECODE_PASS
    bool short_suffix = false;
#else
    static constexpr bool short_suffix = false;
#endif
    ProfileAcc* prof = nullptr;  // set after construction (aggregate order differs with KIMI_SHORT_SUFFIX_DECODE_PASS)
    BatchExecArena& ba = e.batch_arena;
    cudaStream_t st = e.stream_main;
    ProfileStages stages{nullptr, st};
    const uint32_t M = eff_state.active_rows;
    const uint32_t kv_len = eff_state.kv_len;
    const uint32_t max_groups = std::min<uint32_t>(256u, M * KIMI_TOP_K);
    const uint32_t kv_world = e.cfg.world_size;
    const uint32_t kv_rank  = e.cfg.rank;
#if KIMI_MLA_RANK_PARTIAL_LSE
    const bool rank_partial = e.uses_rank_partial_lse(M);
#endif
    const uint32_t include_staged = (kv_rank == 0u) ? 1u : 0u;
    const uint32_t n_mla_total = uint32_t(e.ctx_pools.size());
    const uint32_t max_local_kv_pages = sched_v7_get_gpu_kv_pages_allocated(e.sched);
    __nv_bfloat16* dsa_slab = sched_v7_get_dsa_kv_slab(e.sched);
    C1OwnerCounts owners{};
    const bool     is_gumbel   = (e.sampling_temp > 0.0f);
    const uint32_t pf_cap      = DECODE_L2_PREFETCH_BYTES;
    const bool     opt_tap_ov  = !short_suffix && e.dspark_tap_overlap_active_for_pass(with_head);
    const bool     fc_sharded  = opt_tap_ov && e.dspark_fc_tp6_sharded();
    const uint32_t fc_off  = fc_sharded ? dspark_fc_tp6_offset(e.cfg.rank) : 0u;
    const uint32_t fc_cnt  = fc_sharded ? dspark_fc_tp6_count(e.cfg.rank) : KIMI_HIDDEN;
    const uint8_t* w_fc_sl = opt_tap_ov ? e.dspark.fc_w_rows(fc_off) : nullptr;
    const uint8_t* s_fc_sl = opt_tap_ov ? e.dspark.fc_s_rows(fc_off) : nullptr;
    uint32_t dsa_send_k{};
#if KIMI_REMOTE_KV_CACHE
    bool rkv_on = false;
#endif

#if KIMI_MLA_LOCAL_MIRROR
    bool mirror_on = false;
#endif
    KimiFastStatus prepare() {

        const uint32_t n_lp = (kv_len + SCHED_PAGE_TOKENS - 1u) >> SCHED_PAGE_SHIFT;
        // Rank-uniform barrier decision: NEVER let rank-local arena/scratch state trigger a one-sided barrier!
        const bool need_prep_ctrl_sync = !scratch_already_synced;
        bool     scr_grew         = false;
        int32_t  prep_rc          = dsa_slab ? KIMI_BATCH_OK : KIMI_BATCH_ERR_INVALID_ARG;
        uint32_t est_own_pages    = (n_lp + kv_world - 1u) / kv_world + 2u;
        uint32_t blks_bkt         = kimi::dsa_blks_bucket(est_own_pages + 1u);
        uint32_t need_keys_cap    = blks_bkt * SCHED_PAGE_TOKENS;
        const uint32_t need_scr_rows = std::max<uint32_t>(M, CTX_V6_MAX_TREE_M);

        if (need_prep_ctrl_sync) {
            if (!e.ensure_batch_arena_ready(false)) {
                prep_rc = KIMI_BATCH_ERR_OOM;
            }
        } else if (!e.batch_arena.initialized || !e.batch_arena_ptrs_bound) {
            std::fprintf(stderr,
                         "[kimi_fast r%u] run_dynamic_ctx_v6_sharded_pass: cold batch_arena on synced fast path\n",
                         kv_rank);
            prep_rc = KIMI_BATCH_ERR_STATE;
        }

        if (prep_rc == KIMI_BATCH_OK && n_lp > e.batch_arena.max_lpt_pages) {
            prep_rc = KIMI_BATCH_ERR_INVALID_ARG;
        }

        uint32_t required_pages = n_lp;
#if KIMI_MLA_RANK_PARTIAL_LSE
        // The scheduler reserved the verify rows before this pass. Validate the destination
        // pages as well, including a new page when the tree crosses a boundary.
        if (rank_partial) required_pages = (kv_len + M + SCHED_PAGE_TOKENS - 1u) >> SCHED_PAGE_SHIFT;
#endif
        if (prep_rc == KIMI_BATCH_OK) {
            if (required_pages > 0u) {
                if (e.batch_arena.tmp_pages_buf.size() < n_lp + 2u) {
                    e.batch_arena.tmp_pages_buf.resize(n_lp + 2u);
                }
                uint32_t np = 0u;
                if (sched_v7_get_seq_pages_host(e.sched, sid, e.batch_arena.tmp_pages_buf.data(), n_lp + 2u, &np) != SCHED_OK ||
                    np < required_pages) {
                    std::fprintf(stderr,
                                 "[kimi_fast r%u] run_dynamic_ctx_v6_sharded_pass: incomplete page map for sid=%u (np=%u < n_lp=%u kv_len=%u)\n",
                                 kv_rank, sid, np, required_pages, kv_len);
                    prep_rc = KIMI_BATCH_ERR_STATE;
                } else {
                    // Peak owned pages & exact tokens across ALL ranks so bounds/buckets stay rank-identical.
                    bool invalid_page = false;
                    for (uint32_t i = 0u; i < required_pages; i++) {
                        uint32_t gp = e.batch_arena.tmp_pages_buf[i];
                        if (gp == SCHED_INVALID_SLOT
#if KIMI_MLA_RANK_PARTIAL_LSE
                            || (rank_partial && (gp >= 0x80000000u ||
                                sched_page_local_index(gp, kv_world) >= max_local_kv_pages))
#endif
                        ) {
                            std::fprintf(stderr,
                                         "[kimi_fast r%u] run_dynamic_ctx_v6_sharded_pass: invalid page slot at lp=%u/%u for sid=%u\n",
                                         kv_rank, i, n_lp, sid);
                            invalid_page = true;
                            break;
                        }
#if KIMI_MLA_RANK_PARTIAL_LSE
                        if (i >= n_lp) continue;  // reserved, still empty
#endif
                        owners.add(gp, i, kv_len, kv_world);
                    }
                    if (invalid_page) {
                        prep_rc = KIMI_BATCH_ERR_STATE;
                    }
                }
            }
        }

        if (prep_rc == KIMI_BATCH_OK) {
            est_own_pages = std::max<uint32_t>(owners.peak_pages, (n_lp + kv_world - 1u) / kv_world + 2u);
            blks_bkt = kimi::dsa_blks_bucket(est_own_pages + 1u);
            need_keys_cap = blks_bkt * SCHED_PAGE_TOKENS;
            const uint32_t prev_synced_cap  = get_synced_dsa_scr_cap(&e.batch_arena);
            const uint32_t prev_synced_rows = get_synced_dsa_scr_rows(&e.batch_arena);
            if (need_prep_ctrl_sync) {
                scr_grew = e.batch_arena.needs_dsa_score_scratch_realloc(need_keys_cap, need_scr_rows) ||
                           (need_keys_cap > prev_synced_cap) ||
                           (need_scr_rows > prev_synced_rows);
                if (scr_grew) {
                    e.invalidate_batch_decode_graphs();
                }
                if (!e.batch_arena.ensure_dsa_score_scratch(need_keys_cap, need_scr_rows, nullptr, st) ||
                    e.batch_arena.dsa_scr_cap < (est_own_pages + 1u) * SCHED_PAGE_TOKENS) {
                    prep_rc = KIMI_BATCH_ERR_OOM;
                }
            } else {
                // Fast path: scratch was already agreed by caller; NEVER reallocate or invalidate graphs locally!
                if (e.batch_arena.dsa_scr_ptr == nullptr ||
                    e.batch_arena.dsa_scr_cap < need_keys_cap ||
                    e.batch_arena.dsa_scr_rows < M ||
                    (!short_suffix && (prev_synced_cap < need_keys_cap || prev_synced_rows < M))) {
                    std::fprintf(stderr,
                                 "[kimi_fast r%u] run_dynamic_ctx_v6_sharded_pass: unsynced DSA scratch on fast path "
                                 "(need=%u/%u local=%u/%u synced=%u/%u)\n",
                                 kv_rank, need_keys_cap, M,
                                 e.batch_arena.dsa_scr_cap, e.batch_arena.dsa_scr_rows,
                                 prev_synced_cap, prev_synced_rows);
                    prep_rc = KIMI_BATCH_ERR_STATE;
                }
            }
        }

        if (e.has_ctrl && need_prep_ctrl_sync) {
            prep_rc = e.sync_ctrl_status(prep_rc);
        }
        if (prep_rc != KIMI_BATCH_OK) {
            if (need_prep_ctrl_sync) {
                e.invalidate_batch_decode_graphs();
                reset_synced_dsa_scr(&e.batch_arena);
            }
            if (prep_rc == KIMI_BATCH_ERR_OOM) return KIMI_FAST_ERR_OOM;
            if (prep_rc == KIMI_BATCH_ERR_INVALID_ARG) return KIMI_FAST_ERR_INVALID_ARG;
            if (prep_rc == KIMI_BATCH_ERR_STATE) return KIMI_FAST_ERR_CUDA;
            return KIMI_FAST_ERR_RDMA;
        }
        if (need_prep_ctrl_sync) {
            note_synced_dsa_scr(&e.batch_arena, need_keys_cap, need_scr_rows);
        }

        // Event-gated host upload: depths + C1 BatchStepGpuMeta (runs outside graph on every step!)
        if (!e.wait_h2d_pinned()) return KIMI_FAST_ERR_CUDA;
        for (uint32_t i = 0u; i < M; i++) {
            int32_t p = eff_state.tree_parent[i];
            e.h_pinned_depths[i] = (p >= 0 && uint32_t(p) < i) ? (e.h_pinned_depths[p] + 1u) : 0u;
        }
        if (cudaMemcpyAsync(e.d_node_depths, e.h_pinned_depths, M * sizeof(uint32_t), cudaMemcpyHostToDevice, st) != cudaSuccess ||
            !e.mark_h2d_pinned(st)) {
            return KIMI_FAST_ERR_CUDA;
        }

        if (!ba.wait_h2d_dma()) return KIMI_FAST_ERR_CUDA;
        auto& meta = ba.h_staging->meta;
        std::memset(&meta, 0, sizeof(meta));
        meta.num_seqs       = 1u;
        meta.total_rows     = M;
        meta.kv_world       = kv_world;
        meta.kv_rank        = kv_rank;
        meta.include_staged = include_staged;
        meta.n_mla_total    = n_mla_total;
        meta.max_lpt_pages  = ba.max_lpt_pages;
        meta.dsa_needed_any = 1u;
        meta.uu_num_rows    = M;
        meta.max_b_stride   = BatchExecArena::MAX_B;
        meta.uu_unique_cap  = CTX_V6_MAX_TREE_M * KIMI_IDX_KEEP;
#if KIMI_REMOTE_KV_CACHE
        // prepare() can be the call that allocated and bound the pool.
        rkv_on = n_mla_total > 0u && ba.rkv.layers >= n_mla_total;
        if (rkv_on) {
            meta.uu_unique_cap = ba.rkv.rows_total;  // the remap may point into the pool rows
            meta.c1_kv_epoch   = e.c1_pass_state.pass_epoch(sid);
        }
#endif
        meta.b_cap          = M;
        meta.s_cap          = 1u;
        meta.seq_id[0]      = sid;
        meta.row_start[0]   = 0u;
        meta.row_count[0]   = M;
        meta.prev_pos[0]    = kv_len;
        meta.n_lp[0]        = n_lp;
        meta.need_dsa_seq[0]= 1u;
        if (cudaMemcpyAsync(ba.d_step_meta, &meta, sizeof(meta), cudaMemcpyHostToDevice, st) != cudaSuccess ||
            !ba.mark_h2d_dma(st)) {
            return KIMI_FAST_ERR_CUDA;
        }
        return KIMI_FAST_OK;
    }

    KimiFastStatus attention(const LoadedLayer& L, uint32_t& kda_idx, uint32_t& mla_idx,
                             bool in_graph, uint32_t dsa_blks_arg, uint32_t own_upper_arg) {
        if (!L.is_mla) {
            Fp8Seg segs[6] = {
                {L.w_qkvg,                         L.s_qkvg,                         e.qkvg_out,                2048u},
                {L.w_qkvg + 2048ull * 7168ull,     L.s_qkvg + 2048ull * 224ull,      e.qkvg_out + 16u * 2048u,  2048u},
                {L.w_qkvg + 4096ull * 7168ull,     L.s_qkvg + 4096ull * 224ull,      e.qkvg_out + 32u * 2048u,  2048u},
                {L.w_qkvg + 6144ull * 7168ull,     L.s_qkvg + 6144ull * 224ull,      e.qkvg_out + 48u * 2048u,  2048u},
                {L.w_fa,                           L.s_fa,                           e.fa_out,                  128u},
                {L.w_b,                            L.s_b,                            e.b_out,                   16u},
            };
            launch_mxfp8_gemv_multi(e.norm_fp8, e.norm_sc, segs, 6u, KIMI_HIDDEN, e.d_state, M, nullptr, st, e.weights_v7_repacked);
#if KIMI_L2_PF_WIDE && KIMI_L2_PF_WIDE_CHECK
            e.check_attn_projection(e.norm_fp8, e.norm_sc, segs, 6u, e.d_state, M, st);
#endif
            launch_act_quant_bf16_to_mxfp8(e.fa_out, e.fa_fp8, e.fa_sc, M, 128u, e.d_state, st);
            Fp8Seg fb_seg = {L.w_fb, L.s_fb, e.fb_out, 2048u};
            launch_mxfp8_gemv_multi(e.fa_fp8, e.fa_sc, &fb_seg, 1u, 128u, e.d_state, M, nullptr, st, e.weights_v7_repacked);

            stages.cut(ProfileAcc::B_KDA_DENSE);
            __nv_bfloat16* ch = e.conv_hist[kda_idx];
            launch_kda_tree_log_decode(
                e.qkvg_out, e.qkvg_out + 16u * 2048u, e.qkvg_out + 32u * 2048u, e.qkvg_out + 48u * 2048u,
                e.fb_out, e.b_out, L.conv_q, L.conv_k, L.conv_v, L.dt_bias, L.a_log, L.o_norm,
                ch, ch + 3u * 2048u, ch + 6u * 2048u,
                e.kda_states[kda_idx], e.kda_tree_logs[kda_idx], e.conv_tree_hist[kda_idx], e.kda_y_f32,
                e.attn_out, e.attn_fp8, e.attn_sc, e.d_state, M, st);
            kda_idx++;
        } else {
            auto& pool = e.ctx_pools[mla_idx];
            // Fuse q_a, kv_a, g, dsa_wk, AND dsa_w into ONE multi-segment MXFP8 GEMV!
            Fp8Seg mla_in[5];
            uint32_t n_in = 0u;
            mla_in[n_in++] = {L.w_qa,  L.s_qa,  e.mla_qa_out,  1536u};
            mla_in[n_in++] = {L.w_kva, L.s_kva, e.mla_kva_out, 576u};
            mla_in[n_in++] = {L.w_g,   L.s_g,   e.qkvg_out,    2048u};
            if (L.w_idx_wk) mla_in[n_in++] = {L.w_idx_wk, L.s_idx_wk, e.dsa_k_out, 128u};
            if (L.w_idx_w)  mla_in[n_in++] = {L.w_idx_w,  L.s_idx_w,  e.dsa_w_out, 32u};
#if KIMI_MOE_DOWN_PIPELINED
            if (!e.mla_input(e.norm_fp8, e.norm_sc, mla_in, n_in, e.d_state, M, st, in_graph)) return KIMI_FAST_ERR_CUDA;
#else
            launch_mxfp8_gemv_multi(e.norm_fp8, e.norm_sc, mla_in, n_in, KIMI_HIDDEN, e.d_state, M, nullptr, st, e.weights_v7_repacked);
#endif
#if KIMI_L2_PF_WIDE && KIMI_L2_PF_WIDE_CHECK
            e.check_attn_projection(e.norm_fp8, e.norm_sc, mla_in, n_in, e.d_state, M, st);
#endif
            launch_rms_norm_quant(e.mla_qa_out, L.q_norm, nullptr, e.mla_qr_fp8, e.mla_qr_sc, 1536u, e.d_state, M, st);
            Fp8Seg q_segs[2] = {
                {L.w_qb,     L.s_qb,     e.mla_qb_out, 3072u},
                {L.w_idx_wq, L.s_idx_wq, e.dsa_q_out,  4096u},
            };
            launch_mxfp8_gemv_multi(e.mla_qr_fp8, e.mla_qr_sc, q_segs, L.w_idx_wq ? 2u : 1u, 1536u, e.d_state, M, nullptr, st, e.weights_v7_repacked);
            stages.cut(ProfileAcc::B_MLA_DENSE);
            launch_mla_absorb_q(e.mla_qb_out, L.kv_b_bf16, e.mla_q_nope, e.mla_q_rope, e.d_state, M, st, L.wuk_stride_rows);

            KimiFastStatus rc = ctx_v6_mla_stage_kv(&pool, e.mla_kva_out, L.kv_norm, M, st);
            if (rc != KIMI_FAST_OK) return rc;
            if (L.w_idx_wk && L.idx_knorm_w && L.idx_knorm_b) {
                rc = ctx_v6_dsa_stage_keys(&pool, e.dsa_k_out, L.idx_knorm_w, L.idx_knorm_b, M, st);
                if (rc != KIMI_FAST_OK) return rc;
            }

            const __nv_bfloat16* mla_base = nullptr;
            uint64_t page_stride = 0ull;
            if (sched_v7_get_mla_layer_view(e.sched, mla_idx, &mla_base, &page_stride) != SCHED_OK) {
                return KIMI_FAST_ERR_INVALID_ARG;
            }
            const __nv_bfloat16* dsa_layer_base = dsa_slab + uint64_t(mla_idx) * SCHED_PAGE_TOKENS * KIMI_IDX_DIM;
            const uint64_t dsa_page_stride = uint64_t(n_mla_total) * SCHED_PAGE_TOKENS * KIMI_IDX_DIM;

            CtxV6BatchDsaSeqDesc* d_dd = ba.d_batch_dsa_descs + uint64_t(mla_idx) * SCHED_MAX_SEQS;

#if defined(KIMI_TURBO_DSA_TC) && KIMI_TURBO_DSA_TC
            if (e.turbo_dsa_tc()) {
                rc = ctx_v6_dsa_select_topk_strided_batched_tc(
                    dsa_layer_base, dsa_page_stride, max_local_kv_pages,
                    d_dd, ba.d_row_seq_map, 1u, M, dsa_blks_arg,
                    e.dsa_q_out, e.dsa_w_out, nullptr, KIMI_IDX_KEEP,
                    ba.dsa_scr_scores, ba.dsa_scr_pos, ba.dsa_scr_slots, ba.dsa_scr_cap,
                    ba.dsa_hist, ba.dsa_meta,
                    ba.dsa_loc_slots, ba.dsa_loc_pos, ba.dsa_loc_scores, ba.dsa_loc_counts, st);
            } else
#endif
            rc = ctx_v6_dsa_select_topk_strided_batched(
                dsa_layer_base, dsa_page_stride, max_local_kv_pages,
                d_dd, ba.d_row_seq_map, 1u, M, dsa_blks_arg,
                e.dsa_q_out, e.dsa_w_out, nullptr, KIMI_IDX_KEEP,
                ba.dsa_scr_scores, ba.dsa_scr_pos, ba.dsa_scr_slots, ba.dsa_scr_cap,
                ba.dsa_hist, ba.dsa_meta,
                ba.dsa_loc_slots, ba.dsa_loc_pos, ba.dsa_loc_scores, ba.dsa_loc_counts, st);
            if (rc != KIMI_FAST_OK) return rc;

#if KIMI_LONGCTX_CTRL_SLIM
            gather_dsa_keys(d_dd);
#else
            launch_comm_v5_dsa_topk_allgather_capped(
                e.comm_mem, ba.dsa_loc_scores, ba.dsa_loc_pos, ba.dsa_loc_slots, ba.dsa_loc_counts,
                M, KIMI_IDX_KEEP, dsa_send_k,
                ba.dsa_rk_scores, ba.dsa_rk_pos, ba.dsa_rk_slots, ba.dsa_rk_counts,
                COMM_V5_SLOT_AUX, st);
#endif
            rc = ctx_v6_dsa_merge_ranks_topk(
                ba.dsa_rk_scores, ba.dsa_rk_pos, ba.dsa_rk_slots, ba.dsa_rk_counts,
                M, kv_world, KIMI_IDX_KEEP,
                ba.dsa_glb_slots, ba.dsa_glb_pos, ba.dsa_glb_scores, ba.dsa_glb_counts, st);
            if (rc != KIMI_FAST_OK) return rc;

#if KIMI_MLA_RANK_PARTIAL_LSE
            if (!rank_partial || KIMI_REMOTE_KV_CACHE_CHECK)
#endif
            {
                rc = launch_union_kv(mla_base, page_stride, mla_idx, own_upper_arg, in_graph);
                if (rc != KIMI_FAST_OK) return rc;
            }
#if KIMI_MLA_RANK_PARTIAL_LSE && KIMI_UU_OVERLAP_PROBE
            else {
                e.launch_uu_union(0u, M, 0u, ba.dsa_glb_slots, ba.dsa_glb_counts, nullptr, st, nullptr);
            }
#endif
#if KIMI_LONGCTX_CTRL_SLIM_CHECK
            // No KV gather runs inside the KIMI_MLA_LOCAL_MIRROR window or on the KIMI_MLA_RANK_PARTIAL_LSE path
            // (except its KV-cache check build), so only the DSA records are checked there.
            bool kv_gathered = true;
#if KIMI_MLA_LOCAL_MIRROR
            kv_gathered = kv_gathered && !mirror_on;
#endif
#if KIMI_MLA_RANK_PARTIAL_LSE
            kv_gathered = kv_gathered && (!rank_partial || KIMI_REMOTE_KV_CACHE_CHECK);
#endif
            if ((e.longctx_mode & longctx::check_bit) && kv_gathered)
                check_gather(mla_base, page_stride, mla_idx, own_upper_arg);
#endif
#if KIMI_UU_OVERLAP_PROBE
            uu_probe_copy(ba, kv_rank, mla_idx, M, st);
#endif
            rc = e.attend_c1_selected_mla(mla_base, page_stride, mla_idx, M, st);
            if (rc != KIMI_FAST_OK) return rc;

            if (L.wuv_packed) {
                kimi_v5::launch_mla_unabsorb_v_coalesced(
                    e.mla_out_lat, L.wuv_packed, e.qkvg_out, e.attn_out, e.attn_fp8, e.attn_sc, M, st);
            } else {
                launch_mla_unabsorb_v_gate_quant(e.mla_out_lat, L.kv_b_bf16, e.qkvg_out,
                                                 e.attn_out, e.attn_fp8, e.attn_sc, e.d_state, M, st);
            }
            mla_idx++;
        }
        return KIMI_FAST_OK;
    }

#if KIMI_LONGCTX_CTRL_SLIM
    void gather_dsa_keys(const CtxV6BatchDsaSeqDesc* desc) {
        longctx::DsaOutput out{ba.dsa_rk_scores, ba.dsa_rk_pos, ba.dsa_rk_slots, ba.dsa_rk_counts};
        longctx::gather_dsa(e.comm_mem, ba.dsa_loc_scores, ba.dsa_loc_pos, ba.dsa_loc_slots, ba.dsa_loc_counts,
                            M, KIMI_IDX_KEEP, dsa_send_k, out, (e.longctx_mode & longctx::slim_bit) ? desc : nullptr, st);
#if KIMI_LONGCTX_CTRL_SLIM_CHECK
        if (!(e.longctx_mode & longctx::check_bit)) return;
        // C=1 uses at most 16 of the arena's 64 rows. Replay into the next M disjoint rows.
        static_assert(2u * CTX_V6_MAX_TREE_M <= BatchExecArena::MAX_B);
        const uint32_t n = M * kv_world;
        const uint32_t off = n * KIMI_IDX_KEEP;
        longctx::DsaOutput ref{out.scores + off, out.pos + off, out.slots + off, out.counts + n};
        longctx::gather_dsa(e.comm_mem, ba.dsa_loc_scores, ba.dsa_loc_pos, ba.dsa_loc_slots, ba.dsa_loc_counts,
                            M, KIMI_IDX_KEEP, dsa_send_k, ref, nullptr, st);
        ctrl_check_keys<<<n, 256, 0, st>>>(out, ref, dsa_send_k, ba.ctrl_counts);
#endif
    }
#endif
#if KIMI_LONGCTX_CTRL_SLIM_CHECK
    void check_gather(const __nv_bfloat16* slab, uint64_t stride, uint32_t layer, uint32_t upper) {
        longctx::KvGather ref{slab, stride, max_local_kv_pages, ba.uu_unique_keys, ba.uu_owner_offs,
                              ba.uu_owner_cnts, ba.uu_meta, nullptr, ba.ctrl_ref};
        longctx::gather_kv(e.comm_mem, ref, upper, false, st);
        const uint32_t* miss_meta = nullptr;
        const uint32_t* row_of_u = nullptr;
#if KIMI_REMOTE_KV_CACHE
        if (rkv_on) { miss_meta = ba.rkv.miss_meta; row_of_u = ba.rkv.row_of_u; }
#endif
        ctrl_check_kv<<<128, 256, 0, st>>>(ba.uu_meta, miss_meta, row_of_u, ba.gathered_kv, ba.ctrl_ref,
                                            rkv::kUniqueRows + layer * rkv::kPoolRows, ba.ctrl_counts);
    }
#endif

    // Union of the rows' selections and the gather of its KV rows; with the KV cache only the misses travel.
    KimiFastStatus launch_union_kv(const __nv_bfloat16* mla_base, uint64_t page_stride, uint32_t mla_idx,
                                   uint32_t own_upper, bool in_graph) {
#if KIMI_MLA_LOCAL_MIRROR
        if (mirror_on) {
#if KIMI_MLA_LOCAL_MIRROR_CHECK
            e.launch_uu_and_compact_kv(mla_base, page_stride, max_local_kv_pages, 0u, M, 0u, ba.dsa_glb_slots,
                                       ba.dsa_glb_counts, nullptr, own_upper, in_graph, ba.gathered_kv, st);
            e.check_mirror_selection(mla_idx, 0u, M, st);
#elif KIMI_UU_OVERLAP_PROBE
            e.launch_uu_union(0u, M, 0u, ba.dsa_glb_slots, ba.dsa_glb_counts, nullptr, st, nullptr);
#endif
#if !KIMI_REMOTE_KV_CACHE_CHECK
            return KIMI_FAST_OK;
#endif
        }
#endif
#if KIMI_REMOTE_KV_CACHE
        if (rkv_on) {
            return (e.launch_uu_delta_kv(mla_base, page_stride, max_local_kv_pages, M, ba.dsa_glb_slots,
                                         ba.dsa_glb_counts, own_upper, mla_idx, st) == cudaSuccess)
                ? KIMI_FAST_OK : KIMI_FAST_ERR_CUDA;
        }
#endif
#if KIMI_LONGCTX_CTRL_SLIM
        e.launch_uu_union(0u, M, 0u, ba.dsa_glb_slots, ba.dsa_glb_counts, nullptr, st, nullptr);
        longctx::KvGather full{mla_base, page_stride, max_local_kv_pages, ba.uu_unique_keys, ba.uu_owner_offs,
                               ba.uu_owner_cnts, ba.uu_meta, nullptr, ba.gathered_kv};
        longctx::gather_kv(e.comm_mem, full, own_upper, e.longctx_mode & longctx::slim_bit, st);
#else
        e.launch_uu_and_compact_kv(
            mla_base, page_stride, max_local_kv_pages,
            0u, M, 0u, ba.dsa_glb_slots, ba.dsa_glb_counts, nullptr,
            own_upper, in_graph, ba.gathered_kv, st);
#endif
        return KIMI_FAST_OK;
    }

    // BF16 all-reduce of proj_out added into the residual prefix (c_attn and the dense-FFN c_ms).
    void reduce_residual(__nv_bfloat16* prefix_ptr, uint32_t slot, const void* pf, uint32_t pf_b) {
#if KIMI_C1_RESIDUAL_FUSED_CHECK
        latch_launch_error(cudaMemcpyAsync(ba.ar_out, prefix_ptr, size_t(M) * KIMI_HIDDEN * sizeof(*prefix_ptr),
                                           cudaMemcpyDeviceToDevice, st));
#endif
        c1_reduce_residual<kC1Fusion.residual>(e.comm_mem, e.proj_out, prefix_ptr, e.ar_out,
                                               e.d_state, M, slot, pf, pf_b, st);
#if KIMI_C1_RESIDUAL_FUSED_CHECK
        const uint32_t blocks = M * (KIMI_HIDDEN / 256u);
        residual_check_sum_kernel<<<blocks, 256, 0, st>>>(e.comm_mem, slot, e.ar_out);
        launch_add_residual_bf16(ba.ar_out, e.ar_out, nullptr, KIMI_HIDDEN, e.d_state, M, st);
        residual_check_compare_kernel<<<blocks, 256, 0, st>>>(prefix_ptr, ba.ar_out, e.residual_mismatches);
        latch_launch_error(cudaPeekAtLastError());
#endif
    }

    KimiFastStatus record(bool in_graph, uint32_t dsa_blks_arg, uint32_t own_upper_arg) {
        stages = ProfileStages{in_graph ? nullptr : prof, st};
        e.build_c1_sharded_descs(&e.d_state->ancestor_mask[0], n_mla_total, st
#if KIMI_MLA_LOCAL_MIRROR
                                 , mirror_on ? ba.mirror : nullptr
#endif
                                 );

        stages.cut(ProfileAcc::B_OTHER);
        if (e.embed_buf.ptr) {
            launch_embed_gather(static_cast<const __nv_bfloat16*>(e.embed_buf.ptr),
                                e.attn_bank[0], e.d_state, nullptr, M, st);
        }

        stages.cut(ProfileAcc::B_EMBED);
        uint32_t kda_idx = 0u, mla_idx = 0u, bank_cnt = 0u;
        for (uint32_t l = 0u; l < e.num_layers; l++) {
            const LoadedLayer& L = e.layers[l];
            const bool writes = ((l % KIMI_ATTN_RES_BLOCK) == 0u);
            const void* pf_next_attn   = nullptr;
            uint32_t    pf_next_attn_b = 0u;
#if KIMI_L2_PF_WIDE
            e.next_decode_window(l, with_head, M, pf_next_attn, pf_next_attn_b);
#else
            e.next_attn_prefetch(l, with_head, pf_cap, pf_next_attn, pf_next_attn_b);
#endif

            AttnResPtrs ap_attn{};
            ap_attn.num_cands = bank_cnt + 1u;
            for (uint32_t b = 0u; b < ap_attn.num_cands; b++) ap_attn.cands[b] = e.attn_bank[b];
            if (writes && bank_cnt < KIMI_MAX_BANK) {
                bank_cnt++;
                cudaMemsetAsync(e.attn_bank[bank_cnt], 0, uint64_t(M) * KIMI_HIDDEN * 2ull, st);
            }
            if (launch_attn_res_norm(ap_attn, L.attn_res_norm, L.attn_res_proj, L.input_ln,
                                     e.norm_bf16, e.norm_fp8, e.norm_sc, e.d_state, M, st) != cudaSuccess) {
                return KIMI_FAST_ERR_CUDA;
            }
            stages.cut(ProfileAcc::B_ATTN_RES);
            __nv_bfloat16* prefix_ptr = e.attn_bank[bank_cnt];

            auto rc = attention(L, kda_idx, mla_idx, in_graph, dsa_blks_arg, own_upper_arg);
            if (rc != KIMI_FAST_OK) return rc;

            stages.cut(L.is_mla ? ProfileAcc::B_MLA_ATTN : ProfileAcc::B_KDA_CORE);
            Fp8Seg oseg = {L.w_o, L.s_o, e.proj_out, KIMI_HIDDEN};
            launch_mxfp8_gemv_multi(e.attn_fp8, e.attn_sc, &oseg, 1u, 2048u, e.d_state, M, nullptr, st, e.weights_v7_repacked);
            stages.cut(ProfileAcc::B_O_PROJ);
            {
                const void* pf_next = nullptr;
                uint32_t    pf_b    = 0u;
                e.post_attn_prefetch(L, pf_cap, pf_next, pf_b);
                reduce_residual(prefix_ptr, COMM_V5_SLOT_ATTN_AR, pf_b ? pf_next : nullptr, pf_b);
            }

            stages.cut(ProfileAcc::B_COMM_ATTN);
            AttnResPtrs ap_mlp{};
            ap_mlp.num_cands = bank_cnt + 1u;
            for (uint32_t b = 0u; b < ap_mlp.num_cands; b++) ap_mlp.cands[b] = e.attn_bank[b];
            if (launch_attn_res_norm(ap_mlp, L.mlp_res_norm, L.mlp_res_proj, L.post_attn_ln,
                                     e.norm_bf16, e.norm_fp8, e.norm_sc, e.d_state, M, st) != cudaSuccess) {
                return KIMI_FAST_ERR_CUDA;
            }

            stages.cut(ProfileAcc::B_ATTN_RES);
            if (L.is_dense_ffn) {
                Fp8Seg ffn_segs[2] = {
                    {L.w_dense_gate, L.s_dense_gate, e.dense_gate, 5632u},
                    {L.w_dense_up,   L.s_dense_up,   e.dense_up,   5632u},
                };
                launch_mxfp8_gemv_multi(e.norm_fp8, e.norm_sc, ffn_segs, 2u, KIMI_HIDDEN, e.d_state, M, nullptr, st, e.weights_v7_repacked);
                launch_situ_quant(e.dense_gate, e.dense_up, e.dense_fp8, e.dense_sc, 5632u, e.d_state, M, st);
                Fp8Seg dn_seg = {L.w_dense_down, L.s_dense_down, e.proj_out, KIMI_HIDDEN};
                launch_mxfp8_gemv_multi(e.dense_fp8, e.dense_sc, &dn_seg, 1u, 5632u, e.d_state, M, nullptr, st, e.weights_v7_repacked);
                stages.cut(ProfileAcc::B_DENSE_FFN);
                reduce_residual(prefix_ptr, COMM_V5_SLOT_MOE_SHARED_AR,
                                pf_next_attn_b ? pf_next_attn : nullptr, pf_next_attn_b);
                stages.cut(ProfileAcc::B_COMM_MS);
            } else {
                if (e.tp6_sharded_moe_dense) {
                    cudaEventRecord(e.ev_split, st);
                    cudaStreamWaitEvent(e.stream_side, e.ev_split, 0);
                    launch_router_bf16_local_topk16(e.norm_bf16, L.w_router, L.router_bias,
                                                    L.router_offset, L.router_count,
                                                    e.router_local_cands, e.router_scr, e.d_state, M, e.stream_side);
                    cudaEventRecord(e.ev_join, e.stream_side);
                    Fp8Seg dp_seg = {L.w_down_proj, L.s_down_proj, e.down_lat_local, L.down_count};
                    launch_mxfp8_gemv_multi(e.norm_fp8, e.norm_sc, &dp_seg, 1u, KIMI_HIDDEN, e.d_state, M, nullptr, st, e.weights_v7_repacked);
                    cudaStreamWaitEvent(st, e.ev_join, 0);
                    stages.cut(ProfileAcc::B_RTR_DOWN);
                    const uint32_t pf_sh_b = (L.shared_gate_k2 && pf_cap > 0u)
                        ? std::min<uint32_t>(pf_cap, KIMI_BATCH_SH_K2_PREFETCH_BYTES) : 0u;
                    kimi_comm_v5_down_router_ag_fused_pf(
                        &e.comm_mem, &e.dr_desc, e.down_lat_local,
                        reinterpret_cast<const CommV5RouterCand*>(e.router_local_cands),
                        e.down_lat, nullptr, nullptr, e.topk_gates, e.topk_ids,
                        M, COMM_V5_SLOT_DOWN_ROUTER_AG,
                        pf_sh_b ? static_cast<const void*>(L.shared_gate_k2) : nullptr, pf_sh_b, st);
                    stages.cut(ProfileAcc::B_COMM_DR);
                } else {
                    launch_router_bf16_topk16(e.norm_bf16, L.w_router, L.router_bias,
                                              e.topk_ids, e.topk_gates, e.router_scr, e.d_state, M, st);
                    Fp8Seg dp_seg = {L.w_down_proj, L.s_down_proj, e.down_lat, KIMI_ROUTED_HIDDEN};
                    launch_mxfp8_gemv_multi(e.norm_fp8, e.norm_sc, &dp_seg, 1u, KIMI_HIDDEN, e.d_state, M, nullptr, st, e.weights_v7_repacked);
                    stages.cut(ProfileAcc::B_RTR_DOWN);
                }

                // Only full fusion lets the routed collective fold the top-16 partials.
#if KIMI_MOE_DOWN_PIPELINED
                if (!e.record_moe_ffn_tail(L, l, st, M, max_groups, prefix_ptr, pf_next_attn, pf_next_attn_b, stages.prof,
                                           stages.prev, kC1Fusion, in_graph)) return KIMI_FAST_ERR_CUDA;
#else
                e.record_moe_ffn_tail(L, l, st, M, max_groups, prefix_ptr, pf_next_attn, pf_next_attn_b, stages.prof,
                                      stages.prev, kC1Fusion);
#endif
            }

            if (e.has_dspark_loaded()) {
                uint32_t layer_1b = l + 1u;
                for (uint32_t ti = 0u; ti < 5u; ti++) {
                    if (layer_1b == e.dspark_tap_layer(ti)) {
                        if (opt_tap_ov) {
                            // Incremental side-stream overlap of DSpark tap w_fc slices across target layers
                            // {76, 80, 84, 88, 92} (design inspired by kindlingai/tessera PR #2367 by mmastrac).
                            // fc_tap_q is reused per tap: the previous tap's k-slice must have read it first.
                            if (ti) cudaStreamWaitEvent(st, e.ev_tap_join, 0);
                            dspark_tree_quant_single_tap_state(
                                prefix_ptr, e.dspark_fc_tap_q, e.dspark_fc_tap_s, e.d_state, M, st);
                            cudaEventRecord(e.ev_tap_split, st);
                            cudaStreamWaitEvent(e.stream_side, e.ev_tap_split, 0);
                            dspark_fc_kslice_fn(e.dspark)(
                                e.dspark_fc_tap_q, e.dspark_fc_tap_s, w_fc_sl, s_fc_sl,
                                e.dspark_fc_acc_f32,
                                fc_sharded ? e.dspark_fc_local_bf16 : e.dspark_ctx_all_bf16,
                                e.d_state, M, fc_cnt, ti, e.stream_side);
                            cudaEventRecord(e.ev_tap_join, e.stream_side);
                        } else {
                            cudaMemcpyAsync(e.dspark_taps + uint64_t(ti) * 16ull * KIMI_HIDDEN,
                                            prefix_ptr, uint64_t(M) * KIMI_HIDDEN * 2ull,
                                            cudaMemcpyDeviceToDevice, st);
                        }
                    }
                }
                stages.cut(ProfileAcc::B_OTHER);
            }
        }

        if (with_head && e.w_lm_head && e.final_norm) {
            if (opt_tap_ov && fc_sharded) {
                // Overlap fc_allgather (COMM_V5_SLOT_AUX) on stream_side with final_norm + lm_head + argmax
                // (design inspired by kindlingai/tessera PR #2367 by mmastrac).
                cudaEventRecord(e.ev_tap_split, st);
                cudaStreamWaitEvent(e.stream_side, e.ev_tap_split, 0);
                launch_comm_v5_up_allgather_add_residual_f32(
                    e.comm_mem, e.dspark_fc_local_bf16, fc_cnt, nullptr, e.dspark_ctx_all_bf16,
                    e.d_state, M, COMM_V5_SLOT_AUX, e.stream_side, 3);
            }
            if (opt_tap_ov) {
                cudaEventRecord(e.ev_tap_join, e.stream_side);
            }
            AttnResPtrs ap_out{};
            ap_out.num_cands = bank_cnt + 1u;
            for (uint32_t b = 0u; b < ap_out.num_cands; b++) ap_out.cands[b] = e.attn_bank[b];
            if (launch_attn_res_norm(ap_out, e.out_res_norm, e.out_res_proj, e.final_norm,
                                     e.norm_bf16, e.norm_fp8, e.norm_sc, e.d_state, M, st) != cudaSuccess) {
                return KIMI_FAST_ERR_CUDA;
            }
            Fp8Seg lm_seg = {e.w_lm_head, e.s_lm_head, e.logits_local, e.vocab_count};
            launch_mxfp8_gemv_multi(e.norm_fp8, e.norm_sc, &lm_seg, 1u, KIMI_HIDDEN, e.d_state, M, nullptr, st);
            if (!is_gumbel) {
                launch_vocab_local_argmax(e.logits_local, e.vocab_offset, e.vocab_count,
                                          e.argmax_val, e.argmax_id, e.d_state, M, st);
                if (!in_graph) {
                    const cudaError_t err = attn_res_take_launch_error();
                    if (err != cudaSuccess) {
                        latch_launch_error(err);
                        abort_step(e, KIMI_BATCH_ERR_CUDA);
                        if (opt_tap_ov) {
                            (void)cudaStreamSynchronize(e.stream_side);
                        }
                        (void)cudaStreamSynchronize(st);
                        return KIMI_FAST_ERR_CUDA;
                    }
                }
                launch_comm_v5_argmax_allgather(e.comm_mem, e.argmax_val, e.argmax_id,
                                                e.d_state, M, e.d_out_tokens, COMM_V5_SLOT_ARGMAX_AG, st);
            }
            if (opt_tap_ov) {
                cudaStreamWaitEvent(st, e.ev_tap_join, 0);
            }
            stages.cut(ProfileAcc::B_LM_HEAD);
        }
        return KIMI_FAST_OK;
    }

    KimiFastStatus launch() {
        const uint32_t synced_scr_cap  = get_synced_dsa_scr_cap(&ba);
        const uint32_t synced_scr_rows = get_synced_dsa_scr_rows(&ba);
        const uint32_t raw_dsa_blks    = owners.peak_pages + 1u;
        const uint32_t dsa_blks_graph  = std::min<uint32_t>(
            ((synced_scr_cap > 0u) ? synced_scr_cap : ba.dsa_scr_cap) >> SCHED_PAGE_SHIFT,
            c1_dsa_blks_bucket(raw_dsa_blks));
        const uint32_t dsa_blks_eager  = raw_dsa_blks;
        const uint32_t dsa_send_k_raw  = std::min<uint32_t>(
            KIMI_IDX_KEEP, std::max<uint32_t>(1u, owners.peak_tokens + M));
        dsa_send_k = dsa_send_k_bucket(dsa_send_k_raw);
        const uint32_t tight_own_upper = std::min<uint32_t>(
            M * KIMI_IDX_KEEP, std::max<uint32_t>(1u, owners.peak_tokens));
#if KIMI_SHORT_SUFFIX_DECODE_PASS
        if (short_suffix) {
            const auto rc = record(false, dsa_blks_eager, tight_own_upper);
            return rc == KIMI_FAST_OK ? launched() : rc;
        }
#endif
        const uint32_t max_own_bkt     = owners.graph_bound(M);
        {
            KimiEngine::BatchGraphKey key{};
            key.s_cap        = 1u;
            key.b_cap        = M;
            key.any_dsa      = 1u;
            key.sharded_mode = KIMI_C1_GRAPH_KEY_BIT |
                               2u | 4u |
                               (with_head ? 8u : 0u) |
                               (is_gumbel ? 16u : 0u) |
                               (opt_tap_ov ? 32u : 0u) |
                               (fc_sharded ? 64u : 0u);
            key.max_blks_bkt = dsa_blks_graph;
            key.max_eff_bkt  = dsa_send_k;
            key.max_own_bkt  = max_own_bkt;
            key.dsa_scr_cap  = (synced_scr_cap  > 0u) ? synced_scr_cap  : ba.dsa_scr_cap;
            key.dsa_scr_rows = (synced_scr_rows > 0u) ? synced_scr_rows : ba.dsa_scr_rows;
            key.flags_bits   = 1u |
                               2u |
                               ((uint32_t(e.opt_decode_split_shared) & 3u) << 2u) |
                               16u |
                               32u |
                               (e.tp6_sharded_moe_dense ? 64u : 0u) |
                               (e.has_dspark_loaded() ? 128u : 0u);
#if KIMI_REMOTE_KV_CACHE
            if (rkv_on) key.flags_bits |= 1u << 12u;  // the graph runs the KV cache kernels
#endif

#if KIMI_MLA_LOCAL_MIRROR
            if (mirror_on) {
                key.flags_bits |= 1u << 13u;
#if KIMI_MLA_MIRROR_COMPACT
                if (ba.mirror_cap > mla_mirror::base_capacity) key.flags_bits |= 1u << 14u;
#endif
#if !KIMI_MLA_LOCAL_MIRROR_CHECK && !KIMI_REMOTE_KV_CACHE_CHECK
                key.max_own_bkt = 0u;
#endif
            }
#endif
            KimiEngine::BatchDecodeGraphEntry* launch_match = nullptr;
            for (auto& ge : e.batch_graphs) {
                if (ge.key == key) { launch_match = &ge; break; }
            }
            if (launch_match) {
                launch_match->last_use = ++e.batch_graph_tick;
                return submit(launch_match->exec, dsa_blks_graph, max_own_bkt, true);
            }

#if KIMI_TREE_DEEP_CHAIN
            if (e.deep_verify) {
                const auto rc = record(false, dsa_blks_eager, tight_own_upper);
                return rc == KIMI_FAST_OK ? launched() : rc;
            }
#endif
            // Cold capture (all ranks agree deterministically on !launch_match -> sync capture status!)
            KimiEngine::BatchDecodeGraphEntry cold{};
            cold.key = key;
            cold.last_use = ++e.batch_graph_tick;
            int32_t cap_rc = KIMI_BATCH_OK;
            const size_t c1_cap = (kRawGraphCacheLegacy != 0)
                ? ((e.sharded_kv && e.kv_pool_tokens >= 2097152u) ? 3u : 4u)
                : KIMI_C1_GRAPH_CACHE_CAP;
            reserve_batch_graphs(e);
            // Evict before instantiating so a full cache peaks at cap executables. Every rank reaches this miss
            // with the same cache; if the capture then fails, every rank returns the error with the same victim
            // gone and nothing inserted.
            if (kRawGraphCacheLegacy == 0) evict_batch_graphs_for_capture(e, true, c1_cap);
            const bool log_cap  = graph_capture_logged(e.c1_graph_stats.captures + 1u);
            const int64_t free0 = log_cap ? device_free_bytes() : -1;
            const auto cap_t0   = std::chrono::steady_clock::now();
            size_t cap_nodes    = 0u;
            if (cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed) != cudaSuccess) {
                cap_rc = KIMI_BATCH_ERR_CUDA;
            } else {
                KimiFastStatus body_rc = record(true, dsa_blks_graph, max_own_bkt);
                // A launch failure the recorder could not see (latched, e.g. a --turbo W4/W6 GEMV) must not be cached.
                if (body_rc == KIMI_FAST_OK && attn_res_take_launch_error() != cudaSuccess) body_rc = KIMI_FAST_ERR_CUDA;
                if (cudaStreamEndCapture(st, &cold.graph) != cudaSuccess ||
                    body_rc != KIMI_FAST_OK ||
                    cudaGraphInstantiate(&cold.exec, cold.graph, KIMI_GRAPH_INSTANTIATE_FLAGS) != cudaSuccess) {
                    if (cold.exec)  { cudaGraphExecDestroy(cold.exec); cold.exec = nullptr; }
                    if (cold.graph) { cudaGraphDestroy(cold.graph);    cold.graph = nullptr; }
                    cap_rc = KIMI_BATCH_ERR_CUDA;
                } else {
                    if (log_cap) cap_nodes = graph_node_count(cold.graph);
                    if (cold.graph) { cudaGraphDestroy(cold.graph); cold.graph = nullptr; }
                }
            }
            const uint64_t cap_us = uint64_t(std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - cap_t0).count());
            const int64_t free1 = log_cap ? device_free_bytes() : -1;
            if (e.has_ctrl) {
                cap_rc = e.sync_ctrl_status(cap_rc);
            }
            if (cap_rc != KIMI_BATCH_OK) {
                if (cold.exec) cudaGraphExecDestroy(cold.exec);
                return KIMI_FAST_ERR_CUDA;
            }

            if (kRawGraphCacheLegacy != 0) evict_batch_graphs_for_capture(e, true, c1_cap);
            e.batch_graphs.push_back(cold);
            e.c1_graph_stats.captures++;
            e.c1_graph_stats.capture_us += cap_us;
            if (log_cap) log_graph_capture(e, "c1", e.c1_graph_stats, key, cap_nodes, cap_us, free0, free1);
            return submit(e.batch_graphs.back().exec, dsa_blks_graph, max_own_bkt, false);
        }

        const uint32_t eager_own_upper = tight_own_upper;
        return record(false, dsa_blks_eager, eager_own_upper);
    }

    KimiFastStatus submit(cudaGraphExec_t exec, uint32_t blks, uint32_t own, bool hit) {
        KimiFastStatus rc = KIMI_FAST_OK;
        if (prof) {
            rc = record(false, blks, own);
            if (attn_res_take_launch_error() != cudaSuccess) rc = KIMI_FAST_ERR_CUDA;
        } else if (cudaGraphLaunch(exec, st) != cudaSuccess) {
            rc = KIMI_FAST_ERR_CUDA;
        } else if (hit) {
            ++e.c1_graph_stats.replays;
        }
        if (rc == KIMI_FAST_OK) return launched();
        return abort_step(e, rc);
    }

    // The pass is queued: its rows are staged in every pool (and the KV cache state moved on with it).
    KimiFastStatus launched() {
        for (auto& pool : e.ctx_pools) {
            pool.staged_mla_count = M;
            pool.staged_dsa_count = M;
            pool.staged_count     = M;
        }
#if KIMI_REMOTE_KV_CACHE
        if (rkv_on) e.c1_pass_state.pass_launched();
#endif
#if KIMI_MLA_RANK_PARTIAL_LSE
        if (rank_partial) e.c1_pass_state.launched = true;
#endif
        return KIMI_FAST_OK;
    }

};
}  // namespace

#if KIMI_MLA_LOCAL_MIRROR_CHECK
KimiFastStatus KimiEngine::mirror_report(bool release) {
    auto& ba = batch_arena;
    if (!ba.mirror_wanted) return KIMI_FAST_OK;
    // A side-stream append audit shares the AUX slot with the next forward.
    if (!wait_pending_side_commit(stream_main, true)) {
        return abort_step(*this, KIMI_FAST_ERR_CUDA);
    }
    if (!release) {
        ++ba.mirror_passes;
        if (ba.mirror_passes != 1 && ba.mirror_passes % rkv::kCheckReportEvery != 0) return KIMI_FAST_OK;
    }
    // Each rank supplies its own two words, leaving all other words neutral for bitwise AND.
    unsigned long long local[KIMI_TP_RANKS][2], all[KIMI_TP_RANKS][2];
    std::memset(local, 0xff, sizeof(local));
    if (cudaStreamSynchronize(stream_main) != cudaSuccess ||
        cudaMemcpy(local[cfg.rank], ba.mirror_counts, sizeof(local[0]), cudaMemcpyDeviceToHost) != cudaSuccess) {
        return abort_step(*this, KIMI_FAST_ERR_CUDA);
    }
    // In-process ranks have independent counters and no host control transport.
    if (!has_ctrl) return local[cfg.rank][1] ? abort_step(*this, KIMI_FAST_ERR_CUDA) : KIMI_FAST_OK;
    if (!kimi_comm_v5_ctrl_allreduce_and_bytes(comm, reinterpret_cast<const uint8_t*>(local),
                                               reinterpret_cast<uint8_t*>(all), sizeof(all))) return abort_step(*this, KIMI_FAST_ERR_RDMA);
    unsigned long long entries = 0, bad = 0;
    for (uint32_t r = 0; r < cfg.world_size; ++r) {
        entries += all[r][0];
        bad += all[r][1];
    }
    if (cfg.rank == 0) std::fprintf(stderr, "[mla-mirror-check] %s passes=%llu entries=%llu mismatches=%llu\n",
                                    release ? "release" : "pass", (unsigned long long)ba.mirror_passes, entries, bad);
    return bad ? abort_step(*this, KIMI_FAST_ERR_CUDA) : KIMI_FAST_OK;
}
#endif

#if KIMI_REMOTE_KV_CACHE_CHECK
// Check build: waits for the stream and prints the cumulative counters after the first pass, every kCheckReportEvery
// passes, whenever a mismatch count changed, and when `force` is set (sequence release). A pass whose counters cannot
// be read fails like a failed launch: the mesh is stopped so that no rank serves on unchecked.
KimiFastStatus KimiEngine::rkv_check_report(const char* why, bool force) {
    static unsigned long long passes = 0ull, last_bad = ~0ull;
    const rkv::ArenaView& c = batch_arena.rkv;
    rkv::CheckCounters h{};
    if (c.check == nullptr || cudaStreamSynchronize(stream_main) != cudaSuccess ||
        cudaMemcpy(&h, c.check, sizeof(h), cudaMemcpyDeviceToHost) != cudaSuccess) {
        std::fprintf(stderr, "[rkv-check] r%u %s: counters unavailable, failing the step\n", cfg.rank, why);
        return abort_step(*this, KIMI_FAST_ERR_CUDA);
    }
    if (!force) passes++;
    const unsigned long long bad = h.row_mismatches + h.entry_mismatches;
    if (!force && passes != 1ull && bad == last_bad && (passes % rkv::kCheckReportEvery) != 0ull) {
        return KIMI_FAST_OK;
    }
    std::fprintf(stderr,
                 "[rkv-check] r%u %s passes=%llu layer_plans=%llu entries=%llu entry_mismatches=%llu rows=%llu "
                 "row_mismatches=%llu hit_rows=%llu gathered_rows=%llu (%.1f%% of union rows) identity_layers=%llu "
                 "injected=%llu",
                 cfg.rank, why, passes, h.layer_plans, h.entries, h.entry_mismatches, h.rows, h.row_mismatches,
                 h.hit_rows, h.gathered_rows, h.rows ? 100.0 * double(h.gathered_rows) / double(h.rows) : 0.0,
                 h.identity, h.injected);
    if (h.row_mismatches != 0ull) {
        std::fprintf(stderr, " first: layer=%u row=%u key=0x%llx", h.first_layer, h.first_row, h.first_key);
    }
    std::fprintf(stderr, "\n");
    last_bad = bad;
    return KIMI_FAST_OK;
}
#endif

#if KIMI_KDA_LINEAR_FAST_CHECK
bool kda_linear_check_read_decode(unsigned long long* out);   // src/kernels_kda_mla.cu
bool kda_linear_check_read_batched(unsigned long long* out);  // sched_v7/batched_kda_swap.cu
#endif

#if KIMI_UNION_BITMAP_CHECK || KIMI_KDA_LINEAR_FAST_CHECK
// Check builds: one "[ubm-check]" and / or "[kda-linear-check]" line after the first step, every 64 steps, whenever
// a mismatch count changed and when `force` is set (sequence release). Counters that cannot be read fail the step
// like a failed launch: the mesh is stopped so that no rank serves on unchecked.
KimiFastStatus KimiEngine::decode_check_report(const char* why, bool force) {
    static unsigned long long steps = 0ull, last_bad = ~0ull;
    bool ok = cudaStreamSynchronize(stream_main) == cudaSuccess;
    unsigned long long bad = 0ull;
#if KIMI_UNION_BITMAP_CHECK
    const ubm::State& u = batch_arena.uu_bm;
    ubm::CheckCounters h{};
    uint32_t bad_keys = 0u;
    if (ok && u.check != nullptr) {
        ok = cudaMemcpy(&h, u.check, sizeof(h), cudaMemcpyDeviceToHost) == cudaSuccess &&
             cudaMemcpy(&bad_keys, u.v.bad, sizeof(bad_keys), cudaMemcpyDeviceToHost) == cudaSuccess;
    }
    bad += h.mismatches + bad_keys;
#endif
#if KIMI_KDA_LINEAR_FAST_CHECK
    unsigned long long kd[4] = {}, kb[4] = {};
    ok = ok && kda_linear_check_read_decode(kd) && kda_linear_check_read_batched(kb);
    bad += kd[2] + kb[2];
#endif
    if (!ok) {
        std::fprintf(stderr, "[decode-check] r%u %s: counters unavailable, failing the step\n", cfg.rank, why);
        return abort_step(*this, KIMI_FAST_ERR_CUDA);
    }
    if (!force) steps++;
    if (!force && steps != 1ull && bad == last_bad && (steps % 64ull) != 0ull) return KIMI_FAST_OK;
#if KIMI_UNION_BITMAP_CHECK
    std::fprintf(stderr,
                 "[ubm-check] r%u %s steps=%llu bitmap=%s unions=%llu keys=%llu entries=%llu mismatches=%llu "
                 "bad_keys=%u first_what=%u first_index=%u\n",
                 cfg.rank, why, steps, u.check != nullptr ? "on" : "off", h.unions, h.keys, h.entries,
                 h.mismatches, bad_keys, h.first_what, h.first_index);
#endif
#if KIMI_KDA_LINEAR_FAST_CHECK
    std::fprintf(stderr,
                 "[kda-linear-check] r%u %s steps=%llu schedules=%llu chains=%llu mismatches=%llu "
                 "(decode %llu/%llu/%llu, batched %llu/%llu/%llu)\n",
                 cfg.rank, why, steps, kd[0] + kb[0], kd[1] + kb[1], kd[2] + kb[2],
                 kd[0], kd[1], kd[2], kb[0], kb[1], kb[2]);
#endif
    last_bad = bad;
    return KIMI_FAST_OK;
}
#endif

#if KIMI_C1_RESIDUAL_FUSED_CHECK
KimiFastStatus KimiEngine::residual_check_report(bool release) {
    if (!release) ++residual_check_passes;
    if (!release && residual_check_passes != 1 && residual_check_passes % 64 != 0) return KIMI_FAST_OK;
    if (cudaMemcpyAsync(h_residual_mismatches, residual_mismatches, sizeof(*h_residual_mismatches),
                        cudaMemcpyDeviceToHost, stream_main) != cudaSuccess ||
        cudaStreamSynchronize(stream_main) != cudaSuccess) {
        return abort_step(*this, KIMI_FAST_ERR_CUDA);
    }
    const auto bad = *h_residual_mismatches;
    if (cfg.rank == 0u || bad != 0) {
        std::fprintf(stderr, "[residual-check] r%u %s passes=%llu mismatches=%llu\n",
                     cfg.rank, release ? "release" : "pass", residual_check_passes, bad);
    }
    return KIMI_FAST_OK;
}
#endif

#if KIMI_LONGCTX_CTRL_SLIM_CHECK
KimiFastStatus KimiEngine::ctrl_check_report(bool release) {
    auto& ba = batch_arena;
    if (!(longctx_mode & longctx::check_bit) || !ba.ctrl_counts) return KIMI_FAST_OK;
    if (!release && ++ba.ctrl_passes != 1 && ba.ctrl_passes % rkv::kCheckReportEvery) return KIMI_FAST_OK;
    longctx::CheckCounts h{};
    if (cudaStreamSynchronize(stream_main) != cudaSuccess ||
        cudaMemcpy(&h, ba.ctrl_counts, sizeof(h), cudaMemcpyDeviceToHost) != cudaSuccess) {
        return abort_step(*this, KIMI_FAST_ERR_CUDA);
    }
    if (has_ctrl) {
        // Each rank supplies one lane of the AND exchange. Ones leave the other ranks' lanes intact.
        longctx::CheckCounts local[COMM_V5_MAX_RANKS], all[COMM_V5_MAX_RANKS];
        std::memset(local, 0xff, sizeof(local));
        local[cfg.rank] = h;
        if (!kimi_comm_v5_ctrl_allreduce_and_bytes(comm, reinterpret_cast<uint8_t*>(local),
                reinterpret_cast<uint8_t*>(all), cfg.world_size * sizeof(h))) return abort_step(*this, KIMI_FAST_ERR_RDMA);
        h = {};
        for (uint32_t r = 0; r < cfg.world_size; ++r) {
            h.keys += all[r].keys;
            h.rows += all[r].rows;
            h.key_mismatches += all[r].key_mismatches;
            h.row_mismatches += all[r].row_mismatches;
        }
    }
    if (cfg.rank != 0u) return KIMI_FAST_OK;
    std::fprintf(stderr, "[longctx-check] %s passes=%llu keys=%llu key_mismatches=%llu rows=%llu row_mismatches=%llu\n",
                 release ? "release" : "pass", (unsigned long long)ba.ctrl_passes, h.keys, h.key_mismatches,
                 h.rows, h.row_mismatches);
    return KIMI_FAST_OK;
}
#endif

#if KIMI_SHORT_SUFFIX_DECODE_PASS
KimiFastStatus run_short_suffix_pass(KimiEngine& e, const KimiStepState& state, bool with_head) {
#if KIMI_MLA_MIRROR_COMPACT
    if (e.batch_arena.mirror_state.retire_before_step(state.seq_id)) e.release_mirror_hi();
#endif
    C1ShardedPass pass{e, state.seq_id, state, with_head, true, true};
    auto rc = e.wait_pending_side_commit(e.stream_main) ? KIMI_FAST_OK : KIMI_FAST_ERR_CUDA;
    if (rc == KIMI_FAST_OK && e.pending_dspark_taps) {
        rc = e.pending_dspark_taps <= state.kv_len
            ? e.flush_pending_dspark_taps(state.kv_len - e.pending_dspark_taps, e.stream_main)
            : KIMI_FAST_ERR_INVALID_ARG;
    }
    if (rc == KIMI_FAST_OK) rc = e.upload_step_state(state) ? pass.prepare() : KIMI_FAST_ERR_CUDA;
    if (rc != KIMI_FAST_OK) return abort_step(e, rc);
    if (e.has_ctrl) rc = static_cast<KimiFastStatus>(e.sync_ctrl_status(rc));
    if (rc == KIMI_FAST_OK) rc = pass.launch();
#if KIMI_REMOTE_KV_CACHE_CHECK
    if (rc == KIMI_FAST_OK) rc = e.rkv_check_report("suffix", false);
#endif
    return rc == KIMI_FAST_OK ? rc : abort_step(e, rc);
}
#endif

KimiFastStatus run_dynamic_ctx_v6_sharded_pass_ex(
    KimiEngine* eng, uint32_t sid, const KimiStepState& eff_state, bool with_head,
    bool scratch_already_synced, ProfileAcc* prof)
{
    if (!eng || !eng->sched || !eng->rdma_enabled || eng->ctx_pools.empty()) {
        return eng ? abort_step(*eng, KIMI_FAST_ERR_INVALID_ARG) : KIMI_FAST_ERR_INVALID_ARG;
    }
    C1ShardedPass pass{*eng, sid, eff_state, with_head, scratch_already_synced};
    pass.prof = prof;
#if KIMI_UU_OVERLAP_PROBE
    uu_probe_reserve(*eng, uint32_t(eng->ctx_pools.size()));
#endif
#if KIMI_MLA_LOCAL_MIRROR
    pass.mirror_on = eng->mirror_active(sid, eff_state.kv_len);
    if (!pass.mirror_on) {
        eng->batch_arena.mirror_state.len = 0u;
#if KIMI_MLA_MIRROR_COMPACT
        if (eng->batch_arena.needs_mirror_hi_release()) eng->release_mirror_hi();
#endif
    }
#endif
    auto rc = pass.prepare();
#if KIMI_MLA_MIRROR_COMPACT
    if (pass.mirror_on && eff_state.kv_len > mla_mirror::base_capacity && !eng->batch_arena.mirror_hi)
        rc = eng->agree_mirror_preparation(rc);
#endif
    if (rc != KIMI_FAST_OK) return abort_step(*eng, rc);
#if KIMI_MLA_LOCAL_MIRROR
    if (pass.mirror_on) {
        rc = eng->prepare_mirror(eff_state.kv_len);
#if KIMI_MLA_MIRROR_COMPACT
        if (rc == KIMI_FAST_ERR_OOM) {
            // Unanimous lazy Tier-1 OOM fallback: keep decoding losslessly via the RKV delta cache.
            pass.mirror_on = false;
            eng->batch_arena.mirror_state.len = 0u;
            rc = KIMI_FAST_OK;
        }
#endif
    }
    if (rc != KIMI_FAST_OK) return abort_step(*eng, rc);
#endif
    rc = pass.launch();
#if KIMI_C1_RESIDUAL_FUSED_CHECK
    if (rc == KIMI_FAST_OK) rc = eng->residual_check_report(false);
#endif
#if KIMI_LONGCTX_CTRL_SLIM_CHECK
    if (rc == KIMI_FAST_OK) rc = eng->ctrl_check_report(false);
#endif
#if KIMI_UU_OVERLAP_PROBE
    if (rc == KIMI_FAST_OK) uu_probe_observe(*eng, sid, eff_state, eng->stream_main);
#endif
#if KIMI_REMOTE_KV_CACHE_CHECK
    // Every check build reports, whatever other measurement is compiled in.
    if (rc == KIMI_FAST_OK) rc = eng->rkv_check_report("pass", false);
#endif
    return rc == KIMI_FAST_OK ? rc : abort_step(*eng, rc);
}

KimiFastStatus KimiEngine::run_dynamic_ctx_v6_sharded_pass(uint32_t sid, const KimiStepState& eff_state, bool with_head) {
    return run_dynamic_ctx_v6_sharded_pass_ex(this, sid, eff_state, with_head, false, nullptr);
}

namespace {

// Hard row cap on a drafted tree: the tree reaching the scheduler is the longest topologically
// valid prefix of at most `rows` nodes (parents precede children, so a prefix stays ancestor-closed).
void clamp_tree_rows(DSparkDraftTree& t, uint32_t rows) {
    uint32_t n = std::min<uint32_t>(std::min<uint32_t>(t.num_nodes, rows), DSPARK_MAX_TREE_NODES);
    if (n > 0u && t.parents[0] != -1) n = 0u;
    for (uint32_t k = 1u; k < n; k++) {
        if (t.parents[k] < 0 || uint32_t(t.parents[k]) >= k) { n = k; break; }
    }
    if (n == t.num_nodes) return;
    t.num_nodes = n;
    float expected = 0.0f;
    for (uint32_t k = 1u; k < n; k++) expected += t.path_prob[k];
    t.expected_accepted = expected;
}

struct BatchDraftInputs {
    uint32_t seq_tree_nodes[SCHED_MAX_SEQS] = {};
    const int32_t*  seq_parents_ptrs[SCHED_MAX_SEQS] = {};
    const uint32_t* seq_tokens_ptrs[SCHED_MAX_SEQS]  = {};
    int32_t  root_parent = -1;
    uint32_t dec_toks[SCHED_MAX_SEQS] = {};
    uint32_t pf_cap;
    bool     dspark_synced_stream = false;
};

struct BatchKvGeometry {
    uint32_t max_dsa_keys_cap = 0u;
    uint32_t max_seq_blks = 1u;
    uint32_t max_dsa_send_k_raw = 0u;
    uint32_t batch_rk_tok_upper[8] = {};
};

struct BatchCommit {
    uint32_t seq_emitted_toks[SCHED_MAX_SEQS][SCHED_MAX_BATCH_ROWS] = {};
    uint32_t seq_emitted_cnt[SCHED_MAX_SEQS]  = {};
    uint32_t seq_drafted_cnt[SCHED_MAX_SEQS]  = {};
    uint32_t seq_acc_draft[SCHED_MAX_SEQS]    = {};

    SchedSeqCommitReq commits[SCHED_MAX_SEQS] = {};
};

// Host state for one scheduler step. Graph entries retain only arena/device addresses.
struct BatchStep {
    KimiEngine& engine;
    const uint32_t* active_seqs;
    uint32_t n_active;
    KimiBatchSeqResult* out_results;
    BatchExecArena& ba = engine.batch_arena;
    BatchHostStaging* staging{};
    using clk = std::chrono::steady_clock;

    cudaStream_t st{};
    bool want_batch_spec_init{};
    ProfileAcc* prof{};
    bool prof_step{};
    clk::time_point tv_start{};
    bool det_pre_sync{};
    uint32_t copy_count[SCHED_MAX_SEQS]{};
    uint32_t copy_tokens[SCHED_MAX_BATCH_ROWS]{};
    bool copy_step{};
#if KIMI_MLA_LOCAL_MIRROR
    bool copy_mirror{};
#endif
    uint32_t n_dec = 0u, n_pf = 0u;
    bool batch_spec_ready{};
    DSparkDraftTree batch_trees[DSPARK_MULTI_KV_SLOTS] = {};
    int32_t seq_tree_idx[SCHED_MAX_SEQS]{};
    uint32_t seq_sam_mask[SCHED_MAX_SEQS]{};  // SAM-only nodes of each sequence's tree (kBatchSamDraft)
    bool det_plan_sync{};
    BatchedStepDescriptor batch{};
    SchedStatus bst{};

    uint32_t B{};
    uint32_t S{};
    bool has_tree_spec{};
#if KIMI_TURBO_DECODE_DYNK
    bool dynk_armed[SCHED_MAX_SEQS]{};
    bool dynk_staged{};
#endif
#if KIMI_TURBO_BATCH_EDV
    bool edv_batch{};                           // the MoE layers launch the batched EDV filter (stage_edv_segments)
    bool edv_seq_armed[SCHED_MAX_SEQS]{};       // per batch slice: its draft rows are EDV-filtered this step
#endif
    bool sample_affinity{};
    uint32_t kv_world{};
    uint32_t kv_rank{};
    uint32_t include_staged{};
    uint32_t n_mla_total{};
    uint32_t max_local_kv_pages{};
    __nv_bfloat16* dsa_slab{};
    int32_t prep_rc{};
    uint32_t n_pf_writes{};
    uint32_t seq_prev_pos[SCHED_MAX_SEQS] = {};
    bool any_seq_needs_dsa{};
    bool all_pages_replicated{true};
    uint32_t max_eff_keys{};

    uint32_t sample_seq_idx[SCHED_MAX_BATCH_ROWS]    = {};
    uint64_t sample_abs_pos[SCHED_MAX_BATCH_ROWS]    = {};
    uint32_t seq_sample_offset[SCHED_MAX_SEQS] = {};
    uint32_t seq_sample_count[SCHED_MAX_SEQS]  = {};
    uint32_t n_sample{};
    bool all_sample_greedy{};
    uint32_t lp_row_indices[SCHED_MAX_SEQS] = {};
    uint32_t lp_seq_ids[SCHED_MAX_SEQS]     = {};
    uint32_t lp_top_ks[SCHED_MAX_SEQS]      = {};
    uint32_t lp_cnt{};
    uint32_t lp_max_k{};

#if KIMI_C1_SHORT_UNFUSED
    bool short_decode() const {
        return short_decode_shape(S, batch.seqs[0].is_prefill, B, seq_prev_pos[0]);
    }
#endif
    bool use_decode_gemv{};
    bool capture_taps{};
    bool all_decode{};
    bool graph_eligible{};
    uint32_t b_cap{};
    uint32_t s_cap{};
    uint32_t max_blks_bkt{};
    uint32_t batch_dsa_send_k{};
    uint32_t max_eff_bkt{};
    uint32_t peak_batch_own_toks{};
    uint32_t max_own_bkt{};
    bool dsa_need_realloc{};
    uint32_t batch_dsa_need_cap{};
    clk::time_point tv_pre{};
    char graph_mode = 'e';  // eager, capture + launch, or replay
    clk::time_point tv_fwd{};
#if KIMI_SPEC_STEP_LOG > 0
    // Batched step log (fixed storage; printed by rank 0 only).
    struct StepLog {
        clk::time_point t0{}, fwd0{}, fwd1{};
        double   draft_us = 0.0, od_us = 0.0;
        char     rule = 'n';  // w: waterfill, r: round robin (C=9..16), c: copy step, n: no draft rows
        uint32_t lim = 0u, n_cand = 0u;
        uint32_t sid[DSPARK_MULTI_KV_SLOTS] = {}, acc_q8[DSPARK_MULTI_KV_SLOTS] = {};
        uint32_t exp_q4[DSPARK_MULTI_KV_SLOTS] = {}, req[DSPARK_MULTI_KV_SLOTS] = {};
        uint32_t alloc[DSPARK_MULTI_KV_SLOTS] = {};
#if KIMI_BATCH_OVERDRAFT_LOG
        DSparkDraftTree od_trees[DSPARK_MULTI_KV_SLOTS] = {};
        uint32_t od_sid[DSPARK_MULTI_KV_SLOTS] = {};
        uint32_t n_od = 0u;
#endif
    } slog{};
#endif

    int32_t fail_fast_closed(int32_t err_rc, const char* where = "unknown") {
        std::fprintf(stderr,
                     "[kimi_fast r%u] exec_batched_forward_v8 fail_fast_closed at %s: rc=%d (S=%u cuda=%s)\n",
                     engine.cfg.rank, where, err_rc, n_active,
                     cudaGetErrorString(cudaPeekAtLastError()));
        // Fatal by definition; ADMISSION is reserved for the rejection every rank agreed on before the forward.
        return abort_step(engine, err_rc == KIMI_BATCH_ERR_ADMISSION ? KIMI_BATCH_ERR_STATE : err_rc);
    }

    // Grow to sixteen draft slots at nine streams, but shrink only after the batch
    // falls to half a draft launch. Streams oscillating around eight then keep their
    // primed slots instead of rebuilding the draft pool on every crossing.
    uint32_t slot_count() const {
        if (n_active > DSPARK_MULTI_MAX_SLOTS) return DSPARK_MULTI_KV_SLOTS;
        if (engine.batch_dspark_slots == DSPARK_MULTI_KV_SLOTS && n_active > DSPARK_MULTI_MAX_SLOTS / 2u)
            return DSPARK_MULTI_KV_SLOTS;
        return DSPARK_MULTI_MAX_SLOTS;
    }

    // No draft slot is left assigned; the next batched step with drafting creates them anew.
    void drop_draft_slots() {
        engine.batch_dspark_slots = 0u;
        for (auto& m : engine.batch_seqs) {
            engine.free_dspark_slot(m.dspark_slot);
            m.dspark_pending_n = 0u;
        }
    }

    bool prepare_draft_slots() {
        const uint32_t slots = slot_count();
        if (engine.batch_dspark_slots == slots) return true;
        if (!ba.ensure_batch_dspark_taps()) return false;
        drop_draft_slots();
        if (dspark_tree_init_multi_slots(engine.dspark_ctx, slots,
            engine.batch_spec_window * DSPARK_MULTI_MAX_SLOTS / slots) != KIMI_FAST_OK) return false;
        engine.batch_dspark_slots = slots;
        return true;
    }

    bool prepare_copies(BatchDraftInputs& inputs) {
        // copy_rows() proposes only when wide_results is set, which is C=1 only.
        if (n_pf || n_active > 4u) return false;
        uint32_t caps[4]{}, counts[4]{};
        bool found = false;
        for (uint32_t i = 0; i < n_active; ++i) {
            caps[i] = engine.copy_rows(active_seqs[i], SCHED_MAX_BATCH_ROWS - n_active + 1u);
            found |= caps[i] > 1u;
            counts[i] = 1u;
        }
        if (!found) return false;
        uint32_t remaining = SCHED_MAX_BATCH_ROWS - n_active;
        for (uint32_t depth = 1; depth < SCHED_MAX_BATCH_ROWS && remaining; ++depth)
            for (uint32_t i = 0; i < n_active && remaining; ++i)
                if (depth < caps[i]) { ++counts[i]; --remaining; }
        uint32_t off = 0;
        for (uint32_t i = 0; i < n_active; ++i) {
            if (counts[i] <= 1u) continue;
            uint32_t sid = active_seqs[i];
            const auto& m = engine.batch_seqs[sid];
            copy_tokens[off] = m.next_input_token;
            std::copy_n(m.copy_tokens, counts[i] - 1, copy_tokens + off + 1);
            inputs.seq_tree_nodes[sid] = copy_count[sid] = counts[i];
            inputs.seq_parents_ptrs[sid] = nullptr;
            inputs.seq_tokens_ptrs[sid] = copy_tokens + off;
            off += counts[i];
        }
        return true;
    }

    void set_profile_shape() const {
        if (!prof) return;
        prof->path = B > KIMI_MAX_DECODE_M ? "wide" : "batch";
        prof->rows = B;
        prof->cap = b_cap;
        prof->streams = S;
        prof->context = *std::max_element(seq_prev_pos, seq_prev_pos + S);
    }

    int32_t prepare_arena_and_validate() {
        st = engine.stream_main;
        const uint64_t cur_step_seq = engine.batch_step_seq++;
        want_batch_spec_init = engine.opt_batch_spec && !(n_active == 1u && active_seqs[0] < SCHED_MAX_SEQS &&
            engine.copy_rows(active_seqs[0], SCHED_MAX_BATCH_ROWS)
#if KIMI_WIDE_COPY_ADAPTIVE
            && !engine.copy_needs_horizon
#endif
            ) && engine.has_dspark_ctx() && (engine.cfg.enable_dspark != 0u);
        const bool draft_slot_change = want_batch_spec_init &&
            (engine.batch_dspark_slots != slot_count() || !engine.batch_arena.dspark_taps_ptr);
        const bool had_cold_arena_or_flush = (!engine.batch_arena.initialized || !engine.batch_arena_ptrs_bound ||
                                              engine.c1_mirror_seq_id != SCHED_INVALID_SEQ || draft_slot_change);
        int32_t pre_rc = KIMI_BATCH_OK;
        if (!engine.ensure_batch_arena_ready(false)) {
            pre_rc = KIMI_BATCH_ERR_OOM;
        } else if (engine.c1_mirror_seq_id != SCHED_INVALID_SEQ) {
            auto* p = engine.profile.get();
            const auto start = p ? p->preparation_start() : clk::time_point{};
            pre_rc = engine.flush_c1_mirror_to_sched(st);
            if (start != clk::time_point{}) p->mirror_host_ms = std::chrono::duration<double, std::milli>(clk::now() - start).count();
        }
        if (pre_rc == KIMI_BATCH_OK && want_batch_spec_init) {
            if (!prepare_draft_slots()) pre_rc = KIMI_BATCH_ERR_OOM;
        }

        prof_step = engine.opt_v8_profile && !engine.opt_v8_profile_done;
        tv_start = prof_step ? clk::now() : clk::time_point{};
#if KIMI_SPEC_STEP_LOG > 0
        slog.t0 = clk::now();
#endif

        // Validate requested active_seqs (reject duplicates or inactive IDs) & build subset ONLY from active_seqs!
        uint8_t req_mask[SCHED_MAX_SEQS] = {};
        if (pre_rc == KIMI_BATCH_OK) {
            for (uint32_t i = 0u; i < n_active; i++) {
                uint32_t sid = active_seqs[i];
                if (sid >= SCHED_MAX_SEQS || !engine.batch_seqs[sid].active) { pre_rc = KIMI_BATCH_ERR_NOT_FOUND; break; }
                if (req_mask[sid] != 0u) { pre_rc = KIMI_BATCH_ERR_INVALID_ARG; break; }
                req_mask[sid] = 1u;
            }
        }
        const bool periodic_sync = (engine.batch_digest_interval > 0u) &&
                                   ((cur_step_seq % uint64_t(engine.batch_digest_interval)) == 0ull);
        det_pre_sync = had_cold_arena_or_flush || periodic_sync;
        // Before any forward; a failed mirror flush (no copy-on-write KDA slot) has changed nothing, so a unanimous
        // ADMISSION rejects the step with every sequence and the pending C=1 mirror as they were. Prefix-cache leaves
        // that admission evicted before failing stay evicted: acceptable only because eviction is deterministic and
        // identical on every rank (Test 10f).
        pre_rc = engine.with_sched_fault(pre_rc);  // before any drafter collective of this step
        if (engine.has_ctrl && det_pre_sync) pre_rc = engine.sync_ctrl_status(pre_rc, true);
        if (pre_rc != KIMI_BATCH_OK) {
            if (!det_pre_sync) return fail_fast_closed(pre_rc, "pre_sync");
            // The slot change may have completed on some ranks only; leaving none anywhere keeps the next step's
            // decision to join this exchange (draft_slot_change) the same on every rank.
            if (draft_slot_change) drop_draft_slots();
            return pre_rc;
        }
        return KIMI_BATCH_OK;
    }

    // The sequence's own SAM / skeleton-SAM continuation competes for its rows (the C=1 scoring), in steps shared
    // with another active sequence only: a lone sequence that falls through to this path drafts as before.
    void fuse_copy_draft(uint32_t q, uint32_t sid, uint32_t rows, uint32_t anchor_pos, bool shared) {
        const spec_boost::SeqSam* s = shared ? engine.seq_sams.get(sid) : nullptr;
        const uint32_t root = batch_trees[q].tokens[0];
        seq_sam_mask[sid] = spec_boost::fuse_seq_draft(s, anchor_pos, rows, batch_trees[q]);
        KIMI_SEQ_SAM_CHECK(!seq_sam_mask[sid] || (s && s->caught_up(anchor_pos)));
        KIMI_SEQ_SAM_CHECK(spec_boost::sam_mask_in_tree(seq_sam_mask[sid], batch_trees[q].num_nodes));
        KIMI_SEQ_SAM_CHECK(batch_trees[q].num_nodes <= rows && batch_trees[q].tokens[0] == root);
        (void)root;
    }

    KimiFastStatus build_draft_groups(const DSparkBatchSeqReq* reqs, const uint32_t* ids, uint32_t count) {
        for (uint32_t begin = 0; begin < count;) {
            const bool projected = engine.batch_seqs[ids[begin]].projected_taps;
            uint32_t end = begin, rows = 0;
            while (end < count && end - begin < DSPARK_MULTI_MAX_SLOTS &&
                   rows + reqs[end].draft_len <= DSPARK_MAX_TREE_NODES &&
                   engine.batch_seqs[ids[end]].projected_taps == projected) {
                rows += reqs[end++].draft_len;
            }
            if (end == begin) return KIMI_FAST_ERR_INVALID_ARG;
            auto build = projected ? dspark_tree_build_batched_projected_1pass : dspark_tree_build_batched_1pass;
            auto status = build(engine.dspark_ctx, reqs + begin, end - begin, engine.dspark_cfg.use_confidence,
                                engine.dspark_cfg.adaptive, batch_trees + begin, st);
            if (status != KIMI_FAST_OK) return status;
            begin = end;
        }
        return KIMI_FAST_OK;
    }

    int32_t reserve_copy_tokens() {
        // Reserve before planning: appending the accepted prefix cannot fail after GPU commit.
        int32_t rc = KIMI_BATCH_OK;
        try {
            for (uint32_t i = 0; i < n_active; ++i) {
                const uint32_t sid = active_seqs[i];
                auto& tokens = engine.batch_seqs[sid].all_tokens;
                const size_t need = tokens.size() + std::max(1u, copy_count[sid]);
                if (need > tokens.capacity()) {
                    const auto& m = engine.batch_seqs[sid];
                    size_t cap = size_t(engine.max_context_tokens) + 1;
                    if (m.max_tokens) cap = std::min(cap, m.prompt_tokens.size() + m.max_tokens);
                    tokens.reserve(std::max(need, std::min(cap, 2 * tokens.capacity())));
                    engine.charge_sequence_buffers();
                }
            }
        } catch (const std::bad_alloc&) {
            rc = KIMI_BATCH_ERR_OOM;
        }
        if (engine.has_ctrl) rc = engine.sync_ctrl_status(rc);
        return rc;
    }

    static uint32_t batch_launch_rows(uint32_t rows, bool tree, bool graph) {
        if (!graph) return rows;
        if (!tree) return rows <= 4 ? 4 : rows <= 8 ? 8 : 16;
        return rows <= 8 ? 8 : rows <= 10 ? 10 : rows <= 12 ? 12 : 16;
    }

#if KIMI_WIDE_COPY_ADAPTIVE
    int32_t compare_batch_copy(BatchDraftInputs& inputs) {
        const uint32_t sid = active_seqs[0];
        const uint32_t rows = inputs.seq_tree_nodes[sid];
        const int idx = seq_tree_idx[sid];
        const bool graph = engine.batch_seqs[sid].temp == 0 && engine.w_lm_head && engine.final_norm;
        const auto launch = batch_launch_rows(rows, idx >= 0, graph);
        if (!engine.finish_copy_choice(sid, rows, launch, idx >= 0 ? &batch_trees[idx] : nullptr,
                                       inputs.dspark_synced_stream ? spec_boost::wide_draft_ms : 0.0)) return KIMI_BATCH_ERR_RDMA;
        if (!engine.batch_seqs[sid].copy_count) return KIMI_BATCH_OK;
        copy_step = prepare_copies(inputs);
        seq_tree_idx[sid] = -1;
        seq_sam_mask[sid] = 0;
        batch_spec_ready = false;
#if KIMI_SPEC_STEP_LOG > 0
        slog.rule = 'c';
#endif
        return copy_step ? reserve_copy_tokens() : KIMI_BATCH_ERR_STATE;
    }
#endif

    int32_t prepare_draft_inputs(BatchDraftInputs& inputs) {
        bool all_micro_pf = true;
        for (uint32_t i = 0u; i < n_active; i++) {
            uint32_t sid = active_seqs[i];
            auto& m = engine.batch_seqs[sid];
            if (m.in_decode) {
                inputs.seq_tree_nodes[sid]   = 1u;
                inputs.seq_parents_ptrs[sid] = &inputs.root_parent;
                inputs.dec_toks[sid]         = m.next_input_token;
                inputs.seq_tokens_ptrs[sid]  = &inputs.dec_toks[sid];
                n_dec++;
            } else {
                if (m.prompt_tokens.size() > 8u) all_micro_pf = false;
                n_pf++;
            }
        }
        // Prompts <= 8 tokens run in the B <= 16 decode-GEMV regime on C=1; keep micro-prompt batches <= 16 rows.
        uint32_t pf_row_lim = (n_pf > 0u && all_micro_pf && n_dec + n_pf <= 16u) ? 16u : SCHED_MAX_BATCH_ROWS;
        uint32_t pf_budget  = (pf_row_lim > n_dec) ? (pf_row_lim - n_dec) : 0u;
        inputs.pf_cap = (n_pf > 0u) ? std::max<uint32_t>(1u, pf_budget / n_pf) : 16u;
        inputs.pf_cap = std::min<uint32_t>(inputs.pf_cap, CTX_V6_MAX_TREE_M);

        // Concave-MoE k_i budget allocation for batched speculation (inspired by kindlingai/tessera):
        // Unique active MoE experts U(B_tot) = E * (1 - (1 - K/E)^B_tot) is concave in B_tot, and
        // expected accepted tokens per stream E[acc(k_i)] is concave in k_i. Waterfill k_i across
        // eligible primed decode streams under the shared verify-row budget and exact
        // 256-token page / 2048-DSA / max_tokens / KDA-slot boundary clamps.
        batch_spec_ready = want_batch_spec_init && engine.batch_dspark_slots &&
                           (engine.batch_arena.dspark_taps_ptr != nullptr);
        const bool try_batch_spec = batch_spec_ready &&
                                    (n_pf == 0u) && (n_dec >= 1u) && (n_dec <= DSPARK_MULTI_KV_SLOTS);

        for (uint32_t s = 0u; s < SCHED_MAX_SEQS; s++) seq_tree_idx[s] = -1;
        uint32_t num_spec_reqs = 0u;

        copy_step =
#if KIMI_WIDE_COPY_ADAPTIVE
            !engine.copy_needs_horizon &&
#endif
            prepare_copies(inputs);
#if KIMI_SPEC_STEP_LOG > 0
        if (copy_step) slog.rule = 'c';
#endif
        if (copy_step) {
            const auto rc = reserve_copy_tokens();
            if (rc != KIMI_BATCH_OK) return rc;
        }
        if (try_batch_spec && !copy_step) {
            const uint32_t pos_cap = engine.sharded_kv ? engine.max_context_tokens : engine.kv_cap;

            // C=2..8 keep B <= 16 (graphed decode path). On 6x Spark, C=8 measured 80.54 tok/s at
            // B=16 against 71.03 tok/s at four rows per stream (B=32). C=9..16 verify up to three
            // rows per stream on the wide single-read path (B <= 48).
            const bool wide_spec = n_dec > DSPARK_MULTI_MAX_SLOTS;
            const auto block = engine.dspark.block_size ? engine.dspark.block_size : DSPARK_BLOCK_SIZE;
            const uint32_t bseq_lim = std::min(KimiEngine::batch_spec_max_bseq, wide_spec ? 3u : block + 1);
            const uint32_t btot_lim = wide_spec ? KimiEngine::batch_spec_max_rows
                                                : std::min<uint32_t>(KimiEngine::batch_spec_max_rows, KIMI_MAX_DECODE_M);

            SchedDraftCandidate candidates[DSPARK_MULTI_KV_SLOTS]{};
            uint32_t elig_pos[DSPARK_MULTI_KV_SLOTS]{};

            for (uint32_t i = 0u; i < n_active; i++) {
                uint32_t sid = active_seqs[i];
                auto& m = engine.batch_seqs[sid];
                // Pure decode batch. Even root-only peers contribute their routed experts.
                candidates[i] = {sid, 1u, m.draft_history};
                SchedSeqInfo inf{};
                if (sched_v7_seq_info(engine.sched, sid, &inf) != SCHED_OK) continue;
                const uint32_t pos = inf.committed_pos;

                // Lazy multi-slot assignment: 1st step runs B_seq=1 to capture initial tap,
                // then speculates from step 2 onward with zero stale KV.
                if (m.dspark_slot < 0) {
                    m.dspark_slot        = engine.alloc_dspark_slot(pos);
                    m.dspark_kv_min_pos  = pos;
                    m.dspark_kv_len      = pos;
                    m.dspark_pending_n   = 0u;
                    m.dspark_pending_pos = pos;
                    continue;
                }
#if KIMI_TURBO_CONTROL_VETO
                if (engine.turbo && m.veto.retry()) continue;
#endif
                if (m.top_logprobs > 0u) continue;
                const bool has_any_dspark_ctx = (m.dspark_pending_n > 0u) || (m.dspark_kv_len > m.dspark_kv_min_pos);
                if (!has_any_dspark_ctx) continue;

                // Exact boundary clamps: never straddle 256-tok page boundary, 2048 DSA boundary, max_tokens, or pos_cap.
                const uint32_t k_to_blk    = SCHED_PAGE_TOKENS - (pos & (SCHED_PAGE_TOKENS - 1u));
                const uint32_t rem_pre_dsa = (pos < KIMI_IDX_KEEP) ? (KIMI_IDX_KEEP - pos) : bseq_lim;
                const uint32_t rem_to_cap  = (pos_cap > pos) ? (pos_cap - pos) : 0u;
                const uint32_t rem_gen     = (m.max_tokens > 0u)
                    ? ((m.generated < m.max_tokens) ? (m.max_tokens - m.generated) : 0u)
                    : bseq_lim;
                uint32_t cap = std::min({bseq_lim, k_to_blk, rem_pre_dsa, rem_to_cap, rem_gen});
                candidates[i].max_rows = std::max(1u, cap);
                elig_pos[i] = pos;
            }

            // Tree nodes share the log buffer. Only accepted roots need slab space.
            if (btot_lim > n_dec) {
                uint32_t k_alloc[DSPARK_MULTI_KV_SLOTS] = {};
                if (wide_spec) {
                    // Round-robin fill to each stream's cap (C=16 measured 85.17 tok/s at B=48).
                    for (uint32_t e = 0u; e < n_dec; e++) k_alloc[e] = 1u;
                    uint32_t cur_rows = n_dec;
                    for (bool progressed = true; progressed;) {
                        progressed = false;
                        for (uint32_t e = 0u; e < n_dec && cur_rows < btot_lim; e++) {
                            if (k_alloc[e] >= candidates[e].max_rows) continue;
                            k_alloc[e]++;
                            cur_rows++;
                            progressed = true;
                        }
                    }
                } else {
                    sched_v7_waterfill(candidates, n_dec, n_dec, btot_lim - n_dec, k_alloc);
                }
#if KIMI_SPEC_STEP_LOG > 0
                log_allocation(candidates, k_alloc, n_dec, btot_lim, wide_spec);
#endif

                DSparkBatchSeqReq dreqs[DSPARK_MULTI_KV_SLOTS] = {};
                uint32_t req_sids[DSPARK_MULTI_KV_SLOTS] = {};
                uint32_t req_rows[DSPARK_MULTI_KV_SLOTS] = {};
                for (uint32_t e = 0u; e < n_dec; e++) {
                    if (k_alloc[e] < 2u) continue;
                    uint32_t sid = candidates[e].seq_id;
                    auto& m = engine.batch_seqs[sid];
                    auto& rq = dreqs[num_spec_reqs];
                    rq.slot_id        = uint32_t(m.dspark_slot);
                    rq.anchor_token   = m.next_input_token;
                    rq.anchor_pos     = elig_pos[e];
                    rq.draft_len      = k_alloc[e] - 1u;  // Causal DSpark only queries depths 0..k_i-2
                    rq.tree_budget    = k_alloc[e];
                    rq.width_W        = std::min<uint32_t>(engine.dspark_cfg.width_W, k_alloc[e] - 1u);
                    rq.max_depth      = k_alloc[e] - 1u;
                    rq.n_pending_taps = m.dspark_pending_n;
                    rq.tap_start_pos  = m.dspark_pending_pos;
                    rq.kv_min_pos     = m.dspark_kv_min_pos;
                    rq.temperature    = m.temp;  // T > 0: coupled Gumbel-Max drafting
                    rq.seed           = m.seed;
                    rq.acceptance_est = engine.seq_irls(sid);
                    for (uint32_t ti = 0u; ti < DSPARK_NUM_TAPS; ti++) {
                        rq.d_taps[ti] = engine.batch_arena.dspark_acc_taps +
                            ((uint64_t(m.dspark_slot) * DSPARK_NUM_TAPS + ti) * DSPARK_MULTI_MAX_TAPS_PER_SLOT) * KIMI_HIDDEN;
                    }
                    req_sids[num_spec_reqs] = sid;
                    req_rows[num_spec_reqs] = k_alloc[e];
                    num_spec_reqs++;
                }

                if (num_spec_reqs > 0u) {
#if KIMI_SPEC_STEP_LOG > 0
                    const auto td0 = clk::now();
#endif
                    auto* p = engine.profile.get();
                    const auto start = p ? p->preparation_start() : clk::time_point{};
                    KimiFastStatus drc = build_draft_groups(dreqs, req_sids, num_spec_reqs);
                    if (start != clk::time_point{}) p->draft_host_ms = std::chrono::duration<double, std::milli>(clk::now() - start).count();
#if KIMI_SPEC_STEP_LOG > 0
                    slog.draft_us += std::chrono::duration<double, std::micro>(clk::now() - td0).count();
#endif
                    if (drc != KIMI_FAST_OK) {
                        return fail_fast_closed(drc == KIMI_FAST_ERR_RDMA ? KIMI_BATCH_ERR_RDMA : KIMI_BATCH_ERR_CUDA,
                                                "dspark_tree_build_batched_1pass");
                    }
                    if (engine.rdma_enabled && engine.comm && kimi_comm_v5_get_error(engine.comm) != COMM_V5_OK) {
                        return fail_fast_closed(KIMI_BATCH_ERR_RDMA, "dspark_tree_comm_fault");
                    }
                    inputs.dspark_synced_stream = true;  // Stream is now synchronized after tree readback
                    const bool shared = engine.active_seq_count() >= 2u;
                    for (uint32_t q = 0u; q < num_spec_reqs; q++) {
                        uint32_t sid = req_sids[q];
                        auto& m = engine.batch_seqs[sid];
                        m.dspark_pending_n = 0u;
                        clamp_tree_rows(batch_trees[q], req_rows[q]);
                        fuse_copy_draft(q, sid, req_rows[q], dreqs[q].anchor_pos, shared);
                        if (batch_trees[q].num_nodes >= 2u) {
                            seq_tree_idx[sid]     = int32_t(q);
                            inputs.seq_tree_nodes[sid]   = batch_trees[q].num_nodes;
                            inputs.seq_parents_ptrs[sid] = batch_trees[q].parents;
                            inputs.seq_tokens_ptrs[sid]  = batch_trees[q].tokens;
                        }
                    }
#if KIMI_BATCH_OVERDRAFT_LOG
                    const int32_t orc = overdraft_for_log(dreqs, req_sids, num_spec_reqs);
                    if (orc != KIMI_BATCH_OK) return orc;
#endif
                }
            }
        }
#if KIMI_WIDE_COPY_ADAPTIVE
        if (engine.copy_needs_horizon) return compare_batch_copy(inputs);
#endif
        return KIMI_BATCH_OK;
    }

    int32_t run_plan_digest(int32_t local_err_rc) {
        if (!engine.has_ctrl) return KIMI_BATCH_OK;
        local_err_rc = engine.with_sched_fault(local_err_rc);
        SchedMemUsage usage{};
        if (bst == SCHED_OK) sched_v7_get_mem_usage(engine.sched, &usage);
        auto sequence = [&](uint32_t sid, auto mix) {
            mix(engine.batch_seqs[sid].top_logprobs);
            mix(uint32_t(engine.batch_seqs[sid].dspark_slot + 1));
            mix(engine.batch_seqs[sid].dspark_pending_n);
            SchedSeqInfo inf{};
            if (sched_v7_seq_info(engine.sched, sid, &inf) == SCHED_OK) {
                mix(inf.committed_pos);
                mix(inf.num_kv_pages);
                mix(inf.all_pages_replicated);
                mix(inf.kda_root_slot);
            }
        };
        auto extra = [&]([[maybe_unused]] uint64_t& h, [[maybe_unused]] auto mix) {
#if KIMI_TURBO_DECODE_DYNK
            if (dynk_staged) {
                const auto& meta = staging->meta;
                mix(meta.dynk_count);
                for (uint32_t i = 0; i < meta.dynk_count; ++i)
                    h = decode_dynk::mix_plan_segment(h, meta.dynk_segments[i]);
            }
#endif
        };
        auto local_pd = build_batch_plan_digest(batch, bst, local_err_rc, usage, engine.sharded_kv, engine.opt_batch_spec,
#if KIMI_WIDE_COPY_ADAPTIVE
                                                copy_count,
#endif
                                                sequence, extra);
        if (engine.cfg.rank == 0u) {
            if (kimi_comm_v5_bcast_ctrl(engine.comm, &local_pd, sizeof(local_pd)) == 0 ||
                kimi_comm_v5_ctrl_ack(engine.comm, 0u) == 0) {
                std::fprintf(stderr, "[kimi_fast r0] CTRL_BATCH_STEP plan digest rejected by follower!\n");
                return (local_err_rc != KIMI_BATCH_OK) ? local_err_rc : KIMI_BATCH_ERR_STATE;
            }
            uint8_t go = (local_pd.bst == int32_t(SCHED_OK) && local_pd.prep_rc == KIMI_BATCH_OK) ? 1u : 0u;
            if (kimi_comm_v5_bcast_ctrl(engine.comm, &go, sizeof(go)) == 0) {
                return KIMI_BATCH_ERR_STATE;
            }
            // The followers adopt a failing rank-0 status below; rank 0 reports it too.
            return local_pd.prep_rc;
        } else {
            BatchPlanDigest r0_pd{};
            bool recv_ok = (kimi_comm_v5_recv_ctrl(engine.comm, &r0_pd, sizeof(r0_pd)) != 0);
            bool prep_agree = (local_err_rc == r0_pd.prep_rc) ||
                              (local_err_rc == KIMI_BATCH_OK && r0_pd.prep_rc != KIMI_BATCH_OK);
            bool ok = (recv_ok &&
                       prep_agree &&
                       r0_pd.bst == local_pd.bst &&
                       r0_pd.num_rows == local_pd.num_rows &&
                       r0_pd.num_seqs == local_pd.num_seqs &&
                       r0_pd.eff_flags == local_pd.eff_flags &&
                       r0_pd.plan_hash == local_pd.plan_hash);
            kimi_comm_v5_ctrl_ack(engine.comm, ok ? 0u : 1u);
            if (!ok) {
                std::fprintf(stderr, "[kimi_fast r%u] CTRL_BATCH_STEP plan digest MISMATCH vs r0! "
                             "local(bst=%d prep=%d rows=%u seqs=%u fl=0x%x h=%llx) vs r0(bst=%d prep=%d rows=%u seqs=%u fl=0x%x h=%llx)\n",
                             engine.cfg.rank, local_pd.bst, local_pd.prep_rc, local_pd.num_rows, local_pd.num_seqs, local_pd.eff_flags,
                             (unsigned long long)local_pd.plan_hash,
                             r0_pd.bst, r0_pd.prep_rc, r0_pd.num_rows, r0_pd.num_seqs, r0_pd.eff_flags,
                             (unsigned long long)r0_pd.plan_hash);
                return (local_err_rc != KIMI_BATCH_OK) ? local_err_rc : KIMI_BATCH_ERR_STATE;
            }
            uint8_t go = 0u;
            if (kimi_comm_v5_recv_ctrl(engine.comm, &go, sizeof(go)) == 0) {
                return KIMI_BATCH_ERR_STATE;
            }
            if (r0_pd.prep_rc != KIMI_BATCH_OK) return r0_pd.prep_rc;  // before the plan status: a failure wins
            if (r0_pd.bst != int32_t(SCHED_OK)) return KIMI_BATCH_OK;
            return (go != 0u) ? KIMI_BATCH_OK : KIMI_BATCH_ERR_STATE;
        }
    }

    int32_t build_plan(BatchDraftInputs& inputs) {
        // Drafting can overlap the commit. Admission can evict host-owned pages.
        if (!engine.wait_pending_side_commit(st, true)) return fail_fast_closed(KIMI_BATCH_ERR_CUDA, "commit_sync");
        bool reclaimed_retired = false;
        if (engine.has_ctrl) {
            SchedMemUsage rmu{};
            sched_v7_get_mem_usage(engine.sched, &rmu);
            if (rmu.kv_pages_retired_pending > 0u ||
                rmu.kda_slots_retired_pending > 0u ||
                rmu.seqs_retired_pending > 0u) {
                if (!inputs.dspark_synced_stream) {
                    if (cudaStreamSynchronize(st) != cudaSuccess) return fail_fast_closed(KIMI_BATCH_ERR_CUDA, "reclaim_sync");
                }
                sched_v7_reclaim_retired_slots(engine.sched, sched_v7_current_epoch(engine.sched));
                if (rmu.kv_pages_retired_pending > 0u || rmu.seqs_retired_pending > 0u) {
                    reclaimed_retired = true;
                }
            }
        }
        // A scheduler fault (e.g. a failed epoch wait in the reclaim above) may leave this rank's pending counts, and
        // so det_plan_sync, different from its peers': fail closed before choosing whether to run the plan digest.
        if (sched_v7_fault_status(engine.sched) != SCHED_OK) return fail_fast_closed(KIMI_BATCH_ERR_CUDA, "sched_fault");
        det_plan_sync = det_pre_sync || (n_pf > 0u) || reclaimed_retired;

        // Serving drafts and copies stop at page boundaries. A decoder starting a
        // new page must agree on its reservation (or refusal) before launch.
        for (uint32_t i = 0; i < n_active && !det_plan_sync; ++i) {
            const auto& seq = engine.batch_seqs[active_seqs[i]];
            det_plan_sync = seq.in_decode && seq.committed_pos() % SCHED_PAGE_TOKENS == 0;
        }

        auto build = [&] {
            try {
                for (uint32_t i = 0u; i < n_active; i++) {
                    auto& m = engine.batch_seqs[active_seqs[i]];
                    const uint32_t bound = engine.seq_token_bound(uint32_t(m.prompt_tokens.size()));
                    const size_t need = spec_boost::seq_tokens_need(m.all_tokens.size(), SCHED_MAX_BATCH_ROWS + 1u, bound);
                    if (need > m.all_tokens.capacity()) {
                        try {
                            m.all_tokens.reserve(std::max(need, m.all_tokens.capacity() * 2u));
                        } catch (const std::bad_alloc&) {
                            m.all_tokens.reserve(need);
                        }
                        engine.charge_sequence_buffers();
                    }
                }
                const auto status = sched_v7_build_batch_active(
                    engine.sched, active_seqs, n_active,
                    inputs.seq_tree_nodes, inputs.seq_parents_ptrs, inputs.seq_tokens_ptrs,
                    inputs.pf_cap, 0.7f, &batch, st);
                return sched_v7_fault_status(engine.sched) == SCHED_OK ? status : SCHED_ERR_CUDA;
            } catch (const std::bad_alloc&) {
                return SCHED_ERR_OOM;
            }
        };
#if KIMI_PARTIAL_TIP_CACHE
        bst = kimi::sched::build_with_tip_fence(engine.sched, batch, build, [&](uint8_t local, uint8_t& agreed) {
            // A partial plan also needs the normal shape digest before a successful forward.
            uint8_t send[] = {local, uint8_t(!det_plan_sync && batch.num_seqs == n_active)};
            uint8_t recv[] = {local, send[1]};
            if (engine.has_ctrl && !kimi_comm_v5_ctrl_allreduce_and_bytes(engine.comm, send, recv, sizeof(send)))
                return false;
            agreed = recv[0];
            det_plan_sync = !recv[1];
            return true;
        }, [&] {
            bool ok = cudaStreamSynchronize(st) == cudaSuccess;
            if (ok) sched_v7_reclaim_retired_slots(engine.sched, sched_v7_current_epoch(engine.sched));
            const int32_t rc = engine.sync_ctrl_status(engine.with_sched_fault(ok ? KIMI_BATCH_OK : KIMI_BATCH_ERR_CUDA));
            det_plan_sync = true;
            return rc == KIMI_BATCH_OK ? SCHED_OK : SCHED_ERR_CUDA;
        });
#else
        bst = build();
#endif
        if (bst != SCHED_OK) {
            if (bst != SCHED_ERR_ADMISSION) {
                return fail_fast_closed(bst == SCHED_ERR_OOM ? KIMI_BATCH_ERR_OOM : KIMI_BATCH_ERR_STATE,
                                        "sched_build_batch_active");
            }
            const int32_t rc = run_plan_digest(KIMI_BATCH_OK);
            return rc == KIMI_BATCH_OK ? KIMI_BATCH_ERR_ADMISSION : abort_step(engine, rc);
        }
#if KIMI_BATCH_DRAFT_TRIM
        if (!copy_step && !n_pf && batch.tree_log_decode && n_dec >= 2 && n_dec <= DSPARK_MULTI_KV_SLOTS) {
            // Every admitted decode row is sampled. Only greedy narrow batches with a head use graph buckets.
            bool graph = batch.num_rows <= KIMI_MAX_DECODE_M && engine.w_lm_head && engine.final_norm;
            for (uint32_t i = 0; graph && i < batch.num_seqs; ++i)
                if (engine.batch_seqs[batch.seqs[i].seq_id].temp > 0.0f) graph = false;
            trim_admitted_drafts(batch, batch_trees, seq_tree_idx, seq_sam_mask, graph);
        }
#endif
        return KIMI_BATCH_OK;
    }

    int32_t finish_empty_plan() {
        if (det_plan_sync) {
            int32_t drc = run_plan_digest(KIMI_BATCH_OK);
            if (drc != KIMI_BATCH_OK) return abort_step(engine, drc);
        }
        for (uint32_t i = 0u; i < n_active; i++) {
            std::memset(&out_results[i], 0, sizeof(KimiBatchSeqResult));
            out_results[i].seq_id = active_seqs[i];
            out_results[i].kv_pos = engine.batch_seqs[active_seqs[i]].committed_pos();
        }
        return KIMI_BATCH_OK;
    }

    void stage_sequence_pages(BatchKvGeometry& geometry) {
        B = batch.num_rows;
        S = batch.num_seqs;
        has_tree_spec = false;
        for (uint32_t si = 0u; si < S; si++) {
            uint32_t sid = batch.seqs[si].seq_id;
            int32_t q = seq_tree_idx[sid];
            if (copy_count[sid] && batch.seqs[si].row_count > 1u) has_tree_spec = true;
            if (q >= 0) {
                if (batch.seqs[si].row_count < batch_trees[q].num_nodes) {
                    batch_trees[q].num_nodes = batch.seqs[si].row_count;
                }
                if (batch.seqs[si].row_count > 1u) has_tree_spec = true;
            }
        }
        kv_world = engine.sharded_kv ? engine.cfg.world_size : 1u;
        kv_rank = engine.sharded_kv ? engine.cfg.rank : 0u;
        include_staged = (!engine.sharded_kv || engine.cfg.rank == 0u) ? 1u : 0u;
        n_mla_total = uint32_t(engine.ctx_pools.size());
        max_local_kv_pages = sched_v7_get_gpu_kv_pages_allocated(engine.sched);
        dsa_slab = sched_v7_get_dsa_kv_slab(engine.sched);

        prep_rc = ba.wait_h2d_dma() ? KIMI_BATCH_OK : KIMI_BATCH_ERR_CUDA;
        staging = ba.h_staging;
        auto& hs = *staging;
        if (prep_rc == KIMI_BATCH_OK) std::memset(&hs.meta, 0, sizeof(hs.meta));

        n_pf_writes = 0u;

        any_seq_needs_dsa = false;

        max_eff_keys = 1u;

        for (uint32_t si = 0u; si < S && prep_rc == KIMI_BATCH_OK; si++) {
            uint32_t sid = batch.seqs[si].seq_id;
            uint32_t rs  = batch.seqs[si].row_start;
            uint32_t rc  = batch.seqs[si].row_count;
            const uint32_t max_seq_rc = (batch.seqs[si].is_prefill || copy_count[sid]) ? SCHED_MAX_BATCH_ROWS : CTX_V6_MAX_TREE_M;
            if (rc > max_seq_rc) { prep_rc = KIMI_BATCH_ERR_STATE; break; }
            SchedSeqInfo inf{};
            if (sched_v7_seq_info(engine.sched, sid, &inf) != SCHED_OK) { prep_rc = KIMI_BATCH_ERR_STATE; break; }
            seq_prev_pos[si] = inf.committed_pos;
            hs.kda_st[si]    = rs;
            hs.kda_cnt[si]   = rc;

            uint32_t req_lp = std::max<uint32_t>((inf.committed_pos + SCHED_PAGE_TOKENS - 1u) >> SCHED_PAGE_SHIFT, 1u);
            if (req_lp > ba.max_lpt_pages) { prep_rc = KIMI_BATCH_ERR_STATE; break; }

            bool seq_dsa = (inf.committed_pos + rc > KIMI_IDX_KEEP);
            if (seq_dsa) any_seq_needs_dsa = true;
            all_pages_replicated &= inf.all_pages_replicated && !seq_dsa;

            hs.meta.seq_id[si]       = sid;
            hs.meta.row_start[si]    = rs;
            hs.meta.row_count[si]    = rc;
            hs.meta.prev_pos[si]     = inf.committed_pos;
            hs.meta.n_lp[si]         = req_lp;
            hs.meta.need_dsa_seq[si] = seq_dsa ? 1u : 0u;
            hs.meta.is_prefill[si]   = batch.seqs[si].is_prefill;

            uint32_t est_own = (kv_world > 1u) ? ((req_lp + kv_world - 1u) / kv_world + 2u) : req_lp;
            if (req_lp > 0u && (seq_dsa || (engine.sharded_kv && engine.rdma_enabled))) {
                if (ba.tmp_pages_buf.size() < req_lp + 2u) ba.tmp_pages_buf.resize(req_lp + 2u);
                const uint32_t committed_lp = (inf.committed_pos + SCHED_PAGE_TOKENS - 1u) >> SCHED_PAGE_SHIFT;
                uint32_t np = 0u;
                if (sched_v7_get_seq_pages_host(engine.sched, sid, ba.tmp_pages_buf.data(), req_lp + 2u, &np) != SCHED_OK ||
                    np < committed_lp) {
                    std::fprintf(stderr,
                                 "[kimi_fast r%u] exec_batched_forward_v8: incomplete page map for sid=%u (np=%u < committed_lp=%u)\n",
                                 engine.cfg.rank, sid, np, committed_lp);
                    prep_rc = KIMI_BATCH_ERR_STATE;
                    break;
                }
                // Phase 2a G1+G2: Count owned pages for ALL ranks over identical global page tables
                // (0 comm) -> bit-identical max_seq_blks, dsa_scr_cap, max_own_bkt, and BatchGraphKey!
                uint32_t rk_pages[8] = {};
                const uint32_t eff_np = std::min<uint32_t>(np, req_lp);
                bool bad_slot = false;
                for (uint32_t k = 0u; k < eff_np; k++) {
                    uint32_t gp = ba.tmp_pages_buf[k];
                    if (gp == SCHED_INVALID_SLOT) {
                        if (k < committed_lp) { bad_slot = true; break; }
                        continue;
                    }
                    rk_pages[sched_page_owner(gp, k, kv_world)]++;
                }
                if (bad_slot) {
                    std::fprintf(stderr,
                                 "[kimi_fast r%u] exec_batched_forward_v8: invalid page slot for sid=%u (committed_lp=%u)\n",
                                 engine.cfg.rank, sid, committed_lp);
                    prep_rc = KIMI_BATCH_ERR_STATE;
                    break;
                }
                uint32_t peak_rk_pages = 0u;
                const uint32_t seq_tok_cap = seq_dsa ? (rc * KIMI_IDX_KEEP) : inf.committed_pos;
                for (uint32_t r = 0u; r < kv_world; r++) {
                    if (rk_pages[r] > peak_rk_pages) peak_rk_pages = rk_pages[r];
                    geometry.batch_rk_tok_upper[r] += std::min<uint32_t>(rk_pages[r] * SCHED_PAGE_TOKENS, seq_tok_cap);
                }
                if (seq_dsa) {
                    uint32_t max_own = std::max<uint32_t>(est_own, peak_rk_pages);
                    uint32_t cap_k = (max_own + 1u) * SCHED_PAGE_TOKENS;
                    geometry.max_dsa_keys_cap = std::max<uint32_t>(geometry.max_dsa_keys_cap, cap_k);
                    geometry.max_seq_blks = std::max<uint32_t>(geometry.max_seq_blks, max_own + 1u);
                    uint32_t seq_send_k = std::min<uint32_t>(KIMI_IDX_KEEP, peak_rk_pages * SCHED_PAGE_TOKENS + rc);
                    if (seq_send_k > geometry.max_dsa_send_k_raw) geometry.max_dsa_send_k_raw = seq_send_k;
                }
            }
            uint32_t eff_seq = seq_dsa ? KIMI_IDX_KEEP : (inf.committed_pos + rc);
            max_eff_keys = std::max<uint32_t>(max_eff_keys, eff_seq);
        }

        if (prep_rc == KIMI_BATCH_OK && any_seq_needs_dsa) {
            if (!dsa_slab) {
                prep_rc = KIMI_BATCH_ERR_STATE;
            } else {
                for (uint32_t l = 0u; l < engine.num_layers; l++) {
                    if (engine.layers[l].is_mla && (!engine.layers[l].w_idx_wq || !engine.layers[l].w_idx_w)) {
                        prep_rc = KIMI_BATCH_ERR_STATE;
                        break;
                    }
                }
            }
        }
    }

    void stage_sampling_rows() {
        auto& hs = *staging;

        n_sample = 0u;
        all_sample_greedy = true;
        for (uint32_t si = 0u; si < S && n_sample < SCHED_MAX_BATCH_ROWS; si++) {
            uint32_t sid = batch.seqs[si].seq_id;
            const auto& m = engine.batch_seqs[sid];
            bool finishing_pf = (batch.seqs[si].is_prefill != 0u) &&
                                (seq_prev_pos[si] + batch.seqs[si].row_count >= uint32_t(m.prompt_tokens.size()));
            if (batch.seqs[si].is_prefill == 0u || finishing_pf) {
                uint32_t rs = batch.seqs[si].row_start;
                uint32_t rc = batch.seqs[si].row_count;
                seq_sample_offset[si] = n_sample;
                if (batch.seqs[si].is_prefill == 0u && rc > 1u) {
                    // Speculative tree: sample ALL rc nodes [rs .. rs+rc-1]
                    uint32_t added = 0u;
                    for (uint32_t k = 0u; k < rc && n_sample < SCHED_MAX_BATCH_ROWS; k++) {
                        uint32_t r = rs + k;
                        sample_seq_idx[n_sample]      = si;
                        sample_abs_pos[n_sample]      = uint64_t(batch.rows[r].abs_pos);
                        hs.meta.sample_rows[n_sample] = r;
                        n_sample++;
                        added++;
                    }
                    seq_sample_count[si] = added;
                } else {
                    uint32_t last_r = rs + rc - 1u;
                    seq_sample_count[si]          = 1u;
                    sample_seq_idx[n_sample]      = si;
                    sample_abs_pos[n_sample]      = uint64_t(batch.rows[last_r].abs_pos);
                    hs.meta.sample_rows[n_sample] = last_r;
                    n_sample++;
                }
                if (m.temp > 0.0f) all_sample_greedy = false;
            }
        }

        lp_cnt = 0u;
        lp_max_k = 0u;
        for (uint32_t i = 0u; i < n_sample; i++) {
            uint32_t sid = batch.seqs[sample_seq_idx[i]].seq_id;
            uint32_t k = engine.batch_seqs[sid].top_logprobs;
            if (k > 0u) {
                lp_row_indices[lp_cnt] = i;
                lp_seq_ids[lp_cnt]     = sid;
                lp_top_ks[lp_cnt]      = k;
                if (k > lp_max_k) lp_max_k = k;
                lp_cnt++;
            }
        }

        for (uint32_t r = 0u; r < B && prep_rc == KIMI_BATCH_OK; r++) {
            hs.toks[r]    = batch.rows[r].token_id;
            const auto& row = batch.rows[r];
            hs.meta.tree_parent[r] = row.parent_row < 0 ? -1 : row.parent_row - int32_t(r - row.node_id);
            hs.kda_in[r]  = batch.rows[r].kda_in_slot;
            hs.kda_out[r] = batch.rows[r].kda_out_slot;
            const bool is_tree_row = ((batch.rows[r].flags & (1u << 1)) != 0u);
            hs.ancestor_mask[r] = is_tree_row ? batch.rows[r].ancestor_mask : 0u;
            if (is_tree_row) {
                uint32_t sid = batch.rows[r].seq_id;
                int32_t q = seq_tree_idx[sid];
                uint32_t nid = batch.rows[r].node_id;
                hs.node_depths[r] = copy_count[sid] ? nid : (q >= 0 && nid < batch_trees[q].num_nodes) ? batch_trees[q].depths[nid] : 0u;
            } else {
                hs.node_depths[r] = 0u;
            }
            if ((batch.rows[r].flags & 1u) != 0u && batch.rows[r].kv_phys_page != SCHED_INVALID_SLOT) {
                hs.pf_sr[n_pf_writes]  = r;
                hs.pf_pg[n_pf_writes]  = batch.rows[r].kv_phys_page;
                hs.pf_off[n_pf_writes] = batch.rows[r].kv_page_off;
                n_pf_writes++;
            }
        }
    }

#if KIMI_TURBO_BATCH_EDV
    // --turbo batched Foveated-EDV. Arms every decode slice that verifies a DSpark tree of 2..16 rows (not a copy
    // draft, not prefill) with its tree's path_prob, as exec_verify_local arms a C=1 verify: 1.0f at the root row,
    // path_prob[node] at each draft row. For a graphed step, whether the layers launch the filter depends only on
    // graph-key state (has_tree_spec, the decode / tree-log MoE path) and the build, so a cached graph always matches,
    // and the table is uploaded every such step; an ungraphed step with no armed slice skips the launches. A pure
    // function of the scheduled batch and the draft trees, identical on every rank.
    void stage_edv_segments() {
        edv_batch = engine.d_edv_segs != nullptr && has_tree_spec && (use_decode_gemv || batch.tree_log_decode);
        std::memset(edv_seq_armed, 0, sizeof(edv_seq_armed));
        if (!edv_batch) return;
        MoeEdvSegments& es = staging->edv_segs;
        std::memset(&es, 0, sizeof(es));
        for (uint32_t si = 0u; si < S && es.n_seg < KIMI_MOE_EDV_MAX_SEGS; si++) {
            const uint32_t sid = batch.seqs[si].seq_id;
            const uint32_t rs  = batch.seqs[si].row_start;
            const uint32_t rc  = batch.seqs[si].row_count;
            const int32_t  q   = seq_tree_idx[sid];
            if (batch.seqs[si].is_prefill != 0u || copy_count[sid] != 0u || q < 0 || rc < 2u ||
                rc > KIMI_MAX_DECODE_M || rs + rc > B) {
                continue;
            }
            const DSparkDraftTree& t = batch_trees[q];
            es.row_start[es.n_seg] = rs;
            es.row_count[es.n_seg] = rc;
#if KIMI_TURBO_EDV_SPECIAL_GUARD
            if (prep_rc == KIMI_BATCH_OK) {
                es.exact_rows[es.n_seg] = uint16_t(edv_exact_rows(engine.edv_special_ids, staging->toks + rs,
                                                                  staging->meta.tree_parent + rs, rc));
            }
#endif
            es.n_seg++;
            es.path_prob[rs] = 1.0f;
            for (uint32_t k = 1u; k < rc; k++) {
                const uint32_t nid = batch.rows[rs + k].node_id;
                es.path_prob[rs + k] = (nid < t.num_nodes) ? t.path_prob[nid] : 0.0f;
            }
            edv_seq_armed[si] = true;
        }
        if (es.n_seg == 0u && !graph_eligible) edv_batch = false;
    }
#endif

#if KIMI_TURBO_DECODE_DYNK
    void stage_dynk_segments() {
        if (!engine.turbo || !has_tree_spec || prep_rc != KIMI_BATCH_OK) return;
        static_assert(SCHED_MAX_BATCH_ROWS <= 64, "marker bitmap covers the batch");
        auto& meta = staging->meta;
        for (uint32_t si = 0; si < S; ++si) {
            const auto& seq = batch.seqs[si];
            const unsigned sid = seq.seq_id, rs = seq.row_start, rows = seq.row_count;
            if (seq.is_prefill || rows < 2 || (!copy_count[sid] && seq_tree_idx[sid] < 0)) continue;
            uint64_t markers = 0;
#if KIMI_TURBO_EDV_SPECIAL_GUARD
            for (unsigned i = 0; i < rows; ++i) {
                const auto& ids = engine.edv_special_ids;
                if (std::binary_search(ids.begin(), ids.end(), staging->toks[rs + i])) markers |= uint64_t{1} << i;
            }
#endif
            // Each armed sequence occupies >=2 rows and ceil(rows/16) <= floor(rows/2).
            meta.dynk_count += decode_dynk::append_segments(meta.dynk_segments + meta.dynk_count, rs, rows,
                engine.batch_seqs[sid].dynk.level, meta.tree_parent + rs, markers);
            dynk_armed[si] = true;
        }
        dynk_staged = true;
    }
#endif

    void prepare_graph_shape_and_upload(const BatchKvGeometry& geometry) {
        auto& hs = *staging;
        use_decode_gemv = (B <= 16u);
        capture_taps = batch_spec_ready && (use_decode_gemv || n_pf == 0u) && (n_dec > 0u);
        all_decode = (n_pf == 0u && n_pf_writes == 0u && B <= 16u && n_sample == B);
        sample_affinity = capture_taps && all_decode && engine.w_lm_head && engine.final_norm &&
                          engine.num_layers && !engine.layers[engine.num_layers - 1].is_dense_ffn;
        graph_eligible = all_decode && all_sample_greedy && n_sample > 0u &&
                                    engine.w_lm_head && engine.final_norm;
#if KIMI_TURBO_BATCH_EDV
        stage_edv_segments();
#endif
#if KIMI_TURBO_DECODE_DYNK
        stage_dynk_segments();
#endif
        b_cap = batch_launch_rows(B, has_tree_spec, graph_eligible);
        s_cap = S;

        for (uint32_t r = B; r < b_cap && prep_rc == KIMI_BATCH_OK; r++) {
            hs.toks[r]          = 0u;
            hs.kda_in[r]        = 0u;
            hs.kda_out[r]       = 0u;
            hs.ancestor_mask[r] = 0u;
            hs.node_depths[r]   = 0u;
        }
        hs.meta.num_seqs       = S;
        hs.meta.total_rows     = B;
        hs.meta.kv_world       = all_pages_replicated ? 1u : kv_world;
        hs.meta.kv_rank        = all_pages_replicated ? 0u : kv_rank;
        hs.meta.include_staged = include_staged;
        hs.meta.n_mla_total    = n_mla_total;
        hs.meta.max_lpt_pages  = ba.max_lpt_pages;
        hs.meta.dsa_needed_any = any_seq_needs_dsa ? 1u : 0u;
        hs.meta.uu_num_rows    = B;
        hs.meta.sample_count   = n_sample;
        hs.meta.max_b_stride   = BatchExecArena::MAX_B;
        hs.meta.uu_unique_cap  = CTX_V6_MAX_TREE_M * KIMI_IDX_KEEP;
        hs.meta.b_cap          = b_cap;
        hs.meta.s_cap          = s_cap;
        hs.meta.has_tree_spec  = has_tree_spec ? 1u : 0u;
        hs.meta.c1_kv_epoch    = 0u;

        if (prep_rc == KIMI_BATCH_OK && graph_eligible) {
            std::memset(&hs.step_state, 0, sizeof(hs.step_state));
            hs.step_state.active_rows = B;
            for (uint32_t r = 0u; r < B; r++) hs.step_state.tokens[r] = hs.toks[r];
        }

        max_blks_bkt = any_seq_needs_dsa ? kimi::dsa_blks_bucket(geometry.max_seq_blks) : 0u;
        batch_dsa_send_k = (any_seq_needs_dsa && engine.sharded_kv && engine.rdma_enabled)
            ? dsa_send_k_bucket(std::max<uint32_t>(1u, geometry.max_dsa_send_k_raw))
            : KIMI_IDX_KEEP;
        max_eff_bkt = (max_eff_keys <= 128u) ? 128u
            : ((max_eff_keys <= 256u) ? 256u
               : ((max_eff_keys <= 512u) ? 512u
                  : ((max_eff_keys <= 1024u) ? 1024u
                     : ((max_eff_keys <= 2048u) ? 2048u : 4096u))));

        auto own_keys_bucket = [](uint32_t k) -> uint32_t {
            if (k <= 608u)   return 608u;    // 1 AUX round/layer
            if (k <= 1216u)  return 1216u;   // 2 AUX rounds/layer
            if (k <= 2432u)  return 2432u;   // 4 AUX rounds/layer
            if (k <= 4864u)  return 4864u;   // 8 AUX rounds/layer
            if (k <= 9728u)  return 9728u;   // 16 AUX rounds/layer
            if (k <= 19456u) return 19456u;  // 32 AUX rounds/layer
            return 32768u;                   // 54 AUX rounds/layer
        };
        peak_batch_own_toks = 0u;
        for (uint32_t r = 0u; r < kv_world; r++) {
            if (geometry.batch_rk_tok_upper[r] > peak_batch_own_toks) peak_batch_own_toks = geometry.batch_rk_tok_upper[r];
        }
        const uint32_t max_own_upper = std::min<uint32_t>(
            b_cap * KIMI_IDX_KEEP, std::max<uint32_t>(peak_batch_own_toks, 1u));
        max_own_bkt = (engine.sharded_kv && engine.rdma_enabled) ? own_keys_bucket(max_own_upper) : 0u;

        if (prep_rc == KIMI_BATCH_OK && !use_decode_gemv && !batch.tree_log_decode && !KIMI_WIDE_DECODE_FAST && !ba.ensure_moe_sc()) {
            prep_rc = KIMI_BATCH_ERR_OOM;
        }
        dsa_need_realloc = false;
        batch_dsa_need_cap = 0u;
        if (any_seq_needs_dsa) {
            batch_dsa_need_cap = std::max<uint32_t>(
                geometry.max_dsa_keys_cap, max_blks_bkt * SCHED_PAGE_TOKENS);
            const uint32_t prev_synced_cap  = get_synced_dsa_scr_cap(&ba);
            const uint32_t prev_synced_rows = get_synced_dsa_scr_rows(&ba);
            dsa_need_realloc = ba.needs_dsa_score_scratch_realloc(batch_dsa_need_cap, std::min(b_cap, CTX_V6_MAX_TREE_M)) ||
                               (batch_dsa_need_cap > prev_synced_cap) ||
                               (std::min(b_cap, CTX_V6_MAX_TREE_M) > prev_synced_rows);
            if (prep_rc == KIMI_BATCH_OK) {
                if (dsa_need_realloc) {
                    engine.invalidate_batch_decode_graphs();
                }
                if (!ba.ensure_dsa_score_scratch(batch_dsa_need_cap, std::min(b_cap, CTX_V6_MAX_TREE_M), nullptr, st) ||
                    ba.dsa_scr_cap < max_blks_bkt * SCHED_PAGE_TOKENS) {
                    prep_rc = KIMI_BATCH_ERR_OOM;
                }
            }
        }
        if (prep_rc == KIMI_BATCH_OK) {
            if (cudaMemcpyAsync(ba.d_step_meta, &hs.meta, sizeof(BatchStepGpuMeta), cudaMemcpyHostToDevice, st) != cudaSuccess ||
                cudaMemcpyAsync(ba.d_toks, hs.toks, uint64_t(b_cap) * 4ull, cudaMemcpyHostToDevice, st) != cudaSuccess ||
                cudaMemcpyAsync(ba.d_kda_in, hs.kda_in, uint64_t(b_cap) * 4ull, cudaMemcpyHostToDevice, st) != cudaSuccess ||
                cudaMemcpyAsync(ba.d_kda_out, hs.kda_out, uint64_t(b_cap) * 4ull, cudaMemcpyHostToDevice, st) != cudaSuccess ||
                cudaMemcpyAsync(ba.d_kda_st, hs.kda_st, uint64_t(s_cap) * 4ull, cudaMemcpyHostToDevice, st) != cudaSuccess ||
                cudaMemcpyAsync(ba.d_kda_cnt, hs.kda_cnt, uint64_t(s_cap) * 4ull, cudaMemcpyHostToDevice, st) != cudaSuccess) {
                prep_rc = KIMI_BATCH_ERR_CUDA;
            } else if (has_tree_spec &&
                       (cudaMemcpyAsync(ba.d_ancestor_mask, hs.ancestor_mask, uint64_t(b_cap) * 4ull, cudaMemcpyHostToDevice, st) != cudaSuccess ||
                        cudaMemcpyAsync(ba.d_node_depths,   hs.node_depths,   uint64_t(b_cap) * 4ull, cudaMemcpyHostToDevice, st) != cudaSuccess)) {
                prep_rc = KIMI_BATCH_ERR_CUDA;
            } else if (graph_eligible &&
                       cudaMemcpyAsync(ba.d_batch_state, &hs.step_state, sizeof(KimiStepState),
                                       cudaMemcpyHostToDevice, st) != cudaSuccess) {
                prep_rc = KIMI_BATCH_ERR_CUDA;
#if KIMI_TURBO_BATCH_EDV
            } else if (edv_batch &&
                       cudaMemcpyAsync(engine.d_edv_segs, &hs.edv_segs, sizeof(MoeEdvSegments),
                                       cudaMemcpyHostToDevice, st) != cudaSuccess) {
                prep_rc = KIMI_BATCH_ERR_CUDA;
#endif
            } else if (n_pf_writes > 0u) {
                if (cudaMemcpyAsync(ba.d_dsa_sr, hs.pf_sr, uint64_t(n_pf_writes) * 4ull, cudaMemcpyHostToDevice, st) != cudaSuccess ||
                    cudaMemcpyAsync(ba.d_dsa_pg, hs.pf_pg, uint64_t(n_pf_writes) * 4ull, cudaMemcpyHostToDevice, st) != cudaSuccess ||
                    cudaMemcpyAsync(ba.d_dsa_off, hs.pf_off, uint64_t(n_pf_writes) * 4ull, cudaMemcpyHostToDevice, st) != cudaSuccess) {
                    prep_rc = KIMI_BATCH_ERR_CUDA;
                }
            }
            if (prep_rc == KIMI_BATCH_OK && !ba.mark_h2d_dma(st)) prep_rc = KIMI_BATCH_ERR_CUDA;
        }

        tv_pre = prof_step ? clk::now() : clk::time_point{};
#if KIMI_SPEC_STEP_LOG > 0
        slog.fwd0 = clk::now();
#endif
    }

    struct Recorder;
    bool record_batched_step_body(bool in_graph, uint32_t eff_keys_arg, uint32_t blks_arg,
                                  uint32_t max_own_bkt_arg, bool do_greedy_tail, ProfileAcc* timing);

    bool read_sampled_tokens(uint32_t count) const {
        const size_t bytes = sample_affinity
            ? offsetof(BatchReadback, router_ids) + count * KIMI_TOP_K * sizeof(uint32_t)
            : count * sizeof(uint32_t);
        return cudaMemcpyAsync(&staging->readback, ba.readback, bytes, cudaMemcpyDeviceToHost, st) == cudaSuccess;
    }

    // Gumbel-Max winners of sample rows off..off+count land in device memory at d_dst.
    bool sample_stochastic(uint32_t off, uint32_t count, uint32_t* d_dst, const __nv_bfloat16* logits) const {
        if (!engine.wait_h2d_pinned()) return false;
        for (uint32_t i = 0u; i < count; i++) engine.h_pinned_abs_pos[i] = sample_abs_pos[off + i];
        if (cudaMemcpyAsync(engine.d_abs_pos, engine.h_pinned_abs_pos, uint64_t(count) * sizeof(uint64_t),
                            cudaMemcpyHostToDevice, st) != cudaSuccess ||
            !engine.mark_h2d_pinned(st)) {
            return false;
        }
        for (uint32_t i = 0u; i < count; i++) {
            const auto& m = engine.batch_seqs[batch.seqs[sample_seq_idx[off + i]].seq_id];
            KimiLmHeadCertStatus gst = kimi_lmhead_sharded_gumbel_argmax_f64(
                reinterpret_cast<const uint16_t*>(logits + uint64_t(i) * engine.vocab_count),
                1u, engine.vocab_count, engine.vocab_offset, m.temp, m.seed,
                engine.d_abs_pos + i, engine.d_gumbel_pairs_f64 + i, st);
            if (gst != KIMI_LMHEAD_CERT_OK) return false;
        }
        if (engine.rdma_enabled) {
            launch_comm_v5_argmax_f64_allgather(engine.comm_mem, engine.d_gumbel_pairs_f64, nullptr, count,
                                                d_dst, COMM_V5_SLOT_ARGMAX_AG, st);
        } else {
            launch_extract_gumbel_f64_ids(engine.d_gumbel_pairs_f64, d_dst, count, st);
        }
        return cudaGetLastError() == cudaSuccess;
    }

#if KIMI_MLA_LOCAL_MIRROR
    uint32_t isolated_copy_sid() const {
        return S == 1u && copy_count[active_seqs[0]] ? active_seqs[0] : SCHED_INVALID_SEQ;
    }
#endif

    int32_t launch_forward() {
#if KIMI_MLA_LOCAL_MIRROR
        const uint32_t copy_sid = isolated_copy_sid();
        const uint32_t copy_pos = batch.rows[batch.seqs[0].row_start].abs_pos;
        copy_mirror = copy_sid != SCHED_INVALID_SEQ && engine.mirror_active(copy_sid, copy_pos);
#if KIMI_MLA_MIRROR_COMPACT
        // A cold Tier 1 runs eagerly after agreement on the plan.
        // Subsequent steps have
        // mirror_hi != nullptr and capture/replay the Tier-1 CUDA graph (bit 14) with 0 TCP votes.
        const bool tier1_cold = copy_mirror &&
                                copy_pos > mla_mirror::base_capacity &&
                                ba.mirror_hi == nullptr;
        if (tier1_cold) {
            graph_eligible = false;
            det_plan_sync  = true;
        }
#endif
#endif
        cudaGraphExec_t replay_exec = nullptr;
        KimiEngine::BatchDecodeGraphEntry  cold_entry{};
        bool has_cold_entry = false;
        bool log_cap = false;
        int64_t cap_free0 = -1, cap_free1 = -1;
        uint64_t cap_us = 0u;
        size_t cap_nodes = 0u;
        if (graph_eligible) {
            KimiEngine::BatchGraphKey key{};
            key.all_pages_replicated = all_pages_replicated;
            key.s_cap        = s_cap;
            key.b_cap        = b_cap;
            key.any_dsa      = any_seq_needs_dsa ? 1u : 0u;
            key.sharded_mode = (engine.sharded_kv && engine.rdma_enabled)
                ? 7u : 0u;
            key.max_blks_bkt = max_blks_bkt;
            key.max_eff_bkt  = (!all_pages_replicated && engine.sharded_kv && engine.rdma_enabled) ? (any_seq_needs_dsa ? batch_dsa_send_k : 0u) : max_eff_bkt;
            key.max_own_bkt  = max_own_bkt;
            const uint32_t eff_synced_cap  = any_seq_needs_dsa
                ? std::max<uint32_t>(get_synced_dsa_scr_cap(&ba), aligned_dsa_scr_cap(batch_dsa_need_cap)) : 0u;
            const uint32_t eff_synced_rows = any_seq_needs_dsa
                ? std::max<uint32_t>(get_synced_dsa_scr_rows(&ba), aligned_dsa_scr_rows(b_cap)) : 0u;
            key.dsa_scr_cap  = eff_synced_cap;
            key.dsa_scr_rows = eff_synced_rows;
            key.flags_bits   = 7u |
                               ((uint32_t(KimiEngine::opt_decode_split_shared) & 3u) << 3u) |
                               (batch.tree_log_decode << 9u) |
                               (has_tree_spec ? (1u << 5u) : 0u) |
                               (capture_taps  ? (1u << 6u) : 0u);

#if KIMI_C1_SHORT_UNFUSED
            // For a cached all-decode plan these are already key dimensions: S, row bucket and any_dsa.
            key.flags_bits |= uint32_t(short_decode()) << 7u;
#endif
#if KIMI_MLA_LOCAL_MIRROR
            if (copy_mirror) {
#if KIMI_MLA_MIRROR_COMPACT
                // Point ba.mirror to the already-allocated tier (0 TCP calls) so cold graph capture binds the
                // exact pointer & stride; owned Tier-1 release happens after run_plan_digest agrees.
                if (copy_pos <= mla_mirror::base_capacity) {
                    if (ba.mirror != ba.mirror_lo) {
                        ba.mirror     = ba.mirror_lo;
                        ba.mirror_cap = mla_mirror::base_capacity;
                        ba.mirror_state.len = 0u;
                    }
                } else if (ba.mirror_hi != nullptr && ba.mirror != ba.mirror_hi) {
                    ba.mirror     = ba.mirror_hi;
                    ba.mirror_cap = mla_mirror::capacity;
                    ba.mirror_state.len = 0u;
                }
#endif
                key.flags_bits |= 1u << 13u;
#if KIMI_MLA_MIRROR_COMPACT
                if (ba.mirror_cap > mla_mirror::base_capacity) key.flags_bits |= 1u << 14u;
#endif
#if !KIMI_MLA_LOCAL_MIRROR_CHECK
                key.max_own_bkt = 0u;
#endif
            }
#endif
            for (auto& e : engine.batch_graphs) {
                if (e.key == key) {
                    // Releasing an owned tier below can erase earlier entries in this vector.
                    replay_exec = e.exec;
                    e.last_use = ++engine.batch_graph_tick;
                    break;
                }
            }
            if (prep_rc == KIMI_BATCH_OK && !replay_exec) {
                cold_entry.key = key;
                cold_entry.last_use = ++engine.batch_graph_tick;
                reserve_batch_graphs(engine);
                // Evict before instantiating to keep the peak at the executable cap.
                if (kRawGraphCacheLegacy == 0) evict_batch_graphs_for_capture(engine, false, KIMI_BATCH_GRAPH_CACHE_CAP);
                log_cap = graph_capture_logged(engine.batch_graph_stats.captures + 1u);
                if (log_cap) cap_free0 = device_free_bytes();
                const auto cap_t0 = std::chrono::steady_clock::now();
                if (cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed) != cudaSuccess) {
                    prep_rc = KIMI_BATCH_ERR_CUDA;
                } else {
                    bool cap_ok = record_batched_step_body(true, max_eff_bkt, max_blks_bkt, max_own_bkt, true, nullptr);
                    if (cudaStreamEndCapture(st, &cold_entry.graph) != cudaSuccess || !cap_ok ||
                        cudaGraphInstantiate(&cold_entry.exec, cold_entry.graph, KIMI_GRAPH_INSTANTIATE_FLAGS) != cudaSuccess) {
                        if (cold_entry.exec) { cudaGraphExecDestroy(cold_entry.exec); cold_entry.exec = nullptr; }
                        if (cold_entry.graph) { cudaGraphDestroy(cold_entry.graph); cold_entry.graph = nullptr; }
                        prep_rc = KIMI_BATCH_ERR_CUDA;
                    } else {
                        if (log_cap) cap_nodes = graph_node_count(cold_entry.graph);
                        if (cold_entry.graph) { cudaGraphDestroy(cold_entry.graph); cold_entry.graph = nullptr; }
                        has_cold_entry = true;
                    }
                }
                cap_us = uint64_t(std::chrono::duration_cast<std::chrono::microseconds>(
                    std::chrono::steady_clock::now() - cap_t0).count());
                if (log_cap) cap_free1 = device_free_bytes();
            }
        }

        // A failed rank can have different scratch or graph state from its peers.
        // Close before choosing a digest that a healthy rank could skip.
        det_plan_sync = det_plan_sync || dsa_need_realloc || (graph_eligible && !replay_exec);
        auto abort_preparation = [&](int32_t rc) {
            abort_step(engine, rc);
            if (has_cold_entry && cold_entry.exec) cudaGraphExecDestroy(cold_entry.exec);
            if (any_seq_needs_dsa || kRawGraphCacheLegacy == 0) engine.invalidate_batch_decode_graphs();
            if (any_seq_needs_dsa) reset_synced_dsa_scr(&ba);
            return rc;
        };
        if (prep_rc != KIMI_BATCH_OK) return abort_preparation(prep_rc);
        if (engine.has_ctrl && det_plan_sync) {
            const int32_t drc = run_plan_digest(KIMI_BATCH_OK);
            if (drc != KIMI_BATCH_OK) return abort_preparation(drc);
            if (any_seq_needs_dsa && dsa_need_realloc) {
                note_synced_dsa_scr(&ba, batch_dsa_need_cap, std::min(b_cap, CTX_V6_MAX_TREE_M));
            }
        } else if (any_seq_needs_dsa && dsa_need_realloc) {
            note_synced_dsa_scr(&ba, batch_dsa_need_cap, std::min(b_cap, CTX_V6_MAX_TREE_M));
        }

#if KIMI_MLA_LOCAL_MIRROR
        if (copy_mirror) {
            const KimiFastStatus mrc = engine.prepare_mirror(seq_prev_pos[0]);
#if KIMI_MLA_MIRROR_COMPACT
            if (mrc == KIMI_FAST_ERR_OOM && !graph_eligible) {
                copy_mirror = false;
                ba.mirror_state.len = 0u;
            } else
#endif
            if (mrc != KIMI_FAST_OK) {
                if (has_cold_entry && cold_entry.exec) cudaGraphExecDestroy(cold_entry.exec);
                const int32_t err_rc = (mrc == KIMI_FAST_ERR_RDMA) ? KIMI_BATCH_ERR_RDMA : KIMI_BATCH_ERR_CUDA;
                return fail_fast_closed(err_rc, "copy_mirror_fill");
            }
        }
#if KIMI_MLA_MIRROR_COMPACT
        else if ((copy_sid != SCHED_INVALID_SEQ || !engine.c1_pass_state.open) &&
                 ba.needs_mirror_hi_release()) {
            ba.mirror_state.len = 0u;
            engine.release_mirror_hi();
        }
#endif
#endif
        if (graph_eligible) {
            if (!replay_exec) {
                if (kRawGraphCacheLegacy != 0) evict_batch_graphs_for_capture(engine, false, KIMI_BATCH_GRAPH_CACHE_CAP);
                engine.batch_graphs.push_back(cold_entry);
                engine.batch_graph_stats.captures++;
                engine.batch_graph_stats.capture_us += cap_us;
                if (log_cap) {
                    log_graph_capture(engine, "batch", engine.batch_graph_stats, cold_entry.key, cap_nodes, cap_us,
                                      cap_free0, cap_free1);
                }
            }
            if (prof) {
                if (!record_batched_step_body(true, max_eff_bkt, max_blks_bkt, max_own_bkt, true, prof))
                    return fail_fast_closed(KIMI_BATCH_ERR_CUDA, "profiled_batch_body");
            } else {
                const auto exec = replay_exec ? replay_exec : engine.batch_graphs.back().exec;
                if (cudaGraphLaunch(exec, st) != cudaSuccess) return fail_fast_closed(KIMI_BATCH_ERR_CUDA);
                graph_mode = replay_exec ? 'r' : 'c';
                if (replay_exec) ++engine.batch_graph_stats.replays;
            }
        } else {
            if (!record_batched_step_body(false, max_eff_keys, max_blks_bkt, max_own_bkt, all_sample_greedy, prof)) {
                return fail_fast_closed(KIMI_BATCH_ERR_CUDA, "record_batched_step_body");
            }
            if (n_sample > 0u && engine.w_lm_head && engine.final_norm && !all_sample_greedy &&
                n_sample <= KIMI_MAX_DECODE_M) {
                ProfileStages sampling{prof, st};
                if (!sample_stochastic(0, n_sample, ba.readback->tokens, engine.logits_local) ||
                    !read_sampled_tokens(n_sample)) return fail_fast_closed(KIMI_BATCH_ERR_CUDA);
                sampling.cut(ProfileAcc::B_SAMPLE);
            }
        }

        if (lp_cnt > 0u && engine.w_lm_head && engine.final_norm) {
            // Wide steps re-gather the logprob rows contiguously and stage their winners in d_out_tokens.
            const bool wide_lp = n_sample > KIMI_MAX_DECODE_M;
            if (engine.enqueue_extract_logprobs(wide_lp ? nullptr : lp_row_indices,
                                                wide_lp ? engine.d_out_tokens : ba.readback->tokens,
                                                lp_cnt, lp_max_k, st) != KIMI_FAST_OK) {
                return fail_fast_closed(KIMI_BATCH_ERR_CUDA, "enqueue_extract_logprobs");
            }
        }

#if KIMI_C1_SHORT_UNFUSED_CHECK
        if (short_decode()) {
            if (!engine.short_check_report(false)) return fail_fast_closed(KIMI_BATCH_ERR_CUDA, "short_check");
        } else
#endif
        if (cudaStreamSynchronize(st) != cudaSuccess) return fail_fast_closed(KIMI_BATCH_ERR_CUDA, "post_fwd_sync");
        if (engine.comm && kimi_comm_v5_get_error(engine.comm) != COMM_V5_OK) return KIMI_BATCH_ERR_RDMA;
        // Stream is synchronized: deterministically drain all completed prior-step GPU epoch events
        // (<= batch.step_epoch - 1) across all ranks before commit_batch (0 extra syncs!).
        if (engine.has_ctrl && batch.step_epoch > 0ull) {
            sched_v7_reclaim_retired_slots(engine.sched, batch.step_epoch - 1ull);
            // No agreement follows before the next step's drafter collectives: stop here on a fault.
            if (sched_v7_fault_status(engine.sched) != SCHED_OK) return fail_fast_closed(KIMI_BATCH_ERR_CUDA, "sched_fault");
        }

        tv_fwd = prof_step ? clk::now() : clk::time_point{};
#if KIMI_SPEC_STEP_LOG > 0
        slog.fwd1 = clk::now();
#endif
        return KIMI_BATCH_OK;
    }

    float* log_base(uint32_t layer) const {
        return B > KIMI_MAX_DECODE_M ? engine.kda_states[layer] : engine.kda_tree_logs[layer];
    }

    __nv_bfloat16* history_base(uint32_t layer) const {
        if (B <= KIMI_MAX_DECODE_M) return engine.conv_tree_hist[layer];
        return reinterpret_cast<__nv_bfloat16*>(log_base(layer) +
            SCHED_MAX_BATCH_ROWS * KIMI_HEADS_TP6 * KIMI_KDA_LOG_STRIDE);
    }

    int32_t verify_and_commit(BatchCommit& result) {
        uint32_t sampled_toks[SCHED_MAX_BATCH_ROWS] = {};
        for (uint32_t i = 0u; i < n_sample; i++)
            sampled_toks[i] = n_sample > KIMI_MAX_DECODE_M ? staging->sampled[i] : staging->readback.tokens[i];
        for (uint32_t i = 0u; i < n_active; i++) {
            engine.batch_seqs[active_seqs[i]].last_logprobs.clear();
        }
        int32_t lp_rc = KIMI_BATCH_OK;
        if (lp_cnt > 0u && engine.cfg.rank == 0u && engine.w_lm_head && engine.final_norm) {
            uint32_t lp_toks[SCHED_MAX_SEQS] = {};
            for (uint32_t j = 0u; j < lp_cnt; j++) {
                lp_toks[j] = sampled_toks[lp_row_indices[j]];
            }
            std::vector<KimiTokenLogprob> merged_lp;
            KimiFastStatus fst = engine.finalize_logprobs_host(lp_cnt, lp_top_ks, lp_toks, &merged_lp);
            if (fst != KIMI_FAST_OK) {
                lp_rc = int32_t(fst);
            } else {
                for (uint32_t j = 0u; j < lp_cnt && j < uint32_t(merged_lp.size()); j++) {
                    engine.batch_seqs[lp_seq_ids[j]].last_logprobs.push_back(merged_lp[j]);
                }
            }
        }
        if (lp_cnt > 0u && engine.w_lm_head && engine.final_norm && engine.has_ctrl) {
            lp_rc = engine.sync_ctrl_status(lp_rc);
        }
        if (lp_rc != KIMI_BATCH_OK) return lp_rc;

        for (uint32_t si = 0u; si < S; si++) {
            auto& cm = result.commits[si];
            uint32_t sid = batch.seqs[si].seq_id;
            uint32_t rs  = batch.seqs[si].row_start;
            uint32_t rc  = batch.seqs[si].row_count;
            auto& m      = engine.batch_seqs[sid];
            cm.seq_id     = sid;
            cm.finish_seq = 0u;

            if (batch.seqs[si].is_prefill != 0u) {
                cm.accepted_count = rc;
                for (uint32_t k = 0u; k < rc; k++) {
                    cm.accepted_rows[k]   = rs + k;
                    cm.accepted_tokens[k] = batch.rows[rs + k].token_id;
                }
                cm.winning_kda_slot = batch.rows[rs + rc - 1u].kda_out_slot;
                if (seq_sample_count[si] > 0u) {
                    uint32_t tok0 = sampled_toks[seq_sample_offset[si]];
                    cm.bonus_token          = tok0;
                    result.seq_emitted_toks[si][0] = tok0;
                    result.seq_emitted_cnt[si]     = 1u;
                }
            } else if (copy_count[sid] && rc > 1u) {
                const uint32_t k = commit_copy_prefix(batch.rows, rs, std::min(rc, engine.wide_commit_limit),
                    sampled_toks + seq_sample_offset[si], cm, result.seq_emitted_toks[si]);
                result.seq_emitted_cnt[si] = k;
                result.seq_drafted_cnt[si] = rc - 1;
                result.seq_acc_draft[si] = k - 1;
            } else if (seq_tree_idx[sid] >= 0 && rc > 1u) {
                const auto& tree = batch_trees[seq_tree_idx[sid]];
                uint32_t acc_draft_buf[KIMI_MAX_DECODE_M] = {};
                uint32_t acc_path_buf[KIMI_MAX_DECODE_M]  = {};
                uint32_t n_draft = 0u, bonus = 0u;
                // sampled_toks + seq_sample_offset[si] holds exact greedy (T=0) OR coupled FP64
                // Philox4x32 Gumbel-Max (T>0) target argmax for every tree node 0..rc-1.
                if (dspark_tree_verify_lossless(
                        nullptr, sampled_toks + seq_sample_offset[si], KIMI_VOCAB, &tree,
                        DSPARK_VERIFY_GREEDY, 0.0f, 1.0f, 0u, 0ull, seq_prev_pos[si],
                        acc_draft_buf, acc_path_buf, &n_draft, &bonus) != KIMI_FAST_OK) {
                    return fail_fast_closed(KIMI_BATCH_ERR_STATE);
                }
                uint32_t total_out = n_draft + 1u;
                if (total_out > rc) total_out = rc;
                if (total_out > KIMI_BATCH_MAX_STEP_TOKENS) total_out = KIMI_BATCH_MAX_STEP_TOKENS;
                if (m.max_tokens > 0u && m.generated < m.max_tokens) {
                    uint32_t rem_gen = m.max_tokens - m.generated;
                    if (total_out > rem_gen) {
                        total_out = rem_gen;
                        if (n_draft >= total_out) {
                            bonus   = acc_draft_buf[total_out - 1u];
                            n_draft = total_out - 1u;
                        }
                    }
                }
                cm.accepted_count = total_out;
                for (uint32_t k = 0u; k < total_out; k++) {
                    uint32_t node = acc_path_buf[k];
                    cm.accepted_rows[k]   = rs + node;
                    cm.accepted_tokens[k] = tree.tokens[node];
                }
                cm.winning_kda_slot = batch.rows[rs + acc_path_buf[total_out - 1u]].kda_out_slot;
                cm.bonus_token      = bonus;

                for (uint32_t k = 0u; k < n_draft; k++) result.seq_emitted_toks[si][k] = acc_draft_buf[k];
                result.seq_emitted_toks[si][n_draft] = bonus;
                result.seq_emitted_cnt[si]           = total_out;
                result.seq_drafted_cnt[si]           = (tree.num_nodes > 1u) ? (tree.num_nodes - 1u) : 0u;
                result.seq_acc_draft[si]             = n_draft;
            } else {
                uint32_t tok = sampled_toks[seq_sample_offset[si]];
                cm.accepted_count       = 1u;
                cm.accepted_rows[0]     = rs;
                cm.accepted_tokens[0]   = batch.rows[rs].token_id;
                cm.winning_kda_slot     = batch.rows[rs].kda_out_slot;
                cm.bonus_token          = tok;
                result.seq_emitted_toks[si][0] = tok;
                result.seq_emitted_cnt[si]     = 1u;
            }
#if KIMI_TURBO_CONTROL_VETO
            if (engine.turbo && !batch.seqs[si].is_prefill)
                m.veto.trim_batch(engine.edv_special_ids, result.seq_emitted_toks[si], result.seq_emitted_cnt[si],
                                  result.seq_acc_draft[si], cm, batch.rows, engine.veto_stats);
#endif
        }
#if KIMI_TURBO_BATCH_EDV || KIMI_TURBO_DECODE_DYNK
        // Batched EDV and dynamic K: a slice that commits any draft row of a filtered tree (accepted_count > 1)
        // makes its sequence's KV pages and KDA state depend on that tree, so it stops publishing to the exact prefix
        // caches (RAM radix, NVMe) before the commit below can register a block. Root-only commits stay exact. The
        // arming and accepted counts are identical on every rank, so the caches stay in lockstep.
        for (uint32_t si = 0u; si < S; si++) {
            const uint32_t sid = batch.seqs[si].seq_id;
            bool filtered = false;
#if KIMI_TURBO_BATCH_EDV
            filtered |= edv_seq_armed[si];
#endif
#if KIMI_TURBO_DECODE_DYNK
            filtered |= dynk_armed[si];
#endif
            if (!filtered || result.commits[si].accepted_count <= 1u ||
                sched_v7_seq_prefix_publish_allowed(engine.sched, sid) == 0u) {
                continue;
            }
            if (sched_v7_seq_disable_prefix_publish(engine.sched, sid) != SCHED_OK) {
                return fail_fast_closed(KIMI_BATCH_ERR_STATE, "edv_disable_prefix_publish");
            }
        }
#endif
        cudaStream_t commit_stream = st;
        const float* logs = nullptr;
        const __nv_bfloat16* histories = nullptr;
        uint64_t stride = 0u;
        if (batch.tree_log_decode) {
            logs = log_base(0);
            histories = history_base(0);
            if (engine.kda_tree_logs.size() > 1u)
                stride = uintptr_t(log_base(1)) - uintptr_t(logs);
            if (cudaEventRecord(engine.ev_split, st) != cudaSuccess ||
                cudaStreamWaitEvent(engine.stream_side, engine.ev_split, 0) != cudaSuccess)
                return fail_fast_closed(KIMI_BATCH_ERR_CUDA);
            commit_stream = engine.stream_side;
            // Host allocations inside the scheduler can throw before the event is recorded.
            engine.side_commit_fence = KimiEngine::SideCommitFence::drain_stream;
        }
        const SchedStagedKv kv{ba.stage_mla, dsa_slab ? ba.stage_dsa : nullptr, BatchExecArena::MAX_B};
        ProfileStages commit{prof, commit_stream};
        SchedStatus cst = sched_v7_commit_staged_batch(engine.sched, &batch, result.commits, S, 1u,
                                                       &kv, logs, histories, stride, commit_stream);
        commit.cut(ProfileAcc::B_KV_KDA_COMMIT);
        // This step is dropped after an admission or host-allocation rejection, so retire its
        // pending slots before the sequences are replanned. In-place roots cannot be retired.
        const bool commit_oom = (cst == SCHED_ERR_OOM);
        if (cst == SCHED_ERR_ADMISSION || commit_oom) {
            const SchedStatus ast = sched_v7_abandon_batch(engine.sched, &batch, commit_stream);
            if (ast != SCHED_OK && !commit_oom) cst = ast;
        }
#if KIMI_MLA_LOCAL_MIRROR
        if (copy_mirror && cst == SCHED_OK &&
            engine.append_copy_mirror(active_seqs[0], seq_prev_pos[0], result.commits[0].accepted_count, n_mla_total,
                                      commit_stream) != cudaSuccess) cst = SCHED_ERR_CUDA;
#if KIMI_MLA_LOCAL_MIRROR_CHECK
        if (copy_mirror && cst == SCHED_OK && ba.mirror_state.len &&
            engine.check_mirror_append(sched_v7_get_seq_page_table_dev(engine.sched, active_seqs[0]),
                                       seq_prev_pos[0], result.commits[0].accepted_count, commit_stream) != cudaSuccess)
            cst = SCHED_ERR_CUDA;
#endif
#endif
        if (batch.tree_log_decode && !engine.finish_side_commit())
            return fail_fast_closed(KIMI_BATCH_ERR_CUDA);
        if (cst == SCHED_ERR_CUDA) return fail_fast_closed(KIMI_BATCH_ERR_CUDA, "sched_commit_cuda");
        // Post-forward commit failure can be rank-local (another rank may commit and update IRLS).
        // Fail the communicator closed in TP6 so ranks never continue with split commit or IRLS state.
        if (cst == SCHED_ERR_ADMISSION) return fail_fast_closed(KIMI_BATCH_ERR_ADMISSION, "sched_commit_admission");
        if (commit_oom) return fail_fast_closed(KIMI_BATCH_ERR_OOM, "sched_commit_oom");
        if (cst != SCHED_OK) return fail_fast_closed(KIMI_BATCH_ERR_STATE, "sched_commit_state");
        return KIMI_BATCH_OK;
    }

    int32_t copy_accepted_taps(const BatchCommit& result) {
        auto& hs = *staging;
        if (!ba.wait_h2d_dma()) return fail_fast_closed(KIMI_BATCH_ERR_CUDA);
        uint32_t n_tap_copies = 0u;
        for (uint32_t si = 0u; si < S; si++) {
            uint32_t sid = batch.seqs[si].seq_id;
            auto& m = engine.batch_seqs[sid];
            if (n_active == 1u && copy_count[sid]) m.resume_c1 = true;
            if (batch.seqs[si].is_prefill != 0u || m.dspark_slot < 0) continue;
            uint32_t acc_n = result.commits[si].accepted_count;
            if (!capture_taps) {
                // Large prefill chunk (B > 16) ran without tap capture -> advance kv_min_pos past gap.
                m.dspark_kv_min_pos  = seq_prev_pos[si] + acc_n;
                m.dspark_kv_len      = seq_prev_pos[si] + acc_n;
                m.dspark_pending_n   = 0u;
                m.dspark_pending_pos = m.dspark_kv_len;
                if (engine.dspark_ctx) dspark_tree_reset_slot(engine.dspark_ctx, uint32_t(m.dspark_slot), m.dspark_kv_min_pos);
                continue;
            }
            uint32_t dst_base = 0u;
            const bool projected = use_decode_gemv && engine.dspark_tap_overlap_active_for_pass(true);
            if (m.projected_taps == projected && m.dspark_pending_n > 0u &&
                m.dspark_pending_pos + m.dspark_pending_n == seq_prev_pos[si] &&
                m.dspark_pending_n + acc_n <= DSPARK_MULTI_MAX_TAPS_PER_SLOT) {
                dst_base = m.dspark_pending_n;
            } else {
                if (m.dspark_pending_n > 0u) {
                    m.dspark_kv_min_pos = seq_prev_pos[si];
                    if (engine.dspark_ctx) dspark_tree_reset_slot(engine.dspark_ctx, uint32_t(m.dspark_slot), seq_prev_pos[si]);
                }
                m.dspark_pending_pos = seq_prev_pos[si];
                m.dspark_pending_n   = 0u;
                dst_base = 0u;
            }
            m.projected_taps = projected;
            uint32_t skip = acc_n > DSPARK_MULTI_MAX_TAPS_PER_SLOT ? acc_n - DSPARK_MULTI_MAX_TAPS_PER_SLOT : 0u;
            if (skip) {
                m.dspark_pending_pos = m.dspark_kv_min_pos = seq_prev_pos[si] + skip;
                dspark_tree_reset_slot(engine.dspark_ctx, uint32_t(m.dspark_slot), m.dspark_kv_min_pos);
            }
            uint32_t copy_n = std::min<uint32_t>(acc_n, DSPARK_MULTI_MAX_TAPS_PER_SLOT - dst_base);
            for (uint32_t k = 0u; k < copy_n && n_tap_copies < SCHED_MAX_BATCH_ROWS; k++) {
                hs.tap_src_row[n_tap_copies]  = result.commits[si].accepted_rows[skip + k];
                hs.tap_dst_slot[n_tap_copies] = uint32_t(m.dspark_slot);
                hs.tap_dst_pos[n_tap_copies]  = dst_base + k;
                n_tap_copies++;
            }
            m.dspark_pending_n = dst_base + copy_n;
            m.dspark_kv_len    = seq_prev_pos[si] + acc_n;
        }

        if (n_tap_copies > 0u) {
            if (cudaMemcpyAsync(ba.d_tap_src_row,  hs.tap_src_row,  uint64_t(n_tap_copies) * 4ull, cudaMemcpyHostToDevice, st) != cudaSuccess ||
                cudaMemcpyAsync(ba.d_tap_dst_slot, hs.tap_dst_slot, uint64_t(n_tap_copies) * 4ull, cudaMemcpyHostToDevice, st) != cudaSuccess ||
                cudaMemcpyAsync(ba.d_tap_dst_pos,  hs.tap_dst_pos,  uint64_t(n_tap_copies) * 4ull, cudaMemcpyHostToDevice, st) != cudaSuccess) {
                return fail_fast_closed(KIMI_BATCH_ERR_CUDA);
            }
        }
        if (n_tap_copies > 0u && !ba.mark_h2d_dma(st)) {
            return fail_fast_closed(KIMI_BATCH_ERR_CUDA);
        }
        if (n_tap_copies > 0u) {
            const bool projected = use_decode_gemv && engine.dspark_tap_overlap_active_for_pass(true);
            batch_copy_dspark_taps_kernel<<<dim3(n_tap_copies, projected ? 1u : DSPARK_NUM_TAPS), 256, 0, st>>>(
                projected ? engine.dspark_ctx_all_bf16 : ba.dspark_taps, ba.dspark_acc_taps,
                ba.d_tap_src_row, ba.d_tap_dst_slot, ba.d_tap_dst_pos, n_tap_copies);
        }
        return KIMI_BATCH_OK;
    }

    void observe_batch_dspark_irls(const BatchCommit& result) {
        if (!engine.dspark_ctx) return;
        uint32_t total_obs = 0u;
        for (uint32_t si = 0u; si < S; si++) {
            const uint32_t sid = batch.seqs[si].seq_id;
            const uint32_t rc  = batch.seqs[si].row_count;
            if (batch.seqs[si].is_prefill != 0u || copy_count[sid] != 0u ||
                seq_tree_idx[sid] < 0 || rc <= 1u) {
                continue;
            }
            const auto& tree = batch_trees[seq_tree_idx[sid]];
            const uint32_t rs = batch.seqs[si].row_start;
            const uint32_t n_draft = result.seq_acc_draft[si];
            if (n_draft + 1u > result.commits[si].accepted_count || n_draft >= KIMI_MAX_DECODE_M) continue;
            uint32_t acc_path[KIMI_MAX_DECODE_M] = {};
            for (uint32_t k = 0u; k <= n_draft; k++) {
                acc_path[k] = result.commits[si].accepted_rows[k] - rs;
            }
            const uint32_t* toks = result.seq_emitted_toks[si];
            const uint32_t bonus = result.commits[si].bonus_token;
            const uint32_t sam_mask = seq_sam_mask[sid];
            if (auto* est = engine.seq_irls(sid)) {
                dspark_tree_observe_step(engine.dspark_ctx, est, &tree, toks, acc_path, n_draft, bonus, sam_mask);
            } else {
                total_obs += dspark_tree_observe_verify(engine.dspark_ctx, &tree, toks, acc_path, n_draft, bonus,
                                                        sam_mask);
            }
            if (auto* s = engine.seq_sams.get(sid)) {
                sam_grace_observe_path(s->sam, sam_mask, tree.num_nodes, acc_path, n_draft);
            }
        }
        // The shared estimator advances once per batch step, not once per sequence.
        if (total_obs > 0u) dspark_tree_step_irls(engine.dspark_ctx);
    }

#if KIMI_WIDE_COPY_ADAPTIVE
    void observe_wide_policy(const BatchCommit& result) {
        if (!engine.adaptive_wide) return;
        for (uint32_t si = 0; si < S; ++si) {
            const auto& seq = batch.seqs[si];
            if (seq.is_prefill) continue;
            const auto sid = seq.seq_id;
            auto& history = engine.batch_seqs[sid].wide_history;
            if (copy_count[sid]) {
                history.observe(seq.row_count, result.seq_acc_draft[si]);
                engine.committed_wide_rows = seq.row_count;
                engine.committed_wide_kept = result.seq_acc_draft[si];
            } else {
                const auto idx = seq_tree_idx[sid];
                history.narrow(seq.row_count, graph_eligible ? b_cap : B,
                               idx >= 0 ? &batch_trees[idx] : nullptr, result.seq_emitted_cnt[si]);
            }
        }
    }
#endif

    int32_t publish_results(const BatchCommit& result) {
#if KIMI_WIDE_COPY_ADAPTIVE
        observe_wide_policy(result);
#endif
#if KIMI_TURBO_DECODE_DYNK
        for (uint32_t si = 0; si < S; ++si) {
            if (dynk_armed[si]) engine.commit_dynk(engine.batch_seqs[batch.seqs[si].seq_id].dynk, result.seq_acc_draft[si]);
        }
#endif
        observe_batch_dspark_irls(result);
        if (prof_step && all_decode) {
            const auto tv_end = clk::now();
            double pre_ms = std::chrono::duration<double, std::milli>(tv_pre - tv_start).count();
            double fwd_ms = std::chrono::duration<double, std::milli>(tv_fwd - tv_pre).count();
            double kv_ms  = std::chrono::duration<double, std::milli>(tv_end - tv_fwd).count();
            double tot_ms = std::chrono::duration<double, std::milli>(tv_end - tv_start).count();
            uint32_t tot_emitted = 0u;
            for (uint32_t si = 0u; si < S; si++) tot_emitted += result.seq_emitted_cnt[si];
            if (engine.cfg.rank == 0u) {
                std::fprintf(stderr,
                    "[v8 profile r0] S=%u B=%u emit=%u sh=%d dsa=%d gr=%d spec=%d | pre=%.2f fwd=%.2f kv=%.2f total=%.2f ms (%.1f tok/s)\n",
                    S, B, tot_emitted, int(engine.sharded_kv), int(any_seq_needs_dsa), int(graph_mode == 'r'), int(has_tree_spec),
                    pre_ms, fwd_ms, kv_ms, tot_ms, (double(tot_emitted) * 1000.0) / std::max(tot_ms, 1e-3));
            }
            engine.opt_v8_profile_done = true;
        }

        if (sample_affinity) {
            // The target router merges the same TP allgather on every rank. Accepted
            // counts derive from the same global target winners, including at T > 0.
            SchedDraftHistory history[KIMI_MAX_DECODE_M];
            for (uint32_t i = 0; i < S; ++i) history[i] = engine.batch_seqs[batch.seqs[i].seq_id].draft_history;
            sched_v7_update_draft_history(&batch, result.commits, staging->readback.router_ids, history, KIMI_MAX_DECODE_M);
            for (uint32_t i = 0; i < S; ++i) engine.batch_seqs[batch.seqs[i].seq_id].draft_history = history[i];
        }

        uint32_t seq_new_pos[SCHED_MAX_SEQS] = {};
        uint32_t seq_res_flags[SCHED_MAX_SEQS] = {};
        for (uint32_t si = 0u; si < S; si++) {
            uint32_t sid = batch.seqs[si].seq_id;
            auto& m = engine.batch_seqs[sid];
            uint32_t new_pos = seq_prev_pos[si] + result.commits[si].accepted_count;
            seq_new_pos[si] = new_pos;
            if (m.prefix_hit_tokens > 0u) seq_res_flags[si] |= KIMI_BATCH_RES_PREFIX_HIT;
            if (batch.seqs[si].is_prefill != 0u) {
                m.prefill_pos = new_pos;
                if (result.seq_emitted_cnt[si] > 0u) {
                    uint32_t tok0 = result.seq_emitted_toks[si][0];
                    m.in_decode        = true;
                    m.next_input_token = tok0;
                    m.generated       += 1u;
                    m.all_tokens.push_back(tok0);
                    if (m.max_tokens > 0u && m.generated >= m.max_tokens) {
                        seq_res_flags[si] |= KIMI_BATCH_RES_FINISHED;
                    }
                } else {
                    seq_res_flags[si] |= KIMI_BATCH_RES_PREFILLING;
                }
            } else {
                uint32_t nt = result.seq_emitted_cnt[si];
                if (nt > 0u) {
                    m.next_input_token = result.seq_emitted_toks[si][nt - 1u];
                    m.generated       += nt;
                    for (uint32_t k = 0u; k < nt; k++) {
                        m.all_tokens.push_back(result.seq_emitted_toks[si][k]);
                    }
                }
                if (m.max_tokens > 0u && m.generated >= m.max_tokens) {
                    seq_res_flags[si] |= KIMI_BATCH_RES_FINISHED;
                }
            }
        }
        // Committed tokens into each sequence's own SAM index; a long lag is caught up in bounded slices.
        for (uint32_t si = 0u; si < S; si++) {
            const uint32_t sid = batch.seqs[si].seq_id;
            if (auto* s = engine.seq_sams.get(sid)) {
                s->sync_step(engine.batch_seqs[sid].all_tokens, seq_new_pos[si], S);
                KIMI_SEQ_SAM_CHECK(s->size() <= seq_new_pos[si]);
            }
        }
        for (uint32_t i = 0u; i < n_active; i++) {
            uint32_t sid = active_seqs[i];
            auto& res = out_results[i];
            std::memset(&res, 0, sizeof(res));
            res.seq_id = sid;
            res.status = KIMI_BATCH_OK;
            res.kv_pos = engine.batch_seqs[sid].committed_pos();
            for (uint32_t si = 0u; si < S; si++) {
                if (batch.seqs[si].seq_id == sid) {
                    res.kv_pos                = seq_new_pos[si];
                    res.flags                 = seq_res_flags[si];
                    res.num_tokens            = result.seq_emitted_cnt[si];
                    for (uint32_t k = 0u; k < res.num_tokens && k < KIMI_BATCH_MAX_STEP_TOKENS; k++) {
                        res.tokens[k] = result.seq_emitted_toks[si][k];
                    }
                    if (res.num_tokens > KIMI_BATCH_MAX_STEP_TOKENS)
                        std::copy_n(result.seq_emitted_toks[si] + KIMI_BATCH_MAX_STEP_TOKENS,
                                    res.num_tokens - KIMI_BATCH_MAX_STEP_TOKENS, engine.result_tail[sid]);
                    res.drafted_tokens        = result.seq_drafted_cnt[si];
                    res.accepted_draft_tokens = result.seq_acc_draft[si];
                    break;
                }
            }
        }
#if KIMI_SPEC_STEP_LOG > 0
        log_step(result);
#endif
        return KIMI_BATCH_OK;
    }

#if KIMI_SPEC_STEP_LOG > 0
    // One log line in a fixed buffer; output past its end is dropped and the line is not printed.
    struct LogLine {
        char buf[6144];
        int  len = 0;
        bool ok() const { return len >= 0 && size_t(len) < sizeof(buf); }
        __attribute__((format(printf, 2, 3))) void add(const char* fmt, ...) {
            if (!ok()) return;
            va_list ap;
            va_start(ap, fmt);
            const int w = std::vsnprintf(buf + len, sizeof(buf) - size_t(len), fmt, ap);
            va_end(ap);
            len = w < 0 ? -1 : len + w;
        }
        void print() const {
            if (ok()) std::fprintf(stderr, "%s\n", buf);
        }
    };

    void log_allocation(const SchedDraftCandidate* c, const uint32_t* alloc, uint32_t n, uint32_t lim, bool wide) {
        slog.rule   = wide ? 'r' : 'w';
        slog.lim    = lim;
        slog.n_cand = std::min<uint32_t>(n, DSPARK_MULTI_KV_SLOTS);
        for (uint32_t i = 0u; i < slog.n_cand; i++) {
            slog.sid[i]    = c[i].seq_id;
            slog.acc_q8[i] = c[i].history.acceptance_q8;
            slog.exp_q4[i] = c[i].history.experts_q4;
            slog.req[i]    = c[i].max_rows;
            slog.alloc[i]  = alloc[i];
        }
    }

    static double log_us(clk::time_point a, clk::time_point b) {
        if (a == clk::time_point{} || b == clk::time_point{}) return -1.0;
        return std::chrono::duration<double, std::micro>(b - a).count();
    }

    // Node arrays of a drafted tree: depths, path probability, draft probability, calibrated parent probability.
    static void log_tree_probs(LogLine& l, const DSparkDraftTree& t, uint32_t nodes) {
        for (uint32_t i = 0u; i < nodes; i++) l.add(i ? ",%u" : " dep=%u", t.depths[i]);
        for (uint32_t i = 0u; i < nodes; i++) l.add(i ? ",%.4f" : " pp=%.4f", double(t.path_prob[i]));
        for (uint32_t i = 0u; i < nodes; i++) l.add(i ? ",%.4f" : " dp=%.4f", double(t.draft_prob[i]));
        for (uint32_t i = 0u; i < nodes; i++) l.add(i ? ",%.4f" : " cal=%.4f", double(t.parent_cal_prob[i]));
    }

    // P2BTREE: the verified rows of one decoding stream, in batch row order (best-first for drafted trees).
    // kind: d = drafted tree, c = copy continuation (a chain), r = root only.
    void log_stream(unsigned long long n, uint32_t si, const BatchCommit& result) const {
        const auto& sl = batch.seqs[si];
        const uint32_t sid = sl.seq_id, rs = sl.row_start, rc = sl.row_count;
        const bool copy = copy_count[sid] != 0u;
        const DSparkDraftTree* t =
            (!copy && seq_tree_idx[sid] >= 0) ? &batch_trees[seq_tree_idx[sid]] : nullptr;
        if (t && t->num_nodes != rc) t = nullptr;
        uint32_t alloc = rc;
        for (uint32_t e = 0u; e < slog.n_cand; e++)
            if (slog.sid[e] == sid) alloc = slog.alloc[e];
        const auto& cm = result.commits[si];
        LogLine l;
        l.add("P2BTREE n=%llu seq=%u kv=%u alloc=%u rows=%u kind=%c out=%u sammask=0x%x", n, sid, seq_prev_pos[si],
              alloc, rc, copy ? 'c' : t ? 'd' : 'r', result.seq_emitted_cnt[si], t ? seq_sam_mask[sid] : 0u);
        for (uint32_t i = 0u; i < rc; i++) l.add(i ? ",%u" : " tok=%u", batch.rows[rs + i].token_id);
        for (uint32_t i = 0u; i < rc; i++)
            l.add(i ? ",%d" : " par=%d", t ? t->parents[i] : (copy && i ? int32_t(i) - 1 : -1));
        if (t) {
            log_tree_probs(l, *t, rc);
        } else {
            for (uint32_t i = 0u; i < rc; i++) l.add(i ? ",%u" : " dep=%u", copy ? i : 0u);
            l.add(" pp=- dp=- cal=-");
        }
        const uint32_t acc_n = std::min<uint32_t>(cm.accepted_count, rc);
        for (uint32_t k = 0u; k < acc_n; k++) l.add(k ? ",%u" : " acc=%u", cm.accepted_rows[k] - rs);
        for (uint32_t k = 0u; k < acc_n; k++) l.add(k ? ",%u" : " commit=%u", batch.rows[cm.accepted_rows[k]].token_id);
        l.add(" bonus=%u", cm.bonus_token);
        l.print();
    }

    // P2BSTEP: one line per batched step with at least one decoding stream. t_us is taken after the commit, as for
    // P2STEP, so intervals between consecutive lines of either kind are comparable. step_us runs from the start of
    // the step to here; fwd_us covers the target launch through its completion; launch is the row count the
    // target ran (the graph bucket when graphed); graph: r = replayed, c = captured this step, e = eager.
    // w=sid:acceptance_q8:experts_q4:rows_requested:rows_allocated per waterfill candidate.
    void log_step(const BatchCommit& result) {
        if (engine.cfg.rank != 0u || n_dec == 0u || g_spec_step_log_steps >= uint64_t(KIMI_SPEC_STEP_LOG)) return;
        const unsigned long long n = g_spec_step_log_steps++;
        const auto now = clk::now();
        const long long t_us =
            std::chrono::duration_cast<std::chrono::microseconds>(now.time_since_epoch()).count();
        LogLine l;
        l.add("P2BSTEP n=%llu t_us=%lld step_us=%.0f fwd_us=%.0f draft_us=%.0f od_us=%.0f streams=%u dec=%u pf=%u "
              "rows=%u launch=%u graph=%c rule=%c lim=%u",
              n, t_us, log_us(slog.t0, now), log_us(slog.fwd0, slog.fwd1), slog.draft_us, slog.od_us, S, n_dec, n_pf,
              B, graph_eligible ? b_cap : B, graph_mode, slog.rule, slog.lim);
        for (uint32_t e = 0u; e < slog.n_cand; e++)
            l.add(e ? ",%u:%u:%u:%u:%u" : " w=%u:%u:%u:%u:%u", slog.sid[e], slog.acc_q8[e], slog.exp_q4[e],
                  slog.req[e], slog.alloc[e]);
        if (!slog.n_cand) l.add(" w=-");
        l.print();
        for (uint32_t si = 0u; si < S; si++)
            if (batch.seqs[si].is_prefill == 0u) log_stream(n, si, result);
#if KIMI_BATCH_OVERDRAFT_LOG
        for (uint32_t q = 0u; q < slog.n_od; q++) {
            const auto& t = slog.od_trees[q];
            const uint32_t nodes = std::min<uint32_t>(t.num_nodes, DSPARK_MAX_TREE_NODES);
            uint32_t kv = 0u;
            for (uint32_t si = 0u; si < S; si++)
                if (batch.seqs[si].seq_id == slog.od_sid[q]) kv = seq_prev_pos[si];
            LogLine o;
            o.add("P2BOD n=%llu seq=%u kv=%u rows=%u", n, slog.od_sid[q], kv, nodes);
            for (uint32_t i = 0u; i < nodes; i++) o.add(i ? ",%u" : " tok=%u", t.tokens[i]);
            for (uint32_t i = 0u; i < nodes; i++) o.add(i ? ",%d" : " par=%d", t.parents[i]);
            log_tree_probs(o, t, nodes);
            o.print();
        }
#endif
    }
#endif

#if KIMI_BATCH_OVERDRAFT_LOG
    // Measurement only: drafts every stream drafted this step again, to its per-stream row cap, into slog.od_trees.
    // Runs on every rank (the drafter is tensor parallel) after the verified trees in batch_trees are final, and
    // never touches them. The first draft already ingested the pending taps, so this one ingests none: it writes no
    // slot KV and leaves each slot's valid end as it was (prepare_batch_drafts), so later drafts are unchanged.
    int32_t overdraft_for_log(const DSparkBatchSeqReq* dreqs, const uint32_t* sids, uint32_t count) {
        DSparkBatchSeqReq od[DSPARK_MULTI_KV_SLOTS] = {};
        slog.n_od = 0u;
        for (uint32_t q = 0u; q < count; q++) {
            uint32_t cap = dreqs[q].tree_budget;
            for (uint32_t e = 0u; e < slog.n_cand; e++)
                if (slog.sid[e] == sids[q]) cap = std::max(cap, slog.req[e]);
            od[q] = dreqs[q];
            od[q].n_pending_taps = 0u;
            od[q].tap_start_pos  = dreqs[q].anchor_pos;
            od[q].draft_len      = cap - 1u;
            od[q].tree_budget    = cap;
            od[q].max_depth      = cap - 1u;
            od[q].width_W        = std::min<uint32_t>(engine.dspark_cfg.width_W, cap - 1u);
            slog.od_sid[q]       = sids[q];
        }
        const auto t0 = clk::now();
        for (uint32_t begin = 0; begin < count;) {
            const bool projected = engine.batch_seqs[sids[begin]].projected_taps;
            uint32_t end = begin, rows = 0;
            while (end < count && end - begin < DSPARK_MULTI_MAX_SLOTS &&
                   rows + od[end].draft_len <= DSPARK_MAX_TREE_NODES &&
                   engine.batch_seqs[sids[end]].projected_taps == projected) {
                rows += od[end++].draft_len;
            }
            if (end == begin) return KIMI_BATCH_OK;  // nothing logged for this step
            auto build = projected ? dspark_tree_build_batched_projected_1pass : dspark_tree_build_batched_1pass;
            const KimiFastStatus status = build(engine.dspark_ctx, od + begin, end - begin,
                                                engine.dspark_cfg.use_confidence, engine.dspark_cfg.adaptive,
                                                slog.od_trees + begin, st);
            // Request validation is replicated: an invalid request is refused on every rank alike.
            if (status == KIMI_FAST_ERR_INVALID_ARG) return KIMI_BATCH_OK;
            if (status != KIMI_FAST_OK) {
                return fail_fast_closed(status == KIMI_FAST_ERR_RDMA ? KIMI_BATCH_ERR_RDMA : KIMI_BATCH_ERR_CUDA,
                                        "overdraft_for_log");
            }
            begin = end;
        }
        if (engine.rdma_enabled && engine.comm && kimi_comm_v5_get_error(engine.comm) != COMM_V5_OK)
            return fail_fast_closed(KIMI_BATCH_ERR_RDMA, "overdraft_comm_fault");
        slog.od_us = std::chrono::duration<double, std::micro>(clk::now() - t0).count();
        slog.n_od  = count;
        return KIMI_BATCH_OK;
    }
#endif
};

struct BatchStep::Recorder {
    const BatchStep& step;
    bool in_graph;
    uint32_t eff_keys_arg;
    uint32_t blks_arg;
    uint32_t max_own_bkt_arg;
    bool do_greedy_tail;
    ProfileAcc* timing;
    KimiEngine& engine = step.engine;
    BatchExecArena& ba = step.ba;
    cudaStream_t st = step.st;
    const uint32_t B_grid        = in_graph ? step.b_cap : step.B;
    const uint32_t S_grid        = in_graph ? step.s_cap : step.S;
    const uint32_t n_sample_grid = in_graph ? step.b_cap : step.n_sample;
    const KimiStepState* d_bs    = in_graph ? ba.d_batch_state : nullptr;
    ProfileStages stages{timing, st};
    uint32_t kda_idx = 0u, mla_idx = 0u, bank_cnt = 0u;

#if KIMI_L2_PF_WIDE
    const decode_l2::Windows* lookahead = nullptr;

    // Only the final piece of a split reduction precedes up_proj.
    decode_l2::Range ms_piece(uint32_t end) const {
        return lookahead && end == B_grid ? lookahead->ms : decode_l2::Range{};
    }
#endif

    bool fail_body(const char* where, uint32_t layer, int32_t code) {
        if (!in_graph || timing) abort_step(engine, KIMI_BATCH_ERR_CUDA);
        std::fprintf(stderr,
                     "[kimi_fast r%u] exec_batched_forward_v8 body failed at %s (l=%u S=%u B=%u B_grid=%u code=%d cuda=%s)\n",
                     engine.cfg.rank, where, layer, step.S, step.B, B_grid, code,
                     cudaGetErrorString(cudaPeekAtLastError()));
        return false;
    }

    bool run_fp8(const uint8_t* aq, const uint8_t* as, const uint8_t* w, const uint8_t* s,
                 __nv_bfloat16* out, uint32_t N, uint32_t K) {
        if (step.use_decode_gemv || step.batch.tree_log_decode || (KIMI_WIDE_DECODE_FAST != 0)) {
            Fp8Seg seg = {w, s, out, N};
            return launch_mxfp8_gemv_multi(aq, as, &seg, 1u, K, d_bs, B_grid, nullptr, st, engine.weights_v7_repacked);
        }
        return launch_mxfp8_prefill_gemm(aq, as, w, s, out, B_grid, N, K, st, engine.weights_v7_repacked);
    }

    // Routed c_ms of one piece (rows [off, off + m)) from its top-16 partials + routed RMSNorm + MXFP8 quant into
    // ba.routed_fp8 / ba.routed_sc: the default FP32 wire (m <= COMM_V5_MS_ROUTED_SLOT_ROWS), or the --turbo
    // BF16 wire (engine.cms_bf16, m <= 16).
    void routed_ms_fused(const __nv_bfloat16* norm_w, const float* partials, const uint32_t* ids,
                         const uint32_t* postwht_mask, uint32_t off, uint32_t m, const uint32_t* d_act,
                         const void* pf, uint32_t pf_b) {
#if KIMI_L2_PF_WIDE
        if (lookahead) ms_piece(off + m).assign(pf, pf_b);
#endif
        uint8_t* q  = ba.routed_fp8 + off * KIMI_ROUTED_HIDDEN;
        uint8_t* sc = ba.routed_sc + off * (KIMI_ROUTED_HIDDEN / 32u);
        if (engine.cms_bf16) {
            kimi_comm_v5_ar_bf16w_routed_norm_quant_fused(&engine.comm_mem, partials, ids, postwht_mask, nullptr,
                                                          norm_w, q, sc, nullptr, m, d_act,
                                                          COMM_V5_SLOT_MOE_SHARED_AR, pf, pf_b, st);
        } else {
            kimi_comm_v5_ar_f32_routed_norm_quant_fused_postwht(&engine.comm_mem, partials, ids, postwht_mask, norm_w,
                                                                q, sc, m, d_act, COMM_V5_SLOT_MOE_SHARED_AR, pf, pf_b,
                                                                st);
        }
    }

    bool record_kda(const LoadedLayer& L, uint32_t l) {
        if (step.use_decode_gemv || step.batch.tree_log_decode || (KIMI_WIDE_DECODE_FAST != 0)) {
            Fp8Seg segs[6] = {
                {L.w_qkvg,                     L.s_qkvg,                     ba.q_raw,  2048u},
                {L.w_qkvg + 2048ull * 7168ull, L.s_qkvg + 2048ull * 224ull,  ba.k_raw,  2048u},
                {L.w_qkvg + 4096ull * 7168ull, L.s_qkvg + 4096ull * 224ull,  ba.v_raw,  2048u},
                {L.w_qkvg + 6144ull * 7168ull, L.s_qkvg + 6144ull * 224ull,  ba.g_raw,  2048u},
                {L.w_fa,                       L.s_fa,                       ba.fa_out, 128u},
                {L.w_b,                        L.s_b,                        ba.b_out,  16u},
            };
            if (!launch_mxfp8_gemv_multi(ba.norm_fp8, ba.norm_sc, segs, 6u, KIMI_HIDDEN, d_bs, B_grid, nullptr, st, engine.weights_v7_repacked)) {
                return fail_body("kda_in_gemv", l, int32_t(KIMI_BATCH_ERR_CUDA));
            }
#if KIMI_L2_PF_WIDE && KIMI_L2_PF_WIDE_CHECK
            engine.check_attn_projection(ba.norm_fp8, ba.norm_sc, segs, 6u, d_bs, B_grid, st);
#endif
        } else {
            if (!run_fp8(ba.norm_fp8, ba.norm_sc, L.w_qkvg,                     L.s_qkvg,                     ba.q_raw, 2048u, KIMI_HIDDEN) ||
                !run_fp8(ba.norm_fp8, ba.norm_sc, L.w_qkvg + 2048ull * 7168ull, L.s_qkvg + 2048ull * 224ull,  ba.k_raw, 2048u, KIMI_HIDDEN) ||
                !run_fp8(ba.norm_fp8, ba.norm_sc, L.w_qkvg + 4096ull * 7168ull, L.s_qkvg + 4096ull * 224ull,  ba.v_raw, 2048u, KIMI_HIDDEN) ||
                !run_fp8(ba.norm_fp8, ba.norm_sc, L.w_qkvg + 6144ull * 7168ull, L.s_qkvg + 6144ull * 224ull,  ba.g_raw, 2048u, KIMI_HIDDEN) ||
                !run_fp8(ba.norm_fp8, ba.norm_sc, L.w_fa, L.s_fa, ba.fa_out, 128u, KIMI_HIDDEN) ||
                !run_fp8(ba.norm_fp8, ba.norm_sc, L.w_b,  L.s_b,  ba.b_out, 16u, KIMI_HIDDEN)) {
                return fail_body("kda_in_gemm", l, int32_t(KIMI_BATCH_ERR_CUDA));
            }
        }
#if KIMI_STATIC_ROW_FUSE_FB
        if (B_grid <= KIMI_MAX_DECODE_M) {
            if (!launch_mxfp8_gemv_bf16_in_k128(ba.fa_out, L.w_fb, L.s_fb, ba.fb_out, 2048u, d_bs, B_grid, st, engine.weights_v7_repacked)) {
                return fail_body("kda_fb_bf16_gemv", l, int32_t(KIMI_BATCH_ERR_CUDA));
            }
        } else {
            launch_act_quant_bf16_to_mxfp8(ba.fa_out, ba.fa_fp8, ba.fa_sc, B_grid, 128u, d_bs, st);
            if (!run_fp8(ba.fa_fp8, ba.fa_sc, L.w_fb, L.s_fb, ba.fb_out, 2048u, 128u)) {
                return fail_body("kda_fb_gemm", l, int32_t(KIMI_BATCH_ERR_CUDA));
            }
        }
#else
        launch_act_quant_bf16_to_mxfp8(ba.fa_out, ba.fa_fp8, ba.fa_sc, B_grid, 128u, d_bs, st);
        if (!run_fp8(ba.fa_fp8, ba.fa_sc, L.w_fb, L.s_fb, ba.fb_out, 2048u, 128u)) {
            return fail_body("kda_fb_gemm", l, int32_t(KIMI_BATCH_ERR_CUDA));
        }
#endif

        stages.cut(ProfileAcc::B_KDA_DENSE);
        if (step.batch.tree_log_decode) {
            SchedStatus kst = sched_v7_launch_batched_kda_tree_log(
                    engine.sched, ba.d_step_meta->seq_id, ba.d_step_meta->tree_parent, ba.d_kda_st, ba.d_kda_cnt,
                    S_grid, B_grid, kda_idx, ba.q_raw, ba.k_raw, ba.v_raw, ba.g_raw, ba.fb_out, ba.b_out,
                    L.conv_q, L.conv_k, L.conv_v, L.dt_bias, L.a_log, L.o_norm,
                    ba.kda_y_f32, ba.attn_out, ba.attn_fp8, ba.attn_sc,
                    step.log_base(kda_idx), step.history_base(kda_idx), st);
            if (kst != SCHED_OK) return fail_body("kda_tree_log", l, int32_t(kst));
        } else if (step.use_decode_gemv) {
            SchedStatus kst = sched_v7_launch_batched_kda_step_quant_splitv(
                    engine.sched, ba.d_kda_in, ba.d_kda_out, ba.d_kda_st, ba.d_kda_cnt,
                    S_grid, B_grid, kda_idx, ba.q_raw, ba.k_raw, ba.v_raw, ba.g_raw, ba.fb_out, ba.b_out,
                    L.conv_q, L.conv_k, L.conv_v, L.dt_bias, L.a_log, L.o_norm,
                    ba.kda_y_f32, ba.attn_out, ba.attn_fp8, ba.attn_sc, st);
            if (kst != SCHED_OK) return fail_body("kda_splitv", l, int32_t(kst));
        } else {
            SchedStatus kst = sched_v7_launch_batched_kda_step_quant_linear(
                    engine.sched, ba.d_kda_in, ba.d_kda_out, ba.d_kda_st, ba.d_kda_cnt,
                    S_grid, B_grid, kda_idx, ba.q_raw, ba.k_raw, ba.v_raw, ba.g_raw, ba.fb_out, ba.b_out,
                    L.conv_q, L.conv_k, L.conv_v, L.dt_bias, L.a_log, L.o_norm,
                    ba.attn_out, ba.attn_fp8, ba.attn_sc, st);
            if (kst != SCHED_OK) return fail_body("kda_linear", l, int32_t(kst));
        }
        kda_idx++;
        return true;
    }

    bool record_mla(const LoadedLayer& L, uint32_t l) {
        const bool layer_has_dsa = (step.any_seq_needs_dsa && L.w_idx_wq != nullptr && L.w_idx_w != nullptr && step.dsa_slab != nullptr);
        if (step.use_decode_gemv || step.batch.tree_log_decode || (KIMI_WIDE_DECODE_FAST != 0)) {
            Fp8Seg m_in[4] = {
                {L.w_qa, L.s_qa, ba.mla_qa, 1536u},
                {L.w_kva, L.s_kva, ba.mla_kva, 576u},
                {L.w_g, L.s_g, ba.g_raw, 2048u},
                {L.w_idx_wk, L.s_idx_wk, ba.dsa_k_raw, 128u},
            };
#if KIMI_MOE_DOWN_PIPELINED
            const bool projected = engine.mla_input(ba.norm_fp8, ba.norm_sc, m_in, L.w_idx_wk ? 4u : 3u, d_bs, B_grid, st, in_graph);
#else
            const bool projected = launch_mxfp8_gemv_multi(ba.norm_fp8, ba.norm_sc, m_in, L.w_idx_wk ? 4u : 3u, KIMI_HIDDEN, d_bs, B_grid, nullptr, st, engine.weights_v7_repacked);
#endif
            if (!projected) {
                return fail_body("mla_in_gemv", l, int32_t(KIMI_BATCH_ERR_CUDA));
            }
#if KIMI_L2_PF_WIDE && KIMI_L2_PF_WIDE_CHECK
            engine.check_attn_projection(ba.norm_fp8, ba.norm_sc, m_in, L.w_idx_wk ? 4u : 3u, d_bs, B_grid, st);
#endif
            if (layer_has_dsa) {
                Fp8Seg wseg = {L.w_idx_w, L.s_idx_w, ba.dsa_w, 32u};
                if (!launch_mxfp8_gemv_multi(ba.norm_fp8, ba.norm_sc, &wseg, 1u, KIMI_HIDDEN, d_bs, B_grid, nullptr, st, engine.weights_v7_repacked)) {
                    return fail_body("mla_dsa_w_gemv", l, int32_t(KIMI_BATCH_ERR_CUDA));
                }
            }
        } else {
            if (!run_fp8(ba.norm_fp8, ba.norm_sc, L.w_qa,  L.s_qa,  ba.mla_qa, 1536u, KIMI_HIDDEN) ||
                !run_fp8(ba.norm_fp8, ba.norm_sc, L.w_kva, L.s_kva, ba.mla_kva, 576u, KIMI_HIDDEN) ||
                !run_fp8(ba.norm_fp8, ba.norm_sc, L.w_g,   L.s_g,   ba.g_raw, 2048u, KIMI_HIDDEN) ||
                (L.w_idx_wk && !run_fp8(ba.norm_fp8, ba.norm_sc, L.w_idx_wk, L.s_idx_wk, ba.dsa_k_raw, 128u, KIMI_HIDDEN)) ||
                (layer_has_dsa && !run_fp8(ba.norm_fp8, ba.norm_sc, L.w_idx_w, L.s_idx_w, ba.dsa_w, 32u, KIMI_HIDDEN))) {
                return fail_body("mla_in_gemm", l, int32_t(KIMI_BATCH_ERR_CUDA));
            }
        }
        __nv_bfloat16* cur_stage_m = ba.stage_mla + uint64_t(mla_idx) * BatchExecArena::MAX_B * 576ull;
        __nv_bfloat16* cur_stage_d = ba.stage_dsa + uint64_t(mla_idx) * BatchExecArena::MAX_B * KIMI_IDX_DIM;
#if KIMI_STATIC_ROW_FUSE
        const bool has_dsa_k = (L.w_idx_wk != nullptr && L.idx_knorm_w != nullptr && L.idx_knorm_b != nullptr);
        if (const cudaError_t err = launch_mla_post_in_norms_fused(
                ba.mla_qa, L.q_norm, ba.mla_qr_fp8, ba.mla_qr_sc, ba.mla_kva, L.kv_norm, nullptr, cur_stage_m,
                has_dsa_k ? ba.dsa_k_raw : nullptr, L.idx_knorm_w, L.idx_knorm_b, nullptr, cur_stage_d,
                0u, engine.kv_cap, d_bs, B_grid, st); err != cudaSuccess) {
            return fail_body("mla_post_in_norms_fused", l, int32_t(KIMI_BATCH_ERR_CUDA));
        }
#else
        launch_rms_norm_quant(ba.mla_qa, L.q_norm, nullptr, ba.mla_qr_fp8, ba.mla_qr_sc, 1536u, d_bs, B_grid, st);
#endif
        if ((step.use_decode_gemv || step.batch.tree_log_decode || (KIMI_WIDE_DECODE_FAST != 0)) && layer_has_dsa) {
            Fp8Seg q_segs[2] = {
                {L.w_qb,     L.s_qb,     ba.mla_qb, 3072u},
                {L.w_idx_wq, L.s_idx_wq, ba.dsa_q,  4096u},
            };
            if (!launch_mxfp8_gemv_multi(ba.mla_qr_fp8, ba.mla_qr_sc, q_segs, 2u, 1536u, d_bs, B_grid, nullptr, st, engine.weights_v7_repacked)) {
                return fail_body("mla_qb_dsa_q_gemv", l, int32_t(KIMI_BATCH_ERR_CUDA));
            }
        } else {
            if (!run_fp8(ba.mla_qr_fp8, ba.mla_qr_sc, L.w_qb, L.s_qb, ba.mla_qb, 3072u, 1536u)) {
                return fail_body("mla_qb_gemm", l, int32_t(KIMI_BATCH_ERR_CUDA));
            }
            if (layer_has_dsa && !run_fp8(ba.mla_qr_fp8, ba.mla_qr_sc, L.w_idx_wq, L.s_idx_wq, ba.dsa_q, 4096u, 1536u)) {
                return fail_body("mla_idx_wq_gemm", l, int32_t(KIMI_BATCH_ERR_CUDA));
            }
        }
        stages.cut(ProfileAcc::B_MLA_DENSE);
        launch_mla_absorb_q(ba.mla_qb, L.kv_b_bf16, ba.mla_q_abs, ba.mla_q_pe, d_bs, B_grid, st, L.wuk_stride_rows);

#if !KIMI_STATIC_ROW_FUSE
        launch_mla_kv_norm_append(ba.mla_kva, L.kv_norm, nullptr, 0u, engine.kv_cap, d_bs, B_grid, st, cur_stage_m);
        if (L.w_idx_wk && L.idx_knorm_w && L.idx_knorm_b) {
            launch_dsa_k_norm_append(ba.dsa_k_raw, L.idx_knorm_w, L.idx_knorm_b, nullptr, 0u, engine.kv_cap, d_bs, B_grid, st, cur_stage_d);
        }
#endif

        const __nv_bfloat16* mla_base = nullptr;
        uint64_t page_stride = 0ull;
        if (sched_v7_get_mla_layer_view(engine.sched, mla_idx, &mla_base, &page_stride) != SCHED_OK) return false;
        const __nv_bfloat16* dsa_layer_base = step.dsa_slab
            ? (step.dsa_slab + uint64_t(mla_idx) * SCHED_PAGE_TOKENS * KIMI_IDX_DIM)
            : nullptr;
        const uint64_t dsa_page_stride = uint64_t(step.n_mla_total) * SCHED_PAGE_TOKENS * KIMI_IDX_DIM;

        const CtxV6BatchSeqMlaDesc*      d_md = ba.d_batch_mla_descs + uint64_t(mla_idx) * SCHED_MAX_SEQS;
        const CtxV6BatchDsaSeqDesc*      d_dd = ba.d_batch_dsa_descs + uint64_t(mla_idx) * SCHED_MAX_SEQS;
        CtxV6BatchGatheredSeqDesc*       d_gd = ba.d_batch_gath_descs + uint64_t(mla_idx) * SCHED_MAX_SEQS;

        const uint32_t batch_keys = step.batch.tree_log_decode ? std::max(eff_keys_arg, KIMI_IDX_KEEP) : eff_keys_arg;
        auto* paged_scratch = step.batch.tree_log_decode && !step.use_decode_gemv && engine.kv_cap <= 256u ?
            nullptr : &engine.mla_scratch;
        if (step.all_pages_replicated || !engine.sharded_kv || !engine.rdma_enabled) {
            if (layer_has_dsa) {
                KimiFastStatus dsa_st =
#if defined(KIMI_TURBO_DSA_TC) && KIMI_TURBO_DSA_TC
                    engine.turbo_dsa_tc()
                        ? ctx_v6_dsa_select_topk_strided_batched_tc(
                              dsa_layer_base, dsa_page_stride, step.max_local_kv_pages,
                              d_dd, ba.d_row_seq_map, S_grid, B_grid, blks_arg,
                              ba.dsa_q, ba.dsa_w, nullptr, KIMI_IDX_KEEP,
                              ba.dsa_scr_scores, ba.dsa_scr_pos, ba.dsa_scr_slots, ba.dsa_scr_cap,
                              ba.dsa_hist, ba.dsa_meta,
                              ba.dsa_loc_slots, ba.dsa_loc_pos, ba.dsa_loc_scores, ba.dsa_loc_counts, st)
                        :
#endif
                    ctx_v6_dsa_select_topk_strided_batched(
                        dsa_layer_base, dsa_page_stride, step.max_local_kv_pages,
                        d_dd, ba.d_row_seq_map, S_grid, B_grid, blks_arg,
                        ba.dsa_q, ba.dsa_w, nullptr, KIMI_IDX_KEEP,
                        ba.dsa_scr_scores, ba.dsa_scr_pos, ba.dsa_scr_slots, ba.dsa_scr_cap,
                        ba.dsa_hist, ba.dsa_meta,
                        ba.dsa_loc_slots, ba.dsa_loc_pos, ba.dsa_loc_scores, ba.dsa_loc_counts, st);
                if (dsa_st != KIMI_FAST_OK) {
                    return fail_body("dsa_select_replicated", l, int32_t(dsa_st));
                }
            }
            KimiFastStatus mst =
#if defined(KIMI_TURBO_MLA_TC) && KIMI_TURBO_MLA_TC
                engine.turbo_mla_tc()
                    ? ctx_v6_tree_mla_attend_partial_batched_tc(
                          mla_base, page_stride, d_md, ba.d_row_seq_map, S_grid, B_grid,
                          step.batch.tree_log_decode ? std::max(eff_keys_arg, KIMI_IDX_KEEP) : eff_keys_arg,
                          step.batch.tree_log_decode && !step.use_decode_gemv && engine.kv_cap <= 256u ?
                              nullptr : &engine.mla_scratch, ba.mla_q_abs, ba.mla_q_pe, ba.mla_out,
                          nullptr, nullptr, st)
                    :
#endif
                ctx_v6_tree_mla_attend_partial_batched_with_layout(CTX_V6_DESC_KEYS_ALIGNED16,
                    mla_base, page_stride, d_md, ba.d_row_seq_map, S_grid, B_grid,
                    batch_keys, paged_scratch, ba.mla_q_abs, ba.mla_q_pe, ba.mla_out,
                    nullptr, nullptr, st);
            if (mst != KIMI_FAST_OK) {
                return fail_body("mla_attend_partial_batched", l, int32_t(mst));
            }
        } else {
#if KIMI_REPL_HEAD_DEMOTE
            auto* wave_scratch = ctx_v6_batched_latent_scratch(paged_scratch, B_grid, batch_keys);
#else
            auto* wave_scratch = &engine.mla_scratch;
#endif
            if (layer_has_dsa) {
                KimiFastStatus dsa_st =
#if defined(KIMI_TURBO_DSA_TC) && KIMI_TURBO_DSA_TC
                    engine.turbo_dsa_tc()
                        ? ctx_v6_dsa_select_topk_strided_batched_tc(
                              dsa_layer_base, dsa_page_stride, step.max_local_kv_pages,
                              d_dd, ba.d_row_seq_map, S_grid, B_grid, blks_arg,
                              ba.dsa_q, ba.dsa_w, nullptr, KIMI_IDX_KEEP,
                              ba.dsa_scr_scores, ba.dsa_scr_pos, ba.dsa_scr_slots, ba.dsa_scr_cap,
                              ba.dsa_hist, ba.dsa_meta,
                              ba.dsa_loc_slots, ba.dsa_loc_pos, ba.dsa_loc_scores, ba.dsa_loc_counts, st)
                        :
#endif
                    ctx_v6_dsa_select_topk_strided_batched(
                        dsa_layer_base, dsa_page_stride, step.max_local_kv_pages,
                        d_dd, ba.d_row_seq_map, S_grid, B_grid, blks_arg,
                        ba.dsa_q, ba.dsa_w, nullptr, KIMI_IDX_KEEP,
                        ba.dsa_scr_scores, ba.dsa_scr_pos, ba.dsa_scr_slots, ba.dsa_scr_cap,
                        ba.dsa_hist, ba.dsa_meta,
                        ba.dsa_loc_slots, ba.dsa_loc_pos, ba.dsa_loc_scores, ba.dsa_loc_counts, st);
                // Phase 2a G6: Bounds/scratch pre-validated pre-loop; remove 24x per-MLA TCP sync!
                if (dsa_st != KIMI_FAST_OK) {
                    return fail_body("dsa_select_sharded", l, int32_t(dsa_st));
                }
                for (uint32_t r0 = 0u; r0 < B_grid; r0 += CTX_V6_MAX_TREE_M) {
                    uint32_t rw = std::min<uint32_t>(CTX_V6_MAX_TREE_M, B_grid - r0);
                    launch_comm_v5_dsa_topk_allgather_capped(
                        engine.comm_mem,
                        ba.dsa_loc_scores + uint64_t(r0) * KIMI_IDX_KEEP,
                        ba.dsa_loc_pos    + uint64_t(r0) * KIMI_IDX_KEEP,
                        ba.dsa_loc_slots  + uint64_t(r0) * KIMI_IDX_KEEP,
                        ba.dsa_loc_counts + r0,
                        rw, KIMI_IDX_KEEP, step.batch_dsa_send_k,
                        ba.dsa_rk_scores  + uint64_t(r0) * step.kv_world * KIMI_IDX_KEEP,
                        ba.dsa_rk_pos     + uint64_t(r0) * step.kv_world * KIMI_IDX_KEEP,
                        ba.dsa_rk_slots   + uint64_t(r0) * step.kv_world * KIMI_IDX_KEEP,
                        ba.dsa_rk_counts  + uint64_t(r0) * step.kv_world,
                        COMM_V5_SLOT_AUX, st);
                    // ctx_v6_dsa_merge_ranks_topk requires M <= CTX_V6_MAX_M (16); chunk in lockstep with allgather!
                    KimiFastStatus mrg_st = ctx_v6_dsa_merge_ranks_topk(
                        ba.dsa_rk_scores  + uint64_t(r0) * step.kv_world * KIMI_IDX_KEEP,
                        ba.dsa_rk_pos     + uint64_t(r0) * step.kv_world * KIMI_IDX_KEEP,
                        ba.dsa_rk_slots   + uint64_t(r0) * step.kv_world * KIMI_IDX_KEEP,
                        ba.dsa_rk_counts  + uint64_t(r0) * step.kv_world,
                        rw, engine.cfg.world_size, KIMI_IDX_KEEP,
                        ba.dsa_glb_slots  + uint64_t(r0) * KIMI_IDX_KEEP,
                        ba.dsa_glb_pos    + uint64_t(r0) * KIMI_IDX_KEEP,
                        ba.dsa_glb_scores + uint64_t(r0) * KIMI_IDX_KEEP,
                        ba.dsa_glb_counts + r0,
                        st);
                    if (mrg_st != KIMI_FAST_OK) {
                        return fail_body("dsa_merge_ranks_topk", l, int32_t(mrg_st));
                    }
                }
            }

#if KIMI_MLA_LOCAL_MIRROR
            if (step.copy_mirror && B_grid <= CTX_V6_MAX_TREE_M) {
                const auto rc = engine.attend_copy_mirror(mla_idx, B_grid, mla_base, page_stride,
                                                          step.max_local_kv_pages, max_own_bkt_arg);
                if (rc != KIMI_FAST_OK) return fail_body("mla_copy_mirror", l, int32_t(rc));
            } else
#endif
            if (in_graph) {
                // All-decode graph guarantees B_grid <= 16 -> 1 single UU wave with tight max_own_bkt!
                engine.launch_uu_and_compact_kv(
                    mla_base, page_stride, step.max_local_kv_pages,
                    0u, B_grid, 0u,
                    layer_has_dsa ? ba.dsa_glb_slots : nullptr,
                    layer_has_dsa ? ba.dsa_glb_counts : nullptr,
                    ba.d_kda_st, max_own_bkt_arg, true, ba.gathered_kv,
                    st, step.has_tree_spec ? ba.d_ancestor_mask : nullptr);
                KimiFastStatus gst =
#if defined(KIMI_TURBO_MLA_TC) && KIMI_TURBO_MLA_TC
                    engine.turbo_mla_tc()
                        ? ctx_v6_mla_attend_gathered_batched_tc(
                              d_gd, ba.d_row_seq_map, S_grid, B_grid, KIMI_IDX_KEEP,
                              wave_scratch, ba.mla_q_abs, ba.mla_q_pe, ba.mla_out, st)
                        :
#endif
                    ctx_v6_mla_attend_gathered_batched_with_layout(CTX_V6_DESC_KEYS_ALIGNED16,
                        d_gd, ba.d_row_seq_map, S_grid, B_grid, KIMI_IDX_KEEP,
                        wave_scratch, ba.mla_q_abs, ba.mla_q_pe, ba.mla_out, st);
                if (gst != KIMI_FAST_OK) {
                    return fail_body("mla_attend_gathered_graph", l, int32_t(gst));
                }
            } else {
                uint32_t s0 = 0u;
                while (s0 < step.S) {
                    const uint32_t seq_rc = step.batch.seqs[s0].row_count;
                    if (seq_rc > CTX_V6_MAX_TREE_M) {
                        const auto gst = engine.attend_wide_gathered_mla(mla_base, page_stride,
                            step.max_local_kv_pages, d_gd, s0, step.S, step.batch.seqs[s0].row_start, seq_rc,
                            step.seq_prev_pos[s0], step.peak_batch_own_toks, layer_has_dsa, st, wave_scratch
#if KIMI_MLA_LOCAL_MIRROR
                            , step.copy_mirror ? step.isolated_copy_sid() : SCHED_INVALID_SEQ, mla_idx, max_own_bkt_arg
#endif
                            );
                        if (gst != KIMI_FAST_OK) return fail_body("mla_attend_gathered_pf_subslice", l, int32_t(gst));
                        s0++;
                        continue;
                    }
                    uint32_t r0 = step.batch.seqs[s0].row_start;
                    uint32_t s1 = s0;
                    uint32_t rw = 0u;
                    uint32_t wave_comm_upper = 0u;
                    while (s1 < step.S) {
                        uint32_t rc = step.batch.seqs[s1].row_count;
                        if (s1 > s0 && rw + rc > CTX_V6_MAX_TREE_M) break;
                        rw += rc;
                        wave_comm_upper += rc * std::min<uint32_t>(KIMI_IDX_KEEP, step.seq_prev_pos[s1]);
                        s1++;
                    }
                    uint32_t upper_k = std::min<uint32_t>(
                        wave_comm_upper, std::max<uint32_t>(step.peak_batch_own_toks, 1u));
                    engine.launch_uu_and_compact_kv(
                        mla_base, page_stride, step.max_local_kv_pages,
                        r0, rw, r0,
                        layer_has_dsa ? (ba.dsa_glb_slots + uint64_t(r0) * KIMI_IDX_KEEP) : nullptr,
                        layer_has_dsa ? (ba.dsa_glb_counts + r0) : nullptr,
                        ba.d_kda_st, upper_k, false, ba.gathered_kv,
                        st, step.has_tree_spec ? ba.d_ancestor_mask : nullptr);
                    KimiFastStatus gst =
#if defined(KIMI_TURBO_MLA_TC) && KIMI_TURBO_MLA_TC
                        engine.turbo_mla_tc()
                            ? ctx_v6_mla_attend_gathered_batched_tc(
                                  d_gd, ba.d_row_seq_map + r0, step.S, rw, KIMI_IDX_KEEP,
                                  wave_scratch,
                                  ba.mla_q_abs + uint64_t(r0) * 16ull * 512ull,
                                  ba.mla_q_pe  + uint64_t(r0) * 16ull * 64ull,
                                  ba.mla_out   + uint64_t(r0) * 16ull * 512ull, st)
                            :
#endif
                        ctx_v6_mla_attend_gathered_batched_with_layout(CTX_V6_DESC_KEYS_ALIGNED16,
                            d_gd, ba.d_row_seq_map + r0, step.S, rw, KIMI_IDX_KEEP,
                            wave_scratch,
                            ba.mla_q_abs + uint64_t(r0) * 16ull * 512ull,
                            ba.mla_q_pe  + uint64_t(r0) * 16ull * 64ull,
                            ba.mla_out   + uint64_t(r0) * 16ull * 512ull, st);
                    if (gst != KIMI_FAST_OK) {
                        return fail_body("mla_attend_gathered_wave", l, int32_t(gst));
                    }
                    s0 = s1;
                }
            }
        }

        if (L.wuv_packed) {
            if (d_bs != nullptr || step.batch.tree_log_decode) {
                launch_mla_unabsorb_v_coalesced_state(ba.mla_out, L.wuv_packed, ba.g_raw,
                                                      ba.attn_out, ba.attn_fp8, ba.attn_sc, d_bs, B_grid, st);
            } else {
                kimi_v5::launch_mla_unabsorb_v_coalesced(ba.mla_out, L.wuv_packed, ba.g_raw,
                                                         ba.attn_out, ba.attn_fp8, ba.attn_sc, B_grid, st);
            }
        } else {
            launch_mla_unabsorb_v_gate_quant(ba.mla_out, L.kv_b_bf16, ba.g_raw,
                                             ba.attn_out, ba.attn_fp8, ba.attn_sc, d_bs, B_grid, st);
        }
        mla_idx++;
        return true;
    }

    void reduce_residual(__nv_bfloat16* prefix_ptr, const void* prefetch, uint32_t bytes, uint32_t slot,
                         ProfileAcc::Bucket bucket) {
        if (step.use_decode_gemv && engine.rdma_enabled) {
            uint32_t pf_bytes = prefetch ? std::min(bytes, DECODE_L2_PREFETCH_BYTES) : 0u;
            turbo_l2_prefetch_target(prefetch, pf_bytes);
            kimi_comm_v5_ar_bf16_fused_add_residual(&engine.comm_mem, ba.proj_out, prefix_ptr,
                B_grid * KIMI_HIDDEN, KIMI_HIDDEN, d_bs ? &d_bs->active_rows : nullptr,
                slot, prefetch, pf_bytes, st);
            stages.cut(bucket);
            return;
        }
        if (step.batch.tree_log_decode && engine.rdma_enabled) {
            // A decode slot holds 50 BF16 rows of 7168: one all-reduce up to B=50, two
            // balanced ones above. Each element is still summed in rank order.
            constexpr uint32_t slot_rows = COMM_V5_DECODE_SLOT_BYTES / (KIMI_HIDDEN * 2u);
            static_assert(slot_rows >= KIMI_MAX_DECODE_M, "a BF16 decode slot must hold 16 hidden rows");
            const uint32_t step_rows = balanced_piece_rows(B_grid, slot_rows);
            for (uint32_t r = 0; r < B_grid; r += step_rows) {
                const uint32_t rows = std::min(step_rows, B_grid - r);
                kimi_comm_v5_ar_bf16_fused_add_residual(&engine.comm_mem, ba.proj_out + r * KIMI_HIDDEN,
                    prefix_ptr + r * KIMI_HIDDEN, rows * KIMI_HIDDEN, KIMI_HIDDEN, nullptr,
                    slot, nullptr, 0u, st);
            }
            stages.cut(bucket);
            return;
        }
        if (engine.rdma_enabled) {
            for (uint32_t r = 0; r < B_grid; r += 32u) {
                uint32_t n = std::min(32u, B_grid - r);
                kimi_comm_v5_ar_bf16_fused(&engine.comm_mem, ba.proj_out + uint64_t(r) * KIMI_HIDDEN,
                    ba.ar_out + uint64_t(r) * KIMI_HIDDEN, n * KIMI_HIDDEN, slot, nullptr, 0u, st);
            }
            stages.cut(bucket);
        }
        launch_add_residual_bf16(prefix_ptr, engine.rdma_enabled ? ba.ar_out : ba.proj_out,
                                 nullptr, KIMI_HIDDEN, d_bs, B_grid, st);
        stages.cut(ProfileAcc::B_OTHER);
    }

    bool record_dense_ffn(const LoadedLayer& L, uint32_t l, __nv_bfloat16* prefix_ptr) {
        if (!run_fp8(ba.norm_fp8, ba.norm_sc, L.w_dense_gate, L.s_dense_gate, ba.dense_gate, 5632u, KIMI_HIDDEN) ||
            !run_fp8(ba.norm_fp8, ba.norm_sc, L.w_dense_up,   L.s_dense_up,   ba.dense_up,   5632u, KIMI_HIDDEN)) {
            return fail_body("dense_gate_up_gemm", l, int32_t(KIMI_BATCH_ERR_CUDA));
        }
        launch_situ_quant(ba.dense_gate, ba.dense_up, ba.dense_fp8, ba.dense_sc, 5632u, d_bs, B_grid, st);
        if (!run_fp8(ba.dense_fp8, ba.dense_sc, L.w_dense_down, L.s_dense_down, ba.proj_out, KIMI_HIDDEN, 5632u)) {
            return fail_body("dense_down_gemm", l, int32_t(KIMI_BATCH_ERR_CUDA));
        }
        stages.cut(ProfileAcc::B_DENSE_FFN);
        const LoadedLayer* next = l + 1u < engine.num_layers ? &engine.layers[l + 1u] : nullptr;
        reduce_residual(prefix_ptr, next ? (next->is_mla ? next->w_qa : next->w_qkvg) : nullptr,
#if KIMI_L2_PF_WIDE
                        next ? (next->is_mla ? 1536u : 8192u) * KIMI_HIDDEN : 0u,
#else
                        DECODE_L2_PREFETCH_BYTES,
#endif
                        COMM_V5_SLOT_MOE_SHARED_AR, ProfileAcc::B_COMM_MS);
        return true;
    }

#if KIMI_TURBO_PREFILL_DYNK
    bool filter_prefill_sequences(uint32_t layer) {
        if (!engine.turbo || !step.n_pf || !prefill_dynk::eligible_layer(layer)) return true;
        for (uint32_t i = 0; i < step.S; ++i) {
            const auto& seq = step.batch.seqs[i];
            const uint32_t prompt_len = uint32_t(engine.batch_seqs[seq.seq_id].prompt_tokens.size());
            const uint32_t rows = prefill_dynk::sequence_rows(seq.is_prefill, seq.row_count,
                                                               step.seq_prev_pos[i], prompt_len);
            if (!rows) continue;
            const uint32_t offset = seq.row_start * KIMI_TOP_K;
            if (!prefill_dynk::filter(ba.readback->router_ids + offset, ba.topk_gates + offset, rows, layer, st))
                return fail_body("dynk_prefill", layer, int32_t(KIMI_BATCH_ERR_CUDA));
        }
        return true;
    }
#endif

    bool record_moe_dispatch(const LoadedLayer& L, uint32_t l) {
        if (engine.tp6_sharded_moe_dense) {
            // Phase 2a B2: Overlap local router Top-16 on stream_side with down_proj on stream_main!
            if (cudaEventRecord(engine.ev_split, st) != cudaSuccess ||
                cudaStreamWaitEvent(engine.stream_side, engine.ev_split, 0) != cudaSuccess) {
                return fail_body("rtr_ev_split", l, int32_t(KIMI_BATCH_ERR_CUDA));
            }
            launch_router_bf16_local_topk16(ba.norm_bf16, L.w_router, L.router_bias,
                                            L.router_offset, L.router_count,
                                            ba.r_cands, ba.r_scr, d_bs, B_grid, engine.stream_side);
            if (cudaEventRecord(engine.ev_join, engine.stream_side) != cudaSuccess) {
                return fail_body("rtr_ev_join_rec", l, int32_t(KIMI_BATCH_ERR_CUDA));
            }
            if (!run_fp8(ba.norm_fp8, ba.norm_sc, L.w_down_proj, L.s_down_proj, ba.down_loc, L.down_count, KIMI_HIDDEN)) {
                return fail_body("down_proj_tp6_ov_gemm", l, int32_t(KIMI_BATCH_ERR_CUDA));
            }
            if (cudaStreamWaitEvent(st, engine.ev_join, 0) != cudaSuccess) {
                return fail_body("rtr_ev_join_wait", l, int32_t(KIMI_BATCH_ERR_CUDA));
            }
            stages.cut(ProfileAcc::B_RTR_DOWN);
            // One all-gather for every row: a row is ~1.4 KB, so 64 rows use ~90 KB of the
            // 704 KiB slot. Rows are unpacked and merged independently, as in 16-row pieces.
            const void* pf = step.use_decode_gemv ? L.shared_gate_k2 : nullptr;
            kimi_comm_v5_down_router_ag_fused_pf(
                &engine.comm_mem, &engine.dr_desc, ba.down_loc,
                reinterpret_cast<const CommV5RouterCand*>(ba.r_cands), ba.down_lat,
                nullptr, nullptr, ba.topk_gates, ba.readback->router_ids,
                B_grid, COMM_V5_SLOT_DOWN_ROUTER_AG, pf,
                pf ? std::min<uint32_t>(DECODE_L2_PREFETCH_BYTES, KIMI_BATCH_SH_K2_PREFETCH_BYTES) : 0u, st);
            stages.cut(ProfileAcc::B_COMM_DR);
        } else {
            launch_router_bf16_topk16(ba.norm_bf16, L.w_router, L.router_bias,
                                      ba.readback->router_ids, ba.topk_gates, ba.r_scr, d_bs, B_grid, st);
            if (!run_fp8(ba.norm_fp8, ba.norm_sc, L.w_down_proj, L.s_down_proj, ba.down_lat, KIMI_ROUTED_HIDDEN, KIMI_HIDDEN)) {
                return fail_body("down_proj_gemm", l, int32_t(KIMI_BATCH_ERR_CUDA));
            }
            stages.cut(ProfileAcc::B_RTR_DOWN);
        }
#if KIMI_TURBO_PREFILL_DYNK
        return filter_prefill_sequences(l);
#else
        return true;
#endif
    }

    // 17..64 verify rows. Every row's top-16 picks are grouped once, so an active expert
    // streams its weights once per 8 picking rows of the whole step instead of once per
    // 16-row tile. Groups of one expert are adjacent and run side by side.
    // Partials are [row, slot, 3584] over global rows and are folded in the same order
    // as the 16-row path. One decode comm slot holds 50 routed FP32 rows, so the default
    // routed all-reduce runs once up to B=50 and in balanced pieces above; the --turbo
    // BF16 wire keeps balanced pieces of at most 16 rows. Each row's bytes do not depend
    // on the piece split.
#if KIMI_MOE_DOWN_PIPELINED
    bool record_routed_wide(const LoadedLayer& L, bool fuse_routed, const MoeDecodeWht* moe_wht = nullptr)
#else
    void record_routed_wide(const LoadedLayer& L, bool fuse_routed, const MoeDecodeWht* moe_wht = nullptr)
#endif
    {
        const uint32_t max_g = B_grid * KIMI_TOP_K;
        const uint8_t* blobs = static_cast<const uint8_t*>(L.moe_tp6_buf.ptr);
#if !KIMI_WIDE_DECODE_FAST
        moe_wht = nullptr;
#endif
        launch_moe_group_dispatch_wide(ba.readback->router_ids, ba.topk_gates, ba.wide_groups, ba.wide_num_groups,
                                       B_grid, st, moe_wht, ba.down_lat);
        stages.cut(ProfileAcc::B_DISPATCH);
        launch_moe_tp6_k1p5_fc1_fused(ba.down_lat, blobs, ba.wide_groups, ba.wide_num_groups, max_g, ba.wide_btab, st,
            moe_wht, L.moe_layout, ba.wide_partials, B_grid);
#if KIMI_MOE_DOWN_PIPELINED
        // KIMI_WIDE_DECODE_FAST: the pieces fold and send with the step's post-WHT masks (moe_wht, nullptr without it).
        if (fuse_routed && !engine.cms_bf16) {
            DownInputs d{ba.wide_btab, blobs, ba.wide_groups, ba.wide_num_groups, max_g,
                         ba.wide_partials, ba.readback->router_ids, moe_wht, L.moe_layout};
            const bool ok = engine.pipeline.down(d, engine.comm_mem, nullptr, B_grid, L.routed_norm, ba.routed_fp8,
                                                 ba.routed_sc, nullptr, nullptr, true,
#if KIMI_L2_PF_WIDE
                                                 ms_piece(B_grid).ptr, ms_piece(B_grid).bytes, st) ||
#else
                                                 nullptr, 0u, st) ||
#endif
                            engine.pipeline_failure(in_graph);
            stages.cut(ProfileAcc::B_DOWN_CMS);
            return ok;
        }
#endif
        launch_moe_tp6_k1p5_down_quadob(ba.wide_btab, blobs, ba.wide_groups, ba.wide_num_groups, max_g,
            ba.moe_f32, st, ba.wide_partials, nullptr, B_grid, ba.readback->router_ids, fuse_routed, moe_wht,
            L.moe_layout);
        stages.cut(ProfileAcc::B_MOE);
        if (fuse_routed) {
            // The --turbo BF16 wire (routed_ms_fused with engine.cms_bf16) takes at most COMM_V5_MS_BF16W_MAX_ROWS rows
            // per call: 16, or a whole decode slot of BF16 rows (100 >= every step) with KIMI_TURBO_CMS_WIDE.
#if KIMI_TURBO_CMS_WIDE
            const uint32_t slot_rows = engine.cms_bf16 ? COMM_V5_MS_BF16W_MAX_ROWS : COMM_V5_MS_ROUTED_SLOT_ROWS;
#else
            const uint32_t slot_rows = engine.cms_bf16 ? KIMI_MAX_DECODE_M : COMM_V5_MS_ROUTED_SLOT_ROWS;
#endif
            const uint32_t step_rows = balanced_piece_rows(B_grid, slot_rows);
            const uint32_t* postwht_mask = moe_dec_postwht_mask(moe_wht);
            for (uint32_t off = 0; off < B_grid; off += step_rows) {
                routed_ms_fused(L.routed_norm, ba.wide_partials + uint64_t(off) * KIMI_TOP_K * KIMI_ROUTED_HIDDEN,
                                ba.readback->router_ids + off * KIMI_TOP_K, postwht_mask, off,
                                std::min(step_rows, B_grid - off), nullptr, nullptr, 0u);
            }
        }
        stages.cut(ProfileAcc::B_COMM_MS);
#if KIMI_MOE_DOWN_PIPELINED
        return true;
#endif
    }

    bool record_moe_experts(const LoadedLayer& L, uint32_t l, __nv_bfloat16* prefix_ptr) {
        const bool wide_decode_forms = step.use_decode_gemv || step.batch.tree_log_decode || (KIMI_WIDE_DECODE_FAST != 0);
#if KIMI_L2_PF_WIDE
        lookahead = wide_decode_forms && !step.n_pf ? engine.moe_lookahead(l, B_grid) : nullptr;
#endif
        const bool shared_overlap = wide_decode_forms && engine.rdma_enabled && engine.tp6_sharded_moe_dense &&
            engine.cfg.world_size == 6u && engine.comm_mem.loopback_mode == 0u &&
            L.shared_gate_k2;
        const bool fuse_routed = shared_overlap && L.moe_tp6_buf.ptr && engine.moe_partials;
        const bool wide = (step.batch.tree_log_decode || (KIMI_WIDE_DECODE_FAST != 0)) && B_grid > KIMI_MAX_DECODE_M;
        const MoeDecodeWht* moe_wht = ((step.use_decode_gemv && !wide) || (KIMI_WIDE_DECODE_FAST != 0 && wide))
                                          ? engine.moe_dec_wht.get(l) : nullptr;
        if (cudaEventRecord(engine.ev_split, st) != cudaSuccess ||
            cudaStreamWaitEvent(engine.stream_side, engine.ev_split, 0) != cudaSuccess) {
            return fail_body("sh_ev_split", l, int32_t(KIMI_BATCH_ERR_CUDA));
        }
        auto side = timing ? timing->mark(engine.stream_side) : nullptr;
        if (L.shared_gate_k2 && wide) {
            if (!launch_shared_k2_mlp_wide(ba.norm_bf16, L.shared_gate_k2, L.shared_up_k2, L.shared_down_k2,
                                           L.shared_scales, ba.wide_sh_btab, ba.wide_sh_part, ba.shared_f32,
                                           B_grid, engine.stream_side)) {
                return fail_body("shared_k2_wide", l, int32_t(KIMI_BATCH_ERR_CUDA));
            }
        } else if (L.shared_gate_k2) {
            for (uint32_t r0 = 0u; r0 < B_grid; r0 += 16u) {
                uint32_t rm = std::min<uint32_t>(16u, B_grid - r0);
                launch_shared_k2_mlp(ba.norm_bf16 + uint64_t(r0) * KIMI_HIDDEN,
                                     L.shared_gate_k2, L.shared_up_k2, L.shared_down_k2,
                                     L.shared_scales, engine.shared_bt,
                                     ba.shared_f32 + uint64_t(r0) * KIMI_HIDDEN,
                                     (r0 == 0u) ? d_bs : nullptr, rm, engine.stream_side, engine.shared_part);
            }
        }
        if (shared_overlap) {
            // One decode slot stages 25 shared rows (all six owner slices); balanced pieces above.
            const uint32_t step_rows = balanced_piece_rows(B_grid, COMM_V5_AUX_SHARED_SLOT_ROWS);
            for (uint32_t off = 0; off < B_grid; off += step_rows) {
                kimi_comm_v5_shared_col_reduce_f32(&engine.comm_mem, ba.shared_f32 + off * KIMI_HIDDEN,
                    ba.ms_in_f32 + off * L.up_count, std::min(step_rows, B_grid - off),
                    COMM_V5_SLOT_AUX, engine.stream_side);
            }
        }
        ProfileAcc::cut(timing, side, engine.stream_side, ProfileAcc::B_SHARED_SIDE);
        if (cudaEventRecord(engine.ev_join, engine.stream_side) != cudaSuccess) {
            return fail_body("sh_ev_join_rec", l, int32_t(KIMI_BATCH_ERR_CUDA));
        }

        bool moe_pf_ok = true;
        if (L.moe_tp6_buf.ptr) {
#if KIMI_TURBO_BATCH_EDV
            if (step.edv_batch)
                launch_moe_edv_filter_segments(ba.readback->router_ids, ba.topk_gates, engine.d_edv_segs,
                                               B_grid / 2u, engine.edv_max_u, engine.edv_renorm, !wide, st);
#endif
#if KIMI_TURBO_DECODE_DYNK
            if (step.has_tree_spec && decode_dynk::launch_enabled(engine.turbo != nullptr, l))
                launch_moe_dynk_segments(ba.readback->router_ids, ba.topk_gates, ba.d_step_meta->dynk_segments,
                                         &ba.d_step_meta->dynk_count, B_grid / 2u, st);
#endif
            if (wide) {
#if KIMI_MOE_DOWN_PIPELINED
                if (!record_routed_wide(L, fuse_routed, moe_wht)) return false;
#else
                record_routed_wide(L, fuse_routed, moe_wht);
#endif
            } else if (wide_decode_forms) {
                // The prefill scatter accumulates fixed point. Verification uses
                // the decode FP32 top-k fold, reusing the 16-row partials slab.
                for (uint32_t off = 0; off < B_grid; off += KIMI_MAX_DECODE_M) {
                    const uint32_t m = std::min(KIMI_MAX_DECODE_M, B_grid - off);
                    const uint32_t* ids = ba.readback->router_ids + off * KIMI_TOP_K;
                    uint32_t max_g = m * KIMI_TOP_K;
#if KIMI_TURBO_FC1_BTAB
                    const auto fc1_mode = moe_dec_fc1_mode(moe_wht, engine.turbo, max_g);
#else
                    const auto fc1_mode = moe_wht;
#endif
                    launch_moe_group_dispatch(ids, ba.topk_gates + off * KIMI_TOP_K,
                        engine.moe_groups, engine.d_num_groups, d_bs, m, st,
                        fc1_mode, ba.down_lat + off * KIMI_ROUTED_HIDDEN);
                    stages.cut(ProfileAcc::B_DISPATCH);
                    launch_moe_tp6_k1p5_fc1_fused(ba.down_lat + off * KIMI_ROUTED_HIDDEN,
                        static_cast<const uint8_t*>(L.moe_tp6_buf.ptr), engine.moe_groups,
                        engine.d_num_groups, max_g, engine.down_btab, st, fc1_mode, L.moe_layout,
                        engine.moe_partials, m);
#if KIMI_MOE_DOWN_PIPELINED
                    if (fuse_routed && !engine.cms_bf16) {
                        DownInputs d{engine.down_btab, static_cast<const uint8_t*>(L.moe_tp6_buf.ptr),
                                     engine.moe_groups, engine.d_num_groups, max_g, engine.moe_partials,
                                     ids, moe_wht, L.moe_layout};
                        const void* pf = L.w_up_proj;
                        uint32_t bytes = std::min(DECODE_L2_PREFETCH_BYTES, L.up_count * KIMI_ROUTED_HIDDEN);
#if KIMI_L2_PF_WIDE
                        if (lookahead) ms_piece(off + m).assign(pf, bytes);
                        else
#endif
                        turbo_l2_prefetch_target(pf, bytes);
                        // KIMI_C1_SHORT_UNFUSED: the short single-sequence step takes the pipeline's unfused form.
                        bool fused = true;
#if KIMI_C1_SHORT_UNFUSED
                        fused = !step.short_decode();
#endif
                        if (!engine.pipeline.down(d, engine.comm_mem, d_bs, m, L.routed_norm,
                                             ba.routed_fp8 + off * KIMI_ROUTED_HIDDEN,
                                             ba.routed_sc + off * (KIMI_ROUTED_HIDDEN / 32u),
                                             ba.moe_f32 + off * KIMI_ROUTED_HIDDEN,
                                             ba.ms_ar_f32 + off * KIMI_ROUTED_HIDDEN, fused, pf, bytes, st))
                            return engine.pipeline_failure(in_graph);
                        continue;
                    }
#endif
                    launch_moe_tp6_k1p5_down_quadob(engine.down_btab, static_cast<const uint8_t*>(L.moe_tp6_buf.ptr),
                        engine.moe_groups, engine.d_num_groups, max_g, ba.moe_f32 + off * KIMI_ROUTED_HIDDEN,
                        st, engine.moe_partials, d_bs, m, ids, fuse_routed, moe_wht, L.moe_layout);
                    stages.cut(ProfileAcc::B_MOE);
                    if (fuse_routed && !step.use_decode_gemv) {
                        routed_ms_fused(L.routed_norm, engine.moe_partials, ids, nullptr, off, m, nullptr, nullptr, 0u);
                        stages.cut(ProfileAcc::B_COMM_MS);
                    }
                }
            } else {
                const auto grouped = timing ? timing->next_event() : nullptr;
                moe_pf_ok = kimi_v5::launch_moe_prefill_full(
                    ba.down_lat, ba.readback->router_ids, ba.topk_gates,
                    static_cast<const uint8_t*>(L.moe_tp6_buf.ptr),
                    ba.moe_f32, B_grid, ba.moe_sc, st, nullptr, L.moe_layout, grouped);
                if (moe_pf_ok && grouped) {
                    timing->add(stages.prev, grouped, ProfileAcc::B_DISPATCH);
                    stages.prev = grouped;
                }
            }
        } else {
            cudaMemsetAsync(ba.moe_f32, 0, uint64_t(B_grid) * KIMI_ROUTED_HIDDEN * 4ull, st);
        }

        stages.cut(ProfileAcc::B_MOE);
        if (!shared_overlap && cudaStreamWaitEvent(st, engine.ev_join, 0) != cudaSuccess) {
            return fail_body("sh_ev_join_wait", l, int32_t(KIMI_BATCH_ERR_CUDA));
        }
        if (!moe_pf_ok) {
            return fail_body("moe_prefill_full", l, int32_t(KIMI_BATCH_ERR_CUDA));
        }
        const LoadedLayer* next = step.use_decode_gemv && l + 1u < engine.num_layers ? &engine.layers[l + 1u] : nullptr;
        const void* pf_next = next ? (next->is_mla ? next->w_qa : next->w_qkvg) : nullptr;
        uint32_t pf_next_bytes = pf_next ? DECODE_L2_PREFETCH_BYTES : 0u;
#if KIMI_L2_PF_WIDE
        if (lookahead) lookahead->up.assign(pf_next, pf_next_bytes);
        else if (next) {
            pf_next_bytes = std::min(pf_next_bytes, (next->is_mla ? 1536u : 8192u) * KIMI_HIDDEN);
            turbo_l2_prefetch_target(pf_next, pf_next_bytes);
        }
#else
        turbo_l2_prefetch_target(pf_next, pf_next_bytes);
#endif
        if (shared_overlap) {
            const void* pf_upw = L.w_up_proj;
            uint32_t pf_bytes = std::min(DECODE_L2_PREFETCH_BYTES, L.up_count * KIMI_ROUTED_HIDDEN);
#if KIMI_L2_PF_WIDE
            if (lookahead) lookahead->ms.assign(pf_upw, pf_bytes);
            else
#endif
            turbo_l2_prefetch_target(pf_upw, pf_bytes);
            if (fuse_routed && step.use_decode_gemv
#if KIMI_MOE_DOWN_PIPELINED
                && engine.cms_bf16
#endif
            ) {
#if KIMI_C1_SHORT_UNFUSED
                RoutedPartials routed{engine.comm_mem, engine.moe_partials, ba.readback->router_ids, moe_wht,
                                      ba.moe_f32, ba.ms_ar_f32, L.routed_norm, ba.routed_fp8, ba.routed_sc,
                                      d_bs, B_grid, st};
#if KIMI_C1_SHORT_UNFUSED_CHECK
                routed.ref = engine.short_ref;
                routed.counts = engine.short_counts;
#endif
                routed.launch(step.short_decode(), engine.cms_bf16, pf_upw, pf_bytes);
#else
                routed_ms_fused(L.routed_norm, engine.moe_partials, ba.readback->router_ids,
                                moe_dec_postwht_mask(moe_wht), 0u, B_grid, d_bs ? &d_bs->active_rows : nullptr,
                                pf_upw, pf_bytes);
#endif
                stages.cut(ProfileAcc::B_COMM_MS);
            } else if (!fuse_routed) {
                // Only without TP6 MoE blobs (the routed output is a memset 0): stays on the FP32 wire in every mode.
                for (uint32_t off = 0; off < B_grid; off += KIMI_MAX_DECODE_M) {
#if KIMI_L2_PF_WIDE
                    if (lookahead) ms_piece(std::min(off + KIMI_MAX_DECODE_M, B_grid)).assign(pf_upw, pf_bytes);
#endif
                    kimi_comm_v5_ar_f32_plain_fused(&engine.comm_mem, ba.moe_f32 + off * KIMI_ROUTED_HIDDEN,
                        ba.ms_ar_f32 + off * KIMI_ROUTED_HIDDEN, std::min(B_grid - off, KIMI_MAX_DECODE_M) *
                        KIMI_ROUTED_HIDDEN, COMM_V5_SLOT_MOE_SHARED_AR, pf_upw, pf_bytes, st);
                }
                stages.cut(ProfileAcc::B_COMM_MS);
                launch_routed_norm_quant(ba.ms_ar_f32, L.routed_norm, ba.routed_fp8, ba.routed_sc, d_bs, B_grid, st);
            }
            if (!run_fp8(ba.routed_fp8, ba.routed_sc, L.w_up_proj, L.s_up_proj, ba.up_loc, L.up_count, KIMI_ROUTED_HIDDEN))
                return fail_body("up_proj_shared", l, KIMI_BATCH_ERR_CUDA);
            stages.cut(ProfileAcc::B_UP_PROJ);
            // The side stream produces ms_in_f32. The routed reduction and up projection use separate buffers.
            if (cudaStreamWaitEvent(st, engine.ev_join, 0) != cudaSuccess)
                return fail_body("sh_ev_join_wait", l, KIMI_BATCH_ERR_CUDA);
            // One all-gather for every row (2,432 B per row, up to 256 rows per slot). Each
            // output element is the same owner-side sum as in 16-row pieces.
            launch_comm_v5_up_allgather_add_residual_f32_pf(engine.comm_mem, ba.up_loc, L.up_count, ba.ms_in_f32,
                prefix_ptr, d_bs, B_grid, COMM_V5_SLOT_UP_AG, st, 4, pf_next, pf_next_bytes);
            stages.cut(ProfileAcc::B_COMM_UP);
            return true;
        }
        launch_pack_moe_shared_f32(ba.moe_f32, L.shared_gate_k2 ? ba.shared_f32 : nullptr,
                                   ba.ms_in_f32, d_bs, B_grid, st);
        stages.cut(ProfileAcc::B_OTHER);
        const float* ms_full = ba.ms_in_f32;
        if (engine.rdma_enabled) {
            const void* pf_up = step.use_decode_gemv ? static_cast<const void*>(L.w_up_proj) : nullptr;
            uint32_t pf_up_b = pf_up ? 262144u : 0u;
#if KIMI_L2_PF_WIDE
            if (lookahead) lookahead->ms.assign(pf_up, pf_up_b);
            else {
                pf_up_b = std::min(pf_up_b, DECODE_L2_PREFETCH_BYTES);
                turbo_l2_prefetch_target(pf_up, pf_up_b);
            }
#else
            turbo_l2_prefetch_target(pf_up, pf_up_b);
#endif
            for (uint32_t r0 = 0u; r0 < B_grid; r0 += 16u) {
                uint32_t rm = std::min<uint32_t>(16u, B_grid - r0);
                bool last_sl = (r0 + rm >= B_grid);
                const void* pf_p = (last_sl && pf_up_b > 0u) ? pf_up : nullptr;
                if (engine.tp6_sharded_moe_dense && KimiEngine::opt_decode_split_shared != 0) {
                    kimi_comm_v5_ar_f32_owner_fused(&engine.comm_mem,
                                                    ba.ms_in_f32 + uint64_t(r0) * KIMI_MOE_SHARED_COLS,
                                                    ba.ms_ar_f32 + uint64_t(r0) * KIMI_MOE_SHARED_COLS,
                                                    rm * KIMI_MOE_SHARED_COLS, COMM_V5_SLOT_MOE_SHARED_AR,
                                                    pf_p, pf_p ? pf_up_b : 0u, st);
                } else {
                    kimi_comm_v5_ar_f32_fused(&engine.comm_mem,
                                              ba.ms_in_f32 + uint64_t(r0) * KIMI_MOE_SHARED_COLS,
                                              ba.ms_ar_f32 + uint64_t(r0) * KIMI_MOE_SHARED_COLS,
                                              rm * KIMI_MOE_SHARED_COLS, COMM_V5_SLOT_MOE_SHARED_AR,
                                              pf_p, pf_p ? pf_up_b : 0u, st);
                }
            }
            stages.cut(ProfileAcc::B_COMM_MS);
            ms_full = ba.ms_ar_f32;
        }
        launch_routed_norm_quant_packed_f32(ms_full, L.routed_norm, ba.routed_fp8, ba.routed_sc, d_bs, B_grid, st);
        if (engine.tp6_sharded_moe_dense) {
            if (!run_fp8(ba.routed_fp8, ba.routed_sc, L.w_up_proj, L.s_up_proj, ba.up_loc, L.up_count, KIMI_ROUTED_HIDDEN)) {
                return fail_body("up_proj_tp6_gemm", l, int32_t(KIMI_BATCH_ERR_CUDA));
            }
            stages.cut(ProfileAcc::B_UP_PROJ);
            launch_comm_v5_up_allgather_add_residual_f32_pf(
                engine.comm_mem, ba.up_loc, L.up_count, ms_full, prefix_ptr, d_bs, B_grid,
                COMM_V5_SLOT_UP_AG, st, KimiEngine::opt_decode_split_shared, pf_next, pf_next_bytes);
            stages.cut(ProfileAcc::B_COMM_UP);
        } else {
            if (!run_fp8(ba.routed_fp8, ba.routed_sc, L.w_up_proj, L.s_up_proj, ba.proj_out, KIMI_HIDDEN, KIMI_ROUTED_HIDDEN)) {
                return fail_body("up_proj_gemm", l, int32_t(KIMI_BATCH_ERR_CUDA));
            }
            stages.cut(ProfileAcc::B_UP_PROJ);
            launch_add_routed_shared_residual_f32(prefix_ptr, ba.proj_out, ms_full, d_bs, B_grid, st);
            stages.cut(ProfileAcc::B_OTHER);
        }
        return true;
    }

    bool project_taps() const {
        return step.capture_taps && step.use_decode_gemv && engine.dspark_tap_overlap_active_for_pass(true);
    }

    bool sharded_fc() const { return engine.dspark_fc_tp6_sharded(); }

    uint32_t fc_count() const {
        return sharded_fc() ? dspark_fc_tp6_count(engine.cfg.rank) : KIMI_HIDDEN;
    }

    bool record_tap(const __nv_bfloat16* prefix, uint32_t ti) {
        if (!project_taps())
            return cudaMemcpyAsync(ba.dspark_taps + uint64_t(ti) * SCHED_MAX_BATCH_ROWS * KIMI_HIDDEN,
                                   prefix, uint64_t(B_grid) * KIMI_HIDDEN * 2u,
                                   cudaMemcpyDeviceToDevice, st) == cudaSuccess;
        const uint32_t off = sharded_fc() ? dspark_fc_tp6_offset(engine.cfg.rank) : 0u;
        if (ti && cudaStreamWaitEvent(st, engine.ev_tap_join, 0) != cudaSuccess) return false;
        dspark_tree_quant_single_tap_state(prefix, engine.dspark_fc_tap_q, engine.dspark_fc_tap_s, d_bs, B_grid, st);
        if (cudaEventRecord(engine.ev_tap_split, st) != cudaSuccess ||
            cudaStreamWaitEvent(engine.stream_side, engine.ev_tap_split, 0) != cudaSuccess) return false;
        dspark_fc_kslice_fn(engine.dspark)(engine.dspark_fc_tap_q, engine.dspark_fc_tap_s,
            engine.dspark.fc_w_rows(off), engine.dspark.fc_s_rows(off), engine.dspark_fc_acc_f32,
            sharded_fc() ? engine.dspark_fc_local_bf16 : engine.dspark_ctx_all_bf16,
            d_bs, B_grid, fc_count(), ti, engine.stream_side);
        return cudaEventRecord(engine.ev_tap_join, engine.stream_side) == cudaSuccess;
    }

    bool record_layer(uint32_t l) {
        const LoadedLayer& L = engine.layers[l];
        const bool writes = ((l % KIMI_ATTN_RES_BLOCK) == 0u);

        AttnResPtrs ap_attn{};
        ap_attn.num_cands = bank_cnt + 1u;
        for (uint32_t b = 0u; b < ap_attn.num_cands; b++) ap_attn.cands[b] = ba.bank[b];
        __nv_bfloat16* zero_dst = nullptr;
        if (writes && bank_cnt < KIMI_MAX_BANK) {
            bank_cnt++;
#if KIMI_STATIC_ROW_FUSE
            zero_dst = ba.bank[bank_cnt];
#else
            cudaMemsetAsync(ba.bank[bank_cnt], 0, uint64_t(B_grid) * KIMI_HIDDEN * 2ull, st);
#endif
        }
        cudaError_t ares = launch_attn_res_norm(ap_attn, L.attn_res_norm, L.attn_res_proj, L.input_ln,
                                                ba.norm_bf16, ba.norm_fp8, ba.norm_sc, d_bs, B_grid, st,
                                                AttnResImpl::Auto, zero_dst, zero_dst ? B_grid : 0u);
        if (ares != cudaSuccess) return fail_body("attn_res_norm", l, int32_t(ares));
        stages.cut(ProfileAcc::B_ATTN_RES);
        __nv_bfloat16* prefix_ptr = ba.bank[bank_cnt];
        if (!L.is_mla) {
            if (!record_kda(L, l)) return false;
        } else {
            if (!record_mla(L, l)) return false;
        }

        stages.cut(L.is_mla ? ProfileAcc::B_MLA_ATTN : ProfileAcc::B_KDA_CORE);
        // Output projection and BF16 all-reduce.
        if (!run_fp8(ba.attn_fp8, ba.attn_sc, L.w_o, L.s_o, ba.proj_out, KIMI_HIDDEN, 2048u)) {
            return fail_body("o_proj_gemm", l, int32_t(KIMI_BATCH_ERR_CUDA));
        }
        stages.cut(ProfileAcc::B_O_PROJ);
        reduce_residual(prefix_ptr, L.is_dense_ffn ? L.w_dense_gate : L.w_down_proj,
                        (L.is_dense_ffn ? 5632u : L.down_count) * KIMI_HIDDEN, COMM_V5_SLOT_ATTN_AR, ProfileAcc::B_COMM_ATTN);

        AttnResPtrs ap_mlp{};
        ap_mlp.num_cands = bank_cnt + 1u;
        for (uint32_t b = 0u; b < ap_mlp.num_cands; b++) ap_mlp.cands[b] = ba.bank[b];
        ares = launch_attn_res_norm(ap_mlp, L.mlp_res_norm, L.mlp_res_proj, L.post_attn_ln,
                                    ba.norm_bf16, ba.norm_fp8, ba.norm_sc, d_bs, B_grid, st);
        if (ares != cudaSuccess) return fail_body("mlp_res_norm", l, int32_t(ares));

        stages.cut(ProfileAcc::B_ATTN_RES);
        if (L.is_dense_ffn) {
            if (!record_dense_ffn(L, l, prefix_ptr)) return false;
        } else {
            if (!record_moe_dispatch(L, l) || !record_moe_experts(L, l, prefix_ptr)) return false;
        }
        if (step.capture_taps) {
            uint32_t layer_1b = l + 1u;
            for (uint32_t ti = 0u; ti < DSPARK_NUM_TAPS; ti++) {
                if (layer_1b == engine.dspark_tap_layer(ti)) {
                    if (!record_tap(prefix_ptr, ti)) return fail_body("tap_projection", l, KIMI_BATCH_ERR_CUDA);
                    stages.cut(ProfileAcc::B_OTHER);
                }
            }
        }
        return true;
    }

    // Final residual norm of up to 16 sample rows (the gather banks hold 16 rows).
    bool final_norm(const uint32_t* rows, uint32_t count, __nv_bfloat16* nb, uint8_t* nq, uint8_t* ns) {
        batch_gather_sample_banks_kernel<<<dim3(count, bank_cnt + 1u), 256, 0, st>>>(
            ba.d_sample_src_banks, ba.d_sample_dst_banks, rows, bank_cnt + 1u, count, d_bs);
        AttnResPtrs ap_out{};
        ap_out.num_cands = bank_cnt + 1u;
        for (uint32_t b = 0u; b < ap_out.num_cands; b++) ap_out.cands[b] = engine.attn_bank[b];
        const cudaError_t ares = launch_attn_res_norm(ap_out, engine.out_res_norm, engine.out_res_proj,
                                                      engine.final_norm, nb, nq, ns, d_bs, count, st);
        return ares == cudaSuccess || fail_body("out_res_norm", engine.num_layers, int32_t(ares));
    }
    bool logits(const uint32_t* rows, uint32_t count) {
        if (!final_norm(rows, count, engine.norm_bf16, engine.norm_fp8, engine.norm_sc)) return false;
        Fp8Seg lm_seg = {engine.w_lm_head, engine.s_lm_head, engine.logits_local, engine.vocab_count};
        return launch_mxfp8_gemv_multi(engine.norm_fp8, engine.norm_sc, &lm_seg, 1u, KIMI_HIDDEN, d_bs, count, nullptr, st);
    }

    // More than 16 sample rows: normalize them per 16-row tile into the (now idle)
    // per-layer norm scratch, then run one LM-head GEMV so the head is read once.
    bool wide_logits() {
        for (uint32_t off = 0; off < n_sample_grid; off += KIMI_MAX_DECODE_M) {
            if (!final_norm(ba.d_sample_rows + off, std::min(n_sample_grid - off, KIMI_MAX_DECODE_M),
                            ba.norm_bf16 + uint64_t(off) * KIMI_HIDDEN, ba.norm_fp8 + uint64_t(off) * KIMI_HIDDEN,
                            ba.norm_sc + uint64_t(off) * (KIMI_HIDDEN / 32u))) return false;
        }
        Fp8Seg lm_seg = {engine.w_lm_head, engine.s_lm_head, ba.wide_logits, engine.vocab_count};
        return launch_mxfp8_gemv_multi(ba.norm_fp8, ba.norm_sc, &lm_seg, 1u, KIMI_HIDDEN, nullptr, n_sample_grid, nullptr, st);
    }

    // Greedy winners of `count` rows land in device memory at d_dst.
    bool greedy(uint32_t count, uint32_t* d_dst, const __nv_bfloat16* lg) {
        launch_vocab_local_argmax(lg, engine.vocab_offset, engine.vocab_count,
                                  engine.argmax_val, engine.argmax_id, d_bs, count, st);
        const cudaError_t err = attn_res_take_launch_error();
        if (err != cudaSuccess) {
            latch_launch_error(err);
            if (!in_graph || timing) abort_step(engine, KIMI_BATCH_ERR_CUDA);
            return false;
        }
        if (engine.rdma_enabled) {
            launch_comm_v5_argmax_allgather(engine.comm_mem, engine.argmax_val, engine.argmax_id, d_bs, count,
                                            d_dst, COMM_V5_SLOT_ARGMAX_AG, st);
        } else {
            if (cudaMemcpyAsync(d_dst, engine.argmax_id, uint64_t(count) * sizeof(uint32_t),
                                cudaMemcpyDeviceToDevice, st) != cudaSuccess) return false;
        }
        return true;
    }

    bool record_samples() {
        if (n_sample_grid <= KIMI_MAX_DECODE_M) {
            // B <= 16: winners and router ids reach the host in one readback copy.
            if (!logits(ba.d_sample_rows, n_sample_grid)) return false;
            if (!do_greedy_tail) return true;
            if (!greedy(n_sample_grid, ba.readback->tokens, engine.logits_local)) return false;
            return step.read_sampled_tokens(n_sample_grid);
        }
        if (!wide_logits()) return false;
        if (!do_greedy_tail) stages.cut(ProfileAcc::B_LM_HEAD);
        for (uint32_t off = 0; off < n_sample_grid; off += KIMI_MAX_DECODE_M) {
            const uint32_t count = std::min(n_sample_grid - off, KIMI_MAX_DECODE_M);
            const __nv_bfloat16* lg = ba.wide_logits + uint64_t(off) * engine.vocab_count;
            if (do_greedy_tail) {
                if (!greedy(count, engine.d_out_tokens, lg)) return false;
            } else if (!step.sample_stochastic(off, count, engine.d_out_tokens, lg)) {
                return false;
            }
            if (cudaMemcpyAsync(step.staging->sampled + off, engine.d_out_tokens, uint64_t(count) * sizeof(uint32_t),
                                cudaMemcpyDeviceToHost, st) != cudaSuccess) return false;
        }
        if (!do_greedy_tail) stages.cut(ProfileAcc::B_SAMPLE);
        // Logprob streams each have one row. Re-gather just those target rows
        // after the tiled LM head so extraction sees one contiguous logits bank.
        if (step.lp_cnt) {
            auto* hs = step.staging;
            for (uint32_t i = 0; i < step.lp_cnt; ++i)
                hs->lp_rows[i] = hs->meta.sample_rows[step.lp_row_indices[i]];
            if (cudaMemcpyAsync(ba.d_sample_rows, hs->lp_rows, step.lp_cnt * sizeof(uint32_t),
                                cudaMemcpyHostToDevice, st) != cudaSuccess) return false;
            if (!logits(ba.d_sample_rows, step.lp_cnt)) return false;
            // The token tiles have completed before their host values are used.
            if (cudaStreamSynchronize(st) != cudaSuccess) return false;
            for (uint32_t i = 0; i < step.lp_cnt; ++i)
                hs->lp_rows[i] = hs->sampled[step.lp_row_indices[i]];
            if (cudaMemcpyAsync(engine.d_out_tokens, hs->lp_rows, step.lp_cnt * sizeof(uint32_t),
                                cudaMemcpyHostToDevice, st) != cudaSuccess) return false;
        }
        return true;
    }

    bool record() {
        build_batch_seq_page_tables_kernel<<<S_grid, 256, 0, st>>>(
            ba.d_step_meta, ba.d_sched_pt_ptrs,
            ba.d_batch_lpt, ba.d_batch_owned, ba.d_batch_gpages,
            ba.uu_seq_gpages_ptrs, ba.uu_seq_n_gp, ba.d_row_seq_map, ba.d_sample_rows,
            ba.uu_row_seq, ba.uu_row_mode, ba.uu_row_comm,
            ba.stage_mla, ba.stage_dsa,
            ba.dsa_loc_slots, ba.dsa_loc_counts,
            ba.gathered_kv, ba.uu_remap_slots, ba.uu_row_out_cnts,
            ba.d_ancestor_mask, ba.d_node_depths,
            ba.d_batch_mla_descs, ba.d_batch_dsa_descs, ba.d_batch_gath_descs);

        stages.cut(ProfileAcc::B_OTHER);
        if (engine.embed_buf.ptr) {
            launch_embed_gather(static_cast<const __nv_bfloat16*>(engine.embed_buf.ptr),
                                ba.bank[0], d_bs, ba.d_toks, B_grid, st);
        }

        stages.cut(ProfileAcc::B_EMBED);
        for (uint32_t l = 0u; l < engine.num_layers; l++) {
            if (!record_layer(l)) return false;
        }

        if (project_taps() && sharded_fc()) {
            if (cudaEventRecord(engine.ev_tap_split, st) != cudaSuccess ||
                cudaStreamWaitEvent(engine.stream_side, engine.ev_tap_split, 0) != cudaSuccess) return false;
            launch_comm_v5_up_allgather_add_residual_f32(engine.comm_mem, engine.dspark_fc_local_bf16,
                fc_count(), nullptr, engine.dspark_ctx_all_bf16, d_bs, B_grid, COMM_V5_SLOT_AUX,
                engine.stream_side, 3);
            if (cudaEventRecord(engine.ev_tap_join, engine.stream_side) != cudaSuccess) return false;
        }

        if (step.n_pf_writes > 0u) {
            SchedStatus wst = sched_v7_launch_batched_all_mla_dsa_kv_write(
                    engine.sched, ba.stage_mla, step.dsa_slab ? ba.stage_dsa : nullptr, BatchExecArena::MAX_B,
                    ba.d_dsa_sr, ba.d_dsa_pg, ba.d_dsa_off, step.n_pf_writes, 1u, st);
            if (wst != SCHED_OK) {
                return fail_body("fused_pf_kv_write", engine.num_layers, int32_t(wst));
            }
        }

        stages.cut(ProfileAcc::B_OTHER);
        if (n_sample_grid && engine.w_lm_head && engine.final_norm && !record_samples()) return false;
        if (project_taps() && cudaStreamWaitEvent(st, engine.ev_tap_join, 0) != cudaSuccess) return false;
        stages.cut(ProfileAcc::B_LM_HEAD);
        return true;
    }
};

bool BatchStep::record_batched_step_body(bool in_graph, uint32_t eff_keys_arg, uint32_t blks_arg,
                                         uint32_t max_own_bkt_arg, bool do_greedy_tail, ProfileAcc* timing) {
    (void)attn_res_take_launch_error();  // drop errors latched before this body
    Recorder recorder{*this, in_graph, eff_keys_arg, blks_arg, max_own_bkt_arg, do_greedy_tail, timing};
    const bool ok = recorder.record();
    // Launchers that cannot return a result to the recorder (e.g. a failed --turbo W4/W6 GEMV inside
    // launch_mxfp8_gemv_multi) latch it; neither a captured graph nor an eager step may ignore it.
    const cudaError_t latched = attn_res_take_launch_error();
    if (ok && latched != cudaSuccess) {
        std::fprintf(stderr, "[kimi_fast r%u] batched step body: latched launch error (%s)\n",
                     engine.cfg.rank, cudaGetErrorString(latched));
        return false;
    }
    return ok;
}

}  // namespace

// Unified C=1..16 Continuous Batching Forward Pass (Batched MLA/DSA, UU Compact KV, CUDA Graph!)
int32_t KimiEngine::exec_batched_forward_v8(const uint32_t* active_seqs, uint32_t n_active,
                                            KimiBatchSeqResult* out_results) {
#if !KIMI_PARTIAL_TIP_CACHE
    touch_c1_work();
#endif
    if (!sched || !graphs_captured) return abort_step(*this, KIMI_BATCH_ERR_STATE);
    BatchStep step{*this, active_seqs, n_active, out_results};
    auto rc = step.prepare_arena_and_validate();
    if (rc != KIMI_BATCH_OK) return rc == KIMI_BATCH_ERR_ADMISSION ? rc : abort_step(*this, rc);
#if KIMI_PARTIAL_TIP_CACHE
    touch_c1_work();  // prepare has flushed the previous mirror.
#endif
    // Only once the step goes ahead (agreed when prepare voted): a rejected step leaves the C=1 sequence's draft
    // prime as it was, so its next C=1 step drafts as it would have.
    invalidate_dspark_prime();

    BatchDraftInputs inputs{};
    rc = step.prepare_draft_inputs(inputs);
    if (rc != KIMI_BATCH_OK) return rc == KIMI_BATCH_ERR_ADMISSION ? rc : abort_step(*this, rc);
    rc = step.build_plan(inputs);
    if (rc != KIMI_BATCH_OK) return rc == KIMI_BATCH_ERR_ADMISSION ? rc : abort_step(*this, rc);
    if (step.batch.num_rows == 0u || step.batch.num_seqs == 0u) return step.finish_empty_plan();

    // The scheduler puts admitted decode rows first, including on mixed steps.
    if (profile && profile->every && !step.batch.seqs[0].is_prefill && profile->advance()) {
        step.prof = profile.get();
        step.prof->begin("batch");
    }
    BatchKvGeometry geometry{};
    step.stage_sequence_pages(geometry);
    step.stage_sampling_rows();
    step.prepare_graph_shape_and_upload(geometry);
    rc = step.launch_forward();
    if (rc != KIMI_BATCH_OK) return abort_step(*this, rc);

    BatchCommit result{};
    rc = step.verify_and_commit(result);
    if (rc != KIMI_BATCH_OK) return abort_step(*this, rc);
#if KIMI_MLA_LOCAL_MIRROR_CHECK
    if (step.copy_mirror && mirror_report(false) != KIMI_FAST_OK) return abort_step(*this, KIMI_BATCH_ERR_CUDA);
#endif
    rc = step.copy_accepted_taps(result);
    if (rc != KIMI_BATCH_OK) return abort_step(*this, rc);
    step.set_profile_shape();
    return step.publish_results(result);
}

}  // namespace kimi
