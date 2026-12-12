// kimi_prefill_v7_bridge.h — Complete High-Throughput M <= 4096 Prefill Engine Bridge
// Plugs directly into KimiEngine (kimi_engine.cu) in ~10 lines with ZERO weight duplication
// and <= 1.50 GiB total prefill scratch at M=4096 (safe on 128 GB unified-RAM DGX Sparks!).
//
// Replaces every v5/v6 prefill bottleneck:
//   - Zero-Duplicate L1-Direct 128x256/128x128 3-stage cp.async MXFP8 GEMMs (fused 8192 QKV-G!)
//   - Sub-Block Shifted-Exponent WY Tensor-Core KDA Prefill (kda_wy_v7, 14.3 MiB L2-resident!)
//   - Tensor-Core 64x64 Causal DSA + Certified B_q=64 Pruning (dsa_tc_prefill_v7, 570x faster!)
//   - Unabsorbed 256-Key L2-Tiled FlashMLA + Per-Query Sparse Union Bitmask (eliminates absorb_q & unabsorb_v!)
//   - Batched bm=64 Trellis K2=4 Shared MLP Prefill (replaces 64x16-row decode loop, ~25x faster!)
//   - BF16 Tensor-Core Router Prefill GEMM (replaces scalar 8-row loop, ~40x faster!)
//   - Chunk size M <= 4096 amortizing 947 MB/layer 896-expert Trellis k1p5 MoE 4x!
#pragma once
#include <algorithm>

#include "prefill_down_owner.h"
#include "packed_prefill.h"
#include "../include/kimi_fast.h"
#include "../include/kimi_vision_inject.h"
#include "../include/kimi_prefill_dynk.h"
#include "../include/kimi_kernels.cuh"
#include "../include/kimi_loader.h"
#include "../ctx_v6/kimi_ctx_v6.h"
#include "../comm_v5/router_rows.h"
#include "../kernels_v5/moe_prefill_full.cuh"
#include "../prefill_v7/dense_mxfp8_v7.cuh"
#include "../prefill_v7/kda_wy_v7.cuh"
#include "../prefill_v7/dsa_tc_prefill_v7.cuh"
#include "../prefill_v7/flash_mla_unabsorbed_v7.cuh"
#include "../prefill_v7/shared_k2_prefill_v7.cuh"
#include "../prefill_v7/moe_prefill_v7.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace kimi_prefill_v7 {

inline constexpr uint32_t SH_TMP_MLA_CAP = 262144u;

#if KIMI_PREFILL_SUPERCHUNK
size_t superchunk_reservation(bool taps);
#endif

#if KIMI_PREFILL_DSA_THRESH_CHECK
constexpr size_t threshold_output_words = KIMI_IDX_KEEP + KIMI_KDA_OUT_TP6 * 3 / 4 + KIMI_KDA_OUT_TP6 / 128;
constexpr unsigned threshold_kv_words = (576u + KIMI_IDX_DIM) / 2u;
constexpr size_t threshold_check_bytes(size_t rows) {
    return rows * (threshold_output_words + threshold_kv_words) * sizeof(uint32_t);
}
#endif

constexpr unsigned dsa_host_count_words = COMM_V5_MAX_RANKS * (KIMI_PREFILL_DSA_THRESH_CHECK ? 2u : 1u);

struct PrefillV7Config {
#if KIMI_PREFILL_SUPERCHUNK
    bool superchunk = false;
    uint32_t capacity() const { return superchunk ? kimi_v7::MOE_V7_SUPER_M : max_chunk_m; }
#endif
#if KIMI_PREFILL_KDA_L2_CHECK
    uint32_t check_rank = 0;
#endif
    uint32_t max_chunk_m           = 4096u;   // Up to 4096 tokens per chunk (MOE_V7_MAX_M)
    uint32_t max_kv_len            = 65536u;  // Max MLA/DSA context length
    uint32_t dsa_slab_m            = 1024u;   // Query slab size for >2048 DSA scoring (multiple of 64)
    uint32_t dsa_wave_pages        = 32u;     // 32 pages = 8,192 keys/wave (multi-wave fallback if more survive)
    bool     rdma_enabled          = false;
    bool     tp6_sharded_moe_dense = false;
    bool     need_dspark_taps      = false;
    bool     enable_dsa_pruning    = true;
    uint32_t world_size            = 1u;      // Cluster world size (e.g. 6 for TP6; >=2 enables sequence parallelism)
    bool     sharded_kv_bulk_tmp   = false;   // Alloc reusable 1-layer 64K contiguous MLA+DSA temp buffer (88 MiB, sharded_kv only)
};

// Also used at startup when the ordinary workspace will be allocated lazily.
kimi_v7::PrefillWorkspaceGeometry plan_prefill_workspace(PrefillV7Config cfg);

struct PrefillV7Profile {
    bool     enabled      = false;
    double   ms_embed     = 0.0;
    double   ms_attn_res  = 0.0;
    double   ms_kda_gemms = 0.0;
    double   ms_kda_core  = 0.0;
    double   ms_mla_gemms = 0.0;
    double   ms_mla_kv    = 0.0;
    double   ms_dsa_tc    = 0.0;
    double   ms_mla_flash = 0.0;
    double   ms_oproj     = 0.0;
    double   ms_dense_ffn = 0.0;
    double   ms_router    = 0.0;
    double   ms_down_proj = 0.0;
    double   ms_moe_k1p5  = 0.0;
    double   ms_shared_k2 = 0.0;
    double   ms_up_proj   = 0.0;
    double   ms_comm      = 0.0;
    double   ms_lm_head   = 0.0;
    uint32_t kda_layers   = 0u;
#if KIMI_PREFILL_KDA_L2
    uint32_t kda_split_layers = 0u;
#endif
    uint32_t mla_layers   = 0u;
    uint32_t moe_layers   = 0u;
    uint32_t dense_layers = 0u;
    uint64_t dsa_total_bp = 0u;
    uint64_t dsa_pruned_bp = 0u;
};

// ============================================================================
// Prefill-only replicated shared K2 + router shards. build_prefill_replicas() gathers the five peer TP6
// shards of every MoE layer once at boot (comm_v5 all-gather); the row owner then computes the full shared
// FFN and the full router for its own sequence-parallel rows. Decode keeps reading only its own shard.
// ============================================================================
inline constexpr size_t   REP_SH_CODES_BYTES = 8ull * 56ull * 4096ull;                       // one K2 projection
inline constexpr size_t   REP_SH_BLOB_BYTES  = 3ull * REP_SH_CODES_BYTES + 24576ull * 2ull;  // gate|up|down|F16 scales
inline constexpr uint32_t REP_RT_MAX_ROWS    = (KIMI_EXPERTS + KIMI_TP_RANKS - 1u) / KIMI_TP_RANKS;  // 150
inline constexpr size_t   REP_RT_HDR_BYTES   = 256u;
inline constexpr size_t   REP_ROW_BYTES      = 8192u;                                        // all-gather row
inline constexpr size_t   REP_RT_BLOB_BYTES  =
    ((REP_RT_HDR_BYTES + size_t(REP_RT_MAX_ROWS) * (KIMI_HIDDEN * 2u + 4u) + REP_ROW_BYTES - 1u) / REP_ROW_BYTES) *
    REP_ROW_BYTES;                                                                            // hdr|w|bias|pad
static_assert(REP_SH_BLOB_BYTES % REP_ROW_BYTES == 0u, "shared K2 blob must be a whole number of gather rows");

struct PrefillReplicaLayer {
#if KIMI_PREFILL_DOWN_OWNER_ROWS
    const uint8_t* down_peer[KIMI_TP_RANKS] = {};  // [v7 weights | v7 scales], local shard staged separately
#endif
    const uint8_t*       shared_k2[COMM_V5_MAX_RANKS]   = {};  // per TP rank [gate|up|down|scales]
    const __nv_bfloat16* router_w[COMM_V5_MAX_RANKS]    = {};  // per TP rank [router_cnt, 7168]
    const float*         router_bias[COMM_V5_MAX_RANKS] = {};  // per TP rank [router_cnt]
    uint32_t             router_off[COMM_V5_MAX_RANKS]  = {};
    uint32_t             router_cnt[COMM_V5_MAX_RANKS]  = {};
};

struct PrefillReplicaSet {
#if KIMI_PREFILL_DOWN_OWNER_ROWS
    bool down = false;
#endif
#if KIMI_PREFILL_DOWN_OWNER_ROWS_CHECK
    unsigned long long* down_counts = nullptr;  // compared rows, differing words
    mutable uint64_t down_chunks = 0;
    KimiFastStatus report_down(CommV5Handle* comm, uint32_t rank, bool release, cudaError_t sync = cudaSuccess) const;
#endif
    bool                shared = false;  // every MoE layer has all TP shards of shared_k2 (rank-uniform)
    bool                router = false;  // ... and of the router (implies shared)
    uint32_t            ranks  = 0u;
    kimi::HostNumaBuf   buf{};           // peer shards only; the own shard is the live LoadedLayer data
    PrefillReplicaLayer layers[KIMI_NUM_LAYERS] = {};

    bool free();
};

// The layout is agreed before choosing a tier because the fallback also issues per-layer collectives.
struct PrefillReplicaLayout {
#if KIMI_PREFILL_DOWN_OWNER_ROWS
    bool down = false;
    bool weights_v7 = false;
#endif
    uint32_t indices[KIMI_NUM_LAYERS]{};
    uint32_t count = 0;

    uint64_t peer_bytes(uint32_t ranks, bool with_router) const;
};

KimiFastStatus agree_prefill_replica_layout(CommV5Handle* comm, const kimi::LoadedLayer* layers,
                                           uint32_t num_layers, PrefillReplicaLayout& layout);

// An allocation OOM allows all ranks to retry a smaller tier. Other failures abort startup.
KimiFastStatus build_prefill_replicas(CommV5Handle* comm, const CommV5DevMem* mem,
                                      const kimi::LoadedLayer* layers, const PrefillReplicaLayout& layout,
                                      bool with_router, cudaStream_t st, PrefillReplicaSet& out);

// Reusable GPU-local prefill workspace (pure cudaMalloc, lifetime-aliased, <= 1.50 GiB @ M=4096!)
#if KIMI_PACKED_PREFILL
// The clean trial selects a layer where every rank accepted the packed result.
struct PackedMoeProbe {
    uint32_t first_clean_layer = UINT32_MAX;
    uint32_t target_layer = UINT32_MAX;
    bool request_replay = false;
    bool local_replay = false;
    bool replayed = false;
    uint32_t layers = 0;
};
#endif
struct PrefillV7Workspace {
#if KIMI_PREFILL_SUPERCHUNK_CHECK
    // Test observer of the ordered FP32 sum, before routed normalization and FP8 quantization.
    void* routed_observer = nullptr;
    void (*observe_routed)(void*, uint32_t layer, uint32_t pos, uint32_t pass_rows, bool fused,
                           const float*, uint32_t owner_rows, cudaStream_t) = nullptr;
#endif
#if KIMI_PACKED_PREFILL
    PackedMoeProbe* packed_probe = nullptr;
#endif
    bool            initialized = false;
    PrefillV7Config cfg{};
#if KIMI_PREFILL_SKIP_PLACEHOLDER_ROWS_CHECK
    struct RouterCheck {
        float mesh_digits[2];
        uint32_t local_bad;
    };
    RouterCheck* router_check = nullptr;
    unsigned long long router_gathers = 0;
    unsigned long long router_bad_words = 0;
    unsigned long long router_chunks = 0;
    bool report_router_check(uint32_t rank, bool release);
#endif
    void*           dev_arena   = nullptr;
    size_t          arena_bytes = 0u;
    uint32_t        bank_rows_cap     = 0u;    // Rows allocated per bank[0..8] (ceil(M_max/world) when seq_parallel_bank)
    bool            seq_parallel_bank = false; // True when ws.bank[0..8] is sharded 1/world across ranks

    // Persistent across layers inside a chunk
    __nv_bfloat16* bank[KIMI_MAX_BANK + 1] = {};   // [9][bank_rows_cap, 7168]
    __nv_bfloat16* taps[5]                 = {};   // optional [5][M_max, 7168] if need_dspark_taps
    uint32_t*      d_toks                  = nullptr; // [M_max]

    // Always-live intra-layer buffers
    __nv_bfloat16* norm_bf16  = nullptr;           // [M_max, 7168]
    uint8_t*       norm_fp8   = nullptr;           // [M_max, 7168]
    uint8_t*       norm_sc    = nullptr;           // [M_max, 224]
    __nv_bfloat16* proj_out   = nullptr;           // [M_max, 7168]

    // Dedicated non-aliasing SP scratch buffers (allocated when seq_parallel_bank, ~14.2 MiB @ M=4096)
    __nv_bfloat16* sp_bf16_buf = nullptr;          // [bank_rows_cap, 7168] BF16
    uint8_t*       sp_fp8_buf  = nullptr;          // [bank_rows_cap, 7168] E4M3
    uint8_t*       sp_sc_buf   = nullptr;          // [bank_rows_cap, 224] UE8M0

    // Aliased Phase-A (Attention) & Phase-B (FFN) buffers sharing one union slab!
    // Attention (KDA)
    __nv_bfloat16* q_raw      = nullptr;           // [M_max, 2048]
    __nv_bfloat16* k_raw      = nullptr;           // [M_max, 2048]
    __nv_bfloat16* v_raw      = nullptr;           // [M_max, 2048]
    __nv_bfloat16* g_raw      = nullptr;           // [M_max, 2048]
    __nv_bfloat16* fa_out     = nullptr;           // [M_max, 128]
    uint8_t*       fa_fp8     = nullptr;           // [M_max, 128]
    uint8_t*       fa_sc      = nullptr;           // [M_max, 4]
    __nv_bfloat16* fb_out     = nullptr;           // [M_max, 2048]
    __nv_bfloat16* b_out      = nullptr;           // [M_max, 16]
    __nv_bfloat16* attn_out   = nullptr;           // [M_max, 2048]
    uint8_t*       attn_fp8   = nullptr;           // [M_max, 2048]
    uint8_t*       attn_sc    = nullptr;           // [M_max, 64]
    __nv_bfloat16* ar_out     = nullptr;           // [M_max, 7168] (live only during BF16 AR)

    // Attention (MLA + DSA — aliases over KDA q/k/v/fb!)
    __nv_bfloat16* mla_qa     = nullptr;           // [M_max, 1536]
    uint8_t*       mla_qr_fp8 = nullptr;           // [M_max, 1536]
    uint8_t*       mla_qr_sc  = nullptr;           // [M_max, 48]
    __nv_bfloat16* mla_qb     = nullptr;           // [M_max, 3072]
    __nv_bfloat16* mla_kva    = nullptr;           // [M_max, 576]
    __nv_bfloat16* idx_q      = nullptr;           // [M_max, 4096]
    __nv_bfloat16* idx_k      = nullptr;           // [M_max, 128]
    __nv_bfloat16* idx_w      = nullptr;           // [M_max, 32]
    float*         idx_w_f32  = nullptr;           // [M_max, 32]
#if KIMI_PREFILL_DSA_THRESH
    uint8_t dsa_overlap{};  // startup AND: bit 0 side stream, bit 1 second score slab
    uint8_t overlap_capability(bool streams_ready) const {
        return streams_ready && ev_pp_a && ev_pp_b && ev_pp_c ? (dsa_topk_scores_alt ? 3u : 1u) : 0u;
    }
#endif
#if KIMI_PREFILL_DSA_THRESH_CHECK
    uint32_t* threshold_ref = nullptr;
    unsigned long long threshold_chunks{}, threshold_entries{}, threshold_bad{};
    void report_threshold_check(const char* where) const;
    void finish_threshold_chunk(const CommV5DevMem* mem, unsigned long long previous_bad);
#endif
    uint32_t*      dsa_topk_pos    = nullptr;      // [M_max, 2048]
    float*         dsa_topk_scores = nullptr;      // [dsa_slab_m, 2048]
#if KIMI_DSA_GLOBAL_THRESHOLD
    uint8_t        dsa_threshold_vote = 0;  // intersection of all ranks' startup capabilities
#endif
#if KIMI_DSA_GLOBAL_THRESHOLD_CHECK
    unsigned long long dsa_check_steps = 0, dsa_check_slabs = 0, dsa_check_entries = 0, dsa_check_bad = 0;
    void report_dsa_check(const char* where) const;
#endif
    float*         dsa_topk_scores_alt       = nullptr; // optional [dsa_slab_m, 2048] (8 MiB for stage-one overlap)
    size_t         dsa_topk_scores_alt_bytes = 0u;

    // FFN Dense (Layer 0 — aliases over union slab)
    __nv_bfloat16* dense_gate = nullptr;           // [M_max, 5632]
    __nv_bfloat16* dense_up   = nullptr;           // [M_max, 5632]
    uint8_t*       dense_fp8  = nullptr;           // [M_max, 5632]
    uint8_t*       dense_sc   = nullptr;           // [M_max, 176]

    // FFN MoE (Layers 1..92 — aliases over union slab; ms_ar_f32 aliases over {moe_f32, shared_f32}!)
    __nv_bfloat16* down_loc   = nullptr;           // [M_max, 608]
    __nv_bfloat16* down_lat   = nullptr;           // [M_max, 3584]
    __nv_bfloat16* up_loc     = nullptr;           // [M_max, 1216]
    kimi::RouterCand* r_cands = nullptr;           // [M_max, 16]
    float*         r_scr      = nullptr;           // [M_max, 896]
    uint32_t*      topk_ids   = nullptr;           // [M_max, 16]
    float*         topk_gates = nullptr;           // [M_max, 16]
    float*         moe_f32    = nullptr;           // [M_max, 3584]
    float*         shared_f32 = nullptr;           // [M_max, 7168]
    float*         ms_in_f32  = nullptr;           // [M_max, 10752]
    float*         ms_ar_f32  = nullptr;           // [M_max, 10752] (aliased over moe_f32 + shared_f32!)
    uint8_t*       routed_fp8 = nullptr;           // [M_max, 3584]
    uint8_t*       routed_sc  = nullptr;           // [M_max, 112]

    // Zero-extra-byte weight staging alias (uses unused tail of union slab during Attention/Dense-FFN!)
    uint8_t*       w_stage_attn       = nullptr;
    size_t         w_stage_attn_bytes = 0u;

    // Kernel-specific scratches
    kimi_v7::MoeV7Scratch           moe_sc{};
    kimi_v7::MoeV7SignMeta*         moe_sign_cache                       = nullptr; // [KIMI_NUM_LAYERS] cached device sign-factorization metadata (~84 KiB)
    size_t                          moe_sign_cache_bytes                 = 0u;
    const uint8_t*                  moe_sign_cache_blobs[KIMI_NUM_LAYERS] = {};     // host pointer tag per layer
    uint8_t                         moe_sign_cache_mask[KIMI_NUM_LAYERS]  = {};     // bit0=in verified, bit1=out verified
    uint32_t*                       moe_sign_trace                       = nullptr; // [KIMI_NUM_LAYERS][4] PrefillV7RunArgs::moe_sign_trace (nullable)
    kimi_v7::SharedK2PrefillScratch shk2_sc{};
    kimi_v7::KdaWyScratch           kda_sc{};
#if KIMI_PREFILL_KDA_L2
    cudaEvent_t kda_h1_time[KIMI_NUM_KDA_LAYERS][2]{};
#endif
#if KIMI_PREFILL_KDA_L2_CHECK
    kimi_v7::KdaWyCheck kda_check{};
#endif
    kimi_v7::FlashMlaV7Scratch      mla_sc{};
    kimi_v7::DsaTcScratch           dsa_sc{};
    kimi_v7::DsaPageBoundsV7*       d_dsa_bounds = nullptr;  // [ceil(max_kv_len / 256)]
    size_t                          dsa_bounds_bytes = 0u;
    kimi_v7::MlaSparseUnionScratch  su_sc{};

    // Fallback single-row lm_head scratch (used only if caller passes nullptr for argmax buffers)
    float*    d_fb_amax_val  = nullptr;
    uint32_t* d_fb_amax_id   = nullptr;
    uint32_t* d_fb_out_tok      = nullptr;
    uint32_t* h_fb_out_tok      = nullptr;
    uint32_t* h_act_cnts_pinned = nullptr;  // [dsa_host_count_words] rank counts and diagnostic totals
    cudaEvent_t ev_dr_done   = nullptr;
    cudaEvent_t ev_pp_a      = nullptr;  // Ping-pong: H0 GEMM done (st -> st_side)
    cudaEvent_t ev_pp_b      = nullptr;  // Ping-pong: H0 SP comm+norm+AG done (st_side -> st)
    cudaEvent_t ev_pp_c      = nullptr;  // Ping-pong: H1 GEMM done (st -> st_side)
    uint32_t* d_sh_pf_sr     = nullptr;  // [max_chunk_m] row indices for sharded KV prefill
    uint32_t* d_sh_pf_pg     = nullptr;  // [max_chunk_m] global page IDs for sharded KV prefill
    uint32_t* d_sh_pf_off    = nullptr;  // [max_chunk_m] in-page offsets for sharded KV prefill
#if KIMI_VISION
    int32_t*  d_vision_dst_rows = nullptr;  // [vision_rows_cap()] bank[0] row target per chunk vision embed
    static uint32_t vision_rows_cap(const PrefillV7Config& c) {
#if KIMI_PREFILL_SUPERCHUNK
        return c.capacity();
#else
        return c.max_chunk_m;
#endif
    }
    uint32_t  vision_rows_cap() const { return vision_rows_cap(cfg); }
#endif

    // Reusable 1-layer contiguous prefix-KV+DSA temp buffers (allocated ONLY when cfg.sharded_kv_bulk_tmp)
    __nv_bfloat16* sh_tmp_mla           = nullptr;  // [sh_tmp_cap, 576] BF16 (90 MiB @ 80K; 288 MiB @ 256K)
    __nv_bfloat16* sh_tmp_dsa           = nullptr;  // [sh_tmp_dsa_cap, 128] BF16 (20 MiB @ 80K; 24 MiB @ 96K)
    uint32_t*      d_sh_bulk_rank_lps   = nullptr;  // [COMM_V5_MAX_RANKS * 4096] owned logical pages per rank
    uint32_t*      d_sh_bulk_rank_cnts  = nullptr;  // [COMM_V5_MAX_RANKS] owned logical page count per rank
    uint32_t       sh_tmp_cap           = 0u;       // MLA KV temp buffer capacity (tokens)
    uint32_t       sh_tmp_dsa_cap       = 0u;       // DSA K temp buffer capacity (tokens, decoupled from MLA)

    // Non-owning, set by the engine (survives alloc/free): prefill-only replicated shared K2 / router shards.
    const PrefillReplicaSet* replicas = nullptr;

    bool   alloc(const PrefillV7Config& c);
    bool   layout_arena(size_t rows, size_t bank_rows, bool allocate);
#if KIMI_PREFILL_SUPERCHUNK
    uint32_t arena_rows = 0;
    bool select_arena_rows(uint32_t rows);
#endif
    bool   alloc_scratches(uint32_t mla_hgrp, size_t est_moe_sign_bytes, bool want_s1_ov,
                           uint32_t req_sh_mla, uint32_t req_sh_dsa);
    void   free();
    size_t total_bytes() const;
};

typedef KimiFastStatus (*ShardedBulkLayerViewFn)(
    void* user,
    uint32_t mla_idx,
    const __nv_bfloat16** out_mla_base,
    uint64_t* out_mla_page_stride,
    const __nv_bfloat16** out_dsa_base,
    uint64_t* out_dsa_page_stride,
    cudaStream_t stream);

typedef KimiFastStatus (*ShardedBulkCommitFn)(
    void* user,
    uint32_t mla_idx,
    const __nv_bfloat16* contig_mla_chunk,
    const __nv_bfloat16* contig_dsa_chunk,
    uint32_t sub_m,
    cudaStream_t stream);

#if KIMI_PREFILL_DSA_THRESH
inline uint32_t prefill_table_limit(const PrefillV7Workspace& ws, uint32_t world, uint32_t start,
                                    uint32_t rows, kimi_v7::DsaDispatch policy) {
    return kimi_v7::dsa_table_limit(policy, start, rows, world, std::min(ws.sh_tmp_cap, ws.sh_tmp_dsa_cap),
                                    ws.su_sc.max_kv_len, ws.dsa_sc.max_pages);
}
#endif

struct ShardedBulkKvArgs {
#if KIMI_PREFILL_DSA_THRESH
    bool early_two_stage{};  // full page table prepared below the historical split
    uint32_t min_own_keys{};  // minimum valid keys over the replicated ownership table
#endif
#if KIMI_DSA_PERSIST_BOUNDS
    kimi_v7::DsaBoundPool* bounds{};
    uint32_t local_pages{}, last_lp{};
#endif
    ShardedBulkLayerViewFn layer_view_fn     = nullptr;
    ShardedBulkCommitFn    commit_fn         = nullptr;
    void*                  user              = nullptr;
    const uint32_t*        seq_gpages_dev    = nullptr;
    const uint32_t*        rank_lps_dev      = nullptr;
    const uint32_t*        rank_own_cnts_dev = nullptr;
    uint32_t               max_own_stride    = 0u;
    uint32_t               max_own_pages     = 0u;
    uint32_t               max_local_pages   = 0u;
#if KIMI_DSA_GLOBAL_THRESHOLD
    uint32_t               min_own_pages     = 0u;
#endif
};

#if KIMI_PREFILL_DSA_THRESH
KimiFastStatus prepare_bulk_page_table(PrefillV7Workspace& ws, ShardedBulkKvArgs& bulk,
    const CommV5DevMem& mem, uint32_t world, const uint32_t* pages, uint32_t start, uint32_t rows,
    kimi_v7::DsaDispatch policy, uint32_t* counts, std::vector<uint32_t>& logical, cudaStream_t stream);
#endif

typedef KimiFastStatus (*ShardedMlaPrefillFn)(
    void* user,
    uint32_t mla_idx,
    const kimi::LoadedLayer& L,
    const __nv_bfloat16* mla_qb,
    const __nv_bfloat16* mla_kva,
    const __nv_bfloat16* idx_k,
    const __nv_bfloat16* idx_q,
    const __nv_bfloat16* idx_w,
    const __nv_bfloat16* g_raw,
    uint32_t kv_start_pos,
    uint32_t sub_m,
    __nv_bfloat16* attn_out,
    uint8_t* attn_fp8,
    uint8_t* attn_sc,
    cudaStream_t stream);

struct PrefillV7RunArgs {
    const kimi::LoadedLayer*     layers          = nullptr;
    uint32_t                     num_layers      = KIMI_NUM_LAYERS;
    const __nv_bfloat16*         embed_table     = nullptr;
    const uint8_t*               w_lm_head       = nullptr;
    const uint8_t*               s_lm_head       = nullptr;
    const __nv_bfloat16*         final_norm      = nullptr;
    const __nv_bfloat16*         out_res_norm    = nullptr;
    const __nv_bfloat16*         out_res_proj    = nullptr;
    uint32_t                     vocab_offset    = 0u;
    uint32_t                     vocab_count     = 0u;

    // Live per-layer state (owned by KimiEngine)
    float* const*                kda_states       = nullptr;   // [num_kda] -> [16, 128, 128]
    __nv_bfloat16* const*        conv_hist        = nullptr;   // [num_kda] -> [9 * 2048]
    CtxV6LayerPool*              ctx_pools        = nullptr;   // [num_mla]
    bool*                        dsa_bounds_dirty = nullptr;   // [num_mla] (nullable)

    // Optional comm_v5 collective handles (used only when ws.cfg.rdma_enabled)
    CommV5Handle*                comm             = nullptr;
    const CommV5DevMem*          comm_mem         = nullptr;
    const CommV5DownRouterDesc*  dr_desc          = nullptr;
    int32_t                      decode_split_shared = -1;

    // Optional DSpark tap capture into ws.taps[0..4]
    bool                         capture_dspark_taps  = false;
    uint32_t                     dspark_tap_layers[5] = {76u, 80u, 84u, 88u, 92u};

    // CUDA streams & events
    // Contract when ws.cfg.rdma_enabled == true: (stream_side, ev_split, ev_join) MUST be
    // rank-uniform across all ranks (either all three non-null on every rank, or all three null
    // on every rank), because side-stream overlap and ping-pong prefill alter collective ordering.
    cudaStream_t                 stream_main      = nullptr;
    cudaStream_t                 stream_side      = nullptr;   // nullable -> runs on stream_main (rank-uniform!)
    cudaEvent_t                  ev_split         = nullptr;   // nullable (rank-uniform with stream_side!)
    cudaEvent_t                  ev_join          = nullptr;   // nullable (rank-uniform with stream_side!)

    // Optional final-token lm_head buffers (owned by KimiEngine)
    __nv_bfloat16*               logits_local     = nullptr;   // [vocab_count] BF16 (required if need_head)
    bool                         emit_logits_only = false;     // true -> skip greedy argmax/TP6 gather (e.g. T > 0 Gumbel-Max!)
    float*                       argmax_val       = nullptr;   // [1] (nullable -> uses ws fallback)
    uint32_t*                    argmax_id        = nullptr;   // [1] (nullable -> uses ws fallback)
    uint32_t*                    d_out_token      = nullptr;   // [1] (nullable -> uses ws fallback)
    uint32_t*                    h_pinned_token   = nullptr;   // [1] (nullable -> uses ws fallback)

    // Optional parity/debug taps
    __nv_bfloat16*               out_final_hidden = nullptr;   // [M, 7168] BF16 if non-null
    uint32_t*                    out_bank_cnt     = nullptr;   // final bank_cnt if non-null

    // Optional sharded-KV MLA hook (unifies 6-way sharded sched_v7 prefill onto full prefill_v7!)
    ShardedMlaPrefillFn          sharded_mla_fn   = nullptr;
    void*                        sharded_mla_user = nullptr;
    const ShardedBulkKvArgs*     sharded_bulk_kv  = nullptr;

    // Optional per-stage CUDA-event profiler
    PrefillV7Profile*            prof             = nullptr;
#if KIMI_VISION
    // Optional rank-0 vision embeddings to broadcast & overwrite placeholder rows in bank[0] before layer 0.
    // num_embeds == 0 (default): text-only path, zero extra kernels/collectives (bit-identical to KIMI_VISION=0).
    kimi::vision::InjectDesc     vision_inject{};
#endif

    // True when dense MXFP8 weights on args.layers were repacked in-place to v7 layout at boot
    bool                         weights_v7_repacked = false;

    // The default (-1) and 1 enable these kernels. Direct callers can pass 0 for the reference path.
    int                          opt_kda_inter48       = -1;
#if KIMI_PREFILL_KDA_L2
    bool                         kda_wy_reference      = false;  // Unsplit 384-row schedule for parity runs.
#endif
    int                          opt_moe_prewht_fc1    = -1;
    int                          opt_moe_postwht_4pass = -1;

    // Lossless (bit-identical) prefill wire cuts; the default (-1) and 1 enable them, 0 selects the
    // reference collectives. The value must be identical on every rank because it changes the wire schedule.
    //   opt_shared_direct_row: reduce the shared FFN onto the SP row owners and send Up alone (2 B/col).
    //   opt_dsa_owner_merge  : Stage-1 DSA Top-K merge on the query-row owner + position-only gather.
    int                          opt_shared_direct_row = -1;
    int                          opt_dsa_owner_merge   = -1;

    // --turbo only: lossy routed-MoE FC1 variant (kimi_v7::launch_moe_prefill_v7 turbo_fp8). 0 = exact; the engine
    // passes kimi_v7::moe_prefill_v7_turbo_fp8_variant() with --turbo and 0 otherwise.
    uint32_t                     moe_turbo_fp8         = 0u;
    // --turbo only: single-pass FP16 KDA WY prefill (KIMI_TURBO_KDA_FP16). 0 = exact split-FP16.
    uint32_t                     kda_turbo_fp16        = 0u;

    // Interior KDA checkpoints of this chunk (one-pass C=1 prefill plan, sched_v7/prefill_plan.h). After
    // kda_ckpt_rows[i] rows every KDA layer j copies its recurrent state to kda_ckpt_state[i] + j * kKdaCkptStateFloats
    // and its conv history to kda_ckpt_conv[i] + j * kKdaCkptConvElems (one scheduler KDA slot per checkpoint), as a
    // chunk ending there would leave them (kimi_v7::KdaWyCheckpoints). 0 = none.
    static constexpr uint32_t    kKdaCkptMax         = 3u;
    static constexpr size_t      kKdaCkptStateFloats = size_t(KIMI_HEADS_TP6) * KIMI_HEAD_DIM * KIMI_HEAD_DIM;
    static constexpr size_t      kKdaCkptConvElems   = 9u * size_t(KIMI_KDA_OUT_TP6);
    uint32_t                     kda_ckpt_count               = 0u;
    uint32_t                     kda_ckpt_rows[kKdaCkptMax]   = {};
    float*                       kda_ckpt_state[kKdaCkptMax]  = {};
    __nv_bfloat16*               kda_ckpt_conv[kKdaCkptMax]   = {};

    // Row-coupling report of this chunk (both nullable). moe_sign_trace: device [num_layers][4], the routed MoE's
    // chunk-wide fallback flags of layer l at [4l..4l+3] (kimi_v7::launch_moe_prefill_v7 sign_trace); entries of layers
    // without routed MoE are left as they were. out_row_coupled (host): incremented once per MLA layer that ran a path
    // whose result for a row can depend on the chunk's other rows. For a superchunk each trace word
    // has one bit per original 4096-row slice, in ascending row order.
    uint32_t*                    moe_sign_trace               = nullptr;
    uint32_t*                    out_row_coupled              = nullptr;
};

#if KIMI_PREFILL_DSA_THRESH
// Run a single MLA and dense FFN layer on the single-GPU mesh.
KimiFastStatus replay_dsa_dispatch(PrefillV7Workspace& ws, const PrefillV7RunArgs& args,
                                   unsigned rows, unsigned start, kimi_v7::DsaDispatch limits, bool legacy, uint8_t* snapshot,
                                   void (*sim_send_barrier)(cudaStream_t, const char*));
#endif
#if KIMI_DSA_GLOBAL_THRESHOLD
// Run stage one in isolation on a packed key shard with a fresh set of collective slots.
KimiFastStatus replay_dsa_stage(PrefillV7Workspace& ws, const PrefillV7RunArgs& args,
                                unsigned rows, unsigned first_pos, const __nv_bfloat16* keys,
                                unsigned local_keys, const unsigned* pages, bool global_floor);
#endif
#if KIMI_DSA_PERSIST_BOUNDS && KIMI_DSA_ADAPTIVE_STAGE2
// Runs the absorbed second stage on an already merged tile for single-GPU mesh parity tests.
KimiFastStatus test_absorbed_stage2(PrefillV7Workspace& ws, const PrefillV7RunArgs& args,
                                    const __nv_bfloat16* pages, uint64_t stride, uint32_t rows,
                                    uint32_t prefix, bool full_reference);
#endif

// Executes one full prefill chunk of M tokens (1 <= M <= ws.cfg.max_chunk_m) across all args.num_layers!
KimiFastStatus exec_prefill_chunk_v7(
    PrefillV7Workspace& ws,
    const PrefillV7RunArgs& args,
    const uint32_t* h_tokens,
    uint32_t M,
    uint32_t start_pos,
    bool is_last_chunk,
    bool need_head,
    uint32_t* out_next_token);

#if KIMI_TURBO_PREFILL_DYNK
KimiFastStatus exec_prefill_chunk_v7(
    PrefillV7Workspace& ws, const PrefillV7RunArgs& args, const uint32_t* h_tokens, uint32_t M,
    uint32_t start_pos, bool is_last_chunk, bool need_head, uint32_t* out_next_token, uint32_t dynk_rows);
#endif
#if KIMI_PACKED_PREFILL
// Each member owns a disjoint, preallocated workspace, writable state, KV pool
// and output buffers. Both use the same model and main stream. On error discard
// the private state of both members. The pair publishes lengths and tokens together.
struct PackedPrefillMember {
    PrefillV7Workspace& ws;
    const PrefillV7RunArgs& args;
    const uint32_t* tokens;
    uint32_t rows;
    uint32_t start;
    bool need_head;
    uint32_t* next_token;
};

// Each member uses either contiguous KV or a disjoint two-stage bulk sharded view.
// An unsupported MLA dispatch sets unsupported before any sequence state is written.
// The first workspace must fit both members' rows.
KimiFastStatus exec_packed_prefill_pair_v7(const PackedPrefillMember& first,
                                          const PackedPrefillMember& second, bool* unsupported = nullptr);

// Both members' routed inputs are contiguous in ws.down_lat/topk_ids/topk_gates.
// Output is ws.moe_f32 in the same row order. Call after routing and before any
// consumer or ReduceScatter. All TP ranks must enter with the same row counts
// and a live control handle. A local workspace uses a null control handle.
KimiFastStatus exec_packed_moe_pair_v7(PrefillV7Workspace& ws, const kimi::LoadedLayer& layer,
                                      uint32_t first, uint32_t second, cudaStream_t stream,
                                      CommV5Handle* comm, bool* replayed = nullptr);
#endif

}  // namespace kimi_prefill_v7
