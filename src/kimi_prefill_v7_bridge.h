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

#include "../include/kimi_fast.h"
#include "../include/kimi_kernels.cuh"
#include "../include/kimi_loader.h"
#include "../ctx_v6/kimi_ctx_v6.h"
#include "../comm_v5/kimi_comm_v5.h"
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

namespace kimi_prefill_v7 {

// Shared env helpers for sharded prefill temp-buffer & multi-wave slot controls
inline uint32_t pf_sh_tmp_mla_cap_env() {
    const char* v = std::getenv("KIMI_PF_SH_TMP_MLA_CAP");
    if (!v || !v[0]) return 262144u;
    char* endp = nullptr;
    long raw = std::strtol(v, &endp, 10);
    if (endp == v) return 262144u;
    if (raw < 81920L) raw = 81920L;
    if (raw > 524288L) raw = 524288L;
    uint32_t val = static_cast<uint32_t>(raw);
    val = (val + 128u) & ~255u;
    if (val < 81920u) val = 81920u;
    if (val > 524288u) val = 524288u;
    return val;
}

inline bool pf_sh_w_batch4_env() {
    const char* v = std::getenv("KIMI_PF_SH_W_BATCH4");
    if (!v || !v[0]) return false;
    return std::atoi(v) != 0;
}

inline bool pf_moe_rs_overlap_env(bool default_val = false) {
    const char* v = std::getenv("KIMI_PF_MOE_RS_OVERLAP");
    if (!v || !v[0]) return default_val;
    return std::atoi(v) != 0;
}

inline bool pf_2stage_s1_overlap_env() {
    const char* v = std::getenv("KIMI_PF_2STAGE_S1_OVERLAP");
    if (!v || !v[0]) return true;
    return std::atoi(v) != 0;
}

struct PrefillV7Config {
    uint32_t max_chunk_m           = 4096u;   // Up to 4096 tokens per chunk (MOE_V7_MAX_M)
    uint32_t max_kv_len            = 65536u;  // Max MLA/DSA context length
    uint32_t dsa_slab_m            = 1024u;   // Query slab size for >2048 DSA scoring (multiple of 64)
    uint32_t dsa_wave_pages        = 32u;     // 32 pages = 8,192 keys/wave (multi-wave fallback if more survive)
    bool     rdma_enabled          = false;
    bool     tp6_sharded_moe_dense = false;
    bool     need_dspark_taps      = false;
    bool     enable_dsa_pruning    = true;
    uint32_t world_size            = 1u;      // Cluster world size (e.g. 6 for TP6; >=2 enables KIMI_PF_V7_SEQ_PARALLEL)
    bool     sharded_kv_bulk_tmp   = false;   // Alloc reusable 1-layer 64K contiguous MLA+DSA temp buffer (88 MiB, sharded_kv only)
};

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
    uint32_t mla_layers   = 0u;
    uint32_t moe_layers   = 0u;
    uint32_t dense_layers = 0u;
    uint64_t dsa_total_bp = 0u;
    uint64_t dsa_pruned_bp = 0u;
};

// Reusable GPU-local prefill workspace (pure cudaMalloc, lifetime-aliased, <= 1.50 GiB @ M=4096!)
struct PrefillV7Workspace {
    bool            initialized = false;
    PrefillV7Config cfg{};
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
    uint32_t*      dsa_topk_pos    = nullptr;      // [M_max, 2048]
    float*         dsa_topk_scores = nullptr;      // [dsa_slab_m, 2048]
    float*         dsa_topk_scores_alt       = nullptr; // optional [dsa_slab_m, 2048] (8 MiB when KIMI_PF_2STAGE_S1_OVERLAP=1)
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
    kimi_v7::SharedK2PrefillScratch shk2_sc{};
    kimi_v7::KdaWyScratch           kda_sc{};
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
    uint32_t* h_act_cnts_pinned = nullptr;  // [COMM_V5_MAX_RANKS] pinned host counts for 2-stage active-key partition
    cudaEvent_t ev_dr_done   = nullptr;
    cudaEvent_t ev_pp_a      = nullptr;  // Ping-pong: H0 GEMM done (st -> st_side)
    cudaEvent_t ev_pp_b      = nullptr;  // Ping-pong: H0 SP comm+norm+AG done (st_side -> st)
    cudaEvent_t ev_pp_c      = nullptr;  // Ping-pong: H1 GEMM done (st -> st_side)
    uint32_t* d_sh_pf_sr     = nullptr;  // [max_chunk_m] row indices for sharded KV prefill
    uint32_t* d_sh_pf_pg     = nullptr;  // [max_chunk_m] global page IDs for sharded KV prefill
    uint32_t* d_sh_pf_off    = nullptr;  // [max_chunk_m] in-page offsets for sharded KV prefill

    // Reusable 1-layer contiguous prefix-KV+DSA temp buffers (allocated ONLY when cfg.sharded_kv_bulk_tmp)
    __nv_bfloat16* sh_tmp_mla           = nullptr;  // [sh_tmp_cap, 576] BF16 (90 MiB @ 80K; 288 MiB @ 256K)
    __nv_bfloat16* sh_tmp_dsa           = nullptr;  // [sh_tmp_dsa_cap, 128] BF16 (20 MiB @ 80K; 24 MiB @ 96K)
    uint32_t*      d_sh_bulk_rank_lps   = nullptr;  // [COMM_V5_MAX_RANKS * 4096] owned logical pages per rank
    uint32_t*      d_sh_bulk_rank_cnts  = nullptr;  // [COMM_V5_MAX_RANKS] owned logical page count per rank
    uint32_t       sh_tmp_cap           = 0u;       // MLA KV temp buffer capacity (tokens)
    uint32_t       sh_tmp_dsa_cap       = 0u;       // DSA K temp buffer capacity (tokens, decoupled from MLA)

    bool   alloc(const PrefillV7Config& c);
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

struct ShardedBulkKvArgs {
    ShardedBulkLayerViewFn layer_view_fn     = nullptr;
    ShardedBulkCommitFn    commit_fn         = nullptr;
    void*                  user              = nullptr;
    const uint32_t*        seq_gpages_dev    = nullptr;
    const uint32_t*        rank_lps_dev      = nullptr;
    const uint32_t*        rank_own_cnts_dev = nullptr;
    uint32_t               max_own_stride    = 0u;
    uint32_t               max_own_pages     = 0u;
    uint32_t               max_local_pages   = 0u;
};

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
    // on every rank), because side-stream overlap & KIMI_PF_V7_PINGPONG alter collective ordering.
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

    // True when dense MXFP8 weights on args.layers were repacked in-place to v7 layout at boot
    bool                         weights_v7_repacked = false;

    // Snapshotted Wave F runtime overrides (-1 = read env, 0 = force off, 1 = force on).
    // KimiEngine sets 0/1 from startup snapshot so mid-process setenv() cannot diverge ranks.
    int                          opt_kda_inter48       = -1;
    int                          opt_moe_prewht_fc1    = -1;
    int                          opt_moe_postwht_4pass = -1;
};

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

}  // namespace kimi_prefill_v7
