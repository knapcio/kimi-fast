// moe_prefill_v7.cuh — Zero-Host-Sync BM=80/40/32 Fused FC1 (Multi-Tile L2 Weight Sharing) +
// BM=128 Down & Deterministic Scatter (sm_121a, 0 B spills, M = 1..4096!)
//
// Architecture:
//   1. Device-side hybrid grouping (1 kernel, ZERO cudaStreamSynchronize, ZERO D2H copies!):
//      Emits subtile-aligned FC1 tiles (tagging bit 31 of expert_id for non-final multi-tile experts),
//      BM=128 Down tiles, and L2-sized super-batches.
//   2. Pre-WHT BM=80 FC1 reuses L2-cached weights across sibling expert tiles.
//      If input sign verification fails, the shared-X BM=80 kernel computes FC1.
//      Explicit reference dispatch uses BM=40 for M >= 512 and BM=32 otherwise.
//   3. BM=80 Down accumulates Q14.17 and applies post-WHT across size-dependent
//      output-block passes. BM=128 SMEM-resident Down handles the sign fallback.
#pragma once

#include "moe_down_plan.h"
#include "../include/kimi_fast.h"
#include "../include/kimi_moe_compact_scales.h"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <type_traits>

// Compile-time switch, off by default. make EXTRA_CXXFLAGS=-DKIMI_PREFILL_GROUP_PARALLEL=1 groups the chunk's
// (row, slot) pairs by expert with three multi-CTA kernels (count, scan, scatter) instead of the single-CTA
// moe_v7_group_hybrid_kernel. Counts, tiles and super-batches are byte-identical and every expert's list holds the
// same (row, gate) pairs; only the order inside one expert's list can differ (ascending pair order here; the
// single-CTA kernel ranks the lanes of one 32-pair visit with a shared-memory atomic). No consumer depends on that
// order: FC1 and Down compute each list slot from its own row alone and read it back from the same slot, and Down
// accumulates exact Q14.17 integers, so the layer output and the fallback flags are byte-identical and ranks built
// with and without the switch produce the same bytes.
// KIMI_PREFILL_GROUP_PARALLEL_CHECK=1 (requires the switch) also runs the single-CTA kernel into separate buffers on
// every launch and checks both forms on the device (order-free); "[group-check]" lines on stderr.
#ifndef KIMI_PREFILL_GROUP_PARALLEL
#define KIMI_PREFILL_GROUP_PARALLEL 0
#endif
#ifndef KIMI_PREFILL_GROUP_PARALLEL_CHECK
#define KIMI_PREFILL_GROUP_PARALLEL_CHECK 0
#endif
// 1 = post-WHT BM=80 MoE Down aggregates Q14.17 updates per-CTA into private non-atomic shard buffers (zero
// global red.add atomics) with a 512 B SMEM touched-token bitmap and a fused coalesced shard-reduce + WHT finalize;
// byte-identical to 0. Default 0 = compiled out (identical ptxas).
#ifndef KIMI_PREFILL_DOWN_LOCAL_AGG
#define KIMI_PREFILL_DOWN_LOCAL_AGG 0
#endif
static_assert(std::is_integral<std::remove_cv_t<decltype(KIMI_PREFILL_GROUP_PARALLEL)>>::value &&
                  (KIMI_PREFILL_GROUP_PARALLEL == 0 || KIMI_PREFILL_GROUP_PARALLEL == 1),
              "KIMI_PREFILL_GROUP_PARALLEL must be the integer constant 0 or 1");
static_assert(std::is_integral<std::remove_cv_t<decltype(KIMI_PREFILL_GROUP_PARALLEL_CHECK)>>::value &&
                  (KIMI_PREFILL_GROUP_PARALLEL_CHECK == 0 || KIMI_PREFILL_GROUP_PARALLEL_CHECK == 1),
              "KIMI_PREFILL_GROUP_PARALLEL_CHECK must be the integer constant 0 or 1");
static_assert(KIMI_PREFILL_GROUP_PARALLEL_CHECK == 0 || KIMI_PREFILL_GROUP_PARALLEL == 1,
              "KIMI_PREFILL_GROUP_PARALLEL_CHECK requires KIMI_PREFILL_GROUP_PARALLEL=1");
static_assert(std::is_integral<std::remove_cv_t<decltype(KIMI_PREFILL_DOWN_LOCAL_AGG)>>::value &&
                  (KIMI_PREFILL_DOWN_LOCAL_AGG == 0 || KIMI_PREFILL_DOWN_LOCAL_AGG == 1),
              "KIMI_PREFILL_DOWN_LOCAL_AGG must be the integer constant 0 or 1");

// Combine full 4096-row MoE slices, retaining their independent WHT fallback decisions.
#ifndef KIMI_PREFILL_SUPERCHUNK
#define KIMI_PREFILL_SUPERCHUNK 0
#endif
// Compare each super-chunk with consecutive original launches in separate output storage.
#ifndef KIMI_PREFILL_SUPERCHUNK_CHECK
#define KIMI_PREFILL_SUPERCHUNK_CHECK 0
#endif
static_assert(!KIMI_PREFILL_SUPERCHUNK_CHECK || KIMI_PREFILL_SUPERCHUNK,
              "super-chunk checking requires super-chunks");

// In --turbo pre-WHT FC1, scale each FP32 K-block partial after its eight MMAs.
#ifndef KIMI_PREFILL_ALPHA_ON_WEIGHTS
#define KIMI_PREFILL_ALPHA_ON_WEIGHTS 0
#endif

namespace kimi_v7 {

static constexpr uint32_t MOE_V7_BM              = 128u;
static constexpr uint32_t MOE_V7_FC1_BM          = 32u;
static constexpr uint32_t MOE_V7_MAX_M           = 4096u;
static constexpr uint32_t MOE_V7_MAX_PAIRS       = MOE_V7_MAX_M * KIMI_TOP_K;                         // 65,536
static constexpr uint32_t MOE_V7_MAX_TILES       = (MOE_V7_MAX_PAIRS / MOE_V7_BM) + KIMI_EXPERTS;     // 1,408
static constexpr uint32_t MOE_V7_MAX_TILES_32    = (MOE_V7_MAX_PAIRS / MOE_V7_FC1_BM) + KIMI_EXPERTS; // 2,944
static constexpr uint32_t MOE_V7_SUB_STRIDE_U32  = 9216u * 512u;                                      // >= ceil(65536/8)+896 subtiles
static constexpr uint32_t MOE_V7_MAX_SBS         = 256u;
static constexpr uint32_t MOE_V7_WORK_CTRS       = 2048u;
static constexpr uint32_t MOE_V7_BATCH_TILES     = 12u;                                               // kept for header compatibility
static constexpr uint32_t MOE_V7_DEFAULT_SB_ROWS = 8192u;                                             // [8192, 512] FP32 = 16 MiB standalone buffer (fits M=4096 ob_step=4 Q31.32 acc_i64 in L2)

#if KIMI_PREFILL_DOWN_TWO_PASS
// One word per BM80 tile after the normal and debug Down launch counters.
static constexpr uint32_t MOE_V7_DEFERRED_TILE_OFFSET = 64u;
#endif

struct MoeV7Tile {
    uint32_t expert_id;
    uint32_t start_off;
    uint32_t nr;
    uint32_t sub_off;
};

struct MoeV7SbDesc {
    uint32_t t0;
    uint32_t t1;
    uint32_t pair0;
    uint32_t pair1;
    uint32_t sub0;
    uint32_t sub1;
};

#if KIMI_PREFILL_SUPERCHUNK
constexpr uint32_t MOE_V7_SUPER_M = 4u * MOE_V7_MAX_M;
#endif

struct MoeV7Scratch {
#if KIMI_PREFILL_SUPERCHUNK
    void* super_storage = nullptr;
    static size_t super_bytes();
    bool reserve_super();
#if KIMI_PREFILL_SUPERCHUNK_CHECK
    unsigned long long super_checks = 0, super_diffs = 0, reported_diffs = 0;
    unsigned long long super_steps = 0, bad_steps = 0;
    void finish_super_step(bool matched);
    uint32_t check_rank = 0;
#endif
#endif
    uint32_t*    sorted_tok    = nullptr;  // [65536]
    float*       sorted_gate   = nullptr;  // [65536]
    uint32_t*    pair_loc      = nullptr;  // [65536] exact global sorted pair index in [0..total_pairs)
    MoeV7Tile*   tiles         = nullptr;  // [1408] BM=128 Down tiles
    MoeV7Tile*   tiles_fc1     = nullptr;  // [2944] BM=32  FC1 tiles
    MoeV7SbDesc* sbs           = nullptr;  // [256] super-batch descriptors
    uint32_t*    d_num_tiles   = nullptr;  // [4]: [0]=nt32, [1]=nt128, [2]=nsb
    uint32_t*    d_work_ctrs   = nullptr;  // [2048]
    uint32_t*    down_pre_btab = nullptr;  // [4, 9216, 512] uint32 (72.0 MiB)
    float*       tile_out      = nullptr;  // optional [sb_rows, 512] FP32 (0 B when bridge passes ws.ms_in_f32!)
#if KIMI_PREFILL_GROUP_PARALLEL
    uint32_t*    group_part    = nullptr;  // [32, 896] per-CTA expert counts, then each CTA's first list slot
#endif
#if KIMI_PREFILL_DOWN_LOCAL_AGG
    static constexpr uint32_t DOWN_AGG_MAX_CTAS = 48u;
    int32_t*     down_agg      = nullptr;  // [48, 4096, 128] int32 private per-CTA Q14.17 shard accumulators (96 MiB)
    uint32_t*    down_agg_mask = nullptr;  // [48, 128] uint32 touched-token bitmaps (24 KiB)
#endif
#if KIMI_PREFILL_GROUP_PARALLEL_CHECK
    // Outputs of the single-CTA reference grouping, compared with the multi-CTA outputs on every launch.
    uint32_t*    ref_sorted_tok  = nullptr;  // [65536]
    float*       ref_sorted_gate = nullptr;  // [65536]
    uint32_t*    ref_pair_loc    = nullptr;  // [65536]
    MoeV7Tile*   ref_tiles_dn    = nullptr;  // [2944] Down tiles (BM=128 or BM=80)
    MoeV7Tile*   ref_tiles_fc1   = nullptr;  // [2944]
    MoeV7SbDesc* ref_sbs         = nullptr;  // [1408]
    uint32_t*    ref_num_tiles   = nullptr;  // [4]
    uint32_t*    ref_mark        = nullptr;  // [65536 + 4] claim bits of the list check, then one launch's results
#endif
    uint32_t     tile_out_rows = 0u;
#if KIMI_PREFILL_ALPHA_ON_WEIGHTS
    bool scale_block_accum = false;  // Engine arithmetic mode, retained across scratch allocation.
#endif
    size_t       total_bytes   = 0u;

#if KIMI_PREFILL_DOWN_TWO_PASS && KIMI_PREFILL_DOWN_TWO_PASS_CHECK
    static constexpr size_t down_reference_bytes = size_t(kDownSinglePassRows) * KIMI_ROUTED_HIDDEN * sizeof(float);
    static constexpr size_t down_check_bytes = down_reference_bytes + 2u * sizeof(unsigned long long);
    float* down_reference = nullptr;  // [kDownSinglePassRows, KIMI_ROUTED_HIDDEN]
    unsigned long long* down_mismatches = nullptr;  // [2]: FP32 outputs, slice fallback flags
    uint64_t down_values_checked = 0u;
    uint64_t down_check_steps = 0u;
    bool report_down_check(uint32_t rank, bool release);
#endif

    static size_t calc_total_bytes(bool alloc_tile_out = true, uint32_t sb_rows = MOE_V7_DEFAULT_SB_ROWS);
    bool alloc(bool alloc_tile_out = true, uint32_t sb_rows = MOE_V7_DEFAULT_SB_ROWS);
    void free();
};

struct alignas(16) MoeV7SignMeta {
    uint32_t sign_in_mask[112];   // 448 B
    uint32_t sign_out_mask[112];  // 448 B
    uint32_t sign_in_ok;          //   4 B
    uint32_t sign_out_ok;         //   4 B
    float    max_abs_in_scale;    //   4 B (max finite |gate_su| / |up_su| across all 896 experts)
    uint32_t _pad;                //   4 B
};
static_assert(sizeof(MoeV7SignMeta) <= 2048u, "MoeV7SignMeta fits 1 reserved subtile");

// Post-WHT Down output-block plans for ob_step 8 (M > 2340). Each block sums integer Q14.17
// independently. A clip changes the arithmetic for its entire pass and all subsequent passes.
enum MoeDownPlan : uint32_t {
    MOE_DOWN_PLAN_AUTO    = 0u,  // {8, 8, 8, 4}: smallest last pass, so the exposed ReduceScatter tail is 4 blocks
    MOE_DOWN_PLAN_8866    = 1u,  // {8, 8, 6, 6}: previous schedule (A/B reference)
    MOE_DOWN_PLAN_10_10_8 = 2u,  // {10, 10, 8}: 3 passes, one fewer btab re-read, 20 MiB slices (A/B probe)
};

struct MoeDownPassCallbacks {
    void (*on_fc1_done)(void* user, cudaStream_t stream) = nullptr;
    void (*on_pass_done)(void* user, uint32_t pass, uint32_t n_passes,
                         uint32_t ob0, uint32_t ob_cnt, cudaStream_t stream) = nullptr;
    void*    user             = nullptr;
    uint32_t ob_step_override = 0u;  // 0 = auto; non-zero divisor of 28, or 8 for the post-WHT plan below
    uint32_t down_plan        = MOE_DOWN_PLAN_AUTO;  // post-WHT ob_step 8 plan (MoeDownPlan)
    // Post-WHT only: consumes the pass's Q14.17 slice on `stream` in place of the FP32 finalize and
    // on_pass_done (fused finalize + ReduceScatter pack). The consumer must honour meta->sign_out_ok
    // (WHT finalize when 1, plain Q14.17 -> FP32 when 0) and must not expect FP32 in out_accum.
    void (*pack_postwht)(void* user, uint32_t pass, uint32_t n_passes, uint32_t ob0, uint32_t ob_cnt,
                         const MoeV7SignMeta* meta, cudaStream_t stream) = nullptr;
    bool     zero_whole_accum = false;  // A/B reference only: one full memset instead of per-pass L2-resident slices
#if KIMI_PREFILL_DOWN_TWO_PASS
    // At 512..1170 rows AUTO and explicit width 14 share the full-width clipping decision.
    // Other partial widths require opting into the historical per-pass arithmetic.
    bool legacy_per_pass_clipping = false;
#endif
};

// Full layout: bitwise sign verification of the layer's expert scales. Compact layout (kimi_moe_compact_scales.h):
// the factorization was proven when the layer was compacted, so the meta comes from the layer sign tail with
// sign_in_ok = check_in, sign_out_ok = check_out and the same masks / max_abs_in_scale the full verifier yields.
bool     launch_moe_v7_verify_signs(const uint8_t* moe_blobs, MoeV7SignMeta* d_out_meta,
                                    bool check_in, bool check_out, cudaStream_t stream,
                                    kimi::MoeLayout layout = kimi::MoeLayout::Full);
// Slice width for planning the ReduceScatter callbacks before launching Down.
uint32_t moe_prefill_v7_query_down_ob_step(uint32_t M, int* out_scatter_mode = nullptr,
                                           int postwht_override = -1);

bool launch_moe_prefill_v7(
    const __nv_bfloat16* x_latent,   // [M, 3584] BF16
    const uint32_t* topk_ids,        // [M, 16]
    const float* topk_gates,         // [M, 16]
    const uint8_t* moe_blobs,        // one layer's expert blob (`layout`)
    float* out_accum,                // [M, 3584] FP32 (fully overwritten; 100% bit-exact deterministic!)
    uint32_t M,
    MoeV7Scratch& sc,
    cudaStream_t stream,
    float* ext_tile_out = nullptr,          // optional external FP32 buffer (e.g. dead ws.ms_in_f32!)
    uint32_t ext_tile_out_cap_rows = 0u,    // capacity in 3584-float rows (>= 128)
    const MoeDownPassCallbacks* pass_cb = nullptr,
    int prewht_override = -1,
    int postwht_override = -1,
    const MoeV7SignMeta* cached_sign_meta = nullptr,
    kimi::MoeLayout layout = kimi::MoeLayout::Full,  // bit-identical results for both layouts
    // Optional [4] device trace of the chunk-wide fallback flags: (sign_in_ok, sign_out_ok) after setup, then after
    // the last Down pass. A flag set in [0..1] and clear in [2..3] means its fallback fired for this launch.
    // Super-chunks (2..4 full slices) use one bit per slice in each of the same four words.
    uint32_t* sign_trace = nullptr,
    // Lossy --turbo FC1 (0 = exact). A non-zero value must equal moe_prefill_v7_turbo_fp8_variant(), otherwise the
    // launch fails. It replaces the pre-WHT FC1 only: Down, the input-sign fallback (exact FC1 for the whole chunk)
    // and the Down clip fallback are unchanged, and every row's output still depends on that row alone. Super-chunk
    // launches (M > MOE_V7_MAX_M, never planned with --turbo) require 0.
    uint32_t turbo_fp8 = 0u);

// KIMI_TURBO_PREFILL_FP8 as this library was compiled (0 = no lossy FC1 compiled in).
uint32_t moe_prefill_v7_turbo_fp8_variant();

#if KIMI_PREFILL_GROUP_PARALLEL
enum MoeV7GroupForm : uint32_t {
    MOE_V7_GROUP_SERIAL   = 0u,  // single-CTA moe_v7_group_hybrid_kernel
    MOE_V7_GROUP_PARALLEL = 1u,  // count / scan / scatter kernels (the default of this build)
};

// Test hook: the grouping form launch_moe_prefill_v7 uses from the next launch on (process-wide; set it while no
// launch is being issued on another thread). The check build always runs both forms.
void moe_v7_set_group_form(MoeV7GroupForm form);

// Test hook: only the grouping stage of launch_moe_prefill_v7, with the arguments that call derives from the same
// M / ext_tile_out_cap_rows / overrides (x_latent and out_accum not aliased, no pass callbacks), in `form`.
// Writes sc.sorted_tok, sorted_gate, pair_loc, tiles, tiles_fc1, sbs, d_num_tiles and clears the work counters.
bool launch_moe_v7_group_only(const uint32_t* topk_ids, const float* topk_gates, uint32_t M, MoeV7Scratch& sc,
                              uint32_t ext_tile_out_cap_rows, int prewht_override, int postwht_override,
                              MoeV7GroupForm form, cudaStream_t stream);
#endif

#if KIMI_PREFILL_GROUP_PARALLEL_CHECK
// Check build: waits for `stream`, then prints the cumulative comparison counters after the first call, every 64
// calls, whenever the mismatch count changed, and when `force` is set (one "[group-check]" line). Returns false when
// the counters cannot be read.
bool moe_v7_group_check_report(uint32_t rank, const char* why, bool force, cudaStream_t stream);
#endif

}  // namespace kimi_v7
