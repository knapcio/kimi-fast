// moe_prefill_v7.cuh — Zero-Host-Sync BM=80/40/32 Fused FC1 (Multi-Tile L2 Weight Sharing) +
// BM=128 Down & Deterministic Scatter (sm_121a, 0 B spills, M = 1..4096!)
//
// Architecture:
//   1. Device-side hybrid grouping (1 kernel, ZERO cudaStreamSynchronize, ZERO D2H copies!):
//      Emits subtile-aligned FC1 tiles (tagging bit 31 of expert_id for non-final multi-tile experts),
//      BM=128 Down tiles, and L2-sized super-batches.
//   2. Single-pass 512-thread `fc1_2xc_prewht_bm80_kernel` (`KIMI_PF_MOE_PREWHT_FC1=1`, default 1:
//      pre-WHT128 aliased into dead `out_accum` + XOR-swizzled `ldmatrix.x4/x2.b16` shared by Gate & Up),
//      `fc1_2xc_shx_bm80_kernel` (opt-in `KIMI_PF_MOE_FC1_BM80=1` for M >= 1024) /
//      `fc1_4xc_shx_bm40_kernel` (default for M >= 512) / `fc1_4xc_bm32_kernel` (M < 512):
//      Warps 0..7 compute Gate[c=0..3], Warps 8..15 compute Up[c=0..3], reusing L2-cached weights
//      (`ld_stream_v4`) across sibling tiles of multi-tile experts (`KIMI_PF_MOE_FC1_L2_SHARE=1`),
//      then fusing SiTU + down_su + WHT128 into subtile-packed `down_pre_btab` (`0` spills).
//   3. BM=128 / BM=80 Down & Scatter:
//      - Default (`KIMI_PF_MOE_POSTWHT_4PASS=1`, default 1, MODE=3): BM=80 512-thread dual-OB SMEM-resident
//        `btab` Down with direct register Q14.17 scatter + post-Down in-place WHT128 & `norm_sign_out`
//        across 4 even passes (`8+8+6+6` at M=4096, `14+14` at M=2048, `28` at M<=1170).
//      - Default (`KIMI_PF_MOE_SCATTER_MODE=3`): deterministic in-place Q14.17 `red.global.add.s32`
//        with L2-hot `<= 8 MiB` ob_step slices + vectorized `int4->float4` convert (`det == 0`),
//        defaulting to 1-CTA/SM SMEM-resident `btab` (`KIMI_PF_MOE_DOWN_SMEM_BTAB=1`,
//        `KIMI_PF_MOE_DOWN_2XOB=1` default) with 2-CTA/SM `2xOB` fallback.
//      - Opt-in (`KIMI_PF_MOE_SCATTER_MODE=0`): exact FP32 bit-exact deterministic `tile_out` +
//        `scatter_1warp` (`det_bit_diffs == 0`, exact FP32 accumulation).
//      - Opt-in (`KIMI_PF_MOE_SCATTER_MODE=2`): non-deterministic FP32 `red.global.add.f32` ceiling.
#pragma once

#include "../include/kimi_fast.h"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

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

struct MoeV7Scratch {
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
    uint32_t     tile_out_rows = 0u;
    size_t       total_bytes   = 0u;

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

struct MoeDownPassCallbacks {
    void (*on_fc1_done)(void* user, cudaStream_t stream) = nullptr;
    void (*on_pass_done)(void* user, uint32_t pass, uint32_t n_passes,
                         uint32_t ob0, uint32_t ob_cnt, cudaStream_t stream) = nullptr;
    void*    user             = nullptr;
    uint32_t ob_step_override = 0u;  // 0 = auto/env; non-zero divisor of 28 (or 8 for 4-pass 8+8+6+6 when POSTWHT_4PASS=1) pins pass width
};

bool     launch_moe_v7_verify_signs(const uint8_t* moe_blobs, MoeV7SignMeta* d_out_meta,
                                    bool check_in, bool check_out, cudaStream_t stream);
bool     moe_prefill_v7_prewht_fc1_env();
bool     moe_prefill_v7_postwht_4pass_env();
uint32_t moe_prefill_v7_down_ob_step_override();
uint32_t moe_prefill_v7_query_down_ob_step(uint32_t M, int* out_scatter_mode = nullptr,
                                           int postwht_override = -1);

bool launch_moe_prefill_v7(
    const __nv_bfloat16* x_latent,   // [M, 3584] BF16
    const uint32_t* topk_ids,        // [M, 16]
    const float* topk_gates,         // [M, 16]
    const uint8_t* moe_blobs,        // [896 * KIMI_EXPERT_STRIDE_BYTES]
    float* out_accum,                // [M, 3584] FP32 (fully overwritten; 100% bit-exact deterministic!)
    uint32_t M,
    MoeV7Scratch& sc,
    cudaStream_t stream,
    float* ext_tile_out = nullptr,          // optional external FP32 buffer (e.g. dead ws.ms_in_f32!)
    uint32_t ext_tile_out_cap_rows = 0u,    // capacity in 3584-float rows (>= 128)
    const MoeDownPassCallbacks* pass_cb = nullptr,
    int prewht_override = -1,
    int postwht_override = -1,
    const MoeV7SignMeta* cached_sign_meta = nullptr);

}  // namespace kimi_v7
