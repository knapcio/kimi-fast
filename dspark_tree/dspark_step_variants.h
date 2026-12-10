// dspark_step_variants.h — Compile-time variants of the DSpark draft step (the three bit-identical ones default to 1).
//
// `-DKIMI_DSPARK_KV_ONE_CALL=1`: the newly committed context rows ride in the block rows' fused Q/K/V GEMV (rows
// [M_blk, M_blk + num_ctx) of one launch) whenever both fit one 16-row tile, so w_k / w_v stream once per layer.
// The GEMV computes every activation row independently (per-row scales, fixed split-K order), so the drafts are
// bit-identical.
// `-DKIMI_DSPARK_GQA_TILED=1`: the C=1 sliding-window attention stages 32-key K / V tiles in shared memory for all
// query heads of a KV head and scores 32 keys per warp at once with the same per-key arithmetic and the same
// per-query key order: bit-identical. `=2`: the same kernel with the window split into fixed 256-key ranges
// (absolute key positions) that run in parallel CTAs and are combined in a fixed order; this changes the draft
// arithmetic (not the KV cache), so the build is tagged in StartupDigest (sched_ready bit 28, masked from the NVMe
// fingerprint) and ranks with different settings refuse to start together.
// `-DKIMI_DSPARK_EPILOGUE_FUSED=1`: in TP mode the residual add after the o_proj / down_proj all-reduce and the next
// RMSNorm + MXFP8 quantisation run as one kernel (same per-element arithmetic and reduction order): bit-identical.
// The all-reduce itself is unchanged.
// `-DKIMI_DSPARK_FC_W6A8=1`: the TP6-compacted w_fc rows are requantized to draft-only W6 tiles (MXFP6 E2M3, as the
// five layers) when the engine compacts the head, deterministically on every rank; the in-step projection and the
// engine's k-slice tap projection read them. Changes draft arithmetic (not the KV cache): StartupDigest sched_ready
// bit 29, masked from the NVMe fingerprint.
#pragma once

#ifndef KIMI_DSPARK_KV_ONE_CALL
#define KIMI_DSPARK_KV_ONE_CALL 1
#endif
#ifndef KIMI_DSPARK_GQA_TILED
#define KIMI_DSPARK_GQA_TILED 1
#endif
#ifndef KIMI_DSPARK_EPILOGUE_FUSED
#define KIMI_DSPARK_EPILOGUE_FUSED 1
#endif
#ifndef KIMI_DSPARK_FC_W6A8
#define KIMI_DSPARK_FC_W6A8 0
#endif

#if KIMI_DSPARK_KV_ONE_CALL != 0 && KIMI_DSPARK_KV_ONE_CALL != 1
#error "KIMI_DSPARK_KV_ONE_CALL must be 0 or 1"
#endif
#if KIMI_DSPARK_GQA_TILED != 0 && KIMI_DSPARK_GQA_TILED != 1 && KIMI_DSPARK_GQA_TILED != 2
#error "KIMI_DSPARK_GQA_TILED must be 0, 1 or 2"
#endif
#if KIMI_DSPARK_EPILOGUE_FUSED != 0 && KIMI_DSPARK_EPILOGUE_FUSED != 1
#error "KIMI_DSPARK_EPILOGUE_FUSED must be 0 or 1"
#endif
#if KIMI_DSPARK_FC_W6A8 != 0 && KIMI_DSPARK_FC_W6A8 != 1
#error "KIMI_DSPARK_FC_W6A8 must be 0 or 1"
#endif

// Any variant compiled in: the context then also exposes the step-variant test hooks (kimi_dspark_tree.h).
#define KIMI_DSPARK_STEP_VARIANTS \
    (KIMI_DSPARK_KV_ONE_CALL || KIMI_DSPARK_GQA_TILED || KIMI_DSPARK_EPILOGUE_FUSED || KIMI_DSPARK_FC_W6A8)

// Split count and absolute split width of KIMI_DSPARK_GQA_TILED=2 (8 x 256 keys cover the 2,048-key window).
#define KIMI_DSPARK_GQA_SPLITS     8u
#define KIMI_DSPARK_GQA_SPLIT_KEYS 256u
