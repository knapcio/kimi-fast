# Makefile for libkimi_fast.so (Blackwell GB10 sm_121a)
CUDA_HOME ?= /usr/local/cuda
NVCC      ?= $(CUDA_HOME)/bin/nvcc
CUDA_INC  ?= $(CUDA_HOME)/include
CUDA_LIB  ?= $(CUDA_HOME)/lib64
CXX       ?= g++
ARCH      ?= compute_121a
CODE      ?= sm_121a
NVCCFLAGS := -O3 -std=c++17 -gencode arch=$(ARCH),code=$(CODE) -Iinclude -Idspark_tree -Ispec_boost -Ikernels -Ictx -Icomm -Isched -Invme_cache --expt-relaxed-constexpr \
             --ptxas-options=-v -Xcompiler -fPIC -lineinfo
LINKARCH  := -gencode arch=$(ARCH),code=$(CODE)
CXXFLAGS  := -O3 -std=c++17 -Iinclude -Idspark_tree -Ispec_boost -Ikernels -Ictx -Icomm -Isched -Invme_cache -Ipack -I$(CUDA_INC) -fPIC -Wall -Wextra
LDFLAGS   := -L$(CUDA_LIB) -lcuda -libverbs -lpthread -lgomp

# KIMI_VISION (default 1 since v1.6.0, include/kimi_vision_switch.h; needs prefill and links cuBLAS) builds image
# input in. The tower uses the highest-memory rank with a matching vision.kimi beside its pack, ties to lowest rank.
# Image serving requires the selected tower and its workspace to fit. The front's KIMI_VISION cargo feature is also default on (needs
# libpng-dev / libpng-config); build it with --no-default-features, and the engine with -DKIMI_VISION=0, for text only.
# Extra compiler flags for every libkimi_fast object and test binary, e.g. the --turbo weight profile A/B.
# Since v1.5.1 the switches of KIMI_DEFAULT_ON_SWITCHES (kimi_switches.mk) default to 1 in their own headers, so a
# plain `make` builds the measured release configuration (v1.5.2 adds KIMI_L2_PF_WIDE, KIMI_WIDE_DECODE_FAST,
# KIMI_PREFILL_SKIP_PLACEHOLDER_ROWS, KIMI_PREFILL_KDA_L2 and the MLA mirror window 2304..16384; v1.6.0 the
# compact two-tier mirror to 32768 and the kimi_switches.mk list from KIMI_REPL_HEAD_DEMOTE on; v1.7.0
# KIMI_PREFILL_COMM_OPT); each one is turned
# off with -D<NAME>=0, all of them with make 'EXTRA_CXXFLAGS=$(KIMI_ALL_OFF_FLAGS)' (the v1.5.0 configuration).
# Their entries below give the =0 form.
#   make EXTRA_CXXFLAGS=-DKIMI_L2_PF_WIDE=0 (default 1: exact decode lookahead in c_ms and c_up; no StartupDigest bit)
#        KIMI_L2_PF_BYTES sets the window ceiling in bytes (8 MiB default, 128-byte multiples up to 12 MiB).
#        Add -DKIMI_L2_PF_WIDE_CHECK=1 for a cross-rank vote on attention projection parity (startup-only switch_flags bit 15).
#   make EXTRA_CXXFLAGS=-DKIMI_TURBO_PROFILE=1     (0 = W4, 1 = W6, 2 = HYBRID W4 qkvg + W6 rest; default 2)
#   make EXTRA_CXXFLAGS=-DKIMI_W6A8_REG80=1        (bit-exact narrow W6 GEMV in DSpark and turbo, default 0; no
#        StartupDigest bit)
#        Add -DKIMI_W6A8_REG80_CHECK=1 for BF16 comparisons on every rank. Rank 0 and followers with mismatches
#        log local counters on the first step, every 64 steps and at release.
#   make EXTRA_CXXFLAGS=-DKIMI_STATIC_ROW_FUSE=0 (default 1 since v1.5.2: exact 0-ULP barrier-free static row-wise
#        decode fusions, no StartupDigest bit: the MLA input norms q_norm_quant + kv_norm_append + dsa_k_norm_append in
#        one kernel (chain 2, 24x/step) and the AttnRes bank zeroing inside the AttnRes kernel (chain 3, 8x/step);
#        build/test_static_row_fusion_ab)
#        -DKIMI_STATIC_ROW_FUSE_FB=1 (default 0; needs KIMI_STATIC_ROW_FUSE=1): chain 1, KDA fa act_quant + the
#        2048x128 fb GEMV as one kernel (69x/step); slower from 8 rows up (+40 % at 16 rows), so it stays off
#   make EXTRA_CXXFLAGS=-DKIMI_GRAPH_CACHE_LEGACY=1 (decode graph cache: 1 = old shared 3/4-entry LRU; default 0)
#   make EXTRA_CXXFLAGS=-DKIMI_UU_OVERLAP_PROBE=1   (measurement: rank-0 "[i1ovl]" union-overlap log; default 0)
#   make EXTRA_CXXFLAGS=-DKIMI_LONGCTX_CTRL_SLIM=0 (default 1. C=1 sharded DSA sends scores and slots. KV uses up
#        to two ordinary AUX rounds and one tail launch. The startup readiness vote selects the common wire format.)
#   Add -DKIMI_LONGCTX_CTRL_SLIM_CHECK=1 on every rank to replay the original DSA and KV gathers and report
#        [longctx-check] cumulative mismatches after the first pass, every 64 passes and on sequence release
#        when all ranks can reserve the reference rows within the RAM ceiling.
#   make EXTRA_CXXFLAGS=-DKIMI_MLA_LOCAL_MIRROR=0   (default 1; C=1 sharded MLA)
#        -DKIMI_MLA_MIRROR_COMPACT=0 (default follows LOCAL_MIRROR; compact shares Tier 0 with the row cache)
#        -DKIMI_MLA_MIRROR_CAPACITY_TOKENS=32768 (compact default; otherwise 16384; multiples of 256 up to 131072)
#        -DKIMI_MLA_MIRROR_FIRST_TOKENS=2304 (default; 2049 or multiples of 256 from 2304 through capacity;
#             8192 is the v1.5.1 window)
#        Both inclusive bounds enter startup agreement. The mirror preserves cached state and attention arithmetic.
#        Add -DKIMI_MLA_LOCAL_MIRROR_CHECK=1 to check descriptors, selections and accepted rows against canonical owners.
#   make EXTRA_CXXFLAGS=-DKIMI_MLA_RANK_PARTIAL_LSE=1 (TP6 sharded C=1, 1..16-row long-context decode: each rank attends
#        over the selected keys it owns for every query head (BF16 queries exchanged) and the FP32 partials are merged by
#        log-sum-exp (6,159,360 B/rank/row over 24 layers); wide copies keep the batched KV gather. Other softmax
#        reduction order: StartupDigest switch_flags bit 5 and a distinct NVMe fingerprint; default 0. Where it runs it
#        replaces the remote-KV gather, so on the full TP mesh the remote-KV row cache (except its check build) and the
#        KIMI_MLA_LOCAL_MIRROR mirror are not reserved, and KIMI_LONGCTX_CTRL_SLIM only slims the DSA records there)
#   make EXTRA_CXXFLAGS=-DKIMI_REMOTE_KV_CACHE=0    (C=1 sharded pass without the remote-KV cache. Default 1: each rank
#        keeps the KV rows gathered by earlier steps in a 6,144-row pool per MLA layer (+174 MB) and gathers only the
#        missing rows; bit-identical outputs, other collective payloads, so StartupDigest config_flags bit 1;
#        src/remote_kv_cache.h)
#   make EXTRA_CXXFLAGS="-DKIMI_REMOTE_KV_CACHE=1 -DKIMI_REMOTE_KV_CACHE_CHECK=1" (debug: also gathers the full union into
#        separate scratch and compares every union row and attention input entry on the device, "[rkv-check]" lines on
#        stderr, a step fails if its counters cannot be read; slow; config_flags bit 2. CHECK=2 adds a positive control
#        that flips one bit of an attention input row every 64 layer plans, which must be reported; bit 3)
#   make EXTRA_CXXFLAGS=-DKIMI_TREE_D2_SIBLING=1 (one-pass C=1 depth-2 runner-up outside EDV and wide-copy serving, default 0. Thresholds
#        KIMI_TREE_D2_SIBLING_MIN_P1 / KIMI_TREE_D2_SIBLING_P2_LO / KIMI_TREE_D2_SIBLING_P2_HI default to .70/.25/.65;
#        decision-policy bit 13; ranks also exchange the thresholds at startup)
#   make EXTRA_CXXFLAGS=-DKIMI_HORIZON_CONF_FLOOR=1 (dynamic C=1 verify can trim to one row for root p1 < 0.30, default 0)
#   make EXTRA_CXXFLAGS="-DKIMI_HORIZON_STEP_MS=84.6 -DKIMI_HORIZON_ROW_MS=5.39" (C=1 horizon cost model, also
#        KIMI_HORIZON_TURBO_STEP_MS / _ROW_MS; STEP_MS = step at 6 rows; spec_boost/spec_horizon.hpp)
#   make EXTRA_CXXFLAGS=-DKIMI_C1_SHORT_UNFUSED=0  (C1 FP32 decode up to 12 rows and 2048 tokens: standalone fold, AR, norm; default 1)
#   Add -DKIMI_C1_SHORT_UNFUSED_CHECK=1 for a second fused AR and cumulative byte comparison (StartupDigest switch_flags
#        bit 0; refused together with KIMI_MOE_DOWN_PIPELINED, whose check is KIMI_MOE_DOWN_PIPELINED_CHECK).
#   make EXTRA_CXXFLAGS=-DKIMI_C1_FUSION_LEGACY=0   (C1 sharded pass: 0 = fused c_attn residual / routed c_ms; default 1 = unfused)
#   make EXTRA_CXXFLAGS=-DKIMI_C1_RESIDUAL_FUSED=0 (C1 sharded pass: fuse c_attn and dense residuals only,
#        overriding KIMI_C1_FUSION_LEGACY; default 1. Add -DKIMI_C1_RESIDUAL_FUSED_CHECK=1 to report local
#        mismatch counts on rank 0 and affected ranks after the first pass, every 64 passes and on release.)
#   make EXTRA_CXXFLAGS=-DKIMI_DSPARK_SHORTLIST_MERGE=0 (merge sorted rank lists after the DSpark allgather, default 1)
#        Add -DKIMI_DSPARK_SHORTLIST_MERGE_CHECK=1 to check all ranks on step 1, every 64 steps and at release. Rank 0 reports counts; a mismatch faults the mesh.
#   make EXTRA_CXXFLAGS=-DKIMI_TREE_DEEP_CHAIN=1    (greedy C=1 depth priors and main-chain continuation, default off;
#        KIMI_TREE_DEEP_CHAIN_MAX_DEPTH / _MAX_ROWS / _CONT_Q default 12 / 16 / 0.80, _B3.._B6 in kimi_dspark_tree.h; static verifies cap at 12 and wide-copy-eligible sequences retain ordinary routing;
#        decision-policy bit 14; ranks also exchange the limits and priors at startup)
#   make EXTRA_CXXFLAGS=-DKIMI_SPEC_PASSES=2        (C=1 draft passes, default 1; pass-2 root band: dspark_passes.h)
#   make EXTRA_CXXFLAGS="-DKIMI_DSPARK_KV_ONE_CALL=0 -DKIMI_DSPARK_GQA_TILED=0 -DKIMI_DSPARK_EPILOGUE_FUSED=0"
#                                                  (DSpark step variants, each default 1, bit-identical drafts;
#                                                  -DKIMI_DSPARK_GQA_TILED=2 split-window attention and
#                                                  -DKIMI_DSPARK_FC_W6A8=1 W6 w_fc change the draft arithmetic and
#                                                  StartupDigest sched_ready bits 28 / 29: dspark_step_variants.h)
#   make EXTRA_CXXFLAGS=-DKIMI_SPEC_STEP_LOG=20000  (rank-0 trace of the first N decode steps: P2STEP/P2TREE for C=1,
#        P2BSTEP/P2BTREE for batched steps; default 0)
#   make EXTRA_CXXFLAGS="-DKIMI_SPEC_STEP_LOG=20000 -DKIMI_BATCH_OVERDRAFT_LOG=1" (measurement only: also drafts every
#        drafted batched stream to its row cap after the verified trees are final and logs it as P2BOD; same verify
#        batch, one more draft call per step; default 0)
#   make EXTRA_CXXFLAGS=-DKIMI_BATCH_DRAFT_TRIM=1   (trim weak fused tree tails before batch verification; default 0)
#   make EXTRA_CXXFLAGS=-DKIMI_BATCH_SAM_DRAFT=0    (per-sequence SAM copy drafting in batched steps: 0 = DSpark rows
#        only and one C=1 session rebuilt at every switch; default 1; spec_boost/seq_sam.hpp)
#   make EXTRA_CXXFLAGS=-DKIMI_SHORT_SUFFIX_DECODE_PASS=1 (C=1 sharded suffixes of 1..16 tokens use decode
#        arithmetic, split at page boundaries; StartupDigest switch_flags bit 11 (a distinct NVMe fingerprint that also
#        hashes the effective MoE WHT masks) and decision-policy bit 15; default 0; build/test_kda_ares_parity --short-suffix, build/test_v8_batch --short-suffix-mesh)
#   make EXTRA_CXXFLAGS=-DKIMI_PREFILL_ALPHA_ON_WEIGHTS=1 (--turbo only, other arithmetic: the pre-WHT MoE FC1 scales
#        each FP32 K-block partial by alpha instead of the FP16 token fragments; StartupDigest use_prefill_v7 bit 2,
#        inside the NVMe fingerprint; default 0; not with KIMI_PREFILL_TILE_REUSE or KIMI_TURBO_PREFILL_FP8 (#error);
#        test_prefill_v7 test 23)
#   make EXTRA_CXXFLAGS=-DKIMI_PREFILL_NEAR_TAIL_CKPT=1 (checkpoint the penultimate full 256-token page from two
#        full pages onward; default 0 starts at 32K. Eligible sharded C=1 passes take the checkpoint inside the pass;
#        StartupDigest switch_flags bit 14, in the NVMe fingerprint; decision-policy bit 30)
#   make EXTRA_CXXFLAGS=-DKIMI_PREFILL_ONE_PASS=0   (one C=1 prefill pass per follow-up turn, KDA checkpoints taken
#        inside the pass: 0 = the chunk plan for every pass; default 1; sched/prefill_plan.h)
#   make EXTRA_CXXFLAGS=-DKIMI_PREFILL_ONE_PASS_FORCE_REDO=1 (test only: every N-th merged
#        pass is redone with the chunk plan; outputs must equal the chunk-plan build; default 0 = compiled out)
#   make EXTRA_CXXFLAGS=-DKIMI_WIDE_COPY_ADAPTIVE=0 (default 1 since v1.6.0, include/kimi_wide_copy_switch.h; price
#        24/32/40/48/64-row copy bets per sequence against the current narrow horizon, host-side and lossless.
#        -DKIMI_WIDE_COPY_FIXED_CAP=32 or =64 selects the largest fitting level up to that cap after the match floor.
#        Turbo, legacy wide kernels and rank-partial MLA meshes keep their existing bets. Agreed through the
#        decision-policy revision (+104 / +108 / +112) and StartupDigest sam_bypass bits 1..2, outside the NVMe key.)
#   make EXTRA_CXXFLAGS=-DKIMI_WIDE_COPY_GATE=0     (wide 17..64-row copy verify: 0 = bet on every proposal; default 1 =
#        only once the tail follows the source for 16 tokens; spec_boost/copy_index.hpp; decision-policy base 8 vs 9)
#   make EXTRA_CXXFLAGS=-DKIMI_MLA_SMEM_PITCH17=0   (absorbed MLA attention kernels stage the key latent at a padded
#        20-float shared row pitch, free of bank conflicts for their 16-byte reads: the five ctx/tree_mla_paged.cu
#        kernels plus the static decode and causal prefill kernels of src/kernels_kda_mla.cu; default 1; 0 = 16-float
#        pitch; bit-identical outputs, no config_flags bit; include/kimi_mla_smem.cuh)
#   make EXTRA_CXXFLAGS=-DKIMI_DSA_KEY_REGS=0       (strided DSA scorer keeps each thread's key fragment in registers,
#        no shared key tile and no per-tile barriers; default 1; bit-identical scores, no config_flags bit;
#        ctx/dsa_indexer.cu)
#   make EXTRA_CXXFLAGS=-DKIMI_MLA_KEY_TILES=0      (the same seven MLA attention kernels stage 16 keys per barrier pair
#        with double-buffered 16-byte cp.async copies and skip the softmax rescale while the running maximum is
#        unchanged; default 1; 0 = one key per barrier pair; bit-identical outputs, no config_flags bit;
#        include/kimi_mla_key_tiles.cuh)
#   make EXTRA_CXXFLAGS=-DKIMI_DSA_SCORE_TREE=0     (strided DSA scorer scores 64 keys per step: FP32 Q in shared memory and
#        a half-warp reduce-scatter that adds every node of the 16-lane butterfly tree once instead of 16 times;
#        default 1; bit-identical scores, no config_flags bit; supersedes KIMI_DSA_KEY_REGS in that kernel;
#        ctx/dsa_indexer.cu)
#   A/B of each switch against the default build: make -C ctx test_ctx_v6_smem_ab &&
#        ./ctx/test_ctx_v6_smem_ab 15 [all|pitch|tiles|tiles-stride|dsa|tree]
#   make EXTRA_CXXFLAGS=-DKIMI_UNION_BITMAP=0       (committed-key union of the long-context MLA layers: bitmap over the
#        KV pool's key space + popcount-prefix compaction, 3 launches, instead of sort / merge / one-CTA dedup; byte-identical
#        union, remap and owner partition, so no startup-agreement bit; +2.2 MB per rank; default 1; src/uu_bitmap.h,
#        src/uu_union.cuh, build/test_uu_union)
#   make EXTRA_CXXFLAGS=-DKIMI_UNION_BITMAP_CHECK=1 (debug: every union is also built the
#        default way and compared on the device, "[ubm-check]" lines on stderr; a step fails if its counters cannot be read)
#   make EXTRA_CXXFLAGS=-DKIMI_KDA_LINEAR_FAST=0    (Tree-DFS KDA: a linear-chain verify tree gets its op list from one
#        warp vote instead of the one-thread scheduler; same op list, same bits, no startup-agreement bit; default 1;
#        include/kimi_kda_tree_dfs.cuh, also passed to sched; build/test_kda_ares_parity)
#   make EXTRA_CXXFLAGS=-DKIMI_KDA_LINEAR_FAST_CHECK=1 (debug: chains also run the
#        scheduler and compare the op lists on the device, "[kda-linear-check]" lines on stderr)
#   make EXTRA_CXXFLAGS=-DKIMI_KDA_DECODE_OPT=0     (exact 0-ULP decode KDA: 256-thread Split-Chain 48-CTA Tree-DFS
#        with 48/48/32 aligned slices, float4 LDS.128, double-buffered barriers, 2x parallel Phase 1 + o_norm, and
#        double-buffered full-unroll commit-log/split-V; byte-identical, no StartupDigest bit; default 1;
#        include/kimi_kda_tree_dfs_opt.cuh, build/test_kda_decode_ab)
#   make EXTRA_CXXFLAGS=-DKIMI_MOE_FC1_DBUF=1       (decode MoE 2-chunk FC1 with double-buffered B tables: 57 instead of
#        84 barriers per task, +4 KB shared memory per CTA, bit-identical outputs; default 0)
#   make EXTRA_CXXFLAGS=-DKIMI_WIDE_DECODE_FAST=0   (default 1 since v1.5.2: lossless 17..64-row wide decode: fused
#        Dispatch+Pre-WHT + factored Pre/Post-WHT MoE matching narrow <=16-row bits, single-pass ks=4 Z2B multi-tile for
#        small-N segments, and decode forms for wide batched steps; StartupDigest use_prefill_v7 bit 4, kept by the NVMe
#        fingerprint, so the default build keys NVMe entries of its own; build/test_wide_decode_ab)
#   make EXTRA_CXXFLAGS=-DKIMI_WIDE_DECODE_ROWEXACT=1 (default 0; measurement A/B: the sharded decode passes put a merged
#        DSA row whose candidates all fit 2048 keys in position order, the order of steps without DSA, so a row
#        within ~64 tokens below 2048 gets the same bits in wide and narrow steps; other arithmetic only there:
#        StartupDigest use_prefill_v7 bit 29, kept by the NVMe fingerprint; src/dsa_allfit_order.cuh,
#        build/test_wide_rowexact)
#   make EXTRA_CXXFLAGS=-DKIMI_MOE_DOWN_Q1417=1     (decode MoE Down adds each pick into per-row Q14.17 accumulators, the
#        prefill Down scatter's fixed point, instead of FP32 partials per top-k slot; the top-16 reduce and the routed
#        c_ms read one value per column. Other arithmetic: StartupDigest config_flags bit 7 and the NVMe fingerprint;
#        comm is rebuilt with it; default 0)
#   make EXTRA_CXXFLAGS=-DKIMI_PREFILL_GROUP_PARALLEL=1 (routed MoE prefill: group the chunk's pairs by expert with three
#        multi-CTA kernels instead of one CTA; byte-identical layer outputs (only the row order inside an expert's
#        list differs, which no consumer reads), so no StartupDigest bit; default 0; prefill/moe_prefill_v7.cuh.
#        Add -DKIMI_PREFILL_GROUP_PARALLEL_CHECK=1 for the debug build that also runs the single-CTA kernel on every
#        launch and checks both forms on the device, order-free: "[group-check]" lines on stderr)
#   make EXTRA_CXXFLAGS="-DKIMI_PREFILL_TILE_REUSE=1 -DKIMI_PREFILL_DOWN_TRANSPOSED=0" (prefill MoE: FC1 scales the
#        x_wht tile once per kb in SMEM / Down issues Q14.17 updates as 128 B token-row segments; byte-identical
#        outputs, so no StartupDigest bit; default 0 / 1; prefill/Makefile, test_prefill_v7 tests 12-14)
#   make EXTRA_CXXFLAGS=-DKIMI_PREFILL_KDA_SMEM_OPT=0 (exact 0-ULP prefill KDA intra-chunk kernel with 49,152 B SMEM
#        instead of 93,440 B so 2 CTAs/SM fit instead of 1; stages G in CTA-private w_dst and removes bk_reg[32];
#        byte-identical outputs, no StartupDigest bit; default 1; prefill/kda_wy_intra_exact_opt.cuh,
#        prefill/build/test_kda_prefill_exact_ab)
#   make EXTRA_CXXFLAGS=-DKIMI_TURBO_CMS_WIDE=0     (--turbo BF16-wire routed c_ms: one call of up to 100 rows on the
#        FP32 routed c_ms grid instead of 16-row calls on min(rows, 4) CTAs; same output bits; default 1;
#        comm/kimi_comm_v5.h; StartupDigest config_flags bit 5)
#   make EXTRA_CXXFLAGS=-DKIMI_TURBO_EDV_SPECIAL_GUARD=0  (--turbo EDV and decode dynamic K pin the full top-16 for
#        special-token rows and their direct children. Default 1. With guarded drafts the full rows (including
#        the root) are outside the EDV budget and cast no dynamic K votes. Without them the root counts as before.)
#   make EXTRA_CXXFLAGS=-DKIMI_TURBO_CONTROL_VETO=1  (--turbo only, default 0. Defer a control winner from a draft
#        row to a root-only step, retaining turbo weights and wire precision. Either control policy uses the tokenizer
#        init ABI. Policy bit 31 gates the extended ID bitmap with its policy word after the digest. The NVMe key
#        includes switch_flags bit 26, the sorted ID hash and both policy bits. GPU tests: build/test_decode_dynk
#        and build/test_v8_batch --edv-special-guard or --control-veto (needs KIMI_FAST_MODEL and KIMI_FAST_DSPARK))
#   make EXTRA_CXXFLAGS=-DKIMI_TURBO_BATCH_EDV=0    (--turbo Foveated-EDV in batched steps: every drafted stream's rows
#        get the C=1 filter on their own, root rows exact; lossy draft rows; default 1; kernels_moe_trellis.cu;
#        StartupDigest config_flags bit 6)
#   make EXTRA_CXXFLAGS=-DKIMI_TURBO_PREFILL_FP8=0  (--turbo only, lossy: prefill routed-MoE FC1 on E4M3 tensor cores,
#        MXFP8 activations x E4M3 weights; default 1; 0 = not compiled; default mode is exact either way; StartupDigest
#        config_flags bits 8..10, use_prefill_v7 bits 22..23 in the NVMe fingerprint)
#   make EXTRA_CXXFLAGS=-DKIMI_TURBO_MLA_TC=0       (--turbo only, lossy: absorbed MLA Q*K^T and P*V on BF16 tensor
#        cores (mma_m16n8k16_bf16) over double-buffered 16-key SMEM tiles across all 7 MLA kernels in
#        ctx/tree_mla_paged.cu and src/kernels_kda_mla.cu; default 1; 0 = not compiled; StartupDigest config_flags
#        bit 11, sched_ready bit 1 in the NVMe fingerprint; include/kimi_turbo_tc.h, include/kimi_mla_tc.cuh,
#        ctx/test_ctx_v6_mla_tc_ab)
#   make EXTRA_CXXFLAGS=-DKIMI_TURBO_DSA_TC=0       (--turbo only, lossy: strided DSA scoring on BF16 tensor cores
#        (mma_m16n8k16_bf16), 64 keys/step double-buffered per 256-key page; default 1; 0 = not compiled; StartupDigest
#        config_flags bit 12, sched_ready bit 16 in the NVMe fingerprint; include/kimi_turbo_tc.h, ctx/dsa_indexer.cu,
#        ctx/test_ctx_v6_dsa_tc_ab)
#   make EXTRA_CXXFLAGS=-DKIMI_TURBO_KDA_FP16=0     (--turbo only, lossy: single-pass FP16 MMA in KDA WY prefill
#        (intra-chunk, 48-CTA inter-chunk with FP32 register state, and final Y) instead of 3-pass split-FP16;
#        default 1; 0 = not compiled; StartupDigest config_flags bit 13, use_prefill_v7 bit 24 in the NVMe fingerprint;
#        prefill/kda_wy_v7.cu, prefill/kda_wy_fp16.cuh, prefill/build/test_kda_fp16_ab)
#   make EXTRA_CXXFLAGS=-DKIMI_TURBO_FC1_BTAB=1     (--turbo only, lossy: decode MoE FC1 pre-packs WHT128 FP16 B-table
#        once per layer and scales each kb tile's FP32 accumulator by m_gate / m_up, with cp.async weight overlap;
#        default 0 = not compiled; StartupDigest config_flags bit 14, sched_ready bit 31 in the NVMe fingerprint;
#        src/moe_fc1_btab.cuh, src/kernels_moe_trellis.cu, build/test_fc1_btab_ab)
#   make EXTRA_CXXFLAGS=-DKIMI_TURBO_PREFILL_DYNK=1 (--turbo only, lossy: prefill MoE on layers 9..84 before the final
#        256 prompt positions keeps 4 or 8 experts carrying >= 7/8 of the gate mass, else 16, renormalized; prefix cache
#        and NVMe share only blocks before that tail; default 0 = not compiled; StartupDigest config_flags bit 15 (with
#        --turbo), use_prefill_v7 bit 3 of the NVMe fingerprint copy; include/kimi_prefill_dynk.h,
#        test_prefill_v7 test 16)
#   make EXTRA_CXXFLAGS=-DKIMI_PREFILL_DSA_THRESH=0 (disable tuned prefill DSA dispatch; default 1; test_prefill_v7 26;
#        StartupDigest switch_flags bit 27 and a threshold record, geometry agreement bit 28).
#        KIMI_PREFILL_DSA_TWO_STAGE_MIN_TOKENS=8192, KIMI_PREFILL_DSA_PRUNE_MIN_KEYS=32768 and
#        KIMI_PREFILL_DSA_SLAB_PRUNE_MIN=32768 are strict cutoffs (off: 16384/8192/8192). The local cutoff
#        uses the smallest live shard. The stage cutoff applies to eligible full-prefix sharded passes.
#        Add -DKIMI_PREFILL_DSA_THRESH_CHECK=1 to compare committed KV, ordered keys, and attention output against the original selector.
#   make EXTRA_CXXFLAGS=-DKIMI_PREFILL_COMM_OPT=0 (default 1 since v1.7.0, comm/prefill_comm_opt.h; bit-exact
#        prefill wire: no replicated or current-chunk pages in the prefix KV gather, 8-byte winning router records with
#        the H0 send overlapped, slot-aligned ping-pong split, split-half MoE Down reduce-scatter; the DSA 16 x 128
#        wire trim runs only where the global seed path would with DSA pruning off. StartupDigest switch_flags bit 31,
#        opt_flags bit 30 for the split reduce-scatter, outside the NVMe key; build/host/test_prefill_comm_opt and
#        comm/build/test_prefill_comm_opt.)
#   make EXTRA_CXXFLAGS=-DKIMI_TURBO_DECODE_DYNK=0 (default 1, acts only with --turbo)
#        Per-sequence adaptive retained mass on draft rows in layers 9..84 (row 0 stays exact): levels 0..5 keep
#        85/80/75/70/65/60 % of the post-EDV gate mass, start at 75 %, follow an EMA of accepted draft tokens, deeper
#        rows one level harder. -DKIMI_TURBO_DECODE_DYNK_FIXED_LEVEL=2 (or the legacy -DKIMI_TURBO_DECODE_DYNK_PCT=75)
#        fixes 75 % at every depth for A/B. Startup switch_flags bit 16 marks compilation; under --turbo the NVMe key
#        includes policy 3 in bits 17..18 and the mode (101 adaptive, 102..107 fixed level) in bits 19..25, and the
#        ranks exchange the tuning record. Rank 0 reports the level histogram.
#        Add -DKIMI_TURBO_DECODE_DYNK_STATS=1 for C=1 kept-pick and union reports at release/shutdown (default 0).
#   make EXTRA_CXXFLAGS=-DKIMI_DSA_GLOBAL_THRESHOLD=0 (two-stage sharded DSA prefill: certified seed floor and compact
#        top-k exchange; byte-identical selection, default 1; mixed builds use their common startup capabilities;
#        prefill/dsa_threshold.h, test_prefill_v7 24. Add -DKIMI_DSA_GLOBAL_THRESHOLD_CHECK=1 for rank-0 totals of
#        merged-position mismatches across all ranks every 64 checked prefill steps and on sequence release)
#   make EXTRA_CXXFLAGS=-DKIMI_MOE_DOWN_PIPELINED=1 (decode routed Down in two pieces whose c_ms starts while the second
#        piece computes, and sharded MLA q_a / kv_a with a BF16 all-gather; byte-identical, default 0; with
#        KIMI_MOE_DOWN_Q1417 the pieces add into the Q14.17 accumulators and fold them; with KIMI_C1_SHORT_UNFUSED the
#        short single-sequence path uses the pipeline's unfused form; src/decode_pipeline.h, test_wide_single_read
#        --pipeline. Add -DKIMI_MOE_DOWN_PIPELINED_CHECK=1 to compare Down partials, routed outputs and MLA BF16 words)
#   make EXTRA_CXXFLAGS=-DKIMI_PREFILL_DOWN_LOCAL_AGG=1 (prefill MoE Down: OB-partitioned private per-CTA Q14.17
#        shard accumulators with a 512 B SMEM touched-token bitmap and coalesced shard-reduce + fused WHT — zero
#        global red.add atomics; byte-identical outputs, so no StartupDigest bit; default 0; prefill/moe_prefill_v7.cu,
#        prefill/build/test_down_local_agg_ab, test_prefill_v7 test 25)
#   make EXTRA_CXXFLAGS=-DKIMI_IRLS_SHORT_PRIOR=0   (acceptance estimator: a sequence whose prompt has at most
#        DSPARK_WARM_SHORT_PROMPT_TOKENS (default 16,384) tokens starts from the short-prompt prior
#        DSPARK_WARM_MARGIN_SHORT_* (fitted to the k1p5-tuned drafter); default 1; dspark_tree/kimi_dspark_tree.h)
#   make EXTRA_CXXFLAGS=-DKIMI_IRLS_FIRST_REFIT=0   (acceptance estimator: first refit after this many observed steps,
#        then every 100; default 24; 0 = first refit after 100; both switches are part of the startup agreement)
#   make EXTRA_CXXFLAGS=-DKIMI_BATCH_SAM_SKELETON_FLOOR=1  (batched copy drafting takes skeleton matches only over the
#        16-token window; default 0 = every window; spec_boost/seq_sam.hpp; decision-policy bit 8,
#        sched/sched_policy_version.h)
#   make EXTRA_CXXFLAGS=-DKIMI_DSPARK_CTX_WITH_TIP=1 (keep four RAM radix tips' C=1 DSpark KV windows and restore one on
#        a prefix hit; default 0; include/kimi_dspark_tip.h, dspark_tree/tip_window.hpp; decision-policy bit 11)
#   make EXTRA_CXXFLAGS=-DKIMI_LONE_DECODER_FAST_PATH=1 (use C=1 for a lone decoder with resident peers,
#        including decode bursts between prefill slices; default 0; turbo, wide copies, and possible page
#        checkpoints keep their batch route. Uses batched MLA softmax bounds and a separate NVMe cache key: StartupDigest
#        switch_flags bit 13; decision-policy bit 12)
# The package variables below name the switch sets the v1.5.1 packages were measured with. The switches of
# STACK151_SIEVED_FLAGS, P151_EXACT2_FLAGS and STACK151_TURBO_FLAGS, five of P151_LONGCTX_FLAGS (not
# KIMI_MOE_DOWN_PIPELINED), KIMI_TURBO_MLA_TC / _DSA_TC / _KDA_FP16 and the estimator settings of P151_HEUR_FLAGS
# (KIMI_IRLS_SHORT_PRIOR, KIMI_IRLS_FIRST_REFIT=24) are the default build now, so passing them changes nothing.
# Stack s151 (single quotes: make, not the shell, expands the variables):
#   make 'EXTRA_CXXFLAGS=$(STACK151_LOSSLESS_FLAGS)' build/libkimi_fast.so
#   make 'EXTRA_CXXFLAGS=$(STACK151_SIEVED_FLAGS)' build/libkimi_fast.so
#   make 'EXTRA_CXXFLAGS=$(STACK151_SIEVED_FLAGS) -DKIMI_MOE_DOWN_Q1417=1' build/libkimi_fast.so
#   make 'EXTRA_CXXFLAGS=$(STACK151_SIEVED_FLAGS) $(STACK151_TURBO_FLAGS)' build/libkimi_fast.so  (A/B under --turbo)
# STACK151_LOSSLESS_FLAGS: the byte-identical switches of the stack (the LOSSLESS-ON A/B arm). KIMI_MOE_DOWN_Q1417,
# KIMI_DSPARK_GQA_TILED=2 and KIMI_DSPARK_FC_W6A8 change arithmetic and are not in it; KIMI_PREFILL_TILE_REUSE is
# byte-identical but was not faster in the single-GPU sieve, so it is left out (the code stays).
# STACK151_SIEVED_FLAGS: the switches that passed the single-GPU sieve (bit-identical and faster). Not in it yet:
# KIMI_MOE_FC1_DBUF (not judged) and KIMI_PREFILL_GROUP_PARALLEL (GPU test pending).
STACK151_LOSSLESS_FLAGS := -DKIMI_MLA_SMEM_PITCH17=1 -DKIMI_MLA_KEY_TILES=1 -DKIMI_DSA_KEY_REGS=1 -DKIMI_DSA_SCORE_TREE=1 \
                           -DKIMI_UNION_BITMAP=1 -DKIMI_KDA_LINEAR_FAST=1 -DKIMI_DSPARK_KV_ONE_CALL=1 \
                           -DKIMI_DSPARK_GQA_TILED=1 -DKIMI_DSPARK_EPILOGUE_FUSED=1 -DKIMI_MOE_FC1_DBUF=1 \
                           -DKIMI_PREFILL_GROUP_PARALLEL=1 -DKIMI_PREFILL_DOWN_TRANSPOSED=1
STACK151_SIEVED_FLAGS   := -DKIMI_MLA_SMEM_PITCH17=1 -DKIMI_MLA_KEY_TILES=1 -DKIMI_DSA_KEY_REGS=1 -DKIMI_DSA_SCORE_TREE=1 \
                           -DKIMI_UNION_BITMAP=1 -DKIMI_KDA_LINEAR_FAST=1 -DKIMI_DSPARK_KV_ONE_CALL=1 \
                           -DKIMI_DSPARK_GQA_TILED=1 -DKIMI_DSPARK_EPILOGUE_FUSED=1 -DKIMI_PREFILL_DOWN_TRANSPOSED=1
# STACK151_TURBO_FLAGS: the --turbo switches of the stack (active only with --turbo; lossy or startup-agreement bits).
STACK151_TURBO_FLAGS    := -DKIMI_TURBO_CMS_WIDE=1 -DKIMI_TURBO_BATCH_EDV=1 -DKIMI_TURBO_PREFILL_FP8=1
# P151_TURBO_FLAGS: every --turbo switch (the stack's and package p151-turbo's). Without --turbo the engine takes the
# default launches of a build without them; KIMI_TURBO_PREFILL_DYNK composes with KIMI_TURBO_PREFILL_FP8 (fewer pairs,
# FP8 FC1 on the rest) and KIMI_TURBO_FC1_BTAB with KIMI_TURBO_BATCH_EDV / KIMI_MOE_FC1_DBUF / KIMI_MOE_DOWN_Q1417.
#   make 'EXTRA_CXXFLAGS=$(STACK151_SIEVED_FLAGS) $(P151_TURBO_FLAGS)' build/libkimi_fast.so
P151_TURBO_FLAGS        := $(STACK151_TURBO_FLAGS) -DKIMI_TURBO_MLA_TC=1 -DKIMI_TURBO_DSA_TC=1 -DKIMI_TURBO_KDA_FP16=1 \
                           -DKIMI_TURBO_PREFILL_DYNK=1
# KIMI_TURBO_FC1_BTAB is out of the list: on one GB10 its test failed 4 cases and the kernel ran about 65 % slower
# than the exact FC1 (523 -> 879 us at M=16), so it is not built into the package.
# P151_EXACT2_FLAGS: package p151-exact2, the bit-exact kernel switches (A/B on top of the sieved flags):
#   make 'EXTRA_CXXFLAGS=$(STACK151_SIEVED_FLAGS) $(P151_EXACT2_FLAGS)' build/libkimi_fast.so
# KIMI_WIDE_DECODE_FAST sets StartupDigest use_prefill_v7 bit 4 (other arithmetic for 17..64-row steps, kept by the
# NVMe fingerprint); the other three need no bit (same bits, same collectives).
P151_EXACT2_FLAGS       := -DKIMI_KDA_DECODE_OPT=1 -DKIMI_WIDE_DECODE_FAST=1 -DKIMI_PREFILL_KDA_SMEM_OPT=1 \
                           -DKIMI_C1_RESIDUAL_FUSED=1
# Package p151-longctx (long-context and decode-path kernels and collectives), on top of the s151 stack:
#   make 'EXTRA_CXXFLAGS=$(P151_LONGCTX_FLAGS)' build/libkimi_fast.so
#   make 'EXTRA_CXXFLAGS=$(P151_LONGCTX_FLAGS) $(P151_LONGCTX_ARITH_FLAGS)' build/libkimi_fast.so
# P151_LONGCTX_FLAGS: the package's byte-identical switches (KIMI_C1_SHORT_UNFUSED, KIMI_DSPARK_SHORTLIST_MERGE,
# KIMI_DSA_GLOBAL_THRESHOLD, KIMI_LONGCTX_CTRL_SLIM, KIMI_MLA_LOCAL_MIRROR, KIMI_MOE_DOWN_PIPELINED).
# P151_LONGCTX_ARITH_FLAGS: its arithmetic-changing switch, KIMI_MLA_RANK_PARTIAL_LSE (StartupDigest switch_flags bit 5);
# with it, on the six-rank mesh the C=1 sharded MLA layers attend by per-rank partials, so the local mirror and the
# remote-KV row cache are not reserved and the control-plane slimming applies to the DSA records only.
P151_LONGCTX_FLAGS       := -DKIMI_C1_SHORT_UNFUSED=1 -DKIMI_DSPARK_SHORTLIST_MERGE=1 -DKIMI_DSA_GLOBAL_THRESHOLD=1 \
                            -DKIMI_LONGCTX_CTRL_SLIM=1 -DKIMI_MLA_LOCAL_MIRROR=1 -DKIMI_MOE_DOWN_PIPELINED=1
P151_LONGCTX_ARITH_FLAGS := -DKIMI_MLA_RANK_PARTIAL_LSE=1
#   make EXTRA_CXXFLAGS=-DKIMI_PREFILL_DOWN_OWNER_ROWS=1 (TP6 prefill, default 0: keep five repacked peer
#     Down shards per MoE layer, 1.93 GiB/rank at 92 layers, and gather owner latents + final routing).
#     Add -DKIMI_PREFILL_DOWN_OWNER_ROWS_CHECK=1 for the full column-sharded reference and rank-0 mismatch log.
#   make EXTRA_CXXFLAGS=-DKIMI_PREFILL_SKIP_PLACEHOLDER_ROWS=0 (replicated prefill router sends only owner candidates,
#        bit-exact, default 1 since v1.5.2, StartupDigest switch_flags bit 9). Add -DKIMI_PREFILL_SKIP_PLACEHOLDER_ROWS_CHECK=1
#        for dense replay and mismatch counts (switch_flags bit 10). Both modes preserve the NVMe fingerprint.
#   make EXTRA_CXXFLAGS=-DKIMI_PREFILL_DOWN_TWO_PASS=1 (two 14-block post-WHT Down slices for ReduceScatter at
#        512..1170 rows; default 0. Bit-exact; ranks agree on the ReduceScatter wire layout (StartupDigest switch_flags
#        bit 7, the check build also bit 8), outside the NVMe fingerprint; test_prefill_v7 test 18)
#   Add -DKIMI_PREFILL_DOWN_TWO_PASS_CHECK=1 to compare both Down schedules and report [down-check] counters.
#   Add -DKIMI_PREFILL_DOWN_TWO_PASS_LOCAL=1 to also split standalone Down (slower on GB10; no wire change).
#   make EXTRA_CXXFLAGS=-DKIMI_PREFILL_SUPERCHUNK=1 (default 0: combine 2..4 complete 4096-row sharded C=1
#        chunks on a common attention path; reserve the largest mesh workspace before sizing the KV pool;
#        decision-policy bit 24; test_prefill_v7 test 19, build/test_superchunk_tp6)
#   Add -DKIMI_PREFILL_SUPERCHUNK_CHECK=1 for per-layer comparison to the individual 4K MoEs. Rank 0 reports
#        [superchunk-check] on the first and every 64th wide step, on a mismatch and at release.
#   make EXTRA_CXXFLAGS=-DKIMI_DSA_PERSIST_BOUNDS=1 (sharded prefill: paged TC scoring and cached 64-key bounds;
#        default 0. Adaptive Stage-2 selected-key gather is opt-in via -DKIMI_DSA_ADAPTIVE_STAGE2=1 (default 0; the
#        boot readiness vote enables it on supporting meshes). Add -DKIMI_DSA_PERSIST_BOUNDS_CHECK=1 to compare
#        score/position pairs and optional adaptive MLA output bytes; test_prefill_v7 test 20)
#   make EXTRA_CXXFLAGS=-DKIMI_PREFILL_KDA_L2=0 (192-row inter48 WY slabs and chunk-aligned KDA half overlap, default 1;
#        test_prefill_v7 test 21, which links the engine objects: build/libkimi_engine_test.a)
#   Add -DKIMI_PREFILL_KDA_L2_CHECK=1 for a 384-row reference replay and periodic/release byte counts on rank 0 and on any rank with mismatches.
#   make EXTRA_CXXFLAGS=-DKIMI_PACKED_PREFILL=1     (serve two greedy partial-page tails with one routed MoE pass per
#        layer, fresh or after a 16K..32K aligned cache hit; default 0; StartupDigest switch_flags bit 6 and
#        decision-policy bit 25; up to 1544 MiB/rank; test_prefill_v7 test 22, build/test_packed_serving)
# Package p151-prefill (single quotes: make, not the shell, expands the variables):
#   make 'EXTRA_CXXFLAGS=$(P151_PREFILL_FLAGS)' build/libkimi_fast.so                              (byte-identical arm)
#   make 'EXTRA_CXXFLAGS=$(P151_PREFILL_FLAGS) $(P151_PREFILL_ARITH_FLAGS)' build/libkimi_fast.so  (all switches)
# P151_PREFILL_FLAGS: the base stack's KIMI_PREFILL_GROUP_PARALLEL and KIMI_PREFILL_DOWN_TRANSPOSED (not
# KIMI_PREFILL_TILE_REUSE) and the package's bit-exact switches. Combined behaviour: KIMI_PREFILL_DOWN_LOCAL_AGG
# replaces the dual-OB post-WHT Down that KIMI_PREFILL_DOWN_TRANSPOSED rewrites (local aggregation wins), except the
# KIMI_PREFILL_DOWN_TWO_PASS split passes (512..1170 rows), which keep the dual-OB kernel; super-chunk MoE calls
# (KIMI_PREFILL_SUPERCHUNK, M > 4096) keep the single-CTA grouping and the dual-OB Down.
# P151_PREFILL_ARITH_FLAGS: the package's switches that change arithmetic (StartupDigest + NVMe fingerprint bits);
# KIMI_PREFILL_ALPHA_ON_WEIGHTS acts only with --turbo and refuses KIMI_PREFILL_TILE_REUSE (#error).
P151_PREFILL_FLAGS       := -DKIMI_PREFILL_GROUP_PARALLEL=1 -DKIMI_PREFILL_DOWN_TRANSPOSED=1 \
                            -DKIMI_PREFILL_DOWN_LOCAL_AGG=1 -DKIMI_PREFILL_DOWN_OWNER_ROWS=1 \
                            -DKIMI_PREFILL_SKIP_PLACEHOLDER_ROWS=1 -DKIMI_PREFILL_DOWN_TWO_PASS=1 \
                            -DKIMI_PREFILL_SUPERCHUNK=1 -DKIMI_DSA_PERSIST_BOUNDS=1 -DKIMI_PREFILL_KDA_L2=1 \
                            -DKIMI_PACKED_PREFILL=1
P151_PREFILL_ARITH_FLAGS := -DKIMI_SHORT_SUFFIX_DECODE_PASS=1 -DKIMI_PREFILL_ALPHA_ON_WEIGHTS=1
# Serving switches (scheduler, prefix cache, front). Each one that changes scheduler decisions sets its own bit of
# SCHED_V7_DECISION_POLICY_VERSION (sched/sched_policy_version.h), so builds that differ in any of them refuse to
# start together.
# The three build switches default on. The two run-time options default off.
#   make EXTRA_CXXFLAGS=-DKIMI_REPL_HEAD_DEMOTE=1   (demote cached long heads at release, charge strict head owners at admission;
#        default 1, see docs/v151-switches.md; policy bit 26)
#   make EXTRA_CXXFLAGS=-DKIMI_PARTIAL_TIP_CACHE=1  (reuse released partial KV pages and KDA roots, four tips;
#        default 1, see docs/v151-switches.md; policy bit 27; StartupDigest switch_flags bit 12, in the NVMe fingerprint)
#   make EXTRA_CXXFLAGS=-DKIMI_COALESCE_COLD_PREFIX=1 (capture shared KDA boundaries and retry cold followers when
#        producer prefill completes; overlapping followers keep their serial passes; default 1, docs/v151-switches.md;
#        policy bit 28; enabling any of bits 26..28 also selects cache policy revision +100)
#   kimi-serve --kv-admission-cap (run time, every rank; KimiFastInitOptions.kv_admission_cap): acquire refuses a
#        request whose lifetime KV budget cannot be guaranteed (HTTP 503); default off; policy bit 29
#   kimi-serve --incremental-tokenize off|on|check (run time, front only): chat follow-ups reuse the rendered text and
#        token IDs of earlier messages (bounded cache); check also encodes the full prompt and asserts equal IDs;
#        default off
#   make 'EXTRA_CXXFLAGS=$(P151_SERVING_FLAGS)' build/libkimi_fast.so
#   The A/B's ON arm also runs every rank's kimi-serve with --kv-admission-cap and --incremental-tokenize on.
P151_SERVING_FLAGS := -DKIMI_REPL_HEAD_DEMOTE=1 -DKIMI_PARTIAL_TIP_CACHE=1 -DKIMI_COALESCE_COLD_PREFIX=1
# Package p151-heur (drafting / scheduling heuristics), every switch on:
#   make 'EXTRA_CXXFLAGS=$(P151_HEUR_FLAGS)' build/libkimi_fast.so
# KIMI_WIDE_COPY_MIN_MATCH is a value (default 16) and stays out of the list. KIMI_IRLS_* are agreed through
# StartupDigest.dspark_irls_variant, KIMI_LONE_DECODER_FAST_PATH also through switch_flags bit 13; every other switch
# and KIMI_LONE_DECODER_FAST_PATH have a decision-policy bit (sched/sched_policy_version.h).
P151_HEUR_FLAGS := -DKIMI_IRLS_SHORT_PRIOR=1 -DKIMI_IRLS_FIRST_REFIT=24 -DKIMI_BATCH_SAM_SKELETON_FLOOR=1 \
                   -DKIMI_BATCH_DRAFT_TRIM=1 -DKIMI_HORIZON_CONF_FLOOR=1 -DKIMI_DSPARK_CTX_WITH_TIP=1 \
                   -DKIMI_LONE_DECODER_FAST_PATH=1
# A change of EXTRA_CXXFLAGS rebuilds the objects (build/extra_cxxflags.stamp).
# Release profile. Pass the complete set to every sub-build through SUB_EXTRA.
# A plain top-level make selects the v1.8.0 profile, KIMI_180_DEFAULTS.
# Explicit EXTRA_CXXFLAGS still select an independent experiment and replace
# the whole profile, including a build with no extra flags. To keep the profile
# with an additional flag, use make 'EXTRA_CXXFLAGS=$(KIMI_180_DEFAULTS) -DNAME=1'.
# KIMI_PREFILL_V7=0 omits the profile.
# KIMI_170_DEFAULTS holds the v1.7.0 flags that are still switches. The other 12 are fixed in the code.
# The v1.7.0 profile (KIMI_PROFILE=170) and the KIMI_180_TRIAL alias are gone.
ifneq ($(filter-out 180,$(KIMI_PROFILE)),)
$(error KIMI_PROFILE=$(KIMI_PROFILE) is no longer supported. Build the v1.7.0 tag for the v1.7.0 profile)
endif
KIMI_170_DEFAULTS := \
    -DKIMI_AST_QPART=2 -DKIMI_AST_CPAIR=1 -DKIMI_AST_CFOLD=1 \
    -DKIMI_AST_DOWN_DZIP=1 -DKIMI_AST_ZPACK=1 -DKIMI_AST_KDA_REUSE=1 \
    -DKIMI_AST_DEC_SLAB=2 -DKIMI_AST_TIDE=11 -DKIMI_AST_STAGE_CREDIT=1 \
    -DKIMI_AST_ROUTER_PREFIX=1 -DKIMI_AST_PAGE_VOTE=1 -DKIMI_AST_ALTO=2
# v1.8.0: the v1.7.0 flags plus 14 flags (docs/internals.md, "Default build switches").
KIMI_180_DEFAULTS := $(KIMI_170_DEFAULTS) \
    -DKIMI_L18_FINCH=1 -DKIMI_T18_RIDES=1 -DKIMI_TL18=1 -DKIMI_TM18=1 \
    -DKIMI_P18_ROUTER=1 -DKIMI_P18_SHARED=1 -DKIMI_P18_SHARED_CAP=92 \
    -DKIMI_P18_FP8=9 -DKIMI_MC18=1 -DKIMI_B18_POLICY=3 -DKIMI_B18_C4=1 -DKIMI_KDA18=1 \
    -DKIMI_C18_CREDIT=1 -DKIMI_C18_ARENA=1
ifeq ($(KIMI_PREFILL_V7),0)
EXTRA_CXXFLAGS ?=
else
EXTRA_CXXFLAGS ?= $(KIMI_180_DEFAULTS)
endif
# $(call kimi_switch_on,NAME) is 1 when switch NAME is on in this build, from EXTRA_CXXFLAGS and the switch's default
# (KIMI_DEFAULT_ON_SWITCHES): kimi_switches.mk. Used only to add switch-specific test targets.
include kimi_switches.mk
# KIMI_VISION (default 1) needs prefill: a KIMI_PREFILL_V7=0 build that does not set it is text-only.
KIMI_PREFILL_V7 ?= 1
ifeq ($(KIMI_PREFILL_V7),0)
ifeq ($(call kimi_switch_last,KIMI_VISION),)
override EXTRA_CXXFLAGS += -DKIMI_VISION=0
endif
endif
NVCCFLAGS += $(EXTRA_CXXFLAGS)
CXXFLAGS  += $(EXTRA_CXXFLAGS)
FLAGS_STAMP := build/extra_cxxflags.stamp

KIMI_PREFILL_V7 ?= 1
ifneq ($(KIMI_PREFILL_V7),0)
NVCCFLAGS += -DKIMI_HAS_PREFILL_V7 -Iprefill
CXXFLAGS  += -DKIMI_HAS_PREFILL_V7 -Iprefill
endif

CU_SRCS := \
	src/kernels_attnres_router.cu \
	src/kernels_dense_fp8.cu \
	src/kernels_turbo_w4a8.cu \
	src/kernels_turbo_w6a8.cu \
	src/turbo_boot.cu \
	src/kernels_z2b_mxfp8.cu \
	src/z2b_dense.cu \
	src/z2b_boot.cu \
	src/kernels_kda_mla.cu \
	src/kernels_moe_trellis.cu \
	src/tp5_moe_decode.cu \
	src/target_root_decode.cu \
	src/tp5_root_decoder.cu \
	src/moe_decode_wht.cu \
	src/kimi_glp_runtime.cu \
	src/kernels_extra_dspark.cu \
	src/kimi_comm_v5_ext.cu \
	src/engine_decode.cu \
	src/engine_prefill.cu \
	src/engine_batch.cu \
	src/engine_api.cu

CPP_SRCS := \
	src/gb10_carveout.cpp \
	src/kimi_glp.cpp \
	src/kimi_loader.cpp \
	src/kimi_pack_bridge.cpp \
	src/z2b_mxfp8_codec.cpp

DSPARK_LIB       := dspark_tree/libdspark_tree.a
SPEC_BOOST_LIB   := spec_boost/libkimi_spec_boost_v7.a
V5K_LIB          := kernels/build/libkimi_v5_kernels.a
CTX_LIB          := ctx/libkimi_ctx_v6.a
COMM_LIB         := comm/build/libkimi_comm_v5.a
PACK_LIB         := pack/libkimi_pack_v6.a
SCHED_LIB        := sched/libkimi_sched_v7.a
NVME_CACHE_LIB   := nvme_cache/libkimi_nvme_cache_v8.a
ALL_LIBS         := $(DSPARK_LIB) $(SPEC_BOOST_LIB) $(V5K_LIB) $(CTX_LIB) $(COMM_LIB) $(PACK_LIB) $(SCHED_LIB) $(NVME_CACHE_LIB)

ifneq ($(KIMI_PREFILL_V7),0)
CU_SRCS        += src/kimi_prefill_v7_bridge.cu src/kimi_prefill_v7_replica.cu
# Test programs that exist only with their switch on (built by test-unit-build).
SWITCH_TEST_BINS :=
ifeq ($(call kimi_switch_on,KIMI_PREFILL_DOWN_OWNER_ROWS),1)
OWNER_HOST := build/test_prefill_down_owner_host
SWITCH_TEST_BINS += $(OWNER_HOST)
endif
ifeq ($(call kimi_switch_on,KIMI_PREFILL_SUPERCHUNK_CHECK),1)
SWITCH_TEST_BINS += build/test_superchunk_tp6
endif
# KIMI_PREFILL_KDA_L2 (test 21), KIMI_PACKED_PREFILL (test 22) and KIMI_DSA_GLOBAL_THRESHOLD (test 24) link
# test_prefill_v7 with the engine objects.
ifneq ($(call kimi_switch_on,KIMI_PREFILL_KDA_L2)$(call kimi_switch_on,KIMI_PACKED_PREFILL)$(call kimi_switch_on,KIMI_DSA_GLOBAL_THRESHOLD)$(call kimi_switch_on,KIMI_PREFILL_DSA_THRESH),)
SWITCH_TEST_BINS += build/libkimi_engine_test.a
PREFILL_TEST_ENGINE = ENGINE_TEST_LINK="$(ENGINE_TEST_LINK)"
endif
ifeq ($(call kimi_switch_on,KIMI_PACKED_PREFILL),1)
SWITCH_TEST_BINS += build/test_packed_serving
endif
PREFILL_V7_LIB := prefill/build/libkimi_prefill_v7.a
ALL_LIBS       += $(PREFILL_V7_LIB)
endif

ifeq ($(call kimi_switch_on,KIMI_VISION),1)
ifeq ($(KIMI_PREFILL_V7),0)
$(error KIMI_VISION requires KIMI_PREFILL_V7)
endif
ALL_LIBS += vision/libkimi_vision.a
LDFLAGS += -lcublas
endif

LIB_OBJS   := $(CU_SRCS:.cu=.o) $(CPP_SRCS:.cpp=.o)

.PHONY: all clean bench dspark_lib test test-unit test-unit-build test-host test-host-horizon-variant check gate \
	z2b-spill-check FORCE

MODEL_DIR          ?= $(HOME)/models/Kimi-K3.1-Pro-exlr8-k1p5
DRAFT_DIR          ?= $(HOME)/models/Kimi-K3.1-Pro-DSpark
KIMI_TEST_URL      ?= http://127.0.0.1:8199
KIMI_NO_DRAFT_URL  ?=
GOLDEN_FILE        ?= tests/golden_20.json
# 1 => make check fails when GOLDEN_FILE is missing (default: checks 5 and 6 are reported as SKIPPED).
REQUIRE_GOLDEN     ?= 0
REQUIRE_REGRESSION ?= 0
# 1 => sched Test 6 (2M/2.5M tail pages) must run; a low-memory skip fails test-unit.
REQUIRE_TAIL_PAGES ?= 0
CHECK_FLAGS        ?=
SPEEDBENCH_DIR     ?= ../speedbench
# Published Kimi-K3 GLP-92 vector (glp.kimi-k3-GLP-92-L1-92-a1.gguf); empty => synthetic GLP tests only.
GLP_FILE           ?=

all: build/libkimi_fast.so build/kimi_pack_compact build/bench_layer1 build/test_gumbel_golden build/test_kda_ares_parity build/test_turbo_nvfp4

ifeq ($(call kimi_switch_on,KIMI_VISION),1)
vision/libkimi_vision.a: FORCE
	$(MAKE) -C vision CUDA_HOME="$(CUDA_HOME)" NVCC="$(NVCC)" CXX="$(CXX)" ARCH="$(ARCH)" CODE="$(CODE)" $(SUB_EXTRA) lib
$(CU_SRCS:.cu=.o): comm/vision_upload.h comm/vision_frame.h comm/vision_socket.h src/vision_serving.h src/vision_memory.h src/vision_transport.h src/vision_broadcast.h src/vision_patch_plan.h vision/kimi_vision.h
endif

build:
	mkdir -p build

# Rewritten only when EXTRA_CXXFLAGS differs from the last build, so objects rebuild exactly on a flag change.
$(FLAGS_STAMP) build/remote_kv_host_flags.stamp: FORCE | build
	@printf '%s\n' '$(EXTRA_CXXFLAGS)' | cmp -s - $@ || printf '%s\n' '$(EXTRA_CXXFLAGS)' > $@
FORCE:

# Sub-builds with build switches (dspark_tree, ctx, comm, sched, prefill) all work the same way: the
# rule always recurses (FORCE) and passes this build's EXTRA_CXXFLAGS as EXTRA_CXXFLAGS; each directory keeps its
# own flag stamp, rewritten only when the flags differ from its last build, so its objects rebuild exactly on a
# change, including after a standalone build of that directory with other flags. Every sub-make of these
# directories below (library and test targets) passes SUB_EXTRA so none rewrites a stamp with other flags.
SUB_EXTRA = EXTRA_CXXFLAGS="$(EXTRA_CXXFLAGS)"

ifeq ($(call kimi_switch_on,KIMI_WIDE_COPY_ADAPTIVE),1)
$(CU_SRCS:.cu=.o): spec_boost/wide_copy_policy.hpp spec_boost/wide_copy_model.hpp spec_boost/spec_horizon.hpp
endif
src/engine_api.o: src/ast_rate.h dspark_tree/ast_resident_head.h
src/engine_batch.o src/engine_decode.o src/kernels_z2b_mxfp8.o: src/ast_jet_scope.h src/l18_finch.h
src/engine_api.o: src/l18_finch.h src/c18_credit.h dspark_tree/ast_resident_head.h
src/engine_api.o src/engine_decode.o src/kernels_moe_trellis.o src/kernels_extra_dspark.o: src/slab18.h
src/tp5_moe_decode.o: src/tp5_moe_decode.h pack/kimi_routed_expert_shard.h pack/kimi_shard_geometry.h
src/target_root_decode.o: src/target_root_decode.h pack/kimi_shard_geometry.h
src/tp5_root_decoder.o: src/tp5_root_decoder.h src/target_root_decode.h src/tp5_moe_decode.h pack/kimi_shard_geometry.h
src/kernels_moe_trellis.o: pack/kimi_shard_geometry.h
src/engine_api.o src/kimi_comm_v5_ext.o: comm/kimi_router_geometry.h pack/kimi_shard_geometry.h
src/kernels_kda_mla.o: include/kimi_kda_fused_decode.cuh include/kimi_mla_projection.cuh pack/kimi_shard_geometry.h
src/kernels_z2b_mxfp8.o: src/ast_jet.cuh src/ast_weft_live.cuh
src/engine_api.o src/engine_batch.o src/kernels_z2b_mxfp8.o: src/b18_batch.h
src/kernels_z2b_mxfp8.o: src/b18_finch.cuh
src/kernels_attnres_router.o: src/ast_rides.cuh
src/kernels_attnres_router.o src/kernels_turbo_w6a8.o src/engine_decode.o src/engine_api.o: src/t18_rides.h
src/kernels_turbo_w6a8.o: src/t18_rides.cuh
src/engine_decode.o: src/t18_check.cuh src/t18_launch.cuh include/kimi_turbo_w6a8.cuh
src/kernels_kda_mla.o: src/ast_tide.cuh
src/engine_api.o src/engine_batch.o: src/wide_copy_step.h
src/engine_api.o src/engine_batch.o src/engine_decode.o src/engine_prefill.o: src/tm18.h
src/engine_api.o: src/tm18_check.h
src/engine_batch.o src/engine_api.o src/engine_decode.o: src/tl18.h
src/engine_batch.o: src/tl18.cuh src/tl18_check.cuh include/kimi_turbo_w6a8.cuh
src/engine_batch.o: src/batch_plan_digest.h
src/engine_batch.o src/engine_api.o: src/b18_policy.h
src/engine_api.o src/engine_batch.o src/engine_decode.o src/engine_prefill.o: spec_boost/copy_index.hpp spec_boost/seq_irls.hpp \
	spec_boost/c1_draft_prime.hpp spec_boost/session_history.hpp spec_boost/seq_sam.hpp src/engine_state.h \
	src/startup_digest.h src/profile_schedule.h src/remote_kv_cache.h src/uu_bitmap.h include/kimi_prefill_dynk.h src/c1_residual_fusion.h \
	src/longctx_ctrl.h src/mla_local_mirror.h src/short_suffix.h sched/sched_policy_version.h \
	include/kimi_policy_switch.h include/kimi_decode_dynk.h src/kimi_policy.h src/kimi_trace.h
src/kimi_prefill_v7_bridge.o src/kimi_prefill_v7_replica.o: include/kimi_prefill_dynk.h
src/engine_prefill.o src/kimi_prefill_v7_bridge.o: src/prefill_moe_dispatch.cuh
src/engine_batch.o src/engine_prefill.o src/kimi_prefill_v7_bridge.o: include/kimi_prefill_dynk.cuh
$(CU_SRCS:.cu=.o): include/kimi_dspark_shortlist.h src/packed_prefill.h comm/prefill_comm_opt.h
src/kimi_comm_v5_ext.o: src/dspark_shortlist.cuh
src/engine_api.o: include/kimi_retained_memory.h src/engine_ctrl.h src/verbs_rails.h dspark_tree/d2_sibling.h sched/prefill_pick.h sched/draft_tip.hpp dspark_tree/tip_window.hpp sched/sched_internal.h sched/packed_roots.h sched/prefill_plan.h sched/cold_prefix.h spec_boost/spec_horizon.hpp dspark_tree/dspark_passes.h
$(CU_SRCS:.cu=.o): src/s18_shared.h
src/engine_decode.o: src/decode_l2_weights.cuh src/decode_pipeline_layout.h src/decode_l2_check.cuh src/decode_l2_replay.cuh
src/engine_api.o: src/batch_step_control.h sched/restore_ancestors.h sched/tip_retry.h
src/engine_batch.o: src/engine_ctrl.h sched/tip_retry.h sched/page_restore.h src/uu_overlap_probe.h src/uu_union.cuh src/dsa_allfit_order.cuh
src/engine_batch.o src/kimi_comm_v5_ext.o: src/longctx_collectives.cuh src/longctx_ctrl.h
src/kimi_prefill_v7_bridge.o: src/moe_rs_overlap.cuh sched/prefill_plan.h prefill/dsa_pack_shard.cuh

# Always recurses: dspark_tree keeps its own flag stamp, so an archive built standalone with other EXTRA_CXXFLAGS is
# rebuilt with this build's flags (the engine also rejects a drafter whose pass count differs at init).
$(DSPARK_LIB): FORCE dspark_tree/kimi_dspark_tree.h dspark_tree/dspark_step_variants.h dspark_tree/dspark_kernels.cuh dspark_tree/dspark_margin_math.cuh dspark_tree/dspark_kernels.cu dspark_tree/dspark_w6_quant.cu dspark_tree/dspark_step_kernels.cu dspark_tree/dspark_tree_builder.cpp dspark_tree/dspark_verify_host.cpp dspark_tree/dspark_margin_irls.cpp dspark_tree/dspark_passes.h include/kimi_fast.h include/kimi_loader.h include/kimi_ptx.cuh include/kimi_turbo.cuh include/kimi_turbo_w6a8.cuh $(FLAGS_STAMP)
	$(MAKE) -C dspark_tree CUDA_HOME="$(CUDA_HOME)" NVCC="$(NVCC)" $(SUB_EXTRA) libdspark_tree.a

# Always recurses: spec_boost keeps its own flag stamp (the decision-policy switches reach its objects and tests).
$(SPEC_BOOST_LIB): FORCE spec_boost/kimi_spec_boost_v7.h spec_boost/sam_grace.hpp spec_boost/sam_grace.cpp spec_boost/skeleton_sam.hpp spec_boost/skeleton_sam.cpp spec_boost/draft_rls.cpp spec_boost/spec_coupled.cpp spec_boost/dspark_online_ttt.cuh spec_boost/dspark_online_ttt.cu include/kimi_fast.h dspark_tree/kimi_dspark_tree.h
	$(MAKE) -C spec_boost CUDA_HOME="$(CUDA_HOME)" NVCC="$(NVCC)" $(SUB_EXTRA) libkimi_spec_boost_v7.a

$(V5K_LIB): kernels/kda_mla_v5.cu kernels/kda_mla_v5.cuh kernels/moe_prefill_full.cu kernels/moe_prefill_full.cuh include/kimi_fast.h include/kimi_ptx.cuh include/kimi_moe_layout.cuh include/kimi_moe_compact_scales.h
	$(MAKE) -C kernels CUDA_HOME="$(CUDA_HOME)" NVCC="$(NVCC)" build/libkimi_v5_kernels.a

# Always recurses: ctx keeps its own flag stamp, so the kernel layout switches in EXTRA_CXXFLAGS reach its objects.
$(CTX_LIB): FORCE ctx/kimi_ctx_v6.h ctx/ctx_v6_bounds.cuh ctx/dsa_indexer.cu ctx/tree_mla_paged.cu include/kimi_mla_smem.cuh \
	include/kimi_mla_key_tiles.cuh include/kimi_mla_tc.cuh include/kimi_turbo_tc.h pack/kimi_shard_geometry.h
	$(MAKE) -C ctx CUDA_HOME="$(CUDA_HOME)" NVCC="$(NVCC)" CUDA_LIB="$(CUDA_LIB)" $(SUB_EXTRA) libkimi_ctx_v6.a

# The routed c_ms fold reads the decode MoE Down accumulators, so comm is built with the same
# KIMI_MOE_DOWN_Q1417 setting; KIMI_TURBO_CMS_WIDE is read there too (comm keeps its own flag stamp; always
# recursing rebuilds it on a change).
$(COMM_LIB): FORCE comm/router_rows.h sched/sched_page.h comm/kimi_comm_v5.h comm/comm_ptx_v5.cuh comm/comm_prefill_v5.cuh comm/comm_proxy_v5.cpp include/kimi_vision_switch.h comm/comm_decode_v5.cu comm/comm_prefill_v5.cu include/kimi_ptx.cuh include/kimi_postwht_pack.cuh
	$(MAKE) -C comm CUDA_HOME="$(CUDA_HOME)" NVCC="$(NVCC)" $(SUB_EXTRA) build/libkimi_comm_v5.a

$(PACK_LIB): pack/kimi_pack_v6.h pack/kimi_packer_v6.cpp pack/kimi_fast_load_v6.cpp pack/kimi_pack_compact.cpp pack/kimi_shard_geometry.h pack/kimi_routed_expert_shard.h pack/kimi_routed_expert_shard.cpp include/kimi_moe_compact_scales.h
	$(MAKE) -C pack CUDA_HOME="$(CUDA_HOME)" NVCC="$(NVCC)" CUDA_INC="$(CUDA_INC)" CUDA_LIB="$(CUDA_LIB)" libkimi_pack_v6.a

# The Tree-DFS schedule switches also reach the batched Tree-KDA in sched, which keeps its own flag stamp.
$(SCHED_LIB): FORCE include/kimi_wide_copy_switch.h include/kimi_dspark_tip.h sched/cold_prefix.h sched/sched_policy_version.h include/kimi_prefill_dynk.h include/kimi_ptx.cuh include/kimi_fast.h include/kimi_kda_tree.cuh include/kimi_kda_tree_dfs.cuh include/kimi_kda_tree_dfs_opt.cuh include/kimi_kernels.cuh sched/sched_page.h sched/sched_v7.h sched/sched_internal.h sched/seq_pool.cpp sched/prefix_cache.cpp sched/batch_sched.cpp sched/batched_kda_swap.cu
	$(MAKE) -C sched CUDA_HOME="$(CUDA_HOME)" NVCC="$(NVCC)" CUDA_INC="$(CUDA_INC)" CUDA_LIB="$(CUDA_LIB)" $(SUB_EXTRA) libkimi_sched_v7.a

$(NVME_CACHE_LIB): include/kimi_prefix_images.h include/kimi_retained_memory.h nvme_cache/kimi_nvme_cache.h nvme_cache/nvme_cache.cpp
	$(MAKE) -C nvme_cache libkimi_nvme_cache_v8.a

ifneq ($(KIMI_PREFILL_V7),0)
# Always recurses: prefill keeps its own flag stamp, so its objects follow this build's EXTRA_CXXFLAGS.
$(PREFILL_V7_LIB): FORCE $(wildcard prefill/*.cu prefill/*.h prefill/*.cuh) include/kimi_fast.h include/kimi_ptx.cuh include/kimi_turbo.cuh include/kimi_z2b_hooks.cuh include/kimi_moe_layout.cuh include/kimi_moe_compact_scales.h
	$(MAKE) -C prefill CUDA_HOME="$(CUDA_HOME)" NVCC="$(NVCC)" $(SUB_EXTRA) build/libkimi_prefill_v7.a
endif

src/kernels_kda_mla.o: include/kimi_kda_tree.cuh include/kimi_kda_tree_dfs.cuh include/kimi_kda_tree_dfs_opt.cuh include/kimi_mla_smem.cuh include/kimi_mla_key_tiles.cuh include/kimi_mla_tc.cuh include/kimi_turbo_tc.h
src/engine_decode.o: src/decode_pipeline.cuh src/ast_glint.cuh
src/engine_decode.o src/engine_batch.o src/engine_api.o src/engine_prefill.o: src/decode_pipeline.h src/decode_pipeline_layout.h
src/kimi_loader.o: kernels/kda_mla_v5.cuh
src/kimi_pack_bridge.o: pack/kimi_shard_geometry.h pack/kimi_routed_expert_shard.h
src/kimi_glp.o: include/kimi_glp.h

Z2B_HDRS := include/kimi_z2b_mxfp8.h include/kimi_z2b_mxfp8_cuda.h include/kimi_z2b_hooks.cuh include/kimi_l1_gemm_fused.cuh src/gb10_carveout.h src/z2b_boot.h src/dense_slab_plan.h

src/engine_batch.o: dspark_tree/batch_draft_trim.h
src/engine_batch.o: src/batch_draft_groups.h

src/%.o: src/%.cu src/kimi_glp_runtime.h include/kimi_glp.h include/kimi_prefix_images.h include/kimi_wide_copy_switch.h include/kimi_vision_switch.h include/kimi_vision_inject.h src/edv_special.h include/kimi_turbo_tc.h include/kimi_decode_dynk.h include/kimi_prefill_dynk.h include/kimi_w6a8_reg80.cuh dspark_tree/deep_chain.hpp include/kimi_dspark_tip.h comm/router_rows.h sched/sched_page.h src/engine_state.h src/decode_l2_prefetch.h src/moe_fc1_btab.cuh src/turbo_boot.h include/kimi_turbo.cuh include/kimi_turbo_w6a8.cuh $(Z2B_HDRS) src/kimi_prefill_v7_bridge.h src/prefill_slots.h src/prefill_down_owner.h include/kimi_fast.h include/kimi_fast_batch.h include/kimi_ptx.cuh include/kimi_kernels.cuh include/kimi_moe_layout.cuh include/kimi_moe_compact_scales.h include/kimi_moe_decode_wht.h include/kimi_loader.h include/kimi_comm_v5_ext.h include/kimi_pack_bridge.h kernels/kda_mla_v5.cuh kernels/moe_prefill_full.cuh ctx/kimi_ctx_v6.h dspark_tree/kimi_dspark_tree.h spec_boost/kimi_spec_boost_v7.h comm/kimi_comm_v5.h comm/comm_ptx_v5.cuh comm/comm_decode_v5.cuh comm/comm_prefill_v5.cuh sched/sched_v7.h sched/sched_policy_version.h sched/cold_prefix.h nvme_cache/kimi_nvme_cache.h dspark_tree/dspark_step_variants.h $(wildcard prefill/*.cuh) prefill/dsa_threshold.h prefill/dsa_dispatch.h prefill/moe_down_plan.h $(FLAGS_STAMP)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

src/%.o: src/%.cpp src/gb10_carveout.h include/kimi_fast.h include/kimi_loader.h include/kimi_pack_bridge.h include/kimi_z2b_mxfp8.h include/kimi_moe_compact_scales.h pack/kimi_pack_v6.h $(FLAGS_STAMP)
	$(CXX) $(CXXFLAGS) -c $< -o $@

build/libkimi_fast.so: $(LIB_OBJS) $(ALL_LIBS) | build
	$(NVCC) $(LINKARCH) -shared $(LIB_OBJS) $(ALL_LIBS) $(LDFLAGS) -o $@

# The engine's objects as an archive for test programs that run the production bridge (test_prefill_v7 test 21,
# KIMI_PREFILL_KDA_L2): the linker takes only the members that resolve symbols the test's own objects leave open.
build/libkimi_engine_test.a: $(LIB_OBJS) | build
	rm -f $@ && ar rcs $@ $(LIB_OBJS)
ENGINE_TEST_LINK = $(abspath build/libkimi_engine_test.a) $(abspath $(ALL_LIBS)) $(LDFLAGS)

# Build the isolated prefill A/B harness with the same engine objects and flags.
.PHONY: test-p18-build
test-p18-build: build/libkimi_engine_test.a $(ALL_LIBS)
	$(MAKE) -C prefill CUDA_HOME="$(CUDA_HOME)" NVCC="$(NVCC)" $(SUB_EXTRA) $(PREFILL_TEST_ENGINE) build/test_prefill_v7

build/bench_layer1: bench/bench_layer1.cu $(LIB_OBJS) $(ALL_LIBS) | build
	$(NVCC) $(NVCCFLAGS) bench/bench_layer1.cu $(LIB_OBJS) $(ALL_LIBS) $(LDFLAGS) -o $@

build/test_parity: bench/test_parity_real_layers.cu $(LIB_OBJS) $(ALL_LIBS) | build
	$(NVCC) $(NVCCFLAGS) bench/test_parity_real_layers.cu $(LIB_OBJS) $(ALL_LIBS) $(LDFLAGS) -o $@

# KIMI_PACKED_PREFILL needs prefill v7; its single-GPU test is test_prefill_v7 test 22 (linked with the engine).
ifeq ($(call kimi_switch_on,KIMI_PACKED_PREFILL),1)
ifeq ($(KIMI_PREFILL_V7),0)
$(error -DKIMI_PACKED_PREFILL=1 requires KIMI_PREFILL_V7=1)
endif
endif

ifneq ($(KIMI_PREFILL_V7),0)
build/test_packed_serving: bench/test_packed_serving.cu src/engine_ctrl.h $(LIB_OBJS) $(ALL_LIBS) | build
	$(NVCC) $(NVCCFLAGS) $< $(LIB_OBJS) $(ALL_LIBS) $(LDFLAGS) -o $@
endif

build/test_v5_prefill: bench/test_v5_prefill.cu $(LIB_OBJS) $(ALL_LIBS) | build
	$(NVCC) $(NVCCFLAGS) bench/test_v5_prefill.cu $(LIB_OBJS) $(ALL_LIBS) $(LDFLAGS) -o $@

# Full-layout pack (pack_v6) -> lossless CompactExpertScales pack converter (see pack/kimi_pack_compact.cpp).
build/kimi_pack_compact: pack/kimi_pack_compact_main.cpp $(PACK_LIB) | build
	$(CXX) $(CXXFLAGS) pack/kimi_pack_compact_main.cpp $(PACK_LIB) -L$(CUDA_LIB) -lcudart -lcuda -lpthread -o $@

# CompactExpertScales: 0-ULP decode / prefill parity vs the full layout, RAM saved, cold-L2 latency and fail-closed
# rejection on synthetic layers; with a pack argument (build/test_compact_expert_scales rankR.kimi) also on every real
# MoE layer, the converter and the bridge.
build/test_compact_expert_scales: bench/test_compact_expert_scales.cu $(LIB_OBJS) $(ALL_LIBS) | build
	$(NVCC) $(NVCCFLAGS) bench/test_compact_expert_scales.cu $(LIB_OBJS) $(ALL_LIBS) $(LDFLAGS) -o $@

build/test_tp5_up_residual: bench/test_tp5_up_residual.cu src/kimi_comm_v5_ext.o $(COMM_LIB) | build
	$(NVCC) $(NVCCFLAGS) $^ $(LDFLAGS) -o $@

build/test_tp5_embeddings: bench/test_tp5_embeddings.cu $(LIB_OBJS) $(ALL_LIBS) | build
	$(NVCC) $(NVCCFLAGS) $^ $(LDFLAGS) -o $@

build/test_target_root_decode: bench/test_target_root_decode.cu $(LIB_OBJS) $(ALL_LIBS) | build
	$(NVCC) $(NVCCFLAGS) $^ $(LDFLAGS) -o $@

build/test_tp5_pack_boot: bench/test_tp5_pack_boot.cpp $(LIB_OBJS) $(ALL_LIBS) | build
	$(CXX) $(CXXFLAGS) $^ $(LDFLAGS) -lcudart -o $@

build/test_tp5_root_decoder: bench/test_tp5_root_decoder.cu $(LIB_OBJS) $(ALL_LIBS) | build
	$(NVCC) $(NVCCFLAGS) $^ $(LDFLAGS) -o $@

# The short unfused C=1 parity test (--short-unfused) also needs the routed norm / quant and comm objects.
SHORT_FOLD_TEST_DEPS := src/kernels_extra_dspark.o src/kernels_attnres_router.o $(COMM_LIB)
src/engine_api.o src/engine_batch.o src/engine_decode.o build/test_decode_moe_wht: src/short_routed.cuh
build/test_decode_moe_wht: bench/test_decode_moe_wht.cu src/kernels_moe_trellis.o src/moe_decode_wht.o $(PREFILL_V7_LIB) $(SHORT_FOLD_TEST_DEPS) | build
	$(NVCC) $(NVCCFLAGS) bench/test_decode_moe_wht.cu src/kernels_moe_trellis.o src/moe_decode_wht.o $(PREFILL_V7_LIB) $(SHORT_FOLD_TEST_DEPS) $(LDFLAGS) -o $@

build/test_tp5_moe_contract: bench/test_tp5_moe_contract.cu src/tp5_moe_decode.o | build
	$(NVCC) $(NVCCFLAGS) $^ -o $@

build/test_fc1_btab_ab: bench/test_fc1_btab_ab.cu src/kernels_moe_trellis.cu src/moe_fc1_btab.cuh src/moe_decode_wht.o $(PREFILL_V7_LIB) $(FLAGS_STAMP) | build
	$(NVCC) $(NVCCFLAGS) -Isrc bench/test_fc1_btab_ab.cu src/moe_decode_wht.o $(PREFILL_V7_LIB) $(LDFLAGS) -o $@

# Opt-in --turbo Foveated-EDV MoE filter: host-reference exactness (renorm on / off), row 0 0-ULP, disarm parity; with
# a pack argument (build/test_edv_moe rankR.kimi) also draft-row quality and cold-L2 MoE latency for U_keep 24..36,
# renorm on / off, at verify widths M = 6..12 on real layers.
build/test_edv_moe: bench/test_edv_moe.cu src/kernels_moe_trellis.o src/moe_decode_wht.o $(PREFILL_V7_LIB) | build
	$(NVCC) $(NVCCFLAGS) bench/test_edv_moe.cu src/kernels_moe_trellis.o src/moe_decode_wht.o $(PREFILL_V7_LIB) $(LDFLAGS) -o $@

# One-GPU gate-only / union-aware threshold sweep (75/80/85), post-EDV mass, exact root and cold layer timing.
DYNK_TEST_LIBS := $(if $(call kimi_switch_on,KIMI_TURBO_DECODE_DYNK),src/moe_decode_wht.o $(PREFILL_V7_LIB))
build/test_decode_dynk: bench/test_decode_dynk.cu src/edv_special.h include/kimi_fast.h bench/decode_dynk_reference.h include/kimi_decode_dynk.h src/kernels_moe_trellis.cu src/moe_fc1_btab.cuh $(DYNK_TEST_LIBS) $(FLAGS_STAMP) | build
	$(NVCC) $(NVCCFLAGS) -Isrc $< $(DYNK_TEST_LIBS) $(LDFLAGS) -o $@

build/test_superchunk_tp6: bench/test_superchunk_tp6.cu sched/sched_internal.h $(LIB_OBJS) $(ALL_LIBS) | build
	$(NVCC) $(NVCCFLAGS) $< $(LIB_OBJS) $(ALL_LIBS) $(LDFLAGS) -o $@

# KIMI_SHORT_SUFFIX_DECODE_PASS: --short-suffix-mesh checks the first draft's taps through a wrapped draft step.
# KIMI_BATCH_DRAFT_TRIM: --batch-trim substitutes the batched fusion entry points.
# The control veto fixture supplies siblings at C=1 fusion after the DSpark forward.
ifneq ($(or $(call kimi_switch_on,KIMI_BATCH_DRAFT_TRIM),$(and $(call kimi_switch_on,KIMI_TURBO_CONTROL_VETO),$(call kimi_switch_on,KIMI_TURBO_EDV_SPECIAL_GUARD))),)
TRIM_TEST_LDFLAGS := -Xlinker --wrap=sam_grace_fuse_tree
endif
ifeq ($(call kimi_switch_on,KIMI_BATCH_DRAFT_TRIM),1)
TRIM_TEST_LDFLAGS += -Xlinker --wrap=sam_grace_fuse_tree_skeleton_floor -Xlinker --wrap=sam_grace_observe_path
endif
# The draft-step wrapper serves both the short-suffix mesh probe and the depth-2 sibling tap check; the depth-2
# test also wraps the drafter's init to inject its shortlist.
build/test_v8_batch: bench/test_v8_batch.cu bench/test_wide_copy_policy.cuh bench/short_suffix_mesh.cuh bench/longctx_collectives_test.cuh bench/test_mla_local_mirror.cuh \
		bench/test_rank_partial_lse.cuh bench/test_edv_special.cuh $(LIB_OBJS) $(ALL_LIBS) | build
	$(NVCC) $(NVCCFLAGS) bench/test_v8_batch.cu $(LIB_OBJS) $(ALL_LIBS) \
		$(if $(or $(call kimi_switch_on,KIMI_SHORT_SUFFIX_DECODE_PASS),$(call kimi_switch_on,KIMI_TREE_D2_SIBLING)),-Xlinker --wrap=dspark_tree_draft_step_5ptrs) \
		$(if $(call kimi_switch_on,KIMI_TREE_D2_SIBLING),-Xlinker --wrap=dspark_tree_init) $(LDFLAGS) \
		$(if $(call kimi_switch_on,KIMI_MLA_LOCAL_MIRROR),-Xlinker --wrap=ctx_v6_dsa_merge_ranks_topk) $(TRIM_TEST_LDFLAGS) -o $@

# Opt-in --turbo W4A8: quantizer/expansion/GEMV/GEMM exactness, accuracy vs BF16 and cold-L2 speed vs MXFP8.
build/test_turbo_nvfp4: bench/test_turbo_nvfp4.cu include/kimi_turbo.cuh $(LIB_OBJS) $(ALL_LIBS) | build
	$(NVCC) $(NVCCFLAGS) -Xcompiler -fopenmp bench/test_turbo_nvfp4.cu $(LIB_OBJS) $(ALL_LIBS) $(LDFLAGS) -o $@

# W6A8 prototype (MXFP6 E2M3 x E4M3): silicon B-layout probe, and quantizer/expansion/GEMV exactness, accuracy
# vs MXFP8 / W4A8 and cold-L2 speed (pass --pack <rankR.kimi> [--full] for real weights and the whole-pack pass).
build/probe_turbo_w6a8_layout: bench/probe_turbo_w6a8_layout.cu include/kimi_turbo_w6a8.cuh | build
	$(NVCC) $(NVCCFLAGS) bench/probe_turbo_w6a8_layout.cu -o $@

build/test_turbo_w6a8: bench/test_turbo_w6a8.cu include/kimi_turbo_w6a8.cuh include/kimi_turbo.cuh $(LIB_OBJS) $(ALL_LIBS) | build
	$(NVCC) $(NVCCFLAGS) -Xcompiler -fopenmp bench/test_turbo_w6a8.cu $(LIB_OBJS) $(ALL_LIBS) $(LDFLAGS) -o $@

# Default-mode lossless Z2B-MXFP8: host codec (no GPU), GEMV / decode parity + cold-L2 speed (synthetic or --pack),
# and the engine wiring test on a real rank pack (boot compression, hooks, prefill decode, RAM accounting).
build/test_z2b_mxfp8_codec_host: bench/test_z2b_mxfp8_codec_host.cpp bench/z2b_mxfp8_synth.h src/z2b_mxfp8_codec.cpp include/kimi_z2b_mxfp8.h | build
	$(CXX) -O2 -std=c++17 -Wall -Wextra -Iinclude -Ibench bench/test_z2b_mxfp8_codec_host.cpp src/z2b_mxfp8_codec.cpp -lpthread -o $@

# GLP steering-vector reader: synthetic K3-shaped vector, layer map pins, refusal of corrupted / non-conforming
# files (no GPU). GLP_FILE=<published K3 GLP-92 .gguf> also checks the real file.
build/test_glp_math: bench/test_glp_math.cpp bench/glp_reference.h src/kimi_glp.cpp include/kimi_glp.h include/kimi_fast.h | build
	$(CXX) -O2 -std=c++17 -Wall -Wextra -Iinclude $< src/kimi_glp.cpp -o $@

build/test_glp_gpu: bench/test_glp_gpu.cu bench/glp_reference.h src/kimi_glp_runtime.o src/kimi_glp.o | build
	$(NVCC) $(NVCCFLAGS) $< src/kimi_glp_runtime.o src/kimi_glp.o $(LDFLAGS) -o $@

.PHONY: test-glp-host
test-glp-host: build/test_glp_reader_host build/test_glp_math
	./build/test_glp_reader_host $(if $(GLP_FILE),--k3-glp92 "$(GLP_FILE)",)
	./build/test_glp_math
	bash bench/test_glp_launcher.sh
	python3 -B bench/test_glp_compare.py

build/test_glp_reader_host: bench/test_glp_reader_host.cpp src/kimi_glp.cpp include/kimi_glp.h include/kimi_fast.h | build
	$(CXX) -O2 -std=c++17 -Wall -Wextra -Iinclude bench/test_glp_reader_host.cpp src/kimi_glp.cpp -o $@

build/test_z2b_mxfp8_parity: bench/test_z2b_mxfp8_parity.cu bench/z2b_mxfp8_synth.h $(Z2B_HDRS) $(LIB_OBJS) $(ALL_LIBS) | build
	$(NVCC) $(NVCCFLAGS) -Ibench bench/test_z2b_mxfp8_parity.cu $(LIB_OBJS) $(ALL_LIBS) $(LDFLAGS) -o $@

build/test_z2b_engine_wire: bench/test_z2b_engine_wire.cu src/decode_l2_replay.cuh src/decode_l2_weights.cuh src/decode_l2_prefetch.h $(Z2B_HDRS) $(LIB_OBJS) $(ALL_LIBS) | build
	$(NVCC) $(NVCCFLAGS) -Ipack bench/test_z2b_engine_wire.cu $(LIB_OBJS) $(ALL_LIBS) $(LDFLAGS) -o $@

# Built and run by test-unit only when EXTRA_CXXFLAGS turns KIMI_PREFILL_DOWN_OWNER_ROWS on (it carries the switch).
build/test_prefill_down_owner_host: bench/test_prefill_down_owner_host.cpp src/prefill_down_owner.h include/kimi_fast.h comm/kimi_comm_v5.h $(FLAGS_STAMP) | build
	$(CXX) -O2 -std=c++17 -Wall -Wextra $(EXTRA_CXXFLAGS) -Ispec_boost/host_stubs $< -o $@

# StartupDigest layout, pass-band / horizon encodings and the pinned default NVMe fingerprint input (no GPU).
build/test_startup_digest_host: bench/test_startup_digest_host.cpp src/slab18.h src/s18_shared.h spec_boost/wide_copy_model.hpp include/kimi_prefix_images.h include/kimi_retained_memory.h src/startup_digest.h prefill/dsa_dispatch.h src/edv_special.h include/kimi_fast.h src/mla_local_mirror.h src/profile_schedule.h prefill/moe_down_plan.h sched/sched_policy_version.h sched/cold_prefix.h include/kimi_dspark_tip.h include/kimi_prefill_dynk.h include/kimi_decode_dynk.h src/decode_pipeline_layout.h src/remote_kv_cache.h $(FLAGS_STAMP) nvme_cache/nvme_cache.cpp nvme_cache/kimi_nvme_cache.h | build
	$(CXX) -O2 -std=c++17 -Wall -Wextra $(EXTRA_CXXFLAGS) -Isrc -Isched -Invme_cache bench/test_startup_digest_host.cpp nvme_cache/nvme_cache.cpp -lpthread -o $@

.PHONY: test-host-l18
test-host-l18: bench/test_l18_finch.cpp src/l18_finch.h | build
	$(CXX) $(HOST_TEST_CXXFLAGS) $< -o build/test_l18_finch
	./build/test_l18_finch
test-host: test-host-l18 test-host-t18

.PHONY: test-host-c18
test-host-c18: bench/test_c18_host.cpp src/c18_credit.h dspark_tree/ast_resident_head.h | build
	$(CXX) $(HOST_TEST_CXXFLAGS) -Isrc -DKIMI_C18_CREDIT=1 -DKIMI_AST_STAGE_CREDIT=1 -DKIMI_AST_PAGE_VOTE=1 $< -o build/test_c18_host
	./build/test_c18_host
test-host: test-host-c18

.PHONY: test-host-t18
test-host-t18: bench/test_t18_host.cpp src/t18_rides.h src/t18_rides.cuh src/startup_digest.h | build
	$(CXX) $(HOST_TEST_CXXFLAGS) -Wno-unknown-pragmas -fno-strict-aliasing -Isrc $< -o build/test_t18_host
	./build/test_t18_host

.PHONY: test-host-tm18
test-host-tm18: bench/test_tm18_host.cpp src/tm18.h src/tm18_check.h src/startup_digest.h sched/prefill_plan.h | build
	@set -e; for mode in 0 1; do \
		$(CXX) $(HOST_TEST_CXXFLAGS) -Isrc -D__host__= -D__device__= -DKIMI_TM18=1 -DKIMI_PREFILL_ONE_PASS_FORCE_REDO=$$mode $< -o build/test_tm18_host_$$mode; \
		./build/test_tm18_host_$$mode; \
	done
test-host: test-host-tm18

.PHONY: test-host-tl18
test-host-tl18: bench/test_tl18_host.cpp src/tl18.h src/tl18.cuh src/startup_digest.h | build
	@set -e; for mode in 0 1; do \
		$(CXX) $(HOST_TEST_CXXFLAGS) -Isrc -DKIMI_TL18=$$mode $< -o build/test_tl18_host_$$mode; \
		./build/test_tl18_host_$$mode; \
	done
test-host: test-host-tl18

.PHONY: test-host-p18-direct
test-host-p18-direct: bench/test_p18_direct_host.cpp prefill/p18_fp8_direct.cuh | build
	$(CXX) $(HOST_TEST_CXXFLAGS) $< -o build/test_p18_direct
	./build/test_p18_direct
test-host: test-host-p18-direct

.PHONY: test-host-s18
test-host-s18: bench/test_s18_shared.cpp src/s18_shared.h src/startup_digest.h | build
	@set -e; for mode in 0 1 2 3; do \
		$(CXX) $(HOST_TEST_CXXFLAGS) -Isrc -DKIMI_S18_SHARED=$$mode $< -o build/test_s18_shared_$$mode; \
		./build/test_s18_shared_$$mode; \
	done
test-host: test-host-s18

# Check the selected build and the complete C1 policy matrix independently of the pinned digest.
.PHONY: test-host-c1-fusion
test-host-c1-fusion: bench/test_c1_fusion_config_host.cpp src/c1_residual_fusion.h
	$(CXX) -std=c++17 -Isrc -fsyntax-only $<
	$(CXX) -std=c++17 -Isrc $(EXTRA_CXXFLAGS) -fsyntax-only $<
	@set -e; for legacy in 0 1; do for residual in 0 1; do \
		for check in $$(seq 0 $$residual); do \
			$(CXX) -std=c++17 -Isrc -DKIMI_C1_FUSION_LEGACY=$$legacy -DKIMI_C1_RESIDUAL_FUSED=$$residual \
				-DKIMI_C1_RESIDUAL_FUSED_CHECK=$$check -fsyntax-only $<; \
		done; done; done

build/test_gb10_carveout: bench/test_gb10_carveout.cu src/gb10_carveout.h src/gb10_carveout.o | build
	$(NVCC) $(NVCCFLAGS) bench/test_gb10_carveout.cu src/gb10_carveout.o $(LDFLAGS) -o $@

build/bench_z2b_moe_dense: bench/bench_z2b_moe_dense.cu $(Z2B_HDRS) $(LIB_OBJS) $(ALL_LIBS) | build
	$(NVCC) $(NVCCFLAGS) -Ipack bench/bench_z2b_moe_dense.cu $(LIB_OBJS) $(ALL_LIBS) $(LDFLAGS) -o $@

# TP6 DSpark head compaction on a real rank pack (w_fc row slice + head arena, SEC_DSPARK release, draft parity).
build/test_dspark_head_compact: bench/test_dspark_head_compact.cu include/kimi_pack_bridge.h include/kimi_loader.h $(LIB_OBJS) $(ALL_LIBS) | build
	$(NVCC) $(NVCCFLAGS) bench/test_dspark_head_compact.cu $(LIB_OBJS) $(ALL_LIBS) $(LDFLAGS) -o $@

# The log is written to a temporary file and renamed only after both compiles succeed, so a failed compile never
# leaves a log newer than its sources that a retry would accept without recompiling.
build/z2b_ptxas.log: src/kernels_z2b_mxfp8.cu src/z2b_dense.cu $(Z2B_HDRS) include/kimi_ptx.cuh include/kimi_kernels.cuh $(FLAGS_STAMP) | build
	@rm -f $@ $@.tmp
	( $(NVCC) $(NVCCFLAGS) -c src/kernels_z2b_mxfp8.cu -o build/z2b_ptxas_check.o && \
	  $(NVCC) $(NVCCFLAGS) -c src/z2b_dense.cu -o build/z2b_dense_ptxas_check.o ) > $@.tmp 2>&1 || \
		{ cat $@.tmp; rm -f $@.tmp; exit 1; }
	@mv $@.tmp $@

# Every entry function must have a ptxas register and stack-frame record; a log without records fails.
z2b-spill-check: build/z2b_ptxas.log
	@grep -E "Compiling entry function|Used [0-9]+ registers|bytes stack frame" build/z2b_ptxas.log | sed 's/^/  /'
	@n_entry=$$(grep -c "Compiling entry function" build/z2b_ptxas.log); \
	n_regs=$$(grep -cE "Used [0-9]+ registers" build/z2b_ptxas.log); \
	n_frame=$$(grep -c "bytes stack frame" build/z2b_ptxas.log); \
	if [ "$$n_entry" -eq 0 ]; then \
		echo "[FAIL] Z2B kernels: no ptxas entry-function records in build/z2b_ptxas.log"; exit 1; \
	fi; \
	if [ "$$n_regs" -lt "$$n_entry" ] || [ "$$n_frame" -lt "$$n_entry" ]; then \
		echo "[FAIL] Z2B kernels: $$n_entry entry functions but $$n_regs register and $$n_frame stack-frame records"; \
		exit 1; \
	fi; \
	if grep -qE "[1-9][0-9]* bytes (stack frame|spill stores|spill loads)" build/z2b_ptxas.log; then \
		echo "[FAIL] Z2B kernels spill"; exit 1; \
	fi; \
	if grep -qiE "warning" build/z2b_ptxas.log; then \
		echo "[FAIL] Z2B kernels compile with warnings"; exit 1; \
	fi; \
	echo "[PASS] Z2B kernels ($$n_entry entry functions): 0 B stack frame, 0 B spills, 0 warnings"

build/test_wide_single_read: bench/test_wide_single_read.cu bench/test_decode_pipeline.cuh src/c1_residual_fusion.h $(LIB_OBJS) $(ALL_LIBS) $(FLAGS_STAMP) | build
	$(NVCC) $(NVCCFLAGS) bench/test_wide_single_read.cu $(LIB_OBJS) $(ALL_LIBS) $(LDFLAGS) -o $@

build/test_wide_rowexact: bench/test_wide_rowexact.cu src/dsa_allfit_order.cuh $(LIB_OBJS) $(ALL_LIBS) $(FLAGS_STAMP) | build
	$(NVCC) $(NVCCFLAGS) bench/test_wide_rowexact.cu $(LIB_OBJS) $(ALL_LIBS) $(LDFLAGS) -o $@

build/test_wide_decode_ab: bench/test_wide_decode_ab.cu $(LIB_OBJS) $(ALL_LIBS) $(FLAGS_STAMP) | build
	$(NVCC) $(NVCCFLAGS) bench/test_wide_decode_ab.cu $(LIB_OBJS) $(ALL_LIBS) $(LDFLAGS) -o $@

build/test_static_row_fusion_ab: bench/test_static_row_fusion_ab.cu bench/z2b_mxfp8_synth.h $(LIB_OBJS) $(ALL_LIBS) $(FLAGS_STAMP) | build
	$(NVCC) $(NVCCFLAGS) -Ibench bench/test_static_row_fusion_ab.cu $(LIB_OBJS) $(ALL_LIBS) $(LDFLAGS) -o $@

build/test_gumbel_golden: bench/test_gumbel_golden.cu src/kernels_extra_dspark.o src/kernels_attnres_router.o | build
	$(NVCC) $(NVCCFLAGS) bench/test_gumbel_golden.cu src/kernels_extra_dspark.o src/kernels_attnres_router.o $(LDFLAGS) -o $@

# KIMI_SHORT_SUFFIX_DECODE_PASS: --short-suffix also runs the prefill KDA (prefill archive) against decode.
SHORT_SUFFIX_PARITY_LIBS := $(if $(call kimi_switch_on,KIMI_SHORT_SUFFIX_DECODE_PASS),$(PREFILL_V7_LIB))
build/test_kda_ares_parity: bench/test_kda_ares_parity.cu src/kernels_kda_mla.o src/kernels_attnres_router.o include/kimi_kda_tree.cuh include/kimi_kda_tree_dfs.cuh include/kimi_kda_tree_dfs_opt.cuh src/short_suffix.h $(SHORT_SUFFIX_PARITY_LIBS) $(FLAGS_STAMP) | build
	$(NVCC) $(NVCCFLAGS) bench/test_kda_ares_parity.cu src/kernels_kda_mla.o src/kernels_attnres_router.o $(SHORT_SUFFIX_PARITY_LIBS) $(LDFLAGS) -o $@

build/test_kda_decode_ab: bench/test_kda_decode_ab.cu include/kimi_fast.h include/kimi_kda_tree.cuh include/kimi_kda_tree_dfs.cuh include/kimi_kda_tree_dfs_opt.cuh include/kimi_kernels.cuh include/kimi_ptx.cuh $(FLAGS_STAMP) | build
	$(NVCC) $(NVCCFLAGS) bench/test_kda_decode_ab.cu $(LDFLAGS) -o $@

# Committed-key union, bitmap form against the default form: byte equality on randomized / degenerate / batched
# unions and graph timing of both forms (one GPU, no model files; --no-timing skips the timing).
build/test_uu_union: bench/test_uu_union.cu src/uu_union.cuh src/uu_bitmap.h sched/sched_page.h $(FLAGS_STAMP) | build
	$(NVCC) $(NVCCFLAGS) bench/test_uu_union.cu -o $@

bench: build/bench_layer1
	./build/bench_layer1

# =====================================================================
# 3-Tier Verification Targets (test-unit / test / check / gate)
# =====================================================================

CHECK_CMD = python3 scripts/check_invariants.py \
	--url "$(KIMI_TEST_URL)" \
	--golden "$(GOLDEN_FILE)" \
	$(if $(KIMI_NO_DRAFT_URL),--no-draft-url "$(KIMI_NO_DRAFT_URL)",) \
	$(if $(filter 1,$(REQUIRE_GOLDEN)),--require-golden,) \
	$(CHECK_FLAGS)

# build/test_v8_batch is built so its calls keep matching the engine's signatures; it runs (it needs model files) only
# for the model-backed cold-prefix case of builds with KIMI_COALESCE_COLD_PREFIX.
test-unit-build: build/test_glp_gpu build/test_glp_reader_host build/test_gumbel_golden build/test_kda_ares_parity build/test_uu_union build/test_wide_single_read \
		build/test_wide_rowexact build/test_turbo_nvfp4 \
		build/probe_turbo_w6a8_layout build/test_turbo_w6a8 \
		build/test_z2b_mxfp8_codec_host build/test_z2b_mxfp8_parity build/test_gb10_carveout build/test_v8_batch \
		build/test_startup_digest_host test-host-c1-fusion build/test_kda_decode_ab build/test_static_row_fusion_ab \
		$(SWITCH_TEST_BINS) $(FLAGS_STAMP)
ifeq ($(call kimi_switch_on,KIMI_WIDE_DECODE_FAST),1)
	$(MAKE) build/test_wide_decode_ab
endif
	$(MAKE) -C comm CUDA_HOME="$(CUDA_HOME)" check-c17
	$(MAKE) -C spec_boost CUDA_HOME="$(CUDA_HOME)" NVCC="$(NVCC)" $(SUB_EXTRA) test_spec_boost_v7 test_wave_l2_host test_wide_copy \
		test_spec_horizon_host test_spec_horizon_selected_host test_c1_prime_host test_sam_history_host test_batch_sam_host
	$(MAKE) -C dspark_tree CUDA_HOME="$(CUDA_HOME)" NVCC="$(NVCC)" $(SUB_EXTRA) test_coupled_gumbel_gpu test_irls_host \
		test_irls_host_variant test_batch_trim_host test_tip_window_host
	$(MAKE) -C dspark_tree CUDA_HOME="$(CUDA_HOME)" NVCC="$(NVCC)" $(SUB_EXTRA) test_build_config
	$(MAKE) -C sched CUDA_HOME="$(CUDA_HOME)" NVCC="$(NVCC)" CUDA_INC="$(CUDA_INC)" CUDA_LIB="$(CUDA_LIB)" $(SUB_EXTRA) test_sched_v7 \
		test_repl_head_sched_host test_onepass_sched_host test_onepass_sched_near_tail_host
	$(MAKE) -C nvme_cache test_nvme_cache
	$(MAKE) -C ctx CUDA_HOME="$(CUDA_HOME)" NVCC="$(NVCC)" CUDA_LIB="$(CUDA_LIB)" $(SUB_EXTRA) test_ctx_v6
	$(MAKE) -C dspark_tree CUDA_HOME="$(CUDA_HOME)" NVCC="$(NVCC)" $(SUB_EXTRA) test_dspark_tree
	$(MAKE) build/test_decode_moe_wht
ifneq ($(KIMI_PREFILL_V7),0)
	$(MAKE) -C prefill CUDA_HOME="$(CUDA_HOME)" NVCC="$(NVCC)" $(SUB_EXTRA) $(PREFILL_TEST_ENGINE) build/test_prefill_v7 \
		build/test_kda_prefill_exact_ab $(if $(call kimi_switch_on,KIMI_PREFILL_DOWN_LOCAL_AGG),build/test_down_local_agg_ab)
	$(MAKE) build/test_edv_moe
	$(MAKE) build/test_compact_expert_scales
ifeq ($(call kimi_switch_on,KIMI_TURBO_DECODE_DYNK),1)
	$(MAKE) build/test_decode_dynk
endif
endif

test-unit: test-unit-build
	@set -e; \
	SUMMARY="  [PASS] comm_v5 (check-c17)\n"; \
	add_row() { SUMMARY="$${SUMMARY}$$1\n"; }; \
	run_step() { \
		name="$$1"; shift; \
		echo ""; echo "=== [UNIT] $${name} ==="; \
		if "$$@"; then \
			echo "[PASS] $${name}"; \
			add_row "  [PASS] $${name}"; \
		else \
			rc=$$?; \
			echo "[FAIL] $${name} (exit $${rc})"; \
			add_row "  [FAIL] $${name} (exit $${rc})"; \
			echo ""; echo "=== Unit Test Summary ==="; printf "%b" "$${SUMMARY}"; \
			exit $${rc}; \
		fi; \
	}; \
	if [ "$(KIMI_PREFILL_V7)" != "0" ]; then \
		case "$$(./prefill/build/test_prefill_v7 --has-test-24)" in \
			1) run_step "prefill/build/test_prefill_v7 24" env CUDA_MODULE_LOADING=EAGER CUDA_DEVICE_MAX_CONNECTIONS=32 ./prefill/build/test_prefill_v7 24 ;; \
			0) ;; *) exit 1 ;; \
		esac; \
		$(if $(call kimi_switch_on,KIMI_PREFILL_DSA_THRESH),run_step "prefill/build/test_prefill_v7 26" ./prefill/build/test_prefill_v7 26;) \
	fi; \
	run_step "build/test_gumbel_golden" ./build/test_gumbel_golden; \
	run_step "build/test_kda_ares_parity" ./build/test_kda_ares_parity; \
	run_step "build/test_uu_union" ./build/test_uu_union; \
	run_step "build/test_wide_single_read" ./build/test_wide_single_read --unit; \
	run_step "spec_boost/test_wide_copy" ./spec_boost/test_wide_copy; \
	run_step "build/test_turbo_nvfp4" ./build/test_turbo_nvfp4 --model-dir "$(MODEL_DIR)" --iters 5; \
	run_step "build/probe_turbo_w6a8_layout" ./build/probe_turbo_w6a8_layout; \
	run_step "build/test_turbo_w6a8" ./build/test_turbo_w6a8 --iters 5; \
	run_step "build/test_z2b_mxfp8_codec_host" ./build/test_z2b_mxfp8_codec_host; \
	run_step "build/test_z2b_mxfp8_parity --quick" ./build/test_z2b_mxfp8_parity --quick; \
	run_step "build/test_gb10_carveout" ./build/test_gb10_carveout; \
	run_step "build/test_glp_gpu" ./build/test_glp_gpu; \
	run_step "build/test_glp_reader_host" ./build/test_glp_reader_host $(if $(GLP_FILE),--k3-glp92 "$(GLP_FILE)",); \
	run_step "spec_boost/test_spec_boost_v7" env KIMI_DSPARK_DIR="$(DRAFT_DIR)" ./spec_boost/test_spec_boost_v7; \
	run_step "spec_boost/test_wave_l2_host" ./spec_boost/test_wave_l2_host; \
	run_step "spec_boost/test_spec_horizon_host" ./spec_boost/test_spec_horizon_host; \
	run_step "spec_boost/test_spec_horizon_selected_host" ./spec_boost/test_spec_horizon_selected_host; \
	$(if $(OWNER_HOST),run_step "$(OWNER_HOST)" ./$(OWNER_HOST);) \
	run_step "build/test_startup_digest_host" ./build/test_startup_digest_host; \
	run_step "spec_boost/test_c1_prime_host" ./spec_boost/test_c1_prime_host; \
	run_step "spec_boost/test_sam_history_host" ./spec_boost/test_sam_history_host; \
	run_step "spec_boost/test_batch_sam_host" ./spec_boost/test_batch_sam_host; \
	run_step "dspark_tree/test_coupled_gumbel_gpu" ./dspark_tree/test_coupled_gumbel_gpu; \
	run_step "dspark_tree/test_irls_host" ./dspark_tree/test_irls_host; \
	run_step "dspark_tree/test_irls_host_variant" ./dspark_tree/test_irls_host_variant; \
	run_step "dspark_tree/test_batch_trim_host" ./dspark_tree/test_batch_trim_host; \
	run_step "dspark_tree/test_tip_window_host" ./dspark_tree/test_tip_window_host; \
	$(if $(filter -DKIMI_BATCH_DRAFT_TRIM=1,$(EXTRA_CXXFLAGS)),run_step "dspark_tree/test_dspark_tree --batch-trim" ./dspark_tree/test_dspark_tree --batch-trim;) \
	run_step "dspark_tree/test_build_config" ./dspark_tree/test_build_config; \
	run_step "sched/test_repl_head_sched_host" ./sched/test_repl_head_sched_host; \
	run_step "sched/test_onepass_sched_host" ./sched/test_onepass_sched_host; \
	run_step "sched/test_onepass_sched_near_tail_host" ./sched/test_onepass_sched_near_tail_host; \
	run_step "sched/test_sched_v7" ./sched/test_sched_v7 $(if $(filter 1,$(REQUIRE_TAIL_PAGES)),--require-tail-pages,); \
	$(if $(call kimi_switch_on,KIMI_COALESCE_COLD_PREFIX),run_step "engine cold prefix" env KIMI_FAST_MODEL="$(MODEL_DIR)" ./build/test_v8_batch --cold-prefix;) \
	run_step "nvme_cache/test_nvme_cache" ./nvme_cache/test_nvme_cache; \
	if [ -f "$(MODEL_DIR)/dense/exlr8-dense-003.safetensors" ]; then \
		run_step "ctx/test_ctx_v6" ./ctx/test_ctx_v6 "$(MODEL_DIR)/dense/exlr8-dense-003.safetensors"; \
	else \
		echo ""; echo "[SKIP] ctx/test_ctx_v6 (MODEL_DIR weights not found at $(MODEL_DIR)/dense/exlr8-dense-003.safetensors)"; \
		add_row "  [SKIP] ctx/test_ctx_v6 (MODEL_DIR weights unavailable)"; \
	fi; \
	if [ -f "$(DRAFT_DIR)/model.safetensors" ] && [ -f "$(MODEL_DIR)/dense/exlr8-vocab.safetensors" ]; then \
		$(if $(filter -DKIMI_BATCH_DRAFT_TRIM=1,$(EXTRA_CXXFLAGS)),run_step "build/test_v8_batch --batch-trim" env KIMI_FAST_MODEL="$(MODEL_DIR)" KIMI_FAST_DSPARK="$(DRAFT_DIR)" ./build/test_v8_batch --batch-trim;) \
		run_step "dspark_tree/test_dspark_tree" ./dspark_tree/test_dspark_tree "$(DRAFT_DIR)/model.safetensors" "$(MODEL_DIR)/dense/exlr8-vocab.safetensors"; \
	else \
		echo ""; echo "[SKIP] dspark_tree/test_dspark_tree (DRAFT_DIR or MODEL_DIR vocab weights not found)"; \
		add_row "  [SKIP] dspark_tree/test_dspark_tree (DRAFT_DIR/MODEL_DIR weights unavailable)"; \
	fi; \
	if ./build/test_decode_moe_wht --short-unfused; then \
		add_row "  [PASS] short routed parity"; \
	else \
		rc=$$?; [ "$$rc" = 77 ] || exit "$$rc"; \
		add_row "  [SKIP] short routed parity (switch disabled)"; \
	fi; \
	if [ "$(KIMI_PREFILL_V7)" != "0" ]; then \
		$(if $(OWNER_HOST),run_step "prefill/build/test_prefill_v7 17" ./prefill/build/test_prefill_v7 "$(MODEL_DIR)" 17;) \
		run_step "build/test_decode_moe_wht" ./build/test_decode_moe_wht; \
		run_step "build/test_edv_moe" ./build/test_edv_moe; \
		$(if $(call kimi_switch_on,KIMI_TURBO_DECODE_DYNK),run_step "build/test_decode_dynk" ./build/test_decode_dynk;) \
		run_step "build/test_compact_expert_scales" ./build/test_compact_expert_scales; \
		if [ -f "$(MODEL_DIR)/dense/exlr8-dense-001.safetensors" ]; then \
			run_step "prefill/build/test_prefill_v7" ./prefill/build/test_prefill_v7 "$(MODEL_DIR)"; \
		else \
			echo ""; echo "[SKIP] prefill/build/test_prefill_v7 (MODEL_DIR weights not found at $(MODEL_DIR))"; \
			add_row "  [SKIP] prefill/build/test_prefill_v7 (MODEL_DIR weights unavailable)"; \
		fi; \
		if [ "$(call kimi_switch_on,KIMI_PREFILL_SUPERCHUNK)" = "1" ]; then \
			run_step "prefill_v7 superchunk" ./prefill/build/test_prefill_v7 "$(MODEL_DIR)" 19; \
		fi; \
	else \
		echo ""; echo "[SKIP] prefill/build/test_prefill_v7 (KIMI_PREFILL_V7=0)"; \
		add_row "  [SKIP] prefill/build/test_prefill_v7 (KIMI_PREFILL_V7=0)"; \
	fi; \
	if PATH="$$HOME/.cargo/bin:$$PATH" command -v cargo >/dev/null 2>&1; then \
		run_step "front (cargo test --locked)" bash -c 'export PATH="$$HOME/.cargo/bin:$$PATH"; cd front && cargo test --locked'; \
	elif [ "$(REQUIRE_CARGO)" = "1" ]; then \
		echo "[FAIL] cargo not found and REQUIRE_CARGO=1"; exit 1; \
	else \
		echo ""; echo "[SKIP] front (cargo not installed on this host)"; \
		add_row "  [SKIP] front (cargo not installed)"; \
	fi; \
	echo ""; echo "=== Unit Test Summary ==="; printf "%b" "$${SUMMARY}"

# ----------------------------------------------------------------------------
# Host-only tests: no GPU, no CUDA toolkit (CUDA header stand-ins) and no model files. `make test-host` runs every
# one of them in one command; the CI workflow runs the same tests.
# ----------------------------------------------------------------------------
HOST_TEST_CXXFLAGS := -O2 -std=c++17 -Wall -Wextra -Ispec_boost/host_stubs -Iinclude -Idspark_tree -Ispec_boost
# Non-default C=1 horizon cost model for the variant build (the documented A/B pair, see EXTRA_CXXFLAGS above).
HORIZON_VARIANT_FLAGS ?= -DKIMI_HORIZON_STEP_MS=84.6 -DKIMI_HORIZON_ROW_MS=5.39
HOST_VARIANT_DIR      := build/host-horizon-variant
SAM_HOST_SRCS         := spec_boost/sam_grace.cpp spec_boost/skeleton_sam.cpp

build/host/test_uu_bitmap_alloc: bench/test_uu_bitmap_alloc_host.cpp src/uu_bitmap.h spec_boost/host_stubs/cuda_runtime.h | build
	mkdir -p $(@D)
	$(CXX) $(HOST_TEST_CXXFLAGS) -DKIMI_UNION_BITMAP=1 -Isrc $< -o $@

build/host/test_l2_prefetch: bench/test_l2_prefetch_host.cpp src/decode_l2_prefetch.h $(FLAGS_STAMP) | build
	mkdir -p $(@D)
	$(CXX) $(HOST_TEST_CXXFLAGS) $(filter-out -DKIMI_L2_PF_WIDE=%,$(EXTRA_CXXFLAGS)) -DKIMI_L2_PF_WIDE=1 -Isrc $< -o $@

.PHONY: test-host-l2-prefetch
test-host-l2-prefetch: build/host/test_l2_prefetch
	./build/host/test_l2_prefetch
ifneq ($(call kimi_switch_on,KIMI_L2_PF_WIDE),)
test-host: test-host-l2-prefetch
endif

# Exercise the configured decode policy and the fixed-75 A/B override in the host suite.
DYNK_HOST_LEVEL_FLAGS := -DKIMI_TURBO_DECODE_DYNK_FIXED_LEVEL=% -DKIMI_TURBO_DECODE_DYNK_PCT=%
build/host/test_decode_dynk_fixed: DYNK_HOST_OVERRIDE := -DKIMI_TURBO_DECODE_DYNK_FIXED_LEVEL=2
build/host/test_decode_dynk build/host/test_decode_dynk_fixed: bench/test_decode_dynk_host.cpp src/edv_special.h src/wide_copy_step.h sched/sched_v7.h bench/decode_dynk_reference.h include/kimi_fast.h include/kimi_decode_dynk.h include/kimi_prefill_dynk.h $(FLAGS_STAMP) | build
	mkdir -p $(@D)
	$(CXX) $(HOST_TEST_CXXFLAGS) $(filter-out -DKIMI_TURBO_DECODE_DYNK=% $(if $(DYNK_HOST_OVERRIDE),$(DYNK_HOST_LEVEL_FLAGS)),$(EXTRA_CXXFLAGS)) \
		-D__host__= -D__device__= -DKIMI_TURBO_DECODE_DYNK=1 $(DYNK_HOST_OVERRIDE) $< -o $@

build/host/test_short_routed: bench/test_short_routed_host.cpp src/short_routed.cuh include/kimi_fast.h | build
	mkdir -p $(@D)
	$(CXX) $(HOST_TEST_CXXFLAGS) -Isrc $< -o $@

build/host/test_router_rows: comm/test_router_rows_host.cpp comm/router_rows.h comm/kimi_comm_v5.h | build
	mkdir -p $(@D)
	$(CXX) $(HOST_TEST_CXXFLAGS) -DKIMI_PREFILL_SKIP_PLACEHOLDER_ROWS=1 $(EXTRA_CXXFLAGS) $< -o $@

build/host/test_prefill_comm_opt: bench/test_prefill_comm_opt_host.cpp comm/prefill_comm_opt.h comm/kimi_comm_v5.h prefill/dsa_threshold.h | build
	mkdir -p $(@D)
	$(CXX) $(HOST_TEST_CXXFLAGS) -DKIMI_PREFILL_COMM_OPT=1 $(filter-out -DKIMI_PREFILL_COMM_OPT=%,$(EXTRA_CXXFLAGS)) $< -o $@

build/host/test_vision_inject: bench/test_vision_inject_host.cpp include/kimi_vision_inject.h include/kimi_fast_batch.h include/kimi_prefix_images.h src/vision_memory.h src/vision_patch_plan.h comm/vision_upload.h comm/vision_frame.h comm/vision_socket.h vision/vision_loader.cpp vision/kimi_vision.h pack/kimi_pack_v6.h | build
	mkdir -p $(@D)
	$(CXX) $(HOST_TEST_CXXFLAGS) -DKIMI_VISION=1 $(filter-out -DKIMI_VISION=%,$(EXTRA_CXXFLAGS)) -DKIMI_VISION_HOST_ONLY $< vision/vision_loader.cpp -pthread -o $@

build/host/test_wide_copy: include/kimi_wide_copy_switch.h src/batch_plan_digest.h spec_boost/wide_copy_policy.hpp spec_boost/wide_copy_model.hpp spec_boost/spec_horizon.hpp spec_boost/test_wide_copy.cpp spec_boost/copy_index.hpp $(SAM_HOST_SRCS) $(FLAGS_STAMP) | build
	mkdir -p $(@D)
	$(CXX) $(HOST_TEST_CXXFLAGS) $(EXTRA_CXXFLAGS) -D__host__= -D__device__= spec_boost/test_wide_copy.cpp $(SAM_HOST_SRCS) -o $@

# C=1 remote-KV cache: the device plan's steps run on the host for every thread, against a scheduler / gather model.
build/host/test_remote_kv_cache: bench/test_remote_kv_cache_host.cpp src/remote_kv_cache.h src/longctx_ctrl.h src/mla_local_mirror.h include/kimi_fast.h comm/prefill_reservation.h build/remote_kv_host_flags.stamp | build
	mkdir -p $(@D)
	$(CXX) -O2 -std=c++17 -Wall -Wextra $(EXTRA_CXXFLAGS) -Isrc bench/test_remote_kv_cache_host.cpp -o $@

COMPACT_TEST_EXTRA = $(filter-out -DKIMI_MLA_MIRROR_COMPACT=% -DKIMI_MLA_MIRROR_CAPACITY_TOKENS=% -DKIMI_MLA_LOCAL_MIRROR=%,$(EXTRA_CXXFLAGS))

build/host/test_mla_mirror_compact: bench/test_mla_mirror_compact_host.cpp src/engine_ctrl.h src/mla_local_mirror.h src/remote_kv_cache.h include/kimi_fast.h $(FLAGS_STAMP) | build
	mkdir -p $(@D)
	$(CXX) -O2 -std=c++17 -Wall -Wextra $(COMPACT_TEST_EXTRA) -DKIMI_MLA_LOCAL_MIRROR=1 -DKIMI_MLA_MIRROR_CAPACITY_TOKENS=32768 -DKIMI_MLA_MIRROR_COMPACT=1 -Ispec_boost/host_stubs -Isrc bench/test_mla_mirror_compact_host.cpp -o $@

build/test_mla_mirror_compact: bench/test_mla_mirror_compact.cu src/mla_local_mirror.h src/remote_kv_cache.h sched/sched_page.h $(FLAGS_STAMP) | build
	$(NVCC) -O3 -std=c++17 -gencode arch=$(ARCH),code=$(CODE) -Iinclude -Isrc -Isched --expt-relaxed-constexpr --ptxas-options=-v $(COMPACT_TEST_EXTRA) -DKIMI_MLA_LOCAL_MIRROR=1 -DKIMI_MLA_MIRROR_CAPACITY_TOKENS=32768 -DKIMI_MLA_MIRROR_COMPACT=1 $< -o $@

# The variant binaries rebuild on every run (their flags are not stamped). Source lists follow spec_boost/Makefile
# and dspark_tree/Makefile. test_spec_horizon_host is compiled but not run: its decision-table goldens describe
# only the default cost model, and the run reports it as NOT RUN.
test-host-horizon-variant: | build
	@rm -rf $(HOST_VARIANT_DIR) && mkdir -p $(HOST_VARIANT_DIR)
	$(CXX) $(HOST_TEST_CXXFLAGS) $(HORIZON_VARIANT_FLAGS) spec_boost/test_wave_l2_host.cpp $(SAM_HOST_SRCS) \
		spec_boost/draft_rls.cpp spec_boost/spec_coupled.cpp dspark_tree/dspark_verify_host.cpp -lpthread \
		-o $(HOST_VARIANT_DIR)/test_wave_l2_host
	$(CXX) $(HOST_TEST_CXXFLAGS) $(HORIZON_VARIANT_FLAGS) spec_boost/test_spec_horizon_host.cpp $(SAM_HOST_SRCS) \
		-o $(HOST_VARIANT_DIR)/test_spec_horizon_host
	$(CXX) $(HOST_TEST_CXXFLAGS) $(HORIZON_VARIANT_FLAGS) spec_boost/test_c1_prime_host.cpp \
		-o $(HOST_VARIANT_DIR)/test_c1_prime_host
	$(CXX) $(HOST_TEST_CXXFLAGS) $(HORIZON_VARIANT_FLAGS) spec_boost/test_sam_history_host.cpp $(SAM_HOST_SRCS) \
		-o $(HOST_VARIANT_DIR)/test_sam_history_host
	$(CXX) $(HOST_TEST_CXXFLAGS) $(HORIZON_VARIANT_FLAGS) dspark_tree/test_irls_host.cpp dspark_tree/dspark_margin_irls.cpp \
		-o $(HOST_VARIANT_DIR)/test_irls_host
	@set -e; for t in test_wave_l2_host test_c1_prime_host test_sam_history_host test_irls_host; do \
		echo "=== [HOST, $(HORIZON_VARIANT_FLAGS)] $$t ==="; ./$(HOST_VARIANT_DIR)/$$t; \
	done
	@echo "[NOT RUN] test_spec_horizon_host with $(HORIZON_VARIANT_FLAGS): built only (default-model goldens)"

# Run-time policy parameters (src/kimi_policy.h) and the rank-0 step trace (src/kimi_trace.h, scripts/step_trace_dump.py):
# host tests built with their switch on in every configuration, the rest of EXTRA_CXXFLAGS as given.
POLICY_HOST_FLAGS = $(filter-out -DKIMI_POLICY_FILE=% -DKIMI_STEP_TRACE=%,$(EXTRA_CXXFLAGS)) -DKIMI_POLICY_FILE=1
build/host/test_policy: bench/test_policy_host.cpp src/kimi_policy.h include/kimi_policy_switch.h include/kimi_decode_dynk.h spec_boost/spec_horizon.hpp $(FLAGS_STAMP) | build
	mkdir -p $(@D)
	$(CXX) $(HOST_TEST_CXXFLAGS) $(filter-out -DKIMI_HORIZON_CTX_BANDS=%,$(POLICY_HOST_FLAGS)) $< -o $@

build/host/test_step_trace: bench/test_step_trace_host.cpp src/kimi_trace.h include/kimi_policy_switch.h | build
	mkdir -p $(@D)
	$(CXX) $(HOST_TEST_CXXFLAGS) -DKIMI_STEP_TRACE=1 $< -lpthread -o $@

# The band-aware horizon (KIMI_HORIZON_CTX_BANDS) is tested in its own binary, whatever this build selects.
build/host/test_policy_bands: bench/test_policy_host.cpp src/kimi_policy.h include/kimi_policy_switch.h include/kimi_decode_dynk.h spec_boost/spec_horizon.hpp $(FLAGS_STAMP) | build
	mkdir -p $(@D)
	$(CXX) $(HOST_TEST_CXXFLAGS) $(filter-out -DKIMI_HORIZON_CTX_BANDS=%,$(POLICY_HOST_FLAGS)) -DKIMI_HORIZON_CTX_BANDS=1 $< -o $@

.PHONY: test-host-policy
test-host-policy: build/host/test_policy build/host/test_policy_bands build/host/test_step_trace
	./build/host/test_policy
	./build/host/test_policy_bands bench/data/horizon_recorded_trees.txt
	./build/host/test_step_trace build/host/test_step_trace.ktrace 20000
	python3 scripts/step_trace_dump.py --check build/host/test_step_trace.ktrace --expect-steps 20000
	python3 scripts/step_trace_dump.py build/host/test_step_trace.ktrace --limit 8 > build/host/test_step_trace.txt
	python3 scripts/step_trace_dump.py --self-test
test-host: test-host-policy

build/host/test_dsa_threshold: prefill/test_dsa_threshold_host.cpp prefill/dsa_threshold.h
	@mkdir -p $(@D)
	$(CXX) -O2 -std=c++17 -Wall -Wextra -DKIMI_DSA_GLOBAL_THRESHOLD=1 $< -o $@

.PHONY: test-host-dsa-threshold
test-host-dsa-threshold: build/host/test_dsa_threshold
	./build/host/test_dsa_threshold

test-host: test-glp-host test-host-dsa-threshold build/test_startup_digest_host test-host-c1-fusion build/host/test_uu_bitmap_alloc build/host/test_decode_dynk build/host/test_decode_dynk_fixed build/host/test_short_routed build/host/test_router_rows build/host/test_prefill_comm_opt build/host/test_vision_inject build/test_z2b_mxfp8_codec_host build/host/test_wide_copy build/host/test_remote_kv_cache build/host/test_mla_mirror_compact
	./build/test_startup_digest_host
	$(CXX) $(HOST_TEST_CXXFLAGS) -DKIMI_PREFILL_KDA_L2=1 -DKIMI_PREFILL_KDA_L2_CHECK=1 $(EXTRA_CXXFLAGS) -fsyntax-only bench/test_kda_wy_range_host.cpp
	$(MAKE) -C spec_boost $(SUB_EXTRA) test_host HOST_STUBS=1
	$(MAKE) -C dspark_tree $(SUB_EXTRA) test_host HOST_STUBS=1
	$(MAKE) -C sched $(SUB_EXTRA) test_host HOST_STUBS=1
	$(MAKE) -C nvme_cache test
	$(MAKE) -C vision $(SUB_EXTRA) test_host
	./build/test_z2b_mxfp8_codec_host
	./build/host/test_short_routed
	./build/host/test_decode_dynk
	./build/host/test_decode_dynk_fixed
	./build/host/test_uu_bitmap_alloc
	./build/host/test_wide_copy
	./build/host/test_router_rows
	./build/host/test_prefill_comm_opt
	./build/host/test_vision_inject
	./build/host/test_remote_kv_cache
	./build/host/test_mla_mirror_compact
	$(MAKE) test-host-horizon-variant
	python3 scripts/check_invariants.py --self-test
	bash scripts/run_gate.sh --self-test
	python3 scripts/ci_guard.py --self-test
	@echo ""; echo "[PASS] host-only tests (the horizon-variant test_spec_horizon_host above is NOT RUN)"

check:
	$(CHECK_CMD)

test: test-unit
	@if curl -fsS --max-time 3 "$(KIMI_TEST_URL)/health" >/dev/null 2>&1; then \
		echo ""; echo "=== Live cluster detected at $(KIMI_TEST_URL) — running Tier-2 invariants (make check) ==="; \
		$(CHECK_CMD); \
	elif [ "$(REQUIRE_REGRESSION)" = "1" ]; then \
		echo "[FAIL] REQUIRE_REGRESSION=1 set, but $(KIMI_TEST_URL)/health is unreachable." >&2; \
		exit 1; \
	else \
		echo ""; echo "[INFO] No live cluster reachable at $(KIMI_TEST_URL)/health — skipping Tier-2 check (set REQUIRE_REGRESSION=1 to fail closed)."; \
	fi

gate:
	KIMI_TEST_URL="$(KIMI_TEST_URL)" SPEEDBENCH_DIR="$(SPEEDBENCH_DIR)" bash scripts/run_gate.sh

clean:
	rm -rf build src/*.o
	$(MAKE) -C dspark_tree clean
	$(MAKE) -C spec_boost clean
	$(MAKE) -C kernels clean
	$(MAKE) -C ctx clean
	$(MAKE) -C comm clean
	$(MAKE) -C pack clean
	$(MAKE) -C sched clean
	$(MAKE) -C nvme_cache clean
	$(MAKE) -C prefill clean
ifeq ($(call kimi_switch_on,KIMI_VISION),1)
	$(MAKE) -C vision clean
endif
