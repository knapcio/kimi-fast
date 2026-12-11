# v1.5.1 / v1.5.2 switches: startup agreement and decision policy

Every build switch of the `v1.5.1` and `v1.5.2` packages is in the tree (one table for both releases; bits are
never reused). The ones in the release configuration default to 1 (`KIMI_DEFAULT_ON_SWITCHES` in `kimi_switches.mk`,
described in [internals.md](internals.md#default-build-switches)); every other one defaults to 0.
`make 'EXTRA_CXXFLAGS=$(KIMI_ALL_OFF_FLAGS)'` builds with all of them off, which is the `v1.5.0` configuration.
This file lists where each switch is agreed between the six ranks.

`v1.5.2` turns on by default: `KIMI_L2_PF_WIDE`, `KIMI_WIDE_DECODE_FAST`, `KIMI_PREFILL_SKIP_PLACEHOLDER_ROWS`,
`KIMI_PREFILL_KDA_L2`, `KIMI_REPL_HEAD_DEMOTE`, `KIMI_PARTIAL_TIP_CACHE` and `KIMI_STATIC_ROW_FUSE` (its chains 2
and 3; chain 1 is the separate `KIMI_STATIC_ROW_FUSE_FB`, default 0), and moves the MLA mirror window to 2304–16384
(`KIMI_MLA_MIRROR_FIRST_TOKENS=2304`). `KIMI_COALESCE_COLD_PREFIX` and the run-time options `--kv-admission-cap` and
`--incremental-tokenize` stay off.

## StartupDigest (`src/startup_digest.h`)

Layout `KIMIV819`, 240 bytes, compared byte for byte at startup (rank 0 broadcasts, every follower acks). The NVMe
prefix-cache key hashes a canonical copy of the first 136 bytes (`KIMIV807` layout, unchanged). Pinned by
`bench/test_startup_digest_host`: the default build's wire bytes crc `0x1405a3f1` and NVMe fingerprint crc
`0x80295202`. The fingerprint differs from the all-off one (`0x06a76a15`, which `v1.5.0` and the `v1.5.1` default
build use) by exactly `KIMI_WIDE_DECODE_FAST` (`use_prefill_v7` bit 4) and `KIMI_PARTIAL_TIP_CACHE` (`switch_flags`
bit 12), so a `v1.5.2` default build does not read NVMe entries written by `v1.5.0` or `v1.5.1`; `--turbo` keys
entries of its own as before. (`v1.5.1` default build: wire crc `0xac174627`.) Columns: **compiled** bits are set
whenever the switch is built in; **effective** bits only when it acts (for example with `--turbo`); **NVMe** says
whether the bit changes the fingerprint (yes = stored KV / KDA state differs).

| Word (offset) | Bits | Switch | Kind | NVMe |
|---|---|---|---|---|
| config_flags | 0 | `enable_dspark` (run time) | effective | no |
| | 1 / 2 / 3 | `KIMI_REMOTE_KV_CACHE`, `_CHECK`, `_CHECK=2` | compiled | no |
| | 4, 16..31 | `KIMI_PREFILL_ONE_PASS_FORCE_REDO`, its period | compiled | no |
| | 5 | `KIMI_TURBO_CMS_WIDE` | effective | no |
| | 6 | `KIMI_TURBO_BATCH_EDV` | effective | no |
| | 7 | `KIMI_MOE_DOWN_Q1417` | compiled | yes (copy: sched_ready 30) |
| | 8..10 | `KIMI_TURBO_PREFILL_FP8` | compiled | no (effective: use_prefill_v7 22..23) |
| | 11 / 12 / 13 / 14 | `KIMI_TURBO_MLA_TC` / `_DSA_TC` / `_KDA_FP16` / `_FC1_BTAB` | compiled | no (effective bits below) |
| | 15 | `KIMI_TURBO_PREFILL_DYNK` | effective | yes (copy: use_prefill_v7 3) |
| mla_mirror_window (48) | 0..17 / 18..31 | `KIMI_MLA_MIRROR_FIRST_TOKENS` / `KIMI_MLA_MIRROR_CAPACITY_TOKENS` | compiled | no |
| use_prefill_v7 | 2 | `KIMI_PREFILL_ALPHA_ON_WEIGHTS` | effective | yes |
| | 4 | `KIMI_WIDE_DECODE_FAST` | compiled | yes |
| | 22..23 | `KIMI_TURBO_PREFILL_FP8` | effective | yes |
| | 24 | `KIMI_TURBO_KDA_FP16` | effective | yes |
| sched_ready | 1 / 16 / 31 | `KIMI_TURBO_MLA_TC` / `_DSA_TC` / `_FC1_BTAB` | effective | yes |
| dspark_irls_variant (228) | 0..15, 16 | `KIMI_IRLS_FIRST_REFIT`, `KIMI_IRLS_SHORT_PRIOR` (+ `KIMISP01` record) | compiled | no |
| switch_flags (232) | 0 | `KIMI_C1_SHORT_UNFUSED_CHECK` | compiled | no |
| | 1 / 2 | `KIMI_MLA_LOCAL_MIRROR`, `_CHECK` | compiled | no |
| | 3 / 4 | `KIMI_MOE_DOWN_PIPELINED`, `_CHECK` | compiled | no |
| | 5 | `KIMI_MLA_RANK_PARTIAL_LSE` | compiled | yes |
| | 6 | `KIMI_PACKED_PREFILL` | compiled | no |
| | 7 / 8 | `KIMI_PREFILL_DOWN_TWO_PASS`, `_CHECK` | compiled | no |
| | 9 / 10 | `KIMI_PREFILL_SKIP_PLACEHOLDER_ROWS`, `_CHECK` | compiled | no |
| | 11 | `KIMI_SHORT_SUFFIX_DECODE_PASS` | compiled | yes (also hashes the WHT masks) |
| | 12 | `KIMI_PARTIAL_TIP_CACHE` | compiled | yes |
| | 13 | `KIMI_LONE_DECODER_FAST_PATH` | compiled | yes |
| | 14 | `KIMI_PREFILL_NEAR_TAIL_CKPT` | compiled | yes |
| | 15 | `KIMI_L2_PF_WIDE_CHECK` (v1.5.2) | compiled | no |
| | 16 | `KIMI_TURBO_DECODE_DYNK` | compiled | no |
| | 17..18 | decode dynamic K policy (3 for union-aware draft rows, 0 when inactive) | effective | yes |
| | 19..25 | decode dynamic K mode (101 adaptive, 102..107 fixed level 0..5, 0 inactive) | effective | yes |
| | 26 | `KIMI_TURBO_EDV_SPECIAL_GUARD` | effective for EDV or decode dynamic K | yes (also hashes tokenizer IDs) |
| | 27..31 | free | | |
| profile_every (236) | all | `KIMI_FAST_PROFILE_EVERY` cadence (run time) | effective | no |

The live `mla_mirror_window` word at byte 48 is zero with the mirror off or with the `v1.5.1` 8192–16384 window.
For any other window, bits 0..17 hold the first length in tokens and bits 18..31 hold capacity in 256-token pages.
The default window is 2304–16384 (`0x01000900`, 432 MiB/rank); `-DKIMI_MLA_MIRROR_CAPACITY_TOKENS=32768` also
mirrors 16K–32K contexts for another 432 MiB/rank and stays a build option.
The NVMe fingerprint copy replaces this word with `switch_flags & kStartupSwitchFingerprintMask`.

Switches without a digest bit are byte-identical (the sieved stack, `KIMI_KDA_DECODE_OPT`,
`KIMI_PREFILL_KDA_SMEM_OPT`, `KIMI_C1_RESIDUAL_FUSED`, `KIMI_DSPARK_SHORTLIST_MERGE`, `KIMI_PREFILL_GROUP_PARALLEL`,
`KIMI_PREFILL_DOWN_LOCAL_AGG`, `KIMI_PREFILL_DOWN_OWNER_ROWS`, `KIMI_PREFILL_SUPERCHUNK`, `KIMI_PREFILL_KDA_L2`,
`KIMI_W6A8_REG80`, `KIMI_L2_PF_WIDE` (default on since v1.5.2: decode collective wait warps prefetch the next
attention weights, `KIMI_L2_PF_BYTES` window), `KIMI_STATIC_ROW_FUSE` and `KIMI_STATIC_ROW_FUSE_FB` (v1.5.2, fused
decode row-wise kernels), `KIMI_TREE_*` and the other policy switches below) or negotiate in the readiness vote.

Readiness vote (one byte, AND over ranks, `src/engine_api.cu`): bit 0 ready; 1 / 2 `KIMI_DSA_GLOBAL_THRESHOLD`
(+ `_CHECK`); 3 / 4 `KIMI_LONGCTX_CTRL_SLIM` (+ `_CHECK`); 5 / 6 / 7 `KIMI_DSA_PERSIST_BOUNDS` pool (+ `_CHECK`,
+ `KIMI_DSA_ADAPTIVE_STAGE2`). A failed reservation clears the whole byte.

A mirror window other than 8192–16384 (so also the default one) requests a RAM-plan vote through the second rail’s
unused self-QP in the bootstrap hello. All ranks must support that vote and pass it before scheduler allocation and
digest exchange. On these boots the final readiness vote includes a second byte for outstanding prefill workspace
headroom. A shortfall on any rank clears both bytes.

Startup records exchanged after the digest: `KIMISP01` short prior (`KIMI_IRLS_SHORT_PRIOR`), depth-2 sibling
thresholds (`KIMI_TREE_D2_SIBLING`), deep-chain limits and priors (`KIMI_TREE_DEEP_CHAIN`).

## Decision policy (`sched_v7/sched_policy_version.h`)

`SCHED_V7_DECISION_POLICY_VERSION` = 8 with the wide-copy gate on, 9 with it off, plus one bit per switch. All off
keeps 8 / 9; the `v1.5.2` default build has `0x0c000008` (bits 26..27); the host test checks every single switch and every pair of switches gives a distinct version.

| Bit | Switch |
|---|---|
| 8 | `KIMI_BATCH_SAM_SKELETON_FLOOR` |
| 9 | `KIMI_BATCH_DRAFT_TRIM` |
| 10 | `KIMI_HORIZON_CONF_FLOOR` |
| 11 | `KIMI_DSPARK_CTX_WITH_TIP` |
| 12 | `KIMI_LONE_DECODER_FAST_PATH` |
| 13 | `KIMI_TREE_D2_SIBLING` |
| 14 | `KIMI_TREE_DEEP_CHAIN` |
| 15 | `KIMI_SHORT_SUFFIX_DECODE_PASS` |
| 16..23 | `KIMI_WIDE_COPY_MIN_MATCH` when not 16 |
| 24 | `KIMI_PREFILL_SUPERCHUNK` |
| 25 | `KIMI_PACKED_PREFILL` |
| 26 | `KIMI_REPL_HEAD_DEMOTE` (default on since `v1.5.2`) |
| 27 | `KIMI_PARTIAL_TIP_CACHE` (default on since `v1.5.2`) |
| 28 | `KIMI_COALESCE_COLD_PREFIX` (opt-in, default 0: the producer's `cold_boundary` is never cleared after its snapshot is published, so a follower sharing the prefix waits for the producer's whole decode) |
| 29 | run-time KV admission cap (`--kv-admission-cap`) |
| 30 | `KIMI_PREFILL_NEAR_TAIL_CKPT` |
| 31 | free |

## Other shared tables

Batch error codes: -10 admission, -11 not found, -12 state, -13 host OOM, -14 prefix wait, -15 KV cap
(`SCHED_ERR_KV_CAP` = `KIMI_BATCH_ERR_KV_CAP`).

Refused combinations (compile error): `KIMI_TURBO_PREFILL_FP8` + `KIMI_PREFILL_ALPHA_ON_WEIGHTS`,
`KIMI_PREFILL_TILE_REUSE` + `KIMI_PREFILL_ALPHA_ON_WEIGHTS`, `KIMI_C1_SHORT_UNFUSED_CHECK` + `KIMI_MOE_DOWN_PIPELINED`.

Build with `-DKIMI_TURBO_DECODE_DYNK=1` and run with `--turbo` for union-aware draft pruning on layers 9..84.
Each sequence starts at 75% retained post-EDV gate mass. After a successful speculative commit its EMA incorporates
the number of accepted draft tokens, excluding the bonus. The initial sweep uses an eight-step half-life and
breakpoints 1.45, 1.80, 2.18, 2.57 and 2.95, with ±0.08 hysteresis. Increasing acceptance selects successively
lower thresholds from 85, 80, 75, 70, 65 and 60%. Root children use the sequence level. Deeper descendants use one
level harder, capped at 60%. Each batched tree uses its own level. Wide copy chains share a level across 16-row tiles.
Set `-DKIMI_TURBO_DECODE_DYNK_FIXED_LEVEL=2` for fixed 75% at all depths.
Rank 0 logs cumulative committed sequence-steps per base level at boot, release and shutdown.
The frontend exports each bucket as `kimi_fast:dynk_sequence_steps_total{pct="75"}` with its corresponding percent.
Add `-DKIMI_TURBO_EDV_SPECIAL_GUARD=1` to keep full top-16 IDs and gates for rows consuming a tokenizer
control token and their direct children, including with EDV disabled. Each rank agrees on the tokenizer ID bitmap.
Only builds with `-DKIMI_TURBO_DECODE_DYNK_STATS=1` collect and report the mean kept picks per eligible draft row
and mean union per filtered C=1 launch on rank 0 at release and shutdown.
Host checks are `build/host/test_decode_dynk` and `build/test_startup_digest_host`. On one GPU,
`build/test_decode_dynk` checks the MoE outputs and `build/test_v8_batch --dynk-special-guard`
compares the guarded child’s logits byte-for-byte against full routing with EDV disarmed.

KDA WY prefill (`prefill_v7/kda_wy_v7.cu`): `KIMI_PREFILL_KDA_L2` and `KIMI_PREFILL_KDA_SMEM_OPT` both apply;
`KIMI_PREFILL_KDA_L2` and `KIMI_TURBO_KDA_FP16` both apply (the FP16 kernels run per L2 slab); with `--turbo` the FP16
path replaces the exact intra-chunk kernel that `KIMI_PREFILL_KDA_SMEM_OPT` optimises, so FP16 wins there.

Test numbers: `test_prefill_v7` 1..9 suite, 10 one-pass checkpoints, 11 group parallel, 12..14 tile reuse / Down
transposed, 15 turbo FP8 FC1, 16 dynamic K, 17 owner Down, 18 (18-all) two-pass Down, 19 superchunk, 20 persistent
DSA bounds, 21 KDA L2, 22 packed prefill, 23 alpha on weights, 24 DSA global threshold, 25 Down local aggregation.
`test_v8_batch` modes: `--wide`, `--batch-trim`, `--conf-floor`, `--conf-floor-tp6`, `--lone-decoder`, `--d2-sibling`,
`--deep-chain`, `--deep-chain-serving`, `--cold-prefix`, `--partial-tip`, `--kv-admission`, `--short-suffix-mesh`,
`--longctx-ctrl`, `--mla-mirror`, `--rank-partial-lse`, `--profile`, `--tip-window`. `test_sched_v7`: `--head-demote`,
`--partial-tip`, `--cold-prefix`, `--kv-admission`, `--near-tail-ckpt`. `test_dspark_tree`: `--batch-trim`,
`--tip-window`. `test_wide_single_read`: `--c1-residual`, `--pipeline`, `--pipeline-eager`, `--unit`.
`test_z2b_engine_wire --l2-prefetch` and `build/host/test_l2_prefetch` (`KIMI_L2_PF_WIDE`);
`build/test_static_row_fusion_ab` (`KIMI_STATIC_ROW_FUSE` chains 1..3, any build).
