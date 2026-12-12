# Build switches (v1.5.1 to v1.6.1): startup agreement and decision policy

This file lists how the six ranks agree on the build switches of the `v1.5.1`, `v1.5.2`, `v1.6.0` and `v1.6.1`
packages: which field or bit of the startup agreement carries each one, and whether it changes the NVMe prefix-cache
key. It is the one table of StartupDigest `switch_flags` bits and the one table of decision-policy bits and versions:
a branch takes its bits here when it is merged, and bits are never reused between releases. The file keeps its `v151`
name because other documents link to it. The Makefile describes what each switch does;
[internals.md](internals.md#default-build-switches) explains the default ones.

**Default on.** `KIMI_DEFAULT_ON_SWITCHES` in `kimi_switches.mk` lists the switches whose header default is `1`. A
plain `make` builds them; `make 'EXTRA_CXXFLAGS=$(KIMI_ALL_OFF_FLAGS)'` turns all of them off (the `v1.5.0`
configuration, for A/B runs).

- Since `v1.5.1`: `KIMI_MLA_SMEM_PITCH17`, `KIMI_MLA_KEY_TILES`, `KIMI_DSA_KEY_REGS`, `KIMI_DSA_SCORE_TREE`,
  `KIMI_UNION_BITMAP`, `KIMI_KDA_LINEAR_FAST`, `KIMI_DSPARK_KV_ONE_CALL`, `KIMI_DSPARK_GQA_TILED`,
  `KIMI_DSPARK_EPILOGUE_FUSED`, `KIMI_PREFILL_DOWN_TRANSPOSED`, `KIMI_KDA_DECODE_OPT`, `KIMI_PREFILL_KDA_SMEM_OPT`,
  `KIMI_C1_RESIDUAL_FUSED`, `KIMI_C1_SHORT_UNFUSED`, `KIMI_DSPARK_SHORTLIST_MERGE`, `KIMI_DSA_GLOBAL_THRESHOLD`,
  `KIMI_LONGCTX_CTRL_SLIM`, `KIMI_MLA_LOCAL_MIRROR`, `KIMI_IRLS_SHORT_PRIOR`, and for `--turbo` only
  `KIMI_TURBO_CMS_WIDE`, `KIMI_TURBO_BATCH_EDV`, `KIMI_TURBO_PREFILL_FP8`, `KIMI_TURBO_MLA_TC`, `KIMI_TURBO_DSA_TC`,
  `KIMI_TURBO_KDA_FP16`.
- New in `v1.5.2`: `KIMI_L2_PF_WIDE`, `KIMI_WIDE_DECODE_FAST`, `KIMI_PREFILL_SKIP_PLACEHOLDER_ROWS`,
  `KIMI_PREFILL_KDA_L2` and `KIMI_STATIC_ROW_FUSE` (fused-kernel chains `2` and `3`).
- New in `v1.6.0`: the serving switches `KIMI_REPL_HEAD_DEMOTE`, `KIMI_PARTIAL_TIP_CACHE` and
  `KIMI_COALESCE_COLD_PREFIX` (prefix-cache fixes, decision-policy bits 26..28 below); `KIMI_PREFILL_DSA_THRESH`
  (exact DSA selector cutoffs 8,192 / 32,768 / 32,768: cold prefill +2.0–4.2% on 14K–58K prompts with identical
  outputs); `KIMI_MLA_MIRROR_COMPACT` (two-tier mirror to 32,768 tokens: step at 32K context 85.2 → 81.8 ms, equal at
  64K/128K, identical outputs, 270 MiB reserved per rank at boot instead of 432 MiB); `KIMI_VISION` (image input built
  in, front cargo feature `KIMI_VISION` likewise default on; images are served only when `vision.kimi` lies next to
  the rank-0 pack and the memory plan fits, so without the pack the engine stays text-only; text-path device code
  unchanged, see below); `KIMI_WIDE_COPY_ADAPTIVE` (per-sequence wide-copy bet of 24/32/40/48/64 rows or the exact legal width chosen by
  expected accepted tokens per millisecond, host-side and lossless; in the original pre-fix comparison against the same build with it off: quick outputs
  identical 30/30, agentic benchmark 990.1 points / 35.8 tok/s / 462.1 s against 943.3 / 33.8 / 490.5 s, one-stream
  copy test slightly slower, 96–104 against 104–108 tok/s; `KIMI_WIDE_COPY_FIXED_CAP=32` or `64` fixes the cap for A/B
  builds); and for `--turbo` only `KIMI_TURBO_DECODE_DYNK` and `KIMI_TURBO_EDV_SPECIAL_GUARD` (fixed 75 %: RealMark
  979.6 against 972.9 with them off, quality set 30/30; the adaptive level that replaced it: RealMark 993.5 against
  978.7 for fixed 75 %, see below). Without `--turbo` the two turbo switches leave the decode path and outputs
  unchanged.
- Values: `KIMI_IRLS_FIRST_REFIT=24` (since `v1.5.1`), the MLA mirror window `KIMI_MLA_MIRROR_FIRST_TOKENS=2304` to
  `KIMI_MLA_MIRROR_CAPACITY_TOKENS=32768` (`v1.5.1`: `8192` to `16384`; `v1.5.2`: `2304` to `16384`, still the default
  with `KIMI_MLA_MIRROR_COMPACT=0`) and the adaptive decode dynamic K level (`KIMI_TURBO_DECODE_DYNK_FIXED_LEVEL=-1`,
  `v1.6.0`). `KIMI_ALL_OFF_FLAGS` sets every switch above to `0` and `KIMI_IRLS_FIRST_REFIT=0`.

**Default off.** Every other switch, including `KIMI_STATIC_ROW_FUSE_FB` (chain `1`) and `KIMI_TURBO_CONTROL_VETO`
(`v1.6.1`; experimental, off, known defects: do not enable, see below). The run-time options
`--kv-admission-cap` and `--incremental-tokenize` are off unless passed.

## StartupDigest (`src/startup_digest.h`)

Layout `KIMIV819`, 240 bytes, compared byte for byte at startup (rank 0 broadcasts, every follower acks). The NVMe
prefix-cache key hashes a canonical copy of the first 136 bytes (`KIMIV807` layout, unchanged). Pinned by
`bench/test_startup_digest_host`: the `v1.6.0` default build's wire bytes crc `0x2b7bd2e6` and NVMe fingerprint crc
`0x80295202` (`v1.5.2`: `0x5f09149c` / `0x44986f72`; `v1.5.1` default build: wire crc `0xac174627`). The fingerprint
differs from the all-off one (`0x06a76a15`, which `v1.5.0` and the `v1.5.1` default build use) by
`KIMI_PARTIAL_TIP_CACHE` (`switch_flags` bit 12) and `KIMI_WIDE_DECODE_FAST` (`use_prefill_v7` bit 4), so the default
build uses a different NVMe key from `v1.5.0`, `v1.5.1` and `v1.5.2`. `--turbo` keys entries of its own as before; in
`v1.6.0` they also carry `KIMI_PARTIAL_TIP_CACHE`, the decode dynamic K policy and mode (adaptive) and the
control-token guard (bits 17..26 below, and the hash of the tokenizer's control-token IDs), so they differ from
`v1.5.2`'s (model in the test: `0x27b96c10` to `0x20ea3806`; `0x8a0558f1` with the fixed 75 % threshold of `n14`).
`v1.6.1` adds the turbo control policy (guarded rows outside the EDV budget) to `--turbo` entries: model in the test
`0x20ea3806` to `0xba8fb174`; the default build's wire bytes and fingerprint are unchanged. Columns: **compiled** bits
are set whenever the switch is built in; **effective** bits only when it acts (for example with `--turbo`); **NVMe**
says whether the bit changes the fingerprint (yes = stored KV / KDA state differs).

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
| mla_mirror_window (canonical copy only) | 27 / 28 | guarded rows outside the EDV budget / control veto | effective | yes |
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
| | 16 | `KIMI_TURBO_DECODE_DYNK` (v1.6.0) | compiled | no |
| | 17..18 | decode dynamic K policy (3 for union-aware draft rows, 0 when inactive; 1 and 2 retired) | effective | yes |
| | 19..25 | decode dynamic K mode: 101 adaptive (default), 102..107 fixed level 0..5 (`KIMI_TURBO_DECODE_DYNK_FIXED_LEVEL`), 0 inactive; `n14` builds put the mass threshold 1..100 here | effective | yes (the tuning record is exchanged after the digest) |
| | 26 | tokenizer membership for guarded EDV or decode dynamic K, or `KIMI_TURBO_CONTROL_VETO` | effective | yes (sorted ID hash in canonical `spec_dyn_m8_bits`) |
| | 27 | `KIMI_PREFILL_DSA_THRESH` (v1.6.0; when set, exchange the 16-byte record of two-stage, shard-prune and slab-prune cutoffs and check mode) | compiled | no |
| | 28 | Sharded prefill v7 workspace geometry agreement after reservation (primary and packed, v1.6.0) | effective | no |
| | 29 | `KIMI_MLA_MIRROR_COMPACT` (v1.6.0; bit 19 on its branch, 17 and 18 earlier protocols without the hard-error allocation vote) | compiled | no |
| | 30 | `KIMI_VISION` image control protocol (v1.6.0; bit 22 on its branch, 19 to 21 earlier protocols without image cache spans, the tower placement vote or per-sequence projection ownership; `78f81c4` put the bit-21 protocol on bit 30, never released) | compiled | no (image pages key on the image hashes and the vision pack checksum instead) |
| | 31 | reserved: `KIMI_PREFILL_COMM_OPT` (`neon/prefill-comm-2`, not merged) | | |
| profile_every (236) | all | `KIMI_FAST_PROFILE_EVERY` cadence (run time) | effective | no |

`switch_flags` bits 16..31 in `v1.6.0`: `work/a151-n11-prefill-dsa-thresh` and `work/a151-n14-dynk-lean` both took bit
16 on their branches. `n14` keeps its bits 16..26, because its `--turbo` NVMe fingerprint fields were measured with
them; `n11`'s wire-only bits move from 16 to 27 (dispatch record) and from 17 to 28 (workspace geometry).
`neon/mirror-compact` took bit 19 on its branch (17 and 18 for its earlier protocols) and moves to its reserved bit
29; `work/a151-n15-vision-wiring` took bit 22 (19 to 21 for its earlier protocols) and moves to its reserved bit 30.
Bit 31 stays reserved for `neon/prefill-comm-2` (bit 16 on its branch); a static assertion in `src/startup_digest.h`
keeps every assigned switch and field off it. `neon/coll-direct-chain` (`KIMI_COLL_DIRECT_STAGE`,
`KIMI_COLL_ATTNRES_CHAIN`) claims no digest bit; it needs either proof that mixed builds share the wire format or a
bit before it merges. With the reservations `switch_flags` is full: the next switch needs a new word, so a new layout
magic.

The live `mla_mirror_window` word at byte 48 is zero with the mirror off or with the `v1.5.1` window of `8,192` to
`16,384` tokens.
For any other window, bits 0..17 hold the first length in tokens and bits 18..31 hold capacity in 256-token pages.
The `v1.6.0` default (`KIMI_MLA_MIRROR_COMPACT`) window of `2,304` to `32,768` tokens uses `0x02000900`: Tier 0
shares `162 MiB` with the remote-KV row cache and adds `270 MiB` per rank at boot; above `16,384` tokens all ranks
borrow prefill storage or vote on an `864 MiB` allocation. With `-DKIMI_MLA_MIRROR_COMPACT=0` the window is `2,304`
to `16,384` tokens (`0x01000900`, `432 MiB` per rank).
The NVMe fingerprint copy replaces this word with `switch_flags & kStartupSwitchFingerprintMask`.

Image pages (`KIMI_VISION`, `include/kimi_prefix_images.h`): the RAM prefix-cache and NVMe block keys of a page that
intersects an image's injected rows also hash the span, the image's 128-bit content hash and the checksum of the
loaded `vision.kimi`; every other page keeps the text key (`nvme_cache_v8/test_nvme_cache` pins the text chain). The
NVMe fingerprint has no vision field, so text entries stay shared between builds with and without vision, and a
different vision pack misses only image pages. KDA checkpoints and partial tips that end inside an image span are not
resumed. Vision builds also send the bootstrap hello magic `KIMICMV7` (`KIMICMV6` without), so a mixed mesh fails at
the transport handshake before the digest.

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

`SCHED_V7_DECISION_POLICY_VERSION` = low byte (the revision) + one bit per switch (bits 8..31). The `v1.6.0` revision
is 18 with the wide-copy gate on and 19 with it off (n10's last round: a successful step sends no reservation vote);
it adds 100 when any of the serving switches (bits 26..28) is on, 2 with the run-time KV admission cap (bit 29) and
the wide-copy policy's revision: 104 with `KIMI_WIDE_COPY_ADAPTIVE`, 108 / 112 with `KIMI_WIDE_COPY_FIXED_CAP=32` /
`64`. The low byte stays below 256, so no revision carries into a switch bit. The `v1.6.0` default build has
`0x1c0000de` (222 = 118 + 104, + bits 26..28); the largest revision, 19 + 100 + 2 + 112 = 233, stays below 256 (static
assertion). The host test checks that every single switch and every pair of switches gives a distinct version, and the
revision arithmetic.

| Revision (low byte) | Meaning |
|---|---|
| 8 / 9 | `v1.5.0` .. `v1.5.2` (wide-copy gate on / off) |
| 10 / 11, 12 / 13, 14 / 15 (16 / 17, 114..117) | intermediate `work/a151-n10-tip-cache-fixes` rounds, never released (14 / 15 had a cross-rank reservation vote after every step, about 1.2 ms per decode step) |
| 18 / 19 | `v1.6.0` with the serving switches off |
| 20 / 21 | `v1.6.0`, serving switches off, `--kv-admission-cap` |
| 118 / 119 | `v1.6.0` with any of `KIMI_REPL_HEAD_DEMOTE`, `KIMI_PARTIAL_TIP_CACHE`, `KIMI_COALESCE_COLD_PREFIX` |
| 120 / 121 | the same with `--kv-admission-cap` |
| +104 / +108 / +112 | `KIMI_WIDE_COPY_ADAPTIVE` (default: 222 / 223, 224 / 225 with the cap; 122 / 123 with the serving switches off), with `KIMI_WIDE_COPY_FIXED_CAP=32` / `64` |

Of the `v1.6.0` merges only `work/a151-n10-tip-cache-fixes` changes scheduler decisions (the revision above);
`KIMI_PREFILL_DSA_THRESH`, `KIMI_TURBO_DECODE_DYNK` and `KIMI_TURBO_EDV_SPECIAL_GUARD` are kernel-side and agreed
through `switch_flags`; `KIMI_MLA_MIRROR_COMPACT` changes the mirror's memory tiers and RAM accounting, not
scheduling, and is agreed through `switch_flags` and the mirror votes. `KIMI_VISION` claims no policy bit either: text
requests are scheduled as before and batch with image requests; one image request at a time owns the tower and row
injection until its last image row is prefilled (a second one gets the prefix-wait status and retries).
`KIMI_WIDE_COPY_ADAPTIVE` (`work/a151-n18-widecopy-bet`) changes copy proposals, so scheduling: it claims no
`switch_flags` bit (the word is full) but adds its revision above and sets StartupDigest `sam_bypass` bits 1..2 (copy
policy 1 adaptive, 2 / 3 fixed 32 / 64). Bit 3 identifies the stop-aware proposal format for all modes. Bits 4..31 carry
a hash of the wide levels, context bands, timing and survival coefficients, and re-probe interval. The NVMe fingerprint retains only bit 0 of this word.
No branch held back from `v1.6.0` claims a policy bit.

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
| 26 | `KIMI_REPL_HEAD_DEMOTE` (default 1) |
| 27 | `KIMI_PARTIAL_TIP_CACHE` (default 1) |
| 28 | `KIMI_COALESCE_COLD_PREFIX` (default 1) |
| 29 | run-time KV admission cap (`--kv-admission-cap`), adds 2 to the base for the ordered allocation quote |
| 30 | `KIMI_PREFILL_NEAR_TAIL_CKPT` |
| 31 | Turbo control policy, set in `StartupDigest.sched_policy_version` only when active. The post-digest tokenizer record starts with a uint32 policy word before the ID bitmap. Bit 0 selects `KIMI_TURBO_EDV_SPECIAL_GUARD` with full rows outside the budget and bit 1 selects `KIMI_TURBO_CONTROL_VETO`. |

## Other shared tables

Batch error codes: -10 admission, -11 not found, -12 state, -13 host OOM, -14 prefix wait, -15 KV cap
(`SCHED_ERR_KV_CAP` = `KIMI_BATCH_ERR_KV_CAP`).

Refused combinations (compile error): `KIMI_TURBO_PREFILL_FP8` + `KIMI_PREFILL_ALPHA_ON_WEIGHTS`,
`KIMI_PREFILL_TILE_REUSE` + `KIMI_PREFILL_ALPHA_ON_WEIGHTS`, `KIMI_C1_SHORT_UNFUSED_CHECK` + `KIMI_MOE_DOWN_PIPELINED`.

`KIMI_TURBO_DECODE_DYNK` (default 1) acts with `--turbo`: union-aware draft pruning on layers 9..84 (policy 3).
Row 0 stays exact. Draft rows reuse experts after EDV and keep a per-sequence adaptive share of their post-EDV gate
mass (`work/a151-n16-dynk-adaptive`, default since `v1.6.0`). Each sequence starts at 75 %. After a successful
speculative commit its EMA takes in the number of accepted draft tokens, excluding the bonus: eight-step half-life,
breakpoints 1.45, 1.80, 2.18, 2.57 and 2.95 with ±0.08 hysteresis select levels 85, 80, 75, 70, 65 and 60 %. Root
children use the sequence level; deeper descendants use one level harder, capped at 60 %. Each batched tree uses its
own level; wide copy chains share a level across 16-row tiles. Cluster, `--turbo`: RealMark 993.5 points in
460.2 s against 978.7 / 468.8 s for fixed 75 % (quality set 30/30 both). `-DKIMI_TURBO_DECODE_DYNK_FIXED_LEVEL=2`
(or the legacy `-DKIMI_TURBO_DECODE_DYNK_PCT=75`) fixes 75 % at every depth. Under `--turbo` the ranks exchange the
tuning record (start level and EMA, scale, weight, hysteresis, level table, breakpoints) after the digest, since
`switch_flags` has no room for it. Rank 0 logs cumulative committed sequence-steps per base level at boot, release and
shutdown; the frontend exports each as `kimi_fast:dynk_sequence_steps_total{pct="75"}`.
`KIMI_TURBO_EDV_SPECIAL_GUARD` (default 1) keeps full top-16 IDs and gates for rows consuming a tokenizer control
token and their direct children, including with EDV disabled. Each rank agrees on the tokenizer ID bitmap. With either
switch, `--turbo` needs the tokenizer's control-token IDs at init (`kimi_fast_init_edv_special`, which `kimi-serve`
finds by symbol). Since `v1.6.1` (`work/a151-n20-turbo-guard-budget`) the rows the guard pins (and, in such a step,
the root) no longer count against the EDV cap of `36` distinct experts of the other draft rows, and they cast no reuse
votes in decode dynamic K. In `v1.6.0` they did, which starved the other draft rows (see the `v1.6.1` changelog). The
effective policy is policy bit 31 with a policy word of `1` in front of the tokenizer bitmap, and the canonical
fingerprint copy carries it in `mla_mirror_window` bit 27.
`KIMI_TURBO_CONTROL_VETO` (default 0, `v1.6.1`): **experimental, off, known defects (branch-binding of a pending veto,
veto on fully routed rows, rank-local readback failure): do not enable.** When on, it would defer a control token that
a draft row wins to a root-only step. With `0` none of its code is compiled into the library. In measurement it
changed no decision once the budget fix was in, and it nearly doubled the time of tool-call requests.
Only builds with `-DKIMI_TURBO_DECODE_DYNK_STATS=1` collect and report the mean kept picks per eligible draft row
and mean union per filtered C=1 launch on rank 0 at release and shutdown.
Host checks are `build/host/test_decode_dynk` and `build/test_startup_digest_host`. On one GPU,
`build/test_decode_dynk` checks the MoE outputs, `build/test_v8_batch --dynk-special-guard`
compares the guarded child’s logits byte-for-byte against full routing with EDV disarmed, and
`build/test_v8_batch --edv-special-guard` does the same for EDV.

KDA WY prefill (`prefill_v7/kda_wy_v7.cu`): `KIMI_PREFILL_KDA_L2` and `KIMI_PREFILL_KDA_SMEM_OPT` both apply;
`KIMI_PREFILL_KDA_L2` and `KIMI_TURBO_KDA_FP16` both apply (the FP16 kernels run per L2 slab); with `--turbo` the FP16
path replaces the exact intra-chunk kernel that `KIMI_PREFILL_KDA_SMEM_OPT` optimises, so FP16 wins there.

Test numbers: `test_prefill_v7` 1..9 suite, 10 one-pass checkpoints, 11 group parallel, 12..14 tile reuse / Down
transposed, 15 turbo FP8 FC1, 16 dynamic K, 17 owner Down, 18 (18-all) two-pass Down, 19 superchunk, 20 persistent
DSA bounds, 21 KDA L2, 22 packed prefill, 23 alpha on weights, 24 DSA global threshold, 25 Down local aggregation,
26 prefill DSA dispatch thresholds.
`test_v8_batch` modes: `--wide`, `--batch-trim`, `--conf-floor`, `--conf-floor-tp6`, `--lone-decoder`, `--d2-sibling`,
`--deep-chain`, `--deep-chain-serving`, `--cold-prefix`, `--partial-tip`, `--kv-admission`, `--short-suffix-mesh`,
`--longctx-ctrl`, `--mla-mirror`, `--rank-partial-lse`, `--profile`, `--tip-window`. `test_sched_v7`: `--head-demote`,
`--partial-tip`, `--cold-prefix`, `--kv-admission`, `--near-tail-ckpt`. `test_dspark_tree`: `--batch-trim`,
`--tip-window`. `test_wide_single_read`: `--c1-residual`, `--pipeline`, `--pipeline-eager`, `--unit`.
`test_z2b_engine_wire --l2-prefetch` and `build/host/test_l2_prefetch` (`KIMI_L2_PF_WIDE`);
`build/test_static_row_fusion_ab` (`KIMI_STATIC_ROW_FUSE` chains 1..3, any build).
