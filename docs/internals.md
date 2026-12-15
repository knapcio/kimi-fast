# Engine details: default mode, `--turbo` and wide verification

This page is the reference for what the two modes do under the hood. If you only want to run the engine, read
[running.md](running.md) instead.

- [Default mode: lossless Z2B-MXFP8 weights](#default-mode-lossless-z2b-mxfp8-weights)
- [`--turbo`: lossy 4-bit and 6-bit weights](#--turbo-lossy-4-bit-and-6-bit-weights)
- [Foveated-EDV MoE (`--turbo` only)](#foveated-edv-moe---turbo-only)
- [Draft-row expert pruning (`--turbo` only)](#draft-row-expert-pruning---turbo-only)
- [Wide verification (17 to 64 rows)](#wide-verification-17-to-64-rows)
- [CompactExpertScales MoE layout](#compactexpertscales-moe-layout)
- [v1.4.0 lossless runtime paths](#v140-lossless-runtime-paths)
- [Verify-horizon cost model](#verify-horizon-cost-model)
- [Default build switches](#default-build-switches)
- [Compact MLA mirror](#compact-mla-mirror)
- [Startup agreement](#startup-agreement)
- [Per-sequence drafter state](#per-sequence-drafter-state)
- [Prefill in chunks and the prefill slice](#prefill-in-chunks-and-the-prefill-slice)
- [Prefill DSA thresholds](#prefill-dsa-thresholds)
- [Remote-KV row cache](#remote-kv-row-cache)
- [Replicated head pages](#replicated-head-pages)
- [Image input](#image-input)
- [Step log](#step-log)

---

## Default mode: lossless Z2B-MXFP8 weights

**In short:** at boot the engine re-packs its large dense weights into a smaller lossless form. Outputs stay
bit-identical (`0` ULP) to plain MXFP8 on every path, decode gets a little faster and each node gains free RAM.

- Z2B-MXFP8 is a lossless bit-plane re-encoding of the same MXFP8 bytes (about `7.2–7.4` bits/weight including scales).
- It needs a `pack_v6` boot. There is no flag and no `KIMI_*` variable.
- `rank{r}.kimi` files are unchanged (no repack).

### What is re-encoded

| Re-encoded to Z2B | Kept as MXFP8 | Why it is kept |
|---|---|---|
| KDA `qkvg` + `f_a` + `b` (one fused decode launch) | MoE `down_proj` (`608 \| 576 × 7168`) | Decodes slower cold and on wide verification rows |
| MLA `q_a` + `kv_a` + `g_proj` + indexer `wk` (one fused decode launch) | Layer-0 dense `down` | Shrinks by only `2%` with no faster GEMV (`bench/bench_z2b_moe_dense`) |
| Every `o_proj` | MLA `q_b`, indexer `wq_b`, `weights_proj` | Decode launches measured no faster from Z2B |
| Every TP6 MoE `up_proj` shard (`1216 \| 1184 × 3584`) | Experts | Left as they are |
| Layer-0 dense `gate` + `up` pair | | |
| The `lm_head` shard | | |

Each tensor is encoded on all host cores, copied into a `cudaMalloc` arena and decoded once on the GPU against its
MXFP8 source, byte for byte, before it is used. A tensor that would not shrink, or that fails validation or GPU
verification, stays MXFP8 (rank 4: one `o_proj`).

### Boot and memory

- `bench/test_z2b_engine_wire` (rank 2): `490` tensors (`1` kept MXFP8) compressed in `2.64 s`.
- MemAvailable net gain: `+681 MiB`. This already accounts for a `64 MiB` decode scratch for the boot stream.
- Live rank-0 boot in the `aebd6c1` `v1.3.0` benchmark session: `2.75 s` (`6774.8 → 5947.7 MiB`).
- All other `SEC_DENSE` / `SEC_VOCAB` tensors move to new VMM arenas and every MXFP8 slab is released.
- During compression, RAM exceeds the plain boot by at most one group of blobs (`~512 MiB`) plus staging.

### Decode speed

The decode GEMV reads the blobs directly. Measured with `bench/test_z2b_engine_wire`, all layers in sequence.

| Component | Before → after | Notes |
|---|---|---|
| KDA 6-segment launch, `M=6` | `273.5 → 247.9 µs` per layer | rank 4 |
| `o_proj` | `66.6 → 63.5 µs` | rank 4 |
| `lm_head` | `885 → 761 µs` | rank 4 |
| MLA input launch, `M=6` | `141.5 → 125.5 µs` per MLA layer | rank 3, about `-0.38 ms` per step over `24` layers |
| MoE `up_proj` | `2.0–2.9 µs` faster per layer | behind the decode L2 prefetch; about a tie fully cold |
| Dense `gate` + `up` launch | `36–65 µs` faster | |

Per decode step this adds up to:

- KDA + `o_proj` + `lm_head`: about **`-1.8 / -2.2 / -2.5 ms`** at `M=1 / 6 / 16`.
- MoE `up_proj` + dense `gate` + `up`: another **`-0.22..-0.31 ms`** at `M=1 / 6`.
- Wide verification (17..64 rows): `-1.9 / -5.3 / -40.5 ms` at `24 / 48 / 64` rows, using a multi-tile kernel that
  decodes each weight fragment once for all row tiles. MoE `up_proj` adds `+0.5 / -3.3 / -5.4 ms`.

### Prefill

On the normal aligned engine path, prefill avoids writing an MXFP8 copy of a Z2B tensor to DRAM.

- **Below `256` rows** (`launch_mxfp8_prefill_gemm`, the prefill_v7 L1-direct GEMMs): a GEMM decodes the Z2B panels
  into its SMEM B tiles.
- **At `256` rows and above:** the prefill_v7 repack decodes straight into the repacked layout
  (`include/kimi_l1_gemm_fused.cuh`).
- Both are bit-identical to the MXFP8 GEMMs.

Every weight-dependent prefill GEMM of one chunk, replayed on rank 2 (cold L2), at `M = 115 / 4096`:

| Build | Time | Note |
|---|---|---|
| `v1.2.0` (MXFP8) | `101.5 / 612.2 ms` | |
| `aebd6c1` candidate | `152.6 / 674.4 ms` | Decoded every tensor into a scratch first: about `60 ms` of extra DRAM traffic per chunk |
| `4621a66` | `95.5 / 613.7 ms` | |

End to end on 6× Spark, `aebd6c1 → 4621a66`: `speedbench quick` median TTFT `576 → 494.5 ms`, `128K` cold prefill
`798.0 → 809.4 tok/s`.

Other L1-tile consumers, stage-capacity fallbacks, and GEMMs whose activation scales are only byte-aligned still
decode into a per-stream scratch (`64 MiB` for the boot stream; other streams allocate theirs on first use).

### Fallback

- The safetensors loader and v7-repacked weights keep plain MXFP8.
- `--turbo` skips Z2B entirely (it converts to W4 / W6 instead).
- A VMM unmap/map failure while releasing slabs stops startup (as with `--turbo`).

---

## `--turbo`: lossy 4-bit and 6-bit weights

**In short:** `--turbo` trades accuracy for decode speed. It is **off by default**; without it the engine stays
lossless (MXFP8 / Z2B-MXFP8).

### Weight profiles (chosen at compile time)

One `--turbo` flag selects whatever the library was built with. Build with
`make EXTRA_CXXFLAGS=-DKIMI_TURBO_PROFILE=<n>`.

| Profile | Name | Converted tensors | `lm_head` |
|---|---|---|---|
| `0` | W4 (`v1.2.0` behavior) | all W4A8 | MXFP8 |
| `1` | W6 | all W6A8 | W6A8 |
| `2` (default) | HYBRID | KDA `qkvg` W4A8, everything else W6A8 | W6A8 |

- The profile is part of the startup digest and the NVMe prefix-cache fingerprint when `--turbo` is on. Ranks built
  with different profiles refuse to start together and never share cache entries.
- Without `--turbo` the profile has no effect.

### What changes at boot

- Every rank requantizes its dense decode weights on the GPU, from the loaded MXFP8 to:
  - **MXFP4** (W4: E2M1 + UE8M0 per 32, `4.25` bits/weight), or
  - **MXFP6** (W6: E2M3 + UE8M0 per 32, `6.25` bits/weight).
- Decode runs them with the Blackwell `mma.sync ... kind::mxf8f6f4 ... e4m3.e2m1` / `e4m3.e2m3` tensor-core
  instructions against the unchanged MXFP8 activations.
- **Converted:** KDA `qkvg`, `o_proj`, MLA `q_a` / `q_b` / `kv_a` / `g_proj` / indexer `wq_b`, the layer-0 dense FFN
  and the TP6 MoE `down_proj` / `up_proj`, plus `lm_head` in profiles `1` and `2`.
- **Kept at full precision:** routed and shared experts, the small KDA/DSA projections and `kv_b` (no MXFP8 runtime
  consumer).
- No repack is needed and `rank{r}.kimi` files are unchanged.

### Memory

With `pack_v6`, the MXFP8 copies of the converted layer tensors are released layer by layer (re-backed by a read-only
zero page). Measured on `rank2.kimi` (`test_turbo_nvfp4 --pack-rank 2`, MemAvailable after vs before conversion):

| Profile | Freed per rank |
|---|---|
| `0` | `3.26 GiB` |
| `2` | `2.26 GiB` |
| `1` | `1.35 GiB` |

- The W4 / W6 tiles, their scales and the W6 `lm_head` live in `cudaMalloc` arenas (only the GPU touches them). On
  `rank4.kimi` this frees `+2.39 GiB` instead of `+2.23 GiB` with the `v1.3.0` HOST_NUMA arenas, and conversion takes
  `0.6 s` instead of `1.1 s`. GEMV outputs and speed are the same.
- The W6 `lm_head` (`~150 MiB`) is added next to its MXFP8 copy. The copy is kept because it shares the vocab section
  with the embedding, and the DSpark drafter packs its draft head from it.
- During conversion, RAM exceeds the non-turbo boot by at most one layer arena plus one unreleased 128 MiB slab.
- With the safetensors loader the MXFP8 arenas are kept, so there is no RAM saving.

### Prefill

Prefill sees the same quantized weights as decode.

- `launch_mxfp8_prefill_gemm` runs W4 keys on the W4A8 GEMM.
- Below `256` rows, W6 keys there and W4 / W6 keys in the prefill_v7 L1-direct GEMMs run on a GEMM that expands the
  tiles into SMEM.
- prefill_v7 repacks expand straight into the repacked layout.
- Both are bit-identical to the MXFP8 GEMM on the expanded weights, with no expansion in DRAM.
- The remaining consumers, and GEMMs whose activation scales are only byte-aligned, use an exact MXFP8 expansion in a
  scratch. That is `96 MiB` for each of the two engine streams, allocated at boot, so a shortage fails startup instead
  of the first prefill.

Rank-2 replay of one chunk's weight-dependent GEMMs at `M = 115 / 4096`:

| Build | Time |
|---|---|
| `v1.2.0` W4 | `122.3 / 653.8 ms` |
| `aebd6c1` candidate, profile `2` | `144.6 / 658.0 ms` |
| `4621a66`, profile `2` | `122.4 / 618.7 ms` |

### Rules and safety

- **Wide verification:** 17..64-row verify steps stream the W4 and W6 weights once per launch. W4A8 runs `17..32`
  rows in one launch (bit-identical to 16-row launches), `33..48` rows in the MXFP8 GEMV's split-K order and `49..64`
  rows as two launches. KDA `qkvg` at `M=48`: `259.9 µs`, against `430.9 µs` for three 16-row launches in `v1.3.0` and
  `337.8 µs` for the default MXFP8 GEMV.
- **BF16-wire routed all-reduce:** with `--turbo` the routed MoE all-reduce (`c_ms`) sends each rank's FP32 partial as
  BF16 and every rank sums the six copies in FP32 in rank order `0..5` before the routed RMSNorm and MXFP8
  quantization. That halves the wire and HOST_NUMA bytes (`43,008` instead of `86,016 B` per rank at `M=6`). The sum
  is `1.6–1.7e-3` rel_L2 from the FP32 sum, and about `5.6%` of the quantized elements move by one E4M3 step
  (`comm_v5` Test 17). It takes at most 16 rows per call, so wide steps run it in balanced pieces.
- **Startup digest:** `--turbo` sets `sched_ready` bit `15`, the profile (bits `22..23`) and the EDV cap (bits
  `3..10`). It also sets bit `25` when renormalization is off, bit `26` when the EDV-aware verify horizon is active
  (masked from the NVMe fingerprint) and bit `27` for the BF16 wire. Without `--turbo` none of these is set.
- **Library:** `--turbo` needs a `libkimi_fast.so` that exports `kimi_fast_init_v2`. `kimi-serve` refuses to start with
  `--turbo` against an older library instead of silently booting MXFP8. Without `--turbo` it calls the unchanged
  `kimi_fast_init`.
- **One engine per process:** a second `--turbo` engine fails its boot without touching the first.
- **Fail-closed boot:** conversion stops startup on NaN weights or reserved scales, malformed `SEC_DENSE` metadata, or
  any VMM unmap/map/access failure while it releases the MXFP8 slabs.
- **Fail-closed launches:** a failed W4/W6 launch at run time is latched and fails the step (never a silent MXFP8
  fallback).
- **Cluster:** pass `--turbo` on **all 6 ranks** or on none, with libraries built for the same profile. Ranks with
  mismatched settings fail the startup digest.

### Quality

- W4 projections show roughly `12–13%` output rel_L2 versus the BF16 weights (MXFP8: about `4%`).
- W6 weights are about `1.2%` rel_L2 from MXFP8 (W4: `12.2%`, see [turbo-w6a8.md](turbo-w6a8.md)).
- Run your own quality gate (KLD / `speedbench --quality-guard`) before you rely on any profile.
- `build/test_turbo_nvfp4` and `build/test_turbo_w6a8` report the component speed, accuracy and exactness checks.

---

## Foveated-EDV MoE (`--turbo` only)

**In short:** when one stream verifies a tree of draft tokens, the draft rows skip the experts that matter least.
This cuts weight reads, but the draft rows become approximate.

### The cap

- In a `C=1` speculative tree verify (`2..16` rows), each MoE layer streams at most `KIMI_TURBO_EDV_MAX_U` unique
  routed experts.
- Set it at build time: `make EXTRA_CXXFLAGS=-DKIMI_TURBO_EDV_MAX_U=<n>`. Default `36`, `0` = off, otherwise `31..255`
  (a compile-time check). It is not an env var.
- The lower bound exists because row 0's `16` experts plus one pinned pick per draft row must fit.

### Which experts are kept

1. **Row 0** (the committed root) keeps its full top-16 and is bit-identical to the unfiltered engine.
2. **Every draft row** keeps its largest-gate pick: the valid slot with the largest finite positive gate, smallest
   slot on ties. Router order is by biased score, so slot 0 is not always that pick.
3. **The rest** of the draft-row union is ranked by `EDV(e) = sum_r path_prob[r] * gate[r][e]` (ties by expert id)
   until the cap is reached.

After the cut:

- Each draft row keeps every pick whose expert survived and drops the others.
- Kept gates are rescaled to the original row sum as `(g / kept_sum) * orig_sum`. Build with
  `make EXTRA_CXXFLAGS=-DKIMI_TURBO_EDV_RENORM=0` to keep them at their router values instead (default `1`; the value
  must be `0` or `1`, anything else fails the build).
- NaN, `±Inf` and negative gates count as `0` and are written back as `0`. A zero or non-finite sum leaves the gates
  unscaled.

### Where it runs

- Inside the MoE dispatch kernel: no extra launch, no collective.
- Integer and fixed-order float math, so all ranks pick the same set from the rank-identical tree.
- **Unchanged:** `M=1` decode, prefill, micro-prefill, `C>1` batches and non-`--turbo` builds of the dispatch
  (bit-identical SASS for the default kernel).

### Verify horizon

With the filter on, the `C=1` horizon uses `spec_horizon_turbo_edv_policy()`. It prices extra rows at the `--turbo`
cost (`75.3 ms` at `M=6` plus `4.05 ms` per row, fitted on the `v1.3.0 --turbo` `quick` run) instead of the default
`94.6 ms` / `7.0 ms`. It scales the early-exit, path-entry and extension-floor survival gates by the same ratio
(`0.727`).

- It never verifies fewer rows than the default policy (`0` of `200,000` random trees in `test_spec_horizon_host`).
- It still stops at `M=12` and at the remaining context / `max_tokens`. The DSpark builder already drafts up to `12`
  nodes.
- Extra rows are not free: with the cap the MoE grows only `+0.05 ms` per row, but attention, KDA, dense GEMMs and
  collectives still cost about `4 ms` per row.

### Why it is lossy, and how that is contained

- Accepted draft tokens and the bonus token come from filtered rows.
- The cap is therefore part of the startup digest (`sched_ready` bits `3..10`) and the NVMe prefix-cache fingerprint
  when `--turbo` is on.
- Once a request commits a filtered draft row (`num_accepted > 1` on an EDV-armed verify), its later KV pages and KDA
  checkpoints are neither published to the RAM prefix cache nor spilled to NVMe
  (`sched_v7_seq_disable_prefix_publish`). No other request can reuse state derived from that draft tree.
- Blocks the request registered earlier stay valid.
- The mark survives `C=1` / `C>1` transitions and clears only when the sequence slot is released
  (`sched/test_sched_v7` Test 7).

### Numbers

Component test (`build/test_edv_moe rank2.kimi`, `M=6`, synthetic sigmoid top-16 routing with `U ≈ 55.5`,
`path_prob = 0.75^r`):

| Cap | Cold-L2 MoE time per layer | Per step over 92 layers (rank-local) |
|---|---|---|
| off | `277.3 µs` | `25.5 ms` |
| `32` | `185.4 µs` | `17.1 ms` |
| `36` (default) | `195.3 µs` | |

At cap `32`, draft-row MoE output rel_L2 versus full top-16 is `0.16` (row 1) to `0.50–0.71` (rows 2..5).

Official 6× Spark `--turbo` run (`v1.4.0`, profile `2` + cap `36` + `RENORM=1` + wide W4 + BF16-wire `c_ms`, `results/kimi_fast_v140_turbo_*.json`):

- `41.02 tok/s` `speedbench quick` median (`67.13 ms`/step, `30/30` guard, `474.6 ms` TTFT); `RENORM=1` outperformed `RENORM=0` A/B (`41.02` vs `40.50 tok/s`, `2.789` vs `2.741` tok/step, both `30/30` guard).
- Steady state `C=1`: `41.3 tok/s` (`63.1 ms`/step); `C=16`: `97.7 tok/s` (`342.4 ms`/step); mixed load `C=16`: `72.30 tok/s`.
- Previous `v1.3.0 --turbo` (`4621a66`): `35.23 tok/s` `quick` median (`73.08 ms`/step), `39.9 tok/s` steady `C=1`.

Verify-width sweep (`build/test_edv_moe rank2.kimi`, `6` real layers, `16` contexts, cold-L2 MoE per layer):

| Rows | Full top-16 | Cap `36` | Cap `36` draft-row rel_L2 (renorm → off) |
|---|---|---|---|
| `M=6` | `280.4 µs` | `195.4 µs` | `0.504 → 0.402` |
| `M=8` | `324.5 µs` | `196.4 µs` | `0.590 → 0.459` |
| `M=10` | `363.5 µs` | `197.5 µs` | `0.632 → 0.485` |
| `M=12` | `396.1 µs` | `198.6 µs` | `0.666 → 0.505` |

Renormalization does not change latency or the per-row cosine. Row 0 stayed bit-identical in all `2,688` runs. None
of this was measured end-to-end.

---

## Draft-row expert pruning (`--turbo` only)

**In short:** since `v1.6.0`, after the EDV cut each draft row of a one-stream verify step also drops the experts with
the smallest router weights. How much it keeps adapts to how well the drafter is doing on that sequence. Row `0` stays
exact, and rows at control tokens keep every expert. The idea of pruning experts on draft rows is Neon's.

### What a draft row keeps

- **Which rows.** Draft rows of a `C=1` tree verify on MoE layers `9..84` (`KIMI_TURBO_DECODE_DYNK`, default `1`).
  Row `0`, the committed token, keeps its full top-16.
- **Which experts.** After the EDV cut, a draft row keeps its top `4` or top `8` picks when they hold the level's
  share of its remaining gate mass, otherwise all of them. The kept picks bound the union of experts the step loads,
  and draft rows can reuse any expert in that union (policy `3`, "union-aware"); row `0`'s experts rank first. Ties
  break by expert ID and slot, identically on every rank.
- **The share.** Six levels: `85`, `80`, `75`, `70`, `65` and `60%`. Each sequence starts at `75%`. After each
  successful speculative commit, a moving average of the number of accepted draft tokens (the bonus token excluded;
  half-life `8` steps) picks the level: below `1.45` accepted tokens `85%`, then `80%` up to `1.80`, `75%` up to
  `2.18`, `70%` up to `2.57`, `65%` up to `2.95`, and `60%` above, with `±0.08` hysteresis. Children of the root use
  the sequence's level; deeper rows use the next lower one, down to `60%`. In batched steps each tree uses its own
  sequence's level.
- **Fixed share.** `-DKIMI_TURBO_DECODE_DYNK_FIXED_LEVEL=0..5` fixes `85` to `60%` at every depth (`-1`, adaptive, is
  the default; the older `-DKIMI_TURBO_DECODE_DYNK_PCT=75` still works). `-DKIMI_TURBO_DECODE_DYNK=0` turns the pruning
  off.

### The special-token guard

`KIMI_TURBO_EDV_SPECIAL_GUARD` (default `1`) keeps the full top-16 experts and their gates for a row whose input is a
tokenizer control token (for example the end-of-thinking marker) and for its direct children, under both EDV and the
expert pruning. These rows decide what follows a mode switch in the output, such as the first answer token after
thinking. Without the guard, a fixed `80%` share gave one empty answer after the end-of-thinking token in the
`30`-question quality check; with it, every setting passed `30/30`. All ranks agree on the bitmap of control-token
IDs at startup, so `--turbo` needs those IDs at init (`kimi_fast_init_edv_special`, which `kimi-serve` calls).

### Agreement, cache and counters

- The pruning policy, mode and guard are `switch_flags` bits `16..26` of the startup digest. Under `--turbo` the ranks
  also exchange the tuning record (levels, breakpoints, hysteresis, start level) after the digest
  ([v151-switches.md](v151-switches.md)).
- The effective bits enter the `--turbo` NVMe fingerprint, so `--turbo` entries of other settings are not read. As
  with EDV, a request that commits a filtered draft row stops publishing to the prefix cache.
- Rank 0 logs the committed sequence-steps per level at boot, release and shutdown, and `/metrics` exports them as
  `kimi_fast:dynk_sequence_steps_total{pct="75"}` and so on.
- Without `--turbo` the default-mode decode path and outputs are unchanged.

### Measured

RealMark lane 1 in `--turbo`, guard on: off `972.9` points (`472.2 s`); fixed `80 / 75 / 70 / 60%`
`971.4 / 979.6 / 981.7 / 982.0`; adaptive `993.5` (`460.2 s`), `992.1` (`460.9 s`) on the release candidate and
`985.3` (`464.9 s`) on `af23458`. Quality
check `30/30` at every setting. Full table: [benchmarks.md](notes/benchmarks-history.md#v160-results).

---

## Wide verification (17 to 64 rows)

**In short:** a verify step with more than 16 rows reads each weight once for all rows instead of once per 16-row
tile.

### How a wide step works

- Each dense, shared-expert and LM-head weight is read once per layer.
- Each routed expert is streamed once per group of up to 8 picking rows.
- Dense projections and the LM head apply each weight tile to every 16-row activation tile in the same CTA.
- Routed MoE groups all rows' top-16 picks in one table. With `KIMI_WIDE_DECODE_FAST` (on by default since
  `v1.5.2`), one launch builds the groups and applies the Pre-WHT, and the experts run in the factored Pre-/Post-WHT
  forms of the narrow path, so each row gets the same arithmetic as in a step of up to 16 rows. Small dense segments
  run a single-pass Z2B kernel. Wide steps at one stream and wide batched steps use this path, including mixed steps
  with decode and prefill rows, which used to fall back to the prefill kernels.
- `KIMI_WIDE_DECODE_FAST` was off in `v1.5.1` because the steady-state probe showed fewer tokens per step at 2
  streams. That drop came from one prompt of the probe's old two-prompt set; in `v1.5.2`, `speedbench load` gained
  `+1.6%` to `+11.3%` total tok/s at 1 to 16 streams ([benchmarks.md](notes/benchmarks-history.md#v152-results)).
- The shared expert MLP applies each weight tile to every 8-row group.
- The `down_proj` / router and `up_proj` all-gathers run once per layer for all rows.
- The attention and dense-FFN BF16 all-reduce runs once up to 50 rows and as two balanced pieces above that.
- The routed FP32 all-reduce also runs once up to 50 rows (one decode slot) and in balanced pieces above that. The
  `--turbo` BF16-wire version takes balanced pieces of at most 16 rows.
- The shared-expert column reduce stages all six owner slices, so one call takes 25 rows: `B=48` runs as `2 × 24`.
- On the GPU-control path `c_ms` uses up to 16 CTAs and `c_attn` up to 12. Every output byte is independent of the
  piece split and the grid size.
- One exception to row-for-row equality with narrow steps: a step runs DSA when committed + rows > 2048. A row whose
  candidates all fit the 2048-key list (committed + row + 1 <= 2048) then reads its keys in score order in a DSA step
  and in position order in a step without DSA. Within about 64 tokens below 2048 such a row gets other bits in a
  wide step than in narrow steps (and in narrow steps of 16 rows than of one row).

### Who uses how many rows

The C batch API supports up to 64 target rows per step.

| Streams | Rows per step | Path |
|---|---|---|
| `C=1` | `B=17..64` on an observed copy continuation (wide copy), once the committed text has followed the copy's source for `16` tokens | wide single-read, through the page, context and generation limits |
| `C=2..8` | up to 16 in total, up to eight per stream (draft rows waterfilled) | graphed decode path |
| `C=9..16` | three per stream (`B <= 48`) | wide single-read |

- At `C=8`, four rows per stream measured `71.03 tok/s`, against `80.54 tok/s` at `B=16`.
- Each logprob-enabled stream contributes a single target row to a mixed batch.
- At `C=2..16` each stream's drafted rows also hold its own SAM / skeleton-SAM continuation where it scores higher
  than the DSpark rows it replaces (the `C=1` fusion, at the rows the waterfill allotted, never more). Every scheduler
  sequence owns that index (`spec_boost/seq_sam.hpp`, committed tokens only); the `C=1` path uses the same one, so
  a return to `C=1` appends only the tokens committed since, instead of re-ingesting the whole history.
  `make EXTRA_CXXFLAGS=-DKIMI_BATCH_SAM_DRAFT=0` restores DSpark-only batched rows and the rebuilt `C=1` session
  (speed A/B only; the builds differ in StartupDigest `opt_flags` bit 10 and do not boot together).
- The frontend loads `kimi_fast_batch_step_wide` when available. C callers using it supply a 48-token tail per result
  in addition to the 16 inline tokens. Since `v1.6.0` it uses `kimi_fast_batch_step_wide_stops`, which also takes the
  request's stop token IDs, so a wide step commits nothing past a stop (`v1.5.2` and earlier could commit KV and KDA
  state past a stop token inside a wide step).

### Adaptive wide-copy bets

**What a bet is.** When the output copies earlier text, the engine can verify a long stretch of the copy in one wide
step of up to `64` rows. That step is a bet: if the model leaves the copy early, the rows after that point were
computed for nothing. `v1.5.2` always bet the full legal width (limited by the page, the context and `max_tokens`),
but above about `20K` tokens of context such bets rarely keep more than about `31` tokens.

**The policy** (`KIMI_WIDE_COPY_ADAPTIVE`, default on since `v1.6.0`, `spec_boost/wide_copy_policy.hpp`). For each
sequence the engine estimates how many tokens a bet would keep, from that sequence's recent kept lengths (a survival
estimate blended with priors for the context band), and prices each candidate width (`24`, `32`, `40`, `48` or `64`
rows) with a step-cost table by row count and context band (below `2,048`, below `20,480`, and above). It places the
bet, or the normal narrow verify step, that maximises expected accepted tokens per millisecond. A copy that has been
fully accepted keeps the exact legal width, and after eight narrow steps a full-width bet is tried again so the
estimate can recover.

- **Lossless.** Only the number of rows verified changes; every committed token is the one the full model chooses.
  `speedbench quick` outputs were identical (`30/30`) to the same build without the policy.
- **Override.** `-DKIMI_WIDE_COPY_FIXED_CAP=32` or `64` bets the available width up to that cap (A/B builds);
  `-DKIMI_WIDE_COPY_ADAPTIVE=0` restores the full-width bet.
- **Agreement.** Every rank must choose the same bet, so the policy adds `104` to the scheduler decision-policy
  revision (`108` / `112` with a fixed cap of `32` / `64`) and puts the policy and a hash of its tables in
  StartupDigest `sam_bypass` ([v151-switches.md](v151-switches.md)). The NVMe fingerprint does not change.
- **Counters.** `/metrics` exports `kimi_fast:wide_copy_bets_total{rows="..."}` and
  `kimi_fast:wide_copy_kept_tokens_total{rows="..."}` by bet size (`kimi_fast_wide_copy_histogram`).
- **Measured.** RealMark lane 1, default mode: `979.1` points, `36.3 tok/s`, `468.5 s` on the release build, against
  `952.9` / `34.2` / `484.4 s` on the same build without the policy (`af23458`) and `948.2` / `34.3` / `487.3 s` on
  `v1.5.2`. The copy task was unchanged (`103.2` / `108.2 tok/s` at one stream). The policy was found by replaying
  recorded step logs.

### Testing it on GB10

With the model and draft paths configured, build the test binaries on the target architecture. The compiler prints
per-kernel spill counts with the existing build flags.

```bash
set -o pipefail
make -B -j4 all build/test_v8_batch 2>&1 | tee /tmp/wide-verify-build.log
make -j4 test-unit-build 2>&1 | tee -a /tmp/wide-verify-build.log
./spec_boost/test_wide_copy
./sched/test_sched_v7
./build/test_wide_single_read
KIMI_FAST_LAYERS=4 ./build/test_v8_batch --wide
KIMI_FAST_LAYERS=4 compute-sanitizer --tool memcheck --error-exitcode 1 ./build/test_v8_batch --wide
```

**The single-rank model test** seeds the SAM corpus from one-row greedy predictions.

- It checks full acceptance, early rejection and next-step state at `B=24/32/48/64`.
- It compares all local BF16 vocabulary logits on the matching chains.
- It checks peak verify rows and output tokens at `C=4/6/8/16`.
- For a separate six-rank comparison against the base revision, use the same model, prompts and serving settings.

**`test_wide_single_read`** needs no model files.

- It compares the wide kernels bit for bit with the 16-row tiles they replace, at 17 to 64 rows: dense MXFP8
  projections (all three dispatch shapes, both weight layouts), routed MoE grouping, partials and folded sums, and
  the shared expert MLP.
- The routed MoE cases include one expert picked by 9, 16, 24, 32 or 64 rows of a step.
- It also prints the expert group count with and without wide grouping, and the number of distinct experts.

---

## CompactExpertScales MoE layout

**In short:** an optional `pack_v6` layout that drops the redundant per-column scales of the routed experts. It saves
`1.631 GiB` per rank and changes no output bit. How to make one:
[running.md](running.md#optional-compactexpertscales-packs).

### The layout

- `gate_su`, `up_su` and `down_sv` equal one value per 128-column block times a sign pattern shared by the layer.
  This holds bitwise on all `92` layers; it is the same factorization the Pre/Post-WHT paths already verify.
- A compact expert keeps its trellis codes, the `28 × 3` block values and the per-column `gate_sv` / `up_sv` /
  `down_su` (a `3,328 B` record): `1,035,520 B` instead of `1,056,768 B`.
- Each layer adds a `4 KiB` sign table. Every MoE layer shrinks by `19,034,112 B`.
- The flag is `PACK_V6_FLAG_COMPACT_EXPERT_SCALES`; the layout code is in `include/kimi_moe_compact_scales.h`.

### Kernels

- Every kernel that reads an expert blob has a `COMPACT` instantiation, chosen by `LoadedLayer::moe_layout`: decode
  FC1, Down and magnitude extract, prefill v7 FC1, Down and sign meta, and the v5 `prefill_full` fallback.
- They rebuild the exact F16 values from the block value and the sign table. The full-layout instantiations keep
  their code.
- The decode FC1 stages the mask and block values in shared memory, so the `56`-register kernel does not spill.

### Safety

- The bridge checks the stride, the tensor layout, `256 B` alignment, the sign-table magic and the mask rules before
  it binds a compact tensor, and refuses the pack otherwise. A corrupted pack fails its section checksum.
- The startup digest and the `KIMIV807` NVMe cache key are unchanged because the results are identical.

---

## `v1.4.0` lossless runtime paths

Four lossless mechanisms added in `v1.4.0` (all active by default, zero new `KIMI_*` env vars, bit-exact target outputs):

- **GB10 display carve-out arenas (`src/gb10_carveout.cpp`, `src/z2b_boot.cu`):** on headless GB10 nodes, Z2B dense
  decode arenas allocate up to `1968 MiB` per rank from the unused GB10 display carve-out via RM VMM import, returning
  `~11.2 GiB` cluster-wide to system `MemAvailable` (`7.80–8.28 GiB`/node free post-boot in default mode). Falls back
  cleanly to `cudaMalloc` on non-GB10 hosts or when the carve-out is unavailable.
- **Programmatic Dependent Launch (`include/kimi_ptx.cuh`, `sm_121a` PDL):** `griddepcontrol` (`pdl_wait` /
  `pdl_launch_dependents`) overlaps back-to-back kernels across `M <= 16` graphed decode chains (`launch_pdl_if`).
  Wide eager verify kernels (`M = 17..64`, tiled Z2B and multi-tile MXFP8) compile PDL out and use plain launches so
  `C=16` (`B=48`) carries zero PDL overhead.
- **HBM `comm_v5` control and credit path (`comm/comm_decode_v5.cu`, `comm/comm_proxy_v5.cpp`):** decode
  `work_tail` and slot credit rings move to GPU HBM with formal PTX acquire/release chains, trimming sys-scope wait
  overhead alongside wider `c_ms` (`16` CTAs, up to `50` rows/call), `c_attn` (`12` CTAs), and `c_aux` (`25` rows/call)
  collectives and per-node priority captured graphs (`cudaGraphInstantiateFlagUseNodePriority`).
- **DSpark Top-2 margin + 6-param Newton-IRLS (`dspark_tree/dspark_margin_irls.cpp`):** extracts the drafter's Top-2
  logit margin and fits an online commit-gated 6-parameter damped Newton-IRLS acceptance model to calibrate the adaptive
  `C=1` verify horizon without changing target verification exactness. Since `v1.5.0` each sequence owns its
  estimator ([Per-sequence drafter state](#per-sequence-drafter-state)).
- `build/test_compact_expert_scales rank5.kimi`: `5303` checks, `0` failures, covering decode at `M = 1, 6, 16`, wide
  verify, prefill v7 including both fail-closed fallbacks, and v5 `prefill_full`. Its synthetic part runs in
  `make test-unit`.

---

## Verify-horizon cost model

**In short:** the `C=1` verify horizon (`spec_boost/spec_horizon.hpp`) chooses how many rows of the draft tree the
target verifies by maximizing modeled tokens per millisecond. The cost model is a build setting.

- The modeled step time for `m` rows is `step_ms + (launch_rows(m) - launch_rows(6)) * row_ms`, where `launch_rows`
  rounds up to the static graph buckets `{1, 4, 6, 8, 10, 12, 16}` below `2,048` tokens of context and is the
  exact row count above.
- Defaults: `step_ms = 94.6`, `row_ms = 7.0` (the step at six rows and the cost of each further row, carried over from
  `v1.2.0`), with the early-exit, path-entry and extension-floor survival gates `0.12` / `0.35` / `0.22`. `--turbo`
  with Foveated-EDV uses its own pair, `75.3` / `4.05 ms` ([Verify horizon](#verify-horizon)).
- The four constants are build flags for experiments (`make EXTRA_CXXFLAGS="-DKIMI_HORIZON_STEP_MS=...
  -DKIMI_HORIZON_ROW_MS=..."`, and `KIMI_HORIZON_TURBO_STEP_MS` / `_ROW_MS`). With another pair the survival gates
  scale by the ratio of its `row_ms / step_ms` to `7.0 / 94.6`.
- Only the set of verified draft rows changes with the cost model; the target verifies every row it is given.
- The exact bit patterns of the four constants are part of the startup agreement, so builds with different values
  refuse to start together, and the rejecting rank names `horizon_step_ms_bits` and `horizon_row_ms_bits`
  ([Startup agreement](#startup-agreement)).
- `spec_boost/test_spec_horizon_host` pins the default model's decision table and checks that only the ratio
  `row_ms / step_ms` matters; `make test-host-horizon-variant` builds the host tests with another pair.
  `./test_spec_horizon_host --table STEP_MS ROW_MS` prints how another pair would change the choices.

---

## Default build switches

The top-level Makefile combines two sets of build settings in `v1.8.0`.

- The table below describes the switches from `kimi_switches.mk` and the IRLS setting.
  The final row covers `KIMI_PREFILL_COMM_OPT`, which is on since `v1.7.0`.
- For a standard prefill build, a plain `make` passes `KIMI_180_DEFAULTS` from the top-level Makefile.
  It holds one flag from `v1.7.0`, `KIMI_AST_KDA_REUSE` (the KDA prefill scratch reuse), and 14 flags added in `v1.8.0`.
  The other 23 flags of the `v1.7.0` profile are no longer switches. Their code is always built.
  `KIMI_C1_SHORT_UNFUSED`, `KIMI_STATIC_ROW_FUSE` and `KIMI_PREFILL_DSA_THRESH` must stay on: the build stops at `0`.
  `KIMI_PREFILL_V7=0` omits the profile. Passing `EXTRA_CXXFLAGS=` also omits it.
  Source changes such as RAM page binding still apply. Reproducing an older release requires its own tree.

The 14 flags added in `v1.8.0`. Each switch is off in its own header, so `-D<NAME>=0` after the
profile turns it off again. All six ranks must agree on them at startup.

| Flag | Mode | What it does |
|---|---|---|
| `KIMI_L18_FINCH=1` | default | One-stream sharded verify graphs of 1 to 8 exact rows at long context use the FINCH projection kernels (TP6 only) |
| `KIMI_B18_POLICY=3`, `KIMI_B18_C4=1` | default | With four or more greedy decoders, each step has a fixed budget of verify rows, filled with the highest-scored draft rows first (`src/b18_policy.h`). Turbo and smaller batches keep the earlier policy |
| `KIMI_C18_CREDIT=1` | default | The router replica vote on standard sharded TP6 counts only the legacy and wide KDA bytes still to be allocated |
| `KIMI_C18_ARENA=1` | default | The same vote also credits the measured batch arena and the wide decode scratch this build never allocates (at most 124 MiB). Layout and outputs are unchanged |
| `KIMI_T18_RIDES=1` | `--turbo` | Short one-stream steps use a W6 expert Down with programmatic dependent launch and a BF16 router grid |
| `KIMI_TL18=1` | `--turbo` | One-stream long-context steps overlap the MLA projections with DSA scoring and the remote KV gather |
| `KIMI_TM18=1` | `--turbo` | A follow-up of 257 to 1,536 tokens after a cached prefix of at least 2,048 tokens runs as one merged prefill pass when its checks pass. Otherwise it falls back to the earlier plan |
| `KIMI_P18_ROUTER=1`, `KIMI_P18_SHARED=1`, `KIMI_P18_SHARED_CAP=92` | `--turbo` | Prefill replicates the router prefix and shared expert weights, with a page-bounded shared prefix when memory is short ([details](notes/p18_shared.md)) |
| `KIMI_MC18=1` | `--turbo` | Full prefill replicas can also use the cacheable GB10 reserve and budgeted host memory |
| `KIMI_P18_FP8=9` | `--turbo` | The FP8 expert prefill converts compressed weights to E4M3 directly and fuses the activation preparation ([details](notes/p18.md)) |
| `KIMI_KDA18=1` | `--turbo` | The FP16 KDA prefill reuses chunk-local scratch memory |

Other switches from the 1.8 cycle stay off and are described in [1.8 build switches and experiments](notes/integration-1.8.md).

The [switch reference](v151-switches.md) covers the earlier startup and cache settings.

| Switch | Default (`1`) | Same bytes as `0` | Agreed by |
|---|---|---|---|
| `KIMI_MLA_SMEM_PITCH17` | MLA attention stages the key latent at a padded `20`-float pitch (`include/kimi_mla_smem.cuh`) | yes | — |
| `KIMI_MLA_KEY_TILES` | MLA attention stages `16` keys per barrier pair with double-buffered `cp.async`, only for 16-byte aligned key rows (`include/kimi_mla_key_tiles.cuh`) | yes | — |
| `KIMI_DSA_KEY_REGS`, `KIMI_DSA_SCORE_TREE` | strided DSA scorer: keys in registers, `64` keys per step with each reduction node added once (`ctx/dsa_indexer.cu`) | yes | — |
| `KIMI_UNION_BITMAP` | long-context key union by bitmap and popcount compaction, `+2.2 MB` per rank; falls back to the sorted union if the bitmap cannot be allocated (`src/uu_bitmap.h`) | yes | readiness vote on setup failure |
| `KIMI_KDA_LINEAR_FAST` | a linear-chain verify tree gets its KDA op list from one warp vote (`include/kimi_kda_tree_dfs.cuh`) | yes | — |
| `KIMI_KDA_DECODE_OPT` | `256`-thread split-chain decode KDA and commit log (`include/kimi_kda_tree_dfs_opt.cuh`) | yes | — |
| `KIMI_PREFILL_KDA_SMEM_OPT` | prefill KDA intra-chunk kernel in `48 KiB`, two blocks per SM (`prefill/kda_wy_v7.cu`) | yes | — |
| `KIMI_DSPARK_KV_ONE_CALL`, `KIMI_DSPARK_GQA_TILED`, `KIMI_DSPARK_EPILOGUE_FUSED` | drafter step: context K/V in the block's projection call, tiled window attention, fused residual add and norm (`dspark_tree/dspark_step_variants.h`) | yes | — |
| `KIMI_C1_RESIDUAL_FUSED` | one-stream sharded pass fuses the attention and dense-FFN residual adds into the all-reduce epilogues (`src/c1_residual_fusion.h`) | yes | — |
| `KIMI_C1_SHORT_UNFUSED` | short one-stream FP32 steps (up to `12` rows, `2,048` tokens) fold the top-16 experts before the all-reduce (`include/kimi_kernels.cuh`) | yes | — |
| `KIMI_DSPARK_SHORTLIST_MERGE` | the drafter merges the ranks' sorted shortlists after the all-gather (`include/kimi_dspark_shortlist.h`) | yes | — |
| `KIMI_DSA_GLOBAL_THRESHOLD` | sharded DSA prefill selects in two stages with a certified seed floor (`prefill/dsa_threshold.h`) | yes | readiness vote |
| `KIMI_LONGCTX_CTRL_SLIM` | one-stream sharded DSA sends scores and slots; the KV gather uses at most two rounds and one tail launch (`src/longctx_ctrl.h`) | yes | readiness vote |
| `KIMI_MLA_LOCAL_MIRROR` | each rank keeps a local copy of the committed MLA rows of one sequence of `2,304` to `32,768` tokens (`16,384` without `KIMI_MLA_MIRROR_COMPACT`), so the one-stream pass needs no gather (`src/mla_local_mirror.h`) | yes | `switch_flags` bit `1`; bounds in `mla_mirror_window` |
| `KIMI_IRLS_SHORT_PRIOR`, `DSPARK_WARM_SHORT_PROMPT_TOKENS=16384`, `DSPARK_WARM_MARGIN_SHORT_*` | default mode only: prompts of up to `16,384` tokens start from the short-prompt prior fitted to the k1p5-tuned drafter (`dspark_tree/kimi_dspark_tree.h`) | draft trees change, verified output does not | `dspark_irls_variant` bit `16`, `KIMISP01` record |
| `KIMI_IRLS_FIRST_REFIT=24` | default mode only: the estimator refits first after `24` observed steps, then every `100` | draft trees change, verified output does not | `dspark_irls_variant` bits `0..15` |
| `KIMI_TURBO_MLA_TC`, `KIMI_TURBO_DSA_TC` | `--turbo` only: tensor-core MLA attention; tensor-core DSA scoring up to `65,536` local keys (`include/kimi_turbo_tc.h`) | default mode unchanged | `config_flags` bits `11` / `12`, effective `sched_ready` bits `1` / `16` |
| `KIMI_TURBO_KDA_FP16` | `--turbo` only: single-pass FP16 KDA prefill (`prefill/kda_wy_v7.cuh`) | default mode unchanged | `config_flags` bit `13`, effective `use_prefill_v7` bit `24` |
| `KIMI_TURBO_PREFILL_FP8` | `--turbo` only: FP8 routed-MoE FC1 in prefill (`prefill/moe_prefill_v7.cu`) | default mode unchanged | `config_flags` bits `8..10`, effective `use_prefill_v7` bits `22..23` |
| `KIMI_TURBO_CMS_WIDE`, `KIMI_TURBO_BATCH_EDV` | `--turbo` only: one wide BF16-wire `c_ms` call; Foveated-EDV in batched steps | default mode unchanged | `config_flags` bits `5` / `6` with `--turbo` |
| `KIMI_L2_PF_WIDE` | warps that wait in a decode collective prefetch the next attention weights into L2 (up to `8 MiB`, `src/decode_l2_prefetch.h`) | yes | — |
| `KIMI_WIDE_DECODE_FAST` | verify steps of `17..64` rows run the decode kernels with the narrow path's per-row arithmetic ([wide steps](#how-a-wide-step-works)) | no: rows of wide steps change | `use_prefill_v7` bit `4` (NVMe key) |
| `KIMI_PREFILL_SKIP_PLACEHOLDER_ROWS` | the replicated-router prefill gather keeps only each rank's own candidate rows (`comm/router_rows.h`) | yes | `switch_flags` bit `9` |
| `KIMI_PREFILL_KDA_L2` | KDA prefill in `192`-row WY slabs that fit in L2, aligned to the `64`-token chunks (`prefill/kda_wy_v7.cuh`) | yes | — |
| `KIMI_STATIC_ROW_FUSE` | fused decode kernels: the three MLA input norms in one kernel, the AttnRes buffer cleared inside the AttnRes norm kernel (chains `2` and `3`, `include/kimi_kernels.cuh`) | yes | — |
| `KIMI_REPL_HEAD_DEMOTE` | cached replicated head pages of long sequences are demoted when they finish; admission charges strict head owners | cache placement and admission only, no NVMe bit | decision-policy bit `26` |
| `KIMI_PARTIAL_TIP_CACHE` | up to four released partial pages and their KDA state are kept, so a prefix hit can end inside a page | no: other cached prefix state | decision-policy bit `27`, `switch_flags` bit `12` (NVMe key) |
| `KIMI_COALESCE_COLD_PREFIX` | requests that share an uncached prefix capture shared KDA boundaries and retry when the producer's prefill completes | scheduling only, no NVMe bit | decision-policy bit `28` |
| `KIMI_PREFILL_DSA_THRESH` | sharded prefill switches to two-stage DSA above `8,192` tokens and enables shard or slab pruning above `32,768` keys; exact selector `8,192` / `32,768` / `32,768` (`prefill/dsa_dispatch.h`) | yes | `switch_flags` bits `27` / `28`, threshold record |
| `KIMI_TURBO_DECODE_DYNK`, `KIMI_TURBO_EDV_SPECIAL_GUARD` | `--turbo` only: draft rows on layers `9..84` keep the experts that hold a per-sequence adaptive `85..60 %` (start `75 %`) of their post-EDV gate mass (`include/kimi_decode_dynk.h`); rows at and after control tokens stay exact (`src/edv_special.h`) | default mode unchanged | `switch_flags` bit `16`, effective bits `17..26` (NVMe key with `--turbo`), control-token bitmap |
| `KIMI_MLA_MIRROR_COMPACT`, `KIMI_MLA_MIRROR_CAPACITY_TOKENS=32768` | two-tier mirror: Tier 0 (to `16,384` tokens) shares `162 MiB` with the remote-KV row cache and adds `270 MiB` per rank at boot; Tier 1 (to `32,768`) borrows prefill storage or is allocated on demand after a vote of all ranks (`864 MiB`), and decode falls back to the row cache if the vote fails | yes | `switch_flags` bit `29` |
| `KIMI_VISION` | image input built in (`vision/`, `src/vision_serving.h`); it serves images only when `vision.kimi` lies next to the pack of a rank whose memory plan fits the tower (since `v1.7.0` the agreed rank with the most free memory; rank 0 when only it has the file), otherwise the engine stays text-only and rejects images; image pages key the prefix cache by image content and pack checksum | yes for text: text-path device code unchanged, no NVMe bit | `switch_flags` bit `30`, bootstrap magic `KIMICMVA` (`v1.6.0`: `KIMICMV7`), pack and budget gather, tower election and vote at startup |
| `KIMI_WIDE_COPY_ADAPTIVE` | each sequence's wide-copy bet (`24` / `32` / `40` / `48` / `64` rows) is chosen by expected accepted tokens per millisecond against the narrow horizon (`spec_boost/wide_copy_policy.hpp`); `KIMI_WIDE_COPY_FIXED_CAP=32` / `64` fixes the cap for A/B builds | yes: lossless, only the verified row count changes | decision-policy revision `+104`, StartupDigest `sam_bypass` bits `1..2` (outside the NVMe key) |
| `KIMI_PREFILL_COMM_OPT` | prefill wire: replicated and current-chunk pages leave the prefix KV gather, 8-byte winning router records with the first half's send overlapped, slot-aligned ping-pong split, split-half MoE Down reduce-scatter with the second half's routed all-gather overlapped (`comm/prefill_comm_opt.h`); the DSA dispatch above keeps its paths ([v151-switches.md](v151-switches.md)) | yes | `switch_flags` bit `31`, `opt_flags` bit `30` |

With `KIMI_MLA_MIRROR_COMPACT=0` the mirror window is `2,304` to `16,384` tokens (`432 MiB` per rank);
`-DKIMI_MLA_MIRROR_CAPACITY_TOKENS=32768` then extends it to `32,768` tokens for another `432 MiB` per rank (at `32K`
context it cut the step by `3.4 ms`). Both bounds of the window are part of the startup agreement, and the ranks vote
on the memory plan before they allocate the scheduler.

Chain `1` of the fused decode kernels is not built: it was slower on steps of `8` or more
rows. `KIMI_REPL_HEAD_DEMOTE`, `KIMI_PARTIAL_TIP_CACHE` and `KIMI_COALESCE_COLD_PREFIX` defaulted to `0` in `v1.5.2`
([running.md](running.md#release-build-settings)) and default to `1` since the `v1.6.0` prefix-cache fixes.
`kimi-serve` accepts a prefix hit that ends inside a page, which only `KIMI_PARTIAL_TIP_CACHE` produces, and resumes
prefill at that token
([decision policy](v151-switches.md#decision-policy-sched_v7sched_policy_versionh)).

With `--turbo` the estimator keeps the long-prompt prior and the regular refit interval: with the lossy expert filter
on deeper draft rows, the short-prompt prior ended one of `30` quality-guard answers early in `v1.5.1` testing.

The `--turbo` tensor-core defaults live in `include/kimi_turbo_tc.h` because the kernels, their declarations and the
engine's dispatch all read them.

---

## Compact MLA mirror

**In short:** since `v1.6.0` the local MLA mirror (each rank's copy of one sequence's committed MLA rows, which saves
the one-stream pass a network gather) covers `2,304` to `32,768` tokens and reserves less memory at boot than the
`v1.5.2` mirror of `2,304` to `16,384` tokens. The compact mirror and its failure handling are by Neon.

- **Tier 0** (up to `16,384` tokens) shares `162 MiB` with the remote-KV row cache and reserves `270 MiB` per rank at
  boot (`v1.5.2`: `432 MiB`).
- **Tier 1** (up to `32,768` tokens) borrows the prefill arena when no prefill holds it, or allocates `864 MiB` after
  a vote of all ranks that checks physical headroom and the configured RAM ceiling. If the vote fails, decode reads the
  rows through the remote-KV row cache, as it would without the mirror.
- The mirror changes only where the rows are read from: the attention reads the same rows in the same order.
- One-stream step at `32K` context: `81.8 ms` against `85.2 ms` (`v1.5.2`); equal at `64K` and `128K`.
- `KIMI_MLA_MIRROR_COMPACT` is `switch_flags` bit `29`; the window is in `mla_mirror_window` (`0x02000900`).
  `-DKIMI_MLA_MIRROR_COMPACT=0` gives the `v1.5.2` mirror.

### Failure handling

On a fatal step exit, `abort_step` faults the communicator and closes its control sockets before waiting on CUDA. A rank holding an owned Tier 1 then drains its streams, evicts graphs referencing that allocation, frees it and removes its RAM charge. A pre-forward admission refusal agreed by the ranks keeps the channel and allocation available for retry.

| Step boundary | Fatal exits routed to `abort_step`, directly or through ticket completion |
|---|---|
| Step command | Command broadcast, follower header or payload receive, invalid batch size, idle peer disconnect, failed step status, step or follower exception |
| Isolated wide copy | Arena borrow/readiness exchange, failed fallback status, borrowed arena drain, exception during preparation or forward |
| C=1 preparation and restore | Previous mirror flush, sequence lookup, KDA root or tip restore, arena readiness, page restore or invalid page map, reserve/reclaim/scratch failure, local refusal on a vote-free reservation, failed status or capacity exchange |
| Wide batch preparation | Missing scheduler or graphs, arena setup, flush, active-set validation, draft/tap/slot preparation, pending commit wait, reclaim, scheduler fault, token reservation, batch build, empty-plan or admission digest failure |
| Wide graph preparation | Page and sampling row staging, scratch allocation, upload, capture begin/body/end, graph instantiation, plan digest rejection or transport error |
| Mirror and Tier 1 | Invalid window or missing base, borrow vote transport, headroom query, hard CUDA allocation error, allocation vote transport, layer/page validation, fill planning/launch and readiness exchange |
| Forward and commit | Sharded readiness, eager or graph submission, profiled body, sampling and logprobs, stream/communicator/scheduler errors, verify, commit, suffix or mirror append, tap copy, writeback and publication |
| Optional checks | Fatal mirror, remote-KV, decode, residual, collective, shortlist, pipeline, L2, short-pass or overdraft check failures |

The lazy vote starts with the startup reservation for weights, draft storage, scheduler slabs, workspaces, graph executables, pipeline scratch, resident checks, superchunk host maps and the base mirror. The following charges cover separately retained storage.

| Owner | Retained reservation |
|---|---|
| NVMe and near-tail checkpoints | KV and KDA staging capacities shared by spill and restore, spill page IDs, cache handle and directory, index and child tables, queued and in-flight writes |
| Prefill and checks | Replica buffer, persistent DSA bounds, long-context collective reference row and counters, optional overlap probe pinned buffers and host history |
| Engine and scheduler | Follower command buffer, session tokens, result logprobs, page and graph vectors, host staging, profiler tables, scheduler and per-sequence page, token, pin and reclaim storage, retirement and pending-event queues, prefix nodes, sequence SAM contexts and histories |
| Mirror | Full Tier 1 size on successful ownership. Borrowing reuses the prefill arena's existing charge. |

The cold allocation vote checks physical headroom and the configured ceiling. Debug builds verify the running sum and check live buffer capacities against their charges. A single AND reduction distinguishes success, an OOM fallback and a hard error. Every rank discards its temporary on a failed allocation vote. Warm replay skips this accounting and vote.

## Startup agreement

**In short:** at boot every follower receives rank 0's `StartupDigest` (`src/startup_digest.h`) and refuses to serve
unless all `240` bytes are equal. Every build-time or run-time setting that changes which collectives run, their
order, or a decision every rank must take identically is in it as a named field or a fixed bit, never as a hash.

### Layout

| Bytes | Content | In the NVMe fingerprint |
|---|---|---|
| `0..7` | Wire magic `KIMIV819` | replaced by `KIMIV807` |
| `8..135` | The `32` fields of the `KIMIV807` layout, at their old offsets (world size, layers, drafter and SAM settings, sampling, prefill, scheduler and KV settings, decode flags) | yes, canonicalised |
| `136..151` | Horizon cost model: exact IEEE-754 bits of `step_ms`, `row_ms` and the `--turbo` pair | no |
| `152..155` | Scheduler decision-policy version | no |
| `156..163` | Logical per-request context limit and the scheduler's page-table limit per sequence | no |
| `164..167` | Configured switches (`config_flags`) | no |
| `168..191` | Per-layer bitmaps of the decode MoE tables (Pre-WHT FC1, Post-WHT Down) | no |
| `192..227` | Drafter estimator prior: slope, five intercepts, refit interval, prior counts and curvature | no |
| `228..231` | Estimator variant: first-refit step count (bits `0..15`) and the short-prompt prior (bit `16`) | no |
| `232..235` | Build switches (`switch_flags`) | only the bits that change stored state |
| `236..239` | Periodic profiling cadence (`KIMI_FAST_PROFILE_EVERY`, `0` without it) | no |

- The NVMe fingerprint hashes a canonical copy of the first `136` bytes, with decode-only and scheduling-only knobs
  masked, so settings that never change stored prefill state keep existing disk entries valid. The fingerprint inputs
  of the default build and of the build with every default switch off are pinned byte for byte by
  `bench/test_startup_digest_host`. They differ by one bit: the default `v1.5.2` build sets `KIMI_WIDE_DECODE_FAST`
  (`use_prefill_v7` bit `4`), so its key differs from that of the default `v1.5.0` and `v1.5.1` builds and it does not
  read their entries. With `--turbo` the effective bits of the tensor-core and FP16 kernels give other keys.
- A build with the short-prompt prior sends its prior values in a `40`-byte `KIMISP01` record right after the digest,
  compared the same way.
- Every bit added in `v1.5.1`, `v1.5.2` and `v1.6.0`, its switch and whether it enters the NVMe fingerprint:
  [v151-switches.md](v151-switches.md).
- Bits added in `v1.5.0`: `spec_dyn_m` bit `26` (per-sequence estimator), `27` (acquire protocol), `28` (graph-cache
  policy), `29` (`C=1` drafting resumes after a shared step), `30` (boot batch-arena vote), `31` (committed-only SAM
  history); `opt_flags` bit `10` (copy drafting in batched steps); `use_prefill_v7` bit `1` (one pass per follow-up
  turn, set by default); `config_flags` bit `0` (drafter enabled in the configuration), bits `1..3` (remote-KV cache,
  set by default, its check build and positive control), bit `4` with the period in bits `16..31` (the test-only
  forced redo of merged prefill passes). `spec_beam_passes` holds the drafter pass count and the pass-2 band so that every legal
  combination has its own value.
- A failed decode MoE table build fails `init`; it can no longer leave one rank on other expert arithmetic.

### Decision-policy version

`SCHED_V7_DECISION_POLICY_VERSION` (`sched/sched_v7.h`) changes whenever the scheduler or the engine takes a
different decision for the same inputs (eviction, checkpoint reclaim, prefill slices, which verify shapes run), even
when the stored KV and KDA formats are unchanged:

| Version | Change |
|---|---|
| `1` | KDA reclaim spares branch checkpoints on its first pass |
| `2` | Admission that only lacks a KDA root detaches a cache-owned checkpoint instead of evicting KV leaves |
| `3` | A registration whose last block already has a checkpoint detaches none in a full cache |
| `4` | Prefill slice by shortest remaining prompt with aging; a `C=1` prefill returns after every page-aligned chunk |
| `5` | After a prefix-cache hit the copy index holds the cached prefix from the first decode step |
| `6` | The copy index is a pure function of the committed tokens |
| `7` | Wide-copy gate (`KIMI_WIDE_COPY_GATE=1`) |
| `8` | Replicated head pages: admission evicts old all-replicated cache leaves when the replicated pool is short, and a prompt longer than `2,048` tokens takes sharded head pages ([Replicated head pages](#replicated-head-pages)). |
| `9` | The same as `8` with the wide-copy gate off (`KIMI_WIDE_COPY_GATE=0`) |
| `10 / 11` | Restore preparation is agreed before a sharded KV gather. Disk restores pin their RAM ancestors. |
| `12 / 13` | Refused subsets yield to runnable peers. Partial plans can fence and retry before launch. Admission credits reclaimable replicas across the requested head pages. |
| `14 / 15` | Decode reserves KV before launch. Restore votes cover copy completion. Admission credits matching replica leaves until publication. `16 / 17` with `--kv-admission-cap` (ordered allocation quote); never released |
| `18 / 19` | Successful steps omit the final reservation vote; refused plans still agree before retry. `v1.6.0` with the serving switches off; `20 / 21` with `--kv-admission-cap` |
| `118 / 119` | `v1.6.0`: the same with any of `KIMI_REPL_HEAD_DEMOTE`, `KIMI_PARTIAL_TIP_CACHE`, `KIMI_COALESCE_COLD_PREFIX` on (their bits `26..28` added); `120 / 121` with `--kv-admission-cap` |
| `222 / 223` | `v1.6.0` default: `118 / 119` plus `104` for `KIMI_WIDE_COPY_ADAPTIVE` (`108` / `112` with `KIMI_WIDE_COPY_FIXED_CAP=32` / `64`); `224 / 225` with `--kv-admission-cap` |

### When ranks disagree

The rejecting rank prints `Startup config digest MISMATCH vs rank 0, differing fields:` and then one line per field
(array fields per word) with the local and rank-0 values, for example
`horizon_step_ms_bits: local=0x42a93333 (1118384947) r0=0x42bd3333 (1119695667)` when the rejecting rank was built
with `-DKIMI_HORIZON_STEP_MS=84.6` and rank 0 with the default. Rank 0 logs the rejection and every rank stops.

---

## Per-sequence drafter state

**In short:** everything that decides a request's draft trees and verify widths belongs to that request, so a request
that runs alone drafts the same way whatever the server handled before it.

- **Acceptance estimator.** Each sequence owns a Top-2 margin Newton-IRLS estimator, reset to the built-in prior at
  acquire (also after a prefix-cache hit) and fed only by its own verified steps, at `C=1` and in batched steps. The
  prior (slope `0.67`, intercepts `-1.41 / -1.79 / -2.25 / -2.25 / -2.23`, refit every `100` steps) decides the widths
  until the first refit, so a short answer drafts on the prior alone. The prior is part of the startup agreement and
  can be set at build time (`DSPARK_WARM_MARGIN_*`, `DSPARK_IRLS_*`). `-DKIMI_IRLS_PER_SEQ=0` builds the old
  engine-wide estimator for A/B runs. Two opt-in build switches change where a sequence starts and how soon it
  learns: `-DKIMI_IRLS_SHORT_PRIOR=1` starts a sequence whose full prompt (a prefix-cache hit included) has at most
  `2,048` tokens from a short-prompt prior (slope `0.67`, intercepts `-1.30 / -1.20 / -1.18 / -0.95 / -1.71`,
  `DSPARK_WARM_MARGIN_SHORT_*`), chosen once at acquire; `-DKIMI_IRLS_FIRST_REFIT=N` refits first after `N` observed
  steps (and at least `6` observations), then every `100`. Both are part of the startup agreement
  (`dspark_irls_variant`, plus a record with the exact short-prompt prior).
- **Copy index.** Each sequence owns a SAM and a skeleton SAM over its committed tokens only
  (`spec_boost/seq_sam.hpp`, `spec_boost/session_history.hpp`); every query appends the pending root explicitly.
  The skeleton is ingested token by token with rebuilds at absolute positions, so the index is a pure function of the
  committed tokens: a cold run and a run after a prefix-cache hit query identical contents. After a hit the cached
  prefix is ingested on a helper thread while the first prefill pass runs (the history takes every cached token, the
  SAM tables the last `16,384`), and every access to the index waits for that job first. The `C=1` path and batched
  steps use the same index; a return to `C=1` appends only the tokens committed since, at most `512` per step, with
  queries held until the index has caught up.
- **Drafting after a shared step.** A step shared with another request used to drop the `C=1` drafter for the rest of
  the decode. On the first step back the drafter now restarts with an empty context at the committed position and
  refills from the sequence's own accepted taps (`spec_boost/c1_draft_prime.hpp`).
- **Wide-copy gate.** A copy proposal longer than `16` rows becomes one wide `17..64`-row verify step only once the
  committed tail has followed the copy's source for `copy_gate_min_match = 16` tokens (index copies: the text before
  the source; SAM copies: the match length). Until then the step stays narrow and the next step asks again. The gate
  reads the committed tokens only, so it needs no state of its own (`spec_boost/copy_index.hpp`). The batch arena
  wide steps run on is reserved at boot, so whether a copy runs wide does not depend on earlier traffic.
- **What still differs between runs:** the drafter keeps no taps for a cached prefix, so after a prefix-cache hit it
  drafts differently from a cold run of the same prompt; and when the KV pool cannot reserve a full step, the `C=1`
  verify cap is lowered for that step (down to one row). See [quality.md](quality.md#4-reproducibility) for what this
  means for outputs.

---

## Prefill in chunks and the prefill slice

**In short:** no request holds the engine for a whole long prompt, and the fresh tokens of a follow-up turn run as one
forward pass.

- **A lone prefill yields.** The single-sequence prefill (`exec_batch_c1_fast_prefill`) returns to the scheduler after
  every chunk that ends on a page boundary, with the sequence still prefilling. The chunk plan is a pure function of
  the position, the prompt length and the engine's chunk bounds (`sched/prefill_plan.h`), so an undisturbed prompt
  runs exactly the chunks, kernels and prefix-cache publication points it ran before. Each call ends with one status
  exchange after writeback and finalize on every rank.
- **The working-state stamp.** Between two calls the single-sequence working state (KDA and conv scratch, context
  pools, the `C=1` drafter context and SAM session, pending drafter taps) still holds what the sequence's own chunks
  left. Every function that writes that state first moves a stamp (`c1_work_gen`); a paused prefill continues without
  a restore only when the stamp is the one it left. These writers run in lockstep, so the decision is the same on
  every rank. A start inside a page (after another path advanced the sequence by a few tokens) ends its chunk at a page
  boundary, so every completed block is still published.
- **The slice rule.** With several sequences prefilling, one at a time gets a slice (one chunk of its prompt) with
  decode steps of the others in between. The choice is a pure function (`sched/prefill_pick.h`): a sequence that
  has watched `8` slices go to others is overdue and the one that waited longest goes first; otherwise the one with the
  fewest remaining prompt tokens goes first; ties go to the lower sequence id. The caller's order does not matter. A
  candidate refused before the forward pass (no pages or KDA root) is skipped for this step and ranks last for the
  next `8` served slices.
- Measured on six ranks: a cold `2.9K`-token prompt sent `20 s` into a cold `92K`-token prefill got its first token
  after `12.4 s`; a request sent right after a client abandoned a cold `92K`-token prefill started within `3.8 s`; a
  `/health_generate` probe during the long prefill answered `200` in `9.2 s`.

### One pass per follow-up turn

The chunk plan ends a pass wherever a KDA checkpoint is needed, so a follow-up turn behind a prefix-cache hit ran as
two or three passes (the page-aligned body, for prompts of `32K` tokens or more a separate page before the last one,
and the tail). A pass of fewer than about `320` tokens costs about one full read of the expert weights. By default
(`KIMI_PREFILL_ONE_PASS=1`) those chunks run as one forward pass (`sched_v7_c1_prefill_pass`).

- **When it applies.** Only a single-sequence prefill on the sharded path (prefill_v7, not `--turbo`), and only once
  the rest of the prompt fits in one chunk. The pass must start at or above `2,048` tokens (below that rows attend
  densely), end within the sharded workspace's selected-key capacity, and not cross the switch from one-stage to
  two-stage sharded attention, so every chunk it replaces would have taken the same attention path. It carries at most
  `3` interior checkpoints, each on a page boundary. After one redo in a run, the rest of that run takes the chunk
  plan. Everywhere else the pass is the plan's chunk.
- **Checkpoints inside the pass.** Where a chunk of the plan would have ended, the KDA kernel ends a slab, copies the
  recurrent state and conv history into a checkpoint slot, and the completed blocks up to that point are registered
  with that slot, so the checkpoint positions and the registered blocks are those of the chunk plan. The kernel keeps
  FP32 state across a slab end, so the split changes no bits.
- **Agreed before the forward.** The merge is taken only if the scheduler can hold the extra checkpoint slots and pages
  without evicting or rejecting anything; otherwise the pass is the plan's chunk. Whether each rank took the merge
  rides on the existing prepare vote, and a rank that merged alone shrinks back to the plan's chunk.
- **Checked after the forward.** Each MoE layer records in a trace whether its chunk-wide fallback fired, and each MLA
  layer whether it took a row-coupled path. All ranks then vote once on the forward's status and on whether the pass
  stayed row-local. Nothing of the pass is published before that vote.
- **The redo.** If any rank saw a row-coupled event, every rank redoes the pass with the chunk plan from its start,
  so every state that is published is the one the chunk plan publishes:
  - the KDA state and conv history are restored from the root slot (copied there before the forward);
  - the checkpoint slots and the pages past the plan's first chunk are released in reverse allocation order, so the
    pools are exactly as the chunk plan's first pass leaves them;
  - the logprobs of the discarded head are cleared (the chunk plan's last pass makes its own);
  - the drafter keeps its window: the chunk plan's passes ingest the same tap positions again, and only the last row
    the merged pass held back for the first draft step is dropped.
- **Startup agreement.** The setting changes which forward passes and votes run, so it is `use_prefill_v7` bit `1` of
  the startup digest, set in the default build; builds with and without it refuse to start together. The NVMe
  fingerprint masks the bit, because the published states are the chunk plan's. `-DKIMI_PREFILL_ONE_PASS=0` builds
  the chunk plan for every pass.
- **Test switch.** `-DKIMI_PREFILL_ONE_PASS_FORCE_REDO=N` (test builds only) treats every `N`-th merged pass as
  row-coupled on every rank, so the redo can be compared with the chunk plan on real traffic; rank 0 logs each forced
  redo (`[one-pass] forced redo`) and the total at shutdown. It is `config_flags` bit `4`, with the period in bits
  `16..31`.
- Measured on six ranks, same build with the switch on and off, one request at a time, time to first token after a
  cache hit: `31K` cached with `381` / `1,015` / `2,117` / `4,123` fresh tokens `1.30 / 2.05 / 3.53 / 5.50 s` with the
  chunk plan, `0.91 / 1.62 / 2.78 / 5.16 s` with one pass; `78K` cached with `522` / `1,116` / `2,218` / `4,224` fresh
  tokens `2.10 / 2.97 / 4.24 / 6.54 s` against `1.30 / 2.00 / 3.31 / 6.08 s`. Below about `200` fresh tokens nothing
  changes. A `28`-request follow-up workload gave identical text and `cached_tokens` on `28/28` requests with the switch
  on and off.

---

## Prefill DSA thresholds

**In short:** since `v1.6.0` sharded prefill chooses between its exact DSA selection paths at other prompt lengths.
The selected keys are the same; cold prefill of `14K–58K`-token prompts is `2.0–4.2%` faster. The diagnosis of the
old thresholds is Neon's.

- **What DSA does.** Each of the model's `24` sparse-attention (DSA) layers scores all earlier tokens with a small
  indexer and attends only to the top `2,048`. In sharded prefill every rank scores the keys it holds.
- **The paths.** One-stage selection scores every key and selects once. Two-stage selection first finds a certified
  threshold from a seed set, then selects in one filtered pass. Shard and slab pruning skip whole pages whose score
  bound lies below the threshold. All of them return the exact top `2,048`.
- **The thresholds** (`KIMI_PREFILL_DSA_THRESH`, default `1`, `prefill/dsa_dispatch.h`; strict, length > cutoff):

  | | `v1.5.2` | `v1.6.0` |
  |---|---:|---:|
  | Two-stage selection from | `16,384` tokens | `8,192` tokens |
  | Shard pruning from | `8,192` keys | `32,768` keys |
  | Slab pruning from | `8,192` keys | `32,768` keys |

- **Agreement.** Every rank must take the same path, so the build is `switch_flags` bit `27` and the ranks exchange a
  `16`-byte record of the three cutoffs and the check mode after the digest; bit `28` agrees the sharded prefill
  workspace geometry after the memory reservation. Neither enters the NVMe fingerprint.
- **Fixed with it.** A page bound that was not finite (it needs scores around `2^80`) could prune a page; such bounds
  now never prune. This defect was in `v1.5.2` and earlier.
- **Measured** (one cold prompt each, `v1.6.0` against a build equivalent to `v1.5.2`, same harness):
  `13.8K / 18K / 53.9K / 57.9K` tokens `927.1 / 934.6 / 920.1 / 916.7` against `898.5 / 897.0 / 901.0 / 899.0 tok/s`;
  `32K` `936.7` on the release build (`941.0` on `af23458`, `936.9` on `b3254c3`) against `917.2 tok/s` (`v1.5.2`
  release run).
- **Tests.** `test_prefill_v7` test `26` checks the dispatch on one GPU; `-DKIMI_PREFILL_DSA_THRESH_CHECK=1` builds a
  check mode. `-DKIMI_PREFILL_DSA_THRESH=0` restores the `v1.5.2` thresholds.

---

## Remote-KV row cache

**In short:** on the long-context single-sequence path each rank keeps the KV rows it gathered from other ranks in
the previous step and fetches only the rows it does not have yet (`src/remote_kv_cache.h`). Outputs are
bit-identical; steps are shorter.

### What is cached

- Above `2,048` tokens of context a `C=1` step runs the sharded pass: for each of the `24` sparse-attention (MLA)
  layers, the verify rows select committed keys, and the union of those keys is gathered from the ranks that own their
  KV rows (`576` BF16 values, `1,152 B` per row).
- Each rank keeps the rows it gathered in a fixed pool of `6,144` rows per layer. A row stays in the slot it was
  gathered into until it leaves the cache. A step keeps the rows its union still selects, gathers only the missing
  ones into free slots, and the attention reads every row of the union in the same order through a remap.
- A union larger than the pool takes the old path for that layer (the whole union is gathered) and empties the
  layer's cache.

### Why it helps

Consecutive steps select mostly the same rows. On `1,764` steps at `2.3K..64K` context, `79%` of a step's union was
already in the previous step's union. Counted the way the gather sends it (rounds padded to the busiest owner), that
takes the traffic from `85.3` to `16.9 MB` per rank per step.

Measured on six ranks, same boot conditions, same build with the cache on and off, one stream, `256` generated
tokens, median step time:

| Context | `2.3K` | `6.5K` | `16K` | `32K` | `64K` | `128K` |
|---|---:|---:|---:|---:|---:|---:|
| Cache off | `93.8 ms` | `97.4 ms` | `100.9 ms` | `100.7 ms` | `102.8 ms` | `103.4 ms` |
| Cache on | `87.5 ms` | `90.0 ms` | `93.8 ms` | `94.8 ms` | `96.3 ms` | `97.3 ms` |

The token sequences were identical.

### How the ranks stay in agreement

- **The plan.** One CTA per layer splits the union into hits and misses from inputs that are identical on every rank
  (the union, the layer's cache state and the epoch), with no rank-local input and no order-dependent atomics, so the
  split and the slot of every row are the same everywhere. `bench/test_remote_kv_cache_host.cpp` runs the same steps
  on the host.
- **The ticket.** A host-side ticket decides, identically on every rank, whether a step may continue the cached
  state. It may only if it is a `C=1` decode step of the sequence the state was built for, and the single-sequence
  working-state stamp (`c1_work_gen`) has not moved since that sequence's previous successful step that ran the
  sharded pass. Every step starts with the ticket invalid and makes it valid only when it succeeds. A failure after
  the pass was launched stops the mesh, so no later step can plan from tickets that differ between ranks.
- **What empties it.** Any step that may not continue moves the epoch, and a layer whose state carries another epoch
  is read as empty: a step of another sequence, a batched step, a prefill chunk or any other writer of the working
  state, a failed step, and the release of the sequence (its layer headers are cleared too). The rows behind a key
  never change while the sequence lives, and the cache never outlives the sequence, so a reused page can never serve
  an old row.

### Cost, switches and checks

- **Memory:** about `174 MB` per rank (`24 x 6,144` rows of `1,152 B` plus the plan state), reserved in the batch
  arena at boot on a multi-rank mesh and counted in the RAM plan. The KV-pool size that enters the NVMe fingerprint
  leaves this reservation out, so the fingerprint is the same with and without the cache.
- **Build without it:** `make EXTRA_CXXFLAGS=-DKIMI_REMOTE_KV_CACHE=0`. The setting is StartupDigest `config_flags`
  bit `1`, so builds with and without the cache refuse to start together.
- **Check build:** `-DKIMI_REMOTE_KV_CACHE_CHECK=1` also gathers the whole union the old way into separate scratch and
  compares every union row and every attention input entry with it on the device (`config_flags` bit `2`; slow). It
  prints a `[rkv-check]` line after the first pass, every `64` passes, whenever a mismatch count changes and at
  release, with `passes`, `layer_plans`, `entries`, `entry_mismatches`, `rows`, `row_mismatches`, `hit_rows`,
  `gathered_rows` (and their share of the union rows), `identity_layers` (layers that took the old path) and
  `injected`, plus the layer, row and key of the first differing row. A pass whose counters cannot be read fails the
  step and stops the mesh. `=2` also flips one bit of an attention input row every `64` layer plans as a positive
  control, which the check must report (`config_flags` bit `3`).
- **Validation:** the check build found `0` differing rows in `125` million across long-context, overlapped and copy
  workloads, and detects injected faults.

---

## Replicated head pages

**In short:** the replicated page pool is kept for the short sequences that can use it, so many short requests no
longer push every later batch onto the slower sharded attention path.

### Why head pages are replicated

- A sequence's first `2,048` tokens (its first `8` pages of `256` tokens) live on KV pages replicated on every rank
  while the `64`-page replicated pool has free pages; later pages are sharded across the ranks.
- A batch whose sequences are all on replicated pages runs attention locally on every rank. One sequence with
  sharded head pages makes the whole batched step take the sharded path.

### What went wrong

Finished requests left their replicated head pages in the prefix cache, and the cache was trimmed only when the whole
KV pool ran short. After about `32` short requests the replicated pool was full of cached pages, every later sequence
got sharded head pages, and every batched step took the sharded path until the process restarted (also in `v1.4.0`).
Measured on the same process before and after the pool ran out: `63.5 → 59.2 tok/s` at `8` streams and
`64.1 → 60.6 tok/s` at `16` (`speedbench load`).

### What the scheduler does now

- **Eviction for head pages.** When a head page is needed and the replicated pool is short, admission evicts the
  oldest prefix-cache leaves whose page is replicated, unpinned and referenced only by the cache, as many as needed.
  It never evicts an entry with sharded pages or a page that a live sequence shares; with nothing eligible the page is
  sharded and counted. Victims come from one pass over the cache, ordered by recency and node id (the same order on
  every rank), and the eviction runs again after every ordinary LRU eviction, so a replicated parent exposed by
  evicting its sharded tail is used. An eviction queues its retirements before it changes anything, so a failed
  allocation leaves the cache untouched and sets the scheduler fault.
- **Long prompts take sharded head pages.** A sequence whose prompt is known at acquire to exceed `2,048` tokens runs
  the sparse attention path and never reads replicated head pages locally, so it gets sharded head pages (pages shared
  from a cache hit keep their kind). Once cached, its pages would otherwise sit in the replicated pool as interior
  nodes that this eviction never takes.
- **Counters.** Rank 0 logs `replicated head pages: cache evictions=N sharded head pages=M long-prompt head pages=K`
  whenever a counter changes. `sharded head pages` counts head pages that had to be sharded for lack of replicated
  pages, including pages restored from the NVMe cache.
- Scheduler decision-policy revision `18` (`19` with the wide-copy gate off), `118` / `119` with any of the serving
  switches on, and `222` / `223` in the `v1.6.0` default build, where adaptive wide-copy bets add `104`. `sched/test_repl_head_sched_host.cpp`
  runs the scheduler in metadata-only mode on the host: short requests, eviction order against a reference scan, and
  rank-identical results after a mixed load.

### Measured

`speedbench load --conc 8,16` three times in a row in one boot of the release build: `63.9 / 63.9 / 63.8 tok/s` at
`8` streams and `66.8 / 66.5 / 66.8 tok/s` at `16`.

### Known limit

Up to `v1.5.2`, a conversation that started under `2,048` tokens and later grew past it kept its `8` replicated head
pages while it stayed cached, so many such cached conversations could use up the replicated pool. Since `v1.6.0`
(`KIMI_REPL_HEAD_DEMOTE`, default on) its cached head pages move to sharded pages when the sequence is released, and
admission charges a long sequence's head pages to their owning ranks. `sharded head pages` in the log line still
shows when the pool runs short.

---

## Image input

**In short:** since `v1.6.0` the engine can run the model's vision encoder (the "tower") on rank 0 and put its output
into the prompt in place of image placeholder tokens. Text requests run the same device code as before. The tower
kernels and the injection primitive are by Neon.

### From image to prompt rows

1. **Server.** `kimi-serve` checks each image against the limits ([running.md](running.md#image-input)), decodes it
   (libpng, or the vendored `stb_image` with EXIF orientation), resizes it to a grid of `14x14`-pixel patches and
   renders one `<|media_pad|>` placeholder token per output row (`2x2` patches merge into one row). The decoded
   patches of requests in flight are capped at `512 MiB`.
2. **Tower.** Rank 0 runs the tower (`27` layers, BF16, `vision/`, using cuBLAS) and the projector, which maps each
   row to the text model's `7,168`-wide embedding. One image request at a time owns the tower.
3. **Injection.** Before prefill, rank 0 broadcasts the projected rows, and every rank writes them into the embeddings
   at the placeholder positions (`include/kimi_vision_inject.h`). The rest of prefill and decode is the text path.
   A text-only prompt runs no extra kernel and no extra collective.

### Memory

- `vision.kimi` (`853 MiB`, `168` tensors, checked with XXH64 at load) is resident on rank 0 only.
- The working buffers (about `450 MiB`) are charged in rank 0's memory plan at boot, allocated on the first image
  request and freed after `120 s` without one (`KIMI_VISION_WORKSPACE_IDLE_SECONDS`). If the allocation fails, the
  request gets `503`.
- If rank 0's plan cannot fit the tower and the KV floor, boot logs `[vision] refused` and the engine stays text-only.
- Measured: rank 0 had `5,030 MiB` free after boot with the tower loaded on the release build (`v1.5.2`:
  `5.8–6.6 GiB`); the candidate, which allocated the working buffers at boot, gave `4,120–5,336 MiB`. The other ranks
  are unchanged by image input.

### Prefix cache

A RAM or NVMe prefix-cache page that holds injected image rows is keyed by the image's position in the page, its
`128`-bit content hash and the checksum of `vision.kimi` (`include/kimi_prefix_images.h`). Every other page keeps
the text key, so text entries are shared between builds with and without image input. A follow-up turn about the
same image hits the cache; the same text with another image does not. KDA checkpoints and partial tips that end
inside an image are not resumed.

### Agreement

`KIMI_VISION` is `switch_flags` bit `30`. Builds with it send the transport hello `KIMICMVA` (`v1.6.0`: `KIMICMV7`;
`KIMICMV6` without), so a mixed mesh fails before the startup digest. At startup every rank reports its verified
pack and memory budget, all ranks elect the same tower rank (most free memory, ties to the lowest), and they vote on
the loaded tower before they serve ([v151-switches.md](v151-switches.md)).

### Not yet

The tower can encode video clips (stacks of frames), but the server does not accept them. Only rank 0 can load the
tower: placing it on the rank with the most free memory (`vision_preferred_rank` in `/v1/models`) would need the pack
on that rank and a transfer of the patches to it.

---

## Step log

`KIMI_FAST_PROFILE=1` prints a CUDA-event budget on rank zero for the fourth static C=1 verify.
Adding `KIMI_FAST_PROFILE_EVERY=N` selects every N-th decode forward across paths on the same engine,
including long-context verifies and batches with both decode and prefill rows. Pure prefill does not advance
the counter. Periodic samples run eagerly on every rank with the serving launch dimensions. Graph lookup,
capture on a miss, and cache recency updates follow the normal schedule. For a one-shot sample only rank zero
runs eagerly and followers replay their graphs.
Rank zero reuses timing events reserved at startup. Unsampled steps add no timing events or synchronizations.

In a `[kimi_fast r0 v7 profile M=…(cap=…)]` line, `M` is the active row count and `cap` is the launch capacity.
`path` identifies the C=1 recorder (`c1`), the batched recorder through 16 rows (`batch`), or a 17–64-row
batched forward (`wide`). `streams` counts participating sequences. `ctx` is their largest committed length
before the step. `wall_ms` starts in the public step call before dispatch and control broadcast and ends after
rank zero waits for the final work on its main and side streams, including commits and accepted-tap copies.
`sum` adds elapsed CUDA-event intervals in milliseconds. These intervals can include host submission gaps on
an eager step. The overlapping shared-expert interval `sh_side` is shown separately and excluded from the sum.
Batched `dispatch` measures routed-expert grouping and `kv_kda_commit` measures the staged scheduler commit.
`sample` includes Gumbel sampling, winner selection and token readback at positive temperature.
`draft` measures a profiled C=1 candidate-tree build. Batch drafting and C=1 mirror flushes precede admission.
Their host durations appear separately as `draft_host_ms` and `mirror_host_ms`, outside the CUDA-event sum.

Builds with `make EXTRA_CXXFLAGS=-DKIMI_SPEC_STEP_LOG=N` print a trace of the first `N` speculative steps on rank 0's
stderr, for offline analysis of drafting and verify widths. The default build (`0`) compiles none of it.

| Line | Written for |
|---|---|
| `P2STEP` | Each `C=1` step: probabilities, launched rows, accepted length, draft time |
| `P2TREE` | The verified `C=1` draft tree of that step |
| `P2BSTEP` | Each batched step: rows launched, graph bucket and mode, timings, the row allocation's inputs and result per stream |
| `P2BTREE` | Each stream's drafted tree in a batched step, with its probabilities and the accepted path |
| `P2WIDE` | Each wide-copy decision, executed or held by the gate, with its route |
| `P2IRLS` | The estimator a sequence drafts with, whenever it has refitted |
| `P2BOD` | With `-DKIMI_BATCH_OVERDRAFT_LOG=1` as well: every drafted stream drafted to its row cap after the verified trees are final (one more draft call per step; the verify batch is unchanged) |
| `P2OBS` | With `-DDSPARK_IRLS_OBS_LOG=1` (independent of the step log, printed by every rank): the observations fed to the estimator per verified step |
