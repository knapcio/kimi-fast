# Engine details: default mode, `--turbo` and wide verification

This page is the reference for what the two modes do under the hood. If you only want to run the engine, read
[running.md](running.md) instead.

- [Default mode: lossless Z2B-MXFP8 weights](#default-mode-lossless-z2b-mxfp8-weights)
- [`--turbo`: lossy 4-bit and 6-bit weights](#--turbo-lossy-4-bit-and-6-bit-weights)
- [Foveated-EDV MoE (`--turbo` only)](#foveated-edv-moe---turbo-only)
- [Wide verification (17 to 64 rows)](#wide-verification-17-to-64-rows)
- [CompactExpertScales MoE layout](#compactexpertscales-moe-layout)
- [v1.4.0 lossless runtime paths](#v140-lossless-runtime-paths)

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
  (`sched_v7/test_sched_v7` Test 7).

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

## Wide verification (17 to 64 rows)

**In short:** a verify step with more than 16 rows reads each weight once for all rows instead of once per 16-row
tile.

### How a wide step works

- Each dense, shared-expert and LM-head weight is read once per layer.
- Each routed expert is streamed once per group of up to 8 picking rows.
- Dense projections and the LM head apply each weight tile to every 16-row activation tile in the same CTA.
- Routed MoE groups all rows' top-16 picks in one table.
- The shared expert MLP applies each weight tile to every 8-row group.
- The `down_proj` / router and `up_proj` all-gathers run once per layer for all rows.
- The attention and dense-FFN BF16 all-reduce runs once up to 50 rows and as two balanced pieces above that.
- The routed FP32 all-reduce also runs once up to 50 rows (one decode slot) and in balanced pieces above that. The
  `--turbo` BF16-wire version takes balanced pieces of at most 16 rows.
- The shared-expert column reduce stages all six owner slices, so one call takes 25 rows: `B=48` runs as `2 × 24`.
- On the GPU-control path `c_ms` uses up to 16 CTAs and `c_attn` up to 12. Every output byte is independent of the
  piece split and the grid size.

### Who uses how many rows

The C batch API supports up to 64 target rows per step.

| Streams | Rows per step | Path |
|---|---|---|
| `C=1` | `B=17..64` on an observed copy continuation (wide copy) | wide single-read, through the page, context and generation limits |
| `C=2..8` | up to 16 in total, up to eight per stream (draft rows waterfilled) | graphed decode path |
| `C=9..16` | three per stream (`B <= 48`) | wide single-read |

- At `C=8`, four rows per stream measured `71.03 tok/s`, against `80.54 tok/s` at `B=16`.
- Each logprob-enabled stream contributes a single target row to a mixed batch.
- At `C=2..16` each stream's drafted rows also hold its own SAM / skeleton-SAM continuation where it scores higher
  than the DSpark rows it replaces (the `C=1` fusion, at the rows the waterfill allotted, never more). Every scheduler
  sequence owns that index (`spec_boost_v7/seq_sam.hpp`, committed tokens only); the `C=1` path uses the same one, so
  a return to `C=1` appends only the tokens committed since, instead of re-ingesting the whole history.
  `make EXTRA_CXXFLAGS=-DKIMI_BATCH_SAM_DRAFT=0` restores DSpark-only batched rows and the rebuilt `C=1` session
  (speed A/B only; the builds differ in StartupDigest `opt_flags` bit 10 and do not boot together).
- The frontend loads `kimi_fast_batch_step_wide` when available. C callers using it supply a 48-token tail per result
  in addition to the 16 inline tokens.

### Testing it on GB10

With the model and draft paths configured, build the test binaries on the target architecture. The compiler prints
per-kernel spill counts with the existing build flags.

```bash
set -o pipefail
make -B -j4 all build/test_v8_batch 2>&1 | tee /tmp/wide-verify-build.log
make -j4 test-unit-build 2>&1 | tee -a /tmp/wide-verify-build.log
./spec_boost_v7/test_wide_copy
./sched_v7/test_sched_v7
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
- **HBM `comm_v5` control and credit path (`comm_v5/comm_decode_v5.cu`, `comm_v5/comm_proxy_v5.cpp`):** decode
  `work_tail` and slot credit rings move to GPU HBM with formal PTX acquire/release chains, trimming sys-scope wait
  overhead alongside wider `c_ms` (`16` CTAs, up to `50` rows/call), `c_attn` (`12` CTAs), and `c_aux` (`25` rows/call)
  collectives and per-node priority captured graphs (`cudaGraphInstantiateFlagUseNodePriority`).
- **DSpark Top-2 margin + 6-param Newton-IRLS (`dspark_tree/dspark_margin_irls.cpp`):** extracts the drafter's Top-2
  logit margin and fits an online commit-gated 6-parameter damped Newton-IRLS acceptance model to calibrate the adaptive
  `C=1` verify horizon without changing target verification exactness. Each sequence owns its estimator: it starts from
  the warm prior at acquire (also after a prefix-cache hit) and learns only from that sequence's verified steps, so the
  draft trees, verify widths and step boundaries of a request served alone no longer depend on earlier requests
  through the estimator. The batch arena that `C=1` wide copies run on is allocated at boot, so whether a copy runs
  wide does not depend on earlier requests either. Two inputs still do. After a prefix-cache hit the drafter has no
  taps for the cached part of the prompt (they are not stored), so it drafts differently from a cold run of the same
  prompt: reproducibility holds between runs with the same hit length, reported per request as
  `usage.prompt_tokens_details.cached_tokens` (omitted when `0`). And when the KV pool cannot reserve a full step, the
  `C=1` verify cap is lowered for that step (down to one row).
  `make EXTRA_CXXFLAGS=-DKIMI_IRLS_PER_SEQ=0` builds the previous single engine-wide estimator (speed A/B only).
- `build/test_compact_expert_scales rank5.kimi`: `5303` checks, `0` failures, covering decode at `M = 1, 6, 16`, wide
  verify, prefill v7 including both fail-closed fallbacks, and v5 `prefill_full`. Its synthetic part runs in
  `make test-unit`.
