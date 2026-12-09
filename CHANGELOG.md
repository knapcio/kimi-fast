# Changelog

All notable milestones for `kimi-fast` are recorded here. Component measurements and full 6-node serving results are kept strictly separate; see [docs/benchmarks.md](docs/benchmarks.md).

| Release | Date | Cold Boot (6× Spark) | 6× Spark `speedbench` (`ALL` med / geo) | Highlights |
|---|---|---:|---:|---|
| [v1.2.0](#v120-2026-12-08) | 2026-12-08 | **`11.0–14.7 s` VMM / `19.3 s` cluster** | **`28.12` / `28.53`** *(opt-in `--turbo`: **`32.74` / `32.84`**)* | **`+16.9%`–`+22.8%` prefill (`879.4 tok/s` @ `8K`, `861.0` @ `64K`, `812.0 tok/s` / `176.68 s` @ `128K` — `3.56×` vs `v1.0.0`)**, **`speedbench load` (`60 s`/`256` tok, `62/62` OK) `C=8` `59.37`, `C=16` `59.94 tok/s` `block_tok_s`**, **steady-state `C=2: 45.0 (+30.5%)`, `C=4: 57.2 (+19.9%)`, `C=8: 81.9 (+32.0%)`, `C=16: 85.4 tok/s` (`results/kimi_fast_v120_steady_state.json`)**, **opt-in `--turbo` Blackwell TC `W4A8` (`32.74 tok/s`, `81.7 ms`/step, `30/30` guard, `+3.3 GiB` RAM, default OFF)**, **`C=1` wide copy `81.3 tok/s`**, **decode MoE WHT factoring (`92/92`)**, **coupled Gumbel-Max `T>0` drafting**, **Skeleton SAM**, **`/health_generate` & incremental SSE `tool_calls.arguments`**, **64-bit `2M/2.5M` KV tail-page verified**, `30/30` guard, `0/6` rank errors, `0` warnings / `0 B` spills |
| [v1.1.0](#v110-2026-12-08) | 2026-12-08 | **`11.1–14.0 s` VMM / `17.4 s` cluster** | **`28.28` / `28.81`** (`+1.04%` / `+1.34%` vs `v1.0.0`; `longctx` **`+12.2%`**) | **2.91× faster `128K` prefill** (`662.0 tok/s`, `216.70 s`, `1.02 s` cached), **`64K` prefill `+64.5%`** (`701.0 tok/s`, `1.41 s` cached), **`256K` (`563 tok/s`) & `512K` (`467 tok/s`) exact BF16 NIAH `4/4` PASS**, **`+22.0%`–`+29.1%` multi-stream load** (`C=2: 30.09`, `C=4: 37.72`, `C=8: 47.74`, steady `BatchDSpark` `C=8: 62.0 tok/s`), **`2.30×` faster concurrent `16K` TTFT**, `0` warnings / `0 B` spills across `349/349` kernels |
| [v1.0.0](#v100-2026-12-07) | 2026-12-07 | **`~13 s` VMM / `~17 s` cluster** | **`27.99` / `28.43`** (`+51.5%` vs Wave 7a, `+33.6%` vs `v0.8.2`) | **Fast-30 decode** (`97.56 ms/step`, `31.3` prose / `42.4` code pure `C=1`), **1-shot bulk sharded prefill** (`712/706/660/589/426 tok/s` @ `4K..64K`, `21.9 tok/s` decode @ `143K`), **`sched_v7` TP6 lockstep reclaim**, **`O_DIRECT` VMM boot**, default **`1M` ctx / `2M` exact sharded BF16 KV** (`2.5M` opt-in), CUDA 13.0.88 `ULEA.HI` workaround, full security/validation/build hardening (`28/28` frontend tests, `30/30` guard) |
| [v0.8.2](#v082-2026-12-07) | 2026-12-07 | **`16.1–17.9 s`** | **`20.95` / `20.96`** (`+12.66%` vs Wave 7a, `p=0.000166`) | Full Wave 2 live on 6× Spark: **`30/30` guard**, **`2/2` identical sentinels (`-0.17%` drift)**, `v0.8.1` `C=1..16` (`52/52` OK, `33.56` block / `49.3` steady-state), `32K` cached TTFT `1.13 s` (`98.6×` faster), live `2M` 6-way sharded exact BF16 KV |
| [v0.7.0](#v070-2026-12-07) | 2026-12-07 | **`15.68 s`** | `18.65` / `19.30` (`agentic` **`24.65`**) | `pack_v6` **`15.68 s`** 6× Spark cold boot (`4.25×` faster than Wave 7a), `prefill_v7` (`5.0×` faster longctx TTFT), **`30/30`** `speedbench-guard-v1` PASS |
| [v0.4.0](#v040-2026-12-06) | 2026-12-06 | `~82 s` | **`20.99` / `22.28`** (`code` **`25.01`**, `structured` **`27.14`**) | Standalone `libkimi_fast.so` + `dspark_tree` (`B=6`) + `kimi-serve` surpassing Tessera Wave 7a (`+13.6%` median / `+19.7%` geomean) |
| [v0.1.0-alpha](#v010-alpha-2026-12-06) | 2026-12-06 | `82.3 s` | *bring-up* | Initial standalone modules: `src/` (`sm_121a` + `ibverbs`), `dspark_tree/` (`3.484 ms` GB10), `front/` (`kimi-serve` Rust ARM64) |

### Reference Comparison (`knapcio/speedbench` `run --mode quick --metrics`, 6× DGX Spark)

*(Cross-session `quick` screens; `v0.8.2` vs Tessera Wave 7a also includes a paired `speedbench compare` analysis in [docs/benchmarks.md](docs/benchmarks.md).)*

| Engine / Build | Cold Boot | `ALL` med / geo (`tok/s`) | `prose` | `code` | `agentic` | `structured` | `ALL` / `longctx` TTFT | Guard (`30`) | Raw JSON |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Tessera `Wave 7a` (`512`, `sl=3`, ref) | `66.7 s` | `18.48` / `18.61` | `16.92` | `19.50` | `21.13` | `21.58` | `679 ms` / `7,330 ms` | — | [`baseline_tessera_wave7a_quick.json`](results/baseline_tessera_wave7a_quick.json) |
| `kimi-fast` `v0.4.0` (`B=6` DSpark) | `~82 s` | `20.99` / `22.28` | `20.74` | `25.01` | `24.24` | `27.14` | `2,166 ms` / `51,377 ms` | — | [`kimi_fast_v4_b6_quick.json`](results/kimi_fast_v4_b6_quick.json) |
| `kimi-fast` `v0.7.0` (`pack_v6` + `prefill_v7`) | `15.68 s` | `18.65` / `19.30` | `16.44` | `18.65` | `24.65` | `22.54` | `848 ms` / `10,283 ms` | `30/30` | [`kimi_fast_v7_quick.json`](results/kimi_fast_v7_quick.json) |
| `kimi-fast` `v0.8.2` | `16.1–17.9 s` | `20.95` / `20.96` | `18.60` | `22.56` | `23.87` | `25.21` | `827 ms` / `1,214.1 ms` | `30/30` (`2/2` sent.) | [`kimi_fast_v82_quick.json`](results/kimi_fast_v82_quick.json) |
| `kimi-fast` `v1.0.0` | `~13 s` VMM / `~17 s` | `27.99` / `28.43` | `27.65` | `30.09` | `30.15` | `34.87` | `502 ms` / `755 ms` | `30/30` (`2/2` sent.) | [`kimi_fast_v100_quick.json`](results/kimi_fast_v100_quick.json) |
| `kimi-fast` `v1.1.0` | `11.1–14.0 s` / `17.4 s` | `28.28` / `28.81` | `27.63` | `29.98` | `29.93` | `34.84` | `501 ms` / `695 ms` | `30/30` (`2/2` sent.) | [`kimi_fast_v110_quick.json`](results/kimi_fast_v110_quick.json) |
| **`kimi-fast` `v1.2.0`** | **`11.0–14.7 s` / `19.3 s`** | **`28.12` / `28.53`** | **`27.85`** | `28.79` | **`33.17`** | `32.55` | `510 ms` / **`678 ms`** | **`30/30`** (`2/2` sent.) | [`kimi_fast_v120_quick.json`](results/kimi_fast_v120_quick.json) |
| **`kimi-fast` `v1.2.0 --turbo`** *(opt-in, lossy W4A8)* | **`20.6 s`** (`+0.93 s` W4) | **`32.74` / `32.84`** | **`31.33`** | **`34.69`** | **`34.89`** | **`34.48`** | `538 ms` / **`666 ms`** | **`30/30`** (`2/2` sent.) | [`kimi_fast_v120_turbo_quick.json`](results/kimi_fast_v120_turbo_quick.json) |

---

## Unreleased

### Opt-In `--turbo` Foveated-EDV MoE (`C=1` speculative verify, compile-time cap)

- **What:** inside `--turbo` only, `C=1` tree verify (`2..16` rows) caps each MoE layer at `KIMI_TURBO_EDV_MAX_U` unique routed experts (compile time, default **`36`**, `0` = off, otherwise `31..255`, enforced by a `static_assert`: `16` row-0 experts + `15` pinned draft picks = `31`). Row 0 keeps its full top-16 (bit-identical), every draft row keeps its largest-gate pick, and the rest are ranked by expected draft value `sum_r path_prob[r] * gate` (ties by expert id). Kept draft-row gates are renormalized; dropped picks become invalid ids that the Down reducers already skip.
- **Cap `36` (live 6× Spark `--turbo` showdown):** `36.39 tok/s` quick median at `2.695` tok/step (no acceptance loss), `30/30` guard, `0.111%` drift; steady state `C=1` `39.46`, `C=2` `46.16`, `C=4` `65.19`, `C=8` `81.97 tok/s`.
- **Gate safety:** the router orders picks by the biased score but the gates are the unbiased sigmoid values, so slot 0 is not necessarily the largest gate. Each draft row now pins its valid slot with the largest finite positive gate (smallest slot on ties, slot 0 if none is positive), so a row with any positive gate keeps positive mass. NaN, `±Inf` and negative gates count as `0` in every sum and are written back as `0`. A kept gate is rescaled as `(g / kept_sum) * orig_sum`, which cannot overflow (the old `g * (orig_sum / kept_sum)` overflowed FP32 for `kept_sum ≈ 1e-39`); a zero or non-finite sum leaves the sanitized gate unscaled. `bench/test_edv_moe` checks the kernel bit for bit against the updated host reference, plus explicit edge cases: tiny `kept_sum`, a zero gate at slot 0 with the mass at slot 5, and NaN / Inf gates.
- **Prefix-cache provenance isolation:** a request whose `C=1` verify commits an EDV-filtered draft row (`num_accepted > 1` with the filter armed) depends on its own draft tree from then on. `sched_v7_seq_disable_prefix_publish` marks the sequence before that commit, and from then on no KV page or KDA checkpoint of it is published to the RAM radix cache (`prefix_cache_register_completed_blocks`), and `spill_prefill_blocks_to_nvme` skips it (`sched_v7_seq_prefix_publish_allowed`). Blocks registered before the mark stay valid, the mark clears when the sequence is released, and default mode, `C>1`, prefill-only and row-0-only commits are unaffected. `sched_v7/test_sched_v7` Test 7 covers this.
- **DMA fence:** if the `d_state` upload is queued but the `path_prob` upload fails, `upload_step_state_on` now records the H2D event (or drains the stream) before returning, so the pinned state buffer cannot be overwritten mid-DMA. The filter is fused into the MoE dispatch kernel (no extra launch, no collective, CUDA-graph safe). The tree's `path_prob` goes to a 64 B device array next to `KimiStepState`, which is unchanged (no ABI change). No new `KIMI_*` env vars (still `39`).
- **Default mode unchanged:** without `--turbo` the dispatch launches the same kernel as before (SASS identical to `f8a7019`), and the startup digest and NVMe fingerprint are unchanged. With `--turbo` the cap is recorded in digest `sched_ready` bits `3..10` and in the NVMe fingerprint.
- **Component results (`build/test_edv_moe`, Spark_03, `rank2.kimi`, `M=6`, synthetic routing with `U ≈ 55.5`):** row 0 bit-identical in `480/480` real-layer runs. The kernel's rewritten ids and gates match a host reference bit for bit (`360` cases). Cold-L2 MoE per layer: full `277.3 µs`, cap `36` `195.3`, cap `32` `185.4` (`-33%`), cap `28` `178.0`, cap `24` `144.2`. The dispatch kernel goes from `5.1` to `10.8 µs` when armed. Draft-row MoE rel_L2 vs full top-16 at cap `32` is `0.16` (row 1) and `0.50–0.71` (rows 2..5). The end-to-end effect on acceptance, tok/s and quality is **not measured yet**.

### Certified 64-Token Sub-Page DSA Pruning (`ctx_v6/`, exact `0/2048`)

- **Sub-page certificates:** each 64-token sub-page stores an 8-bit box + ball certificate inside its page box (`400 B`). Every code is checked against the exact device decode, and pruning uses `min(box, ball)` per head with FP32 rounding slack. Metadata is `49.3 MiB/rank` at `1M` sharded and `98.5 MiB/rank` at `2M` (`+25.0` / `+50.0 MiB` over page bounds). No new `KIMI_*` env vars.
- **Faster selection:**
  - Seeds come from a radix-select of the top sub-pages by bound.
  - The persistent, row-balanced 4-key scorer stays bit-identical to the strided pipeline.
  - The radix passes walk the work list; `find_pivot` and the tie scan are now block-parallel.
- **Cold-L2 GB10 at `1M` sharded (`M = 1 / 6 / 8`):** page-topic keys `551 / 756 / 885 µs` → **`211 / 342 / 392 µs`**. Temporal topic keys go from `0%` to **`87.6%`** pruned: `825 / 3,138 / 3,956 µs` → **`199 / 369 / 415 µs`**. Exhaustive selection is `1.9–2.7×` faster. `0/2048` diffs on every row across all regimes. See [docs/benchmarks.md](docs/benchmarks.md).

### Lossless Z2B-MXFP8 for MoE `up_proj` and the Layer-0 Dense `gate` + `up`

- **Wired (`src/z2b_boot.cu`):** every TP6 MoE `up_proj` shard (`1216 | 1184 × 3584`) and the layer-0 dense `gate` + `up` pair (`2 × 5632 × 7168`, one fused launch) join the boot Z2B set. Rank 4: `300 → 394` tensors, MXFP8 `6038.8 → 5301.7 MiB`, boot unchanged at `2.45–2.48 s`, net arena accounting `+592 → +656 MiB` per rank. `0` new `KIMI_*` env vars (still `39`).
- **Measured first, raw pack VMM MXFP8 vs Z2B `cudaMalloc` (`bench/bench_z2b_moe_dense`, GB10, all 92 layers, 0-ULP at `M=1/6/16`):**
  - `up_proj`: cold `-0.6..-0.9 µs`, behind the engine's `prefetch.global.L2` decode prefetch `-2.7..-3.5 µs` per layer at `M=1` and `M=6`. In `bench/test_z2b_engine_wire` (before / after boot compression) it is `-1.8..-2.9 µs` behind the prefetch and a `±0.2 µs` tie cold.
  - Dense `gate` + `up`: `-36..-65 µs` per step. Together about **`-0.22..-0.31 ms` per decode step** at `M=1 / 6`.
  - Wide verification for `up_proj`: `0.81×` at `24` rows (`+0.5 ms`/step), `2.06× / 2.53×` at `48 / 64` rows (`-3.3 / -5.4 ms`). Prefill `up_proj` `157 → 108 µs` per 512-row chunk.
- **Kept MXFP8:** MoE `down_proj` (`608 | 576 × 7168`) is `+0.5..+1.1 µs` slower cold, only `-1..-3 µs` faster behind the prefetch, and `0.54–0.86×` on wide rows. Dense `down` shrinks by only `2%` and its GEMV is no faster.
- **Plan heuristic (`src/kernels_z2b_mxfp8.cu`):** `KS = 8` only for at most `768` rows. `up_proj` gets `WN = 2 / KS = 4`, which is `1.2–1.3×` faster than `KS = 8`. No previously wired tensor changes plan.
- **Prefill scratch:** the prefill_v7 bridge multi-segment repack falls back to per-tensor GEMMs when its Z2B decode would exceed the `64 MiB` scratch (`z2b_l1_decode_bytes`). This applies to the dense `gate` + `up` pair, `83.1 MB`, so the scratch never grows. `z2b_l1_decode_bytes` sizes each key from its registered Z2B view with 64-bit overflow-checked arithmetic. It returns `kZ2bDecodeBytesInvalid` (so the caller falls back) for null arrays or a key that does not line up with its Z2B tensor, and never sizes from the caller's dimensions.

### Default-Mode Lossless Z2B-MXFP8 Dense Decode Weights
- **Boot recompression, no flag, no repack (`src/z2b_boot.cu`, `src/z2b_dense.cu`, `src/kernels_z2b_mxfp8.cu`, `src/z2b_mxfp8_codec.cpp`, `include/kimi_z2b_*.h`):** with `pack_v6` and without `--turbo`, KDA `qkvg` + `f_a` + `b`, every `o_proj` and the `lm_head` shard are encoded on all host cores, copied into `cudaMalloc` arenas, decoded once on the GPU and compared byte for byte with their MXFP8 source, then registered under their MXFP8 pointers. Other `SEC_DENSE` / `SEC_VOCAB` tensors are relocated and every MXFP8 slab is released. Rank 4: `300` tensors `5575.5 → 4894.1 MiB` in `2.4–2.5 s`, net **`+506..+557 MiB`** MemAvailable per rank. Zero new `KIMI_*` env vars (still `39`).
- **Bit-exact decode, wide verification and prefill:** `launch_mxfp8_gemv_multi` routes Z2B segments to the Z2B GEMV (`0 ULP`). A new multi-tile kernel decodes each weight fragment once for 17..64 explicit rows. `launch_mxfp8_prefill_gemm` and the prefill_v7 L1 consumers decode an exact MXFP8 copy into a per-stream scratch. Decode CUDA graphs capture the Z2B launches unchanged. `bench/test_z2b_engine_wire` on the real rank-4 pack: every entry point (decode `M=1/6/16`, `d_state`, wide `24/48/64`, relocated MLA/MoE/`f_b`, prefill GEMM / L1-direct / repack paths, graph replay) is bit-identical before and after compression, with `0` compute-sanitizer errors.
- **Speed (GB10, rank 4, all layers in sequence):** KDA 6-segment decode `273.5 → 247.9 µs`/layer, `o_proj` `66.6 → 63.5 µs`, `lm_head` `885 → 761 µs` at `M=6`, projected **`-1.8 / -2.2 / -2.5 ms` per decode step at `M=1 / 6 / 16`**. Wide verification: `-1.9 / -5.3 / -40.5 ms` per step at `24 / 48 / 64` rows. Prefill `qkvg` per 512-row chunk `2020 → 1414 µs`. Splitting `qkvg` (Z2B) from `f_a`/`b` (MXFP8) measured slower than one fused Z2B launch, so `f_a` and `b` are compressed too. The blobs live in `cudaMalloc` memory because GB10 streams it about `8–16%` faster than HOST_NUMA VMM memory. `0` warnings, `0 B` stack / spills on every Z2B kernel (`make z2b-spill-check`). The single-tile GEMV SASS is identical to the standalone codec version.
- **MLA input projections (`src/z2b_boot.cu`):** the fused MLA decode input launch `{q_a, kv_a, g_proj, indexer wk}` (`4288 × 7168`: `1536 + 576 + 2048 + 128` rows; the indexer `weights_proj`, `32` rows, stays MXFP8) of all `24` MLA layers is compressed too. On rank 3 (`bench/test_z2b_engine_wire`, all MLA layers in sequence) it goes from `141.3 / 141.5 / 143.7 → 126.5 / 125.5 / 129.1 µs` per layer at `M=1 / 6 / 16`, which is **about `-0.35 / -0.38 / -0.35 ms` per decode step**. Wide rows: `1.08× / 1.23× / 2.35×` at `24 / 48 / 64`. Every Z2B + MXFP8 split of that launch measured slower than the fused Z2B launch. `q_b` stays MXFP8 because it is no faster from Z2B in the engine (`+0.1 / +0.2 µs` at `M=1 / 6`). The indexer `wq_b`, which shares its launch, also stays MXFP8 because compressing it alone slows that launch. The indexer `weights_proj` (`32 × 7168`, launched alone) is no faster from Z2B and stays MXFP8. Rank 3 boot: `396` tensors, net `+598 → +684 MiB` (MemAvailable `+506..+552 → +570..+631 MiB` over two alternating pairs), `2.50 → 2.58 s`. Every entry point stays bit-identical (`49/49`, including all 24 MLA layers at `M=6`, `d_state`, wide `24/48/64`, prefill GEMM / L1-direct / repack with a mixed Z2B + MXFP8 5-segment input). `bench/test_z2b_engine_wire` also requires all four projections of every MLA layer on the rank to be registered Z2B keys (q_b / wq_b / weights_proj MXFP8), and replays the mixed 5-segment MLA launch (`4` Z2B + `weights_proj` MXFP8) through CUDA-graph capture.

### Lossless Draft-Only `W6A8` DSpark Layers (`KL = 0`)

- **Draft-only `W6A8` DSpark layers (`dspark_tree/`, `src/engine_api.cu`, default ON, lossless `KL = 0`):** the 5 draft layers' `q/k/v/o/gate/up/down` weights are requantized on-GPU at boot from MXFP8 to MXFP6 `E2M3` (`6.25` bits/weight) and run on Blackwell `kind::mxf8f6f4 .e4m3.e2m3` tensor cores. TP6-slice 5-layer draft time `2,311 → 1,857 µs` (`−454 µs` per `C=1` step, default and `--turbo`), layer weights `351.9 → 266.6 MiB`/rank, and the MXFP8 layer storage is released after init (`286.0 MiB` of `SEC_DSPARK` slabs on the real `rank2.kimi` pack, net `~19 MiB`/rank). Quantizer bit-exact and GEMV `0`-ULP vs MXFP8 on the expanded weights; draft agreement with the MXFP8 drafter stays inside the MXFP8 rounding noise floor on real weights. `W4A8` was measured on the same real weights and rejected (depth-1 top-1 agreement `27–39%` vs a `54–61%` MXFP8 noise floor). `0` new `KIMI_*` env vars, `0` warnings / `0 B` spills, all pre-existing `dspark_tree` kernels SASS-identical.
- **TP6 DSpark head compaction (`0`-ULP, `+267 MiB`/rank, `src/engine_api.cu`, `src/kimi_loader.cpp`, `dspark_tree/`):** with the TP6-sharded `fc` projection each rank reads only its `w_fc` rows (`1,216` / `1,184` of `7,168`), yet every rank kept the whole `252.7 MiB` tensor, and its slabs are shared with the fc scales, norms and Markov heads. At boot the engine now copies this rank's `w_fc` / `s_fc` rows plus both norms, the confidence head and both Markov matrices into one `361.8 MiB` `cudaMalloc` arena (`LoadedDSpark::compact_head`) and releases the original head storage (safetensors head arena, or every `SEC_DSPARK` slab). `DSparkWeightsRef::fc_rows_sliced` marks a row-sliced `w_fc`; `dspark_tree_init` refuses it without a sharded `fc_allgather_fn`, so the missing rows are never read. Real `rank2.kimi` (`build/test_dspark_head_compact`, `Spark_03`): all `926.0 MiB` of `SEC_DSPARK` released (was `286.0 MiB`), MemAvailable `-369.2` (arena) `+506.9` (head slabs) `+411.8 MiB` (layer slabs) = **`+549.5 MiB`** vs `+283 MiB` before. Drafts are bit-identical (`6/6` C=1 trees on the real pack; `test_dspark_tree` 5g: `6/6` C=1 + `16/16` batched trees), and the draft step is unchanged (`2,692` vs `2,697 µs`). Best effort: if the arena cannot be allocated the full head stays in place.
- **Fail-closed DSpark format and slab teardown:** `StartupDigest.sched_ready` bit 24 marks the draft-only W6A8 DSpark layers, so a mixed MXFP8 / W6A8 DSpark cluster refuses to start (startup-only: the `KIMIV807` NVMe fingerprint masks it, since the draft format never changes the KV cache). Slab retirement clears a slab's handle only after `cuMemRelease` succeeds, and `VmmBuf::free` retries the release of an already unmapped slab at teardown. A failed `HostNumaBuf::free` of the DSpark layer arena now fails init.

## v1.2.0 (2026-12-08)

Major exact-BF16-KV throughput, prefill, concurrency, drafter, opt-in `--turbo`, and serving release (`0` new `KIMI_*` env vars — still `39`, exact speculative verification against the same-engine reference path, `0` build warnings / `0 B` register spills on `sm_121a`, `15/15` `comm_v5` tests, `15/15` `REQUIRE_TAIL_PAGES=1 make test-unit` checks including `build/test_turbo_nvfp4` and 2M/2.5M 64-bit KV tail pages, `51/51` Rust frontend tests, `0/6` rank errors across the full official 6× Spark gate):

### Prefill Acceleration (`+16.9%` to `+22.8%` across `4K..128K`)
- **Lossless wire cuts (`prefill_v7/`, `comm_v5/`):** `SHARED_DIRECT_ROW_OWNER` and `DSA_OWNER_MERGE` remove unnecessary cross-rank traffic at `0 B` extra RAM.
- **Boot-gathered prefill-only `shared_k2` + `w_router` replicas (`src/kimi_prefill_v7_replica.cu`):** Each rank all-gathers peer shards once at boot (`+3.30 GiB`/rank; lockstep fallback when `MemAvailable` margin < `2 GiB`), eliminating the shared FFN FP32 reduce-scatter and BF16 MLP-norm all-gather bit-identically.
- **Fused `POSTWHT_Finalize + ReduceScatter` pack & L2 discard (`prefill_v7/`, `comm_v5/`):** Per-pass `16 MiB` L2-resident zeroing, direct Q14.17 → scatter staging finalization with `discard.global.L2`, and `{8, 8, 8, 4}` output-block scheduling.
- **Official `speedbench longctx` (`results/kimi_fast_v120_longctx.json`):** `4K` **`877.2 tok/s`** (`4.41 s`, `+16.9%`), `8K` **`879.4 tok/s`** (`9.31 s`, `+17.5%`, `0.81 s` cached), `16K` **`851.7 tok/s`** (`21.17 s`, `+17.4%`, `0.64 s` cached), `32K` **`869.3 tok/s`** (`41.30 s`, `+21.4%`, **`0.59 s`** cached), `64K` **`861.0 tok/s`** (`83.26 s`, `+22.8%`, `1.36 s` cached), **`128K` `812.0 tok/s`** (`143,460` tok in **`176.68 s`**, **`+22.7%`** vs `v1.1.0` and **`3.56×`** vs `v1.0.0`, **`1.02 s`** cached TTFT, `24.7 tok/s` cached decode).

### Multi-Stream Concurrency (`+19.9%` to `+32.0%` Steady-State, `C=16` Load) & Wide Verification
- **Log-structured Tree-KDA, `SCHED_PAGE_REPL_BIT` local MLA, and `w_fc`/`ev_join` overlap (`sched_v7/`, `src/engine_batch.cu`):** Reclaims `+857 MiB`/rank from KDA slab pooling, skips cross-rank MLA merges when all pages are replicated, and overlaps drafter tap projection with target sync.
- **Expert-affinity draft waterfill & `C=2` 5+5 balance (`src/engine_batch.cu`):** Keeps `C=2..8` within the graphed `B <= 16` decode path while maximizing shared-expert reuse across streams.
- **Wide verification (`B = 17..64`) single weight-read & wide collectives (`src/kernels_dense_fp8.cu`, `src/kernels_moe_trellis.cu`, `src/engine_batch.cu`, `comm_v5/`):** At `17..64` rows, dense projections, `lm_head`, and shared expert read weights once per layer, while each routed expert streams once per group of up to 8 picking rows (`test_wide_single_read` bit-exact), and wide down/router/up all-gathers plus BF16 add-residual all-reduces eliminate `278` (`B=32`), `556` (`B=48`), and `740` (`B=64`) collective barriers/step. Enables `C=9..16` at 3 rows/stream (`B <= 48`) and `C=1` wide copy (`B = 17..64`, **`81.31 tok/s`** live verbatim copy).
- **Official `speedbench load` (`results/kimi_fast_v120_load.json`, `60 s`/level, `max_tokens=256`, `62/62` OK, `0` failed; `block_tok_s`, windowed `aggregate_tok_s` is `null`; not directly percentage-comparable to `v1.1.0`'s `45 s`/`160`-tok run because longer outputs raise `block_tok_s` on their own):** `C=1` `27.07` (`28.6` geo), `C=2` **`32.78 tok/s`** (TTFT `1.80 s`), `C=4` **`43.58 tok/s`** (per-stream geo `12.6`, TTFT `1.99 s`), **`C=8` `59.37 tok/s`** (per-stream geo `8.6`), **`C=16` `59.94 tok/s`** (`19/19` OK).
- **Steady-state concurrent decode (`results/kimi_fast_v120_steady_state.json`, `probe_steady_state`, `256` tok, `T=0`, no-think — same protocol as `v1.1.0`):** `C=1` **`32.8`** steady (`33.3` full, `med 94.6 ms`, `p10 90.7 ms`), **`C=2` `45.0 tok/s`** (`+30.5%`), **`C=4` `57.2 tok/s`** (`+19.9%`), **`C=8` `81.9 tok/s`** (`+32.0%`), **`C=16` `85.4 tok/s`** (`72.6` full, `396.0 ms`/step, `33.8 tok/step`).

### Decode Kernels, Sign Factoring & Drafter Boosters
- **Decode MoE Pre-WHT FC1 / Post-WHT Down (`src/moe_decode_wht.cu`, `src/kernels_moe_trellis.cu`, `comm_v5/`):** Factors `WHT128` and sign-invariant `3584`-wide `gate_su`/`up_su`/`down_sv` vectors out of all 896 decode MoE experts using a compact `192 B`/expert magnitude side table (`15.39 MiB`/rank, bitwise fail-closed verified on `92/92` layers; `test_decode_moe_wht <= 7.6e-5` on real weights; `comm_v5` Test 15 `0`-byte diff up to `M=16`, routed AR+norm+quant fused up to `M=12`).
- **1-Wave 48-CTA Tree-DFS KDA & `M <= 6` 7-CTA Cluster AttnRes (`include/kimi_kda_tree_dfs.cuh`, `src/kernels_attnres_router.cu`):** Bit-identical to prior kernels with fail-closed AttnRes launch error latching.
- **Draft-side acceleration (`dspark_tree/`, `spec_boost_v7/`, `src/engine_api.cu`):** `C=1` cached DSpark CUDA graph replay without host vote, draft-only INT4 `lm_head` (`1.84–1.96×`, `0 B` spills), dynamic budget `B=12` (`cap=10,12`), **Coupled Gumbel-Max `T > 0` drafting** inside the draft graph (exact same-target verifier contract; live `T=0.7` `22.4–25.3 tok/s`, `EXACT_MATCH=True` on identical seed), and **identifier-agnostic Skeleton SAM** (`36.12 tok/s` live code rename; online RLS kept as a tested library in `draft_rls.cpp` and unwired after live short-prose A/B).
- **Official `speedbench quick` (`results/kimi_fast_v120_quick.json`, `30/30` guard PASS, `2/2` identical sentinels, `3.15%` sentinel drift):** Overall `ALL` median/geomean is `28.12 / 28.53 tok/s` (flat vs `v1.1.0`'s `28.28 / 28.81`): median step latency dropped `-1.71 ms` (`97.40 → 95.69 ms`, faster on `25/30` prompts), while `T=0` reasoning trajectories shifted under legitimate FP32 reduction-order updates (`2.789 → 2.718` tok/step). Individual 4–6 prompt categories moved in both directions (`code` `28.79`, `structured` `32.55`, `agentic` `33.17`, `prose` `27.85`, `longctx` `24.76`) and are not resolvable given the small sample sizes and `3.15%` sentinel drift.

### Opt-In `--turbo` Blackwell TC `W4A8` Mode (Default OFF, Lossy)
- **Native Blackwell `sm_121a` `W4A8` dense decode weights (`include/kimi_turbo.cuh`, `src/kernels_turbo_w4a8.cu`, `src/turbo_boot.cu`, `front/`):** Opt-in via `kimi-serve --turbo` through the versioned `kimi_fast_init_v2` ABI (legacy `kimi_fast_init` and default OFF runs are untouched; zero new `KIMI_*` env vars; `StartupDigest` bit 15 and NVMe prefix-cache fingerprint carry the setting; one `--turbo` engine per process, claimed before weight loading). At boot, 469 dense decode tensors (`7.03 GiB → 3.62 GiB`, `4.25` bpw `E2M1` + `UE8M0`/32) are requantized on-GPU in `0.93 s` and `7.48 GiB` of `SEC_DENSE` VMM slabs are released and re-backed by a read-only zero page (**`+3.3 GiB` free RAM/Spark**, `8.30–9.06 GiB` free post-boot with `2M` KV + prefill replicas). `lm_head`, routed/shared MoE experts, and small KDA/DSA projections remain at full precision; zero disk repack required. Runs via `mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0` against unchanged MXFP8 activations (`kda_qkvg` `1.94×`, `o_proj` `1.80×`, MoE `down/up` `1.5–1.7×` cold-L2 on GB10; `0` warnings, `0 B` spills).
- **Live 6× Spark `--turbo` verification (`results/kimi_fast_v120_turbo_quick.json`, `0/6` rank errors):**
  - `speedbench quick + quality-guard`: **`32.74` median / `32.84` geomean tok/s** (**`+16.4%`** over default `v1.2.0`), **`81.70 ms`/step** (`-14.0 ms`), `prose 31.33`, `code 34.69`, `structured 34.48` (peak `51.2`), `agentic 34.89`, `multilingual 32.32`, `longctx 27.63`; **`30/30` quality guard PASS**, **`2/2` identical sentinels (`0.253%` drift)**.
  - Steady-state (`results/kimi_fast_v120_turbo_steady_state.json`, `probe_steady_state`, `256` tok, no-think): `C=1` `78.0 ms`/step (`p10 73.8 ms`, `32.9 tok/s`), `C=4` **`60.6 tok/s`** (`123.3 ms`/step), `C=8` **`84.2 tok/s`** (`159.4 ms`/step).

### Frontend, 64-Bit Hardening & Stability
- **Frontend (`front/`, `51/51` tests PASS):** Added `GET /health_generate` end-to-end 1-token liveness probe (live `200`, `477 ms`), incremental SSE `tool_calls.arguments` streaming with exact non-streaming parity, wide batch step FFI (`kimi_fast_batch_step_wide`), and opt-in `--turbo` via `kimi_fast_init_v2` (including 3 mock-FFI ABI compatibility tests).
- **64-bit KV & prefill indexing (`sched_v7/`, `ctx_v6/`, `prefill_v7/`):** Fixed 64-bit byte-offset paths and verified `2M` (`>= 2^32` MLA elem offset) and `2.5M` (`>= 2^31` DSA byte offset) tail-page GPU tests with `0` stray writes (`REQUIRE_TAIL_PAGES=1 make test-unit`).
- **Fail-closed TP6 OOM & scheduler hardening (`sched_v7/batch_sched.cpp`, `src/engine_batch.cu`, `src/engine_api.cu`):** Pre-reserves decode `seq.tokens`, `seq.kv_pages`, and `m.all_tokens` (2× geometric growth) before forward, stack-allocates `CommitPlan` and `reserved_pages`, preserves `SCHED_ERR_OOM` across `sched_v7_abandon_batch`, and faults comm in both leader and follower exception handlers.
- **Wire handshake & cleanup:** Bumped cross-rank startup digest magic to **`KIMIV815`** while preserving persistent NVMe L2 prefix cache compatibility at **`KIMIV807`**. Enforced 3-tier verification (`make test-unit` / `ci_guard --strict --check-docs`, all modified functions `<= 300` lines).

---

## v1.1.0 (2026-12-08)

Major long-context prefill, prefix-cache, sharded decode, and continuous-batching release (`124fe2c`, 100% compiled defaults, 100% lossless exact BF16 KV, `0` build warnings, `0 B` register spills across `349/349` `sm_121a` kernels):

- **Absorbed Direct Top-2048 Sparse MLA & Early 2-Stage TC-DSA Prefill (`prefill_v7/`, `src/kimi_prefill_v7_bridge.cu`, `src/engine_state.h`):**
  - Promoted `KIMI_PF_MLA_ABSORBED_SPARSE=1` (`O(M × 2048)` constant work up to `1M` context, `13.5×` faster sparse MLA kernel), `KIMI_PF_MLA_HGRP16=1` (0-ULP dynamic `h_grp` promotion up to `16`), early 2-stage TC-DSA (`KIMI_FAST_SHARDED_PF_2STAGE_MIN_KV=16384`), and decoupled `256K` MLA temp workspace (`KIMI_PF_SH_TMP_MLA_CAP=262144`) within the existing `1.50 GiB` workspace budget.
  - Lifts `speedbench longctx` (`results/kimi_fast_v110_longctx.json`) cold prefill to **`750.3 tok/s`** (`4K`, `+5.4%`), **`748.6 tok/s`** (`8K`, `+6.1%`), **`725.7 tok/s`** (`16K`, `+10.0%`), **`716.1 tok/s`** (`32K`, **`+21.6%`**), **`701.0 tok/s`** (`64K`, **`+64.5%`**), and **`662.0 tok/s`** at **`128K`** (`143,459` tok, **`216.70 s`** vs `v1.0.0` `629.54 s` = **`2.91×` faster**, `-412.8 s`).
  - Verified live on extended-context exact BF16 NIAH (`4/4` PASS, `7.8–9.0 GiB` free RAM/node): **`256K`** (`256,058` tok) cold **`563.0 tok/s`** (`454.8 s`), decode **`32.6 tok/s`**, cached TTFT **`1.37 s`** (`99.90%`, `332.7×`); **`512K`** (`512,018` tok) cold **`467.1 tok/s`** (`1,096.2 s`), decode **`29.8 tok/s`**, cached TTFT **`1.77 s`** (`99.96%`, `620.8×`).
- **Hierarchical & Near-Tail KDA Checkpointing (`sched_v7/`):**
  - Added `0 B`-overhead hierarchical interior KDA checkpoint thinning and default near-tail checkpointing (`KIMI_FAST_NEAR_TAIL_CKPT=1` at `>= 32,768` tokens), eliminating `64K–512K` cached turn-2 cliffs (`64K` cached TTFT `12.88 s` → **`1.41 s`**, **`9.1×` faster**; `128K` cached **`1.02 s`**, **`211.6×`** vs cold).
- **Sharded `>2K` Decode Cliff Fix & Decode Collectives (`src/`, `comm_v5/`):**
  - Enabled `KIMI_FAST_SHARDED_DSA_FAST` and sharded `C=1` CUDA graph capture, plus fused BF16 AR residual (`KIMI_COMM_V5_AR_BF16_RESIDUAL=1`) and fused routed F32 AR & MoE expert sort (`KIMI_COMM_V5_AR_F32_ROUTED_FUSE=1`, `KIMI_FAST_MOE_SORT_EXPERTS=1`).
  - Lifts `speedbench quick` (`results/kimi_fast_v110_quick.json`, `30/30` guard PASS, `2/2` identical sentinels) to **`28.28 tok/s`** median (`+1.04%`), **`28.81 tok/s`** geomean (`+1.34%`), **`28.21 tok/s`** aggregate (`+1.80%`), and `longctx` decode from `21.99` → **`24.68 tok/s`** (**`+12.2%`**, `133.9` → `117.7 ms/step`). Clean `thinking=off` (`max_tokens=1024`) decode reaches `27.8` prose / `28.2` code / `45.3 tok/s` structured.
- **Pipelined Prefill Compute, RoCE Transport & Time-Sliced Concurrent `prefill_v7` (`prefill_v7/`, `comm_v5/`, `src/`):**
  - Promoted 2-half SP row ping-pong (`KIMI_PF_V7_PINGPONG=1`), multi-segment MXFP8 GEMM (`KIMI_PF_V7_MULTI_GEMM=1`), `8×4 MiB` RoCE prefill slots (`COMM_V5_PREFILL_SLOTS=8`, saving `~600 MiB/node` vs `8×8 MiB`), `2xOB` MoE Down (`KIMI_PF_MOE_DOWN_2XOB=1`), and time-sliced concurrent `prefill_v7` (`KIMI_FAST_CONC_PF_V7=1`, `CHUNK=2048`, `MIN_REM=128`, `DEC_BURST=4`).
  - On concurrent `C=2` (`title + 16K build`), cuts `build` TTFT **`2.30×`** (`68.8 s` → **`29.9 s`**), reduces `title` latency **`-24.7%`** (`0/932` char diffs), and speeds total wall time **`1.82×`**.
- **Continuous Batching Speculation Budget & KDA Slab Pool (`sched_v7/`, `src/engine_batch.cu`):**
  - Enabled `KIMI_FAST_BATCH_OPT_BUDGET=1` (`C2_K=4`, `C4_K=3`), expanded the in-place KDA slab pool to `max(max_concurrency+18, 34)` with deterministic lockstep non-KV-evicting KDA checkpoint reclaim (`sched_v7_prefix_cache_reclaim_kda_slots`), added `b_cap=8` sharded bucket, and expanded batch graph cache to 4 entries.
  - Lifts `speedbench load` (`results/kimi_fast_v110_load.json`, `46/46` OK, `0` failed): `C=1`: `27.59` block (`30.03` med, `500 ms` TTFT); **`C=2`: `30.09 tok/s` block (`+22.0%`), `18.95` med (`+35.0%`)**; **`C=4`: `37.72 tok/s` block (`+29.1%`), `11.21` med (`+20.7%`), TTFT `-34.5%` (`3,199` → `2,095 ms`)**; **`C=8`: `47.74 tok/s` block (`+11.2%`), TTFT `-40.0%` (`6,357` → `3,813 ms`)**. Steady-state `BatchDSpark` (`max_tokens=256`, `T=0`, no-think, `0` diffs): `C=1: 33.7`, `C=2: 34.5` (`19.7`/stream), `C=4: 47.7`, **`C=8: 62.0 tok/s`**.
- **Wire Handshake & Persistent NVMe L2 Prefix Cache Compatibility (`comm_v5/`, `nvme_cache_v8/`):**
  - Bumped cross-rank startup wire handshake to **`KIMIV809`** while preserving persistent NVMe L2 prefix cache fingerprint compatibility at **`KIMIV807`**.

---

## [1.0.1] - 2026-12-07

Targeted hotfix for concurrent long-context batched prefill (`B > 16`) and error diagnostics in `libkimi_fast`:

- **Chunked Sharded DSA Top-2048 Merge (`src/engine_batch.cu`, `ctx_v6/dsa_indexer.cu`):**
  - Chunked `ctx_v6_dsa_merge_ranks_topk` in lockstep with the `CTX_V6_MAX_TREE_M` (`16`-row) rank all-gather slices inside `exec_batched_forward_v8`, eliminating `KIMI_FAST_ERR_INVALID_ARG` failures when `B_grid > CTX_V6_MAX_M` (`16`) during concurrent batched prefill (`C >= 2`).
  - Switched `ctx_v6_dsa_merge_ranks_topk` to `cudaPeekAtLastError()` so kernel launch errors remain available to caller diagnostics instead of being cleared before logging.
- **Safe `C >= 2` → `C=1` Mid-Prefill Transition (`src/engine_api.cu`):**
  - Gated replicated `ctx_pools` prefill routing on `init_prefill_pos == 0u` / `m.prefill_pos == 0u` rather than `prefix_hit_tokens == 0u`, ensuring sequences that start prefill in a concurrent `C >= 2` batch and transition to `C=1` mid-prefill under `sharded_kv` route safely without stale or missing `ctx_pools` KV pages.
- **MoE Prefill Error Propagation & Fail-Closed Diagnostics (`src/engine_batch.cu`, `src/engine_api.cu`):**
  - Checked the `bool` return value of `kimi_v5::launch_moe_prefill_full` in `exec_batched_forward_v8` after joining `stream_side` (`ev_join`), preventing KV commit and sampling on MoE prefill failure while preserving CUDA stream/graph-capture join invariants.
  - Signaled `kimi_comm_v5_inject_error(comm, COMM_V5_ERR_STOPPED)` before eager-path `stderr` logging in `exec_batched_forward_v8` (`fail_body` and `fail_fast_closed`) so stderr backpressure cannot delay peer fault propagation.
  - Added concise `stderr` diagnostics across `exec_batched_forward_v8` failure sites and `kimi_fast_run_follower` RPC handlers, and checked `cudaStreamSynchronize(eng->stream_main)` in `CTRL_VERIFY`, `CTRL_COMMIT`, and synchronous `CTRL_BATCH_STEP`.

---

## v1.0.0 (2026-12-07)

First public release of `kimi-fast` (`libkimi_fast/1.0.0` + `kimi-serve 1.0.0`), verified live across all 6 NVIDIA DGX Sparks (`0` compiler warnings, `0 B` stack/register spills across all `sm_121a` kernels):

- **Fast-30 Decode Pipeline & Default Tuning (`comm_v5/`, `src/`, `dspark_tree/`):**
  - Promoted `DR_FAST=1`, `CREDIT_FAST=1`, `MLA_MULTIROW=1`, `SKIP_CTRL_SYNC=1`, and `KIMI_COMM_V5_DECODE_SPLIT_SHARED=1` (paired owner-slice AllReduce in batched/fallback decode and owner-fused `up_proj` AllGather) to production defaults.
  - Locked in `KIMI_FAST_SPEC_BUDGET=6`, `WIDTH=4` (cap `8`), `DEPTH=5`, `SPEC_DYN_M=1` (`M4_CONF=0.35`, `M8_CONF=1.0`), `SINGLE_RAIL_THRESH=12288`, `COMMIT_OVERLAP=1`, `RTR_OVERLAP=1` (high-priority side-stream bitonic Top-16 router overlapped behind `down_proj`), `DSPARK_SHARD_FC=1`, `DECODE_SH_OVERLAP=1`, `LOCAL_SAM=1`, `DSPARK_TAP_OVERLAP=1`, `BATCH_SPEC=1`, `L2_PREFETCH=1`, `FAST_PROXY=1`, and `PF_SH_COMM_OVERLAP=1`.
  - Lifts `speedbench quick` (`results/kimi_fast_v100_quick.json`, commit `e9ab27a`) to **`27.99 tok/s` median / `28.43 tok/s` geomean** (`+51.5%` median vs Tessera Wave 7a, `+33.6%` median vs `v0.8.2`), **`502 ms` median TTFT**, **`97.56 ms/step`**, **`2.789 tok/step`**, **`30/30` quality guard PASS**, and **`2/2` identical sentinels (`0.056%` drift)**; pure `C=1` decode reaches **`31.3 tok/s` prose / `42.4 tok/s` code**.
- **Sharded 1-Shot Bulk Prefill & MoE Prefetch (`prefill_v7/`, `src/kimi_prefill_v7_bridge.cu`):**
  - Enabled `KIMI_FAST_SHARDED_PF_BULK_KV=1` (`<=64K` 1-shot bulk KV+DSA gather delivering `2.0×–3.0×` faster default `2M` sharded prefill with `0.00000` top-5 parity) and `KIMI_PF_MOE_DOWN_PREFETCH=1` (`0 B` spills) by default, while demoting `KIMI_PF_V7_SP_BF16_ONLY` and `KIMI_PF_V7_UP_A2A_F32_FUSE` to opt-in (`0`).
  - Live `longctx` in default `1M` native context / `2M` exact sharded BF16 KV mode: **`711.9 tok/s`** (`4K`, `0.46 s` cached), **`705.5 tok/s`** (`8K`, `1.00 s` cached), **`659.9 tok/s`** (`16K`, `0.94 s` cached), **`588.7 tok/s`** (`32K`, `1.00 s` cached), **`426.2 tok/s`** (`64K`, `12.88 s` cached), and **`227.9 tok/s` cold / `21.9 tok/s` decode** at **`128K` (`143,461` tokens)**.
- **Deterministic TP6 Lockstep Reclaim (`sched_v7/`, `src/engine_api.cu`, `src/engine_batch.cu`):**
  - Eliminated non-deterministic `cudaEventQuery()` LIFO page-pool reordering across TP6 ranks in `sched_v7_commit_batch()` via lockstep reclaim mode (active whenever distributed control is enabled), Phase 2a/2b commit split, deterministic `node_id` LRU tie-breaking, and bounded/checked `cudaEventSynchronize()`.
  - Fixed `est_batch_spec` OOM guard to use rank-uniform KV head counts (`3` for TP6, `16` otherwise) and made `C=1` `det_need_ctrl_sync` page-boundary gating independent of rank-local `num_kv_pages` via `prev_pos % SCHED_PAGE_TOKENS`.
- **`O_DIRECT` VMM Cold Boot & Default `1M`/`2M` Memory Envelope (`pack_v6/`, `ctx_v6/`):**
  - `O_DIRECT` direct-to-VMM `pack_v6` streaming loads `92.36 GiB`/Spark in **`11.68–13.16 s`** (`~13 s` rank 0, `~17 s` full 6-node cluster ready) without polluting the Linux page cache.
  - Default cluster launch runs **`1M` (`1,048,576`) native per-request context / `2M` (`2,097,152`) exact 6-way sharded BF16 KV** leaving **`9.51–10.65 GiB`** free unified RAM per Spark (`2.5M` exact sharded BF16 KV supported opt-in via `--kv-cache-tokens`).
- **CUDA 13.0.88 `ULEA.HI` Codegen Workaround (`comm_v5/`):**
  - Added explicit PTX/addressing workaround for the CUDA 13.0.88 `ptxas` `sm_121a` `ULEA.HI` codegen bug in `comm_v5` device collectives.
- **Security, Validation, Frontend & Reproducible Build Hardening:**
  - **Transport (`comm_v5/`):** Rank 0 binds the RDMA TCP bootstrap socket strictly to rank 0's configured `--peers` IPv4 (default port `29500`, `INADDR_ANY` only if `0.0.0.0` is explicitly configured), verifies peer source IPv4 membership and geometry, carries bounded in-flight frame deadlines, and expands `StartupDigest` to negotiate collective-affecting settings across all 6 ranks.
  - **Native Loader & Engine (`src/`):** Enforced exact embedding/tensor dtype, shape, and checked byte-count validation across both safetensors and `pack_v6` load paths; aligned engine version string to `libkimi_fast/1.0.0`.
  - **Rust Frontend (`front/`, `kimi-serve 1.0.0`):** Enforced per-request `--max-model-len` independently of `--kv-cache-tokens`; added pre-tokenization admission bounds (`max_in_flight=64`) and explicit HTTP error classification (`400`/`404`/`503`/`500`); required explicit terminal `Done` events on batched streams; made explicit `--lib` paths authoritative; fixed `--help` exit status; pinned `rust-version = "1.88"`, `repository`, and `readme` in `Cargo.toml`; expanded test suite to **`28/28` PASS** (`0` clippy warnings).
  - **Reproducible Builds (`Makefile`, sub-Makefiles):** Standardized `CUDA_HOME`, `NVCC`, `CUDA_INC`, and `CUDA_LIB` propagation across all sub-Makefiles, added full source prerequisites to `$(PREFILL_V7_LIB)`, and made `pack_v6` object builds consistently `-fPIC`.
- **Concurrency Load Suite (`speedbench load` & Steady-State `BatchDSpark`, commit `f59af45`):**
  - Official `speedbench load` ([`results/kimi_fast_v100_load.json`](results/kimi_fast_v100_load.json), `C=1/2/4/8`, `--duration 45`, `--max-tokens 160`, `--effort low`, **`42/42` completed**, `0` failed, `0` plan-digest mismatches across all 6 ranks): `C=1`: **`27.73 tok/s`** block (`30.28` med / `30.54` geo, `499.4 / 552.1 ms` TTFT med/p90, `2.88 tok/step`, `39.2%` accept), `C=2`: **`24.67 tok/s`** block (`14.04` med / `15.25` geo, `1,761.2 / 2,214.4 ms` TTFT, `1.66 tok/step`, `51.3%` accept), `C=4`: **`29.22 tok/s`** block (`9.29` med / `9.93` geo, `3,198.9 / 4,064.0 ms` TTFT, `1.17 tok/step`, `57.0%` accept), `C=8`: **`42.92 tok/s`** block (`7.02` med / `7.07` geo, `6,356.5 / 6,513.9 ms` TTFT, `1.07 tok/step`, `63.6%` accept).
  - Steady-state concurrent decode (`BatchDSpark`, `max_tokens=128`, `enable_thinking=False`, distinct from mixed-arrival `speedbench load`): `C=2`: **`35.69 tok/s`** agg (`19.23`/stream, `2/2` OK), `C=4`: **`41.22 tok/s`** agg (`12.50`/stream, `4/4` OK), `C=8`: **`51.00 tok/s`** agg (`6.44`/stream, `8/8` OK).

---

## v0.8.2 (2026-12-07)

Full end-to-end Wave 2 integration verified live across all 6 NVIDIA DGX Sparks (`0` warnings, `0 B` spills across every `sm_121a` kernel):

- **Deterministic Chunked Prefill & Pipelined Collectives (`prefill_v7/`, `src/kimi_prefill_v7_bridge.cu`):**
  - `BM=128` super-batched streaming-store deterministic MoE prefill (bank-conflict-free `out[8][132]`) + 4-slot sliding-window pipelined `comm_pf_ar_bf16`/`comm_pf_ar_f32` and `allgather_down_router`.
  - Cold `4K–32K` prefill at **`323–358 tok/s`** live across 6× Spark; combined with 256-token Radix Prefix Cache (KV-only intermediate nodes + exact KDA checkpoints), **`32K` (`35,904` tok) cached TTFT drops `111.02 s` → `1.13 s` (`98.6×` faster, `99.8%` cached)**.
- **Decode Latency & Speculative Prefix-Hit Recovery (`src/engine_decode.cu`, `src/engine_api.cu`, `dspark_tree/`):**
  - Post-`c_dr` `shared_k2` fork, warp-0 parallel Top-16 router (`c_dr` `19.49` → `7.41 ms`), multi-CTA `up_ag` (`7.01` → `5.14 ms`), async 5-pointer DSpark tap ingest, and `dspark_tree_set_kv_min_pos` lower-bound clamping so prefix-cached `longctx`/`agentic` prompts run full lossless DSpark speculative decode (`121.23 ms` 93L verify GPU, `129.94 ms` real server step).
  - Exact `max_accept_cap` clamping in `exec_verify_local` prevents partial page-boundary split-commits when `generated + accepted` crosses `max_tokens`.
- **Live 6× Spark `speedbench` & `2M` Sharded KV Verification:**
  - `speedbench quick` (`results/kimi_fast_v82_quick.json`): **`20.95` median / `20.96` geomean (`+12.66%` vs Tessera Wave 7a, `p = 0.000166`, faster in 6/6 categories)**, **`30/30` guard**, **`2/2` identical sentinels (`drift = -0.17%`)**, `-12.94%` measured TTFT.
  - `speedbench load` (`v0.8.1`, `results/kimi_fast_v8_load.json`): **`52/52` OK** (`C=1: 19.76`, `C=4: 24.31`, `C=8: 27.07`, `C=16: 33.56 tok/s` block / `49.3 tok/s` steady-state decode).
  - `speedbench longctx` (`v0.8.1`, `results/kimi_fast_v8_longctx.json`): `8K` (`14.9×` cached TTFT), `16K` (`42.1×`), `32K` (`98.6×`, `1.13 s` TTFT, `18.5–22.3 tok/s` decode).
  - Live `2M` exact BF16 6-way sharded KV (`2,097,152` tok): **`17.66 s`** cold boot, **`6.95–8.49 GiB`** free RAM/Spark, verified on `>2K` sharded DSA + zero-head-mixing Selected-KV Gather needle retrieval, `91%` sharded prefix cache hit, tool calling, and `C=4` concurrency.

---

## v0.8.0-wave2-prep (2026-12-07)

Wave 2 continuous batching (`C=1..16`), `1M+` exact sharded BF16 context, and exact prefix caching modules silicon-verified on GB10 (`0` warnings, `0 B` register spills across every kernel):

- **Distributed Exact Sharded Context & Certified DSA (`ctx_v6/`, `libkimi_ctx_v6.a`):**
  - 6-way token-page sharding cuts `1M` exact BF16 KV from `33.00 GiB/rank` to **`5.53 GiB/rank`**.
  - Certified lossless DSA page pruning achieves `90.5%` page skip at `1M` (`523 µs` at `M=1`, `847 µs` at `M=8`) with **`0/2048` diffs** against exhaustive FP32 top-2048.
  - 6-way split-KV FP32 log-sum-exp MLA merge (`4.6 µs` at `M=1`), strided multi-layer slab support, malformed sparse metadata clamping, and explicit `NaN` propagation on corrupted shards.
- **Continuous Batching & Exact Prefix-Tree Cache (`sched_v7/`, `libkimi_sched_v7.a`):**
  - Heterogeneous `C=1..16` batching (`0` bit-diffs across KDA/conv/MLA/Philox vs isolated runs), `4.2 µs` 0-byte KDA pointer-swap commit, and stream-deferred GPU-epoch page retirement.
  - Exact 256-token Radix Prefix-Tree Cache (`3.29×` KV page reduction across 4 concurrent agents, `0` bit-diffs vs re-running identical chunked prefill, bounded KDA checkpoint retention verified over a 32,768-token single request with 16 KDA slots).
  - Explicit `SCHED_ERR_ADMISSION` admission guard.
- **Batched Serving ABI & Standalone Frontend (`include/kimi_fast_batch.h`, `front/`):**
  - Strict C17 / C++17 64-byte aligned ABI (`KimiFastCaps`, `KimiBatchSeqResult`) with fail-closed `abi_version == 1` capability negotiation.
  - Non-blocking `C=1..16` scheduler in `kimi-serve`, unified token-by-token `StopFilter`, strict SSE stall aborts, `f32`-narrowed sampling validation (`top_k=1` → greedy), `vllm:spec_decode_*` + `vllm:prefix_cache_*` + `tessera:*` Prometheus `/metrics`, and per-request `usage.step_stats` (`14/14` initial tests at `v0.8.0`, expanded to `28/28` in `v1.0.0`).
- **Speculative Verification Subsystems (`spec_boost_v7/`, inlined FP64 Gumbel-Max):**
  - Added Suffix-Automaton (SAM) prompt n-gram draft augmentation and sharded FP64 `Philox4x32` Gumbel-Max verification (output-identical to no-draft decode).

---

## v0.7.0 (2026-12-07)

- **`pack_v6/` Fast Cold Boot:** Pre-packed per-rank `rank{r}.kimi` shards cut live 6× DGX Spark cold boot to **`15.68 s`** (`4.25×` faster than Tessera Wave 7a's `66.7 s`).
- **`prefill_v7/` Batched Prefill:** Reduced overall median TTFT by `2.55×` (`2,166 ms` → `848 ms`) and long-context TTFT by **`5.00×`** (`51,377 ms` → `10,283 ms`).
- **Live 6× Spark Verification (`results/kimi_fast_v7_quick.json`):** `30/30` prompts (`0` failed), **`30/30` PASS** on `speedbench-guard-v1` (`0` truncated), `ALL` `18.65` median / `19.30` geomean `tok/s`, `agentic` **`24.65 tok/s`** (`3.60 tok/step`).

---

## v0.4.0 (2026-12-06)

- Integrated standalone `libkimi_fast.so` + `dspark_tree` (`B=6`) + `front/kimi-serve` on all 6 DGX Sparks with zero Tessera dependencies.
- **Live 6× Spark Verification (`results/kimi_fast_v4_b6_quick.json`):** `30/30` prompts (`0` failed), **`20.99 tok/s` median / `22.28 tok/s` geomean** (`+13.6%` median / `+19.7%` geomean over Tessera Wave 7a): `prose` `20.74`, `code` `25.01`, `agentic` `24.24`, `structured` `27.14`, `multilingual` `19.37`, `longctx` `19.71`.

---

## v0.1.0-alpha (2026-12-06)

Initial bring-up of all three foundational standalone modules (`src/`, `dspark_tree/`, `front/`):
- **Core Engine (`src/`, `libkimi_fast.so`):** `sm_121a` CUDA kernels with `0 B` spills, direct `exlr8-v4` `HOST_NUMA` VMM loader, dual-rail ConnectX-7 `ibverbs` mesh, first 6× Spark 93-layer load (`82.3 s`, `8.04–8.85 GiB/Spark` free).
- **Speculative Drafter (`dspark_tree/`, `libdspark_tree.a`):** 14 `sm_121a` kernels (`0 B` spills), **`3.484 ms`** TP6 1-pass on live GB10 (`lm_head` `240.4 GB/s`, Top-256 `56 µs`, GPU `SpecTree` `142 µs`).
- **Standalone Frontend (`front/`, `kimi-serve`):** Zero-Tessera ARM64 Rust OpenAI HTTP/SSE server (`5.5 MB` binary, XTML renderer/parser, loopback-safe default, Prometheus `/metrics`).
