# Benchmarks

Everything here was measured end to end on the same cluster, with the same weights and the same tool.

| | |
|---|---|
| **Cluster** | 6× NVIDIA DGX Spark (Blackwell GB10, `sm_121a`), dual-rail 200G ConnectX-7 RoCE via MikroTik CRS812 |
| **Weights** | `kindlingai/Kimi-K3.1-Pro-exlr8-k1p5` + `Inferact/Kimi-K3.1-Pro-DSpark` |
| **Tools** | [`knapcio/speedbench`](https://github.com/knapcio/speedbench) `0.3.0` (commit `e95a638`) and [`scripts/probe_steady_state.py`](../scripts/probe_steady_state.py) |
| **Version** | **`kimi-fast v1.3.0`**, commit **`4621a66`** (one `libkimi_fast.so` staged to all 6 nodes, sha256 verified) |
| **Serving profile** | `1M` native context / `2M` exact 6-way sharded BF16 KV (`--max-model-len 1048576 --kv-cache-tokens 2097152 --max-batch-rows 4096 --spec-len 8`), `pack_v6` `O_DIRECT` VMM boot, zero `KIMI_*` overrides |
| **`v1.2.0` columns** | From the archived `results/kimi_fast_v120_*.json` (default recorded on `c3e642c`, `--turbo` on `a2da53a`) |

## At a glance (`v1.3.0`)

| | Default | `--turbo` *(lossy)* |
|---|---:|---:|
| One stream, `speedbench quick` median | 29.47 tok/s | 35.23 tok/s |
| First token, median | 494.5 ms | 547.1 ms |
| 8 streams, mixed load | 60.77 tok/s | 60.55 tok/s |
| Cold prefill at `4K` / `128K` | 874.9 / 809.4 tok/s | not run |
| Cached follow-up turn at `128K` | 1.00 s | not run |

The sections below give the full tables and the comparison with `v1.2.0`.

**About the measured commit**

- `4621a66` replaces the earlier `v1.3.0` candidate run on `aebd6c1`, whose TTFT and long-context prefill regressed (Section 1A).
- The commit after `4621a66` changes host-side argument checks and error propagation of the compressed-weight prefill paths, clamps the L2 prefetch hints of the `--turbo` W4 / W6 prefill producer to the tensor, and adds tests.
- `cuobjdump -sass` of the rebuilt library matches the measured one on `438` of `442` device functions.
- The `4` that differ are the `--turbo` W4 / W6 prefill GEMM and prefill_v7 repack kernels that contain the clamped prefetch. Every default-mode and decode kernel is identical.

## Modes

Two modes are measured:

- **Default (lossless, `0`-ULP / `KL = 0`):** Z2B-MXFP8 dense decode weights, draft-only `W6A8` DSpark layers, DSpark `w_fc` head compaction, adaptive `C=1` verify horizon, certified sub-page DSA pruning.
  - Z2B-MXFP8 v2 (`Z2B-v2`) is `0`-ULP bit-exact vs raw MXFP8 in same-build component verification (`bench/test_z2b_mxfp8_parity`, `bench/test_z2b_engine_wire`), so outputs equal the same build's MXFP8 engine.
  - Cross-release output parity (`29/30` bit-identical `quick` hashes vs `v1.2.0`) is reported in Section 1.
- **`--turbo` (opt-in, lossy):** weight profile `2` and Foveated-EDV MoE.
  - Profile `2`: KDA `qkvg` `W4A8`, `400` other dense tensors + `lm_head` `W6A8`.
  - Foveated-EDV MoE: `<= 36` unique experts per layer in `C=1` tree verify; row 0 exact.
  - `v1.2.0 --turbo` was all-`W4A8` without EDV.

> **Do not mix protocols.** Single-node GB10 component measurements (Section 5) are kept strictly separate from full 6-node end-to-end serving numbers (Sections 1–4). Each protocol has its own table, and numbers from different protocols are never compared with each other. Raw JSON files live in [`results/`](../results/).

---

## 1. `speedbench quick` (`C=1`)

**Protocol:** `speedbench run --mode quick --metrics --quality-guard`

- `30` prompts across 6 categories + `2` sentinels, `max_tokens=160`, `T=0`, thinking on, `effort=low`, `warmup_prefill=8192`.
- The tables show median decode tok/s per category.
- Raw JSON: [`kimi_fast_v130_quick.json`](../results/kimi_fast_v130_quick.json), [`kimi_fast_v130_turbo_quick.json`](../results/kimi_fast_v130_turbo_quick.json), [`kimi_fast_v120_quick.json`](../results/kimi_fast_v120_quick.json), [`kimi_fast_v120_turbo_quick.json`](../results/kimi_fast_v120_turbo_quick.json).

### A. Default mode

| Category | Prompts | `v1.2.0` | **`v1.3.0`** | Diff | `v1.3.0` geomean | `v1.3.0` TTFT | `v1.3.0` step · `tok/step` |
|---|---:|---:|---:|---:|---:|---:|---:|
| Prose | 8 | 27.85 | **28.99** | `+4.1%` | 28.94 | 482.7 ms | 87.89 ms · 2.52 |
| Code | 6 | 28.79 | **30.98** | `+7.6%` | 31.19 | 498.8 ms | 89.90 ms · 2.85 |
| Structured | 4 | 32.55 | **34.02** | `+4.5%` | 33.70 | 494.7 ms | 92.26 ms · 3.15 |
| Agentic | 4 | 33.17 | **34.86** | `+5.1%` | 34.08 | 573.4 ms | 94.70 ms · 3.34 |
| Multilingual | 4 | 26.29 | **26.80** | `+1.9%` | 28.03 | 494.5 ms | 87.37 ms · 2.34 |
| Long context | 4 | 24.76 | **25.88** | `+4.5%` | 24.72 | 648.4 ms | 109.06 ms · 2.59 |
| **Overall** | **30** | **28.12** *(geo 28.53)* | **29.47** *(geo **29.88**)* | **`+4.8%`** *(geo `+4.7%`)* | **29.88** | **494.5 ms** | **89.50 ms · 2.695** |

- **Step time:** `ALL` median step `95.69 → 89.50 ms` (`-6.19 ms`, `-6.5%`), lower on `30/30` prompts. Tokens per step moved `2.718 → 2.695`; the gain comes from step time, not from acceptance.
- **TTFT:** median TTFT `510.2 → 494.5 ms` (`-15.7 ms`).
- **Categories:** 4–8 prompts per category; per-category differences are reported but not individually significant.
- **Quality and determinism:** `30/30` PASS on `speedbench-guard-v1`, `2/2` identical-text sentinels with `0.692%` throughput drift (`v1.2.0`: `3.15%`), `0` failed requests, `0/6` rank errors (rank errors from the live 6-node run logs, not the JSON).
- **Output parity vs `v1.2.0`:** `29/30` output hashes (`sha256`) are bit-identical between `kimi_fast_v120_quick.json` and `kimi_fast_v130_quick.json`.
  - `structured-05` differs in its emitted reasoning (`799` vs `793` reasoning chars, both at the `160`-token cap).
  - The cause: cross-release changes to the speculative verify batch sizes change the floating-point reduction order.

**Why the earlier `aebd6c1` candidate had a slower first token (`576 ms`)**

- Every prefill chunk decoded each Z2B dense tensor (`--turbo`: each W6 tensor) into an MXFP8 scratch copy before its GEMM. That is DRAM-bound and cost about `60 ms` per chunk at any prompt length.
- `4621a66` rebuilds the weights on chip inside the prefill GEMMs and repacks instead.
- Weight-dependent prefill GEMMs of one `M = 115` chunk, replayed on rank 2: `152.6 → 95.5 ms` (`v1.2.0`: `101.5 ms`).
- Outputs did not change: all `30` output hashes equal the `aebd6c1` run's, in both modes.

### B. Opt-in `--turbo` (lossy)

| Category | Prompts | `v1.2.0 --turbo` (W4) | **`v1.3.0 --turbo`** | Diff | vs `v1.3.0` default | `v1.3.0 --turbo` step · `tok/step` |
|---|---:|---:|---:|---:|---:|---:|
| Prose | 8 | 31.33 | **34.55** | `+10.3%` | `+19.2%` | 71.20 ms · 2.47 |
| Code | 6 | 34.69 | **37.29** | `+7.5%` | `+20.4%` | 73.92 ms · 2.75 |
| Structured | 4 | 34.48 | **42.25** | `+22.5%` | `+24.2%` | 76.88 ms · 3.33 |
| Agentic | 4 | 34.89 | **40.71** | `+16.7%` | `+16.8%` | 72.90 ms · 3.00 |
| Multilingual | 4 | 32.32 | **32.70** | `+1.2%` | `+22.0%` | 72.70 ms · 2.38 |
| Long context | 4 | 27.63 | 27.38 | `-0.9%` | `+5.8%` | 91.40 ms · 2.38 |
| **Overall** | **30** | **32.74** *(geo 32.84)* | **35.23** *(geo **35.23**)* | **`+7.6%`** *(geo `+7.3%`)* | **`+19.5%`** | **73.08 ms · 2.586** |

- **Step time:** `81.70 → 73.08 ms` (`-8.62 ms`), lower on `29/30` prompts; tok/step `2.695 → 2.586`.
- **TTFT:** median `537.5 → 547.1 ms` (`+9.6 ms` vs `v1.2.0 --turbo`; the `aebd6c1` candidate measured `574 ms`).
- **Quality and determinism:** `30/30` PASS, `2/2` identical-text sentinels with `-0.15%` drift (`v1.2.0 --turbo`: `0.253%`), `0` failed requests, `0/6` rank errors.
- **Caveat:** the guard checks answers, not distributions. `--turbo` changes outputs, so run your own quality gate before relying on it.

---

## 2. Concurrency (`C=1..16`)

### A. Steady-State Concurrent Decode (`probe_steady_state`)

**Protocol:** `probe_steady_state`

- `max_tokens=256`, `T=0`, thinking off, all streams started together (no prefill interleaving).
- The steady-state window excludes ramp-up and tail.
- Same protocol as `v1.2.0`.
- Command: `python3 scripts/probe_steady_state.py --url http://127.0.0.1:8199 --conc 1,2,4,8,16 --max-tokens 256 --out steady_state.json` (one 16-token warm-up request, one rep per level).
- Steps and per-step times are estimates from SSE token arrival times (tokens grouped into batch steps by a `15 ms` gap), not engine timings.
- The current probe flags a window with fewer than `10` steps or no full-`C` step (`window_valid: false`). The archived JSON files predate that flag; the one such window is marked † below.
- Raw JSON: [`kimi_fast_v130_steady_state.json`](../results/kimi_fast_v130_steady_state.json), [`kimi_fast_v130_turbo_steady_state.json`](../results/kimi_fast_v130_turbo_steady_state.json), [`kimi_fast_v120_steady_state.json`](../results/kimi_fast_v120_steady_state.json), [`kimi_fast_v120_turbo_steady_state.json`](../results/kimi_fast_v120_turbo_steady_state.json).

**Default mode:**

| Conc | `v1.2.0` steady (`tok/s`) | **`v1.3.0` steady (`tok/s`)** | Diff | `v1.3.0` full-run agg | Median step `v1.2.0 → v1.3.0` | `v1.3.0` `tok/step` |
|---:|---:|---:|---:|---:|---:|---:|
| `C=1` | 32.8 | **35.0** | `+6.9%` | 32.5 *(33.3)* | `94.6 → 87.8 ms` | 3.05 |
| `C=2` | 45.0 | 44.8 | `-0.5%` | 40.5 *(41.7)* | `122.0 → 118.4 ms` | 5.54 |
| `C=4` | 57.2 | **58.9** | `+3.1%` | 48.9 *(47.2)* | `154.4 → 149.4 ms` | 8.75 |
| `C=8` | 81.9 | **83.6** | `+2.1%` | 71.3 *(69.9)* | `173.4 → 169.2 ms` | 14.18 |
| `C=16` | 85.4 | **89.3** | `+4.5%` | 76.1 *(72.6)* | `396.0 → 379.5 ms` | 33.89 |

*(Italic values in the full-run column are `v1.2.0`.)*

- Steady-state aggregate is higher than `v1.2.0` at `C=1/4/8/16` and `0.5%` lower at `C=2`; median step is lower at every level.
- The `C=1` full-run decode aggregate (`agg_tok_s`, which includes decode ramp but excludes TTFT) is `2.5%` lower (`33.3 → 32.5`).
- Wall-clock `total_wall_tok_s` including TTFT is `31.46 → 30.83`.

**`--turbo`:**

| Conc | `v1.2.0 --turbo` steady | **`v1.3.0 --turbo` steady** | Diff | `v1.3.0` full-run agg | Median step `v1.2.0 → v1.3.0` | `v1.3.0` `tok/step` |
|---:|---:|---:|---:|---:|---:|---:|
| `C=1` | 32.9 | **39.9** | `+21.4%` | 40.3 *(31.8)* | `78.0 → 71.6 ms` | 2.84 |
| `C=2` | 40.6 | **45.9** | `+12.9%` | 44.0 *(41.2)* | `109.3 → 111.8 ms` | 5.22 |
| `C=4` | 60.6 | **64.7** | `+6.8%` | 54.4 *(51.9)* | `123.3 → 140.0 ms` | 8.91 |
| `C=8` | 84.2 | 81.9 † | `-2.7%` | 66.1 *(72.3)* | `159.4 → 159.7 ms` | 13.29 |
| `C=16` | 83.1 | **83.4** | `+0.3%` | 71.4 *(72.0)* | `395.2 → 394.5 ms` | 32.95 |

- † **The `C=8` steady value is not representative.**
  - The `v1.3.0 --turbo` `C=8` steady window holds only `3` batch steps and no full-`C` step (`ss_full_c_step_frac = 0`, one stream stopped early at `11` tokens).
  - The full-run aggregate fell `72.3 → 66.1 tok/s` (`-8.6%`).
  - The `aebd6c1` candidate run showed the same `3`-step window.
- **Foveated-EDV applies only to `C=1` tree verify.**
  - At `C=2` and `C=4`, `v1.3.0 --turbo` median steps are longer than `v1.2.0 --turbo` (`+2.5 / +16.7 ms`), consistent with profile `2` streaming W6 instead of W4 for `400` tensors.
  - Aggregate throughput still rose at `C=2` and `C=4` through more tokens per step.

### B. Mixed-Arrival Load (`speedbench load`)

**Protocol:** `speedbench load --conc 1,2,4,8,16 --duration 60 --max-tokens 256 --metrics`

- `effort=low`, staggered arrivals with prefill interleaving.
- Values are `block_tok_s`. The windowed `aggregate_tok_s` is `null` because per-chunk usage timestamps are disabled.
- Same protocol as `v1.2.0`. The `v1.1.0` run used `45 s` / `160` tok and is not compared.
- Raw JSON: [`kimi_fast_v130_load.json`](../results/kimi_fast_v130_load.json), [`kimi_fast_v130_turbo_load.json`](../results/kimi_fast_v130_turbo_load.json), [`kimi_fast_v120_load.json`](../results/kimi_fast_v120_load.json).

| Conc | `v1.2.0` `block_tok_s` | **`v1.3.0` `block_tok_s`** | Diff | `v1.3.0` OK / Fail | `v1.3.0` per-stream med / geo | TTFT med `v1.2.0 → v1.3.0` | **`v1.3.0 --turbo` `block_tok_s`** |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `C=1` | 27.07 | **28.13** | `+3.9%` | `7 / 0` | 29.58 / 29.77 | `505 → 498 ms` | **32.43** |
| `C=2` | 32.78 | **34.47** | `+5.2%` | `10 / 0` | 20.40 / 20.05 | `1,796 → 1,774 ms` | **32.19** |
| `C=4` | 43.58 | **46.37** | `+6.4%` | `12 / 0` | 12.05 / 13.24 | `1,986 → 2,156 ms` | **46.01** |
| `C=8` | 59.37 | **60.77** | `+2.4%` | `16 / 0` | 8.84 / 8.77 | `4,289 → 3,931 ms` | **60.55** |
| `C=16` | 59.94 | **61.98** | `+3.4%` | `19 / 0` | 5.08 / 5.77 | `12,984 → 12,456 ms` | **56.84** |

- Default: `64/64` requests OK; `block_tok_s` is higher than `v1.2.0` at all five levels (`+2.4%` to `+6.4%`). Median TTFT is lower at `C=1/2/8/16` and `170 ms` higher at `C=4`.
- `--turbo`: `62/62` OK, TTFT median `538 / 1,939 / 2,150 / 4,231 / 13,523 ms`. There is no `v1.2.0 --turbo` load run, so no diff is given.

### C. Concurrent Coding-Agent `C=2` (`title + 16K build`, Time-Sliced `prefill_v7`)

Live 6× Spark concurrent `C=2` workload pairing a short `title` request with a `16K`-token `build` prefill under default `KIMI_FAST_CONC_PF_V7=1` (verified on `v1.1.0`, not re-run since):

| Metric | Improvement vs `v1.0.0` | Notes |
|---|---|---|
| `build` (`16K`) TTFT | **`2.30×` faster** (`68.8 s` → `29.9 s`) | Time-sliced `prefill_v7` (`CHUNK=2048`, `DEC_BURST=4`) |
| `title` latency | **`-24.7%`** | Bit-exact output (`0/932` character diffs) |
| Total wall time | **`1.82×` faster** | Eliminates head-of-line blocking between prefill and decode |

---

## 3. Long-Context Prefill, Prefix Cache & `512K` NIAH

### A. `speedbench longctx` (`4K..128K`, Exact BF16 KV, Default Mode)

**Protocol:** `speedbench longctx --contexts 4k,8k,16k,32k,64k,128k --reps 1 --metrics`

- `T=0`, `1M` context / `2M` exact sharded BF16 KV, zero `KIMI_*` overrides.
- A cold first turn, then a prefix-cached second turn.
- `--turbo` was not run on this suite.
- Raw JSON: [`kimi_fast_v130_longctx.json`](../results/kimi_fast_v130_longctx.json), [`kimi_fast_v120_longctx.json`](../results/kimi_fast_v120_longctx.json).

| Context | Prompt tok | Cold prefill `v1.2.0 → v1.3.0` (`tok/s`) | Diff | Cold TTFT `v1.2.0 → v1.3.0` | Cached TTFT `v1.2.0 → v1.3.0` |
|---|---:|---:|---:|---:|---:|
| `4K` | 3,874 | `877.2 → 874.9` | `-0.3%` | `4.41 → 4.43 s` | miss → `0.42 s` |
| `8K` | 8,185 | `879.4 → 879.9` | `+0.1%` | `9.31 → 9.30 s` | `0.81 → 0.80 s` |
| `16K` | 18,035 | `851.7 → 848.7` | `-0.4%` | `21.17 → 21.25 s` | `0.64 → 0.65 s` |
| `32K` | 35,905 | `869.3 → 866.0` | `-0.4%` | `41.30 → 41.46 s` | `0.59 → 0.61 s` |
| `64K` | 71,689 | `861.0 → 854.2` | `-0.8%` | `83.26 → 83.93 s` | `1.36 → 1.38 s` |
| `128K` | 143,462 | `812.0 → 809.4` | `-0.3%` | `176.68 → 177.24 s` | `1.02 → 1.00 s` |

Decode after the long prompt (`256` tok, one request each; cold / cached turn):

| Context | `v1.2.0` tok/s | **`v1.3.0` tok/s** | `v1.2.0` step ms | **`v1.3.0` step ms** | `v1.2.0` `tok/step` | **`v1.3.0` `tok/step`** |
|---|---:|---:|---:|---:|---:|---:|
| `32K` | 23.6 / 22.2 | 19.1 / 20.8 | 130.4 / 127.6 | **129.8 / 122.7** | 3.07 / 2.83 | 2.48 / 2.55 |
| `64K` | 19.7 / 21.7 | 22.4 / 21.5 | 133.2 / 130.7 | **132.4 / 127.3** | 2.63 / 2.83 | 2.97 / 2.74 |
| `128K` | 23.6 / 24.7 | 20.0 / 24.0 | 140.3 / 134.2 | **132.8 / 129.7** | 3.31 / 3.31 | 2.66 / 3.11 |

**Prefill**

- Cold prefill is within `-0.8%` to `+0.1%` of `v1.2.0` at every size.
- Cold TTFT is within `+0.8%` (`128K`: `176.68 → 177.24 s`, `+0.3%`), and cached TTFT within `0.03 s` at `8K..128K`.
- The `4K` cached turn hit the prefix cache in this run (`3,840` cached tokens) and missed in the `v1.2.0` run.
- The earlier `aebd6c1` candidate was `1.7–2.3%` slower (`128K`: `798.0` tok/s, `179.78 s`) because of the per-chunk Z2B scratch decode (Section 1A).
- On a `4096`-row chunk the weight-dependent GEMMs replayed on rank 2 go `674.4 → 613.7 ms` with `4621a66` (`v1.2.0`: `612.2 ms`).

**Decode after the long prompt**

- Decode step time is lower in all six long-context decodes (`-0.5%` to `-5.3%`).
- Decode tok/s also depends on tokens per step, which depends on the prompt text. Every run draws a random `salt_nonce` (`v1.2.0`: `3be407ef4133`, `v1.3.0`: `3e90431c95c2`), so the prompts differ.
- The `128K` cold drop (`23.6 → 20.0 tok/s`) follows tok/step (`3.31 → 2.66`), not step time.
- With one rep, decode tok/s is not comparable across runs; compare `step_ms`.

### B. Extended-Context Exact BF16 NIAH (`256K` & `512K`, `v1.1.0` Baseline)

Verified live across all 6 Sparks with exact BF16 KV (`1M` context / `2M` KV pool, **`4/4` PASS**, **`7.8–9.0 GiB`** free unified RAM/node throughout; not re-run since `v1.1.0`):

| Context | Prompt tok | Cold Prefill (`tok/s`) | Cold TTFT | Cached TTFT (Hit %) | Decode (`tok/s`) |
|---|---:|---:|---:|---:|---:|
| `256K` | 256,058 | **563.0** | `454.8 s` | **`1.37 s`** (`99.90%`, **332.7×**) | **32.6** |
| `512K` | 512,018 | **467.1** | `1,096.2 s` | **`1.77 s`** (`99.96%`, **620.8×**) | **29.8** |

---

## 4. Cold Boot & Memory Footprint (nodes `0..5`)

Measured live on all 6 DGX Sparks during the `v1.3.0` benchmark sessions (`--max-model-len 1048576 --kv-cache-tokens 2097152`, prefill `shared_k2` + `w_router` replicas active).

Post-boot `MemAvailable`, cluster time-to-healthy and the `0/6` rank error counts were recorded from the live 6-node cluster boot and run logs of the `4621a66` benchmark runs. They are not stored in the `speedbench` JSON files under `results/`.

| Metric | `v1.2.0` | **`v1.3.0` default** | **`v1.3.0 --turbo`** | Notes |
|---|---|---|---|---|
| Free unified RAM post-boot (`MemAvailable`) | `5.53–6.18 GiB` (`--turbo`: `8.30–9.06`) | **`6.66–7.55 GiB`** | **`8.12–9.07 GiB`** | Default gains Z2B (`+681 MiB`/rank component) and the DSpark head compaction (`+549.5 MiB`/rank component) |
| Cluster start to healthy | `19.3 s` (`--turbo`: `20.6 s`) | **`20.8 s`** | **`19.4 s`** | Rank-0 Z2B recompression `2.75 s`, `--turbo` conversion `1.12 s` (both from the `aebd6c1` session logs; the boot conversion code is unchanged in `4621a66`) |
| `pack_v6` `O_DIRECT` VMM load per rank | `11.01–14.74 s` | not re-measured | not re-measured | `92.29–92.36 GiB` at `6.73–9.00 GB/s` (`v1.2.0`) |
| Sharded BF16 KV pool | `2,097,152` tok | `2,097,152` tok | `2,097,152` tok | `~11.0 GiB/rank` (`5.53 GiB/rank` per `1M` tok; 64-bit tail-page GPU test PASS at `2M` and `2.5M`) |
| Opt-in expanded KV pool | `2,621,440` tok | same | same | `~13.8 GiB/rank` via `--kv-cache-tokens 2621440` |

`/v1/models` reports `max_model_len = 1048576` and `/metrics` reports `vllm:kv_cache_size_tokens 2097152`. (`kimi-serve` CLI defaults are `--max-model-len 262144` with `--kv-cache-tokens` matching `--max-model-len`.)

---

## 5. Single-Node GB10 Component Measurements (`sm_121a`)

All `sm_121a` CUDA kernels in `build/libkimi_fast.so` compile with **`0` warnings** and **`0 B` spill stores / `0 B` spill loads**.

### A. `dspark_tree/` (`libdspark_tree.a`) — Real `DSpark` + `exlr8-vocab` Weights

Measured on a single GB10 node (`B = 12`, `kv = 128`, 14 `sm_121a` kernels):

| Configuration | `fc` + 5-Layer DSpark | `lm_head` | Top-256 + `SpecTree` | Total (1-node) |
|---|---:|---:|---:|---:|
| **TP6 slice (1-pass, `B=12`)** | `211 µs` + `2,236 µs` | `840 µs` (`240.4 GB/s`) | `56 µs` + `142 µs` | **3.484 ms** |
| **TP6 slice (2-pass Beam-Tree)** | `211 µs` + `2,236 µs` + `3,353 µs` | `840 µs` | `56 µs` + `142 µs` | **6.947 ms** |
| TP1 unsharded (1-pass, `3.6 GB`) | `1,188 µs` + `10,172 µs` | `5,180 µs` | `63 µs` + `144 µs` | 16.75 ms |

#### Draft-only `W6A8` DSpark layers (default, lossless `KL = 0`)

What it does:

- `dspark_tree_init` (always requested by the engine) requantizes the 5 layers' `q/k/v/o/gate/up/down` MXFP8 weights on-GPU to MXFP6 `E2M3` tiles (`6.25` bits/weight, layout of `include/kimi_turbo_w6a8.cuh`).
- It runs them on `mma.sync ... kind::mxf8f6f4 .e4m3.e2m3`.
- `w_fc`, the draft `lm_head` and every target weight are unchanged.
- The target verifies every draft token, so served outputs are identical; only draft speed and draft agreement change.

Measured 2026-12-08 on a single GB10 node with real `Kimi-K3.1-Pro-DSpark` weights:

| DSpark layer weights | Bits/weight | TP6-slice 5 layers (`B=12`, `kv=128`) | Depth-1 draft top-1 = MXFP8 | `p(top-1)`-weighted agreement | Final hidden cos vs MXFP8 |
|---|---:|---:|---:|---:|---:|
| MXFP8 (previous default) | 8.25 | `2,311 µs` | — | — | — |
| MXFP8, stochastic rounding (noise-floor control) | 8.25 | — | `53.6–61.4%` | `75.2–78.4%` | `0.944–0.954` |
| **W6A8 `e4m3 × e2m3` (default)** | **6.25** | **`1,857 µs`** (`−454 µs`; draft step `3.023 → 2.578 ms`) | **`67.6–74.4%`** | **`84.1–87.0%`** | **`0.979–0.982`** |
| W4A8 `e4m3 × e2m1` (rejected) | 4.25 | — | `27.1–38.6%` | `41.8–54.5%` | `0.718–0.812` |

**Agreement method**

- 3 input regimes (embedding contexts, 5× embedding taps through `fc`, random taps) over 4 tokenized texts, `207` drafts each, every variant on the same inputs.
- A single node has no real target taps, so these inputs are off-distribution: the MXFP8 drafter predicts the real next token only `2.4–5.8%` of the time and is mostly low-confidence.
- In this regime even an equally valid MXFP8 encoding of the same BF16 weights (stochastic instead of nearest rounding) keeps only `53.6–61.4%` top-1 agreement. That is the noise floor.
- W6A8 stays inside that MXFP8 noise floor (the drafter's own `E[accepted]` moves `1.089 → 1.091`, `0.994 → 1.005`, `0.990 → 0.981`).
- W4A8 is far outside it, also with `o_proj`/`down_proj` kept MXFP8 (`38.6–51.2%`) or only `q/k/v` in W4 (`33.8–45.9%`).

**Exactness (`test_dspark_tree` TEST 6)**

- The GPU quantizer equals `turbo_w6_quant_block32` bit for bit.
- The W6A8 GEMV equals the MXFP8 GEMV on the exactly expanded weights (`0` BF16 diffs, `M = 1/7/16/23`, fine and wide launch paths, residual epilogue).
- The 20 TP6-slice layer GEMVs are bandwidth bound: `1,584 → 1,202 µs` (`0.759×`, byte ratio `0.758`, `233 GB/s` for both formats).

**Memory**

- Production layer weights (ranks `0..3`): `351.9 → 266.6 MiB`.
- After a successful init the engine releases the MXFP8 layer storage: the whole layer arena on the safetensors path, or the `pack_v6` `SEC_DSPARK` slabs that hold only layer tensors.
- On the real `rank2.kimi` pack that is `286.0 MiB` (`MemAvailable +283 MiB`).
- `65.9 MiB` of layer tensors share a `128 MiB` slab with `markov_w2` and stay mapped, so the net saving there is `~19 MiB`/rank.
- Draft trees are identical before and after the release (eager and graph replay).

**TP6 head compaction** (`build/test_dspark_head_compact`, real `rank2.kimi`, 2026-12-08)

- With the sharded `fc` each rank reads only its `w_fc` rows.
- The engine copies those rows (`1,184 × 35,840`), the fc scales, both norms, the confidence head and both Markov matrices into one `361.8 MiB` `cudaMalloc` arena and releases the rest.
- All `926.0 MiB` of `SEC_DSPARK` slabs are returned (head `512.0` + layers `414.0 MiB`).
- MemAvailable: `-369.2` (arena) `+506.9` (head slabs) `+411.8 MiB` (layer slabs) = `+549.5 MiB`, vs `+283 MiB` for the layer-only release above.
- Compacted tensors equal the pack byte for byte, and drafts are bit-identical (`6/6` C=1 trees, chunked ingest / single pass / graph replay).
- The median C=1 draft step (1 new tap) is unchanged: `2,691.8 → 2,697.1 µs`.

### B. `ctx_v6/` (`libkimi_ctx_v6.a`) — Exact `1M` Sharded Context & Certified Sub-Page DSA Pruning

Measured on a single GB10 node (CUDA events; exact BF16 KV = **`5.53 GiB/rank`** per `1M` tokens across 6 Sparks vs `33.00 GiB/rank` replicated). `ctx_v6/test_ctx_v6` TEST 5 (warm, back-to-back, page-topic keys; Exhaustive and Pruned are both exact):

| Context Config | `M` | Exhaustive DSA | Pruned DSA (Pruned %) | Tree-MLA (6-Rank Merge) | Exactness |
|---|---:|---:|---:|---:|---|
| `8K` Replicated | 1 | `82.0 µs` | `82.1 µs` (`0.0%`) | `237.7 µs` (n/a) | `0/2048` diffs |
| `64K` Replicated | 8 | `533.1 µs` | `207.8 µs` (`90.2%`) | `322.6 µs` (n/a) | `0/2048` diffs |
| `262K` Replicated | 1 | `381.6 µs` | `169.4 µs` (`90.5%`) | `241.7 µs` (n/a) | `0/2048` diffs |
| **`1M` Sharded (1/6/rank)** | **1** | `294.0 µs` | **`155.1 µs`** (`90.5%`) | **`199.1 µs`** (`22.5 µs` / `4.3 µs`) | **`0/2048` diffs** |
| **`1M` Sharded (1/6/rank)** | **8** | `1,302.0 µs` | **`341.4 µs`** (`90.5%`) | **`334.3 µs`** (`22.5 µs`) | **`0/2048` diffs** |

How certified pruning works:

- It uses 64-token sub-pages: each sub-page stores an 8-bit box + ball certificate inside the page box (`400 B`, `1600 B/page`).
- Every code is checked against the exact device decode when it is built, so `min(box, ball)` per head remains a strict FP32 upper bound with rounding slack.
- Seeds are the top sub-pages by bound, followed by an exact seed threshold, a sub-page filter, and a persistent scorer over a compact work list.
- Scores are bit-identical to the strided pipeline.
- Metadata is `49.3 MiB/rank` (page + sub-page) at `1M` sharded and `98.5 MiB/rank` at `2M` (`+25.0` / `+50.0 MiB` over page bounds).

Cold-L2 A/B (`ctx_v6/bench_ctx_v6_prune`, 96 MiB L2 flush before every call, `v1.2.0` → this build; every case `0/2048` diffs on all M rows vs exhaustive):

| Keys | Context | `M` | `v1.2.0` pruned (pruned %) | Now pruned (pruned %) | Now exhaustive |
|---|---|---:|---:|---:|---:|
| page-topic | `1M` sharded r0 | 1 / 6 / 8 | `551` / `756` / `885 µs` (`90.5%`) | **`211` / `342` / `392 µs`** (`90.6%`) | `317` / `1,038` / `1,358 µs` |
| temporal (~85-tok topics) | `1M` sharded r0 | 1 / 6 / 8 | `825` / `3,138` / `3,956 µs` (`0.0%`) | **`199` / `369` / `415 µs`** (`87.6%`) | `315` / `1,039` / `1,364 µs` |
| temporal | `262K` replicated | 1 / 6 / 8 | `1,017` / `4,363` / `5,636 µs` (`0.0%`) | **`252` / `481` / `579 µs`** (`87.5%`) | `449` / `1,488` / `2,034 µs` |
| real L3 weights | `262K` replicated | 1 / 6 / 8 | `1,050` / `4,197` / `5,467 µs` (`0.0%`) | **`315` / `1,465` / `1,972 µs`** (`58.9` / `20.6` / `15.8%`) | `421` / `1,488` / `2,008 µs` |
| real L3 weights | `1M` sharded r0 | 1 / 6 / 8 | `825` / `2,965` / `3,728 µs` (`0.0%`) | `370` / `1,157` / `1,462 µs` (`~5%`) | `302` / `1,056` / `1,353 µs` |
| random (worst case) | `1M` sharded r0 | 1 / 6 / 8 | `801` / `2,949` / `3,687 µs` (`0.0%`) | `417` / `1,206` / `1,523 µs` (`0.0%`) | `337` / `1,046` / `1,366 µs` |

- Page-topic keys stay at `~90.6%`: one topic per 256-token page already makes page bounds as tight as per-block certificates can get.
- Where pruning cannot help (random, `~5%` real-weight at `1M`), the bound and seed pass cost up to `+270 µs` over the new exhaustive path, but every case is still `1.9–3.2×` faster than `v1.2.0`.
- "real L3 weights" projects synthetic topic hidden states through the real layer-3 indexer `wk` / `k_norm` / `wq_b` / `weights_proj`; it is not a long-context KV capture.

### C. `sched_v7/` (`libkimi_sched_v7.a`) — Continuous Batching (`C=1..16`) & Radix Prefix Cache

- **0-Byte KDA Pointer-Swap Commit:** **`4.2 µs`** mean latency (`0` bytes of `71 MiB/seq` KDA state copied).
- **8-Session Interleaved Batch vs Isolated Reference (6 survivors, 2 mid-flight cancellations):** `0` KDA bit-diffs, `0` conv bit-diffs, `0` MLA KV bit-diffs, `0` Philox RNG diffs, `0` leaked slots/pages.
- **Exact Prefix-Tree Cache (4 concurrent agents × `4K` shared prefix):** `3.29×` KV page reduction (`21` vs `69` pages), `0` KDA/conv/MLA KV bit-diffs vs cold prefill, `0` stalls on `32,768`-token (128-block) single-request soak with 16 KDA slots, `0` leaks across 100-cycle stress soak.
- **Sharded KV Pool Sizing (6× 128 GB GB10):** Verified `2.0M` exact BF16 (`~11.0 GiB/rank`), opt-in `2.5M` (`~13.8 GiB/rank`), scheduler address space up to `4.0M` (`22.09 GiB/rank`) on larger-RAM topologies.

- **`--turbo` Foveated-EDV provenance isolation (Test 7):**
  - A sequence marked by `sched_v7_seq_disable_prefix_publish` registers no further KV page or KDA checkpoint, at `256`-token prefill boundaries and decode boundaries alike, through `C=1 → C=2` batched `→ C=1` transitions (unmarked control: `4/4` blocks, marked: `2/4`).
  - A root-only commit onto a boundary before the mark still registers its block, and that block stays matchable with its KDA checkpoint.
  - The mark clears only on release and re-allocation of the slot.

### D. Default-Mode Z2B-MXFP8 Dense Decode Weights (Lossless)

Measured with `bench/test_z2b_engine_wire` on the real `pack_v6` shards (all layers in sequence, before and after boot compression; every entry point bit-identical):

| Tensor set | Rank | Before → after | Per decode step |
|---|---:|---|---|
| KDA `qkvg` + `f_a` + `b` (6-segment launch) | 4 | `273.5 → 247.9 µs`/layer (`M=6`) | together with `o_proj` and `lm_head`: `-1.8 / -2.2 / -2.5 ms` at `M=1 / 6 / 16` |
| `o_proj` | 4 | `66.6 → 63.5 µs`/layer | (included above) |
| `lm_head` shard | 4 | `885 → 761 µs` (`M=6`) | (included above) |
| MLA `q_a` + `kv_a` + `g_proj` + indexer `wk` | 3 | `141.3 / 141.5 / 143.7 → 126.5 / 125.5 / 129.1 µs`/layer (`M=1 / 6 / 16`) | `-0.35 / -0.38 / -0.35 ms` |
| MoE `up_proj` + layer-0 dense `gate` + `up` | 4 | `up_proj` `-2.0..-2.9 µs`/layer behind the decode L2 prefetch; dense `-36..-65 µs` | `-0.22..-0.31 ms` at `M=1 / 6` |

- **Boot and memory (rank 2, all sets):** `490` tensors Z2B (`1` kept MXFP8) in `2.64 s`, MemAvailable net `+681 MiB`. Live rank-0 boot in the `aebd6c1` `v1.3.0` benchmark session: `490` tensors, `6774.8 → 5947.7 MiB`, `2.75 s`.
- **Wide verification:** `-1.9 / -5.3 / -40.5 ms` per step at `24 / 48 / 64` rows (MoE `up_proj`: `+0.5 / -3.3 / -5.4 ms`).
- **Prefill** per 512-row chunk: `qkvg` `2020 → 1414 µs`, `up_proj` `157 → 108 µs`.
- **Kept MXFP8 (no faster from Z2B):** MoE `down_proj`, layer-0 dense `down`, MLA `q_b`, indexer `wq_b` and `weights_proj`.

### E. `--turbo` Weight Profile and Foveated-EDV MoE (Lossy)

**Profile `2` (HYBRID, default)**

- `69` KDA `qkvg` tensors `W4A8` (`e4m3 × e2m1`); `400` other dense tensors and `lm_head` `W6A8` (`e4m3 × e2m3`, native `sm_121a` FP6).
- W6 is about `10×` lower rel_L2 (`~100×` lower MSE) than W4 against MXFP8; see [turbo-w6a8.md](turbo-w6a8.md).
- Live boot: MXFP8 `7.03 GiB → W4 2.00 + W6 2.38 GiB` in `1.12 s`.
- `test_turbo_nvfp4 --pack-rank 2` frees `2.26 GiB`/rank (profile `0`: `3.26`, profile `1`: `1.35 GiB`).

**Foveated-EDV MoE** (`build/test_edv_moe`, `rank2.kimi`, `M=6`, synthetic sigmoid top-16 routing with `U ≈ 55.5`, `path_prob = 0.75^r`)

| Cap | Cold-L2 MoE per layer |
|---|---:|
| full (off) | `277.3 µs` |
| `36` (default) | `195.3 µs` |
| `32` | `185.4 µs` |
| `28` | `178.0 µs` |
| `24` | `144.2 µs` |

- The armed dispatch kernel takes `10.8 µs` (unarmed `5.1 µs`).
- Row 0 is bit-identical in `480/480` real-layer runs, and the kernel's rewritten ids and gates match the host reference bit for bit (`360` cases).
- Draft-row MoE rel_L2 vs full top-16 at cap `32`: `0.16` (row 1), `0.50–0.71` (rows 2..5).
- The end-to-end `--turbo` numbers in Sections 1–2 include EDV; its isolated end-to-end effect was not archived.

### F. `v1.4` alpha (component only, not measured end-to-end)

None of these has a 6-node run yet. Cold L2 means a read-only `256 MiB` flush before each timed call.

**Decode collectives** (`comm_v5/build/test_comm_v5 --bench-grid`, CX-7 loopback, p50, all outputs hash-identical
to `v1.3.0`)

| Collective | Rows | `v1.3.0` | `v1.4` alpha |
|---|---|---:|---:|
| `c_ms` (routed all-reduce + norm/quant) | `M=6` | `51.6 µs` | `43.8 µs` |
| `c_ms` | `M=16` | `95.9 µs` | `77.8 µs` |
| `c_ms` | `M=48` | `282.0 µs` (3 calls) | `181.8 µs` (1 call) |
| `c_attn` (BF16 all-reduce + residual) | `M=16` | `73.5 µs` | `70.2 µs` |
| `c_attn` | `M=48` | `181.6 µs` | `165.8 µs` |
| `c_aux` (shared-expert column reduce) | `M=48` | `148.0 µs` (3 calls) | `128.6 µs` (2 calls) |

**`--turbo` wide W4A8 rows** (`build/test_turbo_nvfp4`, `rank4.kimi`, real layer-1 slices, `M=48`)

| Tensor | `v1.3.0` (3 × 16-row launches) | `v1.4` alpha (one launch) | MXFP8 |
|---|---:|---:|---:|
| `kda_qkvg` | `430.9 µs` | `259.9 µs` | `337.8 µs` |
| `o_proj` | `116.6 µs` | `57.2 µs` | `79.7 µs` |
| `moe_down_proj` | `57.2 µs` | `30.5 µs` | `67.4 µs` |
| `moe_up_proj` | `51.0 µs` | `28.5 µs` | `66.4 µs` |

- WK8 / WK16 launches over `3–4` activation tiles were `1.3–2×` slower than 16-row launches (`qkvg` `M=48`:
  `876 / 577 µs`), so `49..64` rows run as two launches of up to `32` rows.

**`--turbo` BF16-wire `c_ms`** (`comm_v5` Test 17, 6-rank sim mesh, `M = 1..16`)

- The sum equals the host BF16 rank-order sum bit for bit on every rank; rel_L2 vs the FP32 sum `1.64–1.70e-3`.
- `5.4–5.8%` of the E4M3 outputs are one step off the FP32 path (dequantized rel_L2 `0.90–1.05e-2`).
- Wire bytes per row: `7,168 B` instead of `14,336 B`.

**`--turbo` arena placement** (`build/test_turbo_nvfp4 --pack-rank 4`, 6 keys summed at `M = 1 / 6 / 16 / 48`)

| Copy of the same tiles | Time |
|---|---|
| boot `cudaMalloc` arena | `906 / 916 / 934 / 2350 µs` |
| fresh `cudaMalloc` | `853 / 864 / 880 / 2303 µs` |
| fresh HOST_NUMA | `911 / 924 / 965 / 2439 µs` |
| fresh device VMM | `891 / 900 / 916 / 2334 µs` |

- Outputs are byte-identical on all four. Over three runs the HOST_NUMA copy took `0.94–1.05×` the boot arena's time:
  single allocations of the same type differ by up to `20%`, so page layout matters more than the type.
- MemAvailable gain of the conversion: `+2.38–2.39 GiB` (three runs) vs `+2.23 GiB` with HOST_NUMA arenas.

**Foveated-EDV verify-width sweep** (`build/test_edv_moe rank2.kimi`, `6` real layers, `16` contexts drawn at `M=12`
and reused as row prefixes)

| Rows | Full top-16 | Cap `36` | Cap `32` | Cap `36` rel_L2, renorm → off | Cap `32` rel_L2, renorm → off |
|---|---:|---:|---:|---|---|
| `M=6` | `280.4 µs` | `195.4 µs` | `185.2 µs` | `0.504 → 0.402` | `0.615 → 0.473` |
| `M=8` | `324.5 µs` | `196.4 µs` | `186.2 µs` | `0.590 → 0.459` | `0.675 → 0.512` |
| `M=10` | `363.5 µs` | `197.5 µs` | `188.2 µs` | `0.632 → 0.485` | `0.711 → 0.531` |
| `M=12` | `396.1 µs` | `198.6 µs` | `189.2 µs` | `0.666 → 0.505` | `0.742 → 0.547` |

- Per extra row over 92 layers: full top-16 `+1.774 ms`, cap `36` `+0.049 ms`, cap `32` `+0.061 ms`.
- Renormalization does not change latency or the per-row cosine (minimum `0.842 / 0.809 / 0.808 / 0.776` at cap
  `36`). Row 0 stayed bit-identical in all `2,688` runs.
- The archived `v1.3.0` `quick` runs give `4.05 ± 0.51 ms` per verified row with `--turbo` and `6.59 ± 0.46 ms` in
  default mode (least squares over `25` short-context prompts), so wider `--turbo` verifies still cost about `4 ms`
  per row outside the MoE.

**CompactExpertScales** (`build/test_compact_expert_scales rank5.kimi`, `13` sampled layers, served Pre/Post-WHT
decode path, two runs)

| Rows | Full | Compact |
|---|---|---|
| `M=1` | `95.94` / `95.69 µs` | `96.07` / `96.01 µs` |
| `M=6` | `427.79` / `427.38 µs` | `428.78` / `426.63 µs` |
| `M=16` | `1024.35` / `1025.51 µs` | `1025.29` / `1026.87 µs` |

- `-0.17%` to `+0.33%`, within run-to-run noise. `5303` parity checks, `0` failures.
- SEC_MOE `81.129 → 79.498 GiB`, file `99.10 → 97.35 GB`, MemAvailable after a bridge boot `+1.628` / `+1.732 GiB`.
- `build/kimi_pack_compact` converts `rank5.kimi` in `45.3 s` (`67.4 s` with `--verify`).

---

## 6. Archived Raw JSONs (`results/`)

Complete raw `speedbench` JSON outputs from `v1.3.0`, `v1.2.0`, `v1.1.0`, `v1.0.0`, and earlier development checkpoints are retained under [`results/`](../results/):

| File | Suite | Build | Summary |
|---|---|---|---|
| [`kimi_fast_v130_quick.json`](../results/kimi_fast_v130_quick.json) | `quick` (`C=1`) | **`v1.3.0`** (`4621a66`) | `29.47` med / `29.88` geo tok/s (`+4.8%`), `89.50 ms`/step (`-6.19 ms`), `494.5 ms` TTFT, `30/30` guard, `2/2` sentinels (`0.692%` drift) |
| [`kimi_fast_v130_turbo_quick.json`](../results/kimi_fast_v130_turbo_quick.json) | `quick` (`C=1`, `--turbo`) | **`v1.3.0 --turbo`** (`4621a66`) | `35.23` med / `35.23` geo tok/s (`+7.6%` vs `v1.2.0 --turbo`), `73.08 ms`/step, `547.1 ms` TTFT, `30/30` guard, `2/2` sentinels (`-0.15%` drift) |
| [`kimi_fast_v130_steady_state.json`](../results/kimi_fast_v130_steady_state.json) | `steady_state` (`C=1..16`, `256` tok) | **`v1.3.0`** (`4621a66`) | `35.0 / 44.8 / 58.9 / 83.6 / 89.3` tok/s steady-state (`-0.5%` to `+6.9%`) |
| [`kimi_fast_v130_turbo_steady_state.json`](../results/kimi_fast_v130_turbo_steady_state.json) | `steady_state` (`C=1..16`, `--turbo`) | **`v1.3.0 --turbo`** (`4621a66`) | `39.9 / 45.9 / 64.7 / 81.9 / 83.4` tok/s (`C=8` window not representative, see Section 2A) |
| [`kimi_fast_v130_load.json`](../results/kimi_fast_v130_load.json) | `load` (`C=1..16`, `60 s`/`256` tok) | **`v1.3.0`** (`4621a66`) | `64/64` ok, `28.13 / 34.47 / 46.37 / 60.77 / 61.98` `block_tok_s` |
| [`kimi_fast_v130_turbo_load.json`](../results/kimi_fast_v130_turbo_load.json) | `load` (`C=1..16`, `--turbo`) | **`v1.3.0 --turbo`** (`4621a66`) | `62/62` ok, `32.43 / 32.19 / 46.01 / 60.55 / 56.84` `block_tok_s` |
| [`kimi_fast_v130_longctx.json`](../results/kimi_fast_v130_longctx.json) | `longctx` (`4K..128K`) | **`v1.3.0`** (`4621a66`) | `875 / 880 / 849 / 866 / 854 / 809` tok/s cold (`-0.8%` to `+0.1%`), `0.42–1.38 s` cached |
| [`kimi_fast_v120_quick.json`](../results/kimi_fast_v120_quick.json) | `quick` (`C=1`) | `v1.2.0` | `28.12` med / `28.53` geo tok/s (flat vs `v1.1.0`), `95.69 ms`/step (`-1.71 ms`), `3.15%` sentinel drift, `30/30` guard |
| [`kimi_fast_v120_turbo_quick.json`](../results/kimi_fast_v120_turbo_quick.json) | `quick` (`C=1`, `--turbo`) | `v1.2.0 --turbo` | `32.74` med / `32.84` geo tok/s (`+16.4%`), `81.70 ms`/step, `30/30` guard, `2/2` sentinels (`0.253%` drift), `+3.3 GiB` RAM |
| [`kimi_fast_v120_load.json`](../results/kimi_fast_v120_load.json) | `load` (`C=1..16`, `60 s`/`256` tok) | `v1.2.0` | `62/62` ok, `27.07 / 32.78 / 43.58 / 59.37 / 59.94` tok/s `block_tok_s` |
| [`kimi_fast_v120_steady_state.json`](../results/kimi_fast_v120_steady_state.json) | `steady_state` (`C=1..16`, `256` tok) | `v1.2.0` | `32.8 / 45.0 / 57.2 / 81.9 / 85.4` tok/s steady-state (`+19.9%`–`+32.0%` vs `v1.1.0`) |
| [`kimi_fast_v120_turbo_steady_state.json`](../results/kimi_fast_v120_turbo_steady_state.json) | `steady_state` (`C=1..16`, `--turbo`) | `v1.2.0 --turbo` | `32.9 / 40.6 / 60.6 / 84.2 / 83.1` tok/s steady-state (`78.0 ms`/step @ `C=1`) |
| [`kimi_fast_v120_longctx.json`](../results/kimi_fast_v120_longctx.json) | `longctx` (`4K..128K`) | `v1.2.0` | `877 / 879 / 852 / 869 / 861 / 812` tok/s cold (`+16.9–22.8%`, `3.56×` @ `128K` vs `v1.0.0`, `1.02 s` cached) |
| [`kimi_fast_v110_quick.json`](../results/kimi_fast_v110_quick.json) | `quick` (`C=1`) | `v1.1.0` | `28.28` med / `28.81` geo tok/s, `501 ms` TTFT, `longctx` `24.68` (`+12.2%`), `30/30` guard |
| [`kimi_fast_v110_load.json`](../results/kimi_fast_v110_load.json) | `load` (`C=1..8`) | `v1.1.0` | `46/46` ok, `27.59 / 30.09 / 37.72 / 47.74` tok/s block agg (`+22–29%` at `C=2/4`) |
| [`kimi_fast_v110_longctx.json`](../results/kimi_fast_v110_longctx.json) | `longctx` (`4K..128K`) | `v1.1.0` | `750 / 749 / 726 / 716 / 701 / 662` tok/s cold (`2.91×` @ `128K`, `1.02 s` cached) |
| [`kimi_fast_v100_quick.json`](../results/kimi_fast_v100_quick.json) | `quick` (`C=1`) | `v1.0.0` | `27.99` med / `28.43` geo tok/s, `502 ms` TTFT, `30/30` guard |
| [`kimi_fast_v100_load.json`](../results/kimi_fast_v100_load.json) | `load` (`C=1..8`) | `v1.0.0` | `42/42` ok, `27.73 / 24.67 / 29.22 / 42.92` tok/s block agg |
| [`kimi_fast_v82_quick.json`](../results/kimi_fast_v82_quick.json) | `quick` (`C=1`) | `v0.8.2` | `20.95` med / `20.96` geo tok/s, `827 ms` TTFT, `30/30` guard |
| [`kimi_fast_v8_load.json`](../results/kimi_fast_v8_load.json) | `load` (`C=1..16`) | `v0.8.1` | `52/52` ok, `19.76 / 24.31 / 27.07 / 33.56` tok/s (`262K` repl.) |
| [`kimi_fast_v8_longctx.json`](../results/kimi_fast_v8_longctx.json) | `longctx` (`4K..32K`) | `v0.8.1` | `323–358` tok/s cold prefill (`262K` repl.) |
| [`kimi_fast_v7_quick.json`](../results/kimi_fast_v7_quick.json) | `quick` (`C=1`) | `v0.7.0` | `18.65` med / `19.30` geo tok/s, `848 ms` TTFT, `30/30` guard |
| [`kimi_fast_v6_prose_quick.json`](../results/kimi_fast_v6_prose_quick.json) | `prose` (`n=8`) | `v0.6` | `18.60` med / `18.71` geo tok/s, `884 ms` TTFT |
| [`kimi_fast_v4_b6_quick.json`](../results/kimi_fast_v4_b6_quick.json) | `quick` (`C=1`) | `v0.4.0` | `20.99` med / `22.28` geo tok/s, `2,166 ms` TTFT (`B=6` DSpark) |
| [`baseline_tessera_wave7a_quick.json`](../results/baseline_tessera_wave7a_quick.json) | `quick` (`C=1`) | Reference baseline | `18.48` med / `18.61` geo tok/s, `679 ms` TTFT, `66.7 s` boot |

---

## 7. Reproduce the `v1.3.0` runs

**What to set up first** (all in [running.md](running.md)):

- The same environment: versions, network and system settings, including the `2200 MHz` clock cap, headless boot
  and the `comm_v5` proxy at normal priority (sections 12 to 14).
- The pinned weights, with both checksum commands passing (section 2).
- The `v1.3.0` build on all 6 nodes, with matching SHA-256 (section 3). The numbers were measured on `4621a66`;
  `v1.3.0` differs only in `4` `--turbo` prefill kernels (see [About the measured commit](#at-a-glance-v130)).
- A packed `rank{r}.kimi` on every node that passes `kimi_pack_v6 --verify ... --verify-tensors` (section 2).
  Without it the engine keeps plain MXFP8 (no Z2B), which is not what we measured.
- `scripts/cluster_6x.sh` and `scripts/probe_steady_state.py` from a checkout of `main` (they were added after
  `v1.3.0`), and `speedbench` at commit `e95a638` (section 5).

**Tools.** `speedbench` is `0.3.0` at commit `e95a638b5f92d26cc0724e7941abb8053cde3e20`. Our runs used that tree
plus one local change that only adds an optional `longctx --salt-nonce` flag, which they did not pass. The probe's
measurement code is the one we ran. Added after `v1.3.0`: its command line, the window flag, and a hard failure
(exit `1`, `"ok": false`) on any HTTP error, SSE `error` frame, or stream without `[DONE]` and `finish_reason`.

**One boot per mode.** Start a fresh cluster with `scripts/cluster_6x.sh start` (or `start --turbo`), run the
suites below in this order against that one boot, count rank-log errors, and stop. `longctx` runs in default mode
only. The suites took `23 min` in default mode and `12 min` with `--turbo`.

Run the suites on rank 0's node (or through the tunnel), from the `speedbench` checkout:

```bash
cd ~/speedbench
LABEL=kimi_fast_v130          # kimi_fast_v130_turbo for the --turbo boot
URL=http://127.0.0.1:8199

# 1. Steady-state concurrent decode, C=1..16. Exit status 1 means a stream failed: rerun on a fresh boot.
python3 ~/kimi-fast-tools/scripts/probe_steady_state.py --url "$URL" \
  --conc 1,2,4,8,16 --max-tokens 256 --out /tmp/${LABEL}_steady_state.json

# 2. Quick single-stream screen + 30-item quality guard
python3 -m speedbench run --url "$URL" --mode quick --label "$LABEL" \
  --metrics --quality-guard --out /tmp/${LABEL}_quick.json

# 3. Long-context cold and cached prefill, 4K to 128K (default mode only)
python3 -m speedbench longctx --url "$URL" --contexts 4k,8k,16k,32k,64k,128k --reps 1 \
  --label "$LABEL" --metrics --out /tmp/${LABEL}_longctx.json

# 4. Mixed-arrival load, C=1..16, 60 s per level
python3 -m speedbench load --url "$URL" --conc 1,2,4,8,16 --duration 60 --max-tokens 256 \
  --label "$LABEL" --metrics --out /tmp/${LABEL}_load.json
```

Then save every rank log, count its error lines (ours had `0` on all 6 ranks), and stop the cluster. Run this on the
machine that holds `~/kimi-cluster.conf`. A log that cannot be read is reported as such, never as `0` errors:

```bash
cd ~/kimi-fast-tools
mkdir -p ~/kimi-run-logs
for r in 0 1 2 3 4 5; do
  if scripts/cluster_6x.sh --config ~/kimi-cluster.conf logs "$r" 1000000 >~/kimi-run-logs/rank$r.log; then
    printf 'rank %s: %s error lines\n' "$r" "$(grep -ciE 'fatal|error|segfault|abort|mismatch|cuda err' ~/kimi-run-logs/rank$r.log)"
  else
    echo "rank $r: log NOT read (node unreachable or log missing)"
  fi
done
scripts/cluster_6x.sh --config ~/kimi-cluster.conf stop
```

**Archiving.** The files under `results/` are the raw outputs with the client host name replaced by `node-0` and the
engine, version, commit, hardware and mode metadata filled in. No measured value was changed.
