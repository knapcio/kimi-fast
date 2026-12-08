# Benchmarks

All end-to-end serving numbers are measured on the same **6× NVIDIA DGX Spark (Blackwell GB10, `sm_121a`)** cluster (dual-rail 200G ConnectX-7 RoCE via MikroTik CRS812), on the same weights (`kindlingai/Kimi-K3.1-Pro-exlr8-k1p5` + `Inferact/Kimi-K3.1-Pro-DSpark`), using [`knapcio/speedbench`](https://github.com/knapcio/speedbench). Unless noted otherwise, all headline numbers below are **`kimi-fast v1.2.0`** (release tag `v1.2.0` / `381f34b`; default `quick`, `load`, and `longctx` archives recorded on `c3e642c`, opt-in `--turbo` `quick` recorded on `a2da53a`; zero `KIMI_*` engine-tuning overrides, exact BF16 KV in default mode) running in its **`1M` native context / `2M` exact 6-way sharded BF16 KV** serving profile (`--max-model-len 1048576 --kv-cache-tokens 2097152 --max-batch-rows 4096 --spec-len 8`, `pack_v6` `O_DIRECT` VMM boot).

> **Strict Separation Rule:** Single-node GB10 component measurements (Section 5) are kept strictly separate from full 6-node end-to-end serving numbers (Sections 1–4). Raw JSON files live in [`results/`](../results/).

---

## 1. `speedbench quick` (`v1.2.0`, `C=1`)

Measured with `speedbench run --mode quick --metrics --quality-guard` (`30` prompts across 6 categories + `2` sentinels, `max_tokens=160`, `T=0`, `THINKING ON`, `effort=low`, `warmup_prefill=8192`, `0` failed requests; raw JSON: [`results/kimi_fast_v120_quick.json`](../results/kimi_fast_v120_quick.json)).

| Category | Prompts | Median (`tok/s`) | Geomean (`tok/s`) | Median TTFT | Step / Tok-per-Step |
|---|---:|---:|---:|---:|---:|
| Prose | 8 | **27.85** | 27.53 | 498 ms | **93.69 ms** · 2.61 |
| Code | 6 | 28.79 | 29.16 | 513 ms | **96.23 ms** · 2.82 |
| Structured | 4 | 32.55 | 32.83 | 514 ms | **96.78 ms** · 3.19 |
| Agentic | 4 | **33.17** | **32.34** | **594 ms** | 101.35 ms · **3.37** |
| Multilingual | 4 | 26.29 | 26.99 | 502 ms | **94.13 ms** · 2.49 |
| Long context | 4 | **24.76** | 24.02 | **678 ms** | **115.86 ms** · **2.71** |
| **Overall** | **30** | **28.12** | **28.53** | **510 ms** | **95.69 ms · 2.718** |

- **Versus `v1.1.0`:** Overall default `C=1` throughput is essentially flat (`28.12` vs `28.28 tok/s` median, `28.53` vs `28.81` geomean). Per-step latency improved on **25 of 30 prompts** (`ALL` median step time `97.40` → **`95.69 ms`**, **`-1.71 ms`**), while legitimate FP32 reduction-order updates shifted `T=0` reasoning trajectories across the short `160`-token thinking prompts (`2.789` → `2.718` tok/step). Individual 4–6 prompt categories shifted in both directions (`code` `-4.0%`, `structured` `-6.6%`, `agentic` `+10.8%`) and cannot be resolved at that sample size given this run's **`3.15%` sentinel drift** (compared to `0.06%` in `v1.1.0`).
- **Live feature probes (`C=1`, no-think, 6× Spark):** `GET /health_generate` `200` (`477 ms`, `1` tok); coupled Gumbel-Max `T=0.7` **`22.37–25.30 tok/s`** (`EXACT_MATCH=True` on identical seed, distinct on different seed); Skeleton SAM code rename **`36.12 tok/s`**; `C=1` wide copy (`B=17..64`, `1024` tok) **`81.31 tok/s`**.
- **Quality & determinism:** **`30/30` PASS** on `speedbench-guard-v1`, **`2/2` identical-text sentinels** (`3.15%` throughput drift), `0` failed requests, `0/6` rank errors.

### Opt-In `--turbo` (`W4A8` Blackwell TC `e4m3 × e2m1`, Default OFF, Lossy)

Measured on the same 6× DGX Spark cluster in a separate `speedbench quick` session with `--turbo` enabled on all 6 ranks (`20.6 s` cluster boot including `0.93 s` on-GPU conversion of `469` dense tensors `7.03 → 3.62 GiB`, `8.30–9.06 GiB` free unified RAM/node, `0/6` rank errors; recorded on `a2da53a`, raw JSON: [`results/kimi_fast_v120_turbo_quick.json`](../results/kimi_fast_v120_turbo_quick.json)):

| Category | Prompts | Default (`tok/s`) | **`--turbo` (`tok/s`)** | Cross-session diff | `--turbo` Step / `tok/step` |
|---|---:|---:|---:|---:|---:|
| Prose | 8 | 27.85 | 31.33 | +12.5% | 79.68 ms · 2.50 |
| Code | 6 | 28.79 | 34.69 | +20.5% | 81.74 ms · 2.98 |
| Structured | 4 | 32.55 | 34.48 *(geo 37.27)* | +5.9% | 83.72 ms · 2.89 |
| Agentic | 4 | 33.17 | 34.89 *(geo 35.55)* | +5.2% | 83.21 ms · 3.04 |
| Multilingual | 4 | 26.29 | 32.32 | +22.9% | 80.06 ms · 2.59 |
| Long context | 4 | 24.76 | 27.63 | +11.6% | 100.27 ms · 2.54 |
| **Overall** | **30** | **28.12** *(geo 28.53)* | **32.74** *(geo **32.84**)* | **`+16.4%`** | **81.70 ms · 2.695** |

- **Quality & steady-state (`--turbo`):** **`30/30` PASS** on `speedbench-guard-v1`, **`2/2` identical-text sentinels (`0.253%` drift)**, `0` failed requests. Steady-state `probe_steady_state` (`256` tok, no-think; raw JSON: [`results/kimi_fast_v120_turbo_steady_state.json`](../results/kimi_fast_v120_turbo_steady_state.json)): `C=1` `78.0 ms`/step (`p10 73.8 ms`, `32.9 tok/s`), `C=4` **`60.6 tok/s`** (`123.3 ms`/step), `C=8` **`84.2 tok/s`** (`159.4 ms`/step). Per-projection `rel_L2` vs BF16 is `0.127–0.130` (vs `0.038–0.040` for default MXFP8); use `--turbo` only when the lossy trade-off is acceptable.

---

## 2. Concurrency (`v1.2.0`, `C=1..16`)

### A. Mixed-Arrival Load (`speedbench load`, `C=1..16`)

Measured with `speedbench load --conc 1,2,4,8,16 --metrics` (`60 s`/level, `max_tokens=256`, `effort=low`, `1M` context / `2M` exact sharded BF16 KV; raw JSON: [`results/kimi_fast_v120_load.json`](../results/kimi_fast_v120_load.json)). Completed **`62/62`** requests with **`0` failures** across all 6 ranks. Values below report `block_tok_s` (windowed `aggregate_tok_s` is `null` because per-chunk usage timestamps are disabled). *(Protocol note: this `v1.2.0` load sweep used `60 s`/level and `max_tokens=256`, whereas the archived `v1.1.0` run used `45 s`/level and `max_tokens=160`. Longer outputs increase `block_tok_s` by themselves, so percentage deltas against `v1.1.0` are omitted here; see Section 2B for the same-protocol `v1.1.0` vs `v1.2.0` concurrency comparison.)*

| Conc | OK / Fail | `block_tok_s` | Per-Stream Med / Geo | TTFT Med / p90 | Spec (`tok/step` · accept) |
|---:|---:|---:|---:|---:|---:|
| `C=1` | `7 / 0` | **27.07** | `27.74` / `28.60` | `505 ms` / `555 ms` | `2.67` · `32.9%` |
| `C=2` | `8 / 0` | **32.78** | `17.87` / `18.67` | **`1,796 ms`** / `2,022 ms` | `2.30` · `34.7%` |
| `C=4` | `12 / 0` | **43.58** | **`12.08`** / **`12.65`** | **`1,986 ms`** / `3,393 ms` | `1.86` · `54.5%` |
| `C=8` | `16 / 0` | **59.37** | **`8.59`** / **`8.60`** | `4,289 ms` / `5,438 ms` | `1.60` · `65.5%` |
| `C=16` | `19 / 0` | **59.94** *(new)* | `4.96` / `5.60` | `12,984 ms` / `13,884 ms` | `1.86` · `54.3%` |

- `C=16` completed `19/19` requests with `0` failures on wide verification (`B <= 48`), sustaining **`59.94` `block_tok_s`**.

### B. Steady-State Concurrent Decode (`BatchDSpark`, `C=1..16`)

Measured separately without staggered prompt-prefill interleaving (`max_tokens=256`, `T=0`, `enable_thinking=False`, `0/6` rank errors — identical protocol to the `v1.1.0` steady-state run; raw JSON: [`results/kimi_fast_v120_steady_state.json`](../results/kimi_fast_v120_steady_state.json)):

| Conc | Steady-State Agg (`tok/s`) | Full Agg (`tok/s`) | Median Step (`ms`) | `tok/step` | Delta vs `v1.1.0` |
|---:|---:|---:|---:|---:|---|
| `C=1` | **32.8** | **33.3** | `94.6 ms` (`p10 90.7 ms`) | `3.12` | `C=1` DSpark graph + MoE WHT |
| `C=2` | **45.0** | **41.7** | `122.0 ms` (`p10 118.6 ms`) | `5.66` | **`+30.5%`** (`34.5` → `45.0`, `5+5` waterfill) |
| `C=4` | **57.2** | **47.2** | `154.4 ms` (`p10 137.3 ms`) | `8.75` | **`+19.9%`** (`47.7` → `57.2`, log-Tree-KDA + waterfill) |
| `C=8` | **81.9** | **69.9** | `173.4 ms` (`p10 169.3 ms`) | `14.21` | **`+32.0%`** (`62.0` → `81.9`, graphed `B<=16` + MoE WHT) |
| `C=16` | **85.4** | **72.6** | `396.0 ms` (`p10 385.1 ms`) | `33.82` | **New** (wide `B<=48` + wide collectives) |

### C. Concurrent Coding-Agent `C=2` (`title + 16K build`, Time-Sliced `prefill_v7`)

Live 6× Spark concurrent `C=2` workload pairing a short `title` request with a `16K`-token `build` prefill under default `KIMI_FAST_CONC_PF_V7=1` (verified on `v1.1.0`):

| Metric | Improvement vs `v1.0.0` | Notes |
|---|---|---|
| `build` (`16K`) TTFT | **`2.30×` faster** (`68.8 s` → `29.9 s`) | Time-sliced `prefill_v7` (`CHUNK=2048`, `DEC_BURST=4`) |
| `title` latency | **`-24.7%`** | Bit-exact output (`0/932` character diffs) |
| Total wall time | **`1.82×` faster** | Eliminates head-of-line blocking between prefill and decode |

---

## 3. Long-Context Prefill, Prefix Cache & `512K` NIAH (`v1.2.0`)

### A. `speedbench longctx` (`4K..128K`, Exact BF16 KV)

Live 6× DGX Spark `speedbench longctx --contexts 4k,8k,16k,32k,64k,128k --reps 1 --metrics` (`T=0`, `3.612 chars/token`, `1M` context / `2M` exact sharded BF16 KV, zero `KIMI_*` overrides; raw JSON: [`results/kimi_fast_v120_longctx.json`](../results/kimi_fast_v120_longctx.json)), comparing cold first-turn prefill against Radix Prefix-Cached second-turn TTFT:

| Context | Prompt tok | Cold Prefill (`tok/s`) | Cold TTFT (vs `v1.1.0`) | Cached TTFT (Hit %) | Cold / Cached Decode |
|---|---:|---:|---:|---:|---:|
| `4K` | 3,872 | **877.2** (`+16.9%`) | **`4.41 s`** (`5.16 s`) | — | — |
| `8K` | 8,183 | **879.4** (`+17.5%`) | **`9.31 s`** (`10.93 s`) | **`0.81 s`** (`97.0%`, 11.5×) | — |
| `16K` | 18,033 | **851.7** (`+17.4%`) | **`21.17 s`** (`24.85 s`) | **`0.64 s`** (`99.4%`, 33.1×) | — |
| `32K` | 35,903 | **869.3** (`+21.4%`) | **`41.30 s`** (`50.14 s`) | **`0.59 s`** (`99.8%`, **69.8×**) | `23.6` / `22.2` |
| `64K` | 71,687 | **861.0** (`+22.8%`) | **`83.26 s`** (`102.26 s`) | **`1.36 s`** (`99.6%`, **61.0×**) | `19.7` / `21.7` |
| `128K` | 143,460 | **812.0** (**`+22.7%`**, `3.56×` vs `v1.0.0`) | **`176.68 s`** (`216.70 s`) | **`1.02 s`** (`99.93%`, **172.5×**) | `23.6` / **`24.7`** |

- At `64K`, cold prefill drops from `102.26 s` (`v1.1.0`) to **`83.26 s`** (`+22.8%`), and cached turn-2 TTFT is **`1.36 s`**.
- At `128K` (`143,460` tok), cold prefill saves another **`40.0 s`** vs `v1.1.0` (`216.70 s` → **`176.68 s`**, **`452.9 s`** faster than `v1.0.0` = **`3.56×`**), with cached turn-2 TTFT at **`1.02 s`** (`172.5×` vs cold) and cached decode at **`24.7 tok/s`**.

### B. Extended-Context Exact BF16 NIAH (`256K` & `512K`, `v1.1.0` Baseline)

Verified live across all 6 Sparks with exact BF16 KV (`1M` context / `2M` KV pool, **`4/4` PASS**, **`7.8–9.0 GiB`** free unified RAM/node throughout; not re-run in `v1.2.0`):

| Context | Prompt tok | Cold Prefill (`tok/s`) | Cold TTFT | Cached TTFT (Hit %) | Decode (`tok/s`) |
|---|---:|---:|---:|---:|---:|
| `256K` | 256,058 | **563.0** | `454.8 s` | **`1.37 s`** (`99.90%`, **332.7×**) | **32.6** |
| `512K` | 512,018 | **467.1** | `1,096.2 s` | **`1.77 s`** (`99.96%`, **620.8×**) | **29.8** |

---

## 4. Cold Boot & Memory Footprint (`v1.2.0`, nodes `0..5`)

Verified live across all 6 DGX Sparks (`nodes 0..5`) under the recommended launch profile (`--max-model-len 1048576 --kv-cache-tokens 2097152`):

| Metric | Measured (`v1.2.0`) | Scope | Notes |
|---|---|---|---|
| `pack_v6` `O_DIRECT` VMM load | **11.01–14.74 s** | Per rank (`nodes 0..5`) | `92.29–92.36 GiB` at `6.73–9.00 GB/s` |
| Full 6-node cluster ready | **19.3 s** | All 6 nodes | Includes boot-gathered prefill replicas (`+3.30 GiB`/rank) & `92/92` decode MoE sign factoring (`15.39 MiB`) |
| Sharded BF16 KV pool | **2,097,152 tok (`2M`)** | 6-way exact sharded | `~11.0 GiB/rank` (`5.53 GiB/rank` per `1M` tok; 64-bit tail-page GPU test PASS at `2M` & `2.5M`) |
| Free unified RAM post-boot | **5.53–6.18 GiB** | Per node (`nodes 0..5`) | With `2M` KV + prefill `shared_k2`/`w_router` replicas active (estimated `~8.9–9.5 GiB` free when replicas are skipped) |
| Opt-in expanded KV pool | **2,621,440 tok (`2.5M`)** | 6-way exact sharded | `~13.8 GiB/rank` via `--kv-cache-tokens 2621440` |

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

`dspark_tree_init` (always requested by the engine) requantizes the 5 layers' `q/k/v/o/gate/up/down` MXFP8 weights on-GPU to MXFP6 `E2M3` tiles (`6.25` bits/weight, layout of `include/kimi_turbo_w6a8.cuh`) and runs them on `mma.sync ... kind::mxf8f6f4 .e4m3.e2m3`; `w_fc`, the draft `lm_head` and every target weight are unchanged. The target verifies every draft token, so served outputs are identical; only draft speed and draft agreement change. Measured 2026-12-08 on one GB10 (`Spark_03`) with real `Kimi-K3.1-Pro-DSpark` weights:

| DSpark layer weights | Bits/weight | TP6-slice 5 layers (`B=12`, `kv=128`) | Depth-1 draft top-1 = MXFP8 | `p(top-1)`-weighted agreement | Final hidden cos vs MXFP8 |
|---|---:|---:|---:|---:|---:|
| MXFP8 (previous default) | 8.25 | `2,311 µs` | — | — | — |
| MXFP8, stochastic rounding (noise-floor control) | 8.25 | — | `53.6–61.4%` | `75.2–78.4%` | `0.944–0.954` |
| **W6A8 `e4m3 × e2m3` (default)** | **6.25** | **`1,857 µs`** (`−454 µs`; draft step `3.023 → 2.578 ms`) | **`67.6–74.4%`** | **`84.1–87.0%`** | **`0.979–0.982`** |
| W4A8 `e4m3 × e2m1` (rejected) | 4.25 | — | `27.1–38.6%` | `41.8–54.5%` | `0.718–0.812` |

- **Agreement method:** 3 input regimes (embedding contexts, 5× embedding taps through `fc`, random taps) over 4 tokenized texts, `207` drafts each, every variant on the same inputs. A single node has no real target taps, so these inputs are off-distribution: the MXFP8 drafter predicts the real next token only `2.4–5.8%` of the time and is mostly low-confidence. In this regime even an equally valid MXFP8 encoding of the same BF16 weights (stochastic instead of nearest rounding) keeps only `53.6–61.4%` top-1 agreement. W6A8 stays inside that MXFP8 noise floor (the drafter's own `E[accepted]` moves `1.089 → 1.091`, `0.994 → 1.005`, `0.990 → 0.981`); W4A8 is far outside it, also with `o_proj`/`down_proj` kept MXFP8 (`38.6–51.2%`) or only `q/k/v` in W4 (`33.8–45.9%`).
- **Exactness (`test_dspark_tree` TEST 6):** the GPU quantizer equals `turbo_w6_quant_block32` bit for bit, and the W6A8 GEMV equals the MXFP8 GEMV on the exactly expanded weights (`0` BF16 diffs, `M = 1/7/16/23`, fine and wide launch paths, residual epilogue). The 20 TP6-slice layer GEMVs are bandwidth bound: `1,584 → 1,202 µs` (`0.759×`, byte ratio `0.758`, `233 GB/s` for both formats).
- **Memory:** production layer weights (ranks `0..3`) `351.9 → 266.6 MiB`. After a successful init the engine releases the MXFP8 layer storage: the whole layer arena on the safetensors path, or the `pack_v6` `SEC_DSPARK` slabs that hold only layer tensors. On the real `rank2.kimi` pack that is `286.0 MiB` (`MemAvailable +283 MiB`); `65.9 MiB` of layer tensors share a `128 MiB` slab with `markov_w2` and stay mapped, so the net saving there is `~19 MiB`/rank. Draft trees are identical before and after the release (eager and graph replay).
- **TP6 head compaction (`build/test_dspark_head_compact`, real `rank2.kimi`, 2026-12-08):** with the sharded `fc` each rank reads only its `w_fc` rows, so the engine copies those rows (`1,184 × 35,840`), the fc scales, both norms, the confidence head and both Markov matrices into one `361.8 MiB` `cudaMalloc` arena and releases the rest. All `926.0 MiB` of `SEC_DSPARK` slabs are returned (head `512.0` + layers `414.0 MiB`); MemAvailable `-369.2` (arena) `+506.9` (head slabs) `+411.8 MiB` (layer slabs) = `+549.5 MiB`, vs `+283 MiB` for the layer-only release above. Compacted tensors equal the pack byte for byte, drafts are bit-identical (`6/6` C=1 trees, chunked ingest / single pass / graph replay), and the median C=1 draft step (1 new tap) is unchanged: `2,691.8 → 2,697.1 µs`.

### B. `ctx_v6/` (`libkimi_ctx_v6.a`) — Exact `1M` Sharded Context & Certified Sub-Page DSA Pruning

Measured on a single GB10 node (CUDA events; exact BF16 KV = **`5.53 GiB/rank`** per `1M` tokens across 6 Sparks vs `33.00 GiB/rank` replicated). `ctx_v6/test_ctx_v6` TEST 5 (warm, back-to-back, page-topic keys; Exhaustive and Pruned are both exact):

| Context Config | `M` | Exhaustive DSA | Pruned DSA (Pruned %) | Tree-MLA (6-Rank Merge) | Exactness |
|---|---:|---:|---:|---:|---|
| `8K` Replicated | 1 | `82.0 µs` | `82.1 µs` (`0.0%`) | `237.7 µs` (n/a) | `0/2048` diffs |
| `64K` Replicated | 8 | `533.1 µs` | `207.8 µs` (`90.2%`) | `322.6 µs` (n/a) | `0/2048` diffs |
| `262K` Replicated | 1 | `381.6 µs` | `169.4 µs` (`90.5%`) | `241.7 µs` (n/a) | `0/2048` diffs |
| **`1M` Sharded (1/6/rank)** | **1** | `294.0 µs` | **`155.1 µs`** (`90.5%`) | **`199.1 µs`** (`22.5 µs` / `4.3 µs`) | **`0/2048` diffs** |
| **`1M` Sharded (1/6/rank)** | **8** | `1,302.0 µs` | **`341.4 µs`** (`90.5%`) | **`334.3 µs`** (`22.5 µs`) | **`0/2048` diffs** |

Certified pruning uses 64-token sub-pages: each sub-page stores an 8-bit box + ball certificate inside the
page box (`400 B`, `1600 B/page`). Every code is checked against the exact device decode when it is built,
so `min(box, ball)` per head remains a strict FP32 upper bound with rounding slack. Seeds are the top sub-pages
by bound, followed by an exact seed threshold, a sub-page filter, and a persistent scorer over a compact
work list. Scores are bit-identical to the strided pipeline. Metadata is `49.3 MiB/rank` (page + sub-page) at
`1M` sharded and `98.5 MiB/rank` at `2M` (`+25.0` / `+50.0 MiB` over page bounds).

Cold-L2 A/B (`ctx_v6/bench_ctx_v6_prune`, 96 MiB L2 flush before every call, `v1.2.0` → this build; every case
`0/2048` diffs on all M rows vs exhaustive):

| Keys | Context | `M` | `v1.2.0` pruned (pruned %) | Now pruned (pruned %) | Now exhaustive |
|---|---|---:|---:|---:|---:|
| page-topic | `1M` sharded r0 | 1 / 6 / 8 | `551` / `756` / `885 µs` (`90.5%`) | **`211` / `342` / `392 µs`** (`90.6%`) | `317` / `1,038` / `1,358 µs` |
| temporal (~85-tok topics) | `1M` sharded r0 | 1 / 6 / 8 | `825` / `3,138` / `3,956 µs` (`0.0%`) | **`199` / `369` / `415 µs`** (`87.6%`) | `315` / `1,039` / `1,364 µs` |
| temporal | `262K` replicated | 1 / 6 / 8 | `1,017` / `4,363` / `5,636 µs` (`0.0%`) | **`252` / `481` / `579 µs`** (`87.5%`) | `449` / `1,488` / `2,034 µs` |
| real L3 weights | `262K` replicated | 1 / 6 / 8 | `1,050` / `4,197` / `5,467 µs` (`0.0%`) | **`315` / `1,465` / `1,972 µs`** (`58.9` / `20.6` / `15.8%`) | `421` / `1,488` / `2,008 µs` |
| real L3 weights | `1M` sharded r0 | 1 / 6 / 8 | `825` / `2,965` / `3,728 µs` (`0.0%`) | `370` / `1,157` / `1,462 µs` (`~5%`) | `302` / `1,056` / `1,353 µs` |
| random (worst case) | `1M` sharded r0 | 1 / 6 / 8 | `801` / `2,949` / `3,687 µs` (`0.0%`) | `417` / `1,206` / `1,523 µs` (`0.0%`) | `337` / `1,046` / `1,366 µs` |

Page-topic keys stay at `~90.6%`: one topic per 256-token page already makes page bounds as tight as
per-block certificates can get. Where pruning cannot help (random, `~5%` real-weight at `1M`), the bound
and seed pass cost up to `+270 µs` over the new exhaustive path, but every case is still `1.9–3.2×` faster
than `v1.2.0`. "real L3 weights" projects synthetic topic hidden states through the real layer-3 indexer
`wk` / `k_norm` / `wq_b` / `weights_proj`; it is not a long-context KV capture.

### C. `sched_v7/` (`libkimi_sched_v7.a`) — Continuous Batching (`C=1..16`) & Radix Prefix Cache

- **0-Byte KDA Pointer-Swap Commit:** **`4.2 µs`** mean latency (`0` bytes of `71 MiB/seq` KDA state copied).
- **8-Session Interleaved Batch vs Isolated Reference (6 survivors, 2 mid-flight cancellations):** `0` KDA bit-diffs, `0` conv bit-diffs, `0` MLA KV bit-diffs, `0` Philox RNG diffs, `0` leaked slots/pages.
- **Exact Prefix-Tree Cache (4 concurrent agents × `4K` shared prefix):** `3.29×` KV page reduction (`21` vs `69` pages), `0` KDA/conv/MLA KV bit-diffs vs cold prefill, `0` stalls on `32,768`-token (128-block) single-request soak with 16 KDA slots, `0` leaks across 100-cycle stress soak.
- **Sharded KV Pool Sizing (6× 128 GB GB10):** Verified `2.0M` exact BF16 (`~11.0 GiB/rank`), opt-in `2.5M` (`~13.8 GiB/rank`), scheduler address space up to `4.0M` (`22.09 GiB/rank`) on larger-RAM topologies.

---

## 6. Archived Raw JSONs (`results/`)

Complete raw `speedbench` JSON outputs from `v1.2.0`, `v1.1.0`, `v1.0.0`, and earlier development checkpoints are retained under [`results/`](../results/):

| File | Suite | Build | Summary |
|---|---|---|---|
| [`kimi_fast_v120_quick.json`](../results/kimi_fast_v120_quick.json) | `quick` (`C=1`) | **`v1.2.0`** | `28.12` med / `28.53` geo tok/s (flat vs `v1.1.0`), `95.69 ms`/step (`-1.71 ms`), `3.15%` sentinel drift, `30/30` guard |
| [`kimi_fast_v120_turbo_quick.json`](../results/kimi_fast_v120_turbo_quick.json) | `quick` (`C=1`, `--turbo`) | **`v1.2.0 --turbo`** | `32.74` med / `32.84` geo tok/s (`+16.4%`), `81.70 ms`/step, `30/30` guard, `2/2` sentinels (`0.253%` drift), `+3.3 GiB` RAM |
| [`kimi_fast_v120_load.json`](../results/kimi_fast_v120_load.json) | `load` (`C=1..16`, `60 s`/`256` tok) | **`v1.2.0`** | `62/62` ok, `27.07 / 32.78 / 43.58 / 59.37 / 59.94` tok/s `block_tok_s` |
| [`kimi_fast_v120_steady_state.json`](../results/kimi_fast_v120_steady_state.json) | `steady_state` (`C=1..16`, `256` tok) | **`v1.2.0`** | `32.8 / 45.0 / 57.2 / 81.9 / 85.4` tok/s steady-state (`+19.9%`–`+32.0%` vs `v1.1.0`) |
| [`kimi_fast_v120_turbo_steady_state.json`](../results/kimi_fast_v120_turbo_steady_state.json) | `steady_state` (`C=1..16`, `--turbo`) | **`v1.2.0 --turbo`** | `32.9 / 40.6 / 60.6 / 84.2 / 83.1` tok/s steady-state (`78.0 ms`/step @ `C=1`) |
| [`kimi_fast_v120_longctx.json`](../results/kimi_fast_v120_longctx.json) | `longctx` (`4K..128K`) | **`v1.2.0`** | `877 / 879 / 852 / 869 / 861 / 812` tok/s cold (`+16.9–22.8%`, `3.56×` @ `128K` vs `v1.0.0`, `1.02 s` cached) |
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
