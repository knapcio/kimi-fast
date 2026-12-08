# Benchmarks

All end-to-end serving numbers are measured on the same **6× NVIDIA DGX Spark (Blackwell GB10, `sm_121a`)** cluster (dual-rail 200G ConnectX-7 RoCE via MikroTik CRS812), on the same weights (`kindlingai/Kimi-K3.1-Pro-exlr8-k1p5` + `Inferact/Kimi-K3.1-Pro-DSpark`), using [`knapcio/speedbench`](https://github.com/knapcio/speedbench). Unless noted otherwise, all headline numbers below are **`kimi-fast v1.1.0`** (commit `124fe2c`, 100% compiled defaults, 100% lossless exact BF16 KV) running in its recommended **`1M` native context / `2M` exact 6-way sharded BF16 KV** profile (`--max-model-len 1048576 --kv-cache-tokens 2097152`, `pack_v6` `O_DIRECT` VMM boot).

> **Strict Separation Rule:** Single-node GB10 component measurements (Section 5) are kept strictly separate from full 6-node end-to-end serving numbers (Sections 1–4). Raw JSON files live in [`results/`](../results/).

---

## 1. `speedbench quick` (`v1.1.0`, `C=1`)

Measured with `speedbench run --mode quick --metrics --quality-guard` (`30` prompts across 6 categories + `2` sentinels, `max_tokens=160`, `T=0`, `THINKING ON`, `effort=low`, `warmup_prefill=8192`, `0` failed requests; raw JSON: [`results/kimi_fast_v110_quick.json`](../results/kimi_fast_v110_quick.json)).

| Category | Prompts | Median (`tok/s`) | Geomean (`tok/s`) | Median TTFT | Step / Tok-per-Step |
|---|---:|---:|---:|---:|---:|
| Prose | 8 | 27.63 | 27.51 | 489 ms | 97.1 ms · 2.67 |
| Code | 6 | 29.98 | 29.31 | 501 ms | 97.5 ms · 2.92 |
| Structured | 4 | 34.84 | 34.68 | 507 ms | 97.1 ms · 3.38 |
| Agentic | 4 | 29.93 | 31.96 | 609 ms | 98.7 ms · 2.99 |
| Multilingual | 4 | 27.46 | 27.18 | 499 ms | 96.6 ms · 2.67 |
| Long context | 4 | **24.68** | **24.42** | **695 ms** | **117.7 ms** · 2.70 |
| **Overall** | **30** | **28.28** | **28.81** | **501 ms** | **97.40 ms · 2.789** |

- **Versus `v1.0.0`:** **`+1.04%`** median (`27.99` → **`28.28 tok/s`**), **`+1.34%`** geomean (`28.43` → **`28.81 tok/s`**), **`+1.80%`** token-weighted aggregate (`27.71` → **`28.21 tok/s`**), and **`+12.2%`** on `longctx` decode (`21.99` → **`24.68 tok/s`**, `133.9` → **`117.7 ms/step`**) from the `>2K` sharded decode cliff fix (`KIMI_FAST_SHARDED_DSA_FAST` + sharded `C=1` CUDA graph).
- **Speculative decoding:** **`97.40 ms/step`** median, **`2.789 tok/step`** (`36.2%` accept rate across `4.92` draft tokens/step).
- **Single-stream clean decode (`C=1`, `thinking=off`, `max_tokens=1024`):** **`27.8 tok/s`** prose, **`28.2 tok/s`** code (from-scratch B-Tree + tests), **`45.3 tok/s`** structured.
- **Quality & determinism:** **`30/30` PASS** on `speedbench-guard-v1`, **`2/2` identical-text sentinels** (`0.056%` drift), `0` failed requests.

---

## 2. Concurrency (`v1.1.0`, `C=1..8`)

### A. Mixed-Arrival Load (`speedbench load`, `C=1..8`)

Measured with `speedbench load` (`45 s`/level, `max_tokens=160`, `effort=low`, `1M` context / `2M` exact sharded BF16 KV; raw JSON: [`results/kimi_fast_v110_load.json`](../results/kimi_fast_v110_load.json)). Completed **`46/46`** requests with **`0` failures** across all 6 ranks.

| Conc | OK / Fail | Block Agg (`tok/s`) | Per-Stream Med / Geo | TTFT Med / p90 | Spec (`tok/step` · accept) |
|---:|---:|---:|---:|---:|---:|
| `C=1` | `8 / 0` | **27.59** | `30.03` / `30.33` | `500 ms` / `539 ms` | `2.88` · `39.2%` |
| `C=2` | `10 / 0` | **30.09** (`+22.0%`) | **`18.95`** / `18.62` | `2,010 ms` / `2,300 ms` | `2.20` · `46.0%` |
| `C=4` | `12 / 0` | **37.72** (`+29.1%`) | **`11.21`** / `11.39` | **`2,095 ms`** / `3,722 ms` | `1.91` · `56.1%` |
| `C=8` | `16 / 0` | **47.74** (`+11.2%`) | `7.19` / `7.25` | **`3,813 ms`** / `5,850 ms` | `1.53` · `63.0%` |

- **Versus `v1.0.0`:** `C=2` block **`+22.0%`** (`24.67` → `30.09`) and per-stream median **`+35.0%`** (`14.04` → `18.95`); `C=4` block **`+29.1%`** (`29.22` → `37.72`), per-stream median **`+20.7%`** (`9.29` → `11.21`), TTFT **`-34.5%`** (`3,199` → `2,095 ms`); `C=8` block **`+11.2%`** (`42.92` → `47.74`), TTFT **`-40.0%`** (`6,357` → `3,813 ms`).

### B. Steady-State Concurrent Decode (`BatchDSpark`, `C=1..8`)

Measured separately without staggered prompt-prefill interleaving or window-drain tails (`max_tokens=256`, `T=0`, `enable_thinking=False`, `0` parity diffs):

| Conc | Aggregate Decode (`tok/s`) | Notes |
|---:|---:|---|
| `C=1` | **33.7** | Single-stream reference (`T=0`, no-think) |
| `C=2` | **34.5** | `19.7 tok/s` per stream (`C2_K=4`) |
| `C=4` | **47.7** | `C4_K=3`, expanded 34-slot KDA slab pool |
| `C=8` | **62.0** | `b_cap=8` sharded bucket, 4-entry batch graph cache |

### C. Concurrent Coding-Agent `C=2` (`title + 16K build`, Time-Sliced `prefill_v7`)

Live 6× Spark concurrent `C=2` workload pairing a short `title` request with a `16K`-token `build` prefill under default `KIMI_FAST_CONC_PF_V7=1`:

| Metric | Improvement vs `v1.0.0` | Notes |
|---|---|---|
| `build` (`16K`) TTFT | **`2.30×` faster** (`68.8 s` → `29.9 s`) | Time-sliced `prefill_v7` (`CHUNK=2048`, `DEC_BURST=4`) |
| `title` latency | **`-24.7%`** | Bit-exact output (`0/932` character diffs) |
| Total wall time | **`1.82×` faster** | Eliminates head-of-line blocking between prefill and decode |

---

## 3. Long-Context Prefill, Prefix Cache & `512K` NIAH (`v1.1.0`)

### A. `speedbench longctx` (`4K..128K`, Exact BF16 KV)

Live 6× DGX Spark `speedbench longctx` (`T=0`, `3.612 chars/token`, `1M` context / `2M` exact sharded BF16 KV, 100% compiled defaults; raw JSON: [`results/kimi_fast_v110_longctx.json`](../results/kimi_fast_v110_longctx.json)), comparing cold first-turn prefill against Radix Prefix-Cached second-turn TTFT:

| Context | Prompt tok | Cold Prefill (`tok/s`) | Cold TTFT (vs `v1.0.0`) | Cached TTFT (Hit %) | Cold / Cached Decode |
|---|---:|---:|---:|---:|---:|
| `4K` | 3,871 | **750.3** (`+5.4%`) | `5.16 s` (`5.44 s`) | — | — |
| `8K` | 8,182 | **748.6** (`+6.1%`) | `10.93 s` (`11.60 s`) | **`0.85 s`** (`97.0%`, 12.9×) | `25.6` / `22.1` |
| `16K` | 18,032 | **725.7** (`+10.0%`) | `24.85 s` (`27.33 s`) | **`0.65 s`** (`99.4%`, 38.2×) | `25.0` / `21.1` |
| `32K` | 35,902 | **716.1** (`+21.6%`) | `50.14 s` (`60.99 s`) | **`0.70 s`** (`99.8%`, 71.4×) | `26.6` / **`27.2`** |
| `64K` | 71,686 | **701.0** (`+64.5%`) | `102.26 s` (`168.22 s`) | **`1.41 s`** (`99.6%`, 72.5×) | `25.1` / **`25.9`** |
| `128K` | 143,459 | **662.0** (**`2.91×`**) | **`216.70 s`** (`629.54 s`) | **`1.02 s`** (`99.93%`, **211.6×**) | **`26.0`** / `19.6` |

- At `64K`, cached turn-2 TTFT drops from `12.88 s` in `v1.0.0` to **`1.41 s`** (**`9.1×` faster**).
- At `128K` (`143,459` tok), cold prefill saves **`412.8 s`** (`629.54 s` → **`216.70 s`**, **`2.91×` faster**), and hierarchical + near-tail KDA checkpointing cuts cached turn-2 TTFT to **`1.02 s`** (**`211.6×`** vs cold).

### B. Extended-Context Exact BF16 NIAH (`256K` & `512K`)

Verified live across all 6 Sparks with exact BF16 KV (`1M` context / `2M` KV pool, **`4/4` PASS**, **`7.8–9.0 GiB`** free unified RAM/node throughout):

| Context | Prompt tok | Cold Prefill (`tok/s`) | Cold TTFT | Cached TTFT (Hit %) | Decode (`tok/s`) |
|---|---:|---:|---:|---:|---:|
| `256K` | 256,058 | **563.0** | `454.8 s` | **`1.37 s`** (`99.90%`, **332.7×**) | **32.6** |
| `512K` | 512,018 | **467.1** | `1,096.2 s` | **`1.77 s`** (`99.96%`, **620.8×**) | **29.8** |

---

## 4. Cold Boot & Memory Footprint (`v1.1.0`, nodes `0..5`)

Verified live across all 6 DGX Sparks (`nodes 0..5`) under the recommended launch profile (`--max-model-len 1048576 --kv-cache-tokens 2097152`):

| Metric | Measured (`v1.1.0`) | Scope | Notes |
|---|---|---|---|
| `pack_v6` `O_DIRECT` VMM load | **11.08–13.99 s** | Per rank (`nodes 0..5`) | `92.29–92.36 GiB` at `7.09–8.94 GB/s`; rank 0 `12.03 s` (`8.25 GB/s`) |
| Full 6-node cluster ready | **17.36 s** | All 6 nodes | Cold start to `/v1/models` ready |
| Sharded BF16 KV pool | **2,097,152 tok (`2M`)** | 6-way exact sharded | `~11.0 GiB/rank` (`5.53 GiB/rank` per `1M` tok) |
| Free unified RAM post-boot | **8.89–9.50 GiB** | Per node (`nodes 0..5`) | `9,107–9,725 MiB` free (`2M` KV + 34-slot KDA slab pool; `7.8–9.0 GiB` during `256K–512K` NIAH) |
| Opt-in expanded KV pool | **2,621,440 tok (`2.5M`)** | 6-way exact sharded | `~13.8 GiB/rank` via `--kv-cache-tokens 2621440` |

`/v1/models` reports `max_model_len = 1048576` and `/metrics` reports `vllm:kv_cache_size_tokens 2097152`. (`kimi-serve` CLI defaults are `--max-model-len 262144` with `--kv-cache-tokens` matching `--max-model-len`.)

---

## 5. Single-Node GB10 Component Measurements (`sm_121a`)

All **`349/349`** CUDA kernels across `src/`, `dspark_tree/`, `prefill_v7/`, `ctx_v6/`, and `sched_v7/` compile with **`0` warnings** and **`0 B` stack frame / `0 B` spill stores / `0 B` spill loads**.

### A. `dspark_tree/` (`libdspark_tree.a`) — Real `DSpark` + `exlr8-vocab` Weights

Measured on a single GB10 node (`B = 12`, `kv = 128`, 14 `sm_121a` kernels):

| Configuration | `fc` + 5-Layer DSpark | `lm_head` | Top-256 + `SpecTree` | Total (1-node) |
|---|---:|---:|---:|---:|
| **TP6 slice (1-pass, `B=12`)** | `211 µs` + `2,236 µs` | `840 µs` (`240.4 GB/s`) | `56 µs` + `142 µs` | **3.484 ms** |
| **TP6 slice (2-pass Beam-Tree)** | `211 µs` + `2,236 µs` + `3,353 µs` | `840 µs` | `56 µs` + `142 µs` | **6.947 ms** |
| TP1 unsharded (1-pass, `3.6 GB`) | `1,188 µs` + `10,172 µs` | `5,180 µs` | `63 µs` + `144 µs` | 16.75 ms |

### B. `ctx_v6/` (`libkimi_ctx_v6.a`) — Exact `1M` Sharded Context & Certified DSA Pruning

Measured on a single GB10 node (CUDA events; exact BF16 KV = **`5.53 GiB/rank`** per `1M` tokens across 6 Sparks vs `33.00 GiB/rank` replicated):

| Context Config | `M` | Exhaustive DSA | Pruned DSA (Pruned %) | Tree-MLA (6-Rank Merge) | Exactness |
|---|---:|---:|---:|---:|---|
| `8K` Replicated | 1 | `204.6 µs` | `204.3 µs` (`0.0%`) | `129.5 µs` (n/a) | `0/2048` diffs |
| `64K` Replicated | 8 | `1,426.4 µs` | `643.4 µs` (`90.2%`) | `333.8 µs` (n/a) | `0/2048` diffs |
| `262K` Replicated | 1 | `820.6 µs` | `471.3 µs` (`90.5%`) | `138.3 µs` (n/a) | `0/2048` diffs |
| **`1M` Sharded (1/6/rank)** | **1** | `617.5 µs` | **`523.2 µs`** (`90.5%`) | **`110.6 µs`** (`22.5 µs` / `4.6 µs`) | **`0/2048` diffs** |
| **`1M` Sharded (1/6/rank)** | **8** | `3,538.2 µs` | **`846.6 µs`** (`90.5%`) | **`301.1 µs`** (`22.5 µs`) | **`0/2048` diffs** |

### C. `sched_v7/` (`libkimi_sched_v7.a`) — Continuous Batching (`C=1..16`) & Radix Prefix Cache

- **0-Byte KDA Pointer-Swap Commit:** **`4.2 µs`** mean latency (`0` bytes of `71 MiB/seq` KDA state copied).
- **8-Session Interleaved Batch vs Isolated Reference (6 survivors, 2 mid-flight cancellations):** `0` KDA bit-diffs, `0` conv bit-diffs, `0` MLA KV bit-diffs, `0` Philox RNG diffs, `0` leaked slots/pages.
- **Exact Prefix-Tree Cache (4 concurrent agents × `4K` shared prefix):** `3.29×` KV page reduction (`21` vs `69` pages), `0` KDA/conv/MLA KV bit-diffs vs cold prefill, `0` stalls on `32,768`-token (128-block) single-request soak with 16 KDA slots, `0` leaks across 100-cycle stress soak.
- **Sharded KV Pool Sizing (6× 128 GB GB10):** Verified `2.0M` exact BF16 (`~11.0 GiB/rank`), opt-in `2.5M` (`~13.8 GiB/rank`), scheduler address space up to `4.0M` (`22.09 GiB/rank`) on larger-RAM topologies.

---

## 6. Archived Raw JSONs (`results/`)

Complete raw `speedbench` JSON outputs from `v1.1.0`, `v1.0.0`, and earlier development checkpoints are retained under [`results/`](../results/):

| File | Suite | Build | Summary |
|---|---|---|---|
| [`kimi_fast_v110_quick.json`](../results/kimi_fast_v110_quick.json) | `quick` (`C=1`) | **`v1.1.0`** | `28.28` med / `28.81` geo tok/s, `501 ms` TTFT, `longctx` `24.68` (`+12.2%`), `30/30` guard |
| [`kimi_fast_v110_load.json`](../results/kimi_fast_v110_load.json) | `load` (`C=1..8`) | **`v1.1.0`** | `46/46` ok, `27.59 / 30.09 / 37.72 / 47.74` tok/s block agg (`+22–29%` at `C=2/4`) |
| [`kimi_fast_v110_longctx.json`](../results/kimi_fast_v110_longctx.json) | `longctx` (`4K..128K`) | **`v1.1.0`** | `750 / 749 / 726 / 716 / 701 / 662` tok/s cold (`2.91×` @ `128K`, `1.02 s` cached) |
| [`kimi_fast_v100_quick.json`](../results/kimi_fast_v100_quick.json) | `quick` (`C=1`) | `v1.0.0` | `27.99` med / `28.43` geo tok/s, `502 ms` TTFT, `30/30` guard |
| [`kimi_fast_v100_load.json`](../results/kimi_fast_v100_load.json) | `load` (`C=1..8`) | `v1.0.0` | `42/42` ok, `27.73 / 24.67 / 29.22 / 42.92` tok/s block agg |
| [`kimi_fast_v82_quick.json`](../results/kimi_fast_v82_quick.json) | `quick` (`C=1`) | `v0.8.2` | `20.95` med / `20.96` geo tok/s, `827 ms` TTFT, `30/30` guard |
| [`kimi_fast_v8_load.json`](../results/kimi_fast_v8_load.json) | `load` (`C=1..16`) | `v0.8.1` | `52/52` ok, `19.76 / 24.31 / 27.07 / 33.56` tok/s (`262K` repl.) |
| [`kimi_fast_v8_longctx.json`](../results/kimi_fast_v8_longctx.json) | `longctx` (`4K..32K`) | `v0.8.1` | `323–358` tok/s cold prefill (`262K` repl.) |
| [`kimi_fast_v7_quick.json`](../results/kimi_fast_v7_quick.json) | `quick` (`C=1`) | `v0.7.0` | `18.65` med / `19.30` geo tok/s, `848 ms` TTFT, `30/30` guard |
| [`kimi_fast_v6_prose_quick.json`](../results/kimi_fast_v6_prose_quick.json) | `prose` (`n=8`) | `v0.6` | `18.60` med / `18.71` geo tok/s, `884 ms` TTFT |
| [`kimi_fast_v4_b6_quick.json`](../results/kimi_fast_v4_b6_quick.json) | `quick` (`C=1`) | `v0.4.0` | `20.99` med / `22.28` geo tok/s, `2,166 ms` TTFT (`B=6` DSpark) |
| [`baseline_tessera_wave7a_quick.json`](../results/baseline_tessera_wave7a_quick.json) | `quick` (`C=1`) | Reference baseline | `18.48` med / `18.61` geo tok/s, `679 ms` TTFT, `66.7 s` boot |
