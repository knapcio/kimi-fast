# Benchmarks

All end-to-end serving numbers are measured on the same **6× NVIDIA DGX Spark (Blackwell GB10, `sm_121a`)** cluster (dual-rail 200G ConnectX-7 RoCE via MikroTik CRS812), on the same weights (`kindlingai/Kimi-K3.1-Pro-exlr8-k1p5` + `Inferact/Kimi-K3.1-Pro-DSpark`), using [`knapcio/speedbench`](https://github.com/knapcio/speedbench). Unless noted otherwise, all headline numbers below are **`kimi-fast v1.0.0`** running in its recommended **`1M` native context / `2M` exact 6-way sharded BF16 KV** profile (`--max-model-len 1048576 --kv-cache-tokens 2097152`, `pack_v6` `O_DIRECT` VMM boot).

> **Strict Separation Rule:** Single-node GB10 component measurements (Section 5) are kept strictly separate from full 6-node end-to-end serving numbers (Sections 1–4). Raw JSON files live in [`results/`](../results/).

---

## 1. `speedbench quick` (`v1.0.0`, `C=1`)

Measured with `speedbench run --mode quick --metrics --quality-guard` (`30` prompts across 6 categories + `2` sentinels, `max_tokens=160`, `T=0`, `THINKING ON`, `effort=low`, `warmup_prefill=8192`, `0` failed requests; raw JSON: [`results/kimi_fast_v100_quick.json`](../results/kimi_fast_v100_quick.json)).

| Category | Prompts | Median (`tok/s`) | Geomean (`tok/s`) | Median TTFT | Step / Tok-per-Step |
|---|---:|---:|---:|---:|---:|
| Prose | 8 | 27.65 | 27.57 | 487 ms | 97.0 ms · 2.67 |
| Code | 6 | 30.09 | 29.39 | 502 ms | 97.6 ms · 2.92 |
| Structured | 4 | 34.87 | 34.80 | 510 ms | 97.0 ms · 3.38 |
| Agentic | 4 | 30.15 | 32.14 | 616 ms | 98.2 ms · 2.99 |
| Multilingual | 4 | 27.58 | 27.25 | 491 ms | 96.2 ms · 2.67 |
| Long context | 4 | 21.99 | 21.71 | 755 ms | 133.9 ms · 2.66 |
| **Overall** | **30** | **27.99** | **28.43** | **502 ms** | **97.56 ms · 2.789** |

- **Speculative decoding & throughput:** **`97.56 ms/step`** median, **`2.789 tok/step`** (`36.2%` accept rate across `4.92` draft tokens/step), `27.71 tok/s` token-weighted aggregate.
- **Single-stream decode (`C=1`, no-think):** **`31.3 tok/s`** prose, **`42.4 tok/s`** code.
- **Quality & determinism:** **`30/30` PASS** on `speedbench-guard-v1`, **`2/2` identical-text sentinels** (`0.056%` drift), `0` failed requests.

---

## 2. Concurrency (`v1.0.0`, `C=1..8`)

### A. Mixed-Arrival Load (`speedbench load`, `C=1..8`)

Measured with `speedbench load` (`45 s`/level, `max_tokens=160`, `effort=low`, `1M` context / `2M` exact sharded BF16 KV; raw JSON: [`results/kimi_fast_v100_load.json`](../results/kimi_fast_v100_load.json)). Completed **`42/42`** requests with **`0` failures** and **`0` plan-digest mismatches** across all 6 ranks.

| Conc | OK / Fail | Block Agg (`tok/s`) | Per-Stream Med / Geo | TTFT Med / p90 | Spec (`tok/step` · accept) |
|---:|---:|---:|---:|---:|---:|
| `C=1` | `8 / 0` | **27.73** | `30.28` / `30.54` | `499 ms` / `552 ms` | `2.88` · `39.2%` |
| `C=2` | `8 / 0` | **24.67** | `14.04` / `15.25` | `1,761 ms` / `2,214 ms` | `1.66` · `51.3%` |
| `C=4` | `10 / 0` | **29.22** | `9.29` / `9.93` | `3,199 ms` / `4,064 ms` | `1.17` · `57.0%` |
| `C=8` | `16 / 0` | **42.92** | `7.02` / `7.07` | `6,357 ms` / `6,514 ms` | `1.07` · `63.6%` |

### B. Steady-State Concurrent Decode (`BatchDSpark`, `C=2..8`)

Measured separately without staggered prompt-prefill interleaving or window-drain tails (`max_tokens=128`, `enable_thinking=False`):

| Conc | OK / Fail | Aggregate Decode (`tok/s`) | Mean Per-Stream (`tok/s`) |
|---:|---:|---:|---:|
| `C=2` | `2 / 0` | **35.69** | 19.23 |
| `C=4` | `4 / 0` | **41.22** | 12.50 |
| `C=8` | `8 / 0` | **51.00** | 6.44 |

---

## 3. Long-Context Prefill & Prefix Cache (`v1.0.0`, `4K..128K`)

Live 6× DGX Spark `speedbench longctx` (`T=0`, `3.612 chars/token`, `1M` context / `2M` exact sharded BF16 KV, `KIMI_FAST_SHARDED_PF_BULK_KV=1`, `KIMI_PF_MOE_DOWN_PREFETCH=1`), comparing cold first-turn prefill against Radix Prefix-Cached second-turn TTFT:

| Context | Prompt tok | Cold Prefill (`tok/s`) | Cold TTFT | Cached TTFT (Hit %) | Cold / Cached Decode |
|---|---:|---:|---:|---:|---:|
| `4K` | 3,873 | **711.9** | 5.44 s | **0.46 s** (`99.1%`, 11.8×) | — |
| `8K` | 8,184 | **705.5** | 11.60 s | **1.00 s** (`97.0%`, 11.6×) | 20.6 / **23.2** |
| `16K` | 18,034 | **659.9** | 27.33 s | **0.94 s** (`99.4%`, 29.1×) | **25.6** / 18.9 |
| `32K` | 35,904 | **588.7** | 60.99 s | **1.00 s** (`99.8%`, 61.0×) | 19.4 / **21.6** |
| `64K` | 71,688 | **426.2** | 168.22 s | **12.88 s** (`97.1%`, 13.1×) | **24.1** / 22.3 |
| `128K` | 143,461 | **227.9** | 629.54 s | — | **21.9** / — |

---

## 4. Cold Boot & Memory Footprint (`v1.0.0`, nodes `0..5`)

Verified live across all 6 DGX Sparks (`nodes 0..5`) under the recommended launch profile (`--max-model-len 1048576 --kv-cache-tokens 2097152`):

| Metric | Measured (`v1.0.0`) | Scope | Notes |
|---|---|---|---|
| `pack_v6` `O_DIRECT` VMM load | **11.68–13.16 s** | Per rank (`nodes 0..5`) | `92.29–92.36 GiB` at `7.53–8.48 GB/s`; rank 0 `12.54–13.04 s` |
| Full 6-node cluster ready | **~17 s** | All 6 nodes | Cold start to `/v1/models` ready |
| Sharded BF16 KV pool | **2,097,152 tok (`2M`)** | 6-way exact sharded | `~11.0 GiB/rank` (`5.53 GiB/rank` per `1M` tok) |
| Free unified RAM post-boot | **9.51–10.65 GiB** | Per node (`nodes 0..5`) | `9,736–10,901 MiB` available with `2M` KV allocated |
| Opt-in expanded KV pool | **2,621,440 tok (`2.5M`)** | 6-way exact sharded | `~13.8 GiB/rank` via `--kv-cache-tokens 2621440` |

`/v1/models` reports `max_model_len = 1048576` and `/metrics` reports `vllm:kv_cache_size_tokens 2097152`. (`kimi-serve` CLI defaults are `--max-model-len 262144` with `--kv-cache-tokens` matching `--max-model-len`.)

---

## 5. Single-Node GB10 Component Measurements (`sm_121a`)

All CUDA kernels across `src/`, `dspark_tree/`, `prefill_v7/`, `ctx_v6/`, and `sched_v7/` compile with **`0` warnings** and **`0 B` stack frame / `0 B` spill stores / `0 B` spill loads**.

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

Complete raw `speedbench` JSON outputs from `v1.0.0` and earlier development checkpoints are retained under [`results/`](../results/):

| File | Suite | Build | Summary |
|---|---|---|---|
| [`kimi_fast_v100_quick.json`](../results/kimi_fast_v100_quick.json) | `quick` (`C=1`) | **`v1.0.0`** | `27.99` med / `28.43` geo tok/s, `502 ms` TTFT, `30/30` guard |
| [`kimi_fast_v100_load.json`](../results/kimi_fast_v100_load.json) | `load` (`C=1..8`) | **`v1.0.0`** | `42/42` ok, `27.73 / 24.67 / 29.22 / 42.92` tok/s block agg |
| [`kimi_fast_v82_quick.json`](../results/kimi_fast_v82_quick.json) | `quick` (`C=1`) | `v0.8.2` | `20.95` med / `20.96` geo tok/s, `827 ms` TTFT, `30/30` guard |
| [`kimi_fast_v8_load.json`](../results/kimi_fast_v8_load.json) | `load` (`C=1..16`) | `v0.8.1` | `52/52` ok, `19.76 / 24.31 / 27.07 / 33.56` tok/s (`262K` repl.) |
| [`kimi_fast_v8_longctx.json`](../results/kimi_fast_v8_longctx.json) | `longctx` (`4K..32K`) | `v0.8.1` | `323–358` tok/s cold prefill (`262K` repl.) |
| [`kimi_fast_v7_quick.json`](../results/kimi_fast_v7_quick.json) | `quick` (`C=1`) | `v0.7.0` | `18.65` med / `19.30` geo tok/s, `848 ms` TTFT, `30/30` guard |
| [`kimi_fast_v6_prose_quick.json`](../results/kimi_fast_v6_prose_quick.json) | `prose` (`n=8`) | `v0.6` | `18.60` med / `18.71` geo tok/s, `884 ms` TTFT |
| [`kimi_fast_v4_b6_quick.json`](../results/kimi_fast_v4_b6_quick.json) | `quick` (`C=1`) | `v0.4.0` | `20.99` med / `22.28` geo tok/s, `2,166 ms` TTFT (`B=6` DSpark) |
| [`baseline_tessera_wave7a_quick.json`](../results/baseline_tessera_wave7a_quick.json) | `quick` (`C=1`) | Reference baseline | `18.48` med / `18.61` geo tok/s, `679 ms` TTFT, `66.7 s` boot |
