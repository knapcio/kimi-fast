# Benchmarks

All end-to-end serving numbers are measured on the same **6× NVIDIA DGX Spark (GB10 `sm_121a`)** cluster (dual-rail 200G ConnectX-7 RoCE via MikroTik CRS812), on the same weights (`kindlingai/Kimi-K3.1-Pro-exlr8-k1p5` + `Inferact/Kimi-K3.1-Pro-DSpark`), using [`knapcio/speedbench`](https://github.com/knapcio/speedbench).

> **Strict Separation Rule:** Component / single-node GB10 benchmarks are always kept strictly separate from full 6-node end-to-end `speedbench` serving numbers. Archived end-to-end JSONs live under [`results/`](../results/).

---

## 1. End-to-End 6× DGX Spark Serving (`knapcio/speedbench` `run --mode quick --metrics`, `C=1`)

All full `quick` runs (`Tessera Wave 7a`, `v0.4.0`, `v0.7.0`, `v0.8.2`, `v1.0.0`) use identical settings: `mode=quick` (30 measured prompts across 6 categories + 2 sentinels, `max_tokens=160`, `temperature=0.0`, `THINKING ON` with `effort=low`, `conc=1`, `warmup_prefill=8192`, `0` failed requests); the historical `v0.6` prose-only slice measured `n=8` prose prompts + 2 sentinels under the same decoding settings. Cross-session `quick` runs serve as cross-session screens (`speedbench` reserves publishable paired verdicts for interleaved full runs).

| Engine / Build | Cold Boot | `ALL` med / geo (`tok/s`) | `prose` | `code` | `agentic` | `structured` | `multilingual` | `longctx` | `ALL` / `longctx` TTFT | Guard (`30`) | Raw JSON |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Tessera `Wave 7a` (ref config: `512`, `sl=3`) | `66.7 s` | `18.48` / `18.61` | `16.92` | `19.50` | `21.13` | `21.58` | `17.08` | `16.83` | `679 ms` / `7,330 ms` | — | [`baseline_tessera_wave7a_quick.json`](../results/baseline_tessera_wave7a_quick.json) |
| `kimi-fast` `v0.4.0` (`B=6` DSpark) | `~82 s` | `20.99` / `22.28` | `20.74` | `25.01` | `24.24` | `27.14` | `19.37` | `19.71` | `2,166 ms` / `51,377 ms` | — | [`kimi_fast_v4_b6_quick.json`](../results/kimi_fast_v4_b6_quick.json) |
| `kimi-fast` `v0.6` (`prose` slice, `n=8`) | `~16 s` | `18.60` / `18.71` *(prose)* | `18.60` | — | — | — | — | — | `884 ms` / — | — | [`kimi_fast_v6_prose_quick.json`](../results/kimi_fast_v6_prose_quick.json) |
| `kimi-fast` `v0.7.0` (`pack_v6` + `prefill_v7`) | `15.68 s` | `18.65` / `19.30` | `16.44` | `18.65` | `24.65` | `22.54` | `17.97` | `16.03` | `848 ms` / `10,283 ms` | `30/30` | [`kimi_fast_v7_quick.json`](../results/kimi_fast_v7_quick.json) |
| `kimi-fast` `v0.8.2` (initial Wave 2 stack) | `16.1–17.9 s` | `20.95` / `20.96` | `18.60` | `22.56` | `23.87` | `25.21` | `19.81` | `17.25` | `827 ms` / `1,214.1 ms` | `30/30` (`2/2` sent.) | [`kimi_fast_v82_quick.json`](../results/kimi_fast_v82_quick.json) |
| **`kimi-fast` `v1.0.0`** (`commit e9ab27a`, default `1M`/`2M`) | **`~13 s` VMM / `~17 s`** | **`27.99` / `28.43`** | **`27.65`** | **`30.09`** | **`30.15`** | **`34.87`** | **`27.58`** | **`21.99`** | **`502 ms` / `755 ms`** | **`30/30`** (`2/2` sent.) | [`kimi_fast_v100_quick.json`](../results/kimi_fast_v100_quick.json) |

### Key Verified Takeaways (`v1.0.0` vs Tessera `Wave 7a` & `v0.8.2`)
- **Cross-Session Decode Speedup (`v1.0.0` `quick`, 30 prompts, `0` failed, default `1M` ctx / `2M` exact sharded BF16 KV):**
  - **`27.99 tok/s` median / `28.43 tok/s` geomean** (`27.71 tok/s` token-weighted aggregate): **`+51.5%` median vs Tessera Wave 7a** (`18.48 tok/s`) and **`+33.6%` median vs `v0.8.2`** (`20.95 tok/s`).
  - Category medians vs Tessera Wave 7a: `prose` **`+63.4%`** (`16.92` → `27.65`), `structured` **`+61.6%`** (`21.58` → `34.87`), `multilingual` **`+61.5%`** (`17.08` → `27.58`), `code` **`+54.3%`** (`19.50` → `30.09`), `agentic` **`+42.7%`** (`21.13` → `30.15`), `longctx` **`+30.7%`** (`16.83` → `21.99`).
  - **Step Latency & Speculative Acceptance:** **`97.56 ms/step`** median (down from `129.94 ms/step` in `v0.8.2`), **`2.789 tok/step`** (`36.2%` accept rate across `4.92` draft tokens/step).
  - **Pure `C=1` Decode (Fast-30 defaults):** **`31.3 tok/s`** prose / **`42.4 tok/s`** code.
- **Determinism & Quality Guard:** **`30/30` PASS** on `speedbench-guard-v1`, **`2/2` identical-text sentinels** (`0.056%` drift) vs Tessera Wave 7a (`0/2` identical, `5.637%` drift).
- **TTFT (`v1.0.0` 1-shot bulk sharded prefill + Radix Prefix Cache):** **`502 ms`** overall median TTFT (`-26.0%` vs Tessera Wave 7a's `679 ms`, `-39.3%` vs `v0.8.2`'s `827 ms`); `longctx` median TTFT drops **`7,330 ms` → `755 ms` (`9.7×` faster)**.
- **Cold Boot (`pack_v6`, `O_DIRECT` VMM):** **`11.68–13.16 s`** per-rank VMM load (`~13 s` rank 0, **`~17 s`** full 6-node cluster ready; `92.36 GiB` loaded at `7.53–8.48 GB/s`/Spark) — **`~3.9×` faster** than Tessera `Wave 7a` (`66.7 s`).

*(Historical note: `v0.8.2` vs Tessera Wave 7a also showed `+12.66%` (`p = 0.000166`, faster in 6/6 categories) in `speedbench compare`.)*

---

## 2. Live 6× DGX Spark Concurrency, Long-Context & `1M`/`2M` Default Sharded KV Suites (`v1.0.0`)

### A. Continuous Batching (`knapcio/speedbench load` & Steady-State Decode, `v1.0.0`, commit `f59af45`)
Official mixed-arrival `speedbench load` ([`results/kimi_fast_v100_load.json`](../results/kimi_fast_v100_load.json), `C=1/2/4/8`, `--duration 45`, `--max-tokens 160`, `--effort low`, default `1M` context / `2M` exact sharded BF16 KV): **`42/42` completed**, **`0` failed**, **`0` plan-digest mismatches** across all 6 ranks.

| Concurrency | Requests (OK / Fail) | Block Throughput (`tok/s`) | Per-Stream Med / Geo (`tok/s`) | TTFT Med / p90 (`ms`) | Spec (`tok/step` · `drafts/step` · `accept`) |
|---:|---:|---:|---:|---:|---:|
| **`C=1`** | `8 / 0` | **`27.73`** | `30.28` / `30.54` | `499.4` / `552.1` | `2.88` · `4.78` · `39.2%` |
| **`C=2`** | `8 / 0` | **`24.67`** | `14.04` / `15.25` | `1,761.2` / `2,214.4` | `1.66` · `1.30` · `51.3%` |
| **`C=4`** | `10 / 0` | **`29.22`** | `9.29` / `9.93` | `3,198.9` / `4,064.0` | `1.17` · `0.30` · `57.0%` |
| **`C=8`** | `16 / 0` | **`42.92`** | `7.02` / `7.07` | `6,356.5` / `6,513.9` | `1.07` · `0.10` · `63.6%` |

**Steady-State Concurrent Decode (`BatchDSpark`, commit `f59af45`, `max_tokens=128`, `enable_thinking=False`):**
Measured separately from mixed-arrival `speedbench load` (no staggered prompt prefill interleaving or window-drain tails):

| Concurrency | Requests (OK / Fail) | Aggregate Decode (`tok/s`) | Mean Per-Stream (`tok/s`) |
|---:|---:|---:|---:|
| **`C=2`** | `2 / 0` | **`35.69`** | `19.23` |
| **`C=4`** | `4 / 0` | **`41.22`** | `12.50` |
| **`C=8`** | `8 / 0` | **`51.00`** | `6.44` |

*Historical `v0.8.1` archive ([`results/kimi_fast_v8_load.json`](../results/kimi_fast_v8_load.json), `52/52` OK, `0` failures, `262K` replicated mode): `C=1`: `19.76 tok/s` block (`21.10` med), `C=4`: `24.31 tok/s` block (`~32.0` steady-state), `C=8`: `27.07 tok/s` block (`~35.3` steady-state), `C=16`: `33.56 tok/s` block (`~49.3` steady-state).*

### B. Cold vs Prefix-Cached Long Context (`v1.0.0`, Default `1M` Context / `2M` Exact Sharded BF16 KV)
Live 6× DGX Spark `speedbench longctx` (`4K` → `128K`, `3.612 chars/token`, `KIMI_FAST_SHARDED_PF_BULK_KV=1`, `KIMI_PF_MOE_DOWN_PREFETCH=1`):

| Context | Prompt Tokens | Cold TTFT (`s`) | Cold Prefill (`tok/s`) | Cached Tokens (`%`) | Cached TTFT (`s`) | TTFT Speedup | Cold / Cached Decode (`tok/s`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`4K`** | `3,873` | `5.44 s` | **`711.9`** | `3,840` (`99.1%`) | **`0.46 s`** | **`11.8×`** | — |
| **`8K`** | `8,184` | `11.60 s` | **`705.5`** | `7,936` (`97.0%`) | **`1.00 s`** | **`11.6×`** | `20.6` / **`23.2`** |
| **`16K`** | `18,034` | `27.33 s` | **`659.9`** | `17,920` (`99.4%`) | **`0.94 s`** | **`29.1×`** | **`25.6`** / `18.9` |
| **`32K`** | `35,904` | `60.99 s` | **`588.7`** | `35,840` (`99.8%`) | **`1.00 s`** | **`61.0×`** | `19.4` / **`21.6`** |
| **`64K`** | `71,688` | `168.22 s` | **`426.2`** | `69,632` (`97.1%`) | **`12.88 s`** | **`13.1×`** | **`24.1`** / `22.3` |
| **`128K`** | `143,461` | `629.54 s` | **`227.9`** | — | — | — | **`21.9`** / — |

*Historical `v0.8.1` archive ([`results/kimi_fast_v8_longctx.json`](../results/kimi_fast_v8_longctx.json), `4K..32K` replicated): `358.2 / 353.5 / 342.5 / 323.4 tok/s` cold prefill. `v1.0.0` nearly doubles cold prefill speed (`1.82×–2.00×` faster across `4K–32K`) while running directly in `2M` 6-way sharded exact BF16 KV mode.*

### C. Live 6× Spark Cold Boot & Unified-Memory Footprint (`v1.0.0`)
Verified live across all 6 DGX Sparks (`--max-model-len 1048576 --kv-cache-tokens 2097152`):
- **Per-rank `pack_v6` `O_DIRECT` VMM load:** `11.68–13.16 s` across nodes `0..5` (`92.29–92.36 GiB` loaded at `7.53–8.48 GB/s`; rank 0 `12.54–13.04 s`, full 6-node cluster ready in **`~17 s`**).
- **Available unified RAM post-boot (all 6 nodes with `2,097,152` exact BF16 KV allocated):** **`9.51–10.65 GiB`** (`9,736–10,901 MiB`) free per node (`/v1/models` reports `max_model_len = 1048576`; `/metrics` reports `vllm:kv_cache_size_tokens 2097152`).
- **Opt-in expanded pool:** up to **`2.5M`** (`2,621,440`) exact 6-way sharded BF16 KV tokens supported via `--kv-cache-tokens 2621440` on 128 GB GB10 nodes.

---

## 3. Verified Component Measurements on Single GB10 Node (`sm_121a`)

All CUDA kernels across `src/`, `dspark_tree/`, `prefill_v7/`, `ctx_v6/`, and `sched_v7/` compile with **`0` warnings** and **`0 B` stack frame / `0 B` spill stores / `0 B` spill loads**.

### A. `dspark_tree/` (`libdspark_tree.a`) — Real `DSpark` + `exlr8-vocab` Weights
Measured on a single GB10 node (`B = 12`, `kv = 128`, 14 `sm_121a` kernels):

| Configuration | `fc` | 5-layer DSpark | `lm_head` | Top-256 | GPU `SpecTree` | **Total (1-node TP6 slice)** |
|---|---:|---:|---:|---:|---:|---:|
| **TP6 slice (1-pass, `B=12`)** | `211 µs` | `2,236 µs` | `840 µs` (`240.4 GB/s`) | `56 µs` | `142 µs` | **`3.484 ms`** |
| **TP6 slice (2-pass Causal Beam-Tree)** | `211 µs` | `2,236 µs` + `pass2 3,353 µs` | `840 µs` | `56 µs` | `142 µs` | **`6.947 ms`** |
| TP1 unsharded (1-pass, full `3.6 GB`) | `1,188 µs` | `10,172 µs` | `5,180 µs` | `63 µs` | `144 µs` | `16.75 ms` |

### B. `ctx_v6/` (`libkimi_ctx_v6.a`) — Exact `1M` Sharded Context & Certified DSA Pruning
Measured live on a single GB10 node (CUDA events, exact BF16 KV = **`5.53 GiB/rank`** per `1M` tokens across 6 Sparks vs `33.00 GiB/rank` replicated):

| Context Config | `M` | Exhaustive DSA | Certified Pruned DSA | Pruned Pages | 6-Rank Merge | Tree-MLA | Exactness |
|---|---:|---:|---:|---:|---:|---:|---|
| `8K` Replicated | `1` | `204.6 µs` | `204.3 µs` | `0.0%` | n/a | `129.5 µs` | `0/2048` diffs |
| `64K` Replicated | `8` | `1,426.4 µs` | `643.4 µs` | `90.2%` | n/a | `333.8 µs` | `0/2048` diffs |
| `262K` Replicated | `1` | `820.6 µs` | `471.3 µs` | `90.5%` | n/a | `138.3 µs` | `0/2048` diffs |
| **`1M` Sharded (1/6 per rank)** | **`1`** | `617.5 µs` | **`523.2 µs`** | **`90.5%`** | **`22.5 µs`** (`M=1` MLA merge `4.6 µs`) | **`110.6 µs`** | **`0/2048` diffs** |
| **`1M` Sharded (1/6 per rank)** | **`8`** | `3,538.2 µs` | **`846.6 µs`** | **`90.5%`** | **`22.5 µs`** | **`301.1 µs`** | **`0/2048` diffs** |

### C. `sched_v7/` (`libkimi_sched_v7.a`) — Continuous Batching (`C=1..16`) & Radix Prefix Cache
Measured live on a single GB10 node:
- **0-Byte KDA Pointer-Swap Commit:** **`4.2 µs`** mean latency (`0` bytes of 71 MiB/seq KDA state copied).
- **8-Session Interleaved Batch vs Isolated Reference (6 survivors, 2 mid-flight cancellations):** `0` KDA bit-diffs, `0` conv bit-diffs, `0` MLA KV bit-diffs, `0` Philox RNG diffs, `0` leaked slots/pages.
- **Exact Prefix-Tree Cache (4 concurrent agents × 4K shared prefix):** `3.29×` KV page reduction (`21` vs `69` pages), `0` KDA/conv/MLA KV bit-diffs vs cold prefill, `0` stalls on 32,768-token (128-block) single-request soak with 16 KDA slots, `0` leaks across 100-cycle stress soak.
- **Sharded KV Pool Sizing (6× 128 GB GB10):** Live-verified default is **`2.0M` exact BF16** (`~11.0 GiB/rank`, leaving `9.5–10.6 GiB/node` free RAM), with **`2.5M` exact BF16** (`~13.8 GiB/rank`) supported opt-in; the scheduler's theoretical address space extends up to `4.0M` exact BF16 (`22.09 GiB/rank`) on larger-RAM topologies.
