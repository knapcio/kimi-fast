# `kimi-fast`

A standalone C++17 + CUDA (`sm_121a`) + `libibverbs` + Rust inference engine for
[Kimi-K3.1-Pro (`exlr8-k1p5`)](https://huggingface.co/kindlingai/Kimi-K3.1-Pro-exlr8-k1p5) with the public
[DSpark](https://huggingface.co/Inferact/Kimi-K3.1-Pro-DSpark) speculative drafter on a 6× NVIDIA DGX Spark
(Blackwell GB10, dual-rail 200G RoCE) cluster. Dense weights use MXFP8 with FP8 activations, KV cache is exact
6-way sharded BF16, and greedy / coupled FP64 Gumbel-Max verification leaves the target model's outputs unchanged
([precision contract](docs/quality.md)).

**Current version: v1.3.0 (unreleased release candidate, measured on `4621a66`).** Latest tagged release: v1.2.0
(2026-12-08).
[Changelog](CHANGELOG.md) · [Benchmarks](docs/benchmarks.md) · [Architecture](docs/architecture.md) ·
[Quality](docs/quality.md) · [Running it](docs/running.md) · [Credits](CREDITS.md)

## Modes

- **Default (lossless, `0`-ULP / `KL = 0`):** Z2B-MXFP8 v2 (`Z2B-v2`) is `0`-ULP bit-exact vs raw MXFP8 in
  same-build component verification, so outputs equal the same build's MXFP8 engine. At boot, `490` dense decode tensors
  (KDA `qkvg` + `f_a` + `b`, MLA `q_a` + `kv_a` + `g_proj` + indexer `wk`, `o_proj`, MoE `up_proj`, layer-0 dense
  `gate` + `up`, `lm_head`) are re-encoded as lossless Z2B-MXFP8 (`2.64 s`, `+681 MiB`/rank net). The DSpark drafter
  runs its 5 layers as draft-only `W6A8` (`-0.45 ms`/step; the target still verifies every token) and keeps only its
  TP6 `w_fc` rows (`+550 MiB`/rank). The `C=1` verify horizon adapts to draft confidence, and DSA attention prunes
  with certified 64-token sub-page bounds (`0/2048` diffs).
- **`--turbo` (opt-in, lossy):** dense decode weights in profile `2`: `W4A8` for the `69` KDA `qkvg` tensors and native
  `sm_121a` FP6 `W6A8` for the other `400` tensors and `lm_head` (W6 has about `100×` lower MSE than W4). Foveated-EDV
  MoE caps each MoE layer at `36` unique experts in `C=1` tree verify; row 0 stays exact, and a request that commits
  a filtered draft row stops publishing to the prefix caches. Run your own quality gate before relying on it.

## Headline numbers

6× NVIDIA DGX Spark, release defaults (`pack_v6`, `DSpark`, `1M` context / `2M` exact BF16 KV), measured with
[`knapcio/speedbench`](https://github.com/knapcio/speedbench) on commit `4621a66`. Raw JSON outputs live in
[`results/`](results/); full tables, the `v1.2.0` comparison and methodology are in
[docs/benchmarks.md](docs/benchmarks.md). Each table below uses one protocol; numbers are not compared across tables.

**`speedbench quick`** (30 prompts + 2 sentinels, `c1`, `T=0`, 160 tokens, thinking on, `effort=low`; median decode
tok/s per category; [`results/kimi_fast_v130_quick.json`](results/kimi_fast_v130_quick.json),
[`results/kimi_fast_v130_turbo_quick.json`](results/kimi_fast_v130_turbo_quick.json)):

| | prose | code | structured | agentic | multilingual | long context | **all 30** | step |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **v1.3.0 (default, lossless)** | 28.99 | 30.98 | 34.02 | 34.86 | 26.80 | 25.88 | **29.47** | 89.50 ms |
| **v1.3.0 `--turbo`** *(opt-in, lossy)* | 34.55 | 37.29 | 42.25 | 40.71 | 32.70 | 27.38 | **35.23** | 73.08 ms |
| v1.2.0 (default) | 27.85 | 28.79 | 32.55 | 33.17 | 26.29 | 24.76 | 28.12 | 95.69 ms |
| v1.2.0 `--turbo` *(all-W4)* | 31.33 | 34.69 | 34.48 | 34.89 | 32.32 | 27.63 | 32.74 | 81.70 ms |

Default: geomean **29.88 tok/s** (`+4.7%` vs `v1.2.0`), median step `-6.19 ms` (lower on `30/30` prompts) at about the
same tokens per step (`2.718 → 2.695`), median TTFT **`494.5 ms`** (`v1.2.0`: `510.2 ms`, `-15.7 ms`). `--turbo`: geomean
**35.23 tok/s** (`+7.3%` vs `v1.2.0 --turbo`, `+17.9%` vs the `v1.3.0` default), median TTFT `547.1 ms` (`v1.2.0 --turbo`:
`537.5 ms`, `+9.6 ms`). Both modes: `30/30` quality guard, `2/2` identical sentinels (drift `0.692%` default, `-0.15%`
`--turbo`), `0` failed requests, `0/6` rank errors. Cross-release output parity (default `quick` archives, `v1.2.0` vs
`v1.3.0`): `29/30` output hashes are bit-identical; `structured-05` differs in its emitted reasoning (both runs hit the
`160`-token cap), because the speculative verify batch sizes changed between releases and with them the
floating-point reduction order.

**Steady-state concurrent decode** (`probe_steady_state`, `256` tokens, thinking off, `T=0`, all streams together;
aggregate tok/s in the steady window; [`results/kimi_fast_v130_steady_state.json`](results/kimi_fast_v130_steady_state.json),
[`results/kimi_fast_v130_turbo_steady_state.json`](results/kimi_fast_v130_turbo_steady_state.json)):

| | c1 | c2 | c4 | c8 | c16 |
|---|---:|---:|---:|---:|---:|
| **v1.3.0 (default)** | **35.0** | 44.8 | **58.9** | **83.6** | **89.3** |
| **v1.3.0 `--turbo`** | **39.9** | **45.9** | **64.7** | 81.9 † | **83.4** |
| v1.2.0 (default) | 32.8 | 45.0 | 57.2 | 81.9 | 85.4 |

† Steady window of only 3 steps with no full-`C` step; the full-run aggregate is `66.1 tok/s` (`v1.2.0 --turbo`:
`72.3`). Foveated-EDV only applies at `c1`.

**Mixed-arrival load** (`speedbench load`, `60 s` per level, `max_tokens=256`, staggered arrivals with prefill;
`block_tok_s`; [`results/kimi_fast_v130_load.json`](results/kimi_fast_v130_load.json),
[`results/kimi_fast_v130_turbo_load.json`](results/kimi_fast_v130_turbo_load.json)):

| | c1 | c2 | c4 | c8 | c16 |
|---|---:|---:|---:|---:|---:|
| **v1.3.0 (default)** `block_tok_s` | **28.1** | **34.5** | **46.4** | **60.8** | **62.0** |
| **v1.3.0 `--turbo`** `block_tok_s` | **32.4** | **32.2** | **46.0** | **60.6** | **56.8** |
| v1.2.0 (default) `block_tok_s` | 27.1 | 32.8 | 43.6 | 59.4 | 59.9 |
| v1.3.0 (default) TTFT median | 0.50 s | 1.77 s | 2.16 s | 3.93 s | 12.46 s |
| v1.2.0 (default) TTFT median | 0.51 s | 1.80 s | 1.99 s | 4.29 s | 12.98 s |

The default mode is ahead of `v1.2.0` at all five levels. Default `64/64` and `--turbo` `62/62` requests completed
with `0` failures.

**Prefill & prefix cache** (default mode, `4K..128K` via
[`results/kimi_fast_v130_longctx.json`](results/kimi_fast_v130_longctx.json), `speedbench longctx`, one rep with a
random prompt salt):

| context | prompt tok | cold prefill (tok/s) | cold TTFT | cached TTFT | decode step (cold / cached) |
|---|---:|---:|---:|---:|---:|
| 4K | 3,874 | 874.9 | 4.43 s | 0.42 s | — |
| 8K | 8,185 | 879.9 | 9.30 s | 0.80 s | — |
| 16K | 18,035 | 848.7 | 21.25 s | 0.65 s | — |
| 32K | 35,905 | 866.0 | 41.46 s | 0.61 s | 129.8 / 122.7 ms |
| 64K | 71,689 | 854.2 | 83.93 s | 1.38 s | 132.4 / 127.3 ms |
| 128K | 143,462 | 809.4 | 177.24 s | 1.00 s | 132.8 / 129.7 ms |

Cold prefill is within `-0.8%` to `+0.1%` of `v1.2.0` at every size (`128K`: `812.0 → 809.4` tok/s,
`176.68 → 177.24 s`, `+0.3%`); decode step time is `0.5–5.3%` lower. The `4K` cached turn hit the prefix cache in this
run (`3,840` cached tokens); in the `v1.2.0` run it missed.

*Historical, separate protocol:* exact BF16 NIAH at `256K` / `512K` passed `4/4` on `v1.1.0` (cold prefill `563.0` /
`467.1` tok/s, cached TTFT `1.37 s` / `1.77 s`); it has not been re-run since (see
[docs/benchmarks.md](docs/benchmarks.md)).

**Boot, memory, context and quality:**

- **Cold boot:** cluster start to healthy `20.8 s` default (`19.4 s` `--turbo`), including Z2B recompression
  (`2.75 s` on rank 0, measured in the earlier `aebd6c1` session) and boot-gathered prefill replicas. Per-node `pack_v6` `O_DIRECT` VMM load was `11.0–14.7 s` in
  `v1.2.0` and was not re-measured.
- **Memory:** `6.66–7.55 GiB` free unified RAM per node post-boot at `2M` KV with prefill `shared_k2` + `w_router`
  replicas (`v1.2.0`: `5.53–6.18 GiB`); `8.12–9.07 GiB` with `--turbo`. Boot time, `MemAvailable` and rank errors come
  from the live cluster logs of the `4621a66` runs, not from the JSON files.
- **Context:** `1,048,576` tokens per request from a shared `2,097,152`-token exact 6-way sharded BF16 KV pool
  (`--max-model-len 1048576 --kv-cache-tokens 2097152`; CLI default `--max-model-len 262144`; up to `2.5M` KV opt-in;
  64-bit tail-page GPU test verified at `2M` and `2.5M` with `0` stray writes).
- **Quality & serving:** `30/30` guard pass and `2/2` identical sentinels in both modes, `0/6` rank errors across all
  suites; `GET /health_generate` liveness probe and incremental SSE `tool_calls.arguments` streaming; `0` compiler
  warnings and `0 B` spills across all `sm_121a` kernels; `51/51` Rust server tests and `15/15` `comm_v5` tests pass.

## Quick start

This repository contains engine code only — no model weights. Download the checkpoints directly from Hugging Face:

```bash
hf download kindlingai/Kimi-K3.1-Pro-exlr8-k1p5 --local-dir ~/models/Kimi-K3.1-Pro-exlr8-k1p5
hf download Inferact/Kimi-K3.1-Pro-DSpark --local-dir ~/models/Kimi-K3.1-Pro-DSpark
```

Build the core library and Rust OpenAI server (requires CUDA for `sm_121a`, `libibverbs`, and Rust >= 1.88):

```bash
make -j$(nproc)
(cd front && cargo build --release --locked)
```

Launch rank 0 (and ranks 1..5 on the remaining nodes) on your isolated RoCE fabric:

```bash
# Replace with your 6 RoCE peer IPv4:port endpoints
PEERS="192.0.2.11:29500,192.0.2.12:29500,192.0.2.13:29500,192.0.2.14:29500,192.0.2.15:29500,192.0.2.16:29500"
VERBS="rocep1s0f0:3,roceP2p1s0f0:3"

./front/target/release/kimi-serve \
  --model ~/models/Kimi-K3.1-Pro-exlr8-k1p5 \
  --draft ~/models/Kimi-K3.1-Pro-DSpark \
  --lib ./build/libkimi_fast.so \
  --host 127.0.0.1 --port 8199 \
  --rank 0 --peers "$PEERS" --verbs "$VERBS" \
  --max-model-len 1048576 --kv-cache-tokens 2097152
```

See [docs/running.md](docs/running.md) for `pack_v6` pre-packing, RoCE fabric requirements, opt-in L2 NVMe prefix
caching, GB10 memory rules, and reproducing the benchmarks.

## Repository layout

| path | language | role |
|---|---|---|
| `front/` | Rust | OpenAI HTTP/SSE server (`kimi-serve`), async scheduler, XTML parser, `/metrics` |
| `include/` | C17 / C++17 | Public C ABIs (`kimi_fast.h`, `kimi_fast_batch.h`), `sm_121a` PTX and loader headers |
| `src/` | C++17 / CUDA | Core 93-layer `libkimi_fast.so` engine and CUDA graph decode/batch paths |
| `prefill_v7/` | C++17 / CUDA | Absorbed sparse MLA, 2-stage TC-DSA, 2-half SP ping-pong, MXFP8 GEMM, MoE prefill |
| `kernels_v5/` | CUDA (`sm_121a`) | Sharded projections, register-resident KDA, Trellis `k1p5` / MXFP8 GEMV |
| `comm_v5/` | C++17 / `ibverbs` | Dual-rail 200G ConnectX-7 RoCE mesh and decode/prefill collectives |
| `ctx_v6/` | C++17 / CUDA | 6-way sharded exact BF16 KV pool and certified DSA page pruning |
| `sched_v7/` | C++17 / CUDA | Continuous batching (`C=1..16`), KDA checkpointing, 256-token Radix Prefix-Tree Cache |
| `pack_v6/` | C++17 | Per-rank `rank{r}.kimi` shards with `O_DIRECT` VMM streaming |
| `nvme_cache_v8/` | C++17 | Opt-in per-node L2 NVMe prefix-tree block cache |
| `dspark_tree/` | C++17 / CUDA | 5-layer GPU `DSpark` drafter, Top-256 Markov shortlist, single-CTA `SpecTree` |
| `spec_boost_v7/` | C++17 / CUDA | Suffix-Automaton (SAM) prompt/context n-gram draft augmentation |
| `bench/` | CUDA / C++17 | Component microbenchmarks and numerical parity tests |
| `results/` | JSON | Archived `knapcio/speedbench` benchmark and guard outputs (`v1.3.0`: `kimi_fast_v130_*.json`) |

## Documentation

| file | contents |
|---|---|
| [docs/benchmarks.md](docs/benchmarks.md) | Full `speedbench` tables, concurrency, prefill, NIAH, boot, and methodology |
| [docs/architecture.md](docs/architecture.md) | System diagram, 93-layer dataflow, RoCE collectives, and memory layout |
| [docs/quality.md](docs/quality.md) | Precision contract, speculative verification exactness, and quality gates |
| [docs/running.md](docs/running.md) | Building, `pack_v6`, cluster launch flags, NVMe cache, and reproducing runs |
| [CHANGELOG.md](CHANGELOG.md) | Release history and verified changes |
| [CREDITS.md](CREDITS.md) | Full acknowledgments for models, formats, research, and tools |
| [NOTICE](NOTICE) | Third-party checkpoint and ecosystem license notices |

## Credits and license

Code in this repository is released under the [MIT License](LICENSE). Model weights and third-party checkpoints are
not distributed here and remain governed by their upstream licenses: **Kimi-K3.1-Pro** (Moonshot AI), the
**`exlr8-k1p5`** checkpoint (Kindling AI & Tessera), and **DSpark** (Inferact & Red Hat AI Speculators).

See [CREDITS.md](CREDITS.md) and [NOTICE](NOTICE) for full acknowledgments.
