# `kimi-fast`

A standalone C++17 + CUDA (`sm_121a`) + `libibverbs` + Rust inference engine for
[Kimi-K3.1-Pro (`exlr8-k1p5`)](https://huggingface.co/kindlingai/Kimi-K3.1-Pro-exlr8-k1p5) with the public
[DSpark](https://huggingface.co/Inferact/Kimi-K3.1-Pro-DSpark) speculative drafter on a 6× NVIDIA DGX Spark
(Blackwell GB10, dual-rail 200G RoCE) cluster. Dense weights use MXFP8 with FP8 activations, KV cache is exact
6-way sharded BF16, and greedy / coupled FP64 Gumbel-Max verification leaves the target model's outputs unchanged
([precision contract](docs/quality.md)).

**Current release: v1.2.0 (2026-12-08).**
[Changelog](CHANGELOG.md) · [Benchmarks](docs/benchmarks.md) · [Architecture](docs/architecture.md) ·
[Quality](docs/quality.md) · [Running it](docs/running.md) · [Credits](CREDITS.md)

## Headline numbers

6× NVIDIA DGX Spark, release defaults (`pack_v6`, `DSpark`, `1M` context / `2M` exact BF16 KV), measured with
[`knapcio/speedbench`](https://github.com/knapcio/speedbench). Raw JSON outputs live in [`results/`](results/);
full tables and methodology are in [docs/benchmarks.md](docs/benchmarks.md).

**`speedbench quick`** (30 prompts + 2 sentinels, `c1`, `T=0`, 160 tokens, thinking on, `effort=low`; median decode
tok/s per category, [`results/kimi_fast_v120_quick.json`](results/kimi_fast_v120_quick.json)):

| | prose | code | structured | agentic | multilingual | long context | **all 30** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **v1.2.0 (default MXFP8)** | **27.85** | 28.79 | 32.55 | **33.17** | 26.29 | **24.76** | **28.12** |
| **v1.2.0 `--turbo`** *(opt-in, lossy W4A8)* | **31.33** | **34.69** | **34.48** | **34.89** | **32.32** | **27.63** | **32.74** |

Default (exact BF16 KV / MXFP8 dense) overall geomean: **28.53 tok/s** (median **28.12** vs `v1.1.0` `28.28`, flat
overall; per-step latency dropped **-1.71 ms** to **95.69 ms**, while the 4–6 prompt category splits are inconclusive
and this run showed **3.15%** sentinel drift), median TTFT **510 ms**.
Opt-in **`--turbo`** (default OFF; lossy Blackwell TC `W4A8` `e4m3 × e2m1` dense projections requantized on-GPU at boot,
`lm_head` & routed/shared MoE experts untouched, `+3.3 GiB` free RAM/node, [`results/kimi_fast_v120_turbo_quick.json`](results/kimi_fast_v120_turbo_quick.json)):
**32.74** median / **32.84** geomean tok/s (**+16.4%**, **81.70 ms**/step, `30/30` quality guard PASS, `2/2` identical
sentinels at `0.253%` drift, `0/6` rank errors; steady-state `C=4` **60.6**, `C=8` **84.2 tok/s**,
[`results/kimi_fast_v120_turbo_steady_state.json`](results/kimi_fast_v120_turbo_steady_state.json)).
Live default-mode feature probes (`T=0` / `T=0.7`, no-think):
coupled Gumbel-Max `T=0.7` **22.4–25.3 tok/s** (`EXACT_MATCH` on identical seed), Skeleton SAM rename **36.1 tok/s**,
`c1` wide copy (`B=17..64`, 1024 tok) **81.3 tok/s**.

**Decode by concurrency** (`c1` is one stream, above `c1` the aggregate; `1M` context / `2M` exact BF16 KV, `0`
failed requests across `62/62` `speedbench load` requests at `60 s`/level, `max_tokens=256`;
[`results/kimi_fast_v120_load.json`](results/kimi_fast_v120_load.json),
[`results/kimi_fast_v120_steady_state.json`](results/kimi_fast_v120_steady_state.json)):

| | c1 | c2 | c4 | c8 | c16 |
|---|---:|---:|---:|---:|---:|
| steady-state decode (`BatchDSpark`, thinking off, tok/s) | **32.8** *(full 33.3)* | **45.0** | **57.2** | **81.9** | **85.4** |
| mixed-prefill load (`speedbench load` `block_tok_s`) | **27.1** | **32.8** | **43.6** | **59.4** | **59.9** |
| load per-stream geomean (tok/s) | 28.6 | 18.7 | 12.6 | 8.6 | 5.6 |
| load TTFT median | 0.51 s | 1.80 s | 1.99 s | 4.29 s | 12.98 s |

**Prefill & prefix cache** (`4K..128K` via [`results/kimi_fast_v120_longctx.json`](results/kimi_fast_v120_longctx.json),
plus `256K..512K` exact BF16 NIAH `4/4` PASS verified on `v1.1.0`):

| context | prompt tok | cold prefill (tok/s) | cold TTFT | cached TTFT | decode (tok/s) |
|---|---:|---:|---:|---:|---:|
| 4K | 3,872 | **877.2** | 4.41 s | — | — |
| 8K | 8,183 | **879.4** | 9.31 s | 0.81 s | — |
| 16K | 18,033 | **851.7** | 21.17 s | 0.64 s | — |
| 32K | 35,903 | **869.3** | 41.30 s | 0.59 s | 23.6 / 22.2 |
| 64K | 71,687 | **861.0** | 83.26 s | 1.36 s | 19.7 / 21.7 |
| 128K | 143,460 | **812.0** | 176.68 s | 1.02 s | 23.6 / 24.7 |
| 256K *(v1.1.0 NIAH)* | 256,058 | 563.0 | 454.8 s | 1.37 s | 32.6 |
| 512K *(v1.1.0 NIAH)* | 512,018 | 467.1 | 1,096.2 s | 1.77 s | 29.8 |

**Boot, memory, context and quality:**

- **Cold boot:** `11.0–14.7 s` per-node `O_DIRECT` VMM load (`19.3 s` full 6-node cluster ready including boot-gathered
  prefill replicas and `92/92` decode MoE sign factoring).
- **Memory:** `5.53–6.18 GiB` free unified RAM per node post-boot at `2M` KV with prefill `shared_k2` + `w_router`
  replicas enabled (`+3.30 GiB`/rank; falls back automatically in lockstep when RAM is tight).
- **Context:** `1,048,576` tokens per request from a shared `2,097,152`-token exact 6-way sharded BF16 KV pool
  (`--max-model-len 1048576 --kv-cache-tokens 2097152`; CLI default `--max-model-len 262144`; up to `2.5M` KV opt-in;
  64-bit tail-page GPU test verified at `2M` and `2.5M` with `0` stray writes).
- **Quality & serving:** `30/30` guard pass (both default and `--turbo`), `2/2` identical sentinels, `0/6` rank errors across all suites;
  `GET /health_generate` liveness probe and incremental SSE `tool_calls.arguments` streaming;
  `0` compiler warnings and `0 B` spills across all `sm_121a` kernels; `51/51` Rust server tests and `15/15` `comm_v5` tests pass.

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
| `results/` | JSON | Archived `knapcio/speedbench` benchmark and guard outputs |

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
