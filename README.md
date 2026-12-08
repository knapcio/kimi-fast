# `kimi-fast`

A standalone C++17 + CUDA (`sm_121a`) + `libibverbs` + Rust inference engine for
[Kimi-K3.1-Pro (`exlr8-k1p5`)](https://huggingface.co/kindlingai/Kimi-K3.1-Pro-exlr8-k1p5) with the public
[DSpark](https://huggingface.co/Inferact/Kimi-K3.1-Pro-DSpark) speculative drafter on a 6× NVIDIA DGX Spark
(Blackwell GB10, dual-rail 200G RoCE) cluster. Dense weights use MXFP8 with FP8 activations, KV cache is exact
6-way sharded BF16, and greedy / coupled FP64 Gumbel-Max verification leaves the target model's outputs unchanged
([precision contract](docs/quality.md)).

**Current release: v1.1.0 (2026-12-08).**
[Changelog](CHANGELOG.md) · [Benchmarks](docs/benchmarks.md) · [Architecture](docs/architecture.md) ·
[Quality](docs/quality.md) · [Running it](docs/running.md) · [Credits](CREDITS.md)

## Headline numbers

6× NVIDIA DGX Spark, release defaults (`pack_v6`, `DSpark`, `1M` context / `2M` exact BF16 KV), measured with
[`knapcio/speedbench`](https://github.com/knapcio/speedbench). Raw JSON outputs live in [`results/`](results/);
full tables and methodology are in [docs/benchmarks.md](docs/benchmarks.md).

**`speedbench quick`** (30 prompts + 2 sentinels, `c1`, `T=0`, 160 tokens, thinking on, `effort=low`; median decode
tok/s per category, [`results/kimi_fast_v110_quick.json`](results/kimi_fast_v110_quick.json)):

| | prose | code | structured | agentic | multilingual | long context | **all 30** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **v1.1.0** | 27.63 | 29.98 | 34.84 | 29.93 | 27.46 | 24.68 | **28.28** |

Overall geomean: **28.81 tok/s**, median TTFT **501 ms**. With thinking off (`c1`, `max_tokens=1024`): prose
**27.8**, code **28.2**, structured **45.3 tok/s**.

**Decode by concurrency** (`c1` is one stream, above `c1` the aggregate; `1M` context / `2M` exact BF16 KV, `0`
failed requests; [`results/kimi_fast_v110_load.json`](results/kimi_fast_v110_load.json)):

| | c1 | c2 | c4 | c8 |
|---|---:|---:|---:|---:|
| steady-state decode (`BatchDSpark`, thinking off, tok/s) | **33.7** | **34.5** | **47.7** | **62.0** |
| mixed-prefill load (`speedbench load`, tok/s) | **27.6** | **30.1** | **37.7** | **47.7** |
| load per-stream median (tok/s) | 30.0 | 19.0 | 11.2 | 7.2 |
| load TTFT median | 0.50 s | 2.01 s | 2.10 s | 3.81 s |

**Prefill & prefix cache** (`4K..128K` via [`results/kimi_fast_v110_longctx.json`](results/kimi_fast_v110_longctx.json),
plus `256K..512K` exact BF16 NIAH `4/4` PASS):

| context | prompt tok | cold prefill (tok/s) | cold TTFT | cached TTFT | decode (tok/s) |
|---|---:|---:|---:|---:|---:|
| 4K | 3,871 | **750.3** | 5.16 s | — | — |
| 8K | 8,182 | **748.6** | 10.93 s | 0.85 s | 25.6 / 22.1 |
| 16K | 18,032 | **725.7** | 24.85 s | 0.65 s | 25.0 / 21.1 |
| 32K | 35,902 | **716.1** | 50.14 s | 0.70 s | 26.6 / 27.2 |
| 64K | 71,686 | **701.0** | 102.26 s | 1.41 s | 25.1 / 25.9 |
| 128K | 143,459 | **662.0** | 216.70 s | 1.02 s | 26.0 / 19.6 |
| 256K *(NIAH)* | 256,058 | **563.0** | 454.8 s | 1.37 s | 32.6 |
| 512K *(NIAH)* | 512,018 | **467.1** | 1,096.2 s | 1.77 s | 29.8 |

**Boot, memory, context and quality:**

- **Cold boot:** `11.1–14.0 s` per-node `O_DIRECT` VMM load (`17.4 s` full 6-node cluster ready; `92.4 GiB`/rank).
- **Memory:** `8.9–9.5 GiB` free unified RAM per node post-boot at `2M` KV; `7.8–9.0 GiB` free during `256K–512K` NIAH.
- **Context:** `1,048,576` tokens per request from a shared `2,097,152`-token exact 6-way sharded BF16 KV pool
  (`--max-model-len 1048576 --kv-cache-tokens 2097152`; CLI default `--max-model-len 262144`; up to `2.5M` KV opt-in).
- **Quality:** `30/30` guard pass, `2/2` identical sentinels (`0.056%` drift), `4/4` `256K–512K` BF16 NIAH pass;
  `0` compiler warnings and `0 B` spills across all `349/349` `sm_121a` kernels; `28/28` Rust server tests pass.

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
