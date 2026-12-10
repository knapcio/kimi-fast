# kimi-fast ⚡

**Run Kimi-K3.1-Pro, a 2.8-trillion-parameter model, on six NVIDIA DGX Sparks at TBD-quick-v151 tokens per second (TBD-turbo-quick-v151 tok/s with `--turbo`).**

`kimi-fast` is an inference engine written from scratch for one model on one setup:
[Kimi-K3.1-Pro (`exlr8-k1p5`)](https://huggingface.co/kindlingai/Kimi-K3.1-Pro-exlr8-k1p5) with a public DSpark
drafter, on 6× DGX Spark linked by 200G RoCE. The recommended drafter is
[`firecrab-io/Kimi-K3.1-Pro-DSpark-exlr8-k1p5`](https://huggingface.co/firecrab-io/Kimi-K3.1-Pro-DSpark-exlr8-k1p5),
a version of [Inferact's DSpark](https://huggingface.co/Inferact/Kimi-K3.1-Pro-DSpark) tuned for this checkpoint; the
original drafter works too.
There is no framework underneath: a C++/CUDA engine, raw RDMA networking and a small Rust server that speaks the
OpenAI API.

**Current version: v1.5.1** ·
[Changelog](CHANGELOG.md) · [Benchmarks](docs/benchmarks.md) · [RealMark](docs/realmark.md) · [Running it](docs/running.md) ·
[Architecture](docs/architecture.md) · [Quality](docs/quality.md) · [Credits](CREDITS.md)

## ✨ What you get

- **TBD-quick-v151 tok/s** lossless on a single stream with thinking on (**TBD-turbo-quick-v151 tok/s** with
  `--turbo`), first token in **TBD-ttft-v151**
- **TBD-ss-c16-v151 tok/s** steady-state decode in total when 16 requests run at once
- Prompts are read at about **TBD-prefill-32k-v151 tok/s** (32K tokens), and a follow-up turn on a cached 128K prompt
  starts in about **1 s**
- **1M tokens** of context per request (`2M` shared BF16 KV pool) with **TBD-memavail-v151** free RAM per Spark
- OpenAI-compatible API with streaming, reasoning and tool calls
- A long prompt is read in chunks, so short requests, cancellations and health checks are served while it runs
- Reproducible greedy output for a request that runs alone, under the conditions in
  [docs/quality.md](docs/quality.md#4-reproducibility)
- The whole cluster boots in **TBD-boot-v151** (**TBD-boot-turbo-v151** with `--turbo`)

## 🎛️ Two modes

| | Default | `--turbo` |
|---|---|---|
| **What it does** | Runs the model as is | Stores part of the weights in 4 and 6 bits, skips minor experts on draft tokens, uses BF16 wire for MoE all-reduce, runs attention on tensor cores and the prompt's KDA layers in FP16 |
| **Output** | Unchanged | Can differ from the default mode |
| **Speed, one stream** | TBD-quick-v151 tok/s | TBD-turbo-quick-v151 tok/s |
| **Speed, 16 streams (steady state)** | TBD-ss-c16-v151 tok/s | TBD-turbo-ss-c16-v151 tok/s |

**Default** never changes what the model would say. Draft tokens are always checked by the full model, and the
compressed weights decode to exactly the same bytes. The precision the engine runs at is written down in the
[precision contract](docs/quality.md).

**`--turbo`** is opt-in and lossy. It passes the 30-question `speedbench` guard, finds the needle in `5/5` retrieval
tests at 25K and 98K tokens, and matched `100%` of a long-context agentic [RealMark](docs/realmark.md) lane. That is
not a full benchmark suite, so try it on your own tasks before you rely on it.

## 📊 Numbers

Measured on 6× DGX Spark with [`knapcio/speedbench`](https://github.com/knapcio/speedbench) and
[`scripts/probe_steady_state.py`](scripts/probe_steady_state.py). Raw results are in [`results/`](results/), full
tables and method are in [docs/benchmarks.md](docs/benchmarks.md), and long-context agentic RealMark runs are in
[docs/realmark.md](docs/realmark.md).

### One stream

Median tok/s over 30 prompts, thinking on, 160 tokens each.

| | **all** | first token |
|---|---:|---:|
| **Default** | **TBD-quick-v151** | TBD-ttft-v151 |
| **`--turbo`** *(lossy)* | **TBD-turbo-quick-v151** | TBD-turbo-ttft-v151 |

### Many streams

All streams decode at once, 256 tokens each, no thinking. Total tok/s across all streams in the steady part of the
run.

| streams | 1 | 2 | 4 | 8 | 16 |
|---|---:|---:|---:|---:|---:|
| **Default** | TBD-ss-c1-v151 | TBD-ss-c2-v151 | TBD-ss-c4-v151 | TBD-ss-c8-v151 | TBD-ss-c16-v151 |

### Long prompts

Default mode, one stream. The step is one verify of the draft tree; it produces several tokens.

| context | 2.3K | 16K | 64K | 128K |
|---|---:|---:|---:|---:|
| **Step time** | TBD-step-2k3-v151 | TBD-step-16k-v151 | TBD-step-64k-v151 | TBD-step-128k-v151 |

A cold 32K-token prompt is read at TBD-prefill-32k-v151 tok/s. A follow-up turn on a cached prompt starts in about
1 s.

## 🚀 Quick start

You need 6× DGX Spark on an isolated dual-rail 200G RoCE network, and about 600 GB of free disk per node.
This repository contains the engine only. The weights come from Hugging Face:

```bash
hf download kindlingai/Kimi-K3.1-Pro-exlr8-k1p5 --local-dir ~/models/Kimi-K3.1-Pro-exlr8-k1p5
hf download firecrab-io/Kimi-K3.1-Pro-DSpark-exlr8-k1p5 --local-dir ~/models/Kimi-K3.1-Pro-DSpark-exlr8-k1p5
```

Build the engine and the server (CUDA with `sm_121a` support, `libibverbs`, Rust 1.88 or newer):

```bash
make -j$(nproc)
(cd front && cargo build --release --locked)
```

Start rank 0, then the same command with `--rank 1` to `--rank 5` on the other nodes:

```bash
# Replace with your 6 RoCE peer IPv4:port endpoints
PEERS="192.0.2.11:29500,192.0.2.12:29500,192.0.2.13:29500,192.0.2.14:29500,192.0.2.15:29500,192.0.2.16:29500"
VERBS="rocep1s0f0:3,roceP2p1s0f0:3"

./front/target/release/kimi-serve \
  --model ~/models/Kimi-K3.1-Pro-exlr8-k1p5 \
  --draft ~/models/Kimi-K3.1-Pro-DSpark-exlr8-k1p5 \
  --lib ./build/libkimi_fast.so \
  --host 127.0.0.1 --port 8199 \
  --rank 0 --peers "$PEERS" --verbs "$VERBS" \
  --max-model-len 1048576 --kv-cache-tokens 2097152
```

The API then answers on `http://127.0.0.1:8199/v1/chat/completions`. It has no built-in authentication, so keep
it on localhost or behind a tunnel.

[docs/running.md](docs/running.md) covers the rest: faster boot with pre-packed weights, network requirements,
the optional NVMe prompt cache, memory rules and how to repeat the benchmarks. With pre-packed weights the drafter
comes from the pack files, not from `--draft`: pack the drafter you want to use
([docs/running.md](docs/running.md#choose-the-drafter)).

## 🗺️ What's inside

| path | what it is |
|---|---|
| `front/` | The Rust server: OpenAI API, streaming, chat template, scheduler, `/metrics` |
| `src/`, `kernels_v5/` | The engine itself: all 93 layers as CUDA kernels |
| `prefill_v7/` | Fast prompt reading |
| `comm_v5/` | Networking between the six Sparks over raw RDMA |
| `ctx_v6/` | The context memory, split across the six Sparks |
| `sched_v7/` | Running many requests at once, plus the prompt cache |
| `dspark_tree/`, `spec_boost_v7/` | Speculative decoding: the drafter guesses ahead, the model checks |
| `pack_v6/` | Pre-packed weights for a fast boot |
| `nvme_cache_v8/` | Optional prompt cache on disk |
| `bench/`, `results/` | Component tests and archived benchmark results |
| `scripts/` | Cluster start/stop script, steady-state probe and CI checks |

## 📚 Docs

| file | contents |
|---|---|
| [docs/running.md](docs/running.md) | Building, launching, flags and repeating the benchmarks |
| [docs/benchmarks.md](docs/benchmarks.md) | Every table, the method and comparisons between versions |
| [docs/realmark.md](docs/realmark.md) | Long-context agentic quality and multi-lane RealMark runs (default and `--turbo`) |
| [docs/architecture.md](docs/architecture.md) | How the engine is put together |
| [docs/quality.md](docs/quality.md) | What precision the engine runs at and how exactness is verified |
| [docs/internals.md](docs/internals.md) | What the default mode and `--turbo` do under the hood |
| [CHANGELOG.md](CHANGELOG.md) | What changed in each release |

## 🙏 Credits and license

The code is released under the [MIT License](LICENSE). No model weights are distributed here; they stay under
their upstream licenses.

This engine stands on other people's work: **Kimi-K3.1-Pro** by Moonshot AI, the **`exlr8-k1p5`** checkpoint by
Kindling AI & Tessera, the **DSpark** drafter by Inferact & Red Hat AI Speculators, and its **`exlr8-k1p5`-tuned
version** by firecrab-io. Several kernels of the default mode and of `--turbo` were written by **Neon**. The full list
is in [CREDITS.md](CREDITS.md) and [NOTICE](NOTICE).
