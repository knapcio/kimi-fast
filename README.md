# kimi-fast ⚡

**Run Kimi-K3.1-Pro, a 2.8-trillion-parameter model, on six NVIDIA DGX Sparks at 33 tokens per second (41 tok/s with `--turbo`).**

`kimi-fast` is an inference engine written from scratch for one model on one setup:
[Kimi-K3.1-Pro (`exlr8-k1p5`)](https://huggingface.co/kindlingai/Kimi-K3.1-Pro-exlr8-k1p5) with the public
[DSpark](https://huggingface.co/Inferact/Kimi-K3.1-Pro-DSpark) drafter, on 6× DGX Spark linked by 200G RoCE.
There is no framework underneath: a C++/CUDA engine, raw RDMA networking and a small Rust server that speaks the
OpenAI API.

**Current version: v1.5.0** ·
[Changelog](CHANGELOG.md) · [Benchmarks](docs/benchmarks.md) · [RealMark](docs/realmark.md) · [Running it](docs/running.md) ·
[Architecture](docs/architecture.md) · [Quality](docs/quality.md) · [Credits](CREDITS.md)

## ✨ What you get

- **~33 tok/s** lossless on a single stream with thinking on (**41 tok/s** with `--turbo`), first token in **0.48 s**
- **63–71 tok/s** in total when 8 to 16 requests run at once (about **95 tok/s** steady-state decode)
- Prompts are read at **810–910 tok/s**, and a follow-up turn on a cached 128K prompt starts in about **1 s**
- **1M tokens** of context per request (`2M` shared BF16 KV pool) with **~7 GiB** free RAM per Spark
- OpenAI-compatible API with streaming, reasoning and tool calls
- A long prompt is read in chunks, so short requests, cancellations and health checks are served while it runs
- Reproducible greedy output for a request that runs alone, under the conditions in
  [docs/quality.md](docs/quality.md#4-reproducibility)
- The whole cluster boots in **15–19 s**

## 🎛️ Two modes

| | Default | `--turbo` |
|---|---|---|
| **What it does** | Runs the model as is | Stores part of the weights in 4 and 6 bits, skips minor experts on draft tokens, uses BF16 wire for MoE all-reduce |
| **Output** | Unchanged | Can differ from the default mode |
| **Speed, one stream** | 33.3 tok/s | 41.1 tok/s |
| **Speed, 16 streams** | 65.9 tok/s | 71.4 tok/s |

**Default** never changes what the model would say. Draft tokens are always checked by the full model, and the
compressed weights decode to exactly the same bytes. The precision the engine runs at is written down in the
[precision contract](docs/quality.md).

**`--turbo`** is opt-in and lossy. It passes the 30-question `speedbench` guard, and it passed all 48 long-context
[RealMark](docs/realmark.md) tasks (`100% A+`) when RealMark was last run, on `v1.4.0`. That is not a full benchmark
suite, so try it on your own tasks before you rely on it.

## 📊 Numbers

Measured on 6× DGX Spark with [`knapcio/speedbench`](https://github.com/knapcio/speedbench). Raw results are in
[`results/`](results/), full tables and method are in [docs/benchmarks.md](docs/benchmarks.md), and long-context
agentic RealMark runs (`898.6 A+` default, `874.3 A+` `--turbo`, measured on `v1.4.0` and not re-run for this
release) are in [docs/realmark.md](docs/realmark.md).

### One stream

Median tok/s over 30 prompts, thinking on, 160 tokens each.

| | prose | code | structured | agentic | multilingual | long context | **all** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Default** | 31.3 | 33.6 | 39.9 | 36.4 | 32.3 | 28.5 | **33.3** |
| **`--turbo`** *(lossy)* | 38.1 | 42.5 | 47.6 | 45.1 | 37.4 | 34.1 | **41.1** |

Median time to first token: 0.48 s in both modes.

### Many streams

Requests arrive one after another for 60 s per level, 256 tokens each. Total tok/s across all streams.

| streams | 1 | 2 | 4 | 8 | 16 |
|---|---:|---:|---:|---:|---:|
| **Default** | 30.8 | 36.6 | 47.2 | 63.2 | 65.9 |
| **`--turbo`** *(lossy)* | 36.6 | 40.6 | 51.3 | 63.8 | 71.4 |
| Default, first token | 0.5 s | 1.7 s | 1.8 s | 4.4 s | 10.9 s |

### Long prompts

Default mode. "Cached" is the second turn on the same prompt.

| prompt | read speed | first token, cold | first token, cached |
|---|---:|---:|---:|
| 4K | 879 tok/s | 4.8 s | 2.5 s * |
| 8K | 914 tok/s | 10.0 s | 0.6 s |
| 16K | 876 tok/s | 21 s | 0.7 s |
| 32K | 895 tok/s | 40 s | 0.6 s |
| 64K | 872 tok/s | 82 s | 1.0 s |
| 128K | 814 tok/s | 177 s | 1.1 s |

\* The mean of two repeats: one missed the prompt cache (4.3 s), the other took 0.7 s.

## 🚀 Quick start

You need 6× DGX Spark on an isolated dual-rail 200G RoCE network, and about 600 GB of free disk per node.
This repository contains the engine only. The weights come from Hugging Face:

```bash
hf download kindlingai/Kimi-K3.1-Pro-exlr8-k1p5 --local-dir ~/models/Kimi-K3.1-Pro-exlr8-k1p5
hf download Inferact/Kimi-K3.1-Pro-DSpark --local-dir ~/models/Kimi-K3.1-Pro-DSpark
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
  --draft ~/models/Kimi-K3.1-Pro-DSpark \
  --lib ./build/libkimi_fast.so \
  --host 127.0.0.1 --port 8199 \
  --rank 0 --peers "$PEERS" --verbs "$VERBS" \
  --max-model-len 1048576 --kv-cache-tokens 2097152
```

The API then answers on `http://127.0.0.1:8199/v1/chat/completions`. It has no built-in authentication, so keep
it on localhost or behind a tunnel.

[docs/running.md](docs/running.md) covers the rest: faster boot with pre-packed weights, network requirements,
the optional NVMe prompt cache, memory rules and how to repeat the benchmarks.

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
Kindling AI & Tessera, and the **DSpark** drafter by Inferact & Red Hat AI Speculators. The full list is in
[CREDITS.md](CREDITS.md) and [NOTICE](NOTICE).
