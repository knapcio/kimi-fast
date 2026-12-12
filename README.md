# kimi-fast ⚡

**Run Kimi-K3.1-Pro, a 2.8-trillion-parameter model, on six NVIDIA DGX Sparks at 35.2 tokens per second (45.7 tok/s with `--turbo`), now with image input.**

`kimi-fast` is an inference engine written from scratch for one model on one setup:
[Kimi-K3.1-Pro (`exlr8-k1p5`)](https://huggingface.co/kindlingai/Kimi-K3.1-Pro-exlr8-k1p5) with a public DSpark
drafter, on 6× DGX Spark linked by 200G RoCE. The recommended drafter is
[`firecrab-io/Kimi-K3.1-Pro-DSpark-exlr8-k1p5`](https://huggingface.co/firecrab-io/Kimi-K3.1-Pro-DSpark-exlr8-k1p5),
a version of [Inferact's DSpark](https://huggingface.co/Inferact/Kimi-K3.1-Pro-DSpark) tuned for this checkpoint by
firecrab-io; the original drafter works too.
There is no framework underneath: a C++/CUDA engine, raw RDMA networking and a small Rust server that speaks the
OpenAI API.

**Current version: v1.6.1** ·
[Changelog](CHANGELOG.md) · [Benchmarks](docs/benchmarks.md) · [RealMark](docs/realmark.md) · [Running it](docs/running.md) ·
[Architecture](docs/architecture.md) · [Quality](docs/quality.md) · [Credits](CREDITS.md)

## ✨ What you get

- **35.2 tok/s** lossless on a single stream with thinking on (**45.7 tok/s** with `--turbo`), first token in
  about **0.5 s**
- **979 points** on a long-context agentic RealMark lane in the lossless mode (`v1.5.2`: 948) and 3.9% less wall
  time, from wide verify steps on copied text that are now sized per sequence
- **74.1 tok/s** in total when 16 requests run at once
- Prompts are read at about **937 tok/s** (32K tokens)
- **1M tokens** of context per request (`2M` shared BF16 KV pool)
- OpenAI-compatible API with streaming, reasoning and tool calls
- **Image input**: PNG and JPEG in chat messages, read by the model's own vision encoder (see "Image input" below)
- A prefix cache that also reuses the partly filled last page of a finished turn, and cached pages with images
- A long prompt is read in chunks, so short requests, cancellations and health checks are served while it runs
- Reproducible greedy output for a request that runs alone, under the conditions in
  [docs/quality.md](docs/quality.md#4-reproducibility)

## 🎛️ Two modes

| | Default | `--turbo` |
|---|---|---|
| **What it does** | Runs the model as is | Stores part of the weights in 4 and 6 bits, skips minor experts on draft tokens (adaptively since `v1.6.0`), uses BF16 wire for MoE all-reduce, runs attention on tensor cores and the prompt's KDA layers in FP16 |
| **Output** | Unchanged | Can differ from the default mode |
| **Speed, one stream** | 35.2 tok/s | 45.7 tok/s |

**Default** is lossless. The full model checks every draft token, and the compressed weights decode to exactly the
same bytes. The precision the engine runs at is written down in the [precision contract](docs/quality.md).

**`--turbo`** is opt-in and lossy. On `v1.6.0` it passed the 30-question `speedbench` quality guard (`30/30`),
scored `991.5` points on the long-context agentic [RealMark](docs/realmark.md) lane 1 at `42.1 tok/s` in `461.3 s`
(`16/16` tasks) on release build `23f770d` (default mode: `979.1` at `36.3 tok/s`), and found `5/5` needles at both
`31.9K` and `126.9K` tokens of context on the same build. That is not a full benchmark suite, so try it on your own
tasks before you rely on it. `v1.6.1` fixes malformed tool calls that `v1.6.0 --turbo` could emit with thinking
disabled, and adds a tool-call gate to the `--turbo` release checks ([changelog](CHANGELOG.md#v161-2026-12-12)).

## 📊 Numbers

Measured on 6× DGX Spark with [`knapcio/speedbench`](https://github.com/knapcio/speedbench) and
[RealMark](docs/realmark.md). Raw results are in [`results/`](results/), and the full tables and method are in
[docs/benchmarks.md](docs/benchmarks.md).

### One stream

Median tok/s over 30 prompts, thinking on, 160 tokens each, with the quality guard.

| | **all** | first token |
|---|---:|---:|
| **Default** | **35.16** | 0.49 s |
| **`--turbo`** *(lossy)* | **45.70** | 0.50 s |

### Many streams

`speedbench load`, default mode: each level keeps that many requests running for 60 s, 256 tokens each. Total tok/s
across all streams, and the median time to the first token.

| streams | 1 | 2 | 4 | 8 | 16 |
|---|---:|---:|---:|---:|---:|
| **Total tok/s** | 32.5 | 38.8 | 52.9 | 67.5 | 74.1 |
| **First token** | 0.48 s | 1.24 s | 1.20 s | 2.36 s | 3.40 s ¹ |

¹ At 16 streams the first-token times fall into two clusters, about 3.3 s and 8.8 s, in this and the previous
release; the median lands in one or between them depending on how many requests finish in the 60 s window (an
earlier `v1.6.0` build measured 6.11 s). With `--turbo` the total at 16 streams is 88.3 tok/s (release candidate).

### Long prompts

Default mode, one stream, measured on the release candidate `b3254c3`. A step is one check of the draft tree by the
full model; it produces several tokens.

| context | 2.3K | 6.5K | 16K | 32K | 64K | 128K |
|---|---:|---:|---:|---:|---:|---:|
| **Step time** | 78.7 ms | 80.4 ms | 83.7 ms | 81.8 ms | 86.6 ms | 87.1 ms |

The step at 32K is shorter than at 16K because the local MLA mirror now covers it. A cold 32K-token prompt is read at
936.7 tok/s. On RealMark lane 1 (16 multi-turn tool-call tasks at about 105K tokens of context) the default mode scores
979.1 points (`v1.5.2`: 948.2), decodes at 36.3 tok/s and finishes in 468.5 s (`v1.5.2`: 487.3 s).

## 🚀 Quick start

You need 6× DGX Spark on an isolated dual-rail 200G RoCE network, and about 600 GB of free disk per node.
This repository contains the engine only. The weights come from Hugging Face:

```bash
hf download kindlingai/Kimi-K3.1-Pro-exlr8-k1p5 --local-dir ~/models/Kimi-K3.1-Pro-exlr8-k1p5
hf download firecrab-io/Kimi-K3.1-Pro-DSpark-exlr8-k1p5 --local-dir ~/models/Kimi-K3.1-Pro-DSpark-exlr8-k1p5
```

Build the engine and the server (CUDA with `sm_121a` support and cuBLAS, `libibverbs`, `libpng-dev` for image input, Rust
1.88 or newer):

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

## 🖼️ Image input

Image input needs one extra file, `vision.kimi`, with the weights of the model's vision encoder. Build it once. The
script downloads only the two upstream files that hold the encoder (`853 MiB` from
[`moonshotai/Kimi-K3.1-Pro`](https://huggingface.co/moonshotai/Kimi-K3.1-Pro) at a pinned revision), checks them and
packs them:

```bash
python3 scripts/fetch_and_pack_vision.py --out <pack dir>/vision.kimi
```

`<pack dir>` is the directory that holds rank 0's `rank0.kimi` (see
[pre-packed weights](docs/running.md#pack-the-weights-for-a-fast-boot)). The file is only needed on rank 0; without
it the server is text-only. `--cache-dir` sets where the download goes (default `build/vision_download`), and
`--local-dir` packs files you already downloaded. Restart the cluster; `/v1/models` then reports `"vision": true`.

Send an image as a base64 data URL in a user message (this example uses `jq` to build the JSON):

```bash
base64 -w0 image.png | jq -Rs '{messages:[{role:"user",content:[{type:"image_url",image_url:{url:("data:image/png;base64,"+.)}},{type:"text",text:"What is in this image?"}]}],max_tokens:128}' | curl -sS http://127.0.0.1:8199/v1/chat/completions -H 'Content-Type: application/json' --data-binary @-
```

- PNG and JPEG only, no remote URLs. Up to `8` images and `16,777,216` pixels per request, up to `8 MiB` per image.
  Requests over a limit get `400`; `429` and `503` mean "busy, retry later".
- A small image is answered in about `1.3–1.7 s`, a `1920x1080` image in `5.4–5.6 s`. A follow-up turn about the
  same image reuses the prompt cache.
- Tested with synthetic images whose answers are known (text, colours, positions, digit grids, several images, a
  three-turn conversation), not on real-world photographs. Details and memory use:
  [docs/running.md](docs/running.md#image-input).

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
| `vision_v1/` | The image encoder (vision tower) kernels and the `vision.kimi` loader |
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
version** by firecrab-io (`@nakotobuse` on X). Several kernels of the default mode and of `--turbo`, the image encoder kernels and the compact MLA mirror were
written by **Neon**. The full list
is in [CREDITS.md](CREDITS.md) and [NOTICE](NOTICE).
