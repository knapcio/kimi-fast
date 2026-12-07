# `kimi-fast`

A bespoke, standalone C++17 + CUDA (`sm_121a`) + raw `libibverbs` + Rust inference engine engineered exclusively for **Kimi-K3.1-Pro (2.8T, `exlr8-k1p5`) + DSpark** on a **6× NVIDIA DGX Spark (Blackwell GB10)** dual-rail 200G RoCE cluster.

[Results](#results) · [Architecture](docs/architecture.md) · [Benchmarks](docs/benchmarks.md) · [Quality & Precision](docs/quality.md) · [Running it](docs/running.md) · [Changelog](CHANGELOG.md) · [Credits](CREDITS.md) · [Notice](NOTICE)

---

## Results

6× NVIDIA DGX Spark cluster (`v1.0.0`, `pack_v6` `O_DIRECT` VMM boot, `DSpark`, verified **`1M` native context / `2M` exact 6-way sharded BF16 KV** profile), measured with [`knapcio/speedbench`](https://github.com/knapcio/speedbench) (`THINKING ON`, `effort: low`, `T=0`, `max_tokens=160`). Raw scrubbed JSON outputs live in [`results/`](results/); detailed version history and baseline comparisons are in [CHANGELOG.md](CHANGELOG.md) and [docs/benchmarks.md](docs/benchmarks.md).

**`speedbench quick`** (`c1`, `T=0`, `160` tokens, `effort=low`, 30 prompts + 2 sentinels; decode `tok/s` median / geomean per category — cross-session screen vs archived baselines):

| Build | prose | code | structured | agentic | multilingual | long context | ALL med / geo | ALL TTFT | Guard (`30`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Tessera `Wave 7a` (ref) | `16.92` / `17.42` | `19.50` / `19.22` | `21.58` / `21.81` | `21.13` / `21.79` | `17.08` / `16.91` | `16.83` / `16.20` | `18.48` / `18.61` | `679 ms` | — |
| `kimi-fast` `v0.8.2` | `18.60` / `18.53` | `22.56` / `21.94` | `25.21` / `25.29` | `23.87` / `25.37` | `19.81` / `19.40` | `17.25` / `18.54` | `20.95` / `20.96` | `827 ms` | `30/30` |
| **`kimi-fast` `v1.0.0`** | **`27.65`** / `27.57` | **`30.09`** / `29.39` | **`34.87`** / `34.80` | **`30.15`** / `32.14` | **`27.58`** / `27.25` | **`21.99`** / `21.71` | **`27.99`** / **`28.43`** | **`502 ms`** | **`30/30`** (`2/2` sent.) |

- **`v1.0.0` headline `speedbench quick`:** **`27.99 tok/s`** median (`28.43 tok/s` geomean, **`+51.5%`** median vs Tessera Wave 7a, **`+33.6%`** median vs `v0.8.2`), **`502 ms`** median TTFT, **`97.56 ms/step`**, **`2.789 tok/step`**, **`30/30`** quality guard PASS, **`2/2`** identical sentinels (`0.056%` drift).
- **Pure `C=1` decode:** **`31.3 tok/s`** prose / **`42.4 tok/s`** code (Fast-30 defaults).

**Decode by concurrency** (`v1.0.0`, commit `f59af45`, `1M` context / `2M` exact sharded BF16 KV):

- **Mixed-arrival `speedbench load`** ([`results/kimi_fast_v100_load.json`](results/kimi_fast_v100_load.json), `T=0`, `45 s`/level, `max_tokens=160`, `effort=low`, `42/42` completed, `0` failed, `0` plan-digest mismatches across all 6 ranks): aggregate block throughput (`block_tok_s`) and per-stream median (`tok/s`).
- **Steady-state concurrent decode** (`BatchDSpark`, `max_tokens=128`, `enable_thinking=False`, no mixed-arrival prefill interleaving): aggregate and mean per-stream `tok/s`.

| Workload (`kimi-fast` `v1.0.0`) | c1 | c2 | c4 | c8 |
|---|---:|---:|---:|---:|
| **`speedbench load`** (block / stream med `tok/s`) | **`27.73`** (`30.28` med) | **`24.67`** (`14.04` med) | **`29.22`** (`9.29` med) | **`42.92`** (`7.02` med) |
| **Steady-state `BatchDSpark`** (agg / mean stream `tok/s`) | — | **`35.69`** (`19.23`/stream) | **`41.22`** (`12.50`/stream) | **`51.00`** (`6.44`/stream) |

**Prefill & prefix cache (`v1.0.0`, `1M` context / `2M` exact sharded BF16 KV)** (`speedbench longctx`, `T=0`, cold vs cached second-turn TTFT):

| context | prompt tok | cold prefill (`tok/s`) | cold TTFT | cached TTFT | decode cold / cached (`tok/s`) |
|---|---:|---:|---:|---:|---:|
| 4K | 3,873 | **711.9** | 5.44 s | **0.46 s** (`11.8×`) | — |
| 8K | 8,184 | **705.5** | 11.60 s | **1.00 s** (`11.6×`) | 20.6 / **23.2** |
| 16K | 18,034 | **659.9** | 27.33 s | **0.94 s** (`29.1×`) | **25.6** / 18.9 |
| 32K | 35,904 | **588.7** | 60.99 s | **1.00 s** (`61.0×`) | 19.4 / **21.6** |
| 64K | 71,688 | **426.2** | 168.22 s | **12.88 s** (`13.1×`) | **24.1** / 22.3 |
| 128K | 143,461 | **227.9** | 629.54 s | — | **21.9** / — |

**Boot, memory and quality:**

- **Cold boot (`pack_v6`, `O_DIRECT` VMM):** **`11.7–13.2 s`** per-rank VMM load (`~13 s` rank 0, **`~17 s`** full 6-node cluster ready; `92.36 GiB` loaded at `7.5–8.5 GB/s`/Spark).
- **Context & KV:** Recommended `v1.0.0` launch profile uses **`1M` (`1,048,576`) native per-request context / `2M` (`2,097,152`) exact 6-way sharded BF16 KV** (`--max-model-len 1048576 --kv-cache-tokens 2097152`, leaving `9.5–10.6 GiB` free unified RAM/node post-boot; `kimi-serve` CLI defaults are `--max-model-len 262144` with `--kv-cache-tokens` matching `--max-model-len`), with up to **`2.5M`** (`2,621,440`) exact sharded BF16 KV opt-in via `--kv-cache-tokens`.
- **Quality & Precision:** `30/30` guard pass, `2/2` identical sentinels (`0.056%` drift), `28/28` Rust frontend tests passing. Dense weights are converted BF16 → MXFP8 at load with FP8 (E4M3) dense activations, BF16-wire / FP32-summed attention & dense-FFN collectives, and FP32 MoE+shared collectives; greedy and coupled FP64 Gumbel-Max speculative decoding are token-identical to no-draft decode (while SpecInfer residual rejection preserves the target distribution). See [docs/quality.md](docs/quality.md) for the full precision contract and reference KL measurements.

---

## Why a Bespoke Single-Model, Single-Cluster Engine?

General-purpose multi-model, multi-backend serving stacks carry unavoidable abstraction overhead when targeting one frontier model on one cluster topology. `kimi-fast` trades generality for direct control over the silicon:

- **One model:** Kimi-K3.1-Pro (`2.8T`, 93 layers = 69 KDA + 24 NoPE MLA/DSA, 896 Trellis `k1p5` experts, `top_k = 16`, `hidden = 7,168`, `vocab = 163,840`, `AttnRes`) + `DSpark` (`block_size = 7`, Markov confidence head).
- **One cluster:** 6× NVIDIA DGX Spark — Blackwell GB10 (`sm_121a`), 128 GB unified LPDDR5x (`273 GB/s`), 20-core Grace ARM, 24 MiB L2, dual-rail 200G ConnectX-7 RoCE via MikroTik CRS812.
- **Explicit precision & verified invariants:** MXFP8 dense weights with FP8 (E4M3) dense activations, BF16-wire / FP32-summed attention & dense-FFN reductions, FP32 MoE+shared reductions, certified DSA page pruning (`0/2048` diffs), output-identical greedy / FP64 `Philox4x32` Gumbel-Max speculative verification, deterministic TP6 lockstep page reclaim, and 256-token Radix Prefix-Tree caching. See [docs/quality.md](docs/quality.md).

---

## Architecture & Repository Layout

See [docs/architecture.md](docs/architecture.md) for the full system diagram and dataflow.

| Path | Language | Role |
|---|---|---|
| `front/` | Rust | Standalone `kimi-serve` `v1.0.0` OpenAI HTTP/SSE server (`C=1..16` async scheduler, XTML parser, independent `--max-model-len` cap, `vllm:*` + `tessera:*` Prometheus `/metrics`, `28/28` tests) |
| `include/` | C17 / C++17 | Public C ABIs (`kimi_fast.h` + `kimi_fast_batch.h`), `sm_121a` PTX helpers, RDMA & loader headers |
| `src/` | C++17 / CUDA | Core 93-layer `libkimi_fast.so` engine (`0 B` spills across all `sm_121a` kernels) |
| `pack_v6/` | C++17 | Pre-packed per-rank `rank{r}.kimi` shards with `O_DIRECT` VMM streaming (`~13 s` rank-0 load, `~17 s` 6-node cluster boot) |
| `prefill_v7/` | C++17 / CUDA | Batched chunked KDA + MLA + MoE prefill with 1-shot sharded bulk KV+DSA gather (`<=64K`) and `MOE_DOWN_PREFETCH` (`712 tok/s` @ `4K`, `426 tok/s` @ `64K`, `228 tok/s` @ `128K`) |
| `comm_v5/` | C++17 / `ibverbs` | Dual-rail 200G ConnectX-7 RoCE mesh, Fast-30 decode collectives (`DR_FAST`, `CREDIT_FAST`, `DECODE_SPLIT_SHARED`), and deterministic rank-ordered owner-reduce |
| `kernels_v5/` | CUDA (`sm_121a`) | Sharded projection kernels, register-resident KDA, and Trellis `k1p5` / MXFP8 GEMV/GEMM |
| `ctx_v6/` | C++17 / CUDA | 6-way sharded exact BF16 KV (`1M` context / `2M` KV pool recommended profile, `2.5M` opt-in) + certified lossless DSA pruning (`0/2048` diffs, `90.5%` pruned) |
| `sched_v7/` | C++17 / CUDA | Heterogeneous `C=1..16` continuous batching, deterministic TP6 lockstep reclaim, `4.2 µs` 0-byte KDA pointer-swap commit, and 256-token Radix Prefix-Tree Cache |
| `nvme_cache_v8/` | C++17 | Opt-in per-node L2 NVMe prefix-tree block cache (`0700`/`0600`, disabled unless `--nvme-cache-dir` or `KIMI_FAST_NVME_CACHE_DIR` is set) |
| `dspark_tree/` | C++17 / CUDA | Standalone 5-layer GPU `DSpark` (`3.484 ms` TP6 1-pass), Top-256 Markov shortlist, single-CTA GPU `SpecTree` |
| `spec_boost_v7/` | C++17 / CUDA | Suffix-Automaton (SAM) prompt/context n-gram draft augmentation (output-identical target verification) |
| `bench/` | CUDA / C++17 | Standalone component microbenchmarks and numerical parity tests (`test_gumbel_golden`, prefill/comm tests) |
| `results/` | JSON | Scrubbed archived `knapcio/speedbench` benchmark & guard outputs |

---

## Required Weights & Downloads

This repository contains **engine code only — no model weights**. Obtain the checkpoints directly from Hugging Face (subject to each model's license — see [NOTICE](NOTICE)):

| Component | Repository | Size | Role |
|---|---|---|---|
| **Target Model (`exlr8-k1p5`)** | [`kindlingai/Kimi-K3.1-Pro-exlr8-k1p5`](https://huggingface.co/kindlingai/Kimi-K3.1-Pro-exlr8-k1p5) | ~564 GiB | Quantized Kimi-K3.1-Pro (`2.8T`) Trellis `k1p5` MoE + BF16/dense checkpoint |
| **Speculative Drafter (`DSpark`)** | [`Inferact/Kimi-K3.1-Pro-DSpark`](https://huggingface.co/Inferact/Kimi-K3.1-Pro-DSpark) | 4.96 GB | 5-layer speculative draft model (`block_size = 7`) with Markov confidence head (Inferact & Red Hat AI Speculators) |
| **Base Model Reference** | [Moonshot AI — Kimi-K3.1-Pro](https://huggingface.co/moonshotai) | — | Original Kimi-K3.1-Pro architecture & tokenizer |

```bash
hf download kindlingai/Kimi-K3.1-Pro-exlr8-k1p5 \
  --local-dir ~/models/Kimi-K3.1-Pro-exlr8-k1p5

hf download Inferact/Kimi-K3.1-Pro-DSpark \
  --local-dir ~/models/Kimi-K3.1-Pro-DSpark
```

---

## Quick Start

```bash
# 1. Build core library (build/libkimi_fast.so)
make -j$(nproc)

# 2. Build standalone Rust OpenAI server (requires Rust >= 1.88)
(cd front && cargo build --release --locked)

# 3. Launch rank 0 (node 0) and ranks 1..5 (nodes 1..5) on your isolated RoCE fabric
# Example RFC 5737 documentation IPv4s — replace with your 6 RoCE peer IPv4:port endpoints
PEERS="192.0.2.11:29500,192.0.2.12:29500,192.0.2.13:29500,192.0.2.14:29500,192.0.2.15:29500,192.0.2.16:29500"
VERBS="rocep1s0f0:3,roceP2p1s0f0:3"

# Recommended v1.0.0 launch profile (CLI default --max-model-len is 262144):
# 1M native per-request context + 2M exact 6-way sharded BF16 KV pool
./front/target/release/kimi-serve \
  --model ~/models/Kimi-K3.1-Pro-exlr8-k1p5 \
  --draft ~/models/Kimi-K3.1-Pro-DSpark \
  --lib ./build/libkimi_fast.so \
  --host 127.0.0.1 --port 8199 \
  --rank 0 --peers "$PEERS" --verbs "$VERBS" \
  --max-model-len 1048576 --kv-cache-tokens 2097152
```

See [docs/running.md](docs/running.md) for `pack_v6` pre-packing (`~13 s` VMM load / `~17 s` cluster boot), RoCE trusted-fabric security requirements, opt-in L2 NVMe cache retention/privacy notes, GB10 unified-memory safety rules, and `knapcio/speedbench` invocations (`quick`, `full`, `load`, `longctx`).

---

## Credits & Acknowledgments

This repository is independently implemented in C++17, CUDA (`sm_121a`), `libibverbs`, and Rust for a single target model and cluster (`Kimi-K3.1-Pro` + `DSpark` on 6× NVIDIA DGX Spark). It builds on the following open weights, research, formats, and tools:

### Models, Formats & Reference Baselines

- **Moonshot AI** ([huggingface.co/moonshotai](https://huggingface.co/moonshotai)) — Creators of **Kimi-K3.1-Pro (2.8T)**, Kimi Delta Attention (KDA), Attention Residuals (`AttnRes`), the XTML chat/thinking format, and the open Kimi architecture & tokenizer.
- **DeepSeek AI** — Creators of **DeepSeek-V3.2 Sparse Attention (DSA)**, NoPE Multi-Head Latent Attention (MLA), and FlashMLA algorithmic foundations (`prefill_v7/flash_mla_unabsorbed_v7.cu`, `ctx_v6/dsa_indexer.cu`).
- **Kindling AI & Tessera** ([github.com/kindlingai/tessera](https://github.com/kindlingai/tessera)) — Creators of the **`exlr8-k1p5` Trellis 1.5-bit MoE quantization format** and the published [`kindlingai/Kimi-K3.1-Pro-exlr8-k1p5`](https://huggingface.co/kindlingai/Kimi-K3.1-Pro-exlr8-k1p5) checkpoint (`~564 GiB`). Tessera's 6× DGX Spark implementation served as the architectural reference, numerical parity & serving baseline (`Wave 7a`), and inspiration for cluster-level and speculative-decoding ideas explored here (direct `HOST_NUMA` VMM streaming, dual-rail ConnectX-7 RDMA proxying, incremental `AttnRes` bank, Top-256 Markov `SpecTree`, side-stream incremental DSpark tap `w_fc` overlap from [`kindlingai/tessera` PR #2367](https://github.com/kindlingai/tessera/pull/2367) by Matt `mmastrac`, and concave-MoE `k_i` budget allocation in batched speculation). All `kimi-fast` code is written from scratch with zero runtime or build dependency on Tessera.
- **Chuck 208 (`@CK2084` / `adapt-ai-systems`)** — Reference baseline comparisons and Trellis / `exlr8` ecosystem contributions in [`kindlingai/tessera`](https://github.com/kindlingai/tessera).
- **Inferact & Red Hat AI Speculators** ([huggingface.co/Inferact/Kimi-K3.1-Pro-DSpark](https://huggingface.co/Inferact/Kimi-K3.1-Pro-DSpark)) — Joint creators of the **DSpark** 5-layer speculative draft checkpoint (`4.96 GB`, `block_size = 7`) and Markov confidence head used by `dspark_tree/`. Weights are downloaded directly from Hugging Face and not distributed here.
- **The DFlash authors** ([github.com/z-lab/dflash](https://github.com/z-lab/dflash)) — Block-diffusion speculative drafting behind the DFlash/DSpark family of drafters.

### Algorithmic & Systems Foundations

- **QTIP / Trellis Quantization (Tseng et al.)** — Trellis-coded vector quantization foundation behind the `exlr8-k1p5` and `k2` codebook formats (`src/kernels_moe_trellis.cu`, `prefill_v7/moe_prefill_v7.cu`, `prefill_v7/shared_k2_prefill_v7.cu`).
- **SpecInfer (Miao et al.)** — Tree-attention speculative decoding and distribution-preserving residual rejection sampling (`KL = 0.0` relative to the target distribution).
- **Philox4x32-10 (Salmon et al., SC11)** — Counter-based parallel PRNG used for deterministic, sharded FP64 Gumbel-Max verification (`src/kernels_extra_dspark.cu`, `bench/test_gumbel_golden.cu`, `sched_v7/seq_pool.cpp`).
- **RadixAttention (SGLang)** — Prefix-tree KV sharing concept adapted to 256-token KDA+MLA checkpoints in RAM and opt-in L2 NVMe (`sched_v7/prefix_cache.cpp`, `nvme_cache_v8/`).
- **Suffix Automaton (SAM) speculative drafting** — Prompt/context exact n-gram draft augmentation (`spec_boost_v7/sam_grace.cpp`).

### Benchmarking, Platform & Ecosystem

- **[`knapcio/speedbench`](https://github.com/knapcio/speedbench)** (by **`knapcio`**) — Paired A/B OpenAI-compatible inference benchmark & quality guard harness (`quick`, `full`, `load`, `longctx`, `--metrics`, `--quality-guard`) used for all end-to-end verification.
- **NVIDIA** — DGX Spark (Blackwell GB10 `sm_121a`) unified-memory platform, CUDA Toolkit (`mma.sync.m16n8k32`), and ConnectX-7 RoCE / IB-Verbs networking stack ([docs.nvidia.com/dgx/dgx-spark](https://docs.nvidia.com/dgx/dgx-spark/)).
- **Linux `rdma-core` (`libibverbs`) & Rust ecosystem** — `tokio`, `hyper` 1.x, `serde`, `serde_json`, `bytes`, `futures-util`, and Hugging Face `tokenizers` powering `front/kimi-serve`.

---

## License

Code in this repository is released under the [MIT License](LICENSE). Model weights and third-party checkpoints remain governed by their respective upstream licenses.
