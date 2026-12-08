# `kimi-fast`

A bespoke, standalone C++17 + CUDA (`sm_121a`) + raw `libibverbs` + Rust inference engine engineered exclusively for **Kimi-K3.1-Pro (2.8T, `exlr8-k1p5`) + DSpark** on a **6× NVIDIA DGX Spark (Blackwell GB10)** dual-rail 200G RoCE cluster.

[Results](#results) · [Architecture](docs/architecture.md) · [Benchmarks](docs/benchmarks.md) · [Quality & Precision](docs/quality.md) · [Running it](docs/running.md) · [Changelog](CHANGELOG.md) · [Credits](CREDITS.md) · [Notice](NOTICE)

---

## Results

6× NVIDIA DGX Spark cluster (`v1.1.0`, commit `124fe2c`, 100% compiled defaults, `pack_v6` `O_DIRECT` VMM boot, `DSpark`, **`1M` native context / `2M` exact 6-way sharded BF16 KV**), measured with [`knapcio/speedbench`](https://github.com/knapcio/speedbench) (`THINKING ON`, `effort=low`, `T=0`, `max_tokens=160`). Raw JSON outputs live in [`results/`](results/); detailed notes are in [docs/benchmarks.md](docs/benchmarks.md).

**Highlights (`v1.1.0` vs `v1.0.0`):**

- **Long-context prefill (`2M` sharded exact BF16 KV):** **`750.3 tok/s`** (`4K`, `+5.4%`), **`748.6 tok/s`** (`8K`, `+6.1%`), **`725.7 tok/s`** (`16K`, `+10.0%`), **`716.1 tok/s`** (`32K`, **`+21.6%`**), **`701.0 tok/s`** (`64K`, **`+64.5%`**), **`662.0 tok/s`** at **`128K`** (`216.70 s` vs `629.54 s` = **`2.91×` faster**, `-412.8 s`; cached TTFT **`1.02 s`**, **`211.6×`**)
- **Extended-context Exact BF16 NIAH (`4/4` PASS, `7.8–9.0 GiB` free RAM/node):** **`256K`** cold **`563.0 tok/s`** (`454.8 s`, `32.6 tok/s` decode, **`1.37 s`** cached / `332.7×`) and **`512K`** cold **`467.1 tok/s`** (`1,096.2 s`, `29.8 tok/s` decode, **`1.77 s`** cached / `620.8×`)
- **Multi-stream concurrency (`speedbench load`, `46/46` OK):** **`30.09 tok/s`** at `C=2` (**`+22.0%`**), **`37.72 tok/s`** at `C=4` (**`+29.1%`**, TTFT `-34.5%`), **`47.74 tok/s`** at `C=8` (**`+11.2%`**, TTFT `-40.0%`); steady-state `BatchDSpark` decode reaches **`62.0 tok/s`** at `C=8` (`0` diffs)
- **`speedbench quick` (`C=1`, THINKING ON):** **`28.28 tok/s`** median (`+1.04%`), **`28.81 tok/s`** geomean (`+1.34%`), **`28.21 tok/s`** aggregate (`+1.80%`), **`501 ms`** median TTFT, `longctx` decode **`24.68 tok/s`** (**`+12.2%`**, `133.9` → `117.7 ms/step`), **`30/30`** quality guard PASS, **`2/2`** identical sentinels
- **Single-stream clean decode (`C=1`, `thinking=off`, `max_tokens=1024`):** **`27.8 tok/s`** prose, **`28.2 tok/s`** code, **`45.3 tok/s`** structured
- **Time-sliced concurrent `C=2` (`title + 16K build`):** `build` TTFT **`2.30×` faster** (`68.8` → `29.9 s`), `title` `-24.7%` (`0/932` char diffs), total wall **`1.82×` faster**
- **Cold boot:** **`11.1–14.0 s`** per-node `O_DIRECT` VMM load (**`17.4 s`** full 6-node cluster ready)

**`speedbench quick` by category** (`C=1`, `T=0`, `160` tokens, `effort=low`, 30 prompts + 2 sentinels, [`results/kimi_fast_v110_quick.json`](results/kimi_fast_v110_quick.json)):

| Category | Prompts | Median (`tok/s`) | Geomean (`tok/s`) | Median TTFT |
|---|---:|---:|---:|---:|
| Prose | 8 | 27.63 | 27.51 | 489 ms |
| Code | 6 | 29.98 | 29.31 | 501 ms |
| Structured | 4 | 34.84 | 34.68 | 507 ms |
| Agentic | 4 | 29.93 | 31.96 | 609 ms |
| Multilingual | 4 | 27.46 | 27.18 | 499 ms |
| Long context | 4 | **24.68** | **24.42** | **695 ms** |
| **Overall** | **30** | **28.28** | **28.81** | **501 ms** |

**Concurrency** (`C=1..8`, `1M` context / `2M` exact sharded BF16 KV, `0` failed requests):

| Concurrency | Steady-State Decode Agg (`tok/s`) | Mixed-Prefill Load Agg (`tok/s`) | Load Per-Stream Med (`tok/s`) | Load TTFT Med |
|---|---:|---:|---:|---:|
| `C=1` | **33.7** | **27.59** | 30.03 | 500 ms |
| `C=2` | **34.5** | **30.09** (`+22.0%`) | **18.95** (`+35.0%`) | 2,010 ms |
| `C=4` | **47.7** | **37.72** (`+29.1%`) | **11.21** (`+20.7%`) | **2,095 ms** (`-34.5%`) |
| `C=8` | **62.0** | **47.74** (`+11.2%`) | 7.19 | **3,813 ms** (`-40.0%`) |

*(Steady-state decode: `BatchDSpark`, `max_tokens=256`, `T=0`, `enable_thinking=False`, `0` diffs; `C=2` `19.7 tok/s`/stream. Mixed-prefill load: [`results/kimi_fast_v110_load.json`](results/kimi_fast_v110_load.json), `speedbench load`, `45 s`/level, `effort=low`, `46/46` ok; deltas vs `v1.0.0`.)*

**Prefill & prefix cache** (`4K..128K` via [`results/kimi_fast_v110_longctx.json`](results/kimi_fast_v110_longctx.json), plus `256K..512K` exact BF16 NIAH `4/4` PASS):

| Context | Prompt tok | Cold prefill (`tok/s`) | Cold TTFT | Cached TTFT | Decode (`tok/s`) |
|---|---:|---:|---:|---:|---:|
| `4K` | 3,871 | **750.3** (`+5.4%`) | 5.16 s | — | — |
| `8K` | 8,182 | **748.6** (`+6.1%`) | 10.93 s | **0.85 s** (12.9×) | 25.6 / 22.1 |
| `16K` | 18,032 | **725.7** (`+10.0%`) | 24.85 s | **0.65 s** (38.2×) | 25.0 / 21.1 |
| `32K` | 35,902 | **716.1** (`+21.6%`) | 50.14 s | **0.70 s** (71.4×) | 26.6 / 27.2 |
| `64K` | 71,686 | **701.0** (`+64.5%`) | 102.26 s | **1.41 s** (72.5×) | 25.1 / 25.9 |
| `128K` | 143,459 | **662.0** (`2.91×`) | 216.70 s | **1.02 s** (211.6×) | 26.0 / 19.6 |
| `256K` *(NIAH)* | 256,058 | **563.0** | 454.8 s | **1.37 s** (332.7×) | **32.6** |
| `512K` *(NIAH)* | 512,018 | **467.1** | 1,096.2 s | **1.77 s** (620.8×) | **29.8** |

**Boot, memory and quality:**

- **Cold boot (`pack_v6`, `O_DIRECT` VMM):** **`11.08–13.99 s`** per-rank VMM load (`12.03 s` rank 0, **`17.36 s`** full 6-node cluster ready; `92.36 GiB` loaded at `7.1–8.9 GB/s`/Spark).
- **Context & KV:** Recommended `v1.1.0` launch profile uses **`1M` (`1,048,576`) native per-request context / `2M` (`2,097,152`) exact 6-way sharded BF16 KV** (`--max-model-len 1048576 --kv-cache-tokens 2097152`, leaving `8.9–9.5 GiB` free unified RAM/node post-boot and `7.8–9.0 GiB` free during `256K–512K` NIAH; `kimi-serve` CLI defaults are `--max-model-len 262144` with `--kv-cache-tokens` matching `--max-model-len`), with up to **`2.5M`** (`2,621,440`) exact sharded BF16 KV opt-in via `--kv-cache-tokens`.
- **Quality & Precision:** `30/30` guard pass, `2/2` identical sentinels (`0.056%` drift), `4/4` exact BF16 `256K–512K` NIAH pass, `0` warnings and `0 B` register spills across all `349/349` `sm_121a` kernels, `28/28` Rust frontend tests passing. Dense weights are converted BF16 → MXFP8 at load with FP8 (E4M3) dense activations, BF16-wire / FP32-summed attention & dense-FFN collectives, and FP32 MoE+shared collectives; greedy and coupled FP64 Gumbel-Max speculative decoding are token-identical to no-draft decode (while SpecInfer residual rejection preserves the target distribution). See [docs/quality.md](docs/quality.md) for the full precision contract and reference KL measurements.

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
| `src/` | C++17 / CUDA | Core 93-layer `libkimi_fast.so` engine (`0 B` spills across `349/349` `sm_121a` kernels, sharded C=1 CUDA graph, `KIMIV809` wire handshake) |
| `pack_v6/` | C++17 | Pre-packed per-rank `rank{r}.kimi` shards with `O_DIRECT` VMM streaming (`~12 s` rank-0 load, `17.4 s` 6-node cluster boot) |
| `prefill_v7/` | C++17 / CUDA | Absorbed direct top-2048 TC sparse MLA (`O(M × 2048)` to `1M`), early 2-stage TC-DSA (`>=16K`), 2-half SP ping-pong, multi-segment MXFP8 GEMM, `2xOB` MoE Down, and time-sliced concurrent `prefill_v7` (`750 tok/s` @ `4K`, `701 tok/s` @ `64K`, `662 tok/s` @ `128K`, `467 tok/s` @ `512K`) |
| `comm_v5/` | C++17 / `ibverbs` | Dual-rail 200G ConnectX-7 RoCE mesh, Fast-30 decode collectives, fused BF16 AR residual & routed F32 AR, and `8×4 MiB` RoCE prefill slots |
| `kernels_v5/` | CUDA (`sm_121a`) | Sharded projection kernels, register-resident KDA, and Trellis `k1p5` / MXFP8 GEMV/GEMM |
| `ctx_v6/` | C++17 / CUDA | 6-way sharded exact BF16 KV (`1M` context / `2M` KV pool recommended profile, `2.5M` opt-in) + certified lossless DSA pruning (`0/2048` diffs, `90.5%` pruned) |
| `sched_v7/` | C++17 / CUDA | Heterogeneous `C=1..16` continuous batching (`C2_K=4, C4_K=3`, `34`-slot KDA slab pool, `b_cap=8`, 4-entry batch graph cache), hierarchical + near-tail KDA checkpointing, and 256-token Radix Prefix-Tree Cache |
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

# Recommended v1.1.0 launch profile (CLI default --max-model-len is 262144):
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
