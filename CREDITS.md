# Credits & Acknowledgments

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
