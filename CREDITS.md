# Credits & Acknowledgments

This repository is independently implemented in C++17, CUDA (`sm_121a`), `libibverbs`, and Rust for a single target model and cluster (`Kimi-K3.1-Pro` + `DSpark` on 6× NVIDIA DGX Spark). It builds on the following open weights, research, formats, and tools:

### Models, Formats & Reference Baselines

- **Moonshot AI** ([huggingface.co/moonshotai](https://huggingface.co/moonshotai)) — Creators of **Kimi-K3.1-Pro (2.8T)**, Kimi Delta Attention (KDA), Attention Residuals (`AttnRes`), the XTML chat/thinking format, the open Kimi architecture & tokenizer, and the vision encoder and projector weights that `scripts/fetch_and_pack_vision.py` packs into `vision.kimi` (downloaded by the user, not distributed here).
- **DeepSeek AI** — Creators of **DeepSeek-V3.2 Sparse Attention (DSA)**, NoPE Multi-Head Latent Attention (MLA), and FlashMLA algorithmic foundations (`prefill_v7/flash_mla_unabsorbed_v7.cu`, `ctx_v6/dsa_indexer.cu`).
- **Kindling AI & Tessera** ([github.com/kindlingai/tessera](https://github.com/kindlingai/tessera)) — Creators of the **`exlr8-k1p5` Trellis 1.5-bit MoE quantization format** and the published [`kindlingai/Kimi-K3.1-Pro-exlr8-k1p5`](https://huggingface.co/kindlingai/Kimi-K3.1-Pro-exlr8-k1p5) checkpoint (`~564 GiB`). Tessera's 6× DGX Spark implementation served as the architectural reference, numerical parity & serving baseline (`Wave 7a`), and inspiration for cluster-level and speculative-decoding ideas explored here (direct `HOST_NUMA` VMM streaming, dual-rail ConnectX-7 RDMA proxying, incremental `AttnRes` bank, Top-256 Markov `SpecTree`, side-stream incremental DSpark tap `w_fc` overlap from [`kindlingai/tessera` PR #2367](https://github.com/kindlingai/tessera/pull/2367) by Matt `mmastrac`, and concave-MoE `k_i` budget allocation in batched speculation). All `kimi-fast` code is written from scratch with zero runtime or build dependency on Tessera.
- **Chuck 208 (`@CK2084` / `adapt-ai-systems`)** — Reference baseline comparisons and Trellis / `exlr8` ecosystem contributions in [`kindlingai/tessera`](https://github.com/kindlingai/tessera).
- **Inferact & Red Hat AI Speculators** ([huggingface.co/Inferact/Kimi-K3.1-Pro-DSpark](https://huggingface.co/Inferact/Kimi-K3.1-Pro-DSpark)) — Joint creators of the **DSpark** 5-layer speculative draft checkpoint (`4.96 GB`, `block_size = 7`) and Markov confidence head used by `dspark_tree/`. Weights are downloaded directly from Hugging Face and not distributed here.
- **firecrab-io** ([huggingface.co/firecrab-io/Kimi-K3.1-Pro-DSpark-exlr8-k1p5](https://huggingface.co/firecrab-io/Kimi-K3.1-Pro-DSpark-exlr8-k1p5)) (author on X: [`@nakotobuse`](https://x.com/nakotobuse)) — Creators of the **`exlr8-k1p5`-tuned DSpark** drafter, a quantization-aware fine-tune of Inferact's DSpark on completions of the `exlr8-k1p5` target, recommended since `v1.5.1` (a drop-in replacement for the original drafter). Weights are downloaded directly from Hugging Face under the Kimi K3.1-Pro license and not distributed here.
- **The DFlash authors** ([github.com/z-lab/dflash](https://github.com/z-lab/dflash)) — Block-diffusion speculative drafting behind the DFlash/DSpark family of drafters.

### Algorithmic & Systems Foundations

- **QTIP / Trellis Quantization (Tseng et al.)** — Trellis-coded vector quantization foundation behind the `exlr8-k1p5` and `k2` codebook formats (`src/kernels_moe_trellis.cu`, `prefill_v7/moe_prefill_v7.cu`, `prefill_v7/shared_k2_prefill_v7.cu`).
- **SpecInfer (Miao et al.)** — Tree-attention speculative decoding and distribution-preserving residual rejection sampling (`KL = 0.0` relative to the target distribution).
- **Philox4x32-10 (Salmon et al., SC11)** — Counter-based parallel PRNG used for deterministic, sharded FP64 Gumbel-Max verification (`src/kernels_extra_dspark.cu`, `bench/test_gumbel_golden.cu`, `sched_v7/seq_pool.cpp`).
- **RadixAttention (SGLang)** — Prefix-tree KV sharing concept adapted to 256-token KDA+MLA checkpoints in RAM and opt-in L2 NVMe (`sched_v7/prefix_cache.cpp`, `nvme_cache_v8/`).
- **Suffix Automaton (SAM) speculative drafting** — Prompt/context exact n-gram draft augmentation (`spec_boost_v7/sam_grace.cpp`).

### Contributors

- **Neon** — Author of the `v1.5.1` kernels for exact decode KDA and the commit log (`KIMI_KDA_DECODE_OPT`,
  `include/kimi_kda_tree_dfs_opt.cuh`), the exact prefill KDA intra-chunk kernel (`KIMI_PREFILL_KDA_SMEM_OPT`,
  `prefill_v7/kda_wy_intra_exact_opt.cuh`), the fused residual epilogues of the one-stream pass
  (`KIMI_C1_RESIDUAL_FUSED`), the wide `17..64`-row decode path (`KIMI_WIDE_DECODE_FAST`, on by default since `v1.5.2`),
  the fused decode kernels of `v1.5.2` (`KIMI_STATIC_ROW_FUSE`), and the `--turbo` tensor-core
  MLA attention (`KIMI_TURBO_MLA_TC`, `include/kimi_mla_tc.cuh`), tensor-core DSA scoring (`KIMI_TURBO_DSA_TC`) and FP16
  prefill KDA (`KIMI_TURBO_KDA_FP16`, `prefill_v7/kda_wy_fp16.cuh`) kernels; Neon's independent fit of the
  short-prompt estimator prior agreed with the shipped constants. In `v1.6.0`: the vision tower kernels
  (`vision_v1/`) and the embedding-injection primitive that puts image rows into the prompt
  (`include/kimi_vision_inject.h`), the compact two-tier MLA mirror (`KIMI_MLA_MIRROR_COMPACT`), the original idea of
  pruning experts on `--turbo` draft rows (`KIMI_TURBO_DECODE_DYNK`), and the diagnosis of the prefill DSA thresholds
  (`KIMI_PREFILL_DSA_THRESH`).

### Benchmarking, Platform & Ecosystem

- **[`knapcio/speedbench`](https://github.com/knapcio/speedbench)** (by **`knapcio`**) — Paired A/B OpenAI-compatible inference benchmark & quality guard harness (`quick`, `full`, `load`, `longctx`, `--metrics`, `--quality-guard`) used for all end-to-end verification.
- **NVIDIA** — DGX Spark (Blackwell GB10 `sm_121a`) unified-memory platform, CUDA Toolkit (`mma.sync.m16n8k32`), and ConnectX-7 RoCE / IB-Verbs networking stack ([docs.nvidia.com/dgx/dgx-spark](https://docs.nvidia.com/dgx/dgx-spark/)).
- **Linux `rdma-core` (`libibverbs`) & Rust ecosystem** — `tokio`, `hyper` 1.x, `serde`, `serde_json`, `bytes`, `futures-util`, and Hugging Face `tokenizers` powering `front/kimi-serve`.
- **libpng** — PNG decoding for image input in `kimi-serve` (linked at run time, not vendored).
- **Sean Barrett and stb contributors** ([`nothings/stb`](https://github.com/nothings/stb/blob/f0569113c93ad095470c54bf34a17b36646bbbb5/stb_image.h)) — `front/jpeg/vendor/stb_image.h` is stb_image `v2.30`, vendored under the MIT License (reproduced at the end of the file; see [NOTICE](NOTICE)) for JPEG decoding in image input. The JPEG-only build includes local changes for strict scan validation and Pillow-compatible scalar rounding.
