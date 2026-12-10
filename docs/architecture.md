# Architecture

`kimi-fast` is a **100% standalone, zero-Tessera** inference engine engineered specifically for **Kimi-K3.1-Pro (2.8T, `exlr8-k1p5`) + DSpark** on a **6× NVIDIA DGX Spark (Blackwell GB10 `sm_121a`)** dual-rail 200G RoCE cluster.

```text
                       ┌────────────────────────────────────────────────┐
   HTTP / SSE (OpenAI) │  front/ — kimi-serve v1.0.0 (Standalone Rust)  │
  ◄───────────────────►│  Hyper 1.x · HF Tokenizer · XTML · StopFilter │
                       │  C=1..16 Async Scheduler · Prometheus /metrics │
                       └───────────────────────┬────────────────────────┘
                                               │ dlopen (kimi_fast.h + kimi_fast_batch.h)
                                               ▼
                       ┌────────────────────────────────────────────────┐
                       │  src/ — libkimi_fast.so (C++17 / CUDA sm_121a) │
                       │  93-layer static engine (69 KDA + 24 MLA/DSA)  │
                       └──┬───────┬───────┬───────┬───────┬───────┬─────┘
                          │       │       │       │       │       │
        ┌─────────────────┘       │       │       │       │       └─────────────────┐
        ▼                         ▼       │       │       ▼                         ▼
┌───────────────┐ ┌───────────────┐       │       │ ┌───────────────┐ ┌───────────────┐
│ pack_v6/      │ │ prefill_v7/   │       │       │ │ ctx_v6/       │ │ sched_v7/ +   │
│ O_DIRECT VMM  │ │ 1-Shot Bulk   │       │       │ │ 6-Way Sharded │ │ nvme_cache_v8 │
│ rank{r}.kimi  │ │ Sharded KDA & │       │       │ │ 1M/2M BF16 KV │ │ Lockstep TP6  │
│ ~19s Clust.   │ │ MoE Prefill   │       │       │ │ Certified DSA │ │ Radix Prefix  │
└───────────────┘ └───────────────┘       │       │ └───────────────┘ └───────────────┘
                                          │       │
                          ┌───────────────┘       └───────────────┐
                          ▼                                       ▼
                ┌───────────────────┐                   ┌───────────────────┐
                │ comm_v5/          │                   │ dspark_tree/ +    │
                │ Raw libibverbs    │                   │ spec_boost_v7/    │
                │ Dual-Rail CX-7    │                   │ SpecTree + SAM +  │
                │ Fast-30 Mesh      │                   │ FP64 Gumbel-Max   │
                └───────────────────┘                   └───────────────────┘
```

---

## Subsystem Breakdown

### 1. Standalone Frontend (`front/`, `kimi-serve 1.0.0`)
- Zero-Tessera, zero-CUDA-link Rust OpenAI HTTP/SSE server (`rust-version = "1.88"`) built on `tokio` + `hyper` 1.x + Hugging Face `tokenizers`.
- Dynamically loads `libkimi_fast.so` via `dlopen` (`include/kimi_fast.h` for single-stream and `include/kimi_fast_batch.h` for `C=1..16` continuous batching with fail-closed `abi_version == 1` capability negotiation and authoritative `--lib` resolution).
- Enforces `--max-model-len` independently of `--kv-cache-tokens` (default verified launch: `1M` per-request context / `2M` exact 6-way sharded BF16 KV pool; `2.5M` opt-in).
- Enforces pre-tokenization admission bounds (`max_in_flight=64`), request-head (`30 s`, also the idle keep-alive limit) and request-body (`60 s`) deadlines, explicit HTTP error classification (`400`/`404`/`408`/`503`/`500`), and explicit terminal `Done` events on batched streams (retried by the scheduler, without blocking it, while the event channel is full).
- Native Kimi XTML chat template renderer and streaming parser (`reasoning_content`, `content`, `tool_calls`) with unified incremental `StopFilter` and bounded SSE backpressure. Tool-call `function.arguments` stream incrementally as SSE deltas with exact byte parity to non-streaming responses (`51/51` unit & mock-FFI integration tests passing).
- `GET /health_generate` end-to-end liveness probe: a real 1-token generation through the serving scheduler with a bounded `timeout_ms`, bounded priority admission in batched mode (at most `2` probes in a row ahead of a waiting regular request), a hard cap of `4` probes that rejects excess probes immediately, and probe slots held until the engine actually drops the probe (`200` ok / `503` unhealthy). In batched mode a probe that gets no free sequence slot within its timeout answers `200` with `"status": "busy"` if the scheduler completed batch steps while it waited, and `503` if no step completed.
- Exports Prometheus `/metrics` (`vllm:spec_decode_num_drafts*`, `vllm:spec_decode_num_draft_tokens*`, `vllm:spec_decode_num_accepted_tokens*`, `vllm:prefix_cache_*`, `vllm:kv_cache_size_tokens`, `tessera:prefix_cache_*`, `tessera:batch_concurrency_max`) plus per-request `usage.step_stats`.

### 2. Core Engine & Compute (`src/`, `kernels_v5/`)
- Targets Kimi-K3.1-Pro (`2.8T`, 93 layers = 69 KDA + 24 NoPE MLA/DSA, 896 Trellis `k1p5` experts, `top_k = 16`, `hidden = 7,168`, `vocab = 163,840`, `AttnRes`).
- All `sm_121a` CUDA kernels in `build/libkimi_fast.so` compile with `0` warnings and `0 B` register spills.
- Shards `down_proj`, `up_proj`, and router projections across TP6 to minimize per-step LPDDR5x traffic on GB10 (`273 GB/s` unified memory), with high-priority side-stream router overlap (`RTR_OVERLAP`) and multi-row MLA decode (`MLA_MULTIROW`).
- Enforces exact embedding and tensor dtype/shape/byte-size checks on both safetensors and `pack_v6` load paths.
- Default-mode lossless **Z2B-MXFP8** dense decode weights (`src/z2b_boot.cu`, `src/z2b_dense.cu`, `src/kernels_z2b_mxfp8.cu`): with `pack_v6` the KDA `qkvg`/`f_a`/`b`, MLA `q_a`/`kv_a`/`g_proj`/indexer `wk`, `o_proj`, TP6 MoE `up_proj`, layer-0 dense `gate`/`up` and `lm_head` tensors are re-encoded at boot (about `2.5 s`, `+0.5 GiB` free RAM per rank). Their MXFP8 pointers stay as registry keys, so decode GEMVs (narrow, wide 17..64 rows and CUDA graphs) run the bit-exact Z2B kernels. Prefill GEMMs below 256 rows decode the Z2B panels into their SMEM B tiles and prefill_v7 repacks decode straight into the repacked layout (`include/kimi_l1_gemm_fused.cuh`), so prefill reads only the compressed bytes; the remaining L1-tile consumers decode an exact MXFP8 copy into a per-stream scratch. See [running.md](internals.md#default-mode-lossless-z2b-mxfp8-weights).
- Decode Tree-KDA runs as one wave of 48 CTAs with a depth-first tree walk (each node state computed once) and a fused o_norm/MXFP8 epilogue. Decode AttnRes spreads each row over a 7-CTA thread-block cluster for `M <= 6` (legacy kernel for `M >= 7`). Both are bit-identical to the kernels they replace; see [wave-k2a-decode-kernels.md](wave-k2a-decode-kernels.md).

### 3. Fast `O_DIRECT` VMM Boot (`pack_v6/`)
- Pre-packs each rank's exact TP6/EP6 weight shard into `rank{r}.kimi` aligned for `O_DIRECT` direct-to-VMM streaming, avoiding Linux page-cache pressure on unified-memory GB10 nodes.
- Optional lossless **CompactExpertScales** MoE layout (`PACK_V6_FLAG_COMPACT_EXPERT_SCALES`): `1,035,520 B` experts and a `4 KiB` sign table per layer, `1.63 GiB` less RAM per rank, bit-identical outputs. `LoadedLayer::moe_layout` selects the `COMPACT` instantiation of every expert-blob kernel. See [internals.md](internals.md#compactexpertscales-moe-layout).
- Loads `92.29–92.36 GiB`/Spark in **`11.01–14.74 s`** (**`19.3 s`** full 6-node cluster ready in `v1.2.0` including boot-gathered prefill replicas and decode MoE sign factoring — `~3.5×` faster than Tessera Wave 7a's `66.7 s`).

### 4. Sharded 1-Shot Bulk Prefill (`prefill_v7/`)
- Chunked, batched KDA + MLA + MoE prefill with `KIMI_FAST_SHARDED_PF_BULK_KV=1` (`<=64K` 1-shot bulk KV+DSA gather across 6-way sharded KV) and `KIMI_PF_MOE_DOWN_PREFETCH=1` (`0 B` spills).
- Sustains **`877.2 / 879.4 / 851.7 / 869.3 / 861.0 / 812.0 tok/s`** cold prefill across `4K / 8K / 16K / 32K / 64K / 128K` (`143,460` tokens in `176.68 s`; `1.02 s` cached TTFT) in default `2M` sharded KV mode (`v1.2.0`), with `speedbench quick` median TTFT **`510 ms`**.
- **Prefill-only replicated shared K2 + router (row owner).** At boot every rank all-gathers the five peer TP6 shards of `shared_k2` and `w_router` for all MoE layers once over `comm_v5` (`+3.30 GiB`/rank; `+2.38 GiB` for shared K2 alone). Each sequence-parallel row owner then folds all six shared K2 partials in rank order on its own rows (`launch_shared_k2_prefill_v7_fold`, the exact `0 → p0 → … → p5` FP32 owner-reduce order) and runs all six router shards on its own rows, merging them with the same bitonic comparator as the down/router gather (`kimi_comm_v5_router_owner_merge`). This removes the shared FFN FP32 reduce-scatter and the BF16 half of the MLP-norm all-gather; results are bit-identical. Decode still reads only its own shard. Ranks agree in lockstep on the tier (shared K2 + router, shared K2 only, or none) from the node RAM plan and live `MemAvailable` with a `2 GiB` margin, and fall back together to the zero-RAM shared direct-row schedule when RAM is tight. `StartupDigest` `sched_ready` bits 19–20 mark the schedule; the `KIMIV807` NVMe fingerprint masks them.
- **MoE Down → ReduceScatter staging without an FP32 round trip.** With the post-WHT Down and the Down/ReduceScatter overlap, each output-block pass is zeroed just before its Down pass (the slice stays L2-resident for the Q14.17 `red.add` atomics instead of one `56 MiB` memset at `M=4096`), and `kimi_comm_v5_prefill_postwht_scatter_send` finalizes the Q14.17 slice (WHT128 + output signs, or the plain fallback) straight into the row-owner scatter staging. The FP32 accumulator is never written back: the consumed lines are dropped from L2 with `discard.global.L2`. The received bytes and the rank `0..5` owner fold are unchanged. The default pass plan is `{8, 8, 8, 4}` output blocks (was `{8, 8, 6, 6}`), so the ReduceScatter left exposed after the last Down pass carries 4 blocks instead of 6; `sched_ready` bit 21 marks it. A shared K2 side stream that only computes is joined after the MoE call instead of before `Send(0)`.

### 5. Dual-Rail RoCE Transport (`comm_v5/`)
- Raw `libibverbs` dual-rail 200G ConnectX-7 mesh (devices and RoCE v2 GID indices selected via `--verbs`, fixed `IBV_MTU_1024` path MTU) over a dedicated RoCE switch (e.g. MikroTik CRS812).
- Deterministic rank-ordered summation (`rank 0..5`) with BF16-wire / FP32-summed attention and dense-FFN collectives, FP32 MoE+shared collectives, Fast-30 decode collectives (`DR_FAST`, `CREDIT_FAST`, `DECODE_SPLIT_SHARED` paired owner-slice AR + owner-fused `up_proj` AllGather), and explicit workaround for the CUDA 13.0.88 `ptxas` `sm_121a` `ULEA.HI` codegen bug.
- Rank 0 binds its TCP bootstrap listener strictly to rank 0's configured `--peers` IPv4 (default port `29500`), verifies peer source IPv4 membership and `StartupDigest`, and exchanges RDMA QP metadata over an **isolated, trusted RoCE fabric** (see [docs/running.md](running.md)).

### 6. Distributed Exact Sharded Context & Certified DSA (`ctx_v6/`)
- **6-way token-page sharding** across all 6 Sparks: each rank stores `1/6` of MLA KV + DSA keys + certified bounds, reducing `1M` exact BF16 context from `33.00 GiB/rank` replicated to **`5.55 GiB/rank`** (`4.50 GiB` MLA + `1.00 GiB` DSA + `49.3 MiB` page + sub-page bounds; `98.5 MiB` at `2M`).
- **Live-verified default (`v1.2.0`):** **`1M` (`1,048,576`) native per-request context / `2M` (`2,097,152`) exact BF16 sharded KV pool** (`~11.0 GiB/rank`, leaving `5.53–6.18 GiB` free unified RAM/node with prefill replicas enabled, or estimated `~8.9–9.5 GiB` when replicas are skipped), with up to **`2.5M`** (`2,621,440`) exact sharded BF16 KV opt-in and verified 64-bit tail-page indexing (`0` stray writes).
- **Certified lossless DSA sub-page pruning:** Each 64-token sub-page stores an 8-bit box + ball certificate inside its page box (`400 B`), and every code is checked against the exact device decode. The upper bound is `min(box, ball)` per head with FP32 rounding slack. A seed wave over the top sub-pages yields an exact threshold, and every sub-page whose bound is strictly below it is skipped. Measured pruning: `90.6%` at `1M` on page-topic keys and `87.6%` on temporal (~85-token) topic keys (`0%` for `v1.2.0` page bounds). Every case has **`0/2048` diffs** against exhaustive FP32 top-2048, including adversarial 1-ULP ties and all-equal ties. The persistent sub-page scorer is bit-identical to the strided pipeline.
- **6-way split-KV MLA merge:** Online log-sum-exp FP32 merge (`32.1 KiB/row/layer`, `4.6 µs` at `M=1` on GB10) with explicit `NaN` propagation on corrupted shards and strided multi-layer slab support.

### 7. Continuous Batching, Lockstep TP6 Reclaim & Prefix-Tree Cache (`sched_v7/`)
- Heterogeneous `C = 1..16` continuous batching mixing chunked prefill slices and branching SpecTree decode rows in a single forward pass.
- **Deterministic TP6 lockstep reclaim:** Eliminates non-deterministic `cudaEventQuery()` LIFO page-pool reordering across TP6 ranks via lockstep reclaim mode, Phase 2a/2b commit splitting, deterministic `node_id` LRU tie-breaking, and rank-uniform page-boundary sync gating.
- **0-byte KDA pointer-swap commit (`4.2 µs` mean on GB10):** Commits accepted KDA recurrent states by swapping slot indices instead of copying 71 MiB/seq states.
- **256-token Radix Prefix-Tree Cache:** Shares both MLA KV pages and KDA+conv checkpoints across concurrent requests (`69.8×` cached TTFT speedup at `32K`, `61.0×` at `64K`, `172.5×` at `128K`), with explicit `SCHED_ERR_ADMISSION` backpressure on pool exhaustion.

### 8. Speculative Decoding (`dspark_tree/`, `spec_boost_v7/`)
- **`dspark_tree/`:** 5-layer `sm_121a` GPU `DSpark` backbone (`3.484 ms` TP6 1-pass on GB10, `lm_head` at `240.4 GB/s`), sharded `fc` + overlapped tap ingest, Top-256 Markov shortlist (`56 µs`), single-CTA GPU Best-First `SpecTree` (`142 µs`), and dynamic draft sizing (`SPEC_DYN_M`): the `C=1` verify horizon (`spec_boost_v7/spec_horizon.hpp`) verifies `M=4` on a weak depth-1 confidence head, drops trailing rows with survival probability below the exit gate (`0.103` with the default cost model) down to `M=3` when the measured row-cost model (`84.6 ms` at six rows, `5.39 ms` per row) agrees, and extends in pairs up to `M=12` when the confidence head or the 6th-row survival probability (`>= 0.301`) opens it, never beyond the remaining context / `max_tokens` cap. Each sequence keeps its own acceptance estimator and copy index ([internals.md](internals.md#per-sequence-drafter-state)). SAM-Grace feedback credits only committed rows that SAM itself introduced.
- **Draft-only `W6A8` DSpark layers:** `dspark_tree_init` (`DSparkWeightsRef::draft_w6a8_layers`, always set by the engine) requantizes the 5 layers' `q/k/v/o/gate/up/down` MXFP8 weights to MXFP6 `E2M3` tiles (`6.25` bits/weight) in a context-owned arena and runs them on `mma.sync ... kind::mxf8f6f4 .e4m3.e2m3` (`−454 µs` per TP6-slice draft step on GB10). Lossless: the target verifies every draft token. The engine then releases the MXFP8 layer storage. `W4A8` was measured and rejected for the drafter (draft agreement far below the MXFP8 noise floor). `StartupDigest.sched_ready` bit 24 records the draft format (startup-only, masked from the NVMe fingerprint).
- **TP6 DSpark head compaction:** with the TP6-sharded `fc` projection, the engine moves this rank's `w_fc` / `s_fc` rows, both norms, the confidence head and both Markov matrices into one `cudaMalloc` arena (`LoadedDSpark::compact_head`, `DSparkWeightsRef::fc_rows_sliced`) before `dspark_tree_init`, then releases every `SEC_DSPARK` slab (`pack_v6_release_dspark_slabs`) or the safetensors head arena. Bit-identical drafts; `+550 MiB`/rank MemAvailable with the layer release (was `+283 MiB`).
- **`spec_boost_v7/`:** Suffix-Automaton (SAM) exact prompt/context n-gram draft augmentation fused with DSpark tree candidates (zero extra target cost, output-identical target verification).
- **Skeleton SAM (`spec_boost_v7/skeleton_sam.*`):** Identifier-agnostic copy index on the Grace CPU. Token windows (16/10/6) are encoded with Baker parameterized matching: frequent session tokens stay literal, other tokens become back-reference distances. A match replays the history continuation through the inferred identifier renaming, so repeated code, JSON and tool-call shapes with new local names yield exact draft continuations. The index is rebuilt deterministically at fixed epochs (64/256/1024/4096 tokens, then every 2048), so all TP ranks hold the same index.
- **Online teacher-label RLS (`spec_boost_v7/draft_rls.cpp`, library and host tests only; not called by the engine):** The intended design: each sequence keeps a 65-dimensional exponentially weighted RLS model (`P[65×65]` + `w[65]`, `34,360 B`, Sherman-Morrison rank-1 updates, `λ = 0.997`, `diag(P) ≤ 8`). Every verified step labels every non-root tree node, on accepted and rejected branches, with whether the target chose it at its parent. The model would recalibrate a larger GPU candidate tree and keep the best-first calibrated subtree. It is unwired because, at `T = 0` on live 6× Spark, its cold-start prior and the oversized candidate tree, which bypassed `recycle_prev_draft_tree`, lowered short-prose acceptance (`3.084 → 2.943` tok/step).
- **Coupled Gumbel-Max drafting (`T > 0`):** `launch_dspark_coupled_gumbel_shortlist[_batched]` adds `T·G(seed, root_pos + depth, id)` to the draft shortlist logits before the unchanged SpecTree kernel. This is the same Philox draw the target sampler uses at that node, so the drafter ranks candidates by its estimate of the target's own Gumbel-Max argmax.
- **Lossless Verification (`src/kernels_extra_dspark.cu` + `dspark_tree/dspark_verify_host.cpp`):** Exact greedy and coupled sharded FP64 `Philox4x32` Gumbel-Max verification at RNG position `kv_len + depth` (`spec_tree_rng_positions`), matching no-draft decode of the same engine, alongside SpecInfer residual rejection sampling preserving the same-engine target distribution. The engine target sampler applies temperature only; batched `top_p < 1` at `T > 0` is still rejected at admission. The host verifier supports `top_k`/`top_p`, and the tests cover those modes. All draft boosters change proposals only.

### 9. Opt-In L2 NVMe Prefix Cache (`nvme_cache_v8/`)
- Disabled by default (`0` directories/files created unless `--nvme-cache-dir` is passed or a non-empty `KIMI_FAST_NVME_CACHE_DIR` environment variable is inherited on all 6 ranks in lockstep).
- Persists 256-token prefix blocks (header token IDs + BF16 MLA KV + FP32 KDA checkpoints) with `0700`/`0600` permissions, bounded disk budget (`200 GiB` default), `150 GiB` min-free floor, `72 h` idle TTL, and `30 d` hard max age. See [docs/running.md](running.md) for retention and purge guidance.
