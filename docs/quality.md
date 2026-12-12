# Quality, Precision & Verification

This document specifies the exact numerical precision used by `kimi-fast` on `Kimi-K3.1-Pro` (`exlr8-k1p5`), which invariants are exact relative to the engine's own target path, and the measured KL divergence against the reference engine (`Tessera Wave 7a` in BF16 KV / BF16 sum-wire mode).

---

## 1. Precision Contract

Relative to the published `kindlingai/Kimi-K3.1-Pro-exlr8-k1p5` checkpoint (1.5-bit Trellis MoE experts + BF16 dense weights), `kimi-fast` uses the following precision at runtime:

| Component | Precision in `kimi-fast` | Notes |
|---|---|---|
| **MoE routed experts** | `exlr8-k1p5` (1.5-bit Trellis) | Loaded directly from checkpoint; FP32 accumulation |
| **Dense weights** (`KDA`, `MLA`, `o_proj`, dense FFN, shared expert, `lm_head`) | **BF16 → MXFP8 at load** | Same dense quantization recipe as Tessera |
| **Dense activations** | **Quantized to FP8 (E4M3)** in both prefill and decode | Applies to dense MXFP8 GEMV/GEMM inputs |
| **Attention & dense-FFN partial sums** | **BF16 on the wire**, summed in **FP32** | Deterministic rank order `rank 0..5` across 6 Sparks |
| **MoE & shared-expert partial sums** | **FP32** on the wire, summed in **FP32** | Deterministic rank order `rank 0..5`; post-reduction FP32 `RMSNorm -> up_proj` |
| **MLA KV cache & DSA index keys** | **BF16** | Default 6-way token-page sharded (`1M` context / `2M` KV pool, `2.5M` opt-in); replicated only for `<=32K` single-node/small tests |
| **KDA recurrent state & `AttnRes` mixing** | **FP32** | Exact causal decay ordering and FP32 router top-16 with deterministic ID tie-breaking |

### Prefill vs. Token-by-Token Decode Sensitivity
Chunked prefill (`prefill_v7/`) and single-step decode use the same precision contract (MXFP8 weights, E4M3 activations, BF16-wire attention sums, FP32 MoE sums), but differ in floating-point reduction order (GEMM tile blocking, WY/grouped KDA accumulation, expert-ID vs. router-rank MoE reduction, and Tensor Core vs. scalar MLA V-unabsorb reduction). On short prompts (38–49 tokens), matching all four reduction orders (`GEMV`, sequential `KDA`, decode `MoE`, and scalar `mla_unabsorb_v_coalesced_decode_kernel`) makes **all `93 / 93` layers bit-identical (`0 / 7168` diffs, `top10_KL = 0.00000000`) on 3/3 prompts (`p01_prose`, `p07_math`, `p09_agent`)**. Without forced reduction-order equalization, 1-ULP floating-point differences amplify across 93 layers through discontinuous E4M3 activation quantization and discrete Top-16/896 MoE routing, causing measurable first-token KL divergence between chunked prefill and sequential decode. On a `6,664`-token long-context prompt crossing the `4096` chunk boundary, multi-block WY KDA (`104` blocks), and `DSA` Top-2048 (`4,616` sparse positions), `prefill_v7 (chunk=4096)`, `prefill_v7 (chunk=2048)`, and `prefill_v5 (chunk=1024)` produce identical 20-token completions (`exact_text_match = True`, retrieving the exact mid-context record checksum `467`) with first-token `KL(v7@4096 vs v7@2048) = 0.00553`, `KL(v5@1024 vs v7@2048) = 0.00502`, and `KL(v5@1024 vs v7@4096) = 0.02115`. Consequently, chunked prefill is **not** claimed to be bit-identical to sequential decode.

---

## 2. Exact Engine-Internal Invariants

Within the engine's precision contract above, the following optimizations preserve the engine's own target distribution and state:

1. **Speculative Verification (Lossless Target-Equivalent Decode):**
   - **Greedy (`T = 0`):** exact argmax verification along the accepted draft tree path. Verify steps of `17` to `64`
     rows (long copies at `C=1`, batches of `9` to `16` streams) run on the wide decode kernels, which since `v1.5.2`
     give each row the same arithmetic as a step of up to `16` rows (`KIMI_WIDE_DECODE_FAST`, default on). Section 4
     lists when outputs can still differ between runs.
   - **Stochastic (`T > 0`, `top_p`):** exact sharded FP64 `Philox4x32` Gumbel-Max coupled sampling (inlined in `src/kernels_extra_dspark.cu`, token-identical to sequential target decode). `dspark_tree/test_dspark_tree` checks the host tree verifier `500/500` bit-exact against one-node runs of the same verifier, and compares it with an independently written sequential sampler (temperature, `top_k`, `top_p`, Philox checked against the Random123 known-answer vectors). `bench/test_gumbel_golden` checks the GPU sampler against a CPU FP64 golden reference. The other stochastic verifier is SpecInfer residual rejection sampling (distribution-equivalent to target decode; verified `KL = 0.000002`, `TVD = 0.00067` over `200,000` trials).
   - Both `DSpark` Markov `SpecTree` candidates and `spec_boost_v7` Suffix-Automaton (SAM) drafts affect only which candidate tokens are proposed, never the target distribution of emitted tokens.
   - Verified on live 6× Spark: `DRAFT=1` (`B=6, W=4, COMMIT_OVERLAP=1`) matches `DRAFT=0` identically (see Section 3 for exact verified prompt and token counts).
2. **Certified DSA Sub-Page Pruning & Sharded MLA (`ctx_v6/`):**
   - Per-64-token-sub-page box + ball certificates (8-bit codes inside the page box, each verified against the exact device decode) give a strict FP32 upper bound on each sub-page's maximum DSA score. A sub-page is pruned only when its upper bound is strictly below the exact 2048th score of an already-scored seed set.
   - Verified **`0/2048` diffs** on every row (`M = 1/6/8`, with and without staged ancestors) against exhaustive FP32 top-2048 over the same scores. The regimes were page-topic keys (`90.6%` pruned at `1M`), temporal topic segments (`87.6%`), real layer-3 weight projections, shuffled random worst-case keys (`0%`), 1-ULP adversarial near-ties and all-equal ties, at `8K`, `64K`, `262K` (+partial pages) and `1M` 6-way sharded (ranks 0/3/5).
   - An independent CPU check confirms that every committed key lies inside its decoded box and ball. Incremental ingest/commit bounds match a full rebuild bit-for-bit.
   - The remote-KV row cache of the long-context single-sequence path (`src/remote_kv_cache.h`) only changes which KV rows travel over the network: the attention reads the same rows in the same order. Its check build (`-DKIMI_REMOTE_KV_CACHE_CHECK=1`), which gathers every row a second time and compares, found `0` differing rows in `125` million across long-context, overlapped and copy workloads, and reports deliberately injected faults (`=2`).
   - 6-way split-KV FP32 log-sum-exp merge distinguishes empty shards (`l = 0, m = -inf`) from corrupted shards and propagates `NaN` rather than silently masking faults.
3. **Continuous Batching, Deterministic TP6 Reclaim & Radix Prefix-Tree Cache (`sched_v7/`):**
   - Interleaved `C = 1..16` heterogeneous batches (mixing chunked prefill and branching decode with mid-flight cancellations) match isolated single-sequence runs on the same kernel path with `0` bit-diffs across KDA state, conv state, MLA KV pages, and Philox RNG state.
   - Deterministic TP6 lockstep reclaim mode (active whenever distributed control is enabled) removes rank-local `cudaEventQuery()` LIFO pool ordering jitter across the 6 ranks via Phase 2a/2b commits, `node_id` LRU tie-breaking, and rank-uniform page-boundary sync gates (`prev_pos % SCHED_PAGE_TOKENS`).
   - 256-token Radix Prefix-Tree Cache hits restore cached prefill KV pages and KDA+conv checkpoints produced by the same prefill path (`0` bit-diffs vs. re-running the identical chunked prefill on those blocks).
4. **Fail-Closed Runtime & Frontend Contract (`front/`, `src/`, `comm_v5/`):**
   - Startup initialization failures — missing required tensors, mismatched dtypes/shapes/byte lengths (including embeddings on both safetensors and `pack_v6` load paths), or `StartupDigest` mismatches across ranks — fail closed and exit non-zero before `kimi-serve` binds its HTTP listener. Runtime faults after startup — out-of-range context positions, RDMA completion failures (`ibv_wc.status != IBV_WC_SUCCESS`), or failed sequence releases — fail loudly and latch `/health` → `503 Service Unavailable`.
   - `kimi-serve` fails closed to safe single-stream greedy mode unless native `kimi_fast_query_caps()` returns `abi_version == 1`, enforces `--max-model-len` independently of `--kv-cache-tokens`, validates model IDs and `f32`-narrowed sampling bounds before inference, enforces pre-tokenization admission limits (`max_in_flight=64`), requires explicit terminal `Done` events on batched streams, and maps `top_k == 1` explicitly to greedy decoding.

---

## 3. Reference Parity Gate vs. Tessera BF16 & Live Quality Checks

### Full Reference KL Gate (`tesserax-wave7a --kv-dtype bf16 --sum-wire bf16 --slots 1`, no drafter)
Measured directly on the 6× DGX Spark cluster (separate from the `results/` `speedbench` archive) across 88 prompts (6 domains: `prose`, `code`, `math`, `struct`, `agent`, `long_dsa > 2K`), `13,288` total reference tokens (`13,264` clean tokens excluding `24` split-UTF8 `U+FFFD` positions in `math_15`):

| Comparison | Scope (`N` positions) | Mean KL | p95 KL | p99 KL | Top-1 Match | Flips (`<0.2 / 0.2–1.0 / >1.0 nat`) |
|---|---|---:|---:|---:|---:|---:|
| **Tessera R1 vs. R2** (self-noise floor, 23 prompts) | Decode (`pos>=1`, `N=3,117`) | `0.00021` | — | `0.00562` | — | `4 / 0 / 0` |
| **Tessera R1 vs. R2** (`>2K DSA`, 3 prompts) | Long DSA decode (`N=210`) | `0.00180` | — | — | — | `0 / 0 / 0` |
| **`kimi-fast DRAFT=0` teacher-forced** (88 prompts, zero truncation) | Clean decode (`pos>=1`, `N=13,176`) | **`0.00599`** | `0.03104` | `0.07961` | `97.71%` | `163 / 138 / 1` (`1 / 10,967` at `>1 nat`) |
| **`kimi-fast DRAFT=0` teacher-forced** (`>2K DSA`, 8 prompts) | Clean long DSA decode (`N=665`) | **`0.00506`** | — | `0.06775` | `98.20%` | `4 / 8 / 0` (`0 / 574` at `>1 nat`) |
| **`kimi-fast DRAFT=0` teacher-forced** (88 prompts) | First token after prefill (`N=88`) | **`0.03458`** | — | `0.14698` | `84.09%` | `9 / 5 / 0` |
| **`kimi-fast DRAFT=0` free-gen** (prefix-matched, 88 prompts; `74/88` diverged, median prefix `38.0`) | Decode (`N=4,565`) | `0.00297` | — | `0.04167` | — | `37 / 23 / 0` |
| **`kimi-fast DRAFT=1 (B=6 W=4 OV=1)` vs. `DRAFT=0`** (23 prompts, incl. `312` `>2K DSA`) | All tokens (`N=3,465`, `0/23` diverged) | **`0.00000`** | `0.00000` | `0.00000` | **`100.00%`** | **`0 / 0 / 0`** |

- **Per-domain teacher-forced decode (`N` / mean KL / `>1.0 nat` flips):** `struct` (`2,505` / `0.00123` / `0`), `math` (`2,425` / `0.00378` / `0`), `long_dsa` (`673` / `0.00514` / `0`), `code` (`2,541` / `0.00645` / `0`), `prose` (`2,560` / `0.00750` / `0`), `agent` (`2,560` / `0.01196` / `1` — `agent_02 pos=145`, margin `1.125`, `KL=0.1554`, `' limits'` vs. `' running'`).
- **Math domain accuracy (`16` prompts, `max_tokens=160`):** Tessera R1 **`8/16`** vs. `kimi-fast DRAFT=0` **`8/16`** (`0` wrong answers on either engine; remaining 8 truncated mid-derivation at 160 tokens). On the no-think mental-arithmetic probe `(17*23)+(41*19)-108` (`p07_math`, `reasoning_effort=none`), Tessera BF16 itself outputs `'1002'` (`'100'` at `9.6–10.2%`, `'106'` at `<=3.3%`), matching `kimi-fast` sequential decode (`'100'` `11.4%`, `'106'` `7.8%`).

### Verified Component & Serving Gates

| Gate | Scope | Verified Result | Artifact / Test |
|---|---|---|---|
| **Live 6× Spark Quality Guard (`v1.0.0`)** | 30 deterministic arithmetic, fact, JSON/format, code & multilingual prompts (`speedbench-guard-v1`) + 2 sentinels | **`30 / 30` PASS**, **`2 / 2` identical sentinels** (`0.056%` drift, `0` errors) | [`results/kimi_fast_v100_quick.json`](../results/kimi_fast_v100_quick.json) |
| **Real Layer-3 DSA + MLA Parity** | Real `Kimi-K3.1-Pro-exlr8-k1p5` weights on GB10 | `2048/2048` exact top-K match (`max_score_err = 3.81e-6`), incremental bounds bit-exact | `ctx_v6/test_ctx_v6` |
| **1M Sharded Top-2048 + Tree MLA** | 6-way sharded `1,048,576`-token pool + 12-node branching SpecTree | `2048/2048` bit-exact (`0` diffs), dense tree `0` bit-diffs, strided slab bit-exact, `NaN` propagation verified | `ctx_v6/test_ctx_v6` |
| **Batched KDA + Prefix Cache + Soak** | 8-session interleaved batch, 4-agent 4K prefix cache, 32K single-seq 16-slot soak, 100-cycle soak | `0` bit-diffs across KDA/conv/MLA/Philox (same kernel path), `0` stalls, `0` leaked pages/slots | `sched_v7/test_sched_v7` |
| **DSpark + Speculative Verifiers** | Real `DSpark` + `exlr8-vocab` weights on GB10 | Top-256 Top-1 `dz = 0.0000`, Gumbel-Max `500/500` bit-exact vs one-node runs of the same verifier, SpecInfer `KL = 0.000002` | `dspark_tree/test_dspark_tree` |
| **Standalone Frontend (`kimi-serve 1.0.0`)** | XTML parser and renderer, C17/C++17 ABI, `C=8` concurrent HTTP/SSE, independent `--max-model-len` cap, overload `503`, terminal-event validation, Prometheus `/metrics`, tool-call render round trips | **`125 / 125` PASS** (`88` library + `1` binary + `28` + `4` + `4` integration: health and tool streams, mock FFI, render round trip) | `cargo test --locked` (`front/`) |

---

## 4. Reproducibility

What the output of a `T = 0` request depends on, in the default (lossless) mode.

**Guaranteed.** A request that runs alone from admission to its last token (no other request shares any of its
steps) gives the same tokens on the same build and serving profile when it finds the same prefix-cache state: no
hit, or a hit of the same length (`usage.prompt_tokens_details.cached_tokens`) on blocks the same earlier request
published. Its draft trees, verify widths and step boundaries then depend only on its own tokens: the acceptance
estimator and the copy index belong to the sequence, the copy index is a pure function of the committed tokens, and
whether a copy is verified as one wide step depends only on those tokens
([internals.md](internals.md#per-sequence-drafter-state)). Measured on six ranks: two `speedbench quick` runs
(`30` prompts, `T = 0`) in the same boot gave identical outputs on `30/30` prompts (`main` before `v1.5.0`: `25/30`).

**Not guaranteed.**

- **Concurrency.** When other requests share a step, the step runs batched kernels whose rounding can depend on the
  number of rows and on the other sequences in it. A request's output can change with the traffic running beside it.
- **The prefix cache.** A hit restores KV pages and a KDA checkpoint that earlier requests computed in their own
  prefill chunks (a prompt prefilled alone and one prefilled beside others are split at different points), and one
  hit can combine pages from one request with a checkpoint from another. Chunked prefill is not bit-identical across
  chunk sizes (section 1), so a run after a hit can differ from a cold run, and from a run whose cached prefix another
  request published. The drafter also keeps no context for a cached prefix, so its trees and step shapes differ from
  a cold run. Running a follow-up turn's fresh tokens as one pass adds no difference: its published states and outputs
  are the chunk plan's ([internals.md](internals.md#one-pass-per-follow-up-turn)). Since `v1.6.0` a hit can also
  end inside a partly filled page (partial-tip cache), and a request can wait for another request's prefill of a
  shared prefix and then hit it (cold-prefix coalescing).
- **Another build or drafting policy.** A change in the verify kernels, or in which steps use them, can round nearly
  tied logits the other way. Two builds that differed only in when a copy was verified wide gave different `T = 0`
  output on `11` of `30` `speedbench quick` prompts, while each build repeated its own output on `30/30`. So outputs
  are reproducible for a build, not across builds whose drafting or kernels differ. With the same drafter, `v1.5.1`
  matched `v1.5.0` on `30/30` quick prompts. `v1.5.2` changed the wide verify kernels and matched `v1.5.1` on `27/30`
  ([release results](benchmarks.md#v152-results)). `v1.6.0` default outputs were not compared with `v1.5.2` token by
  token; its own same-boot repeat matched on `30/30`.
- **Pool pressure.** When the KV pool cannot reserve a full step, the `C=1` verify cap is lowered for that step.
- **Sampling.** With `temperature > 0`, a request without `seed` draws a fresh seed, so repeated requests sample
  differently by design.

---

## 5. `--turbo` quality

`--turbo` is lossy by design: everything above applies to the default mode only. With `--turbo` the engine stores
part of the dense weights in 4 and 6 bits, verifies draft rows with fewer experts (Foveated-EDV, and since `v1.6.0`
an adaptive share of each draft row's router weight), sums the routed MoE all-reduce from BF16 partials, and runs
attention on tensor cores and prefill KDA in FP16 ([internals.md](internals.md#--turbo-lossy-4-bit-and-6-bit-weights)).
Row `0` of every verify step keeps full routing, but the accepted draft tokens and the bonus token come from
approximate rows, so `--turbo` output can differ from the default mode.

**What is checked for each release** (`v1.6.0`, plus the tool-call gate since `v1.6.1`):

| Check | Result |
|---|---|
| `speedbench` quality guard (`30` arithmetic, fact, format, code and multilingual questions) | `30/30` on all three measured builds, including the release build `23f770d` |
| `2` identical-text sentinels of `speedbench quick` | `2/2` |
| RealMark lane 1 (`16` multi-turn tool-call tasks at about `105K` context) | `16/16` tasks, `985.3–992.1` points over two runs on `af23458` and `b3254c3` (default mode on the release build: `979.1`) |
| Needle retrieval (`5` needles at `31.9K` and `126.9K` tokens of context, `b3254c3`) | `5/5` and `5/5` |
| Tool-call gate (`probe.py --gate`, thinking disabled): the two reproducer requests `5` times each, then the `8`-call set over HTTP and SSE (new in `v1.6.1`) | `v1.6.1`: `5/5` and `5/5`, `8/8` (`v1.6.0`: `0/5` and `0/5`, `7/8`) |

**The special-token guard.** Some tokens switch the model's output mode, for example the marker that ends the
thinking block. The rows that read such a control token, and their direct children, decide what comes right after
the switch, such as the first token of the answer. In `v1.6.0` development, a build that kept a fixed `80%` share of
each draft row's experts gave an empty answer after the end-of-thinking token on one of the `30` quality questions
(`29/30`). `KIMI_TURBO_EDV_SPECIAL_GUARD` (default on) therefore keeps the full top-16 experts and their gates for
those rows, under both EDV and expert pruning. With the guard every tested setting passed `30/30`
([benchmarks.md](benchmarks.md#v160-results)). The guard does not prove that a pruned row can never change an
answer elsewhere. It covers the one failure we observed, whose exact cause (which row, which logits) was not traced.

**What went wrong in `v1.6.0 --turbo`, and the tool-call gate.** The guard itself caused a regression in `v1.6.0`.
With thinking disabled, `--turbo` committed a control token (`<|close|>think<|sep|>`) inside a tool-call header
(`call tool="catalog_find` and then the marker instead of the closing quote), and the client received one tool call
with an empty name and arguments next to the correct one. Measured on the GPU: in the failing step the guard pinned
rows `0`, `1` and `2`, and their experts counted against the cap of `36` distinct experts that the other draft rows
share. With the mandatory picks they used `37.55` distinct experts on average, so in `52` of `92` MoE layers no slot
was left. The row that had to produce the closing quote kept `5.27` of `16` experts on average (`40.3%` of its gate
mass; one expert in `6` layers), and the marker beat the quote by a logit margin of `1.19`. In `v1.6.1` pinned rows no
longer use up that budget: the row keeps `13.5` experts (`89%` of its gate mass) and the quote wins by `+14.4` and
`+12.3` on the two variants of the request. The problem was found with an independent tool-call probe, and its gate
(`probe.py --gate`, table above) is part of the `--turbo` release checks since `v1.6.1`. On a deliberately hard set of
`64` requests (not an estimate of how often this happens in normal use), `v1.6.0 --turbo` returned `56/64` exact tool
calls with five empty-name calls, and `v1.6.1` returned `64/64`. The default mode returned `8/8` on the `8`-call set
in `v1.6.0` and runs the same device code in `v1.6.1`; `v1.5.2 --turbo` returned `8/8`.

**Not measured for `--turbo`.** KL divergence against the default mode or against a reference engine, full
benchmark suites, and image input. Run your own quality gate before you rely on `--turbo`.
