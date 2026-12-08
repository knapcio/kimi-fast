# Changelog

All notable milestones for `kimi-fast` are recorded here. Component measurements and full 6-node serving results are kept strictly separate; see [docs/benchmarks.md](docs/benchmarks.md).

| Release | Date | Cold Boot (6× Spark) | 6× Spark `speedbench` (`ALL` med / geo) | Highlights |
|---|---|---:|---:|---|
| [v1.1.0](#v110-2026-12-08) | 2026-12-08 | **`11.1–14.0 s` VMM / `17.4 s` cluster** | **`28.28` / `28.81`** (`+1.04%` / `+1.34%` vs `v1.0.0`; `longctx` **`+12.2%`**) | **2.91× faster `128K` prefill** (`662.0 tok/s`, `216.70 s`, `1.02 s` cached), **`64K` prefill `+64.5%`** (`701.0 tok/s`, `1.41 s` cached), **`256K` (`563 tok/s`) & `512K` (`467 tok/s`) exact BF16 NIAH `4/4` PASS**, **`+22.0%`–`+29.1%` multi-stream load** (`C=2: 30.09`, `C=4: 37.72`, `C=8: 47.74`, steady `BatchDSpark` `C=8: 62.0 tok/s`), **`2.30×` faster concurrent `16K` TTFT**, `0` warnings / `0 B` spills across `349/349` kernels |
| [v1.0.0](#v100-2026-12-07) | 2026-12-07 | **`~13 s` VMM / `~17 s` cluster** | **`27.99` / `28.43`** (`+51.5%` vs Wave 7a, `+33.6%` vs `v0.8.2`) | **Fast-30 decode** (`97.56 ms/step`, `31.3` prose / `42.4` code pure `C=1`), **1-shot bulk sharded prefill** (`712/706/660/589/426 tok/s` @ `4K..64K`, `21.9 tok/s` decode @ `143K`), **`sched_v7` TP6 lockstep reclaim**, **`O_DIRECT` VMM boot**, default **`1M` ctx / `2M` exact sharded BF16 KV** (`2.5M` opt-in), CUDA 13.0.88 `ULEA.HI` workaround, full security/validation/build hardening (`28/28` frontend tests, `30/30` guard) |
| [v0.8.2](#v082-2026-12-07) | 2026-12-07 | **`16.1–17.9 s`** | **`20.95` / `20.96`** (`+12.66%` vs Wave 7a, `p=0.000166`) | Full Wave 2 live on 6× Spark: **`30/30` guard**, **`2/2` identical sentinels (`-0.17%` drift)**, `v0.8.1` `C=1..16` (`52/52` OK, `33.56` block / `49.3` steady-state), `32K` cached TTFT `1.13 s` (`98.6×` faster), live `2M` 6-way sharded exact BF16 KV |
| [v0.7.0](#v070-2026-12-07) | 2026-12-07 | **`15.68 s`** | `18.65` / `19.30` (`agentic` **`24.65`**) | `pack_v6` **`15.68 s`** 6× Spark cold boot (`4.25×` faster than Wave 7a), `prefill_v7` (`5.0×` faster longctx TTFT), **`30/30`** `speedbench-guard-v1` PASS |
| [v0.4.0](#v040-2026-12-06) | 2026-12-06 | `~82 s` | **`20.99` / `22.28`** (`code` **`25.01`**, `structured` **`27.14`**) | Standalone `libkimi_fast.so` + `dspark_tree` (`B=6`) + `kimi-serve` surpassing Tessera Wave 7a (`+13.6%` median / `+19.7%` geomean) |
| [v0.1.0-alpha](#v010-alpha-2026-12-06) | 2026-12-06 | `82.3 s` | *bring-up* | Initial standalone modules: `src/` (`sm_121a` + `ibverbs`), `dspark_tree/` (`3.484 ms` GB10), `front/` (`kimi-serve` Rust ARM64) |

### Reference Comparison (`knapcio/speedbench` `run --mode quick --metrics`, 6× DGX Spark)

*(Cross-session `quick` screens; `v0.8.2` vs Tessera Wave 7a also includes a paired `speedbench compare` analysis in [docs/benchmarks.md](docs/benchmarks.md).)*

| Engine / Build | Cold Boot | `ALL` med / geo (`tok/s`) | `prose` | `code` | `agentic` | `structured` | `ALL` / `longctx` TTFT | Guard (`30`) | Raw JSON |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Tessera `Wave 7a` (`512`, `sl=3`, ref) | `66.7 s` | `18.48` / `18.61` | `16.92` | `19.50` | `21.13` | `21.58` | `679 ms` / `7,330 ms` | — | [`baseline_tessera_wave7a_quick.json`](results/baseline_tessera_wave7a_quick.json) |
| `kimi-fast` `v0.4.0` (`B=6` DSpark) | `~82 s` | `20.99` / `22.28` | `20.74` | `25.01` | `24.24` | `27.14` | `2,166 ms` / `51,377 ms` | — | [`kimi_fast_v4_b6_quick.json`](results/kimi_fast_v4_b6_quick.json) |
| `kimi-fast` `v0.7.0` (`pack_v6` + `prefill_v7`) | `15.68 s` | `18.65` / `19.30` | `16.44` | `18.65` | `24.65` | `22.54` | `848 ms` / `10,283 ms` | `30/30` | [`kimi_fast_v7_quick.json`](results/kimi_fast_v7_quick.json) |
| `kimi-fast` `v0.8.2` | `16.1–17.9 s` | `20.95` / `20.96` | `18.60` | `22.56` | `23.87` | `25.21` | `827 ms` / `1,214.1 ms` | `30/30` (`2/2` sent.) | [`kimi_fast_v82_quick.json`](results/kimi_fast_v82_quick.json) |
| `kimi-fast` `v1.0.0` | `~13 s` VMM / `~17 s` | `27.99` / `28.43` | `27.65` | `30.09` | `30.15` | `34.87` | `502 ms` / `755 ms` | `30/30` (`2/2` sent.) | [`kimi_fast_v100_quick.json`](results/kimi_fast_v100_quick.json) |
| **`kimi-fast` `v1.1.0`** | **`11.1–14.0 s` / `17.4 s`** | **`28.28` / `28.81`** | **`27.63`** | **`29.98`** | **`29.93`** | **`34.84`** | **`501 ms` / `695 ms`** | **`30/30`** (`2/2` sent.) | [`kimi_fast_v110_quick.json`](results/kimi_fast_v110_quick.json) |

---

## Unreleased — opt-in `--turbo` W4A8 dense decode weights (LOSSY, default OFF)

Opt-in only. Without `--turbo` no code path changes: the lossless MXFP8 default, the rank files and the `KIMIV807` NVMe fingerprint stay as they are, and there are no new `KIMI_*` variables (`39 → 39`). Live 6× Spark throughput and end-to-end quality (KLD, `speedbench`) have not been measured yet.

- **Format and kernel:** the dense decode weights are requantized at boot to MXFP4 (E2M1 + UE8M0 per 32, `4.25` bits/weight) and multiplied against the unchanged MXFP8 activations with `mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32...e4m3.e2m1...ue8m0` on `sm_121a`. Each E2M1 value occupies bits `[5:2]` of its 8-bit register container (verified on GB10). A new 256-byte W4 tile layout gives every lane both B fragments of a K=64 step from one 8-byte load, with no warp shuffles. Converted: KDA `qkvg`, `o_proj`, MLA `q_a`/`q_b`/`kv_a`/`g_proj`/indexer `wq_b`, the layer-0 dense FFN and the TP6 MoE `down_proj`/`up_proj`. Unchanged: `lm_head`, routed and shared experts, and the small KDA/DSA projections.
- **No repack, bounded peak RAM:** the boot converter processes SEC_DENSE layer by layer, relocates the small live tensors, and releases each 128 MiB VMM slab once nothing live remains in it, so the transient peak is one layer arena plus one slab above the non-turbo boot. Converted tensors keep their old pointers as registry keys, so `launch_mxfp8_gemv_multi`, `launch_mxfp8_prefill_gemm` and the prefill_v7 L1 launchers route them to W4 without call-site changes. Released addresses are re-backed by one read-only zero page. Real `rank2.kimi` on GB10: `469` tensors, MXFP8 `7.02 GiB` → W4 `3.62 GiB` in `0.91 s`, `+3.22 GiB` `MemAvailable` per rank.
- **Component speed (GB10, cold L2, `build/test_turbo_nvfp4`):** `kda_qkvg` `276 → 142 µs` (`1.94×`, M=1), `o_proj` `73.6 → 40.8 µs` (`1.80×`), MoE `down_proj` `28.5 → 16.4 µs`, `up_proj` `25.4 → 16.2 µs` (`1.5–1.7×` at M=1..16). `0` warnings, `0 B` spills.
- **Component quality (real layer-1 weights, rank-0 slices, M=16):** rel_L2 vs the BF16 product is `0.127–0.130` (cos `0.9916–0.9919`) for `--turbo`, `0.038–0.040` for MXFP8. Exact host emulation of W4A4 NVFP4 (`kind::mxf4nvf4`, UE4M3/16) gives `0.132–0.134`, so W4A8 is both more accurate and smaller (`4.25` vs `4.5` bits/weight).
- **Exactness checks:** the boot quantizer matches the host reference byte for byte. W4 → MXFP8 expansion is exact. The W4A8 GEMV and prefill GEMM produce 0-ULP the same output as the MXFP8 kernels on the expanded weights.
- **Wiring:** `kimi-serve --turbo` → new versioned entry point `kimi_fast_init_v2(cfg, &KimiFastInitOptions{struct_size, enable_turbo}, out)`. `KimiFastConfig` and `kimi_fast_init` are unchanged and the engine never reads the config padding, so existing callers keep the lossless default even with uninitialized padding. The frontend looks up `kimi_fast_init_v2` only for `--turbo` and refuses to start against an older library that lacks it (mock-FFI tests cover both cases). `StartupDigest` `sched_ready` bit 15 makes ranks with different settings refuse to start together, and the NVMe prefix-cache fingerprint keeps that bit.
- **Fail-closed integration (review fixes, after the merge with Wave L-1/K-6):**
  - Wide `17..64`-row verify GEMVs run W4 segments as consecutive 16-row W4A8 tiles; per-row results equal the narrow path.
  - A failed or skipped W4 dispatch (misaligned key, RDMA quarter staging, launch error) is never reported as handled. `launch_mxfp8_gemv_multi` now returns `bool`, and the failure is latched for `attn_res_take_launch_error()`. The decode, C=1 sharded and batched capture/step boundaries check the latch, so no graph or step keeps stale outputs.
  - The registry belongs to one owner per process: a second `--turbo` engine is rejected, and only the owner can clear the entries and scratch. A `shared_mutex` guards the registry and the hooks are atomics.
  - Slab release: the zero page is zero-filled through a private VA before any slab is unmapped, bookkeeping is reserved before mappings change, and any unmap/release/map/access failure aborts boot. A slab is released only after the last layer that references any tensor in it is converted. Overlapping or empty `SEC_DENSE` spans are rejected.
  - Conversion drains the stream on every exit before an arena is freed. It rejects E4M3 NaN bytes (`0x7f`/`0xff`) and the reserved UE8M0 scale `0xff`, and RAII guards own arenas and scratch until they are recorded. `LoadedLayer` pointers are visited as typed fields, with no `void**`/word aliasing.
  - The prefill expansion scratch is reserved at boot for both engine streams. It is never recorded into a CUDA graph (expansion refuses a capturing stream), and an allocation failure keeps its CUDA error for the caller. Decode L2 prefetches of converted tensors target their W4 tiles instead of the zero page.
  - Verified so far only on the macOS host: Rust tests, the strict CI guard, and clang host/device syntax checks against stub CUDA headers. The GPU build, `build/test_turbo_nvfp4` (new registry-contract checks) and live TP6 serving still need a GB10 run.

---

## Unreleased — Wave L-1 (wide verification)

- **Fewer collectives per wide step, and C=8 back on B=16 (`src/engine_batch.cu`):** batch steps above 16 rows run the down_proj/router all-gather once per layer instead of once per 16 rows. Wide verify steps (17 to 64 rows) also run the up_proj all-gather once per layer, and the attention/dense BF16 all-reduce once up to 50 rows (two balanced pieces above). That removes 278 collectives per step at B=32, 556 at B=48 and 740 at B=64. Every element is reduced or gathered exactly as before, so outputs are unchanged. The routed FP32 all-reduce and the shared column reduce keep 16-row pieces because their fused kernels take at most 16 rows. C=5..8 verify two rows per stream again (B <= 16, graphed decode path): on 6× Spark, C=8 measured 80.54 tok/s at B=16 against 71.03 tok/s with four rows per stream at B=32. `test_comm_v5` now checks the fused down_proj/router all-gather at 32/48/64 rows and the BF16 add-residual all-reduce at 32/48/50 rows. `test_wide_single_read` adds routed MoE cases where one expert is picked by 9 to 64 rows of a step.
- **Wide verification reads each weight once per layer (`src/kernels_dense_fp8.cu`, `src/kernels_moe_trellis.cu`, `src/engine_batch.cu`):** at 17 to 64 rows the dense MXFP8 GEMV, routed MoE, shared expert MLP and LM head no longer run once per 16-row tile. Dense and LM-head weight streams per layer drop from 2/3/4 at B=32/48/64 to 1, and shared expert streams from 4/6/8 to 1. A routed expert streams once per 8 picking rows of the whole step instead of once per tile it appears in. Outputs are bit-identical to the tiled path (`build/test_wide_single_read`). The B <= 16 kernels compile to the same SASS as before. Wide steps add about 27 MiB of batch-arena scratch.
- **Row budgets after merging with Waves I-1/K-3 (`src/engine_batch.cu`, `src/engine_api.cu`):** C=2..8 keep the expert-affinity waterfill over a 16-row budget, so every C=2..8 step stays at B <= 16 on the graphed decode path. Wide copies (B=17..64) run only at C=1: on live 6× Spark, C=4 copy steps averaged 16.53 rows/step and fell back to the ungraphed path (55.84 against 59.07 tok/s). C=9..16 verify three rows per stream (B <= 48) on the wide single-read path. Batch tree KDA keeps the one-wave DFS kernel for B <= 16 and uses the tiled 4-slice kernel only above 16 rows. The startup digest magic moves to `KIMIV815`.

---

## Unreleased — Wave K-6 (decode MoE sign factoring)

Decode-path port of the prefill v7 Pre-WHT FC1 / Post-WHT Down factoring. No new `KIMI_*` variables; `rank*.kimi` and the `StartupDigest` format are untouched. Live 6× Spark (branch build, before the merge with Wave L-1): `C=1` `92.24 ms`/step (p10 `87.23 ms`), `C=2` `44.93 tok/s`, `C=8` `81.76 tok/s`. After the merge, Pre-/Post-WHT runs on the `C=1` decode passes and on batch steps of at most 16 rows (decode-GEMV path). Wide `17..64`-row verify steps and the batch prefill MoE keep the baseline kernels, so their outputs are unchanged.

- **Pre-WHT FC1:** extra CTAs of the existing group-dispatch launch write `x_wht = WHT128(x * signs.in) / sqrt(128)` once per row in FP32 (`224 KiB`). Both decode FC1 kernels then scale it by the expert's per-block `gate_su` / `up_su` magnitude, with no per-expert `wht128` and no `gate_su` / `up_su` reads.
- **Post-WHT Down:** the Down epilogue writes `gate * m_e[ob] * y` (no `wht128`, no `down_sv` read). The top-16 reduce, or `kimi_comm_v5_ar_f32_routed_norm_quant_fused_postwht` on the fused AllReduce path, applies `signs.out * WHT128` once per row and block.
- **Compact magnitudes, not a 4 KiB copy:** only the `3584`-wide `gate_su` / `up_su` / `down_sv` vectors are sign-invariant. The `512`-wide vectors are already contiguous `1 KiB` runs in the blob. The side table keeps the `84` block magnitudes per expert (`192 B`, `168 KiB`/layer). Total device memory is `15.39 MiB` per rank for 92 layers.
- **Fail-closed:** at init every layer goes through the v7 bitwise `MoeV7SignMeta` verifier (`launch_moe_v7_verify_signs`). Each side of each layer falls back to the baseline kernels on any sign mismatch or non-finite scale. On `rank3.kimi`, Pre-WHT verified `92/92` layers and Post-WHT `92/92`.
- **Parity:** new test `bench/test_decode_moe_wht` (in `make test-unit`). Synthetic layer, `M = 1/6/16`, both FC1 kernels, explicit and `d_state` dispatch: max error `≤ 4.9e-5` of max output. Real `rank3.kimi` layers 1/23/46/69/92: `≤ 7.6e-5`. Single sign flips, `Inf` and `NaN` each disable exactly the affected side. New comm Test 15: `0`-byte diff.
- **Kernel time (GB10, one layer, median of 200, routing over all 896 experts):** `-0.9%` (`M=1`), `+0.2..0.5%` (`M=2`, noise), `-1.6%` (`M=4`), `-0.9..1.2%` (`M=6`), `-1.0..1.2%` (`M=8`), `-1.7%` (`M=16`) for dispatch + FC1 + Down + reduce. That projects to about `-0.1`, `0`, `-0.45`, `-0.4`, `-0.6` and `-1.7 ms` per 92-layer decode step.
- **Refactor:** the shared-expert fork, routed MoE and MoE AllReduce tail of `record_pass` and `run_dynamic_ctx_v6_pass` move into `KimiEngine::record_moe_ffn_tail` (`404 → 293` and `366 → 280` lines).

---

## Unreleased — Wave L-2 (lossless draft boosters)

Draft-side only. Target verification and the emitted token stream are unchanged (`KL = 0.0`), there are no new `KIMI_*` variables, and the `StartupDigest` and `KIMIV807` formats are untouched. Live 6× Spark throughput has not been measured yet.

- **Coupled Gumbel-Max drafting at `T > 0` (`C=1` and batched):** New `dspark_tree` kernels perturb the draft shortlist with the target's own Philox draw at `root_pos + depth` before the unchanged SpecTree builder. `GpuTreeBuildParams` and `DSparkBatchSeqReq` carry the temperature and seed. Host test, synthetic order-2 LM: speculative output equals sequential sampling at every token (`0` mismatches over `6` temperature/top-k/top-p configurations × `150` seeds), with `4.0–16.8×` more accepted draft tokens per step than uncoupled drafting.
- **Online teacher-label RLS draft calibration (library only, not wired into the engine):** Per-sequence `65`-dimensional RLS (`34,360 B`), updated on every verified tree row, with best-first re-selection of a larger candidate tree. On live 6× Spark at `T = 0`, the engine hook cut short-prose acceptance from `3.084` to `2.943` tok/step. The `12`-node candidate tree stopped `recycle_prev_draft_tree` from running, and the cold-start prior is noisy on short (`~76`-step) prompts. The `C=1` and batched paths are therefore back to the pre-L2 draft pipeline: dynamic-budget trim, then recycling, then SAM/Skeleton fusion, then the `spec_cap` trim. `draft_rls.cpp` stays as a tested library. Host test, shifted-target synthetic: `+5–38%` accepted tokens/step (mean `+18%`) and higher top-1 hit rate on all `4` documents. Also verified: bit-identical state across `6` concurrent ranks, exact reset to the prior, and select + observe takes `~9 µs` per step natively on an aarch64 laptop core (`~16 µs` inside a GCC 13 aarch64 container). Results are bit-identical between clang and GCC builds.
- **Identifier-agnostic Skeleton SAM:** Parameterized-match copy index fused into `sam_grace_fuse_tree`. Host test: a `14`-token exact continuation on renamed code, a `7`-token continuation on renamed JSON, and the renamed chain fused `6` deep into the draft tree. The index is `2.6 MiB` at `8192` tokens.
- **Refactors:** `dspark_tree_verify_lossless` and its Philox helpers moved to the CUDA-free `dspark_tree/dspark_verify_host.cpp`. `exec_verify_local` is split into `c1_*` helpers (`423 → 249` lines). New tests: `spec_boost_v7/test_wave_l2_host` (also runs in Tier-1 CI with `HOST_STUBS=1`) and `dspark_tree/test_coupled_gumbel_gpu` (GPU, needs no weights).

---

## v1.1.0 (2026-12-08)

Major long-context prefill, prefix-cache, sharded decode, and continuous-batching release (`124fe2c`, 100% compiled defaults, 100% lossless exact BF16 KV, `0` build warnings, `0 B` register spills across `349/349` `sm_121a` kernels):

- **Absorbed Direct Top-2048 Sparse MLA & Early 2-Stage TC-DSA Prefill (`prefill_v7/`, `src/kimi_prefill_v7_bridge.cu`, `src/engine_state.h`):**
  - Promoted `KIMI_PF_MLA_ABSORBED_SPARSE=1` (`O(M × 2048)` constant work up to `1M` context, `13.5×` faster sparse MLA kernel), `KIMI_PF_MLA_HGRP16=1` (0-ULP dynamic `h_grp` promotion up to `16`), early 2-stage TC-DSA (`KIMI_FAST_SHARDED_PF_2STAGE_MIN_KV=16384`), and decoupled `256K` MLA temp workspace (`KIMI_PF_SH_TMP_MLA_CAP=262144`) within the existing `1.50 GiB` workspace budget.
  - Lifts `speedbench longctx` (`results/kimi_fast_v110_longctx.json`) cold prefill to **`750.3 tok/s`** (`4K`, `+5.4%`), **`748.6 tok/s`** (`8K`, `+6.1%`), **`725.7 tok/s`** (`16K`, `+10.0%`), **`716.1 tok/s`** (`32K`, **`+21.6%`**), **`701.0 tok/s`** (`64K`, **`+64.5%`**), and **`662.0 tok/s`** at **`128K`** (`143,459` tok, **`216.70 s`** vs `v1.0.0` `629.54 s` = **`2.91×` faster**, `-412.8 s`).
  - Verified live on extended-context exact BF16 NIAH (`4/4` PASS, `7.8–9.0 GiB` free RAM/node): **`256K`** (`256,058` tok) cold **`563.0 tok/s`** (`454.8 s`), decode **`32.6 tok/s`**, cached TTFT **`1.37 s`** (`99.90%`, `332.7×`); **`512K`** (`512,018` tok) cold **`467.1 tok/s`** (`1,096.2 s`), decode **`29.8 tok/s`**, cached TTFT **`1.77 s`** (`99.96%`, `620.8×`).
- **Hierarchical & Near-Tail KDA Checkpointing (`sched_v7/`):**
  - Added `0 B`-overhead hierarchical interior KDA checkpoint thinning and default near-tail checkpointing (`KIMI_FAST_NEAR_TAIL_CKPT=1` at `>= 32,768` tokens), eliminating `64K–512K` cached turn-2 cliffs (`64K` cached TTFT `12.88 s` → **`1.41 s`**, **`9.1×` faster**; `128K` cached **`1.02 s`**, **`211.6×`** vs cold).
- **Sharded `>2K` Decode Cliff Fix & Decode Collectives (`src/`, `comm_v5/`):**
  - Enabled `KIMI_FAST_SHARDED_DSA_FAST` and sharded `C=1` CUDA graph capture, plus fused BF16 AR residual (`KIMI_COMM_V5_AR_BF16_RESIDUAL=1`) and fused routed F32 AR & MoE expert sort (`KIMI_COMM_V5_AR_F32_ROUTED_FUSE=1`, `KIMI_FAST_MOE_SORT_EXPERTS=1`).
  - Lifts `speedbench quick` (`results/kimi_fast_v110_quick.json`, `30/30` guard PASS, `2/2` identical sentinels) to **`28.28 tok/s`** median (`+1.04%`), **`28.81 tok/s`** geomean (`+1.34%`), **`28.21 tok/s`** aggregate (`+1.80%`), and `longctx` decode from `21.99` → **`24.68 tok/s`** (**`+12.2%`**, `133.9` → `117.7 ms/step`). Clean `thinking=off` (`max_tokens=1024`) decode reaches `27.8` prose / `28.2` code / `45.3 tok/s` structured.
- **Pipelined Prefill Compute, RoCE Transport & Time-Sliced Concurrent `prefill_v7` (`prefill_v7/`, `comm_v5/`, `src/`):**
  - Promoted 2-half SP row ping-pong (`KIMI_PF_V7_PINGPONG=1`), multi-segment MXFP8 GEMM (`KIMI_PF_V7_MULTI_GEMM=1`), `8×4 MiB` RoCE prefill slots (`COMM_V5_PREFILL_SLOTS=8`, saving `~600 MiB/node` vs `8×8 MiB`), `2xOB` MoE Down (`KIMI_PF_MOE_DOWN_2XOB=1`), and time-sliced concurrent `prefill_v7` (`KIMI_FAST_CONC_PF_V7=1`, `CHUNK=2048`, `MIN_REM=128`, `DEC_BURST=4`).
  - On concurrent `C=2` (`title + 16K build`), cuts `build` TTFT **`2.30×`** (`68.8 s` → **`29.9 s`**), reduces `title` latency **`-24.7%`** (`0/932` char diffs), and speeds total wall time **`1.82×`**.
- **Continuous Batching Speculation Budget & KDA Slab Pool (`sched_v7/`, `src/engine_batch.cu`):**
  - Enabled `KIMI_FAST_BATCH_OPT_BUDGET=1` (`C2_K=4`, `C4_K=3`), expanded the in-place KDA slab pool to `max(max_concurrency+18, 34)` with deterministic lockstep non-KV-evicting KDA checkpoint reclaim (`sched_v7_prefix_cache_reclaim_kda_slots`), added `b_cap=8` sharded bucket, and expanded batch graph cache to 4 entries.
  - Lifts `speedbench load` (`results/kimi_fast_v110_load.json`, `46/46` OK, `0` failed): `C=1`: `27.59` block (`30.03` med, `500 ms` TTFT); **`C=2`: `30.09 tok/s` block (`+22.0%`), `18.95` med (`+35.0%`)**; **`C=4`: `37.72 tok/s` block (`+29.1%`), `11.21` med (`+20.7%`), TTFT `-34.5%` (`3,199` → `2,095 ms`)**; **`C=8`: `47.74 tok/s` block (`+11.2%`), TTFT `-40.0%` (`6,357` → `3,813 ms`)**. Steady-state `BatchDSpark` (`max_tokens=256`, `T=0`, no-think, `0` diffs): `C=1: 33.7`, `C=2: 34.5` (`19.7`/stream), `C=4: 47.7`, **`C=8: 62.0 tok/s`**.
- **Wire Handshake & Persistent NVMe L2 Prefix Cache Compatibility (`comm_v5/`, `nvme_cache_v8/`):**
  - Bumped cross-rank startup wire handshake to **`KIMIV809`** while preserving persistent NVMe L2 prefix cache fingerprint compatibility at **`KIMIV807`**.

---

## [1.0.1] - 2026-12-07

Targeted hotfix for concurrent long-context batched prefill (`B > 16`) and error diagnostics in `libkimi_fast`:

- **Chunked Sharded DSA Top-2048 Merge (`src/engine_batch.cu`, `ctx_v6/dsa_indexer.cu`):**
  - Chunked `ctx_v6_dsa_merge_ranks_topk` in lockstep with the `CTX_V6_MAX_TREE_M` (`16`-row) rank all-gather slices inside `exec_batched_forward_v8`, eliminating `KIMI_FAST_ERR_INVALID_ARG` failures when `B_grid > CTX_V6_MAX_M` (`16`) during concurrent batched prefill (`C >= 2`).
  - Switched `ctx_v6_dsa_merge_ranks_topk` to `cudaPeekAtLastError()` so kernel launch errors remain available to caller diagnostics instead of being cleared before logging.
- **Safe `C >= 2` → `C=1` Mid-Prefill Transition (`src/engine_api.cu`):**
  - Gated replicated `ctx_pools` prefill routing on `init_prefill_pos == 0u` / `m.prefill_pos == 0u` rather than `prefix_hit_tokens == 0u`, ensuring sequences that start prefill in a concurrent `C >= 2` batch and transition to `C=1` mid-prefill under `sharded_kv` route safely without stale or missing `ctx_pools` KV pages.
- **MoE Prefill Error Propagation & Fail-Closed Diagnostics (`src/engine_batch.cu`, `src/engine_api.cu`):**
  - Checked the `bool` return value of `kimi_v5::launch_moe_prefill_full` in `exec_batched_forward_v8` after joining `stream_side` (`ev_join`), preventing KV commit and sampling on MoE prefill failure while preserving CUDA stream/graph-capture join invariants.
  - Signaled `kimi_comm_v5_inject_error(comm, COMM_V5_ERR_STOPPED)` before eager-path `stderr` logging in `exec_batched_forward_v8` (`fail_body` and `fail_fast_closed`) so stderr backpressure cannot delay peer fault propagation.
  - Added concise `stderr` diagnostics across `exec_batched_forward_v8` failure sites and `kimi_fast_run_follower` RPC handlers, and checked `cudaStreamSynchronize(eng->stream_main)` in `CTRL_VERIFY`, `CTRL_COMMIT`, and synchronous `CTRL_BATCH_STEP`.

---

## v1.0.0 (2026-12-07)

First public release of `kimi-fast` (`libkimi_fast/1.0.0` + `kimi-serve 1.0.0`), verified live across all 6 NVIDIA DGX Sparks (`0` compiler warnings, `0 B` stack/register spills across all `sm_121a` kernels):

- **Fast-30 Decode Pipeline & Default Tuning (`comm_v5/`, `src/`, `dspark_tree/`):**
  - Promoted `DR_FAST=1`, `CREDIT_FAST=1`, `MLA_MULTIROW=1`, `SKIP_CTRL_SYNC=1`, and `KIMI_COMM_V5_DECODE_SPLIT_SHARED=1` (paired owner-slice AllReduce in batched/fallback decode and owner-fused `up_proj` AllGather) to production defaults.
  - Locked in `KIMI_FAST_SPEC_BUDGET=6`, `WIDTH=4` (cap `8`), `DEPTH=5`, `SPEC_DYN_M=1` (`M4_CONF=0.35`, `M8_CONF=1.0`), `SINGLE_RAIL_THRESH=12288`, `COMMIT_OVERLAP=1`, `RTR_OVERLAP=1` (high-priority side-stream bitonic Top-16 router overlapped behind `down_proj`), `DSPARK_SHARD_FC=1`, `DECODE_SH_OVERLAP=1`, `LOCAL_SAM=1`, `DSPARK_TAP_OVERLAP=1`, `BATCH_SPEC=1`, `L2_PREFETCH=1`, `FAST_PROXY=1`, and `PF_SH_COMM_OVERLAP=1`.
  - Lifts `speedbench quick` (`results/kimi_fast_v100_quick.json`, commit `e9ab27a`) to **`27.99 tok/s` median / `28.43 tok/s` geomean** (`+51.5%` median vs Tessera Wave 7a, `+33.6%` median vs `v0.8.2`), **`502 ms` median TTFT**, **`97.56 ms/step`**, **`2.789 tok/step`**, **`30/30` quality guard PASS**, and **`2/2` identical sentinels (`0.056%` drift)**; pure `C=1` decode reaches **`31.3 tok/s` prose / `42.4 tok/s` code**.
- **Sharded 1-Shot Bulk Prefill & MoE Prefetch (`prefill_v7/`, `src/kimi_prefill_v7_bridge.cu`):**
  - Enabled `KIMI_FAST_SHARDED_PF_BULK_KV=1` (`<=64K` 1-shot bulk KV+DSA gather delivering `2.0×–3.0×` faster default `2M` sharded prefill with `0.00000` top-5 parity) and `KIMI_PF_MOE_DOWN_PREFETCH=1` (`0 B` spills) by default, while demoting `KIMI_PF_V7_SP_BF16_ONLY` and `KIMI_PF_V7_UP_A2A_F32_FUSE` to opt-in (`0`).
  - Live `longctx` in default `1M` native context / `2M` exact sharded BF16 KV mode: **`711.9 tok/s`** (`4K`, `0.46 s` cached), **`705.5 tok/s`** (`8K`, `1.00 s` cached), **`659.9 tok/s`** (`16K`, `0.94 s` cached), **`588.7 tok/s`** (`32K`, `1.00 s` cached), **`426.2 tok/s`** (`64K`, `12.88 s` cached), and **`227.9 tok/s` cold / `21.9 tok/s` decode** at **`128K` (`143,461` tokens)**.
- **Deterministic TP6 Lockstep Reclaim (`sched_v7/`, `src/engine_api.cu`, `src/engine_batch.cu`):**
  - Eliminated non-deterministic `cudaEventQuery()` LIFO page-pool reordering across TP6 ranks in `sched_v7_commit_batch()` via lockstep reclaim mode (active whenever distributed control is enabled), Phase 2a/2b commit split, deterministic `node_id` LRU tie-breaking, and bounded/checked `cudaEventSynchronize()`.
  - Fixed `est_batch_spec` OOM guard to use rank-uniform KV head counts (`3` for TP6, `16` otherwise) and made `C=1` `det_need_ctrl_sync` page-boundary gating independent of rank-local `num_kv_pages` via `prev_pos % SCHED_PAGE_TOKENS`.
- **`O_DIRECT` VMM Cold Boot & Default `1M`/`2M` Memory Envelope (`pack_v6/`, `ctx_v6/`):**
  - `O_DIRECT` direct-to-VMM `pack_v6` streaming loads `92.36 GiB`/Spark in **`11.68–13.16 s`** (`~13 s` rank 0, `~17 s` full 6-node cluster ready) without polluting the Linux page cache.
  - Default cluster launch runs **`1M` (`1,048,576`) native per-request context / `2M` (`2,097,152`) exact 6-way sharded BF16 KV** leaving **`9.51–10.65 GiB`** free unified RAM per Spark (`2.5M` exact sharded BF16 KV supported opt-in via `--kv-cache-tokens`).
- **CUDA 13.0.88 `ULEA.HI` Codegen Workaround (`comm_v5/`):**
  - Added explicit PTX/addressing workaround for the CUDA 13.0.88 `ptxas` `sm_121a` `ULEA.HI` codegen bug in `comm_v5` device collectives.
- **Security, Validation, Frontend & Reproducible Build Hardening:**
  - **Transport (`comm_v5/`):** Rank 0 binds the RDMA TCP bootstrap socket strictly to rank 0's configured `--peers` IPv4 (default port `29500`, `INADDR_ANY` only if `0.0.0.0` is explicitly configured), verifies peer source IPv4 membership and geometry, carries bounded in-flight frame deadlines, and expands `StartupDigest` to negotiate collective-affecting settings across all 6 ranks.
  - **Native Loader & Engine (`src/`):** Enforced exact embedding/tensor dtype, shape, and checked byte-count validation across both safetensors and `pack_v6` load paths; aligned engine version string to `libkimi_fast/1.0.0`.
  - **Rust Frontend (`front/`, `kimi-serve 1.0.0`):** Enforced per-request `--max-model-len` independently of `--kv-cache-tokens`; added pre-tokenization admission bounds (`max_in_flight=64`) and explicit HTTP error classification (`400`/`404`/`503`/`500`); required explicit terminal `Done` events on batched streams; made explicit `--lib` paths authoritative; fixed `--help` exit status; pinned `rust-version = "1.88"`, `repository`, and `readme` in `Cargo.toml`; expanded test suite to **`28/28` PASS** (`0` clippy warnings).
  - **Reproducible Builds (`Makefile`, sub-Makefiles):** Standardized `CUDA_HOME`, `NVCC`, `CUDA_INC`, and `CUDA_LIB` propagation across all sub-Makefiles, added full source prerequisites to `$(PREFILL_V7_LIB)`, and made `pack_v6` object builds consistently `-fPIC`.
- **Concurrency Load Suite (`speedbench load` & Steady-State `BatchDSpark`, commit `f59af45`):**
  - Official `speedbench load` ([`results/kimi_fast_v100_load.json`](results/kimi_fast_v100_load.json), `C=1/2/4/8`, `--duration 45`, `--max-tokens 160`, `--effort low`, **`42/42` completed**, `0` failed, `0` plan-digest mismatches across all 6 ranks): `C=1`: **`27.73 tok/s`** block (`30.28` med / `30.54` geo, `499.4 / 552.1 ms` TTFT med/p90, `2.88 tok/step`, `39.2%` accept), `C=2`: **`24.67 tok/s`** block (`14.04` med / `15.25` geo, `1,761.2 / 2,214.4 ms` TTFT, `1.66 tok/step`, `51.3%` accept), `C=4`: **`29.22 tok/s`** block (`9.29` med / `9.93` geo, `3,198.9 / 4,064.0 ms` TTFT, `1.17 tok/step`, `57.0%` accept), `C=8`: **`42.92 tok/s`** block (`7.02` med / `7.07` geo, `6,356.5 / 6,513.9 ms` TTFT, `1.07 tok/step`, `63.6%` accept).
  - Steady-state concurrent decode (`BatchDSpark`, `max_tokens=128`, `enable_thinking=False`, distinct from mixed-arrival `speedbench load`): `C=2`: **`35.69 tok/s`** agg (`19.23`/stream, `2/2` OK), `C=4`: **`41.22 tok/s`** agg (`12.50`/stream, `4/4` OK), `C=8`: **`51.00 tok/s`** agg (`6.44`/stream, `8/8` OK).

---

## v0.8.2 (2026-12-07)

Full end-to-end Wave 2 integration verified live across all 6 NVIDIA DGX Sparks (`0` warnings, `0 B` spills across every `sm_121a` kernel):

- **Deterministic Chunked Prefill & Pipelined Collectives (`prefill_v7/`, `src/kimi_prefill_v7_bridge.cu`):**
  - `BM=128` super-batched streaming-store deterministic MoE prefill (bank-conflict-free `out[8][132]`) + 4-slot sliding-window pipelined `comm_pf_ar_bf16`/`comm_pf_ar_f32` and `allgather_down_router`.
  - Cold `4K–32K` prefill at **`323–358 tok/s`** live across 6× Spark; combined with 256-token Radix Prefix Cache (KV-only intermediate nodes + exact KDA checkpoints), **`32K` (`35,904` tok) cached TTFT drops `111.02 s` → `1.13 s` (`98.6×` faster, `99.8%` cached)**.
- **Decode Latency & Speculative Prefix-Hit Recovery (`src/engine_decode.cu`, `src/engine_api.cu`, `dspark_tree/`):**
  - Post-`c_dr` `shared_k2` fork, warp-0 parallel Top-16 router (`c_dr` `19.49` → `7.41 ms`), multi-CTA `up_ag` (`7.01` → `5.14 ms`), async 5-pointer DSpark tap ingest, and `dspark_tree_set_kv_min_pos` lower-bound clamping so prefix-cached `longctx`/`agentic` prompts run full lossless DSpark speculative decode (`121.23 ms` 93L verify GPU, `129.94 ms` real server step).
  - Exact `max_accept_cap` clamping in `exec_verify_local` prevents partial page-boundary split-commits when `generated + accepted` crosses `max_tokens`.
- **Live 6× Spark `speedbench` & `2M` Sharded KV Verification:**
  - `speedbench quick` (`results/kimi_fast_v82_quick.json`): **`20.95` median / `20.96` geomean (`+12.66%` vs Tessera Wave 7a, `p = 0.000166`, faster in 6/6 categories)**, **`30/30` guard**, **`2/2` identical sentinels (`drift = -0.17%`)**, `-12.94%` measured TTFT.
  - `speedbench load` (`v0.8.1`, `results/kimi_fast_v8_load.json`): **`52/52` OK** (`C=1: 19.76`, `C=4: 24.31`, `C=8: 27.07`, `C=16: 33.56 tok/s` block / `49.3 tok/s` steady-state decode).
  - `speedbench longctx` (`v0.8.1`, `results/kimi_fast_v8_longctx.json`): `8K` (`14.9×` cached TTFT), `16K` (`42.1×`), `32K` (`98.6×`, `1.13 s` TTFT, `18.5–22.3 tok/s` decode).
  - Live `2M` exact BF16 6-way sharded KV (`2,097,152` tok): **`17.66 s`** cold boot, **`6.95–8.49 GiB`** free RAM/Spark, verified on `>2K` sharded DSA + zero-head-mixing Selected-KV Gather needle retrieval, `91%` sharded prefix cache hit, tool calling, and `C=4` concurrency.

---

## v0.8.0-wave2-prep (2026-12-07)

Wave 2 continuous batching (`C=1..16`), `1M+` exact sharded BF16 context, and exact prefix caching modules silicon-verified on GB10 (`0` warnings, `0 B` register spills across every kernel):

- **Distributed Exact Sharded Context & Certified DSA (`ctx_v6/`, `libkimi_ctx_v6.a`):**
  - 6-way token-page sharding cuts `1M` exact BF16 KV from `33.00 GiB/rank` to **`5.53 GiB/rank`**.
  - Certified lossless DSA page pruning achieves `90.5%` page skip at `1M` (`523 µs` at `M=1`, `847 µs` at `M=8`) with **`0/2048` diffs** against exhaustive FP32 top-2048.
  - 6-way split-KV FP32 log-sum-exp MLA merge (`4.6 µs` at `M=1`), strided multi-layer slab support, malformed sparse metadata clamping, and explicit `NaN` propagation on corrupted shards.
- **Continuous Batching & Exact Prefix-Tree Cache (`sched_v7/`, `libkimi_sched_v7.a`):**
  - Heterogeneous `C=1..16` batching (`0` bit-diffs across KDA/conv/MLA/Philox vs isolated runs), `4.2 µs` 0-byte KDA pointer-swap commit, and stream-deferred GPU-epoch page retirement.
  - Exact 256-token Radix Prefix-Tree Cache (`3.29×` KV page reduction across 4 concurrent agents, `0` bit-diffs vs re-running identical chunked prefill, bounded KDA checkpoint retention verified over a 32,768-token single request with 16 KDA slots).
  - Explicit `SCHED_ERR_ADMISSION` admission guard.
- **Batched Serving ABI & Standalone Frontend (`include/kimi_fast_batch.h`, `front/`):**
  - Strict C17 / C++17 64-byte aligned ABI (`KimiFastCaps`, `KimiBatchSeqResult`) with fail-closed `abi_version == 1` capability negotiation.
  - Non-blocking `C=1..16` scheduler in `kimi-serve`, unified token-by-token `StopFilter`, strict SSE stall aborts, `f32`-narrowed sampling validation (`top_k=1` → greedy), `vllm:spec_decode_*` + `vllm:prefix_cache_*` + `tessera:*` Prometheus `/metrics`, and per-request `usage.step_stats` (`14/14` initial tests at `v0.8.0`, expanded to `28/28` in `v1.0.0`).
- **Speculative Verification Subsystems (`spec_boost_v7/`, inlined FP64 Gumbel-Max):**
  - Added Suffix-Automaton (SAM) prompt n-gram draft augmentation and sharded FP64 `Philox4x32` Gumbel-Max verification (output-identical to no-draft decode).

---

## v0.7.0 (2026-12-07)

- **`pack_v6/` Fast Cold Boot:** Pre-packed per-rank `rank{r}.kimi` shards cut live 6× DGX Spark cold boot to **`15.68 s`** (`4.25×` faster than Tessera Wave 7a's `66.7 s`).
- **`prefill_v7/` Batched Prefill:** Reduced overall median TTFT by `2.55×` (`2,166 ms` → `848 ms`) and long-context TTFT by **`5.00×`** (`51,377 ms` → `10,283 ms`).
- **Live 6× Spark Verification (`results/kimi_fast_v7_quick.json`):** `30/30` prompts (`0` failed), **`30/30` PASS** on `speedbench-guard-v1` (`0` truncated), `ALL` `18.65` median / `19.30` geomean `tok/s`, `agentic` **`24.65 tok/s`** (`3.60 tok/step`).

---

## v0.4.0 (2026-12-06)

- Integrated standalone `libkimi_fast.so` + `dspark_tree` (`B=6`) + `front/kimi-serve` on all 6 DGX Sparks with zero Tessera dependencies.
- **Live 6× Spark Verification (`results/kimi_fast_v4_b6_quick.json`):** `30/30` prompts (`0` failed), **`20.99 tok/s` median / `22.28 tok/s` geomean** (`+13.6%` median / `+19.7%` geomean over Tessera Wave 7a): `prose` `20.74`, `code` `25.01`, `agentic` `24.24`, `structured` `27.14`, `multilingual` `19.37`, `longctx` `19.71`.

---

## v0.1.0-alpha (2026-12-06)

Initial bring-up of all three foundational standalone modules (`src/`, `dspark_tree/`, `front/`):
- **Core Engine (`src/`, `libkimi_fast.so`):** `sm_121a` CUDA kernels with `0 B` spills, direct `exlr8-v4` `HOST_NUMA` VMM loader, dual-rail ConnectX-7 `ibverbs` mesh, first 6× Spark 93-layer load (`82.3 s`, `8.04–8.85 GiB/Spark` free).
- **Speculative Drafter (`dspark_tree/`, `libdspark_tree.a`):** 14 `sm_121a` kernels (`0 B` spills), **`3.484 ms`** TP6 1-pass on live GB10 (`lm_head` `240.4 GB/s`, Top-256 `56 µs`, GPU `SpecTree` `142 µs`).
- **Standalone Frontend (`front/`, `kimi-serve`):** Zero-Tessera ARM64 Rust OpenAI HTTP/SSE server (`5.5 MB` binary, XTML renderer/parser, loopback-safe default, Prometheus `/metrics`).
