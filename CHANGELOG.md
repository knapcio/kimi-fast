# Changelog

All notable milestones for `kimi-fast` are recorded here. Component measurements and full 6-node serving results are kept strictly separate; see [docs/benchmarks.md](docs/benchmarks.md).

| Release | Date | Cold Boot (6× Spark) | 6× Spark `speedbench` (`ALL` med / geo) | Highlights |
|---|---|---:|---:|---|
| [v1.8.0](#v180-2026-12-14) | 2026-12-14 | — | **`38.50 / 38.99`** (opt-in `--turbo` **`46.63 / 47.20`**) | Long-context one-stream verify on faster projection kernels, a new verify budget for four or more requests, a fuller router replica budget and an honoured explicit KV pool in default mode; faster one-stream and long-context steps, merged follow-up prefill and more prefill replicas in `--turbo`; optional Weightless GLP in both modes |
| [v1.7.0](#v170-2026-12-13) | 2026-12-13 | — | **`38.23 / 38.95`** (opt-in `--turbo` **`46.34 / 46.80`**) | Faster single-stream decode and prefill, RAM prefix-cache fix, memory-aware router and vision placement |
| [v1.6.1](#v161-2026-12-12) | 2026-12-12 | — (not reported) | default unchanged (same device code as `v1.6.0`) | Patch release for `--turbo` tool calls: rows pinned by the special-token guard no longer use up the expert budget of the other draft rows, so no control token lands inside a tool-call header with thinking disabled (reproducers `0/5` → `5/5`, `8`-call set `7/8` → `8/8` over HTTP and SSE, hard `64`-call probe `56/64` → `64/64`); new tool-call gate in the `--turbo` release checks; default mode unchanged; new `--turbo` startup agreement and NVMe prefix-cache key |
| [v1.6.0](#v160-2026-12-11) | 2026-12-11 | — (not reported) | **`35.16` / `35.98`** *(opt-in `--turbo`: **`45.70` / `45.52`**)* | Image input (base64 PNG / JPEG with a one-time `vision.kimi` pack), three prefix-cache serving features on by default, adaptive wide-copy bets (lossless: RealMark lane 1 `948.2 → 979.1` points, `-3.9%` wall time), new prefill DSA thresholds (cold prefill `+2.0%` to `+4.2%` at `14K–58K` tokens), two-tier local MLA mirror to `32,768` tokens (one-stream step at `32K` `85.2 → 81.8 ms`, `270` instead of `432 MiB` per rank), adaptive draft-row expert pruning with a special-token guard in `--turbo` (`quick` `+4.9%`, RealMark lane 1 `972.9 → 991.5` points at `42.1 tok/s` in `461.3 s`); default `quick` `+0.1%`, `speedbench load` `C=16` `72.6 → 74.1 tok/s`; `30/30` guard in both modes; new startup agreement and NVMe prefix-cache keys |
| [v1.5.2](#v152-2026-12-11) | 2026-12-11 | — (not re-measured) | **`35.14` / `35.82`** *(opt-in `--turbo`: **`43.58` / `44.29`**)* | Intermediate release: wide verify steps on the decode kernels by default, local MLA mirror from `2,304` tokens, L2 prefetch while collectives wait, leaner prefill and fused decode norms; one-stream step `2.2–3.9 ms` shorter at `2.3K–6.5K` context, `speedbench load` `C=2..16` `+4.9%` to `+11.3%` tok/s with `26–66%` shorter median TTFT (`C=16`: `11.1 → 3.77 s`), cold `32K` prefill `917.2 tok/s` (`+1%`), RealMark lane 1 `940.8 → 948.2` (`--turbo` `972.9`); `quick` `-0.2%` (`27/30` outputs identical to `v1.5.1`); `30/30` guard in both modes; new default NVMe prefix-cache key |
| [v1.5.1](#v151-2026-12-10) | 2026-12-10 | `21–25 s` cluster to healthy (`about 23 s` `--turbo`) | **`35.21` / `35.63`** *(opt-in `--turbo`: **`44.03` / `44.43`**)* | First announced release after `v1.4.0` (includes `v1.5.0`). Faster lossless kernels as the default build (MLA key tiles and padded pitch, DSA key registers and score tree, union bitmap, KDA linear chain, exact decode / prefill KDA kernels, fused residual epilogues, drafter K/V in one call, tiled drafter attention, fused epilogues), local MLA mirror and slimmer collectives on the long-context path, short-prompt estimator prior up to `16,384` tokens, recommended k1p5-tuned public drafter, `--turbo` tensor-core MLA / DSA and FP16 prefill KDA; `quick` `+7.0%` over `v1.4.0` (`--turbo` `+7.3%`), steady `C=1..16` `40.9 / 55.6 / 68.8 / 89.1 / 97.2 tok/s`, RealMark lane 1 score `940.8` at `33.9 tok/s`; `30/30` guard in both modes; default-mode outputs identical to `v1.5.0` with the same drafter; startup agreement `KIMIV819` |
| [v1.5.0](#v150-2026-12-10) | 2026-12-10 | `18–19 s` cluster to healthy (`15 s` `--turbo`) | **`33.25` / `33.50`** *(opt-in `--turbo`: **`41.06` / `40.83`**)* | Per-sequence drafter state (same-boot `T=0` A/A `30/30`), prefill that yields between chunks with shortest-remaining-first slices, one prefill pass per follow-up turn (first token after a cache hit `2.10 → 1.30 s` at `78K` cached + `522` fresh), remote-KV row cache (`5.9–7.6%` shorter long-context steps), wide-copy gate, replicated head pages kept for short requests, agreed recoverable failures, exact startup agreement (`KIMIV818`); steady `C=1..16` `36.7 / 53.5 / 67.2 / 87.3 / 95.3 tok/s`, load `C=16` `65.88 tok/s`, long-context decode `24.0 / 24.5 / 23.7 tok/s` at `32K / 64K / 128K`; `--turbo` `41.06 tok/s` `quick`, load `C=16` `71.43 tok/s`; `30/30` guard in both modes, `0/6` rank errors |
| [v1.4.0](#v140-2026-12-09) | 2026-12-09 | `18–19 s` cluster to healthy (`16 s` `--turbo`) | **`32.90` / `32.85`** *(opt-in `--turbo`: **`41.02` / `40.11`**)* | Lossless `sm_121a` PDL on `M <= 16` graphed decode, HBM `comm_v5` control/credits + wider decode collectives (`c_ms` `16` CTAs / `50` rows, `c_attn` `12` CTAs, `c_aux` `25` rows), GB10 display carve-out arenas (`~11.2 GiB` cluster RAM reclaimed, `7.80–8.28 GiB`/node free), per-node priority captured graphs, DSpark Top-2 margin damped Newton-IRLS acceptance estimator, optional `CompactExpertScales` packs (`-1.63 GiB`/rank); `80.89 ms`/step (`-8.61 ms`, `+11.6%` lossless `quick`, faster than `v1.2.0 --turbo`), steady `C=1..16` `37.0 / 52.0 / 63.9 / 88.1 / 96.0 tok/s`, load `C=16` `67.48 tok/s` (`+8.9%`); `--turbo` wide W4A8/W6A8 verify + BF16-wire `c_ms` + EDV-aware horizon + `cudaMalloc` arenas (`41.02 tok/s` `quick`, `67.13 ms`/step, `97.7 tok/s` steady `C=16`, `72.30 tok/s` load `C=16`, `+27.2%`); `30/30` guard in both modes, `0/6` rank errors, `0` RoCE retrans |
| [v1.3.0](#v130-2026-12-09) | 2026-12-09 | `20.8 s` cluster to healthy (`19.4 s` `--turbo`) | **`29.47` / `29.88`** *(opt-in `--turbo`: **`35.23` / `35.23`**)* | Lossless Z2B-MXFP8 dense decode weights (`490` tensors, `0`-ULP), on-chip prefill rebuild of compressed weights, draft-only `W6A8` DSpark layers (`-0.45 ms`/step), DSpark `w_fc` head compaction (`+550 MiB`/rank), adaptive `C=1` verify horizon, certified 64-token sub-page DSA pruning; `89.50 ms`/step (`-6.19 ms`), median TTFT `494.5 ms` (`-15.7 ms`), `128K` prefill within `0.3%` of `v1.2.0`, `speedbench load` ahead of `v1.2.0` at all `5` levels, steady-state `C=1..16` `-0.5%` to `+6.9%`, MemAvailable `6.66–7.55 GiB`/node; `--turbo` HYBRID `W4A8` / `W6A8` + Foveated-EDV MoE (`71.6 ms`/step at `C=1`); `30/30` guard in both modes, `0/6` rank errors |
| [v1.2.0](#v120-2026-12-08) | 2026-12-08 | **`11.0–14.7 s` VMM / `19.3 s` cluster** | **`28.12` / `28.53`** *(opt-in `--turbo`: **`32.74` / `32.84`**)* | **`+16.9%`–`+22.8%` prefill (`879.4 tok/s` @ `8K`, `861.0` @ `64K`, `812.0 tok/s` / `176.68 s` @ `128K` — `3.56×` vs `v1.0.0`)**, **`speedbench load` (`60 s`/`256` tok, `62/62` OK) `C=8` `59.37`, `C=16` `59.94 tok/s` `block_tok_s`**, **steady-state `C=2: 45.0 (+30.5%)`, `C=4: 57.2 (+19.9%)`, `C=8: 81.9 (+32.0%)`, `C=16: 85.4 tok/s` (`results/kimi_fast_v120_steady_state.json`)**, **opt-in `--turbo` Blackwell TC `W4A8` (`32.74 tok/s`, `81.7 ms`/step, `30/30` guard, `+3.3 GiB` RAM, default OFF)**, **`C=1` wide copy `81.3 tok/s`**, **decode MoE WHT factoring (`92/92`)**, **coupled Gumbel-Max `T>0` drafting**, **Skeleton SAM**, **`/health_generate` & incremental SSE `tool_calls.arguments`**, **64-bit `2M/2.5M` KV tail-page verified**, `30/30` guard, `0/6` rank errors, `0` warnings / `0 B` spills |
| [v1.1.0](#v110-2026-12-08) | 2026-12-08 | **`11.1–14.0 s` VMM / `17.4 s` cluster** | **`28.28` / `28.81`** (`+1.04%` / `+1.34%` vs `v1.0.0`; `longctx` **`+12.2%`**) | **2.91× faster `128K` prefill** (`662.0 tok/s`, `216.70 s`, `1.02 s` cached), **`64K` prefill `+64.5%`** (`701.0 tok/s`, `1.41 s` cached), **`256K` (`563 tok/s`) & `512K` (`467 tok/s`) exact BF16 NIAH `4/4` PASS**, **`+22.0%`–`+29.1%` multi-stream load** (`C=2: 30.09`, `C=4: 37.72`, `C=8: 47.74`, steady `BatchDSpark` `C=8: 62.0 tok/s`), **`2.30×` faster concurrent `16K` TTFT**, `0` warnings / `0 B` spills across `349/349` kernels |
| [v1.0.0](#v100-2026-12-07) | 2026-12-07 | **`~13 s` VMM / `~17 s` cluster** | **`27.99` / `28.43`** (`+51.5%` vs Wave 7a, `+33.6%` vs `v0.8.2`) | **Fast-30 decode** (`97.56 ms/step`, `31.3` prose / `42.4` code pure `C=1`), **1-shot bulk sharded prefill** (`712/706/660/589/426 tok/s` @ `4K..64K`, `21.9 tok/s` decode @ `143K`), **`sched_v7` TP6 lockstep reclaim**, **`O_DIRECT` VMM boot**, default **`1M` ctx / `2M` exact sharded BF16 KV** (`2.5M` opt-in), CUDA 13.0.88 `ULEA.HI` workaround, full security/validation/build hardening (`28/28` frontend tests, `30/30` guard) |
| [v0.8.2](#v082-2026-12-07) | 2026-12-07 | **`16.1–17.9 s`** | **`20.95` / `20.96`** (`+12.66%` vs Wave 7a, `p=0.000166`) | Full Wave 2 live on 6× Spark: **`30/30` guard**, **`2/2` identical sentinels (`-0.17%` drift)**, `v0.8.1` `C=1..16` (`52/52` OK, `33.56` block / `49.3` steady-state), `32K` cached TTFT `1.13 s` (`98.6×` faster), live `2M` 6-way sharded exact BF16 KV |
| [v0.7.0](#v070-2026-12-07) | 2026-12-07 | **`15.68 s`** | `18.65` / `19.30` (`agentic` **`24.65`**) | `pack_v6` **`15.68 s`** 6× Spark cold boot (`4.25×` faster than Wave 7a), `prefill_v7` (`5.0×` faster longctx TTFT), **`30/30`** `speedbench-guard-v1` PASS |
| [v0.4.0](#v040-2026-12-06) | 2026-12-06 | `~82 s` | **`20.99` / `22.28`** (`code` **`25.01`**, `structured` **`27.14`**) | Standalone `libkimi_fast.so` + `dspark_tree` (`B=6`) + `kimi-serve` surpassing Tessera Wave 7a (`+13.6%` median / `+19.7%` geomean) |
| [v0.1.0-alpha](#v010-alpha-2026-12-06) | 2026-12-06 | `82.3 s` | *bring-up* | Initial standalone modules: `src/` (`sm_121a` + `ibverbs`), `dspark_tree/` (`3.484 ms` GB10), `front/` (`kimi-serve` Rust ARM64) |

### Reference Comparison (`knapcio/speedbench` `run --mode quick --metrics`, 6× DGX Spark)

*(Cross-session `quick` screens; `v0.8.2` vs Tessera Wave 7a also includes a paired `speedbench compare` analysis in [docs/notes/benchmarks-history.md](docs/notes/benchmarks-history.md).)*

| Engine / Build | Cold Boot | `ALL` med / geo (`tok/s`) | `prose` | `code` | `agentic` | `structured` | `ALL` / `longctx` TTFT | Guard (`30`) | Raw JSON |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Tessera `Wave 7a` (`512`, `sl=3`, ref) | `66.7 s` | `18.48` / `18.61` | `16.92` | `19.50` | `21.13` | `21.58` | `679 ms` / `7,330 ms` | — | [`baseline_tessera_wave7a_quick.json`](results/baseline_tessera_wave7a_quick.json) |
| `kimi-fast` `v0.4.0` (`B=6` DSpark) | `~82 s` | `20.99` / `22.28` | `20.74` | `25.01` | `24.24` | `27.14` | `2,166 ms` / `51,377 ms` | — | [`kimi_fast_v4_b6_quick.json`](results/kimi_fast_v4_b6_quick.json) |
| `kimi-fast` `v0.7.0` (`pack_v6` + `prefill_v7`) | `15.68 s` | `18.65` / `19.30` | `16.44` | `18.65` | `24.65` | `22.54` | `848 ms` / `10,283 ms` | `30/30` | [`kimi_fast_v7_quick.json`](results/kimi_fast_v7_quick.json) |
| `kimi-fast` `v0.8.2` | `16.1–17.9 s` | `20.95` / `20.96` | `18.60` | `22.56` | `23.87` | `25.21` | `827 ms` / `1,214.1 ms` | `30/30` (`2/2` sent.) | [`kimi_fast_v82_quick.json`](results/kimi_fast_v82_quick.json) |
| `kimi-fast` `v1.0.0` | `~13 s` VMM / `~17 s` | `27.99` / `28.43` | `27.65` | `30.09` | `30.15` | `34.87` | `502 ms` / `755 ms` | `30/30` (`2/2` sent.) | [`kimi_fast_v100_quick.json`](results/kimi_fast_v100_quick.json) |
| `kimi-fast` `v1.1.0` | `11.1–14.0 s` / `17.4 s` | `28.28` / `28.81` | `27.63` | `29.98` | `29.93` | `34.84` | `501 ms` / `695 ms` | `30/30` (`2/2` sent.) | [`kimi_fast_v110_quick.json`](results/kimi_fast_v110_quick.json) |
| **`kimi-fast` `v1.2.0`** | **`11.0–14.7 s` / `19.3 s`** | **`28.12` / `28.53`** | **`27.85`** | `28.79` | **`33.17`** | `32.55` | `510 ms` / **`678 ms`** | **`30/30`** (`2/2` sent.) | [`kimi_fast_v120_quick.json`](results/kimi_fast_v120_quick.json) |
| **`kimi-fast` `v1.2.0 --turbo`** *(opt-in, lossy W4A8)* | **`20.6 s`** (`+0.93 s` W4) | **`32.74` / `32.84`** | **`31.33`** | **`34.69`** | **`34.89`** | **`34.48`** | `538 ms` / **`666 ms`** | **`30/30`** (`2/2` sent.) | [`kimi_fast_v120_turbo_quick.json`](results/kimi_fast_v120_turbo_quick.json) |
| `kimi-fast` `v1.3.0` | `20.8 s` (to healthy) | `29.47` / `29.88` | `28.99` | `30.98` | `34.86` | `34.02` | `494.5 ms` / `648.4 ms` | `30/30` (`2/2` sent.) | [`kimi_fast_v130_quick.json`](results/kimi_fast_v130_quick.json) |
| `kimi-fast` `v1.3.0 --turbo` *(opt-in, lossy W4A8 / W6A8 + EDV)* | `19.4 s` (to healthy) | `35.23` / `35.23` | `34.55` | `37.29` | `40.71` | `42.25` | `547.1 ms` / `724.2 ms` | `30/30` (`2/2` sent.) | [`kimi_fast_v130_turbo_quick.json`](results/kimi_fast_v130_turbo_quick.json) |
| **`kimi-fast` `v1.4.0`** | **`18–19 s`** | **`32.90` / `32.85`** | **`32.69`** | **`33.03`** | **`39.00`** | **`37.10`** | **`479.2 ms` / `632.7 ms`** | **`30/30`** (`2/2` sent.) | [`kimi_fast_v140_quick.json`](results/kimi_fast_v140_quick.json) |
| **`kimi-fast` `v1.4.0 --turbo`** *(opt-in, lossy)* | **`16 s`** | **`41.02` / `40.11`** | **`39.62`** | **`41.62`** | **`46.02`** | **`43.48`** | **`474.6 ms` / `625.5 ms`** | **`30/30`** (`1/2` sent.) | [`kimi_fast_v140_turbo_quick.json`](results/kimi_fast_v140_turbo_quick.json) |
| **`kimi-fast` `v1.5.0`** | **`18–19 s`** | **`33.25` / `33.50`** | `31.31` | **`33.62`** | `36.44` | **`39.94`** | `480.3 ms` / `633.3 ms` | **`30/30`** (`2/2` sent.) | [`kimi_fast_v150_quick.json`](results/kimi_fast_v150_quick.json) |
| **`kimi-fast` `v1.5.0 --turbo`** *(opt-in, lossy)* | **`15 s`** | **`41.06` / `40.83`** | `38.13` | **`42.45`** | `45.11` | **`47.62`** | `480.0 ms` / **`624.3 ms`** | **`30/30`** (`2/2` sent.) | [`kimi_fast_v150_turbo_quick.json`](results/kimi_fast_v150_turbo_quick.json) |
| **`kimi-fast` `v1.5.1`** | **`21–25 s`** | **`35.21` / `35.63`** | `33.53` | **`36.08`** | `39.90` | **`43.83`** | `479.5 ms` / `632.7 ms` | **`30/30`** (`2/2` sent.) | [`kimi_fast_v151_quick.json`](results/kimi_fast_v151_quick.json) |
| **`kimi-fast` `v1.5.1 --turbo`** *(opt-in, lossy)* | **`about 23 s`** | **`44.03` / `44.43`** | **`41.21`** | **`47.51`** | **`49.12`** | **`48.09`** | `487.7 ms` / `634.6 ms` | **`30/30`** (`2/2` sent.) | [`kimi_fast_v151_turbo_quick.json`](results/kimi_fast_v151_turbo_quick.json) |
| **`kimi-fast` `v1.5.2`** ¹ | — | **`35.01` / `35.76`** | `33.27` | **`36.36`** | `38.00` | **`44.17`** | `483.2 ms` / **`629.4 ms`** | **`30/30`** (`2/2` sent.) | [`kimi_fast_v152_quick.json`](results/kimi_fast_v152_quick.json) |
| **`kimi-fast` `v1.5.2 --turbo`** *(opt-in, lossy)* | — | **`43.58` / `44.29`** | `40.45` | `47.00` | `48.51` | `47.58` | `501.6 ms` / `637.1 ms` | **`30/30`** (`2/2` sent.) | [`kimi_fast_v152_turbo_quick.json`](results/kimi_fast_v152_turbo_quick.json) |
| **`kimi-fast` `v1.6.0`** | — | **`35.16` / `35.98`** | **`33.89`** | **`36.41`** | `38.45` | `44.02` | **`486.5 ms`** / `635.8 ms` | **`30/30`** (`2/2` sent.) | [`kimi_fast_v160_quick.json`](results/kimi_fast_v160_quick.json) |
| **`kimi-fast` `v1.6.0 --turbo`** *(opt-in, lossy)* | — | **`45.70` / `45.52`** | **`43.39`** | `46.82` | `46.30` | **`52.19`** | `498.7 ms` / **`633.4 ms`** | **`30/30`** (`2/2` sent.) | [`kimi_fast_v160_turbo_quick.json`](results/kimi_fast_v160_turbo_quick.json) |
| `kimi-fast v1.7.0` | — | `38.23 / 38.95` | `38.52` | `39.25` | `39.81` | `47.61` | `467.4 ms` / `613.9 ms` | `30/30` (`2/2` sent.) | — |
| `kimi-fast v1.7.0 --turbo` | — | `46.34 / 46.80` | `44.11` | `49.01` | `50.69` | `54.81` | `498.6 ms` / `644.9 ms` | `30/30` (`2/2` sent.) | — |
| `kimi-fast v1.8.0` | — | `38.50 / 38.99` | `38.37` | `39.27` | `39.74` | `47.38` | `465.4 ms` / `613.3 ms` | `30/30` (`2/2` sent.) | — |
| `kimi-fast v1.8.0 --turbo` | — | `46.63 / 47.20` | `44.38` | `49.71` | `51.64` | `55.32` | `475.6 ms` / `625.9 ms` | `30/30` (`2/2` sent.) | — |

¹ The archived `v1.5.2` default-mode file is a second boot of the same binaries. Its outputs equal those of the release
boot, which measured `35.14` / `35.82 tok/s` and `490.4 ms` first token; that run's JSON was not kept.

---

## Unreleased

Cleanup before `v1.8.1`. The release library has the same device code as `v1.8.0`.

- `make KIMI_PROFILE=170` and `KIMI_180_TRIAL` are gone. A plain `make` builds the release configuration.
- 23 of the 24 build flags of the `v1.7.0` profile are no longer switches. Their code is always built.
  `KIMI_AST_KDA_REUSE` stays a switch. `KIMI_PREFILL_DOWN_TRANSPOSED` and `KIMI_ALL_OFF_FLAGS` are gone.
- Working notes and the benchmark tables of earlier releases moved to `docs/notes/`.
- The old experiment switches that never shipped are removed, with their tests. Their startup and
  decision-policy bits stay reserved ([docs/v151-switches.md](docs/v151-switches.md)).
- The component directories lost their version suffix: `comm/`, `ctx/`, `prefill/`, `sched/`, `nvme_cache/`,
  `spec_boost/`, `kernels/`, `pack/`, `vision/`. File and symbol names are unchanged.

---

## v1.8.0 (2026-12-14)

On six DGX Sparks the 30-prompt quick test reached a median of **38.50 tok/s** by default
and **46.63 tok/s** with opt-in `--turbo`. A plain `make` now builds the v1.8.0 profile.
`make KIMI_PROFILE=170` still builds the v1.7.0 profile.

Default mode:

- **Long-context verify.** One-stream verify steps of 1 to 8 rows at long context now use the
  sharded projection kernels that v1.7.0 used only for short 4, 6 and 8-row steps.
  The full model still checks every draft token.
- **Four or more requests.** With at least four greedy requests decoding at once, each step has a fixed
  budget of verify rows, and the scheduler fills it with the most likely draft rows first.
  Two or three requests keep the v1.7.0 behaviour. Against v1.7.0, the total rate went from
  64.11 to 69.08 tok/s at C=4 and from 97.45 to 104.02 tok/s at C=16, with the same outputs.
- **Router replicas.** When the ranks vote on how many router layers to replicate, each rank now counts
  only the KDA and batch memory it still has to allocate. More layers can fit on the same memory.
  The startup log reports the count. The release starts replicated all 92 layers in both modes
  (v1.7.0 on the same cluster: 21 of 92 by default, none with `--turbo`).
- **KV pool.** `scripts/cluster_6x.sh` now starts default mode with a 1,835,008-token pool
  (`--turbo` keeps 2,097,152). With the full pool only 33 of 92 router layers fit and cold prefill
  stays near 986 tok/s. The request limit is still 1M tokens. An explicitly smaller pool, from
  `--kv-cache-tokens` or `KIMI_FAST_KV_POOL_TOKENS`, is now honoured. See
  [running.md](docs/running.md#what-the-size-flags-mean).

`--turbo`:

- **One-stream steps.** The expert Down projection and the router use new kernels for short one-stream steps.
- **Long context.** In one-stream long-context steps the attention projections overlap with DSA scoring
  and the remote KV gather.
- **Follow-up prompts.** A short follow-up after a cached prefix of at least 2,048 tokens is prefilled in
  one merged pass when the checks allow it. Otherwise the engine uses the v1.7.0 path.
- **Prefill replicas.** Prefill can replicate the router prefix and the shared expert weights. It can also use
  the GB10 reserve and a budgeted part of host memory for full replicas. With less memory, it keeps a shorter
  shared prefix. The FP8 expert prefill converts the compressed weights directly.
- **KDA prefill.** The FP16 KDA prefill reuses its scratch memory chunk by chunk.

Both modes:

- **Weightless GLP (opt-in).** `kimi-serve` and `scripts/cluster_6x.sh` accept `--glp`, `--glp-base` and
  `--glp-alpha` to apply a [Weightless](https://github.com/msuiche/weightless) GLP direction file at inference time.
  It is off by default and no direction file ships with the release. See [docs/glp.md](docs/glp.md).

Checks: both modes passed 30/30 quality questions and 8/8 tool calls over both HTTP and streaming.
Both completed 16/16 tasks on RealMark lane 1, with 15/16 exact. The runner returned `valid=false`.
These counts are diagnostic only.
All six ranks must run the same library and front. Do not mix v1.7.0 and v1.8.0 ranks.
See [benchmark methods and limits](docs/benchmarks.md#v180-measurements) and
[release build settings](docs/running.md#release-build-settings).

---

## v1.7.0 (2026-12-13)

On six DGX Sparks the 30-prompt quick test reached a median of **38.23 tok/s** by default
and **46.34 tok/s** with opt-in `--turbo`. Short prose went from 33.78
to 38.52 tok/s against the development baseline `c822316`. With up to 4,096 tokens per
prose request the median went from 34.92 to 38.05 tok/s.

- **Decode.** The short-context drafter adjusts the proposal order and sizes the verification tree
  using measured costs. The full model still verifies proposed tokens in default mode. Smaller
  verification steps use specialized kernels and overlap weight reads with communication.
- **Prefill.** Projection, KDA and expert kernels reuse intermediate work. Long prompts with a
  supported tokenizer can be split at verified boundaries for parallel tokenization. Each rank
  accounts for the resident draft head. The default engine replicates the common number of router
  layers that fits in memory. In the paired long-context test, cold prefill went from
  948.2 to 1022.8 tok/s at about 36,024 tokens.
- **RAM prefix cache.** The scheduler keeps recurrent checkpoints bound to the corresponding KV pages.
  The scheduler now counts detached private pages until their work is complete.
  Under eviction pressure, cached replays matching the cold answer went from 0/12 to 12/12.
- **Image input.** Ranks with a matching image encoder choose the eligible rank with the most free memory.
- **Checks.** Both modes passed 30/30 quality questions and 8/8 tool calls over both HTTP and streaming.
  Both completed 16/16 tasks on RealMark lane 1, with 15/16 exact in default mode and
  15/16 exact in Turbo. The runner returned `valid=false`. These counts are diagnostic only.

See [benchmark methods and limits](docs/notes/benchmarks-history.md#v170-measurements) and
[release build settings](docs/running.md#release-build-settings). The two binaries must match across ranks.

---

## v1.6.1 (2026-12-12)

`v1.6.1` is a patch release that fixes a `--turbo` regression of `v1.6.0`: with thinking disabled, `--turbo` could
commit a control token inside a tool-call header. The default (lossless) mode was never affected and is unchanged:
its device code is identical to `v1.6.0`. `v1.5.2 --turbo` was not affected either.

All `v1.6.1` numbers were measured on `2026-12-12` on the same 6× DGX Spark cluster at `T=0`, with an independent
tool-call probe (`probe.py`).

### What happened in `v1.6.0 --turbo`

- **Symptom.** With thinking disabled, a control token (`<|close|>think<|sep|>`) was committed inside a tool-call
  header: `call tool="catalog_find` followed by the marker instead of the closing quote. The client received one tool
  call with an empty name and arguments next to the correct one.
- **Cause, measured on the GPU.** In the failing verify step, rows `0`, `1` and `2` were pinned by the special-token
  guard (`KIMI_TURBO_EDV_SPECIAL_GUARD`). Their experts counted against the cap of `36` distinct experts per MoE layer
  that the other draft rows share (Foveated-EDV). With the mandatory picks they used `37.55` distinct experts on
  average, above the cap; in `52` of `92` MoE layers no slot was left for the other rows. The row that had to produce
  the closing quote kept `5.27` of its `16` experts on average (`40.3%` of its gate mass; in `6` layers only one
  expert). Its logit margin of the quote over the marker was `-1.19`, so the marker won.
- **With the fix** the same row keeps `13.5` experts (`89%` of its gate mass), and the margin is `+14.4` (letter-O
  variant of the request) and `+12.3` (digit-0 variant).
- The issue was found with an independent tool-call probe.

### Changes

**`--turbo`**

- **Pinned rows outside the expert budget** (`work/a151-n20-turbo-guard-budget`). Rows that the special-token guard
  pins to their full top-16 (and, in such a step, the root row) no longer count against the cap of `36` distinct
  experts of the other draft rows, and they cast no reuse votes in adaptive expert pruning. The other draft rows get
  the full budget again. Without pinned rows the filter works as in `v1.6.0`.
- **`KIMI_TURBO_CONTROL_VETO`** (new build switch, default `0`): experimental, off, known defects (branch-binding of a
  pending veto, veto on fully routed rows, rank-local readback failure): do not enable. It would defer a control token
  won by a draft row to a root-only step. With the budget fix in place it changed no decision in measurement and
  nearly doubled the time of tool-call requests. With `0` none of its code is compiled
  ([docs/v151-switches.md](docs/v151-switches.md)).

**Release checks**

- **Tool-call gate for `--turbo`.** `probe.py --gate` runs the two reproducer requests `5` times each, then the
  `8`-call tool-call set over HTTP and SSE. It is now part of the `--turbo` release checks
  ([docs/quality.md](docs/quality.md#5---turbo-quality)).

**Tests**

- The front test `chat_usage_xtml_boundaries` (`front/tests/mock_ffi.rs`) failed now and then on slow machines: a
  sequence release could truncate the mock engine's statistics file while the test read it. The mock now writes the
  file atomically, and the concurrency and cancellation tests wait for explicit signals from the mock instead of
  relying on timing. Test code only.

### Measured

| | `v1.6.0 --turbo` | **`v1.6.1 --turbo`** |
|---|---:|---:|
| The two reproducer requests (`5` repeats each, cold cache) | `0/5` / `0/5` | **`5/5` / `5/5`** |
| Tool-call set (`8` calls, HTTP and SSE) | `7/8` | **`8/8`** (exact copies `4/4`) |
| Hard probe set (`64` requests), exact tool calls | `56/64` (five calls with an empty name) | **`64/64`** |

- The `64`-request set was built to be hard. It is not an estimate of how often the problem occurs in normal use.
- On the `8`-call set, the default mode (`v1.6.0`) and `v1.5.2 --turbo` returned `8/8`.
- **Turbo speed and quality, one paired run per version in the same window** (six nodes, same front, same drafter pack):
  `speedbench quick` with the quality guard `30/30` on both, all-task median `44.54` tok/s (`v1.6.0`) and `45.30` tok/s
  (`v1.6.1`), prose median `43.16` and `43.22`. RealMark lane 1: `990.5` points / `42.02` tok/s / `461.9` s (`v1.6.0`) and
  `986.9` / `41.76` / `463.9` s (`v1.6.1`); on both `16/16` tasks completed, `15/16` exact to the character (the same task
  differs by two characters on both), `48/48` scored tool calls valid. These differences are within single-run noise: the
  fix neither costs nor gains speed. `10` of the `30` quick outputs differ from `v1.6.0 --turbo`, as expected when deeper
  rows keep more experts.
- **Default mode.** A SASS comparison of the two libraries finds `543` of `548` kernels identical to `v1.6.0`. The
  `5` that differ are the `--turbo` expert filters (Foveated-EDV and adaptive pruning, one-stream and batched), which
  run only with `--turbo`, so the default mode runs the same device code. Its numbers are those of `v1.6.0`.

### Compatibility and upgrade notes

- **Startup agreement, `--turbo`.** The digest layout stays `KIMIV819`. Under `--turbo` the decision-policy word gains
  bit `31` (turbo control policy) and the exchanged control-token record starts with a policy word in front of the ID
  bitmap, so a `v1.6.0 --turbo` rank does not start with a `v1.6.1 --turbo` rank.
- **Startup agreement, default mode.** Unchanged: the default build's digest crc is still `0x2b7bd2e6`. Upgrade all
  6 ranks together anyway.
- **NVMe prompt cache.** `--turbo` entries now include the control policy, so `--turbo` starts with a cold disk cache
  after the upgrade (fingerprint model in `bench/test_startup_digest_host`: `0x20ea3806` → `0xba8fb174`). The
  default-mode fingerprint is unchanged (`0x80295202`): default entries written by `v1.6.0` stay valid.
- **Unchanged:** `pack_v6` rank files, `vision.kimi`, the drafter, the API, `kimi-serve` and the library ABI
  (`kimi_fast_init_edv_special`).

---

## v1.6.0 (2026-12-11)

> **Known issue in `--turbo`:** malformed tool calls with thinking disabled, fixed in [`v1.6.1`](#v161-2026-12-12).

`v1.6.0` adds image input, turns on three prefix-cache serving features by default, sizes wide-copy verify steps
per sequence, reads long prompts faster, extends the local MLA mirror to `32,768` tokens with less memory reserved at
boot, and makes `--turbo` prune draft-row experts adaptively. In the lossless default mode, RealMark lane 1 rises from
`948.2` to `979.1` points (`+3.3%`) with `3.9%` less wall time, cold prefill is `2.0–4.2%` faster between `14K` and
`58K` prompt tokens, the one-stream step at `32K` context drops from `85.2` to `81.8 ms`, and one-stream
`speedbench quick` is unchanged (`35.16 tok/s`, `v1.5.2`: `35.14`). With `--turbo`, `quick` gains `4.9%`
(`45.70 tok/s`) and RealMark lane 1 rises from `972.9` to `991.5` points at `42.1 tok/s` in `461.3 s` on `23f770d`.

All `v1.6.0` numbers were measured on `2026-12-11` on the same 6× DGX Spark cluster as `v1.5.2`, with
`Kimi-K3.1-Pro` `exlr8-k1p5`, the k1p5-tuned drafter and the same harness. Each build was one `libkimi_fast.so` from a
plain `make`. Three builds were measured:

- **`23f770d`, the release build.** Its confirmation pass gives every number not marked otherwise: `speedbench quick`
  in both modes with the quality guard, the same-boot repeat, the follow-up workload, RealMark lane 1 in both modes,
  `speedbench load`, the copy task, cold prefill at `32K`, the burst test, the image probes and free memory after boot.
  It also ran needle retrieval in `--turbo`.
- **`af23458`**, the same build without adaptive wide-copy bets. Its measurements appear for comparison.
  The wide-copy change is host-side: all `548` kernels of `23f770d` are identical to those of `af23458`.
- **`b3254c3`**, the release candidate (before the lazy image-tower buffers and the decoded-image cap), which ran the
  full suite: its numbers are used, and marked, for one-stream step times, cold prefill at `14K–58K` tokens and at
  `32K` in `--turbo`, and `--turbo` load.

The `v1.5.2` column comes from the `v1.5.2` release runs of the same morning, and from a second `v1.5.2` boot the same
afternoon where marked. Raw JSON: `results/kimi_fast_v160_*.json` (`quick`, `turbo_quick`, `load` and `longctx` from
`23f770d`; `turbo_longctx` and `turbo_load` from `b3254c3`); full tables and method:
[docs/benchmarks.md](docs/notes/benchmarks-history.md#v160-results).

### Changes

**Image input**

- **Images in chat requests.** `/v1/chat/completions` accepts `image_url` content parts in user messages, as base64
  PNG or JPEG data URLs. The model's own vision encoder (the "tower": `27` layers, `447` million BF16 parameters from
  the upstream `moonshotai/Kimi-K3.1-Pro` checkpoint) turns each image into rows of the text model's embedding width.
  These rows replace the image's placeholder tokens in the prompt, and prefill then runs as for text. The tower
  kernels and the primitive that injects the rows into the embeddings are by Neon.
- **`vision.kimi`.** The tower weights are a separate file, built once with `scripts/fetch_and_pack_vision.py`. It
  downloads only the two upstream files that hold the tower (`853 MiB`) at a pinned revision and writes a `pack_v6`
  file with checksums. It goes next to the rank-0 pack. Without it, the engine is text-only, as before.
- **Prefix cache with images.** A cached page that contains image rows is keyed by the image's content hash and the
  checksum of `vision.kimi`, so a follow-up turn about the same image reuses the cache, and the same text with another
  image does not.
- **Concurrency.** Text requests batch with image requests. One image request at a time owns the tower until its last
  image row is prefilled; others wait for it.

**Serving**

- **Three prefix-cache features on by default.** They were opt-in in `v1.5.2`, where a code review had found defects
  under KV memory pressure. Five further review rounds fixed them:
  - Partial-tip cache (`KIMI_PARTIAL_TIP_CACHE`): the partly filled last `256`-token page of a finished turn, and its
    KDA state, stay cached, so the next turn's prefix hit can end inside that page.
  - Replicated head-page reclaim (`KIMI_REPL_HEAD_DEMOTE`): the first `2,048` tokens of a short sequence live on KV
    pages copied to every rank ([internals.md](docs/internals.md#replicated-head-pages)). When a sequence that grew
    past that is released, its cached head pages move to sharded pages, so they no longer fill the replicated pool.
  - Cold-prefix coalescing (`KIMI_COALESCE_COLD_PREFIX`): requests that share a prefix nobody has cached yet wait for
    the first one to prefill it, then hit the cache instead of computing it again. The `v1.5.2` stall (a waiting
    request held for the first request's whole decode) is fixed.

**Prefill**

- **DSA thresholds (`KIMI_PREFILL_DSA_THRESH`).** The model's `24` sparse-attention (DSA) layers pick the `2,048`
  most relevant earlier tokens for every prompt token. In sharded prefill the selection now runs in two stages (a
  certified threshold first, then one filtered pass) from `8,192` tokens of context instead of `16,384`, and it skips
  pages by their score bounds only above `32,768` keys instead of `8,192`. Each path is exact, so the selected tokens
  are the same. The diagnosis of the old thresholds is Neon's.

**Decode**

- **Adaptive wide-copy bets (`KIMI_WIDE_COPY_ADAPTIVE`).** When the output copies earlier text, the engine places a
  wide-copy bet: one verify step of up to `64` rows that checks a long stretch of the copy at once. `v1.5.2` always bet
  the full legal width, but above about `20K` tokens of context such bets rarely keep more than about `31` tokens, so
  most rows were wasted work. The engine now chooses per sequence whether to bet and how wide (`24`, `32`, `40`, `48`
  or `64` rows), to maximise the expected accepted tokens per millisecond, from the sequence's recent kept lengths and
  a step-cost table by row count and context band. A copy that is fully accepted keeps the exact legal width, and
  after eight narrow steps a full-width bet is tried again. The policy is host-side and lossless: committed tokens are
  unchanged. `-DKIMI_WIDE_COPY_FIXED_CAP=32` or `64` fixes the cap. The policy was found by replaying recorded step
  logs.
- **Compact two-tier MLA mirror (`KIMI_MLA_MIRROR_COMPACT`, by Neon).** The mirror is each rank's local copy of one
  sequence's committed MLA rows, which saves the one-stream pass a network gather
  ([docs/running.md](docs/running.md#8-memory-rules-on-gb10)).
  It now covers `2,304` to `32,768` tokens instead of `2,304` to `16,384`. Tier 0 (up to `16,384` tokens) shares
  `162 MiB` with the remote-KV row cache and reserves `270 MiB` per rank at boot, instead of `432 MiB`. Tier 1 (up to
  `32,768` tokens) borrows prefill storage or allocates `864 MiB` on demand after a vote of all ranks; if that vote
  fails, decode reads through the row cache as before. One-stream step at `32K` context: `85.2 → 81.8 ms`; equal at
  `64K` and `128K`.

**`--turbo`**

- **Adaptive expert pruning on draft rows (`KIMI_TURBO_DECODE_DYNK`).** In a one-stream verify step, each draft row
  (a guessed token the full model checks) now keeps only the experts that hold a set share of its router weight after
  the existing Foveated-EDV cut. The share adapts per sequence: it starts at `75%`, moves between `85%` and `60%` with
  the number of draft tokens the sequence recently got accepted (fewer experts when more are accepted), and rows deeper
  in the tree keep one level less. Row `0` (the committed token) stays exact. Build with
  `-DKIMI_TURBO_DECODE_DYNK_FIXED_LEVEL=0..5` for a fixed share (`85` to `60%`). The idea of pruning experts on draft
  rows is Neon's. The study below shows why the adaptive share was chosen.
- **Special-token guard (`KIMI_TURBO_EDV_SPECIAL_GUARD`).** Rows that read a tokenizer control token (for example the
  end-of-thinking marker) and their direct children keep all `16` experts, with EDV and with expert pruning. Without
  the guard, the `80%` setting gave one empty answer after the end-of-thinking token in the `30`-question quality check
  ([docs/quality.md](docs/quality.md#5---turbo-quality)).

**Front (`kimi-serve`)**

- Image decoding: PNG through libpng, JPEG through a vendored `stb_image` with EXIF orientation. Decoded images in
  flight are capped at `512 MiB`; beyond that a request gets `429`.
- `/v1/models` reports `vision`, `vision_preferred_rank` and `vision_tower_rank`.
- `/metrics` exports `kimi_fast:dynk_sequence_steps_total{pct="..."}` under `--turbo` (committed sequence-steps per
  pruning level) and `kimi_fast:wide_copy_bets_total{rows="..."}` / `kimi_fast:wide_copy_kept_tokens_total{rows="..."}`
  (wide-copy bets and the tokens they kept, by bet size).
- `kimi-serve` passes the request's stop token IDs to the engine, so a wide-copy step commits nothing past a stop.
- An end-of-thinking marker that arrives late in a response with thinking disabled is now removed from `content`
  (streaming) or moved to `reasoning_content` (non-streaming). This parser defect was in every earlier release.

### Measured

Release build `23f770d` unless the row names another build.

| | `v1.5.2` | **`v1.6.0`** | Diff |
|---|---:|---:|---:|
| `speedbench quick` median / geomean, default | `35.14` / `35.82 tok/s` | **`35.16` / `35.98 tok/s`** | `+0.1%` / `+0.4%` |
| `speedbench quick` first token, median, default | `490.4 ms` | **`486.5 ms`** | `-0.8%` |
| `speedbench quick` median / geomean, `--turbo` | `43.58` / `44.29 tok/s` | **`45.70` / `45.52 tok/s`** | `+4.9%` / `+2.8%` |
| `speedbench quick` first token, median, `--turbo` | `501.6 ms` | **`498.7 ms`** | `-0.6%` |
| RealMark lane 1 (`16` agentic tasks, about `105K` context): score / decode / wall time | `948.2` / `34.3 tok/s` / `487.3 s` | **`979.1` / `36.3 tok/s` / `468.5 s`** | `+3.3%` / `+5.8%` / `-3.9%` |
| RealMark lane 1, `--turbo`, score / decode / wall time | `972.9` / `41.1 tok/s` / `472.2 s` | **`991.5` / `42.1 tok/s` / `461.3 s`** | `+1.9%` / `+2.4%` / `-2.3%` |
| RealMark lane 1 tasks done, default / `--turbo` | `16/16` / `16/16` | **`16/16` / `16/16`** | |
| One-stream step at `2.3K` / `6.5K` / `16K` context (`b3254c3`) | `78.2` / `80.1` / `83.7 ms` | **`78.7` / `80.4` / `83.7 ms`** | `+0.5` / `+0.3` / `0.0 ms` |
| One-stream step at `32K` context (`b3254c3`) | `85.2 ms` | **`81.8 ms`** | `-3.4 ms` |
| One-stream step at `64K` / `128K` context (`b3254c3`) | `86.3` / `86.8 ms` | **`86.6` / `87.1 ms`** | `+0.3` / `+0.3 ms` |
| Cold prefill at `32K` (`36,024` prompt tokens), default | `917.2 tok/s` | **`936.7 tok/s`** | `+2.1%` |
| Cold prefill at `13.8K` / `18K` / `53.9K` / `57.9K` (`b3254c3`) ¹ | `898.5 / 897.0 / 901.0 / 899.0 tok/s` | **`927.1 / 934.6 / 920.1 / 916.7 tok/s`** | `+3.2 / +4.2 / +2.1 / +2.0%` |
| Cold prefill at `32K`, `--turbo` (`b3254c3`) | `936.2 / 937.0 tok/s` | **`954.2 tok/s`** | `+1.9%` |
| `speedbench load`, total tok/s at `1 / 2 / 4 / 8 / 16` streams | `32.7 / 38.7 / 53.4 / 68.4 / 72.6` | **`32.5 / 38.8 / 52.9 / 67.5 / 74.1`** | `-0.4 / +0.3 / -1.0 / -1.4 / +2.0%` |
| `speedbench load`, median first token at `1 / 2 / 4 / 8 / 16` streams | `0.48 / 1.18 / 1.32 / 2.34 / 3.77 s` | **`0.48 / 1.24 / 1.20 / 2.36 / 3.40 s`** | `+0 / +5 / -9 / +1 / -10%` |
| `speedbench load`, total tok/s at `16` streams, `--turbo` (`b3254c3`) | `83.0` | **`88.3`** | `+6.4%` |
| Copy task (verbatim copy), `1` / `2` / `4` streams, two runs each | `105.2, 105.8` / `85.7, 83.2` / `80.5, 76.5 tok/s` | **`103.2, 108.2` / `85.7, 85.9` / `79.9, 80.4 tok/s`** | unchanged |
| Quality guard (`30` questions), default / `--turbo` | `30/30` / `30/30` | **`30/30` / `30/30`** | |
| Same-boot repeat of `speedbench quick` (`T=0`), identical outputs | `30/30` | **`30/30`** | |
| `speedbench quick` outputs identical to the same build without wide-copy bets | | **`30/30`** | |
| Follow-up workload (`28` multi-turn requests on cached prefixes), completed | `28/28` | **`28/28`** | |
| Long stream with bursts of short requests | PASS | **PASS** | |
| Needle retrieval, `--turbo` (`5` needles at `31.9K` / `126.9K` context, `23f770d`) | none | **`5/5` / `5/5`** | |
| Free memory after boot (`MemAvailable`), rank 0 (holds the image tower) | `5.8–6.6 GiB` | **`5,030 MiB`** | |
| Free memory after boot, ranks 1–5 | | **up to `7,061 MiB`** | |
| Steady-state probe | | none | |

¹ Cold prefill at these lengths was measured on `b3254c3` and on a build equivalent to `v1.5.2` with the same harness.

- **Default `quick`.** The release build gave `35.16 tok/s` with the quality guard and `35.29` / `35.44` in two more
  runs (median step `77.8 ms`); `af23458` gave `35.43`, `b3254c3` `34.90–35.05`, and the two `v1.5.2` boots `35.14` and
  `35.38`. Tokens per step are the same as in `v1.5.2` (`2.72`): one-stream speed is unchanged within the spread
  between boots.
- **RealMark, default mode.** The gain comes from the adaptive wide-copy bets: `af23458`, the same build without them,
  scored `952.9` points, `34.2 tok/s`, `484.4 s`. A paired run on the feature branch before integration gave `943.3` /
  `33.8 tok/s` / `490.5 s` without and `990.1` / `35.8 tok/s` / `462.1 s` with them. RealMark lane 1 is one run per
  build.
- **Step times** are the mean of three `256`-token completions at `T=0` after a prompt of that length (two at `128K`),
  measured on `b3254c3` only. The second `v1.5.2` boot of the same afternoon gave `77.9 / 80.2 / 83.5 / 85.1 / 87.8 ms`
  at `2.3K / 6.5K / 16K / 32K / 64K`, so the differences of `0.3–0.5 ms` outside `32K` are within boot-to-boot spread.
- **Load.** `speedbench load` ran once per build; its total moves by a few percent between runs of one build
  ([docs/benchmarks.md](docs/notes/benchmarks-history.md#method-notes-v151)). The median first token at `16` streams moved between
  passes (`3.40 s` on the release build, `6.11 s` on `b3254c3`, `3.77 s` on `v1.5.2`). In every version the
  per-request first-token times at `16` streams fall into two clusters, about `3.3 s` and `8.8 s`. When fewer requests
  complete in the `60 s` window (`26` on `b3254c3`, `28` on the release build), the median lands between the
  clusters. This is a property of the metric on this workload, not a change in the engine.
- **`--turbo`.** Single `quick` runs in `--turbo` vary by about `±3%`; the three `v1.6.0` builds gave `45.70`
  (`23f770d`), `45.56` (`af23458`) and `44.73 tok/s` (`b3254c3`). RealMark lane 1 scores for this configuration span
  `985.3–992.1` points across three runs, one per build. The gain comes from adaptive expert pruning (study below).
  `--turbo` load at the other stream counts is in `results/kimi_fast_v160_turbo_load.json`.
- `v1.6.0` default-mode outputs were not compared token by token with `v1.5.2`.

**Expert pruning in `--turbo` (RealMark lane 1, special-token guard on).** Each row is one run unless noted.

| Draft-row share kept | RealMark points | Wall time | Quality check (`30`) |
|---|---:|---:|---:|
| Off (`v1.5.2`) | `972.9` | `472.2 s` | `30/30` |
| Fixed `80%` | `971.4` | `473.1 s` | `30/30` (`29/30` without the guard) |
| Fixed `75%` (two runs) | `979.6` / `978.7` | `468.2` / `468.8 s` | `30/30` |
| Fixed `70%` | `981.7` | `467.0 s` | `30/30` |
| Fixed `60%` | `982.0` | `466.8 s` | `30/30` |
| **Adaptive (default)** | **`993.5`** (`b3254c3`: `992.1`, `af23458`: `985.3`) | **`460.2 s`** (`460.9`, `464.9 s`) | **`30/30`** |

A fixed share gains at most `9` points over no pruning, at any level from `75%` to `60%`. The adaptive share keeps
more experts while the drafter is accepted less often and fewer while it is accepted often, and it gains `12–21`
points over three runs.

### Image input

**What works.** Measured on the cluster with synthetic images whose answers are known: `8` of `8` probes correct. They
covered reading `72` random characters (exact), text on a transparent background, colours, word positions in a
landscape and in a portrait image, a `3x3` digit grid, two images in one request, and a text-only control. A
three-turn conversation about one image was correct on every turn (the digits, the sum of a row, the largest digit).
The third turn took `1,024` of its `1,070` prompt tokens from the prefix cache and answered in `1.2 s` instead of
`2.8 s` uncached, with the same answer on repeat. The same text with a different image did not hit the cache. A JPEG
with an EXIF orientation tag was read the right way up. Four image requests sent at once finished in `8.9 s` in total
(`11.2 s` before image requests stopped holding the whole engine). A small image is answered in `1.3–1.7 s`; a
`1920x1080` image (`2,729` prompt tokens) in `5.4–5.6 s`. These probes ran on `b3254c3`. `af23458` repeated them with
the same results (including four concurrent requests in `8.9 s`), and the release build repeated character reading,
two images, the three-turn conversation (`1,024` of `1,070` tokens cached) and the JPEG, all correct.

**Limits.** Requests over a limit get HTTP `400`:

- base64 data URLs only (`data:image/png;base64,...` or `data:image/jpeg;base64,...`); no remote URLs;
- PNG and JPEG only, in user messages;
- at most `8` images, `16,777,216` source pixels and `4,096` image tokens per request;
- at most `8 MiB` compressed, `32,768` pixels per side and an aspect ratio of `1,024:1` per image.

`429` means the server's decoded-image memory (`512 MiB`) or its decode queue is full; `503` means the engine could
not allocate the tower's working buffers. Both can be retried. Video (clips of frames) is implemented in the tower
but the server does not accept it yet.

**Memory.** `vision.kimi` (`853 MiB`) is loaded on rank 0 only. Its working buffers (about `450 MiB`) are allocated
on the first image request and freed after `120 s` without one. Rank 0 had `5,030 MiB` free after boot with the
tower loaded on the release build (`af23458`: `4,786 MiB`; `v1.5.2`: `5.8–6.6 GiB`). `b3254c3`, which allocated the
buffers at boot, gave `4,120–5,336 MiB` over several boots, depending on system state. If rank 0's
memory plan cannot fit the tower, boot logs the refusal and the server stays text-only.

**Not tested.** Real-world photographs, answers compared with another implementation of the model, image requests
under heavy concurrent text load, and image input with `--turbo`. With `vision.kimi` absent
the text path runs the same device code as a text-only build.

### Fixed

- **Prefix-cache defects of the three serving features** (opt-in in `v1.5.2`): tip parent eviction, a copy fault on
  replicated tips, an admission block on fenced tips, copy-on-write admission, and the cold-prefix stall above.
- Present in `v1.5.2` and earlier:
  - a page could be reused too early after a failed NVMe restore copy;
  - a restored context length was published before its KV gather had finished;
  - non-finite page bounds could prune a page in prefill DSA (needs score values around `2^80`);
  - the admission quote with `--kv-admission-cap` did not follow allocation order;
  - a wide-copy step could commit KV and KDA state past a stop token inside it; `kimi-serve` now passes the stop token
    IDs to the engine, and every rank caps the commit at the first stop;
  - the late end-of-thinking marker in responses with thinking disabled (Front, above).
- The review of the wide-copy bets found six issues before release, all fixed (the stop-token one above among them).

### Not in this release

Measured with no gain, or still open: collective direct staging, a prefill communication bundle, packed prefill,
superchunk prefill, shared-expert schedules, a late shared expert, and a BF16 prefill wire in `--turbo`. Cold boot
time, the steady-state probe and default-mode needle retrieval are not reported for this release.

### Compatibility and upgrade notes

- **Startup agreement.** The digest layout stays `KIMIV819`, but its contents changed: new `switch_flags` bits,
  decision-policy revision `222` (`0x1c0000de` with the serving-switch bits), the wide-copy policy and a hash of its
  tables in `sam_bypass`, and exchanged records for the DSA thresholds and, under `--turbo`, the pruning settings. The
  default build's digest crc is `0x2b7bd2e6` (`bench/test_startup_digest_host`). Builds with image input also open
  the transport with a new hello (`KIMICMV7`). A `v1.6.0` rank does not start with a `v1.5.2` rank: upgrade all 6
  ranks and `kimi-serve` together ([docs/v151-switches.md](docs/v151-switches.md)).
- **NVMe prompt cache.** The default fingerprint now also includes the partial-tip cache, and `--turbo` entries also
  include the pruning policy and the special-token guard. Both modes start with a cold disk cache after the upgrade and
  do not read `v1.5.2` entries ([docs/running.md](docs/running.md#7-optional-nvme-prompt-cache)). The wide-copy bets do
  not change the fingerprints.
- **Run-time dependencies.** `libkimi_fast.so` now links cuBLAS, and `kimi-serve` built with image input (the
  default) needs libpng at run time (`libpng-dev` to build). A text-only build needs neither:
  `make EXTRA_CXXFLAGS=-DKIMI_VISION=0` and `cargo build --release --locked --no-default-features`.
- **Memory on rank 0.** With `vision.kimi` present, rank 0 holds `853 MiB` of tower weights, up to about `450 MiB` of
  working buffers while images are served, and up to `512 MiB` of decoded images in `kimi-serve`. Measured free
  memory after boot on the release build: `5,030 MiB` on rank 0. Keep the per-node watchdog floor in
  [running.md](docs/running.md#8-memory-rules-on-gb10) in mind. The mirror reserves `162 MiB` less at boot on every
  rank.
- **Custom clients of the library.** `--turbo` needs the tokenizer's control-token IDs at init
  (`kimi_fast_init_edv_special`), and a one-sequence wide step should pass the request's stop token IDs
  (`kimi_fast_batch_step_wide_stops`). `kimi-serve` does both.
- **Unchanged:** `pack_v6` rank files, the drafter and the text API.

---

## v1.5.2 (2026-12-11)

`v1.5.2` is an intermediate release on top of `v1.5.1`: it turns on five more compile-time switches by default, starts
the local MLA mirror at shorter contexts and changes no model weights or pack files. One-stream decode steps are
`2.2–3.9 ms` shorter between `2K` and `8K` tokens of context, `speedbench load` gives `5–11%` more throughput and a
`26–66%` shorter time to first token at `2` to `16` concurrent streams, cold prefill is `1%` faster, and the RealMark
lane 1 score rises from `940.8` to `948.2`.

All `v1.5.2` numbers were measured on `2026-12-11` on the same 6× DGX Spark cluster, with `Kimi-K3.1-Pro`
`exlr8-k1p5`, the k1p5-tuned drafter and one `libkimi_fast.so` built with a plain `make` from the final release code.
Raw JSON: `results/kimi_fast_v152_*.json`; full tables and method:
[docs/benchmarks.md](docs/notes/benchmarks-history.md#v152-results).

### Changes

- **Wide verify steps on the decode kernels (`KIMI_WIDE_DECODE_FAST`, by Neon, now on by default).** A verify step
  checks the drafter's guesses with the full model. A wide step checks `17` to `64` rows at once: a long verbatim copy
  at one stream, or `9` to `16` streams together. These steps now run the decode kernels and give every row the same
  arithmetic as a step of up to `16` rows; mixed steps no longer fall back to the prefill kernels
  ([docs/internals.md](docs/internals.md#how-a-wide-step-works)). `v1.5.1` left the switch off because the
  steady-state probe showed a drop at two streams. That drop came from a single prompt of the probe's old two-prompt
  set (see the probe change below).
- **Local MLA mirror from `2,304` tokens.** MLA (multi-head latent attention) keeps one compressed key/value row per
  token, split across the six ranks. With the mirror, each rank also keeps a local copy of one sequence's committed
  rows, so the one-stream pass reads them without a network gather. `v1.5.1` mirrored contexts of `8,192` to `16,384`
  tokens; `v1.5.2` mirrors `2,304` to `16,384` tokens with the same `432 MiB` per rank. The ranks now agree on the
  memory plan before they allocate it.
- **L2 prefetch while collectives wait (`KIMI_L2_PF_WIDE`).** During a decode step, the GPU threads that wait for the
  other ranks load the next attention weights into the L2 cache (up to `8 MiB` ahead). Same output bytes.
- **Leaner prefill.** In the router all-gather each rank keeps only the candidate rows it owns and drops the
  placeholders (`KIMI_PREFILL_SKIP_PLACEHOLDER_ROWS`). The KDA layers (the model's linear-attention layers) process
  the prompt in `192`-row slabs that fit in L2 and line up with their `64`-token chunks (`KIMI_PREFILL_KDA_L2`).
  Same output bytes.
- **Fused decode kernels (`KIMI_STATIC_ROW_FUSE`, by Neon).** The three norm kernels in front of each MLA layer run as
  one kernel (`48` fewer launches per step), and the attention-residual buffer is cleared inside the kernel that uses
  it (`12` fewer memsets per step). Same output bytes.
- **Prefix hits inside a page (`kimi-serve`).** The server accepts a prefix-cache hit that ends inside a `256`-token
  page and resumes prefill at that token. Before, such a hit failed the request with `invalid prefix_hit_tokens`. Only
  the opt-in `KIMI_PARTIAL_TIP_CACHE` produces such hits.
- **Steady-state probe (`scripts/probe_steady_state.py`).** Each concurrency level now runs several waves from a pool
  of `32` prompts and reports the median over waves; every level covers at least `8` different prompts. The old sets
  were small (two prompts at two streams), so one prompt could decide a level. `--legacy-prompts` runs the old
  protocol. Numbers from the two protocols are not comparable.

### Measured

The `v1.5.1` column comes from the `v1.5.1` release runs of `2026-12-10` for `speedbench quick`, RealMark and the copy
task, and from two boots of the `v1.5.1` build in the `v1.5.2` release pass for the step times, `speedbench load` and
the same-boot repeat. The cold prefill runs come from both.

| | `v1.5.1` | **`v1.5.2`** | Diff |
|---|---:|---:|---:|
| `speedbench quick` median / geomean, default | `35.21` / `35.63 tok/s` | **`35.14` / `35.82 tok/s`** | `-0.2%` / `+0.5%` |
| `speedbench quick` first token, median, default | `479.5 ms` | **`490.4 ms`** | `+2.3%` |
| `speedbench quick` median / geomean, `--turbo` | `44.03` / `44.43 tok/s` | **`43.58` / `44.29 tok/s`** | `-1.0%` / `-0.3%` |
| One-stream step at `2.3K` context | `80.4 ms` | **`78.2 ms`** | `-2.2 ms` |
| One-stream step at `6.5K` context | `84.0 ms` | **`80.1 ms`** | `-3.9 ms` |
| One-stream step at `16K` / `32K` / `64K` context | `83.9` / `85.3` / `86.6 ms` | **`83.7` / `85.2` / `86.3 ms`** | within `0.3 ms` |
| `speedbench load`, total tok/s at `1 / 2 / 4 / 8 / 16` streams | `32.2 / 36.4 / 48.0 / 65.2 / 67.7` | **`32.7 / 38.7 / 53.4 / 68.4 / 72.6`** | `+1.6 / +6.3 / +11.3 / +4.9 / +7.2%` |
| `speedbench load`, median first token at `1 / 2 / 4 / 8 / 16` streams | `0.47 / 1.62 / 1.79 / 3.46 / 11.1 s` | **`0.48 / 1.18 / 1.32 / 2.34 / 3.77 s`** | `+2 / -27 / -26 / -32 / -66%` |
| `speedbench load`, total tok/s at `1 / 2 / 4 / 8 / 16` streams, `--turbo` | | **`40.9 / 50.3 / 62.2 / 74.9 / 83.0`** | |
| `speedbench load`, median first token at `1 / 2 / 4 / 8 / 16` streams, `--turbo` | | **`0.49 / 1.03 / 1.14 / 3.37 / 3.51 s`** | |
| Steady-state decode at `4 / 8 / 16` streams (rotating-prompt probe), `--turbo` | | **`86.5 / 93.7 / 110.2 tok/s`** | |
| Cold prefill at `32K` (`36,022` prompt tokens) | `907.0 / 907.5 / 908.1 tok/s` | **`917.2 tok/s`** | `+1.0%` |
| Cold prefill at `32K`, `--turbo` | `921.1 tok/s` | **`936.2 / 937.0 tok/s`** | |
| RealMark lane 1 (`16` agentic tasks, about `105K` context): score | `940.8` | **`948.2`** | `+0.8%` |
| RealMark lane 1: decode / wall time / tasks done | `33.9 tok/s` / `492.1 s` / `16/16` | **`34.3 tok/s` / `487.3 s` / `16/16`** | `+1.2%` / `-1.0%` |
| RealMark lane 1, `--turbo`: score / decode / wall time | `970.9` / `41.1 tok/s` / `473.4 s` | **`972.9` / `41.1 tok/s` / `472.2 s`** | `+0.2%` / `0%` / `-0.2%` |
| Copy task (verbatim copy, one stream) | `95.1–100.8 tok/s` | **`105.2` / `105.8 tok/s`** | `+4%` to `+11%` |
| Quality guard (`30` questions), default / `--turbo` | `30/30` / `30/30` | **`30/30` / `30/30`** | |
| Same-boot repeat of `speedbench quick` (`T=0`), identical outputs | `30/30` | **`30/30`** | |
| Long stream with bursts of short requests | | **PASS** | |

- Step times are the mean of three `256`-token completions at `T=0` after a prompt of that length (two at `128K`,
  where `v1.5.2` measured `86.8 ms`; `v1.5.1` was not run there in this pass).
- `speedbench load` keeps `C` streams busy for `60 s`; there was one run per build. Its total tok/s moves between runs
  of the same build (`66.2–69.7 tok/s` over four runs at `16` streams in `v1.5.1` development, see
  [docs/benchmarks.md](docs/notes/benchmarks-history.md#method-notes-v151)), so read single-digit differences with care.
- `--turbo` RealMark matched `100%` of the tasks, as in `v1.5.1`.
- **Why the default `quick` median is `0.2%` lower.** `27` of `30` outputs are identical to `v1.5.1`. The other three
  (`agentic-02`, `code-05`, `structured-08`) changed because their one-stream wide verify steps now use the new
  arithmetic, which can round nearly tied logits the other way. On `agentic-02` the new text took a continuation that
  the drafter predicts less well, and the prompt went from `39.95` to `32.99 tok/s`. In same-night runs of both
  builds the `quick` median was `0.3–0.5 tok/s` lower, and this one prompt accounts for all of it. The step time per
  category is unchanged: prose `-0.19%`, code `-0.06%`, structured `+0.07%`.
- Follow-up workload (`28` multi-turn requests on cached prefixes): `27/28` answers identical to `v1.5.1`.

### Not in this release

- `KIMI_REPL_HEAD_DEMOTE`, `KIMI_PARTIAL_TIP_CACHE` and `KIMI_COALESCE_COLD_PREFIX` stay opt-in build switches
  (default `0`). A code review found eviction and admission defects under KV memory pressure in the first two, and a
  stall in the third: a request that shares a cold prefix can wait for the whole decode of the request that fills it.
  Fixes are planned for `v1.6.0`.
- Chain `1` of the fused decode kernels (`KIMI_STATIC_ROW_FUSE_FB`) stays off: it is slower on steps of `8` or more
  rows.
- A `32,768`-token MLA mirror is a build option (`-DKIMI_MLA_MIRROR_CAPACITY_TOKENS=32768`), not the default. At
  `32K` context it cut the step by `3.4 ms` and used another `432 MiB` per rank.
- Cold boot time, free memory after boot and needle retrieval are not reported for this release.

### Compatibility

- **NVMe prompt cache.** The default NVMe prefix-cache fingerprint now includes the wide decode switch
  (`use_prefill_v7` bit `4`). A default `v1.5.2` build therefore uses a new cache key: it starts with a cold disk
  cache and does not read entries written by default `v1.5.0` or `v1.5.1` builds. Old entries stay on disk until
  retention removes them or you delete them ([docs/running.md](docs/running.md#7-optional-nvme-prompt-cache)).
- **Startup agreement.** The wire magic stays `KIMIV819`, but the digest of a default `v1.5.2` build differs from that
  of `v1.5.1`, so the two refuse to start together. Upgrade all 6 ranks and `kimi-serve` together
  ([docs/v151-switches.md](docs/v151-switches.md#startupdigest-srcstartup_digesth)).
- **Unchanged:** `pack_v6` files, the drafter, the API and the `432 MiB` per rank of the MLA mirror.

---

## v1.5.1 (2026-12-10)

`v1.5.1` is the release after `v1.4.0`. It contains everything in `v1.5.0`, which was tagged earlier the same day and
is described in its own section below, plus the changes in this section. This release makes a set of faster lossless
kernels the default build. All of them compute the same bytes as the kernels they replace, so default-mode outputs at
`T=0` are identical to the previous build (`v1.5.0`) with the same drafter (`30/30` on the `speedbench quick` set). The
engine also supports and recommends a public drafter tuned for the `exlr8-k1p5` target, and `--turbo` gains
tensor-core attention and an FP16 prefill KDA kernel. `1` new `KIMI_*` env var (`KIMI_FAST_PROFILE_EVERY`, now `40`).
Every other change is a compile-time switch: the switches listed below are on by default and each one is turned off
with `-D<NAME>=0`; every other switch of the `v1.5.1` packages stays off ([docs/v151-switches.md](docs/v151-switches.md)).

Every end-to-end number in "End-to-End Results" below was measured on `2026-12-10` on the same 6× DGX Spark cluster as
`v1.4.0` and `v1.5.0`, from commit `9527655`, with `Kimi-K3.1-Pro` `exlr8-k1p5`, the k1p5-tuned drafter for
`v1.5.1` and the original drafter for the older builds. The numbers quoted with individual changes were measured on the
same cluster on `2026-12-10` during development, each against a build without that change. Raw JSON:
`results/kimi_fast_v151_*.json`; full tables: [docs/notes/benchmarks-history.md](docs/notes/benchmarks-history.md).

**Upgrade requirement:** `v1.5.1` changes the startup agreement. The `StartupDigest` wire magic is `KIMIV819` (`v1.4.0`:
`KIMIV817`, `v1.5.0`: `KIMIV818`) and the digest is `240` bytes (`v1.4.0`: `136`): it carries the scheduler's
decision-policy version, the estimator variant, the build switches of the `v1.5.1` packages and the profiling cadence.
A build with the short-prompt prior also exchanges its prior values (`KIMISP01` record) right after the digest. A
`v1.4.0` or `v1.5.0` rank and a `v1.5.1` rank refuse to start together; upgrade all 6 ranks and `kimi-serve` together.
The `KIMIV807` NVMe prefix-cache key layout is unchanged. In default mode the fingerprint input is the same as in
`v1.4.0` and `v1.5.0` (checked by `bench/test_startup_digest_host`), so an existing `--nvme-cache-dir` stays valid. With
`--turbo` the key includes the bits of the new tensor-core and FP16 kernels, so `--turbo` entries written by earlier
releases are not reused. Existing `pack_v6` files keep working; switching to the recommended drafter needs a re-pack
(see below). The local MLA mirror reserves `432 MiB` per rank and the union bitmap about `2.2 MB`. Three launch details
that `v1.4.0` tolerated now stop a rank or a request (from `v1.5.0`): a `rank{r}.kimi` that is present but fails to load
or validate fails `init`; `--verbs` needs exactly two `<dev>[:<gid>]` entries; a request whose `model` is not the served
id gets `404`.

### End-to-End Results (6× DGX Spark, `9527655`)

Against `v1.4.0`:

| | `v1.4.0` | **`v1.5.1`** | Diff |
|---|---:|---:|---:|
| `speedbench quick` median / geomean, default | `32.90` / `32.85` tok/s | **`35.21` / `35.63` tok/s** | `+7.0%` / `+8.5%` |
| `speedbench quick` first token, median | `479.2 ms` | **`479.5 ms`** | `+0.1%` |
| `speedbench quick` median / geomean, `--turbo` | `41.02` / `40.11` tok/s | **`44.03` / `44.43` tok/s** | `+7.3%` / `+10.8%` |
| Cold prefill at `32K` (`speedbench longctx`) | `875.7 tok/s` | **`907.0`** | `+3.6%` |
| Decode after a cold `32K` prompt | `21.2 tok/s` | **`31.5 tok/s`** | `+48.6%` |

Against the previous build (`v1.5.0`), measured the same day (no `v1.4.0` number with the same method):

| | `v1.5.0`, same day | **`v1.5.1`** | Diff |
|---|---:|---:|---:|
| `probe_steady_state` `C=1` | `36.9 tok/s` | **`40.9 tok/s`** | `+10.8%` |
| `probe_steady_state` `C=2` | `53.1 tok/s` | **`55.6 tok/s`** | `+4.7%` |
| `probe_steady_state` `C=4` | `67.3 tok/s` | **`68.8 tok/s`** | `+2.2%` |
| `probe_steady_state` `C=8` | `87.4 tok/s` | **`89.1 tok/s`** | `+1.9%` |
| `probe_steady_state` `C=16` | `95.2 tok/s` | **`97.2 tok/s`** | `+2.1%` |
| RealMark lane 1 (`16` agentic tasks, context up to `105K`): score | `854.3` | **`940.8`** | `+10.1%` |
| RealMark lane 1: decode | `29.7 tok/s` | **`33.9 tok/s`** | `+14.1%` |
| RealMark lane 1: wall time | `552.5 s` | **`492.1 s`** | `-10.9%` |
| One-stream step at `2.3K` context | `87.6 ms` | **`80.4 ms`** | `-8.2%` |
| One-stream step at `16K` context | `94.3 ms` | **`83.9 ms`** | `-11.0%` |
| One-stream step at `64K` context | `96.5 ms` | **`86.4 ms`** | `-10.5%` |
| One-stream step at `128K` context | `97.7 ms` | **`87.0 ms`** | `-11.0%` |
| Copy task (verbatim copy, one stream) | `89.5-93.4 tok/s` | **`95.1-100.8 tok/s`** | `+7%` |
| Needle retrieval | `5/5 at 31.9K and 126.9K tokens` | **`5/5 at 31.9K and 126.9K tokens`** | |
| `MemAvailable` after boot, default mode | `6,353 MiB` (rank 0), `7,405–7,709 MiB` (ranks 1 to 5) | **`5,846 MiB` (rank 0), `6,901–7,177 MiB` (ranks 1 to 5)** | |

- `speedbench quick` (`30` prompts + `2` sentinels, `160` tok, thinking on, `T=0`), default mode, `v1.5.1` per
  category (median tok/s): prose `33.5`, code `36.1`, structured `43.8`, agentic `39.9`, multilingual `34.6`, long
  context `31.5`. The previous build (`v1.5.0`) gave `33.32 tok/s` median on the same day.
- `speedbench quick` `--turbo`, `v1.5.1` per category: prose `41.2`, code `47.5`, structured `48.1`, agentic `49.1`. The
  previous build (`v1.5.0`) gave `41.06 tok/s`.
- Quality guard: `30/30` for every build, in both modes. RealMark lane 1: `16/16` tasks and `100%` match for both
  builds.
- `--turbo` on the final library: RealMark `970.9, 41.1 tok/s, 473.4 s, 16/16, 100% match`, cold prefill at `32K` `917.9 tok/s`,
  needle retrieval `5/5`.
- Boot: about `21–25 s` from start to a healthy cluster in default mode (`about 23 s` with `--turbo`).
  Rank 0 has `5,846 MiB` available after boot, which is close to the engine's memory floor.
- Steady-state decode (`probe_steady_state`) is the load metric of this release. The `speedbench load` figure
  (`block_tok_s` over a `60 s` window) ends with a tail in which the last requests run with fewer streams than the
  level, and that tail moves the figure between runs ([docs/benchmarks.md](docs/notes/benchmarks-history.md#method-notes-v151)).
  For that reason the `v1.4.0` load figures (`30.2 / 36.4 / 47.2 / 64.1 / 67.5 tok/s` at `1 / 2 / 4 / 8 / 16`
  streams) are not compared with the probe.

### Engine Changes (Default Mode)

- **Lossless decode kernels (on by default):** the absorbed MLA attention kernels stage `16` keys per barrier pair with
  double-buffered copies (`KIMI_MLA_KEY_TILES`) at a padded shared-memory pitch free of bank conflicts
  (`KIMI_MLA_SMEM_PITCH17`); the strided DSA scorer keeps each thread's keys in registers (`KIMI_DSA_KEY_REGS`) and
  adds each node of its reduction tree once (`KIMI_DSA_SCORE_TREE`); the long-context key union is built with a bitmap
  instead of sort and merge (`KIMI_UNION_BITMAP`); a linear-chain verify tree gets its KDA op list from one warp vote
  (`KIMI_KDA_LINEAR_FAST`); the drafter writes the new context rows' K/V in the block's own projection call
  (`KIMI_DSPARK_KV_ONE_CALL`), runs its window attention on shared-memory tiles (`KIMI_DSPARK_GQA_TILED=1`) and fuses
  the residual add with the next norm (`KIMI_DSPARK_EPILOGUE_FUSED`); the prefill MoE Down writes its fixed-point
  updates as whole token-row segments (`KIMI_PREFILL_DOWN_TRANSPOSED`). Every one of them computes the same bytes as
  the kernel it replaces. Measured during development on six ranks, one stream, median step at long context:
  `87.2 → 81.3 ms` at `2.3K`, `94.8 → 88.0 ms` at `32K`, `97.5 → 89.4 ms` at `128K`; a verbatim-copy task went from
  `87–93` to `98.5–101.3 tok/s`. Outputs were identical on `30/30` `speedbench quick` prompts.
- **Exact KDA and residual kernels (kernels by Neon):** the decode KDA kernels and the commit log run in a
  `256`-thread split-chain form with aligned slices and double-buffered barriers (`KIMI_KDA_DECODE_OPT`); the prefill
  KDA intra-chunk kernel uses `48 KiB` of shared memory, so two blocks fit on an SM (`KIMI_PREFILL_KDA_SMEM_OPT`); the
  one-stream sharded pass fuses the attention and dense-FFN residual adds into the all-reduce epilogues
  (`KIMI_C1_RESIDUAL_FUSED`). All three give the same bytes. One stream, `speedbench quick`: `+1.5%` to `+2.5%`,
  outputs identical on `30/30` prompts.
- **Long-context one-stream path:** for contexts of `8,192..16,384` tokens each rank keeps a local mirror of the
  committed MLA rows, so the sharded pass reads them without a gather (`KIMI_MLA_LOCAL_MIRROR`, `432 MiB` per rank;
  step `88.0 → 83.5 ms` at `16K`); the sharded DSA sends scores and slots and the KV gather uses fewer rounds
  (`KIMI_LONGCTX_CTRL_SLIM`, agreed in the startup readiness vote); the drafter merges the ranks' sorted shortlists
  instead of searching for the winner (`KIMI_DSPARK_SHORTLIST_MERGE`). Outputs are identical. Two more byte-identical
  switches of the same package are on: the standalone fold of short single-sequence steps (`KIMI_C1_SHORT_UNFUSED`)
  and the two-stage sharded DSA prefill selection (`KIMI_DSA_GLOBAL_THRESHOLD`, agreed in the readiness vote).
- **Estimator (`dspark_tree/kimi_dspark_tree.h`):** in default mode a sequence whose prompt has at most `16,384` tokens
  starts from a short-prompt prior with constants fitted to the k1p5-tuned drafter (`KIMI_IRLS_SHORT_PRIOR`), and every
  estimator refits for the first time after `24` observed steps instead of `100` (`KIMI_IRLS_FIRST_REFIT=24`). The
  short-prompt prior gave `+1.7%` on the `speedbench quick` set and the early first refit a further `+0.6%`; RealMark
  was unchanged. Draft trees and verify widths change; the target still verifies every row.

### Drafter

- **Public drafter `firecrab-io/Kimi-K3.1-Pro-DSpark-exlr8-k1p5`** (a quantization-aware fine-tune of
  `Inferact/Kimi-K3.1-Pro-DSpark` for the `exlr8-k1p5` target, by firecrab-io, `@nakotobuse` on X) is supported and
  recommended. It is a drop-in replacement for the stock drafter: same tensors, same format. The measured revision is
  Hugging Face commit `bc80f50`; its `model.safetensors` has `4,959,959,778` bytes and SHA-256
  `e625cbaa5e77233196205e3541ba7e2d83ec56fa7210b0d9831b13402c498cff`. RealMark lane 1 during development, same build,
  original vs tuned drafter: decode `32.1 → 33.0 tok/s`, score `910.4 → 926.1`, time `512.1 → 501.5 s`.
- **Switching drafters needs a re-pack.** A packed boot loads the drafter from the rank's pack file, so `--draft` alone
  does not change the drafter of a packed boot. Pack the new drafter with `kimi_pack_v6 --dspark <dir>` into a pack
  directory and point `KIMI_FAST_PACK_DIR` at it ([docs/running.md](docs/running.md#choose-the-drafter)).

### `--turbo` Changes

- **Tensor-core MLA attention, tensor-core DSA scoring and FP16 prefill KDA (kernels by Neon):** with `--turbo` the
  seven MLA attention kernels run `Q·Kᵀ` and `P·V` on BF16 tensor cores (`KIMI_TURBO_MLA_TC`), the strided DSA scorer
  runs on tensor cores up to `65,536` local keys per rank and keeps the exact scorer above (`KIMI_TURBO_DSA_TC`), and
  the KDA prefill runs single-pass FP16 MMA instead of the three-pass split-FP16 form (`KIMI_TURBO_KDA_FP16`). Also
  built in: one wide BF16-wire `c_ms` call per step (`KIMI_TURBO_CMS_WIDE`), Foveated-EDV in batched steps
  (`KIMI_TURBO_BATCH_EDV`) and the FP8 routed-MoE FC1 in prefill (`KIMI_TURBO_PREFILL_FP8`). Default mode does not use
  any of them. Measured during development: `speedbench quick` `--turbo` `41.68 → 42.62 tok/s`, quality guard `30/30`;
  needle retrieval `5/5` at `25K` and `98K` tokens with answers identical to the previous `--turbo`; RealMark `100%`
  match at `38.9 tok/s`; cold prefill at `32K` `927 tok/s`.
- **Estimator in `--turbo`:** `--turbo` keeps the long-prompt warm prior and the regular refit interval of `100` steps.
  With the lossy expert filter on deeper draft rows, the short-prompt prior ended one of `30` quality-guard answers
  early.

### Fixes From Review

- `KIMI_UNION_BITMAP`: a rank whose bitmap allocation fails falls back to the sorted union and no longer leaves the
  allocation error in the thread's CUDA state; other setup failures enter the startup readiness vote.
- `KIMI_MLA_KEY_TILES`: the tiled MLA kernel is selected only when the key rows are 16-byte aligned; other pools keep
  the original kernel.

### Build, Tests and Tooling

- **Default build:** a plain `make` builds the configuration that was measured. The switch defaults live in their own
  headers; `kimi_switches.mk` lists them (`KIMI_DEFAULT_ON_SWITCHES`) and `KIMI_ALL_OFF_FLAGS` turns all of them off.
  The device code of a plain build equals that of the measured library.
- **Periodic step profiling:** `KIMI_FAST_PROFILE=1 KIMI_FAST_PROFILE_EVERY=N` on every rank samples every `N`-th
  decode step on the one-stream, batched and wide paths ([docs/internals.md](docs/internals.md#step-log)). The cadence
  is part of the startup agreement.
- **Tests:** `bench/test_startup_digest_host` pins the wire bytes and the short-prompt prior record of the `v1.5.1`
  default build, checks that its NVMe fingerprint input equals that of the build with every default switch off (the
  `v1.5.0` input), and checks that `--turbo` and the opt-in wide steps key their own entries;
  `dspark_tree/test_irls_host` checks the `16,384`-token limit and the `--turbo` estimator, and its variant build is the
  `v1.5.0` estimator.

### Known Limits and Not Included

- **Wide steps on the decode path (`KIMI_WIDE_DECODE_FAST`, by Neon) are an opt-in switch, off by default.** With it,
  steps of `17..64` rows run the factored MoE of the narrow path with a fused dispatch, a single-pass Z2B kernel for
  small segments, and the decode forms for mixed batched steps. Measured with it on: `+5%` at `16` streams and about
  `20%` less time to first token under load, but fewer tokens per step at `2`, `4` and `8` streams (steady state at
  `2` streams `53.1 → 44.7–46.3 tok/s`). It changes the arithmetic of rows in wide steps, is part of the startup
  agreement and gives other NVMe keys. Build with `-DKIMI_WIDE_DECODE_FAST=1` on all 6 ranks to try it.
- Rank 0 has the least free memory after boot (`5,846 MiB` in default mode), close to the engine's memory floor.
- The prefill package (super-chunks) was measured slower (`844` vs `900 tok/s` cold prefill at `32K`) and stays off.
- The heuristics package (confidence floor, tip window, lone decoder, batch trims) was not adopted as a whole
  (RealMark `-0.6%`); only its estimator settings are on.
- Dynamic expert pruning in `--turbo` prefill (`KIMI_TURBO_PREFILL_DYNK`) passes the quality guard but gives no
  prefill gain at its threshold and stays off.
- The local MLA mirror covers contexts of `8K` to `16K` tokens only.

---

## v1.5.0 (2026-12-10)

In this release a request's draft trees and verify widths no longer depend on the traffic the server handled before
it, a long prompt no longer blocks every other request, and recoverable failures end one request instead of stopping
the cluster. Default-mode outputs stay lossless. `0` new `KIMI_*` env vars (still `39`); every new switch is a
compile-time flag, and all of them default to the behaviour described here.

Every end-to-end number in "End-to-End Results" below was measured on the same unified 6× DGX Spark cluster as
`v1.4.0` from commit `33ae757` (one `libkimi_fast.so` and one `kimi-serve` staged to all 6 nodes, sha256 verified),
with `speedbench` `0.3.0` at `e95a638`. The measurements quoted with individual changes were taken during development,
each against the same build with that change switched off. Raw JSON: `results/kimi_fast_v150_*.json`; full tables:
[docs/notes/benchmarks-history.md](docs/notes/benchmarks-history.md). RealMark was not re-run for this release;
[docs/realmark.md](docs/realmark.md) shows the `v1.4.0` cards.

**Upgrade requirement:** `v1.5.0` changes the startup agreement. The `StartupDigest` wire magic goes from `KIMIV817`
to `KIMIV818`, the digest grows from `136` to `232` bytes (`src/startup_digest.h`) and it now carries a scheduler
decision-policy version (`8` in the default build). A `v1.4.0` rank and a `v1.5.0` rank refuse to start together, and
so do two `v1.5.0` builds that differ in any decision-changing setting; the rejecting rank logs every differing field
by name instead of a bare mismatch. Upgrade all 6 ranks and `kimi-serve` together. The `KIMIV807` NVMe prefix-cache
key and the default build's fingerprint input are unchanged (pinned by `bench/test_startup_digest_host`), so an
existing `--nvme-cache-dir` stays valid, and existing `pack_v6` files keep working. The remote-KV row cache reserves
about `174 MB` more per rank at boot; the pool size the NVMe fingerprint records leaves that reservation out, so the
fingerprint does not change even when the RAM plan clips the KV pool. Three launch details that
`v1.4.0` tolerated now stop a rank or a request: a `rank{r}.kimi` that is present but fails to load or validate fails
`init` instead of falling back to the safetensors; `--verbs` needs exactly two `<dev>[:<gid>]` entries; and a request
whose `model` is not the served id (`--model-id`, default: the model directory name) gets `404`.

### End-to-End Results (6× DGX Spark, `33ae757`, vs `v1.4.0`)

- **`speedbench quick`** (`30` prompts + `2` sentinels, `160` tok, thinking on, `effort=low`, `T=0`):
  - Default (lossless): **`33.25`** median / **`33.50`** geomean tok/s (`v1.4.0`: `32.90` / `32.85`, `+1.1%` / `+2.0%`).
    Median TTFT `480.3 ms` (`v1.4.0`: `479.2 ms`). `30/30` guard PASS, `2/2` identical sentinels (`0.301%` drift), `0`
    failed requests, `0/6` rank errors. `21/30` output hashes are identical to `v1.4.0`: drafting changed, and a row
    verified in a wide step can resolve a near-tie differently ([docs/quality.md](docs/quality.md#4-reproducibility)).
    Step time and tokens per step from this run are not comparable with `v1.4.0`, because `usage.step_stats.steps`
    now counts differently (see API and Front Changes).
  - `--turbo` (opt-in, lossy): **`41.06`** median / **`40.83`** geomean tok/s (`v1.4.0 --turbo`: `41.02` / `40.11`,
    `+0.1%` / `+1.8%`; `+23.5%` over the `v1.5.0` default). Median TTFT `480.0 ms` (`v1.4.0 --turbo`: `474.6 ms`).
    `30/30` guard PASS, `2/2` identical sentinels (`0.069%` drift), `0/6` rank errors.
  - Same-boot `T=0` A/A on this commit: two default-mode runs gave identical outputs and identical draft-token counts
    on `30/30` prompts (medians `33.52` and `33.47 tok/s`).
- **`probe_steady_state`** (`256` tok, no-think, `T=0`, `C=1..16`):
  - Default: **`36.7 / 53.5 / 67.2 / 87.3 / 95.3`** tok/s (`v1.4.0`: `37.0 / 52.0 / 63.9 / 88.1 / 96.0`;
    `-0.7 / +2.8 / +5.1 / -1.0 / -0.7%`), `5/5` valid windows; `C=1` median step `76.97 ms`, `C=16` `353.25 ms`.
  - `--turbo`: `41.1 / 57.4 / 71.7 / 85.2† / 95.6` tok/s (`v1.4.0 --turbo`: `41.3 / 51.6 / 73.0 / 86.3† / 97.7`;
    `-0.5 / +11.3 / -1.8 / -1.4 / -2.2%`). † As in `v1.4.0`, the `C=8` window holds only `4` steps and is flagged;
    its full-run aggregate is `70.3 tok/s` (`v1.4.0 --turbo`: `71.6`).
- **`speedbench load`** (`60 s`/level, `256` tok, `C=1..16`, `block_tok_s`):
  - Default: `30.75 / 36.63 / 47.22 / 63.19 / 65.88` (`v1.4.0`: `30.15 / 36.36 / 47.19 / 64.06 / 67.48`;
    `+2.0 / +0.7 / +0.1 / -1.4 / -2.4%`), `69/69` OK. Median TTFT `477 ms` / `1.69 s` / `1.76 s` / `4.37 s` /
    `10.91 s`.
  - `--turbo`: `36.64 / 40.60 / 51.29 / 63.82 / 71.43` (`v1.4.0 --turbo`: `37.30 / 38.87 / 49.67 / 63.21 / 72.30`;
    `-1.8 / +4.5 / +3.3 / +1.0 / -1.2%`), `76/76` OK. Median TTFT at `C=16` `7.65 s` (`v1.4.0 --turbo`: `8.42 s`).
  - The `v1.4.0` load figures were measured on a freshly started server, before its replicated page pool ran out (see
    "Replicated head pages" below); this run came after the steady-state and `quick` suites in the same boot. In a
    separate boot of the same commit, `speedbench load --conc 8,16` three times in a row gave `63.91 / 63.93 /
    63.84 tok/s` at `C=8` and `66.78 / 66.54 / 66.76 tok/s` at `C=16`.
- **`speedbench longctx`** (`4K..128K`, `2` reps, default mode): cold prefill `879.1 / 914.3 / 876.0 / 895.2 / 871.8 /
  813.6` tok/s (`v1.4.0`: `842.7 / 876.7 / 856.0 / 875.7 / 862.6 / 811.8`; `128K`: `176.58 s` cold). Cached TTFT
  `0.63 / 0.66 / 0.56 / 0.98 / 1.06 s` at `8K..128K`. At `4K` the file reports `2.50 s`: one of the two cached
  repeats missed the prefix cache (`4.34 s`, no cached tokens); the other hit (`4,352` cached tokens, `0.66 s`). The miss is a boundary case, not a fault: a cold prompt under `32K` tokens keeps one checkpoint, at its last full `256`-token page; this prompt ended `32` tokens past a page boundary and the repeat (same document, another question) diverged earlier than that, so the page holding the checkpoint did not match.
  Decode after the long prompt: `24.0 / 24.5 / 23.7 tok/s` at `32K / 64K / 128K` (`v1.4.0`: `21.2 / 22.6 / 22.8`).
  The tool draws new prompt text for every run, so tokens per step differ between runs; the step times it reports
  (`99.6 / 103.5 / 107.0 ms`) come from `usage.step_stats.steps` and are not comparable with `v1.4.0` either.
- **Memory and boot** (live cluster logs, not the JSON files): post-boot `MemAvailable` **`6.79–7.46 GiB`/node**
  default and **`6.69–7.24 GiB`/node** `--turbo` (`v1.4.0`: `7.80–8.28` / `7.45–7.79`). Part of the difference is
  memory now reserved at boot instead of on first use (the batch arena, the batched drafter's buffers) and the remote-KV
  row cache (about `174 MB`). Cluster start to healthy **`18 s`** and **`19 s`** in two default-mode boots, **`15 s`**
  `--turbo`. `0` error lines on all 6 ranks in both measurement boots.
- **RealMark** was not re-run for this release ([docs/realmark.md](docs/realmark.md) shows the `v1.4.0` cards).

### Reproducibility

- **Per-sequence drafter state (`dspark_tree/`, `spec_boost_v7/seq_sam.hpp`):** the acceptance estimator behind the
  `C=1` verify horizon was engine-wide. Every request fed it and it was never reset, so a request's draft trees,
  verify widths and step boundaries depended on what the server had served before. Each sequence now owns its
  estimator, started from the built-in prior at acquire (also after a prefix-cache hit) and fed only by its own
  verified steps. Each sequence also owns its copy index (SAM and skeleton SAM over its committed tokens only), and
  that index is a pure function of those tokens: a cold run and a run after a prefix-cache hit draft from identical
  index contents. The batch arena that wide copies run on is reserved at boot, so whether a copy runs wide no longer
  depends on earlier traffic either.
- **Measured:** two `speedbench quick` runs in the same boot at `T=0` gave identical outputs on `30/30` prompts (on
  development builds and on `33ae757`); the `main` before these changes (`v1.4.0` plus front and packing fixes) gave
  `25/30`.
- **What is guaranteed, and what is not ([docs/quality.md](docs/quality.md#4-reproducibility)):** at `T=0`, a request
  that runs alone from admission to its last token gives the same tokens on the same build when it finds the same
  prefix-cache state (no hit, or a hit of the same length, `usage.prompt_tokens_details.cached_tokens`, on blocks the
  same earlier request published). Outputs can still depend on concurrency, because a step shared with other requests
  runs batched kernels whose rounding depends on the batch (steps of more than `16` rows, for example, use different
  MoE kernels), and on the prefix cache, because a hit restores state that earlier requests computed in their own
  prefill chunks and leaves the drafter without context for the cached part.

### Engine Changes

- **Drafting resumes after a shared step (`spec_boost_v7/c1_draft_prime.hpp`):** every step shared with another
  request dropped the single-sequence drafter, and only a wide copy restored it, so a long answer overlapped by one
  other request (a client's title request, a `/health_generate` probe) decoded one token per step until it finished.
  The drafter now restarts at the committed position on the first step back. A `1,500`-token answer overlapped by one
  short request used to fall from `~32` to `19 tok/s`; it now runs at `32.7 tok/s`.
- **Prefill fairness (`sched_v7/prefill_plan.h`, `sched_v7/prefill_pick.h`):** a lone sequence prefilled its whole
  prompt inside one engine call (about three minutes for a cold `143K`-token prompt), so nothing could be admitted or
  cancelled meanwhile. It now returns to the scheduler after every page-aligned chunk; the chunk plan, kernels and
  prefix-cache publication points of an undisturbed prompt are unchanged. Between several prefilling sequences the
  next slice goes to the shortest remaining prompt, a prompt that has watched `8` slices go elsewhere goes first, and
  ties go to the lower sequence id, independent of arrival order. A paused prefill resumes only if no other path
  touched the single-sequence working state in between. Measured: a cold `2.9K`-token prompt sent `20 s` into a cold
  `92K`-token prefill got its first token after `12.4 s`; a request sent right after a client abandoned a cold
  `92K`-token prefill started within `3.8 s`; a `/health_generate` probe during a long prefill answered `200` in
  `9.2 s`.
- **One prefill pass per follow-up turn (`sched_v7/prefill_plan.h`):** behind a prefix-cache hit the fresh tokens of a
  turn ran as one forward pass per chunk of the plan (the body, a separate page before the last one for prompts of
  `32K` tokens or more, and the tail), and a pass of fewer than about `320` tokens costs about one full read of the
  expert weights. They now run as one forward pass, with the KDA checkpoints taken inside it at the positions where the
  chunks ended, so the published states and the outputs equal the chunk plan's. A pass in which a row-coupled
  fallback ran (the routed MoE's chunk-wide fallback, or a row-coupled attention path) is detected by a vote of all
  ranks and redone with the chunk plan. Measured on six ranks, same build
  with the switch on and off, one request at a time, time to first token after a cache hit:

  | Cached | Fresh tokens | Chunk plan | **One pass** |
  |---|---:|---:|---:|
  | `31K` | `381` | `1.30 s` | **`0.91 s`** |
  | `31K` | `1,015` | `2.05 s` | **`1.62 s`** |
  | `31K` | `2,117` | `3.53 s` | **`2.78 s`** |
  | `31K` | `4,123` | `5.50 s` | **`5.16 s`** |
  | `78K` | `522` | `2.10 s` | **`1.30 s`** |
  | `78K` | `1,116` | `2.97 s` | **`2.00 s`** |
  | `78K` | `2,218` | `4.24 s` | **`3.31 s`** |
  | `78K` | `4,224` | `6.54 s` | **`6.08 s`** |

  Below about `200` fresh tokens nothing changes. A `28`-request follow-up workload (single-turn prompts extended by
  `40` to `2,000` fresh words behind `3K` to `34K` cached tokens, and a seven-turn conversation) gave identical text
  and identical `cached_tokens` on `28/28` requests with the switch on and off. A test build that redoes every merged pass
  with the chunk plan (`24` redos in that workload) also matched the chunk plan on `28/28`. `-DKIMI_PREFILL_ONE_PASS=0` builds the
  chunk plan for every pass; builds with and without refuse to start together.
- **Wide-copy gate (`spec_boost_v7/copy_index.hpp`):** a copy is verified as one wide `17..64`-row step only once the
  committed text has followed its source for `16` tokens; until then the step stays narrow and asks again next step.
  Repeated tool-call markup used to trigger wide bets that diverged a few tokens later: on a recorded agent run the
  old rule spent about a tenth of decode time on copy bets that failed. The gate depends on the committed tokens only.
  Measured on six ranks, same build with the gate on and off: an agent benchmark lane (`RealMark`, `C=1`, `105K`
  context) decoded at **`28.2`** vs `25.8 tok/s` (**`+9.3%`**, `16/16`, `100%` match in both), `speedbench quick`
  median **`33.12`** vs `31.60 tok/s`, and a verbatim-copy task was unchanged (`88-93 tok/s`).
- **Remote-KV row cache (`src/remote_kv_cache.h`):** above `2,048` tokens of context a single-sequence step gathers,
  for each of the `24` sparse-attention (MLA) layers, the KV rows its verify rows selected from the ranks that own
  them. Consecutive steps select mostly the same rows (`79%` overlap measured), so each rank now keeps the rows it
  gathered in a fixed pool per layer and fetches only the missing ones: `85.3` to `16.9 MB` on the wire per rank per
  step. The attention reads the same rows in the same order, so outputs are bit-identical. All ranks split hits and
  misses with the same device plan and agree on when the cache may be continued; any other step, a failed step or a
  release of the sequence starts it empty. It reserves about `174 MB` per rank at boot. Measured on six ranks, same
  boot conditions, same build with the cache on and off, one stream, `256` generated tokens, median step time:

  | Context | `2.3K` | `6.5K` | `16K` | `32K` | `64K` | `128K` |
  |---|---:|---:|---:|---:|---:|---:|
  | Cache off | `93.8 ms` | `97.4 ms` | `100.9 ms` | `100.7 ms` | `102.8 ms` | `103.4 ms` |
  | **Cache on** | **`87.5 ms`** | **`90.0 ms`** | **`93.8 ms`** | **`94.8 ms`** | **`96.3 ms`** | **`97.3 ms`** |

  Steps were `5.9%` to `7.6%` shorter and the token sequences were identical. A check build that recomputes every
  gathered row independently found `0` differing rows in `125` million across long-context, overlapped and copy
  workloads, and detects injected faults. `-DKIMI_REMOTE_KV_CACHE=0` builds without it.
- **Long-context graph cache (`src/engine_batch.cu`):** above `2K` context a `C=1` step runs through a CUDA graph keyed
  on its exact row count. The cache held three graphs shared with the batched path, while one decode uses seven to
  ten widths, so a width change recaptured all `93` layers mid-decode. The `C=1` cache now holds `16` graphs and the
  batched cache `4`, counted separately. In a context sweep the captures fell from `188` to `11`, worth about `1 ms`
  per step above `2K` context. `/metrics` reports `kimi_fast:graph_captures_total` and
  `kimi_fast:graph_replays_total` per cache.
- **Copy drafting in batched steps (`spec_boost_v7/seq_sam.hpp`):** at `C=2..16` each stream's drafted rows can hold
  its own SAM / skeleton-SAM continuation where it scores higher than the DSpark rows it replaces (the row budget is
  unchanged). A return to `C=1` appends only the tokens committed since, instead of re-ingesting the whole history.
  After a prefix-cache hit the cached prefix is ingested on a helper thread during the first prefill pass, so copy
  drafting works from the first decode step. Measured on six ranks, same build with the feature on and off: a
  verbatim-copy task with two streams ran at `78.4` / `76.6` against `70.2` / `68.4 tok/s` aggregate (`+12%`); four
  streams were unchanged (about `70-71 tok/s`) and a prose load showed no measurable change.
- **Committed-only session history:** the `C=1` SAM history holds exactly the committed tokens. Before, a query whose
  history ended with a token equal to the pending root (newlines, brackets) ran one token short.
- **Replicated head pages (`sched_v7/prefix_cache.cpp`, `sched_v7/seq_pool.cpp`):** a sequence's first `2,048`
  tokens live on KV pages replicated on every rank while the `64`-page replicated pool has free pages, and a batch whose
  sequences are all on replicated pages runs attention locally. Finished requests left those pages in the prefix cache,
  which was trimmed only when the whole pool ran short, so after about `32` short requests every later sequence got
  sharded head pages and every batched step took the slower sharded path until a restart (also in `v1.4.0`). Measured on
  the same process before and after the replicated pool ran out: `63.5 → 59.2 tok/s` at `8` streams and
  `64.1 → 60.6 tok/s` at `16` (`speedbench load`). Now:
  - when a head page is needed and the replicated pool is short, admission evicts the oldest prefix-cache leaves whose
    page is replicated, unpinned and referenced only by the cache (never an entry with sharded pages, never a page a
    live sequence shares);
  - a prompt longer than `2,048` tokens takes its head pages from the sharded pool (it runs the sparse attention path
    and never read its replicated pages locally);
  - rank 0 logs `replicated head pages: cache evictions=N sharded head pages=M long-prompt head pages=K` when a counter
    changes.

  With the fix, `speedbench load --conc 8,16` three times in a row in one boot gave `63.9 / 63.9 / 63.8 tok/s` at `8`
  streams and `66.8 / 66.5 / 66.8 tok/s` at `16`. Known limit: a conversation that starts under `2,048` tokens and
  later grows past it keeps its `8` replicated head pages while it stays cached, so many such cached conversations can
  still use up the pool (`sharded head pages` in the log line counts it); requests that start above `2,048` tokens,
  such as typical agent sessions, are not affected. Scheduler decision-policy version `8` (`9` with the wide-copy gate
  off).
- **KDA checkpoints where conversations branch (`sched_v7/prefix_cache.cpp`):** under slot pressure, reclaim used to
  thin the checkpoint where several conversations diverge early, so a follow-up on the shared history could
  re-prefill it. Thinning now skips branch checkpoints and takes them only when nothing else is left, and a reclaim
  never frees fewer slots than the previous policy.

### API and Front Changes

- **Model name:** a `model` other than the served id returns `404` (`model not found: ...`); an omitted `model`
  selects the served one.
- **`/v1/completions`:** `logprobs` returns `400`; use `/v1/chat/completions` with `logprobs=true`.
- **Re-sent tool calls render as generated:** tool-call arguments keep their key order and the literal text of their
  values when an assistant message is sent back, so the previous turn tokenizes to the tokens the server generated and
  the prefix cache covers it. Before, argument keys were re-sorted and the cache hit stopped at the first argument
  whenever the keys were not alphabetical. Non-string argument values are returned as the model wrote them.
- **Request text cannot form template markers:** every string rendered from a request (message content of every
  role, system included, reasoning, tool names, arguments and definitions) is escaped against the template's
  structural markers, also when a message's text is split across several content parts.
- **Limits:** at most `1024` arguments and `4 MiB` of arguments per tool call, `16 MiB` of arguments per request, and a
  rendered prompt of more than `32` bytes per token of the context limit is turned away before tokenization (all
  `400`). `stop` takes at most `16` strings of at most `1024` bytes.
- **Connections:** a request head must arrive within `30 s` (also the idle keep-alive limit) and the body within
  `60 s` (`408`); a connection whose client accepts no response bytes for `60 s` is closed and its generation
  cancelled.
- **Sampling:** `temperature > 0` without a `seed` draws a fresh seed per request; an explicit seed, including `0`,
  and greedy requests are unchanged. Single-stream mode (`KIMI_SERVE_SINGLE_STREAM=1`) rejects `temperature > 0` with
  `400` instead of decoding greedily.
- **Content parts:** an `image_url` part or any part type other than `text` returns `400` instead of being dropped or
  replaced by a bare placeholder.
- **`usage.step_stats.steps`** now counts root-only decode steps and no longer counts the prefill token. Tokens per
  step computed from it are not comparable with earlier releases; tok/s is unaffected.
- **`REQ` log line:** one stderr line per generation request with `id`, `prompt`, `cached`, `fresh`, `expected_fresh`,
  `completion`, `render_tokenize_ms`, `ttft_ms`, `total_ms`, `finish`, `status` and `active`. It carries no prompt
  text. `fresh` far above `expected_fresh` means the previous answer was not served from the prefix cache
  ([docs/running.md](docs/running.md#the-req-log-line)).
- **`/health_generate`:** a probe that finds no free slot within its timeout answers `200` with `"status":"busy"` when
  batch steps completed meanwhile, and `503` only when none did.
- **Streaming:** text stays exact when a token ends inside a UTF-8 character; before, the rest of such a response
  could be dropped.

### Robustness

- **Recoverable rejections stay recoverable:** a step that every rank rejects for admission before the forward pass
  no longer closes the control mesh; every rank returns the rejection with the sequences unchanged, and the front
  retries it after a release or a backoff. A request that cannot make progress even when stepped alone is ended with
  an error. An admission failure after the forward pass still stops the cluster, and is no longer reported as
  retryable.
- **Acquire-time allocation failures are agreed:** if any rank cannot allocate a new request's host buffers, every
  rank drops that acquire before creating state and the request gets `503`; the engine stays healthy.
- **Release is agreed by all ranks:** rank 0 never reports a release a follower did not complete, and a failed
  release is fatal on every rank instead of leaving rank 0 with a sequence the followers have freed.
- **Scheduler faults stop consistently:** an event error in epoch reclaim or an allocation failure in the KDA reclaim
  scan sets a sticky fault that every cross-rank agreement turns into the same stop on all ranks.
- **The startup agreement covers every decision-changing setting:** exact horizon cost floats (they were a 32-bit hash
  with colliding inputs), the second-drafter-pass band, the scheduler decision-policy version, the configured drafter
  flag, the logical context limit, the estimator prior, the per-layer MoE decode tables and the graph-cache policy. A
  failed MoE decode-table build fails `init` instead of silently using other expert arithmetic on one rank, and the
  drafter library reports the settings it was built with.
- **Fail-closed front:** engine results are checked before use (sequence ids, token counts, accepted versus drafted
  tokens, logprob token identity); terminal events stay pending while a request's channel is full, so a sequence is
  never released without its request being told; a scheduler thread that exits marks the engine unhealthy.
- **Transport:** a decode collective asked for more rows than it supports records an overflow instead of leaving the
  previous step's output; each RoCE rail uses its own GID index and an all-zero GID fails startup; the transport hello
  also compares the receive offsets; control sockets use TCP keepalive (`30 s` idle, `10 s` interval, `3` probes), so
  followers notice within about a minute when rank 0's host vanishes, instead of holding their GPU memory for about
  two hours.
- **Packing:** `kimi_pack_v6` writes a staged file and renames it over `--out` only after it is complete and synced,
  so a failed re-pack leaves the previous file intact.
- **Prefill with logprobs:** the logprob head's status exchange runs on every rank that passed the prepare agreement,
  so a rank-local failure in the final prefill pass of a request with logprobs is an agreed stop.

### Build-Time Experiments (Off by Default)

- `-DKIMI_SPEC_PASSES=2`: experimental second drafter pass, optionally limited to a root-probability band; off by
  default (one pass).
- `-DKIMI_C1_FUSION_LEGACY=0`: experimental fused all-reduce forms on the `C=1` sharded pass; off by default.
- `-DKIMI_HORIZON_STEP_MS=<ms> -DKIMI_HORIZON_ROW_MS=<ms>` (and the `KIMI_HORIZON_TURBO_*` pair): the `C=1`
  verify-horizon cost model as a build flag for experiments; the defaults are unchanged.
- `-DKIMI_REMOTE_KV_CACHE_CHECK=1`: debug build of the remote-KV row cache that gathers every row a second time and
  compares; `=2` adds a positive control.
- `-DKIMI_PREFILL_ONE_PASS_FORCE_REDO=N`: test builds only; every `N`-th merged prefill pass is redone with the chunk
  plan.
- Switches that restore the `v1.4.0` behaviour of one change each, for A/B runs: `KIMI_IRLS_PER_SEQ=0`,
  `KIMI_GRAPH_CACHE_LEGACY=1`, `KIMI_C1_RESUME_DRAFT=0`, `KIMI_SAM_COMMITTED_HISTORY=0`, `KIMI_BATCH_SAM_DRAFT=0`,
  `KIMI_WIDE_COPY_GATE=0`, `KIMI_REMOTE_KV_CACHE=0` and `KIMI_PREFILL_ONE_PASS=0` (the previous prefill plan).
  Builds that differ in one of these, or in one of the experiments above other than the fused all-reduce forms,
  refuse to start together. Measurement builds: `-DKIMI_SPEC_STEP_LOG=N` (step log,
  [docs/internals.md](docs/internals.md#step-log)), `-DKIMI_BATCH_OVERDRAFT_LOG=1`, `-DDSPARK_IRLS_OBS_LOG=1`.

### Tests, Gates and Tooling

- **`make gate`** (`scripts/run_gate.sh`) judges each stage from its JSON result (`scripts/check_gate_result.py`); a
  missing quality result fails the gate.
- **`check_invariants` / `make check`:** a stream with an error frame, without `[DONE]` or a `finish_reason`, or with no
  output fails the check that sent it, instead of passing as an empty completion with a matching hash. The draft-off
  comparison refuses identical arms (or reports `NOT RUN`) and requires drafting in the ON arm and none in the OFF arm;
  the exact-prefix check requires a whole-block hit inside the prompt; the summary names every skipped check and why;
  `make check REQUIRE_GOLDEN=1` fails when the golden file is missing.
- **`make test-host`** runs every host-only test (no GPU, no CUDA toolkit), including the scheduler's prefill-plan and
  slice-choice tests and a build with a non-default horizon cost model. CI also runs the drafter host tests, that
  horizon variant and the script self-tests. `build/test_v8_batch --wide` compiles again and is built by
  `make test-unit-build`; the spill check fails when its log holds no records.
- **`docs/realmark.md`:** the `v1.4.0` RealMark cards are drawn as SVG (`scripts/card_to_svg.py`).

## v1.4.0 (2026-12-09)

Every end-to-end number below was measured on our unified 6× DGX Spark cluster (`6.17.0-1032-nvidia`, Canonical-signed
NVIDIA driver `595.91.07`, `SCHED_FIFO rtprio 99`, `2200 MHz` GPU clock cap) from commit `362bee1`
(`KIMI_TURBO_EDV_RENORM=1`, one `libkimi_fast.so` staged to all 6 nodes, sha256 verified). Subsequent commits
(`c61fdcb..ced8e71`) add host-side launch-error guards before `launch_comm_v5_argmax_allgather` on failure paths,
side-stream drain on profiled sync failure, and multi-session KDA tip retention in `sched_v7/prefix_cache.cpp`; no
GPU kernel or happy-path decode instruction changed. Raw JSON: `results/kimi_fast_v140_*.json`; full tables:
[docs/notes/benchmarks-history.md](docs/notes/benchmarks-history.md). `0` new `KIMI_*` env vars (still `39`).

**Upgrade requirement:** `v1.4.0` bumps the `StartupDigest` wire magic from `KIMIV816` to `KIMIV817`, so `v1.3.0` and
`v1.4.0` ranks refuse to start together. Upgrade all 6 ranks together. `--turbo` builds also set `sched_ready` bits
`26` and `27` (and bit `25` when built with `KIMI_TURBO_EDV_RENORM=0`). The `KIMIV807` NVMe prefix-cache key is
unchanged in default mode, and existing full `pack_v6` files keep working.

### End-to-End Results (6× DGX Spark, `362bee1`, vs `v1.3.0`)

- **`speedbench quick`** (`30` prompts + `2` sentinels, `160` tok, thinking on, `effort=low`, `T=0`):
  - Default (lossless): **`32.90`** median / **`32.85`** geomean tok/s (`+11.6%` / `+9.9%` vs `v1.3.0` `29.47` / `29.88`,
    and ahead of `v1.2.0 --turbo` `32.74`). `ALL` median step `89.50 → 80.89 ms` (`-8.61 ms`, lower on `30/30` prompts);
    median TTFT `494.5 → 479.2 ms` (`-15.3 ms`). `30/30` guard PASS, `2/2` identical sentinels (`-1.342%` drift), `27/30`
    bit-identical hashes vs `v1.3.0`, `0/6` rank errors, `0` `roce_adp_retrans`.
  - `--turbo` (opt-in, lossy, `RENORM=1`): **`41.02`** median / **`40.11`** geomean tok/s (`+16.4%` vs `v1.3.0 --turbo`
    `35.23`, `+24.7%` over `v1.4.0` default), `73.08 → 67.13 ms`/step (lower on `30/30` prompts), `tok/step` `2.586 → 2.789`,
    TTFT `547.1 → 474.6 ms` (`-72.5 ms`). `30/30` guard PASS, `0/6` rank errors, `0` `roce_adp_retrans`. Beat `RENORM=0`
    A/B (`41.02` vs `40.50` `quick`, `2.789` vs `2.741` tok/step).
- **`probe_steady_state`** (`256` tok, no-think, `T=0`, `C=1..16`):
  - Default: **`37.0 / 52.0 / 63.9 / 88.1 / 96.0`** tok/s (`+5.5%` to `+16.1%` vs `v1.3.0`, `5/5` valid windows;
    `C=1` `76.6 ms`, `C=16` `352.8 ms`).
  - `--turbo`: **`41.3 / 51.6 / 73.0 / 86.3† / 97.7`** tok/s (`C=1` `63.1 ms`, `C=16` `342.4 ms`, `-52.1 ms` / `+17.2%`
    vs `v1.3.0 --turbo`; `C=8` window flagged `4` steps, full-run aggregate `66.1 → 71.6 tok/s`).
- **`speedbench load`** (`60 s`/level, `256` tok, `C=1..16`, `block_tok_s`):
  - Default: **`30.15 / 36.36 / 47.19 / 64.06 / 67.48`** (`+1.8%` to `+8.9%` across all 5 levels, `70/70` OK).
  - `--turbo`: **`37.30 / 38.87 / 49.67 / 63.21 / 72.30`** (`+4.4%` to `+27.2%` vs `v1.3.0 --turbo`, `75/75` OK,
    `C=16` TTFT cut `13.5 → 8.4 s`).
- **`speedbench longctx`** (`4K..128K`, `2` reps, default mode): cold prefill `842.7 / 876.7 / 856.0 / 875.7 / 862.6 / 811.8`
  tok/s (`128K`: `176.98 s` cold / `1.29 s` cached); decode step latency cut **`-8` to `-13 ms/step`** across
  `32K / 64K / 128K` (`113.9 / 116.8 / 122.0 ms`, `21.2 / 22.6 / 22.8 tok/s`).
- **Memory and boot:** post-boot `MemAvailable` **`7.80–8.28 GiB`/node** default (`+11.2 GiB` cluster-wide from the GB10
  display carve-out) and **`7.45–7.79 GiB`/node** `--turbo`; cluster start to healthy **`18–19 s`** default / **`16 s`**
  `--turbo`.
- **`realmark` (`ripal-v19`, `C=1, 2, 4`, `105K–332K` active context, commit `a1d725d` / `966d70c`; [docs/realmark.md](docs/realmark.md)):**
  - Default (lossless): RIPAL **`898.6` (`A+`)**, `C=1 731.1` (`25.3 t/s`), `C=2 918.1` (`34.6 t/s`), `C=4 1,081.0` (`43.8 t/s`), **`100% (A+)`** on `48/48` tasks.
  - `--turbo` (opt-in, lossy): RIPAL **`874.3` (`A+`)**, `C=1 740.1` (`27.7 t/s`), `C=2 820.6` (`36.3 t/s`, 1 cold prefill from EDV provenance isolation), `C=4 1,100.3` (`45.5 t/s`), **`100% (A+)`** on `48/48` tasks.

### Engine Changes

- **GB10 display carve-out arenas (`src/gb10_carveout.cpp`, `src/z2b_boot.cu`, `bench/test_gb10_carveout.cu`):** places
  up to `1968 MiB`/rank of Z2B dense weights in the unused GB10 display carve-out via RM VMM import, reclaiming
  `~11.2 GiB` cluster-wide in system `MemAvailable` with automatic `cudaMalloc` fallback on non-GB10 hosts.
- **Lossless `sm_121a` PDL (`include/kimi_ptx.cuh`):** wires `griddepcontrol` (`pdl_wait` / `pdl_launch_dependents`)
  strictly across `M <= 16` graphed decode chains (`launch_pdl_if`), while compiling PDL out of eager wide (`M = 17..64`)
  Z2B and MXFP8 kernels so `C=16` incurs zero PDL overhead.
- **HBM `comm_v5` control/credits + wider decode collectives (`comm_v5/`):** moves decode `work_tail` and slot credit
  rings to GPU HBM with formal PTX acquire/release chains; widens `c_ms` to `16` CTAs / `50` rows per call, `c_attn`
  to `12` CTAs, and `c_aux` to `25` rows per call (`B=48` is `2 × 24` instead of `3 × 16`); banks `MS_OWNER` ragged
  descriptors per send buffer (`B=64`). Outputs are byte-identical to `v1.3.0`.
- **DSpark Top-2 logit margin + 6-param Newton-IRLS (`dspark_tree/dspark_margin_irls.cpp`):** extracts the drafter's
  Top-2 logit margin and fits an online commit-gated damped Newton-IRLS acceptance estimator to calibrate the adaptive
  `C=1` verify horizon (`0`-ULP target).
- **Captured graphs keep node priority:** decode and batch graphs are instantiated with
  `cudaGraphInstantiateFlagUseNodePriority`, keeping side-stream work at its configured priority.
- **CompactExpertScales packs (optional, lossless):** optional `pack_v6` layout storing routed-expert per-column scales
  as one block value plus a layer-wide sign pattern (`-1.631 GiB`/rank, bit-identical across `5303` checks on `92`
  layers; `build/kimi_pack_compact` or `kimi_pack_v6 --compact-scales`).
- **`--turbo` upgrades:** wide `17..64`-row W4A8/W6A8 verify kernels (KDA `qkvg` `M=48`: `430.9 → 259.9 µs`), BF16-wire
  `c_ms` routed all-reduce (halving wire bytes `86,016 → 43,008 B`/rank at `M=6`), EDV-aware `C=1` verify horizon
  (pricing extra rows at `4.05 ms` instead of `7.0 ms`), compile-time `KIMI_TURBO_EDV_RENORM` switch (default `1`),
  and `cudaMalloc` weight arenas (conversion `1.1 → 0.6 s`).
- **Hardening:** multi-session prefix-cache KDA tip retention (`sched_v7/prefix_cache.cpp`: thins strictly-interior
  KDA checkpoints before reclaiming unpinned conversation tips, preventing multi-lane `73K+` prefix-cache thrashing
  at `C=2..4`); fail-closed launch-error guards before `launch_comm_v5_argmax_allgather` on all eager prefill, decode,
  batch, and profiled paths; synchronized `init_gpu_ctl_state` H2D copy and `sched_v7` `d_kv_page_bounds` zeroing;
  retryable partial teardown in `gb10_carveout_free`.

### Docs and tooling

- **Reference environment** ([docs/running.md, sections 12 to 14](docs/running.md#12-reference-environment)): the
  versions on all 6 nodes, the RoCE bandwidth drop on Linux kernel `7.0` (`~27` vs `185.1 Gb/s`), the dual-rail
  fabric (MTU, GID index, pair checks) and the system settings behind the numbers, including the `2200 MHz` clock
  cap and the `comm_v5` proxy running without `SCHED_FIFO`.
- **Pinned weights:** Hugging Face revisions `84b2e312` (model) and `50f5a10c` (drafter), with checksum commands that
  fail on any missing or different file.
- **Pinned build and tools:** build `v1.3.0`; `speedbench` `0.3.0` at `e95a638`; packing and `--verify` are now
  required steps for repeating the benchmarks. The full per-boot protocol is in
  [docs/benchmarks.md, section 7](docs/notes/benchmarks-history.md#7-reproduce-the-v151-runs).
- **`scripts/cluster_6x.sh`:** `start [--turbo]`, `stop`, `status` and `logs` for the 6 ranks over SSH, with
  pre-flight checks, safe pid handling, a readiness deadline, cleanup of a failed start and `--dry-run`.
- **`scripts/probe_steady_state.py`:** the steady-state concurrency probe behind the `probe_steady_state` tables,
  with a command line, hard failure on a broken stream, and a flag for windows that are too small. The measurement
  code is unchanged.
- **`pack_v6`:** the `kimi_pack_v6` usage text now lists `--verify-tensors` instead of `--no-tensor-hash`, which the
  tool rejects.

## v1.3.0 (2026-12-09)

Every end-to-end number below was measured on 6× DGX Spark from commit `4621a66` (one `libkimi_fast.so` staged to all 6 nodes, sha256 verified). It supersedes the earlier candidate run on `aebd6c1` (median TTFT `576 ms`, `128K` cold prefill `798.0 tok/s`), whose prefill decoded every compressed dense tensor into a scratch copy for each chunk; all `30` `quick` output hashes are identical between the two runs in both modes. Subsequent polish commits (`18a9384`..`v1.3.0`) fix the five audit items under Hardening and update documentation; `cuobjdump -sass` of the rebuilt library matches the measured one on `438` of `442` device functions, and the `4` that differ are the `--turbo` W4 / W6 prefill GEMM and prefill_v7 repack kernels with the clamped L2 prefetch (no default-mode or decode kernel changed). Raw JSON: `results/kimi_fast_v130_*.json`; protocols and full tables: [docs/notes/benchmarks-history.md](docs/notes/benchmarks-history.md). `0` new `KIMI_*` env vars (still `39`).

**Upgrade requirement:** `v1.3.0` bumps the `StartupDigest` wire magic from `KIMIV815` to `KIMIV816` and sets DSpark W6 bit 24 in `sched_ready`, so a mixed `v1.2.0` / `v1.3.0` cluster fails closed at the startup handshake. Upgrade all 6 ranks together. The on-disk NVMe prefix cache key stays `KIMIV807` when `--turbo` is off.

### End-to-End Results (6× DGX Spark, `4621a66`, compared with `v1.2.0` under the same protocol)

- **`speedbench quick`** (`30` prompts + `2` sentinels, `160` tok, thinking on, `effort=low`, `T=0`; [`kimi_fast_v130_quick.json`](results/kimi_fast_v130_quick.json), [`kimi_fast_v130_turbo_quick.json`](results/kimi_fast_v130_turbo_quick.json)):
  - Default: `29.47` median / `29.88` geomean tok/s (`v1.2.0`: `28.12` / `28.53`, `+4.8%` / `+4.7%`). `ALL` median step `95.69 → 89.50 ms` (`-6.19 ms`, lower on `30/30` prompts); tok/step `2.718 → 2.695`. Median TTFT `510.2 → 494.5 ms` (`-15.7 ms`).
  - `--turbo`: `35.23` / `35.23` tok/s (`v1.2.0 --turbo`, all-W4 and no EDV: `32.74` / `32.84`, `+7.6%` / `+7.3%`), `81.70 → 73.08 ms`/step, tok/step `2.695 → 2.586`. `+19.5%` median over the `v1.3.0` default. Median TTFT `537.5 → 547.1 ms` (`+9.6 ms`).
  - Both modes: `30/30` quality guard, `2/2` identical-text sentinels (throughput drift `0.692%` default, `-0.15%` `--turbo`; `v1.2.0`: `3.15%` / `0.253%`), `0` failed requests, `0/6` rank errors.
  - Output parity: `29/30` default output hashes are bit-identical to `v1.2.0` (`structured-05` differs in its reasoning; both hit the `160`-token cap). `30/30` hashes match the `aebd6c1` candidate run in both modes.
- **`probe_steady_state`** (`256` tok, no-think, `T=0`, `C=1..16`; [`kimi_fast_v130_steady_state.json`](results/kimi_fast_v130_steady_state.json), [`kimi_fast_v130_turbo_steady_state.json`](results/kimi_fast_v130_turbo_steady_state.json)):
  - Default steady-state aggregate `C=1/2/4/8/16`: `35.0 / 44.8 / 58.9 / 83.6 / 89.3` tok/s (`v1.2.0`: `32.8 / 45.0 / 57.2 / 81.9 / 85.4`; `+6.9 / -0.5 / +3.1 / +2.1 / +4.5%`). `C=1` median step `94.6 → 87.8 ms`; the median step is lower at every level.
  - `--turbo`: `39.9 / 45.9 / 64.7 / 81.9 / 83.4` tok/s (`v1.2.0 --turbo`: `32.9 / 40.6 / 60.6 / 84.2 / 83.1`). `C=1` median step `78.0 → 71.6 ms`. The `C=8` steady window holds only `3` batch steps with no full-`C` step (`ss_full_c_step_frac = 0`); its full-run aggregate fell `72.3 → 66.1 tok/s` (`-8.6%`). Median steps at `C=2` / `C=4` are longer (`109.3 → 111.8`, `123.3 → 140.0 ms`): Foveated-EDV only applies at `C=1`, and profile `2` streams W6 rather than W4 for `400` tensors.
- **`speedbench load`** (`60 s`/level, `256` tok, `C=1..16`, `block_tok_s`; [`kimi_fast_v130_load.json`](results/kimi_fast_v130_load.json), [`kimi_fast_v130_turbo_load.json`](results/kimi_fast_v130_turbo_load.json)):
  - Default: `28.13 / 34.47 / 46.37 / 60.77 / 61.98` (`v1.2.0`: `27.07 / 32.78 / 43.58 / 59.37 / 59.94`; `+3.9 / +5.2 / +6.4 / +2.4 / +3.4%`), `64/64` OK. Median TTFT is lower at `C=1/2/8/16` (`C=1` `505 → 498 ms`, `C=16` `12.98 → 12.46 s`) and higher at `C=4` (`1.99 → 2.16 s`).
  - `--turbo`: `32.43 / 32.19 / 46.01 / 60.55 / 56.84`, `62/62` OK, `C=1` median TTFT `538 ms`. There is no `v1.2.0 --turbo` load run to compare with.
- **`speedbench longctx`** (`4K..128K`, `reps=1`, default mode; [`kimi_fast_v130_longctx.json`](results/kimi_fast_v130_longctx.json)): cold prefill `874.9 / 879.9 / 848.7 / 866.0 / 854.2 / 809.4` tok/s, within `-0.8%` to `+0.1%` of `v1.2.0` at every size (`128K`: `812.0 → 809.4 tok/s`, `176.68 → 177.24 s`, `+0.3%`); cached TTFT `0.42–1.38 s` (`v1.2.0`: `0.59–1.36 s` at `8K..128K`; its `4K` cached turn missed the cache). Decode `step_ms` is lower in all six long-context decodes (cold `32K / 64K / 128K`: `130.4 → 129.8`, `133.2 → 132.4`, `140.3 → 132.8 ms`), but `128K` cold decode fell `23.6 → 20.0 tok/s` because tok/step fell `3.31 → 2.66`. Each run draws a random `salt_nonce`, so prompt text and decode trajectories differ between runs, and single-rep decode tok/s is not comparable across them.
- **Memory and boot** (live cluster logs of the `4621a66` runs, not the JSON files): post-boot MemAvailable `6.66–7.55 GiB`/node default (`v1.2.0`: `5.53–6.18`) and `8.12–9.07 GiB` `--turbo` (`v1.2.0 --turbo`: `8.30–9.06`), with `2M` KV and prefill replicas. Cluster start to healthy `20.8 s` default / `19.4 s` `--turbo`; Z2B recompression took `2.75 s` on rank 0 in the `aebd6c1` session (boot code unchanged since).

### Default Mode: Lossless (`0`-ULP, `KL = 0`)

- **Z2B-MXFP8 dense decode weights (`src/z2b_boot.cu`, `src/z2b_dense.cu`, `src/kernels_z2b_mxfp8.cu`, `src/z2b_mxfp8_codec.cpp`, `include/kimi_z2b_*.h`; no flag, no repack):** with `pack_v6` and without `--turbo`, boot re-encodes KDA `qkvg` + `f_a` + `b`, the fused MLA input projections (`q_a` + `kv_a` + `g_proj` + indexer `wk`), every `o_proj`, every TP6 MoE `up_proj` shard, the layer-0 dense `gate` + `up` pair and the `lm_head` shard as a lossless bit-plane encoding of the same MXFP8 bytes. Each blob is decoded once on the GPU and compared byte for byte with its source before it is registered; a tensor that would not shrink or fails verification stays MXFP8. `bench/test_z2b_engine_wire` (rank 2): `490` tensors (`1` kept MXFP8) in `2.64 s`, MemAvailable net `+681 MiB`; live rank-0 boot: `490` tensors, `6774.8 → 5947.7 MiB`. Every entry point (decode `M=1/6/16`, wide `24/48/64`, prefill GEMM / L1-direct / repack, CUDA-graph replay) is bit-identical to MXFP8.
  - Component speed (GB10, all layers in sequence): KDA + `o_proj` + `lm_head` `-1.8 / -2.2 / -2.5 ms` per decode step at `M=1/6/16` (rank 4); MLA input launch `141.5 → 125.5 µs`/layer at `M=6` (`-0.35..-0.38 ms`/step, rank 3); MoE `up_proj` + dense `gate` + `up` `-0.22..-0.31 ms`/step at `M=1/6`. Wide verification `-1.9 / -5.3 / -40.5 ms` per step at `24 / 48 / 64` rows (MoE `up_proj`: `+0.5 / -3.3 / -5.4 ms`). Prefill per 512-row chunk: `qkvg` `2020 → 1414 µs`, `up_proj` `157 → 108 µs`.
  - Kept MXFP8 because they measured no faster from Z2B: MoE `down_proj`, layer-0 dense `down`, MLA `q_b`, indexer `wq_b` and `weights_proj`.
  - Blobs live in `cudaMalloc` memory, which GB10 streams `8–16%` faster than HOST_NUMA VMM. `make z2b-spill-check`: `0` warnings, `0 B` stack / spills.
- **On-chip prefill rebuild of compressed weights (`include/kimi_l1_gemm_fused.cuh`, `src/kernels_z2b_mxfp8.cu`, `src/kernels_turbo_w4a8.cu`):** prefill never writes an MXFP8 copy of a Z2B (or `--turbo` W4 / W6) tensor to DRAM. Below `256` rows, `launch_mxfp8_prefill_gemm` and the prefill_v7 L1-direct GEMMs run a `128 x 64` GEMM tile whose warps rebuild the next `K = 64` weight panel into SMEM while the current one multiplies; at `256` rows and above the prefill_v7 repack decodes straight into the repacked layout. Both are bit-identical to the MXFP8 GEMMs. Weight-dependent prefill GEMMs of one chunk, replayed on rank 2 (cold L2), `v1.2.0 → aebd6c1 → 4621a66`: `101.5 → 152.6 → 95.5 ms` at `M = 115`, `612.2 → 674.4 → 613.7 ms` at `M = 4096` (`--turbo`: `122.3 → 144.6 → 122.4` and `653.8 → 658.0 → 618.7 ms`). The remaining L1-tile consumers still decode into a per-stream scratch (`64 MiB` Z2B, `z2b_l1_decode_bytes` 64-bit overflow-checked); the bridge no longer splits Z2B segment sets that exceed it, because the repack does not use it.
- **Draft-only `W6A8` DSpark layers (`dspark_tree/`, `src/engine_api.cu`):** the 5 draft layers' `q/k/v/o/gate/up/down` weights are requantized on-GPU at boot to MXFP6 `E2M3` (`6.25` bits/weight) and run on `kind::mxf8f6f4 .e4m3.e2m3` tensor cores. TP6-slice draft time `2,311 → 1,857 µs` (`-0.45 ms` per `C=1` step). The target verifies every draft token, so outputs are unchanged. Quantizer bit-exact and GEMV `0`-ULP against MXFP8 on the expanded weights; draft agreement stays inside the MXFP8 rounding noise floor. `W4A8` was measured and rejected (depth-1 top-1 agreement `27–39%` vs a `54–61%` noise floor).
- **DSpark TP6 head compaction (`src/engine_api.cu`, `src/kimi_loader.cpp`, `dspark_tree/`):** each rank keeps only its `w_fc` / `s_fc` rows plus the norms, confidence head and Markov matrices in one `361.8 MiB` arena and releases all `926.0 MiB` of `SEC_DSPARK` slabs: MemAvailable `+549.5 MiB`/rank on `rank2.kimi`. Drafts are bit-identical (`6/6` `C=1` trees, `16/16` batched); `dspark_tree_init` refuses a row-sliced `w_fc` without a sharded `fc_allgather_fn`.
- **SAM-Grace fixes and adaptive `C=1` verify horizon (`spec_boost_v7/spec_horizon.hpp`):** a draft-probability update re-derives `path_prob` for the node's pooled descendants, and the SAM acceptance EMA credits only accepted rows that SAM introduced (`sam_node_mask`, broadcast to all ranks). The verify budget keeps the `v1.2.0` rules and adds an early exit (trailing rows with survival `< 0.12`, down to `M=3`) and a path-gated deep extension (6th-row survival `>= 0.35`), both priced by launch shape. Only the set of verified draft rows changes. `test_spec_horizon_host` covers both. Its end-to-end effect is part of the numbers above; it was not measured in isolation.
- **Certified 64-token sub-page DSA pruning (`ctx_v6/`):** each 64-token sub-page stores an 8-bit box + ball certificate checked against the exact device decode; pruning uses `min(box, ball)` per head with FP32 rounding slack (`0/2048` diffs on every row in every regime). Metadata `49.3 MiB/rank` at `1M` sharded. Cold-L2 GB10 at `1M` sharded (`M = 1 / 6 / 8`): page-topic keys `551 / 756 / 885 → 211 / 342 / 392 µs`; temporal topic keys `0% → 87.6%` pruned, `825 / 3,138 / 3,956 → 199 / 369 / 415 µs`. Non-finite bound inputs are guarded and the bitonic sort order is total over `-inf` / NaN.

### `--turbo`: One Opt-In Lossy Speed Mode

- **Weight profile (compile time, `make EXTRA_CXXFLAGS=-DKIMI_TURBO_PROFILE=<n>`, default `2` = HYBRID):** KDA `qkvg` (`69` tensors) `W4A8`; the other `400` converted dense tensors and `lm_head` `W6A8` (MXFP6 `E2M3` on native `sm_121a` `kind::mxf8f6f4 .e4m3.e2m3`). W6 is about `10×` lower rel_L2 (`~100×` lower MSE) than W4 against MXFP8 ([docs/turbo-w6a8.md](docs/turbo-w6a8.md)). Live boot: `469` tensors, MXFP8 `7.03 GiB → W4 2.00 + W6 2.38 GiB` in `1.12 s`; `lm_head` W6A8 `145.9 MiB` (its MXFP8 copy is kept for the embedding and the DSpark draft head). Profile `0` reproduces the `v1.2.0` all-W4 mode, profile `1` is all-W6. The profile is part of the startup digest (`sched_ready` bits `22..23`) and the NVMe fingerprint when `--turbo` is on.
- **Foveated-EDV MoE (compile time, `KIMI_TURBO_EDV_MAX_U`, default `36`, `0` = off, else `31..255`):** in a `C=1` tree verify (`2..16` rows) each MoE layer streams at most `U` unique routed experts. Row 0 keeps its full top-16 and is bit-identical (`480/480` real-layer runs). Each draft row keeps its largest finite positive gate; the remaining union is ranked by `sum_r path_prob[r] * gate` (ties by expert id). Kept draft-row gates are rescaled as `(g / kept_sum) * orig_sum`; NaN / `±Inf` / negative gates count and are written as `0`. The filter runs inside the MoE dispatch kernel (no extra launch or collective, graph-safe); the default-mode dispatch SASS is unchanged. Component (`build/test_edv_moe`, `rank2.kimi`, `M=6`, synthetic routing `U ≈ 55.5`): cold-L2 MoE `277.3 → 195.3 µs`/layer at cap `36`. Draft rows are lossy (rel_L2 vs full top-16 at cap `32`: `0.16` row 1, `0.50–0.71` rows 2..5). EDV was not benchmarked end-to-end on its own; the `--turbo` numbers above include it.
- **Prefix-cache provenance isolation:** once an EDV-armed `C=1` verify commits a draft row (`n_acc > 1`), `sched_v7_seq_disable_prefix_publish` marks the sequence before the commit; none of its later KV pages or KDA checkpoints are registered in the RAM radix cache or spilled to NVMe. A straddling commit whose first slice is row 0 only still registers that block. The mark persists across `C=1` / `C>1` transitions and clears only when the sequence slot is released.
- Draft-only `W6A8` DSpark layers and the `w_fc` head compaction apply in both modes.

### Hardening

- **Pinned H2D fence (`src/engine_state.h`):** `upload_step_state_on` fences whatever it queued from the pinned buffers (`d_state` and the optional `path_prob`) through one path, on success and failure: event record, else stream drain. If both fail, the fence stays pending on that stream and `wait_h2d_pinned()` fails closed until the stream drains, so a retry cannot overwrite a pinned buffer that a DMA is still reading. Every `mark_h2d_pinned` caller gets the same fallback.
- **`KIMI_TURBO_EDV_MAX_U` validation (`src/turbo_boot.cu`):** the macro is bound once, parenthesized, as a `constexpr`; `static_assert`s reject non-integer or `bool` values and anything outside `0` or `31..255` with signed comparisons (`1&255`, `31.5`, `-1`, `true`, `30` and `256` fail to compile).
- **`test_sched_v7` Test 7:** besides the tainted / control / released cases, it now covers (a) a sequence marked before its first block crossing the `256`-token prefill and `512`-token decode boundaries with publication requested (`0` blocks, `0` KV pages, `0` KDA checkpoints); (b) a root-only commit onto the `512` boundary that registers its block, the mark set before the next draft-row commit, and a later `768` boundary that publishes nothing while the earlier blocks stay matchable with their KDA checkpoint; (c) the mark held across `C=1 → C=2` batched `→ C=1` (control `4/4` blocks, marked `2/4`) and cleared only by release and re-allocation of the same slot. Removing the publish gate fails all three.
- **Compressed-weight prefill paths (`src/kernels_turbo_w4a8.cu`, `src/z2b_dense.cu`, `prefill_v7/dense_mxfp8_v7.cu`, `src/kimi_prefill_v7_bridge.cu`):** the `--turbo` W4 / W6 B producer clamps its L2 prefetch hints (prologue and `p + 4`) to the row tile's `K / 64` panels, so no hint addresses past the tensor end for small `K` or the last row tile. `launch_repack_mxfp8_v7` rejects a weight, repacked-weight or scale pointer that is not 16 B aligned before any `uint4` access, as the multi-segment and Z2B repacks do; the turbo repack hook checks its destination too. The Z2B and turbo prefill GEMM / repack hooks latch a bad registered key, rejected arguments or a failed launch (`latch_launch_error`) before they return failure. The bridge's `try_repack_single` now separates a stage that cannot hold the tensor (materialized fallback, as before) from a failed repack (the prefill fails at once instead of falling back). Activation scales that are only byte-aligned no longer fail the fused GEMMs: the hooks decline and the caller's scratch / expansion path runs, as before `4621a66`. The `prefill_v7` cases in `bench/test_turbo_w6a8` build only with `KIMI_HAS_PREFILL_V7`; new tests cover the byte-aligned fallback (W6 / W4 and Z2B) and the misaligned-destination rejection.
- **Other fixes:** startup wire magic `KIMIV816` (NVMe cache key stays `KIMIV807`); fatal Z2B `lm_head` CUDA errors and prefill `lm_head` launch failures fail closed; codec workers are joined on exceptions; `StartupDigest.sched_ready` bit 24 rejects a mixed MXFP8 / W6A8 DSpark cluster; VMM slab handles are cleared only after `cuMemRelease` succeeds.

### Verification

- One GB10 node (`sm_121a`): `build/libkimi_fast.so` rebuilt with `0` warnings and `0 B` spills; `make z2b-spill-check` PASS; `REQUIRE_TAIL_PAGES=1 make test-unit` PASS (all suites, including Test 7 above; `front` runs on macOS); `build/test_z2b_engine_wire --rank 2` PASS (every entry point bit-identical to MXFP8, including the fused prefill GEMM, repack and byte-aligned-scale cases); `build/test_turbo_w6a8` PASS; `comm_v5/test_comm_v5` `15/15`. `cuobjdump -sass`: the measured `4621a66` library and a rebuild of `4621a66` match on all `442` device functions.
- macOS: `cargo test --locked` in `front/` `51/51`; `scripts/ci_guard.py --strict --check-docs` PASS; `39` `KIMI_*` env vars, all documented.

## v1.2.0 (2026-12-08)

Major exact-BF16-KV throughput, prefill, concurrency, drafter, opt-in `--turbo`, and serving release (`0` new `KIMI_*` env vars — still `39`, exact speculative verification against the same-engine reference path, `0` build warnings / `0 B` register spills on `sm_121a`, `15/15` `comm_v5` tests, `15/15` `REQUIRE_TAIL_PAGES=1 make test-unit` checks including `build/test_turbo_nvfp4` and 2M/2.5M 64-bit KV tail pages, `51/51` Rust frontend tests, `0/6` rank errors across the full official 6× Spark gate):

### Prefill Acceleration (`+16.9%` to `+22.8%` across `4K..128K`)
- **Lossless wire cuts (`prefill_v7/`, `comm_v5/`):** `SHARED_DIRECT_ROW_OWNER` and `DSA_OWNER_MERGE` remove unnecessary cross-rank traffic at `0 B` extra RAM.
- **Boot-gathered prefill-only `shared_k2` + `w_router` replicas (`src/kimi_prefill_v7_replica.cu`):** Each rank all-gathers peer shards once at boot (`+3.30 GiB`/rank; lockstep fallback when `MemAvailable` margin < `2 GiB`), eliminating the shared FFN FP32 reduce-scatter and BF16 MLP-norm all-gather bit-identically.
- **Fused `POSTWHT_Finalize + ReduceScatter` pack & L2 discard (`prefill_v7/`, `comm_v5/`):** Per-pass `16 MiB` L2-resident zeroing, direct Q14.17 → scatter staging finalization with `discard.global.L2`, and `{8, 8, 8, 4}` output-block scheduling.
- **Official `speedbench longctx` (`results/kimi_fast_v120_longctx.json`):** `4K` **`877.2 tok/s`** (`4.41 s`, `+16.9%`), `8K` **`879.4 tok/s`** (`9.31 s`, `+17.5%`, `0.81 s` cached), `16K` **`851.7 tok/s`** (`21.17 s`, `+17.4%`, `0.64 s` cached), `32K` **`869.3 tok/s`** (`41.30 s`, `+21.4%`, **`0.59 s`** cached), `64K` **`861.0 tok/s`** (`83.26 s`, `+22.8%`, `1.36 s` cached), **`128K` `812.0 tok/s`** (`143,460` tok in **`176.68 s`**, **`+22.7%`** vs `v1.1.0` and **`3.56×`** vs `v1.0.0`, **`1.02 s`** cached TTFT, `24.7 tok/s` cached decode).

### Multi-Stream Concurrency (`+19.9%` to `+32.0%` Steady-State, `C=16` Load) & Wide Verification
- **Log-structured Tree-KDA, `SCHED_PAGE_REPL_BIT` local MLA, and `w_fc`/`ev_join` overlap (`sched_v7/`, `src/engine_batch.cu`):** Reclaims `+857 MiB`/rank from KDA slab pooling, skips cross-rank MLA merges when all pages are replicated, and overlaps drafter tap projection with target sync.
- **Expert-affinity draft waterfill & `C=2` 5+5 balance (`src/engine_batch.cu`):** Keeps `C=2..8` within the graphed `B <= 16` decode path while maximizing shared-expert reuse across streams.
- **Wide verification (`B = 17..64`) single weight-read & wide collectives (`src/kernels_dense_fp8.cu`, `src/kernels_moe_trellis.cu`, `src/engine_batch.cu`, `comm_v5/`):** At `17..64` rows, dense projections, `lm_head`, and shared expert read weights once per layer, while each routed expert streams once per group of up to 8 picking rows (`test_wide_single_read` bit-exact), and wide down/router/up all-gathers plus BF16 add-residual all-reduces eliminate `278` (`B=32`), `556` (`B=48`), and `740` (`B=64`) collective barriers/step. Enables `C=9..16` at 3 rows/stream (`B <= 48`) and `C=1` wide copy (`B = 17..64`, **`81.31 tok/s`** live verbatim copy).
- **Official `speedbench load` (`results/kimi_fast_v120_load.json`, `60 s`/level, `max_tokens=256`, `62/62` OK, `0` failed; `block_tok_s`, windowed `aggregate_tok_s` is `null`; not directly percentage-comparable to `v1.1.0`'s `45 s`/`160`-tok run because longer outputs raise `block_tok_s` on their own):** `C=1` `27.07` (`28.6` geo), `C=2` **`32.78 tok/s`** (TTFT `1.80 s`), `C=4` **`43.58 tok/s`** (per-stream geo `12.6`, TTFT `1.99 s`), **`C=8` `59.37 tok/s`** (per-stream geo `8.6`), **`C=16` `59.94 tok/s`** (`19/19` OK).
- **Steady-state concurrent decode (`results/kimi_fast_v120_steady_state.json`, `probe_steady_state`, `256` tok, `T=0`, no-think — same protocol as `v1.1.0`):** `C=1` **`32.8`** steady (`33.3` full, `med 94.6 ms`, `p10 90.7 ms`), **`C=2` `45.0 tok/s`** (`+30.5%`), **`C=4` `57.2 tok/s`** (`+19.9%`), **`C=8` `81.9 tok/s`** (`+32.0%`), **`C=16` `85.4 tok/s`** (`72.6` full, `396.0 ms`/step, `33.8 tok/step`).

### Decode Kernels, Sign Factoring & Drafter Boosters
- **Decode MoE Pre-WHT FC1 / Post-WHT Down (`src/moe_decode_wht.cu`, `src/kernels_moe_trellis.cu`, `comm_v5/`):** Factors `WHT128` and sign-invariant `3584`-wide `gate_su`/`up_su`/`down_sv` vectors out of all 896 decode MoE experts using a compact `192 B`/expert magnitude side table (`15.39 MiB`/rank, bitwise fail-closed verified on `92/92` layers; `test_decode_moe_wht <= 7.6e-5` on real weights; `comm_v5` Test 15 `0`-byte diff up to `M=16`, routed AR+norm+quant fused up to `M=12`).
- **1-Wave 48-CTA Tree-DFS KDA & `M <= 6` 7-CTA Cluster AttnRes (`include/kimi_kda_tree_dfs.cuh`, `src/kernels_attnres_router.cu`):** Bit-identical to prior kernels with fail-closed AttnRes launch error latching.
- **Draft-side acceleration (`dspark_tree/`, `spec_boost_v7/`, `src/engine_api.cu`):** `C=1` cached DSpark CUDA graph replay without host vote, draft-only INT4 `lm_head` (`1.84–1.96×`, `0 B` spills), dynamic budget `B=12` (`cap=10,12`), **Coupled Gumbel-Max `T > 0` drafting** inside the draft graph (exact same-target verifier contract; live `T=0.7` `22.4–25.3 tok/s`, `EXACT_MATCH=True` on identical seed), and **identifier-agnostic Skeleton SAM** (`36.12 tok/s` live code rename; online RLS kept as a tested library in `draft_rls.cpp` and unwired after live short-prose A/B).
- **Official `speedbench quick` (`results/kimi_fast_v120_quick.json`, `30/30` guard PASS, `2/2` identical sentinels, `3.15%` sentinel drift):** Overall `ALL` median/geomean is `28.12 / 28.53 tok/s` (flat vs `v1.1.0`'s `28.28 / 28.81`): median step latency dropped `-1.71 ms` (`97.40 → 95.69 ms`, faster on `25/30` prompts), while `T=0` reasoning trajectories shifted under legitimate FP32 reduction-order updates (`2.789 → 2.718` tok/step). Individual 4–6 prompt categories moved in both directions (`code` `28.79`, `structured` `32.55`, `agentic` `33.17`, `prose` `27.85`, `longctx` `24.76`) and are not resolvable given the small sample sizes and `3.15%` sentinel drift.

### Opt-In `--turbo` Blackwell TC `W4A8` Mode (Default OFF, Lossy)
- **Native Blackwell `sm_121a` `W4A8` dense decode weights (`include/kimi_turbo.cuh`, `src/kernels_turbo_w4a8.cu`, `src/turbo_boot.cu`, `front/`):** Opt-in via `kimi-serve --turbo` through the versioned `kimi_fast_init_v2` ABI (legacy `kimi_fast_init` and default OFF runs are untouched; zero new `KIMI_*` env vars; `StartupDigest` bit 15 and NVMe prefix-cache fingerprint carry the setting; one `--turbo` engine per process, claimed before weight loading). At boot, 469 dense decode tensors (`7.03 GiB → 3.62 GiB`, `4.25` bpw `E2M1` + `UE8M0`/32) are requantized on-GPU in `0.93 s` and `7.48 GiB` of `SEC_DENSE` VMM slabs are released and re-backed by a read-only zero page (**`+3.3 GiB` free RAM/Spark**, `8.30–9.06 GiB` free post-boot with `2M` KV + prefill replicas). `lm_head`, routed/shared MoE experts, and small KDA/DSA projections remain at full precision; zero disk repack required. Runs via `mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0` against unchanged MXFP8 activations (`kda_qkvg` `1.94×`, `o_proj` `1.80×`, MoE `down/up` `1.5–1.7×` cold-L2 on GB10; `0` warnings, `0 B` spills).
- **Live 6× Spark `--turbo` verification (`results/kimi_fast_v120_turbo_quick.json`, `0/6` rank errors):**
  - `speedbench quick + quality-guard`: **`32.74` median / `32.84` geomean tok/s** (**`+16.4%`** over default `v1.2.0`), **`81.70 ms`/step** (`-14.0 ms`), `prose 31.33`, `code 34.69`, `structured 34.48` (peak `51.2`), `agentic 34.89`, `multilingual 32.32`, `longctx 27.63`; **`30/30` quality guard PASS**, **`2/2` identical sentinels (`0.253%` drift)**.
  - Steady-state (`results/kimi_fast_v120_turbo_steady_state.json`, `probe_steady_state`, `256` tok, no-think): `C=1` `78.0 ms`/step (`p10 73.8 ms`, `32.9 tok/s`), `C=4` **`60.6 tok/s`** (`123.3 ms`/step), `C=8` **`84.2 tok/s`** (`159.4 ms`/step).

### Frontend, 64-Bit Hardening & Stability
- **Frontend (`front/`, `51/51` tests PASS):** Added `GET /health_generate` end-to-end 1-token liveness probe (live `200`, `477 ms`), incremental SSE `tool_calls.arguments` streaming with exact non-streaming parity, wide batch step FFI (`kimi_fast_batch_step_wide`), and opt-in `--turbo` via `kimi_fast_init_v2` (including 3 mock-FFI ABI compatibility tests).
- **64-bit KV & prefill indexing (`sched_v7/`, `ctx_v6/`, `prefill_v7/`):** Fixed 64-bit byte-offset paths and verified `2M` (`>= 2^32` MLA elem offset) and `2.5M` (`>= 2^31` DSA byte offset) tail-page GPU tests with `0` stray writes (`REQUIRE_TAIL_PAGES=1 make test-unit`).
- **Fail-closed TP6 OOM & scheduler hardening (`sched_v7/batch_sched.cpp`, `src/engine_batch.cu`, `src/engine_api.cu`):** Pre-reserves decode `seq.tokens`, `seq.kv_pages`, and `m.all_tokens` (2× geometric growth) before forward, stack-allocates `CommitPlan` and `reserved_pages`, preserves `SCHED_ERR_OOM` across `sched_v7_abandon_batch`, and faults comm in both leader and follower exception handlers.
- **Wire handshake & cleanup:** Bumped cross-rank startup digest magic to **`KIMIV815`** while preserving persistent NVMe L2 prefix cache compatibility at **`KIMIV807`**. Enforced 3-tier verification (`make test-unit` / `ci_guard --strict --check-docs`, all modified functions `<= 300` lines).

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
