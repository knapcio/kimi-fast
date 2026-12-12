# Benchmarks

The release runs use the same cluster and target weights. The drafter and the steady-state protocol are noted with each
release.

| | |
|---|---|
| **Cluster** | 6× NVIDIA DGX Spark (Blackwell GB10, `sm_121a`), dual-rail 200G ConnectX-7 RoCE via MikroTik CRS812 |
| **Weights** | `kindlingai/Kimi-K3.1-Pro-exlr8-k1p5` + `firecrab-io/Kimi-K3.1-Pro-DSpark-exlr8-k1p5` (`v1.6.0`, `v1.5.2` and `v1.5.1`) or `Inferact/Kimi-K3.1-Pro-DSpark` (`v1.5.0` and earlier) |
| **Tools** | [`knapcio/speedbench`](https://github.com/knapcio/speedbench) `0.3.0` (commit `e95a638`), [`scripts/probe_steady_state.py`](../scripts/probe_steady_state.py), and [`kindlingai/realmark`](https://github.com/kindlingai/realmark) (`ripal-v19`, commit `957f600`; see [realmark.md](realmark.md)) |
| **Versions** | **`kimi-fast v1.6.0`**, measured on the release build **`23f770d`**, with the release candidate **`b3254c3`** and **`af23458`** where noted (one `libkimi_fast.so` built with a plain `make` and one `kimi-serve` on all 6 nodes, sha256 checked before every boot; image input with `vision.kimi` on rank 0). **`v1.5.2`** was measured on its final release code and **`v1.5.1`** on commit **`9527655`** (same procedure) |
| **`v1.5.0` columns** | In the `v1.5.1` tables: the previous build (`v1.5.0`), measured on `2026-12-10` in the `v1.5.1` release pass. In sections 1 to 4: the archived `results/kimi_fast_v150_*.json` (commit `33ae757`) |
| **Serving profile** | `1M` native context / `2M` exact 6-way sharded BF16 KV (`--max-model-len 1048576 --kv-cache-tokens 2097152 --max-batch-rows 4096 --spec-len 8`), `pack_v6` `O_DIRECT` VMM boot, the reference environment of [running.md, sections 12 to 14](running.md#12-reference-environment), zero `KIMI_*` overrides |
| **`v1.4.0` columns** | From the archived `results/kimi_fast_v140_*.json` (commit `362bee1`) |

## `v1.6.1` (2026-12-12)

A patch release for `--turbo` tool calls ([CHANGELOG](../CHANGELOG.md#v161-2026-12-12)). Its default-mode device
code is identical to `v1.6.0` (`543` of `548` kernels unchanged; the other `5` run only with `--turbo`), so the
default-mode numbers below apply to it. With `--turbo` and thinking disabled, an independent tool-call probe at `T=0`
gave `5/5` and `5/5` on the two reproducer requests (`v1.6.0`: `0/5` and `0/5`), `8/8` on the `8`-call set over
HTTP and SSE (`7/8`) and `64/64` on a deliberately hard `64`-request set (`56/64`).

## At a glance (`v1.6.0`)

Release build `23f770d`; rows marked `b3254c3` (release candidate) or `af23458` come from earlier builds of the same
release (see the method notes).

| | Default | `--turbo` *(lossy)* |
|---|---:|---:|
| One stream, `speedbench quick` median / geomean | **35.16 / 35.98 tok/s** (`v1.5.2`: `35.14 / 35.82`) | **45.70 / 45.52 tok/s** (`v1.5.2`: `43.58 / 44.29`) |
| First token, median | **486.5 ms** | **498.7 ms** |
| RealMark lane 1 (`16` agentic tasks) | **`979.1`, `36.3 tok/s`, `468.5 s`, `16/16`** (`v1.5.2`: `948.2`, `34.3`, `487.3 s`) | **`991.5`, `42.1 tok/s`, `461.3 s`, `16/16`** |
| `speedbench load` total `C=1 / C=16` | **32.5 / 74.1 tok/s** (`v1.5.2`: `32.7 / 72.6`) | **`C=16`: 88.3 tok/s** (`b3254c3`; `v1.5.2`: `83.0`) |
| `speedbench load` first token `C=16`, median | **3.40 s** (`v1.5.2`: `3.77 s`) | not reported |
| One-stream step at `2.3K` / `32K` / `128K` context (`b3254c3`) | **78.7 / 81.8 / 87.1 ms** (`v1.5.2`: `78.2 / 85.2 / 86.8`) | not run |
| Cold prefill at `32K` | **936.7 tok/s** (`v1.5.2`: `917.2`) | **954.2 tok/s** (`b3254c3`; `v1.5.2`: `936.2 / 937.0`) |
| Needle retrieval (`5` needles) | not run | **`5/5` at `31.9K`, `5/5` at `126.9K`** (`23f770d`) |
| Copy task, one stream | **103.2 / 108.2 tok/s** | not run |
| Image probes (synthetic, known answers) | **all correct** (`8/8` on `b3254c3`) | not run |
| Quality guard | **30/30** | **30/30** |
| Free memory after boot (`MemAvailable`), rank 0 / ranks 1–5 | **5,030 MiB** with the image tower / up to **7,061 MiB** | `b3254c3`: `4,292` / `6,325–6,572 MiB` |

## Method notes (`v1.6.0`)

- **Builds.** Three builds of `v1.6.0` were measured, each one `libkimi_fast.so` from a plain `make` with `vision.kimi`
  next to the rank-0 pack:
  - `b3254c3`, the release candidate, ran the full release suite (next item).
  - `af23458` adds the lazy image-tower working buffers and the `512 MiB` decoded-image cap. A confirmation pass ran
    `speedbench quick` in both modes, the same-boot repeat, cold prefill at `32K`, RealMark lane 1 in both modes, the
    image probes and free memory after boot.
  - `23f770d`, the release build, adds adaptive wide-copy bets, a host-side change: all `548` kernels are identical to
    those of `af23458`. Its confirmation pass ran `speedbench quick` with the guard and two more `quick` runs (same-boot
    repeat), the follow-up workload, RealMark lane 1 in default mode, `speedbench load`, the copy task at `1`, `2` and
    `4` streams, cold prefill at `32K`, the burst test, the image probes and free memory after boot; in `--turbo`,
    `quick` with the guard, RealMark lane 1 and needle retrieval.

  The tables give the release build wherever it was measured. The step sweep, cold prefill at `14K–58K` tokens,
  `--turbo` cold prefill and `--turbo` load come from `b3254c3`.
- **Candidate suite.** One default-mode boot of `b3254c3` ran two `speedbench quick` runs for the same-boot repeat, a
  third with the quality guard, the follow-up workload, the step sweep, cold prefill at `32K` and at four other lengths,
  RealMark lane 1, `speedbench load`, the copy task, the burst test and the image probes. A `--turbo` boot ran `quick`
  with the guard, cold prefill at `32K`, RealMark lane 1, the needle test at `32K` and `128K` and `speedbench load`.
  The steady-state probe was not run on any build.
- **`v1.5.2` columns.** The `v1.5.2` release runs of the same morning (same cluster, harness and GPU clock cap), and a
  second `v1.5.2` boot in the afternoon, just before the `v1.6.0` boots: `speedbench quick` `35.38 tok/s`, step sweep
  `77.9 / 80.2 / 83.5 / 85.1 / 87.8 ms` at `2.3K / 6.5K / 16K / 32K / 64K`. The two `v1.5.2` boots bracket the
  boot-to-boot spread of the step times (`0.1–1.5 ms`).
- **Cold prefill at other lengths.** Cold prompts of `13.8K`, `18K`, `53.9K` and `57.9K` tokens were run on
  `b3254c3` and on a build equivalent to `v1.5.2` with the same harness.
- **Load.** One `speedbench load` run per build, as in `v1.5.2` (see the [`v1.5.1` method notes](#method-notes-v151)
  on its run-to-run spread). The `--turbo` load file holds all five levels; this page quotes `16` streams.
- **`--turbo` expert-pruning study.** Development builds, each with one setting of the draft-row expert share, ran
  RealMark lane 1 and the quality check in `--turbo` with the special-token guard on. The `off` row is the
  `v1.5.2 --turbo` release run; the last row also gives the `b3254c3` and `af23458` runs.
- **Image probes.** Synthetic images whose answers are known (random characters, colours, word positions, a digit
  grid, two images in one request, a text-only control), a three-turn conversation about one image, and a JPEG with
  an EXIF orientation tag. Real-world photographs were not part of it.

## `v1.6.0` results

### Against `v1.5.2`

Release build `23f770d` unless the row names another build.

| | `v1.5.2` | **`v1.6.0`** | Diff |
|---|---:|---:|---:|
| `speedbench quick` median / geomean, default | 35.14 / 35.82 | **35.16 / 35.98** | `+0.1%` / `+0.4%` |
| `speedbench quick` first token, median, default | 490.4 ms | **486.5 ms** | `-0.8%` |
| `speedbench quick` median / geomean, `--turbo` | 43.58 / 44.29 | **45.70 / 45.52** | `+4.9%` / `+2.8%` |
| `speedbench quick` first token, median, `--turbo` | 501.6 ms | **498.7 ms** | `-0.6%` |
| RealMark lane 1 score | 948.2 | **979.1** | `+3.3%` |
| RealMark lane 1 decode | 34.3 tok/s | **36.3 tok/s** | `+5.8%` |
| RealMark lane 1 wall time | 487.3 s | **468.5 s** | `-3.9%` |
| RealMark lane 1 tasks done | 16/16 | **16/16** | |
| RealMark lane 1, `--turbo`, score / decode / wall time | 972.9 / 41.1 tok/s / 472.2 s | **991.5 / 42.1 tok/s / 461.3 s** | `+1.9%` / `+2.4%` / `-2.3%` |
| One-stream step at `2.3K` context (`b3254c3`) | 78.2 ms | **78.7 ms** | `+0.5 ms` |
| One-stream step at `6.5K` context (`b3254c3`) | 80.1 ms | **80.4 ms** | `+0.3 ms` |
| One-stream step at `16K` context (`b3254c3`) | 83.7 ms | **83.7 ms** | `0.0 ms` |
| One-stream step at `32K` context (`b3254c3`) | 85.2 ms | **81.8 ms** | `-3.4 ms` |
| One-stream step at `64K` context (`b3254c3`) | 86.3 ms | **86.6 ms** | `+0.3 ms` |
| One-stream step at `128K` context (`b3254c3`) | 86.8 ms | **87.1 ms** | `+0.3 ms` |
| Tokens per step in the step sweep (`2.3K / 6.5K / 16K / 32K / 64K / 128K`, `b3254c3`) | 2.161 / 2.237 / 2.297 / 2.143 / 2.143 / 1.889 | **the same** | |
| Cold prefill at `32K` (`36,024` prompt tokens) | 917.2 tok/s | **936.7 tok/s** | `+2.1%` |
| Cold prefill at `32K`, `--turbo` (`b3254c3`) | 936.2 / 937.0 tok/s | **954.2 tok/s** | `+1.9%` |
| `speedbench load` total at `16` streams, `--turbo` (`b3254c3`) | 83.0 tok/s | **88.3 tok/s** | `+6.4%` |
| Needle retrieval, `--turbo` (`5` needles at `31.9K` / `126.9K`, `23f770d`) | not reported | **5/5 / 5/5** | |
| Copy task, `1` stream (two runs) | 105.2 / 105.8 tok/s | **103.2 / 108.2 tok/s** | |
| Copy task, `2` streams | 85.7 / 83.2 tok/s | **85.7 / 85.9 tok/s** | |
| Copy task, `4` streams | 80.5 / 76.5 tok/s | **79.9 / 80.4 tok/s** | |
| Same-boot repeat of `quick` (`T=0`), identical outputs | 30/30 | **30/30** (all three builds) | |
| `quick` outputs identical to `af23458` (no wide-copy bets) | | **30/30** | |
| Follow-up workload, requests completed (`28`) | 28/28 | **28/28** | |
| Long stream with bursts of short requests | PASS | **PASS** | |

- **RealMark, default mode.** The gain comes from adaptive wide-copy bets. `af23458`, the same build without them,
  scored `952.9` points at `34.2 tok/s` in `484.4 s`, and `b3254c3` `950.8` / `34.1` / `485.7 s`. A paired run on the
  feature branch before integration gave `943.3` / `33.8 tok/s` / `490.5 s` without and `990.1` / `35.8 tok/s` /
  `462.1 s` with them. One run per build.
- **Earlier builds of `v1.6.0`.** `speedbench quick` medians: `af23458` `35.43` (`--turbo` `45.56`), `b3254c3`
  `34.90–35.05` over three runs (`--turbo` `44.73`). Cold prefill at `32K`: `941.0` and `936.9 tok/s`.

`speedbench load`, default mode, `60 s` per level (no request failed in either build):

| Streams | `v1.5.2` total | **`v1.6.0` total** | Diff | `v1.5.2` first token | **`v1.6.0` first token** | Diff |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 32.7 tok/s | **32.5 tok/s** | `-0.4%` | 0.48 s | **0.48 s** | `+0%` |
| 2 | 38.7 tok/s | **38.8 tok/s** | `+0.3%` | 1.18 s | **1.24 s** | `+5%` |
| 4 | 53.4 tok/s | **52.9 tok/s** | `-1.0%` | 1.32 s | **1.20 s** | `-9%` |
| 8 | 68.4 tok/s | **67.5 tok/s** | `-1.4%` | 2.34 s | **2.36 s** | `+1%` |
| 16 | 72.6 tok/s | **74.1 tok/s** | `+2.0%` | 3.77 s | **3.40 s** | `-10%` |

The differences are within the spread of single load runs of one build. The median first token at `16` streams moves
between runs for a reason of its own: in every version the per-request first-token times fall into two clusters,
about `3.3 s` and `8.8 s`, and the median lands in one cluster or between them depending on how many requests complete
in the `60 s` window. The release build completed `28` and measured `3.40 s`; `b3254c3` completed `26` and measured
`6.11 s`. This is a property of the metric on this workload, not a change in the engine.

Cold prefill at the DSA thresholds (default mode, `b3254c3`, one cold prompt each):

| Prompt tokens | `13.8K` | `18K` | `53.9K` | `57.9K` |
|---|---:|---:|---:|---:|
| Build equivalent to `v1.5.2` | 898.5 tok/s | 897.0 tok/s | 901.0 tok/s | 899.0 tok/s |
| **`v1.6.0`** (`b3254c3`) | **927.1 tok/s** | **934.6 tok/s** | **920.1 tok/s** | **916.7 tok/s** |
| Diff | `+3.2%` | `+4.2%` | `+2.1%` | `+2.0%` |

`speedbench quick` per category (median tok/s; `30` prompts + `2` sentinels, `160` tok, thinking on, `T=0`; release
build). The `v1.5.2` default column is its archived second boot (`35.01` overall).

| Category | Prompts | `v1.5.2` | **`v1.6.0`** | Diff | `v1.5.2 --turbo` | **`v1.6.0 --turbo`** | Diff |
|---|---:|---:|---:|---:|---:|---:|---:|
| Prose | 8 | 33.27 | **33.89** | `+1.9%` | 40.45 | **43.39** | `+7.3%` |
| Code | 6 | 36.36 | **36.41** | `+0.1%` | 47.00 | **46.82** | `-0.4%` |
| Structured | 4 | 44.17 | **44.02** | `-0.3%` | 47.58 | **52.19** | `+9.7%` |
| Agentic | 4 | 38.00 | **38.45** | `+1.2%` | 48.51 | **46.30** | `-4.6%` |
| Multilingual | 4 | 34.48 | **34.99** | `+1.5%` | 39.24 | **39.54** | `+0.8%` |
| Long context | 4 | 32.04 | **31.96** | `-0.2%` | 40.46 | **40.77** | `+0.8%` |
| **Overall** | **30** | **35.01** | **35.16** | **`+0.4%`** | **43.58** | **45.70** | **`+4.9%`** |

- First token, median (all / long context): default `486.5 / 635.8 ms`, `--turbo` `498.7 / 633.4 ms`. Quality guard
  `30/30` and `2/2` identical-text sentinels in both modes.
- **Default mode.** Tokens per step are the same as in `v1.5.2` (`2.72`), and the median step is `78.26 ms` against
  `78.21` in the archived `v1.5.2` file. Two more release-build runs in the same boot gave `35.29` and `35.44 tok/s`.
  Whether `v1.6.0` default outputs equal `v1.5.2`'s was not checked.
- **`--turbo`.** The median step fell from `61.61` to `58.30 ms` and tokens per step from `2.698` to `2.672`, as
  expected when draft rows read fewer experts and are accepted slightly less often. Single `--turbo` `quick` runs
  vary by about `±3%`, so the category differences are one run each.

`--turbo` draft-row expert pruning, RealMark lane 1, special-token guard on (one run per row unless noted):

| Draft-row share kept | Points | Wall time | Quality check (`30`) |
|---|---:|---:|---:|
| Off (`v1.5.2 --turbo`) | 972.9 | 472.2 s | 30/30 |
| Fixed `80%` | 971.4 | 473.1 s | 30/30 (`29/30` without the guard) |
| Fixed `75%` (two runs) | 979.6 / 978.7 | 468.2 / 468.8 s | 30/30 |
| Fixed `70%` | 981.7 | 467.0 s | 30/30 |
| Fixed `60%` | 982.0 | 466.8 s | 30/30 |
| **Adaptive** (`v1.6.0` default) | **993.5** (`b3254c3`: 992.1; `af23458`: 985.3) | **460.2 s** (460.9 s; 464.9 s) | **30/30** |

Image input (default mode, `vision.kimi` on rank 0; first measured on `b3254c3`):

| Check | Result |
|---|---|
| Synthetic probes with known answers | `8/8` correct (`72` random characters read exactly, text on a transparent background, colours, word positions in a landscape and a portrait image, a `3x3` digit grid, two images in one request, a text-only control) |
| Three-turn conversation about one image | correct on every turn; turn 3 took `1,024` of `1,070` prompt tokens from the prefix cache and answered in `1.2 s` (`2.8 s` uncached), same answer on repeat |
| Same text, different image | no cache hit |
| JPEG with an EXIF orientation tag | read the right way up |
| Four image requests at once | `8.9 s` in total (`11.2 s` while an image request held the whole engine) |
| Response time | `1.3–1.7 s` for small images; `5.4–5.6 s` for `1920x1080` (`2,729` prompt tokens) |

- **Later builds.** `af23458` repeated the probes with the same results (including four concurrent requests in
  `8.9 s`). The release build repeated character reading, two images, the three-turn conversation (`1,024` of `1,070`
  tokens cached) and the JPEG, all correct.
- **Memory.** Rank 0 had `5,030 MiB` free after boot with the image tower loaded on the release build (`af23458`:
  `4,786 MiB`; `v1.5.2`: `5.8–6.6 GiB`), and ranks 1–5 up to `7,061 MiB`. `b3254c3`, which allocated the tower's
  working buffers at boot, gave `4,120 MiB` in its release pass and `4,745–5,336 MiB` in other boots, depending on
  system state.
- Raw JSON (release build `23f770d` unless noted):
  [`kimi_fast_v160_quick.json`](../results/kimi_fast_v160_quick.json),
  [`kimi_fast_v160_turbo_quick.json`](../results/kimi_fast_v160_turbo_quick.json),
  [`kimi_fast_v160_load.json`](../results/kimi_fast_v160_load.json),
  [`kimi_fast_v160_longctx.json`](../results/kimi_fast_v160_longctx.json) (cold and cached `32K`),
  [`kimi_fast_v160_turbo_longctx.json`](../results/kimi_fast_v160_turbo_longctx.json) (cold and cached `32K`,
  `--turbo`, `b3254c3`), [`kimi_fast_v160_turbo_load.json`](../results/kimi_fast_v160_turbo_load.json) (`b3254c3`).

## At a glance (`v1.5.2`)

| | Default | `--turbo` *(lossy)* |
|---|---:|---:|
| One stream, `speedbench quick` median / geomean | **35.14 / 35.82 tok/s** (`v1.5.1`: `35.21 / 35.63`) | **43.58 / 44.29 tok/s** (`v1.5.1`: `44.03 / 44.43`) |
| First token, median | **490.4 ms** | **501.6 ms** |
| `speedbench load` total `C=1 / C=16` | **32.7 / 72.6 tok/s** (`v1.5.1`: `32.2 / 67.7`) | **40.9 / 83.0 tok/s** |
| `speedbench load` first token `C=16`, median | **3.77 s** (`v1.5.1`: `11.1 s`) | **3.51 s** |
| One-stream step at `2.3K` / `6.5K` / `128K` context | **78.2 / 80.1 / 86.8 ms** | not run |
| Cold prefill at `32K` | **917.2 tok/s** | **936.2 / 937.0 tok/s** (`v1.5.1`: `921.1`) |
| RealMark lane 1 (`16` agentic tasks) | **`948.2`, `34.3 tok/s`, `487.3 s`, `16/16`** | **`972.9`, `41.1 tok/s`, `472.2 s`, `16/16`, `100%` match** |
| Copy task, one stream | **105.2 / 105.8 tok/s** | not run |
| Quality guard | **30/30** | **30/30** |

## Method notes (`v1.5.2`)

- **Runs.** One default-mode boot ran the release suite: two `speedbench quick` runs for the same-boot repeat, a third
  with the quality guard, the follow-up workload, the steady-state probe, the step sweep, cold prefill at `32K`,
  RealMark lane 1, `speedbench load`, the copy task and the burst test. Separate boots ran `--turbo` (`quick` with
  the guard, then RealMark) and a second default-mode `quick` with the guard. Two boots of the `v1.5.1` build in the
  same pass, with the same harness and the same GPU clock cap, gave the `v1.5.1` step times, load figures and
  same-boot repeat.
- **Additional `--turbo` runs.** Load, steady-state and cold-prefill numbers were measured in a separate boot of the released build on `2026-12-11` using the same cluster and harness.
- **Archived `quick` file.** The JSON of the release boot's `quick` run with the guard (`35.14 / 35.82 tok/s`) was
  not kept. [`kimi_fast_v152_quick.json`](../results/kimi_fast_v152_quick.json) is the second default-mode boot of the
  same binaries: `35.01 / 35.76 tok/s`, guard `30/30`, outputs identical to the release boot. The per-category table
  below uses it.
- **Load metric.** The concurrency comparison of this release uses `speedbench load`, because the steady-state probe
  changed (next item). Each level keeps `C` requests of `256` tokens running for `60 s`; there was one run per build.
  As the [`v1.5.1` method notes](#method-notes-v151) explain, the tail of the window moves the total between runs of
  the same build by a few percent; the time to first token is reported next to it.
- **Steady-state probe.** Starting with `v1.5.2`, the [steady-state probe](../scripts/probe_steady_state.py) runs
  several waves per concurrency level from a pool of `32` prompts and reports the median over waves. The old fixed
  sets were small (two prompts at two streams), so one prompt could decide a level. Numbers from the two protocols
  are not comparable; `--legacy-prompts` runs the old protocol. The first run with the new protocol is archived
  without a comparison: [`kimi_fast_v152_steady_state.json`](../results/kimi_fast_v152_steady_state.json).
- **Step sweep.** The one-stream step at a given context is the mean of three `256`-token completions at `T=0` after
  a prompt of that length (two at `128K`); see the [`v1.5.1` method notes](#method-notes-v151).
- **Copy task.** One stream repeats a passage verbatim. The `v1.5.1` figures are from its release runs.
- **Burst test.** One long `1,200`-token stream runs while bursts of short requests and health checks arrive. It
  passes when every request succeeds and the long stream never waits more than `1 s` for a token.

## `v1.5.2` results

### Against `v1.5.1`

| | `v1.5.1` | **`v1.5.2`** | Diff |
|---|---:|---:|---:|
| `speedbench quick` median / geomean, default | 35.21 / 35.63 | **35.14 / 35.82** | `-0.2%` / `+0.5%` |
| `speedbench quick` first token, median | 479.5 ms | **490.4 ms** | `+2.3%` |
| `speedbench quick` median / geomean, `--turbo` | 44.03 / 44.43 | **43.58 / 44.29** | `-1.0%` / `-0.3%` |
| One-stream step at `2.3K` context | 80.4 ms | **78.2 ms** | `-2.2 ms` |
| One-stream step at `6.5K` context | 84.0 ms | **80.1 ms** | `-3.9 ms` |
| One-stream step at `16K` context | 83.9 ms | **83.7 ms** | `-0.2 ms` |
| One-stream step at `32K` context | 85.3 ms | **85.2 ms** | `-0.1 ms` |
| One-stream step at `64K` context | 86.6 ms | **86.3 ms** | `-0.2 ms` |
| Cold prefill at `32K` (`36,022` prompt tokens) | 907.0 / 907.5 / 908.1 tok/s | **917.2 tok/s** | `+1.0%` |
| RealMark lane 1 score | 940.8 | **948.2** | `+0.8%` |
| RealMark lane 1 decode | 33.9 tok/s | **34.3 tok/s** | `+1.2%` |
| RealMark lane 1 wall time | 492.1 s | **487.3 s** | `-1.0%` |
| RealMark lane 1 tasks done | 16/16 | **16/16** | |
| RealMark lane 1, `--turbo`: score / decode / wall time | 970.9 / 41.1 tok/s / 473.4 s | **972.9 / 41.1 tok/s / 472.2 s** | `+0.2%` / `0%` / `-0.2%` |
| Copy task, one stream | 95.1–100.8 tok/s | **105.2 / 105.8 tok/s** | `+4%` to `+11%` |
| Same-boot repeat of `quick` (`T=0`), identical outputs | 30/30 | **30/30** | |
| Long stream with bursts of short requests | | **PASS** | |

`speedbench load`, default mode, `60 s` per level:

| Streams | `v1.5.1` total | **`v1.5.2` total** | Diff | `v1.5.1` first token | **`v1.5.2` first token** | Diff |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 32.2 tok/s | **32.7 tok/s** | `+1.6%` | 0.47 s | **0.48 s** | `+2%` |
| 2 | 36.4 tok/s | **38.7 tok/s** | `+6.3%` | 1.62 s | **1.18 s** | `-27%` |
| 4 | 48.0 tok/s | **53.4 tok/s** | `+11.3%` | 1.79 s | **1.32 s** | `-26%` |
| 8 | 65.2 tok/s | **68.4 tok/s** | `+4.9%` | 3.46 s | **2.34 s** | `-32%` |
| 16 | 67.7 tok/s | **72.6 tok/s** | `+7.2%` | 11.1 s | **3.77 s** | `-66%` |

`speedbench quick` per category (median tok/s; `30` prompts + `2` sentinels, `160` tok, thinking on, `T=0`). The
`v1.5.2` default column is the archived second boot (`35.01` overall); the release boot gave `35.14`.

| Category | Prompts | `v1.5.1` | **`v1.5.2`** | Diff | `v1.5.1 --turbo` | **`v1.5.2 --turbo`** | Diff |
|---|---:|---:|---:|---:|---:|---:|---:|
| Prose | 8 | 33.53 | **33.27** | `-0.8%` | 41.21 | **40.45** | `-1.8%` |
| Code | 6 | 36.08 | **36.36** | `+0.8%` | 47.51 | **47.00** | `-1.1%` |
| Structured | 4 | 43.83 | **44.17** | `+0.8%` | 48.09 | **47.58** | `-1.1%` |
| Agentic | 4 | 39.90 | **38.00** | `-4.8%` | 49.12 | **48.51** | `-1.2%` |
| Multilingual | 4 | 34.59 | **34.48** | `-0.3%` | 39.14 | **39.24** | `+0.3%` |
| Long context | 4 | 31.45 | **32.04** | `+1.9%` | 39.87 | **40.46** | `+1.5%` |
| **Overall** | **30** | **35.21** | **35.01** | **`-0.6%`** | **44.03** | **43.58** | **`-1.0%`** |

- First token, median (all / long context): default `483.2 / 629.4 ms` in the archived file, `--turbo`
  `501.6 / 637.1 ms`. Quality guard `30/30` and `2/2` identical-text sentinels in both modes.
- **Why the default median is lower.** `27` of `30` outputs are identical to `v1.5.1`. The other three (`agentic-02`,
  `code-05`, `structured-08`) changed because their one-stream wide verify steps (`17–64` rows) now use the new
  decode arithmetic, which can round nearly tied logits the other way. On `agentic-02` the new text took a
  continuation that the drafter predicts less well (`39.95 → 32.99 tok/s`); this is the agentic drop above. In
  same-night runs of both builds the `quick` median was `0.3–0.5 tok/s` lower, and this one prompt accounts for all of
  it. The step time per category is unchanged: prose `-0.19%`, code `-0.06%`, structured `+0.07%`.
- **Follow-up workload.** `28` multi-turn requests on cached prefixes: `27/28` answers identical to `v1.5.1`.
- **RealMark lane 1.** `16` multi-turn tool-call tasks with contexts of about `105K` tokens; `100%` match in both modes.
- **Development measurements.** Before the release pass, the same cold prefill path ran at
  `915.4 / 915.9 / 918.9 tok/s`. The opt-in `32,768`-token MLA mirror cut the step at `32K` by `3.4 ms` and used
  another `432 MiB` per rank.
- Raw JSON: [`kimi_fast_v152_quick.json`](../results/kimi_fast_v152_quick.json),
  [`kimi_fast_v152_turbo_quick.json`](../results/kimi_fast_v152_turbo_quick.json),
  [`kimi_fast_v152_load.json`](../results/kimi_fast_v152_load.json),
  [`kimi_fast_v152_longctx.json`](../results/kimi_fast_v152_longctx.json) (cold and cached `32K`),
  [`kimi_fast_v152_steady_state.json`](../results/kimi_fast_v152_steady_state.json).

## At a glance (`v1.5.1`)

| | Default | `--turbo` *(lossy)* |
|---|---:|---:|
| One stream, `speedbench quick` median / geomean | **35.21 / 35.63 tok/s** (`v1.4.0`: `32.90 / 32.85`) | **44.03 / 44.43 tok/s** (`v1.4.0`: `41.02 / 40.11`) |
| First token, median | **479.5 ms** | **487.7 ms** |
| Steady-state decode `C=1 / C=16` | **40.9 / 97.2 tok/s** | **46.8 / 108.6 tok/s** |
| One-stream step at `128K` context | **87.0 ms** | not run |
| Cold prefill at `32K` | **907.0** | **917.9 tok/s** |
| RealMark lane 1 (`16` agentic tasks) | **`940.8`, `33.9 tok/s`, `492.1 s`, `16/16`** | **970.9, 41.1 tok/s, 473.4 s, 16/16, 100% match** |
| Free unified RAM post-boot (`MemAvailable`) | **5,846–7,177 MiB per rank** | **5,683-6,863 MiB per rank** |
| Cluster start to healthy | **about 21–25 s** | **about 23 s** |

All numbers were measured on `2026-12-10`: `v1.5.1` with the k1p5-tuned drafter, `v1.5.0` and `v1.4.0` with the
original drafter. Where a `v1.4.0` number exists the tables compare with it; otherwise they compare with the previous
build (`v1.5.0`), measured the same day.

## Method notes (`v1.5.1`)

- **Load metric.** The concurrency figure of this release is the steady-state decode of
  [`scripts/probe_steady_state.py`](../scripts/probe_steady_state.py) (section 2A): all streams decode together and the
  window leaves out ramp-up and tail. The `speedbench load` figure (`block_tok_s`, section 2B) divides the tokens of a
  `60 s` window by its wall time. Its last requests run with fewer streams than the level while the window waits for
  them, and how long that tail lasts depends on when the last requests arrived and how long they decode, so the figure
  moves between runs of the same build: in development, four runs of one build at `16` streams spread over
  `66.2–69.7 tok/s`, and four runs of another over `72.3–75.1 tok/s`. `speedbench load` is still run and archived, but
  release-to-release comparisons of load use the steady-state probe. No `v1.4.0` probe was run with this release, and
  the `v1.4.0` load figures (`30.2 / 36.4 / 47.2 / 64.1 / 67.5 tok/s` at `1 / 2 / 4 / 8 / 16` streams) are not
  comparable with it, so the steady-state table compares with `v1.5.0`.
- **Long-context step.** The one-stream step time at `2.3K..128K` context is the median verify step of one stream
  decoding after a prompt of that length, measured with a context sweep (three 256-token completions per context at T=0). Tokens per step depend on the text, so the
  step time, not tok/s, is compared.
- **Drafter.** `v1.5.1` was measured with the recommended drafter `firecrab-io/Kimi-K3.1-Pro-DSpark-exlr8-k1p5`
  (commit `bc80f50`), packed into the rank files ([running.md](running.md#choose-the-drafter)); `v1.5.0` and `v1.4.0`
  with `Inferact/Kimi-K3.1-Pro-DSpark`. Drafter and engine changes both move the one-stream figures.
- **Copy task.** One stream is asked to repeat a passage verbatim; it exercises copy drafting and wide verification.

## `v1.5.1` results

### Against `v1.4.0`

| | `v1.4.0` | **`v1.5.1`** | Diff |
|---|---:|---:|---:|
| `speedbench quick` median, default | 32.90 | **35.21** | `+7.0%` |
| `speedbench quick` geomean, default | 32.85 | **35.63** | `+8.5%` |
| `speedbench quick` first token, median | 479.2 ms | **479.5 ms** | `+0.1%` |
| `speedbench quick` median, `--turbo` | 41.02 | **44.03** | `+7.3%` |
| `speedbench quick` geomean, `--turbo` | 40.11 | **44.43** | `+10.8%` |
| Cold prefill at `32K` (`speedbench longctx`) | 875.7 tok/s | **907.0** | +3.6% |
| Decode after a cold `32K` prompt | 21.2 tok/s | **31.5 tok/s** | +48.6% |

`speedbench quick` per category (median tok/s; `30` prompts + `2` sentinels, `160` tok, thinking on, `T=0`):

| Category | Prompts | `v1.4.0` | **`v1.5.1`** | Diff | `v1.4.0 --turbo` | **`v1.5.1 --turbo`** | Diff |
|---|---:|---:|---:|---:|---:|---:|---:|
| Prose | 8 | 32.69 | **33.53** | `+2.6%` | 39.62 | **41.21** | `+4.0%` |
| Code | 6 | 33.03 | **36.08** | `+9.2%` | 41.62 | **47.51** | `+14.2%` |
| Structured | 4 | 37.10 | **43.83** | `+18.1%` | 43.48 | **48.09** | `+10.6%` |
| Agentic | 4 | 39.00 | **39.90** | `+2.3%` | 46.02 | **49.12** | `+6.7%` |
| Multilingual | 4 | 31.82 | **34.59** | `+8.7%` | 36.91 | **39.14** | `+6.0%` |
| Long context | 4 | 27.90 | **31.45** | `+12.7%` | 30.13 | **39.87** | `+32.3%` |
| **Overall** | **30** | **32.90** | **35.21** | **`+7.0%`** | **41.02** | **44.03** | **`+7.3%`** |

- First token, median (all / long context): default `479.5 / 632.7 ms` (`v1.4.0`: `479.2 / 632.7 ms`), `--turbo`
  `487.7 / 634.6 ms` (`v1.4.0 --turbo`: `474.6 / 625.5 ms`).
- Quality guard `30/30` in both modes, `2/2` identical-text sentinels in both modes.
- The previous build (`v1.5.0`), measured the same day, gave `33.32 tok/s` (default) and `41.06 tok/s` (`--turbo`)
  median.

### Against the previous build (`v1.5.0`), measured the same day

| | `v1.5.0`, same day | **`v1.5.1`** | Diff |
|---|---:|---:|---:|
| `probe_steady_state` `C=1` | 36.9 | **40.9** | `+10.8%` |
| `probe_steady_state` `C=2` | 53.1 | **55.6** | `+4.7%` |
| `probe_steady_state` `C=4` | 67.3 | **68.8** | `+2.2%` |
| `probe_steady_state` `C=8` | 87.4 | **89.1** | `+1.9%` |
| `probe_steady_state` `C=16` | 95.2 | **97.2** | `+2.1%` |
| RealMark lane 1 score | 854.3 | **940.8** | `+10.1%` |
| RealMark lane 1 decode | 29.7 tok/s | **33.9 tok/s** | `+14.1%` |
| RealMark lane 1 wall time | 552.5 s | **492.1 s** | `-10.9%` |
| One-stream step at `2.3K` | 87.6 ms | **80.4 ms** | -8.2% |
| One-stream step at `16K` | 94.3 ms | **83.9 ms** | -11.0% |
| One-stream step at `64K` | 96.5 ms | **86.4 ms** | -10.5% |
| One-stream step at `128K` | 97.7 ms | **87.0 ms** | -11.0% |
| Copy task | 89.5-93.4 tok/s | **95.1-100.8 tok/s** | +7% |
| Needle retrieval | 5/5 at 31.9K and 126.9K tokens | **5/5 at 31.9K and 126.9K tokens** | |
| `MemAvailable` after boot, rank 0 | 6,353 MiB | **5,846 MiB** | `-507 MiB` |
| `MemAvailable` after boot, ranks 1 to 5 | 7,405–7,709 MiB | **6,901–7,177 MiB** | |

- Steady state: tok/s in total, `256` tokens per stream, no thinking, `T=0`.
- RealMark lane 1: `16` agentic tasks with contexts up to `105K` tokens, `16/16` tasks and `100%` match for both
  builds.
- **Quality:** default mode is lossless. With the same drafter, default-mode outputs at `T=0` are identical to the
  previous build (`v1.5.0`) on `30/30` prompts of the quick set.
- **Memory:** `v1.5.1` per rank after boot, default mode: `5,846 / 6,970 / 6,901 / 6,984 / 7,177 / 6,938 MiB`. Rank 0
  is close to the engine's memory floor.
- **Raw JSON:** `results/kimi_fast_v151_*.json` (section 6).

### Measured during development (`2026-12-10`, same cluster, each change against a build without it)

| Change | Metric | Without | **With** |
|---|---|---:|---:|
| Lossless decode kernels (MLA, DSA, union, KDA chain, drafter, prefill Down) | one-stream step at `2.3K` / `32K` / `128K` | `87.2 / 94.8 / 97.5 ms` | **`81.3 / 88.0 / 89.4 ms`** |
| | copy task | `87–93 tok/s` | **`98.5–101.3 tok/s`** |
| Exact KDA decode / prefill kernels, fused residual epilogues | `speedbench quick` | | **`+1.5%` to `+2.5%`** |
| Local MLA mirror | one-stream step at `16K` | `88.0 ms` | **`83.5 ms`** |
| Short-prompt prior up to `16,384` tokens | `speedbench quick` | | **`+1.7%`** |
| First refit after `24` steps, on top of the short-prompt prior | `speedbench quick` | | **`+0.6%`** |
| k1p5-tuned drafter | RealMark lane 1 decode / score / time | `32.1 tok/s` / `910.4` / `512.1 s` | **`33.0 tok/s` / `926.1` / `501.5 s`** |
| `--turbo` tensor-core MLA / DSA, FP16 prefill KDA | `speedbench quick` `--turbo` | `41.68 tok/s` | **`42.62 tok/s`** |
| Wide steps on the decode path (opt-in, not in the default build) | steady state at `2` streams | `53.1 tok/s` | `44.7–46.3 tok/s` |
| | load at `16` streams / time to first token under load | | `+5%` / about `-20%` |

Outputs were identical (`30/30`) for every default-mode change. Under `--turbo` the needle test found the needle `5/5`
at `25K` and `98K` tokens with answers identical to the previous `--turbo`, RealMark matched `100%` at `38.9 tok/s`, and
cold prefill at `32K` ran at `927 tok/s`.

Not adopted: wide steps on the decode path (`KIMI_WIDE_DECODE_FAST`, opt-in: fewer tokens per step at `2`, `4` and `8`
streams), the prefill super-chunk package (`844` vs `900 tok/s` cold prefill at `32K`), the heuristics package as a
whole (RealMark `-0.6%`), and dynamic expert pruning in `--turbo` prefill (no prefill gain at its threshold). In
`--turbo` the estimator keeps the long-prompt prior and the regular refit interval: with the lossy expert filter on
deeper draft rows, the short-prompt prior ended one of `30` quality-guard answers early.

---

## At a glance (`v1.5.0`)

Sections 1 to 4 below are the `v1.5.0` measurement against `v1.4.0`.

| | Default | `--turbo` *(lossy)* |
|---|---:|---:|
| One stream, `speedbench quick` median | **33.25 tok/s** (`+1.1%`) | **41.06 tok/s** (`+0.1%`) |
| First token, median | **480.3 ms** | **480.0 ms** |
| 8 / 16 streams, mixed load (`block_tok_s`) | **63.19 / 65.88 tok/s** | **63.82 / 71.43 tok/s** |
| Steady-state decode `C=1 / C=16` | **36.7 / 95.3 tok/s** | **41.1 / 95.6 tok/s** |
| Cold prefill at `4K` / `128K` | **879.1 / 813.6 tok/s** | not run |
| Cached follow-up turn at `128K` | **1.06 s** | not run |
| Free unified RAM post-boot (`MemAvailable`) | **6.79–7.46 GiB/node** | **6.69–7.24 GiB/node** |

The sections below give the full `speedbench` and `probe_steady_state` tables and the comparison with `v1.4.0`.
RealMark was not re-run for `v1.5.0`: [realmark.md](realmark.md) documents the `v1.4.0` runs (`898.6 A+` default,
`874.3 A+` `--turbo`, `100% A+` across `48/48` tasks in both modes).

**About the measured commit**

- Every `v1.5.0` end-to-end number below was measured on commit `33ae757` on `2026-12-10`, in three boots of the same
  binaries: one default-mode boot (`probe_steady_state`, `quick`, `load`, `longctx`), one `--turbo` boot
  (`probe_steady_state`, `quick`, `load`), and one default-mode check boot (`load` at `C=8` and `C=16` three times in a
  row, and a same-boot `quick` A/A).
- **Steps are counted differently from `v1.4.0`.** `speedbench` derives step time and tokens per step (`quick`,
  `load` engine column, `longctx` decode) from `usage.step_stats.steps`, which since `v1.5.0` counts root-only decode
  steps and no longer counts the prefill token. Those columns are not comparable with the `v1.4.0` columns; tok/s and
  TTFT are. `probe_steady_state` estimates its steps from SSE arrival times, so its step times are comparable.
- The `v1.4.0` load figures were measured on a freshly started server, before its replicated page pool ran out. On a
  `v1.4.0` server that had already served about `32` short requests, every later batched step took the slower
  sharded path ([internals.md](internals.md#replicated-head-pages)). `v1.5.0` fixes this; the `v1.5.0` load run below
  came after the steady-state and `quick` suites in the same boot, and the check boot repeats `C=8` and `C=16` three
  times in a row.

## Modes

Two modes are measured:

- **Default (lossless, `0`-ULP / `KL = 0`):** Z2B-MXFP8 dense decode weights (up to `1968 MiB`/rank in the GB10 display
  carve-out), `sm_121a` PDL on `M <= 16` graphed decode, HBM `comm_v5` control/credits + wider decode collectives
  (`c_ms` `16` CTAs / `50` rows, `c_attn` `12` CTAs, `c_aux` `25` rows), per-node priority captured graphs, draft-only
  `W6A8` DSpark layers + compact `w_fc` head + a per-sequence Top-2 margin damped Newton-IRLS acceptance estimator,
  certified 64-token sub-page DSA pruning, the wide-copy gate, the remote-KV row cache on the long-context path and one
  prefill pass per follow-up turn.
- **`--turbo` (opt-in, lossy):** weight profile `2` (`W4A8` KDA `qkvg` + `W6A8` `400` dense + `lm_head` in `cudaMalloc`
  arenas), wide `17..64`-row W4A8/W6A8 verify kernels, BF16-wire `c_ms` routed all-reduce, Foveated-EDV MoE (`<= 36`
  unique experts/layer in `C=1` tree verify, row 0 exact, `RENORM=1`), and EDV-aware `C=1` verify horizon.
  - A/B on `v1.4.0` (`362bee1`) verified `KIMI_TURBO_EDV_RENORM=1` beats `RENORM=0` across `quick` (`41.02` vs
    `40.50 tok/s`, `2.789` vs `2.741` tok/step), `C=1` steady (`41.3` vs `41.2 tok/s`), and `C=16` steady (`97.7` vs
    `97.1 tok/s`), with `30/30` guard PASS on both.

> **Do not mix protocols.** Single-node GB10 component measurements (Section 5) are kept strictly separate from full 6-node end-to-end serving numbers (Sections 1–4). Each protocol has its own table, and numbers from different protocols are never compared with each other. Raw JSON files live in [`results/`](../results/).

---

## 1. `speedbench quick` (`C=1`)

**Protocol:** `speedbench run --mode quick --metrics --quality-guard`

- `30` prompts across 6 categories + `2` sentinels, `max_tokens=160`, `T=0`, thinking on, `effort=low`, `warmup_prefill=8192`.
- The tables show median decode tok/s per category.
- Raw JSON: [`kimi_fast_v150_quick.json`](../results/kimi_fast_v150_quick.json), [`kimi_fast_v150_turbo_quick.json`](../results/kimi_fast_v150_turbo_quick.json), [`kimi_fast_v140_quick.json`](../results/kimi_fast_v140_quick.json), [`kimi_fast_v140_turbo_quick.json`](../results/kimi_fast_v140_turbo_quick.json).

### A. Default mode

| Category | Prompts | `v1.4.0` | **`v1.5.0`** | Diff | `v1.5.0` geomean | `v1.5.0` TTFT | `v1.5.0` step · `tok/step` * |
|---|---:|---:|---:|---:|---:|---:|---:|
| Prose | 8 | 32.69 | **31.31** | `-4.2%` | 31.84 | 467.3 ms | 77.60 ms · 2.41 |
| Code | 6 | 33.03 | **33.62** | `+1.8%` | 34.08 | 479.4 ms | 78.83 ms · 2.67 |
| Structured | 4 | 37.10 | **39.94** | `+7.7%` | 39.41 | 482.8 ms | 80.91 ms · 3.22 |
| Agentic | 4 | 39.00 | **36.44** | `-6.6%` | 37.68 | 560.2 ms | 84.00 ms · 3.06 |
| Multilingual | 4 | 31.82 | **32.26** | `+1.4%` | 32.24 | 476.7 ms | 76.76 ms · 2.49 |
| Long context | 4 | 27.90 | **28.51** | `+2.2%` | 28.37 | 633.3 ms | 88.42 ms · 2.45 |
| **Overall** | **30** | **32.90** *(geo 32.85)* | **33.25** *(geo **33.50**)* | **`+1.1%`** *(geo `+2.0%`)* | **33.50** | **480.3 ms** | **79.06 ms · 2.650** |

\* Counted from `usage.step_stats.steps`, which counts steps differently since `v1.5.0`; not comparable with the
`v1.4.0` step figures (see [About the measured commit](#at-a-glance-v150)).

- **TTFT:** median `479.2 → 480.3 ms`.
- **Quality and determinism:** `30/30` PASS on `speedbench-guard-v1`, `2/2` identical-text sentinels (`0.301%` drift),
  `0` failed requests, `0/6` rank errors. In the check boot two `quick` runs gave identical outputs and identical
  draft-token counts on `30/30` prompts (medians `33.52` and `33.47 tok/s`).
- **Output parity vs `v1.4.0`:** `21/30` output hashes (`sha256`) are identical between `kimi_fast_v140_quick.json`
  and `kimi_fast_v150_quick.json` (`agentic-02`, `code-03`, `code-05`, `code-10`, `code-14`, `multilingual-07`,
  `prose-12`, `structured-05`, `structured-08` differ). Drafting changed between the releases, and a row verified in a
  wide step can resolve a near-tie differently ([quality.md](quality.md#4-reproducibility)).

### B. Opt-in `--turbo` (lossy)

| Category | Prompts | `v1.4.0 --turbo` | **`v1.5.0 --turbo`** | Diff | vs `v1.5.0` default | `v1.5.0 --turbo` step · `tok/step` * |
|---|---:|---:|---:|---:|---:|---:|
| Prose | 8 | 39.62 | **38.13** | `-3.8%` | `+21.8%` | 64.14 ms · 2.45 |
| Code | 6 | 41.62 | **42.45** | `+2.0%` | `+26.3%` | 65.91 ms · 2.81 |
| Structured | 4 | 43.48 | **47.62** | `+9.5%` | `+19.2%` | 65.39 ms · 3.10 |
| Agentic | 4 | 46.02 | **45.11** | `-2.0%` | `+23.8%` | 67.80 ms · 3.00 |
| Multilingual | 4 | 36.91 | **37.42** | `+1.4%` | `+16.0%` | 63.56 ms · 2.37 |
| Long context | 4 | 30.13 | **34.06** | `+13.0%` | `+19.5%` | 76.38 ms · 2.47 |
| **Overall** | **30** | **41.02** *(geo 40.11)* | **41.06** *(geo **40.83**)* | **`+0.1%`** *(geo `+1.8%`)* | **`+23.5%`** | **64.99 ms · 2.674** |

- **TTFT:** median `474.6 → 480.0 ms`.
- **Quality and determinism:** `30/30` PASS on `speedbench-guard-v1`, `2/2` identical-text sentinels (`0.069%` drift),
  `0` failed requests, `0/6` rank errors.
- **Caveat:** `--turbo` changes outputs (`1/30` hashes match `v1.4.0 --turbo`); the guard checks answers, not
  distributions, so always run your own quality gate before relying on it.

---

## 2. Concurrency (`C=1..16`)

### A. Steady-State Concurrent Decode (`probe_steady_state`)

**Protocol:** `probe_steady_state`

- `max_tokens=256`, `T=0`, thinking off. The probe releases all `C` streams from one barrier, then stream `i` waits
  `5 ms × i` before sending its request, so requests arrive staggered: the last one is sent `~75 ms` after the first
  at `C=16`, which shapes admission and the ramp of the full-run aggregate.
- The steady-state window excludes ramp-up and tail.
- Command: `python3 scripts/probe_steady_state.py --url http://127.0.0.1:8199 --conc 1,2,4,8,16 --max-tokens 256 --legacy-prompts --out steady_state.json` (one 16-token warm-up request, one rep per level).
- Steps and per-step times are estimates from SSE token arrival times (tokens grouped into batch steps by a `15 ms` gap), not engine timings. Windows with fewer than `10` steps or no full-`C` step are flagged (`window_valid: false`, marked † below).
- Raw JSON: [`kimi_fast_v150_steady_state.json`](../results/kimi_fast_v150_steady_state.json), [`kimi_fast_v150_turbo_steady_state.json`](../results/kimi_fast_v150_turbo_steady_state.json), [`kimi_fast_v140_steady_state.json`](../results/kimi_fast_v140_steady_state.json), [`kimi_fast_v140_turbo_steady_state.json`](../results/kimi_fast_v140_turbo_steady_state.json).

**Default mode:**

| Conc | `v1.4.0` steady (`tok/s`) | **`v1.5.0` steady (`tok/s`)** | Diff | `v1.5.0` full-run agg | Median step `v1.4.0 → v1.5.0` | `v1.5.0` `tok/step` |
|---:|---:|---:|---:|---:|---:|---:|
| `C=1` | 37.0 | **36.7** | `-0.7%` | 37.2 *(37.3)* | `76.6 → 77.0 ms` | 2.88 |
| `C=2` | 52.0 | **53.5** | `+2.8%` | 49.6 *(49.0)* | `109.2 → 110.2 ms` | 5.95 |
| `C=4` | 63.9 | **67.2** | `+5.1%` | 55.7 *(52.9)* | `138.8 → 141.2 ms` | 9.42 |
| `C=8` | 88.1 | **87.3** | `-1.0%` | 74.5 *(75.1)* | `160.5 → 162.2 ms` | 14.18 |
| `C=16` | 96.0 | **95.3** | `-0.7%` | 81.7 *(82.4)* | `352.8 → 353.3 ms` | 33.70 |

*(Italic values in the full-run column are `v1.4.0`. All five windows passed `window_valid: true`, `ss_full_c_step_frac = 0.992–1.0`.)*

**`--turbo`:**

| Conc | `v1.4.0 --turbo` steady | **`v1.5.0 --turbo` steady** | Diff | `v1.5.0` full-run agg | Median step `v1.4.0 → v1.5.0` | `v1.5.0` `tok/step` |
|---:|---:|---:|---:|---:|---:|---:|
| `C=1` | 41.3 | **41.1** | `-0.5%` | 41.4 *(41.6)* | `63.1 → 63.1 ms` | 2.61 |
| `C=2` | 51.6 | **57.4** | `+11.3%` | 52.8 *(49.6)* | `101.3 → 101.5 ms` | 5.92 |
| `C=4` | 73.0 | **71.7** | `-1.8%` | 63.2 *(63.7)* | `131.8 → 132.7 ms` | 9.46 |
| `C=8` | 86.3 † | 85.2 † | `-1.4%` | 70.3 *(71.6)* | `150.6 → 151.5 ms` | 13.04 |
| `C=16` | 97.7 | **95.6** | `-2.2%` | 81.9 *(83.7)* | `342.4 → 347.4 ms` | 33.24 |

- † **The `C=8` steady window is flagged (`window_valid: false`) in both releases**: only `4` batch steps and
  `ss_full_c_step_frac = 0`. Compare the full-run aggregate instead (`71.6 → 70.3 tok/s`, `-1.8%`).

### B. Mixed-Arrival Load (`speedbench load`)

**Protocol:** `speedbench load --conc 1,2,4,8,16 --duration 60 --max-tokens 256 --metrics`

- `effort=low`, staggered arrivals with prefill interleaving.
- Values are `block_tok_s`. Same protocol as `v1.2.0` to `v1.4.0`.
- Raw JSON: [`kimi_fast_v150_load.json`](../results/kimi_fast_v150_load.json), [`kimi_fast_v150_turbo_load.json`](../results/kimi_fast_v150_turbo_load.json), [`kimi_fast_v140_load.json`](../results/kimi_fast_v140_load.json), [`kimi_fast_v140_turbo_load.json`](../results/kimi_fast_v140_turbo_load.json).

| Conc | `v1.4.0` `block_tok_s` | **`v1.5.0` `block_tok_s`** | Diff | `v1.5.0` OK / Fail | `v1.5.0` per-stream med / geo | TTFT med `v1.4.0 → v1.5.0` | **`v1.5.0 --turbo` `block_tok_s`** *(vs `v1.4.0 --turbo`)* |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `C=1` | 30.15 | **30.75** | `+2.0%` | `8 / 0` | 32.13 / 32.66 | `480 → 477 ms` | **36.64** (`-1.8%`) |
| `C=2` | 36.36 | **36.63** | `+0.7%` | `10 / 0` | 21.56 / 21.57 | `1,702 → 1,687 ms` | **40.60** (`+4.5%`) |
| `C=4` | 47.19 | **47.22** | `+0.1%` | `13 / 0` | 13.50 / 14.29 | `1,856 → 1,762 ms` | **51.29** (`+3.3%`) |
| `C=8` | 64.06 | **63.19** | `-1.4%` | `16 / 0` | 9.18 / 9.15 | `4,002 → 4,365 ms` | **63.82** (`+1.0%`) |
| `C=16` | 67.48 | **65.88** | `-2.4%` | `22 / 0` | 5.27 / 6.03 | `11,422 → 10,911 ms` | **71.43** (`-1.2%`) |

- Default: `69/69` requests OK. `block_tok_s` is higher than `v1.4.0` at `C=1, 2, 4` and lower at `C=8` (`-1.4%`) and
  `C=16` (`-2.4%`).
- `--turbo`: `76/76` requests OK, TTFT median `478 / 1,594 / 1,639 / 3,686 / 7,655 ms`; lower than `v1.4.0 --turbo` at
  `C=1` (`-1.8%`) and `C=16` (`-1.2%`), higher at `C=2, 4, 8`.
- The `v1.4.0` figures were measured on a freshly started server; this `v1.5.0` run came after the steady-state and
  `quick` suites in the same boot (see [About the measured commit](#at-a-glance-v150)). In the check boot,
  `speedbench load --conc 8,16` three times in a row gave `63.91 / 63.93 / 63.84` (`C=8`) and `66.78 / 66.54 / 66.76`
  (`C=16`) `block_tok_s`; those files are not archived.

### C. Concurrent Coding-Agent `C=2` (`title + 16K build`, Time-Sliced `prefill_v7`)

Live 6× Spark concurrent `C=2` workload pairing a short `title` request with a `16K`-token `build` prefill under default `KIMI_FAST_CONC_PF_V7=1` (verified on `v1.1.0`, not re-run since):

| Metric | Improvement vs `v1.0.0` | Notes |
|---|---|---|
| `build` (`16K`) TTFT | **`2.30×` faster** (`68.8 s` → `29.9 s`) | Time-sliced `prefill_v7` (`CHUNK=2048`, `DEC_BURST=4`) |
| `title` latency | **`-24.7%`** | Bit-exact output (`0/932` character diffs) |
| Total wall time | **`1.82×` faster** | Eliminates head-of-line blocking between prefill and decode |

---

## 3. Long-Context Prefill, Prefix Cache & `512K` NIAH

### A. `speedbench longctx` (`4K..128K`, Exact BF16 KV, Default Mode)

**Protocol:** `speedbench longctx --contexts 4096,8192,16384,32768,65536,131072 --decode-contexts 32768,65536,131072 --decode-tokens 256 --metrics` (`reps=2` in `v1.4.0` and `v1.5.0`)

- `T=0`, `1M` context / `2M` exact sharded BF16 KV, zero `KIMI_*` overrides.
- A cold first turn, then a prefix-cached second turn (`2` reps per level).
- `--turbo` was not run on this suite.
- Raw JSON: [`kimi_fast_v150_longctx.json`](../results/kimi_fast_v150_longctx.json), [`kimi_fast_v140_longctx.json`](../results/kimi_fast_v140_longctx.json).

| Context | Prompt tok | Cold prefill `v1.4.0 → v1.5.0` (`tok/s`) | Diff | Cold TTFT `v1.4.0 → v1.5.0` | Cached TTFT `v1.4.0 → v1.5.0` |
|---|---:|---:|---:|---:|---:|
| `4K` | 4,194 | `842.7 → 879.1` | `+4.3%` | `4.98 → 4.77 s` | `0.52 → 2.50 s` ‡ |
| `8K` | 9,102 | `876.7 → 914.3` | `+4.3%` | `10.38 → 9.96 s` | `0.63 → 0.63 s` |
| `16K` | 18,060 | `856.0 → 876.0` | `+2.3%` | `21.10 → 20.62 s` | `0.66 → 0.66 s` |
| `32K` | 36,021 | `875.7 → 895.2` | `+2.2%` | `41.13 → 40.24 s` | `0.56 → 0.56 s` |
| `64K` | 71,794 | `862.6 → 871.8` | `+1.1%` | `83.23 → 82.36 s` | `1.13 → 0.98 s` |
| `128K` | 143,668 | `811.8 → 813.6` | `+0.2%` | `176.98 → 176.58 s` | `1.29 → 1.06 s` |

‡ The cached TTFT is the mean of the two repeats, as the file reports it. In this run one of the two `4K` cached
repeats missed the prefix cache (`4.34 s`, no cached tokens); the other hit (`4,352` cached tokens) and took `0.66 s`. The miss is a boundary case, not a fault: a cold prompt under `32K` tokens keeps one checkpoint, at its last full `256`-token page; this prompt ended `32` tokens past a page boundary and the repeat (same document, another question) diverged earlier than that, so the page holding the checkpoint did not match.
The other ten cached repeats hit.

Decode after the long prompt (`256` tok, `2` reps × cold + cached = `4` decodes per context):

| Context | `v1.4.0` decode `tok/s` | **`v1.5.0` decode `tok/s`** | `v1.5.0` median step ms * | `v1.5.0` `tok/step` * |
|---|---:|---:|---:|---:|
| `32K` | 21.2 | **24.0** | 99.6 ms | 2.36 |
| `64K` | 22.6 | **24.5** | 103.5 ms | 2.55 |
| `128K` | 22.8 | **23.7** | 107.0 ms | 2.53 |

\* Counted from `usage.step_stats.steps`: not comparable with the `v1.4.0` step times (`113.9 / 116.8 / 122.0 ms`).

- Cold prefill is `+0.2%` to `+4.3%` faster than `v1.4.0` at every size (`128K`: `813.6 tok/s`, `176.58 s`).
- The tool draws new prompt text for every run, so tokens per step, and with them decode tok/s, vary between runs.
  The effect of the remote-KV row cache on long-context step time was measured separately, same build with the cache
  on and off ([internals.md](internals.md#remote-kv-row-cache)).

### B. Extended-Context Exact BF16 NIAH (`256K` & `512K`, `v1.1.0` Baseline)

Verified live across all 6 Sparks with exact BF16 KV (`1M` context / `2M` KV pool, **`4/4` PASS**, **`7.8–9.0 GiB`** free unified RAM/node throughout; not re-run since `v1.1.0`):

| Context | Prompt tok | Cold Prefill (`tok/s`) | Cold TTFT | Cached TTFT (Hit %) | Decode (`tok/s`) |
|---|---:|---:|---:|---:|---:|
| `256K` | 256,058 | **563.0** | `454.8 s` | **`1.37 s`** (`99.90%`, **332.7×**) | **32.6** |
| `512K` | 512,018 | **467.1** | `1,096.2 s` | **`1.77 s`** (`99.96%`, **620.8×**) | **29.8** |

---

## 4. Cold Boot & Memory Footprint (nodes `0..5`)

Measured live on all 6 DGX Sparks during the `v1.5.0` (`33ae757`) benchmark sessions (`--max-model-len 1048576 --kv-cache-tokens 2097152`, prefill `shared_k2` + `w_router` replicas active).

Post-boot `MemAvailable`, cluster time-to-healthy and the `0/6` rank error counts were recorded from the live 6-node cluster boot and run logs. They are not stored in the `speedbench` JSON files under `results/`.

| Metric | `v1.4.0` | **`v1.5.0` default** | **`v1.5.0 --turbo`** | Notes |
|---|---|---|---|---|
| Free unified RAM post-boot (`MemAvailable`) | `7.80–8.28 GiB` (`--turbo`: `7.45–7.79`) | **`6.79–7.46 GiB`** | **`6.69–7.24 GiB`** | `v1.5.0` reserves at boot the batch arena and the batched drafter's buffers (taken on first use before) and the remote-KV row cache (about `174 MB`/rank) |
| Cluster start to healthy | `18–19 s` (`--turbo`: `16 s`) | **`18–19 s`** | **`15 s`** | `18 s` and `19 s` in the two default-mode boots |
| `pack_v6` `O_DIRECT` VMM load per rank | not re-measured | not re-measured | not re-measured | `92.29–92.36 GiB` at `6.73–9.00 GB/s` (`v1.2.0`) |
| Sharded BF16 KV pool | `2,097,152` tok | `2,097,152` tok | `2,097,152` tok | `~11.0 GiB/rank` (`5.53 GiB/rank` per `1M` tok; 64-bit tail-page GPU test PASS at `2M` and `2.5M`) |
| Opt-in expanded KV pool | `2,621,440` tok | same | same | `~13.8 GiB/rank` via `--kv-cache-tokens 2621440` |

`/v1/models` reports `max_model_len = 1048576` and `/metrics` reports `vllm:kv_cache_size_tokens 2097152`. (`kimi-serve` CLI defaults are `--max-model-len 262144` with `--kv-cache-tokens` matching `--max-model-len`.)

---

## 5. Single-Node GB10 Component Measurements (`sm_121a`)

All `sm_121a` CUDA kernels in `build/libkimi_fast.so` compile with **`0` warnings** and **`0 B` spill stores / `0 B` spill loads**.

### A. `dspark_tree/` (`libdspark_tree.a`) — Real `DSpark` + `exlr8-vocab` Weights

Measured on a single GB10 node (`B = 12`, `kv = 128`, 14 `sm_121a` kernels):

| Configuration | `fc` + 5-Layer DSpark | `lm_head` | Top-256 + `SpecTree` | Total (1-node) |
|---|---:|---:|---:|---:|
| **TP6 slice (1-pass, `B=12`)** | `211 µs` + `2,236 µs` | `840 µs` (`240.4 GB/s`) | `56 µs` + `142 µs` | **3.484 ms** |
| **TP6 slice (2-pass Beam-Tree)** | `211 µs` + `2,236 µs` + `3,353 µs` | `840 µs` | `56 µs` + `142 µs` | **6.947 ms** |
| TP1 unsharded (1-pass, `3.6 GB`) | `1,188 µs` + `10,172 µs` | `5,180 µs` | `63 µs` + `144 µs` | 16.75 ms |

#### Draft-only `W6A8` DSpark layers (default, lossless `KL = 0`)

What it does:

- `dspark_tree_init` (always requested by the engine) requantizes the 5 layers' `q/k/v/o/gate/up/down` MXFP8 weights on-GPU to MXFP6 `E2M3` tiles (`6.25` bits/weight, layout of `include/kimi_turbo_w6a8.cuh`).
- It runs them on `mma.sync ... kind::mxf8f6f4 .e4m3.e2m3`.
- `w_fc`, the draft `lm_head` and every target weight are unchanged.
- The target verifies every draft token, so served outputs are identical; only draft speed and draft agreement change.

Measured 2026-12-08 on a single GB10 node with real `Kimi-K3.1-Pro-DSpark` weights:

| DSpark layer weights | Bits/weight | TP6-slice 5 layers (`B=12`, `kv=128`) | Depth-1 draft top-1 = MXFP8 | `p(top-1)`-weighted agreement | Final hidden cos vs MXFP8 |
|---|---:|---:|---:|---:|---:|
| MXFP8 (previous default) | 8.25 | `2,311 µs` | — | — | — |
| MXFP8, stochastic rounding (noise-floor control) | 8.25 | — | `53.6–61.4%` | `75.2–78.4%` | `0.944–0.954` |
| **W6A8 `e4m3 × e2m3` (default)** | **6.25** | **`1,857 µs`** (`−454 µs`; draft step `3.023 → 2.578 ms`) | **`67.6–74.4%`** | **`84.1–87.0%`** | **`0.979–0.982`** |
| W4A8 `e4m3 × e2m1` (rejected) | 4.25 | — | `27.1–38.6%` | `41.8–54.5%` | `0.718–0.812` |

**Agreement method**

- 3 input regimes (embedding contexts, 5× embedding taps through `fc`, random taps) over 4 tokenized texts, `207` drafts each, every variant on the same inputs.
- A single node has no real target taps, so these inputs are off-distribution: the MXFP8 drafter predicts the real next token only `2.4–5.8%` of the time and is mostly low-confidence.
- In this regime even an equally valid MXFP8 encoding of the same BF16 weights (stochastic instead of nearest rounding) keeps only `53.6–61.4%` top-1 agreement. That is the noise floor.
- W6A8 stays inside that MXFP8 noise floor (the drafter's own `E[accepted]` moves `1.089 → 1.091`, `0.994 → 1.005`, `0.990 → 0.981`).
- W4A8 is far outside it, also with `o_proj`/`down_proj` kept MXFP8 (`38.6–51.2%`) or only `q/k/v` in W4 (`33.8–45.9%`).

**Exactness (`test_dspark_tree` TEST 6)**

- The GPU quantizer equals `turbo_w6_quant_block32` bit for bit.
- The W6A8 GEMV equals the MXFP8 GEMV on the exactly expanded weights (`0` BF16 diffs, `M = 1/7/16/23`, fine and wide launch paths, residual epilogue).
- The 20 TP6-slice layer GEMVs are bandwidth bound: `1,584 → 1,202 µs` (`0.759×`, byte ratio `0.758`, `233 GB/s` for both formats).

**Memory**

- Production layer weights (ranks `0..3`): `351.9 → 266.6 MiB`.
- After a successful init the engine releases the MXFP8 layer storage: the whole layer arena on the safetensors path, or the `pack_v6` `SEC_DSPARK` slabs that hold only layer tensors.
- On the real `rank2.kimi` pack that is `286.0 MiB` (`MemAvailable +283 MiB`).
- `65.9 MiB` of layer tensors share a `128 MiB` slab with `markov_w2` and stay mapped, so the net saving there is `~19 MiB`/rank.
- Draft trees are identical before and after the release (eager and graph replay).

**TP6 head compaction** (`build/test_dspark_head_compact`, real `rank2.kimi`, 2026-12-08)

- With the sharded `fc` each rank reads only its `w_fc` rows.
- The engine copies those rows (`1,184 × 35,840`), the fc scales, both norms, the confidence head and both Markov matrices into one `361.8 MiB` `cudaMalloc` arena and releases the rest.
- All `926.0 MiB` of `SEC_DSPARK` slabs are returned (head `512.0` + layers `414.0 MiB`).
- MemAvailable: `-369.2` (arena) `+506.9` (head slabs) `+411.8 MiB` (layer slabs) = `+549.5 MiB`, vs `+283 MiB` for the layer-only release above.
- Compacted tensors equal the pack byte for byte, and drafts are bit-identical (`6/6` C=1 trees, chunked ingest / single pass / graph replay).
- The median C=1 draft step (1 new tap) is unchanged: `2,691.8 → 2,697.1 µs`.

### B. `ctx_v6/` (`libkimi_ctx_v6.a`) — Exact `1M` Sharded Context & Certified Sub-Page DSA Pruning

Measured on a single GB10 node (CUDA events; exact BF16 KV = **`5.53 GiB/rank`** per `1M` tokens across 6 Sparks vs `33.00 GiB/rank` replicated). `ctx_v6/test_ctx_v6` TEST 5 (warm, back-to-back, page-topic keys; Exhaustive and Pruned are both exact):

| Context Config | `M` | Exhaustive DSA | Pruned DSA (Pruned %) | Tree-MLA (6-Rank Merge) | Exactness |
|---|---:|---:|---:|---:|---|
| `8K` Replicated | 1 | `82.0 µs` | `82.1 µs` (`0.0%`) | `237.7 µs` (n/a) | `0/2048` diffs |
| `64K` Replicated | 8 | `533.1 µs` | `207.8 µs` (`90.2%`) | `322.6 µs` (n/a) | `0/2048` diffs |
| `262K` Replicated | 1 | `381.6 µs` | `169.4 µs` (`90.5%`) | `241.7 µs` (n/a) | `0/2048` diffs |
| **`1M` Sharded (1/6/rank)** | **1** | `294.0 µs` | **`155.1 µs`** (`90.5%`) | **`199.1 µs`** (`22.5 µs` / `4.3 µs`) | **`0/2048` diffs** |
| **`1M` Sharded (1/6/rank)** | **8** | `1,302.0 µs` | **`341.4 µs`** (`90.5%`) | **`334.3 µs`** (`22.5 µs`) | **`0/2048` diffs** |

How certified pruning works:

- It uses 64-token sub-pages: each sub-page stores an 8-bit box + ball certificate inside the page box (`400 B`, `1600 B/page`).
- Every code is checked against the exact device decode when it is built, so `min(box, ball)` per head remains a strict FP32 upper bound with rounding slack.
- Seeds are the top sub-pages by bound, followed by an exact seed threshold, a sub-page filter, and a persistent scorer over a compact work list.
- Scores are bit-identical to the strided pipeline.
- Metadata is `49.3 MiB/rank` (page + sub-page) at `1M` sharded and `98.5 MiB/rank` at `2M` (`+25.0` / `+50.0 MiB` over page bounds).

Cold-L2 A/B (`ctx_v6/bench_ctx_v6_prune`, 96 MiB L2 flush before every call, `v1.2.0` → this build; every case `0/2048` diffs on all M rows vs exhaustive):

| Keys | Context | `M` | `v1.2.0` pruned (pruned %) | Now pruned (pruned %) | Now exhaustive |
|---|---|---:|---:|---:|---:|
| page-topic | `1M` sharded r0 | 1 / 6 / 8 | `551` / `756` / `885 µs` (`90.5%`) | **`211` / `342` / `392 µs`** (`90.6%`) | `317` / `1,038` / `1,358 µs` |
| temporal (~85-tok topics) | `1M` sharded r0 | 1 / 6 / 8 | `825` / `3,138` / `3,956 µs` (`0.0%`) | **`199` / `369` / `415 µs`** (`87.6%`) | `315` / `1,039` / `1,364 µs` |
| temporal | `262K` replicated | 1 / 6 / 8 | `1,017` / `4,363` / `5,636 µs` (`0.0%`) | **`252` / `481` / `579 µs`** (`87.5%`) | `449` / `1,488` / `2,034 µs` |
| real L3 weights | `262K` replicated | 1 / 6 / 8 | `1,050` / `4,197` / `5,467 µs` (`0.0%`) | **`315` / `1,465` / `1,972 µs`** (`58.9` / `20.6` / `15.8%`) | `421` / `1,488` / `2,008 µs` |
| real L3 weights | `1M` sharded r0 | 1 / 6 / 8 | `825` / `2,965` / `3,728 µs` (`0.0%`) | `370` / `1,157` / `1,462 µs` (`~5%`) | `302` / `1,056` / `1,353 µs` |
| random (worst case) | `1M` sharded r0 | 1 / 6 / 8 | `801` / `2,949` / `3,687 µs` (`0.0%`) | `417` / `1,206` / `1,523 µs` (`0.0%`) | `337` / `1,046` / `1,366 µs` |

- Page-topic keys stay at `~90.6%`: one topic per 256-token page already makes page bounds as tight as per-block certificates can get.
- Where pruning cannot help (random, `~5%` real-weight at `1M`), the bound and seed pass cost up to `+270 µs` over the new exhaustive path, but every case is still `1.9–3.2×` faster than `v1.2.0`.
- "real L3 weights" projects synthetic topic hidden states through the real layer-3 indexer `wk` / `k_norm` / `wq_b` / `weights_proj`; it is not a long-context KV capture.

### C. `sched_v7/` (`libkimi_sched_v7.a`) — Continuous Batching (`C=1..16`) & Radix Prefix Cache

- **0-Byte KDA Pointer-Swap Commit:** **`4.2 µs`** mean latency (`0` bytes of `71 MiB/seq` KDA state copied).
- **8-Session Interleaved Batch vs Isolated Reference (6 survivors, 2 mid-flight cancellations):** `0` KDA bit-diffs, `0` conv bit-diffs, `0` MLA KV bit-diffs, `0` Philox RNG diffs, `0` leaked slots/pages.
- **Exact Prefix-Tree Cache (4 concurrent agents × `4K` shared prefix):** `3.29×` KV page reduction (`21` vs `69` pages), `0` KDA/conv/MLA KV bit-diffs vs cold prefill, `0` stalls on `32,768`-token (128-block) single-request soak with 16 KDA slots, `0` leaks across 100-cycle stress soak.
- **Sharded KV Pool Sizing (6× 128 GB GB10):** Verified `2.0M` exact BF16 (`~11.0 GiB/rank`), opt-in `2.5M` (`~13.8 GiB/rank`), scheduler address space up to `4.0M` (`22.09 GiB/rank`) on larger-RAM topologies.

- **`--turbo` Foveated-EDV provenance isolation (Test 7):**
  - A sequence marked by `sched_v7_seq_disable_prefix_publish` registers no further KV page or KDA checkpoint, at `256`-token prefill boundaries and decode boundaries alike, through `C=1 → C=2` batched `→ C=1` transitions (unmarked control: `4/4` blocks, marked: `2/4`).
  - A root-only commit onto a boundary before the mark still registers its block, and that block stays matchable with its KDA checkpoint.
  - The mark clears only on release and re-allocation of the slot.

### D. Default-Mode Z2B-MXFP8 Dense Decode Weights (Lossless)

Measured with `bench/test_z2b_engine_wire` on the real `pack_v6` shards (all layers in sequence, before and after boot compression; every entry point bit-identical):

| Tensor set | Rank | Before → after | Per decode step |
|---|---:|---|---|
| KDA `qkvg` + `f_a` + `b` (6-segment launch) | 4 | `273.5 → 247.9 µs`/layer (`M=6`) | together with `o_proj` and `lm_head`: `-1.8 / -2.2 / -2.5 ms` at `M=1 / 6 / 16` |
| `o_proj` | 4 | `66.6 → 63.5 µs`/layer | (included above) |
| `lm_head` shard | 4 | `885 → 761 µs` (`M=6`) | (included above) |
| MLA `q_a` + `kv_a` + `g_proj` + indexer `wk` | 3 | `141.3 / 141.5 / 143.7 → 126.5 / 125.5 / 129.1 µs`/layer (`M=1 / 6 / 16`) | `-0.35 / -0.38 / -0.35 ms` |
| MoE `up_proj` + layer-0 dense `gate` + `up` | 4 | `up_proj` `-2.0..-2.9 µs`/layer behind the decode L2 prefetch; dense `-36..-65 µs` | `-0.22..-0.31 ms` at `M=1 / 6` |

- **Boot and memory (rank 2, all sets):** `490` tensors Z2B (`1` kept MXFP8) in `2.64 s`, MemAvailable net `+681 MiB`. Live rank-0 boot in the `aebd6c1` `v1.3.0` benchmark session: `490` tensors, `6774.8 → 5947.7 MiB`, `2.75 s`.
- **Wide verification:** `-1.9 / -5.3 / -40.5 ms` per step at `24 / 48 / 64` rows (MoE `up_proj`: `+0.5 / -3.3 / -5.4 ms`).
- **Prefill** per 512-row chunk: `qkvg` `2020 → 1414 µs`, `up_proj` `157 → 108 µs`.
- **Kept MXFP8 (no faster from Z2B):** MoE `down_proj`, layer-0 dense `down`, MLA `q_b`, indexer `wq_b` and `weights_proj`.

### E. `--turbo` Weight Profile and Foveated-EDV MoE (Lossy)

**Profile `2` (HYBRID, default)**

- `69` KDA `qkvg` tensors `W4A8` (`e4m3 × e2m1`); `400` other dense tensors and `lm_head` `W6A8` (`e4m3 × e2m3`, native `sm_121a` FP6).
- W6 is about `10×` lower rel_L2 (`~100×` lower MSE) than W4 against MXFP8; see [turbo-w6a8.md](turbo-w6a8.md).
- Live boot: MXFP8 `7.03 GiB → W4 2.00 + W6 2.38 GiB` in `1.12 s`.
- `test_turbo_nvfp4 --pack-rank 2` frees `2.26 GiB`/rank (profile `0`: `3.26`, profile `1`: `1.35 GiB`).

**Foveated-EDV MoE** (`build/test_edv_moe`, `rank2.kimi`, `M=6`, synthetic sigmoid top-16 routing with `U ≈ 55.5`, `path_prob = 0.75^r`)

| Cap | Cold-L2 MoE per layer |
|---|---:|
| full (off) | `277.3 µs` |
| `36` (default) | `195.3 µs` |
| `32` | `185.4 µs` |
| `28` | `178.0 µs` |
| `24` | `144.2 µs` |

- The armed dispatch kernel takes `10.8 µs` (unarmed `5.1 µs`).
- Row 0 is bit-identical in `480/480` real-layer runs, and the kernel's rewritten ids and gates match the host reference bit for bit (`360` cases).
- Draft-row MoE rel_L2 vs full top-16 at cap `32`: `0.16` (row 1), `0.50–0.71` (rows 2..5).
- The end-to-end `--turbo` numbers in Sections 1–2 include EDV; its isolated end-to-end effect was not archived.

### F. `v1.4` alpha (component only, not measured end-to-end)

None of these has a 6-node run yet. Cold L2 means a read-only `256 MiB` flush before each timed call.

**Decode collectives** (`comm_v5/build/test_comm_v5 --bench-grid`, CX-7 loopback, p50, all outputs hash-identical
to `v1.3.0`)

| Collective | Rows | `v1.3.0` | `v1.4` alpha |
|---|---|---:|---:|
| `c_ms` (routed all-reduce + norm/quant) | `M=6` | `51.6 µs` | `43.8 µs` |
| `c_ms` | `M=16` | `95.9 µs` | `77.8 µs` |
| `c_ms` | `M=48` | `282.0 µs` (3 calls) | `181.8 µs` (1 call) |
| `c_attn` (BF16 all-reduce + residual) | `M=16` | `73.5 µs` | `70.2 µs` |
| `c_attn` | `M=48` | `181.6 µs` | `165.8 µs` |
| `c_aux` (shared-expert column reduce) | `M=48` | `148.0 µs` (3 calls) | `128.6 µs` (2 calls) |

**`--turbo` wide W4A8 rows** (`build/test_turbo_nvfp4`, `rank4.kimi`, real layer-1 slices, `M=48`)

| Tensor | `v1.3.0` (3 × 16-row launches) | `v1.4` alpha (one launch) | MXFP8 |
|---|---:|---:|---:|
| `kda_qkvg` | `430.9 µs` | `259.9 µs` | `337.8 µs` |
| `o_proj` | `116.6 µs` | `57.2 µs` | `79.7 µs` |
| `moe_down_proj` | `57.2 µs` | `30.5 µs` | `67.4 µs` |
| `moe_up_proj` | `51.0 µs` | `28.5 µs` | `66.4 µs` |

- WK8 / WK16 launches over `3–4` activation tiles were `1.3–2×` slower than 16-row launches (`qkvg` `M=48`:
  `876 / 577 µs`), so `49..64` rows run as two launches of up to `32` rows.

**`--turbo` BF16-wire `c_ms`** (`comm_v5` Test 17, 6-rank sim mesh, `M = 1..16`)

- The sum equals the host BF16 rank-order sum bit for bit on every rank; rel_L2 vs the FP32 sum `1.64–1.70e-3`.
- `5.4–5.8%` of the E4M3 outputs are one step off the FP32 path (dequantized rel_L2 `0.90–1.05e-2`).
- Wire bytes per row: `7,168 B` instead of `14,336 B`.

**`--turbo` arena placement** (`build/test_turbo_nvfp4 --pack-rank 4`, 6 keys summed at `M = 1 / 6 / 16 / 48`)

| Copy of the same tiles | Time |
|---|---|
| boot `cudaMalloc` arena | `906 / 916 / 934 / 2350 µs` |
| fresh `cudaMalloc` | `853 / 864 / 880 / 2303 µs` |
| fresh HOST_NUMA | `911 / 924 / 965 / 2439 µs` |
| fresh device VMM | `891 / 900 / 916 / 2334 µs` |

- Outputs are byte-identical on all four. Over three runs the HOST_NUMA copy took `0.94–1.05×` the boot arena's time:
  single allocations of the same type differ by up to `20%`, so page layout matters more than the type.
- MemAvailable gain of the conversion: `+2.38–2.39 GiB` (three runs) vs `+2.23 GiB` with HOST_NUMA arenas.

**Foveated-EDV verify-width sweep** (`build/test_edv_moe rank2.kimi`, `6` real layers, `16` contexts drawn at `M=12`
and reused as row prefixes)

| Rows | Full top-16 | Cap `36` | Cap `32` | Cap `36` rel_L2, renorm → off | Cap `32` rel_L2, renorm → off |
|---|---:|---:|---:|---|---|
| `M=6` | `280.4 µs` | `195.4 µs` | `185.2 µs` | `0.504 → 0.402` | `0.615 → 0.473` |
| `M=8` | `324.5 µs` | `196.4 µs` | `186.2 µs` | `0.590 → 0.459` | `0.675 → 0.512` |
| `M=10` | `363.5 µs` | `197.5 µs` | `188.2 µs` | `0.632 → 0.485` | `0.711 → 0.531` |
| `M=12` | `396.1 µs` | `198.6 µs` | `189.2 µs` | `0.666 → 0.505` | `0.742 → 0.547` |

- Per extra row over 92 layers: full top-16 `+1.774 ms`, cap `36` `+0.049 ms`, cap `32` `+0.061 ms`.
- Renormalization does not change latency or the per-row cosine (minimum `0.842 / 0.809 / 0.808 / 0.776` at cap
  `36`). Row 0 stayed bit-identical in all `2,688` runs.
- The archived `v1.3.0` `quick` runs give `4.05 ± 0.51 ms` per verified row with `--turbo` and `6.59 ± 0.46 ms` in
  default mode (least squares over `25` short-context prompts), so wider `--turbo` verifies still cost about `4 ms`
  per row outside the MoE.

**CompactExpertScales** (`build/test_compact_expert_scales rank5.kimi`, `13` sampled layers, served Pre/Post-WHT
decode path, two runs)

| Rows | Full | Compact |
|---|---|---|
| `M=1` | `95.94` / `95.69 µs` | `96.07` / `96.01 µs` |
| `M=6` | `427.79` / `427.38 µs` | `428.78` / `426.63 µs` |
| `M=16` | `1024.35` / `1025.51 µs` | `1025.29` / `1026.87 µs` |

- `-0.17%` to `+0.33%`, within run-to-run noise. `5303` parity checks, `0` failures.
- SEC_MOE `81.129 → 79.498 GiB`, file `99.10 → 97.35 GB`, MemAvailable after a bridge boot `+1.628` / `+1.732 GiB`.
- `build/kimi_pack_compact` converts `rank5.kimi` in `45.3 s` (`67.4 s` with `--verify`).

---

## 6. Archived Raw JSONs (`results/`)

Complete raw `speedbench` JSON outputs from `v1.5.1`, `v1.5.0`, `v1.4.0`, `v1.3.0`, `v1.2.0`, `v1.1.0`, `v1.0.0`, and earlier development checkpoints are retained under [`results/`](../results/):

| File | Suite | Build | Summary |
|---|---|---|---|
| [`kimi_fast_v151_quick.json`](../results/kimi_fast_v151_quick.json) | `quick` (`C=1`) | **`v1.5.1`** (`9527655`) | `35.21` med / `35.63` geo tok/s (`+7.0%` vs `v1.4.0`), `479.5 ms` TTFT, `30/30` guard, `2/2` sentinels |
| [`kimi_fast_v151_turbo_quick.json`](../results/kimi_fast_v151_turbo_quick.json) | `quick` (`C=1`, `--turbo`) | **`v1.5.1 --turbo`** (`9527655`) | `44.03` med / `44.43` geo tok/s (`+7.3%` vs `v1.4.0 --turbo`), `487.7 ms` TTFT, `30/30` guard, `2/2` sentinels |
| [`kimi_fast_v151_steady_state.json`](../results/kimi_fast_v151_steady_state.json) | `steady_state` (`C=1..16`, `256` tok) | **`v1.5.1`** (`9527655`) | `40.9 / 55.6 / 68.8 / 89.1 / 97.2` tok/s steady-state |
| [`kimi_fast_v151_longctx.json`](../results/kimi_fast_v151_longctx.json) | `longctx` (`4K..128K`) | **`v1.5.1`** (`9527655`) | `907.0` tok/s cold at `32K` |
| [`kimi_fast_v150_quick.json`](../results/kimi_fast_v150_quick.json) | `quick` (`C=1`) | **`v1.5.0`** (`33ae757`) | `33.25` med / `33.50` geo tok/s (`+1.1%`), `480.3 ms` TTFT, `30/30` guard, `2/2` sentinels (`0.301%` drift) |
| [`kimi_fast_v150_turbo_quick.json`](../results/kimi_fast_v150_turbo_quick.json) | `quick` (`C=1`, `--turbo`) | **`v1.5.0 --turbo`** (`33ae757`) | `41.06` med / `40.83` geo tok/s (`+0.1%` vs `v1.4.0 --turbo`), `480.0 ms` TTFT, `30/30` guard, `2/2` sentinels (`0.069%` drift) |
| [`kimi_fast_v150_steady_state.json`](../results/kimi_fast_v150_steady_state.json) | `steady_state` (`C=1..16`, `256` tok) | **`v1.5.0`** (`33ae757`) | `36.7 / 53.5 / 67.2 / 87.3 / 95.3` tok/s steady-state (`5/5` valid) |
| [`kimi_fast_v150_turbo_steady_state.json`](../results/kimi_fast_v150_turbo_steady_state.json) | `steady_state` (`C=1..16`, `--turbo`) | **`v1.5.0 --turbo`** (`33ae757`) | `41.1 / 57.4 / 71.7 / 85.2† / 95.6` tok/s |
| [`kimi_fast_v150_load.json`](../results/kimi_fast_v150_load.json) | `load` (`C=1..16`, `60 s`/`256` tok) | **`v1.5.0`** (`33ae757`) | `69/69` ok, `30.75 / 36.63 / 47.22 / 63.19 / 65.88` `block_tok_s` |
| [`kimi_fast_v150_turbo_load.json`](../results/kimi_fast_v150_turbo_load.json) | `load` (`C=1..16`, `--turbo`) | **`v1.5.0 --turbo`** (`33ae757`) | `76/76` ok, `36.64 / 40.60 / 51.29 / 63.82 / 71.43` `block_tok_s` |
| [`kimi_fast_v150_longctx.json`](../results/kimi_fast_v150_longctx.json) | `longctx` (`4K..128K`, `2` reps) | **`v1.5.0`** (`33ae757`) | `879 / 914 / 876 / 895 / 872 / 814` tok/s cold, cached `0.56–1.06 s` (`4K`: `2.50 s`, one of two repeats missed the cache), `24.0 / 24.5 / 23.7` tok/s decode |
| [`kimi_fast_v140_quick.json`](../results/kimi_fast_v140_quick.json) | `quick` (`C=1`) | **`v1.4.0`** (`362bee1`) | `32.90` med / `32.85` geo tok/s (`+11.6%`), `80.89 ms`/step (`-8.61 ms`), `479.2 ms` TTFT, `30/30` guard, `2/2` sentinels (`-1.342%` drift) |
| [`kimi_fast_v140_turbo_quick.json`](../results/kimi_fast_v140_turbo_quick.json) | `quick` (`C=1`, `--turbo`) | **`v1.4.0 --turbo`** (`362bee1`) | `41.02` med / `40.11` geo tok/s (`+16.4%` vs `v1.3.0 --turbo`), `67.13 ms`/step, `474.6 ms` TTFT, `30/30` guard |
| [`kimi_fast_v140_steady_state.json`](../results/kimi_fast_v140_steady_state.json) | `steady_state` (`C=1..16`, `256` tok) | **`v1.4.0`** (`362bee1`) | `37.0 / 52.0 / 63.9 / 88.1 / 96.0` tok/s steady-state (`+5.5%` to `+16.1%`, `5/5` valid) |
| [`kimi_fast_v140_turbo_steady_state.json`](../results/kimi_fast_v140_turbo_steady_state.json) | `steady_state` (`C=1..16`, `--turbo`) | **`v1.4.0 --turbo`** (`362bee1`) | `41.3 / 51.6 / 73.0 / 86.3† / 97.7` tok/s (`C=16` `342.4 ms`, `-52.1 ms`) |
| [`kimi_fast_v140_load.json`](../results/kimi_fast_v140_load.json) | `load` (`C=1..16`, `60 s`/`256` tok) | **`v1.4.0`** (`362bee1`) | `70/70` ok, `30.15 / 36.36 / 47.19 / 64.06 / 67.48` `block_tok_s` |
| [`kimi_fast_v140_turbo_load.json`](../results/kimi_fast_v140_turbo_load.json) | `load` (`C=1..16`, `--turbo`) | **`v1.4.0 --turbo`** (`362bee1`) | `75/75` ok, `37.30 / 38.87 / 49.67 / 63.21 / 72.30` `block_tok_s` |
| [`kimi_fast_v140_longctx.json`](../results/kimi_fast_v140_longctx.json) | `longctx` (`4K..128K`, `2` reps) | **`v1.4.0`** (`362bee1`) | `843 / 877 / 856 / 876 / 863 / 812` tok/s cold, `0.52–1.29 s` cached, `113.9 / 116.8 / 122.0 ms` decode |
| [`kimi_fast_v140_realmark_default.card.txt`](../results/kimi_fast_v140_realmark_default.card.txt) | `realmark` (`C=1, 2, 4`, `105K..332K`) | **`v1.4.0`** (`a1d725d` / `966d70c`) | RIPAL **`898.6` (`A+`)**, `C=1 731.1`, `C=2 918.1`, `C=4 1,081.0`, `48/48` `100% (A+)` ([realmark.md](realmark.md)) |
| [`kimi_fast_v140_realmark_turbo.card.txt`](../results/kimi_fast_v140_realmark_turbo.card.txt) | `realmark` (`C=1, 2, 4`, `--turbo`) | **`v1.4.0 --turbo`** (`a1d725d` / `966d70c`) | RIPAL **`874.3` (`A+`)**, `C=1 740.1`, `C=2 820.6`, `C=4 1,100.3`, `48/48` `100% (A+)` ([realmark.md](realmark.md)) |
| [`kimi_fast_v130_quick.json`](../results/kimi_fast_v130_quick.json) | `quick` (`C=1`) | `v1.3.0` (`4621a66`) | `29.47` med / `29.88` geo tok/s (`+4.8%`), `89.50 ms`/step (`-6.19 ms`), `494.5 ms` TTFT, `30/30` guard, `2/2` sentinels (`0.692%` drift) |
| [`kimi_fast_v130_turbo_quick.json`](../results/kimi_fast_v130_turbo_quick.json) | `quick` (`C=1`, `--turbo`) | **`v1.3.0 --turbo`** (`4621a66`) | `35.23` med / `35.23` geo tok/s (`+7.6%` vs `v1.2.0 --turbo`), `73.08 ms`/step, `547.1 ms` TTFT, `30/30` guard, `2/2` sentinels (`-0.15%` drift) |
| [`kimi_fast_v130_steady_state.json`](../results/kimi_fast_v130_steady_state.json) | `steady_state` (`C=1..16`, `256` tok) | **`v1.3.0`** (`4621a66`) | `35.0 / 44.8 / 58.9 / 83.6 / 89.3` tok/s steady-state (`-0.5%` to `+6.9%`) |
| [`kimi_fast_v130_turbo_steady_state.json`](../results/kimi_fast_v130_turbo_steady_state.json) | `steady_state` (`C=1..16`, `--turbo`) | **`v1.3.0 --turbo`** (`4621a66`) | `39.9 / 45.9 / 64.7 / 81.9 / 83.4` tok/s (`C=8` window not representative, see Section 2A) |
| [`kimi_fast_v130_load.json`](../results/kimi_fast_v130_load.json) | `load` (`C=1..16`, `60 s`/`256` tok) | **`v1.3.0`** (`4621a66`) | `64/64` ok, `28.13 / 34.47 / 46.37 / 60.77 / 61.98` `block_tok_s` |
| [`kimi_fast_v130_turbo_load.json`](../results/kimi_fast_v130_turbo_load.json) | `load` (`C=1..16`, `--turbo`) | **`v1.3.0 --turbo`** (`4621a66`) | `62/62` ok, `32.43 / 32.19 / 46.01 / 60.55 / 56.84` `block_tok_s` |
| [`kimi_fast_v130_longctx.json`](../results/kimi_fast_v130_longctx.json) | `longctx` (`4K..128K`) | **`v1.3.0`** (`4621a66`) | `875 / 880 / 849 / 866 / 854 / 809` tok/s cold (`-0.8%` to `+0.1%`), `0.42–1.38 s` cached |
| [`kimi_fast_v120_quick.json`](../results/kimi_fast_v120_quick.json) | `quick` (`C=1`) | `v1.2.0` | `28.12` med / `28.53` geo tok/s (flat vs `v1.1.0`), `95.69 ms`/step (`-1.71 ms`), `3.15%` sentinel drift, `30/30` guard |
| [`kimi_fast_v120_turbo_quick.json`](../results/kimi_fast_v120_turbo_quick.json) | `quick` (`C=1`, `--turbo`) | `v1.2.0 --turbo` | `32.74` med / `32.84` geo tok/s (`+16.4%`), `81.70 ms`/step, `30/30` guard, `2/2` sentinels (`0.253%` drift), `+3.3 GiB` RAM |
| [`kimi_fast_v120_load.json`](../results/kimi_fast_v120_load.json) | `load` (`C=1..16`, `60 s`/`256` tok) | `v1.2.0` | `62/62` ok, `27.07 / 32.78 / 43.58 / 59.37 / 59.94` tok/s `block_tok_s` |
| [`kimi_fast_v120_steady_state.json`](../results/kimi_fast_v120_steady_state.json) | `steady_state` (`C=1..16`, `256` tok) | `v1.2.0` | `32.8 / 45.0 / 57.2 / 81.9 / 85.4` tok/s steady-state (`+19.9%`–`+32.0%` vs `v1.1.0`) |
| [`kimi_fast_v120_turbo_steady_state.json`](../results/kimi_fast_v120_turbo_steady_state.json) | `steady_state` (`C=1..16`, `--turbo`) | `v1.2.0 --turbo` | `32.9 / 40.6 / 60.6 / 84.2 / 83.1` tok/s steady-state (`78.0 ms`/step @ `C=1`) |
| [`kimi_fast_v120_longctx.json`](../results/kimi_fast_v120_longctx.json) | `longctx` (`4K..128K`) | `v1.2.0` | `877 / 879 / 852 / 869 / 861 / 812` tok/s cold (`+16.9–22.8%`, `3.56×` @ `128K` vs `v1.0.0`, `1.02 s` cached) |
| [`kimi_fast_v110_quick.json`](../results/kimi_fast_v110_quick.json) | `quick` (`C=1`) | `v1.1.0` | `28.28` med / `28.81` geo tok/s, `501 ms` TTFT, `longctx` `24.68` (`+12.2%`), `30/30` guard |
| [`kimi_fast_v110_load.json`](../results/kimi_fast_v110_load.json) | `load` (`C=1..8`) | `v1.1.0` | `46/46` ok, `27.59 / 30.09 / 37.72 / 47.74` tok/s block agg (`+22–29%` at `C=2/4`) |
| [`kimi_fast_v110_longctx.json`](../results/kimi_fast_v110_longctx.json) | `longctx` (`4K..128K`) | `v1.1.0` | `750 / 749 / 726 / 716 / 701 / 662` tok/s cold (`2.91×` @ `128K`, `1.02 s` cached) |
| [`kimi_fast_v100_quick.json`](../results/kimi_fast_v100_quick.json) | `quick` (`C=1`) | `v1.0.0` | `27.99` med / `28.43` geo tok/s, `502 ms` TTFT, `30/30` guard |
| [`kimi_fast_v100_load.json`](../results/kimi_fast_v100_load.json) | `load` (`C=1..8`) | `v1.0.0` | `42/42` ok, `27.73 / 24.67 / 29.22 / 42.92` tok/s block agg |
| [`kimi_fast_v82_quick.json`](../results/kimi_fast_v82_quick.json) | `quick` (`C=1`) | `v0.8.2` | `20.95` med / `20.96` geo tok/s, `827 ms` TTFT, `30/30` guard |
| [`kimi_fast_v8_load.json`](../results/kimi_fast_v8_load.json) | `load` (`C=1..16`) | `v0.8.1` | `52/52` ok, `19.76 / 24.31 / 27.07 / 33.56` tok/s (`262K` repl.) |
| [`kimi_fast_v8_longctx.json`](../results/kimi_fast_v8_longctx.json) | `longctx` (`4K..32K`) | `v0.8.1` | `323–358` tok/s cold prefill (`262K` repl.) |
| [`kimi_fast_v7_quick.json`](../results/kimi_fast_v7_quick.json) | `quick` (`C=1`) | `v0.7.0` | `18.65` med / `19.30` geo tok/s, `848 ms` TTFT, `30/30` guard |
| [`kimi_fast_v6_prose_quick.json`](../results/kimi_fast_v6_prose_quick.json) | `prose` (`n=8`) | `v0.6` | `18.60` med / `18.71` geo tok/s, `884 ms` TTFT |
| [`kimi_fast_v4_b6_quick.json`](../results/kimi_fast_v4_b6_quick.json) | `quick` (`C=1`) | `v0.4.0` | `20.99` med / `22.28` geo tok/s, `2,166 ms` TTFT (`B=6` DSpark) |
| [`baseline_tessera_wave7a_quick.json`](../results/baseline_tessera_wave7a_quick.json) | `quick` (`C=1`) | Reference baseline | `18.48` med / `18.61` geo tok/s, `679 ms` TTFT, `66.7 s` boot |

---

## 7. Reproduce the `v1.5.1` runs

**What to set up first** (all in [running.md](running.md)):

- The same unified environment on all 6 nodes: `6.17.0-1032-nvidia`, NVIDIA driver `595.91.07` (Canonical-signed open
  modules), `2200 MHz` GPU clock cap, headless boot, and `rtprio 99` so the `comm_v5` proxy runs at `SCHED_FIFO` `50`
  (sections 12 to 14).
- The pinned weights, with the checksum commands passing (section 2), and the recommended drafter
  `firecrab-io/Kimi-K3.1-Pro-DSpark-exlr8-k1p5`.
- The `v1.5.1` build (plain `make`) on all 6 nodes, with matching SHA-256 (section 3). All end-to-end numbers were
  measured on `9527655`; the commits after it change documentation and the archived results only.
- A packed `rank{r}.kimi` with the recommended drafter on every node that passes
  `kimi_pack_v6 --verify ... --verify-tensors`, selected with `KIMI_FAST_PACK_DIR` (section 2, "Choose the drafter").
  Without a pack the engine keeps plain MXFP8 (no Z2B), which is not what we measured.
- `scripts/cluster_6x.sh` and `scripts/probe_steady_state.py` from this repository, and `speedbench` at commit `e95a638`
  (section 5).

**Tools.** `speedbench` is `0.3.0` at commit `e95a638b5f92d26cc0724e7941abb8053cde3e20`.

**One boot per mode.** Start a fresh cluster with `scripts/cluster_6x.sh start` (or `start --turbo`), run the
suites below against that one boot, count rank-log errors, and stop. `longctx` runs in default mode only.

Run the suites on rank 0's node (or through the tunnel), from the `speedbench` checkout:

```bash
cd ~/speedbench
LABEL=kimi_fast_v151          # kimi_fast_v151_turbo for the --turbo boot
URL=http://127.0.0.1:8199

# 1. Steady-state concurrent decode, C=1..16, using the current script with --legacy-prompts.
# Omit --legacy-prompts if running the script from the v1.5.1 tag.
# Exit status 1 means a stream failed. Rerun on a fresh boot.
python3 ~/kimi-fast/scripts/probe_steady_state.py --url "$URL" \
  --conc 1,2,4,8,16 --max-tokens 256 --legacy-prompts --out /tmp/${LABEL}_steady_state.json

# 2. Quick single-stream screen + 30-item quality guard
python3 -m speedbench run --url "$URL" --mode quick --label "$LABEL" \
  --metrics --quality-guard --out /tmp/${LABEL}_quick.json

# 3. Mixed-arrival load, C=1..16, 60 s per level (archived; see "Method notes (v1.5.1)" before comparing it)
python3 -m speedbench load --url "$URL" --conc 1,2,4,8,16 --duration 60 --max-tokens 256 \
  --label "$LABEL" --metrics --out /tmp/${LABEL}_load.json

# 4. Long-context cold and cached prefill + decode, 4K to 128K (default mode only)
python3 -m speedbench longctx --url "$URL" --contexts 4096,8192,16384,32768,65536,131072 \
  --decode-contexts 32768,65536,131072 --decode-tokens 256 \
  --label "$LABEL" --metrics --out /tmp/${LABEL}_longctx.json
```

Then save every rank log, count its error lines (ours had `0` on all 6 ranks in both boots), and stop the cluster. Run this on the
machine that holds `~/kimi-cluster.conf`. A log that cannot be read is reported as such, never as `0` errors:

```bash
cd ~/kimi-fast-tools
mkdir -p ~/kimi-run-logs
for r in 0 1 2 3 4 5; do
  if scripts/cluster_6x.sh --config ~/kimi-cluster.conf logs "$r" 1000000 >~/kimi-run-logs/rank$r.log; then
    printf 'rank %s: %s error lines\n' "$r" "$(grep -ciE 'fatal|error|segfault|abort|mismatch|cuda err' ~/kimi-run-logs/rank$r.log)"
  else
    echo "rank $r: log NOT read (node unreachable or log missing)"
  fi
done
scripts/cluster_6x.sh --config ~/kimi-cluster.conf stop
```

**Archiving.** The files under `results/` up to `v1.5.0` are the raw outputs with the client host name replaced by
`node-0` (`client.host` and `meta.client.host`; the `steady_state` files record no host). From `v1.5.1` on they are
copied unchanged, so they show the client host `spark-01`. No measured value was changed. The
`v1.0.0`–`v1.3.0` `speedbench` files carry the engine, version, commit, hardware and mode in `meta`. The `v1.4.0` and
`v1.5.0` `speedbench` files (`quick`, `load`, `longctx`) do not: their `meta` reads `unknown` for engine, version,
commit and hardware, and the `steady_state` files have no `meta`. Their commits (`362bee1` and `33ae757`) are stated
only in this document, so the files alone cannot show which build produced them. The three `C=8` / `C=16` load
repetitions of the `v1.5.0` check boot are quoted from its run log and are not archived.
