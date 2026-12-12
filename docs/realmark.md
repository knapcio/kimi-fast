# RealMark (`v1.4.0`)

**These cards are the `v1.4.0` measurement. The full RealMark suite was not re-run for `v1.5.0`, `v1.5.1`, `v1.5.2`
or `v1.6.0`.** The single-lane RealMark runs of the later releases (`v1.6.0`: `979.1` points default, `991.5` points at
`42.1 tok/s` in `461.3 s` with `--turbo` on `23f770d`; `v1.5.2`: `948.2` and `972.9`) are in
[benchmarks.md](benchmarks.md#v160-results) and the [changelog](../CHANGELOG.md).

Long-context agentic quality and multi-lane throughput measured with
[`kindlingai/realmark`](https://github.com/kindlingai/realmark) (`ripal-v19`, commit `957f600`) on the unified
6× NVIDIA DGX Spark cluster (`kimi-fast v1.4.0`, commit `a1d725d` / `libkimi_fast.so` `966d70c`,
`6.17.0-1032-nvidia`, driver `595.91.07`, `rtprio 99`, `2200 MHz` GPU clock cap, `1M` ctx / `2M` exact sharded BF16
KV pool).

Each lane starts at ~`73K` tokens of synthetic workspace history (`history_words=40000`) and grows to `83K–105K`
tokens while executing multi-step tool-calling tasks (`search_records` → `read_file` → deterministic word
transformations → `submit_result`). RealMark scores both **exact word accuracy (`Match %`, Grade `A+`–`F`)** and
**end-to-end throughput** across `C=1`, `C=2`, and `C=4` concurrent lanes (`105K`, `181K`, and `332K` live context).

## Summary (`Default` vs `--turbo`)

| Mode | Overall RIPAL Score | `C=1` Score · Decode · Match | `C=2` Score · Decode · Match | `C=4` Score · Decode · Match | Done |
|---|---:|---:|---:|---:|---:|
| **Default** *(lossless)* | **`898.6` (`A+`)** | `731.1` · `25.3 t/s` · **`100% (A+)`** | **`918.1`** · `34.6 t/s` · **`100% (A+)`** | `1,081.0` · `43.8 t/s` · **`100% (A+)`** | `48/48` |
| **`--turbo`** *(lossy)* | **`874.3` (`A+`)** | **`740.1`** · **`27.7 t/s`** · **`100% (A+)`** | `820.6` · **`36.3 t/s`** · **`100% (A+)`** | **`1,100.3`** · **`45.5 t/s`** · **`100% (A+)`** | `48/48` |

### Key findings

- **Quality (`48/48` tasks in both modes):** both Default (lossless) and `--turbo` (lossy W4/W6 + Foveated-EDV +
  BF16-wire `c_ms`) scored **`100% (A+)`** across every concurrency (`C=1`, `C=2`, `C=4`) with zero context rot from
  `77K` to `105K` tokens per lane (`332K` combined active context at `C=4`).
- **Decode scaling:** `--turbo` beat Default in total decode throughput at every concurrency (`27.7` vs `25.3 t/s` at
  `C=1`, `36.3` vs `34.6 t/s` at `C=2`, `45.5` vs `43.8 t/s` at `C=4`) and scored higher at both `C=1` (`740.1` vs
  `731.1`) and `C=4` (`1,100.3` vs `1,081.0`, finishing in `404.1 s` vs `413.5 s`).
- **Why Default won overall (`898.6` vs `874.3`):** at `C=2`, `--turbo` hit one cold prefill (`96.6 s`) on the opening
  turn of measured task `3/10` (`Prefill 182.2` vs `281.1 t/s`, wall time `579.2 s` vs `506.9 s`). This comes from
  `--turbo`'s intentional EDV prefix-cache provenance isolation (`no_prefix_publish` after committing a filtered draft
  row; see [internals.md](internals.md#why-it-is-lossy-and-how-that-is-contained)).
- **Stability:** `0` transient errors, `0` retries, `0/6` engine/CUDA/RDMA errors across all 6 ranks in both runs
  (`rank 0` logged only `4` normal client disconnects when RealMark cancelled filler tasks after the last lane
  finished), and `0` `roce_adp_retrans` across all 12 ConnectX-7 ports. Idle first-output latency stayed `0.40 s`
  before and after both runs.

## Probe comparison

| Probe check | Default | `--turbo` |
|---|---:|---:|
| Idle tiny request (median / p90) | `0.40 s / 0.40 s` | `0.40 s / 0.40 s` |
| Cold prime `73,242` tokens | `84.79 s` | `83.91 s` |
| Cached `73,216` + `512` fresh | `2.03 s` | `1.99 s` |
| Cached `73,216` + `2K` fresh | `3.84 s` | `3.76 s` |
| Prefix restore `1/8` (`~9K`) | `0.49 s` | `0.69 s` |
| Prefix restore `1/2` (`~36K`) | `0.76 s` | `0.60 s` |
| Prefix restore full (`73,216` cached) | `0.55 s` | `0.52 s` |
| Shallow decode | `29.5 t/s` | `36.3 t/s` |

## Full RIPAL cards

The cards are drawn from the raw card files, which hold the same content as plain text:
[`kimi_fast_v140_realmark_default.card.txt`](../results/kimi_fast_v140_realmark_default.card.txt),
[`kimi_fast_v140_realmark_turbo.card.txt`](../results/kimi_fast_v140_realmark_turbo.card.txt).

### Default (lossless)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/realmark_v140_default_dark.svg">
  <img alt="RealMark card, default mode: RIPAL score 898.6 (A+), 100% match at C=1, 2 and 4" src="img/realmark_v140_default_light.svg" width="848">
</picture>

### `--turbo` (opt-in, lossy)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/realmark_v140_turbo_dark.svg">
  <img alt="RealMark card, --turbo mode: RIPAL score 874.3 (A+), 100% match at C=1, 2 and 4" src="img/realmark_v140_turbo_light.svg" width="848">
</picture>

## How to reproduce

Start a fresh cluster with `scripts/cluster_6x.sh start` (default) or `start --turbo`, then run on rank 0:

```bash
git clone https://github.com/kindlingai/realmark.git ~/realmark
git -C ~/realmark checkout 957f600
cd ~/realmark

python3 -I ripal.py \
  --base-url http://127.0.0.1:8199/v1 \
  --model Kimi-K3.1-Pro-exlr8-k1p5 \
  --lanes 1 2 4 \
  --probe \
  --timeout 600 \
  --extra-body '{"chat_template_kwargs": {"enable_thinking": false}}' \
  --ui plain --color never \
  --output /tmp/kimi_fast_v140_realmark.json

python3 -I ripal.py --render /tmp/kimi_fast_v140_realmark.json --color never \
  --card-output /tmp/kimi_fast_v140_realmark.card.txt
```

- GitHub's code font misaligns the braille plots of a pasted card, so this page shows each card as an image:
  `python3 scripts/card_to_svg.py <card.txt> <card.svg> [--theme dark]`.
- `--timeout 600` avoids false initial-deadline timeouts during the cold `73K`-token history prefill across 2–4 lanes.
- `enable_thinking: false` is required for mechanical tool-calling runs (a sanity check with `reasoning_effort: "low"`
  spent `84%` of tokens thinking and timed out `0/2` Grade `F`).
