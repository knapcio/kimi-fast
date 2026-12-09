# RealMark (`v1.4.0`)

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

Raw card files: [`kimi_fast_v140_realmark_default.card.txt`](../results/kimi_fast_v140_realmark_default.card.txt),
[`kimi_fast_v140_realmark_turbo.card.txt`](../results/kimi_fast_v140_realmark_turbo.card.txt).

### Default (lossless)

```text
╭────────────────────────────────────────────────────────────────────────────────────────────────────╮
│ RealMark Results  ·  Kimi-K3.1-Pro-exlr8-k1p5  ·  temperature server default  ·  tool choice auto  │
│ RIPAL Score: 898.6  A+                                                                             │
│                                                                                                    │
│ C    Score  Decode (t/s)  Prefill (t/s)  Fixed (s)  Context (t)   Done  Time (s)  Think  Match (%) │
│ 1    731.1   25.3 (25.3)  259.6 (259.6)      1.00¹  105K (105K)  16/16    661.54     0%  100% (A+) │
│ 2    918.1   34.6 (17.3)  281.1 (140.6)      1.00¹   181K (90K)  16/16    506.88     0%  100% (A+) │
│ 4  1,081.0   43.8 (11.0)   302.8 (75.7)      1.00¹   332K (83K)  16/16    413.47     0%  100% (A+) │
│                                                                                                    │
│ Score  ·  Y: points ±1 task-adjusted SD           Total decode~  ·  Y: t/s ±1σ                     │
│ 1,200 │                                           49 │                                         ⢀⣀⣲ │
│       │                                              │              ⣀⡀      ⣀⣀⣀⣀⣀⠤⠤⠤⠤⠔⠒⠒⠒⠒⠊⠉⠉⠉⠉⠁ ⠼ │
│       │                                       ⣹   36 │        ⢀⣀⣀⠤⠤⠔⣺⡒⠒⠉⠉⠉⠉⠉                       │
│       │                                ⢀⣀⠤⠔⠒⠊⠉⣸      │⣤⡠⠤⠤⠒⠒⠊⠉⠁                                    │
│       │                         ⢀⣀⡠⠤⠒⠊⠉⠁          23 └⠉─────────────────────────────────────────── │
│       │                   ⣀⡠⠤⠔⠒⠊⠉                     C=1          C=2                         C=4 │
│   950 │            ⠈⣏⠤⠔⠒⠊⠉                                                                         │
│       │          ⡠⠔⠩⠧                             Total prefill~  ·  Y: t/s ±1σ                    │
│       │       ⣀⠔⠊                                 380 │                                          ⢲ │
│       │    ⣀⠔⠊                                        │             ⠐⡖                           ⢸ │
│       │⣀⢀⠤⠊                                       305 │⡤          ⣀⣀⣀⣇⣀⣀⣀⣀⠤⠤⠤⠤⠤⠤⠤⠤⠤⠔⠒⠒⠒⠒⠒⠒⠒⠒⠒⠉⠉⠉⠉⢹ │
│       │⣏⠁                                             │⡗⠒⠒⠊⠉⠉⠉⠉⠉⠉⠉   ⡇                           ⢸ │
│   700 └────────────────────────────────────────   230 └⠉────────────⠈⠉───────────────────────────⠉ │
│        C=1         C=2                      C=4        C=1          C=2                        C=4 │
│                                                                                                    │
│ Transformation by context (t)  ·  Y: mean %, x = match    Prefill by context (t)  ·  Y: t/s, C=1   │
│ 100 │⠈⠉⠉⠉⠉⠉⠉⠉⠉⠉⠉⠉⠉⠉⠉⠉⠉⠉⠉⠉⠉⠉⠉⠉⠉⠉⠉⠉⠉⠉⠉⠉⠉⠉⠉⠉⠉⠉⠉⠉⠉⠁   360 │    ⢠          ⣼      ⡀   ⡀                 │
│     │                                                 │ ⢠ ⢀⠏⡆⡜⡄   ⡎⠹⡀⢠⠃⡇⢰⡀  ⡜⢱  ⡰⢇  ⣀⡠⢆  ⡎⠉⠑⡆    ⡀ │
│  50 │                                             260 │ ⡇⡇⡜ ⢣⠇⠘⡄⡜⠉  ⡇⡎ ⡇⡇⠱⡀⡜  ⢇⢠⠃⢸ ⡔⠁ ⠘⡄⢸   ⢸ ⡰⢇⢠⠃ │
│     │                                                 │⠘ ⠱⠁ ⠈  ⠘    ⠸⠁ ⢱⠃ ⠱⠁   ⠃  ⡗⠁   ⠸⡜    ⠟ ⠘⡜  │
│   0 └──────────────────────────────────────────   160 └────────────────⠈────────────────⠁───────⠁─ │
│      77K                 91K               105K        77K                 91K                105K │
│                                                                                                    │
│ Prefill floor (C=1): 344 t/s + 1.00s ±0.13 a request, the low 10% line of 52 requests (p < 0.01).  │
│ Requests wait a median 0.38s above it.                                                             │
│ Fixed (s): what a request pays at any size, at most the C=1 fit's; the prefill rates leave it out. │
│ Probe (C=1 first output): 0.49s + fresh at 1,704 t/s, fitted to the fastest of 10 probe            │
│   conditions.                                                                                      │
│ Waits beyond it: C=1 median 1.60s, p90 3.21s · C=2 median 3.38s, p90 5.58s · C=4 median 5.59s, p90 │
│   8.99s.                                                                                           │
│ Idle first output: 0.40s before the benchmark, 0.40s after.                                        │
╰────────────────────────────────────────────────────────────────────────────────────────────────────╯
  ¹ Cache hits align to 256-token units (inferred). Partial-block tails may be re-prefilled.
```

### `--turbo` (opt-in, lossy)

```text
╭────────────────────────────────────────────────────────────────────────────────────────────────────╮
│ RealMark Results  ·  Kimi-K3.1-Pro-exlr8-k1p5  ·  temperature server default  ·  tool choice auto  │
│ RIPAL Score: 874.3  A+                                                                             │
│                                                                                                    │
│ C    Score  Decode (t/s)  Prefill (t/s)  Fixed (s)  Context (t)   Done  Time (s)  Think  Match (%) │
│ 1    740.1   27.7 (27.7)  343.3 (343.3)      1.19¹  105K (105K)  16/16    652.43     0%  100% (A+) │
│ 2    820.6   36.3 (18.1)   182.2 (91.1)      1.19¹   181K (90K)  16/16    579.22     0%  100% (A+) │
│ 4  1,100.3   45.5 (11.4)   324.8 (81.2)      1.19¹   332K (83K)  16/16    404.11     0%  100% (A+) │
│                                                                                                    │
│ Score  ·  Y: points ±1 task-adjusted SD           Total decode~  ·  Y: t/s ±1σ                     │
│ 1,200 │                                           51 │                                         ⢀⣀⣹ │
│       │                                       ⣹      │              ⣀⡀      ⣀⣀⣀⣀⣀⠤⠤⠤⠤⠔⠒⠒⠒⠒⠊⠉⠉⠉⠉⠁ ⣸ │
│       │            ⠠⡤                   ⢀⣀⠤⠔⠊⠉⠼   38 │       ⢀⣀⣀⡠⠤⠤⠔⣺⡒⠒⠉⠉⠉⠉⠉                       │
│       │             ⡇              ⣀⡠⠔⠒⠉⠁            │⣶⠔⠒⠒⠊⠉⠉⠁                                     │
│       │             ⡇        ⢀⡠⠤⠒⠊⠉               25 └──────────────────────────────────────────── │
│       │             ⡇  ⢀⣀⠤⠔⠒⠉⠁                        C=1          C=2                         C=4 │
│   850 │          ⣀⣀⠤⡧⠒⠊⠁                                                                           │
│       │⡤⢀⣀⡠⠤⠔⠒⠒⠉⠉   ⡇                             Total prefill~  ·  Y: t/s ±1σ                    │
│       │⠛⠁           ⡇                             420 │⡤                                         ⢹ │
│       │             ⡇                                 │⠛⠒⠒⠤⢄⣀⡀      ⢀⣀                 ⢀⣀⣀⣀⡠⠤⠤⠤⠔⠒⢺ │
│       │            ⠠⠧                             255 │      ⠈⠉⠒⠒⠤⢄⣀⡀⡇ ⢀⣀⣀⣀⡠⠤⠤⠤⠔⠒⠒⠒⠊⠉⠉⠉⠁         ⠚ │
│       │                                               │             ⠈⡏⠉⠁                           │
│   500 └────────────────────────────────────────    90 └─────────────⠈⠉──────────────────────────── │
│        C=1         C=2                      C=4        C=1          C=2                        C=4 │
│                                                                                                    │
│ Transformation by context (t)  ·  Y: mean %, x = match    Prefill by context (t)  ·  Y: t/s, C=1   │
│ 100 │⠈⠉⠉⠉⠉⠉⠉⠉⠉⠉⠉⠉⠉⠉⠉⠉⠉⠉⠉⠉⠉⠉⠉⠉⠉⠉⠉⠉⠉⠉⠉⠉⠉⠉⠉⠉⠉⠉⠉⠉⠉⠁   460 │           ⡞⡄         ⡄       ⡄    ⡀        │
│     │                                                 │⢀    ⢀    ⡸ ⠸⡀ ⡠⡀    ⢰⢣      ⢰⠙⣄  ⢠⠋⠢⡀      │
│  50 │                                             360 │⠈⢆⡠⠔⠉⠁⠣⠤⠲⡀⡇  ⢣⠜ ⠈⠢⠤⠲⡀⡎⢸ ⢀⠤⠒⠢⡀⡸  ⠉⠣⡜  ⢱   ⡀  │
│     │                                                 │ ⠈       ⠹          ⢳⠁ ⡷⠁   ⠈⠃    ⠁  ⠈⠦⢄⡔⠉⠂ │
│   0 └──────────────────────────────────────────   260 └─────────────────────────────────────────── │
│      77K                 91K               105K        77K                 91K                105K │
│                                                                                                    │
│ Prefill floor (C=1): 456 t/s + 1.19s ±0.46 a request, the low 10% line of 53 requests (p < 0.01).  │
│ Requests wait a median 0.57s above it.                                                             │
│ Fixed (s): what a request pays at any size, at most the C=1 fit's; the prefill rates leave it out. │
│ Probe (C=1 first output): 0.49s + fresh at 1,734 t/s, fitted to the fastest of 10 probe            │
│   conditions.                                                                                      │
│ Waits beyond it: C=1 median 2.54s, p90 3.21s · C=2 median 4.21s, p90 5.74s · C=4 median 5.98s, p90 │
│   8.78s.                                                                                           │
│ Idle first output: 0.40s before the benchmark, 0.40s after.                                        │
╰────────────────────────────────────────────────────────────────────────────────────────────────────╯
  ¹ Cache hits align to 256-token units (inferred). Partial-block tails may be re-prefilled.
```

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

- `--timeout 600` avoids false initial-deadline timeouts during the cold `73K`-token history prefill across 2–4 lanes.
- `enable_thinking: false` is required for mechanical tool-calling runs (a sanity check with `reasoning_effort: "low"`
  spent `84%` of tokens thinking and timed out `0/2` Grade `F`).
