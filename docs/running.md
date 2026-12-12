# Running `kimi-fast` on 6× NVIDIA DGX Spark

The short version: **download the weights, build, start six processes, check that it answers.** Sections 1 to 5
walk through that. Everything after is reference.

1. [What you need](#1-what-you-need)
2. [Download the weights](#2-download-the-weights)
3. [Build](#3-build)
4. [Launch](#4-launch)
5. [Check and benchmark](#5-check-and-benchmark)
6. [Modes: default and `--turbo`](#6-modes-default-and---turbo)
7. [Optional: NVMe prompt cache](#7-optional-nvme-prompt-cache)
8. [Memory rules on GB10](#8-memory-rules-on-gb10)
9. [Security](#9-security)
10. [API behavior notes](#10-api-behavior-notes)
11. [Runtime environment variables](#11-runtime-environment-variables)
12. [Reference environment](#12-reference-environment)
13. [Network fabric](#13-network-fabric)
14. [System settings](#14-system-settings)

For what the modes do under the hood, see [internals.md](internals.md). To run the benchmarks, match the reference
environment in sections 12 to 14 and use the commands in [section 5](#5-check-and-benchmark).

---

## 1. What you need

| | |
|---|---|
| **Hardware** | 6× NVIDIA DGX Spark (Blackwell GB10 `sm_121a`, 128 GB unified LPDDR5x per node) |
| **Network** | A dedicated, isolated dual-rail 200G ConnectX-7 RoCE fabric (e.g. MikroTik CRS812), plus a separate LAN or Tailscale for management. See [section 13](#13-network-fabric) |
| **Disk** | ~620 GB free per node for the weights (`605.1 GB` model + `4.96 GB` DSpark drafter). Add up to ~100 GB per node for the packed weights (`99 GB` for rank 3) |
| **Software** | CUDA Toolkit 13.0 or newer (`nvcc` supporting `sm_121a`, cuBLAS), `g++` (C++17), `libibverbs-dev`, `libpng-dev` (image input; `kimi-serve` loads libpng at run time) |
| **Build node only** | Rust `>= 1.88` (`cargo`; pinned via `rust-version = "1.88"` in `front/Cargo.toml`) |

You build on one node and copy `build/libkimi_fast.so` and `front/target/release/kimi-serve` to the other five.

### Install the packages

On every node. DGX OS ships CUDA under `/usr/local/cuda`, but `nvcc` is not on `PATH` by default:

```bash
sudo apt-get update
sudo apt-get install -y build-essential git curl python3-venv \
  libibverbs-dev rdma-core ibverbs-utils perftest libpng-dev
export PATH=/usr/local/cuda/bin:$PATH   # add to ~/.bashrc
nvcc --version                         # release 13.0 or newer
```

On the build node only. DGX OS has no Rust; install it per user with `rustup` (we built with `1.100.0`):

```bash
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | \
  sh -s -- -y --profile minimal --default-toolchain 1.100.0
. "$HOME/.cargo/env"
rustc --version && cargo --version
```

> **Do not use Linux kernel `7.0` yet.** DGX OS OTA `7.6.0` moves you to kernel `7.0.0-1019-nvidia`, and RoCE
> bandwidth collapses on it. Stay on `6.17.0-*-nvidia` and hold the kernel and driver packages. Details in
> [section 12](#linux-kernel-70-breaks-roce-bandwidth).

---

## 2. Download the weights

Run on all 6 nodes. The weights come straight from Hugging Face, under each checkpoint's upstream license
(see [NOTICE](../NOTICE)). Both repositories are public, so you need no token.

Our numbers were measured on these exact revisions:

| Repository | Revision | Size | Checked by |
|---|---|---|---|
| [`kindlingai/Kimi-K3.1-Pro-exlr8-k1p5`](https://huggingface.co/kindlingai/Kimi-K3.1-Pro-exlr8-k1p5) | `84b2e312cd722750104c1730ec89d468ef56760b` (2026-12-05) | `757` files, `605,138,989,304` bytes | the in-repo `SHA256SUMS` (`753` entries) |
| [`firecrab-io/Kimi-K3.1-Pro-DSpark-exlr8-k1p5`](https://huggingface.co/firecrab-io/Kimi-K3.1-Pro-DSpark-exlr8-k1p5) (recommended drafter) | `bc80f50e01b19c61a1d625f1ebdaaadeab2e5920` (2026-12-10) | `6` files, `4,959,978,195` bytes (`model.safetensors`: `4,959,959,778`) | the SHA-256 of `model.safetensors` below |
| [`Inferact/Kimi-K3.1-Pro-DSpark`](https://huggingface.co/Inferact/Kimi-K3.1-Pro-DSpark) (original drafter) | `50f5a10c9385fb9a225c534dda8f7a1f5ae87110` (2026-11-20) | `6` files, `4,959,973,895` bytes | the SHA-256 of `model.safetensors` below |

The later target revision `d288406` (2026-12-07) changes only `README.md`; every weight file is the same.

Install the Hugging Face CLI in a virtual environment (Ubuntu 24.04 refuses a system-wide `pip install`):

```bash
python3 -m venv ~/.venvs/hf
~/.venvs/hf/bin/pip install "huggingface_hub==2.6.0"
export PATH="$HOME/.venvs/hf/bin:$PATH"
hf version
```

Download the pinned revisions:

```bash
hf download kindlingai/Kimi-K3.1-Pro-exlr8-k1p5 \
  --revision 84b2e312cd722750104c1730ec89d468ef56760b \
  --local-dir ~/models/Kimi-K3.1-Pro-exlr8-k1p5

hf download firecrab-io/Kimi-K3.1-Pro-DSpark-exlr8-k1p5 \
  --revision bc80f50e01b19c61a1d625f1ebdaaadeab2e5920 \
  --local-dir ~/models/Kimi-K3.1-Pro-DSpark-exlr8-k1p5

# Optional: the original drafter, for comparison
hf download Inferact/Kimi-K3.1-Pro-DSpark \
  --revision 50f5a10c9385fb9a225c534dda8f7a1f5ae87110 \
  --local-dir ~/models/Kimi-K3.1-Pro-DSpark
```

### Check the weights

Do this on every node before you pack or launch. Both commands exit non-zero if any file is missing or different.

**Model.** `SHA256SUMS` lists `753` files: the `370` `*.safetensors` weight files, their `370` `hashes/**/*.sha256`
files, and `13` config, tokenizer, code and manifest files. Only `.gitattributes`, `LICENSE`, `README.md` and
`SHA256SUMS` itself are not covered. This reads every file with `O_DIRECT`, so it skips the page cache (`82 s` on
one of our nodes):

```bash
cd ~/models/Kimi-K3.1-Pro-exlr8-k1p5 &&
[ "$(grep -c . SHA256SUMS)" -eq 753 ] &&
awk '{print $1, $2}' SHA256SUMS | xargs -P 6 -n 2 bash -o pipefail -c \
  'h=$(dd if="$1" iflag=direct bs=16M status=none | sha256sum | cut -c1-64) && [ "$h" = "$0" ] || { echo "FAIL $1"; exit 1; }' &&
echo "OK: all 753 SHA256SUMS entries match" || { echo "target checkpoint check FAILED"; false; }
```

**Drafter.** Only the weight file is pinned by hash:

```bash
cd ~/models/Kimi-K3.1-Pro-DSpark-exlr8-k1p5 &&
echo "e625cbaa5e77233196205e3541ba7e2d83ec56fa7210b0d9831b13402c498cff  model.safetensors" | sha256sum -c

# the original drafter, if you downloaded it
cd ~/models/Kimi-K3.1-Pro-DSpark &&
echo "83a4f35d3a68fe69275b548a0658f687b5bddaf48f8201f999ef81b538f1fb5f  model.safetensors" | sha256sum -c
```

- `hf download --local-dir` also writes a `.cache/huggingface/` folder into each directory. It is not part of the
  checkpoint and is not checked.
- `sha256sum -c --quiet SHA256SUMS` checks the same `753` files, but it pulls ~600 GB through the page cache, which
  shares memory with the GPU. If you use it, run `sync && echo 1 | sudo tee /proc/sys/vm/drop_caches` afterwards.

### Pack the weights for a fast boot

Packing each node's share of the weights once into a `rank{r}.kimi` file lets the engine stream it straight into
GPU memory with `O_DIRECT`. That skips safetensors parsing and keeps the Linux page cache out of the way. A packed
cluster starts in about 20 s. The default lossless weight compression also needs a packed boot.

Packing is optional to run the engine, but **every published number was measured on packed weights**. Without them
the engine keeps plain MXFP8 (no Z2B) and you are not running the measured configuration.

Build `kimi_pack_v6` once on the [build](#3-build) node (`cd ~/kimi-fast-src && make -C pack_v6 -j$(nproc)`), copy `pack_v6/kimi_pack_v6` to the other five nodes (e.g. `~/bin/kimi_pack_v6`), then run it once on each node with its own rank:

```bash
mkdir -p ~/models/kimi-pack-v6

# Run once on each node with its corresponding RANK (0 through 5):
RANK=0
~/bin/kimi_pack_v6 \
  --model ~/models/Kimi-K3.1-Pro-exlr8-k1p5 \
  --dspark ~/models/Kimi-K3.1-Pro-DSpark-exlr8-k1p5 \
  --out ~/models/kimi-pack-v6/rank${RANK}.kimi \
  --rank "${RANK}"

# Then verify it. This streams the whole file into GPU memory, so run it on an idle node.
~/bin/kimi_pack_v6 --verify ~/models/kimi-pack-v6/rank${RANK}.kimi --verify-tensors
```

- `kimi_pack_v6` writes to a temporary file next to `--out` and renames it over `--out` only after the whole pack is
  written and synced to disk. Re-packing over an existing file keeps the old one intact until then, and a failed run
  (for example a full disk) removes the temporary file and leaves `--out` as it was. Re-packing therefore needs free
  space for a second copy (up to `~100 GB`) while it runs. `--out` must be a regular file path, not a symlink.
- A good file prints `[kimi_pack_v6 --verify] PASS <path> [DIRECT_VMM]` and exits `0`. Anything else prints
  `FAILED` and exits `1`. Do not launch a rank whose file did not pass.
- `--verify` checks the header, manifest and section checksums. `--verify-tensors` adds every per-tensor checksum.
- The engine re-checks the header, manifest and section checksums on every boot and refuses a corrupted file: the
  rank fails to start (see below).

At launch the engine looks for the packed file in this order:

1. `KIMI_FAST_PACK_DIR`, for example `export KIMI_FAST_PACK_DIR=~/models/kimi-pack-v6`
   (set it to `off`, `none` or `0` to skip packed loading)
2. `<model_dir>/rank{rank}.kimi`
3. `<model_dir>/../kimi-pack-v6/rank{rank}.kimi`

With `KIMI_FAST_PACK_DIR` set, only that directory is used. Otherwise the engine takes the first of 2 and 3 that
exists. Anything at that path counts as this rank's pack, including a directory or a dangling symlink.

- **No pack file** (or `KIMI_FAST_PACK_DIR=off`): the rank streams the safetensors checkpoint and logs a
  `[pack_v6 bridge] r<rank>: no pack at ...` line. This is not the measured configuration (see above).
- **A pack file that fails to load or validate** (read error, short file, checksum mismatch, wrong rank or world size,
  unsupported flags, missing tensor): the engine does **not** fall back. It logs a `[pack_v6 bridge] <path>: <reason>`
  line, then `pack <path> is present but failed to load or validate`, and `init` fails with an I/O error, so the rank
  does not start. Re-pack and `--verify` the file, remove it, or set `KIMI_FAST_PACK_DIR=off` to boot from the
  safetensors on purpose.

[`scripts/cluster_6x.sh`](#scripted-start-and-stop) checks for the files the same way before it starts anything.
Re-run `kimi_pack_v6` and `--verify` whenever you replace the source weights.

### Choose the drafter

Two public drafters work with this engine, and they are drop-in replacements for each other (same tensors, same
format):

- **[`firecrab-io/Kimi-K3.1-Pro-DSpark-exlr8-k1p5`](https://huggingface.co/firecrab-io/Kimi-K3.1-Pro-DSpark-exlr8-k1p5)**
  (recommended): Inferact's DSpark fine-tuned by firecrab-io (`@nakotobuse` on X) on completions of the `exlr8-k1p5`
  target. Against the original on the same build it decoded a RealMark lane at `33.0` instead of `32.1 tok/s` (score
  `926.1` vs `910.4`).
- [`Inferact/Kimi-K3.1-Pro-DSpark`](https://huggingface.co/Inferact/Kimi-K3.1-Pro-DSpark): the original drafter.

**A packed boot takes the drafter from the pack files.** `kimi_pack_v6 --dspark <dir>` writes the drafter into every
`rank{r}.kimi`, and a rank that boots from a pack uses that copy. `--draft` (and `KIMI_FAST_DSPARK`) only decides the
drafter of a boot without packs. To switch drafters on a packed cluster, pack into a new directory and point the
engine at it:

```bash
mkdir -p ~/models/kimi-pack-v6-k1p5d
RANK=0   # 0 through 5, once on each node
~/bin/kimi_pack_v6 \
  --model ~/models/Kimi-K3.1-Pro-exlr8-k1p5 \
  --dspark ~/models/Kimi-K3.1-Pro-DSpark-exlr8-k1p5 \
  --out ~/models/kimi-pack-v6-k1p5d/rank${RANK}.kimi \
  --rank "${RANK}"
~/bin/kimi_pack_v6 --verify ~/models/kimi-pack-v6-k1p5d/rank${RANK}.kimi --verify-tensors

# On every rank, before kimi-serve starts (an absolute path; the engine does not expand ~):
export KIMI_FAST_PACK_DIR=/home/$USER/models/kimi-pack-v6-k1p5d
```

With `scripts/cluster_6x.sh` put `CLUSTER_ENV=(KIMI_FAST_PACK_DIR=/home/<user>/models/kimi-pack-v6-k1p5d)` in the
config file. Pass the same drafter directory to `--draft` (`CLUSTER_DRAFT_DIR`), so that a boot without packs uses the
same drafter. A re-pack took about `115 s` per rank on our nodes. In the default mode the target verifies every draft
token, so the choice of drafter changes speed, not output.

### Optional: CompactExpertScales packs

A CompactExpertScales pack is about `1.63 GiB` smaller per rank, and the engine keeps that much more RAM free. Outputs
are **bit-identical (0 ULP)** to a full pack on every path. It is optional; full packs keep working.

- **What changes:** each routed expert's `gate_su`, `up_su` and `down_sv` scales are one value per 128-column block
  times a sign pattern shared by the whole layer. The compact layout stores just that: `1,035,520 B` per expert
  instead of `1,056,768 B`, plus a `4 KiB` sign table per layer. Every kernel rebuilds the exact F16 values.
- **Measured on `rank5.kimi`:** file `99.10 → 97.35 GB`, `+1.63–1.73 GiB` MemAvailable after boot, decode MoE latency
  `-0.17%` to `+0.33%` (noise).
- **Mixing is fine:** the startup digest and the `KIMIV807` NVMe cache key do not change, so ranks may use either
  layout. The engine reads the layout from the file header; there is no flag and no `KIMI_*` variable.

Convert an existing full pack (`--verify` loads the result through the `pack_v6` loader before it is published):

```bash
cd ~/kimi-fast-src && make build/kimi_pack_compact
./build/kimi_pack_compact ~/models/kimi-pack-v6/rank${RANK}.kimi /path/to/new/rank${RANK}.kimi --verify
```

- The source is only read. The converter checks every source checksum and the sign pattern of all `92` MoE layers,
  and refuses the whole pack if any expert deviates.
- The output is written to a temporary file next to the destination and moved into place only after every check
  passed. An existing destination is never overwritten, and a failed run leaves no file behind.
- To pack straight from the checkpoint, add `--compact-scales` to `kimi_pack_v6`. It packs the full layout to a
  temporary file next to `--out` first, so it needs that disk space for a while. `--out` must not exist.

---

## 3. Build

Build on one ARM64 DGX Spark. Set `CUDA_HOME=/path/to/cuda` if your CUDA Toolkit is not under `/usr/local/cuda`.

```bash
git clone https://github.com/knapcio/kimi-fast.git ~/kimi-fast-src
cd ~/kimi-fast-src
git checkout v1.6.0
export PATH=/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH

# Core CUDA/C++ engine (build/libkimi_fast.so); a plain make builds the measured configuration
make -j$(nproc)

# Rust OpenAI server (front/target/release/kimi-serve; requires Rust >= 1.88 and, for the default image input,
# libpng-dev: sudo apt-get install -y libpng-dev)
(cd front && cargo build --release --locked)

# Optional: server unit and mock-FFI integration tests
(cd front && cargo test --locked)
```

Then copy both files to the same place on every node and compare their checksums. All 6 must match;
`scripts/cluster_6x.sh` refuses to start otherwise.

```bash
for h in node-0 node-1 node-2 node-3 node-4 node-5; do
  ssh "$h" mkdir -p kimi-fast
  scp build/libkimi_fast.so front/target/release/kimi-serve "$h":kimi-fast/
done
for h in node-0 node-1 node-2 node-3 node-4 node-5; do
  ssh "$h" 'sha256sum kimi-fast/libkimi_fast.so kimi-fast/kimi-serve'
done
```

### Release build settings

- A plain `make` builds the `v1.6.0` default configuration. Nothing has to be passed to `make`.
- Every switch in `KIMI_DEFAULT_ON_SWITCHES` (`kimi_switches.mk`) can be turned off with `-D<NAME>=0`, for example
  `make EXTRA_CXXFLAGS=-DKIMI_WIDE_DECODE_FAST=0` for the `v1.5.1` wide verify kernels.
  `make 'EXTRA_CXXFLAGS=$(KIMI_ALL_OFF_FLAGS)'` turns all of them off for A/B runs
  ([internals.md](internals.md#default-build-switches)).
- All 6 ranks must use the same build.

Since `v1.6.0` the three serving switches default to `1`. In `v1.5.2` they were opt-in because of the review
findings below; five further review rounds fixed them for `v1.6.0`. With them on, the `28`-request follow-up workload
completed `28/28` and the burst test passed ([benchmarks.md](benchmarks.md#v160-results)).

| Switch | What it does | `v1.5.2` review finding |
|---|---|---|
| `KIMI_REPL_HEAD_DEMOTE` | Demotes the cached replicated head pages of long sequences when they finish | Eviction and admission defects under KV memory pressure |
| `KIMI_PARTIAL_TIP_CACHE` | Also caches the last, partly filled KV page and its KDA state, so a prefix hit can end inside a page | Eviction and admission defects under KV memory pressure |
| `KIMI_COALESCE_COLD_PREFIX` | Makes requests that share an uncached prefix wait for the first one to fill the cache | A waiting request can be held for the first request's whole decode |

Their decision-policy bits: [v151-switches.md](v151-switches.md#decision-policy-sched_v7sched_policy_versionh).

The other switches that `v1.6.0` turns on by default:

| Switch | What it does | Where |
|---|---|---|
| `KIMI_PREFILL_DSA_THRESH` | Sharded prefill selects DSA keys in two stages from `8,192` tokens (was `16,384`) and prunes pages by score bounds only above `32,768` keys (was `8,192`). The selection is exact either way; cold prefill is `2.0–4.2%` faster at `14K–58K` tokens | [internals.md](internals.md#prefill-dsa-thresholds) |
| `KIMI_MLA_MIRROR_COMPACT` | Two-tier local MLA mirror up to `32,768` tokens | [section 8](#8-memory-rules-on-gb10) |
| `KIMI_VISION` | Image input, active only with `vision.kimi` | [section 8](#image-input) |
| `KIMI_WIDE_COPY_ADAPTIVE` | When the output copies earlier text, the engine bets on one wide verify step of up to `64` rows. It now sizes that bet per sequence (`24` to `64` rows, the exact legal width, or no bet) to maximise expected accepted tokens per millisecond, from the sequence's recent kept lengths and a step-cost table by row count and context band; after eight narrow steps it tries a full-width bet again. Lossless; `-DKIMI_WIDE_COPY_FIXED_CAP=32` or `64` fixes the cap. RealMark lane 1 (default mode) `952.9 → 979.1` points against the same build without it | [internals.md](internals.md#adaptive-wide-copy-bets) |
| `KIMI_TURBO_DECODE_DYNK`, `KIMI_TURBO_EDV_SPECIAL_GUARD` | `--turbo` only: adaptive expert pruning on draft rows, full experts at control tokens | [section 6](#--turbo) |

### Helper scripts

`scripts/cluster_6x.sh` and `scripts/probe_steady_state.py` are part of the tag and do not depend on the engine
build. The commands in this guide run them from a checkout at `~/kimi-fast-tools`, on the machine you run
`cluster_6x.sh` from and on rank 0's node:

```bash
git -C ~/kimi-fast-src worktree add ~/kimi-fast-tools v1.6.0                    # next to the build checkout
git clone --branch v1.6.0 https://github.com/knapcio/kimi-fast.git ~/kimi-fast-tools  # anywhere else
```

---

## 4. Launch

Before you start, read the [memory rules](#8-memory-rules-on-gb10): never launch while a big download or copy is
running on a node.

### Peers and RDMA devices

- **`--peers`:** comma-separated `IPv4:port` endpoints in rank order (index 0 = `--rank 0`, ..., index 5 =
  `--rank 5`). Always give the bootstrap port (e.g. `:29500`) on every entry.
- **`--verbs`:** exactly two comma-separated `<ib_dev>[:<gid_idx>]` entries, rail 0 then rail 1, for your two
  ConnectX-7 RoCE rails. Each rail uses its own GID index, a decimal `0`–`255`. An omitted index means `3` on rail 0
  and rail 0's index on rail 1. Startup fails on a single entry, more than two entries, an empty device name, a
  malformed index (`dev:`, `dev:4x`, `dev:-1`, `dev:256`), or an index that holds an all-zero GID. The engine checks
  `--verbs` when it initialises the RDMA layer, which happens on every launch with more than one rank and a
  non-empty `--peers`; an explicit empty `--verbs ""` there is rejected. Single-rank runs ignore `--verbs`. Find the
  device names and RoCE v2 GID indices on each Spark with `ibv_devinfo -v`, or `rdma link show` and `show_gids`
  ([section 13](#find-the-roce-gid-index)).

### Scripted start and stop

[`scripts/cluster_6x.sh`](../scripts/cluster_6x.sh) starts, stops and checks all 6 ranks over SSH. It launches
exactly what our benchmark runs used: the recommended profile below, no `KIMI_*` overrides, and a per-node watchdog
that stops the rank if `MemAvailable` drops below `1500 MiB`.

Run it from any machine that can `ssh` to the 6 nodes (bash `3.2` or newer). The nodes need `curl` and `setsid`.

Put your settings in a config file. The built-in defaults are placeholders:

```bash
cd ~/kimi-fast-tools
cat > ~/kimi-cluster.conf <<'CONF'
CLUSTER_HOSTS="node-0 node-1 node-2 node-3 node-4 node-5"   # 6 distinct ssh targets in rank order
CLUSTER_PEERS="192.0.2.11:29500,192.0.2.12:29500,192.0.2.13:29500,192.0.2.14:29500,192.0.2.15:29500,192.0.2.16:29500"
CLUSTER_VERBS="rocep1s0f0:3,roceP2p1s0f0:3"
CLUSTER_SERVE_BIN="~/kimi-fast/kimi-serve"
CLUSTER_LIB="~/kimi-fast/libkimi_fast.so"
CLUSTER_MODEL_DIR="~/models/Kimi-K3.1-Pro-exlr8-k1p5"
CLUSTER_DRAFT_DIR="~/models/Kimi-K3.1-Pro-DSpark-exlr8-k1p5"
# Packs with the recommended drafter in their own directory (section 2, "Choose the drafter"):
# CLUSTER_ENV=(KIMI_FAST_PACK_DIR=/home/<user>/models/kimi-pack-v6-k1p5d)
# Our runs set none of these:
# CLUSTER_ENV=(KIMI_FAST_TIMING=1)
# CLUSTER_EXTRA_ARGS=(--nvme-cache-dir /var/cache/kimi-nvme)
CONF
```

Then:

```bash
scripts/cluster_6x.sh --config ~/kimi-cluster.conf --dry-run start   # print the 6 commands and checks, run nothing
scripts/cluster_6x.sh --config ~/kimi-cluster.conf start             # default (lossless) mode
scripts/cluster_6x.sh --config ~/kimi-cluster.conf status            # pid, watchdog and free RAM per rank, rank-0 /health
scripts/cluster_6x.sh --config ~/kimi-cluster.conf logs 0 50         # last 50 lines of rank 0's log
scripts/cluster_6x.sh --config ~/kimi-cluster.conf stop
scripts/cluster_6x.sh --config ~/kimi-cluster.conf start --turbo     # opt-in lossy mode on all 6 ranks
```

The API stays on rank 0's loopback. From another machine, use `ssh -L 8199:127.0.0.1:8199 node-0`.

**Before it starts anything**, `start` checks all 6 nodes. Nothing starts if a check fails:

- `kimi-serve` and `libkimi_fast.so` exist and have the same SHA-256 on every node.
- The model's `config.json`, the drafter's `model.safetensors` and the rank's packed file exist. It looks for the
  packed file in the same order as the engine and prints the path it found. Set `CLUSTER_REQUIRE_PACK=0` to allow a
  start without one. Something at the pack path that is not a readable regular file (for example a dangling symlink)
  always stops the start, because the engine would refuse it.
- The 6 hosts are distinct, and every peer is a valid `IPv4:port`.
- No rank is already running, and every node has `MemAvailable >= 100 GiB`.

It does not checksum the weights or the packed files; [section 2](#check-the-weights) does that.

**While starting**, each node must confirm within `10 s` that its rank and watchdog are running. `start` then polls
rank 0's `/health_generate` for up to `300 s` (`CLUSTER_HEALTH_TIMEOUT`) and checks every `10 s` that all 6 ranks
are still alive. If anything fails, or `start` is interrupted, it prints the last log lines and stops the ranks it
started.

**Good to know:**

- `stop` sends SIGTERM, waits `10 s` (`CLUSTER_STOP_TIMEOUT`), then sends SIGKILL.
- `stop`, `status` and `logs` exit non-zero on any failure. `status` needs all 6 ranks running and rank 0's
  `/health` returning `200`.
- Pid files and logs live in `~/.cache/kimi-fast-cluster` on each node (`CLUSTER_RUN_DIR`, mode `700`). Logs stay
  after `stop`; the next `start` overwrites them.
- A pid is only signalled if its process start time and command line still match, so a reused pid is never killed.
- The config file is parsed, not executed: one `NAME=value` or `NAME=(word ...)` per line, no `$`, backquotes,
  backslashes or globs. Quote values that start with `~/`.
- `CLUSTER_ENV` and `CLUSTER_EXTRA_ARGS` are bash arrays and can only be set in the config file.
- `scripts/cluster_6x.sh help` lists every setting.

### Start by hand

Ranks 1 to 5 are followers and bind **no HTTP port**. Rank 0 serves the HTTP/SSE API on `127.0.0.1:8199`.

```bash
# Example RFC 5737 documentation IPv4s — replace with your 6 isolated RoCE peer IPv4:port endpoints
PEERS="192.0.2.11:29500,192.0.2.12:29500,192.0.2.13:29500,192.0.2.14:29500,192.0.2.15:29500,192.0.2.16:29500"
VERBS="rocep1s0f0:3,roceP2p1s0f0:3"

# Recommended v1.6.0 launch profile
RANK=0
./front/target/release/kimi-serve \
  --model ~/models/Kimi-K3.1-Pro-exlr8-k1p5 \
  --draft ~/models/Kimi-K3.1-Pro-DSpark-exlr8-k1p5 \
  --lib ./build/libkimi_fast.so \
  --host 127.0.0.1 --port 8199 \
  --rank "${RANK}" --peers "$PEERS" --verbs "$VERBS" \
  --max-model-len 1048576 --kv-cache-tokens 2097152 \
  --max-batch-rows 4096 --spec-len 8

# Ranks 1..5 (nodes 1..5): identical command with RANK=1 .. RANK=5
```

### What the size flags mean

| Flag | Recommended | Meaning |
|---|---|---|
| `--max-model-len` | `1048576` | The context cap for one request. CLI default is `262144` |
| `--kv-cache-tokens` | `2097152` | The shared KV pool for all running requests and cached prompts. Defaults to `--max-model-len` |

- The two are enforced independently: a request can never exceed `--max-model-len`, whatever the pool size.
- With the recommended profile you get `C=1..16` continuous batching and a 256-token prefix cache.
- **Bigger pool (opt-in):** use `--kv-cache-tokens 2621440` on all 6 ranks for a 2.5M-token pool. A request is still
  capped at 1M.

### Upgrading to `v1.6.0`

Upgrade all 6 ranks together. At startup every rank compares its startup digest (the build and launch settings
that all ranks must share) with rank 0's and refuses to serve on any difference. Default `v1.5.2` and `v1.6.0` builds
differ, so a mixed cluster does not start. The rejecting rank logs
`Startup config digest MISMATCH vs rank 0, differing fields:` followed by one line per field. A `v1.6.0` build with
image input also uses a new transport hello, so it fails even earlier against an older rank.

1. Stop all 6 ranks.
2. Install `libpng-dev` on the build node and make sure libpng is present on every node (section 1).
3. Put the same `v1.6.0` `libkimi_fast.so` and `kimi-serve` on every node.
4. Optional: build `vision.kimi` and put it next to rank 0's pack for image input ([section 8](#image-input)).
   Existing `pack_v6` files keep working without repacking.
5. Start them together.

These changes can affect an existing setup:

- **NVMe prompt cache:** both modes have new cache keys (the partial-tip cache in default mode; the expert-pruning
  policy and the special-token guard in `--turbo`). After the upgrade the disk cache starts cold; `v1.5.2` entries
  are not read ([section 7](#7-optional-nvme-prompt-cache)).
- **Memory:** the local MLA mirror reserves `270 MiB` per rank at boot instead of `432 MiB`, and allocates up to
  `864 MiB` more on demand above `16,384` tokens. With `vision.kimi`, rank 0 holds `853 MiB` of image-tower weights
  plus up to about `450 MiB` of working buffers while images are served; we measured `5,030 MiB` free on rank 0
  after boot ([section 8](#8-memory-rules-on-gb10)).
- **Serving:** the partial-tip cache, replicated head-page reclaim and cold-prefix coalescing are on
  ([section 3](#release-build-settings)). A follow-up turn can now hit the cache inside a partly filled page.
- **Wide-copy bets:** wide verify steps on copied text are sized per sequence (lossless). The decision-policy
  revision is now `222`; the NVMe keys do not depend on it.
- **`--turbo`:** draft rows prune experts adaptively, and the library needs the tokenizer's control-token IDs at init
  (`kimi-serve` passes them).

From `v1.5.1` (these came with `v1.5.2`):

- **NVMe prompt cache:** the default build has a new cache key, because the wide verify kernels are now part of it.
  After an upgrade from a default `v1.5.0` or `v1.5.1` build the disk cache starts cold; the old entries are not read
  ([section 7](#7-optional-nvme-prompt-cache)).
- **Memory:** no new reservations. The local MLA mirror covered contexts from `2,304` tokens and still reserved
  `432 MiB` per rank.
- **Outputs:** default mode stays lossless, but `T=0` outputs can differ from `v1.5.1` where a one-stream verify step
  has more than `16` rows: `27` of `30` `speedbench quick` outputs were identical.

From `v1.5.0` or `v1.4.0` (these came with `v1.5.1`):

- The `StartupDigest` wire magic is `KIMIV819` (`v1.4.0`: `KIMIV817`, `v1.5.0`: `KIMIV818`) and the digest is `240`
  bytes, so a cluster that mixes them with `v1.5.1` or later fails at the startup handshake.
- With `--turbo` the NVMe cache key includes the tensor-core and FP16 kernels, so `--turbo` entries written by an
  older release are not read; delete them to free the space.

From `v1.4.0` only (these came with `v1.5.0`):

- A `rank{r}.kimi` that is present but does not load or validate now stops that rank instead of falling back to the
  safetensors ([section 2](#pack-the-weights-for-a-fast-boot)).
- `--verbs` needs exactly two `<dev>[:<gid>]` entries ([section 4](#peers-and-rdma-devices)).
- Clients must send the served model id or omit `model`; any other name gets `404`
  ([section 10](#10-api-behavior-notes)).
- The meaning of `usage.step_stats.steps` changed: it now counts root-only decode steps and no longer counts the
  prefill token, so tokens per step computed from it are not comparable with `v1.4.0`.
- The remote-KV row cache ([internals.md](internals.md#remote-kv-row-cache)) reserves about `174 MB` more per rank at
  boot.

---

## 5. Check and benchmark

### Is it alive?

```bash
curl -s http://127.0.0.1:8199/health
curl -s "http://127.0.0.1:8199/health_generate?timeout_ms=10000"
curl -s http://127.0.0.1:8199/v1/models
curl -s http://127.0.0.1:8199/metrics
```

| Endpoint | What it tells you |
|---|---|
| `/health` | The engine handle is initialized and not latched unhealthy. It does not prove the cluster can generate |
| `/health_generate` | A real 1-token generation went through the whole cluster in time |

`/health_generate` in detail:

- It submits a real 1-token greedy generation (`max_tokens=1`, `temperature=0`) through the same scheduler and engine
  path as normal requests.
- **Success:** `200 {"status":"ok","elapsed_ms":...,"timeout_ms":...,"generated_tokens":...}` when it completes within
  `timeout_ms`.
- **Failure:** `503 {"status":"unhealthy","error":...,"elapsed_ms":...,"timeout_ms":...}` when the engine is latched
  unhealthy, the generation reports an error, or it does not finish in time (for example a hung rank or stalled
  collective).
- `timeout_ms` defaults to `10000` and is clamped to `100..=120000`. A non-integer value returns `400`.

How probes share the engine with real traffic:

- Probes bypass the HTTP in-flight cap, are not counted in `/metrics` request/token counters, and never block
  `/health`.
- At most `4` probes exist at once. One more is rejected immediately with `503`
  (`"too many health probes in flight"`) instead of waiting, so probes cannot tie up HTTP connections.
- In continuous-batching mode a probe is admitted ahead of queued regular requests, but at most `2` probes in a row
  while a regular request is waiting. The next free slot then goes to that request, so probes cannot starve real
  traffic.
- A probe still needs a free sequence slot. If all slots stay busy with long generations for longer than
  `timeout_ms` but the scheduler completed batch steps meanwhile, it reports
  `200 {"status":"busy","detail":...,"elapsed_ms":...,"timeout_ms":...}`: the engine is healthy and making progress.
  If no batch step completed while it waited, it reports `503`.
- In single-stream mode the probe waits for the engine like any other request.
- A long prompt does not hold the engine for its whole prefill: in batched mode the engine returns to the scheduler
  after every prefill chunk, so a probe (or any other request) sent during a long prefill is admitted between two
  chunks.

What happens on a timeout:

- The probe is cancelled and the HTTP request returns `503` right away.
- The probe keeps its place in the `4`-probe limit until the engine actually drops it. In batched mode that is after
  the scheduler's next cancellation sweep; in single-stream mode, when the native generation call returns.
- If the engine is stuck inside a native call (for example a hung collective), timed-out probes stay counted. Later
  probes then get an immediate `503`, so probes cannot pile up behind the stall.
- Sequence slots are never leaked: they are released as soon as the scheduler regains control.

### Benchmarks with `knapcio/speedbench`

We use [`knapcio/speedbench`](https://github.com/knapcio/speedbench) `0.3.0`, pinned to commit `e95a638`. It is
Python 3 standard library only, so there is nothing to install:

```bash
git clone https://github.com/knapcio/speedbench.git ~/speedbench
git -C ~/speedbench checkout e95a638b5f92d26cc0724e7941abb8053cde3e20
```

Run the clients on rank 0's node, or through an SSH tunnel. Run them from the `speedbench` checkout, or set
`PYTHONPATH=~/speedbench`:

```bash
# Quick single-stream screen (30 prompts + 2 sentinels) + 30-item quality guard:
python3 -m speedbench run --url http://127.0.0.1:8199 --mode quick --metrics --quality-guard

# Single-arm full 73-prompt evaluation
# (for publishable interleaved A/B verdicts, pass two --arm A=URL --arm B=URL flags and run `compare`):
python3 -m speedbench run --url http://127.0.0.1:8199 --mode full --metrics

# Multi-concurrency continuous batching load test (c=1,2,4,8,16):
python3 -m speedbench load --url http://127.0.0.1:8199 --conc 1,2,4,8,16 --metrics

# Long-context cold & prefix-cached evaluation (4K -> 128K):
python3 -m speedbench longctx --url http://127.0.0.1:8199 --contexts 4k,8k,16k,32k,64k,128k --reps 1 --metrics
```

The steady-state concurrency probe is [`scripts/probe_steady_state.py`](../scripts/probe_steady_state.py), also
standard library only. It rotates prompts across waves by default. Pass `--legacy-prompts` to reproduce runs that
used the older fixed sets.

```bash
python3 ~/kimi-fast-tools/scripts/probe_steady_state.py --url http://127.0.0.1:8199 \
  --conc 1,2,4,8,16 --max-tokens 256 --out steady_state.json
```

The release results and method are in [benchmarks.md](benchmarks.md). The archived `v1.5.1` run order is in
[benchmarks.md, section 7](benchmarks.md#7-reproduce-the-v151-runs).

---

## 6. Modes: default and `--turbo`

| | Default | `--turbo` (opt-in) |
|---|---|---|
| Output contract | lossless: `0`-ULP vs MXFP8, `KL = 0` | lossy dense weights, BF16-wire `c_ms`, lossy `C=1` draft rows |
| Dense decode weights | Z2B-MXFP8 (`490` tensors, lossless; up to `1968 MiB` in GB10 display carve-out) | profile `2`: `W4A8` KDA `qkvg` (`69`), `W6A8` other `400` + `lm_head` |
| MoE in `C=1` tree verify | full top-16 per row | Foveated-EDV, `<= 36` unique experts per layer, row 0 exact; each draft row then keeps the experts holding an adaptive `85–60%` share of its router weight; rows at control tokens keep all `16` |
| DSpark drafter | draft-only `W6A8` layers + compact `w_fc` head + per-sequence Top-2 margin IRLS | same + EDV-aware verify horizon |
| Prefix caches | every request publishes | requests that commit a filtered draft row stop publishing |
| Attention in prefill and decode | exact kernels | MLA on BF16 tensor cores; DSA scoring on tensor cores up to `65,536` local keys per rank |
| `speedbench quick` (6× Spark, `v1.6.0`) | `35.16` tok/s, TTFT `486.5 ms` | `45.70` tok/s, TTFT `498.7 ms` |

The `speedbench quick` figures come from the `v1.6.0` release build ([benchmarks.md](benchmarks.md#v160-results)).

### Default mode

There is nothing to switch on. Without `--turbo`, a packed boot re-encodes the large dense weights losslessly
(Z2B-MXFP8), and outputs are **bit-identical (0 ULP)** to plain MXFP8 on every path. There is no flag and no
`KIMI_*` variable, and `rank{r}.kimi` files are unchanged. Details: [internals.md](internals.md#default-mode-lossless-z2b-mxfp8-weights).

### `--turbo`

`--turbo` trades accuracy for decode speed. It is **off by default**.

- **All or none:** pass `--turbo` on **all 6 ranks** or on none, with libraries built for the same profile. Ranks with
  mismatched settings fail the startup digest.
- **Matching library:** `--turbo` needs a `libkimi_fast.so` that exports `kimi_fast_init_v2`. `kimi-serve` refuses to
  start with `--turbo` against an older library instead of silently booting the default weights.
- **One per process:** one `--turbo` engine per process.
- **No repack:** `rank{r}.kimi` files are unchanged; the weights are converted on the GPU at boot.
- **Quality:** run your own quality gate (KLD / `speedbench --quality-guard`) before you rely on it.

Three things are fixed when you build the library, not at launch:

| Build option | Default | Values |
|---|---|---|
| `make EXTRA_CXXFLAGS=-DKIMI_TURBO_PROFILE=<n>` | `2` | `0` = all W4, `lm_head` MXFP8 (`v1.2.0` behavior) · `1` = all W6 · `2` = HYBRID (KDA `qkvg` W4, the rest and `lm_head` W6) |
| `make EXTRA_CXXFLAGS=-DKIMI_TURBO_EDV_MAX_U=<n>` | `36` | `0` = off · `31..255` = most unique experts per MoE layer in a `C=1` tree verify |
| `make EXTRA_CXXFLAGS=-DKIMI_TURBO_EDV_RENORM=<n>` | `1` | `1` = rescale the kept draft-row gates to the original row sum · `0` = keep the router values |
| `make EXTRA_CXXFLAGS=-DKIMI_TURBO_DECODE_DYNK_FIXED_LEVEL=<n>` | `-1` | `-1` = adaptive share per sequence · `0..5` = fixed share of `85 / 80 / 75 / 70 / 65 / 60%` · `-DKIMI_TURBO_DECODE_DYNK=0` turns draft-row pruning off |

All four are compile-time macros, not env vars. Combine them in one `EXTRA_CXXFLAGS` string. Details, memory
savings and measured error: [internals.md](internals.md#--turbo-lossy-4-bit-and-6-bit-weights).

---

## 7. Optional: NVMe prompt cache

The per-node L2 NVMe prefix cache keeps 256-token prefix blocks on disk across restarts and evictions. It is
**disabled by default**: no directory or file is created unless you ask for it.

```text
# Add to all 6 ranks:
--nvme-cache-dir /var/cache/kimi-nvme --nvme-cache-max-gib 200
```

- **Turning it on:** pass `--nvme-cache-dir <path>`, or let all 6 ranks inherit a non-empty `KIMI_FAST_NVME_CACHE_DIR`.
- **Turning it off for sure:** unset `KIMI_FAST_NVME_CACHE_DIR`. Then no prompt data is written to disk.

**Privacy.** The cache holds prompt data.

- Directories are created with `0700` permissions and block files with `0600`.
- **Block headers store raw prompt token IDs**, next to BF16 MLA KV pages and FP32 KDA checkpoints, in a shared
  per-node namespace.
- Treat the directory as sensitive: restrict OS user access, and do not share one cache directory across untrusted
  tenants.

**Retention.**

| Setting | Default | How to change |
|---|---|---|
| Disk budget | `200 GiB` | `--nvme-cache-max-gib` / `KIMI_FAST_NVME_CACHE_MAX_GIB` |
| Minimum free disk left | `150 GiB` | `KIMI_FAST_NVME_MIN_FREE_GIB` |
| Idle lifetime | `72 h` | `KIMI_FAST_NVME_TTL_HOURS` |
| Hard maximum age | `30 d` | `KIMI_FAST_NVME_MAX_AGE_DAYS` |

**Purging.** Entries are fingerprinted by runtime configuration, rank and model path. **Always purge the directory
(`rm -rf /var/cache/kimi-nvme/*`)** when you replace checkpoint weights in place at the same path, or when you want
to wipe retained prompt history.

A default `v1.6.0` build has a different fingerprint from default `v1.5.0`, `v1.5.1` and `v1.5.2` builds, so it
does not read their entries; `--turbo` entries of `v1.5.2` are not read either. The old entries stay on disk until
retention removes them or you purge the directory. Pages that contain image rows are keyed by the image's content
hash and the checksum of `vision.kimi`; text pages keep the text key.

---

## 8. Memory rules on GB10

On NVIDIA GB10, the Linux page cache and GPU memory share the same 128 GB LPDDR5x pool. Two rules follow:

- **Never** launch the cluster while a large checkpoint download, `rsync` or `tar` is running.
- Keep a per-node `MemAvailable` watchdog floor (`>= 1.5–3.5 GiB`) so no Spark hits the kernel OOM killer.

**Local MLA mirror.** The MLA attention cache is split across the six ranks. For one sequence at a time, the default
build also keeps a full local copy of its committed MLA rows on every rank, so a single stream reads them without a
network gather. Since `v1.6.0` the compact mirror (`KIMI_MLA_MIRROR_COMPACT`, default on) covers contexts of `2,304`
to `32,768` tokens in two tiers:

- **Tier 0** (up to `16,384` tokens) reserves `270 MiB` per rank at boot and shares another `162 MiB` with the
  remote-KV row cache (`v1.5.2`: `432 MiB` for this window alone).
- **Tier 1** (up to `32,768` tokens) borrows prefill storage when it is free, or allocates `864 MiB` on demand after
  all ranks vote that they have room. If the vote fails, decode reads the rows through the remote-KV row cache, as
  without the mirror.
- One-stream step at `32K` context: `81.8 ms`, against `85.2 ms` in `v1.5.2`; equal at `64K` and `128K`.
- `make EXTRA_CXXFLAGS=-DKIMI_MLA_MIRROR_COMPACT=0` restores the `v1.5.2` mirror (`2,304` to `16,384` tokens,
  `432 MiB` per rank); `make EXTRA_CXXFLAGS=-DKIMI_MLA_LOCAL_MIRROR=0` builds without the mirror.
- All 6 ranks must use the same setting ([internals.md](internals.md#default-build-switches)).

**Remote-KV row cache.** The default build reserves about `174 MB` per rank at boot for the cache of gathered remote
KV rows on the long-context single-sequence path ([internals.md](internals.md#remote-kv-row-cache)).
`make EXTRA_CXXFLAGS=-DKIMI_REMOTE_KV_CACHE=0` builds without it; all
6 ranks must use the same setting.

**Prefill replicas.** To speed up prompt reading, each rank keeps a copy of its peers' `shared_k2` and router shards
when every rank has room.

- Cost: up to **`3.30 GiB`** per node (`2.38 GiB` with shared K2 only). Free RAM after boot drops by that amount.
- Ranks agree in lockstep. They skip the replicas when the RAM plan or live `MemAvailable` leaves less than a `2 GiB`
  margin over the lazily allocated workspaces.
- Rank 0 logs the outcome at startup as `prefill replicas: shared_k2=… router=…`.
- Skipping the replicas frees up to another `3.30 GiB` per node.

**Bigger KV pool.** A **`2.5M`** (`2,621,440`) token pool is available with `--kv-cache-tokens 2621440`. Larger
settings are clamped by the engine's unified-RAM guard.

**Image tower (rank 0).** With `vision.kimi` next to the rank-0 pack, rank 0 holds the image tower's weights
(`853 MiB`). Its working buffers (about `450 MiB`) are allocated on the first image request and freed after `120 s`
without one, and `kimi-serve` holds at most `512 MiB` of decoded images. We measured `5,030 MiB` free on rank 0
after boot with the tower loaded (ranks 1–5: `6.7–7.1 GiB`); the free memory at boot varies by a few hundred MiB with
the system state. If rank 0's
memory plan cannot fit the tower and the KV floor, boot logs `[vision] refused` and the server stays text-only.

### Image input

Since `v1.6.0` the engine (`KIMI_VISION`) and the server (cargo feature `KIMI_VISION`) are built with image input by
default. The engine serves images only when `vision.kimi` lies in the same directory as rank 0's `rank0.kimi` and
rank 0's memory plan fits it.

**Make `vision.kimi` once.** The script downloads only the two files of the upstream `moonshotai/Kimi-K3.1-Pro`
checkpoint that hold the image tower (`853 MiB`, `168` BF16 tensors) at the pinned revision `80aff651`, checks their
SHA-256 against the Hugging Face listing and writes a `pack_v6` file with checksums:

```bash
python3 scripts/fetch_and_pack_vision.py --out <pack dir>/vision.kimi
# --cache-dir <dir>   where the download goes (default build/vision_download)
# --local-dir <dir>   pack files you already downloaded instead of downloading
# --token <token>     a Hugging Face token (default: $HF_TOKEN)
```

Only rank 0 needs the file. Restart the cluster. Rank 0's boot log and `/v1/models` then report `vision: true`;
`vision_tower_rank` is the rank that loaded the tower (always `0` in this release) and `vision_preferred_rank` the
rank with the most free memory at boot, for information.

**Requests.** Put images in user messages as `image_url` parts with a base64 data URL:

```bash
base64 -w0 image.png | jq -Rs '{messages:[{role:"user",content:[{type:"image_url",image_url:{url:("data:image/png;base64,"+.)}},{type:"text",text:"What is in this image?"}]}],max_tokens:128}' | curl -sS http://127.0.0.1:8199/v1/chat/completions -H 'Content-Type: application/json' --data-binary @-
```

| Limit | Value |
|---|---|
| Formats | PNG (decoded with libpng) and JPEG (vendored `stb_image`, EXIF orientation applied) |
| Source | `data:image/png;base64,...` or `data:image/jpeg;base64,...` only; no remote URLs |
| Per request | at most `8` images, `16,777,216` source pixels and `4,096` image tokens |
| Per image | at most `8 MiB` compressed, `32,768` pixels per side, aspect ratio `1,024:1` |

| Status | Meaning |
|---|---|
| `400` | The request breaks a limit above, the image does not decode, or the server runs without image input |
| `429` | The decoded-image memory (`512 MiB`) or the decode queue is full; retry later |
| `503` | The engine could not allocate the tower's working buffers; retry later |

**How image requests run.** Text requests batch with image requests as before. Only the tower and the injection of
image rows are exclusive: one image request at a time holds them until its last image row is prefilled, and a
second image request waits for it (in single-stream mode an image request runs alone). A small image is answered in
`1.3–1.7 s`, a `1920x1080` image (`2,729` prompt tokens) in `5.4–5.6 s`; four image requests at once finished in
`8.9 s` in total. Cached pages with image rows are reused by follow-up turns about the same image
([internals.md](internals.md#image-input)). Video clips are not accepted yet. The answers were checked on synthetic
images only, not on real-world photographs ([benchmarks.md](benchmarks.md#v160-results)).

**Text-only builds.** `make EXTRA_CXXFLAGS=-DKIMI_VISION=0` (also in `KIMI_ALL_OFF_FLAGS`) and
`cargo build --release --locked --no-default-features`. The engine library then does not link cuBLAS, and
`kimi-serve` does not need libpng. Without `vision.kimi`, a default build runs the same text-path device code as a
text-only build.

---

## 9. Security

**HTTP API (`kimi-serve`)**

- Binds to loopback (`127.0.0.1:8199`) by default.
- Has **no built-in API-key authentication**.
- For remote access use an SSH tunnel, Tailscale or an authenticating reverse proxy. Never expose `--host 0.0.0.0`
  directly on an untrusted network.

**RoCE / RDMA fabric (port `29500`)**

- During startup, rank `0` opens a TCP bootstrap listener bound strictly to rank `0`'s configured `--peers` IPv4
  address and port (default `29500`). `INADDR_ANY` is never used unless `0.0.0.0` is explicitly passed.
- Rank `0` validates peer source IPv4 membership, mesh geometry and `StartupDigest`.
- It then exchanges RDMA queue-pair metadata and full-region memory keys (`rkey`) in **plaintext** over that
  connection.
- So deploy the 6-node cluster **only on an isolated, trusted L2/L3 RoCE segment**: a dedicated switch or VLAN, with
  host firewall rules restricting port `29500` and RoCE traffic to the 6 cluster nodes.

---

## 10. API behavior notes

**Defaults and errors**

- `temperature` defaults to `0.0` (deterministic greedy). Sampling uses counter-based `Philox4x32`; a request with
  `temperature > 0` and no `seed` gets a fresh random seed, so pass `seed` for reproducible samples.
- `model` must be the served id (`--model-id`, default: the model directory name, as listed by `/v1/models`) or be
  omitted. Any other name returns HTTP `404` (`model not found: ...`).
- Invalid sampling parameters, or prompts exceeding `--max-model-len`, return HTTP `400`. `temperature > 0` is
  rejected with `400` in single-stream mode (`KIMI_SERVE_SINGLE_STREAM=1`), which decodes greedily.
- `stop` accepts at most `16` strings of at most `1024` bytes each (`400` otherwise).
- A request head must arrive within `30 s` (this also closes idle keep-alive connections) and the request body within
  `60 s` (`408` otherwise). Neither limit applies while a response is being generated or streamed.
- A connection is closed when the client accepts no response bytes for `60 s` while a response write is waiting.
  Closing it cancels the generation behind it.
- Queue overload (`max_in_flight=64`) is rejected with HTTP `503` before prompt tokenization.
- Tool calls sent back in a request may carry at most `1024` arguments and `4 MiB` of arguments each, and `16 MiB` of
  arguments in all. A rendered prompt of more than `32` bytes per token of `--max-model-len` is rejected before it is
  tokenized. All of these return HTTP `400`.
- When the KV pool or the KDA slots cannot take the next step of every running request, the step is retried after a
  release or a short backoff instead of failing the streams. A request that cannot make progress even when it is
  stepped alone ends with an error; the others continue.
- If a rank cannot allocate a request's host buffers in the check that runs before any rank creates the sequence,
  every rank rejects that request: HTTP `503` (`overloaded`) without streaming, an error event with streaming, and
  the engine stays healthy. A host allocation failure after that point (in scheduler sequence creation or while
  publishing an NVMe-restored prefix) is fatal: the request fails with an engine error and the engine is marked
  unhealthy.

**Not supported**

- `response_format` and `tool_choice` constraints are not enforced.
- `logprobs` on `/v1/completions` returns HTTP `400`. Use `/v1/chat/completions` with `logprobs=true`.
- A chat message's `content` array may hold `text` parts and, in user messages when image input is on,
  `image_url` parts ([section 8](#image-input)). Any other part type, or an `image_url` part while the server is
  text-only, is rejected with HTTP `400`.
- With thinking disabled, an end-of-thinking marker that the model emits late is removed from `content` when
  streaming, and moved to `reasoning_content` otherwise (since `v1.6.0`; earlier releases left it in `content`).

**Streaming tool calls**

- `tool_calls` are emitted incrementally.
- The first delta for each call carries `index`, `id`, `type` and `function.name`, as soon as the call header is
  parsed.
- Later deltas carry only `index` and `function.arguments` fragments as tokens arrive.
- Concatenating the fragments of one `index` reproduces the non-streaming `function.arguments` byte-for-byte.
- Typed `<|open|>argument>` payloads render as a JSON object in model order. String values stream character
  by character; number/boolean/null/object/array values are emitted once complete, as the model wrote them; a
  repeated key keeps its first value.
- Because those values are passed on as written, an integer beyond 64 bits keeps all its digits and a key repeated
  inside a nested object is not merged; parse `arguments` accordingly.
- Raw `<|open|>json>` payloads stream verbatim with surrounding whitespace trimmed.

**`finish_reason` with tool calls**

- It is `tool_calls` only when every started tool call was explicitly closed with `<|close|>call<|sep|>`.
- Otherwise the response still includes every parsed call, and `finish_reason` falls back to the normal value:
  `"length"` when generation hit `max_tokens`, or `"stop"` when it ended at EOS or a stop sequence.
- An unclosed call keeps its truncated `arguments` prefix, with no synthesized `}` or `{}`.
- Streaming and non-streaming responses behave the same way.

A call counts as unclosed when:

- generation is cut off inside it,
- the tools block or message ends before it is closed, or
- the next `<|open|>call` tag starts before it is closed. The next call is then parsed separately and never merged
  into the unclosed one.

If generation is cut inside a later call's opening tag or header, that call is omitted (its name is unknown), but
the set is still treated as incomplete. Clients never see `tool_calls` for an incomplete set of calls.

**Keeping prefix-cache hits on follow-up turns**

A follow-up turn reuses the cached prefix only up to the first token where the re-rendered conversation differs from
what the server generated. To keep the whole previous turn cached:

- Send earlier assistant messages back unchanged: `content`, `reasoning_content` and `tool_calls`. With thinking on,
  a message without `reasoning_content` renders an empty reasoning block, so the hit stops where that reasoning began
  and the rest of the conversation is read again.
- Send `tool_calls[].function.arguments` back as the string the server returned. The server keeps the order of the
  arguments and the text of each value when it renders them, so they tokenize to what it generated. A client that
  re-serializes the arguments (other key order, other number spelling, other whitespace) loses the hit from the first
  difference.
- The `REQ` line below shows whether this works for your client.

**Long prompts and other requests**

A long prompt is prefilled in chunks, and the engine returns to the scheduler between chunks. Requests that arrive
meanwhile are admitted and a client that disconnects is cancelled without waiting for the prefill to finish. When
several requests are prefilling, the next chunk goes to the one with the fewest prompt tokens left; a request that has
seen `8` chunks go to others gets the next one. So a short follow-up is not stuck behind a long cold prompt, and the
long prompt itself takes longer while it shares the engine.

**Reproducibility**

At `temperature = 0`, a request that runs alone gives the same tokens on the same build when it finds the same
prefix-cache state. Concurrency and the prefix cache can still change the output; the full statement is in
[quality.md](quality.md#4-reproducibility).

### The `REQ` log line

Rank 0's `kimi-serve` writes one line to stderr for every generation request whose body was parsed, including
rejected and failed ones. It carries no prompt text:

```text
REQ id=chatcmpl-7 prompt=1000 cached=768 fresh=232 expected_fresh=40 completion=4 render_tokenize_ms=3.0 ttft_ms=... total_ms=... finish=stop status=200 active=1
```

| Field | Meaning |
|---|---|
| `id` | The response id |
| `prompt` | Prompt tokens |
| `cached` | Prompt tokens served from the prefix cache |
| `fresh` | `prompt - cached`: tokens that were prefilled |
| `expected_fresh` | Tokens of the messages after the last assistant message, generation prompt included: what a follow-up turn should have to prefill |
| `completion` | Generated tokens |
| `render_tokenize_ms` | Time to render the chat template and tokenize the prompt (text completions: tokenize) |
| `ttft_ms` | Time to the first generated token |
| `total_ms` | Time until the request ended |
| `finish` | The finish reason, or `rejected` (turned away before admission), `error` (failed after admission), `aborted` (the client went away) |
| `status` | The HTTP status |
| `active` | Sequences running when the request was admitted |

Values that are not known are `na`. On a follow-up turn, `fresh` far above `expected_fresh` means the previous answer
was not served from the prefix cache (see above).

---

## 11. Runtime environment variables

The defaults below apply when the variable is unset. Set engine configuration consistently across ranks.

| Variable | Default | Effect |
|---|---|---|
| `KIMI_FAST_LIB` | Library search path | Selects the engine shared library when `--lib` is omitted. |
| `KIMI_FAST_PEERS` | Empty | Supplies the rank-ordered peer list for `kimi-serve` when `--peers` is omitted. |
| `KIMI_FAST_PACK_DIR` | Auto-discover | Searches for rank shards in the model directory and its sibling `kimi-pack-v6`. Set to `off`, `none`, or `0` to disable packed loading. A rank whose pack file exists but fails to load or validate does not start (no safetensors fallback). A packed rank takes the drafter from its pack file ([section 2](#choose-the-drafter)). |
| `KIMI_FAST_DSPARK` | Unset | Supplies the drafter weights path for a boot without packs. The frontend also sets it from `--draft`. |
| `KIMI_FAST_LOAD_THREADS` | 8 | Sets the number of parallel safetensors loader threads (1–16). |
| `KIMI_FAST_LAYERS` | 93 | Limits the number of target layers for partial-model runs. |
| `KIMI_SERVE_SINGLE_STREAM` | Off | Set to `1` to force the frontend to use single-stream execution. |
| `KIMI_FAST_NVME_CACHE_DIR` | Unset (disabled) | Sets the per-node directory for persistent prefix blocks. |
| `KIMI_FAST_NVME_CACHE_MAX_GIB` | 200 GiB | Sets the per-node disk budget for prefix blocks. |
| `KIMI_FAST_NVME_MIN_FREE_GIB` | 150 GiB | Sets the minimum free disk space the cache should leave on each node. |
| `KIMI_FAST_NVME_TTL_HOURS` | 72 hours | Sets the idle lifetime of cached blocks. |
| `KIMI_FAST_NVME_MAX_AGE_DAYS` | 30 days | Sets the maximum retention age of cached blocks. |
| `KIMI_FAST_NODE_RAM_CEILING_GIB` | 116 GiB | Sets the engine's per-node memory planning ceiling, with a 16 GiB minimum. |
| `KIMI_FAST_MAX_CONCURRENCY` | 16 | Limits the number of concurrent sequences (1–16). |
| `KIMI_FAST_KV_POOL_TOKENS` | Auto | Sets KV pool capacity in tokens (2,048–4,194,304). Sharded sizing takes the larger of the requested context and 2,097,152. Replicated sizing uses 131,072 for models with at least 64 layers and a requested context of at least 262,144, otherwise the larger of the context and 4,096. |
| `KIMI_FAST_SHARDED_KV` | Auto | Enables sharding on six non-loopback ranks when the requested context or explicit pool reaches 65,536 tokens. Use `0` for replication or `1` to request sharding on a non-loopback multi-rank mesh. |
| `KIMI_FAST_KDA_SLOTS` | 0 (auto) | Overrides the scheduler's KDA state slot count. Automatic sizing uses layer count and concurrency. |
| `KIMI_FAST_PF_V7_CHUNK_M` | 4,096 rows, or 1,536 when a sharded pool exceeds 2,097,152 tokens | Sets the prefill chunk size and workspace capacity (256–4,096 rows). |
| `KIMI_FAST_TEMPERATURE` | 0 | Sets the engine sampling temperature. Zero selects greedy decoding. |
| `KIMI_FAST_SEED` | 42 | Sets the engine's default Philox sampling seed. |
| `KIMI_FAST_SPEC_BUDGET` | 12 | Sets the speculative tree node ceiling (1–16). C=1 chooses among 4, 6, 8, 10 and 12 rows using draft confidence. Above six rows, each additional two-row bucket must improve estimated accepted tokens per millisecond. The frontend also sets it from `--tree-budget`. |
| `KIMI_FAST_SPEC_WIDTH` | 4 | Sets the maximum draft tree branching width (1–8). |
| `KIMI_FAST_SPEC_DEPTH` | 7 | Sets the maximum draft tree depth (1–7). |
| `KIMI_FAST_SAM` | On | Enables the suffix automaton for prompt n-gram speculation. Set to `0` to disable it. |
| `KIMI_FAST_SAM_BYPASS` | On | Allows an exact suffix-automaton copy match to bypass the drafter. |
| `KIMI_FAST_BATCH_SPEC` | On | Enables DSpark speculation for eligible concurrent sequences. Each eligible stream gets one draft row when the budget permits. Surplus rows must beat the estimated step rate, accounting for experts shared with the current batch’s roots and awarded rows. Exception: at C=2, surplus rows fill to ten total rows without the rate check when the row budget and per-stream row caps permit. |
| `KIMI_FAST_PREFILL_V7` | On in v7 builds | Set to `0` to use the earlier prefill path. |
| `KIMI_COMM_V5_PREFILL_PEER_MB` | 4 MiB | Sets the default per-peer prefill transport buffer size (4–16 MiB). |
| `KIMI_COMM_V5_PROXY_RT` | On | Allows the communication proxy to request elevated scheduling priority. |
| `KIMI_FAST_BATCH_DIGEST_INTERVAL` | 64 steps | Sets the interval between cross-rank batch plan checks. Zero disables them. |
| `KIMI_FAST_PROFILE` | Off | Set to `1` for one rank-zero GPU stage budget on the fourth static one-stream decode step. |
| `KIMI_FAST_PROFILE_EVERY` | Unset | With `KIMI_FAST_PROFILE=1`, sample decode steps N, 2N, … across one-stream, batched and wide paths. N is a decimal integer from 1 through 4294967295. Set both variables on every rank for periodic profiling. |
| `KIMI_FAST_TIMING` | Off | Prints engine configuration and step timing information. |
| `KIMI_FAST_V8_PROFILE` | Off | Enables profiling for the batched forward pass. |
| `KIMI_FAST_PREFILL_PROFILE` | Off | Prints rank-zero v7 prefill stage timings. Use `1` for the first chunk or `2` or `all` for every chunk. |
| `KIMI_COMM_V5_TRACE` | Off | Records per-collective transport latency for trace summaries. |
| `KIMI_FAST_DEBUG_BCAST_TREE` | Off | Broadcasts rank zero's draft tree to diagnose cross-rank divergence. |

The test harnesses also accept three optional paths. `KIMI_FAST_MODEL` selects benchmark model weights,
`KIMI_DSPARK_DIR` selects drafter weights for the speculation test, and `KIMI_MODEL_DIR` selects weights for the
kernel test.

---

## 12. Reference environment

Every published `v1.5.1`, `v1.5.0` and `v1.4.0` number in [benchmarks.md](benchmarks.md) comes from this unified
6-node cluster. We read the versions below on `2026-12-09` (earlier `v1.3.0` runs used mixed `580.173` / `580.178` / `595.99`
drivers and `6.17.0-1031` / `1032` kernels without `SCHED_FIFO`); the `v1.5.0` and `v1.5.1` runs on `2026-12-10` used the
same nodes, and the `v1.5.0` results files record the `6.17.0-1032-nvidia` kernel.

| Component | What all 6 nodes ran | Check with |
|---|---|---|
| DGX OS | `7.5.0` on 5 nodes, `7.2.3` on 1; Ubuntu `24.04` LTS | `cat /etc/dgx-release /etc/os-release` |
| Linux kernel | `6.17.0-1032-nvidia` on all 6 nodes, held with `apt-mark hold` | `uname -r`, `apt-mark showhold` |
| NVIDIA driver | `595.91.07` open kernel modules (`linux-modules-nvidia-595-open-6.17.0-1032-nvidia`, Canonical-signed, Secure Boot on) on all 6 nodes, held | `nvidia-smi --query-gpu=driver_version --format=csv,noheader` |
| CUDA Toolkit | `13.0.88` (`cuda-toolkit-13-0` `13.0.3-1`) everywhere | `/usr/local/cuda/bin/nvcc --version` |
| GCC / Make | `13.3.0` / GNU Make `4.3` | `g++ --version`, `make --version` |
| RDMA userspace | `rdma-core` and `libibverbs` `50.0-2ubuntu0.2`, `perftest` `24.01.0+0.38-1build2`, `show_gids` from `nvidia-mlnx-tools` | `dpkg -l \| grep -iE 'rdma\|ibverbs\|mlx\|perftest'` |
| ConnectX-7 firmware | `28.45.4028` everywhere | `cat /sys/class/infiniband/rocep1s0f0/fw_ver` |
| Rust | `1.100.0` stable, on the build node | `rustc --version` |
| Python | `3.12.3` | `python3 --version` |
| `speedbench` | `0.3.0`, commit `e95a638` ([section 5](#benchmarks-with-knapciospeedbench)) | `python3 -c 'import speedbench; print(speedbench.__version__)'` |
| `realmark` | `ripal-v19`, commit `957f600` ([realmark.md](realmark.md)) | `git -C ~/realmark rev-parse --short HEAD` |
| Weights | the pinned revisions of [section 2](#2-download-the-weights) | the checks in [section 2](#check-the-weights) |

One `libkimi_fast.so` (built with `nvcc 13.0.88` and `g++ 13.3.0`) and one `kimi-serve` were copied to all 6 nodes,
and their SHA-256 compared before each run.

### Linux kernel 7.0 breaks RoCE bandwidth

DGX OS OTA `7.6.0` installs kernel `7.0.0-1019-nvidia`. We have not run `kimi-fast` on it, but on two Sparks with
that kernel (driver `580.178.04`):

| Kernel | Two-rail `ib_write_bw` |
|---|---|
| `7.0.0-1019-nvidia` | `13.48 + 13.34 = ~27 Gb/s`, and NVIDIA Sync's network test timed out |
| `6.17.0-1032-nvidia` (same pair, same driver) | `92.56 + 92.56 = 185.1 Gb/s` |

The fix was to go back to `6.17.0-1032-nvidia` together with `linux-modules-nvidia-580-open-6.17.0-1032-nvidia`.

- Stay on a `6.17.0-*-nvidia` kernel.
- Hold the kernel and driver packages so an update cannot move you to `7.0`.
- After any kernel or driver update, run the [bandwidth check](#check-every-pair-of-nodes) before the first launch.

---

## 13. Network fabric

This is how our fabric is set up. You do not have to copy it, but the checks at the end should give you similar
numbers.

| | Our cluster |
|---|---|
| **Switch** | MikroTik CRS812, RouterOS and `switch-marvell` `7.26beta3` (it fixes QSFP link flapping with DGX Spark). One L2 bridge with hardware offload, no IP on the data ports, PFC off, no ECN tuning |
| **Cabling** | **One** ConnectX-7 QSFP port per Spark at 200G; the second port is unused. Four Sparks use two 400G QSFP56-DD to 2×200G breakout DACs, two use 200G QSFP56 switch ports. Switch ports forced to 200G full duplex with RS-FEC (`FEC91`) |
| **Rails** | The one cable shows up as two netdevs and two RDMA devices, used as two rails: rail 0 `enp1s0f0np0` / `rocep1s0f0`, rail 1 `enP2p1s0f0np0` / `roceP2p1s0f0` |
| **Addresses** | One `/24` per rail, no gateway. Management, internet and SSH stay on the separate LAN |
| **MTU** | `1500` on every rail, no jumbo frames |
| **RoCE GID** | RoCE v2, IPv4-mapped, index `3` on both devices (`--verbs rocep1s0f0:3,roceP2p1s0f0:3`) |
| **Bootstrap** | TCP `29500` on rank 0's rail-0 address (see [Security](#9-security)) |
| **Measured** | ~185 Gb/s two-rail RDMA write bandwidth and `2.5–2.8 µs` latency on all 15 node pairs |

About MTU: RoCE runs at an `active_mtu` of `1024`, and `comm_v5` sets the queue-pair path MTU to `IBV_MTU_1024`.
A bigger netdev MTU does not change the RDMA packet size.

The examples below use documentation addresses. Replace them with your own private subnets:

| Rail | Example subnet | Node `r` |
|---|---|---|
| 0 | `192.0.2.0/24` | `192.0.2.(11+r)` |
| 1 | `203.0.113.0/24` | `203.0.113.(11+r)` |

The netdev names are the DGX Spark defaults. Set the addresses with NVIDIA Sync's cluster setup or your own
netplan. The engine only needs both rails up with an IPv4 address each, and every node reachable from every other
node on both rails.

### Find the RoCE GID index

Look for the row of type `RoCE v2` (or `v2`) whose GID ends in the rail's IPv4 address (`::ffff:a.b.c.d`). Run it
on every node. All six must agree with `--verbs`.

```bash
show_gids                                   # DEV PORT INDEX GID IPv4 VER DEV
ibv_devinfo -v -d rocep1s0f0 | grep -E 'GID\[|active_mtu|state'

# Without show_gids: the GID type at index 3 on each rail
cat /sys/class/infiniband/rocep1s0f0/ports/1/gid_attrs/types/3     # RoCE v2
cat /sys/class/infiniband/roceP2p1s0f0/ports/1/gid_attrs/types/3   # RoCE v2
```

### Check every pair of nodes

Do this before the first launch. The example is node 0 talking to node 1.

Links, addresses and MTU:

```bash
rdma link show                                      # both devices: state ACTIVE, LINK_UP
ip -br addr show enp1s0f0np0; ip -br addr show enP2p1s0f0np0
ping -c 3 -M do -s 1472 -I enp1s0f0np0 192.0.2.12      # rail 0, full 1500-byte frame
ping -c 3 -M do -s 1472 -I enP2p1s0f0np0 203.0.113.12  # rail 1
```

RDMA latency on rail 0. Start the server on node 1 first, then the client on node 0:

```bash
ib_write_lat -d rocep1s0f0 -x 3                 # node 1
ib_write_lat -d rocep1s0f0 -x 3 192.0.2.12      # node 0; t_typical ~2.5 us on our fabric
```

RDMA write bandwidth on both rails at once. Pass `--report_gbits`, or `perftest` reports MiB/s:

```bash
# node 1 (servers):
ib_write_bw -d rocep1s0f0   -x 3 -q 4 -s 65536 -D 10 -p 18515 --report_gbits &
ib_write_bw -d roceP2p1s0f0 -x 3 -q 4 -s 65536 -D 10 -p 18516 --report_gbits &
wait

# node 0 (clients, while the servers wait):
ib_write_bw -d rocep1s0f0   -x 3 -q 4 -s 65536 -D 10 -p 18515 --report_gbits 192.0.2.12 &
ib_write_bw -d roceP2p1s0f0 -x 3 -q 4 -s 65536 -D 10 -p 18516 --report_gbits 203.0.113.12 &
wait    # "BW average[Gb/sec]": ~92.5 per rail, ~185 together
```

---

## 14. System settings

Our nodes ran with the settings below. Check them on every node before you compare your numbers with ours.

| Setting | Ours | Check with |
|---|---|---|
| GPU SM clock cap | `2200 MHz` (`sudo nvidia-smi -lgc 0,2200`; GB10 can boost to `3003 MHz`) | `nvidia-smi -q -d CLOCK` under load |
| Persistence mode | On (`nvidia-persistenced`, DGX OS default) | `nvidia-smi --query-gpu=persistence_mode --format=csv` |
| Boot target | Headless: `multi-user.target`, no display manager | `systemctl get-default`, `systemctl is-active display-manager` |
| `memlock` limit | `unlimited` (DGX OS default) | `ulimit -l` |
| Real-time priority | Granted on all 6 nodes: `ulimit -r` is `99` (`/etc/security/limits.d/99-kimi-rtprio.conf`) | `ulimit -r` as the serving user |
| Hugepages | None reserved; transparent hugepages `madvise` | `grep -i huge /proc/meminfo` |
| CPU governor | `performance` on all 20 cores | `cat /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor \| sort -u` |
| Swap | `16 GiB` swap file; `vm.swappiness` was `0` on 4 nodes and `60` on 2, so it is not a requirement | `swapon --show`, `cat /proc/sys/vm/swappiness` |
| Idle node | No other GPU process, no big download or copy, `MemAvailable >= 100 GiB` before launch | `nvidia-smi --query-compute-apps=pid,name --format=csv`, `free -g` |

What each one does, and what changes without it:

- **Clock cap.** It keeps all six GPUs at the same ceiling, so runs are comparable. A systemd timer re-applies it
  every 10 minutes, because a driver reset clears it. We never benchmarked without it, so we do not know which way
  the numbers would move. Undo it with `sudo nvidia-smi -rgc`.
- **Persistence mode.** Without it the driver can tear down GPU state when no process holds it. The first CUDA start
  gets slower and the clock cap is lost.
- **Headless boot.** A desktop session takes memory from the same 128 GB pool and uses GPU time. Even with the
  GB10 display carve-out freeing about `11 GiB` cluster-wide (`5.7–7.0 GiB` free per node in `v1.5.1`), a desktop can
  still contend for GPU time or push a node toward the watchdog floor. Switch with
  `sudo systemctl set-default multi-user.target` and reboot.
- **`memlock`.** RDMA memory registration counts against it for normal users. With a small limit, registering the
  `comm_v5` buffers can fail at startup. We did not test a lower limit.
- **Real-time priority.** The `comm_v5` proxy requests `SCHED_FIFO` priority `50` (`KIMI_COMM_V5_PROXY_RT`, on by
  default) and falls back to `nice(-10)`. For `v1.4.0`, all 6 nodes grant `rtprio 99` in
  `/etc/security/limits.d/99-kimi-rtprio.conf` (`<user> - rtprio 99`), so the proxy runs at `SCHED_FIFO` `50`.
  (Earlier `v1.3.0` runs had `ulimit -r 0` and ran at normal priority.) That keeps RoCE progress responsive under
  CPU load.
- **Hugepages.** The engine does not use hugetlbfs. Reserved hugepages come out of the same pool and lower
  `MemAvailable` for the engine.
- **CPU governor.** Host-side work (scheduler, tokenizer, `comm_v5` proxy) can run at lower clocks without it. Not
  measured.
- **Idle node.** The page cache and other GPU users compete for the same memory. Boot can fail the engine's RAM
  guard or wake the OOM killer. `scripts/cluster_6x.sh start` checks free memory for you.
