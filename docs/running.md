# Running `kimi-fast` on 6× NVIDIA DGX Spark

---

## 1. Prerequisites

- **Hardware:** 6× NVIDIA DGX Spark (Blackwell GB10 `sm_121a`, 128 GB unified LPDDR5x per node) linked via a dedicated, isolated dual-rail 200G ConnectX-7 RoCE fabric (e.g. MikroTik CRS812) plus separate LAN/Tailscale management.
- **Disk:** ~600 GB free per node for checkpoints (`~564 GiB` target + `4.96 GB` DSpark drafter), plus ~95 GB/node if pre-packing `pack_v6` per-rank shards for `~13 s` `O_DIRECT` VMM load / `~17 s` full cluster boot.
- **Packages on each Spark:** CUDA Toolkit (`nvcc` supporting `sm_121a`), `g++` (C++17), `libibverbs-dev`, and **Rust `>= 1.88`** (`cargo`, required for `edition = "2024"` and `let`-chains; pinned via `rust-version = "1.88"` in `front/Cargo.toml`) on the build node (copy `build/libkimi_fast.so` and `front/target/release/kimi-serve` to all 6 nodes).

### Unified-Memory Safety Note (GB10)
On NVIDIA GB10, Linux page cache and GPU memory share the same 128 GB LPDDR5x pool.
- **Never** launch the cluster while a large checkpoint download, `rsync`, or `tar` is running.
- Keep a per-node `MemAvailable` watchdog floor (`>= 1.5–3.5 GiB`) so no Spark hits the kernel OOM killer.
- The recommended `v1.0.0` launch profile (`--max-model-len 1048576 --kv-cache-tokens 2097152`) leaves **`~9.5–10.6 GiB`** free unified RAM per node across all 6 Sparks. An expanded **`2.5M`** (`2,621,440`) exact sharded BF16 KV pool is available opt-in via `--kv-cache-tokens 2621440`; larger pool settings are clamped by the engine's unified-RAM guard.

### Security & Trust Boundaries
- **HTTP API (`kimi-serve`):** Binds to loopback (`127.0.0.1:8199`) by default and implements **no built-in API-key authentication**. Access remotely via an SSH tunnel, Tailscale, or an authenticating reverse proxy — never expose `--host 0.0.0.0` directly on an untrusted network.
- **RoCE / RDMA Trusted-Fabric Boundary (Port `29500`):** During TP6 initialization, rank `0` opens a TCP bootstrap listener bound strictly to rank `0`'s configured `--peers` IPv4 address and port (default `29500`; `INADDR_ANY` is never used unless `0.0.0.0` is explicitly passed). Rank `0` validates peer source IPv4 membership, mesh geometry, and `StartupDigest`, then exchanges RDMA queue-pair metadata and full-region memory keys (`rkey`) in **plaintext** over that connection. Deploy the 6-node cluster **only on an isolated, trusted L2/L3 RoCE segment** (dedicated switch/VLAN with host firewall rules restricting port `29500` and RoCE traffic to the 6 cluster nodes).

---

## 2. Download Weights (All 6 Nodes)

Obtain the weights directly from Hugging Face subject to each checkpoint's upstream license (see [NOTICE](../NOTICE)):

```bash
hf download kindlingai/Kimi-K3.1-Pro-exlr8-k1p5 \
  --local-dir ~/models/Kimi-K3.1-Pro-exlr8-k1p5

hf download Inferact/Kimi-K3.1-Pro-DSpark \
  --local-dir ~/models/Kimi-K3.1-Pro-DSpark
```

### Optional: Pre-Pack `pack_v6` Per-Rank Shards (`~13 s` VMM Load / `~17 s` Cluster Boot)
Pre-packing each rank's TP6/EP6 shard once into `rank{r}.kimi` enables `O_DIRECT` direct-to-VMM streaming, eliminating safetensors parsing and Linux page-cache pressure on every launch:

```bash
make -C pack_v6 -j$(nproc)
mkdir -p ~/models/kimi-pack-v6

# Run once on each node with its corresponding RANK (0 through 5):
RANK=0
./pack_v6/kimi_pack_v6 \
  --model ~/models/Kimi-K3.1-Pro-exlr8-k1p5 \
  --dspark ~/models/Kimi-K3.1-Pro-DSpark \
  --out ~/models/kimi-pack-v6/rank${RANK}.kimi \
  --rank "${RANK}"
```

At launch, `libkimi_fast.so` discovers pre-packed shards by checking `KIMI_FAST_PACK_DIR` first (unless set to `off`, `none`, or `0`; for example `export KIMI_FAST_PACK_DIR=~/models/kimi-pack-v6`), then `<model_dir>/rank{rank}.kimi`, and finally the sibling directory `<model_dir>/../kimi-pack-v6/rank{rank}.kimi`. If no matching shard is present, it falls back automatically to streaming the safetensors checkpoint. Re-run `kimi_pack_v6` whenever you replace the source checkpoint weights.

---

## 3. Build

Build on one ARM64 DGX Spark node (optionally overriding `CUDA_HOME=/path/to/cuda` if your CUDA Toolkit is not under `/usr/local/cuda`), then `rsync` `build/libkimi_fast.so` and `front/target/release/kimi-serve` to the remaining 5 nodes:

```bash
# Core CUDA/C++ engine (build/libkimi_fast.so, linking all static subsystem archives with -fPIC)
make -j$(nproc)

# Standalone Rust OpenAI frontend (front/target/release/kimi-serve; requires Rust >= 1.88)
(cd front && cargo build --release --locked)

# Optional: run frontend unit & mock-FFI integration tests (28/28 tests)
(cd front && cargo test --locked)
```

---

## 4. Launch Across 6 Ranks

### Peer Ordering & RDMA Device Discovery
- **`--peers`:** Comma-separated list of `IPv4:port` endpoints in rank order (`index 0` = `--rank 0`, ..., `index 5` = `--rank 5`). Always specify the explicit bootstrap port (e.g. `:29500`) on every entry.
- **`--verbs`:** Comma-separated `<ib_dev>:<gid_idx>` pairs for your dual-rail ConnectX-7 RoCE interfaces. Inspect local device names and RoCE v2 GID indices on each Spark with `ibv_devinfo -v` or `rdma link show` and `show_gids`.

Start followers (`--rank 1..5`, which bind **no HTTP port**) and rank `0` (HTTP/SSE API on `127.0.0.1:8199`):

```bash
# Example RFC 5737 documentation IPv4s — replace with your 6 isolated RoCE peer IPv4:port endpoints
PEERS="192.0.2.11:29500,192.0.2.12:29500,192.0.2.13:29500,192.0.2.14:29500,192.0.2.15:29500,192.0.2.16:29500"
VERBS="rocep1s0f0:3,roceP2p1s0f0:3"

# Recommended v1.0.0 launch profile (CLI default --max-model-len is 262144):
# 1M native per-request context + 2M exact 6-way sharded BF16 KV pool
# (C=1..16 continuous batching, 256-token Radix Prefix Cache, ~9.5-10.6 GiB free RAM/node)
RANK=0
./front/target/release/kimi-serve \
  --model ~/models/Kimi-K3.1-Pro-exlr8-k1p5 \
  --draft ~/models/Kimi-K3.1-Pro-DSpark \
  --lib ./build/libkimi_fast.so \
  --host 127.0.0.1 --port 8199 \
  --rank "${RANK}" --peers "$PEERS" --verbs "$VERBS" \
  --max-model-len 1048576 --kv-cache-tokens 2097152

# Opt-in expanded 2.5M exact sharded BF16 KV pool (still capped at 1M per request):
# Replace --kv-cache-tokens 2097152 with --kv-cache-tokens 2621440 on all 6 ranks.

# Ranks 1..5 (nodes 1..5): identical command with RANK=1 .. RANK=5
```

`--max-model-len` (CLI default `262144`) enforces the per-request context cap independently of `--kv-cache-tokens` (defaults to `--max-model-len`, sizing the shared KV pool capacity across concurrent sequences and cached prefix blocks).

### Optional: L2 NVMe Prefix Cache (`--nvme-cache-dir` / `KIMI_FAST_NVME_CACHE_DIR`) — Retention & Privacy
The per-node L2 NVMe prefix cache is **disabled by default** (zero directories or files created unless `--nvme-cache-dir <path>` is passed or a non-empty `KIMI_FAST_NVME_CACHE_DIR` environment variable is inherited on all 6 ranks; unset `KIMI_FAST_NVME_CACHE_DIR` to guarantee no prompt data is persisted to disk):

```text
# Add to all 6 ranks to persist 256-token prefix blocks across restarts/evictions:
--nvme-cache-dir /var/cache/kimi-nvme --nvme-cache-max-gib 200
```

- **Storage & Privacy:** Cache directories are created with `0700` permissions and block files with `0600` permissions, but **block headers store raw prompt token IDs** alongside BF16 MLA KV pages and FP32 KDA checkpoints in a shared per-node namespace. Treat the cache directory as sensitive prompt data; restrict OS user access and do not share a single cache directory across untrusted tenants.
- **Retention & Eviction:** Defaults to `200 GiB` disk budget (`--nvme-cache-max-gib` / `KIMI_FAST_NVME_CACHE_MAX_GIB`), `150 GiB` minimum free disk floor (`KIMI_FAST_NVME_MIN_FREE_GIB`), `72 h` idle TTL (`KIMI_FAST_NVME_TTL_HOURS`), and `30 d` hard maximum age (`KIMI_FAST_NVME_MAX_AGE_DAYS`).
- **Purging / Weight Replacement:** Cache entries are fingerprinted by runtime configuration, rank, and model path. **Always purge the cache directory (`rm -rf /var/cache/kimi-nvme/*`)** whenever you replace checkpoint weights in place at the same filesystem path or want to wipe retained prompt history.

### OpenAI API Behavior Notes
- `temperature` defaults to `0.0` (deterministic greedy); `seed` defaults to `0` with counter-based `Philox4x32` sampling.
- Unknown `model` IDs return HTTP `404`; invalid sampling parameters or prompts exceeding `--max-model-len` return HTTP `400`; queue overload (`max_in_flight=64`) is rejected with HTTP `503` before prompt tokenization.
- `response_format` and `tool_choice` constraints are not enforced; multimodal image parts are not supported by this text-only engine.

---

## 5. Health Check & Benchmarking (`knapcio/speedbench`)

Run the `python3 -m speedbench` commands below from a checkout of [`knapcio/speedbench`](https://github.com/knapcio/speedbench) (Python 3 standard library only):

```bash
curl -s http://127.0.0.1:8199/health
curl -s http://127.0.0.1:8199/v1/models
curl -s http://127.0.0.1:8199/metrics

# Quick single-stream screen (30 prompts + 2 sentinels) + 30-item quality guard:
python3 -m speedbench run --url http://127.0.0.1:8199 --mode quick --metrics --quality-guard

# Single-arm full 73-prompt evaluation
# (for publishable interleaved A/B verdicts, pass two --arm A=URL --arm B=URL flags and run `compare`):
python3 -m speedbench run --url http://127.0.0.1:8199 --mode full --metrics

# Multi-concurrency continuous batching load test (c=1,2,4,8):
python3 -m speedbench load --url http://127.0.0.1:8199 --conc 1,2,4,8 --metrics

# Long-context cold & prefix-cached evaluation (4K -> 128K):
python3 -m speedbench longctx --url http://127.0.0.1:8199 --contexts 4k,8k,16k,32k,64k,128k --metrics
```
