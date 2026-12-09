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
- The recommended `v1.3.0` launch profile (`--max-model-len 1048576 --kv-cache-tokens 2097152 --max-batch-rows 4096 --spec-len 8`) left **`6.66–7.55 GiB`** free unified RAM per node after boot in default mode and **`8.12–9.07 GiB`** with `--turbo` (6× Spark, `4621a66`), with boot-gathered prefill replicas (`+3.30 GiB`/rank) and `92/92` decode MoE sign factoring (`15.39 MiB`/rank) active. Skipping the prefill replicas frees up to another `3.30 GiB` per node. An expanded **`2.5M`** (`2,621,440`) exact sharded BF16 KV pool is available opt-in via `--kv-cache-tokens 2621440`; larger pool settings are clamped by the engine's unified-RAM guard.
- TP6 prefill replicates the peer `shared_k2` and router shards when every rank has room for them: up to **`3.30 GiB`** per node (`2.38 GiB` with shared K2 only), so free RAM after boot drops by that amount. Ranks agree in lockstep and skip the replicas when the RAM plan or live `MemAvailable` leaves less than a `2 GiB` margin over the lazily allocated workspaces. Rank 0 logs the outcome as `prefill replicas: shared_k2=… router=…` at startup.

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

# Optional: run frontend unit & mock-FFI integration tests
(cd front && cargo test --locked)
```

---

### Wide verification on GB10

With the model and draft paths configured, build the test binaries on the target architecture. The compiler prints per-kernel spill counts with the existing build flags.

```bash
set -o pipefail
make -B -j4 all build/test_v8_batch 2>&1 | tee /tmp/wide-verify-build.log
make -j4 test-unit-build 2>&1 | tee -a /tmp/wide-verify-build.log
./spec_boost_v7/test_wide_copy
./sched_v7/test_sched_v7
./build/test_wide_single_read
KIMI_FAST_LAYERS=4 ./build/test_v8_batch --wide
KIMI_FAST_LAYERS=4 compute-sanitizer --tool memcheck --error-exitcode 1 ./build/test_v8_batch --wide
```

The single-rank model test seeds the SAM corpus from one-row greedy predictions. It checks full acceptance, early rejection, and next-step state at B=24/32/48/64. It compares all local BF16 vocabulary logits on the matching chains and checks peak verify rows and output tokens at C=4/6/8/16. Use the same model, prompts, and serving settings for a separate six-rank comparison against the base revision.

`test_wide_single_read` needs no model files. It compares the wide kernels bit for bit with the 16-row tiles they replace: dense MXFP8 projections (all three dispatch shapes, both weight layouts), routed MoE grouping, partials and folded sums, and the shared expert MLP, at 17 to 64 rows. The routed MoE cases include one expert picked by 9, 16, 24, 32 or 64 rows of a step. It also prints the expert group count with and without wide grouping, and the number of distinct experts.

A wide step (17 to 64 rows) reads each dense, shared-expert, and LM-head weight once per layer, and streams each routed expert once per group of up to 8 picking rows. Dense projections and the LM head apply each weight tile to every 16-row activation tile in the same CTA. Routed MoE groups all rows' top-16 picks in one table, and the shared expert MLP applies each weight tile to every 8-row group. The down_proj/router and up_proj all-gathers run once per layer for all rows. The attention and dense-FFN BF16 all-reduce runs once up to 50 rows and as two balanced pieces above that. The routed FP32 all-reduce and the shared-expert column reduce still run in 16-row pieces, because their fused kernels take at most 16 rows.

The C batch API supports up to 64 target rows per step. At C=2..8, batched DSpark waterfills draft rows over a 16-row budget (up to eight rows per stream), so these steps stay at B <= 16 on the graphed decode path (at C=8, four rows per stream measured 71.03 against 80.54 tok/s at B=16). C=9..16 verify three rows per stream (B <= 48) on the wide single-read path. Only a single stream (C=1) uses an observed copy continuation (wide copy, B=17..64), through the page, context, and generation limits. Each logprob-enabled stream contributes a single target row to a mixed batch. The frontend loads `kimi_fast_batch_step_wide` when available. C callers using it supply a 48-token tail per result in addition to the 16 inline tokens.

## 4. Launch Across 6 Ranks

### Upgrading from `v1.2.0` (all 6 ranks together)

`v1.3.0` bumps the `StartupDigest` wire magic from `KIMIV815` to `KIMIV816` and sets DSpark W6 bit 24 in `sched_ready`.
A mixed `v1.2.0` / `v1.3.0` cluster therefore fails closed at the startup handshake: stop all 6 ranks, stage the same
`v1.3.0` `libkimi_fast.so` and `kimi-serve` on every node, then start them together. The on-disk NVMe prefix cache key
stays `KIMIV807` when `--turbo` is off, so an existing `--nvme-cache-dir` stays valid for default-mode runs.

### Peer Ordering & RDMA Device Discovery
- **`--peers`:** Comma-separated list of `IPv4:port` endpoints in rank order (`index 0` = `--rank 0`, ..., `index 5` = `--rank 5`). Always specify the explicit bootstrap port (e.g. `:29500`) on every entry.
- **`--verbs`:** Comma-separated `<ib_dev>:<gid_idx>` pairs for your dual-rail ConnectX-7 RoCE interfaces. Inspect local device names and RoCE v2 GID indices on each Spark with `ibv_devinfo -v` or `rdma link show` and `show_gids`.

Start followers (`--rank 1..5`, which bind **no HTTP port**) and rank `0` (HTTP/SSE API on `127.0.0.1:8199`):

```bash
# Example RFC 5737 documentation IPv4s — replace with your 6 isolated RoCE peer IPv4:port endpoints
PEERS="192.0.2.11:29500,192.0.2.12:29500,192.0.2.13:29500,192.0.2.14:29500,192.0.2.15:29500,192.0.2.16:29500"
VERBS="rocep1s0f0:3,roceP2p1s0f0:3"

# Recommended v1.3.0 launch profile (CLI default --max-model-len is 262144):
# 1M native per-request context + 2M exact 6-way sharded BF16 KV pool
# (C=1..16 continuous batching, 256-token Radix Prefix Cache, ~6.6-7.5 GiB free RAM/node with prefill replicas)
RANK=0
./front/target/release/kimi-serve \
  --model ~/models/Kimi-K3.1-Pro-exlr8-k1p5 \
  --draft ~/models/Kimi-K3.1-Pro-DSpark \
  --lib ./build/libkimi_fast.so \
  --host 127.0.0.1 --port 8199 \
  --rank "${RANK}" --peers "$PEERS" --verbs "$VERBS" \
  --max-model-len 1048576 --kv-cache-tokens 2097152 \
  --max-batch-rows 4096 --spec-len 8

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

### Modes

| | Default | `--turbo` (opt-in) |
|---|---|---|
| Output contract | lossless: `0`-ULP vs MXFP8, `KL = 0` | lossy dense weights and lossy `C=1` draft rows |
| Dense decode weights | Z2B-MXFP8 (`490` tensors, lossless) | profile `2`: `W4A8` KDA `qkvg` (`69`), `W6A8` other `400` + `lm_head` |
| MoE in `C=1` tree verify | full top-16 per row | Foveated-EDV, `<= 36` unique experts per layer, row 0 exact |
| DSpark drafter | draft-only `W6A8` layers + compact `w_fc` head | same |
| Prefix caches | every request publishes | requests that commit a filtered draft row stop publishing |
| `speedbench quick` (6× Spark, `4621a66`) | `29.47` tok/s, `89.50 ms`/step, TTFT `494.5 ms` | `35.23` tok/s, `73.08 ms`/step, TTFT `547.1 ms` |
| Free RAM per node after boot | `6.66–7.55 GiB` | `8.12–9.07 GiB` |

`speedbench quick` numbers come from `results/kimi_fast_v130_quick.json` and `results/kimi_fast_v130_turbo_quick.json`. Free RAM after boot (`MemAvailable`), cluster time-to-healthy and the `0/6` rank error counts were recorded from the live 6-node cluster boot and run logs of the `4621a66` benchmark runs; they are not stored in the `speedbench` JSON files. See [benchmarks.md](benchmarks.md) for every protocol.

### Default: lossless Z2B-MXFP8 dense decode weights (no flag)
Without `--turbo`, a `pack_v6` boot recompresses the large-N dense decode tensors to **Z2B-MXFP8**, a lossless bit-plane re-encoding of the same MXFP8 bytes (about `7.2–7.4` bits/weight including scales). Outputs are **bit-identical (0 ULP)** to MXFP8 on every path. There is no flag and no `KIMI_*` variable, and `rank{r}.kimi` files are unchanged (no repack).

- **What changes:** KDA `qkvg` + `f_a` + `b` (the fused decode launch), the MLA input projections `q_a` + `kv_a` + `g_proj` + indexer `wk` (also one fused decode launch), every `o_proj`, every TP6 MoE `up_proj` shard (`1216 | 1184 × 3584`), the layer-0 dense `gate` + `up` pair and the `lm_head` shard are encoded on all host cores, copied into `cudaMalloc` arenas and decoded once on the GPU against their MXFP8 source byte for byte before use. MoE `down_proj` (`608 | 576 × 7168`), the layer-0 dense `down` and experts stay MXFP8: `down_proj` decodes slower cold and on wide verification rows, and dense `down` shrinks by only `2%` with no faster GEMV (`bench/bench_z2b_moe_dense`). MLA `q_b`, indexer `wq_b` and `weights_proj` stay MXFP8 because their decode launches measured no faster from Z2B. A tensor that would not shrink, or that fails validation or GPU verification, stays MXFP8 (rank 4: one `o_proj`).
- **Boot and memory:** with all tensor sets, `bench/test_z2b_engine_wire` (rank 2) compresses `490` tensors (`1` kept MXFP8) in `2.64 s` with a MemAvailable net gain of `+681 MiB`; the live rank-0 boot in the `aebd6c1` `v1.3.0` benchmark session took `2.75 s` (`6774.8 → 5947.7 MiB`). All other `SEC_DENSE` / `SEC_VOCAB` tensors move to new VMM arenas and every MXFP8 slab is released. The `+681 MiB` already accounts for a `64 MiB` decode scratch for the boot stream. During compression RAM exceeds the plain boot by at most one group of blobs (`~512 MiB`) plus staging.
- **Decode:** the decode GEMV reads the blobs directly (`bench/test_z2b_engine_wire`, all layers in sequence, rank 4): KDA 6-segment launch `273.5 → 247.9 µs` per layer at `M=6`, `o_proj` `66.6 → 63.5 µs`, `lm_head` `885 → 761 µs`, about **`-1.8 / -2.2 / -2.5 ms` per decode step at `M=1 / 6 / 16`**. The MLA input launch adds `141.5 → 125.5 µs` per MLA layer at `M=6` (rank 3, about `-0.38 ms` per step over `24` layers). MoE `up_proj` runs `2.0–2.9 µs` faster per layer behind the engine's decode L2 prefetch (about a tie fully cold) and the dense `gate` + `up` launch `36–65 µs` faster: another **`-0.22..-0.31 ms` per step at `M=1 / 6`**. Wide verification (17..64 rows) uses a multi-tile kernel that decodes each weight fragment once for all row tiles (`-1.9 / -5.3 / -40.5 ms` per step at `24 / 48 / 64` rows; MoE `up_proj` adds `+0.5 / -3.3 / -5.4 ms`).
- **Prefill:** on the normal aligned engine path, prefill avoids writing an MXFP8 copy of a Z2B tensor to DRAM. Below `256` rows (`launch_mxfp8_prefill_gemm`, the prefill_v7 L1-direct GEMMs) a GEMM decodes the Z2B panels into its SMEM B tiles; at `256` rows and above the prefill_v7 repack decodes straight into the repacked layout (`include/kimi_l1_gemm_fused.cuh`). Both are bit-identical to the MXFP8 GEMMs. Every weight-dependent prefill GEMM of one chunk, replayed on rank 2 (cold L2): `101.5 / 612.2 ms` (MXFP8, `v1.2.0`) → `152.6 / 674.4 ms` (the earlier `aebd6c1` candidate, which decoded every tensor into a scratch first: about `60 ms` of extra DRAM traffic per chunk) → `95.5 / 613.7 ms` at `M = 115 / 4096` (`4621a66`). End to end on 6× Spark, `aebd6c1 → 4621a66`: `speedbench quick` median TTFT `576 → 494.5 ms`, `128K` cold prefill `798.0 → 809.4 tok/s`. Other L1-tile consumers, stage-capacity fallbacks, and GEMMs whose activation scales are only byte-aligned still decode into a per-stream scratch (`64 MiB` for the boot stream; other streams allocate theirs on first use).
- **Fallback:** the safetensors loader and v7-repacked weights keep plain MXFP8, and `--turbo` skips Z2B entirely (it converts to W4 / W6 instead). A VMM unmap/map failure while releasing slabs stops startup (as with `--turbo`).

### Optional: `--turbo` (opt-in, LOSSY W4A8 / W6A8 dense decode weights)
`--turbo` trades accuracy for decode speed. It is **off by default**; without it the engine stays lossless (MXFP8 / Z2B-MXFP8).

- **Weight profile (compile time):** one `--turbo` flag selects whatever the library was built with. Build with `make EXTRA_CXXFLAGS=-DKIMI_TURBO_PROFILE=<n>` (default `2`): `0` = **W4** (`v1.2.0` behavior: every converted tensor W4A8, `lm_head` MXFP8), `1` = **W6** (every converted tensor and `lm_head` W6A8), `2` = **HYBRID** (KDA `qkvg` W4A8, every other converted tensor and `lm_head` W6A8). The profile is part of the startup digest and the NVMe prefix-cache fingerprint when `--turbo` is on, so ranks built with different profiles refuse to start together and never share cache entries. Without `--turbo` the profile has no effect.
- **Foveated-EDV MoE (compile time, `--turbo` only):** in a `C=1` speculative tree verify (`2..16` rows) each MoE layer streams at most `KIMI_TURBO_EDV_MAX_U` unique routed experts (build with `make EXTRA_CXXFLAGS=-DKIMI_TURBO_EDV_MAX_U=<n>`, default `36`, `0` = off, otherwise `31..255` (a compile-time check): row 0's `16` experts plus one pinned pick per draft row must fit; not an env var). Row 0 (the committed root) keeps its full top-16 and is bit-identical to the unfiltered engine. Every draft row keeps its largest-gate pick (the valid slot with the largest finite positive gate, smallest slot on ties). Router order is by biased score, so slot 0 is not always that pick. The remaining experts of the draft-row union are ranked by `EDV(e) = sum_r path_prob[r] * gate[r][e]` (ties by expert id) until the cap is reached. Each draft row keeps every pick whose expert survived, with its gates rescaled to the original row sum as `(g / kept_sum) * orig_sum`, and drops the others. NaN, `±Inf` and negative gates count as `0` and are written back as `0`, and a zero or non-finite sum leaves the gates unscaled. The filter runs inside the MoE dispatch kernel (no extra launch, no collective; integer and fixed-order float math, so all ranks pick the same set from the rank-identical tree). `M=1` decode, prefill, micro-prefill, `C>1` batches and non-`--turbo` builds of the dispatch are unchanged (bit-identical SASS for the default kernel). Draft rows are lossy: accepted draft tokens and the bonus token come from filtered rows, so the cap is part of the startup digest (`sched_ready` bits `3..10`) and the NVMe prefix-cache fingerprint when `--turbo` is on. Once a request commits a filtered draft row (`num_accepted > 1` on an EDV-armed verify), its later KV pages and KDA checkpoints are neither published to the RAM prefix cache nor spilled to NVMe (`sched_v7_seq_disable_prefix_publish`), so no other request can reuse state derived from that draft tree. Blocks it registered earlier stay valid. Component numbers (`build/test_edv_moe rank2.kimi`, `M=6`, synthetic sigmoid top-16 routing with `U ≈ 55.5`, `path_prob = 0.75^r`): cold-L2 MoE `277.3 → 185.4 µs/layer` at cap `32` (`25.5 → 17.1 ms` per step over 92 layers, rank-local), but draft-row MoE output rel_L2 vs full top-16 is `0.16` (row 1) to `0.50–0.71` (rows 2..5). At cap `36` (default) the same benchmark gives `195.3 µs/layer`. Official 6× Spark `--turbo` run (profile `2` + cap `36`, `4621a66`, `results/kimi_fast_v130_turbo_*.json`): `35.23 tok/s` `speedbench quick` median, `73.08 ms`/step, `30/30` guard, `-0.15%` sentinel drift; steady state `C=1` `39.9 tok/s`. These include the W4 / W6 weights; EDV alone was not measured end-to-end. A mark set on a request survives `C=1` / `C>1` transitions and clears only when its sequence slot is released (`sched_v7/test_sched_v7` Test 7). Build with `0` to turn it off.
- **What changes:** at boot every rank requantizes its dense decode weights on the GPU from the loaded MXFP8 to MXFP4 (W4: E2M1 + UE8M0 per 32, `4.25` bits/weight) or MXFP6 (W6: E2M3 + UE8M0 per 32, `6.25` bits/weight). Decode runs them with the Blackwell `mma.sync ... kind::mxf8f6f4 ... e4m3.e2m1` / `e4m3.e2m3` tensor-core instructions against the unchanged MXFP8 activations. Converted: KDA `qkvg`, `o_proj`, MLA `q_a`/`q_b`/`kv_a`/`g_proj`/indexer `wq_b`, the layer-0 dense FFN and the TP6 MoE `down_proj`/`up_proj`, plus `lm_head` in profiles `1` and `2`. Routed and shared experts, the small KDA/DSA projections and `kv_b` (no MXFP8 runtime consumer) stay at full precision. No repack is needed and `rank{r}.kimi` files are unchanged.
- **Memory:** with `pack_v6` the MXFP8 copies of the converted layer tensors are released layer by layer (re-backed by a read-only zero page). Measured on `rank2.kimi` (`test_turbo_nvfp4 --pack-rank 2`, MemAvailable after vs before conversion) this frees `3.26 GiB` (profile `0`), `2.26 GiB` (profile `2`) or `1.35 GiB` (profile `1`) per rank; the W6 `lm_head` (`~150 MiB`) is added next to its MXFP8 copy, which is kept because it shares the vocab section with the embedding and the DSpark drafter packs its draft head from it. During conversion RAM exceeds the non-turbo boot by at most one layer arena plus one unreleased 128 MiB slab. With the safetensors loader the MXFP8 arenas are kept, so there is no RAM saving.
- **Prefill:** prefill sees the same quantized weights as decode. `launch_mxfp8_prefill_gemm` runs W4 keys on the W4A8 GEMM. Below `256` rows, W6 keys there and W4 / W6 keys in the prefill_v7 L1-direct GEMMs run on a GEMM that expands the tiles into SMEM; prefill_v7 repacks expand straight into the repacked layout. Both are bit-identical to the MXFP8 GEMM on the expanded weights, with no expansion in DRAM (rank-2 replay of one chunk's weight-dependent GEMMs, profile `2`: `144.6 / 658.0 ms` in the `aebd6c1` candidate → `122.4 / 618.7 ms` at `M = 115 / 4096` in `4621a66`; `v1.2.0` W4: `122.3 / 653.8 ms`). The remaining consumers, and GEMMs whose activation scales are only byte-aligned, use an exact MXFP8 expansion in a scratch (`96 MiB` for each of the two engine streams, allocated at boot, so a shortage fails startup instead of the first prefill).
- **Wide verification:** 17..64-row verify steps run the W4 projections as 16-row W4A8 tiles and the W6 projections in one W6A8 launch that streams the weights once; every row gets the same result as on the narrow decode path.
- **Library and process rules:** `--turbo` needs a `libkimi_fast.so` that exports `kimi_fast_init_v2`. `kimi-serve` refuses to start with `--turbo` against an older library instead of silently booting MXFP8. Without `--turbo` it calls the unchanged `kimi_fast_init`. One `--turbo` engine per process; a second one fails its boot without touching the first.
- **Fail-closed boot and launches:** conversion stops startup on NaN weights or reserved scales, malformed `SEC_DENSE` metadata, or any VMM unmap/map/access failure while it releases the MXFP8 slabs. A failed W4/W6 launch at run time is latched and fails the step (never a silent MXFP8 fallback).
- **Cluster rule:** pass `--turbo` on **all 6 ranks** or on none, with libraries built for the same profile. Ranks with mismatched settings fail the startup digest.
- **Quality:** W4 projections show roughly `12–13%` output rel_L2 versus the BF16 weights (MXFP8: about `4%`); W6 weights are about `1.2%` rel_L2 from MXFP8 (W4: `12.2%`, `docs/turbo-w6a8.md`). Run your own quality gate (KLD / `speedbench --quality-guard`) before you rely on any profile. `build/test_turbo_nvfp4` and `build/test_turbo_w6a8` report the component speed, accuracy and exactness checks.

### OpenAI API Behavior Notes
- `temperature` defaults to `0.0` (deterministic greedy); `seed` defaults to `0` with counter-based `Philox4x32` sampling.
- Unknown `model` IDs return HTTP `404`; invalid sampling parameters or prompts exceeding `--max-model-len` return HTTP `400`; queue overload (`max_in_flight=64`) is rejected with HTTP `503` before prompt tokenization.
- `response_format` and `tool_choice` constraints are not enforced; multimodal image parts are not supported by this text-only engine.
- Streaming `tool_calls` are emitted incrementally: the first delta for each call carries `index`, `id`, `type`, and `function.name` as soon as the call header is parsed; later deltas carry only `index` and `function.arguments` fragments as tokens arrive. Concatenating the fragments of one `index` reproduces the non-streaming `function.arguments` byte-for-byte. Typed `<|open|>argument>` payloads render as a compact JSON object in model order (string values stream character by character; number/boolean/null/object/array values are emitted once complete; a repeated key keeps its first value); raw `<|open|>json>` payloads stream verbatim with surrounding whitespace trimmed.
- `finish_reason` is `tool_calls` only when every started tool call was explicitly closed with `<|close|>call<|sep|>`. Otherwise the response still includes every parsed call (an unclosed call keeps its truncated `arguments` prefix, with no synthesized `}` or `{}`) and `finish_reason` falls back to the normal value: `"length"` when generation hit `max_tokens`, or `"stop"` when it ended at EOS or a stop sequence. Both streaming and non-streaming responses behave the same way. A call counts as unclosed when generation is cut off inside it, when the tools block or message ends before it is closed, or when the next `<|open|>call` tag starts before it is closed (the next call is then parsed separately and never merged into the unclosed one). If generation is cut inside a later call's opening tag or header, that call is omitted (its name is unknown) but the set is still treated as incomplete, so clients never see `tool_calls` for an incomplete set of calls.

---

## Runtime environment variables

The defaults below apply when the variable is unset. Set engine configuration consistently across ranks.

| Variable | Default | Effect |
|---|---|---|
| `KIMI_FAST_LIB` | Library search path | Selects the engine shared library when `--lib` is omitted. |
| `KIMI_FAST_PEERS` | Empty | Supplies the rank-ordered peer list for `kimi-serve` when `--peers` is omitted. |
| `KIMI_FAST_PACK_DIR` | Auto-discover | Searches for rank shards in the model directory and its sibling `kimi-pack-v6`. Set to `off`, `none`, or `0` to disable packed loading. |
| `KIMI_FAST_DSPARK` | Unset | Supplies the drafter weights path. The frontend also sets it from `--draft`. |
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
| `KIMI_FAST_PROFILE` | Off | Enables GPU event timing for decode stages. |
| `KIMI_FAST_TIMING` | Off | Prints engine configuration and step timing information. |
| `KIMI_FAST_V8_PROFILE` | Off | Enables profiling for the batched forward pass. |
| `KIMI_FAST_PREFILL_PROFILE` | Off | Prints rank-zero v7 prefill stage timings. Use `1` for the first chunk or `2` or `all` for every chunk. |
| `KIMI_COMM_V5_TRACE` | Off | Records per-collective transport latency for trace summaries. |
| `KIMI_FAST_DEBUG_BCAST_TREE` | Off | Broadcasts rank zero's draft tree to diagnose cross-rank divergence. |

The test harnesses also accept three optional paths. `KIMI_FAST_MODEL` selects benchmark model weights, `KIMI_DSPARK_DIR` selects drafter weights for the speculation test, and `KIMI_MODEL_DIR` selects weights for the kernel test.

## 5. Health Check & Benchmarking (`knapcio/speedbench`)

Run the `python3 -m speedbench` commands below from a checkout of [`knapcio/speedbench`](https://github.com/knapcio/speedbench) (Python 3 standard library only):

```bash
curl -s http://127.0.0.1:8199/health
curl -s "http://127.0.0.1:8199/health_generate?timeout_ms=10000"
curl -s http://127.0.0.1:8199/v1/models
curl -s http://127.0.0.1:8199/metrics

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

`/health` only reports whether the engine handle is initialized and not latched unhealthy. `/health_generate` is an end-to-end liveness probe: it submits a real 1-token greedy generation (`max_tokens=1`, `temperature=0`) through the same scheduler/engine path as normal requests and returns `200 {"status":"ok","elapsed_ms":...,"timeout_ms":...,"generated_tokens":...}` when it completes within `timeout_ms` (default `10000`, clamped to `100..=120000`; a non-integer value returns `400`). It returns `503 {"status":"unhealthy","error":...,"elapsed_ms":...,"timeout_ms":...}` when the engine is latched unhealthy, the generation reports an error, or it does not finish in time (for example a hung rank or stalled collective).

- Probes bypass the HTTP in-flight cap, are not counted in `/metrics` request/token counters, and never block `/health`.
- At most `4` probes exist at once. A probe beyond that limit is rejected immediately with `503` (`"too many health probes in flight"`) instead of waiting, so probes cannot tie up HTTP connections.
- In continuous-batching mode a probe is admitted ahead of queued regular requests, but at most `2` probes are admitted in a row while a regular request is waiting; the next free slot then goes to that request, so probes cannot starve real traffic. A probe still needs a free sequence slot: if all slots stay busy with long generations for longer than `timeout_ms`, it reports `503`. In single-stream mode the probe waits for the engine like any other request. Size `timeout_ms` for the expected worst-case wait under load.
- On timeout the probe is cancelled and the HTTP request returns `503` right away, but the probe keeps its slot in the `4`-probe limit until the engine actually drops it. In batched mode, the scheduler releases the slot after its next cancellation sweep has released the probe's sequence. In single-stream mode, the slot is released when the native generation call returns. If the engine is stuck inside a native call (for example a hung collective), timed-out probes stay counted, so later probes get an immediate `503` and probes cannot pile up behind the stall. Sequence slots are never leaked: they are released as soon as the scheduler regains control.
