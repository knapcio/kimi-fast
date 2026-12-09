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

For what the modes do under the hood, see [internals.md](internals.md).

---

## 1. What you need

| | |
|---|---|
| **Hardware** | 6× NVIDIA DGX Spark (Blackwell GB10 `sm_121a`, 128 GB unified LPDDR5x per node) |
| **Network** | A dedicated, isolated dual-rail 200G ConnectX-7 RoCE fabric (e.g. MikroTik CRS812), plus a separate LAN or Tailscale for management |
| **Disk** | ~600 GB free per node for the weights (`~564 GiB` model + `4.96 GB` DSpark drafter). Add ~95 GB per node if you pre-pack the weights |
| **Software** | CUDA Toolkit (`nvcc` supporting `sm_121a`), `g++` (C++17), `libibverbs-dev` |
| **Build node only** | Rust `>= 1.88` (`cargo`; pinned via `rust-version = "1.88"` in `front/Cargo.toml`) |

You build on one node and copy `build/libkimi_fast.so` and `front/target/release/kimi-serve` to the other five.

---

## 2. Download the weights

Run on all 6 nodes. The weights come straight from Hugging Face, under each checkpoint's upstream license
(see [NOTICE](../NOTICE)):

```bash
hf download kindlingai/Kimi-K3.1-Pro-exlr8-k1p5 \
  --local-dir ~/models/Kimi-K3.1-Pro-exlr8-k1p5

hf download Inferact/Kimi-K3.1-Pro-DSpark \
  --local-dir ~/models/Kimi-K3.1-Pro-DSpark
```

### Optional: pre-pack the weights for a fast boot

Packing each node's share of the weights once into a `rank{r}.kimi` file lets the engine stream it straight into
GPU memory with `O_DIRECT`. That skips safetensors parsing and keeps the Linux page cache out of the way. A packed
cluster starts in about 20 s. The default lossless weight compression also needs a packed boot.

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

At launch the engine looks for the packed file in this order:

1. `KIMI_FAST_PACK_DIR`, for example `export KIMI_FAST_PACK_DIR=~/models/kimi-pack-v6`
   (set it to `off`, `none` or `0` to skip packed loading)
2. `<model_dir>/rank{rank}.kimi`
3. `<model_dir>/../kimi-pack-v6/rank{rank}.kimi`

If it finds none, it falls back to streaming the safetensors checkpoint. Re-run `kimi_pack_v6` whenever you replace
the source weights.

---

## 3. Build

Build on one ARM64 DGX Spark. Set `CUDA_HOME=/path/to/cuda` if your CUDA Toolkit is not under `/usr/local/cuda`.

```bash
# Core CUDA/C++ engine (build/libkimi_fast.so)
make -j$(nproc)

# Rust OpenAI server (front/target/release/kimi-serve; requires Rust >= 1.88)
(cd front && cargo build --release --locked)

# Optional: server unit and mock-FFI integration tests
(cd front && cargo test --locked)
```

Then `rsync` `build/libkimi_fast.so` and `front/target/release/kimi-serve` to the remaining 5 nodes.

---

## 4. Launch

Before you start, read the [memory rules](#8-memory-rules-on-gb10): never launch while a big download or copy is
running on a node.

### Peers and RDMA devices

- **`--peers`:** comma-separated `IPv4:port` endpoints in rank order (index 0 = `--rank 0`, ..., index 5 =
  `--rank 5`). Always give the bootstrap port (e.g. `:29500`) on every entry.
- **`--verbs`:** comma-separated `<ib_dev>:<gid_idx>` pairs for your two ConnectX-7 RoCE rails. Find the device names
  and RoCE v2 GID indices on each Spark with `ibv_devinfo -v`, or `rdma link show` and `show_gids`.

### Start the six ranks

Ranks 1 to 5 are followers and bind **no HTTP port**. Rank 0 serves the HTTP/SSE API on `127.0.0.1:8199`.

```bash
# Example RFC 5737 documentation IPv4s — replace with your 6 isolated RoCE peer IPv4:port endpoints
PEERS="192.0.2.11:29500,192.0.2.12:29500,192.0.2.13:29500,192.0.2.14:29500,192.0.2.15:29500,192.0.2.16:29500"
VERBS="rocep1s0f0:3,roceP2p1s0f0:3"

# Recommended v1.3.0 launch profile
RANK=0
./front/target/release/kimi-serve \
  --model ~/models/Kimi-K3.1-Pro-exlr8-k1p5 \
  --draft ~/models/Kimi-K3.1-Pro-DSpark \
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

### Upgrading from `v1.2.0`

Upgrade all 6 ranks together. A mixed `v1.2.0` / `v1.3.0` cluster fails closed at the startup handshake.

1. Stop all 6 ranks.
2. Put the same `v1.3.0` `libkimi_fast.so` and `kimi-serve` on every node.
3. Start them together.

Why: `v1.3.0` bumps the `StartupDigest` wire magic from `KIMIV815` to `KIMIV816` and sets DSpark W6 bit 24 in
`sched_ready`. The on-disk NVMe prefix cache key stays `KIMIV807` when `--turbo` is off, so an existing
`--nvme-cache-dir` stays valid for default-mode runs.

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
  `timeout_ms`, it reports `503`. Size `timeout_ms` for the expected worst-case wait under load.
- In single-stream mode the probe waits for the engine like any other request.

What happens on a timeout:

- The probe is cancelled and the HTTP request returns `503` right away.
- The probe keeps its place in the `4`-probe limit until the engine actually drops it. In batched mode that is after
  the scheduler's next cancellation sweep; in single-stream mode, when the native generation call returns.
- If the engine is stuck inside a native call (for example a hung collective), timed-out probes stay counted. Later
  probes then get an immediate `503`, so probes cannot pile up behind the stall.
- Sequence slots are never leaked: they are released as soon as the scheduler regains control.

### Benchmarks with `knapcio/speedbench`

Run these from a checkout of [`knapcio/speedbench`](https://github.com/knapcio/speedbench) (Python 3 standard library
only):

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

Our own results and the method are in [benchmarks.md](benchmarks.md).

---

## 6. Modes: default and `--turbo`

| | Default | `--turbo` (opt-in) |
|---|---|---|
| Output contract | lossless: `0`-ULP vs MXFP8, `KL = 0` | lossy dense weights and lossy `C=1` draft rows |
| Dense decode weights | Z2B-MXFP8 (`490` tensors, lossless) | profile `2`: `W4A8` KDA `qkvg` (`69`), `W6A8` other `400` + `lm_head` |
| MoE in `C=1` tree verify | full top-16 per row | Foveated-EDV, `<= 36` unique experts per layer, row 0 exact |
| DSpark drafter | draft-only `W6A8` layers + compact `w_fc` head | same |
| Prefix caches | every request publishes | requests that commit a filtered draft row stop publishing |
| `speedbench quick` (6× Spark, `4621a66`) | `29.47` tok/s, `89.50 ms`/step, TTFT `494.5 ms` | `35.23` tok/s, `73.08 ms`/step, TTFT `547.1 ms` |
| Free RAM per node after boot | `6.66–7.55 GiB` | `8.12–9.07 GiB` |

Where these numbers come from:

- `speedbench quick`: `results/kimi_fast_v130_quick.json` and `results/kimi_fast_v130_turbo_quick.json`.
- Free RAM after boot (`MemAvailable`), cluster time-to-healthy and the `0/6` rank error counts: the live 6-node
  boot and run logs of the `4621a66` benchmark runs. They are not stored in the `speedbench` JSON files.
- Every protocol is described in [benchmarks.md](benchmarks.md).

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

Two things are fixed when you build the library, not at launch:

| Build option | Default | Values |
|---|---|---|
| `make EXTRA_CXXFLAGS=-DKIMI_TURBO_PROFILE=<n>` | `2` | `0` = all W4, `lm_head` MXFP8 (`v1.2.0` behavior) · `1` = all W6 · `2` = HYBRID (KDA `qkvg` W4, the rest and `lm_head` W6) |
| `make EXTRA_CXXFLAGS=-DKIMI_TURBO_EDV_MAX_U=<n>` | `36` | `0` = off · `31..255` = most unique experts per MoE layer in a `C=1` tree verify |

Both are compile-time macros, not env vars. Details, memory savings and measured error:
[internals.md](internals.md#--turbo-lossy-4-bit-and-6-bit-weights).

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

---

## 8. Memory rules on GB10

On NVIDIA GB10, the Linux page cache and GPU memory share the same 128 GB LPDDR5x pool. Two rules follow:

- **Never** launch the cluster while a large checkpoint download, `rsync` or `tar` is running.
- Keep a per-node `MemAvailable` watchdog floor (`>= 1.5–3.5 GiB`) so no Spark hits the kernel OOM killer.

**What to expect after boot** with the recommended `v1.3.0` profile
(`--max-model-len 1048576 --kv-cache-tokens 2097152 --max-batch-rows 4096 --spec-len 8`, 6× Spark, `4621a66`):

| Mode | Free unified RAM per node |
|---|---|
| Default | **`6.66–7.55 GiB`** |
| `--turbo` | **`8.12–9.07 GiB`** |

These figures include the prefill replicas (`+3.30 GiB`/rank) and `92/92` decode MoE sign factoring
(`15.39 MiB`/rank).

**Prefill replicas.** To speed up prompt reading, each rank keeps a copy of its peers' `shared_k2` and router shards
when every rank has room.

- Cost: up to **`3.30 GiB`** per node (`2.38 GiB` with shared K2 only). Free RAM after boot drops by that amount.
- Ranks agree in lockstep. They skip the replicas when the RAM plan or live `MemAvailable` leaves less than a `2 GiB`
  margin over the lazily allocated workspaces.
- Rank 0 logs the outcome at startup as `prefill replicas: shared_k2=… router=…`.
- Skipping the replicas frees up to another `3.30 GiB` per node.

**Bigger KV pool.** A **`2.5M`** (`2,621,440`) token pool is available with `--kv-cache-tokens 2621440`. Larger
settings are clamped by the engine's unified-RAM guard.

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

- `temperature` defaults to `0.0` (deterministic greedy). `seed` defaults to `0` with counter-based `Philox4x32`
  sampling.
- Unknown `model` IDs return HTTP `404`.
- Invalid sampling parameters, or prompts exceeding `--max-model-len`, return HTTP `400`.
- Queue overload (`max_in_flight=64`) is rejected with HTTP `503` before prompt tokenization.

**Not supported**

- `response_format` and `tool_choice` constraints are not enforced.
- Multimodal image parts are not supported by this text-only engine.

**Streaming tool calls**

- `tool_calls` are emitted incrementally.
- The first delta for each call carries `index`, `id`, `type` and `function.name`, as soon as the call header is
  parsed.
- Later deltas carry only `index` and `function.arguments` fragments as tokens arrive.
- Concatenating the fragments of one `index` reproduces the non-streaming `function.arguments` byte-for-byte.
- Typed `<|open|>argument>` payloads render as a compact JSON object in model order. String values stream character
  by character; number/boolean/null/object/array values are emitted once complete; a repeated key keeps its first
  value.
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

---

## 11. Runtime environment variables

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

The test harnesses also accept three optional paths. `KIMI_FAST_MODEL` selects benchmark model weights,
`KIMI_DSPARK_DIR` selects drafter weights for the speculation test, and `KIMI_MODEL_DIR` selects weights for the
kernel test.
