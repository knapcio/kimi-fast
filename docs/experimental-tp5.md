# Experimental five-rank serving

This target-only Kimi K3.1 Pro engine serves a single sequence on five DGX Sparks over dual-rail RoCE. It supports text, greedy decoding and one in-memory checkpoint for exact prompt-prefix reuse. It accepts a total sequence length of up to 524,288 tokens. The existing six-rank engine is still the default build.

Five ranks own 20, 19, 19, 19 and 19 of the 96 attention heads, with each rank padded to 24 for the kernels. The five MoE shards divide 24 aligned blocks of 128 channels. Rotating the four-block shard through the ranks across layers balances resident expert memory. The packer writes compact lossless expert scales and can shard vocabulary embeddings. The ranks verify their common pack fingerprint and runtime protocol before opening the API.

## Build and pack

Use the prerequisites in the [quick start](../README.md#-quick-start), including a CUDA toolkit with `sm_121a` support and the development package for `libibverbs`. Build `kimi-serve` and the separate five-rank library and packer from the same revision.

```bash
make -f Makefile.tp5 -j"$(nproc)"
(cd front && cargo build --release --locked)
```

On each node, set `MODEL` to the local path of the same K3.1 Pro exlr8-k1p5 checkpoint. Set `PACK_DIR` to a separate directory and `RANK` to that node's zero-based rank from 0 to 4. Allow at least 108 GiB per pack in addition to the source weights and enough space for the staged output. A compact pack requires a fresh output filename.

```bash
mkdir -p "$PACK_DIR"
./build/tp5/kimi_pack_v6 --model "$MODEL" --out "$PACK_DIR/rank$RANK.kimi" \
  --rank "$RANK" --num-layers 93 --experimental-tp5 --rotate-tp5-moe \
  --compact-scales --sharded-embed
./build/tp5/kimi_pack_v6 --verify "$PACK_DIR/rank$RANK.kimi" \
  --rank "$RANK" --num-layers 93 --experimental-tp5 --metadata-only
```

## Start the five ranks

On every node, set `PEERS` to the same comma-separated list of five RoCE IPv4 endpoints in rank order and `VERBS` to its two local `device:gid-index` entries. Use the same context and cache capacity on every rank. Start rank 0 and its four followers on the isolated network described in [the running guide](running.md).

```bash
env -u KIMI_FAST_DSPARK -u KIMI_FAST_LAYERS KIMI_FAST_PACK_DIR="$PACK_DIR" \
  ./front/target/release/kimi-serve --lib ./build/tp5/libkimi_fast_tp5.so \
  --model "$MODEL" --rank "$RANK" --peers "$PEERS" --verbs "$VERBS" \
  --host 127.0.0.1 --port 8199 --max-model-len 524288 --kv-cache-tokens 524288 \
  --max-batch-rows 12 --no-l2-prefetch
```

Check `GET /health` on rank 0. For a first generation, send a chat completion with `temperature` set to `0`. Keep the unauthenticated API on loopback or use a tunnel.

## Validation and open work

| Revision and setup | Observed result |
|---|---|
| `c3f2b22`, 93 layers on five physical DGX Sparks | All ranks loaded and served on a 524,288-token allocation. The longest verified cold prompt was 2,049 tokens. Short response, tool call, and three-marker retrieval checks passed. |
| `c3f2b22`, one 365-token completion | 11.40 tok/s without a drafter. The same request through the deployed TP6 engine with its drafter gave 86.84 tok/s. |
| `c3f2b22`, per-rank memory | 107.125–107.320 GiB of packed weights per rank. Minimum sampled available memory across the five hosts was 3.707 GiB. |
| `f84dc09` versus `3b82d6d`, two real layers on five physical DGX Sparks | Five requests had the same outputs and usage. The 95-input, 10-output-token case took 0.492 s with KDA batching and 1.279 s with MLP batching alone. |
| `f84dc09`, native CUDA tests | Complete FP32 KDA rank contributions, convolution history and recurrent state matched bit for bit on five ranks with the real first MoE layer weights. A four-layer SimMesh prefill test crossed the DSA threshold, restored a partial page and resumed scalar decode. |

The 524,288-token figure is allocated capacity. Cold and cached prefill at production context lengths, repeated full-model decode measurements, DSpark, concurrent sequences, stochastic sampling, vision and an upstream TP6 regression run remain open. The two-layer latency numbers are specific to that diagnostic and do not predict full-model throughput.
