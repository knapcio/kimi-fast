# Wave K-2a: Lossless Decode Kernel Changes

Three decode-path items were examined. Two are implemented with byte-for-byte parity as the acceptance criterion. The third is left as is, with the measurements behind that decision. No `KIMI_*` switches were added. The new kernels are the defaults. Each one falls back to the previous kernel only when a device capability is missing.

| Item | Before | After | Exactness | Status |
|---|---|---|---|---|
| Tree-KDA core (`kda`) | 64 CTAs (4 value slices × 16 heads) per path, plus a separate o_norm launch with `M × 16` CTAs | **48 CTAs** (3 slices × 16 heads, one per SM) with a depth-first tree walk and the o_norm epilogue fused into the same kernel | 0 ULP (y, BF16, MXFP8, scales, log, conv history) | Implemented |
| AttnRes + norm (`ares`) | `M` CTAs of 448 threads (6 of 48 SMs busy at `M = 6`) | **7-CTA thread-block cluster per row** for `M ≤ 6` (`42` CTAs at `M = 6`); legacy kernel for `M ≥ 7` | 0 ULP (BF16, MXFP8, scales) | Implemented |
| TP6-sharded MLA `w_qa / w_kva / w_idx_wk` | Replicated on all 6 ranks | Unchanged | — | Analysed and deferred (see §3) |

---

## 1. Tree-KDA: 48-CTA depth-first walk with fused o_norm

**Files:** `include/kimi_kda_tree_dfs.cuh` (new), `src/kernels_kda_mla.cu` (`kimi_kda_tree_dfs_decode_kernel`, `launch_kda_tree_log_decode`), and `sched_v7/batched_kda_swap.cu` (`batch_tree_forward`).

### Where the time went (ptxas, `sm_121a`)
- `kimi_kda_tree_log_decode_kernel` uses 76 registers and 44,448 B of SMEM, so two CTAs fit on one SM. The 64-CTA grid therefore already ran as a single wave, with two CTAs on 16 of the SMs. The *1.33-wave tail* is not the cost.
- The real costs were these:
  1. **Repeated stepping along shared paths.** Every root-to-leaf path replayed its shared prefix, so each step cost `Σ_leaves depth` instead of `M`. Examples: 7 vs 6 for the `M = 6` tree `{-1,0,1,2,3,0}`; 33 vs 16 for a complete binary tree with 16 nodes.
  2. **Phase 1 was serialized one node at a time**, with 5 `__syncthreads` per node and a dependent chain of global loads for the parents.
  3. **A second launch** of `M × 16` CTAs for o_norm, plus an FP32 `y` round trip.

### New kernel
- **Grid `(3, 16)`, one CTA per SM.** The value slices are 43/43/42 columns wide. Warp `w` owns k-rows `32w..32w+31`. Lane `l` owns two columns: `v0 + l` and `v0 + 32 + l`. The two FMA chains are independent, so step latency matches the old single chain. Each column uses the same 32-row FMA chain and the same left-associated 4-warp sum as `tree_forward`. Slicing the value dimension differently therefore cannot change any value.
- **Depth-first walk.** One thread builds an op list: `EMIT`, `LEAF`, `STEP`, `SAVE`, `RESTORE`, `ROOT`.
  - *Leaf steps are non-destructive.* The decayed state `S·dec` is recomputed from the parent registers instead of being stored, so taking a leaf branch does not overwrite the parent state.
  - *A parent state is checkpointed only when it has two or more internal children.* Children are visited leaves first, then internal children by ascending subtree size, so the heaviest subtree comes last.
  - *Two checkpoint slots are always enough when `M ≤ 16`.* With leaves excluded, a checkpointed node whose subtree holds a second live checkpoint needs at least 11 nodes, and a third checkpoint would need at least 23. The committed root is re-read from L2 and does not use a slot.
  - *Result:* every node state is computed exactly once. With fewer slots (the batched multi-sequence path), the walk replays from the root instead. That is slower but still exact.
- **Phase 1 batches the block reductions.** Each per-node norm keeps its original lane and warp butterfly order, but all `M` nodes share one barrier pair. This replaces 5 barriers per node. Conv weights, `dt_bias` and `exp(a_log)` are loaded once.
- **o_norm is fused** into the last of the three value-slice CTAs of each head to arrive, signalled by an `atomicInc` counter that resets itself. The tail uses the same expressions as `kimi_kda_onorm_gate_quant_kernel`, and it reads `y` with `ld.global.cg` after a `__threadfence()` pair.
  - Each unbatched workspace owns 16 counters initialized to zero with its activation arena. Independent workspaces can overlap, including during graph replay. Launches sharing one workspace must be ordered.
  - The batched path keeps its per-`(layer, seq, head)` arrival array.
- **Resources:** 255 registers, 31,984 B static SMEM plus 48 KiB of dynamic checkpoint SMEM, 0 B stack, 0 B spills. Tighter launch bounds spill: `(128,3)` spills 184 B. The batched path uses two slots only when a single sequence owns the grid. Both launchers check the loaded function’s dynamic SMEM limit in the current CUDA context and request the opt-in there if needed. If unavailable, the walk uses zero-slot replay.
- **Parent rule:** a parent is valid when `0 ≤ p < r`; any other value attaches the node to the committed root. This matches `tree_forward` for topologically ordered trees, which are the only trees the builders emit.

## 2. AttnRes: 7-CTA cluster per row

**Files:** `src/kernels_attnres_router.cu` (`kimi_attn_res_norm_cluster_kernel`, `launch_attn_res_norm`).

- **Why `ares` cost 2.19 ms at `C = 1`, `M = 6`.** It runs 186 launches per step (two per layer plus the final norm). Each launch puts one 448-thread CTA on each row, so only 6 of 48 SMs work. Each of those SMs streams up to 9 × 14 KiB of candidates twice, plus 43 KiB of weights.
- **New layout.** The reference CTA's 14 warps are spread over a 7-CTA cluster with 64 threads per CTA. CTA rank `c` runs reference threads `64c..64c+63`, with the same element mapping and FMA chains. The 14 per-warp partial sums (score `sq`/`dot`, then `out_sq`) are exchanged through distributed shared memory. They are combined with the reference's `lane < 14` warp butterfly. Every CTA computes the same softmax. Candidates are loaded once into registers instead of being re-read for the mix pass.
- **Resources:** 208 registers × 64 threads, 192 B SMEM, 0 B spills. There are 3 cluster barriers per row (2 when `n = 1`).
- **Selection.** Calls that launch `rows ≤ 6` use the cluster kernel when `cudaOccupancyMaxActiveClusters` reports positive occupancy for the seven-CTA launch. `rows` is `explicit_m` (the graph's `max_m` bucket with `d_state`), or `KIMI_MAX_DECODE_M = 16` when `explicit_m = 0`. A cluster configuration or resource rejection retries the legacy kernel on the same stream. Other CUDA errors are returned. `M ≥ 7` and prefill-sized `M` keep the 448-thread kernel. `AttnResImpl::Legacy` forces the old kernel for parity tests.
- **Why the cap is 6.** `6 × 7 = 42` CTAs fit in one wave on the 48-SM GB10. On GB10 the cluster kernel measured 6.50 → 6.08 µs per launch at `M = 6` (−0.078 ms/step). At `M = 16`, `16 × 7 = 112` CTAs need 3 waves and measured 6.59 → 11.20 µs (+0.857 ms/step). That cancelled the Dfs48 KDA gain at `C = 2/4/8`.
- **Launch errors.** `launch_attn_res_norm` returns its `cudaError_t` and also latches the first failure per host thread. Recorders that return a status (`engine_batch.cu`, the legacy prefill step) check the result directly. `record_pass`, `run_dynamic_ctx_v6_pass` and `exec_prefill_chunk_v5` are over the 300-line limit and are not edited here. Instead, `capture_one` and `run_profiled_pass` check the latch after recording: a failed capture discards the graph. The verify and prefill entry points in `engine_api.cu` wrap eager passes in `run_ares_checked`, which returns `KIMI_FAST_ERR_CUDA`.
- **Not done:**
  - *Folding the bank `cudaMemsetAsync` into the kernel.* That is 8 memsets per step, which is small.
  - *Moving AttnRes into the comm_v5 collective epilogues.* That would require the collective kernels to carry the 14-warp reductions.
  - Both changes edit `KimiEngine::record_pass` (401 lines) and `run_dynamic_ctx_v6_pass` (363 lines). The 300-line function rule then requires splitting both functions first.

## 3. TP6-sharded MLA dense projections: analysis, left replicated

MXFP8 costs 33/32 B per parameter. There are 24 MLA layers.

| Projection | Bytes / layer | Saved by sharding (5/6) × 24 | DRAM time saved (240 / 204 GB/s) |
|---|---:|---:|---:|
| `w_qa` `[1536, 7168]` | 11,354,112 | 227.08 MB | 0.946 / 1.113 ms |
| `w_kva` `[576, 7168]` | 4,257,792 | 85.16 MB | 0.355 / 0.417 ms |
| `w_idx_wk` `[128, 7168]` | 946,176 | 18.92 MB | 0.079 / 0.093 ms |
| **Total** | **16,558,080** (397.39 MB/step) | **331.16 MB** (0.308 GiB RAM) | **1.380 / 1.623 ms** |

The 204 GB/s figure is the measured `mla_d` effective bandwidth (878 MB in 4.30 ms).

**Why sharding needs a new collective.**
- Every output feeds a norm over the full vector, on every rank:
  - `q_norm` (RMS over 1536). Every q_b head shard reads all 1536 latent channels.
  - `kv_norm` (512) plus RoPE (64). The KV latent cache is shared by all 16 local heads.
  - The DSA indexer `k` LayerNorm (128).
- The next existing collective is `c_attn`, after `o_proj`, which is downstream of all three consumers. Sharding by head is impossible because the latents are shared across heads.
- So any row sharding adds **one all-gather per MLA layer, 24 per step**.

**Cost of that all-gather.**
- The payload is `(1536 + 576 + 128) × 2 B = 4,480 B` per row: 26.9 KB at `M = 6`, about 1 µs on the wire.
- Decode collectives are dominated by latency. The measured average is `14.18 ms / 370 = 38.3 µs` at `M = 6` and `24.52 ms / 370 = 66.3 µs` at `M = 16`.

| Variant | Saves | Adds | Net |
|---|---:|---:|---:|
| All three, one serial AG, `M = 6` | 1.38–1.62 ms | 24 × 38.3 µs = 0.92 ms | **+0.46 to +0.70 ms** |
| All three, one serial AG, `M = 16` | 1.38–1.62 ms | 24 × 66.3 µs = **1.59 ms** (above the 1.3 ms limit) | **−0.21 to +0.03 ms** |
| `w_qa` only, `M = 6` / `M = 16` | 0.95–1.11 ms | 0.92 / 1.59 ms | about 0 / loss |
| `w_kva` only | 0.36–0.42 ms | ≥ 0.92 ms | loss |
| `w_idx_wk` only | 0.08–0.09 ms | ≥ 0.92 ms | loss. Worth adding only to a q_a/kv_a all-gather that already exists (+256 B per row). |

**Decision: keep the projections replicated in K-2a.**
- The only variant that clears the bar hides the all-gather under the `w_g` GEMV. `w_g` is `[2048, 7168]`, 15,138,816 B, about 63–74 µs, and it does not depend on the gathered outputs. Hiding the all-gather there would recover about 1.38–1.62 ms per step at any `M`.
- That variant needs all of the following:
  - an asynchronous decode all-gather in `comm_v5` (today only AR send/wait and the down-router AG exist);
  - splitting the fused 4-segment MLA GEMV into a sharded launch and a replicated launch;
  - an uneven 22/22/21/21/21/21 split of `w_idx_wk`, because 128 is not divisible by 6 (or keeping it replicated);
  - row slicing in the `pack_v6` rank files and the KIMIV807 NVMe layout;
  - a `StartupDigest` bit, so that mixed builds refuse to pair.
- It belongs with the asynchronous decode-collective work, not with this lossless kernel wave.

## 4. Verification

- **Static checks (no GPU):**
  - `python3 scripts/ci_guard.py --base feat/wave-h2-batch --check-docs --strict`
  - `git diff --check`
  - `(cd front && cargo test --locked)`
  - The `ptxas -v` figures above come from CUDA 13.0 `nvcc -gencode arch=compute_121a,code=sm_121a`.
- **Host scheduler check.**
  - Coverage: every parent array for `M ≤ 8`, plus 2 × 10⁶ random trees up to `M = 16`.
  - Checked properties: each node is emitted exactly once, and always from its parent's state. The op count peaks at 38 (cap 192). With two slots, no node is ever re-stepped.
- **GPU parity and timing on one GB10 node:**

```bash
make build/test_kda_ares_parity && ./build/test_kda_ares_parity   # 0-ULP vs Paths64 / Legacy + graph timings
make -C sched_v7 test_sched_v7 && ./sched_v7/test_sched_v7       # batched tree path vs scalar split-V recurrence
make test-unit                                                    # full Tier-1 GPU unit suite
```

- **What `test_kda_ares_parity` checks.**
  - It compares outputs byte for byte against `KdaTreeImpl::Paths64` (the pre-K-2a kernel pair). It covers chains and stars for `M = 1..16`, DSpark-shaped trees, trees with several roots, binary trees, nested checkpoint cases and 240 random trees. It runs both `Dfs48` and the replay-only `Dfs48Replay`, and runs each one twice to check that the counters reset. Two independent graphs also replay concurrently against a Paths64 reference. A mismatch reports the buffer, byte offset, and expected and actual bytes.
  - It compares `AttnResImpl::Auto` against `Legacy` for `n = 1..9` and `M ∈ {1, 2, 6, 7, 16, 33, 64}`, with and without `d_state` and MXFP8. `6 | 7` is the cluster cap boundary. With `d_state`, `explicit_m` is the engine's `max_m` bucket (4, 6, 8 or 16).
  - It then times both pairs in CUDA graphs, using the production launch shape: `d_state` with the `max_m` bucket as `explicit_m`. `M = 6` exercises the cluster kernel; `M = 16` should show no change. It prints the projected change in ms per step, using 69 KDA layers and 186 AttnRes launches.
- **End to end:** run with `KIMI_FAST_PROFILE=1` and compare the `kda=` and `ares=` buckets against the Wave H-2 build at `C = 1`, `M = 6`. Then confirm `KL = 0` and identical greedy outputs with `make check`.
