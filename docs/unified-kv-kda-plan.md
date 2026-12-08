# Unified KV & KDA State Architecture (`C=1` and `C>=2`)

**Scope:** Read-only architectural specification for `kimi-fast` (`src/`, `ctx_v6/`, `sched_v7/`, `nvme_cache_v8/`).  
**Target Release Wave:** Separate implementation wave gated under `make test`, `C=1`/`C=4` `0`-diff golden regression, and `speedbench quick`/`load`/`longctx`.  
**Baseline Commit Inspected:** `cdd709d` (`develop`, post-`v1.1.0` + Wave F).  
**Hardware Envelope:** 6× NVIDIA DGX Spark (Blackwell GB10 `sm_121a`, 128 GB unified LPDDR5X, ~210 GB/s sustained DRAM BW, dual-rail 200G CX-7 RoCE, 93 layers = 69 KDA + 24 MLA, TP6).

---

## 1. Current Dual-State Inventory

Today `libkimi_fast.so` operates **two independent state worlds** and synchronizes them across every `C=1 ↔ C>=2` transition, sequence switch, 256-token prefix-cache boundary, and time-sliced concurrent prefill chunk:

- **World A (`C=1` Legacy/Fast-Path State on `KimiEngine`):** Fixed per-layer arrays `kda_states[69]`, `conv_hist[69]`, `kda_tree_logs[69]`, `conv_tree_hist[69]` in `state_dev_ptr`, plus 24 flat-contiguous `CtxV6LayerPool` objects (`ctx_pools[24]`, `world_size=1`), tracked via `c1_mirror_seq_id`.
- **World B (`C>=2` & Prefix-Cache Authoritative State on `SchedEngine`):** Multi-slot GPU slabs `d_kda_state_slab`, `d_kda_conv_slab`, `d_mla_kv_slab`, `d_dsa_kv_slab`, `d_kv_page_bounds`, per-sequence `d_page_table`, and `d_seq_kda_roots`, paired with `BatchExecArena`.

### 1.1 Exact Buffer & Pointer Inventory (Per Rank)

| Domain | Symbol & Exact Citation | Shape / Layout | Per-Rank Memory (`sharded_kv=1`, `2M` KV) | Per-Rank Memory (`sharded_kv=0`, `256K` KV) | Role / Redundancy |
|---|---|---|---|---|---|
| **World A (C=1 KDA)** | `KimiEngine::kda_states[69]` (`src/engine_state.h:964`, `src/engine_api.cu:225,246`) | `[69][16, 128, 128]` FP32 in `state_dev_ptr` | **69.00 MiB** | **69.00 MiB** | **100% duplicate** of 1 `sched_v7` KDA slot |
| **World A (C=1 Conv)** | `KimiEngine::conv_hist[69]` (`src/engine_state.h:966`, `src/engine_api.cu:227,248`) | `[69][9, 2048]` BF16 in `state_dev_ptr` | **2.43 MiB** | **2.43 MiB** | **100% duplicate** of 1 `sched_v7` conv slot |
| **World A (C=1 Tree Log)** | `KimiEngine::kda_tree_logs[69]` (`src/engine_state.h:965`, `src/engine_api.cu:226,247`, `include/kimi_kernels.cuh:214-216`) | `[69][16, 16, 388]` FP32 (`397,312 B/layer`) | 26.14 MiB | 26.14 MiB | **Keep & promote** to shared `C=1..16` Tree-KDA log scratch! |
| **World A (C=1 Conv Log)** | `KimiEngine::conv_tree_hist[69]` (`src/engine_state.h:967`, `src/engine_api.cu:228,249`) | `[69][16, 9, 2048]` BF16 (`589,824 B/layer`) | 38.81 MiB | 38.81 MiB | **Keep & promote** to shared `C=1..16` Tree-KDA conv scratch! |
| **World A (Sync Ptr Tables)** | `d_eng_kda_ptrs`, `d_eng_conv_ptrs`, `d_ctx_mla_ptrs`, `d_ctx_dsa_ptrs`, `d_ctx_stage_mla_ptrs`, `d_ctx_stage_dsa_ptrs` (`src/engine_state.h:745-750`, `src/engine_api.cu:273-298`) | 6 device pointer arrays (`69×2 + 24×4` ptrs) | ~2 KiB | ~2 KiB | Exists **only** for 1-kernel C1↔sched sync (`DELETE`) |
| **World A (C=1 KV Mirror)** | `KimiEngine::ctx_pools[24]` (`src/engine_state.h:968`, `src/engine_api.cu:253-262, 870-874`, `ctx_v6/dsa_indexer.cu:2216-2269`) | `d_mla_pages` `[24][cap,576]` + `d_dsa_pages` `[24][cap,128]` + `d_page_bounds` `[24][pages]` (`1,552 B` aligned) + `d_stage_mla/dsa` (`528 KiB`) | **133.1 MiB** (`cap=4096`) | **8,487 MiB** (`cap=262144`) | **100% duplicate** of `sched_v7` KV pages + `BatchExecArena::stage_*` |
| **World A (C=1 DSA Scratch)** | `KimiEngine::dsa_scratch` (`src/engine_state.h:970`, `src/engine_api.cu:265`, `ctx_v6/dsa_indexer.cu:2309-2351`) | `d_scores/pos/slots`, `d_page_ub/order/flags`, `d_hist1..3`, `d_merge_*` (`max_m=16`) | **3.35 MiB** (`16` pages) | **~51.4 MiB** (`1024` pages) | **Duplicate** of `BatchExecArena::dsa_scr_*` (`engine_batch.cu:2005`) |
| **World A (MLA Scratch)** | `KimiEngine::mla_scratch` (`src/engine_state.h:971`, `ctx_v6/tree_mla_paged.cu:1561`) | `[16, 16, 16, 514]` FP32 | 8.03 MiB | 8.03 MiB | Shared by `C=1` & `C>=2` (`KEEP`) |
| **World A (Mirror Tag)** | `KimiEngine::c1_mirror_seq_id` (`src/engine_state.h:639`), `dsa_bounds_dirty[24]` (`src/engine_state.h:969`) | Host state flags | — | — | Root source of stale-mirror / transition bugs (`DELETE`) |
| **World B (sched KDA Slab)** | `SchedEngine::d_kda_state_slab` + `d_kda_conv_slab` (`sched_v7/sched_internal.h:402-403`, `sched_v7/seq_pool.cpp:356-359`, `src/engine_api.cu:950-960`) | `[S_kda, 69, 16, 128, 128]` FP32 + `[S_kda, 69, 9, 2048]` BF16 (`71.426 MiB/slot`) | **2,428.5 MiB** (`34` slots) | **2,428.5 MiB** (`34` slots) | **Authoritative**. `+12..16` slots (**`857–1,143 MiB`**) exist *only* for ephemeral `C>=2` SpecTree nodes! |
| **World B (sched KV Slab)** | `SchedEngine::d_mla_kv_slab` + `d_dsa_kv_slab` + `d_kv_page_bounds` (`sched_v7/sched_internal.h:404-407`, `sched_v7/seq_pool.cpp:365-377`) | `[local_pages, 24, 256, 576]` + `[..., 128]` + `[local_pages, 24]` bounds | **11.58 GiB** (`1,366` local pages = `2M` global) | **8.48 GiB** (`1,024` local pages = `256K` global) | **Authoritative** global KV pool |
| **World B (sched Indirection)** | `SchedEngine::arena.d_seq_kda_roots[max_seqs]`, `seqs[i].d_page_table[max_seq_pages]` (`sched_v7/sched_internal.h:327, 357`, `seq_pool.cpp:334, 348`) | `[32]` `u32` + `[32][8192]` `u32` | 1.00 MiB | 0.13 MiB | **Authoritative** device indirection tables |
| **World B (Batch Staging)** | `BatchExecArena::stage_mla` + `stage_dsa` (`src/engine_state.h:336-337`, `src/engine_batch.cu:1906-1907`) | `[24, 64, 576]` + `[24, 64, 128]` BF16 | 2.06 MiB | 2.06 MiB | **Keep & promote** to unified `C=1..16` KV staging slab |
| **World B (Batch KDA Meta)** | `BatchExecArena::d_kda_in/out/st/cnt` (`src/engine_state.h:384-387`) | `4 × [64]` `u32` | 1 KiB | 1 KiB | Drives `sched_v7` batched KDA |

**Total Duplicated / Ephemeral-Bloated Memory Per Rank (`sharded_kv=1`, `2M` KV):**
- Direct `C=1` mirror waste: `71.43 MiB` (`kda_states` + `conv_hist`) + `136.5 MiB` (`ctx_pools[24]` + `dsa_scratch`) = **`207.9 MiB/rank`** (`8.56 GiB/rank` when `sharded_kv=0`!).
- Indirect `C>=2` ephemeral SpecTree KDA slot bloat (`src/engine_api.cu:954-956`: `max_concurrency + 18 = 34` slots vs `22` slots pre-Wave H): `12–16` slots × `71.426 MiB` = **`857–1,143 MiB/rank`**!
- **Combined recoverable/repurposable unified RAM:** **`~1.05–1.35 GiB/rank`** (`6.3–8.1 GiB` across the 6× Spark cluster) — even after reserving `138.8 MiB` for a unified replicated `<=2K` head sub-pool inside `sched_v7`.

---

### 1.2 Exact Mirror, Sync & Per-Step Byte-Copy Inventory

| # | Operation & Exact Citation | Trigger Frequency | Exact Bytes Moved / Step or Event | Why It Hurts |
|---|---|---|---|---|
| **M1** | `KimiEngine::sync_kda_slot_to_engine` → `c1_copy_kda_slab_kernel(dir=1)` (`src/engine_batch.cu:303-334, 2172-2194`) | C=1 prefix hit (`engine_api.cu:2807`), C>=2→C=1 switch (`engine_api.cu:3173`), **every `conc_pf_v7` 2048-tok chunk** (`engine_api.cu:3904`) | `71.43 MiB` R + `71.43 MiB` W = **`142.85 MiB`** D2D | Pure mirror copy (`~0.68 ms` @ 210 GB/s) |
| **M2** | `KimiEngine::sync_engine_to_kda_slot` → `c1_copy_kda_slab_kernel(dir=0)` (`src/engine_batch.cu:303-334, 2196-2218`) | Every 256-tok boundary in C=1 prefill (`engine_api.cu:2943,2980,3096`) & decode (`3587,3638`), every `flush_c1_mirror_to_sched` (`engine_batch.cu:2434`), **every `conc_pf_v7` chunk** (`engine_api.cu:3949`) | `71.43 MiB` R + `71.43 MiB` W = **`142.85 MiB`** D2D | Pure mirror writeback (`~0.68 ms`) + mandatory `cudaStreamSynchronize` (`engine_api.cu:2949,3102,3596,3951`) |
| **M3** | `sched_v7_prepare_writable_kda_root` → `sched_v7_launch_kda_slot_copy` (`sched_v7/batch_sched.cpp:736-785`, `sched_v7/batched_kda_swap.cu:251-267, 1182`) | Every C=1 boundary checkpoint (`engine_api.cu:2922,3083,3582`) and `flush_c1_mirror_to_sched` (`engine_batch.cu:2429`) when root is pinned in prefix cache | `71.43 MiB` R + `71.43 MiB` W = **`142.85 MiB`** D2D | **Dead-store double-copy!** Immediately followed by `M2` (`sync_engine_to_kda_slot(ns)`) overwriting 100% of `ns` → **`285.7 MiB`** wasted per boundary/flush! |
| **M4** | `sync_sched_pages_to_ctx_pools` / `sync_sched_pages_to_ctx_pools_sharded` (`src/engine_batch.cu:2221-2363`, `engine_api.cu:2816, 3182`) | C=1 prefix hit (`<=2K`) or C>=2→C=1 handoff (`<=2K`) | Sharded: **24× RDMA AllGather** (`<= 54 MiB` MLA KV) + scatter; Replicated: `33.79 KiB/tok` (`66 MiB` @ 2K, `1.03 GiB` @ 32K) | Multi-millisecond cross-node stall on every `C>=2 → C=1` transition |
| **M5** | `sync_ctx_pools_range_to_sched` → `c1_copy_ctx_range_to_sched_kernel` (`src/engine_batch.cu:338-374, 2366-2416`, `engine_api.cu:2939,2974,3537`) | Every C=1 `<=4K` prefill chunk & every C=1 `<=2K` decode step | `33.79 KiB/tok` cluster (`5.63 KiB/tok/rank` sharded): `22 MiB/rank` per 4K prefill + extra kernel launch every C=1 decode step | Duplicate write of every newly generated token |
| **M6** | `launch_c1_commit_staged_kv_to_sched` (`src/engine_batch.cu:378-414, 1764-1774`, `engine_api.cu:3555`) | Every C=1 `>2K` sharded decode step | `count × 24 × 704 × 2 B / 6 ≈ 5.63 KiB × n_acc` | Duplicates `sched_v7_launch_batched_all_mla_dsa_kv_write` |
| **B1** | **`C>=2` Batched SpecTree KDA Slab Writes** (`sched_v7/batch_sched.cpp:185-229`, `sched_v7/batched_kda_swap.cu:552-590, 637-647`) | **EVERY `C>=2` speculative decode step!** | **`B=8` (`C=2,k=4`): `552 MiB` state + `19.4 MiB` conv = `571 MiB/step`**<br>**`B=12` (`C=4,k=3` / `C=2,k=6`): `828 MiB` state + `29.1 MiB` conv = `857 MiB/step`**<br>**`B=16` (`C=4,k=4` / `C=8,k=2`): `1,104 MiB` state + `38.8 MiB` conv = `1,143 MiB/step`**<br>*(+ `69 MiB` DRAM `s_reload` per SpecTree branch point at `batched_kda_swap.cu:552-557`!)* | **`~3.4–8.1 ms/step` pure DRAM traffic overhead** on GB10 (~210 GB/s), AND burns 12–16 full `71.43 MiB` slab slots (`857–1,143 MiB` RAM/rank) on rejected tree nodes! |

### 1.3 Why Dual-State Causes `v1.0.1`-Style Boundary Bugs

The dual-state architecture creates an exponential state-machine surface between `c1_mirror_seq_id`, `ctx_pools[24]`, `kda_states[69]`, and `sched_v7`:
1. **`v1.0.1` (`7d231b3`, `src/engine_api.cu:2798-2803, 2865-2867, 4068-4070`):** A prompt starting prefill under `C>=2` (`m.prefill_pos > 0`, `m.prefix_hit_tokens == 0`) populated `sched_v7` sharded slabs directly without touching `ctx_pools`. When its concurrent peer finished and it dropped to `C=1`, `exec_batch_c1_fast_prefill` originally tested `m.prefix_hit_tokens == 0` instead of `init_prefill_pos == 0`, routing it onto `ctx_pools` with missing/stale prefix KV pages.
2. **256-Token Boundary Straddle Split-Commit (`src/engine_api.cu:3509, 3658-3681`):** Because `C=1` commits into `kda_states` while `sched_v7` needs a KDA snapshot at exact multiples of `256`, a speculative accept crossing `256` must split `exec_commit_local(..., keep_staged=true)` + `commit_sched_slice(snapshot_kda=true)` + `exec_commit_local(..., is_continuation=true)` + `commit_sched_slice(...)` while disabling `try_commit_overlap`.
3. **5-Condition Fragile `det_need_ctrl_sync` Gate (`src/engine_api.cu:3223-3297`):** Must prove no KDA CoW, no page alloc, no sequence switch (`switched_seq`), and no DSA scratch growth simultaneously across 6 ranks or poison `comm_v5` fail-closed.
4. **Concurrent `conc_pf_v7` Mirror Drain Dance (`src/engine_api.cu:3784-3974`):** Must drain `ev_commit_done`, call `flush_c1_mirror_to_sched`, clear `c1_mirror_seq_id`, invalidate `dspark_primed_seq_id`, round-trip `sync_kda_slot_to_engine` → `exec_prefill_sharded_v8` → `sync_engine_to_kda_slot`, and add 3 cross-rank `sync_ctrl_status` barriers around a single 2048-token chunk.

---

## 2. Target Unified State Architecture

**Core Principle:** `SchedEngine` (`sched_v7`) is the **single source of truth** for ALL KV pages, DSA keys, page bounds, KDA states, and conv histories for **every** concurrency `C=1..16` (including the legacy single-session C API via an implicit `legacy_seq_id = 0`). `KimiEngine` owns **zero** persistent KV or KDA state mirrors.

```mermaid
flowchart TD
    subgraph UnifiedState["Single Authoritative State Pool (SchedEngine / sched_v7)"]
        KV["Unified KV Slabs<br/>d_mla_kv_slab + d_dsa_kv_slab + d_kv_page_bounds<br/>[0..local_phys-1]: 6-way sharded (2M tok)<br/>[local_phys..+repl-1]: REPL_BIT head pages (16p = 138.8 MiB)"]
        KDA["Unified KDA+Conv Slabs<br/>d_kda_state_slab + d_kda_conv_slab<br/>d_seq_kda_roots[max_seqs] (4B/seq indirection)"]
        PT["Per-Seq Page Tables<br/>d_sched_pt_ptrs[sid] -> d_page_table[max_seq_pages]<br/>bit 30 = SCHED_PAGE_REPL_BIT"]
        PFX["256-Tok Radix Prefix Tree + L2 NVMe KIMIV807<br/>Refcounted KV pages + Immutable KDA ckpt slots"]
    end

    subgraph SharedExec["Single Shared Ephemeral Execution Scratch"]
        KLOG["kda_tree_logs [69, 16, 16, 388] (26.1 MiB)<br/>conv_tree_hist [69, 16, 9, 2048] (38.8 MiB)"]
        STG["stage_mla [24, 64, 576] + stage_dsa [24, 64, 128] (2.06 MiB)"]
    end

    C1["C=1 Fast Static CUDA Graph (97.56 ms)<br/>active_seqs==1, <=2K, all_pages_replicated<br/>Reads d_seq_kda_roots[sid] & d_sched_pt_ptrs[sid]<br/>0 RDMA, 0 mirror copy"]
    C1SH["C=1 Sharded >2K CUDA Graph<br/>Reads d_seq_kda_roots[sid] & sched_v7 slabs<br/>0 mirror copy"]
    CBAT["C>=2 Continuous Batching + BatchDSpark<br/>Unified Log-Structured Tree-KDA (0 forward S-writes)<br/>Side-stream commit + 0-byte pointer-swap"]
    PF7["prefill_v7 (Cold / Prefix-Hit / conc_pf_v7)<br/>Direct 69-ptr view into slot s + sharded_bulk_commit_cb<br/>0 KDA round-trip copies"]

    C1 --> KDA & KV & PT & KLOG & STG
    C1SH --> KDA & KV & PT & KLOG & STG
    CBAT --> KDA & KV & PT & KLOG & STG
    PF7 --> KDA & KV & PT
    PFX --- KV & KDA
```

### 2.1 Single Unified KV Pool (`sched_v7` Owned + `SCHED_PAGE_REPL_BIT`)

Why `C=1` (`<= 2K`, 25/30 prompts in `speedbench quick`) currently achieves `97.56 ms/step` while `>2K` sharded decode takes `117.7 ms/step` is **zero MLA KV RDMA**: for `kv_len <= 2048`, all 6 ranks hold the `<= 8` KV pages locally. Naively removing `ctx_pools[24]` and forcing `<= 2K` `C=1` through 6-way sharded KV AllGather would add 24 RDMA collectives/step (`+6–10 ms/step`) and regress `speedbench quick`.

**Solution — Replicated-Head Pages Inside the Unified `sched_v7` KV Slab:**
1. Define **`#define SCHED_PAGE_REPL_BIT 0x40000000u`** (bit 30 of global page ID `gp`; bit 31 remains `CTX_V6_STAGED_BIT` / `SCHED_INVALID_SLOT = 0xFFFFFFFFu`).
2. `SchedConfig` adds `uint32_t repl_kv_pages` (default `16u` = `4,096` tokens = `138.8 MiB/rank` when `world_size > 1`, `0u` when `world_size == 1`; env-tunable via `KIMI_FAST_REPL_KV_PAGES`). These `repl_kv_pages` are appended directly to the SAME contiguous `d_mla_kv_slab`, `d_dsa_kv_slab`, and `d_kv_page_bounds` allocations at physical local indices `[local_phys_pages .. local_phys_pages + repl_kv_pages - 1]`.
3. `KvPagePool` (`sched_v7/sched_internal.h:72`) adds a deterministic LIFO `std::vector<uint32_t> repl_free` alongside `owner_free[0..world-1]`, sharing the **exact same** `refcount[]`, `in_prefix_cache[]`, and epoch-safe `retired` deque (indexed by unified pool slot `idx = (gp & REPL_BIT) ? (total_sharded + (raw - local_phys_pages)) : gp`).
4. **Allocation Policy (`alloc_page_for_logical(lp)`):**
   - If `world_size > 1 && lp < 8u` (tokens `0..2047`) and `!repl_free.empty()`: pop `gp = SCHED_PAGE_REPL_BIT | local_p` from `repl_free`.
   - Otherwise (`lp >= 8` OR `repl_free` exhausted under high concurrency `C>=3`): pop from `owner_free[lp % world_size]` (`REPL_BIT = 0`).
   - Every rank executes the exact same deterministic allocation/reclaim sequence → 100% TP6 lockstep agreement.
5. **Single Address-Decoding Contract (`sched_page_decode_local`):**
   ```cpp
   __host__ __device__ __forceinline__
   bool sched_page_decode_local(uint32_t gp, uint32_t lp, uint32_t rank, uint32_t world,
                                bool local_write_or_repl_read, uint32_t* out_local_p) {
       if (gp == SCHED_INVALID_SLOT) return false;
       if (gp & SCHED_PAGE_REPL_BIT) {
           // All ranks write & locally read repl pages; in >2K sharded DSA/UU/NVMe spill,
           // ONLY canonical owner (lp % world) == rank scores/sends/spills it (0 duplicates!).
           if (!local_write_or_repl_read && (lp % world) != rank) return false;
           *out_local_p = gp & ~SCHED_PAGE_REPL_BIT;
           return true;
       }
       if ((gp % world) != rank) return false;
       *out_local_p = gp / world;
       return true;
   }
   ```
   - **Check `>2K` transition:** When a sequence with replicated pages `lp = 0..7` crosses `2048` tokens into `>2K` sharded DSA + UU, `local_write_or_repl_read = false` assigns canonical owner `lp % 6` to each replicated page. Each key `0..2047` is scored by **exactly one rank**, `ctx_v6_dsa_merge_ranks_topk` has zero duplicates, and `uu_build_and_sort_rows_kernel` (`src/engine_batch.cu:798-802`) + `comm_v5_compact_kv_*` (`src/engine_batch.cu:1651-1654`) decode `local_p` identically!
   - **Bonus win for `C=2` `<= 2K`:** With `repl_kv_pages = 16` (`4,096` tokens), BOTH streams in `C=2` short-context decode (`<= 2K` each) hold `all_pages_replicated == true` and execute `ctx_v6_tree_mla_attend_partial_batched` **100% locally with ZERO KV AllGather RDMA**!
6. **Unified KV Staging Slab:** Move `stage_mla` (`[24, 64, 576]`, `1.69 MiB`) and `stage_dsa` (`[24, 64, 128]`, `384 KiB`) into a single boot-time staging buffer shared by `C=1` (rows `0..15`) and `C>=2` (rows `0..63`), deleting `ctx_pools[24]`, `d_ctx_mla_ptrs`, `d_ctx_dsa_ptrs`, `d_ctx_stage_mla_ptrs`, `d_ctx_stage_dsa_ptrs`, and `c1_commit_staged_kv_to_sched_kernel`.

### 2.2 Single Unified KDA + Conv Slab Pool with Unified Log-Structured Tree-KDA + 0-Byte Pointer-Swap

This eliminates **both** the `C=1` KDA mirror (`71.43 MiB` + `142.85–285.7 MiB` sync copies) **and** the `C>=2` SpecTree KDA write cliff (`828–1,104 MiB/step` + `857–1,143 MiB` ephemeral slab bloat).

#### 2.2.1 Unified Log-Structured Tree-KDA for BOTH `C=1` and `C>=2`
Extend `kimi_kda_tree_log_decode_kernel` (`src/kernels_kda_mla.cu:710-1010`) into a **batched multi-sequence kernel** (`sched_v7_launch_batched_kda_tree_log`) that handles `S = 1..16` sequences (`B <= 16` total speculative rows, or `C=1` `S=1, M=4/6/8/12`):
- **Grid:** `(4_vslices, 16_heads, S_seqs)` — `64 × S` CTAs (identical 64 CTAs at `S=1` as `C=1` today!).
- **Root Indirection (0 copies):** Each CTA for sequence `si` reads `uint32_t root_slot = d_seq_kda_roots[d_batch_seq_ids[si]]` (1 L1 load!) and loads `S_root` **once** from `d_kda_state_slab[root_slot][layer][h]` into `sm_sroot[128][32]` (16 KiB SMEM, identical to `kernels_kda_mla.cu:751, 909`).
- **Forward Pass (0 S-matrix DRAM writes, 0 branch reloads!):** Steps in registers along every root-to-leaf path of sequence `si`'s tree (`d_tree_parent[r]` relative to `row_start[si]`), emitting `kda_y_f32` (+ fused `o_norm * sigmoid(g)` + MXFP8 quant!) and writing **only** the compact log entry `(k[128], v[128], dec[128], rate[1])` = `388` floats (`24.8 KiB/row/layer`) into shared `kda_tree_logs[layer][r]` + `conv_tree_hist[layer][r]` (`36 KiB/row/layer`).
  - Total forward DRAM writes for `B=12`: **`19.6 MiB` log + `29.1 MiB` conv** (vs **`828 MiB` S-matrix + `29.1 MiB` conv** today — **`-808 MiB/step`**!).
  - Total forward DRAM writes for `B=16`: **`26.1 MiB` log + `38.8 MiB` conv** (vs **`1,104 MiB` S-matrix + `38.8 MiB` conv** today — **`-1,078 MiB/step`**!).
  - **Ephemeral KDA slab slots allocated per SpecTree step: `0`** (vs `12–16` today!).
- **Unified Multi-Sequence Log-Commit Kernel (`kimi_kda_commit_log_batched_multi_kernel`):**
  - Replaces BOTH `kimi_kda_commit_log_multi_kernel` (`src/kernels_kda_mla.cu:1134`) and `sched_v7_launch_kda_slot_copy` (`sched_v7/batched_kda_swap.cu:251`)!
  - **Grid:** `(4_vslices, 16_heads, 69_layers * S_seqs)` — 1 single kernel launch commits ALL `S` sequences across ALL `69` KDA layers!
  - Per sequence `si`, reads `in_slot = d_commit_in_slots[si]` (`seq.kda_root_slot`), replays ONLY `accepted_path[si][0..acc_cnt[si]-1]` from `kda_tree_logs` in registers, and writes the final `S` + leaf `conv_tree_hist` directly to `out_slot = d_commit_out_slots[si]`:
    - **Steady-state decode (`refcount == 1 && !in_prefix_cache`):** `out_slot == in_slot` (in-place update, **0 slot allocs**).
    - **Prefix-hit divergence OR 256-token boundary checkpoint (`in_prefix_cache == 1` or `refcount > 1`):** `sched_v7` allocates 1 fresh slot `out_slot != in_slot`; the commit kernel reads immutable `in_slot` and writes updated state **directly into `out_slot`**, then executes the 4-byte `d_seq_kda_roots[sid] = out_slot` pointer-swap and retires `in_slot` at `step_epoch`! **Completely eliminates the `142.85 MiB` `sched_v7_launch_kda_slot_copy` CoW clone!**
    - **256-token boundary straddle (`k_to_blk < n_acc`):** Single pass with `split_step = k_to_blk` writes `s_cur` at step `k_to_blk` into `ckpt_slot` (registered as exact prefix checkpoint!) AND continues in registers through `n_acc` writing the final state into `final_slot` — **1 read of `S_root`, 0 extra host split-commit round-trips!**
  - **Side-Stream Overlap for `C>=2` (just like `C=1` `opt_commit_overlap`!):**
    - After forward sampling & `dspark_tree_verify_lossless`, `exec_batched_forward_v8` copies accepted DSpark taps (`batch_copy_dspark_taps_kernel`), records `ev_split`, and launches **both** `kimi_kda_commit_log_batched_multi_kernel` AND `sched_v7_launch_batched_all_mla_dsa_kv_write` on `stream_side` (recording `ev_commit_done`, setting `commit_pending_on_side = true`) — returning tokens to the Rust SSE server immediately so the entire commit executes **in parallel** with host SSE streaming + next step's `dspark_tree_build_batched_1pass` (`~4–6 ms`, which only reads DSpark's own KV cache, never target KDA/MLA slabs)! `wait_pending_side_commit(stream_main)` joins right before the next target forward pass.

#### 2.2.2 Non-Speculative `M=1` & Chunked Prefill (`want_nodes == 1` or `is_prefill == 1`)
- Non-speculative single-row decode (`C=1` `M=1` or `C>8` `B_seq=1`) runs in-place (`out_slot == in_slot`) directly on `d_kda_state_slab[slot]` via `d_seq_kda_roots[sid]` (or CoW-writes directly into `out_slot != in_slot` on prefix divergence — **0-byte pointer-swap**, 0 separate CoW copy!).
- Mixed batch prefill (`B <= 64`, `is_prefill == 1`) continues using `sched_v7_launch_batched_kda_step_quant_linear` (`sched_v7/batched_kda_swap.cu:834`) directly on `d_kda_state_slab` (already 1 slot per prefill sequence, with `skip_s_store` writing only on the last token of the chunk!).

### 2.3 Preserving 100% of `C=1`'s `97.56 ms` Static CUDA Graph Fast Path (Zero Regression!)

`KimiEngine::record_pass()` (`src/engine_decode.cu:85-231`) keeps all 10 static CUDA Graphs (`graph_m1/4/6/8/12` + `*_noarg` + `graph_prefill`), with **only two surgical pointer-indirection changes** (all base pointers remain static for the entire engine lifetime → **0 graph recaptures!**):

1. **KDA Indirection (`src/engine_decode.cu:173-190`, `src/kernels_kda_mla.cu:136, 721`):**
   - Pass static base pointers `(sched_kda_state_slab, sched_kda_conv_slab, sched_d_seq_kda_roots, num_kda_layers, kda_idx)` + a tiny device struct `d_c1_kda_out_slot` (only used by `graph_m1` CoW).
   - At CTA prologue:
     ```cpp
     const uint32_t in_slot  = d_seq_kda_roots[d_state->seq_id];
     const uint32_t out_slot = d_c1_out_slot ? *d_c1_out_slot : in_slot;
     const float* s_root = kda_state_slab + ((uint64_t(in_slot) * num_kda_layers + kda_idx) * 16ull + h) * 16384ull;
     const __nv_bfloat16* ch = kda_conv_slab + (uint64_t(in_slot) * num_kda_layers + kda_idx) * SCHED_KDA_CONV_ELEMS;
     ```
   - **Cost:** 1 L1-cached 4-byte load + 1 IMAD per CTA = **~2 ns/layer = `0.00014 ms` across 69 layers (`0.0001%` of `97.56 ms`)**, `0` extra registers (`0 B` spills).
2. **MLA/DSA Paged Indirection (`src/engine_decode.cu:210-221`, `src/kernels_kda_mla.cu:1452-1456, 1747-1749, 1895-1897`):**
   - Pass static `(sched_mla_kv_slab, sched_dsa_kv_slab, d_sched_pt_ptrs, num_mla_layers, mla_idx)` and unified staging slice `stage_mla + mla_idx * 64 * 576` / `stage_dsa + mla_idx * 64 * 128`.
   - Inside `kimi_mla_shared_kv_splitk_kernel` (`src/kernels_kda_mla.cu:1452`):
     - At CTA prologue: `const uint32_t* pt = d_sched_pt_ptrs[d_state->seq_id];` (1 L1 load; 8 page entries for `<=2K` = 32 B, permanently hot in L1).
     - Inside key loop (`k_pos` sequential): cache `cur_lp = k_pos >> 8` and `page_base` in registers; refresh `pt[cur_lp]` only once every **256 tokens** (`local_p = pt[cur_lp] & ~SCHED_PAGE_REPL_BIT`, `page_base = mla_slab + (uint64_t(local_p) * num_mla_layers + mla_idx) * 256ull * 576ull`). All 256 tokens within a page remain 100% contiguous BF16 (`[256, 576]`), preserving exact coalesced memory traffic and `0 B` spills!
   - Inside `kimi_mla_kv_norm_append_kernel` / `kimi_dsa_k_norm_append_kernel` (for `graph_m1` in-place `tree_kv == nullptr`): resolve `local_p = pt[pos >> 8] & ~SCHED_PAGE_REPL_BIT` and write directly to `mla_slab` / `dsa_slab`!
   - **Dispatch invariant:** When `active_seqs == 1 && kv_len + M <= 2048 && seq.all_pages_replicated`, `exec_batch_c1_fast_decode` launches `graph_m1/4/6/8/12` directly on `seq_id`'s unified `sched_v7` page table and KDA slot with **0 RDMA, 0 mirror copies, 0 `sync_ctx_pools_range_to_sched`**. When `kv_len + M > 2048` OR `!seq.all_pages_replicated`, it launches `run_dynamic_ctx_v6_sharded_pass_ex` (already graph-captured in `v1.1.0`) for multi-rank RDMA (`world_size > 1`), OR preserves a **local single-rank paged `ctx_v6` path** when `world_size == 1` / RDMA is disabled (so single-rank `>2K` decode never hits `KIMI_FAST_ERR_INVALID_ARG`) — both reading directly from the exact same unified `sched_v7` slabs with **0 mirror copies**!

### 2.4 Direct `prefill_v7` Integration (Cold, Prefix-Cache Restore, & Concurrent `C=2` `conc_pf_v7`)

1. **Direct KDA Slot View (0 Copies):**
   - Because `sched_v7`'s `d_kda_state_slab` is laid out `[slot, 69, 16, 128, 128]` and `d_kda_conv_slab` is `[slot, 69, 9, 2048]`, a helper `fill_slot_kda_ptrs(sched, slot, float* out_s[69], __nv_bfloat16* out_c[69])` populates 69 pointers directly into slot `slot` in `<100 ns` on host and passes them as `PrefillV7RunArgs::kda_states` & `PrefillV7RunArgs::conv_hist` (`src/kimi_prefill_v7_bridge.h:291-292`).
   - **Cold prefill (`start_pos == 0`):** Slot `s` is already zeroed by `sched_v7_seq_create` → `prefill_v7` updates slot `s` directly (`0` copies).
   - **Prefix-cache restore (`start_pos > 0`):** Add optional `const float* const* kda_states_in` / `const __nv_bfloat16* const* conv_hist_in` (nullable → defaults to in-place `kda_states`/`conv_hist`) to `PrefillV7RunArgs` and `launch_kda_wy_prefill_v7` (`src/kimi_prefill_v7_bridge.cu:3194`). On prefix-hit CoW (`out_slot != in_slot`), `prefill_v7` reads initial state from immutable `in_slot` and writes final state directly into `out_slot` — **eliminating even the `142.85 MiB` CoW clone on prefix-cached prefill!**
   - **Time-sliced concurrent `C=2` `conc_pf_v7` (`src/engine_api.cu:3746-4044`):** Deletes `flush_c1_mirror_to_sched` (`3790`), `sync_kda_slot_to_engine` (`3904`), `sync_engine_to_kda_slot` (`3949`), and the separate writeback stream-sync + TCP barrier (`3950-3956`). `prefill_v7` reads & writes `sid_pf`'s unified `sched_v7` slot directly!
2. **Direct Unified KV Commit (0 `ctx_pools` Mirror):**
   - Route ALL `prefill_v7` calls (cold `<=4K`, `>4K`, prefix-hit, replicated `world=1`, sharded `world=6`, and `conc_pf_v7`) through `sharded_bulk_kv` (`src/engine_prefill.cu:1052-1099`, `src/kimi_prefill_v7_bridge.cu:3652-3701`).
   - When `start_pos == 0` (no prefix to gather), `sharded_bulk_kv` skips `comm_sharded_prefix_kv_bulk` (`kimi_prefill_v7_bridge.cu:3653`), runs `launch_mla_kv_norm_append` into `ws.sh_tmp_mla` (`sh_tmp_dsa`), calls `sharded_bulk_commit_cb` (which writes directly into `sched_v7` physical pages respecting `SCHED_PAGE_REPL_BIT` — ALL ranks write `lp < 8` replicated pages, owner rank writes `lp >= 8` sharded pages!), and runs `launch_flash_mla_unabsorbed_v7` straight on `ws.sh_tmp_mla`!
   - Result: **deletes** `exec_prefill_v7_all` vs `exec_prefill_sharded_v8` KV divergence, deletes `sync_ctx_pools_range_to_sched`, and makes `C=2 → C=1` mid-prefill handoffs structurally impossible to desync!

---

## 3. Phased Migration Plan (Separate Implementation Wave)

Each phase is a self-contained PR/commit that builds with `0` warnings, `0 B` register spills across all `sm_121a` kernels (`--ptxas-options=-v`), and passes its explicit test gate before advancing.

### Phase 1: Unified KDA Indirection in `C=1` + Eliminate `C=1` KDA Mirror & Dead-Store CoW
- **Scope:**
  - `src/kernels_kda_mla.cu`: Add `d_seq_kda_roots` / `kda_state_slab` / `kda_conv_slab` / `kda_idx` indirection to `kimi_kda_fused_decode_kernel`, `kimi_kda_tree_log_decode_kernel`, and `kimi_kda_commit_log_multi_kernel` (supporting `in_slot != out_slot` CoW-write + 256-boundary split-step).
  - `src/engine_decode.cu`: Wire `record_pass()` & `run_dynamic_ctx_v6_pass()` to read `sched->d_kda_state_slab` / `d_kda_conv_slab` via `sched->arena.d_seq_kda_roots`.
  - `src/engine_prefill.cu` & `src/kimi_prefill_v7_bridge.{h,cu}`: Pass 69-ptr views into `sched_v7` slot `s` directly to `PrefillV7RunArgs` (+ optional `kda_states_in`/`conv_hist_in` for 0-copy CoW).
  - `src/engine_api.cu` & `src/engine_batch.cu`: Bind legacy single-session C API (`kimi_fast_prefill_chunk`/`step_verify`/`commit`) to implicit `legacy_seq_id = 0` in `sched_v7`. Delete `kda_states[69]`, `conv_hist[69]`, `d_eng_kda_ptrs`, `d_eng_conv_ptrs`, `sync_kda_slot_to_engine`, `sync_engine_to_kda_slot`, `flush_c1_mirror_to_sched` (KDA part), and `c1_copy_kda_slab_kernel`. **Retain `c1_mirror_seq_id` (or an explicit `c1_active_seq_id` switch tracker)** through Phase 4 so `C=1` sequence switches continue triggering KV mirror reload (until Phase 4), DSpark reset, and session-history rebind!
- **Verification Gate:**
  - `make -j$(nproc)` (`0` warnings, `0 B` spills)
  - `make -C sched_v7 test && make -C nvme_cache_v8 test && ./build/test_v8_batch`
  - Live 6× Spark: `C=1` `speedbench quick` (verify `97.56 ms/step` parity, `30/30` guard, `0` diffs vs golden), `conc_pf_v7` `C=2` (`title + 16K build`, verify `0/932` char diffs + lower chunk time), NVMe `KIMIV807` cache warm-read test (`0` invalidations).

### Phase 2: Unified Log-Structured Tree-KDA for `C>=2` Batch Speculation (`-828 to -1,104 MiB/step`)
- **Scope:**
  - `sched_v7/batched_kda_swap.cu` & `sched_v7/sched_v7.h`: Implement `sched_v7_launch_batched_kda_tree_log` (reading `kda_slab[d_seq_kda_roots[sid]]` once via `sm_sroot`, writing compact `kda_tree_logs` + `conv_tree_hist`) and `sched_v7_launch_batched_kda_commit_log` (single multi-layer launch replaying accepted paths for all `S` sequences, supporting `in_slot == out_slot` in-place AND `in_slot != out_slot` CoW + 4-byte `d_seq_kda_roots` swap!).
  - `sched_v7/batch_sched.cpp`: In `build_batch_impl` (`lines 174-203`), allocate **`0` ephemeral KDA slab slots** for speculative decode trees (`want_nodes > 1`), recording only `kda_root_slot_in`. In `sched_v7_commit_batch`, support `LogCommit` mode (allocating at most `1` CoW slot per sequence ONLY when `in_prefix_cache || refcount > 1`, instead of `want_nodes` slots per step!).
  - `src/engine_batch.cu`: Route `exec_batched_forward_v8` speculative decode (`has_tree_spec`) to `sched_v7_launch_batched_kda_tree_log` + side-stream overlapped `sched_v7_launch_batched_kda_commit_log` (behind `dspark_tree_build_batched_1pass`!).
  - `src/engine_api.cu:953-956`: Reduce default `kda_slab_slots` from `max(C+18, 34)` back to `max(C+6, 22)` (freeing **`857 MiB/rank`**, or keep `34` to grant +12 prefix-cache KDA checkpoints — gated by `fp_d` masking for `KIMIV807`!).
- **Verification Gate:**
  - `make -C sched_v7 test` (add unit tests: multi-seq branching tree bit-exact parity vs scalar reference, CoW prefix-pinned commit, lockstep reclaim determinism across 6 simulated ranks).
  - Live 6× Spark: `C=2/C=4/C=8` `BatchDSpark` `0`-diff golden regression vs `C=1` (`T=0` & `T>0`), `speedbench load` (`C=1/2/4/8`, `46/46` OK, measure `ms/step` drop!).

### Phase 3: `SCHED_PAGE_REPL_BIT` Replicated-Head Sub-Pool inside `sched_v7`
- **Scope:**
  - `sched_v7/sched_v7.h`, `sched_v7/sched_internal.h`, `sched_v7/seq_pool.cpp`, `sched_v7/prefix_cache.cpp`, `sched_v7/batched_kda_swap.cu`: Add `SCHED_PAGE_REPL_BIT = 0x40000000u`, `repl_kv_pages` (`16` default in sharded mode), `repl_free` in `KvPagePool`, `sched_page_decode_local()`, and `SequenceState::all_pages_replicated`.
  - `src/engine_batch.cu`: Update `build_batch_seq_page_tables_kernel`, `uu_build_and_sort_rows_kernel`, `comm_v5_compact_kv_ag_aux_kernel`, `comm_v5_compact_kv_bulk_send_kernel`, `batched_dsa_kv_write_kernel`, **AND the still-live `C=1` mirror writer (`c1_copy_ctx_range_to_sched_kernel`) & `sync_sched_pages_to_ctx_pools{_sharded}`** to decode `SCHED_PAGE_REPL_BIT` via `sched_page_decode_local()` before enabling tagged allocation!
  - `src/engine_api.cu`: Update BOTH `spill_prefill_blocks_to_nvme` (using `sched_page_decode_local(..., false, &lp)` so `KIMIV807` `.kblk` payloads stay byte-identical) **AND NVMe restore** (`restore_prefill_blocks_from_nvme` either restores into sharded non-`REPL_BIT` pages or broadcasts restored `lp < 8` pages to every replica so all ranks stay coherent!).
- **Verification Gate:**
  - `make -C sched_v7 test` (add unit tests: `REPL_BIT` alloc/refcount/retire/reclaim, `lp < 8` repl + `lp >= 8` sharded hybrid page table, 6-rank lockstep canonical owner `(lp % 6)` uniqueness, prefix-tree eviction of repl pages).
  - `make -C nvme_cache_v8 test` + live 6× Spark NVMe spill/restore round-trip.

### Phase 4: Switch `C=1` Static CUDA Graph & `prefill_v7` Directly onto Unified `sched_v7` KV Slab
- **Scope:**
  - `src/kernels_kda_mla.cu`: Upgrade `kimi_mla_shared_kv_splitk_kernel`, `kimi_mla_kv_norm_append_kernel`, and `kimi_dsa_k_norm_append_kernel` to page-table-indexed `sched_v7` slabs via `d_sched_pt_ptrs[d_state->seq_id]` (256-token page-base caching in registers).
  - `src/engine_decode.cu`: Wire `record_pass()` to unified `sched_v7` KV slabs + shared `stage_mla`/`stage_dsa`.
  - `src/engine_prefill.cu`: Route all `prefill_v7` paths (including `start_pos == 0 && n_prompt <= 4096`) through unified `sharded_bulk_kv` writing directly to `sched_v7` slabs.
  - `src/engine_api.cu`: Remove `use_ctx_pf_whole` / `can_ctx_pf` split in `exec_batch_c1_fast_prefill` (`lines 2801-2868`).
- **Verification Gate:**
  - `build/test_parity`, `build/test_v5_prefill`, `build/test_v8_batch`.
  - Live 6× Spark: `speedbench quick` (`97.56 ms/step` zero-regression check, `30/30` guard), `speedbench longctx` (`4K..128K` cold & cached TTFT, `0` diffs), `C=2 → C=1` mid-prefill & mid-decode handoff stress test (`v1.0.1` regression suite).

### Phase 5: Enable Zero-RDMA Replicated-Head Fast Path for `C=2` (`<= 2K`) in `exec_batched_forward_v8`
- **Scope:**
  - `src/engine_batch.cu`: In `exec_batched_forward_v8`, when `!any_seq_needs_dsa` and all active sequences have `all_pages_replicated == true` (e.g., `C=2` `<= 2K` with `repl_kv_pages = 16`), route MLA through local `ctx_v6_tree_mla_attend_partial_batched` (`d_out_latent = ba.mla_out`, `world = 1` local view) skipping 24 layers of `UU + SLOT_AUX` RDMA AllGather! **Mandatory CUDA Graph key invariant:** include `all_pages_replicated` (the MLA execution mode bit) in `BatchGraphKey` so a local-attention captured graph can NEVER be replayed for an identically shaped sharded batch!
- **Verification Gate:**
  - Live 6× Spark: `C=2` `BatchDSpark` `0`-diff golden parity vs `C=1`, `C=2` `speedbench load` speedup measurement, mixed `C=2` (`1K` repl + `4K` sharded) fallback safety check.

### Phase 6: Dead-Code & Dual-State Deletion (`ctx_pools[24]`, Sync Kernels, `c1_*` Wrappers)
- **Scope:**
  - Delete `KimiEngine::ctx_pools[24]`, `dsa_scratch`, `dsa_bounds_dirty`, `d_ctx_mla_ptrs`, `d_ctx_dsa_ptrs`, `d_ctx_stage_mla_ptrs`, `d_ctx_stage_dsa_ptrs`, `run_dynamic_ctx_v6_pass` (replicated `world=1` uses `sched_v7` paged path directly!), `sync_sched_pages_to_ctx_pools{_sharded}`, `sync_ctx_pools_range_to_sched`, `launch_c1_commit_staged_kv_to_sched`, `c1_copy_sched_pages_to_ctx_kernel`, `c1_copy_ctx_range_to_sched_kernel`, `c1_commit_staged_kv_to_sched_kernel`, `sched_v7_fast_c1_commit`, `sched_v7_c1_prepare_step`, `sched_v7_c1_finalize_step` (replaced by unified `sched_v7_prepare_step` / `sched_v7_commit_step`).
  - Update OOM guard in `src/engine_api.cu:1010-1037` (`est_legacy = 0`, account for `repl_kv_pages`).
  - Bump `KIMI_V8_DIGEST_MAGIC` wire handshake while keeping `KIMI_V8_NVME_FP_MAGIC` at `KIMIV807`!
- **Verification Gate:**
  - Full test matrix: `make -j$(nproc)` (`0` warnings, `0 B` spills), all sub-module `make test` (`sched_v7`, `ctx_v6`, `nvme_cache_v8`, `prefill_v7`, `dspark_tree`, `comm_v5`), `cargo test --locked` in `front/`, full 6× Spark `speedbench quick` + `speedbench load` + `speedbench longctx` + `256K` NIAH.

---

## 4. Risk Register & Mandatory Invariants

| Risk / Invariant | Failure Mode if Violated | Enforced Guard / Mitigation |
|---|---|---|
| **1. TP6 Lockstep Reclaim (`sched_v7_set_lockstep_reclaim`)** | Ranks diverge on `repl_free` / `owner_free` / `kda_pool.free_list` LIFO order → different `REPL_BIT` assignment or mismatched `BatchGraphKey` → RDMA hang. | `repl_free` shares `KvPagePool::retired` and is reclaimed ONLY at explicit synchronized `sched_v7_reclaim_retired_slots()`. `BatchPlanDigest` (`engine_batch.cu:3520-3565`) hashes `gp` (including bit 30 `REPL_BIT`) and `kda_root_slot`. |
| **2. Prefix-Tree Eviction Safety** | Evicting or thinning an interior KDA slot or `repl` KV page while an overlapped `stream_side` commit or in-flight CUDA Graph still reads it. | `last_gpu_use_epoch[slot]` & `PrefixNode::last_use_epoch` (`sched_internal.h:49, 223`) are updated on every use; `prefix_cache_reclaim_interior_kda` (`prefix_cache.cpp:234-238`) requires `refcount == 1 && eff_use_ep <= safe_ep`. Overlapped `stream_side` commit MUST be drained (`wait_pending_side_commit`) before any `seq_release`, `evict_lru`, or `reclaim_retired_slots`. |
| **3. Persistent L2 NVMe `KIMIV807` Cache Compatibility** | Changing `StartupDigest` or `kda_slab_slots` invalidates existing 200 GiB/Spark NVMe caches, or `REPL_BIT` corrupts `.kblk` block format. | Keep `KIMI_V8_NVME_FP_MAGIC = KIMIV807` (`src/engine_state.h:122`); mask any new 0-ULP unified-state flags and normalize `fp_d.kda_slab_slots` in `src/engine_api.cu:1374-1384`. `spill_prefill_blocks_to_nvme` uses `sched_page_decode_local(..., false, &lp)` so `.kblk` on-disk layout (`local_mla + local_dsa + local_bounds` + `kda_slot`) is byte-for-byte unchanged. |
| **4. CUDA Graph Pointer Indirection & `0 B` Spill Contract (`sm_121a`)** | Adding pointer indirection inside `record_pass()` or `kimi_mla_shared_kv_splitk_kernel` spills registers to local memory or causes stale captured pointers. | All slab base pointers (`d_kda_state_slab`, `d_kda_conv_slab`, `d_mla_kv_slab`, `d_dsa_kv_slab`, `d_seq_kda_roots`, `d_sched_pt_ptrs`, `stage_mla`, `stage_dsa`) are allocated ONCE at `kimi_fast_init` and NEVER reallocated. Every modified kernel is verified `0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads` via `--ptxas-options=-v`. |
| **5. `C=1` `256`-Token Boundary Straddle Exactness** | SpecTree accepts `n_acc` tokens straddling a `256`-token boundary; prefix cache needs exact KDA state at `pos % 256 == 0` without losing remaining accepted tokens. | `kimi_kda_commit_log_batched_multi_kernel` supports optional `split_step` (`1..cnt-1`): emits exact intermediate `s_cur` + `conv_tree_hist[path[split_step-1]]` to `ckpt_slot` and final state to `final_slot` in a single pass over `S_root`. |
| **6. Legacy Single-Session C API Compatibility** | `test_parity`, `test_v5_prefill`, `bench_layer1` call `kimi_fast_prefill_chunk` / `kimi_fast_step_verify` / `kimi_fast_commit` without `kimi_fast_seq_acquire`. | `KimiEngine` lazily acquires/resets an internal `legacy_seq_id` in `sched_v7` on `start_pos == 0`, preserving 100% C ABI semantics. |
| **7. `>2K` Sharded DSA Duplicate-Key Prevention for `REPL_BIT` Pages** | If all 6 ranks score `lp = 0..7` replicated pages during `>2K` sharded DSA, `ctx_v6_dsa_merge_ranks_topk` receives 6× duplicates of keys `0..2047`. | `sched_page_decode_local(..., local_write_or_repl_read=false, &lp)` enforces canonical owner `(lp % world) == rank` during all sharded DSA / UU / bulk-prefill stages. |

---

## 5. Expected LOC Reduction & `C=2 / C=4 / C=8` Speedup Projections

### 5.1 Expected LOC Reduction

| File | Current LOC | Removed (Mirror/Sync/Dual-Path) | Added (Unified Indirection / Batched Log-KDA / `REPL_BIT`) | Net LOC Delta |
|---|---:|---:|---:|---:|
| `src/engine_api.cu` | 4,820 | -680 (mirror sync calls, `use_ctx_pf_whole` split, `conc_pf_v7` KDA round-trips, straddle split-commit) | +120 (`legacy_seq_id` wrapper, unified dispatch) | **-560** |
| `src/engine_batch.cu` | 5,245 | -540 (`c1_copy_*` kernels, `sync_*` methods, `flush_c1_mirror_to_sched`, `patch_c1_sharded_descs`) | +160 (batched log-KDA commit overlap, repl-head local MLA fast path, `sched_page_decode_local`) | **-380** |
| `src/engine_prefill.cu` | 2,034 | -310 (`exec_prefill_v7_all` duplicate path, legacy `ctx_pools` ingest) | +60 (unified `sharded_bulk_kv` for `start_pos==0` / `world==1`) | **-250** |
| `src/engine_decode.cu` | 1,316 | -350 (`run_dynamic_ctx_v6_pass` redundant replicated loop) | +50 (device indirection args in `record_pass`) | **-300** |
| `src/engine_state.h` | 1,097 | -70 (`kda_states`, `conv_hist`, `ctx_pools`, `d_eng_*`/`d_ctx_*`, `c1_mirror_seq_id`, sync decls) | +20 (unified staging ptrs & `legacy_seq_id`) | **-50** |
| `src/kernels_kda_mla.cu` | 3,038 | -60 | +140 (page-table MLA split-K + slot-indirected KDA) | **+80** |
| `sched_v7/*.{h,cpp,cu}` | 4,090 | -260 (`sched_v7_fast_c1_commit`, `c1_prepare/finalize`, `kda_slot_copy` calls) | +310 (`REPL_BIT` pool, batched log-KDA forward + multi-seq commit) | **+50** |
| **Total** | **21,640** | **-2,270** | **+860** | **`-1,410` net LOC (`~1,250–1,550` range)** |

### 5.2 Expected `C=1 / C=2 / C=4 / C=8` Speedup (`ms/step` Saved on 6× GB10 @ ~210 GB/s DRAM BW)

*(Baseline: `v1.1.0` measured steady-state `BatchDSpark` & `speedbench load` on 6× DGX Spark; GB10 sustained DRAM BW `≈ 210 GB/s`.)*

| Workload / Regime | Current KDA Forward+Commit Traffic | Target Unified KDA Forward+Commit Traffic | KDA Savings (`ms/step`) | Additional Savings (`ms/step`) | Total Expected `ms/step` Saved |
|---|---:|---:|---:|---:|---|
| **`C=1` `<=2K` (`speedbench quick`, `97.56 ms/step`)** | `69 R + 16.3 W` (fwd) + `138` (side-overlapped commit) | Identical + `0.00014 ms` indirection | **`0.0 ms`** (zero regression) | **`-1.36 ms`** per 256-tok boundary (deletes `285.7 MiB` dead-store CoW+sync!) | **`0.0 ms` steady / `-1.4 ms` on boundaries** |
| **`C=1` `>2K` (`longctx`, `117.7 ms/step`)** | Same + `sync_engine_to_kda_slot` on boundaries | Same, zero mirror copies | **`0.0 ms`** steady | Deletes `142.85–285.7 MiB` on boundaries & prefix-hit handoffs | **`0.0 ms` steady / `-1.4 ms` on boundaries** |
| **`C=2`, `k=4` (`B=8`)** | `138–276 R + 571 W` = `709–847 MiB` (critical path) | `138 R + 32.5 W` = `170.5 MiB` (fwd) + `276 MiB` commit (overlapped behind `~4–5 ms` DSpark!) | **`-1.2 to -1.9 ms`** (sync)<br>**`-2.6 to -3.3 ms`** (overlapped) | **`<=2K` repl-head zero-RDMA MLA:** **`-8 to -12 ms/step`** (eliminates 24× UU+AUX collectives!) | **`-2.6 to -3.3 ms/step`** (`>2K`, `+2.5–3%`)<br>**`-10.6 to -15.3 ms/step`** (`<=2K`, **`+9–14%`**!) |
| **`C=4`, `k=3` (`B=12`, Wave H default)** | `276–552 R + 857 W` = `1,133–1,409 MiB` | `276 R + 48.7 W` = `324.7 MiB` (fwd) + `552 MiB` commit (`2.63 ms`, overlapped behind `~5 ms` DSpark!) | **`-1.2 to -2.5 ms`** (sync)<br>**`-3.9 to -5.2 ms`** (overlapped) | Eliminates `12` ephemeral KDA slot allocs + prefix-cache KDA reclaim thrash | **`-3.9 to -5.2 ms/step`** (**`+3.2–4.5%`** agg tok/s) |
| **`C=4`, `k=4` (`B=16`)** | `276–552 R + 1,143 W` = `1,419–1,695 MiB` | `276 R + 65.0 W` = `341.0 MiB` (fwd) + `552 MiB` commit (`2.63 ms`, overlapped!) | **`-2.5 to -3.8 ms`** (sync)<br>**`-5.2 to -6.5 ms`** (overlapped) | Unlocks `C4_K=4` without KDA slot starvation! | **`-5.2 to -6.5 ms/step`** (**`+4.0–5.5%`** agg tok/s) |
| **`C=8`, `k=2` (`B=16`)** | `552 R + 1,143 W` = `1,695 MiB` | `552 R + 65.0 W` = `617.0 MiB` (fwd) + `1,104 MiB` commit (`5.26 ms`, `~80–90%` hidden behind `~5–6 ms` DSpark + SSE!) | **`0.0 ms`** (sync)<br>**`-3.5 to -5.0 ms`** (overlapped) | Eliminates `16` ephemeral KDA slot allocs (previously forced `kda_slab_slots=34` & prefix-KDA eviction!) | **`-3.5 to -5.0 ms/step`** (**`+2.8–4.0%`** agg tok/s) |
| **Concurrent `C=2` `conc_pf_v7` (`2048`-tok chunk)** | `285.7–428.6 MiB` KDA round-trips + extra stream sync + TCP barrier | **`0 B`** KDA copy (direct slot view) | **`-1.4 to -2.1 ms/chunk`** | `-0.3 to -0.5 ms/chunk` (removes redundant sync + TCP barrier) | **`-1.7 to -2.6 ms` per 2048-tok chunk** (`~15–20 ms` per 16K prompt) |
