# W6A8 (MXFP6 E2M3 weights x MXFP8 E4M3 activations) — prototype

Status: **prototype, not wired into the engine** (`--turbo` remains W4A8). Kernels, host references and tests live in
`include/kimi_turbo_w6a8.cuh`, `src/kernels_turbo_w6a8.cu`, `bench/probe_turbo_w6a8_layout.cu` and
`bench/test_turbo_w6a8.cu`. Raw evidence: `results/turbo_w6a8/` (GB10 `Spark_03`, CUDA 13.0.88, 2026-12-08).

Hardware path: `mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m3.f32.ue8m0`.

## Silicon facts (probe, `results/turbo_w6a8/w6a8_probe.txt`)

* E2M3 B operand: **one 6-bit code per byte, bits [5:0]** (b0 byte i = K `4t+i`, b1 byte i = K `16+4t+i`, column `g`).
  Contiguous 6-bit packing and bits [7:2] are wrong (`64/256` and `0/256` impulses land). Bits [7:6] are ignored.
  All 64 codes x 32 lanes x 8 elements reproduce the host value with `max_abs_err = 0`.
* FP32 accumulation is **not** "exact dot + one RNE": with `E = max(ea+eb+sfa+sfb-254` over non-zero products,
  `floor(log2|C|))`, every product and C are truncated toward zero to `2^(E-25)`, summed exactly, and the sum is rounded
  toward zero. `turbo_mma_acc_ref` encodes this; 0 mismatches on 655,360 silicon outputs (naive exact+RNE: up to 35%).

## Storage

4+2 bit planes, 384 B per 8x64 tile (256 B low nibbles in the W4 tile layout + 128 B high 2-bit plane) plus the
unchanged UE8M0 `[N][K/32]` scales = **6.25 bits/weight**. Per lane and tile: one 8 B + one 4 B coalesced load and one
LOP3 per B register. The quantizer uses the smallest no-clip UE8M0 exponent (`max|x| / 2^d <= 7.5`) and RNE; the top
three binades of every MXFP8 block stay exact, and every E2M3 value is an E4M3 value (exact W6 -> MXFP8 expansion).

## Correctness (`results/turbo_w6a8/w6a8_rank2_final.txt`, 185/185 PASS)

* GPU quantizer and expansion byte-exact vs host for 7 real `rank2.kimi` tensors.
* Every GEMV config, M = 1/6/16/32/48/64: **0-ULP** vs the host FP32 emulation (`turbo_mma_acc_ref`, config's
  split-K order); WK=4 configs 0-ULP vs the MXFP8 GEMV on the expanded weights; wide M = 32/48/64 launches 0-ULP vs
  16-row launches.
* ptxas: 22 kernel entries, **0 warnings, 0 B spills** (`w6a8_ptxas.txt`).

## Accuracy vs the MXFP8 source weights (real `rank2.kimi`)

| tensor | W6 weight rel_L2 / cos | W4 weight rel_L2 / cos | W6 exact weights | output rel_L2 W6 / W4 (M=16) |
|---|---:|---:|---:|---:|
| `L00.qkvg.w` 8192x7168 | 0.01207 / 0.999927 | 0.1225 / 0.99249 | 77.6% | 0.0121 / 0.1220 |
| `L00.o_proj.w` 7168x2048 | 0.01279 / 0.999918 | 0.1252 / 0.99215 | 75.4% | 0.0134 / 0.1263 |
| `L01.down_proj.w` 608x7168 | 0.01204 / 0.999928 | 0.1217 / 0.99258 | 77.5% | 0.0121 / 0.1219 |
| `L01.up_proj.w` 1184x3584 | 0.01132 / 0.999936 | 0.1231 / 0.99240 | 78.9% | 0.0115 / 0.1242 |
| `vocab.lm_head.w` 27312x7168 | 0.01234 / 0.999924 | 0.1229 / 0.99244 | 77.5% | 0.0125 / 0.1229 |
| `L03.q_b.w` 3072x1536 | 0.01198 / 0.999928 | 0.1229 / 0.99243 | 77.3% | 0.0118 / 0.1220 |
| `L03.kv_b.w` 4096x512 | 0.01133 / 0.999936 | 0.1224 / 0.99250 | 78.3% | 0.0113 / 0.1221 |

W6 is ~10x lower rel_L2 than W4 (~100x lower MSE) but not lossless: ~22% of weights (those below the top three
binades of their block) lose mantissa bits. Max abs weight error: W6 `0.0625`, W4 `1.0` (whole pack).

## Cold-L2 GEMV, default configs (us; speedup vs MXFP8)

| tensor | M=1 MXFP8 / W4 / W6 | M=6 | M=16 | M=32 W6 vs MXFP8 | M=64 W6 vs MXFP8 |
|---|---|---|---|---:|---:|
| `qkvg` | 276.3 / 144.2 / 201.6 (1.37x) | 284.5 / 147.4 / 205.7 (1.38x) | 288.6 / 149.3 / 204.4 (1.41x) | 1.22x | 1.18x |
| `o_proj` | 73.6 / 40.8 / 55.1 (1.34x) | 74.6 / 41.8 / 55.1 (1.35x) | 74.7 / 40.8 / 55.1 (1.35x) | 1.39x | **0.91x** |
| `down_proj` | 28.5 / 18.2 / 22.3 (1.28x) | 32.6 / 20.3 / 24.4 (1.34x) | 36.7 / 22.3 / 26.4 (1.39x) | 1.31x | 1.22x |
| `up_proj` | 25.5 / 18.2 / 21.3 (1.20x) | 28.5 / 19.2 / 22.3 (1.28x) | 28.5 / 20.3 / 22.3 (1.28x) | 1.00x | 1.65x |
| `lm_head` | 888.6 / 453.5 / 649.9 (1.37x) | 888.7 / 455.5 / 650.1 (1.37x) | 892.8 / 469.9 / 652.2 (1.37x) | 1.28x | 1.26x |
| `q_b` | 29.5 / 16.3 / 22.3 (1.32x) | 29.5 / 17.2 / 22.3 (1.32x) | 30.5 / 17.3 / 22.3 (1.37x) | 1.30x | 1.16x |
| `kv_b` | 14.2 / 10.0 / 12.1 (1.17x) | 16.2 / 10.2 / 12.1 (1.34x) | 16.2 / 12.1 / 12.2 (1.33x) | 1.15x | 1.20x |

Large shapes run W6 at 223-235 GB/s effective (MXFP8: 203-227 GB/s), i.e. the byte saving (8.25 -> 6.25 bpw, 1.32x)
fully turns into time. Known gaps: `o_proj` M=64 (0.91x) and `up_proj` M=32 (1.00x) default configs.

## RAM and conversion (whole `rank2.kimi`, 785 MXFP8 L1 tensors)

| set | MXFP8 | W6 | saved | W4 saved | GPU convert (W6 / W4 kernels) |
|---|---:|---:|---:|---:|---:|
| `--turbo` set (469 tensors, 7.31 Gweights) | 7.020 GiB | 5.318 GiB | **1.702 GiB** | 3.404 GiB | 98.2 / 89.0 ms |
| all MXFP8 incl. lm_head (785, 8.29 Gweights) | 7.959 GiB | 6.030 GiB | **1.929 GiB** | 3.859 GiB | 114.8 / 102.2 ms |

## Not done

Engine integration (registry/boot/prefill expansion like W4A8), DSpark acceptance and end-to-end tok/s measurements.

## Reproduce

```bash
make build/probe_turbo_w6a8_layout build/test_turbo_w6a8
./build/probe_turbo_w6a8_layout
./build/test_turbo_w6a8 --pack ~/models/kimi-pack-v6/rank2.kimi --iters 20 --full
```
