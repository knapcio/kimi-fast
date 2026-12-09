// kimi_z2b_mxfp8_cuda.h — GPU API for lossless Z2B-MXFP8 v2 dense weights (src/kernels_z2b_mxfp8.cu) and the
// default-mode engine registry behind the launch hooks of kimi_z2b_hooks.cuh (src/z2b_dense.cu).
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include <vector>

#include "kimi_fast.h"
#include "kimi_z2b_mxfp8.h"

namespace kimi {

struct Z2bSeg {
    kimi_z2b::Z2bView w;      // encoded weights + scales (device pointers into one blob)
    __nv_bfloat16* out;       // [M, w.N]
};

// GEMV kernel configuration. Every plan is bit-identical: the WK = 4 split-K slices, the per-slice
// m16n8k32 MMA order and the SMEM reduction order never change.
//   wn  : row tiles per CTA (1 or 2)
//   ks  : 4 = one warp per slice; 8 = two warps per slice (the second decodes the slice's second
//         half into SMEM, the first runs every MMA of the slice in order). ks = 8 needs wn = 1 and
//         kimi_z2b::z2b_stage_panels(K / 64) <= 16 (K <= 8192).
//   reg : escape data preloaded into registers (every walked range <= 64 words) instead of the
//         per-warp SMEM ring.
struct Z2bGemvPlan {
    uint32_t wn = 0;
    uint32_t ks = 0;
    bool     reg = false;
};

// Default plan for one launch chunk (<= 8 segments) and whether `plan` is valid for it.
Z2bGemvPlan z2b_gemv_plan(const Z2bSeg* segs, uint32_t num_segs, uint32_t K);
bool z2b_gemv_plan_ok(const Z2bGemvPlan& plan, const Z2bSeg* segs, uint32_t num_segs, uint32_t K);

// Bit-exact (0-ULP) replacement for launch_mxfp8_gemv_multi(xq, xs, segs, n, K, d_state, m,
// /*rdma=*/nullptr, stream, /*is_v7=*/false) on Z2B-encoded weights (K % 64 == 0, 64 <= K <= 65536).
// M = 1..16 (d_state or explicit), or explicit 17..64 rows (wide verification: KS = 4 plans decode each weight
// fragment once for up to four 16-row tiles; KS = 8 plans run consecutive 16-row launches).
// Decoded E4M3 bytes and UE8M0 scales feed the identical m16n8k32 MMA sequence, split-K slices
// (WK = 4) and SMEM reduction order as the raw kernel. `force` (tests) overrides the default plan
// of every chunk. Returns false (no launch) on invalid arguments, including misaligned xq (8 B),
// xs / out (2 B), or a forced plan that is not valid for a chunk. Blob metadata is not re-checked
// per launch: create device tensors with z2b_upload (validates once).
bool launch_z2b_mxfp8_gemv_multi(
    const uint8_t* xq,               // [M, K] E4M3
    const uint8_t* xs,               // [M, K/32] UE8M0
    const Z2bSeg* segs,
    uint32_t num_segs,
    uint32_t K,
    const KimiStepState* d_state,    // reads active_rows on device (1..16)
    uint32_t explicit_m,
    cudaStream_t stream,
    const Z2bGemvPlan* force = nullptr);

// Decode a Z2B tensor back to L1 tiles [N/8][K/64][8][64] and UE8M0 scales [N][K/32]
// (verification / prefill staging). w_l1_out must be 16 B aligned. Returns false (no launch) on
// invalid arguments.
bool launch_z2b_mxfp8_decode_l1(const kimi_z2b::Z2bView& w, uint8_t* w_l1_out, uint8_t* scales_out,
                                cudaStream_t stream);

// Prefill GEMM straight from Z2B weights: each warp decodes one row tile's panels into the SMEM B tile of the next
// K = 64 step (no MXFP8 copy in DRAM). For every segment s, out_s[m * ld_s + n] = BF16(sum_k x[m][k] w_s[n][k])
// for m < M, n < w_s.N (all segments share K). Bit-identical (0 ULP) with kimi_mxfp8_prefill_gemm_kernel and the
// prefill_v7 L1-direct GEMMs on the MXFP8 source: the same m16n8k32 pair per K = 64 step, in panel order, on the
// same bytes. Returns false (no launch) on invalid arguments (xq 16 B, xs 2 B, out 4 B, ld >= N and even).
constexpr uint32_t kZ2bGemmMaxSegs = 4u;
struct Z2bGemmSeg {
    kimi_z2b::Z2bView w;
    __nv_bfloat16*    out;
    uint32_t          ld;
};
bool launch_z2b_mxfp8_prefill_gemm(const uint8_t* xq, const uint8_t* xs, const Z2bGemmSeg* segs, uint32_t num_segs,
                                   uint32_t M, uint32_t K, cudaStream_t stream);

// Decode a Z2B tensor straight into the prefill_v7 repacked layout (w_v7 [N/128][K/64][16][2][32] uint2 plus the
// tail block, ws_v7 [N/128][K/64][128] uint16), byte for byte what launch_repack_mxfp8_v7 writes from the MXFP8
// source. w_v7 and ws_v7 must be 16 B aligned. Returns false (no launch) on invalid arguments.
bool launch_z2b_mxfp8_decode_v7(const kimi_z2b::Z2bView& w, uint2* w_v7, uint16_t* ws_v7, cudaStream_t stream);

struct Z2bDeviceTensor {
    uint8_t*            blob = nullptr;
    size_t              size = 0;
    kimi_z2b::Z2bHeader hdr{};
    kimi_z2b::Z2bView   view{};
};

// Validate a host blob (kimi_z2b::z2b_validate_blob) and copy it into one device allocation.
bool z2b_upload(const std::vector<uint8_t>& blob, Z2bDeviceTensor& out);
void z2b_free_device_tensor(Z2bDeviceTensor& t);

// ---------------------------------------------------------------------------------------------
// Engine registry (src/z2b_dense.cu). One owner per process, like the --turbo registry:
//   z2b_claim(owner)              installs the hooks; false if a different owner holds the registry.
//   z2b_register(owner, kw, ks, view)  maps the MXFP8 key range [kw, kw + N*K) (scales at ks) to a validated
//                                  Z2B tensor; false unless `owner` holds the registry or on overlapping keys.
//   z2b_reserve_scratch(owner, stream, bytes)  pre-allocates the MXFP8 decode scratch of `stream`.
//   z2b_unregister_all(owner)     clears the hooks, entries and scratch (no-op for any other token).
// ---------------------------------------------------------------------------------------------
bool z2b_claim(const void* owner);
bool z2b_register(const void* owner, const uint8_t* key_w, const uint8_t* key_s, const kimi_z2b::Z2bView& view);
bool z2b_reserve_scratch(const void* owner, cudaStream_t stream, size_t bytes);
void z2b_unregister_all(const void* owner);
bool z2b_active();
// Returns 1 and the Z2B view of rows [r0, r0 + rows) for a key inside a registered tensor (row offset a multiple
// of 8, scales at the matching offset), 0 for a regular MXFP8 pointer, -1 for a key that does not line up.
int z2b_resolve(const uint8_t* w, const uint8_t* s, uint32_t rows, uint32_t K, kimi_z2b::Z2bView* out);
// Scratch of `stream` with at least `bytes` (allocated or grown outside capture); nullptr on failure.
uint8_t* z2b_scratch(const void* owner, cudaStream_t stream, size_t bytes);
// Size of every stream's MXFP8 decode scratch (reserved at boot on the boot stream, allocated on first use
// elsewhere). A consumer that would decode more at once (z2b_l1_decode_bytes) must split its launch instead.
constexpr size_t kZ2bDecodeScratchBytes = 64ull << 20;
// Scratch bytes the materialize hook needs to decode the Z2B keys among w[i], s[i] (rows[i] rows, shared K) at
// once, sized from the registered (validated) Z2B views; 0 when none is a Z2B key (or count == 0), and
// kZ2bDecodeBytesInvalid (larger than any scratch, so a caller comparing against kZ2bDecodeScratchBytes falls back)
// for null arrays with count > 0, a key inside a Z2B tensor that does not line up (z2b_resolve() == -1) or an
// overflowing total.
constexpr size_t kZ2bDecodeBytesInvalid = ~size_t(0);
size_t z2b_l1_decode_bytes(const uint8_t* const* w, const uint8_t* const* s, const uint32_t* rows, uint32_t count,
                           uint32_t K);

// Boot verification: decodes every row of `v` (in chunks that fit `scratch_bytes`) and compares the E4M3 tiles
// and UE8M0 scales with the MXFP8 source (raw_w L1 tiles, raw_s [N][K/32]). Any mismatch sets *d_bad to 1.
// Enqueue only; the caller synchronizes and reads d_bad.
bool launch_z2b_verify_l1(const kimi_z2b::Z2bView& v, const uint8_t* raw_w, const uint8_t* raw_s,
                          uint8_t* scratch, size_t scratch_bytes, uint32_t* d_bad, cudaStream_t stream);

}  // namespace kimi
