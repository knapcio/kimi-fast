// z2b_boot.h — Default-mode (no --turbo) boot compression of selected MXFP8 dense decode weights to lossless
// Z2B-MXFP8 blobs, with release of the MXFP8 pack_v6 slabs they came from.
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include <vector>

#include "gb10_carveout.h"
#include "kimi_loader.h"

namespace kimi {

struct PackV6OwnedHandle;

struct Z2bBootState {
    std::vector<HostNumaBuf>     arenas;      // relocated live tensors (2 MiB HOST_NUMA VMM, like the pack slabs)
    std::vector<Gb10CarveoutBuf> dev_arenas;  // Z2B blobs (GB10 display carve-out first, cudaMalloc fallback)
    uint32_t tensors          = 0u;           // tensors served from Z2B blobs
    uint32_t kept_raw         = 0u;           // candidates kept as MXFP8 (no gain, shape, encode or verify failure)
    uint64_t raw_bytes        = 0ull;         // MXFP8 weight + scale bytes of the compressed tensors
    uint64_t z2b_bytes        = 0ull;         // Z2B blob bytes (including metadata and alignment)
    uint64_t relocated_bytes  = 0ull;         // live tensors moved out of released slabs
    uint64_t arena_bytes      = 0ull;         // physical arena bytes, blobs + relocations (2 MiB granularity)
    uint64_t carveout_bytes   = 0ull;         // subset of arena_bytes in GB10 display carve-out (outside Linux RAM)
    uint64_t released_bytes   = 0ull;         // SEC_DENSE / SEC_VOCAB physical memory returned to the OS
    uint64_t scratch_bytes    = 0ull;     // MXFP8 decode scratch of the boot stream (other streams: on first use)
    double   measure_sec      = 0.0;
    double   encode_sec       = 0.0;
    double   verify_sec       = 0.0;
    double   total_sec        = 0.0;
};

// Compresses lm_head-free dense decode tensors of every layer: KDA w_qkvg (+ w_fa, w_b), every w_o, the TP6 MoE
// w_up_proj and the layer-0 w_dense_gate / w_dense_up (w_down_proj and w_dense_down stay MXFP8). Requires
// pack_v6 (pack != nullptr). The CPU encoder runs on all host cores into a reused VMM staging buffer, the blobs are
// copied into cudaMalloc arenas, and each one is decoded on the GPU and compared byte for byte with its MXFP8
// source before it is registered. Any tensor that
// fails (or does not shrink) stays MXFP8 and is relocated like the other live tensors, so every MXFP8 slab can
// still be released. Returns false only when the engine must abort (a VMM release / re-mapping failure, or a
// registry insertion failure after pointers were rewritten); every other problem keeps the MXFP8 weights. Never
// throws: an exception (bad_alloc, thread creation) outside a commit keeps every uncommitted tensor MXFP8.
bool z2b_compress_layers(std::vector<LoadedLayer>& layers, uint32_t num_layers, PackV6OwnedHandle* pack,
                         uint32_t rank, Z2bBootState& state, cudaStream_t stream);

// Compresses lm_head (rows = local vocab shard, K = 7168) and releases its SEC_VOCAB slabs after relocating the
// other SEC_VOCAB tensors, which must be exactly the ones *reloc[i] points into (final norms). Run after every
// consumer of the raw lm_head bytes (DSpark draft-head packing) and before CUDA graph capture. Same return
// contract as z2b_compress_layers: every failure up to and including the registry insertion keeps lm_head MXFP8,
// so false means the SEC_VOCAB release left this rank unusable (the engine votes on it across ranks).
bool z2b_compress_lm_head(PackV6OwnedHandle* pack, const uint8_t* w_lm, const uint8_t* s_lm, uint32_t rows,
                          __nv_bfloat16** const* reloc, uint32_t n_reloc, uint32_t rank, Z2bBootState& state,
                          cudaStream_t stream);

// Unregisters this state's tensors (no-op if it never owned the registry), frees the scratch and the arenas.
// Call before freeing the pack and destroying the engine streams.
void z2b_release(Z2bBootState& state);

}  // namespace kimi
