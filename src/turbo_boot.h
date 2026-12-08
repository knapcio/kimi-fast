// turbo_boot.h — Opt-in `--turbo` boot conversion of dense decode weights to W4 (MXFP4) tiles.
#pragma once

#include <cuda_runtime.h>
#include <stdint.h>
#include <vector>
#include "kimi_loader.h"

namespace kimi {

struct PackV6OwnedHandle;

struct TurboBootState {
    std::vector<HostNumaBuf> arenas;     // one per converted layer: W4 tiles + scales + relocated tensors
    uint32_t tensors         = 0u;       // converted weight tensors
    uint64_t mxfp8_bytes     = 0ull;     // MXFP8 weight + scale bytes that were converted
    uint64_t w4_bytes        = 0ull;     // W4 weight + scale bytes
    uint64_t relocated_bytes = 0ull;     // small live tensors moved out of SEC_DENSE
    uint64_t released_bytes  = 0ull;     // SEC_DENSE physical memory returned to the OS
};

// Converts w_qkvg, w_o, w_qa, w_qb, w_kva, w_g, w_idx_wq, the layer-0 dense FFN and the TP6 MoE
// w_down_proj / w_up_proj of every layer (lm_head, routed experts, shared experts and the small KDA/DSA
// projections stay MXFP8 / native). Converted tensors keep their original pointers as registry keys.
// With pack_v6 (pack != nullptr) every other live SEC_DENSE tensor is relocated into the layer arena and each
// MXFP8 slab is released once the last layer that references any tensor in it has been converted, so peak RAM
// stays at the baseline plus one layer arena and one slab.
// Without pack_v6 the MXFP8 arenas are kept (no RAM saving). Returns false on any failure (engine init aborts):
// another --turbo engine owning the registry, malformed SEC_DENSE metadata, NaN weights or scales, an allocation,
// launch or VMM re-mapping failure.
bool turbo_convert_layers(std::vector<LoadedLayer>& layers, uint32_t num_layers, PackV6OwnedHandle* pack,
                          uint32_t rank, TurboBootState& state, cudaStream_t stream);

// Pre-allocates the W4 -> MXFP8 prefill expansion scratch of each stream (call after turbo_convert_layers), so
// an allocation failure stops boot rather than the first prefill.
bool turbo_reserve_expansion_scratch(TurboBootState& state, const cudaStream_t* streams, uint32_t count);

// Unregisters this state's tensors (a no-op if it never owned the registry), frees the expansion scratch and the
// W4 arenas. Call before freeing the pack.
void turbo_release(TurboBootState& state);

}  // namespace kimi
