// kimi_pack_bridge.h — Clean ABI Bridge to pack_v6 (O_DIRECT-to-VMM ~12s Fast Boot)
// Isolated in its own translation unit so pack_v6's kimi_v6::KIMI_* constants never clash with kimi_fast.h macros.
#pragma once

#include <stdint.h>
#include <string>
#include <vector>
#include "kimi_loader.h"

namespace kimi {

struct PackV6OwnedHandle;

// Attempts to locate and load a pre-packed rank{rank}.kimi shard via pack_v6 O_DIRECT-to-VMM.
// Checks KIMI_FAST_PACK_DIR env var first, then <model_dir>/rank{rank}.kimi.
// Fails closed (returns false, leaves out_handle == nullptr) if:
//   - file does not exist
//   - rank/world/layers mismatch
//   - compact_scales or ec_mxfp8 flags are set (v5 requires --full-scales raw L1 MXFP8)
// On success, binds all LoadedLayer[0..num_layers-1], lm_head/norms, and optional DSpark pointers
// directly into the VMM slabs owned by *out_handle!
bool try_load_pack_v6_bridge(
    const std::string& model_dir,
    uint32_t rank,
    uint32_t world_size,
    uint32_t num_layers,
    bool want_dspark,
    PackV6OwnedHandle** out_handle,
    std::vector<LoadedLayer>& out_layers,
    HostNumaBuf& out_embed_buf,
    uint8_t** out_lm_w,
    uint8_t** out_lm_s,
    __nv_bfloat16** out_final_norm,
    __nv_bfloat16** out_res_norm,
    __nv_bfloat16** out_res_proj,
    LoadedDSpark& out_dspark);

void free_pack_v6_bridge(PackV6OwnedHandle* handle);

}  // namespace kimi
