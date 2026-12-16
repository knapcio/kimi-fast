// kimi_pack_bridge.h — Clean ABI Bridge to pack_v6 (O_DIRECT-to-VMM ~12s Fast Boot)
// Isolated in its own translation unit so pack_v6's kimi_v6::KIMI_* constants never clash with kimi_fast.h macros.
#pragma once

#include <stdint.h>
#include <string>
#include <vector>
#include "kimi_loader.h"

namespace kimi {

struct PackV6OwnedHandle;
uint64_t pack_v6_manifest_hash(const PackV6OwnedHandle* handle);  // 0 for an unpacked rank
uint64_t pack_v6_tp5_common_hash(const PackV6OwnedHandle* handle);  // TP5 profile + replicated weights

// Attempts to locate and load a pre-packed rank{rank}.kimi shard via pack_v6 O_DIRECT-to-VMM.
// The path is $KIMI_FAST_PACK_DIR/rank{rank}.kimi when KIMI_FAST_PACK_DIR is set and non-empty ("off", "none"
// or "0" disable packed loading), else the first of <model_dir>/rank{rank}.kimi and
// <model_dir>/../kimi-pack-v6/rank{rank}.kimi that exists (any directory entry, a dangling symlink included).
// Returns false and leaves out_handle == nullptr if:
//   - no pack exists at that path (or packed loading is disabled): *out_pack_path is left empty
//   - the file exists but fails to load (I/O error, short read, header / manifest / section checksum)
//   - rank/world/layers mismatch
//   - the legacy v0 compact_scales or ec_mxfp8 flags are set (v5 requires raw L1 MXFP8)
//   - a CompactExpertScales pack has a wrong stride / MoE tensor / sign tail (LoadedLayer::moe_layout = Compact)
//   - any required tensor is missing
// In every case but the first, *out_pack_path names the file and a "[pack_v6 bridge] <path>: ..." line gives the
// reason; the caller must then fail rather than boot this rank from the safetensors.
// On success, binds all LoadedLayer[0..num_layers-1], lm_head/norms, and optional DSpark pointers
// directly into the VMM slabs owned by *out_handle, and *out_pack_path is the loaded file.
// For world_size == 5, require the experimental layout with a matching prefix and embedded vocabulary shard.
// out_embed_buf then borrows the rank's rows from *out_handle, and each MoE layer uses its own expert stride.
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
    LoadedDSpark& out_dspark,
    std::string* out_pack_path = nullptr);

void free_pack_v6_bridge(PackV6OwnedHandle* handle);

// --turbo boot support. One tensor of the pack's SEC_DENSE section (all layers' dense weights live there).
struct PackDenseSpan {
    uintptr_t ptr;
    uint64_t  bytes;
    uint32_t  layer;
};

// Lists every non-empty SEC_DENSE tensor, sorted by address. Returns false when the pack has no SEC_DENSE section.
bool pack_v6_dense_spans(PackV6OwnedHandle* handle, std::vector<PackDenseSpan>& out);

// Releases the physical memory of every SEC_DENSE VMM slab that overlaps no span with live[i] != 0. The spans
// must be sorted, non-empty and non-overlapping. The released VA stays reserved (old pointers remain unique
// registry keys) and is re-backed by a shared read-only zero page that is zero-filled before the first slab is
// unmapped. Stores the released bytes in *released_bytes (also on failure). Returns false if any unmap, release, map or access call
// fails; the caller must then abort boot (part of the VA may be unmapped).
bool pack_v6_release_dense_slabs(PackV6OwnedHandle* handle, const std::vector<PackDenseSpan>& spans,
                                 const std::vector<uint8_t>& live, uint64_t* released_bytes);

// Default-mode Z2B lm_head support: the same two calls for the SEC_VOCAB section (lm_head weights + scales and
// the final norms; layer = 0xFFFFFFFE for the lm_head tensors). Same contracts as the SEC_DENSE versions.
bool pack_v6_vocab_spans(PackV6OwnedHandle* handle, std::vector<PackDenseSpan>& out);
bool pack_v6_release_vocab_slabs(PackV6OwnedHandle* handle, const std::vector<PackDenseSpan>& spans,
                                 const std::vector<uint8_t>& live, uint64_t* released_bytes);
// Releases every SEC_DSPARK VMM slab whose tensors all start at a pointer in `dropped` (tensors the engine no
// longer reads: the MXFP8 layers once dspark_tree_init holds draft-only W6A8 copies, and the head tensors once
// LoadedDSpark::compact_head moved them). Slabs holding any other tensor stay mapped; slabs released by an
// earlier call are skipped, so the call can be repeated with a growing list. Same zero-page re-backing and
// failure contract as pack_v6_release_dense_slabs; released_bytes counts this call's slabs only. Returns true
// with 0 bytes when the pack has no SEC_DSPARK.
bool pack_v6_release_dspark_slabs(PackV6OwnedHandle* handle, const std::vector<const void*>& dropped,
                                  uint64_t* released_bytes);

}  // namespace kimi
