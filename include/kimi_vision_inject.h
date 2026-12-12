#pragma once
// include/kimi_vision_inject.h — Engine-side vision embedding injection descriptor & chunk planner.
// Behind compile-time switch KIMI_VISION (default 1, include/kimi_vision_switch.h). Text-only prompts (num_embeds == 0)
// execute zero extra kernels and zero collectives, staying bit-identical to KIMI_VISION=0 builds.

#include "kimi_vision_switch.h"

#include <algorithm>
#include <cstdint>
#include <vector>

static_assert(KIMI_VISION == 0 || KIMI_VISION == 1, "KIMI_VISION must be 0 or 1");

namespace kimi::vision {

// Upstream moonshotai/Kimi-K3.1-Pro config.json: media_placeholder_token_id = 163605 (<|media_pad|>).
constexpr uint32_t kPlaceholderTokenId = 163605u;

#if KIMI_VISION
// Collect the absolute prompt positions into a caller-owned array of exactly rows entries.
inline bool collect_positions(const uint32_t* tokens, uint32_t n, uint32_t* positions, uint32_t rows) {
    uint32_t j = 0;
    for (uint32_t i = 0; i < n; ++i) {
        if (tokens[i] != kPlaceholderTokenId) continue;
        if (j == rows) return false;
        positions[j++] = i;
    }
    return j == rows;
}
#endif

// Passed into PrefillV7RunArgs (and set on KimiEngine before prefill) when KIMI_VISION=1.
// `d_embeds_r0` lives on rank 0 ([num_embeds, 7168] BF16); it may be nullptr on ranks 1..5 in TP6 RDMA mode.
// `h_positions` (length `num_embeds`, strictly ascending absolute prompt token positions) is identical on all ranks.
// If `h_positions == nullptr` and `start_pos == 0`, positions are derived by scanning `h_tokens[j] == placeholder_id`.
struct ChunkInjectPlan;
struct InjectDesc {
    const void*     d_embeds_r0    = nullptr;  // const __nv_bfloat16* on rank 0 ([num_embeds, 7168])
    const uint32_t* h_positions    = nullptr;  // [num_embeds] strictly ascending absolute prompt positions (nullable)
    uint32_t        num_embeds     = 0u;
    uint32_t        placeholder_id = kPlaceholderTokenId;
#if KIMI_VISION
    ChunkInjectPlan* scratch = nullptr;  // reserved for this sequence on each rank
#endif
};

#if KIMI_VISION
// The projected rows are shared device scratch. Only this sequence can read
// them, until its committed prefill position passes the last placeholder.
struct ProjectionLease {
    uint32_t owner = UINT32_MAX;
    InjectDesc rows{};

    void acquire(uint32_t sid, InjectDesc desc, uint32_t prefix_hit) {
        if (desc.num_embeds && prefix_hit <= desc.h_positions[desc.num_embeds - 1]) {
            owner = sid;
            rows = desc;
        }
    }
    void release(uint32_t sid) {
        if (sid == owner) {
            rows = {};
            owner = UINT32_MAX;
        }
    }
    void committed(uint32_t sid, uint32_t end) {
        if (sid == owner && end > rows.h_positions[rows.num_embeds - 1]) release(sid);
    }
};
#endif

// The position-less descriptor is validated by v7's single-chunk scan fallback.
inline bool chunk_needs_injection(const InjectDesc& desc, uint32_t start_pos, uint32_t rows) {
    if (!desc.num_embeds || !rows) return false;
    if (!desc.h_positions) return true;
    const auto end = desc.h_positions + desc.num_embeds;
    const auto first = std::lower_bound(desc.h_positions, end, start_pos);
    return first != end && *first - start_pos < rows;
}

struct ChunkInjectLayout {
    bool     pingpong_active = false;
    bool     seq_sp          = false;
    uint32_t pp_M0           = 0u;
    uint32_t h0_r0           = 0u;
    uint32_t my_h0           = 0u;
    uint32_t h1_r0           = 0u;
    uint32_t my_h1           = 0u;
    uint32_t my_r0           = 0u;
    uint32_t my_rows         = 0u;
};

struct ChunkInjectPlan {
    uint32_t             first_embed_idx = 0u;  // First index into d_embeds_r0 belonging to this chunk
    uint32_t             chunk_count     = 0u;  // Number of vision rows falling inside [start_pos, start_pos + M)
    std::vector<int32_t> dst_bank_rows;         // [chunk_count]: row index in ws.bank[0] for this rank, or -1 if unowned
};

// Map a chunk-local token offset `local_pos` [0..M) to this rank's row in ws.bank[0], or -1 if owned by another rank.
inline int32_t map_chunk_pos_to_bank_row(uint32_t local_pos, const ChunkInjectLayout& lay) {
    if (lay.pingpong_active) {
        if (local_pos < lay.pp_M0) {
            return (local_pos >= lay.h0_r0 && local_pos < lay.h0_r0 + lay.my_h0)
                ? static_cast<int32_t>(local_pos - lay.h0_r0)
                : -1;
        }
        const uint32_t rel1 = local_pos - lay.pp_M0;
        return (rel1 >= lay.h1_r0 && rel1 < lay.h1_r0 + lay.my_h1)
            ? static_cast<int32_t>(lay.my_h0 + (rel1 - lay.h1_r0))
            : -1;
    }
    if (lay.seq_sp) {
        return (local_pos >= lay.my_r0 && local_pos < lay.my_r0 + lay.my_rows)
            ? static_cast<int32_t>(local_pos - lay.my_r0)
            : -1;
    }
    return static_cast<int32_t>(local_pos);
}

// Deterministic rank-uniform planner for one prefill chunk [start_pos, start_pos + M).
// Returns false on invalid/unsorted positions, mismatched placeholder tokens, or missing d_embeds_r0 on rank 0.
inline bool plan_chunk_injection(
    const uint32_t* h_tokens,
    uint32_t M,
    uint32_t start_pos,
    const InjectDesc& desc,
    const ChunkInjectLayout& lay,
    bool is_source_rank,
    ChunkInjectPlan& out)
{
    out.first_embed_idx = 0u;
    out.chunk_count     = 0u;
    out.dst_bank_rows.clear();
    if (desc.num_embeds == 0u || M == 0u) return true;
    if (!h_tokens) return false;
    if (is_source_rank && desc.d_embeds_r0 == nullptr) return false;

    const uint64_t chunk_lo = uint64_t(start_pos);
    const uint64_t chunk_hi = chunk_lo + uint64_t(M);

    if (desc.h_positions != nullptr) {
        uint32_t prev = 0u;
        bool started = false;
        for (uint32_t i = 0u; i < desc.num_embeds; i++) {
            const uint32_t pos = desc.h_positions[i];
            if (i > 0u && pos <= prev) return false;  // must be strictly ascending
            prev = pos;
            if (uint64_t(pos) >= chunk_lo && uint64_t(pos) < chunk_hi) {
                const uint32_t local_pos = pos - start_pos;
                if (h_tokens[local_pos] != desc.placeholder_id) return false;
                if (!started) {
                    out.first_embed_idx = i;
                    started = true;
                }
                out.dst_bank_rows.push_back(map_chunk_pos_to_bank_row(local_pos, lay));
            }
        }
        out.chunk_count = static_cast<uint32_t>(out.dst_bank_rows.size());
        return true;
    }

    // Fallback when h_positions == nullptr: single-chunk prompt starting at 0; scan placeholder_id in h_tokens.
    if (start_pos != 0u) return false;
    for (uint32_t local_pos = 0u; local_pos < M; local_pos++) {
        if (h_tokens[local_pos] == desc.placeholder_id) {
            out.dst_bank_rows.push_back(map_chunk_pos_to_bank_row(local_pos, lay));
        }
    }
    if (out.dst_bank_rows.size() != size_t(desc.num_embeds)) return false;
    out.first_embed_idx = 0u;
    out.chunk_count     = desc.num_embeds;
    return true;
}

}  // namespace kimi::vision
