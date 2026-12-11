#pragma once
#include <cstdint>

// Tune the exact prefill DSA selector. All cutoffs are strict (length > cutoff).
#ifndef KIMI_PREFILL_DSA_THRESH
#define KIMI_PREFILL_DSA_THRESH 1
#endif
#ifndef KIMI_PREFILL_DSA_THRESH_CHECK
#define KIMI_PREFILL_DSA_THRESH_CHECK 0
#endif
static_assert(KIMI_PREFILL_DSA_THRESH == 0 || KIMI_PREFILL_DSA_THRESH == 1);
static_assert(!KIMI_PREFILL_DSA_THRESH_CHECK ||
              (KIMI_PREFILL_DSA_THRESH && KIMI_PREFILL_DSA_THRESH_CHECK == 1));

namespace kimi_v7 {
// Effective dimensions after applying the workspace budget. Both staging buffers
// and the query/score tiling participate in sharded collective decisions.
struct PrefillWorkspaceGeometry {
    uint32_t mla_tokens, dsa_tokens, slab_rows, wave_pages, chunk_rows, kv_tokens;
};

struct DsaDispatch {
    uint32_t two_stage, prune_keys, prune_slab;
    constexpr bool prune_shard(uint32_t n) const { return n > prune_keys; }
    constexpr bool prune_prefix(uint32_t n) const { return n > prune_slab; }
};
constexpr DsaDispatch legacy_dsa_dispatch{16384u, 8192u, 8192u};

#if KIMI_PREFILL_DSA_THRESH
struct DsaPathCounts {
    unsigned bounds{}, shard_prunes{}, slab_prunes{}, exhaustive_waves{}, overlaps{};
};
#ifndef KIMI_PREFILL_DSA_TWO_STAGE_MIN_TOKENS
#define KIMI_PREFILL_DSA_TWO_STAGE_MIN_TOKENS 8192
#endif
#ifndef KIMI_PREFILL_DSA_PRUNE_MIN_KEYS
#define KIMI_PREFILL_DSA_PRUNE_MIN_KEYS 32768
#endif
#ifndef KIMI_PREFILL_DSA_SLAB_PRUNE_MIN
#define KIMI_PREFILL_DSA_SLAB_PRUNE_MIN 32768
#endif
constexpr DsaDispatch prefill_dsa_dispatch{KIMI_PREFILL_DSA_TWO_STAGE_MIN_TOKENS,
    KIMI_PREFILL_DSA_PRUNE_MIN_KEYS, KIMI_PREFILL_DSA_SLAB_PRUNE_MIN};
// A full table is needed by either two-stage arm, including for comparison.
// Advance its construction only when both bulk paths fit, even on one owner.
constexpr uint32_t dsa_table_limit(DsaDispatch policy, uint32_t start, uint32_t rows,
                                    uint32_t world, uint32_t full_cap, uint32_t union_cap,
                                    uint32_t score_pages) {
    const uint64_t end = uint64_t(start) + rows;
    return policy.two_stage < legacy_dsa_dispatch.two_stage && start >= 2048 && world == 6 &&
           end <= full_cap && end <= union_cap && (end + 255u) / 256u <= score_pages && full_cap >= 4096
        ? policy.two_stage : legacy_dsa_dispatch.two_stage;
}

// Counts are from the replicated logical page table. Only its last page may be short.
inline uint32_t dsa_min_shard_keys(const uint32_t* counts, uint32_t world,
                                   uint32_t tail_owner, uint32_t length) {
    uint32_t least = UINT32_MAX;
    for (uint32_t r = 0; r < world; ++r) {
        const uint32_t n = counts[r] * 256u - (r == tail_owner ? (-length & 255u) : 0u);
        if (n < least) least = n;
    }
    return least;
}
#else
constexpr DsaDispatch prefill_dsa_dispatch = legacy_dsa_dispatch;
#endif
} // namespace kimi_v7
