#pragma once

#include <cstddef>
#include <cstdint>

namespace kimi::shards {

#if defined(__CUDACC__)
#define KIMI_SHARD_HD __host__ __device__
#else
#define KIMI_SHARD_HD
#endif

struct Range {
    uint32_t first;
    uint32_t count;
};

inline constexpr uint32_t kRoutedUnitChannels = 128u;
inline constexpr uint32_t kRoutedUnits = 24u;
inline constexpr uint32_t kRoutedOutputTiles = 28u;
inline constexpr uint32_t kRoutedCodeTileBytes = 3072u;
inline constexpr uint32_t kRoutedCodeUnitBytes = kRoutedOutputTiles * kRoutedCodeTileBytes;

KIMI_SHARD_HD constexpr bool valid_rank(uint32_t world, uint32_t rank) {
    return (world == 4u || world == 5u || world == 6u) && rank < world;
}

KIMI_SHARD_HD constexpr Range distribute(uint32_t units, uint32_t world, uint32_t rank, uint32_t scale = 1u) {
    if (!valid_rank(world, rank)) return {};
    const uint32_t base = units / world;
    const uint32_t larger = units % world;
    return {(rank * base + (rank < larger ? rank : larger)) * scale,
            (base + (rank < larger ? 1u : 0u)) * scale};
}

constexpr Range routed_units(uint32_t world, uint32_t rank) {
    if (!valid_rank(world, rank)) return {};
    if (world == 5u) {
        // Give the API rank the lighter expert shard. It also owns the extra draft KV group.
        return rank == 0u ? Range{0u, 4u} : Range{4u + (rank - 1u) * 5u, 5u};
    }
    return distribute(kRoutedUnits, world, rank);
}

// Layer zero means fixed ownership. For routed layers 1..92 the four-block shard
// cycles through physical ranks 0..4, and the remaining slices keep their order.
constexpr Range tp5_routed_units(uint32_t rank, uint32_t rotated_layer = 0u) {
    if (rank >= 5u || rotated_layer == 0u) return routed_units(5u, rank);
    const uint32_t light = (rotated_layer - 1u) % 5u;
    return routed_units(5u, (rank + 5u - light) % 5u);
}

constexpr Range attention_heads(uint32_t world, uint32_t rank) {
    return distribute(96u, world, rank);
}

constexpr uint32_t packed_attention_heads(uint32_t world, uint32_t rank) {
    const uint32_t heads = attention_heads(world, rank).count;
    return (heads + 7u) & ~7u;
}

constexpr Range dense_channels(uint32_t world, uint32_t rank) {
    return distribute(33792u / kRoutedUnitChannels, world, rank, kRoutedUnitChannels);
}

constexpr uint32_t packed_dense_channels(uint32_t world, uint32_t rank) {
    if (!valid_rank(world, rank)) return 0u;
    return dense_channels(world, 0u).count;
}

constexpr Range shared_channels(uint32_t world, uint32_t rank) {
    return distribute(6144u / kRoutedUnitChannels, world, rank, kRoutedUnitChannels);
}

constexpr size_t shared_k2_code_bytes(uint32_t channels) {
    return size_t(channels / kRoutedUnitChannels) * 56u * 4096u;
}

constexpr size_t shared_k2_weight_bytes(uint32_t channels) {
    return 3u * (shared_k2_code_bytes(channels) + (7168u + channels) * sizeof(uint16_t));
}

constexpr Range routed_down_rows(uint32_t world, uint32_t rank) {
    return distribute(3584u / 32u, world, rank, 32u);
}

KIMI_SHARD_HD constexpr Range routed_up_rows(uint32_t world, uint32_t rank) {
    return distribute(7168u / 32u, world, rank, 32u);
}

constexpr Range router_rows(uint32_t world, uint32_t rank) {
    return distribute(896u / 2u, world, rank, 2u);
}

constexpr Range draft_kv_heads(uint32_t world, uint32_t rank) {
    return distribute(16u, world, rank);
}

constexpr Range draft_q_heads(uint32_t world, uint32_t rank) {
    return distribute(16u, world, rank, 6u);
}

constexpr Range draft_intermediate(uint32_t world, uint32_t rank) {
    return distribute(14336u / kRoutedUnitChannels, world, rank, kRoutedUnitChannels);
}

constexpr Range vocab_rows(uint32_t world, uint32_t rank) {
    // TP6 packs in service use 16-row alignment. Keep those original slices.
    return world == 6u ? distribute(163840u / 16u, world, rank, 16u)
                      : distribute(163840u / 256u, world, rank, 256u);
}

#undef KIMI_SHARD_HD

}  // namespace kimi::shards
