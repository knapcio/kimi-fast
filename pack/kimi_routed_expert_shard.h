#pragma once

#include "kimi_shard_geometry.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace kimi::shards {

using ExpertRecord = std::vector<uint8_t>;

// Full F16 expert records retain the gate, up and transposed down code tiles,
// followed by the expanded scales. Replicated scales cover 28 output tiles.
struct FullExpertLayout {
    size_t code_bytes;
    size_t replica_scale_offsets[3];
    size_t local_scale_offsets[3];
    size_t record_bytes;
};

inline constexpr size_t kRoutedReplicaScaleBytes =
    kRoutedOutputTiles * kRoutedUnitChannels * sizeof(uint16_t);
inline constexpr size_t kRoutedLocalScaleUnitBytes = kRoutedUnitChannels * sizeof(uint16_t);

constexpr FullExpertLayout full_expert_layout(uint32_t units) {
    const size_t codes = size_t(units) * kRoutedCodeUnitBytes;
    const size_t fixed = kRoutedReplicaScaleBytes;
    const size_t local = size_t(units) * kRoutedLocalScaleUnitBytes;
    const size_t scales = 3u * codes;
    return {codes, {scales, scales + fixed + local, scales + 2u * fixed + 3u * local},
            {scales + fixed, scales + 2u * fixed + local, scales + 2u * fixed + 2u * local},
            scales + 3u * (fixed + local)};
}

struct CompactExpertLayout {
    size_t code_bytes;
    size_t local_scale_offsets[3];
    size_t record_bytes;
};

inline constexpr size_t kRoutedCompactScalePrefixBytes = 256u;

constexpr CompactExpertLayout compact_expert_layout(uint32_t units) {
    const size_t codes = size_t(units) * kRoutedCodeUnitBytes;
    const size_t local = size_t(units) * kRoutedLocalScaleUnitBytes;
    const size_t start = 3u * codes + kRoutedCompactScalePrefixBytes;
    return {codes, {start, start + local, start + 2u * local}, start + 3u * local};
}

void transpose_routed_down_codes(uint32_t units, const uint8_t* source, uint8_t* destination);

// One expert across four, five or six ranks. Reject mismatched record sizes and
// replicated scales. On failure, destination is untouched.
bool reshard_full_expert(const std::vector<ExpertRecord>& source, uint32_t destination_world,
                         std::vector<ExpertRecord>& destination);

}  // namespace kimi::shards
