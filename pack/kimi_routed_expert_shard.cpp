#include "kimi_routed_expert_shard.h"

#include <algorithm>
#include <cstring>

namespace kimi::shards {

void transpose_routed_down_codes(uint32_t units, const uint8_t* source, uint8_t* destination) {
    for (uint32_t unit = 0; unit < units; ++unit) {
        for (uint32_t tile = 0; tile < kRoutedOutputTiles; ++tile) {
            std::memcpy(destination + (size_t(tile) * units + unit) * kRoutedCodeTileBytes,
                        source + (size_t(unit) * kRoutedOutputTiles + tile) * kRoutedCodeTileBytes,
                        kRoutedCodeTileBytes);
        }
    }
}

bool reshard_full_expert(const std::vector<ExpertRecord>& source, uint32_t destination_world,
                         std::vector<ExpertRecord>& destination) {
    if (source.size() > 6u || !valid_rank(static_cast<uint32_t>(source.size()), 0u) ||
        !valid_rank(destination_world, 0u)) return false;
    const uint32_t source_world = static_cast<uint32_t>(source.size());
    const auto first_layout = full_expert_layout(routed_units(source_world, 0u).count);
    if (source.front().size() != first_layout.record_bytes) return false;

    for (uint32_t rank = 1; rank < source_world; ++rank) {
        const auto layout = full_expert_layout(routed_units(source_world, rank).count);
        if (source[rank].size() != layout.record_bytes) return false;
        for (size_t scale = 0; scale < 3u; ++scale) {
            if (std::memcmp(source[rank].data() + layout.replica_scale_offsets[scale],
                            source.front().data() + first_layout.replica_scale_offsets[scale],
                            kRoutedReplicaScaleBytes) != 0) return false;
        }
    }

    std::vector<ExpertRecord> result(destination_world);
    for (uint32_t rank = 0; rank < destination_world; ++rank) {
        const auto target = routed_units(destination_world, rank);
        const auto target_layout = full_expert_layout(target.count);
        auto& record = result[rank];
        record.resize(target_layout.record_bytes);
        for (size_t scale = 0; scale < 3u; ++scale) {
            std::memcpy(record.data() + target_layout.replica_scale_offsets[scale],
                        source.front().data() + first_layout.replica_scale_offsets[scale],
                        kRoutedReplicaScaleBytes);
        }

        for (uint32_t peer = 0; peer < source_world; ++peer) {
            const auto part = routed_units(source_world, peer);
            const uint32_t begin = std::max(target.first, part.first);
            const uint32_t end = std::min(target.first + target.count, part.first + part.count);
            if (begin >= end) continue;

            const auto layout = full_expert_layout(part.count);
            const auto* input = source[peer].data();
            auto* output = record.data();
            const size_t from = begin - part.first;
            const size_t to = begin - target.first;
            const size_t count = end - begin;
            for (size_t projection = 0; projection < 2u; ++projection) {
                std::memcpy(output + projection * target_layout.code_bytes + to * kRoutedCodeUnitBytes,
                            input + projection * layout.code_bytes + from * kRoutedCodeUnitBytes,
                            count * kRoutedCodeUnitBytes);
            }
            for (size_t tile = 0; tile < kRoutedOutputTiles; ++tile) {
                const size_t output_tile = (tile * target.count + to) * kRoutedCodeTileBytes;
                const size_t input_tile = (tile * part.count + from) * kRoutedCodeTileBytes;
                std::memcpy(output + 2u * target_layout.code_bytes + output_tile,
                            input + 2u * layout.code_bytes + input_tile, count * kRoutedCodeTileBytes);
            }
            for (size_t scale = 0; scale < 3u; ++scale) {
                std::memcpy(output + target_layout.local_scale_offsets[scale] + to * kRoutedLocalScaleUnitBytes,
                            input + layout.local_scale_offsets[scale] + from * kRoutedLocalScaleUnitBytes,
                            count * kRoutedLocalScaleUnitBytes);
            }
        }
    }
    destination.swap(result);
    return true;
}

}  // namespace kimi::shards
