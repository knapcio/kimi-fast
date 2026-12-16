#include "kimi_routed_expert_shard.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdio>
#include <fstream>
#include <string>

namespace {

using kimi::shards::ExpertRecord;
using Records = std::vector<ExpertRecord>;

template <typename GetRange>
void check_coverage(uint32_t world, uint32_t size, uint32_t alignment, GetRange get_range) {
    uint32_t end = 0u;
    for (uint32_t rank = 0u; rank < world; ++rank) {
        const auto range = get_range(world, rank);
        assert(range.first == end && range.count > 0u);
        assert(range.first % alignment == 0u && range.count % alignment == 0u);
        end += range.count;
    }
    assert(end == size);
    assert(get_range(world, world).count == 0u);
}

void check_geometry() {
    using namespace kimi::shards;
    for (uint32_t world : {4u, 5u, 6u}) {
        check_coverage(world, 24u, 1u, routed_units);
        check_coverage(world, 96u, 1u, attention_heads);
        check_coverage(world, 6144u, 128u, shared_channels);
        check_coverage(world, 16u, 1u, draft_kv_heads);
        check_coverage(world, 96u, 6u, draft_q_heads);
        check_coverage(world, 163840u, world == 6u ? 16u : 256u, vocab_rows);
    }
    assert(routed_units(5u, 0u).count == 4u);
    assert(routed_units(5u, 4u).first == 19u);
    assert(vocab_rows(6u, 3u).count == 27312u && vocab_rows(6u, 4u).count == 27296u);
}

void check_down_transpose() {
    constexpr size_t tiles = 28u;
    constexpr size_t tile_bytes = 3072u;
    for (uint32_t units : {4u, 5u, 6u}) {
        ExpertRecord raw(units * tiles * tile_bytes);
        ExpertRecord converted(raw.size());
        for (size_t block = 0u; block < units; ++block) {
            for (size_t tile = 0u; tile < tiles; ++tile) {
                std::fill_n(raw.begin() + (block * tiles + tile) * tile_bytes,
                            tile_bytes, static_cast<uint8_t>(block * tiles + tile));
            }
        }
        kimi::shards::transpose_routed_down_codes(units, raw.data(), converted.data());
        for (size_t tile = 0u; tile < tiles; ++tile) {
            for (size_t block = 0u; block < units; ++block) {
                const auto from = raw.begin() + (block * tiles + tile) * tile_bytes;
                const auto to = converted.begin() + (tile * units + block) * tile_bytes;
                assert(std::equal(from, from + tile_bytes, to));
            }
        }
    }
}

// Build reference records independently from the repartitioner. Each code tile
// and each scale segment has a distinguishable pattern and global coordinate.
Records expected_records(const std::vector<uint32_t>& borders, uint32_t expert) {
    constexpr size_t tile_bytes = 3072u;
    constexpr size_t tiles = 28u;
    constexpr size_t wide = 3584u * 2u;
    constexpr size_t narrow = 128u * 2u;
    Records records;
    for (size_t rank = 1u; rank < borders.size(); ++rank) {
        const uint32_t first = borders[rank - 1u];
        const size_t units = borders[rank] - first;
        const size_t code_size = units * tiles * tile_bytes;
        ExpertRecord record(3u * (code_size + wide + units * narrow));

        for (size_t p = 0u; p < 3u; ++p) {
            for (size_t block = 0u; block < units; ++block) {
                for (size_t tile = 0u; tile < tiles; ++tile) {
                    const size_t position = p == 2u ? tile * units + block : block * tiles + tile;
                    auto start = record.begin() + p * code_size + position * tile_bytes;
                    const auto value = static_cast<uint8_t>(expert * 13u + p * 71u + (first + block) * 29u + tile);
                    std::fill_n(start, tile_bytes, value);
                    start[0] = static_cast<uint8_t>(expert >> 8u);
                    start[1] = static_cast<uint8_t>(first + block);
                }
            }
        }

        auto cursor = record.begin() + 3u * code_size;
        auto replicate = [&](uint8_t kind) {
            std::fill_n(cursor, wide, static_cast<uint8_t>(kind + expert));
            cursor += wide;
        };
        auto owned = [&](uint8_t kind) {
            for (size_t block = 0; block < units; ++block) {
                std::fill_n(cursor, narrow, static_cast<uint8_t>(kind + expert + first + block));
                cursor += narrow;
            }
        };
        replicate(17u);
        owned(41u);
        replicate(73u);
        owned(101u);
        owned(131u);
        replicate(179u);
        assert(cursor == record.end());
        records.emplace_back(std::move(record));
    }
    return records;
}

void check_synthetic_layer() {
    const std::vector<uint32_t> tp4{0, 6, 12, 18, 24};
    const std::vector<uint32_t> tp5{0, 4, 9, 14, 19, 24};
    const std::vector<uint32_t> tp6{0, 4, 8, 12, 16, 20, 24};
    for (uint32_t expert = 0u; expert < 896u; ++expert) {
        const auto source = expected_records(tp6, expert);
        Records packed;
        assert(kimi::shards::reshard_full_expert(source, 5u, packed));
        assert(packed == expected_records(tp5, expert));
        Records round_trip;
        assert(kimi::shards::reshard_full_expert(packed, 6u, round_trip));
        assert(round_trip == source);
        assert(kimi::shards::reshard_full_expert(packed, 4u, round_trip));
        assert(round_trip == expected_records(tp4, expert));
    }

    auto invalid = expected_records(tp6, 0u);
    Records unchanged{{7u}};
    invalid.back().pop_back();
    assert(!kimi::shards::reshard_full_expert(invalid, 5u, unchanged));
    invalid = expected_records(tp6, 0u);
    invalid[1][3u * 344064u] ^= 1u;
    assert(!kimi::shards::reshard_full_expert(invalid, 5u, unchanged));
    assert(!kimi::shards::reshard_full_expert(invalid, 7u, unchanged));
    assert((unchanged == Records{{7u}}));
    std::puts("896/896 synthetic experts match the independent TP5 and TP4 reference layouts");
}

void check_production_samples(const std::string& directory, const std::string& output_directory) {
    constexpr size_t stride = 1056768u;
    constexpr uint32_t samples = 3u;
    std::array<std::ifstream, 6> ranks;
    std::array<std::ofstream, 5> output_ranks;
    for (uint32_t rank = 0; rank < ranks.size(); ++rank) {
        ranks[rank].open(directory + "/rank" + std::to_string(rank) + ".bin", std::ios::binary);
        assert(ranks[rank]);
    }
    if (!output_directory.empty()) {
        for (uint32_t rank = 0; rank < output_ranks.size(); ++rank) {
            output_ranks[rank].open(output_directory + "/rank" + std::to_string(rank) + ".bin", std::ios::binary);
            assert(output_ranks[rank]);
        }
    }
    for (uint32_t sample = 0; sample < samples; ++sample) {
        Records source(ranks.size(), ExpertRecord(stride));
        for (uint32_t rank = 0; rank < ranks.size(); ++rank) {
            auto& stream = ranks[rank];
            assert(stream.read(reinterpret_cast<char*>(source[rank].data()), stride));
        }
        Records packed;
        Records reconstructed;
        assert(kimi::shards::reshard_full_expert(source, 5u, packed));
        assert(kimi::shards::reshard_full_expert(packed, 6u, reconstructed));
        assert(reconstructed == source);
        if (!output_directory.empty()) {
            for (uint32_t rank = 0; rank < output_ranks.size(); ++rank) {
                assert(output_ranks[rank].write(reinterpret_cast<const char*>(packed[rank].data()),
                                               static_cast<std::streamsize>(packed[rank].size())));
            }
        }
    }
    for (auto& rank : ranks) assert(rank.peek() == std::ifstream::traits_type::eof());
    std::puts("3/3 real experts: all six TP6 records reconstructed byte for byte after TP5");
}

}  // namespace

int main(int argc, char** argv) {
    assert(argc <= 3);
    check_geometry();
    check_down_transpose();
    check_synthetic_layer();
    if (argc >= 2) check_production_samples(argv[1], argc == 3 ? argv[2] : "");
}
