#include "kimi_pack_v6.h"

#include <cassert>
#include <cstdio>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc != 2 && argc != 3) return 2;
    std::vector<uint8_t> bytes{0xA5};
    std::string why;
    if (argc == 3 && std::string(argv[2]) == "rotated") {
        using kimi_v6::read_tp5_moe_layer;
        using kimi::MoeLayout;
        assert(!read_tp5_moe_layer(argv[1], 0u, 1u, bytes, why, MoeLayout::Compact));
        assert(why == "TP5 pack identity or layer range mismatch" && bytes.size() == 1u && bytes[0] == 0xA5);
        assert(read_tp5_moe_layer(argv[1], 0u, 1u, bytes, why, MoeLayout::Compact, true));
        assert(bytes.size() == 896u * 1035520u + kimi::moe_cs::kSignTailBytes);
        bytes.clear();
        bytes.shrink_to_fit();
        assert(read_tp5_moe_layer(argv[1], 0u, 2u, bytes, why, MoeLayout::Compact, true));
        assert(bytes.size() == 896u * 1294336u + kimi::moe_cs::kSignTailBytes);
        assert(bytes[895u * 1294336u + 6u * 3072u] == 11u);
        std::puts("Read two compact TP5 layers with different strides from one rotated rank pack");
        return 0;
    }
    const bool compact = argc == 3 && std::string(argv[2]) == "compact";
    const auto format = compact ? kimi::MoeLayout::Compact : kimi::MoeLayout::Full;
    auto read = [&](uint32_t rank, uint32_t layer) {
        return kimi_v6::read_tp5_moe_layer(argv[1], rank, layer, bytes, why, format);
    };
    if (argc == 3 && !compact) {
        assert(!read(4u, 1u) && why == argv[2]);
        assert(bytes.size() == 1u && bytes[0] == 0xA5);
        std::printf("Refused %s and preserved previous output\n", why.c_str());
        return 0;
    }

    assert(!read(3u, 1u) && why == "TP5 pack identity or layer range mismatch");
    assert(!read(4u, 3u) && why == "TP5 pack identity or layer range mismatch");
    assert(!read(5u, 1u) && why == "invalid rank or routed layer for TP5");
    assert(bytes.size() == 1u && bytes[0] == 0xA5);
    assert(read(4u, 1u) && why.empty());
    const size_t stride = compact ? 1294336u : 1315584u;
    const size_t tail = compact ? kimi::moe_cs::kSignTailBytes : 0u;
    assert(bytes.size() == 896u * stride + tail && bytes[895u * stride + 6u * 3072u] == 11u);
    std::printf("Read all 896 %s expert records from experimental TP5 rank 4, layer 1\n",
                compact ? "compact" : "full");
}
