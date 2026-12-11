// Inputs shared by the wide-copy scorer and startup agreement.
#pragma once
#include <cstdint>
#include <cstring>

namespace kimi::spec_boost {

struct WideCopyModel {
    uint32_t levels[5] = {24, 32, 40, 48, 64};
    uint32_t bands[2] = {2048, 20 * 1024};
    uint32_t verify_us[3][2] = {{26000, 6690}, {120000, 6100}, {110000, 8570}};
    uint32_t draft_us = 5000, bypass_us = 100;
    uint32_t prior_ends[3] = {4, 24, 31};
    double long_prior[4] = {1, .6, .05, 0};
    double short_decay = 0.9798900904714711; // 0.85^(1/8)
    double prior_weight = 2, narrow_margin = 1.05;
    uint32_t reprobe_after = 8, initial_narrow_tokens = 3;

    uint32_t digest() const {
        uint32_t hash = 2166136261u;
        auto word = [&](uint32_t x) {
            for (unsigned shift = 0; shift < 32; shift += 8)
                hash = (hash ^ uint8_t(x >> shift)) * 16777619u;
        };
        auto coefficient = [&](double d) {
            uint64_t bits;
            std::memcpy(&bits, &d, sizeof(bits));
            word(uint32_t(bits));
            word(uint32_t(bits >> 32));
        };
        for (auto v : levels) word(v);
        for (auto v : bands) word(v);
        for (auto& band : verify_us) for (auto v : band) word(v);
        word(draft_us);
        word(bypass_us);
        for (auto v : prior_ends) word(v);
        for (auto v : long_prior) coefficient(v);
        coefficient(short_decay);
        coefficient(prior_weight);
        coefficient(narrow_margin);
        word(reprobe_after);
        word(initial_narrow_tokens);
        return hash;
    }
};
inline constexpr WideCopyModel wide_model{};
inline constexpr auto& wide_levels = wide_model.levels;
inline constexpr unsigned wide_levels_n = sizeof(wide_levels) / sizeof(*wide_levels);
inline constexpr double wide_draft_ms = wide_model.draft_us * .001;

}  // namespace kimi::spec_boost
