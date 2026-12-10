#pragma once

#include <charconv>
#include <cstdint>
#include <cstring>

namespace kimi {

struct ProfileSchedule {
    uint32_t every = 0;
    uint32_t since_sample = 0;
    bool done = false;

    bool due() const { return !done && since_sample + 1u == (every ? every : 4u); }

    bool advance() {
        if (done) return false;
        if (!due()) {
            ++since_sample;
            return false;
        }
        since_sample = 0;
        done = !every;
        return true;
    }
};

inline bool parse_profile_every(const char* value, uint32_t& every) {
    every = 0;
    if (!value) return true;
    const char* end = value + std::strlen(value);
    const auto parsed = std::from_chars(value, end, every);
    return parsed.ec == std::errc{} && parsed.ptr == end && every != 0;
}

}  // namespace kimi
