#pragma once

#include <algorithm>
#include <cstdint>

namespace kimi::prefix {

// Immutable per-acquire metadata, also sent over the mesh control channel.
// Half-open spans contain only injected rows; the media delimiters are ordinary tokens.
struct ImageSpan {
    uint32_t begin, end;
    uint64_t hash[2];
    bool operator==(const ImageSpan& o) const {
        return begin == o.begin && end == o.end && hash[0] == o.hash[0] && hash[1] == o.hash[1];
    }
};

struct Images {
    static constexpr uint32_t capacity = 8;
    uint32_t count{};
    uint64_t pack_checksum{};
    ImageSpan spans[capacity]{};
};

inline bool valid_boundary(const Images* images, uint32_t end) {
    if (images) for (uint32_t i = 0; i < images->count; ++i) {
        const auto& s = images->spans[i];
        if (s.begin < end && end < s.end) return false;
    }
    return true;
}

struct ImageRange {
    const ImageSpan* first{};
    uint32_t count{};
    uint64_t pack{};
    ImageRange(const Images* images, uint32_t begin, uint32_t end) {
        if (!images) return;
        for (uint32_t i = 0; i < images->count; ++i) {
            const auto& s = images->spans[i];
            if (s.begin >= end) break;
            if (s.end <= begin) continue;
            if (!count) first = &s;
            ++count;
            pack = images->pack_checksum;
        }
    }
    bool operator==(const ImageRange& o) const {
        return count == o.count && pack == o.pack && (!count || std::equal(first, first + count, o.first));
    }
};

inline uint64_t mix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

// Preserve the original text-only token loop. At the first injected row of each
// intersecting image in this page, feed the span, tensor digest and loaded pack.
inline void mix_page(const uint32_t* tokens, uint32_t begin, uint32_t len, ImageRange images,
                     uint64_t& lo, uint64_t& hi) {
    auto feed = [&](uint64_t word) {
        lo = mix64(lo ^ word);
        hi = mix64(hi ^ (word * 0x9E3779B97F4A7C15ull));
    };
    uint32_t pos = 0;
    auto tokens_until = [&](uint32_t end) {
        for (; pos < end; ++pos) feed(uint64_t(tokens[pos]) + (uint64_t(pos) << 32));
    };
    for (uint32_t i = 0; i < images.count; ++i) {
        const auto& span = images.first[i];
        tokens_until(std::max(begin, span.begin) - begin);
        feed(0x4b494d49494d4731ull); // KIMIIMG1
        feed(uint64_t(span.begin) << 32 | span.end);
        feed(span.hash[0]);
        feed(span.hash[1]);
        feed(images.pack);
    }
    tokens_until(len);
}
} // namespace kimi::prefix
