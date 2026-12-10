#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace kimi::dspark {

struct TipRange {
    uint32_t first = 0, end = 0;

    // A skipped prefill chunk leaves a gap. A replay can rewind within the
    // resident interval but cannot recover rows already overwritten by wrapping.
    void wrote(uint32_t start, uint32_t next, uint32_t capacity) {
        if (start < first || start > end) first = start;
        if (next > capacity) first = std::max(first, next - capacity);
        end = next;
    }

    TipRange at(uint32_t tip, uint32_t window) const {
        if (tip <= first || tip > end) return {};
        return {std::max(first, tip > window ? tip - window : 0u), tip};
    }
};

struct TipDirectory {
    static constexpr unsigned slots = 4;
    struct Entry { uint64_t node = 0; TipRange rows; };
    Entry entries[slots]{};
    unsigned next = 0;

    int find(uint64_t node, uint32_t end) const {
        for (unsigned i = 0; i < slots; ++i)
            if (node && entries[i].node == node && entries[i].rows.end == end) return int(i);
        return -1;
    }

    // A matched ancestor can serve sibling branches. Fill empty slots before
    // replacing that ancestor or taking a circular victim.
    int destination(uint64_t node, TipRange rows, uint64_t previous = 0, uint64_t incoming = 0) {
        if (!node || rows.first >= rows.end) return -1;
        int old = find(node, rows.end);
        if (old >= 0) return rows.first < entries[old].rows.first ? old : -1;
        for (unsigned i = 0; i < slots; ++i)
            if (!entries[i].node) return int(i);
        for (unsigned i = 0; previous && i < slots; ++i)
            if (entries[i].node == previous && previous != incoming) return int(i);
        unsigned slot = next;
        if (entries[slot].node == incoming) slot = (slot + 1) % slots;
        next = (slot + 1) % slots;
        return int(slot);
    }
};

}  // namespace kimi::dspark
