#pragma once
#include <cstdint>

#ifndef KIMI_B18_ALTO
#define KIMI_B18_ALTO 0
#endif
#ifndef KIMI_B18_FINCH
#define KIMI_B18_FINCH 0
#endif
#if KIMI_B18_ALTO && (KIMI_B18_ALTO != 1 || (defined(KIMI_L2_PF_WIDE) && !KIMI_L2_PF_WIDE))
#error "Batch ALTO requires the ALTO2 pair of windows"
#endif
#if KIMI_B18_FINCH && KIMI_B18_FINCH != 1
#error "KIMI_B18_FINCH must be 0 or 1"
#endif

namespace kimi::b18 {
constexpr uint32_t vote = (KIMI_B18_ALTO << 16u) | (KIMI_B18_FINCH << 17u);

// Selection during graph recording uses only key dimensions and engine constants.
struct Shape {
    unsigned streams, rows;
    bool graph, state, tree, greedy, prefill, profile, normal_tp6;

    bool eligible() const {
        return streams >= 2 && streams <= 16 && rows >= streams && tree && greedy &&
               !prefill && !profile && normal_tp6;
    }
    bool finch() const {
        return eligible() && graph && state && (rows == 8 || rows == 10 || rows == 12 || rows == 16);
    }
    bool alto() const {
        return finch() || (eligible() && !graph && !state && rows > 16 && rows <= 48);
    }
};

struct Tag {
    const void* stream{};
    const void* state{};
    unsigned rows{};
    bool matches(const void* s, const void* d, unsigned m) const {
        return s && d && stream == s && state == d && rows == m &&
               (m == 8 || m == 10 || m == 12 || m == 16);
    }
};
inline Tag& current() {
    static thread_local Tag tag{};
    return tag;
}
struct Scope {
    Tag previous;
    explicit Scope(Tag t) : previous(current()) { current() = t; }
    ~Scope() { current() = previous; }
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;
};
} // namespace kimi::b18
