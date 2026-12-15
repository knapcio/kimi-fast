#pragma once
#include <cstdint>
#include <cstdio>
#include <vector>

#ifndef KIMI_TM18
#define KIMI_TM18 0
#endif
static_assert(KIMI_TM18 == 0 || KIMI_TM18 == 1, "KIMI_TM18 must be 0 or 1");
#if KIMI_TM18 && (!KIMI_PREFILL_ONE_PASS || KIMI_TURBO_PREFILL_DYNK)
#error "TM18 needs the stock prefill_v7 one-pass path without DynK or decode suffixes"
#endif
#if KIMI_TM18 && KIMI_PREFILL_ONE_PASS_FORCE_REDO > 1
#error "TM18 validation requires replaying every candidate"
#endif

namespace kimi::tm18 {
constexpr uint32_t vote(bool turbo) { return KIMI_TM18 && turbo ? 1u << 24u : 0u; }

// Keep cold prefixes, partial tips, sliced concurrent runs and long prompts on
// the old plan. All admitted runs fit the ordinary (non-superchunk) workspace.
constexpr bool candidate(unsigned start, unsigned hit, unsigned end, unsigned cap) {
    return start == hit && start >= 2048u && !(start & 255u) && end > start &&
           end - start > 256u && end - start <= 1536u && end - start <= cap;
}

// An absent trace is all zero. Reject it, uncertified weights, a clipped
// pre-WHT FP8 input, or a clipped post-WHT Down on *any* routed layer.
constexpr bool certified(const uint32_t* t) {
    return t[0] == 1u && t[1] == 1u && t[2] == 1u && t[3] == 1u;
}

struct Stats {
    unsigned long long planned{}, admitted{}, clean{}, redo{}, committed{}, checked{}, bytes{};
    bool clean_vote{};
    void report(unsigned rank) const {
        std::fprintf(stderr, "[tm18 r%u] planned=%llu admitted=%llu clean=%llu redo=%llu "
                     "committed=%llu checked=%llu bytes=%llu\n",
                     rank, planned, admitted, clean, redo, committed, checked, bytes);
    }
};

#if KIMI_TM18 && KIMI_PREFILL_ONE_PASS_FORCE_REDO == 1
// A single C1 validation run. Snapshots stay in RAM and cannot be published.
struct Probe {
    struct Frame {
        uint32_t begin{}, end{};
        std::vector<uint8_t> data;
    };
    std::vector<Frame> frames;
    unsigned next{}, token{};
    bool active() const { return next < frames.size(); }
};
#endif
}  // namespace kimi::tm18
