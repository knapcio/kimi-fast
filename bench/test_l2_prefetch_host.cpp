#include "decode_l2_prefetch.h"
#include <cassert>
#include <cstdio>
#include <vector>

using namespace kimi::decode_l2;
constexpr uint32_t mib = 1u << 20;

// Check every issued line for bounds, uniqueness, and its physical tensor address.
static void exercise(Plan plan, uint32_t cap, bool interrupt) {
    plan.configure(cap);
    std::vector<bool> seen(plan.lines);
    const auto windows = plan.windows(&plan);
    assert(bool(windows.ms.ptr) == bool(plan.lines && cap));
    assert(windows.up.ptr == windows.ms.ptr);
    uint32_t issued[2]{};
    for (unsigned phase = 0; phase < 2; ++phase) {
        for (unsigned s = 0; s < slices; ++s) {
            const auto t = plan.traversal(s, phase != 0, phase ? plan.issued[s] : 0u);
            uint32_t end = t.end;
            if (!phase && interrupt) end = std::min(end, 32u * (s % 3));
            if (phase) assert(t.cursor == plan.issued[s]);
            for (uint32_t i = t.cursor; i < end; ++i) {
                const auto line = t.line(i);
                assert(line < seen.size() && !seen[line] && plan.address(line));
                seen[line] = true;
            }
            issued[phase] += end - t.cursor;
            if (!phase) plan.issued[s] = end;
        }
    }
    const auto early = std::min({cap, 16 * mib - cap, plan.lines * 128u}) / 128u;
    if (!interrupt) assert(issued[0] == early);
    assert(issued[0] <= early && issued[1] * 128u <= cap);
    if (!interrupt || plan.lines * 128u >= 16 * mib)
        assert(issued[1] == std::min(cap / 128u, plan.lines - issued[0]));
    assert((issued[0] + issued[1]) * 128u <= 16 * mib);
    for (unsigned s = 0; s < slices; ++s) {
        const auto t = plan.traversal(s, true, plan.issued[s]);
        for (unsigned i = 0; i < t.end; ++i) assert(seen[t.line(i)]);
    }
}

static void check_votes() {
    CheckCounts votes[6]{};
    for (auto& v : votes) v = {4096, 0, 0, 1};
    const CheckReport idle(votes, 6);
    assert(idle.ok(6) && idle.compared_ranks == 0 && idle.total.step_bytes == 0);
    votes[5] = {5120, 3, 1024, 1};
    const CheckReport bad(votes, 6);
    assert(!bad.ok(6) && bad.total.mismatches == 3 && bad.total.bytes == 6 * 4096 + 1024);
    assert(bad.compared_ranks == 1 && bad.total.step_bytes == 1024);
    votes[5] = {};
    assert(!CheckReport(votes, 6).ok(6));
}

int main() {
    check_votes();
    static uint8_t q[56 * mib], kv[4 * mib], g[14 * mib];
    for (uint32_t cap : {0u, 128u, 4 * mib, 8 * mib, 12 * mib, uint32_t(KIMI_L2_PF_BYTES)}) {
        for (uint32_t raw : {56 * mib, 1536u * 7168u}) {
            for (uint32_t quarters : {2u, 3u, 4u}) {
                Plan plan{};
                plan.append({q, raw / 4u * quarters});
                if (raw != sizeof(q)) {
                    plan.append({kv, 576u * 7168u / 4u * quarters});
                    plan.append({g, uint32_t(sizeof(g) / 4u * quarters)});
                    const auto boundary = plan.spans[0].bytes / 128u;
                    assert(plan.address(boundary - 1) == q + plan.spans[0].bytes - 128u);
                    assert(plan.address(boundary) == kv);
                    assert(plan.address(boundary + plan.spans[1].bytes / 128u) == g);
                }
                exercise(plan, cap, false);
                exercise(plan, cap, true);
            }
        }
        exercise({}, cap, true);
    }
    std::puts("PASS physical spans, configured budget and early-window continuation");
}
