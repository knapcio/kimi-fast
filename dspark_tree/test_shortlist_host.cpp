#include "test_shortlist_cases.h"
#include <cstdio>
#include <cstring>

namespace {
using namespace shortlist_test;

bool check(unsigned seed, unsigned pattern, unsigned ranks) {
    Lists input = inputs(seed, pattern);
    List merged = input[0];
    uint32_t min_id = UINT32_MAX;
    for (unsigned rk = 0; rk < ranks; rk++) {
        for (Entry e : input[rk]) min_id = std::min(min_id, e.id);
        if (!rk) continue;
        List next;
        for (unsigned k = 0; k < kCount; k++) next[k] = merge_at(merged.data(), input[rk].data(), k);
        merged = next;
    }
    for (unsigned k = 0; k < kCount; k++) {
        Entry* win = &input[0][0];
        for (unsigned rk = 0; rk < ranks; rk++) {
            for (Entry& e : input[rk]) {
                if (e.score > win->score || (e.score == win->score && e.id < win->id)) win = &e;
            }
        }
        Entry got = finish(merged[k], min_id);
        if (got.id != (win->id & 0xfffffu) || std::memcmp(&win->score, &got.score, sizeof(float))) {
            std::fprintf(stderr, "shortlist mismatch seed=%u pattern=%u ranks=%u slot=%u\n", seed, pattern, ranks, k);
            return false;
        }
        win->score = -1e38f;
    }
    return true;
}
}

int main() {
    for (unsigned seed = 0; seed < 8; seed++)
        for (unsigned pattern = 0; pattern < 7; pattern++)
            for (unsigned ranks = 1; ranks <= shortlist_test::kRanks; ranks++)
                if (!check(seed, pattern, ranks)) return 1;
    std::puts("shortlist host parity passed");
    return 0;
}
