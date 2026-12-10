#include "router_rows.h"
#include <algorithm>
#include <cassert>
#include <cstdio>

static void check_slice(unsigned total, unsigned split, unsigned first, unsigned rows) {
    auto layout = kimi_comm_v5::router_row_layout(6, total, split, first, rows);
    unsigned next[6]{};
    for (unsigned j = 0; j < rows; ++j) {
        const unsigned row = first + j;
        const unsigned region = row < split ? split : total - split;
        const unsigned local = row < split ? row : row - split;
        unsigned end = 0;
        for (unsigned r = 0; r < 6; ++r) {
            unsigned begin = end;
            end += region / 6 + (r < region % 6);
            int expected = local >= begin && local < end ? int(next[r]++) : -1;
            assert(kimi_comm_v5::router_packed_row(layout.region[r], j) == expected);
        }
    }
    for (unsigned r = 0; r < 6; ++r)
        assert(next[r] == layout.region[r][0].count + layout.region[r][1].count);
}

int main() {
    CommV5DownRouterDesc desc{};
    for (unsigned k = 0; k <= COMM_V5_ROUTER_TOP_K + 1; ++k) {
        desc.top_k = k;
        assert(kimi_comm_v5::compact_router_width_supported(desc) == (k == 0 || k == 16));
    }
    for (unsigned n = 1; n <= 24; ++n)
        for (unsigned split = 1; split <= n; ++split)
            for (unsigned first = 0; first < n; ++first)
                for (unsigned rows = 1; rows <= n - first; ++rows)
                    check_slice(n, split, first, rows);
    for (unsigned n : {2048u, 2049u, 4095u, 4096u})
        for (unsigned split : {n, (n / 2) & ~255u})
            for (unsigned first = 0; first < n; first += 2048)
                check_slice(n, split, first, std::min(n - first, 2048u));
    std::puts("router row slices passed");
}
