// Fixed TP6 weight, segmented GEMM output and owner-row gather bounds.
#include "../src/prefill_down_owner.h"
#include "../comm_v5/kimi_comm_v5.h"
#include <cassert>
#include <cstdio>

namespace od = kimi_prefill_v7::owner_down;

static void check_segments(uint32_t rows) {
    size_t base = 0;
    for (uint32_t r = 0; r < 6; ++r) {
        const uint32_t width = r < 4 ? 608 : 576;
        assert(od::cols(r) == width);
        for (uint32_t i = 0; i < width; ++i) {
            uint32_t col = od::offset(r) + i;
            assert(od::segment_index(col, 0, rows) == base + i);
            assert(od::segment_index(col, rows - 1, rows) == base + (rows - 1) * width + i);
        }
        base += rows * width;
    }
    assert(base == rows * KIMI_ROUTED_HIDDEN);
}

static void check_partition(uint32_t M, uint32_t split) {
    const uint32_t cap = (M + 5) / 6 + 1;
    const uint32_t lengths[] = {split ? split : M, split ? M - split : 0};
    uint32_t consumed[6]{};
    for (auto len : lengths) {
        uint32_t next = 0;
        for (uint32_t r = 0; r < 6; ++r) {
            const uint32_t n = kimi_comm_v5_owner_row_count(r, len, 6);
            assert(kimi_comm_v5_owner_row_begin(r, len, 6) == next);
            next += n;
            consumed[r] += n;
            assert(consumed[r] <= cap);
            assert(n * od::wire_cols <= cap * KIMI_HIDDEN);
        }
        assert(next == len);
    }
    assert(od::max_rows(lengths[0], lengths[1]) == consumed[0]);
    assert(od::all_have_rows(lengths[0], lengths[1]) == (consumed[5] != 0));
    assert(M * od::wire_cols <= M * KIMI_HIDDEN);
}

#if KIMI_PREFILL_DOWN_OWNER_ROWS_CHECK
static void check_report(bool readback_ok) {
    od::Report reduced;
    for (uint32_t r = 0; r < KIMI_TP_RANKS; ++r) {
        od::Report local;
        local.ok = r != 3 || readback_ok;
        local.counts[r][0] = 100;
        local.counts[r][1] = r == 4 ? 7 : 0;
        const auto* src = reinterpret_cast<const unsigned char*>(&local);
        auto* dst = reinterpret_cast<unsigned char*>(&reduced);
        for (size_t i = 0; i < sizeof(local); ++i) dst[i] &= src[i];
    }
    assert(reduced.ok == readback_ok);
    unsigned long long rows, mismatches;
    reduced.totals(rows, mismatches);
    assert(rows == 600 && mismatches == 7);
}
#endif

int main() {
#if KIMI_PREFILL_DOWN_OWNER_ROWS_CHECK
    check_report(false);
    check_report(true);
#endif
    static_assert(od::max_rows(512, 1023) == 257);
    static_assert(od::wire_cols * 2 == 7296);
    static_assert(od::padded_bytes == 4497408 && od::padded_bytes % 8192 == 0);
    constexpr uint8_t owner = od::router_vote(1, true);
    static_assert(od::router_vote(0, true) == 0 && od::router_vote(0, false) == 0);
    static_assert((owner & od::router_vote(1, false)) == 1);  // insufficient headroom on one peer
    static_assert((owner & 1) == 1 && (owner & od::tier_bit) != 0);  // a switch-off peer votes 0 or 1
    static_assert((owner & (KIMI_PREFILL_DOWN_OWNER_ROWS_CHECK ? 3 : 5)) == 1);  // mixed check/release
    for (uint32_t rows = 1; rows <= 684; ++rows) check_segments(rows);
    for (uint32_t m = 1; m <= 4096; ++m) {
        check_partition(m, 0);
        if (m >= 512) check_partition(m, (m / 2) & ~255u);
    }
    std::puts("PASS owner Down TP6 layouts and workspace bounds");
}
