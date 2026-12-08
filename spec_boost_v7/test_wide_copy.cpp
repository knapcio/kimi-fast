#include "copy_index.hpp"
#include "kimi_spec_boost_v7.h"
#include <algorithm>
#include <array>
#include <cstdio>
#include <numeric>

static bool check_copy_sources() {
    std::vector<uint32_t> source(96);
    std::iota(source.begin(), source.end(), 100u);
    auto history = source;
    history.push_back(9999);
    history.insert(history.end(), source.begin(), source.begin() + 8);
    kimi::spec_boost::CopyIndex index;
    uint32_t offset = 0;
    SamGraceCtx* sam = nullptr;
    if (sam_grace_init(nullptr, &sam) != KIMI_FAST_OK) return false;
    bool ok = true;
    for (bool corpus : {false, true}) {
        sam_grace_reset_session(sam);
        auto ingest = corpus ? sam_grace_ingest_corpus : sam_grace_ingest_session;
        ok &= ingest(sam, source.data(), source.size()) == KIMI_FAST_OK;
        for (uint32_t rows : {16u, 17u, 24u, 32u, 48u, 64u, 65u}) {
            std::array<uint32_t, 65> copy;
            copy.fill(UINT32_MAX);
            auto count = sam_grace_wide_copy(sam, history.data(), history.size(), copy.data() + 1, rows - 1, !corpus);
            auto n = index.propose(history, rows, offset);
            auto expected = rows > 16 ? std::min(rows, 64u) : 0u;
            ok &= n == expected && count == (expected ? expected - 1 : 0);
            ok &= copy.front() == UINT32_MAX && copy[count + 1] == UINT32_MAX;
            if (n) ok &= offset == 8 && std::equal(copy.begin() + 1, copy.begin() + 1 + count,
                                                   history.begin() + offset);
        }
    }
    history.push_back(999999);
    uint32_t copy[63]{};
    ok &= index.propose(history, 64, offset) == 0;
    ok &= sam_grace_wide_copy(sam, history.data(), history.size(), copy, 63, 1) == 0;
    kimi::spec_boost::CopyIndex repeat_index;
    const std::vector<uint32_t> repeated(100, 7);
    ok &= repeat_index.propose(repeated, 64, offset) == 64;
    // Adding the bucket modulus to a token preserves the low hash bits but changes the suffix.
    history = source;
    for (uint32_t j = 0; j < 8; ++j) history.push_back(source[j] + 2048);
    kimi::spec_boost::CopyIndex collision;
    ok &= !collision.propose(history, 64, offset);
    sam_grace_free(sam);
    return ok;
}

// A 513-token engine still has a 2048-token physical KV floor. Copies must stop
// at the advertised context, not at the physical capacity.
static bool check_logical_cap() {
    using kimi::spec_boost::copy_row_limit;
    constexpr uint32_t page = 256, dense = 2048, open = UINT32_MAX;
    const uint32_t physical = 2048, logical = std::min(physical, 513u);
    bool ok = copy_row_limit(512, logical, 64, page, dense, open) == 1;
    ok &= copy_row_limit(513, logical, 64, page, dense, open) == 0;
    ok &= copy_row_limit(448, logical, 64, page, dense, open) == 64;
    ok &= copy_row_limit(560, 600, 64, page, dense, open) == 40;
    ok &= copy_row_limit(560, physical, 64, page, dense, open) == 64;
    ok &= copy_row_limit(250, 4096, 64, page, dense, open) == 6;
    ok &= copy_row_limit(2040, 4096, 64, page, dense, open) == 8;
    ok &= copy_row_limit(100, 4096, 64, page, dense, 20) == 20;
    ok &= copy_row_limit(100, 4096, 64, page, dense, 0) == 0;
    return ok;
}

// TP ranks decide SAM bypass locally. A corpus present on one rank only must
// not change a session-only query.
static bool check_session_only() {
    std::vector<uint32_t> corpus(96);
    std::iota(corpus.begin(), corpus.end(), 500u);
    SamGraceCtx* sam = nullptr;
    if (sam_grace_init(nullptr, &sam) != KIMI_FAST_OK) return false;
    bool ok = sam_grace_ingest_corpus(sam, corpus.data(), corpus.size()) == KIMI_FAST_OK;
    SamQueryResult with{}, without{};
    ok &= sam_grace_query(sam, corpus.data(), 12, &with) == KIMI_FAST_OK && with.num_branches > 0;
    sam_grace_set_session_only(sam, 1);
    ok &= sam_grace_query(sam, corpus.data(), 12, &without) == KIMI_FAST_OK && without.num_branches == 0;
    sam_grace_free(sam);
    return ok;
}

int main() {
    if (!check_copy_sources()) {
        std::fputs("Wide copy proposal mismatch\n", stderr);
        return 1;
    }
    if (!check_logical_cap()) {
        std::fputs("Wide copy exceeded the logical context\n", stderr);
        return 1;
    }
    if (!check_session_only()) {
        std::fputs("Session-only SAM consulted the corpus\n", stderr);
        return 1;
    }
    std::puts("Wide CopyIndex and SAM bounds passed");
}
