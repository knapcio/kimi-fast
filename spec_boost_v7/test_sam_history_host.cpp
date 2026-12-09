// test_sam_history_host.cpp — Host-only checks of the C=1 SAM history convention (session_history.hpp and
// SamGraceConfig::history_excludes_root).
//
//   1. After prefill, C=1 commits, a shared (batched) period, a return to C=1 and more commits, the history and
//      the session SAM hold exactly the committed tokens; the older rebuild holds the pending root twice.
//   2. A history that really ends in a token equal to the root yields a query ending "..., x, x".
//   3. A run of identical tokens (five newlines) is matched at its full length.
//
// Build: make -C spec_boost_v7 test_sam_history_host                (CUDA headers from CUDA_HOME)
//        make -C spec_boost_v7 test_sam_history_host HOST_STUBS=1   (no CUDA toolkit required)
#include "session_history.hpp"

#include <cstdio>
#include <vector>

namespace {

int g_fail = 0;

#define CHECK(cond, ...)                                                   \
    do {                                                                   \
        if (!(cond)) {                                                     \
            std::printf("  [FAIL] %s:%d: ", __FILE__, __LINE__);           \
            std::printf(__VA_ARGS__);                                      \
            std::printf("\n");                                             \
            g_fail++;                                                      \
        }                                                                  \
    } while (0)

using kimi::spec_boost::SessionHistory;

SamGraceCtx* make_sam(bool excludes_root) {
    SamGraceConfig cfg = sam_grace_default_config();
    cfg.history_excludes_root = excludes_root ? 1u : 0u;
    SamGraceCtx* sam = nullptr;
    sam_grace_init(&cfg, &sam);
    return sam;
}

// A token stream with repeated spans, so suffix queries find matches.
std::vector<uint32_t> make_text(uint32_t n) {
    std::vector<uint32_t> t;
    uint64_t x = 0x9E3779B97F4A7C15ull;
    while (t.size() < n) {
        x = x * 6364136223846793005ull + 1442695040888963407ull;
        const uint32_t span = 3u + uint32_t((x >> 33) % 6u);
        const uint32_t base = 1000u + uint32_t((x >> 40) % 7u) * 10u;
        for (uint32_t k = 0u; k < span && t.size() < n; k++) t.push_back(base + k);
    }
    return t;
}

bool same_query(const SamGraceCtx* a, const SamGraceCtx* b, const uint32_t* tail, uint32_t len) {
    SamQueryResult qa{}, qb{};
    sam_grace_query(a, tail, len, &qa);
    sam_grace_query(b, tail, len, &qb);
    if (qa.num_branches != qb.num_branches || qa.best_match_len != qb.best_match_len) return false;
    for (uint32_t i = 0u; i < qa.num_branches; i++) {
        if (qa.branches[i].match_len != qb.branches[i].match_len || qa.branches[i].freq != qb.branches[i].freq ||
            qa.branches[i].chain_len != qb.branches[i].chain_len) return false;
        for (uint32_t k = 0u; k < qa.branches[i].chain_len; k++) {
            if (qa.branches[i].tokens[k] != qb.branches[i].tokens[k]) return false;
        }
    }
    return true;
}

// Drives a sequence the way the engine does; returns the committed position at the end.
uint32_t drive(SessionHistory& h, SamGraceCtx* sam, const std::vector<uint32_t>& text) {
    const uint32_t prompt = 40u;
    std::vector<uint32_t> all(text.begin(), text.begin() + prompt + 1u);  // prompt + pending root
    h.reset(sam);
    h.append(sam, text.data(), prompt);  // prefill commits the prompt
    uint32_t pos = prompt;
    const auto commit = [&](uint32_t n) {  // a C=1 step: root plus n - 1 accepted tokens, bonus is the next root
        h.append(sam, text.data() + pos, n);
        pos += n;
        all.assign(text.begin(), text.begin() + pos + 1u);
    };
    const uint32_t steps[] = {3u, 1u, 4u, 2u, 1u, 5u};
    for (uint32_t n : steps) commit(n);
    pos += 23u;  // shared steps: committed by the batched path, the C=1 history is not touched
    all.assign(text.begin(), text.begin() + pos + 1u);
    h.rebuild(sam, all, pos);  // back on the C=1 path
    for (uint32_t n : steps) commit(n);
    commit(1u);  // a one-row step
    return pos;
}

void test_history_after_switch() {
    std::printf("[1] history after prefill, commits, a shared period, a switch and more commits\n");
    const std::vector<uint32_t> text = make_text(400u);
    for (bool committed_only : {true, false}) {
        SessionHistory h(committed_only);
        SamGraceCtx* sam = make_sam(committed_only);
        const uint32_t pos = drive(h, sam, text);
        const std::vector<uint32_t> truth(text.begin(), text.begin() + pos);
        if (committed_only) {
            CHECK(h.tokens() == truth, "history (%zu tokens) is not the %u committed tokens", h.tokens().size(), pos);
            SamGraceCtx* ref = make_sam(true);
            sam_grace_ingest_session(ref, truth.data(), uint32_t(truth.size()));
            uint32_t diffs = 0u;
            for (uint32_t end = 8u; end <= pos; end++) {
                for (uint32_t len : {1u, 4u, 8u}) diffs += same_query(sam, ref, truth.data() + end - len, len) ? 0u : 1u;
            }
            CHECK(diffs == 0u, "%u session SAM queries differ from a SAM built from the committed tokens", diffs);
            sam_grace_free(ref);
        } else {
            CHECK(h.tokens().size() == truth.size() + 1u && !(h.tokens() == truth),
                  "the older rebuild should hold the pending root twice (%zu vs %zu tokens)",
                  h.tokens().size(), truth.size());
        }
        sam_grace_free(sam);
    }
}

// SAM bypass after `history` with pending root `root`: the first drafted token, or 0 without a bypass.
uint32_t bypass_first(bool excludes_root, const std::vector<uint32_t>& history, uint32_t root) {
    SamGraceCtx* sam = make_sam(excludes_root);
    SessionHistory h(excludes_root);
    h.append(sam, history.data(), uint32_t(history.size()));
    uint32_t len = 0u;
    const uint32_t* tail = h.tail(64u, &len);
    DSparkDraftTree t{};
    uint32_t bypassed = 0u;
    sam_grace_try_bypass(sam, tail, len, root, uint32_t(history.size()), 8u, 1u, &t, nullptr, nullptr, &bypassed);
    sam_grace_free(sam);
    return (bypassed && t.num_nodes >= 2u) ? t.tokens[1] : 0u;
}

std::vector<uint32_t> span(uint32_t first, uint32_t n) {
    std::vector<uint32_t> v;
    for (uint32_t i = 0u; i < n; i++) v.push_back(first + i);
    return v;
}

void test_root_equal_to_last_token() {
    std::printf("[2] history ending in the root's token: the query ends x, x\n");
    // Earlier: ctx 9 9 42 43 ...; now: ctx 9 with pending root 9, so the next token is 42.
    std::vector<uint32_t> hist = span(100u, 20u);
    for (uint32_t t : {9u, 9u, 42u, 43u, 44u, 45u, 46u, 47u}) hist.push_back(t);
    const std::vector<uint32_t> filler = span(300u, 10u);
    hist.insert(hist.end(), filler.begin(), filler.end());
    const std::vector<uint32_t> ctx = span(100u, 20u);
    hist.insert(hist.end(), ctx.begin(), ctx.end());
    hist.push_back(9u);
    const uint32_t got = bypass_first(true, hist, 9u);
    CHECK(got == 42u, "drafted %u after ..., 9, 9; want 42", got);
    const uint32_t old = bypass_first(false, hist, 9u);
    CHECK(old == 9u, "the older query (one token short) drafted %u; the check expects 9", old);
}

void test_newline_run() {
    std::printf("[3] a run of five identical tokens is matched at full length\n");
    constexpr uint32_t kNl = 13u;
    std::vector<uint32_t> hist = span(500u, 20u);
    for (uint32_t i = 0u; i < 5u; i++) hist.push_back(kNl);
    for (uint32_t t : {77u, 78u, 79u, 80u, 81u, 82u}) hist.push_back(t);
    const std::vector<uint32_t> filler = span(700u, 10u);
    hist.insert(hist.end(), filler.begin(), filler.end());
    const std::vector<uint32_t> ctx = span(500u, 20u);
    hist.insert(hist.end(), ctx.begin(), ctx.end());
    for (uint32_t i = 0u; i < 4u; i++) hist.push_back(kNl);  // the fifth newline is the pending root
    const uint32_t got = bypass_first(true, hist, kNl);
    CHECK(got == 77u, "drafted %u after five newlines; want 77", got);
    const uint32_t old = bypass_first(false, hist, kNl);
    CHECK(old == kNl, "the older query (four newlines) drafted %u; the check expects another newline", old);
}

}  // namespace

int main() {
    test_history_after_switch();
    test_root_equal_to_last_token();
    test_newline_run();
    if (g_fail) {
        std::printf("test_sam_history_host: %d check(s) FAILED\n", g_fail);
        return 1;
    }
    std::printf("test_sam_history_host: all checks passed\n");
    return 0;
}
