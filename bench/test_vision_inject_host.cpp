// bench/test_vision_inject_host.cpp — Host unit test for KIMI_VISION chunk injection planner.
#include "../include/kimi_vision_inject.h"
#include "../src/vision_memory.h"

constexpr uint64_t mixed_free[] = {57, 65, 71, 68, 71, 60};
constexpr uint64_t missing_free[] = {0, 0};
static_assert(kimi::vision::preferred_rank(mixed_free, 6) == 2);
static_assert(kimi::vision::preferred_rank(mixed_free, 1) == 0);
static_assert(kimi::vision::preferred_rank(missing_free, 2) == UINT32_MAX);

static_assert(kimi::vision::fit_reservation(5, 116, 121, 106, 5, true) == 5);
static_assert(kimi::vision::fit_reservation(6, 116, 121, 106, 5, true) == 0);
static_assert(kimi::vision::fit_reservation(5, 116, 121, 106, 5, false) == 0);
static_assert(kimi::vision::fit_reservation(5, 116, 111, 106, 5, false) == 5);

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

#define CHECK(cond, ...)                                                                        \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);                           \
            std::fprintf(stderr, __VA_ARGS__);                                                  \
            std::fprintf(stderr, "\n");                                                         \
            std::exit(1);                                                                       \
        }                                                                                       \
    } while (0)

uint32_t owner_rows(uint32_t rank, uint32_t total, uint32_t ranks) {
    return (total / ranks) + ((rank < (total % ranks)) ? 1u : 0u);
}
uint32_t owner_begin(uint32_t rank, uint32_t total, uint32_t ranks) {
    const uint32_t q = total / ranks;
    const uint32_t rem = total % ranks;
    return rank * q + (rank < rem ? rank : rem);
}

void test_text_only_noop() {
    std::vector<uint32_t> toks(128u, 42u);
    kimi::vision::InjectDesc desc{};
    kimi::vision::ChunkInjectLayout lay{};
    kimi::vision::ChunkInjectPlan plan{};
    CHECK(kimi::vision::plan_chunk_injection(toks.data(), 128u, 0u, desc, lay, true, plan), "text-only ok");
    CHECK(plan.chunk_count == 0u && plan.dst_bank_rows.empty(), "text-only must plan 0 rows");
}

// The 700x1400 capture has 25x50 merged rows and a 7-token text tail at 1280.
void test_captured_prefill_tail() {
    constexpr uint32_t tail = 1280, rows = 1287 - tail;
    kimi::vision::InjectDesc text{};
    std::vector<uint32_t> positions(25 * 50);
    kimi::vision::InjectDesc image{nullptr, positions.data(), uint32_t(positions.size())};
    // The path must agree for every possible placement of the image before that tail.
    for (uint32_t begin = 0; begin + positions.size() <= tail; ++begin) {
        for (uint32_t i = 0; i < positions.size(); ++i) positions[i] = begin + i;
        CHECK(kimi::vision::chunk_needs_injection(image, begin, rows), "short image chunk needs v7");
        CHECK(!kimi::vision::chunk_needs_injection(image, begin, 0), "empty chunk");
        CHECK(kimi::vision::chunk_needs_injection(image, tail, rows) ==
              kimi::vision::chunk_needs_injection(text, tail, rows), "text tail must use text dispatch");
    }
    positions.back() = tail;
    CHECK(kimi::vision::chunk_needs_injection(image, tail, rows), "image at first row of tail");
    CHECK(!kimi::vision::chunk_needs_injection(image, tail + 1, rows - 1), "tail after image");
}

void test_three_layouts_exact_partition() {
    constexpr uint32_t kRanks = 6u;
    constexpr uint32_t M = 3820u;
    constexpr uint32_t pp_M0 = 1920u;
    constexpr uint32_t kPh = kimi::vision::kPlaceholderTokenId;

    // Prompt with 2 images + 1 4-frame clip (total 350 placeholder tokens spread across H0 & H1)
    std::vector<uint32_t> toks(M, 100u);
    std::vector<uint32_t> pos;
    for (uint32_t p = 10u; p < 110u; p++) { toks[p] = kPh; pos.push_back(p); }          // image 0 in H0
    for (uint32_t p = 1870u; p < 1970u; p++) { toks[p] = kPh; pos.push_back(p); }       // image 1 crosses pp_M0
    for (uint32_t p = 3500u; p < 3650u; p++) { toks[p] = kPh; pos.push_back(p); }       // 4-frame clip in H1

    int dummy_embed = 0;
    kimi::vision::InjectDesc desc{};
    desc.d_embeds_r0    = &dummy_embed;
    desc.h_positions    = pos.data();
    desc.num_embeds     = static_cast<uint32_t>(pos.size());
    desc.placeholder_id = kPh;

    // 1) Replicated (!seq_sp)
    {
        kimi::vision::ChunkInjectLayout lay{};
        kimi::vision::ChunkInjectPlan plan{};
        CHECK(kimi::vision::plan_chunk_injection(toks.data(), M, 0u, desc, lay, true, plan), "repl plan");
        CHECK(plan.first_embed_idx == 0u && plan.chunk_count == pos.size(), "repl count");
        for (size_t i = 0; i < pos.size(); i++) {
            CHECK(plan.dst_bank_rows[i] == int32_t(pos[i]), "repl dst_row mismatch");
        }
    }

    // 2) seq_sp (!pingpong): every placeholder assigned to exactly 1 rank
    {
        std::vector<int> hits(pos.size(), 0);
        for (uint32_t r = 0u; r < kRanks; r++) {
            kimi::vision::ChunkInjectLayout lay{};
            lay.seq_sp  = true;
            lay.my_r0   = owner_begin(r, M, kRanks);
            lay.my_rows = owner_rows(r, M, kRanks);
            kimi::vision::ChunkInjectPlan plan{};
            kimi::vision::InjectDesc rdesc = desc;
            if (r > 0u) rdesc.d_embeds_r0 = nullptr;  // followers do not hold d_embeds_r0!
            CHECK(kimi::vision::plan_chunk_injection(toks.data(), M, 0u, rdesc, lay, r == 0u, plan), "sp plan r%u", r);
            CHECK(plan.chunk_count == pos.size(), "sp count");
            for (size_t i = 0; i < pos.size(); i++) {
                if (plan.dst_bank_rows[i] >= 0) {
                    CHECK(uint32_t(plan.dst_bank_rows[i]) < lay.my_rows, "sp row bounds");
                    CHECK(lay.my_r0 + uint32_t(plan.dst_bank_rows[i]) == pos[i], "sp inverse map");
                    hits[i]++;
                }
            }
        }
        for (size_t i = 0; i < hits.size(); i++) CHECK(hits[i] == 1, "sp hit[%zu]=%d", i, hits[i]);
    }

    // 3) pingpong_active (H0 + H1): every placeholder assigned to exactly 1 rank in [0..my_h0+my_h1)
    {
        std::vector<int> hits(pos.size(), 0);
        for (uint32_t r = 0u; r < kRanks; r++) {
            kimi::vision::ChunkInjectLayout lay{};
            lay.pingpong_active = true;
            lay.seq_sp          = true;
            lay.pp_M0           = pp_M0;
            lay.h0_r0           = owner_begin(r, pp_M0, kRanks);
            lay.my_h0           = owner_rows(r, pp_M0, kRanks);
            lay.h1_r0           = owner_begin(r, M - pp_M0, kRanks);
            lay.my_h1           = owner_rows(r, M - pp_M0, kRanks);
            kimi::vision::ChunkInjectPlan plan{};
            kimi::vision::InjectDesc rdesc = desc;
            if (r > 0u) rdesc.d_embeds_r0 = nullptr;
            CHECK(kimi::vision::plan_chunk_injection(toks.data(), M, 0u, rdesc, lay, r == 0u, plan), "pp plan r%u", r);
            for (size_t i = 0; i < pos.size(); i++) {
                const int32_t br = plan.dst_bank_rows[i];
                if (br >= 0) {
                    const uint32_t gpos = (uint32_t(br) < lay.my_h0)
                        ? (lay.h0_r0 + uint32_t(br))
                        : (pp_M0 + lay.h1_r0 + (uint32_t(br) - lay.my_h0));
                    CHECK(gpos == pos[i], "pp inverse map r%u i=%zu", r, i);
                    hits[i]++;
                }
            }
        }
        for (size_t i = 0; i < hits.size(); i++) CHECK(hits[i] == 1, "pp hit[%zu]=%d", i, hits[i]);
    }
}

void test_multichunk_and_validation() {
    constexpr uint32_t kPh = kimi::vision::kPlaceholderTokenId;
    int dummy_embed = 0;
#if KIMI_VISION
    const uint32_t prompt[] = {7, kPh, 9, kPh};
    uint32_t positions[] = {0, 0, UINT32_MAX};
    CHECK(kimi::vision::collect_positions(prompt, 4, positions, 2), "ordered media positions");
    CHECK(positions[0] == 1 && positions[1] == 3, "absolute positions");
    CHECK(!kimi::vision::collect_positions(prompt, 4, positions, 1), "excess media tokens");
    CHECK(!kimi::vision::collect_positions(prompt, 4, positions, 3), "missing media token");
    CHECK(positions[2] == UINT32_MAX, "position canary overwritten");
#endif

    // Prompt of 6000 tokens split at 3820: image spans [3700..3999] across chunk boundary, text-only chunk [4500..5999]
    std::vector<uint32_t> full_toks(6000u, 7u);
    std::vector<uint32_t> pos;
    for (uint32_t p = 3700u; p < 4000u; p++) { full_toks[p] = kPh; pos.push_back(p); }
    kimi::vision::InjectDesc desc{&dummy_embed, pos.data(), uint32_t(pos.size()), kPh};
    kimi::vision::ChunkInjectLayout lay{};
    kimi::vision::ChunkInjectPlan p0{}, p1{}, p2{};

    CHECK(kimi::vision::plan_chunk_injection(full_toks.data(), 3820u, 0u, desc, lay, true, p0), "chunk 0");
    CHECK(p0.first_embed_idx == 0u && p0.chunk_count == 120u, "chunk 0 count=%u", p0.chunk_count);
    CHECK(kimi::vision::plan_chunk_injection(full_toks.data() + 3820u, 680u, 3820u, desc, lay, true, p1), "chunk 1");
    CHECK(p1.first_embed_idx == 120u && p1.chunk_count == 180u, "chunk 1 count=%u", p1.chunk_count);
    CHECK(p1.dst_bank_rows[0] == 0 && p1.dst_bank_rows[179] == 179, "chunk 1 local offsets");
    CHECK(kimi::vision::plan_chunk_injection(full_toks.data() + 4500u, 1500u, 4500u, desc, lay, true, p2), "chunk 2");
    CHECK(p2.chunk_count == 0u, "text-only trailing chunk must plan 0 rows");

    // Validation rejections: unsorted positions, wrong token ID at placeholder position, null d_embeds_r0 on rank 0
    uint32_t bad_pos[2] = {10u, 10u};
    kimi::vision::InjectDesc bad1{&dummy_embed, bad_pos, 2u, kPh};
    CHECK(!kimi::vision::plan_chunk_injection(full_toks.data(), 100u, 0u, bad1, lay, true, p0), "must reject duplicate pos");

    uint32_t mismatch_pos[1] = {5u};  // token is 7, not 163605
    kimi::vision::InjectDesc bad2{&dummy_embed, mismatch_pos, 1u, kPh};
    CHECK(!kimi::vision::plan_chunk_injection(full_toks.data(), 100u, 0u, bad2, lay, true, p0), "must reject wrong token id");

    kimi::vision::InjectDesc bad3{nullptr, pos.data(), uint32_t(pos.size()), kPh};
    CHECK(!kimi::vision::plan_chunk_injection(full_toks.data(), 3820u, 0u, bad3, lay, true, p0), "must reject null r0 embeds");

    // Scan fallback when h_positions == nullptr at start_pos == 0
    std::vector<uint32_t> small(64u, 9u);
    small[3] = kPh; small[17] = kPh; small[63] = kPh;
    kimi::vision::InjectDesc scan_d{&dummy_embed, nullptr, 3u, kPh};
    CHECK(kimi::vision::plan_chunk_injection(small.data(), 64u, 0u, scan_d, lay, true, p0), "scan fallback");
    CHECK(p0.chunk_count == 3u && p0.dst_bank_rows[0] == 3 && p0.dst_bank_rows[1] == 17 && p0.dst_bank_rows[2] == 63,
          "scan positions");
}

}  // namespace

int main() {
    test_text_only_noop();
    test_captured_prefill_tail();
    test_three_layouts_exact_partition();
    test_multichunk_and_validation();
    std::printf("PASS: test_vision_inject_host\n");
    return 0;
}
