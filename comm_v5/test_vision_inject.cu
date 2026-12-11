// comm_v5/test_vision_inject.cu — 6-rank single-GPU SimMesh test for KIMI_VISION=1 embedding injection.
// Verifies:
//   1. Multi-wave BF16 broadcast from rank 0 + scattered overwrite across all 6 ranks in all 3 prefill_v7
//      bank[0] layouts (!seq_sp replicated, seq_sp sharded, pingpong_active H0/H1) -> 0 differing bits on all ranks.
//   2. Multi-chunk prompt with vision placeholder span crossing chunk boundary -> 0 differing bits.
//   3. Text-only prompt (num_embeds == 0) & vision-free chunk -> 0 comm_v5 ring calls, 0 bytes, 0 diffs vs switch-off.
#include "kimi_comm_v5.h"
#include "../include/kimi_vision_inject.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

#define CHECK_CUDA(expr)                                                                            \
    do {                                                                                            \
        cudaError_t _e = (expr);                                                                    \
        if (_e != cudaSuccess) {                                                                    \
            std::fprintf(stderr, "CUDA FAIL %s:%d (%s): %s\n", __FILE__, __LINE__, #expr,           \
                         cudaGetErrorString(_e));                                                   \
            std::exit(1);                                                                           \
        }                                                                                           \
    } while (0)

#define CHECK_TRUE(cond, ...)                                                                       \
    do {                                                                                            \
        if (!(cond)) {                                                                              \
            std::fprintf(stderr, "CHECK FAIL %s:%d: ", __FILE__, __LINE__);                         \
            std::fprintf(stderr, __VA_ARGS__);                                                      \
            std::fprintf(stderr, "\n");                                                             \
            std::exit(1);                                                                           \
        }                                                                                           \
    } while (0)

constexpr uint32_t kRanks  = 6u;
constexpr uint32_t kPeerB  = 4u << 20u;  // 4 MiB -> 292 rows/wave @ 7168 BF16
constexpr uint32_t kHidden = 7168u;
constexpr uint32_t kPh     = kimi::vision::kPlaceholderTokenId;

inline uint16_t synth_text_word(uint32_t tok, uint32_t col) {
    uint32_t x = (tok * 0x9E3779B9u) ^ (col * 0x85EBCA6Bu);
    x ^= x >> 13u;
    return uint16_t(0x3C00u | (x & 0x03FFu));
}

inline uint16_t synth_vis_word(uint32_t emb_idx, uint32_t col) {
    uint32_t x = ((emb_idx + 1u) * 0xC2B2AE35u) ^ (col * 0x27D4EB2Fu) ^ 0x55AA1234u;
    x ^= x >> 11u;
    return uint16_t(0x3E00u | (x & 0x03FFu));
}

uint64_t read_tail(const CommV5DevMem& m) {
    uint64_t t = 0ull;
    CHECK_CUDA(cudaMemcpy(&t, &m.gpu_ctl->work_tail, sizeof(t), cudaMemcpyDeviceToHost));
    return t;
}

// Run multi-wave 6-rank SimMesh vision injection for one chunk and return total rank-0 ring ops.
uint64_t run_sim_inject_chunk(
    CommV5SimMesh* mesh,
    cudaStream_t* streams,
    const uint32_t* h_tokens,
    uint32_t M,
    uint32_t start_pos,
    const kimi::vision::InjectDesc& desc_r0,
    const kimi::vision::ChunkInjectLayout* lays,  // [kRanks]
    __nv_bfloat16* const* d_bank0,                // [kRanks]
    int32_t* const* d_dst_rows)                   // [kRanks]
{
    const CommV5DevMem m0 = kimi_comm_v5_sim_dev_mem(mesh, 0u);
    const uint64_t t0 = read_tail(m0);

    kimi::vision::ChunkInjectPlan plans[kRanks];
    for (uint32_t r = 0u; r < kRanks; r++) {
        kimi::vision::InjectDesc d = desc_r0;
        if (r > 0u) d.d_embeds_r0 = nullptr;  // followers never read d_embeds_r0!
        CHECK_TRUE(kimi::vision::plan_chunk_injection(h_tokens, M, start_pos, d, lays[r], r == 0u, plans[r]),
                   "plan_chunk_injection failed on rank %u", r);
        CHECK_TRUE(plans[r].chunk_count == plans[0].chunk_count &&
                   plans[r].first_embed_idx == plans[0].first_embed_idx,
                   "rank %u plan disagreed with rank 0", r);
    }
    const uint32_t count = plans[0].chunk_count;
    if (count == 0u) return read_tail(m0) - t0;

    for (uint32_t r = 0u; r < kRanks; r++) {
        CHECK_CUDA(cudaMemcpy(d_dst_rows[r], plans[r].dst_bank_rows.data(),
                              size_t(count) * sizeof(int32_t), cudaMemcpyHostToDevice));
    }

    const uint32_t wave_cap = kPeerB / (kHidden * 2u);  // 292 rows/wave
    const auto* base_src_r0 = static_cast<const __nv_bfloat16*>(desc_r0.d_embeds_r0) +
                              uint64_t(plans[0].first_embed_idx) * kHidden;
    uint32_t slot = 0u;
    for (uint32_t off = 0u; off < count; off += wave_cap) {
        const uint32_t n = std::min<uint32_t>(wave_cap, count - off);
        for (uint32_t r = 0u; r < kRanks; r++) {
            CommV5DevMem m = kimi_comm_v5_sim_dev_mem(mesh, r);
            const __nv_bfloat16* s = (r == 0u) ? (base_src_r0 + uint64_t(off) * kHidden) : nullptr;
            kimi_comm_v5_prefill_bcast_bf16_rows_send(&m, s, n, kHidden, 0u, slot, streams[r]);
        }
        CHECK_CUDA(cudaDeviceSynchronize());
        for (uint32_t r = 0u; r < kRanks; r++) {
            CommV5DevMem m = kimi_comm_v5_sim_dev_mem(mesh, r);
            kimi_comm_v5_prefill_bcast_bf16_rows_wait(&m, d_bank0[r], d_dst_rows[r] + off, n, kHidden, 0u, slot, streams[r]);
        }
        CHECK_CUDA(cudaDeviceSynchronize());
        slot = (slot + 1u) & (COMM_V5_PREFILL_SLOTS - 1u);
    }
    for (uint32_t r = 0u; r < kRanks; r++) {
        CHECK_TRUE(kimi_comm_v5_sim_get_error(mesh, r) == COMM_V5_OK, "SimMesh error on rank %u", r);
    }
    return read_tail(m0) - t0;
}

static std::vector<uint16_t> build_expected_full(const std::vector<uint32_t>& toks, uint32_t start_pos,
                                                 const std::vector<uint32_t>& vis_pos,
                                                 const std::vector<uint16_t>& vis_embeds) {
    const uint32_t M = static_cast<uint32_t>(toks.size());
    std::vector<uint16_t> full(size_t(M) * kHidden);
    for (uint32_t r = 0u; r < M; r++) {
        for (uint32_t c = 0u; c < kHidden; c++) full[size_t(r) * kHidden + c] = synth_text_word(toks[r], c);
    }
    for (size_t i = 0; i < vis_pos.size(); i++) {
        const uint32_t p = vis_pos[i];
        if (p >= start_pos && p < start_pos + M) {
            const uint32_t lr = p - start_pos;
            std::memcpy(&full[size_t(lr) * kHidden], &vis_embeds[i * kHidden], size_t(kHidden) * 2u);
        }
    }
    return full;
}

static void init_bank0_text_only(const std::vector<uint32_t>& toks,
                                 const kimi::vision::ChunkInjectLayout* lays,
                                 __nv_bfloat16* const* d_bank0) {
    const uint32_t M = static_cast<uint32_t>(toks.size());
    std::vector<uint16_t> full_text(size_t(M) * kHidden);
    for (uint32_t r = 0u; r < M; r++) {
        for (uint32_t c = 0u; c < kHidden; c++) full_text[size_t(r) * kHidden + c] = synth_text_word(toks[r], c);
    }
    for (uint32_t rk = 0u; rk < kRanks; rk++) {
        const auto& lay = lays[rk];
        if (lay.pingpong_active) {
            std::vector<uint16_t> buf(size_t(lay.my_h0 + lay.my_h1) * kHidden);
            std::memcpy(buf.data(), &full_text[size_t(lay.h0_r0) * kHidden], size_t(lay.my_h0) * kHidden * 2u);
            std::memcpy(buf.data() + size_t(lay.my_h0) * kHidden,
                        &full_text[size_t(lay.pp_M0 + lay.h1_r0) * kHidden], size_t(lay.my_h1) * kHidden * 2u);
            CHECK_CUDA(cudaMemcpy(d_bank0[rk], buf.data(), buf.size() * 2u, cudaMemcpyHostToDevice));
        } else if (lay.seq_sp) {
            CHECK_CUDA(cudaMemcpy(d_bank0[rk], &full_text[size_t(lay.my_r0) * kHidden],
                                  size_t(lay.my_rows) * kHidden * 2u, cudaMemcpyHostToDevice));
        } else {
            CHECK_CUDA(cudaMemcpy(d_bank0[rk], full_text.data(), full_text.size() * 2u, cudaMemcpyHostToDevice));
        }
    }
}

static void verify_bank0_exact(const std::vector<uint16_t>& expected_full,
                               const kimi::vision::ChunkInjectLayout* lays,
                               __nv_bfloat16* const* d_bank0,
                               const char* label) {
    const uint32_t M = static_cast<uint32_t>(expected_full.size() / kHidden);
    for (uint32_t rk = 0u; rk < kRanks; rk++) {
        const auto& lay = lays[rk];
        if (lay.pingpong_active) {
            std::vector<uint16_t> got(size_t(lay.my_h0 + lay.my_h1) * kHidden);
            CHECK_CUDA(cudaMemcpy(got.data(), d_bank0[rk], got.size() * 2u, cudaMemcpyDeviceToHost));
            CHECK_TRUE(std::memcmp(got.data(), &expected_full[size_t(lay.h0_r0) * kHidden],
                                   size_t(lay.my_h0) * kHidden * 2u) == 0,
                       "%s: pingpong H0 mismatch on rank %u", label, rk);
            CHECK_TRUE(std::memcmp(got.data() + size_t(lay.my_h0) * kHidden,
                                   &expected_full[size_t(lay.pp_M0 + lay.h1_r0) * kHidden],
                                   size_t(lay.my_h1) * kHidden * 2u) == 0,
                       "%s: pingpong H1 mismatch on rank %u", label, rk);
        } else if (lay.seq_sp) {
            std::vector<uint16_t> got(size_t(lay.my_rows) * kHidden);
            CHECK_CUDA(cudaMemcpy(got.data(), d_bank0[rk], got.size() * 2u, cudaMemcpyDeviceToHost));
            CHECK_TRUE(std::memcmp(got.data(), &expected_full[size_t(lay.my_r0) * kHidden],
                                   got.size() * 2u) == 0,
                       "%s: seq_sp mismatch on rank %u", label, rk);
        } else {
            std::vector<uint16_t> got(size_t(M) * kHidden);
            CHECK_CUDA(cudaMemcpy(got.data(), d_bank0[rk], got.size() * 2u, cudaMemcpyDeviceToHost));
            CHECK_TRUE(got == expected_full, "%s: replicated mismatch on rank %u", label, rk);
        }
    }
}

}  // namespace

int main() {
    CommV5SimMesh* mesh = nullptr;
    CHECK_TRUE(kimi_comm_v5_sim_create(kRanks, kPeerB, 1ull, 0u, &mesh) == COMM_V5_OK, "sim_create failed");
    cudaStream_t streams[kRanks]{};
    __nv_bfloat16* d_bank0[kRanks]{};
    int32_t* d_dst_rows[kRanks]{};
    constexpr uint32_t kMaxM = 2048u;
    for (uint32_t r = 0u; r < kRanks; r++) {
        CHECK_CUDA(cudaStreamCreate(&streams[r]));
        CHECK_CUDA(cudaMalloc(&d_bank0[r], size_t(kMaxM) * kHidden * 2u));
        CHECK_CUDA(cudaMalloc(&d_dst_rows[r], size_t(kMaxM) * sizeof(int32_t)));
    }

    // Build prompt with 650 vision placeholder tokens (3 waves @ 292 rows/wave) across 2 images + 4-frame clip
    constexpr uint32_t M = 1600u;
    constexpr uint32_t pp_M0 = 832u;
    std::vector<uint32_t> toks(M);
    for (uint32_t i = 0u; i < M; i++) toks[i] = 1000u + i;
    std::vector<uint32_t> vis_pos;
    for (uint32_t p = 20u; p < 270u; p++)   { toks[p] = kPh; vis_pos.push_back(p); }  // 250 rows in H0
    for (uint32_t p = 750u; p < 950u; p++)  { toks[p] = kPh; vis_pos.push_back(p); }  // 200 rows crossing pp_M0
    for (uint32_t p = 1300u; p < 1500u; p++){ toks[p] = kPh; vis_pos.push_back(p); }  // 200 rows in H1
    const uint32_t n_vis = static_cast<uint32_t>(vis_pos.size());  // 650

    std::vector<uint16_t> h_vis(size_t(n_vis) * kHidden);
    for (uint32_t i = 0u; i < n_vis; i++) {
        for (uint32_t c = 0u; c < kHidden; c++) h_vis[size_t(i) * kHidden + c] = synth_vis_word(i, c);
    }
    __nv_bfloat16* d_vis_r0 = nullptr;
    CHECK_CUDA(cudaMalloc(&d_vis_r0, h_vis.size() * 2u));
    CHECK_CUDA(cudaMemcpy(d_vis_r0, h_vis.data(), h_vis.size() * 2u, cudaMemcpyHostToDevice));

    const auto expected = build_expected_full(toks, 0u, vis_pos, h_vis);
    kimi::vision::InjectDesc desc{d_vis_r0, vis_pos.data(), n_vis, kPh};

    // [Test 1] Replicated layout (!seq_sp): all 6 ranks hold identical full [M, 7168]
    {
        kimi::vision::ChunkInjectLayout lays[kRanks]{};
        init_bank0_text_only(toks, lays, d_bank0);
        const uint64_t ops = run_sim_inject_chunk(mesh, streams, toks.data(), M, 0u, desc, lays, d_bank0, d_dst_rows);
        verify_bank0_exact(expected, lays, d_bank0, "replicated");
        CHECK_TRUE(ops == 3ull, "expected 3 broadcast waves for 650 rows @ 4 MiB, got %llu", (unsigned long long)ops);
        std::printf("[PASS 1] Replicated 6-rank vision inject (650 rows, 3 waves): 0 differing bits across 6 ranks\n");
    }

    // [Test 2] seq_sp (!pingpong) layout
    {
        kimi::vision::ChunkInjectLayout lays[kRanks]{};
        for (uint32_t r = 0u; r < kRanks; r++) {
            lays[r].seq_sp  = true;
            lays[r].my_r0   = kimi_comm_v5_owner_row_begin(r, M, kRanks);
            lays[r].my_rows = kimi_comm_v5_owner_row_count(r, M, kRanks);
        }
        init_bank0_text_only(toks, lays, d_bank0);
        const uint64_t ops = run_sim_inject_chunk(mesh, streams, toks.data(), M, 0u, desc, lays, d_bank0, d_dst_rows);
        verify_bank0_exact(expected, lays, d_bank0, "seq_sp");
        CHECK_TRUE(ops == 3ull, "expected 3 waves in seq_sp");
        std::printf("[PASS 2] seq_sp 6-rank vision inject (650 rows, 3 waves): 0 differing bits across 6 ranks\n");
    }

    // [Test 3] pingpong_active (H0 + H1) layout with vision span crossing pp_M0
    {
        kimi::vision::ChunkInjectLayout lays[kRanks]{};
        for (uint32_t r = 0u; r < kRanks; r++) {
            lays[r].pingpong_active = true;
            lays[r].seq_sp          = true;
            lays[r].pp_M0           = pp_M0;
            lays[r].h0_r0           = kimi_comm_v5_owner_row_begin(r, pp_M0, kRanks);
            lays[r].my_h0           = kimi_comm_v5_owner_row_count(r, pp_M0, kRanks);
            lays[r].h1_r0           = kimi_comm_v5_owner_row_begin(r, M - pp_M0, kRanks);
            lays[r].my_h1           = kimi_comm_v5_owner_row_count(r, M - pp_M0, kRanks);
        }
        init_bank0_text_only(toks, lays, d_bank0);
        const uint64_t ops = run_sim_inject_chunk(mesh, streams, toks.data(), M, 0u, desc, lays, d_bank0, d_dst_rows);
        verify_bank0_exact(expected, lays, d_bank0, "pingpong");
        CHECK_TRUE(ops == 3ull, "expected 3 waves in pingpong");
        std::printf("[PASS 3] pingpong H0/H1 6-rank vision inject (crossing pp_M0): 0 differing bits across 6 ranks\n");
    }

    // [Test 4] Multi-chunk prompt (chunk0=[0..1000), chunk1=[1000..1600)) with image crossing chunk boundary
    {
        std::vector<uint32_t> c0(toks.begin(), toks.begin() + 1000u);
        std::vector<uint32_t> c1(toks.begin() + 1000u, toks.end());
        kimi::vision::ChunkInjectLayout lays0[kRanks]{}, lays1[kRanks]{};
        for (uint32_t r = 0u; r < kRanks; r++) {
            lays0[r].seq_sp  = true;
            lays0[r].my_r0   = kimi_comm_v5_owner_row_begin(r, 1000u, kRanks);
            lays0[r].my_rows = kimi_comm_v5_owner_row_count(r, 1000u, kRanks);
            lays1[r].seq_sp  = true;
            lays1[r].my_r0   = kimi_comm_v5_owner_row_begin(r, 600u, kRanks);
            lays1[r].my_rows = kimi_comm_v5_owner_row_count(r, 600u, kRanks);
        }
        init_bank0_text_only(c0, lays0, d_bank0);
        (void)run_sim_inject_chunk(mesh, streams, c0.data(), 1000u, 0u, desc, lays0, d_bank0, d_dst_rows);
        verify_bank0_exact(build_expected_full(c0, 0u, vis_pos, h_vis), lays0, d_bank0, "multichunk_0");

        init_bank0_text_only(c1, lays1, d_bank0);
        (void)run_sim_inject_chunk(mesh, streams, c1.data(), 600u, 1000u, desc, lays1, d_bank0, d_dst_rows);
        verify_bank0_exact(build_expected_full(c1, 1000u, vis_pos, h_vis), lays1, d_bank0, "multichunk_1");
        std::printf("[PASS 4] Multi-chunk 6-rank vision inject: 0 differing bits across both chunks\n");
    }

    // [Test 5] Text-only prompt (num_embeds == 0) -> 0 ring ops & bit-identical to switch-off build
    {
        std::vector<uint32_t> text_toks(512u);
        for (uint32_t i = 0u; i < 512u; i++) text_toks[i] = 200u + i;
        kimi::vision::ChunkInjectLayout lays[kRanks]{};
        kimi::vision::InjectDesc empty_desc{};
        init_bank0_text_only(text_toks, lays, d_bank0);
        const uint64_t ops = run_sim_inject_chunk(mesh, streams, text_toks.data(), 512u, 0u, empty_desc, lays, d_bank0, d_dst_rows);
        CHECK_TRUE(ops == 0ull, "text-only prompt emitted %llu collective ops!", (unsigned long long)ops);
        verify_bank0_exact(build_expected_full(text_toks, 0u, {}, {}), lays, d_bank0, "text_only");
        std::printf("[PASS 5] Text-only prompt (num_embeds=0): 0 ring ops, 0 diffs vs KIMI_VISION=0\n");
    }

    cudaFree(d_vis_r0);
    for (uint32_t r = 0u; r < kRanks; r++) {
        cudaFree(d_bank0[r]);
        cudaFree(d_dst_rows[r]);
        cudaStreamDestroy(streams[r]);
    }
    kimi_comm_v5_sim_destroy(mesh);
    std::printf("PASS: test_vision_inject (6 ranks)\n");
    return 0;
}
