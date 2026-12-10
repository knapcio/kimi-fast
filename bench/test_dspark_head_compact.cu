// bench/test_dspark_head_compact.cu — TP6 DSpark head compaction on a real rank pack (GB10 sm_121a).
//
// Replays the engine's TP6 boot order for the DSpark drafter on rank{R}.kimi (EngineInit::compact_dspark_head and
// release_dspark_mxfp8_layers call the same library functions in the same order):
//   1. reference: a draft context on the pack tensors (full w_fc, TP6-sharded fc with a mock allgather, draft-only
//      W6A8 layers) drafts C=1 trees from real embedding-row taps (chunked ingest, single pass, graph replay),
//   2. LoadedDSpark::compact_head moves this rank's w_fc / s_fc rows and the other head tensors into one arena
//      (checked byte for byte against the pack), then pack_v6_release_dspark_slabs releases the head slabs,
//   3. a context on the compacted head (fc_rows_sliced) is initialized, the layer slabs are released, and the
//      same drafts must be bit-identical to step 1. The released VAs must read back as zeros (zero page).
// Reports the released SEC_DSPARK bytes, the MemAvailable delta and the median C=1 draft step (one new tap, eager,
// CUDA-event total) before / after (reported, not asserted). Exit code is non-zero on any parity or release failure.
// With KIMI_DSPARK_FC_W6A8 the compacted w_fc / s_fc are the W6 requantization of the pack rows: step 1 then drafts
// on a W6 copy of those rows made here (launch_dspark_quant_w6) and step 2 compares the arena with that copy.
//
// Usage: test_dspark_head_compact --pack-dir <dir with rank{R}.kimi> --rank R
#include "kimi_pack_bridge.h"
#include "kimi_dspark_tree.h"
#if KIMI_DSPARK_FC_W6A8
#include "dspark_kernels.cuh"
#endif

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {

int g_fail = 0;

void check(bool ok, const char* what, const char* detail) {
    std::printf("  [%s] %s %s\n", ok ? "PASS" : "FAIL", what, detail);
    if (!ok) g_fail++;
}

double mem_available_mib() {
    std::ifstream f("/proc/meminfo");
    std::string k, unit;
    uint64_t v = 0;
    while (f >> k >> v >> unit) {
        if (k == "MemAvailable:") return double(v) / 1024.0;
    }
    return 0.0;
}

// Mock TP6 column all-gather: this rank's columns land at their offset, the other ranks' columns are zero.
uint32_t g_fc_off = 0u;
int mock_fc_allgather(void*, const __nv_bfloat16* local_in, uint32_t local_cols, __nv_bfloat16* full_out,
                      uint32_t rows, cudaStream_t st) {
    if (cudaMemsetAsync(full_out, 0, size_t(rows) * DSPARK_HIDDEN * 2u, st) != cudaSuccess) return -1;
    return cudaMemcpy2DAsync(full_out + g_fc_off, DSPARK_HIDDEN * 2u, local_in, local_cols * 2u, local_cols * 2u,
                             rows, cudaMemcpyDeviceToDevice, st) == cudaSuccess ? 0 : -1;
}

bool same_bytes(const void* a, const void* b, size_t n) {
    constexpr size_t kChunk = 64ull << 20;
    std::vector<uint8_t> ha(std::min(n, kChunk)), hb(std::min(n, kChunk));
    for (size_t o = 0; o < n; o += kChunk) {
        const size_t len = std::min(kChunk, n - o);
        if (cudaMemcpy(ha.data(), static_cast<const uint8_t*>(a) + o, len, cudaMemcpyDefault) != cudaSuccess ||
            cudaMemcpy(hb.data(), static_cast<const uint8_t*>(b) + o, len, cudaMemcpyDefault) != cudaSuccess ||
            std::memcmp(ha.data(), hb.data(), len) != 0) {
            return false;
        }
    }
    return true;
}

bool all_zero(const void* p, size_t n) {
    std::vector<uint8_t> h(n);
    return cudaMemcpy(h.data(), p, n, cudaMemcpyDefault) == cudaSuccess &&
           std::all_of(h.begin(), h.end(), [](uint8_t x) { return x == 0u; });
}

// C=1 drafts: 70 taps (chunked ingest), then 3 / 9 / 1 / 5 / 2 taps (single pass), eager and graph replay.
bool draft_trees(DSparkTreeCtx* ctx, const __nv_bfloat16* embed, cudaStream_t st, std::vector<DSparkDraftTree>& out) {
    const uint32_t taps[] = {70u, 3u, 9u, 1u, 5u, 2u};
    uint32_t pos = 0u;
    out.assign(6, DSparkDraftTree{});
    for (uint32_t i = 0; i < 6u; i++) {
        const __nv_bfloat16* ptrs[DSPARK_NUM_TAPS];
        for (uint32_t t = 0; t < DSPARK_NUM_TAPS; t++) {
            ptrs[t] = embed + (uint64_t(1000u + 977u * t) + pos) * DSPARK_HIDDEN;
        }
        pos += taps[i];
        auto cfg = dspark_tree_default_config();
        if (dspark_tree_draft_step_5ptrs(ctx, ptrs, taps[i], pos, 700u + i, &cfg, nullptr, &out[i], nullptr,
                                         (i & 1u) ? st : nullptr) != KIMI_FAST_OK ||
            cudaDeviceSynchronize() != cudaSuccess) {
            return false;
        }
    }
    return true;
}

// Median CUDA-event total of a C=1 draft step with one new tap (eager), after the parity drafts.
double median_step_us(DSparkTreeCtx* ctx, const __nv_bfloat16* embed) {
    std::vector<double> t;
    auto cfg = dspark_tree_default_config();
    for (uint32_t i = 0; i < 60u; i++) {
        const __nv_bfloat16* ptrs[DSPARK_NUM_TAPS];
        for (uint32_t k = 0; k < DSPARK_NUM_TAPS; k++) ptrs[k] = embed + uint64_t(3000u + 50u * k + i) * DSPARK_HIDDEN;
        DSparkDraftTree tree{};
        DSparkStepTiming tm{};
        if (dspark_tree_draft_step_5ptrs(ctx, ptrs, 1u, 91u + i, 900u + i, &cfg, nullptr, &tree, &tm, nullptr) !=
            KIMI_FAST_OK) {
            return -1.0;
        }
        if (i >= 10u) t.push_back(tm.total_us);
    }
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
}

}  // namespace

int main(int argc, char** argv) {
    std::string dir;
    uint32_t rank = 2u;
    for (int i = 1; i < argc; i++) {
        if (!std::strcmp(argv[i], "--pack-dir") && i + 1 < argc) dir = argv[++i];
        else if (!std::strcmp(argv[i], "--rank") && i + 1 < argc) rank = uint32_t(std::atoi(argv[++i]));
        else dir.clear(), i = argc;
    }
    if (dir.empty() || rank > 5u) {
        std::fprintf(stderr, "usage: %s --pack-dir DIR --rank R\n", argv[0]);
        return 2;
    }
    if (cudaFree(nullptr) != cudaSuccess) return 2;
    kimi::PackV6OwnedHandle* pack = nullptr;
    std::vector<kimi::LoadedLayer> layers;
    kimi::HostNumaBuf embed;
    uint8_t *w_lm = nullptr, *s_lm = nullptr;
    __nv_bfloat16 *fnorm = nullptr, *rnorm = nullptr, *rproj = nullptr;
    kimi::LoadedDSpark ds;
    if (!kimi::try_load_pack_v6_bridge(dir, rank, 6u, KIMI_NUM_LAYERS, true, &pack, layers, embed, &w_lm, &s_lm,
                                       &fnorm, &rnorm, &rproj, ds) || !ds.loaded) {
        std::fprintf(stderr, "pack load with DSpark failed (%s rank %u)\n", dir.c_str(), rank);
        return 2;
    }
    std::printf("=== test_dspark_head_compact: rank%u.kimi ===\n", rank);
    const uint32_t row0 = (rank < 2u) ? rank * 1216u : 2432u + (rank - 2u) * 1184u;
    const uint32_t rows = (rank < 2u) ? 1216u : 1184u;
    g_fc_off = row0;
    const uint32_t vocab_off = (rank < 4u) ? rank * 27312u : 4u * 27312u + (rank - 4u) * 27296u;
    const uint32_t vocab_cnt = (rank < 4u) ? 27312u : 27296u;
    const auto* emb = static_cast<const __nv_bfloat16*>(embed.ptr);
    cudaStream_t st = nullptr;
    if (cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) != cudaSuccess) return 2;
    auto make_ref = [&](DSparkWeightsRef& w) {
        kimi::dspark::fill_weights_from_loaded(ds, emb, w_lm, s_lm, vocab_off, vocab_cnt, w);
        w.fc_out_offset = row0;
        w.fc_out_count = rows;
        w.fc_allgather_fn = &mock_fc_allgather;
        w.draft_w6a8_layers = 1u;
    };
#if KIMI_DSPARK_FC_W6A8
    // The W6 rows every rank derives from the pack's MXFP8 rows (what compact_head stores).
    uint8_t *w6_rows = nullptr, *s6_rows = nullptr;
    uint32_t* d_bad = nullptr;
    uint32_t h_bad = 1u;
    const bool w6_ok =
        cudaMalloc(reinterpret_cast<void**>(&w6_rows), uint64_t(rows) * DSPARK_TAP_CONCAT / 4u * 3u) == cudaSuccess &&
        cudaMalloc(reinterpret_cast<void**>(&s6_rows), uint64_t(rows) * (DSPARK_TAP_CONCAT / 32u)) == cudaSuccess &&
        cudaMalloc(reinterpret_cast<void**>(&d_bad), 4u) == cudaSuccess && cudaMemset(d_bad, 0, 4u) == cudaSuccess &&
        kimi::dspark::launch_dspark_quant_w6(ds.w_fc + uint64_t(row0) * DSPARK_TAP_CONCAT,
                                             ds.s_fc + uint64_t(row0) * (DSPARK_TAP_CONCAT / 32u), w6_rows, s6_rows,
                                             rows, DSPARK_TAP_CONCAT, d_bad, nullptr) &&
        cudaDeviceSynchronize() == cudaSuccess && cudaMemcpy(&h_bad, d_bad, 4u, cudaMemcpyDeviceToHost) == cudaSuccess &&
        h_bad == 0u;
    check(w6_ok, "W6 requantization of the pack's w_fc rows", "");
#endif

    // 1. Reference drafts on the pack tensors.
    std::vector<DSparkDraftTree> ref, got;
    double us_ref = -1.0, us_cmp = -1.0;
    {
        DSparkWeightsRef w{};
        make_ref(w);
#if KIMI_DSPARK_FC_W6A8
        w.w_fc = w6_rows;
        w.s_fc = s6_rows;
        w.fc_rows_sliced = 1u;
        w.fc_w6 = 1u;
        const bool sliced_ok = w6_ok;
#else
        const bool sliced_ok = w.fc_rows_sliced == 0u;
#endif
        DSparkTreeCtx* c = nullptr;
        const bool ok = dspark_tree_init(&w, DSPARK_SLIDING_WINDOW, &c) == KIMI_FAST_OK && draft_trees(c, emb, st, ref);
        us_ref = ok ? median_step_us(c, emb) : -1.0;
        if (c) dspark_tree_free(c);
        check(ok && sliced_ok, "reference drafts on the full pack w_fc", "");
    }

    // 2. Compaction (byte-exact) and head slab release.
    const void* old[] = {ds.w_fc, ds.s_fc, ds.hidden_norm, ds.final_norm, ds.conf_w, ds.conf_b, ds.markov_w1,
                         ds.markov_w2};
#if !KIMI_DSPARK_FC_W6A8
    const uint8_t* old_fc_rows = ds.w_fc + uint64_t(row0) * DSPARK_TAP_CONCAT;
    const uint8_t* old_fc_srows = ds.s_fc + uint64_t(row0) * (DSPARK_TAP_CONCAT / 32u);
#endif
    const double mem0 = mem_available_mib();
    bool ok = ds.compact_head(row0, rows);
    const double mem_arena = mem_available_mib();
    char det[256];
    std::snprintf(det, sizeof(det), "(rows [%u, %u), arena %.1f MiB; MemAvailable %+.1f MiB)", row0, row0 + rows,
                  double(ds.head_dev_bytes) / 1048576.0, mem_arena - mem0);
    check(ok && ds.fc_sliced() && ds.fc_row0 == row0 && ds.fc_rows == rows, "compact_head", det);
#if KIMI_DSPARK_FC_W6A8
    ok = ok && ds.fc_w6 && same_bytes(ds.w_fc, w6_rows, uint64_t(rows) * DSPARK_TAP_CONCAT / 4u * 3u) &&
         same_bytes(ds.s_fc, s6_rows, uint64_t(rows) * (DSPARK_TAP_CONCAT / 32u)) &&
#else
    ok = ok && same_bytes(ds.w_fc, old_fc_rows, uint64_t(rows) * DSPARK_TAP_CONCAT) &&
         same_bytes(ds.s_fc, old_fc_srows, uint64_t(rows) * (DSPARK_TAP_CONCAT / 32u)) &&
#endif
         same_bytes(ds.hidden_norm, old[2], DSPARK_HIDDEN * 2u) && same_bytes(ds.final_norm, old[3], DSPARK_HIDDEN * 2u) &&
         (!ds.conf_w || same_bytes(ds.conf_w, old[4], 7680u * 2u)) && (!ds.conf_b || same_bytes(ds.conf_b, old[5], 2u)) &&
         same_bytes(ds.markov_w1, old[6], 163840ull * 1024u) && same_bytes(ds.markov_w2, old[7], 163840ull * 1024u);
    check(ok, "compacted head == pack tensors byte for byte", "");
    const double mem_cmp = mem_available_mib();  // the host-side compare keeps some staging memory: not counted
    std::vector<const void*> dropped(std::begin(old), std::end(old));
    uint64_t rel_head = 0ull, rel_layers = 0ull;
    ok = ok && kimi::pack_v6_release_dspark_slabs(pack, dropped, &rel_head);
    const double mem_head = mem_available_mib();
    std::snprintf(det, sizeof(det), "(%.1f MiB; MemAvailable %+.1f MiB)", double(rel_head) / 1048576.0,
                  mem_head - mem_cmp);
    check(ok && rel_head > 0ull, "head SEC_DSPARK slabs released", det);

    // 3. Compacted context, then the layer release, then the same drafts.
    DSparkWeightsRef w{};
    make_ref(w);
    DSparkTreeCtx* c = nullptr;
    ok = ok && w.fc_rows_sliced == 1u && dspark_tree_init(&w, DSPARK_SLIDING_WINDOW, &c) == KIMI_FAST_OK;
    const double mem_init = mem_available_mib();
    for (const auto& L : ds.layers) {
        dropped.insert(dropped.end(), {L.input_ln, L.post_ln, L.q_norm, L.k_norm, L.w_q, L.s_q, L.w_k, L.s_k, L.w_v,
                                       L.s_v, L.w_o, L.s_o, L.w_gate, L.s_gate, L.w_up, L.s_up, L.w_down, L.s_down});
    }
    ok = ok && kimi::pack_v6_release_dspark_slabs(pack, dropped, &rel_layers);
    for (auto& L : ds.layers) L = kimi::LoadedDSparkLayer{};
    const double mem1 = mem_available_mib();
    std::snprintf(det, sizeof(det), "(%.1f MiB; MemAvailable %+.1f MiB)", double(rel_layers) / 1048576.0,
                  mem1 - mem_init);
    check(ok, "W6A8 context on the compacted head + layer slabs released", det);
    ok = ok && draft_trees(c, emb, st, got);
    uint32_t same = 0u;
    for (size_t i = 0; ok && i < ref.size(); i++) same += !std::memcmp(&ref[i], &got[i], sizeof(ref[i]));
    std::snprintf(det, sizeof(det), "%u/%zu bit-identical trees (C=1 chunked / single pass / graph replay)", same,
                  ref.size());
    check(ok && same == ref.size(), "compacted drafts == reference", det);
    check(all_zero(old[0], 4096u) && all_zero(old[7], 4096u), "released head VAs read back as the zero page", "");
    us_cmp = ok ? median_step_us(c, emb) : -1.0;
    std::printf("  [INFO] C=1 draft step, 1 new tap, eager (median of 50): pack head %.1f us -> compacted head %.1f us\n",
                us_ref, us_cmp);
    const uint64_t sec_bytes = rel_head + rel_layers;
    std::snprintf(det, sizeof(det), "released %.1f MiB SEC_DSPARK (head %.1f + layers %.1f) - arena %.1f MiB = "
                  "net %.1f MiB", double(sec_bytes) / 1048576.0, double(rel_head) / 1048576.0,
                  double(rel_layers) / 1048576.0, double(ds.head_dev_bytes) / 1048576.0,
                  (double(sec_bytes) - double(ds.head_dev_bytes)) / 1048576.0);
    check(sec_bytes > ds.head_dev_bytes + (150ull << 20), "net RAM returned (head + layer release - arena) > 150 MiB",
          det);

    if (c) dspark_tree_free(c);
#if KIMI_DSPARK_FC_W6A8
    cudaFree(w6_rows);
    cudaFree(s6_rows);
    cudaFree(d_bad);
#endif
    cudaStreamDestroy(st);
    ds.free();
    for (auto& L : layers) L.moe_tp6_buf.ptr = nullptr;
    embed.free();
    kimi::free_pack_v6_bridge(pack);
    check(cudaDeviceSynchronize() == cudaSuccess && cudaGetLastError() == cudaSuccess, "clean teardown", "");
    std::printf("=== test_dspark_head_compact: %s (%d failure%s) ===\n", g_fail ? "FAIL" : "PASS", g_fail,
                g_fail == 1 ? "" : "s");
    return g_fail ? 1 : 0;
}
