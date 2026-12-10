// test_coupled_gumbel_gpu.cu — Weight-free GPU test for the coupled Gumbel-Max shortlist kernels.
//
// Checks (no model weights required):
//   1. C=1 launcher: every valid shortlist entry of row r becomes v + T * G(seed, kv + r % block, id)
//      with G the target sampler's Philox draw (host reference: dspark_philox_gumbel).
//   2. Invalid entries (id >= vocab or v <= -1e30) and T = 0 requests are left bit-identical.
//   3. Batched (CUDA-Graph-safe) launcher: per-request params are read from device memory, rows
//      outside each request's block are untouched, and a graph replay re-reads updated params.
//   4. Coupling: when the shortlist holds the target's own logits, the perturbed argmax equals the
//      target's Gumbel-Max sample (the draft proposes exactly the token the target will emit).
#include "dspark_kernels.cuh"
#include "kimi_dspark_shortlist.h"
#include "kimi_dspark_tree.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

using kimi::dspark::GpuTreeBuildParams;

namespace {

int g_fail = 0;

#define CHECK(cond, ...)                                              \
    do {                                                              \
        if (!(cond)) {                                                \
            std::printf("  [FAIL] %s:%d: ", __FILE__, __LINE__);      \
            std::printf(__VA_ARGS__);                                 \
            std::printf("\n");                                        \
            g_fail++;                                                 \
        }                                                             \
    } while (0)

#define CUDA_OK(x)                                                    \
    do {                                                              \
        cudaError_t e_ = (x);                                         \
        if (e_ != cudaSuccess) {                                      \
            std::printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); \
            return 2;                                                 \
        }                                                             \
    } while (0)

constexpr uint32_t kRows = DSPARK_MAX_TREE_NODES;
constexpr uint32_t kK    = DSPARK_SHORTLIST_K;

uint64_t mix(uint64_t x) {
    x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ull;
    x ^= x >> 27; x *= 0x94d049bb133111ebull;
    x ^= x >> 31;
    return x;
}

void fill_shortlist(std::vector<uint32_t>& ids, std::vector<float>& vals) {
    for (uint32_t r = 0u; r < kRows; r++) {
        for (uint32_t k = 0u; k < kK; k++) {
            const uint64_t h = mix((uint64_t(r) << 16) ^ k);
            ids[r * kK + k]  = uint32_t(h % (DSPARK_VOCAB - 1u));
            vals[r * kK + k] = float(int64_t(h >> 40) % 2000) * 0.01f - 10.0f;
        }
        ids[r * kK + 7u]  = DSPARK_VOCAB + 5u;  // Invalid id
        vals[r * kK + 9u] = -1e38f;              // Invalid value
    }
}

float expected(float v, uint32_t id, float temp, uint64_t seed, uint64_t pos) {
    if (id >= DSPARK_VOCAB || !(v > -1e30f) || !(temp > 0.0f)) return v;
    return v + float(double(temp) * dspark_philox_gumbel(seed, pos, id));
}

uint32_t compare_rows(const std::vector<float>& got, const std::vector<float>& ref, uint32_t r0, uint32_t r1,
                      bool bitwise) {
    uint32_t bad = 0u;
    for (uint32_t i = r0 * kK; i < r1 * kK; i++) {
        if (bitwise ? (std::memcmp(&got[i], &ref[i], sizeof(float)) != 0)
                    : !(std::fabs(got[i] - ref[i]) <= 2e-5f * (1.0f + std::fabs(ref[i])))) {
            bad++;
        }
    }
    return bad;
}

}  // namespace

#if KIMI_DSPARK_SHORTLIST_MERGE
#include "test_shortlist_merge.cuh"
#endif

int main(int argc, char** argv) {
    const bool merge_only = argc == 2 && std::strcmp(argv[1], "--shortlist-merge") == 0;
    if (argc != 1 && !merge_only) {
        std::fprintf(stderr, "usage: %s [--shortlist-merge]\n", argv[0]);
        return 2;
    }
#if KIMI_DSPARK_SHORTLIST_MERGE
    const int rc = shortlist_test::run();
    if (rc || merge_only) return rc;
#else
    if (merge_only) {
        std::fprintf(stderr, "--shortlist-merge requires -DKIMI_DSPARK_SHORTLIST_MERGE=1\n");
        return 2;
    }
#endif
    std::vector<uint32_t> ids(kRows * kK);
    std::vector<float> vals(kRows * kK), out(kRows * kK), ref(kRows * kK);
    fill_shortlist(ids, vals);
    uint32_t* d_ids = nullptr;
    float* d_vals = nullptr;
    GpuTreeBuildParams* d_params = nullptr;
    CUDA_OK(cudaMalloc(&d_ids, ids.size() * sizeof(uint32_t)));
    CUDA_OK(cudaMalloc(&d_vals, vals.size() * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_params, 2u * sizeof(GpuTreeBuildParams)));
    CUDA_OK(cudaMemcpy(d_ids, ids.data(), ids.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    cudaStream_t st = nullptr;
    CUDA_OK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));

    std::printf("[TEST] C=1 coupled Gumbel shortlist kernel vs host Philox reference\n");
    const uint64_t seed = 0x123456789ABCDEFull;
    GpuTreeBuildParams gp{};
    gp.root_kv_len = 4000000000u;  // Exercises the 32-bit position counter word boundary.
    gp.block_size = 7u;
    gp.gumbel_temp = 0.8f;
    gp.gumbel_seed_lo = uint32_t(seed);
    gp.gumbel_seed_hi = uint32_t(seed >> 32);
    CUDA_OK(cudaMemcpy(d_vals, vals.data(), vals.size() * sizeof(float), cudaMemcpyHostToDevice));
    kimi::dspark::launch_dspark_coupled_gumbel_shortlist(gp, 14u, d_ids, d_vals, st);
    CUDA_OK(cudaStreamSynchronize(st));
    CUDA_OK(cudaMemcpy(out.data(), d_vals, out.size() * sizeof(float), cudaMemcpyDeviceToHost));
    ref = vals;
    for (uint32_t r = 0u; r < 14u; r++) {
        for (uint32_t k = 0u; k < kK; k++) {
            ref[r * kK + k] = expected(vals[r * kK + k], ids[r * kK + k], gp.gumbel_temp, seed,
                                       uint64_t(gp.root_kv_len) + (r % 7u));
        }
    }
    CHECK(compare_rows(out, ref, 0u, 14u, false) == 0u, "perturbed rows differ from host reference");
    CHECK(compare_rows(out, vals, 14u, kRows, true) == 0u, "rows beyond num_rows were modified");
    CHECK(std::memcmp(&out[7u], &vals[7u], sizeof(float)) == 0 && std::memcmp(&out[9u], &vals[9u], sizeof(float)) == 0,
          "invalid shortlist entries were modified");

    gp.gumbel_temp = 0.0f;
    CUDA_OK(cudaMemcpy(d_vals, vals.data(), vals.size() * sizeof(float), cudaMemcpyHostToDevice));
    kimi::dspark::launch_dspark_coupled_gumbel_shortlist(gp, 7u, d_ids, d_vals, st);
    CUDA_OK(cudaStreamSynchronize(st));
    CUDA_OK(cudaMemcpy(out.data(), d_vals, out.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK(compare_rows(out, vals, 0u, kRows, true) == 0u, "T = 0 must be a bit-exact no-op");

    std::printf("[TEST] Batched (graph-captured) coupled Gumbel kernel with device params\n");
    GpuTreeBuildParams bp[2] = {};
    bp[0].root_kv_len = 777u; bp[0].block_size = 5u; bp[0].shortlist_row_offset = 0u;
    bp[0].gumbel_temp = 1.3f; bp[0].gumbel_seed_lo = 42u; bp[0].gumbel_seed_hi = 7u;
    bp[1].root_kv_len = 999u; bp[1].block_size = 4u; bp[1].shortlist_row_offset = 5u;  // T = 0
    CUDA_OK(cudaMemcpy(d_params, bp, sizeof(bp), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_vals, vals.data(), vals.size() * sizeof(float), cudaMemcpyHostToDevice));
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CUDA_OK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    kimi::dspark::launch_dspark_coupled_gumbel_shortlist_batched(d_params, 2u, d_ids, d_vals, st);
    CUDA_OK(cudaStreamEndCapture(st, &graph));
    CUDA_OK(cudaGraphInstantiate(&exec, graph, 0));
    CUDA_OK(cudaGraphLaunch(exec, st));
    CUDA_OK(cudaStreamSynchronize(st));
    CUDA_OK(cudaMemcpy(out.data(), d_vals, out.size() * sizeof(float), cudaMemcpyDeviceToHost));
    const uint64_t seed0 = (uint64_t(7u) << 32) | 42u;
    ref = vals;
    for (uint32_t r = 0u; r < 5u; r++) {
        for (uint32_t k = 0u; k < kK; k++) {
            ref[r * kK + k] = expected(vals[r * kK + k], ids[r * kK + k], 1.3f, seed0, 777u + r);
        }
    }
    CHECK(compare_rows(out, ref, 0u, 5u, false) == 0u, "batched request 0 rows differ from reference");
    CHECK(compare_rows(out, vals, 5u, kRows, true) == 0u, "batched T = 0 / unused rows were modified");

    // Replay with updated device params (temperature on request 1) without re-capture.
    bp[1].gumbel_temp = 0.5f; bp[1].gumbel_seed_lo = 3u;
    CUDA_OK(cudaMemcpy(d_params, bp, sizeof(bp), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_vals, vals.data(), vals.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_OK(cudaGraphLaunch(exec, st));
    CUDA_OK(cudaStreamSynchronize(st));
    CUDA_OK(cudaMemcpy(out.data(), d_vals, out.size() * sizeof(float), cudaMemcpyDeviceToHost));
    for (uint32_t r = 0u; r < 4u; r++) {
        for (uint32_t k = 0u; k < kK; k++) {
            ref[(5u + r) * kK + k] = expected(vals[(5u + r) * kK + k], ids[(5u + r) * kK + k], 0.5f, 3u, 999u + r);
        }
    }
    CHECK(compare_rows(out, ref, 0u, 9u, false) == 0u, "graph replay did not pick up new device params");
    CHECK(compare_rows(out, vals, 9u, kRows, true) == 0u, "rows past the last request were modified");

    std::printf("[TEST] Coupling: perturbed argmax == target Gumbel-Max sample when draft == target\n");
    uint32_t agree = 0u, trials = 0u;
    for (uint32_t rep = 0u; rep < 64u; rep++) {
        GpuTreeBuildParams cp{};
        cp.root_kv_len = 1000u + 13u * rep; cp.block_size = 7u; cp.gumbel_temp = 0.9f;
        cp.gumbel_seed_lo = 11u + rep; cp.gumbel_seed_hi = 0u;
        CUDA_OK(cudaMemcpy(d_vals, vals.data(), vals.size() * sizeof(float), cudaMemcpyHostToDevice));
        kimi::dspark::launch_dspark_coupled_gumbel_shortlist(cp, 7u, d_ids, d_vals, st);
        CUDA_OK(cudaStreamSynchronize(st));
        CUDA_OK(cudaMemcpy(out.data(), d_vals, out.size() * sizeof(float), cudaMemcpyDeviceToHost));
        for (uint32_t r = 0u; r < 7u; r++) {
            uint32_t g_best = 0u, t_best = 0u;
            double t_score = -1e300;
            for (uint32_t k = 0u; k < kK; k++) {
                const uint32_t i = r * kK + k;
                if (ids[i] >= DSPARK_VOCAB || !(vals[i] > -1e30f)) continue;
                if (out[i] > out[r * kK + g_best] || ids[r * kK + g_best] >= DSPARK_VOCAB) g_best = k;
                const double s = double(vals[i]) / 0.9 + dspark_philox_gumbel(11u + rep, cp.root_kv_len + r, ids[i]);
                if (s > t_score) { t_score = s; t_best = k; }
            }
            trials++;
            agree += (g_best == t_best) ? 1u : 0u;
        }
    }
    std::printf("  draft coupled argmax == target sample on %u / %u rows\n", agree, trials);
    CHECK(agree + 2u >= trials, "coupled argmax disagrees with target sample beyond fp32 near-ties");

    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
    cudaStreamDestroy(st);
    cudaFree(d_ids);
    cudaFree(d_vals);
    cudaFree(d_params);
    if (g_fail == 0) {
        std::printf("\nALL COUPLED GUMBEL GPU TESTS PASSED\n");
        return 0;
    }
    std::printf("\n%d COUPLED GUMBEL GPU CHECK(S) FAILED\n", g_fail);
    return 1;
}
