// test_wide_single_read.cu — bit parity of the single-weight-read wide kernels (17..64 rows)
// against the 16-row tiles they replace. Synthetic weights; no model files needed.
//
//   1. Dense MXFP8 GEMV (all three dispatch shapes, both weight layouts):
//      launch_mxfp8_gemv_multi(explicit_m = M) vs one launch per 16-row tile.
//   2. Routed MoE: launch_moe_group_dispatch_wide + FC1 + down over all M rows vs the
//      16-row group dispatch per tile. Compares per-(row, slot) partials and the folded sum,
//      for random picks from a 48-expert pool and for one expert forced onto 9..64 rows
//      (several 8-row groups of the same expert in one step).
//   3. Shared trellis_k2 MLP: launch_shared_k2_mlp_wide vs launch_shared_k2_mlp per tile.
//
// Every comparison is bitwise (memcmp). Also prints how many expert weight streams the
// wide grouping needs compared with the per-tile grouping.
#include "kimi_kernels.cuh"
#include "../src/c1_residual_fusion.h"
#if KIMI_C1_RESIDUAL_FUSED
#include <array>
#endif
#if KIMI_MOE_DOWN_PIPELINED
#include "../src/decode_pipeline.h"
#include "comm_decode_v5.cuh"
#include "kimi_z2b_mxfp8_cuda.h"
#include <chrono>
#endif
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#if KIMI_MOE_DOWN_PIPELINED
static bool g_env_max_conn_set = false;
static uint32_t g_env_max_connections = 0u;
#if defined(__GNUC__)
__attribute__((constructor))
static void kimi_pipeline_sim_set_max_connections() {
    if (const char* v = std::getenv("CUDA_DEVICE_MAX_CONNECTIONS")) {
        g_env_max_conn_set = true;
        char* end = nullptr;
        const long parsed = std::strtol(v, &end, 10);
        if (end && end != v && *end == '\0' && parsed > 0 && parsed <= 32) {
            g_env_max_connections = static_cast<uint32_t>(parsed);
        }
    }
    // Six simulated ranks use 18 streams (main + wire + side); widen the HW queue
    // pool before primary context creation when unset.
    setenv("CUDA_DEVICE_MAX_CONNECTIONS", "32", 0);
}
#endif
#endif

using namespace kimi;

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "%s:%d CUDA error: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); std::exit(2); } } while (0)

namespace {

std::mt19937 rng(20261208u);
int g_fail = 0;

template <class T> T* dalloc(size_t n) {
    T* p = nullptr;
    CK(cudaMalloc(&p, n * sizeof(T)));
    CK(cudaMemset(p, 0, n * sizeof(T)));
    return p;
}

template <class T> void upload(T* d, const std::vector<T>& h) {
    CK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
}

// Random E4M3 bytes without the NaN encodings (S.1111.111).
std::vector<uint8_t> rand_e4m3(size_t n) {
    std::vector<uint8_t> v(n);
    for (auto& b : v) {
        b = static_cast<uint8_t>(rng());
        if ((b & 0x7Fu) == 0x7Fu) b ^= 1u;
    }
    return v;
}

std::vector<uint8_t> rand_ue8m0(size_t n) {
    std::vector<uint8_t> v(n);
    for (auto& b : v) b = static_cast<uint8_t>(122u + rng() % 11u);
    return v;
}

std::vector<__nv_bfloat16> rand_bf16(size_t n) {
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    std::vector<__nv_bfloat16> v(n);
    for (auto& x : v) x = __float2bfloat16(u(rng));
    return v;
}

std::vector<__half> rand_half(size_t n, float lo, float hi) {
    std::uniform_real_distribution<float> u(lo, hi);
    std::vector<__half> v(n);
    for (auto& x : v) x = __float2half(u(rng));
    return v;
}

bool same(const void* a, const void* b, size_t bytes, const char* what, uint32_t m) {
    std::vector<uint8_t> ha(bytes), hb(bytes);
    CK(cudaMemcpy(ha.data(), a, bytes, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hb.data(), b, bytes, cudaMemcpyDeviceToHost));
    if (std::memcmp(ha.data(), hb.data(), bytes) == 0) return true;
    size_t first = 0;
    while (first < bytes && ha[first] == hb[first]) first++;
    std::printf("  [FAIL] %s M=%u differs at byte %zu of %zu\n", what, m, first, bytes);
    g_fail++;
    return false;
}

const uint32_t kRows[] = {17u, 24u, 31u, 32u, 33u, 47u, 48u, 49u, 63u, 64u};

// ---------------------------------------------------------------------------
void test_dense(uint32_t K, std::vector<uint32_t> seg_n, bool v7, const char* label) {
    const uint32_t M = KIMI_MOE_WIDE_ROWS;
    uint32_t total_n = 0u;
    for (uint32_t n : seg_n) total_n += n;
    uint8_t* xq = dalloc<uint8_t>(size_t(M) * K);
    uint8_t* xs = dalloc<uint8_t>(size_t(M) * (K / 32u));
    upload(xq, rand_e4m3(size_t(M) * K));
    upload(xs, rand_ue8m0(size_t(M) * (K / 32u)));
    std::vector<uint8_t*> w, s;
    std::vector<__nv_bfloat16*> ref, wide;
    for (uint32_t n : seg_n) {
        w.push_back(dalloc<uint8_t>(size_t(n) * K));
        s.push_back(dalloc<uint8_t>(size_t(n) * (K / 32u)));
        upload(w.back(), rand_e4m3(size_t(n) * K));
        upload(s.back(), rand_ue8m0(size_t(n) * (K / 32u)));
        ref.push_back(dalloc<__nv_bfloat16>(size_t(M) * n));
        wide.push_back(dalloc<__nv_bfloat16>(size_t(M) * n));
    }
    bool ok = true;
    for (uint32_t m : kRows) {
        for (uint32_t off = 0; off < m; off += KIMI_MAX_DECODE_M) {
            std::vector<Fp8Seg> segs;
            for (size_t i = 0; i < seg_n.size(); i++)
                segs.push_back({w[i], s[i], ref[i] + size_t(off) * seg_n[i], seg_n[i]});
            launch_mxfp8_gemv_multi(xq + size_t(off) * K, xs + size_t(off) * (K / 32u), segs.data(),
                                    uint32_t(segs.size()), K, nullptr, std::min(KIMI_MAX_DECODE_M, m - off),
                                    nullptr, nullptr, v7);
        }
        std::vector<Fp8Seg> segs;
        for (size_t i = 0; i < seg_n.size(); i++) segs.push_back({w[i], s[i], wide[i], seg_n[i]});
        launch_mxfp8_gemv_multi(xq, xs, segs.data(), uint32_t(segs.size()), K, nullptr, m, nullptr, nullptr, v7);
        CK(cudaDeviceSynchronize());
        for (size_t i = 0; i < seg_n.size(); i++)
            ok = same(ref[i], wide[i], size_t(m) * seg_n[i] * 2u, label, m) && ok;
    }
    std::printf("  [%s] dense %s (K=%u N=%u v7=%d)\n", ok ? "PASS" : "FAIL", label, K, total_n, int(v7));
    for (size_t i = 0; i < seg_n.size(); i++) {
        cudaFree(w[i]); cudaFree(s[i]); cudaFree(ref[i]); cudaFree(wide[i]);
    }
    cudaFree(xq); cudaFree(xs);
}

// ---------------------------------------------------------------------------
// Expert blobs: random trellis codes and positive F16 scales. Picks come from a small
// expert pool so many experts are shared across rows (and across 16-row tiles).
constexpr uint32_t kPool = 48u;

struct MoeRig {
    uint8_t* blobs = nullptr;
    __nv_bfloat16* x = nullptr;
    uint32_t* d_ids = nullptr;
    float* d_gates = nullptr;
    ActiveExpertGroup* groups16 = nullptr;
    uint32_t* ng16 = nullptr;
    uint32_t* btab16 = nullptr;
    float* part16 = nullptr;
    ActiveExpertGroup* groupsw = nullptr;
    uint32_t* ngw = nullptr;
    uint32_t* btabw = nullptr;
    float* part_ref = nullptr;
    float* partw = nullptr;
    float* out_ref = nullptr;
    float* outw = nullptr;

    MoeRig() {
        const uint32_t M = KIMI_MOE_WIDE_ROWS;
        const size_t blob_bytes = size_t(kPool) * KIMI_EXPERT_STRIDE_BYTES;
        std::vector<uint8_t> blob(blob_bytes);
        for (auto& b : blob) b = static_cast<uint8_t>(rng());
        for (uint32_t e = 0; e < kPool; e++) {
            auto sc = rand_half((KIMI_EXPERT_STRIDE_BYTES - 3u * KIMI_EXPERT_CODES_BYTES) / 2u, 0.25f, 1.0f);
            std::memcpy(blob.data() + size_t(e) * KIMI_EXPERT_STRIDE_BYTES + 3u * KIMI_EXPERT_CODES_BYTES,
                        sc.data(), sc.size() * sizeof(__half));
        }
        blobs = dalloc<uint8_t>(blob_bytes);
        upload(blobs, blob);
        x = dalloc<__nv_bfloat16>(size_t(M) * KIMI_ROUTED_HIDDEN);
        upload(x, rand_bf16(size_t(M) * KIMI_ROUTED_HIDDEN));
        d_ids    = dalloc<uint32_t>(size_t(M) * KIMI_TOP_K);
        d_gates  = dalloc<float>(size_t(M) * KIMI_TOP_K);
        groups16 = dalloc<ActiveExpertGroup>(256);
        ng16     = dalloc<uint32_t>(1);
        btab16   = dalloc<uint32_t>(256ull * 2048ull);
        part16   = dalloc<float>(16ull * KIMI_TOP_K * KIMI_ROUTED_HIDDEN);
        groupsw  = dalloc<ActiveExpertGroup>(KIMI_MOE_WIDE_MAX_GROUPS);
        ngw      = dalloc<uint32_t>(1);
        btabw    = dalloc<uint32_t>(size_t(KIMI_MOE_WIDE_MAX_GROUPS) * 2048ull);
        const size_t part_n = size_t(M) * KIMI_TOP_K * KIMI_ROUTED_HIDDEN;
        part_ref = dalloc<float>(part_n);
        partw    = dalloc<float>(part_n);
        out_ref  = dalloc<float>(size_t(M) * KIMI_ROUTED_HIDDEN);
        outw     = dalloc<float>(size_t(M) * KIMI_ROUTED_HIDDEN);
    }
    ~MoeRig() {
        for (void* p : std::initializer_list<void*>{blobs, x, d_ids, d_gates, groups16, ng16, btab16, part16,
                                                    groupsw, ngw, btabw, part_ref, partw, out_ref, outw})
            cudaFree(p);
    }

    // Uploads the picks, runs the 16-row tiles and the wide grouping over the first m rows,
    // and compares partials and folded sums bit for bit.
    bool run(const std::vector<uint32_t>& ids, const std::vector<float>& gates, uint32_t m, const char* label) {
        upload(d_ids, ids);
        upload(d_gates, gates);
        uint32_t tile_groups = 0u;
        for (uint32_t off = 0; off < m; off += KIMI_MAX_DECODE_M) {
            const uint32_t mt = std::min(KIMI_MAX_DECODE_M, m - off);
            launch_moe_group_dispatch(d_ids + off * KIMI_TOP_K, d_gates + off * KIMI_TOP_K, groups16, ng16,
                                      nullptr, mt, nullptr);
            launch_moe_tp6_k1p5_fc1_fused(x + size_t(off) * KIMI_ROUTED_HIDDEN, blobs, groups16, ng16,
                                          mt * KIMI_TOP_K, btab16, nullptr, nullptr, MoeLayout::Full, part16, mt);
            launch_moe_tp6_k1p5_down_quadob(btab16, blobs, groups16, ng16, mt * KIMI_TOP_K,
                                            out_ref + size_t(off) * KIMI_ROUTED_HIDDEN, nullptr, part16,
                                            nullptr, mt, d_ids + off * KIMI_TOP_K, false);
            CK(cudaMemcpy(part_ref + size_t(off) * KIMI_TOP_K * KIMI_ROUTED_HIDDEN, part16,
                          size_t(mt) * KIMI_TOP_K * KIMI_ROUTED_HIDDEN * 4u, cudaMemcpyDeviceToDevice));
            uint32_t ng = 0u;
            CK(cudaMemcpy(&ng, ng16, 4u, cudaMemcpyDeviceToHost));
            tile_groups += ng;
        }
        launch_moe_group_dispatch_wide(d_ids, d_gates, groupsw, ngw, m, nullptr);
        launch_moe_tp6_k1p5_fc1_fused(x, blobs, groupsw, ngw, m * KIMI_TOP_K, btabw, nullptr, nullptr, MoeLayout::Full,
                                      partw, m);
        launch_moe_tp6_k1p5_down_quadob(btabw, blobs, groupsw, ngw, m * KIMI_TOP_K, outw, nullptr, partw,
                                        nullptr, m, d_ids, false);
        CK(cudaDeviceSynchronize());
        uint32_t ng_wide = 0u;
        CK(cudaMemcpy(&ng_wide, ngw, 4u, cudaMemcpyDeviceToHost));
        const std::string what(label);
        bool ok = same(part_ref, partw, size_t(m) * KIMI_TOP_K * KIMI_ROUTED_HIDDEN * 4u,
                       (what + " partials").c_str(), m);
        ok = same(out_ref, outw, size_t(m) * KIMI_ROUTED_HIDDEN * 4u, (what + " folded sum").c_str(), m) && ok;
        std::vector<uint8_t> seen(kPool, 0u);
        for (size_t i = 0; i < size_t(m) * KIMI_TOP_K; i++) seen[ids[i]] = 1u;
        const uint32_t distinct = uint32_t(std::count(seen.begin(), seen.end(), uint8_t(1u)));
        std::printf("    %s M=%2u expert groups: per-tile %u -> wide %u (%u distinct experts)\n",
                    label, m, tile_groups, ng_wide, distinct);
        return ok;
    }
};

// Each row picks KIMI_TOP_K distinct pool experts in random slots with random gates.
// Rows listed in hot_rows always include expert `hot`; the others never do.
void make_picks(uint32_t m, uint32_t hot, const std::vector<uint32_t>& hot_rows,
                std::vector<uint32_t>& ids, std::vector<float>& gates) {
    std::uniform_real_distribution<float> ug(0.01f, 0.2f);
    ids.assign(size_t(KIMI_MOE_WIDE_ROWS) * KIMI_TOP_K, 0u);
    gates.assign(ids.size(), 0.0f);
    std::vector<uint8_t> is_hot(m, 0u);
    for (uint32_t r : hot_rows) is_hot[r] = 1u;
    for (uint32_t r = 0; r < m; r++) {
        std::vector<uint32_t> pool;
        for (uint32_t e = 0; e < kPool; e++)
            if (e != hot || hot >= kPool) pool.push_back(e);
        std::shuffle(pool.begin(), pool.end(), rng);
        if (is_hot[r]) pool[rng() % KIMI_TOP_K] = hot;
        for (uint32_t k = 0; k < KIMI_TOP_K; k++) {
            ids[size_t(r) * KIMI_TOP_K + k]   = pool[k];
            gates[size_t(r) * KIMI_TOP_K + k] = ug(rng);
        }
    }
}

void test_moe() {
    MoeRig rig;
    std::vector<uint32_t> ids;
    std::vector<float> gates;
    bool ok = true;
    for (uint32_t m : kRows) {
        make_picks(m, kPool, {}, ids, gates);
        ok = rig.run(ids, gates, m, "moe pool") && ok;
    }
    std::printf("  [%s] routed MoE wide grouping\n", ok ? "PASS" : "FAIL");
}

// One expert picked by exactly `hot_n` rows (9..64), spread at random over the step, so it
// needs ceil(hot_n / 8) groups in the wide table and appears in several 16-row tiles.
void test_moe_hot() {
    struct Case { uint32_t m, hot_n; };
    const Case cases[] = {{17u, 9u},  {24u, 16u}, {24u, 24u}, {32u, 32u}, {48u, 24u},
                          {64u, 9u},  {64u, 16u}, {64u, 24u}, {64u, 32u}, {64u, 64u}};
    MoeRig rig;
    std::vector<uint32_t> ids;
    std::vector<float> gates;
    bool ok = true;
    for (const Case& c : cases) {
        std::vector<uint32_t> rows(c.m);
        std::iota(rows.begin(), rows.end(), 0u);
        std::shuffle(rows.begin(), rows.end(), rng);
        rows.resize(c.hot_n);
        const uint32_t hot = rng() % kPool;
        make_picks(c.m, hot, rows, ids, gates);
        char label[48];
        std::snprintf(label, sizeof(label), "moe hot%2u", c.hot_n);
        ok = rig.run(ids, gates, c.m, label) && ok;
    }
    std::printf("  [%s] routed MoE, one expert on 9..64 rows\n", ok ? "PASS" : "FAIL");
}

// ---------------------------------------------------------------------------
void test_shared() {
    const uint32_t M = KIMI_MOE_WIDE_ROWS;
    const size_t codes = 8ull * 56ull * 4096ull;
    uint8_t* gate = dalloc<uint8_t>(codes);
    uint8_t* up   = dalloc<uint8_t>(codes);
    uint8_t* down = dalloc<uint8_t>(codes);
    for (uint8_t* p : {gate, up, down}) {
        std::vector<uint8_t> h(codes);
        for (auto& b : h) b = static_cast<uint8_t>(rng());
        upload(p, h);
    }
    __half* scales = dalloc<__half>(24576u);
    upload(scales, rand_half(24576u, 0.25f, 1.0f));
    __nv_bfloat16* x = dalloc<__nv_bfloat16>(size_t(M) * KIMI_HIDDEN);
    upload(x, rand_bf16(size_t(M) * KIMI_HIDDEN));
    uint32_t* bt16  = dalloc<uint32_t>(8u * 512u);
    float* part16   = dalloc<float>(114688u);
    uint32_t* btw   = dalloc<uint32_t>(KIMI_SHARED_WIDE_BTAB_WORDS);
    float* partw    = dalloc<float>(KIMI_SHARED_WIDE_PART_FLOATS);
    float* out_ref  = dalloc<float>(size_t(M) * KIMI_HIDDEN);
    float* outw     = dalloc<float>(size_t(M) * KIMI_HIDDEN);

    bool ok = true;
    for (uint32_t m : kRows) {
        for (uint32_t off = 0; off < m; off += KIMI_MAX_DECODE_M) {
            launch_shared_k2_mlp(x + size_t(off) * KIMI_HIDDEN, gate, up, down, scales, bt16,
                                 out_ref + size_t(off) * KIMI_HIDDEN, nullptr,
                                 std::min(KIMI_MAX_DECODE_M, m - off), nullptr, part16);
        }
        if (!launch_shared_k2_mlp_wide(x, gate, up, down, scales, btw, partw, outw, m, nullptr)) {
            std::printf("  [FAIL] launch_shared_k2_mlp_wide rejected M=%u\n", m);
            g_fail++;
            ok = false;
            continue;
        }
        CK(cudaDeviceSynchronize());
        ok = same(out_ref, outw, size_t(m) * KIMI_HIDDEN * 4u, "shared_k2", m) && ok;
    }
    std::printf("  [%s] shared_k2 wide MLP\n", ok ? "PASS" : "FAIL");
    for (void* p : std::initializer_list<void*>{gate, up, down, scales, x, bt16, part16, btw, partw, out_ref, outw})
        cudaFree(p);
}

#if KIMI_C1_RESIDUAL_FUSED
enum class Collective { attention, dense, routed };
enum class MeshMode { legacy, mixed, fused, interleaved };
constexpr uint32_t rows_max = KIMI_MAX_DECODE_M;
constexpr uint32_t H = KIMI_HIDDEN, W = KIMI_ROUTED_HIDDEN, ranks = KIMI_TP_RANKS;
constexpr uint32_t prefetch_bytes = 4u << 20;
// A period of three changes the input both across banks and on reuse of the same bank.
constexpr unsigned input_count = 3;
using References = std::array<std::vector<uint8_t>, input_count>;

constexpr C1Fusion policies[] = {c1_fusion(true, false), kC1Fusion, c1_fusion(false, false)};

struct CollectiveRank {
    CommV5DevMem mem{};
    cudaStream_t stream{};
    cudaEvent_t finished{};
    uint8_t* prefetch = dalloc<uint8_t>(prefetch_bytes);
    __nv_bfloat16* input = dalloc<__nv_bfloat16>(rows_max * H);
    __nv_bfloat16* prefix = dalloc<__nv_bfloat16>(rows_max * H);
    __nv_bfloat16* delta = dalloc<__nv_bfloat16>(rows_max * H);
    float* partials = dalloc<float>(rows_max * KIMI_TOP_K * W);
    uint32_t* ids = dalloc<uint32_t>(rows_max * KIMI_TOP_K);
    uint32_t* mask = dalloc<uint32_t>(W / 32);
    float* fold = dalloc<float>(rows_max * W);
    float* sum = dalloc<float>(rows_max * W);
    uint8_t* quant = dalloc<uint8_t>(rows_max * W);
    uint8_t* scales = dalloc<uint8_t>(rows_max * W / 32);

    std::array<std::vector<__nv_bfloat16>, input_count> inputs;
    std::array<std::vector<uint32_t>, input_count> picks;

    void init(CommV5SimMesh* mesh, unsigned rank) {
        mem = kimi_comm_v5_sim_dev_mem(mesh, rank);
        // Use the serving grids. Six grids capped at 16 CTAs fit two resident blocks per GB10 SM.
        mem.max_wait_ctas = 16;
        CK(cudaEventCreateWithFlags(&finished, cudaEventDisableTiming));
        CK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        for (unsigned v = 0; v < input_count; ++v) {
            inputs[v] = rand_bf16(rows_max * H);
            picks[v].resize(rows_max * KIMI_TOP_K);
            for (size_t i = 0; i < picks[v].size(); ++i)
                picks[v][i] = (i + v + rank) % 7 == 0 ? UINT32_MAX : i % KIMI_EXPERTS;
        }
        std::vector<uint32_t> signs(W / 32);
        for (auto& word : signs) word = rng();
        upload(mask, signs);
        std::vector<float> p(rows_max * KIMI_TOP_K * W);
        std::uniform_real_distribution<float> dist(-1.f, 1.f);
        for (float& x : p) x = dist(rng);
        upload(partials, p);
    }

    void reset(Collective op, const __nv_bfloat16* initial, uint32_t rows, unsigned variant) {
        if (op == Collective::routed) {
            CK(cudaMemcpyAsync(ids, picks[variant].data(), rows * KIMI_TOP_K * sizeof(*ids), cudaMemcpyHostToDevice, stream));
        } else {
            CK(cudaMemcpyAsync(input, inputs[variant].data(), rows * H * sizeof(*input), cudaMemcpyHostToDevice, stream));
        }
        CK(cudaMemcpyAsync(prefix, initial, rows * H * sizeof(*prefix), cudaMemcpyDeviceToDevice, stream));
        CK(cudaMemsetAsync(quant, 0xa5, rows * W, stream));
        CK(cudaMemsetAsync(scales, 0x5a, rows * W / 32, stream));
    }

    void enqueue(Collective op, MeshMode mode, bool bf16_wire, uint32_t rows, const KimiStepState* state,
                 const __nv_bfloat16* norm) {
        const auto policy = policies[static_cast<unsigned>(mode)];
        if (op != Collective::routed) {
            const uint32_t slot = op == Collective::attention ? COMM_V5_SLOT_ATTN_AR : COMM_V5_SLOT_MOE_SHARED_AR;
            const auto reduce = policy.residual ? c1_reduce_residual<true> : c1_reduce_residual<false>;
            reduce(mem, input, prefix, delta, state, rows, slot, prefetch, prefetch_bytes, stream);
            return;
        }
        const auto path = c1_routed_path(policy, bf16_wire, rows, true);
        const bool expect_fold = mode == MeshMode::fused && rows <= 12;
        const auto expected = bf16_wire ? (expect_fold ? C1RoutedPath::bf16_partials : C1RoutedPath::bf16_accum)
                                        : (expect_fold ? C1RoutedPath::fp32_partials : C1RoutedPath::fp32_accum);
        if (path != expected || c1_collective_folds(path) != expect_fold) {
            std::fprintf(stderr, "wrong routed path M=%u mode=%u bf16=%d expected=%u got=%u\n",
                         rows, unsigned(mode), bf16_wire, unsigned(expected), unsigned(path));
            std::exit(1);
        }
        if (!c1_collective_folds(path)) {
            launch_moe_reduce_topk16_f32(partials, ids, fold, state, rows, mask, rows * KIMI_TOP_K, stream);
            CK(cudaPeekAtLastError());
        }
        c1_reduce_routed(path, mem, partials, ids, mask, fold, sum, norm, quant, scales, rows, state,
                         prefetch, prefetch_bytes, stream, [] {});
    }

    std::vector<uint8_t> snapshot(Collective op, uint32_t rows) const {
        if (op != Collective::routed) {
            std::vector<uint8_t> result(rows * H * sizeof(*prefix));
            CK(cudaMemcpy(result.data(), prefix, result.size(), cudaMemcpyDeviceToHost));
            return result;
        }
        std::vector<uint8_t> result(rows * W + rows * W / 32);
        CK(cudaMemcpy(result.data(), quant, rows * W, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(result.data() + rows * W, scales, rows * W / 32, cudaMemcpyDeviceToHost));
        return result;
    }

    ~CollectiveRank() {
        for (void* p : std::initializer_list<void*>{input, prefix, delta, partials, ids, mask, fold, sum, quant, scales, prefetch})
            CK(cudaFree(p));
        CK(cudaEventDestroy(finished));
        CK(cudaStreamDestroy(stream));
    }
};

struct ResidualMeshTest {
    CommV5SimMesh* mesh;
    std::array<CollectiveRank, ranks> rank;
    cudaEvent_t start{}, stop{}, fork{};
    KimiStepState* state = dalloc<KimiStepState>(1);
    __nv_bfloat16* initial = dalloc<__nv_bfloat16>(rows_max * H);
    __nv_bfloat16* norm = dalloc<__nv_bfloat16>(W);

    explicit ResidualMeshTest(CommV5SimMesh* mesh) : mesh(mesh) {
        CK(cudaEventCreate(&start));
        CK(cudaEventCreate(&stop));
        CK(cudaEventCreateWithFlags(&fork, cudaEventDisableTiming));
        upload(initial, rand_bf16(rows_max * H));
        upload(norm, rand_bf16(W));
        for (uint32_t r = 0; r < ranks; ++r) rank[r].init(mesh, r);
        CK(cudaDeviceSynchronize());
    }

    cudaGraphExec_t capture(Collective op, uint32_t rows, bool bf16_wire, MeshMode mode) {
        cudaStream_t root = rank[0].stream;
        CK(cudaStreamBeginCapture(root, cudaStreamCaptureModeThreadLocal));
        CK(cudaEventRecordWithFlags(start, root, cudaEventRecordExternal));
        CK(cudaEventRecord(fork, root));
        for (uint32_t r = 1; r < ranks; ++r) CK(cudaStreamWaitEvent(rank[r].stream, fork, 0));
        for (uint32_t r = 0; r < ranks; ++r) {
            rank[r].enqueue(op, mode == MeshMode::interleaved ? static_cast<MeshMode>(r % 3) : mode, bf16_wire, rows, state, norm);
            if (r != 0) CK(cudaEventRecord(rank[r].finished, rank[r].stream));
        }
        for (uint32_t r = 1; r < ranks; ++r) CK(cudaStreamWaitEvent(root, rank[r].finished, 0));
        CK(cudaEventRecordWithFlags(stop, root, cudaEventRecordExternal));
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        CK(cudaStreamEndCapture(root, &graph));
        CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        CK(cudaGraphDestroy(graph));
        return exec;
    }

    double run(Collective op, uint32_t rows, bool bf16_wire, MeshMode mode, References& references) {
        cudaGraphExec_t exec = capture(op, rows, bf16_wire, mode);
        std::array<double, 15> samples{};
        constexpr int warmups = 3;
        const bool timed = mode != MeshMode::interleaved;
        const int repeats = timed ? warmups + int(samples.size()) : 2 * int(input_count);
        for (int i = 0; i < repeats; ++i) {
            const unsigned v = i % input_count;
            for (auto& peer : rank) peer.reset(op, initial, rows, v);
            for (auto& peer : rank) CK(cudaStreamSynchronize(peer.stream));
            CK(cudaGraphLaunch(exec, rank[0].stream));
            CK(cudaStreamSynchronize(rank[0].stream));
            if (timed && i >= warmups) {
                float ms = 0;
                CK(cudaEventElapsedTime(&ms, start, stop));
                samples[i - warmups] = 1000.0 * ms;
            }
            for (uint32_t r = 0; r < ranks; ++r) {
                if (kimi_comm_v5_sim_get_error(mesh, r) != COMM_V5_OK) {
                    std::fprintf(stderr, "collective error M=%u mode=%u rank=%u\n", rows, unsigned(mode), r);
                    std::exit(1);
                }
                auto got = rank[r].snapshot(op, rows);
                if (mode == MeshMode::legacy && r == 0 && references[v].empty()) {
                    if (std::find(references.begin(), references.end(), got) != references.end()) {
                        std::fprintf(stderr, "indistinguishable legacy payloads op=%u M=%u input=%u\n", unsigned(op), rows, v);
                        std::exit(1);
                    }
                    references[v] = got;
                }
                if (got != references[v]) {
                    auto mismatch = std::mismatch(got.begin(), got.end(), references[v].begin());
                    std::fprintf(stderr, "byte mismatch op=%u M=%u bf16=%d mode=%u rank=%u replay=%d byte=%zu\n",
                                 unsigned(op), rows, bf16_wire, unsigned(mode), r, i, size_t(mismatch.first - got.begin()));
                    std::exit(1);
                }
            }
        }
        CK(cudaGraphExecDestroy(exec));
        std::sort(samples.begin(), samples.end());
        return samples[samples.size() / 2];
    }

    void compare(Collective op, const char* name, uint32_t rows, uint32_t active, bool bf16_wire) {
        References references;
        double legacy = run(op, rows, bf16_wire, MeshMode::legacy, references);
        double mixed = run(op, rows, bf16_wire, MeshMode::mixed, references);
        double fused = run(op, rows, bf16_wire, MeshMode::fused, references);
        run(op, rows, bf16_wire, MeshMode::interleaved, references);
        std::printf("PASS %s M=%u active=%u diff_bytes=0 legacy_us=%.2f mixed_us=%.2f fused_us=%.2f\n",
                    name, rows, active, legacy, mixed, fused);
    }

    void shape(uint32_t rows, uint32_t active) {
        KimiStepState host{};
        host.active_rows = active;
        CK(cudaMemcpy(state, &host, sizeof(host), cudaMemcpyHostToDevice));
        CK(cudaDeviceSynchronize());
        compare(Collective::attention, "c_attn", rows, active, false);
        compare(Collective::dense, "dense_c_ms", rows, active, false);
        compare(Collective::routed, "moe_c_ms_fp32", rows, active, false);
        compare(Collective::routed, "moe_c_ms_bf16", rows, active, true);
    }

    ~ResidualMeshTest() {
        CK(cudaEventDestroy(start));
        CK(cudaEventDestroy(stop));
        CK(cudaEventDestroy(fork));
        CK(cudaFree(state));
        CK(cudaFree(initial));
        CK(cudaFree(norm));
    }
};

void test_c1_residual_fusion() {
    CommV5SimMesh* mesh = nullptr;
    if (kimi_comm_v5_sim_create(ranks, 256 * 1024, 0, COMM_V5_DEFAULT_SINGLE_RAIL, &mesh) != COMM_V5_OK) {
        std::fprintf(stderr, "failed to create six-rank SimMesh\n");
        std::exit(1);
    }
    {
        ResidualMeshTest test(mesh);
        for (uint32_t rows = 1; rows <= rows_max; ++rows) test.shape(rows, rows);
        test.shape(6, 4);
        test.shape(16, 11);
    }
    kimi_comm_v5_sim_destroy(mesh);
}
#endif

#if KIMI_MOE_DOWN_PIPELINED
#include "test_decode_pipeline.cuh"
#endif
}  // namespace

int main(int argc, char** argv) {
    const bool residual_only = argc == 2 && std::strcmp(argv[1], "--c1-residual") == 0;
    const bool pipeline_eager = argc == 2 && std::strcmp(argv[1], "--pipeline-eager") == 0;
    const bool pipeline_only = pipeline_eager || (argc == 2 && std::strcmp(argv[1], "--pipeline") == 0);
    const bool unit = argc == 2 && std::strcmp(argv[1], "--unit") == 0;
    if (argc != 1 && !residual_only && !pipeline_only && !unit) {
        std::fprintf(stderr, "usage: %s [--c1-residual | --pipeline | --pipeline-eager | --unit]\n", argv[0]);
        return 2;
    }
#if KIMI_C1_RESIDUAL_FUSED
    if (!pipeline_only) {
        test_c1_residual_fusion();
        if (residual_only) return 0;
    }
#else
    if (residual_only) {
        std::fprintf(stderr, "--c1-residual requires a build with -DKIMI_C1_RESIDUAL_FUSED=1\n");
        return 2;
    }
#endif
#if KIMI_MOE_DOWN_PIPELINED
    if (pipeline_eager && g_env_max_conn_set && (g_env_max_connections < 16u || g_env_max_connections > 32u)) {
        std::fprintf(stderr, "--pipeline-eager requires CUDA_DEVICE_MAX_CONNECTIONS in 16..32 (got '%s')\n",
                     std::getenv("CUDA_DEVICE_MAX_CONNECTIONS"));
        return 2;
    }
    if (pipeline_only || unit) {
        PipelineMesh mesh;
        test_down_pipeline(mesh, pipeline_eager);
        test_mla_pipeline(mesh, false, false, pipeline_eager);
        test_mla_pipeline(mesh, true, false, pipeline_eager);
        test_mla_pipeline(mesh, false, true, pipeline_eager);
        if (pipeline_only) return g_fail ? 1 : 0;
    }
#else
    if (pipeline_only) {
        std::fprintf(stderr, "%s requires -DKIMI_MOE_DOWN_PIPELINED=1\n", argv[1]);
        return 2;
    }
#endif
    std::printf("=== Wide single-weight-read parity (17..64 rows vs 16-row tiles) ===\n");
    for (bool v7 : {false, true}) {
        test_dense(KIMI_HIDDEN, {2048u, 2048u, 128u}, v7, "standard multi-seg");
        test_dense(KIMI_HIDDEN, {1216u}, v7, "small-N TP6");
        test_dense(128u, {2048u}, v7, "small-K");
        test_dense(5632u, {KIMI_HIDDEN}, v7, "dense down");
    }
    test_moe();
    test_moe_hot();
    test_shared();
    CK(cudaGetLastError());
    std::printf("=== %s (%d failure%s) ===\n", g_fail ? "FAIL" : "PASS", g_fail, g_fail == 1 ? "" : "s");
    return g_fail ? 1 : 0;
}
