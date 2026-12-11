// bench/test_z2b_engine_wire.cu — Default-mode Z2B-MXFP8 engine wiring on a real rank pack (GB10 sm_121a).
//
// Boots rank{R}.kimi through the engine's pack_v6 bridge, then:
//   1. records reference outputs of every engine entry point that reads the compressed tensors (and of
//      relocated neighbours) on the MXFP8 weights, and times the decode GEMVs over all layers,
//   2. runs the boot compression (z2b_compress_layers + z2b_compress_lm_head) and measures its wall time and the
//      MemAvailable delta (net RAM effect, including arenas, relocations and the decode scratch),
//   3. replays every entry point through the original LoadedLayer pointers (now registry keys) and requires
//      bit-identical outputs: decode GEMV (explicit M = 1/6/16, d_state M = 6, wide M = 24/48/64; KDA, o_proj,
//      lm_head and the MLA input launch, including every MLA layer at M = 6), launch_mxfp8_prefill_gemm and
//      prefill_v7 L1-direct / repack paths (Z2B decoded into the scratch), plus MLA q_b / indexer wq_b /
//      weights_proj, MoE and KDA f_b tensors that were relocated out of the released slabs, and a CUDA graph of
//      the d_state decode GEMVs (capture + replay; the prefill scratch decode must refuse capture),
//   4. times the Z2B decode GEMVs (KDA fused 6-segment launch, 4-segment Z2B + 2-segment MXFP8 split, o_proj,
//      MLA input launch and the relocated MXFP8 q_b, lm_head, TP6 MoE up_proj, layer-0 dense {gate, up}, wide rows,
//      prefill decode overhead) against step 1 and projects the per-step saving. MoE up_proj is also timed behind
//      the engine's decode L2 prefetch (prefetch.global.L2 of the turbo_l2_prefetch_target range, issued right
//      before the GEMV).
// Exit code is non-zero on any parity failure or if nothing was compressed. Speed is reported, never asserted.
//
// Usage: test_z2b_engine_wire --pack-dir <dir with rank{R}.kimi> --rank R [--iters N] [--no-timing]
//                             [--placement] [--verbose] [--only <case substring>]
#include "kimi_kernels.cuh"
#include "kimi_turbo.cuh"
#include "kimi_pack_bridge.h"
#include "kimi_z2b_mxfp8_cuda.h"
#include "dense_mxfp8_v7.cuh"
#include "../src/z2b_boot.h"
#include "../src/decode_l2_prefetch.h"  // KIMI_L2_PF_WIDE default
#if KIMI_L2_PF_WIDE
#include "../src/decode_l2_replay.cuh"
#include "../src/decode_l2_weights.cuh"
#include "../src/short_routed.cuh"
#include "../src/c1_residual_fusion.h"
#endif

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <string>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); std::exit(2); } } while (0)

namespace {

using kimi::Fp8Seg;
using kimi::LoadedLayer;

constexpr uint32_t H = KIMI_HIDDEN;
constexpr uint32_t R = KIMI_ROUTED_HIDDEN;  // MoE up_proj K
constexpr uint32_t kDenseRows = 5632u;      // layer-0 dense FFN TP6 shard
constexpr uint32_t kMaxM = 512u;  // prefill rows exercised
bool g_verbose = false;
const char* g_only = nullptr;  // debug: run only cases whose name contains this substring
bool g_timing = true;
bool g_placement = false;

double mem_available_mib() {
    std::ifstream f("/proc/meminfo");
    std::string k;
    uint64_t v = 0;
    std::string unit;
    while (f >> k >> v >> unit) {
        if (k == "MemAvailable:") return double(v) / 1024.0;
    }
    return 0.0;
}

template <class T>
T* dalloc(size_t n) {
    T* p = nullptr;
    CK(cudaMalloc(&p, n * sizeof(T)));
    CK(cudaMemset(p, 0, n * sizeof(T)));
    return p;
}

// Quantized activations for K = 7168, 2048, 1536 (MLA q_b) and 3584 (MoE up_proj), kMaxM rows each.
struct Acts {
    uint8_t *xq7 = nullptr, *xs7 = nullptr, *xq2 = nullptr, *xs2 = nullptr, *xq1 = nullptr, *xs1 = nullptr;
    uint8_t *xq35 = nullptr, *xs35 = nullptr;
};

Acts make_acts() {
    Acts a;
    std::vector<uint16_t> h(size_t(kMaxM) * H);
    uint64_t st = 0x9E3779B97F4A7C15ull;
    for (auto& v : h) {
        st = st * 6364136223846793005ull + 1442695040888963407ull;
        const float f = float(int32_t(st >> 40) - (1 << 23)) / float(1 << 23);  // [-1, 1)
        uint32_t u;
        std::memcpy(&u, &f, 4);
        v = uint16_t((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
    }
    auto* x = dalloc<__nv_bfloat16>(h.size());
    CK(cudaMemcpy(x, h.data(), h.size() * 2u, cudaMemcpyHostToDevice));
    a.xq7 = dalloc<uint8_t>(size_t(kMaxM) * H);
    a.xs7 = dalloc<uint8_t>(size_t(kMaxM) * H / 32u);
    a.xq2 = dalloc<uint8_t>(size_t(kMaxM) * 2048u);
    a.xs2 = dalloc<uint8_t>(size_t(kMaxM) * 64u);
    a.xq1 = dalloc<uint8_t>(size_t(kMaxM) * 1536u);
    a.xs1 = dalloc<uint8_t>(size_t(kMaxM) * 48u);
    a.xq35 = dalloc<uint8_t>(size_t(kMaxM) * R);
    a.xs35 = dalloc<uint8_t>(size_t(kMaxM) * R / 32u);
    kimi::launch_act_quant_bf16_to_mxfp8(x, a.xq7, a.xs7, kMaxM, H, nullptr, nullptr);
    kimi::launch_act_quant_bf16_to_mxfp8(x, a.xq2, a.xs2, kMaxM, 2048u, nullptr, nullptr);
    kimi::launch_act_quant_bf16_to_mxfp8(x, a.xq1, a.xs1, kMaxM, 1536u, nullptr, nullptr);
    kimi::launch_act_quant_bf16_to_mxfp8(x, a.xq35, a.xs35, kMaxM, R, nullptr, nullptr);
    CK(cudaDeviceSynchronize());
    cudaFree(x);
    return a;
}

// One recorded entry point: run() writes `out_bytes` bytes at `out`.
struct Case {
    std::string name;
    std::function<bool()> run;
    void* out;
    size_t out_bytes;
    std::vector<uint8_t> ref;
};

struct Ctx {
    std::vector<LoadedLayer>* layers = nullptr;
    const uint8_t* w_lm = nullptr;
    const uint8_t* s_lm = nullptr;
    uint32_t vocab = 0u;
    uint32_t kda = 0u, mla = 0u, moe = 0u, last = 0u, dense = 0u;  // layer positions under test
    Acts a;
    KimiStepState* d_state = nullptr;
    uint8_t* repack = nullptr;  // prefill_v7 repack staging: 8336 x 7168 + scales
    size_t repack_bytes = 0u;
};

std::vector<Fp8Seg> kda_segs(const LoadedLayer& L, __nv_bfloat16* out, uint32_t M) {
    const size_t ws = 2048ull * H, ss = 2048ull * (H / 32u);
    return {{L.w_qkvg, L.s_qkvg, out, 2048u},
            {L.w_qkvg + ws, L.s_qkvg + ss, out + size_t(M) * 2048u, 2048u},
            {L.w_qkvg + 2u * ws, L.s_qkvg + 2u * ss, out + size_t(M) * 4096u, 2048u},
            {L.w_qkvg + 3u * ws, L.s_qkvg + 3u * ss, out + size_t(M) * 6144u, 2048u},
            {L.w_fa, L.s_fa, out + size_t(M) * 8192u, 128u},
            {L.w_b, L.s_b, out + size_t(M) * 8320u, 16u}};
}

// MLA input launch {q_a, kv_a, g_proj, indexer wk} (K = 7168), plus the indexer weights_proj when `with_w`
// (still MXFP8: a mixed Z2B + MXFP8 launch).
std::vector<Fp8Seg> mla_in_segs(const LoadedLayer& L, __nv_bfloat16* out, uint32_t M, bool with_w = false) {
    std::vector<Fp8Seg> s = {{L.w_qa, L.s_qa, out, 1536u}, {L.w_kva, L.s_kva, out + size_t(M) * 1536u, 576u},
                             {L.w_g, L.s_g, out + size_t(M) * 2112u, 2048u}};
    if (L.w_idx_wk) s.push_back({L.w_idx_wk, L.s_idx_wk, out + size_t(M) * 4160u, 128u});
    if (with_w && L.w_idx_w) s.push_back({L.w_idx_w, L.s_idx_w, out + size_t(M) * 4288u, 32u});
    return s;
}
constexpr uint32_t kMlaInN = 4320u;  // q_a + kv_a + g_proj + wk + weights_proj rows

// MLA q launch (K = 1536): q_b, plus the indexer wq_b when `with_wq` (ctx_v6 / batched decode).
std::vector<Fp8Seg> mla_q_segs(const LoadedLayer& L, __nv_bfloat16* out, uint32_t M, bool with_wq) {
    std::vector<Fp8Seg> s = {{L.w_qb, L.s_qb, out, 3072u}};
    if (with_wq && L.w_idx_wq) s.push_back({L.w_idx_wq, L.s_idx_wq, out + size_t(M) * 3072u, 4096u});
    return s;
}

const uint8_t* act_q(const Acts& a, uint32_t K) {
    return K == H ? a.xq7 : (K == R ? a.xq35 : (K == 1536u ? a.xq1 : a.xq2));
}
const uint8_t* act_s(const Acts& a, uint32_t K) {
    return K == H ? a.xs7 : (K == R ? a.xs35 : (K == 1536u ? a.xs1 : a.xs2));
}

std::vector<Fp8Seg> down_seg(const LoadedLayer& L, __nv_bfloat16* out) {
    return {{L.w_down_proj, L.s_down_proj, out, L.down_count}};
}
std::vector<Fp8Seg> up_seg(const LoadedLayer& L, __nv_bfloat16* out) {
    return {{L.w_up_proj, L.s_up_proj, out, L.up_count}};
}
std::vector<Fp8Seg> dense_gu_segs(const LoadedLayer& L, __nv_bfloat16* out, uint32_t M) {
    return {{L.w_dense_gate, L.s_dense_gate, out, kDenseRows},
            {L.w_dense_up, L.s_dense_up, out + size_t(M) * kDenseRows, kDenseRows}};
}

void add_gemv(std::vector<Case>& cs, const std::string& name, std::function<std::vector<Fp8Seg>(__nv_bfloat16*, uint32_t)> segs,
              uint32_t total_n, uint32_t K, const Ctx& c, uint32_t M, bool use_state) {
    auto* out = dalloc<__nv_bfloat16>(size_t(M) * total_n);
    const uint8_t* xq = act_q(c.a, K);
    const uint8_t* xs = act_s(c.a, K);
    const KimiStepState* st = use_state ? c.d_state : nullptr;
    cs.push_back({name + " M=" + std::to_string(M) + (use_state ? " (d_state)" : ""), [=]() {
        const std::vector<Fp8Seg> s = segs(out, M);
        return kimi::launch_mxfp8_gemv_multi(xq, xs, s.data(), uint32_t(s.size()), K, st, M, nullptr, nullptr);
    }, out, size_t(M) * total_n * 2u, {}});
}

void build_gemv_cases(std::vector<Case>& cs, const Ctx& c) {
    const auto& Ls = *c.layers;
    const LoadedLayer* kda = &Ls[c.kda];
    const LoadedLayer* mla = &Ls[c.mla];
    const LoadedLayer* moe = &Ls[c.moe];
    const LoadedLayer* last = &Ls[c.last];
    for (uint32_t M : {1u, 6u, 16u, 24u, 48u, 64u}) {
        add_gemv(cs, "KDA qkvg+f_a+b 6-seg", [=](__nv_bfloat16* o, uint32_t m) { return kda_segs(*kda, o, m); },
                 8336u, H, c, M, false);
    }
    add_gemv(cs, "KDA qkvg+f_a+b 6-seg", [=](__nv_bfloat16* o, uint32_t m) { return kda_segs(*kda, o, m); },
             8336u, H, c, 6u, true);
    for (uint32_t M : {1u, 6u, 16u, 24u, 48u, 64u}) {
        add_gemv(cs, "MLA qa+kva+g+idx_wk", [=](__nv_bfloat16* o, uint32_t m) { return mla_in_segs(*mla, o, m); },
                 kMlaInN, H, c, M, false);
    }
    for (uint32_t M : {6u, 48u}) {
        add_gemv(cs, "MLA q_b (relocated)", [=](__nv_bfloat16* o, uint32_t m) { return mla_q_segs(*mla, o, m, false); },
                 3072u, 1536u, c, M, false);
    }
    add_gemv(cs, "MLA qa+kva+g+idx_wk", [=](__nv_bfloat16* o, uint32_t m) { return mla_in_segs(*mla, o, m); },
             kMlaInN, H, c, 6u, true);
    add_gemv(cs, "MLA q_b+idx_wq (relocated)", [=](__nv_bfloat16* o, uint32_t m) {
        return mla_q_segs(*mla, o, m, true); }, 7168u, 1536u, c, 6u, true);
    add_gemv(cs, "MLA in + idx_w 5-seg (Z2B + MXFP8)", [=](__nv_bfloat16* o, uint32_t m) {
        return mla_in_segs(*mla, o, m, true); }, kMlaInN, H, c, 6u, false);
    {
        // Every MLA layer: input and q_b + wq_b launches at M = 6 (each layer's blobs, one output slab per layer).
        std::vector<const LoadedLayer*> all_mla;
        for (const auto& L : Ls) if (L.is_mla && L.w_qa) all_mla.push_back(&L);
        const uint32_t M = 6u, per = (kMlaInN + 7168u) * M;
        auto* out = dalloc<__nv_bfloat16>(size_t(per) * all_mla.size());
        const Acts a = c.a;
        cs.push_back({"MLA in + q, every MLA layer M=6", [=]() {
            bool ok = true;
            for (size_t i = 0; i < all_mla.size(); i++) {
                __nv_bfloat16* o = out + size_t(per) * i;
                const auto si = mla_in_segs(*all_mla[i], o, M);
                const auto sq = mla_q_segs(*all_mla[i], o + size_t(kMlaInN) * M, M, true);
                ok = ok && kimi::launch_mxfp8_gemv_multi(a.xq7, a.xs7, si.data(), uint32_t(si.size()), H, nullptr, M,
                                                         nullptr, nullptr) &&
                     kimi::launch_mxfp8_gemv_multi(a.xq1, a.xs1, sq.data(), uint32_t(sq.size()), 1536u, nullptr, M,
                                                   nullptr, nullptr);
            }
            return ok;
        }, out, size_t(per) * all_mla.size() * 2u, {}});
    }
    for (const LoadedLayer* L : {kda, mla, last}) {
        for (uint32_t M : {1u, 6u, 16u, 48u}) {
            add_gemv(cs, "o_proj L" + std::to_string(L->layer_idx),
                     [=](__nv_bfloat16* o, uint32_t) { return std::vector<Fp8Seg>{{L->w_o, L->s_o, o, H}}; },
                     H, 2048u, c, M, false);
        }
    }
    const uint8_t* wl = c.w_lm;
    const uint8_t* sl = c.s_lm;
    const uint32_t V = c.vocab;
    for (uint32_t M : {1u, 6u, 16u, 48u}) {
        add_gemv(cs, "lm_head", [=](__nv_bfloat16* o, uint32_t) { return std::vector<Fp8Seg>{{wl, sl, o, V}}; },
                 V, H, c, M, false);
    }
    // Relocated neighbours (still MXFP8, moved out of the released slabs).
    add_gemv(cs, "KDA f_b (relocated)", [=](__nv_bfloat16* o, uint32_t) {
        return std::vector<Fp8Seg>{{kda->w_fb, kda->s_fb, o, 2048u}}; }, 2048u, 128u, c, 6u, false);
    add_gemv(cs, "MLA idx_w (relocated)", [=](__nv_bfloat16* o, uint32_t) {
        return std::vector<Fp8Seg>{{mla->w_idx_w, mla->s_idx_w, o, 32u}}; }, 32u, H, c, 6u, false);
    const LoadedLayer* dn = &Ls[c.dense];
    add_gemv(cs, "L0 dense down (relocated)", [=](__nv_bfloat16* o, uint32_t) {
        return std::vector<Fp8Seg>{{dn->w_dense_down, dn->s_dense_down, o, H}}; }, H, kDenseRows, c, 6u, false);
    add_gemv(cs, "MoE down_proj (relocated)", [=](__nv_bfloat16* o, uint32_t) { return down_seg(*moe, o); },
             moe->down_count, H, c, 6u, false);
    // TP6 MoE up_proj and the fused layer-0 dense {gate, up} (Z2B).
    for (uint32_t M : {1u, 6u, 16u, 24u, 48u, 64u}) {
        add_gemv(cs, "MoE up_proj L" + std::to_string(moe->layer_idx),
                 [=](__nv_bfloat16* o, uint32_t) { return up_seg(*moe, o); }, moe->up_count, R, c, M, false);
        add_gemv(cs, "MoE up_proj L" + std::to_string(last->layer_idx),
                 [=](__nv_bfloat16* o, uint32_t) { return up_seg(*last, o); }, last->up_count, R, c, M, false);
        add_gemv(cs, "L0 dense gate+up 2-seg", [=](__nv_bfloat16* o, uint32_t m) { return dense_gu_segs(*dn, o, m); },
                 2u * kDenseRows, H, c, M, false);
    }
    add_gemv(cs, "MoE up_proj", [=](__nv_bfloat16* o, uint32_t) { return up_seg(*moe, o); }, moe->up_count, R, c, 6u, true);
    add_gemv(cs, "L0 dense gate+up 2-seg", [=](__nv_bfloat16* o, uint32_t m) { return dense_gu_segs(*dn, o, m); },
             2u * kDenseRows, H, c, 6u, true);
}

void build_prefill_cases(std::vector<Case>& cs, const Ctx& c) {
    const LoadedLayer* kda = &(*c.layers)[c.kda];
    const LoadedLayer* mla = &(*c.layers)[c.mla];
    const LoadedLayer* moe = &(*c.layers)[c.moe];
    const LoadedLayer* dn = &(*c.layers)[c.dense];
    const Acts a = c.a;
    // launch_mxfp8_prefill_gemm on the new Z2B keys (engine_prefill / batch / prefill_v7 bridge fallback paths).
    struct Pg { const char* name; const uint8_t* w; const uint8_t* s; uint32_t N; uint32_t K; };
    for (const Pg& g : {Pg{"MoE up_proj", moe->w_up_proj, moe->s_up_proj, moe->up_count, R},
                        Pg{"L0 dense gate", dn->w_dense_gate, dn->s_dense_gate, kDenseRows, H},
                        Pg{"L0 dense up", dn->w_dense_up, dn->s_dense_up, kDenseRows, H}}) {
        auto* out = dalloc<__nv_bfloat16>(size_t(300) * g.N);
        const uint8_t* xq = act_q(a, g.K);
        const uint8_t* xs = act_s(a, g.K);
        cs.push_back({std::string("prefill_gemm ") + g.name + " M=300", [=]() {
            return kimi::launch_mxfp8_prefill_gemm(xq, xs, g.w, g.s, out, 300u, g.N, g.K, nullptr);
        }, out, size_t(300) * g.N * 2u, {}});
    }
    // Below 256 rows launch_mxfp8_prefill_gemm and the prefill_v7 L1-direct GEMMs decode Z2B in their B producer
    // (no MXFP8 copy): M = 115 is the median speedbench prompt, M = 20 a TP6 MoE owner-row share of it.
    for (const Pg& g : {Pg{"MoE up_proj", moe->w_up_proj, moe->s_up_proj, moe->up_count, R},
                        Pg{"L0 dense gate", dn->w_dense_gate, dn->s_dense_gate, kDenseRows, H},
                        Pg{"o_proj (KDA layer)", kda->w_o, kda->s_o, H, 2048u},
                        Pg{"KDA f_a", kda->w_fa, kda->s_fa, 128u, H},
                        Pg{"KDA b", kda->w_b, kda->s_b, 16u, H},
                        Pg{"MLA kv_a", mla->w_kva, mla->s_kva, 576u, H}}) {
        for (uint32_t M : {20u, 115u}) {
            auto* out = dalloc<__nv_bfloat16>(size_t(M) * g.N);
            const uint8_t* xq = act_q(a, g.K);
            const uint8_t* xs = act_s(a, g.K);
            cs.push_back({std::string("prefill_gemm ") + g.name + " M=" + std::to_string(M), [=]() {
                return kimi::launch_mxfp8_prefill_gemm(xq, xs, g.w, g.s, out, M, g.N, g.K, nullptr);
            }, out, size_t(M) * g.N * 2u, {}});
        }
    }
    {
        // Byte-aligned activation scales (xs + 1): the fused Z2B GEMM reads 2 B scale pairs, so these calls keep the
        // scratch-decode path (their previous behavior) instead of failing; outputs stay bit-identical.
        constexpr uint32_t M = 115u;
        const size_t xsb = size_t(kMaxM) * H / 32u;
        uint8_t* xs_odd = dalloc<uint8_t>(xsb + 16u) + 1u;
        CK(cudaMemcpy(xs_odd, a.xs7, xsb, cudaMemcpyDeviceToDevice));
        auto* out = dalloc<__nv_bfloat16>(size_t(M) * (kDenseRows + 8192u));
        cs.push_back({"prefill_gemm L0 dense gate + l1_direct_qkvg M=115, byte-aligned xs", [=]() {
            return kimi::launch_mxfp8_prefill_gemm(a.xq7, xs_odd, dn->w_dense_gate, dn->s_dense_gate, out, M,
                                                   kDenseRows, H, nullptr) &&
                   kimi_v7::launch_dense_mxfp8_l1_direct_qkvg_v7(
                       a.xq7, xs_odd, kda->w_qkvg, kda->s_qkvg, out + size_t(M) * kDenseRows,
                       out + size_t(M) * (kDenseRows + 2048u), out + size_t(M) * (kDenseRows + 4096u),
                       out + size_t(M) * (kDenseRows + 6144u), M, H, nullptr);
        }, out, size_t(M) * (kDenseRows + 8192u) * 2u, {}});
    }
    for (uint32_t M : {1u, 115u, 200u}) {
        auto* out = dalloc<__nv_bfloat16>(size_t(M) * 8192u);
        cs.push_back({"prefill_v7 l1_direct_qkvg M=" + std::to_string(M), [=]() {
            return kimi_v7::launch_dense_mxfp8_l1_direct_qkvg_v7(a.xq7, a.xs7, kda->w_qkvg, kda->s_qkvg, out,
                                                                 out + size_t(M) * 2048u, out + size_t(M) * 4096u,
                                                                 out + size_t(M) * 6144u, M, H, nullptr);
        }, out, size_t(M) * 8192u * 2u, {}});
    }
    {
        // Single-tensor repack (o_proj, up_proj): Z2B decoded straight into the repacked layout, then the v7 GEMM.
        constexpr uint32_t M = 300u;
        auto* out = dalloc<__nv_bfloat16>(size_t(M) * (H + moe->up_count));
        uint8_t* stage = c.repack;
        const uint32_t upn = moe->up_count;
        cs.push_back({"prefill_v7 repack o_proj + up_proj M=300", [=]() {
            kimi_v7::Mxfp8WeightV7 w{};
            w.N = H;
            w.K = 2048u;
            w.d_w = reinterpret_cast<uint2*>(stage);
            w.d_s = reinterpret_cast<uint16_t*>(stage + size_t(H) * 2048u);
            bool ok = kimi_v7::launch_repack_mxfp8_v7(kda->w_o, kda->s_o, w, nullptr) &&
                      kimi_v7::launch_dense_mxfp8_prefill_v7(a.xq2, a.xs2, w, out, M, nullptr);
            w.N = upn;
            w.K = R;
            w.d_s = reinterpret_cast<uint16_t*>(stage + size_t(upn) * R);
            ok = ok && kimi_v7::launch_repack_mxfp8_v7(moe->w_up_proj, moe->s_up_proj, w, nullptr) &&
                 kimi_v7::launch_dense_mxfp8_prefill_v7(a.xq35, a.xs35, w, out + size_t(M) * H, M, nullptr);
            return ok;
        }, out, size_t(M) * (H + moe->up_count) * 2u, {}});
    }
    {
        auto* out = dalloc<__nv_bfloat16>(size_t(256) * moe->up_count);
        cs.push_back({"prefill_v7 l1_direct up_proj M=256", [=]() {
            return kimi_v7::launch_dense_mxfp8_l1_direct_v7(a.xq35, a.xs35, moe->w_up_proj, moe->s_up_proj, out, 256u,
                                                            moe->up_count, R, nullptr);
        }, out, size_t(256) * moe->up_count * 2u, {}});
    }
    {
        auto* out = dalloc<__nv_bfloat16>(size_t(300) * 2048u);
        cs.push_back({"prefill_gemm qkvg k-seg M=300", [=]() {
            return kimi::launch_mxfp8_prefill_gemm(a.xq7, a.xs7, kda->w_qkvg + 2048ull * H, kda->s_qkvg + 2048ull * (H / 32u),
                                                   out, 300u, 2048u, H, nullptr);
        }, out, size_t(300) * 2048u * 2u, {}});
    }
    {
        auto* out = dalloc<__nv_bfloat16>(size_t(300) * H);
        cs.push_back({"prefill_gemm o_proj (MLA layer) M=300", [=]() {
            return kimi::launch_mxfp8_prefill_gemm(a.xq2, a.xs2, mla->w_o, mla->s_o, out, 300u, H, 2048u, nullptr);
        }, out, size_t(300) * H * 2u, {}});
    }
    {
        auto* out = dalloc<__nv_bfloat16>(size_t(300) * (2048u + 4096u));
        cs.push_back({"prefill_gemm MLA g_proj + idx_wq M=300", [=]() {
            return kimi::launch_mxfp8_prefill_gemm(a.xq7, a.xs7, mla->w_g, mla->s_g, out, 300u, 2048u, H, nullptr) &&
                   kimi::launch_mxfp8_prefill_gemm(a.xq1, a.xs1, mla->w_idx_wq, mla->s_idx_wq, out + 300u * 2048u,
                                                   300u, 4096u, 1536u, nullptr);
        }, out, size_t(300) * (2048u + 4096u) * 2u, {}});
    }
    {
        auto* out = dalloc<__nv_bfloat16>(size_t(100) * (576u + 3072u));
        cs.push_back({"prefill_v7 l1_direct MLA kv_a + q_b M=100", [=]() {
            return kimi_v7::launch_dense_mxfp8_l1_direct_v7(a.xq7, a.xs7, mla->w_kva, mla->s_kva, out, 100u, 576u, H,
                                                            nullptr) &&
                   kimi_v7::launch_dense_mxfp8_l1_direct_v7(a.xq1, a.xs1, mla->w_qb, mla->s_qb, out + 100u * 576u, 100u,
                                                            3072u, 1536u, nullptr);
        }, out, size_t(100) * (576u + 3072u) * 2u, {}});
    }
    for (uint32_t M : {128u, 256u}) {
        auto* out = dalloc<__nv_bfloat16>(size_t(M) * 8192u);
        cs.push_back({"prefill_v7 l1_direct_qkvg M=" + std::to_string(M), [=]() {
            return kimi_v7::launch_dense_mxfp8_l1_direct_qkvg_v7(a.xq7, a.xs7, kda->w_qkvg, kda->s_qkvg, out,
                                                                 out + size_t(M) * 2048u, out + size_t(M) * 4096u,
                                                                 out + size_t(M) * 6144u, M, H, nullptr);
        }, out, size_t(M) * 8192u * 2u, {}});
    }
    {
        auto* out = dalloc<__nv_bfloat16>(size_t(100) * H);
        cs.push_back({"prefill_v7 l1_direct o_proj M=100", [=]() {
            return kimi_v7::launch_dense_mxfp8_l1_direct_v7(a.xq2, a.xs2, kda->w_o, kda->s_o, out, 100u, H, 2048u, nullptr);
        }, out, size_t(100) * H * 2u, {}});
    }
    {
        // Repacked multi-segment path (q, k, v, g, f_a, b): the repack reads the decoded scratch copy.
        constexpr uint32_t M = kMaxM;
        auto* out = dalloc<__nv_bfloat16>(size_t(M) * 8336u);
        uint8_t* stage = c.repack;
        cs.push_back({"prefill_v7 repack_multi + multi GEMM M=512", [=]() {
            const uint32_t n[6] = {2048u, 2048u, 2048u, 2048u, 128u, 16u};
            const std::vector<Fp8Seg> src = kda_segs(*kda, out, M);
            kimi_v7::Mxfp8RepackSeg rs[6];
            kimi_v7::Mxfp8MultiSeg ms[6];
            size_t off = 0u, row = 0u;
            for (int i = 0; i < 6; i++) {
                const size_t wb = (size_t(n[i]) * H + 255u) & ~size_t(255), sb = ((size_t(n[i]) * H / 32u) + 255u) & ~size_t(255);
                rs[i].w_l1 = src[i].w; rs[i].ws_rm = src[i].s; rs[i].N = n[i];
                rs[i].d_w = reinterpret_cast<uint2*>(stage + off);
                rs[i].d_s = reinterpret_cast<uint16_t*>(stage + off + wb);
                ms[i].d_w = rs[i].d_w; ms[i].d_s = rs[i].d_s; ms[i].N = n[i];
                ms[i].out = out + row * M;
                off += wb + sb;
                row += n[i];
            }
            return kimi_v7::launch_repack_mxfp8_multi_v7(rs, 6u, H, nullptr) &&
                   kimi_v7::launch_dense_mxfp8_multi_v7(a.xq7, a.xs7, ms, 6u, M, H, nullptr);
        }, out, size_t(M) * 8336u * 2u, {}});
    }
    {
        // MLA input segments (q_a, kv_a, g, wk from Z2B; weights_proj still MXFP8) through the same repack path.
        constexpr uint32_t M = 256u;
        auto* out = dalloc<__nv_bfloat16>(size_t(M) * kMlaInN);
        uint8_t* stage = c.repack;
        cs.push_back({"prefill_v7 repack_multi MLA in 5-seg M=256", [=]() {
            const std::vector<Fp8Seg> src = mla_in_segs(*mla, out, M, true);
            const uint32_t n = uint32_t(src.size());
            kimi_v7::Mxfp8RepackSeg rs[5];
            kimi_v7::Mxfp8MultiSeg ms[5];
            size_t off = 0u;
            for (uint32_t i = 0; i < n; i++) {
                const size_t wb = (size_t(src[i].N) * H + 255u) & ~size_t(255);
                const size_t sb = ((size_t(src[i].N) * H / 32u) + 255u) & ~size_t(255);
                rs[i].w_l1 = src[i].w; rs[i].ws_rm = src[i].s; rs[i].N = src[i].N;
                rs[i].d_w = reinterpret_cast<uint2*>(stage + off);
                rs[i].d_s = reinterpret_cast<uint16_t*>(stage + off + wb);
                ms[i].d_w = rs[i].d_w; ms[i].d_s = rs[i].d_s; ms[i].N = src[i].N;
                ms[i].out = src[i].out;
                off += wb + sb;
            }
            return kimi_v7::launch_repack_mxfp8_multi_v7(rs, n, H, nullptr) &&
                   kimi_v7::launch_dense_mxfp8_multi_v7(a.xq7, a.xs7, ms, n, M, H, nullptr);
        }, out, size_t(M) * kMlaInN * 2u, {}});
    }
}

bool run_cases(std::vector<Case>& cs, bool record) {
    bool ok = true;
    for (Case& k : cs) {
        if (g_only && k.name.find(g_only) == std::string::npos) continue;
        if (g_verbose) std::printf("  .. %s\n", k.name.c_str()), std::fflush(stdout);
        CK(cudaMemset(k.out, 0xFF, k.out_bytes));  // NaN poison
        const bool launched = k.run();
        const cudaError_t err = cudaDeviceSynchronize();
        std::vector<uint8_t> h(k.out_bytes);
        CK(cudaMemcpy(h.data(), k.out, k.out_bytes, cudaMemcpyDeviceToHost));
        if (!launched || err != cudaSuccess) {
            std::printf("  [FAIL] %s: launch failed (%s)\n", k.name.c_str(), cudaGetErrorString(err));
            cudaGetLastError();
            ok = false;
            continue;
        }
        if (record) {
            k.ref = std::move(h);
            continue;
        }
        size_t bad = 0;
        const auto* a = reinterpret_cast<const uint16_t*>(h.data());
        const auto* b = reinterpret_cast<const uint16_t*>(k.ref.data());
        for (size_t i = 0; i < k.out_bytes / 2u; i++) bad += (a[i] != b[i]);
        std::printf("  [%s] %-44s %zu / %zu BF16 outputs differ\n", bad ? "FAIL" : "PASS", k.name.c_str(), bad,
                    k.out_bytes / 2u);
        ok &= (bad == 0u);
    }
    return ok;
}

// Average microseconds per call of fn(i) over i in [0, n), repeated `iters` times after one warm-up pass.
double time_loop(uint32_t n, int iters, const std::function<void(uint32_t)>& fn) {
    cudaEvent_t t0, t1;
    CK(cudaEventCreate(&t0));
    CK(cudaEventCreate(&t1));
    for (uint32_t i = 0; i < n; i++) fn(i);
    CK(cudaEventRecord(t0));
    for (int it = 0; it < iters; it++) for (uint32_t i = 0; i < n; i++) fn(i);
    CK(cudaEventRecord(t1));
    CK(cudaEventSynchronize(t1));
    CK(cudaGetLastError());
    float ms = 0.0f;
    CK(cudaEventElapsedTime(&ms, t0, t1));
    cudaEventDestroy(t0);
    cudaEventDestroy(t1);
    return double(ms) * 1000.0 / double(iters) / double(n);
}

// The engine's comm-wait decode L2 prefetch (multi_cta_wait_peers): prefetch.global.L2::evict_normal of every
// 128 B line of the turbo_l2_prefetch_target range, issued right before the GEMV.
__global__ void pf_issue_kernel(const uint8_t* __restrict__ p, uint32_t bytes) {
    for (uint32_t off = (blockIdx.x * blockDim.x + threadIdx.x) * 128u; off < bytes; off += gridDim.x * blockDim.x * 128u) {
        asm volatile("prefetch.global.L2::evict_normal [%0];" :: "l"(p + off));
    }
}

void engine_prefetch(const void* w, uint32_t raw_bytes) {
    const void* p = w;
    uint32_t b = std::min<uint32_t>(4u << 20, raw_bytes);  // DECODE_L2_PREFETCH_BYTES
    kimi::turbo_l2_prefetch_target(p, b);                  // Z2B keys: the panel records
    pf_issue_kernel<<<48, 224>>>(static_cast<const uint8_t*>(p), b);
}

struct Timings {
    double kda[3] = {}, o[3] = {}, lm[3] = {};     // M = 1, 6, 16
    double up[3] = {}, up_pf[3] = {}, gu[3] = {};  // MoE up_proj (cold / behind the L2 prefetch), dense gate+up
    double up_w[3] = {};                           // wide: M = 24 / 48 / 64
    double pf_up = 0.0;                            // launch_mxfp8_prefill_gemm, M = 512
    double kda_split[3] = {};                      // Z2B q/k/v/g + MXFP8 f_a/b (after compression only)
    double kda_w[3] = {}, o_w[3] = {}, lm_w[3] = {};  // wide: M = 24 / 48 / 64
    double mla_in[3] = {}, mla_qb[3] = {};                // MLA input 4-seg (Z2B), q_b (relocated MXFP8)
    double mla_in_w[3] = {};                              // wide: M = 24 / 48 / 64
    double pf_qkvg = 0.0, pf_o = 0.0, pf_mla = 0.0;       // launch_mxfp8_prefill_gemm, M = 512
};

constexpr uint32_t kMs[3] = {1u, 6u, 16u};
constexpr uint32_t kWide[3] = {24u, 48u, 64u};

// MoE up_proj and dense gate+up timings (us per launch); `moe` lists every MoE layer position.
void time_moe_dense(const Ctx& c, int iters, Timings& t, const std::vector<uint32_t>& moe, __nv_bfloat16* out) {
    const auto& Ls = *c.layers;
    const LoadedLayer& Ld = Ls[c.dense];
    const Acts a = c.a;
    const uint32_t n = uint32_t(moe.size());
    auto up = [&](uint32_t i, uint32_t M) {
        const auto s = up_seg(Ls[moe[i]], out);
        kimi::launch_mxfp8_gemv_multi(a.xq35, a.xs35, s.data(), 1u, R, nullptr, M, nullptr, nullptr);
    };
    auto pf_up = [&](uint32_t i) { engine_prefetch(Ls[moe[i]].w_up_proj, Ls[moe[i]].up_count * R); };
    for (int mi = 0; mi < 3; mi++) {
        const uint32_t M = kMs[mi];
        t.up[mi] = time_loop(n, iters, [&](uint32_t i) { up(i, M); });
        // GEMV behind the prefetch = (prefetch + GEMV) - prefetch alone.
        t.up_pf[mi] = time_loop(n, iters, [&](uint32_t i) { pf_up(i); up(i, M); }) - time_loop(n, iters, pf_up);
        t.gu[mi] = time_loop(1u, iters * 4, [&](uint32_t) {
            const auto s = dense_gu_segs(Ld, out, M);
            kimi::launch_mxfp8_gemv_multi(a.xq7, a.xs7, s.data(), 2u, H, nullptr, M, nullptr, nullptr);
        });
        const uint32_t W = kWide[mi];
        t.up_w[mi] = time_loop(n, std::max(1, iters / 2), [&](uint32_t i) { up(i, W); });
    }
    t.pf_up = time_loop(n, 1, [&](uint32_t i) {
        const LoadedLayer& L = Ls[moe[i]];
        kimi::launch_mxfp8_prefill_gemm(a.xq35, a.xs35, L.w_up_proj, L.s_up_proj, out, kMaxM, L.up_count, R, nullptr);
    });
}

void time_all(const Ctx& c, int iters, Timings& t, const std::vector<std::pair<uint8_t*, uint8_t*>>* fab_raw) {
    const auto& Ls = *c.layers;
    std::vector<uint32_t> kda, all, mla, moe;
    for (uint32_t l = 0; l < Ls.size(); l++) {
        all.push_back(l);
        if (!Ls[l].is_mla && Ls[l].w_qkvg) kda.push_back(l);
        if (Ls[l].is_mla && Ls[l].w_qa) mla.push_back(l);
        if (!Ls[l].is_dense_ffn && Ls[l].w_down_proj) moe.push_back(l);
    }
    auto mla_gemv = [&](uint32_t l, uint32_t M, int which, __nv_bfloat16* o) {  // 0: input, 1: q_b
        const auto s = which == 0 ? mla_in_segs(Ls[l], o, M) : mla_q_segs(Ls[l], o, M, false);
        const uint32_t K = which == 0 ? H : 1536u;
        kimi::launch_mxfp8_gemv_multi(which == 0 ? c.a.xq7 : c.a.xq1, which == 0 ? c.a.xs7 : c.a.xs1, s.data(),
                                      uint32_t(s.size()), K, nullptr, M, nullptr, nullptr);
    };
    const size_t out_elems = std::max(size_t(64) * std::max(c.vocab, 8336u), size_t(kMaxM) * 8192u);
    auto* out = dalloc<__nv_bfloat16>(out_elems);
    const Acts a = c.a;
    for (int mi = 0; mi < 3; mi++) {
        const uint32_t M = kMs[mi];
        t.kda[mi] = time_loop(uint32_t(kda.size()), iters, [&](uint32_t i) {
            const auto s = kda_segs(Ls[kda[i]], out, M);
            kimi::launch_mxfp8_gemv_multi(a.xq7, a.xs7, s.data(), 6u, H, nullptr, M, nullptr, nullptr);
        });
        if (fab_raw) {
            t.kda_split[mi] = time_loop(uint32_t(kda.size()), iters, [&](uint32_t i) {
                const auto s = kda_segs(Ls[kda[i]], out, M);
                std::vector<Fp8Seg> raw2 = {s[4], s[5]};
                raw2[0].w = (*fab_raw)[i].first;  raw2[0].s = (*fab_raw)[i].first + 128u * H;
                raw2[1].w = (*fab_raw)[i].second; raw2[1].s = (*fab_raw)[i].second + 16u * H;
                kimi::launch_mxfp8_gemv_multi(a.xq7, a.xs7, s.data(), 4u, H, nullptr, M, nullptr, nullptr);
                kimi::launch_mxfp8_gemv_multi(a.xq7, a.xs7, raw2.data(), 2u, H, nullptr, M, nullptr, nullptr);
            });
        }
        t.o[mi] = time_loop(uint32_t(all.size()), iters, [&](uint32_t i) {
            const Fp8Seg s{Ls[all[i]].w_o, Ls[all[i]].s_o, out, H};
            kimi::launch_mxfp8_gemv_multi(a.xq2, a.xs2, &s, 1u, 2048u, nullptr, M, nullptr, nullptr);
        });
        t.lm[mi] = time_loop(1u, iters * 4, [&](uint32_t) {
            const Fp8Seg s{c.w_lm, c.s_lm, out, c.vocab};
            kimi::launch_mxfp8_gemv_multi(a.xq7, a.xs7, &s, 1u, H, nullptr, M, nullptr, nullptr);
        });
        t.mla_in[mi] = time_loop(uint32_t(mla.size()), iters, [&](uint32_t i) { mla_gemv(mla[i], M, 0, out); });
        t.mla_qb[mi] = time_loop(uint32_t(mla.size()), iters, [&](uint32_t i) { mla_gemv(mla[i], M, 1, out); });
        const uint32_t W = kWide[mi];
        t.mla_in_w[mi] = time_loop(uint32_t(mla.size()), std::max(1, iters / 2), [&](uint32_t i) {
            mla_gemv(mla[i], W, 0, out);
        });
        t.kda_w[mi] = time_loop(uint32_t(kda.size()), std::max(1, iters / 2), [&](uint32_t i) {
            const auto s = kda_segs(Ls[kda[i]], out, W);
            kimi::launch_mxfp8_gemv_multi(a.xq7, a.xs7, s.data(), 6u, H, nullptr, W, nullptr, nullptr);
        });
        t.o_w[mi] = time_loop(uint32_t(all.size()), std::max(1, iters / 2), [&](uint32_t i) {
            const Fp8Seg s{Ls[all[i]].w_o, Ls[all[i]].s_o, out, H};
            kimi::launch_mxfp8_gemv_multi(a.xq2, a.xs2, &s, 1u, 2048u, nullptr, W, nullptr, nullptr);
        });
        t.lm_w[mi] = time_loop(1u, iters * 2, [&](uint32_t) {
            const Fp8Seg s{c.w_lm, c.s_lm, out, c.vocab};
            kimi::launch_mxfp8_gemv_multi(a.xq7, a.xs7, &s, 1u, H, nullptr, W, nullptr, nullptr);
        });
    }
    t.pf_qkvg = time_loop(uint32_t(kda.size()), 1, [&](uint32_t i) {
        kimi::launch_mxfp8_prefill_gemm(a.xq7, a.xs7, Ls[kda[i]].w_qkvg, Ls[kda[i]].s_qkvg, out, kMaxM, 8192u, H, nullptr);
    });
    t.pf_o = time_loop(uint32_t(all.size()), 1, [&](uint32_t i) {
        kimi::launch_mxfp8_prefill_gemm(a.xq2, a.xs2, Ls[all[i]].w_o, Ls[all[i]].s_o, out, kMaxM, H, 2048u, nullptr);
    });
    t.pf_mla = time_loop(uint32_t(mla.size()), 1, [&](uint32_t i) {  // every compressed MLA tensor, M = 512
        for (const Fp8Seg& sg : mla_in_segs(Ls[mla[i]], out, kMaxM)) {
            kimi::launch_mxfp8_prefill_gemm(a.xq7, a.xs7, sg.w, sg.s, out, kMaxM, sg.N, H, nullptr);
        }
    });
    time_moe_dense(c, iters, t, moe, out);
    cudaFree(out);
}

void print_moe_dense(const Timings& r, const Timings& z, uint32_t n_moe) {
    std::printf("\n=== MoE up_proj (all %u MoE layers in sequence) and layer-0 dense gate+up, us per launch: MXFP8 -> Z2B ===\n",
                n_moe);
    for (int mi = 0; mi < 3; mi++) {
        const double dup = z.up[mi] - r.up[mi], pup = z.up_pf[mi] - r.up_pf[mi], dgu = z.gu[mi] - r.gu[mi];
        std::printf("  M=%-2u up cold %6.2f -> %6.2f (%+5.2f us x %u = %+.3f ms) | behind L2 prefetch %6.2f -> %6.2f "
                    "(%+5.2f us x %u = %+.3f ms)\n", kMs[mi], r.up[mi], z.up[mi], dup, n_moe, dup * n_moe / 1000.0,
                    r.up_pf[mi], z.up_pf[mi], pup, n_moe, pup * n_moe / 1000.0);
        std::printf("       dense gate+up %6.1f -> %6.1f (%+6.2f us); step (prefetched up + dense) %+.3f ms, (cold) %+.3f ms\n",
                    r.gu[mi], z.gu[mi], dgu, (pup * n_moe + dgu) / 1000.0, (dup * n_moe + dgu) / 1000.0);
    }
    for (int mi = 0; mi < 3; mi++) {
        std::printf("  wide M=%-2u: up %6.2f -> %6.2f (%.3fx) | step %+.3f ms\n", kWide[mi], r.up_w[mi], z.up_w[mi],
                    r.up_w[mi] / z.up_w[mi], (z.up_w[mi] - r.up_w[mi]) * n_moe / 1000.0);
    }
    std::printf("  prefill M=512: up %7.1f -> %7.1f us/layer (Z2B decoded into the scratch)\n", r.pf_up, z.pf_up);
}

void print_timings(const Timings& r, const Timings& z, uint32_t n_kda, uint32_t n_mla, uint32_t n_all) {
    std::printf("\n=== Decode GEMV, all layers in sequence (cold weights), us per launch: MXFP8 -> Z2B ===\n");
    for (int mi = 0; mi < 3; mi++) {
        const double dk = r.kda[mi] - z.kda[mi], ds = r.kda[mi] - z.kda_split[mi];
        const double dop = r.o[mi] - z.o[mi], dl = r.lm[mi] - z.lm[mi];
        std::printf("  M=%-2u KDA 6-seg fused %7.1f -> %7.1f (%+6.1f us/layer, %.3fx) | split Z2B4+MXFP8-2 %7.1f "
                    "(%+6.1f us/layer, %.3fx)\n", kMs[mi], r.kda[mi], z.kda[mi], -dk, r.kda[mi] / z.kda[mi],
                    z.kda_split[mi], -ds, r.kda[mi] / z.kda_split[mi]);
        std::printf("       o_proj           %7.1f -> %7.1f (%+6.1f us/layer, %.3fx) | lm_head %7.1f -> %7.1f "
                    "(%+6.1f us, %.3fx)\n", r.o[mi], z.o[mi], -dop, r.o[mi] / z.o[mi], r.lm[mi], z.lm[mi], -dl,
                    r.lm[mi] / z.lm[mi]);
        const double dmi = r.mla_in[mi] - z.mla_in[mi], dqb = r.mla_qb[mi] - z.mla_qb[mi];
        std::printf("       MLA in 4-seg     %7.1f -> %7.1f (%+6.1f us/layer, %.3fx) | q_b (MXFP8, relocated) %5.1f -> "
                    "%5.1f (%+5.1f us)\n", r.mla_in[mi], z.mla_in[mi], -dmi, r.mla_in[mi] / z.mla_in[mi], r.mla_qb[mi],
                    z.mla_qb[mi], -dqb);
        std::printf("       MLA dense (in + q_b, decode graph): %+.1f us/layer x %u = %+.3f ms/step\n", -(dmi + dqb),
                    n_mla, -double(n_mla) * (dmi + dqb) / 1000.0);
        const double step = (double(n_kda) * dk + double(n_all) * dop + double(n_mla) * (dmi + dqb) + dl) / 1000.0;
        std::printf("       projected saving per decode step: %.3f ms (%u x KDA + %u x o_proj + %u x MLA in/q_b + "
                    "lm_head)\n", step, n_kda, n_all, n_mla);
    }
    std::printf("\n=== Wide verification (explicit 17..64 rows: multi-tile Z2B kernel) ===\n");
    for (int mi = 0; mi < 3; mi++) {
        const double dk = double(n_kda) * (z.kda_w[mi] - r.kda_w[mi]) / 1000.0;
        const double dop = double(n_all) * (z.o_w[mi] - r.o_w[mi]) / 1000.0;
        const double dl = (z.lm_w[mi] - r.lm_w[mi]) / 1000.0;
        std::printf("  M=%-2u KDA 6-seg %7.1f -> %7.1f us/layer (%.3fx) | o_proj %6.1f -> %6.1f (%.3fx) | lm_head "
                    "%7.1f -> %7.1f (%.3fx) | step %+.3f ms\n", kWide[mi], r.kda_w[mi], z.kda_w[mi],
                    r.kda_w[mi] / z.kda_w[mi], r.o_w[mi], z.o_w[mi], r.o_w[mi] / z.o_w[mi], r.lm_w[mi], z.lm_w[mi],
                    r.lm_w[mi] / z.lm_w[mi], dk + dop + dl);
        std::printf("       MLA in 4-seg %7.1f -> %7.1f us/layer (%.3fx) | %u layers %+.3f ms\n", r.mla_in_w[mi],
                    z.mla_in_w[mi], r.mla_in_w[mi] / z.mla_in_w[mi], n_mla,
                    double(n_mla) * (z.mla_in_w[mi] - r.mla_in_w[mi]) / 1000.0);
    }
    std::printf("\n=== Prefill GEMM M=512 (Z2B decoded into the stream scratch first) ===\n");
    std::printf("  qkvg 8192x7168 %8.1f -> %8.1f us/layer (+%.1f us decode)\n", r.pf_qkvg, z.pf_qkvg, z.pf_qkvg - r.pf_qkvg);
    std::printf("  o_proj         %8.1f -> %8.1f us/layer (+%.1f us decode)\n", r.pf_o, z.pf_o, z.pf_o - r.pf_o);
    std::printf("  MLA in 4 tens. %8.1f -> %8.1f us/layer (+%.1f us decode)\n", r.pf_mla, z.pf_mla, z.pf_mla - r.pf_mla);
}

// --placement: the same bytes timed from the engine's memory (pack_v6 / HOST_NUMA VMM arenas) and from cudaMalloc.
struct Placement {
    std::vector<std::vector<Fp8Seg>> raw_kda;  // cudaMalloc copies of every KDA 6-segment launch (before compression)
    std::vector<void*> bufs;
};

void place_raw_kda(const Ctx& c, Placement& pl, __nv_bfloat16* out) {
    for (const auto& L : *c.layers) {
        if (L.is_mla || !L.w_qkvg) continue;
        std::vector<Fp8Seg> segs = kda_segs(L, out, 16u);
        for (auto& sg : segs) {
            const size_t wb = size_t(sg.N) * H, sb = wb / 32u;
            uint8_t* d = dalloc<uint8_t>(wb + sb + 256u);
            CK(cudaMemcpy(d, sg.w, wb, cudaMemcpyDefault));
            CK(cudaMemcpy(d + ((wb + 255u) & ~size_t(255)), sg.s, sb, cudaMemcpyDefault));
            sg.w = d;
            sg.s = d + ((wb + 255u) & ~size_t(255));
            pl.bufs.push_back(d);
        }
        pl.raw_kda.push_back(segs);
    }
}

// cudaMalloc copy of the Z2B tensor behind `v` (a registered view or sub-view of a blob starting 256 B before
// the panels of its first row tile).
kimi_z2b::Z2bView place_z2b(const kimi_z2b::Z2bView& full, Placement& pl) {
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(full.panels) - kimi_z2b::Z2B_ALIGN;
    kimi_z2b::Z2bHeader h;
    CK(cudaMemcpy(&h, blob, sizeof(h), cudaMemcpyDefault));
    const size_t total = kimi_z2b::z2b_layout(h).total;
    uint8_t* d = dalloc<uint8_t>(total);
    CK(cudaMemcpy(d, blob, total, cudaMemcpyDefault));
    pl.bufs.push_back(d);
    return kimi_z2b::z2b_view_from_blob(d, h);
}

void time_placement(const Ctx& c, const Placement& pl, int iters) {
    const auto& Ls = *c.layers;
    std::vector<std::vector<kimi::Z2bSeg>> zk_arena, zk_dev;
    std::vector<kimi::Z2bSeg> zo_arena, zo_dev;
    Placement own;
    auto* out = dalloc<__nv_bfloat16>(size_t(16) * std::max(c.vocab, 8336u));
    for (const auto& L : Ls) {
        kimi_z2b::Z2bView v{};
        if (kimi::z2b_resolve(L.w_o, L.s_o, H, 2048u, &v) == 1) {
            zo_arena.push_back({v, out});
            zo_dev.push_back({place_z2b(v, own), out});
        }
        if (L.is_mla || !L.w_qkvg) continue;
        std::vector<kimi::Z2bSeg> a, d;
        kimi_z2b::Z2bView q{}, fa{}, b{};
        if (kimi::z2b_resolve(L.w_qkvg, L.s_qkvg, 8192u, H, &q) != 1 || kimi::z2b_resolve(L.w_fa, L.s_fa, 128u, H, &fa) != 1 ||
            kimi::z2b_resolve(L.w_b, L.s_b, 16u, H, &b) != 1) {
            continue;
        }
        const kimi_z2b::Z2bView qd = place_z2b(q, own), fad = place_z2b(fa, own), bd = place_z2b(b, own);
        for (uint32_t i = 0; i < 4u; i++) {
            a.push_back({kimi_z2b::z2b_subview(q, i * 2048u, 2048u), out + size_t(16) * 2048u * i});
            d.push_back({kimi_z2b::z2b_subview(qd, i * 2048u, 2048u), out + size_t(16) * 2048u * i});
        }
        a.push_back({fa, out + 16u * 8192u});
        a.push_back({b, out + 16u * 8320u});
        d.push_back({fad, out + 16u * 8192u});
        d.push_back({bd, out + 16u * 8320u});
        zk_arena.push_back(a);
        zk_dev.push_back(d);
    }
    kimi_z2b::Z2bView lmv{};
    const bool lm = kimi::z2b_resolve(c.w_lm, c.s_lm, c.vocab, H, &lmv) == 1;
    const kimi_z2b::Z2bView lmd = lm ? place_z2b(lmv, own) : lmv;
    std::printf("\n=== Placement (us per launch): MXFP8 pack VMM | MXFP8 cudaMalloc | Z2B HOST_NUMA arena | Z2B cudaMalloc ===\n");
    const Acts a = c.a;
    for (uint32_t M : kMs) {
        const double rv = 0.0;
        (void)rv;
        const double rd = time_loop(uint32_t(pl.raw_kda.size()), iters, [&](uint32_t i) {
            std::vector<Fp8Seg> s = pl.raw_kda[i];
            for (int k = 0; k < 6; k++) s[k].out = out + size_t(16) * (k < 4 ? 2048u * k : (k == 4 ? 8192u : 8320u));
            kimi::launch_mxfp8_gemv_multi(a.xq7, a.xs7, s.data(), 6u, H, nullptr, M, nullptr, nullptr);
        });
        const double za = time_loop(uint32_t(zk_arena.size()), iters, [&](uint32_t i) {
            kimi::launch_z2b_mxfp8_gemv_multi(a.xq7, a.xs7, zk_arena[i].data(), 6u, H, nullptr, M, nullptr);
        });
        const double zd = time_loop(uint32_t(zk_dev.size()), iters, [&](uint32_t i) {
            kimi::launch_z2b_mxfp8_gemv_multi(a.xq7, a.xs7, zk_dev[i].data(), 6u, H, nullptr, M, nullptr);
        });
        const double oa = time_loop(uint32_t(zo_arena.size()), iters, [&](uint32_t i) {
            kimi::launch_z2b_mxfp8_gemv_multi(a.xq2, a.xs2, &zo_arena[i], 1u, 2048u, nullptr, M, nullptr);
        });
        const double od = time_loop(uint32_t(zo_dev.size()), iters, [&](uint32_t i) {
            kimi::launch_z2b_mxfp8_gemv_multi(a.xq2, a.xs2, &zo_dev[i], 1u, 2048u, nullptr, M, nullptr);
        });
        double la = 0.0, ld = 0.0;
        if (lm) {
            const kimi::Z2bSeg sa{lmv, out}, sd{lmd, out};
            la = time_loop(1u, iters * 4, [&](uint32_t) { kimi::launch_z2b_mxfp8_gemv_multi(a.xq7, a.xs7, &sa, 1u, H, nullptr, M, nullptr); });
            ld = time_loop(1u, iters * 4, [&](uint32_t) { kimi::launch_z2b_mxfp8_gemv_multi(a.xq7, a.xs7, &sd, 1u, H, nullptr, M, nullptr); });
        }
        std::printf("  M=%-2u KDA 6-seg: MXFP8 cudaMalloc %7.1f | Z2B arena %7.1f | Z2B cudaMalloc %7.1f\n"
                    "       o_proj:    Z2B arena %6.1f | Z2B cudaMalloc %6.1f;  lm_head: Z2B arena %7.1f | Z2B cudaMalloc %7.1f\n",
                    M, rd, za, zd, oa, od, la, ld);
    }
    // Wide rows: 16-row Z2B tiles (the hook) vs Z2B decoded into a cudaMalloc scratch + one MXFP8 wide launch.
    uint8_t* scr = dalloc<uint8_t>(size_t(std::max(c.vocab, 8336u)) * (H + H / 32u) + 16u * 256u);
    auto* wout = dalloc<__nv_bfloat16>(size_t(64) * std::max(c.vocab, 8336u));
    auto decode_to = [&](const std::vector<kimi::Z2bSeg>& zs, std::vector<Fp8Seg>& fs, uint32_t K) {
        size_t off = 0u;
        fs.clear();
        for (const auto& z : zs) {
            uint8_t* w = scr + off;
            uint8_t* sc = w + ((size_t(z.w.N) * K + 255u) & ~size_t(255));
            kimi::launch_z2b_mxfp8_decode_l1(z.w, w, sc, nullptr);
            fs.push_back({w, sc, z.out, z.w.N});
            off += ((size_t(z.w.N) * K + 255u) & ~size_t(255)) + ((size_t(z.w.N) * K / 32u + 255u) & ~size_t(255));
        }
    };
    std::printf("\n=== Wide rows (us per launch): MXFP8 pack | MXFP8 cudaMalloc | Z2B 16-row tiles | Z2B decode->scratch+MXFP8 ===\n");
    for (uint32_t W : kWide) {
        std::vector<Fp8Seg> fs;
        const double rd = time_loop(uint32_t(pl.raw_kda.size()), std::max(1, iters / 2), [&](uint32_t i) {
            std::vector<Fp8Seg> s = pl.raw_kda[i];
            for (int k = 0; k < 6; k++) s[k].out = wout + size_t(W) * (k < 4 ? 2048u * k : (k == 4 ? 8192u : 8320u));
            kimi::launch_mxfp8_gemv_multi(a.xq7, a.xs7, s.data(), 6u, H, nullptr, W, nullptr, nullptr);
        });
        const double dz = time_loop(uint32_t(zk_dev.size()), std::max(1, iters / 2), [&](uint32_t i) {
            std::vector<kimi::Z2bSeg> zs = zk_dev[i];
            for (int k = 0; k < 6; k++) zs[k].out = wout + size_t(W) * (k < 4 ? 2048u * k : (k == 4 ? 8192u : 8320u));
            decode_to(zs, fs, H);
            kimi::launch_mxfp8_gemv_multi(a.xq7, a.xs7, fs.data(), 6u, H, nullptr, W, nullptr, nullptr);
        });
        double od = 0.0, ld = 0.0;
        if (W == 48u) {
            od = time_loop(uint32_t(zo_dev.size()), std::max(1, iters / 2), [&](uint32_t i) {
                std::vector<kimi::Z2bSeg> zs{{zo_dev[i].w, wout}};
                decode_to(zs, fs, 2048u);
                kimi::launch_mxfp8_gemv_multi(a.xq2, a.xs2, fs.data(), 1u, 2048u, nullptr, W, nullptr, nullptr);
            });
            if (lm) {
                ld = time_loop(1u, iters, [&](uint32_t) {
                    std::vector<kimi::Z2bSeg> zs{{lmd, wout}};
                    decode_to(zs, fs, H);
                    kimi::launch_mxfp8_gemv_multi(a.xq7, a.xs7, fs.data(), 1u, H, nullptr, W, nullptr, nullptr);
                });
            }
        }
        std::printf("  M=%-2u KDA 6-seg: MXFP8 cudaMalloc %7.1f | Z2B decode+MXFP8 %7.1f", W, rd, dz);
        if (W == 48u) std::printf("  | o_proj decode+MXFP8 %6.1f | lm_head decode+MXFP8 %7.1f", od, ld);
        std::printf("\n");
    }
    cudaFree(scr);
    cudaFree(wout);
    for (void* p : own.bufs) cudaFree(p);
    cudaFree(out);
}

// Decode graph compatibility: capture the d_state-driven KDA 6-segment, o_proj, lm_head, MoE down / up and dense
// {gate, up} GEMVs through the hooks into a CUDA graph, replay it and compare with direct launches; the Z2B -> MXFP8
// decode must refuse capture.
bool graph_capture_ok(const Ctx& c) {
    const LoadedLayer& L = (*c.layers)[c.kda];
    const LoadedLayer& Lm = (*c.layers)[c.moe];
    const LoadedLayer& Ld = (*c.layers)[c.dense];
    const LoadedLayer& Lq = (*c.layers)[c.mla];
    const size_t o_moe = size_t(16) * (8336u + H + c.vocab);
    const size_t o_mla = o_moe + size_t(16) * (Lm.down_count + Lm.up_count + 2u * kDenseRows);
    const size_t n_out = o_mla + size_t(16) * kMlaInN;
    // Mixed MLA input launch: 4 Z2B segments (q_a, kv_a, g_proj, indexer wk) + indexer weights_proj (MXFP8).
    const auto mla5 = mla_in_segs(Lq, nullptr, 16u, true);
    uint32_t mla5_z = 0u, mla5_raw = 0u;
    for (const Fp8Seg& sg : mla5) {
        kimi_z2b::Z2bView v{};
        const int k = kimi::z2b_resolve(sg.w, sg.s, sg.N, H, &v);
        mla5_z += (k == 1) ? 1u : 0u;
        mla5_raw += (k == 0) ? 1u : 0u;
    }
    const bool mla5_mixed = mla5.size() == 5u && mla5_z == 4u && mla5_raw == 1u;
    auto* ref = dalloc<__nv_bfloat16>(n_out);
    auto* got = dalloc<__nv_bfloat16>(n_out);
    auto enqueue = [&](__nv_bfloat16* o, cudaStream_t st) {
        const auto s = kda_segs(L, o, 16u);
        const Fp8Seg os{L.w_o, L.s_o, o + 16u * 8336u, H};
        const Fp8Seg ls{c.w_lm, c.s_lm, o + 16u * (8336u + H), c.vocab};
        const auto ds = down_seg(Lm, o + o_moe);
        const auto us = up_seg(Lm, o + o_moe + 16u * Lm.down_count);
        const auto gs = dense_gu_segs(Ld, o + o_moe + 16u * (Lm.down_count + Lm.up_count), 16u);
        const auto ms = mla_in_segs(Lq, o + o_mla, 16u, true);
        return kimi::launch_mxfp8_gemv_multi(c.a.xq7, c.a.xs7, ms.data(), uint32_t(ms.size()), H, c.d_state, 16u,
                                             nullptr, st) &&
               kimi::launch_mxfp8_gemv_multi(c.a.xq7, c.a.xs7, s.data(), 6u, H, c.d_state, 16u, nullptr, st) &&
               kimi::launch_mxfp8_gemv_multi(c.a.xq2, c.a.xs2, &os, 1u, 2048u, c.d_state, 16u, nullptr, st) &&
               kimi::launch_mxfp8_gemv_multi(c.a.xq7, c.a.xs7, &ls, 1u, H, c.d_state, 16u, nullptr, st) &&
               kimi::launch_mxfp8_gemv_multi(c.a.xq7, c.a.xs7, ds.data(), 1u, H, c.d_state, 16u, nullptr, st) &&
               kimi::launch_mxfp8_gemv_multi(c.a.xq35, c.a.xs35, us.data(), 1u, R, c.d_state, 16u, nullptr, st) &&
               kimi::launch_mxfp8_gemv_multi(c.a.xq7, c.a.xs7, gs.data(), 2u, H, c.d_state, 16u, nullptr, st);
    };
    cudaStream_t st;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    CK(cudaMemset(ref, 0xFF, n_out * 2u));
    CK(cudaMemset(got, 0xFF, n_out * 2u));
    bool ok = enqueue(ref, st);
    CK(cudaStreamSynchronize(st));
    cudaGraph_t g = nullptr;
    cudaGraphExec_t ge = nullptr;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed));
    ok = enqueue(got, st) && ok;
    // Prefill-only decode into the scratch must refuse to be recorded (and must not break the capture).
    const uint8_t* w = L.w_o;
    const uint8_t* sc = L.s_o;
    uint32_t rows = H;
    const bool refused = !kimi::turbo_materialize_l1(&w, &sc, &rows, 1u, 2048u, st);
    CK(cudaStreamEndCapture(st, &g));
    CK(cudaGraphInstantiate(&ge, g, 0));
    for (int i = 0; i < 3; i++) CK(cudaGraphLaunch(ge, st));
    CK(cudaStreamSynchronize(st));
    std::vector<uint16_t> a(n_out), b(n_out);
    CK(cudaMemcpy(a.data(), ref, n_out * 2u, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(b.data(), got, n_out * 2u, cudaMemcpyDeviceToHost));
    size_t bad = 0;
    for (size_t i = 0; i < n_out; i++) bad += (a[i] != b[i]);
    cudaGraphExecDestroy(ge);
    cudaGraphDestroy(g);
    cudaStreamDestroy(st);
    cudaFree(ref);
    cudaFree(got);
    size_t bad_mla = 0;
    for (size_t i = o_mla; i < n_out; i++) bad_mla += (a[i] != b[i]);
    // Rows 0..5 of the MLA slab must be written (not the 0xFFFF canary) so the parity check is not vacuous.
    size_t mla_written = 0;
    for (uint32_t sg = 0; sg < 5u; sg++) {
        const uint32_t off = sg == 0u ? 0u : sg == 1u ? 1536u : sg == 2u ? 2112u : sg == 3u ? 4160u : 4288u;
        const uint32_t n = sg == 0u ? 1536u : sg == 1u ? 576u : sg == 2u ? 2048u : sg == 3u ? 128u : 32u;
        for (size_t i = 0; i < size_t(6) * n; i++) mla_written += (a[o_mla + size_t(16) * off + i] != 0xFFFFu);
    }
    ok = ok && bad == 0u && refused && mla5_mixed && mla_written > 0u;
    std::printf("  [%s] CUDA graph capture + 3 replays of MLA 5-seg (%u Z2B + %u MXFP8) / KDA 6-seg / o_proj / lm_head / "
                "MoE down, up / dense gate+up (d_state M=6): %zu of %zu differ (MLA slab %zu, %zu written); scratch "
                "decode %s under capture\n", ok ? "PASS" : "FAIL", mla5_z, mla5_raw, bad, n_out, bad_mla, mla_written,
                refused ? "refused" : "NOT refused");
    return ok;
}

// The decode L2 prefetch hooks (post_attn_prefetch, pf_up) must land in the Z2B panel records of the new keys, and
// the layer-0 dense {gate, up} pair must exceed the decode scratch (prefill decodes it one tensor at a time) while
// the KDA qkvg set fits.
bool hooks_ok(const Ctx& c) {
    const LoadedLayer& Lm = (*c.layers)[c.moe];
    const LoadedLayer& Ld = (*c.layers)[c.dense];
    struct T { const char* name; const uint8_t* w; const uint8_t* s; uint32_t N; uint32_t K; };
    bool ok = true;
    {
        kimi_z2b::Z2bView v{};
        const bool raw = kimi::z2b_resolve(Lm.w_down_proj, Lm.s_down_proj, Lm.down_count, H, &v) == 0;
        std::printf("  [%s] MoE down_proj stays MXFP8 (not a Z2B key)\n", raw ? "PASS" : "FAIL");
        ok &= raw;
    }
    for (const T& t : {T{"MoE up_proj", Lm.w_up_proj, Lm.s_up_proj, Lm.up_count, R},
                       T{"L0 dense gate", Ld.w_dense_gate, Ld.s_dense_gate, kDenseRows, H}}) {
        kimi_z2b::Z2bView v{};
        const void* p = t.w;
        const uint32_t raw = std::min<uint32_t>(4u << 20, t.N * t.K);
        uint32_t b = raw;
        kimi::turbo_l2_prefetch_target(p, b);
        const bool z = kimi::z2b_resolve(t.w, t.s, t.N, t.K, &v) == 1;
        const bool hit = z && p == v.panels && b == uint32_t(std::min<uint64_t>(uint64_t(raw) * 3u / 4u,
                                                                               uint64_t(t.N) * t.K * 3u / 4u));
        std::printf("  [%s] L2 prefetch of %-14s retargeted to its Z2B panels (%u -> %u B)\n", hit ? "PASS" : "FAIL",
                    t.name, raw, b);
        ok &= hit;
    }
    const uint8_t* gw[2] = {Ld.w_dense_gate, Ld.w_dense_up};
    const uint8_t* gs[2] = {Ld.s_dense_gate, Ld.s_dense_up};
    const uint32_t gr[2] = {kDenseRows, kDenseRows};
    const size_t gu = kimi::z2b_l1_decode_bytes(gw, gs, gr, 2u, H);
    const size_t one = kimi::z2b_l1_decode_bytes(gw, gs, gr, 1u, H);
    const LoadedLayer& Lk = (*c.layers)[c.kda];
    const auto ks = kda_segs(Lk, nullptr, 1u);
    const uint8_t* kw[6];
    const uint8_t* kss[6];
    uint32_t kr[6];
    for (int i = 0; i < 6; i++) { kw[i] = ks[i].w; kss[i] = ks[i].s; kr[i] = ks[i].N; }
    const size_t kq = kimi::z2b_l1_decode_bytes(kw, kss, kr, 6u, H);
    const bool split = gu > kimi::kZ2bDecodeScratchBytes && one <= kimi::kZ2bDecodeScratchBytes &&
                       kq <= kimi::kZ2bDecodeScratchBytes && kq > 0u;
    std::printf("  [%s] decode scratch %zu B: dense gate+up %zu B (split), one dense tensor %zu B, KDA 6-seg %zu B\n",
                split ? "PASS" : "FAIL", kimi::kZ2bDecodeScratchBytes, gu, one, kq);
    // z2b_l1_decode_bytes validation: sized from the registered view, sentinel for bad input, 0 for plain MXFP8.
    {
        auto a256 = [](size_t v) { return (v + 255u) & ~size_t(255); };
        const size_t want_one = a256(size_t(kDenseRows) * H) + a256(size_t(kDenseRows) * H / 32u);
        const uint8_t* bw[1] = {Ld.w_dense_gate + 1};  // inside a Z2B tensor, not on an 8-row boundary
        const uint8_t* bs[1] = {Ld.s_dense_gate};
        const uint32_t odd[1] = {kDenseRows - 4u};      // not a multiple of 8 rows
        const uint32_t over[1] = {kDenseRows + 8u};     // past the registered rows
        const uint8_t* dw[1] = {Lm.w_down_proj};
        const uint8_t* ds[1] = {Lm.s_down_proj};
        const uint32_t dr[1] = {Lm.down_count};
        const size_t inv = kimi::kZ2bDecodeBytesInvalid;
        const bool v_one = one == want_one;
        const bool v_null = kimi::z2b_l1_decode_bytes(nullptr, nullptr, nullptr, 1u, H) == inv &&
                            kimi::z2b_l1_decode_bytes(gw, nullptr, gr, 1u, H) == inv &&
                            kimi::z2b_l1_decode_bytes(nullptr, nullptr, nullptr, 0u, H) == 0u;
        const bool v_mis = kimi::z2b_l1_decode_bytes(bw, bs, gr, 1u, H) == inv &&
                           kimi::z2b_l1_decode_bytes(gw, gs, odd, 1u, H) == inv &&
                           kimi::z2b_l1_decode_bytes(gw, gs, over, 1u, H) == inv &&
                           kimi::z2b_l1_decode_bytes(gw, gs, gr, 1u, H + 64u) == inv &&
                           kimi::z2b_l1_decode_bytes(gw, ds, gr, 1u, H) == inv;
        const bool v_raw = kimi::z2b_l1_decode_bytes(dw, ds, dr, 1u, H) == 0u;
        const bool vok = v_one && v_null && v_mis && v_raw;
        std::printf("  [%s] z2b_l1_decode_bytes: view-sized %zu B (%s), null arrays %s, misaligned / mismatched keys %s, "
                    "MXFP8 key 0 B (%s)\n", vok ? "PASS" : "FAIL", one, v_one ? "ok" : "WRONG",
                    v_null ? "rejected" : "NOT rejected", v_mis ? "rejected" : "NOT rejected", v_raw ? "ok" : "WRONG");
        ok &= vok;
    }
    return ok && split;
}

// Every MLA layer's 4 compressed input projections must be registered Z2B keys with the expected shape (so the MLA
// parity cases are not satisfied by KDA / lm_head alone), while q_b, indexer wq_b and weights_proj stay MXFP8.
bool mla_registration_ok(const Ctx& c) {
    uint32_t n_mla = 0u, n_z = 0u, n_missing = 0u, n_bad = 0u, n_raw_ok = 0u;
    for (const LoadedLayer& L : *c.layers) {
        if (!L.is_mla || !L.w_qa) continue;
        n_mla++;
        struct T { const uint8_t* w; const uint8_t* s; uint32_t N; };
        for (const T& t : {T{L.w_qa, L.s_qa, 1536u}, T{L.w_kva, L.s_kva, 576u}, T{L.w_g, L.s_g, 2048u},
                           T{L.w_idx_wk, L.s_idx_wk, 128u}}) {
            if (!t.w || !t.s) { n_missing++; continue; }
            kimi_z2b::Z2bView v{};
            if (kimi::z2b_resolve(t.w, t.s, t.N, H, &v) == 1 && v.N == t.N && v.K == H) n_z++;
            else n_bad++;
        }
        kimi_z2b::Z2bView v{};
        const bool qb = kimi::z2b_resolve(L.w_qb, L.s_qb, 3072u, 1536u, &v) == 0;
        const bool wq = !L.w_idx_wq || kimi::z2b_resolve(L.w_idx_wq, L.s_idx_wq, 4096u, 1536u, &v) == 0;
        const bool wp = !L.w_idx_w || kimi::z2b_resolve(L.w_idx_w, L.s_idx_w, 32u, H, &v) == 0;
        n_raw_ok += (qb && wq && wp) ? 1u : 0u;
    }
    const bool ok = n_mla > 0u && n_z == 4u * n_mla && n_missing == 0u && n_bad == 0u && n_raw_ok == n_mla;
    std::printf("  [%s] MLA input projections registered as Z2B: %u / %u (q_a, kv_a, g_proj, indexer wk on %u MLA "
                "layers; %u missing, %u not Z2B); q_b / wq_b / weights_proj MXFP8 on %u / %u layers\n",
                ok ? "PASS" : "FAIL", n_z, 4u * n_mla, n_mla, n_missing, n_bad, n_raw_ok, n_mla);
    return ok;
}

uint32_t pick_layer(const std::vector<LoadedLayer>& Ls, bool mla, bool dense_ffn_ok) {
    for (uint32_t l = 1; l < Ls.size(); l++) {
        if (Ls[l].is_mla == mla && (dense_ffn_ok || !Ls[l].is_dense_ffn) && (mla || Ls[l].w_qkvg)) return l;
    }
    return 0u;
}

#if KIMI_L2_PF_WIDE
using kimi::decode_l2::Range;
using kimi::decode_l2::Windows;

struct L2Arm {
    const char* name;
    Windows targets;
    bool paired, legacy;
    uint32_t budget;
    bool compiled = false;
};

Range resolved(const void* ptr, uint32_t raw_bytes) {
    kimi::turbo_l2_prefetch_target(ptr, raw_bytes);
    return {ptr, raw_bytes};
}

float event_us(cudaEvent_t from, cudaEvent_t to) {
    float ms = 0;
    CK(cudaEventElapsedTime(&ms, from, to));
    return ms * 1000.f;
}

float median15(float (&samples)[15]) {
    std::sort(samples, samples + 15);
    return samples[7];
}

// Owner-fused c_up stages this rank's BF16 residual sum before waiting.
// The other five owner packets stand in for RDMA receives (1216 BF16 row pitch).
__global__ void stage_l2_owner(const __nv_bfloat16* up, const float* shared, const __nv_bfloat16* prefix,
                               __nv_bfloat16* packet, uint32_t width, uint32_t offset) {
    const uint32_t row = blockIdx.x;
    for (uint32_t c = threadIdx.x; c < width; c += blockDim.x) {
        const uint32_t i = row * width + c;
        packet[row * 1216u + c] = __float2bfloat16_rn(__bfloat162float(prefix[row * H + offset + c]) +
                                                        __bfloat162float(up[i]) + shared[i]);
    }
}

__global__ void gather_l2_owners(const uint4* wire, uint4* prefix, uint32_t rows) {
    constexpr uint32_t pitch = 1216u / 8u;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < rows * (H / 8u); i += blockDim.x * gridDim.x) {
        const uint32_t row = i / (H / 8u), col = i % (H / 8u);
        const uint32_t owner = col < 304u ? col / pitch : 2u + (col - 304u) / 148u;
        const uint32_t local = col < 304u ? col % pitch : (col - 304u) % 148u;
        prefix[i] = wire[(owner * rows + row) * pitch + local];
    }
}

struct L2Traffic {
    uint32_t rows, rank;
    const LoadedLayer& layer;
    kimi::AttnResPtrs banks{};
    __nv_bfloat16 *storage, *prefix, *wire, *norm;
    float* shared;
    bool new_bank;

    L2Traffic(uint32_t m, uint32_t r, uint32_t index, const LoadedLayer& l) : rows(m), rank(r), layer(l) {
        banks.num_cands = 1u + (index + KIMI_ATTN_RES_BLOCK - 1u) / KIMI_ATTN_RES_BLOCK;
        new_bank = index % KIMI_ATTN_RES_BLOCK == 0 && banks.num_cands <= KIMI_MAX_BANK;
        storage = dalloc<__nv_bfloat16>(size_t(m) * H * (banks.num_cands + new_bank));
        for (uint32_t i = 0; i < banks.num_cands; ++i) banks.cands[i] = storage + size_t(i) * m * H;
        prefix = storage + size_t(banks.num_cands - 1u) * m * H;
        wire = dalloc<__nv_bfloat16>(6u * m * 1216u);
        norm = dalloc<__nv_bfloat16>(m * H);
        shared = dalloc<float>(m * 1216u);
        CK(cudaMemset(storage, 0x3e, size_t(m) * H * banks.num_cands * 2u));
        CK(cudaMemset(wire, 0x3f, 6u * m * 1216u * 2u));
        CK(cudaDeviceSynchronize());
    }

    void stage(const Fp8Seg& up, cudaStream_t st) const {
        const uint32_t offset = rank < 2u ? rank * 1216u : 2432u + (rank - 2u) * 1184u;
        stage_l2_owner<<<rows, 256, 0, st>>>(up.out, shared, prefix, wire + rank * rows * 1216u, up.N, offset);
    }

    void finish(uint32_t grid, const Acts& a, const KimiStepState* state, cudaStream_t st) const {
        gather_l2_owners<<<grid, 256, 0, st>>>(reinterpret_cast<const uint4*>(wire), reinterpret_cast<uint4*>(prefix), rows);
        if (new_bank) CK(cudaMemsetAsync(prefix + rows * H, 0, size_t(rows) * H * 2u, st));
        CK(kimi::launch_attn_res_norm(banks, layer.attn_res_norm, layer.attn_res_proj, layer.input_ln,
                                      norm, a.xq7, a.xs7, state, rows, st));
    }

    ~L2Traffic() {
        CK(cudaFree(storage));
        CK(cudaFree(wire));
        CK(cudaFree(norm));
        CK(cudaFree(shared));
    }
};

struct L2Trial {
    const Ctx& c;
    cudaStream_t st;
    uint32_t* cold;
    uint32_t rows;
    const KimiStepState* state;
    Fp8Seg up;
    L2Traffic& traffic;
    std::vector<Fp8Seg> input;
    cudaEvent_t begin, after_ms, after_up, proj, end;

    void wait(Range target, uint32_t ctas, uint32_t ns, bool legacy) const {
        if (legacy)
            kimi::decode_l2::idle_window<4><<<ctas, 256, 0, st>>>(target, ns);
        else
            kimi::decode_l2::idle_window<1><<<ctas, 256, 0, st>>>(target, ns);
    }

    // Compact rows replay record_pass on a short-context sequence. Larger
    // shapes replay the eager tree-log recorder. Both use the GB10 gpu_ctl cap.
    uint32_t ms_grid(uint32_t m) const {
        const auto routed = kimi::c1_routed_path(kimi::c1_fusion(false, false), false, rows, true);
        const bool plain = rows <= KIMI_MAX_DECODE_M && (!kimi::c1_collective_folds(routed) ||
                           (KIMI_C1_SHORT_UNFUSED && kimi::short_decode_shape(1, false, rows, 0)));
        return plain ? std::min(4u, (m * R + 1023u) / 1024u) : std::min(16u, (m * 28u + 23u) / 24u);
    }

    void wait_ms(const L2Arm& arm) const {
#if KIMI_MOE_DOWN_PIPELINED
        const uint32_t cut = (rows + 1u) / 2u;
        wait({}, rows == 1u ? 2u : ms_grid(cut), 55000u, arm.legacy);
        wait(arm.targets.ms, rows == 1u ? 2u : ms_grid(rows - cut), 55000u, arm.legacy);
#else
        const uint32_t pieces = (rows + COMM_V5_MS_ROUTED_SLOT_ROWS - 1u) / COMM_V5_MS_ROUTED_SLOT_ROWS;
        const uint32_t step = (rows + pieces - 1u) / pieces;
        for (uint32_t off = 0; off < rows; off += step) {
            const uint32_t m = std::min(step, rows - off);
            wait(off + m == rows ? arm.targets.ms : Range{}, ms_grid(m), 55000u, arm.legacy);
        }
#endif
    }

    bool sample(const L2Arm& arm) const {
        CK(cudaMemsetAsync(traffic.prefix, 0x3e, size_t(rows) * H * 2u, st));
        kimi::decode_l2::flush_cache<<<128, 256, 0, st>>>(cold);
        CK(cudaEventRecord(begin, st));
        if (arm.paired) {
            wait_ms(arm);
            CK(cudaEventRecord(after_ms, st));
            if (!kimi::launch_mxfp8_gemv_multi(c.a.xq35, c.a.xs35, &up, 1, R, state, rows, nullptr, st)) return false;
            CK(cudaEventRecord(after_up, st));
            traffic.stage(up, st);
        }
        const uint32_t cap = rows > 16u ? 16u : 4u;
        wait(arm.targets.up, std::min(cap, rows), 30000u, arm.legacy);
        if (arm.paired) traffic.finish(std::min(cap, rows), c.a, state, st);
        CK(cudaEventRecord(proj, st));
        if (!kimi::launch_mxfp8_gemv_multi(c.a.xq7, c.a.xs7, input.data(), uint32_t(input.size()), H,
                                           state, rows, nullptr, st)) return false;
        CK(cudaEventRecord(end, st));
        CK(cudaEventSynchronize(end));
        CK(cudaGetLastError());
        return true;
    }
};

bool l2_shape(const Ctx& c, uint32_t index, uint32_t rank, uint32_t rows,
              uint32_t* cold, cudaStream_t st) {
    const auto& layer = (*c.layers)[index];
    const auto& prev = (*c.layers)[index - 1u];
    L2Traffic traffic(rows, rank, index, layer);
    const uint32_t cols = layer.is_mla ? kMlaInN : 8336u;
    auto* out = dalloc<__nv_bfloat16>(size_t(rows) * (cols + prev.up_count));
    auto segs = layer.is_mla ? mla_in_segs(layer, out, rows) : kda_segs(layer, out, rows);
#if KIMI_MOE_DOWN_PIPELINED
    if (layer.is_mla) {
        const auto shard = kimi::MlaInputShard::for_rank(rank, false);
        for (uint32_t i = 0; i < 2; ++i) {
            const uint32_t off = i ? shard.kv_begin : rank * shard.qa_cols;
            segs[i].N = i ? shard.kv_cols : shard.qa_cols;
            segs[i].w += off * H;
            segs[i].s += off * (H / 32u);
        }
    }
#endif
    size_t input_bytes = 0;
    for (auto& seg : segs) {
        seg.out = out + input_bytes / sizeof(*out);
        input_bytes += size_t(rows) * seg.N * sizeof(*out);
    }
    const size_t up_bytes = size_t(rows) * prev.up_count * sizeof(*out);
    auto* up_out = out + size_t(rows) * cols;
    auto plan = kimi::decode_l2::attention_plan(layer, rank, KIMI_MOE_DOWN_PIPELINED != 0, false, KIMI_L2_PF_BYTES);
    auto* device_plan = dalloc<kimi::decode_l2::Plan>(1);
    const bool decode_gemv = rows <= KIMI_MAX_DECODE_M;
    const auto legacy_ms = decode_gemv ? resolved(prev.w_up_proj, std::min(4u << 20, prev.up_count * R)) : Range{};
    const auto legacy_up = decode_gemv ? resolved(layer.is_mla ? layer.w_qa : layer.w_qkvg, 4u << 20) : Range{};
    const KimiStepState* state = rows <= KIMI_MAX_DECODE_M ? c.d_state : nullptr;
    CK(cudaMemcpy(&c.d_state->active_rows, &rows, sizeof(rows), cudaMemcpyHostToDevice));
    CK(cudaStreamSynchronize(nullptr));
    L2Trial trial{c, st, cold, rows, state, up_seg(prev, up_out)[0], traffic, std::move(segs), {}, {}, {}, {}, {}};
    for (auto* e : {&trial.begin, &trial.after_ms, &trial.after_up, &trial.proj, &trial.end}) CK(cudaEventCreate(e));

    std::vector<L2Arm> arms{{"legacy", {legacy_ms, legacy_up}, true, true, 4u << 20}};
    const char* names[] = {"off", "4MiB", "8MiB", "12MiB"};
    for (uint32_t i = 0; i < 4; ++i) {
        const uint32_t bytes = i * (4u << 20);
        arms.push_back({names[i], {}, false, false, bytes});
        arms.push_back({names[i], {}, true, false, bytes});
    }

    arms.push_back({"compiled", {}, true, false, KIMI_L2_PF_BYTES, true});

    std::vector<uint8_t> ref(input_bytes + up_bytes), got(ref.size());
    bool ok = true;
    const bool gate_shape = !layer.is_mla && rows == 6u;
    bool speed_ok = !gate_shape;
    for (auto& arm : arms) {
        plan.configure(arm.budget);
        if (!arm.legacy) {
            if (!arm.paired) plan.early_lines = 0;
            arm.targets = plan.windows(device_plan);
            CK(cudaMemcpyAsync(device_plan, &plan, sizeof(plan), cudaMemcpyHostToDevice, st));
        }
        float projection[15]{}, interval[15]{}, up[15]{};
        size_t bad = 0;
        for (int rep = -3; rep < 15; ++rep) {
            // Different initial bytes expose an unwritten output, even for the first parity comparison.
            CK(cudaMemsetAsync(out, arm.legacy ? 0x55 : 0xaa, size_t(rows) * (cols + prev.up_count) * 2u, st));
            if (!trial.sample(arm)) { std::fprintf(stderr, "projection launch failed\n"); std::exit(2); }
            if (rep >= 0) {
                projection[rep] = event_us(trial.proj, trial.end);
                interval[rep] = event_us(trial.begin, trial.end);
                if (arm.paired) up[rep] = event_us(trial.after_ms, trial.after_up);
            }
            CK(cudaMemcpy(got.data(), out, input_bytes, cudaMemcpyDeviceToHost));
            if (arm.paired) CK(cudaMemcpy(got.data() + input_bytes, up_out, up_bytes, cudaMemcpyDeviceToHost));
            if (arm.legacy && rep == -3) ref = got;
            for (size_t j = 0; j < input_bytes + (arm.paired ? up_bytes : 0u); ++j) bad += ref[j] != got[j];
        }
        const float us = median15(projection);
        const bool gate = gate_shape && arm.compiled;
        if (gate) speed_ok = arm.budget && bad == 0 && us <= 200.f;
        const uint32_t ms_limit = arm.legacy ? legacy_ms.bytes : plan.early_lines * 128u;
        const uint32_t up_limit = arm.legacy ? legacy_up.bytes : std::min(plan.lines, plan.budget_lines) * 128u;
        std::printf("L2 %s M=%u %s %s budget_B=%u cms_limit_B=%u cup_limit_B=%u projection_us=%.2f moe_up_us=%.2f "
                    "interval_us=%.2f mismatch_bytes=%zu%s\n", layer.is_mla ? "MLA" : "KDA", rows,
                    arm.paired ? "paired" : "single", arm.name, arm.budget, ms_limit, up_limit, us, median15(up),
                    median15(interval), bad, gate ? (speed_ok ? " gate=PASS" : " gate=MISS") : "");
        ok &= bad == 0u;
    }
    for (auto e : {trial.begin, trial.after_ms, trial.after_up, trial.proj, trial.end}) CK(cudaEventDestroy(e));
    CK(cudaFree(out));
    CK(cudaFree(device_plan));
    return ok && speed_ok;
}

// Record the actual traversal with one increment per hinted cache line. Stop the
// first wait after its first issued warp and resume on a different CTA grid.
__global__ void trace_l2_window(kimi::decode_l2::Plan* plan, bool resume, uint32_t* hits) {
    __shared__ uint32_t done;
    if (threadIdx.x == 0) kimi_comm_v5::PollFlag(done).store(0u, cuda::std::memory_order_relaxed);
    __syncthreads();
    if (threadIdx.x < 32u) return;
    const auto* base = static_cast<const uint8_t*>(plan->spans[0].ptr);
    kimi_comm_v5::prefetch_plan(*plan, resume, &done, [&](const uint8_t* p) {
        atomicAdd(hits + (p - base) / 128, 1u);
        if (!resume && !(threadIdx.x & 31u))
            kimi_comm_v5::PollFlag(done).store(1u, cuda::std::memory_order_relaxed);
    });
}

bool l2_resume_test(uint32_t* arena, cudaStream_t st) {
    constexpr unsigned budget = 1u << 20;
    kimi::decode_l2::Plan plan{};
    plan.append({arena, 2u * budget});
    plan.configure(budget);
    auto* device = dalloc<kimi::decode_l2::Plan>(1);
    auto* hits = dalloc<uint32_t>(plan.lines);
    CK(cudaStreamSynchronize(nullptr));
    CK(cudaMemcpyAsync(device, &plan, sizeof(plan), cudaMemcpyHostToDevice, st));
    trace_l2_window<<<1, 256, 0, st>>>(device, false, hits);
    CK(cudaMemcpyAsync(&plan, device, sizeof(plan), cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
    std::vector<uint32_t> expected(plan.lines), got(plan.lines);
    unsigned early = 0;
    for (unsigned s = 0; s < kimi::decode_l2::slices; ++s) {
        early += plan.issued[s];
        const auto first = plan.traversal(s, false, 0);
        if (plan.issued[s] > first.end) std::exit(2);
        for (unsigned i = 0; i < plan.issued[s]; ++i) ++expected[first.line(i)];
        const auto second = plan.traversal(s, true, plan.issued[s]);
        for (unsigned i = second.cursor; i < second.end; ++i) ++expected[second.line(i)];
    }
    trace_l2_window<<<4, 256, 0, st>>>(device, true, hits);
    CK(cudaMemcpyAsync(got.data(), hits, got.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
    CK(cudaFree(device));
    CK(cudaFree(hits));
    const bool ok = early && early < plan.early_lines && expected == got &&
                    *std::max_element(got.begin(), got.end()) == 1u;
    std::printf("L2 early completion first_lines=%u resume=%s\n", early, ok ? "PASS" : "FAIL");
    return ok;
}

bool l2_ab(const Ctx& c, uint32_t rank, cudaStream_t st) {
    auto* cold = dalloc<uint32_t>(kimi::decode_l2::cold_bytes / sizeof(uint32_t));
    CK(cudaDeviceSynchronize());
    const auto& layers = *c.layers;
    bool ok = l2_resume_test(cold, st);
    for (bool mla : {false, true}) {
        uint32_t l = uint32_t(layers.size()) - 1u;
        while (l && (layers[l].is_mla != mla || !layers[l - 1].w_up_proj)) --l;
        if (!l) {
            std::fprintf(stderr, "missing MoE/attention pair\n");
            ok = false;
            break;
        }
        for (uint32_t rows : {1u, 2u, 4u, 6u, 8u, 10u, 12u, 16u, 24u, 48u, 64u})
            ok &= l2_shape(c, l, rank, rows, cold, st);
    }
    CK(cudaFree(cold));
    return ok;
}
#endif
}  // namespace

int main(int argc, char** argv) {
    std::string dir;
    uint32_t rank = 0u;
#if KIMI_L2_PF_WIDE
    bool l2_only = false;
#endif
    int iters = 5;
    for (int i = 1; i < argc; i++) {
        if (!std::strcmp(argv[i], "--pack-dir") && i + 1 < argc) dir = argv[++i];
        else if (!std::strcmp(argv[i], "--rank") && i + 1 < argc) rank = uint32_t(std::atoi(argv[++i]));
        else if (!std::strcmp(argv[i], "--iters") && i + 1 < argc) iters = std::max(1, std::atoi(argv[++i]));
        else if (!std::strcmp(argv[i], "--verbose")) g_verbose = true;
        else if (!std::strcmp(argv[i], "--only") && i + 1 < argc) g_only = argv[++i];
        else if (!std::strcmp(argv[i], "--no-timing")) g_timing = false;
#if KIMI_L2_PF_WIDE
        else if (!std::strcmp(argv[i], "--l2-prefetch")) l2_only = true;
#endif
        else if (!std::strcmp(argv[i], "--placement")) g_placement = true;
        else {
            std::fprintf(stderr, "usage: %s --pack-dir DIR --rank R [--iters N]\n", argv[0]);
            return 2;
        }
    }
    if (dir.empty()) {
        std::fprintf(stderr, "usage: %s --pack-dir DIR --rank R [--iters N]\n", argv[0]);
        return 2;
    }
    CK(cudaFree(nullptr));
    const double mem0 = mem_available_mib();
    kimi::PackV6OwnedHandle* pack = nullptr;
    std::vector<LoadedLayer> layers;
    kimi::HostNumaBuf embed;
    uint8_t *w_lm = nullptr, *s_lm = nullptr;
    __nv_bfloat16 *fnorm = nullptr, *rnorm = nullptr, *rproj = nullptr;
    kimi::LoadedDSpark dspark;
    auto t0 = std::chrono::steady_clock::now();
    if (!kimi::try_load_pack_v6_bridge(dir, rank, 6u, KIMI_NUM_LAYERS, false, &pack, layers, embed, &w_lm, &s_lm,
                                       &fnorm, &rnorm, &rproj, dspark)) {
        std::fprintf(stderr, "pack load failed (%s rank %u)\n", dir.c_str(), rank);
        return 2;
    }
    const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const double mem1 = mem_available_mib();
    std::printf("pack rank%u loaded in %.1f s, MemAvailable %.0f -> %.0f MiB\n", rank, load_s, mem0, mem1);

    Ctx c;
    c.layers = &layers;
    c.w_lm = w_lm;
    c.s_lm = s_lm;
    c.vocab = (rank < 4u) ? 27312u : 27296u;
    c.kda = pick_layer(layers, false, false);
    c.mla = pick_layer(layers, true, false);
    c.moe = c.kda;
    for (uint32_t l = 0; l < layers.size(); l++) {
        if (layers[l].is_dense_ffn) { c.dense = l; break; }
    }
    c.last = uint32_t(layers.size() - 1u);
    c.a = make_acts();
    c.d_state = dalloc<KimiStepState>(1);
#if KIMI_L2_PF_WIDE
    if (l2_only) {
        cudaStream_t st;
        int least, greatest;
        CK(cudaDeviceGetStreamPriorityRange(&least, &greatest));
        CK(cudaStreamCreateWithPriority(&st, cudaStreamNonBlocking, least));
        kimi::Z2bBootState z;
        const bool ready = kimi::z2b_compress_layers(layers, KIMI_NUM_LAYERS, pack, rank, z, st);
        CK(cudaDeviceSynchronize());
        const bool pass = ready && z.tensors && l2_ab(c, rank, st);
        kimi::z2b_release(z);
        CK(cudaStreamDestroy(st));
        for (auto* ptr : {c.a.xq7, c.a.xs7, c.a.xq2, c.a.xs2, c.a.xq1, c.a.xs1, c.a.xq35, c.a.xs35}) CK(cudaFree(ptr));
        CK(cudaFree(c.d_state));
        for (auto& L : layers) L.moe_tp6_buf.ptr = nullptr;
        embed.free();
        kimi::free_pack_v6_bridge(pack);
        return pass ? 0 : 1;
    }
#endif
    const uint32_t six = 6u;
    CK(cudaMemcpy(&c.d_state->active_rows, &six, 4u, cudaMemcpyHostToDevice));
    c.repack_bytes = 8336ull * H + 8336ull * H / 32u + 12u * 256u;
    c.repack = dalloc<uint8_t>(c.repack_bytes);
    std::printf("layers under test: KDA L%u, MLA L%u, last L%u; local vocab %u\n", layers[c.kda].layer_idx,
                layers[c.mla].layer_idx, layers[c.last].layer_idx, c.vocab);

    std::vector<Case> cases;
    build_gemv_cases(cases, c);
    build_prefill_cases(cases, c);
    bool ok = run_cases(cases, true);
    Timings tr, tz;
    if (g_timing) time_all(c, iters, tr, nullptr);
    Placement pl;
    if (g_placement) {
        auto* pout = dalloc<__nv_bfloat16>(size_t(16) * 8336u);
        place_raw_kda(c, pl, pout);
        pl.bufs.push_back(pout);
    }
    // MXFP8 copies of every KDA f_a / b (for the split-launch timing after compression): weights then scales.
    std::vector<std::pair<uint8_t*, uint8_t*>> fab;
    uint32_t n_kda = 0u, n_mla = 0u;
    for (const auto& L : layers) n_mla += (L.is_mla && L.w_qa) ? 1u : 0u;
    for (const auto& L : layers) {
        if (L.is_mla || !L.w_qkvg) continue;
        n_kda++;
        auto* fa = dalloc<uint8_t>(128ull * H + 128ull * H / 32u);
        auto* b = dalloc<uint8_t>(16ull * H + 16ull * H / 32u);
        CK(cudaMemcpy(fa, L.w_fa, 128ull * H, cudaMemcpyDefault));
        CK(cudaMemcpy(fa + 128ull * H, L.s_fa, 128ull * H / 32u, cudaMemcpyDefault));
        CK(cudaMemcpy(b, L.w_b, 16ull * H, cudaMemcpyDefault));
        CK(cudaMemcpy(b + 16ull * H, L.s_b, 16ull * H / 32u, cudaMemcpyDefault));
        fab.push_back({fa, b});
    }
    CK(cudaDeviceSynchronize());

    cudaStream_t st;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    kimi::Z2bBootState z;
    __nv_bfloat16** const reloc[3] = {&fnorm, &rnorm, &rproj};
    const double mem2 = mem_available_mib();
    t0 = std::chrono::steady_clock::now();
    bool boot_ok = kimi::z2b_compress_layers(layers, KIMI_NUM_LAYERS, pack, rank, z, st);
    const double dense_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    boot_ok = boot_ok && kimi::z2b_compress_lm_head(pack, w_lm, s_lm, c.vocab, reloc, 3u, rank, z, st);
    const double boot_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    CK(cudaDeviceSynchronize());
    const double mem3 = mem_available_mib();
    std::printf("\n=== Boot compression ===\n  dense %.2f s, total (dense + lm_head) %.2f s; %u tensors Z2B, %u kept MXFP8\n"
                "  MemAvailable %.0f -> %.0f MiB: net %+.1f MiB (released %.1f, arenas %.1f [carveout %.1f], scratch %.1f MiB)\n",
                dense_s, boot_s, z.tensors, z.kept_raw, mem2, mem3, mem3 - mem2, double(z.released_bytes) / 1048576.0,
                double(z.arena_bytes) / 1048576.0, double(z.carveout_bytes) / 1048576.0, double(z.scratch_bytes) / 1048576.0);
    if (!boot_ok || z.tensors == 0u) {
        std::printf("[FAIL] boot compression (ok=%d, tensors=%u)\n", int(boot_ok), z.tensors);
        return 1;
    }

    std::printf("\n=== Parity through the engine entry points (original pointers = Z2B keys) ===\n");
    ok &= run_cases(cases, false);
    ok &= mla_registration_ok(c);
    ok &= graph_capture_ok(c);
    ok &= hooks_ok(c);
    if (g_timing) {
        time_all(c, iters, tz, &fab);
        print_timings(tr, tz, n_kda, n_mla, uint32_t(layers.size()));
        uint32_t n_moe = 0u;
        for (const auto& L : layers) n_moe += (!L.is_dense_ffn && L.w_down_proj) ? 1u : 0u;
        print_moe_dense(tr, tz, n_moe);
    }
    if (g_placement) time_placement(c, pl, iters);
    for (void* p : pl.bufs) cudaFree(p);

    for (auto& p : fab) { cudaFree(p.first); cudaFree(p.second); }
    kimi::z2b_release(z);
    for (auto& L : layers) L.moe_tp6_buf.ptr = nullptr;
    embed.free();
    kimi::free_pack_v6_bridge(pack);
    std::printf("\n%s\n", ok ? "[PASS] Z2B engine wiring: every entry point bit-identical to MXFP8"
                              : "[FAIL] Z2B engine wiring");
    return ok ? 0 : 1;
}
