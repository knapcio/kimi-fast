// bench/bench_z2b_moe_dense.cu — Z2B-MXFP8 candidacy of the MoE-layer dense projections on a real rank pack.
//
// For every MoE layer's TP6 w_down_proj [down_count, 7168] and w_up_proj [up_count, 3584], and the layer-0 dense
// FFN (fused {gate, up} [2 x 5632, 7168] and down [7168, 5632]), encodes a Z2B blob into cudaMalloc memory and
// compares the decode GEMV with the MXFP8 kernel reading the engine's pack_v6 HOST_NUMA VMM weights:
//   * parity: bit-identical BF16 outputs at M = 1 / 6 / 16 (every layer),
//   * size:   Z2B bytes vs MXFP8 bytes,
//   * speed:  (a) cold: all layers in sequence, us per launch;
//             (b) pf seq: every launch preceded by the engine's decode L2 prefetch, back to back (minus the
//                 prefetch-only sequence);
//             (c) pfi+W: the engine's fire-and-forget prefetch.global.L2 issue plus a W us comm-like wait, then
//                 the GEMV, back to back (minus the prefetch-kernel-only sequence);
//             (d) pf+events: the engine's decode L2 prefetch (first DECODE_L2_PREFETCH_BYTES of the weights,
//                 or the Z2B panel records the prefetch hook retargets it to) is loaded into L2 first, then the
//                 GEMV alone is timed with events;
//             dense FFN (one layer): an L2 flush (read-only 96 MiB) before every timed launch.
//   Every valid Z2B GEMV plan is timed; the default plan is the one the engine hook uses.
// Usage: bench_z2b_moe_dense --pack-dir DIR --rank R [--iters N]
#include "kimi_kernels.cuh"
#include "kimi_pack_bridge.h"
#include "kimi_z2b_mxfp8_cuda.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <thread>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); std::exit(2); } } while (0)

namespace {

using kimi::Fp8Seg;
using kimi::LoadedLayer;
using kimi::Z2bSeg;

constexpr uint32_t H = KIMI_HIDDEN;
constexpr uint32_t kPf = 4u << 20;  // DECODE_L2_PREFETCH_BYTES

template <class T>
T* dalloc(size_t n) {
    T* p = nullptr;
    CK(cudaMalloc(&p, n * sizeof(T)));
    CK(cudaMemset(p, 0, n * sizeof(T)));
    return p;
}

__global__ void touch_kernel(const uint4* __restrict__ p, size_t n16, uint32_t* sink) {
    uint32_t acc = 0u;
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n16; i += size_t(gridDim.x) * blockDim.x) {
        uint4 v;
        asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p + i));
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0x9E3779B9u) *sink = acc;
}

// The engine's comm-wait prefetch: prefetch.global.L2::evict_normal of every 128 B line, then the kernel stays
// resident for wait_ns (the peer wait / residual add it overlaps with).
__global__ void pf_issue_kernel(const uint8_t* __restrict__ p, uint32_t bytes, uint32_t wait_ns) {
    uint64_t t0;
    asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t0));
    for (uint32_t off = (blockIdx.x * blockDim.x + threadIdx.x) * 128u; off < bytes; off += gridDim.x * blockDim.x * 128u) {
        asm volatile("prefetch.global.L2::evict_normal [%0];" :: "l"(p + off));
    }
    if (threadIdx.x == 0u) {
        uint64_t t;
        do { asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t)); } while (t - t0 < wait_ns);
    }
}
uint32_t g_wait_ns = 0u;

uint32_t* g_sink = nullptr;
uint8_t* g_flush = nullptr;
constexpr size_t kFlushBytes = 96ull << 20;

void touch(const void* p, size_t bytes) {
    touch_kernel<<<96, 256>>>(static_cast<const uint4*>(p), bytes / 16u, g_sink);
}
void flush_l2() { touch(g_flush, kFlushBytes); }

struct Acts { uint8_t* xq; uint8_t* xs; };

Acts make_acts(uint32_t K, uint32_t seed) {
    std::vector<uint16_t> h(size_t(16) * K);
    uint64_t st = 0x9E3779B97F4A7C15ull ^ seed;
    for (auto& v : h) {
        st = st * 6364136223846793005ull + 1442695040888963407ull;
        const float f = float(int32_t(st >> 40) - (1 << 23)) / float(1 << 23);
        uint32_t u;
        std::memcpy(&u, &f, 4);
        v = uint16_t((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
    }
    auto* x = dalloc<__nv_bfloat16>(h.size());
    CK(cudaMemcpy(x, h.data(), h.size() * 2u, cudaMemcpyHostToDevice));
    Acts a{dalloc<uint8_t>(size_t(16) * K), dalloc<uint8_t>(size_t(16) * K / 32u)};
    kimi::launch_act_quant_bf16_to_mxfp8(x, a.xq, a.xs, 16u, K, nullptr, nullptr);
    CK(cudaDeviceSynchronize());
    cudaFree(x);
    return a;
}

// One GEMV launch: raw MXFP8 segments (pack memory) and the matching Z2B segments (cudaMalloc blobs).
struct Launch {
    std::vector<Fp8Seg> raw;
    std::vector<Z2bSeg> z;
    const void* pf_raw = nullptr;  // engine prefetch target (first segment's weights)
    uint32_t pf_raw_b = 0u;
    const void* pf_z = nullptr;
    uint32_t pf_z_b = 0u;
    uint32_t K = 0u;
    uint32_t total_n = 0u;
};

struct Kind {
    std::string name;
    std::vector<Launch> launches;
    uint64_t raw_bytes = 0u, z_bytes = 0u;
    uint32_t K = 0u;
};

uint64_t mx_bytes(uint32_t N, uint32_t K) { return uint64_t(N) * K + uint64_t(N) * K / 32u; }

bool encode(const uint8_t* w, const uint8_t* s, uint32_t N, uint32_t K, kimi_z2b::Z2bView& v, uint64_t& zb,
            std::vector<void*>& bufs) {
    std::vector<uint8_t> blob;
    if (!kimi_z2b::z2b_encode(w, s, N, K, std::max(1u, std::thread::hardware_concurrency()), blob, nullptr)) return false;
    kimi::Z2bDeviceTensor t;
    if (!kimi::z2b_upload(blob, t)) return false;
    bufs.push_back(t.blob);
    v = t.view;
    zb += blob.size();
    return true;
}

// Prefetch retarget exactly as prefetch_impl (z2b_dense.cu) does for a key at the tensor start.
void z2b_pf(const kimi_z2b::Z2bView& v, uint32_t raw_b, const void*& p, uint32_t& b) {
    const uint64_t span = uint64_t(v.N) * v.K * 3u / 4u;
    p = v.panels;
    b = uint32_t(std::min<uint64_t>(uint64_t(raw_b) * 3u / 4u, span));
}

std::vector<kimi::Z2bGemvPlan> plans_for(const Launch& L) {
    std::vector<kimi::Z2bGemvPlan> out;
    out.push_back(kimi::z2b_gemv_plan(L.z.data(), uint32_t(L.z.size()), L.K));
    for (uint32_t wn : {1u, 2u}) for (uint32_t ks : {4u, 8u}) for (bool reg : {false, true}) {
        kimi::Z2bGemvPlan p;
        p.wn = wn; p.ks = ks; p.reg = reg;
        if (p.wn == out[0].wn && p.ks == out[0].ks && p.reg == out[0].reg) continue;
        if (kimi::z2b_gemv_plan_ok(p, L.z.data(), uint32_t(L.z.size()), L.K)) out.push_back(p);
    }
    return out;
}

bool parity(Kind& k, const Acts& a, __nv_bfloat16* o1, __nv_bfloat16* o2) {
    size_t bad = 0, tot = 0;
    for (auto& L : k.launches) {
        for (uint32_t M : {1u, 6u, 16u}) {
            std::vector<Fp8Seg> r = L.raw;
            std::vector<Z2bSeg> z = L.z;
            size_t off = 0;
            for (size_t i = 0; i < r.size(); i++) { r[i].out = o1 + off; z[i].out = o2 + off; off += size_t(M) * r[i].N; }
            CK(cudaMemset(o1, 0xFF, off * 2u));
            CK(cudaMemset(o2, 0xEE, off * 2u));
            if (!kimi::launch_mxfp8_gemv_multi(a.xq, a.xs, r.data(), uint32_t(r.size()), L.K, nullptr, M, nullptr, nullptr) ||
                !kimi::launch_z2b_mxfp8_gemv_multi(a.xq, a.xs, z.data(), uint32_t(z.size()), L.K, nullptr, M, nullptr)) {
                std::printf("  launch failed\n");
                return false;
            }
            CK(cudaDeviceSynchronize());
            std::vector<uint16_t> h1(off), h2(off);
            CK(cudaMemcpy(h1.data(), o1, off * 2u, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(h2.data(), o2, off * 2u, cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < off; i++) bad += h1[i] != h2[i];
            tot += off;
        }
    }
    std::printf("  [%s] %-22s parity M=1/6/16, %zu launches: %zu / %zu BF16 outputs differ\n", bad ? "FAIL" : "PASS",
                k.name.c_str(), k.launches.size(), bad, tot);
    return bad == 0;
}

// mode 0: cold sequential; 3: prefetch + GEMV sequential minus prefetch only; 1: prefetch then timed GEMV;
// 2: flush then timed GEMV; 4 + w: engine-style prefetch issue + w us wait, then GEMV, minus the prefetch kernel.
double time_kind(const Kind& k, const Acts& a, __nv_bfloat16* out, uint32_t M, int mode, int iters,
                 const kimi::Z2bGemvPlan* plan) {
    const bool z2b = plan != nullptr;
    auto launch = [&](const Launch& L) {
        if (z2b) {
            std::vector<Z2bSeg> z = L.z;
            size_t off = 0;
            for (auto& s : z) { s.out = out + off; off += size_t(M) * s.w.N; }
            kimi::launch_z2b_mxfp8_gemv_multi(a.xq, a.xs, z.data(), uint32_t(z.size()), L.K, nullptr, M, nullptr, plan);
        } else {
            std::vector<Fp8Seg> r = L.raw;
            size_t off = 0;
            for (auto& s : r) { s.out = out + off; off += size_t(M) * s.N; }
            kimi::launch_mxfp8_gemv_multi(a.xq, a.xs, r.data(), uint32_t(r.size()), L.K, nullptr, M, nullptr, nullptr);
        }
    };
    const uint32_t n = uint32_t(k.launches.size());
    cudaEvent_t t0, t1;
    CK(cudaEventCreate(&t0));
    CK(cudaEventCreate(&t1));
    double us = 0.0;
    auto pf = [&](const Launch& L) {
        if (mode >= 4) {
            pf_issue_kernel<<<48, 224>>>(static_cast<const uint8_t*>(z2b ? L.pf_z : L.pf_raw), z2b ? L.pf_z_b : L.pf_raw_b,
                                         g_wait_ns);
        } else if (z2b) {
            touch(L.pf_z, L.pf_z_b);
        } else {
            touch(L.pf_raw, L.pf_raw_b);
        }
    };
    auto seq = [&](bool with_pf, bool with_gemv) {
        for (uint32_t i = 0; i < n; i++) { if (with_pf) pf(k.launches[i]); if (with_gemv) launch(k.launches[i]); }
        CK(cudaEventRecord(t0));
        for (int it = 0; it < iters; it++) {
            for (uint32_t i = 0; i < n; i++) { if (with_pf) pf(k.launches[i]); if (with_gemv) launch(k.launches[i]); }
        }
        CK(cudaEventRecord(t1));
        CK(cudaEventSynchronize(t1));
        float ms = 0.f;
        CK(cudaEventElapsedTime(&ms, t0, t1));
        return double(ms) * 1000.0 / iters / n;
    };
    if (mode == 0) {
        us = seq(false, true);
    } else if (mode == 3 || mode >= 4) {
        g_wait_ns = mode >= 4 ? uint32_t(mode - 4) * 1000u : 0u;
        us = seq(true, true) - seq(true, false);
    } else {
        int cnt = 0;
        for (int it = -1; it < iters; it++) {
            for (uint32_t i = 0; i < n; i++) {
                const Launch& L = k.launches[i];
                if (mode == 2) flush_l2();
                else {
                    flush_l2();
                    if (z2b) touch(L.pf_z, L.pf_z_b); else touch(L.pf_raw, L.pf_raw_b);
                }
                CK(cudaEventRecord(t0));
                launch(L);
                CK(cudaEventRecord(t1));
                CK(cudaEventSynchronize(t1));
                float ms = 0.f;
                CK(cudaEventElapsedTime(&ms, t0, t1));
                if (it >= 0) { us += double(ms) * 1000.0; cnt++; }
            }
        }
        us /= cnt;
    }
    CK(cudaGetLastError());
    cudaEventDestroy(t0);
    cudaEventDestroy(t1);
    return us;
}

}  // namespace

int main(int argc, char** argv) {
    std::string dir;
    uint32_t rank = 0u;
    int iters = 5;
    for (int i = 1; i < argc; i++) {
        if (!std::strcmp(argv[i], "--pack-dir") && i + 1 < argc) dir = argv[++i];
        else if (!std::strcmp(argv[i], "--rank") && i + 1 < argc) rank = uint32_t(std::atoi(argv[++i]));
        else if (!std::strcmp(argv[i], "--iters") && i + 1 < argc) iters = std::max(1, std::atoi(argv[++i]));
        else { std::fprintf(stderr, "usage: %s --pack-dir DIR --rank R [--iters N]\n", argv[0]); return 2; }
    }
    if (dir.empty()) { std::fprintf(stderr, "usage: %s --pack-dir DIR --rank R [--iters N]\n", argv[0]); return 2; }
    CK(cudaFree(nullptr));
    kimi::PackV6OwnedHandle* pack = nullptr;
    std::vector<LoadedLayer> layers;
    kimi::HostNumaBuf embed;
    uint8_t *w_lm = nullptr, *s_lm = nullptr;
    __nv_bfloat16 *fnorm = nullptr, *rnorm = nullptr, *rproj = nullptr;
    kimi::LoadedDSpark dspark;
    if (!kimi::try_load_pack_v6_bridge(dir, rank, 6u, KIMI_NUM_LAYERS, false, &pack, layers, embed, &w_lm, &s_lm,
                                       &fnorm, &rnorm, &rproj, dspark)) {
        std::fprintf(stderr, "pack load failed\n");
        return 2;
    }
    g_sink = dalloc<uint32_t>(1);
    g_flush = dalloc<uint8_t>(kFlushBytes);
    std::vector<void*> bufs;

    Kind down{"MoE down_proj", {}, 0, 0, H}, up{"MoE up_proj", {}, 0, 0, KIMI_ROUTED_HIDDEN};
    Kind dgu{"L0 dense gate+up", {}, 0, 0, H}, ddn{"L0 dense down", {}, 0, 0, 5632u};
    for (const auto& L : layers) {
        if (L.is_dense_ffn) {
            if (!L.w_dense_gate) continue;
            Launch g;
            g.K = H;
            kimi_z2b::Z2bView vg{}, vu{}, vd{};
            if (!encode(L.w_dense_gate, L.s_dense_gate, 5632u, H, vg, dgu.z_bytes, bufs) ||
                !encode(L.w_dense_up, L.s_dense_up, 5632u, H, vu, dgu.z_bytes, bufs) ||
                !encode(L.w_dense_down, L.s_dense_down, H, 5632u, vd, ddn.z_bytes, bufs)) {
                std::fprintf(stderr, "dense encode failed\n");
                return 2;
            }
            g.raw = {{L.w_dense_gate, L.s_dense_gate, nullptr, 5632u}, {L.w_dense_up, L.s_dense_up, nullptr, 5632u}};
            g.z = {{vg, nullptr}, {vu, nullptr}};
            dgu.raw_bytes += 2u * mx_bytes(5632u, H);
            dgu.launches.push_back(g);
            Launch d;
            d.K = 5632u;
            d.raw = {{L.w_dense_down, L.s_dense_down, nullptr, H}};
            d.z = {{vd, nullptr}};
            ddn.raw_bytes += mx_bytes(H, 5632u);
            ddn.launches.push_back(d);
            continue;
        }
        if (!L.w_down_proj || !L.w_up_proj) continue;
        Launch d;
        d.K = H;
        kimi_z2b::Z2bView vd{}, vu{};
        if (!encode(L.w_down_proj, L.s_down_proj, L.down_count, H, vd, down.z_bytes, bufs) ||
            !encode(L.w_up_proj, L.s_up_proj, L.up_count, KIMI_ROUTED_HIDDEN, vu, up.z_bytes, bufs)) {
            std::fprintf(stderr, "L%u encode failed\n", L.layer_idx);
            return 2;
        }
        d.raw = {{L.w_down_proj, L.s_down_proj, nullptr, L.down_count}};
        d.z = {{vd, nullptr}};
        d.pf_raw = L.w_down_proj;
        d.pf_raw_b = std::min<uint32_t>(kPf, L.down_count * H);
        z2b_pf(vd, d.pf_raw_b, d.pf_z, d.pf_z_b);
        down.raw_bytes += mx_bytes(L.down_count, H);
        down.launches.push_back(d);
        Launch u;
        u.K = KIMI_ROUTED_HIDDEN;
        u.raw = {{L.w_up_proj, L.s_up_proj, nullptr, L.up_count}};
        u.z = {{vu, nullptr}};
        u.pf_raw = L.w_up_proj;
        u.pf_raw_b = std::min<uint32_t>(kPf, L.up_count * KIMI_ROUTED_HIDDEN);
        z2b_pf(vu, u.pf_raw_b, u.pf_z, u.pf_z_b);
        up.raw_bytes += mx_bytes(L.up_count, KIMI_ROUTED_HIDDEN);
        up.launches.push_back(u);
    }
    const LoadedLayer* any = nullptr;
    for (const auto& L : layers) if (!L.is_dense_ffn) { any = &L; break; }
    std::printf("rank %u: down_count %u, up_count %u; %zu MoE layers, %zu dense FFN layers\n", rank,
                any ? any->down_count : 0u, any ? any->up_count : 0u, down.launches.size(), dgu.launches.size());

    const Acts a7 = make_acts(H, 1u), a35 = make_acts(KIMI_ROUTED_HIDDEN, 2u), a56 = make_acts(5632u, 3u);
    auto acts = [&](uint32_t K) { return K == H ? a7 : (K == 5632u ? a56 : a35); };
    auto* o1 = dalloc<__nv_bfloat16>(size_t(16) * 11264u);
    auto* o2 = dalloc<__nv_bfloat16>(size_t(16) * 11264u);
    bool ok = true;
    std::printf("\n=== Size and parity ===\n");
    for (Kind* k : {&down, &up, &dgu, &ddn}) {
        if (k->launches.empty()) continue;
        std::printf("  %-22s MXFP8 %8.2f MiB -> Z2B %8.2f MiB (%.3fx)\n", k->name.c_str(), k->raw_bytes / 1048576.0,
                    k->z_bytes / 1048576.0, double(k->z_bytes) / double(k->raw_bytes));
        ok &= parity(*k, acts(k->K), o1, o2);
    }

    std::printf("\n=== Speed, us per launch: MXFP8 pack VMM vs Z2B cudaMalloc (plan wn/ks/reg; * = default plan) ===\n");
    for (Kind* k : {&down, &up, &dgu, &ddn}) {
        if (k->launches.empty()) continue;
        const bool dense = k->launches.size() == 1u;
        const std::vector<kimi::Z2bGemvPlan> plans = plans_for(k->launches[0]);
        for (int mode : dense ? std::vector<int>{2} : std::vector<int>{0, 3, 1, 4, 9, 14}) {
            char mbuf[32];
            std::snprintf(mbuf, sizeof(mbuf), "pfi+%2dus", mode - 4);
            const char* mname = mode == 0 ? "cold seq" : (mode == 1 ? "pf+events" : (mode == 3 ? "pf seq" : (mode == 2 ? "L2 flushed" : mbuf)));
            const int it = dense ? iters * 20 : iters;
            for (uint32_t M : {1u, 6u, 16u}) {
                const double r = time_kind(*k, acts(k->K), o1, M, mode, it, nullptr);
                std::printf("  %-18s %-10s M=%-2u MXFP8 %7.2f |", k->name.c_str(), mname, M, r);
                for (size_t pi = 0; pi < plans.size(); pi++) {
                    const double z = time_kind(*k, acts(k->K), o1, M, mode, it, &plans[pi]);
                    std::printf(" %s%u/%u/%d %7.2f (%+.2f)", pi == 0 ? "*" : "", plans[pi].wn, plans[pi].ks,
                                int(plans[pi].reg), z, z - r);
                }
                std::printf("\n");
                std::fflush(stdout);
            }
        }
    }
    for (void* p : bufs) cudaFree(p);
    for (auto& L : layers) L.moe_tp6_buf.ptr = nullptr;
    embed.free();
    kimi::free_pack_v6_bridge(pack);
    std::printf("\n%s\n", ok ? "[PASS] parity" : "[FAIL] parity");
    return ok ? 0 : 1;
}
