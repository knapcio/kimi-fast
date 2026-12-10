// test_down_local_agg_ab.cu — standalone one-GPU single-binary A/B of KIMI_PREFILL_DOWN_LOCAL_AGG=1
// (moe_ab_lagg: zero-global-atomic per-CTA shard accumulation + fused WHT reduce) against
// KIMI_PREFILL_DOWN_TRANSPOSED=1 (moe_ab_rowt). Synthetic sign-certified expert blobs (no model files needed).
//
// Checks 0 differing bytes across M = {1, 37, 256, 1024, 4096}, uniform / skewed (with duplicate expert slots!) /
// zipf routes, clip fallback, standalone and fused-pack modes, and times the Down stage in ABBA order
// (median of 15 after 3 warm-ups, warm and cold L2).
//
// Build & run:
//   make -C prefill_v7 build/test_down_local_agg_ab && ./prefill_v7/build/test_down_local_agg_ab [runs (default 15)]
#include "test_moe_ab.cuh"
#include "moe_prefill_v7.cuh"
#include "../include/kimi_fast.h"
#include "../include/kimi_moe_layout.cuh"
#include "../include/kimi_moe_compact_scales.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); std::exit(2); } } while (0)

constexpr uint32_t WARMUPS = 3u;
constexpr uint32_t MAX_M   = 4096u;
constexpr uint32_t EXT_ROWS = 6500u;

struct L2Flusher {
    void* buf = nullptr;
    size_t bytes = 0;
    void init() {
        int l2 = 0;
        CK(cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, 0));
        bytes = std::max<size_t>(size_t(l2) * 4u, size_t(64) << 20);
        CK(cudaMalloc(&buf, bytes));
    }
    void flush(int v) { CK(cudaMemsetAsync(buf, v & 0xFF, bytes, 0)); }
    ~L2Flusher() { if (buf) cudaFree(buf); }
};

struct Stats { float med, p25, p75; };

Stats stats_of(std::vector<float> v) {
    std::sort(v.begin(), v.end());
    auto at = [&](double q) { return v[size_t(q * double(v.size() - 1u) + 0.5)]; };
    return {at(0.5), at(0.25), at(0.75)};
}

// Build synthetic sign-consistent 896-expert blobs so both pre-WHT FC1 and post-WHT BM=80 Down certify cleanly.
void make_synth_blobs(std::vector<uint8_t>& h_blobs) {
    h_blobs.assign(size_t(KIMI_EXPERTS) * KIMI_EXPERT_STRIDE_BYTES, 0u);
    std::mt19937 rng(42u);
    // Fixed per-block sign pattern shared across all 896 experts (satisfies sign_in_ok / sign_out_ok).
    std::vector<uint16_t> in_sign(KIMI_ROUTED_HIDDEN), out_sign(KIMI_ROUTED_HIDDEN);
    for (uint32_t c = 0u; c < KIMI_ROUTED_HIDDEN; c++) {
        in_sign[c]  = (rng() & 1u) ? 0x8000u : 0u;
        out_sign[c] = (rng() & 1u) ? 0x8000u : 0u;
    }
    auto f32_to_f16_bits = [](float f) -> uint16_t {
        __half h = __float2half_rn(f);
        uint16_t u = 0u;
        std::memcpy(&u, &h, 2u);
        return u;
    };
    const uint16_t mag_su   = f32_to_f16_bits(0.125f) & 0x7FFFu;
    const uint16_t mag_sv   = f32_to_f16_bits(0.0625f) & 0x7FFFu;
    const uint16_t mag_dsv  = f32_to_f16_bits(0.03125f) & 0x7FFFu;

    for (uint32_t e = 0u; e < KIMI_EXPERTS; e++) {
        uint8_t* blob = h_blobs.data() + size_t(e) * KIMI_EXPERT_STRIDE_BYTES;
        uint32_t* codes = reinterpret_cast<uint32_t*>(blob);
        const size_t n_code_u32 = (3ull * KIMI_EXPERT_CODES_BYTES) / 4ull;
        uint32_t x = 0x9E3779B9u ^ (e * 0x85EBCA6Bu + 1u);
        for (size_t i = 0; i < n_code_u32; i++) {
            x ^= x << 13; x ^= x >> 17; x ^= x << 5;
            codes[i] = x;
        }
        uint16_t* sc = reinterpret_cast<uint16_t*>(blob + 3ull * KIMI_EXPERT_CODES_BYTES);
        // Full layout offsets: gate_su[3584], gate_sv[512], up_su[3584], up_sv[512], down_su[512], down_sv[3584].
        const uint16_t e_flip_in  = (e & 1u) ? 0x8000u : 0u;
        const uint16_t e_flip_out = ((e >> 1u) & 1u) ? 0x8000u : 0u;
        for (uint32_t c = 0u; c < KIMI_ROUTED_HIDDEN; c++) {
            sc[kimi::moe_cs::kFullGateSu + c] = mag_su  | (in_sign[c] ^ e_flip_in);
            sc[kimi::moe_cs::kFullUpSu   + c] = mag_su  | (in_sign[c] ^ e_flip_in);
            sc[kimi::moe_cs::kFullDownSv + c] = mag_dsv | (out_sign[c] ^ e_flip_out);
        }
        for (uint32_t c = 0u; c < 512u; c++) {
            sc[kimi::moe_cs::kFullGateSv + c] = mag_sv;
            sc[kimi::moe_cs::kFullUpSv   + c] = mag_sv;
            sc[kimi::moe_cs::kFullDownSu + c] = mag_sv;
        }
    }
}

void make_routes(int kind, uint32_t M, uint32_t fb_row, std::vector<uint32_t>& ids, std::vector<float>& gates) {
    ids.assign(size_t(M) * KIMI_TOP_K, 0u);
    gates.assign(size_t(M) * KIMI_TOP_K, 0.0f);
    std::vector<double> cdf;
    std::mt19937 rng(777u + uint32_t(kind));
    if (kind == 2) {
        double acc = 0.0;
        for (uint32_t i = 0u; i < KIMI_EXPERTS; i++) cdf.push_back(acc += 1.0 / std::pow(double(i + 1u), 0.8));
    }
    for (uint32_t r = 0u; r < M; r++) {
        uint32_t k = 0u;
        while (k < KIMI_TOP_K) {
            uint32_t e = 0u;
            if (kind == 0) {
                e = (r * 37u + k * 53u) % KIMI_EXPERTS;
            } else if (kind == 1) {
                // Intentionally allows duplicate experts within a row (same as test_prefill_v7 AbRoute::Skewed).
                e = (k < 11u) ? ((r * 13u + k * 17u) % 200u) : ((r * 37u + k * 53u) % KIMI_EXPERTS);
            } else {
                std::uniform_real_distribution<double> u01(0.0, cdf.back());
                e = uint32_t(std::min<size_t>(
                    size_t(std::lower_bound(cdf.begin(), cdf.end(), u01(rng)) - cdf.begin()),
                    KIMI_EXPERTS - 1u));
                bool dup = false;
                for (uint32_t q = 0u; q < k; q++) dup |= (ids[size_t(r) * 16u + q] == e);
                if (dup) continue;
            }
            ids[size_t(r) * 16u + k]   = e;
            gates[size_t(r) * 16u + k] = (r == fb_row) ? 5000.0f : (0.04f + 0.004f * float(k));
            k++;
        }
    }
}

uint64_t diff_bytes(const void* a, const void* b, size_t n) {
    const auto* x = static_cast<const uint8_t*>(a);
    const auto* y = static_cast<const uint8_t*>(b);
    uint64_t d = 0u;
    for (size_t i = 0; i < n; i++) d += (x[i] != y[i]) ? 1u : 0u;
    return d;
}

}  // namespace

int main(int argc, char** argv) {
    const uint32_t runs = (argc > 1) ? uint32_t(std::max(9, std::atoi(argv[1]))) : 15u;
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("Device 0: %s (sm_%d%d, %d SMs, L2 %d KiB), %u timed runs after %u warm-ups, ABBA\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount, prop.l2CacheSize >> 10, runs, WARMUPS);

    MoeAbApi a_rowt = moe_ab_rowt::moe_ab_api();
    MoeAbApi a_lagg = moe_ab_lagg::moe_ab_api();
    if (!a_rowt.alloc() || !a_lagg.alloc()) {
        std::fprintf(stderr, "Scratch alloc failed\n");
        return 2;
    }

    std::vector<uint8_t> h_blobs;
    make_synth_blobs(h_blobs);
    uint8_t* d_blobs = nullptr;
    CK(cudaMalloc(&d_blobs, h_blobs.size()));
    CK(cudaMemcpy(d_blobs, h_blobs.data(), h_blobs.size(), cudaMemcpyHostToDevice));

    std::vector<uint16_t> h_x(size_t(MAX_M) * KIMI_ROUTED_HIDDEN);
    std::mt19937 rng(123u);
    for (auto& v : h_x) {
        float f = (float(rng() & 0xFFFFu) / 32767.5f - 1.0f) * 0.25f;
        __nv_bfloat16 b = __float2bfloat16_rn(f);
        std::memcpy(&v, &b, 2u);
    }
    __nv_bfloat16* d_x = nullptr;
    uint32_t* d_ids = nullptr;
    float *d_gates = nullptr, *d_ext = nullptr, *d_out0 = nullptr, *d_out1 = nullptr;
    int32_t *d_q0 = nullptr, *d_q1 = nullptr;
    uint32_t *d_ok0 = nullptr, *d_ok1 = nullptr, *d_tr0 = nullptr, *d_tr1 = nullptr;
    CK(cudaMalloc(&d_x, h_x.size() * 2u));
    CK(cudaMemcpy(d_x, h_x.data(), h_x.size() * 2u, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_ids, size_t(MAX_M) * KIMI_TOP_K * 4u));
    CK(cudaMalloc(&d_gates, size_t(MAX_M) * KIMI_TOP_K * 4u));
    CK(cudaMalloc(&d_ext, size_t(EXT_ROWS) * KIMI_ROUTED_HIDDEN * 4u));
    CK(cudaMalloc(&d_out0, size_t(MAX_M) * KIMI_ROUTED_HIDDEN * 4u));
    CK(cudaMalloc(&d_out1, size_t(MAX_M) * KIMI_ROUTED_HIDDEN * 4u));
    CK(cudaMalloc(&d_q0, size_t(MAX_M) * KIMI_ROUTED_HIDDEN * 4u));
    CK(cudaMalloc(&d_q1, size_t(MAX_M) * KIMI_ROUTED_HIDDEN * 4u));
    CK(cudaMalloc(&d_ok0, 28u * 4u));
    CK(cudaMalloc(&d_ok1, 28u * 4u));
    CK(cudaMalloc(&d_tr0, 4u * 4u));
    CK(cudaMalloc(&d_tr1, 4u * 4u));

    cudaStream_t st = nullptr;
    CK(cudaStreamCreate(&st));
    L2Flusher fl;
    fl.init();

    // Byte-equality sweep (standalone + fused-pack, uniform / skewed-with-dups / zipf / clip-fallback).
    struct Case { const char* name; uint32_t M; int kind; uint32_t fb_row; bool fused; };
    const Case cases[] = {
        {"M=1    uniform standalone",    1u,    0, UINT32_MAX, false},
        {"M=37   skewed  standalone",    37u,   1, UINT32_MAX, false},
        {"M=256  zipf    fused_pack",    256u,  2, UINT32_MAX, true},
        {"M=1024 skewed  fused_pack",    1024u, 1, UINT32_MAX, true},
        {"M=4096 uniform standalone",    4096u, 0, UINT32_MAX, false},
        {"M=4096 skewed  standalone",    4096u, 1, UINT32_MAX, false},
        {"M=4096 zipf    fused_pack",    4096u, 2, UINT32_MAX, true},
        {"M=256  clip-fb standalone",    256u,  0, 17u,        false},
    };
    uint64_t total_diff = 0u;
    for (const auto& c : cases) {
        std::vector<uint32_t> h_ids;
        std::vector<float> h_g;
        make_routes(c.kind, c.M, c.fb_row, h_ids, h_g);
        CK(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * 4u, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_gates, h_g.data(), h_g.size() * 4u, cudaMemcpyHostToDevice));
        const size_t nbytes = size_t(c.M) * KIMI_ROUTED_HIDDEN * 4u;
        CK(cudaMemset(d_out0, 0x7F, nbytes));
        CK(cudaMemset(d_out1, 0xA5, nbytes));
        CK(cudaMemset(d_q0, 0x3C, nbytes));
        CK(cudaMemset(d_q1, 0x5A, nbytes));
        CK(cudaMemset(d_ok0, 0xEE, 28u * 4u));
        CK(cudaMemset(d_ok1, 0xEE, 28u * 4u));
        CK(cudaMemset(d_tr0, 0xEE, 4u * 4u));
        CK(cudaMemset(d_tr1, 0xEE, 4u * 4u));

        MoeAbCall c0{}, c1{};
        c0.x = c1.x = d_x;
        c0.ids = c1.ids = d_ids;
        c0.gates = c1.gates = d_gates;
        c0.blobs = c1.blobs = d_blobs;
        c0.M = c1.M = c.M;
        c0.ext = c1.ext = d_ext;
        c0.ext_rows = c1.ext_rows = EXT_ROWS;
        c0.prewht = c1.prewht = 1;
        c0.postwht = c1.postwht = 1;
        c0.out = d_out0; c1.out = d_out1;
        c0.sign_trace = d_tr0; c1.sign_trace = d_tr1;
        if (c.fused) { c0.q14 = d_q0; c0.pass_ok = d_ok0; c1.q14 = d_q1; c1.pass_ok = d_ok1; }
        if (!a_rowt.run(c0, st) || !a_lagg.run(c1, st)) {
            std::fprintf(stderr, "FAIL: launch failed on %s\n", c.name);
            return 1;
        }
        CK(cudaStreamSynchronize(st));
        std::vector<uint8_t> b0(nbytes), b1(nbytes);
        CK(cudaMemcpy(b0.data(), c.fused ? static_cast<void*>(d_q0) : static_cast<void*>(d_out0), nbytes, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(b1.data(), c.fused ? static_cast<void*>(d_q1) : static_cast<void*>(d_out1), nbytes, cudaMemcpyDeviceToHost));
        uint64_t d = diff_bytes(b0.data(), b1.data(), nbytes);
        uint32_t tr0[4] = {}, tr1[4] = {};
        CK(cudaMemcpy(tr0, d_tr0, sizeof(tr0), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(tr1, d_tr1, sizeof(tr1), cudaMemcpyDeviceToHost));
        const uint32_t exp_out_ok = (c.fb_row == UINT32_MAX) ? 1u : 0u;
        const bool trace_ok = (std::memcmp(tr0, tr1, sizeof(tr0)) == 0) &&
                              (tr0[0] == 1u && tr0[2] == 1u && tr0[1] == 1u && tr0[3] == exp_out_ok);
        if (!trace_ok) d++;
        if (c.fused) {
            uint32_t ok0[28], ok1[28];
            CK(cudaMemcpy(ok0, d_ok0, sizeof(ok0), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(ok1, d_ok1, sizeof(ok1), cudaMemcpyDeviceToHost));
            d += diff_bytes(ok0, ok1, sizeof(ok0));
        }
        total_diff += d;
        std::printf("  [BYTE] %-28s diff=%llu trace=[%u,%u->%u,%u] %s\n",
                    c.name, (unsigned long long)d, tr0[0], tr0[1], tr0[2], tr0[3], (d == 0u) ? "OK" : "FAIL");
    }

    // Timing at M=4096 (Down stage: ev_fc1 -> ev_end, ABBA order, median of 15 after 3 warm-ups).
    const char* rnames[3] = {"uniform", "skewed", "zipf"};
    cudaEvent_t e0, e_fc1, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e_fc1));
    CK(cudaEventCreate(&e1));
    for (int kind = 0; kind < 3; kind++) {
        std::vector<uint32_t> h_ids;
        std::vector<float> h_g;
        make_routes(kind, MAX_M, UINT32_MAX, h_ids, h_g);
        CK(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * 4u, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_gates, h_g.data(), h_g.size() * 4u, cudaMemcpyHostToDevice));

        auto run_arm = [&](int v) {
            MoeAbCall call{};
            call.x = d_x; call.ids = d_ids; call.gates = d_gates; call.blobs = d_blobs;
            call.M = MAX_M; call.ext = d_ext; call.ext_rows = EXT_ROWS;
            call.prewht = 1; call.postwht = 1;
            call.out = v ? d_out1 : d_out0;
            call.ev_fc1 = e_fc1;
            if (!(v ? a_lagg : a_rowt).run(call, st)) { std::fprintf(stderr, "launch failed\n"); std::exit(2); }
        };
        for (bool cold : {false, true}) {
            for (uint32_t w = 0u; w < WARMUPS; w++) { run_arm(0); run_arm(1); }
            CK(cudaStreamSynchronize(st));
            std::vector<float> dn[2], tot[2];
            for (uint32_t r = 0u; r < runs; r++) {
                for (uint32_t k = 0u; k < 2u; k++) {
                    const int v = int((r & 1u) ? (1u - k) : k);
                    if (cold) fl.flush(int(r * 2u + k));
                    CK(cudaEventRecord(e0, st));
                    run_arm(v);
                    CK(cudaEventRecord(e1, st));
                    CK(cudaEventSynchronize(e1));
                    float ms_dn = 0.f, ms_tot = 0.f;
                    CK(cudaEventElapsedTime(&ms_dn, e_fc1, e1));
                    CK(cudaEventElapsedTime(&ms_tot, e0, e1));
                    dn[v].push_back(ms_dn);
                    tot[v].push_back(ms_tot);
                }
            }
            Stats sd0 = stats_of(dn[0]), sd1 = stats_of(dn[1]);
            Stats st0 = stats_of(tot[0]), st1 = stats_of(tot[1]);
            std::printf("  [TIME M=4096 %-7s %-9s] Down: rowt %.3f ms [%.3f..%.3f]  lagg %.3f ms [%.3f..%.3f]  delta %+.2f%% (x92: %+.1f ms) | Total: %.3f vs %.3f ms\n",
                        rnames[kind], cold ? "cold-call" : "warm",
                        sd0.med, sd0.p25, sd0.p75, sd1.med, sd1.p25, sd1.p75,
                        100.0 * (sd1.med - sd0.med) / std::max(sd0.med, 1e-4f),
                        (sd1.med - sd0.med) * float(KIMI_NUM_MOE_LAYERS), st0.med, st1.med);
        }
    }

    CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e_fc1)); CK(cudaEventDestroy(e1));
    CK(cudaStreamDestroy(st));
    cudaFree(d_blobs); cudaFree(d_x); cudaFree(d_ids); cudaFree(d_gates); cudaFree(d_ext);
    cudaFree(d_out0); cudaFree(d_out1); cudaFree(d_q0); cudaFree(d_q1); cudaFree(d_ok0); cudaFree(d_ok1);
    cudaFree(d_tr0); cudaFree(d_tr1);
    a_rowt.free(); a_lagg.free();
    std::printf("\nSUMMARY KIMI_PREFILL_DOWN_LOCAL_AGG: total_diff_bytes=%llu -> %s\n",
                (unsigned long long)total_diff, total_diff == 0u ? "PASS" : "FAIL");
    return (total_diff == 0u) ? 0 : 1;
}
