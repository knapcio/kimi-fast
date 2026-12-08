// bench/test_z2b_mxfp8_parity.cu — Z2B-MXFP8 v2 parity + speed microbenchmark (GB10 sm_121a).
//
// For every tensor:
//   1. host encode + fail-closed validation, upload,
//   2. GPU decode-to-L1 must reproduce every E4M3 byte and every UE8M0 scale,
//   3. Z2B GEMV vs raw kimi_mxfp8_gemv_q4_kernel (launch_mxfp8_gemv_multi) for M = 1, 6, 16 and the
//      explicit wide-verification rows M = 24, 48, 64 (multi-tile kernel vs the MXFP8 17..64-row kernel):
//      BF16 outputs must be bit-identical under the default plan and under every other valid
//      kernel plan (wn 1/2 x ks 4/8 x ring/register escape reader),
//   4. corrupt blobs must be rejected by z2b_upload (ESC stream underrun, DELTA4 row_base 250 +
//      delta 6) and invalid forced plans by the launcher,
//   5. cold-L2 timing (raw and Z2B each rotated through >= 256 MiB of replicas) of raw vs Z2B GEMV
//      at M = 1, 6, 16 on kda qkvg, o_proj, down_proj, up_proj and the lm_head shard.
// Exit code is non-zero on any parity or rejection failure. Speed is reported, never asserted.
//
// Usage:
//   test_z2b_mxfp8_parity [--quick] [--plans]       synthetic Gaussian + heavy-tailed weights
//   test_z2b_mxfp8_parity --pack <rankR.kimi> [...]  every L1 MXFP8 tensor of a KIMIV807 rank pack:
//                                                   exact compression, byte-exact decode, M = 1/6/16
//                                                   parity (other plans at M = 6), then timing on
//                                                   the first real tensor of each benchmark class
//   --plans: also time every valid non-default plan (tuning aid).
// pack_v6 constants must be declared before kimi_fast.h defines same-named macros.
#include "../pack_v6/kimi_pack_v6.h"
#include "kimi_kernels.cuh"
#include "kimi_z2b_mxfp8_cuda.h"
#include "z2b_mxfp8_synth.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <map>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); std::exit(2); } } while (0)

namespace {

using kimi::Z2bDeviceTensor;
using kimi::Z2bGemvPlan;
using kimi::Z2bSeg;

bool g_time_plans = false;

unsigned host_threads() {
    const unsigned n = std::thread::hardware_concurrency();
    return n ? n : 8u;
}

struct DevTensor {
    uint8_t* w = nullptr;  // L1 tiles
    uint8_t* s = nullptr;  // scales
    uint32_t N = 0, K = 0;
};

DevTensor upload(const std::vector<uint8_t>& w, const std::vector<uint8_t>& s, uint32_t N, uint32_t K) {
    DevTensor d;
    d.N = N; d.K = K;
    CK(cudaMalloc(&d.w, w.size()));
    CK(cudaMalloc(&d.s, s.size()));
    CK(cudaMemcpy(d.w, w.data(), w.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d.s, s.data(), s.size(), cudaMemcpyHostToDevice));
    return d;
}

void free_dev(DevTensor& d) { cudaFree(d.w); cudaFree(d.s); d = DevTensor{}; }

bool same_device_bytes(const uint8_t* a_dev, const uint8_t* b_host, size_t n, const char* name, const char* what) {
    std::vector<uint8_t> h(n);
    CK(cudaMemcpy(h.data(), a_dev, n, cudaMemcpyDeviceToHost));
    if (std::memcmp(h.data(), b_host, n) == 0) return true;
    size_t i = 0;
    while (i < n && h[i] == b_host[i]) i++;
    std::printf("  [FAIL] %s %s: first byte mismatch at %zu (gpu 0x%02x ref 0x%02x)\n", name, what, i, h[i], b_host[i]);
    return false;
}

std::string plan_str(const Z2bGemvPlan& p) {
    char b[48];
    std::snprintf(b, sizeof(b), "wn%u/ks%u/%s", p.wn, p.ks, p.reg ? "reg" : "ring");
    return b;
}

// Every plan the launcher accepts for these segments, default plan first.
std::vector<Z2bGemvPlan> valid_plans(const std::vector<Z2bSeg>& z, uint32_t K) {
    const Z2bGemvPlan def = kimi::z2b_gemv_plan(z.data(), uint32_t(z.size()), K);
    std::vector<Z2bGemvPlan> out{def};
    for (uint32_t wn : {1u, 2u}) {
        for (uint32_t ks : {4u, 8u}) {
            for (bool reg : {false, true}) {
                Z2bGemvPlan p;
                p.wn = wn; p.ks = ks; p.reg = reg;
                const bool same = p.wn == def.wn && p.ks == def.ks && p.reg == def.reg;
                if (!same && kimi::z2b_gemv_plan_ok(p, z.data(), uint32_t(z.size()), K)) out.push_back(p);
            }
        }
    }
    return out;
}

// Quantized activations [M, K] from Gaussian BF16 via the engine's act-quant kernel.
struct Acts {
    uint8_t* xq = nullptr;
    uint8_t* xs = nullptr;
    __nv_bfloat16* x = nullptr;
};

Acts make_acts(uint32_t M, uint32_t K, uint64_t seed) {
    Acts a;
    std::vector<uint16_t> hx(size_t(M) * K);
    z2b_synth::Rng r(seed);
    for (auto& v : hx) {
        const float f = z2b_synth::round_bf16(r.gauss());
        uint32_t u;
        std::memcpy(&u, &f, 4);
        v = uint16_t(u >> 16);
    }
    CK(cudaMalloc(&a.x, hx.size() * 2u));
    CK(cudaMalloc(&a.xq, hx.size()));
    CK(cudaMalloc(&a.xs, hx.size() / 32u));
    CK(cudaMemcpy(a.x, hx.data(), hx.size() * 2u, cudaMemcpyHostToDevice));
    kimi::launch_act_quant_bf16_to_mxfp8(a.x, a.xq, a.xs, M, K, nullptr, nullptr);
    CK(cudaDeviceSynchronize());
    return a;
}

void free_acts(Acts& a) { cudaFree(a.x); cudaFree(a.xq); cudaFree(a.xs); a = Acts{}; }

// Raw GEMV once, then Z2B under `plan` (nullptr = default); outputs must be bit-identical.
bool gemv_parity(const std::vector<kimi::Fp8Seg>& raw, const std::vector<Z2bSeg>& z, uint32_t K, uint32_t M,
                 const Z2bGemvPlan* plan, const char* tag) {
    Acts a = make_acts(M, K, 77u + M);
    for (const Z2bSeg& sg : z) CK(cudaMemset(sg.out, 0xFF, size_t(M) * sg.w.N * 2u));  // NaN poison
    bool ok = kimi::launch_z2b_mxfp8_gemv_multi(a.xq, a.xs, z.data(), uint32_t(z.size()), K, nullptr, M, nullptr, plan);
    kimi::launch_mxfp8_gemv_multi(a.xq, a.xs, raw.data(), uint32_t(raw.size()), K, nullptr, M, nullptr, nullptr);
    CK(cudaDeviceSynchronize());
    CK(cudaGetLastError());
    for (size_t i = 0; ok && i < raw.size(); i++) {
        const size_t n = size_t(M) * raw[i].N;
        std::vector<uint16_t> yr(n), yz(n);
        CK(cudaMemcpy(yr.data(), raw[i].out, n * 2u, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(yz.data(), z[i].out, n * 2u, cudaMemcpyDeviceToHost));
        size_t bad = 0;
        for (size_t j = 0; j < n; j++) bad += (yr[j] != yz[j]);
        if (bad != 0u) {
            std::printf("  [FAIL] %s M=%u seg %zu plan %s: %zu of %zu BF16 outputs differ\n", tag, M, i,
                        plan ? plan_str(*plan).c_str() : "default", bad, n);
            ok = false;
        }
    }
    if (!ok && plan == nullptr) std::printf("  [FAIL] %s M=%u default-plan launch/parity failed\n", tag, M);
    free_acts(a);
    return ok;
}

// Parity of the default plan at `ms`, and of every other valid plan at `ms_other`.
bool parity_all_plans(const std::vector<kimi::Fp8Seg>& rs, const std::vector<Z2bSeg>& zs, uint32_t K,
                      const std::vector<uint32_t>& ms, const std::vector<uint32_t>& ms_other, const char* tag,
                      uint32_t* nplans) {
    bool ok = true;
    for (uint32_t M : ms) ok = ok && gemv_parity(rs, zs, K, M, nullptr, tag);
    const std::vector<Z2bGemvPlan> plans = valid_plans(zs, K);
    for (size_t i = 1; ok && i < plans.size(); i++) {
        for (uint32_t M : ms_other) ok = ok && gemv_parity(rs, zs, K, M, &plans[i], tag);
    }
    if (nplans) *nplans = uint32_t(plans.size());
    return ok;
}

// Encode + validate + upload; GPU decode-to-L1 byte-exact (weights and scales); GEMV parity.
bool verify_tensor(const char* name, const DevTensor& d, const std::vector<uint8_t>& w, const std::vector<uint8_t>& s,
                   Z2bDeviceTensor& z, kimi_z2b::Z2bStats* st, const std::vector<uint32_t>& ms_other,
                   uint32_t* nplans) {
    std::vector<uint8_t> blob;
    if (!kimi_z2b::z2b_encode(w.data(), s.data(), d.N, d.K, host_threads(), blob, st) || !kimi::z2b_upload(blob, z)) {
        std::printf("  [FAIL] %s: encode/validate/upload failed\n", name);
        return false;
    }
    bool ok = true;
    uint8_t *dw = nullptr, *ds = nullptr;
    CK(cudaMalloc(&dw, w.size()));
    CK(cudaMalloc(&ds, s.size()));
    CK(cudaMemset(dw, 0xA5, w.size()));
    CK(cudaMemset(ds, 0xA5, s.size()));
    ok &= kimi::launch_z2b_mxfp8_decode_l1(z.view, dw, ds, nullptr);
    CK(cudaDeviceSynchronize());
    ok &= same_device_bytes(dw, w.data(), w.size(), name, "GPU decode-to-L1 weights");
    ok &= same_device_bytes(ds, s.data(), s.size(), name, "GPU decode-to-L1 scales");
    cudaFree(dw);
    cudaFree(ds);
    __nv_bfloat16 *yr = nullptr, *yz = nullptr;
    CK(cudaMalloc(&yr, size_t(64) * d.N * 2u));
    CK(cudaMalloc(&yz, size_t(64) * d.N * 2u));
    const std::vector<kimi::Fp8Seg> rs{kimi::Fp8Seg{d.w, d.s, yr, d.N}};
    const std::vector<Z2bSeg> zs{Z2bSeg{z.view, yz}};
    // 24 / 48 / 64: explicit wide-verification rows (multi-tile Z2B kernel vs the MXFP8 17..64-row kernel).
    if (ok) ok = parity_all_plans(rs, zs, d.K, {1u, 6u, 16u, 24u, 48u, 64u}, ms_other, name, nplans);
    cudaFree(yr);
    cudaFree(yz);
    return ok;
}

// ---------------------------------------------------------------------------
// Negative tests: corrupt blobs never reach the device, invalid forced plans never launch.
// ---------------------------------------------------------------------------
bool rejects_corrupt(const std::vector<uint8_t>& blob, const std::vector<Z2bSeg>& zs, uint32_t K) {
    kimi_z2b::Z2bHeader h;
    std::memcpy(&h, blob.data(), sizeof(h));
    const kimi_z2b::Z2bLayout L = kimi_z2b::z2b_layout(h);
    const uint32_t P = h.K >> 6;
    bool ok = true;
    auto expect_reject = [&](const char* what, std::vector<uint8_t> b) {
        Z2bDeviceTensor z;
        if (kimi::z2b_upload(b, z)) {
            std::printf("  [FAIL] z2b_upload accepted corrupt blob: %s\n", what);
            kimi::z2b_free_device_tensor(z);
            ok = false;
        }
    };
    // ESC stream underrun: one plane1 word of the first non-empty half-group claims 16 escapes.
    for (uint32_t g = 0; g < L.ngroups; g++) {
        uint32_t p0, p1;
        kimi_z2b::z2b_group_panels(P, g % kimi_z2b::Z2B_GPR, p0, p1);
        if (p0 >= p1) continue;
        std::vector<uint8_t> b = blob;
        uint32_t* c = reinterpret_cast<uint32_t*>(b.data() + L.off_panels) +
                      (size_t(g / kimi_z2b::Z2B_GPR) * P + p0) * kimi_z2b::Z2B_PANEL_WORDS + kimi_z2b::Z2B_P1_WORD;
        for (uint32_t l = 0; l < 32u; l++) {
            if (kimi_z2b::z2b_esc_count(c[l]) == 0u) {
                c[l] = 0xFFFFFFFFu;
                expect_reject("ESC stream underrun", b);
                break;
            }
        }
        break;
    }
    if (h.scale_mode == kimi_z2b::Z2B_SCALE_DELTA4) {
        std::vector<uint8_t> b = blob;
        b[L.off_rbase] = 250u;  // row 0: 250 + 6 = 256 would wrap uint8
        b[L.off_scale] = 6u;
        expect_reject("DELTA4 row_base 250 + delta 6", b);
    }
    // Forced plans that are invalid for this tensor (register path on ranges > 64 words, KS = 8 with
    // wn = 2) must not launch; the segments are otherwise valid, so only the plan check can refuse.
    Z2bGemvPlan bad[2];
    bad[0].wn = 2u; bad[0].ks = 4u; bad[0].reg = true;
    bad[1].wn = 2u; bad[1].ks = 8u; bad[1].reg = false;
    std::vector<Z2bSeg> live = zs;
    std::vector<__nv_bfloat16*> ys(live.size(), nullptr);
    for (size_t i = 0; i < live.size(); i++) {
        CK(cudaMalloc(&ys[i], size_t(live[i].w.N) * 2u));
        live[i].out = ys[i];
    }
    Acts a = make_acts(1u, K, 3u);
    if (!kimi::launch_z2b_mxfp8_gemv_multi(a.xq, a.xs, live.data(), uint32_t(live.size()), K, nullptr, 1u, nullptr)) {
        std::printf("  [FAIL] launcher refused the default plan\n");
        ok = false;
    }
    for (const Z2bGemvPlan& p : bad) {
        if (kimi::z2b_gemv_plan_ok(p, live.data(), uint32_t(live.size()), K)) continue;
        if (kimi::launch_z2b_mxfp8_gemv_multi(a.xq, a.xs, live.data(), uint32_t(live.size()), K, nullptr, 1u, nullptr, &p)) {
            std::printf("  [FAIL] launcher accepted invalid forced plan %s\n", plan_str(p).c_str());
            ok = false;
        }
    }
    CK(cudaDeviceSynchronize());
    free_acts(a);
    for (__nv_bfloat16* y : ys) cudaFree(y);
    return ok;
}

// ---------------------------------------------------------------------------
// Cold-L2 timing: raw and Z2B each rotate over replicas covering >= 256 MiB.
// ---------------------------------------------------------------------------
template <class F>
double time_rotation(F&& launch_r, uint32_t R, int rounds) {
    cudaEvent_t t0, t1;
    CK(cudaEventCreate(&t0));
    CK(cudaEventCreate(&t1));
    for (int warm = 0; warm < 2; warm++) for (uint32_t r = 0; r < R; r++) launch_r(r);
    CK(cudaEventRecord(t0));
    for (int it = 0; it < rounds; it++) for (uint32_t r = 0; r < R; r++) launch_r(r);
    CK(cudaEventRecord(t1));
    CK(cudaEventSynchronize(t1));
    float ms = 0.0f;
    CK(cudaEventElapsedTime(&ms, t0, t1));
    CK(cudaGetLastError());
    cudaEventDestroy(t0);
    cudaEventDestroy(t1);
    return double(ms) * 1000.0 / double(rounds * int(R));
}

// Replicated raw and Z2B copies of one tensor plus activations for one M.
struct Rotation {
    std::vector<DevTensor> rr;
    std::vector<uint8_t*> zb;
    std::vector<kimi::Fp8Seg> rs;
    std::vector<Z2bSeg> zs;
    Acts a;
    __nv_bfloat16* y = nullptr;
};

Rotation make_rotation(const DevTensor& d, const Z2bDeviceTensor& z, uint32_t M) {
    Rotation ro;
    const size_t wb = size_t(d.N) * d.K, sb = wb / 32u;
    const uint32_t Rr = uint32_t((256ull << 20) / (wb + sb) + 1u), Rz = uint32_t((256ull << 20) / z.size + 1u);
    ro.rr.assign(Rr, d);
    ro.zb.assign(Rz, z.blob);
    for (uint32_t r = 1; r < Rr; r++) {
        CK(cudaMalloc(&ro.rr[r].w, wb));
        CK(cudaMalloc(&ro.rr[r].s, sb));
        CK(cudaMemcpy(ro.rr[r].w, d.w, wb, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(ro.rr[r].s, d.s, sb, cudaMemcpyDeviceToDevice));
    }
    for (uint32_t r = 1; r < Rz; r++) {
        CK(cudaMalloc(&ro.zb[r], z.size));
        CK(cudaMemcpy(ro.zb[r], z.blob, z.size, cudaMemcpyDeviceToDevice));
    }
    ro.a = make_acts(M, d.K, 5u);
    CK(cudaMalloc(&ro.y, size_t(M) * d.N * 2u));
    for (uint32_t r = 0; r < Rr; r++) ro.rs.push_back(kimi::Fp8Seg{ro.rr[r].w, ro.rr[r].s, ro.y, d.N});
    for (uint32_t r = 0; r < Rz; r++) ro.zs.push_back(Z2bSeg{kimi_z2b::z2b_view_from_blob(ro.zb[r], z.hdr), ro.y});
    return ro;
}

void free_rotation(Rotation& ro) {
    cudaFree(ro.y);
    free_acts(ro.a);
    for (size_t r = 1; r < ro.rr.size(); r++) free_dev(ro.rr[r]);
    for (size_t r = 1; r < ro.zb.size(); r++) cudaFree(ro.zb[r]);
    ro = Rotation{};
}

// Prints one row per M (and per extra plan with --plans); returns true when the default plan beats
// raw by > 2% at every M.
bool bench_shape(const char* name, const DevTensor& d, const Z2bDeviceTensor& z, int rounds) {
    const double nw = double(d.N) * d.K, raw = nw + nw / 32.0, zb = double(z.size);
    const std::vector<Z2bSeg> one{Z2bSeg{z.view, nullptr}};
    const std::vector<Z2bGemvPlan> plans = valid_plans(one, d.K);
    bool wins = true;
    std::printf("    %-16s %5ux%-5u  %.3f bpw (ratio %.4f, scales %s)  default plan %s\n", name, d.N, d.K,
                8.0 * zb / nw, zb / raw, z.view.scale4 ? "4-bit" : "8-bit", plan_str(plans[0]).c_str());
    for (uint32_t M : {1u, 6u, 16u}) {
        Rotation ro = make_rotation(d, z, M);
        const uint32_t Rr = uint32_t(ro.rs.size()), Rz = uint32_t(ro.zs.size());
        const double raw_us = time_rotation([&](uint32_t r) {
            kimi::launch_mxfp8_gemv_multi(ro.a.xq, ro.a.xs, &ro.rs[r], 1u, d.K, nullptr, M, nullptr, nullptr);
        }, Rr, rounds);
        for (size_t pi = 0; pi < (g_time_plans ? plans.size() : 1u); pi++) {
            const Z2bGemvPlan* pl = pi ? &plans[pi] : nullptr;
            const double z_us = time_rotation([&](uint32_t r) {
                kimi::launch_z2b_mxfp8_gemv_multi(ro.a.xq, ro.a.xs, &ro.zs[r], 1u, d.K, nullptr, M, nullptr, pl);
            }, Rz, rounds);
            const double sp = raw_us / z_us;
            if (pi == 0) wins &= (sp > 1.02);
            std::printf("      M=%-2u %-15s raw %8.1f us (%6.1f GB/s)  z2b %8.1f us (%6.1f GB/s eff, %6.1f GB/s read)  "
                        "speedup %.3fx %s\n", M, pi ? plan_str(plans[pi]).c_str() : "default", raw_us,
                        raw / raw_us * 1e-3, z_us, raw / z_us * 1e-3, zb / z_us * 1e-3, sp, sp > 1.02 ? "Z2B" : "raw");
        }
        free_rotation(ro);
    }
    return wins;
}

// Multi-segment launch parity (mirrors the decode q/k/v/g launch): rows split into `parts` tensors.
bool multiseg_parity(const std::vector<uint8_t>& w, const std::vector<uint8_t>& s, uint32_t N, uint32_t K,
                     uint32_t parts) {
    const uint32_t n = N / parts;
    std::vector<DevTensor> d(parts);
    std::vector<Z2bDeviceTensor> z(parts);
    std::vector<__nv_bfloat16*> yr(parts), yz(parts);
    bool ok = true;
    for (uint32_t i = 0; i < parts; i++) {
        const std::vector<uint8_t> wi(w.begin() + size_t(i) * n * K, w.begin() + size_t(i + 1u) * n * K);
        const std::vector<uint8_t> si(s.begin() + size_t(i) * n * (K / 32u), s.begin() + size_t(i + 1u) * n * (K / 32u));
        d[i] = upload(wi, si, n, K);
        std::vector<uint8_t> blob;
        ok = ok && kimi_z2b::z2b_encode(wi.data(), si.data(), n, K, host_threads(), blob, nullptr) &&
             kimi::z2b_upload(blob, z[i]);
        CK(cudaMalloc(&yr[i], size_t(64) * n * 2u));
        CK(cudaMalloc(&yz[i], size_t(64) * n * 2u));
    }
    std::vector<kimi::Fp8Seg> rs;
    std::vector<Z2bSeg> zs;
    for (uint32_t i = 0; i < parts; i++) {
        rs.push_back(kimi::Fp8Seg{d[i].w, d[i].s, yr[i], n});
        zs.push_back(Z2bSeg{z[i].view, yz[i]});
    }
    uint32_t nplans = 0;
    if (ok) ok = parity_all_plans(rs, zs, K, {1u, 6u, 16u, 48u}, {1u, 6u, 16u, 40u}, "multi-seg", &nplans);
    for (uint32_t i = 0; i < parts; i++) {
        free_dev(d[i]);
        kimi::z2b_free_device_tensor(z[i]);
        cudaFree(yr[i]);
        cudaFree(yz[i]);
    }
    std::printf("  [%s] %u-segment launch (N=%u each, K=%u), M=1/6/16/40/48 bit-exact under %u plans\n", ok ? "PASS" : "FAIL",
                parts, n, K, nplans);
    return ok;
}

// ---------------------------------------------------------------------------
// Synthetic weights
// ---------------------------------------------------------------------------
struct SynthShape {
    const char* name;
    uint32_t N, K;
    bool timed;
};

// heavy: 0 Gaussian, 1 heavy-tailed, 2 uniform random bytes + wide random scales (adversarial
// parity stress: ~81% ESC, panels spanning several ring windows, 8-bit scale fallback).
bool run_synth_case(const SynthShape& sh, int heavy, bool quick, std::string& winners) {
    std::vector<uint8_t> w, s;
    if (heavy == 2) z2b_synth::make_l1_random(sh.N, sh.K, 99u + sh.N + sh.K, 100u, 140u, w, s);
    else z2b_synth::make_l1_mxfp8(sh.N, sh.K, 1234u + sh.N + sh.K, heavy, w, s);
    DevTensor d = upload(w, s, sh.N, sh.K);
    Z2bDeviceTensor z;
    kimi_z2b::Z2bStats st;
    uint32_t nplans = 0;
    bool ok = verify_tensor(sh.name, d, w, s, z, &st, {1u, 6u, 16u}, &nplans);
    if (ok) {
        std::vector<uint8_t> blob;
        const std::vector<Z2bSeg> zs{Z2bSeg{z.view, nullptr}};
        ok = kimi_z2b::z2b_encode(w.data(), s.data(), sh.N, sh.K, host_threads(), blob, nullptr) &&
             rejects_corrupt(blob, zs, sh.K);
    }
    const double nw = double(sh.N) * sh.K;
    std::printf("  %-16s N=%5u K=%5u  %.3f bpw  ratio %.4f  ESC %5.2f%%  words half/slice %u/%u  "
                "parity %s (%u plans)  corrupt-blob rejection %s\n",
                sh.name, sh.N, sh.K, 8.0 * double(z.size) / nw, double(z.size) / (nw * 1.03125),
                100.0 * double(st.esc) / nw, st.max_half_words, st.max_slice_words, ok ? "OK" : "FAIL", nplans,
                ok ? "OK" : "-");
    bool all_ok = ok;
    if (ok && sh.timed && heavy < 2 && bench_shape(sh.name, d, z, quick ? 10 : 40)) {
        winners += std::string(winners.empty() ? "" : ", ") + sh.name;
    }
    if (ok && !quick && std::strcmp(sh.name, "kda qkvg") == 0) all_ok &= multiseg_parity(w, s, sh.N, sh.K, 4u);
    if (ok && !quick && std::strcmp(sh.name, "down_proj") == 0) all_ok &= multiseg_parity(w, s, sh.N, sh.K, 2u);
    kimi::z2b_free_device_tensor(z);
    free_dev(d);
    return all_ok;
}

int run_synth(bool quick) {
    const SynthShape shapes[] = {
        {"kda qkvg",        8192, 7168, true},
        {"o_proj",          7168, 2048, true},
        {"down_proj",        608, 7168, true},
        {"up_proj",         1216, 3584, true},
        {"lm_head shard",  27312, 7168, true},
        {"mla q_b",         3072, 1536, false},
        {"K=512 (reg)",      128,  512, false},
        {"small-K w_fb",     256,  128, false},
    };
    bool ok = true;
    const char* kinds[] = {"Gaussian", "heavy-tailed (3% x4 outliers)", "adversarial uniform-random (parity only)"};
    for (int heavy = 0; heavy < 3; heavy++) {
        std::printf("=== %s synthetic MXFP8 weights ===\n", kinds[heavy]);
        std::string winners;
        for (const SynthShape& sh : shapes) {
            if (quick && !sh.timed && sh.K > 512u) continue;
            ok &= run_synth_case(sh, heavy, quick, winners);
        }
        if (heavy < 2) {
            std::printf("  Z2B faster than raw at M=1,6,16 (>2%%): %s\n", winners.empty() ? "none" : winners.c_str());
        }
    }
    std::printf("%s\n", ok ? "[PASS] Z2B-MXFP8 v2 parity: decode byte-exact, GEMV 0-ULP at M=1/6/16 and wide 24/48/64 under every plan, "
                             "corrupt blobs rejected"
                           : "[FAIL] Z2B-MXFP8 v2 parity");
    return ok ? 0 : 1;
}

// ---------------------------------------------------------------------------
// Real KIMIV807 rank pack: every L1 MXFP8 weight tensor.
// ---------------------------------------------------------------------------
bool pread_full(int fd, void* dst, size_t len, uint64_t off) {
    uint8_t* p = static_cast<uint8_t*>(dst);
    while (len > 0u) {
        const ssize_t r = ::pread(fd, p, len, off_t(off));
        if (r <= 0) return false;
        p += r; len -= size_t(r); off += uint64_t(r);
    }
    return true;
}

const char* pack_class(const std::string& n) {
    auto has = [&](const char* s) { return n.find(s) != std::string::npos; };
    if (n.rfind("dspark.", 0) == 0) return "dspark";
    if (has("lm_head")) return "lm";
    if (has(".o_proj.")) return "o";
    if (has(".qkvg.") || has(".f_a.") || has(".f_b.") || has(".b.")) return "kda_d";
    if (has(".down_proj.")) return "down";
    if (has(".up_proj.")) return "up";
    if (has(".mlp_")) return "dffn";
    return "mla_d";
}

// Fixed-width manifest name: never trust null termination.
std::string desc_name(const kimi_v6::PackV6TensorDesc& t) {
    return std::string(t.name, strnlen(t.name, sizeof(t.name)));
}

struct ClassAcc {
    double raw = 0.0, z = 0.0;
    uint32_t tensors = 0, eligible = 0, scale4 = 0, reg = 0;
    uint64_t weights = 0, esc = 0;
};

// Benchmark classes timed on the first real tensor whose name contains `tag`.
struct BenchSlot {
    const char* name;
    const char* tag;
    uint32_t N = 0, K = 0;
    std::vector<uint8_t> w, s;
    std::string src;
};

bool pack_tensor(int fd, const kimi_v6::PackV6SectionDesc& sec, const kimi_v6::PackV6TensorDesc& tw,
                 const kimi_v6::PackV6TensorDesc& ts, const kimi_v6::PackV6SectionDesc& sec_s, ClassAcc& acc,
                 std::vector<BenchSlot>& slots) {
    const uint32_t N = tw.dims[0], K = tw.dims[1];
    const std::string name = desc_name(tw);
    const double raw = double(tw.byte_len) + double(ts.byte_len);
    acc.raw += raw;
    acc.tensors++;
    if (!kimi_z2b::z2b_shape_ok(N, K) || tw.byte_len != uint64_t(N) * K) {
        acc.z += raw;
        return true;
    }
    // UE8M0 scales [N][K/32]: a short scale tensor is a malformed pack, not an ineligible tensor.
    const size_t s_need = size_t(N) * (K / 32u);
    if (ts.byte_len < s_need) {
        std::printf("  [FAIL] %s: scale tensor %llu B < %zu B\n", name.c_str(),
                    static_cast<unsigned long long>(ts.byte_len), s_need);
        return false;
    }
    std::vector<uint8_t> w(tw.byte_len), s(s_need);
    if (!pread_full(fd, w.data(), w.size(), sec.file_off + tw.offset_in_section) ||
        !pread_full(fd, s.data(), s.size(), sec_s.file_off + ts.offset_in_section)) {
        std::printf("  [FAIL] %s: read error\n", name.c_str());
        return false;
    }
#ifdef POSIX_FADV_DONTNEED
    ::posix_fadvise(fd, off_t(sec.file_off + tw.offset_in_section), off_t(tw.byte_len), POSIX_FADV_DONTNEED);
#endif
    DevTensor d = upload(w, s, N, K);
    Z2bDeviceTensor z;
    kimi_z2b::Z2bStats st;
    const bool ok = verify_tensor(name.c_str(), d, w, s, z, &st, {6u}, nullptr);
    acc.z += z.size ? double(z.size) : raw;  // encode failure counts as stored raw
    acc.eligible++;
    acc.scale4 += st.scale4 ? 1u : 0u;
    acc.reg += (st.max_half_words <= kimi_z2b::Z2B_REG_WORDS) ? 1u : 0u;
    acc.weights += st.weights;
    acc.esc += st.esc;
    for (BenchSlot& b : slots) {
        if (ok && b.src.empty() && name.find(b.tag) != std::string::npos) {
            b.N = N;
            b.K = K;
            b.w = std::move(w);
            b.s = std::move(s);
            b.src = name;
            break;
        }
    }
    kimi::z2b_free_device_tensor(z);
    free_dev(d);
    return ok;
}

// Manifest = sections | layer metas | tensor descs; checked (overflow-safe) against manifest_bytes.
bool manifest_fits(const kimi_v6::PackV6Header& h, size_t& off_tensors) {
    size_t a = 0, b = 0, c = 0, ab = 0, end = 0;
    if (__builtin_mul_overflow(size_t(h.num_sections), sizeof(kimi_v6::PackV6SectionDesc), &a) ||
        __builtin_mul_overflow(size_t(h.num_layers), sizeof(kimi_v6::PackV6LayerMeta), &b) ||
        __builtin_mul_overflow(size_t(h.num_tensors), sizeof(kimi_v6::PackV6TensorDesc), &c) ||
        __builtin_add_overflow(a, b, &ab) || __builtin_add_overflow(ab, c, &end) || end > h.manifest_bytes) {
        return false;
    }
    off_tensors = ab;
    return true;
}

bool read_manifest(int fd, const char* path, kimi_v6::PackV6Header& hdr, std::vector<kimi_v6::PackV6SectionDesc>& secs,
                   std::vector<kimi_v6::PackV6TensorDesc>& tds) {
    if (!pread_full(fd, &hdr, sizeof(hdr), 0) || hdr.magic != kimi_v6::PACK_V6_MAGIC ||
        hdr.version != kimi_v6::PACK_V6_VERSION) {
        std::printf("[FAIL] %s is not a pack_v6 file\n", path);
        return false;
    }
    struct stat st{};
    size_t off_tds = 0;
    if (::fstat(fd, &st) != 0 || hdr.manifest_off > uint64_t(st.st_size) ||
        hdr.manifest_bytes > uint64_t(st.st_size) - hdr.manifest_off || !manifest_fits(hdr, off_tds)) {
        std::printf("[FAIL] %s: manifest out of bounds\n", path);
        return false;
    }
    std::vector<uint8_t> man(hdr.manifest_bytes);
    if (!pread_full(fd, man.data(), man.size(), hdr.manifest_off)) return false;
    secs.resize(hdr.num_sections);
    tds.resize(hdr.num_tensors);
    std::memcpy(secs.data(), man.data(), secs.size() * sizeof(secs[0]));
    std::memcpy(tds.data(), man.data() + off_tds, tds.size() * sizeof(tds[0]));
    return true;
}

void print_pack_summary(const char* path, uint32_t rank, const std::map<std::string, ClassAcc>& cls, double secs_used) {
    ClassAcc tot;
    std::printf("=== %s (rank %u): L1 MXFP8 weight tensors (w + UE8M0 scales) ===\n", path, rank);
    for (const auto& kv : cls) {
        const ClassAcc& a = kv.second;
        std::printf("  %-7s %4u tensors (%4u Z2B, %4u 4-bit scales, %4u reg-eligible)  %10.1f MB -> %10.1f MB  "
                    "ratio %.4f  (-%.1f MB)\n", kv.first.c_str(), a.tensors, a.eligible, a.scale4, a.reg,
                    a.raw * 1e-6, a.z * 1e-6, a.z / a.raw, (a.raw - a.z) * 1e-6);
        tot.raw += a.raw; tot.z += a.z; tot.tensors += a.tensors; tot.eligible += a.eligible; tot.scale4 += a.scale4;
        tot.reg += a.reg; tot.weights += a.weights; tot.esc += a.esc;
    }
    const double nw = double(tot.weights);
    std::printf("  TOTAL   %4u tensors (%u Z2B, %u 4-bit scales)  %.1f MB -> %.1f MB  ratio %.4f  "
                "(%.3f bpw eff, -%.3f GiB/rank)  in %.1f s\n",
                tot.tensors, tot.eligible, tot.scale4, tot.raw * 1e-6, tot.z * 1e-6, tot.z / tot.raw,
                8.25 * tot.z / tot.raw, (tot.raw - tot.z) / double(1ull << 30), secs_used);
    if (nw > 0.0) std::printf("  E0..E2 %.2f%%  ESC %.2f%%\n", 100.0 * (nw - double(tot.esc)) / nw, 100.0 * double(tot.esc) / nw);
}

int run_pack(const char* path, bool quick) {
    const int fd = ::open(path, O_RDONLY);
    if (fd < 0) { std::printf("[FAIL] cannot open %s\n", path); return 1; }
    kimi_v6::PackV6Header hdr{};
    std::vector<kimi_v6::PackV6SectionDesc> secs;
    std::vector<kimi_v6::PackV6TensorDesc> tds;
    if (!read_manifest(fd, path, hdr, secs, tds)) { ::close(fd); return 1; }
    std::map<std::string, size_t> by_name;
    for (size_t i = 0; i < tds.size(); i++) by_name[desc_name(tds[i])] = i;

    std::vector<BenchSlot> slots(5);
    const char* names[5][2] = {{"kda qkvg", ".qkvg."}, {"o_proj", ".o_proj."}, {"down_proj", ".down_proj."},
                               {"up_proj", ".up_proj."}, {"lm_head shard", "lm_head"}};
    for (size_t i = 0; i < slots.size(); i++) { slots[i].name = names[i][0]; slots[i].tag = names[i][1]; }
    std::map<std::string, ClassAcc> cls;
    bool ok = true;
    const auto t0 = std::chrono::steady_clock::now();
    for (const auto& tw : tds) {
        const std::string n = desc_name(tw);
        if (tw.dtype != kimi_v6::DTYPE_MXFP8_L1_W || n.size() < 2u || n.compare(n.size() - 2u, 2u, ".w") != 0) continue;
        auto it = by_name.find(n.substr(0, n.size() - 2u) + ".s");
        if (it == by_name.end() || tw.section_idx >= secs.size() || tds[it->second].section_idx >= secs.size()) continue;
        const auto& ts = tds[it->second];
        ok &= pack_tensor(fd, secs[tw.section_idx], tw, ts, secs[ts.section_idx], cls[pack_class(n)], slots);
    }
    ::close(fd);
    print_pack_summary(path, hdr.rank, cls, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    std::printf("%s\n", ok ? "[PASS] real-pack Z2B-MXFP8 v2: every tensor decodes byte-exact, GEMV M=1/6/16 0-ULP "
                             "(other valid plans at M=6)"
                           : "[FAIL] real-pack Z2B-MXFP8 v2 parity");

    std::printf("=== cold-L2 GEMV timing on real %s tensors ===\n", path);
    std::string winners;
    for (BenchSlot& b : slots) {
        if (b.src.empty()) {
            std::printf("    %-16s (no tensor matching '%s' in the pack)\n", b.name, b.tag);
            continue;
        }
        DevTensor d = upload(b.w, b.s, b.N, b.K);
        std::vector<uint8_t> blob;
        Z2bDeviceTensor z;
        if (kimi_z2b::z2b_encode(b.w.data(), b.s.data(), b.N, b.K, host_threads(), blob, nullptr) &&
            kimi::z2b_upload(blob, z)) {
            std::printf("    (%s)\n", b.src.c_str());
            if (bench_shape(b.name, d, z, quick ? 10 : 40)) winners += std::string(winners.empty() ? "" : ", ") + b.name;
        }
        kimi::z2b_free_device_tensor(z);
        free_dev(d);
    }
    std::printf("  Z2B faster than raw at M=1,6,16 (>2%%): %s\n", winners.empty() ? "none" : winners.c_str());
    return ok ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    bool quick = false;
    const char* pack = nullptr;
    for (int i = 1; i < argc; i++) {
        if (std::strcmp(argv[i], "--quick") == 0) quick = true;
        else if (std::strcmp(argv[i], "--plans") == 0) g_time_plans = true;
        else if (std::strcmp(argv[i], "--pack") == 0 && i + 1 < argc) pack = argv[++i];
        else {
            std::fprintf(stderr, "usage: %s [--quick] [--plans] [--pack rankR.kimi]\n", argv[0]);
            return 2;
        }
    }
    CK(cudaFree(nullptr));
    return pack ? run_pack(pack, quick) : run_synth(quick);
}
