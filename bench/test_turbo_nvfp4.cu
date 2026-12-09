// bench/test_turbo_nvfp4.cu — Opt-in `--turbo` W4A8 dense decode weights: correctness, accuracy and cold-L2 speed.
//
// Hardware path under test (Blackwell sm_121a, CUDA 13):
//   mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0
//   = the existing MXFP8 activations (E4M3 + UE8M0/32) x MXFP4 weights (E2M1 + UE8M0/32), 4.25 bits/weight.
// The NVFP4 W4A4 alternative (kind::mxf4nvf4 m16n8k64, E2M1 x E2M1, UE4M3/16) is evaluated in exact host
// emulation for quality only; it needs FP4 activations and 4.5 bits/weight, see the summary printed at the end.
//
// Matrices (rank-0 TP6 slices of decoder layer --layer, default 1 = KDA + MoE):
//   kda_qkvg [8192 x 7168], o_proj [7168 x 2048], moe down_proj [608 x 7168], moe up_proj [1216 x 3584]
// Weights come from <model-dir>/dense/exlr8-dense-NNN.safetensors (BF16 -> the engine's MXFP8 L1 quantizer);
// without them a synthetic heavy-tailed matrix is used and reported as such.
//
// Checks (exit code 1 on any FAIL):
//   1. GPU boot quantizer == host reference (turbo_quant_block32), byte-exact.
//   2. W4 -> MXFP8 L1 expansion == host reference, byte-exact.
//   3. W4A8 GEMV (every config, M = 1/6/16) == fp64 reference of the same quantized operands (rel_L2 < 4e-3),
//      and the WK=4 configs are 0-ULP identical to the MXFP8 GEMV run on the expanded weights.
//   4. W4A8 prefill GEMM (M = 64) 0-ULP identical to the MXFP8 prefill GEMM on the expanded weights.
//   5. Registry dispatch: launch_mxfp8_gemv_multi / launch_mxfp8_prefill_gemm / the prefill_v7 materialize hook
//      route a registered MXFP8 key to the W4 data with identical results.
//   6. Wide rows: one W4A8 launch for 17..64 rows (weights streamed once) == its 16-row launches, every config;
//      the automatic wide config keeps the 16-row results at 17..32 / 49..64 rows and equals the MXFP8 GEMV on the
//      expanded weights at 33..48 rows (WK4 split-K order).
//      Registry contract: wide (17..64-row) GEMV on keys == 16-row W4 tiles, failed W4 dispatches return false and
//      latch an error, a second owner is rejected and cannot tear down the live registry, L2 prefetch targets the
//      W4 tiles, expansion refuses graph capture, and NaN weights / reserved scales are flagged by the quantizer.
// Reports: cold-L2 time / GB/s / speedup vs MXFP8 for M = 1, 6, 16 and (wide, interleaved) M = 48 vs the v1.3.0
// 3 x 16-row W4 launches, and rel_L2 / cosine vs the BF16 product.
//
// --pack-rank R (needs <model-dir>/../kimi-pack-v6/rankR.kimi, ~100 GB RAM, one idle GPU): runs the engine boot
// path turbo_convert_layers() on the real pack and checks per sampled layer that every converted key now routes
// to W4 (outputs close to the MXFP8 snapshot, bit-identical to a direct W4 launch), that relocated tensors kept
// their bytes, that released old addresses read as the zero page, the MemAvailable gain, and a clean teardown.
// It also checks that the converted tiles live in cudaMalloc arenas and times them against a HOST_NUMA VMM copy
// of the same bytes (0-bit identical outputs; interleaved cold-L2 GEMV at M = 1 / 6 / 16 / 48).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>
#include <cuda.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include "kimi_kernels.cuh"
#include "kimi_loader.h"
#include "kimi_pack_bridge.h"
#include "kimi_turbo.cuh"
#include "kimi_turbo_w6a8.cuh"
#include "../src/turbo_boot.h"

using namespace kimi;

#define CK(x)                                                                                    \
    do {                                                                                         \
        cudaError_t e_ = (x);                                                                    \
        if (e_ != cudaSuccess) {                                                                 \
            std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_));      \
            std::exit(2);                                                                        \
        }                                                                                        \
    } while (0)

namespace {

int g_fail = 0;

void check(bool ok, const char* what, const std::string& detail) {
    std::printf("  [%s] %s%s%s\n", ok ? "PASS" : "FAIL", what, detail.empty() ? "" : " ", detail.c_str());
    if (!ok) g_fail++;
}

struct Rng {
    uint64_t s;
    uint64_t next() {
        s += 0x9E3779B97F4A7C15ull;
        uint64_t z = s;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    double uni() { return double(next() >> 11) * (1.0 / 9007199254740992.0); }
    double gauss() {
        const double u1 = std::max(uni(), 1e-300), u2 = uni();
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
    }
};

uint16_t f2bf(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16u) & 1u);
    return uint16_t(u >> 16u);
}

float bf2f(uint16_t b) {
    const uint32_t u = uint32_t(b) << 16u;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

float e4m3_to_f(uint8_t b) { return float(turbo_e4m3_to_q9(b)) * (1.0f / 512.0f); }
float ue8m0_to_f(uint8_t s) { return std::ldexp(1.0f, int(s) - 127); }

struct Mat {
    std::string name;
    uint32_t N = 0, K = 0;
    bool real = false;
    std::vector<uint16_t> bf16;  // [N][K]
};

// ---------------------------------------------------------------------------------------------
// Weight sources
// ---------------------------------------------------------------------------------------------
bool read_rows(const StFile& f, const char* t, uint32_t row0, uint32_t rows, uint32_t K, uint16_t* dst) {
    auto it = f.tensors.find(t);
    if (it == f.tensors.end() || it->second.dtype != "BF16") return false;
    return f.read_range(it->second, uint64_t(row0) * K * 2ull, dst, size_t(rows) * K * 2ull);
}

bool read_cols(const StFile& f, const char* t, uint32_t rows, uint32_t full_k, uint32_t col0, uint32_t K,
               uint16_t* dst) {
    auto it = f.tensors.find(t);
    if (it == f.tensors.end() || it->second.dtype != "BF16") return false;
    for (uint32_t r = 0; r < rows; r++) {
        if (!f.read_range(it->second, (uint64_t(r) * full_k + col0) * 2ull, dst + size_t(r) * K, size_t(K) * 2ull))
            return false;
    }
    return true;
}

void synth(Mat& m, uint64_t seed) {
    Rng rng{seed};
    m.bf16.resize(size_t(m.N) * m.K);
    for (uint32_t n = 0; n < m.N; n++) {
        const double row_scale = 0.02 * std::exp(0.5 * rng.gauss());
        for (uint32_t k = 0; k < m.K; k++) {
            double v = rng.gauss() * row_scale;
            if (rng.uni() < 0.002) v *= 8.0;  // sparse outliers
            m.bf16[size_t(n) * m.K + k] = f2bf(float(v));
        }
    }
}

std::vector<Mat> load_mats(const std::string& model_dir, uint32_t layer) {
    std::vector<Mat> mats(4);
    mats[0] = {"kda_qkvg", 8192u, 7168u, false, {}};
    mats[1] = {"o_proj", 7168u, 2048u, false, {}};
    mats[2] = {"moe_down_proj", 608u, 7168u, false, {}};
    mats[3] = {"moe_up_proj", 1216u, 3584u, false, {}};
    char path[1024];
    std::snprintf(path, sizeof(path), "%s/dense/exlr8-dense-%03u.safetensors", model_dir.c_str(), layer);
    StFile f;
    const bool have = !model_dir.empty() && f.open(path);
    if (!have) std::printf("[weights] %s not readable -> synthetic heavy-tailed weights\n", path);
    for (size_t i = 0; i < mats.size(); i++) {
        Mat& m = mats[i];
        m.bf16.resize(size_t(m.N) * m.K);
        bool ok = have;
        if (ok && i == 0) {
            const char* names[4] = {"self_attn.q_proj.bf16", "self_attn.k_proj.bf16",
                                    "self_attn.v_proj.bf16", "self_attn.g_proj.bf16"};
            for (int s = 0; s < 4 && ok; s++) ok = read_rows(f, names[s], 0u, 2048u, 7168u, &m.bf16[size_t(s) * 2048u * 7168u]);
        } else if (ok && i == 1) {
            ok = read_cols(f, "self_attn.o_proj.bf16", 7168u, 12288u, 0u, 2048u, m.bf16.data());
        } else if (ok && i == 2) {
            ok = read_rows(f, "block_sparse_moe.routed_expert_down_proj.bf16", 0u, 608u, 7168u, m.bf16.data());
        } else if (ok && i == 3) {
            ok = read_rows(f, "block_sparse_moe.routed_expert_up_proj.bf16", 0u, 1216u, 3584u, m.bf16.data());
        }
        m.real = ok;
        if (!ok) synth(m, 0x1234u + i);
        std::printf("[weights] %-14s [%5u x %5u] %s\n", m.name.c_str(), m.N, m.K,
                    ok ? "real BF16 (layer slice, rank 0)" : "synthetic");
    }
    return mats;
}

// ---------------------------------------------------------------------------------------------
// Host references
// ---------------------------------------------------------------------------------------------
void host_quant_w4(const std::vector<uint8_t>& w8, const std::vector<uint8_t>& s8, uint32_t N, uint32_t K,
                   std::vector<uint8_t>& w4, std::vector<uint8_t>& s4) {
    const uint32_t KB = K / 32u, P = K / 64u;
    w4.assign(size_t(N) * K / 2u, 0u);
    s4.assign(size_t(N) * KB, 0u);
#pragma omp parallel for schedule(static)
    for (long n = 0; n < long(N); n++) {
        for (uint32_t kb = 0; kb < KB; kb++) {
            const size_t tile = size_t(n >> 3) * P + kb / 2u;
            uint32_t q8[8], words[4];
            std::memcpy(q8, &w8[tile * 512u + (n & 7) * 64u + (kb & 1u) * 32u], 32);
            s4[size_t(n) * KB + kb] = turbo_quant_block32(q8, s8[size_t(n) * KB + kb], words);
            for (uint32_t t = 0; t < 4u; t++) {
                std::memcpy(&w4[tile * 256u + (n & 7) * 32u + t * 8u + (kb & 1u) * 4u], &words[t], 4);
            }
        }
    }
}

void host_expand(const std::vector<uint8_t>& w4, uint32_t N, uint32_t K, std::vector<uint8_t>& w8) {
    const uint32_t P = K / 64u;
    w8.assign(size_t(N) * K, 0u);
    for (uint32_t n = 0; n < N; n++) {
        for (uint32_t k = 0; k < K; k++) {
            const size_t tile = size_t(n >> 3) * P + k / 64u;
            uint32_t hi = 0;
            const uint8_t b = w4[tile * 256u + turbo_w4_tile_byte(n & 7u, k % 64u, &hi)];
            w8[tile * 512u + (n & 7u) * 64u + k % 64u] = turbo_e2m1_to_e4m3(hi ? (b >> 4) : (b & 15u));
        }
    }
}

std::vector<float> deq_l1(const std::vector<uint8_t>& w8, const std::vector<uint8_t>& s, uint32_t N, uint32_t K) {
    const uint32_t KB = K / 32u, P = K / 64u;
    std::vector<float> out(size_t(N) * K);
#pragma omp parallel for schedule(static)
    for (long n = 0; n < long(N); n++) {
        for (uint32_t k = 0; k < K; k++) {
            const size_t tile = size_t(n >> 3) * P + k / 64u;
            out[size_t(n) * K + k] = e4m3_to_f(w8[tile * 512u + (n & 7) * 64u + k % 64u]) *
                                     ue8m0_to_f(s[size_t(n) * KB + k / 32u]);
        }
    }
    return out;
}

std::vector<float> deq_w4(const std::vector<uint8_t>& w4, const std::vector<uint8_t>& s4, uint32_t N, uint32_t K) {
    std::vector<uint8_t> w8;
    host_expand(w4, N, K, w8);
    return deq_l1(w8, s4, N, K);
}

float e2m1_rne(float a) {  // magnitude, saturating at 6
    const float th[7] = {0.25f, 0.75f, 1.25f, 1.75f, 2.5f, 3.5f, 5.0f};
    const float val[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    uint32_t c = 0;
    for (int i = 0; i < 7; i++) c += (i & 1) ? uint32_t(a >= th[i]) : uint32_t(a > th[i]);
    return val[c];
}

float e4m3_rne(float v) {
    const __nv_fp8_storage_t q = __nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3);
    return e4m3_to_f(uint8_t(q));
}

// NVFP4 (OCP-style two-level): FP32 per-tensor (or per-row) scale, UE4M3 per 16 elements, E2M1 values.
std::vector<float> nvfp4_rows(const float* x, uint32_t rows, uint32_t K, bool per_row_global) {
    std::vector<float> out(size_t(rows) * K);
    float tensor_amax = 0.f;
    for (size_t i = 0; i < size_t(rows) * K; i++) tensor_amax = std::max(tensor_amax, std::fabs(x[i]));
    for (uint32_t r = 0; r < rows; r++) {
        const float* xr = x + size_t(r) * K;
        float amax = tensor_amax;
        if (per_row_global) {
            amax = 0.f;
            for (uint32_t k = 0; k < K; k++) amax = std::max(amax, std::fabs(xr[k]));
        }
        const float gs = (amax > 0.f) ? amax / (448.f * 6.f) : 1.f;
        for (uint32_t b = 0; b < K; b += 16u) {
            float bmax = 0.f;
            for (uint32_t j = 0; j < 16u; j++) bmax = std::max(bmax, std::fabs(xr[b + j]));
            const float sc = e4m3_rne(bmax / 6.f / gs) * gs;
            for (uint32_t j = 0; j < 16u; j++) {
                const float v = xr[b + j];
                out[size_t(r) * K + b + j] = (sc > 0.f) ? std::copysign(e2m1_rne(std::fabs(v) / sc), v) * sc : 0.f;
            }
        }
    }
    return out;
}

// y[m][n] = sum_k W[n][k] * X[m][k] in fp64
std::vector<double> gemv_ref(const std::vector<float>& W, const std::vector<float>& X, uint32_t M, uint32_t N,
                             uint32_t K) {
    std::vector<double> y(size_t(M) * N);
#pragma omp parallel for schedule(static)
    for (long n = 0; n < long(N); n++) {
        const float* wr = &W[size_t(n) * K];
        for (uint32_t m = 0; m < M; m++) {
            const float* xr = &X[size_t(m) * K];
            double acc = 0.0;
            for (uint32_t k = 0; k < K; k++) acc += double(wr[k]) * double(xr[k]);
            y[size_t(m) * N + n] = acc;
        }
    }
    return y;
}

struct Err {
    double rel_l2, cosine;
};

template <typename A, typename B>
Err compare(const A& a, const B& b, size_t n) {
    double num = 0, den = 0, ab = 0, aa = 0, bb = 0;
    for (size_t i = 0; i < n; i++) {
        const double x = double(a[i]), y = double(b[i]);
        num += (x - y) * (x - y);
        den += y * y;
        ab += x * y;
        aa += x * x;
        bb += y * y;
    }
    return {std::sqrt(num / std::max(den, 1e-300)), ab / std::sqrt(std::max(aa * bb, 1e-300))};
}

std::vector<float> bf16_out_to_f(const std::vector<uint16_t>& h) {
    std::vector<float> o(h.size());
    for (size_t i = 0; i < h.size(); i++) o[i] = bf2f(h[i]);
    return o;
}

// ---------------------------------------------------------------------------------------------
// Device state per matrix
// ---------------------------------------------------------------------------------------------
struct DevMat {
    uint32_t N = 0, K = 0;
    uint8_t *w8 = nullptr, *s8 = nullptr, *w4 = nullptr, *s4 = nullptr, *w8e = nullptr;
    std::vector<uint8_t> h_w8, h_s8, h_w4, h_s4;
};

struct Acts {
    uint32_t M = 0, K = 0;
    uint8_t *xq = nullptr, *xs = nullptr;
    std::vector<float> x_bf16;   // BF16 values as float [M][K]
    std::vector<float> x_mxfp8;  // dequantized MXFP8 activations [M][K]
};

Acts make_acts(uint32_t M, uint32_t K, uint64_t seed, cudaStream_t st) {
    Acts a;
    a.M = M;
    a.K = K;
    Rng rng{seed};
    std::vector<uint16_t> hb(size_t(M) * K);
    std::vector<float> chan(K);
    for (uint32_t k = 0; k < K; k++) chan[k] = (rng.uni() < 0.01) ? 12.f : 1.f;  // outlier channels
    for (size_t i = 0; i < hb.size(); i++) hb[i] = f2bf(float(rng.gauss()) * chan[i % K]);
    a.x_bf16.resize(hb.size());
    for (size_t i = 0; i < hb.size(); i++) a.x_bf16[i] = bf2f(hb[i]);
    __nv_bfloat16* d_x = nullptr;
    CK(cudaMalloc(&d_x, hb.size() * 2));
    CK(cudaMalloc(&a.xq, size_t(M) * K));
    CK(cudaMalloc(&a.xs, size_t(M) * K / 32u));
    CK(cudaMemcpy(d_x, hb.data(), hb.size() * 2, cudaMemcpyHostToDevice));
    launch_act_quant_bf16_to_mxfp8(d_x, a.xq, a.xs, M, K, nullptr, st);
    CK(cudaStreamSynchronize(st));
    std::vector<uint8_t> hq(size_t(M) * K), hs(size_t(M) * K / 32u);
    CK(cudaMemcpy(hq.data(), a.xq, hq.size(), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hs.data(), a.xs, hs.size(), cudaMemcpyDeviceToHost));
    a.x_mxfp8.resize(hq.size());
    for (size_t i = 0; i < hq.size(); i++) a.x_mxfp8[i] = e4m3_to_f(hq[i]) * ue8m0_to_f(hs[i / 32u]);
    CK(cudaFree(d_x));
    return a;
}

void free_acts(Acts& a) {
    cudaFree(a.xq);
    cudaFree(a.xs);
}

template <typename T>
T* dev_upload(const std::vector<T>& h) {
    T* p = nullptr;
    CK(cudaMalloc(&p, h.size() * sizeof(T)));
    CK(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}

template <typename T>
std::vector<T> dev_download(const T* p, size_t n) {
    std::vector<T> h(n);
    CK(cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
}

void setup_matrix(const Mat& m, DevMat& d, cudaStream_t st) {
    d.N = m.N;
    d.K = m.K;
    d.h_w8.resize(size_t(m.N) * m.K);
    d.h_s8.resize(size_t(m.N) * m.K / 32u);
    Exlr8Loader::quantize_bf16_to_l1_mxfp8(m.bf16.data(), m.N, m.K, d.h_w8.data(), d.h_s8.data());
    d.w8 = dev_upload(d.h_w8);
    d.s8 = dev_upload(d.h_s8);
    CK(cudaMalloc(&d.w4, size_t(m.N) * m.K / 2u));
    CK(cudaMalloc(&d.s4, size_t(m.N) * m.K / 32u));
    CK(cudaMalloc(&d.w8e, size_t(m.N) * m.K));
    check(launch_turbo_quant_l1_to_w4(d.w8, d.s8, d.w4, d.s4, m.N, m.K, st), "launch_turbo_quant_l1_to_w4", "");
    check(launch_turbo_expand_w4_to_l1(d.w4, d.w8e, m.N, m.K, st), "launch_turbo_expand_w4_to_l1", "");
    CK(cudaStreamSynchronize(st));
    d.h_w4 = dev_download(d.w4, size_t(m.N) * m.K / 2u);
    d.h_s4 = dev_download(d.s4, size_t(m.N) * m.K / 32u);

    std::vector<uint8_t> rw4, rs4, rw8e;
    host_quant_w4(d.h_w8, d.h_s8, m.N, m.K, rw4, rs4);
    check(rw4 == d.h_w4 && rs4 == d.h_s4, "boot quantizer GPU == host reference", "(byte-exact)");
    host_expand(d.h_w4, m.N, m.K, rw8e);
    check(rw8e == dev_download(d.w8e, size_t(m.N) * m.K), "W4 -> MXFP8 L1 expansion GPU == host", "(byte-exact)");
}

void free_matrix(DevMat& d) {
    cudaFree(d.w8);
    cudaFree(d.s8);
    cudaFree(d.w4);
    cudaFree(d.s4);
    cudaFree(d.w8e);
}

// ---------------------------------------------------------------------------------------------
// Accuracy: rel_L2 / cosine vs the BF16 product
// ---------------------------------------------------------------------------------------------
void accuracy_report(const Mat& m, const DevMat& d, const Acts& a, const std::vector<float>& y8_gpu,
                     const std::vector<float>& y4_gpu) {
    const uint32_t M = a.M, N = m.N, K = m.K;
    std::vector<float> wb(size_t(N) * K);
    for (size_t i = 0; i < wb.size(); i++) wb[i] = bf2f(m.bf16[i]);
    const std::vector<double> truth = gemv_ref(wb, a.x_bf16, M, N, K);

    std::vector<float> w4n = nvfp4_rows(wb.data(), N, K, false);
    const std::vector<float> x4n = nvfp4_rows(a.x_bf16.data(), M, K, true);
    const std::vector<double> y_w4a4 = gemv_ref(w4n, x4n, M, N, K);
    const std::vector<double> y_nvw_a8 = gemv_ref(w4n, a.x_mxfp8, M, N, K);
    w4n.clear();
    w4n.shrink_to_fit();
    wb.clear();
    wb.shrink_to_fit();

    const Err e8 = compare(y8_gpu, truth, truth.size());
    const Err e4 = compare(y4_gpu, truth, truth.size());
    const Err e44 = compare(y_w4a4, truth, truth.size());
    const Err enw = compare(y_nvw_a8, truth, truth.size());
    const Err e48 = compare(y4_gpu, y8_gpu, truth.size());
    std::printf("  accuracy vs BF16 x BF16 product (M=%u rows, %s weights):\n", M, m.real ? "real" : "synthetic");
    std::printf("    %-44s rel_L2 %.5f  cos %.6f\n", "MXFP8 W8A8 (lossless default, GPU)", e8.rel_l2, e8.cosine);
    std::printf("    %-44s rel_L2 %.5f  cos %.6f\n", "W4A8 MXFP4 x E4M3 (--turbo, GPU)", e4.rel_l2, e4.cosine);
    std::printf("    %-44s rel_L2 %.5f  cos %.6f\n", "W4A4 NVFP4 x NVFP4 (mxf4nvf4, host emul)", e44.rel_l2, e44.cosine);
    std::printf("    %-44s rel_L2 %.5f  cos %.6f\n", "NVFP4 W x E4M3 A (no mma.sync path, emul)", enw.rel_l2, enw.cosine);
    std::printf("    %-44s rel_L2 %.5f  cos %.6f\n", "--turbo output vs MXFP8 output", e48.rel_l2, e48.cosine);
    (void)d;
}

// ---------------------------------------------------------------------------------------------
// Cold-L2 timing
// ---------------------------------------------------------------------------------------------
// Reads (never writes) the flush buffer so L2 holds only clean lines when the timed kernel starts.
__global__ void l2_flush_read_kernel(const uint4* __restrict__ p, size_t n, uint32_t* sink) {
    uint32_t acc = 0u;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) {
        const uint4 v = p[i];
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0x9E3779B9u) *sink = acc;  // practically never true; keeps the loads alive
}

struct Timer {
    cudaEvent_t e0{}, e1{};
    uint32_t* sink = nullptr;
    uint8_t* flush = nullptr;
    size_t flush_bytes = 256ull << 20;
    Timer() {
        CK(cudaEventCreate(&e0));
        CK(cudaEventCreate(&e1));
        CK(cudaMalloc(&flush, flush_bytes));
        CK(cudaMemset(flush, 0x5A, flush_bytes));
        CK(cudaMalloc(&sink, sizeof(uint32_t)));
    }
    ~Timer() {
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
        cudaFree(flush);
        cudaFree(sink);
    }
    template <typename F>
    double median_us(cudaStream_t st, int iters, F&& launch) {
        std::vector<double> t;
        for (int i = 0; i < iters + 2; i++) {
            l2_flush_read_kernel<<<192, 512, 0, st>>>(reinterpret_cast<const uint4*>(flush), flush_bytes / 16u, sink);
            CK(cudaEventRecord(e0, st));
            launch();
            CK(cudaEventRecord(e1, st));
            CK(cudaEventSynchronize(e1));
            float ms = 0.f;
            CK(cudaEventElapsedTime(&ms, e0, e1));
            if (i >= 2) t.push_back(double(ms) * 1000.0);
        }
        std::sort(t.begin(), t.end());
        return t[t.size() / 2];
    }
    // Cold-L2 medians of several launches timed interleaved (order rotated every iteration), so clock and
    // thermal drift hit every variant alike.
    std::vector<double> interleaved_us(cudaStream_t st, int iters, const std::vector<std::function<void()>>& fns) {
        std::vector<std::vector<double>> t(fns.size());
        for (int i = 0; i < iters + 2; i++) {
            for (size_t q = 0; q < fns.size(); q++) {
                const size_t v = (q + size_t(i)) % fns.size();
                l2_flush_read_kernel<<<192, 512, 0, st>>>(reinterpret_cast<const uint4*>(flush), flush_bytes / 16u,
                                                          sink);
                CK(cudaEventRecord(e0, st));
                fns[v]();
                CK(cudaEventRecord(e1, st));
                CK(cudaEventSynchronize(e1));
                float ms = 0.f;
                CK(cudaEventElapsedTime(&ms, e0, e1));
                if (i >= 2) t[v].push_back(double(ms) * 1000.0);
            }
        }
        std::vector<double> med;
        for (auto& v : t) {
            std::sort(v.begin(), v.end());
            med.push_back(v[v.size() / 2]);
        }
        return med;
    }
};

void perf_and_exactness(const Mat& m, const DevMat& d, const Acts& a, int iters, cudaStream_t st, Timer& tm) {
    const uint32_t N = m.N, K = m.K;
    __nv_bfloat16 *y8 = nullptr, *y4 = nullptr, *ye = nullptr;
    CK(cudaMalloc(&y8, size_t(16) * N * 2));
    CK(cudaMalloc(&y4, size_t(16) * N * 2));
    CK(cudaMalloc(&ye, size_t(16) * N * 2));
    const std::vector<float> w4_deq = deq_w4(d.h_w4, d.h_s4, N, K);
    const double bytes8 = double(N) * K * (1.0 + 1.0 / 32.0);
    const double bytes4 = double(N) * K * (0.5 + 1.0 / 32.0);
    const int ncfg = turbo_w4a8_gemv_num_cfgs();
    for (uint32_t M : {1u, 6u, 16u}) {
        const Fp8Seg s8{d.w8, d.s8, y8, N};
        const Fp8Seg se{d.w8e, d.s4, ye, N};
        const double t8 = tm.median_us(st, iters, [&] {
            launch_mxfp8_gemv_multi(a.xq, a.xs, &s8, 1u, K, nullptr, M, nullptr, st);
        });
        launch_mxfp8_gemv_multi(a.xq, a.xs, &se, 1u, K, nullptr, M, nullptr, st);
        CK(cudaStreamSynchronize(st));
        const std::vector<uint16_t> h_ye = dev_download(reinterpret_cast<uint16_t*>(ye), size_t(M) * N);
        std::vector<float> xm(a.x_mxfp8.begin(), a.x_mxfp8.begin() + size_t(M) * K);
        const std::vector<double> ref = gemv_ref(w4_deq, xm, M, N, K);
        double best = 1e30;
        int best_cfg = -1;
        for (int c = -1; c < ncfg; c++) {
            const W4Seg s4{d.w4, d.s4, y4, N};
            const double t4 = tm.median_us(st, iters, [&] {
                launch_w4a8_gemv_multi(a.xq, a.xs, &s4, 1u, K, nullptr, M, st, c);
            });
            const std::vector<uint16_t> h_y4 = dev_download(reinterpret_cast<uint16_t*>(y4), size_t(M) * N);
            const Err e = compare(bf16_out_to_f(h_y4), ref, ref.size());
            const bool same_split = std::string(turbo_w4a8_gemv_cfg_name(c)).find("WK4") != std::string::npos;
            char det[256];
            std::snprintf(det, sizeof(det), "%-22s M=%2u %8.2f us %6.1f GB/s  rel_L2 vs fp64 %.2e%s",
                          turbo_w4a8_gemv_cfg_name(c), M, t4, bytes4 / t4 * 1e-3, e.rel_l2,
                          same_split ? (h_y4 == h_ye ? "  0-ULP == MXFP8(expanded)" : "  != MXFP8(expanded)") : "");
            check(e.rel_l2 < 4e-3 && (!same_split || h_y4 == h_ye), "W4A8 GEMV", det);
            if (c >= 0 && t4 < best) { best = t4; best_cfg = c; }
            if (c < 0) best = std::min(best, t4);
        }
        std::printf("  [perf] %-14s M=%2u  MXFP8 %8.2f us (%6.1f GB/s) | W4A8 auto/best %8.2f us (%6.1f GB/s, %s) "
                    "| speedup %.2fx | bytes %.1f -> %.1f MB\n",
                    m.name.c_str(), M, t8, bytes8 / t8 * 1e-3, best, bytes4 / best * 1e-3,
                    turbo_w4a8_gemv_cfg_name(best_cfg), t8 / best, bytes8 * 1e-6, bytes4 * 1e-6);
    }
    cudaFree(y8);
    cudaFree(y4);
    cudaFree(ye);
}

// Quantizer flag for E4M3 NaN bytes / reserved UE8M0 scales (one 8 x 64 tile, byte `nan_at` patched).
bool quant_flags(int nan_at, uint8_t scale, cudaStream_t st) {
    std::vector<uint8_t> w8(8u * 64u, 0x38u), s8(8u * 2u, scale);  // 1.0 everywhere
    if (nan_at >= 0) w8[size_t(nan_at)] = 0x7Fu;
    uint8_t* dw8 = dev_upload(w8);
    uint8_t* ds8 = dev_upload(s8);
    uint8_t *dw4 = nullptr, *ds4 = nullptr;
    uint32_t* bad = nullptr;
    CK(cudaMalloc(&dw4, 8u * 64u / 2u));
    CK(cudaMalloc(&ds4, 8u * 2u));
    CK(cudaMalloc(&bad, sizeof(uint32_t)));
    CK(cudaMemsetAsync(bad, 0, sizeof(uint32_t), st));
    const bool ok = launch_turbo_quant_l1_to_w4(dw8, ds8, dw4, ds4, 8u, 64u, st, bad);
    CK(cudaStreamSynchronize(st));
    uint32_t h = 0u;
    CK(cudaMemcpy(&h, bad, sizeof(h), cudaMemcpyDeviceToHost));
    cudaFree(dw8); cudaFree(ds8); cudaFree(dw4); cudaFree(ds4); cudaFree(bad);
    return ok && h != 0u;
}

// Registry ownership, wide/failed GEMV dispatch, prefetch retargeting, capture refusal and NaN rejection.
void registry_contract(const DevMat& d, const Acts& a64, __nv_bfloat16* ya, __nv_bfloat16* yb, const void* owner,
                       cudaStream_t st) {
    const uint32_t N = d.N, K = d.K;
    for (uint32_t M : {40u, a64.M}) {
        const Fp8Seg key = {d.w8, d.s8, ya, N};
        const bool wide_ok = launch_mxfp8_gemv_multi(a64.xq, a64.xs, &key, 1u, K, nullptr, M, nullptr, st);
        // 33..48 rows run the WK4 split-K order (== MXFP8 GEMV on the expanded weights); 49..64 rows the 16-row one.
        bool tiles_ok = true;
        const bool wk4 = (M > 32u && M <= 48u);
        if (wk4) {
            const Fp8Seg se = {d.w8e, d.s4, yb, N};
            tiles_ok = launch_mxfp8_gemv_multi(a64.xq, a64.xs, &se, 1u, K, nullptr, M, nullptr, st);
        }
        for (uint32_t r0 = 0u; r0 < M && !wk4; r0 += 16u) {
            const W4Seg t = {d.w4, d.s4, yb + size_t(r0) * N, N};
            tiles_ok = tiles_ok && launch_w4a8_gemv_multi(a64.xq + size_t(r0) * K, a64.xs + size_t(r0) * K / 32u,
                                                          &t, 1u, K, nullptr, std::min(16u, M - r0), st);
        }
        CK(cudaStreamSynchronize(st));
        check(wide_ok && tiles_ok && dev_download(reinterpret_cast<uint16_t*>(ya), size_t(M) * N) ==
                                         dev_download(reinterpret_cast<uint16_t*>(yb), size_t(M) * N),
              wk4 ? "wide decode GEMV on a registered key == MXFP8 GEMV on the expanded weights"
                  : "wide decode GEMV on a registered key == 16-row W4 tiles", "M=" + std::to_string(M) + " (0-ULP)");
    }
    (void)attn_res_take_launch_error();
    const Fp8Seg misaligned = {d.w8 + size_t(4) * K, d.s8 + size_t(4) * K / 32u, ya, 8u};
    const bool mis = launch_mxfp8_gemv_multi(a64.xq, a64.xs, &misaligned, 1u, K, nullptr, 1u, nullptr, st);
    check(!mis && attn_res_take_launch_error() != cudaSuccess, "misaligned turbo key fails and latches", "");
    RdmaQuarterHook rh{};
    rh.stage_buf = yb;
    const Fp8Seg key = {d.w8, d.s8, ya, N};
    const bool staged = launch_mxfp8_gemv_multi(a64.xq, a64.xs, &key, 1u, K, nullptr, 1u, &rh, st);
    check(!staged && attn_res_take_launch_error() != cudaSuccess, "RDMA staging on W4 fails and latches", "");

    static int other = 0;
    check(!turbo_claim(&other), "a second --turbo owner is rejected", "");
    turbo_unregister_all(&other);
    const uint8_t* w4 = nullptr;
    const uint8_t* s4 = nullptr;
    check(turbo_active() && turbo_resolve(d.w8, d.s8, N, K, &w4, &s4) == 1 && turbo_claim(owner),
          "unregister by a non-owner leaves the live registry intact", "");

    const void* pf = d.w8 + size_t(8) * K;
    uint32_t pf_b = 4096u;
    turbo_l2_prefetch_target(pf, pf_b);
    check(pf == d.w4 + size_t(8) * K / 2u && pf_b == 2048u, "L2 prefetch of a key targets its W4 tiles", "");

    const uint8_t* w = d.w8;
    const uint8_t* s = d.s8;
    bool refused = false;
    if (cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed) == cudaSuccess) {
        refused = !turbo_materialize_l1(&w, &s, &N, 1u, K, st) && w == d.w8;
        cudaGraph_t g = nullptr;
        if (cudaStreamEndCapture(st, &g) == cudaSuccess && g) cudaGraphDestroy(g);
    }
    check(refused, "W4 -> MXFP8 expansion refuses graph capture", "");

    check(!quant_flags(-1, 127u, st) && quant_flags(5, 127u, st) && quant_flags(64u * 3u + 40, 127u, st) &&
              quant_flags(-1, 0xFFu, st),
          "quantizer flags E4M3 NaN bytes and UE8M0 0xff scales", "");
    const uint32_t q_ok[8] = {0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u,
                              0x38383838u, 0x38383838u, 0x38383838u, 0xB8B8B8B8u};
    uint32_t q_nan[8];
    std::memcpy(q_nan, q_ok, sizeof(q_ok));
    q_nan[3] = 0x38FF3838u;
    check(turbo_block32_valid(q_ok, 127u) && !turbo_block32_valid(q_nan, 127u) && !turbo_block32_valid(q_ok, 0xFFu),
          "host turbo_block32_valid", "");
}

// Wide verification rows (17..64, explicit M): one W4A8 launch streams the W4 tiles once for every row. Every
// config's wide launch must be 0-ULP identical to its own 16-row launches (v1.3.0 ran those tiles, re-reading the
// weights per tile). Reports cold-L2 time at M = 48 (C = 16 x 3-row trees): MXFP8 wide vs W4 wide vs W4 3 x 16.
void wide_rows(const Mat& m, const DevMat& d, const Acts& a64, int iters, cudaStream_t st, Timer& tm) {
    const uint32_t N = d.N, K = d.K;
    __nv_bfloat16 *ya = nullptr, *yb = nullptr, *y8 = nullptr;
    CK(cudaMalloc(&ya, size_t(64) * N * 2));
    CK(cudaMalloc(&yb, size_t(64) * N * 2));
    CK(cudaMalloc(&y8, size_t(64) * N * 2));
    auto tiles16 = [&](uint32_t M, int c) {
        bool ok = true;
        for (uint32_t r0 = 0u; r0 < M; r0 += 16u) {
            const W4Seg t = {d.w4, d.s4, yb + size_t(r0) * N, N};
            ok = ok && launch_w4a8_gemv_multi(a64.xq + size_t(r0) * K, a64.xs + size_t(r0) * K / 32u, &t, 1u, K,
                                              nullptr, std::min(16u, M - r0), st, c);
        }
        return ok;
    };
    const W4Seg wide = {d.w4, d.s4, ya, N};
    bool all_ok = true;
    for (int c = 0; c < turbo_w4a8_gemv_num_cfgs(); c++) {  // explicit configs; the automatic one is checked below
        for (uint32_t M : {17u, 32u, 33u, 48u, 49u, 64u}) {
            CK(cudaMemsetAsync(ya, 0xFF, size_t(64) * N * 2, st));
            CK(cudaMemsetAsync(yb, 0x7F, size_t(64) * N * 2, st));
            const bool w_ok = launch_w4a8_gemv_multi(a64.xq, a64.xs, &wide, 1u, K, nullptr, M, st, c);
            const bool t_ok = tiles16(M, c);
            CK(cudaStreamSynchronize(st));
            const bool same = w_ok && t_ok && dev_download(reinterpret_cast<uint16_t*>(ya), size_t(M) * N) ==
                                                  dev_download(reinterpret_cast<uint16_t*>(yb), size_t(M) * N);
            if (!same) {
                check(false, "wide W4A8 GEMV == 16-row W4A8 launches",
                      std::string(turbo_w4a8_gemv_cfg_name(c)) + " M=" + std::to_string(M));
            }
            all_ok = all_ok && same;
        }
    }
    check(all_ok, "wide W4A8 GEMV (one launch) == 16-row launches", "(every config, M = 17..64, 0-ULP)");
    // Automatic config (the engine's path): 17..32 and 49..64 rows keep the 16-row (WK8) split-K order; 33..48 rows
    // use the WK4 order and equal the MXFP8 GEMV on the exactly expanded weights.
    const Fp8Seg se = {d.w8e, d.s4, yb, N};
    bool auto_ok = true;
    for (uint32_t M : {17u, 24u, 32u, 33u, 40u, 48u, 49u, 64u}) {
        CK(cudaMemsetAsync(ya, 0xFF, size_t(64) * N * 2, st));
        CK(cudaMemsetAsync(yb, 0x7F, size_t(64) * N * 2, st));
        const bool w_ok = launch_w4a8_gemv_multi(a64.xq, a64.xs, &wide, 1u, K, nullptr, M, st);
        const bool mx = (M > 32u && M <= 48u);
        const bool r_ok = mx ? launch_mxfp8_gemv_multi(a64.xq, a64.xs, &se, 1u, K, nullptr, M, nullptr, st)
                             : tiles16(M, 0);
        CK(cudaStreamSynchronize(st));
        const bool same = w_ok && r_ok && dev_download(reinterpret_cast<uint16_t*>(ya), size_t(M) * N) ==
                                              dev_download(reinterpret_cast<uint16_t*>(yb), size_t(M) * N);
        if (!same) check(false, "automatic wide W4A8 config", "M=" + std::to_string(M));
        auto_ok = auto_ok && same;
    }
    check(auto_ok, "automatic wide W4A8 (17..32, 49..64 == 16-row launches; 33..48 == MXFP8 on expanded weights)",
          "(0-ULP)");
    // Config sweep (cold-L2, interleaved): every config as one wide launch vs the 16-row default launches.
    for (uint32_t Mw : {24u, 48u, 64u}) {
        std::vector<std::function<void()>> fns;
        for (int c = 0; c < turbo_w4a8_gemv_num_cfgs(); c++) {
            fns.push_back([&, c, Mw] { launch_w4a8_gemv_multi(a64.xq, a64.xs, &wide, 1u, K, nullptr, Mw, st, c); });
        }
        fns.push_back([&, Mw] { tiles16(Mw, 0); });
        const std::vector<double> ts = tm.interleaved_us(st, iters, fns);
        std::printf("  [sweep] %-14s M=%2u wide:", m.name.c_str(), Mw);
        for (int c = 0; c < turbo_w4a8_gemv_num_cfgs(); c++) std::printf(" %s %.1f", turbo_w4a8_gemv_cfg_name(c), ts[c]);
        std::printf(" | 16-row x cfg0 %.1f us\n", ts.back());
    }
    constexpr uint32_t M = 48u;
    const Fp8Seg s8 = {d.w8, d.s8, y8, N};
    const std::vector<double> t = tm.interleaved_us(st, iters, {
        [&] { launch_mxfp8_gemv_multi(a64.xq, a64.xs, &s8, 1u, K, nullptr, M, nullptr, st); },
        [&] { launch_w4a8_gemv_multi(a64.xq, a64.xs, &wide, 1u, K, nullptr, M, st); },
        [&] { tiles16(M, -1); },
    });
    const double bytes4 = double(N) * K * (0.5 + 1.0 / 32.0);
    std::printf("  [perf] %-14s M=48  MXFP8 wide %8.2f us | W4A8 wide %8.2f us (%6.1f GB/s) | W4A8 3 x 16 rows "
                "(v1.3.0) %8.2f us | wide vs tiles %.2fx, vs MXFP8 %.2fx\n",
                m.name.c_str(), t[0], t[1], bytes4 / t[1] * 1e-3, t[2], t[2] / t[1], t[0] / t[1]);
    cudaFree(ya);
    cudaFree(yb);
    cudaFree(y8);
}

// Prefill GEMM (M = 64) and registry dispatch.
void prefill_and_dispatch(const Mat& m, const DevMat& d, const Acts& a64, cudaStream_t st) {
    const uint32_t N = m.N, K = m.K, M = a64.M;
    __nv_bfloat16 *ya = nullptr, *yb = nullptr;
    CK(cudaMalloc(&ya, size_t(M) * N * 2));
    CK(cudaMalloc(&yb, size_t(M) * N * 2));
    check(launch_w4a8_prefill_gemm(a64.xq, a64.xs, d.w4, d.s4, ya, M, N, K, st), "launch_w4a8_prefill_gemm", "");
    check(launch_mxfp8_prefill_gemm(a64.xq, a64.xs, d.w8e, d.s4, yb, M, N, K, st), "launch_mxfp8_prefill_gemm", "");
    CK(cudaStreamSynchronize(st));
    const auto h_a = dev_download(reinterpret_cast<uint16_t*>(ya), size_t(M) * N);
    const auto h_b = dev_download(reinterpret_cast<uint16_t*>(yb), size_t(M) * N);
    check(h_a == h_b, "W4A8 prefill GEMM M=64 == MXFP8 prefill GEMM on expanded weights", "(0-ULP)");

    // Registry: the MXFP8 buffers act as keys exactly as LoadedLayer pointers do in the engine.
    static int owner = 0;
    check(turbo_claim(&owner) && turbo_register(&owner, d.w8, d.s8, d.w4, d.s4, N, K), "turbo_register", "");
    CK(cudaMemsetAsync(yb, 0, size_t(M) * N * 2, st));
    check(launch_mxfp8_prefill_gemm(a64.xq, a64.xs, d.w8, d.s8, yb, M, N, K, st),
          "launch_mxfp8_prefill_gemm(key)", "");
    CK(cudaStreamSynchronize(st));
    check(dev_download(reinterpret_cast<uint16_t*>(yb), size_t(M) * N) == h_a,
          "prefill GEMM on a registered key routes to W4", "(0-ULP)");

    const uint32_t half = (N / 16u) * 8u;  // sub-segment at a row offset, like the qkvg split
    const Fp8Seg segs[2] = {{d.w8, d.s8, ya, half},
                            {d.w8 + size_t(half) * K, d.s8 + size_t(half) * K / 32u, ya + size_t(16) * half, N - half}};
    const W4Seg ws[2] = {{d.w4, d.s4, yb, half},
                         {d.w4 + size_t(half) * K / 2u, d.s4 + size_t(half) * K / 32u, yb + size_t(16) * half, N - half}};
    launch_mxfp8_gemv_multi(a64.xq, a64.xs, segs, 2u, K, nullptr, 16u, nullptr, st);
    launch_w4a8_gemv_multi(a64.xq, a64.xs, ws, 2u, K, nullptr, 16u, st);
    CK(cudaStreamSynchronize(st));
    check(dev_download(reinterpret_cast<uint16_t*>(ya), size_t(16) * N) ==
          dev_download(reinterpret_cast<uint16_t*>(yb), size_t(16) * N),
          "decode GEMV on registered keys (2 row-offset segments) routes to W4", "(0-ULP)");

    const uint8_t* w = d.w8 + size_t(half) * K;
    const uint8_t* s = d.s8 + size_t(half) * K / 32u;
    const uint32_t rows = N - half;
    const bool ok = turbo_materialize_l1(&w, &s, &rows, 1u, K, st);
    CK(cudaStreamSynchronize(st));
    check(ok && w != d.w8 + size_t(half) * K && s == d.s4 + size_t(half) * K / 32u &&
              dev_download(w, size_t(rows) * K) == dev_download(d.w8e + size_t(half) * K, size_t(rows) * K),
          "prefill_v7 materialize hook expands a registered key exactly", "");
    registry_contract(d, a64, ya, yb, &owner, st);
    turbo_unregister_all(&owner);
    check(!turbo_active() && turbo_hooks().materialize.load() == nullptr, "turbo_unregister_all resets hooks", "");
    cudaFree(ya);
    cudaFree(yb);
}

// ---------------------------------------------------------------------------------------------
// --pack-rank: real boot path on a pack_v6 shard
// ---------------------------------------------------------------------------------------------
long mem_available_kb() {
    FILE* f = std::fopen("/proc/meminfo", "r");
    if (!f) return -1;
    char line[256];
    long v = -1;
    while (std::fgets(line, sizeof(line), f)) {
        if (std::sscanf(line, "MemAvailable: %ld kB", &v) == 1) break;
    }
    std::fclose(f);
    return v;
}

struct KeyProbe {
    const char* name;
    const uint8_t* w;
    const uint8_t* s;
    uint32_t N, K;
    std::vector<uint16_t> y_mxfp8;  // GEMV output before conversion (M = 4)
};

std::vector<KeyProbe> layer_probes(const LoadedLayer& L) {
    std::vector<KeyProbe> p;
    auto add = [&](const char* n, const uint8_t* w, const uint8_t* s, uint32_t N, uint32_t K) {
        if (w && s && N) p.push_back({n, w, s, N, K, {}});
    };
    if (!L.is_mla) {
        add("qkvg[k-split]", L.w_qkvg + 2048ull * KIMI_HIDDEN, L.s_qkvg + 2048ull * (KIMI_HIDDEN / 32u), 2048u, KIMI_HIDDEN);
    } else {
        add("q_a", L.w_qa, L.s_qa, 1536u, KIMI_HIDDEN);
        add("q_b", L.w_qb, L.s_qb, 3072u, 1536u);
        add("kv_a", L.w_kva, L.s_kva, 576u, KIMI_HIDDEN);
        add("g_proj", L.w_g, L.s_g, 2048u, KIMI_HIDDEN);
        add("idx_wq", L.w_idx_wq, L.s_idx_wq, 4096u, 1536u);
    }
    add("o_proj", L.w_o, L.s_o, KIMI_HIDDEN, 2048u);
    if (L.is_dense_ffn) {
        add("dense_gate", L.w_dense_gate, L.s_dense_gate, 5632u, KIMI_HIDDEN);
        add("dense_down", L.w_dense_down, L.s_dense_down, KIMI_HIDDEN, 5632u);
    } else {
        add("moe_down_proj", L.w_down_proj, L.s_down_proj, L.down_count, KIMI_HIDDEN);
        add("moe_up_proj", L.w_up_proj, L.s_up_proj, L.up_count, KIMI_ROUTED_HIDDEN);
    }
    return p;
}

bool run_key_gemv(const KeyProbe& k, const Acts& a, cudaStream_t st, std::vector<uint16_t>& out) {
    __nv_bfloat16* y = nullptr;
    CK(cudaMalloc(&y, size_t(a.M) * k.N * 2));
    const Fp8Seg seg{k.w, k.s, y, k.N};
    const bool ok = launch_mxfp8_gemv_multi(a.xq, a.xs, &seg, 1u, k.K, nullptr, a.M, nullptr, st);
    CK(cudaStreamSynchronize(st));
    if (ok) out = dev_download(reinterpret_cast<uint16_t*>(y), size_t(a.M) * k.N);
    else out.clear();
    cudaFree(y);
    return ok;
}

// Registry format the build's --turbo profile assigns to a tensor (turbo_boot.h).
int expected_kind(bool is_qkvg) {
    const uint32_t p = turbo_profile();
    if (p == kTurboProfileW4) return kTurboKeyW4;
    if (p == kTurboProfileW6) return kTurboKeyW6;
    return is_qkvg ? kTurboKeyW4 : kTurboKeyW6;
}

// Direct W4A8 / W6A8 launch on resolved tiles; false when the launch was rejected or failed.
bool direct_gemv(int kind, const uint8_t* tw, const uint8_t* ts, __nv_bfloat16* y, uint32_t N, uint32_t K,
                 const Acts& a, cudaStream_t st) {
    if (kind == kTurboKeyW4) {
        const W4Seg seg{tw, ts, y, N};
        return launch_w4a8_gemv_multi(a.xq, a.xs, &seg, 1u, K, nullptr, a.M, st);
    }
    const W6Seg seg{tw, ts, y, N};
    return kind == kTurboKeyW6 && launch_w6a8_gemv_multi(a.xq, a.xs, &seg, 1u, K, nullptr, a.M, st);
}

void check_layer_after(const LoadedLayer& L, std::vector<KeyProbe>& probes, Acts* acts, cudaStream_t st) {
    for (KeyProbe& k : probes) {
        const Acts& a = acts[k.K == KIMI_HIDDEN ? 0 : k.K == 2048u ? 1 : k.K == 1536u ? 2 : k.K == 3584u ? 3 : 4];
        std::vector<uint16_t> y;
        const bool key_ok = run_key_gemv(k, a, st, y);
        const uint8_t* tw = nullptr;
        const uint8_t* ts = nullptr;
        const int kind = turbo_resolve(k.w, k.s, k.N, k.K, &tw, &ts);
        const int want = expected_kind(std::strncmp(k.name, "qkvg", 4) == 0);
        __nv_bfloat16* yd = nullptr;
        CK(cudaMalloc(&yd, size_t(a.M) * k.N * 2));
        const bool ran = key_ok && kind == want && direct_gemv(kind, tw, ts, yd, k.N, k.K, a, st);
        CK(cudaStreamSynchronize(st));
        const bool same = ran && dev_download(reinterpret_cast<uint16_t*>(yd), size_t(a.M) * k.N) == y;
        cudaFree(yd);
        const bool base_ok = !k.y_mxfp8.empty() && k.y_mxfp8.size() == y.size();
        const Err e = (key_ok && base_ok) ? compare(bf16_out_to_f(y), bf16_out_to_f(k.y_mxfp8), y.size()) : Err{};
        const char* fmt = kind == kTurboKeyW6 ? "W6" : "W4";
        char det[192];
        std::snprintf(det, sizeof(det), "L%02u %-14s [%5u x %5u] %s vs MXFP8 snapshot cos %.5f rel_L2 %.4f%s",
                      L.layer_idx, k.name, k.N, k.K, kind > 0 ? fmt : "MXFP8", e.cosine, e.rel_l2,
                      same ? ", == direct launch" : "");
        check(key_ok && base_ok && kind == want && same && e.cosine > 0.97, "key routes to the profile's format after boot conversion", det);
    }
}

// Profiles 1 / 2: the lm_head key routes to W6 tiles (== direct W6A8 launch) while its MXFP8 copy stays readable
// (the DSpark draft head is packed from it). Profile 0: lm_head is not registered.
void check_lm_head(const uint8_t* lm_w, const uint8_t* lm_s, uint32_t rows, const std::vector<uint16_t>& y8,
                   const Acts& a, cudaStream_t st) {
    const KeyProbe k{"lm_head", lm_w, lm_s, rows, KIMI_HIDDEN, {}};
    std::vector<uint16_t> y;
    const bool key_ok = run_key_gemv(k, a, st, y);
    const uint8_t* tw = nullptr;
    const uint8_t* ts = nullptr;
    const int kind = turbo_resolve(lm_w, lm_s, rows, KIMI_HIDDEN, &tw, &ts);
    if (turbo_profile() == kTurboProfileW4) {
        check(key_ok && kind == 0 && y == y8, "profile 0: lm_head stays MXFP8 (unchanged output)", "");
        return;
    }
    __nv_bfloat16* yd = nullptr;
    CK(cudaMalloc(&yd, size_t(a.M) * rows * 2));
    const bool ran = key_ok && kind == kTurboKeyW6 && direct_gemv(kind, tw, ts, yd, rows, KIMI_HIDDEN, a, st);
    CK(cudaStreamSynchronize(st));
    const bool same = ran && dev_download(reinterpret_cast<uint16_t*>(yd), size_t(a.M) * rows) == y;
    cudaFree(yd);
    std::vector<uint8_t> raw(4096, 0u);
    const bool rd = cudaMemcpy(raw.data(), lm_w, raw.size(), cudaMemcpyDefault) == cudaSuccess;
    const bool base_ok = !y8.empty() && y8.size() == y.size();
    const Err e = (key_ok && base_ok) ? compare(bf16_out_to_f(y), bf16_out_to_f(y8), y.size()) : Err{};
    char det[160];
    std::snprintf(det, sizeof(det), "[%u x %u] cos %.6f rel_L2 %.5f vs MXFP8%s", rows, KIMI_HIDDEN, e.cosine,
                  e.rel_l2, same ? ", == direct W6A8 launch" : "");
    check(key_ok && base_ok && same && e.cosine > 0.999, "lm_head key routes to W6 after boot conversion", det);
    check(rd && std::any_of(raw.begin(), raw.end(), [](uint8_t b) { return b != 0u; }),
          "lm_head MXFP8 copy stays readable (DSpark draft head source)", "");
}

// Placement: each sampled key's tiles + scales (boot arena) are also copied into a fresh cudaMalloc buffer, a fresh
// HOST_NUMA VMM buffer (pack slabs, HostNumaBuf) and a fresh device-located VMM buffer (cuMemCreate, 2 MiB
// granularity). A direct W4A8 / W6A8 GEMV on every copy must give byte-identical outputs; all four are timed cold-L2
// interleaved at M = 1 / 6 / 16 / 48.
struct DevVmm {
    CUdeviceptr p = 0;
    size_t bytes = 0;
    CUmemGenericAllocationHandle h = 0;
    bool alloc(size_t n) {
        CUmemAllocationProp prop{};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = 0;
        size_t gran = 2u << 20;
        if (cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED) != CUDA_SUCCESS) return false;
        gran = std::max<size_t>(gran, 2u << 20);
        bytes = (n + gran - 1u) & ~(gran - 1u);
        if (cuMemCreate(&h, bytes, &prop, 0) != CUDA_SUCCESS) return false;
        if (cuMemAddressReserve(&p, bytes, gran, 0, 0) != CUDA_SUCCESS || cuMemMap(p, bytes, 0, h, 0) != CUDA_SUCCESS) {
            return false;
        }
        CUmemAccessDesc a{};
        a.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        a.location.id = 0;
        a.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        return cuMemSetAccess(p, bytes, &a, 1) == CUDA_SUCCESS;
    }
    ~DevVmm() {
        if (p) { cuMemUnmap(p, bytes); cuMemAddressFree(p, bytes); }
        if (h) cuMemRelease(h);
    }
};

void placement_check(const std::vector<LoadedLayer>& layers, const uint8_t* lm_w, const uint8_t* lm_s,
                     uint32_t lm_rows, int iters, cudaStream_t st) {
    struct Key { const char* name; const uint8_t* w; const uint8_t* s; uint32_t N, K; };
    const LoadedLayer& L1 = layers[1];
    std::vector<Key> keys = {{"L01 qkvg", L1.w_qkvg, L1.s_qkvg, 8192u, KIMI_HIDDEN},
                             {"L01 o_proj", L1.w_o, L1.s_o, KIMI_HIDDEN, 2048u},
                             {"L01 down_proj", L1.w_down_proj, L1.s_down_proj, L1.down_count, KIMI_HIDDEN},
                             {"L01 up_proj", L1.w_up_proj, L1.s_up_proj, L1.up_count, KIMI_ROUTED_HIDDEN}};
    for (const LoadedLayer& L : layers) {
        if (L.is_mla && L.w_qa) { keys.push_back({"MLA q_a", L.w_qa, L.s_qa, 1536u, KIMI_HIDDEN}); break; }
    }
    if (lm_w && turbo_profile() != kTurboProfileW4) keys.push_back({"lm_head", lm_w, lm_s, lm_rows, KIMI_HIDDEN});
    constexpr int NV = 4;
    const char* vname[NV] = {"boot cudaMalloc arena", "fresh cudaMalloc", "fresh HOST_NUMA VMM", "fresh DEVICE VMM"};
    Timer tm;
    double sum[4][NV] = {};
    const uint32_t Ms[4] = {1u, 6u, 16u, 48u};
    std::printf("  placement (cold-L2, interleaved, %d iters, us): %s | %s | %s | %s\n", iters, vname[0], vname[1],
                vname[2], vname[3]);
    for (const Key& k : keys) {
        const uint8_t* tw = nullptr;
        const uint8_t* ts = nullptr;
        const int kind = turbo_resolve(k.w, k.s, k.N, k.K, &tw, &ts);
        cudaPointerAttributes at{};
        const bool dev = kind > 0 && cudaPointerGetAttributes(&at, tw) == cudaSuccess &&
                         at.type == cudaMemoryTypeDevice;
        check(dev, "converted tiles live in cudaMalloc memory", k.name);
        if (!dev) continue;
        const TurboFmt fmt = kind == kTurboKeyW6 ? TurboFmt::kW6 : TurboFmt::kW4;
        const size_t tb = size_t(k.N) * turbo_fmt_row_bytes(fmt, k.K), sb = size_t(k.N) * k.K / 32u;
        const size_t so = (tb + 255u) & ~size_t(255), total = so + sb;
        HostNumaBuf hb{};
        DevVmm dv;
        uint8_t* dm = nullptr;
        const bool alloc_ok = hb.alloc(total) && dv.alloc(total) && cudaMalloc(&dm, total) == cudaSuccess;
        check(alloc_ok, "placement copies allocated", k.name);
        if (!alloc_ok) { if (dm) cudaFree(dm); hb.free(); continue; }
        uint8_t* base[NV] = {nullptr, dm, static_cast<uint8_t*>(hb.ptr), reinterpret_cast<uint8_t*>(dv.p)};
        const uint8_t* vw[NV] = {tw, dm, base[2], base[3]};
        const uint8_t* vs[NV] = {ts, dm + so, base[2] + so, base[3] + so};
        for (int v = 1; v < NV; v++) {
            CK(cudaMemcpyAsync(base[v], tw, tb, cudaMemcpyDefault, st));
            CK(cudaMemcpyAsync(base[v] + so, ts, sb, cudaMemcpyDefault, st));
        }
        Acts a = make_acts(64u, k.K, 0x9ACEu + k.K, st);
        __nv_bfloat16* y[NV] = {};
        for (int v = 0; v < NV; v++) CK(cudaMalloc(&y[v], size_t(64) * k.N * 2));
        std::printf("    %-14s %s [%5u x %5u]", k.name, kind == kTurboKeyW6 ? "W6" : "W4", k.N, k.K);
        bool same = true;
        for (uint32_t mi = 0u; mi < 4u; mi++) {
            a.M = Ms[mi];
            auto run = [&](int v) { return direct_gemv(kind, vw[v], vs[v], y[v], k.N, k.K, a, st); };
            bool ok = true;
            for (int v = 0; v < NV; v++) ok = run(v) && ok;
            CK(cudaStreamSynchronize(st));
            const auto ref = dev_download(reinterpret_cast<uint16_t*>(y[0]), size_t(a.M) * k.N);
            for (int v = 1; v < NV; v++) {
                same = same && ok && dev_download(reinterpret_cast<uint16_t*>(y[v]), size_t(a.M) * k.N) == ref;
            }
            const std::vector<double> t = tm.interleaved_us(st, iters, {[&] { run(0); }, [&] { run(1); },
                                                                        [&] { run(2); }, [&] { run(3); }});
            std::printf("  M=%-2u", a.M);
            for (int v = 0; v < NV; v++) {
                sum[mi][v] += t[v];
                std::printf(" %7.2f", t[v]);
            }
        }
        std::printf("\n");
        a.M = 64u;
        check(same, "GEMV output identical on all four placements", std::string(k.name) + " (0-bit, M=1/6/16/48)");
        free_acts(a);
        for (int v = 0; v < NV; v++) cudaFree(y[v]);
        cudaFree(dm);
        hb.free();
    }
    for (uint32_t mi = 0u; mi < 4u; mi++) {
        std::printf("  [perf] placement sum over %zu keys, M=%-2u:", keys.size(), Ms[mi]);
        for (int v = 0; v < NV; v++) std::printf(" %s %8.2f us |", vname[v], sum[mi][v]);
        std::printf(" HOST_NUMA / boot arena %.3fx\n", sum[mi][2] / sum[mi][0]);
    }
}

int run_pack_mode(const std::string& model_dir, uint32_t rank, int iters, cudaStream_t st) {
    std::printf("=== --pack-rank %u: real boot path (pack_v6 -> turbo_convert_layers) ===\n", rank);
    const long kb0 = mem_available_kb();
    std::vector<LoadedLayer> layers;
    HostNumaBuf embed{};
    uint8_t *lm_w = nullptr, *lm_s = nullptr;
    __nv_bfloat16 *fnorm = nullptr, *rnorm = nullptr, *rproj = nullptr;
    LoadedDSpark ds{};
    PackV6OwnedHandle* pack = nullptr;
    if (!try_load_pack_v6_bridge(model_dir, rank, 6u, KIMI_NUM_LAYERS, false, &pack, layers, embed,
                                 &lm_w, &lm_s, &fnorm, &rnorm, &rproj, ds)) {
        check(false, "try_load_pack_v6_bridge", model_dir);
        return 1;
    }
    const long kb1 = mem_available_kb();
    Acts acts[5] = {make_acts(4u, KIMI_HIDDEN, 1u, st), make_acts(4u, 2048u, 2u, st), make_acts(4u, 1536u, 3u, st),
                    make_acts(4u, KIMI_ROUTED_HIDDEN, 4u, st), make_acts(4u, 5632u, 5u, st)};
    const uint32_t sample[4] = {0u, 1u, 3u, KIMI_NUM_LAYERS - 1u};
    std::vector<std::vector<KeyProbe>> probes;
    std::vector<std::vector<uint8_t>> norm_snap;
    for (uint32_t l : sample) {
        probes.push_back(layer_probes(layers[l]));
        for (KeyProbe& k : probes.back()) {
            const Acts& a = acts[k.K == KIMI_HIDDEN ? 0 : k.K == 2048u ? 1 : k.K == 1536u ? 2 : k.K == 3584u ? 3 : 4];
            check(run_key_gemv(k, a, st, k.y_mxfp8), "baseline MXFP8 snapshot GEMV", k.name);
        }
        norm_snap.push_back(dev_download(reinterpret_cast<const uint8_t*>(layers[l].input_ln), KIMI_HIDDEN * 2u));
    }
    const uint8_t* old_key = layers[1].w_qkvg;
    const uint32_t lm_rows = (rank < 4u) ? 27312u : 27296u;
    const KeyProbe lm_probe{"lm_head", lm_w, lm_s, lm_rows, KIMI_HIDDEN, {}};
    std::vector<uint16_t> lm_y8;
    if (lm_w) check(run_key_gemv(lm_probe, acts[0], st, lm_y8), "baseline MXFP8 lm_head snapshot GEMV", "lm_head");
    TurboBootState state;
    std::printf("  --turbo profile %u (%s)\n", turbo_profile(), turbo_profile_name(turbo_profile()));
    const bool conv = turbo_convert_layers(layers, KIMI_NUM_LAYERS, pack, rank, state, st) &&
                      turbo_convert_lm_head(lm_w, lm_s, lm_rows, rank, state, st);
    check(conv, "turbo_convert_layers (all layers) + turbo_convert_lm_head", "");
    const long kb2 = mem_available_kb();
    if (conv) {
        for (size_t i = 0; i < 4; i++) {
            check_layer_after(layers[sample[i]], probes[i], acts, st);
            check(dev_download(reinterpret_cast<const uint8_t*>(layers[sample[i]].input_ln), KIMI_HIDDEN * 2u) ==
                      norm_snap[i], "relocated input_ln keeps its bytes", "L" + std::to_string(sample[i]));
        }
        std::vector<uint8_t> z(4096, 0xFFu);
        const bool rd = cudaMemcpy(z.data(), old_key, z.size(), cudaMemcpyDefault) == cudaSuccess;
        check(rd && std::all_of(z.begin(), z.end(), [](uint8_t b) { return b == 0u; }),
              "released MXFP8 address reads the zero page", "");
        if (lm_w) check_lm_head(lm_w, lm_s, lm_rows, lm_y8, acts[0], st);
        placement_check(layers, lm_w, lm_s, lm_rows, iters, st);
        const uint8_t* tw = nullptr;
        const uint8_t* ts = nullptr;
        const int kind = turbo_resolve(layers[1].w_o, layers[1].s_o, KIMI_HIDDEN, 2048u, &tw, &ts);
        Acts a32 = make_acts(32u, 2048u, 6u, st);
        __nv_bfloat16 *ya = nullptr, *yb = nullptr;
        uint8_t* w8e = nullptr;
        CK(cudaMalloc(&ya, size_t(32) * KIMI_HIDDEN * 2));
        CK(cudaMalloc(&yb, size_t(32) * KIMI_HIDDEN * 2));
        CK(cudaMalloc(&w8e, size_t(KIMI_HIDDEN) * 2048u));
        const bool g1 = launch_mxfp8_prefill_gemm(a32.xq, a32.xs, layers[1].w_o, layers[1].s_o, ya, 32u, KIMI_HIDDEN, 2048u, st);
        // W4: the W4A8 GEMM on the tiles; W6: the MXFP8 GEMM on an exact (unregistered) expansion of the tiles.
        const bool g2 = (kind == kTurboKeyW4)
            ? launch_w4a8_prefill_gemm(a32.xq, a32.xs, tw, ts, yb, 32u, KIMI_HIDDEN, 2048u, st)
            : kind == kTurboKeyW6 && launch_turbo_expand_w6_to_l1(tw, w8e, KIMI_HIDDEN, 2048u, st) &&
                  launch_mxfp8_prefill_gemm(a32.xq, a32.xs, w8e, ts, yb, 32u, KIMI_HIDDEN, 2048u, st);
        CK(cudaStreamSynchronize(st));
        check(kind == expected_kind(false) && g1 && g2 &&
                  dev_download(reinterpret_cast<uint16_t*>(ya), size_t(32) * KIMI_HIDDEN) ==
                      dev_download(reinterpret_cast<uint16_t*>(yb), size_t(32) * KIMI_HIDDEN),
              "wide/prefill GEMM on a converted key == direct GEMM on its format", "(0-ULP)");
        cudaFree(ya);
        cudaFree(yb);
        cudaFree(w8e);
        free_acts(a32);
    }
    std::printf("  MemAvailable: before load %.2f GiB, after load %.2f GiB, after --turbo %.2f GiB (%+.2f GiB)\n",
                kb0 / 1048576.0, kb1 / 1048576.0, kb2 / 1048576.0, (kb2 - kb1) / 1048576.0);
    // Expected net saving (rank 2): profile 0 ~3.4 GiB, profile 2 ~2.5 GiB, profile 1 ~1.55 GiB (W6 lm_head kept
    // next to its MXFP8 copy).
    const long min_kb = (turbo_profile() == kTurboProfileW6) ? 1258291l : 2l * 1048576l;
    check(kb2 - kb1 > min_kb, "--turbo frees SEC_DENSE per rank (>2 GiB; profile 1: >1.2 GiB)", "");
    for (Acts& a : acts) free_acts(a);
    turbo_release(state);
    for (auto& L : layers) L.moe_tp6_buf.ptr = nullptr;
    embed.free();
    free_pack_v6_bridge(pack);
    check(cudaDeviceSynchronize() == cudaSuccess && cudaGetLastError() == cudaSuccess, "clean teardown", "");
    std::printf("\n=== test_turbo_nvfp4 --pack-rank: %s (%d failure%s) ===\n", g_fail ? "FAIL" : "PASS", g_fail,
                g_fail == 1 ? "" : "s");
    return g_fail ? 1 : 0;
}

}  // namespace

int main(int argc, char** argv) {
    std::string model_dir;
    if (const char* home = std::getenv("HOME")) model_dir = std::string(home) + "/models/Kimi-K3.1-Pro-exlr8-k1p5";
    uint32_t layer = 1u;
    int iters = 20;
    int pack_rank = -1;
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        if (a == "--model-dir" && i + 1 < argc) model_dir = argv[++i];
        else if (a == "--layer" && i + 1 < argc) layer = uint32_t(std::atoi(argv[++i]));
        else if (a == "--iters" && i + 1 < argc) iters = std::max(3, std::atoi(argv[++i]));
        else if (a == "--synthetic") model_dir.clear();
        else if (a == "--pack-rank" && i + 1 < argc) pack_rank = std::atoi(argv[++i]);
        else {
            std::printf("usage: %s [--model-dir DIR] [--layer L] [--iters N] [--synthetic] [--pack-rank R]\n", argv[0]);
            return 2;
        }
    }
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("=== test_turbo_nvfp4: --turbo W4A8 (E4M3 x E2M1, kind::mxf8f6f4 m16n8k32) on %s (sm_%d%d, %d SMs) ===\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount);
    cudaStream_t st;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    if (pack_rank >= 0) {
        const int rc = run_pack_mode(model_dir, uint32_t(pack_rank), iters, st);
        CK(cudaStreamDestroy(st));
        return rc;
    }
    Timer tm;
    std::vector<Mat> mats = load_mats(model_dir, layer);
    for (Mat& m : mats) {
        std::printf("\n--- %s [%u x %u] ---\n", m.name.c_str(), m.N, m.K);
        DevMat d;
        setup_matrix(m, d, st);
        Acts a16 = make_acts(16u, m.K, 0xA11CEu + m.K, st);
        perf_and_exactness(m, d, a16, iters, st, tm);
        {
            __nv_bfloat16* y = nullptr;
            CK(cudaMalloc(&y, size_t(16) * m.N * 2));
            const Fp8Seg s8{d.w8, d.s8, y, m.N};
            launch_mxfp8_gemv_multi(a16.xq, a16.xs, &s8, 1u, m.K, nullptr, 16u, nullptr, st);
            CK(cudaStreamSynchronize(st));
            const auto y8 = bf16_out_to_f(dev_download(reinterpret_cast<uint16_t*>(y), size_t(16) * m.N));
            const W4Seg s4{d.w4, d.s4, y, m.N};
            launch_w4a8_gemv_multi(a16.xq, a16.xs, &s4, 1u, m.K, nullptr, 16u, st);
            CK(cudaStreamSynchronize(st));
            const auto y4 = bf16_out_to_f(dev_download(reinterpret_cast<uint16_t*>(y), size_t(16) * m.N));
            accuracy_report(m, d, a16, y8, y4);
            cudaFree(y);
        }
        Acts a64 = make_acts(64u, m.K, 0xB0B0u + m.K, st);
        wide_rows(m, d, a64, iters, st, tm);
        prefill_and_dispatch(m, d, a64, st);
        free_acts(a16);
        free_acts(a64);
        free_matrix(d);
        m.bf16.clear();
        m.bf16.shrink_to_fit();
    }
    std::printf("\n=== test_turbo_nvfp4: %s (%d failure%s) ===\n", g_fail ? "FAIL" : "PASS", g_fail, g_fail == 1 ? "" : "s");
    CK(cudaStreamDestroy(st));
    return g_fail ? 1 : 0;
}
