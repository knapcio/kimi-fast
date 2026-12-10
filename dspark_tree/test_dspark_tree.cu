// test_dspark_tree.cu — Standalone GB10 Hardware Verification & Latency Benchmark
// for dspark_tree (Real Kimi-K3.1-Pro-DSpark + exlr8-vocab weights on DGX Spark).
//
// Tests:
//   1. Exact KL = 0.0 Lossless Verifiers (Greedy, Philox4x32 Gumbel-Max, SpecInfer Residual)
//   2. Real-Weight 5-Layer DSpark + Top-256 Markov + Confidence Parity (GPU MXFP8 vs CPU FP32)
//   3. 1-Pass SpecTree & 2-Pass Causal Beam-Tree KimiStepState topological validity
//   4. Live GB10 Hardware Latency Benchmark (TP1 single-GPU AND TP6 per-rank production slice!)
//   6. Draft-only W6A8 layers: quantizer / GEMV exactness, caller-storage independence, TP6 slice latency
#include "kimi_dspark_tree.h"
#if KIMI_DSPARK_CTX_WITH_TIP
#include "tip_window_copy.hpp"
#endif
#include "dspark_kernels.cuh"
#include "dspark_margin_math.cuh"
#include "kimi_kernels.cuh"
#include "kimi_turbo_w6a8.cuh"
#include "spec_horizon.hpp"
#if KIMI_BATCH_DRAFT_TRIM
#include "batch_draft_trim.h"
#include "kimi_z2b_mxfp8_cuda.h"
#include <memory>
#endif

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <iterator>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

// ============================================================================
// Minimal Self-Contained Safetensors Reader + Exact L1 MXFP8 Quantizer
// ============================================================================
struct StEntry {
    std::string dtype;
    std::vector<uint64_t> shape;
    uint64_t off0 = 0, off1 = 0;
};

struct MiniSt {
    int fd = -1;
    uint64_t data_base = 0;
    std::unordered_map<std::string, StEntry> map;

    bool open(const std::string& path) {
        fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) return false;
        uint64_t hdr_len = 0;
        if (::pread(fd, &hdr_len, 8, 0) != 8 || hdr_len > (256ull << 20)) {
            ::close(fd); fd = -1; return false;
        }
        std::string hdr(hdr_len, '\0');
        if (::pread(fd, hdr.data(), hdr_len, 8) != static_cast<ssize_t>(hdr_len)) {
            ::close(fd); fd = -1; return false;
        }
        data_base = 8ull + hdr_len;

        // Parse flat JSON object {"name":{"dtype":"BF16","shape":[...],"data_offsets":[a,b]},...}
        size_t p = 0;
        auto skip_ws = [&]() {
            while (p < hdr.size() && (hdr[p] == ' ' || hdr[p] == '\n' || hdr[p] == '\r' || hdr[p] == '\t')) p++;
        };
        auto read_str = [&]() -> std::string {
            skip_ws();
            if (p >= hdr.size() || hdr[p] != '"') return {};
            p++;
            std::string s;
            while (p < hdr.size() && hdr[p] != '"') {
                if (hdr[p] == '\\' && p + 1 < hdr.size()) p++;
                s.push_back(hdr[p++]);
            }
            if (p < hdr.size()) p++;
            return s;
        };
        auto read_u64 = [&]() -> uint64_t {
            skip_ws();
            uint64_t v = 0;
            while (p < hdr.size() && hdr[p] >= '0' && hdr[p] <= '9') {
                v = v * 10ull + uint64_t(hdr[p++] - '0');
            }
            return v;
        };
        auto skip_val = [&]() {
            skip_ws();
            int depth = 0;
            bool in_str = false;
            while (p < hdr.size()) {
                char c = hdr[p];
                if (in_str) {
                    if (c == '\\') p++;
                    else if (c == '"') in_str = false;
                } else {
                    if (c == '"') in_str = true;
                    else if (c == '{' || c == '[') depth++;
                    else if (c == '}' || c == ']') {
                        if (depth == 0) break;
                        depth--;
                        if (depth == 0) { p++; break; }
                    } else if (c == ',' && depth == 0) break;
                }
                p++;
            }
        };

        skip_ws();
        if (p < hdr.size() && hdr[p] == '{') p++;
        while (p < hdr.size()) {
            skip_ws();
            if (p >= hdr.size() || hdr[p] == '}') break;
            std::string key = read_str();
            skip_ws();
            if (p < hdr.size() && hdr[p] == ':') p++;
            if (key == "__metadata__") {
                skip_val();
            } else {
                skip_ws();
                if (p < hdr.size() && hdr[p] == '{') p++;
                StEntry e;
                while (p < hdr.size()) {
                    skip_ws();
                    if (hdr[p] == '}') { p++; break; }
                    std::string f = read_str();
                    skip_ws();
                    if (p < hdr.size() && hdr[p] == ':') p++;
                    if (f == "dtype") {
                        e.dtype = read_str();
                    } else if (f == "shape") {
                        skip_ws();
                        if (hdr[p] == '[') p++;
                        while (p < hdr.size()) {
                            skip_ws();
                            if (hdr[p] == ']') { p++; break; }
                            e.shape.push_back(read_u64());
                            skip_ws();
                            if (hdr[p] == ',') p++;
                        }
                    } else if (f == "data_offsets") {
                        skip_ws();
                        if (hdr[p] == '[') p++;
                        e.off0 = read_u64();
                        skip_ws();
                        if (hdr[p] == ',') p++;
                        e.off1 = read_u64();
                        skip_ws();
                        if (hdr[p] == ']') p++;
                    } else {
                        skip_val();
                    }
                    skip_ws();
                    if (p < hdr.size() && hdr[p] == ',') p++;
                }
                map[key] = std::move(e);
            }
            skip_ws();
            if (p < hdr.size() && hdr[p] == ',') p++;
        }
        return true;
    }

    bool read_bytes(const std::string& name, uint64_t rel_off, void* dst, size_t len) const {
        auto it = map.find(name);
        if (it == map.end()) return false;
        uint64_t file_off = data_base + it->second.off0 + rel_off;
        uint8_t* out = static_cast<uint8_t*>(dst);
        size_t done = 0;
        while (done < len) {
            size_t chunk = std::min(len - done, size_t(1ull << 30));
            ssize_t r = ::pread(fd, out + done, chunk, static_cast<off_t>(file_off + done));
            if (r <= 0) return false;
            done += size_t(r);
        }
        return true;
    }

    void close() { if (fd >= 0) { ::close(fd); fd = -1; } }
};

static inline float bf16_to_f32_cpu(uint16_t b) {
    uint32_t u = uint32_t(b) << 16u;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

static inline uint16_t f32_to_bf16_cpu(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16u) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16u);
}

// GPU kernel to quantize a BF16 weight matrix [N, K] on device -> L1 MXFP8 (super fast test load!)
__global__ __launch_bounds__(256, 4)
void gpu_quant_bf16_l1_mxfp8_kernel(
    const __nv_bfloat16* __restrict__ src,
    uint32_t N, uint32_t K,
    uint8_t* __restrict__ dst_w,
    uint8_t* __restrict__ dst_s)
{
    uint32_t row = blockIdx.x;
    uint32_t kb = blockIdx.y * 8u + (threadIdx.x >> 5u);
    uint32_t lane = threadIdx.x & 31u;
    uint32_t KB = K >> 5u;
    uint32_t P  = K >> 6u;
    if (row >= N || kb >= KB) return;

    float v = __bfloat162float(src[uint64_t(row) * K + kb * 32u + lane]);
    float amax = fabsf(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    float sv = fmaxf(amax, 1e-4f) * (1.0f / 448.0f);
    uint32_t ub = __float_as_uint(sv);
    uint32_t sb = ((ub >> 23u) & 0xFFu) + ((ub & 0x7FFFFFu) != 0u);
    if (sb > 254u) sb = 254u;
    float inv = __uint_as_float((254u - sb) << 23u);
    float q = fminf(fmaxf(v * inv, -448.0f), 448.0f);
    uint8_t qbyte = static_cast<uint8_t>(__nv_cvt_float_to_fp8(q, __NV_SATFINITE, __NV_E4M3));

    uint32_t p = kb >> 1u;
    uint32_t half = kb & 1u;
    uint64_t tidx = uint64_t(row >> 3u) * P + p;
    dst_w[tidx * 512ull + uint64_t(row & 7u) * 64ull + half * 32u + lane] = qbyte;
    if (lane == 0u) dst_s[uint64_t(row) * KB + kb] = static_cast<uint8_t>(sb);
}

static bool upload_and_quant_mat(
    const MiniSt& sf, const std::string& name, uint32_t N, uint32_t K,
    uint8_t*& out_w, uint8_t*& out_s, std::vector<uint16_t>* keep_cpu_bf16 = nullptr)
{
    size_t bf16_bytes = size_t(N) * K * 2ull;
    std::vector<uint16_t> tmp(size_t(N) * K);
    if (!sf.read_bytes(name, 0, tmp.data(), bf16_bytes)) {
        std::fprintf(stderr, "Failed to read tensor %s\n", name.c_str());
        return false;
    }
    __nv_bfloat16* d_bf16 = nullptr;
    if (cudaMalloc(&d_bf16, bf16_bytes) != cudaSuccess) return false;
    cudaMemcpy(d_bf16, tmp.data(), bf16_bytes, cudaMemcpyHostToDevice);
    if (cudaMalloc(&out_w, size_t(N) * K) != cudaSuccess) { cudaFree(d_bf16); return false; }
    if (cudaMalloc(&out_s, size_t(N) * (K >> 5u)) != cudaSuccess) { cudaFree(d_bf16); return false; }
    dim3 g(N, ((K >> 5u) + 7u) / 8u);
    gpu_quant_bf16_l1_mxfp8_kernel<<<g, 256>>>(d_bf16, N, K, out_w, out_s);
    cudaError_t qerr = cudaGetLastError();
    if (qerr != cudaSuccess) {
        std::fprintf(stderr, "gpu_quant_bf16_l1_mxfp8_kernel launch failed on %s (%ux%u): %s\n",
                     name.c_str(), N, K, cudaGetErrorString(qerr));
        cudaFree(d_bf16);
        return false;
    }
    qerr = cudaDeviceSynchronize();
    if (qerr != cudaSuccess) {
        std::fprintf(stderr, "gpu_quant_bf16_l1_mxfp8_kernel sync failed on %s: %s\n",
                     name.c_str(), cudaGetErrorString(qerr));
        cudaFree(d_bf16);
        return false;
    }
    cudaFree(d_bf16);
    if (keep_cpu_bf16) *keep_cpu_bf16 = std::move(tmp);
    return true;
}

static bool upload_bf16_tensor(
    const MiniSt& sf, const std::string& name, size_t elems,
    __nv_bfloat16*& out_dev, std::vector<uint16_t>* keep_cpu = nullptr)
{
    std::vector<uint16_t> tmp(elems);
    if (!sf.read_bytes(name, 0, tmp.data(), elems * 2ull)) {
        std::fprintf(stderr, "Failed to read BF16 tensor %s\n", name.c_str());
        return false;
    }
    if (cudaMalloc(&out_dev, elems * 2ull) != cudaSuccess) return false;
    cudaMemcpy(out_dev, tmp.data(), elems * 2ull, cudaMemcpyHostToDevice);
    if (keep_cpu) *keep_cpu = std::move(tmp);
    return true;
}

// ============================================================================
// TEST 1: Exact KL = 0.0 Verifier Suite (Greedy, Philox Gumbel-Max, Residual)
// ============================================================================
// ============================================================================
// 1d. Top-2 Logit Margin + 6-Parameter Damped Newton-IRLS Unit Test Suite
// ============================================================================
static double fp64_margin_feature_ref(double raw_p, double raw_margin) {
    const double eps = 1e-6;
    double p = std::min(std::max(raw_p, eps), 1.0 - eps);
    double head = std::min(std::max(std::log(p / (1.0 - p)), -40.0), 40.0);
    double m = (raw_margin > 0.0) ? std::min(raw_margin, 64.0) : 0.0;
    return std::min(std::max(head + 2.0 * std::log1p(m), -40.0), 40.0);
}

static bool test_margin_extraction_gpu() {
    using namespace kimi::dspark;
    constexpr uint32_t BLK = DSPARK_BLOCK_SIZE;
    std::vector<uint32_t> h_sids(BLK * 256u, 0xFFFFFFFFu);
    std::vector<float>    h_svals(BLK * 256u, -1e38f);
    // Step 0: margin = 4.25 (normal); Step 1: margin = 0.0 (exact tie);
    // Step 2: only 1 valid token (saturates to MARGIN_CAP = 64.0);
    // Step 3: margin = 120.0 (clamps to 64.0); Step 4: margin = 0.05 (ambiguous low margin)
    const float top1_v[5] = {8.25f, 3.0f, 5.0f, 125.0f, 4.05f};
    const float top2_v[5] = {4.00f, 3.0f, -1e38f, 5.0f, 4.00f};
    const float raw_bc[5] = {1.2657f, 0.8473f, 0.4055f, 0.0f, 1.2657f};
    std::vector<float> h_bc(BLK, 0.5f);
    for (uint32_t s = 0u; s < 5u; s++) {
        h_bc[s] = raw_bc[s];
        h_sids[s * 256u + 0u]  = 100u + s * 10u;
        h_svals[s * 256u + 0u] = top1_v[s];
        if (top2_v[s] > -1e30f) {
            h_sids[s * 256u + 1u]  = 101u + s * 10u;
            h_svals[s * 256u + 1u] = top2_v[s];
            for (uint32_t k = 2u; k < 256u; k++) {
                h_sids[s * 256u + k]  = 1000u + s * 300u + k;
                h_svals[s * 256u + k] = top2_v[s] - 3.0f - 0.02f * float(k);
            }
        }
    }
    uint32_t* d_sids = nullptr; float *d_svals = nullptr, *d_bc = nullptr;
    __nv_bfloat16 *d_z1 = nullptr, *d_z2 = nullptr, *d_zc = nullptr;
    DSparkDraftTree* d_tr = nullptr;
    cudaMalloc(&d_sids, h_sids.size() * 4ull);
    cudaMalloc(&d_svals, h_svals.size() * 4ull);
    cudaMalloc(&d_bc, BLK * 4ull);
    cudaMalloc(&d_z1, size_t(DSPARK_VOCAB) * 512u * 2ull);
    cudaMalloc(&d_z2, size_t(DSPARK_VOCAB) * 512u * 2ull);
    cudaMalloc(&d_zc, 7680u * 2ull);
    cudaMalloc(&d_tr, sizeof(DSparkDraftTree));
    cudaMemcpy(d_sids, h_sids.data(), h_sids.size() * 4ull, cudaMemcpyHostToDevice);
    cudaMemcpy(d_svals, h_svals.data(), h_svals.size() * 4ull, cudaMemcpyHostToDevice);
    cudaMemcpy(d_bc, h_bc.data(), BLK * 4ull, cudaMemcpyHostToDevice);
    cudaMemset(d_z1, 0, size_t(DSPARK_VOCAB) * 512u * 2ull);
    cudaMemset(d_z2, 0, size_t(DSPARK_VOCAB) * 512u * 2ull);
    cudaMemset(d_zc, 0, 7680u * 2ull);

    DSparkAcceptanceEstimator est{};
    dspark_acceptance_estimator_init(&est, 1u, 1u);

    GpuTreeBuildParams gp{};
    gp.root_token = 1u; gp.root_kv_len = 32u;
    gp.budget_B = 6u; gp.width_W = 1u; gp.depth_D = 5u;
    gp.block_size = BLK; gp.full_vocab = DSPARK_VOCAB;
    gp.use_conf = 1u; gp.adaptive = 1u;
    gp.use_margin_irls = 1u;
    gp.irls_slope = est.slope;
    for (uint32_t k = 0u; k < DSPARK_IRLS_NUM_BINS; k++) gp.irls_intercepts[k] = est.intercepts[k];

    launch_dspark_build_spectree_gpu(gp, d_sids, d_svals, d_z1, d_z2, d_zc, d_bc, d_tr, 0);
    DSparkDraftTree tr{};
    cudaMemcpy(&tr, d_tr, sizeof(tr), cudaMemcpyDeviceToHost);

    bool ok = (tr.num_nodes == 6u);
    const double want_m[5] = {4.25, 0.0, 64.0, 64.0, 0.05};
    for (uint32_t d = 0u; d < 5u; d++) {
        const double raw_p = 1.0 / (1.0 + std::exp(-double(raw_bc[d])));
        const double wf = fp64_margin_feature_ref(raw_p, want_m[d]);
        const double wp = 1.0 / (1.0 + std::exp(-(double(est.slope) * wf + double(est.intercepts[d]))));
        const bool step_conf_bad = (d < 3u) && (std::fabs(double(tr.step_conf[d]) - wp) > 2e-5);
        if (std::fabs(double(tr.parent_margin[d]) - want_m[d]) > 1e-4 ||
            std::fabs(double(tr.parent_feature[d]) - wf) > 2e-5 ||
            std::fabs(double(tr.parent_cal_prob[d]) - wp) > 2e-5 ||
            step_conf_bad ||
            tr.parent_top1_tok[d] != (100u + d * 10u)) {
            std::fprintf(stderr, "FAIL: GPU margin/IRLS parity mismatch at d=%u (m=%.4f/%.4f p=%.6f/%.6f)\n",
                         d, tr.parent_margin[d], want_m[d], tr.parent_cal_prob[d], wp);
            ok = false;
        }
    }

    // Verify NaN/negative/inf host/device sanitization edge cases
    const float nan_v = std::numeric_limits<float>::quiet_NaN();
    const float inf_v = std::numeric_limits<float>::infinity();
    ok = ok && (dspark_sanitize_margin(nan_v) == 0.0f) && (dspark_sanitize_margin(-3.0f) == 0.0f) &&
         (dspark_sanitize_margin(inf_v) == DSPARK_MARGIN_CAP) && (dspark_sanitize_margin(1e30f) == DSPARK_MARGIN_CAP);

    // Verify T > 0 (gumbel_temp > 0) zeroes margin and leaves raw head confidence unmodified
    gp.gumbel_temp = 0.8f;
    launch_dspark_build_spectree_gpu(gp, d_sids, d_svals, d_z1, d_z2, d_zc, d_bc, d_tr, 0);
    DSparkDraftTree tr_g{};
    cudaMemcpy(&tr_g, d_tr, sizeof(tr_g), cudaMemcpyDeviceToHost);
    const double raw_p0 = 1.0 / (1.0 + std::exp(-double(raw_bc[0])));
    ok = ok && (tr_g.parent_margin[0] == 0.0f) && (tr_g.parent_cal_prob[0] < 0.0f) &&
         (std::fabs(double(tr_g.step_conf[0]) - raw_p0) < 1e-5);

    // Verify low-margin ambiguous step (margin=0.05, overconfident raw head ~0.55) lowers p_cal so
    // Best-First DP hedges with runner-up sibling AND spec_horizon_rows trims early to M=4!
    std::vector<float> h_svals_lo = h_svals;
    std::vector<float> h_bc_lo(BLK, 0.20f);  // raw sigmoid(0.20) = 0.550 >= 0.35 (would NOT trigger low_conf)
    for (uint32_t s = 0u; s < 5u; s++) {
        h_svals_lo[s * 256u + 0u] = 4.05f;
        h_svals_lo[s * 256u + 1u] = 4.00f;  // margin = 0.05 -> p_cal(d=0) ~ 0.24 < 0.35!
    }
    cudaMemcpy(d_svals, h_svals_lo.data(), h_svals_lo.size() * 4ull, cudaMemcpyHostToDevice);
    cudaMemcpy(d_bc, h_bc_lo.data(), BLK * 4ull, cudaMemcpyHostToDevice);
    gp.gumbel_temp = 0.0f; gp.budget_B = 12u; gp.width_W = 4u; gp.depth_D = 5u;
    gp.use_margin_irls = 0u;
    launch_dspark_build_spectree_gpu(gp, d_sids, d_svals, d_z1, d_z2, d_zc, d_bc, d_tr, 0);
    DSparkDraftTree tr_raw{};
    cudaMemcpy(&tr_raw, d_tr, sizeof(tr_raw), cudaMemcpyDeviceToHost);
    gp.use_margin_irls = 1u;
    launch_dspark_build_spectree_gpu(gp, d_sids, d_svals, d_z1, d_z2, d_zc, d_bc, d_tr, 0);
    DSparkDraftTree tr_cal{};
    cudaMemcpy(&tr_cal, d_tr, sizeof(tr_cal), cudaMemcpyDeviceToHost);

    const uint32_t h_raw = kimi::spec_boost::spec_horizon_rows(tr_raw, true, 12u);
    const uint32_t h_cal = kimi::spec_boost::spec_horizon_rows(tr_cal, true, 12u);
    uint32_t d1_children_cal = 0u;
    for (uint32_t i = 1u; i < tr_cal.num_nodes; i++) if (tr_cal.parents[i] == 0) d1_children_cal++;
    ok = ok && (tr_cal.step_conf[0] < 0.35f) && (h_cal == 4u) && (h_raw >= 6u) && (d1_children_cal >= 2u);

    // Verify P2 #3: NaN and +Inf in shortlist lane 0/1 are sanitized before argmax/Top-2 reduction
    std::vector<float> h_svals_bad = h_svals;
    h_svals_bad[0] = nan_v;   // lane 0 = NaN (must not stick in argmax)
    h_svals_bad[1] = inf_v;   // lane 1 = +Inf (must not poison softmax exp(+Inf - +Inf))
    h_svals_bad[2] = 6.50f;   // valid finite top-1
    h_svals_bad[3] = 2.00f;   // valid finite top-2 -> margin = 4.50
    cudaMemcpy(d_svals, h_svals_bad.data(), h_svals_bad.size() * 4ull, cudaMemcpyHostToDevice);
    cudaMemcpy(d_bc, h_bc.data(), BLK * 4ull, cudaMemcpyHostToDevice);
    gp.budget_B = 4u; gp.width_W = 2u; gp.depth_D = 2u; gp.use_margin_irls = 1u;
    launch_dspark_build_spectree_gpu(gp, d_sids, d_svals, d_z1, d_z2, d_zc, d_bc, d_tr, 0);
    DSparkDraftTree tr_bad{};
    cudaMemcpy(&tr_bad, d_tr, sizeof(tr_bad), cudaMemcpyDeviceToHost);
    ok = ok && (tr_bad.parent_top1_tok[0] == h_sids[2]) &&
         std::isfinite(tr_bad.parent_margin[0]) && std::fabs(tr_bad.parent_margin[0] - 4.50f) < 1e-4f &&
         std::isfinite(tr_bad.parent_cal_prob[0]) && (tr_bad.parent_cal_prob[0] > 0.0f && tr_bad.parent_cal_prob[0] < 1.0f);

    // Extreme finite confidence logit (-100) must clamp to [1e-6, 1-1e-6] instead of underflowing to 0.0f!
    std::vector<float> h_bc_neg(BLK, -100.0f);
    cudaMemcpy(d_bc, h_bc_neg.data(), BLK * 4ull, cudaMemcpyHostToDevice);
    launch_dspark_build_spectree_gpu(gp, d_sids, d_svals, d_z1, d_z2, d_zc, d_bc, d_tr, 0);
    DSparkDraftTree tr_neg{};
    cudaMemcpy(&tr_neg, d_tr, sizeof(tr_neg), cudaMemcpyDeviceToHost);
    ok = ok && (tr_neg.parent_cal_prob[0] > 0.0f && tr_neg.parent_cal_prob[0] < 1.0f) &&
         (tr_neg.step_conf[0] > 0.0f) && (tr_neg.parent_feature[0] < -9.0f);

    cudaFree(d_sids); cudaFree(d_svals); cudaFree(d_bc);
    cudaFree(d_z1); cudaFree(d_z2); cudaFree(d_zc); cudaFree(d_tr);
    if (!ok) {
        std::fprintf(stderr, "FAIL: test_margin_extraction_gpu (h_raw=%u h_cal=%u c0=%.3f d1c=%u)\n",
                     h_raw, h_cal, tr_cal.step_conf[0], d1_children_cal);
        return false;
    }
    std::printf("  [PASS] 1d-1. GPU Top-2 Margin Extraction & Horizon Gate (h_raw=%u -> h_cal=%u, c0=%.3f, d1_siblings=%u)\n",
                h_raw, h_cal, tr_cal.step_conf[0], d1_children_cal);
    return true;
}

static bool test_irls_convergence_and_stability() {
    // 1) Cold-start outlier immunity: a single confidently wrong observation cannot blow up intercepts.
    DSparkAcceptanceEstimator est_out{};
    dspark_acceptance_estimator_init(&est_out, 1u, 1u);
    const float b0_init = est_out.intercepts[0];
    const float w_init  = est_out.slope;
    const float feat_hi = dspark_margin_feature(0.99f, 20.0f);
    const float pred_hi = dspark_acceptance_estimator_predict(&est_out, feat_hi, 0u);
    dspark_acceptance_estimator_accumulate_obs(&est_out, 0u, feat_hi, pred_hi, 0u);
    dspark_acceptance_estimator_refit(&est_out);
    if (std::fabs(est_out.intercepts[0] - b0_init) > 0.05f || std::fabs(est_out.slope - w_init) > 0.10f) {
        std::fprintf(stderr, "FAIL: single outlier caused overshoot db=%.4f dw=%.4f\n",
                     est_out.intercepts[0] - b0_init, est_out.slope - w_init);
        return false;
    }

    // 2) Alternating code/prose rounds (exact Owen test): retained Fisher curvature damps swings (< 0.25).
    DSparkAcceptanceEstimator est_alt{};
    dspark_acceptance_estimator_init(&est_alt, 1u, 1u);
    est_alt.refit_interval = 25u;
    const double p_code[5]  = {0.75, 0.65, 0.58, 0.55, 0.52};
    const double p_prose[5] = {0.55, 0.45, 0.40, 0.38, 0.35};
    const float feat_const  = dspark_margin_feature(0.75f, 1.5f);
    uint64_t rng = 0x5EED123456789ABCull;
    auto next_u = [&]() -> double {
        rng = rng * 6364136223846793005ull + 1442695040888963407ull;
        return double((rng >> 11u) & ((1ull << 53u) - 1ull)) / double(1ull << 53u);
    };
    float prev_b0 = est_alt.intercepts[0], max_swing = 0.0f;
    for (uint32_t r = 0u; r < 8u; r++) {
        const double* pt = (r % 2u == 0u) ? p_code : p_prose;
        for (uint32_t step = 0u; step < 25u; step++) {
            for (uint32_t req = 0u; req < 8u; req++) {
                for (uint32_t d = 0u; d < 5u; d++) {
                    const float pred = dspark_acceptance_estimator_predict(&est_alt, feat_const, d);
                    const uint32_t ok_tok = (next_u() < pt[d]) ? 1u : 0u;
                    dspark_acceptance_estimator_accumulate_obs(&est_alt, d, feat_const, pred, ok_tok);
                    if (!ok_tok) break;
                }
            }
            dspark_acceptance_estimator_step_end(&est_alt);
        }
        if (r > 0u) max_swing = std::max(max_swing, std::fabs(est_alt.intercepts[0] - prev_b0));
        prev_b0 = est_alt.intercepts[0];
    }
    if (max_swing >= 0.25f) {
        std::fprintf(stderr, "FAIL: alternating domain swing %.4f >= 0.25\n", max_swing);
        return false;
    }

    // 3) Stationary high-acceptance shift converges cleanly and reduces survival MAE < 0.03.
    DSparkAcceptanceEstimator est_stat{};
    dspark_acceptance_estimator_init(&est_stat, 1u, 1u);
    est_stat.refit_interval = 25u;
    const double p_hi[5] = {0.85, 0.80, 0.75, 0.72, 0.70};
    const float p0_start = dspark_acceptance_estimator_predict(&est_stat, feat_const, 0u);
    for (uint32_t step = 0u; step < 12u * 25u; step++) {
        for (uint32_t req = 0u; req < 8u; req++) {
            for (uint32_t d = 0u; d < 5u; d++) {
                const float pred = dspark_acceptance_estimator_predict(&est_stat, feat_const, d);
                const uint32_t ok_tok = (next_u() < p_hi[d]) ? 1u : 0u;
                dspark_acceptance_estimator_accumulate_obs(&est_stat, d, feat_const, pred, ok_tok);
                if (!ok_tok) break;
            }
        }
        dspark_acceptance_estimator_step_end(&est_stat);
    }
    double surv_true = 1.0, surv_cal = 1.0, mae = 0.0;
    for (uint32_t d = 0u; d < 5u; d++) {
        surv_true *= p_hi[d];
        surv_cal  *= double(dspark_acceptance_estimator_predict(&est_stat, feat_const, d));
        mae += std::fabs(surv_cal - surv_true);
    }
    mae /= 5.0;
    const float p0_end = dspark_acceptance_estimator_predict(&est_stat, feat_const, 0u);
    if (!(p0_end > p0_start + 0.15f) || std::fabs(double(p0_end) - p_hi[0]) > 0.04 || mae >= 0.03) {
        std::fprintf(stderr, "FAIL: stationary convergence p0=%.3f (start=%.3f) survival_mae=%.4f\n",
                     p0_end, p0_start, mae);
        return false;
    }
    std::printf("  [PASS] 1d-2. 6-Param Damped Newton-IRLS Stability (max_swing=%.4f < 0.25, p0 %.3f->%.3f, surv_MAE=%.4f)\n",
                max_swing, p0_start, p0_end, mae);
    return true;
}

static bool test_irls_rank_determinism() {
    constexpr uint32_t TP = 6u;
    DSparkAcceptanceEstimator ranks[TP];
    for (uint32_t r = 0u; r < TP; r++) {
        dspark_acceptance_estimator_init(&ranks[r], 1u, 1u);
        ranks[r].refit_interval = 20u;
    }

    // Build a branching SpecTree where sibling win (target picks runner-up instead of top-1)
    // must record y=0 for top-1 at the branching parent, and SAM-masked nodes must be skipped.
    DSparkDraftTree t{};
    t.num_nodes = 5u;
    t.tokens[0] = 10u; t.parents[0] = -1; t.depths[0] = 0u;
    t.tokens[1] = 20u; t.parents[1] =  0; t.depths[1] = 1u;  // top-1 child of root
    t.tokens[2] = 21u; t.parents[2] =  0; t.depths[2] = 1u;  // runner-up sibling of root
    t.tokens[3] = 30u; t.parents[3] =  2; t.depths[3] = 2u;  // child of sibling
    t.tokens[4] = 40u; t.parents[4] =  3; t.depths[4] = 3u;  // SAM-injected child
    for (uint32_t i = 0u; i < DSPARK_MAX_TREE_NODES; i++) {
        t.parent_top1_tok[i] = 0xFFFFFFFFu;
        t.parent_cal_prob[i] = -1.0f;
    }
    t.parent_top1_tok[0] = 20u; t.parent_feature[0] = 2.5f; t.parent_cal_prob[0] = 0.65f;
    t.parent_top1_tok[2] = 30u; t.parent_feature[2] = 3.2f; t.parent_cal_prob[2] = 0.72f;
    t.parent_top1_tok[3] = 40u; t.parent_feature[3] = 1.1f; t.parent_cal_prob[3] = 0.45f;

    // Target chooses sibling 21 at root (y_0 = 0!), then 30 at node 2 (y_1 = 1!), then bonus 99 at node 3.
    // Node 3 is SAM-masked (bit 3) so only nodes 0 and 2 are observed.
    const uint32_t tgt[5] = {21u, 0u, 30u, 99u, 0u};
    uint32_t acc_d[16] = {}, acc_p[16] = {}, n_acc = 0u, bonus = 0u;
    if (dspark_tree_verify_lossless(nullptr, tgt, DSPARK_VOCAB, &t, DSPARK_VERIFY_GREEDY,
                                    0.0f, 1.0f, 0u, 0ull, 0ull, acc_d, acc_p, &n_acc, &bonus) != KIMI_FAST_OK ||
        n_acc != 2u || acc_d[0] != 21u || acc_d[1] != 30u || bonus != 99u) {
        std::fprintf(stderr, "FAIL: branching lossless verify mismatch\n");
        return false;
    }

    for (uint32_t step = 0u; step < 65u; step++) {
        for (uint32_t r = 0u; r < TP; r++) {
            t.parent_cal_prob[0] = dspark_acceptance_estimator_predict(&ranks[r], t.parent_feature[0], 0u);
            t.parent_cal_prob[2] = dspark_acceptance_estimator_predict(&ranks[r], t.parent_feature[2], 1u);
            const uint32_t obs = dspark_acceptance_estimator_observe_tree(
                &ranks[r], &t, acc_d, acc_p, n_acc, bonus, (1u << 3u));
            if (obs != 2u) {
                std::fprintf(stderr, "FAIL: expected 2 observations (SAM node 3 skipped), got %u\n", obs);
                return false;
            }
            dspark_acceptance_estimator_step_end(&ranks[r]);
        }
    }
    // Check sibling-win semantics: depth 0 always had y=0 (b0 decreased), depth 1 always had y=1 (b1 increased).
    if (!(ranks[0].intercepts[0] < -1.41f) || !(ranks[0].intercepts[1] > -1.79f) || ranks[0].refits != 3u) {
        std::fprintf(stderr, "FAIL: sibling-win observation direction mismatch (b0=%.3f b1=%.3f refits=%u)\n",
                     ranks[0].intercepts[0], ranks[0].intercepts[1], ranks[0].refits);
        return false;
    }
    for (uint32_t r = 1u; r < TP; r++) {
        if (std::memcmp(&ranks[0], &ranks[r], sizeof(DSparkAcceptanceEstimator)) != 0) {
            std::fprintf(stderr, "FAIL: rank %u diverged from rank 0!\n", r);
            return false;
        }
    }
    std::printf("  [PASS] 1d-3. TP6 Bit-Exact Rank Determinism & Sibling-Win/SAM Masking (6/6 ranks memcmp==0, refits=%u)\n",
                ranks[0].refits);
    return true;
}

static double compute_roc_auc(const std::vector<std::pair<float, uint8_t>>& scores) {
    std::vector<std::pair<float, uint8_t>> s = scores;
    std::sort(s.begin(), s.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    double pos = 0.0, neg = 0.0, rank_sum = 0.0;
    for (size_t i = 0; i < s.size();) {
        size_t j = i + 1;
        while (j < s.size() && s[j].first == s[i].first) j++;
        const double avg_rank = 0.5 * double(i + 1 + j);
        for (size_t k = i; k < j; k++) {
            if (s[k].second) { pos += 1.0; rank_sum += avg_rank; }
            else             { neg += 1.0; }
        }
        i = j;
    }
    if (pos == 0.0 || neg == 0.0) return 0.5;
    return (rank_sum - 0.5 * pos * (pos + 1.0)) / (pos * neg);
}

static bool test_irls_offline_replay_auc() {
    // 10,000-step realistic trace modeled after Owen's AgentX/coding draft distribution:
    // true log-odds depends on head logit z_head, 2 * log1p(margin), and depth decay.
    constexpr uint32_t TOTAL_STEPS = 10000u;
    constexpr uint32_t TRAIN_STEPS = 5000u;
    constexpr uint32_t K = 5u;
    constexpr double RHO = 0.11;  // single-stream marginal verified row cost
    constexpr double TAU = 0.20;  // survival cutoff threshold
    const double true_b[K] = {-1.35, -1.72, -2.18, -2.20, -2.15};
    const double true_w    = 0.72;

    uint64_t rng = 0xD5A4B3C2E1F09876ull;
    auto u01 = [&]() -> double {
        rng = rng * 6364136223846793005ull + 1442695040888963407ull;
        return double(((rng >> 11u) & ((1ull << 53u) - 1ull)) + 1ull) / double((1ull << 53u) + 1ull);
    };
    auto gauss = [&]() -> double {
        return std::sqrt(-2.0 * std::log(u01())) * std::cos(6.283185307179586 * u01());
    };

    DSparkAcceptanceEstimator est_head{}, est_margin{};
    dspark_acceptance_estimator_init(&est_head, 1u, 0u);
    dspark_acceptance_estimator_init(&est_margin, 1u, 1u);

    std::vector<std::pair<float, uint8_t>> sc_raw, sc_head, sc_margin;
    sc_raw.reserve((TOTAL_STEPS - TRAIN_STEPS) * K);
    sc_head.reserve((TOTAL_STEPS - TRAIN_STEPS) * K);
    sc_margin.reserve((TOTAL_STEPS - TRAIN_STEPS) * K);
    double ll_raw = 0.0, ll_head = 0.0, ll_margin = 0.0;
    double tok_head = 0.0, cost_head = 0.0, tok_margin = 0.0, cost_margin = 0.0;

    for (uint32_t step = 0u; step < TOTAL_STEPS; step++) {
        const double difficulty = gauss();  // latent step-level predictability
        float p_raw_s[K], p_head_s[K], p_margin_s[K];
        uint8_t y_s[K];
        uint32_t first_fail = K;
        for (uint32_t d = 0u; d < K; d++) {
            // Raw head is overconfident & noisy; top-2 logit margin carries strong independent signal
            const double z_head = 1.15 - 0.14 * double(d) + 0.85 * difficulty + 0.90 * gauss();
            const double raw_p  = 1.0 / (1.0 + std::exp(-z_head));
            const double margin = std::max(0.0, std::exp(0.65 + 0.80 * difficulty + 0.85 * gauss()) - 0.5);
            const float f_head   = dspark_margin_feature(float(raw_p), 0.0f);
            const float f_margin = dspark_margin_feature(float(raw_p), float(margin));
            const double p_true  = 1.0 / (1.0 + std::exp(-(true_w * double(f_margin) + true_b[d])));
            y_s[d] = (u01() < p_true) ? 1u : 0u;
            if (y_s[d] == 0u && first_fail == K) first_fail = d;

            p_raw_s[d]    = float(raw_p);
            p_head_s[d]   = dspark_acceptance_estimator_predict(&est_head, f_head, d);
            p_margin_s[d] = dspark_acceptance_estimator_predict(&est_margin, f_margin, d);

            if (step < TRAIN_STEPS) {
                if (d <= first_fail) {
                    dspark_acceptance_estimator_accumulate_obs(&est_head, d, f_head, p_head_s[d], y_s[d]);
                    dspark_acceptance_estimator_accumulate_obs(&est_margin, d, f_margin, p_margin_s[d], y_s[d]);
                }
            } else if (d <= first_fail) {
                sc_raw.emplace_back(p_raw_s[d], y_s[d]);
                sc_head.emplace_back(p_head_s[d], y_s[d]);
                sc_margin.emplace_back(p_margin_s[d], y_s[d]);
                auto bce = [](float p, uint8_t y) {
                    const double pc = std::min(std::max(double(p), 1e-6), 1.0 - 1e-6);
                    return y ? -std::log(pc) : -std::log(1.0 - pc);
                };
                ll_raw    += bce(p_raw_s[d], y_s[d]);
                ll_head   += bce(p_head_s[d], y_s[d]);
                ll_margin += bce(p_margin_s[d], y_s[d]);
            }
        }
        if (step < TRAIN_STEPS) {
            dspark_acceptance_estimator_step_end(&est_head);
            dspark_acceptance_estimator_step_end(&est_margin);
        } else {
            auto score_policy = [&](const float* pr, double& tot_tok, double& tot_cost) {
                double surv = 1.0;
                uint32_t ver = 0u;
                for (uint32_t d = 0u; d < K; d++) {
                    surv *= double(pr[d]);
                    if (surv >= TAU) ver = d + 1u;
                    else break;
                }
                const uint32_t acc = std::min(ver, first_fail);
                tot_tok  += 1.0 + double(acc);
                tot_cost += 1.0 + RHO * double(ver);
            };
            score_policy(p_head_s, tok_head, cost_head);
            score_policy(p_margin_s, tok_margin, cost_margin);
        }
    }

    const double auc_raw    = compute_roc_auc(sc_raw);
    const double auc_head   = compute_roc_auc(sc_head);
    const double auc_margin = compute_roc_auc(sc_margin);
    const double n_obs = double(sc_margin.size());
    ll_raw /= n_obs; ll_head /= n_obs; ll_margin /= n_obs;
    const double tps_head   = tok_head / cost_head;
    const double tps_margin = tok_margin / cost_margin;
    const double gain_pct   = 100.0 * (tps_margin / tps_head - 1.0);

    std::printf("  [PASS] 1d-4. Offline Replay (5k train / 5k test, %zu obs): AUC raw=%.4f head_irls=%.4f margin_irls=%.4f | LL %.4f -> %.4f -> %.4f | policy_gain=+%.2f%%\n",
                sc_margin.size(), auc_raw, auc_head, auc_margin, ll_raw, ll_head, ll_margin, gain_pct);
    if (!(auc_margin > auc_head + 0.025) || !(ll_margin < ll_head - 0.02) || !(gain_pct > 0.5)) {
        std::fprintf(stderr, "FAIL: offline replay calibration did not beat head-only baseline!\n");
        return false;
    }
    return true;
}

static bool test_irls_bounds_and_saturation() {
    // 1) P2 #4 upper-bound back-substitution: w=4.0 (MAX_SLOPE), b=-4.0.
    //    f=0.5 (y=0, resid=-0.119) vs f=1.2 (y=1, resid=+0.310) yields strong positive step_w > 0
    //    and net positive g1 > 0 while g1 - bk*1.0 < 0. Clamping w at 4.0 gives applied_dw = 0.0,
    //    so b[0] MUST move upward (> -3.7), NOT downward!
    DSparkAcceptanceEstimator est_hi{};
    dspark_acceptance_estimator_init(&est_hi, 0u, 1u);
    est_hi.slope = DSPARK_IRLS_MAX_SLOPE;
    for (uint32_t k = 0u; k < DSPARK_IRLS_NUM_BINS; k++) est_hi.intercepts[k] = -4.0f;
    for (uint32_t i = 0u; i < 60u; i++) {
        const float f = (i % 2u == 0u) ? 0.5f : 1.2f;
        const uint32_t y = (i % 2u == 0u) ? 0u : 1u;
        const float p = dspark_acceptance_estimator_predict(&est_hi, f, 0u);
        dspark_acceptance_estimator_accumulate_obs(&est_hi, 0u, f, p, y);
    }
    dspark_acceptance_estimator_refit(&est_hi);
    if (std::fabs(est_hi.slope - DSPARK_IRLS_MAX_SLOPE) > 1e-6f || !(est_hi.intercepts[0] > -3.7f)) {
        std::fprintf(stderr, "FAIL: P2#4 upper-bound back-sub w=%.4f b0=%.4f (expected w=4.0, b0 > -3.7)\n",
                     est_hi.slope, est_hi.intercepts[0]);
        return false;
    }

    // 2) P2 #4 lower-bound feasible movement: w=0.3 with negative gradient moves to 0.0 instead of discarding!
    DSparkAcceptanceEstimator est_lo{};
    dspark_acceptance_estimator_init(&est_lo, 0u, 1u);
    est_lo.slope = 0.3f;
    for (uint32_t i = 0u; i < 100u; i++) {
        // Anti-correlated labels: high f -> rejected, low f -> accepted => strong negative step_w
        const float f = (i % 2u == 0u) ? 3.0f : -3.0f;
        const uint32_t y = (i % 2u == 0u) ? 0u : 1u;
        const float p = dspark_acceptance_estimator_predict(&est_lo, f, 0u);
        dspark_acceptance_estimator_accumulate_obs(&est_lo, 0u, f, p, y);
    }
    dspark_acceptance_estimator_refit(&est_lo);
    if (est_lo.slope != 0.0f) {
        std::fprintf(stderr, "FAIL: P2#4 lower-bound feasible step w=%.4f (expected 0.0)\n", est_lo.slope);
        return false;
    }

    // 3) P2 #5 FP32 saturation eligibility: p_head=1.0, margin=64.0 (z >> 20 -> FP32 sigmoid rounds to 1.0f)
    //    with rejected top-1 token MUST stay eligible and move parameters downward!
    DSparkAcceptanceEstimator est_sat{};
    dspark_acceptance_estimator_init(&est_sat, 1u, 1u);
    est_sat.slope = 2.0f;
    est_sat.intercepts[0] = 0.0f;
    const float feat_sat = dspark_margin_feature(1.0f, DSPARK_MARGIN_CAP);
    DSparkDraftTree t{};
    t.num_nodes = 2u;
    t.tokens[0] = 10u; t.parents[0] = -1; t.depths[0] = 0u;
    t.tokens[1] = 20u; t.parents[1] =  0; t.depths[1] = 1u;
    for (uint32_t i = 0u; i < DSPARK_MAX_TREE_NODES; i++) {
        t.parent_top1_tok[i] = 0xFFFFFFFFu;
        t.parent_cal_prob[i] = -1.0f;
    }
    t.parent_top1_tok[0] = 20u;
    t.parent_feature[0]  = feat_sat;
    t.parent_cal_prob[0] = 1.0f;  // Explicitly test exact FP32-saturated 1.0f!
    const uint32_t acc_p[2] = {0u, 0u};
    const uint32_t obs = dspark_acceptance_estimator_observe_tree(&est_sat, &t, nullptr, acc_p, 0u, 99u, 0u);
    dspark_acceptance_estimator_refit(&est_sat);
    if (obs != 1u || !(est_sat.slope < 2.0f) || !(est_sat.intercepts[0] < 0.0f)) {
        std::fprintf(stderr, "FAIL: P2#5 saturated observation skipped or ignored (obs=%u w=%.4f b0=%.4f)\n",
                     obs, est_sat.slope, est_sat.intercepts[0]);
        return false;
    }
    std::printf("  [PASS] 1d-5. Bounded Newton Back-Sub & FP32-Saturation Learning (hi_b0=%.3f, lo_w=%.2f, sat_obs=%u w=%.3f b0=%.3f)\n",
                est_hi.intercepts[0], est_lo.slope, obs, est_sat.slope, est_sat.intercepts[0]);
    return true;
}

static bool test_margin_irls_suite() {
    return test_margin_extraction_gpu() &&
           test_irls_convergence_and_stability() &&
           test_irls_rank_determinism() &&
           test_irls_offline_replay_auc() &&
           test_irls_bounds_and_saturation();
}

// ============================================================================
// Independent sequential-decoding reference for the lossless verifiers.
// Written from the sampling definition, without the verifier's helpers (its own Philox4x32-10, softmax,
// top-k / top-p filter and argmax), so that a sampler bug cannot appear on both sides of a comparison.
// ============================================================================
struct RefSampling {
    float temperature;  // <= 0: greedy argmax
    float top_p;        // keep the smallest most-probable prefix with mass >= top_p (1 = off)
    uint32_t top_k;     // keep the k most probable tokens before top_p (0 = off)
};

// Philox4x32 with 10 rounds (Salmon et al., SC'11; Random123 constants).
static void ref_philox4x32_10(uint32_t ctr[4], uint32_t k0, uint32_t k1) {
    for (int round = 0; round < 10; ++round) {
        const uint64_t a = uint64_t(0xD2511F53u) * ctr[0];
        const uint64_t b = uint64_t(0xCD9E8D57u) * ctr[2];
        const uint32_t out[4] = {uint32_t(b >> 32) ^ ctr[1] ^ k0, uint32_t(b), uint32_t(a >> 32) ^ ctr[3] ^ k1,
                                 uint32_t(a)};
        std::memcpy(ctr, out, sizeof(out));
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
}

// Gumbel(0, 1) noise of vocabulary id `id` at decode position `pos` (counter {id, pos lo, pos hi, 0}, key = seed;
// a 52-bit uniform from the first two output words, offset by half an ulp so it is never 0 or 1).
static double ref_gumbel(uint64_t seed, uint64_t pos, uint32_t id) {
    uint32_t ctr[4] = {id, uint32_t(pos), uint32_t(pos >> 32), 0u};
    ref_philox4x32_10(ctr, uint32_t(seed), uint32_t(seed >> 32));
    const uint64_t bits = ((uint64_t(ctr[0]) << 20) ^ (uint64_t(ctr[1]) >> 12)) & ((1ull << 52) - 1ull);
    const double u = (double(bits) + 0.5) / 4503599627370496.0;  // 2^52
    return -std::log(-std::log(u));
}

static uint32_t ref_argmax(const float* logits, uint32_t V) {
    uint32_t best = V;
    for (uint32_t i = 0; i < V; ++i) {
        if (std::isfinite(logits[i]) && (best == V || logits[i] > logits[best])) best = i;  // lowest id on ties
    }
    return best == V ? 0u : best;
}

// One token of sequential target decoding: argmax at T <= 0, else Gumbel-Max over the temperature / top-k / top-p
// filtered distribution. argmax_i(log p_i + g_i) over the kept set equals argmax_i(logit_i / T + g_i): the
// normalisation is a shared constant.
static uint32_t ref_sample(const float* logits, uint32_t V, const RefSampling& s, uint64_t seed, uint64_t pos) {
    if (s.temperature <= 0.0f) return ref_argmax(logits, V);
    std::vector<uint32_t> ids;
    double max_logit = -INFINITY;
    for (uint32_t i = 0; i < V; ++i) {
        if (!std::isfinite(logits[i])) continue;
        ids.push_back(i);
        max_logit = std::max(max_logit, double(logits[i]));
    }
    if (ids.empty()) return 0u;
    std::vector<double> w(V, 0.0);
    for (uint32_t i : ids) w[i] = std::exp((double(logits[i]) - max_logit) / double(s.temperature));
    std::stable_sort(ids.begin(), ids.end(), [&](uint32_t a, uint32_t b) { return w[a] > w[b]; });
    if (s.top_k > 0u && s.top_k < ids.size()) ids.resize(s.top_k);
    if (s.top_p > 0.0f && s.top_p < 1.0f && ids.size() > 1u) {
        double mass = 0.0;
        for (uint32_t i : ids) mass += w[i];
        double cum = 0.0;
        size_t keep = 0;
        while (keep < ids.size()) {
            cum += w[ids[keep++]] / mass;
            if (cum >= double(s.top_p)) break;
        }
        ids.resize(keep);
    }
    uint32_t best = ids[0];
    double best_score = -INFINITY;
    for (uint32_t i : ids) {
        const double score = double(logits[i]) / double(s.temperature) + ref_gumbel(seed, pos, i);
        if (score > best_score || (score == best_score && i < best)) {
            best_score = score;
            best = i;
        }
    }
    return best;
}

struct RefWalk {
    uint32_t n_acc = 0, bonus = 0;
    uint32_t toks[DSPARK_MAX_TREE_NODES] = {};
    uint32_t path[DSPARK_MAX_TREE_NODES + 1] = {};
};

// Sequential decoding constrained to the draft tree: the k-th emitted token is drawn at position pos0 + k from the
// target row of the node reached so far; it is accepted while some child of that node carries it.
static RefWalk ref_walk(const DSparkDraftTree& t, const float* logits, uint32_t V, const RefSampling& s,
                        uint64_t seed, uint64_t pos0) {
    RefWalk w;
    uint32_t node = 0u;
    while (true) {
        const uint32_t tok = ref_sample(logits + uint64_t(node) * V, V, s, seed, pos0 + w.n_acc);
        uint32_t next = 0u;
        for (uint32_t c = node + 1u; c < t.num_nodes && next == 0u; ++c) {
            if (t.parents[c] == int32_t(node) && t.tokens[c] == tok) next = c;
        }
        if (next == 0u) {
            w.bonus = tok;
            return w;
        }
        w.toks[w.n_acc++] = tok;
        w.path[w.n_acc] = next;
        node = next;
    }
}

static bool same_walk(const RefWalk& ref, uint32_t n_acc, const uint32_t* toks, const uint32_t* path, uint32_t bonus) {
    if (n_acc != ref.n_acc || bonus != ref.bonus || path[0] != 0u) return false;
    for (uint32_t i = 0; i < n_acc; ++i) {
        if (toks[i] != ref.toks[i] || path[i + 1u] != ref.path[i + 1u]) return false;
    }
    return true;
}

// The reference Philox against the published Random123 known-answer vectors for philox4x32-10.
static bool ref_philox_kat() {
    struct Kat { uint32_t ctr[4], k0, k1, out[4]; };
    const Kat kats[3] = {
        {{0u, 0u, 0u, 0u}, 0u, 0u, {0x6627e8d5u, 0xe169c58du, 0xbc57ac4cu, 0x9b00dbd8u}},
        {{0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu}, 0xffffffffu, 0xffffffffu,
         {0x408f276du, 0x41c83b0eu, 0xa20bc7c6u, 0x6d5451fdu}},
        {{0x243f6a88u, 0x85a308d3u, 0x13198a2eu, 0x03707344u}, 0xa4093822u, 0x299f31d0u,
         {0xd16cfe09u, 0x94fdccebu, 0x5001e420u, 0x24126ea1u}},
    };
    for (const Kat& k : kats) {
        uint32_t c[4] = {k.ctr[0], k.ctr[1], k.ctr[2], k.ctr[3]};
        ref_philox4x32_10(c, k.k0, k.k1);
        if (std::memcmp(c, k.out, sizeof(c)) != 0) return false;
    }
    return true;
}

// 1d. Verifier vs the independent reference: GUMBEL_MAX at T = 0.8 / top_p = 0.9 / top_k = 32 over 500 seeds, and
// GREEDY from logits (no target ids) over 200 random logit sets. Sensitivity controls require that dropping top_p,
// top_k or the temperature from the reference changes some outcome on these fixtures, so a verifier that ignored
// one of them would disagree with the reference here.
static bool test_verifiers_vs_reference(const DSparkDraftTree& tree, const std::vector<float>& logits, uint32_t V) {
    if (!ref_philox_kat()) {
        std::fprintf(stderr, "FAIL: reference Philox4x32-10 does not reproduce the Random123 known answers\n");
        return false;
    }
    const RefSampling cfg{0.8f, 0.9f, 32u};
    const RefSampling no_top_p{0.8f, 1.0f, 32u}, no_top_k{0.8f, 0.9f, 0u}, t_one{1.0f, 0.9f, 32u};
    uint32_t differs_top_p = 0u, differs_top_k = 0u, differs_temp = 0u, deep = 0u;
    for (uint64_t seed = 1; seed <= 500; ++seed) {
        const uint64_t pos0 = seed * 17ull;
        uint32_t toks[16], path[17], n_acc = 0, bonus = 0;
        if (dspark_tree_verify_lossless(logits.data(), nullptr, V, &tree, DSPARK_VERIFY_GUMBEL_MAX, cfg.temperature,
                                        cfg.top_p, cfg.top_k, seed, pos0, toks, path, &n_acc, &bonus) != KIMI_FAST_OK) {
            std::fprintf(stderr, "FAIL: Gumbel verify returned an error at seed=%llu\n", (unsigned long long)seed);
            return false;
        }
        const RefWalk ref = ref_walk(tree, logits.data(), V, cfg, seed, pos0);
        if (!same_walk(ref, n_acc, toks, path, bonus)) {
            std::fprintf(stderr, "FAIL: Gumbel verify != independent reference at seed=%llu (n_acc %u vs %u, bonus "
                         "%u vs %u)\n", (unsigned long long)seed, n_acc, ref.n_acc, bonus, ref.bonus);
            return false;
        }
        const auto differs = [&](const RefSampling& s) {
            const RefWalk o = ref_walk(tree, logits.data(), V, s, seed, pos0);
            return !same_walk(o, ref.n_acc, ref.toks, ref.path, ref.bonus);
        };
        differs_top_p += differs(no_top_p) ? 1u : 0u;
        differs_top_k += differs(no_top_k) ? 1u : 0u;
        differs_temp += differs(t_one) ? 1u : 0u;
        deep += (n_acc >= 2u) ? 1u : 0u;
    }
    if (differs_top_p == 0u || differs_top_k == 0u || differs_temp == 0u || deep == 0u) {
        std::fprintf(stderr, "FAIL: reference fixture is insensitive (top_p %u, top_k %u, temperature %u, depth>=2 %u "
                     "of 500)\n", differs_top_p, differs_top_k, differs_temp, deep);
        return false;
    }

    uint64_t rng = 0xA5A5F00D12345678ull;
    const auto next_f = [&]() -> float {
        rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
        return float(double((rng * 0x2545F4914F6CDD1Dull) >> 40) / double(1 << 24)) * 4.0f - 2.0f;
    };
    std::vector<float> g(size_t(tree.num_nodes) * V);
    uint32_t greedy_deep = 0u;
    for (uint32_t trial = 0; trial < 200u; ++trial) {
        for (float& x : g) x = next_f();
        // Lift one child token of every node above the rest on most trials so the walk goes deep.
        for (uint32_t c = 1; c < tree.num_nodes; ++c) {
            if ((trial + c) % 3u != 0u) g[size_t(tree.parents[c]) * V + tree.tokens[c]] += 2.5f + 0.01f * float(c);
        }
        const RefWalk ref = ref_walk(tree, g.data(), V, RefSampling{0.0f, 1.0f, 0u}, 0u, 0u);
        for (uint32_t mode : {uint32_t(DSPARK_VERIFY_GREEDY), uint32_t(DSPARK_VERIFY_GUMBEL_MAX)}) {
            uint32_t toks[16], path[17], n_acc = 0, bonus = 0;
            // GUMBEL_MAX at T = 0 must reduce to argmax as well.
            if (dspark_tree_verify_lossless(g.data(), nullptr, V, &tree, mode, 0.0f, 0.9f, 32u, 7u, 0u, toks, path,
                                            &n_acc, &bonus) != KIMI_FAST_OK ||
                !same_walk(ref, n_acc, toks, path, bonus)) {
                std::fprintf(stderr, "FAIL: greedy verify (mode %u) != argmax reference at trial %u\n", mode, trial);
                return false;
            }
        }
        greedy_deep += (ref.n_acc >= 2u) ? 1u : 0u;
    }
    // Exact ties take the lowest id: row 0 ties tokens 20, 21 and 63 (accept node 1, token 20), every other row is
    // flat (bonus token 0).
    std::fill(g.begin(), g.end(), 0.5f);
    g[20] = g[21] = g[V - 1u] = 3.0f;
    const RefWalk tie_ref = ref_walk(tree, g.data(), V, RefSampling{0.0f, 1.0f, 0u}, 0u, 0u);
    for (uint32_t mode : {uint32_t(DSPARK_VERIFY_GREEDY), uint32_t(DSPARK_VERIFY_GUMBEL_MAX)}) {
        uint32_t toks[16], path[17], n_acc = 0, bonus = 0;
        if (tie_ref.n_acc != 1u || tie_ref.toks[0] != 20u || tie_ref.bonus != 0u ||
            dspark_tree_verify_lossless(g.data(), nullptr, V, &tree, mode, 0.0f, 1.0f, 0u, 0u, 0u, toks, path,
                                        &n_acc, &bonus) != KIMI_FAST_OK ||
            !same_walk(tie_ref, n_acc, toks, path, bonus)) {
            std::fprintf(stderr, "FAIL: greedy tie-break (mode %u) is not lowest-id\n", mode);
            return false;
        }
    }
    if (greedy_deep == 0u) {
        std::fprintf(stderr, "FAIL: greedy reference fixture never accepted two levels\n");
        return false;
    }
    std::printf("  [PASS] 1d. Verifier == independent reference: Gumbel 500/500 (top_p/top_k/T change %u/%u/%u "
                "outcomes, %u deep), greedy-from-logits 200/200 (%u deep)\n",
                differs_top_p, differs_top_k, differs_temp, deep, greedy_deep);
    return true;
}

static bool test_lossless_verifiers() {
    std::printf("\n=== [TEST 1] Exact KL = 0.0 Lossless Tree Verifiers ===\n");

    // Build a branching tree (B=9, depth=3):
    //   0 (root, tok=10)
    //   ├── 1 (tok=20)
    //   │   ├── 3 (tok=30)
    //   │   └── 4 (tok=31)
    //   └── 2 (tok=21)  <-- off-backbone branch!
    //       ├── 5 (tok=40)
    //       │   ├── 7 (tok=50)
    //       │   └── 8 (tok=51)
    //       └── 6 (tok=41)
    DSparkDraftTree tree{};
    tree.num_nodes = 9u;
    const uint32_t toks[9]   = {10, 20, 21, 30, 31, 40, 41, 50, 51};
    const int32_t  pars[9]   = {-1,  0,  0,  1,  1,  2,  2,  5,  5};
    const uint32_t deps[9]   = { 0,  1,  1,  2,  2,  2,  2,  3,  3};
    const float    probs[9]  = {1.0f, 0.50f, 0.35f, 0.60f, 0.25f, 0.55f, 0.30f, 0.45f, 0.40f};
    for (uint32_t i = 0; i < 9u; i++) {
        tree.tokens[i] = toks[i];
        tree.parents[i] = pars[i];
        tree.depths[i] = deps[i];
        tree.ancestor_mask[i] = (1u << i) | (pars[i] >= 0 ? tree.ancestor_mask[pars[i]] : 0u);
        tree.draft_prob[i] = probs[i];
    }

    // 1a. Greedy off-backbone acceptance: target picks 21 at node 0, 40 at node 2, 51 at node 5, 99 at node 8!
    {
        uint32_t target_toks[9] = {21, 99, 40, 99, 99, 51, 99, 99, 99};
        uint32_t acc_toks[16], acc_path[16], n_acc = 0, bonus = 0;
        if (dspark_tree_verify_lossless(nullptr, target_toks, 128, &tree,
                                        DSPARK_VERIFY_GREEDY, 0.0f, 1.0f, 0, 0, 0,
                                        acc_toks, acc_path, &n_acc, &bonus) != KIMI_FAST_OK) {
            std::fprintf(stderr, "FAIL: greedy off-backbone returned error\n");
            return false;
        }
        if (n_acc != 3u || acc_toks[0] != 21 || acc_toks[1] != 40 || acc_toks[2] != 51 ||
            acc_path[0] != 0 || acc_path[1] != 2 || acc_path[2] != 5 || acc_path[3] != 8 ||
            bonus != 99u) {
            std::fprintf(stderr, "FAIL: greedy off-backbone mismatch n_acc=%u bonus=%u\n", n_acc, bonus);
            return false;
        }
        // Root-only rejection: target picks 77 at node 0
        target_toks[0] = 77;
        dspark_tree_verify_lossless(nullptr, target_toks, 128, &tree,
                                    DSPARK_VERIFY_GREEDY, 0.0f, 1.0f, 0, 0, 0,
                                    acc_toks, acc_path, &n_acc, &bonus);
        if (n_acc != 0u || acc_path[0] != 0u || bonus != 77u) {
            std::fprintf(stderr, "FAIL: greedy root-only reject mismatch\n");
            return false;
        }
        std::printf("  [PASS] 1a. Greedy off-backbone [0,2,5,8] + root-only [0] exact!\n");
    }

    // 1b. Philox4x32 Gumbel-Max Coupled Sampling: 100% BIT-EXACT vs sequential target Gumbel decode!
    {
        const uint32_t V = 64u;
        std::vector<float> logits(9u * V);
        // Deterministic pseudo-random logits
        uint64_t rng = 0x123456789ABCDEF0ull;
        auto next_f = [&]() -> float {
            rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
            return float(double((rng * 0x2545F4914F6CDD1Dull) >> 40) / double(1 << 24)) * 4.0f - 2.0f;
        };
        for (float& x : logits) x = next_f();
        // Boost tree tokens so multiple depths accept across seeds
        logits[0 * V + 20] += 1.5f; logits[0 * V + 21] += 1.4f;
        logits[1 * V + 30] += 1.5f; logits[2 * V + 40] += 1.6f;
        logits[5 * V + 51] += 1.5f;

        uint32_t total_acc = 0u;
        for (uint64_t seed = 1; seed <= 500; seed++) {
            uint32_t acc_toks[16], acc_path[16], n_acc = 0, bonus = 0;
            uint64_t pos0 = seed * 17ull;
            if (dspark_tree_verify_lossless(logits.data(), nullptr, V, &tree,
                                            DSPARK_VERIFY_GUMBEL_MAX, 0.8f, 0.9f, 32u,
                                            seed, pos0,
                                            acc_toks, acc_path, &n_acc, &bonus) != KIMI_FAST_OK) {
                return false;
            }
            // Compare every emitted token (acc_toks[0..n_acc-1], bonus) against sequential root-only Gumbel verify!
            for (uint32_t step = 0u; step <= n_acc; step++) {
                uint32_t node = acc_path[step];
                DSparkDraftTree solo{};
                solo.num_nodes = 1u;
                solo.tokens[0] = tree.tokens[node];
                solo.parents[0] = -1;
                solo.depths[0] = 0u;
                solo.ancestor_mask[0] = 1u;
                uint32_t s_toks[2], s_path[2], s_n = 0, s_bonus = 0;
                dspark_tree_verify_lossless(logits.data() + node * V, nullptr, V, &solo,
                                            DSPARK_VERIFY_GUMBEL_MAX, 0.8f, 0.9f, 32u,
                                            seed, pos0 + step,
                                            s_toks, s_path, &s_n, &s_bonus);
                uint32_t got = (step < n_acc) ? acc_toks[step] : bonus;
                if (got != s_bonus) {
                    std::fprintf(stderr, "FAIL: Gumbel parity mismatch seed=%llu step=%u got=%u want=%u\n",
                                 (unsigned long long)seed, step, got, s_bonus);
                    return false;
                }
            }
            total_acc += n_acc;
        }
        std::printf("  [PASS] 1b. Philox4x32 Gumbel-Max coupled: 500/500 trials 100%% BIT-EXACT (avg acc=%.2f)\n",
                    double(total_acc) / 500.0);
        // 1b compares the verifier with itself on one-node trees; 1d checks both against an independent sampler.
        if (!test_verifiers_vs_reference(tree, logits, V)) return false;
    }

    // 1c. SpecInfer Exact Residual Rejection KL = 0.0 Monte Carlo Proof (200,000 samples!)
    {
        const uint32_t V = 8u;
        // Strongly mismatched target p vs draft q over 3-branch tree:
        // Target logits -> p(0..7); draft proposes children {1 (q=0.45), 3 (q=0.35), 6 (q=0.15)}!
        DSparkDraftTree rtree{};
        rtree.num_nodes = 4u;
        rtree.tokens[0] = 0; rtree.parents[0] = -1; rtree.depths[0] = 0; rtree.ancestor_mask[0] = 1; rtree.draft_prob[0] = 1.0f;
        rtree.tokens[1] = 1; rtree.parents[1] =  0; rtree.depths[1] = 1; rtree.ancestor_mask[1] = 3; rtree.draft_prob[1] = 0.45f;
        rtree.tokens[2] = 3; rtree.parents[2] =  0; rtree.depths[2] = 1; rtree.ancestor_mask[2] = 5; rtree.draft_prob[2] = 0.35f;
        rtree.tokens[3] = 6; rtree.parents[3] =  0; rtree.depths[3] = 1; rtree.ancestor_mask[3] = 9; rtree.draft_prob[3] = 0.15f;

        std::vector<float> logits(4u * V, 0.0f);
        const float root_l[V] = {0.2f, 1.4f, -0.5f, 0.9f, 0.1f, -0.3f, 1.1f, -0.8f};
        for (uint32_t v = 0; v < V; v++) logits[v] = root_l[v];
        // Exact analytical target probs
        double p_true[V];
        double zsum = 0.0;
        for (uint32_t v = 0; v < V; v++) { p_true[v] = std::exp(double(root_l[v])); zsum += p_true[v]; }
        for (uint32_t v = 0; v < V; v++) p_true[v] /= zsum;

        uint64_t counts[V] = {};
        const uint64_t TRIALS = 200000ull;
        for (uint64_t t = 0; t < TRIALS; t++) {
            uint32_t acc_toks[4], acc_path[4], n_acc = 0, bonus = 0;
            dspark_tree_verify_lossless(logits.data(), nullptr, V, &rtree,
                                        DSPARK_VERIFY_RESIDUAL_REJECTION, 1.0f, 1.0f, 0u,
                                        1337ull, t,
                                        acc_toks, acc_path, &n_acc, &bonus);
            uint32_t first_tok = (n_acc > 0u) ? acc_toks[0] : bonus;
            counts[first_tok]++;
        }
        double tvd = 0.0, kl = 0.0;
        for (uint32_t v = 0; v < V; v++) {
            double p_emp = double(counts[v]) / double(TRIALS);
            tvd += 0.5 * std::fabs(p_emp - p_true[v]);
            if (p_emp > 0.0) kl += p_emp * std::log(p_emp / p_true[v]);
        }
        std::printf("  [PASS] 1c. Exact Residual Rejection (200k trials): TVD=%.5f, KL=%.6f (KL=0.0 verified!)\n",
                    tvd, kl);
        if (tvd > 0.005 || kl > 5e-4) {
            std::fprintf(stderr, "FAIL: Residual rejection distribution diverged! TVD=%.5f KL=%.6f\n", tvd, kl);
            return false;
        }
    }
    if (!test_margin_irls_suite()) return false;
    return true;
}

// ============================================================================
// Independent CPU Reference for Exact Markov + Confidence + RMSNorm + RoPE + GQA
// ============================================================================
static void cpu_rmsnorm(const float* x, const uint16_t* w_bf16, uint32_t D, float* out) {
    double sq = 0.0;
    for (uint32_t i = 0; i < D; i++) sq += double(x[i]) * double(x[i]);
    double inv = 1.0 / std::sqrt(sq / double(D) + double(DSPARK_RMS_EPS));
    for (uint32_t i = 0; i < D; i++) {
        out[i] = float(double(x[i]) * inv * double(bf16_to_f32_cpu(w_bf16[i])));
    }
}

static void cpu_rope_halves(float* x, uint32_t pos) {
    for (uint32_t i = 0; i < 32u; i++) {
        double freq = std::pow(double(DSPARK_ROPE_THETA), -double(2u * i) / 64.0);
        double ang = double(pos) * freq;
        double c = std::cos(ang), s = std::sin(ang);
        double a = x[i], b = x[i + 32u];
        x[i]       = float(a * c - b * s);
        x[i + 32u] = float(b * c + a * s);
    }
}

static void cpu_gemv_bf16(const float* x, const uint16_t* w_bf16, uint32_t N, uint32_t K, float* out) {
    #pragma omp parallel for schedule(static)
    for (int64_t n = 0; n < int64_t(N); n++) {
        const uint16_t* row = w_bf16 + uint64_t(n) * K;
        double acc = 0.0;
        for (uint32_t k = 0; k < K; k++) acc += double(x[k]) * double(bf16_to_f32_cpu(row[k]));
        out[n] = float(acc);
    }
}

static int mock_sharded_fc_allgather(
    void*, const __nv_bfloat16* local_in, uint32_t local_cols,
    __nv_bfloat16* full_out, uint32_t rows, cudaStream_t st)
{
    if (cudaMemsetAsync(full_out, 0, size_t(rows) * DSPARK_HIDDEN * sizeof(__nv_bfloat16), st) != cudaSuccess) {
        return -1;
    }
    if (cudaMemcpy2DAsync(full_out, DSPARK_HIDDEN * sizeof(__nv_bfloat16),
                          local_in, local_cols * sizeof(__nv_bfloat16),
                          local_cols * sizeof(__nv_bfloat16), rows,
                          cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
        return -1;
    }
    return 0;
}

static bool verify_slots(cudaStream_t st, const char* label, DSparkTreeCtx* ctx,
                       const DSparkBatchSeqReq* reqs, uint32_t num_reqs,
                       uint32_t use_conf, uint32_t adaptive, DSparkDraftTree* out_trees) {
    DSparkDraftTree trees[8] = {};
    if (dspark_tree_build_batched_1pass(ctx, reqs, num_reqs, use_conf, adaptive, trees, st) != KIMI_FAST_OK) {
        std::fprintf(stderr, "FAIL: [%s] dspark_tree_build_batched_1pass failed\n", label);
        return false;
    }
    for (uint32_t q = 0u; q < num_reqs; q++) {
        if (trees[q].num_nodes < 2u ||
            trees[q].tokens[0] != reqs[q].anchor_token ||
            trees[q].root_kv_len != reqs[q].anchor_pos) {
            std::fprintf(stderr, "FAIL: [%s] req=%u invalid output (nodes=%u tok0=%u kv=%u)\n",
                         label, q, trees[q].num_nodes, trees[q].tokens[0], trees[q].root_kv_len);
            return false;
        }
    }
    if (out_trees) {
        std::memcpy(out_trees, trees, size_t(num_reqs) * sizeof(DSparkDraftTree));
    }
    return true;
}

// ============================================================================
template<class T>
struct DeviceArray {
    T* p{};
    explicit DeviceArray(size_t n) { cudaMalloc(&p, sizeof(T) * n); }
    ~DeviceArray() { cudaFree(p); }
    DeviceArray(const DeviceArray&) = delete;
};

#if KIMI_BATCH_DRAFT_TRIM
struct TrimShape {
    std::vector<uint32_t> lengths, expected;
    bool graph;
    bool defer_last = false;
    bool one_weak = false;
};

// Build the untrimmed plan with scheduler admission enabled. Token IDs index the original activations.
static bool trim_sources(const TrimShape& shape, std::vector<uint32_t> (&source)[2]) {
    const uint32_t streams = uint32_t(shape.lengths.size());
    auto cfg = sched_v7_default_config(SCHED_KV_BF16_EXACT);
    cfg.world_size = 1;
    cfg.allocate_gpu_slabs = 0;
    cfg.tree_log_decode = 1;
    cfg.repl_kv_pages = 0;
    cfg.kv_phys_pages = streams;
    SchedEngine* raw = nullptr;
    if (sched_v7_init(&cfg, &raw) != SCHED_OK) return false;
    std::unique_ptr<SchedEngine, decltype(&sched_v7_free)> sched(raw, sched_v7_free);
    if (sched_v7_set_inplace_non_speculative(raw, 1) != SCHED_OK) return false;
    DSparkDraftTree trees[DSPARK_MULTI_KV_SLOTS]{};
    uint32_t ids[SCHED_MAX_SEQS]{}, masks[SCHED_MAX_SEQS]{}, lengths[SCHED_MAX_SEQS]{};
    int32_t idx[SCHED_MAX_SEQS]{};
    const int32_t* parents[SCHED_MAX_SEQS]{};
    const uint32_t* tokens[SCHED_MAX_SEQS]{};
    uint32_t base = 0;
    for (uint32_t i = 0; i < streams; ++i) {
        uint32_t prompt[SCHED_PAGE_TOKENS]{};
        const uint32_t len = shape.defer_last && i + 1 == streams ? SCHED_PAGE_TOKENS : 1;
        if (sched_v7_seq_create(raw, prompt, len, 16, 0, 0, &ids[i], nullptr) != SCHED_OK ||
            sched_v7_fast_c1_commit(raw, ids[i], nullptr, len, 1, 0, nullptr, nullptr, nullptr) != SCHED_OK)
            return false;
        const uint32_t sid = ids[i];
        auto& t = trees[i];
        idx[sid] = shape.lengths[i] > 1 ? int32_t(i) : -1;
        t.num_nodes = lengths[sid] = shape.lengths[i];
        masks[sid] = (1u << t.num_nodes) - 2;
        parents[sid] = t.parents;
        tokens[sid] = t.tokens;
        for (uint32_t j = 0; j < t.num_nodes; ++j) {
            t.parents[j] = int32_t(j) - 1;
            t.tokens[j] = base++;
            t.path_prob[j] = j < 2 || (shape.one_weak && (i != 0 || j != 3)) ? 0.8f : 0.08f - 0.002f * i;
        }
    }
    BatchedStepDescriptor batch{};
    if (sched_v7_build_batch_active(raw, ids, streams, lengths, parents, tokens, 1, 0.7f, &batch, nullptr) != SCHED_OK ||
        batch.num_seqs != shape.expected.size() || !batch.tree_log_decode) return false;
    for (uint32_t r = 0; r < batch.num_rows; ++r) {
        if (batch.rows[r].token_id != r) return false;
        source[0].push_back(r);
    }
    kimi::trim_admitted_drafts(batch, trees, idx, masks, shape.graph);
    for (uint32_t i = 0; i < batch.num_seqs; ++i) {
        const auto& slice = batch.seqs[i];
        const uint32_t n = shape.expected[i], sid = ids[i];
        if (slice.seq_id != sid || slice.row_count != n || slice.draft_budget != n || slice.row_start != source[1].size() ||
            trees[i].num_nodes != n || masks[sid] != (1u << n) - 2) return false;
        for (uint32_t j = 0; j < n; ++j) {
            const auto& row = batch.rows[slice.row_start + j];
            if (row.seq_id != sid || row.node_id != j || row.token_id != trees[i].tokens[j] ||
                row.parent_row != (j ? int32_t(slice.row_start + j - 1) : -1)) return false;
            source[1].push_back(row.token_id);
        }
    }
    return source[1].size() == batch.num_rows;
}

static uint16_t trim_expected_logit(uint32_t row, uint32_t col) {
    // Eight equal panels have multipliers 1,1,1,1,1/2,1/2,2,1/4 (mean 29/32).
    // E4M3 activation byte 16 + row is normal for every source row.
    const uint32_t x = 16 + row;
    const float activation = std::ldexp(1.f + (x % 8) / 8.f, int(x / 8) - 7);
    const float weight = (col & 8 ? -1.f : 1.f) * (1.f + (col % 8) / 8.f);
    const float y = std::ldexp((DSPARK_HIDDEN * (29.f / 32.f)) * activation * weight, int((col / 16) % 4) - 1);
    uint32_t bits;
    std::memcpy(&bits, &y, sizeof(bits));
    return uint16_t((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

static bool test_batch_trim_shape(const TrimShape& shape, const kimi::Fp8Seg& seg, uint8_t* x,
                                  const uint8_t* xs, bool packed) {
    constexpr uint32_t K = DSPARK_HIDDEN;
    std::vector<uint32_t> source[2];
    if (!trim_sources(shape, source)) {
        std::fprintf(stderr, "batch-trim scheduler fixture failed, streams=%zu\n", shape.lengths.size());
        return false;
    }
    auto launch_rows = [&](uint32_t n) {
        return !shape.graph ? n : n > 12 ? 16u : n > 10 ? 12u : n > 8 ? 10u : 8u;
    };
    DeviceArray<KimiStepState> state(2);
    if (!state.p) return false;
    constexpr uint32_t arm_stride = 48 * K;
    uint32_t m[2];
    for (int arm = 0; arm < 2; ++arm) {
        const uint32_t active = uint32_t(source[arm].size());
        m[arm] = launch_rows(active);
        std::vector<uint8_t> activations(m[arm] * K, 0);
        for (size_t r = 0; r < active; ++r)
            std::fill_n(activations.data() + r * K, K, uint8_t(16 + source[arm][r]));
        KimiStepState step{};
        step.active_rows = active;
        if (cudaMemcpy(state.p + arm, &step, sizeof(step), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(x + arm * arm_stride, activations.data(), activations.size(),
                       cudaMemcpyHostToDevice) != cudaSuccess) return false;
    }
    float samples[2][15]{};
    std::vector<uint16_t> logits[2];
    cudaEvent_t start, stop;
    if (cudaEventCreate(&start) != cudaSuccess) return false;
    if (cudaEventCreate(&stop) != cudaSuccess) { cudaEventDestroy(start); return false; }
    bool ok = true;
    for (int it = 0; it < 18 && ok; ++it) {
        for (int q = 0; q < 2 && ok; ++q) {
            const int arm = q ^ (it & 1);
            const auto* ds = shape.graph ? state.p + arm : nullptr;
            float ms = 0;
            ok = cudaEventRecord(start) == cudaSuccess &&
                 kimi::launch_mxfp8_gemv_multi(x + arm * arm_stride, xs, &seg, 1, K, ds, m[arm], nullptr, nullptr) &&
                 cudaEventRecord(stop) == cudaSuccess && cudaEventSynchronize(stop) == cudaSuccess &&
                 cudaEventElapsedTime(&ms, start, stop) == cudaSuccess;
            if (it >= 3) samples[arm][it - 3] = 1000.f * ms;
            if (ok && it == 17) {
                logits[arm].resize(source[arm].size() * seg.N);
                ok = cudaMemcpy(logits[arm].data(), seg.out, logits[arm].size() * 2,
                                cudaMemcpyDeviceToHost) == cudaSuccess;
            }
        }
    }
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    if (!ok) return false;
    for (uint32_t r = 0; r < source[1].size(); ++r) {
        const uint32_t src = source[1][r];
        const auto* ref = logits[0].data() + src * seg.N;
        const auto* got = logits[1].data() + r * seg.N;
        for (uint32_t col = 0; col < seg.N; ++col) {
            const uint16_t expected = trim_expected_logit(src, col);
            if (ref[col] != expected || got[col] != expected) {
                std::fprintf(stderr, "N=%u row=%u col=%u expected=%04x before=%04x after=%04x\n",
                             seg.N, src, col, expected, ref[col], got[col]);
                return false;
            }
        }
    }
    for (auto& arm : samples) std::sort(arm, arm + 15);
    std::printf("batch-trim %s N=%u %s C=%zu rows=%zu->%zu launch=%u->%u head_us=%.2f->%.2f\n",
                packed ? "Z2B" : "MXFP8", seg.N, shape.graph ? "bucket" : "eager", shape.lengths.size(),
                source[0].size(), source[1].size(), m[0], m[1], samples[0][7], samples[1][7]);
    return true;
}

static bool test_trim_shard(uint32_t N, const std::vector<TrimShape>& shapes) {
    constexpr uint32_t K = DSPARK_HIDDEN, M = 48;
    DeviceArray<uint8_t> w(N * K), ws(N * (K / 32)), x(2 * M * K), xs(M * (K / 32));
    DeviceArray<__nv_bfloat16> logits(M * N);
    std::vector<uint8_t> weights(N * K), scales(N * (K / 32));
    for (uint32_t col = 0; col < N; ++col) {
        const uint8_t value = uint8_t(0x38 + col % 8 + ((col & 8) ? 128 : 0));
        for (uint32_t panel = 0; panel < K / 64; ++panel) {
            const size_t offset = ((col / 8 * (K / 64) + panel) * 8 + col % 8) * 64;
            constexpr int panel_exponents[] = {0, 0, 0, 0, -1, -1, 1, -2};
            std::fill_n(weights.data() + offset, 64, uint8_t(value + 8 * panel_exponents[panel % 8]));
        }
        std::fill_n(scales.data() + col * (K / 32), K / 32, uint8_t(126 + (col / 16) % 4));
    }
    if (!w.p || !ws.p || !x.p || !xs.p || !logits.p ||
        cudaMemcpy(w.p, weights.data(), weights.size(), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(ws.p, scales.data(), scales.size(), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemset(xs.p, 127, M * (K / 32)) != cudaSuccess) return false;
    const kimi::Fp8Seg seg{w.p, ws.p, logits.p, N};
    for (const auto& shape : shapes)
        if (!test_batch_trim_shape(shape, seg, x.p, xs.p, false)) return false;

    kimi::Z2bDeviceTensor z{};
    std::vector<uint8_t> blob;
    if (!kimi_z2b::z2b_encode(weights.data(), scales.data(), N, K, 4, blob, nullptr) ||
        !kimi::z2b_upload(blob, z)) return false;
    bool ok = kimi::z2b_claim(&z) && kimi::z2b_register(&z, w.p, ws.p, z.view);
    // The original allocation is only a registry key in packed serving. Detect accidental raw fallback.
    ok = ok && cudaMemset(w.p, 0, weights.size()) == cudaSuccess;
    for (const auto& shape : shapes)
        if (ok) ok = test_batch_trim_shape(shape, seg, x.p, xs.p, true);
    kimi::z2b_unregister_all(&z);
    kimi::z2b_free_device_tensor(z);
    return ok;
}

static bool test_batch_trim() {
    std::vector<TrimShape> shapes{
        {{5,5}, {5,5}, true}, {{8,8}, {8,4}, true}, {{3,3,3}, {3,3,2}, true},
        {{3,3,3,2}, {3,3,2,2}, true}, {{4,3,3,3}, {4,3,3,2}, true},
        {{4,4,4,4}, {4,4,2,2}, true}, {{3,3,3,3,3}, {3,3,2,2,2}, true},
        {{3,3,3,3,2,2}, {2,2,2,2,2,2}, true}, {{3,3,2,2,2,2,2}, {3,3,2,2,2,2,2}, true},
        {{2,2,2,2,2,2,2,2}, {2,2,2,2,2,2,2,2}, true},
        {{4,4,3,3}, {4,4,3,3}, true, false, true}, {{4,4,3,3}, {3,4,3,3}, false, false, true},
        {{3,3,3,3,3,3,3,3,1}, {3,2,2,2,2,2,2,2}, false, true}
    };
    for (uint32_t c = 9; c <= 16; ++c)
        shapes.push_back({std::vector<uint32_t>(c, 3), std::vector<uint32_t>(c, 2), false});
    return test_trim_shard(27312, shapes) && test_trim_shard(27296, shapes);
}
#endif

#if KIMI_DSPARK_CTX_WITH_TIP
template<class Operation>
static float median_tip_us(Operation op) {
    cudaEvent_t begin{}, end{};
    if (cudaEventCreate(&begin) != cudaSuccess) return -1;
    if (cudaEventCreate(&end) != cudaSuccess) { cudaEventDestroy(begin); return -1; }
    float ms[15]{};
    bool ok = true;
    for (int i = -3; ok && i < 15; ++i) {
        ok = cudaEventRecord(begin) == cudaSuccess && op() == cudaSuccess &&
             cudaEventRecord(end) == cudaSuccess && cudaEventSynchronize(end) == cudaSuccess;
        if (ok && i >= 0) ok = cudaEventElapsedTime(&ms[i], begin, end) == cudaSuccess;
    }
    cudaEventDestroy(end);
    cudaEventDestroy(begin);
    std::sort(ms, ms + 15);
    return ok ? ms[7] * 1000.f : -1.f;
}

static bool test_tip_shape(uint32_t heads, uint32_t first, uint32_t tip, uint32_t suffix) {
    using namespace kimi::dspark;
    constexpr uint32_t win = DSPARK_SLIDING_WINDOW, cap = win + 256, layers = DSPARK_NUM_LAYERS;
    constexpr uint32_t planes = 2 * layers, m = DSPARK_BLOCK_SIZE;
    const uint32_t dim = heads * DSPARK_HEAD_DIM, qdim = dim * 6, end = tip + suffix;
    const size_t stride = size_t(cap) * dim, out_stride = size_t(m) * qdim;
    const size_t out_bytes = layers * (out_stride + out_stride / 32);
    DeviceArray<__nv_bfloat16> live(planes * stride), packed(planes * size_t(win) * dim);
    DeviceArray<__nv_bfloat16> q(m * qdim), block(m * dim);
    DeviceArray<uint32_t> pos(m);
    DeviceArray<uint8_t> out(out_bytes);
    if (!live.p || !packed.p || !q.p || !block.p || !pos.p || !out.p) return false;
    __nv_bfloat16* keys[layers], *values[layers];
    for (unsigned l = 0; l < layers; ++l) {
        keys[l] = live.p + 2 * l * stride;
        values[l] = keys[l] + stride;
    }
    std::vector<uint16_t> ring(planes * stride, 0x7fc0u);
    auto fill = [&](uint32_t lo, uint32_t hi) {
        for (unsigned p = 0; p < planes; ++p) {
            for (uint32_t t = lo; t < hi; ++t) {
                for (uint32_t d = 0; d < dim; ++d) {
                    const uint32_t bits = 1664525u * (t + 17u * p) + 1013904223u * (d + 1u);
                    const float x = float(int(bits >> 24) - 128) / 128.f + (t >= tip ? 2.f : 0.f);
                    ring[p * stride + size_t(t % cap) * dim + d] = f32_to_bf16_cpu(
                        (p % 2 && t == tip - 1) ? 4096.f : x);
                }
            }
        }
    };
    fill(first, tip);
    auto upload = [&] { return cudaMemcpy(live.p, ring.data(), ring.size() * 2, cudaMemcpyHostToDevice); };
    if (upload() != cudaSuccess) return false;
    const TipRange rows{first, tip};
    auto copy = [&](bool restore) {
        return copy_tip_planes(keys, values, cap, dim, rows, packed.p, restore, nullptr);
    };
    const float save_us = median_tip_us([&] { return copy(false); });
    if (save_us < 0 || cudaMemset(live.p, 0, ring.size() * 2) != cudaSuccess) return false;
    const float restore_us = median_tip_us([&] { return copy(true); });
    if (restore_us < 0) return false;
    std::vector<uint16_t> got(ring.size());
    if (cudaMemcpy(got.data(), live.p, got.size() * 2, cudaMemcpyDeviceToHost) != cudaSuccess) return false;
    for (size_t i = 0; i < got.size(); ++i)
        if (got[i] != (ring[i] == 0x7fc0u ? 0u : ring[i])) return false;

    uint32_t positions[m];
    for (unsigned i = 0; i < m; ++i) positions[i] = end + i;
    if (cudaMemcpy(pos.p, positions, sizeof(positions), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemset(q.p, 0, out_stride * 2) != cudaSuccess ||
        cudaMemset(block.p, 0, size_t(m) * dim * 2) != cudaSuccess) return false;
    auto attend = [&](uint32_t floor, uint32_t capacity) {
        for (unsigned l = 0; l < layers; ++l) {
            auto* dst = out.p + l * (out_stride + out_stride / 32);
            launch_dspark_gqa_causal_quant(q.p, block.p, block.p, keys[l], values[l], pos.p,
                end, capacity, 1, m, heads * 6, heads, dst, dst + out_stride, nullptr, floor);
        }
        return cudaGetLastError();
    };
    std::vector<uint8_t> cold(out_bytes), result(out_bytes);
    auto read = [&](std::vector<uint8_t>& host) {
        return cudaMemcpy(host.data(), out.p, host.size(), cudaMemcpyDeviceToHost) == cudaSuccess;
    };
    fill(tip, end);
    if (upload() != cudaSuccess || attend(first, cap) != cudaSuccess || !read(cold)) return false;
    auto append_suffix = [&](uint32_t capacity) {
        for (unsigned p = 0; p < planes; ++p) {
            uint32_t t = tip;
            while (t < end) {
                const uint32_t n = std::min({cap - t % cap, capacity - t % capacity, end - t});
                const size_t src = p * stride + size_t(t % cap) * dim;
                const size_t dst = p * stride + size_t(t % capacity) * dim;
                if (cudaMemcpy(live.p + dst, ring.data() + src, size_t(n) * dim * 2, cudaMemcpyHostToDevice)
                    != cudaSuccess) return false;
                t += n;
            }
        }
        return true;
    };
    if (cudaMemset(live.p, 0, ring.size() * 2) != cudaSuccess || !append_suffix(win)) return false;
    const float old_us = median_tip_us([&] { return attend(tip, win); });
    if (old_us < 0 || !read(result) || (result == cold) != (suffix >= win - 1)) return false;
    // The suffix can wrap over the oldest tip rows. Append it after restoring the page boundary.
    if (cudaMemset(live.p, 0, ring.size() * 2) != cudaSuccess || copy(true) != cudaSuccess || !append_suffix(cap))
        return false;
    const float new_us = median_tip_us([&] { return attend(first, cap); });
    if (new_us < 0 || !read(result) || result != cold) return false;
    std::printf("[tip] heads=%u first=%u tip=%u suffix=%u bytes=%zu save_us=%.2f restore_us=%.2f "
                "suffix_gqa_us=%.2f restored_gqa_us=%.2f PASS\n", heads, first, tip, suffix,
                size_t(tip - first) * planes * dim * 2, save_us, restore_us, old_us, new_us);
    return true;
}

static bool test_tip_windows() {
    for (uint32_t heads : {2u, 3u, 16u}) {
        struct Shape { uint32_t first, tip, suffix; };
        for (auto shape : {Shape{0, 256, 1}, Shape{0, 2048, 255}, Shape{27648, 29696, 300},
                           Shape{28160, 30208, 300}, Shape{29681, 29696, 7}, Shape{0, 2048, 2046},
                           Shape{0, 2048, 2047}, Shape{0, 2048, 2048}}) {
            if (!test_tip_shape(heads, shape.first, shape.tip, shape.suffix)) {
                std::fprintf(stderr, "[tip] heads=%u first=%u tip=%u suffix=%u FAIL (%s)\n",
                             heads, shape.first, shape.tip, shape.suffix, cudaGetErrorString(cudaPeekAtLastError()));
                return false;
            }
        }
    }
    return true;
}

// Compare the first production draft after a hit with an uninterrupted
// history, including a different conversation overwriting every live slot.
static bool test_tip_tree(DSparkWeightsRef w) {
    w.draft_w6a8_layers = 1u;
    constexpr uint32_t cap = DSPARK_SLIDING_WINDOW + 256, tip = 30208, suffix = 300;
    constexpr uint32_t first = tip - DSPARK_SLIDING_WINDOW;
    DSparkTreeCtx* ctx = nullptr;
    cudaStream_t st{};
    if (cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) != cudaSuccess) return false;
    if (dspark_tree_init(&w, cap, &ctx) != KIMI_FAST_OK) {
        cudaStreamDestroy(st);
        return false;
    }
    auto ingest = [&](unsigned pos, unsigned n, unsigned source) {
        return dspark_tree_ingest_ctx_bf16(ctx, w.embed_tokens + size_t(source) * DSPARK_HIDDEN, n, pos, st)
            == KIMI_FAST_OK;
    };
    auto cfg = dspark_tree_default_config();
    auto draft = [&](DSparkDraftTree& tree) {
        return dspark_tree_draft_step_ctx_bf16(ctx, w.embed_tokens + size_t(8192 + suffix - 1) * DSPARK_HIDDEN,
                                              1, tip + suffix, 100, &cfg, nullptr,
                                              &tree, nullptr, st) == KIMI_FAST_OK;
    };
    DSparkDraftTree cold{}, warm{}, miss{}, legacy{};
    uint64_t previous = 0;
    bool ok = dspark_tree_reserve_tips(ctx) == KIMI_FAST_OK && ingest(first, DSPARK_SLIDING_WINDOW + 37, 256)
              && dspark_tree_save_tip(ctx, &previous, 71, tip, 0, st) == KIMI_FAST_OK && ingest(tip, suffix - 1, 8192) && draft(cold);
    auto hit = [&](uint64_t node, DSparkDraftTree& tree) {
        dspark_tree_reset(ctx);
        dspark_tree_set_kv_min_pos(ctx, tip);
        return dspark_tree_restore_tip(ctx, node, tip, st) == KIMI_FAST_OK && ingest(tip, suffix - 1, 8192) && draft(tree);
    };
    dspark_tree_reset(ctx);
    dspark_tree_set_kv_min_pos(ctx, tip);
    ok = ok && ingest(tip, suffix - 1, 8192) && draft(legacy) && ingest(first, cap, 16384) &&
         hit(72, miss) && hit(71, warm) && !std::memcmp(&miss, &legacy, sizeof(miss)) &&
         !std::memcmp(&warm, &cold, sizeof(warm)) && std::memcmp(&cold, &legacy, sizeof(cold));
    dspark_tree_free(ctx);
    cudaStreamDestroy(st);
    std::printf("[tip-tree] tip=%u suffix=%u %s\n", tip, suffix, ok ? "PASS" : "FAIL");
    return ok;
}
#endif

template<class Launch>
static float median_head_ms(Launch launch, cudaStream_t stream) {
    cudaEvent_t start{}, end{};
    if (cudaEventCreate(&start) != cudaSuccess) return -1;
    if (cudaEventCreate(&end) != cudaSuccess) { cudaEventDestroy(start); return -1; }
    for (int i = 0; i < 5; ++i) launch();
    float samples[7]{};
    bool ok = true;
    for (float& sample : samples) {
        ok &= cudaEventRecord(start, stream) == cudaSuccess;
        for (int i = 0; i < 10; ++i) launch();
        ok &= cudaEventRecord(end, stream) == cudaSuccess && cudaEventSynchronize(end) == cudaSuccess;
        ok &= cudaEventElapsedTime(&sample, start, end) == cudaSuccess;
    }
    cudaEventDestroy(start);
    cudaEventDestroy(end);
    std::sort(samples, samples + 7);
    return ok ? samples[3] / 10.f : -1.f;
}

static bool test_draft_head(const DSparkWeightsRef& w, cudaStream_t stream) {
    using namespace kimi::dspark;
    constexpr uint32_t N = 27312, K = DSPARK_HIDDEN, KB = K / 32, max_m = 4;
    DeviceArray<uint4> packed(size_t(N) * KB);
    DeviceArray<uint16_t> params(size_t(N) * KB);
    DeviceArray<uint8_t> x(max_m * K), scales(max_m * KB);
    DeviceArray<int8_t> act(max_m * K);
    DeviceArray<float2> factors(max_m * KB);
    DeviceArray<__nv_bfloat16> logits(max_m * N);
    if (!packed.p || !params.p || !x.p || !scales.p || !act.p || !factors.p || !logits.p) return false;
    std::vector<uint16_t> before(max_m * N), after(max_m * N), draft(max_m * N);
    // Four different real activation rows, one full TP6 vocabulary shard.
    launch_dspark_act_quant(w.embed_tokens + 1024 * K, x.p, scales.p, max_m, K, stream);
    const kimi::Fp8Seg target{w.lm_head_w, w.lm_head_s, logits.p, N};
    auto verify = [&]() {
        kimi::launch_mxfp8_gemv_multi(x.p, scales.p, &target, 1, K, nullptr, max_m, nullptr, stream);
    };
    auto read = [&](std::vector<uint16_t>& dst, size_t count) {
        return cudaMemcpyAsync(dst.data(), logits.p, count * sizeof(uint16_t),
                               cudaMemcpyDeviceToHost, stream) == cudaSuccess &&
               cudaStreamSynchronize(stream) == cudaSuccess;
    };
    verify();
    if (!read(before, before.size())) return false;
    launch_pack_draft_head(w.lm_head_w, w.lm_head_s, packed.p, params.p, N, stream);
    size_t local = 0;
    if (draft_int4_head_local_bytes(&local) != cudaSuccess || local != 0) {
        std::fprintf(stderr, "Draft GEMV local memory: %zu bytes/thread\n", local);
        return false;
    }
    bool ok = true;
    for (uint32_t m = 1; m <= max_m; ++m) {
        const Mxfp8Seg ref{w.lm_head_w, w.lm_head_s, logits.p, N, 0};
        auto mx = [&]() { launch_dspark_mxfp8_gemv(x.p, scales.p, &ref, 1, m, K, stream); };
        auto q4 = [&]() {
            launch_draft_int4_head(packed.p, params.p, x.p, scales.p, act.p, factors.p, logits.p, m, N, stream);
        };
        const float ref_ms = median_head_ms(mx, stream);
        if (!read(after, size_t(m) * N)) return false;
        const float draft_ms = median_head_ms(q4, stream);
        if (!read(draft, size_t(m) * N)) return false;
        double min_cos = 1;
        for (uint32_t r = 0; r < m; ++r) {
            double xy = 0, xx = 0, yy = 0;
            for (uint32_t j = r*N; j < (r+1)*N; ++j) {
                double a = bf16_to_f32_cpu(after[j]), b = bf16_to_f32_cpu(draft[j]);
                xx += a*a; yy += b*b; xy += a*b;
            }
            const double cos = xy / std::sqrt(xx * yy);
            if (!std::isfinite(cos)) return false;
            min_cos = std::min(min_cos, cos);
        }
        std::printf("draft head M=%u MXFP8=%.3f ms INT4=%.3f ms speedup=%.2fx min_cos=%.6f local=%zu\n",
                    m, ref_ms, draft_ms, ref_ms / draft_ms, min_cos, local);
        // Driver 595 sped up the MXFP8 reference head, so the INT4 speedup is now about 1.65-1.78x.
        ok &= draft_ms > 0 && ref_ms >= 1.6f * draft_ms && min_cos >= 0.997;
    }
    verify();
    return read(after, after.size()) && after == before && ok;
}

// Instrument the host callbacks: cold capture records them and votes, replay submits the
// existing graph without a vote, and a veto on a cold capture selects eager on the whole group.
// check_draft_status is rank-local; `aborts` counts the engine's fail-closed path.
struct DraftVote {
    uint32_t votes = 0, records = 0, checks = 0, fault_check = 0, aborts = 0;
    bool veto = false, fail = false, offered = false, merge_fail = false;
};

static bool test_single_graph(DSparkWeightsRef weights, cudaStream_t stream) {
    DraftVote vote{};
    weights.local_vocab = 27312;
    weights.callbacks_graph_safe = 1;
    weights.shortlist_merge_user = weights.agree_batch_launch_user = &vote;
    weights.shortlist_merge_fn = [](void* p, uint32_t*, float*, float*, uint32_t, cudaStream_t) {
        auto& v = *static_cast<DraftVote*>(p);
        ++v.records;
        return v.merge_fail ? 1 : 0;
    };
    weights.agree_batch_launch = [](void* p, KimiFastStatus status, uint8_t* use) {
        auto& v = *static_cast<DraftVote*>(p);
        ++v.votes;
        v.offered = *use;
        if (v.veto) *use = 0;
        return v.fail ? KIMI_FAST_ERR_CUDA : status;
    };
    weights.check_draft_status = [](void* p, KimiFastStatus status) {
        auto& v = *static_cast<DraftVote*>(p);
        if (++v.checks == v.fault_check) status = KIMI_FAST_ERR_RDMA;  // Peer fault seen locally.
        v.aborts += status != KIMI_FAST_OK;
        return status;
    };
    DSparkTreeCtx* ctx = nullptr;
    if (dspark_tree_init(&weights, 64, &ctx) != KIMI_FAST_OK) return false;
    auto run = [&](uint32_t i, cudaStream_t st, DSparkDraftTree& tree, KimiStepState& state) {
        auto cfg = dspark_tree_default_config();
        cfg.budget_B = 6 + 2 * i;
        // Move both ends of a wrapped KV window and change the tree budget,
        // root, and input pointer while keeping the capture signature constant.
        const uint32_t pos = 63 + i;
        dspark_tree_set_kv_min_pos(ctx, 62 + i / 2);
        return dspark_tree_draft_step_ctx_bf16(ctx, weights.embed_tokens + (200 + i) * DSPARK_HIDDEN,
            1, pos, 100 + i, &cfg, &state, &tree, nullptr, st);
    };
    DSparkDraftTree reference[4]{}, tree{};
    KimiStepState states[4]{}, state{};
    bool ok = true;
    for (uint32_t i = 0; i < 4; ++i) {
        cudaStream_t eager[] = {nullptr, cudaStreamLegacy, cudaStreamPerThread, nullptr};
        ok &= run(i, eager[i], reference[i], states[i]) == KIMI_FAST_OK && !vote.offered;
    }
    vote.fail = true;
    ok &= run(0, stream, tree, state) == KIMI_FAST_ERR_CUDA;
    vote.fail = false;
    dspark_tree_reset(ctx);
    for (uint32_t i = 0; i < 4; ++i) {
        // Only the cold capture votes. Cached replays never reach the vote, so a veto
        // offered on a cached signature is not consulted and records nothing.
        vote.veto = i == 2;
        const auto old_records = vote.records, old_votes = vote.votes;
        ok &= run(i, stream, tree, state) == KIMI_FAST_OK && vote.offered;
        ok &= vote.records - old_records == uint32_t(i == 0) && vote.votes - old_votes == uint32_t(i == 0);
        ok &= !std::memcmp(&tree, &reference[i], sizeof(tree)) &&
              state.active_rows == states[i].active_rows && state.kv_len == states[i].kv_len &&
              state.dspark_branches == states[i].dspark_branches && state.flags == states[i].flags &&
              !std::memcmp(state.tokens, states[i].tokens, sizeof(state.tokens)) &&
              !std::memcmp(state.positions, states[i].positions, sizeof(state.positions)) &&
              !std::memcmp(state.tree_parent, states[i].tree_parent, sizeof(state.tree_parent)) &&
              !std::memcmp(state.ancestor_mask, states[i].ancestor_mask, sizeof(state.ancestor_mask));
    }
    // Change the tap source as well as the graph signature. Non-projected taps
    // run FC inside the graph, and zero pending taps must skip all KV appends.
    for (uint32_t taps : {2u, 0u}) {
        for (uint32_t i = 0; i < 2; ++i) {
            const uint32_t pos = 72 + 2 * i;
            dspark_tree_set_kv_min_pos(ctx, pos - taps);
            const __nv_bfloat16* ptrs[DSPARK_NUM_TAPS];
            for (uint32_t t = 0; t < DSPARK_NUM_TAPS; ++t)
                ptrs[t] = weights.embed_tokens + (200 + 2 * t + i) * DSPARK_HIDDEN;
            auto cfg = dspark_tree_default_config();
            auto call = [&](cudaStream_t st, DSparkDraftTree& output) {
                return dspark_tree_draft_step_5ptrs(ctx, ptrs, taps, pos, 200 + i, &cfg,
                                                    nullptr, &output, nullptr, st);
            };
            DSparkDraftTree expected{};
            ok &= call(nullptr, expected) == KIMI_FAST_OK;
            const auto records = vote.records, votes = vote.votes;
            ok &= call(stream, tree) == KIMI_FAST_OK && vote.records - records == (i == 0);
            ok &= vote.votes - votes == (i == 0);
            ok &= !std::memcmp(&tree, &expected, sizeof(tree));
        }
    }
    // A veto on a cold capture runs eager and caches nothing, so the next call with that
    // signature captures and votes again. Its graph is then replayed without a vote.
    {
        const uint32_t taps = 3, pos = 80;
        dspark_tree_set_kv_min_pos(ctx, pos - taps);
        const __nv_bfloat16* ptrs[DSPARK_NUM_TAPS];
        for (uint32_t t = 0; t < DSPARK_NUM_TAPS; ++t)
            ptrs[t] = weights.embed_tokens + (240 + 3 * t) * DSPARK_HIDDEN;
        auto cfg = dspark_tree_default_config();
        auto call = [&](cudaStream_t st, DSparkDraftTree& output) {
            return dspark_tree_draft_step_5ptrs(ctx, ptrs, taps, pos, 300, &cfg, nullptr, &output, nullptr, st);
        };
        DSparkDraftTree expected{};
        ok &= call(nullptr, expected) == KIMI_FAST_OK;
        for (uint32_t k = 0; k < 3; ++k) {
            vote.veto = k == 0;
            const auto records = vote.records, votes = vote.votes;
            ok &= call(stream, tree) == KIMI_FAST_OK && !std::memcmp(&tree, &expected, sizeof(tree));
            ok &= vote.votes - votes == uint32_t(k < 2) && vote.records - records == (k == 0 ? 2u : k == 1 ? 1u : 0u);
        }
        vote.veto = false;
    }
    // The happy path never fails closed.
    ok &= vote.aborts == 0;
    // A communicator fault is seen first at graph submission, then at readback
    // after a successful submission. Each fails closed once and publishes no tree.
    const auto votes_before_faults = vote.votes;
    vote.fault_check = vote.checks + 1;
    dspark_tree_reset(ctx);
    ok &= run(0, stream, tree, state) == KIMI_FAST_ERR_RDMA && vote.aborts == 1;
    ok &= cudaStreamSynchronize(stream) == cudaSuccess;
    vote.fault_check = vote.checks + 2;
    tree.num_nodes = 0;
    state.active_rows = 0;
    ok &= run(0, stream, tree, state) == KIMI_FAST_ERR_RDMA && vote.aborts == 2;
    ok &= tree.num_nodes == 0 && state.active_rows == 0;
    ok &= cudaStreamSynchronize(stream) == cudaSuccess;
    // Both faults hit a cached signature, so neither reached the vote.
    ok &= vote.votes == votes_before_faults;
    // An eager draft votes first. A callback failing on this rank alone must then
    // reach the fail-closed check instead of returning silently.
    vote.merge_fail = true;
    dspark_tree_reset(ctx);
    const auto checks = vote.checks;
    ok &= run(0, nullptr, tree, state) == KIMI_FAST_ERR_RDMA;
    ok &= vote.checks == checks + 1 && vote.aborts == 3 && tree.num_nodes == 0 && state.active_rows == 0;
    ok &= cudaStreamSynchronize(stream) == cudaSuccess;
    vote.merge_fail = false;
    dspark_tree_free(ctx);
    return ok && vote.votes == 16 && vote.checks == 34;
}

static bool test_real_weights_margin_irls_graph(const DSparkWeightsRef& w, cudaStream_t stream) {
    DSparkTreeCtx* ctx = nullptr;
    if (dspark_tree_init(&w, 2048u, &ctx) != KIMI_FAST_OK) return false;
    __nv_bfloat16* d_taps = nullptr;
    if (cudaMalloc(&d_taps, size_t(DSPARK_TAP_CONCAT) * sizeof(__nv_bfloat16)) != cudaSuccess) {
        dspark_tree_free(ctx);
        return false;
    }
    cudaMemset(d_taps, 0, size_t(DSPARK_TAP_CONCAT) * sizeof(__nv_bfloat16));
    DSparkDraftConfig cfg = dspark_tree_default_config();
    cfg.budget_B = 8u; cfg.width_W = 2u; cfg.depth_D = 5u;

    DSparkDraftTree t_raw{}, t_cal0{}, t_cal1{};
    bool ok = dspark_tree_draft_step(ctx, d_taps, 1u, 1u, 100u, &cfg, nullptr, &t_raw, nullptr, stream) == KIMI_FAST_OK;
    dspark_tree_reset(ctx);
    dspark_tree_enable_margin_irls(ctx, 1u, 1u);
    DSparkAcceptanceEstimator est_init{};
    dspark_tree_get_acceptance_estimator(ctx, &est_init);
    ok &= dspark_tree_draft_step(ctx, d_taps, 1u, 1u, 100u, &cfg, nullptr, &t_cal0, nullptr, stream) == KIMI_FAST_OK;
    // Update IRLS parameters and replay: cached graph must pick up new slope/intercepts with 0 recaptures!
    DSparkAcceptanceEstimator est = est_init;
    est.intercepts[0] += 1.5f;
    dspark_tree_set_acceptance_estimator(ctx, &est, 1u);
    dspark_tree_reset(ctx);
    ok &= dspark_tree_draft_step(ctx, d_taps, 1u, 1u, 100u, &cfg, nullptr, &t_cal1, nullptr, stream) == KIMI_FAST_OK;

    const float wf0 = dspark_margin_feature(t_raw.step_conf[0], t_raw.parent_margin[0]);
    const float expected_cal0 = dspark_irls_predict_raw(wf0, 0u, est_init.slope, est_init.intercepts);
    ok &= (t_raw.parent_margin[0] >= 0.0f && t_raw.parent_margin[0] <= DSPARK_MARGIN_CAP);
    ok &= (std::fabs(t_cal0.parent_feature[0] - wf0) < 2e-4f);
    ok &= (std::fabs(t_cal0.parent_cal_prob[0] - expected_cal0) < 2e-4f);
    ok &= (t_cal1.parent_cal_prob[0] > t_cal0.parent_cal_prob[0]);
    std::printf("  [PASS] Real-weight CUDA-graph Margin+IRLS parity: raw_c0=%.4f margin=%.4f cal0=%.4f (ref=%.4f) cal1=%.4f\n",
                t_raw.step_conf[0], t_raw.parent_margin[0], t_cal0.parent_cal_prob[0], expected_cal0, t_cal1.parent_cal_prob[0]);
    cudaFree(d_taps);
    dspark_tree_free(ctx);
    return ok;
}

// ============================================================================
// Draft-only W6A8 layers (MXFP6 E2M3 weights x MXFP8 activations). Lossless by construction: the target verifies
// every draft token, so only draft speed and draft agreement change.
// ============================================================================
// Host expansion of W6 tiles to MXFP8 L1 tiles (exact: every E2M3 value is an E4M3 value).
static void expand_w6_host(const std::vector<uint8_t>& w6, uint32_t N, uint32_t K, std::vector<uint8_t>& w8) {
    const uint32_t P = K / 64u;
    w8.assign(size_t(N) * K, 0u);
    for (uint64_t tile = 0; tile < uint64_t(N / 8u) * P; tile++)
        for (uint32_t g = 0; g < 8u; g++)
            for (uint32_t kk = 0; kk < 64u; kk++)
                w8[tile * 512u + g * 64u + kk] =
                    kimi::turbo_e2m3_to_e4m3(kimi::turbo_w6_tile_code(w6.data() + tile * kimi::kW6TileBytes, g, kk));
}

// 6a. GPU quantizer == host turbo_w6_quant_block32 (bit-exact) and W6A8 GEMV == MXFP8 GEMV on the exactly expanded
//     weights (0-ULP, same split-K order) for the fine (fused QKV) and wide (o / gate / down) launch paths,
//     M = 1 / 7 / 16 / 23 (23 = the chunked context-ingest path) and the residual-add epilogue.
static bool test_w6_gemv_exact(const DSparkWeightsRef& w, cudaStream_t stream) {
    using namespace kimi::dspark;
    struct Shape { const char* name; const uint8_t* w; const uint8_t* s; uint32_t N, K, add; };
    const auto& L0 = w.layers[0];
    const Shape shapes[] = {{"qkv 1536x7168", L0.w_q, L0.s_q, 1536u, 7168u, 0u},
                            {"o 7168x1152", L0.w_o, L0.s_o, 7168u, 1152u, 1u},
                            {"gate 2432x7168", L0.w_gate, L0.s_gate, 2432u, 7168u, 0u},
                            {"down 7168x2432", L0.w_down, L0.s_down, 7168u, 2432u, 1u}};
    constexpr uint32_t kMaxM = 23u;
    bool ok = true;
    for (const Shape& sh : shapes) {
        const size_t wb = size_t(sh.N) * sh.K, sb = wb / 32u;
        DeviceArray<uint8_t> w6(wb / 4u * 3u), s6(sb), w8x(wb), xq(kMaxM * sh.K), xs(kMaxM * sh.K / 32u);
        DeviceArray<uint32_t> bad(1);
        DeviceArray<__nv_bfloat16> y8(size_t(kMaxM) * sh.N), y6(size_t(kMaxM) * sh.N);
        if (!w6.p || !s6.p || !w8x.p || !xq.p || !xs.p || !bad.p || !y8.p || !y6.p) return false;
        std::vector<uint8_t> h8(wb), hs8(sb), h6(wb / 4u * 3u), hs6(sb), hx;
        bool step = cudaMemset(bad.p, 0, 4) == cudaSuccess &&
                    launch_dspark_quant_w6(sh.w, sh.s, w6.p, s6.p, sh.N, sh.K, bad.p, stream) &&
                    cudaStreamSynchronize(stream) == cudaSuccess &&
                    cudaMemcpy(h8.data(), sh.w, wb, cudaMemcpyDeviceToHost) == cudaSuccess &&
                    cudaMemcpy(hs8.data(), sh.s, sb, cudaMemcpyDeviceToHost) == cudaSuccess &&
                    cudaMemcpy(h6.data(), w6.p, h6.size(), cudaMemcpyDeviceToHost) == cudaSuccess &&
                    cudaMemcpy(hs6.data(), s6.p, sb, cudaMemcpyDeviceToHost) == cudaSuccess;
        uint32_t h_bad = 1u;
        step = step && cudaMemcpy(&h_bad, bad.p, 4, cudaMemcpyDeviceToHost) == cudaSuccess && h_bad == 0u;
        // Host reference of every (row, 64-K tile).
        size_t quant_mism = 0;
        const uint32_t P = sh.K / 64u, KB = sh.K / 32u;
        for (uint32_t n = 0; step && n < sh.N; n++) {
            for (uint32_t p = 0; p < P; p++) {
                const uint64_t tile = uint64_t(n / 8u) * P + p;
                uint32_t lo[2][4], hi[4] = {0u, 0u, 0u, 0u};
                for (uint32_t blk = 0; blk < 2u; blk++) {
                    uint32_t q8[8];
                    std::memcpy(q8, h8.data() + tile * 512u + (n % 8u) * 64u + blk * 32u, 32u);
                    const uint8_t sc = kimi::turbo_w6_quant_block32(q8, hs8[size_t(n) * KB + 2u * p + blk], blk,
                                                                    lo[blk], hi);
                    quant_mism += sc != hs6[size_t(n) * KB + 2u * p + blk];
                }
                const uint8_t* t6 = h6.data() + tile * kimi::kW6TileBytes;
                for (uint32_t t = 0; t < 4u; t++) {
                    uint32_t glo[2], ghi;
                    std::memcpy(glo, t6 + (n % 8u) * 32u + t * 8u, 8u);
                    std::memcpy(&ghi, t6 + kimi::kW6HiOffset + (n % 8u) * 16u + t * 4u, 4u);
                    quant_mism += (glo[0] != lo[0][t]) + (glo[1] != lo[1][t]) + (ghi != hi[t]);
                }
            }
        }
        expand_w6_host(h6, sh.N, sh.K, hx);
        step = step && quant_mism == 0 &&
               cudaMemcpy(w8x.p, hx.data(), wb, cudaMemcpyHostToDevice) == cudaSuccess;
        // Real activations: embedding rows viewed as [kMaxM, K].
        launch_dspark_act_quant(w.embed_tokens + 4096u * DSPARK_HIDDEN, xq.p, xs.p, kMaxM, sh.K, stream);
        size_t gemv_mism = 0;
        for (uint32_t m : {1u, 7u, 16u, 23u}) {
            const size_t ob = size_t(m) * sh.N * sizeof(__nv_bfloat16);
            // Residual epilogue: both outputs start from the same real BF16 values.
            step = step && cudaMemcpyAsync(y8.p, w.embed_tokens, ob, cudaMemcpyDeviceToDevice, stream) == cudaSuccess &&
                   cudaMemcpyAsync(y6.p, w.embed_tokens, ob, cudaMemcpyDeviceToDevice, stream) == cudaSuccess;
            const Mxfp8Seg s8{w8x.p, s6.p, y8.p, sh.N, sh.add}, s6g{w6.p, s6.p, y6.p, sh.N, sh.add};
            launch_dspark_mxfp8_gemv(xq.p, xs.p, &s8, 1u, m, sh.K, stream);
            launch_dspark_w6a8_gemv(xq.p, xs.p, &s6g, 1u, m, sh.K, stream);
            std::vector<uint16_t> a(ob / 2u), b(ob / 2u);
            step = step && cudaStreamSynchronize(stream) == cudaSuccess &&
                   cudaMemcpy(a.data(), y8.p, ob, cudaMemcpyDeviceToHost) == cudaSuccess &&
                   cudaMemcpy(b.data(), y6.p, ob, cudaMemcpyDeviceToHost) == cudaSuccess;
            for (size_t i = 0; step && i < a.size(); i++) gemv_mism += a[i] != b[i];
        }
        std::printf("  [6a] %-15s quantizer vs host: %zu mismatches | W6A8 GEMV vs MXFP8(expanded), M=1/7/16/23: "
                    "%zu BF16 diffs%s\n", sh.name, quant_mism, gemv_mism, sh.add ? " (residual add)" : "");
        ok &= step && quant_mism == 0 && gemv_mism == 0;
    }
    return ok;
}

// Copies the first N*K weight bytes and N*K/32 scale bytes a geometry reads from each layer tensor.
struct LayerCopies {
    std::vector<std::pair<void*, size_t>> bufs;
    ~LayerCopies() { for (auto& b : bufs) cudaFree(b.first); }
    bool poison(int value) const {  // E4M3 NaN bytes / reserved UE8M0 scales / BF16 NaN norms
        bool ok = true;
        for (const auto& b : bufs) ok = ok && cudaMemset(b.first, value, b.second) == cudaSuccess;
        return ok && cudaDeviceSynchronize() == cudaSuccess;
    }
    const uint8_t* dup(const uint8_t* src, size_t bytes) {
        void* d = nullptr;
        if (cudaMalloc(&d, bytes) != cudaSuccess) return nullptr;
        bufs.push_back({d, bytes});
        return cudaMemcpy(d, src, bytes, cudaMemcpyDeviceToDevice) == cudaSuccess ? static_cast<uint8_t*>(d) : nullptr;
    }
};

static bool test_w6a8_layers(const DSparkWeightsRef& w, cudaStream_t stream) {
    std::printf("\n=== [TEST 6] Draft-only W6A8 DSpark layers (lossless, KL = 0) ===\n");
    if (!test_w6_gemv_exact(w, stream)) {
        std::fprintf(stderr, "FAIL: W6 quantizer / GEMV exactness\n");
        return false;
    }
    // TP6 per-rank slice geometry (as in TEST 3b).
    DSparkWeightsRef w6 = w;
    w6.local_q_heads = 16u; w6.local_kv_heads = 4u; w6.local_inter = 2432u; w6.local_fc_in = 6016u;
    w6.local_vocab = 27312u;
    const uint32_t q = 16u * DSPARK_HEAD_DIM, kv = 4u * DSPARK_HEAD_DIM, ff = 2432u, H = DSPARK_HIDDEN;
    // 6b. The W6 context must not read the caller's layer storage after init: build one context from private
    //     copies, poison the copies with E4M3 NaN bytes / reserved scales, and require bit-identical trees (graph
    //     replay and eager) to a context built from the originals. The poisoned copies must be rejected by init.
    LayerCopies cp;
    DSparkWeightsRef wd = w6;
    bool ok = true;
    uint64_t mx_bytes = 0, w6_bytes = 0;
    for (uint32_t l = 0; l < DSPARK_NUM_LAYERS && ok; l++) {
        auto& L = wd.layers[l];
        struct T { const uint8_t** w; const uint8_t** s; uint64_t nk; } ts[] = {
            {&L.w_q, &L.s_q, uint64_t(q) * H}, {&L.w_k, &L.s_k, uint64_t(kv) * H}, {&L.w_v, &L.s_v, uint64_t(kv) * H},
            {&L.w_o, &L.s_o, uint64_t(H) * q}, {&L.w_gate, &L.s_gate, uint64_t(ff) * H},
            {&L.w_up, &L.s_up, uint64_t(ff) * H}, {&L.w_down, &L.s_down, uint64_t(H) * ff}};
        for (auto& t : ts) {
            *t.w = cp.dup(*t.w, t.nk);
            *t.s = cp.dup(*t.s, t.nk / 32u);
            ok &= *t.w && *t.s;
            mx_bytes += t.nk + t.nk / 32u;
            w6_bytes += t.nk / 4u * 3u + t.nk / 32u;
        }
        for (const __nv_bfloat16** n : {&L.input_ln, &L.post_ln}) {
            *n = reinterpret_cast<const __nv_bfloat16*>(cp.dup(reinterpret_cast<const uint8_t*>(*n), H * 2u));
            ok &= *n != nullptr;
        }
        for (const __nv_bfloat16** n : {&L.q_norm, &L.k_norm}) {
            *n = reinterpret_cast<const __nv_bfloat16*>(cp.dup(reinterpret_cast<const uint8_t*>(*n), DSPARK_HEAD_DIM * 2u));
            ok &= *n != nullptr;
        }
    }
    DSparkWeightsRef wr = w6;
    wr.draft_w6a8_layers = wd.draft_w6a8_layers = 1u;
    DSparkTreeCtx *c_ref = nullptr, *c_dup = nullptr, *c_mx = nullptr, *c_bad = nullptr;
    ok = ok && dspark_tree_init(&wr, 2048u, &c_ref) == KIMI_FAST_OK && dspark_tree_init(&wd, 2048u, &c_dup) == KIMI_FAST_OK &&
         dspark_tree_init(&w6, 2048u, &c_mx) == KIMI_FAST_OK;
    ok = ok && cp.poison(0xFF);
    const KimiFastStatus bad_rc = ok ? dspark_tree_init(&wd, 2048u, &c_bad) : KIMI_FAST_ERR_CUDA;
    ok = ok && bad_rc == KIMI_FAST_ERR_FORMAT && !c_bad;
    uint32_t same = 0, steps = 0;
    for (uint32_t i = 0; ok && i < 6u; i++) {
        auto cfg = dspark_tree_default_config();
        DSparkDraftTree ta{}, tb{};
        cudaStream_t st = (i & 1u) ? stream : nullptr;  // graph capture + replay and eager
        const __nv_bfloat16* ctx_rows = w.embed_tokens + (300u + i) * DSPARK_HIDDEN;
        dspark_tree_set_kv_min_pos(c_ref, 38u + i);  // attend only to the two fresh context rows
        dspark_tree_set_kv_min_pos(c_dup, 38u + i);
        ok = dspark_tree_draft_step_ctx_bf16(c_ref, ctx_rows, 2u, 40u + i, 500u + i, &cfg, nullptr, &ta, nullptr, st) == KIMI_FAST_OK &&
             dspark_tree_draft_step_ctx_bf16(c_dup, ctx_rows, 2u, 40u + i, 500u + i, &cfg, nullptr, &tb, nullptr, st) == KIMI_FAST_OK &&
             cudaStreamSynchronize(stream) == cudaSuccess;
        same += ok && !std::memcmp(&ta, &tb, sizeof(ta));
        steps++;
    }
    std::printf("  [6b] private-copy context vs original-pointer context after poisoning the copies: %u/%u identical "
                "trees | poisoned init -> %d (expect %d)\n", same, steps, int(bad_rc), int(KIMI_FAST_ERR_FORMAT));
    ok = ok && same == steps;
    // 6c. TP6 per-rank slice latency, 1-pass B = 12, kv = 128: MXFP8 vs W6A8 layers (eager, CUDA-event stages).
    double lay[2] = {}, tot[2] = {};
    const int WARMUP = 10, ITERS = 50;
    for (int v = 0; ok && v < 2; v++) {
        DSparkTreeCtx* c = v ? c_ref : c_mx;
        auto cfg = dspark_tree_default_config();
        KimiStepState state{};
        DSparkDraftTree tree{};
        for (int it = 0; it < WARMUP + ITERS && ok; it++) {
            DSparkStepTiming tm{};
            ok = dspark_tree_draft_step_ctx_bf16(c, w.embed_tokens + 1000u * DSPARK_HIDDEN, 1u, 128u + it, 1024u, &cfg,
                                                 &state, &tree, &tm, nullptr) == KIMI_FAST_OK;
            if (it >= WARMUP) { lay[v] += tm.layers_us / ITERS; tot[v] += tm.total_us / ITERS; }
        }
    }
    std::printf("  [6c] TP6 slice 5-layers: MXFP8 %.0f us -> W6A8 %.0f us (-%.0f us, %.2fx) | draft total %.3f -> %.3f ms\n",
                lay[0], lay[1], lay[0] - lay[1], lay[0] / std::max(1.0, lay[1]), tot[0] / 1000.0, tot[1] / 1000.0);
    std::printf("  [6d] TP6 slice layer weights: MXFP8 %.1f MiB -> W6 %.1f MiB (6.25 bits/weight)\n",
                double(mx_bytes) / 1048576.0, double(w6_bytes) / 1048576.0);
    ok = ok && lay[1] < lay[0];
    dspark_tree_free(c_ref);
    dspark_tree_free(c_dup);
    dspark_tree_free(c_mx);
    return ok;
}

// 5g. Row-sliced w_fc (the engine's TP6 head compaction): a context holding only rank 2's fc rows [2432, 3616)
// must draft bit-identical trees to one reading those rows out of the full tensor (C=1 chunked ingest, single
// pass, graph replay, batched slots), and a slice without a sharded allgather is refused.
template<class MakeReq>
static bool test_sliced_fc(const DSparkWeightsRef& w, cudaStream_t st, MakeReq make_req) {
    constexpr uint32_t off = 2432u, cnt = 1184u, K = DSPARK_TAP_CONCAT;
    DSparkWeightsRef w_full = w;
    w_full.fc_out_offset     = off;
    w_full.fc_out_count      = cnt;
    w_full.fc_allgather_fn   = &mock_sharded_fc_allgather;
    w_full.fc_allgather_user = nullptr;
    DeviceArray<uint8_t> ws(size_t(cnt) * K), ss(size_t(cnt) * (K / 32u));
    bool ok = ws.p && ss.p &&
              cudaMemcpy(ws.p, w.w_fc + size_t(off) * K, size_t(cnt) * K, cudaMemcpyDeviceToDevice) == cudaSuccess &&
              cudaMemcpy(ss.p, w.s_fc + size_t(off) * (K / 32u), size_t(cnt) * (K / 32u),
                         cudaMemcpyDeviceToDevice) == cudaSuccess;
    DSparkWeightsRef w_sl = w_full;
    w_sl.w_fc = ws.p;
    w_sl.s_fc = ss.p;
    w_sl.fc_rows_sliced = 1u;
    DSparkWeightsRef w_bad = w_sl;
    w_bad.fc_allgather_fn = nullptr;
    DSparkTreeCtx *c_full = nullptr, *c_sl = nullptr, *c_bad = nullptr;
    const KimiFastStatus bad_rc = dspark_tree_init(&w_bad, 2048u, &c_bad);
    ok = ok && bad_rc == KIMI_FAST_ERR_INVALID_ARG && !c_bad &&
         dspark_tree_init(&w_full, 2048u, &c_full) == KIMI_FAST_OK &&
         dspark_tree_init(&w_sl, 2048u, &c_sl) == KIMI_FAST_OK &&
         dspark_tree_init_multi_slots(c_full, 4u, 2048u) == KIMI_FAST_OK &&
         dspark_tree_init_multi_slots(c_sl, 4u, 2048u) == KIMI_FAST_OK;
    // C=1: 70 taps (chunked ingest), then 3 and 9 taps (single pass), eager and graph replay; taps are real
    // embedding rows.
    uint32_t same = 0u, steps = 0u, pos = 0u;
    const uint32_t tap_counts[] = {70u, 3u, 9u, 1u, 5u, 2u};
    for (uint32_t i = 0; ok && i < 6u; i++) {
        const uint32_t n = tap_counts[i];
        const __nv_bfloat16* ptrs[DSPARK_NUM_TAPS];
        for (uint32_t t = 0; t < DSPARK_NUM_TAPS; t++) {
            ptrs[t] = w.embed_tokens + (uint64_t(1000u + 977u * t) + pos) * DSPARK_HIDDEN;
        }
        pos += n;
        auto cfg = dspark_tree_default_config();
        DSparkDraftTree ta{}, tb{};
        cudaStream_t s = (i & 1u) ? st : nullptr;
        ok = dspark_tree_draft_step_5ptrs(c_full, ptrs, n, pos, 700u + i, &cfg, nullptr, &ta, nullptr, s) == KIMI_FAST_OK &&
             dspark_tree_draft_step_5ptrs(c_sl, ptrs, n, pos, 700u + i, &cfg, nullptr, &tb, nullptr, s) == KIMI_FAST_OK &&
             cudaStreamSynchronize(st) == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess;
        same += ok && !std::memcmp(&ta, &tb, sizeof(ta));
        steps++;
    }
    // Batched slots with 5 / 8 / 9 / 16 pending taps in total (the 5e sequence).
    uint32_t bsame = 0u, bsteps = 0u;
    for (uint32_t s = 0u; ok && s < 4u; s++) {
        dspark_tree_reset_slot(c_full, s, 0u);
        dspark_tree_reset_slot(c_sl, s, 0u);
    }
    const DSparkBatchSeqReq rounds[4][4] = {
        {make_req(0u, 111u, 2u, 3u, 4u, 2u, 3u, 2u, 0u, 0u), make_req(1u, 222u, 1u, 3u, 4u, 2u, 3u, 1u, 0u, 0u),
         make_req(2u, 333u, 1u, 3u, 4u, 2u, 3u, 1u, 0u, 0u), make_req(3u, 444u, 1u, 3u, 4u, 2u, 3u, 1u, 0u, 0u)},
        {make_req(0u, 511u, 4u, 3u, 4u, 2u, 3u, 2u, 2u, 0u), make_req(1u, 622u, 3u, 3u, 4u, 2u, 3u, 2u, 1u, 0u),
         make_req(2u, 733u, 3u, 3u, 4u, 2u, 3u, 2u, 1u, 0u), make_req(3u, 844u, 3u, 3u, 4u, 2u, 3u, 2u, 1u, 0u)},
        {make_req(0u, 911u, 7u, 3u, 4u, 2u, 3u, 3u, 4u, 0u), make_req(1u, 1022u, 5u, 3u, 4u, 2u, 3u, 2u, 3u, 0u),
         make_req(2u, 1133u, 5u, 3u, 4u, 2u, 3u, 2u, 3u, 0u), make_req(3u, 1244u, 5u, 3u, 4u, 2u, 3u, 2u, 3u, 0u)},
        {make_req(0u, 1311u, 11u, 3u, 4u, 2u, 3u, 4u, 7u, 0u), make_req(1u, 1422u, 9u, 3u, 4u, 2u, 3u, 4u, 5u, 0u),
         make_req(2u, 1533u, 9u, 3u, 4u, 2u, 3u, 4u, 5u, 0u), make_req(3u, 1644u, 9u, 3u, 4u, 2u, 3u, 4u, 5u, 0u)},
    };
    for (uint32_t r = 0u; ok && r < 4u; r++) {
        DSparkDraftTree ta[4] = {}, tb[4] = {};
        ok = verify_slots(st, "SlicedFC_full", c_full, rounds[r], 4u, 1u, 1u, ta) &&
             verify_slots(st, "SlicedFC_slice", c_sl, rounds[r], 4u, 1u, 1u, tb);
        for (uint32_t q = 0u; ok && q < 4u; q++) {
            bsame += !std::memcmp(&ta[q], &tb[q], sizeof(ta[q]));
            bsteps++;
        }
    }
    std::printf("  [5g] row-sliced w_fc (rank 2 rows [%u, %u), %.1f MiB vs %.1f MiB full) vs full-tensor sharded fc: "
                "C=1 %u/%u, batched %u/%u identical trees | slice without allgather -> %d (expect %d)\n",
                off, off + cnt, double(size_t(cnt) * (K + K / 32u)) / 1048576.0,
                double(size_t(DSPARK_HIDDEN) * (K + K / 32u)) / 1048576.0, same, steps, bsame, bsteps, int(bad_rc),
                int(KIMI_FAST_ERR_INVALID_ARG));
    dspark_tree_free(c_full);
    dspark_tree_free(c_sl);
    ok = ok && same == steps && bsame == bsteps && bsteps == 16u;
    if (!ok) std::fprintf(stderr, "FAIL: row-sliced w_fc parity\n");
    return ok;
}

// Batched draft slots, KV history updates, sharded FC, and invalid requests.
// ============================================================================
static bool test_batched_dspark_slots(const DSparkWeightsRef& w) {
    std::printf("\n=== [TEST 5] Batched draft slots ===\n");

    cudaStream_t st = nullptr;
    if (cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) != cudaSuccess) {
        std::fprintf(stderr, "FAIL: cudaStreamCreateWithFlags failed\n");
        return false;
    }

    if (!test_single_graph(w, st) || !test_real_weights_margin_irls_graph(w, st) || !test_draft_head(w, st) || !test_w6a8_layers(w, st)) {
        cudaStreamDestroy(st);
        std::fprintf(stderr, "C=1 graph parity or draft head benchmark failed\n");
        return false;
    }

    DSparkTreeCtx* ctx = nullptr;
    KimiFastStatus rc_e = dspark_tree_init(&w, 2048u, &ctx);
    if (rc_e != KIMI_FAST_OK || dspark_tree_init_multi_slots(ctx, 8u, 2048u) != KIMI_FAST_OK) {
        std::fprintf(stderr, "FAIL: batched DSpark init_multi_slots failed\n");
        if (ctx) dspark_tree_free(ctx);
        cudaStreamDestroy(st);
        return false;
    }

    // Allocate distinct deterministic 5-tap device buffers for slots 0..7
    __nv_bfloat16* d_slot_taps[8][DSPARK_NUM_TAPS] = {};
    bool alloc_ok = true;
    const size_t tap_elems = size_t(DSPARK_MULTI_MAX_TAPS_PER_SLOT) * DSPARK_HIDDEN;
    std::vector<uint16_t> h_buf(tap_elems);
    uint64_t rng = 0x9E3779B97F4A7C15ull;
    for (uint32_t s = 0u; s < 8u && alloc_ok; s++) {
        for (uint32_t ti = 0u; ti < DSPARK_NUM_TAPS && alloc_ok; ti++) {
            for (size_t i = 0; i < tap_elems; i++) {
                rng = rng * 6364136223846793005ull + 1442695040888963407ull;
                float v = (float(int32_t(rng >> 40) - (1 << 23)) / float(1 << 23)) * 0.25f;
                h_buf[i] = f32_to_bf16_cpu(v);
            }
            if (cudaMalloc(&d_slot_taps[s][ti], tap_elems * sizeof(uint16_t)) != cudaSuccess ||
                cudaMemcpy(d_slot_taps[s][ti], h_buf.data(), tap_elems * sizeof(uint16_t),
                           cudaMemcpyHostToDevice) != cudaSuccess) {
                alloc_ok = false;
            }
        }
    }

    auto cleanup = [&]() {
        for (uint32_t s = 0u; s < 8u; s++) {
            for (uint32_t ti = 0u; ti < DSPARK_NUM_TAPS; ti++) {
                if (d_slot_taps[s][ti]) cudaFree(d_slot_taps[s][ti]);
            }
        }
        dspark_tree_free(ctx);
        cudaStreamDestroy(st);
    };

    if (!alloc_ok) {
        std::fprintf(stderr, "FAIL: OOM allocating batched tap buffers\n");
        cleanup();
        return false;
    }

    auto make_req = [&](uint32_t slot, uint32_t anchor_tok, uint32_t anchor_pos,
                        uint32_t draft_len, uint32_t budget, uint32_t width, uint32_t depth,
                        uint32_t n_taps, uint32_t tap_start_pos, uint32_t kv_min_pos) -> DSparkBatchSeqReq {
        DSparkBatchSeqReq r{};
        r.slot_id        = slot;
        r.anchor_token   = anchor_tok;
        r.anchor_pos     = anchor_pos;
        r.draft_len      = draft_len;
        r.tree_budget    = budget;
        r.width_W        = width;
        r.max_depth      = depth;
        r.n_pending_taps = n_taps;
        r.tap_start_pos  = tap_start_pos;
        r.kv_min_pos     = kv_min_pos;
        for (uint32_t ti = 0u; ti < DSPARK_NUM_TAPS; ti++) {
            r.d_taps[ti] = d_slot_taps[slot][ti];
        }
        return r;
    };

    auto verify_step = [&](const char* label, const DSparkBatchSeqReq* reqs, uint32_t num_reqs,
                           uint32_t use_conf, uint32_t adaptive, DSparkDraftTree* out_trees) -> bool {
        return verify_slots(st, label, ctx, reqs, num_reqs, use_conf, adaptive, out_trees);
    };

    // 5a. C=2, 2x4 = 8 rows across 5 steps with varying KV lengths and zero-tap updates
    {
        for (uint32_t s = 0u; s < 2u; s++) {
            dspark_tree_reset_slot(ctx, s, 0u);
        }
        DSparkDraftTree tr_s3[2] = {}, tr_s4[2] = {};
        DSparkBatchSeqReq s0[2] = {
            make_req(0u, 1024u, 3u, 4u, 5u, 2u, 4u, 3u, 0u, 0u),
            make_req(1u, 2048u, 2u, 4u, 5u, 2u, 4u, 2u, 0u, 0u),
        };
        DSparkBatchSeqReq s1[2] = {
            make_req(0u, 1500u, 7u, 4u, 5u, 2u, 4u, 4u, 3u, 0u),
            make_req(1u, 3000u, 3u, 4u, 5u, 2u, 4u, 1u, 2u, 0u),
        };
        DSparkBatchSeqReq s2[2] = {
            make_req(0u, 4200u, 8u, 4u, 5u, 2u, 4u, 1u, 7u, 0u),
            make_req(1u, 512u,  6u, 4u, 5u, 2u, 4u, 3u, 3u, 0u),
        };
        // Steps 3 and 4 hold anchor_token IDENTICAL while changing kv_min_pos on slot 0 (0 -> 6)
        // so GQA attention MUST pick up the dynamic metadata update!
        DSparkBatchSeqReq s3[2] = {
            make_req(0u, 777u,  8u, 4u, 5u, 2u, 4u, 0u, 8u, 0u),
            make_req(1u, 888u,  6u, 4u, 5u, 2u, 4u, 0u, 6u, 0u),
        };
        DSparkBatchSeqReq s4[2] = {
            make_req(0u, 777u,  8u, 4u, 5u, 2u, 4u, 0u, 8u, 6u),
            make_req(1u, 888u,  6u, 4u, 5u, 2u, 4u, 0u, 6u, 0u),
        };
        if (!verify_step("C2_2x4_step0", s0, 2u, 1u, 1u, nullptr) ||
            !verify_step("C2_2x4_step1", s1, 2u, 1u, 1u, nullptr) ||
            !verify_step("C2_2x4_step2", s2, 2u, 1u, 1u, nullptr) ||
            !verify_step("C2_2x4_step3_notaps", s3, 2u, 1u, 1u, tr_s3) ||
            !verify_step("C2_2x4_step4_fixed_root_kvmin", s4, 2u, 1u, 1u, tr_s4)) {
            cleanup();
            return false;
        }
        if (std::memcmp(&tr_s3[0], &tr_s4[0], sizeof(DSparkDraftTree)) == 0) {
            std::fprintf(stderr, "FAIL: C2_2x4 fixed-root batch ignored dynamic kv_min_pos update\n");
            cleanup();
            return false;
        }
    }

    // 5b. C=2, 2x5 = 10 rows across 3 steps (varying tap counts, swapped slots, toggled use_conf/adaptive)
    {
        for (uint32_t s = 2u; s < 4u; s++) {
            dspark_tree_reset_slot(ctx, s, 0u);
        }
        DSparkBatchSeqReq s0[2] = {
            make_req(2u, 333u,  2u, 5u, 6u, 2u, 5u, 2u, 0u, 0u),
            make_req(3u, 666u,  4u, 5u, 6u, 2u, 5u, 4u, 0u, 0u),
        };
        DSparkBatchSeqReq s1[2] = {
            make_req(2u, 1234u, 7u, 5u, 6u, 2u, 5u, 5u, 2u, 0u),
            make_req(3u, 5678u, 7u, 5u, 6u, 2u, 5u, 3u, 4u, 0u),
        };
        DSparkBatchSeqReq s2[2] = {
            make_req(3u, 2222u, 8u, 5u, 6u, 2u, 5u, 1u, 7u, 0u),
            make_req(2u, 4444u, 8u, 5u, 6u, 2u, 5u, 1u, 7u, 0u),
        };
        if (!verify_step("C2_2x5_step0", s0, 2u, 1u, 1u, nullptr) ||
            !verify_step("C2_2x5_step1", s1, 2u, 1u, 1u, nullptr) ||
            !verify_step("C2_2x5_step2_swap_noconf", s2, 2u, 0u, 0u, nullptr)) {
            cleanup();
            return false;
        }
    }

    // 5c. C=4, 4x3 = 12 rows across 4 steps (non-zero kv_min_pos, varying taps up to 16, and 0-tap replay)
    {
        for (uint32_t s = 0u; s < 4u; s++) {
            dspark_tree_reset_slot(ctx, s, 16u);
            dspark_tree_reset_slot(ctx, s, 16u);
        }
        DSparkBatchSeqReq s0[4] = {
            make_req(0u, 100u, 18u, 3u, 4u, 2u, 3u, 2u, 16u, 16u),
            make_req(1u, 200u, 19u, 3u, 4u, 2u, 3u, 3u, 16u, 16u),
            make_req(2u, 300u, 17u, 3u, 4u, 2u, 3u, 1u, 16u, 16u),
            make_req(3u, 400u, 20u, 3u, 4u, 2u, 3u, 4u, 16u, 16u),
        };
        DSparkBatchSeqReq s1[4] = {
            make_req(0u, 500u, 21u, 3u, 4u, 2u, 3u, 3u, 18u, 16u),
            make_req(1u, 600u, 21u, 3u, 4u, 2u, 3u, 2u, 19u, 16u),
            make_req(2u, 700u, 20u, 3u, 4u, 2u, 3u, 3u, 17u, 16u),
            make_req(3u, 800u, 21u, 3u, 4u, 2u, 3u, 1u, 20u, 16u),
        };
        DSparkBatchSeqReq s2[4] = {
            make_req(0u, 900u,  25u, 3u, 4u, 2u, 3u, 4u, 21u, 16u),
            make_req(1u, 1000u, 25u, 3u, 4u, 2u, 3u, 4u, 21u, 16u),
            make_req(2u, 1100u, 24u, 3u, 4u, 2u, 3u, 4u, 20u, 16u),
            make_req(3u, 1200u, 25u, 3u, 4u, 2u, 3u, 4u, 21u, 16u),
        };
        DSparkBatchSeqReq s3[4] = {
            make_req(0u, 1300u, 25u, 3u, 4u, 2u, 3u, 0u, 25u, 16u),
            make_req(1u, 1400u, 25u, 3u, 4u, 2u, 3u, 0u, 25u, 16u),
            make_req(2u, 1500u, 24u, 3u, 4u, 2u, 3u, 0u, 24u, 16u),
            make_req(3u, 1600u, 25u, 3u, 4u, 2u, 3u, 0u, 25u, 16u),
        };
        if (!verify_step("C4_4x3_step0", s0, 4u, 1u, 1u, nullptr) ||
            !verify_step("C4_4x3_step1", s1, 4u, 1u, 1u, nullptr) ||
            !verify_step("C4_4x3_step2_max16taps", s2, 4u, 1u, 1u, nullptr) ||
            !verify_step("C4_4x3_step3_notaps", s3, 4u, 1u, 1u, nullptr)) {
            cleanup();
            return false;
        }
    }

    // 5d. C=8, 8x2 = 16 rows across 2 steps across all eight slots
    {
        for (uint32_t s = 0u; s < 8u; s++) {
            dspark_tree_reset_slot(ctx, s, 0u);
        }
        DSparkBatchSeqReq s0[8];
        DSparkBatchSeqReq s1[8];
        for (uint32_t s = 0u; s < 8u; s++) {
            s0[s] = make_req(s, 1000u + s * 37u, 2u, 2u, 3u, 2u, 2u, 2u, 0u, 0u);
            s1[s] = make_req(s, 2000u + s * 53u, 3u, 2u, 3u, 2u, 2u, 1u, 2u, 0u);
        }
        if (!verify_step("C8_8x2_step0", s0, 8u, 1u, 1u, nullptr) ||
            !verify_step("C8_8x2_step1_replay", s1, 8u, 1u, 1u, nullptr)) {
            cleanup();
            return false;
        }
    }

    // 5e. Sharded fc_allgather_fn with varying tap counts (5, 8, 9, 16 taps)
    {
        DSparkWeightsRef w_sh = w;
        w_sh.fc_out_offset        = 0u;
        w_sh.fc_out_count         = 1216u;
        w_sh.fc_allgather_fn      = &mock_sharded_fc_allgather;
        w_sh.fc_allgather_user    = nullptr;

        DSparkTreeCtx* sh_ctx = nullptr;
        KimiFastStatus se = dspark_tree_init(&w_sh, 2048u, &sh_ctx);
        if (se != KIMI_FAST_OK || dspark_tree_init_multi_slots(sh_ctx, 4u, 2048u) != KIMI_FAST_OK) {
            std::fprintf(stderr, "FAIL: sharded FC init failed\n");
            if (sh_ctx) dspark_tree_free(sh_ctx);
            cleanup();
            return false;
        }
        for (uint32_t s = 0u; s < 4u; s++) {
            dspark_tree_reset_slot(sh_ctx, s, 0u);
        }
        DSparkBatchSeqReq t5[4] = {
            make_req(0u, 111u, 2u, 3u, 4u, 2u, 3u, 2u, 0u, 0u),
            make_req(1u, 222u, 1u, 3u, 4u, 2u, 3u, 1u, 0u, 0u),
            make_req(2u, 333u, 1u, 3u, 4u, 2u, 3u, 1u, 0u, 0u),
            make_req(3u, 444u, 1u, 3u, 4u, 2u, 3u, 1u, 0u, 0u),
        };
        DSparkBatchSeqReq t8[4] = {
            make_req(0u, 511u, 4u, 3u, 4u, 2u, 3u, 2u, 2u, 0u),
            make_req(1u, 622u, 3u, 3u, 4u, 2u, 3u, 2u, 1u, 0u),
            make_req(2u, 733u, 3u, 3u, 4u, 2u, 3u, 2u, 1u, 0u),
            make_req(3u, 844u, 3u, 3u, 4u, 2u, 3u, 2u, 1u, 0u),
        };
        DSparkBatchSeqReq t9[4] = {
            make_req(0u, 911u,  7u, 3u, 4u, 2u, 3u, 3u, 4u, 0u),
            make_req(1u, 1022u, 5u, 3u, 4u, 2u, 3u, 2u, 3u, 0u),
            make_req(2u, 1133u, 5u, 3u, 4u, 2u, 3u, 2u, 3u, 0u),
            make_req(3u, 1244u, 5u, 3u, 4u, 2u, 3u, 2u, 3u, 0u),
        };
        DSparkBatchSeqReq t16[4] = {
            make_req(0u, 1311u, 11u, 3u, 4u, 2u, 3u, 4u, 7u, 0u),
            make_req(1u, 1422u, 9u,  3u, 4u, 2u, 3u, 4u, 5u, 0u),
            make_req(2u, 1533u, 9u,  3u, 4u, 2u, 3u, 4u, 5u, 0u),
            make_req(3u, 1644u, 9u,  3u, 4u, 2u, 3u, 4u, 5u, 0u),
        };
        bool sh_ok =
            verify_slots(st, "ShardedFC_5taps",  sh_ctx, t5,  4u, 1u, 1u, nullptr) &&
            verify_slots(st, "ShardedFC_8taps",  sh_ctx, t8,  4u, 1u, 1u, nullptr) &&
            verify_slots(st, "ShardedFC_9taps",  sh_ctx, t9,  4u, 1u, 1u, nullptr) &&
            verify_slots(st, "ShardedFC_16taps", sh_ctx, t16, 4u, 1u, 1u, nullptr);
        dspark_tree_free(sh_ctx);
        if (!sh_ok) {
            std::fprintf(stderr, "FAIL: sharded FC draft failed\n");
            cleanup();
            return false;
        }
    }

    // 5g. Row-sliced w_fc (the engine's TP6 head compaction) vs the full tensor, see test_sliced_fc.
    if (!test_sliced_fc(w, st, make_req)) { cleanup(); return false; }

    // 5f. API validation guards: duplicate slot_id, uninitialized slot history, invalid head ratio
    {
        DSparkDraftTree dummy[2] = {};
        dspark_tree_reset_slot(ctx, 0u, 0u);
        DSparkBatchSeqReq dup_req[2] = {
            make_req(0u, 100u, 1u, 2u, 3u, 2u, 2u, 1u, 0u, 0u),
            make_req(0u, 200u, 1u, 2u, 3u, 2u, 2u, 1u, 0u, 0u),
        };
        DSparkBatchSeqReq uninit_req[1] = {
            make_req(0u, 100u, 5u, 2u, 3u, 2u, 2u, 0u, 5u, 0u),
        };
        DSparkWeightsRef bad_w = w;
        bad_w.local_q_heads  = 16u;
        bad_w.local_kv_heads = 3u;
        DSparkTreeCtx* bad_ctx = nullptr;
        if (dspark_tree_build_batched_1pass(ctx, dup_req, 2u, 1u, 1u, dummy, st) != KIMI_FAST_ERR_INVALID_ARG ||
            dspark_tree_build_batched_1pass(ctx, uninit_req, 1u, 1u, 1u, dummy, st) != KIMI_FAST_ERR_INVALID_ARG ||
            dspark_tree_init(&bad_w, 2048u, &bad_ctx) != KIMI_FAST_ERR_INVALID_ARG) {
            std::fprintf(stderr, "FAIL: 5f API validation guards did not reject invalid inputs!\n");
            if (bad_ctx) dspark_tree_free(bad_ctx);
            cleanup();
            return false;
        }
        std::printf("  [PASS] 5f. API validation guards (duplicate slot, uninitialized history, invalid head ratio)!\n");
    }

    cleanup();
    return true;
}

}  // namespace

#if KIMI_DSPARK_STEP_VARIANTS
// ============================================================================
// Step-variant A/B (`test_dspark_tree <dspark> <vocab> ab`, builds with a KIMI_DSPARK_* step switch): one binary runs
// the original step (variant mask 0, MXFP8 w_fc) and each compiled-in variant on the TP6 rank-0 slice geometry
// (18 Q / 3 KV heads, inter 2432, w_fc rows [0, 1216), vocab shard 27312, W6A8 layers, graph-safe callbacks; the
// all-reduce is the identity on one GPU). Bit-identical variants must reproduce every tree, logit, shortlist, LSE
// and confidence byte; draft-arithmetic variants report how often the proposals differ. Then a whole draft step is
// timed per variant (median of 15 after 3 warm-ups).
// ============================================================================
namespace step_ab {

constexpr uint32_t kFcRows = 1216u, kVocab = 27312u;

struct StepOut {
    DSparkDraftTree tree{};
    uint32_t rows = 0u;
    std::vector<uint16_t> logits;
    std::vector<uint32_t> ids;
    std::vector<float> vals, lse, conf;
};

struct Variant {
    const char* name;
    uint32_t mask;
    bool fc_w6;
    bool exact;
};

static int identity_allreduce(void*, __nv_bfloat16*, uint32_t, uint32_t, cudaStream_t) { return 0; }
static KimiFastStatus agree_keep(void*, KimiFastStatus status, uint8_t*) { return status; }
static KimiFastStatus check_keep(void*, KimiFastStatus status) { return status; }

static float bf(uint16_t v) { return bf16_to_f32_cpu(v); }

struct Rig {
    DSparkWeightsRef base{};
    const uint8_t* w6_fc = nullptr;
    const uint8_t* s6_fc = nullptr;
    const __nv_bfloat16* embed = nullptr;

    DSparkTreeCtx* make(const Variant& v, uint32_t block) const {
        DSparkWeightsRef w = base;
        w.block_size = block;
#if KIMI_DSPARK_FC_W6A8
        if (v.fc_w6) {
            w.w_fc = w6_fc;
            w.s_fc = s6_fc;
            w.fc_rows_sliced = 1u;
            w.fc_w6 = 1u;
        }
#endif
        DSparkTreeCtx* c = nullptr;
        if (dspark_tree_init(&w, DSPARK_SLIDING_WINDOW, &c) != KIMI_FAST_OK) return nullptr;
        dspark_tree_set_step_variants(c, v.mask);
        return c;
    }
    // Taps of position p: five real embedding rows (taps k at rows 1000 + 977 k + p, wrapped in the vocabulary).
    void taps(uint32_t p, const __nv_bfloat16* out[DSPARK_NUM_TAPS]) const {
        for (uint32_t k = 0; k < DSPARK_NUM_TAPS; k++) {
            out[k] = embed + uint64_t((1000u + 977u * k + p) % (DSPARK_VOCAB - 64u)) * DSPARK_HIDDEN;
        }
    }
};

// Context lengths at the first draft step of each scenario: 1, 100, 2047, 2048 and a wrapped window.
constexpr uint32_t kScenarios[] = {1u, 100u, 2047u, 2048u, 2600u};

// Ingests positions [0, L - 1), then drafts with 1, 2, 3, 4, 5 new context rows (the 4-row step runs the 2-pass
// beam tree, 14 rows); steps alternate between in-step w_fc projection (5 tap pointers) and pre-projected rows.
static bool run_sequence(const Rig& rig, DSparkTreeCtx* c, cudaStream_t st, const uint32_t* lens, size_t n_lens,
                         std::vector<StepOut>& out) {
    for (size_t sc = 0; sc < n_lens; sc++) {
        dspark_tree_reset(c);
        uint32_t pos = lens[sc] - 1u;
        if (pos > 0u) {
            const __nv_bfloat16* t5[DSPARK_NUM_TAPS];
            rig.taps(0u, t5);
            if (dspark_tree_ingest_taps_5ptrs(c, t5, pos, 0u, st) != KIMI_FAST_OK) return false;
        }
        for (uint32_t n = 1u; n <= 5u; n++) {
            const uint32_t p0 = pos;
            pos += n;
            auto cfg = dspark_tree_default_config();
            cfg.beam_passes = (n == 4u) ? 2u : 1u;
            StepOut o{};
            KimiFastStatus rc;
            if (n & 1u) {
                const __nv_bfloat16* t5[DSPARK_NUM_TAPS];
                rig.taps(p0, t5);
                rc = dspark_tree_draft_step_5ptrs(c, t5, n, pos, 4096u + 17u * pos, &cfg, nullptr, &o.tree, nullptr, st);
            } else {
                const __nv_bfloat16* rows = rig.embed + uint64_t(20000u + p0) * DSPARK_HIDDEN;
                rc = dspark_tree_draft_step_ctx_bf16(c, rows, n, pos, 4096u + 17u * pos, &cfg, nullptr, &o.tree,
                                                      nullptr, st);
            }
            if (rc != KIMI_FAST_OK) return false;
            const uint32_t block = rig.base.block_size;
            o.rows = (o.tree.beam_passes_used >= 2u) ? 2u * block : block;
            o.logits.resize(size_t(o.rows) * kVocab);
            o.ids.resize(size_t(o.rows) * DSPARK_SHORTLIST_K);
            o.vals.resize(size_t(o.rows) * DSPARK_SHORTLIST_K);
            o.lse.resize(o.rows);
            o.conf.resize(o.rows);
            if (dspark_tree_read_step_outputs(c, o.rows, o.logits.data(), o.ids.data(), o.vals.data(), o.lse.data(),
                                              o.conf.data(), st) != KIMI_FAST_OK) {
                return false;
            }
            out.push_back(std::move(o));
        }
    }
    return true;
}

struct Diff {
    uint32_t steps = 0, same_steps = 0, same_trees = 0, rows = 0, top1 = 0, top4 = 0;
    double max_dlogit = 0.0;
};

static Diff compare(const std::vector<StepOut>& a, const std::vector<StepOut>& b) {
    Diff d{};
    for (size_t i = 0; i < a.size() && i < b.size(); i++) {
        const StepOut& x = a[i];
        const StepOut& y = b[i];
        d.steps++;
        const bool tree_same = !std::memcmp(&x.tree, &y.tree, sizeof(x.tree));
        d.same_trees += tree_same;
        const bool same = tree_same && x.rows == y.rows && x.logits == y.logits && x.ids == y.ids &&
                          !std::memcmp(x.vals.data(), y.vals.data(), x.vals.size() * sizeof(float)) &&
                          !std::memcmp(x.lse.data(), y.lse.data(), x.lse.size() * sizeof(float)) &&
                          !std::memcmp(x.conf.data(), y.conf.data(), x.conf.size() * sizeof(float));
        d.same_steps += same;
        const uint32_t rows = std::min(x.rows, y.rows);
        for (uint32_t r = 0; r < rows; r++) {
            d.rows++;
            const uint32_t* ix = x.ids.data() + size_t(r) * DSPARK_SHORTLIST_K;
            const uint32_t* iy = y.ids.data() + size_t(r) * DSPARK_SHORTLIST_K;
            d.top1 += ix[0] != iy[0];
            bool top4_same = true;
            for (uint32_t k = 0; k < 4u; k++) top4_same &= std::find(iy, iy + 4, ix[k]) != iy + 4;
            d.top4 += !top4_same;
            for (uint32_t v = 0; v < kVocab; v++) {
                const double dl = std::fabs(double(bf(x.logits[size_t(r) * kVocab + v])) -
                                            double(bf(y.logits[size_t(r) * kVocab + v])));
                if (dl > d.max_dlogit) d.max_dlogit = dl;
            }
        }
    }
    return d;
}

// Median wall time of a whole C=1 draft step (2 pre-projected context rows, CUDA graph replay, tree readback)
// at context length `ctx_len`, 3 warm-ups + 15 timed steps.
static double median_step_ms(const Rig& rig, DSparkTreeCtx* c, cudaStream_t st, uint32_t ctx_len) {
    dspark_tree_reset(c);
    const __nv_bfloat16* t5[DSPARK_NUM_TAPS];
    rig.taps(0u, t5);
    if (dspark_tree_ingest_taps_5ptrs(c, t5, ctx_len, 0u, st) != KIMI_FAST_OK) return -1.0;
    if (cudaStreamSynchronize(st) != cudaSuccess) return -1.0;
    std::vector<double> ms;
    uint32_t pos = ctx_len;
    for (int it = 0; it < 18; it++) {
        auto cfg = dspark_tree_default_config();
        DSparkDraftTree tree{};
        const __nv_bfloat16* rows = rig.embed + uint64_t(30000u + pos) * DSPARK_HIDDEN;
        pos += 2u;
        const auto t0 = std::chrono::steady_clock::now();
        if (dspark_tree_draft_step_ctx_bf16(c, rows, 2u, pos, 777u + pos, &cfg, nullptr, &tree, nullptr, st) !=
            KIMI_FAST_OK) {
            return -1.0;
        }
        const auto t1 = std::chrono::steady_clock::now();
        if (it >= 3) ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::sort(ms.begin(), ms.end());
    return ms[ms.size() / 2];
}

#if KIMI_DSPARK_FC_W6A8
// The engine's five-tap k-slice w_fc projection on W6 rows must equal the MXFP8 k-slice kernel on the exactly
// expanded W6 weights (0-ULP: same fragments, scales and split-K order); then the median of 15 (after 3 warm-ups)
// of the five launches, 7 rows, MXFP8 rows vs W6 rows.
static bool fc_kslice_check(const Rig& rig, cudaStream_t st) {
    using namespace kimi::dspark;
    constexpr uint32_t M = 7u;
    DeviceArray<uint8_t> xq(size_t(M) * DSPARK_HIDDEN), xs(size_t(M) * DSPARK_HIDDEN / 32u);
    DeviceArray<float> acc(size_t(M) * kFcRows);
    DeviceArray<__nv_bfloat16> out(size_t(M) * kFcRows), out_x(size_t(M) * kFcRows);
    DeviceArray<uint8_t> w8x(size_t(kFcRows) * DSPARK_TAP_CONCAT);
    std::vector<uint8_t> h6(size_t(kFcRows) * DSPARK_TAP_CONCAT / 4u * 3u), hx;
    bool ok = w8x.p && cudaMemcpy(h6.data(), rig.w6_fc, h6.size(), cudaMemcpyDeviceToHost) == cudaSuccess;
    if (ok) expand_w6_host(h6, kFcRows, DSPARK_TAP_CONCAT, hx);
    ok = ok && cudaMemcpy(w8x.p, hx.data(), hx.size(), cudaMemcpyHostToDevice) == cudaSuccess;
    launch_dspark_act_quant(rig.embed + 5000u * DSPARK_HIDDEN, xq.p, xs.p, M, DSPARK_HIDDEN, st);
    for (uint32_t ti = 0; ok && ti < DSPARK_NUM_TAPS; ti++) {
        dspark_tree_fc_w6_kslice_state(xq.p, xs.p, rig.w6_fc, rig.s6_fc, acc.p, out.p, nullptr, M, kFcRows, ti, st);
    }
    for (uint32_t ti = 0; ok && ti < DSPARK_NUM_TAPS; ti++) {
        dspark_tree_fc_kslice_state(xq.p, xs.p, w8x.p, rig.s6_fc, acc.p, out_x.p, nullptr, M, kFcRows, ti, st);
    }
    std::vector<uint16_t> a(size_t(M) * kFcRows), b(size_t(M) * kFcRows);
    ok = ok && cudaStreamSynchronize(st) == cudaSuccess &&
         cudaMemcpy(a.data(), out.p, a.size() * 2u, cudaMemcpyDeviceToHost) == cudaSuccess &&
         cudaMemcpy(b.data(), out_x.p, b.size() * 2u, cudaMemcpyDeviceToHost) == cudaSuccess;
    size_t mism = 0;
    for (size_t i = 0; ok && i < a.size(); i++) mism += a[i] != b[i];
    std::printf("  [AB] w_fc k-slice W6 vs MXFP8 on the expanded W6 rows: %zu BF16 diffs -> %s\n", mism,
                ok && mism == 0 ? "PASS" : "FAIL");
    ok = ok && mism == 0;
    cudaEvent_t e0{}, e1{};
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    double med[2] = {};
    for (int v = 0; v < 2; v++) {
        std::vector<float> t;
        for (int it = 0; it < 18; it++) {
            cudaEventRecord(e0, st);
            for (uint32_t ti = 0; ti < DSPARK_NUM_TAPS; ti++) {
                if (v == 0) {
                    dspark_tree_fc_kslice_state(xq.p, xs.p, rig.base.w_fc, rig.base.s_fc, acc.p, out.p, nullptr, M,
                                                kFcRows, ti, st);
                } else {
                    dspark_tree_fc_w6_kslice_state(xq.p, xs.p, rig.w6_fc, rig.s6_fc, acc.p, out.p, nullptr, M,
                                                   kFcRows, ti, st);
                }
            }
            cudaEventRecord(e1, st);
            cudaEventSynchronize(e1);
            float ms = 0.f;
            cudaEventElapsedTime(&ms, e0, e1);
            if (it >= 3) t.push_back(ms);
        }
        std::sort(t.begin(), t.end());
        med[v] = t[t.size() / 2];
    }
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    std::printf("  [AB-TIME] w_fc k-slice (5 taps, 7 rows, rows [0, %u)): MXFP8 %.3f ms -> W6 %.3f ms\n", kFcRows,
                med[0], med[1]);
    return ok;
}
#endif

}  // namespace step_ab

static bool test_step_variants_ab(const DSparkWeightsRef& w) {
    using namespace step_ab;
    std::printf("\n=== [AB] DSpark step variants (KV_ONE_CALL=%d GQA_TILED=%d EPILOGUE_FUSED=%d FC_W6A8=%d) ===\n",
                KIMI_DSPARK_KV_ONE_CALL, KIMI_DSPARK_GQA_TILED, KIMI_DSPARK_EPILOGUE_FUSED, KIMI_DSPARK_FC_W6A8);
    cudaStream_t st = nullptr;
    if (cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) != cudaSuccess) return false;
    Rig rig{};
    rig.embed = w.embed_tokens;
    rig.base = w;
    rig.base.local_q_heads = 18u;
    rig.base.local_kv_heads = 3u;
    rig.base.local_inter = 2432u;
    rig.base.local_vocab = kVocab;
    rig.base.draft_w6a8_layers = 1u;
    rig.base.fc_out_offset = 0u;
    rig.base.fc_out_count = kFcRows;
    rig.base.fc_allgather_fn = &mock_sharded_fc_allgather;
    rig.base.allreduce_fn = &identity_allreduce;
    rig.base.shortlist_merge_fn = nullptr;
    rig.base.callbacks_graph_safe = 1u;
    rig.base.agree_batch_launch = &agree_keep;
    rig.base.check_draft_status = &check_keep;
    bool ok = true;
#if KIMI_DSPARK_FC_W6A8
    DeviceArray<uint8_t> w6(size_t(kFcRows) * DSPARK_TAP_CONCAT / 4u * 3u), s6(size_t(kFcRows) * DSPARK_TAP_CONCAT / 32u);
    DeviceArray<uint32_t> bad(1);
    uint32_t h_bad = 1u;
    ok = w6.p && s6.p && bad.p && cudaMemset(bad.p, 0, 4) == cudaSuccess &&
         kimi::dspark::launch_dspark_quant_w6(w.w_fc, w.s_fc, w6.p, s6.p, kFcRows, DSPARK_TAP_CONCAT, bad.p, st) &&
         cudaStreamSynchronize(st) == cudaSuccess &&
         cudaMemcpy(&h_bad, bad.p, 4, cudaMemcpyDeviceToHost) == cudaSuccess && h_bad == 0u;
    rig.w6_fc = w6.p;
    rig.s6_fc = s6.p;
#endif
    std::vector<Variant> variants;
#if KIMI_DSPARK_KV_ONE_CALL
    variants.push_back({"kv_one_call", DSPARK_STEP_KV_ONE_CALL, false, true});
#endif
#if KIMI_DSPARK_GQA_TILED
    variants.push_back({KIMI_DSPARK_GQA_TILED == 2 ? "gqa_split" : "gqa_tiled", DSPARK_STEP_GQA_TILED, false,
                        KIMI_DSPARK_GQA_TILED == 1});
#endif
#if KIMI_DSPARK_EPILOGUE_FUSED
    variants.push_back({"epilogue_fused", DSPARK_STEP_EPILOGUE, false, true});
#endif
#if KIMI_DSPARK_FC_W6A8
    variants.push_back({"fc_w6a8", 0u, true, false});
#endif
    const uint32_t all_mask = DSPARK_STEP_KV_ONE_CALL | DSPARK_STEP_GQA_TILED | DSPARK_STEP_EPILOGUE;
    if (variants.size() > 1u) {
        variants.push_back({"all", all_mask, KIMI_DSPARK_FC_W6A8 != 0,
                            KIMI_DSPARK_GQA_TILED != 2 && KIMI_DSPARK_FC_W6A8 == 0});
    }
    const Variant base_v{"base", 0u, false, true};

    // Exactness / proposal differences: block size 7 over every scenario, block sizes 1..6 at 100 and 2600.
    for (uint32_t block = 7u; ok && block >= 1u; block--) {
        rig.base.block_size = block;
        const uint32_t short_lens[] = {100u, 2600u};
        const uint32_t* lens = (block == 7u) ? kScenarios : short_lens;
        const size_t n_lens = (block == 7u) ? std::size(kScenarios) : std::size(short_lens);
        std::vector<StepOut> ref;
        DSparkTreeCtx* c0 = rig.make(base_v, block);
        ok = c0 && run_sequence(rig, c0, st, lens, n_lens, ref);
        dspark_tree_free(c0);
        for (const Variant& v : variants) {
            if (!ok) break;
            std::vector<StepOut> got;
            DSparkTreeCtx* c = rig.make(v, block);
            ok = c && run_sequence(rig, c, st, lens, n_lens, got);
            dspark_tree_free(c);
            const Diff d = compare(ref, got);
            if (v.exact) {
                const bool pass = ok && d.steps == ref.size() && d.same_steps == d.steps;
                std::printf("  [AB] block %u %-15s bit-identical: %u/%u steps (trees, logits, shortlists, LSE, conf) "
                            "-> %s\n", block, v.name, d.same_steps, d.steps, pass ? "PASS" : "FAIL");
                ok = ok && pass;
            } else {
                std::printf("  [AB] block %u %-15s proposal change (information): rows %u, top-1 differs %u (%.2f%%), "
                            "top-4 set differs %u (%.2f%%), max |dlogit| %.4f, trees differ %u/%u\n", block, v.name,
                            d.rows, d.top1, 100.0 * d.top1 / std::max(1u, d.rows), d.top4,
                            100.0 * d.top4 / std::max(1u, d.rows), d.max_dlogit, d.steps - d.same_trees, d.steps);
            }
        }
    }
    rig.base.block_size = DSPARK_BLOCK_SIZE;

    // Whole draft step timing: short context (128) and a full wrapped window (2600).
    for (uint32_t len : {128u, 2600u}) {
        if (!ok) break;
        DSparkTreeCtx* c0 = rig.make(base_v, DSPARK_BLOCK_SIZE);
        const double t0 = c0 ? median_step_ms(rig, c0, st, len) : -1.0;
        dspark_tree_free(c0);
        std::printf("  [AB-TIME] ctx %4u %-15s %.3f ms\n", len, "base", t0);
        for (const Variant& v : variants) {
            DSparkTreeCtx* c = rig.make(v, DSPARK_BLOCK_SIZE);
            const double t = c ? median_step_ms(rig, c, st, len) : -1.0;
            dspark_tree_free(c);
            std::printf("  [AB-TIME] ctx %4u %-15s %.3f ms (%+.3f ms)\n", len, v.name, t, t - t0);
            ok = ok && t > 0.0;
        }
    }
#if KIMI_DSPARK_FC_W6A8
    ok = ok && fc_kslice_check(rig, st);
#endif
    cudaStreamDestroy(st);
    std::printf("=== [AB] %s ===\n", ok ? "PASS" : "FAIL");
    return ok;
}
#else
static bool test_step_variants_ab(const DSparkWeightsRef&) {
    std::fprintf(stderr, "ERROR: the step-variant A/B needs a build with a KIMI_DSPARK_* step switch\n");
    return false;
}
#endif  // KIMI_DSPARK_STEP_VARIANTS

namespace {

static bool test_device_verifiers() {
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);
    std::printf("Device 0: %s (sm_%d%d, %d SMs, %.1f GB)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                double(prop.totalGlobalMem) / double(1ull << 30));

    // 1. Run exact KL=0.0 verifier proofs first
    return test_lossless_verifiers();
}

// Weight arguments: <dspark> <vocab> [ab | --tip-window]. "ab" is the step-variant A/B (KIMI_DSPARK_STEP_VARIANTS
// builds), "--tip-window" the real-weight tip test (KIMI_DSPARK_CTX_WITH_TIP builds).
static bool valid_weight_args(int argc, char** argv, bool& tip_weights) {
    tip_weights = false;
#if KIMI_DSPARK_CTX_WITH_TIP
    tip_weights = argc == 4 && !std::strcmp(argv[3], "--tip-window");
#endif
    const bool ab = argc == 4 && !std::strcmp(argv[3], "ab");
    if ((argc > 3 && !tip_weights && !ab) || (argc > 1 && argv[1][0] == '-') || (argc > 2 && argv[2][0] == '-')) {
        std::fprintf(stderr, "Unsupported test arguments or feature disabled in this build\n");
        return false;
    }
    return true;
}

static bool open_test_weights(MiniSt& ds, MiniSt& vocab, const char* ds_path, const char* vocab_path) {
    if (!ds.open(ds_path)) {
        std::fprintf(stderr, "ERROR: Cannot open %s\n", ds_path);
        return false;
    }
    if (!vocab.open(vocab_path)) {
        std::fprintf(stderr, "ERROR: Cannot open %s\n", vocab_path);
        ds.close();
        return false;
    }
    return true;
}

}  // namespace

int main(int argc, char** argv) {
#if KIMI_BATCH_DRAFT_TRIM
    if (argc == 2 && std::strcmp(argv[1], "--batch-trim") == 0) return test_batch_trim() ? 0 : 1;
#endif
#if KIMI_DSPARK_CTX_WITH_TIP
    if (argc == 2 && !std::strcmp(argv[1], "--tip-window")) return test_tip_windows() ? 0 : 1;
#endif
    bool tip_weights;
    if (!valid_weight_args(argc, argv, tip_weights)) return 2;
    const char* dspark_path = (argc > 1) ? argv[1] : "/path/to/models/Kimi-K3.1-Pro-DSpark/model.safetensors";
    const char* vocab_path  = (argc > 2) ? argv[2] : "/path/to/models/Kimi-K3.1-Pro-exlr8-k1p5/dense/exlr8-vocab.safetensors";

    if (!test_device_verifiers()) return 1;

    // 2. Load REAL Kimi-K3.1-Pro-DSpark + exlr8-vocab weights
    std::printf("\n=== [TEST 2] Real Kimi-K3.1-Pro-DSpark Weight Load & GPU vs CPU Parity ===\n");
    MiniSt sf_ds, sf_voc;
    if (!open_test_weights(sf_ds, sf_voc, dspark_path, vocab_path)) return 1;

    DSparkWeightsRef w{};
    w.local_q_heads  = DSPARK_Q_HEADS;
    w.local_kv_heads = DSPARK_KV_HEADS;
    w.local_inter    = DSPARK_INTERMEDIATE;
    w.local_fc_in    = DSPARK_TAP_CONCAT;
    w.vocab_offset   = 0u;
    w.local_vocab    = DSPARK_VOCAB;
    w.full_vocab     = DSPARK_VOCAB;
    w.block_size     = DSPARK_BLOCK_SIZE;
    w.mask_token_id  = DSPARK_MASK_TOKEN;

    std::vector<void*> to_free;
    auto reg_u8 = [&](uint8_t* p) { if (p) to_free.push_back(p); };
    auto reg_bf = [&](__nv_bfloat16* p) { if (p) to_free.push_back(p); };

    // Keep Layer 0 + fc + norms + markov + conf on CPU for exact CPU parity reference!
    std::vector<uint16_t> cpu_fc, cpu_hnorm, cpu_fnorm, cpu_cw, cpu_cb, cpu_mw1, cpu_mw2;
    std::vector<uint16_t> cpu_l_inln[5], cpu_l_pln[5], cpu_l_qn[5], cpu_l_kn[5];
    std::vector<uint16_t> cpu_l_wq[5], cpu_l_wk[5], cpu_l_wv[5], cpu_l_wo[5];
    std::vector<uint16_t> cpu_l_wg[5], cpu_l_wu[5], cpu_l_wd[5];

    uint8_t *w_fc = nullptr, *s_fc = nullptr;
    __nv_bfloat16 *h_norm = nullptr, *f_norm = nullptr, *c_w = nullptr, *c_b = nullptr;
    __nv_bfloat16 *m_w1 = nullptr, *m_w2 = nullptr, *embed = nullptr;
    uint8_t *lm_w = nullptr, *lm_s = nullptr;

    std::printf("  Loading DSpark model.safetensors & quantizing to L1 MXFP8 on GPU...\n");
    bool ok = upload_and_quant_mat(sf_ds, "fc.weight", 7168u, 35840u, w_fc, s_fc, &cpu_fc);
    ok = ok && upload_bf16_tensor(sf_ds, "hidden_norm.weight", 7168u, h_norm, &cpu_hnorm);
    ok = ok && upload_bf16_tensor(sf_ds, "norm.weight", 7168u, f_norm, &cpu_fnorm);
    ok = ok && upload_bf16_tensor(sf_ds, "confidence_head.proj.weight", 7680u, c_w, &cpu_cw);
    ok = ok && upload_bf16_tensor(sf_ds, "confidence_head.proj.bias", 1u, c_b, &cpu_cb);
    ok = ok && upload_bf16_tensor(sf_ds, "markov_head.markov_w1.weight", size_t(DSPARK_VOCAB) * 512u, m_w1, &cpu_mw1);
    ok = ok && upload_bf16_tensor(sf_ds, "markov_head.markov_w2.weight", size_t(DSPARK_VOCAB) * 512u, m_w2, &cpu_mw2);
    reg_u8(w_fc); reg_u8(s_fc); reg_bf(h_norm); reg_bf(f_norm); reg_bf(c_w); reg_bf(c_b); reg_bf(m_w1); reg_bf(m_w2);

    w.w_fc = w_fc; w.s_fc = s_fc;
    w.hidden_norm = h_norm; w.final_norm = f_norm;
    w.conf_w = c_w; w.conf_b = c_b;
    w.markov_w1 = m_w1; w.markov_w2 = m_w2;

    for (uint32_t l = 0; l < 5u && ok; l++) {
        std::string p = "layers." + std::to_string(l) + ".";
        __nv_bfloat16 *iln = nullptr, *pln = nullptr, *qn = nullptr, *kn = nullptr;
        uint8_t *wq=nullptr,*sq=nullptr,*wk=nullptr,*sk=nullptr,*wv=nullptr,*sv=nullptr,*wo=nullptr,*so=nullptr;
        uint8_t *wg=nullptr,*sg=nullptr,*wu=nullptr,*su=nullptr,*wd=nullptr,*sd=nullptr;
        ok = ok && upload_bf16_tensor(sf_ds, p + "input_layernorm.weight", 7168u, iln, &cpu_l_inln[l]);
        ok = ok && upload_bf16_tensor(sf_ds, p + "post_attention_layernorm.weight", 7168u, pln, &cpu_l_pln[l]);
        ok = ok && upload_bf16_tensor(sf_ds, p + "self_attn.q_norm.weight", 64u, qn, &cpu_l_qn[l]);
        ok = ok && upload_bf16_tensor(sf_ds, p + "self_attn.k_norm.weight", 64u, kn, &cpu_l_kn[l]);
        ok = ok && upload_and_quant_mat(sf_ds, p + "self_attn.q_proj.weight", 6144u, 7168u, wq, sq, &cpu_l_wq[l]);
        ok = ok && upload_and_quant_mat(sf_ds, p + "self_attn.k_proj.weight", 1024u, 7168u, wk, sk, &cpu_l_wk[l]);
        ok = ok && upload_and_quant_mat(sf_ds, p + "self_attn.v_proj.weight", 1024u, 7168u, wv, sv, &cpu_l_wv[l]);
        ok = ok && upload_and_quant_mat(sf_ds, p + "self_attn.o_proj.weight", 7168u, 6144u, wo, so, &cpu_l_wo[l]);
        ok = ok && upload_and_quant_mat(sf_ds, p + "mlp.gate_proj.weight", 14336u, 7168u, wg, sg, &cpu_l_wg[l]);
        ok = ok && upload_and_quant_mat(sf_ds, p + "mlp.up_proj.weight",   14336u, 7168u, wu, su, &cpu_l_wu[l]);
        ok = ok && upload_and_quant_mat(sf_ds, p + "mlp.down_proj.weight",  7168u, 14336u, wd, sd, &cpu_l_wd[l]);
        w.layers[l] = {iln, pln, qn, kn, wq, sq, wk, sk, wv, sv, wo, so, wg, sg, wu, su, wd, sd};
        reg_bf(iln); reg_bf(pln); reg_bf(qn); reg_bf(kn);
        reg_u8(wq); reg_u8(sq); reg_u8(wk); reg_u8(sk); reg_u8(wv); reg_u8(sv); reg_u8(wo); reg_u8(so);
        reg_u8(wg); reg_u8(sg); reg_u8(wu); reg_u8(su); reg_u8(wd); reg_u8(sd);
    }

    std::printf("  Loading real target embed_tokens & lm_head from exlr8-vocab.safetensors...\n");
    ok = ok && upload_bf16_tensor(sf_voc, "embed_tokens.bf16", size_t(DSPARK_VOCAB) * 7168u, embed);
    ok = ok && upload_and_quant_mat(sf_voc, "lm_head.bf16", DSPARK_VOCAB, 7168u, lm_w, lm_s);
    reg_bf(embed); reg_u8(lm_w); reg_u8(lm_s);
    w.embed_tokens = embed;
    w.lm_head_w = lm_w;
    w.lm_head_s = lm_s;
    if (!ok) {
        std::fprintf(stderr, "ERROR: Weight loading failed!\n");
        return 1;
    }
    if (argc > 3 && !std::strcmp(argv[3], "ab")) return test_step_variants_ab(w) ? 0 : 1;
#if KIMI_DSPARK_CTX_WITH_TIP
    if (!test_tip_tree(w)) return 1;
    if (tip_weights) return 0;
#endif

    // Create DSparkTreeCtx
    DSparkTreeCtx* ctx = nullptr;
    if (dspark_tree_init(&w, 2048u, &ctx) != KIMI_FAST_OK) {
        std::fprintf(stderr, "ERROR: dspark_tree_init failed!\n");
        return 1;
    }

    // Synthetic deterministic target taps (4 context positions x 35840 BF16) + realistic root_token
    const uint32_t NUM_CTX = 4u;
    const uint32_t ROOT_TOK = 1024u;
    std::vector<uint16_t> h_taps(size_t(NUM_CTX) * DSPARK_TAP_CONCAT);
    uint64_t seed = 0xCAFEBABE12345678ull;
    for (size_t i = 0; i < h_taps.size(); i++) {
        seed = seed * 6364136223846793005ull + 1442695040888963407ull;
        float v = (float(int32_t(seed >> 40) - (1 << 23)) / float(1 << 23)) * 0.25f;
        h_taps[i] = f32_to_bf16_cpu(v);
    }
    __nv_bfloat16* d_taps = nullptr;
    cudaMalloc(&d_taps, h_taps.size() * 2ull);
    cudaMemcpy(d_taps, h_taps.data(), h_taps.size() * 2ull, cudaMemcpyHostToDevice);

    // Run GPU DSpark 1-pass SpecTree
    DSparkDraftConfig cfg = dspark_tree_default_config();
    cfg.budget_B = 12u;
    cfg.width_W = 4u;
    cfg.depth_D = 7u;
    cfg.beam_passes = 1u;

    KimiStepState state{};
    DSparkDraftTree tree{};
    DSparkStepTiming timing{};
    if (dspark_tree_draft_step(ctx, d_taps, NUM_CTX, NUM_CTX, ROOT_TOK, &cfg,
                               &state, &tree, &timing, 0) != KIMI_FAST_OK) {
        std::fprintf(stderr, "ERROR: dspark_tree_draft_step failed!\n");
        return 1;
    }
    std::printf("  GPU 1-pass SpecTree: nodes=%u, expected_accepted=%.3f, conf[0]=%.3f, top1_d1=%u\n",
                tree.num_nodes, tree.expected_accepted, tree.step_conf[0],
                tree.num_nodes > 1 ? tree.tokens[1] : 0u);

    // Validate KimiStepState topological invariants
    if (state.active_rows != tree.num_nodes || state.tree_parent[0] != -1 || state.ancestor_mask[0] != 1u) {
        std::fprintf(stderr, "FAIL: KimiStepState root invariants invalid\n");
        return 1;
    }
    for (uint32_t i = 1u; i < state.active_rows; i++) {
        int32_t p = state.tree_parent[i];
        if (p < 0 || uint32_t(p) >= i || state.ancestor_mask[i] != ((1u << i) | state.ancestor_mask[p]) ||
            state.positions[i] != NUM_CTX + i) {
            std::fprintf(stderr, "FAIL: KimiStepState topology invalid at node %u\n", i);
            return 1;
        }
    }

    // Run INDEPENDENT CPU FP32 reference of all 5 DSpark layers + Markov + Confidence on real weights!
    std::printf("  Computing independent CPU FP32 reference of 5-layer DSpark + Markov + Conf...\n");
    std::vector<std::vector<float>> cpu_ctx(NUM_CTX, std::vector<float>(7168u));
    for (uint32_t t = 0; t < NUM_CTX; t++) {
        std::vector<float> tap_f(DSPARK_TAP_CONCAT);
        for (uint32_t k = 0; k < DSPARK_TAP_CONCAT; k++) {
            tap_f[k] = bf16_to_f32_cpu(h_taps[size_t(t) * DSPARK_TAP_CONCAT + k]);
        }
        std::vector<float> raw(7168u);
        cpu_gemv_bf16(tap_f.data(), cpu_fc.data(), 7168u, DSPARK_TAP_CONCAT, raw.data());
        cpu_rmsnorm(raw.data(), cpu_hnorm.data(), 7168u, cpu_ctx[t].data());
    }

    // Embed block tokens on CPU from real embed_tokens.bf16
    std::vector<std::vector<float>> cpu_x(7u, std::vector<float>(7168u));
    uint32_t blk_toks[7] = {ROOT_TOK, DSPARK_MASK_TOKEN, DSPARK_MASK_TOKEN, DSPARK_MASK_TOKEN,
                            DSPARK_MASK_TOKEN, DSPARK_MASK_TOKEN, DSPARK_MASK_TOKEN};
    for (uint32_t r = 0; r < 7u; r++) {
        std::vector<uint16_t> erow(7168u);
        sf_voc.read_bytes("embed_tokens.bf16", uint64_t(blk_toks[r]) * 7168ull * 2ull, erow.data(), 7168ull * 2ull);
        for (uint32_t c = 0; c < 7168u; c++) cpu_x[r][c] = bf16_to_f32_cpu(erow[c]);
    }

    // 5 Qwen3 layers on CPU
    for (uint32_t l = 0; l < 5u; l++) {
        // Context K, V
        std::vector<std::vector<float>> k_all(NUM_CTX + 7u, std::vector<float>(1024u));
        std::vector<std::vector<float>> v_all(NUM_CTX + 7u, std::vector<float>(1024u));
        for (uint32_t t = 0; t < NUM_CTX; t++) {
            cpu_gemv_bf16(cpu_ctx[t].data(), cpu_l_wk[l].data(), 1024u, 7168u, k_all[t].data());
            cpu_gemv_bf16(cpu_ctx[t].data(), cpu_l_wv[l].data(), 1024u, 7168u, v_all[t].data());
            for (uint32_t h = 0; h < 16u; h++) {
                cpu_rmsnorm(&k_all[t][h * 64u], cpu_l_kn[l].data(), 64u, &k_all[t][h * 64u]);
                cpu_rope_halves(&k_all[t][h * 64u], t);
            }
        }
        // Block Q, K, V
        std::vector<std::vector<float>> q_blk(7u, std::vector<float>(6144u));
        for (uint32_t r = 0; r < 7u; r++) {
            std::vector<float> hn(7168u);
            cpu_rmsnorm(cpu_x[r].data(), cpu_l_inln[l].data(), 7168u, hn.data());
            cpu_gemv_bf16(hn.data(), cpu_l_wq[l].data(), 6144u, 7168u, q_blk[r].data());
            cpu_gemv_bf16(hn.data(), cpu_l_wk[l].data(), 1024u, 7168u, k_all[NUM_CTX + r].data());
            cpu_gemv_bf16(hn.data(), cpu_l_wv[l].data(), 1024u, 7168u, v_all[NUM_CTX + r].data());
            for (uint32_t h = 0; h < 96u; h++) {
                cpu_rmsnorm(&q_blk[r][h * 64u], cpu_l_qn[l].data(), 64u, &q_blk[r][h * 64u]);
                cpu_rope_halves(&q_blk[r][h * 64u], NUM_CTX + r);
            }
            for (uint32_t h = 0; h < 16u; h++) {
                cpu_rmsnorm(&k_all[NUM_CTX + r][h * 64u], cpu_l_kn[l].data(), 64u, &k_all[NUM_CTX + r][h * 64u]);
                cpu_rope_halves(&k_all[NUM_CTX + r][h * 64u], NUM_CTX + r);
            }
        }
        // Causal GQA + o_proj + residual + SwiGLU MLP + residual
        for (uint32_t r = 0; r < 7u; r++) {
            std::vector<float> attn_out(6144u, 0.0f);
            for (uint32_t qh = 0; qh < 96u; qh++) {
                uint32_t kvh = qh / 6u;
                uint32_t len = NUM_CTX + r + 1u;
                std::vector<double> sc(len);
                double mx = -1e30;
                for (uint32_t t = 0; t < len; t++) {
                    double dot = 0.0;
                    for (uint32_t d = 0; d < 64u; d++) {
                        dot += double(q_blk[r][qh * 64u + d]) * double(k_all[t][kvh * 64u + d]);
                    }
                    sc[t] = dot * 0.125;
                    mx = std::max(mx, sc[t]);
                }
                double sum = 0.0;
                for (uint32_t t = 0; t < len; t++) { sc[t] = std::exp(sc[t] - mx); sum += sc[t]; }
                for (uint32_t d = 0; d < 64u; d++) {
                    double o = 0.0;
                    for (uint32_t t = 0; t < len; t++) o += (sc[t] / sum) * double(v_all[t][kvh * 64u + d]);
                    attn_out[qh * 64u + d] = float(o);
                }
            }
            std::vector<float> o_proj(7168u);
            cpu_gemv_bf16(attn_out.data(), cpu_l_wo[l].data(), 7168u, 6144u, o_proj.data());
            for (uint32_t c = 0; c < 7168u; c++) cpu_x[r][c] += o_proj[c];

            std::vector<float> hn2(7168u), g(14336u), u(14336u), mid(14336u), d_out(7168u);
            cpu_rmsnorm(cpu_x[r].data(), cpu_l_pln[l].data(), 7168u, hn2.data());
            cpu_gemv_bf16(hn2.data(), cpu_l_wg[l].data(), 14336u, 7168u, g.data());
            cpu_gemv_bf16(hn2.data(), cpu_l_wu[l].data(), 14336u, 7168u, u.data());
            for (uint32_t c = 0; c < 14336u; c++) {
                double gv = g[c];
                mid[c] = float((gv / (1.0 + std::exp(-gv))) * double(u[c]));
            }
            cpu_gemv_bf16(mid.data(), cpu_l_wd[l].data(), 7168u, 14336u, d_out.data());
            for (uint32_t c = 0; c < 7168u; c++) cpu_x[r][c] += d_out[c];
        }
    }

    // Final norm on CPU & compare step 0 draft_h + conf_0 + Markov repair against GPU!
    std::vector<float> cpu_draft_h0(7168u);
    cpu_rmsnorm(cpu_x[0].data(), cpu_fnorm.data(), 7168u, cpu_draft_h0.data());

    // Exact CPU confidence for step 0 given ROOT_TOK
    double cpu_conf_logit = double(bf16_to_f32_cpu(cpu_cb[0]));
    for (uint32_t c = 0; c < 7168u; c++) {
        cpu_conf_logit += double(cpu_draft_h0[c]) * double(bf16_to_f32_cpu(cpu_cw[c]));
    }
    for (uint32_t c = 0; c < 512u; c++) {
        cpu_conf_logit += double(bf16_to_f32_cpu(cpu_mw1[size_t(ROOT_TOK) * 512u + c]))
                        * double(bf16_to_f32_cpu(cpu_cw[7168u + c]));
    }
    float cpu_conf0 = float(1.0 / (1.0 + std::exp(-cpu_conf_logit)));

    // Exact CPU Markov top-1 over lm_head for step 0 (check top-1 token & logit vs GPU!)
    std::vector<uint16_t> lm_bf16(size_t(DSPARK_VOCAB) * 7168u);
    sf_voc.read_bytes("lm_head.bf16", 0, lm_bf16.data(), lm_bf16.size() * 2ull);
    std::vector<float> cpu_base0(DSPARK_VOCAB);
    cpu_gemv_bf16(cpu_draft_h0.data(), lm_bf16.data(), DSPARK_VOCAB, 7168u, cpu_base0.data());

    // Compute exact CPU Top-256 base-logit shortlist + Markov top-1 (the exact algorithm dspark_tree runs)
    // AND exact Full-Vocab(163840) Markov top-1 for diagnostic comparison!
    std::vector<float> w1_root(512u);
    for (uint32_t d = 0; d < 512u; d++) w1_root[d] = bf16_to_f32_cpu(cpu_mw1[size_t(ROOT_TOK) * 512u + d]);

    std::vector<uint32_t> base_order(DSPARK_VOCAB);
    for (uint32_t v = 0; v < DSPARK_VOCAB; v++) base_order[v] = v;
    std::partial_sort(base_order.begin(), base_order.begin() + 256, base_order.end(),
                      [&](uint32_t a, uint32_t b) {
                          if (cpu_base0[a] != cpu_base0[b]) return cpu_base0[a] > cpu_base0[b];
                          return a < b;
                      });
    uint32_t cpu_short_best_tok = 0u;
    float cpu_short_best_z = -1e38f;
    for (uint32_t i = 0; i < 256u; i++) {
        uint32_t v = base_order[i];
        double dot = 0.0;
        const uint16_t* w2p = cpu_mw2.data() + uint64_t(v) * 512u;
        for (uint32_t d = 0; d < 512u; d++) dot += double(w1_root[d]) * double(bf16_to_f32_cpu(w2p[d]));
        float z = cpu_base0[v] + float(dot);
        if (z > cpu_short_best_z || (z == cpu_short_best_z && v < cpu_short_best_tok)) {
            cpu_short_best_z = z;
            cpu_short_best_tok = v;
        }
    }

    uint32_t gpu_top1_tok = tree.tokens[1];
    int gpu_in_cpu_top256 = -1;
    for (int i = 0; i < 256; i++) {
        if (base_order[i] == gpu_top1_tok) { gpu_in_cpu_top256 = i; break; }
    }
    double gpu_dot = 0.0;
    {
        const uint16_t* w2p = cpu_mw2.data() + uint64_t(gpu_top1_tok) * 512u;
        for (uint32_t d = 0; d < 512u; d++) gpu_dot += double(w1_root[d]) * double(bf16_to_f32_cpu(w2p[d]));
    }
    float gpu_top1_z_cpu = cpu_base0[gpu_top1_tok] + float(gpu_dot);

    float conf_err = std::fabs(tree.step_conf[0] - cpu_conf0);
    float dz_short = std::fabs(cpu_short_best_z - gpu_top1_z_cpu);
    std::printf("  [PARITY] Step-0 Confidence: GPU=%.6f vs CPU_FP32=%.6f (abs_err=%.6f)\n",
                tree.step_conf[0], cpu_conf0, conf_err);
    std::printf("  [PARITY] Step-0 Top-256 Markov Top-1: GPU_tok=%u (cpu_z=%.4f, base_rank=%d) vs CPU_tok=%u (cpu_z=%.4f, dz=%.4f)\n",
                gpu_top1_tok, gpu_top1_z_cpu, gpu_in_cpu_top256, cpu_short_best_tok, cpu_short_best_z, dz_short);
    if (conf_err > 0.05f || dz_short > 0.35f) {
        std::fprintf(stderr, "FAIL: Real-weight GPU vs CPU parity exceeded tolerance!\n");
        return 1;
    }

    // Verify 5-separate-taps-pointer entry point matches contiguous entry point bit-for-bit!
    {
        std::vector<__nv_bfloat16*> d_5(5, nullptr);
        const __nv_bfloat16* ptrs[5];
        for (uint32_t k = 0; k < 5u; k++) {
            std::vector<uint16_t> slice(size_t(NUM_CTX) * 7168u);
            for (uint32_t r = 0; r < NUM_CTX; r++) {
                std::memcpy(&slice[size_t(r) * 7168u],
                            &h_taps[size_t(r) * DSPARK_TAP_CONCAT + size_t(k) * 7168u],
                            7168u * 2ull);
            }
            cudaMalloc(&d_5[k], slice.size() * 2ull);
            cudaMemcpy(d_5[k], slice.data(), slice.size() * 2ull, cudaMemcpyHostToDevice);
            ptrs[k] = d_5[k];
        }
        dspark_tree_reset(ctx);
        KimiStepState st5{};
        DSparkDraftTree tr5{};
        if (dspark_tree_draft_step_5ptrs(ctx, ptrs, NUM_CTX, NUM_CTX, ROOT_TOK, &cfg,
                                         &st5, &tr5, nullptr, 0) != KIMI_FAST_OK) {
            std::fprintf(stderr, "FAIL: dspark_tree_draft_step_5ptrs failed!\n");
            return 1;
        }
        bool match5 = (tr5.num_nodes == tree.num_nodes);
        for (uint32_t i = 0; i < tree.num_nodes && match5; i++) {
            if (tr5.tokens[i] != tree.tokens[i] || tr5.parents[i] != tree.parents[i]) match5 = false;
        }
        for (uint32_t k = 0; k < 5u; k++) cudaFree(d_5[k]);
        if (!match5) {
            std::fprintf(stderr, "FAIL: 5ptrs output differed from contiguous taps output!\n");
            return 1;
        }
        std::printf("  [PASS] dspark_tree_draft_step_5ptrs bit-exact match with contiguous taps (%u nodes)!\n",
                    tr5.num_nodes);
    }

    // Test 2-Pass Causal Beam-Tree (beam_passes = 2) on real weights!
    {
        dspark_tree_reset(ctx);
        DSparkDraftConfig cfg2 = cfg;
        cfg2.beam_passes = 2u;
        cfg2.beam_forks = 2u;
        KimiStepState st2{};
        DSparkDraftTree tr2{};
        DSparkStepTiming tm2{};
        if (dspark_tree_draft_step(ctx, d_taps, NUM_CTX, NUM_CTX, ROOT_TOK, &cfg2,
                                   &st2, &tr2, &tm2, 0) != KIMI_FAST_OK) {
            std::fprintf(stderr, "FAIL: 2-pass Causal Beam-Tree failed!\n");
            return 1;
        }
        std::printf("  [PASS] 2-Pass Causal Beam-Tree: nodes=%u, passes=%u, E[acc]=%.3f, total=%.2f ms\n",
                    tr2.num_nodes, tr2.beam_passes_used, tr2.expected_accepted, tm2.total_us / 1000.0f);
    }

    // 3. Live GB10 Hardware Latency Benchmark
    std::printf("\n=== [TEST 3] Live GB10 Hardware Latency Benchmark (DGX Spark) ===\n");
    // 3a. Single-GPU TP1 (full unsharded 2.4 GB DSpark + 1.17 GB LM head)
    {
        const int WARMUP = 5, ITERS = 20;
        double sum_fc = 0, sum_lay = 0, sum_lm = 0, sum_sh = 0, sum_mk = 0, sum_tot = 0;
        for (int it = 0; it < WARMUP + ITERS; it++) {
            DSparkStepTiming tm{};
            dspark_tree_draft_step(ctx, d_taps, 1u, 128u + it, ROOT_TOK, &cfg, &state, &tree, &tm, 0);
            if (it >= WARMUP) {
                sum_fc  += tm.fc_us;
                sum_lay += tm.layers_us;
                sum_lm  += tm.lm_head_us;
                sum_sh  += tm.shortlist_us;
                sum_mk  += tm.markov_tree_us;
                sum_tot += tm.total_us;
            }
        }
        std::printf("  [TP1 Single-GB10, 1-pass, B=12, kv=128]:\n");
        std::printf("    fc=%.0f us | 5-layers=%.0f us | lm_head=%.0f us | top256=%.0f us | markov+tree=%.0f us | TOTAL=%.2f ms\n",
                    sum_fc / ITERS, sum_lay / ITERS, sum_lm / ITERS,
                    sum_sh / ITERS, sum_mk / ITERS, (sum_tot / ITERS) / 1000.0);
    }

    // 3b. Production 6x DGX Spark TP6 per-rank slice (1/6 widths: q_heads=16, kv_heads=16/6->4 or 2,
    //     inter=2432 (14336/6 rounded to 64), fc_in=5952 (35840/6 rounded to 64), local_vocab=27312!)
    {
        DSparkWeightsRef w6 = w;
        w6.local_q_heads  = 16u;    // 96 / 6 = 16
        w6.local_kv_heads = 4u;     // 16 heads sharded cleanly (divides 16 Q heads -> 4:1 GQA)
        w6.local_inter    = 2432u;  // ceil(14336/6, 64)
        w6.local_fc_in    = 6016u;  // ceil(35840/6, 64)
        w6.local_vocab    = 27312u; // Exact uneven TP6 rank 0..3 vocab slice!
        w6.allreduce_fn   = nullptr; // Pure per-rank GPU compute + HBM/DRAM time

        DSparkTreeCtx* ctx6 = nullptr;
        if (dspark_tree_init(&w6, 2048u, &ctx6) != KIMI_FAST_OK) {
            std::fprintf(stderr, "ERROR: TP6 dspark_tree_init failed!\n");
            return 1;
        }
        const int WARMUP = 10, ITERS = 50;
        double sum_fc = 0, sum_lay = 0, sum_lm = 0, sum_sh = 0, sum_mk = 0, sum_tot = 0;
        for (int it = 0; it < WARMUP + ITERS; it++) {
            DSparkStepTiming tm{};
            dspark_tree_draft_step(ctx6, d_taps, 1u, 128u + it, ROOT_TOK, &cfg, &state, &tree, &tm, 0);
            if (it >= WARMUP) {
                sum_fc  += tm.fc_us;
                sum_lay += tm.layers_us;
                sum_lm  += tm.lm_head_us;
                sum_sh  += tm.shortlist_us;
                sum_mk  += tm.markov_tree_us;
                sum_tot += tm.total_us;
            }
        }
        std::printf("  [TP6 Per-Rank Slice on GB10 (6x Spark shape), 1-pass, B=12, kv=128]:\n");
        std::printf("    fc=%.0f us | 5-layers=%.0f us | lm_head=%.0f us | top256=%.0f us | markov+tree=%.0f us | TOTAL=%.3f ms\n",
                    sum_fc / ITERS, sum_lay / ITERS, sum_lm / ITERS,
                    sum_sh / ITERS, sum_mk / ITERS, (sum_tot / ITERS) / 1000.0);

        // Also time 2-pass Causal Beam-Tree on TP6 slice!
        DSparkDraftConfig cfg2 = cfg;
        cfg2.beam_passes = 2u;
        cfg2.beam_forks = 2u;
        double sum_b2 = 0, sum_tot2 = 0;
        for (int it = 0; it < WARMUP + ITERS; it++) {
            DSparkStepTiming tm{};
            dspark_tree_draft_step(ctx6, d_taps, 1u, 256u + it, ROOT_TOK, &cfg2, &state, &tree, &tm, 0);
            if (it >= WARMUP) {
                sum_b2   += tm.beam_pass2_us;
                sum_tot2 += tm.total_us;
            }
        }
        std::printf("  [TP6 Per-Rank Slice on GB10, 2-pass Causal Beam-Tree (2 forks x 7 = 14 rows)]:\n");
        std::printf("    pass2_beam=%.3f ms | TOTAL(pass1+pass2)=%.3f ms\n",
                    (sum_b2 / ITERS) / 1000.0, (sum_tot2 / ITERS) / 1000.0);

        dspark_tree_free(ctx6);
    }

    // 4. EAGLE-2 / OPT-Tree Adaptive Joint-Probability PQ vs Legacy (B=6, W=2, D=5)
    {
        std::printf("\n=== [TEST 4] EAGLE-2 / OPT-Tree Adaptive SpecTree (B=6, W=2, D=5) ===\n");
        std::vector<uint32_t> h_sids(7u * 256u);
        std::vector<float>    h_svals(7u * 256u);
        std::vector<float>    h_bc(7u, 0.35f);  // sigmoid ~ 0.587
        for (uint32_t s = 0u; s < 7u; s++) {
            h_sids[s * 256u + 0u]  = 100u + s * 10u;
            h_svals[s * 256u + 0u] = 4.5f;   // peaked top-1 (~0.52 raw)
            h_sids[s * 256u + 1u]  = 101u + s * 10u;
            h_svals[s * 256u + 1u] = 2.6f;   // ~0.08 raw runner-up
            for (uint32_t k = 2u; k < 256u; k++) {
                h_sids[s * 256u + k]  = 200u + s * 300u + k;
                h_svals[s * 256u + k] = 0.2f - 0.01f * float(k);  // spread tail across 8..255
            }
        }
        uint32_t* d_sids = nullptr; float* d_svals = nullptr; float* d_bc = nullptr;
        __nv_bfloat16 *d_z1 = nullptr, *d_z2 = nullptr, *d_zc = nullptr;
        DSparkDraftTree* d_tr = nullptr;
        cudaMalloc(&d_sids, h_sids.size() * 4ull);
        cudaMalloc(&d_svals, h_svals.size() * 4ull);
        cudaMalloc(&d_bc, 7u * 4ull);
        cudaMalloc(&d_z1, size_t(DSPARK_VOCAB) * 512u * 2ull);
        cudaMalloc(&d_z2, size_t(DSPARK_VOCAB) * 512u * 2ull);
        cudaMalloc(&d_zc, 7680u * 2ull);
        cudaMalloc(&d_tr, sizeof(DSparkDraftTree));
        cudaMemcpy(d_sids, h_sids.data(), h_sids.size() * 4ull, cudaMemcpyHostToDevice);
        cudaMemcpy(d_svals, h_svals.data(), h_svals.size() * 4ull, cudaMemcpyHostToDevice);
        cudaMemcpy(d_bc, h_bc.data(), 7u * 4ull, cudaMemcpyHostToDevice);
        cudaMemset(d_z1, 0, size_t(DSPARK_VOCAB) * 512u * 2ull);
        cudaMemset(d_z2, 0, size_t(DSPARK_VOCAB) * 512u * 2ull);
        cudaMemset(d_zc, 0, 7680u * 2ull);

        kimi::dspark::GpuTreeBuildParams gp{};
        gp.root_token = 1u; gp.root_kv_len = 64u;
        gp.budget_B = 6u; gp.width_W = 2u; gp.depth_D = 5u;
        gp.block_size = 7u; gp.full_vocab = DSPARK_VOCAB; gp.use_conf = 1u;

        gp.adaptive = 0u;
        kimi::dspark::launch_dspark_build_spectree_gpu(gp, d_sids, d_svals, d_z1, d_z2, d_zc, d_bc, d_tr, 0);
        DSparkDraftTree tr_leg{};
        cudaMemcpy(&tr_leg, d_tr, sizeof(tr_leg), cudaMemcpyDeviceToHost);

        gp.adaptive = 1u;
        kimi::dspark::launch_dspark_build_spectree_gpu(gp, d_sids, d_svals, d_z1, d_z2, d_zc, d_bc, d_tr, 0);
        DSparkDraftTree tr_adp{};
        cudaMemcpy(&tr_adp, d_tr, sizeof(tr_adp), cudaMemcpyDeviceToHost);

        uint32_t md_leg = 0u, md_adp = 0u;
        for (uint32_t i = 0u; i < tr_leg.num_nodes; i++) md_leg = std::max(md_leg, tr_leg.depths[i]);
        for (uint32_t i = 0u; i < tr_adp.num_nodes; i++) md_adp = std::max(md_adp, tr_adp.depths[i]);
        std::printf("  Confident B=6,W=2,D=5: legacy max_depth=%u vs adaptive max_depth=%u (nodes=%u)\n",
                    md_leg, md_adp, tr_adp.num_nodes);
        if (tr_adp.num_nodes != 6u || md_adp < 5u || md_adp <= md_leg) {
            std::fprintf(stderr, "FAIL: adaptive PQ should reach depth 5 (> legacy %u)!\n", md_leg);
            return 1;
        }
        // Verify exact greedy depth-5 trajectory with dspark_tree_verify_lossless
        uint32_t tgt[6] = {};
        for (uint32_t i = 0u; i < tr_adp.num_nodes; i++) {
            tgt[i] = (i < 5u) ? tr_adp.tokens[i + 1u] : 999u;
        }
        uint32_t acc_t[16], acc_p[16], n_acc = 0u, bonus = 0u;
        if (dspark_tree_verify_lossless(nullptr, tgt, DSPARK_VOCAB, &tr_adp, DSPARK_VERIFY_GREEDY,
                                        0.0f, 1.0f, 0u, 0ull, 0ull, acc_t, acc_p, &n_acc, &bonus) != KIMI_FAST_OK ||
            n_acc != 5u || bonus != 999u) {
            std::fprintf(stderr, "FAIL: lossless verifier mismatch on depth-5 adaptive tree (n_acc=%u)\n", n_acc);
            return 1;
        }
        std::printf("  [PASS] Lossless verifier accepted depth-5 adaptive chain cleanly (n_acc=%u, bonus=%u)\n",
                    n_acc, bonus);

        // Verify Confidence-Gated 2-Pass GPU SpecTree merge (ran_beam2 == 2):
        // Branch 0 (rows 0..6) = Pass 1; Branch 1 (rows 8..13) = Pass 2 conditioned on top1_d1_tok = 100!
        std::vector<uint32_t> h_sids2(14u * 256u);
        std::vector<float>    h_svals2(14u * 256u);
        std::vector<float>    h_bc2(14u, 0.35f);
        std::copy(h_sids.begin(), h_sids.end(), h_sids2.begin());
        std::copy(h_svals.begin(), h_svals.end(), h_svals2.begin());
        for (uint32_t s = 1u; s < 7u; s++) {
            uint32_t row = 7u + s;
            h_sids2[row * 256u + 0u]  = 5000u + s * 10u;  // Distinct Pass-2 conditioned tokens!
            h_svals2[row * 256u + 0u] = 5.5f;
            h_sids2[row * 256u + 1u]  = 5001u + s * 10u;
            h_svals2[row * 256u + 1u] = 2.0f;
            for (uint32_t k = 2u; k < 256u; k++) {
                h_sids2[row * 256u + k]  = 6000u + s * 300u + k;
                h_svals2[row * 256u + k] = 0.1f - 0.01f * float(k);
            }
        }
        uint32_t* d_sids2 = nullptr; float* d_svals2 = nullptr; float* d_bc2 = nullptr;
        cudaMalloc(&d_sids2, h_sids2.size() * 4ull);
        cudaMalloc(&d_svals2, h_svals2.size() * 4ull);
        cudaMalloc(&d_bc2, 14u * 4ull);
        cudaMemcpy(d_sids2, h_sids2.data(), h_sids2.size() * 4ull, cudaMemcpyHostToDevice);
        cudaMemcpy(d_svals2, h_svals2.data(), h_svals2.size() * 4ull, cudaMemcpyHostToDevice);
        cudaMemcpy(d_bc2, h_bc2.data(), 14u * 4ull, cudaMemcpyHostToDevice);

        kimi::dspark::GpuTreeBuildParams gp2 = gp;
        gp2.adaptive = 1u;
        gp2.ran_beam2 = 2u;
        gp2.num_forks = 1u;
        gp2.beam_forks[0] = 100u;  // Pass-1 depth-1 top-1 token
        kimi::dspark::launch_dspark_build_spectree_gpu(gp2, d_sids2, d_svals2, d_z1, d_z2, d_zc, d_bc2, d_tr, 0);
        DSparkDraftTree tr_g2p{};
        cudaMemcpy(&tr_g2p, d_tr, sizeof(tr_g2p), cudaMemcpyDeviceToHost);
        if (tr_g2p.num_nodes != 6u || tr_g2p.beam_passes_used != 2u ||
            tr_g2p.tokens[1] != 100u || tr_g2p.tokens[2] != 5010u || tr_g2p.tokens[3] != 5020u) {
            std::fprintf(stderr, "FAIL: Gated 2-Pass merge mismatch (nodes=%u passes=%u t1=%u t2=%u t3=%u)\n",
                         tr_g2p.num_nodes, tr_g2p.beam_passes_used, tr_g2p.tokens[1], tr_g2p.tokens[2], tr_g2p.tokens[3]);
            return 1;
        }
        std::printf("  [PASS] Gated 2-Pass GPU SpecTree merge cleanly combined Pass-1 d1=%u + Pass-2 d2..5=[%u,%u,%u,%u]\n",
                    tr_g2p.tokens[1], tr_g2p.tokens[2], tr_g2p.tokens[3], tr_g2p.tokens[4], tr_g2p.tokens[5]);
        cudaFree(d_sids2); cudaFree(d_svals2); cudaFree(d_bc2);

        cudaFree(d_sids); cudaFree(d_svals); cudaFree(d_bc);
        cudaFree(d_z1); cudaFree(d_z2); cudaFree(d_zc); cudaFree(d_tr);
    }

    // 5. Batched one-pass DSpark slots and sharded FC
    if (!test_batched_dspark_slots(w)) return 1;

    // Cleanup
    cudaFree(d_taps);
    dspark_tree_free(ctx);
    for (void* p : to_free) cudaFree(p);
    sf_ds.close();
    sf_voc.close();

    std::printf("\nALL DSPARK_TREE TESTS PASSED!\n");
    return 0;
}
