// vision_v1/test_vision_parity.cu — Single-GPU parity & timing test for standalone vision_v1 module.
//
// Usage:
//   # 1) Self-contained synthetic kernel parity (no weight files required):
//   ./vision_v1/test_vision_parity --self-test
//
//   # 2) Full 27-layer MoonViT-3D + patchmergerv2 parity against upstream Python on 3 real images:
//   ./vision_v1/test_vision_parity --pack vision.kimi \
//       --case colors_rgb:ref_colors_patches.bin:ref_colors_fp32.bin:ref_colors_bf16.bin:22:66 \
//       --case alpha_text:ref_alpha_patches.bin:ref_alpha_fp32.bin:ref_alpha_bf16.bin:22:58 \
//       --case size_1024:ref_1024_patches.bin:ref_1024_fp32.bin:ref_1024_bf16.bin:74:74
#include "kimi_vision.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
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

static inline float bf16_bits_to_f32(uint16_t bits) {
    uint32_t u = uint32_t(bits) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

static inline uint16_t f32_to_bf16_bits(float v) {
    __nv_bfloat16 b = __float2bfloat16_rn(v);
    uint16_t bits = 0u;
    std::memcpy(&bits, &b, sizeof(bits));
    return bits;
}

static inline uint32_t lcg(uint32_t& s) {
    s = s * 1664525u + 1013904223u;
    return s;
}

static std::vector<float> read_f32_file(const std::string& path, size_t expected_floats) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    CHECK_TRUE(bool(f), "failed to open %s", path.c_str());
    const size_t bytes = size_t(f.tellg());
    CHECK_TRUE(bytes == expected_floats * sizeof(float),
               "%s: got %zu B, expected %zu B", path.c_str(), bytes, expected_floats * sizeof(float));
    std::vector<float> out(expected_floats);
    f.seekg(0, std::ios::beg);
    CHECK_TRUE(bool(f.read(reinterpret_cast<char*>(out.data()), std::streamsize(bytes))), "short read %s", path.c_str());
    return out;
}

struct Metrics {
    double rel_l2      = 0.0;
    double max_abs     = 0.0;
    double min_cos     = 1.0;
    double med_cos     = 1.0;
    bool   all_finite  = true;
};

static Metrics compare_rows(const std::vector<float>& got, const std::vector<float>& ref,
                            uint32_t rows, uint32_t cols) {
    Metrics m{};
    double diff_sq = 0.0, ref_sq = 0.0;
    std::vector<double> cosines(rows);
    for (uint32_t r = 0u; r < rows; r++) {
        double dot = 0.0, ng = 0.0, nr = 0.0;
        for (uint32_t c = 0u; c < cols; c++) {
            const float g = got[size_t(r) * cols + c];
            const float v = ref[size_t(r) * cols + c];
            if (!std::isfinite(g)) m.all_finite = false;
            const double d = double(g) - double(v);
            diff_sq += d * d;
            ref_sq  += double(v) * double(v);
            const double ad = std::fabs(d);
            if (ad > m.max_abs) m.max_abs = ad;
            dot += double(g) * double(v);
            ng  += double(g) * double(g);
            nr  += double(v) * double(v);
        }
        const double cosv = (ng > 0.0 && nr > 0.0) ? (dot / std::sqrt(ng * nr)) : 0.0;
        cosines[r] = cosv;
        if (cosv < m.min_cos) m.min_cos = cosv;
    }
    std::sort(cosines.begin(), cosines.end());
    m.med_cos = cosines[rows / 2u];
    m.rel_l2  = (ref_sq > 0.0) ? std::sqrt(diff_sq / ref_sq) : 0.0;
    return m;
}

// Self-contained synthetic kernel checks (no external pack/image files needed):
// verifies bilinear pos_emb, 2D RoPE + QKV split, FP32-accum RMSNorm, GELU-tanh/erf, 2x2 merge,
// and BF16 TC non-causal FlashAttention-2 (D=128) against CPU FP32 references.
static void run_self_test() {
    using namespace kimi_vision;
    constexpr uint32_t GH = 10u, GW = 14u;
    constexpr uint32_t L = GH * GW;  // 140 (non-multiple of 64 to test FlashAttention tail!)
    constexpr uint32_t H = VisionConfig::kHidden;     // 1024
    constexpr uint32_t NH = VisionConfig::kNumHeads;  // 12
    constexpr uint32_t HD = VisionConfig::kHeadDim;   // 128

    uint32_t seed = 0x12345678u;
    auto randf = [&]() { return float(int32_t((lcg(seed) >> 16u) & 0xFFFFu) - 32768) / 32768.0f; };

    // 1) FlashAttention-2 non-causal D=128 vs exact CPU FP32 attention across L = {4, 64, 140}
    const uint32_t fa_lens[3] = {4u, 64u, L};
    for (uint32_t li = 0u; li < 3u; li++) {
        const uint32_t cur_L = fa_lens[li];
        std::vector<uint16_t> hq(size_t(NH) * cur_L * HD), hk(size_t(NH) * cur_L * HD), hv(size_t(NH) * cur_L * HD);
        for (size_t i = 0; i < hq.size(); i++) {
            hq[i] = f32_to_bf16_bits(randf() * 0.5f);
            hk[i] = f32_to_bf16_bits(randf() * 0.5f);
            hv[i] = f32_to_bf16_bits(randf() * 0.5f);
        }
        __nv_bfloat16 *dq = nullptr, *dk = nullptr, *dv = nullptr, *dout = nullptr;
        CHECK_CUDA(cudaMalloc(&dq, hq.size() * 2u));
        CHECK_CUDA(cudaMalloc(&dk, hk.size() * 2u));
        CHECK_CUDA(cudaMalloc(&dv, hv.size() * 2u));
        CHECK_CUDA(cudaMalloc(&dout, size_t(cur_L) * NH * HD * 2u));
        CHECK_CUDA(cudaMemcpy(dq, hq.data(), hq.size() * 2u, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dk, hk.data(), hk.size() * 2u, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dv, hv.data(), hv.size() * 2u, cudaMemcpyHostToDevice));
        kernels::launch_flash_attn_noncausal_d128(dq, dk, dv, dout, cur_L, nullptr);
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<uint16_t> hout_b(size_t(cur_L) * NH * HD);
        CHECK_CUDA(cudaMemcpy(hout_b.data(), dout, hout_b.size() * 2u, cudaMemcpyDeviceToHost));
        std::vector<float> got(hout_b.size()), ref(hout_b.size(), 0.0f);
        for (size_t i = 0; i < hout_b.size(); i++) got[i] = bf16_bits_to_f32(hout_b[i]);

        const float scale = 1.0f / std::sqrt(float(HD));
        for (uint32_t h = 0u; h < NH; h++) {
            for (uint32_t q = 0u; q < cur_L; q++) {
                std::vector<float> scores(cur_L);
                float mx = -1e30f;
                for (uint32_t k = 0u; k < cur_L; k++) {
                    float dot = 0.0f;
                    for (uint32_t d = 0u; d < HD; d++) {
                        dot += bf16_bits_to_f32(hq[(size_t(h) * cur_L + q) * HD + d]) *
                               bf16_bits_to_f32(hk[(size_t(h) * cur_L + k) * HD + d]);
                    }
                    scores[k] = dot * scale;
                    if (scores[k] > mx) mx = scores[k];
                }
                float denom = 0.0f;
                for (uint32_t k = 0u; k < cur_L; k++) { scores[k] = std::exp(scores[k] - mx); denom += scores[k]; }
                for (uint32_t d = 0u; d < HD; d++) {
                    float acc = 0.0f;
                    for (uint32_t k = 0u; k < cur_L; k++) {
                        acc += (scores[k] / denom) * bf16_bits_to_f32(hv[(size_t(h) * cur_L + k) * HD + d]);
                    }
                    ref[size_t(q) * (NH * HD) + h * HD + d] = acc;
                }
            }
        }
        const Metrics fm = compare_rows(got, ref, cur_L, NH * HD);
        std::printf("[self-test] FlashAttn-2 D=128 L=%u: rel_l2=%.3e max_abs=%.3e min_cos=%.6f\n",
                    cur_L, fm.rel_l2, fm.max_abs, fm.min_cos);
        CHECK_TRUE(fm.all_finite && fm.rel_l2 < 1e-2 && fm.min_cos > 0.9999,
                   "FlashAttn-2 self-test L=%u failed: rel_l2=%.3e min_cos=%.6f", cur_L, fm.rel_l2, fm.min_cos);
        cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dout);
    }

    // 2) 2D Interleaved RoPE + QKV split kernel check
    {
        const size_t qkv_elems = size_t(L) * 3u * NH * HD;
        std::vector<uint16_t> hqkv(qkv_elems);
        for (size_t i = 0; i < qkv_elems; i++) hqkv[i] = f32_to_bf16_bits(randf());
        float *dcos = nullptr, *dsin = nullptr;
        __nv_bfloat16 *dqkv = nullptr, *dq = nullptr, *dk = nullptr, *dv = nullptr;
        CHECK_CUDA(cudaMalloc(&dcos, size_t(L) * 64u * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&dsin, size_t(L) * 64u * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&dqkv, qkv_elems * 2u));
        CHECK_CUDA(cudaMalloc(&dq, size_t(NH) * L * HD * 2u));
        CHECK_CUDA(cudaMalloc(&dk, size_t(NH) * L * HD * 2u));
        CHECK_CUDA(cudaMalloc(&dv, size_t(NH) * L * HD * 2u));
        CHECK_CUDA(cudaMemcpy(dqkv, hqkv.data(), qkv_elems * 2u, cudaMemcpyHostToDevice));
        kernels::launch_rope_cos_sin_2d(dcos, dsin, GH, GW, nullptr);
        kernels::launch_qkv_split_rope(dqkv, dcos, dsin, dq, dk, dv, L, nullptr);
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<uint16_t> gq_b(size_t(NH) * L * HD), gk_b(size_t(NH) * L * HD), gv_b(size_t(NH) * L * HD);
        CHECK_CUDA(cudaMemcpy(gq_b.data(), dq, gq_b.size() * 2u, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(gk_b.data(), dk, gk_b.size() * 2u, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(gv_b.data(), dv, gv_b.size() * 2u, cudaMemcpyDeviceToHost));
        std::vector<float> gq(gq_b.size()), rq(gq_b.size()), gk(gk_b.size()), rk(gk_b.size()), gv(gv_b.size()), rv(gv_b.size());
        for (size_t i = 0; i < gq_b.size(); i++) {
            gq[i] = bf16_bits_to_f32(gq_b[i]);
            gk[i] = bf16_bits_to_f32(gk_b[i]);
            gv[i] = bf16_bits_to_f32(gv_b[i]);
        }
        for (uint32_t p = 0u; p < L; p++) {
            const uint32_t row = p / GW, col = p - row * GW;
            for (uint32_t h = 0u; h < NH; h++) {
                for (uint32_t pair = 0u; pair < 64u; pair++) {
                    const uint32_t f_idx = pair >> 1u;
                    const float freq = 1.0f / std::pow(10000.0f, float(f_idx * 4u) / float(HD));
                    const float ang = ((pair & 1u) == 0u ? float(col) : float(row)) * freq;
                    const float cs = std::cos(ang), sn = std::sin(ang);
                    const size_t dst_i = (size_t(h) * L + p) * HD + pair * 2u;
                    const size_t sq = size_t(p) * (3u * NH * HD) + h * HD + pair * 2u;
                    const size_t sk = size_t(p) * (3u * NH * HD) + (NH + h) * HD + pair * 2u;
                    const size_t sv = size_t(p) * (3u * NH * HD) + (2u * NH + h) * HD + pair * 2u;
                    const float qa = bf16_bits_to_f32(hqkv[sq]), qb = bf16_bits_to_f32(hqkv[sq + 1u]);
                    rq[dst_i]      = qa * cs - qb * sn;
                    rq[dst_i + 1u] = qa * sn + qb * cs;
                    const float ka = bf16_bits_to_f32(hqkv[sk]), kb = bf16_bits_to_f32(hqkv[sk + 1u]);
                    rk[dst_i]      = ka * cs - kb * sn;
                    rk[dst_i + 1u] = ka * sn + kb * cs;
                    rv[dst_i]      = bf16_bits_to_f32(hqkv[sv]);
                    rv[dst_i + 1u] = bf16_bits_to_f32(hqkv[sv + 1u]);
                }
            }
        }
        const Metrics mq = compare_rows(gq, rq, NH * L, HD);
        const Metrics mk = compare_rows(gk, rk, NH * L, HD);
        const Metrics mv = compare_rows(gv, rv, NH * L, HD);
        std::printf("[self-test] RoPE2D+QKV: q_l2=%.3e k_l2=%.3e v_max=%.3e\n", mq.rel_l2, mk.rel_l2, mv.max_abs);
        CHECK_TRUE(mq.all_finite && mq.rel_l2 < 5e-3 && mk.all_finite && mk.rel_l2 < 5e-3 && mv.max_abs == 0.0,
                   "RoPE2D+QKV self-test failed");
        cudaFree(dcos); cudaFree(dsin); cudaFree(dqkv); cudaFree(dq); cudaFree(dk); cudaFree(dv);
    }

    // 3) GELU-tanh, GELU-erf, and BF16 residual add checks
    {
        constexpr uint32_t GN = 4096u;
        std::vector<uint16_t> ha(GN), hb(GN);
        for (uint32_t i = 0u; i < GN; i++) {
            ha[i] = f32_to_bf16_bits(randf() * 3.0f);
            hb[i] = f32_to_bf16_bits(randf() * 3.0f);
        }
        __nv_bfloat16 *da = nullptr, *db = nullptr;
        CHECK_CUDA(cudaMalloc(&da, GN * 2u));
        CHECK_CUDA(cudaMalloc(&db, GN * 2u));

        // GELU-tanh
        CHECK_CUDA(cudaMemcpy(da, ha.data(), GN * 2u, cudaMemcpyHostToDevice));
        kernels::launch_gelu_tanh_inplace(da, GN, nullptr);
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<uint16_t> gt_b(GN);
        CHECK_CUDA(cudaMemcpy(gt_b.data(), da, GN * 2u, cudaMemcpyDeviceToHost));
        std::vector<float> gt(GN), rt(GN);
        for (uint32_t i = 0u; i < GN; i++) {
            const float v = bf16_bits_to_f32(ha[i]);
            gt[i] = bf16_bits_to_f32(gt_b[i]);
            rt[i] = 0.5f * v * (1.0f + std::tanh(0.7978845608028654f * (v + 0.044715f * v * v * v)));
        }
        const Metrics mt = compare_rows(gt, rt, 1u, GN);

        // GELU-erf
        CHECK_CUDA(cudaMemcpy(da, ha.data(), GN * 2u, cudaMemcpyHostToDevice));
        kernels::launch_gelu_erf_inplace(da, GN, nullptr);
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<uint16_t> ge_b(GN);
        CHECK_CUDA(cudaMemcpy(ge_b.data(), da, GN * 2u, cudaMemcpyDeviceToHost));
        std::vector<float> ge(GN), re(GN);
        for (uint32_t i = 0u; i < GN; i++) {
            const float v = bf16_bits_to_f32(ha[i]);
            ge[i] = bf16_bits_to_f32(ge_b[i]);
            re[i] = 0.5f * v * (1.0f + std::erf(v * 0.7071067811865475f));
        }
        const Metrics me = compare_rows(ge, re, 1u, GN);

        // BF16 add
        CHECK_CUDA(cudaMemcpy(da, ha.data(), GN * 2u, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(db, hb.data(), GN * 2u, cudaMemcpyHostToDevice));
        kernels::launch_bf16_add_inplace(da, db, GN, nullptr);
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<uint16_t> gs_b(GN);
        CHECK_CUDA(cudaMemcpy(gs_b.data(), da, GN * 2u, cudaMemcpyDeviceToHost));
        for (uint32_t i = 0u; i < GN; i++) {
            const uint16_t exp_b = f32_to_bf16_bits(bf16_bits_to_f32(ha[i]) + bf16_bits_to_f32(hb[i]));
            CHECK_TRUE(gs_b[i] == exp_b, "bf16_add mismatch at %u", i);
        }
        std::printf("[self-test] GELU-tanh l2=%.3e | GELU-erf l2=%.3e | bf16_add exact\n", mt.rel_l2, me.rel_l2);
        CHECK_TRUE(mt.all_finite && mt.rel_l2 < 5e-3 && me.all_finite && me.rel_l2 < 5e-3, "GELU self-test failed");
        cudaFree(da); cudaFree(db);
    }

    // 4) Bilinear pos_emb (64x64 -> 10x14) + RMSNorm (eps=2^-23) + 2x2 merge check
    std::vector<uint16_t> hpos(64u * 64u * H), hx(size_t(L) * H), hw(H);
    for (size_t i = 0; i < hpos.size(); i++) hpos[i] = f32_to_bf16_bits(randf());
    for (size_t i = 0; i < hx.size(); i++)   hx[i]   = f32_to_bf16_bits(randf());
    for (size_t i = 0; i < hw.size(); i++)   hw[i]   = f32_to_bf16_bits(0.5f + 0.5f * randf());

    __nv_bfloat16 *dpos = nullptr, *dx = nullptr, *dw = nullptr, *dnorm = nullptr, *dmerge = nullptr;
    CHECK_CUDA(cudaMalloc(&dpos, hpos.size() * 2u));
    CHECK_CUDA(cudaMalloc(&dx, hx.size() * 2u));
    CHECK_CUDA(cudaMalloc(&dw, hw.size() * 2u));
    CHECK_CUDA(cudaMalloc(&dnorm, hx.size() * 2u));
    CHECK_CUDA(cudaMalloc(&dmerge, size_t(L / 4u) * 4u * H * 2u));
    CHECK_CUDA(cudaMemcpy(dpos, hpos.data(), hpos.size() * 2u, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dx, hx.data(), hx.size() * 2u, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dw, hw.data(), hw.size() * 2u, cudaMemcpyHostToDevice));

    const float eps_test = VisionConfig{}.vt_norm_eps;
    kernels::launch_add_pos_emb_bilinear(dx, dpos, GH, GW, nullptr);
    kernels::launch_rmsnorm_bf16(dx, dw, dnorm, L, H, eps_test, nullptr);
    kernels::launch_sd2_merge_2x2(dnorm, dmerge, GH, GW, nullptr);
    CHECK_CUDA(cudaDeviceSynchronize());

    // CPU reference for bilinear + rmsnorm + merge
    std::vector<float> cpu_x(size_t(L) * H);
    for (uint32_t r = 0u; r < GH; r++) {
        float sy = std::max(0.0f, (float(r) + 0.5f) * (64.0f / float(GH)) - 0.5f);
        uint32_t y0 = std::min<uint32_t>(63u, uint32_t(std::floor(sy)));
        if (y0 == 63u) sy = 63.0f;
        uint32_t y1 = std::min<uint32_t>(63u, y0 + 1u);
        float wy = sy - float(y0);
        for (uint32_t c = 0u; c < GW; c++) {
            float sx = std::max(0.0f, (float(c) + 0.5f) * (64.0f / float(GW)) - 0.5f);
            uint32_t x0 = std::min<uint32_t>(63u, uint32_t(std::floor(sx)));
            if (x0 == 63u) sx = 63.0f;
            uint32_t x1 = std::min<uint32_t>(63u, x0 + 1u);
            float wx = sx - float(x0);
            const uint32_t p = r * GW + c;
            float sq = 0.0f;
            for (uint32_t ch = 0u; ch < H; ch++) {
                float ip = (1 - wy) * (1 - wx) * bf16_bits_to_f32(hpos[(y0 * 64u + x0) * H + ch]) +
                           (1 - wy) * wx       * bf16_bits_to_f32(hpos[(y0 * 64u + x1) * H + ch]) +
                           wy       * (1 - wx) * bf16_bits_to_f32(hpos[(y1 * 64u + x0) * H + ch]) +
                           wy       * wx       * bf16_bits_to_f32(hpos[(y1 * 64u + x1) * H + ch]);
                float v = bf16_bits_to_f32(f32_to_bf16_bits(bf16_bits_to_f32(hx[p * H + ch]) +
                                                            bf16_bits_to_f32(f32_to_bf16_bits(ip))));
                cpu_x[p * H + ch] = v;
                sq += v * v;
            }
            float inv = 1.0f / std::sqrt(sq / float(H) + eps_test);
            for (uint32_t ch = 0u; ch < H; ch++) {
                cpu_x[p * H + ch] = bf16_bits_to_f32(f32_to_bf16_bits(cpu_x[p * H + ch] * inv * bf16_bits_to_f32(hw[ch])));
            }
        }
    }
    const uint32_t N = (GH / 2u) * (GW / 2u);
    std::vector<float> cpu_merge(size_t(N) * 4u * H);
    for (uint32_t mr = 0u; mr < GH / 2u; mr++) {
        for (uint32_t mc = 0u; mc < GW / 2u; mc++) {
            const uint32_t tok = mr * (GW / 2u) + mc;
            for (uint32_t q = 0u; q < 4u; q++) {
                const uint32_t pr = mr * 2u + (q >> 1u), pc = mc * 2u + (q & 1u);
                std::memcpy(&cpu_merge[(size_t(tok) * 4u + q) * H], &cpu_x[(size_t(pr) * GW + pc) * H], H * sizeof(float));
            }
        }
    }
    std::vector<uint16_t> hmerge_b(size_t(N) * 4u * H);
    CHECK_CUDA(cudaMemcpy(hmerge_b.data(), dmerge, hmerge_b.size() * 2u, cudaMemcpyDeviceToHost));
    std::vector<float> got_m(hmerge_b.size());
    for (size_t i = 0; i < hmerge_b.size(); i++) got_m[i] = bf16_bits_to_f32(hmerge_b[i]);
    const Metrics pm = compare_rows(got_m, cpu_merge, N, 4u * H);
    std::printf("[self-test] pos_emb+RMSNorm+merge2x2: rel_l2=%.3e max_abs=%.3e min_cos=%.6f\n",
                pm.rel_l2, pm.max_abs, pm.min_cos);
    CHECK_TRUE(pm.all_finite && pm.rel_l2 < 1e-3 && pm.min_cos > 0.99999,
               "pos_emb+norm+merge self-test failed");
    cudaFree(dpos); cudaFree(dx); cudaFree(dw); cudaFree(dnorm); cudaFree(dmerge);
}

// Self-test 5: 4-frame temporal axis (init_pos_emb_time=4, 1D sincos time_weight, repeated 2D RoPE,
// and sd2_tpool temporal mean + 2x2 spatial concat) vs exact CPU FP32 reference.
static void run_self_test_temporal_4frame() {
    using namespace kimi_vision;
    constexpr uint32_t T  = 4u, GH = 6u, GW = 8u;
    constexpr uint32_t SP = GH * GW;      // 48
    constexpr uint32_t L  = T * SP;       // 192
    constexpr uint32_t N  = (GH / 2u) * (GW / 2u);  // 12
    constexpr uint32_t H  = VisionConfig::kHidden;  // 1024
    constexpr uint32_t NH = VisionConfig::kNumHeads;
    constexpr uint32_t HD = VisionConfig::kHeadDim;

    uint32_t seed = 0x51A7E123u;
    auto randf = [&]() { return float(int32_t((lcg(seed) >> 16u) & 0xFFFFu) - 32768) / 32768.0f; };

    std::vector<uint16_t> hpos(64u * 64u * H), hx(size_t(L) * H);
    for (size_t i = 0; i < hpos.size(); i++) hpos[i] = f32_to_bf16_bits(randf());
    for (size_t i = 0; i < hx.size(); i++)   hx[i]   = f32_to_bf16_bits(randf());

    __nv_bfloat16 *dpos = nullptr, *dx = nullptr, *dmerge = nullptr;
    CHECK_CUDA(cudaMalloc(&dpos, hpos.size() * 2u));
    CHECK_CUDA(cudaMalloc(&dx, hx.size() * 2u));
    CHECK_CUDA(cudaMalloc(&dmerge, size_t(N) * 4u * H * 2u));
    CHECK_CUDA(cudaMemcpy(dpos, hpos.data(), hpos.size() * 2u, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dx, hx.data(), hx.size() * 2u, cudaMemcpyHostToDevice));

    kernels::launch_add_pos_emb_3d_bilinear(dx, dpos, T, GH, GW, nullptr);
    kernels::launch_sd2_tpool_merge_2x2(dx, dmerge, T, GH, GW, nullptr);
    CHECK_CUDA(cudaDeviceSynchronize());

    // Exact CPU reference matching upstream Learnable2DInterpPosEmbDivided_fixed + tpool_patch_merger
    std::vector<float> cpu_x(size_t(L) * H);
    for (uint32_t f = 0u; f < T; f++) {
        for (uint32_t r = 0u; r < GH; r++) {
            float sy = std::max(0.0f, (float(r) + 0.5f) * (64.0f / float(GH)) - 0.5f);
            uint32_t y0 = std::min<uint32_t>(63u, uint32_t(std::floor(sy)));
            if (y0 == 63u) sy = 63.0f;
            uint32_t y1 = std::min<uint32_t>(63u, y0 + 1u);
            float wy = sy - float(y0);
            for (uint32_t c = 0u; c < GW; c++) {
                float sx = std::max(0.0f, (float(c) + 0.5f) * (64.0f / float(GW)) - 0.5f);
                uint32_t x0 = std::min<uint32_t>(63u, uint32_t(std::floor(sx)));
                if (x0 == 63u) sx = 63.0f;
                uint32_t x1 = std::min<uint32_t>(63u, x0 + 1u);
                float wx = sx - float(x0);
                const uint32_t p = f * SP + r * GW + c;
                for (uint32_t ch = 0u; ch < H; ch++) {
                    float ip = (1 - wy) * (1 - wx) * bf16_bits_to_f32(hpos[(y0 * 64u + x0) * H + ch]) +
                               (1 - wy) * wx       * bf16_bits_to_f32(hpos[(y0 * 64u + x1) * H + ch]) +
                               wy       * (1 - wx) * bf16_bits_to_f32(hpos[(y1 * 64u + x0) * H + ch]) +
                               wy       * wx       * bf16_bits_to_f32(hpos[(y1 * 64u + x1) * H + ch]);
                    float pb = bf16_bits_to_f32(f32_to_bf16_bits(ip));
                    const uint32_t idx = (ch < H / 2u) ? ch : (ch - H / 2u);
                    const float omega = float(std::pow(10000.0, -double(idx) / double(H / 2u)));
                    const float tw = (ch < H / 2u) ? std::sin(float(f) * omega) : std::cos(float(f) * omega);
                    const float tb = bf16_bits_to_f32(f32_to_bf16_bits(tw));
                    const float p3 = bf16_bits_to_f32(f32_to_bf16_bits(pb + tb));
                    cpu_x[size_t(p) * H + ch] = bf16_bits_to_f32(f32_to_bf16_bits(bf16_bits_to_f32(hx[size_t(p) * H + ch]) + p3));
                }
            }
        }
    }
    std::vector<float> cpu_merge(size_t(N) * 4u * H);
    for (uint32_t mr = 0u; mr < GH / 2u; mr++) {
        for (uint32_t mc = 0u; mc < GW / 2u; mc++) {
            const uint32_t tok = mr * (GW / 2u) + mc;
            for (uint32_t q = 0u; q < 4u; q++) {
                const uint32_t pr = mr * 2u + (q >> 1u), pc = mc * 2u + (q & 1u);
                const uint32_t sp = pr * GW + pc;
                for (uint32_t ch = 0u; ch < H; ch++) {
                    float acc = 0.0f;
                    for (uint32_t f = 0u; f < T; f++) acc += cpu_x[(size_t(f) * SP + sp) * H + ch];
                    cpu_merge[(size_t(tok) * 4u + q) * H + ch] = bf16_bits_to_f32(f32_to_bf16_bits(acc / float(T)));
                }
            }
        }
    }
    std::vector<uint16_t> hmerge_b(size_t(N) * 4u * H);
    CHECK_CUDA(cudaMemcpy(hmerge_b.data(), dmerge, hmerge_b.size() * 2u, cudaMemcpyDeviceToHost));
    std::vector<float> got_m(hmerge_b.size());
    for (size_t i = 0; i < hmerge_b.size(); i++) got_m[i] = bf16_bits_to_f32(hmerge_b[i]);
    const Metrics pm = compare_rows(got_m, cpu_merge, N, 4u * H);
    std::printf("[self-test] 4-frame pos_emb_3d + sd2_tpool: rel_l2=%.3e max_abs=%.3e min_cos=%.6f\n",
                pm.rel_l2, pm.max_abs, pm.min_cos);
    CHECK_TRUE(pm.all_finite && pm.rel_l2 < 1e-3 && pm.min_cos > 0.99999,
               "4-frame temporal self-test failed");
    cudaFree(dpos); cudaFree(dx); cudaFree(dmerge);

    // Repeated 2D RoPE across T=4 frames: verify frame f == frame 0 for identical QKV rows
    const size_t qkv_elems = size_t(L) * 3u * NH * HD;
    std::vector<uint16_t> hqkv(qkv_elems);
    for (uint32_t f = 0u; f < T; f++) {
        for (uint32_t sp = 0u; sp < SP; sp++) {
            for (uint32_t j = 0u; j < 3u * NH * HD; j++) {
                hqkv[(size_t(f) * SP + sp) * (3u * NH * HD) + j] =
                    (f == 0u) ? f32_to_bf16_bits(randf()) : hqkv[size_t(sp) * (3u * NH * HD) + j];
            }
        }
    }
    float *dcos = nullptr, *dsin = nullptr;
    __nv_bfloat16 *dqkv = nullptr, *dq = nullptr, *dk = nullptr, *dv = nullptr;
    CHECK_CUDA(cudaMalloc(&dcos, size_t(SP) * 64u * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&dsin, size_t(SP) * 64u * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&dqkv, qkv_elems * 2u));
    CHECK_CUDA(cudaMalloc(&dq, size_t(NH) * L * HD * 2u));
    CHECK_CUDA(cudaMalloc(&dk, size_t(NH) * L * HD * 2u));
    CHECK_CUDA(cudaMalloc(&dv, size_t(NH) * L * HD * 2u));
    CHECK_CUDA(cudaMemcpy(dqkv, hqkv.data(), qkv_elems * 2u, cudaMemcpyHostToDevice));
    kernels::launch_rope_cos_sin_2d(dcos, dsin, GH, GW, nullptr);
    kernels::launch_qkv_split_rope(dqkv, dcos, dsin, dq, dk, dv, L, nullptr, SP);
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<uint16_t> gq_b(size_t(NH) * L * HD), gk_b(size_t(NH) * L * HD);
    CHECK_CUDA(cudaMemcpy(gq_b.data(), dq, gq_b.size() * 2u, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(gk_b.data(), dk, gk_b.size() * 2u, cudaMemcpyDeviceToHost));
    for (uint32_t h = 0u; h < NH; h++) {
        for (uint32_t f = 1u; f < T; f++) {
            for (uint32_t sp = 0u; sp < SP; sp++) {
                for (uint32_t d = 0u; d < HD; d++) {
                    const size_t i0 = (size_t(h) * L + sp) * HD + d;
                    const size_t if_ = (size_t(h) * L + f * SP + sp) * HD + d;
                    CHECK_TRUE(gq_b[if_] == gq_b[i0] && gk_b[if_] == gk_b[i0],
                               "4-frame repeated 2D RoPE mismatch at h=%u f=%u sp=%u d=%u", h, f, sp, d);
                }
            }
        }
    }
    cudaFree(dcos); cudaFree(dsin); cudaFree(dqkv); cudaFree(dq); cudaFree(dk); cudaFree(dv);
    std::printf("[self-test] 4-frame repeated 2D RoPE: bit-exact across frames 0..3\n");
    std::printf("PASS: test_vision_parity --self-test\n");
}

struct ImageCase {
    std::string name;
    std::string patches_path;
    std::string ref_fp32_path;
    std::string ref_bf16_path;
    uint32_t    t  = 1u;
    uint32_t    gh = 0u;
    uint32_t    gw = 0u;
};

static ImageCase parse_case(const std::string& spec, bool has_time) {
    // --case      name:patches.bin:ref_fp32.bin:ref_bf16.bin:gh:gw        (t = 1)
    // --clip-case name:patches.bin:ref_fp32.bin:ref_bf16.bin:t:gh:gw      (t in 1..4)
    std::vector<std::string> parts;
    size_t pos = 0;
    while (true) {
        size_t next = spec.find(':', pos);
        if (next == std::string::npos) { parts.push_back(spec.substr(pos)); break; }
        parts.push_back(spec.substr(pos, next - pos));
        pos = next + 1;
    }
    const size_t want = has_time ? 7u : 6u;
    CHECK_TRUE(parts.size() == want, "invalid case '%s' (want %zu colon-separated fields)", spec.c_str(), want);
    ImageCase tc{};
    tc.name          = parts[0];
    tc.patches_path  = parts[1];
    tc.ref_fp32_path = parts[2];
    tc.ref_bf16_path = (parts[3] == "-") ? "" : parts[3];
    tc.t             = has_time ? static_cast<uint32_t>(std::stoul(parts[4])) : 1u;
    tc.gh            = static_cast<uint32_t>(std::stoul(parts[has_time ? 5u : 4u]));
    tc.gw            = static_cast<uint32_t>(std::stoul(parts[has_time ? 6u : 5u]));
    return tc;
}

}  // namespace

int main(int argc, char** argv) {
    bool do_self_test = false;
    std::string pack_path;
    std::vector<ImageCase> cases;
    float vt_eps = kimi_vision::VisionConfig{}.vt_norm_eps;

    for (int i = 1; i < argc; i++) {
        const std::string arg = argv[i];
        if (arg == "--self-test") do_self_test = true;
        else if (arg == "--pack" && i + 1 < argc) pack_path = argv[++i];
        else if (arg == "--case" && i + 1 < argc) cases.push_back(parse_case(argv[++i], false));
        else if (arg == "--clip-case" && i + 1 < argc) cases.push_back(parse_case(argv[++i], true));
        else if (arg == "--vt-eps" && i + 1 < argc) vt_eps = std::stof(argv[++i]);
        else {
            std::fprintf(stderr,
                         "Usage: %s [--self-test] [--pack vision.kimi --case name:px:ref32:ref16:gh:gw ... "
                         "--clip-case name:px:ref32:ref16:t:gh:gw ...]\n",
                         argv[0]);
            return 2;
        }
    }
    if (!do_self_test && pack_path.empty()) do_self_test = true;
    if (do_self_test) {
        run_self_test();
        run_self_test_temporal_4frame();
    }

    if (!pack_path.empty()) {
        CHECK_TRUE(!cases.empty(), "--pack requires at least one --case or --clip-case");
        kimi_vision::VisionEncoder enc;
        std::string err;
        CHECK_TRUE(enc.init(pack_path.c_str(), nullptr, &err), "VisionEncoder::init failed: %s", err.c_str());
        std::printf("[vision_parity] loaded %s (%.2f MiB, xxh64=0x%016llx, vt_eps=%.6g)\n",
                    pack_path.c_str(), double(enc.weights().slab_bytes) / (1024.0 * 1024.0),
                    (unsigned long long)enc.weights().section_xxh, vt_eps);

        kimi_vision::VisionConfig cfg{};
        cfg.vt_norm_eps = vt_eps;
        cudaEvent_t ev0, ev1;
        CHECK_CUDA(cudaEventCreate(&ev0));
        CHECK_CUDA(cudaEventCreate(&ev1));

        std::vector<kimi_vision::VisionGrid> batch_grids;
        std::vector<float> batch_patches;
        std::vector<uint16_t> single_concat_bf16;

        for (const ImageCase& tc : cases) {
            const kimi_vision::VisionGrid g{tc.t, tc.gh, tc.gw};
            CHECK_TRUE(g.valid(), "invalid grid %ux%ux%u for %s", tc.t, tc.gh, tc.gw, tc.name.c_str());
            const uint32_t L = g.num_patches();
            const uint32_t N = g.num_tokens();
            const auto h_patches  = read_f32_file(tc.patches_path, size_t(L) * kimi_vision::VisionConfig::kPatchDim);
            const auto h_ref_fp32 = read_f32_file(tc.ref_fp32_path, size_t(N) * kimi_vision::VisionConfig::kTextHidden);

            float* d_in = nullptr;
            __nv_bfloat16* d_out = nullptr;
            CHECK_CUDA(cudaMalloc(&d_in, h_patches.size() * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_out, size_t(N) * kimi_vision::VisionConfig::kTextHidden * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMemcpy(d_in, h_patches.data(), h_patches.size() * sizeof(float), cudaMemcpyHostToDevice));

            // Warmup + timed run
            CHECK_TRUE(enc.forward_clip(d_in, g, d_out, nullptr, cfg, &err), "forward_clip(%s) failed: %s",
                       tc.name.c_str(), err.c_str());
            CHECK_CUDA(cudaDeviceSynchronize());
            CHECK_CUDA(cudaEventRecord(ev0));
            CHECK_TRUE(enc.forward_clip(d_in, g, d_out, nullptr, cfg, &err), "timed forward_clip(%s) failed: %s",
                       tc.name.c_str(), err.c_str());
            CHECK_CUDA(cudaEventRecord(ev1));
            CHECK_CUDA(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));

            std::vector<uint16_t> h_out_b(size_t(N) * kimi_vision::VisionConfig::kTextHidden);
            CHECK_CUDA(cudaMemcpy(h_out_b.data(), d_out, h_out_b.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            std::vector<float> h_out(h_out_b.size());
            for (size_t i = 0; i < h_out_b.size(); i++) h_out[i] = bf16_bits_to_f32(h_out_b[i]);

            const Metrics m32 = compare_rows(h_out, h_ref_fp32, N, kimi_vision::VisionConfig::kTextHidden);
            std::printf("  [%s] grid=%ux%ux%u L=%u N=%u | %.2f ms | vs FP32: rel_l2=%.4e max_abs=%.4e min_cos=%.5f med_cos=%.5f",
                        tc.name.c_str(), tc.t, tc.gh, tc.gw, L, N, ms, m32.rel_l2, m32.max_abs, m32.min_cos, m32.med_cos);
            Metrics m16{}, m_ref{};
            const bool have_bf16 = !tc.ref_bf16_path.empty();
            if (have_bf16) {
                const auto h_ref_bf16 = read_f32_file(tc.ref_bf16_path, size_t(N) * kimi_vision::VisionConfig::kTextHidden);
                m16   = compare_rows(h_out, h_ref_bf16, N, kimi_vision::VisionConfig::kTextHidden);
                m_ref = compare_rows(h_ref_bf16, h_ref_fp32, N, kimi_vision::VisionConfig::kTextHidden);
                std::printf(" | vs BF16: rel_l2=%.4e min_cos=%.5f med_cos=%.5f | ref BF16v32: rel_l2=%.4e min_cos=%.5f",
                            m16.rel_l2, m16.min_cos, m16.med_cos, m_ref.rel_l2, m_ref.min_cos);
            }
            std::printf("\n");
            // Compare against both BF16 (tight: same precision) and FP32 (calibrated against PyTorch's own
            // BF16-vs-FP32 drift: on flat/synthetic patches like colors_rgb_900x300, 27 pre-norm BF16 blocks
            // already drift to rel_l2=7.52e-2, min_cos=0.80255 between PyTorch BF16 and PyTorch FP32).
            const double fp32_lim     = have_bf16 ? std::max(0.08, 1.25 * m_ref.rel_l2) : ((tc.t > 1u) ? 0.12 : 0.08);
            const double fp32_min_cos = have_bf16 ? std::min(0.97, m_ref.min_cos - 0.03) : 0.75;
            CHECK_TRUE(m32.all_finite && m32.rel_l2 <= fp32_lim && m32.med_cos >= 0.998 && m32.min_cos >= fp32_min_cos,
                       "FP32 parity failed on %s: finite=%d rel_l2=%.4e (lim %.4e) min_cos=%.5f (lim %.5f) med_cos=%.5f",
                       tc.name.c_str(), int(m32.all_finite), m32.rel_l2, fp32_lim, m32.min_cos, fp32_min_cos, m32.med_cos);
            if (have_bf16) {
                CHECK_TRUE(m16.all_finite && m16.rel_l2 <= 5.0e-2 && m16.min_cos >= 0.98 && m16.med_cos >= 0.999,
                           "BF16 parity failed on %s: finite=%d rel_l2=%.4e min_cos=%.5f med_cos=%.5f",
                           tc.name.c_str(), int(m16.all_finite), m16.rel_l2, m16.min_cos, m16.med_cos);
            }

            batch_grids.push_back(g);
            batch_patches.insert(batch_patches.end(), h_patches.begin(), h_patches.end());
            single_concat_bf16.insert(single_concat_bf16.end(), h_out_b.begin(), h_out_b.end());
            cudaFree(d_in);
            cudaFree(d_out);
        }

        // Verify variable-grid forward_batch_host across all cases in one call (bit-identical to individual calls!)
        if (batch_grids.size() >= 2u) {
            std::vector<uint16_t> batch_out_bf16(single_concat_bf16.size(), 0u);
            CHECK_TRUE(enc.forward_batch_host(batch_patches.data(), batch_grids.data(),
                                              uint32_t(batch_grids.size()), batch_out_bf16.data(),
                                              nullptr, cfg, &err),
                       "forward_batch_host failed: %s", err.c_str());
            CHECK_TRUE(batch_out_bf16 == single_concat_bf16,
                       "forward_batch_host output differed from individual forward_clip calls!");
            std::printf("  [batch] %zu variable-grid items in 1 call: 0 differing BF16 bits vs single calls\n",
                        batch_grids.size());
        }

        CHECK_CUDA(cudaEventDestroy(ev0));
        CHECK_CUDA(cudaEventDestroy(ev1));
        std::printf("PASS: test_vision_parity (%zu cases)\n", cases.size());
    }
    return 0;
}
