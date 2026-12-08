// z2b_mxfp8_synth.h — Synthetic L1 tile-packed MXFP8 weights for the Z2B-MXFP8 tests (host only).
// Quantization mirrors pack_v6 quantize_bf16_to_l1_mxfp8_exact (UE8M0 ceil scale, E4M3FN RNE).
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

namespace z2b_synth {

inline uint8_t f32_to_e4m3fn(float v) {
    uint32_t u;
    std::memcpy(&u, &v, 4);
    const uint8_t sign = uint8_t((u >> 24) & 0x80u);
    const uint32_t a = u & 0x7FFFFFFFu;
    if (a > 0x7F800000u) return uint8_t(sign | 0x7Fu);
    if (a >= 0x43E00000u) return uint8_t(sign | 0x7Eu);
    if (a >= 0x3C800000u) {
        const uint32_t e4 = (a >> 23) - 120u;
        const uint32_t m3 = (a & 0x7FFFFFu) >> 20;
        const uint32_t rem = a & 0xFFFFFu;
        const bool up = rem > 0x80000u || (rem == 0x80000u && (m3 & 1u));
        uint32_t pay = (e4 << 3) | m3;
        if (up) pay++;
        if (pay > 0x7Eu) pay = 0x7Eu;
        return uint8_t(sign | pay);
    }
    const uint32_t e32 = a >> 23;
    if (e32 < 117u) return sign;
    const uint32_t sig = 0x800000u | (a & 0x7FFFFFu);
    const uint32_t sh = 141u - e32;
    const uint32_t q = sig >> sh;
    const uint32_t half = 1u << (sh - 1u);
    const uint32_t rem = sig & ((1u << sh) - 1u);
    const bool up = rem > half || (rem == half && (q & 1u));
    return uint8_t(sign | (q + (up ? 1u : 0u)));
}

inline float round_bf16(float v) {
    uint32_t u;
    std::memcpy(&u, &v, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    u &= 0xFFFF0000u;
    float r;
    std::memcpy(&r, &u, 4);
    return r;
}

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 0x1234567ull) {}
    uint64_t next() {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        return s;
    }
    float uni() { return float((next() >> 40) + 0.5) * (1.0f / 16777216.0f); }
    float gauss() {
        const float u1 = uni(), u2 = uni();
        return std::sqrt(-2.0f * std::log(u1)) * std::cos(6.28318530718f * u2);
    }
};

// heavy = 0: pure Gaussian rows; heavy = 1: 97% Gaussian + 3% x4 outliers (heavier-tailed, like trained weights).
inline void quantize_row_block(const float* v32, uint8_t* q32, uint8_t& sc) {
    float amax = 0.0f;
    for (int i = 0; i < 32; i++) amax = std::fmax(amax, std::fabs(v32[i]));
    const float s = std::fmax(amax, 1e-4f) * (1.0f / 448.0f);
    uint32_t ub;
    std::memcpy(&ub, &s, 4);
    uint32_t sb = ((ub >> 23) & 0xFFu) + ((ub & 0x7FFFFFu) != 0u);
    if (sb > 254u) sb = 254u;
    sc = uint8_t(sb);
    const uint32_t inv_bits = (254u - sb) << 23;
    float inv;
    std::memcpy(&inv, &inv_bits, 4);
    for (int i = 0; i < 32; i++) q32[i] = f32_to_e4m3fn(v32[i] * inv);
}

inline void make_l1_mxfp8(uint32_t N, uint32_t K, uint64_t seed, int heavy,
                          std::vector<uint8_t>& w_l1, std::vector<uint8_t>& scales) {
    const uint32_t P = K >> 6, KB = K >> 5;
    w_l1.assign(size_t(N) * K, 0u);
    scales.assign(size_t(N) * KB, 0u);
    unsigned nt = std::thread::hardware_concurrency();
    if (nt == 0u) nt = 4u;
    std::vector<std::thread> pool;
    for (unsigned ti = 0; ti < nt; ti++) {
        pool.emplace_back([&, ti]() {
            std::vector<float> row(K);
            for (uint32_t n = ti; n < N; n += nt) {
                Rng rng(seed ^ (uint64_t(n) << 20));
                const float sd = 0.012f * std::exp(0.35f * rng.gauss());
                for (uint32_t k = 0; k < K; k++) {
                    float x = sd * rng.gauss();
                    if (heavy && rng.uni() < 0.03f) x *= 4.0f;
                    row[k] = round_bf16(x);
                }
                for (uint32_t kb = 0; kb < KB; kb++) {
                    uint8_t q[32];
                    quantize_row_block(row.data() + size_t(kb) * 32u, q, scales[size_t(n) * KB + kb]);
                    const uint32_t p = kb >> 1, half = kb & 1u;
                    uint8_t* dst = w_l1.data() + (size_t(n >> 3) * P + p) * 512u + (n & 7u) * 64u + half * 32u;
                    std::memcpy(dst, q, 32u);
                }
            }
        });
    }
    for (auto& t : pool) t.join();
}

// Adversarial L1 MXFP8 for codec stress tests: uniform random E4M3 bytes (every exponent equally
// likely, so most weights escape to the last tier) and uniform random UE8M0 scales in [lo, hi].
inline void make_l1_random(uint32_t N, uint32_t K, uint64_t seed, uint32_t s_lo, uint32_t s_hi,
                           std::vector<uint8_t>& w_l1, std::vector<uint8_t>& scales) {
    Rng r(seed);
    w_l1.resize(size_t(N) * K);
    scales.resize(size_t(N) * (K >> 5));
    for (auto& b : w_l1) b = uint8_t(r.next() >> 56);
    for (auto& s : scales) s = uint8_t(s_lo + (r.next() >> 33) % (s_hi - s_lo + 1u));
}

}  // namespace z2b_synth
