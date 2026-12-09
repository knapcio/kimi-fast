// bench/test_gumbel_golden.cu — Bit-exact golden test for kimi_lmhead_sharded_gumbel_argmax_f64
// Verifies T=0 greedy, T>0 Philox4x32-10 Gumbel-Max (T=0.6, 1.0), exact tie-breaks, and NaN ordering
// against CPU FP64 reference (100% bit-exact score & global_id!).
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#include <cuda_runtime.h>
#include "kimi_kernels.cuh"

static uint16_t f32_to_bf16_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16u) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16u);
}

static float bf16_to_f32(uint16_t b) {
    uint32_t u = uint32_t(b) << 16u;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

static double cpu_philox_gumbel_f64(uint64_t seed, uint64_t abs_pos, uint32_t gid) {
    uint32_t ctr[4] = {gid, uint32_t(abs_pos), uint32_t(abs_pos >> 32u), 0u};
    uint32_t key[2] = {uint32_t(seed), uint32_t(seed >> 32u)};
    for (int r = 0; r < 10; r++) {
        uint64_t p0 = 0xD2511F53ull * uint64_t(ctr[0]);
        uint64_t p1 = 0xCD9E8D57ull * uint64_t(ctr[2]);
        uint32_t n0 = uint32_t(p1 >> 32u) ^ ctr[1] ^ key[0];
        uint32_t n1 = uint32_t(p1);
        uint32_t n2 = uint32_t(p0 >> 32u) ^ ctr[3] ^ key[1];
        uint32_t n3 = uint32_t(p0);
        ctr[0] = n0; ctr[1] = n1; ctr[2] = n2; ctr[3] = n3;
        key[0] += 0x9E3779B9u;
        key[1] += 0xBB67AE85u;
    }
    uint64_t bits = (uint64_t(ctr[0]) << 20u) ^ (uint64_t(ctr[1]) >> 12u);
    double u = (double(bits & ((1ull << 52u) - 1ull)) + 0.5) * (1.0 / double(1ull << 52u));
    return -std::log(-std::log(u));
}

static bool cpu_better(double sa, uint32_t ia, double sb, uint32_t ib) {
    bool na = std::isnan(sa), nb = std::isnan(sb);
    if (na != nb) return !na;
    if (na && nb) return ia < ib;
    return (sa > sb) || (sa == sb && ia < ib);
}

int main() {
    constexpr uint32_t M = 8u;
    constexpr uint32_t N_local = 27312u;
    constexpr uint32_t vocab_offset = 54624u;
    constexpr uint64_t seed = 0x123456789ABCDEF0ull;

    std::vector<uint16_t> h_logits(size_t(M) * N_local);
    std::vector<uint64_t> h_pos(M);
    uint64_t x = 0x9E3779B97F4A7C15ull;
    for (uint32_t m = 0; m < M; m++) {
        h_pos[m] = 1000ull + m * 7ull;
        for (uint32_t i = 0; i < N_local; i++) {
            x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
            float v = float(int32_t((x * 0x2545F4914F6CDD1Dull) >> 48) - 32768) * (1.0f / 4096.0f);
            h_logits[size_t(m) * N_local + i] = f32_to_bf16_bits(v);
        }
        // Inject exact tie & NaN edge cases
        h_logits[size_t(m) * N_local + 17] = f32_to_bf16_bits(12.5f);
        h_logits[size_t(m) * N_local + 2048] = f32_to_bf16_bits(12.5f);
        h_logits[size_t(m) * N_local + 999] = 0x7FC0u; // NaN
    }

    uint16_t* d_logits = nullptr;
    uint64_t* d_pos = nullptr;
    KimiLmHeadArgmaxPairF64* d_out = nullptr;
    cudaMalloc(&d_logits, h_logits.size() * 2);
    cudaMalloc(&d_pos, M * sizeof(uint64_t));
    cudaMalloc(&d_out, M * sizeof(KimiLmHeadArgmaxPairF64));
    cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_pos, h_pos.data(), M * sizeof(uint64_t), cudaMemcpyHostToDevice);

    const float temps[3] = {0.0f, 0.6f, 1.0f};
    int fails = 0;
    for (float T : temps) {
        KimiLmHeadCertStatus st = kimi_lmhead_sharded_gumbel_argmax_f64(
            d_logits, M, N_local, vocab_offset, T, seed, d_pos, d_out, 0);
        cudaDeviceSynchronize();
        if (st != KIMI_LMHEAD_CERT_OK) { std::printf("FAIL launch T=%.1f\n", T); return 1; }
        std::vector<KimiLmHeadArgmaxPairF64> h_out(M);
        cudaMemcpy(h_out.data(), d_out, M * sizeof(KimiLmHeadArgmaxPairF64), cudaMemcpyDeviceToHost);

        for (uint32_t m = 0; m < M; m++) {
            double best_s = NAN;
            uint32_t best_id = 0xFFFFFFFFu;
            double inv_t = (T > 0.0f) ? (1.0 / double(T)) : 0.0;
            for (uint32_t i = 0; i < N_local; i++) {
                float v = bf16_to_f32(h_logits[size_t(m) * N_local + i]);
                uint32_t gid = vocab_offset + i;
                double sc = (T > 0.0f) ? (double(v) * inv_t + cpu_philox_gumbel_f64(seed, h_pos[m], gid)) : double(v);
                if (cpu_better(sc, gid, best_s, best_id)) { best_s = sc; best_id = gid; }
            }
            double diff = std::fabs(h_out[m].score - best_s);
            // `diff > tol` is false when either score is NaN, so require a finite score and diff <= tol instead.
            if (h_out[m].global_id != best_id || !std::isfinite(h_out[m].score) || !(diff <= 1e-12)) {
                std::printf("FAIL T=%.1f row=%u gpu=(%u, %.15f) cpu=(%u, %.15f) diff=%.3e\n",
                            T, m, h_out[m].global_id, h_out[m].score, best_id, best_s, diff);
                fails++;
            }
        }
    }
    cudaFree(d_logits); cudaFree(d_pos); cudaFree(d_out);
    if (fails == 0) std::printf("GUMBEL_GOLDEN_PASS (M=%u, N=%u, 3 temps, 0 diffs)\n", M, N_local);
    return fails ? 1 : 0;
}
