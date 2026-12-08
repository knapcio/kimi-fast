// bench_ctx_v6_prune.cu — Certified DSA pruning oracle + cold-L2 latency bench for ctx_v6.
//
// Uses ONLY the public ctx_v6 API, so the same source builds against older libkimi_ctx_v6.a
// revisions for A/B runs. For every (distribution, context, M) case it:
//   1. Runs exhaustive (prune=0) and certified pruned (prune=1) Top-2048 for ALL M rows and
//      counts per-row diffs in (count, pos, slot, score) — the pass criterion is 0/2048.
//   2. Times exhaustive and pruned selection with a 96 MiB L2 flush before every iteration
//      (cold-L2), plus back-to-back warm timing for continuity with the TEST 5 table.
//
// Usage: bench_ctx_v6_prune [layer3.safetensors] [--quick]
//   With a layer-3 safetensors path, the "real-w" distribution projects synthetic hidden
//   states through the real indexer wk / k_norm / q_a / q_norm / wq_b / weights_proj weights.
#include "kimi_ctx_v6.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

inline float bf16_to_f32(uint16_t b) {
    uint32_t u = uint32_t(b) << 16u;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16u) & 1u);
    return static_cast<uint16_t>(u >> 16u);
}

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint64_t next_u64() {
        s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
        return s * 0x2545F4914F6CDD1Dull;
    }
    float uniform_signed(float scale = 1.0f) {
        return (float(int32_t(next_u64() >> 40) - (1 << 23)) / float(1 << 23)) * scale;
    }
};

// Minimal safetensors lookup: finds "name":{..."data_offsets":[a,b]} in the JSON header.
struct TinySt {
    int fd = -1;
    std::string hdr;
    uint64_t base = 0;
    bool open(const char* path) {
        fd = ::open(path, O_RDONLY);
        if (fd < 0) return false;
        uint64_t n = 0;
        if (::pread(fd, &n, 8, 0) != 8 || n > (256ull << 20)) return false;
        hdr.resize(n);
        if (::pread(fd, hdr.data(), n, 8) != ssize_t(n)) return false;
        base = 8ull + n;
        return true;
    }
    bool read(const char* name, std::vector<uint16_t>& out, size_t elems) {
        std::string key = std::string("\"") + name + "\"";
        size_t p = hdr.find(key);
        if (p == std::string::npos) return false;
        p = hdr.find("\"data_offsets\"", p);
        if (p == std::string::npos) return false;
        p = hdr.find('[', p);
        uint64_t o0 = std::strtoull(hdr.c_str() + p + 1, nullptr, 10);
        out.resize(elems);
        size_t len = elems * 2u, done = 0;
        while (done < len) {
            ssize_t r = ::pread(fd, reinterpret_cast<uint8_t*>(out.data()) + done, len - done,
                                off_t(base + o0 + done));
            if (r <= 0) return false;
            done += size_t(r);
        }
        return true;
    }
    ~TinySt() { if (fd >= 0) ::close(fd); }
};

void cpu_gemv(const float* x, const uint16_t* w, uint32_t N, uint32_t K, float* out) {
#pragma omp parallel for schedule(static)
    for (int64_t n = 0; n < int64_t(N); n++) {
        const uint16_t* row = w + uint64_t(n) * K;
        double acc = 0.0;
        for (uint32_t k = 0; k < K; k++) acc += double(x[k]) * double(bf16_to_f32(row[k]));
        out[n] = float(acc);
    }
}

enum Dist : uint32_t {
    DIST_PAGE_TOPIC = 0,  // 1 topic per 256-token page (legacy TEST 3/5 distribution)
    DIST_TEMPORAL   = 1,  // topic segments of geometric length (mean ~85 tok), 32-tok aligned
    DIST_RANDOM     = 2,  // shuffled uniform random keys (worst case, ~0% prunable)
    DIST_NEAR_TIE   = 3,  // adversarial near-ties within a few ULPs
    DIST_ALL_EQUAL  = 4,  // every key identical
    DIST_REAL_W     = 5,  // real-weight projections of temporal topic hidden states
};
const char* dist_name(uint32_t d) {
    switch (d) {
        case DIST_PAGE_TOPIC: return "page-topic";
        case DIST_TEMPORAL:   return "temporal";
        case DIST_RANDOM:     return "random";
        case DIST_NEAR_TIE:   return "near-tie";
        case DIST_ALL_EQUAL:  return "all-equal";
        default:              return "real-w";
    }
}

__device__ __forceinline__ uint64_t mix64(uint64_t x) {
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}
__device__ __forceinline__ float unif_signed(uint64_t x) {
    return float(int32_t(mix64(x) >> 40) - (1 << 23)) / float(1 << 23);
}
// Topic of a temporal segment: a new segment starts at a 32-token chunk with p = 3/8.
__device__ __forceinline__ uint32_t temporal_topic(uint32_t pos, uint64_t seed) {
    uint32_t c = pos >> 5u;
    uint32_t s = c;
    for (uint32_t back = 0u; back < 32u && s > 0u; back++) {
        if ((mix64(seed ^ (uint64_t(s) * 0xD1B54A32D192ED03ull)) & 7u) < 3u) break;
        s--;
    }
    return uint32_t(mix64(seed ^ 0x5151ull ^ (uint64_t(s) * 0x9E3779B97F4A7C15ull)) >> 59u);
}

// One CTA per owned page, one thread per token.
// real_base: [32 topics + 8 noise, 128] FP32 pre-norm projections (DIST_REAL_W only)
// real_w/real_b: [128] FP32 k_norm weight / bias (DIST_REAL_W only)
__global__ __launch_bounds__(256, 2)
void gen_keys_kernel(__nv_bfloat16* __restrict__ pages, const uint32_t* __restrict__ owned,
                     uint32_t num_owned, uint32_t kv_len, uint32_t dist, uint64_t seed,
                     const float* __restrict__ real_base, const float* __restrict__ real_w,
                     const float* __restrict__ real_b)
{
    uint32_t phys = blockIdx.x, tid = threadIdx.x;
    if (phys >= num_owned) return;
    uint32_t lp = owned[phys];
    uint32_t pos = (lp << CTX_V6_PAGE_SHIFT) + tid;
    if (pos >= kv_len) return;
    __nv_bfloat16* dst = pages + (uint64_t(phys) * CTX_V6_PAGE_TOKENS + tid) * CTX_V6_DSA_DIM;
    uint64_t hb = seed ^ (uint64_t(pos) * 0x9E3779B97F4A7C15ull);

    if (dist == DIST_ALL_EQUAL) {
        for (uint32_t d = 0u; d < CTX_V6_DSA_DIM; d++) dst[d] = __float2bfloat16_rn(d < 16u ? 0.25f : 0.0f);
        return;
    }
    if (dist == DIST_REAL_W) {
        // Pre-norm key = topic projection + sum_j c_j * jitter_j, then center + RMSNorm + affine
        // with the real k_norm weight / bias. x_d is recomputed per pass (no local array).
        const uint32_t topic = temporal_topic(pos, seed);
        float c[8];
        for (uint32_t j = 0u; j < 8u; j++) c[j] = 0.18f * unif_signed(hb ^ (0x77ull + j));
        auto x_at = [&](uint32_t d) {
            float x = real_base[topic * CTX_V6_DSA_DIM + d];
            for (uint32_t j = 0u; j < 8u; j++) x = fmaf(c[j], real_base[(32u + j) * CTX_V6_DSA_DIM + d], x);
            return x;
        };
        float mean = 0.0f;
        for (uint32_t d = 0u; d < CTX_V6_DSA_DIM; d++) mean += x_at(d);
        mean *= (1.0f / float(CTX_V6_DSA_DIM));
        float sq = 0.0f;
        for (uint32_t d = 0u; d < CTX_V6_DSA_DIM; d++) { float v = x_at(d) - mean; sq = fmaf(v, v, sq); }
        const float inv = rsqrtf(sq * (1.0f / float(CTX_V6_DSA_DIM)) + KIMI_RMS_EPS);
        for (uint32_t d = 0u; d < CTX_V6_DSA_DIM; d++) {
            dst[d] = __float2bfloat16_rn(fmaf((x_at(d) - mean) * inv, real_w[d], real_b[d]));
        }
        return;
    }
    uint32_t topic = (dist == DIST_PAGE_TOPIC) ? ((lp * 2654435761u) >> 27u)
                   : (dist == DIST_TEMPORAL)   ? temporal_topic(pos, seed) : 0u;
    for (uint32_t d = 0u; d < CTX_V6_DSA_DIM; d++) {
        float noise = unif_signed(hb ^ (uint64_t(d) * 0xBF58476D1CE4E5B9ull));
        float val;
        if (dist == DIST_PAGE_TOPIC || dist == DIST_TEMPORAL) {
            val = (((d >> 2u) == topic) ? 1.8f : -0.15f) + noise * 0.12f;
        } else if (dist == DIST_RANDOM) {
            val = noise * 0.5f;
        } else {
            float base_v = (d < 8u) ? 0.5f : 0.0f;
            val = base_v + ((d == 0u) ? (float(lp & 7u) * 1e-3f + float(tid & 3u) * 1e-4f) : noise * 0.01f);
        }
        dst[d] = __float2bfloat16_rn(val);
    }
}

__global__ void flush_l2_kernel(uint4* buf, size_t n, uint32_t salt) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    for (; i < n; i += size_t(gridDim.x) * blockDim.x) buf[i] = make_uint4(salt, uint32_t(i), salt, 0u);
}

struct RealW {
    bool ok = false;
    std::vector<float> key_base;           // [40, 128] pre-norm projections
    std::vector<float> knw, knb;           // [128]
    std::vector<uint16_t> q;               // [16, 32, 128] BF16
    std::vector<float> w;                  // [16, 32]
};

bool load_real_weights(const char* path, RealW& rw) {
    TinySt st;
    if (!path || !st.open(path)) return false;
    std::vector<uint16_t> wqa, wqn, wqb, wk, knw, knb, widx;
    bool ok = st.read("self_attn.q_a_proj.bf16", wqa, 1536ull * 7168u) &&
              st.read("self_attn.q_a_layernorm.weight", wqn, 1536u) &&
              st.read("self_attn.indexer.wq_b.bf16", wqb, 4096ull * 1536u) &&
              st.read("self_attn.indexer.wk.bf16", wk, 128ull * 7168u) &&
              st.read("self_attn.indexer.k_norm.weight", knw, 128u) &&
              st.read("self_attn.indexer.k_norm.bias", knb, 128u) &&
              st.read("self_attn.indexer.weights_proj.bf16", widx, 32ull * 7168u);
    if (!ok) return false;
    Rng rng(0xC0FFEE1234ull);
    // 32 topic hidden states + 8 jitter directions, projected through the real indexer wk.
    std::vector<std::vector<float>> xt(32, std::vector<float>(7168));
    rw.key_base.assign(40u * 128u, 0.0f);
    for (uint32_t t = 0; t < 40u; t++) {
        std::vector<float> x(7168);
        for (float& v : x) v = rng.uniform_signed(t < 32u ? 0.35f : 0.12f);
        if (t < 32u) xt[t] = x;
        cpu_gemv(x.data(), wk.data(), 128u, 7168u, &rw.key_base[t * 128u]);
    }
    rw.knw.resize(128); rw.knb.resize(128);
    for (uint32_t d = 0; d < 128u; d++) { rw.knw[d] = bf16_to_f32(knw[d]); rw.knb[d] = bf16_to_f32(knb[d]); }
    // Queries: hidden state = topic (r * 5) % 32 hidden state + small noise, real q path.
    rw.q.resize(16u * 4096u);
    rw.w.resize(16u * 32u);
    for (uint32_t r = 0; r < 16u; r++) {
        std::vector<float> x = xt[(r * 5u) % 32u];
        for (float& v : x) v += rng.uniform_signed(0.05f);
        std::vector<float> qa(1536), qi(4096), hw(32);
        cpu_gemv(x.data(), wqa.data(), 1536u, 7168u, qa.data());
        double sq = 0.0;
        for (float v : qa) sq += double(v) * v;
        double inv = 1.0 / std::sqrt(sq / 1536.0 + double(KIMI_RMS_EPS));
        for (uint32_t i = 0; i < 1536u; i++) qa[i] = float(qa[i] * inv * bf16_to_f32(wqn[i]));
        cpu_gemv(qa.data(), wqb.data(), 4096u, 1536u, qi.data());
        cpu_gemv(x.data(), widx.data(), 32u, 7168u, hw.data());
        for (uint32_t i = 0; i < 4096u; i++) rw.q[r * 4096u + i] = f32_to_bf16(qi[i]);
        for (uint32_t h = 0; h < 32u; h++) rw.w[r * 32u + h] = bf16_to_f32(f32_to_bf16(hw[h]));
    }
    rw.ok = true;
    return true;
}

// Synthetic topic-aligned queries: row r favors topics {(h % 3) + 3 * (r % 4)} per head.
void make_synth_queries(std::vector<uint16_t>& q, std::vector<float>& w) {
    Rng rng(0x1122334455667788ull);
    q.resize(16u * 4096u);
    w.resize(16u * 32u);
    for (uint32_t r = 0; r < 16u; r++) {
        for (uint32_t h = 0; h < 32u; h++) {
            uint32_t fav = (h % 3u) + 3u * (r % 4u);
            for (uint32_t d = 0; d < 128u; d++) {
                q[(r * 32u + h) * 128u + d] = f32_to_bf16(((d >> 2u) == fav) ? 1.5f : rng.uniform_signed(0.15f));
            }
            w[r * 32u + h] = ((h & 3u) == 3u) ? -0.4f : 0.8f;
        }
    }
}

struct Bufs {
    __nv_bfloat16* q = nullptr;
    float* w = nullptr;
    uint32_t *sl[2] = {}, *pos[2] = {}, *cnt[2] = {};
    float* sc[2] = {};
    uint4* flush = nullptr;
    size_t flush_n = 0;
};

void flush_l2(Bufs& b, uint32_t salt) {
    flush_l2_kernel<<<384, 256>>>(b.flush, b.flush_n, salt);
}

struct CaseResult {
    uint32_t diffs = 0, worst_row = 0;
    float prune = 0.f;
    float exh_cold = 0.f, pr_cold = 0.f, pr_warm = 0.f;
    bool ok = true;
};

uint32_t compare_rows(const Bufs& b, uint32_t M, uint32_t& worst_row) {
    std::vector<uint32_t> p0(M * 2048u), p1(M * 2048u), s0(M * 2048u), s1(M * 2048u), c0(M), c1(M);
    std::vector<float> f0(M * 2048u), f1(M * 2048u);
    cudaMemcpy(p0.data(), b.pos[0], p0.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(p1.data(), b.pos[1], p1.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(s0.data(), b.sl[0], s0.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(s1.data(), b.sl[1], s1.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(f0.data(), b.sc[0], f0.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(f1.data(), b.sc[1], f1.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(c0.data(), b.cnt[0], M * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(c1.data(), b.cnt[1], M * 4, cudaMemcpyDeviceToHost);
    uint32_t worst = 0;
    for (uint32_t r = 0; r < M; r++) {
        uint32_t d = (c0[r] != c1[r]) ? 2048u : 0u;
        uint32_t n = std::min(c0[r], 2048u);
        for (uint32_t i = 0; i < n && d == 0u; i++) {
            size_t k = size_t(r) * 2048u + i;
            if (p0[k] != p1[k] || s0[k] != s1[k] ||
                std::memcmp(&f0[k], &f1[k], 4) != 0) d++;
        }
        if (d > worst) { worst = d; worst_row = r; }
    }
    return worst;
}

float time_select(const CtxV6LayerPool& pool, CtxV6DsaScratch& sc, Bufs& b, uint32_t M,
                  uint32_t incl, uint32_t prune, bool cold, int iters) {
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    float total = 0.f;
    if (!cold) {
        for (int i = 0; i < 3; i++) {
            ctx_v6_dsa_select_topk(&pool, &sc, b.q, nullptr, b.w, nullptr, nullptr, M, 2048u, incl, prune,
                                   b.sl[1], b.pos[1], b.sc[1], b.cnt[1], nullptr, 0);
        }
        cudaEventRecord(e0, 0);
        for (int i = 0; i < iters; i++) {
            ctx_v6_dsa_select_topk(&pool, &sc, b.q, nullptr, b.w, nullptr, nullptr, M, 2048u, incl, prune,
                                   b.sl[1], b.pos[1], b.sc[1], b.cnt[1], nullptr, 0);
        }
        cudaEventRecord(e1, 0);
        cudaEventSynchronize(e1);
        cudaEventElapsedTime(&total, e0, e1);
    } else {
        for (int i = 0; i < iters + 2; i++) {
            flush_l2(b, uint32_t(i));
            cudaEventRecord(e0, 0);
            ctx_v6_dsa_select_topk(&pool, &sc, b.q, nullptr, b.w, nullptr, nullptr, M, 2048u, incl, prune,
                                   b.sl[1], b.pos[1], b.sc[1], b.cnt[1], nullptr, 0);
            cudaEventRecord(e1, 0);
            cudaEventSynchronize(e1);
            float ms = 0.f;
            cudaEventElapsedTime(&ms, e0, e1);
            if (i >= 2) total += ms;
        }
    }
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    return total * 1000.f / float(iters);
}

struct Case { uint32_t kv_len; uint32_t world; uint32_t rank; };

CaseResult run_case(const Case& c, uint32_t dist, uint32_t M, Bufs& b, const RealW& rw,
                    const float* d_real_base, const float* d_real_w, const float* d_real_b,
                    bool do_time, int iters) {
    CaseResult res;
    CtxV6PoolConfig pc{c.kv_len, c.rank, c.world, 1u};
    CtxV6LayerPool pool{};
    CtxV6DsaScratch sc{};
    if (ctx_v6_pool_init(&pc, &pool) != KIMI_FAST_OK ||
        ctx_v6_dsa_scratch_init(pool.max_local_pages, M, &sc) != KIMI_FAST_OK) {
        res.ok = false;
        return res;
    }
    pool.committed_kv_len = c.kv_len;
    gen_keys_kernel<<<pool.max_local_pages, 256>>>(pool.d_dsa_pages, pool.d_owned_pages,
                                                   pool.max_local_pages, c.kv_len, dist,
                                                   0x9E37ull + dist * 1315423911ull,
                                                   d_real_base, d_real_w, d_real_b);
    // Staged speculative keys (rank 0 only): reuse the first M committed keys + jitter-free copy.
    uint32_t incl = (c.rank == 0u) ? 1u : 0u;
    cudaMemcpy(pool.d_stage_dsa, pool.d_dsa_pages, size_t(M) * 128u * 2u, cudaMemcpyDeviceToDevice);
    pool.staged_dsa_count = M;
    ctx_v6_dsa_rebuild_bounds(&pool, c.kv_len, 0);
    cudaDeviceSynchronize();

    // Exactness: exhaustive vs pruned (both include_staged modes).
    for (uint32_t pass_incl = 0u; pass_incl <= incl; pass_incl++) {
        ctx_v6_dsa_select_topk(&pool, &sc, b.q, nullptr, b.w, nullptr, nullptr, M, 2048u, pass_incl, 0u,
                               b.sl[0], b.pos[0], b.sc[0], b.cnt[0], nullptr, 0);
        CtxV6DsaStats st{};
        ctx_v6_dsa_select_topk(&pool, &sc, b.q, nullptr, b.w, nullptr, nullptr, M, 2048u, pass_incl, 1u,
                               b.sl[1], b.pos[1], b.sc[1], b.cnt[1], &st, 0);
        if (cudaDeviceSynchronize() != cudaSuccess) { res.ok = false; break; }
        uint32_t wr = 0;
        uint32_t d = compare_rows(b, M, wr);
        if (d > res.diffs) { res.diffs = d; res.worst_row = wr; }
        if (pass_incl == 0u) res.prune = st.prune_ratio;
    }
    if (do_time && res.ok) {
        res.exh_cold = time_select(pool, sc, b, M, 0u, 0u, true, iters);
        res.pr_cold  = time_select(pool, sc, b, M, 0u, 1u, true, iters);
        res.pr_warm  = time_select(pool, sc, b, M, 0u, 1u, false, iters);
    }
    ctx_v6_dsa_scratch_free(&sc);
    ctx_v6_pool_free(&pool);
    if (cudaGetLastError() != cudaSuccess) res.ok = false;
    return res;
}

}  // namespace

int main(int argc, char** argv) {
    const char* l3 = nullptr;
    bool quick = false;
    int one[4] = {-1, 0, 0, 0};  // --case <dist> <kv_len> <world> <M>: single timed case (profiling)
    for (int i = 1; i < argc; i++) {
        if (std::strcmp(argv[i], "--quick") == 0) quick = true;
        else if (std::strcmp(argv[i], "--case") == 0 && i + 4 < argc) {
            for (int j = 0; j < 4; j++) one[j] = std::atoi(argv[++i]);
        } else l3 = argv[i];
    }
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);
    std::printf("Device: %s (sm_%d%d, %d SMs, L2 %.1f MiB)\n", prop.name, prop.major, prop.minor,
                prop.multiProcessorCount, double(prop.l2CacheSize) / double(1 << 20));

    // Certified-pruning metadata per rank for 24 MLA layers (6-way token-page sharding).
    for (uint64_t ctx : {1048576ull, 2097152ull}) {
        const uint64_t pages = ((ctx + CTX_V6_PAGE_TOKENS - 1u) / CTX_V6_PAGE_TOKENS + 5u) / 6u;
        const double page_mib = double(24ull * pages * sizeof(CtxV6PageBounds)) / double(1ull << 20);
        const double sub_mib = double(24ull * pages * CTX_V6_SUBS_PER_PAGE * sizeof(CtxV6SubBounds)) /
                               double(1ull << 20);
        std::printf("[MEM] %lluK sharded (%llu pages/rank, 24 layers): page bounds %.1f MiB + sub-page bounds "
                    "%.1f MiB = %.1f MiB/rank\n", (unsigned long long)(ctx >> 10), (unsigned long long)pages,
                    page_mib, sub_mib, page_mib + sub_mib);
    }

    RealW rw;
    bool have_real = load_real_weights(l3, rw);
    std::printf("Real layer-3 weights: %s\n", have_real ? "loaded" : "not available (real-w skipped)");

    std::vector<uint16_t> hq;
    std::vector<float> hw;
    make_synth_queries(hq, hw);

    Bufs b;
    cudaMalloc(&b.q, 16u * 4096u * 2u);
    cudaMalloc(&b.w, 16u * 32u * 4u);
    for (int i = 0; i < 2; i++) {
        cudaMalloc(&b.sl[i], 16u * 2048u * 4u);
        cudaMalloc(&b.pos[i], 16u * 2048u * 4u);
        cudaMalloc(&b.sc[i], 16u * 2048u * 4u);
        cudaMalloc(&b.cnt[i], 16u * 4u);
    }
    b.flush_n = (96ull << 20) / sizeof(uint4);
    cudaMalloc(&b.flush, b.flush_n * sizeof(uint4));

    float *d_rb = nullptr, *d_rw = nullptr, *d_rbias = nullptr;
    if (have_real) {
        cudaMalloc(&d_rb, rw.key_base.size() * 4);
        cudaMalloc(&d_rw, 128 * 4);
        cudaMalloc(&d_rbias, 128 * 4);
        cudaMemcpy(d_rb, rw.key_base.data(), rw.key_base.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_rw, rw.knw.data(), 128 * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_rbias, rw.knb.data(), 128 * 4, cudaMemcpyHostToDevice);
    }

    const int iters = quick ? 5 : 20;
    if (one[0] >= 0) {
        const bool real = (uint32_t(one[0]) == DIST_REAL_W);
        if (real && !have_real) return 1;
        cudaMemcpy(b.q, real ? rw.q.data() : hq.data(), 16u * 4096u * 2u, cudaMemcpyHostToDevice);
        cudaMemcpy(b.w, real ? rw.w.data() : hw.data(), 16u * 32u * 4u, cudaMemcpyHostToDevice);
        Case c{uint32_t(one[1]), uint32_t(one[2]), 0u};
        CaseResult r = run_case(c, uint32_t(one[0]), uint32_t(one[3]), b, rw, d_rb, d_rw, d_rbias, true, iters);
        std::printf("%s kv=%d world=%d M=%d: diffs=%u/2048 prune=%.2f%% exh_cold=%.1f us prune_cold=%.1f us prune_warm=%.1f us\n",
                    dist_name(uint32_t(one[0])), one[1], one[2], one[3], r.diffs, r.prune * 100.f,
                    r.exh_cold, r.pr_cold, r.pr_warm);
        return (r.ok && r.diffs == 0u) ? 0 : 1;
    }

    const Case timed[] = {
        {65536u, 1u, 0u}, {262144u, 1u, 0u},
        {65536u, 6u, 0u}, {262144u, 6u, 0u}, {1048576u, 6u, 0u},
    };
    const Case exact_only[] = {
        {8192u, 1u, 0u}, {262144u + 77u, 1u, 0u}, {1048576u, 6u, 3u}, {1048576u + 1000u, 6u, 5u},
    };
    const uint32_t Ms[] = {1u, 6u, 8u};
    const uint32_t timed_dists[] = {DIST_PAGE_TOPIC, DIST_TEMPORAL, DIST_REAL_W, DIST_RANDOM};
    const uint32_t exact_dists[] = {DIST_PAGE_TOPIC, DIST_TEMPORAL, DIST_REAL_W, DIST_RANDOM,
                                    DIST_NEAR_TIE, DIST_ALL_EQUAL};

    uint32_t total_fail = 0;
    std::printf("\n%-10s | %-18s | %2s | %9s | %7s | %10s | %10s | %10s\n", "dist", "context", "M",
                "diffs", "prune%", "exh cold", "prune cold", "prune warm");
    auto ctx_label = [](const Case& c) {
        char buf[64];
        const char* k = c.kv_len >= 1048576u ? "1M" : c.kv_len >= 262144u ? "262K" : c.kv_len >= 65536u ? "64K" : "8K";
        uint32_t extra = c.kv_len & 0xFFFu;
        if (c.world == 1u) std::snprintf(buf, sizeof(buf), "%s%s rep", k, extra ? "+" : "");
        else std::snprintf(buf, sizeof(buf), "%s%s shard r%u/%u", k, extra ? "+" : "", c.rank, c.world);
        return std::string(buf);
    };
    for (uint32_t dist : timed_dists) {
        if (dist == DIST_REAL_W && !have_real) continue;
        const bool real = (dist == DIST_REAL_W);
        cudaMemcpy(b.q, real ? rw.q.data() : hq.data(), 16u * 4096u * 2u, cudaMemcpyHostToDevice);
        cudaMemcpy(b.w, real ? rw.w.data() : hw.data(), 16u * 32u * 4u, cudaMemcpyHostToDevice);
        for (const Case& c : timed) {
            for (uint32_t M : Ms) {
                CaseResult r = run_case(c, dist, M, b, rw, d_rb, d_rw, d_rbias, true, iters);
                bool pass = r.ok && r.diffs == 0u;
                total_fail += pass ? 0u : 1u;
                std::printf("%-10s | %-18s | %2u | %4u/2048 | %6.2f%% | %7.1f us | %7.1f us | %7.1f us%s\n",
                            dist_name(dist), ctx_label(c).c_str(), M, r.diffs, r.prune * 100.f,
                            r.exh_cold, r.pr_cold, r.pr_warm, pass ? "" : "  <-- FAIL");
                std::fflush(stdout);
            }
        }
    }
    std::printf("\n-- exactness-only sweep (all distributions, M=1/6/8, include_staged 0/1) --\n");
    for (uint32_t dist : exact_dists) {
        if (dist == DIST_REAL_W && !have_real) continue;
        const bool real = (dist == DIST_REAL_W);
        cudaMemcpy(b.q, real ? rw.q.data() : hq.data(), 16u * 4096u * 2u, cudaMemcpyHostToDevice);
        cudaMemcpy(b.w, real ? rw.w.data() : hw.data(), 16u * 32u * 4u, cudaMemcpyHostToDevice);
        const Case* list = exact_only;
        size_t n = sizeof(exact_only) / sizeof(exact_only[0]);
        std::vector<Case> cases(list, list + n);
        if (dist == DIST_NEAR_TIE || dist == DIST_ALL_EQUAL) {
            cases.insert(cases.end(), std::begin(timed), std::end(timed));
        }
        for (const Case& c : cases) {
            for (uint32_t M : Ms) {
                CaseResult r = run_case(c, dist, M, b, rw, d_rb, d_rw, d_rbias, false, iters);
                bool pass = r.ok && r.diffs == 0u;
                total_fail += pass ? 0u : 1u;
                std::printf("%-10s | %-18s | %2u | %4u/2048 | %6.2f%%%s\n", dist_name(dist),
                            ctx_label(c).c_str(), M, r.diffs, r.prune * 100.f, pass ? "" : "  <-- FAIL");
            }
        }
    }
    std::printf("\n%s (%u failing cases)\n", total_fail ? "BENCH FAILED" : "ALL EXACT (0/2048 diffs)", total_fail);
    return total_fail ? 1 : 0;
}
