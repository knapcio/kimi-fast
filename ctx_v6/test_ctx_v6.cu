// test_ctx_v6.cu — Standalone Live GB10 Hardware Verification & Latency Suite for ctx_v6
//
// Tests:
//   1. Real Layer 3 Kimi-K3.1-Pro-exlr8-k1p5 DSA Indexer + MLA Parity vs CPU FP32
//   2. Exact Top-2048 Oracle (All-Equal Ties, 1-ULP Near-Ties, 6-Way Sharded 1M Context!)
//   3. Certified Lossless DSA Sub-Page Pruning Oracle Check (0 diffs + CPU-certified bounds)
//   4. 12-Node Branching SpecTree-Causal Paged MLA Equivalence + Accepted-Path Commit + OOM Gate
//   5. Live GB10 CUDA-Event Latency Table (8k, 64k, 262k, 1M 6-way sharded per-rank)
//   7. Commit-Path Page + Sub-Page Bounds Bit-Exactness (single + batched commit)
#include "kimi_ctx_v6.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cfenv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

// ============================================================================
// Minimal Safetensors Reader + BF16 / Deterministic PRNG Helpers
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
                    if (f == "dtype") e.dtype = read_str();
                    else if (f == "shape") {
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

static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = uint32_t(b) << 16u;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

static inline uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16u) & 1u;
    u += 0x7FFFu + lsb;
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

static void cpu_gemv_bf16(const float* x, const uint16_t* w, uint32_t N, uint32_t K, float* out) {
    #pragma omp parallel for schedule(static)
    for (int64_t n = 0; n < int64_t(N); n++) {
        const uint16_t* row = w + uint64_t(n) * K;
        double acc = 0.0;
        for (uint32_t k = 0; k < K; k++) acc += double(x[k]) * double(bf16_to_f32(row[k]));
        out[n] = float(acc);
    }
}

static void cpu_rmsnorm(const float* x, const uint16_t* w, uint32_t D, float* out) {
    double sq = 0.0;
    for (uint32_t i = 0; i < D; i++) sq += double(x[i]) * double(x[i]);
    double inv = 1.0 / std::sqrt(sq / double(D) + double(KIMI_RMS_EPS));
    for (uint32_t i = 0; i < D; i++) out[i] = float(double(x[i]) * inv * double(bf16_to_f32(w[i])));
}

static void cpu_center_rmsnorm_bias(
    const float* x, const uint16_t* w, const uint16_t* b, uint32_t D, float* out)
{
    double mean = 0.0;
    for (uint32_t i = 0; i < D; i++) mean += double(x[i]);
    mean /= double(D);
    double sq = 0.0;
    for (uint32_t i = 0; i < D; i++) {
        double c = double(x[i]) - mean;
        sq += c * c;
    }
    double inv = 1.0 / std::sqrt(sq / double(D) + double(KIMI_RMS_EPS));
    for (uint32_t i = 0; i < D; i++) {
        out[i] = float((double(x[i]) - mean) * inv * double(bf16_to_f32(w[i])) + double(bf16_to_f32(b[i])));
    }
}

// Independent exact CPU FP32 DSA scoring for 1 query row against N keys [N, 128] BF16
static void cpu_dsa_scores(
    const uint16_t* q_idx_bf16, // [32, 128]
    const float* head_w,        // [32]
    const uint16_t* keys_bf16,  // [N, 128]
    uint32_t N,
    std::vector<float>& out_scores)
{
    out_scores.resize(N);
    std::vector<float> qf(32u * 128u);
    for (uint32_t i = 0; i < 32u * 128u; i++) qf[i] = bf16_to_f32(q_idx_bf16[i]);

    #pragma omp parallel for schedule(static)
    for (int64_t k = 0; k < int64_t(N); k++) {
        const uint16_t* kp = keys_bf16 + uint64_t(k) * 128u;
        float kf[128];
        for (uint32_t d = 0; d < 128u; d++) kf[d] = bf16_to_f32(kp[d]);
        float total = 0.0f;
        for (uint32_t h = 0; h < 32u; h++) {
            float dot = 0.0f;
            const float* qh = qf.data() + h * 128u;
            for (uint32_t d = 0; d < 128u; d++) dot += qh[d] * kf[d];
            total += std::max(dot, 0.0f) * head_w[h];
        }
        out_scores[k] = total;
    }
}

// Independent exact CPU FP32 MLA attention for 1 query row (16 heads) against a list of BF16 KV vectors
static void cpu_mla_attend_row(
    const uint16_t* q_abs_bf16, // [16, 512]
    const uint16_t* q_pe_bf16,  // [16, 64]
    const std::vector<const uint16_t*>& kv_ptrs, // [n_keys], each [576] BF16
    std::vector<float>& out_lat) // [16, 512]
{
    const double SCALE = 1.0 / std::sqrt(128.0 + 64.0);
    out_lat.assign(16u * 512u, 0.0f);
    size_t nk = kv_ptrs.size();
    for (uint32_t h = 0; h < 16u; h++) {
        std::vector<double> sc(nk);
        double mx = -1e300;
        for (size_t k = 0; k < nk; k++) {
            const uint16_t* kv = kv_ptrs[k];
            double dot = 0.0;
            for (uint32_t d = 0; d < 512u; d++) {
                dot += double(bf16_to_f32(q_abs_bf16[h * 512u + d])) * double(bf16_to_f32(kv[d]));
            }
            for (uint32_t d = 0; d < 64u; d++) {
                dot += double(bf16_to_f32(q_pe_bf16[h * 64u + d])) * double(bf16_to_f32(kv[512u + d]));
            }
            sc[k] = dot * SCALE;
            mx = std::max(mx, sc[k]);
        }
        double l = 0.0;
        for (size_t k = 0; k < nk; k++) { sc[k] = std::exp(sc[k] - mx); l += sc[k]; }
        for (uint32_t d = 0; d < 512u; d++) {
            double acc = 0.0;
            for (size_t k = 0; k < nk; k++) {
                acc += (sc[k] / l) * double(bf16_to_f32(kv_ptrs[k][d]));
            }
            out_lat[h * 512u + d] = float(acc);
        }
    }
}

__device__ __forceinline__ uint64_t mix64_dev(uint64_t x) {
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

__device__ __forceinline__ uint32_t temporal_topic_id(uint32_t pos, uint64_t seed) {
    uint32_t s = pos >> 5u;
    for (uint32_t back = 0u; back < 32u && s > 0u; back++) {
        if ((mix64_dev(seed ^ (uint64_t(s) * 0xD1B54A32D192ED03ull)) & 7u) < 3u) break;
        s--;
    }
    return uint32_t(mix64_dev(seed ^ 0x5151ull ^ (uint64_t(s) * 0x9E3779B97F4A7C15ull)) >> 59u);
}

// Fast GPU clustered page generator for 64k / 262k / 1M stress & pruning benchmarks!
__global__ __launch_bounds__(256, 4)
void gen_clustered_dsa_keys_kernel(
    __nv_bfloat16* __restrict__ dsa_pages,
    const uint32_t* __restrict__ owned_pages,
    uint32_t num_owned_pages,
    uint32_t committed_kv_len,
    uint32_t mode,  // 0 = clustered semantic pages, 1 = shuffled random, 2 = all-equal ties, 3 = near-tie ULP,
                    // 4 = temporal topic segments
    uint64_t seed)
{
    uint32_t phys = blockIdx.x;
    uint32_t tid  = threadIdx.x;  // 0..255 (token in page)
    if (phys >= num_owned_pages) return;

    uint32_t lp = owned_pages[phys];
    uint32_t pos = (lp << CTX_V6_PAGE_SHIFT) + tid;
    if (pos >= committed_kv_len) return;

    __nv_bfloat16* dst = dsa_pages + (uint64_t(phys) * CTX_V6_PAGE_TOKENS + tid) * CTX_V6_DSA_DIM;

    if (mode == 2u) {
        // All-equal ties: every key identical -> every score identical!
        for (uint32_t d = 0u; d < CTX_V6_DSA_DIM; d++) {
            dst[d] = __float2bfloat16_rn((d < 16u) ? 0.25f : 0.0f);
        }
        return;
    }

    // Topic cluster id per logical page (32 distinct clusters -> realistic semantic locality!)
    // Mode 4: temporal topic segments (new topic at a 32-token boundary with p = 3/8, mean
    // ~85 tokens, NOT aligned to 64/256-token sub-pages/pages).
    uint32_t topic = (mode == 0u) ? ((lp * 2654435761u) >> 27u)
                   : (mode == 4u) ? temporal_topic_id(pos, seed)
                                  : ((pos * 2654435761u) >> 27u);
    uint64_t h_base = seed ^ (uint64_t(pos) * 0x9E3779B97F4A7C15ull);

    for (uint32_t d = 0u; d < CTX_V6_DSA_DIM; d++) {
        uint64_t x = h_base ^ (uint64_t(d) * 0xBF58476D1CE4E5B9ull);
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
        x = x ^ (x >> 31);
        float noise = (float(int32_t(x >> 40) - (1 << 23)) / float(1 << 23));

        float val;
        if (mode == 0u || mode == 4u) {
            // Clustered semantic page: strong topic direction on 4 dims + small per-token jitter
            float c = ((d >> 2u) == topic) ? 1.8f : -0.15f;
            val = c + noise * 0.12f;
        } else if (mode == 1u) {
            // Uniform shuffled random keys across all dims
            val = noise * 0.5f;
        } else {
            // Mode 3: Adversarial near-ties within tiny ULP band around a shared base
            float base_v = (d < 8u) ? 0.5f : 0.0f;
            val = base_v + ((d == 0u) ? (float(lp & 7u) * 1e-3f + float(tid & 3u) * 1e-4f) : noise * 0.01f);
        }
        dst[d] = __float2bfloat16_rn(val);
    }
}

__global__ __launch_bounds__(256, 4)
void gen_synthetic_mla_pages_kernel(
    __nv_bfloat16* __restrict__ mla_pages,
    uint32_t num_owned_pages,
    uint64_t seed)
{
    uint32_t phys = blockIdx.x;
    uint32_t tid  = threadIdx.x;
    if (phys >= num_owned_pages) return;
    __nv_bfloat16* page = mla_pages + uint64_t(phys) * CTX_V6_PAGE_TOKENS * CTX_V6_MLA_DIM;
    for (uint32_t t = 0u; t < CTX_V6_PAGE_TOKENS; t++) {
        uint64_t x = seed ^ (uint64_t(phys * 256u + t) * 0x9E3779B97F4A7C15ull) ^ tid;
        x ^= x >> 33; x *= 0xFF51AFD7ED558CCDull; x ^= x >> 33;
        float v = (float(int32_t(x >> 40) - (1 << 23)) / float(1 << 23)) * 0.25f;
        page[uint64_t(t) * CTX_V6_MLA_DIM + tid * 2u]      = __float2bfloat16_rn(v);
        page[uint64_t(t) * CTX_V6_MLA_DIM + tid * 2u + 1u] = __float2bfloat16_rn(-v * 0.5f);
        if (tid < 32u) {
            page[uint64_t(t) * CTX_V6_MLA_DIM + KIMI_KV_LATENT + tid * 2u]      = __float2bfloat16_rn(v * 0.3f);
            page[uint64_t(t) * CTX_V6_MLA_DIM + KIMI_KV_LATENT + tid * 2u + 1u] = __float2bfloat16_rn(v * 0.2f);
        }
    }
}

// Page + sub-page bounds after incremental updates must equal a full rebuild bit-for-bit.
static bool bounds_match_full_rebuild(CtxV6LayerPool& pool) {
    const size_t np = pool.max_local_pages, ns = np * CTX_V6_SUBS_PER_PAGE;
    std::vector<CtxV6PageBounds> p_inc(np), p_full(np);
    std::vector<CtxV6SubBounds> s_inc(ns), s_full(ns);
    cudaDeviceSynchronize();
    cudaMemcpy(p_inc.data(), pool.d_page_bounds, np * sizeof(CtxV6PageBounds), cudaMemcpyDeviceToHost);
    cudaMemcpy(s_inc.data(), pool.d_sub_bounds, ns * sizeof(CtxV6SubBounds), cudaMemcpyDeviceToHost);
    ctx_v6_dsa_rebuild_bounds(&pool, pool.committed_kv_len, 0);
    cudaDeviceSynchronize();
    cudaMemcpy(p_full.data(), pool.d_page_bounds, np * sizeof(CtxV6PageBounds), cudaMemcpyDeviceToHost);
    cudaMemcpy(s_full.data(), pool.d_sub_bounds, ns * sizeof(CtxV6SubBounds), cudaMemcpyDeviceToHost);
    return std::memcmp(p_inc.data(), p_full.data(), np * sizeof(CtxV6PageBounds)) == 0 &&
           std::memcmp(s_inc.data(), s_full.data(), ns * sizeof(CtxV6SubBounds)) == 0;
}

// CPU replica of the device decode frame: step = RU(RU(k_max - k_min) * 0x1.010102p-8).
static float sub_code_step_cpu(float mn, float mx) {
    const int old = std::fegetround();
    std::fesetround(FE_UPWARD);
    volatile float a = mx, b = mn, c = 0x1.010102p-8f;
    volatile float d = a - b;
    volatile float st = d * c;
    std::fesetround(old);
    return st;
}

// Independent CPU certification of every committed sub-page: all keys lie inside the decoded
// box, and inside the decoded-center ball of the stored radius. Returns #violations.
static uint64_t verify_sub_bounds_cpu(const CtxV6LayerPool& pool, uint32_t kv_len, uint32_t* n_checked) {
    const uint32_t np = pool.max_local_pages;
    std::vector<uint32_t> owned(np);
    std::vector<CtxV6PageBounds> pb(np);
    std::vector<CtxV6SubBounds> sb(size_t(np) * CTX_V6_SUBS_PER_PAGE);
    std::vector<uint16_t> keys(size_t(np) * CTX_V6_PAGE_TOKENS * CTX_V6_DSA_DIM);
    cudaDeviceSynchronize();
    cudaMemcpy(owned.data(), pool.d_owned_pages, np * 4u, cudaMemcpyDeviceToHost);
    cudaMemcpy(pb.data(), pool.d_page_bounds, pb.size() * sizeof(CtxV6PageBounds), cudaMemcpyDeviceToHost);
    cudaMemcpy(sb.data(), pool.d_sub_bounds, sb.size() * sizeof(CtxV6SubBounds), cudaMemcpyDeviceToHost);
    cudaMemcpy(keys.data(), pool.d_dsa_pages, keys.size() * 2u, cudaMemcpyDeviceToHost);
    uint64_t bad = 0u;
    uint32_t checked = 0u;
    for (uint32_t p = 0u; p < np; p++) {
        const uint32_t page_start = owned[p] << CTX_V6_PAGE_SHIFT;
        for (uint32_t s = 0u; s < CTX_V6_SUBS_PER_PAGE; s++) {
            const uint32_t s0 = page_start + s * CTX_V6_SUB_TOKENS;
            const uint32_t sv = (kv_len > s0) ? std::min(kv_len - s0, CTX_V6_SUB_TOKENS) : 0u;
            const CtxV6SubBounds& b = sb[size_t(p) * CTX_V6_SUBS_PER_PAGE + s];
            if (b.valid_count != sv) { bad++; continue; }
            if (sv == 0u) continue;
            checked++;
            float lo[CTX_V6_DSA_DIM], hi[CTX_V6_DSA_DIM], cc[CTX_V6_DSA_DIM];
            for (uint32_t d = 0u; d < CTX_V6_DSA_DIM; d++) {
                const float st = sub_code_step_cpu(pb[p].k_min[d], pb[p].k_max[d]);
                lo[d] = std::fmaf(float(b.lo_code[d]), st, pb[p].k_min[d]);
                hi[d] = std::fmaf(float(b.hi_code[d]), st, pb[p].k_min[d]);
                cc[d] = std::fmaf(float(b.c_code[d]), st, pb[p].k_min[d]);
            }
            for (uint32_t t = 0u; t < sv; t++) {
                const uint16_t* k = &keys[(size_t(p) * CTX_V6_PAGE_TOKENS + s * CTX_V6_SUB_TOKENS + t) * CTX_V6_DSA_DIM];
                double r2 = 0.0;
                for (uint32_t d = 0u; d < CTX_V6_DSA_DIM; d++) {
                    const float v = bf16_to_f32(k[d]);
                    if (!(v >= lo[d] && v <= hi[d])) bad++;
                    r2 += (double(v) - double(cc[d])) * (double(v) - double(cc[d]));
                }
                if (!(std::sqrt(r2) <= double(b.radius))) bad++;
            }
        }
    }
    if (n_checked) *n_checked = checked;
    return bad;
}

// ============================================================================
// TEST 1: Real Layer 3 Kimi-K3.1-Pro-exlr8-k1p5 DSA + MLA Parity vs CPU FP32
// ============================================================================
static bool test_real_layer3_parity(const char* layer3_path) {
    std::printf("\n=== [TEST 1] Real Layer 3 Kimi-K3.1-Pro-exlr8-k1p5 DSA + MLA Parity (8K) ===\n");
    MiniSt sf;
    if (!sf.open(layer3_path)) {
        std::fprintf(stderr, "ERROR: Cannot open %s\n", layer3_path);
        return false;
    }

    auto load_bf16 = [&](const std::string& name, size_t elems, std::vector<uint16_t>& out) -> bool {
        out.resize(elems);
        if (!sf.read_bytes(name, 0, out.data(), elems * 2ull)) {
            std::fprintf(stderr, "ERROR: Missing tensor %s\n", name.c_str());
            return false;
        }
        return true;
    };

    std::vector<uint16_t> w_qa, w_qnorm, w_wqb, w_wk, w_knorm_w, w_knorm_b, w_idxw;
    std::vector<uint16_t> w_kva, w_kvnorm, w_qb, w_kvb_tp6;

    bool ok = true;
    ok = ok && load_bf16("self_attn.q_a_proj.bf16",            1536ull * 7168u, w_qa);
    ok = ok && load_bf16("self_attn.q_a_layernorm.weight",     1536ull,         w_qnorm);
    ok = ok && load_bf16("self_attn.indexer.wq_b.bf16",        4096ull * 1536u, w_wqb);
    ok = ok && load_bf16("self_attn.indexer.wk.bf16",          128ull  * 7168u, w_wk);
    ok = ok && load_bf16("self_attn.indexer.k_norm.weight",    128ull,          w_knorm_w);
    ok = ok && load_bf16("self_attn.indexer.k_norm.bias",      128ull,          w_knorm_b);
    ok = ok && load_bf16("self_attn.indexer.weights_proj.bf16",32ull   * 7168u, w_idxw);
    ok = ok && load_bf16("self_attn.kv_a_proj_with_mqa.bf16",  576ull  * 7168u, w_kva);
    ok = ok && load_bf16("self_attn.kv_a_layernorm.weight",    512ull,          w_kvnorm);
    // Load TP6 rank-0 head slice (16 heads out of 96): q_b [16*192, 1536], kv_b [16*256, 512]
    w_qb.resize(16ull * 192u * 1536u);
    w_kvb_tp6.resize(16ull * 256u * 512u);
    ok = ok && sf.read_bytes("self_attn.q_b_proj.bf16",  0, w_qb.data(),      w_qb.size() * 2ull);
    ok = ok && sf.read_bytes("self_attn.kv_b_proj.bf16", 0, w_kvb_tp6.data(), w_kvb_tp6.size() * 2ull);
    sf.close();
    if (!ok) return false;

    // Project 4 real-weight query activations h[4, 7168] through REAL Layer 3 DSA + MLA weights!
    const uint32_t M = 4u;
    const uint32_t KV_LEN = 8192u;
    Rng rng(0x3141592653589793ull);

    std::vector<uint16_t> h_q_idx(M * 32u * 128u);
    std::vector<uint16_t> h_head_w_bf16(M * 32u);
    std::vector<float>    h_head_w_f32(M * 32u);
    std::vector<uint16_t> h_k_proj(M * 128u);
    std::vector<float>    cpu_k_idx(M * 128u);
    std::vector<uint16_t> h_kva_out(M * 576u);
    std::vector<float>    cpu_kv_normed(M * 576u);
    std::vector<uint16_t> h_q_abs(M * 16u * 512u);
    std::vector<uint16_t> h_q_pe(M * 16u * 64u);

    for (uint32_t r = 0; r < M; r++) {
        std::vector<float> x(7168u);
        for (float& v : x) v = rng.uniform_signed(0.35f);

        std::vector<float> qa(1536u), qr(1536u), qidx(4096u), kp(128u), hw(32u), kva(576u), qb(16u * 192u);
        cpu_gemv_bf16(x.data(), w_qa.data(), 1536u, 7168u, qa.data());
        cpu_rmsnorm(qa.data(), w_qnorm.data(), 1536u, qr.data());
        cpu_gemv_bf16(qr.data(), w_wqb.data(), 4096u, 1536u, qidx.data());
        cpu_gemv_bf16(x.data(), w_wk.data(), 128u, 7168u, kp.data());
        cpu_gemv_bf16(x.data(), w_idxw.data(), 32u, 7168u, hw.data());
        cpu_gemv_bf16(x.data(), w_kva.data(), 576u, 7168u, kva.data());
        cpu_gemv_bf16(qr.data(), w_qb.data(), 16u * 192u, 1536u, qb.data());

        for (uint32_t i = 0; i < 4096u; i++) h_q_idx[r * 4096u + i] = f32_to_bf16(qidx[i]);
        for (uint32_t i = 0; i < 32u; i++) {
            h_head_w_bf16[r * 32u + i] = f32_to_bf16(hw[i]);
            h_head_w_f32[r * 32u + i]  = bf16_to_f32(h_head_w_bf16[r * 32u + i]);
        }
        for (uint32_t i = 0; i < 128u; i++) h_k_proj[r * 128u + i] = f32_to_bf16(kp[i]);
        std::vector<float> kp_bf(128u);
        for (uint32_t i = 0; i < 128u; i++) kp_bf[i] = bf16_to_f32(h_k_proj[r * 128u + i]);
        cpu_center_rmsnorm_bias(kp_bf.data(), w_knorm_w.data(), w_knorm_b.data(), 128u, &cpu_k_idx[r * 128u]);

        for (uint32_t i = 0; i < 576u; i++) h_kva_out[r * 576u + i] = f32_to_bf16(kva[i]);
        std::vector<float> kva_bf(576u);
        for (uint32_t i = 0; i < 576u; i++) kva_bf[i] = bf16_to_f32(h_kva_out[r * 576u + i]);
        cpu_rmsnorm(kva_bf.data(), w_kvnorm.data(), 512u, &cpu_kv_normed[r * 576u]);
        for (uint32_t i = 512u; i < 576u; i++) cpu_kv_normed[r * 576u + i] = kva_bf[i];

        // Absorb q_nope[16, 128] @ W_uk[16, 128, 512] -> q_abs[16, 512]
        for (uint32_t h = 0; h < 16u; h++) {
            for (uint32_t d = 0; d < 64u; d++) {
                h_q_pe[(r * 16u + h) * 64u + d] = f32_to_bf16(qb[h * 192u + 128u + d]);
            }
            for (uint32_t l = 0; l < 512u; l++) {
                double acc = 0.0;
                for (uint32_t i = 0; i < 128u; i++) {
                    acc += double(qb[h * 192u + i]) *
                           double(bf16_to_f32(w_kvb_tp6[(h * 256u + i) * 512u + l]));
                }
                h_q_abs[(r * 16u + h) * 512u + l] = f32_to_bf16(float(acc));
            }
        }
    }

    // Create 8K pool and check GPU dsa_stage_keys + mla_stage_kv against CPU FP32!
    CtxV6PoolConfig pcfg{KV_LEN + 64u, 0u, 1u, 1u};
    CtxV6LayerPool pool{};
    CtxV6DsaScratch dsa_sc{};
    CtxV6MlaScratch mla_sc{};
    if (ctx_v6_pool_init(&pcfg, &pool) != KIMI_FAST_OK ||
        ctx_v6_dsa_scratch_init(pool.max_local_pages, M, &dsa_sc) != KIMI_FAST_OK ||
        ctx_v6_mla_scratch_init(M, &mla_sc) != KIMI_FAST_OK) {
        std::fprintf(stderr, "ERROR: pool/scratch init failed\n");
        return false;
    }

    __nv_bfloat16 *d_k_proj = nullptr, *d_knw = nullptr, *d_knb = nullptr;
    __nv_bfloat16 *d_kva = nullptr, *d_kvn = nullptr;
    cudaMalloc(&d_k_proj, h_k_proj.size() * 2);
    cudaMalloc(&d_knw, 128 * 2);
    cudaMalloc(&d_knb, 128 * 2);
    cudaMalloc(&d_kva, h_kva_out.size() * 2);
    cudaMalloc(&d_kvn, 512 * 2);
    cudaMemcpy(d_k_proj, h_k_proj.data(), h_k_proj.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_knw, w_knorm_w.data(), 128 * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_knb, w_knorm_b.data(), 128 * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_kva, h_kva_out.data(), h_kva_out.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_kvn, w_kvnorm.data(), 512 * 2, cudaMemcpyHostToDevice);

    ctx_v6_dsa_stage_keys(&pool, d_k_proj, d_knw, d_knb, M, 0);
    ctx_v6_mla_stage_kv(&pool, d_kva, d_kvn, M, 0);
    cudaDeviceSynchronize();

    std::vector<uint16_t> gpu_k_stage(M * 128u), gpu_kv_stage(M * 576u);
    cudaMemcpy(gpu_k_stage.data(), pool.d_stage_dsa, M * 128u * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(gpu_kv_stage.data(), pool.d_stage_mla, M * 576u * 2, cudaMemcpyDeviceToHost);

    float max_k_err = 0.0f, max_kv_err = 0.0f;
    for (size_t i = 0; i < cpu_k_idx.size(); i++) {
        max_k_err = std::max(max_k_err, std::fabs(bf16_to_f32(gpu_k_stage[i]) - cpu_k_idx[i]));
    }
    for (size_t i = 0; i < cpu_kv_normed.size(); i++) {
        max_kv_err = std::max(max_kv_err, std::fabs(bf16_to_f32(gpu_kv_stage[i]) - cpu_kv_normed[i]));
    }
    std::printf("  [PARITY] Real L3 Centered-Affine DSA k_idx max_err=%.6f | MLA kv_norm max_err=%.6f\n",
                max_k_err, max_kv_err);
    if (max_k_err > 0.02f || max_kv_err > 0.02f) {
        std::fprintf(stderr, "FAIL: Layer 3 stage norm parity exceeded tolerance!\n");
        return false;
    }

    // Populate 8192 realistic committed DSA keys & MLA KV (constructed from real Layer 3 projections + jitter)
    std::vector<uint16_t> h_comm_dsa(size_t(KV_LEN) * 128u);
    std::vector<uint16_t> h_comm_mla(size_t(KV_LEN) * 576u);
    for (uint32_t t = 0; t < KV_LEN; t++) {
        uint32_t base_r = t & 3u;
        float topic_s = ((t >> 8u) % 8u == 0u) ? 1.5f : 0.6f;
        for (uint32_t d = 0; d < 128u; d++) {
            float v = cpu_k_idx[base_r * 128u + d] * topic_s + rng.uniform_signed(0.25f);
            h_comm_dsa[size_t(t) * 128u + d] = f32_to_bf16(v);
        }
        for (uint32_t d = 0; d < 576u; d++) {
            float v = cpu_kv_normed[base_r * 576u + d] * 0.5f + rng.uniform_signed(0.15f);
            h_comm_mla[size_t(t) * 576u + d] = f32_to_bf16(v);
        }
    }
    __nv_bfloat16 *d_comm_dsa = nullptr, *d_comm_mla = nullptr;
    cudaMalloc(&d_comm_dsa, h_comm_dsa.size() * 2);
    cudaMalloc(&d_comm_mla, h_comm_mla.size() * 2);
    cudaMemcpy(d_comm_dsa, h_comm_dsa.data(), h_comm_dsa.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_comm_mla, h_comm_mla.data(), h_comm_mla.size() * 2, cudaMemcpyHostToDevice);
    // Ingest 8192 keys in small 137-token chunks to verify O(new_tokens) incremental bounds
    // match a full rebuild BIT-FOR-BIT across arbitrary page-boundary crossings!
    for (uint32_t pos = 0u; pos < KV_LEN; pos += 137u) {
        uint32_t ch = std::min(137u, KV_LEN - pos);
        ctx_v6_dsa_ingest_committed(&pool, d_comm_dsa + size_t(pos) * 128u, pos, ch, 0);
        ctx_v6_mla_ingest_committed(&pool, d_comm_mla + size_t(pos) * 576u, pos, ch, 0);
    }
    cudaDeviceSynchronize();
    {
        if (!bounds_match_full_rebuild(pool)) {
            std::fprintf(stderr, "FAIL: Incremental chunked ingest bounds differed from full rebuild!\n");
            return false;
        }
        uint32_t n_sub = 0u;
        uint64_t viol = verify_sub_bounds_cpu(pool, pool.committed_kv_len, &n_sub);
        if (viol != 0u) {
            std::fprintf(stderr, "FAIL: %llu sub-page bound violations (CPU certification)!\n",
                         (unsigned long long)viol);
            return false;
        }
        std::printf("  [PARITY] Incremental O(new_tokens) 137-tok chunk ingest page + sub-page bounds: BIT-EXACT vs full rebuild; %u sub-pages CPU-certified (0 violations)\n", n_sub);
    }

    // Run GPU Exact DSA Top-2048 (Exhaustive + Certified Pruned) & MLA Attention on row 0..3
    __nv_bfloat16 *d_q_idx = nullptr, *d_hw_bf = nullptr, *d_q_abs = nullptr, *d_q_pe = nullptr, *d_mla_out = nullptr;
    uint32_t *d_sl = nullptr, *d_pos = nullptr, *d_cnt = nullptr;
    float *d_sc = nullptr;
    cudaMalloc(&d_q_idx, h_q_idx.size() * 2);
    cudaMalloc(&d_hw_bf, h_head_w_bf16.size() * 2);
    cudaMalloc(&d_q_abs, h_q_abs.size() * 2);
    cudaMalloc(&d_q_pe, h_q_pe.size() * 2);
    cudaMalloc(&d_mla_out, M * 16u * 512u * 2);
    cudaMalloc(&d_sl, M * 2048u * 4);
    cudaMalloc(&d_pos, M * 2048u * 4);
    cudaMalloc(&d_sc, M * 2048u * 4);
    cudaMalloc(&d_cnt, M * 4);
    cudaMemcpy(d_q_idx, h_q_idx.data(), h_q_idx.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_hw_bf, h_head_w_bf16.data(), h_head_w_bf16.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_q_abs, h_q_abs.data(), h_q_abs.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_q_pe, h_q_pe.data(), h_q_pe.size() * 2, cudaMemcpyHostToDevice);

    ctx_v6_dsa_select_topk(&pool, &dsa_sc, d_q_idx, d_hw_bf, nullptr, nullptr, nullptr,
                           M, 2048u, 0u, 0u, d_sl, d_pos, d_sc, d_cnt, nullptr, 0);
    ctx_v6_tree_mla_attend(&pool, &mla_sc, d_q_abs, d_q_pe, nullptr, d_sl, d_cnt, 2048u, M, d_mla_out, 0);
    cudaDeviceSynchronize();

    std::vector<uint32_t> gpu_pos(M * 2048u), gpu_cnt(M);
    std::vector<float> gpu_sc(M * 2048u);
    std::vector<uint16_t> gpu_mla(M * 16u * 512u);
    cudaMemcpy(gpu_pos.data(), d_pos, M * 2048u * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(gpu_sc.data(),  d_sc,  M * 2048u * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(gpu_cnt.data(), d_cnt, M * 4,         cudaMemcpyDeviceToHost);
    cudaMemcpy(gpu_mla.data(), d_mla_out, M * 16u * 512u * 2, cudaMemcpyDeviceToHost);

    // Compare Row 0 Top-2048 + MLA output against independent CPU FP32 oracle!
    std::vector<float> cpu_sc;
    cpu_dsa_scores(h_q_idx.data(), h_head_w_f32.data(), h_comm_dsa.data(), KV_LEN, cpu_sc);
    std::vector<uint32_t> ord(KV_LEN);
    std::iota(ord.begin(), ord.end(), 0u);
    std::partial_sort(ord.begin(), ord.begin() + 2048, ord.end(), [&](uint32_t a, uint32_t b) {
        if (cpu_sc[a] != cpu_sc[b]) return cpu_sc[a] > cpu_sc[b];
        return a < b;
    });

    float max_sc_err = 0.0f;
    uint32_t exact_pos_matches = 0u;
    for (uint32_t i = 0; i < 2048u; i++) {
        uint32_t gp = gpu_pos[i];
        max_sc_err = std::max(max_sc_err, std::fabs(gpu_sc[i] - cpu_sc[gp]));
        if (gp == ord[i]) exact_pos_matches++;
    }

    // Compare Row 0 MLA attention over the selected 2048 keys against CPU FP32!
    std::vector<const uint16_t*> kv_ptrs(2048u);
    for (uint32_t i = 0; i < 2048u; i++) kv_ptrs[i] = &h_comm_mla[size_t(gpu_pos[i]) * 576u];
    std::vector<float> cpu_mla;
    cpu_mla_attend_row(h_q_abs.data(), h_q_pe.data(), kv_ptrs, cpu_mla);
    float max_mla_err = 0.0f;
    for (size_t i = 0; i < cpu_mla.size(); i++) {
        max_mla_err = std::max(max_mla_err, std::fabs(bf16_to_f32(gpu_mla[i]) - cpu_mla[i]));
    }

    std::printf("  [PARITY] Real L3 8K DSA Top-2048: exact_pos_match=%u/2048, max_score_err=%.2e | MLA max_err=%.6f\n",
                exact_pos_matches, max_sc_err, max_mla_err);
    bool pass = (gpu_cnt[0] == 2048u && exact_pos_matches >= 2046u && max_sc_err < 1e-3f && max_mla_err < 0.01f);

    cudaFree(d_k_proj); cudaFree(d_knw); cudaFree(d_knb); cudaFree(d_kva); cudaFree(d_kvn);
    cudaFree(d_comm_dsa); cudaFree(d_comm_mla);
    cudaFree(d_q_idx); cudaFree(d_hw_bf); cudaFree(d_q_abs); cudaFree(d_q_pe); cudaFree(d_mla_out);
    cudaFree(d_sl); cudaFree(d_pos); cudaFree(d_sc); cudaFree(d_cnt);
    ctx_v6_mla_scratch_free(&mla_sc);
    ctx_v6_dsa_scratch_free(&dsa_sc);
    ctx_v6_pool_free(&pool);
    if (!pass) { std::fprintf(stderr, "FAIL: Test 1 Real Layer 3 parity failed!\n"); return false; }
    std::printf("  [PASS] Test 1 Real Layer 3 DSA + MLA parity verified!\n");
    return true;
}

// ============================================================================
// TEST 2: Adversarial Ties + Exact 6-Way Token-Page Sharded 1M (1,048,576!)
// ============================================================================
static bool test_exact_ties_and_sharded_1m() {
    std::printf("\n=== [TEST 2] Exact FP32 Top-2048: Adversarial Ties & 6-Way Sharded 1M Context ===\n");
    Rng rng(0xDEADBEEFCAFEBABEull);

    // Prepare random signed query Q[1, 32, 128] + signed weights W[1, 32]
    std::vector<uint16_t> h_q(32u * 128u);
    std::vector<float> h_w(32u);
    for (uint32_t i = 0; i < 32u * 128u; i++) h_q[i] = f32_to_bf16(rng.uniform_signed(0.5f));
    for (uint32_t h = 0; h < 32u; h++) h_w[h] = (h & 3u) ? rng.uniform_signed(1.0f) : -std::fabs(rng.uniform_signed(1.0f));
    __nv_bfloat16* d_q = nullptr;
    float* d_w = nullptr;
    cudaMalloc(&d_q, h_q.size() * 2);
    cudaMalloc(&d_w, h_w.size() * 4);
    cudaMemcpy(d_q, h_q.data(), h_q.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_w, h_w.data(), h_w.size() * 4, cudaMemcpyHostToDevice);

    // 2a. Adversarial 65,536 ALL-EQUAL ties -> MUST return exact [0, 1, ..., 2047] with 0 overflow!
    {
        const uint32_t N64K = 65536u;
        CtxV6PoolConfig pc{N64K, 0u, 1u, 1u};
        CtxV6LayerPool pool{};
        CtxV6DsaScratch sc{};
        ctx_v6_pool_init(&pc, &pool);
        ctx_v6_dsa_scratch_init(pool.max_local_pages, 1u, &sc);
        pool.committed_kv_len = N64K;
        gen_clustered_dsa_keys_kernel<<<pool.max_local_pages, 256>>>(
            pool.d_dsa_pages, pool.d_owned_pages, pool.max_local_pages, N64K, 2u, 123ull);
        ctx_v6_dsa_rebuild_bounds(&pool, N64K, 0);

        uint32_t *d_sl = nullptr, *d_pos = nullptr, *d_cnt = nullptr;
        float *d_sc = nullptr;
        cudaMalloc(&d_sl, 2048 * 4); cudaMalloc(&d_pos, 2048 * 4);
        cudaMalloc(&d_sc, 2048 * 4); cudaMalloc(&d_cnt, 4);

        ctx_v6_dsa_select_topk(&pool, &sc, d_q, nullptr, d_w, nullptr, nullptr,
                               1u, 2048u, 0u, 0u, d_sl, d_pos, d_sc, d_cnt, nullptr, 0);
        cudaDeviceSynchronize();
        std::vector<uint32_t> pos(2048u);
        uint32_t cnt = 0;
        cudaMemcpy(pos.data(), d_pos, 2048 * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(&cnt, d_cnt, 4, cudaMemcpyDeviceToHost);
        uint32_t bad = 0;
        for (uint32_t i = 0; i < 2048u; i++) if (pos[i] != i) bad++;
        if (cnt != 2048u || bad != 0u) {
            std::fprintf(stderr, "FAIL: 64K all-equal ties failed! cnt=%u bad=%u\n", cnt, bad);
            return false;
        }
        std::printf("  [PASS] 2a. 65,536 All-Equal Ties: exact [0..2047] (0 mismatches, 0 overflow!)\n");
        cudaFree(d_sl); cudaFree(d_pos); cudaFree(d_sc); cudaFree(d_cnt);
        ctx_v6_dsa_scratch_free(&sc);
        ctx_v6_pool_free(&pool);
    }

    // 2b. Exact 6-Way Token-Page Sharded 1M (1,048,576 tokens) vs Exhaustive Global 1M Oracle!
    {
        const uint32_t N1M = 1048576u;  // Exact 1M tokens = 4096 pages!
        const uint32_t R = 6u;
        CtxV6LayerPool rpools[R]{};
        for (uint32_t r = 0; r < R; r++) {
            CtxV6PoolConfig pc{N1M, r, R, 1u};
            if (ctx_v6_pool_init(&pc, &rpools[r]) != KIMI_FAST_OK) {
                std::fprintf(stderr, "FAIL: 1M sharded rank %u init OOM\n", r);
                return false;
            }
            rpools[r].committed_kv_len = N1M;
            gen_clustered_dsa_keys_kernel<<<rpools[r].max_local_pages, 256>>>(
                rpools[r].d_dsa_pages, rpools[r].d_owned_pages,
                rpools[r].max_local_pages, N1M, 0u, 0x1000001ull);
            ctx_v6_dsa_rebuild_bounds(&rpools[r], N1M, 0);
        }

        // Report exact 24-layer BF16 RAM footprint!
        double mla_gib = double(24ull * rpools[0].max_local_pages * 256ull * 576ull * 2ull) / double(1ull << 30);
        double dsa_gib = double(24ull * rpools[0].max_local_pages * 256ull * 128ull * 2ull) / double(1ull << 30);
        double bnd_mib = double(24ull * rpools[0].max_local_pages *
                                (sizeof(CtxV6PageBounds) + CTX_V6_SUBS_PER_PAGE * sizeof(CtxV6SubBounds))) /
                         double(1ull << 20);
        std::printf("  [MEM]  1M (1,048,576) 6-Way Sharded Exact BF16 (24 MLA layers): %.2f GiB MLA + %.2f GiB DSA + %.1f MiB page+sub-page bounds = %.2f GiB/rank (vs 33.00 GiB replicated!)\n",
                    mla_gib, dsa_gib, bnd_mib, mla_gib + dsa_gib + bnd_mib / 1024.0);

        CtxV6DsaScratch sc{};
        ctx_v6_dsa_scratch_init(rpools[0].max_local_pages, 1u, &sc);

        // Run all 6 ranks' local Top-2048 (Exhaustive) and collect all 6 ranks' exact scores for ground-truth check
        float* d_r_sc = nullptr;
        uint32_t *d_r_pos = nullptr, *d_r_sl = nullptr, *d_r_cnt = nullptr;
        float* d_g_sc = nullptr;
        uint32_t *d_g_pos = nullptr, *d_g_sl = nullptr, *d_g_cnt = nullptr;
        cudaMalloc(&d_r_sc,  R * 2048u * 4);
        cudaMalloc(&d_r_pos, R * 2048u * 4);
        cudaMalloc(&d_r_sl,  R * 2048u * 4);
        cudaMalloc(&d_r_cnt, R * 4);
        cudaMalloc(&d_g_sc,  2048u * 4);
        cudaMalloc(&d_g_pos, 2048u * 4);
        cudaMalloc(&d_g_sl,  2048u * 4);
        cudaMalloc(&d_g_cnt, 4);

        // Also build ground truth over ALL 1,048,576 GPU-computed scores on CPU!
        std::vector<std::pair<float, uint32_t>> all_1m;
        all_1m.reserve(N1M);

        for (uint32_t r = 0; r < R; r++) {
            ctx_v6_dsa_select_topk(&rpools[r], &sc, d_q, nullptr, d_w, nullptr, nullptr,
                                   1u, 2048u, 0u, 0u,
                                   d_r_sl + r * 2048u, d_r_pos + r * 2048u,
                                   d_r_sc + r * 2048u, d_r_cnt + r, nullptr, 0);
            cudaDeviceSynchronize();
            uint32_t nloc = rpools[r].max_local_pages * 256u;
            std::vector<float> h_s(nloc);
            std::vector<uint32_t> h_p(nloc);
            cudaMemcpy(h_s.data(), sc.d_scores,      nloc * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(h_p.data(), sc.d_logical_pos, nloc * 4, cudaMemcpyDeviceToHost);
            for (uint32_t i = 0; i < nloc; i++) {
                if (h_p[i] != CTX_V6_INVALID_SLOT) all_1m.emplace_back(h_s[i], h_p[i]);
            }
        }

        // Run GPU 6-rank Global Top-2048 Bitonic Merge!
        ctx_v6_dsa_merge_ranks_topk(d_r_sc, d_r_pos, d_r_sl, d_r_cnt, 1u, R, 2048u,
                                    d_g_sl, d_g_pos, d_g_sc, d_g_cnt, 0);
        cudaDeviceSynchronize();

        std::vector<float> gpu_gsc(2048u);
        std::vector<uint32_t> gpu_gpos(2048u);
        uint32_t gpu_gcnt = 0;
        cudaMemcpy(gpu_gsc.data(),  d_g_sc,  2048u * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(gpu_gpos.data(), d_g_pos, 2048u * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(&gpu_gcnt,       d_g_cnt, 4,         cudaMemcpyDeviceToHost);

        std::partial_sort(all_1m.begin(), all_1m.begin() + 2048, all_1m.end(),
                          [](const auto& a, const auto& b) {
                              if (a.first != b.first) return a.first > b.first;
                              return a.second < b.second;
                          });

        uint32_t diffs = 0u;
        for (uint32_t i = 0; i < 2048u; i++) {
            if (gpu_gpos[i] != all_1m[i].second || gpu_gsc[i] != all_1m[i].first) diffs++;
        }
        if (all_1m.size() != N1M || gpu_gcnt != 2048u || diffs != 0u) {
            std::fprintf(stderr, "FAIL: 1M 6-rank merge mismatch! total=%zu cnt=%u diffs=%u\n",
                         all_1m.size(), gpu_gcnt, diffs);
            return false;
        }
        std::printf("  [PASS] 2b. 1M (1,048,576) 6-Way Sharded Local Top-2048 + Global Merge: 2048/2048 BIT-EXACT (0 diffs!)\n");

        cudaFree(d_r_sc); cudaFree(d_r_pos); cudaFree(d_r_sl); cudaFree(d_r_cnt);
        cudaFree(d_g_sc); cudaFree(d_g_pos); cudaFree(d_g_sl); cudaFree(d_g_cnt);
        ctx_v6_dsa_scratch_free(&sc);
        for (uint32_t r = 0; r < R; r++) ctx_v6_pool_free(&rpools[r]);
    }

    cudaFree(d_q); cudaFree(d_w);
    return true;
}

// ============================================================================
// TEST 3: Certified Lossless DSA Page Pruning Oracle Check (0 Diffs!)
// ============================================================================
static bool test_certified_pruning_oracle() {
    std::printf("\n=== [TEST 3] Certified Lossless DSA Sub-Page Pruning Oracle Check (0 Diffs!) ===\n");
    Rng rng(0x55AA55AA12345678ull);

    struct Regime { const char* name; uint32_t kv_len; uint32_t world; uint32_t mode; bool neg_weights; };
    const Regime regimes[] = {
        {"64K Clustered Semantic (signed w)",  65536u,   1u, 0u, true},
        {"64K Shuffled Random (worst-case)",   65536u,   1u, 1u, true},
        {"64K Adversarial Near-Ties (1-ULP)",  65536u,   1u, 3u, true},
        {"262K Clustered Semantic (signed w)", 262144u,  1u, 0u, true},
        {"1M Sharded Rank-0 (175K local)",     1048576u, 6u, 0u, true},
        {"262K Temporal Topics (~85-tok segs)", 262144u, 1u, 4u, true},
        {"1M Sharded Temporal (175K local)",   1048576u, 6u, 4u, true},
    };

    // Build realistic topic-aligned queries (2 rows -> the pruned path is active for every
    // regime) with mixed positive + negative head weights!
    const uint32_t R = 2u;
    std::vector<uint16_t> h_q(R * 32u * 128u);
    std::vector<float> h_w(R * 32u);
    for (uint32_t r = 0; r < R; r++) {
        for (uint32_t h = 0; h < 32u; h++) {
            uint32_t fav_topic = h % 3u + 3u * r;  // Each row attends strongly to 3 of 32 topics!
            for (uint32_t d = 0; d < 128u; d++) {
                float v = ((d >> 2u) == fav_topic) ? 1.5f : rng.uniform_signed(0.15f);
                h_q[(r * 32u + h) * 128u + d] = f32_to_bf16(v);
            }
            // Mix positive and negative head weights (every 4th head negative!)
            h_w[r * 32u + h] = ((h & 3u) == 3u) ? -0.4f : 0.8f;
        }
    }
    __nv_bfloat16* d_q = nullptr;
    float* d_w = nullptr;
    cudaMalloc(&d_q, h_q.size() * 2);
    cudaMalloc(&d_w, h_w.size() * 4);
    cudaMemcpy(d_q, h_q.data(), h_q.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_w, h_w.data(), h_w.size() * 4, cudaMemcpyHostToDevice);

    uint32_t *d_sl0 = nullptr, *d_pos0 = nullptr, *d_cnt0 = nullptr;
    uint32_t *d_sl1 = nullptr, *d_pos1 = nullptr, *d_cnt1 = nullptr;
    float *d_sc0 = nullptr, *d_sc1 = nullptr;
    cudaMalloc(&d_sl0, R * 2048 * 4); cudaMalloc(&d_pos0, R * 2048 * 4); cudaMalloc(&d_sc0, R * 2048 * 4); cudaMalloc(&d_cnt0, R * 4);
    cudaMalloc(&d_sl1, R * 2048 * 4); cudaMalloc(&d_pos1, R * 2048 * 4); cudaMalloc(&d_sc1, R * 2048 * 4); cudaMalloc(&d_cnt1, R * 4);

    for (const auto& rg : regimes) {
        CtxV6PoolConfig pc{rg.kv_len, 0u, rg.world, 1u};
        CtxV6LayerPool pool{};
        CtxV6DsaScratch sc{};
        ctx_v6_pool_init(&pc, &pool);
        ctx_v6_dsa_scratch_init(pool.max_local_pages, R, &sc);
        pool.committed_kv_len = rg.kv_len;
        gen_clustered_dsa_keys_kernel<<<pool.max_local_pages, 256>>>(
            pool.d_dsa_pages, pool.d_owned_pages, pool.max_local_pages, rg.kv_len, rg.mode, 777ull);
        ctx_v6_dsa_rebuild_bounds(&pool, rg.kv_len, 0);
        cudaDeviceSynchronize();

        // Oracle: Exhaustive Top-2048
        ctx_v6_dsa_select_topk(&pool, &sc, d_q, nullptr, d_w, nullptr, nullptr,
                               R, 2048u, 0u, 0u, d_sl0, d_pos0, d_sc0, d_cnt0, nullptr, 0);
        // Candidate: Certified Lossless Pruned Top-2048
        CtxV6DsaStats stats{};
        ctx_v6_dsa_select_topk(&pool, &sc, d_q, nullptr, d_w, nullptr, nullptr,
                               R, 2048u, 0u, 1u, d_sl1, d_pos1, d_sc1, d_cnt1, &stats, 0);
        cudaDeviceSynchronize();

        std::vector<uint32_t> p0(R * 2048u), p1(R * 2048u), l0(R * 2048u), l1(R * 2048u), c0(R), c1(R);
        std::vector<float> s0(R * 2048u), s1(R * 2048u);
        cudaMemcpy(p0.data(), d_pos0, R * 2048 * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(p1.data(), d_pos1, R * 2048 * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(l0.data(), d_sl0,  R * 2048 * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(l1.data(), d_sl1,  R * 2048 * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(s0.data(), d_sc0,  R * 2048 * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(s1.data(), d_sc1,  R * 2048 * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(c0.data(), d_cnt0, R * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(c1.data(), d_cnt1, R * 4, cudaMemcpyDeviceToHost);

        uint32_t diffs = 0u;  // worst row
        for (uint32_t r = 0; r < R; r++) {
            uint32_t d = (c0[r] != c1[r]) ? 2048u : 0u;
            for (uint32_t i = r * 2048u; i < (r + 1u) * 2048u && d == 0u; i++) {
                if (p0[i] != p1[i] || l0[i] != l1[i] || std::memcmp(&s0[i], &s1[i], 4) != 0) d++;
            }
            diffs = std::max(diffs, d);
        }
        uint64_t viol = verify_sub_bounds_cpu(pool, rg.kv_len, nullptr);
        std::printf("  [%s] %-36s | diffs=%u/2048 | pruned=%u/%u sub-pages (%.1f%%), %u/%u whole pages | bound violations=%llu\n",
                    (diffs == 0u && viol == 0u) ? "PASS" : "FAIL",
                    rg.name, diffs, stats.pruned_subpages, stats.total_subpages, stats.prune_ratio * 100.0f,
                    stats.pruned_pages, stats.total_pages, (unsigned long long)viol);

        ctx_v6_dsa_scratch_free(&sc);
        ctx_v6_pool_free(&pool);
        if (diffs != 0u || viol != 0u) return false;
    }

    cudaFree(d_q); cudaFree(d_w);
    cudaFree(d_sl0); cudaFree(d_pos0); cudaFree(d_sc0); cudaFree(d_cnt0);
    cudaFree(d_sl1); cudaFree(d_pos1); cudaFree(d_sc1); cudaFree(d_cnt1);
    return true;
}

// ============================================================================
// TEST 4: 12-Node Branching SpecTree-Causal Paged MLA + Commit + OOM Admission
// ============================================================================
static bool test_tree_mla_and_commit() {
    std::printf("\n=== [TEST 4] 12-Node Branching SpecTree-Causal Paged MLA + Commit + OOM Gate ===\n");
    Rng rng(0xABCD1234EF567890ull);

    // 12-node branching tree with same-depth siblings and off-backbone winning leaf [0,2,5,11]:
    const uint32_t M = 12u;
    const int32_t  parents[M] = {-1, 0, 0, 1, 1, 2, 2, 3, 3, 4, 5, 5};
    const uint32_t depths[M]  = { 0, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 3};
    uint32_t anc_mask[M] = {};
    for (uint32_t i = 0; i < M; i++) {
        anc_mask[i] = (1u << i) | (parents[i] >= 0 ? anc_mask[parents[i]] : 0u);
    }

    // Generate deterministic inputs for all 12 speculative nodes
    std::vector<uint16_t> h_q_abs(M * 16u * 512u), h_q_pe(M * 16u * 64u);
    std::vector<uint16_t> h_kv_a(M * 576u), h_kv_norm(512u);
    std::vector<uint16_t> h_k_proj(M * 128u), h_knw(128u), h_knb(128u);
    std::vector<uint16_t> h_q_idx(M * 32u * 128u);
    std::vector<float>    h_hw(M * 32u);

    for (auto& v : h_q_abs)   v = f32_to_bf16(rng.uniform_signed(0.3f));
    for (auto& v : h_q_pe)    v = f32_to_bf16(rng.uniform_signed(0.3f));
    for (auto& v : h_kv_a)    v = f32_to_bf16(rng.uniform_signed(0.6f));
    for (auto& v : h_kv_norm) v = f32_to_bf16(0.8f + rng.uniform_signed(0.2f));
    for (auto& v : h_k_proj)  v = f32_to_bf16(rng.uniform_signed(0.7f));
    for (auto& v : h_knw)     v = f32_to_bf16(0.9f + rng.uniform_signed(0.15f));
    for (auto& v : h_knb)     v = f32_to_bf16(rng.uniform_signed(0.1f));
    for (auto& v : h_q_idx)   v = f32_to_bf16(rng.uniform_signed(0.4f));
    for (auto& v : h_hw)      v = rng.uniform_signed(1.0f);

    __nv_bfloat16 *d_q_abs=nullptr, *d_q_pe=nullptr, *d_kv_a=nullptr, *d_kv_norm=nullptr;
    __nv_bfloat16 *d_k_proj=nullptr, *d_knw=nullptr, *d_knb=nullptr, *d_q_idx=nullptr;
    float *d_hw=nullptr;
    uint32_t *d_mask=nullptr, *d_dep=nullptr;
    cudaMalloc(&d_q_abs,  h_q_abs.size() * 2);  cudaMemcpy(d_q_abs,  h_q_abs.data(),  h_q_abs.size() * 2,  cudaMemcpyHostToDevice);
    cudaMalloc(&d_q_pe,   h_q_pe.size() * 2);   cudaMemcpy(d_q_pe,   h_q_pe.data(),   h_q_pe.size() * 2,   cudaMemcpyHostToDevice);
    cudaMalloc(&d_kv_a,   h_kv_a.size() * 2);   cudaMemcpy(d_kv_a,   h_kv_a.data(),   h_kv_a.size() * 2,   cudaMemcpyHostToDevice);
    cudaMalloc(&d_kv_norm,512 * 2);             cudaMemcpy(d_kv_norm,h_kv_norm.data(),512 * 2,             cudaMemcpyHostToDevice);
    cudaMalloc(&d_k_proj, h_k_proj.size() * 2); cudaMemcpy(d_k_proj, h_k_proj.data(), h_k_proj.size() * 2, cudaMemcpyHostToDevice);
    cudaMalloc(&d_knw,    128 * 2);             cudaMemcpy(d_knw,    h_knw.data(),    128 * 2,             cudaMemcpyHostToDevice);
    cudaMalloc(&d_knb,    128 * 2);             cudaMemcpy(d_knb,    h_knb.data(),    128 * 2,             cudaMemcpyHostToDevice);
    cudaMalloc(&d_q_idx,  h_q_idx.size() * 2);  cudaMemcpy(d_q_idx,  h_q_idx.data(),  h_q_idx.size() * 2,  cudaMemcpyHostToDevice);
    cudaMalloc(&d_hw,     h_hw.size() * 4);     cudaMemcpy(d_hw,     h_hw.data(),     h_hw.size() * 4,     cudaMemcpyHostToDevice);
    cudaMalloc(&d_mask,   M * 4);               cudaMemcpy(d_mask,   anc_mask,        M * 4,               cudaMemcpyHostToDevice);
    cudaMalloc(&d_dep,    M * 4);               cudaMemcpy(d_dep,    depths,          M * 4,               cudaMemcpyHostToDevice);

    // Run BOTH Dense (kv_len=512 <= 2048) AND Sparse DSA Top-2048 (kv_len=8192 > 2048) equivalence checks!
    const uint32_t test_lens[2] = {512u, 8192u};
    for (uint32_t t_idx = 0; t_idx < 2u; t_idx++) {
        uint32_t KV_LEN = test_lens[t_idx];
        uint32_t CAP = KV_LEN + 8u;  // Tight cap to also test OOM admission!
        CtxV6PoolConfig pc{CAP, 0u, 1u, 1u};
        CtxV6LayerPool pool_tree{}, pool_seq{};
        CtxV6DsaScratch dsa_sc{};
        CtxV6MlaScratch mla_sc{};
        ctx_v6_pool_init(&pc, &pool_tree);
        ctx_v6_pool_init(&pc, &pool_seq);
        ctx_v6_dsa_scratch_init(pool_tree.max_local_pages, M, &dsa_sc);
        ctx_v6_mla_scratch_init(M, &mla_sc);

        // Identical committed prefix on both pools
        std::vector<uint16_t> h_pref_mla(size_t(KV_LEN) * 576u), h_pref_dsa(size_t(KV_LEN) * 128u);
        for (auto& v : h_pref_mla) v = f32_to_bf16(rng.uniform_signed(0.25f));
        for (auto& v : h_pref_dsa) v = f32_to_bf16(rng.uniform_signed(0.45f));
        __nv_bfloat16 *d_pmla=nullptr, *d_pdsa=nullptr;
        cudaMalloc(&d_pmla, h_pref_mla.size() * 2); cudaMemcpy(d_pmla, h_pref_mla.data(), h_pref_mla.size() * 2, cudaMemcpyHostToDevice);
        cudaMalloc(&d_pdsa, h_pref_dsa.size() * 2); cudaMemcpy(d_pdsa, h_pref_dsa.data(), h_pref_dsa.size() * 2, cudaMemcpyHostToDevice);
        ctx_v6_mla_ingest_committed(&pool_tree, d_pmla, 0u, KV_LEN, 0);
        ctx_v6_dsa_ingest_committed(&pool_tree, d_pdsa, 0u, KV_LEN, 0);

        // Stage all 12 speculative nodes in pool_tree (per-node staging slots 0..11!)
        ctx_v6_mla_stage_kv(&pool_tree, d_kv_a, d_kv_norm, M, 0);
        ctx_v6_dsa_stage_keys(&pool_tree, d_k_proj, d_knw, d_knb, M, 0);

        __nv_bfloat16 *d_tree_out=nullptr, *d_seq_out=nullptr;
        uint32_t *d_sl=nullptr, *d_pos=nullptr, *d_cnt=nullptr;
        float *d_sc=nullptr;
        cudaMalloc(&d_tree_out, M * 16u * 512u * 2);
        cudaMalloc(&d_seq_out,  16u * 512u * 2);
        cudaMalloc(&d_sl,  M * 2048u * 4);
        cudaMalloc(&d_pos, M * 2048u * 4);
        cudaMalloc(&d_sc,  M * 2048u * 4);
        cudaMalloc(&d_cnt, M * 4);

        if (KV_LEN > 2048u) {
            ctx_v6_dsa_select_topk(&pool_tree, &dsa_sc, d_q_idx, nullptr, d_hw, d_mask, d_dep,
                                   M, 2048u, 1u, 1u, d_sl, d_pos, d_sc, d_cnt, nullptr, 0);
            ctx_v6_tree_mla_attend(&pool_tree, &mla_sc, d_q_abs, d_q_pe, d_mask, d_sl, d_cnt,
                                   2048u, M, d_tree_out, 0);
        } else {
            ctx_v6_tree_mla_attend(&pool_tree, &mla_sc, d_q_abs, d_q_pe, d_mask, nullptr, nullptr,
                                   2048u, M, d_tree_out, 0);
        }
        cudaDeviceSynchronize();
        std::vector<uint16_t> tree_out(M * 16u * 512u);
        cudaMemcpy(tree_out.data(), d_tree_out, tree_out.size() * 2, cudaMemcpyDeviceToHost);

        // Now verify EVERY SINGLE NODE n = 0..11 against sequential single-token decode along n's path!
        float worst_err = 0.0f;
        uint32_t total_bit_diffs = 0u;
        for (uint32_t n = 0; n < M; n++) {
            // Reconstruct exact root->n path
            std::vector<uint32_t> path;
            for (int32_t cur = int32_t(n); cur >= 0; cur = parents[cur]) path.push_back(uint32_t(cur));
            std::reverse(path.begin(), path.end());

            // Reset pool_seq with prefix + commit path[0..len-2], stage path[len-1] as M=1!
            ctx_v6_pool_reset(&pool_seq);
            ctx_v6_mla_ingest_committed(&pool_seq, d_pmla, 0u, KV_LEN, 0);
            ctx_v6_dsa_ingest_committed(&pool_seq, d_pdsa, 0u, KV_LEN, 0);
            ctx_v6_mla_stage_kv(&pool_seq, d_kv_a, d_kv_norm, M, 0);
            ctx_v6_dsa_stage_keys(&pool_seq, d_k_proj, d_knw, d_knb, M, 0);
            if (path.size() > 1u) {
                ctx_v6_commit_tree_path(&pool_seq, path.data(), uint32_t(path.size() - 1u), 0u, 0);
            }
            // Stage node n into slot 0 for M=1 sequential decode
            ctx_v6_mla_stage_kv(&pool_seq, d_kv_a + size_t(n) * 576u, d_kv_norm, 1u, 0);
            ctx_v6_dsa_stage_keys(&pool_seq, d_k_proj + size_t(n) * 128u, d_knw, d_knb, 1u, 0);

            if (KV_LEN > 2048u) {
                ctx_v6_dsa_select_topk(&pool_seq, &dsa_sc, d_q_idx + size_t(n) * 32u * 128u,
                                       nullptr, d_hw + size_t(n) * 32u, nullptr, nullptr,
                                       1u, 2048u, 1u, 0u, d_sl, d_pos, d_sc, d_cnt, nullptr, 0);
                ctx_v6_tree_mla_attend(&pool_seq, &mla_sc, d_q_abs + size_t(n) * 16u * 512u,
                                       d_q_pe + size_t(n) * 16u * 64u, nullptr, d_sl, d_cnt,
                                       2048u, 1u, d_seq_out, 0);
            } else {
                ctx_v6_tree_mla_attend(&pool_seq, &mla_sc, d_q_abs + size_t(n) * 16u * 512u,
                                       d_q_pe + size_t(n) * 16u * 64u, nullptr, nullptr, nullptr,
                                       2048u, 1u, d_seq_out, 0);
            }
            cudaDeviceSynchronize();
            std::vector<uint16_t> seq_out(16u * 512u);
            cudaMemcpy(seq_out.data(), d_seq_out, seq_out.size() * 2, cudaMemcpyDeviceToHost);

            for (size_t i = 0; i < seq_out.size(); i++) {
                uint16_t a = tree_out[size_t(n) * 16u * 512u + i];
                uint16_t b = seq_out[i];
                if (a != b) total_bit_diffs++;
                worst_err = std::max(worst_err, std::fabs(bf16_to_f32(a) - bf16_to_f32(b)));
            }
        }
        std::printf("  [PASS] 4%c. 12-Node Branching SpecTree vs Sequential (%s, kv=%u): worst_err=%.6f (bit_diffs=%u)\n",
                    t_idx == 0 ? 'a' : 'b', t_idx == 0 ? "Dense" : "Sparse DSA Top-2048",
                    KV_LEN, worst_err, total_bit_diffs);
        // Split-K may choose 8 splits for M=12 vs 16 splits for M=1 at 2048 keys -> tiny FP32 reassociation (<= 1 BF16 ULP)!
        if (worst_err > 2e-3f) {
            std::fprintf(stderr, "FAIL: Tree-MLA diverged from sequential decode! worst_err=%.6f\n", worst_err);
            return false;
        }

        // On the 8192 pool, verify commit of off-backbone path [0, 2, 5, 11], P0 #12 validation, + OOM admission!
        if (t_idx == 1u) {
            // P0 #12: Out-of-range host & device accepted_path indices MUST be rejected before mutating pool!
            const uint32_t bad_host_path[2] = {0u, M};  // M == staged_count -> out of bounds!
            KimiFastStatus bad_h_st = ctx_v6_commit_tree_path(&pool_tree, bad_host_path, 2u, 0u, 0);
            if (bad_h_st != KIMI_FAST_ERR_INVALID_ARG || pool_tree.committed_kv_len != KV_LEN) {
                std::fprintf(stderr, "FAIL: P0 #12 out-of-range host accepted_path was not rejected (st=%d len=%u)!\n",
                             int(bad_h_st), pool_tree.committed_kv_len);
                return false;
            }
            const uint32_t dup_host_path[2] = {2u, 2u};  // duplicate node index
            KimiFastStatus dup_st = ctx_v6_commit_tree_path(&pool_tree, dup_host_path, 2u, 0u, 0);
            if (dup_st != KIMI_FAST_ERR_INVALID_ARG || pool_tree.committed_kv_len != KV_LEN) {
                std::fprintf(stderr, "FAIL: P0 #12 duplicate accepted_path was not rejected (st=%d len=%u)!\n",
                             int(dup_st), pool_tree.committed_kv_len);
                return false;
            }
            uint32_t* d_bad_path = nullptr;
            const uint32_t bad_dev_path[2] = {0u, CTX_V6_MAX_TREE_M + 3u};
            cudaMalloc(&d_bad_path, 2u * sizeof(uint32_t));
            cudaMemcpy(d_bad_path, bad_dev_path, 2u * sizeof(uint32_t), cudaMemcpyHostToDevice);
            KimiFastStatus bad_d_st = ctx_v6_commit_tree_path(&pool_tree, d_bad_path, 2u, 1u, 0);
            cudaFree(d_bad_path);
            if (bad_d_st != KIMI_FAST_ERR_INVALID_ARG || pool_tree.committed_kv_len != KV_LEN) {
                std::fprintf(stderr, "FAIL: P0 #12 out-of-range device accepted_path was not rejected (st=%d len=%u)!\n",
                             int(bad_d_st), pool_tree.committed_kv_len);
                return false;
            }

            const uint32_t win_path[4] = {0u, 2u, 5u, 11u};
            if (ctx_v6_commit_tree_path(&pool_tree, win_path, 4u, 0u, 0) != KIMI_FAST_OK ||
                pool_tree.committed_kv_len != KV_LEN + 4u) {
                std::fprintf(stderr, "FAIL: commit_tree_path failed!\n");
                return false;
            }
            // Verify stale-stage double-commit (staged_count == 0 after commit) is rejected cleanly!
            KimiFastStatus stale_st = ctx_v6_commit_tree_path(&pool_tree, win_path, 1u, 0u, 0);
            if (stale_st != KIMI_FAST_ERR_INVALID_ARG || pool_tree.committed_kv_len != KV_LEN + 4u) {
                std::fprintf(stderr, "FAIL: P0 #12 stale-stage commit was not rejected (st=%d len=%u)!\n",
                             int(stale_st), pool_tree.committed_kv_len);
                return false;
            }
            // Verify incremental bounds match full rebuild!
            std::vector<CtxV6PageBounds> b_inc(pool_tree.max_local_pages), b_full(pool_tree.max_local_pages);
            cudaDeviceSynchronize();
            cudaMemcpy(b_inc.data(), pool_tree.d_page_bounds, b_inc.size() * sizeof(CtxV6PageBounds), cudaMemcpyDeviceToHost);
            ctx_v6_dsa_rebuild_bounds(&pool_tree, pool_tree.committed_kv_len, 0);
            cudaDeviceSynchronize();
            cudaMemcpy(b_full.data(), pool_tree.d_page_bounds, b_full.size() * sizeof(CtxV6PageBounds), cudaMemcpyDeviceToHost);
            if (std::memcmp(b_inc.data(), b_full.data(), b_inc.size() * sizeof(CtxV6PageBounds)) != 0) {
                std::fprintf(stderr, "FAIL: incremental commit bounds differed from full rebuild!\n");
                return false;
            }
            // Re-stage M nodes, then verify explicit OOM admission check (CAP = KV_LEN + 8, committed = KV_LEN + 4 -> adding 5 MUST fail!)
            ctx_v6_mla_stage_kv(&pool_tree, d_kv_a, d_kv_norm, M, 0);
            ctx_v6_dsa_stage_keys(&pool_tree, d_k_proj, d_knw, d_knb, M, 0);
            const uint32_t over_path[5] = {0u, 1u, 2u, 3u, 4u};
            KimiFastStatus oom_st = ctx_v6_commit_tree_path(&pool_tree, over_path, 5u, 0u, 0);
            if (oom_st != KIMI_FAST_ERR_OOM || pool_tree.committed_kv_len != KV_LEN + 4u) {
                std::fprintf(stderr, "FAIL: OOM capacity check did not reject cleanly (st=%d len=%u)!\n",
                             int(oom_st), pool_tree.committed_kv_len);
                return false;
            }
            // Verify valid device-pointer accepted_path commits cleanly!
            uint32_t* d_ok_path = nullptr;
            const uint32_t ok_dev_path[2] = {0u, 1u};
            cudaMalloc(&d_ok_path, 2u * sizeof(uint32_t));
            cudaMemcpy(d_ok_path, ok_dev_path, 2u * sizeof(uint32_t), cudaMemcpyHostToDevice);
            KimiFastStatus dev_ok_st = ctx_v6_commit_tree_path(&pool_tree, d_ok_path, 2u, 1u, 0);
            cudaFree(d_ok_path);
            if (dev_ok_st != KIMI_FAST_OK || pool_tree.committed_kv_len != KV_LEN + 6u) {
                std::fprintf(stderr, "FAIL: valid device-pointer commit_tree_path failed (st=%d len=%u)!\n",
                             int(dev_ok_st), pool_tree.committed_kv_len);
                return false;
            }
            std::printf("  [PASS] 4c. commit_tree_path([0,2,5,11]): BIT-EXACT bounds + P0 #12 staged/path guards + OOM rejection!\n");

            // P0 #11: Dense paged attention (d_topk_slots == nullptr) MUST be rejected on sharded pools (world_size > 1)!
            CtxV6PoolConfig sh_cfg{2048u, 0u, 6u, 0u};
            CtxV6LayerPool sh_pool{};
            if (ctx_v6_pool_init(&sh_cfg, &sh_pool) != KIMI_FAST_OK) {
                std::fprintf(stderr, "FAIL: sharded pool init failed in 4d!\n");
                return false;
            }
            sh_pool.committed_kv_len = 512u;
            KimiFastStatus sh_dense_st = ctx_v6_tree_mla_attend(
                &sh_pool, &mla_sc, d_q_abs, d_q_pe, nullptr, nullptr, nullptr, 2048u, 1u, d_seq_out, 0);
            ctx_v6_pool_free(&sh_pool);
            if (sh_dense_st != KIMI_FAST_ERR_INVALID_ARG) {
                std::fprintf(stderr, "FAIL: P0 #11 dense attention on sharded pool was not rejected (st=%d)!\n",
                             int(sh_dense_st));
                return false;
            }
            std::printf("  [PASS] 4d. P0 #11 Sharded Dense-MLA Guard: rejected world_size=6 dense attend with INVALID_ARG!\n");

            // 4e. 6-Way Sharded Split-KV Online-Softmax Merge Parity (ctx_v6_tree_mla_attend_partial +
            //     ctx_v6_sharded_mla_merge_f32 -> ONLY 32.1 KiB/row/layer RDMA payload!)
            {
                const uint32_t R = 6u;
                CtxV6LayerPool rpools[R]{};
                for (uint32_t r = 0u; r < R; r++) {
                    CtxV6PoolConfig rpc{CAP, r, R, 1u};
                    if (ctx_v6_pool_init(&rpc, &rpools[r]) != KIMI_FAST_OK) {
                        std::fprintf(stderr, "FAIL: 4e sharded rank %u init failed!\n", r);
                        return false;
                    }
                    ctx_v6_mla_ingest_committed(&rpools[r], d_pmla, 0u, KV_LEN, 0);
                    ctx_v6_dsa_ingest_committed(&rpools[r], d_pdsa, 0u, KV_LEN, 0);
                    if (r == 0u) {
                        ctx_v6_mla_stage_kv(&rpools[r], d_kv_a, d_kv_norm, M, 0);
                        ctx_v6_dsa_stage_keys(&rpools[r], d_k_proj, d_knw, d_knb, M, 0);
                    }
                }

                // Replicated reference on fresh KV_LEN=8192 pool (using the same sparse d_sl/d_cnt!)
                CtxV6LayerPool rep_pool{};
                CtxV6PoolConfig rep_cfg{CAP, 0u, 1u, 1u};
                ctx_v6_pool_init(&rep_cfg, &rep_pool);
                ctx_v6_mla_ingest_committed(&rep_pool, d_pmla, 0u, KV_LEN, 0);
                ctx_v6_dsa_ingest_committed(&rep_pool, d_pdsa, 0u, KV_LEN, 0);
                ctx_v6_mla_stage_kv(&rep_pool, d_kv_a, d_kv_norm, M, 0);
                ctx_v6_dsa_stage_keys(&rep_pool, d_k_proj, d_knw, d_knb, M, 0);

                // Compute global Top-2048 slots on rep_pool (same slots given to all 6 sharded ranks)
                ctx_v6_dsa_select_topk(&rep_pool, &dsa_sc, d_q_idx, nullptr, d_hw, d_mask, d_dep,
                                       M, 2048u, 1u, 0u, d_sl, d_pos, d_sc, d_cnt, nullptr, 0);

                __nv_bfloat16 *d_ref_sparse = nullptr, *d_sh_sparse = nullptr;
                __nv_bfloat16 *d_ref_dense  = nullptr, *d_sh_dense  = nullptr;
                float *d_r_acc = nullptr, *d_r_ml = nullptr;
                float *d_r_acc_rm = nullptr, *d_r_ml_rm = nullptr;
                const size_t per_rank_acc = size_t(M) * 16u * 512u;
                const size_t per_rank_ml  = size_t(M) * 16u * 2u;
                cudaMalloc(&d_ref_sparse, per_rank_acc * 2);
                cudaMalloc(&d_sh_sparse,  per_rank_acc * 2);
                cudaMalloc(&d_ref_dense,  per_rank_acc * 2);
                cudaMalloc(&d_sh_dense,   per_rank_acc * 2);
                cudaMalloc(&d_r_acc,      R * per_rank_acc * 4);
                cudaMalloc(&d_r_ml,       R * per_rank_ml  * 4);
                cudaMalloc(&d_r_acc_rm,   R * per_rank_acc * 4);
                cudaMalloc(&d_r_ml_rm,    R * per_rank_ml  * 4);

                // (1) Sparse 8K DSA Top-2048 6-way split-KV vs replicated exact BF16
                ctx_v6_tree_mla_attend(&rep_pool, &mla_sc, d_q_abs, d_q_pe, d_mask,
                                       d_sl, d_cnt, 2048u, M, d_ref_sparse, 0);
                for (uint32_t r = 0u; r < R; r++) {
                    if (ctx_v6_tree_mla_attend_partial(
                            &rpools[r], &mla_sc, d_q_abs, d_q_pe, d_mask,
                            d_sl, d_cnt, 2048u, M, (r == 0u) ? 1u : 0u,
                            d_r_acc + r * per_rank_acc, d_r_ml + r * per_rank_ml, 0) != KIMI_FAST_OK) {
                        std::fprintf(stderr, "FAIL: 4e sparse partial failed on rank %u!\n", r);
                        return false;
                    }
                }
                if (ctx_v6_sharded_mla_merge_f32(d_r_acc, d_r_ml, R, M, 0u, d_sh_sparse, 0) != KIMI_FAST_OK) {
                    std::fprintf(stderr, "FAIL: 4e sharded merge (sparse) failed!\n");
                    return false;
                }

                // (2) Dense 8K 6-way split-KV (scanning ONLY owned_pages on each rank!) vs replicated exact BF16
                ctx_v6_tree_mla_attend(&rep_pool, &mla_sc, d_q_abs, d_q_pe, d_mask,
                                       nullptr, nullptr, 2048u, M, d_ref_dense, 0);
                for (uint32_t r = 0u; r < R; r++) {
                    if (ctx_v6_tree_mla_attend_partial(
                            &rpools[r], &mla_sc, d_q_abs, d_q_pe, d_mask,
                            nullptr, nullptr, 2048u, M, (r == 0u) ? 1u : 0u,
                            d_r_acc + r * per_rank_acc, d_r_ml + r * per_rank_ml, 0) != KIMI_FAST_OK) {
                        std::fprintf(stderr, "FAIL: 4e dense partial failed on rank %u!\n", r);
                        return false;
                    }
                }
                if (ctx_v6_sharded_mla_merge_f32(d_r_acc, d_r_ml, R, M, 0u, d_sh_dense, 0) != KIMI_FAST_OK) {
                    std::fprintf(stderr, "FAIL: 4e sharded merge (dense) failed!\n");
                    return false;
                }

                // Also verify row_major_ranks=1 layout matches row_major_ranks=0 BIT-FOR-BIT!
                std::vector<float> h_acc_ag(R * per_rank_acc), h_ml_ag(R * per_rank_ml);
                std::vector<float> h_acc_rm(R * per_rank_acc), h_ml_rm(R * per_rank_ml);
                cudaDeviceSynchronize();
                cudaMemcpy(h_acc_ag.data(), d_r_acc, R * per_rank_acc * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(h_ml_ag.data(),  d_r_ml,  R * per_rank_ml  * 4, cudaMemcpyDeviceToHost);
                for (uint32_t row = 0u; row < M; row++) {
                    for (uint32_t r = 0u; r < R; r++) {
                        std::memcpy(&h_acc_rm[(size_t(row) * R + r) * 16u * 512u],
                                    &h_acc_ag[(size_t(r) * M + row) * 16u * 512u],
                                    16u * 512u * sizeof(float));
                        std::memcpy(&h_ml_rm[(size_t(row) * R + r) * 16u * 2u],
                                    &h_ml_ag[(size_t(r) * M + row) * 16u * 2u],
                                    16u * 2u * sizeof(float));
                    }
                }
                cudaMemcpy(d_r_acc_rm, h_acc_rm.data(), R * per_rank_acc * 4, cudaMemcpyHostToDevice);
                cudaMemcpy(d_r_ml_rm,  h_ml_rm.data(),  R * per_rank_ml  * 4, cudaMemcpyHostToDevice);
                __nv_bfloat16* d_sh_dense_rm = nullptr;
                cudaMalloc(&d_sh_dense_rm, per_rank_acc * 2);
                ctx_v6_sharded_mla_merge_f32(d_r_acc_rm, d_r_ml_rm, R, M, 1u, d_sh_dense_rm, 0);

                // Edge case (P1 #11):
                // (a) 5 of 6 ranks are genuine empty shards (m = -INFINITY, l = 0.0f) -> MUST match
                //     single-rank (num_ranks = 1) reference BIT-FOR-BIT and be 100% finite!
                __nv_bfloat16 *d_one_rank_ref = nullptr, *d_one_rank = nullptr;
                cudaMalloc(&d_one_rank_ref, per_rank_acc * 2);
                cudaMalloc(&d_one_rank,     per_rank_acc * 2);
                ctx_v6_sharded_mla_merge_f32(d_r_acc, d_r_ml, 1u, M, 0u, d_one_rank_ref, 0);

                std::vector<float> h_ml_empty = h_ml_ag;
                for (uint32_t r = 1u; r < R; r++) {
                    for (size_t idx = 0; idx < per_rank_ml; idx += 2) {
                        h_ml_empty[r * per_rank_ml + idx]     = -INFINITY;
                        h_ml_empty[r * per_rank_ml + idx + 1] = 0.0f;
                    }
                }
                cudaMemcpy(d_r_ml, h_ml_empty.data(), R * per_rank_ml * 4, cudaMemcpyHostToDevice);
                ctx_v6_sharded_mla_merge_f32(d_r_acc, d_r_ml, R, M, 0u, d_one_rank, 0);

                // (b) Inject NaN into rank 2's l (and m=NaN, l=0) -> MUST propagate NaN, NEVER silently drop!
                std::vector<float> h_ml_nan = h_ml_ag;
                h_ml_nan[2u * per_rank_ml + 0u] = NAN;
                h_ml_nan[2u * per_rank_ml + 1u] = 0.0f;
                cudaMemcpy(d_r_ml, h_ml_nan.data(), R * per_rank_ml * 4, cudaMemcpyHostToDevice);
                __nv_bfloat16* d_nan_out = nullptr;
                cudaMalloc(&d_nan_out, per_rank_acc * 2);
                ctx_v6_sharded_mla_merge_f32(d_r_acc, d_r_ml, R, M, 0u, d_nan_out, 0);

                // (c) P0 #5: Malformed sparse metadata (count > keep_k, slot >= committed_kv_len,
                //     staged slot >= staged_mla_count) -> cleanly clamped/skipped without OOB!
                {
                    uint32_t bad_cnt = 4096u;  // > keep_k (2048)!
                    std::vector<uint32_t> bad_slots(2048u, CTX_V6_INVALID_SLOT);
                    bad_slots[0] = 0u;                           // valid committed slot
                    bad_slots[1] = KV_LEN + 500u;                // OOB committed slot -> skipped!
                    bad_slots[2] = CTX_V6_STAGED_BIT | (M + 1u); // >= staged_mla_count -> skipped!
                    bad_slots[3] = CTX_V6_STAGED_BIT | 0u;       // valid staged slot
                    uint32_t *d_bs = nullptr, *d_bc = nullptr;
                    cudaMalloc(&d_bs, 2048u * 4);
                    cudaMalloc(&d_bc, 4);
                    cudaMemcpy(d_bs, bad_slots.data(), 2048u * 4, cudaMemcpyHostToDevice);
                    cudaMemcpy(d_bc, &bad_cnt, 4, cudaMemcpyHostToDevice);
                    __nv_bfloat16* d_malf_out = nullptr;
                    cudaMalloc(&d_malf_out, 16u * 512u * 2);
                    KimiFastStatus mst = ctx_v6_tree_mla_attend(
                        &rep_pool, &mla_sc, d_q_abs, d_q_pe, nullptr, d_bs, d_bc, 2048u, 1u, d_malf_out, 0);
                    cudaDeviceSynchronize();
                    std::vector<uint16_t> h_malf(16u * 512u);
                    cudaMemcpy(h_malf.data(), d_malf_out, h_malf.size() * 2, cudaMemcpyDeviceToHost);
                    cudaFree(d_bs); cudaFree(d_bc); cudaFree(d_malf_out);
                    bool malf_finite = (mst == KIMI_FAST_OK);
                    for (uint16_t b : h_malf) if (!std::isfinite(bf16_to_f32(b))) malf_finite = false;
                    if (!malf_finite) {
                        std::fprintf(stderr, "FAIL: 4e P0 #5 malformed sparse bounds check failed!\n");
                        return false;
                    }
                }

                // (d) P0 #4: Strided sched_v7 multi-layer slab [local_page, 2_layers, 256, 576] with
                //     arbitrary scrambled rank-local page table matches rank 0 partial BIT-FOR-BIT!
                {
                    const uint32_t n_loc = rpools[0].max_local_pages;
                    const uint64_t one_lp_elems = uint64_t(CTX_V6_PAGE_TOKENS) * CTX_V6_MLA_DIM;
                    const uint64_t stride2 = 2ull * one_lp_elems;
                    std::vector<uint16_t> h_r0_src(size_t(n_loc) * one_lp_elems);
                    cudaMemcpy(h_r0_src.data(), rpools[0].d_mla_pages, h_r0_src.size() * 2, cudaMemcpyDeviceToHost);
                    std::vector<uint16_t> h_strided(size_t(n_loc) * stride2, 0u);
                    std::vector<uint32_t> h_pt_src(rpools[0].max_logical_pages);
                    cudaMemcpy(h_pt_src.data(), rpools[0].d_page_table, h_pt_src.size() * 4, cudaMemcpyDeviceToHost);
                    std::vector<uint32_t> h_pt_rev(rpools[0].max_logical_pages, CTX_V6_INVALID_SLOT);
                    // Scramble physical indices: phys' = (n_loc - 1 - phys), stored at layer 1!
                    for (uint32_t lp = 0; lp < rpools[0].max_logical_pages; lp++) {
                        if (h_pt_src[lp] != CTX_V6_INVALID_SLOT) {
                            uint32_t orig_p = h_pt_src[lp];
                            uint32_t rev_p  = n_loc - 1u - orig_p;
                            h_pt_rev[lp] = rev_p;
                            std::memcpy(&h_strided[size_t(rev_p) * stride2 + one_lp_elems],
                                        &h_r0_src[size_t(orig_p) * one_lp_elems],
                                        one_lp_elems * 2);
                        }
                    }
                    __nv_bfloat16* d_strided = nullptr;
                    uint32_t* d_pt_rev = nullptr;
                    float *d_s_acc = nullptr, *d_s_ml = nullptr;
                    cudaMalloc(&d_strided, h_strided.size() * 2);
                    cudaMalloc(&d_pt_rev,  h_pt_rev.size() * 4);
                    cudaMalloc(&d_s_acc,   per_rank_acc * 4);
                    cudaMalloc(&d_s_ml,    per_rank_ml  * 4);
                    cudaMemcpy(d_strided, h_strided.data(), h_strided.size() * 2, cudaMemcpyHostToDevice);
                    cudaMemcpy(d_pt_rev,  h_pt_rev.data(),  h_pt_rev.size() * 4,  cudaMemcpyHostToDevice);

                    uint32_t tot_lp = (KV_LEN + CTX_V6_PAGE_TOKENS - 1u) >> CTX_V6_PAGE_SHIFT;
                    uint32_t n_own0 = (tot_lp - 1u) / R + 1u;
                    KimiFastStatus sst = ctx_v6_tree_mla_attend_partial_strided(
                        d_strided + one_lp_elems, stride2,
                        d_pt_rev, rpools[0].max_logical_pages,
                        rpools[0].d_owned_pages, n_own0, KV_LEN,
                        rpools[0].d_stage_mla, rpools[0].staged_mla_count,
                        &mla_sc, d_q_abs, d_q_pe, d_mask, nullptr, nullptr, 2048u, M, 1u,
                        d_s_acc, d_s_ml, 0);
                    cudaDeviceSynchronize();
                    std::vector<float> h_s_acc(per_rank_acc), h_s_ml(per_rank_ml);
                    cudaMemcpy(h_s_acc.data(), d_s_acc, per_rank_acc * 4, cudaMemcpyDeviceToHost);
                    cudaMemcpy(h_s_ml.data(),  d_s_ml,  per_rank_ml  * 4, cudaMemcpyDeviceToHost);
                    cudaFree(d_strided); cudaFree(d_pt_rev); cudaFree(d_s_acc); cudaFree(d_s_ml);
                    if (sst != KIMI_FAST_OK ||
                        std::memcmp(h_s_acc.data(), h_acc_ag.data(), per_rank_acc * 4) != 0 ||
                        std::memcmp(h_s_ml.data(),  h_ml_ag.data(),  per_rank_ml  * 4) != 0) {
                        std::fprintf(stderr, "FAIL: 4e P0 #4 strided sched_v7 slab bridge differed from rank 0!\n");
                        return false;
                    }
                }

                cudaDeviceSynchronize();
                std::vector<uint16_t> ref_sp(per_rank_acc), sh_sp(per_rank_acc);
                std::vector<uint16_t> ref_dn(per_rank_acc), sh_dn(per_rank_acc), sh_rm(per_rank_acc);
                std::vector<uint16_t> one_ref(per_rank_acc), one_r(per_rank_acc), nan_r(per_rank_acc);
                cudaMemcpy(ref_sp.data(),  d_ref_sparse,   per_rank_acc * 2, cudaMemcpyDeviceToHost);
                cudaMemcpy(sh_sp.data(),   d_sh_sparse,    per_rank_acc * 2, cudaMemcpyDeviceToHost);
                cudaMemcpy(ref_dn.data(),  d_ref_dense,    per_rank_acc * 2, cudaMemcpyDeviceToHost);
                cudaMemcpy(sh_dn.data(),   d_sh_dense,     per_rank_acc * 2, cudaMemcpyDeviceToHost);
                cudaMemcpy(sh_rm.data(),   d_sh_dense_rm,  per_rank_acc * 2, cudaMemcpyDeviceToHost);
                cudaMemcpy(one_ref.data(), d_one_rank_ref, per_rank_acc * 2, cudaMemcpyDeviceToHost);
                cudaMemcpy(one_r.data(),   d_one_rank,     per_rank_acc * 2, cudaMemcpyDeviceToHost);
                cudaMemcpy(nan_r.data(),   d_nan_out,      per_rank_acc * 2, cudaMemcpyDeviceToHost);

                float max_err_sp = 0.0f, max_err_dn = 0.0f;
                uint32_t rm_diffs = 0u, one_diffs = 0u, nonfin_cnt = 0u;
                for (size_t i = 0; i < per_rank_acc; i++) {
                    float v_sh_sp = bf16_to_f32(sh_sp[i]);
                    float v_sh_dn = bf16_to_f32(sh_dn[i]);
                    float v_one   = bf16_to_f32(one_r[i]);
                    if (!std::isfinite(v_sh_sp) || !std::isfinite(v_sh_dn) || !std::isfinite(v_one)) nonfin_cnt++;
                    max_err_sp = std::max(max_err_sp, std::fabs(bf16_to_f32(ref_sp[i]) - v_sh_sp));
                    max_err_dn = std::max(max_err_dn, std::fabs(bf16_to_f32(ref_dn[i]) - v_sh_dn));
                    if (sh_dn[i] != sh_rm[i]) rm_diffs++;
                    if (one_r[i] != one_ref[i]) one_diffs++;
                }
                // Head 0 of row 0 had rank 2 corrupted with NaN -> MUST be NaN in output!
                bool nan_propagated = std::isnan(bf16_to_f32(nan_r[0]));

                // P2 #12: Repack row 0 from each of the 6 live ranks into contiguous [6, 1, 16, 512]
                // before timing M=1 merge benchmark!
                std::vector<float> h_m1_acc(R * 16u * 512u), h_m1_ml(R * 16u * 2u);
                for (uint32_t r = 0u; r < R; r++) {
                    std::memcpy(&h_m1_acc[size_t(r) * 16u * 512u],
                                &h_acc_ag[size_t(r) * per_rank_acc],
                                16u * 512u * sizeof(float));
                    std::memcpy(&h_m1_ml[size_t(r) * 16u * 2u],
                                &h_ml_ag[size_t(r) * per_rank_ml],
                                16u * 2u * sizeof(float));
                }
                float *d_m1_acc = nullptr, *d_m1_ml = nullptr;
                cudaMalloc(&d_m1_acc, h_m1_acc.size() * 4);
                cudaMalloc(&d_m1_ml,  h_m1_ml.size()  * 4);
                cudaMemcpy(d_m1_acc, h_m1_acc.data(), h_m1_acc.size() * 4, cudaMemcpyHostToDevice);
                cudaMemcpy(d_m1_ml,  h_m1_ml.data(),  h_m1_ml.size()  * 4, cudaMemcpyHostToDevice);

                cudaEvent_t me0, me1;
                cudaEventCreate(&me0); cudaEventCreate(&me1);
                for (int i = 0; i < 5; i++) ctx_v6_sharded_mla_merge_f32(d_m1_acc, d_m1_ml, R, 1u, 0u, d_sh_dense, 0);
                cudaEventRecord(me0, 0);
                for (int i = 0; i < 50; i++) ctx_v6_sharded_mla_merge_f32(d_m1_acc, d_m1_ml, R, 1u, 0u, d_sh_dense, 0);
                cudaEventRecord(me1, 0); cudaEventSynchronize(me1);
                float ms_m1 = 0.f; cudaEventElapsedTime(&ms_m1, me0, me1);
                cudaEventDestroy(me0); cudaEventDestroy(me1);
                cudaFree(d_m1_acc); cudaFree(d_m1_ml);

                cudaFree(d_ref_sparse); cudaFree(d_sh_sparse);
                cudaFree(d_ref_dense);  cudaFree(d_sh_dense);
                cudaFree(d_sh_dense_rm); cudaFree(d_one_rank_ref);
                cudaFree(d_one_rank); cudaFree(d_nan_out);
                cudaFree(d_r_acc); cudaFree(d_r_ml);
                cudaFree(d_r_acc_rm); cudaFree(d_r_ml_rm);
                ctx_v6_pool_free(&rep_pool);
                for (uint32_t r = 0u; r < R; r++) ctx_v6_pool_free(&rpools[r]);

                if (max_err_sp > 2e-3f || max_err_dn > 2e-3f || rm_diffs != 0u ||
                    one_diffs != 0u || nonfin_cnt != 0u || !nan_propagated) {
                    std::fprintf(stderr,
                                 "FAIL: 4e 6-rank split-KV merge mismatch! sp=%.6f dn=%.6f rm=%u one=%u nonfin=%u nan_ok=%d\n",
                                 max_err_sp, max_err_dn, rm_diffs, one_diffs, nonfin_cnt, int(nan_propagated));
                    return false;
                }
                std::printf("  [PASS] 4e. 6-Way Sharded Split-KV Merge (32.1 KiB/row/layer): "
                            "sp=%.6f | dn=%.6f | strided=BIT-EXACT | 1R_diffs=%u | NaN=propagated | M=1=%.1f us!\n",
                            max_err_sp, max_err_dn, one_diffs, (ms_m1 * 1000.0f) / 50.0f);
            }
        }

        cudaFree(d_pmla); cudaFree(d_pdsa);
        cudaFree(d_tree_out); cudaFree(d_seq_out);
        cudaFree(d_sl); cudaFree(d_pos); cudaFree(d_sc); cudaFree(d_cnt);
        ctx_v6_mla_scratch_free(&mla_sc);
        ctx_v6_dsa_scratch_free(&dsa_sc);
        ctx_v6_pool_free(&pool_tree);
        ctx_v6_pool_free(&pool_seq);
    }

    cudaFree(d_q_abs); cudaFree(d_q_pe); cudaFree(d_kv_a); cudaFree(d_kv_norm);
    cudaFree(d_k_proj); cudaFree(d_knw); cudaFree(d_knb); cudaFree(d_q_idx);
    cudaFree(d_hw); cudaFree(d_mask); cudaFree(d_dep);
    return true;
}

// ============================================================================
// TEST 7: Commit-Path Page + Sub-Page Bounds (single-layer + 2-layer batched commit)
//   After 120 accepted-path commits (crossing 64-token sub-page and 256-token page
//   boundaries), incrementally maintained bounds must equal a full rebuild bit-for-bit
//   and every sub-page bound must pass the independent CPU certification.
// ============================================================================
static bool test_commit_sub_bounds() {
    std::printf("\n=== [TEST 7] Commit-Path Page + Sub-Page Bounds (single + 2-layer batched) ===\n");
    Rng rng(0x7A7A7A7A01234567ull);
    const uint32_t KV0 = 1000u, CAP = 4096u, L = 2u, NODES = 8u;
    CtxV6LayerPool pools[L]{};
    std::vector<uint16_t> h_dsa(size_t(KV0) * 128u), h_mla(size_t(KV0) * 576u);
    for (auto& v : h_dsa) v = f32_to_bf16(rng.uniform_signed(1.0f));
    for (auto& v : h_mla) v = f32_to_bf16(rng.uniform_signed(0.5f));
    __nv_bfloat16 *d_dsa = nullptr, *d_mla = nullptr;
    cudaMalloc(&d_dsa, h_dsa.size() * 2);
    cudaMalloc(&d_mla, h_mla.size() * 2);
    cudaMemcpy(d_dsa, h_dsa.data(), h_dsa.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_mla, h_mla.data(), h_mla.size() * 2, cudaMemcpyHostToDevice);
    for (uint32_t l = 0; l < L; l++) {
        CtxV6PoolConfig pc{CAP, 0u, 1u, 1u};
        if (ctx_v6_pool_init(&pc, &pools[l]) != KIMI_FAST_OK) return false;
        ctx_v6_dsa_ingest_committed(&pools[l], d_dsa, 0u, KV0, 0);
        ctx_v6_mla_ingest_committed(&pools[l], d_mla, 0u, KV0, 0);
    }
    std::vector<uint16_t> h_sd(NODES * 128u), h_sm(NODES * 576u);
    const uint32_t path[3] = {0u, 2u, 5u};
    bool ok = true;
    for (uint32_t step = 0u; step < 120u && ok; step++) {
        for (uint32_t l = 0; l < L; l++) {
            for (auto& v : h_sd) v = f32_to_bf16(rng.uniform_signed(step % 7u == 0u ? 3.0f : 1.0f));
            for (auto& v : h_sm) v = f32_to_bf16(rng.uniform_signed(0.5f));
            cudaMemcpy(pools[l].d_stage_dsa, h_sd.data(), h_sd.size() * 2, cudaMemcpyHostToDevice);
            cudaMemcpy(pools[l].d_stage_mla, h_sm.data(), h_sm.size() * 2, cudaMemcpyHostToDevice);
            pools[l].staged_dsa_count = pools[l].staged_mla_count = pools[l].staged_count = NODES;
        }
        KimiFastStatus st = (step & 1u)
            ? ctx_v6_commit_tree_path_multi(pools, L, path, 3u, 0u, 0)
            : ctx_v6_commit_tree_path(&pools[step % L], path, 3u, 0u, 0);
        if (!(step & 1u)) {  // keep both layers at the same length: commit the other layer too
            st = (st == KIMI_FAST_OK) ? ctx_v6_commit_tree_path(&pools[(step + 1u) % L], path, 3u, 0u, 0) : st;
        }
        ok = (st == KIMI_FAST_OK);
    }
    uint32_t n_sub = 0u;
    uint64_t viol = 0u;
    for (uint32_t l = 0; l < L && ok; l++) {
        ok = bounds_match_full_rebuild(pools[l]);
        uint32_t n = 0u;
        viol += verify_sub_bounds_cpu(pools[l], pools[l].committed_kv_len, &n);
        n_sub += n;
    }
    ok = ok && (viol == 0u) && (pools[0].committed_kv_len == KV0 + 360u);
    std::printf("  [%s] 7a. 120 commits (kv %u -> %u, single + batched): page + sub-page bounds BIT-EXACT vs full rebuild | %u sub-pages CPU-certified, violations=%llu\n",
                ok ? "PASS" : "FAIL", KV0, pools[0].committed_kv_len, n_sub, (unsigned long long)viol);
    for (uint32_t l = 0; l < L; l++) ctx_v6_pool_free(&pools[l]);
    cudaFree(d_dsa); cudaFree(d_mla);
    return ok;
}

// ============================================================================
// TEST 5: Live GB10 CUDA-Event Latency Table (8k, 64k, 262k, 1M Sharded!)
// ============================================================================
static void bench_gb10_latency_table() {
    std::printf("\n=== [TEST 5] Live GB10 CUDA-Event Latency Table (DGX Spark) ===\n");
    std::printf("  %-26s | %4s | %9s | %9s | %7s | %9s | %9s\n",
                "Config", "M", "DSA Exh", "DSA Prune", "Prune%", "6R Merge", "Tree-MLA");
    std::printf("  ---------------------------+------+-----------+-----------+---------+-----------+----------\n");

    Rng rng(0x1122334455667788ull);
    const uint32_t MAX_M = 8u;
    std::vector<uint16_t> h_q(MAX_M * 32u * 128u), h_q_abs(MAX_M * 16u * 512u), h_q_pe(MAX_M * 16u * 64u);
    std::vector<float> h_w(MAX_M * 32u);
    for (uint32_t r = 0; r < MAX_M; r++) {
        for (uint32_t h = 0; h < 32u; h++) {
            uint32_t fav = h % 3u;
            for (uint32_t d = 0; d < 128u; d++) {
                h_q[(r * 32u + h) * 128u + d] = f32_to_bf16(((d >> 2u) == fav) ? 1.5f : rng.uniform_signed(0.15f));
            }
            h_w[r * 32u + h] = ((h & 3u) == 3u) ? -0.4f : 0.8f;
        }
    }
    for (auto& v : h_q_abs) v = f32_to_bf16(rng.uniform_signed(0.25f));
    for (auto& v : h_q_pe)  v = f32_to_bf16(rng.uniform_signed(0.25f));

    __nv_bfloat16 *d_q=nullptr, *d_q_abs=nullptr, *d_q_pe=nullptr, *d_mla_out=nullptr, *d_gath=nullptr;
    float *d_w=nullptr, *d_sc=nullptr, *d_rsc=nullptr, *d_gsc=nullptr;
    uint32_t *d_sl=nullptr, *d_pos=nullptr, *d_cnt=nullptr, *d_rpos=nullptr, *d_rsl=nullptr, *d_rcnt=nullptr;
    uint32_t *d_gsl=nullptr, *d_gpos=nullptr, *d_gcnt=nullptr;

    cudaMalloc(&d_q,      h_q.size() * 2);      cudaMemcpy(d_q,     h_q.data(),     h_q.size() * 2,     cudaMemcpyHostToDevice);
    cudaMalloc(&d_q_abs,  h_q_abs.size() * 2);  cudaMemcpy(d_q_abs, h_q_abs.data(), h_q_abs.size() * 2, cudaMemcpyHostToDevice);
    cudaMalloc(&d_q_pe,   h_q_pe.size() * 2);   cudaMemcpy(d_q_pe,  h_q_pe.data(),  h_q_pe.size() * 2,  cudaMemcpyHostToDevice);
    cudaMalloc(&d_w,      h_w.size() * 4);      cudaMemcpy(d_w,     h_w.data(),     h_w.size() * 4,     cudaMemcpyHostToDevice);
    cudaMalloc(&d_mla_out,MAX_M * 16u * 512u * 2);
    cudaMalloc(&d_gath,   MAX_M * 2048u * 576u * 2);
    cudaMalloc(&d_sl,     MAX_M * 2048u * 4);
    cudaMalloc(&d_pos,    MAX_M * 2048u * 4);
    cudaMalloc(&d_sc,     MAX_M * 2048u * 4);
    cudaMalloc(&d_cnt,    MAX_M * 4);
    cudaMalloc(&d_rsc,    MAX_M * 6u * 2048u * 4);
    cudaMalloc(&d_rpos,   MAX_M * 6u * 2048u * 4);
    cudaMalloc(&d_rsl,    MAX_M * 6u * 2048u * 4);
    cudaMalloc(&d_rcnt,   MAX_M * 6u * 4);
    cudaMalloc(&d_gsl,    MAX_M * 2048u * 4);
    cudaMalloc(&d_gpos,   MAX_M * 2048u * 4);
    cudaMalloc(&d_gsc,    MAX_M * 2048u * 4);
    cudaMalloc(&d_gcnt,   MAX_M * 4);

    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);

    struct BenchCase { const char* label; uint32_t kv_len; uint32_t world; uint32_t M; };
    const BenchCase cases[] = {
        {"8K Replicated",            8192u,    1u, 1u},
        {"8K Replicated",            8192u,    1u, 8u},
        {"64K Replicated",           65536u,   1u, 1u},
        {"64K Replicated",           65536u,   1u, 8u},
        {"262K Replicated",          262144u,  1u, 1u},
        {"1M Sharded (per-rank 1/6)",1048576u, 6u, 1u},
        {"1M Sharded (per-rank 1/6)",1048576u, 6u, 8u},
    };

    const int WARMUP = 5, ITERS = 20;
    for (const auto& bc : cases) {
        CtxV6PoolConfig pc{bc.kv_len, 0u, bc.world, 1u};
        CtxV6LayerPool pool{};
        CtxV6DsaScratch dsa_sc{};
        CtxV6MlaScratch mla_sc{};
        ctx_v6_pool_init(&pc, &pool);
        ctx_v6_dsa_scratch_init(pool.max_local_pages, bc.M, &dsa_sc);
        ctx_v6_mla_scratch_init(bc.M, &mla_sc);
        pool.committed_kv_len = bc.kv_len;
        gen_clustered_dsa_keys_kernel<<<pool.max_local_pages, 256>>>(
            pool.d_dsa_pages, pool.d_owned_pages, pool.max_local_pages, bc.kv_len, 0u, 999ull);
        gen_synthetic_mla_pages_kernel<<<pool.max_local_pages, 256>>>(
            pool.d_mla_pages, pool.max_local_pages, 999ull);
        ctx_v6_dsa_rebuild_bounds(&pool, bc.kv_len, 0);
        cudaDeviceSynchronize();

        // Populate d_rsc/d_rpos/d_rsl/d_rcnt for 6-rank merge timing
        std::vector<uint32_t> h_rc(bc.M * 6u, 2048u);
        cudaMemcpy(d_rcnt, h_rc.data(), h_rc.size() * 4, cudaMemcpyHostToDevice);

        // 1) Exhaustive DSA
        for (int i = 0; i < WARMUP; i++) {
            ctx_v6_dsa_select_topk(&pool, &dsa_sc, d_q, nullptr, d_w, nullptr, nullptr,
                                   bc.M, 2048u, 0u, 0u, d_sl, d_pos, d_sc, d_cnt, nullptr, 0);
        }
        cudaEventRecord(e0, 0);
        for (int i = 0; i < ITERS; i++) {
            ctx_v6_dsa_select_topk(&pool, &dsa_sc, d_q, nullptr, d_w, nullptr, nullptr,
                                   bc.M, 2048u, 0u, 0u, d_sl, d_pos, d_sc, d_cnt, nullptr, 0);
        }
        cudaEventRecord(e1, 0); cudaEventSynchronize(e1);
        float ms_exh = 0.f; cudaEventElapsedTime(&ms_exh, e0, e1);
        float us_exh = (ms_exh * 1000.f) / ITERS;

        // 2) Certified Pruned DSA
        CtxV6DsaStats stats{};
        ctx_v6_dsa_select_topk(&pool, &dsa_sc, d_q, nullptr, d_w, nullptr, nullptr,
                               bc.M, 2048u, 0u, 1u, d_sl, d_pos, d_sc, d_cnt, &stats, 0);
        for (int i = 0; i < WARMUP; i++) {
            ctx_v6_dsa_select_topk(&pool, &dsa_sc, d_q, nullptr, d_w, nullptr, nullptr,
                                   bc.M, 2048u, 0u, 1u, d_sl, d_pos, d_sc, d_cnt, nullptr, 0);
        }
        cudaEventRecord(e0, 0);
        for (int i = 0; i < ITERS; i++) {
            ctx_v6_dsa_select_topk(&pool, &dsa_sc, d_q, nullptr, d_w, nullptr, nullptr,
                                   bc.M, 2048u, 0u, 1u, d_sl, d_pos, d_sc, d_cnt, nullptr, 0);
        }
        cudaEventRecord(e1, 0); cudaEventSynchronize(e1);
        float ms_pr = 0.f; cudaEventElapsedTime(&ms_pr, e0, e1);
        float us_pr = (ms_pr * 1000.f) / ITERS;

        // 3) 6-Rank Merge (only for sharded)
        float us_mrg = 0.0f;
        if (bc.world > 1u) {
            for (int i = 0; i < WARMUP; i++) {
                ctx_v6_dsa_merge_ranks_topk(d_rsc, d_rpos, d_rsl, d_rcnt, bc.M, 6u, 2048u,
                                            d_gsl, d_gpos, d_gsc, d_gcnt, 0);
            }
            cudaEventRecord(e0, 0);
            for (int i = 0; i < ITERS; i++) {
                ctx_v6_dsa_merge_ranks_topk(d_rsc, d_rpos, d_rsl, d_rcnt, bc.M, 6u, 2048u,
                                            d_gsl, d_gpos, d_gsc, d_gcnt, 0);
            }
            cudaEventRecord(e1, 0); cudaEventSynchronize(e1);
            float ms_m = 0.f; cudaEventElapsedTime(&ms_m, e0, e1);
            us_mrg = (ms_m * 1000.f) / ITERS;
        }

        // 4) Tree-MLA Attention (paged for replicated, gathered for 6-way sharded!)
        for (int i = 0; i < WARMUP; i++) {
            if (bc.world == 1u) {
                ctx_v6_tree_mla_attend(&pool, &mla_sc, d_q_abs, d_q_pe, nullptr, d_sl, d_cnt, 2048u, bc.M, d_mla_out, 0);
            } else {
                ctx_v6_mla_attend_gathered(&mla_sc, d_q_abs, d_q_pe, d_gath, d_cnt, 2048u, bc.M, d_mla_out, 0);
            }
        }
        cudaEventRecord(e0, 0);
        for (int i = 0; i < ITERS; i++) {
            if (bc.world == 1u) {
                ctx_v6_tree_mla_attend(&pool, &mla_sc, d_q_abs, d_q_pe, nullptr, d_sl, d_cnt, 2048u, bc.M, d_mla_out, 0);
            } else {
                ctx_v6_mla_attend_gathered(&mla_sc, d_q_abs, d_q_pe, d_gath, d_cnt, 2048u, bc.M, d_mla_out, 0);
            }
        }
        cudaEventRecord(e1, 0); cudaEventSynchronize(e1);
        float ms_mla = 0.f; cudaEventElapsedTime(&ms_mla, e0, e1);
        float us_mla = (ms_mla * 1000.f) / ITERS;

        if (bc.world > 1u) {
            std::printf("  %-26s | %4u | %6.1f us | %6.1f us | %5.1f%% | %6.1f us | %6.1f us\n",
                        bc.label, bc.M, us_exh, us_pr, stats.prune_ratio * 100.f, us_mrg, us_mla);
        } else {
            std::printf("  %-26s | %4u | %6.1f us | %6.1f us | %5.1f%% |       n/a | %6.1f us\n",
                        bc.label, bc.M, us_exh, us_pr, stats.prune_ratio * 100.f, us_mla);
        }

        ctx_v6_mla_scratch_free(&mla_sc);
        ctx_v6_dsa_scratch_free(&dsa_sc);
        ctx_v6_pool_free(&pool);
    }

    cudaEventDestroy(e0); cudaEventDestroy(e1);
    cudaFree(d_q); cudaFree(d_q_abs); cudaFree(d_q_pe); cudaFree(d_w);
    cudaFree(d_mla_out); cudaFree(d_gath);
    cudaFree(d_sl); cudaFree(d_pos); cudaFree(d_sc); cudaFree(d_cnt);
    cudaFree(d_rsc); cudaFree(d_rpos); cudaFree(d_rsl); cudaFree(d_rcnt);
    cudaFree(d_gsl); cudaFree(d_gpos); cudaFree(d_gsc); cudaFree(d_gcnt);
}

// ============================================================================
// TEST 6: Multi-Sequence Batched Paged & Gathered/Unique-Indexed MLA Parity
// ============================================================================
static bool test_batched_multi_seq_mla() {
    std::printf("\n=== [TEST 6] Multi-Sequence Batched Paged & Gathered/Unique-Indexed MLA ===\n");
    Rng rng(0xFEEDBABE12345678ull);

    // Part A: C=4 heterogeneous sequences for ctx_v6_tree_mla_attend_partial_batched
    //   seq0: 2 rows, committed=300, identity owned (nullptr), causal staged=2
    //   seq1: 1 row,  committed=600, sparse topk keep_k=64 (count=50 + STAGED_BIT + INVALID_SLOT)
    //   seq2: 3 rows, committed=400, non-identity physical pages + owned_pages + ancestor_mask SpecTree
    //   seq3: 2 rows, committed=0, causal staged=2
    {
        const uint32_t NUM_SEQS = 4u;
        const uint32_t TOTAL_ROWS = 8u;
        const uint32_t NUM_LAYERS = 2u;
        const uint32_t TOTAL_PHYS_PAGES = 16u;
        const uint64_t ONE_LP_ELEMS = uint64_t(CTX_V6_PAGE_TOKENS) * CTX_V6_MLA_DIM;
        const uint64_t STRIDE_ELEMS = NUM_LAYERS * ONE_LP_ELEMS;

        std::vector<uint16_t> h_slab(TOTAL_PHYS_PAGES * STRIDE_ELEMS, 0u);
        for (uint32_t p = 0u; p < TOTAL_PHYS_PAGES; p++) {
            for (uint32_t t = 0u; t < CTX_V6_PAGE_TOKENS; t++) {
                uint64_t base = uint64_t(p) * STRIDE_ELEMS + ONE_LP_ELEMS + uint64_t(t) * CTX_V6_MLA_DIM;
                for (uint32_t d = 0u; d < CTX_V6_MLA_DIM; d++) {
                    h_slab[base + d] = f32_to_bf16(rng.uniform_signed(0.25f));
                }
            }
        }

        std::vector<uint16_t> h_q_abs(TOTAL_ROWS * 16u * 512u);
        std::vector<uint16_t> h_q_pe(TOTAL_ROWS * 16u * 64u);
        for (auto& v : h_q_abs) v = f32_to_bf16(rng.uniform_signed(0.25f));
        for (auto& v : h_q_pe)  v = f32_to_bf16(rng.uniform_signed(0.25f));

        std::vector<uint16_t> h_stage0(2u * 576u), h_stage1(3u * 576u), h_stage2(3u * 576u), h_stage3(2u * 576u);
        for (auto* st : {&h_stage0, &h_stage1, &h_stage2, &h_stage3}) {
            for (auto& v : *st) v = f32_to_bf16(rng.uniform_signed(0.25f));
        }

        // Physical page mappings
        std::vector<uint32_t> h_lpt0 = {3u, 7u};                 // 300 tok -> 2 logical pages
        std::vector<uint32_t> h_lpt1 = {11u, 2u, 9u};            // 600 tok -> 3 logical pages
        std::vector<uint32_t> h_lpt2 = {CTX_V6_INVALID_SLOT, 14u}; // 400 tok -> page 1 owned @ phys 14
        std::vector<uint32_t> h_own2 = {1u};
        std::vector<uint32_t> h_mask2 = {0x1u, 0x3u, 0x5u};      // node2 skips node1!

        const uint32_t KEEP_K = 64u;
        std::vector<uint32_t> h_topk1(KEEP_K, CTX_V6_INVALID_SLOT);
        for (uint32_t i = 0u; i < 46u; i++) h_topk1[i] = (i * 11u) % 600u;
        h_topk1[46] = CTX_V6_INVALID_SLOT;
        h_topk1[47] = CTX_V6_STAGED_BIT | 0u;
        h_topk1[48] = CTX_V6_STAGED_BIT | 2u;
        h_topk1[49] = 599u;
        uint32_t h_cnt1 = 50u;

        __nv_bfloat16 *d_slab=nullptr, *d_q_abs=nullptr, *d_q_pe=nullptr, *d_st0=nullptr, *d_st1=nullptr, *d_st2=nullptr, *d_st3=nullptr;
        __nv_bfloat16 *d_out_split=nullptr, *d_out_nosplit=nullptr, *d_out_merged=nullptr;
        float *d_p_acc=nullptr, *d_p_ml=nullptr;
        uint32_t *d_lpt0=nullptr, *d_lpt1=nullptr, *d_lpt2=nullptr, *d_own2=nullptr, *d_mask2=nullptr;
        uint32_t *d_topk1=nullptr, *d_cnt1=nullptr, *d_rmap=nullptr;
        CtxV6BatchSeqMlaDesc* d_descs=nullptr;

        cudaMalloc(&d_slab, h_slab.size() * 2); cudaMemcpy(d_slab, h_slab.data(), h_slab.size() * 2, cudaMemcpyHostToDevice);
        cudaMalloc(&d_q_abs, h_q_abs.size() * 2); cudaMemcpy(d_q_abs, h_q_abs.data(), h_q_abs.size() * 2, cudaMemcpyHostToDevice);
        cudaMalloc(&d_q_pe, h_q_pe.size() * 2); cudaMemcpy(d_q_pe, h_q_pe.data(), h_q_pe.size() * 2, cudaMemcpyHostToDevice);
        cudaMalloc(&d_st0, h_stage0.size() * 2); cudaMemcpy(d_st0, h_stage0.data(), h_stage0.size() * 2, cudaMemcpyHostToDevice);
        cudaMalloc(&d_st1, h_stage1.size() * 2); cudaMemcpy(d_st1, h_stage1.data(), h_stage1.size() * 2, cudaMemcpyHostToDevice);
        cudaMalloc(&d_st2, h_stage2.size() * 2); cudaMemcpy(d_st2, h_stage2.data(), h_stage2.size() * 2, cudaMemcpyHostToDevice);
        cudaMalloc(&d_st3, h_stage3.size() * 2); cudaMemcpy(d_st3, h_stage3.data(), h_stage3.size() * 2, cudaMemcpyHostToDevice);
        cudaMalloc(&d_lpt0, h_lpt0.size() * 4); cudaMemcpy(d_lpt0, h_lpt0.data(), h_lpt0.size() * 4, cudaMemcpyHostToDevice);
        cudaMalloc(&d_lpt1, h_lpt1.size() * 4); cudaMemcpy(d_lpt1, h_lpt1.data(), h_lpt1.size() * 4, cudaMemcpyHostToDevice);
        cudaMalloc(&d_lpt2, h_lpt2.size() * 4); cudaMemcpy(d_lpt2, h_lpt2.data(), h_lpt2.size() * 4, cudaMemcpyHostToDevice);
        cudaMalloc(&d_own2, h_own2.size() * 4); cudaMemcpy(d_own2, h_own2.data(), h_own2.size() * 4, cudaMemcpyHostToDevice);
        cudaMalloc(&d_mask2, h_mask2.size() * 4); cudaMemcpy(d_mask2, h_mask2.data(), h_mask2.size() * 4, cudaMemcpyHostToDevice);
        cudaMalloc(&d_topk1, h_topk1.size() * 4); cudaMemcpy(d_topk1, h_topk1.data(), h_topk1.size() * 4, cudaMemcpyHostToDevice);
        cudaMalloc(&d_cnt1, 4); cudaMemcpy(d_cnt1, &h_cnt1, 4, cudaMemcpyHostToDevice);
        cudaMalloc(&d_out_split, TOTAL_ROWS * 16u * 512u * 2);
        cudaMalloc(&d_out_nosplit, TOTAL_ROWS * 16u * 512u * 2);
        cudaMalloc(&d_out_merged, TOTAL_ROWS * 16u * 512u * 2);
        cudaMalloc(&d_p_acc, TOTAL_ROWS * 16u * 512u * 4);
        cudaMalloc(&d_p_ml, TOTAL_ROWS * 16u * 2u * 4);

        CtxV6BatchSeqMlaDesc h_descs[NUM_SEQS] = {};
        h_descs[0] = {d_lpt0, nullptr, d_st0, nullptr, nullptr, nullptr, 0u, 2u, 2u, 2u, 300u, 2u, 1u, 0u};
        h_descs[1] = {d_lpt1, nullptr, d_st1, nullptr, d_topk1, d_cnt1,  2u, 1u, 3u, 3u, 600u, 3u, 1u, KEEP_K};
        h_descs[2] = {d_lpt2, d_own2,  d_st2, d_mask2, nullptr, nullptr, 3u, 3u, 2u, 1u, 400u, 3u, 1u, 0u};
        h_descs[3] = {nullptr,nullptr, d_st3, nullptr, nullptr, nullptr, 6u, 2u, 0u, 0u,   0u, 2u, 1u, 0u};
        uint32_t h_rmap[TOTAL_ROWS] = {0u, 0u, 1u, 2u, 2u, 2u, 3u, 3u};
        cudaMalloc(&d_descs, sizeof(h_descs)); cudaMemcpy(d_descs, h_descs, sizeof(h_descs), cudaMemcpyHostToDevice);
        cudaMalloc(&d_rmap, sizeof(h_rmap));   cudaMemcpy(d_rmap, h_rmap, sizeof(h_rmap), cudaMemcpyHostToDevice);

        CtxV6MlaScratch mla_sc{};
        if (ctx_v6_mla_scratch_init(TOTAL_ROWS, &mla_sc) != KIMI_FAST_OK) return false;
        const __nv_bfloat16* layer_base = d_slab + ONE_LP_ELEMS;

        if (ctx_v6_tree_mla_attend_partial_batched(
                layer_base, STRIDE_ELEMS, d_descs, d_rmap, NUM_SEQS, TOTAL_ROWS, 600u,
                &mla_sc, d_q_abs, d_q_pe, d_out_split, nullptr, nullptr, 0) != KIMI_FAST_OK ||
            ctx_v6_tree_mla_attend_partial_batched(
                layer_base, STRIDE_ELEMS, d_descs, d_rmap, NUM_SEQS, TOTAL_ROWS, 600u,
                nullptr, d_q_abs, d_q_pe, d_out_nosplit, nullptr, nullptr, 0) != KIMI_FAST_OK ||
            ctx_v6_tree_mla_attend_partial_batched(
                layer_base, STRIDE_ELEMS, d_descs, d_rmap, NUM_SEQS, TOTAL_ROWS, 600u,
                &mla_sc, d_q_abs, d_q_pe, nullptr, d_p_acc, d_p_ml, 0) != KIMI_FAST_OK ||
            ctx_v6_sharded_mla_merge_f32(d_p_acc, d_p_ml, 1u, TOTAL_ROWS, 0u, d_out_merged, 0) != KIMI_FAST_OK) {
            std::fprintf(stderr, "FAIL: 6a ctx_v6_tree_mla_attend_partial_batched failed!\n");
            return false;
        }
        cudaDeviceSynchronize();

        std::vector<uint16_t> ho_sp(TOTAL_ROWS * 16u * 512u), ho_ns(TOTAL_ROWS * 16u * 512u), ho_mg(TOTAL_ROWS * 16u * 512u);
        cudaMemcpy(ho_sp.data(), d_out_split, ho_sp.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(ho_ns.data(), d_out_nosplit, ho_ns.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(ho_mg.data(), d_out_merged, ho_mg.size() * 2, cudaMemcpyDeviceToHost);

        auto slab_ptr = [&](uint32_t phys, uint32_t off) -> const uint16_t* {
            return h_slab.data() + uint64_t(phys) * STRIDE_ELEMS + ONE_LP_ELEMS + uint64_t(off) * CTX_V6_MLA_DIM;
        };
        float max_cpu_err = 0.0f, max_nosplit_err = 0.0f;
        uint32_t merge_diffs = 0u;
        for (uint32_t r = 0u; r < TOTAL_ROWS; r++) {
            std::vector<const uint16_t*> kvs;
            if (r < 2u) {
                for (uint32_t k = 0u; k < 300u; k++) kvs.push_back(slab_ptr(h_lpt0[k >> 8], k & 255u));
                for (uint32_t s = 0u; s <= r; s++) kvs.push_back(h_stage0.data() + s * 576u);
            } else if (r == 2u) {
                for (uint32_t ki = 0u; ki < h_cnt1; ki++) {
                    uint32_t sl = h_topk1[ki];
                    if (sl == CTX_V6_INVALID_SLOT) continue;
                    if (sl & CTX_V6_STAGED_BIT) kvs.push_back(h_stage1.data() + (sl & 0x7FFFFFFFu) * 576u);
                    else kvs.push_back(slab_ptr(h_lpt1[sl >> 8], sl & 255u));
                }
            } else if (r < 6u) {
                uint32_t rs = r - 3u;
                for (uint32_t pos = 256u; pos < 400u; pos++) kvs.push_back(slab_ptr(14u, pos & 255u));
                for (uint32_t j = 0u; j < 3u; j++) {
                    if ((h_mask2[rs] >> j) & 1u) kvs.push_back(h_stage2.data() + j * 576u);
                }
            } else {
                uint32_t rs = r - 6u;
                for (uint32_t s = 0u; s <= rs; s++) kvs.push_back(h_stage3.data() + s * 576u);
            }
            std::vector<float> cpu_ref;
            cpu_mla_attend_row(h_q_abs.data() + r * 16u * 512u, h_q_pe.data() + r * 16u * 64u, kvs, cpu_ref);
            for (uint32_t i = 0u; i < 16u * 512u; i++) {
                uint32_t idx = r * 16u * 512u + i;
                max_cpu_err = std::max(max_cpu_err, std::fabs(bf16_to_f32(ho_sp[idx]) - cpu_ref[i]));
                max_nosplit_err = std::max(max_nosplit_err, std::fabs(bf16_to_f32(ho_sp[idx]) - bf16_to_f32(ho_ns[idx])));
                if (ho_sp[idx] != ho_mg[idx]) merge_diffs++;
            }
        }
        ctx_v6_mla_scratch_free(&mla_sc);
        cudaFree(d_slab); cudaFree(d_q_abs); cudaFree(d_q_pe);
        cudaFree(d_st0); cudaFree(d_st1); cudaFree(d_st2); cudaFree(d_st3);
        cudaFree(d_lpt0); cudaFree(d_lpt1); cudaFree(d_lpt2); cudaFree(d_own2); cudaFree(d_mask2);
        cudaFree(d_topk1); cudaFree(d_cnt1); cudaFree(d_rmap); cudaFree(d_descs);
        cudaFree(d_out_split); cudaFree(d_out_nosplit); cudaFree(d_out_merged);
        cudaFree(d_p_acc); cudaFree(d_p_ml);
        if (max_cpu_err > 2e-3f || max_nosplit_err > 1e-3f || merge_diffs != 0u) {
            std::fprintf(stderr, "FAIL: 6a batched paged parity cpu=%.6f nosplit=%.6f merge_diffs=%u\n",
                         max_cpu_err, max_nosplit_err, merge_diffs);
            return false;
        }
        std::printf("  [PASS] 6a. Batched Multi-Seq Paged MLA (C=4 heterogeneous): max_err=%.6f | merge=BIT-EXACT!\n",
                    max_cpu_err);
    }

    // Part B: C=3 mixed modes for ctx_v6_mla_attend_gathered_batched
    //   seq0: CTX_V6_GATH_SHARED_PLUS_STAGED (2 rows, shared=120, staged=2, causal)
    //   seq1: CTX_V6_GATH_PER_ROW (2 rows, keep_k=64, counts={40, 64})
    //   seq2: CTX_V6_GATH_UNIQUE_INDEXED (3 rows, unique_cap=50, keep_k=32, unique + STAGED_BIT + INVALID_SLOT)
    {
        const uint32_t NUM_SEQS = 3u;
        const uint32_t TOTAL_ROWS = 7u;
        const uint32_t U_CAP = 50u;
        const uint32_t KEEP_K1 = 64u, KEEP_K2 = 32u;

        std::vector<uint16_t> h_q_abs(TOTAL_ROWS * 16u * 512u), h_q_pe(TOTAL_ROWS * 16u * 64u);
        for (auto& v : h_q_abs) v = f32_to_bf16(rng.uniform_signed(0.25f));
        for (auto& v : h_q_pe)  v = f32_to_bf16(rng.uniform_signed(0.25f));

        std::vector<uint16_t> h_shared0(120u * 576u), h_st0(2u * 576u);
        std::vector<uint16_t> h_perrow1(2u * KEEP_K1 * 576u);
        std::vector<uint16_t> h_uniq2(U_CAP * 576u), h_st2(3u * 576u);
        for (auto* vec : {&h_shared0, &h_st0, &h_perrow1, &h_uniq2, &h_st2}) {
            for (auto& v : *vec) v = f32_to_bf16(rng.uniform_signed(0.25f));
        }

        std::vector<uint32_t> h_cnt1 = {40u, 64u};
        std::vector<uint32_t> h_slots2(3u * KEEP_K2, CTX_V6_INVALID_SLOT);
        std::vector<uint32_t> h_cnt2 = {20u, 25u, 32u};
        for (uint32_t r = 0u; r < 3u; r++) {
            for (uint32_t k = 0u; k < h_cnt2[r] - 2u; k++) {
                h_slots2[r * KEEP_K2 + k] = (k * 7u + r * 3u) % U_CAP;
            }
            h_slots2[r * KEEP_K2 + (h_cnt2[r] - 2u)] = CTX_V6_INVALID_SLOT;
            h_slots2[r * KEEP_K2 + (h_cnt2[r] - 1u)] = CTX_V6_STAGED_BIT | (r % 3u);
        }

        __nv_bfloat16 *d_q_abs=nullptr, *d_q_pe=nullptr, *d_sh0=nullptr, *d_st0=nullptr, *d_pr1=nullptr, *d_u2=nullptr, *d_st2=nullptr, *d_out=nullptr;
        uint32_t *d_cnt1=nullptr, *d_sl2=nullptr, *d_cnt2=nullptr, *d_rmap=nullptr;
        CtxV6BatchGatheredSeqDesc* d_descs=nullptr;

        cudaMalloc(&d_q_abs, h_q_abs.size() * 2); cudaMemcpy(d_q_abs, h_q_abs.data(), h_q_abs.size() * 2, cudaMemcpyHostToDevice);
        cudaMalloc(&d_q_pe, h_q_pe.size() * 2); cudaMemcpy(d_q_pe, h_q_pe.data(), h_q_pe.size() * 2, cudaMemcpyHostToDevice);
        cudaMalloc(&d_sh0, h_shared0.size() * 2); cudaMemcpy(d_sh0, h_shared0.data(), h_shared0.size() * 2, cudaMemcpyHostToDevice);
        cudaMalloc(&d_st0, h_st0.size() * 2); cudaMemcpy(d_st0, h_st0.data(), h_st0.size() * 2, cudaMemcpyHostToDevice);
        cudaMalloc(&d_pr1, h_perrow1.size() * 2); cudaMemcpy(d_pr1, h_perrow1.data(), h_perrow1.size() * 2, cudaMemcpyHostToDevice);
        cudaMalloc(&d_u2,  h_uniq2.size() * 2); cudaMemcpy(d_u2, h_uniq2.data(), h_uniq2.size() * 2, cudaMemcpyHostToDevice);
        cudaMalloc(&d_st2, h_st2.size() * 2); cudaMemcpy(d_st2, h_st2.data(), h_st2.size() * 2, cudaMemcpyHostToDevice);
        cudaMalloc(&d_cnt1, 8); cudaMemcpy(d_cnt1, h_cnt1.data(), 8, cudaMemcpyHostToDevice);
        cudaMalloc(&d_sl2, h_slots2.size() * 4); cudaMemcpy(d_sl2, h_slots2.data(), h_slots2.size() * 4, cudaMemcpyHostToDevice);
        cudaMalloc(&d_cnt2, 12); cudaMemcpy(d_cnt2, h_cnt2.data(), 12, cudaMemcpyHostToDevice);
        cudaMalloc(&d_out, TOTAL_ROWS * 16u * 512u * 2);

        CtxV6BatchGatheredSeqDesc h_descs[NUM_SEQS] = {};
        h_descs[0] = {d_sh0, d_st0,   nullptr, nullptr, nullptr, 0u, 2u, 120u, 2u, 0u,      CTX_V6_GATH_SHARED_PLUS_STAGED};
        h_descs[1] = {d_pr1, nullptr, nullptr, d_cnt1,  nullptr, 2u, 2u, 0u,   0u, KEEP_K1, CTX_V6_GATH_PER_ROW};
        h_descs[2] = {d_u2,  d_st2,   d_sl2,   d_cnt2,  nullptr, 4u, 3u, U_CAP,3u, KEEP_K2, CTX_V6_GATH_UNIQUE_INDEXED};
        uint32_t h_rmap[TOTAL_ROWS] = {0u, 0u, 1u, 1u, 2u, 2u, 2u};
        cudaMalloc(&d_descs, sizeof(h_descs)); cudaMemcpy(d_descs, h_descs, sizeof(h_descs), cudaMemcpyHostToDevice);
        cudaMalloc(&d_rmap, sizeof(h_rmap));   cudaMemcpy(d_rmap, h_rmap, sizeof(h_rmap), cudaMemcpyHostToDevice);

        CtxV6MlaScratch mla_sc{};
        if (ctx_v6_mla_scratch_init(TOTAL_ROWS, &mla_sc) != KIMI_FAST_OK) return false;
        if (ctx_v6_mla_attend_gathered_batched(
                d_descs, d_rmap, NUM_SEQS, TOTAL_ROWS, 128u,
                &mla_sc, d_q_abs, d_q_pe, d_out, 0) != KIMI_FAST_OK) {
            std::fprintf(stderr, "FAIL: 6b ctx_v6_mla_attend_gathered_batched failed!\n");
            return false;
        }
        cudaDeviceSynchronize();
        std::vector<uint16_t> ho(TOTAL_ROWS * 16u * 512u);
        cudaMemcpy(ho.data(), d_out, ho.size() * 2, cudaMemcpyDeviceToHost);

        float max_err = 0.0f;
        for (uint32_t r = 0u; r < TOTAL_ROWS; r++) {
            std::vector<const uint16_t*> kvs;
            if (r < 2u) {
                for (uint32_t k = 0u; k < 120u; k++) kvs.push_back(h_shared0.data() + k * 576u);
                for (uint32_t s = 0u; s <= r; s++) kvs.push_back(h_st0.data() + s * 576u);
            } else if (r < 4u) {
                uint32_t rs = r - 2u;
                for (uint32_t k = 0u; k < h_cnt1[rs]; k++) {
                    kvs.push_back(h_perrow1.data() + (rs * KEEP_K1 + k) * 576u);
                }
            } else {
                uint32_t rs = r - 4u;
                for (uint32_t k = 0u; k < h_cnt2[rs]; k++) {
                    uint32_t sl = h_slots2[rs * KEEP_K2 + k];
                    if (sl == CTX_V6_INVALID_SLOT) continue;
                    if (sl & CTX_V6_STAGED_BIT) kvs.push_back(h_st2.data() + (sl & 0x7FFFFFFFu) * 576u);
                    else kvs.push_back(h_uniq2.data() + sl * 576u);
                }
            }
            std::vector<float> cpu_ref;
            cpu_mla_attend_row(h_q_abs.data() + r * 16u * 512u, h_q_pe.data() + r * 16u * 64u, kvs, cpu_ref);
            for (uint32_t i = 0u; i < 16u * 512u; i++) {
                max_err = std::max(max_err, std::fabs(bf16_to_f32(ho[r * 16u * 512u + i]) - cpu_ref[i]));
            }
        }
        ctx_v6_mla_scratch_free(&mla_sc);
        cudaFree(d_q_abs); cudaFree(d_q_pe); cudaFree(d_sh0); cudaFree(d_st0); cudaFree(d_pr1);
        cudaFree(d_u2); cudaFree(d_st2); cudaFree(d_cnt1); cudaFree(d_sl2); cudaFree(d_cnt2);
        cudaFree(d_rmap); cudaFree(d_descs); cudaFree(d_out);
        if (max_err > 2e-3f) {
            std::fprintf(stderr, "FAIL: 6b gathered batched parity max_err=%.6f\n", max_err);
            return false;
        }
        std::printf("  [PASS] 6b. Batched Gathered + Unique-Indexed MLA (all 3 modes): max_err=%.6f!\n",
                    max_err);
    }

    // Part C: [TEST 6c] Strided Single-Seq & Batched Multi-Seq Exact DSA Top-2048 (SpecTree + Mixed!)
    {
        const uint32_t NUM_SEQS = 4u;
        const uint32_t TOTAL_ROWS = 9u;
        const uint32_t NUM_LAYERS = 2u;
        const uint32_t TOTAL_PHYS_PAGES = 48u;
        const uint32_t KEEP_K = 2048u;
        const uint64_t ONE_PAGE_ELEMS = uint64_t(CTX_V6_PAGE_TOKENS) * CTX_V6_DSA_DIM;
        const uint64_t STRIDE_ELEMS = NUM_LAYERS * ONE_PAGE_ELEMS;

        std::vector<uint16_t> h_slab(TOTAL_PHYS_PAGES * STRIDE_ELEMS, 0u);
        for (uint32_t p = 0u; p < TOTAL_PHYS_PAGES; p++) {
            for (uint32_t t = 0u; t < CTX_V6_PAGE_TOKENS; t++) {
                uint64_t base = uint64_t(p) * STRIDE_ELEMS + ONE_PAGE_ELEMS + uint64_t(t) * CTX_V6_DSA_DIM;
                for (uint32_t d = 0u; d < CTX_V6_DSA_DIM; d++) {
                    h_slab[base + d] = f32_to_bf16(rng.uniform_signed(0.25f));
                }
            }
        }

        std::vector<uint16_t> h_q_idx(TOTAL_ROWS * 32u * 128u);
        std::vector<uint16_t> h_w_bf16(TOTAL_ROWS * 32u);
        std::vector<float>    h_w_f32(TOTAL_ROWS * 32u);
        for (auto& v : h_q_idx) v = f32_to_bf16(rng.uniform_signed(0.25f));
        for (size_t i = 0; i < h_w_bf16.size(); i++) {
            float w = rng.uniform_signed(0.5f);
            h_w_bf16[i] = f32_to_bf16(w);
            h_w_f32[i]  = bf16_to_f32(h_w_bf16[i]);
        }

        // SpecTree seq0 (committed=2700, 11 logical pages, scrambled phys + owned subset? No, world=1 for exact ctx_v6 parity, plus seq3 world=2/stride)
        const uint32_t COMMIT0 = 2700u; // 11 pages
        const uint32_t COMMIT2 = 600u;  // 3 pages (n_valid <= 2048 all_fit test!)
        const uint32_t COMMIT3 = 2600u; // 11 pages (include_staged=0)
        std::vector<uint32_t> h_lpt0(11u), h_own0(11u), h_lpt2(3u), h_lpt3(11u), h_own3(6u);
        for (uint32_t lp = 0u; lp < 11u; lp++) {
            h_lpt0[lp] = (lp * 3u + 5u) % 24u; // permutation/injection into 0..23
            h_own0[lp] = lp;
        }
        // Wait: ensure distinct physical pages for lpt0[0..10]! 3 is coprime to 24? gcd(3,24)=3! Use *5 + 1 % 23!
        for (uint32_t lp = 0u; lp < 11u; lp++) h_lpt0[lp] = (lp * 5u + 1u) % 23u;
        for (uint32_t lp = 0u; lp < 3u; lp++)  h_lpt2[lp] = 24u + lp;
        for (uint32_t lp = 0u; lp < 11u; lp++) h_lpt3[lp] = ((lp & 1u) == 0u) ? (30u + (lp >> 1)) : CTX_V6_INVALID_SLOT;
        for (uint32_t j = 0u; j < 6u; j++)   h_own3[j]  = j * 2u;

        std::vector<uint16_t> h_st0(3u * 128u), h_st2(2u * 128u);
        for (auto& v : h_st0) v = f32_to_bf16(rng.uniform_signed(0.25f));
        for (auto& v : h_st2) v = f32_to_bf16(rng.uniform_signed(0.25f));
        std::vector<uint32_t> h_mask0 = {0x1u, 0x3u, 0x5u};
        std::vector<uint32_t> h_dep0  = {0u, 2u, 1u}; // intentionally scrambled depth order!

        // Build contiguous CtxV6LayerPool ref for seq0 -> ctx_v6_dsa_select_topk parity!
        CtxV6PoolConfig pcfg0{COMMIT0 + 16u, 0u, 1u, 0u};
        CtxV6LayerPool pool0{};
        CtxV6DsaScratch ref_sc{};
        if (ctx_v6_pool_init(&pcfg0, &pool0) != KIMI_FAST_OK ||
            ctx_v6_dsa_scratch_init(pool0.max_local_pages, 3u, &ref_sc) != KIMI_FAST_OK) {
            return false;
        }
        std::vector<uint16_t> h_flat0(COMMIT0 * 128u);
        for (uint32_t p = 0u; p < COMMIT0; p++) {
            uint32_t phys = h_lpt0[p >> 8];
            uint32_t off  = p & 255u;
            std::memcpy(&h_flat0[p * 128u],
                        &h_slab[uint64_t(phys) * STRIDE_ELEMS + ONE_PAGE_ELEMS + uint64_t(off) * 128u],
                        128u * 2);
        }
        __nv_bfloat16* d_flat0 = nullptr;
        cudaMalloc(&d_flat0, h_flat0.size() * 2);
        cudaMemcpy(d_flat0, h_flat0.data(), h_flat0.size() * 2, cudaMemcpyHostToDevice);
        ctx_v6_dsa_ingest_committed(&pool0, d_flat0, 0u, COMMIT0, 0);
        cudaFree(d_flat0);

        __nv_bfloat16 *d_slab=nullptr, *d_q=nullptr, *d_wbf16=nullptr, *d_st0=nullptr, *d_st2=nullptr;
        float* d_wf32 = nullptr;
        uint32_t *d_lpt0=nullptr, *d_own0=nullptr, *d_lpt2=nullptr, *d_lpt3=nullptr, *d_own3=nullptr;
        uint32_t *d_mask0=nullptr, *d_dep0=nullptr, *d_rmap=nullptr;
        CtxV6BatchDsaSeqDesc* d_descs = nullptr;

        cudaMalloc(&d_slab, h_slab.size() * 2);  cudaMemcpy(d_slab, h_slab.data(), h_slab.size() * 2, cudaMemcpyHostToDevice);
        cudaMalloc(&d_q, h_q_idx.size() * 2);    cudaMemcpy(d_q, h_q_idx.data(), h_q_idx.size() * 2, cudaMemcpyHostToDevice);
        cudaMalloc(&d_wbf16, h_w_bf16.size() * 2); cudaMemcpy(d_wbf16, h_w_bf16.data(), h_w_bf16.size() * 2, cudaMemcpyHostToDevice);
        cudaMalloc(&d_wf32, h_w_f32.size() * 4); cudaMemcpy(d_wf32, h_w_f32.data(), h_w_f32.size() * 4, cudaMemcpyHostToDevice);
        cudaMalloc(&d_st0, h_st0.size() * 2);    cudaMemcpy(d_st0, h_st0.data(), h_st0.size() * 2, cudaMemcpyHostToDevice);
        cudaMalloc(&d_st2, h_st2.size() * 2);    cudaMemcpy(d_st2, h_st2.data(), h_st2.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(pool0.d_stage_dsa, d_st0, h_st0.size() * 2, cudaMemcpyDeviceToDevice);
        pool0.staged_dsa_count = 3u;

        cudaMalloc(&d_lpt0, h_lpt0.size() * 4);  cudaMemcpy(d_lpt0, h_lpt0.data(), h_lpt0.size() * 4, cudaMemcpyHostToDevice);
        cudaMalloc(&d_own0, h_own0.size() * 4);  cudaMemcpy(d_own0, h_own0.data(), h_own0.size() * 4, cudaMemcpyHostToDevice);
        cudaMalloc(&d_lpt2, h_lpt2.size() * 4);  cudaMemcpy(d_lpt2, h_lpt2.data(), h_lpt2.size() * 4, cudaMemcpyHostToDevice);
        cudaMalloc(&d_lpt3, h_lpt3.size() * 4);  cudaMemcpy(d_lpt3, h_lpt3.data(), h_lpt3.size() * 4, cudaMemcpyHostToDevice);
        cudaMalloc(&d_own3, h_own3.size() * 4);  cudaMemcpy(d_own3, h_own3.data(), h_own3.size() * 4, cudaMemcpyHostToDevice);
        cudaMalloc(&d_mask0, h_mask0.size() * 4); cudaMemcpy(d_mask0, h_mask0.data(), h_mask0.size() * 4, cudaMemcpyHostToDevice);
        cudaMalloc(&d_dep0, h_dep0.size() * 4);  cudaMemcpy(d_dep0, h_dep0.data(), h_dep0.size() * 4, cudaMemcpyHostToDevice);

        const uint32_t MAX_BLKS = 12u;
        const uint32_t MAX_KEYS_CAP = MAX_BLKS * CTX_V6_PAGE_TOKENS;
        float *d_scr_s=nullptr, *d_ref_sc=nullptr, *d_sng_sc=nullptr, *d_bat_sc=nullptr;
        uint32_t *d_scr_p=nullptr, *d_scr_sl=nullptr, *d_hist=nullptr, *d_meta=nullptr;
        uint32_t *d_ref_sl=nullptr, *d_ref_p=nullptr, *d_ref_c=nullptr;
        uint32_t *d_sng_sl=nullptr, *d_sng_p=nullptr, *d_sng_c=nullptr;
        uint32_t *d_bat_sl=nullptr, *d_bat_p=nullptr, *d_bat_c=nullptr;
        cudaMalloc(&d_scr_s,  TOTAL_ROWS * MAX_KEYS_CAP * 4);
        cudaMalloc(&d_scr_p,  TOTAL_ROWS * MAX_KEYS_CAP * 4);
        cudaMalloc(&d_scr_sl, TOTAL_ROWS * MAX_KEYS_CAP * 4);
        cudaMalloc(&d_hist,   TOTAL_ROWS * 2048u * 4);
        cudaMalloc(&d_meta,   TOTAL_ROWS * 4u * 4);
        cudaMalloc(&d_ref_sl, 3u * KEEP_K * 4); cudaMalloc(&d_ref_p, 3u * KEEP_K * 4);
        cudaMalloc(&d_ref_sc, 3u * KEEP_K * 4); cudaMalloc(&d_ref_c, 3u * 4);
        cudaMalloc(&d_sng_sl, TOTAL_ROWS * KEEP_K * 4); cudaMalloc(&d_sng_p, TOTAL_ROWS * KEEP_K * 4);
        cudaMalloc(&d_sng_sc, TOTAL_ROWS * KEEP_K * 4); cudaMalloc(&d_sng_c, TOTAL_ROWS * 4);
        cudaMalloc(&d_bat_sl, TOTAL_ROWS * KEEP_K * 4); cudaMalloc(&d_bat_p, TOTAL_ROWS * KEEP_K * 4);
        cudaMalloc(&d_bat_sc, TOTAL_ROWS * KEEP_K * 4); cudaMalloc(&d_bat_c, TOTAL_ROWS * 4);

        const __nv_bfloat16* layer_base = d_slab + ONE_PAGE_ELEMS;

        // 1) Reference ctx_v6_dsa_select_topk on seq0 (rows 0..2)
        if (ctx_v6_dsa_select_topk(
                &pool0, &ref_sc, d_q, d_wbf16, nullptr, d_mask0, d_dep0,
                3u, KEEP_K, 1u, 0u, d_ref_sl, d_ref_p, d_ref_sc, d_ref_c, nullptr, 0) != KIMI_FAST_OK) {
            std::fprintf(stderr, "FAIL: 6c ctx_v6_dsa_select_topk ref failed!\n");
            return false;
        }

        // 2) Single-seq strided calls on seq0 (rows 0..2), seq2 (rows 5..6), seq3 (rows 7..8)
        if (ctx_v6_dsa_select_topk_strided(
                layer_base, STRIDE_ELEMS, TOTAL_PHYS_PAGES, d_lpt0, 11u, d_own0, 11u, COMMIT0,
                d_st0, 3u, 1u, d_q, d_wbf16, nullptr, d_mask0, d_dep0, 3u, KEEP_K,
                d_scr_s, d_scr_p, d_scr_sl, MAX_KEYS_CAP, d_hist, d_meta,
                d_sng_sl, d_sng_p, d_sng_sc, d_sng_c, 0) != KIMI_FAST_OK ||
            ctx_v6_dsa_select_topk_strided(
                layer_base, STRIDE_ELEMS, TOTAL_PHYS_PAGES, d_lpt2, 3u, nullptr, 3u, COMMIT2,
                d_st2, 2u, 1u, d_q + 5u * 32u * 128u, d_wbf16 + 5u * 32u, nullptr, nullptr, nullptr, 2u, KEEP_K,
                d_scr_s, d_scr_p, d_scr_sl, MAX_KEYS_CAP, d_hist, d_meta,
                d_sng_sl + 5u * KEEP_K, d_sng_p + 5u * KEEP_K, d_sng_sc + 5u * KEEP_K, d_sng_c + 5u, 0) != KIMI_FAST_OK ||
            ctx_v6_dsa_select_topk_strided(
                layer_base, STRIDE_ELEMS, TOTAL_PHYS_PAGES, d_lpt3, 11u, d_own3, 6u, COMMIT3,
                nullptr, 0u, 0u, d_q + 7u * 32u * 128u, d_wbf16 + 7u * 32u, nullptr, nullptr, nullptr, 2u, KEEP_K,
                d_scr_s, d_scr_p, d_scr_sl, MAX_KEYS_CAP, d_hist, d_meta,
                d_sng_sl + 7u * KEEP_K, d_sng_p + 7u * KEEP_K, d_sng_sc + 7u * KEEP_K, d_sng_c + 7u, 0) != KIMI_FAST_OK) {
            std::fprintf(stderr, "FAIL: 6c ctx_v6_dsa_select_topk_strided failed!\n");
            return false;
        }

        // 3) Batched multi-seq call across all 4 seqs (9 rows)
        CtxV6BatchDsaSeqDesc h_descs[NUM_SEQS] = {};
        h_descs[0] = {d_lpt0, d_own0,  d_st0,   d_mask0, d_dep0,  0u, 3u, 11u, 11u, COMMIT0, 3u, 1u, 1u};
        h_descs[1] = {nullptr,nullptr, nullptr, nullptr, nullptr, 3u, 2u, 0u,  0u,  0u,      0u, 0u, 0u};
        h_descs[2] = {d_lpt2, nullptr, d_st2,   nullptr, nullptr, 5u, 2u, 3u,  3u,  COMMIT2, 2u, 1u, 1u};
        h_descs[3] = {d_lpt3, d_own3,  nullptr, nullptr, nullptr, 7u, 2u, 11u, 6u,  COMMIT3, 0u, 0u, 1u};
        uint32_t h_rmap[TOTAL_ROWS] = {0u, 0u, 0u, 1u, 1u, 2u, 2u, 3u, 3u};
        cudaMalloc(&d_descs, sizeof(h_descs)); cudaMemcpy(d_descs, h_descs, sizeof(h_descs), cudaMemcpyHostToDevice);
        cudaMalloc(&d_rmap, sizeof(h_rmap));   cudaMemcpy(d_rmap, h_rmap, sizeof(h_rmap), cudaMemcpyHostToDevice);

        if (ctx_v6_dsa_select_topk_strided_batched(
                layer_base, STRIDE_ELEMS, TOTAL_PHYS_PAGES, d_descs, d_rmap, NUM_SEQS, TOTAL_ROWS, MAX_BLKS,
                d_q, d_wbf16, nullptr, KEEP_K,
                d_scr_s, d_scr_p, d_scr_sl, MAX_KEYS_CAP, d_hist, d_meta,
                d_bat_sl, d_bat_p, d_bat_sc, d_bat_c, 0) != KIMI_FAST_OK) {
            std::fprintf(stderr, "FAIL: 6c ctx_v6_dsa_select_topk_strided_batched failed!\n");
            return false;
        }
        cudaDeviceSynchronize();

        std::vector<uint32_t> h_rc(3u), h_sc(TOTAL_ROWS), h_bc(TOTAL_ROWS);
        std::vector<uint32_t> h_rsl(3u * KEEP_K), h_ssl(TOTAL_ROWS * KEEP_K), h_bsl(TOTAL_ROWS * KEEP_K);
        std::vector<uint32_t> h_rp(3u * KEEP_K),  h_sp(TOTAL_ROWS * KEEP_K),  h_bp(TOTAL_ROWS * KEEP_K);
        std::vector<float>    h_rs(3u * KEEP_K),  h_ss(TOTAL_ROWS * KEEP_K),  h_bs(TOTAL_ROWS * KEEP_K);
        cudaMemcpy(h_rc.data(),  d_ref_c,  h_rc.size() * 4,  cudaMemcpyDeviceToHost);
        cudaMemcpy(h_rsl.data(), d_ref_sl, h_rsl.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_rp.data(),  d_ref_p,  h_rp.size() * 4,  cudaMemcpyDeviceToHost);
        cudaMemcpy(h_rs.data(),  d_ref_sc, h_rs.size() * 4,  cudaMemcpyDeviceToHost);
        cudaMemcpy(h_sc.data(),  d_sng_c,  h_sc.size() * 4,  cudaMemcpyDeviceToHost);
        cudaMemcpy(h_ssl.data(), d_sng_sl, h_ssl.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_sp.data(),  d_sng_p,  h_sp.size() * 4,  cudaMemcpyDeviceToHost);
        cudaMemcpy(h_ss.data(),  d_sng_sc, h_ss.size() * 4,  cudaMemcpyDeviceToHost);
        cudaMemcpy(h_bc.data(),  d_bat_c,  h_bc.size() * 4,  cudaMemcpyDeviceToHost);
        cudaMemcpy(h_bsl.data(), d_bat_sl, h_bsl.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_bp.data(),  d_bat_p,  h_bp.size() * 4,  cudaMemcpyDeviceToHost);
        cudaMemcpy(h_bs.data(),  d_bat_sc, h_bs.size() * 4,  cudaMemcpyDeviceToHost);

        uint32_t diffs_ref = 0u, diffs_bat = 0u;
        for (uint32_t r = 0u; r < 3u; r++) {
            if (h_rc[r] != h_sc[r]) diffs_ref++;
            for (uint32_t k = 0u; k < h_rc[r]; k++) {
                size_t idx = size_t(r) * KEEP_K + k;
                if (h_rsl[idx] != h_ssl[idx] || h_rp[idx] != h_sp[idx] || h_rs[idx] != h_ss[idx]) {
                    diffs_ref++;
                }
            }
        }
        if (h_bc[3] != 0u || h_bc[4] != 0u) diffs_bat++;
        for (uint32_t r : {0u, 1u, 2u, 5u, 6u, 7u, 8u}) {
            if (h_bc[r] != h_sc[r]) diffs_bat++;
            for (uint32_t k = 0u; k < h_sc[r]; k++) {
                size_t idx = size_t(r) * KEEP_K + k;
                if (h_bsl[idx] != h_ssl[idx] || h_bp[idx] != h_sp[idx] || h_bs[idx] != h_ss[idx]) {
                    diffs_bat++;
                }
            }
        }

        ctx_v6_dsa_scratch_free(&ref_sc);
        ctx_v6_pool_free(&pool0);
        cudaFree(d_slab); cudaFree(d_q); cudaFree(d_wbf16); cudaFree(d_wf32);
        cudaFree(d_st0); cudaFree(d_st2);
        cudaFree(d_lpt0); cudaFree(d_own0); cudaFree(d_lpt2); cudaFree(d_lpt3); cudaFree(d_own3);
        cudaFree(d_mask0); cudaFree(d_dep0); cudaFree(d_rmap); cudaFree(d_descs);
        cudaFree(d_scr_s); cudaFree(d_scr_p); cudaFree(d_scr_sl); cudaFree(d_hist); cudaFree(d_meta);
        cudaFree(d_ref_sl); cudaFree(d_ref_p); cudaFree(d_ref_sc); cudaFree(d_ref_c);
        cudaFree(d_sng_sl); cudaFree(d_sng_p); cudaFree(d_sng_sc); cudaFree(d_sng_c);
        cudaFree(d_bat_sl); cudaFree(d_bat_p); cudaFree(d_bat_sc); cudaFree(d_bat_c);

        if (diffs_ref != 0u || diffs_bat != 0u) {
            std::fprintf(stderr, "FAIL: 6c strided DSA parity diffs_ref=%u diffs_bat=%u!\n",
                         diffs_ref, diffs_bat);
            return false;
        }
        std::printf("  [PASS] 6c. Strided Single & Batched Multi-Seq DSA (SpecTree + all_fit + mixed): 0 diffs!\n");
    }
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    const char* layer3_path = (argc > 1)
        ? argv[1]
        : "/path/to/models/Kimi-K3.1-Pro-exlr8-k1p5/dense/exlr8-dense-003.safetensors";

    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);
    std::printf("Device 0: %s (sm_%d%d, %d SMs, %.1f GB)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                double(prop.totalGlobalMem) / double(1ull << 30));

    if (!test_real_layer3_parity(layer3_path)) return 1;
    if (!test_exact_ties_and_sharded_1m()) return 1;
    if (!test_certified_pruning_oracle()) return 1;
    if (!test_tree_mla_and_commit()) return 1;
    if (!test_batched_multi_seq_mla()) return 1;
    if (!test_commit_sub_bounds()) return 1;
    bench_gb10_latency_table();

    std::printf("\nALL CTX_V6 TESTS PASSED!\n");
    return 0;
}
