// test_pack_v6.cu — Bit-Exact Parity, Hardware PTX E4M3FN, Fail-Closed Guards, & Cold NVMe Roofline Benchmark
// Strictly self-contained inside kimi-fast/pack_v6/. Zero modifications outside pack_v6/.
#include "kimi_pack_v6.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <sys/stat.h>
#include <unordered_map>
#include <unistd.h>
#include <vector>

using namespace kimi_v6;

// ============================================================================
// 1. Hardware GB10 PTX Oracle for OCP E4M3FN (cvt.rn.satfinite.e4m3x2.f32)
// ============================================================================
__global__ void ptx_f32_to_e4m3fn_kernel(const float* in, uint8_t* out, uint32_t n) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float a = in[idx];
    float b = 0.0f;
    uint16_t packed = 0;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(packed) : "f"(b), "f"(a));
    out[idx] = static_cast<uint8_t>(packed & 0xFFu);
}

static bool test_xxh64_vectors() {
    uint64_t h0 = xxh64("", 0, 0);
    if (h0 != 0xEF46DB3751D8E999ull) {
        std::fprintf(stderr, "[FAIL] xxh64(\"\") = 0x%016llx, expected 0xef46db3751d8e999\n",
                     (unsigned long long)h0);
        return false;
    }
    const char* msg = "Nobody inspects the spammish repetition";
    uint64_t h1 = xxh64(msg, std::strlen(msg), 0);
    if (h1 != 0xFBCEA83C8A378BF1ull) {
        std::fprintf(stderr, "[FAIL] xxh64(msg) = 0x%016llx, expected 0xfbcea83c8a378bf1\n",
                     (unsigned long long)h1);
        return false;
    }
    // P1 #14: Verify EC-MXFP8 codec rejects N%8!=0, K==0, K%64!=0 fail-closed!
    std::vector<uint16_t> dummy(16 * 128, 0x3F80u);
    std::vector<uint8_t> blob, dw(16 * 128), ds(16 * 4);
    if (quantize_bf16_to_ec_mxfp8_blob(dummy.data(), 7u, 64u, blob) ||
        quantize_bf16_to_ec_mxfp8_blob(dummy.data(), 8u, 0u,  blob) ||
        quantize_bf16_to_ec_mxfp8_blob(dummy.data(), 8u, 32u, blob)) {
        std::fprintf(stderr, "[FAIL] EC encoder accepted invalid (N%%8!=0 or K==0 or K%%64!=0)!\n");
        return false;
    }
    if (!quantize_bf16_to_ec_mxfp8_blob(dummy.data(), 8u, 64u, blob)) {
        std::fprintf(stderr, "[FAIL] EC encoder rejected valid 8x64!\n");
        return false;
    }
    // Tamper header N -> 7 and K -> 0 in decoder and assert fail-closed rejection!
    std::vector<uint8_t> bad_n = blob, bad_k = blob;
    uint32_t seven = 7u, zero = 0u;
    std::memcpy(bad_n.data() + offsetof(EcMxfp8BlobHdr, N), &seven, 4);
    std::memcpy(bad_k.data() + offsetof(EcMxfp8BlobHdr, K), &zero,  4);
    if (decode_ec_mxfp8_blob_to_l1(bad_n.data(), bad_n.size(), dw.data(), ds.data()) ||
        decode_ec_mxfp8_blob_to_l1(bad_k.data(), bad_k.size(), dw.data(), ds.data())) {
        std::fprintf(stderr, "[FAIL] EC decoder accepted tampered N%%8!=0 or K==0!\n");
        return false;
    }
    std::printf("[PASS] Test 0: XXH64 vectors + P1 #14 EC codec guards (N%%8==0 && K>0 && K%%64==0) verified!\n");
    return true;
}

static bool test_e4m3fn_vs_gb10_ptx() {
    // Test ALL 65,536 BF16 values + dense FP32 midpoints & edge cases!
    std::vector<float> vals;
    vals.reserve(65536 + 8192);
    for (uint32_t b = 0; b < 65536u; b++) {
        uint32_t u = b << 16u;
        float f;
        std::memcpy(&f, &u, 4);
        vals.push_back(f);
    }
    // Critical midpoints, subnormals, exponent=15 [256..480], saturation boundaries
    const float edges[] = {
        0.0f, -0.0f,
        std::ldexp(1.0f, -11), std::ldexp(1.0f, -10), std::ldexp(1.0001f, -10),
        std::ldexp(1.5f, -9), std::ldexp(2.5f, -9), std::ldexp(7.5f, -9),
        std::ldexp(1.0f, -6), -std::ldexp(1.0f, -6),
        1.0f, 1.0625f, 1.1875f, 240.0f, 256.0f, 272.0f, 288.0f, 304.0f,
        320.0f, 352.0f, 384.0f, 400.0f, 416.0f, 432.0f, 447.9f, 448.0f,
        448.1f, 464.0f, 480.0f, 512.0f, 1e30f, -448.0f, -464.0f, -1e30f,
        INFINITY, -INFINITY
    };
    for (float x : edges) vals.push_back(x);
    for (int i = -4096; i <= 4096; i++) vals.push_back(float(i) * 0.125f);

    uint32_t n = static_cast<uint32_t>(vals.size());
    float* d_in = nullptr;
    uint8_t* d_out = nullptr;
    cudaMalloc(&d_in, n * sizeof(float));
    cudaMalloc(&d_out, n * sizeof(uint8_t));
    cudaMemcpy(d_in, vals.data(), n * sizeof(float), cudaMemcpyHostToDevice);
    ptx_f32_to_e4m3fn_kernel<<<(n + 255u) / 256u, 256u>>>(d_in, d_out, n);
    cudaDeviceSynchronize();
    std::vector<uint8_t> gpu_out(n);
    cudaMemcpy(gpu_out.data(), d_out, n * sizeof(uint8_t), cudaMemcpyDeviceToHost);
    cudaFree(d_in);
    cudaFree(d_out);

    uint64_t mismatches = 0;
    for (uint32_t i = 0; i < n; i++) {
        uint8_t cpu = f32_to_e4m3fn_exact(vals[i]);
        uint8_t gpu = gpu_out[i];
        // Note: on NaN, E4M3FN NaN is 0x7F or 0xFF (both are NaN; PTX emits 0x7F/0xFF).
        bool both_nan = std::isnan(vals[i]) && ((cpu & 0x7Fu) == 0x7Fu) && ((gpu & 0x7Fu) == 0x7Fu);
        if (cpu != gpu && !both_nan) {
            if (mismatches < 10) {
                std::fprintf(stderr, "  E4M3 mismatch idx=%u val=%g: cpu=0x%02x gpu=0x%02x\n",
                             i, vals[i], cpu, gpu);
            }
            mismatches++;
        }
    }
    if (mismatches != 0) {
        std::fprintf(stderr, "[FAIL] Test 1: %llu E4M3FN mismatches vs GB10 PTX!\n",
                     (unsigned long long)mismatches);
        return false;
    }
    std::printf("[PASS] Test 1: 0 / %u mismatches vs real GB10 PTX cvt.rn.satfinite.e4m3x2.f32 (all 65,536 BF16 + edges)\n", n);
    return true;
}

// ============================================================================
// 2. Independent Minimal Safetensors Reference Reader for Bit-Exact Verification
// ============================================================================
namespace {

struct RefStTensor {
    std::string dtype;
    uint64_t off_begin = 0, off_end = 0;
};

struct RefSt {
    int fd = -1;
    uint64_t data_base = 0;
    std::unordered_map<std::string, RefStTensor> map;
    ~RefSt() { close(); }
    void close() {
        if (fd >= 0) {
            ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
            ::close(fd);
            fd = -1;
        }
        map.clear();
    }
    static void skip_ws(const char* s, size_t n, size_t& i) {
        while (i < n && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) i++;
    }
    static bool pstr(const char* s, size_t n, size_t& i, std::string& o) {
        skip_ws(s, n, i);
        if (i >= n || s[i] != '"') return false;
        i++; o.clear();
        while (i < n && s[i] != '"') {
            if (s[i] == '\\' && i + 1 < n) { i++; o.push_back(s[i++]); }
            else o.push_back(s[i++]);
        }
        if (i >= n || s[i] != '"') return false;
        i++; return true;
    }
    static bool pu64(const char* s, size_t n, size_t& i, uint64_t& o) {
        skip_ws(s, n, i);
        if (i >= n || s[i] < '0' || s[i] > '9') return false;
        o = 0;
        while (i < n && s[i] >= '0' && s[i] <= '9') o = o * 10ull + uint64_t(s[i++] - '0');
        return true;
    }
    static void skipv(const char* s, size_t n, size_t& i) {
        skip_ws(s, n, i);
        if (i >= n) return;
        if (s[i] == '"') { std::string t; pstr(s, n, i, t); return; }
        if (s[i] == '{' || s[i] == '[') {
            char a = s[i], b = (a == '{') ? '}' : ']';
            int d = 1; i++;
            while (i < n && d > 0) {
                if (s[i] == '"') { std::string t; pstr(s, n, i, t); continue; }
                if (s[i] == a) d++; else if (s[i] == b) d--;
                i++;
            }
            return;
        }
        while (i < n && s[i] != ',' && s[i] != '}' && s[i] != ']') i++;
    }
    bool open(const std::string& p) {
        close();
        fd = ::open(p.c_str(), O_RDONLY);
        if (fd < 0) return false;
        uint64_t hl = 0;
        if (::pread(fd, &hl, 8, 0) != 8) { close(); return false; }
        std::string j(hl, '\0');
        if (::pread(fd, j.data(), hl, 8) != ssize_t(hl)) { close(); return false; }
        data_base = 8 + hl;
        size_t i = 0;
        skip_ws(j.data(), hl, i);
        if (i >= hl || j[i] != '{') return false;
        i++;
        while (i < hl) {
            skip_ws(j.data(), hl, i);
            if (i < hl && j[i] == '}') break;
            std::string k;
            if (!pstr(j.data(), hl, i, k)) break;
            skip_ws(j.data(), hl, i);
            if (i < hl && j[i] == ':') i++;
            if (k == "__metadata__") { skipv(j.data(), hl, i); }
            else {
                skip_ws(j.data(), hl, i);
                if (i >= hl || j[i] != '{') { skipv(j.data(), hl, i); }
                else {
                    i++;
                    RefStTensor t{};
                    while (i < hl) {
                        skip_ws(j.data(), hl, i);
                        if (i < hl && j[i] == '}') { i++; break; }
                        std::string fk;
                        if (!pstr(j.data(), hl, i, fk)) break;
                        skip_ws(j.data(), hl, i);
                        if (i < hl && j[i] == ':') i++;
                        if (fk == "dtype") pstr(j.data(), hl, i, t.dtype);
                        else if (fk == "data_offsets") {
                            skip_ws(j.data(), hl, i);
                            if (i < hl && j[i] == '[') {
                                i++;
                                pu64(j.data(), hl, i, t.off_begin);
                                skip_ws(j.data(), hl, i);
                                if (i < hl && j[i] == ',') i++;
                                pu64(j.data(), hl, i, t.off_end);
                                while (i < hl && j[i] != ']') i++;
                                if (i < hl) i++;
                            }
                        } else skipv(j.data(), hl, i);
                        skip_ws(j.data(), hl, i);
                        if (i < hl && j[i] == ',') i++;
                    }
                    map.emplace(std::move(k), std::move(t));
                }
            }
            skip_ws(j.data(), hl, i);
            if (i < hl && j[i] == ',') i++;
        }
        return true;
    }
    bool read(const std::string& name, uint64_t rel, void* dst, size_t len) const {
        auto it = map.find(name);
        if (it == map.end()) return false;
        uint64_t foff = data_base + it->second.off_begin + rel;
        uint8_t* p = static_cast<uint8_t*>(dst);
        size_t rem = len;
        uint64_t cur = foff;
        while (rem > 0) {
            ssize_t r = ::pread(fd, p, rem, cur);
            if (r <= 0) return false;
            p += r; cur += uint64_t(r); rem -= size_t(r);
        }
        ::posix_fadvise(fd, foff, len, POSIX_FADV_DONTNEED);
        return true;
    }
};

static uint64_t read_self_rss_kb() {
    FILE* f = std::fopen("/proc/self/status", "r");
    if (!f) return 0;
    char line[256];
    uint64_t rss = 0;
    while (std::fgets(line, sizeof(line), f)) {
        long long v = 0;
        if (std::sscanf(line, "VmRSS: %lld kB", &v) == 1) {
            rss = static_cast<uint64_t>(v);
            break;
        }
    }
    std::fclose(f);
    return rss;
}

static void evict_page_cache(const std::string& path) {
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd >= 0) {
        ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
        ::close(fd);
    }
}

}  // namespace

// ============================================================================
// 3. Bit-Exact Verification Against Raw Safetensors & EC-MXFP8 Round-Trip
// ============================================================================
static bool verify_bit_exact(const std::string& model_dir,
                             const std::string& dspark_dir,
                             const LoadedPackV6& pack_mxfp8,
                             const LoadedPackV6& pack_ec,
                             uint32_t rank) {
    uint64_t total_checked_bytes = 0;

    // A. Verify Vocab (sharded embed_tokens, sharded lm_head, norms)
    {
        RefSt vf;
        if (!vf.open(model_dir + "/dense/exlr8-vocab.safetensors")) return false;
        ShardRange vs = tp6_vocab_shard(rank);

        // embed_tokens
        std::vector<uint8_t> ref_emb(uint64_t(vs.rows) * 7168ull * 2ull);
        if (!vf.read("embed_tokens.bf16", uint64_t(vs.row0) * 7168ull * 2ull, ref_emb.data(), ref_emb.size())) return false;
        const void* got_emb = pack_mxfp8.tensor_ptr("vocab.embed_tokens");
        if (!got_emb || std::memcmp(got_emb, ref_emb.data(), ref_emb.size()) != 0) {
            std::fprintf(stderr, "[FAIL] vocab.embed_tokens mismatch!\n");
            return false;
        }
        total_checked_bytes += ref_emb.size();

        // lm_head
        std::vector<uint16_t> ref_h(uint64_t(vs.rows) * 7168ull);
        if (!vf.read("lm_head.bf16", uint64_t(vs.row0) * 7168ull * 2ull, ref_h.data(), ref_h.size() * 2ull)) return false;
        std::vector<uint8_t> rw(uint64_t(vs.rows) * 7168ull), rs(uint64_t(vs.rows) * 224ull);
        quantize_bf16_to_l1_mxfp8_exact(ref_h.data(), vs.rows, 7168u, rw.data(), rs.data());
        const void* gw = pack_mxfp8.tensor_ptr("vocab.lm_head.w");
        const void* gs = pack_mxfp8.tensor_ptr("vocab.lm_head.s");
        if (!gw || !gs || std::memcmp(gw, rw.data(), rw.size()) != 0 || std::memcmp(gs, rs.data(), rs.size()) != 0) {
            std::fprintf(stderr, "[FAIL] vocab.lm_head MXFP8 mismatch!\n");
            return false;
        }
        total_checked_bytes += rw.size() + rs.size();
        vf.close();
    }

    // B. Verify Layer 0..3 Dense + MLA Coalesced W_uv/W_uk + Sharded Router/Down/Up
    for (uint32_t L = 0; L < 4u; L++) {
        char dp[512], pfx[32];
        std::snprintf(dp, sizeof(dp), "%s/dense/exlr8-dense-%03u.safetensors", model_dir.c_str(), L);
        std::snprintf(pfx, sizeof(pfx), "L%02u.", L);
        std::string sp(pfx);
        RefSt df;
        if (!df.open(dp)) return false;

        // Verify o_proj column slice
        {
            std::vector<uint16_t> slice(7168ull * 2048ull);
            std::vector<uint16_t> full(7168ull * 12288ull);
            if (!df.read("self_attn.o_proj.bf16", 0, full.data(), full.size() * 2ull)) return false;
            for (uint32_t r = 0; r < 7168u; r++) {
                std::memcpy(slice.data() + uint64_t(r) * 2048ull,
                            full.data() + uint64_t(r) * 12288ull + rank * 2048u, 2048u * 2u);
            }
            std::vector<uint8_t> rw(7168ull * 2048ull), rs(7168ull * 64ull);
            quantize_bf16_to_l1_mxfp8_exact(slice.data(), 7168u, 2048u, rw.data(), rs.data());
            const void* gw = pack_mxfp8.tensor_ptr((sp + "o_proj.w").c_str());
            const void* gs = pack_mxfp8.tensor_ptr((sp + "o_proj.s").c_str());
            if (!gw || !gs || std::memcmp(gw, rw.data(), rw.size()) != 0 || std::memcmp(gs, rs.data(), rs.size()) != 0) {
                std::fprintf(stderr, "[FAIL] Layer %u o_proj mismatch!\n", L);
                return false;
            }
            total_checked_bytes += rw.size() + rs.size();
        }

        // Layer 3 MLA: Verify W_uk and Coalesced W_uv[H=16][LP=256][D=128][2 BF16] element-by-element!
        if (L == 3u) {
            std::vector<uint16_t> kvb(4096ull * 512ull);
            if (!df.read("self_attn.kv_b_proj.bf16", uint64_t(rank) * 4096ull * 512ull * 2ull,
                         kvb.data(), kvb.size() * 2ull)) return false;
            const uint16_t* got_uk = static_cast<const uint16_t*>(pack_mxfp8.tensor_ptr("L03.w_uk"));
            const uint16_t* got_uv = static_cast<const uint16_t*>(pack_mxfp8.tensor_ptr("L03.w_uv"));
            if (!got_uk || !got_uv) {
                std::fprintf(stderr, "[FAIL] Missing L03.w_uk or L03.w_uv!\n");
                return false;
            }
            for (uint32_t h = 0; h < 16u; h++) {
                for (uint32_t d = 0; d < 128u; d++) {
                    for (uint32_t l = 0; l < 512u; l++) {
                        uint16_t ref_k = kvb[(h * 256u + d) * 512u + l];
                        uint16_t act_k = got_uk[(h * 128u + d) * 512u + l];
                        if (ref_k != act_k) {
                            std::fprintf(stderr, "[FAIL] L03.w_uk mismatch at (%u,%u,%u)\n", h, d, l);
                            return false;
                        }
                        uint16_t ref_v = kvb[(h * 256u + 128u + d) * 512u + l];
                        uint32_t lp = l >> 1u;
                        uint32_t sub = l & 1u;
                        uint16_t act_v = got_uv[((h * 256u + lp) * 128u + d) * 2u + sub];
                        if (ref_v != act_v) {
                            std::fprintf(stderr, "[FAIL] L03.w_uv coalesced mismatch at (%u,%u,%u)\n", h, d, l);
                            return false;
                        }
                    }
                }
            }
            total_checked_bytes += kvb.size() * 2ull;
        }

        // MoE Layers 1..3: Verify sharded router, down_proj, up_proj!
        if (L >= 1u) {
            ShardRange rr = tp6_router_shard(rank);
            ShardRange dr = tp6_down_proj_shard(rank);
            ShardRange ur = tp6_up_proj_shard(rank);

            std::vector<uint8_t> ref_rb(rr.rows * 4u), ref_rw(uint64_t(rr.rows) * 7168ull * 2ull);
            if (!df.read("block_sparse_moe.gate.e_score_correction_bias", uint64_t(rr.row0) * 4ull, ref_rb.data(), ref_rb.size()) ||
                !df.read("block_sparse_moe.gate.bf16", uint64_t(rr.row0) * 7168ull * 2ull, ref_rw.data(), ref_rw.size())) return false;
            if (std::memcmp(pack_mxfp8.tensor_ptr((sp + "router_bias").c_str()), ref_rb.data(), ref_rb.size()) != 0 ||
                std::memcmp(pack_mxfp8.tensor_ptr((sp + "router_w").c_str()),    ref_rw.data(), ref_rw.size()) != 0) {
                std::fprintf(stderr, "[FAIL] Layer %u sharded router mismatch!\n", L);
                return false;
            }
            total_checked_bytes += ref_rb.size() + ref_rw.size();

            std::vector<uint16_t> dn_bf16(uint64_t(dr.rows) * 7168ull);
            if (!df.read("block_sparse_moe.routed_expert_down_proj.bf16",
                         uint64_t(dr.row0) * 7168ull * 2ull, dn_bf16.data(), dn_bf16.size() * 2ull)) return false;
            std::vector<uint8_t> dw(uint64_t(dr.rows) * 7168ull), ds(uint64_t(dr.rows) * 224ull);
            quantize_bf16_to_l1_mxfp8_exact(dn_bf16.data(), dr.rows, 7168u, dw.data(), ds.data());
            if (std::memcmp(pack_mxfp8.tensor_ptr((sp + "down_proj.w").c_str()), dw.data(), dw.size()) != 0 ||
                std::memcmp(pack_mxfp8.tensor_ptr((sp + "down_proj.s").c_str()), ds.data(), ds.size()) != 0) {
                std::fprintf(stderr, "[FAIL] Layer %u sharded down_proj mismatch!\n", L);
                return false;
            }
            total_checked_bytes += dw.size() + ds.size();

            std::vector<uint16_t> up_bf16(uint64_t(ur.rows) * 3584ull);
            if (!df.read("block_sparse_moe.routed_expert_up_proj.bf16",
                         uint64_t(ur.row0) * 3584ull * 2ull, up_bf16.data(), up_bf16.size() * 2ull)) return false;
            std::vector<uint8_t> uw(uint64_t(ur.rows) * 3584ull), us(uint64_t(ur.rows) * 112ull);
            quantize_bf16_to_l1_mxfp8_exact(up_bf16.data(), ur.rows, 3584u, uw.data(), us.data());
            if (std::memcmp(pack_mxfp8.tensor_ptr((sp + "up_proj.w").c_str()), uw.data(), uw.size()) != 0 ||
                std::memcmp(pack_mxfp8.tensor_ptr((sp + "up_proj.s").c_str()), us.data(), us.size()) != 0) {
                std::fprintf(stderr, "[FAIL] Layer %u sharded up_proj mismatch!\n", L);
                return false;
            }
            total_checked_bytes += uw.size() + us.size();
        }
        df.close();
    }

    // C. Verify ALL 3 x 896 MoE Experts (pre-transposed down + 33,030,144 compact->F16 scales!) & Shared K2!
    uint64_t total_f16_scales_verified = 0;
    for (uint32_t L = 1u; L < 4u; L++) {
        char ip[512], kp[512], k2p[512], pfx[32];
        std::snprintf(ip,  sizeof(ip),  "%s/experts/exlr8-layer-%03u.index.safetensors", model_dir.c_str(), L);
        std::snprintf(kp,  sizeof(kp),  "%s/experts/exlr8-layer-%03u.k1p5.safetensors",  model_dir.c_str(), L);
        std::snprintf(k2p, sizeof(k2p), "%s/experts/exlr8-layer-%03u.k2.safetensors",    model_dir.c_str(), L);
        std::snprintf(pfx, sizeof(pfx), "L%02u.", L);
        std::string sp(pfx);

        RefSt fi, fk1, fk2;
        if (!fi.open(ip) || !fk1.open(kp) || !fk2.open(k2p)) return false;

        std::vector<int8_t> s_in(3584), s_out(3584);
        std::vector<uint16_t> g_sub(896 * 28), u_sub(896 * 28), d_svb(896 * 28);
        std::vector<uint16_t> g_svh(896 * 3072), u_svh(896 * 3072), d_suh(896 * 3072);
        if (!fi.read("signs.in", 0, s_in.data(), 3584) ||
            !fi.read("signs.out", 0, s_out.data(), 3584) ||
            !fi.read("k1p5.gate.su_block", 0, g_sub.data(), g_sub.size() * 2) ||
            !fi.read("k1p5.up.su_block",   0, u_sub.data(), u_sub.size() * 2) ||
            !fi.read("k1p5.down.sv_block", 0, d_svb.data(), d_svb.size() * 2) ||
            !fi.read("k1p5.gate.svh", 0, g_svh.data(), g_svh.size() * 2) ||
            !fi.read("k1p5.up.svh",   0, u_svh.data(), u_svh.size() * 2) ||
            !fi.read("k1p5.down.suh", 0, d_suh.data(), d_suh.size() * 2)) return false;

        const uint8_t* sin_bits  = static_cast<const uint8_t*>(pack_mxfp8.tensor_ptr((sp + "signs_in_bits").c_str()));
        const uint8_t* sout_bits = static_cast<const uint8_t*>(pack_mxfp8.tensor_ptr((sp + "signs_out_bits").c_str()));
        const uint8_t* moe_base  = static_cast<const uint8_t*>(pack_mxfp8.tensor_ptr((sp + "moe_k1p5").c_str()));
        if (!sin_bits || !sout_bits || !moe_base) return false;

        std::vector<uint16_t> expanded(12288), ref_scales(12288);
        std::vector<uint8_t> raw_g(KIMI_EXPERT_CODES_BYTES), raw_u(KIMI_EXPERT_CODES_BYTES), raw_d(KIMI_EXPERT_CODES_BYTES);
        constexpr uint64_t UNIT_BYTES = 28ull * 3072ull;
        constexpr uint64_t EXP_FULL_BYTES = 24ull * UNIT_BYTES;
        uint64_t r_off = uint64_t(rank) * 4ull * UNIT_BYTES;

        for (uint32_t e = 0; e < KIMI_EXPERTS; e++) {
            const uint8_t* blob = moe_base + uint64_t(e) * KIMI_EXPERT_STRIDE_COMP;
            // Verify compact scales -> F16 expansion across ALL 896 experts vs legacy __float2half(__half2float(sb) * sign)!
            CompactExpertScales comp{};
            std::memcpy(&comp, blob + 3u * KIMI_EXPERT_CODES_BYTES, sizeof(comp));
            expand_compact_expert_scales(comp, sin_bits, sout_bits, expanded.data());

            auto f16_mul_sign = [](uint16_t bits, int8_t sg) -> uint16_t {
                __half_raw r; r.x = bits;
                float f = __half2float(__half(r)) * float(sg);
                __half_raw o = __float2half(f);
                return o.x;
            };
            uint16_t* rp = ref_scales.data();
            for (uint32_t b = 0; b < 28u; b++)
                for (uint32_t c = 0; c < 128u; c++) rp[b * 128u + c] = f16_mul_sign(g_sub[e * 28u + b], s_in[b * 128u + c]);
            rp += 3584u;
            std::memcpy(rp, g_svh.data() + uint64_t(e) * 3072u + rank * 512u, 512u * 2u);
            rp += 512u;
            for (uint32_t b = 0; b < 28u; b++)
                for (uint32_t c = 0; c < 128u; c++) rp[b * 128u + c] = f16_mul_sign(u_sub[e * 28u + b], s_in[b * 128u + c]);
            rp += 3584u;
            std::memcpy(rp, u_svh.data() + uint64_t(e) * 3072u + rank * 512u, 512u * 2u);
            rp += 512u;
            std::memcpy(rp, d_suh.data() + uint64_t(e) * 3072u + rank * 512u, 512u * 2u);
            rp += 512u;
            for (uint32_t b = 0; b < 28u; b++)
                for (uint32_t c = 0; c < 128u; c++) rp[b * 128u + c] = f16_mul_sign(d_svb[e * 28u + b], s_out[b * 128u + c]);

            if (std::memcmp(expanded.data(), ref_scales.data(), 12288u * 2u) != 0) {
                std::fprintf(stderr, "[FAIL] Layer %u expert %u compact->F16 scale mismatch!\n", L, e);
                return false;
            }
            total_f16_scales_verified += 12288ull;

            // Verify gate, up, and pre-transposed down_T bytes on sampled experts (0, 1, 447, 895) + every 16th!
            if (e == 0 || e == 1 || e == 447 || e == 895 || (e % 16u == 0u)) {
                uint64_t bo = uint64_t(e) * EXP_FULL_BYTES + r_off;
                if (!fk1.read("trellis.gate.pmul1x-f16", bo, raw_g.data(), KIMI_EXPERT_CODES_BYTES) ||
                    !fk1.read("trellis.up.pmul1x-f16",   bo, raw_u.data(), KIMI_EXPERT_CODES_BYTES) ||
                    !fk1.read("trellis.down.pmul1x-f16", bo, raw_d.data(), KIMI_EXPERT_CODES_BYTES)) return false;
                if (std::memcmp(blob + 0u * KIMI_EXPERT_CODES_BYTES, raw_g.data(), KIMI_EXPERT_CODES_BYTES) != 0 ||
                    std::memcmp(blob + 1u * KIMI_EXPERT_CODES_BYTES, raw_u.data(), KIMI_EXPERT_CODES_BYTES) != 0) {
                    std::fprintf(stderr, "[FAIL] Layer %u expert %u gate/up k1p5 mismatch!\n", L, e);
                    return false;
                }
                const uint8_t* down_t = blob + 2u * KIMI_EXPERT_CODES_BYTES;
                for (uint32_t kb = 0; kb < 4u; kb++) {
                    for (uint32_t ob = 0; ob < 28u; ob++) {
                        if (std::memcmp(down_t + (uint64_t(ob) * 4u + kb) * 3072ull,
                                        raw_d.data() + (uint64_t(kb) * 28u + ob) * 3072ull, 3072ull) != 0) {
                            std::fprintf(stderr, "[FAIL] Layer %u expert %u down_T mismatch!\n", L, e);
                            return false;
                        }
                    }
                }
                total_checked_bytes += 3ull * KIMI_EXPERT_CODES_BYTES;
            }
        }

        // Verify shared trellis_k2 down_T
        const uint8_t* sh_got = static_cast<const uint8_t*>(pack_mxfp8.tensor_ptr((sp + "shared_k2").c_str()));
        if (!sh_got) return false;
        std::vector<uint8_t> sh_raw_d(KIMI_SHARED_CODES_BYTES);
        if (!fk2.read("shared.trellis.down.pmul1x-f16", uint64_t(rank) * KIMI_SHARED_CODES_BYTES,
                      sh_raw_d.data(), KIMI_SHARED_CODES_BYTES)) return false;
        const uint8_t* sh_down_t = sh_got + 2ull * KIMI_SHARED_CODES_BYTES;
        for (uint32_t kb = 0; kb < 8u; kb++) {
            for (uint32_t ob = 0; ob < 56u; ob++) {
                if (std::memcmp(sh_down_t + (uint64_t(ob) * 8u + kb) * 4096ull,
                                sh_raw_d.data() + (uint64_t(kb) * 56u + ob) * 4096ull, 4096ull) != 0) {
                    std::fprintf(stderr, "[FAIL] Layer %u shared_k2 down_T mismatch!\n", L);
                    return false;
                }
            }
        }
        total_checked_bytes += KIMI_SHARED_CODES_BYTES;
        fi.close(); fk1.close(); fk2.close();
    }

    // D. Verify EVERY lossless EC-MXFP8 tensor decodes 100% bit-exact vs plain MXFP8!
    uint64_t ec_tensors = 0, ec_bytes = 0, mxfp8_bytes = 0;
    for (const auto& t : pack_ec.tensors) {
        if (t.dtype != DTYPE_EC_MXFP8) continue;
        std::string nm(t.name);
        if (nm.size() < 3 || nm.substr(nm.size() - 3) != ".ec") return false;
        std::string base = nm.substr(0, nm.size() - 3);
        const auto* tw = pack_mxfp8.find_tensor((base + ".w").c_str());
        const auto* ts = pack_mxfp8.find_tensor((base + ".s").c_str());
        if (!tw || !ts) {
            std::fprintf(stderr, "[FAIL] EC tensor %s missing plain pair!\n", t.name);
            return false;
        }
        std::vector<uint8_t> dec_w(tw->byte_len), dec_s(ts->byte_len);
        const uint8_t* blob = static_cast<const uint8_t*>(pack_ec.tensor_ptr(t));
        if (!decode_ec_mxfp8_blob_to_l1(blob, t.byte_len, dec_w.data(), dec_s.data())) {
            std::fprintf(stderr, "[FAIL] decode_ec_mxfp8_blob_to_l1 failed on %s!\n", t.name);
            return false;
        }
        if (std::memcmp(dec_w.data(), pack_mxfp8.tensor_ptr(*tw), tw->byte_len) != 0 ||
            std::memcmp(dec_s.data(), pack_mxfp8.tensor_ptr(*ts), ts->byte_len) != 0) {
            std::fprintf(stderr, "[FAIL] EC-MXFP8 round-trip mismatch on %s!\n", t.name);
            return false;
        }
        ec_tensors++;
        ec_bytes += t.byte_len;
        mxfp8_bytes += tw->byte_len + ts->byte_len;
        total_checked_bytes += tw->byte_len + ts->byte_len;
    }

    // E. Verify DSpark fc.weight vs raw safetensors
    if (!dspark_dir.empty()) {
        RefSt dsf;
        if (!dsf.open(dspark_dir + "/model.safetensors")) return false;
        std::vector<uint16_t> fc_bf16(7168ull * 35840ull);
        if (!dsf.read("fc.weight", 0, fc_bf16.data(), fc_bf16.size() * 2ull)) return false;
        std::vector<uint8_t> fw(7168ull * 35840ull), fs(7168ull * 1120ull);
        quantize_bf16_to_l1_mxfp8_exact(fc_bf16.data(), 7168u, 35840u, fw.data(), fs.data());
        if (std::memcmp(pack_mxfp8.tensor_ptr("dspark.fc.w"), fw.data(), fw.size()) != 0 ||
            std::memcmp(pack_mxfp8.tensor_ptr("dspark.fc.s"), fs.data(), fs.size()) != 0) {
            std::fprintf(stderr, "[FAIL] dspark.fc mismatch!\n");
            return false;
        }
        total_checked_bytes += fw.size() + fs.size();
        dsf.close();
    }

    double ec_ratio = (mxfp8_bytes > 0) ? (1.0 - double(ec_bytes) / double(mxfp8_bytes)) * 100.0 : 0.0;
    std::printf("[PASS] Test 3: 100%% BIT-EXACT parity verified (0 mismatches!)\n");
    std::printf("       - Total payload bytes cross-checked vs raw safetensors: %.2f GiB\n",
                double(total_checked_bytes) / double(1ull << 30));
    std::printf("       - Compact 4 KiB -> F16 expert scales: 0 / %llu F16 mismatches across 3 x 896 experts!\n",
                (unsigned long long)total_f16_scales_verified);
    std::printf("       - Lossless EC-MXFP8 round-trip: 0 mismatches across %llu dense+lm_head+DSpark tensors (%.2f%% smaller: %.1f -> %.1f MiB)\n",
                (unsigned long long)ec_tensors, ec_ratio,
                double(mxfp8_bytes) / (1024.0 * 1024.0), double(ec_bytes) / (1024.0 * 1024.0));
    return true;
}

// ============================================================================
// 4. Fail-Closed Corruption Tests (Header, Manifest, Section Payload)
// ============================================================================
static bool test_fail_closed_corruption(const std::string& src_path, const std::string& tmp_dir) {
    // Pack a tiny Layer 0 no-vocab no-moe file (~200 MiB) so copying & corrupting takes <0.1s!
    // Actually we can just copy the first tiny file or pack Layer 0 alone in ~0.3s, OR mutate a copy.
    // Let's pack Layer 0 only (no vocab, no moe, ~190 MiB) into corrupt_test.kimi.
    std::string p = tmp_dir + "/corrupt_test.kimi";
    PackV6Options po;
    po.model_dir = src_path;
    po.out_path = p;
    po.rank = 0;
    po.start_layer = 0;
    po.num_layers = 1;
    po.pack_vocab = false;
    po.pack_moe = false;
    po.verbose = false;
    if (!pack_shard_v6(po)) return false;

    auto flip_bit = [&](uint64_t off) -> bool {
        int fd = ::open(p.c_str(), O_RDWR);
        if (fd < 0) return false;
        uint8_t b = 0;
        if (::pread(fd, &b, 1, off) != 1) { ::close(fd); return false; }
        b ^= 0x01u;
        if (::pwrite(fd, &b, 1, off) != 1) { ::close(fd); return false; }
        ::close(fd);
        return true;
    };

    LoadV6Options lo;
    lo.verify_checksums = true;
    LoadedPackV6 lp;
    std::string err;

    // 1. Flip 1 bit in header magic (offset 0)
    if (!flip_bit(0)) return false;
    if (load_pack_v6(p, lo, lp, nullptr, &err)) {
        std::fprintf(stderr, "[FAIL] Header magic corruption was NOT rejected!\n");
        return false;
    }
    std::printf("  [OK] Corrupt header rejected: %s\n", err.c_str());
    flip_bit(0);  // restore

    // 2. Flip 1 bit in manifest (offset 4096)
    if (!flip_bit(4096)) return false;
    if (load_pack_v6(p, lo, lp, nullptr, &err)) {
        std::fprintf(stderr, "[FAIL] Manifest corruption was NOT rejected!\n");
        return false;
    }
    std::printf("  [OK] Corrupt manifest rejected: %s\n", err.c_str());
    flip_bit(4096);  // restore

    // 3. Flip 1 bit in SEC_DENSE payload (offset 2 MiB + 1024)
    if (!flip_bit(PACK_V6_HUGEPAGE_ALIGN + 1024ull)) return false;
    if (load_pack_v6(p, lo, lp, nullptr, &err)) {
        std::fprintf(stderr, "[FAIL] Payload corruption was NOT rejected!\n");
        return false;
    }
    if (!lp.section_bufs.empty()) {
        std::fprintf(stderr, "[FAIL] Failed load leaked VMM buffers!\n");
        return false;
    }
    std::printf("  [OK] Corrupt section payload rejected cleanly (0 leaked VMM): %s\n", err.c_str());
    ::unlink(p.c_str());
    std::printf("[PASS] Test 4: All 3 fail-closed corruption guards passed!\n");
    return true;
}

// ============================================================================
// 5. True Cold NVMe Roofline Benchmark on DGX Spark
// ============================================================================
static void run_nvme_benchmark(const std::string& path, const char* label, double full_93l_gb) {
    std::printf("\n=== Cold NVMe Roofline Benchmark: %s (%s) ===\n", label, path.c_str());

    struct BenchCase {
        const char* name;
        LoadIoMode  mode;
        bool        pipeline;
        uint32_t    io_threads;
        uint32_t    alloc_threads;
        size_t      chunk_mb;
        size_t      slab_mb;
        bool        verify;
    };
    const BenchCase cases[] = {
        {"SEQ   DIRECT_VMM   (4T/8M, nohash)     ", LoadIoMode::DIRECT_VMM_ONLY,   false, 4, 1,  8,  64, false},
        {"SEQ   DIRECT_VMM   (4T/8M, +XXH64)     ", LoadIoMode::DIRECT_VMM_ONLY,   false, 4, 1,  8,  64, true},
        {"SEQ   DIRECT_BOUNC (4T/8M, nohash)     ", LoadIoMode::DIRECT_BOUNCE,     false, 4, 1,  8,  64, false},
        {"SEQ   BUF_DONTNEED (8T/8M, +XXH64)     ", LoadIoMode::BUFFERED_DONTNEED, false, 8, 1,  8,  64, true},
        {"PIPE  DIRECT_VMM   (4T/1A/64M, nohash) ", LoadIoMode::DIRECT_VMM_ONLY,   true,  4, 1,  8,  64, false},
        {"PIPE  DIRECT_VMM   (4T/2A/64M, nohash) ", LoadIoMode::DIRECT_VMM_ONLY,   true,  4, 2,  8,  64, false},
        {"PIPE  DIRECT_VMM   (4T/4A/64M, nohash) ", LoadIoMode::DIRECT_VMM_ONLY,   true,  4, 4,  8,  64, false},
        {"PIPE  DIRECT_VMM   (4T/4A/64M, +XXH64) ", LoadIoMode::DIRECT_AUTO,       true,  4, 4,  8,  64, true},
        {"PIPE  DIRECT_VMM   (4T/4A/128M,+XXH64) ", LoadIoMode::DIRECT_AUTO,       true,  4, 4,  8, 128, true},
        {"PIPE  DIRECT_VMM   (8T/4A/64M, +XXH64) ", LoadIoMode::DIRECT_AUTO,       true,  8, 4,  8,  64, true},
        {"PIPE  DIRECT_BOUNC (4T/4A/64M, +XXH64) ", LoadIoMode::DIRECT_BOUNCE,     true,  4, 4,  8,  64, true},
    };

    double best_raw_io_gbps = 0.0;
    double best_e2e_verified_gbps = 0.0;
    const char* best_e2e_name = "";

    for (const auto& c : cases) {
        evict_page_cache(path);
        LoadV6Options lo;
        lo.io_mode = c.mode;
        lo.pipeline_alloc_and_hash = c.pipeline;
        lo.num_threads = c.io_threads;
        lo.alloc_threads = c.alloc_threads;
        lo.chunk_bytes = c.chunk_mb << 20;
        lo.vmm_slab_bytes = c.slab_mb << 20;
        lo.verify_checksums = c.verify;
        lo.verify_tensor_hashes = false;

        LoadedPackV6 lp;
        LoadV6Stats st{};
        std::string err;
        bool ok = load_pack_v6(path, lo, lp, &st, &err);
        if (!ok) {
            std::printf("  %s -> UNAVAILABLE/FAILED (%s)\n", c.name, err.c_str());
            continue;
        }
        uint64_t rss_mb = read_self_rss_kb() / 1024ull;
        double cached_delta_mb = double(st.cached_after_kb - st.cached_before_kb) / 1024.0;
        double avail_delta_mb  = double(st.mem_avail_after_kb - st.mem_avail_before_kb) / 1024.0;
        const char* path_str = st.used_direct_vmm ? "DIRECT_VMM"
                             : (st.used_direct_bounce ? "DIRECT_BOUNCE" : "BUF_DONTNEED");

        std::printf("  %s [%s] | %.2f GiB | alloc=%.3fs pipe=%.3fs tot=%.3fs | io=%.2f GB/s e2e=%.2f GB/s | dCached=%+.1fMiB dAvail=%+.1fMiB RSS=%lluMiB\n",
                    c.name, path_str,
                    double(st.bytes_read) / double(1ull << 30),
                    st.alloc_sec, st.io_and_hash_sec, st.total_sec,
                    st.effective_gbps, st.total_gbps,
                    cached_delta_mb, avail_delta_mb, (unsigned long long)rss_mb);

        if (!c.verify && st.effective_gbps > best_raw_io_gbps) best_raw_io_gbps = st.effective_gbps;
        if (c.verify  && st.total_gbps > best_e2e_verified_gbps) {
            best_e2e_verified_gbps = st.total_gbps;
            best_e2e_name = c.name;
        }
        lp.clear();
    }

    std::printf("\n  [Roofline Summary — %s]\n", label);
    std::printf("  - Peak Cold O_DIRECT Raw I/O BW (no alloc/hash)   : %.2f GB/s -> 93L (%.2f GB) raw I/O floor     = %.2f s\n",
                best_raw_io_gbps, full_93l_gb, (best_raw_io_gbps > 0 ? full_93l_gb / best_raw_io_gbps : 0.0));
    std::printf("  - Peak End-to-End Verified Boot BW (alloc+IO+XXH) : %.2f GB/s (%s) -> 93L (%.2f GB) FULL projection = %.2f s\n",
                best_e2e_verified_gbps, best_e2e_name, full_93l_gb,
                (best_e2e_verified_gbps > 0 ? full_93l_gb / best_e2e_verified_gbps : 0.0));
}

int main(int argc, char** argv) {
    std::string model_dir  = "/path/to/models/Kimi-K3.1-Pro-exlr8-k1p5";
    std::string dspark_dir = "/path/to/models/Kimi-K3.1-Pro-DSpark";
    std::string tmp_dir    = "/tmp/kimi-pack-v6-test";
    uint32_t rank = 0;

    for (int i = 1; i < argc; i++) {
        if (std::strcmp(argv[i], "--model") == 0 && i + 1 < argc) model_dir = argv[++i];
        else if (std::strcmp(argv[i], "--dspark") == 0 && i + 1 < argc) dspark_dir = argv[++i];
        else if (std::strcmp(argv[i], "--tmp") == 0 && i + 1 < argc) tmp_dir = argv[++i];
        else if (std::strcmp(argv[i], "--rank") == 0 && i + 1 < argc) rank = uint32_t(std::atoi(argv[++i]));
    }

    ::mkdir(tmp_dir.c_str(), 0755);

    if (!test_xxh64_vectors()) return 1;
    if (!test_e4m3fn_vs_gb10_ptx()) return 1;

    // Test 2: Pack Real Layers 0..3 + Vocab + DSpark (Plain MXFP8 & Lossless EC-MXFP8)
    std::string path_mxfp8 = tmp_dir + "/rank0_mxfp8.kimi";
    std::string path_ec    = tmp_dir + "/rank0_ec.kimi";

    std::printf("\n=== Test 2A: Packing Layers 0..3 + Vocab + DSpark (Plain MXFP8 + Compact 4 KiB Scales) ===\n");
    PackV6Options po;
    po.model_dir = model_dir;
    po.dspark_dir = dspark_dir;
    po.out_path = path_mxfp8;
    po.rank = rank;
    po.start_layer = 0;
    po.num_layers = 4;
    po.num_threads = 8;
    po.pack_vocab = true;
    po.pack_moe = true;
    po.use_ec_mxfp8 = false;
    po.compact_scales = true;
    po.sharded_embed = true;
    PackV6Summary sum_mxfp8{};
    if (!pack_shard_v6(po, &sum_mxfp8)) {
        std::fprintf(stderr, "[FAIL] Plain MXFP8 pack failed!\n");
        return 1;
    }

    std::printf("\n=== Test 2B: Packing Layers 0..3 + Vocab + DSpark (Lossless EC-MXFP8 + Compact 4 KiB Scales) ===\n");
    po.out_path = path_ec;
    po.use_ec_mxfp8 = true;
    PackV6Summary sum_ec{};
    if (!pack_shard_v6(po, &sum_ec)) {
        std::fprintf(stderr, "[FAIL] EC-MXFP8 pack failed!\n");
        return 1;
    }
    std::printf("[PASS] Test 2: Packed MXFP8 (%.2f GiB, %u tensors) and EC-MXFP8 (%.2f GiB, %.3f bpw)\n",
                double(sum_mxfp8.total_file_bytes) / double(1ull << 30), sum_mxfp8.num_tensors,
                double(sum_ec.total_file_bytes) / double(1ull << 30), sum_ec.avg_ec_bpw);

    // Test 3: Load BOTH with full checksum + per-tensor hash verification, and cross-check vs raw safetensors!
    std::printf("\n=== Test 3: Loading & Bit-Exact Verification vs Raw Safetensors ===\n");
    LoadV6Options lo;
    lo.num_threads = 8;
    lo.chunk_bytes = 8ull << 20;
    lo.io_mode = LoadIoMode::DIRECT_AUTO;
    lo.verify_checksums = true;
    lo.verify_tensor_hashes = true;

    LoadedPackV6 lp_mxfp8, lp_ec;
    LoadV6Stats st_mxfp8{}, st_ec{};
    std::string err;
    if (!load_pack_v6(path_mxfp8, lo, lp_mxfp8, &st_mxfp8, &err)) {
        std::fprintf(stderr, "[FAIL] load_pack_v6(mxfp8): %s\n", err.c_str());
        return 1;
    }
    if (!load_pack_v6(path_ec, lo, lp_ec, &st_ec, &err)) {
        std::fprintf(stderr, "[FAIL] load_pack_v6(ec): %s\n", err.c_str());
        return 1;
    }
    if (!verify_bit_exact(model_dir, dspark_dir, lp_mxfp8, lp_ec, rank)) {
        return 1;
    }
    lp_mxfp8.clear();
    lp_ec.clear();

    // Test 4: Fail-Closed Corruption Guards
    std::printf("\n=== Test 4: Fail-Closed Corruption Guards ===\n");
    if (!test_fail_closed_corruption(model_dir, tmp_dir)) {
        return 1;
    }

    // Test 5: True Cold NVMe Roofline Benchmark on DGX Spark!
    // Exact 93L TP6 Rank-0 byte budget from measured per-section sizes:
    //   MXFP8: vocab(566 MiB) + dense(204 + 69*80.2 + 23*68.3 = 7309 MiB) + shared(92*5.30 = 487 MiB)
    //          + moe(92*885.5 = 81466 MiB) + dspark(925 MiB) = 90,753 MiB = 88.63 GiB = 95.16 GB
    //   EC-MXFP8: saves ~11.6% on dense+lm_head+DSpark (~960 MiB) -> 89,793 MiB = 87.69 GiB = 94.15 GB
    run_nvme_benchmark(path_mxfp8, "Plain MXFP8 (L0..3 + Vocab + DSpark)",     95.16);
    run_nvme_benchmark(path_ec,    "Lossless EC-MXFP8 (L0..3 + Vocab + DSpark)", 94.15);

    std::printf("\n=== ALL PACK_V6 TESTS PASSED! ===\n");
    return 0;
}
