// bench/test_turbo_w6a8.cu — W6A8 dense decode weights (MXFP6 E2M3 x MXFP8 E4M3): exactness, accuracy, cold-L2 speed.
//
// Hardware path under test (Blackwell sm_121a, CUDA 13):
//   mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m3.f32.ue8m0
//   = the existing MXFP8 activations x MXFP6 weights (E2M3 + UE8M0/32, 4+2 bit planes), 6.25 bits/weight.
// The B-register layout it relies on is verified separately by bench/probe_turbo_w6a8_layout.cu.
//
// Matrices: MXFP8 L1 tensors read directly from a pack_v6 rank file (--pack, e.g. kimi-pack-v6/rank2.kimi):
//   L00.qkvg.w, L00.o_proj.w, L01.down_proj.w, L01.up_proj.w, vocab.lm_head.w, L03.q_b.w, L03.kv_b.w.
// Without --pack, synthetic heavy-tailed BF16 matrices of the same shapes go through the engine's MXFP8 quantizer.
//
// Checks (exit code 1 on any FAIL):
//   1. Host helpers: E2M3 rounding == brute-force nearest-even over the grid, E2M3 -> E4M3 exact for all 64 codes.
//   2. GPU W6 quantizer == host reference (byte-exact); GPU W6 -> MXFP8 expansion == host reference (byte-exact).
//   3. W6A8 GEMV, every config, M = 1/6/16/17/32/33/48/49/64: 0-ULP equal to a host FP32 emulation of the exact
//      E2M3 x E4M3 operands (every MMA via turbo_mma_acc_ref, the silicon-verified fp32 accumulation model, in the
//      config's split-K order; fp32 split-K reduction; BF16 RNE); WK=4 configs also 0-ULP equal to the MXFP8 GEMV on
//      the expanded weights; M > 16 (one wide launch, weights streamed once) 0-ULP equal to 16-row launches.
//      Also on an 8 x 64 matrix (one tile), and 11 row-offset segments (two 8-segment chunks) == one segment.
//   4. Launcher argument checks (misaligned activations / scales) and turbo_mma_acc_ref at tiny scales (UE8M0 95+95).
//   5. --turbo registry: W6 keys and mixed W4 + W6 + MXFP8 segments through launch_mxfp8_gemv_multi (M = 6 and 40),
//      the MXFP8 prefill GEMM and the materialize hook on W6 keys, L2 prefetch retargeting, misaligned keys and RDMA
//      staging latch errors, graph-capture refusal.
// Every launch is checked on its own; a failed launch skips the checks that would read its outputs.
// Reports: weight and output error vs MXFP8 (rel_L2, cosine, max_abs) next to W4A8 (E2M1), cold-L2 time / GB/s
// vs MXFP8 and W4A8 for M = 1, 6, 16 (32 and 64 informational), and with --full the whole-pack pass: every MXFP8 tensor
// of the rank converted to W6 and W4 on the GPU (kernel time, bytes, RAM saved, weight error).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <fcntl.h>
#include <unistd.h>
#include <cuda_runtime.h>
#include "kimi_kernels.cuh"
#include "kimi_loader.h"
#include "kimi_turbo.cuh"
#include "kimi_turbo_w6a8.cuh"
#if KIMI_W6A8_REG80
#include <cuda.h>
#include "dspark_kernels.cuh"
#endif
#ifdef KIMI_HAS_PREFILL_V7  // built with KIMI_PREFILL_V7=1 (Makefile default)
#include "dense_mxfp8_v7.cuh"
#endif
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
cudaStream_t g_st = nullptr;  // every copy, memset and launch of this test is ordered on this stream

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

float e4m3_to_f(uint8_t b) { return float(turbo_e4m3_to_q9(b)) * (1.0f / 512.0f); }
float ue8m0_to_f(uint8_t s) { return std::ldexp(1.0f, int(s) - 127); }
float e2m3_to_f(uint32_t code) { return float((code & 0x20u) ? -turbo_e2m3_mag8(code) : turbo_e2m3_mag8(code)) * 0.125f; }

template <typename T>
T* dev_upload(const std::vector<T>& h) {
    T* p = nullptr;
    CK(cudaMalloc(&p, std::max<size_t>(h.size(), 1u) * sizeof(T)));
    CK(cudaMemcpyAsync(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice, g_st));
    CK(cudaStreamSynchronize(g_st));  // the pageable source may go away right after the call
    return p;
}

template <typename T>
std::vector<T> dev_download(const T* p, size_t n) {
    std::vector<T> h(n);
    CK(cudaMemcpyAsync(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost, g_st));
    CK(cudaStreamSynchronize(g_st));
    return h;
}

// Checks one launch: the launcher's result and the sticky / pending CUDA error. Returns false on any failure.
bool launched(bool ok, const char* what, const std::string& detail = "") {
    const cudaError_t e = cudaGetLastError();
    if (ok && e == cudaSuccess) return true;
    check(false, what, detail + (e != cudaSuccess ? std::string(" (") + cudaGetErrorString(e) + ")" : " (rejected)"));
    return false;
}

// ---------------------------------------------------------------------------------------------
// pack_v6 rank file: manifest parse + pread of single tensors (no VMM load of the 99 GB pack).
// Mirrors of the pack_v6/kimi_pack_v6.h PODs (that header's KIMI_* constants clash with kimi_fast.h macros).
// ---------------------------------------------------------------------------------------------
namespace kimi_v6 {
constexpr uint64_t PACK_V6_MAGIC = 0x36564B50494D494Bull;  // "KIMIPKV6"
constexpr uint32_t DTYPE_MXFP8_L1_W = 6u;
struct PackV6Header {
    uint64_t magic;
    uint32_t version, precision_contract, rank, world_size, start_layer, num_layers, total_model_layers, flags,
             num_sections, num_tensors;
    uint64_t manifest_off, manifest_bytes;
};
struct PackV6SectionDesc {
    uint32_t kind, flags;
    uint64_t file_off, file_bytes, logical_bytes, xxh64;
};
constexpr size_t kLayerMetaBytes = 14u * 4u + 6u * 8u;
struct PackV6TensorDesc {
    char     name[64];
    uint32_t section_idx, dtype, layout, layer_idx;
    uint64_t offset_in_section, byte_len;
    uint32_t rank_row0, rank_rows, dims[4];
    uint64_t xxh64;
};
static_assert(sizeof(PackV6SectionDesc) == 40u && sizeof(PackV6TensorDesc) == 128u, "pack_v6 manifest PODs");
}  // namespace kimi_v6

struct PackFile {
    int fd = -1;
    std::vector<kimi_v6::PackV6SectionDesc> secs;
    std::vector<kimi_v6::PackV6TensorDesc> tens;

    bool open(const std::string& path) {
        fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) return false;
        kimi_v6::PackV6Header h{};
        if (::pread(fd, &h, sizeof(h), 0) != ssize_t(sizeof(h)) || h.magic != kimi_v6::PACK_V6_MAGIC) return false;
        // Every descriptor array must fit in the manifest (64-bit sums of 32-bit counts cannot overflow).
        const uint64_t need = uint64_t(h.num_sections) * sizeof(kimi_v6::PackV6SectionDesc) +
                              uint64_t(h.num_layers) * kimi_v6::kLayerMetaBytes +
                              uint64_t(h.num_tensors) * sizeof(kimi_v6::PackV6TensorDesc);
        if (h.manifest_bytes > (1ull << 30) || need > h.manifest_bytes) {
            std::printf("[pack] %s: manifest of %llu B cannot hold %u sections, %u layers, %u tensors\n",
                        path.c_str(), (unsigned long long)h.manifest_bytes, h.num_sections, h.num_layers,
                        h.num_tensors);
            return false;
        }
        std::vector<uint8_t> m(h.manifest_bytes);
        if (!read_at(m.data(), m.size(), h.manifest_off)) return false;
        const size_t lay = kimi_v6::kLayerMetaBytes;
        secs.resize(h.num_sections);
        tens.resize(h.num_tensors);
        std::memcpy(secs.data(), m.data(), secs.size() * sizeof(secs[0]));
        std::memcpy(tens.data(), m.data() + secs.size() * sizeof(secs[0]) + size_t(h.num_layers) * lay,
                    tens.size() * sizeof(tens[0]));
        for (auto& t : tens) t.name[sizeof(t.name) - 1u] = '\0';  // find() compares C strings
        std::printf("[pack] %s: rank %u, %u layers, %u tensors\n", path.c_str(), h.rank, h.num_layers, h.num_tensors);
        return true;
    }
    bool read_at(void* dst, size_t bytes, uint64_t off) const {
        uint8_t* d = static_cast<uint8_t*>(dst);
        while (bytes > 0u) {
            const ssize_t r = ::pread(fd, d, std::min<size_t>(bytes, 1ull << 30), off_t(off));
            if (r <= 0) return false;
            d += r;
            off += uint64_t(r);
            bytes -= size_t(r);
        }
        return true;
    }
    const kimi_v6::PackV6TensorDesc* find(const std::string& name) const {
        for (const auto& t : tens)
            if (name == t.name) return &t;
        return nullptr;
    }
    bool read(const kimi_v6::PackV6TensorDesc& t, std::vector<uint8_t>& out) const {
        if (t.section_idx >= secs.size()) return false;
        const auto& sec = secs[t.section_idx];
        if (t.offset_in_section > sec.file_bytes || t.byte_len > sec.file_bytes - t.offset_in_section) return false;
        out.resize(t.byte_len);
        return read_at(out.data(), out.size(), sec.file_off + t.offset_in_section);
    }
    ~PackFile() {
        if (fd >= 0) ::close(fd);
    }
};

struct Mat {
    std::string name;
    uint32_t N = 0, K = 0;
    bool real = false;
    std::vector<uint8_t> w8, s8;  // MXFP8 L1 tiles + UE8M0 [N][K/32]
};

bool load_pack_mat(const PackFile& pf, const std::string& wname, Mat& m) {
    const auto* tw = pf.find(wname);
    const auto* ts = pf.find(wname.substr(0, wname.size() - 1u) + "s");
    if (!tw || !ts || tw->dtype != kimi_v6::DTYPE_MXFP8_L1_W) return false;
    m.N = tw->dims[0];
    m.K = tw->dims[1];
    // The host quantizer and the kernels need whole 8 x 64 tiles; reject other shapes before allocating.
    if (m.N == 0u || m.K == 0u || (m.N % 8u) != 0u || (m.K % 64u) != 0u) return false;
    if (uint64_t(m.N) * m.K != tw->byte_len || uint64_t(m.N) * (m.K / 32u) != ts->byte_len) return false;
    return pf.read(*tw, m.w8) && pf.read(*ts, m.s8);
}

void synth_mat(Mat& m, uint64_t seed) {
    Rng rng{seed};
    std::vector<uint16_t> bf(size_t(m.N) * m.K);
    for (uint32_t n = 0; n < m.N; n++) {
        const double row_scale = 0.02 * std::exp(0.5 * rng.gauss());
        for (uint32_t k = 0; k < m.K; k++) {
            double v = rng.gauss() * row_scale;
            if (rng.uni() < 0.002) v *= 8.0;  // sparse outliers
            bf[size_t(n) * m.K + k] = f2bf(float(v));
        }
    }
    m.w8.resize(size_t(m.N) * m.K);
    m.s8.resize(size_t(m.N) * m.K / 32u);
    Exlr8Loader::quantize_bf16_to_l1_mxfp8(bf.data(), m.N, m.K, m.w8.data(), m.s8.data());
}

std::vector<Mat> load_mats(const PackFile* pf) {
    struct Spec { const char* t; uint32_t N, K; };
    const Spec specs[] = {{"L00.qkvg.w", 8192u, 7168u},   {"L00.o_proj.w", 7168u, 2048u},
                          {"L01.down_proj.w", 608u, 7168u}, {"L01.up_proj.w", 1184u, 3584u},
                          {"vocab.lm_head.w", 27312u, 7168u}, {"L03.q_b.w", 3072u, 1536u},
                          {"L03.kv_b.w", 4096u, 512u},
                          {"synthetic.8x64", 8u, 64u}};  // one tile: the smallest legal shape (never in a pack)
    std::vector<Mat> mats;
    for (size_t i = 0; i < sizeof(specs) / sizeof(specs[0]); i++) {
        Mat m;
        m.name = specs[i].t;
        m.real = pf && load_pack_mat(*pf, m.name, m);
        if (!m.real) {
            m.N = specs[i].N;
            m.K = specs[i].K;
            synth_mat(m, 0x5EEDu + i);
        }
        std::printf("[weights] %-16s [%5u x %5u] %s\n", m.name.c_str(), m.N, m.K,
                    m.real ? "real MXFP8 (pack)" : "synthetic");
        mats.push_back(std::move(m));
    }
    return mats;
}

// ---------------------------------------------------------------------------------------------
// Host references
// ---------------------------------------------------------------------------------------------
void host_quant_w6(const std::vector<uint8_t>& w8, const std::vector<uint8_t>& s8, uint32_t N, uint32_t K,
                   std::vector<uint8_t>& w6, std::vector<uint8_t>& s6) {
    const uint32_t KB = K / 32u, P = K / 64u;
    w6.assign(size_t(N / 8u) * P * kW6TileBytes, 0u);
    s6.assign(size_t(N) * KB, 0u);
#pragma omp parallel for schedule(static)
    for (long n = 0; n < long(N); n++) {
        for (uint32_t p = 0; p < P; p++) {
            const size_t tile = size_t(n >> 3) * P + p;
            const uint32_t g = uint32_t(n) & 7u;
            uint32_t lo[2][4], hi[4] = {0u, 0u, 0u, 0u};
            for (uint32_t blk = 0; blk < 2u; blk++) {
                uint32_t q8[8];
                std::memcpy(q8, &w8[tile * 512u + g * 64u + blk * 32u], 32);
                const size_t si = size_t(n) * KB + 2u * p + blk;
                s6[si] = turbo_w6_quant_block32(q8, s8[si], blk, lo[blk], hi);
            }
            uint8_t* dst = &w6[tile * kW6TileBytes];
            for (uint32_t t = 0; t < 4u; t++) {
                std::memcpy(dst + g * 32u + t * 8u, &lo[0][t], 4);
                std::memcpy(dst + g * 32u + t * 8u + 4u, &lo[1][t], 4);
                std::memcpy(dst + kW6HiOffset + g * 16u + t * 4u, &hi[t], 4);
            }
        }
    }
}

void host_expand_w6(const std::vector<uint8_t>& w6, uint32_t N, uint32_t K, std::vector<uint8_t>& w8) {
    const uint32_t P = K / 64u;
    w8.assign(size_t(N) * K, 0u);
#pragma omp parallel for schedule(static)
    for (long n = 0; n < long(N); n++)
        for (uint32_t k = 0; k < K; k++) {
            const size_t tile = size_t(n >> 3) * P + k / 64u;
            const uint32_t code = turbo_w6_tile_code(&w6[tile * kW6TileBytes], uint32_t(n) & 7u, k % 64u);
            w8[tile * 512u + (n & 7) * 64u + k % 64u] = turbo_e2m3_to_e4m3(code);
        }
}

// Dequantized [N][K] floats (exact) of an MXFP8 L1 tensor, or of a W6 tensor straight from its codes.
std::vector<float> deq_l1(const std::vector<uint8_t>& w8, const std::vector<uint8_t>& s, uint32_t N, uint32_t K) {
    const uint32_t KB = K / 32u, P = K / 64u;
    std::vector<float> out(size_t(N) * K);
#pragma omp parallel for schedule(static)
    for (long n = 0; n < long(N); n++)
        for (uint32_t k = 0; k < K; k++) {
            const size_t tile = size_t(n >> 3) * P + k / 64u;
            out[size_t(n) * K + k] = e4m3_to_f(w8[tile * 512u + (n & 7) * 64u + k % 64u]) *
                                     ue8m0_to_f(s[size_t(n) * KB + k / 32u]);
        }
    return out;
}

std::vector<float> deq_w6(const std::vector<uint8_t>& w6, const std::vector<uint8_t>& s6, uint32_t N, uint32_t K) {
    const uint32_t KB = K / 32u, P = K / 64u;
    std::vector<float> out(size_t(N) * K);
#pragma omp parallel for schedule(static)
    for (long n = 0; n < long(N); n++)
        for (uint32_t k = 0; k < K; k++) {
            const size_t tile = size_t(n >> 3) * P + k / 64u;
            const uint32_t code = turbo_w6_tile_code(&w6[tile * kW6TileBytes], uint32_t(n) & 7u, k % 64u);
            out[size_t(n) * K + k] = e2m3_to_f(code) * ue8m0_to_f(s6[size_t(n) * KB + k / 32u]);
        }
    return out;
}

// Check 1: E2M3 rounding vs brute force (every E4M3 magnitude x every exponent offset), E2M3 -> E4M3 for 64 codes.
void check_helpers() {
    std::printf("[helpers]\n");
    int bad_round = 0, bad_conv = 0;
    for (int d = -11; d <= 7; d++)
        for (uint32_t b = 0; b < 0x7Fu; b++) {  // every finite non-negative E4M3 byte
            const int32_t x = turbo_e4m3_to_q9(uint8_t(b)) << 5;
            const double v = double(x) * std::ldexp(1.0, -14 - d);
            uint32_t best = 0;
            double best_err = 1e300;
            for (uint32_t c = 0; c < 32u; c++) {
                const double err = std::fabs(turbo_e2m3_mag8(c) / 8.0 - v);
                if (err < best_err || (err == best_err && (c & 1u) == 0u)) { best = c; best_err = err; }
            }
            bad_round += (turbo_e2m3_code(x, d) != best) ? 1 : 0;
        }
    for (uint32_t c = 0; c < 64u; c++) bad_conv += (e4m3_to_f(turbo_e2m3_to_e4m3(c)) != e2m3_to_f(c)) ? 1 : 0;
    check(bad_round == 0, "turbo_e2m3_code == brute-force round-to-nearest-even", "(19 x 127 cases)");
    check(bad_conv == 0, "turbo_e2m3_to_e4m3 exact", "(64 codes)");
    // turbo_mma_acc_ref at tiny scales (UE8M0 95 + 95: products near 2^-64, alignment grid far below 2^0): the C = 0
    // term must not be shifted (undefined before the fix). Exactly representable sums must come back exact.
    int32_t p[32] = {}, pe[32] = {};
    p[0] = turbo_e4m3_to_q9(0x38u) * turbo_e2m3_mag8(0x08u);   // 1.0 x 1.0
    pe[0] = turbo_e4m3_fmt_exp(0x38u) + turbo_e2m3_fmt_exp(0x08u);
    const float one = turbo_mma_acc_ref(0.0f, p, pe, 190);
    p[5] = -turbo_e4m3_to_q9(0x30u) * turbo_e2m3_mag8(0x04u);  // -(0.5 x 0.5)
    pe[5] = turbo_e4m3_fmt_exp(0x30u) + turbo_e2m3_fmt_exp(0x04u);
    const float two = turbo_mma_acc_ref(0.0f, p, pe, 190);
    int32_t z[32] = {};
    const float zero = turbo_mma_acc_ref(0.0f, z, z, 190);
    char det[160];
    std::snprintf(det, sizeof(det), "(1.0 * 2^-64 -> %a, 0.75 * 2^-64 -> %a, all-zero products -> %a)", double(one),
                  double(two), double(zero));
    check(one == std::ldexp(1.0f, -64) && two == 0.75f * std::ldexp(1.0f, -64) && zero == 0.0f,
          "turbo_mma_acc_ref at UE8M0 95 + 95, C = 0 (exact)", det);
}

// ---------------------------------------------------------------------------------------------
// Device state per matrix
// ---------------------------------------------------------------------------------------------
struct DevMat {
    uint32_t N = 0, K = 0;
    uint8_t *w8 = nullptr, *s8 = nullptr, *w6 = nullptr, *s6 = nullptr, *w6e = nullptr;
    uint8_t *w4 = nullptr, *s4 = nullptr, *w4e = nullptr;
    std::vector<uint8_t> h_w6, h_s6, h_w4, h_s4;
};

// Uploads, quantizes and expands one matrix. Returns false (after reporting) as soon as a launch fails, so no
// check ever reads an output buffer that was not written.
bool setup_matrix(const Mat& m, DevMat& d, cudaStream_t st) {
    d.N = m.N;
    d.K = m.K;
    const size_t nk = size_t(m.N) * m.K, ns = nk / 32u, n6 = (nk / 512u) * kW6TileBytes;  // 384 B per 8x64 tile
    d.w8 = dev_upload(m.w8);
    d.s8 = dev_upload(m.s8);
    CK(cudaMalloc(&d.w6, n6));
    CK(cudaMalloc(&d.s6, ns));
    CK(cudaMalloc(&d.w6e, nk));
    CK(cudaMalloc(&d.w4, nk / 2u));
    CK(cudaMalloc(&d.s4, ns));
    CK(cudaMalloc(&d.w4e, nk));
    uint32_t* d_bad = nullptr;
    CK(cudaMalloc(&d_bad, 4));
    CK(cudaMemsetAsync(d_bad, 0, 4, st));
    const bool ok = launched(launch_turbo_quant_l1_to_w6(d.w8, d.s8, d.w6, d.s6, m.N, m.K, st, d_bad),
                             "W6 quantizer launch") &&
                    launched(launch_turbo_expand_w6_to_l1(d.w6, d.w6e, m.N, m.K, st), "W6 -> MXFP8 expansion launch") &&
                    launched(launch_turbo_quant_l1_to_w4(d.w8, d.s8, d.w4, d.s4, m.N, m.K, st), "W4 quantizer launch") &&
                    launched(launch_turbo_expand_w4_to_l1(d.w4, d.w4e, m.N, m.K, st), "W4 -> MXFP8 expansion launch");
    CK(cudaStreamSynchronize(st));
    if (!ok) {
        CK(cudaFree(d_bad));
        return false;
    }
    const uint32_t bad = dev_download(d_bad, 1)[0];
    CK(cudaFree(d_bad));
    check(bad == 0u, "no NaN E4M3 bytes / reserved scales", "");
    d.h_w6 = dev_download(d.w6, n6);
    d.h_s6 = dev_download(d.s6, ns);
    d.h_w4 = dev_download(d.w4, nk / 2u);
    d.h_s4 = dev_download(d.s4, ns);
    std::vector<uint8_t> rw6, rs6, rw8e;
    host_quant_w6(m.w8, m.s8, m.N, m.K, rw6, rs6);
    check(rw6.size() == n6, "W6 tile bytes == N*K*3/4", std::to_string(rw6.size()) + " vs " + std::to_string(n6));
    size_t bw = 0, bs = 0, first = size_t(-1);
    for (size_t i = 0; i < std::min(rw6.size(), d.h_w6.size()); i++)
        if (rw6[i] != d.h_w6[i]) { bw++; if (first == size_t(-1)) first = i; }
    for (size_t i = 0; i < rs6.size(); i++) bs += (rs6[i] != d.h_s6[i]) ? 1u : 0u;
    char det[160];
    std::snprintf(det, sizeof(det), "(byte-exact: %zu weight / %zu scale byte mismatches", bw, bs);
    std::string dd = det;
    if (first != size_t(-1)) {
        std::snprintf(det, sizeof(det), ", first at tile %zu byte %zu: host %02x gpu %02x", first / kW6TileBytes,
                      first % kW6TileBytes, rw6[first], d.h_w6[first]);
        dd += det;
    }
    check(bw == 0u && bs == 0u, "W6 quantizer GPU == host reference", dd + ")");
    host_expand_w6(d.h_w6, m.N, m.K, rw8e);
    check(rw8e == dev_download(d.w6e, nk), "W6 -> MXFP8 L1 expansion GPU == host", "(byte-exact)");
    return true;
}

void free_matrix(DevMat& d) {
    for (uint8_t* p : {d.w8, d.s8, d.w6, d.s6, d.w6e, d.w4, d.s4, d.w4e}) cudaFree(p);
}

// ---------------------------------------------------------------------------------------------
// Accuracy helpers
// ---------------------------------------------------------------------------------------------
struct Err {
    double rel_l2 = 0, cosine = 0, max_abs = 0, ref_amax = 0, exact = 0;
};

template <typename A, typename B>
Err compare(const A& a, const B& ref, size_t n) {
    double num = 0, den = 0, ab = 0, aa = 0, mx = 0, ra = 0;
    size_t same = 0;
#pragma omp parallel for reduction(+ : num, den, ab, aa, same) reduction(max : mx, ra) schedule(static)
    for (long i = 0; i < long(n); i++) {
        const double x = double(a[i]), y = double(ref[i]);
        num += (x - y) * (x - y);
        den += y * y;
        ab += x * y;
        aa += x * x;
        mx = std::max(mx, std::fabs(x - y));
        ra = std::max(ra, std::fabs(y));
        same += (x == y) ? 1u : 0u;
    }
    Err e;
    e.rel_l2 = std::sqrt(num / std::max(den, 1e-300));
    e.cosine = ab / std::sqrt(std::max(aa * den, 1e-300));
    e.max_abs = mx;
    e.ref_amax = ra;
    e.exact = double(same) / double(std::max<size_t>(n, 1u));
    return e;
}

struct Acts {
    bool ok = false;  // false: the quantizer launch failed, nothing below is valid
    uint32_t M = 0, K = 0;
    uint8_t *xq = nullptr, *xs = nullptr;
    std::vector<uint8_t> hq, hs;  // host copies of the E4M3 bytes [M][K] and UE8M0 scales [M][K/32]
    std::vector<float> x;         // dequantized MXFP8 activations [M][K]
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
    __nv_bfloat16* d_x = reinterpret_cast<__nv_bfloat16*>(dev_upload(hb));
    CK(cudaMalloc(&a.xq, size_t(M) * K));
    CK(cudaMalloc(&a.xs, size_t(M) * K / 32u));
    launch_act_quant_bf16_to_mxfp8(d_x, a.xq, a.xs, M, K, nullptr, st);
    a.ok = launched(true, "activation MXFP8 quantizer launch");
    CK(cudaStreamSynchronize(st));
    if (!a.ok) {
        CK(cudaFree(d_x));
        return a;
    }
    a.hq = dev_download(a.xq, size_t(M) * K);
    a.hs = dev_download(a.xs, size_t(M) * K / 32u);
    a.x.resize(a.hq.size());
    for (size_t i = 0; i < a.hq.size(); i++) a.x[i] = e4m3_to_f(a.hq[i]) * ue8m0_to_f(a.hs[i / 32u]);
    CK(cudaFree(d_x));
    return a;
}

// Host FP32 emulation of the W6A8 GEMV for rows [0, M): every m16n8k32 MMA output is computed with
// turbo_mma_acc_ref (the silicon-verified fp32 accumulation model) from the exact E4M3 / E2M3 operands, warps own
// K/64 ranges [P*w/WK, P*(w+1)/WK) and are reduced in warp order with fp32 adds, then rounded to BF16 (RNE).
// Emulates WK = 4, 8 and 16 in one pass (y[wk_index]) and also returns fp64 products of the W6 / MXFP8 / W4
// weights (ref6/ref8/ref4) for the accuracy report.
struct Emu {
    std::vector<uint16_t> y[3];  // WK = 4, 8, 16
    std::vector<double> ref6, ref8, ref4;
};

Emu emulate(const std::vector<uint8_t>& codes, const std::vector<uint8_t>& s6, const std::vector<float>& W6,
            const std::vector<float>& W8, const std::vector<float>& W4, const Acts& a, uint32_t M, uint32_t N,
            uint32_t K) {
    Emu e;
    const uint32_t P = K / 64u, KB = K / 32u;
    for (auto& y : e.y) y.resize(size_t(M) * N);
    e.ref6.resize(size_t(M) * N);
    e.ref8.resize(size_t(M) * N);
    e.ref4.resize(size_t(M) * N);
    const int wks[3] = {4, 8, 16};
    // owner[v][p]: split-K warp of K/64 step p for WK = wks[v]
    std::vector<uint8_t> owner[3];
    for (int v = 0; v < 3; v++) {
        owner[v].resize(P);
        for (uint32_t w = 0; w < uint32_t(wks[v]); w++)
            for (uint32_t p = (P * w) / wks[v]; p < (P * (w + 1u)) / wks[v]; p++) owner[v][p] = uint8_t(w);
    }
#pragma omp parallel for schedule(dynamic, 4)
    for (long n = 0; n < long(N); n++) {
        const uint8_t* wc = &codes[size_t(n) * K];
        const float* w6 = &W6[size_t(n) * K];
        const float* w8 = &W8[size_t(n) * K];
        const float* w4 = &W4[size_t(n) * K];
        for (uint32_t m = 0; m < M; m++) {
            const uint8_t* xq = &a.hq[size_t(m) * K];
            const float* x = &a.x[size_t(m) * K];
            float acc[3][16] = {};
            double s6d = 0, s8d = 0, s4d = 0;
            for (uint32_t kb = 0; kb < KB; kb++) {
                int32_t p[32], pe[32];
                for (uint32_t j = 0; j < 32u; j++) {
                    const uint8_t qa = xq[kb * 32u + j];
                    const uint32_t cb = wc[kb * 32u + j];
                    p[j] = turbo_e4m3_to_q9(qa) * ((cb & 0x20u) ? -turbo_e2m3_mag8(cb) : turbo_e2m3_mag8(cb));
                    pe[j] = turbo_e4m3_fmt_exp(qa) + turbo_e2m3_fmt_exp(cb);
                    const double xv = x[kb * 32u + j];
                    s6d += xv * double(w6[kb * 32u + j]);
                    s8d += xv * double(w8[kb * 32u + j]);
                    s4d += xv * double(w4[kb * 32u + j]);
                }
                const int32_t ss = int32_t(a.hs[size_t(m) * KB + kb]) + int32_t(s6[size_t(n) * KB + kb]);
                for (int v = 0; v < 3; v++) {
                    float& c = acc[v][owner[v][kb / 2u]];
                    c = turbo_mma_acc_ref(c, p, pe, ss);
                }
            }
            for (int v = 0; v < 3; v++) {
                float sum = acc[v][0];
                for (int w = 1; w < wks[v]; w++) sum += acc[v][w];
                e.y[v][size_t(m) * N + n] = f2bf(sum);
            }
            e.ref6[size_t(m) * N + n] = s6d;
            e.ref8[size_t(m) * N + n] = s8d;
            e.ref4[size_t(m) * N + n] = s4d;
        }
    }
    return e;
}

// E2M3 codes [N][K] (row-major) of a W6 tensor.
std::vector<uint8_t> w6_codes(const std::vector<uint8_t>& w6, uint32_t N, uint32_t K) {
    const uint32_t P = K / 64u;
    std::vector<uint8_t> c(size_t(N) * K);
#pragma omp parallel for schedule(static)
    for (long n = 0; n < long(N); n++)
        for (uint32_t k = 0; k < K; k++)
            c[size_t(n) * K + k] = uint8_t(turbo_w6_tile_code(&w6[(size_t(n >> 3) * P + k / 64u) * kW6TileBytes],
                                                              uint32_t(n) & 7u, k % 64u));
    return c;
}

int wk_index(int wk) { return wk == 4 ? 0 : wk == 8 ? 1 : 2; }

size_t count_diff(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b, size_t n) {
    size_t d = 0;
    for (size_t i = 0; i < n; i++) d += (a[i] != b[i]) ? 1u : 0u;
    return d;
}

// ---------------------------------------------------------------------------------------------
// Cold-L2 timing
// ---------------------------------------------------------------------------------------------
__global__ void l2_flush_read_kernel(const uint4* __restrict__ p, size_t n, uint32_t* sink) {
    uint32_t acc = 0u;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) {
        const uint4 v = p[i];
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0x9E3779B9u) *sink = acc;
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
        CK(cudaMemsetAsync(flush, 0x5A, flush_bytes, g_st));
        CK(cudaStreamSynchronize(g_st));
        CK(cudaMalloc(&sink, sizeof(uint32_t)));
    }
    ~Timer() {
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
        cudaFree(flush);
        cudaFree(sink);
    }
    // `launch` returns false when it did not enqueue its kernel; then (or on any CUDA error) the timing is
    // reported as a failure and -1 is returned instead of a time for work that never ran.
    template <int Warmups = 2, typename F>
    double median_us(cudaStream_t st, int iters, const std::string& what, F&& launch) {
        std::vector<double> t;
        for (int i = 0; i < iters + Warmups; i++) {
            l2_flush_read_kernel<<<192, 512, 0, st>>>(reinterpret_cast<const uint4*>(flush), flush_bytes / 16u, sink);
            if (!launched(true, "L2 flush launch", what)) return -1.0;
            CK(cudaEventRecord(e0, st));
            const bool ok = launch();
            if (!launched(ok, "timed launch", what)) {
                CK(cudaStreamSynchronize(st));
                return -1.0;
            }
            CK(cudaEventRecord(e1, st));
            CK(cudaEventSynchronize(e1));
            float ms = 0.f;
            CK(cudaEventElapsedTime(&ms, e0, e1));
            if (i >= Warmups) t.push_back(double(ms) * 1000.0);
        }
        std::sort(t.begin(), t.end());
        return t[t.size() / 2];
    }
};

struct Summary {
    std::string name;
    uint32_t N, K;
    Err w6, w4;           // weights vs MXFP8
    Err y6, y4;           // M=16 outputs (fp64) vs MXFP8 fp64 product
    double t8[3], t4[3], t6[3], t6best[3];
    std::string best6[3];
};

// Correctness of every W6 config for M = 1..64 (incl. partial 16-row tiles) + the wide-vs-tiled identity.
// A failed launch is reported and its outputs are never compared.
void exactness(const Mat& m, const DevMat& d, const Acts& a, const Emu& emu, cudaStream_t st) {
    const uint32_t N = m.N, K = m.K;
    __nv_bfloat16 *ye = nullptr, *y6 = nullptr, *yt = nullptr;
    CK(cudaMalloc(&ye, size_t(64) * N * 2));
    CK(cudaMalloc(&y6, size_t(64) * N * 2));
    CK(cudaMalloc(&yt, size_t(64) * N * 2));
    const int ncfg = turbo_w6a8_gemv_num_cfgs();
    for (uint32_t M : {1u, 6u, 16u, 17u, 32u, 33u, 48u, 49u, 64u}) {
        const std::string mtag = "M=" + std::to_string(M);
        const Fp8Seg se{d.w6e, d.s6, ye, N};
        const bool mx_ok = launched(launch_mxfp8_gemv_multi(a.xq, a.xs, &se, 1u, K, nullptr, M, nullptr, st),
                                    "MXFP8 GEMV launch", mtag);
        CK(cudaStreamSynchronize(st));
        const std::vector<uint16_t> h_ye =
            mx_ok ? dev_download(reinterpret_cast<uint16_t*>(ye), size_t(M) * N) : std::vector<uint16_t>();
        size_t emu_bad = 0, mx_bad = 0, tile_bad = 0;
        int run = 0;
        std::string worst;
        for (int c = 0; c < ncfg; c++) {
            const std::string ctag = mtag + " " + turbo_w6a8_gemv_cfg_name(c);
            const W6Seg s6{d.w6, d.s6, y6, N};
            const bool ok = launched(launch_w6a8_gemv_multi(a.xq, a.xs, &s6, 1u, K, nullptr, M, st, c),
                                     "W6A8 GEMV launch", ctag);
            CK(cudaStreamSynchronize(st));
            if (!ok) continue;
            run++;
            const std::vector<uint16_t> h = dev_download(reinterpret_cast<uint16_t*>(y6), size_t(M) * N);
            const int wk = turbo_w6a8_gemv_cfg_wk(c);
            const size_t eb = count_diff(h, emu.y[wk_index(wk)], size_t(M) * N);
            if (eb) worst += std::string(" ") + turbo_w6a8_gemv_cfg_name(c) + ":" + std::to_string(eb);
            emu_bad += eb;
            if (wk == 4 && mx_ok) mx_bad += count_diff(h, h_ye, size_t(M) * N);
            if (M > 16u) {  // one wide launch == consecutive 16-row launches
                bool tiles_ok = true;
                for (uint32_t r0 = 0; r0 < M && tiles_ok; r0 += 16u) {
                    const W6Seg t0{d.w6, d.s6, yt + size_t(r0) * N, N};
                    tiles_ok = launched(launch_w6a8_gemv_multi(a.xq + size_t(r0) * K, a.xs + size_t(r0) * K / 32u,
                                                               &t0, 1u, K, nullptr, std::min(16u, M - r0), st, c),
                                        "W6A8 16-row tile launch", ctag + " r0=" + std::to_string(r0));
                }
                CK(cudaStreamSynchronize(st));
                if (tiles_ok) {
                    tile_bad += count_diff(h, dev_download(reinterpret_cast<uint16_t*>(yt), size_t(M) * N),
                                           size_t(M) * N);
                }
            }
        }
        char det[256];
        std::snprintf(det, sizeof(det), "M=%2u: %d/%d configs x %zu outputs, %zu BF16 mismatches%s", M, run, ncfg,
                      size_t(M) * N, emu_bad, worst.c_str());
        check(run == ncfg && emu_bad == 0, "W6A8 GEMV == host FP32 emulation (0-ULP)", det);
        std::snprintf(det, sizeof(det), "M=%2u: %zu mismatches", M, mx_bad);
        check(mx_ok && mx_bad == 0, "WK=4 W6A8 GEMV == MXFP8 GEMV on expanded weights (0-ULP)", det);
        if (M > 16u) {
            std::snprintf(det, sizeof(det), "M=%2u: %zu mismatches", M, tile_bad);
            check(tile_bad == 0, "wide launch == 16-row launches (0-ULP)", det);
        }
    }
    cudaFree(ye);
    cudaFree(y6);
    cudaFree(yt);
}

// 11 row-offset segments of the same tensor (two 8-segment chunks, uneven sizes) == one segment, per config,
// for a narrow and a wide M. Needs N >= 176 (11 segments of >= 2 row groups).
void multi_segment(const Mat& m, const DevMat& d, const Acts& a, cudaStream_t st) {
    const uint32_t N = m.N, K = m.K, groups = N / 8u;
    constexpr uint32_t kSegs = 11u;
    if (groups < 2u * kSegs) return;
    W6Seg segs[kSegs];
    __nv_bfloat16 *y1 = nullptr, *ys = nullptr;
    CK(cudaMalloc(&y1, size_t(64) * N * 2));
    CK(cudaMalloc(&ys, size_t(64) * N * 2));
    uint32_t r0[kSegs + 1u];
    r0[0] = 0u;
    for (uint32_t i = 0; i < kSegs; i++) {
        const uint32_t g = (i + 1u == kSegs) ? groups - r0[i] / 8u : groups / kSegs + (i % 3u) - 1u;
        r0[i + 1u] = r0[i] + 8u * g;
    }
    size_t bad = 0;
    int run = 0, want = 0;
    for (uint32_t M : {1u, 33u}) {
        for (int c = 0; c < turbo_w6a8_gemv_num_cfgs(); c++) {
            want++;
            for (uint32_t i = 0; i < kSegs; i++) {
                const uint32_t n = r0[i + 1u] - r0[i];
                segs[i] = {d.w6 + size_t(r0[i]) * K * 3u / 4u, d.s6 + size_t(r0[i]) * K / 32u,
                           ys + size_t(M) * r0[i], n};
            }
            const W6Seg one{d.w6, d.s6, y1, N};
            const std::string tag = "M=" + std::to_string(M) + " " + turbo_w6a8_gemv_cfg_name(c);
            const bool ok = launched(launch_w6a8_gemv_multi(a.xq, a.xs, &one, 1u, K, nullptr, M, st, c),
                                     "W6A8 single-segment launch", tag) &&
                            launched(launch_w6a8_gemv_multi(a.xq, a.xs, segs, kSegs, K, nullptr, M, st, c),
                                     "W6A8 11-segment launch", tag);
            CK(cudaStreamSynchronize(st));
            if (!ok) continue;
            run++;
            const auto h1 = dev_download(reinterpret_cast<uint16_t*>(y1), size_t(M) * N);
            const auto hs = dev_download(reinterpret_cast<uint16_t*>(ys), size_t(M) * N);
            for (uint32_t i = 0; i < kSegs; i++) {
                const uint32_t n = r0[i + 1u] - r0[i];
                for (uint32_t r = 0; r < M; r++)
                    for (uint32_t j = 0; j < n; j++)
                        bad += (hs[size_t(M) * r0[i] + size_t(r) * n + j] != h1[size_t(r) * N + r0[i] + j]) ? 1u : 0u;
            }
        }
    }
    check(run == want && bad == 0, "11 row-offset segments (2 chunks) == 1 segment (0-ULP)",
          std::to_string(run) + "/" + std::to_string(want) + " launches, " + std::to_string(bad) + " mismatches");
    cudaFree(y1);
    cudaFree(ys);
}

void perf(const Mat& m, const DevMat& d, const Acts& a, int iters, cudaStream_t st, Timer& tm, Summary& s) {
    const uint32_t N = m.N, K = m.K;
    __nv_bfloat16* y = nullptr;
    CK(cudaMalloc(&y, size_t(64) * N * 2));
    const double b8 = double(N) * K * (1.0 + 1.0 / 32.0);
    const double b6 = double(N) * K * (0.75 + 1.0 / 32.0);
    const double b4 = double(N) * K * (0.5 + 1.0 / 32.0);
    const int ncfg = turbo_w6a8_gemv_num_cfgs();
    const uint32_t Ms[5] = {1u, 6u, 16u, 32u, 64u};
    for (int mi = 0; mi < 5; mi++) {
        const uint32_t M = Ms[mi];
        const Fp8Seg s8{d.w8, d.s8, y, N};
        const W4Seg s4{d.w4, d.s4, y, N};
        const W6Seg s6{d.w6, d.s6, y, N};
        const std::string mtag = m.name + " M=" + std::to_string(M);
        const double t8 = tm.median_us(st, iters, mtag + " MXFP8", [&] {
            return launch_mxfp8_gemv_multi(a.xq, a.xs, &s8, 1u, K, nullptr, M, nullptr, st); });
        const double t4 = tm.median_us(st, iters, mtag + " W4A8", [&] {
            return launch_w4a8_gemv_multi(a.xq, a.xs, &s4, 1u, K, nullptr, M, st, -1); });
        const double t6 = tm.median_us(st, iters, mtag + " W6A8", [&] {
            return launch_w6a8_gemv_multi(a.xq, a.xs, &s6, 1u, K, nullptr, M, st, -1); });
        if (t8 < 0.0 || t4 < 0.0 || t6 < 0.0) continue;  // reported by median_us
        double best = 1e30;
        int best_c = -1;
        std::string row;
        for (int c = 0; c < ncfg; c++) {
            const double tc = tm.median_us(st, iters, mtag + " " + turbo_w6a8_gemv_cfg_name(c), [&] {
                return launch_w6a8_gemv_multi(a.xq, a.xs, &s6, 1u, K, nullptr, M, st, c); });
            if (tc < 0.0) continue;
            char cell[48];
            std::snprintf(cell, sizeof(cell), " %s=%.1f", turbo_w6a8_gemv_cfg_name(c), tc);
            row += cell;
            if (tc < best) { best = tc; best_c = c; }
        }
        std::printf("  M=%2u  MXFP8 %8.2f us %6.1f GB/s | W4A8 %8.2f us %6.1f GB/s | W6A8 %8.2f us %6.1f GB/s "
                    "(x%.2f vs MXFP8, best %s %.2f us)\n",
                    M, t8, b8 / t8 * 1e-3, t4, t4 > 0 ? b4 / t4 * 1e-3 : 0.0, t6, b6 / t6 * 1e-3, t8 / t6,
                    turbo_w6a8_gemv_cfg_name(best_c), best);
        std::printf("        cfgs (us):%s\n", row.c_str());
        if (mi < 3) {
            s.t8[mi] = t8;
            s.t4[mi] = t4;
            s.t6[mi] = t6;
            s.t6best[mi] = best;
            s.best6[mi] = turbo_w6a8_gemv_cfg_name(best_c);
        }
    }
    cudaFree(y);
}

void registry_dispatch(const Mat& m, const DevMat& d, cudaStream_t st);

void run_matrix(const Mat& m, int iters, cudaStream_t st, Timer& tm, std::vector<Summary>& out) {
    std::printf("\n=== %s [%u x %u] (%s) ===\n", m.name.c_str(), m.N, m.K, m.real ? "real" : "synthetic");
    DevMat d;
    if (!setup_matrix(m, d, st)) {  // reported; nothing downstream may read the unwritten buffers
        free_matrix(d);
        return;
    }
    const std::vector<float> W8 = deq_l1(m.w8, m.s8, m.N, m.K);
    const std::vector<float> W6 = deq_w6(d.h_w6, d.h_s6, m.N, m.K);
    std::vector<uint8_t> w4e;
    w4e = dev_download(d.w4e, size_t(m.N) * m.K);
    const std::vector<float> W4 = deq_l1(w4e, d.h_s4, m.N, m.K);
    check(deq_l1(dev_download(d.w6e, size_t(m.N) * m.K), d.h_s6, m.N, m.K) == W6,
          "dequant(expanded W6) == dequant(E2M3 codes)", "(exact)");
    Summary s{};
    s.name = m.name;
    s.N = m.N;
    s.K = m.K;
    s.w6 = compare(W6, W8, W8.size());
    s.w4 = compare(W4, W8, W8.size());

    Acts a = make_acts(64u, m.K, 0xACE0u + m.K, st);
    if (!a.ok) {
        cudaFree(a.xq);
        cudaFree(a.xs);
        free_matrix(d);
        return;
    }
    const Emu emu = emulate(w6_codes(d.h_w6, m.N, m.K), d.h_s6, W6, W8, W4, a, 64u, m.N, m.K);
    const size_t n16 = size_t(16) * m.N;
    s.y6 = compare(emu.ref6, emu.ref8, n16);
    s.y4 = compare(emu.ref4, emu.ref8, n16);
    std::printf("  accuracy vs MXFP8 (weights: %zu values; outputs: fp64, M=16 rows):\n", W8.size());
    std::printf("    W6 weights  rel_L2 %.6f  cos %.8f  max_abs %.4g (|w|max %.4g)  exact %.2f%%\n",
                s.w6.rel_l2, s.w6.cosine, s.w6.max_abs, s.w6.ref_amax, 100.0 * s.w6.exact);
    std::printf("    W4 weights  rel_L2 %.6f  cos %.8f  max_abs %.4g  exact %.2f%%\n",
                s.w4.rel_l2, s.w4.cosine, s.w4.max_abs, 100.0 * s.w4.exact);
    std::printf("    W6 outputs  rel_L2 %.6f  cos %.8f  max_abs %.4g (|y|max %.4g)\n",
                s.y6.rel_l2, s.y6.cosine, s.y6.max_abs, s.y6.ref_amax);
    std::printf("    W4 outputs  rel_L2 %.6f  cos %.8f  max_abs %.4g\n", s.y4.rel_l2, s.y4.cosine, s.y4.max_abs);

    exactness(m, d, a, emu, st);
    multi_segment(m, d, a, st);
    if (m.name == "L03.q_b.w") registry_dispatch(m, d, st);
    perf(m, d, a, iters, st, tm, s);
    out.push_back(s);
    cudaFree(a.xq);
    cudaFree(a.xs);
    free_matrix(d);
}

std::vector<uint16_t> dl_bf16(const __nv_bfloat16* p, size_t n) {
    return dev_download(reinterpret_cast<const uint16_t*>(p), n);
}

// Mixed W6 key + W4 key + plain MXFP8 segments in one launch_mxfp8_gemv_multi call (the hybrid profile's KDA /
// MLA launch shapes) == the direct W6A8 / W4A8 / MXFP8 launches, 0-ULP.
void registry_mixed(const DevMat& d, const Acts& a, __nv_bfloat16* const* y, cudaStream_t st) {
    const uint32_t N = d.N, K = d.K;
    for (uint32_t M : {6u, 40u}) {
        const std::string tag = "M=" + std::to_string(M);
        const Fp8Seg mix[3] = {{d.w8, d.s8, y[0], N}, {d.w4e, d.s4, y[1], N}, {d.w6e, d.s6, y[2], N}};
        bool ok = launched(launch_mxfp8_gemv_multi(a.xq, a.xs, mix, 3u, K, nullptr, M, nullptr, st),
                           "mixed W6 + W4 + MXFP8 launch_mxfp8_gemv_multi", tag);
        const W6Seg r6{d.w6, d.s6, y[3], N};
        ok = ok && launched(launch_w6a8_gemv_multi(a.xq, a.xs, &r6, 1u, K, nullptr, M, st), "direct W6A8", tag);
        // The direct W4A8 launch with the automatic config (one wide launch for 17..64 rows) is exactly what the
        // registry dispatch runs; its relation to 16-row launches is checked in bench/test_turbo_nvfp4.
        const W4Seg r4{d.w4, d.s4, y[4], N};
        ok = ok && launched(launch_w4a8_gemv_multi(a.xq, a.xs, &r4, 1u, K, nullptr, M, st), "direct W4A8", tag);
        const Fp8Seg r8{d.w6e, d.s6, y[5], N};
        ok = ok && launched(launch_mxfp8_gemv_multi(a.xq, a.xs, &r8, 1u, K, nullptr, M, nullptr, st),
                            "direct MXFP8", tag);
        CK(cudaStreamSynchronize(st));
        if (!ok) continue;
        const size_t n = size_t(M) * N;
        const bool same6 = dl_bf16(y[0], n) == dl_bf16(y[3], n);
        const bool same4 = dl_bf16(y[1], n) == dl_bf16(y[4], n);
        const bool same8 = dl_bf16(y[2], n) == dl_bf16(y[5], n);
        check(same6 && same4 && same8, "mixed W6 key + W4 key + MXFP8 segments == direct launches (0-ULP)",
              tag + (same6 ? "" : " W6 differs") + (same4 ? "" : " W4 differs") + (same8 ? "" : " MXFP8 differs"));
    }
}

#ifdef KIMI_HAS_PREFILL_V7
// Prefill consumers that rebuild W6 / W4 tiles on chip (no expansion in DRAM): the prefill_v7 L1-direct GEMM below
// 256 rows (fused, graph-capturable) and the prefill_v7 repack (single and multi-segment) on W6 / W4 keys must equal
// the same launches on unregistered MXFP8 copies of the expanded weights, byte for byte.
void registry_fused_prefill(const DevMat& d, const Acts& a, __nv_bfloat16* const (&y)[6], cudaStream_t st) {
    const uint32_t N = d.N, K = d.K;
    const size_t nk = size_t(N) * K;
    uint8_t* w4c = nullptr;  // d.w4e is the W4 key: its unregistered copy is the expanded-W4 reference
    CK(cudaMalloc(&w4c, nk));
    CK(cudaMemcpy(w4c, d.w4e, nk, cudaMemcpyDeviceToDevice));
    bool l1 = true;
    for (uint32_t M : {48u, 64u}) {
        const size_t n = size_t(M) * N;
        const bool ok = kimi_v7::launch_dense_mxfp8_l1_direct_v7(a.xq, a.xs, d.w8, d.s8, y[0], M, N, K, st) &&
                        kimi_v7::launch_dense_mxfp8_l1_direct_v7(a.xq, a.xs, d.w6e, d.s6, y[1], M, N, K, st) &&
                        kimi_v7::launch_dense_mxfp8_l1_direct_v7(a.xq, a.xs, d.w4e, d.s4, y[2], M, N, K, st) &&
                        kimi_v7::launch_dense_mxfp8_l1_direct_v7(a.xq, a.xs, w4c, d.s4, y[3], M, N, K, st);
        CK(cudaStreamSynchronize(st));
        l1 = l1 && ok && dl_bf16(y[0], n) == dl_bf16(y[1], n) && dl_bf16(y[2], n) == dl_bf16(y[3], n);
    }
    check(l1, "prefill_v7 L1-direct M=48/64 on W6 / W4 keys == MXFP8 on the expanded copies (fused, 0-ULP)", "");

    bool cap = false;
    if (cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed) == cudaSuccess) {
        const bool ok = kimi_v7::launch_dense_mxfp8_l1_direct_v7(a.xq, a.xs, d.w8, d.s8, y[4], 64u, N, K, st);
        cudaGraph_t g = nullptr;
        cudaGraphExec_t ge = nullptr;
        cap = cudaStreamEndCapture(st, &g) == cudaSuccess && g && ok &&
              cudaGraphInstantiate(&ge, g, 0) == cudaSuccess && cudaGraphLaunch(ge, st) == cudaSuccess &&
              cudaStreamSynchronize(st) == cudaSuccess;
        if (ge) cudaGraphExecDestroy(ge);
        if (g) cudaGraphDestroy(g);
    }
    (void)cudaGetLastError();
    check(cap && dl_bf16(y[4], size_t(64) * N) == dl_bf16(y[1], size_t(64) * N),
          "fused W6 prefill GEMM records into a CUDA graph and replays bit-identically", "");

    kimi_v7::Mxfp8WeightV7 r[4];
    for (auto& w : r) CK(w.alloc(N, K) ? cudaSuccess : cudaErrorMemoryAllocation);
    const auto same = [&](const kimi_v7::Mxfp8WeightV7& x, const kimi_v7::Mxfp8WeightV7& z) {
        return dev_download(reinterpret_cast<const uint8_t*>(x.d_w), nk) ==
                   dev_download(reinterpret_cast<const uint8_t*>(z.d_w), nk) &&
               dev_download(reinterpret_cast<const uint8_t*>(x.d_s), nk / 32u) ==
                   dev_download(reinterpret_cast<const uint8_t*>(z.d_s), nk / 32u);
    };
    bool rp = kimi_v7::launch_repack_mxfp8_v7(d.w8, d.s8, r[0], st) &&
              kimi_v7::launch_repack_mxfp8_v7(d.w6e, d.s6, r[1], st) &&
              kimi_v7::launch_repack_mxfp8_v7(d.w4e, d.s4, r[2], st) &&
              kimi_v7::launch_repack_mxfp8_v7(w4c, d.s4, r[3], st);
    CK(cudaStreamSynchronize(st));
    rp = rp && same(r[0], r[1]) && same(r[2], r[3]);
    check(rp, "prefill_v7 repack of W6 / W4 keys == repack of the expanded copies (byte-exact)", "");

    for (auto& w : r) CK(cudaMemsetAsync(w.d_w, 0xA5, nk, st));
    kimi_v7::Mxfp8RepackSeg key[2] = {{d.w8, d.s8, r[0].d_w, r[0].d_s, N}, {d.w4e, d.s4, r[2].d_w, r[2].d_s, N}};
    kimi_v7::Mxfp8RepackSeg ref[2] = {{d.w6e, d.s6, r[1].d_w, r[1].d_s, N}, {w4c, d.s4, r[3].d_w, r[3].d_s, N}};
    bool mp = kimi_v7::launch_repack_mxfp8_multi_v7(key, 2u, K, st) &&
              kimi_v7::launch_repack_mxfp8_multi_v7(ref, 2u, K, st);
    CK(cudaStreamSynchronize(st));
    mp = mp && same(r[0], r[1]) && same(r[2], r[3]);
    check(mp, "prefill_v7 multi-segment repack of W6 + W4 keys == the expanded copies (byte-exact)", "");

    // Byte-aligned activation scales: the fused GEMM needs 2 B, so W6 / W4 keys take the expansion path instead of
    // failing, with the same outputs and nothing latched. y[1] / y[3] hold the M = 64 W6 / expanded-W4 results.
    {
        const size_t xsb = size_t(64) * K / 32u;
        uint8_t* xs_buf = nullptr;
        CK(cudaMalloc(&xs_buf, xsb + 16u));
        CK(cudaMemcpy(xs_buf + 1u, a.xs, xsb, cudaMemcpyDeviceToDevice));
        (void)attn_res_take_launch_error();
        const size_t n = size_t(64) * N;
        const bool ok = kimi_v7::launch_dense_mxfp8_l1_direct_v7(a.xq, xs_buf + 1u, d.w8, d.s8, y[4], 64u, N, K, st) &&
                        kimi_v7::launch_dense_mxfp8_l1_direct_v7(a.xq, xs_buf + 1u, d.w4e, d.s4, y[5], 64u, N, K, st);
        CK(cudaStreamSynchronize(st));
        check(ok && attn_res_take_launch_error() == cudaSuccess && dl_bf16(y[4], n) == dl_bf16(y[1], n) &&
                  dl_bf16(y[5], n) == dl_bf16(y[3], n),
              "prefill_v7 L1-direct M=64 with byte-aligned xs on W6 / W4 keys falls back (same outputs, no error)", "");
        cudaFree(xs_buf);
    }

    // A repack destination that is not 16 B aligned is rejected before any store; the turbo hook latches it.
    {
        kimi_v7::Mxfp8WeightV7 bad = r[0];
        bad.d_w = reinterpret_cast<uint2*>(reinterpret_cast<uint8_t*>(r[0].d_w) + 8u);
        (void)attn_res_take_launch_error();
        const bool single = kimi_v7::launch_repack_mxfp8_v7(d.w8, d.s8, bad, st);
        const int hook6 = fused_repack_v7(d.w8, d.s8, N, K, bad.d_w, bad.d_s, st);
        const cudaError_t l6 = attn_res_take_launch_error();
        const int hook4 = fused_repack_v7(d.w4e, d.s4, N, K, bad.d_w, bad.d_s, st);
        const cudaError_t l4 = attn_res_take_launch_error();
        check(!single && hook6 == -1 && l6 != cudaSuccess && hook4 == -1 && l4 != cudaSuccess,
              "repack into a misaligned destination is rejected (single entry) and latched (W6 / W4 hook)", "");
    }
    for (auto& w : r) w.free();
    cudaFree(w4c);
}
#endif  // KIMI_HAS_PREFILL_V7

// --turbo registry on W6 keys: decode GEMV split, prefill GEMM expansion, materialize hook, L2 prefetch, error
// latching. The MXFP8 buffers act as keys exactly as LoadedLayer pointers do in the engine; d.w4e stands in as the
// key of the W4 tensor.
void registry_dispatch(const Mat& m, const DevMat& d, cudaStream_t st) {
    std::printf("  --turbo registry (this build: KIMI_TURBO_PROFILE %u = %s)\n", turbo_profile(),
                turbo_profile_name(turbo_profile()));
    const uint32_t N = m.N, K = m.K;
    Acts a = make_acts(64u, K, 0xD15Bu, st);
    __nv_bfloat16* y[6] = {};
    for (auto& p : y) CK(cudaMalloc(&p, size_t(64) * N * 2));
    static int owner = 0;
    (void)attn_res_take_launch_error();
    const bool reg = a.ok && turbo_claim(&owner) &&
                     turbo_register(&owner, d.w8, d.s8, d.w6, d.s6, N, K, TurboFmt::kW6) &&
                     turbo_register(&owner, d.w4e, d.s4, d.w4, d.s4, N, K, TurboFmt::kW4);
    check(reg, "turbo_register W6 + W4 keys", "");
    if (reg) {
        const uint8_t *tw = nullptr, *ts = nullptr, *uw = nullptr, *us = nullptr;
        const int k6 = turbo_resolve(d.w8 + size_t(8) * K, d.s8 + size_t(8) * K / 32u, 8u, K, &tw, &ts);
        const int k4 = turbo_resolve(d.w4e, d.s4, N, K, &uw, &us);
        check(k6 == kTurboKeyW6 && tw == d.w6 + size_t(8) * K * 3u / 4u && ts == d.s6 + size_t(8) * K / 32u &&
                  k4 == kTurboKeyW4 && uw == d.w4 && us == d.s4,
              "turbo_resolve returns the format and row-offset tiles", "");
        registry_mixed(d, a, y, st);
#ifdef KIMI_HAS_PREFILL_V7
        registry_fused_prefill(d, a, y, st);
#endif

        const bool g6 = launched(launch_mxfp8_prefill_gemm(a.xq, a.xs, d.w8, d.s8, y[0], 64u, N, K, st),
                                 "prefill GEMM on a W6 key") &&
                        launched(launch_mxfp8_prefill_gemm(a.xq, a.xs, d.w6e, d.s6, y[1], 64u, N, K, st),
                                 "prefill GEMM on the expanded copy") &&
                        launched(launch_mxfp8_prefill_gemm(a.xq, a.xs, d.w4e, d.s4, y[2], 64u, N, K, st),
                                 "prefill GEMM on a W4 key") &&
                        launched(launch_w4a8_prefill_gemm(a.xq, a.xs, d.w4, d.s4, y[3], 64u, N, K, st),
                                 "direct W4A8 prefill GEMM");
        CK(cudaStreamSynchronize(st));
        check(g6 && dl_bf16(y[0], size_t(64) * N) == dl_bf16(y[1], size_t(64) * N) &&
                  dl_bf16(y[2], size_t(64) * N) == dl_bf16(y[3], size_t(64) * N),
              "prefill GEMM M=64: W6 key == MXFP8 on expanded W6, W4 key == W4A8 GEMM", "(0-ULP)");

        const uint32_t half = (N / 16u) * 8u;
        const uint8_t* w = d.w8 + size_t(half) * K;
        const uint8_t* s = d.s8 + size_t(half) * K / 32u;
        const uint32_t rows = N - half;
        const bool mat = turbo_materialize_l1(&w, &s, &rows, 1u, K, st);
        CK(cudaStreamSynchronize(st));
        check(mat && w != d.w8 + size_t(half) * K && s == d.s6 + size_t(half) * K / 32u &&
                  dev_download(w, size_t(rows) * K) == dev_download(d.w6e + size_t(half) * K, size_t(rows) * K),
              "materialize hook expands a W6 key at a row offset exactly", "");

        const void* pf = d.w8 + size_t(8) * K;
        uint32_t pf_b = 4096u;
        turbo_l2_prefetch_target(pf, pf_b);
        const void* pt = d.w8 + size_t(N - 8u) * K;
        uint32_t pt_b = 64u * K;
        turbo_l2_prefetch_target(pt, pt_b);
        check(pf == d.w6 + size_t(6) * K && pf_b == 3072u && pt == d.w6 + size_t(N - 8u) * K * 3u / 4u &&
                  pt_b == 6u * K,
              "L2 prefetch of a W6 key targets its W6 tiles (3/4 bytes, clamped at the tensor end)", "");

        const Fp8Seg mis = {d.w8 + size_t(4) * K, d.s8 + size_t(4) * K / 32u, y[0], 8u};
        const bool mis_ok = launch_mxfp8_gemv_multi(a.xq, a.xs, &mis, 1u, K, nullptr, 1u, nullptr, st);
        check(!mis_ok && attn_res_take_launch_error() != cudaSuccess, "misaligned W6 key fails and latches", "");
        RdmaQuarterHook rh{};
        rh.stage_buf = y[1];
        const Fp8Seg key = {d.w8, d.s8, y[0], N};
        const bool staged = launch_mxfp8_gemv_multi(a.xq, a.xs, &key, 1u, K, nullptr, 1u, &rh, st);
        check(!staged && attn_res_take_launch_error() != cudaSuccess, "RDMA staging on a W6 key fails and latches", "");

        const uint8_t* cw = d.w8;
        const uint8_t* cs = d.s8;
        uint32_t cn = N;
        bool refused = false;
        if (cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed) == cudaSuccess) {
            refused = !turbo_materialize_l1(&cw, &cs, &cn, 1u, K, st) && cw == d.w8;
            cudaGraph_t g = nullptr;
            if (cudaStreamEndCapture(st, &g) == cudaSuccess && g) cudaGraphDestroy(g);
        }
        (void)cudaGetLastError();
        check(refused, "W6 -> MXFP8 expansion refuses graph capture", "");
    }
    if (a.ok) {
        const W6Seg sg{d.w6, d.s6, y[0], N};
        const bool bad_xq = launch_w6a8_gemv_multi(a.xq + 4, a.xs, &sg, 1u, K, nullptr, 1u, st);
        const bool bad_xs = launch_w6a8_gemv_multi(a.xq, a.xs + 1, &sg, 1u, K, nullptr, 1u, st);
        check(!bad_xq && !bad_xs && cudaGetLastError() == cudaSuccess,
              "launch_w6a8_gemv_multi rejects misaligned activations / scales", "");
    }
    turbo_unregister_all(&owner);
    check(!turbo_active() && turbo_hooks().split_gemv.load() == nullptr, "turbo_unregister_all resets hooks", "");
    CK(cudaStreamSynchronize(st));
    for (auto* p : y) cudaFree(p);
    cudaFree(a.xq);
    cudaFree(a.xs);
}

// ---------------------------------------------------------------------------------------------
// --full: every MXFP8 L1 tensor of the pack -> W6 and W4 on the GPU (time, bytes, weight error)
// ---------------------------------------------------------------------------------------------
__global__ void l1_err_kernel(const uint8_t* __restrict__ aw, const uint8_t* __restrict__ as,
                              const uint8_t* __restrict__ bw, const uint8_t* __restrict__ bs,
                              uint32_t K, uint64_t segs, double* acc, uint32_t* max_bits)
{
    const uint64_t idx = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    double dd = 0.0, rr = 0.0;
    float mx = 0.0f;
    if (idx < segs) {
        const uint32_t P = K >> 6u, KB = K >> 5u;
        const uint64_t tile = idx >> 5u;
        const uint32_t g = uint32_t(idx >> 2u) & 7u, sg = uint32_t(idx) & 3u;
        const uint64_t n = (tile / P) * 8u + g;
        const uint32_t k0 = uint32_t(tile % P) * 64u + sg * 16u;
        const uint64_t off = tile * 512u + g * 64u + sg * 16u;
        const float sa = exp2f(float(int(as[n * KB + k0 / 32u]) - 127));
        const float sb = exp2f(float(int(bs[n * KB + k0 / 32u]) - 127));
        const uint4 va = *reinterpret_cast<const uint4*>(aw + off), vb = *reinterpret_cast<const uint4*>(bw + off);
        const uint32_t wa[4] = {va.x, va.y, va.z, va.w}, wb[4] = {vb.x, vb.y, vb.z, vb.w};
#pragma unroll
        for (int i = 0; i < 16; i++) {
            const float x = float(turbo_e4m3_to_q9(uint8_t(wa[i >> 2] >> (8 * (i & 3))))) * (1.0f / 512.0f) * sa;
            const float y = float(turbo_e4m3_to_q9(uint8_t(wb[i >> 2] >> (8 * (i & 3))))) * (1.0f / 512.0f) * sb;
            const double df = double(y) - double(x);
            dd += df * df;
            rr += double(x) * double(x);
            mx = fmaxf(mx, fabsf(y - x));
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        dd += __shfl_xor_sync(0xFFFFFFFFu, dd, o);
        rr += __shfl_xor_sync(0xFFFFFFFFu, rr, o);
        mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, o));
    }
    if ((threadIdx.x & 31u) == 0u) {
        atomicAdd(acc, dd);
        atomicAdd(acc + 1, rr);
        atomicMax(max_bits, __float_as_uint(mx));
    }
}

bool is_turbo_set(const std::string& n) {
    static const char* sfx[] = {".qkvg.w", ".o_proj.w", ".q_a.w", ".q_b.w", ".kv_a.w", ".g_proj.w", ".idx_wq.w",
                                ".mlp_gate.w", ".mlp_up.w", ".mlp_down.w", ".down_proj.w", ".up_proj.w"};
    if (n.rfind("L", 0) != 0) return false;
    for (const char* s : sfx)
        if (n.size() > std::strlen(s) && n.compare(n.size() - std::strlen(s), std::strlen(s), s) == 0) return true;
    return false;
}

struct Agg {
    uint32_t tensors = 0;
    uint64_t weights = 0, b8 = 0, b6 = 0, b4 = 0;
    double t6_ms = 0, t4_ms = 0, d6 = 0, d4 = 0, r = 0;
    float mx6 = 0, mx4 = 0;
};

void print_agg(const char* what, const Agg& a) {
    const double gib = 1024.0 * 1024.0 * 1024.0;
    std::printf("  %-34s %4u tensors %6.2f Gweights | MXFP8 %6.3f GiB  W6 %6.3f GiB (saves %6.3f GiB)  "
                "W4 %6.3f GiB (saves %6.3f GiB)\n", what, a.tensors, double(a.weights) * 1e-9, a.b8 / gib,
                a.b6 / gib, (a.b8 - a.b6) / gib, a.b4 / gib, (a.b8 - a.b4) / gib);
    std::printf("  %-34s weight rel_L2 vs MXFP8: W6 %.6f  W4 %.6f | max_abs W6 %.4g W4 %.4g | GPU convert "
                "W6 %.1f ms (%.0f GB/s in)  W4 %.1f ms\n", "", std::sqrt(a.d6 / a.r), std::sqrt(a.d4 / a.r),
                double(a.mx6), double(a.mx4), a.t6_ms, double(a.b8) / (a.t6_ms * 1e6), a.t4_ms);
}

void full_pack(const PackFile& pf, cudaStream_t st) {
    std::printf("\n=== full pack: every MXFP8 L1 tensor -> W6 / W4 on the GPU ===\n");
    std::vector<const kimi_v6::PackV6TensorDesc*> list;
    uint64_t max_w = 0;
    for (const auto& t : pf.tens) {
        if (t.dtype != kimi_v6::DTYPE_MXFP8_L1_W) continue;
        list.push_back(&t);
        max_w = std::max<uint64_t>(max_w, t.byte_len);
    }
    uint8_t *w8, *s8, *w6, *s6, *w6e, *w4, *s4, *w4e;
    double* acc;
    uint32_t *mxb, *bad;
    CK(cudaMalloc(&w8, max_w));
    CK(cudaMalloc(&s8, max_w / 32u));
    CK(cudaMalloc(&w6, max_w / 4u * 3u));  // 384 B per 512 B MXFP8 tile
    CK(cudaMalloc(&s6, max_w / 32u));
    CK(cudaMalloc(&w6e, max_w));
    CK(cudaMalloc(&w4, max_w / 2u));
    CK(cudaMalloc(&s4, max_w / 32u));
    CK(cudaMalloc(&w4e, max_w));
    CK(cudaMalloc(&acc, 4 * sizeof(double)));
    CK(cudaMalloc(&mxb, 2 * sizeof(uint32_t)));
    CK(cudaMalloc(&bad, sizeof(uint32_t)));
    CK(cudaMemsetAsync(bad, 0, 4, st));
    cudaEvent_t e0, e1, e2;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    CK(cudaEventCreate(&e2));
    Agg turbo, other, all;
    std::vector<uint8_t> hw, hs;
    const auto wall0 = std::chrono::steady_clock::now();
    for (const auto* t : list) {
        const std::string name = t->name;
        const auto* ts = pf.find(name.substr(0, name.size() - 1u) + "s");
        const uint32_t N = t->dims[0], K = t->dims[1];
        const uint64_t expected_sc = (uint64_t(N) * K) / 32u;
        if (!ts || N == 0u || K == 0u || uint64_t(N) * K != t->byte_len || ts->byte_len != expected_sc ||
            (N & 7u) || (K & 63u) || !pf.read(*t, hw) || !pf.read(*ts, hs) ||
            hw.size() != t->byte_len || hs.size() != expected_sc) {
            check(false, "full-pack tensor read", name);
            continue;
        }
        CK(cudaMemcpyAsync(w8, hw.data(), hw.size(), cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(s8, hs.data(), hs.size(), cudaMemcpyHostToDevice, st));
        CK(cudaEventRecord(e0, st));
        bool ok = launched(launch_turbo_quant_l1_to_w6(w8, s8, w6, s6, N, K, st, bad), "full-pack W6 quantizer", name);
        CK(cudaEventRecord(e1, st));
        ok = ok && launched(launch_turbo_quant_l1_to_w4(w8, s8, w4, s4, N, K, st, bad), "full-pack W4 quantizer", name);
        CK(cudaEventRecord(e2, st));
        ok = ok && launched(launch_turbo_expand_w6_to_l1(w6, w6e, N, K, st), "full-pack W6 expansion", name) &&
             launched(launch_turbo_expand_w4_to_l1(w4, w4e, N, K, st), "full-pack W4 expansion", name);
        if (ok) {
            CK(cudaMemsetAsync(acc, 0, 4 * sizeof(double), st));
            CK(cudaMemsetAsync(mxb, 0, 2 * sizeof(uint32_t), st));
            const uint64_t segs = uint64_t(N) * K / 16u;
            const uint32_t blocks = uint32_t((segs + 255u) / 256u);
            l1_err_kernel<<<blocks, 256, 0, st>>>(w8, s8, w6e, s6, K, segs, acc, mxb);
            ok = launched(true, "full-pack W6 error kernel", name);
            if (ok) l1_err_kernel<<<blocks, 256, 0, st>>>(w8, s8, w4e, s4, K, segs, acc + 2, mxb + 1);
            ok = ok && launched(true, "full-pack W4 error kernel", name);
        }
        CK(cudaStreamSynchronize(st));  // the next tensor's uploads must not overwrite buffers still in use
        if (!ok) continue;
        float ms6 = 0, ms4 = 0;
        CK(cudaEventElapsedTime(&ms6, e0, e1));
        CK(cudaEventElapsedTime(&ms4, e1, e2));
        const std::vector<double> h = dev_download(acc, 4u);
        const std::vector<uint32_t> m = dev_download(mxb, 2u);
        float mx6, mx4;
        std::memcpy(&mx6, &m[0], 4);
        std::memcpy(&mx4, &m[1], 4);
        const uint64_t nk = uint64_t(N) * K;
        for (Agg* a : {is_turbo_set(name) ? &turbo : &other, &all}) {
            a->tensors++;
            a->weights += nk;
            a->b8 += nk + nk / 32u;
            a->b6 += nk * 3u / 4u + nk / 32u;
            a->b4 += nk / 2u + nk / 32u;
            a->t6_ms += ms6;
            a->t4_ms += ms4;
            a->d6 += h[0];
            a->r += h[1];
            a->d4 += h[2];
            a->mx6 = std::max(a->mx6, mx6);
            a->mx4 = std::max(a->mx4, mx4);
        }
    }
    const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - wall0).count();
    const uint32_t nbad = dev_download(bad, 1)[0];
    check(nbad == 0u, "full pack: no NaN E4M3 bytes / reserved scales", "");
    print_agg("--turbo set (attn/MLA/dense FFN/MoE TP6)", turbo);
    print_agg("other MXFP8 (lm_head, kv_b, KDA f/b, ...)", other);
    print_agg("all MXFP8 L1 tensors", all);
    std::printf("  wall time incl. pread + H2D + both converters + error kernels: %.1f s\n", wall);
    for (void* p : {(void*)w8, (void*)s8, (void*)w6, (void*)s6, (void*)w6e, (void*)w4, (void*)s4, (void*)w4e,
                    (void*)acc, (void*)mxb, (void*)bad}) cudaFree(p);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    cudaEventDestroy(e2);
}

#if KIMI_W6A8_REG80
struct RegShape {
    const char* name;
    uint32_t K;
    std::vector<uint32_t> cols;
    bool draft = false;
    bool residual = false;
};

// Every packed W6 bit pattern is a legal weight. Keep the UE8M0 scales close to one.
__global__ void fill_reg_weights(uint8_t* p, size_t count, bool scales) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
        uint32_t v = uint32_t(i) + 0x9e3779b9u;
        v = (v ^ (v >> 16)) * 0x85ebca6bu;
        v = (v ^ (v >> 13)) * 0xc2b2ae35u;
        v ^= v >> 16;
        p[i] = scales ? uint8_t(124u + (v & 7u)) : uint8_t(v);
    }
}

struct RegBuffers {
    static constexpr uint32_t rows = 65;  // includes a trailing canary row after the widest launch
    uint8_t *weights, *scales;
    __nv_bfloat16* out[2];
    KimiStepState* state;
    Acts a;
    uint32_t cols = 0;
    explicit RegBuffers(const RegShape& s) {
        for (auto n : s.cols) cols += n;
        size_t nk = size_t(cols) * s.K;
        CK(cudaMalloc(&weights, nk * 3 / 4));
        CK(cudaMalloc(&scales, nk / 32));
        fill_reg_weights<<<256, 256, 0, g_st>>>(weights, nk * 3 / 4, false);
        CK(cudaGetLastError());
        fill_reg_weights<<<256, 256, 0, g_st>>>(scales, nk / 32, true);
        CK(cudaGetLastError());
        for (auto& y : out) CK(cudaMalloc(&y, size_t(cols) * rows * sizeof(*y)));
        CK(cudaMalloc(&state, sizeof(*state)));
        a = make_acts(rows - 1, s.K, 0x287a32u, g_st);
    }
    ~RegBuffers() {
        for (auto y : out) CK(cudaFree(y));
        CK(cudaFree(a.xq));
        CK(cudaFree(a.xs));
        CK(cudaFree(state));
        CK(cudaFree(weights));
        CK(cudaFree(scales));
    }
};

bool reg_launch(const RegShape& s, const RegBuffers& b, uint32_t width, int cfg, bool reference, bool dynamic) {
    W6Seg turbo[8]{};
    dspark::Mxfp8Seg draft[3]{};
    const uint32_t count = uint32_t(s.cols.size());
    size_t col = 0;
    for (uint32_t j = 0; j < count; ++j) {
        const size_t nk = col * s.K;
        turbo[j] = {b.weights + nk * 3 / 4, b.scales + nk / 32, b.out[reference ? 0 : 1] + col * b.rows, s.cols[j]};
        if (s.draft) draft[j] = {turbo[j].w6, turbo[j].s6, turbo[j].out, s.cols[j], uint32_t(s.residual)};
        col += s.cols[j];
    }
    const KimiStepState* state = dynamic ? b.state : nullptr;
    if (s.draft) {
        auto fn = reference ? dspark::launch_dspark_w6_reference : dspark::launch_dspark_w6a8_gemv;
        fn(b.a.xq, b.a.xs, draft, count, width, s.K, g_st, state ? &state->active_rows : nullptr);
        return cudaGetLastError() == cudaSuccess;
    }
    if (reference) {
        if (cfg < 0) cfg = turbo_w6a8_gemv_default_cfg(b.cols, s.K, width);
        return turbo_w6_reference_chunk(b.a.xq, b.a.xs, turbo, count, s.K, state, width, g_st, cfg) == cudaSuccess;
    }
    return launch_w6a8_gemv_multi(b.a.xq, b.a.xs, turbo, count, s.K, state, width, g_st, cfg);
}

void reg_driver_check(CUresult rc) {
    if (rc == CUDA_SUCCESS) return;
    const char* message = nullptr;
    cuGetErrorString(rc, &message);
    std::fprintf(stderr, "[reg80] graph inspection failed (%d): %s\n", int(rc), message ? message : "unknown error");
    std::exit(2);
}

struct RegResources { int threads, regs, blocks, shared, local; };

RegResources reg_resources(cudaGraph_t graph) {
    size_t count = 0;
    reg_driver_check(cuGraphGetNodes(graph, nullptr, &count));
    if (!count) {
        std::fprintf(stderr, "[reg80] GEMV capture has no nodes\n");
        std::exit(1);
    }
    std::vector<CUgraphNode> nodes(count);
    reg_driver_check(cuGraphGetNodes(graph, nodes.data(), &count));
    CUfunction kernel = nullptr;
    RegResources r{};
    unsigned dynamic_bytes = 0;
    // Wide DSpark emits several 16-row chunks, all with the same kernel and block geometry.
    for (auto node : nodes) {
        CUDA_KERNEL_NODE_PARAMS p{};
        reg_driver_check(cuGraphKernelNodeGetParams(node, &p));
        CUfunction func = p.func;
        if (!func) reg_driver_check(cuKernelGetFunction(&func, p.kern));
        const int threads = int(p.blockDimX * p.blockDimY * p.blockDimZ);
        if (kernel && (func != kernel || threads != r.threads || dynamic_bytes != p.sharedMemBytes)) {
            std::fprintf(stderr, "[reg80] inconsistent kernels across GEMV chunks\n");
            std::exit(1);
        }
        kernel = func;
        r.threads = threads;
        dynamic_bytes = p.sharedMemBytes;
    }
    reg_driver_check(cuFuncGetAttribute(&r.regs, CU_FUNC_ATTRIBUTE_NUM_REGS, kernel));
    reg_driver_check(cuFuncGetAttribute(&r.shared, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, kernel));
    reg_driver_check(cuFuncGetAttribute(&r.local, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, kernel));
    reg_driver_check(cuOccupancyMaxActiveBlocksPerMultiprocessor(&r.blocks, kernel, r.threads, dynamic_bytes));
    return r;
}

struct RegGraph {
    cudaGraphExec_t exec{};
    RegResources resources{};
    RegGraph(const RegShape& s, const RegBuffers& b, uint32_t width, int cfg, bool reference, bool dynamic) {
        CK(cudaStreamBeginCapture(g_st, cudaStreamCaptureModeThreadLocal));
        const bool ok = reg_launch(s, b, width, cfg, reference, dynamic);
        cudaGraph_t graph{};
        CK(cudaStreamEndCapture(g_st, &graph));
        if (!launched(ok, "capture W6 GEMV", s.name)) std::exit(1);
        resources = reg_resources(graph);
        CK(cudaGraphInstantiate(&exec, graph, 0));
        CK(cudaGraphDestroy(graph));
    }
    ~RegGraph() { CK(cudaGraphExecDestroy(exec)); }
    bool replay() const { return cudaGraphLaunch(exec, g_st) == cudaSuccess; }
};

struct RegComparison { size_t bad_bytes = 0; bool stores_ok = true; };

struct RegPair {
    RegGraph old, now;
    RegPair(const RegShape& s, const RegBuffers& b, uint32_t width, int cfg, bool dynamic)
        : old(s, b, width, cfg, true, dynamic), now(s, b, width, cfg, false, dynamic) {}

    void compare(const RegShape& s, const RegBuffers& b, uint32_t m, RegComparison& diff) const {
        const size_t bytes = size_t(b.cols) * b.rows * sizeof(__nv_bfloat16);
        CK(cudaMemsetAsync(b.out[0], 0x3f, bytes, g_st));
        CK(cudaMemsetAsync(b.out[1], s.residual ? 0x3f : 0x51, bytes, g_st));
        if (!launched(old.replay(), "original W6 replay", s.name) ||
            !launched(now.replay(), "reg80 W6 replay", s.name)) std::exit(1);
        const auto ref = dev_download(reinterpret_cast<const uint8_t*>(b.out[0]), bytes);
        const auto out = dev_download(reinterpret_cast<const uint8_t*>(b.out[1]), bytes);
        size_t off = 0;
        for (auto n : s.cols) {
            const size_t active = size_t(m) * n * 2, capacity = size_t(b.rows) * n * 2;
            if (s.residual && std::all_of(out.begin() + off, out.begin() + off + active,
                                         [](uint8_t v) { return v == 0x3f; })) diff.stores_ok = false;
            for (size_t i = 0; i < active; ++i) diff.bad_bytes += ref[off + i] != out[off + i];
            for (size_t i = active; i < capacity; ++i)
                diff.bad_bytes += ref[off + i] != 0x3f || out[off + i] != (s.residual ? 0x3f : 0x51);
            off += capacity;
        }
    }
};

void reg_row(const RegShape& s, RegBuffers& b, Timer& tm, uint32_t m, int cfg, const RegPair* dynamic) {
    RegPair fixed(s, b, m, cfg, false);
    RegComparison diff;
    fixed.compare(s, b, m, diff);
    if (dynamic) {
        KimiStepState state{};
        state.active_rows = m;
        CK(cudaMemcpyAsync(b.state, &state, sizeof(state), cudaMemcpyHostToDevice, g_st));
        dynamic->compare(s, b, m, diff);
    }
    const RegPair& timed = dynamic && !s.draft ? *dynamic : fixed;
    const auto& before = timed.old.resources;
    const auto& after = timed.now.resources;
    const double t0 = tm.median_us<3>(g_st, 15, s.name, [&] { return timed.old.replay(); });
    const double t1 = tm.median_us<3>(g_st, 15, s.name, [&] { return timed.now.replay(); });
    const bool check_budget = (s.draft || m <= 16) && !KIMI_W6A8_REG80_CHECK;
    const int goal = after.threads == 512 ? 2 : 768 / after.threads;
    const bool ok = !diff.bad_bytes && diff.stores_ok && (!check_budget || (after.regs <= 80 && after.blocks >= goal))
                    && t0 > 0 && t1 > 0;
    if (!s.draft && cfg < 0) cfg = turbo_w6a8_gemv_default_cfg(b.cols, s.K, dynamic ? KIMI_MAX_DECODE_M : m);
    std::printf("[reg80] %s %-18s M=%u N=%u K=%u cfg=%d threads=%d bad_bytes=%zu stores_ok=%d regs=%d/%d "
                "blocks_per_sm=%d/%d smem_B=%d/%d local_B=%d/%d median_us=%.2f/%.2f\n",
                ok ? "PASS" : "FAIL", s.name, m, b.cols, s.K, cfg, after.threads, diff.bad_bytes, int(diff.stores_ok),
                before.regs, after.regs, before.blocks, after.blocks, before.shared, after.shared, before.local,
                after.local, t0, t1);
    if (!ok) ++g_fail;
}

void run_reg80() {
#if KIMI_W6A8_REG80_CHECK
    std::puts("[reg80] CHECK timing includes the reference replay and device counters");
#endif
    const RegShape shapes[] = {
        {"draft-qkv", 7168, {1152, 192, 192}, true}, {"draft-qkv", 7168, {768, 128, 128}, true},
        {"draft-kv", 7168, {192, 192}, true}, {"draft-kv", 7168, {128, 128}, true},
        {"draft-o", 1152, {7168}, true}, {"draft-o", 768, {7168}, true},
        {"draft-gate-up", 7168, {2432, 2432}, true}, {"draft-gate-up", 7168, {2304, 2304}, true},
        {"draft-down", 2432, {7168}, true}, {"draft-down", 2304, {7168}, true},
        {"draft-residual", 1152, {7168}, true, true},
        {"turbo-qkvg", 7168, {2048, 2048, 2048, 2048}}, {"turbo-o", 2048, {7168}}, {"turbo-mla-in", 7168, {1536, 576, 2048}},
        {"turbo-q", 1536, {3072, 4096}}, {"turbo-q-b", 1536, {3072}}, {"turbo-kv-b", 512, {4096}},
        {"turbo-dense-gate/up", 7168, {5632}}, {"turbo-dense-gate-up", 7168, {5632, 5632}}, {"turbo-dense-down", 5632, {7168}},
        {"turbo-down", 7168, {608}}, {"turbo-down", 7168, {576}}, {"turbo-up", 3584, {1184}}, {"turbo-up", 3584, {1216}},
        {"turbo-head", 7168, {27312}}, {"turbo-head", 7168, {27296}}, {"split-k-tail", 704, {8, 24}}
    };
    Timer tm;
    for (const auto& s : shapes) {
        RegBuffers b(s);
        if (!b.a.ok) continue;
        RegPair dynamic(s, b, KIMI_MAX_DECODE_M, -1, true);
        for (uint32_t m = 1; m <= KIMI_MAX_DECODE_M; ++m) reg_row(s, b, tm, m, -1, &dynamic);
        for (uint32_t m : {17u, 32u, 33u, 48u, 49u, 64u}) reg_row(s, b, tm, m, -1, nullptr);
        if (s.K == 704) {
            for (int cfg = 0; cfg < turbo_w6a8_gemv_num_cfgs(); ++cfg) {
                RegPair split(s, b, KIMI_MAX_DECODE_M, cfg, true);
                reg_row(s, b, tm, 11, cfg, &split);
            }
        }
    }
#if KIMI_W6A8_REG80_CHECK
    W6CheckCounts draft{}, turbo{};
    CK(dspark::draft_w6_check_counts(&draft));
    CK(turbo_w6_check_counts(&turbo));
    check(draft.outputs && !draft.mismatches, "DSpark runtime BF16 check", "");
    check(turbo.outputs && !turbo.mismatches, "turbo runtime BF16 check", "");
#endif
}
#endif

void print_summary(const std::vector<Summary>& v) {
    std::printf("\n=== summary (cold L2, default configs; accuracy vs MXFP8) ===\n");
    std::printf("  %-16s %13s %21s %21s | %-28s %-28s %s\n", "tensor", "shape", "W6 w rel_L2 / cos",
                "W4 w rel_L2 / cos", "M=1 us  8 / 4 / 6", "M=6 us  8 / 4 / 6", "M=16 us 8 / 4 / 6");
    for (const auto& s : v) {
        char shape[32];
        std::snprintf(shape, sizeof(shape), "%ux%u", s.N, s.K);
        std::printf("  %-16s %13s %9.6f/%.7f %9.6f/%.7f |", s.name.c_str(), shape, s.w6.rel_l2, s.w6.cosine,
                    s.w4.rel_l2, s.w4.cosine);
        for (int i = 0; i < 3; i++) std::printf(" %7.1f/%6.1f/%6.1f%s", s.t8[i], s.t4[i], s.t6[i], i < 2 ? "      " : "");
        std::printf("\n");
    }
    std::printf("  output rel_L2 vs MXFP8 (M=16, fp64):");
    for (const auto& s : v) std::printf(" %s W6 %.5f W4 %.5f;", s.name.c_str(), s.y6.rel_l2, s.y4.rel_l2);
    std::printf("\n");
}

}  // namespace

int main(int argc, char** argv) {
#if KIMI_W6A8_REG80
    if (argc == 2 && std::strcmp(argv[1], "--reg80") == 0) {
        CK(cudaStreamCreateWithFlags(&g_st, cudaStreamNonBlocking));
        run_reg80();
        CK(cudaStreamDestroy(g_st));
        return g_fail ? 1 : 0;
    }
#endif
    std::string pack;
    int iters = 20;
    bool full = false;
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        if (a == "--pack" && i + 1 < argc) pack = argv[++i];
        else if (a == "--iters" && i + 1 < argc) iters = std::max(1, std::atoi(argv[++i]));
        else if (a == "--full") full = true;
        else {
            std::fprintf(stderr, "usage: %s [--pack rankR.kimi] [--iters N] [--full]\n", argv[0]);
            return 2;
        }
    }
    cudaDeviceProp p{};
    CK(cudaGetDeviceProperties(&p, 0));
    std::printf("test_turbo_w6a8 on %s (sm_%d%d), iters %d, --turbo profile %u (%s)\n", p.name, p.major, p.minor,
                iters, turbo_profile(), turbo_profile_name(turbo_profile()));
    check_helpers();
    PackFile pf;
    const bool have_pack = !pack.empty() && pf.open(pack);
    if (!pack.empty() && !have_pack) std::printf("[pack] %s not readable -> synthetic weights\n", pack.c_str());
    // Non-blocking: nothing is ordered implicitly by the legacy default stream, so every operation of this test
    // must be (and is) enqueued on g_st explicitly.
    cudaStream_t st;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    g_st = st;
    std::vector<Summary> sums;
    {
        Timer tm;
        const std::vector<Mat> mats = load_mats(have_pack ? &pf : nullptr);
        for (const Mat& m : mats) run_matrix(m, iters, st, tm, sums);
    }
    print_summary(sums);
    if (full && have_pack) full_pack(pf, st);
    CK(cudaStreamDestroy(st));
    std::printf("\n%s (%d failure%s)\n", g_fail ? "FAILED" : "ALL PASS", g_fail, g_fail == 1 ? "" : "s");
    return g_fail ? 1 : 0;
}
