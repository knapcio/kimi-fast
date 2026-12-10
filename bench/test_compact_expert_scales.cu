// test_compact_expert_scales.cu — CompactExpertScales (PACK_V6_FLAG_COMPACT_EXPERT_SCALES) against the full layout.
//
// Synthetic (always, part of make test-unit):
//   1. compact_layer / expand_layer round trip on a sign-factored layer (zero, subnormal and negative blocks).
//   2. Decode MoE (dispatch + FC1 + Down + top-16 reduce), M = 1, 6, 16 x {fused FC1, 2-chunk FC1} x {baseline,
//      Pre/Post-WHT}, plus the 17..64-row wide path: compact output bit-identical (memcmp) to full. MoeDecodeWht
//      magnitude tables and MoeV7SignMeta bit-identical.
//   3. Prefill v7 (Pre+Post-WHT, plain BM=32/40 + BM=128, hot input that trips both fail-closed fallbacks) and
//      kernels_v5 prefill_full: bit-identical.
//   4. Fail-closed: sign flip / Inf block rejected by compact_layer; bad tail magic / block-start mask bit / nonzero
//      mask of an all-zero block rejected by validate_compact_layer (and the GPU sign meta falls back exactly like
//      the full verifier on the expanded layer); a misaligned compact blob rejected by check_compact_blob (the
//      bridge's binding check); converter on a mini pack: corrupt MoE tensor / MoE section / dense section /
//      dense tensor checksum, ineligible layer, MoE tensor outside [start_layer, start_layer + num_layers), a
//      failing --verify, an existing destination and a destination that appears before publication are all
//      refused, leaving no output or staged file; a pack with start_layer = 40 converts.
//   5. RAM: exact bytes saved per layer and per rank.
// Real pack (argv[1] = full rankR.kimi, only ever read):
//   6. Every MoE layer: host compaction (bitwise verification), expand(compact) == source bytes, GPU decode M = 1,
//      6, 16 (both FC1 kernels, baseline and WHT), prefill v7 and v5 parity, sign meta / magnitude parity.
//   7. Cold-L2 decode MoE latency (served Pre/Post-WHT path), full vs compact, us/layer and x92.
//   8. compact_pack_v6 into /tmp: per-layer MoE tensor hashes == step 6, every other tensor unchanged; bridge loads
//      of the full and the compact pack (layouts, bytes, MemAvailable delta, decode digests == step 6); a corrupted
//      compact pack is rejected. The /tmp output is removed at the end.
//
//   build/test_compact_expert_scales [rankR.kimi] [--layers N] [--no-convert]
#include "kimi_kernels.cuh"
#include "kimi_moe_decode_wht.h"
#include "kimi_loader.h"
#include "kimi_pack_bridge.h"
#include "moe_prefill_v7.cuh"
#include "moe_prefill_full.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

// pack_v6 entry points (kimi_pack_v6.h cannot share a TU with the kimi_fast.h macros).
namespace kimi_v6 {
uint64_t xxh64(const void* data, size_t len, uint64_t seed);
struct CompactPackStats {
    uint64_t src_bytes        = 0;
    uint64_t dst_bytes        = 0;
    uint64_t moe_bytes_before = 0;
    uint64_t moe_bytes_after  = 0;
    uint32_t moe_layers       = 0;
    double   elapsed_sec      = 0.0;
};
bool compact_pack_v6(const std::string& src_path, const std::string& dst_path, CompactPackStats* stats,
                     std::string* err_msg, bool verbose);
using CompactVerifyFn = bool (*)(const std::string& path, void* ctx, std::string& why);
bool compact_pack_v6(const std::string& src_path, const std::string& dst_path, CompactPackStats* stats,
                     std::string* err_msg, bool verbose, CompactVerifyFn verify, void* verify_ctx);
}  // namespace kimi_v6

using namespace kimi;
namespace cs = kimi::moe_cs;

#define CK(expr)                                                                              \
    do {                                                                                      \
        cudaError_t e_ = (expr);                                                              \
        if (e_ != cudaSuccess) {                                                              \
            std::fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); \
            std::exit(2);                                                                     \
        }                                                                                     \
    } while (0)

static int g_fail = 0;
static uint32_t g_checks = 0;
#define EXPECT(cond, ...)                                                                     \
    do {                                                                                      \
        g_checks++;                                                                           \
        if (!(cond)) {                                                                        \
            std::fprintf(stderr, "  FAIL (%s:%d): ", __FILE__, __LINE__);                     \
            std::fprintf(stderr, __VA_ARGS__);                                                \
            std::fputc('\n', stderr);                                                         \
            g_fail++;                                                                         \
        }                                                                                     \
    } while (0)

namespace {

constexpr uint32_t W = KIMI_ROUTED_HIDDEN;
constexpr uint32_t K = KIMI_TOP_K;
constexpr uint32_t E = KIMI_EXPERTS;
constexpr uint32_t kSignMetaSubtile = 9215u;  // MOE_V7_SIGN_META_SUB in moe_prefill_v7.cu
constexpr size_t   kFlushBytes = 96ull << 20;

// ---- pack_v6 manifest mirror (kimi_pack_v6.h) ----
struct PkHeader {
    uint64_t magic; uint32_t version, precision_contract, rank, world_size, start_layer, num_layers, total_model_layers,
             flags, num_sections, num_tensors;
    uint64_t manifest_off, manifest_bytes, manifest_xxh64, total_file_bytes;
    uint32_t expert_stride_bytes, expert_scales_bytes;
    uint64_t reserved[8]; uint64_t header_xxh64;
};
struct PkSection { uint32_t kind, flags; uint64_t file_off, file_bytes, logical_bytes, xxh64; };
struct PkLayer {
    uint32_t layer_idx, is_mla, is_dense_ffn, has_moe, down_row0, down_rows, up_row0, up_rows, router_row0,
             router_rows, dense_sec, shared_sec, moe_sec, reserved;
    uint64_t dense_off, dense_bytes, shared_off, shared_bytes, moe_off, moe_bytes;
};
struct PkTensor {
    char name[64]; uint32_t section_idx, dtype, layout, layer_idx;
    uint64_t offset_in_section, byte_len; uint32_t rank_row0, rank_rows, dims[4]; uint64_t xxh64;
};
static_assert(sizeof(PkLayer) == 104u && sizeof(PkTensor) == 128u && sizeof(PkSection) == 40u, "pack_v6 mirror");
constexpr uint64_t kPackMagic = 0x36564B50494D494Bull;
constexpr uint32_t kFlagHasMoe = 1u << 7, kFlagCompactCs = 1u << 8;
constexpr uint32_t kSecDense = 1u, kSecMoe = 3u, kLayoutMoeFull = 4u, kLayoutMoeCs = 6u, kDtypeK1p5 = 9u;

struct Manifest {
    PkHeader hdr{};
    std::vector<PkSection> secs;
    std::vector<PkLayer> layers;
    std::vector<PkTensor> tensors;
};

bool pread_full(int fd, void* dst, size_t len, uint64_t off) {
    uint8_t* p = static_cast<uint8_t*>(dst);
    while (len > 0u) {
        const ssize_t r = ::pread(fd, p, len, off_t(off));
        if (r <= 0) return false;
        p += r; off += uint64_t(r); len -= size_t(r);
    }
    return true;
}

bool pwrite_full(int fd, const void* src, size_t len, uint64_t off) {
    const uint8_t* p = static_cast<const uint8_t*>(src);
    while (len > 0u) {
        const ssize_t w = ::pwrite(fd, p, len, off_t(off));
        if (w <= 0) return false;
        p += w; off += uint64_t(w); len -= size_t(w);
    }
    return true;
}

bool read_manifest(const std::string& path, Manifest& m, std::string& why) {
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) { why = "cannot open " + path; return false; }
    bool ok = pread_full(fd, &m.hdr, sizeof(m.hdr), 0u) && m.hdr.magic == kPackMagic;
    const uint64_t want = uint64_t(m.hdr.num_sections) * sizeof(PkSection) + uint64_t(m.hdr.num_layers) * sizeof(PkLayer) +
                          uint64_t(m.hdr.num_tensors) * sizeof(PkTensor);
    ok = ok && m.hdr.manifest_bytes == want &&
         kimi_v6::xxh64(&m.hdr, offsetof(PkHeader, header_xxh64), 0u) == m.hdr.header_xxh64;
    std::vector<uint8_t> man(ok ? want : 0u);
    ok = ok && pread_full(fd, man.data(), man.size(), m.hdr.manifest_off) &&
         kimi_v6::xxh64(man.data(), man.size(), 0u) == m.hdr.manifest_xxh64;
    ::close(fd);
    if (!ok) { why = "bad header / manifest in " + path; return false; }
    m.secs.resize(m.hdr.num_sections);
    m.layers.resize(m.hdr.num_layers);
    m.tensors.resize(m.hdr.num_tensors);
    const uint8_t* p = man.data();
    std::memcpy(m.secs.data(), p, m.secs.size() * sizeof(PkSection));      p += m.secs.size() * sizeof(PkSection);
    std::memcpy(m.layers.data(), p, m.layers.size() * sizeof(PkLayer));     p += m.layers.size() * sizeof(PkLayer);
    std::memcpy(m.tensors.data(), p, m.tensors.size() * sizeof(PkTensor));
    return true;
}

const PkTensor* find_tensor(const Manifest& m, const char* name) {
    for (const auto& t : m.tensors) if (std::strncmp(t.name, name, sizeof(t.name)) == 0) return &t;
    return nullptr;
}

int64_t mem_available_kb() {
    FILE* f = std::fopen("/proc/meminfo", "r");
    if (!f) return -1;
    char line[256];
    long long kb = -1;
    while (std::fgets(line, sizeof(line), f)) {
        if (std::sscanf(line, "MemAvailable: %lld kB", &kb) == 1) break;
    }
    std::fclose(f);
    return kb;
}

uint16_t f2h(float f) { __half h = __float2half_rn(f); uint16_t b; std::memcpy(&b, &h, 2); return b; }

__global__ void fill_random_kernel(uint4* p, uint64_t n, uint64_t seed) {
    for (uint64_t i = blockIdx.x * uint64_t(blockDim.x) + threadIdx.x; i < n; i += uint64_t(gridDim.x) * blockDim.x) {
        uint32_t r[4];
        for (uint32_t j = 0u; j < 4u; j++) {
            uint64_t z = (i * 4u + j + seed) * 0x9E3779B97F4A7C15ull + 0x632BE59BD9B4E019ull;
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
            r[j] = uint32_t(z ^ (z >> 31));
        }
        p[i] = make_uint4(r[0], r[1], r[2], r[3]);
    }
}

__global__ void l2_flush_kernel(const uint4* __restrict__ p, uint64_t n, uint32_t* sink) {
    uint32_t acc = 0u;
    for (uint64_t i = blockIdx.x * uint64_t(blockDim.x) + threadIdx.x; i < n; i += uint64_t(gridDim.x) * blockDim.x) {
        const uint4 v = __ldcg(p + i);
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0x9E3779B9u) *sink = acc;
}

// ---------------------------------------------------------------------------------------------------------------
// Device state shared by every parity run.
// ---------------------------------------------------------------------------------------------------------------
struct Dev {
    uint8_t* full = nullptr;          // one full-layout layer
    uint8_t* comp = nullptr;          // the same layer, compact
    __nv_bfloat16* x = nullptr;       // [4096, 3584]
    uint32_t* ids = nullptr;          // [4096, 16]
    float* gates = nullptr;
    ActiveExpertGroup* groups = nullptr;
    uint32_t* ng = nullptr;
    uint32_t* btab = nullptr;
    float* partials = nullptr;        // [64, 16, 3584]
    float* out = nullptr;             // [4096, 3584]
    uint8_t* flush = nullptr;
    uint32_t* sink = nullptr;
    kimi_v7::MoeV7Scratch pf{};
    kimi_v5::MoePrefillScratch pf5{};
    cudaStream_t st = nullptr;
};

constexpr uint32_t kMaxPfM = 1024u;
constexpr uint32_t kWideRows = 40u;

void dev_alloc(Dev& d) {
    CK(cudaStreamCreate(&d.st));
    CK(cudaMalloc(&d.full, cs::kFullLayerBytes));
    CK(cudaMalloc(&d.comp, cs::kCompactLayerBytes));
    CK(cudaMalloc(&d.x, size_t(kMaxPfM) * W * 2u));
    CK(cudaMalloc(&d.ids, size_t(kMaxPfM) * K * 4u));
    CK(cudaMalloc(&d.gates, size_t(kMaxPfM) * K * 4u));
    CK(cudaMalloc(&d.groups, size_t(KIMI_MOE_WIDE_MAX_GROUPS) * sizeof(ActiveExpertGroup)));
    CK(cudaMalloc(&d.ng, 4u));
    CK(cudaMalloc(&d.btab, size_t(KIMI_MOE_WIDE_MAX_GROUPS) * 4u * 512u * 4u));
    CK(cudaMalloc(&d.partials, size_t(KIMI_MOE_WIDE_ROWS) * K * W * 4u));
    CK(cudaMalloc(&d.out, size_t(kMaxPfM) * W * 4u));
    CK(cudaMalloc(&d.flush, kFlushBytes));
    CK(cudaMalloc(&d.sink, 4u));
    fill_random_kernel<<<1024, 256, 0, d.st>>>(reinterpret_cast<uint4*>(d.flush), kFlushBytes / 16u, 77u);
    EXPECT(d.pf.alloc(true), "MoeV7Scratch alloc");
    EXPECT(d.pf5.alloc(), "MoePrefillScratch alloc");
    CK(cudaStreamSynchronize(d.st));
}

void dev_free(Dev& d) {
    d.pf.free();
    d.pf5.free();
    for (void* p : {static_cast<void*>(d.full), static_cast<void*>(d.comp), static_cast<void*>(d.x),
                    static_cast<void*>(d.ids), static_cast<void*>(d.gates), static_cast<void*>(d.groups),
                    static_cast<void*>(d.ng), static_cast<void*>(d.btab), static_cast<void*>(d.partials),
                    static_cast<void*>(d.out), static_cast<void*>(d.flush), static_cast<void*>(d.sink)}) {
        if (p) cudaFree(p);
    }
    if (d.st) cudaStreamDestroy(d.st);
    d = Dev{};
}

const uint8_t* blob_of(const Dev& d, MoeLayout ly) { return ly == MoeLayout::Compact ? d.comp : d.full; }

// Routing for M rows: 16 distinct experts per row from `pool`, positive gates.
void make_routing(std::mt19937& rng, const std::vector<uint32_t>& pool, uint32_t M, std::vector<uint32_t>& ids,
                  std::vector<float>& g) {
    ids.assign(size_t(M) * K, 0u);
    g.assign(size_t(M) * K, 0.0f);
    std::uniform_real_distribution<float> ug(0.02f, 0.2f);
    std::vector<uint32_t> p = pool;
    for (uint32_t m = 0; m < M; m++) {
        for (uint32_t k = 0; k < K; k++) {
            const uint32_t j = k + uint32_t(rng() % uint32_t(p.size() - k));
            std::swap(p[k], p[j]);
            ids[size_t(m) * K + k] = p[k];
            g[size_t(m) * K + k] = ug(rng);
        }
    }
}

void upload_inputs(const Dev& d, std::mt19937& rng, const std::vector<uint32_t>& ids, const std::vector<float>& g,
                   uint32_t M, float x_scale) {
    std::vector<uint16_t> xb(size_t(M) * W);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (auto& v : xb) {
        const float f = nd(rng) * x_scale;
        uint32_t u; std::memcpy(&u, &f, 4u);
        v = uint16_t((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);  // FP32 -> BF16 RNE
    }
    CK(cudaMemcpy(d.x, xb.data(), xb.size() * 2u, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d.ids, ids.data(), ids.size() * 4u, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d.gates, g.data(), g.size() * 4u, cudaMemcpyHostToDevice));
}

std::vector<float> download_out(const Dev& d, uint32_t M) {
    CK(cudaStreamSynchronize(d.st));
    CK(cudaGetLastError());
    std::vector<float> h(size_t(M) * W);
    CK(cudaMemcpy(h.data(), d.out, h.size() * 4u, cudaMemcpyDeviceToHost));
    return h;
}

void run_decode_moe(const Dev& d, const uint8_t* blob, MoeLayout ly, const MoeDecodeWht* w, uint32_t M, uint32_t mg) {
    launch_moe_group_dispatch(d.ids, d.gates, d.groups, d.ng, nullptr, M, d.st, w, d.x);
    launch_moe_tp6_k1p5_fc1_fused(d.x, blob, d.groups, d.ng, mg, d.btab, d.st, w, ly, d.partials, M);
    launch_moe_tp6_k1p5_down_quadob(d.btab, blob, d.groups, d.ng, mg, d.out, d.st, d.partials, nullptr, M,
                                    d.ids, false, w, ly);
}

std::vector<float> decode_out(const Dev& d, MoeLayout ly, const MoeDecodeWht* w, uint32_t M, uint32_t mg) {
    CK(cudaMemsetAsync(d.out, 0xFF, size_t(M) * W * 4u, d.st));  // NaN canary
    run_decode_moe(d, blob_of(d, ly), ly, w, M, mg);
    return download_out(d, M);
}

// XXH64 of the served decode output (Pre/Post-WHT, M = 16, 2-chunk FC1) for routing / inputs drawn from `seed`.
uint64_t served_digest(const Dev& d, const uint8_t* blob, MoeLayout ly, const MoeDecodeWht* w, uint64_t seed) {
    std::mt19937 rng{static_cast<uint32_t>(seed)};
    std::vector<uint32_t> all(E);
    for (uint32_t e = 0; e < E; e++) all[e] = e;
    std::vector<uint32_t> ids; std::vector<float> g;
    make_routing(rng, all, KIMI_MAX_DECODE_M, ids, g);
    upload_inputs(d, rng, ids, g, KIMI_MAX_DECODE_M, 1.0f);
    CK(cudaMemsetAsync(d.out, 0xFF, size_t(KIMI_MAX_DECODE_M) * W * 4u, d.st));
    run_decode_moe(d, blob, ly, w, KIMI_MAX_DECODE_M, 256u);
    const std::vector<float> o = download_out(d, KIMI_MAX_DECODE_M);
    return kimi_v6::xxh64(o.data(), o.size() * 4u, 0u);
}

// Wide verification path (17..64 rows): one grouping for all rows, baseline kernels, global-row partials.
std::vector<float> wide_out(const Dev& d, MoeLayout ly, uint32_t M) {
    const uint32_t mg = M * K;
    CK(cudaMemsetAsync(d.partials, 0, size_t(M) * K * W * 4u, d.st));
    launch_moe_group_dispatch_wide(d.ids, d.gates, d.groups, d.ng, M, d.st);
    launch_moe_tp6_k1p5_fc1_fused(d.x, blob_of(d, ly), d.groups, d.ng, mg, d.btab, d.st, nullptr, ly, d.partials, M);
    launch_moe_tp6_k1p5_down_quadob(d.btab, blob_of(d, ly), d.groups, d.ng, mg, d.out, d.st, d.partials, nullptr, M,
                                    d.ids, true, nullptr, ly);
    CK(cudaStreamSynchronize(d.st));
    CK(cudaGetLastError());
    std::vector<float> h(size_t(M) * K * W);
    CK(cudaMemcpy(h.data(), d.partials, h.size() * 4u, cudaMemcpyDeviceToHost));
    return h;
}

std::vector<float> prefill_v7_out(Dev& d, MoeLayout ly, uint32_t M, int pre, int post, kimi_v7::MoeV7SignMeta* meta) {
    CK(cudaMemsetAsync(d.out, 0xFF, size_t(M) * W * 4u, d.st));
    EXPECT(kimi_v7::launch_moe_prefill_v7(d.x, d.ids, d.gates, blob_of(d, ly), d.out, M, d.pf, d.st, nullptr, 0u,
                                          nullptr, pre, post, nullptr, ly),
           "launch_moe_prefill_v7 M=%u pre=%d post=%d", M, pre, post);
    std::vector<float> h = download_out(d, M);
    if (meta && (pre || post)) {
        CK(cudaMemcpy(meta, d.pf.down_pre_btab + uint64_t(kSignMetaSubtile) * 512u, sizeof(*meta),
                      cudaMemcpyDeviceToHost));
    }
    return h;
}

std::vector<float> prefill_v5_out(Dev& d, MoeLayout ly, uint32_t M) {
    EXPECT(kimi_v5::launch_moe_prefill_full(d.x, d.ids, d.gates, blob_of(d, ly), d.out, M, d.pf5, d.st, nullptr, ly),
           "launch_moe_prefill_full M=%u", M);
    return download_out(d, M);
}

bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * 4u) == 0;
}

uint32_t count_nonfinite(const std::vector<float>& v) {
    uint32_t n = 0u;
    for (float f : v) n += std::isfinite(f) ? 0u : 1u;
    return n;
}

// Decode WHT tables for both layouts of the current layer: tables, metas and magnitude records must be identical.
struct WhtPair {
    MoeDecodeWhtTable full, comp;
};

void build_wht_pair(const Dev& d, WhtPair& w, const char* tag) {
    const uint8_t* bf[1] = {d.full};
    const uint8_t* bc[1] = {d.comp};
    const MoeLayout lf[1] = {MoeLayout::Full};
    const MoeLayout lc[1] = {MoeLayout::Compact};
    EXPECT(w.full.build(bf, 1u, true, true, d.st, lf), "%s: full WHT build", tag);
    EXPECT(w.comp.build(bc, 1u, true, true, d.st, lc), "%s: compact WHT build", tag);
    EXPECT(w.full.n_in_ok == 1u && w.full.n_out_ok == 1u, "%s: full layer does not factor (in %u out %u)", tag,
           w.full.n_in_ok, w.full.n_out_ok);
    EXPECT(w.comp.n_in_ok == 1u && w.comp.n_out_ok == 1u, "%s: compact layer sides (in %u out %u)", tag,
           w.comp.n_in_ok, w.comp.n_out_ok);
    if (!w.full.get(0u) || !w.comp.get(0u)) return;
    kimi_v7::MoeV7SignMeta mf{}, mc{};
    CK(cudaMemcpy(&mf, w.full.meta_mem, sizeof(mf), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&mc, w.comp.meta_mem, sizeof(mc), cudaMemcpyDeviceToHost));
    EXPECT(std::memcmp(&mf, &mc, sizeof(mf)) == 0, "%s: MoeV7SignMeta differs between layouts", tag);
    std::vector<uint16_t> gf(size_t(E) * MOE_DEC_MAG_STRIDE), gc(gf.size());
    CK(cudaMemcpy(gf.data(), w.full.get(0u)->mags, gf.size() * 2u, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(gc.data(), w.comp.get(0u)->mags, gc.size() * 2u, cudaMemcpyDeviceToHost));
    EXPECT(gf == gc, "%s: decode magnitude tables differ between layouts", tag);
}

// Decode parity (both layouts) for M = 1, 6, 16, both FC1 kernels, baseline and WHT. Returns the XXH64 of the
// served-path output (WHT, M = 16, 2-chunk FC1) for later digests.
uint64_t decode_parity(const Dev& d, const WhtPair& w, std::mt19937& rng, const std::vector<uint32_t>& pool,
                       const char* tag, uint32_t* n_cmp) {
    uint64_t digest = 0u;
    std::vector<uint32_t> ids; std::vector<float> g;
    make_routing(rng, pool, KIMI_MAX_DECODE_M, ids, g);
    upload_inputs(d, rng, ids, g, KIMI_MAX_DECODE_M, 1.0f);
    for (uint32_t M : {1u, 6u, 16u}) {
        for (uint32_t mg : {32u, 256u}) {
            for (int wht = 0; wht < 2; wht++) {
                const std::vector<float> a = decode_out(d, MoeLayout::Full, wht ? w.full.get(0u) : nullptr, M, mg);
                const std::vector<float> b = decode_out(d, MoeLayout::Compact, wht ? w.comp.get(0u) : nullptr, M, mg);
                EXPECT(count_nonfinite(a) == 0u, "%s decode M=%u mg=%u wht=%d: non-finite output", tag, M, mg, wht);
                EXPECT(same_bits(a, b), "%s decode M=%u mg=%u wht=%d: compact != full", tag, M, mg, wht);
                (*n_cmp)++;
                if (wht && M == 16u && mg == 256u) digest = kimi_v6::xxh64(a.data(), a.size() * 4u, 0u);
            }
        }
    }
    return digest;
}

// Prefill v7 (served Pre+Post-WHT, plain reference path, hot inputs forcing the fail-closed fallbacks) + v5.
// x * 1e5 overflows the Pre-WHT FP16 range (FC1 falls back to the per-column BM=80 kernel); gates * 1e4 clip the
// Post-WHT Down's Q14.17 range (Down falls back to the per-column BM=128 kernel).
void prefill_parity(Dev& d, std::mt19937& rng, const std::vector<uint32_t>& pool, const char* tag, uint32_t* n_cmp,
                    uint32_t* fb_in, uint32_t* fb_out, bool long_m) {
    struct Cfg { uint32_t M; int pre, post; float xs, gs; bool v5; };
    std::vector<Cfg> cfgs = {{64u, 1, 1, 1.0f, 1.0f, true}, {64u, 0, 0, 1.0f, 1.0f, false},
                             {64u, 1, 1, 1.0e5f, 1.0f, false}, {64u, 1, 1, 1.0f, 1.0e4f, false}};
    if (long_m) {
        cfgs.push_back({700u, 1, 1, 1.0f, 1.0f, false});
        cfgs.push_back({700u, 0, 0, 1.0f, 1.0f, false});
        cfgs.push_back({700u, 1, 1, 1.0e5f, 1.0e4f, false});
    }
    for (const Cfg& c : cfgs) {
        std::vector<uint32_t> ids; std::vector<float> g;
        make_routing(rng, pool, c.M, ids, g);
        for (float& v : g) v *= c.gs;
        upload_inputs(d, rng, ids, g, c.M, c.xs);
        kimi_v7::MoeV7SignMeta mf{}, mc{};
        const std::vector<float> a = prefill_v7_out(d, MoeLayout::Full, c.M, c.pre, c.post, &mf);
        const std::vector<float> b = prefill_v7_out(d, MoeLayout::Compact, c.M, c.pre, c.post, &mc);
        EXPECT(same_bits(a, b), "%s prefill_v7 M=%u pre=%d post=%d x*%g g*%g: compact != full", tag, c.M, c.pre,
               c.post, double(c.xs), double(c.gs));
        (*n_cmp)++;
        if (c.pre || c.post) {
            EXPECT(std::memcmp(&mf, &mc, sizeof(mf)) == 0, "%s prefill_v7 M=%u: sign meta differs", tag, c.M);
            if (mf.sign_in_ok == 0u) (*fb_in)++;
            if (mf.sign_out_ok == 0u) (*fb_out)++;
        }
        if (c.v5) {
            const std::vector<float> a5 = prefill_v5_out(d, MoeLayout::Full, c.M);
            const std::vector<float> b5 = prefill_v5_out(d, MoeLayout::Compact, c.M);
            EXPECT(count_nonfinite(a5) == 0u && same_bits(a5, b5), "%s prefill_full (v5) M=%u: compact != full", tag, c.M);
            (*n_cmp)++;
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Synthetic layer
// ---------------------------------------------------------------------------------------------------------------
uint16_t* full_scales(uint8_t* layer, uint32_t e) {
    return reinterpret_cast<uint16_t*>(layer + uint64_t(e) * cs::kFullStride + cs::kScalesOff);
}

// Random trellis codes + sign-factored scales (block value XOR a layer-wide sign vector), with zero, subnormal and
// negative block values. Written to host `full` (pinned) and `d.full`.
void make_synthetic_layer(Dev& d, uint8_t* full, std::mt19937& rng) {
    fill_random_kernel<<<2048, 256, 0, d.st>>>(reinterpret_cast<uint4*>(d.full), cs::kFullLayerBytes / 16u, 12345u);
    CK(cudaStreamSynchronize(d.st));
    CK(cudaMemcpy(full, d.full, cs::kFullLayerBytes, cudaMemcpyDeviceToHost));
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    std::vector<uint16_t> s_in(W), s_out(W);
    for (uint32_t k = 0; k < W; k++) { s_in[k] = (rng() & 1u) ? 0x8000u : 0u; s_out[k] = (rng() & 1u) ? 0x8000u : 0u; }
    for (uint32_t e = 0; e < E; e++) {
        uint16_t* s = full_scales(full, e);
        for (uint32_t b = 0; b < cs::kBlocks; b++) {
            uint16_t mg = f2h(0.02f + 0.04f * u01(rng)), mu = f2h(0.02f + 0.04f * u01(rng));
            uint16_t md = f2h(0.05f + 0.10f * u01(rng));
            if ((rng() & 7u) == 0u) mg ^= 0x8000u;          // negative block values
            if ((rng() & 7u) == 0u) md ^= 0x8000u;
            if (e == 3u && b == 4u) mg = 0u;                // zero block (all +/-0)
            if (e == 9u && b == 9u) mu = 0x0005u;           // subnormal
            if (e == 11u && b == 11u) md = 0x8000u;         // -0 block
            for (uint32_t c = 0; c < 128u; c++) {
                const uint32_t k = b * 128u + c;
                s[cs::kFullGateSu + k] = mg ^ s_in[k];
                s[cs::kFullUpSu + k]   = mu ^ s_in[k];
                s[cs::kFullDownSv + k] = md ^ s_out[k];
            }
        }
        for (uint32_t i = 0; i < 512u; i++) {
            s[cs::kFullGateSv + i] = f2h(0.15f + 0.2f * u01(rng));
            s[cs::kFullUpSv + i]   = f2h(0.15f + 0.2f * u01(rng));
            s[cs::kFullDownSu + i] = f2h((u01(rng) < 0.5f ? -1.0f : 1.0f) * (0.15f + 0.2f * u01(rng)));
        }
    }
}

void upload_layer(Dev& d, const uint8_t* full, const uint8_t* comp) {
    CK(cudaMemcpy(d.full, full, cs::kFullLayerBytes, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d.comp, comp, cs::kCompactLayerBytes, cudaMemcpyHostToDevice));
}

// ---- mini pack (one dense section + one full MoE layer) for the converter tests ----
constexpr uint64_t kMiB2 = 2ull << 20;
constexpr uint32_t kMiniDenseBytes = 8192u;

struct MiniOpts {
    uint32_t start_layer   = 0u;
    int32_t  moe_layer_rel = 1;   // MoE tensor layer_idx = start_layer + moe_layer_rel (meta 1 stays start_layer + 1)
    uint64_t dense_tensor_hash_xor = 0u;
    uint64_t moe_section_hash_xor  = 0u;
};

bool write_mini_pack(const std::string& path, const uint8_t* layer, const std::vector<uint8_t>& dense,
                     const MiniOpts& o = MiniOpts{}) {
    PkSection secs[2] = {};
    secs[0] = {kSecDense, 0u, kMiB2, kMiniDenseBytes, kMiniDenseBytes, kimi_v6::xxh64(dense.data(), dense.size(), 0u)};
    const uint64_t moe_hash = kimi_v6::xxh64(layer, cs::kFullLayerBytes, 0u);
    secs[1] = {kSecMoe, 0u, 2u * kMiB2, cs::kFullLayerBytes, cs::kFullLayerBytes, moe_hash ^ o.moe_section_hash_xor};
    const uint32_t L0 = o.start_layer, Lm = uint32_t(int32_t(o.start_layer) + o.moe_layer_rel);
    PkLayer lm[2] = {};
    lm[0].layer_idx = L0; lm[0].is_dense_ffn = 1u; lm[0].dense_sec = 0u; lm[0].dense_bytes = kMiniDenseBytes;
    lm[1].layer_idx = L0 + 1u; lm[1].has_moe = 1u; lm[1].moe_sec = 1u; lm[1].moe_bytes = cs::kFullLayerBytes;
    PkTensor t[2] = {};
    std::snprintf(t[0].name, sizeof(t[0].name), "L%02u.dummy", L0);
    t[0].section_idx = 0u; t[0].dtype = 5u; t[0].layer_idx = L0; t[0].byte_len = kMiniDenseBytes;
    t[0].dims[0] = kMiniDenseBytes;
    t[0].xxh64 = secs[0].xxh64 ^ o.dense_tensor_hash_xor;
    std::snprintf(t[1].name, sizeof(t[1].name), "L%02u.moe_k1p5", Lm);
    t[1].section_idx = 1u; t[1].dtype = kDtypeK1p5; t[1].layout = kLayoutMoeFull; t[1].layer_idx = Lm;
    t[1].byte_len = cs::kFullLayerBytes; t[1].rank_rows = E; t[1].dims[0] = E; t[1].dims[1] = cs::kFullStride;
    t[1].xxh64 = moe_hash;
    std::vector<uint8_t> man(sizeof(secs) + sizeof(lm) + sizeof(t));
    std::memcpy(man.data(), secs, sizeof(secs));
    std::memcpy(man.data() + sizeof(secs), lm, sizeof(lm));
    std::memcpy(man.data() + sizeof(secs) + sizeof(lm), t, sizeof(t));
    PkHeader h{};
    h.magic = kPackMagic; h.version = 6u; h.precision_contract = 0x4B335031u; h.rank = 0u; h.world_size = 6u;
    h.start_layer = o.start_layer; h.num_layers = 2u; h.total_model_layers = 93u; h.flags = kFlagHasMoe; h.num_sections = 2u; h.num_tensors = 2u;
    h.manifest_off = 4096u; h.manifest_bytes = man.size(); h.manifest_xxh64 = kimi_v6::xxh64(man.data(), man.size(), 0u);
    h.total_file_bytes = 2u * kMiB2 + cs::kFullLayerBytes;
    h.expert_stride_bytes = cs::kFullStride; h.expert_scales_bytes = cs::kFullScalesBytes;
    h.header_xxh64 = kimi_v6::xxh64(&h, offsetof(PkHeader, header_xxh64), 0u);
    ::unlink(path.c_str());
    const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0644);
    if (fd < 0) return false;
    std::vector<uint8_t> page(4096u, 0u);
    std::memcpy(page.data(), &h, sizeof(h));
    const bool ok = pwrite_full(fd, page.data(), page.size(), 0u) && pwrite_full(fd, man.data(), man.size(), 4096u) &&
                    pwrite_full(fd, dense.data(), dense.size(), kMiB2) &&
                    pwrite_full(fd, layer, cs::kFullLayerBytes, 2u * kMiB2) &&
                    ::ftruncate(fd, off_t(h.total_file_bytes)) == 0;
    ::close(fd);
    return ok;
}

bool file_exists(const std::string& p) { struct stat st{}; return ::stat(p.c_str(), &st) == 0; }

bool flip_byte(const std::string& path, uint64_t off) {
    const int fd = ::open(path.c_str(), O_RDWR);
    if (fd < 0) return false;
    uint8_t b = 0u;
    const bool ok = pread_full(fd, &b, 1u, off) && (b ^= 0x5Au, pwrite_full(fd, &b, 1u, off));
    ::close(fd);
    return ok;
}

// Staged files (".<name>.<tag>.XXXXXX") left in `dir`; every converter call must leave none.
uint32_t count_staged(const std::string& dir) {
    uint32_t n = 0u;
    if (DIR* dp = ::opendir(dir.c_str())) {
        while (const dirent* de = ::readdir(dp)) {
            const std::string nm = de->d_name;
            if (nm.size() > 1u && nm[0] == '.' && (nm.find(".compact.") != std::string::npos ||
                                                   nm.find(".full.") != std::string::npos)) {
                n++;
            }
        }
        ::closedir(dp);
    }
    return n;
}

// --verify stand-ins: the staged pack must be readable through `path` and dst must not exist yet.
struct VerifyProbe {
    std::string dst;
    uint32_t calls = 0u;
    bool saw_pack = false, dst_absent = false;
    bool veto = false;          // fail the verification
    bool create_dst = false;    // make dst appear between the verification and publication
};

bool probe_verify(const std::string& path, void* ctx, std::string& why) {
    auto* p = static_cast<VerifyProbe*>(ctx);
    p->calls++;
    PkHeader h{};
    const int fd = ::open(path.c_str(), O_RDONLY);
    p->saw_pack = fd >= 0 && pread_full(fd, &h, sizeof(h), 0u) && h.magic == kPackMagic &&
                  (h.flags & kFlagCompactCs) != 0u;
    if (fd >= 0) ::close(fd);
    p->dst_absent = !file_exists(p->dst);
    if (p->create_dst) {
        const int d = ::open(p->dst.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0644);
        if (d >= 0) ::close(d);
    }
    if (p->veto) why = "test veto";
    return !p->veto;
}

// One refused conversion: false return, `want` in the error, no new destination and no staged file left behind.
void expect_refused(const std::string& dir, const std::string& src, const std::string& dst, const char* what,
                    const char* want, kimi_v6::CompactVerifyFn vf = nullptr, void* vctx = nullptr) {
    std::string err;
    const bool existed = file_exists(dst);
    const bool ok = kimi_v6::compact_pack_v6(src, dst, nullptr, &err, false, vf, vctx);
    EXPECT(!ok, "%s accepted by the converter", what);
    EXPECT(existed || !file_exists(dst), "%s: a destination was left behind", what);
    EXPECT(err.find(want) != std::string::npos, "%s: unexpected error '%s' (want '%s')", what, err.c_str(), want);
    EXPECT(count_staged(dir) == 0u, "%s: staged file left behind", what);
    std::printf("  %-36s refused: %s\n", what, err.c_str());
}

void converter_suite(const std::string& dir, uint8_t* full, const uint8_t* comp) {
    const std::string src = dir + "/mini_full.kimi", dst = dir + "/mini_cs.kimi", dst2 = dir + "/mini_cs2.kimi";
    std::vector<uint8_t> dense(kMiniDenseBytes);
    for (uint32_t i = 0; i < kMiniDenseBytes; i++) dense[i] = uint8_t(i * 131u + 7u);
    EXPECT(write_mini_pack(src, full, dense), "write mini pack");
    kimi_v6::CompactPackStats st{};
    std::string err;
    VerifyProbe vp;
    vp.dst = dst;
    EXPECT(kimi_v6::compact_pack_v6(src, dst, &st, &err, false, probe_verify, &vp), "mini pack conversion failed: %s",
           err.c_str());
    EXPECT(vp.calls == 1u && vp.saw_pack && vp.dst_absent, "--verify did not run on the staged pack before "
           "publication (calls %u, staged pack %d, dst absent %d)", vp.calls, int(vp.saw_pack), int(vp.dst_absent));
    EXPECT(count_staged(dir) == 0u, "staged file left behind after a successful conversion");
    struct stat ps{};
    const mode_t um = ::umask(0);
    ::umask(um);
    EXPECT(::stat(dst.c_str(), &ps) == 0 && (ps.st_mode & 0777) == (0644 & ~um),
           "published pack mode %o, want %o", unsigned(ps.st_mode & 0777), unsigned(0644 & ~um));
    Manifest m, ms;
    std::string why;
    EXPECT(read_manifest(dst, m, why), "%s", why.c_str());
    EXPECT(read_manifest(src, ms, why), "%s", why.c_str());
    if (m.secs.size() == 2u && m.tensors.size() == 2u && m.layers.size() == 2u && ms.tensors.size() == 2u) {
        const uint64_t hc = kimi_v6::xxh64(comp, cs::kCompactLayerBytes, 0u);
        EXPECT((m.hdr.flags & kFlagCompactCs) != 0u && m.hdr.expert_stride_bytes == cs::kCompactStride &&
               m.hdr.expert_scales_bytes == cs::kCompactScalesBytes, "mini: compact header fields");
        EXPECT(m.tensors[1].layout == kLayoutMoeCs && m.tensors[1].byte_len == cs::kCompactLayerBytes &&
               m.tensors[1].dims[1] == cs::kCompactStride && m.tensors[1].xxh64 == hc, "mini: compact MoE tensor desc");
        EXPECT(m.secs[1].logical_bytes == cs::kCompactLayerBytes && m.secs[1].xxh64 == hc &&
               m.layers[1].moe_bytes == cs::kCompactLayerBytes, "mini: compact MoE section / layer meta");
        EXPECT(std::memcmp(&m.tensors[0], &ms.tensors[0], sizeof(PkTensor)) == 0 &&
               m.secs[0].xxh64 == kimi_v6::xxh64(dense.data(), dense.size(), 0u), "mini: dense section unchanged");
        std::vector<uint8_t> got(cs::kCompactLayerBytes);
        const int fd = ::open(dst.c_str(), O_RDONLY);
        EXPECT(fd >= 0 && pread_full(fd, got.data(), got.size(), m.secs[1].file_off) &&
               std::memcmp(got.data(), comp, got.size()) == 0, "mini: compact MoE bytes != compact_layer output");
        if (fd >= 0) ::close(fd);
        EXPECT(st.moe_bytes_before - st.moe_bytes_after == cs::kSavedLayerBytes, "mini: saved bytes");
    }
    // The destination exists: refused before any work, the existing file is untouched.
    struct stat s0{}, s1{};
    ::stat(dst.c_str(), &s0);
    expect_refused(dir, src, dst, "existing destination", "already exists");
    EXPECT(file_exists(dst), "existing destination was removed");
    ::stat(dst.c_str(), &s1);
    EXPECT(s0.st_size == s1.st_size && s0.st_mtime == s1.st_mtime && s0.st_ino == s1.st_ino,
           "existing destination was modified");
    // A failing --verify: nothing is published.
    VerifyProbe veto;
    veto.dst = dst2;
    veto.veto = true;
    expect_refused(dir, src, dst2, "failing --verify", "test veto", probe_verify, &veto);
    // The destination appears after the checks but before publication: link(2) refuses, the newcomer is untouched.
    VerifyProbe race;
    race.dst = dst2;
    race.create_dst = true;
    std::string rerr;
    EXPECT(!kimi_v6::compact_pack_v6(src, dst2, nullptr, &rerr, false, probe_verify, &race) &&
           ::stat(dst2.c_str(), &s1) == 0 && s1.st_size == 0 && count_staged(dir) == 0u,
           "destination created before publication was replaced (%s)", rerr.c_str());
    std::printf("  %-36s refused: %s\n", "destination appearing concurrently", rerr.c_str());
    ::unlink(dst2.c_str());
    // Corrupt one trellis code byte of the source layer: the MoE tensor XXH64 must fail.
    const uint64_t code_off = 2u * kMiB2 + 123457u;
    EXPECT(flip_byte(src, code_off), "flip source code byte");
    expect_refused(dir, src, dst2, "corrupt source MoE tensor", "tensor XXH64 mismatch");
    EXPECT(flip_byte(src, code_off), "restore source code byte");
    // Corrupt the dense section: section XXH64 must fail.
    EXPECT(flip_byte(src, kMiB2 + 100u), "flip source dense byte");
    expect_refused(dir, src, dst2, "corrupt source dense section", "source section XXH64 mismatch");
    EXPECT(flip_byte(src, kMiB2 + 100u), "restore source dense byte");
    // Stored hashes that disagree with intact bytes: MoE section XXH64, non-MoE tensor XXH64.
    MiniOpts mo;
    mo.moe_section_hash_xor = 1u;
    EXPECT(write_mini_pack(src, full, dense, mo), "write mini pack (MoE section hash)");
    expect_refused(dir, src, dst2, "wrong MoE section XXH64", "source MoE section XXH64 mismatch");
    mo = MiniOpts{};
    mo.dense_tensor_hash_xor = 1u;
    EXPECT(write_mini_pack(src, full, dense, mo), "write mini pack (dense tensor hash)");
    expect_refused(dir, src, dst2, "wrong dense tensor XXH64", "source tensor L00.dummy XXH64 mismatch");
    // Nonzero start_layer: metas are indexed by layer_idx - start_layer.
    mo = MiniOpts{};
    mo.start_layer = 40u;
    EXPECT(write_mini_pack(src, full, dense, mo), "write mini pack (start_layer 40)");
    EXPECT(kimi_v6::compact_pack_v6(src, dst2, nullptr, &err, false) && count_staged(dir) == 0u,
           "start_layer = 40 pack not converted: %s", err.c_str());
    Manifest m40;
    EXPECT(read_manifest(dst2, m40, why), "%s", why.c_str());
    if (m40.layers.size() == 2u && m40.tensors.size() == 2u) {
        EXPECT(m40.hdr.start_layer == 40u && m40.layers[1].layer_idx == 41u &&
               m40.layers[1].moe_bytes == cs::kCompactLayerBytes && m40.layers[1].moe_off == 0u &&
               m40.layers[0].moe_bytes == 0u && m40.tensors[1].layout == kLayoutMoeCs &&
               std::strcmp(m40.tensors[1].name, "L41.moe_k1p5") == 0,
               "start_layer = 40: layer meta / tensor not updated at layer_idx - start_layer");
    }
    std::printf("  %-36s converted (L41.moe_k1p5 -> meta 1)\n", "start_layer = 40");
    ::unlink(dst2.c_str());
    mo.moe_layer_rel = -1;  // L39 < start_layer
    EXPECT(write_mini_pack(src, full, dense, mo), "write mini pack (layer below start)");
    expect_refused(dir, src, dst2, "MoE tensor below start_layer", "outside [start_layer");
    mo.moe_layer_rel = 2;   // L42 >= start_layer + num_layers
    EXPECT(write_mini_pack(src, full, dense, mo), "write mini pack (layer past end)");
    expect_refused(dir, src, dst2, "MoE tensor past start_layer + num_layers", "outside [start_layer");
    mo.moe_layer_rel = 0;   // L40 is in range but its meta has no MoE
    EXPECT(write_mini_pack(src, full, dense, mo), "write mini pack (layer without MoE meta)");
    expect_refused(dir, src, dst2, "MoE tensor on a non-MoE meta", "unexpected MoE tensor");
    // Ineligible layer with valid checksums: one gate_su sign flipped.
    uint16_t* s = full_scales(full, 7u);
    s[cs::kFullGateSu + 300u] ^= 0x8000u;
    EXPECT(write_mini_pack(src, full, dense), "write ineligible mini pack");
    expect_refused(dir, src, dst2, "ineligible layer", "not compact-eligible");
    s[cs::kFullGateSu + 300u] ^= 0x8000u;
    ::unlink(src.c_str());
    ::unlink(dst.c_str());
    ::unlink(dst2.c_str());
}

// Host-level fail-closed checks of compact_layer / validate_compact_layer on the synthetic layer.
void host_fail_closed_suite(uint8_t* full, uint8_t* comp) {
    std::string err;
    struct Mut { const char* what; uint32_t e, tab, col; uint16_t xor_v, set_v; };
    const Mut muts[] = {
        {"gate_su sign flip", 17u, cs::kFullGateSu, 1000u, 0x8000u, 0u},
        {"up_su sign flip", 400u, cs::kFullUpSu, 129u, 0x8000u, 0u},
        {"down_sv sign flip", 895u, cs::kFullDownSv, 3583u, 0x8000u, 0u},
        {"up_su +Inf", 5u, cs::kFullUpSu, 200u, 0u, 0x7C00u},
        {"down_sv NaN block value", 6u, cs::kFullDownSv, 1024u, 0u, 0x7E00u},
        {"gate_su magnitude change", 8u, cs::kFullGateSu, 77u, 0x0001u, 0u},
    };
    std::vector<uint8_t> tmp(cs::kCompactLayerBytes);
    for (const Mut& m : muts) {
        uint16_t* p = full_scales(full, m.e) + m.tab + m.col;
        const uint16_t keep = *p;
        *p = m.set_v ? m.set_v : uint16_t(keep ^ m.xor_v);
        cs::SignFactorization f{};
        const bool ok = cs::compact_layer(full, tmp.data(), &err, &f);
        EXPECT(!ok, "compact_layer accepted: %s", m.what);
        std::string err16;
        EXPECT(!cs::compact_layer(full, tmp.data(), &err16, nullptr, 16u) && err16 == err,
               "%s: 16-thread result differs (%s)", m.what, err16.c_str());
        std::printf("  %-28s refused: %s\n", m.what, err.c_str());
        *p = keep;
    }
    // validate_compact_layer: tail magic, block-start mask bit, non-finite block value, record padding.
    struct CMut { const char* what; uint64_t off; uint8_t xor_v, or_v; };
    const CMut cm[] = {
        {"tail magic", cs::kSignTailOff + cs::kTailMagicOff, 0x01u, 0u},
        {"block-start mask bit", cs::kSignTailOff + 16u, 0x01u, 0u},
        {"tail padding", cs::kSignTailOff + 2000u, 0x10u, 0u},
        {"non-finite block value", uint64_t(33u) * cs::kCompactStride + cs::kScalesOff + 2u * 30u + 1u, 0u, 0x7Cu},
        {"record padding", uint64_t(34u) * cs::kCompactStride + cs::kScalesOff + 200u, 0x01u, 0u},
    };
    for (const CMut& m : cm) {
        const uint8_t keep = comp[m.off];
        comp[m.off] = uint8_t((keep ^ m.xor_v) | m.or_v);
        EXPECT(!cs::validate_compact_layer(comp, &err), "validate_compact_layer accepted: %s", m.what);
        std::printf("  %-28s refused: %s\n", m.what, err.c_str());
        comp[m.off] = keep;
    }
    EXPECT(cs::validate_compact_layer(comp, &err), "restored compact layer rejected: %s", err.c_str());
    // check_compact_blob (the bridge's binding check): 256 B aligned section offset and base address. The shifted
    // copy is a valid layer, so alignment is the only reason it can be refused.
    EXPECT(cs::check_compact_blob(comp, 4096u, &err), "aligned compact blob rejected: %s", err.c_str());
    EXPECT(!cs::check_compact_blob(comp, 4096u + 128u, &err) && err.find("section offset") != std::string::npos,
           "misaligned section offset accepted (%s)", err.c_str());
    std::printf("  %-28s refused: %s\n", "section offset 4096 + 128", err.c_str());
    void* raw = nullptr;
    EXPECT(::posix_memalign(&raw, 256u, cs::kCompactLayerBytes + 256u) == 0, "posix_memalign");
    if (raw) {
        uint8_t* mis = static_cast<uint8_t*>(raw) + 128u;
        std::memcpy(mis, comp, cs::kCompactLayerBytes);
        EXPECT(cs::validate_compact_layer(mis, &err), "shifted copy is not a valid layer: %s", err.c_str());
        EXPECT(!cs::check_compact_blob(mis, 0u, &err) && err.find("base address") != std::string::npos,
               "misaligned base address accepted (%s)", err.c_str());
        std::printf("  %-28s refused: %s\n", "base address 256 B + 128", err.c_str());
        std::free(raw);
    }
}

// All-zero blocks. A nonzero relative sign mask under block values of zero magnitude (+0 or -0 in every expert)
// is not what the full verifier produces: the host validator rejects it per side and accepts the zero mask. On the
// GPU the compact sign meta then clears sign_*_ok exactly like the full verifier on the expanded layer, prefill v7
// output stays bit-identical (both fall back), and the canonical zero mask gives an identical passing meta.
void zero_block_suite(Dev& d, const uint8_t* full, const uint8_t* comp, std::mt19937& rng) {
    constexpr uint32_t kBin = 5u, kBout = 7u;
    std::vector<uint8_t> ct(comp, comp + cs::kCompactLayerBytes);
    uint8_t* tail = ct.data() + cs::kSignTailOff;
    auto mask16 = [&](uint32_t side, uint32_t b) { return tail + (side * cs::kMaskWords + b * 4u) * 4u; };
    auto any_nz = [](const uint8_t* p) { return std::any_of(p, p + 16, [](uint8_t v) { return v != 0u; }); };
    EXPECT(any_nz(mask16(0u, kBin)) && any_nz(mask16(1u, kBout)), "synthetic masks of blocks %u / %u are zero", kBin,
           kBout);
    for (uint32_t e = 0; e < E; e++) {
        uint8_t* rec = ct.data() + uint64_t(e) * cs::kCompactStride + cs::kScalesOff;
        const uint16_t z = (e & 1u) ? 0x8000u : 0u;  // zero magnitude, either sign
        std::memcpy(rec + cs::mag_gate(kBin) * 2u, &z, 2u);
        std::memcpy(rec + cs::mag_up(kBin) * 2u, &z, 2u);
        std::memcpy(rec + cs::mag_down(kBout) * 2u, &z, 2u);
    }
    uint8_t keep_in[16], keep_out[16];
    std::memcpy(keep_in, mask16(0u, kBin), 16u);
    std::memcpy(keep_out, mask16(1u, kBout), 16u);
    std::string err;
    EXPECT(!cs::validate_compact_layer(ct.data(), &err) && err.find("signs.in") != std::string::npos,
           "nonzero signs.in mask of an all-zero block accepted (%s)", err.c_str());
    std::printf("  %-28s refused: %s\n", "zero block, signs.in mask", err.c_str());
    std::memset(mask16(0u, kBin), 0, 16u);
    EXPECT(!cs::validate_compact_layer(ct.data(), &err) && err.find("signs.out") != std::string::npos,
           "nonzero signs.out mask of an all-zero block accepted (%s)", err.c_str());
    std::printf("  %-28s refused: %s\n", "zero block, signs.out mask", err.c_str());
    std::memset(mask16(1u, kBout), 0, 16u);
    EXPECT(cs::validate_compact_layer(ct.data(), &err), "canonical all-zero blocks rejected: %s", err.c_str());

    std::vector<uint8_t> ft(cs::kFullLayerBytes);
    std::vector<uint32_t> all(E), ids;
    std::vector<float> g;
    for (uint32_t e = 0; e < E; e++) all[e] = e;
    for (int canonical = 1; canonical >= 0; canonical--) {
        if (!canonical) {
            std::memcpy(mask16(0u, kBin), keep_in, 16u);
            std::memcpy(mask16(1u, kBout), keep_out, 16u);
        }
        // The full layer the compact one stands for (codes + rebuilt scales), as the full verifier sees it.
        for (uint32_t e = 0; e < E; e++) {
            const uint8_t* src = ct.data() + uint64_t(e) * cs::kCompactStride;
            uint8_t* dst = ft.data() + uint64_t(e) * cs::kFullStride;
            std::memcpy(dst, src, cs::kScalesOff);
            cs::expand_expert_scales(src + cs::kScalesOff, tail, dst + cs::kScalesOff);
        }
        const cs::SignFactorization hf = cs::verify_layer_signs(ft.data(), 16u);
        EXPECT(hf.in_ok == bool(canonical) && hf.out_ok == bool(canonical),
               "host full verifier on the expanded layer (canonical %d): in %d out %d", canonical, int(hf.in_ok),
               int(hf.out_ok));
        CK(cudaMemcpy(d.full, ft.data(), ft.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d.comp, ct.data(), ct.size(), cudaMemcpyHostToDevice));
        make_routing(rng, all, 64u, ids, g);
        upload_inputs(d, rng, ids, g, 64u, 1.0f);
        kimi_v7::MoeV7SignMeta mf{}, mc{};
        const std::vector<float> a = prefill_v7_out(d, MoeLayout::Full, 64u, 1, 1, &mf);
        const std::vector<float> b = prefill_v7_out(d, MoeLayout::Compact, 64u, 1, 1, &mc);
        EXPECT(count_nonfinite(a) == 0u && same_bits(a, b), "zero blocks (canonical %d): prefill v7 compact != full",
               canonical);
        const uint32_t want = canonical ? 1u : 0u;
        EXPECT(mf.sign_in_ok == want && mf.sign_out_ok == want && mc.sign_in_ok == want && mc.sign_out_ok == want,
               "zero blocks (canonical %d): sign meta ok full in %u out %u, compact in %u out %u", canonical,
               mf.sign_in_ok, mf.sign_out_ok, mc.sign_in_ok, mc.sign_out_ok);
        if (canonical) EXPECT(std::memcmp(&mf, &mc, sizeof(mf)) == 0, "zero blocks (canonical): sign meta differs");
        std::printf("  %-28s GPU sign meta in/out ok %u/%u (full %u/%u), prefill v7 bit-identical\n",
                    canonical ? "zero blocks, zero masks" : "zero blocks, nonzero masks", mc.sign_in_ok,
                    mc.sign_out_ok, mf.sign_in_ok, mf.sign_out_ok);
    }
    upload_layer(d, full, comp);
}

int synthetic_suite(const std::string& tmp_dir) {
    std::printf("\n=== Synthetic layer ===\n");
    std::mt19937 rng(20261209u);
    Dev d;
    dev_alloc(d);
    uint8_t *full = nullptr, *comp = nullptr, *back = nullptr;
    CK(cudaMallocHost(&full, cs::kFullLayerBytes));
    CK(cudaMallocHost(&comp, cs::kCompactLayerBytes));
    CK(cudaMallocHost(&back, cs::kFullLayerBytes));
    make_synthetic_layer(d, full, rng);

    std::string err;
    cs::SignFactorization f{};
    EXPECT(cs::compact_layer(full, comp, &err, &f), "compact_layer: %s", err.c_str());
    {
        // Thread count must not change anything: 1 thread vs 16 threads, bytes and factorization.
        std::vector<uint8_t> comp16(cs::kCompactLayerBytes);
        cs::SignFactorization f16{};
        EXPECT(cs::compact_layer(full, comp16.data(), &err, &f16, 16u) &&
               std::memcmp(comp16.data(), comp, cs::kCompactLayerBytes) == 0 &&
               std::memcmp(f16.sign_in_mask, f.sign_in_mask, sizeof(f.sign_in_mask)) == 0 &&
               std::memcmp(f16.sign_out_mask, f.sign_out_mask, sizeof(f.sign_out_mask)) == 0 &&
               f16.in_ok == f.in_ok && f16.out_ok == f.out_ok &&
               std::memcmp(&f16.max_abs_in_scale, &f.max_abs_in_scale, 4u) == 0,
               "compact_layer differs between 1 and 16 threads");
    }
    EXPECT(cs::expand_layer(comp, back, &err) && std::memcmp(back, full, cs::kFullLayerBytes) == 0,
           "expand(compact) != full: %s", err.c_str());
    std::printf("  1. compact_layer + expand_layer round trip: %s (max |block| %.4f)\n",
                std::memcmp(back, full, cs::kFullLayerBytes) == 0 ? "bit-exact" : "MISMATCH", double(f.max_abs_in_scale));
    upload_layer(d, full, comp);

    WhtPair w;
    build_wht_pair(d, w, "synthetic");
    std::vector<uint32_t> pool;
    for (uint32_t i = 0; i < 40u; i++) pool.push_back((i * 23u + 100u) % E);
    pool.push_back(3u); pool.push_back(9u); pool.push_back(11u);  // edge-case experts
    uint32_t n_cmp = 0u;
    decode_parity(d, w, rng, pool, "synthetic", &n_cmp);
    std::vector<uint32_t> all(E);
    for (uint32_t e = 0; e < E; e++) all[e] = e;
    {
        std::vector<uint32_t> ids; std::vector<float> g;
        make_routing(rng, pool, kWideRows, ids, g);
        upload_inputs(d, rng, ids, g, kWideRows, 1.0f);
        EXPECT(same_bits(wide_out(d, MoeLayout::Full, kWideRows), wide_out(d, MoeLayout::Compact, kWideRows)),
               "wide verification path (M=%u): compact != full", kWideRows);
        n_cmp++;
    }
    std::printf("  2. decode M=1/6/16 x fused/2-chunk FC1 x baseline/WHT + wide M=%u: %u bit-exact comparisons\n",
                kWideRows, n_cmp);
    uint32_t n_pf = 0u, fb_in = 0u, fb_out = 0u;
    prefill_parity(d, rng, all, "synthetic", &n_pf, &fb_in, &fb_out, true);
    std::printf("  3. prefill v7 / v5: %u bit-exact comparisons (FC1 fallback runs %u, Down fallback runs %u)\n",
                n_pf, fb_in, fb_out);
    EXPECT(fb_in > 0u && fb_out > 0u, "hot input did not exercise both fail-closed fallbacks (in %u out %u)", fb_in, fb_out);

    std::printf("  4. fail-closed:\n");
    host_fail_closed_suite(full, comp);
    zero_block_suite(d, full, comp, rng);
    converter_suite(tmp_dir, full, comp);

    const double saved_rank = double(cs::kSavedLayerBytes) * 92.0;
    std::printf("  5. RAM: full %llu B/layer, compact %llu B/layer, saved %llu B/layer = %.4f GiB per 92-layer rank "
                "(%u B/expert minus the 4 KiB tail)\n",
                (unsigned long long)cs::kFullLayerBytes, (unsigned long long)cs::kCompactLayerBytes,
                (unsigned long long)cs::kSavedLayerBytes, saved_rank / double(1ull << 30),
                cs::kFullStride - cs::kCompactStride);
    EXPECT(cs::kSavedLayerBytes == uint64_t(E) * (cs::kFullStride - cs::kCompactStride) - cs::kSignTailBytes,
           "saved-bytes arithmetic");

    CK(cudaFreeHost(full)); CK(cudaFreeHost(comp)); CK(cudaFreeHost(back));
    dev_free(d);
    return 0;
}

// ---------------------------------------------------------------------------------------------------------------
// Real pack
// ---------------------------------------------------------------------------------------------------------------
struct LatAcc {
    double full_us[3] = {}, comp_us[3] = {};
    uint32_t n = 0u;
};

float timed_decode_us(const Dev& d, MoeLayout ly, const MoeDecodeWht* w, uint32_t M, cudaEvent_t e0, cudaEvent_t e1) {
    l2_flush_kernel<<<192, 256, 0, d.st>>>(reinterpret_cast<const uint4*>(d.flush), kFlushBytes / 16u, d.sink);
    CK(cudaEventRecord(e0, d.st));
    run_decode_moe(d, blob_of(d, ly), ly, w, M, M * K);
    CK(cudaEventRecord(e1, d.st));
    CK(cudaEventSynchronize(e1));
    float ms = 0.0f;
    CK(cudaEventElapsedTime(&ms, e0, e1));
    return 1000.0f * ms;
}

// Cold-L2 latency of the served decode MoE path (dispatch + FC1 + Down + reduce, Pre/Post-WHT) for one layer.
void latency_layer(const Dev& d, const WhtPair& w, std::mt19937& rng, LatAcc& acc) {
    constexpr uint32_t ITERS = 21u, ROT = 7u;
    std::vector<uint32_t> all(E);
    for (uint32_t e = 0; e < E; e++) all[e] = e;
    std::vector<std::vector<uint32_t>> ids(ROT);
    std::vector<float> g;
    for (auto& v : ids) make_routing(rng, all, KIMI_MAX_DECODE_M, v, g);
    upload_inputs(d, rng, ids[0], g, KIMI_MAX_DECODE_M, 1.0f);
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    const uint32_t Ms[3] = {1u, 6u, 16u};
    for (uint32_t mi = 0; mi < 3u; mi++) {
        std::vector<float> tf, tc;
        for (uint32_t it = 0; it < ITERS + 2u; it++) {
            CK(cudaMemcpy(d.ids, ids[it % ROT].data(), ids[it % ROT].size() * 4u, cudaMemcpyHostToDevice));
            const bool cf = (it & 1u) != 0u;  // alternate the order
            const float a = timed_decode_us(d, cf ? MoeLayout::Compact : MoeLayout::Full,
                                            cf ? w.comp.get(0u) : w.full.get(0u), Ms[mi], e0, e1);
            const float b = timed_decode_us(d, cf ? MoeLayout::Full : MoeLayout::Compact,
                                            cf ? w.full.get(0u) : w.comp.get(0u), Ms[mi], e0, e1);
            if (it < 2u) continue;
            (cf ? tc : tf).push_back(a);
            (cf ? tf : tc).push_back(b);
        }
        std::sort(tf.begin(), tf.end());
        std::sort(tc.begin(), tc.end());
        acc.full_us[mi] += tf[tf.size() / 2u];
        acc.comp_us[mi] += tc[tc.size() / 2u];
    }
    acc.n++;
    CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
}

struct BridgeLoad {
    bool ok = false;
    int64_t avail_drop_kb = 0;
    uint32_t n_moe = 0u, n_compact = 0u, n_bytes_ok = 0u, n_digest_ok = 0u, n_digest = 0u;
};

// Loads <dir>/rank<r>.kimi through the engine bridge, checks the MoE binding, and recomputes the served decode
// output digest of a few layers on the bridge-bound blobs.
BridgeLoad bridge_load(const std::string& dir, uint32_t rank, bool want_compact, const std::vector<uint64_t>& digests,
                       const std::vector<uint32_t>& digest_layers, Dev& d, uint64_t seed) {
    BridgeLoad r;
    ::unsetenv("KIMI_FAST_PACK_DIR");
    PackV6OwnedHandle* pack = nullptr;
    std::vector<LoadedLayer> layers;
    HostNumaBuf embed;
    uint8_t *w_lm = nullptr, *s_lm = nullptr;
    __nv_bfloat16 *fn = nullptr, *rn = nullptr, *rp = nullptr;
    LoadedDSpark ds;
    const int64_t a0 = mem_available_kb();
    r.ok = try_load_pack_v6_bridge(dir, rank, 6u, KIMI_NUM_LAYERS, false, &pack, layers, embed, &w_lm, &s_lm, &fn, &rn,
                                   &rp, ds);
    const int64_t a1 = mem_available_kb();
    r.avail_drop_kb = a0 - a1;
    if (!r.ok) return r;
    const uint64_t want_bytes = want_compact ? cs::kCompactLayerBytes : cs::kFullLayerBytes;
    for (const auto& L : layers) {
        if (!L.moe_tp6_buf.ptr) continue;
        r.n_moe++;
        r.n_compact += (L.moe_layout == MoeLayout::Compact) ? 1u : 0u;
        r.n_bytes_ok += (L.moe_tp6_buf.bytes == want_bytes) ? 1u : 0u;
    }
    for (size_t i = 0; i < digest_layers.size(); i++) {
        const LoadedLayer& L = layers[digest_layers[i]];
        if (!L.moe_tp6_buf.ptr) continue;
        const uint8_t* blobs[1] = {static_cast<const uint8_t*>(L.moe_tp6_buf.ptr)};
        const MoeLayout lys[1] = {L.moe_layout};
        MoeDecodeWhtTable t;
        EXPECT(t.build(blobs, 1u, true, true, d.st, lys), "bridge WHT build");
        r.n_digest++;
        r.n_digest_ok += (served_digest(d, blobs[0], L.moe_layout, t.get(0u), seed + digest_layers[i]) == digests[i])
                         ? 1u : 0u;
    }
    for (auto& L : layers) L.moe_tp6_buf.ptr = nullptr;
    embed.free();
    free_pack_v6_bridge(pack);
    return r;
}

// Step 8: converter on the real pack + bridge loads of both packs + corrupted pack rejection.
void real_convert_suite(const std::string& path, const Manifest& m, const std::vector<uint64_t>& comp_hash,
                        const std::vector<uint64_t>& digest, Dev& d, uint64_t seed, const std::string& tmp_dir) {
    const std::string dir = tmp_dir + "/cs_real";
    char fname[32];
    std::snprintf(fname, sizeof(fname), "/rank%u.kimi", m.hdr.rank);
    const std::string dst = dir + fname;
    EXPECT(::mkdir(dir.c_str(), 0755) == 0, "mkdir %s", dir.c_str());
    kimi_v6::CompactPackStats st{};
    std::string err;
    std::printf("  8. compact_pack_v6 -> %s\n", dst.c_str());
    const bool conv_ok = kimi_v6::compact_pack_v6(path, dst, &st, &err, false);
    EXPECT(conv_ok, "real conversion failed: %s", err.c_str());
    uint32_t n_moe = 0u;
    for (const auto& lm : m.layers) n_moe += lm.has_moe ? 1u : 0u;
    if (conv_ok) {
        std::printf("     %u MoE layers, file %.3f -> %.3f GiB, SEC_MOE %.3f -> %.3f GiB (-%llu B = %.4f GiB), %.1f s\n",
                    st.moe_layers, double(st.src_bytes) / double(1ull << 30), double(st.dst_bytes) / double(1ull << 30),
                    double(st.moe_bytes_before) / double(1ull << 30), double(st.moe_bytes_after) / double(1ull << 30),
                    (unsigned long long)(st.moe_bytes_before - st.moe_bytes_after),
                    double(st.moe_bytes_before - st.moe_bytes_after) / double(1ull << 30), st.elapsed_sec);
        EXPECT(st.moe_layers == n_moe && st.moe_bytes_before - st.moe_bytes_after == uint64_t(n_moe) * cs::kSavedLayerBytes,
               "real conversion stats");
        Manifest c;
        std::string why;
        EXPECT(read_manifest(dst, c, why), "%s", why.c_str());
        uint32_t same = 0u, moe_ok = 0u;
        for (size_t i = 0; i < c.tensors.size() && c.tensors.size() == m.tensors.size(); i++) {
            const PkTensor& a = m.tensors[i];
            const PkTensor& b = c.tensors[i];
            if (a.section_idx < m.secs.size() && m.secs[a.section_idx].kind == kSecMoe) {
                moe_ok += (std::strncmp(a.name, b.name, 64) == 0 && b.layout == kLayoutMoeCs &&
                           b.byte_len == cs::kCompactLayerBytes && b.dims[1] == cs::kCompactStride &&
                           b.layer_idx < comp_hash.size() && b.xxh64 == comp_hash[b.layer_idx]) ? 1u : 0u;
            } else {
                same += (std::memcmp(&a, &b, sizeof(PkTensor)) == 0) ? 1u : 0u;
            }
        }
        EXPECT(c.tensors.size() == m.tensors.size() && moe_ok == n_moe && same + n_moe == m.tensors.size(),
               "converted manifest: %u/%u MoE tensors match host compaction, %u/%zu other tensors unchanged", moe_ok,
               n_moe, same, m.tensors.size() - n_moe);
        EXPECT((c.hdr.flags & kFlagCompactCs) != 0u && c.hdr.flags == (m.hdr.flags | kFlagCompactCs) &&
               c.hdr.expert_stride_bytes == cs::kCompactStride, "converted header flags / stride");
        std::printf("     manifest: %u/%u MoE tensors == host-compacted layers, %u other tensors byte-identical\n",
                    moe_ok, n_moe, same);
    }

    std::vector<uint32_t> dl;
    std::vector<uint64_t> dd;
    for (uint32_t l : {1u, 2u, 46u, 91u, 92u}) {
        if (l < digest.size() && digest[l] != 0u) { dl.push_back(l); dd.push_back(digest[l]); }
    }
    const std::string src_dir = path.substr(0, path.find_last_of('/'));
    const BridgeLoad bf = bridge_load(src_dir, m.hdr.rank, false, dd, dl, d, seed);
    EXPECT(bf.ok && bf.n_moe == n_moe && bf.n_compact == 0u && bf.n_bytes_ok == n_moe && bf.n_digest_ok == bf.n_digest,
           "bridge(full): ok=%d moe=%u compact=%u bytes_ok=%u digests %u/%u", int(bf.ok), bf.n_moe, bf.n_compact,
           bf.n_bytes_ok, bf.n_digest_ok, bf.n_digest);
    std::printf("     bridge(full):    %u MoE layers Full, MemAvailable -%.3f GiB, served decode digests %u/%u\n",
                bf.n_moe, double(bf.avail_drop_kb) / double(1u << 20), bf.n_digest_ok, bf.n_digest);
    if (conv_ok) {
        const BridgeLoad bc = bridge_load(dir, m.hdr.rank, true, dd, dl, d, seed);
        EXPECT(bc.ok && bc.n_moe == n_moe && bc.n_compact == n_moe && bc.n_bytes_ok == n_moe &&
               bc.n_digest_ok == bc.n_digest && bc.n_digest == dl.size(),
               "bridge(compact): ok=%d moe=%u compact=%u bytes_ok=%u digests %u/%u", int(bc.ok), bc.n_moe,
               bc.n_compact, bc.n_bytes_ok, bc.n_digest_ok, bc.n_digest);
        const double saved = double(bf.avail_drop_kb - bc.avail_drop_kb) / double(1u << 20);
        std::printf("     bridge(compact): %u MoE layers Compact, MemAvailable -%.3f GiB, served decode digests %u/%u "
                    "(== full layout)\n", bc.n_compact, double(bc.avail_drop_kb) / double(1u << 20), bc.n_digest_ok,
                    bc.n_digest);
        std::printf("     measured RAM saved at boot: %.3f GiB (exact MoE bytes: %.4f GiB)\n", saved,
                    double(uint64_t(n_moe) * cs::kSavedLayerBytes) / double(1ull << 30));
        EXPECT(saved > 1.2 && saved < 2.1, "measured RAM saving %.3f GiB outside [1.2, 2.1]", saved);

        // Fail-closed: one flipped byte inside SEC_MOE_K1P5 of the compact pack -> section XXH64 -> bridge refuses.
        Manifest c;
        std::string why;
        if (read_manifest(dst, c, why)) {
            uint64_t moe_off = 0u;
            for (const auto& sct : c.secs) if (sct.kind == kSecMoe) moe_off = sct.file_off;
            EXPECT(moe_off != 0u && flip_byte(dst, moe_off + 777777777ull), "corrupt compact pack");
            const BridgeLoad bx = bridge_load(dir, m.hdr.rank, true, {}, {}, d, seed);
            EXPECT(!bx.ok, "bridge accepted a compact pack with a corrupted MoE byte");
            std::printf("     corrupted compact pack (1 MoE byte): bridge %s\n", bx.ok ? "ACCEPTED" : "refused");
        }
    }
    ::unlink(dst.c_str());
    ::rmdir(dir.c_str());
    EXPECT(!file_exists(dst), "temporary compact pack not removed");
}

int real_pack_suite(const std::string& path, uint32_t max_layers, bool do_convert, const std::string& tmp_dir) {
    std::printf("\n=== Real pack %s (read-only) ===\n", path.c_str());
    Manifest m;
    std::string why;
    EXPECT(read_manifest(path, m, why), "%s", why.c_str());
    if (m.tensors.empty()) return 1;
    EXPECT((m.hdr.flags & (kFlagCompactCs | 2u)) == 0u && m.hdr.expert_stride_bytes == cs::kFullStride,
           "argument must be a full-layout pack (flags 0x%x stride %u)", m.hdr.flags, m.hdr.expert_stride_bytes);
    std::vector<uint32_t> moe_l;
    for (const auto& lm : m.layers) if (lm.has_moe) moe_l.push_back(lm.layer_idx);
    const uint32_t n_layers = std::min<uint32_t>(uint32_t(moe_l.size()), max_layers);
    std::printf("  rank %u, %zu MoE layers (checking %u)\n", m.hdr.rank, moe_l.size(), n_layers);

    Dev d;
    dev_alloc(d);
    uint8_t *full = nullptr, *comp = nullptr, *back = nullptr;
    CK(cudaMallocHost(&full, cs::kFullLayerBytes));
    CK(cudaMallocHost(&comp, cs::kCompactLayerBytes));
    CK(cudaMallocHost(&back, cs::kFullLayerBytes));
    const int fd = ::open(path.c_str(), O_RDONLY);
    EXPECT(fd >= 0, "open %s", path.c_str());
    std::vector<uint64_t> comp_hash(KIMI_NUM_LAYERS, 0u), digest(KIMI_NUM_LAYERS, 0u);
    std::vector<uint32_t> all(E);
    for (uint32_t e = 0; e < E; e++) all[e] = e;
    LatAcc lat;
    uint32_t n_cmp = 0u, n_pf = 0u, fb_in = 0u, fb_out = 0u, n_ok = 0u;
    const uint64_t seed = 0xC0FFEEull;
    const auto t0 = std::chrono::steady_clock::now();
    for (uint32_t i = 0; i < n_layers && fd >= 0; i++) {
        const uint32_t l = moe_l[i];
        char name[64];
        std::snprintf(name, sizeof(name), "L%02u.moe_k1p5", l);
        const PkTensor* t = find_tensor(m, name);
        EXPECT(t && t->byte_len == cs::kFullLayerBytes, "%s missing / wrong size", name);
        if (!t) continue;
        const int fail0 = g_fail;
        const uint64_t off = m.secs[t->section_idx].file_off + t->offset_in_section;
        EXPECT(pread_full(fd, full, cs::kFullLayerBytes, off), "%s read", name);
#ifdef POSIX_FADV_DONTNEED
        ::posix_fadvise(fd, off_t(off), off_t(cs::kFullLayerBytes), POSIX_FADV_DONTNEED);
#endif
        EXPECT(kimi_v6::xxh64(full, cs::kFullLayerBytes, 0u) == t->xxh64, "%s source XXH64", name);
        std::string err;
        cs::SignFactorization f{};
        const bool ok = cs::compact_layer(full, comp, &err, &f, 16u);
        EXPECT(ok, "%s: compact_layer: %s", name, err.c_str());
        if (!ok) continue;
        EXPECT(cs::expand_layer(comp, back, &err, 16u) && std::memcmp(back, full, cs::kFullLayerBytes) == 0,
               "%s: expand(compact) != source bytes", name);
        comp_hash[l] = kimi_v6::xxh64(comp, cs::kCompactLayerBytes, 0u);
        upload_layer(d, full, comp);
        WhtPair w;
        build_wht_pair(d, w, name);
        std::mt19937 rng{static_cast<uint32_t>(seed * 31u + l)};
        decode_parity(d, w, rng, all, name, &n_cmp);
        prefill_parity(d, rng, all, name, &n_pf, &fb_in, &fb_out, (i % 8u) == 0u);
        digest[l] = served_digest(d, d.full, MoeLayout::Full, w.full.get(0u), seed + l);
        EXPECT(served_digest(d, d.comp, MoeLayout::Compact, w.comp.get(0u), seed + l) == digest[l],
               "%s: served decode digest differs", name);
        if ((i % 8u) == 0u || i + 1u == n_layers) latency_layer(d, w, rng, lat);
        n_ok += (g_fail == fail0) ? 1u : 0u;
        std::printf("  %s: factored (max|in block| %.4f), expand==source, %s  [%u/%u, %.0f s]\n", name,
                    double(f.max_abs_in_scale), g_fail == fail0 ? "0-ULP decode/prefill/v5 parity" : "FAILED", i + 1u,
                    n_layers, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        std::fflush(stdout);
    }
    if (fd >= 0) ::close(fd);
    std::printf("  6. %u/%u layers bit-exact: %u decode + %u prefill comparisons (FC1 fallback runs %u, Down "
                "fallback runs %u)\n", n_ok, n_layers, n_cmp, n_pf, fb_in, fb_out);
    EXPECT(n_ok == n_layers, "%u layers failed", n_layers - n_ok);
    if (lat.n > 0u) {
        std::printf("  7. cold-L2 decode MoE (dispatch+FC1+Down+reduce, Pre/Post-WHT), mean of per-layer medians over "
                    "%u layers:\n", lat.n);
        const uint32_t Ms[3] = {1u, 6u, 16u};
        for (uint32_t mi = 0; mi < 3u; mi++) {
            const double a = lat.full_us[mi] / lat.n, b = lat.comp_us[mi] / lat.n;
            std::printf("     M=%-2u full %8.2f us  compact %8.2f us  delta %+7.2f us/layer (%+6.2f%%) = %+8.1f us x92\n",
                        Ms[mi], a, b, b - a, 100.0 * (b - a) / a, 92.0 * (b - a));
        }
    }
    CK(cudaFreeHost(full)); CK(cudaFreeHost(comp)); CK(cudaFreeHost(back));
    CK(cudaFree(d.full)); CK(cudaFree(d.comp));
    d.full = d.comp = nullptr;
    if (do_convert && n_layers == moe_l.size()) real_convert_suite(path, m, comp_hash, digest, d, seed, tmp_dir);
    dev_free(d);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    std::string pack;
    uint32_t max_layers = 0xFFFFFFFFu;
    bool do_convert = true;
    for (int i = 1; i < argc; i++) {
        if (!std::strcmp(argv[i], "--layers") && i + 1 < argc) max_layers = uint32_t(std::atoi(argv[++i]));
        else if (!std::strcmp(argv[i], "--no-convert")) do_convert = false;
        else if (pack.empty() && argv[i][0] != '-') pack = argv[i];
        else {
            std::fprintf(stderr, "usage: %s [rankR.kimi] [--layers N] [--no-convert]\n", argv[0]);
            return 2;
        }
    }
    CK(cudaFree(nullptr));
    char tmpl[] = "/tmp/kimi_cs_test_XXXXXX";
    if (!::mkdtemp(tmpl)) { std::fprintf(stderr, "mkdtemp failed\n"); return 2; }
    const std::string tmp_dir = tmpl;
    std::printf("test_compact_expert_scales: CompactExpertScales (%u B/expert, %llu B/layer) vs full (%u B/expert)\n",
                cs::kCompactStride, (unsigned long long)cs::kCompactLayerBytes, cs::kFullStride);
    synthetic_suite(tmp_dir);
    if (!pack.empty()) real_pack_suite(pack, max_layers, do_convert, tmp_dir);
    ::rmdir(tmp_dir.c_str());
    std::printf("\n%u checks, %d failures\n%s\n", g_checks, g_fail,
                g_fail == 0 ? "[PASS] test_compact_expert_scales" : "[FAIL] test_compact_expert_scales");
    return g_fail == 0 ? 0 : 1;
}
