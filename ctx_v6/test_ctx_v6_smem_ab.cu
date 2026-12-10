// test_ctx_v6_smem_ab.cu — one-GPU A/B of compile-time kernel switches against the default build:
//   KIMI_MLA_SMEM_PITCH17 / KIMI_MLA_KEY_TILES: every absorbed MLA attention kernel, <PadLatent, Tiled> =
//          <false, false> (default) vs <true, false> (padded latent pitch, include/kimi_mla_smem.cuh) or
//          <false, true> (16-key tiles, include/kimi_mla_key_tiles.cuh): the five kernels of
//          ctx_v6/tree_mla_paged.cu and the static decode and causal prefill kernels of src/kernels_kda_mla.cu
//   KIMI_DSA_KEY_REGS / KIMI_DSA_SCORE_TREE: dsa_strided_batched_score_kernel<Batched, KeyRegs, Tree> = <true, false,
//          false> (default) vs <true, true, false> (key in registers) or <true, false, true> (reduce-scatter tree;
//          <true, true, true> is byte-checked too). The tree mode adds NaN / inf / -0 / subnormal data, data whose
//          scores change under any other summation order, and a host reference of the butterfly tree.
// The kernel sources are compiled into this binary, so every variant of each kernel runs in one process on the
// same inputs. For every serving shape the program checks that the two variants write identical bytes and
// reports the per-launch time of each (median of interleaved runs, warm and cold L2). It also checks on the
// device that expf(+-0) is exactly 1.0f and prints registers, shared memory and resident blocks per SM of every
// variant. Synthetic inputs; no model weights are needed. Exit code 0 only when every shape matches bit for bit.
//
// Usage: ./test_ctx_v6_smem_ab [runs (default 15)] [all|pitch|tiles|tiles-stride|dsa|tree (default all)]
// The layout regression exercises the tiles-enabled public launcher against the explicit original kernel.
#undef KIMI_MLA_KEY_TILES
#define KIMI_MLA_KEY_TILES 1
#include "kimi_ctx_v6.h"
#include "ctx_v6_bounds.cuh"
#include "kimi_mla_smem.cuh"
#include "kimi_mla_key_tiles.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <float.h>
#include <math.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#include "../src/kernels_kda_mla.cu"

// Each source keeps its helpers in an anonymous namespace; the outer namespaces keep the two sets apart.
namespace ab_mla {
#include "tree_mla_paged.cu"
}
namespace ab_dsa {
#include "dsa_indexer.cu"
}

namespace {

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); std::exit(2); } } while (0)

constexpr uint32_t WARMUPS = 3u;

// Variant 0 is every kernel as built by default; variant 1 is the switch under test. MLA kernels take
// <PadLatent, Tiled>: KIMI_MLA_SMEM_PITCH17 -> <true, false>, KIMI_MLA_KEY_TILES -> <false, true>.
enum class MlaSwitch { Pitch, Tiles };
MlaSwitch g_mla_switch = MlaSwitch::Pitch;

#define MLA_AB(v, KERNEL, GRID, ARGS)                                                  \
    do {                                                                               \
        if ((v) == 0) {                                                                \
            KERNEL<false, false><<<GRID, 256>>> ARGS;                                  \
        } else if (g_mla_switch == MlaSwitch::Pitch) {                                 \
            KERNEL<true, false><<<GRID, 256>>> ARGS;                                   \
        } else {                                                                       \
            KERNEL<false, true><<<GRID, 256>>> ARGS;                                   \
        }                                                                              \
    } while (0)

const char* mla_switch_label() {
    return (g_mla_switch == MlaSwitch::Pitch) ? "16-float pitch (off) vs 20-float pitch (on)"
                                              : "one key per barrier pair (off) vs 16-key tiles (on)";
}

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 1ull) {}
    uint32_t next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return uint32_t(s >> 11); }
    float uniform_signed(float a) { return (float(next() & 0xFFFFFFu) / 8388607.5f - 1.0f) * a; }
};

uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}

template <typename T>
T* dev_upload(const std::vector<T>& h) {
    T* d = nullptr;
    CK(cudaMalloc(&d, std::max<size_t>(h.size(), 1u) * sizeof(T)));
    if (!h.empty()) CK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}

void fill_bf16(std::vector<uint16_t>& v, Rng& rng, float a) {
    for (auto& x : v) x = f32_to_bf16(rng.uniform_signed(a));
}

// Evicts L2 by writing a buffer several times its size.
struct L2Flusher {
    void* buf = nullptr;
    size_t bytes = 0;
    void init() {
        int l2 = 0;
        CK(cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, 0));
        bytes = std::max<size_t>(size_t(l2) * 4u, size_t(64) << 20);
        CK(cudaMalloc(&buf, bytes));
    }
    void flush(int v) { CK(cudaMemsetAsync(buf, v & 0xFF, bytes, 0)); }
    ~L2Flusher() { if (buf) cudaFree(buf); }
};

struct Stats { float med, p25, p75; };

Stats stats_of(std::vector<float> v) {
    std::sort(v.begin(), v.end());
    auto at = [&](double q) { return v[size_t(q * double(v.size() - 1u) + 0.5)]; };
    return {at(0.5), at(0.25), at(0.75)};
}

// Times launch(variant) for variants 0 and 1 in ABBA order; returns per-variant per-launch microseconds.
template <typename Launch>
void time_ab(Launch&& launch, uint32_t runs, bool cold, L2Flusher& fl, Stats out[2]) {
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    for (uint32_t w = 0u; w < WARMUPS; w++) { launch(0); launch(1); }
    CK(cudaDeviceSynchronize());
    std::vector<float> t[2];
    for (uint32_t r = 0u; r < runs; r++) {
        for (uint32_t k = 0u; k < 2u; k++) {
            const int v = int((r & 1u) ? (1u - k) : k);
            if (cold) fl.flush(int(r * 2u + k));
            CK(cudaEventRecord(e0, 0));
            launch(v);
            CK(cudaEventRecord(e1, 0));
            CK(cudaEventSynchronize(e1));
            float ms = 0.f;
            CK(cudaEventElapsedTime(&ms, e0, e1));
            t[v].push_back(ms * 1000.f);
        }
    }
    CK(cudaGetLastError());
    out[0] = stats_of(t[0]);
    out[1] = stats_of(t[1]);
    CK(cudaEventDestroy(e0));
    CK(cudaEventDestroy(e1));
}

uint64_t count_diff_bytes(const void* a, const void* b, size_t n) {
    const uint8_t* x = static_cast<const uint8_t*>(a);
    const uint8_t* y = static_cast<const uint8_t*>(b);
    uint64_t d = 0u;
    for (size_t i = 0; i < n; i++) d += (x[i] != y[i]) ? 1u : 0u;
    return d;
}

struct Verdict { uint64_t diff_bytes = 0u; uint32_t shapes = 0u, faster = 0u; };

// go: no differing byte and the new variant's median beats the old one by more than the larger IQR of the two.
void report(const char* tag, const char* shape, uint64_t diff, const Stats warm[2], const Stats cold[2], Verdict& v) {
    auto line = [&](const char* l2, const Stats s[2]) {
        const float spread = std::max(s[0].p75 - s[0].p25, s[1].p75 - s[1].p25);
        const bool win = (s[0].med - s[1].med) > spread;
        std::printf("  %-8s %-46s %s off %8.2f us [%7.2f..%7.2f]  on %8.2f us [%7.2f..%7.2f]  delta %+6.2f%%  %s\n",
                    tag, shape, l2, s[0].med, s[0].p25, s[0].p75, s[1].med, s[1].p25, s[1].p75,
                    100.0 * (s[1].med - s[0].med) / std::max(s[0].med, 1e-3f), win ? "faster" : "not-faster");
        return win;
    };
    std::printf("  %-8s %-46s diff_bytes=%llu\n", tag, shape, (unsigned long long)diff);
    const bool w = line("warm", warm);
    const bool c = line("cold", cold);
    v.diff_bytes += diff;
    v.shapes += 2u;
    v.faster += (w ? 1u : 0u) + (c ? 1u : 0u);
}

// ---------------------------------------------------------------------------------------------------------
// Gathered MLA attention
// ---------------------------------------------------------------------------------------------------------
struct MlaSeqSpec { uint32_t rows; uint32_t count; };   // count = keys per row (incl. staged ancestors)

struct MlaCase {
    const char* name;
    uint32_t mode;                     // CTX_V6_GATH_UNIQUE_INDEXED or CTX_V6_GATH_SHARED_PLUS_STAGED
    std::vector<MlaSeqSpec> seqs;
};

struct MlaBuffers {
    std::vector<void*> owned;
    CtxV6BatchGatheredSeqDesc* d_descs = nullptr;
    uint32_t* d_rmap = nullptr;
    __nv_bfloat16 *d_q_abs = nullptr, *d_q_pe = nullptr, *d_out = nullptr;
    float *d_pacc = nullptr, *d_pml = nullptr;
    uint32_t total_rows = 0u, num_seqs = 0u, splits = 1u;
    ~MlaBuffers() { for (void* p : owned) cudaFree(p); }
};

// Unique-indexed rows: ascending slots into a union pool shared ~80 % between rows of a sequence, one invalid
// slot, then the row's staged ancestors (row r of a chain sees staged nodes 0..r).
void build_unique_slots(const MlaSeqSpec& s, uint32_t keep_k, uint32_t pool, Rng& rng,
                        std::vector<uint32_t>& slots, std::vector<uint32_t>& counts) {
    slots.assign(size_t(s.rows) * keep_k, CTX_V6_INVALID_SLOT);
    counts.assign(s.rows, 0u);
    for (uint32_t r = 0u; r < s.rows; r++) {
        const uint32_t anc = std::min(r + 1u, s.count);
        const uint32_t n_comm = s.count - anc;
        std::vector<uint32_t> pick;
        pick.reserve(n_comm);
        const uint32_t stride = std::max<uint32_t>(pool / std::max<uint32_t>(n_comm, 1u), 1u);
        for (uint32_t k = 0u; k < n_comm; k++) {
            uint32_t base = std::min(k * stride, pool - 1u);
            pick.push_back((rng.next() % 5u == 0u) ? (rng.next() % pool) : base);
        }
        std::sort(pick.begin(), pick.end());
        if (n_comm > 4u) pick[n_comm / 2u] = CTX_V6_INVALID_SLOT;
        uint32_t* row = slots.data() + size_t(r) * keep_k;
        for (uint32_t k = 0u; k < n_comm; k++) row[k] = pick[k];
        for (uint32_t a = 0u; a < anc; a++) row[n_comm + a] = CTX_V6_STAGED_BIT | a;
        counts[r] = s.count;
    }
}

void mla_setup(const MlaCase& c, Rng& rng, MlaBuffers& b) {
    const uint32_t keep_k = CTX_V6_DSA_KEEP;
    std::vector<CtxV6BatchGatheredSeqDesc> descs;
    std::vector<uint32_t> rmap;
    for (uint32_t si = 0u; si < c.seqs.size(); si++) {
        const MlaSeqSpec& s = c.seqs[si];
        CtxV6BatchGatheredSeqDesc d{};
        std::vector<uint16_t> stage(size_t(s.rows) * CTX_V6_MLA_DIM);
        fill_bf16(stage, rng, 0.25f);
        __nv_bfloat16* d_stage = reinterpret_cast<__nv_bfloat16*>(dev_upload(stage));
        b.owned.push_back(d_stage);
        uint32_t pool = 0u;
        if (c.mode == CTX_V6_GATH_UNIQUE_INDEXED) {
            pool = std::min<uint32_t>(s.rows * keep_k, keep_k + (s.rows - 1u) * (keep_k / 5u));
            std::vector<uint32_t> slots, counts;
            build_unique_slots(s, keep_k, pool, rng, slots, counts);
            uint32_t* d_slots = dev_upload(slots);
            uint32_t* d_counts = dev_upload(counts);
            b.owned.push_back(d_slots);
            b.owned.push_back(d_counts);
            d.d_topk_slots = d_slots;
            d.d_topk_counts = d_counts;
        } else {
            pool = s.count;            // shared committed prefix, causal staged rows on top
        }
        std::vector<uint16_t> kv(size_t(pool) * CTX_V6_MLA_DIM);
        fill_bf16(kv, rng, 0.25f);
        __nv_bfloat16* d_kv = reinterpret_cast<__nv_bfloat16*>(dev_upload(kv));
        b.owned.push_back(d_kv);
        d.d_kv_base = d_kv;
        d.d_stage_mla = d_stage;
        d.row_start = b.total_rows;
        d.row_count = s.rows;
        d.committed_kv_len = pool;
        d.staged_mla_count = s.rows;
        d.keep_k = keep_k;
        d.mode = c.mode;
        descs.push_back(d);
        for (uint32_t r = 0u; r < s.rows; r++) rmap.push_back(si);
        b.total_rows += s.rows;
    }
    b.num_seqs = uint32_t(descs.size());
    b.d_descs = dev_upload(descs);
    b.d_rmap = dev_upload(rmap);
    b.owned.push_back(b.d_descs);
    b.owned.push_back(b.d_rmap);
    std::vector<uint16_t> qa(size_t(b.total_rows) * 16u * 512u), qp(size_t(b.total_rows) * 16u * 64u);
    fill_bf16(qa, rng, 0.25f);
    fill_bf16(qp, rng, 0.25f);
    b.d_q_abs = reinterpret_cast<__nv_bfloat16*>(dev_upload(qa));
    b.d_q_pe = reinterpret_cast<__nv_bfloat16*>(dev_upload(qp));
    b.owned.push_back(b.d_q_abs);
    b.owned.push_back(b.d_q_pe);
    // Same split rule as ctx_v6_mla_attend_gathered_batched with the engine's CTX_V6_MAX_M-row scratch.
    b.splits = (b.total_rows <= CTX_V6_MAX_M) ? 8u : 1u;
    CK(cudaMalloc(&b.d_out, size_t(b.total_rows) * 16u * 512u * 2u));
    CK(cudaMalloc(&b.d_pacc, size_t(b.total_rows) * b.splits * 16u * 512u * 4u));
    CK(cudaMalloc(&b.d_pml, size_t(b.total_rows) * b.splits * 16u * 2u * 4u));
    b.owned.push_back(b.d_out);
    b.owned.push_back(b.d_pacc);
    b.owned.push_back(b.d_pml);
}

void mla_launch_attn(const MlaBuffers& b, int variant) {
    dim3 g(b.splits, b.total_rows);
    MLA_AB(variant, ab_mla::mla_gathered_batched_splitk_kernel, g,
           (b.d_q_abs, b.d_q_pe, b.d_descs, b.d_rmap, b.num_seqs, b.total_rows, b.d_out, b.d_pacc, b.d_pml));
}

// Full attend (kernel + split merge) into fresh buffers, returns out latent + partials as raw bytes.
std::vector<uint8_t> mla_run_bytes(const MlaBuffers& b, int variant) {
    const size_t out_n = size_t(b.total_rows) * 16u * 512u * 2u;
    const size_t acc_n = size_t(b.total_rows) * b.splits * 16u * 512u * 4u;
    const size_t ml_n = size_t(b.total_rows) * b.splits * 16u * 2u * 4u;
    CK(cudaMemset(b.d_out, 0xA5, out_n));
    CK(cudaMemset(b.d_pacc, 0xA5, acc_n));
    CK(cudaMemset(b.d_pml, 0xA5, ml_n));
    mla_launch_attn(b, variant);
    if (b.splits > 1u) {
        ab_mla::mla_splitk_merge_kernel<<<dim3(KIMI_HEADS_TP6, b.total_rows), 256, 0, 0>>>(
            b.d_pacc, b.d_pml, b.splits, b.total_rows, b.d_out);
    }
    CK(cudaDeviceSynchronize());
    CK(cudaGetLastError());
    std::vector<uint8_t> h(out_n + acc_n + ml_n);
    CK(cudaMemcpy(h.data(), b.d_out, out_n, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h.data() + out_n, b.d_pacc, acc_n, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h.data() + out_n + acc_n, b.d_pml, ml_n, cudaMemcpyDeviceToHost));
    return h;
}

void run_mla(uint32_t runs, L2Flusher& fl, Verdict& v) {
    std::printf("\n[ctx-gb] ctx_v6 mla_gathered_batched_splitk_kernel, %s\n", mla_switch_label());
    const uint32_t U = CTX_V6_GATH_UNIQUE_INDEXED, S = CTX_V6_GATH_SHARED_PLUS_STAGED;
    std::vector<MlaCase> cases = {
        {"C=1 rows=1  keys=2048 (DSA)",           U, {{1u, 2048u}}},
        {"C=1 rows=4  keys=2048 (DSA)",           U, {{4u, 2048u}}},
        {"C=1 rows=6  keys=2048 (DSA)",           U, {{6u, 2048u}}},
        {"C=1 rows=8  keys=2048 (DSA)",           U, {{8u, 2048u}}},
        {"C=1 rows=16 keys=2048 (DSA)",           U, {{16u, 2048u}}},
        {"C=1 rows=6  keys=600 (no DSA)",         U, {{6u, 600u}}},
        {"C=1 rows=6  keys=1500 (no DSA)",        U, {{6u, 1500u}}},
        {"C=4 4x4 rows keys=2048,2048,700,1500",  U, {{4u, 2048u}, {4u, 2048u}, {4u, 700u}, {4u, 1500u}}},
        {"C=8 8x2 rows mixed DSA/no-DSA",         U, {{2u, 2048u}, {2u, 300u}, {2u, 2048u}, {2u, 1100u},
                                                      {2u, 2048u}, {2u, 64u}, {2u, 2048u}, {2u, 1900u}}},
        {"prefill rows=32 shared=1024 (1 split)", S, {{32u, 1024u}}},
        {"prefill rows=64 shared=2048 (1 split)", S, {{64u, 2048u}}},
    };
    Rng rng(0x5151u);
    for (const MlaCase& c : cases) {
        MlaBuffers b;
        mla_setup(c, rng, b);
        const std::vector<uint8_t> h0 = mla_run_bytes(b, 0);
        const std::vector<uint8_t> h1 = mla_run_bytes(b, 1);
        const uint64_t diff = count_diff_bytes(h0.data(), h1.data(), h0.size());
        Stats warm[2], cold[2];
        auto launch = [&](int var) { mla_launch_attn(b, var); };
        time_ab(launch, runs, false, fl, warm);
        time_ab(launch, runs, true, fl, cold);
        report("ctx-gb", c.name, diff, warm, cold, v);
    }
}

// ---------------------------------------------------------------------------------------------------------
// Strided DSA scorer (one rank of a 6-way sharded pool)
// ---------------------------------------------------------------------------------------------------------
constexpr uint32_t DSA_WORLD = 6u, DSA_RANK = 0u, DSA_LAYERS = 24u;
constexpr uint64_t DSA_PAGE_ELEMS = uint64_t(CTX_V6_PAGE_TOKENS) * CTX_V6_DSA_DIM;

// kv_len values put the partial last page on rank 0; hole = one owned page without a physical page.
// fill: DSA_FILL_RANDOM, DSA_FILL_ADVERSARIAL (NaN / inf / -0 / subnormal keys and queries) or
// DSA_FILL_CANCEL (8-dim partials of mixed sign and magnitudes up to 2^20, so the summation tree matters).
enum : uint32_t { DSA_FILL_RANDOM = 0u, DSA_FILL_ADVERSARIAL = 1u, DSA_FILL_CANCEL = 2u };
struct DsaSeqSpec { uint32_t rows; uint32_t kv_len; uint32_t need_dsa; bool tree; bool hole; uint32_t fill = 0u; };

struct DsaCase { const char* name; std::vector<DsaSeqSpec> seqs; };

struct DsaBuffers {
    std::vector<void*> owned;
    // Host copies for the reference scores.
    std::vector<uint16_t> h_slab, h_q, h_w;
    std::vector<std::vector<uint32_t>> h_lpt, h_own, h_mask, h_depth;
    std::vector<std::vector<uint16_t>> h_stage;
    std::vector<CtxV6BatchDsaSeqDesc> h_descs;
    __nv_bfloat16 *d_slab = nullptr, *d_q = nullptr, *d_w = nullptr;
    CtxV6BatchDsaSeqDesc* d_descs = nullptr;
    uint32_t* d_rmap = nullptr;
    float* d_sc = nullptr;
    uint32_t *d_pos = nullptr, *d_sl = nullptr;
    uint32_t total_rows = 0u, num_seqs = 0u, max_blks = 0u, max_keys_cap = 0u, n_phys = 0u;
    ~DsaBuffers() { for (void* p : owned) cudaFree(p); }
};

// One 128-dim BF16 key or query head. Adversarial: 1 in 16 vectors holds a NaN with a payload, 1 in 16 an
// infinity, 1 in 8 is mostly -0 and subnormals. Cancel: dim 8j is +-2^e (e in 4..20; +-1 for queries), the
// other 7 dims of the chunk are small.
void fill_dsa_vec(uint16_t* v, Rng& rng, uint32_t fill, bool query) {
    for (uint32_t d = 0u; d < CTX_V6_DSA_DIM; d++) v[d] = f32_to_bf16(rng.uniform_signed(0.25f));
    if (fill == DSA_FILL_ADVERSARIAL) {
        const uint32_t kind = rng.next() % 16u;
        const uint32_t at = rng.next() % CTX_V6_DSA_DIM;
        if (kind == 0u) v[at] = uint16_t(0x7FC0u | (rng.next() & 0x3Fu));
        if (kind == 1u) v[at] = (rng.next() & 1u) ? 0x7F80u : 0xFF80u;
        if (kind >= 2u && kind < 4u) {
            for (uint32_t d = 0u; d < CTX_V6_DSA_DIM; d++) {
                const uint32_t r = rng.next() % 4u;
                if (r == 0u) v[d] = 0x8000u;
                else if (r != 3u) v[d] = uint16_t(((rng.next() & 1u) << 15) | (1u + rng.next() % 0x7Fu));
            }
        }
    } else if (fill == DSA_FILL_CANCEL) {
        for (uint32_t j = 0u; j < CTX_V6_DSA_DIM / 8u; j++) {
            const float sign = (rng.next() & 1u) ? -1.0f : 1.0f;
            const float mag = query ? 1.0f : float(1u << (4u + rng.next() % 17u));
            v[8u * j] = f32_to_bf16(sign * mag);
        }
    }
}

void dsa_setup(const DsaCase& c, Rng& rng, DsaBuffers& b) {
    std::vector<CtxV6BatchDsaSeqDesc> descs;
    std::vector<uint32_t> rmap;
    std::vector<std::vector<uint32_t>> lpts, owns;
    for (const DsaSeqSpec& s : c.seqs) {
        const uint32_t n_lp = (s.kv_len + CTX_V6_PAGE_TOKENS - 1u) / CTX_V6_PAGE_TOKENS;
        std::vector<uint32_t> lpt(std::max(n_lp, 1u), CTX_V6_INVALID_SLOT), own;
        for (uint32_t lp = DSA_RANK; lp < n_lp; lp += DSA_WORLD) own.push_back(lp);
        lpts.push_back(lpt);
        owns.push_back(own);
        b.n_phys += uint32_t(own.size());
    }
    // Owned pages land on a shuffled set of physical pages (one slab shared by all sequences).
    std::vector<uint32_t> perm(std::max(b.n_phys, 1u));
    for (uint32_t i = 0u; i < perm.size(); i++) perm[i] = i;
    for (uint32_t i = uint32_t(perm.size()); i > 1u; i--) std::swap(perm[i - 1u], perm[rng.next() % i]);
    const uint64_t stride = uint64_t(DSA_LAYERS) * DSA_PAGE_ELEMS;
    std::vector<uint16_t> slab(size_t(std::max(b.n_phys, 1u)) * stride, 0u);
    uint32_t next_phys = 0u;
    for (size_t si = 0; si < c.seqs.size(); si++) {
        for (uint32_t lp : owns[si]) {
            const uint32_t phys = perm[next_phys++];
            const bool hole = c.seqs[si].hole && owns[si].size() > 2u && lp == owns[si][1];
            lpts[si][lp] = hole ? CTX_V6_INVALID_SLOT : phys;
            uint16_t* page = slab.data() + uint64_t(phys) * stride + DSA_PAGE_ELEMS;   // layer 1 of the slab
            for (uint32_t k = 0u; k < CTX_V6_PAGE_TOKENS; k++) {
                fill_dsa_vec(page + uint64_t(k) * CTX_V6_DSA_DIM, rng, c.seqs[si].fill, false);
            }
        }
    }
    b.d_slab = reinterpret_cast<__nv_bfloat16*>(dev_upload(slab));
    b.owned.push_back(b.d_slab);
    for (size_t si = 0; si < c.seqs.size(); si++) {
        const DsaSeqSpec& s = c.seqs[si];
        std::vector<uint16_t> st(size_t(s.rows) * CTX_V6_DSA_DIM);
        for (uint32_t r = 0u; r < s.rows; r++) fill_dsa_vec(st.data() + size_t(r) * CTX_V6_DSA_DIM, rng, s.fill, false);
        std::vector<uint32_t> mask(s.rows), depth(s.rows);
        for (uint32_t r = 0u; r < s.rows; r++) {
            // Tree: node r hangs under node (r - 1) / 2; its mask holds itself and every ancestor.
            uint32_t m = 0u, d = 0u;
            for (uint32_t n = r;; n = (n - 1u) / 2u, d++) { m |= 1u << n; if (n == 0u) break; }
            mask[r] = m;
            depth[r] = d;
        }
        CtxV6BatchDsaSeqDesc d{};
        uint32_t* d_lpt = dev_upload(lpts[si]);
        uint32_t* d_own = dev_upload(owns[si]);
        __nv_bfloat16* d_st = reinterpret_cast<__nv_bfloat16*>(dev_upload(st));
        b.owned.insert(b.owned.end(), {d_lpt, d_own, d_st});
        d.d_local_page_table = d_lpt;
        d.d_owned_logical_pages = d_own;
        d.d_stage_dsa = d_st;
        if (s.tree) {
            uint32_t* d_mask = dev_upload(mask);
            uint32_t* d_dep = dev_upload(depth);
            b.owned.insert(b.owned.end(), {d_mask, d_dep});
            d.d_ancestor_mask = d_mask;
            d.d_node_depths = d_dep;
        }
        d.row_start = b.total_rows;
        d.row_count = s.rows;
        d.max_logical_pages = uint32_t(lpts[si].size());
        d.num_owned_pages = uint32_t(owns[si].size());
        d.committed_kv_len = s.kv_len;
        d.staged_count = s.rows;
        d.include_staged = 1u;
        d.need_dsa = s.need_dsa;
        descs.push_back(d);
        b.h_stage.push_back(st);
        b.h_mask.push_back(s.tree ? mask : std::vector<uint32_t>{});
        b.h_depth.push_back(s.tree ? depth : std::vector<uint32_t>{});
        const uint32_t blks = d.num_owned_pages + (s.rows + CTX_V6_PAGE_TOKENS - 1u) / CTX_V6_PAGE_TOKENS;
        if (s.need_dsa) b.max_blks = std::max(b.max_blks, blks);
        for (uint32_t r = 0u; r < s.rows; r++) rmap.push_back(uint32_t(si));
        b.total_rows += s.rows;
    }
    b.num_seqs = uint32_t(descs.size());
    b.max_keys_cap = b.max_blks * CTX_V6_PAGE_TOKENS;
    b.d_descs = dev_upload(descs);
    b.d_rmap = dev_upload(rmap);
    std::vector<uint16_t> q(size_t(b.total_rows) * CTX_V6_DSA_HEADS * CTX_V6_DSA_DIM), w(size_t(b.total_rows) * CTX_V6_DSA_HEADS);
    for (size_t si = 0, r0 = 0; si < c.seqs.size(); r0 += c.seqs[si].rows, si++) {
        for (uint32_t h = 0u; h < c.seqs[si].rows * CTX_V6_DSA_HEADS; h++) {
            fill_dsa_vec(q.data() + (r0 * CTX_V6_DSA_HEADS + h) * CTX_V6_DSA_DIM, rng, c.seqs[si].fill, true);
        }
    }
    fill_bf16(w, rng, 0.5f);
    b.d_q = reinterpret_cast<__nv_bfloat16*>(dev_upload(q));
    b.d_w = reinterpret_cast<__nv_bfloat16*>(dev_upload(w));
    b.h_slab = std::move(slab);
    b.h_q = std::move(q);
    b.h_w = std::move(w);
    b.h_lpt = lpts;
    b.h_own = owns;
    b.h_descs = descs;
    const size_t n = size_t(b.total_rows) * b.max_keys_cap;
    CK(cudaMalloc(&b.d_sc, n * 4u));
    CK(cudaMalloc(&b.d_pos, n * 4u));
    CK(cudaMalloc(&b.d_sl, n * 4u));
    b.owned.insert(b.owned.end(), {b.d_descs, b.d_rmap, b.d_q, b.d_w, b.d_sc, b.d_pos, b.d_sl});
}

// Scorer variants <Batched, KeyRegs, Tree>: 0 = default <true, false, false>; 1 = the switch under test
// (KEY_REGS <true, true, false>, TREE <true, false, true>); 2 = both <true, true, true>.
enum class DsaSwitch { KeyRegs, Tree };
DsaSwitch g_dsa_switch = DsaSwitch::KeyRegs;

void dsa_launch(const DsaBuffers& b, int variant) {
    CtxV6BatchDsaSeqDesc wave{};
    dim3 g(b.max_blks, b.total_rows);
    const __nv_bfloat16* base = b.d_slab + DSA_PAGE_ELEMS;
    const uint64_t stride = uint64_t(DSA_LAYERS) * DSA_PAGE_ELEMS;
#define DSA_LAUNCH(KR, TR)                                                                                   \
    ab_dsa::dsa_strided_batched_score_kernel<true, KR, TR><<<g, 256, 0, 0>>>(                                \
        base, stride, b.n_phys, b.d_descs, b.d_rmap, b.num_seqs, wave, b.d_q, b.d_w, nullptr, b.total_rows,  \
        b.max_keys_cap, b.d_sc, b.d_pos, b.d_sl)
    if (variant == 0) DSA_LAUNCH(false, false);
    else if (variant == 2) DSA_LAUNCH(true, true);
    else if (g_dsa_switch == DsaSwitch::KeyRegs) DSA_LAUNCH(true, false);
    else DSA_LAUNCH(false, true);
#undef DSA_LAUNCH
}

std::vector<uint8_t> dsa_run_bytes(const DsaBuffers& b, int variant) {
    const size_t n = size_t(b.total_rows) * b.max_keys_cap * 4u;
    CK(cudaMemset(b.d_sc, 0xA5, n));
    CK(cudaMemset(b.d_pos, 0xA5, n));
    CK(cudaMemset(b.d_sl, 0xA5, n));
    dsa_launch(b, variant);
    CK(cudaDeviceSynchronize());
    CK(cudaGetLastError());
    std::vector<uint8_t> h(3u * n);
    CK(cudaMemcpy(h.data(), b.d_sc, n, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h.data() + n, b.d_pos, n, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h.data() + 2u * n, b.d_sl, n, cudaMemcpyDeviceToHost));
    return h;
}

float bf(uint16_t v) {
    const uint32_t u = uint32_t(v) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// Host score of one key for one row: per head the 16 partials (1 multiply + 7 fmaf over dims 8j..8j+7), summed
// by the half-warp butterfly tree (tree = true) or left to right (tree = false), then sum_h fmaf(max(dot, 0), w).
float host_dsa_score(const uint16_t* q, const uint16_t* w, const uint16_t* key, bool tree) {
    float total = 0.0f;
    for (uint32_t h = 0u; h < CTX_V6_DSA_HEADS; h++) {
        const uint16_t* qh = q + size_t(h) * CTX_V6_DSA_DIM;
        float p[16];
        for (uint32_t j = 0u; j < 16u; j++) {
            float dot = bf(qh[8u * j]) * bf(key[8u * j]);
            for (uint32_t i = 1u; i < 8u; i++) dot = std::fmaf(bf(qh[8u * j + i]), bf(key[8u * j + i]), dot);
            p[j] = dot;
        }
        float sum;
        if (tree) {
            sum = (((p[0] + p[8]) + (p[4] + p[12])) + ((p[2] + p[10]) + (p[6] + p[14]))) +
                  (((p[1] + p[9]) + (p[5] + p[13])) + ((p[3] + p[11]) + (p[7] + p[15])));
        } else {
            sum = p[0];
            for (uint32_t j = 1u; j < 16u; j++) sum = sum + p[j];
        }
        total = std::fmaf(std::fmax(sum, 0.0f), bf(w[h]), total);
    }
    return total;
}

bool same_float(float a, float b) {
    uint32_t x, y;
    std::memcpy(&x, &a, 4);
    std::memcpy(&y, &b, 4);
    return (x == y) || (std::isnan(a) && std::isnan(b));
}

struct RefCheck { uint64_t keys = 0u, mismatches = 0u, tree_sensitive = 0u; };

// Compares the device scores of every live key with host_dsa_score(tree) and counts the keys whose score would
// change if the 16 partials were summed left to right.
RefCheck dsa_reference_check(const DsaBuffers& b, const std::vector<uint8_t>& dev) {
    RefCheck rc;
    const float* dev_scores = reinterpret_cast<const float*>(dev.data());
    const uint64_t stride = uint64_t(DSA_LAYERS) * DSA_PAGE_ELEMS;
    for (size_t si = 0; si < b.h_descs.size(); si++) {
        const CtxV6BatchDsaSeqDesc& d = b.h_descs[si];
        if (!d.need_dsa) continue;
        for (uint32_t r = 0u; r < d.row_count; r++) {
            const uint32_t row = d.row_start + r;
            const uint16_t* q = b.h_q.data() + size_t(row) * CTX_V6_DSA_HEADS * CTX_V6_DSA_DIM;
            const uint16_t* w = b.h_w.data() + size_t(row) * CTX_V6_DSA_HEADS;
            auto check = [&](const uint16_t* key, uint32_t key_idx) {
                if (key_idx >= b.max_keys_cap) return;
                const float ref = host_dsa_score(q, w, key, true);
                rc.keys++;
                if (!same_float(ref, dev_scores[size_t(row) * b.max_keys_cap + key_idx])) rc.mismatches++;
                if (!same_float(ref, host_dsa_score(q, w, key, false))) rc.tree_sensitive++;
            };
            for (uint32_t blk = 0u; blk < d.num_owned_pages; blk++) {
                const uint32_t lp = b.h_own[si][blk];
                const uint32_t phys = b.h_lpt[si][lp];
                if (phys == CTX_V6_INVALID_SLOT) continue;
                const uint32_t page_start = lp * CTX_V6_PAGE_TOKENS;
                for (uint32_t k = 0u; k < CTX_V6_PAGE_TOKENS && page_start + k < d.committed_kv_len; k++) {
                    check(b.h_slab.data() + uint64_t(phys) * stride + DSA_PAGE_ELEMS + uint64_t(k) * CTX_V6_DSA_DIM,
                          blk * CTX_V6_PAGE_TOKENS + k);
                }
            }
            for (uint32_t k = 0u; k < d.staged_count; k++) {
                const bool ok = b.h_mask[si].empty() ? (k <= r) : (k < 32u && ((b.h_mask[si][r] >> k) & 1u));
                if (ok) check(b.h_stage[si].data() + size_t(k) * CTX_V6_DSA_DIM, d.num_owned_pages * CTX_V6_PAGE_TOKENS + k);
            }
        }
    }
    return rc;
}

void run_dsa(uint32_t runs, L2Flusher& fl, Verdict& v) {
    const bool tree = (g_dsa_switch == DsaSwitch::Tree);
    std::printf("\n[dsa] strided DSA scorer, rank %u of %u, %s\n", DSA_RANK, DSA_WORLD,
                tree ? "16-lane butterfly (off) vs reduce-scatter tree, 64 keys per step (on); "
                       "KEY_REGS + TREE checked against off too"
                     : "shared key tile (off) vs key in registers (on)");
    std::vector<DsaCase> cases = {
        {"C=1 rows=1  kv=4700 causal",                 {{1u, 4700u, 1u, false, false}}},
        {"C=1 rows=6  kv=4700 tree",                   {{6u, 4700u, 1u, true, false}}},
        {"C=1 rows=6  kv=32333 tree",                  {{6u, 32333u, 1u, true, false}}},
        {"C=1 rows=6  kv=130700 tree",                 {{6u, 130700u, 1u, true, false}}},
        {"C=1 rows=16 kv=130700 tree",                 {{16u, 130700u, 1u, true, false}}},
        {"C=1 rows=4  kv=64600 causal, page hole",     {{4u, 64600u, 1u, false, true}}},
        {"C=4 4x4 kv=32333,2000,64600,1500 DSA/no-DSA", {{4u, 32333u, 1u, true, true}, {4u, 2000u, 0u, true, false},
                                                        {4u, 64600u, 1u, true, false}, {4u, 1500u, 0u, false, false}}},
    };
    if (tree) {
        cases.push_back({"C=1 rows=6  kv=4700 tree, adversarial",   {{6u, 4700u, 1u, true, false, DSA_FILL_ADVERSARIAL}}});
        cases.push_back({"C=1 rows=6  kv=4700 causal, cancellation", {{6u, 4700u, 1u, false, false, DSA_FILL_CANCEL}}});
        cases.push_back({"C=2 rows=3+3 kv=3100,4700 mixed fills",     {{3u, 3100u, 1u, true, true, DSA_FILL_CANCEL},
                                                                      {3u, 4700u, 1u, false, false, DSA_FILL_ADVERSARIAL}}});
    }
    RefCheck total_ref;
    Rng rng(0xD5A1u);
    for (const DsaCase& c : cases) {
        DsaBuffers b;
        dsa_setup(c, rng, b);
        const std::vector<uint8_t> h0 = dsa_run_bytes(b, 0);
        const std::vector<uint8_t> h1 = dsa_run_bytes(b, 1);
        uint64_t diff = count_diff_bytes(h0.data(), h1.data(), h0.size());
        if (tree) {
            const std::vector<uint8_t> h2 = dsa_run_bytes(b, 2);
            diff += count_diff_bytes(h0.data(), h2.data(), h0.size());
            if (b.total_rows <= 6u && b.max_blks <= 8u) {
                const RefCheck rc = dsa_reference_check(b, h0);
                std::printf("  dsa      %-46s host tree reference: %llu keys, %llu mismatches; %llu keys change if "
                            "summed left to right\n", c.name, (unsigned long long)rc.keys,
                            (unsigned long long)rc.mismatches, (unsigned long long)rc.tree_sensitive);
                total_ref.keys += rc.keys;
                total_ref.mismatches += rc.mismatches;
                total_ref.tree_sensitive += rc.tree_sensitive;
                diff += rc.mismatches;
            }
        }
        Stats warm[2], cold[2];
        auto launch = [&](int var) { dsa_launch(b, var); };
        time_ab(launch, runs, false, fl, warm);
        time_ab(launch, runs, true, fl, cold);
        report("dsa", c.name, diff, warm, cold, v);
    }
    if (tree) {
        std::printf("  dsa      host tree reference total: %llu keys, %llu mismatches, %llu tree-sensitive keys%s\n",
                    (unsigned long long)total_ref.keys, (unsigned long long)total_ref.mismatches,
                    (unsigned long long)total_ref.tree_sensitive,
                    total_ref.tree_sensitive == 0u ? " (INSENSITIVE DATA: counted as a failure)" : "");
        if (total_ref.tree_sensitive == 0u) v.diff_bytes += 1u;
    }
}

// ---------------------------------------------------------------------------------------------------------
// The other absorbed MLA attention kernels: same latent staging, other key sources
// ---------------------------------------------------------------------------------------------------------
struct DevArena {
    std::vector<void*> ptrs;
    template <typename T>
    T* up(const std::vector<T>& h) { T* d = dev_upload(h); ptrs.push_back(d); return d; }
    template <typename T>
    T* alloc(size_t n) {
        T* d = nullptr;
        CK(cudaMalloc(&d, std::max<size_t>(n, 1u) * sizeof(T)));
        ptrs.push_back(d);
        return d;
    }
    __nv_bfloat16* bf16(size_t n, Rng& rng, float a) {
        std::vector<uint16_t> h(n);
        fill_bf16(h, rng, a);
        return reinterpret_cast<__nv_bfloat16*>(up(h));
    }
    ~DevArena() { for (void* p : ptrs) cudaFree(p); }
};

struct AbCase {
    std::string name;
    std::function<void(int)> timed;               // attention launch(es) of one variant
    std::function<void(int)> full;                // complete attend of one variant (attention + split merge)
    std::vector<std::pair<void*, size_t>> outs;   // every buffer the attend writes
};

void run_ab_case(const char* tag, const AbCase& c, uint32_t runs, L2Flusher& fl, Verdict& v) {
    std::vector<uint8_t> h[2];
    for (int var = 0; var < 2; var++) {
        for (const auto& o : c.outs) CK(cudaMemset(o.first, 0xA5, o.second));
        c.full(var);
        CK(cudaDeviceSynchronize());
        CK(cudaGetLastError());
        for (const auto& o : c.outs) {
            const size_t off = h[var].size();
            h[var].resize(off + o.second);
            CK(cudaMemcpy(h[var].data() + off, o.first, o.second, cudaMemcpyDeviceToHost));
        }
    }
    const uint64_t diff = count_diff_bytes(h[0].data(), h[1].data(), h[0].size());
    Stats warm[2], cold[2];
    time_ab(c.timed, runs, false, fl, warm);
    time_ab(c.timed, runs, true, fl, cold);
    report(tag, c.name.c_str(), diff, warm, cold, v);
}

// Tree node r hangs under node (r - 1) / 2; its mask holds itself and every ancestor.
std::vector<uint32_t> tree_masks(uint32_t rows) {
    std::vector<uint32_t> m(rows, 0u);
    for (uint32_t r = 0u; r < rows; r++) {
        for (uint32_t n = r;; n = (n - 1u) / 2u) { m[r] |= 1u << n; if (n == 0u) break; }
    }
    return m;
}

struct RowsIn {
    __nv_bfloat16 *q_abs = nullptr, *q_pe = nullptr, *stage = nullptr;
    uint32_t* d_mask = nullptr;   // nullptr = causal staged rows
    std::vector<uint32_t> mask;
};

RowsIn make_rows(DevArena& a, Rng& rng, uint32_t rows, bool tree) {
    RowsIn r;
    r.q_abs = a.bf16(size_t(rows) * 16u * 512u, rng, 0.25f);
    r.q_pe = a.bf16(size_t(rows) * 16u * 64u, rng, 0.25f);
    r.stage = a.bf16(size_t(std::max(rows, CTX_V6_MAX_TREE_M)) * CTX_V6_MLA_DIM, rng, 0.25f);
    if (tree) {
        r.mask = tree_masks(rows);
        r.d_mask = a.up(r.mask);
    }
    return r;
}

// Logical top-k slots per row: ascending committed positions spread over the context with jitter, one invalid
// slot, then the row's staged ancestors (tree mask, or causal 0..r).
uint32_t* make_topk_slots(DevArena& a, Rng& rng, uint32_t rows, uint32_t keep_k, uint32_t kv_len,
                          const std::vector<uint32_t>& mask, uint32_t** d_counts) {
    std::vector<uint32_t> slots(size_t(rows) * keep_k, CTX_V6_INVALID_SLOT), counts(rows, keep_k);
    for (uint32_t r = 0u; r < rows; r++) {
        std::vector<uint32_t> anc;
        for (uint32_t j = 0u; j < rows && j < 32u; j++) {
            if (mask.empty() ? (j <= r) : (((mask[r] >> j) & 1u) != 0u)) anc.push_back(j);
        }
        const uint32_t n_comm = keep_k - uint32_t(anc.size());
        std::vector<uint32_t> pos(n_comm);
        for (uint32_t k = 0u; k < n_comm; k++) {
            const uint64_t base = uint64_t(k) * kv_len / n_comm;
            pos[k] = uint32_t(std::min<uint64_t>(base + rng.next() % 4u, kv_len - 1u));
        }
        std::sort(pos.begin(), pos.end());
        pos[n_comm / 2u] = CTX_V6_INVALID_SLOT;
        uint32_t* row = slots.data() + size_t(r) * keep_k;
        for (uint32_t k = 0u; k < n_comm; k++) row[k] = pos[k];
        for (size_t j = 0; j < anc.size(); j++) row[n_comm + j] = CTX_V6_STAGED_BIT | anc[j];
    }
    *d_counts = a.up(counts);
    return a.up(slots);
}

// Committed KV pages of several sequences in one slab of physical pages (2 layers per page slot, layer 1 used),
// page tables over shuffled physical pages; with world > 1 only the pages of `rank` exist locally.
constexpr uint64_t MLA_PAGE_ELEMS = uint64_t(CTX_V6_PAGE_TOKENS) * CTX_V6_MLA_DIM;
constexpr uint64_t MLA_SLAB_STRIDE = 2u * MLA_PAGE_ELEMS;

// Capture the actual launch so byte equality alone cannot mask selecting the wrong specialization.
bool test_tiles_stride() {
    DevArena a;
    Rng rng(121);
    RowsIn r = make_rows(a, rng, 1, false);
    constexpr size_t n_out = KIMI_HEADS_TP6 * KIMI_KV_LATENT;
    auto* out = a.alloc<__nv_bfloat16>(n_out);
    auto* base = a.bf16(2 * MLA_PAGE_ELEMS + 4, rng, 0.25f);
    CtxV6LayerPool pool{};
    pool.cfg.world_size = 1;
    pool.d_page_table = a.up(std::vector<uint32_t>{0, 1});
    pool.max_logical_pages = 2;
    pool.committed_kv_len = CTX_V6_PAGE_TOKENS + 1;
    pool.staged_mla_count = 1;
    cudaStream_t st;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    bool ok = true;
    struct Layout { uint32_t base_offset, page_padding, stage_offset; };
    for (Layout layout : {Layout{0, 2, 0}, Layout{2, 0, 0}, Layout{0, 0, 2}, Layout{0, 0, 0}}) {
        pool.d_mla_pages = base + layout.base_offset;
        pool.mla_page_stride_elems = MLA_PAGE_ELEMS + layout.page_padding;
        pool.d_stage_mla = r.stage + layout.stage_offset;
        std::vector<uint16_t> bytes[2];
        void* kernels[2]{};
        for (int v = 0; v < 2; ++v) {
            CK(cudaMemsetAsync(out, v ? 0xA5 : 0x5A, n_out * sizeof(*out), st));
            CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
            if (v == 0) {
                ab_mla::mla_tree_paged_splitk_kernel<KIMI_MLA_LAT_PAD, false><<<1, 256, 0, st>>>(
                    r.q_abs, r.q_pe, pool.d_mla_pages, pool.mla_page_stride_elems, pool.d_page_table, 2,
                    pool.d_stage_mla, 1, pool.committed_kv_len, nullptr, nullptr, nullptr, 0, 1, out, nullptr, nullptr);
            } else if (ab_mla::ctx_v6_tree_mla_attend(&pool, nullptr, r.q_abs, r.q_pe, nullptr, nullptr, nullptr,
                                                       0, 1, out, st) != KIMI_FAST_OK) {
                std::fprintf(stderr, "paged MLA launch failed\n");
                std::exit(2);
            }
            cudaGraph_t graph;
            CK(cudaStreamEndCapture(st, &graph));
            cudaGraphNode_t node;
            size_t count = 0;
            CK(cudaGraphGetNodes(graph, nullptr, &count));
            if (count != 1) { std::fprintf(stderr, "expected one attention launch\n"); std::exit(2); }
            CK(cudaGraphGetNodes(graph, &node, &count));
            cudaKernelNodeParams params{};
            CK(cudaGraphKernelNodeGetParams(node, &params));
            kernels[v] = params.func;
            cudaGraphExec_t exec;
            CK(cudaGraphInstantiate(&exec, graph, 0));
            CK(cudaGraphLaunch(exec, st));
            bytes[v].resize(n_out);
            CK(cudaStreamSynchronize(st));
            CK(cudaMemcpy(bytes[v].data(), out, n_out * sizeof(*out), cudaMemcpyDeviceToHost));
            CK(cudaGraphExecDestroy(exec));
            CK(cudaGraphDestroy(graph));
        }
        const bool tiled = kernels[0] != kernels[1];
        const bool expect_tiled = !layout.base_offset && !layout.page_padding && !layout.stage_offset;
        const bool match = bytes[0] == bytes[1];
        std::printf("tiles-stride base+%u stride=%llu stage+%u: %s, bytes %s\n", layout.base_offset,
                    (unsigned long long)pool.mla_page_stride_elems, layout.stage_offset,
                    tiled ? "tiled" : "original", match ? "match" : "differ");
        ok &= (tiled == expect_tiled && match);
    }
    CK(cudaStreamDestroy(st));
    return ok;
}

struct PagedSeq { uint32_t* d_lpt = nullptr; uint32_t n_lp = 0u; uint32_t* d_own = nullptr; uint32_t n_own = 0u; };

struct PagedSlab {
    const __nv_bfloat16* base = nullptr;
    uint32_t n_phys = 0u;
    std::vector<PagedSeq> seqs;
};

PagedSlab make_slab(DevArena& a, Rng& rng, const std::vector<uint32_t>& kv_lens, uint32_t world, uint32_t rank) {
    PagedSlab s;
    std::vector<std::vector<uint32_t>> lpts, owns;
    for (uint32_t kv : kv_lens) {
        const uint32_t n_lp = (kv + CTX_V6_PAGE_TOKENS - 1u) / CTX_V6_PAGE_TOKENS;
        std::vector<uint32_t> own;
        for (uint32_t lp = rank; lp < n_lp; lp += world) own.push_back(lp);
        lpts.emplace_back(std::max(n_lp, 1u), CTX_V6_INVALID_SLOT);
        owns.push_back(own);
        s.n_phys += uint32_t(own.size());
    }
    std::vector<uint32_t> perm(std::max(s.n_phys, 1u));
    for (uint32_t i = 0u; i < perm.size(); i++) perm[i] = i;
    for (uint32_t i = uint32_t(perm.size()); i > 1u; i--) std::swap(perm[i - 1u], perm[rng.next() % i]);
    std::vector<uint16_t> slab(size_t(std::max(s.n_phys, 1u)) * MLA_SLAB_STRIDE, 0u);
    uint32_t next = 0u;
    for (size_t si = 0; si < kv_lens.size(); si++) {
        for (uint32_t lp : owns[si]) {
            const uint32_t phys = perm[next++];
            lpts[si][lp] = phys;
            uint16_t* page = slab.data() + uint64_t(phys) * MLA_SLAB_STRIDE + MLA_PAGE_ELEMS;
            for (uint64_t i = 0; i < MLA_PAGE_ELEMS; i++) page[i] = f32_to_bf16(rng.uniform_signed(0.25f));
        }
        PagedSeq q;
        q.d_lpt = a.up(lpts[si]);
        q.n_lp = uint32_t(lpts[si].size());
        q.d_own = a.up(owns[si]);
        q.n_own = uint32_t(owns[si].size());
        s.seqs.push_back(q);
    }
    s.base = reinterpret_cast<const __nv_bfloat16*>(a.up(slab)) + MLA_PAGE_ELEMS;
    return s;
}

struct SplitOut {
    __nv_bfloat16* out = nullptr;
    float *pacc = nullptr, *pml = nullptr;
    std::vector<std::pair<void*, size_t>> outs;
};

SplitOut make_split_out(DevArena& a, uint32_t rows, uint32_t splits) {
    SplitOut o;
    const size_t n_out = size_t(rows) * 16u * 512u, n_acc = size_t(rows) * splits * 16u * 512u;
    const size_t n_ml = size_t(rows) * splits * 16u * 2u;
    o.out = a.alloc<__nv_bfloat16>(n_out);
    o.pacc = a.alloc<float>(n_acc);
    o.pml = a.alloc<float>(n_ml);
    o.outs = {{o.out, n_out * 2u}, {o.pacc, n_acc * 4u}, {o.pml, n_ml * 4u}};
    return o;
}

// src/kernels_kda_mla.cu kimi_mla_shared_kv_splitk_kernel: static C=1 decode (kv_len + rows <= 2048), contiguous
// committed KV plus node-staged rows, 8 splits as launch_mla_dsa_decode uses with the 2048-entry KV capacity.
// One latent value of key kv_len / 2 (or of row 0's middle key) set to a BF16 NaN with a payload.
constexpr uint16_t BF16_NAN_PAYLOAD = 0x7FA1u;

AbCase case_src_decode(DevArena& a, Rng& rng, uint32_t rows, uint32_t kv_len, bool staged, bool nan_key = false) {
    RowsIn r = make_rows(a, rng, rows, false);
    std::vector<uint16_t> h_kv(size_t(kv_len) * CTX_V6_MLA_DIM);
    fill_bf16(h_kv, rng, 0.25f);
    if (nan_key) h_kv[size_t(kv_len / 2u) * CTX_V6_MLA_DIM + 37u] = BF16_NAN_PAYLOAD;
    const __nv_bfloat16* kv = reinterpret_cast<const __nv_bfloat16*>(a.up(h_kv));
    const __nv_bfloat16* tree = staged ? r.stage : nullptr;
    const uint32_t splits = 8u;
    SplitOut o = make_split_out(a, rows, splits);
    AbCase c;
    c.name = "rows=" + std::to_string(rows) + " kv=" + std::to_string(kv_len) + (staged ? " staged" : "") +
             (nan_key ? " NaN key" : "");
    c.timed = [=](int v) {
        MLA_AB(v, kimi::kimi_mla_shared_kv_splitk_kernel, dim3(splits, rows),
               (r.q_abs, r.q_pe, kv, nullptr, kv_len, KIMI_IDX_KEEP, o.out, o.pacc, o.pml, nullptr, rows, tree));
    };
    auto timed = c.timed;
    c.full = [=](int v) {
        timed(v);
        kimi::kimi_mla_splitk_merge_kernel<<<dim3(KIMI_HEADS_TP6, rows), 256>>>(o.pacc, o.pml, splits, o.out, nullptr, rows);
    };
    c.outs = o.outs;
    return c;
}

// src/kernels_kda_mla.cu kimi_mla_prefill_causal_kernel: prefill chunk with start_pos + rows <= 2048.
AbCase case_src_prefill(DevArena& a, Rng& rng, uint32_t start_pos, uint32_t rows) {
    RowsIn r = make_rows(a, rng, rows, false);
    const __nv_bfloat16* kv = a.bf16(size_t(start_pos + rows) * CTX_V6_MLA_DIM, rng, 0.25f);
    __nv_bfloat16* out = a.alloc<__nv_bfloat16>(size_t(rows) * 16u * 512u);
    AbCase c;
    c.name = "start=" + std::to_string(start_pos) + " rows=" + std::to_string(rows);
    c.timed = [=](int v) {
        MLA_AB(v, kimi::kimi_mla_prefill_causal_kernel, rows,
               (r.q_abs, r.q_pe, kv, start_pos, rows, out));
    };
    c.full = c.timed;
    c.outs = {{out, size_t(rows) * 16u * 512u * 2u}};
    return c;
}

// ctx_v6 mla_tree_paged_splitk_kernel (ctx_v6_tree_mla_attend): dense causal attend up to 2048 keys or a
// top-2048 slot list; split count as in the wrapper.
AbCase case_ctx_tree(DevArena& a, Rng& rng, uint32_t rows, uint32_t kv_len, bool tree, bool topk) {
    RowsIn r = make_rows(a, rng, rows, tree);
    PagedSlab s = make_slab(a, rng, {kv_len}, 1u, 0u);
    const PagedSeq ps = s.seqs[0];
    uint32_t *d_slots = nullptr, *d_counts = nullptr;
    if (topk) d_slots = make_topk_slots(a, rng, rows, KIMI_IDX_KEEP, kv_len, r.mask, &d_counts);
    const uint32_t splits = ab_mla::choose_dynamic_splits(topk ? KIMI_IDX_KEEP : kv_len + rows, rows);
    SplitOut o = make_split_out(a, rows, splits);
    AbCase c;
    c.name = "rows=" + std::to_string(rows) + " kv=" + std::to_string(kv_len) + (tree ? " tree" : " causal") +
             (topk ? " top-2048" : " dense");
    c.timed = [=](int v) {
        dim3 g(splits, rows);
        MLA_AB(v, ab_mla::mla_tree_paged_splitk_kernel, g,
               (r.q_abs, r.q_pe, s.base, MLA_SLAB_STRIDE, ps.d_lpt, ps.n_lp, r.stage, rows, kv_len, r.d_mask, d_slots,
                d_counts, KIMI_IDX_KEEP, rows, o.out, o.pacc, o.pml));
    };
    auto timed = c.timed;
    c.full = [=](int v) {
        timed(v);
        if (splits > 1u) {
            ab_mla::mla_splitk_merge_kernel<<<dim3(KIMI_HEADS_TP6, rows), 256>>>(o.pacc, o.pml, splits, rows, o.out);
        }
    };
    c.outs = o.outs;
    return c;
}

// ctx_v6 mla_gathered_splitk_kernel (ctx_v6_mla_attend_gathered): per-row gathered KV rows.
AbCase case_ctx_gathered(DevArena& a, Rng& rng, uint32_t rows, uint32_t keep_k, uint32_t count, bool nan_key = false) {
    RowsIn r = make_rows(a, rng, rows, false);
    std::vector<uint16_t> h_kv(size_t(rows) * keep_k * CTX_V6_MLA_DIM);
    fill_bf16(h_kv, rng, 0.25f);
    if (nan_key) h_kv[size_t(count / 2u) * CTX_V6_MLA_DIM + 37u] = BF16_NAN_PAYLOAD;
    const __nv_bfloat16* g_kv = reinterpret_cast<const __nv_bfloat16*>(a.up(h_kv));
    std::vector<uint32_t> counts(rows);
    for (uint32_t i = 0u; i < rows; i++) counts[i] = (i & 1u) ? keep_k : count;
    const uint32_t* d_counts = a.up(counts);
    const uint32_t splits = ab_mla::choose_dynamic_splits(keep_k, rows);
    SplitOut o = make_split_out(a, rows, splits);
    AbCase c;
    c.name = "rows=" + std::to_string(rows) + " keys=" + std::to_string(keep_k) + "/" + std::to_string(count) +
             (nan_key ? " NaN key" : "");
    c.timed = [=](int v) {
        dim3 g(splits, rows);
        MLA_AB(v, ab_mla::mla_gathered_splitk_kernel, g,
               (r.q_abs, r.q_pe, g_kv, d_counts, keep_k, rows, o.out, o.pacc, o.pml));
    };
    auto timed = c.timed;
    c.full = [=](int v) {
        timed(v);
        if (splits > 1u) {
            ab_mla::mla_splitk_merge_kernel<<<dim3(KIMI_HEADS_TP6, rows), 256>>>(o.pacc, o.pml, splits, rows, o.out);
        }
    };
    c.outs = o.outs;
    return c;
}

// ctx_v6 mla_tree_paged_local_partial_splitk_kernel (ctx_v6_tree_mla_attend_partial): rank 0 of 6, owned pages
// plus staged rows, or a global top-2048 list of which only the owned pages resolve; FP32 partial outputs.
AbCase case_ctx_partial(DevArena& a, Rng& rng, uint32_t rows, uint32_t kv_len, bool topk) {
    RowsIn r = make_rows(a, rng, rows, true);
    PagedSlab s = make_slab(a, rng, {kv_len}, 6u, 0u);
    const PagedSeq ps = s.seqs[0];
    uint32_t *d_slots = nullptr, *d_counts = nullptr;
    if (topk) d_slots = make_topk_slots(a, rng, rows, KIMI_IDX_KEEP, kv_len, r.mask, &d_counts);
    const uint32_t eff = topk ? KIMI_IDX_KEEP : ps.n_own * CTX_V6_PAGE_TOKENS + rows;
    const uint32_t splits = ab_mla::choose_dynamic_splits(eff, rows);
    SplitOut o = make_split_out(a, rows, splits);
    float* oacc = a.alloc<float>(size_t(rows) * 16u * 512u);
    float* oml = a.alloc<float>(size_t(rows) * 16u * 2u);
    float* kacc = (splits == 1u) ? oacc : o.pacc;
    float* kml = (splits == 1u) ? oml : o.pml;
    AbCase c;
    c.name = "rows=" + std::to_string(rows) + " kv=" + std::to_string(kv_len) + " rank 0/6" +
             (topk ? " top-2048" : " owned pages");
    c.timed = [=](int v) {
        dim3 g(splits, rows);
        MLA_AB(v, ab_mla::mla_tree_paged_local_partial_splitk_kernel, g,
               (r.q_abs, r.q_pe, s.base, MLA_SLAB_STRIDE, ps.d_lpt, ps.d_own, ps.n_own, ps.n_lp, r.stage, rows, kv_len,
                1u, r.d_mask, d_slots, d_counts, KIMI_IDX_KEEP, rows, kacc, kml));
    };
    auto timed = c.timed;
    c.full = [=](int v) {
        timed(v);
        if (splits > 1u) {
            ab_mla::mla_splitk_merge_to_f32_kernel<<<dim3(KIMI_HEADS_TP6, rows), 256>>>(
                o.pacc, o.pml, splits, rows, oacc, oml);
        }
    };
    c.outs = o.outs;
    c.outs.push_back({oacc, size_t(rows) * 16u * 512u * 4u});
    c.outs.push_back({oml, size_t(rows) * 16u * 2u * 4u});
    return c;
}

struct BatSeq { uint32_t rows; uint32_t kv_len; bool tree; bool topk; };

// ctx_v6 mla_tree_paged_batched_splitk_kernel (ctx_v6_tree_mla_attend_partial_batched with a BF16 output):
// replicated pages, split / chunk plan as in the wrapper with the engine's CTX_V6_MAX_M-row scratch.
AbCase case_ctx_batched(DevArena& a, Rng& rng, const char* name, const std::vector<BatSeq>& seqs) {
    std::vector<uint32_t> kvs;
    for (const BatSeq& q : seqs) kvs.push_back(q.kv_len);
    PagedSlab s = make_slab(a, rng, kvs, 1u, 0u);
    std::vector<CtxV6BatchSeqMlaDesc> descs;
    std::vector<uint32_t> rmap;
    uint32_t total = 0u, max_eff = 0u;
    for (size_t si = 0; si < seqs.size(); si++) {
        const BatSeq& q = seqs[si];
        RowsIn r = make_rows(a, rng, q.rows, q.tree);
        CtxV6BatchSeqMlaDesc d{};
        d.d_local_page_table = s.seqs[si].d_lpt;
        d.d_stage_mla = r.stage;
        d.d_ancestor_mask = r.d_mask;
        if (q.topk) {
            uint32_t* d_counts = nullptr;
            d.d_topk_slots = make_topk_slots(a, rng, q.rows, KIMI_IDX_KEEP, q.kv_len, r.mask, &d_counts);
            d.d_topk_counts = d_counts;
        }
        d.row_start = total;
        d.row_count = q.rows;
        d.max_logical_pages = s.seqs[si].n_lp;
        d.committed_kv_len = q.kv_len;
        d.staged_mla_count = q.rows;
        d.include_staged = 1u;
        d.keep_k = KIMI_IDX_KEEP;
        descs.push_back(d);
        for (uint32_t i = 0u; i < q.rows; i++) rmap.push_back(uint32_t(si));
        total += q.rows;
        max_eff = std::max(max_eff, q.topk ? KIMI_IDX_KEEP : q.kv_len + q.rows);
    }
    const CtxV6BatchSeqMlaDesc* d_descs = a.up(descs);
    const uint32_t* d_rmap = a.up(rmap);
    const uint32_t num_seqs = uint32_t(descs.size());
    const __nv_bfloat16* q_abs = a.bf16(size_t(total) * 16u * 512u, rng, 0.25f);
    const __nv_bfloat16* q_pe = a.bf16(size_t(total) * 16u * 64u, rng, 0.25f);
    const uint32_t max_m = CTX_V6_MAX_M;
    const bool chunked_8 = (max_m >= total || max_eff >= 2048u);
    const uint32_t splits = chunked_8 ? 8u : ((max_m >= total) ? ab_mla::choose_dynamic_splits(max_eff, total) : 1u);
    const uint32_t chunk = (splits > 1u && total > max_m) ? max_m : total;
    SplitOut o = make_split_out(a, chunk, splits);
    __nv_bfloat16* out = a.alloc<__nv_bfloat16>(size_t(total) * 16u * 512u);
    auto attn = [=](int v, uint32_t r0, uint32_t rc) {
        dim3 g(splits, rc);
        MLA_AB(v, ab_mla::mla_tree_paged_batched_splitk_kernel, g,
               (q_abs, q_pe, s.base, MLA_SLAB_STRIDE, d_descs, d_rmap, num_seqs, total, r0, out, o.pacc, o.pml));
    };
    AbCase c;
    c.name = std::string(name) + " (" + std::to_string(splits) + " splits" +
             (chunk < total ? ", 16-row chunks" : "") + ")";
    c.timed = [=](int v) {
        for (uint32_t r0 = 0u; r0 < total; r0 += chunk) attn(v, r0, std::min(chunk, total - r0));
    };
    c.full = [=](int v) {
        for (uint32_t r0 = 0u; r0 < total; r0 += chunk) {
            const uint32_t rc = std::min(chunk, total - r0);
            attn(v, r0, rc);
            if (splits > 1u) {
                ab_mla::mla_splitk_merge_kernel<<<dim3(KIMI_HEADS_TP6, rc), 256>>>(
                    o.pacc, o.pml, splits, rc, out + size_t(r0) * 16u * 512u);
            }
        }
    };
    c.outs = o.outs;
    c.outs.push_back({out, size_t(total) * 16u * 512u * 2u});
    return c;
}

struct Family { const char* tag; const char* sw; Verdict v; };

void run_mla_family(Family& f, const char* title, uint32_t runs, L2Flusher& fl,
                    const std::function<void(DevArena&, Rng&, std::vector<AbCase>&)>& build) {
    std::printf("\n[%s] %s, %s\n", f.tag, title, mla_switch_label());
    DevArena a;
    Rng rng(0xA11Au + uint64_t(f.tag[0]) * 131u + uint64_t(f.tag[4]));
    std::vector<AbCase> cases;
    build(a, rng, cases);
    for (const AbCase& c : cases) run_ab_case(f.tag, c, runs, fl, f.v);
}

void run_other_mla(uint32_t runs, L2Flusher& fl, std::vector<Family>& fams) {
    const char* sw = (g_mla_switch == MlaSwitch::Pitch) ? "PITCH17" : "TILES";
    fams.push_back({"src-dec", sw, {}});
    run_mla_family(fams.back(), "src kimi_mla_shared_kv_splitk_kernel (static decode)", runs, fl,
                   [](DevArena& a, Rng& rng, std::vector<AbCase>& cs) {
        cs.push_back(case_src_decode(a, rng, 1u, 300u, false));
        cs.push_back(case_src_decode(a, rng, 1u, 2000u, false));
        cs.push_back(case_src_decode(a, rng, 4u, 1000u, true));
        cs.push_back(case_src_decode(a, rng, 6u, 600u, true));
        cs.push_back(case_src_decode(a, rng, 6u, 2000u, true));
        cs.push_back(case_src_decode(a, rng, 16u, 1500u, true));
        cs.push_back(case_src_decode(a, rng, 6u, 2000u, true, true));
    });
    fams.push_back({"src-pf", sw, {}});
    run_mla_family(fams.back(), "src kimi_mla_prefill_causal_kernel", runs, fl,
                   [](DevArena& a, Rng& rng, std::vector<AbCase>& cs) {
        cs.push_back(case_src_prefill(a, rng, 0u, 512u));
        cs.push_back(case_src_prefill(a, rng, 1536u, 512u));
        cs.push_back(case_src_prefill(a, rng, 0u, 2048u));
    });
    fams.push_back({"ctx-bat", sw, {}});
    run_mla_family(fams.back(), "ctx_v6 mla_tree_paged_batched_splitk_kernel (replicated pages)", runs, fl,
                   [](DevArena& a, Rng& rng, std::vector<AbCase>& cs) {
        cs.push_back(case_ctx_batched(a, rng, "C=1 rows=1  kv=1500", {{1u, 1500u, false, false}}));
        cs.push_back(case_ctx_batched(a, rng, "C=1 rows=6  kv=600 tree", {{6u, 600u, true, false}}));
        cs.push_back(case_ctx_batched(a, rng, "C=1 rows=6  kv=1900 tree", {{6u, 1900u, true, false}}));
        cs.push_back(case_ctx_batched(a, rng, "C=1 rows=16 kv=1500 tree", {{16u, 1500u, true, false}}));
        cs.push_back(case_ctx_batched(a, rng, "C=4 4x4 kv=300,900,1500,2000",
                                      {{4u, 300u, true, false}, {4u, 900u, true, false},
                                       {4u, 1500u, true, false}, {4u, 2000u, true, false}}));
        cs.push_back(case_ctx_batched(a, rng, "C=1 rows=6  kv=30000 top-2048", {{6u, 30000u, true, true}}));
        cs.push_back(case_ctx_batched(a, rng, "wide rows=32 kv=1500", {{32u, 1500u, false, false}}));
        cs.push_back(case_ctx_batched(a, rng, "wide rows=64 kv=2100", {{64u, 2100u, false, false}}));
    });
    fams.push_back({"ctx-tree", sw, {}});
    run_mla_family(fams.back(), "ctx_v6 mla_tree_paged_splitk_kernel", runs, fl,
                   [](DevArena& a, Rng& rng, std::vector<AbCase>& cs) {
        cs.push_back(case_ctx_tree(a, rng, 6u, 1800u, true, false));
        cs.push_back(case_ctx_tree(a, rng, 16u, 1024u, false, false));
        cs.push_back(case_ctx_tree(a, rng, 6u, 40000u, true, true));
        cs.push_back(case_ctx_tree(a, rng, 16u, 40000u, false, true));
    });
    fams.push_back({"ctx-part", sw, {}});
    run_mla_family(fams.back(), "ctx_v6 mla_tree_paged_local_partial_splitk_kernel", runs, fl,
                   [](DevArena& a, Rng& rng, std::vector<AbCase>& cs) {
        cs.push_back(case_ctx_partial(a, rng, 6u, 12000u, false));
        cs.push_back(case_ctx_partial(a, rng, 6u, 100000u, true));
    });
    fams.push_back({"ctx-gath", sw, {}});
    run_mla_family(fams.back(), "ctx_v6 mla_gathered_splitk_kernel", runs, fl,
                   [](DevArena& a, Rng& rng, std::vector<AbCase>& cs) {
        cs.push_back(case_ctx_gathered(a, rng, 6u, 2048u, 1500u));
        cs.push_back(case_ctx_gathered(a, rng, 16u, 2048u, 2048u));
        cs.push_back(case_ctx_gathered(a, rng, 6u, 2048u, 2048u, true));
    });
}

// ---------------------------------------------------------------------------------------------------------
// Device facts the tiled loop relies on, and the resident blocks per SM of every variant
// ---------------------------------------------------------------------------------------------------------
__global__ void probe_kernel(const float* in, uint32_t* out) {
    out[0] = __float_as_uint(expf(in[0]));          // expf(+0)
    out[1] = __float_as_uint(expf(in[1]));          // expf(-0)
    const float y = fmaf(in[3], in[2], in[4]);      // fmaf(0.5, NaN with payload, 0)
    out[2] = __float_as_uint(y);
    out[3] = __float_as_uint(y * in[5]);            // ... times 1.0f
    out[4] = __float_as_uint(in[2] * in[5]);        // NaN with payload times 1.0f
}

bool run_probes() {
    const float h_in[6] = {0.0f, -0.0f, __builtin_bit_cast(float, 0x7FA10000u), 0.5f, 0.0f, 1.0f};
    float* d_in = nullptr;
    uint32_t* d_out = nullptr;
    CK(cudaMalloc(&d_in, sizeof(h_in)));
    CK(cudaMalloc(&d_out, 5u * sizeof(uint32_t)));
    CK(cudaMemcpy(d_in, h_in, sizeof(h_in), cudaMemcpyHostToDevice));
    probe_kernel<<<1, 1>>>(d_in, d_out);
    uint32_t h[5] = {};
    CK(cudaMemcpy(h, d_out, sizeof(h), cudaMemcpyDeviceToHost));
    cudaFree(d_in);
    cudaFree(d_out);
    const bool exp_ok = (h[0] == 0x3F800000u) && (h[1] == 0x3F800000u);
    std::printf("probe: expf(+0) = 0x%08x, expf(-0) = 0x%08x (%s); fmaf(0.5, NaN 0x7fa10000, 0) = 0x%08x, "
                "times 1.0f = 0x%08x, NaN 0x7fa10000 times 1.0f = 0x%08x\n",
                h[0], h[1], exp_ok ? "exactly 1.0f" : "NOT 1.0f", h[2], h[3], h[4]);
    return exp_ok;
}

template <typename Kernel>
void occupancy_line(const char* name, Kernel kernel) {
    cudaFuncAttributes fa{};
    int blocks = 0;
    CK(cudaFuncGetAttributes(&fa, kernel));
    CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel, 256, 0));
    std::printf("  %-52s %3d regs %6zu B smem %d blocks/SM\n", name, fa.numRegs, fa.sharedSizeBytes, blocks);
}

#define OCC_MLA(K)                                                     \
    do {                                                               \
        occupancy_line(#K " off", K<false, false>);                    \
        occupancy_line(#K " PITCH17", K<true, false>);                 \
        occupancy_line(#K " TILES", K<false, true>);                   \
    } while (0)

void print_occupancy() {
    std::printf("Variants (256 threads per block):\n");
    OCC_MLA(kimi::kimi_mla_shared_kv_splitk_kernel);
    OCC_MLA(kimi::kimi_mla_prefill_causal_kernel);
    OCC_MLA(ab_mla::mla_tree_paged_splitk_kernel);
    OCC_MLA(ab_mla::mla_gathered_splitk_kernel);
    OCC_MLA(ab_mla::mla_tree_paged_local_partial_splitk_kernel);
    OCC_MLA(ab_mla::mla_tree_paged_batched_splitk_kernel);
    OCC_MLA(ab_mla::mla_gathered_batched_splitk_kernel);
    occupancy_line("ab_dsa::dsa_strided_batched_score_kernel off",
                   ab_dsa::dsa_strided_batched_score_kernel<true, false, false>);
    occupancy_line("ab_dsa::dsa_strided_batched_score_kernel KEY_REGS",
                   ab_dsa::dsa_strided_batched_score_kernel<true, true, false>);
    occupancy_line("ab_dsa::dsa_strided_batched_score_kernel TREE",
                   ab_dsa::dsa_strided_batched_score_kernel<true, false, true>);
}

}  // namespace

int main(int argc, char** argv) {
    const uint32_t runs = (argc > 1) ? uint32_t(std::max(9, std::atoi(argv[1]))) : 15u;
    const std::string which = (argc > 2) ? argv[2] : "all";
    if (which == "all" || which == "tiles" || which == "tiles-stride") {
        if (!test_tiles_stride()) return 1;
        if (which == "tiles-stride") return 0;
    }
    if (which != "all" && which != "pitch" && which != "tiles" && which != "dsa" && which != "tree") {
        std::fprintf(stderr, "usage: %s [runs] [all|pitch|tiles|tiles-stride|dsa|tree]\n", argv[0]);
        return 2;
    }
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("Device 0: %s (sm_%d%d, %d SMs, L2 %d KiB, %zu KiB smem/SM), %u timed runs per variant after %u "
                "warm-ups, ABBA order\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                prop.l2CacheSize >> 10, prop.sharedMemPerMultiprocessor >> 10, runs, WARMUPS);
    std::printf("Times are per kernel launch (attention / scorer only): median [p25..p75]. 'faster' = median gain "
                "larger than the larger IQR.\n");
    const bool probes_ok = run_probes();
    print_occupancy();
    L2Flusher fl;
    fl.init();
    std::vector<Family> fams;
    fams.reserve(16u);
    for (MlaSwitch sw : {MlaSwitch::Pitch, MlaSwitch::Tiles}) {
        if (which != "all" && which != (sw == MlaSwitch::Pitch ? "pitch" : "tiles")) continue;
        g_mla_switch = sw;
        fams.push_back({"ctx-gb", sw == MlaSwitch::Pitch ? "PITCH17" : "TILES", {}});
        run_mla(runs, fl, fams.back().v);
        run_other_mla(runs, fl, fams);
    }
    for (DsaSwitch sw : {DsaSwitch::KeyRegs, DsaSwitch::Tree}) {
        if (which != "all" && which != (sw == DsaSwitch::KeyRegs ? "dsa" : "tree")) continue;
        g_dsa_switch = sw;
        fams.push_back({"dsa", sw == DsaSwitch::KeyRegs ? "KEY_REGS" : "TREE", {}});
        run_dsa(runs, fl, fams.back().v);
    }
    std::printf("\n");
    uint64_t total_diff = 0u;
    for (const Family& f : fams) {
        std::printf("SUMMARY %-8s %-8s diff_bytes=%llu, faster in %u/%u shape x L2 cells\n",
                    f.sw, f.tag, (unsigned long long)f.v.diff_bytes, f.v.faster, f.v.shapes);
        total_diff += f.v.diff_bytes;
    }
    if (total_diff != 0u || !probes_ok) {
        std::printf("FAIL: %s\n", probes_ok ? "the variants are not bit-identical" : "expf(+-0) is not 1.0f");
        return 1;
    }
    std::printf("PASS: both variants of every kernel bit-identical on every shape\n");
    return 0;
}
