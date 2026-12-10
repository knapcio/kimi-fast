// test_ctx_v6_smem_ab.cu — one-GPU A/B of two compile-time kernel layouts in ctx_v6:
//   mla  : mla_gathered_batched_splitk_kernel<false> (16-float latent pitch) vs <true> (padded pitch)
//   dsa  : dsa_strided_batched_score_kernel<true, false> (shared key tile) vs <true, true> (key in registers)
// Both kernel sources are compiled into this binary, so both variants of each kernel run in one process on the
// same inputs. For every serving shape the program checks that the two variants write identical bytes and
// reports the per-launch time of each (median of interleaved runs, warm and cold L2). Synthetic inputs; no
// model weights are needed. Exit code 0 only when every shape matches bit for bit.
//
// Usage: ./test_ctx_v6_smem_ab [runs (default 15)]
#include "kimi_ctx_v6.h"
#include "ctx_v6_bounds.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <float.h>
#include <math.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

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
        std::printf("  %-4s %-44s %s off %8.2f us [%7.2f..%7.2f]  on %8.2f us [%7.2f..%7.2f]  delta %+6.2f%%  %s\n",
                    tag, shape, l2, s[0].med, s[0].p25, s[0].p75, s[1].med, s[1].p25, s[1].p75,
                    100.0 * (s[1].med - s[0].med) / std::max(s[0].med, 1e-3f), win ? "faster" : "not-faster");
        return win;
    };
    std::printf("  %-4s %-44s diff_bytes=%llu\n", tag, shape, (unsigned long long)diff);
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
    if (variant == 0) {
        ab_mla::mla_gathered_batched_splitk_kernel<false><<<g, 256, 0, 0>>>(
            b.d_q_abs, b.d_q_pe, b.d_descs, b.d_rmap, b.num_seqs, b.total_rows, b.d_out, b.d_pacc, b.d_pml);
    } else {
        ab_mla::mla_gathered_batched_splitk_kernel<true><<<g, 256, 0, 0>>>(
            b.d_q_abs, b.d_q_pe, b.d_descs, b.d_rmap, b.num_seqs, b.total_rows, b.d_out, b.d_pacc, b.d_pml);
    }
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
    std::printf("\n[mla] gathered MLA attention, 16-float pitch (off) vs %u-float pitch (on)\n",
                ab_mla::MLA_LAT_PITCH_PADDED);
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
        report("mla", c.name, diff, warm, cold, v);
    }
}

// ---------------------------------------------------------------------------------------------------------
// Strided DSA scorer (one rank of a 6-way sharded pool)
// ---------------------------------------------------------------------------------------------------------
constexpr uint32_t DSA_WORLD = 6u, DSA_RANK = 0u, DSA_LAYERS = 24u;
constexpr uint64_t DSA_PAGE_ELEMS = uint64_t(CTX_V6_PAGE_TOKENS) * CTX_V6_DSA_DIM;

// kv_len values put the partial last page on rank 0; hole = one owned page without a physical page.
struct DsaSeqSpec { uint32_t rows; uint32_t kv_len; uint32_t need_dsa; bool tree; bool hole; };

struct DsaCase { const char* name; std::vector<DsaSeqSpec> seqs; };

struct DsaBuffers {
    std::vector<void*> owned;
    __nv_bfloat16 *d_slab = nullptr, *d_q = nullptr, *d_w = nullptr;
    CtxV6BatchDsaSeqDesc* d_descs = nullptr;
    uint32_t* d_rmap = nullptr;
    float* d_sc = nullptr;
    uint32_t *d_pos = nullptr, *d_sl = nullptr;
    uint32_t total_rows = 0u, num_seqs = 0u, max_blks = 0u, max_keys_cap = 0u, n_phys = 0u;
    ~DsaBuffers() { for (void* p : owned) cudaFree(p); }
};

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
            for (uint64_t i = 0; i < DSA_PAGE_ELEMS; i++) page[i] = f32_to_bf16(rng.uniform_signed(0.25f));
        }
    }
    b.d_slab = reinterpret_cast<__nv_bfloat16*>(dev_upload(slab));
    b.owned.push_back(b.d_slab);
    for (size_t si = 0; si < c.seqs.size(); si++) {
        const DsaSeqSpec& s = c.seqs[si];
        std::vector<uint16_t> st(size_t(s.rows) * CTX_V6_DSA_DIM);
        fill_bf16(st, rng, 0.25f);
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
    fill_bf16(q, rng, 0.25f);
    fill_bf16(w, rng, 0.5f);
    b.d_q = reinterpret_cast<__nv_bfloat16*>(dev_upload(q));
    b.d_w = reinterpret_cast<__nv_bfloat16*>(dev_upload(w));
    const size_t n = size_t(b.total_rows) * b.max_keys_cap;
    CK(cudaMalloc(&b.d_sc, n * 4u));
    CK(cudaMalloc(&b.d_pos, n * 4u));
    CK(cudaMalloc(&b.d_sl, n * 4u));
    b.owned.insert(b.owned.end(), {b.d_descs, b.d_rmap, b.d_q, b.d_w, b.d_sc, b.d_pos, b.d_sl});
}

void dsa_launch(const DsaBuffers& b, int variant) {
    CtxV6BatchDsaSeqDesc wave{};
    dim3 g(b.max_blks, b.total_rows);
    const __nv_bfloat16* base = b.d_slab + DSA_PAGE_ELEMS;
    const uint64_t stride = uint64_t(DSA_LAYERS) * DSA_PAGE_ELEMS;
    if (variant == 0) {
        ab_dsa::dsa_strided_batched_score_kernel<true, false><<<g, 256, 0, 0>>>(
            base, stride, b.n_phys, b.d_descs, b.d_rmap, b.num_seqs, wave, b.d_q, b.d_w, nullptr,
            b.total_rows, b.max_keys_cap, b.d_sc, b.d_pos, b.d_sl);
    } else {
        ab_dsa::dsa_strided_batched_score_kernel<true, true><<<g, 256, 0, 0>>>(
            base, stride, b.n_phys, b.d_descs, b.d_rmap, b.num_seqs, wave, b.d_q, b.d_w, nullptr,
            b.total_rows, b.max_keys_cap, b.d_sc, b.d_pos, b.d_sl);
    }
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

void run_dsa(uint32_t runs, L2Flusher& fl, Verdict& v) {
    std::printf("\n[dsa] strided DSA scorer, rank %u of %u, shared key tile (off) vs key in registers (on)\n",
                DSA_RANK, DSA_WORLD);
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
    Rng rng(0xD5A1u);
    for (const DsaCase& c : cases) {
        DsaBuffers b;
        dsa_setup(c, rng, b);
        const std::vector<uint8_t> h0 = dsa_run_bytes(b, 0);
        const std::vector<uint8_t> h1 = dsa_run_bytes(b, 1);
        const uint64_t diff = count_diff_bytes(h0.data(), h1.data(), h0.size());
        Stats warm[2], cold[2];
        auto launch = [&](int var) { dsa_launch(b, var); };
        time_ab(launch, runs, false, fl, warm);
        time_ab(launch, runs, true, fl, cold);
        report("dsa", c.name, diff, warm, cold, v);
    }
}

}  // namespace

int main(int argc, char** argv) {
    const uint32_t runs = (argc > 1) ? uint32_t(std::max(9, std::atoi(argv[1]))) : 15u;
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("Device 0: %s (sm_%d%d, %d SMs, L2 %d KiB), %u timed runs per variant after %u warm-ups, ABBA order\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount, prop.l2CacheSize >> 10, runs, WARMUPS);
    std::printf("Times are per kernel launch (attention / scorer only): median [p25..p75]. 'faster' = median gain "
                "larger than the larger IQR.\n");
    L2Flusher fl;
    fl.init();
    Verdict vm, vd;
    run_mla(runs, fl, vm);
    run_dsa(runs, fl, vd);
    std::printf("\nSUMMARY mla: diff_bytes=%llu, faster in %u/%u shape x L2 cells\n",
                (unsigned long long)vm.diff_bytes, vm.faster, vm.shapes);
    std::printf("SUMMARY dsa: diff_bytes=%llu, faster in %u/%u shape x L2 cells\n",
                (unsigned long long)vd.diff_bytes, vd.faster, vd.shapes);
    if (vm.diff_bytes != 0u || vd.diff_bytes != 0u) {
        std::printf("FAIL: the variants are not bit-identical\n");
        return 1;
    }
    std::printf("PASS: both variants bit-identical on every shape\n");
    return 0;
}
