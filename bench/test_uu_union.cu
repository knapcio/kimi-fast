// bench/test_uu_union.cu — committed-key union: bitmap form (KIMI_UNION_BITMAP) against the default sort / merge /
// dedup form, byte for byte, plus graph timing of both forms at serving shapes.
//   1. Randomized C=1 selections (2K..2M tokens of context, 1..16 rows, overlap 0..100 %, staged / invalid entries,
//      short rows, page-table holes, replicated head pages), the degenerate unions (empty, one key, all staged,
//      16 disjoint full rows = the 32,768-key capacity, both sides of the remote-KV cache pool size) and the batched
//      shapes (mode-1 rows with staged prefixes and ancestor masks, equal rows, inactive rows, several sequences
//      sharing pages). Every case compares uu_unique_keys[0, U), uu_meta[0..1], the owner offsets / counts, every
//      row count and remap entry, checks the keys against a host sort, and checks that the bitmap state is all zero
//      afterwards.
//   2. Timing: 24 unions (one per MLA layer, each with its own selections) per CUDA graph, 3 warm-up replays, then
//      the median of 11 replays per form, at context 2K..128K and 1..12 rows.
// Needs one GPU, no model files. Exit code 0 = every comparison equal.
#define KIMI_UU_UNION_FORMS 1
#include "../src/uu_union.cuh"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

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

constexpr uint32_t KK      = KIMI_IDX_KEEP;
constexpr uint32_t MAXR    = CTX_V6_MAX_TREE_M;  // rows of one union (sort scratch bound)
constexpr uint32_t MAXS    = 4u;                 // sequences of one batched union
constexpr uint32_t POOL_N  = 27344u;             // sharded pages of the default FP8 pool (sched_v7_default_config)
constexpr uint32_t REPL    = 64u;                // replicated pages per rank

struct Rng {
    uint64_t s;
    uint32_t next() {
        s += 0x9E3779B97F4A7C15ull;
        uint64_t z = s;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return uint32_t((z ^ (z >> 31)) >> 32);
    }
    uint32_t below(uint32_t n) { return n ? next() % n : 0u; }
    bool chance(uint32_t pct) { return below(100u) < pct; }
};

// Pool layout of one mesh (KvPagePool::init / sched_v7_compute_physical_plan).
struct Pool {
    uint32_t world, local_phys, local_pages;
    explicit Pool(uint32_t w) : world(w) {
        local_phys  = 1u + (POOL_N - 1u) / w;
        local_pages = local_phys + (w > 1u ? REPL : 0u);
    }
};

// One union's host inputs.
struct Case {
    uint32_t world = 6u, n_rows = 1u, row_base = 0u;
    bool batched = false;  // seq_row_starts / ancestor masks given (mode-1 rows append staged entries)
    std::vector<std::vector<uint32_t>> tables;  // per sequence: gp per logical page
    std::vector<uint32_t> row_seq, row_mode, row_comm, counts, slots, seq_starts, amask;
    const char* what = "";
};

// Page table of `pages` logical pages: replicated head pages (lp < 8, while the pool has them), sharded pages on
// owner lp % world at random free local indices, optional holes.
std::vector<uint32_t> make_table(const Pool& pool, uint32_t pages, Rng& rng, std::vector<std::vector<uint8_t>>& used,
                                 uint32_t& repl_next, uint32_t hole_pct, bool repl_heads) {
    std::vector<uint32_t> t(pages);
    for (uint32_t lp = 0; lp < pages; lp++) {
        if (hole_pct && rng.chance(hole_pct)) { t[lp] = SCHED_INVALID_SLOT; continue; }
        if (repl_heads && pool.world > 1u && lp < 8u && repl_next < REPL) {
            t[lp] = SCHED_PAGE_REPL_BIT | (pool.local_phys + repl_next++);
            continue;
        }
        const uint32_t own = lp % pool.world;
        uint32_t local = rng.below(pool.local_phys);
        while (used[own][local] || local * pool.world + own >= POOL_N) local = (local + 1u) % pool.local_phys;
        used[own][local] = 1u;
        t[lp] = local * pool.world + own;
    }
    return t;
}

// Mode-0 rows of one C=1 verify: a shared core of `overlap_pct` of the row's keys, the rest per row, in a random
// (score) order, with some staged / invalid entries and out-of-table pages.
void fill_dsa_rows(Case& c, uint32_t ctx, uint32_t rows, uint32_t overlap_pct, uint32_t count, Rng& rng,
                   uint32_t noise_pct) {
    c.n_rows = rows;
    c.row_seq.assign(rows, 0u);
    c.row_mode.assign(rows, 0u);
    c.row_comm.assign(rows, ctx);
    c.counts.assign(rows, count);
    c.slots.assign(size_t(rows) * KK, CTX_V6_INVALID_SLOT);
    std::vector<uint32_t> core(count);
    for (auto& p : core) p = rng.below(ctx);
    const uint32_t n_core = uint32_t(uint64_t(count) * overlap_pct / 100u);
    for (uint32_t r = 0; r < rows; r++) {
        uint32_t* row = c.slots.data() + size_t(r) * KK;
        for (uint32_t k = 0; k < count; k++) {
            const uint32_t pos = (k < n_core) ? core[k] : rng.below(ctx);
            uint32_t v = ((pos >> 8u) << 8u) | (pos & 255u);
            if (noise_pct && rng.chance(noise_pct)) {
                const uint32_t kind = rng.below(3u);
                v = (kind == 0u) ? (CTX_V6_STAGED_BIT | rng.below(16u))
                  : (kind == 1u) ? CTX_V6_INVALID_SLOT
                                 : ((uint32_t(c.tables[0].size()) + rng.below(4u)) << 8u) | rng.below(256u);
            }
            row[k] = v;
        }
        for (uint32_t k = count; k > 1u; k--) std::swap(row[k - 1u], row[rng.below(k)]);
    }
}

// Host reference: ascending distinct keys of uu_build_and_sort_rows_kernel.
std::vector<uint64_t> host_union(const Case& c) {
    std::vector<uint64_t> keys;
    for (uint32_t r = 0; r < c.n_rows; r++) {
        const uint32_t mode = c.row_mode[r];
        if (mode >= 2u) continue;
        const auto& t = c.tables[c.row_seq[r]];
        uint32_t n = (mode == 0u) ? c.counts[r] : c.row_comm[r];
        if (n > KK) n = KK;
        for (uint32_t k = 0; k < n; k++) {
            uint32_t lp = k >> 8u, off = k & 255u;
            if (mode == 0u) {
                const uint32_t sv = c.slots[size_t(r) * KK + k];
                if (sv == CTX_V6_INVALID_SLOT || (sv & CTX_V6_STAGED_BIT)) continue;
                lp = sv >> 8u;
                off = sv & 255u;
            }
            if (lp >= t.size() || t[lp] == SCHED_INVALID_SLOT) continue;
            const uint32_t gp = t[lp];
            keys.push_back((uint64_t(sched_page_owner(gp, lp, c.world)) << 40u) | (uint64_t(gp) << 8u) | off);
        }
    }
    std::sort(keys.begin(), keys.end());
    keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
    return keys;
}

template <typename T>
T* dev_alloc(size_t n) {
    T* p = nullptr;
    CK(cudaMalloc(&p, std::max<size_t>(n, 1u) * sizeof(T)));
    return p;
}

template <typename T>
void up(T* d, const std::vector<T>& h) {
    if (!h.empty()) CK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
}

template <typename T>
std::vector<T> down(const T* d, size_t n) {
    std::vector<T> h(n);
    if (n) CK(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
}

// Device inputs of one union (layer).
struct DevInputs {
    uint32_t* tables[MAXS] = {};
    const uint32_t** gp_ptrs = nullptr;
    uint32_t *n_gp = nullptr, *row_seq = nullptr, *row_mode = nullptr, *row_comm = nullptr, *counts = nullptr,
             *slots = nullptr, *seq_starts = nullptr, *amask = nullptr;
    void alloc() {
        gp_ptrs = dev_alloc<const uint32_t*>(MAXS);
        n_gp = dev_alloc<uint32_t>(MAXS);
        row_seq = dev_alloc<uint32_t>(MAXR);
        row_mode = dev_alloc<uint32_t>(MAXR);
        row_comm = dev_alloc<uint32_t>(MAXR);
        counts = dev_alloc<uint32_t>(MAXR);
        slots = dev_alloc<uint32_t>(size_t(MAXR) * KK);
        seq_starts = dev_alloc<uint32_t>(MAXS);
        amask = dev_alloc<uint32_t>(MAXR + 64u);
    }
    void upload(const Case& c) {
        std::vector<const uint32_t*> ptrs(MAXS, nullptr);
        std::vector<uint32_t> ngp(MAXS, 0u);
        for (size_t s = 0; s < c.tables.size(); s++) {
            if (tables[s]) CK(cudaFree(tables[s]));
            tables[s] = dev_alloc<uint32_t>(c.tables[s].size());
            up(tables[s], c.tables[s]);
            ptrs[s] = tables[s];
            ngp[s] = uint32_t(c.tables[s].size());
        }
        up(gp_ptrs, ptrs);
        up(n_gp, ngp);
        up(row_seq, c.row_seq);
        up(row_mode, c.row_mode);
        up(row_comm, c.row_comm);
        up(counts, c.counts);
        up(slots, c.slots);
        up(seq_starts, c.seq_starts);
        up(amask, c.amask);
    }
};

// Outputs of one form.
struct DevOutputs {
    uint64_t* keys = nullptr;
    uint32_t *offs = nullptr, *cnts = nullptr, *meta = nullptr, *remap = nullptr, *row_cnts = nullptr;
    void alloc() {
        keys = dev_alloc<uint64_t>(size_t(MAXR) * KK);
        offs = dev_alloc<uint32_t>(8u);
        cnts = dev_alloc<uint32_t>(8u);
        meta = dev_alloc<uint32_t>(8u);
        remap = dev_alloc<uint32_t>(size_t(MAXR) * KK);
        row_cnts = dev_alloc<uint32_t>(MAXR);
    }
    void poison(uint8_t v) {
        CK(cudaMemset(keys, v, size_t(MAXR) * KK * 8u));
        CK(cudaMemset(offs, v, 32u));
        CK(cudaMemset(cnts, v, 32u));
        CK(cudaMemset(meta, v, 32u));
        CK(cudaMemset(remap, v, size_t(MAXR) * KK * 4u));
        CK(cudaMemset(row_cnts, v, MAXR * 4u));
    }
};

struct SortScratch {
    uint64_t *a = nullptr, *b = nullptr;
    uint32_t *ca = nullptr, *cb = nullptr;
    void alloc() {
        a = dev_alloc<uint64_t>(size_t(MAXR) * KK);
        b = dev_alloc<uint64_t>(size_t(MAXR) * KK);
        ca = dev_alloc<uint32_t>(MAXR);
        cb = dev_alloc<uint32_t>(MAXR);
    }
};

UuUnionIo make_io(const Case& c, const DevInputs& in, const DevOutputs& out) {
    UuUnionIo io{};
    io.seq_gpages = in.gp_ptrs;
    io.seq_n_gp = in.n_gp;
    io.row_seq = in.row_seq;
    io.row_mode = in.row_mode;
    io.row_comm = in.row_comm;
    io.seq_row_starts = c.batched ? in.seq_starts : nullptr;
    io.in_slots = in.slots;
    io.in_counts = in.counts;
    io.ancestor_mask = c.batched ? in.amask : nullptr;
    io.n_rows = c.n_rows;
    io.row_base = c.row_base;
    io.world = c.world;
    io.keys = out.keys;
    io.offs = out.offs;
    io.cnts = out.cnts;
    io.meta = out.meta;
    io.remap = out.remap;
    io.row_cnts = out.row_cnts;
    return io;
}

// Byte comparison of the two forms' defined outputs; `U` gets the union size.
bool same_outputs(const Case& c, const DevOutputs& a, const DevOutputs& b, uint32_t& U) {
    const auto ma = down(a.meta, 8u), mb = down(b.meta, 8u);
    U = ma[0];
    bool ok = ma[0] == mb[0] && ma[1] == mb[1];
    ok = ok && down(a.offs, 8u) == down(b.offs, 8u) && down(a.cnts, 8u) == down(b.cnts, 8u);
    ok = ok && U <= MAXR * KK && down(a.keys, U) == down(b.keys, U);
    const auto ra = down(a.row_cnts, c.n_rows), rb = down(b.row_cnts, c.n_rows);
    ok = ok && ra == rb;
    if (ok) {
        const auto xa = down(a.remap, size_t(c.n_rows) * KK), xb = down(b.remap, size_t(c.n_rows) * KK);
        for (uint32_t r = 0; r < c.n_rows && ok; r++) {
            const size_t n = std::min<uint32_t>(ra[r], KK);
            ok = std::memcmp(xa.data() + size_t(r) * KK, xb.data() + size_t(r) * KK, n * 4u) == 0;
        }
    }
    if (ok) ok = down(a.keys, U) == host_union(c);
    return ok;
}

bool bitmap_clean(const ubm::State& s) {
    const auto bits = down(s.v.bits, s.n_words);
    const auto cnt = down(s.v.chunk_cnt, s.n_chunks);
    return std::all_of(bits.begin(), bits.end(), [](unsigned long long w) { return w == 0ull; }) &&
           std::all_of(cnt.begin(), cnt.end(), [](uint32_t x) { return x == 0u; });
}

struct Harness {
    ubm::State bm6, bm1;
    DevInputs in;
    DevOutputs ref, got;
    SortScratch sc;
    cudaStream_t st = nullptr;
    uint32_t cases = 0u, max_u = 0u, above_pool = 0u, below_pool = 0u;
    void init() {
        CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
        const Pool p6(6u), p1(1u);
        if (bm6.alloc(6u, p6.local_pages, p6.local_phys, MAXR, KK, MAXR * KK, st) != ubm::AllocResult::ready ||
            bm1.alloc(1u, p1.local_pages, p1.local_phys, MAXR, KK, MAXR * KK, st) != ubm::AllocResult::ready) {
            std::fprintf(stderr, "bitmap allocation failed\n");
            std::exit(2);
        }
        in.alloc();
        ref.alloc();
        got.alloc();
        sc.alloc();
    }
    bool run(const Case& c) {
        in.upload(c);
        const ubm::State& bm = (c.world == 1u) ? bm1 : bm6;
        ref.poison(0xA5u);
        got.poison(0x5Au);
        launch_uu_union_sort(make_io(c, in, ref), sc.a, sc.ca, sc.b, sc.cb, st);
        launch_uu_union_bitmap(bm, make_io(c, in, got), st);
        CK(cudaStreamSynchronize(st));
        CK(cudaGetLastError());
        uint32_t U = 0u;
        const bool ok = same_outputs(c, ref, got, U) && bitmap_clean(bm) && down(bm.v.bad, 1u)[0] == 0u;
        if (!ok) std::fprintf(stderr, "  [FAIL] %s: world=%u rows=%u U=%u\n", c.what, c.world, c.n_rows, U);
        cases++;
        max_u = std::max(max_u, U);
        (U > 6144u ? above_pool : below_pool)++;
        return ok;
    }
};

Case c1_case(const Pool& pool, uint32_t ctx, uint32_t rows, uint32_t overlap, uint32_t count, Rng& rng,
             uint32_t noise, uint32_t holes, const char* what, bool shorten = true) {
    Case c;
    c.world = pool.world;
    c.what = what;
    std::vector<std::vector<uint8_t>> used(pool.world, std::vector<uint8_t>(pool.local_phys, 0u));
    uint32_t repl_next = 0u;
    c.tables.push_back(make_table(pool, (ctx + 255u) / 256u, rng, used, repl_next, holes, true));
    fill_dsa_rows(c, ctx, rows, overlap, std::min(count, ctx), rng, noise);
    if (shorten && rng.chance(30u)) {
        for (uint32_t r = 0; r < rows; r++) c.counts[r] = rng.below(c.counts[r] + 1u);
    }
    return c;
}

bool test_c1_random(Harness& h) {
    Rng rng{0x55A1ull};
    const uint32_t ctxs[] = {2304u, 4096u, 16384u, 65536u, 131072u, 1u << 20, 2u << 20};
    const uint32_t overlaps[] = {0u, 50u, 85u, 100u};
    for (uint32_t world : {6u, 1u}) {
        const Pool pool(world);
        for (uint32_t ctx : ctxs) {
            for (uint32_t rows = 1u; rows <= MAXR; rows++) {
                const uint32_t ov = overlaps[rng.below(4u)];
                const uint32_t noise = rng.chance(50u) ? 3u : 0u, holes = rng.chance(20u) ? 2u : 0u;
                if (!h.run(c1_case(pool, ctx, rows, ov, KK, rng, noise, holes, "C=1 random"))) return false;
            }
        }
    }
    return true;
}

bool test_degenerate(Harness& h) {
    Rng rng{0xDE6Eull};
    const Pool pool(6u);
    Case c = c1_case(pool, 65536u, 6u, 85u, KK, rng, 0u, 0u, "empty rows");
    std::fill(c.counts.begin(), c.counts.end(), 0u);
    if (!h.run(c)) return false;
    c = c1_case(pool, 65536u, 4u, 100u, KK, rng, 0u, 0u, "all staged / invalid");
    for (size_t i = 0; i < c.slots.size(); i++) c.slots[i] = (i & 1u) ? CTX_V6_INVALID_SLOT : (CTX_V6_STAGED_BIT | 3u);
    if (!h.run(c)) return false;
    c = c1_case(pool, 65536u, 3u, 100u, 1u, rng, 0u, 0u, "one key");
    if (!h.run(c)) return false;
    c = c1_case(pool, 2u << 20, MAXR, 0u, KK, rng, 0u, 0u, "16 disjoint rows", false);
    for (uint32_t r = 0; r < MAXR; r++) {  // distinct positions: the 32,768-key capacity
        for (uint32_t k = 0; k < KK; k++) {
            const uint32_t pos = (r * KK + k) * 61u % (2u << 20);
            c.slots[size_t(r) * KK + k] = ((pos >> 8u) << 8u) | (pos & 255u);
        }
    }
    if (!h.run(c)) return false;
    for (uint32_t ov : {70u, 75u, 80u}) {  // unions around the 6,144-row cache pool
        if (!h.run(c1_case(pool, 131072u, 4u, ov, KK, rng, 0u, 0u, "near the cache pool size", false))) return false;
    }
    return true;
}

// Batched shapes: several sequences (shared prefix pages, a replicated head page at another logical page), each
// with mode-0 or mode-1 rows, inactive rows, staged prefixes and ancestor masks.
Case batched_case(const Pool& pool, Rng& rng, uint32_t n_seq) {
    Case c;
    c.world = pool.world;
    c.batched = true;
    c.what = "batched";
    std::vector<std::vector<uint8_t>> used(pool.world, std::vector<uint8_t>(pool.local_phys, 0u));
    uint32_t repl_next = 0u;
    const uint32_t ctx0 = 2048u + rng.below(30000u);
    c.tables.push_back(make_table(pool, (ctx0 + 255u) / 256u, rng, used, repl_next, 0u, true));
    for (uint32_t s = 1; s < n_seq; s++) {
        const uint32_t ctx = 300u + rng.below(30000u);
        auto t = make_table(pool, (ctx + 255u) / 256u, rng, used, repl_next, 0u, rng.chance(50u));
        const size_t shared = std::min(t.size(), c.tables[0].size()) / 2u;
        std::copy_n(c.tables[0].begin(), shared, t.begin());  // prefix-cache pages
        if (t.size() > 9u && pool.world > 1u) t[9] = c.tables[0][0];  // a replica under another logical page
        c.tables.push_back(t);
    }
    uint32_t r = 0;
    c.seq_starts.assign(n_seq, 0u);
    for (uint32_t s = 0; s < n_seq && r < MAXR; s++) {
        c.seq_starts[s] = c.row_base + r;
        const uint32_t rows = std::min<uint32_t>(1u + rng.below(5u), MAXR - r);
        const uint32_t mode = rng.below(3u) == 0u ? 0u : 1u;
        const uint32_t comm = std::min<uint32_t>(uint32_t(c.tables[s].size()) * 256u - rng.below(200u), KK + 300u);
        for (uint32_t k = 0; k < rows; k++, r++) {
            c.row_seq.push_back(s);
            c.row_mode.push_back(mode);
            c.row_comm.push_back(comm);
        }
    }
    if (r < MAXR && rng.chance(50u)) { c.row_seq.push_back(0u); c.row_mode.push_back(2u); c.row_comm.push_back(0u); r++; }
    c.n_rows = r;
    c.counts.assign(r, 0u);
    c.slots.assign(size_t(r) * KK, CTX_V6_INVALID_SLOT);
    c.amask.assign(c.row_base + r, 0u);
    for (uint32_t i = 0; i < r; i++) {
        const auto& t = c.tables[c.row_seq[i]];
        c.counts[i] = rng.below(KK + 1u);
        for (uint32_t k = 0; k < c.counts[i]; k++) {
            const uint32_t pos = rng.below(uint32_t(t.size()) * 256u);
            c.slots[size_t(i) * KK + k] = rng.chance(2u) ? (CTX_V6_STAGED_BIT | rng.below(8u)) : pos;
        }
        const uint32_t in_seq = c.row_base + i - c.seq_starts[c.row_seq[i]];
        if (rng.chance(50u)) c.amask[c.row_base + i] = (1u << in_seq) | (in_seq ? rng.below(1u << in_seq) : 0u);
    }
    return c;
}

bool test_batched(Harness& h) {
    Rng rng{0xBA7Cull};
    for (uint32_t world : {6u, 1u}) {
        const Pool pool(world);
        for (uint32_t i = 0; i < 120u; i++) {
            Case c = batched_case(pool, rng, 1u + rng.below(MAXS));
            c.row_base = rng.chance(50u) ? 0u : rng.below(32u);  // the same rows further down the batch
            for (auto& s : c.seq_starts) s += c.row_base;
            c.amask.insert(c.amask.begin(), c.row_base, 0u);
            if (!h.run(c)) return false;
        }
    }
    return true;
}

// ------------------------------------------------------------------------------------------
// Timing: 24 unions per graph
// ------------------------------------------------------------------------------------------
constexpr uint32_t LAYERS = 24u;

template <typename F>
cudaGraphExec_t capture(cudaStream_t st, F&& body) {
    cudaGraph_t g;
    cudaGraphExec_t ge;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    body();
    CK(cudaStreamEndCapture(st, &g));
    CK(cudaGraphInstantiate(&ge, g, 0));
    CK(cudaGraphDestroy(g));
    return ge;
}

float replay_us(cudaGraphExec_t ge, cudaStream_t st, cudaEvent_t a, cudaEvent_t b) {
    CK(cudaEventRecord(a, st));
    CK(cudaGraphLaunch(ge, st));
    CK(cudaEventRecord(b, st));
    CK(cudaEventSynchronize(b));
    float ms = 0.0f;
    CK(cudaEventElapsedTime(&ms, a, b));
    return ms * 1000.0f;
}

float median(std::vector<float> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2u];
}

void time_shape(Harness& h, uint32_t ctx, uint32_t rows, std::vector<DevInputs>& layers, Rng& rng) {
    const Pool pool(6u);
    std::vector<Case> cases;
    for (uint32_t l = 0; l < LAYERS; l++) {
        cases.push_back(c1_case(pool, ctx, rows, 85u, KK, rng, 0u, 0u, "timing", false));
        if (l) cases.back().tables = cases[0].tables;  // one page table per step
        layers[l].upload(cases.back());
    }
    auto body = [&](bool bitmap) {
        for (uint32_t l = 0; l < LAYERS; l++) {
            const UuUnionIo io = make_io(cases[l], layers[l], bitmap ? h.got : h.ref);
            if (bitmap) launch_uu_union_bitmap(h.bm6, io, h.st);
            else launch_uu_union_sort(io, h.sc.a, h.sc.ca, h.sc.b, h.sc.cb, h.st);
        }
    };
    cudaGraphExec_t g_sort = capture(h.st, [&] { body(false); });
    cudaGraphExec_t g_bm = capture(h.st, [&] { body(true); });
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    for (int i = 0; i < 3; i++) { replay_us(g_sort, h.st, a, b); replay_us(g_bm, h.st, a, b); }
    std::vector<float> ts, tb;
    for (int i = 0; i < 11; i++) {
        ts.push_back(replay_us(g_sort, h.st, a, b));
        tb.push_back(replay_us(g_bm, h.st, a, b));
    }
    uint32_t U = 0u;
    const bool same = same_outputs(cases[LAYERS - 1u], h.ref, h.got, U);
    const float ms = median(ts), mb = median(tb);
    std::printf("  [TIME] ctx=%7u M=%2u U=%5u: sort %8.2f us | bitmap %8.2f us per %u unions | %+.3f ms/step%s\n",
                ctx, rows, U, ms, mb, LAYERS, (mb - ms) / 1000.0f, same ? "" : "  OUTPUT MISMATCH");
    CK(cudaGraphExecDestroy(g_sort));
    CK(cudaGraphExecDestroy(g_bm));
    CK(cudaEventDestroy(a));
    CK(cudaEventDestroy(b));
}

void time_forms(Harness& h) {
    std::vector<DevInputs> layers(LAYERS);
    for (auto& l : layers) l.alloc();
    Rng rng{0x71AEull};
    for (uint32_t ctx : {2304u, 8192u, 32768u, 65536u, 131072u}) {
        for (uint32_t rows : {1u, 2u, 4u, 6u, 8u, 12u}) time_shape(h, ctx, rows, layers, rng);
    }
}

}  // namespace

int main(int argc, char** argv) {
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("Device 0: %s (sm_%d%d, %d SMs)\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);
    Harness h;
    h.init();
    std::printf("  bitmap: %u words (%.2f MiB bits + snapshot + bases), %u chunks, world 6\n", h.bm6.n_words,
                double(h.bm6.n_words) * 20.0 / 1048576.0, h.bm6.n_chunks);
    if (!test_c1_random(h) || !test_degenerate(h) || !test_batched(h)) return 1;
    std::printf("  [PASS] bitmap union == sort union, byte for byte: %u unions (max U=%u; %u above / %u at or below "
                "the 6,144-row cache pool), bitmap state clean after each\n",
                h.cases, h.max_u, h.above_pool, h.below_pool);
    if (argc > 1 && std::strcmp(argv[1], "--no-timing") == 0) return 0;
    time_forms(h);
    std::printf("\nALL UNION FORM TESTS PASSED!\n");
    return 0;
}
