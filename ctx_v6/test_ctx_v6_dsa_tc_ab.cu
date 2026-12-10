// test_ctx_v6_dsa_tc_ab.cu — one-GPU A/B of KIMI_TURBO_DSA_TC (BF16 Tensor-Core strided DSA scorer) against
// KIMI_DSA_SCORE_TREE (exact FP32-Q tree scorer, reference 40 us @ 32K and 115 us @ 131K for 6 rows) in one binary.
//
// For every serving shape and edge case (32K, 131K, C=4 mixed, partial tail page, staged ancestor mask, dead page):
//   - verifies identical slot/pos/dead-sentinel masks (0 diffs),
//   - reports relative L2 and max abs score error (informational for --turbo; fails on NaN/Inf or excessive drift),
//   - reports how often the exact Top-2048 set changes (rows changed, avg/max differing keys out of 2048),
//   - times both kernels in ABBA order (median of 15 after 3 warm-ups, warm and cold L2) + regs/SMEM/blocks/SM.
//
// Build & run:
//   make -C ctx_v6 test_ctx_v6_dsa_tc_ab && ./ctx_v6/test_ctx_v6_dsa_tc_ab [runs (default 15)]
#define KIMI_DSA_TC_AB_TEST 1

#include "kimi_ctx_v6.h"
#include "ctx_v6_bounds.cuh"
#include "../include/kimi_ptx.cuh"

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
#include <unordered_set>
#include <vector>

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

void fill_bf16(std::vector<uint16_t>& v, Rng& rng, float a) {
    for (auto& x : v) x = f32_to_bf16(rng.uniform_signed(a));
}

struct DevArena {
    std::vector<void*> ptrs;
    template <typename T>
    T* upload(const std::vector<T>& h) {
        T* d = nullptr;
        CK(cudaMalloc(&d, std::max<size_t>(h.size(), 1u) * sizeof(T)));
        if (!h.empty()) CK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
        ptrs.push_back(d);
        return d;
    }
    template <typename T>
    T* alloc(size_t n) {
        T* d = nullptr;
        CK(cudaMalloc(&d, std::max<size_t>(n, 1u) * sizeof(T)));
        CK(cudaMemset(d, 0, std::max<size_t>(n, 1u) * sizeof(T)));
        ptrs.push_back(d);
        return d;
    }
    ~DevArena() { for (void* p : ptrs) cudaFree(p); }
};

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

struct TopKItem {
    float score;
    uint32_t pos;
    uint32_t slot;
};

std::vector<uint32_t> select_topk_slots(const float* scores, const uint32_t* pos, const uint32_t* slots,
                                        uint32_t n, uint32_t k) {
    std::vector<TopKItem> items;
    items.reserve(n);
    for (uint32_t i = 0u; i < n; i++) {
        if (slots[i] == CTX_V6_INVALID_SLOT) continue;
        items.push_back({scores[i], pos[i], slots[i]});
    }
    auto cmp = [](const TopKItem& a, const TopKItem& b) {
        if (a.score != b.score) return a.score > b.score;
        return a.pos < b.pos;
    };
    const uint32_t take = std::min<uint32_t>(k, uint32_t(items.size()));
    if (take < items.size()) {
        std::nth_element(items.begin(), items.begin() + take, items.end(), cmp);
        items.resize(take);
    }
    std::sort(items.begin(), items.end(), cmp);
    std::vector<uint32_t> out(take);
    for (uint32_t i = 0u; i < take; i++) out[i] = items[i].slot;
    return out;
}

template <typename Kernel>
void occupancy_line(const char* name, Kernel kernel, int threads) {
    cudaFuncAttributes fa{};
    int blocks = 0;
    CK(cudaFuncGetAttributes(&fa, kernel));
    CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel, threads, 0));
    std::printf("  %-52s %3d regs %6zu B smem %d blocks/SM (%d thr)\n",
                name, fa.numRegs, fa.sharedSizeBytes, blocks, threads);
}

struct SeqCase {
    uint32_t rows;
    uint32_t committed_kv_len;
    bool with_staged;
    bool with_mask;
    bool with_dead_page = false;
};

struct DsaCase {
    const char* name;
    std::vector<SeqCase> seqs;
};

struct Summary {
    uint32_t cases = 0u, fails = 0u, cells = 0u, faster = 0u;
    double worst_rel_l2 = 0.0;
};

void run_case(const DsaCase& c, uint32_t runs, L2Flusher& fl, Rng& rng, Summary& sum) {
    DevArena a;
    uint32_t total_rows = 0u, total_phys_pages = 0u, max_blks = 0u;
    for (const auto& s : c.seqs) {
        total_rows += s.rows;
        const uint32_t np = (s.committed_kv_len + CTX_V6_PAGE_TOKENS - 1u) / CTX_V6_PAGE_TOKENS;
        total_phys_pages += np;
        const uint32_t st_b = s.with_staged ? ((s.rows + CTX_V6_PAGE_TOKENS - 1u) / CTX_V6_PAGE_TOKENS) : 0u;
        max_blks = std::max(max_blks, np + st_b);
    }
    const uint32_t cap = max_blks * CTX_V6_PAGE_TOKENS;
    const uint64_t stride = uint64_t(CTX_V6_PAGE_TOKENS) * CTX_V6_DSA_DIM;

    std::vector<uint16_t> h_pages(size_t(std::max(total_phys_pages, 1u)) * stride);
    fill_bf16(h_pages, rng, 0.35f);
    auto* d_pages = reinterpret_cast<const __nv_bfloat16*>(a.upload(h_pages));

    std::vector<uint16_t> h_q(size_t(total_rows) * CTX_V6_DSA_HEADS * CTX_V6_DSA_DIM);
    std::vector<uint16_t> h_w(size_t(total_rows) * CTX_V6_DSA_HEADS);
    fill_bf16(h_q, rng, 0.35f);
    for (auto& x : h_w) x = f32_to_bf16(0.5f + rng.uniform_signed(0.4f));
    auto* d_q = reinterpret_cast<const __nv_bfloat16*>(a.upload(h_q));
    auto* d_w = reinterpret_cast<const __nv_bfloat16*>(a.upload(h_w));

    std::vector<CtxV6BatchDsaSeqDesc> h_descs;
    std::vector<uint32_t> h_rmap(total_rows);
    std::vector<uint32_t> row_valid_keys(total_rows, 0u);
    std::vector<int32_t>  row_dead_blk(total_rows, -1);
    uint32_t row_cur = 0u, phys_cur = 0u;
    for (uint32_t si = 0u; si < c.seqs.size(); si++) {
        const auto& s = c.seqs[si];
        const uint32_t np = (s.committed_kv_len + CTX_V6_PAGE_TOKENS - 1u) / CTX_V6_PAGE_TOKENS;
        const uint32_t st_b = s.with_staged ? ((s.rows + CTX_V6_PAGE_TOKENS - 1u) / CTX_V6_PAGE_TOKENS) : 0u;
        std::vector<uint32_t> pt(std::max(np, 1u), CTX_V6_INVALID_SLOT);
        std::vector<uint32_t> own(np);
        for (uint32_t i = 0u; i < np; i++) {
            pt[i]  = phys_cur + (np - 1u - i);
            own[i] = i;
        }
        int32_t dead_blk = -1;
        if (s.with_dead_page && np >= 2u) {
            pt[1] = CTX_V6_INVALID_SLOT;  // Exercises whole-page live_end == 0 path
            dead_blk = 1;
        }
        phys_cur += np;
        CtxV6BatchDsaSeqDesc d{};
        d.d_local_page_table    = a.upload(pt);
        d.d_owned_logical_pages = np ? a.upload(own) : nullptr;
        d.row_start             = row_cur;
        d.row_count             = s.rows;
        d.max_logical_pages     = np;
        d.num_owned_pages       = np;
        d.committed_kv_len      = s.committed_kv_len;
        d.need_dsa              = 1u;
        if (s.with_staged) {
            std::vector<uint16_t> h_st(size_t(s.rows) * CTX_V6_DSA_DIM);
            fill_bf16(h_st, rng, 0.35f);
            d.d_stage_dsa    = reinterpret_cast<const __nv_bfloat16*>(a.upload(h_st));
            d.staged_count   = s.rows;
            d.include_staged = 1u;
            if (s.with_mask) {
                std::vector<uint32_t> am(s.rows), dep(s.rows);
                for (uint32_t r = 0u; r < s.rows; r++) {
                    am[r]  = (1u << r) | 1u;
                    dep[r] = r;
                }
                d.d_ancestor_mask = a.upload(am);
                d.d_node_depths   = a.upload(dep);
            }
        }
        h_descs.push_back(d);
        for (uint32_t r = 0u; r < s.rows; r++) {
            h_rmap[row_cur + r]         = si;
            row_valid_keys[row_cur + r] = (np + st_b) * CTX_V6_PAGE_TOKENS;
            row_dead_blk[row_cur + r]   = dead_blk;
        }
        row_cur += s.rows;
    }

    auto* d_descs = a.upload(h_descs);
    auto* d_rmap  = a.upload(h_rmap);
    const size_t n_out = size_t(total_rows) * cap;
    auto* d_sc0  = a.alloc<float>(n_out);
    auto* d_pos0 = a.alloc<uint32_t>(n_out);
    auto* d_sl0  = a.alloc<uint32_t>(n_out);
    auto* d_sc1  = a.alloc<float>(n_out);
    auto* d_pos1 = a.alloc<uint32_t>(n_out);
    auto* d_sl1  = a.alloc<uint32_t>(n_out);
    CK(cudaMemset(d_sc0,  0x7F, n_out * 4u));
    CK(cudaMemset(d_pos0, 0xCC, n_out * 4u));
    CK(cudaMemset(d_sl0,  0xCC, n_out * 4u));
    CK(cudaMemset(d_sc1,  0x7F, n_out * 4u));
    CK(cudaMemset(d_pos1, 0xAA, n_out * 4u));
    CK(cudaMemset(d_sl1,  0xAA, n_out * 4u));

    CtxV6BatchDsaSeqDesc dummy{};
    dim3 g(max_blks, total_rows);
    ab_dsa::dsa_strided_batched_score_kernel<true, false, true><<<g, 256>>>(
        d_pages, stride, std::max(total_phys_pages, 1u), d_descs, d_rmap, uint32_t(h_descs.size()),
        dummy, d_q, d_w, nullptr, total_rows, cap, d_sc0, d_pos0, d_sl0);
    ab_dsa::dsa_strided_tc_score_kernel<true><<<g, 128>>>(
        d_pages, stride, std::max(total_phys_pages, 1u), d_descs, d_rmap, uint32_t(h_descs.size()),
        dummy, d_q, d_w, nullptr, total_rows, cap, d_sc1, d_pos1, d_sl1);
    CK(cudaDeviceSynchronize());

    std::vector<float> sc0(n_out), sc1(n_out);
    std::vector<uint32_t> pos0(n_out), pos1(n_out), sl0(n_out), sl1(n_out);
    CK(cudaMemcpy(sc0.data(), d_sc0, n_out * 4u, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(sc1.data(), d_sc1, n_out * 4u, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(pos0.data(), d_pos0, n_out * 4u, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(pos1.data(), d_pos1, n_out * 4u, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(sl0.data(), d_sl0, n_out * 4u, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(sl1.data(), d_sl1, n_out * 4u, cudaMemcpyDeviceToHost));

    uint64_t meta_diffs = 0u, nonfin = 0u;
    double num = 0.0, den = 0.0, max_abs = 0.0;
    for (uint32_t r = 0u; r < total_rows; r++) {
        const size_t off = size_t(r) * cap;
        const uint32_t lim = std::min(row_valid_keys[r], cap);
        for (uint32_t k = 0u; k < lim; k++) {
            const size_t i = off + k;
            if (pos0[i] != pos1[i] || sl0[i] != sl1[i]) meta_diffs++;
            if (sl0[i] == CTX_V6_INVALID_SLOT) {
                if (sc0[i] != -FLT_MAX || sc1[i] != -FLT_MAX) meta_diffs++;
                continue;
            }
            if (!std::isfinite(sc0[i]) || !std::isfinite(sc1[i])) {
                nonfin++;
                continue;
            }
            const double d = double(sc1[i]) - double(sc0[i]);
            num += d * d;
            den += double(sc0[i]) * double(sc0[i]);
            max_abs = std::max(max_abs, std::fabs(d));
        }
        if (row_dead_blk[r] >= 0) {
            const uint32_t k0 = uint32_t(row_dead_blk[r]) * CTX_V6_PAGE_TOKENS;
            for (uint32_t k = k0; k < k0 + CTX_V6_PAGE_TOKENS && k < lim; k++) {
                const size_t i = off + k;
                if (sc1[i] != -FLT_MAX || pos1[i] != CTX_V6_INVALID_SLOT || sl1[i] != CTX_V6_INVALID_SLOT) {
                    meta_diffs++;
                }
            }
        }
    }
    const double rel_l2 = (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);

    // Measure exact Top-2048 set changes per row (only over each row's active blocks, and only when finite).
    uint32_t rows_changed = 0u, max_symdiff = 0u;
    double sum_symdiff = 0.0;
    if (nonfin == 0u) {
        for (uint32_t r = 0u; r < total_rows; r++) {
            const size_t off = size_t(r) * cap;
            const uint32_t lim = std::min(row_valid_keys[r], cap);
            auto t0 = select_topk_slots(sc0.data() + off, pos0.data() + off, sl0.data() + off, lim, CTX_V6_DSA_KEEP);
            auto t1 = select_topk_slots(sc1.data() + off, pos1.data() + off, sl1.data() + off, lim, CTX_V6_DSA_KEEP);
            std::unordered_set<uint32_t> s0(t0.begin(), t0.end());
            uint32_t overlap = 0u;
            for (uint32_t x : t1) overlap += s0.count(x) ? 1u : 0u;
            const uint32_t diff = uint32_t(t0.size()) - overlap;
            if (diff > 0u) rows_changed++;
            sum_symdiff += double(diff);
            max_symdiff = std::max(max_symdiff, diff);
        }
    }

    auto launch = [&](int v) {
        if (v == 0) {
            ab_dsa::dsa_strided_batched_score_kernel<true, false, true><<<g, 256>>>(
                d_pages, stride, std::max(total_phys_pages, 1u), d_descs, d_rmap, uint32_t(h_descs.size()),
                dummy, d_q, d_w, nullptr, total_rows, cap, d_sc0, d_pos0, d_sl0);
        } else {
            ab_dsa::dsa_strided_tc_score_kernel<true><<<g, 128>>>(
                d_pages, stride, std::max(total_phys_pages, 1u), d_descs, d_rmap, uint32_t(h_descs.size()),
                dummy, d_q, d_w, nullptr, total_rows, cap, d_sc1, d_pos1, d_sl1);
        }
    };
    Stats warm[2], cold[2];
    time_ab(launch, runs, false, fl, warm);
    time_ab(launch, runs, true, fl, cold);

    const bool ok = (meta_diffs == 0u) && (nonfin == 0u) && (rel_l2 <= 0.02);
    sum.cases++;
    if (!ok) sum.fails++;
    sum.worst_rel_l2 = std::max(sum.worst_rel_l2, rel_l2);
    std::printf("  %-36s rel_l2=%.5f max_abs=%.5f meta_diff=%llu topk_chg=%u/%u rows (avg %.2f max %u / 2048) %s\n",
                c.name, rel_l2, max_abs, (unsigned long long)meta_diffs,
                rows_changed, total_rows, sum_symdiff / double(total_rows), max_symdiff, ok ? "OK" : "FAIL");
    auto line = [&](const char* l2, const Stats s[2]) {
        const float spread = std::max(s[0].p75 - s[0].p25, s[1].p75 - s[1].p25);
        const bool win = (s[0].med - s[1].med) > spread;
        std::printf("  %-36s %s tree %8.2f us [%7.2f..%7.2f]  tc %8.2f us [%7.2f..%7.2f]  delta %+6.2f%%  %s\n",
                    c.name, l2, s[0].med, s[0].p25, s[0].p75, s[1].med, s[1].p25, s[1].p75,
                    100.0 * (s[1].med - s[0].med) / std::max(s[0].med, 1e-3f), win ? "faster" : "not-faster");
        return win;
    };
    sum.cells += 2u;
    sum.faster += (line("warm", warm) ? 1u : 0u) + (line("cold", cold) ? 1u : 0u);
}

}  // namespace

int main(int argc, char** argv) {
    const uint32_t runs = (argc > 1) ? uint32_t(std::max(9, std::atoi(argv[1]))) : 15u;
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("Device 0: %s (sm_%d%d, %d SMs, L2 %d KiB, %zu KiB smem/SM), %u timed runs after %u warm-ups, ABBA\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                prop.l2CacheSize >> 10, prop.sharedMemPerMultiprocessor >> 10, runs, WARMUPS);
    std::printf("Kernel attributes:\n");
    occupancy_line("dsa_strided_batched_score_kernel TREE", ab_dsa::dsa_strided_batched_score_kernel<true, false, true>, 256);
    occupancy_line("dsa_strided_tc_score_kernel TC",        ab_dsa::dsa_strided_tc_score_kernel<true>, 128);

    L2Flusher fl;
    fl.init();
    Rng rng(303);
    const DsaCase cases[] = {
        {"rows=6  kv=32768  (ref 40 us)",   {{6u, 32768u, true, true}}},
        {"rows=6  kv=49152",                {{6u, 49152u, true, true}}},
        {"rows=6  kv=65536",                {{6u, 65536u, true, true}}},
        {"rows=6  kv=98304",                {{6u, 98304u, true, true}}},
        {"rows=6  kv=131072 (ref 115 us)",  {{6u, 131072u, true, true}}},
        {"rows=16 kv=32768",                {{16u, 32768u, true, false}}},
        {"C=4 4x4 mixed + dead page + tail", {{4u, 4096u, true, true, true}, {4u, 16421u, true, false, false},
                                              {4u, 32768u, false, false, false}, {4u, 37u, true, true, false}}},
    };
    Summary sum{};
    for (const auto& c : cases) run_case(c, runs, fl, rng, sum);
    std::printf("\nSUMMARY KIMI_TURBO_DSA_TC: %u cases (%u failed), worst rel_l2=%.5f, faster in %u/%u cells\n",
                sum.cases, sum.fails, sum.worst_rel_l2, sum.faster, sum.cells);
    return (sum.fails == 0u) ? 0 : 1;
}
