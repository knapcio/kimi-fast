// test_ctx_v6_mla_tc_ab.cu — one-GPU A/B of KIMI_TURBO_MLA_TC (BF16 Tensor Core MLA) against exact 16-key
// tiled MLA (<false, true>, KIMI_MLA_KEY_TILES=1) in one binary across all 7 absorbed MLA kernels:
//   - ctx_v6/tree_mla_paged.cu (5 kernels): gathered_batched, tree_paged_batched, tree_paged,
//     tree_paged_local_partial, gathered
//   - src/kernels_kda_mla.cu (2 kernels): kimi_mla_shared_kv_splitk, kimi_mla_prefill_causal
//
// For every serving shape and edge case (partial tail tiles, skipped/invalid slots, all-invalid tiles,
// 0-key empty shard, split-K merges), prints relative L2 error, max abs error, cosine similarity (informational
// for --turbo; fails on NaN/Inf or excessive drift) and ABBA-interleaved per-launch microseconds (median of 15
// after 3 warm-ups, warm and cold L2), plus registers / SMEM / resident blocks per SM.
//
// Build & run:
//   make -C ctx_v6 test_ctx_v6_mla_tc_ab && ./ctx_v6/test_ctx_v6_mla_tc_ab [runs (default 15)]
#define KIMI_MLA_TC_AB_TEST 1

#include "kimi_ctx_v6.h"
#include "ctx_v6_bounds.cuh"
#include "kimi_mla_smem.cuh"
#include "kimi_mla_key_tiles.cuh"
#include "kimi_mla_tc.cuh"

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

namespace ab_mla {
#include "tree_mla_paged.cu"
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

float bf16_to_f32(uint16_t b) {
    uint32_t u = uint32_t(b) << 16u;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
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

struct ErrMetrics {
    double rel_l2 = 0.0;
    double max_abs = 0.0;
    double cos_sim = 1.0;
    uint64_t nonfinite = 0u;
};

ErrMetrics compare_bf16(const std::vector<uint16_t>& ref, const std::vector<uint16_t>& got) {
    ErrMetrics e{};
    double num = 0.0, den_r = 0.0, den_g = 0.0, dot = 0.0;
    for (size_t i = 0; i < ref.size(); i++) {
        const float r = bf16_to_f32(ref[i]);
        const float g = bf16_to_f32(got[i]);
        if (!std::isfinite(r) || !std::isfinite(g)) {
            e.nonfinite++;
            continue;
        }
        const double d = double(g) - double(r);
        num   += d * d;
        den_r += double(r) * double(r);
        den_g += double(g) * double(g);
        dot   += double(r) * double(g);
        e.max_abs = std::max(e.max_abs, std::fabs(d));
    }
    e.rel_l2  = (den_r > 0.0) ? std::sqrt(num / den_r) : std::sqrt(num);
    e.cos_sim = (den_r > 0.0 && den_g > 0.0) ? (dot / std::sqrt(den_r * den_g)) : 1.0;
    return e;
}

ErrMetrics compare_f32(const std::vector<float>& ref, const std::vector<float>& got) {
    ErrMetrics e{};
    double num = 0.0, den_r = 0.0, den_g = 0.0, dot = 0.0;
    for (size_t i = 0; i < ref.size(); i++) {
        const float r = ref[i], g = got[i];
        if (std::isinf(r) && std::isinf(g) && std::signbit(r) == std::signbit(g)) continue;
        if (!std::isfinite(r) || !std::isfinite(g)) {
            e.nonfinite++;
            continue;
        }
        const double d = double(g) - double(r);
        num   += d * d;
        den_r += double(r) * double(r);
        den_g += double(g) * double(g);
        dot   += double(r) * double(g);
        e.max_abs = std::max(e.max_abs, std::fabs(d));
    }
    e.rel_l2  = (den_r > 0.0) ? std::sqrt(num / den_r) : std::sqrt(num);
    e.cos_sim = (den_r > 0.0 && den_g > 0.0) ? (dot / std::sqrt(den_r * den_g)) : 1.0;
    return e;
}

struct Summary {
    uint32_t cases = 0u;
    uint32_t fails = 0u;
    uint32_t cells = 0u;
    uint32_t faster = 0u;
    double worst_rel_l2 = 0.0;
};

void report_case(const char* tag, const char* shape, const ErrMetrics& err,
                 const Stats warm[2], const Stats cold[2], Summary& sum, double rel_limit = 0.025) {
    const bool ok = (err.nonfinite == 0u) && (err.rel_l2 <= rel_limit);
    sum.cases++;
    if (!ok) sum.fails++;
    sum.worst_rel_l2 = std::max(sum.worst_rel_l2, err.rel_l2);
    std::printf("  %-10s %-44s rel_l2=%.5f max_abs=%.5f cos=%.6f nonfin=%llu %s\n",
                tag, shape, err.rel_l2, err.max_abs, err.cos_sim,
                (unsigned long long)err.nonfinite, ok ? "OK" : "FAIL");
    auto line = [&](const char* l2, const Stats s[2]) {
        const float spread = std::max(s[0].p75 - s[0].p25, s[1].p75 - s[1].p25);
        const bool win = (s[0].med - s[1].med) > spread;
        std::printf("  %-10s %-44s %s tiled %8.2f us [%7.2f..%7.2f]  tc %8.2f us [%7.2f..%7.2f]  delta %+6.2f%%  %s\n",
                    tag, shape, l2, s[0].med, s[0].p25, s[0].p75, s[1].med, s[1].p25, s[1].p75,
                    100.0 * (s[1].med - s[0].med) / std::max(s[0].med, 1e-3f), win ? "faster" : "not-faster");
        return win;
    };
    sum.cells += 2u;
    sum.faster += (line("warm", warm) ? 1u : 0u) + (line("cold", cold) ? 1u : 0u);
}

template <typename Kernel>
void occupancy_line(const char* name, Kernel kernel) {
    cudaFuncAttributes fa{};
    int blocks = 0;
    CK(cudaFuncGetAttributes(&fa, kernel));
    CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel, 256, 0));
    std::printf("  %-52s %3d regs %6zu B smem %d blocks/SM\n", name, fa.numRegs, fa.sharedSizeBytes, blocks);
}

void print_occupancy() {
    std::printf("Kernel attributes (256 threads/block):\n");
    occupancy_line("mla_gathered_batched_splitk TILES", ab_mla::mla_gathered_batched_splitk_kernel<false, true>);
    occupancy_line("mla_gathered_batched_splitk TC",    ab_mla::mla_gathered_batched_splitk_tc_kernel);
    occupancy_line("mla_tree_paged_batched_splitk TILES", ab_mla::mla_tree_paged_batched_splitk_kernel<false, true>);
    occupancy_line("mla_tree_paged_batched_splitk TC",    ab_mla::mla_tree_paged_batched_splitk_tc_kernel);
    occupancy_line("mla_tree_paged_splitk TILES", ab_mla::mla_tree_paged_splitk_kernel<false, true>);
    occupancy_line("mla_tree_paged_splitk TC",    ab_mla::mla_tree_paged_splitk_tc_kernel);
    occupancy_line("mla_tree_paged_local_partial TILES", ab_mla::mla_tree_paged_local_partial_splitk_kernel<false, true>);
    occupancy_line("mla_tree_paged_local_partial TC",    ab_mla::mla_tree_paged_local_partial_splitk_tc_kernel);
    occupancy_line("mla_gathered_splitk TILES", ab_mla::mla_gathered_splitk_kernel<false, true>);
    occupancy_line("mla_gathered_splitk TC",    ab_mla::mla_gathered_splitk_tc_kernel);
    occupancy_line("kimi_mla_shared_kv_splitk TILES", kimi::kimi_mla_shared_kv_splitk_kernel<false, true>);
    occupancy_line("kimi_mla_shared_kv_splitk TC",    kimi::kimi_mla_shared_kv_splitk_tc_kernel);
    occupancy_line("kimi_mla_prefill_causal TILES", kimi::kimi_mla_prefill_causal_kernel<false, true>);
    occupancy_line("kimi_mla_prefill_causal TC",    kimi::kimi_mla_prefill_causal_tc_kernel);
}

void run_gathered_batched(uint32_t runs, L2Flusher& fl, Summary& sum) {
    struct Spec { const char* name; uint32_t rows; uint32_t keys; uint32_t splits; bool all_invalid_tile; };
    const Spec specs[] = {
        {"rows=6  keys=2048 splits=8 (ref 121us)", 6u, 2048u, 8u, false},
        {"rows=16 keys=2048 splits=8",             16u, 2048u, 8u, false},
        {"rows=6  keys=512  splits=4",              6u,  512u, 4u, false},
        {"rows=6  keys=37   splits=1 (tail+inv)",   6u,   37u, 1u, true},
    };
    Rng rng(101);
    for (const auto& sp : specs) {
        DevArena a;
        const uint32_t keep_k = std::max(sp.keys, 64u);
        const uint32_t pool = sp.keys + 32u;
        std::vector<uint16_t> h_qa(size_t(sp.rows) * 16u * 512u), h_qp(size_t(sp.rows) * 16u * 64u);
        std::vector<uint16_t> h_kv(size_t(pool) * CTX_V6_MLA_DIM), h_stage(size_t(sp.rows) * CTX_V6_MLA_DIM);
        fill_bf16(h_qa, rng, 0.25f); fill_bf16(h_qp, rng, 0.25f);
        fill_bf16(h_kv, rng, 0.25f); fill_bf16(h_stage, rng, 0.25f);
        if (sp.all_invalid_tile) {
            // Put NaN in unused pool slots to verify invalid keys never leak into P*V!
            for (uint32_t i = 0u; i < CTX_V6_MLA_DIM; i++) h_kv[i] = 0x7FC0u;
        }
        std::vector<uint32_t> slots(size_t(sp.rows) * keep_k, CTX_V6_INVALID_SLOT);
        std::vector<uint32_t> counts(sp.rows, sp.keys);
        for (uint32_t r = 0u; r < sp.rows; r++) {
            for (uint32_t k = 0u; k < sp.keys; k++) {
                if (sp.all_invalid_tile && k >= 16u && k < 32u) {
                    slots[size_t(r) * keep_k + k] = CTX_V6_INVALID_SLOT;
                } else if (k + 1u == sp.keys) {
                    slots[size_t(r) * keep_k + k] = CTX_V6_STAGED_BIT | r;
                } else {
                    slots[size_t(r) * keep_k + k] = 1u + ((k + r * 3u) % (pool - 1u));
                }
            }
        }
        CtxV6BatchGatheredSeqDesc desc{};
        desc.d_kv_base        = reinterpret_cast<const __nv_bfloat16*>(a.upload(h_kv));
        desc.d_stage_mla      = reinterpret_cast<const __nv_bfloat16*>(a.upload(h_stage));
        desc.d_topk_slots     = a.upload(slots);
        desc.d_topk_counts    = a.upload(counts);
        desc.row_start        = 0u;
        desc.row_count        = sp.rows;
        desc.committed_kv_len = pool;
        desc.staged_mla_count = sp.rows;
        desc.keep_k           = keep_k;
        desc.mode             = CTX_V6_GATH_UNIQUE_INDEXED;
        std::vector<CtxV6BatchGatheredSeqDesc> h_descs = {desc};
        std::vector<uint32_t> rmap(sp.rows, 0u);
        auto* d_descs = a.upload(h_descs);
        auto* d_rmap  = a.upload(rmap);
        auto* d_qa    = reinterpret_cast<const __nv_bfloat16*>(a.upload(h_qa));
        auto* d_qp    = reinterpret_cast<const __nv_bfloat16*>(a.upload(h_qp));
        auto* d_out0  = a.alloc<__nv_bfloat16>(size_t(sp.rows) * 16u * 512u);
        auto* d_out1  = a.alloc<__nv_bfloat16>(size_t(sp.rows) * 16u * 512u);
        auto* d_pacc0 = a.alloc<float>(size_t(sp.rows) * sp.splits * 16u * 512u);
        auto* d_pml0  = a.alloc<float>(size_t(sp.rows) * sp.splits * 16u * 2u);
        auto* d_pacc1 = a.alloc<float>(size_t(sp.rows) * sp.splits * 16u * 512u);
        auto* d_pml1  = a.alloc<float>(size_t(sp.rows) * sp.splits * 16u * 2u);
        CK(cudaMemset(d_pacc0, 0x7F, size_t(sp.rows) * sp.splits * 16u * 512u * 4u));
        CK(cudaMemset(d_pml0,  0x7F, size_t(sp.rows) * sp.splits * 16u * 2u * 4u));
        CK(cudaMemset(d_pacc1, 0xFF, size_t(sp.rows) * sp.splits * 16u * 512u * 4u));
        CK(cudaMemset(d_pml1,  0xFF, size_t(sp.rows) * sp.splits * 16u * 2u * 4u));

        auto run_v = [&](int v, __nv_bfloat16* dst) {
            dim3 g(sp.splits, sp.rows);
            float* pa = v ? d_pacc1 : d_pacc0;
            float* pm = v ? d_pml1  : d_pml0;
            if (v == 0) {
                ab_mla::mla_gathered_batched_splitk_kernel<false, true><<<g, 256>>>(
                    d_qa, d_qp, d_descs, d_rmap, 1u, sp.rows, dst, pa, pm);
            } else {
                ab_mla::mla_gathered_batched_splitk_tc_kernel<<<g, 256>>>(
                    d_qa, d_qp, d_descs, d_rmap, 1u, sp.rows, dst, pa, pm);
            }
            if (sp.splits > 1u) {
                ab_mla::mla_splitk_merge_kernel<<<dim3(16u, sp.rows), 256>>>(pa, pm, sp.splits, sp.rows, dst);
            }
        };
        run_v(0, d_out0);
        run_v(1, d_out1);
        CK(cudaDeviceSynchronize());
        std::vector<uint16_t> o0(size_t(sp.rows) * 16u * 512u), o1(o0.size());
        CK(cudaMemcpy(o0.data(), d_out0, o0.size() * 2u, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(o1.data(), d_out1, o1.size() * 2u, cudaMemcpyDeviceToHost));
        ErrMetrics err = compare_bf16(o0, o1);

        auto launch_only = [&](int v) {
            dim3 g(sp.splits, sp.rows);
            if (v == 0) {
                ab_mla::mla_gathered_batched_splitk_kernel<false, true><<<g, 256>>>(
                    d_qa, d_qp, d_descs, d_rmap, 1u, sp.rows, d_out0, d_pacc0, d_pml0);
            } else {
                ab_mla::mla_gathered_batched_splitk_tc_kernel<<<g, 256>>>(
                    d_qa, d_qp, d_descs, d_rmap, 1u, sp.rows, d_out1, d_pacc1, d_pml1);
            }
        };
        Stats warm[2], cold[2];
        time_ab(launch_only, runs, false, fl, warm);
        time_ab(launch_only, runs, true, fl, cold);
        report_case("ctx-gb", sp.name, err, warm, cold, sum);
    }
}

void run_paged_and_static(uint32_t runs, L2Flusher& fl, Summary& sum) {
    Rng rng(202);
    // 1. ctx_v6 mla_tree_paged_splitk_kernel (6 rows x 2048 keys, splits=8)
    {
        DevArena a;
        const uint32_t M = 6u, kv_len = 2048u, splits = 8u;
        const uint32_t n_pages = (kv_len + CTX_V6_PAGE_TOKENS - 1u) / CTX_V6_PAGE_TOKENS;
        std::vector<uint16_t> h_qa(size_t(M) * 16u * 512u), h_qp(size_t(M) * 16u * 64u);
        std::vector<uint16_t> h_pages(size_t(n_pages) * CTX_V6_PAGE_TOKENS * CTX_V6_MLA_DIM);
        std::vector<uint16_t> h_stage(size_t(M) * CTX_V6_MLA_DIM);
        fill_bf16(h_qa, rng, 0.25f); fill_bf16(h_qp, rng, 0.25f);
        fill_bf16(h_pages, rng, 0.25f); fill_bf16(h_stage, rng, 0.25f);
        std::vector<uint32_t> pt(n_pages);
        for (uint32_t i = 0u; i < n_pages; i++) pt[i] = n_pages - 1u - i;
        std::vector<uint32_t> amask(M);
        for (uint32_t r = 0u; r < M; r++) amask[r] = (2u << r) - 1u;

        auto* d_qa    = reinterpret_cast<const __nv_bfloat16*>(a.upload(h_qa));
        auto* d_qp    = reinterpret_cast<const __nv_bfloat16*>(a.upload(h_qp));
        auto* d_pages = reinterpret_cast<const __nv_bfloat16*>(a.upload(h_pages));
        auto* d_stage = reinterpret_cast<const __nv_bfloat16*>(a.upload(h_stage));
        auto* d_pt    = a.upload(pt);
        auto* d_amask = a.upload(amask);
        auto* d_out0  = a.alloc<__nv_bfloat16>(size_t(M) * 16u * 512u);
        auto* d_out1  = a.alloc<__nv_bfloat16>(size_t(M) * 16u * 512u);
        auto* d_pacc0 = a.alloc<float>(size_t(M) * splits * 16u * 512u);
        auto* d_pml0  = a.alloc<float>(size_t(M) * splits * 16u * 2u);
        auto* d_pacc1 = a.alloc<float>(size_t(M) * splits * 16u * 512u);
        auto* d_pml1  = a.alloc<float>(size_t(M) * splits * 16u * 2u);
        CK(cudaMemset(d_pacc0, 0x7F, size_t(M) * splits * 16u * 512u * 4u));
        CK(cudaMemset(d_pml0,  0x7F, size_t(M) * splits * 16u * 2u * 4u));
        CK(cudaMemset(d_pacc1, 0xFF, size_t(M) * splits * 16u * 512u * 4u));
        CK(cudaMemset(d_pml1,  0xFF, size_t(M) * splits * 16u * 2u * 4u));
        const uint64_t stride = uint64_t(CTX_V6_PAGE_TOKENS) * CTX_V6_MLA_DIM;

        auto run_v = [&](int v, __nv_bfloat16* dst) {
            dim3 g(splits, M);
            float* pa = v ? d_pacc1 : d_pacc0;
            float* pm = v ? d_pml1  : d_pml0;
            if (v == 0) {
                ab_mla::mla_tree_paged_splitk_kernel<false, true><<<g, 256>>>(
                    d_qa, d_qp, d_pages, stride, d_pt, n_pages, d_stage, M, kv_len,
                    d_amask, nullptr, nullptr, 0u, M, dst, pa, pm);
            } else {
                ab_mla::mla_tree_paged_splitk_tc_kernel<<<g, 256>>>(
                    d_qa, d_qp, d_pages, stride, d_pt, n_pages, d_stage, M, kv_len,
                    d_amask, nullptr, nullptr, 0u, M, dst, pa, pm);
            }
            ab_mla::mla_splitk_merge_kernel<<<dim3(16u, M), 256>>>(pa, pm, splits, M, dst);
        };
        run_v(0, d_out0); run_v(1, d_out1); CK(cudaDeviceSynchronize());
        std::vector<uint16_t> o0(size_t(M) * 16u * 512u), o1(o0.size());
        CK(cudaMemcpy(o0.data(), d_out0, o0.size() * 2u, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(o1.data(), d_out1, o1.size() * 2u, cudaMemcpyDeviceToHost));
        ErrMetrics err = compare_bf16(o0, o1);
        auto launch_only = [&](int v) {
            dim3 g(splits, M);
            if (v == 0) {
                ab_mla::mla_tree_paged_splitk_kernel<false, true><<<g, 256>>>(
                    d_qa, d_qp, d_pages, stride, d_pt, n_pages, d_stage, M, kv_len,
                    d_amask, nullptr, nullptr, 0u, M, d_out0, d_pacc0, d_pml0);
            } else {
                ab_mla::mla_tree_paged_splitk_tc_kernel<<<g, 256>>>(
                    d_qa, d_qp, d_pages, stride, d_pt, n_pages, d_stage, M, kv_len,
                    d_amask, nullptr, nullptr, 0u, M, d_out1, d_pacc1, d_pml1);
            }
        };
        Stats warm[2], cold[2];
        time_ab(launch_only, runs, false, fl, warm);
        time_ab(launch_only, runs, true, fl, cold);
        report_case("ctx-tree", "rows=6  kv=2048+staged splits=8", err, warm, cold, sum);
    }

    // 2. ctx_v6 mla_tree_paged_local_partial_splitk_kernel (incl. empty shard test)
    {
        DevArena a;
        const uint32_t M = 6u, kv_len = 2048u, splits = 8u;
        const uint32_t n_pages = kv_len / CTX_V6_PAGE_TOKENS;
        std::vector<uint16_t> h_qa(size_t(M) * 16u * 512u), h_qp(size_t(M) * 16u * 64u);
        std::vector<uint16_t> h_pages(size_t(n_pages) * CTX_V6_PAGE_TOKENS * CTX_V6_MLA_DIM);
        fill_bf16(h_qa, rng, 0.25f); fill_bf16(h_qp, rng, 0.25f); fill_bf16(h_pages, rng, 0.25f);
        std::vector<uint32_t> pt(n_pages), owned;
        for (uint32_t i = 0u; i < n_pages; i++) {
            pt[i] = (i % 2u == 0u) ? i : CTX_V6_INVALID_SLOT;
            if (i % 2u == 0u) owned.push_back(i);
        }
        auto* d_qa    = reinterpret_cast<const __nv_bfloat16*>(a.upload(h_qa));
        auto* d_qp    = reinterpret_cast<const __nv_bfloat16*>(a.upload(h_qp));
        auto* d_pages = reinterpret_cast<const __nv_bfloat16*>(a.upload(h_pages));
        auto* d_pt    = a.upload(pt);
        auto* d_owned = a.upload(owned);
        auto* d_pacc0 = a.alloc<float>(size_t(M) * splits * 16u * 512u);
        auto* d_pml0  = a.alloc<float>(size_t(M) * splits * 16u * 2u);
        auto* d_pacc1 = a.alloc<float>(size_t(M) * splits * 16u * 512u);
        auto* d_pml1  = a.alloc<float>(size_t(M) * splits * 16u * 2u);
        CK(cudaMemset(d_pacc0, 0x7F, size_t(M) * splits * 16u * 512u * 4u));
        CK(cudaMemset(d_pml0,  0x7F, size_t(M) * splits * 16u * 2u * 4u));
        CK(cudaMemset(d_pacc1, 0xFF, size_t(M) * splits * 16u * 512u * 4u));
        CK(cudaMemset(d_pml1,  0xFF, size_t(M) * splits * 16u * 2u * 4u));
        auto* d_acc0  = a.alloc<float>(size_t(M) * 16u * 512u);
        auto* d_ml0   = a.alloc<float>(size_t(M) * 16u * 2u);
        auto* d_acc1  = a.alloc<float>(size_t(M) * 16u * 512u);
        auto* d_ml1   = a.alloc<float>(size_t(M) * 16u * 2u);
        const uint64_t stride = uint64_t(CTX_V6_PAGE_TOKENS) * CTX_V6_MLA_DIM;

        auto run_v = [&](int v, float* oacc, float* oml) {
            dim3 g(splits, M);
            float* pa = v ? d_pacc1 : d_pacc0;
            float* pm = v ? d_pml1  : d_pml0;
            if (v == 0) {
                ab_mla::mla_tree_paged_local_partial_splitk_kernel<false, true><<<g, 256>>>(
                    d_qa, d_qp, d_pages, stride, d_pt, d_owned, uint32_t(owned.size()), n_pages,
                    nullptr, 0u, kv_len, 0u, nullptr, nullptr, nullptr, 0u, M, pa, pm);
            } else {
                ab_mla::mla_tree_paged_local_partial_splitk_tc_kernel<<<g, 256>>>(
                    d_qa, d_qp, d_pages, stride, d_pt, d_owned, uint32_t(owned.size()), n_pages,
                    nullptr, 0u, kv_len, 0u, nullptr, nullptr, nullptr, 0u, M, pa, pm);
            }
            ab_mla::mla_splitk_merge_to_f32_kernel<<<dim3(16u, M), 256>>>(pa, pm, splits, M, oacc, oml);
        };
        run_v(0, d_acc0, d_ml0); run_v(1, d_acc1, d_ml1); CK(cudaDeviceSynchronize());
        std::vector<float> a0(size_t(M) * 16u * 512u), a1(a0.size());
        std::vector<float> ml0(size_t(M) * 16u * 2u), ml1(ml0.size());
        CK(cudaMemcpy(a0.data(), d_acc0, a0.size() * 4u, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(a1.data(), d_acc1, a1.size() * 4u, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(ml0.data(), d_ml0, ml0.size() * 4u, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(ml1.data(), d_ml1, ml1.size() * 4u, cudaMemcpyDeviceToHost));
        ErrMetrics err = compare_f32(a0, a1);
        ErrMetrics err_ml = compare_f32(ml0, ml1);
        err.nonfinite += err_ml.nonfinite;
        err.rel_l2 = std::max(err.rel_l2, err_ml.rel_l2);
        err.max_abs = std::max(err.max_abs, err_ml.max_abs);
        // Also verify a genuinely empty local shard (0 owned pages, 0 staged) satisfies acc=0, m=-INF, l=0,
        // and merges cleanly with the nonempty shard via mla_sharded_merge_f32_kernel.
        {
            auto* d_eacc = a.alloc<float>(size_t(M) * 16u * 512u);
            auto* d_eml  = a.alloc<float>(size_t(M) * 16u * 2u);
            CK(cudaMemset(d_eacc, 0x7F, size_t(M) * 16u * 512u * 4u));
            CK(cudaMemset(d_eml,  0x7F, size_t(M) * 16u * 2u * 4u));
            ab_mla::mla_tree_paged_local_partial_splitk_tc_kernel<<<dim3(1u, M), 256>>>(
                d_qa, d_qp, d_pages, stride, d_pt, nullptr, 0u, n_pages,
                nullptr, 0u, kv_len, 0u, nullptr, nullptr, nullptr, 0u, M, d_eacc, d_eml);
            CK(cudaDeviceSynchronize());
            std::vector<float> ea(size_t(M) * 16u * 512u), em(size_t(M) * 16u * 2u);
            CK(cudaMemcpy(ea.data(), d_eacc, ea.size() * 4u, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(em.data(), d_eml,  em.size() * 4u, cudaMemcpyDeviceToHost));
            for (float v : ea) if (v != 0.0f) err.nonfinite++;
            for (size_t i = 0; i < em.size(); i += 2u) {
                if (!(std::isinf(em[i]) && em[i] < 0.0f) || em[i + 1u] != 0.0f) err.nonfinite++;
            }
            // Merge 2 ranks (empty + nonempty) and compare against 1-rank normalized output.
            auto* d_racc = a.alloc<float>(2u * size_t(M) * 16u * 512u);
            auto* d_rml  = a.alloc<float>(2u * size_t(M) * 16u * 2u);
            auto* d_m0   = a.alloc<__nv_bfloat16>(size_t(M) * 16u * 512u);
            auto* d_m1   = a.alloc<__nv_bfloat16>(size_t(M) * 16u * 512u);
            CK(cudaMemcpy(d_racc, d_eacc, ea.size() * 4u, cudaMemcpyDeviceToDevice));
            CK(cudaMemcpy(d_racc + ea.size(), d_acc1, ea.size() * 4u, cudaMemcpyDeviceToDevice));
            CK(cudaMemcpy(d_rml, d_eml, em.size() * 4u, cudaMemcpyDeviceToDevice));
            CK(cudaMemcpy(d_rml + em.size(), d_ml1, em.size() * 4u, cudaMemcpyDeviceToDevice));
            ab_mla::mla_sharded_merge_f32_kernel<<<dim3(16u, M), 256>>>(d_racc, d_rml, 2u, M, 0u, d_m1);
            ab_mla::mla_sharded_merge_f32_kernel<<<dim3(16u, M), 256>>>(d_acc0, d_ml0, 1u, M, 0u, d_m0);
            CK(cudaDeviceSynchronize());
            std::vector<uint16_t> hm0(ea.size()), hm1(ea.size());
            CK(cudaMemcpy(hm0.data(), d_m0, hm0.size() * 2u, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(hm1.data(), d_m1, hm1.size() * 2u, cudaMemcpyDeviceToHost));
            ErrMetrics emrg = compare_bf16(hm0, hm1);
            err.nonfinite += emrg.nonfinite;
            err.rel_l2 = std::max(err.rel_l2, emrg.rel_l2);
        }
        auto launch_only = [&](int v) {
            dim3 g(splits, M);
            if (v == 0) {
                ab_mla::mla_tree_paged_local_partial_splitk_kernel<false, true><<<g, 256>>>(
                    d_qa, d_qp, d_pages, stride, d_pt, d_owned, uint32_t(owned.size()), n_pages,
                    nullptr, 0u, kv_len, 0u, nullptr, nullptr, nullptr, 0u, M, d_pacc0, d_pml0);
            } else {
                ab_mla::mla_tree_paged_local_partial_splitk_tc_kernel<<<g, 256>>>(
                    d_qa, d_qp, d_pages, stride, d_pt, d_owned, uint32_t(owned.size()), n_pages,
                    nullptr, 0u, kv_len, 0u, nullptr, nullptr, nullptr, 0u, M, d_pacc1, d_pml1);
            }
        };
        Stats warm[2], cold[2];
        time_ab(launch_only, runs, false, fl, warm);
        time_ab(launch_only, runs, true, fl, cold);
        report_case("ctx-part", "rows=6  owned=1024 splits=8", err, warm, cold, sum);
    }

    // 3. ctx_v6 mla_tree_paged_batched_splitk_kernel (C=4 mixed)
    {
        DevArena a;
        const uint32_t S = 4u, rps = 4u, total_rows = S * rps, splits = 8u;
        const uint32_t kv_lens[4] = {300u, 900u, 1500u, 2000u};
        const uint32_t max_pages = 8u;
        std::vector<uint16_t> h_qa(size_t(total_rows) * 16u * 512u), h_qp(size_t(total_rows) * 16u * 64u);
        std::vector<uint16_t> h_pages(size_t(max_pages) * CTX_V6_PAGE_TOKENS * CTX_V6_MLA_DIM);
        std::vector<uint16_t> h_stage(size_t(rps) * CTX_V6_MLA_DIM);
        fill_bf16(h_qa, rng, 0.25f); fill_bf16(h_qp, rng, 0.25f);
        fill_bf16(h_pages, rng, 0.25f); fill_bf16(h_stage, rng, 0.25f);
        std::vector<uint32_t> pt(max_pages);
        for (uint32_t i = 0u; i < max_pages; i++) pt[i] = i;
        auto* d_pages = reinterpret_cast<const __nv_bfloat16*>(a.upload(h_pages));
        auto* d_stage = reinterpret_cast<const __nv_bfloat16*>(a.upload(h_stage));
        auto* d_pt    = a.upload(pt);
        std::vector<CtxV6BatchSeqMlaDesc> h_descs(S);
        std::vector<uint32_t> rmap(total_rows);
        for (uint32_t s = 0u; s < S; s++) {
            h_descs[s] = {};
            h_descs[s].d_local_page_table = d_pt;
            h_descs[s].d_stage_mla        = d_stage;
            h_descs[s].row_start          = s * rps;
            h_descs[s].row_count          = rps;
            h_descs[s].max_logical_pages  = max_pages;
            h_descs[s].committed_kv_len   = kv_lens[s];
            h_descs[s].staged_mla_count   = rps;
            h_descs[s].include_staged     = 1u;
            for (uint32_t r = 0u; r < rps; r++) rmap[s * rps + r] = s;
        }
        auto* d_descs = a.upload(h_descs);
        auto* d_rmap  = a.upload(rmap);
        auto* d_qa    = reinterpret_cast<const __nv_bfloat16*>(a.upload(h_qa));
        auto* d_qp    = reinterpret_cast<const __nv_bfloat16*>(a.upload(h_qp));
        auto* d_out0  = a.alloc<__nv_bfloat16>(size_t(total_rows) * 16u * 512u);
        auto* d_out1  = a.alloc<__nv_bfloat16>(size_t(total_rows) * 16u * 512u);
        auto* d_pacc0 = a.alloc<float>(size_t(total_rows) * splits * 16u * 512u);
        auto* d_pml0  = a.alloc<float>(size_t(total_rows) * splits * 16u * 2u);
        auto* d_pacc1 = a.alloc<float>(size_t(total_rows) * splits * 16u * 512u);
        auto* d_pml1  = a.alloc<float>(size_t(total_rows) * splits * 16u * 2u);
        CK(cudaMemset(d_pacc0, 0x7F, size_t(total_rows) * splits * 16u * 512u * 4u));
        CK(cudaMemset(d_pml0,  0x7F, size_t(total_rows) * splits * 16u * 2u * 4u));
        CK(cudaMemset(d_pacc1, 0xFF, size_t(total_rows) * splits * 16u * 512u * 4u));
        CK(cudaMemset(d_pml1,  0xFF, size_t(total_rows) * splits * 16u * 2u * 4u));
        const uint64_t stride = uint64_t(CTX_V6_PAGE_TOKENS) * CTX_V6_MLA_DIM;

        auto run_v = [&](int v, __nv_bfloat16* dst) {
            dim3 g(splits, total_rows);
            float* pa = v ? d_pacc1 : d_pacc0;
            float* pm = v ? d_pml1  : d_pml0;
            if (v == 0) {
                ab_mla::mla_tree_paged_batched_splitk_kernel<false, true><<<g, 256>>>(
                    d_qa, d_qp, d_pages, stride, d_descs, d_rmap, S, total_rows, 0u, dst, pa, pm);
            } else {
                ab_mla::mla_tree_paged_batched_splitk_tc_kernel<<<g, 256>>>(
                    d_qa, d_qp, d_pages, stride, d_descs, d_rmap, S, total_rows, 0u, dst, pa, pm);
            }
            ab_mla::mla_splitk_merge_kernel<<<dim3(16u, total_rows), 256>>>(pa, pm, splits, total_rows, dst);
        };
        run_v(0, d_out0); run_v(1, d_out1); CK(cudaDeviceSynchronize());
        std::vector<uint16_t> o0(size_t(total_rows) * 16u * 512u), o1(o0.size());
        CK(cudaMemcpy(o0.data(), d_out0, o0.size() * 2u, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(o1.data(), d_out1, o1.size() * 2u, cudaMemcpyDeviceToHost));
        ErrMetrics err = compare_bf16(o0, o1);
        auto launch_only = [&](int v) {
            dim3 g(splits, total_rows);
            if (v == 0) {
                ab_mla::mla_tree_paged_batched_splitk_kernel<false, true><<<g, 256>>>(
                    d_qa, d_qp, d_pages, stride, d_descs, d_rmap, S, total_rows, 0u, d_out0, d_pacc0, d_pml0);
            } else {
                ab_mla::mla_tree_paged_batched_splitk_tc_kernel<<<g, 256>>>(
                    d_qa, d_qp, d_pages, stride, d_descs, d_rmap, S, total_rows, 0u, d_out1, d_pacc1, d_pml1);
            }
        };
        Stats warm[2], cold[2];
        time_ab(launch_only, runs, false, fl, warm);
        time_ab(launch_only, runs, true, fl, cold);
        report_case("ctx-pbat", "C=4 4x4 kv=300,900,1500,2000 splits=8", err, warm, cold, sum);
    }

    // 4. ctx_v6 mla_gathered_splitk_kernel (6 rows x 2048 keys, splits=8)
    {
        DevArena a;
        const uint32_t M = 6u, keep_k = 2048u, splits = 8u;
        std::vector<uint16_t> h_qa(size_t(M) * 16u * 512u), h_qp(size_t(M) * 16u * 64u);
        std::vector<uint16_t> h_kv(size_t(M) * keep_k * CTX_V6_MLA_DIM);
        fill_bf16(h_qa, rng, 0.25f); fill_bf16(h_qp, rng, 0.25f); fill_bf16(h_kv, rng, 0.25f);
        std::vector<uint32_t> counts = {2048u, 1500u, 1025u, 513u, 17u, 1u};
        auto* d_qa   = reinterpret_cast<const __nv_bfloat16*>(a.upload(h_qa));
        auto* d_qp   = reinterpret_cast<const __nv_bfloat16*>(a.upload(h_qp));
        auto* d_kv   = reinterpret_cast<const __nv_bfloat16*>(a.upload(h_kv));
        auto* d_cnt  = a.upload(counts);
        auto* d_out0  = a.alloc<__nv_bfloat16>(size_t(M) * 16u * 512u);
        auto* d_out1  = a.alloc<__nv_bfloat16>(size_t(M) * 16u * 512u);
        auto* d_pacc0 = a.alloc<float>(size_t(M) * splits * 16u * 512u);
        auto* d_pml0  = a.alloc<float>(size_t(M) * splits * 16u * 2u);
        auto* d_pacc1 = a.alloc<float>(size_t(M) * splits * 16u * 512u);
        auto* d_pml1  = a.alloc<float>(size_t(M) * splits * 16u * 2u);
        CK(cudaMemset(d_pacc0, 0x7F, size_t(M) * splits * 16u * 512u * 4u));
        CK(cudaMemset(d_pml0,  0x7F, size_t(M) * splits * 16u * 2u * 4u));
        CK(cudaMemset(d_pacc1, 0xFF, size_t(M) * splits * 16u * 512u * 4u));
        CK(cudaMemset(d_pml1,  0xFF, size_t(M) * splits * 16u * 2u * 4u));

        auto run_v = [&](int v, __nv_bfloat16* dst) {
            dim3 g(splits, M);
            float* pa = v ? d_pacc1 : d_pacc0;
            float* pm = v ? d_pml1  : d_pml0;
            if (v == 0) {
                ab_mla::mla_gathered_splitk_kernel<false, true><<<g, 256>>>(
                    d_qa, d_qp, d_kv, d_cnt, keep_k, M, dst, pa, pm);
            } else {
                ab_mla::mla_gathered_splitk_tc_kernel<<<g, 256>>>(
                    d_qa, d_qp, d_kv, d_cnt, keep_k, M, dst, pa, pm);
            }
            ab_mla::mla_splitk_merge_kernel<<<dim3(16u, M), 256>>>(pa, pm, splits, M, dst);
        };
        run_v(0, d_out0); run_v(1, d_out1); CK(cudaDeviceSynchronize());
        std::vector<uint16_t> o0(size_t(M) * 16u * 512u), o1(o0.size());
        CK(cudaMemcpy(o0.data(), d_out0, o0.size() * 2u, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(o1.data(), d_out1, o1.size() * 2u, cudaMemcpyDeviceToHost));
        ErrMetrics err = compare_bf16(o0, o1);
        auto launch_only = [&](int v) {
            dim3 g(splits, M);
            if (v == 0) {
                ab_mla::mla_gathered_splitk_kernel<false, true><<<g, 256>>>(
                    d_qa, d_qp, d_kv, d_cnt, keep_k, M, d_out0, d_pacc0, d_pml0);
            } else {
                ab_mla::mla_gathered_splitk_tc_kernel<<<g, 256>>>(
                    d_qa, d_qp, d_kv, d_cnt, keep_k, M, d_out1, d_pacc1, d_pml1);
            }
        };
        Stats warm[2], cold[2];
        time_ab(launch_only, runs, false, fl, warm);
        time_ab(launch_only, runs, true, fl, cold);
        report_case("ctx-gath", "rows=6  mixed 2048..1 splits=8", err, warm, cold, sum);
    }

    // 5. Static src/kernels_kda_mla.cu: kimi_mla_shared_kv_splitk_kernel (6 rows x 2048 keys)
    {
        DevArena a;
        const uint32_t M = 6u, kv_len = 2048u, splits = 8u;
        std::vector<uint16_t> h_qa(size_t(M) * 16u * 512u), h_qp(size_t(M) * 16u * 64u);
        std::vector<uint16_t> h_kv(size_t(kv_len) * 576u), h_tree(size_t(M) * 576u);
        fill_bf16(h_qa, rng, 0.25f); fill_bf16(h_qp, rng, 0.25f);
        fill_bf16(h_kv, rng, 0.25f); fill_bf16(h_tree, rng, 0.25f);
        auto* d_qa   = reinterpret_cast<const __nv_bfloat16*>(a.upload(h_qa));
        auto* d_qp   = reinterpret_cast<const __nv_bfloat16*>(a.upload(h_qp));
        auto* d_kv   = reinterpret_cast<const __nv_bfloat16*>(a.upload(h_kv));
        auto* d_tree = reinterpret_cast<const __nv_bfloat16*>(a.upload(h_tree));
        auto* d_out0  = a.alloc<__nv_bfloat16>(size_t(M) * 16u * 512u);
        auto* d_out1  = a.alloc<__nv_bfloat16>(size_t(M) * 16u * 512u);
        auto* d_pacc0 = a.alloc<float>(size_t(M) * splits * 16u * 512u);
        auto* d_pml0  = a.alloc<float>(size_t(M) * splits * 16u * 2u);
        auto* d_pacc1 = a.alloc<float>(size_t(M) * splits * 16u * 512u);
        auto* d_pml1  = a.alloc<float>(size_t(M) * splits * 16u * 2u);
        CK(cudaMemset(d_pacc0, 0x7F, size_t(M) * splits * 16u * 512u * 4u));
        CK(cudaMemset(d_pml0,  0x7F, size_t(M) * splits * 16u * 2u * 4u));
        CK(cudaMemset(d_pacc1, 0xFF, size_t(M) * splits * 16u * 512u * 4u));
        CK(cudaMemset(d_pml1,  0xFF, size_t(M) * splits * 16u * 2u * 4u));

        auto run_v = [&](int v, __nv_bfloat16* dst) {
            dim3 g(splits, M);
            float* pa = v ? d_pacc1 : d_pacc0;
            float* pm = v ? d_pml1  : d_pml0;
            if (v == 0) {
                kimi::kimi_mla_shared_kv_splitk_kernel<false, true><<<g, 256>>>(
                    d_qa, d_qp, d_kv, nullptr, kv_len, kv_len, dst, pa, pm, nullptr, M, d_tree);
            } else {
                kimi::kimi_mla_shared_kv_splitk_tc_kernel<<<g, 256>>>(
                    d_qa, d_qp, d_kv, nullptr, kv_len, kv_len, dst, pa, pm, nullptr, M, d_tree);
            }
            kimi::kimi_mla_splitk_merge_kernel<<<dim3(16u, M), 256>>>(pa, pm, splits, dst, nullptr, M);
        };
        run_v(0, d_out0); run_v(1, d_out1); CK(cudaDeviceSynchronize());
        std::vector<uint16_t> o0(size_t(M) * 16u * 512u), o1(o0.size());
        CK(cudaMemcpy(o0.data(), d_out0, o0.size() * 2u, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(o1.data(), d_out1, o1.size() * 2u, cudaMemcpyDeviceToHost));
        ErrMetrics err = compare_bf16(o0, o1);
        auto launch_only = [&](int v) {
            dim3 g(splits, M);
            if (v == 0) {
                kimi::kimi_mla_shared_kv_splitk_kernel<false, true><<<g, 256>>>(
                    d_qa, d_qp, d_kv, nullptr, kv_len, kv_len, d_out0, d_pacc0, d_pml0, nullptr, M, d_tree);
            } else {
                kimi::kimi_mla_shared_kv_splitk_tc_kernel<<<g, 256>>>(
                    d_qa, d_qp, d_kv, nullptr, kv_len, kv_len, d_out1, d_pacc1, d_pml1, nullptr, M, d_tree);
            }
        };
        Stats warm[2], cold[2];
        time_ab(launch_only, runs, false, fl, warm);
        time_ab(launch_only, runs, true, fl, cold);
        report_case("src-dec", "rows=6  kv=2048+tree splits=8", err, warm, cold, sum);
    }

    // 6. Static src/kernels_kda_mla.cu: kimi_mla_prefill_causal_kernel (M=64, start_pos=512)
    {
        DevArena a;
        const uint32_t M = 64u, start_pos = 512u, kv_len = start_pos + M;
        std::vector<uint16_t> h_qa(size_t(M) * 16u * 512u), h_qp(size_t(M) * 16u * 64u);
        std::vector<uint16_t> h_kv(size_t(kv_len) * 576u);
        fill_bf16(h_qa, rng, 0.25f); fill_bf16(h_qp, rng, 0.25f); fill_bf16(h_kv, rng, 0.25f);
        auto* d_qa   = reinterpret_cast<const __nv_bfloat16*>(a.upload(h_qa));
        auto* d_qp   = reinterpret_cast<const __nv_bfloat16*>(a.upload(h_qp));
        auto* d_kv   = reinterpret_cast<const __nv_bfloat16*>(a.upload(h_kv));
        auto* d_out0 = a.alloc<__nv_bfloat16>(size_t(M) * 16u * 512u);
        auto* d_out1 = a.alloc<__nv_bfloat16>(size_t(M) * 16u * 512u);

        kimi::kimi_mla_prefill_causal_kernel<false, true><<<M, 256>>>(d_qa, d_qp, d_kv, start_pos, M, d_out0);
        kimi::kimi_mla_prefill_causal_tc_kernel<<<M, 256>>>(d_qa, d_qp, d_kv, start_pos, M, d_out1);
        CK(cudaDeviceSynchronize());
        std::vector<uint16_t> o0(size_t(M) * 16u * 512u), o1(o0.size());
        CK(cudaMemcpy(o0.data(), d_out0, o0.size() * 2u, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(o1.data(), d_out1, o1.size() * 2u, cudaMemcpyDeviceToHost));
        ErrMetrics err = compare_bf16(o0, o1);
        auto launch_only = [&](int v) {
            if (v == 0) {
                kimi::kimi_mla_prefill_causal_kernel<false, true><<<M, 256>>>(d_qa, d_qp, d_kv, start_pos, M, d_out0);
            } else {
                kimi::kimi_mla_prefill_causal_tc_kernel<<<M, 256>>>(d_qa, d_qp, d_kv, start_pos, M, d_out1);
            }
        };
        Stats warm[2], cold[2];
        time_ab(launch_only, runs, false, fl, warm);
        time_ab(launch_only, runs, true, fl, cold);
        report_case("src-pf", "M=64 start_pos=512 causal", err, warm, cold, sum);
    }
}

}  // namespace

int main(int argc, char** argv) {
    const uint32_t runs = (argc > 1) ? uint32_t(std::max(9, std::atoi(argv[1]))) : 15u;
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("Device 0: %s (sm_%d%d, %d SMs, L2 %d KiB, %zu KiB smem/SM), %u timed runs after %u warm-ups, ABBA\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                prop.l2CacheSize >> 10, prop.sharedMemPerMultiprocessor >> 10, runs, WARMUPS);
    print_occupancy();
    L2Flusher fl;
    fl.init();
    Summary sum{};
    run_gathered_batched(runs, fl, sum);
    run_paged_and_static(runs, fl, sum);
    std::printf("\nSUMMARY KIMI_TURBO_MLA_TC: %u cases (%u failed), worst rel_l2=%.5f, faster in %u/%u cells\n",
                sum.cases, sum.fails, sum.worst_rel_l2, sum.faster, sum.cells);
    return (sum.fails == 0u) ? 0 : 1;
}
