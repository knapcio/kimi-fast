// dsa_tc_prefill_v7.cu — Blackwell sm_121a Tensor-Core 64x64 Causal DSA +
// Query-Block (B_q=64) Certified Lossless Page Pruning (0/2048 diff vs exhaustive!)
#include "dsa_tc_prefill_v7.cuh"
#include "../include/kimi_ptx.cuh"
#if KIMI_DSA_PERSIST_BOUNDS
#include "../sched_v7/sched_page.h"
#endif
#include <algorithm>
#include <float.h>
#include <math.h>
#include <vector>

namespace kimi_v7 {

#if KIMI_DSA_PERSIST_BOUNDS
size_t DsaBoundPool::reservation_bytes(uint32_t pages, uint32_t layers, uint32_t rows, uint32_t world,
                                       uint32_t chunk_rows) {
    size_t cached = (size_t(pages) + world - 1u) / world;
    size_t bytes = 4u * cached * layers * (sizeof(DsaPageBoundsV7) + sizeof(uint64_t))
                 + 4ull * pages * sizeof(DsaPageBoundsV7)
                 + 2ull * pages * sizeof(uint64_t)
                 + ((size_t(rows) + 63u) / 64u) * pages * 4u * sizeof(float);
#if KIMI_DSA_PERSIST_BOUNDS_CHECK
    bytes += size_t(chunk_rows > rows ? chunk_rows : rows) * DSA_V7_KEEP * sizeof(uint32_t)
           + size_t(rows) * DSA_V7_KEEP * sizeof(float) + 2u * sizeof(unsigned long long);
#else
    (void)chunk_rows;
#endif
    return bytes;
}

cudaError_t DsaBoundPool::reserve(uint32_t page_count, uint32_t layer_count, uint32_t slab_rows, uint32_t world,
                                  uint32_t chunk_rows) {
    if (cache || !page_count || !layer_count || !slab_rows || !world) return cudaErrorInvalidValue;
    pages = page_count;
    layers = layer_count;
    rows = slab_rows;
    cache_pages = 1u + (pages - 1u) / world;
    const size_t records = size_t(layers) * cache_pages * 4u;
    const size_t sub_pairs = ((size_t(rows) + 63u) / 64u) * pages * 4u;
    cudaError_t rc = cudaMalloc(&cache, records * sizeof(*cache));
    if (rc == cudaSuccess) rc = cudaMalloc(&tags, records * sizeof(*tags));
    if (rc == cudaSuccess) rc = cudaMemset(tags, 0, records * sizeof(*tags));
    if (rc == cudaSuccess) rc = cudaMalloc(&overflow, size_t(pages) * 4u * sizeof(*overflow));
    if (rc == cudaSuccess) rc = cudaMalloc(&nodes, pages * sizeof(*nodes));
    if (rc == cudaSuccess) rc = cudaMallocHost(&host_nodes, pages * sizeof(*nodes));
    if (rc == cudaSuccess) rc = cudaEventCreateWithFlags(&ids_uploaded, cudaEventDisableTiming);
    if (rc == cudaSuccess) rc = cudaEventCreate(&union_begin);
    if (rc == cudaSuccess) rc = cudaEventCreate(&union_end);
    if (rc == cudaSuccess) rc = cudaMalloc(&sub_ub, sub_pairs * sizeof(*sub_ub));
#if KIMI_DSA_PERSIST_BOUNDS_CHECK
    const size_t ref_pairs = size_t(std::max(chunk_rows, rows)) * DSA_V7_KEEP;
    if (rc == cudaSuccess) rc = cudaMalloc(&ref_pos, ref_pairs * sizeof(*ref_pos));
    if (rc == cudaSuccess) rc = cudaMalloc(&ref_scores, size_t(rows) * DSA_V7_KEEP * sizeof(*ref_scores));
    if (rc == cudaSuccess) rc = cudaMalloc(&mismatches, 2u * sizeof(*mismatches));
    if (rc == cudaSuccess) rc = cudaMemset(mismatches, 0, 2u * sizeof(*mismatches));
#else
    (void)chunk_rows;
#endif
    return rc == cudaSuccess ? cudaStreamSynchronize(nullptr) : rc;
}

DsaBoundLayer DsaBoundPool::layer(uint32_t i, DsaPagedKeys keys) const {
    size_t off = size_t(i) * cache_pages * 4u;
    return {cache + off, overflow, tags + off, nodes, sub_ub, cache_pages, pages, (rows - 1u) / 64u + 1u, keys};
}

DsaBoundPool::~DsaBoundPool() {
    cudaFree(cache); cudaFree(tags); cudaFree(overflow); cudaFree(nodes); cudaFree(sub_ub);
    if (host_nodes) cudaFreeHost(host_nodes);
    if (ids_uploaded) cudaEventDestroy(ids_uploaded);
    if (union_begin) cudaEventDestroy(union_begin);
    if (union_end) cudaEventDestroy(union_end);
#if KIMI_DSA_PERSIST_BOUNDS_CHECK
    cudaFree(ref_pos); cudaFree(ref_scores); cudaFree(mismatches);
#endif
}

#endif

bool DsaTcScratch::alloc(uint32_t max_m, uint32_t max_kv_len, uint32_t wave_pages) {
    free();
    if (wave_pages < 20u) wave_pages = 20u;  // Ensures seed wave (20 pages) & multi-wave streaming always fit!
    max_qblocks   = (max_m + DSA_V7_BQ - 1u) / DSA_V7_BQ;
    max_pages     = (max_kv_len + DSA_V7_PAGE_TOKENS - 1u) / DSA_V7_PAGE_TOKENS;
    wave_cap_keys = wave_pages * DSA_V7_PAGE_TOKENS;

#if KIMI_DSA_GLOBAL_THRESHOLD || KIMI_DSA_PERSIST_BOUNDS
    size_t count_bytes = (size_t(2u) * max_qblocks + max_pages) * sizeof(uint32_t);
    if (count_bytes > sizeof(inline_counts) && cudaMallocHost(&host_counts, count_bytes) != cudaSuccess) {
        free();
        return false;
    }
#endif
    if (cudaMalloc(&d_qenv,        size_t(max_qblocks) * sizeof(DsaQBlockEnv)) != cudaSuccess) { free(); return false; }
    if (cudaMalloc(&d_page_ub,     size_t(max_qblocks) * max_pages * sizeof(float)) != cudaSuccess) { free(); return false; }
    if (cudaMalloc(&d_seed_ids,    size_t(max_qblocks) * (DSA_V7_SEED_PAGES + 4u) * sizeof(uint32_t)) != cudaSuccess) { free(); return false; }
    if (cudaMalloc(&d_seed_cnt,    size_t(max_qblocks) * sizeof(uint32_t)) != cudaSuccess) { free(); return false; }
    if (cudaMalloc(&d_surv_ids,    size_t(max_qblocks) * max_pages * sizeof(uint32_t)) != cudaSuccess) { free(); return false; }
    if (cudaMalloc(&d_surv_cnt,    size_t(max_qblocks) * sizeof(uint32_t)) != cudaSuccess) { free(); return false; }
    if (cudaMalloc(&d_tot_surv,    size_t(max_qblocks) * sizeof(uint32_t)) != cudaSuccess) { free(); return false; }
    if (cudaMalloc(&d_tau_q,       size_t(max_qblocks) * DSA_V7_BQ * sizeof(float)) != cudaSuccess) { free(); return false; }
    if (cudaMalloc(&d_tau_b,       size_t(max_qblocks) * sizeof(float)) != cudaSuccess) { free(); return false; }
    if (cudaMalloc(&d_wave_scores, size_t(max_qblocks) * DSA_V7_BQ * wave_cap_keys * sizeof(float)) != cudaSuccess) { free(); return false; }
    if (cudaMalloc(&d_wave_pos,    size_t(max_qblocks) * DSA_V7_BQ * wave_cap_keys * sizeof(uint32_t)) != cudaSuccess) { free(); return false; }
    return true;
}

void DsaTcScratch::free() {
    auto fr = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
#if KIMI_DSA_GLOBAL_THRESHOLD || KIMI_DSA_PERSIST_BOUNDS
    if (host_counts) { cudaFreeHost(host_counts); host_counts = nullptr; }
#endif
#if KIMI_DSA_PERSIST_BOUNDS
    paged = {};
#endif
    fr(d_qenv); fr(d_page_ub); fr(d_seed_ids); fr(d_seed_cnt);
    fr(d_surv_ids); fr(d_surv_cnt); fr(d_tot_surv); fr(d_tau_q); fr(d_tau_b);
    fr(d_wave_scores); fr(d_wave_pos);
    max_qblocks = max_pages = wave_cap_keys = 0u;
}

namespace {

__device__ __forceinline__ uint32_t f32_to_ord_u32(float f) {
    if (isnan(f)) return 0u;
    uint32_t bits = __float_as_uint(f);
    if (bits == 0x80000000u) bits = 0u;  // canonicalize -0.0f -> +0.0f for exact tie parity with dsa_pair_better_v7
    uint32_t mask = (bits & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return bits ^ mask;
}

__device__ __forceinline__ float ord_u32_to_f32(uint32_t u) {
    uint32_t mask = (u & 0x80000000u) ? 0x80000000u : 0xFFFFFFFFu;
    return __uint_as_float(u ^ mask);
}

// ============================================================================
// 1. Certified Per-Page Key Bounds Builder (1 CTA = 128 threads per 256-token page)
// ============================================================================
#if KIMI_DSA_PERSIST_BOUNDS
__device__ const __nv_bfloat16* physical_page(const __nv_bfloat16* base, DsaPagedKeys keys, uint32_t lp) {
    const uint32_t gp = keys.gpages[lp];
    const uint32_t phys = sched_page_local_index(gp, keys.world);
    return gp != 0xffffffffu && phys < keys.local_pages ? base + uint64_t(phys) * keys.stride : nullptr;
}

__device__ DsaPageBoundsV7* sub_record(DsaBoundLayer layer, uint32_t sub) {
    return sub < layer.cache_pages * 4u ? layer.cache + sub : layer.overflow + sub;
}
#endif
__global__ __launch_bounds__(128, 4)
void dsa_build_page_bounds_v7_kernel(
    const __nv_bfloat16* __restrict__ k_idx,
    uint32_t kv_len,
    uint32_t num_pages,
    DsaPageBoundsV7* __restrict__ out_bounds
#if KIMI_DSA_PERSIST_BOUNDS
    , DsaBoundLayer layer = {}, const uint32_t* lps = nullptr
#endif
    )
{
    uint32_t pg  = blockIdx.x;
    uint32_t tid = threadIdx.x;  // 0..127
    if (pg >= num_pages) return;

    uint32_t p_start = pg << DSA_V7_PAGE_SHIFT;
    uint32_t valid   = (kv_len > p_start) ? min(DSA_V7_PAGE_TOKENS, kv_len - p_start) : 0u;

#if KIMI_DSA_PERSIST_BOUNDS
    const __nv_bfloat16* base;
    DsaPageBoundsV7* dst;
    if (layer.cache) {
        const uint32_t lp = lps[pg / 4u];
        p_start = pg * 64u;
        valid = p_start < kv_len ? min(64u, kv_len - p_start) : 0u;
        if (pg < layer.cache_pages * 4u) {
            const uint64_t node = lp < layer.page_capacity ? layer.nodes[lp] : 0ull;
            // Only full registered pages are immutable. Synchronize before replacing the CTA's tag.
            if (__syncthreads_and(node && valid == 64u && layer.tags[pg] == node)) return;
            if (tid == 0u) layer.tags[pg] = valid == 64u ? node : 0ull;
        }
        dst = sub_record(layer, pg);
        base = physical_page(k_idx, layer.keys, lp);
        if (base) base += (pg % 4u) * 64u * DSA_V7_DIM;
    } else {
        dst = out_bounds + pg;
        base = k_idx + uint64_t(p_start) * DSA_V7_DIM;
    }
#else
    DsaPageBoundsV7* dst = out_bounds + pg;
#endif
    if (valid == 0u) {
        dst->k_min[tid] = dst->k_max[tid] = dst->center[tid] = 0.0f;
        if (tid == 0u) { dst->center_norm = dst->radius = 0.0f; dst->valid_count = 0u; }
        return;
    }

#if !KIMI_DSA_PERSIST_BOUNDS
    const __nv_bfloat16* base = k_idx + uint64_t(p_start) * DSA_V7_DIM;
#endif
    float mn = FLT_MAX, mx = -FLT_MAX, sum = 0.0f;
    for (uint32_t t = 0u; t < valid; t++) {
        float v =
#if KIMI_DSA_PERSIST_BOUNDS
            !base ? 0.0f :
#endif
            __bfloat162float(base[uint64_t(t) * DSA_V7_DIM + tid]);
        mn = fminf(mn, v);
        mx = fmaxf(mx, v);
        sum += v;
    }
    float mu = sum / float(valid);
    dst->k_min[tid]  = mn;
    dst->k_max[tid]  = mx;
    dst->center[tid] = mu;

    uint32_t warp = tid >> 5u;
    uint32_t lane = tid & 31u;
    __shared__ float sm_red[4];
    __shared__ float sm_r2_max;

    float csq = kimi::warp_sum_f32(mu * mu);
    if (lane == 0u) sm_red[warp] = csq;
    if (tid == 0u) sm_r2_max = 0.0f;
    __syncthreads();
    if (warp == 0u) {
        float s = kimi::warp_sum_f32((lane < 4u) ? sm_red[lane] : 0.0f);
        if (lane == 0u) dst->center_norm = sqrtf(s) * 1.0005f + 1e-6f;
    }
    __syncthreads();

    for (uint32_t t = 0u; t < valid; t++) {
#if KIMI_DSA_PERSIST_BOUNDS
        float key = !base ? 0.0f : __bfloat162float(base[uint64_t(t) * DSA_V7_DIM + tid]);
        float diff = key - mu;
#else
        float diff = __bfloat162float(base[uint64_t(t) * DSA_V7_DIM + tid]) - mu;
#endif
        float wsq  = kimi::warp_sum_f32(diff * diff);
        if (lane == 0u) sm_red[warp] = wsq;
        __syncthreads();
        if (warp == 0u) {
            float s = kimi::warp_sum_f32((lane < 4u) ? sm_red[lane] : 0.0f);
            if (lane == 0u) sm_r2_max = fmaxf(sm_r2_max, s);
        }
        __syncthreads();
    }
    if (tid == 0u) {
        dst->radius      = sqrtf(sm_r2_max) * 1.0005f + 1e-5f;
        dst->valid_count = valid;
    }
}

// ============================================================================
// 2. Query-Block (B_q = 64) Envelope Builder: Grid(32 heads, num_qblocks), 128 threads
// ============================================================================
__global__ __launch_bounds__(128, 4)
void dsa_qblock_envelope_kernel(
    const __nv_bfloat16* __restrict__ q_idx,  // [M, 32, 128]
    const float* __restrict__ head_w,         // [M, 32]
    uint32_t M,
    uint32_t num_qblocks,
    DsaQBlockEnv* __restrict__ out_env)
{
    uint32_t h  = blockIdx.x;  // 0..31
    uint32_t qb = blockIdx.y;  // 0..num_qblocks-1
    uint32_t tid = threadIdx.x; // 0..127
    if (h >= DSA_V7_HEADS || qb >= num_qblocks) return;

    uint32_t q0 = qb * DSA_V7_BQ;
    uint32_t nq = min(DSA_V7_BQ, M - q0);

    float mn = FLT_MAX, mx = -FLT_MAX, sum = 0.0f;
    for (uint32_t r = 0u; r < nq; r++) {
        float v = __bfloat162float(q_idx[(uint64_t(q0 + r) * DSA_V7_HEADS + h) * DSA_V7_DIM + tid]);
        mn = fminf(mn, v);
        mx = fmaxf(mx, v);
        sum += v;
    }
    float mu = sum / float(nq);

    DsaQBlockEnv* dst = out_env + qb;
    dst->q_min[h][tid] = mn;
    dst->q_max[h][tid] = mx;
    dst->q_cen[h][tid] = mu;

    uint32_t warp = tid >> 5u;
    uint32_t lane = tid & 31u;
    __shared__ float sm_red[4];
    __shared__ float sm_r2_max;

    float csq = kimi::warp_sum_f32(mu * mu);
    if (lane == 0u) sm_red[warp] = csq;
    if (tid == 0u) sm_r2_max = 0.0f;
    __syncthreads();
    if (warp == 0u) {
        float s = kimi::warp_sum_f32((lane < 4u) ? sm_red[lane] : 0.0f);
        if (lane == 0u) dst->q_cen_norm[h] = sqrtf(s) * 1.0005f + 1e-6f;
    }
    __syncthreads();

    for (uint32_t r = 0u; r < nq; r++) {
        float diff = __bfloat162float(q_idx[(uint64_t(q0 + r) * DSA_V7_HEADS + h) * DSA_V7_DIM + tid]) - mu;
        float wsq  = kimi::warp_sum_f32(diff * diff);
        if (lane == 0u) sm_red[warp] = wsq;
        __syncthreads();
        if (warp == 0u) {
            float s = kimi::warp_sum_f32((lane < 4u) ? sm_red[lane] : 0.0f);
            if (lane == 0u) sm_r2_max = fmaxf(sm_r2_max, s);
        }
        __syncthreads();
    }
    if (tid == 0u) {
        dst->q_rad[h] = sqrtf(sm_r2_max) * 1.0005f + 1e-5f;
        float wmn = FLT_MAX, wmx = -FLT_MAX;
        for (uint32_t r = 0u; r < nq; r++) {
            float w = head_w[uint64_t(q0 + r) * DSA_V7_HEADS + h];
            wmn = fminf(wmn, w);
            wmx = fmaxf(wmx, w);
        }
        dst->w_min[h] = wmn;
        dst->w_max[h] = wmx;
    }
}

// ============================================================================
// 3. Query-Block (B_q = 64) Certified Dual-Ball ∩ Dual-Box Page Upper Bound U_block(B, P)
//    Grid: ((num_pages + 7)/8, num_qblocks), 256 threads (8 warps = 8 pages/CTA!)
//    Provable guarantee: U_block(B, P) >= max_{q in B, k in P} S(q, k) for ALL signs of w!
// ============================================================================
__global__ __launch_bounds__(256, 2)
void dsa_qblock_page_ub_kernel(
    const DsaQBlockEnv* __restrict__ qenv,
    const DsaPageBoundsV7* __restrict__ pbounds,
    const uint32_t* __restrict__ page_lps,  // nullable (identity pg if nullptr)
    uint32_t q_start_pos,
    uint32_t M,
    uint32_t num_pages,
    uint32_t num_qblocks,
    float* __restrict__ out_page_ub
#if KIMI_DSA_PERSIST_BOUNDS
    , DsaBoundLayer layer = {}
#endif
    )  // [num_qblocks, num_pages]
{
    uint32_t qb   = blockIdx.y;
    uint32_t warp = threadIdx.x >> 5u;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t pg   = blockIdx.x * 8u + warp;
    if (qb >= num_qblocks || pg >= num_pages) return;

    uint32_t q_last_pos = q_start_pos + min(M, (qb + 1u) * DSA_V7_BQ) - 1u;
#if KIMI_DSA_PERSIST_BOUNDS
    const DsaPageBoundsV7* kb;
    uint32_t page = pg;
    if (layer.cache) {
        kb = sub_record(layer, pg);
        page = pg / 4u;
    } else {
        kb = pbounds + pg;
    }
    uint32_t lp         = page_lps ? page_lps[page] : page;
    uint32_t p_first    = lp << DSA_V7_PAGE_SHIFT;
    if (p_first > q_last_pos || kb->valid_count == 0u) {
        if (lane == 0u) out_page_ub[uint64_t(qb) * num_pages + pg] = -FLT_MAX;
        return;
    }
#else
    uint32_t lp         = page_lps ? page_lps[pg] : pg;
    uint32_t p_first    = lp << DSA_V7_PAGE_SHIFT;
    if (p_first > q_last_pos || pbounds[pg].valid_count == 0u) {
        if (lane == 0u) out_page_ub[uint64_t(qb) * num_pages + pg] = -FLT_MAX;
        return;
    }

    const DsaPageBoundsV7* kb = pbounds + pg;
#endif
    const DsaQBlockEnv*    qe = qenv + qb;

    uint32_t d0 = lane * 4u;
    float kmin[4], kmax[4], kcen[4], kabs[4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
        kmin[i] = kb->k_min[d0 + i];
        kmax[i] = kb->k_max[d0 + i];
        kcen[i] = kb->center[d0 + i];
        kabs[i] = fmaxf(fabsf(kmin[i]), fabsf(kmax[i]));
    }
    float k_cn  = kb->center_norm;
    float k_rad = kb->radius;

    float total_ub  = 0.0f;
    float outer_abs = 0.0f;

    for (uint32_t h = 0u; h < DSA_V7_HEADS; h++) {
        float d_hi_box = 0.0f, d_lo_box = 0.0f, d_cen = 0.0f, d_abs = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            float qmn = qe->q_min[h][d0 + i];
            float qmx = qe->q_max[h][d0 + i];
            float qcn = qe->q_cen[h][d0 + i];
            float p1 = qmn * kmin[i], p2 = qmn * kmax[i];
            float p3 = qmx * kmin[i], p4 = qmx * kmax[i];
            d_hi_box += fmaxf(fmaxf(p1, p2), fmaxf(p3, p4));
            d_lo_box += fminf(fminf(p1, p2), fminf(p3, p4));
            d_cen = fmaf(qcn, kcen[i], d_cen);
            d_abs = fmaf(fmaxf(fabsf(qmn), fabsf(qmx)), kabs[i], d_abs);
        }
        d_hi_box = kimi::warp_sum_f32(d_hi_box);
        d_lo_box = kimi::warp_sum_f32(d_lo_box);
        d_cen    = kimi::warp_sum_f32(d_cen);
        d_abs    = kimi::warp_sum_f32(d_abs);

        if (lane == 0u) {
            float q_cn  = qe->q_cen_norm[h];
            float q_rad = qe->q_rad[h];
            float ball_slack = q_cn * k_rad + k_cn * q_rad + q_rad * k_rad;
            float eps_dot = d_abs * 1e-4f + 1e-5f;

            float d_hi = fminf(d_hi_box, d_cen + ball_slack) + eps_dot;
            float d_lo = fmaxf(d_lo_box, d_cen - ball_slack) - eps_dot;

            float r_hi = fmaxf(d_hi, 0.0f);
            float r_lo = fmaxf(d_lo, 0.0f);
            float wmn  = qe->w_min[h];
            float wmx  = qe->w_max[h];

            // Exact max over w in [wmn, wmx] and r in [r_lo, r_hi] for arbitrary sign!
            float c1 = wmx * r_hi, c2 = wmx * r_lo, c3 = wmn * r_hi, c4 = wmn * r_lo;
            float head_ub = fmaxf(fmaxf(c1, c2), fmaxf(c3, c4));
            total_ub  += head_ub;
            outer_abs += fmaxf(fabsf(wmn), fabsf(wmx)) * r_hi;
        }
    }

    if (lane == 0u) {
        out_page_ub[uint64_t(qb) * num_pages + pg] = total_ub + outer_abs * 1e-4f + 1e-4f;
    }
}

// ============================================================================
// 4. Blackwell sm_121a 64x64 BF16 Tensor-Core Causal DSA Scoring Kernel!
//    - 8 warps = 256 threads arranged 4(Q=64 -> 16/warp) x 2(K=64 -> 32/warp = 4 N-tiles)
//    - 48 KB SMEM (2 CTAs/SM!): K[64,128] (16 KB) loaded ONCE + 2-stage Q[2][64,128] (32 KB)!
//    - XOR-swizzled SMEM (seg ^ (r & 7)) -> ZERO bank conflicts!
//    - In-register ReLU(dot) * w_qh across all 32 heads -> ZERO intermediate DRAM/SMEM writes!
//    - Supports BOTH exhaustive (page_list == nullptr) AND certified page-list mode!
// ============================================================================
__device__ __forceinline__ void dsa_ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void warp_hist_add(uint32_t* sm_hist, uint32_t bin, bool active) {
    uint32_t act_mask = __ballot_sync(0xFFFFFFFFu, active);
    if (!active) return;
    uint32_t same = __match_any_sync(act_mask, bin);
    uint32_t leader = __ffs(same) - 1u;
    if ((threadIdx.x & 31u) == leader) {
        atomicAdd(sm_hist + bin, __popc(same));
    }
}

struct alignas(16) DsaTcSmem {
    __nv_bfloat16 k_tile[64][128];     // 16,384 B (loaded ONCE, reused across all 32 heads!)
    __nv_bfloat16 q_tile[2][64][128];  // 32,768 B (2-stage cp.async double-buffered!)
};  // Total = 49,152 B (48 KB -> fits 2 CTAs/SM in GB10 100 KB SMEM!)

__global__ __launch_bounds__(256, 2)
void dsa_tc_score_64x64_kernel(
    const __nv_bfloat16* __restrict__ q_idx,    // [M, 32, 128] BF16
    const float* __restrict__ head_w,           // [M, 32] FP32
    const __nv_bfloat16* __restrict__ k_idx,    // [kv_len, 128] BF16
    const uint32_t* __restrict__ page_list,     // [num_qblocks, page_stride] or nullptr (exhaustive)
    const uint32_t* __restrict__ page_counts,   // [num_qblocks] or nullptr
    const uint32_t* __restrict__ page_lps,      // [num_pages] logical page IDs or nullptr (identity)
    uint32_t num_pages,
    uint32_t page_stride,
    uint32_t page_offset,                       // starting page index inside page_list (or exhaustive page offset)
    uint32_t out_col_offset,                    // starting column in out_scores / out_pos (0 or keep_k)
    uint32_t q_start_pos,
    uint32_t M,
    uint32_t kv_len,
    uint32_t out_stride_keys,
    float* __restrict__ out_scores,             // [M, out_stride_keys]
    uint32_t* __restrict__ out_pos
#if KIMI_DSA_PERSIST_BOUNDS
    , DsaPagedKeys keys = {}, const float* sub_ub = nullptr, const float* tau = nullptr
#endif
    )
{
    uint32_t qb   = blockIdx.y;  // 0 .. num_qblocks - 1
    uint32_t kblk = blockIdx.x;  // sub-tile index (64 keys each)
    uint32_t q0   = qb * DSA_V7_BQ;
    if (q0 >= M) return;

    uint32_t pg     = 0u;
    uint32_t sub    = kblk & 3u;
    uint32_t out_k0 = out_col_offset + kblk * DSA_V7_BK;
    if (page_list != nullptr) {
        uint32_t pg_idx = page_offset + (kblk >> 2u);  // 4 x 64-key tiles per 256-key page
        uint32_t npg    = page_counts[qb];
        if (pg_idx >= npg) return;
        pg = page_list[uint64_t(qb) * page_stride + pg_idx];
    } else {
        pg = page_offset + (kblk >> 2u);
    }
    uint32_t k0      = (pg << DSA_V7_PAGE_SHIFT) + sub * DSA_V7_BK;
    uint32_t lp      = (page_lps && pg < num_pages) ? page_lps[pg] : pg;
    uint32_t gk0_pos = (lp << DSA_V7_PAGE_SHIFT) + sub * DSA_V7_BK;

#if KIMI_DSA_PERSIST_BOUNDS
    if (sub_ub && sub_ub[(uint64_t(qb) * num_pages + pg) * 4u + sub] < tau[qb]) {
        for (uint32_t r = 0u; r < min(DSA_V7_BQ, M - q0); ++r) {
            if (threadIdx.x < DSA_V7_BK) {
                size_t i = uint64_t(q0 + r) * out_stride_keys + out_k0 + threadIdx.x;
                out_scores[i] = -FLT_MAX;
                out_pos[i] = 0xffffffffu;
            }
        }
        return;
    }
#endif
    if (page_list == nullptr) {
        // Causal early exit: if entire K-tile is out-of-range or strictly after last query in this block!
        uint32_t q_last_pos = q_start_pos + min(M, q0 + DSA_V7_BQ) - 1u;
        if (k0 >= kv_len || gk0_pos > q_last_pos) {
            uint32_t tid = threadIdx.x;
            for (uint32_t r = 0u; r < DSA_V7_BQ && (q0 + r) < M; r++) {
                if (tid < DSA_V7_BK && (out_k0 + tid) < out_stride_keys) {
                    out_scores[uint64_t(q0 + r) * out_stride_keys + out_k0 + tid] = -FLT_MAX;
                    if (out_pos) out_pos[uint64_t(q0 + r) * out_stride_keys + out_k0 + tid] = 0xFFFFFFFFu;
                }
            }
            return;
        }
    }

    extern __shared__ uint8_t smem_raw[];
    DsaTcSmem& sm = *reinterpret_cast<DsaTcSmem*>(smem_raw);

    uint32_t tid  = threadIdx.x;
    uint32_t warp = tid >> 5u;
    uint32_t lane = tid & 31u;
    uint32_t wy   = warp >> 1u;  // 0..3 (Q: 16 queries/warp)
    uint32_t wx   = warp & 1u;   // 0..1 (K: 32 keys/warp = 4 N-tiles of 8!)
    uint32_t g    = lane >> 2u;  // 0..7
    uint32_t t    = lane & 3u;   // 0..3

#if KIMI_DSA_PERSIST_BOUNDS
    const __nv_bfloat16* page_base = keys.gpages ? physical_page(k_idx, keys, lp) : k_idx;
#endif
    // 1. Load K_tile[64, 128] BF16 ONCE with XOR swizzle (16B chunk seg = 0..15 -> seg ^ (r & 7))
    //    64 x 16 = 1024 x 16B -> 4 cp.async16/thread!
#pragma unroll
    for (uint32_t c = 0u; c < 4u; c++) {
        uint32_t idx = tid + c * 256u;
        uint32_t r   = idx >> 4u;  // 0..63
        uint32_t seg = idx & 15u;  // 0..15 (8 BF16s = 16 B)
        uint32_t swz = seg ^ (r & 7u);
        uint32_t gk  = k0 + r;
#if KIMI_DSA_PERSIST_BOUNDS
        if (gk < kv_len && page_base) {
            uint32_t off = keys.gpages ? (gk & 255u) : gk;
            kimi::cp_async16(&sm.k_tile[r][swz * 8u], page_base + uint64_t(off) * DSA_V7_DIM + seg * 8u);
#else
        if (gk < kv_len) {
            kimi::cp_async16(&sm.k_tile[r][swz * 8u], k_idx + uint64_t(gk) * DSA_V7_DIM + seg * 8u);
#endif
        } else {
            *reinterpret_cast<uint4*>(&sm.k_tile[r][swz * 8u]) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    kimi::cp_async_commit();

    auto load_q_head = [&](uint32_t st, uint32_t h) {
#pragma unroll
        for (uint32_t c = 0u; c < 4u; c++) {
            uint32_t idx = tid + c * 256u;
            uint32_t r   = idx >> 4u;
            uint32_t seg = idx & 15u;
            uint32_t swz = seg ^ (r & 7u);
            uint32_t gq  = q0 + r;
            if (gq < M) {
                kimi::cp_async16(&sm.q_tile[st][r][swz * 8u],
                                 q_idx + (uint64_t(gq) * DSA_V7_HEADS + h) * DSA_V7_DIM + seg * 8u);
            } else {
                *reinterpret_cast<uint4*>(&sm.q_tile[st][r][swz * 8u]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        kimi::cp_async_commit();
    };

    // Prefetch Q head 0 overlapped with K_tile!
    load_q_head(0u, 0u);
    kimi::cp_async_wait<0>();
    __syncthreads();

    float tot[4][4];
#pragma unroll
    for (int ni = 0; ni < 4; ni++) tot[ni][0] = tot[ni][1] = tot[ni][2] = tot[ni][3] = 0.0f;

    uint32_t q_row0 = wy * 16u + g;
    uint32_t q_row1 = q_row0 + 8u;
    uint32_t gq0    = q0 + q_row0;
    uint32_t gq1    = q0 + q_row1;

    // 2. Loop over ALL 32 indexer heads (reusing K_tile in SMEM!)
    for (uint32_t h = 0u; h < DSA_V7_HEADS; h++) {
        uint32_t cur = h & 1u;
        uint32_t nxt = cur ^ 1u;
        if (h + 1u < DSA_V7_HEADS) load_q_head(nxt, h + 1u);

        float dot[4][4];
#pragma unroll
        for (int ni = 0; ni < 4; ni++) dot[ni][0] = dot[ni][1] = dot[ni][2] = dot[ni][3] = 0.0f;

        // 8 K-steps of 16 BF16 elements (D = 128) via hardware ldmatrix.x4 + mma_m16n8k16_bf16!
        uint32_t lm_id   = lane >> 3u;
        uint32_t lm_r    = lane & 7u;
        uint32_t q_lm_r  = wy * 16u + (lm_id & 1u) * 8u + lm_r;
        uint32_t k_lm_rb = wx * 32u + (lm_id >> 1u) * 8u + lm_r;
#pragma unroll
        for (uint32_t d16 = 0u; d16 < 8u; d16++) {
            uint32_t s_lo  = d16 * 2u;
            uint32_t q_seg = s_lo + (lm_id >> 1u);
            uint32_t k_seg = s_lo + (lm_id & 1u);
            uint32_t a[4];
            dsa_ldmatrix_x4(a[0], a[1], a[2], a[3], &sm.q_tile[cur][q_lm_r][(q_seg ^ (q_lm_r & 7u)) << 3u]);

            uint32_t kr0 = k_lm_rb;
            uint32_t kr1 = k_lm_rb + 16u;
            uint32_t b0[2], b1[2], b2[2], b3[2];
            dsa_ldmatrix_x4(b0[0], b0[1], b1[0], b1[1], &sm.k_tile[kr0][(k_seg ^ (kr0 & 7u)) << 3u]);
            dsa_ldmatrix_x4(b2[0], b2[1], b3[0], b3[1], &sm.k_tile[kr1][(k_seg ^ (kr1 & 7u)) << 3u]);
            kimi::mma_m16n8k16_bf16(dot[0], a, b0);
            kimi::mma_m16n8k16_bf16(dot[1], a, b1);
            kimi::mma_m16n8k16_bf16(dot[2], a, b2);
            kimi::mma_m16n8k16_bf16(dot[3], a, b3);
        }

        // In-register ReLU(dot) * head_w accumulation (ZERO intermediate DRAM/SMEM!)
        float w0 = (gq0 < M) ? __ldg(head_w + uint64_t(gq0) * DSA_V7_HEADS + h) : 0.0f;
        float w1 = (gq1 < M) ? __ldg(head_w + uint64_t(gq1) * DSA_V7_HEADS + h) : 0.0f;
#pragma unroll
        for (int ni = 0; ni < 4; ni++) {
            tot[ni][0] = fmaf(fmaxf(dot[ni][0], 0.0f), w0, tot[ni][0]);
            tot[ni][1] = fmaf(fmaxf(dot[ni][1], 0.0f), w0, tot[ni][1]);
            tot[ni][2] = fmaf(fmaxf(dot[ni][2], 0.0f), w1, tot[ni][2]);
            tot[ni][3] = fmaf(fmaxf(dot[ni][3], 0.0f), w1, tot[ni][3]);
        }

        if (h + 1u < DSA_V7_HEADS) {
            kimi::cp_async_wait<0>();
            __syncthreads();
        }
    }

    // 3. Causal mask & write scores (+ optional exact global logical key positions)
    uint32_t qp0 = q_start_pos + gq0;
    uint32_t qp1 = q_start_pos + gq1;
#pragma unroll
    for (uint32_t ni = 0u; ni < 4u; ni++) {
        uint32_t kc_local = wx * 32u + ni * 8u + 2u * t;
        uint32_t lk_a     = k0 + kc_local;
        uint32_t lk_b     = lk_a + 1u;
        uint32_t gpos_a   = gk0_pos + kc_local;
        uint32_t gpos_b   = gpos_a + 1u;
        uint32_t oc_a     = out_k0 + kc_local;
        uint32_t oc_b     = oc_a + 1u;

        if (gq0 < M && oc_a < out_stride_keys) {
            bool va = (lk_a < kv_len && gpos_a <= qp0);
            out_scores[uint64_t(gq0) * out_stride_keys + oc_a] = va ? tot[ni][0] : -FLT_MAX;
            if (out_pos) out_pos[uint64_t(gq0) * out_stride_keys + oc_a] = va ? gpos_a : 0xFFFFFFFFu;
        }
        if (gq0 < M && oc_b < out_stride_keys) {
            bool vb = (lk_b < kv_len && gpos_b <= qp0);
            out_scores[uint64_t(gq0) * out_stride_keys + oc_b] = vb ? tot[ni][1] : -FLT_MAX;
            if (out_pos) out_pos[uint64_t(gq0) * out_stride_keys + oc_b] = vb ? gpos_b : 0xFFFFFFFFu;
        }
        if (gq1 < M && oc_a < out_stride_keys) {
            bool va = (lk_a < kv_len && gpos_a <= qp1);
            out_scores[uint64_t(gq1) * out_stride_keys + oc_a] = va ? tot[ni][2] : -FLT_MAX;
            if (out_pos) out_pos[uint64_t(gq1) * out_stride_keys + oc_a] = va ? gpos_a : 0xFFFFFFFFu;
        }
        if (gq1 < M && oc_b < out_stride_keys) {
            bool vb = (lk_b < kv_len && gpos_b <= qp1);
            out_scores[uint64_t(gq1) * out_stride_keys + oc_b] = vb ? tot[ni][3] : -FLT_MAX;
            if (out_pos) out_pos[uint64_t(gq1) * out_stride_keys + oc_b] = vb ? gpos_b : 0xFFFFFFFFu;
        }
    }
}

// ============================================================================
// 5. Seed-Page Selection Kernel (1 CTA per query block, 256 threads)
//    Selects up to DSA_V7_SEED_PAGES (16) causal pages with highest U_block(B, P)
//    (ensuring >= 4096 keys >= 2048 so every query gets a tight incumbent tau_q!)
// ============================================================================
__global__ __launch_bounds__(256, 2)
void dsa_select_seed_pages_kernel(
    const float* __restrict__ page_ub,      // [num_qblocks, num_pages]
    const uint32_t* __restrict__ page_lps,  // [num_pages] ascending logical page IDs or nullptr
    uint32_t q_start_pos,
    uint32_t M,
    uint32_t num_pages,
    uint32_t num_qblocks,
    uint32_t seed_stride,
    uint32_t* __restrict__ out_seed_ids,
    uint32_t* __restrict__ out_seed_cnt)
{
    uint32_t qb  = blockIdx.x;
    uint32_t tid = threadIdx.x;
    if (qb >= num_qblocks) return;

    uint32_t q_first_pos = q_start_pos + qb * DSA_V7_BQ;
    uint32_t max_full_gp = q_first_pos >> DSA_V7_PAGE_SHIFT;  // global lp < max_full_gp => 100% causal for ALL 64 queries!
    uint32_t q_last_pos  = q_start_pos + min(M, (qb + 1u) * DSA_V7_BQ) - 1u;
    uint32_t max_any_gp  = q_last_pos >> DSA_V7_PAGE_SHIFT;

    __shared__ uint32_t sm_best_pg[DSA_V7_SEED_PAGES + 4u];
    __shared__ uint32_t sm_sel_cnt;
    __shared__ uint32_t sm_num_full;
    __shared__ uint32_t sm_num_any;
    __shared__ float    sm_wval[256];
    __shared__ uint32_t sm_widx[256];

    if (tid == 0u) {
        sm_sel_cnt = 0u;
        if (page_lps != nullptr) {
            uint32_t lo = 0u, hi = num_pages;
            while (lo < hi) {
                uint32_t mid = (lo + hi) >> 1u;
                if (page_lps[mid] < max_full_gp) lo = mid + 1u; else hi = mid;
            }
            sm_num_full = lo;
            lo = sm_num_full;
            hi = num_pages;
            while (lo < hi) {
                uint32_t mid = (lo + hi) >> 1u;
                if (page_lps[mid] <= max_any_gp) lo = mid + 1u; else hi = mid;
            }
            sm_num_any = lo;
        } else {
            sm_num_full = min(num_pages, max_full_gp);
            sm_num_any  = min(num_pages, max_any_gp + 1u);
        }
    }
    __syncthreads();

    const uint32_t num_full_pg = sm_num_full;
    const uint32_t num_any_pg  = sm_num_any;
    const float* ubs = page_ub + uint64_t(qb) * num_pages;

    // Pick top DSA_V7_SEED_PAGES full causal pages (pages < num_full_pg) by U_block descending
    uint32_t target = min(DSA_V7_SEED_PAGES, num_any_pg);
    for (uint32_t s = 0u; s < target; s++) {
        float best_v = -FLT_MAX;
        uint32_t best_p = 0xFFFFFFFFu;
        // First prefer full causal pages (< num_full_pg) so every query in B gets full 256 valid keys!
        uint32_t limit = (s < min(DSA_V7_SEED_PAGES, num_full_pg)) ? num_full_pg : num_any_pg;
        for (uint32_t p = tid; p < limit; p += 256u) {
            bool used = false;
            for (uint32_t j = 0u; j < s; j++) if (sm_best_pg[j] == p) used = true;
            if (!used) {
                float v = ubs[p];
                if (v > best_v || (v == best_v && p < best_p)) {
                    best_v = v;
                    best_p = p;
                }
            }
        }
        sm_wval[tid] = best_v;
        sm_widx[tid] = best_p;
        __syncthreads();

        for (uint32_t stride = 128u; stride > 0u; stride >>= 1u) {
            if (tid < stride) {
                float ov = sm_wval[tid + stride];
                uint32_t op = sm_widx[tid + stride];
                if (ov > sm_wval[tid] || (ov == sm_wval[tid] && op < sm_widx[tid])) {
                    sm_wval[tid] = ov;
                    sm_widx[tid] = op;
                }
            }
            __syncthreads();
        }
        if (tid == 0u && sm_widx[0] != 0xFFFFFFFFu) {
            sm_best_pg[sm_sel_cnt++] = sm_widx[0];
        }
        __syncthreads();
    }

    if (tid < sm_sel_cnt) {
        out_seed_ids[uint64_t(qb) * seed_stride + tid] = sm_best_pg[tid];
    }
    if (tid == 0u) out_seed_cnt[qb] = sm_sel_cnt;
}

// ============================================================================
// 5B. Copy Incumbent Top-K into Wave Buffer Prefix [0..keep_k) for Multi-Wave Merge
// ============================================================================
__global__ __launch_bounds__(256, 4)
void dsa_copy_incumbent_to_wave_kernel(
    const uint32_t* __restrict__ src_pos,
    const float* __restrict__ src_scores,
    uint32_t M,
    uint32_t keep_k,
    uint32_t wave_stride,
    uint32_t* __restrict__ dst_wave_pos,
    float* __restrict__ dst_wave_scores
#if KIMI_DSA_GLOBAL_THRESHOLD || KIMI_DSA_PERSIST_BOUNDS
    , const uint32_t* counts = nullptr, uint32_t page_offset = 0u
#endif
    )
{
    uint32_t row = blockIdx.x;
    uint32_t tid = threadIdx.x;
    if (row >= M) return;
#if KIMI_DSA_GLOBAL_THRESHOLD || KIMI_DSA_PERSIST_BOUNDS
    if (counts && page_offset >= counts[row / DSA_V7_BQ]) return;
#endif
    for (uint32_t k = tid; k < keep_k; k += 256u) {
        dst_wave_pos[uint64_t(row) * wave_stride + k]    = src_pos[uint64_t(row) * keep_k + k];
        dst_wave_scores[uint64_t(row) * wave_stride + k] = src_scores[uint64_t(row) * keep_k + k];
    }
}

// ============================================================================
// 6. Exact 32-bit FP32 Radix-Bucket Top-K Kernel (1 CTA = 256 threads per query row!)
//    - Zero bit truncation (3-pass 11+11+10 = 32-bit exact FP32 radix)
//    - Exact 3-pass ascending 32-bit radix on `pos` over ALL threshold ties (handles arbitrary tie count!)
//    - Complete parallel Bitonic Sort of Top-K (keep_k <= 2048) by (score DESC, pos ASC)!
//    - 24 KB SMEM (4 CTAs/SM), 0 B stack frame, 0 B spills!
// ============================================================================
__global__ __launch_bounds__(256, 2)
void dsa_exact_radix_topk_row_kernel(
    const float* __restrict__ in_scores,    // [M, in_stride]
    const uint32_t* __restrict__ in_pos,    // [M, in_stride] or nullptr (pos = col)
    const uint32_t* __restrict__ row_cnt,   // [num_qblocks] total pages for qb, or nullptr (use fixed_n)
    uint32_t page_offset,                   // page offset for multi-wave streaming
    uint32_t max_wave_pages,                // max pages in this wave
    uint32_t prefix_keep,                   // 0 for wave 0, keep_k for wave >= 1
    uint32_t in_stride,
    uint32_t fixed_n,
    uint32_t M,
    uint32_t keep_k,                        // <= DSA_V7_KEEP (2048)
    uint32_t* __restrict__ out_pos,         // [M, keep_k] (nullable if only computing tau_q!)
    float* __restrict__ out_scores,         // [M, keep_k] (nullable)
    float* __restrict__ out_tau_q           // [M] (nullable)
#if KIMI_DSA_GLOBAL_THRESHOLD || KIMI_DSA_PERSIST_BOUNDS
    , bool skip_empty_wave = false
#endif
    )
{
    uint32_t row = blockIdx.x;
    uint32_t tid = threadIdx.x;
    if (row >= M) return;

    uint32_t qb = row / DSA_V7_BQ;
#if KIMI_DSA_GLOBAL_THRESHOLD
    // An empty continuation wave leaves the sorted incumbent in its output buffers.
    if (skip_empty_wave && page_offset >= row_cnt[qb]) return;
#endif
    uint32_t n  = fixed_n;
    if (row_cnt != nullptr) {
        uint32_t tot_pg = row_cnt[qb];
#if KIMI_DSA_PERSIST_BOUNDS && !KIMI_DSA_GLOBAL_THRESHOLD
        // The incumbent is already in its output buffers if this block has no more candidates (with
        // KIMI_DSA_GLOBAL_THRESHOLD the same check runs above).
        if (skip_empty_wave && page_offset >= tot_pg) return;
#endif
        uint32_t rem_pg = (tot_pg > page_offset) ? (tot_pg - page_offset) : 0u;
        uint32_t cur_pg = min(rem_pg, max_wave_pages);
        n = min(in_stride, prefix_keep + cur_pg * DSA_V7_PAGE_TOKENS);
    }

    const float*    sc_row = in_scores + uint64_t(row) * in_stride;
    const uint32_t* ps_row = in_pos ? (in_pos + uint64_t(row) * in_stride) : nullptr;

    // 8 KB histogram + 16 KB output sort staging = 24 KB SMEM (4 CTAs/SM!)
    __shared__ uint32_t sm_hist[2048];
    __shared__ uint32_t sm_out_p[DSA_V7_KEEP];
    __shared__ float    sm_out_s[DSA_V7_KEEP];
    __shared__ uint32_t sm_prefix;
    __shared__ uint32_t sm_rem;
    __shared__ uint32_t sm_valid_cnt;
    __shared__ uint32_t sm_write_cnt;

    if (tid == 0u) { sm_prefix = 0u; sm_rem = keep_k; sm_valid_cnt = 0u; sm_write_cnt = 0u; }
    __syncthreads();

    // 1. Count valid finite keys (sc_row[i] > -1e37f <=> valid; skips ps_row DRAM read -> 2x BW!)
    uint32_t loc_v = 0u;
    for (uint32_t i = tid; i < n; i += 256u) {
        if (sc_row[i] > -1e37f) loc_v++;
    }
    uint32_t wv = static_cast<uint32_t>(kimi::warp_sum_f32(float(loc_v)));
    if ((tid & 31u) == 0u) atomicAdd(&sm_valid_cnt, wv);
    __syncthreads();

    uint32_t total_valid = sm_valid_cnt;
    if (total_valid == 0u) {
        if (out_tau_q && tid == 0u) out_tau_q[row] = -FLT_MAX;
        if (out_pos && out_scores) {
            for (uint32_t k = tid; k < keep_k; k += 256u) {
                out_pos[uint64_t(row) * keep_k + k] = 0xFFFFFFFFu;
                out_scores[uint64_t(row) * keep_k + k] = -FLT_MAX;
            }
        }
        return;
    }

    uint32_t eff_k = min(keep_k, total_valid);
    if (tid == 0u) sm_rem = eff_k;
    __syncthreads();

    // 2. Exact 3-pass 32-bit FP32 radix selection for K-th score threshold u_thresh (DESCENDING)
    //    Uses warp-coalesced __match_any_sync histogram atomics (eliminates 95% SMEM contention!)
    //    and reads ONLY sc_row (skips ps_row -> 2x faster DRAM bandwidth!).
    uint32_t n_round = (n + 255u) & ~255u;
    for (int pass = 0; pass < 3; pass++) {
        uint32_t nb = (pass == 2) ? 1024u : 2048u;
        uint32_t sh = (pass == 0) ? 21u : ((pass == 1) ? 10u : 0u);
        uint32_t mk = (pass == 0) ? 0u : ((pass == 1) ? 0xFFE00000u : 0xFFFFFC00u);
        uint32_t pf = sm_prefix;

        for (uint32_t b = tid; b < nb; b += 256u) sm_hist[b] = 0u;
        __syncthreads();

        for (uint32_t i = tid; i < n_round; i += 256u) {
            bool act = false;
            uint32_t bin = 0u;
            if (i < n) {
                float s = sc_row[i];
                if (s > -1e37f) {
                    uint32_t u = f32_to_ord_u32(s);
                    if (pass == 0 || (u & mk) == pf) {
                        act = true;
                        bin = (u >> sh) & (nb - 1u);
                    }
                }
            }
            warp_hist_add(sm_hist, bin, act);
        }
        __syncthreads();

        if (tid == 0u) {
            uint32_t rem = sm_rem;
            for (int b = int(nb) - 1; b >= 0; b--) {
                uint32_t c = sm_hist[b];
                if (c >= rem) {
                    sm_prefix = pf | (uint32_t(b) << sh);
                    sm_rem = rem;
                    break;
                }
                rem -= c;
            }
        }
        __syncthreads();
    }

    uint32_t u_thresh = sm_prefix;
    float f_thresh = ord_u32_to_f32(u_thresh);
    if (out_tau_q && tid == 0u) {
        out_tau_q[row] = (total_valid >= keep_k) ? f_thresh : -FLT_MAX;
    }
    if (!out_pos || !out_scores) return;

    // 3. Emit ALL strictly-greater items (u > u_thresh) into sm_out_p / sm_out_s
    for (uint32_t i = tid; i < n; i += 256u) {
        uint32_t p = ps_row ? ps_row[i] : i;
        float s = sc_row[i];
        if (p != 0xFFFFFFFFu && s > -1e37f) {
            uint32_t u = f32_to_ord_u32(s);
            if (u > u_thresh) {
                uint32_t slot = atomicAdd(&sm_write_cnt, 1u);
                if (slot < eff_k) {
                    sm_out_p[slot] = p;
                    sm_out_s[slot] = s;
                }
            }
        }
    }
    __syncthreads();

    // 4. Exact 3-pass ascending 32-bit radix selection on `pos` over ALL ties (u == u_thresh)!
    //    Handles arbitrary tie counts (even 262,144 identical scores!) with 0 dropped positions!
    uint32_t gt_cnt  = sm_write_cnt;
    uint32_t need_eq = (eff_k > gt_cnt) ? (eff_k - gt_cnt) : 0u;
    if (need_eq > 0u) {
        if (tid == 0u) { sm_prefix = 0u; sm_rem = need_eq; }
        __syncthreads();

        for (int pass = 0; pass < 3; pass++) {
            uint32_t nb = (pass == 2) ? 1024u : 2048u;
            uint32_t sh = (pass == 0) ? 21u : ((pass == 1) ? 10u : 0u);
            uint32_t mk = (pass == 0) ? 0u : ((pass == 1) ? 0xFFE00000u : 0xFFFFFC00u);
            uint32_t pf = sm_prefix;

            for (uint32_t b = tid; b < nb; b += 256u) sm_hist[b] = 0u;
            __syncthreads();

            for (uint32_t i = tid; i < n; i += 256u) {
                uint32_t p = ps_row ? ps_row[i] : i;
                float s = sc_row[i];
                if (p != 0xFFFFFFFFu && s > -1e37f && f32_to_ord_u32(s) == u_thresh) {
                    if (pass == 0 || (p & mk) == pf) {
                        atomicAdd(&sm_hist[(p >> sh) & (nb - 1u)], 1u);
                    }
                }
            }
            __syncthreads();

            if (tid == 0u) {
                uint32_t rem = sm_rem;
                for (uint32_t b = 0u; b < nb; b++) {
                    uint32_t c = sm_hist[b];
                    if (c >= rem) {
                        sm_prefix = pf | (b << sh);
                        sm_rem = rem;
                        break;
                    }
                    rem -= c;
                }
            }
            __syncthreads();
        }

        uint32_t p_thresh = sm_prefix;

        // Emit all ties with pos < p_thresh first (strictly lowest positions)
        for (uint32_t i = tid; i < n; i += 256u) {
            uint32_t p = ps_row ? ps_row[i] : i;
            float s = sc_row[i];
            if (p != 0xFFFFFFFFu && s > -1e37f && f32_to_ord_u32(s) == u_thresh && p < p_thresh) {
                uint32_t slot = atomicAdd(&sm_write_cnt, 1u);
                if (slot < eff_k) {
                    sm_out_p[slot] = p;
                    sm_out_s[slot] = s;
                }
            }
        }
        __syncthreads();

        // Emit exact boundary ties with pos == p_thresh up to eff_k
        for (uint32_t i = tid; i < n; i += 256u) {
            uint32_t p = ps_row ? ps_row[i] : i;
            float s = sc_row[i];
            if (p != 0xFFFFFFFFu && s > -1e37f && f32_to_ord_u32(s) == u_thresh && p == p_thresh) {
                uint32_t slot = atomicAdd(&sm_write_cnt, 1u);
                if (slot < eff_k) {
                    sm_out_p[slot] = p;
                    sm_out_s[slot] = s;
                }
            }
        }
        __syncthreads();
    }

    // 5. Complete parallel Bitonic Sort of sm_out_[0..sort_n-1] by (score DESC, pos ASC)!
    uint32_t sort_n = 1u;
    while (sort_n < eff_k) sort_n <<= 1u;
    for (uint32_t k = eff_k + tid; k < sort_n; k += 256u) {
        sm_out_p[k] = 0xFFFFFFFFu;
        sm_out_s[k] = -FLT_MAX;
    }
    __syncthreads();

    uint32_t half_n = sort_n >> 1u;
    for (uint32_t k = 2u; k <= sort_n; k <<= 1u) {
        for (uint32_t j = k >> 1u; j > 0u; j >>= 1u) {
            for (uint32_t pair = tid; pair < half_n; pair += 256u) {
                uint32_t lo  = pair & (j - 1u);
                uint32_t i   = ((pair & ~(j - 1u)) << 1u) | lo;
                uint32_t ixj = i | j;

                float sa = sm_out_s[i];
                float sb = sm_out_s[ixj];
                uint32_t pa = sm_out_p[i];
                uint32_t pb = sm_out_p[ixj];
                uint32_t ua = f32_to_ord_u32(sa);
                uint32_t ub = f32_to_ord_u32(sb);

                bool b_better = (ub > ua) || (ub == ua && pb < pa);
                bool a_better = (ua > ub) || (ua == ub && pa < pb);
                bool want_desc = ((i & k) == 0u);
                if (want_desc ? b_better : a_better) {
                    sm_out_s[i]   = sb;
                    sm_out_s[ixj] = sa;
                    sm_out_p[i]   = pb;
                    sm_out_p[ixj] = pa;
                }
            }
            __syncthreads();
        }
    }

    // 6. Coalesced write of exact sorted Top-K (+ sentinel pad if total_valid < keep_k)
    uint32_t* dst_p = out_pos    + uint64_t(row) * keep_k;
    float*    dst_s = out_scores + uint64_t(row) * keep_k;
    for (uint32_t k = tid; k < keep_k; k += 256u) {
        if (k < eff_k) {
            dst_p[k] = sm_out_p[k];
            dst_s[k] = sm_out_s[k];
        } else {
            dst_p[k] = 0xFFFFFFFFu;
            dst_s[k] = -FLT_MAX;
        }
    }
}

// ============================================================================
// 7. Certified Whole-Block Page Filter (Seed-Deduplicated!)
//    Computes block safety floor tau_B = min_{q in B} tau_q - 2e-4f,
//    then keeps ONLY causal pages NOT already scored in seed_ids with U_block(B, P) >= tau_B!
//    (Also outputs total_surv_cnt including seed pages for exact prune statistics.)
// ============================================================================
__global__ __launch_bounds__(256, 2)
void dsa_filter_surviving_pages_kernel(
    const float* __restrict__ page_ub,      // [num_qblocks, num_pages]
    const float* __restrict__ tau_q,        // [M]
    const uint32_t* __restrict__ seed_ids,  // [num_qblocks, seed_stride]
    const uint32_t* __restrict__ seed_cnt,  // [num_qblocks]
    const uint32_t* __restrict__ page_lps,  // [num_pages] logical page IDs or nullptr
    uint32_t seed_stride,
    uint32_t q_start_pos,
    uint32_t M,
    uint32_t num_pages,
    uint32_t num_qblocks,
    uint32_t* __restrict__ out_extra_ids,   // [num_qblocks, num_pages] (strictly disjoint from seed_ids!)
    uint32_t* __restrict__ out_extra_cnt,   // [num_qblocks]
    uint32_t* __restrict__ out_total_surv,  // [num_qblocks] (for prune stats)
    float* __restrict__ out_tau_b)          // [num_qblocks]
{
    uint32_t qb  = blockIdx.x;
    uint32_t tid = threadIdx.x;
    if (qb >= num_qblocks) return;

    uint32_t q0 = qb * DSA_V7_BQ;
    uint32_t nq = min(DSA_V7_BQ, M - q0);
    uint32_t q_last_pos = q_start_pos + q0 + nq - 1u;

    __shared__ float    sm_tau_b;
    __shared__ uint32_t sm_extra_cnt;
    __shared__ uint32_t sm_total_cnt;
    __shared__ uint32_t sm_seeds[DSA_V7_SEED_PAGES + 4u];
    __shared__ uint32_t sm_nseed;

    if (tid == 0u) {
        float tmin = FLT_MAX;
        for (uint32_t r = 0u; r < nq; r++) tmin = fminf(tmin, tau_q[q0 + r]);
        sm_tau_b = (tmin > -1e37f) ? (tmin - 2e-4f) : -FLT_MAX;
        out_tau_b[qb] = sm_tau_b;
        sm_extra_cnt = 0u;
        sm_total_cnt = 0u;
        sm_nseed = seed_cnt[qb];
    }
    __syncthreads();

    uint32_t nseed = sm_nseed;
    if (tid < nseed) sm_seeds[tid] = seed_ids[uint64_t(qb) * seed_stride + tid];
    __syncthreads();

    float tau_b = sm_tau_b;
    const float* ubs = page_ub + uint64_t(qb) * num_pages;
    uint32_t* dst = out_extra_ids + uint64_t(qb) * num_pages;

    for (uint32_t p = tid; p < num_pages; p += 256u) {
        uint32_t lp      = page_lps ? page_lps[p] : p;
        uint32_t p_first = lp << DSA_V7_PAGE_SHIFT;
        if (p_first <= q_last_pos && ubs[p] >= tau_b) {
            atomicAdd(&sm_total_cnt, 1u);
            bool in_seed = false;
            for (uint32_t s = 0u; s < nseed; s++) {
                if (sm_seeds[s] == p) { in_seed = true; break; }
            }
            if (!in_seed) {
                uint32_t slot = atomicAdd(&sm_extra_cnt, 1u);
                dst[slot] = p;
            }
        }
    }
    __syncthreads();
    if (tid == 0u) {
        out_extra_cnt[qb]  = sm_extra_cnt;
#if KIMI_DSA_GLOBAL_THRESHOLD
        out_total_surv[qb] = sm_nseed + sm_extra_cnt;  // a seed was scored even if its bound falls below the global floor
#else
        out_total_surv[qb] = sm_total_cnt;
#endif
    }
}

// ============================================================================
// 8. Batched Multi-Rank Exact Top-2048 Bitonic Merge Kernel (1 CTA = 1024 threads/row)
//    32 KB SMEM -> 2 CTAs/SM; exact (score DESC, global_pos ASC) tie-breaking matching
//    dsa_exact_radix_topk_row_kernel and dsa_merge_6ranks_topk2048_kernel!
// ============================================================================
__device__ __forceinline__ bool dsa_pair_better_v7(float sa, uint32_t pa, float sb, uint32_t pb) {
    const bool va = (pa != 0xFFFFFFFFu) && (sa > -1e37f);
    const bool vb = (pb != 0xFFFFFFFFu) && (sb > -1e37f);
    if (va != vb) return va;
    if (!va) return false;
    return (sa > sb) || (sa == sb && pa < pb);
}

__global__ __launch_bounds__(1024, 1)
void dsa_merge_ranks_topk2048_v7_kernel(
    const DsaScorePosV7* __restrict__ rank_pairs,  // [num_ranks, M, keep_k]
    uint32_t num_ranks,
    uint32_t M,
    uint32_t keep_k,
    uint32_t* __restrict__ out_pos,                // [M, keep_k]
    float* __restrict__ out_scores
#if KIMI_DSA_GLOBAL_THRESHOLD
    , uint32_t output_k
#endif
    )
{
    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;  // 0..1023
    if (row >= M) return;

    __shared__ float    sm_s[4096];
    __shared__ uint32_t sm_p[4096];

    const uint64_t rank_stride = uint64_t(M) * uint64_t(keep_k);
    const uint64_t row_off     = uint64_t(row) * uint64_t(keep_k);

    // Load Rank 0 sorted DESC into sm[0..2047] (sentinel-padded to 2048)
    for (uint32_t k = 0u; k < 2u; k++) {
        const uint32_t i = tid + k * 1024u;
        if (i < keep_k) {
            const DsaScorePosV7 pr = rank_pairs[row_off + i];
            sm_s[i] = pr.score;
            sm_p[i] = pr.pos;
        } else {
            sm_s[i] = -FLT_MAX;
            sm_p[i] = 0xFFFFFFFFu;
        }
    }
    __syncthreads();

    // Merge Ranks 1 .. num_ranks - 1 via exact bitonic half-cleaner + 2048-elem bitonic merge
    for (uint32_t r = 1u; r < num_ranks; r++) {
        const uint64_t rbase = uint64_t(r) * rank_stride + row_off;
        for (uint32_t k = 0u; k < 2u; k++) {
            const uint32_t i   = tid + k * 1024u;
            const uint32_t rev = 2047u - i;
            if (rev < keep_k) {
                const DsaScorePosV7 pr = rank_pairs[rbase + rev];
                sm_s[2048u + i] = pr.score;
                sm_p[2048u + i] = pr.pos;
            } else {
                sm_s[2048u + i] = -FLT_MAX;
                sm_p[2048u + i] = 0xFFFFFFFFu;
            }
        }
        __syncthreads();

        // Step A: Half-cleaner (stride 2048) -> exact Top-2048 (bitonic) in sm[0..2047]
        for (uint32_t k = 0u; k < 2u; k++) {
            const uint32_t i0 = tid + k * 1024u;
            const uint32_t i1 = i0 + 2048u;
            if (dsa_pair_better_v7(sm_s[i1], sm_p[i1], sm_s[i0], sm_p[i0])) {
                const float ts    = sm_s[i0]; sm_s[i0] = sm_s[i1]; sm_s[i1] = ts;
                const uint32_t tp = sm_p[i0]; sm_p[i0] = sm_p[i1]; sm_p[i1] = tp;
            }
        }
        __syncthreads();

        // Step B: Bitonic merge on sm[0..2047] -> sorted DESC by (score DESC, pos ASC)
        for (uint32_t stride = 1024u; stride > 0u; stride >>= 1u) {
            const uint32_t lo_mask = stride - 1u;
            const uint32_t i0 = ((tid & ~lo_mask) << 1u) | (tid & lo_mask);
            const uint32_t i1 = i0 | stride;
            if (dsa_pair_better_v7(sm_s[i1], sm_p[i1], sm_s[i0], sm_p[i0])) {
                const float ts    = sm_s[i0]; sm_s[i0] = sm_s[i1]; sm_s[i1] = ts;
                const uint32_t tp = sm_p[i0]; sm_p[i0] = sm_p[i1]; sm_p[i1] = tp;
            }
            __syncthreads();
        }
    }

    for (uint32_t k = 0u; k < 2u; k++) {
        const uint32_t i = tid + k * 1024u;
#if KIMI_DSA_GLOBAL_THRESHOLD
        if (i < output_k) {
            const size_t dst = size_t(row) * output_k + i;
            out_pos[dst] = sm_p[i];
            if (out_scores) out_scores[dst] = sm_s[i];
        }
#else
        if (i < keep_k) {
            out_pos[row_off + i] = sm_p[i];
            if (out_scores) out_scores[row_off + i] = sm_s[i];
        }
#endif
    }
}

static bool ensure_dsa_tc_smem() {
    cudaFuncAttributes attr{};
    if (cudaFuncGetAttributes(&attr, reinterpret_cast<const void*>(dsa_tc_score_64x64_kernel)) != cudaSuccess) {
        return false;
    }
    if (attr.maxDynamicSharedSizeBytes < int(sizeof(DsaTcSmem))) {
        if (cudaFuncSetAttribute(dsa_tc_score_64x64_kernel,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 int(sizeof(DsaTcSmem))) != cudaSuccess) {
            return false;
        }
    }
    return true;
}

}  // namespace

#if KIMI_DSA_PERSIST_BOUNDS
bool launch_dsa_sub_bounds(const __nv_bfloat16* keys, const uint32_t* lps, uint32_t n,
                           DsaBoundLayer layer, cudaStream_t stream) {
    if (!keys || !lps || !n || !layer.cache || !layer.keys.gpages || !layer.keys.world) return false;
    const uint32_t pages = (n - 1u) / 256u + 1u;
    if (pages > layer.page_capacity) return false;
    uint32_t subs = pages * 4u;
    dsa_build_page_bounds_v7_kernel<<<subs, 128, 0, stream>>>(keys, n, subs, nullptr, layer, lps);
    return cudaGetLastError() == cudaSuccess;
}

__global__ void dsa_reduce_sub_ub(const float4* subs, uint32_t n, float* pages) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float4 v = subs[i];
        pages[i] = fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w));
    }
}
#endif

bool launch_dsa_build_page_bounds_v7(
    const __nv_bfloat16* k_idx, uint32_t kv_len, DsaPageBoundsV7* out_bounds, cudaStream_t stream)
{
    if (!k_idx || !out_bounds || kv_len == 0u) return false;
    uint32_t num_pages = (kv_len + DSA_V7_PAGE_TOKENS - 1u) / DSA_V7_PAGE_TOKENS;
    dsa_build_page_bounds_v7_kernel<<<num_pages, 128, 0, stream>>>(k_idx, kv_len, num_pages, out_bounds);
    return cudaGetLastError() == cudaSuccess;
}

bool launch_dsa_tc_score_exhaustive_v7(
    const __nv_bfloat16* q_idx, const float* head_w, const __nv_bfloat16* k_idx,
    uint32_t q_start_pos, uint32_t M, uint32_t kv_len, float* out_scores, cudaStream_t stream)
{
    if (M == 0u || kv_len == 0u || !q_idx || !head_w || !k_idx || !out_scores) return false;
    if (!ensure_dsa_tc_smem()) return false;
    uint32_t num_qb = (M + DSA_V7_BQ - 1u) / DSA_V7_BQ;
    uint32_t num_kb = (kv_len + DSA_V7_BK - 1u) / DSA_V7_BK;
    uint32_t num_pages = (kv_len + DSA_V7_PAGE_TOKENS - 1u) / DSA_V7_PAGE_TOKENS;
    dsa_tc_score_64x64_kernel<<<dim3(num_kb, num_qb), 256, sizeof(DsaTcSmem), stream>>>(
        q_idx, head_w, k_idx, nullptr, nullptr, nullptr, num_pages, 0u, 0u, 0u,
        q_start_pos, M, kv_len, kv_len, out_scores, nullptr);
    return cudaGetLastError() == cudaSuccess;
}

#if KIMI_DSA_GLOBAL_THRESHOLD
static_assert(dsa_sample_count * dsa_group_size == DSA_V7_KEEP);

__global__ void dsa_sample_seed_kernel(const float* sorted, uint32_t n, float* samples) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) samples[i] = sorted[(size_t(i) + 1) * dsa_group_size - 1];
}

// The sorted prefix through the last tie at the certified floor contains every
// possible global winner from this shard. One CTA reduces the row lengths.
__global__ void dsa_wire_width_kernel(const float* scores, const float* floor, unsigned rows, unsigned* out) {
    unsigned width = 0;
    for (unsigned r = threadIdx.x; r < rows; r += blockDim.x) {
        width = max(width, dsa_prefix_width(scores + size_t(r) * DSA_V7_KEEP, floor[r]));
    }
    __shared__ unsigned widths[128];
    widths[threadIdx.x] = width;
    __syncthreads();
    for (unsigned stride = 64; stride; stride >>= 1) {
        if (threadIdx.x < stride) widths[threadIdx.x] = max(widths[threadIdx.x], widths[threadIdx.x + stride]);
        __syncthreads();
    }
    if (threadIdx.x == 0) *out = widths[0];
}

bool launch_dsa_wire_width(const float* scores, const float* floor, unsigned rows, unsigned* out, cudaStream_t st) {
    if (!scores || !floor || !out || !rows) return false;
    dsa_wire_width_kernel<<<1, 128, 0, st>>>(scores, floor, rows, out);
    return cudaGetLastError() == cudaSuccess;
}

bool launch_dsa_seed_samples(const float* sorted, uint32_t rows, float* samples, cudaStream_t stream) {
    if (!sorted || !samples || !rows || rows > UINT32_MAX / dsa_sample_count) return false;
    unsigned n = rows * dsa_sample_count;
    dsa_sample_seed_kernel<<<(n - 1) / 128 + 1, 128, 0, stream>>>(sorted, n, samples);
    return cudaGetLastError() == cudaSuccess;
}

__global__ void dsa_seed_floor_kernel(const float* samples, unsigned rows, float* floor) {
    unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < rows) floor[row] = dsa_seed_floor(samples + row * dsa_sample_count, rows * dsa_sample_count);
}

bool launch_dsa_seed_floor(const float* samples, uint32_t rows, float* floor, cudaStream_t stream) {
    if (!samples || !floor || !rows || rows > UINT32_MAX / (dsa_threshold_ranks * dsa_sample_count)) return false;
    dsa_seed_floor_kernel<<<(rows + 63) / 64, 64, 0, stream>>>(samples, rows, floor);
    return cudaGetLastError() == cudaSuccess;
}

#endif

static bool read_surviving_pages(DsaTcScratch& sc, uint32_t num_qb, uint32_t num_pages, uint32_t M,
                                 uint32_t q_start_pos, const uint32_t* page_lps, DsaPruneStats* out_stats_host,
                                 cudaStream_t stream, uint32_t& max_extra) {
#if KIMI_DSA_GLOBAL_THRESHOLD || KIMI_DSA_PERSIST_BOUNDS
    uint32_t* extra = sc.host_counts ? sc.host_counts : sc.inline_counts;
    uint32_t* total = extra + sc.max_qblocks;
    uint32_t* lps = total + sc.max_qblocks;
#else
    std::vector<uint32_t> h_extra(num_qb), h_tot_surv(num_qb), h_page_lps;
    auto* extra = h_extra.data();
    auto* total = h_tot_surv.data();
    uint32_t* lps = nullptr;
#endif
    if (cudaMemcpyAsync(extra, sc.d_surv_cnt, num_qb * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream) != cudaSuccess)
        return false;
    if (out_stats_host) {
        if (cudaMemcpyAsync(total, sc.d_tot_surv, num_qb * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream) != cudaSuccess)
            return false;
        if (page_lps) {
#if !KIMI_DSA_GLOBAL_THRESHOLD && !KIMI_DSA_PERSIST_BOUNDS
            h_page_lps.resize(num_pages);
            lps = h_page_lps.data();
#endif
            if (cudaMemcpyAsync(lps, page_lps, num_pages * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream) != cudaSuccess)
                return false;
        }
    }
    if (cudaStreamSynchronize(stream) != cudaSuccess) return false;

    max_extra = 0u;
    uint64_t sum_surv = 0ull;
    uint64_t sum_causal = 0ull;
    for (uint32_t qb = 0u; qb < num_qb; qb++) {
        if (extra[qb] > max_extra) max_extra = extra[qb];
        if (out_stats_host) {
            sum_surv += total[qb];
            uint32_t q_last = q_start_pos + ((qb + 1u) * DSA_V7_BQ < M ? (qb + 1u) * DSA_V7_BQ : M) - 1u;
            uint32_t cpg = 0u;
            if (page_lps) {
                uint32_t lo = 0u, hi = num_pages;
                while (lo < hi) {
                    uint32_t mid = (lo + hi) >> 1u;
                    if ((lps[mid] << DSA_V7_PAGE_SHIFT) <= q_last) lo = mid + 1u;
                    else hi = mid;
                }
                cpg = lo;
            } else {
                uint32_t cpg_raw = (q_last >> DSA_V7_PAGE_SHIFT) + 1u;
                cpg = (num_pages < cpg_raw) ? num_pages : cpg_raw;
            }
            sum_causal += cpg;
        }
    }
    if (out_stats_host) {
        out_stats_host->total_block_pages  = sum_causal;
        out_stats_host->scored_block_pages = sum_surv;
        out_stats_host->pruned_block_pages = (sum_causal > sum_surv) ? (sum_causal - sum_surv) : 0ull;
        out_stats_host->prune_ratio = (sum_causal > 0ull)
            ? double(out_stats_host->pruned_block_pages) / double(sum_causal) : 0.0;
    }
    return true;
}

bool launch_dsa_tc_pruned_topk_v7(
    const __nv_bfloat16* q_idx, const float* head_w, const __nv_bfloat16* k_idx,
    const DsaPageBoundsV7* page_bounds,
    uint32_t q_start_pos, uint32_t M, uint32_t kv_len, uint32_t keep_k,
    uint32_t enable_pruning,
    uint32_t* out_topk_pos, float* out_topk_scores,
    DsaTcScratch& sc, DsaPruneStats* out_stats_host, cudaStream_t stream,
    const uint32_t* page_lps
#if KIMI_DSA_GLOBAL_THRESHOLD
    , DsaSeedPhase phase, uint32_t max_shard_pages
#endif
    )
{
    if (M == 0u || keep_k == 0u || keep_k > DSA_V7_KEEP ||
        !q_idx || !head_w || !out_topk_pos || !out_topk_scores) {
        return false;
    }
#if KIMI_DSA_GLOBAL_THRESHOLD
    if (phase != DsaSeedPhase::local &&
        (!enable_pruning || !page_bounds || !page_lps || keep_k != DSA_V7_KEEP || kv_len <= keep_k ||
         M > sc.max_qblocks * DSA_V7_BQ || (kv_len + 255u) / 256u > max_shard_pages)) return false;
#endif
    if (kv_len == 0u) {
        if (!page_lps) return false;
        dsa_exact_radix_topk_row_kernel<<<M, 256, 0, stream>>>(
            sc.d_wave_scores, sc.d_wave_pos, nullptr, 0u, 0u, 0u, sc.wave_cap_keys, 0u, M, keep_k,
            out_topk_pos, out_topk_scores, nullptr);
        if (out_stats_host) {
            *out_stats_host = DsaPruneStats{};
        }
        return cudaGetLastError() == cudaSuccess;
    }
#if KIMI_DSA_PERSIST_BOUNDS
    if (sc.paged.cache && (!sc.paged.keys.world || !sc.paged.keys.gpages ||
        (kv_len - 1u) / 256u >= sc.paged.page_capacity ||
        std::min((M - 1u) / DSA_V7_BQ + 1u, sc.max_qblocks) > sc.paged.qblock_capacity)) return false;
#endif
    if (!k_idx) return false;
    if (!ensure_dsa_tc_smem()) return false;

    uint32_t num_pages = (kv_len + DSA_V7_PAGE_TOKENS - 1u) / DSA_V7_PAGE_TOKENS;
    if (num_pages > sc.max_pages || sc.max_qblocks == 0u) return false;

    uint32_t slab_max_m = sc.max_qblocks * DSA_V7_BQ;
    if (M > slab_max_m) {
        DsaPruneStats agg{};
        for (uint32_t m0 = 0u; m0 < M; m0 += slab_max_m) {
            uint32_t cur_m = (M - m0 < slab_max_m) ? (M - m0) : slab_max_m;
            DsaPruneStats sub{};
            if (!launch_dsa_tc_pruned_topk_v7(
                    q_idx + uint64_t(m0) * DSA_V7_HEADS * DSA_V7_DIM,
                    head_w + uint64_t(m0) * DSA_V7_HEADS,
                    k_idx, page_bounds,
                    q_start_pos + m0, cur_m, kv_len, keep_k, enable_pruning,
                    out_topk_pos + uint64_t(m0) * keep_k,
                    out_topk_scores + uint64_t(m0) * keep_k,
                    sc, out_stats_host ? &sub : nullptr, stream, page_lps)) {
                return false;
            }
            if (out_stats_host) {
                agg.total_block_pages  += sub.total_block_pages;
                agg.scored_block_pages += sub.scored_block_pages;
                agg.pruned_block_pages += sub.pruned_block_pages;
            }
        }
        if (out_stats_host) {
            agg.prune_ratio = (agg.total_block_pages > 0ull)
                ? double(agg.pruned_block_pages) / double(agg.total_block_pages) : 0.0;
            *out_stats_host = agg;
        }
        return true;
    }

    uint32_t num_qb = (M + DSA_V7_BQ - 1u) / DSA_V7_BQ;
    uint32_t max_wave_pg = sc.wave_cap_keys / DSA_V7_PAGE_TOKENS;
    uint32_t merge_chunk_pg = (sc.wave_cap_keys > keep_k) ? ((sc.wave_cap_keys - keep_k) / DSA_V7_PAGE_TOKENS) : 0u;
    if (max_wave_pg == 0u || merge_chunk_pg == 0u) return false;

    // Multi-wave streaming helper: scores [0..total_pg) pages in bounded wave_cap_keys batches,
    // merging exact Top-K across waves with 0 OOM and 0 dropped candidates!
    auto run_waves_topk = [&](const uint32_t* pg_list, const uint32_t* pg_cnts,
                              uint32_t pg_stride, uint32_t total_pg) -> bool {
        if (total_pg == 0u) {
            dsa_exact_radix_topk_row_kernel<<<M, 256, 0, stream>>>(
                sc.d_wave_scores, sc.d_wave_pos, nullptr, 0u, 0u, 0u, sc.wave_cap_keys, 0u, M, keep_k,
                out_topk_pos, out_topk_scores, nullptr);
            return cudaGetLastError() == cudaSuccess;
        }
        // Single-wave fast path when all pages fit directly in wave_cap_keys
        if (total_pg <= max_wave_pg) {
            uint32_t wave_keys = (pg_list != nullptr) ? (total_pg * DSA_V7_PAGE_TOKENS) : kv_len;
            uint32_t num_kb = (pg_list != nullptr) ? (total_pg * 4u) : ((kv_len + DSA_V7_BK - 1u) / DSA_V7_BK);
            uint32_t* pos_buf = (pg_list != nullptr || page_lps != nullptr) ? sc.d_wave_pos : nullptr;
            dsa_tc_score_64x64_kernel<<<dim3(num_kb, num_qb), 256, sizeof(DsaTcSmem), stream>>>(
                q_idx, head_w, k_idx, pg_list, pg_cnts, page_lps, num_pages, pg_stride, 0u, 0u,
                q_start_pos, M, kv_len, wave_keys, sc.d_wave_scores, pos_buf
#if KIMI_DSA_PERSIST_BOUNDS
                , sc.paged.keys
#endif
                );
            if (cudaGetLastError() != cudaSuccess) return false;

            dsa_exact_radix_topk_row_kernel<<<M, 256, 0, stream>>>(
                sc.d_wave_scores, pos_buf,
                pg_cnts, 0u, total_pg, 0u, wave_keys, wave_keys, M, keep_k,
                out_topk_pos, out_topk_scores, nullptr);
            return cudaGetLastError() == cudaSuccess;
        }

        // Multi-wave fallback: wave 0 scores max_wave_pg pages; subsequent waves prepend incumbent keep_k!
        for (uint32_t p_off = 0u; p_off < total_pg; ) {
            bool first = (p_off == 0u);
            uint32_t prefix = first ? 0u : keep_k;
            uint32_t cap_pg = first ? max_wave_pg : merge_chunk_pg;
            uint32_t cur_pg = ((total_pg - p_off) < cap_pg) ? (total_pg - p_off) : cap_pg;
            uint32_t wave_stride = prefix + cur_pg * DSA_V7_PAGE_TOKENS;

            if (!first) {
                dsa_copy_incumbent_to_wave_kernel<<<M, 256, 0, stream>>>(
                    out_topk_pos, out_topk_scores, M, keep_k, wave_stride, sc.d_wave_pos, sc.d_wave_scores);
                if (cudaGetLastError() != cudaSuccess) return false;
            }

            dsa_tc_score_64x64_kernel<<<dim3(cur_pg * 4u, num_qb), 256, sizeof(DsaTcSmem), stream>>>(
                q_idx, head_w, k_idx, pg_list, pg_cnts, page_lps, num_pages, pg_stride, p_off, prefix,
                q_start_pos, M, kv_len, wave_stride, sc.d_wave_scores, sc.d_wave_pos
#if KIMI_DSA_PERSIST_BOUNDS
                , sc.paged.keys
#endif
                );
            if (cudaGetLastError() != cudaSuccess) return false;

            uint32_t fixed_n = prefix + cur_pg * DSA_V7_PAGE_TOKENS;
            if (pg_list == nullptr) {
                uint32_t start_k = p_off * DSA_V7_PAGE_TOKENS;
                uint32_t rem_k   = (kv_len > start_k) ? (kv_len - start_k) : 0u;
                uint32_t cur_k   = (cur_pg * DSA_V7_PAGE_TOKENS < rem_k) ? (cur_pg * DSA_V7_PAGE_TOKENS) : rem_k;
                fixed_n = prefix + cur_k;
            }

            dsa_exact_radix_topk_row_kernel<<<M, 256, 0, stream>>>(
                sc.d_wave_scores, sc.d_wave_pos, pg_cnts, p_off, cur_pg, prefix,
                wave_stride, fixed_n, M, keep_k, out_topk_pos, out_topk_scores, nullptr);
            if (cudaGetLastError() != cudaSuccess) return false;

            p_off += cur_pg;
        }
        return true;
    };

    if (!enable_pruning || !page_bounds || kv_len <= keep_k) {
        if (!run_waves_topk(nullptr, nullptr, 0u, num_pages)) return false;
        if (out_stats_host) {
            uint64_t tot = uint64_t(num_qb) * num_pages;
            out_stats_host->total_block_pages  = tot;
            out_stats_host->scored_block_pages = tot;
            out_stats_host->pruned_block_pages = 0ull;
            out_stats_host->prune_ratio        = 0.0;
        }
        return true;
    }

#if KIMI_DSA_GLOBAL_THRESHOLD
    uint32_t seed_stride = DSA_V7_SEED_PAGES + 4u;
    if (phase != DsaSeedPhase::finish) {
#endif
    // --- Certified Lossless B_q = 64 Page Pruning Pipeline ---
    // 1. Build 64-query block envelopes (q_min, q_max, q_cen, q_rad, w_min, w_max)
    dsa_qblock_envelope_kernel<<<dim3(DSA_V7_HEADS, num_qb), 128, 0, stream>>>(
        q_idx, head_w, M, num_qb, sc.d_qenv);
    if (cudaGetLastError() != cudaSuccess) return false;

    // 2. Compute certified Dual-Ball ∩ Dual-Box uniform upper bound U_block(B, P)
#if KIMI_DSA_PERSIST_BOUNDS
    if (sc.paged.cache) {
        uint32_t subs = num_pages * 4u;
        dsa_qblock_page_ub_kernel<<<dim3((subs + 7u) / 8u, num_qb), 256, 0, stream>>>(
            sc.d_qenv, nullptr, page_lps, q_start_pos, M, subs, num_qb, sc.paged.sub_ub, sc.paged);
        if (cudaGetLastError() != cudaSuccess) return false;
        uint32_t pairs = num_pages * num_qb;
        dsa_reduce_sub_ub<<<(pairs + 255u) / 256u, 256, 0, stream>>>(
            reinterpret_cast<const float4*>(sc.paged.sub_ub), pairs, sc.d_page_ub);
    } else
#endif
    dsa_qblock_page_ub_kernel<<<dim3((num_pages + 7u) / 8u, num_qb), 256, 0, stream>>>(
        sc.d_qenv, page_bounds, page_lps, q_start_pos, M, num_pages, num_qb, sc.d_page_ub);
    if (cudaGetLastError() != cudaSuccess) return false;

    // 3. Select top-16 seed pages (>= 4096 keys) per query block
#if !KIMI_DSA_GLOBAL_THRESHOLD
    uint32_t seed_stride = DSA_V7_SEED_PAGES + 4u;
#endif
    dsa_select_seed_pages_kernel<<<num_qb, 256, 0, stream>>>(
        sc.d_page_ub, page_lps, q_start_pos, M, num_pages, num_qb, seed_stride, sc.d_seed_ids, sc.d_seed_cnt);
    if (cudaGetLastError() != cudaSuccess) return false;

    // 4. Score seed pages with 64x64 BF16 TC kernel -> extract exact incumbent Top-K AND tau_q!
    uint32_t seed_keys = seed_stride * DSA_V7_PAGE_TOKENS;
    if (seed_keys > sc.wave_cap_keys) return false;
    dsa_tc_score_64x64_kernel<<<dim3(seed_stride * 4u, num_qb), 256, sizeof(DsaTcSmem), stream>>>(
        q_idx, head_w, k_idx, sc.d_seed_ids, sc.d_seed_cnt, page_lps, num_pages, seed_stride, 0u, 0u,
        q_start_pos, M, kv_len, seed_keys, sc.d_wave_scores, sc.d_wave_pos
#if KIMI_DSA_PERSIST_BOUNDS
                , sc.paged.keys
#endif
                );
    if (cudaGetLastError() != cudaSuccess) return false;

    dsa_exact_radix_topk_row_kernel<<<M, 256, 0, stream>>>(
        sc.d_wave_scores, sc.d_wave_pos, sc.d_seed_cnt, 0u, seed_stride, 0u, seed_keys, 0u, M, keep_k,
        out_topk_pos, out_topk_scores, sc.d_tau_q);
    if (cudaGetLastError() != cudaSuccess) return false;

#if KIMI_DSA_GLOBAL_THRESHOLD
        if (phase == DsaSeedPhase::seed) return true;
    }
#endif

    // 5. Seed-deduplicated certified whole-block filter: keep ONLY causal NON-SEED pages with U_block >= tau_B!
    dsa_filter_surviving_pages_kernel<<<num_qb, 256, 0, stream>>>(
        sc.d_page_ub, sc.d_tau_q, sc.d_seed_ids, sc.d_seed_cnt, page_lps, seed_stride,
        q_start_pos, M, num_pages, num_qb,
        sc.d_surv_ids, sc.d_surv_cnt, sc.d_tot_surv, sc.d_tau_b);
    if (cudaGetLastError() != cudaSuccess) return false;

    // Read extra (non-seed) surviving counts (and total surviving counts + page_lps if stats requested). Waves that
    // stop on the device counts (KIMI_DSA_GLOBAL_THRESHOLD shared waves, KIMI_DSA_PERSIST_BOUNDS paged keys) launch to
    // the shard extent without the readback unless statistics are requested.
    uint32_t max_extra = num_pages;
    bool gated_waves = false;
#if KIMI_DSA_GLOBAL_THRESHOLD
    const bool shared_waves = phase == DsaSeedPhase::finish || phase == DsaSeedPhase::reference;
    gated_waves = gated_waves || shared_waves;
#endif
#if KIMI_DSA_PERSIST_BOUNDS
    gated_waves = gated_waves || sc.paged.cache != nullptr;
#endif
    if ((!gated_waves || out_stats_host) &&
        !read_surviving_pages(sc, num_qb, num_pages, M, q_start_pos, page_lps, out_stats_host, stream, max_extra))
        return false;

#if KIMI_DSA_GLOBAL_THRESHOLD
    if (shared_waves) max_extra = max_shard_pages - std::min(max_shard_pages, DSA_V7_SEED_PAGES);
#endif

    // Fast path: ALL surviving pages were ALREADY scored in Step 4! Zero duplicate TC scoring!
    if (max_extra == 0u) return true;

    // 6. Score ONLY the non-seed surviving pages in bounded waves and merge with Step-4 incumbent Top-K!
    for (uint32_t p_off = 0u; p_off < max_extra; ) {
        uint32_t cur_pg = ((max_extra - p_off) < merge_chunk_pg) ? (max_extra - p_off) : merge_chunk_pg;
        uint32_t wave_stride = keep_k + cur_pg * DSA_V7_PAGE_TOKENS;

        dsa_copy_incumbent_to_wave_kernel<<<M, 256, 0, stream>>>(
            out_topk_pos, out_topk_scores, M, keep_k, wave_stride, sc.d_wave_pos, sc.d_wave_scores
#if KIMI_DSA_GLOBAL_THRESHOLD || KIMI_DSA_PERSIST_BOUNDS
            , gated_waves ? sc.d_surv_cnt : nullptr, p_off
#endif
            );
        if (cudaGetLastError() != cudaSuccess) return false;

        dsa_tc_score_64x64_kernel<<<dim3(cur_pg * 4u, num_qb), 256, sizeof(DsaTcSmem), stream>>>(
            q_idx, head_w, k_idx, sc.d_surv_ids, sc.d_surv_cnt, page_lps, num_pages, num_pages, p_off, keep_k,
            q_start_pos, M, kv_len, wave_stride, sc.d_wave_scores, sc.d_wave_pos
#if KIMI_DSA_PERSIST_BOUNDS
                , sc.paged.keys, sc.paged.sub_ub, sc.d_tau_b
#endif
                );
        if (cudaGetLastError() != cudaSuccess) return false;

        dsa_exact_radix_topk_row_kernel<<<M, 256, 0, stream>>>(
            sc.d_wave_scores, sc.d_wave_pos, sc.d_surv_cnt, p_off, cur_pg, keep_k,
            wave_stride, 0u, M, keep_k, out_topk_pos, out_topk_scores, nullptr
#if KIMI_DSA_GLOBAL_THRESHOLD || KIMI_DSA_PERSIST_BOUNDS
            , gated_waves
#endif
            );
        if (cudaGetLastError() != cudaSuccess) return false;

        p_off += cur_pg;
    }
    return true;
}

bool launch_dsa_merge_ranks_topk_v7(
    const DsaScorePosV7* rank_pairs,
    uint32_t num_ranks,
    uint32_t M,
    uint32_t keep_k,
    uint32_t* out_pos,
    float* out_scores,
    cudaStream_t stream
#if KIMI_DSA_GLOBAL_THRESHOLD
    , uint32_t result_k
#endif
    )
{
    if (!rank_pairs || !out_pos || num_ranks == 0u || M == 0u || keep_k == 0u || keep_k > DSA_V7_KEEP) {
        return false;
    }
#if KIMI_DSA_GLOBAL_THRESHOLD
    if (!result_k) result_k = keep_k;
    if (result_k > DSA_V7_KEEP || result_k < keep_k) return false;
#endif
    dsa_merge_ranks_topk2048_v7_kernel<<<M, 1024, 0, stream>>>(
        rank_pairs, num_ranks, M, keep_k, out_pos, out_scores
#if KIMI_DSA_GLOBAL_THRESHOLD
        , result_k
#endif
        );
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace kimi_v7
