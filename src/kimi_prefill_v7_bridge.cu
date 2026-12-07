// kimi_prefill_v7_bridge.cu — Complete High-Throughput M <= 4096 Prefill Engine Bridge
#include "kimi_prefill_v7_bridge.h"
#include "../include/kimi_comm_v5_ext.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

extern "C" {
void kimi_comm_v5_prefill_sp_rs_send_bf16(
    const CommV5DevMem* mem,
    const comm_v5_bf16_t* local_in,
    uint32_t total_rows,
    uint32_t cols,
    uint32_t slice_off,
    uint32_t slice_cap,
    uint32_t prefill_slot,
    cudaStream_t stream);

void kimi_comm_v5_prefill_sp_rs_reduce_add_bf16(
    const CommV5DevMem* mem,
    comm_v5_bf16_t* dst_prefix_sp,
    uint32_t total_rows,
    uint32_t cols,
    uint32_t slice_off,
    uint32_t slice_cap,
    uint32_t prefill_slot,
    cudaStream_t stream);

void kimi_comm_v5_prefill_sp_ag_mxfp8_send(
    const CommV5DevMem* mem,
    const uint8_t* owner_fp8,
    const uint8_t* owner_sc,
    uint32_t total_rows,
    uint32_t cols,
    uint32_t slice_off,
    uint32_t slice_cap,
    uint32_t prefill_slot,
    cudaStream_t stream);

void kimi_comm_v5_prefill_sp_ag_mxfp8_wait(
    const CommV5DevMem* mem,
    uint8_t* out_fp8,
    uint8_t* out_sc,
    uint32_t total_rows,
    uint32_t cols,
    uint32_t slice_off,
    uint32_t slice_cap,
    uint32_t prefill_slot,
    cudaStream_t stream);

void kimi_comm_v5_prefill_sp_ag_bf16_send(
    const CommV5DevMem* mem,
    const comm_v5_bf16_t* owner_bf16,
    const uint8_t* owner_fp8_opt,
    const uint8_t* owner_sc_opt,
    uint32_t total_rows,
    uint32_t cols,
    uint32_t slice_off,
    uint32_t slice_cap,
    uint32_t prefill_slot,
    cudaStream_t stream);

void kimi_comm_v5_prefill_sp_ag_bf16_wait(
    const CommV5DevMem* mem,
    comm_v5_bf16_t* out_bf16,
    uint8_t* out_fp8_opt,
    uint8_t* out_sc_opt,
    uint32_t total_rows,
    uint32_t cols,
    uint32_t slice_off,
    uint32_t slice_cap,
    uint32_t prefill_slot,
    cudaStream_t stream);

void kimi_comm_v5_prefill_sp_bcast_mxfp8_row_send(
    const CommV5DevMem* mem,
    const uint8_t* src_fp8,
    const uint8_t* src_sc,
    uint32_t cols,
    uint32_t src_rank,
    uint32_t prefill_slot,
    cudaStream_t stream);

void kimi_comm_v5_prefill_sp_bcast_mxfp8_row_wait(
    const CommV5DevMem* mem,
    uint8_t* out_fp8,
    uint8_t* out_sc,
    uint32_t cols,
    uint32_t src_rank,
    uint32_t prefill_slot,
    cudaStream_t stream);

void kimi_comm_v5_prefill_sp_up_a2a_send(
    const CommV5DevMem* mem,
    const CommV5ColSliceDesc* col_desc,
    const comm_v5_bf16_t* local_up_bf16,
    const float* owner_shared_f32_opt,
    uint32_t total_rows,
    uint32_t slice_off,
    uint32_t slice_cap,
    uint32_t prefill_slot,
    cudaStream_t stream);

void kimi_comm_v5_prefill_sp_up_a2a_add_wait(
    const CommV5DevMem* mem,
    const CommV5ColSliceDesc* col_desc,
    comm_v5_bf16_t* dst_prefix_sp,
    uint32_t has_shared_u32,
    uint32_t total_rows,
    uint32_t slice_off,
    uint32_t slice_cap,
    uint32_t prefill_slot,
    cudaStream_t stream);
}  // extern "C"

namespace kimi_prefill_v7 {

namespace {

static inline size_t align256(size_t n) {
    return (n + 255ull) & ~255ull;
}

__global__ __launch_bounds__(256, 4)
void bf16_to_f32_kernel(const __nv_bfloat16* __restrict__ src, float* __restrict__ dst, uint32_t n) {
    uint32_t idx = blockIdx.x * 256u + threadIdx.x;
    if (idx < n) dst[idx] = __bfloat162float(src[idx]);
}

__global__ __launch_bounds__(256, 4)
void slice_f32_cols_kernel(
    const float* __restrict__ src, float* __restrict__ dst,
    uint32_t rows, uint32_t src_cols, uint32_t col_off, uint32_t col_cnt)
{
    uint32_t tot = rows * col_cnt;
    uint32_t idx = blockIdx.x * 256u + threadIdx.x;
    if (idx < tot) {
        uint32_t r = idx / col_cnt;
        uint32_t c = idx - r * col_cnt;
        dst[idx] = src[uint64_t(r) * src_cols + col_off + c];
    }
}

__global__ __launch_bounds__(256, 4)
void copy_shared_to_ms_f32_kernel(
    const float* __restrict__ shared_src, float* __restrict__ ms_dst, uint32_t rows)
{
    uint32_t tot = rows * KIMI_HIDDEN;
    uint32_t idx = blockIdx.x * 256u + threadIdx.x;
    if (idx < tot) {
        uint32_t r = idx / KIMI_HIDDEN;
        uint32_t c = idx - r * KIMI_HIDDEN;
        ms_dst[uint64_t(r) * kimi::KIMI_MOE_SHARED_COLS + KIMI_ROUTED_HIDDEN + c] =
            shared_src ? shared_src[idx] : 0.0f;
    }
}

static inline bool pf_env_flag(const char* name, bool def_val) {
    const char* v = std::getenv(name);
    if (!v || !v[0]) return def_val;
    return std::atoi(v) != 0;
}

static inline CommV5ColSliceDesc make_tp6_col_slice_desc(uint32_t world_size) {
    CommV5ColSliceDesc d{};
    uint32_t off = 0u;
    for (uint32_t r = 0u; r < world_size && r < COMM_V5_MAX_RANKS; r++) {
        uint32_t c = (world_size == 6u) ? ((r < 2u) ? 1216u : 1184u) : (KIMI_HIDDEN / world_size);
        d.col_offs[r] = off;
        d.col_cnts[r] = c;
        off += c;
    }
    d.total_cols = off;
    return d;
}

// Pure async CUDA-event profiler: ZERO mid-chunk cudaEventSynchronize calls!
// Records event pairs on st / st_side and collects elapsed times ONLY after final cudaStreamSynchronize(st).
struct StageTimer {
    struct Span {
        double*     accum = nullptr;
        cudaEvent_t e0    = nullptr;
        cudaEvent_t e1    = nullptr;
    };
    bool              on       = false;
    cudaStream_t      st       = nullptr;
    cudaEvent_t       ev_t0    = nullptr;
    cudaEvent_t       ev_t1    = nullptr;
    cudaEvent_t       cur_sh0  = nullptr;
    bool              sh_armed = false;
    std::vector<Span> spans;

    StageTimer(bool enable, cudaStream_t stream) : on(enable), st(stream) {
        if (on) {
            spans.reserve(8192);
            cudaEventCreate(&ev_t0);
            cudaEventCreate(&ev_t1);
            cudaEventRecord(ev_t0, st);
        }
    }
    ~StageTimer() {
        for (auto& s : spans) {
            if (s.e0) cudaEventDestroy(s.e0);
            if (s.e1) cudaEventDestroy(s.e1);
        }
        if (cur_sh0) cudaEventDestroy(cur_sh0);
        if (ev_t0)   cudaEventDestroy(ev_t0);
        if (ev_t1)   cudaEventDestroy(ev_t1);
    }
    template <typename Fn>
    void stream_record(cudaStream_t target_st, double& accum_ms, Fn&& fn) {
        if (!on) {
            fn();
            return;
        }
        cudaEvent_t a = nullptr, b = nullptr;
        cudaEventCreate(&a);
        cudaEventCreate(&b);
        cudaEventRecord(a, target_st);
        fn();
        cudaEventRecord(b, target_st);
        spans.push_back({&accum_ms, a, b});
    }
    template <typename Fn>
    void record(double& accum_ms, Fn&& fn) {
        stream_record(st, accum_ms, static_cast<Fn&&>(fn));
    }
    void side_begin(cudaStream_t st_side) {
        if (!on) return;
        if (cur_sh0) { cudaEventDestroy(cur_sh0); cur_sh0 = nullptr; }
        cudaEventCreate(&cur_sh0);
        cudaEventRecord(cur_sh0, st_side);
        sh_armed = true;
    }
    void side_end(cudaStream_t st_side, double& accum_ms) {
        if (!on || !sh_armed) return;
        cudaEvent_t b = nullptr;
        cudaEventCreate(&b);
        cudaEventRecord(b, st_side);
        spans.push_back({&accum_ms, cur_sh0, b});
        cur_sh0  = nullptr;
        sh_armed = false;
    }
    void mark_end() {
        if (on && ev_t1) cudaEventRecord(ev_t1, st);
    }
    double collect_all_ms() {
        if (!on) return 0.0;
        for (const auto& s : spans) {
            if (s.accum && s.e0 && s.e1) {
                float ms = 0.0f;
                if (cudaEventElapsedTime(&ms, s.e0, s.e1) == cudaSuccess) {
                    *s.accum += double(ms);
                }
            }
        }
        float tot = 0.0f;
        if (ev_t0 && ev_t1) cudaEventElapsedTime(&tot, ev_t0, ev_t1);
        return double(tot);
    }
};

}  // namespace

static inline size_t calc_dsa_tc_bytes(uint32_t slab_m, uint32_t max_kv_len, uint32_t wave_pages) {
    if (wave_pages < 20u) wave_pages = 20u;
    size_t qb = (size_t(slab_m) + kimi_v7::DSA_V7_BQ - 1u) / kimi_v7::DSA_V7_BQ;
    size_t pg = (size_t(max_kv_len) + kimi_v7::DSA_V7_PAGE_TOKENS - 1u) / kimi_v7::DSA_V7_PAGE_TOKENS;
    size_t wc = size_t(wave_pages) * kimi_v7::DSA_V7_PAGE_TOKENS;
    return qb * sizeof(kimi_v7::DsaQBlockEnv)
         + qb * pg * (sizeof(float) + sizeof(uint32_t))
         + qb * (kimi_v7::DSA_V7_SEED_PAGES + 4u) * sizeof(uint32_t)
         + qb * (3u * sizeof(uint32_t) + 65u * sizeof(float))
         + qb * size_t(kimi_v7::DSA_V7_BQ) * wc * (sizeof(float) + sizeof(uint32_t));
}

static inline size_t calc_fb_head_scalar_bytes() {
    return sizeof(float) + 2ull * sizeof(uint32_t);
}

bool PrefillV7Workspace::alloc(const PrefillV7Config& c) {
    free();
    if (c.max_chunk_m == 0u || c.max_chunk_m > kimi_v7::MOE_V7_MAX_M) return false;
    if (c.max_kv_len == 0u) return false;

    cfg = c;
    if (cfg.dsa_slab_m == 0u) cfg.dsa_slab_m = 1024u;
    if (cfg.dsa_slab_m > cfg.max_chunk_m) cfg.dsa_slab_m = cfg.max_chunk_m;
    cfg.dsa_slab_m = ((cfg.dsa_slab_m + 63u) / 64u) * 64u;
    if (cfg.dsa_wave_pages == 0u) cfg.dsa_wave_pages = 32u;
    if (cfg.dsa_wave_pages < 20u) cfg.dsa_wave_pages = 20u;

    // Auto-cap dsa_wave_pages / dsa_slab_m so total workspace stays strictly <= 1.50 GiB
    // even at M=4096, kv_len=65536+, need_dspark_taps=true!
    const uint32_t mla_hgrp = (cfg.max_chunk_m <= 1536u) ? 8u : 4u;
    const uint32_t max_pages = (cfg.max_kv_len + kimi_v7::DSA_V7_PAGE_TOKENS - 1u) / kimi_v7::DSA_V7_PAGE_TOKENS;
    const size_t   est_bounds_bytes = size_t(max_pages) * sizeof(kimi_v7::DsaPageBoundsV7);
    const size_t   est_mla_bytes =
        size_t(mla_hgrp) * kimi_v7::MLA_V7_TILE_KEYS * kimi_v7::MLA_V7_NOPE_DIM * sizeof(__nv_bfloat16)
      + size_t(mla_hgrp) * kimi_v7::MLA_V7_TILE_KEYS * kimi_v7::MLA_V7_V_DIM    * sizeof(__nv_bfloat16)
      + size_t(kimi_v7::MLA_V7_TILE_KEYS) * kimi_v7::MLA_V7_ROPE_DIM * sizeof(__nv_bfloat16)
      + size_t(mla_hgrp) * size_t(cfg.max_chunk_m) * kimi_v7::MLA_V7_V_DIM * sizeof(float)
      + 2ull * size_t(mla_hgrp) * size_t(cfg.max_chunk_m) * sizeof(float);
    const size_t   su_max_words = (size_t(cfg.max_kv_len) + 31u) >> 5u;
    const size_t   su_max_blks  = std::max<size_t>(1u, (su_max_words + 1023u) / 1024u);
    const size_t   su_mask_u64  = std::max<size_t>(1024ull * 1024ull, (size_t(cfg.max_kv_len) + 63u) >> 6u);
    const size_t   est_su_bytes = su_max_words * 4ull + 2ull * su_max_blks * 4ull + 4ull
                                + 2ull * size_t(cfg.max_kv_len) * 4ull + su_mask_u64 * 8ull;
    const size_t   shk2_w_stg = 3ull * size_t(KIMI_SHARED_FFN_TP6 / 128u) * (KIMI_HIDDEN / 128u) * 4096ull
                              + 24576ull * sizeof(__half);
    const size_t   shk2_bytes = 2ull * size_t(kimi_v7::SHK2_BATCH_TILES) * (KIMI_HIDDEN / 128u) * 4096ull * 4ull
                              + size_t(kimi_v7::SHK2_BATCH_TILES) * kimi_v7::SHK2_BM * KIMI_SHARED_FFN_TP6 * 4ull
                              + size_t(kimi_v7::SHK2_BATCH_TILES) * (KIMI_SHARED_FFN_TP6 / 128u) * 4096ull * 4ull
                              + shk2_w_stg;
    uint32_t req_sh_tmp = cfg.sharded_kv_bulk_tmp ? std::min<uint32_t>(cfg.max_kv_len, 65536u) : 0u;
    auto calc_sh_tmp_bytes = [](uint32_t cap) -> size_t {
        if (cap == 0u) return 0ull;
        return size_t(cap) * (576ull + KIMI_IDX_DIM) * sizeof(__nv_bfloat16)
             + (COMM_V5_MAX_RANKS * 256ull + COMM_V5_MAX_RANKS) * sizeof(uint32_t);
    };
    const size_t   base_fixed_scratch = kimi_v7::MoeV7Scratch::calc_total_bytes(false)
                                      + shk2_bytes
                                      + kimi_v7::KdaWyScratch::total_bytes()
                                      + est_mla_bytes
                                      + est_bounds_bytes
                                      + est_su_bytes
                                      + calc_fb_head_scalar_bytes()
                                      + 3ull * size_t(cfg.max_chunk_m) * sizeof(uint32_t);
    constexpr size_t BUDGET_CAP_BYTES = 1536ull * 1024ull * 1024ull;  // 1.50 GiB strict ceiling!

    const bool env_sp = []() {
        const char* v = std::getenv("KIMI_PF_V7_SEQ_PARALLEL");
        if (v && v[0]) return std::atoi(v) != 0;
        return pf_env_flag("KIMI_PF_SEQ_PARALLEL_BANK", true);
    }();
    const uint32_t sp_ranks = (cfg.rdma_enabled && cfg.world_size >= 2u && cfg.world_size <= COMM_V5_MAX_RANKS)
        ? cfg.world_size : 1u;
    seq_parallel_bank = (env_sp && sp_ranks >= 2u);
    bank_rows_cap = seq_parallel_bank
        ? ((cfg.max_chunk_m + sp_ranks - 1u) / sp_ranks)
        : cfg.max_chunk_m;

    const size_t M = size_t(cfg.max_chunk_m);
    const size_t B_ROWS = size_t(bank_rows_cap);
    auto est_arena_for_slab = [&](uint32_t slab_m) -> size_t {
        size_t o = 0u;
        auto res = [&](size_t b) { o = align256(o) + b; };
        for (uint32_t b = 0u; b <= KIMI_MAX_BANK; b++) res(B_ROWS * KIMI_HIDDEN * 2ull);
        if (cfg.need_dspark_taps) for (int ti = 0; ti < 5; ti++) res(M * KIMI_HIDDEN * 2ull);
        res(M * 4ull);
        res(M * KIMI_HIDDEN * 2ull);
        res(M * KIMI_HIDDEN);
        res(M * (KIMI_HIDDEN / 32u));
        res(M * KIMI_HIDDEN * 2ull);
        size_t ub = align256(o), ue = ub;
        auto mku = [&](size_t& cur, size_t b) { cur = align256(cur) + b; if (cur > ue) ue = cur; };
        size_t uh = ub;
        mku(uh, M * 2048ull * 2ull); mku(uh, M * 2048ull * 2ull); mku(uh, M * 2048ull); mku(uh, M * 64ull);
        size_t um = align256(uh);
        mku(um, M * 1536ull * 2ull); mku(um, M * 1536ull); mku(um, M * 48ull);
        mku(um, M * 3072ull * 2ull); mku(um, M * 576ull * 2ull); mku(um, M * 4096ull * 2ull);
        mku(um, M * 128ull * 2ull); mku(um, M * 32ull * 2ull); mku(um, M * 32ull * 4ull);
        mku(um, M * KIMI_IDX_KEEP * 4ull); mku(um, size_t(slab_m) * KIMI_IDX_KEEP * 4ull);
        size_t umo = ub;
        mku(umo, M * 608ull * 2ull); mku(umo, M * KIMI_ROUTED_HIDDEN * 2ull); mku(umo, M * 1216ull * 2ull);
        mku(umo, M * KIMI_TOP_K * sizeof(kimi::RouterCand)); mku(umo, M * KIMI_EXPERTS * 4ull);
        mku(umo, M * KIMI_TOP_K * 4ull); mku(umo, M * KIMI_TOP_K * 4ull);
        mku(umo, M * KIMI_ROUTED_HIDDEN); mku(umo, M * (KIMI_ROUTED_HIDDEN / 32u));
        mku(umo, M * kimi::KIMI_MOE_SHARED_COLS * 4ull);
        size_t up = align256(umo);
        mku(up, M * KIMI_ROUTED_HIDDEN * 4ull); mku(up, M * KIMI_HIDDEN * 4ull);
        return align256(ue) + 4096ull;
    };

    auto est_total_bytes = [&]() -> size_t {
        return est_arena_for_slab(cfg.dsa_slab_m)
             + base_fixed_scratch
             + calc_sh_tmp_bytes(req_sh_tmp)
             + calc_dsa_tc_bytes(cfg.dsa_slab_m, cfg.max_kv_len, cfg.dsa_wave_pages);
    };

    while (est_total_bytes() > BUDGET_CAP_BYTES) {
        if (cfg.dsa_wave_pages > 20u) {
            cfg.dsa_wave_pages = std::max<uint32_t>(20u, cfg.dsa_wave_pages / 2u);
        } else if (cfg.dsa_slab_m > 64u) {
            cfg.dsa_slab_m = std::max<uint32_t>(64u, ((cfg.dsa_slab_m / 2u) / 64u) * 64u);
        } else if (req_sh_tmp > 0u) {
            req_sh_tmp = (req_sh_tmp > 4096u) ? ((req_sh_tmp / 2u) & ~255u) : 0u;
        } else {
            break;
        }
    }
    if (est_total_bytes() > BUDGET_CAP_BYTES) {
        std::fprintf(stderr, "[prefill_v7] Workspace estimate %.1f MiB exceeds strict %.1f MiB ceiling "
                     "(M=%u, kv=%u, sp=%d, taps=%d, sh_tmp=%u); refusing allocation\n",
                     double(est_total_bytes()) / (1024.0 * 1024.0),
                     double(BUDGET_CAP_BYTES) / (1024.0 * 1024.0),
                     cfg.max_chunk_m, cfg.max_kv_len, int(seq_parallel_bank),
                     int(cfg.need_dspark_taps), req_sh_tmp);
        return false;
    }

    const size_t S = size_t(cfg.dsa_slab_m);

    // 1. Compute exact arena layout with non-overlapping Phase-A / Phase-B lifetime aliasing!
    size_t off = 0u;
    auto reserve = [&](size_t bytes) -> size_t {
        off = align256(off);
        size_t r = off;
        off += bytes;
        return r;
    };

    // Persistent across layers
    size_t off_bank[KIMI_MAX_BANK + 1];
    for (uint32_t b = 0u; b <= KIMI_MAX_BANK; b++) {
        off_bank[b] = reserve(B_ROWS * KIMI_HIDDEN * sizeof(__nv_bfloat16));
    }
    size_t off_taps[5] = {};
    if (cfg.need_dspark_taps) {
        for (int ti = 0; ti < 5; ti++) {
            off_taps[ti] = reserve(M * KIMI_HIDDEN * sizeof(__nv_bfloat16));
        }
    }
    size_t off_dtoks     = reserve(M * sizeof(uint32_t));
    size_t off_norm_bf16 = reserve(M * KIMI_HIDDEN * sizeof(__nv_bfloat16));
    size_t off_norm_fp8  = reserve(M * KIMI_HIDDEN);
    size_t off_norm_sc   = reserve(M * (KIMI_HIDDEN / 32u));
    size_t off_proj_out  = reserve(M * KIMI_HIDDEN * sizeof(__nv_bfloat16));

    // Shared union slab base (non-overlapping Attention vs Dense-FFN vs MoE-FFN lifetimes!)
    const size_t union_base = align256(off);
    size_t union_end = union_base;

    auto mk_union = [&](size_t& cursor, size_t bytes) -> size_t {
        cursor = align256(cursor);
        size_t r = cursor;
        cursor += bytes;
        if (cursor > union_end) union_end = cursor;
        return r;
    };

    // Shared Attention header (live in both KDA and MLA)
    size_t u_attn_hdr = union_base;
    size_t off_g_raw    = mk_union(u_attn_hdr, M * 2048ull * 2ull);
    size_t off_attn_out = mk_union(u_attn_hdr, M * 2048ull * 2ull);
    size_t off_attn_fp8 = mk_union(u_attn_hdr, M * 2048ull);
    size_t off_attn_sc  = mk_union(u_attn_hdr, M * 64ull);

    // Union branch 1: KDA Attention
    size_t u_kda = align256(u_attn_hdr);
    size_t off_q_raw  = mk_union(u_kda, M * 2048ull * 2ull);
    size_t off_k_raw  = mk_union(u_kda, M * 2048ull * 2ull);
    size_t off_v_raw  = mk_union(u_kda, M * 2048ull * 2ull);
    size_t off_fa_out = mk_union(u_kda, M * 128ull  * 2ull);
    size_t off_fa_fp8 = mk_union(u_kda, M * 128ull);
    size_t off_fa_sc  = mk_union(u_kda, M * 4ull);
    size_t off_fb_out = mk_union(u_kda, M * 2048ull * 2ull);
    size_t off_b_out  = mk_union(u_kda, M * 16ull   * 2ull);

    // Union branch 2: MLA + DSA Attention (aliases over KDA)
    size_t u_mla = align256(u_attn_hdr);
    size_t off_mla_qa     = mk_union(u_mla, M * 1536ull * 2ull);
    size_t off_mla_qrfp8  = mk_union(u_mla, M * 1536ull);
    size_t off_mla_qrsc   = mk_union(u_mla, M * 48ull);
    size_t off_mla_qb     = mk_union(u_mla, M * 3072ull * 2ull);
    size_t off_mla_kva    = mk_union(u_mla, M * 576ull  * 2ull);
    size_t off_idx_q      = mk_union(u_mla, M * 4096ull * 2ull);
    size_t off_idx_k      = mk_union(u_mla, M * 128ull  * 2ull);
    size_t off_idx_w      = mk_union(u_mla, M * 32ull   * 2ull);
    size_t off_idx_w_f32  = mk_union(u_mla, M * 32ull   * 4ull);
    size_t off_dsa_pos    = mk_union(u_mla, M * KIMI_IDX_KEEP * 4ull);
    size_t off_dsa_scores = mk_union(u_mla, S * KIMI_IDX_KEEP * 4ull);

    // Union branch 3: BF16 AllReduce output (live ONLY after o_proj or dense_down when attention/FFN are dead!)
    size_t u_ar = union_base;
    size_t off_ar_out = mk_union(u_ar, M * KIMI_HIDDEN * sizeof(__nv_bfloat16));

    // Union branch 4: Layer 0 Dense FFN
    size_t u_dense = union_base;
    size_t off_dense_gate = mk_union(u_dense, M * 5632ull * 2ull);
    size_t off_dense_up   = mk_union(u_dense, M * 5632ull * 2ull);
    size_t off_dense_fp8  = mk_union(u_dense, M * 5632ull);
    size_t off_dense_sc   = mk_union(u_dense, M * 176ull);

    // Union branch 5: MoE FFN (Layers 1..92)
    // Non-overlapping lifetime aliasing inside the MoE union:
    //   1. ms_in_f32 (168 MiB @ M=4096) is unused until launch_pack_moe_shared_f32, so it safely serves
    //      as scratch during down_proj weight staging, launch_moe_prefill_v7 super-batch tile_out, and
    //      (when rdma=true, after comm_pf_ar_f32 writes ms_ar_f32) up_proj weight staging.
    //   2. {moe_f32 (56 MiB) + shared_f32 (112 MiB)} = 168 MiB is dead immediately after
    //      launch_pack_moe_shared_f32 packs into ms_in_f32, so ms_ar_f32 (168 MiB) aliases directly over it!
    size_t u_moe = union_base;
    size_t off_down_loc   = mk_union(u_moe, M * 608ull * 2ull);
    size_t off_down_lat   = mk_union(u_moe, M * KIMI_ROUTED_HIDDEN * 2ull);
    size_t off_up_loc     = mk_union(u_moe, M * 1216ull * 2ull);
    size_t off_r_cands    = mk_union(u_moe, M * KIMI_TOP_K * sizeof(kimi::RouterCand));
    size_t off_r_scr      = mk_union(u_moe, M * KIMI_EXPERTS * 4ull);
    size_t off_topk_ids   = mk_union(u_moe, M * KIMI_TOP_K * 4ull);
    size_t off_topk_gates = mk_union(u_moe, M * KIMI_TOP_K * 4ull);
    size_t off_routed_fp8 = mk_union(u_moe, M * KIMI_ROUTED_HIDDEN);
    size_t off_routed_sc  = mk_union(u_moe, M * (KIMI_ROUTED_HIDDEN / 32u));
    size_t off_ms_in_f32  = mk_union(u_moe, M * kimi::KIMI_MOE_SHARED_COLS * 4ull);

    size_t u_moe_pair = align256(u_moe);
    size_t off_moe_f32    = mk_union(u_moe_pair, M * KIMI_ROUTED_HIDDEN * 4ull);
    size_t off_shared_f32 = mk_union(u_moe_pair, M * KIMI_HIDDEN * 4ull);
    size_t u_ms_ar = align256(u_moe);
    size_t off_ms_ar_f32  = mk_union(u_ms_ar, M * kimi::KIMI_MOE_SHARED_COLS * 4ull);

    arena_bytes = align256(union_end) + 4096ull;
    if (cudaMalloc(&dev_arena, arena_bytes) != cudaSuccess) {
        free();
        return false;
    }

    uint8_t* base = static_cast<uint8_t*>(dev_arena);
    auto ptr_at = [&](size_t o) -> void* { return base + o; };

    size_t attn_dense_end = align256(std::max(std::max(u_kda, u_mla), std::max(u_ar, u_dense)));
    if (union_end > attn_dense_end) {
        w_stage_attn       = base + attn_dense_end;
        w_stage_attn_bytes = union_end - attn_dense_end;
    } else {
        w_stage_attn       = nullptr;
        w_stage_attn_bytes = 0u;
    }

    for (uint32_t b = 0u; b <= KIMI_MAX_BANK; b++) {
        bank[b] = static_cast<__nv_bfloat16*>(ptr_at(off_bank[b]));
    }
    if (cfg.need_dspark_taps) {
        for (int ti = 0; ti < 5; ti++) taps[ti] = static_cast<__nv_bfloat16*>(ptr_at(off_taps[ti]));
    }
    d_toks     = static_cast<uint32_t*>(ptr_at(off_dtoks));
    norm_bf16  = static_cast<__nv_bfloat16*>(ptr_at(off_norm_bf16));
    norm_fp8   = static_cast<uint8_t*>(ptr_at(off_norm_fp8));
    norm_sc    = static_cast<uint8_t*>(ptr_at(off_norm_sc));
    proj_out   = static_cast<__nv_bfloat16*>(ptr_at(off_proj_out));

    g_raw      = static_cast<__nv_bfloat16*>(ptr_at(off_g_raw));
    attn_out   = static_cast<__nv_bfloat16*>(ptr_at(off_attn_out));
    attn_fp8   = static_cast<uint8_t*>(ptr_at(off_attn_fp8));
    attn_sc    = static_cast<uint8_t*>(ptr_at(off_attn_sc));

    q_raw      = static_cast<__nv_bfloat16*>(ptr_at(off_q_raw));
    k_raw      = static_cast<__nv_bfloat16*>(ptr_at(off_k_raw));
    v_raw      = static_cast<__nv_bfloat16*>(ptr_at(off_v_raw));
    fa_out     = static_cast<__nv_bfloat16*>(ptr_at(off_fa_out));
    fa_fp8     = static_cast<uint8_t*>(ptr_at(off_fa_fp8));
    fa_sc      = static_cast<uint8_t*>(ptr_at(off_fa_sc));
    fb_out     = static_cast<__nv_bfloat16*>(ptr_at(off_fb_out));
    b_out      = static_cast<__nv_bfloat16*>(ptr_at(off_b_out));

    mla_qa          = static_cast<__nv_bfloat16*>(ptr_at(off_mla_qa));
    mla_qr_fp8      = static_cast<uint8_t*>(ptr_at(off_mla_qrfp8));
    mla_qr_sc       = static_cast<uint8_t*>(ptr_at(off_mla_qrsc));
    mla_qb          = static_cast<__nv_bfloat16*>(ptr_at(off_mla_qb));
    mla_kva         = static_cast<__nv_bfloat16*>(ptr_at(off_mla_kva));
    idx_q           = static_cast<__nv_bfloat16*>(ptr_at(off_idx_q));
    idx_k           = static_cast<__nv_bfloat16*>(ptr_at(off_idx_k));
    idx_w           = static_cast<__nv_bfloat16*>(ptr_at(off_idx_w));
    idx_w_f32       = static_cast<float*>(ptr_at(off_idx_w_f32));
    dsa_topk_pos    = static_cast<uint32_t*>(ptr_at(off_dsa_pos));
    dsa_topk_scores = static_cast<float*>(ptr_at(off_dsa_scores));

    ar_out     = static_cast<__nv_bfloat16*>(ptr_at(off_ar_out));
    dense_gate = static_cast<__nv_bfloat16*>(ptr_at(off_dense_gate));
    dense_up   = static_cast<__nv_bfloat16*>(ptr_at(off_dense_up));
    dense_fp8  = static_cast<uint8_t*>(ptr_at(off_dense_fp8));
    dense_sc   = static_cast<uint8_t*>(ptr_at(off_dense_sc));

    down_loc   = static_cast<__nv_bfloat16*>(ptr_at(off_down_loc));
    down_lat   = static_cast<__nv_bfloat16*>(ptr_at(off_down_lat));
    up_loc     = static_cast<__nv_bfloat16*>(ptr_at(off_up_loc));
    r_cands    = static_cast<kimi::RouterCand*>(ptr_at(off_r_cands));
    r_scr      = static_cast<float*>(ptr_at(off_r_scr));
    topk_ids   = static_cast<uint32_t*>(ptr_at(off_topk_ids));
    topk_gates = static_cast<float*>(ptr_at(off_topk_gates));
    routed_fp8 = static_cast<uint8_t*>(ptr_at(off_routed_fp8));
    routed_sc  = static_cast<uint8_t*>(ptr_at(off_routed_sc));
    ms_in_f32  = static_cast<float*>(ptr_at(off_ms_in_f32));
    moe_f32    = static_cast<float*>(ptr_at(off_moe_f32));
    shared_f32 = static_cast<float*>(ptr_at(off_shared_f32));
    ms_ar_f32  = static_cast<float*>(ptr_at(off_ms_ar_f32));

    // 2. Allocate kernel scratches (bounded & L2-friendly!)
    dsa_bounds_bytes = est_bounds_bytes;

    if (!moe_sc.alloc(false) ||
        !shk2_sc.alloc() ||
        !kda_sc.alloc() ||
        !kimi_v7::alloc_flash_mla_v7_scratch(mla_sc, cfg.max_chunk_m, mla_hgrp) ||
        !dsa_sc.alloc(cfg.dsa_slab_m, cfg.max_kv_len, cfg.dsa_wave_pages) ||
        cudaMalloc(&d_dsa_bounds, dsa_bounds_bytes) != cudaSuccess ||
        !su_sc.alloc(cfg.max_kv_len, 1024ull * 1024ull) ||
        cudaMalloc(&d_fb_amax_val, sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_fb_amax_id,  sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc(&d_fb_out_tok,  sizeof(uint32_t)) != cudaSuccess ||
        cudaMallocHost(&h_fb_out_tok, sizeof(uint32_t)) != cudaSuccess ||
        cudaEventCreateWithFlags(&ev_dr_done, cudaEventDisableTiming) != cudaSuccess ||
        cudaMalloc(&d_sh_pf_sr,  size_t(cfg.max_chunk_m) * sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc(&d_sh_pf_pg,  size_t(cfg.max_chunk_m) * sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc(&d_sh_pf_off, size_t(cfg.max_chunk_m) * sizeof(uint32_t)) != cudaSuccess) {
        free();
        return false;
    }

    if (req_sh_tmp > 0u) {
        if (cudaMalloc(&sh_tmp_mla,          size_t(req_sh_tmp) * 576ull * sizeof(__nv_bfloat16)) != cudaSuccess ||
            cudaMalloc(&sh_tmp_dsa,          size_t(req_sh_tmp) * KIMI_IDX_DIM * sizeof(__nv_bfloat16)) != cudaSuccess ||
            cudaMalloc(&d_sh_bulk_rank_lps,  size_t(COMM_V5_MAX_RANKS) * 256ull * sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc(&d_sh_bulk_rank_cnts, size_t(COMM_V5_MAX_RANKS) * sizeof(uint32_t)) != cudaSuccess) {
            free();
            return false;
        }
        sh_tmp_cap = req_sh_tmp;
    }

    initialized = true;
    return true;
}

void PrefillV7Workspace::free() {
    if (dev_arena) { cudaFree(dev_arena); dev_arena = nullptr; }
    arena_bytes = 0u;
    bank_rows_cap = 0u;
    seq_parallel_bank = false;
    for (uint32_t b = 0u; b <= KIMI_MAX_BANK; b++) bank[b] = nullptr;
    for (int ti = 0; ti < 5; ti++) taps[ti] = nullptr;
    moe_sc.free();
    shk2_sc.free();
    kda_sc.free();
    kimi_v7::free_flash_mla_v7_scratch(mla_sc);
    dsa_sc.free();
    if (d_dsa_bounds) { cudaFree(d_dsa_bounds); d_dsa_bounds = nullptr; }
    dsa_bounds_bytes = 0u;
    su_sc.free();
    if (d_fb_amax_val) { cudaFree(d_fb_amax_val); d_fb_amax_val = nullptr; }
    if (d_fb_amax_id)  { cudaFree(d_fb_amax_id);  d_fb_amax_id  = nullptr; }
    if (d_fb_out_tok)  { cudaFree(d_fb_out_tok);  d_fb_out_tok  = nullptr; }
    if (h_fb_out_tok)  { cudaFreeHost(h_fb_out_tok); h_fb_out_tok = nullptr; }
    if (ev_dr_done)    { cudaEventDestroy(ev_dr_done); ev_dr_done = nullptr; }
    if (d_sh_pf_sr)    { cudaFree(d_sh_pf_sr);  d_sh_pf_sr  = nullptr; }
    if (d_sh_pf_pg)    { cudaFree(d_sh_pf_pg);  d_sh_pf_pg  = nullptr; }
    if (d_sh_pf_off)   { cudaFree(d_sh_pf_off); d_sh_pf_off = nullptr; }
    if (sh_tmp_mla)          { cudaFree(sh_tmp_mla);          sh_tmp_mla          = nullptr; }
    if (sh_tmp_dsa)          { cudaFree(sh_tmp_dsa);          sh_tmp_dsa          = nullptr; }
    if (d_sh_bulk_rank_lps)  { cudaFree(d_sh_bulk_rank_lps);  d_sh_bulk_rank_lps  = nullptr; }
    if (d_sh_bulk_rank_cnts) { cudaFree(d_sh_bulk_rank_cnts); d_sh_bulk_rank_cnts = nullptr; }
    sh_tmp_cap = 0u;
    initialized = false;
}

size_t PrefillV7Workspace::total_bytes() const {
    if (!initialized) return 0u;
    size_t dsa_bytes = 0u;
    if (dsa_sc.max_qblocks > 0u) {
        size_t qb = dsa_sc.max_qblocks;
        size_t pg = dsa_sc.max_pages;
        dsa_bytes = qb * sizeof(kimi_v7::DsaQBlockEnv)
                  + qb * pg * (sizeof(float) + sizeof(uint32_t))
                  + qb * (kimi_v7::DSA_V7_SEED_PAGES + 4u) * sizeof(uint32_t)
                  + qb * (3u * sizeof(uint32_t) + 65u * sizeof(float))
                  + qb * size_t(kimi_v7::DSA_V7_BQ) * size_t(dsa_sc.wave_cap_keys) * (sizeof(float) + sizeof(uint32_t));
    }
    const size_t sh_tmp_bytes = sh_tmp_cap
        ? (size_t(sh_tmp_cap) * (576ull + KIMI_IDX_DIM) * sizeof(__nv_bfloat16)
         + (COMM_V5_MAX_RANKS * 256ull + COMM_V5_MAX_RANKS) * sizeof(uint32_t))
        : 0ull;
    return arena_bytes
         + moe_sc.total_bytes
         + shk2_sc.total_bytes
         + kimi_v7::KdaWyScratch::total_bytes()
         + mla_sc.total_bytes
         + dsa_bytes
         + dsa_bounds_bytes
         + su_sc.total_bytes
         + sh_tmp_bytes
         + calc_fb_head_scalar_bytes();
}

KimiFastStatus exec_prefill_chunk_v7(
    PrefillV7Workspace& ws,
    const PrefillV7RunArgs& args,
    const uint32_t* h_tokens,
    uint32_t M,
    uint32_t start_pos,
    bool is_last_chunk,
    bool need_head,
    uint32_t* out_next_token)
{
    if (!ws.initialized || !args.layers || args.num_layers == 0u || !args.embed_table || !h_tokens) {
        return KIMI_FAST_ERR_INVALID_ARG;
    }
    if (M == 0u || M > ws.cfg.max_chunk_m) return KIMI_FAST_ERR_INVALID_ARG;

    // 64-bit overflow-safe position & capacity check
    const bool sharded_mla = (args.sharded_mla_fn != nullptr);
    const uint64_t end_pos64 = uint64_t(start_pos) + uint64_t(M);
    if (!sharded_mla && end_pos64 > uint64_t(ws.cfg.max_kv_len)) return KIMI_FAST_ERR_OOM;
    const uint32_t total_kv_len = static_cast<uint32_t>(end_pos64);

    // Collective / RDMA / TP6 geometry pre-flight validation (BEFORE any GPU launch!)
    const bool rdma = ws.cfg.rdma_enabled;
    const bool tp6_sharded = ws.cfg.tp6_sharded_moe_dense;
    const bool seq_sp = ws.seq_parallel_bank;
    if (rdma && (!args.comm_mem || !args.comm_mem->ctl || args.comm_mem->loopback_mode != 0u)) {
        return KIMI_FAST_ERR_INVALID_ARG;
    }
    if (seq_sp) {
        if (!rdma || args.comm_mem->ranks < 2u || args.comm_mem->ranks > COMM_V5_MAX_RANKS ||
            args.comm_mem->rank >= args.comm_mem->ranks ||
            kimi_comm_v5_owner_row_count(0u, M, args.comm_mem->ranks) > ws.bank_rows_cap) {
            return KIMI_FAST_ERR_INVALID_ARG;
        }
    }
    const uint32_t sp_ranks  = seq_sp ? args.comm_mem->ranks : 1u;
    const uint32_t sp_rank   = seq_sp ? args.comm_mem->rank  : 0u;
    const uint32_t my_r0     = seq_sp ? kimi_comm_v5_owner_row_begin(sp_rank, M, sp_ranks) : 0u;
    const uint32_t my_rows   = seq_sp ? kimi_comm_v5_owner_row_count(sp_rank, M, sp_ranks) : M;
    const uint32_t max_orows = seq_sp ? kimi_comm_v5_owner_row_count(0u, M, sp_ranks) : M;
    __nv_bfloat16* sp_bf16_tmp = ws.proj_out;
    uint8_t*       sp_fp8_tmp  = reinterpret_cast<uint8_t*>(ws.ar_out);
    uint8_t*       sp_sc_tmp   = sp_fp8_tmp + align256(size_t(ws.bank_rows_cap) * KIMI_HIDDEN);
    if (tp6_sharded && (!rdma || !args.dr_desc)) return KIMI_FAST_ERR_INVALID_ARG;
    if (tp6_sharded) {
        if (args.comm_mem->rank >= args.comm_mem->ranks ||
            args.comm_mem->rank >= COMM_V5_MAX_RANKS ||
            args.dr_desc->total_down_cols != KIMI_ROUTED_HIDDEN ||
            (args.dr_desc->top_k != 0u && args.dr_desc->top_k != KIMI_TOP_K)) {
            return KIMI_FAST_ERR_INVALID_ARG;
        }
        // Canonical 6-rank TP6 down_proj descriptor layout (pack_v6/kimi_pack_v6.h:102, kimi_loader.cpp:718):
        //   4 * 608 + 2 * 576 = 3584
        if (args.comm_mem->ranks == 6u) {
            for (uint32_t rk = 0u; rk < 6u; rk++) {
                const uint32_t exp_cols = (rk < 4u) ? 608u : 576u;
                const uint32_t exp_offs = (rk < 4u) ? (rk * 608u) : (2432u + (rk - 4u) * 576u);
                if (args.dr_desc->down_cols[rk] != exp_cols || args.dr_desc->down_offs[rk] != exp_offs) {
                    return KIMI_FAST_ERR_INVALID_ARG;
                }
            }
        }
    }

    // DSpark tap pre-flight validation
    if (args.capture_dspark_taps) {
        if (!ws.cfg.need_dspark_taps) return KIMI_FAST_ERR_INVALID_ARG;
        for (uint32_t ti = 0u; ti < 5u; ti++) {
            if (!ws.taps[ti] || args.dspark_tap_layers[ti] == 0u || args.dspark_tap_layers[ti] > args.num_layers) {
                return KIMI_FAST_ERR_INVALID_ARG;
            }
        }
    }

    // Head pre-flight validation (never silently skip a requested head!)
    const bool do_head = (is_last_chunk && need_head);
    if (do_head) {
        if (!args.w_lm_head || !args.s_lm_head || !args.final_norm ||
            !args.logits_local || args.vocab_count == 0u) {
            return KIMI_FAST_ERR_INVALID_ARG;
        }
        // Layer 0 always increments bank_cnt (writes = (0 % 12 == 0)), so out_res_norm/proj are required!
        if (!args.out_res_norm || !args.out_res_proj) {
            return KIMI_FAST_ERR_INVALID_ARG;
        }
    }

    // Per-layer geometry, pointer, and MLA pool continuity pre-flight validation (BEFORE any GPU launch!)
    uint32_t total_kda_layers = 0u;
    uint32_t total_mla_layers = 0u;
    for (uint32_t l = 0u; l < args.num_layers; l++) {
        const kimi::LoadedLayer& L = args.layers[l];
        if (!L.is_mla) {
            if (!args.kda_states || !args.conv_hist ||
                !args.kda_states[total_kda_layers] || !args.conv_hist[total_kda_layers]) {
                return KIMI_FAST_ERR_INVALID_ARG;
            }
            total_kda_layers++;
        } else {
            if (!sharded_mla) {
                if (!args.ctx_pools) return KIMI_FAST_ERR_INVALID_ARG;
                const CtxV6LayerPool& pool = args.ctx_pools[total_mla_layers];
                if (pool.cfg.world_size != 1u) return KIMI_FAST_ERR_INVALID_ARG;
                if (pool.committed_kv_len != start_pos) return KIMI_FAST_ERR_INVALID_ARG;
                if (end_pos64 > uint64_t(pool.cfg.max_context)) return KIMI_FAST_ERR_OOM;
            }
            total_mla_layers++;
        }

        if (L.is_dense_ffn) {
            if (!L.w_dense_gate || !L.s_dense_gate || !L.w_dense_up || !L.s_dense_up ||
                !L.w_dense_down || !L.s_dense_down) {
                return KIMI_FAST_ERR_INVALID_ARG;
            }
        } else {
            if (!L.w_router || !L.router_bias || !L.w_down_proj || !L.s_down_proj ||
                !L.w_up_proj || !L.s_up_proj || !L.routed_norm) {
                return KIMI_FAST_ERR_INVALID_ARG;
            }
            if (tp6_sharded) {
                const uint32_t r = args.comm_mem->rank;
                if (args.comm_mem->ranks == 6u) {
                    // Exact canonical TP6 sharding (pack_v6/kimi_pack_v6.h:102-118, kimi_loader.cpp:715-720,
                    // kimi_comm_v5_ext.cu:245-246):
                    //   router: 4*150 + 2*148 = 896
                    //   down  : 4*608 + 2*576 = 3584
                    //   up    : 2*1216 + 4*1184 = 7168
                    const uint32_t exp_r_off = (r < 4u) ? (r * 150u) : (600u + (r - 4u) * 148u);
                    const uint32_t exp_r_cnt = (r < 4u) ? 150u : 148u;
                    const uint32_t exp_dn    = (r < 4u) ? 608u : 576u;
                    const uint32_t exp_up    = (r < 2u) ? 1216u : 1184u;
                    if (L.router_offset != exp_r_off || L.router_count != exp_r_cnt ||
                        L.down_count != exp_dn || L.down_count != args.dr_desc->down_cols[r] ||
                        L.up_count != exp_up) {
                        return KIMI_FAST_ERR_INVALID_ARG;
                    }
                } else {
                    if (L.router_count == 0u || L.router_count > 256u ||
                        uint64_t(L.router_offset) + uint64_t(L.router_count) > KIMI_EXPERTS ||
                        L.down_count == 0u || L.down_count > 608u || L.down_count != args.dr_desc->down_cols[r] ||
                        L.up_count == 0u || L.up_count > 1216u) {
                        return KIMI_FAST_ERR_INVALID_ARG;
                    }
                }
            } else {
                if (L.router_offset != 0u || L.router_count != KIMI_EXPERTS ||
                    L.down_count != KIMI_ROUTED_HIDDEN || L.up_count != KIMI_HIDDEN) {
                    return KIMI_FAST_ERR_INVALID_ARG;
                }
            }
        }
    }

    cudaStream_t st      = args.stream_main;
    cudaStream_t st_side = args.stream_side ? args.stream_side : st;
    const bool use_side  = (args.stream_side != nullptr && args.ev_split != nullptr && args.ev_join != nullptr);
    bool side_pending    = false;

    const bool opt_bulk_ag     = pf_env_flag("KIMI_COMM_V5_PF_BULK_AG", true);
    const bool opt_split_sh    = opt_bulk_ag && rdma && tp6_sharded && (args.comm_mem->ranks == 6u) &&
                                 pf_env_flag("KIMI_COMM_V5_PF_SPLIT_SHARED", true);
    const bool opt_routed_norm = rdma && pf_env_flag("KIMI_COMM_V5_PF_ROUTED_NORM_AG", true);
    const bool opt_sh_comm_ov  = opt_split_sh && use_side && (ws.ev_dr_done != nullptr) &&
                                 pf_env_flag("KIMI_COMM_V5_PF_SH_COMM_OVERLAP", true);
    const bool opt_sp_bf16_only    = seq_sp && pf_env_flag("KIMI_PF_V7_SP_BF16_ONLY", false);
    const bool opt_up_a2a_f32_fuse = seq_sp && pf_env_flag("KIMI_PF_V7_UP_A2A_F32_FUSE", false);

    const CommV5ColSliceDesc col_desc = make_tp6_col_slice_desc(rdma ? args.comm_mem->ranks : 1u);
    const uint32_t my_up_cols  = rdma ? col_desc.col_cnts[args.comm_mem->rank] : KIMI_HIDDEN;
    const uint32_t max_up_cols = rdma ? col_desc.col_cnts[0] : KIMI_HIDDEN;
    const size_t ms_slab_bytes = size_t(ws.cfg.max_chunk_m) * kimi::KIMI_MOE_SHARED_COLS * 4ull;
    const size_t stage_bytes   = tp6_sharded ? align256(6ull * 1024ull * 1024ull) : align256(27ull * 1024ull * 1024ull);

    auto calc_upper_need = [&](uint32_t rows, uint32_t cols_u) -> size_t {
        if (!rdma) return 0ull;
        uint32_t rk = args.comm_mem->ranks;
        size_t s = 0ull;
        if (opt_split_sh || ((opt_bulk_ag || seq_sp) && opt_routed_norm)) {
            s += align256(size_t(rows) * cols_u * 4ull);
        }
        if (opt_routed_norm) {
            uint32_t oa = (rows + rk - 1u) / rk + 16u;
            s += align256(size_t(oa) * KIMI_ROUTED_HIDDEN * 4ull) +
                 align256(size_t(oa) * KIMI_ROUTED_HIDDEN) +
                 align256(size_t(oa) * (KIMI_ROUTED_HIDDEN / 32u));
        }
        return s;
    };

    // Carve disjoint staging / tile_out / owner buffers inside ws.ms_in_f32
    uint8_t* ms_base = reinterpret_cast<uint8_t*>(ws.ms_in_f32);
    size_t seq_upper_cap = calc_upper_need(M, max_up_cols);
    const bool has_split_slab = rdma && (opt_split_sh || opt_routed_norm) &&
                                (ms_slab_bytes >= stage_bytes + seq_upper_cap + align256(128ull * KIMI_ROUTED_HIDDEN * 4ull));

    auto drain_all = [&]() {
        if (side_pending) {
            cudaStreamSynchronize(st_side);
            side_pending = false;
        }
    };

    PrefillV7Profile env_prof{};
    bool print_env_prof = false;
    const bool want_dsa_stats = (args.prof && args.prof->enabled);
    PrefillV7Profile* prof = want_dsa_stats ? args.prof : nullptr;
    if (!prof && M >= 512u && (!rdma || args.comm_mem->rank == 0u)) {
        const char* env_p = std::getenv("KIMI_FAST_PREFILL_PROFILE");
        if (env_p && std::strcmp(env_p, "1") == 0) {
            static std::atomic<bool> s_env_prof_once{false};
            if (!s_env_prof_once.exchange(true, std::memory_order_acq_rel)) {
                env_prof.enabled = true;
                prof = &env_prof;
                print_env_prof = true;
            }
        }
    }
    StageTimer tmr(prof != nullptr, st);
    double dummy_ms = 0.0;

    uint8_t* ffn_stage_ptr = has_split_slab ? ms_base : reinterpret_cast<uint8_t*>(ws.ms_in_f32);
    size_t   ffn_stage_cap = has_split_slab ? stage_bytes : ms_slab_bytes;

    size_t upper_used = has_split_slab ? calc_upper_need(M, my_up_cols) : 0ull;
    size_t tile_bytes = (has_split_slab && (ms_slab_bytes > stage_bytes + upper_used))
        ? (ms_slab_bytes - stage_bytes - upper_used) : 0ull;
    float*   moe_tile_ptr  = (tile_bytes >= 128ull * KIMI_ROUTED_HIDDEN * 4ull)
        ? reinterpret_cast<float*>(ms_base + stage_bytes) : (has_split_slab ? nullptr : ws.ms_in_f32);
    uint32_t moe_tile_rows = (moe_tile_ptr == ws.ms_in_f32)
        ? static_cast<uint32_t>(ms_slab_bytes / (KIMI_ROUTED_HIDDEN * 4ull))
        : static_cast<uint32_t>(tile_bytes / (KIMI_ROUTED_HIDDEN * 4ull));

    float   *owner_sh  = nullptr;
    float   *owner_rt  = nullptr;
    uint8_t *owner_fp8 = nullptr;
    uint8_t *owner_sc  = nullptr;
    uint32_t rt_orows  = 0u;

    if (has_split_slab && upper_used > 0ull) {
        uint8_t* up_cur = ms_base + (ms_slab_bytes - upper_used);
        auto take_up = [&](size_t b) -> uint8_t* {
            uint8_t* p = up_cur;
            up_cur += align256(b);
            return p;
        };
        uint32_t rk = args.comm_mem->ranks;
        if (opt_split_sh || ((opt_bulk_ag || seq_sp) && opt_routed_norm)) {
            owner_sh = reinterpret_cast<float*>(take_up(size_t(M) * my_up_cols * 4ull));
        }
        if (opt_routed_norm) {
            rt_orows  = (M + rk - 1u) / rk + 16u;
            owner_rt  = reinterpret_cast<float*>(take_up(size_t(rt_orows) * KIMI_ROUTED_HIDDEN * 4ull));
            owner_fp8 = take_up(size_t(rt_orows) * KIMI_ROUTED_HIDDEN);
            owner_sc  = take_up(size_t(rt_orows) * (KIMI_ROUTED_HIDDEN / 32u));
        }
    }

    // 1. Copy prompt tokens to device and gather embeddings into ws.bank[0]
    if (cudaMemcpyAsync(ws.d_toks, h_tokens, size_t(M) * sizeof(uint32_t), cudaMemcpyHostToDevice, st) != cudaSuccess) {
        return KIMI_FAST_ERR_CUDA;
    }
    tmr.record(prof ? prof->ms_embed : dummy_ms, [&]() {
        if (seq_sp) {
            if (my_rows > 0u) {
                kimi::launch_embed_gather(args.embed_table, ws.bank[0], nullptr, ws.d_toks + my_r0, my_rows, st);
            }
        } else {
            kimi::launch_embed_gather(args.embed_table, ws.bank[0], nullptr, ws.d_toks, M, st);
        }
    });

    auto max_owner_chunk_rows = [&](uint32_t row_bytes, uint32_t soft_cap) -> uint32_t {
        uint32_t peer_b = args.comm_mem->prefill_peer_bytes;
        uint32_t o_cap  = std::max<uint32_t>(1u, peer_b / std::max<uint32_t>(1u, row_bytes));
        uint32_t c      = std::min<uint32_t>(soft_cap, o_cap * args.comm_mem->ranks);
        while (c > 1u && uint64_t(kimi_comm_v5_owner_row_count(0u, c, args.comm_mem->ranks)) * row_bytes > peer_b) {
            c--;
        }
        return c;
    };
    auto max_full_chunk_rows = [&](uint32_t max_peer_row_bytes, uint32_t soft_cap) -> uint32_t {
        uint32_t peer_b = args.comm_mem->prefill_peer_bytes;
        return std::max<uint32_t>(1u, std::min<uint32_t>(soft_cap, peer_b / std::max<uint32_t>(1u, max_peer_row_bytes)));
    };

    uint32_t pf_slot_cur  = 0u;
    uint32_t sc_live_mask = 0u;  // 4-bit mask of phase-0 slots possibly still read by lagging peers (invariant: popcount <= 3)
    uint32_t ga_live_mask = 0u;  // 4-bit mask of phase-1 (gather/AG) slots possibly still read by lagging peers (invariant: popcount <= 3)

    auto mask_of_slots = [&](const uint32_t* arr, uint32_t cnt) -> uint32_t {
        uint32_t m = 0u;
        for (uint32_t j = 0u; j < cnt; j++) m |= (1u << arr[j]);
        return m;
    };

    auto collect_clean_slots = [&](uint32_t forbid_mask, uint32_t want, uint32_t* out_slots) -> uint32_t {
        uint32_t got = 0u;
        for (uint32_t off = 0u; off < COMM_V5_PREFILL_SLOTS && got < want; off++) {
            uint32_t cand = (pf_slot_cur + off) & 3u;
            if ((forbid_mask & (1u << cand)) == 0u) {
                out_slots[got++] = cand;
            }
        }
        return got;
    };

    // Full 6-rank scatter barrier using a guaranteed-clean phase-0 slot (popcount(sc_live_mask) <= 3).
    // Once all 6 peers complete owner_reduce_only(sb), all prior phase-0 and phase-1 reads are retired.
    auto fire_pf_barrier = [&](cudaStream_t cst) {
        uint32_t sb = 0u;
        (void)collect_clean_slots(sc_live_mask, 1u, &sb);
        kimi_comm_v5_prefill_scatter_send_f32(args.comm_mem, ws.d_fb_amax_val, 1u, 1u, sb, cst);
        kimi_comm_v5_prefill_owner_reduce_only_f32(
            args.comm_mem, (args.comm_mem->rank == 0u) ? ws.d_fb_amax_val : nullptr, 1u, 1u, sb, cst);
        sc_live_mask = (1u << sb);
        ga_live_mask = 0u;
        pf_slot_cur  = (sb + 1u) & 3u;
    };

    // Sliding-window pipelined prefill AllReduce (BF16), W_win <= 3 guarantees >= 1 clean slot always
    auto comm_pf_ar_bf16 = [&](const __nv_bfloat16* in_p, __nv_bfloat16* out_p,
                               uint32_t rows, uint32_t cols, cudaStream_t cst) {
        const uint32_t cs       = max_owner_chunk_rows(cols * 2u, 2304u);
        constexpr uint32_t W_MAX = 3u;
        const uint32_t n_chunks = (rows + cs - 1u) / cs;
        const uint32_t w0       = std::min<uint32_t>(W_MAX, n_chunks);
        uint32_t sl_arr[W_MAX]  = {};
        if (collect_clean_slots(sc_live_mask, w0, sl_arr) < w0) {
            fire_pf_barrier(cst);
            (void)collect_clean_slots(sc_live_mask, w0, sl_arr);
        }
        auto chunk_r0 = [&](uint32_t idx) -> uint32_t { return idx * cs; };
        auto chunk_rc = [&](uint32_t idx) -> uint32_t { return std::min<uint32_t>(cs, rows - idx * cs); };

        for (uint32_t j = 0u; j < w0; j++) {
            kimi_comm_v5_prefill_scatter_send_bf16(
                args.comm_mem, in_p + uint64_t(chunk_r0(j)) * cols, chunk_rc(j), cols, sl_arr[j], cst);
        }
        for (uint32_t base = 0u; base < n_chunks; base += W_MAX) {
            const uint32_t w = std::min<uint32_t>(W_MAX, n_chunks - base);
            for (uint32_t j = 0u; j < w; j++) {
                kimi_comm_v5_prefill_owner_reduce_send_bf16(
                    args.comm_mem, nullptr, chunk_rc(base + j), cols, sl_arr[j], cst);
            }
            for (uint32_t j = 0u; j < w; j++) {
                const uint32_t sl = sl_arr[j];
                kimi_comm_v5_prefill_gather_wait_bf16(
                    args.comm_mem, out_p + uint64_t(chunk_r0(base + j)) * cols, chunk_rc(base + j), cols, sl, cst);
                const uint32_t nxt = base + W_MAX + j;
                if (nxt < n_chunks) {
                    kimi_comm_v5_prefill_scatter_send_bf16(
                        args.comm_mem, in_p + uint64_t(chunk_r0(nxt)) * cols, chunk_rc(nxt), cols, sl, cst);
                }
            }
        }
        sc_live_mask = 0u;
        ga_live_mask = mask_of_slots(sl_arr, w0);
        pf_slot_cur  = (sl_arr[(n_chunks <= w0) ? (n_chunks - 1u) : ((n_chunks - 1u) % w0)] + 1u) & 3u;
    };

    // Sliding-window pipelined prefill AllReduce (FP32)
    auto comm_pf_ar_f32 = [&](const float* in_p, float* out_p,
                              uint32_t rows, uint32_t cols, cudaStream_t cst) {
        const uint32_t cs        = max_owner_chunk_rows(cols * 4u, 768u);
        constexpr uint32_t W_MAX = 3u;
        const uint32_t n_chunks  = (rows + cs - 1u) / cs;
        const uint32_t w0        = std::min<uint32_t>(W_MAX, n_chunks);
        uint32_t sl_arr[W_MAX]   = {};
        if (collect_clean_slots(sc_live_mask, w0, sl_arr) < w0) {
            fire_pf_barrier(cst);
            (void)collect_clean_slots(sc_live_mask, w0, sl_arr);
        }
        auto chunk_r0 = [&](uint32_t idx) -> uint32_t { return idx * cs; };
        auto chunk_rc = [&](uint32_t idx) -> uint32_t { return std::min<uint32_t>(cs, rows - idx * cs); };

        for (uint32_t j = 0u; j < w0; j++) {
            kimi_comm_v5_prefill_scatter_send_f32(
                args.comm_mem, in_p + uint64_t(chunk_r0(j)) * cols, chunk_rc(j), cols, sl_arr[j], cst);
        }
        for (uint32_t base = 0u; base < n_chunks; base += W_MAX) {
            const uint32_t w = std::min<uint32_t>(W_MAX, n_chunks - base);
            for (uint32_t j = 0u; j < w; j++) {
                kimi_comm_v5_prefill_owner_reduce_send_f32(
                    args.comm_mem, nullptr, chunk_rc(base + j), cols, sl_arr[j], cst);
            }
            for (uint32_t j = 0u; j < w; j++) {
                const uint32_t sl = sl_arr[j];
                kimi_comm_v5_prefill_gather_wait_f32(
                    args.comm_mem, out_p + uint64_t(chunk_r0(base + j)) * cols, chunk_rc(base + j), cols, sl, cst);
                const uint32_t nxt = base + W_MAX + j;
                if (nxt < n_chunks) {
                    kimi_comm_v5_prefill_scatter_send_f32(
                        args.comm_mem, in_p + uint64_t(chunk_r0(nxt)) * cols, chunk_rc(nxt), cols, sl, cst);
                }
            }
        }
        sc_live_mask = 0u;
        ga_live_mask = mask_of_slots(sl_arr, w0);
        pf_slot_cur  = (sl_arr[(n_chunks <= w0) ? (n_chunks - 1u) : ((n_chunks - 1u) % w0)] + 1u) & 3u;
    };

    // High-throughput Bulk down_proj + Router AG: starts immediately on available clean phase-1 slots
    // (>= 1 guaranteed by popcount(ga_live_mask) <= 3); completion of wait proves all prior slots dead!
    auto comm_dr_ag_rows = [&](uint32_t rows, uint32_t down_cols_me, cudaStream_t cst) {
        if (opt_bulk_ag) {
            uint32_t max_d_rb = 0u;
            for (uint32_t rk = 0u; rk < args.comm_mem->ranks; rk++) {
                uint32_t db = ((args.dr_desc->down_cols[rk] * 2u + 7u) & ~7u) +
                              KIMI_TOP_K * uint32_t(sizeof(CommV5RouterCand));
                if (db > max_d_rb) max_d_rb = db;
            }
            const uint32_t cs       = max_full_chunk_rows(max_d_rb, 2048u);
            constexpr uint32_t W_MAX = 3u;
            const uint32_t n_chunks = (rows + cs - 1u) / cs;
            uint32_t c_idx = 0u;
            while (c_idx < n_chunks) {
                const uint32_t want = std::min<uint32_t>(W_MAX, n_chunks - c_idx);
                uint32_t sl_arr[W_MAX] = {};
                uint32_t w = collect_clean_slots(ga_live_mask, want, sl_arr);
                if (w == 0u) {
                    fire_pf_barrier(cst);
                    w = collect_clean_slots(ga_live_mask, want, sl_arr);
                }
                for (uint32_t j = 0u; j < w; j++) {
                    const uint32_t cr0 = (c_idx + j) * cs;
                    const uint32_t crm = std::min<uint32_t>(cs, rows - cr0);
                    kimi_comm_v5_prefill_bulk_ag_down_router_send(
                        args.comm_mem, args.dr_desc,
                        ws.down_loc + uint64_t(cr0) * down_cols_me,
                        reinterpret_cast<const CommV5RouterCand*>(ws.r_cands + uint64_t(cr0) * KIMI_TOP_K),
                        crm, sl_arr[j], cst);
                }
                for (uint32_t j = 0u; j < w; j++) {
                    const uint32_t cr0 = (c_idx + j) * cs;
                    const uint32_t crm = std::min<uint32_t>(cs, rows - cr0);
                    kimi_comm_v5_prefill_bulk_ag_down_router_wait(
                        args.comm_mem, args.dr_desc,
                        ws.down_lat + uint64_t(cr0) * KIMI_ROUTED_HIDDEN,
                        nullptr, nullptr,
                        ws.topk_gates + uint64_t(cr0) * KIMI_TOP_K,
                        ws.topk_ids   + uint64_t(cr0) * KIMI_TOP_K,
                        crm, sl_arr[j], cst);
                }
                sc_live_mask = 0u;
                ga_live_mask = mask_of_slots(sl_arr, w);
                pf_slot_cur  = (sl_arr[w - 1u] + 1u) & 3u;
                c_idx += w;
            }
        } else {
            constexpr uint32_t DR_SLOTS = 4u;
            const uint32_t n_slices = (rows + 255u) / 256u;
            for (uint32_t base = 0u; base < n_slices; base += DR_SLOTS) {
                const uint32_t w = std::min<uint32_t>(DR_SLOTS, n_slices - base);
                for (uint32_t j = 0u; j < w; j++) {
                    const uint32_t cr0 = (base + j) * 256u;
                    const uint32_t rm  = std::min<uint32_t>(256u, rows - cr0);
                    kimi_comm_v5_allgather_down_router_send(
                        args.comm_mem, args.dr_desc, ws.down_loc + uint64_t(cr0) * down_cols_me,
                        reinterpret_cast<const CommV5RouterCand*>(ws.r_cands + uint64_t(cr0) * KIMI_TOP_K),
                        rm, j, cst);
                }
                for (uint32_t j = 0u; j < w; j++) {
                    const uint32_t cr0 = (base + j) * 256u;
                    const uint32_t rm  = std::min<uint32_t>(256u, rows - cr0);
                    kimi_comm_v5_allgather_down_router_wait(
                        args.comm_mem, args.dr_desc, ws.down_lat + uint64_t(cr0) * KIMI_ROUTED_HIDDEN,
                        nullptr, nullptr, ws.topk_gates + uint64_t(cr0) * KIMI_TOP_K,
                        ws.topk_ids + uint64_t(cr0) * KIMI_TOP_K,
                        rm, j, cst);
                }
            }
        }
    };

    auto popcount4 = [](uint32_t m) -> uint32_t {
        return (m & 1u) + ((m >> 1u) & 1u) + ((m >> 2u) & 1u) + ((m >> 3u) & 1u);
    };

    // Breakthrough A (Shared 7168 cols): always keep popcount(sc_live_mask) <= 3 so >= 1 clean slot remains!
    auto comm_shared_col_reduce = [&](const float* in_sh_f32, float* out_owner_sh,
                                      uint32_t rows, cudaStream_t cst) {
        uint32_t max_c = 0u;
        for (uint32_t r = 0u; r < args.comm_mem->ranks; r++) {
            if (col_desc.col_cnts[r] > max_c) max_c = col_desc.col_cnts[r];
        }
        const uint32_t cs       = max_full_chunk_rows(max_c * 4u, 832u);
        constexpr uint32_t W_SC = 3u;
        const uint32_t n_chunks = (rows + cs - 1u) / cs;
        uint32_t c_idx = 0u;
        while (c_idx < n_chunks) {
            uint32_t live_cnt = popcount4(sc_live_mask);
            uint32_t w = std::min<uint32_t>(W_SC, n_chunks - c_idx);
            if (live_cnt + w > 3u) {
                fire_pf_barrier(cst);
                live_cnt = popcount4(sc_live_mask);  // == 1u
                w = std::min<uint32_t>(3u - live_cnt, n_chunks - c_idx);
            }
            uint32_t sl_arr[W_SC] = {};
            (void)collect_clean_slots(sc_live_mask, w, sl_arr);
            for (uint32_t j = 0u; j < w; j++) {
                const uint32_t cr0 = (c_idx + j) * cs;
                const uint32_t crm = std::min<uint32_t>(cs, rows - cr0);
                kimi_comm_v5_prefill_col_scatter_send_f32(
                    args.comm_mem, &col_desc, in_sh_f32 + uint64_t(cr0) * KIMI_HIDDEN, crm, sl_arr[j], cst);
            }
            for (uint32_t j = 0u; j < w; j++) {
                const uint32_t cr0 = (c_idx + j) * cs;
                const uint32_t crm = std::min<uint32_t>(cs, rows - cr0);
                kimi_comm_v5_prefill_col_owner_reduce_f32(
                    args.comm_mem, &col_desc,
                    out_owner_sh + uint64_t(cr0) * my_up_cols,
                    crm, sl_arr[j], cst);
            }
            sc_live_mask |= mask_of_slots(sl_arr, w);
            // All 6 ranks executed col_scatter after any prior phase-1 waits, so col_owner_reduce proves phase-1 dead.
            ga_live_mask  = 0u;
            pf_slot_cur   = (sl_arr[w - 1u] + 1u) & 3u;
            c_idx += w;
        }
    };

    // Breakthrough B (Routed 3584 cols): 1536-row chunks -> 3 chunks in ONE single batch & 1 routed_norm_quant!
    auto comm_routed_norm_mxfp8 = [&](const float* in_f32, uint8_t* out_fp8, uint8_t* out_sc,
                                      uint32_t rows, float* rt_buf, uint8_t* fp8_buf, uint8_t* sc_buf,
                                      uint32_t rt_max_orows, const __nv_bfloat16* norm_w, cudaStream_t cst) {
        const uint32_t rk       = args.comm_mem->ranks;
        const uint32_t me       = args.comm_mem->rank;
        const uint32_t cs       = max_owner_chunk_rows(KIMI_ROUTED_HIDDEN * 4u, 1536u);
        constexpr uint32_t W_MAX = 3u;
        const uint32_t n_chunks = (rows + cs - 1u) / cs;

        uint32_t c_idx = 0u;
        while (c_idx < n_chunks) {
            uint32_t w_cnt    = 0u;
            uint32_t o_total  = 0u;
            uint32_t max_otot = 0u;
            uint32_t r0_arr[W_MAX] = {}, rc_arr[W_MAX] = {}, myr_arr[W_MAX] = {}, ooff_arr[W_MAX] = {};
            while (c_idx < n_chunks && w_cnt < W_MAX) {
                uint32_t cr0     = c_idx * cs;
                uint32_t crc     = std::min<uint32_t>(cs, rows - cr0);
                uint32_t max_myr = kimi_comm_v5_owner_row_count(0u, crc, rk);
                uint32_t myr     = kimi_comm_v5_owner_row_count(me, crc, rk);
                if (w_cnt > 0u && max_otot + max_myr > rt_max_orows) break;
                r0_arr[w_cnt]   = cr0;
                rc_arr[w_cnt]   = crc;
                myr_arr[w_cnt]  = myr;
                ooff_arr[w_cnt] = o_total;
                o_total  += myr;
                max_otot += max_myr;
                w_cnt++;
                c_idx++;
            }
            uint32_t sl_arr[W_MAX] = {};
            if (collect_clean_slots(sc_live_mask, w_cnt, sl_arr) < w_cnt) {
                fire_pf_barrier(cst);
                (void)collect_clean_slots(sc_live_mask, w_cnt, sl_arr);
            }
            for (uint32_t j = 0u; j < w_cnt; j++) {
                kimi_comm_v5_prefill_scatter_send_f32(
                    args.comm_mem, in_f32 + uint64_t(r0_arr[j]) * KIMI_ROUTED_HIDDEN,
                    rc_arr[j], KIMI_ROUTED_HIDDEN, sl_arr[j], cst);
            }
            for (uint32_t j = 0u; j < w_cnt; j++) {
                kimi_comm_v5_prefill_owner_reduce_only_f32(
                    args.comm_mem, myr_arr[j] ? (rt_buf + uint64_t(ooff_arr[j]) * KIMI_ROUTED_HIDDEN) : nullptr,
                    rc_arr[j], KIMI_ROUTED_HIDDEN, sl_arr[j], cst);
            }
            if (o_total > 0u) {
                kimi::launch_routed_norm_quant(rt_buf, norm_w, fp8_buf, sc_buf, nullptr, o_total, cst);
            }
            for (uint32_t j = 0u; j < w_cnt; j++) {
                kimi_comm_v5_prefill_routed_mxfp8_gather_send(
                    args.comm_mem,
                    myr_arr[j] ? (fp8_buf + uint64_t(ooff_arr[j]) * KIMI_ROUTED_HIDDEN) : nullptr,
                    myr_arr[j] ? (sc_buf  + uint64_t(ooff_arr[j]) * (KIMI_ROUTED_HIDDEN / 32u)) : nullptr,
                    rc_arr[j], KIMI_ROUTED_HIDDEN, sl_arr[j], cst);
            }
            for (uint32_t j = 0u; j < w_cnt; j++) {
                kimi_comm_v5_prefill_routed_mxfp8_gather_wait(
                    args.comm_mem,
                    out_fp8 + uint64_t(r0_arr[j]) * KIMI_ROUTED_HIDDEN,
                    out_sc  + uint64_t(r0_arr[j]) * (KIMI_ROUTED_HIDDEN / 32u),
                    rc_arr[j], KIMI_ROUTED_HIDDEN, sl_arr[j], cst);
            }
            sc_live_mask = 0u;
            ga_live_mask = mask_of_slots(sl_arr, w_cnt);
            pf_slot_cur  = (sl_arr[w_cnt - 1u] + 1u) & 3u;
        }
    };

    auto comm_up_ag_residual = [&](uint32_t rows, uint32_t up_cols_me,
                                   __nv_bfloat16* dst_prefix_base,
                                   const float* owner_sh_f32_opt, const float* ms_full_f32_opt,
                                   cudaStream_t cst) {
        if (opt_bulk_ag) {
            uint32_t max_c = 0u;
            for (uint32_t r = 0u; r < args.comm_mem->ranks; r++) {
                if (col_desc.col_cnts[r] > max_c) max_c = col_desc.col_cnts[r];
            }
            const uint32_t cs       = max_full_chunk_rows(max_c * 2u, 2304u);
            constexpr uint32_t W_MAX = 3u;
            const uint32_t n_chunks = (rows + cs - 1u) / cs;
            uint32_t c_idx = 0u;
            while (c_idx < n_chunks) {
                const uint32_t want = std::min<uint32_t>(W_MAX, n_chunks - c_idx);
                uint32_t sl_arr[W_MAX] = {};
                uint32_t w = collect_clean_slots(ga_live_mask, want, sl_arr);
                if (w == 0u) {
                    fire_pf_barrier(cst);
                    w = collect_clean_slots(ga_live_mask, want, sl_arr);
                }
                for (uint32_t j = 0u; j < w; j++) {
                    const uint32_t off = (c_idx + j) * cs;
                    const uint32_t rm  = std::min<uint32_t>(cs, rows - off);
                    kimi_comm_v5_prefill_bulk_ag_up_residual_send(
                        args.comm_mem, &col_desc,
                        ws.up_loc + uint64_t(off) * up_cols_me,
                        owner_sh_f32_opt ? (owner_sh_f32_opt + uint64_t(off) * up_cols_me) : nullptr,
                        dst_prefix_base + uint64_t(off) * KIMI_HIDDEN,
                        rm, sl_arr[j], cst);
                }
                for (uint32_t j = 0u; j < w; j++) {
                    const uint32_t off = (c_idx + j) * cs;
                    const uint32_t rm  = std::min<uint32_t>(cs, rows - off);
                    kimi_comm_v5_prefill_bulk_ag_up_residual_wait(
                        args.comm_mem, &col_desc,
                        dst_prefix_base + uint64_t(off) * KIMI_HIDDEN,
                        rm, sl_arr[j], cst);
                }
                sc_live_mask = 0u;
                ga_live_mask = mask_of_slots(sl_arr, w);
                pf_slot_cur  = (sl_arr[w - 1u] + 1u) & 3u;
                c_idx += w;
            }
        } else {
            uint32_t slice_idx = 0u;
            for (uint32_t off = 0u; off < rows; off += 256u, slice_idx++) {
                uint32_t rm = std::min<uint32_t>(256u, rows - off);
                kimi::launch_comm_v5_up_allgather_add_residual_f32(
                    *args.comm_mem, ws.up_loc + uint64_t(off) * up_cols_me, up_cols_me,
                    ms_full_f32_opt + uint64_t(off) * kimi::KIMI_MOE_SHARED_COLS,
                    dst_prefix_base + uint64_t(off) * KIMI_HIDDEN,
                    nullptr, rm, slice_idx & 3u, cst, args.decode_split_shared);
            }
        }
    };

    // Sequence-Parallel Bank Collectives (KIMI_PF_V7_SEQ_PARALLEL=1, 100% bit-exact 1/world bank!)
    auto comm_sp_rs_add_bf16 = [&](const __nv_bfloat16* in_p, __nv_bfloat16* dst_prefix_sp,
                                   uint32_t rows, uint32_t cols, cudaStream_t cst) {
        const uint32_t sc_cap   = max_full_chunk_rows(cols * 2u, max_orows);
        constexpr uint32_t W_SC = 3u;
        const uint32_t n_waves  = (max_orows + sc_cap - 1u) / sc_cap;
        uint32_t w_idx = 0u;
        while (w_idx < n_waves) {
            uint32_t live_cnt = popcount4(sc_live_mask);
            uint32_t w = std::min<uint32_t>(W_SC, n_waves - w_idx);
            if (live_cnt + w > 3u) {
                fire_pf_barrier(cst);
                live_cnt = popcount4(sc_live_mask);
                w = std::min<uint32_t>(3u - live_cnt, n_waves - w_idx);
            }
            uint32_t sl_arr[W_SC] = {};
            (void)collect_clean_slots(sc_live_mask, w, sl_arr);
            for (uint32_t j = 0u; j < w; j++) {
                kimi_comm_v5_prefill_sp_rs_send_bf16(
                    args.comm_mem, in_p, rows, cols, (w_idx + j) * sc_cap, sc_cap, sl_arr[j], cst);
            }
            for (uint32_t j = 0u; j < w; j++) {
                kimi_comm_v5_prefill_sp_rs_reduce_add_bf16(
                    args.comm_mem, dst_prefix_sp, rows, cols, (w_idx + j) * sc_cap, sc_cap, sl_arr[j], cst);
            }
            sc_live_mask |= mask_of_slots(sl_arr, w);
            ga_live_mask  = 0u;
            pf_slot_cur   = (sl_arr[w - 1u] + 1u) & 3u;
            w_idx += w;
        }
    };

    auto comm_sp_ag_mxfp8 = [&](const uint8_t* owner_fp8, const uint8_t* owner_sc,
                                uint8_t* out_fp8, uint8_t* out_sc,
                                uint32_t rows, uint32_t cols, cudaStream_t cst) {
        const uint32_t sc_cap    = max_full_chunk_rows(cols + (cols >> 5u), max_orows);
        constexpr uint32_t W_MAX = 3u;
        const uint32_t n_waves   = (max_orows + sc_cap - 1u) / sc_cap;
        uint32_t w_idx = 0u;
        while (w_idx < n_waves) {
            const uint32_t want = std::min<uint32_t>(W_MAX, n_waves - w_idx);
            uint32_t sl_arr[W_MAX] = {};
            uint32_t w = collect_clean_slots(ga_live_mask, want, sl_arr);
            if (w == 0u) {
                fire_pf_barrier(cst);
                w = collect_clean_slots(ga_live_mask, want, sl_arr);
            }
            for (uint32_t j = 0u; j < w; j++) {
                kimi_comm_v5_prefill_sp_ag_mxfp8_send(
                    args.comm_mem, owner_fp8, owner_sc, rows, cols, (w_idx + j) * sc_cap, sc_cap, sl_arr[j], cst);
            }
            for (uint32_t j = 0u; j < w; j++) {
                kimi_comm_v5_prefill_sp_ag_mxfp8_wait(
                    args.comm_mem, out_fp8, out_sc, rows, cols, (w_idx + j) * sc_cap, sc_cap, sl_arr[j], cst);
            }
            sc_live_mask = 0u;
            ga_live_mask = mask_of_slots(sl_arr, w);
            pf_slot_cur  = (sl_arr[w - 1u] + 1u) & 3u;
            w_idx += w;
        }
    };

    auto comm_sp_ag_bf16 = [&](const __nv_bfloat16* owner_bf16,
                               const uint8_t* owner_fp8_opt, const uint8_t* owner_sc_opt,
                               __nv_bfloat16* out_bf16,
                               uint8_t* out_fp8_opt, uint8_t* out_sc_opt,
                               uint32_t rows, uint32_t cols, cudaStream_t cst) {
        const bool wire_mxfp8    = (owner_fp8_opt != nullptr && owner_sc_opt != nullptr);
        const bool rx_quant      = (!wire_mxfp8 && out_fp8_opt != nullptr && out_sc_opt != nullptr);
        const uint32_t row_b     = cols * 2u + (wire_mxfp8 ? (cols + (cols >> 5u)) : 0u);
        const uint32_t sc_cap    = max_full_chunk_rows(row_b, max_orows);
        constexpr uint32_t W_MAX = 3u;
        const uint32_t n_waves   = (max_orows + sc_cap - 1u) / sc_cap;
        uint32_t w_idx = 0u;
        while (w_idx < n_waves) {
            const uint32_t want = std::min<uint32_t>(W_MAX, n_waves - w_idx);
            uint32_t sl_arr[W_MAX] = {};
            uint32_t w = collect_clean_slots(ga_live_mask, want, sl_arr);
            if (w == 0u) {
                fire_pf_barrier(cst);
                w = collect_clean_slots(ga_live_mask, want, sl_arr);
            }
            for (uint32_t j = 0u; j < w; j++) {
                kimi_comm_v5_prefill_sp_ag_bf16_send(
                    args.comm_mem, owner_bf16,
                    wire_mxfp8 ? owner_fp8_opt : nullptr,
                    wire_mxfp8 ? owner_sc_opt : nullptr,
                    rows, cols, (w_idx + j) * sc_cap, sc_cap, sl_arr[j], cst);
            }
            for (uint32_t j = 0u; j < w; j++) {
                if (rx_quant) {
                    kimi_comm_v5_prefill_sp_ag_bf16_quant_wait(
                        args.comm_mem, out_bf16, out_fp8_opt, out_sc_opt,
                        rows, cols, (w_idx + j) * sc_cap, sc_cap, sl_arr[j], cst);
                } else {
                    kimi_comm_v5_prefill_sp_ag_bf16_wait(
                        args.comm_mem, out_bf16, out_fp8_opt, out_sc_opt,
                        rows, cols, (w_idx + j) * sc_cap, sc_cap, sl_arr[j], cst);
                }
            }
            sc_live_mask = 0u;
            ga_live_mask = mask_of_slots(sl_arr, w);
            pf_slot_cur  = (sl_arr[w - 1u] + 1u) & 3u;
            w_idx += w;
        }
    };

    auto comm_sp_bcast_mxfp8_row = [&](const uint8_t* src_fp8, const uint8_t* src_sc,
                                       uint8_t* out_fp8, uint8_t* out_sc,
                                       uint32_t cols, uint32_t src_rank, cudaStream_t cst) {
        uint32_t sl = 0u;
        if (collect_clean_slots(ga_live_mask, 1u, &sl) == 0u) {
            fire_pf_barrier(cst);
            (void)collect_clean_slots(ga_live_mask, 1u, &sl);
        }
        kimi_comm_v5_prefill_sp_bcast_mxfp8_row_send(args.comm_mem, src_fp8, src_sc, cols, src_rank, sl, cst);
        kimi_comm_v5_prefill_sp_bcast_mxfp8_row_wait(args.comm_mem, out_fp8, out_sc, cols, src_rank, sl, cst);
        sc_live_mask = 0u;
        ga_live_mask = (1u << sl);
        pf_slot_cur  = (sl + 1u) & 3u;
    };

    auto comm_sp_up_a2a_residual = [&](uint32_t rows, __nv_bfloat16* dst_prefix_sp,
                                       const float* owner_sh_f32_opt, cudaStream_t cst) {
        uint32_t max_c = 0u;
        for (uint32_t r = 0u; r < args.comm_mem->ranks; r++) {
            if (col_desc.col_cnts[r] > max_c) max_c = col_desc.col_cnts[r];
        }
        const bool use_f32_fuse = (owner_sh_f32_opt != nullptr) && opt_up_a2a_f32_fuse;
        const uint32_t bpc      = owner_sh_f32_opt ? (use_f32_fuse ? 4u : 6u) : 2u;
        const uint32_t sc_cap   = max_full_chunk_rows(max_c * bpc, max_orows);
        constexpr uint32_t W_SC = 3u;
        const uint32_t n_waves  = (max_orows + sc_cap - 1u) / sc_cap;
        uint32_t w_idx = 0u;
        while (w_idx < n_waves) {
            uint32_t live_cnt = popcount4(sc_live_mask);
            uint32_t w = std::min<uint32_t>(W_SC, n_waves - w_idx);
            if (live_cnt + w > 3u) {
                fire_pf_barrier(cst);
                live_cnt = popcount4(sc_live_mask);
                w = std::min<uint32_t>(3u - live_cnt, n_waves - w_idx);
            }
            uint32_t sl_arr[W_SC] = {};
            (void)collect_clean_slots(sc_live_mask, w, sl_arr);
            for (uint32_t j = 0u; j < w; j++) {
                if (use_f32_fuse) {
                    kimi_comm_v5_prefill_sp_up_a2a_f32_send(
                        args.comm_mem, &col_desc, ws.up_loc, owner_sh_f32_opt,
                        rows, (w_idx + j) * sc_cap, sc_cap, sl_arr[j], cst);
                } else {
                    kimi_comm_v5_prefill_sp_up_a2a_send(
                        args.comm_mem, &col_desc, ws.up_loc, owner_sh_f32_opt,
                        rows, (w_idx + j) * sc_cap, sc_cap, sl_arr[j], cst);
                }
            }
            for (uint32_t j = 0u; j < w; j++) {
                if (use_f32_fuse) {
                    kimi_comm_v5_prefill_sp_up_a2a_f32_add_wait(
                        args.comm_mem, &col_desc, dst_prefix_sp,
                        rows, (w_idx + j) * sc_cap, sc_cap, sl_arr[j], cst);
                } else {
                    kimi_comm_v5_prefill_sp_up_a2a_add_wait(
                        args.comm_mem, &col_desc, dst_prefix_sp, owner_sh_f32_opt ? 1u : 0u,
                        rows, (w_idx + j) * sc_cap, sc_cap, sl_arr[j], cst);
                }
            }
            sc_live_mask |= mask_of_slots(sl_arr, w);
            ga_live_mask  = 0u;
            pf_slot_cur   = (sl_arr[w - 1u] + 1u) & 3u;
            w_idx += w;
        }
    };

    auto comm_sharded_prefix_kv_bulk = [&](const __nv_bfloat16* mla_base, uint64_t mla_stride,
                                           const __nv_bfloat16* dsa_base_opt, uint64_t dsa_stride,
                                           uint32_t prefix_len, __nv_bfloat16* out_mla,
                                           __nv_bfloat16* out_dsa_opt, cudaStream_t cst) {
        const auto& sb = *args.sharded_bulk_kv;
        if (prefix_len == 0u || sb.max_own_pages == 0u) return;
        const bool with_dsa      = (dsa_base_opt != nullptr && out_dsa_opt != nullptr);
        const uint32_t tok_bytes = with_dsa ? 1408u : 1152u;
        const uint32_t page_cap  = std::max<uint32_t>(1u, args.comm_mem->prefill_peer_bytes / (256u * tok_bytes));
        constexpr uint32_t W_MAX = 3u;
        const uint32_t n_waves   = (sb.max_own_pages + page_cap - 1u) / page_cap;
        uint32_t w_idx = 0u;
        while (w_idx < n_waves) {
            const uint32_t want = std::min<uint32_t>(W_MAX, n_waves - w_idx);
            uint32_t sl_arr[W_MAX] = {};
            uint32_t w = collect_clean_slots(ga_live_mask, want, sl_arr);
            if (w == 0u) {
                fire_pf_barrier(cst);
                w = collect_clean_slots(ga_live_mask, want, sl_arr);
            }
            for (uint32_t j = 0u; j < w; j++) {
                kimi_comm_v5_sharded_prefix_kv_dsa_bulk_send(
                    args.comm_mem, mla_base, mla_stride,
                    with_dsa ? dsa_base_opt : nullptr, dsa_stride,
                    sb.max_local_pages, sb.seq_gpages_dev,
                    sb.rank_lps_dev, sb.rank_own_cnts_dev, sb.max_own_stride,
                    prefix_len, (w_idx + j) * page_cap, page_cap, sl_arr[j], cst);
            }
            for (uint32_t j = 0u; j < w; j++) {
                kimi_comm_v5_sharded_prefix_kv_dsa_bulk_wait(
                    args.comm_mem, sb.rank_lps_dev, sb.rank_own_cnts_dev, sb.max_own_stride,
                    prefix_len, (w_idx + j) * page_cap, page_cap,
                    out_mla, with_dsa ? out_dsa_opt : nullptr, sl_arr[j], cst);
            }
            sc_live_mask = 0u;
            ga_live_mask = mask_of_slots(sl_arr, w);
            pf_slot_cur  = (sl_arr[w - 1u] + 1u) & 3u;
            w_idx += w;
        }
    };

    auto run_mxfp8_gemm = [&](const uint8_t* xq, const uint8_t* xs,
                              const uint8_t* w, const uint8_t* s,
                              __nv_bfloat16* out, uint32_t m_rows, uint32_t N, uint32_t K,
                              uint8_t* stage_ptr, size_t stage_cap) -> bool {
        if (m_rows >= 256u && (N & 7u) == 0u && (K & 63u) == 0u && stage_ptr != nullptr) {
            size_t w_bytes = align256(size_t(N) * size_t(K));
            size_t s_bytes = (size_t(N) * size_t(K)) >> 5u;
            if (stage_cap >= w_bytes + s_bytes) {
                kimi_v7::Mxfp8WeightV7 wv7{};
                wv7.N   = N;
                wv7.K   = K;
                wv7.d_w = reinterpret_cast<uint2*>(stage_ptr);
                wv7.d_s = reinterpret_cast<uint16_t*>(stage_ptr + w_bytes);
                if (!kimi_v7::launch_repack_mxfp8_v7(w, s, wv7, st)) return false;
                return kimi_v7::launch_dense_mxfp8_prefill_v7(xq, xs, wv7, out, m_rows, st);
            }
        }
        kimi::launch_mxfp8_prefill_gemm(xq, xs, w, s, out, m_rows, N, K, st);
        return cudaGetLastError() == cudaSuccess;
    };

    auto fail_cuda = [&](const char* where, uint32_t layer) -> KimiFastStatus {
        cudaError_t ce = cudaGetLastError();
        drain_all();
        std::fprintf(stderr, "[prefill_v7_bridge] CUDA failure at %s (layer=%u M=%u start=%u): %s\n",
                     where, layer, M, start_pos, cudaGetErrorString(ce));
        return KIMI_FAST_ERR_CUDA;
    };

    auto run_attn_sub = [&](const kimi::LoadedLayer& L, uint32_t l,
                            uint32_t r0, uint32_t sub_m, uint32_t kv_start_pos,
                            uint32_t prev_bank_cnt, uint32_t kda_idx, uint32_t mla_idx) -> KimiFastStatus {
        const uint32_t sub_tot_kv = kv_start_pos + sub_m;
        if (seq_sp) {
            tmr.record(prof ? prof->ms_attn_res : dummy_ms, [&]() {
                if (my_rows > 0u) {
                    kimi::AttnResPtrs ap_attn{};
                    ap_attn.num_cands = prev_bank_cnt + 1u;
                    for (uint32_t b = 0u; b < ap_attn.num_cands; b++) {
                        ap_attn.cands[b] = ws.bank[b];
                    }
                    kimi::launch_attn_res_norm(
                        ap_attn, L.attn_res_norm, L.attn_res_proj, L.input_ln,
                        sp_bf16_tmp, sp_fp8_tmp, sp_sc_tmp, nullptr, my_rows, st);
                }
            });
            tmr.record(prof ? prof->ms_comm : dummy_ms, [&]() {
                comm_sp_ag_mxfp8(sp_fp8_tmp, sp_sc_tmp, ws.norm_fp8, ws.norm_sc, M, KIMI_HIDDEN, st);
            });
        } else {
            tmr.record(prof ? prof->ms_attn_res : dummy_ms, [&]() {
                kimi::AttnResPtrs ap_attn{};
                ap_attn.num_cands = prev_bank_cnt + 1u;
                for (uint32_t b = 0u; b < ap_attn.num_cands; b++) {
                    ap_attn.cands[b] = ws.bank[b] + uint64_t(r0) * KIMI_HIDDEN;
                }
                kimi::launch_attn_res_norm(
                    ap_attn, L.attn_res_norm, L.attn_res_proj, L.input_ln,
                    ws.norm_bf16 + uint64_t(r0) * KIMI_HIDDEN,
                    ws.norm_fp8  + uint64_t(r0) * KIMI_HIDDEN,
                    ws.norm_sc   + uint64_t(r0) * (KIMI_HIDDEN / 32u),
                    nullptr, sub_m, st);
            });
        }

        const uint8_t* n_fp8 = ws.norm_fp8 + uint64_t(r0) * KIMI_HIDDEN;
        const uint8_t* n_sc  = ws.norm_sc  + uint64_t(r0) * (KIMI_HIDDEN / 32u);

        if (!L.is_mla) {
            if (!args.kda_states || !args.conv_hist) return KIMI_FAST_ERR_INVALID_ARG;
            bool ok = true;
            tmr.record(prof ? prof->ms_kda_gemms : dummy_ms, [&]() {
                size_t qkvg_w = align256(8192ull * KIMI_HIDDEN);
                size_t qkvg_s = (8192ull * KIMI_HIDDEN) >> 5u;
                if (sub_m >= 256u && ws.w_stage_attn && ws.w_stage_attn_bytes >= qkvg_w + qkvg_s) {
                    kimi_v7::Mxfp8WeightV7 wv7{};
                    wv7.N   = 8192u;
                    wv7.K   = KIMI_HIDDEN;
                    wv7.d_w = reinterpret_cast<uint2*>(ws.w_stage_attn);
                    wv7.d_s = reinterpret_cast<uint16_t*>(ws.w_stage_attn + qkvg_w);
                    ok = ok && kimi_v7::launch_repack_mxfp8_v7(L.w_qkvg, L.s_qkvg, wv7, st);
                    ok = ok && kimi_v7::launch_dense_mxfp8_prefill_128x256_qkvg(
                        n_fp8, n_sc, wv7, ws.q_raw, ws.k_raw, ws.v_raw, ws.g_raw, sub_m, st);
                } else {
                    ok = ok && kimi_v7::launch_dense_mxfp8_l1_direct_qkvg_v7(
                        n_fp8, n_sc, L.w_qkvg, L.s_qkvg,
                        ws.q_raw, ws.k_raw, ws.v_raw, ws.g_raw, sub_m, KIMI_HIDDEN, st);
                }
                ok = ok && run_mxfp8_gemm(n_fp8, n_sc, L.w_fa, L.s_fa, ws.fa_out, sub_m, 128u, KIMI_HIDDEN, ws.w_stage_attn, ws.w_stage_attn_bytes);
                ok = ok && run_mxfp8_gemm(n_fp8, n_sc, L.w_b,  L.s_b,  ws.b_out,  sub_m, 16u,  KIMI_HIDDEN, nullptr, 0u);
                kimi::launch_act_quant_bf16_to_mxfp8(ws.fa_out, ws.fa_fp8, ws.fa_sc, sub_m, 128u, nullptr, st);
                ok = ok && run_mxfp8_gemm(ws.fa_fp8, ws.fa_sc, L.w_fb, L.s_fb, ws.fb_out, sub_m, 2048u, 128u, ws.w_stage_attn, ws.w_stage_attn_bytes);
            });
            if (!ok) return fail_cuda("kda_gemms", l);

            __nv_bfloat16* ch = args.conv_hist[kda_idx];
            tmr.record(prof ? prof->ms_kda_core : dummy_ms, [&]() {
                ok = kimi_v7::launch_kda_wy_prefill_v7(
                    ws.q_raw, ws.k_raw, ws.v_raw, ws.g_raw, ws.fb_out, ws.b_out,
                    L.conv_q, L.conv_k, L.conv_v, L.dt_bias, L.a_log, L.o_norm,
                    ch, ch + 3u * 2048u, ch + 6u * 2048u,
                    args.kda_states[kda_idx], ws.attn_out, ws.attn_fp8, ws.attn_sc,
                    sub_m, ws.kda_sc, st);
            });
            if (!ok) return fail_cuda("kda_wy", l);
        } else {
            const bool need_dsa = (sub_tot_kv > KIMI_IDX_KEEP);
            const bool use_sharded_bulk =
                sharded_mla &&
                (args.sharded_bulk_kv != nullptr) &&
                (args.sharded_bulk_kv->layer_view_fn != nullptr) &&
                (args.sharded_bulk_kv->commit_fn != nullptr) &&
                (ws.sh_tmp_mla != nullptr) &&
                (ws.sh_tmp_dsa != nullptr) &&
                (sub_tot_kv <= ws.sh_tmp_cap) &&
                (sub_tot_kv <= ws.cfg.max_kv_len) &&
                rdma &&
                (args.comm_mem->prefill_peer_bytes >= 256u * 1408u);
            bool ok = true;
            tmr.record(prof ? prof->ms_mla_gemms : dummy_ms, [&]() {
                ok = ok && run_mxfp8_gemm(n_fp8, n_sc, L.w_qa,  L.s_qa,  ws.mla_qa,  sub_m, 1536u, KIMI_HIDDEN, ws.w_stage_attn, ws.w_stage_attn_bytes);
                ok = ok && run_mxfp8_gemm(n_fp8, n_sc, L.w_kva, L.s_kva, ws.mla_kva, sub_m, 576u,  KIMI_HIDDEN, nullptr, 0u);
                ok = ok && run_mxfp8_gemm(n_fp8, n_sc, L.w_g,   L.s_g,   ws.g_raw,   sub_m, 2048u, KIMI_HIDDEN, ws.w_stage_attn, ws.w_stage_attn_bytes);
                if (L.w_idx_wk) {
                    ok = ok && run_mxfp8_gemm(n_fp8, n_sc, L.w_idx_wk, L.s_idx_wk, ws.idx_k, sub_m, 128u, KIMI_HIDDEN, ws.w_stage_attn, ws.w_stage_attn_bytes);
                }
                if (need_dsa && L.w_idx_w) {
                    ok = ok && run_mxfp8_gemm(n_fp8, n_sc, L.w_idx_w, L.s_idx_w, ws.idx_w, sub_m, 32u, KIMI_HIDDEN, nullptr, 0u);
                    if (!sharded_mla || use_sharded_bulk) {
                        uint32_t nw = sub_m * KIMI_IDX_HEADS;
                        bf16_to_f32_kernel<<<(nw + 255u) / 256u, 256, 0, st>>>(ws.idx_w, ws.idx_w_f32, nw);
                    }
                }
                kimi::launch_rms_norm_quant(ws.mla_qa, L.q_norm, nullptr, ws.mla_qr_fp8, ws.mla_qr_sc, 1536u, nullptr, sub_m, st);
                ok = ok && run_mxfp8_gemm(ws.mla_qr_fp8, ws.mla_qr_sc, L.w_qb, L.s_qb, ws.mla_qb, sub_m, 3072u, 1536u, ws.w_stage_attn, ws.w_stage_attn_bytes);
                if (need_dsa && L.w_idx_wq) {
                    ok = ok && run_mxfp8_gemm(ws.mla_qr_fp8, ws.mla_qr_sc, L.w_idx_wq, L.s_idx_wq, ws.idx_q, sub_m, 4096u, 1536u, ws.w_stage_attn, ws.w_stage_attn_bytes);
                }
            });
            if (!ok) return fail_cuda("mla_gemms", l);

            if (sharded_mla && !use_sharded_bulk) {
                KimiFastStatus sh_st = KIMI_FAST_OK;
                tmr.record(prof ? prof->ms_mla_flash : dummy_ms, [&]() {
                    sh_st = args.sharded_mla_fn(
                        args.sharded_mla_user, mla_idx, L,
                        ws.mla_qb, ws.mla_kva, ws.idx_k, ws.idx_q, ws.idx_w, ws.g_raw,
                        kv_start_pos, sub_m, ws.attn_out, ws.attn_fp8, ws.attn_sc, st);
                });
                if (sh_st != KIMI_FAST_OK) {
                    drain_all();
                    return sh_st;
                }
            } else {
            __nv_bfloat16* mla_kv_buf = nullptr;
            __nv_bfloat16* dsa_kv_buf = nullptr;
            uint32_t       kv_buf_cap = 0u;
            if (use_sharded_bulk) {
                if (kv_start_pos > 0u) {
                    const __nv_bfloat16* mla_base = nullptr;
                    const __nv_bfloat16* dsa_base = nullptr;
                    uint64_t mla_stride = 0ull, dsa_stride = 0ull;
                    KimiFastStatus lv_st = args.sharded_bulk_kv->layer_view_fn(
                        args.sharded_bulk_kv->user, mla_idx,
                        &mla_base, &mla_stride, &dsa_base, &dsa_stride, st);
                    if (lv_st != KIMI_FAST_OK) {
                        drain_all();
                        return lv_st;
                    }
                    const bool ag_dsa = (need_dsa && L.w_idx_wk != nullptr && dsa_base != nullptr);
                    tmr.record(prof ? prof->ms_comm : dummy_ms, [&]() {
                        comm_sharded_prefix_kv_bulk(
                            mla_base, mla_stride,
                            ag_dsa ? dsa_base : nullptr, dsa_stride,
                            kv_start_pos, ws.sh_tmp_mla,
                            ag_dsa ? ws.sh_tmp_dsa : nullptr, st);
                    });
                }
                mla_kv_buf = ws.sh_tmp_mla;
                dsa_kv_buf = ws.sh_tmp_dsa;
                kv_buf_cap = ws.sh_tmp_cap;
            } else {
                CtxV6LayerPool& pool = args.ctx_pools[mla_idx];
                mla_kv_buf = pool.d_mla_pages;
                dsa_kv_buf = pool.d_dsa_pages;
                kv_buf_cap = pool.cfg.max_context;
            }

            KimiFastStatus commit_st = KIMI_FAST_OK;
            tmr.record(prof ? prof->ms_mla_kv : dummy_ms, [&]() {
                kimi::launch_mla_kv_norm_append(ws.mla_kva, L.kv_norm, mla_kv_buf,
                                                kv_start_pos, kv_buf_cap, nullptr, sub_m, st, nullptr);
                const bool do_dsa_k = (L.w_idx_wk && L.idx_knorm_w && L.idx_knorm_b);
                if (do_dsa_k) {
                    kimi::launch_dsa_k_norm_append(ws.idx_k, L.idx_knorm_w, L.idx_knorm_b, dsa_kv_buf,
                                                   kv_start_pos, kv_buf_cap, nullptr, sub_m, st, nullptr);
                }
                if (use_sharded_bulk) {
                    commit_st = args.sharded_bulk_kv->commit_fn(
                        args.sharded_bulk_kv->user, mla_idx,
                        mla_kv_buf + uint64_t(kv_start_pos) * 576ull,
                        do_dsa_k ? (dsa_kv_buf + uint64_t(kv_start_pos) * KIMI_IDX_DIM) : nullptr,
                        sub_m, st);
                }
            });
            if (commit_st != KIMI_FAST_OK) {
                drain_all();
                return commit_st;
            }

            const uint32_t dense_m = (kv_start_pos >= KIMI_IDX_KEEP)
                ? 0u
                : std::min<uint32_t>(sub_m, KIMI_IDX_KEEP - kv_start_pos);

            if (dense_m > 0u) {
                tmr.record(prof ? prof->ms_mla_flash : dummy_ms, [&]() {
                    ok = kimi_v7::launch_flash_mla_unabsorbed_v7(
                        ws.mla_qb, mla_kv_buf, L.kv_b_bf16, ws.g_raw,
                        nullptr, 0u, kv_start_pos, dense_m, kv_start_pos + dense_m,
                        ws.attn_out, ws.attn_fp8, ws.attn_sc,
                        ws.mla_sc, st, nullptr, L.wuk_stride_rows, L.wuv_packed);
                });
                if (!ok) return fail_cuda("mla_flash_dense", l);
            }

            if (dense_m < sub_m) {
                const bool any_slab_prunes = (ws.cfg.enable_dsa_pruning && sub_tot_kv > 8192u);
                if (any_slab_prunes) {
                    tmr.record(prof ? prof->ms_dsa_tc : dummy_ms, [&]() {
                        ok = kimi_v7::launch_dsa_build_page_bounds_v7(
                            dsa_kv_buf, sub_tot_kv, ws.d_dsa_bounds, st);
                    });
                    if (!ok) return fail_cuda("dsa_bounds", l);
                }

                const uint32_t dsa_slab = ws.cfg.dsa_slab_m;
                for (uint32_t q0 = dense_m; q0 < sub_m; q0 += dsa_slab) {
                    uint32_t qm = std::min<uint32_t>(dsa_slab, sub_m - q0);
                    uint32_t slab_start_pos = kv_start_pos + q0;
                    uint32_t slab_kv_len    = slab_start_pos + qm;
                    kimi_v7::DsaPruneStats pstats{};
                    uint32_t do_prune = (ws.cfg.enable_dsa_pruning && slab_kv_len > 8192u) ? 1u : 0u;
                    tmr.record(prof ? prof->ms_dsa_tc : dummy_ms, [&]() {
                        ok = kimi_v7::launch_dsa_tc_pruned_topk_v7(
                            ws.idx_q + uint64_t(q0) * (KIMI_IDX_HEADS * KIMI_IDX_DIM),
                            ws.idx_w_f32 + uint64_t(q0) * KIMI_IDX_HEADS,
                            dsa_kv_buf, ws.d_dsa_bounds,
                            slab_start_pos, qm, slab_kv_len, KIMI_IDX_KEEP,
                            do_prune,
                            ws.dsa_topk_pos + uint64_t(q0) * KIMI_IDX_KEEP,
                            ws.dsa_topk_scores,
                            ws.dsa_sc, want_dsa_stats ? &pstats : nullptr, st);
                    });
                    if (!ok) return fail_cuda("dsa_tc", l);
                    if (want_dsa_stats) {
                        prof->dsa_total_bp  += pstats.total_block_pages;
                        prof->dsa_pruned_bp += pstats.pruned_block_pages;
                    }
                }

                uint32_t worst_mask_words = (sub_tot_kv + 63u) >> 6u;
                if (worst_mask_words == 0u) worst_mask_words = 1u;
                uint32_t mla_slab = static_cast<uint32_t>(ws.su_sc.max_mask_u64 / size_t(worst_mask_words));
                if (mla_slab < 64u) mla_slab = 64u;
                mla_slab = (mla_slab / 64u) * 64u;

                for (uint32_t q0 = dense_m; q0 < sub_m; q0 += mla_slab) {
                    uint32_t qm = std::min<uint32_t>(mla_slab, sub_m - q0);
                    uint32_t slab_start_pos = kv_start_pos + q0;
                    uint32_t slab_kv_len    = slab_start_pos + qm;
                    uint32_t num_active     = 0u;

                    tmr.record(prof ? prof->ms_dsa_tc : dummy_ms, [&]() {
                        ok = kimi_v7::launch_build_mla_sparse_union_v7(
                            ws.dsa_topk_pos + uint64_t(q0) * KIMI_IDX_KEEP,
                            qm, KIMI_IDX_KEEP, slab_kv_len,
                            ws.su_sc, &num_active, st);
                    });
                    if (!ok) return fail_cuda("mla_sparse_union", l);

                    tmr.record(prof ? prof->ms_mla_flash : dummy_ms, [&]() {
                        ok = kimi_v7::launch_flash_mla_unabsorbed_v7(
                            ws.mla_qb + uint64_t(q0) * (KIMI_HEADS_TP6 * kimi_v7::MLA_V7_Q_DIM),
                            mla_kv_buf, L.kv_b_bf16,
                            ws.g_raw + uint64_t(q0) * KIMI_KDA_OUT_TP6,
                            ws.su_sc.d_active_keys, num_active,
                            slab_start_pos, qm, slab_kv_len,
                            ws.attn_out + uint64_t(q0) * KIMI_KDA_OUT_TP6,
                            ws.attn_fp8 + uint64_t(q0) * KIMI_KDA_OUT_TP6,
                            ws.attn_sc  + uint64_t(q0) * (KIMI_KDA_OUT_TP6 / 32u),
                            ws.mla_sc, st, ws.su_sc.d_active_mask,
                            L.wuk_stride_rows, L.wuv_packed);
                    });
                    if (!ok) return fail_cuda("mla_flash_sparse", l);
                }
            }
            }
        }

        bool ok = true;
        tmr.record(prof ? prof->ms_oproj : dummy_ms, [&]() {
            ok = run_mxfp8_gemm(ws.attn_fp8, ws.attn_sc, L.w_o, L.s_o,
                                ws.proj_out + uint64_t(r0) * KIMI_HIDDEN,
                                sub_m, KIMI_HIDDEN, 2048u, ws.w_stage_attn, ws.w_stage_attn_bytes);
        });
        if (!ok) return fail_cuda("o_proj", l);
        return KIMI_FAST_OK;
    };

    uint32_t bank_cnt = 0u;
    uint32_t kda_idx  = 0u;
    uint32_t mla_idx  = 0u;

    for (uint32_t l = 0u; l < args.num_layers; l++) {
        const kimi::LoadedLayer& L = args.layers[l];
        const bool writes = ((l % KIMI_ATTN_RES_BLOCK) == 0u);
        const uint32_t prev_bank_cnt = bank_cnt;
        if (writes && bank_cnt < KIMI_MAX_BANK) {
            bank_cnt++;
        }
        __nv_bfloat16* prefix_ptr = ws.bank[bank_cnt];
        if (writes) {
            const uint32_t zero_rows = seq_sp ? my_rows : M;
            if (zero_rows > 0u &&
                cudaMemsetAsync(prefix_ptr, 0, uint64_t(zero_rows) * KIMI_HIDDEN * 2ull, st) != cudaSuccess) {
                return fail_cuda("bank_zero", l);
            }
        }
        if (prof) {
            if (L.is_mla) prof->mla_layers++; else prof->kda_layers++;
        }

        // --- Sub-layer A: Attention ---
        {
            KimiFastStatus ast = run_attn_sub(L, l, 0u, M, start_pos, prev_bank_cnt, kda_idx, mla_idx);
            if (ast != KIMI_FAST_OK) return ast;
            if (!L.is_mla) kda_idx++; else mla_idx++;

            if (seq_sp) {
                tmr.record(prof ? prof->ms_comm : dummy_ms, [&]() {
                    comm_sp_rs_add_bf16(ws.proj_out, prefix_ptr, M, KIMI_HIDDEN, st);
                });
            } else {
                if (rdma) {
                    tmr.record(prof ? prof->ms_comm : dummy_ms, [&]() {
                        comm_pf_ar_bf16(ws.proj_out, ws.ar_out, M, KIMI_HIDDEN, st);
                    });
                }
                kimi::launch_add_residual_bf16(prefix_ptr, rdma ? ws.ar_out : ws.proj_out,
                                               nullptr, KIMI_HIDDEN, nullptr, M, st);
            }
        }

        // --- Sub-layer B: Block AttnRes + Dense/MoE FFN ---
        auto run_mlp_res_norm = [&](uint32_t sub_m, bool need_bf16) {
            if (seq_sp) {
                const bool bf16_only_wire = need_bf16 && opt_sp_bf16_only;
                tmr.record(prof ? prof->ms_attn_res : dummy_ms, [&]() {
                    if (my_rows > 0u) {
                        kimi::AttnResPtrs ap_mlp{};
                        ap_mlp.num_cands = bank_cnt + 1u;
                        for (uint32_t b = 0u; b < ap_mlp.num_cands; b++) {
                            ap_mlp.cands[b] = ws.bank[b];
                        }
                        kimi::launch_attn_res_norm(
                            ap_mlp, L.mlp_res_norm, L.mlp_res_proj, L.post_attn_ln,
                            sp_bf16_tmp,
                            bf16_only_wire ? nullptr : sp_fp8_tmp,
                            bf16_only_wire ? nullptr : sp_sc_tmp,
                            nullptr, my_rows, st);
                    }
                });
                tmr.record(prof ? prof->ms_comm : dummy_ms, [&]() {
                    if (need_bf16) {
                        comm_sp_ag_bf16(sp_bf16_tmp,
                                        bf16_only_wire ? nullptr : sp_fp8_tmp,
                                        bf16_only_wire ? nullptr : sp_sc_tmp,
                                        ws.norm_bf16, ws.norm_fp8, ws.norm_sc, M, KIMI_HIDDEN, st);
                    } else {
                        comm_sp_ag_mxfp8(sp_fp8_tmp, sp_sc_tmp, ws.norm_fp8, ws.norm_sc, M, KIMI_HIDDEN, st);
                    }
                });
            } else {
                tmr.record(prof ? prof->ms_attn_res : dummy_ms, [&]() {
                    kimi::AttnResPtrs ap_mlp{};
                    ap_mlp.num_cands = bank_cnt + 1u;
                    for (uint32_t b = 0u; b < ap_mlp.num_cands; b++) {
                        ap_mlp.cands[b] = ws.bank[b];
                    }
                    kimi::launch_attn_res_norm(
                        ap_mlp, L.mlp_res_norm, L.mlp_res_proj, L.post_attn_ln,
                        ws.norm_bf16, ws.norm_fp8, ws.norm_sc, nullptr, sub_m, st);
                });
            }
        };

        if (L.is_dense_ffn) {
            if (prof) prof->dense_layers++;
            run_mlp_res_norm(M, false);
            bool ok = true;
            tmr.record(prof ? prof->ms_dense_ffn : dummy_ms, [&]() {
                ok = ok && run_mxfp8_gemm(ws.norm_fp8, ws.norm_sc, L.w_dense_gate, L.s_dense_gate, ws.dense_gate, M, 5632u, KIMI_HIDDEN, ws.w_stage_attn, ws.w_stage_attn_bytes);
                ok = ok && run_mxfp8_gemm(ws.norm_fp8, ws.norm_sc, L.w_dense_up,   L.s_dense_up,   ws.dense_up,   M, 5632u, KIMI_HIDDEN, ws.w_stage_attn, ws.w_stage_attn_bytes);
                kimi::launch_situ_quant(ws.dense_gate, ws.dense_up, ws.dense_fp8, ws.dense_sc, 5632u, nullptr, M, st);
                ok = ok && run_mxfp8_gemm(ws.dense_fp8, ws.dense_sc, L.w_dense_down, L.s_dense_down, ws.proj_out, M, KIMI_HIDDEN, 5632u, ws.w_stage_attn, ws.w_stage_attn_bytes);
            });
            if (!ok) return fail_cuda("dense_ffn", l);
            if (seq_sp) {
                tmr.record(prof ? prof->ms_comm : dummy_ms, [&]() {
                    comm_sp_rs_add_bf16(ws.proj_out, prefix_ptr, M, KIMI_HIDDEN, st);
                });
            } else {
                if (rdma) {
                    tmr.record(prof ? prof->ms_comm : dummy_ms, [&]() {
                        comm_pf_ar_bf16(ws.proj_out, ws.ar_out, M, KIMI_HIDDEN, st);
                    });
                }
                kimi::launch_add_residual_bf16(prefix_ptr, rdma ? ws.ar_out : ws.proj_out,
                                               nullptr, KIMI_HIDDEN, nullptr, M, st);
            }
        } else {
            if (prof) prof->moe_layers++;
            run_mlp_res_norm(M, true);
            bool ok = true;

            if (L.shared_gate_k2) {
                if (!use_side) {
                    tmr.record(prof ? prof->ms_shared_k2 : dummy_ms, [&]() {
                        ok = kimi_v7::launch_shared_k2_prefill_v7(
                            ws.norm_bf16, L.shared_gate_k2, L.shared_up_k2, L.shared_down_k2,
                            L.shared_scales, ws.shared_f32, M, ws.shk2_sc, st);
                    });
                    if (!ok) return fail_cuda("shared_k2_sync", l);
                } else {
                    if (cudaEventRecord(args.ev_split, st) != cudaSuccess ||
                        cudaStreamWaitEvent(st_side, args.ev_split, 0) != cudaSuccess) {
                        return fail_cuda("shared_k2_split", l);
                    }
                    side_pending = true;
                    tmr.side_begin(st_side);
                    if (!kimi_v7::launch_shared_k2_prefill_v7(
                            ws.norm_bf16, L.shared_gate_k2, L.shared_up_k2, L.shared_down_k2,
                            L.shared_scales, ws.shared_f32, M, ws.shk2_sc, st_side)) {
                        return fail_cuda("shared_k2_side", l);
                    }
                    tmr.side_end(st_side, prof ? prof->ms_shared_k2 : dummy_ms);
                    if (!(opt_sh_comm_ov && has_split_slab)) {
                        if (cudaEventRecord(args.ev_join, st_side) != cudaSuccess) {
                            return fail_cuda("shared_k2_ev_join", l);
                        }
                    }
                }
            }

            if (tp6_sharded) {
                tmr.record(prof ? prof->ms_router : dummy_ms, [&]() {
                    ok = kimi_v7::launch_router_bf16_tc_local_prefill_v7(
                        ws.norm_bf16, L.w_router, L.router_bias,
                        L.router_offset, L.router_count,
                        ws.r_cands, ws.r_scr, M, st);
                });
                if (!ok) return fail_cuda("router_tp6", l);

                tmr.record(prof ? prof->ms_down_proj : dummy_ms, [&]() {
                    ok = run_mxfp8_gemm(ws.norm_fp8, ws.norm_sc, L.w_down_proj, L.s_down_proj,
                                        ws.down_loc, M, L.down_count, KIMI_HIDDEN, ffn_stage_ptr, ffn_stage_cap);
                });
                if (!ok) return fail_cuda("down_proj_tp6", l);

                if (rdma) {
                    tmr.record(prof ? prof->ms_comm : dummy_ms, [&]() {
                        comm_dr_ag_rows(M, L.down_count, st);
                    });
                }
            } else {
                tmr.record(prof ? prof->ms_router : dummy_ms, [&]() {
                    ok = kimi_v7::launch_router_bf16_tc_prefill_v7(
                        ws.norm_bf16, L.w_router, L.router_bias,
                        ws.topk_ids, ws.topk_gates, ws.r_scr, M, L.router_count, st);
                });
                if (!ok) return fail_cuda("router_full", l);

                tmr.record(prof ? prof->ms_down_proj : dummy_ms, [&]() {
                    ok = run_mxfp8_gemm(ws.norm_fp8, ws.norm_sc, L.w_down_proj, L.s_down_proj,
                                        ws.down_lat, M, KIMI_ROUTED_HIDDEN, KIMI_HIDDEN, ffn_stage_ptr, ffn_stage_cap);
                });
                if (!ok) return fail_cuda("down_proj", l);
            }

            bool sh_comm_overlapped = false;
            if (L.shared_gate_k2 && side_pending && opt_sh_comm_ov && has_split_slab) {
                if (cudaEventRecord(ws.ev_dr_done, st) != cudaSuccess ||
                    cudaStreamWaitEvent(st_side, ws.ev_dr_done, 0) != cudaSuccess) {
                    return fail_cuda("sh_comm_ov_sync", l);
                }
                comm_shared_col_reduce(ws.shared_f32, owner_sh, M, st_side);
                if (cudaEventRecord(args.ev_join, st_side) != cudaSuccess) {
                    return fail_cuda("sh_comm_ov_join", l);
                }
                sh_comm_overlapped = true;
            }

            tmr.record(prof ? prof->ms_moe_k1p5 : dummy_ms, [&]() {
                if (L.moe_tp6_buf.ptr) {
                    ok = kimi_v7::launch_moe_prefill_v7(
                        ws.down_lat, ws.topk_ids, ws.topk_gates,
                        static_cast<const uint8_t*>(L.moe_tp6_buf.ptr),
                        ws.moe_f32, M, ws.moe_sc, st,
                        moe_tile_ptr, moe_tile_rows);
                } else {
                    ok = (cudaMemsetAsync(ws.moe_f32, 0, uint64_t(M) * KIMI_ROUTED_HIDDEN * 4ull, st) == cudaSuccess);
                }
            });
            if (!ok) return fail_cuda("moe_k1p5", l);

            if (side_pending) {
                if (cudaStreamWaitEvent(st, args.ev_join, 0) != cudaSuccess) {
                    return fail_cuda("shared_k2_join", l);
                }
                side_pending = false;
            }

            const float* owner_sh_ptr = nullptr;
            {
                const float* ms_full = nullptr;
                if (!rdma) {
                    kimi::launch_pack_moe_shared_f32(ws.moe_f32, L.shared_gate_k2 ? ws.shared_f32 : nullptr,
                                                     ws.ms_in_f32, nullptr, M, st);
                    ms_full = ws.ms_in_f32;
                    kimi::launch_routed_norm_quant_packed_f32(ms_full, L.routed_norm, ws.routed_fp8, ws.routed_sc, nullptr, M, st);
                } else if (has_split_slab && (opt_split_sh || opt_routed_norm)) {
                    tmr.record(prof ? prof->ms_comm : dummy_ms, [&]() {
                        if (opt_routed_norm) {
                            comm_routed_norm_mxfp8(ws.moe_f32, ws.routed_fp8, ws.routed_sc, M,
                                                   owner_rt, owner_fp8, owner_sc, rt_orows, L.routed_norm, st);
                        } else {
                            comm_pf_ar_f32(ws.moe_f32, ws.moe_f32, M, KIMI_ROUTED_HIDDEN, st);
                            kimi::launch_routed_norm_quant(ws.moe_f32, L.routed_norm, ws.routed_fp8, ws.routed_sc, nullptr, M, st);
                        }
                        if (L.shared_gate_k2) {
                            if (sh_comm_overlapped) {
                                owner_sh_ptr = owner_sh;
                            } else if (opt_split_sh) {
                                comm_shared_col_reduce(ws.shared_f32, owner_sh, M, st);
                                owner_sh_ptr = owner_sh;
                            } else {
                                comm_pf_ar_f32(ws.shared_f32, ws.shared_f32, M, KIMI_HIDDEN, st);
                                if (opt_bulk_ag || seq_sp) {
                                    uint32_t my_off = col_desc.col_offs[args.comm_mem->rank];
                                    uint32_t tot_el = M * my_up_cols;
                                    slice_f32_cols_kernel<<<(tot_el + 255u) / 256u, 256, 0, st>>>(
                                        ws.shared_f32, owner_sh, M, KIMI_HIDDEN, my_off, my_up_cols);
                                    owner_sh_ptr = owner_sh;
                                } else {
                                    copy_shared_to_ms_f32_kernel<<<(M * KIMI_HIDDEN + 255u) / 256u, 256, 0, st>>>(
                                        ws.shared_f32, ws.ms_ar_f32, M);
                                    ms_full = ws.ms_ar_f32;
                                }
                            }
                        } else if (!opt_bulk_ag && tp6_sharded) {
                            cudaMemsetAsync(ws.ms_ar_f32, 0, uint64_t(M) * kimi::KIMI_MOE_SHARED_COLS * 4ull, st);
                            ms_full = ws.ms_ar_f32;
                        }
                    });
                } else {
                    kimi::launch_pack_moe_shared_f32(ws.moe_f32, L.shared_gate_k2 ? ws.shared_f32 : nullptr,
                                                     ws.ms_in_f32, nullptr, M, st);
                    tmr.record(prof ? prof->ms_comm : dummy_ms, [&]() {
                        comm_pf_ar_f32(ws.ms_in_f32, ws.ms_ar_f32, M, kimi::KIMI_MOE_SHARED_COLS, st);
                    });
                    ms_full = ws.ms_ar_f32;
                    kimi::launch_routed_norm_quant_packed_f32(ms_full, L.routed_norm, ws.routed_fp8, ws.routed_sc, nullptr, M, st);
                }

                uint8_t* up_stage = has_split_slab ? ffn_stage_ptr : (rdma ? reinterpret_cast<uint8_t*>(ws.ms_in_f32) : reinterpret_cast<uint8_t*>(ws.moe_f32));
                size_t   up_cap   = has_split_slab ? ffn_stage_cap : (rdma ? ms_slab_bytes : (size_t(ws.cfg.max_chunk_m) * KIMI_ROUTED_HIDDEN * 4ull));

                if (tp6_sharded && rdma) {
                    tmr.record(prof ? prof->ms_up_proj : dummy_ms, [&]() {
                        ok = run_mxfp8_gemm(ws.routed_fp8, ws.routed_sc, L.w_up_proj, L.s_up_proj,
                                            ws.up_loc, M, L.up_count, KIMI_ROUTED_HIDDEN, up_stage, up_cap);
                    });
                    if (!ok) return fail_cuda("up_proj_tp6", l);

                    if ((opt_bulk_ag || seq_sp) && !owner_sh_ptr && ms_full && L.shared_gate_k2) {
                        uint32_t my_off = col_desc.col_offs[args.comm_mem->rank];
                        uint32_t tot_el = M * my_up_cols;
                        slice_f32_cols_kernel<<<(tot_el + 255u) / 256u, 256, 0, st>>>(
                            ms_full + KIMI_ROUTED_HIDDEN, ws.ms_in_f32, M,
                            kimi::KIMI_MOE_SHARED_COLS, my_off, my_up_cols);
                        owner_sh_ptr = ws.ms_in_f32;
                    }
                    tmr.record(prof ? prof->ms_comm : dummy_ms, [&]() {
                        if (seq_sp) {
                            comm_sp_up_a2a_residual(M, prefix_ptr, owner_sh_ptr, st);
                        } else {
                            comm_up_ag_residual(M, L.up_count, prefix_ptr, owner_sh_ptr, ms_full, st);
                        }
                    });
                } else {
                    tmr.record(prof ? prof->ms_up_proj : dummy_ms, [&]() {
                        ok = run_mxfp8_gemm(ws.routed_fp8, ws.routed_sc, L.w_up_proj, L.s_up_proj,
                                            ws.proj_out, M, KIMI_HIDDEN, KIMI_ROUTED_HIDDEN, up_stage, up_cap);
                    });
                    if (!ok) return fail_cuda("up_proj", l);
                    if (!ms_full) {
                        // Non-sharded + split_slab path
                        copy_shared_to_ms_f32_kernel<<<(M * KIMI_HIDDEN + 255u) / 256u, 256, 0, st>>>(
                            L.shared_gate_k2 ? ws.shared_f32 : nullptr, ws.ms_ar_f32, M);
                        ms_full = ws.ms_ar_f32;
                    }
                    if (seq_sp) {
                        if (my_rows > 0u) {
                            kimi::launch_add_routed_shared_residual_f32(
                                prefix_ptr,
                                ws.proj_out + uint64_t(my_r0) * KIMI_HIDDEN,
                                ms_full + uint64_t(my_r0) * kimi::KIMI_MOE_SHARED_COLS,
                                nullptr, my_rows, st);
                        }
                    } else {
                        kimi::launch_add_routed_shared_residual_f32(prefix_ptr, ws.proj_out, ms_full, nullptr, M, st);
                    }
                }
            }
        }

        if (args.capture_dspark_taps) {
            uint32_t layer_1b = l + 1u;
            for (uint32_t ti = 0u; ti < 5u; ti++) {
                if (layer_1b == args.dspark_tap_layers[ti]) {
                    if (seq_sp) {
                        tmr.record(prof ? prof->ms_comm : dummy_ms, [&]() {
                            comm_sp_ag_bf16(prefix_ptr, nullptr, nullptr,
                                            ws.taps[ti], nullptr, nullptr, M, KIMI_HIDDEN, st);
                        });
                    } else {
                        if (cudaMemcpyAsync(ws.taps[ti], prefix_ptr, uint64_t(M) * KIMI_HIDDEN * 2ull,
                                            cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
                            return fail_cuda("dspark_tap_copy", l);
                        }
                    }
                }
            }
        }
    }

    if (args.out_bank_cnt) *args.out_bank_cnt = bank_cnt;
    if (args.out_final_hidden) {
        if (seq_sp) {
            tmr.record(prof ? prof->ms_comm : dummy_ms, [&]() {
                comm_sp_ag_bf16(ws.bank[bank_cnt], nullptr, nullptr,
                                args.out_final_hidden, nullptr, nullptr, M, KIMI_HIDDEN, st);
            });
        } else {
            if (cudaMemcpyAsync(args.out_final_hidden, ws.bank[bank_cnt],
                                uint64_t(M) * KIMI_HIDDEN * 2ull, cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
                return fail_cuda("out_final_hidden", args.num_layers);
            }
        }
    }

    // Final single-row lm_head on token (M - 1) when requested
    bool copied_next_tok = false;
    uint32_t* h_otok_used = nullptr;
    if (do_head) {
        float*    amax_v = args.argmax_val     ? args.argmax_val     : ws.d_fb_amax_val;
        uint32_t* amax_i = args.argmax_id      ? args.argmax_id      : ws.d_fb_amax_id;
        uint32_t* d_otok = args.d_out_token    ? args.d_out_token    : ws.d_fb_out_tok;
        uint32_t* h_otok = args.h_pinned_token ? args.h_pinned_token : ws.h_fb_out_tok;

        bool head_ok = true;
        tmr.record(prof ? prof->ms_lm_head : dummy_ms, [&]() {
            if (seq_sp) {
                uint32_t last_owner = 0u;
                uint32_t last_local = 0u;
                for (uint32_t r = 0u; r < sp_ranks; r++) {
                    uint32_t rb = kimi_comm_v5_owner_row_begin(r, M, sp_ranks);
                    uint32_t rc = kimi_comm_v5_owner_row_count(r, M, sp_ranks);
                    if (rc > 0u && (M - 1u) >= rb && (M - 1u) < rb + rc) {
                        last_owner = r;
                        last_local = (M - 1u) - rb;
                        break;
                    }
                }
                if (sp_rank == last_owner) {
                    kimi::AttnResPtrs ap_out{};
                    ap_out.num_cands = bank_cnt + 1u;
                    for (uint32_t b = 0u; b < ap_out.num_cands; b++) {
                        ap_out.cands[b] = ws.bank[b] + uint64_t(last_local) * KIMI_HIDDEN;
                    }
                    kimi::launch_attn_res_norm(ap_out, args.out_res_norm, args.out_res_proj, args.final_norm,
                                               sp_bf16_tmp, sp_fp8_tmp, sp_sc_tmp, nullptr, 1u, st);
                }
                comm_sp_bcast_mxfp8_row(sp_fp8_tmp, sp_sc_tmp, ws.norm_fp8, ws.norm_sc,
                                        KIMI_HIDDEN, last_owner, st);
            } else {
                kimi::AttnResPtrs ap_out{};
                ap_out.num_cands = bank_cnt + 1u;
                for (uint32_t b = 0u; b < ap_out.num_cands; b++) {
                    ap_out.cands[b] = ws.bank[b] + uint64_t(M - 1u) * KIMI_HIDDEN;
                }
                kimi::launch_attn_res_norm(ap_out, args.out_res_norm, args.out_res_proj, args.final_norm,
                                           ws.norm_bf16, ws.norm_fp8, ws.norm_sc, nullptr, 1u, st);
            }
            kimi::Fp8Seg lm_seg = {args.w_lm_head, args.s_lm_head, args.logits_local, args.vocab_count};
            kimi::launch_mxfp8_gemv_multi(ws.norm_fp8, ws.norm_sc, &lm_seg, 1u, KIMI_HIDDEN, nullptr, 1u, nullptr, st);
            if (cudaGetLastError() != cudaSuccess) { head_ok = false; return; }
            if (!args.emit_logits_only) {
                kimi::launch_vocab_local_argmax(args.logits_local, args.vocab_offset, args.vocab_count,
                                                amax_v, amax_i, nullptr, 1u, st);
                if (rdma) {
                    kimi::launch_comm_v5_argmax_allgather(*args.comm_mem, amax_v, amax_i,
                                                          nullptr, 1u, d_otok, COMM_V5_SLOT_ARGMAX_AG, st);
                } else {
                    if (cudaMemcpyAsync(d_otok, amax_i, sizeof(uint32_t), cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
                        head_ok = false;
                        return;
                    }
                }
                if (cudaGetLastError() != cudaSuccess) { head_ok = false; return; }
            }
        });
        if (!head_ok) return fail_cuda("lm_head", args.num_layers);

        if (!args.emit_logits_only && out_next_token) {
            if (cudaMemcpyAsync(h_otok, d_otok, sizeof(uint32_t), cudaMemcpyDeviceToHost, st) != cudaSuccess) {
                return fail_cuda("head_d2h", args.num_layers);
            }
            copied_next_tok = true;
            h_otok_used = h_otok;
        }
    }

    tmr.mark_end();

    if (cudaStreamSynchronize(st) != cudaSuccess) {
        return fail_cuda(do_head ? "sync_head" : "sync_end", args.num_layers);
    }

    if (args.comm) {
        if (kimi_comm_v5_get_error(args.comm) != COMM_V5_OK) return KIMI_FAST_ERR_RDMA;
    } else if (rdma && args.comm_mem && args.comm_mem->ctl) {
        if (__atomic_load_n(&args.comm_mem->ctl->first_err, __ATOMIC_ACQUIRE) != 0ull ||
            __atomic_load_n(&args.comm_mem->ctl->err, __ATOMIC_ACQUIRE) != 0ull ||
            __atomic_load_n(&args.comm_mem->ctl->gpu_err, __ATOMIC_ACQUIRE) != 0ull) {
            return KIMI_FAST_ERR_RDMA;
        }
    }

    const double total_prof_ms = tmr.collect_all_ms();

    if (print_env_prof) {
        std::fprintf(stderr,
            "[prefill_v7 profile M=%u kv=%u] total=%.1f ms | emb=%.1f ares=%.1f kda_g=%.1f kda=%.1f "
            "mla_g=%.1f dsa=%.1f mla=%.1f o=%.1f dfn=%.1f rtr=%.1f dn=%.1f moe=%.1f sh=%.1f up=%.1f comm=%.1f lm=%.1f\n",
            M, total_kv_len, total_prof_ms,
            env_prof.ms_embed, env_prof.ms_attn_res, env_prof.ms_kda_gemms, env_prof.ms_kda_core,
            env_prof.ms_mla_gemms + env_prof.ms_mla_kv, env_prof.ms_dsa_tc, env_prof.ms_mla_flash,
            env_prof.ms_oproj, env_prof.ms_dense_ffn, env_prof.ms_router, env_prof.ms_down_proj,
            env_prof.ms_moe_k1p5, env_prof.ms_shared_k2, env_prof.ms_up_proj, env_prof.ms_comm,
            env_prof.ms_lm_head);
        std::fflush(stderr);
    }

    // Publish committed_kv_len and *out_next_token ONLY AFTER GPU & comm have fully succeeded!
    if (!sharded_mla) {
        for (uint32_t m = 0u; m < total_mla_layers; m++) {
            args.ctx_pools[m].committed_kv_len = total_kv_len;
            if (args.dsa_bounds_dirty) args.dsa_bounds_dirty[m] = true;
        }
    }
    if (copied_next_tok && out_next_token && h_otok_used) {
        *out_next_token = h_otok_used[0];
    }
    return KIMI_FAST_OK;
}

}  // namespace kimi_prefill_v7
