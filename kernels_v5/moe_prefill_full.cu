// moe_prefill_full.cu — Complete Reused-WHT + Dual-OB + Active-Token Scatter bm=64 MoE Prefill
#include "moe_prefill_full.cuh"
#include "../include/kimi_ptx.cuh"
#include "../include/kimi_moe_layout.cuh"

namespace kimi_v5 {

static constexpr uint32_t OFF_GATE_CODES = 0u;
static constexpr uint32_t OFF_UP_CODES   = KIMI_EXPERT_CODES_BYTES;
static constexpr uint32_t OFF_DOWN_CODES = 2u * KIMI_EXPERT_CODES_BYTES;
static constexpr uint32_t OFF_SCALES_F16 = 3u * KIMI_EXPERT_CODES_BYTES;

// Signed per-column tables of the full layout (gate_sv / up_sv / down_su offsets: kimi::MoeBlobLayout).
static constexpr uint32_t SC_GATE_SU = 0u;
static constexpr uint32_t SC_UP_SU   = 3584u + 512u;
static constexpr uint32_t SC_DOWN_SV = 3584u + 512u + 3584u + 512u + 512u;

size_t MoePrefillScratch::total_bytes() {
    size_t meta = size_t(MOE_PF_MAX_PAIRS) * (sizeof(uint32_t) * 2 + sizeof(float))
                + size_t(MOE_PF_MAX_TILES) * sizeof(MoePrefillTile)
                + size_t(MOE_PF_MAX_M) * sizeof(uint32_t)
                + 2u * sizeof(uint32_t);
    size_t xpre = size_t(MOE_PF_BATCH_TILES) * 28ull * 4096ull * sizeof(uint32_t);
    size_t gate = size_t(MOE_PF_BATCH_TILES) * 64ull * KIMI_FFN_TP6 * sizeof(float);
    size_t dnb  = size_t(MOE_PF_BATCH_TILES) * 4ull * 4096ull * sizeof(uint32_t);
    size_t tout = size_t(MOE_PF_BATCH_TILES) * 64ull * KIMI_ROUTED_HIDDEN * sizeof(float);
    return meta + 2ull * xpre + gate + dnb + tout;
}

bool MoePrefillScratch::alloc() {
    free();
    size_t xpre_n = size_t(MOE_PF_BATCH_TILES) * 28ull * 4096ull;
    size_t gate_n = size_t(MOE_PF_BATCH_TILES) * 64ull * KIMI_FFN_TP6;
    size_t dnb_n  = size_t(MOE_PF_BATCH_TILES) * 4ull * 4096ull;
    size_t tout_n = size_t(MOE_PF_BATCH_TILES) * 64ull * KIMI_ROUTED_HIDDEN;

    if (cudaMalloc(&sorted_tok,    MOE_PF_MAX_PAIRS * sizeof(uint32_t)) != cudaSuccess) { free(); return false; }
    if (cudaMalloc(&sorted_gate,   MOE_PF_MAX_PAIRS * sizeof(float))    != cudaSuccess) { free(); return false; }
    if (cudaMalloc(&pair_loc,      MOE_PF_MAX_PAIRS * sizeof(uint32_t)) != cudaSuccess) { free(); return false; }
    if (cudaMalloc(&tiles,         MOE_PF_MAX_TILES * sizeof(MoePrefillTile)) != cudaSuccess) { free(); return false; }
    if (cudaMalloc(&d_num_tiles,   sizeof(uint32_t)) != cudaSuccess) { free(); return false; }
    if (cudaMalloc(&batch_toks,    MOE_PF_MAX_M * sizeof(uint32_t)) != cudaSuccess) { free(); return false; }
    if (cudaMalloc(&d_n_active,    sizeof(uint32_t)) != cudaSuccess) { free(); return false; }
    if (cudaMalloc(&xpre_gate,     xpre_n * sizeof(uint32_t)) != cudaSuccess) { free(); return false; }
    if (cudaMalloc(&xpre_up,       xpre_n * sizeof(uint32_t)) != cudaSuccess) { free(); return false; }
    if (cudaMalloc(&gate_raw,      gate_n * sizeof(float))    != cudaSuccess) { free(); return false; }
    if (cudaMalloc(&down_pre_btab, dnb_n  * sizeof(uint32_t)) != cudaSuccess) { free(); return false; }
    if (cudaMalloc(&tile_out,      tout_n * sizeof(float))    != cudaSuccess) { free(); return false; }
    return true;
}

void MoePrefillScratch::free() {
    if (sorted_tok)    { cudaFree(sorted_tok);    sorted_tok = nullptr; }
    if (sorted_gate)   { cudaFree(sorted_gate);   sorted_gate = nullptr; }
    if (pair_loc)      { cudaFree(pair_loc);      pair_loc = nullptr; }
    if (tiles)         { cudaFree(tiles);         tiles = nullptr; }
    if (d_num_tiles)   { cudaFree(d_num_tiles);   d_num_tiles = nullptr; }
    if (batch_toks)    { cudaFree(batch_toks);    batch_toks = nullptr; }
    if (d_n_active)    { cudaFree(d_n_active);    d_n_active = nullptr; }
    if (xpre_gate)     { cudaFree(xpre_gate);     xpre_gate = nullptr; }
    if (xpre_up)       { cudaFree(xpre_up);       xpre_up = nullptr; }
    if (gate_raw)      { cudaFree(gate_raw);      gate_raw = nullptr; }
    if (down_pre_btab) { cudaFree(down_pre_btab); down_pre_btab = nullptr; }
    if (tile_out)      { cudaFree(tile_out);      tile_out = nullptr; }
}

namespace {

__device__ __forceinline__ void load_k1p5_64tile(const uint8_t* p, uint32_t tid, uint64_t pol, uint4& out) {
    if (tid < 192u) out = kimi::ld_evict_v4(p + uint64_t(tid) * 16u, pol);
}

__device__ __forceinline__ void store_k1p5_64tile(const uint4& v, uint32_t tid, uint32_t* smem) {
    if (tid < 192u) reinterpret_cast<uint4*>(smem)[tid] = v;
}

template <uint32_t NT>
__device__ __forceinline__ void pf_mma_k1p5(
    const uint32_t* wtiles, const uint32_t* btab, uint32_t j, uint32_t lane,
    const kimi::WordMap& wm, float acc[NT][4])
{
    const uint32_t* xb = btab + (lane << 1u);
#pragma unroll
    for (uint32_t u = 0u; u < 8u; u++) {
        uint32_t fa[4];
        kimi::decode_tile_pmul1x_f16<3u>(wtiles + (u * 8u + j) * 12u, wm, fa);
#pragma unroll
        for (uint32_t ti = 0u; ti < NT; ti++) {
            uint2 b2 = *reinterpret_cast<const uint2*>(xb + ti * 512u + u * 64u);
            uint32_t fb[2] = {b2.x, b2.y};
            kimi::mma_m16n8k16_f16(acc[ti], fa, fb);
        }
    }
}

__device__ __forceinline__ void pf_mma_k1p5_dispatch(
    uint32_t ati, const uint32_t* wtiles, const uint32_t* btab, uint32_t j, uint32_t lane,
    const kimi::WordMap& wm, float acc[8][4])
{
    switch (ati) {
        case 1u: pf_mma_k1p5<1u>(wtiles, btab, j, lane, wm, acc); break;
        case 2u: pf_mma_k1p5<2u>(wtiles, btab, j, lane, wm, acc); break;
        case 3u: pf_mma_k1p5<3u>(wtiles, btab, j, lane, wm, acc); break;
        case 4u: pf_mma_k1p5<4u>(wtiles, btab, j, lane, wm, acc); break;
        case 5u: pf_mma_k1p5<5u>(wtiles, btab, j, lane, wm, acc); break;
        case 6u: pf_mma_k1p5<6u>(wtiles, btab, j, lane, wm, acc); break;
        case 7u: pf_mma_k1p5<7u>(wtiles, btab, j, lane, wm, acc); break;
        default: pf_mma_k1p5<8u>(wtiles, btab, j, lane, wm, acc); break;
    }
}

// Stage 1: Deterministic 8-Warp Token->Expert Grouping + Hot-Expert Tile Splitting
__global__ __launch_bounds__(256, 1)
void moe_pf_group_tiles_kernel(
    const uint32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_gates,
    uint32_t* __restrict__ sorted_tok,
    float* __restrict__ sorted_gate,
    uint32_t* __restrict__ pair_loc,
    MoePrefillTile* __restrict__ tiles,
    uint32_t* __restrict__ d_num_tiles,
    uint32_t M)
{
    uint32_t tid  = threadIdx.x;
    uint32_t warp = tid >> 5u;
    uint32_t lane = tid & 31u;
    uint32_t total_pairs = M * KIMI_TOP_K;

    __shared__ uint32_t sm_wcnt[8][KIMI_EXPERTS];
    __shared__ uint32_t sm_cnt[KIMI_EXPERTS];
    __shared__ uint32_t sm_off[KIMI_EXPERTS];
    __shared__ uint32_t sm_toff[KIMI_EXPERTS];

    for (uint32_t e = lane; e < KIMI_EXPERTS; e += 32u) sm_wcnt[warp][e] = 0u;
    __syncthreads();

    uint32_t span = (total_pairs + 7u) >> 3u;
    uint32_t lo = min(total_pairs, warp * span);
    uint32_t hi = min(total_pairs, lo + span);
    for (uint32_t p = lo + lane; p < hi; p += 32u) {
        uint32_t e = topk_ids[p];
        if (e < KIMI_EXPERTS) atomicAdd(&sm_wcnt[warp][e], 1u);
    }
    __syncthreads();

    for (uint32_t e = tid; e < KIMI_EXPERTS; e += 256u) {
        uint32_t sum = 0u;
#pragma unroll
        for (uint32_t w = 0u; w < 8u; w++) {
            uint32_t c = sm_wcnt[w][e];
            sm_wcnt[w][e] = sum;
            sum += c;
        }
        sm_cnt[e] = sum;
    }
    __syncthreads();

    if (tid == 0u) {
        uint32_t pair_cur = 0u;
        uint32_t tile_cur = 0u;
        for (uint32_t e = 0u; e < KIMI_EXPERTS; e++) {
            uint32_t c = sm_cnt[e];
            sm_off[e]  = pair_cur;
            sm_toff[e] = tile_cur;
            pair_cur  += c;
            tile_cur  += (c + MOE_PF_BM - 1u) / MOE_PF_BM;
        }
        *d_num_tiles = tile_cur;
    }
    __syncthreads();

    for (uint32_t e = tid; e < KIMI_EXPERTS; e += 256u) {
        uint32_t c = sm_cnt[e];
        if (c > 0u) {
            uint32_t base_off  = sm_off[e];
            uint32_t base_tile = sm_toff[e];
            uint32_t nt = (c + MOE_PF_BM - 1u) / MOE_PF_BM;
            for (uint32_t k = 0u; k < nt; k++) {
                uint32_t sub_off = k * MOE_PF_BM;
                uint32_t nr = min(MOE_PF_BM, c - sub_off);
                tiles[base_tile + k] = MoePrefillTile{ e, base_off + sub_off, nr };
            }
        }
    }

    for (uint32_t e = tid; e < KIMI_EXPERTS; e += 256u) {
        uint32_t off = sm_off[e];
#pragma unroll
        for (uint32_t w = 0u; w < 8u; w++) sm_wcnt[w][e] += off;
    }
    __syncthreads();

    if (lane == 0u) {
        for (uint32_t p = lo; p < hi; p++) {
            uint32_t e = topk_ids[p];
            if (e < KIMI_EXPERTS) {
                uint32_t pos = sm_wcnt[warp][e]++;
                uint32_t local = pos - sm_off[e];
                uint32_t tile_idx  = sm_toff[e] + (local >> 6u);
                uint32_t local_row = local & 63u;
                sorted_tok[pos]  = p >> 4u;
                sorted_gate[pos] = topk_gates[p];
                pair_loc[p]      = (tile_idx << 6u) | local_row;
            } else {
                pair_loc[p] = 0xFFFFFFFFu;
            }
        }
    }
}

// Stage 2: Separate Exact Gate & Up Expert-Scale WHT128 Prep (computed ONCE, reused 4x!)
template <bool COMPACT>
__global__ __launch_bounds__(256, 4)
void moe_pf_prep_gate_up_kernel(
    const __nv_bfloat16* __restrict__ x_latent,
    const uint8_t* __restrict__ moe_blobs,
    const uint32_t* __restrict__ sorted_tok,
    const MoePrefillTile* __restrict__ tiles,
    uint32_t t0,
    uint32_t batch_len,
    uint32_t* __restrict__ xpre_gate,
    uint32_t* __restrict__ xpre_up)
{
    uint32_t kb = blockIdx.x;
    uint32_t bt = blockIdx.y;
    if (bt >= batch_len || kb >= 28u) return;

    uint32_t tid  = threadIdx.x;
    uint32_t j    = tid >> 5u;
    uint32_t lane = tid & 31u;

    __shared__ alignas(16) uint32_t sm_bg[512];
    __shared__ alignas(16) uint32_t sm_bu[512];

    MoePrefillTile td = tiles[t0 + bt];
    uint32_t nr  = td.nr;
    uint32_t ati = (nr + 7u) >> 3u;
    uint32_t col = (kb << 7u) + (lane << 2u);

    const uint8_t* blob = moe_blobs + uint64_t(td.expert_id) * kimi::MoeBlobLayout<COMPACT>::STRIDE;
    const __half* sc    = reinterpret_cast<const __half*>(blob + OFF_SCALES_F16);
    uint2 gsu2, usu2;
    if constexpr (COMPACT) {
        kimi::moe_cs_su4_pair(moe_blobs, sc, col, gsu2, usu2);
    } else {
        gsu2 = *reinterpret_cast<const uint2*>(sc + SC_GATE_SU + col);
        usu2 = *reinterpret_cast<const uint2*>(sc + SC_UP_SU   + col);
    }
    const __half2* gs = reinterpret_cast<const __half2*>(&gsu2);
    const __half2* us = reinterpret_cast<const __half2*>(&usu2);

    float gsc[4] = { __half2float(gs[0].x), __half2float(gs[0].y), __half2float(gs[1].x), __half2float(gs[1].y) };
    float usc[4] = { __half2float(us[0].x), __half2float(us[0].y), __half2float(us[1].x), __half2float(us[1].y) };

    for (uint32_t ti = 0u; ti < ati; ti++) {
        uint32_t r = ti * 8u + j;
        if (r < nr) {
            uint32_t tok = sorted_tok[td.start_off + r];
            uint2 xv = *reinterpret_cast<const uint2*>(x_latent + uint64_t(tok) * KIMI_ROUTED_HIDDEN + col);
            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
            float xf[4] = {
                __bfloat162float(x2[0].x), __bfloat162float(x2[0].y),
                __bfloat162float(x2[1].x), __bfloat162float(x2[1].y)
            };
            float vg[4] = { xf[0] * gsc[0], xf[1] * gsc[1], xf[2] * gsc[2], xf[3] * gsc[3] };
            float vu[4] = { xf[0] * usc[0], xf[1] * usc[1], xf[2] * usc[2], xf[3] * usc[3] };
            kimi::wht128(vg, kimi::INV_SQRT128);
            kimi::wht128(vu, kimi::INV_SQRT128);
            kimi::store_bfrag(sm_bg, j, lane, vg);
            kimi::store_bfrag(sm_bu, j, lane, vu);
        } else {
            float z[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            kimi::store_bfrag(sm_bg, j, lane, z);
            kimi::store_bfrag(sm_bu, j, lane, z);
        }
        __syncthreads();

        if (tid < 128u) {
            uint64_t dst_off = ((uint64_t(bt) * 28u + kb) * 8u + ti) * 512u;
            reinterpret_cast<uint4*>(xpre_gate + dst_off)[tid] = reinterpret_cast<const uint4*>(sm_bg)[tid];
            reinterpret_cast<uint4*>(xpre_up   + dst_off)[tid] = reinterpret_cast<const uint4*>(sm_bu)[tid];
        }
        __syncthreads();
    }
}

// Stage 3A: Complete bm=64 Double-Buffered FC1 Gate + WHT128 * gate_sv
template <bool COMPACT>
__global__ __launch_bounds__(256, 2)
void moe_pf_fc1_gate_kernel(
    const uint32_t* __restrict__ xpre_gate,
    const uint8_t* __restrict__ moe_blobs,
    const MoePrefillTile* __restrict__ tiles,
    uint32_t t0,
    uint32_t batch_len,
    float* __restrict__ gate_raw)
{
    uint32_t c  = blockIdx.x;
    uint32_t bt = blockIdx.y;
    if (bt >= batch_len || c >= 4u) return;

    uint32_t tid  = threadIdx.x;
    uint32_t j    = tid >> 5u;
    uint32_t lane = tid & 31u;

    MoePrefillTile td = tiles[t0 + bt];
    uint32_t nr  = td.nr;
    uint32_t ati = (nr + 7u) >> 3u;

    __shared__ alignas(16) uint32_t sm_btab[2][4096];
    __shared__ alignas(16) uint32_t sm_wt[2][768];
    __shared__ alignas(16) float    sm_out[8][128];

    const uint8_t* blob   = moe_blobs + uint64_t(td.expert_id) * kimi::MoeBlobLayout<COMPACT>::STRIDE;
    const uint8_t* wbase  = blob + OFF_GATE_CODES + uint64_t(c) * 28u * 3072u;
    const __half*  gsv_p  = reinterpret_cast<const __half*>(blob + OFF_SCALES_F16) + kimi::MoeBlobLayout<COMPACT>::GATE_SV;
    const uint32_t* xbase = xpre_gate + uint64_t(bt) * 28u * 4096u;

    uint64_t pol = kimi::l2_evict_first_policy();
    kimi::WordMap wm = kimi::map_word_pair<3u>(lane);

    float acc[8][4];
#pragma unroll
    for (uint32_t ti = 0u; ti < 8u; ti++)
        acc[ti][0] = acc[ti][1] = acc[ti][2] = acc[ti][3] = 0.0f;

    uint32_t n_v4_b = ati * 128u;
    auto cp_btab = [&](uint32_t st, uint32_t kb) {
        const uint32_t* src = xbase + uint64_t(kb) * 4096u;
        for (uint32_t i = tid; i < n_v4_b; i += 256u) {
            kimi::cp_async16(sm_btab[st] + (i << 2u), src + (i << 2u));
        }
        kimi::cp_async_commit();
    };

    cp_btab(0u, 0u);
    uint4 rw;
    load_k1p5_64tile(wbase, tid, pol, rw);
    store_k1p5_64tile(rw, tid, sm_wt[0]);
    kimi::cp_async_wait<0>();
    __syncthreads();

    for (uint32_t kb = 0u; kb < 28u; kb++) {
        uint32_t cur = kb & 1u;
        uint32_t nxt = cur ^ 1u;
        if (kb + 1u < 28u) {
            cp_btab(nxt, kb + 1u);
            load_k1p5_64tile(wbase + uint64_t(kb + 1u) * 3072u, tid, pol, rw);
        }
        pf_mma_k1p5_dispatch(ati, sm_wt[cur], sm_btab[cur], j, lane, wm, acc);
        if (kb + 1u < 28u) {
            store_k1p5_64tile(rw, tid, sm_wt[nxt]);
            kimi::cp_async_wait<0>();
            __syncthreads();
        }
    }

    uint32_t base = (c << 7u) + (lane << 2u);
    uint2 gsv2 = *reinterpret_cast<const uint2*>(gsv_p + base);
    const __half2* gsv = reinterpret_cast<const __half2*>(&gsv2);
    float sc[4] = { __half2float(gsv[0].x), __half2float(gsv[0].y), __half2float(gsv[1].x), __half2float(gsv[1].y) };

    uint32_t col_o = (j << 4u) + (lane >> 2u);
    uint32_t r2    = (lane & 3u) << 1u;

#pragma unroll
    for (uint32_t ti = 0u; ti < 8u; ti++) {
        if (ti >= ati) break;
        __syncthreads();
        sm_out[r2][col_o]           = acc[ti][0] * kimi::MUL1_SCALE;
        sm_out[r2][col_o + 8u]      = acc[ti][2] * kimi::MUL1_SCALE;
        sm_out[r2 + 1u][col_o]      = acc[ti][1] * kimi::MUL1_SCALE;
        sm_out[r2 + 1u][col_o + 8u] = acc[ti][3] * kimi::MUL1_SCALE;
        __syncthreads();

        uint32_t r = ti * 8u + j;
        if (r < nr) {
            float4 gf = *reinterpret_cast<const float4*>(&sm_out[j][lane << 2u]);
            float gv[4] = { gf.x, gf.y, gf.z, gf.w };
            kimi::wht128(gv, kimi::INV_SQRT128);
            float* dst = gate_raw + (uint64_t(bt) * 64u + r) * KIMI_FFN_TP6 + base;
            *reinterpret_cast<float4*>(dst) = make_float4(gv[0] * sc[0], gv[1] * sc[1], gv[2] * sc[2], gv[3] * sc[3]);
        }
    }
}

// Stage 3B: Complete bm=64 Double-Buffered FC1 Up + Fused WHT + SiTU + down_su + WHT -> down_pre_btab
template <bool COMPACT>
__global__ __launch_bounds__(256, 2)
void moe_pf_fc1_up_situ_kernel(
    const uint32_t* __restrict__ xpre_up,
    const float* __restrict__ gate_raw,
    const uint8_t* __restrict__ moe_blobs,
    const MoePrefillTile* __restrict__ tiles,
    uint32_t t0,
    uint32_t batch_len,
    uint32_t* __restrict__ down_pre_btab)
{
    uint32_t c  = blockIdx.x;
    uint32_t bt = blockIdx.y;
    if (bt >= batch_len || c >= 4u) return;

    uint32_t tid  = threadIdx.x;
    uint32_t j    = tid >> 5u;
    uint32_t lane = tid & 31u;

    MoePrefillTile td = tiles[t0 + bt];
    uint32_t nr  = td.nr;
    uint32_t ati = (nr + 7u) >> 3u;

    __shared__ alignas(16) uint32_t sm_btab[2][4096];
    __shared__ alignas(16) uint32_t sm_wt[2][768];
    __shared__ alignas(16) float    sm_out[8][128];

    const uint8_t* blob   = moe_blobs + uint64_t(td.expert_id) * kimi::MoeBlobLayout<COMPACT>::STRIDE;
    const uint8_t* wbase  = blob + OFF_UP_CODES + uint64_t(c) * 28u * 3072u;
    const __half*  sc     = reinterpret_cast<const __half*>(blob + OFF_SCALES_F16);
    const uint32_t* xbase = xpre_up + uint64_t(bt) * 28u * 4096u;

    uint64_t pol = kimi::l2_evict_first_policy();
    kimi::WordMap wm = kimi::map_word_pair<3u>(lane);

    float acc[8][4];
#pragma unroll
    for (uint32_t ti = 0u; ti < 8u; ti++)
        acc[ti][0] = acc[ti][1] = acc[ti][2] = acc[ti][3] = 0.0f;

    uint32_t n_v4_b = ati * 128u;
    auto cp_btab = [&](uint32_t st, uint32_t kb) {
        const uint32_t* src = xbase + uint64_t(kb) * 4096u;
        for (uint32_t i = tid; i < n_v4_b; i += 256u) {
            kimi::cp_async16(sm_btab[st] + (i << 2u), src + (i << 2u));
        }
        kimi::cp_async_commit();
    };

    cp_btab(0u, 0u);
    uint4 rw;
    load_k1p5_64tile(wbase, tid, pol, rw);
    store_k1p5_64tile(rw, tid, sm_wt[0]);
    kimi::cp_async_wait<0>();
    __syncthreads();

    for (uint32_t kb = 0u; kb < 28u; kb++) {
        uint32_t cur = kb & 1u;
        uint32_t nxt = cur ^ 1u;
        if (kb + 1u < 28u) {
            cp_btab(nxt, kb + 1u);
            load_k1p5_64tile(wbase + uint64_t(kb + 1u) * 3072u, tid, pol, rw);
        }
        pf_mma_k1p5_dispatch(ati, sm_wt[cur], sm_btab[cur], j, lane, wm, acc);
        if (kb + 1u < 28u) {
            store_k1p5_64tile(rw, tid, sm_wt[nxt]);
            kimi::cp_async_wait<0>();
            __syncthreads();
        }
    }

    uint32_t base = (c << 7u) + (lane << 2u);
    uint2 usv2 = *reinterpret_cast<const uint2*>(sc + kimi::MoeBlobLayout<COMPACT>::UP_SV   + base);
    uint2 dsu2 = *reinterpret_cast<const uint2*>(sc + kimi::MoeBlobLayout<COMPACT>::DOWN_SU + base);
    const __half2* usv = reinterpret_cast<const __half2*>(&usv2);
    const __half2* dsu = reinterpret_cast<const __half2*>(&dsu2);
    float u_sc[4] = { __half2float(usv[0].x), __half2float(usv[0].y), __half2float(usv[1].x), __half2float(usv[1].y) };
    float d_sc[4] = { __half2float(dsu[0].x), __half2float(dsu[0].y), __half2float(dsu[1].x), __half2float(dsu[1].y) };

    uint32_t col_o = (j << 4u) + (lane >> 2u);
    uint32_t r2    = (lane & 3u) << 1u;
    uint32_t* sm_db = sm_btab[0];

#pragma unroll
    for (uint32_t ti = 0u; ti < 8u; ti++) {
        if (ti >= ati) break;
        __syncthreads();
        sm_out[r2][col_o]           = acc[ti][0] * kimi::MUL1_SCALE;
        sm_out[r2][col_o + 8u]      = acc[ti][2] * kimi::MUL1_SCALE;
        sm_out[r2 + 1u][col_o]      = acc[ti][1] * kimi::MUL1_SCALE;
        sm_out[r2 + 1u][col_o + 8u] = acc[ti][3] * kimi::MUL1_SCALE;
        __syncthreads();

        uint32_t r = ti * 8u + j;
        if (r < nr) {
            float4 uf = *reinterpret_cast<const float4*>(&sm_out[j][lane << 2u]);
            float uv[4] = { uf.x, uf.y, uf.z, uf.w };
            kimi::wht128(uv, kimi::INV_SQRT128);
            float4 gf = *reinterpret_cast<const float4*>(gate_raw + (uint64_t(bt) * 64u + r) * KIMI_FFN_TP6 + base);
            float gv[4] = { gf.x, gf.y, gf.z, gf.w };

            float dv[4];
#pragma unroll
            for (int k = 0; k < 4; k++) {
                float u = uv[k] * u_sc[k];
                dv[k] = kimi::situ_join_f32(gv[k], u, KIMI_SITU_BETA, KIMI_SITU_LIN_BETA) * d_sc[k];
            }
            kimi::wht128(dv, kimi::INV_SQRT128);
            kimi::store_bfrag(sm_db, j, lane, dv);
        } else {
            float z[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            kimi::store_bfrag(sm_db, j, lane, z);
        }
        __syncthreads();

        if (tid < 128u) {
            uint64_t dst_off = ((uint64_t(bt) * 4u + c) * 8u + ti) * 512u;
            reinterpret_cast<uint4*>(down_pre_btab + dst_off)[tid] = reinterpret_cast<const uint4*>(sm_db)[tid];
        }
    }
}

// Stage 4: Complete bm=64 Double-Buffered Down GEMM -> tile_out (112 regs, 2 CTAs/SM!)
template <bool COMPACT>
__global__ __launch_bounds__(256, 2)
void moe_pf_down_kernel(
    const uint32_t* __restrict__ down_pre_btab,
    const uint8_t* __restrict__ moe_blobs,
    const float* __restrict__ sorted_gate,
    const MoePrefillTile* __restrict__ tiles,
    uint32_t t0,
    uint32_t batch_len,
    float* __restrict__ tile_out)
{
    uint32_t ob = blockIdx.x;  // 0..27
    uint32_t bt = blockIdx.y;  // 0..batch_len-1
    if (bt >= batch_len || ob >= 28u) return;

    uint32_t tid  = threadIdx.x;
    uint32_t j    = tid >> 5u;
    uint32_t lane = tid & 31u;

    MoePrefillTile td = tiles[t0 + bt];
    uint32_t nr  = td.nr;
    uint32_t ati = (nr + 7u) >> 3u;

    __shared__ alignas(16) uint32_t sm_btab[2][4096];
    __shared__ alignas(16) uint32_t sm_wt[2][768];
    __shared__ alignas(16) float    sm_out[8][128];

    const uint8_t* blob   = moe_blobs + uint64_t(td.expert_id) * kimi::MoeBlobLayout<COMPACT>::STRIDE;
    const uint8_t* wbase  = blob + OFF_DOWN_CODES + uint64_t(ob) * 4u * 3072u;
    const __half*  dsv_p  = kimi::moe_full_scale_ptr<COMPACT>(reinterpret_cast<const __half*>(blob + OFF_SCALES_F16),
                                                              SC_DOWN_SV);
    const uint32_t* xbase = down_pre_btab + uint64_t(bt) * 4u * 4096u;

    uint64_t pol = kimi::l2_evict_first_policy();
    kimi::WordMap wm = kimi::map_word_pair<3u>(lane);

    float acc[8][4];
#pragma unroll
    for (uint32_t ti = 0u; ti < 8u; ti++)
        acc[ti][0] = acc[ti][1] = acc[ti][2] = acc[ti][3] = 0.0f;

    uint32_t n_v4_b = ati * 128u;
    auto cp_btab = [&](uint32_t st, uint32_t kb) {
        const uint32_t* src = xbase + uint64_t(kb) * 4096u;
        for (uint32_t i = tid; i < n_v4_b; i += 256u) {
            kimi::cp_async16(sm_btab[st] + (i << 2u), src + (i << 2u));
        }
        kimi::cp_async_commit();
    };

    cp_btab(0u, 0u);
    uint4 rw;
    load_k1p5_64tile(wbase, tid, pol, rw);
    store_k1p5_64tile(rw, tid, sm_wt[0]);
    kimi::cp_async_wait<0>();
    __syncthreads();

    for (uint32_t kb = 0u; kb < 4u; kb++) {
        uint32_t cur = kb & 1u;
        uint32_t nxt = cur ^ 1u;
        if (kb + 1u < 4u) {
            cp_btab(nxt, kb + 1u);
            load_k1p5_64tile(wbase + uint64_t(kb + 1u) * 3072u, tid, pol, rw);
        }
        pf_mma_k1p5_dispatch(ati, sm_wt[cur], sm_btab[cur], j, lane, wm, acc);
        if (kb + 1u < 4u) {
            store_k1p5_64tile(rw, tid, sm_wt[nxt]);
            kimi::cp_async_wait<0>();
            __syncthreads();
        }
    }

    uint32_t base = (ob << 7u) + (lane << 2u);
    uint2 dsv2;
    if constexpr (COMPACT) {
        dsv2 = kimi::moe_cs_scale4(moe_blobs, reinterpret_cast<const __half*>(blob + OFF_SCALES_F16),
                                     kimi::MOE_CS_DOWN_SV, base);
    } else {
        dsv2 = *reinterpret_cast<const uint2*>(dsv_p + base);
    }
    const __half2* dsv = reinterpret_cast<const __half2*>(&dsv2);
    float sc[4] = { __half2float(dsv[0].x), __half2float(dsv[0].y), __half2float(dsv[1].x), __half2float(dsv[1].y) };

    uint32_t col_o = (j << 4u) + (lane >> 2u);
    uint32_t r2    = (lane & 3u) << 1u;

#pragma unroll
    for (uint32_t ti = 0u; ti < 8u; ti++) {
        if (ti >= ati) break;
        __syncthreads();
        sm_out[r2][col_o]           = acc[ti][0] * kimi::MUL1_SCALE;
        sm_out[r2][col_o + 8u]      = acc[ti][2] * kimi::MUL1_SCALE;
        sm_out[r2 + 1u][col_o]      = acc[ti][1] * kimi::MUL1_SCALE;
        sm_out[r2 + 1u][col_o + 8u] = acc[ti][3] * kimi::MUL1_SCALE;
        __syncthreads();

        uint32_t r = ti * 8u + j;
        if (r < nr) {
            float4 df = *reinterpret_cast<const float4*>(&sm_out[j][lane << 2u]);
            float dv[4] = { df.x, df.y, df.z, df.w };
            kimi::wht128(dv, kimi::INV_SQRT128);
            float g = sorted_gate[td.start_off + r];
            float* dst = tile_out + (uint64_t(bt) * 64u + r) * KIMI_ROUTED_HIDDEN + base;
            *reinterpret_cast<float4*>(dst) = make_float4(
                dv[0] * sc[0] * g, dv[1] * sc[1] * g, dv[2] * sc[2] * g, dv[3] * sc[3] * g);
        }
    }
}

// Stage 5A: Active-Token Bitmask Compaction for Current Batch [t0, t0 + batch_len)
__global__ __launch_bounds__(256, 1)
void moe_pf_batch_active_toks_kernel(
    const uint32_t* __restrict__ sorted_tok,
    const MoePrefillTile* __restrict__ tiles,
    uint32_t t0,
    uint32_t batch_len,
    uint32_t M,
    uint32_t* __restrict__ batch_toks,
    uint32_t* __restrict__ d_n_active)
{
    uint32_t tid = threadIdx.x;
    __shared__ uint32_t sm_mask[MOE_PF_MAX_M / 32u];
    __shared__ uint32_t sm_cnt;

    if (tid < (MOE_PF_MAX_M / 32u)) sm_mask[tid] = 0u;
    if (tid == 0u) sm_cnt = 0u;
    __syncthreads();

    uint32_t p_lo = tiles[t0].start_off;
    MoePrefillTile last = tiles[t0 + batch_len - 1u];
    uint32_t p_hi = last.start_off + last.nr;

    for (uint32_t p = p_lo + tid; p < p_hi; p += 256u) {
        uint32_t tok = sorted_tok[p];
        if (tok < M) atomicOr(&sm_mask[tok >> 5u], 1u << (tok & 31u));
    }
    __syncthreads();

    uint32_t n_words = (M + 31u) >> 5u;
    if (tid < n_words) {
        uint32_t m = sm_mask[tid];
        uint32_t c = __popc(m);
        if (c > 0u) {
            uint32_t base = atomicAdd(&sm_cnt, c);
            uint32_t tok0 = tid << 5u;
            while (m) {
                uint32_t b = __ffs(m) - 1u;
                batch_toks[base++] = tok0 + b;
                m &= (m - 1u);
            }
        }
    }
    __syncthreads();
    if (tid == 0u) *d_n_active = sm_cnt;
}

// Stage 5B: Batch-Invariant Deterministic FP32 Scatter-Reduce (ascending expert_id order!)
__global__ __launch_bounds__(256, 4)
void moe_pf_scatter_deterministic_kernel(
    const float* __restrict__ tile_out,
    const uint32_t* __restrict__ pair_loc,
    const uint32_t* __restrict__ batch_toks,
    const uint32_t* __restrict__ d_n_active,
    float* __restrict__ out_f32,
    uint32_t t0,
    uint32_t t1)
{
    uint32_t aidx = blockIdx.y;
    if (aidx >= *d_n_active) return;

    uint32_t tok  = batch_toks[aidx];
    uint32_t col0 = blockIdx.x * 256u;
    uint32_t tid  = threadIdx.x;

    __shared__ uint32_t sm_hits[KIMI_TOP_K];
    __shared__ uint32_t sm_nh;

    if (tid == 0u) {
        uint32_t nh = 0u;
        const uint32_t* pl = pair_loc + uint64_t(tok) * KIMI_TOP_K;
        for (uint32_t k = 0u; k < KIMI_TOP_K; k++) {
            uint32_t loc = pl[k];
            if (loc != 0xFFFFFFFFu) {
                uint32_t tile_idx = loc >> 6u;
                if (tile_idx >= t0 && tile_idx < t1) {
                    uint32_t key = ((tile_idx - t0) << 6u) | (loc & 63u);
                    uint32_t ins = nh;
                    while (ins > 0u && sm_hits[ins - 1u] > key) {
                        sm_hits[ins] = sm_hits[ins - 1u];
                        ins--;
                    }
                    sm_hits[ins] = key;
                    nh++;
                }
            }
        }
        sm_nh = nh;
    }
    __syncthreads();

    uint32_t nh = sm_nh;
    if (nh == 0u) return;

    uint32_t col = col0 + tid;
    float acc = out_f32[uint64_t(tok) * KIMI_ROUTED_HIDDEN + col];
    for (uint32_t h = 0u; h < nh; h++) {
        uint32_t key = sm_hits[h];
        uint32_t bt  = key >> 6u;
        uint32_t lr  = key & 63u;
        acc += tile_out[(uint64_t(bt) * 64u + lr) * KIMI_ROUTED_HIDDEN + col];
    }
    out_f32[uint64_t(tok) * KIMI_ROUTED_HIDDEN + col] = acc;
}

}  // namespace

template <bool COMPACT>
static bool moe_prefill_full_run(
    const __nv_bfloat16* x_latent,
    const uint32_t* topk_ids,
    const float* topk_gates,
    const uint8_t* moe_blobs,
    float* out_f32,
    uint32_t M,
    MoePrefillScratch& sc,
    cudaStream_t stream,
    uint32_t* out_num_tiles, cudaEvent_t grouped)
{
    if (M == 0u || M > MOE_PF_MAX_M || !x_latent || !topk_ids || !topk_gates || !moe_blobs || !out_f32 ||
        !sc.tiles || !sc.xpre_gate || !sc.xpre_up || !sc.gate_raw || !sc.down_pre_btab ||
        !sc.tile_out || !sc.batch_toks || !sc.d_n_active) {
        return false;
    }

    if (cudaMemsetAsync(out_f32, 0, uint64_t(M) * KIMI_ROUTED_HIDDEN * sizeof(float), stream) != cudaSuccess)
        return false;

    moe_pf_group_tiles_kernel<<<1, 256, 0, stream>>>(
        topk_ids, topk_gates, sc.sorted_tok, sc.sorted_gate, sc.pair_loc, sc.tiles, sc.d_num_tiles, M);
    if (cudaGetLastError() != cudaSuccess) return false;

    if (grouped && cudaEventRecord(grouped, stream) != cudaSuccess) return false;
    uint32_t num_tiles = 0u;
    if (cudaMemcpyAsync(&num_tiles, sc.d_num_tiles, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream) != cudaSuccess)
        return false;
    if (cudaStreamSynchronize(stream) != cudaSuccess) return false;
    if (out_num_tiles) *out_num_tiles = num_tiles;
    if (num_tiles == 0u) return true;
    if (num_tiles > MOE_PF_MAX_TILES) return false;

    for (uint32_t t0 = 0u; t0 < num_tiles; t0 += MOE_PF_BATCH_TILES) {
        uint32_t blen = (t0 + MOE_PF_BATCH_TILES <= num_tiles) ? MOE_PF_BATCH_TILES : (num_tiles - t0);
        uint32_t max_active = (M < blen * MOE_PF_BM) ? M : (blen * MOE_PF_BM);

        moe_pf_prep_gate_up_kernel<COMPACT><<<dim3(28u, blen), 256, 0, stream>>>(
            x_latent, moe_blobs, sc.sorted_tok, sc.tiles, t0, blen, sc.xpre_gate, sc.xpre_up);
        if (cudaGetLastError() != cudaSuccess) return false;

        moe_pf_fc1_gate_kernel<COMPACT><<<dim3(4u, blen), 256, 0, stream>>>(
            sc.xpre_gate, moe_blobs, sc.tiles, t0, blen, sc.gate_raw);
        if (cudaGetLastError() != cudaSuccess) return false;

        moe_pf_fc1_up_situ_kernel<COMPACT><<<dim3(4u, blen), 256, 0, stream>>>(
            sc.xpre_up, sc.gate_raw, moe_blobs, sc.tiles, t0, blen, sc.down_pre_btab);
        if (cudaGetLastError() != cudaSuccess) return false;

        moe_pf_down_kernel<COMPACT><<<dim3(28u, blen), 256, 0, stream>>>(
            sc.down_pre_btab, moe_blobs, sc.sorted_gate, sc.tiles, t0, blen, sc.tile_out);
        if (cudaGetLastError() != cudaSuccess) return false;

        moe_pf_batch_active_toks_kernel<<<1, 256, 0, stream>>>(
            sc.sorted_tok, sc.tiles, t0, blen, M, sc.batch_toks, sc.d_n_active);
        if (cudaGetLastError() != cudaSuccess) return false;

        moe_pf_scatter_deterministic_kernel<<<dim3(14u, max_active), 256, 0, stream>>>(
            sc.tile_out, sc.pair_loc, sc.batch_toks, sc.d_n_active, out_f32, t0, t0 + blen);
        if (cudaGetLastError() != cudaSuccess) return false;
    }
    return true;
}

bool launch_moe_prefill_full(
    const __nv_bfloat16* x_latent,
    const uint32_t* topk_ids,
    const float* topk_gates,
    const uint8_t* moe_blobs,
    float* out_f32,
    uint32_t M,
    MoePrefillScratch& sc,
    cudaStream_t stream,
    uint32_t* out_num_tiles,
    kimi::MoeLayout layout, cudaEvent_t grouped)
{
    if (layout == kimi::MoeLayout::Compact) {
        return moe_prefill_full_run<true>(x_latent, topk_ids, topk_gates, moe_blobs, out_f32, M, sc, stream,
                                          out_num_tiles, grouped);
    }
    return moe_prefill_full_run<false>(x_latent, topk_ids, topk_gates, moe_blobs, out_f32, M, sc, stream,
                                       out_num_tiles, grouped);
}

}  // namespace kimi_v5
