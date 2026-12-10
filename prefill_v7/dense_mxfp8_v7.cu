// dense_mxfp8_v7.cu — Blackwell sm_121a Swizzled 3-Stage cp.async MXFP8 GEMM (Repacked + L1-Direct)
#include "dense_mxfp8_v7.cuh"
#include "../include/kimi_ptx.cuh"
#include "../include/kimi_turbo.cuh"

namespace kimi_v7 {

bool Mxfp8WeightV7::alloc(uint32_t n, uint32_t k) {
    free();
    if (n == 0u || k == 0u || (n & 7u) != 0u || (k & 63u) != 0u) return false;
    N = n;
    K = k;
    size_t w_u2 = (size_t(n) * size_t(k)) >> 3u;
    size_t s_u16 = (size_t(n) * size_t(k)) >> 6u;
    if (cudaMalloc(&d_w, w_u2 * sizeof(uint2)) != cudaSuccess)     { free(); return false; }
    if (cudaMalloc(&d_s, s_u16 * sizeof(uint16_t)) != cudaSuccess) { free(); return false; }
    return true;
}

void Mxfp8WeightV7::free() {
    if (d_w) { cudaFree(d_w); d_w = nullptr; }
    if (d_s) { cudaFree(d_s); d_s = nullptr; }
    N = K = 0u;
}

namespace {

// ============================================================================
// 1. Exact Lossless Zero-SMEM Zero-Barrier Warp-Shuffle Repacker
//    - Grid: (ceil((K/64)/8), ceil(N/128)), 256 threads
//    - Supports ANY N % 8 == 0, K % 64 == 0 in exact N*K / (N*K/32) bytes!
//    - 16B coalesced uint4 loads/stores on W and 16B coalesced scale loads across 8 K=64 steps!
// ============================================================================
__global__ __launch_bounds__(256, 4)
void repack_mxfp8_v7_kernel(
    const uint8_t* __restrict__ w_l1,   // [N/8][K/64][8][64]
    const uint8_t* __restrict__ ws_rm,  // [N][K/32]
    uint2* __restrict__ w_v7,
    uint16_t* __restrict__ ws_v7,
    uint32_t N, uint32_t K)
{
    constexpr uint32_t P_CHUNK = 8u;
    uint32_t p_base = blockIdx.x * P_CHUNK;
    uint32_t n128   = blockIdx.y;
    uint32_t tid    = threadIdx.x;
    uint32_t warp   = tid >> 5u;
    uint32_t lane   = tid & 31u;
    uint32_t P      = K >> 6u;
    uint32_t KB     = K >> 5u;
    uint32_t N8     = N >> 3u;
    uint32_t full_n128 = N >> 7u;
    bool is_tail    = (n128 >= full_n128);
    uint32_t rem_t8 = is_tail ? (N8 & 15u) : 16u;
    uint32_t rem_n  = is_tail ? (N & 127u) : 128u;
    uint32_t p_end  = min(p_base + P_CHUNK, P);

    // 1. Coalesced scale repack into ws_v7[n128][P][rem_n]
    uint16_t* ws_blk = ws_v7 + size_t(n128) * P * 128u;
    const bool s_u4_aligned = ((KB & 15u) == 0u) && ((reinterpret_cast<uintptr_t>(ws_rm) & 15u) == 0u);
    if (tid < rem_n) {
        uint32_t gn = n128 * 128u + tid;
        if (s_u4_aligned && (p_base + P_CHUNK <= P)) {
            uint4 s16 = *reinterpret_cast<const uint4*>(ws_rm + uint64_t(gn) * KB + 2u * p_base);
            uint32_t w0 = s16.x, w1 = s16.y, w2 = s16.z, w3 = s16.w;
            ws_blk[size_t(p_base + 0u) * size_t(rem_n) + tid] = uint16_t(w0 & 0xFFFFu);
            ws_blk[size_t(p_base + 1u) * size_t(rem_n) + tid] = uint16_t(w0 >> 16u);
            ws_blk[size_t(p_base + 2u) * size_t(rem_n) + tid] = uint16_t(w1 & 0xFFFFu);
            ws_blk[size_t(p_base + 3u) * size_t(rem_n) + tid] = uint16_t(w1 >> 16u);
            ws_blk[size_t(p_base + 4u) * size_t(rem_n) + tid] = uint16_t(w2 & 0xFFFFu);
            ws_blk[size_t(p_base + 5u) * size_t(rem_n) + tid] = uint16_t(w2 >> 16u);
            ws_blk[size_t(p_base + 6u) * size_t(rem_n) + tid] = uint16_t(w3 & 0xFFFFu);
            ws_blk[size_t(p_base + 7u) * size_t(rem_n) + tid] = uint16_t(w3 >> 16u);
        } else {
            for (uint32_t p = p_base; p < p_end; p++) {
                uint8_t s0 = ws_rm[uint64_t(gn) * KB + 2u * p];
                uint8_t s1 = ws_rm[uint64_t(gn) * KB + 2u * p + 1u];
                ws_blk[size_t(p) * size_t(rem_n) + tid] = uint16_t(s0) | (uint16_t(s1) << 8u);
            }
        }
    }

    // 2. Weight permute into w_v7[n128][P][rem_t8][2][32] uint2 via warp shuffles (0 SMEM, 0 barriers)
    uint2* w_blk = w_v7 + size_t(n128) * P * 1024u;
    uint32_t t8_stride_elems = rem_t8 * 64u;
    uint64_t src_t8_stride   = uint64_t(K) * 8u;
    uint32_t g   = lane >> 2u;  // 0..7
    uint32_t seg = lane & 3u;   // 0..3

    for (uint32_t p = p_base; p < p_end; p++) {
        uint2* dst_p = w_blk + size_t(p) * t8_stride_elems;
#pragma unroll
        for (uint32_t pass = 0u; pass < 2u; pass++) {
            uint32_t t8 = warp + pass * 8u;
            if (t8 < rem_t8) {
                uint4 raw = *reinterpret_cast<const uint4*>(
                    w_l1 + uint64_t(n128 * 16u + t8) * src_t8_stride + uint64_t(p) * 512u + uint64_t(lane) * 16u);
                uint32_t src_k0 = (g << 2u) | (seg & 1u);
                uint32_t src_k1 = (g << 2u) | (2u + (seg & 1u));
                uint32_t x0 = __shfl_sync(0xFFFFFFFFu, raw.x, src_k0);
                uint32_t y0 = __shfl_sync(0xFFFFFFFFu, raw.y, src_k0);
                uint32_t z0 = __shfl_sync(0xFFFFFFFFu, raw.z, src_k0);
                uint32_t w0 = __shfl_sync(0xFFFFFFFFu, raw.w, src_k0);
                uint32_t x1 = __shfl_sync(0xFFFFFFFFu, raw.x, src_k1);
                uint32_t y1 = __shfl_sync(0xFFFFFFFFu, raw.y, src_k1);
                uint32_t z1 = __shfl_sync(0xFFFFFFFFu, raw.z, src_k1);
                uint32_t w1 = __shfl_sync(0xFFFFFFFFu, raw.w, src_k1);
                uint32_t kb0_0 = (seg < 2u) ? x0 : z0;
                uint32_t kb0_1 = (seg < 2u) ? y0 : w0;
                uint32_t kb1_0 = (seg < 2u) ? x1 : z1;
                uint32_t kb1_1 = (seg < 2u) ? y1 : w1;

                uint32_t partner = lane ^ 1u;
                uint32_t o0 = __shfl_sync(0xFFFFFFFFu, kb0_0, partner);
                uint32_t o1 = __shfl_sync(0xFFFFFFFFu, kb0_1, partner);
                uint32_t q0 = __shfl_sync(0xFFFFFFFFu, kb1_0, partner);
                uint32_t q1 = __shfl_sync(0xFFFFFFFFu, kb1_1, partner);
                if ((lane & 1u) == 0u) {
                    uint4* d_u4 = reinterpret_cast<uint4*>(dst_p + t8 * 64u);
                    d_u4[lane >> 1u]         = make_uint4(kb0_0, kb0_1, o0, o1);
                    d_u4[16u + (lane >> 1u)] = make_uint4(kb1_0, kb1_1, q0, q1);
                }
            }
        }
    }
}

// ============================================================================
// 2. Swizzled Repacked 128x256 3-Stage cp.async MXFP8 Prefill GEMM (tail-safe N % 8 == 0)
// ============================================================================
struct alignas(16) Smem128x256 {
    uint8_t  a[3][128][64];     // 24,576 B (XOR-swizzled seg ^ (r & 3))
    uint2    b[3][32][2][32];   // 49,152 B ([stage][tile8 0..31][kb 0..1][lane 0..31] -> 0 bank conflicts!)
    uint16_t sa[128][16];       //  4,096 B (16 K=64 steps coalesced uint4)
    uint16_t sb[3][256];        //  1,536 B (s_kb0 | s_kb1<<8)
};  // Total = 79,360 B <= 101,376 B!

struct QkvgSplitPtrs {
    __nv_bfloat16* p0;
    __nv_bfloat16* p1;
    __nv_bfloat16* p2;
    __nv_bfloat16* p3;
};

template <bool SPLIT_QKVG>
__global__ __launch_bounds__(256, 1)
void dense_mxfp8_128x256_3stage_kernel(
    const uint8_t* __restrict__ xq,     // [M, K]
    const uint8_t* __restrict__ xs,     // [M, K/32]
    const uint2* __restrict__ w_v7,     // packed w_v7
    const uint16_t* __restrict__ ws_v7, // packed ws_v7
    __nv_bfloat16* __restrict__ out,    // [M, N]
    QkvgSplitPtrs qkvg_out,
    uint32_t M, uint32_t N, uint32_t K,
    uint32_t grid_m, uint32_t grid_n)
{
    constexpr uint32_t GROUP_M = 8u;
    uint32_t bid = blockIdx.x;
    uint32_t group_tiles = GROUP_M * grid_n;
    uint32_t group_id = bid / group_tiles;
    uint32_t first_m  = group_id * GROUP_M;
    uint32_t g_m      = min(GROUP_M, grid_m - first_m);
    uint32_t in_grp   = bid - group_id * group_tiles;
    uint32_t tm       = first_m + (in_grp % g_m);
    uint32_t tn       = in_grp / g_m;
    if (tm >= grid_m || tn >= grid_n) return;

    extern __shared__ uint8_t smem_raw[];
    Smem128x256& sm = *reinterpret_cast<Smem128x256*>(smem_raw);

    uint32_t tid  = threadIdx.x;
    uint32_t warp = tid >> 5u;
    uint32_t lane = tid & 31u;
    uint32_t wy   = warp >> 2u;  // 0..1 (M: 64 rows/warp)
    uint32_t wx   = warp & 3u;   // 0..3 (N: 64 cols/warp)
    uint32_t g    = lane >> 2u;  // 0..7
    uint32_t t    = lane & 3u;   // 0..3
    bool odd      = (lane & 1u) != 0u;

    uint32_t m_cta  = tm * 128u;
    uint32_t n_cta  = tn * 256u;
    uint32_t m0     = m_cta + wy * 64u;
    uint32_t n0     = n_cta + wx * 64u;
    uint32_t n128_0 = tn * 2u;
    uint32_t n128_1 = n128_0 + 1u;

    uint32_t P  = K >> 6u;
    uint32_t KB = K >> 5u;

    uint32_t full_n128 = N >> 7u;
    uint32_t tail_t8   = (N >> 3u) & 15u;
    uint32_t tail_n    = N & 127u;
    auto n128_info = [&](uint32_t idx128, uint32_t& r_u4, uint32_t& r_n, bool& valid, bool& full) {
        if (idx128 < full_n128) {
            valid = true; full = true; r_u4 = 512u; r_n = 128u;
        } else if (idx128 == full_n128 && tail_t8 > 0u) {
            valid = true; full = false; r_u4 = tail_t8 * 32u; r_n = tail_n;
        } else {
            valid = false; full = false; r_u4 = 0u; r_n = 0u;
        }
    };
    uint32_t r0_u4, r0_n, r1_u4, r1_n;
    bool v0, f0, v1, f1;
    n128_info(n128_0, r0_u4, r0_n, v0, f0);
    n128_info(n128_1, r1_u4, r1_n, v1, f1);

    const uint4*    w_blk0  = v0 ? (reinterpret_cast<const uint4*>(w_v7) + size_t(n128_0) * P * 512u) : nullptr;
    const uint4*    w_blk1  = v1 ? (reinterpret_cast<const uint4*>(w_v7) + size_t(n128_1) * P * 512u) : nullptr;
    const uint16_t* ws_blk0 = v0 ? (ws_v7 + size_t(n128_0) * P * 128u) : nullptr;
    const uint16_t* ws_blk1 = v1 ? (ws_v7 + size_t(n128_1) * P * 128u) : nullptr;

    const bool sa_u4 = ((KB & 15u) == 0u) && ((reinterpret_cast<uintptr_t>(xs) & 15u) == 0u);
    const uint4 pad_sa = make_uint4(0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
    auto load_scales_a_16 = [&](uint32_t p_base) {
        uint32_t k0      = p_base * 2u;
        uint32_t rem     = (KB > k0) ? (KB - k0) : 0u;
        uint32_t r_local = tid >> 1u;
        uint32_t c_half  = (tid & 1u) * 16u;
        if (sa_u4 && rem >= 32u) {
            uint32_t gr = m_cta + r_local;
            *reinterpret_cast<uint4*>(&sm.sa[r_local][c_half >> 1u]) =
                (gr < M) ? *reinterpret_cast<const uint4*>(xs + uint64_t(gr) * KB + k0 + c_half) : pad_sa;
        } else if (tid < 128u) {
            uint32_t gr = m_cta + tid;
            for (uint32_t s = 0u; s < 16u; s++) {
                uint32_t idx = k0 + 2u * s;
                uint8_t s0 = (gr < M && idx < KB)      ? xs[uint64_t(gr) * KB + idx]      : 127u;
                uint8_t s1 = (gr < M && idx + 1u < KB) ? xs[uint64_t(gr) * KB + idx + 1u] : 127u;
                sm.sa[tid][s] = uint16_t(s0) | (uint16_t(s1) << 8u);
            }
        }
    };

    float acc[4][8][4];
#pragma unroll
    for (int mi = 0; mi < 4; mi++)
#pragma unroll
        for (int ni = 0; ni < 8; ni++)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    auto load_stage = [&](uint32_t st, uint32_t p) {
        // 1. A: 128x64 = 512 x 16B (2 cp.async16/thread), XOR-swizzled
#pragma unroll
        for (uint32_t c = 0u; c < 2u; c++) {
            uint32_t idx = tid + c * 256u;
            uint32_t r   = idx >> 2u;
            uint32_t seg = idx & 3u;
            uint32_t swz = seg ^ (r & 3u);
            uint32_t gr  = m_cta + r;
            if (gr < M) {
                kimi::cp_async16(&sm.a[st][r][swz * 16u], xq + uint64_t(gr) * K + uint64_t(p) * 64u + seg * 16u);
            } else {
                *reinterpret_cast<uint4*>(&sm.a[st][r][swz * 16u]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        // 2. B: two 8-KB contiguous bursts with tail support for N % 8 == 0
        uint4* dst_b0 = reinterpret_cast<uint4*>(&sm.b[st][0][0][0]);
        uint4* dst_b1 = reinterpret_cast<uint4*>(&sm.b[st][16][0][0]);
        if (f0) {
            const uint4* src_b0 = w_blk0 + size_t(p) * 512u;
            kimi::cp_async16(dst_b0 + tid,        src_b0 + tid);
            kimi::cp_async16(dst_b0 + tid + 256u, src_b0 + tid + 256u);
        } else if (v0) {
            const uint4* src_b0 = w_blk0 + size_t(p) * r0_u4;
            if (tid < r0_u4)        kimi::cp_async16(dst_b0 + tid, src_b0 + tid);
            else                    dst_b0[tid] = make_uint4(0u, 0u, 0u, 0u);
            if (tid + 256u < r0_u4) kimi::cp_async16(dst_b0 + tid + 256u, src_b0 + tid + 256u);
            else                    dst_b0[tid + 256u] = make_uint4(0u, 0u, 0u, 0u);
        }
        if (f1) {
            const uint4* src_b1 = w_blk1 + size_t(p) * 512u;
            kimi::cp_async16(dst_b1 + tid,        src_b1 + tid);
            kimi::cp_async16(dst_b1 + tid + 256u, src_b1 + tid + 256u);
        } else if (v1) {
            const uint4* src_b1 = w_blk1 + size_t(p) * r1_u4;
            if (tid < r1_u4)        kimi::cp_async16(dst_b1 + tid, src_b1 + tid);
            else                    dst_b1[tid] = make_uint4(0u, 0u, 0u, 0u);
            if (tid + 256u < r1_u4) kimi::cp_async16(dst_b1 + tid + 256u, src_b1 + tid + 256u);
            else                    dst_b1[tid + 256u] = make_uint4(0u, 0u, 0u, 0u);
        } else {
            dst_b1[tid]        = make_uint4(0u, 0u, 0u, 0u);
            dst_b1[tid + 256u] = make_uint4(0u, 0u, 0u, 0u);
        }

        // 3. Coalesced B scales (byte-pair A scales preloaded in coalesced 16-step bursts)
        if (tid < 16u) {
            uint32_t c0 = tid * 8u;
            if (c0 < r0_n) kimi::cp_async16(&sm.sb[st][c0], ws_blk0 + size_t(p) * r0_n + c0);
            else           *reinterpret_cast<uint4*>(&sm.sb[st][c0]) = make_uint4(0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
        } else if (tid < 32u) {
            uint32_t c0 = (tid - 16u) * 8u;
            if (c0 < r1_n) kimi::cp_async16(&sm.sb[st][128u + c0], ws_blk1 + size_t(p) * r1_n + c0);
            else           *reinterpret_cast<uint4*>(&sm.sb[st][128u + c0]) = make_uint4(0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
        }
        kimi::cp_async_commit();
    };

    uint32_t seg0 = t & 1u;
    uint32_t seg1 = 2u + (t & 1u);
    uint32_t h8   = (t >> 1u) * 8u;

    load_scales_a_16(0u);
    load_stage(0u, 0u);
    if (P > 1u) load_stage(1u, 1u);
    if (P > 1u) kimi::cp_async_wait<1>();
    else        kimi::cp_async_wait<0>();
    __syncthreads();

    uint32_t cur  = 0u;
    uint32_t nxt2 = 2u;
    uint32_t t8_base = wx * 8u;

    for (uint32_t p = 0u; p < P; p++) {
        uint32_t ps = p & 15u;
        if (ps == 0u && p > 0u) {
            load_scales_a_16(p);
            __syncthreads();
        }
        if (p + 2u < P) {
            load_stage(nxt2, p + 2u);
        }

        // --- Pass kb0 (k = 0..31) ---
        uint2 a0[4], a1[4];
        uint32_t sfa[4];
#pragma unroll
        for (uint32_t mi = 0u; mi < 4u; mi++) {
            uint32_t r0 = wy * 64u + mi * 16u + g;
            uint32_t r1 = r0 + 8u;
            a0[mi] = *reinterpret_cast<const uint2*>(&sm.a[cur][r0][((seg0 ^ (r0 & 3u)) << 4u) + h8]);
            a1[mi] = *reinterpret_cast<const uint2*>(&sm.a[cur][r1][((seg0 ^ (r1 & 3u)) << 4u) + h8]);
            sfa[mi] = uint32_t(sm.sa[odd ? r1 : r0][ps] & 0xFFu);
        }

        uint2    b_cur = sm.b[cur][t8_base][0][lane];
        uint32_t s_cur = uint32_t(sm.sb[cur][t8_base * 8u + g] & 0xFFu);
#pragma unroll
        for (uint32_t ni = 0u; ni < 8u; ni++) {
            uint2 b_nxt{};
            uint32_t s_nxt = 0u;
            if (ni + 1u < 8u) {
                uint32_t t8n = t8_base + ni + 1u;
                b_nxt = sm.b[cur][t8n][0][lane];
                s_nxt = uint32_t(sm.sb[cur][t8n * 8u + g] & 0xFFu);
            }
#pragma unroll
            for (uint32_t mi = 0u; mi < 4u; mi++) {
                kimi::mma_mxfp8_m16n8k32(acc[mi][ni], a0[mi].x, a1[mi].x, a0[mi].y, a1[mi].y,
                                         b_cur.x, b_cur.y, sfa[mi], s_cur);
            }
            b_cur = b_nxt;
            s_cur = s_nxt;
        }

        // --- Pass kb1 (k = 32..63) ---
#pragma unroll
        for (uint32_t mi = 0u; mi < 4u; mi++) {
            uint32_t r0 = wy * 64u + mi * 16u + g;
            uint32_t r1 = r0 + 8u;
            a0[mi] = *reinterpret_cast<const uint2*>(&sm.a[cur][r0][((seg1 ^ (r0 & 3u)) << 4u) + h8]);
            a1[mi] = *reinterpret_cast<const uint2*>(&sm.a[cur][r1][((seg1 ^ (r1 & 3u)) << 4u) + h8]);
            sfa[mi] = uint32_t(sm.sa[odd ? r1 : r0][ps] >> 8u);
        }

        b_cur = sm.b[cur][t8_base][1][lane];
        s_cur = uint32_t(sm.sb[cur][t8_base * 8u + g] >> 8u);
#pragma unroll
        for (uint32_t ni = 0u; ni < 8u; ni++) {
            uint2 b_nxt{};
            uint32_t s_nxt = 0u;
            if (ni + 1u < 8u) {
                uint32_t t8n = t8_base + ni + 1u;
                b_nxt = sm.b[cur][t8n][1][lane];
                s_nxt = uint32_t(sm.sb[cur][t8n * 8u + g] >> 8u);
            }
#pragma unroll
            for (uint32_t mi = 0u; mi < 4u; mi++) {
                kimi::mma_mxfp8_m16n8k32(acc[mi][ni], a0[mi].x, a1[mi].x, a0[mi].y, a1[mi].y,
                                         b_cur.x, b_cur.y, sfa[mi], s_cur);
            }
            b_cur = b_nxt;
            s_cur = s_nxt;
        }

        if (p + 2u < P) {
            kimi::cp_async_wait<1>();
        } else if (p + 1u < P) {
            kimi::cp_async_wait<0>();
        }
        if (p + 1u < P) __syncthreads();
        cur  = (cur  == 2u) ? 0u : (cur  + 1u);
        nxt2 = (nxt2 == 2u) ? 0u : (nxt2 + 1u);
    }

    uint32_t qkvg_seg = n_cta >> 11u;
    __nv_bfloat16* dst_base = SPLIT_QKVG
        ? ((qkvg_seg == 0u) ? qkvg_out.p0 : ((qkvg_seg == 1u) ? qkvg_out.p1 : ((qkvg_seg == 2u) ? qkvg_out.p2 : qkvg_out.p3)))
        : out;
    uint32_t dst_stride   = SPLIT_QKVG ? 2048u : N;
    uint32_t n_local_base = SPLIT_QKVG ? (n0 & 2047u) : n0;

#pragma unroll
    for (uint32_t mi = 0u; mi < 4u; mi++) {
        uint32_t gr0 = m0 + mi * 16u + g;
        uint32_t gr1 = gr0 + 8u;
#pragma unroll
        for (uint32_t ni = 0u; ni < 8u; ni++) {
            uint32_t gc = n0 + ni * 8u + 2u * t;
            uint32_t dc = n_local_base + ni * 8u + 2u * t;
            if (SPLIT_QKVG || gc + 1u < N) {
                if (gr0 < M) {
                    *reinterpret_cast<uint32_t*>(dst_base + uint64_t(gr0) * dst_stride + dc) =
                        kimi::f32x2_to_bf16x2(acc[mi][ni][0], acc[mi][ni][1]);
                }
                if (gr1 < M) {
                    *reinterpret_cast<uint32_t*>(dst_base + uint64_t(gr1) * dst_stride + dc) =
                        kimi::f32x2_to_bf16x2(acc[mi][ni][2], acc[mi][ni][3]);
                }
            }
        }
    }
}

// ============================================================================
// 3. Swizzled Repacked 128x128 3-Stage cp.async MXFP8 Prefill GEMM (2 CTAs/SM, N % 8 == 0)
// ============================================================================
struct alignas(16) Smem128x128 {
    uint8_t  a[3][128][64];     // 24,576 B (XOR-swizzled)
    uint2    b[3][16][2][32];   // 24,576 B
    uint16_t sa[3][128];        //    768 B
    uint16_t sb[3][128];        //    768 B
};  // Total = 50,688 B (49.5 KB -> 2 CTAs/SM = 99 KB!)

__global__ __launch_bounds__(256, 2)
void dense_mxfp8_128x128_3stage_kernel(
    const uint8_t* __restrict__ xq,
    const uint8_t* __restrict__ xs,
    const uint2* __restrict__ w_v7,
    const uint16_t* __restrict__ ws_v7,
    __nv_bfloat16* __restrict__ out,
    uint32_t M, uint32_t N, uint32_t K,
    uint32_t grid_m, uint32_t grid_n)
{
    constexpr uint32_t GROUP_M = 8u;
    uint32_t bid = blockIdx.x;
    uint32_t group_tiles = GROUP_M * grid_n;
    uint32_t group_id = bid / group_tiles;
    uint32_t first_m  = group_id * GROUP_M;
    uint32_t g_m      = min(GROUP_M, grid_m - first_m);
    uint32_t in_grp   = bid - group_id * group_tiles;
    uint32_t tm       = first_m + (in_grp % g_m);
    uint32_t tn       = in_grp / g_m;
    if (tm >= grid_m || tn >= grid_n) return;

    extern __shared__ uint8_t smem_raw[];
    Smem128x128& sm = *reinterpret_cast<Smem128x128*>(smem_raw);

    uint32_t tid  = threadIdx.x;
    uint32_t warp = tid >> 5u;
    uint32_t lane = tid & 31u;
    uint32_t wy   = warp >> 1u;  // 0..3 (M: 32 rows/warp)
    uint32_t wx   = warp & 1u;   // 0..1 (N: 64 cols/warp)
    uint32_t g    = lane >> 2u;
    uint32_t t    = lane & 3u;
    bool odd      = (lane & 1u) != 0u;

    uint32_t m_cta = tm * 128u;
    uint32_t n_cta = tn * 128u;
    uint32_t m0    = m_cta + wy * 32u;
    uint32_t n0    = n_cta + wx * 64u;

    uint32_t P  = K >> 6u;
    uint32_t KB = K >> 5u;

    uint32_t full_n128 = N >> 7u;
    bool is_tail    = (tn >= full_n128);
    uint32_t rem_t8 = is_tail ? ((N >> 3u) & 15u) : 16u;
    uint32_t rem_n  = is_tail ? (N & 127u) : 128u;
    uint32_t rem_u4 = rem_t8 * 32u;

    const uint4*    w_blk  = reinterpret_cast<const uint4*>(w_v7) + size_t(tn) * P * 512u;
    const uint16_t* ws_blk = ws_v7 + size_t(tn) * P * 128u;

    float acc[2][8][4];
#pragma unroll
    for (int mi = 0; mi < 2; mi++)
#pragma unroll
        for (int ni = 0; ni < 8; ni++)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    auto load_stage = [&](uint32_t st, uint32_t p) {
#pragma unroll
        for (uint32_t c = 0u; c < 2u; c++) {
            uint32_t idx = tid + c * 256u;
            uint32_t r   = idx >> 2u;
            uint32_t seg = idx & 3u;
            uint32_t swz = seg ^ (r & 3u);
            uint32_t gr  = m_cta + r;
            if (gr < M) {
                kimi::cp_async16(&sm.a[st][r][swz * 16u], xq + uint64_t(gr) * K + uint64_t(p) * 64u + seg * 16u);
            } else {
                *reinterpret_cast<uint4*>(&sm.a[st][r][swz * 16u]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        const uint4* src_b = w_blk + size_t(p) * rem_u4;
        uint4* dst_b = reinterpret_cast<uint4*>(&sm.b[st][0][0][0]);
        if (!is_tail) {
            kimi::cp_async16(dst_b + tid,        src_b + tid);
            kimi::cp_async16(dst_b + tid + 256u, src_b + tid + 256u);
        } else {
            if (tid < rem_u4)        kimi::cp_async16(dst_b + tid, src_b + tid);
            else                     dst_b[tid] = make_uint4(0u, 0u, 0u, 0u);
            if (tid + 256u < rem_u4) kimi::cp_async16(dst_b + tid + 256u, src_b + tid + 256u);
            else                     dst_b[tid + 256u] = make_uint4(0u, 0u, 0u, 0u);
        }

        if (tid < 16u) {
            uint32_t c0 = tid * 8u;
            if (c0 < rem_n) kimi::cp_async16(&sm.sb[st][c0], ws_blk + size_t(p) * rem_n + c0);
            else            *reinterpret_cast<uint4*>(&sm.sb[st][c0]) = make_uint4(0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
        } else if (tid >= 128u) {
            uint32_t r  = tid - 128u;
            uint32_t gr = m_cta + r;
            if (gr < M) {
                uint8_t s0 = xs[uint64_t(gr) * KB + 2u * p];
                uint8_t s1 = xs[uint64_t(gr) * KB + 2u * p + 1u];
                sm.sa[st][r] = uint16_t(s0) | (uint16_t(s1) << 8u);
            } else {
                sm.sa[st][r] = uint16_t(0x7F7Fu);
            }
        }
        kimi::cp_async_commit();
    };

    uint32_t seg0 = t & 1u;
    uint32_t seg1 = 2u + (t & 1u);
    uint32_t h8   = (t >> 1u) * 8u;

    load_stage(0u, 0u);
    if (P > 1u) load_stage(1u, 1u);
    if (P > 1u) kimi::cp_async_wait<1>();
    else        kimi::cp_async_wait<0>();
    __syncthreads();

    uint32_t cur  = 0u;
    uint32_t nxt2 = 2u;
    uint32_t t8_base = wx * 8u;

    for (uint32_t p = 0u; p < P; p++) {
        if (p + 2u < P) load_stage(nxt2, p + 2u);

        {
            uint2 a0[2], a1[2];
            uint32_t sfa[2];
#pragma unroll
            for (uint32_t mi = 0u; mi < 2u; mi++) {
                uint32_t r0 = wy * 32u + mi * 16u + g;
                uint32_t r1 = r0 + 8u;
                a0[mi] = *reinterpret_cast<const uint2*>(&sm.a[cur][r0][((seg0 ^ (r0 & 3u)) << 4u) + h8]);
                a1[mi] = *reinterpret_cast<const uint2*>(&sm.a[cur][r1][((seg0 ^ (r1 & 3u)) << 4u) + h8]);
                sfa[mi] = uint32_t(sm.sa[cur][odd ? r1 : r0] & 0xFFu);
            }
#pragma unroll
            for (uint32_t ni = 0u; ni < 8u; ni++) {
                uint32_t t8 = t8_base + ni;
                uint2 b0 = sm.b[cur][t8][0][lane];
                uint32_t sfb = uint32_t(sm.sb[cur][t8 * 8u + g] & 0xFFu);
#pragma unroll
                for (uint32_t mi = 0u; mi < 2u; mi++) {
                    kimi::mma_mxfp8_m16n8k32(acc[mi][ni], a0[mi].x, a1[mi].x, a0[mi].y, a1[mi].y,
                                             b0.x, b0.y, sfa[mi], sfb);
                }
            }
        }
        {
            uint2 a0[2], a1[2];
            uint32_t sfa[2];
#pragma unroll
            for (uint32_t mi = 0u; mi < 2u; mi++) {
                uint32_t r0 = wy * 32u + mi * 16u + g;
                uint32_t r1 = r0 + 8u;
                a0[mi] = *reinterpret_cast<const uint2*>(&sm.a[cur][r0][((seg1 ^ (r0 & 3u)) << 4u) + h8]);
                a1[mi] = *reinterpret_cast<const uint2*>(&sm.a[cur][r1][((seg1 ^ (r1 & 3u)) << 4u) + h8]);
                sfa[mi] = uint32_t(sm.sa[cur][odd ? r1 : r0] >> 8u);
            }
#pragma unroll
            for (uint32_t ni = 0u; ni < 8u; ni++) {
                uint32_t t8 = t8_base + ni;
                uint2 b1 = sm.b[cur][t8][1][lane];
                uint32_t sfb = uint32_t(sm.sb[cur][t8 * 8u + g] >> 8u);
#pragma unroll
                for (uint32_t mi = 0u; mi < 2u; mi++) {
                    kimi::mma_mxfp8_m16n8k32(acc[mi][ni], a0[mi].x, a1[mi].x, a0[mi].y, a1[mi].y,
                                             b1.x, b1.y, sfa[mi], sfb);
                }
            }
        }

        if (p + 2u < P)      kimi::cp_async_wait<1>();
        else if (p + 1u < P) kimi::cp_async_wait<0>();
        if (p + 1u < P) __syncthreads();
        cur  = (cur  == 2u) ? 0u : (cur  + 1u);
        nxt2 = (nxt2 == 2u) ? 0u : (nxt2 + 1u);
    }

#pragma unroll
    for (uint32_t mi = 0u; mi < 2u; mi++) {
        uint32_t gr0 = m0 + mi * 16u + g;
        uint32_t gr1 = gr0 + 8u;
#pragma unroll
        for (uint32_t ni = 0u; ni < 8u; ni++) {
            uint32_t gc = n0 + ni * 8u + 2u * t;
            if (gc + 1u < N) {
                if (gr0 < M) {
                    *reinterpret_cast<uint32_t*>(out + uint64_t(gr0) * N + gc) =
                        kimi::f32x2_to_bf16x2(acc[mi][ni][0], acc[mi][ni][1]);
                }
                if (gr1 < M) {
                    *reinterpret_cast<uint32_t*>(out + uint64_t(gr1) * N + gc) =
                        kimi::f32x2_to_bf16x2(acc[mi][ni][2], acc[mi][ni][3]);
                }
            }
        }
    }
}

static bool ensure_smem_optin(const void* kernel, size_t bytes) {
    cudaFuncAttributes attr{};
    if (cudaFuncGetAttributes(&attr, kernel) != cudaSuccess) return false;
    if (attr.maxDynamicSharedSizeBytes < int(bytes)) {
        if (cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(bytes)) != cudaSuccess) {
            return false;
        }
    }
    return true;
}

// ============================================================================
// 4. Zero-Duplicate L1-Direct 256x128 & 128x128 3-Stage cp.async MXFP8 GEMM
//    - 256x128 (GROUP_M=1, 16-step coalesced scale prefetch): halves uncached VMM weight reads
//      while pinning 256 rows (1.75 MiB) of A in L2 -> 3.1-3.4x speedup over old L1-direct!
//    - 128x128 (2 CTAs/SM): handles small M (< 192).
// ============================================================================
struct alignas(16) SmemL1_256x128 {
    uint8_t  a[3][256][64];     // 49,152 B (XOR-swizzled)
    uint8_t  b[3][16][8][64];   // 24,576 B (XOR-swizzled)
    uint16_t sa[256][16];       //  8,192 B (16 K=64 steps coalesced)
    uint16_t sb[128][16];       //  4,096 B (16 K=64 steps coalesced)
};  // Total = 86,016 B <= 101,376 B!

struct alignas(16) SmemL1_128x128 {
    uint8_t  a[3][128][64];     // 24,576 B
    uint8_t  b[3][16][8][64];   // 24,576 B
    uint16_t sa[3][128];        //    768 B
    uint16_t sb[3][128];        //    768 B
};  // Total = 50,688 B (49.5 KB -> 2 CTAs/SM!)

template <bool SPLIT_QKVG>
__global__ __launch_bounds__(256, 1)
void dense_mxfp8_l1_256x128_3stage_kernel(
    const uint8_t* __restrict__ xq,
    const uint8_t* __restrict__ xs,
    const uint8_t* __restrict__ w_l1,
    const uint8_t* __restrict__ ws_rm,
    __nv_bfloat16* __restrict__ out,
    QkvgSplitPtrs qkvg_out,
    uint32_t M, uint32_t N, uint32_t K,
    uint32_t grid_m, uint32_t grid_n)
{
    constexpr uint32_t GROUP_M = 1u;
    uint32_t bid = blockIdx.x;
    uint32_t group_tiles = GROUP_M * grid_n;
    uint32_t group_id = bid / group_tiles;
    uint32_t first_m  = group_id * GROUP_M;
    uint32_t g_m      = min(GROUP_M, grid_m - first_m);
    uint32_t in_grp   = bid - group_id * group_tiles;
    uint32_t tm       = first_m + (in_grp % g_m);
    uint32_t tn       = in_grp / g_m;
    if (tm >= grid_m || tn >= grid_n) return;

    extern __shared__ uint8_t smem_raw[];
    SmemL1_256x128& sm = *reinterpret_cast<SmemL1_256x128*>(smem_raw);

    uint32_t tid  = threadIdx.x;
    uint32_t warp = tid >> 5u;
    uint32_t lane = tid & 31u;
    uint32_t wy   = warp >> 1u;  // 0..3 (64 rows/warp)
    uint32_t wx   = warp & 1u;   // 0..1 (64 cols/warp)
    uint32_t g    = lane >> 2u;  // 0..7
    uint32_t t    = lane & 3u;   // 0..3
    bool odd      = (lane & 1u) != 0u;

    uint32_t m_cta = tm * 256u;
    uint32_t n_cta = tn * 128u;
    uint32_t m0    = m_cta + wy * 64u;
    uint32_t n0    = n_cta + wx * 64u;

    uint32_t P  = K >> 6u;
    uint32_t KB = K >> 5u;
    uint32_t N8 = N >> 3u;
    uint64_t t8_stride = uint64_t(K) * 8u;

    float acc[4][8][4];
#pragma unroll
    for (int mi = 0; mi < 4; mi++)
#pragma unroll
        for (int ni = 0; ni < 8; ni++)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    const bool sa_u4 = ((KB & 15u) == 0u) && ((reinterpret_cast<uintptr_t>(xs) & 15u) == 0u);
    const bool sb_u4 = ((KB & 15u) == 0u) && ((reinterpret_cast<uintptr_t>(ws_rm) & 15u) == 0u);

    auto load_scales_16 = [&](uint32_t p_base) {
        uint32_t k0      = p_base * 2u;
        uint32_t rem     = (KB > k0) ? (KB - k0) : 0u;
        uint32_t r_local = tid >> 1u;
        uint32_t c_half  = (tid & 1u) * 16u;
        const uint4 pad_s = make_uint4(0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
        if (sa_u4 && rem >= 32u) {
            uint32_t gr0 = m_cta + r_local;
            uint32_t gr1 = m_cta + 128u + r_local;
            *reinterpret_cast<uint4*>(&sm.sa[r_local][c_half >> 1u]) =
                (gr0 < M) ? *reinterpret_cast<const uint4*>(xs + uint64_t(gr0) * KB + k0 + c_half) : pad_s;
            *reinterpret_cast<uint4*>(&sm.sa[128u + r_local][c_half >> 1u]) =
                (gr1 < M) ? *reinterpret_cast<const uint4*>(xs + uint64_t(gr1) * KB + k0 + c_half) : pad_s;
        } else {
            uint32_t gr = m_cta + tid;
            for (uint32_t s = 0u; s < 16u; s++) {
                uint32_t idx = k0 + 2u * s;
                uint8_t s0 = (gr < M && idx < KB)      ? xs[uint64_t(gr) * KB + idx]      : 127u;
                uint8_t s1 = (gr < M && idx + 1u < KB) ? xs[uint64_t(gr) * KB + idx + 1u] : 127u;
                sm.sa[tid][s] = uint16_t(s0) | (uint16_t(s1) << 8u);
            }
        }
        if (sb_u4 && rem >= 32u) {
            uint32_t gn = n_cta + r_local;
            *reinterpret_cast<uint4*>(&sm.sb[r_local][c_half >> 1u]) =
                (gn < N) ? *reinterpret_cast<const uint4*>(ws_rm + uint64_t(gn) * KB + k0 + c_half) : pad_s;
        } else if (tid < 128u) {
            uint32_t gn = n_cta + tid;
            for (uint32_t s = 0u; s < 16u; s++) {
                uint32_t idx = k0 + 2u * s;
                uint8_t s0 = (gn < N && idx < KB)      ? ws_rm[uint64_t(gn) * KB + idx]      : 127u;
                uint8_t s1 = (gn < N && idx + 1u < KB) ? ws_rm[uint64_t(gn) * KB + idx + 1u] : 127u;
                sm.sb[tid][s] = uint16_t(s0) | (uint16_t(s1) << 8u);
            }
        }
    };

    auto load_stage = [&](uint32_t st, uint32_t p) {
#pragma unroll
        for (uint32_t c = 0u; c < 4u; c++) {
            uint32_t idx = tid + c * 256u;
            uint32_t r   = idx >> 2u;
            uint32_t seg = idx & 3u;
            uint32_t swz = seg ^ (r & 3u);
            uint32_t gr  = m_cta + r;
            if (gr < M) kimi::cp_async16(&sm.a[st][r][swz * 16u], xq + uint64_t(gr) * K + uint64_t(p) * 64u + seg * 16u);
            else        *reinterpret_cast<uint4*>(&sm.a[st][r][swz * 16u]) = make_uint4(0u, 0u, 0u, 0u);
        }
#pragma unroll
        for (uint32_t c = 0u; c < 2u; c++) {
            uint32_t idx   = tid + c * 256u;
            uint32_t t8    = idx >> 5u;
            uint32_t u16   = idx & 31u;
            uint32_t row_g = u16 >> 2u;
            uint32_t seg   = u16 & 3u;
            uint32_t swz   = seg ^ (row_g & 3u);
            uint32_t gt8   = tn * 16u + t8;
            if (gt8 < N8) kimi::cp_async16(&sm.b[st][t8][row_g][swz * 16u], w_l1 + uint64_t(gt8) * t8_stride + uint64_t(p) * 512u + uint64_t(u16) * 16u);
            else          *reinterpret_cast<uint4*>(&sm.b[st][t8][row_g][swz * 16u]) = make_uint4(0u, 0u, 0u, 0u);
        }
        kimi::cp_async_commit();
    };

    uint32_t seg0 = t & 1u;
    uint32_t seg1 = 2u + (t & 1u);
    uint32_t h8   = (t >> 1u) * 8u;
    uint32_t o_b0 = ((seg0 ^ (g & 3u)) << 4u) + h8;
    uint32_t o_b1 = ((seg1 ^ (g & 3u)) << 4u) + h8;

    load_scales_16(0u);
    load_stage(0u, 0u);
    if (P > 1u) load_stage(1u, 1u);
    if (P > 1u) kimi::cp_async_wait<1>();
    else        kimi::cp_async_wait<0>();
    __syncthreads();

    uint32_t cur  = 0u;
    uint32_t nxt2 = 2u;
    uint32_t t8_base = wx * 8u;

    for (uint32_t p = 0u; p < P; p++) {
        uint32_t ps = p & 15u;
        if (ps == 0u && p > 0u) {
            load_scales_16(p);
            __syncthreads();
        }
        if (p + 2u < P) load_stage(nxt2, p + 2u);

        uint2 a0[4], a1[4];
        uint32_t sfa[4];
#pragma unroll
        for (uint32_t mi = 0u; mi < 4u; mi++) {
            uint32_t r0 = wy * 64u + mi * 16u + g;
            uint32_t r1 = r0 + 8u;
            a0[mi] = *reinterpret_cast<const uint2*>(&sm.a[cur][r0][((seg0 ^ (r0 & 3u)) << 4u) + h8]);
            a1[mi] = *reinterpret_cast<const uint2*>(&sm.a[cur][r1][((seg0 ^ (r1 & 3u)) << 4u) + h8]);
            sfa[mi] = uint32_t(sm.sa[odd ? r1 : r0][ps] & 0xFFu);
        }
        uint2    b_cur = *reinterpret_cast<const uint2*>(&sm.b[cur][t8_base][g][o_b0]);
        uint32_t s_cur = uint32_t(sm.sb[t8_base * 8u + g][ps] & 0xFFu);
#pragma unroll
        for (uint32_t ni = 0u; ni < 8u; ni++) {
            uint2 b_nxt{};
            uint32_t s_nxt = 0u;
            if (ni + 1u < 8u) {
                uint32_t t8n = t8_base + ni + 1u;
                b_nxt = *reinterpret_cast<const uint2*>(&sm.b[cur][t8n][g][o_b0]);
                s_nxt = uint32_t(sm.sb[t8n * 8u + g][ps] & 0xFFu);
            }
#pragma unroll
            for (uint32_t mi = 0u; mi < 4u; mi++) {
                kimi::mma_mxfp8_m16n8k32(acc[mi][ni], a0[mi].x, a1[mi].x, a0[mi].y, a1[mi].y,
                                         b_cur.x, b_cur.y, sfa[mi], s_cur);
            }
            b_cur = b_nxt;
            s_cur = s_nxt;
        }

#pragma unroll
        for (uint32_t mi = 0u; mi < 4u; mi++) {
            uint32_t r0 = wy * 64u + mi * 16u + g;
            uint32_t r1 = r0 + 8u;
            a0[mi] = *reinterpret_cast<const uint2*>(&sm.a[cur][r0][((seg1 ^ (r0 & 3u)) << 4u) + h8]);
            a1[mi] = *reinterpret_cast<const uint2*>(&sm.a[cur][r1][((seg1 ^ (r1 & 3u)) << 4u) + h8]);
            sfa[mi] = uint32_t(sm.sa[odd ? r1 : r0][ps] >> 8u);
        }
        b_cur = *reinterpret_cast<const uint2*>(&sm.b[cur][t8_base][g][o_b1]);
        s_cur = uint32_t(sm.sb[t8_base * 8u + g][ps] >> 8u);
#pragma unroll
        for (uint32_t ni = 0u; ni < 8u; ni++) {
            uint2 b_nxt{};
            uint32_t s_nxt = 0u;
            if (ni + 1u < 8u) {
                uint32_t t8n = t8_base + ni + 1u;
                b_nxt = *reinterpret_cast<const uint2*>(&sm.b[cur][t8n][g][o_b1]);
                s_nxt = uint32_t(sm.sb[t8n * 8u + g][ps] >> 8u);
            }
#pragma unroll
            for (uint32_t mi = 0u; mi < 4u; mi++) {
                kimi::mma_mxfp8_m16n8k32(acc[mi][ni], a0[mi].x, a1[mi].x, a0[mi].y, a1[mi].y,
                                         b_cur.x, b_cur.y, sfa[mi], s_cur);
            }
            b_cur = b_nxt;
            s_cur = s_nxt;
        }

        if (p + 2u < P)      kimi::cp_async_wait<1>();
        else if (p + 1u < P) kimi::cp_async_wait<0>();
        if (p + 1u < P) __syncthreads();
        cur  = (cur  == 2u) ? 0u : (cur  + 1u);
        nxt2 = (nxt2 == 2u) ? 0u : (nxt2 + 1u);
    }

    uint32_t qkvg_seg = n_cta >> 11u;
    __nv_bfloat16* dst_base = SPLIT_QKVG
        ? ((qkvg_seg == 0u) ? qkvg_out.p0 : ((qkvg_seg == 1u) ? qkvg_out.p1 : ((qkvg_seg == 2u) ? qkvg_out.p2 : qkvg_out.p3)))
        : out;
    uint32_t dst_stride   = SPLIT_QKVG ? 2048u : N;
    uint32_t n_local_base = SPLIT_QKVG ? (n0 & 2047u) : n0;

#pragma unroll
    for (uint32_t mi = 0u; mi < 4u; mi++) {
        uint32_t gr0 = m0 + mi * 16u + g;
        uint32_t gr1 = gr0 + 8u;
#pragma unroll
        for (uint32_t ni = 0u; ni < 8u; ni++) {
            uint32_t gc = n0 + ni * 8u + 2u * t;
            uint32_t dc = n_local_base + ni * 8u + 2u * t;
            if (SPLIT_QKVG || gc + 1u < N) {
                if (gr0 < M) {
                    *reinterpret_cast<uint32_t*>(dst_base + uint64_t(gr0) * dst_stride + dc) =
                        kimi::f32x2_to_bf16x2(acc[mi][ni][0], acc[mi][ni][1]);
                }
                if (gr1 < M) {
                    *reinterpret_cast<uint32_t*>(dst_base + uint64_t(gr1) * dst_stride + dc) =
                        kimi::f32x2_to_bf16x2(acc[mi][ni][2], acc[mi][ni][3]);
                }
            }
        }
    }
}

template <bool SPLIT_QKVG>
__global__ __launch_bounds__(256, 2)
void dense_mxfp8_l1_128x128_3stage_kernel(
    const uint8_t* __restrict__ xq,
    const uint8_t* __restrict__ xs,
    const uint8_t* __restrict__ w_l1,
    const uint8_t* __restrict__ ws_rm,
    __nv_bfloat16* __restrict__ out,
    QkvgSplitPtrs qkvg_out,
    uint32_t M, uint32_t N, uint32_t K,
    uint32_t grid_m, uint32_t grid_n)
{
    constexpr uint32_t GROUP_M = 8u;
    uint32_t bid = blockIdx.x;
    uint32_t group_tiles = GROUP_M * grid_n;
    uint32_t group_id = bid / group_tiles;
    uint32_t first_m  = group_id * GROUP_M;
    uint32_t g_m      = min(GROUP_M, grid_m - first_m);
    uint32_t in_grp   = bid - group_id * group_tiles;
    uint32_t tm       = first_m + (in_grp % g_m);
    uint32_t tn       = in_grp / g_m;
    if (tm >= grid_m || tn >= grid_n) return;

    extern __shared__ uint8_t smem_raw[];
    SmemL1_128x128& sm = *reinterpret_cast<SmemL1_128x128*>(smem_raw);

    uint32_t tid  = threadIdx.x;
    uint32_t warp = tid >> 5u;
    uint32_t lane = tid & 31u;
    uint32_t wy   = warp >> 1u;
    uint32_t wx   = warp & 1u;
    uint32_t g    = lane >> 2u;
    uint32_t t    = lane & 3u;
    bool odd      = (lane & 1u) != 0u;

    uint32_t m_cta = tm * 128u;
    uint32_t n_cta = tn * 128u;
    uint32_t m0    = m_cta + wy * 32u;
    uint32_t n0    = n_cta + wx * 64u;

    uint32_t P  = K >> 6u;
    uint32_t KB = K >> 5u;
    uint32_t N8 = N >> 3u;
    uint64_t t8_stride = uint64_t(K) * 8u;

    float acc[2][8][4];
#pragma unroll
    for (int mi = 0; mi < 2; mi++)
#pragma unroll
        for (int ni = 0; ni < 8; ni++)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    auto load_stage = [&](uint32_t st, uint32_t p) {
#pragma unroll
        for (uint32_t c = 0u; c < 2u; c++) {
            uint32_t idx = tid + c * 256u;
            uint32_t r   = idx >> 2u;
            uint32_t seg = idx & 3u;
            uint32_t swz = seg ^ (r & 3u);
            uint32_t gr  = m_cta + r;
            if (gr < M) kimi::cp_async16(&sm.a[st][r][swz * 16u], xq + uint64_t(gr) * K + uint64_t(p) * 64u + seg * 16u);
            else        *reinterpret_cast<uint4*>(&sm.a[st][r][swz * 16u]) = make_uint4(0u, 0u, 0u, 0u);
        }
#pragma unroll
        for (uint32_t c = 0u; c < 2u; c++) {
            uint32_t idx   = tid + c * 256u;
            uint32_t t8    = idx >> 5u;
            uint32_t u16   = idx & 31u;
            uint32_t row_g = u16 >> 2u;
            uint32_t seg   = u16 & 3u;
            uint32_t swz   = seg ^ (row_g & 3u);
            uint32_t gt8   = tn * 16u + t8;
            if (gt8 < N8) kimi::cp_async16(&sm.b[st][t8][row_g][swz * 16u], w_l1 + uint64_t(gt8) * t8_stride + uint64_t(p) * 512u + uint64_t(u16) * 16u);
            else          *reinterpret_cast<uint4*>(&sm.b[st][t8][row_g][swz * 16u]) = make_uint4(0u, 0u, 0u, 0u);
        }
        if (tid < 128u) {
            uint32_t gn = n_cta + tid;
            if (gn < N) {
                uint8_t s0 = ws_rm[uint64_t(gn) * KB + 2u * p];
                uint8_t s1 = ws_rm[uint64_t(gn) * KB + 2u * p + 1u];
                sm.sb[st][tid] = uint16_t(s0) | (uint16_t(s1) << 8u);
            } else {
                sm.sb[st][tid] = uint16_t(0x7F7Fu);
            }
        } else {
            uint32_t r  = tid - 128u;
            uint32_t gr = m_cta + r;
            if (gr < M) {
                uint8_t s0 = xs[uint64_t(gr) * KB + 2u * p];
                uint8_t s1 = xs[uint64_t(gr) * KB + 2u * p + 1u];
                sm.sa[st][r] = uint16_t(s0) | (uint16_t(s1) << 8u);
            } else {
                sm.sa[st][r] = uint16_t(0x7F7Fu);
            }
        }
        kimi::cp_async_commit();
    };

    uint32_t seg0 = t & 1u;
    uint32_t seg1 = 2u + (t & 1u);
    uint32_t h8   = (t >> 1u) * 8u;
    uint32_t o_b0 = ((seg0 ^ (g & 3u)) << 4u) + h8;
    uint32_t o_b1 = ((seg1 ^ (g & 3u)) << 4u) + h8;

    load_stage(0u, 0u);
    if (P > 1u) load_stage(1u, 1u);
    if (P > 1u) kimi::cp_async_wait<1>();
    else        kimi::cp_async_wait<0>();
    __syncthreads();

    uint32_t cur  = 0u;
    uint32_t nxt2 = 2u;
    uint32_t t8_base = wx * 8u;

    for (uint32_t p = 0u; p < P; p++) {
        if (p + 2u < P) load_stage(nxt2, p + 2u);

        uint2 a0[2], a1[2];
        uint32_t sfa[2];
#pragma unroll
        for (uint32_t mi = 0u; mi < 2u; mi++) {
            uint32_t r0 = wy * 32u + mi * 16u + g;
            uint32_t r1 = r0 + 8u;
            a0[mi] = *reinterpret_cast<const uint2*>(&sm.a[cur][r0][((seg0 ^ (r0 & 3u)) << 4u) + h8]);
            a1[mi] = *reinterpret_cast<const uint2*>(&sm.a[cur][r1][((seg0 ^ (r1 & 3u)) << 4u) + h8]);
            sfa[mi] = uint32_t(sm.sa[cur][odd ? r1 : r0] & 0xFFu);
        }
        uint2    b_cur = *reinterpret_cast<const uint2*>(&sm.b[cur][t8_base][g][o_b0]);
        uint32_t s_cur = uint32_t(sm.sb[cur][t8_base * 8u + g] & 0xFFu);
#pragma unroll
        for (uint32_t ni = 0u; ni < 8u; ni++) {
            uint2 b_nxt{};
            uint32_t s_nxt = 0u;
            if (ni + 1u < 8u) {
                uint32_t t8n = t8_base + ni + 1u;
                b_nxt = *reinterpret_cast<const uint2*>(&sm.b[cur][t8n][g][o_b0]);
                s_nxt = uint32_t(sm.sb[cur][t8n * 8u + g] & 0xFFu);
            }
#pragma unroll
            for (uint32_t mi = 0u; mi < 2u; mi++) {
                kimi::mma_mxfp8_m16n8k32(acc[mi][ni], a0[mi].x, a1[mi].x, a0[mi].y, a1[mi].y,
                                         b_cur.x, b_cur.y, sfa[mi], s_cur);
            }
            b_cur = b_nxt;
            s_cur = s_nxt;
        }

#pragma unroll
        for (uint32_t mi = 0u; mi < 2u; mi++) {
            uint32_t r0 = wy * 32u + mi * 16u + g;
            uint32_t r1 = r0 + 8u;
            a0[mi] = *reinterpret_cast<const uint2*>(&sm.a[cur][r0][((seg1 ^ (r0 & 3u)) << 4u) + h8]);
            a1[mi] = *reinterpret_cast<const uint2*>(&sm.a[cur][r1][((seg1 ^ (r1 & 3u)) << 4u) + h8]);
            sfa[mi] = uint32_t(sm.sa[cur][odd ? r1 : r0] >> 8u);
        }
        b_cur = *reinterpret_cast<const uint2*>(&sm.b[cur][t8_base][g][o_b1]);
        s_cur = uint32_t(sm.sb[cur][t8_base * 8u + g] >> 8u);
#pragma unroll
        for (uint32_t ni = 0u; ni < 8u; ni++) {
            uint2 b_nxt{};
            uint32_t s_nxt = 0u;
            if (ni + 1u < 8u) {
                uint32_t t8n = t8_base + ni + 1u;
                b_nxt = *reinterpret_cast<const uint2*>(&sm.b[cur][t8n][g][o_b1]);
                s_nxt = uint32_t(sm.sb[cur][t8n * 8u + g] >> 8u);
            }
#pragma unroll
            for (uint32_t mi = 0u; mi < 2u; mi++) {
                kimi::mma_mxfp8_m16n8k32(acc[mi][ni], a0[mi].x, a1[mi].x, a0[mi].y, a1[mi].y,
                                         b_cur.x, b_cur.y, sfa[mi], s_cur);
            }
            b_cur = b_nxt;
            s_cur = s_nxt;
        }

        if (p + 2u < P)      kimi::cp_async_wait<1>();
        else if (p + 1u < P) kimi::cp_async_wait<0>();
        if (p + 1u < P) __syncthreads();
        cur  = (cur  == 2u) ? 0u : (cur  + 1u);
        nxt2 = (nxt2 == 2u) ? 0u : (nxt2 + 1u);
    }

    uint32_t qkvg_seg = n_cta >> 11u;
    __nv_bfloat16* dst_base = SPLIT_QKVG
        ? ((qkvg_seg == 0u) ? qkvg_out.p0 : ((qkvg_seg == 1u) ? qkvg_out.p1 : ((qkvg_seg == 2u) ? qkvg_out.p2 : qkvg_out.p3)))
        : out;
    uint32_t dst_stride   = SPLIT_QKVG ? 2048u : N;
    uint32_t n_local_base = SPLIT_QKVG ? (n0 & 2047u) : n0;

#pragma unroll
    for (uint32_t mi = 0u; mi < 2u; mi++) {
        uint32_t gr0 = m0 + mi * 16u + g;
        uint32_t gr1 = gr0 + 8u;
#pragma unroll
        for (uint32_t ni = 0u; ni < 8u; ni++) {
            uint32_t gc = n0 + ni * 8u + 2u * t;
            uint32_t dc = n_local_base + ni * 8u + 2u * t;
            if (SPLIT_QKVG || gc + 1u < N) {
                if (gr0 < M) {
                    *reinterpret_cast<uint32_t*>(dst_base + uint64_t(gr0) * dst_stride + dc) =
                        kimi::f32x2_to_bf16x2(acc[mi][ni][0], acc[mi][ni][1]);
                }
                if (gr1 < M) {
                    *reinterpret_cast<uint32_t*>(dst_base + uint64_t(gr1) * dst_stride + dc) =
                        kimi::f32x2_to_bf16x2(acc[mi][ni][2], acc[mi][ni][3]);
                }
            }
        }
    }
}

}  // namespace

bool launch_repack_mxfp8_v7(
    const uint8_t* w_l1, const uint8_t* ws_rm, Mxfp8WeightV7& dst, cudaStream_t stream)
{
    if (!w_l1 || !ws_rm || !dst.d_w || !dst.d_s || (dst.N & 7u) != 0u || (dst.K & 63u) != 0u)
        return false;
    // uint4 loads / stores on every path below (as checked by launch_repack_mxfp8_multi_v7 and the Z2B repack).
    if (((reinterpret_cast<uintptr_t>(w_l1)  & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(dst.d_w) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(dst.d_s) & 15u) != 0u))
        return false;
    // Compressed weights (--turbo W4 / W6, default-mode Z2B): rebuilt straight into the repacked layout.
    if (const int z = kimi::fused_repack_v7(w_l1, ws_rm, dst.N, dst.K, dst.d_w, dst.d_s, stream); z != 0) return z > 0;
    // Remaining turbo keys are expanded to an exact MXFP8 L1 copy first (no-op otherwise).
    if (!kimi::turbo_materialize_l1(&w_l1, &ws_rm, &dst.N, 1u, dst.K, stream)) return false;
    uint32_t P = dst.K >> 6u;
    dim3 grid((P + 7u) >> 3u, (dst.N + 127u) >> 7u);
    repack_mxfp8_v7_kernel<<<grid, 256, 0, stream>>>(w_l1, ws_rm, dst.d_w, dst.d_s, dst.N, dst.K);
    return cudaGetLastError() == cudaSuccess;
}

bool launch_dense_mxfp8_prefill_128x256(
    const uint8_t* xq, const uint8_t* xs, const Mxfp8WeightV7& w,
    __nv_bfloat16* out, uint32_t M, cudaStream_t stream)
{
    if (M == 0u || !xq || !xs || !out || !w.d_w || !w.d_s || (w.N & 7u) != 0u || (w.K & 63u) != 0u)
        return false;
    if (!ensure_smem_optin(reinterpret_cast<const void*>(dense_mxfp8_128x256_3stage_kernel<false>), sizeof(Smem128x256))) {
        return false;
    }
    uint32_t grid_m = (M + 127u) >> 7u;
    uint32_t grid_n = (w.N + 255u) >> 8u;
    QkvgSplitPtrs dummy{};
    dense_mxfp8_128x256_3stage_kernel<false><<<grid_m * grid_n, 256, sizeof(Smem128x256), stream>>>(
        xq, xs, w.d_w, w.d_s, out, dummy, M, w.N, w.K, grid_m, grid_n);
    return cudaGetLastError() == cudaSuccess;
}

bool launch_dense_mxfp8_prefill_128x256_qkvg(
    const uint8_t* xq, const uint8_t* xs, const Mxfp8WeightV7& w,
    __nv_bfloat16* q_out, __nv_bfloat16* k_out, __nv_bfloat16* v_out, __nv_bfloat16* g_out,
    uint32_t M, cudaStream_t stream)
{
    if (M == 0u || !xq || !xs || !w.d_w || !w.d_s || w.N != 8192u || (w.K & 63u) != 0u ||
        !q_out || !k_out || !v_out || !g_out) {
        return false;
    }
    if (!ensure_smem_optin(reinterpret_cast<const void*>(dense_mxfp8_128x256_3stage_kernel<true>), sizeof(Smem128x256))) {
        return false;
    }
    uint32_t grid_m = (M + 127u) >> 7u;
    uint32_t grid_n = 8192u >> 8u;
    QkvgSplitPtrs qkvg{q_out, k_out, v_out, g_out};
    dense_mxfp8_128x256_3stage_kernel<true><<<grid_m * grid_n, 256, sizeof(Smem128x256), stream>>>(
        xq, xs, w.d_w, w.d_s, nullptr, qkvg, M, 8192u, w.K, grid_m, grid_n);
    return cudaGetLastError() == cudaSuccess;
}

bool launch_dense_mxfp8_prefill_128x128(
    const uint8_t* xq, const uint8_t* xs, const Mxfp8WeightV7& w,
    __nv_bfloat16* out, uint32_t M, cudaStream_t stream)
{
    if (M == 0u || !xq || !xs || !out || !w.d_w || !w.d_s || (w.N & 7u) != 0u || (w.K & 63u) != 0u)
        return false;
    if (!ensure_smem_optin(reinterpret_cast<const void*>(dense_mxfp8_128x128_3stage_kernel), sizeof(Smem128x128))) {
        return false;
    }
    uint32_t grid_m = (M + 127u) >> 7u;
    uint32_t grid_n = (w.N + 127u) >> 7u;
    dense_mxfp8_128x128_3stage_kernel<<<grid_m * grid_n, 256, sizeof(Smem128x128), stream>>>(
        xq, xs, w.d_w, w.d_s, out, M, w.N, w.K, grid_m, grid_n);
    return cudaGetLastError() == cudaSuccess;
}

bool launch_dense_mxfp8_prefill_v7(
    const uint8_t* xq, const uint8_t* xs, const Mxfp8WeightV7& w,
    __nv_bfloat16* out, uint32_t M, cudaStream_t stream)
{
    if (w.N > 128u && M >= 256u) {
        return launch_dense_mxfp8_prefill_128x256(xq, xs, w, out, M, stream);
    }
    return launch_dense_mxfp8_prefill_128x128(xq, xs, w, out, M, stream);
}

bool launch_dense_mxfp8_l1_direct_v7(
    const uint8_t* xq, const uint8_t* xs,
    const uint8_t* w_l1, const uint8_t* ws_rm,
    __nv_bfloat16* out, uint32_t M, uint32_t N, uint32_t K, cudaStream_t stream)
{
    if (M == 0u || N == 0u || K == 0u || !xq || !xs || !w_l1 || !ws_rm || !out) return false;
    if ((N & 7u) != 0u || (K & 63u) != 0u) return false;
    if (((reinterpret_cast<uintptr_t>(xq) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(w_l1) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(out) & 3u) != 0u)) {
        return false;
    }

    // Compressed weights (--turbo W4 / W6, default-mode Z2B), M < 256: a GEMM that rebuilds them in its B producer.
    const kimi::L1GemmTarget zt{w_l1, ws_rm, out, N, N};
    if (const int z = kimi::fused_prefill_gemm(xq, xs, &zt, 1u, M, K, stream); z != 0) return z > 0;
    // Remaining turbo keys are expanded to an exact MXFP8 L1 copy first (no-op otherwise).
    if (!kimi::turbo_materialize_l1(&w_l1, &ws_rm, &N, 1u, K, stream)) return false;

    QkvgSplitPtrs dummy{};
    if (M >= 192u) {
        if (!ensure_smem_optin(reinterpret_cast<const void*>(dense_mxfp8_l1_256x128_3stage_kernel<false>),
                               sizeof(SmemL1_256x128))) {
            return false;
        }
        uint32_t grid_m = (M + 255u) >> 8u;
        uint32_t grid_n = (N + 127u) >> 7u;
        dense_mxfp8_l1_256x128_3stage_kernel<false><<<grid_m * grid_n, 256, sizeof(SmemL1_256x128), stream>>>(
            xq, xs, w_l1, ws_rm, out, dummy, M, N, K, grid_m, grid_n);
        return cudaGetLastError() == cudaSuccess;
    }

    if (!ensure_smem_optin(reinterpret_cast<const void*>(dense_mxfp8_l1_128x128_3stage_kernel<false>),
                           sizeof(SmemL1_128x128))) {
        return false;
    }
    uint32_t grid_m = (M + 127u) >> 7u;
    uint32_t grid_n = (N + 127u) >> 7u;
    dense_mxfp8_l1_128x128_3stage_kernel<false><<<grid_m * grid_n, 256, sizeof(SmemL1_128x128), stream>>>(
        xq, xs, w_l1, ws_rm, out, dummy, M, N, K, grid_m, grid_n);
    return cudaGetLastError() == cudaSuccess;
}

bool launch_dense_mxfp8_l1_direct_qkvg_v7(
    const uint8_t* xq, const uint8_t* xs,
    const uint8_t* w_qkvg, const uint8_t* s_qkvg,
    __nv_bfloat16* q_out, __nv_bfloat16* k_out, __nv_bfloat16* v_out, __nv_bfloat16* g_out,
    uint32_t M, uint32_t K, cudaStream_t stream)
{
    if (M == 0u || K == 0u || !xq || !xs || !w_qkvg || !s_qkvg || !q_out || !k_out || !v_out || !g_out) {
        return false;
    }
    if ((K & 63u) != 0u) return false;
    if (((reinterpret_cast<uintptr_t>(xq) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(w_qkvg) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(q_out) & 3u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(k_out) & 3u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(v_out) & 3u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(g_out) & 3u) != 0u)) {
        return false;
    }
    // Compressed weights (--turbo W4 / W6, default-mode Z2B), M < 256: one fused launch over the q, k, v, g blocks.
    {
        const size_t ws_blk = 2048ull * K, ss_blk = (2048ull * K) >> 5u;
        const kimi::L1GemmTarget zt[4] = {{w_qkvg, s_qkvg, q_out, 2048u, 2048u},
                                           {w_qkvg + ws_blk, s_qkvg + ss_blk, k_out, 2048u, 2048u},
                                           {w_qkvg + 2u * ws_blk, s_qkvg + 2u * ss_blk, v_out, 2048u, 2048u},
                                           {w_qkvg + 3u * ws_blk, s_qkvg + 3u * ss_blk, g_out, 2048u, 2048u}};
        if (const int z = kimi::fused_prefill_gemm(xq, xs, zt, 4u, M, K, stream); z != 0) return z > 0;
    }
    // Remaining turbo keys are expanded to an exact MXFP8 L1 copy first (no-op otherwise).
    const uint32_t qkvg_rows = 8192u;
    if (!kimi::turbo_materialize_l1(&w_qkvg, &s_qkvg, &qkvg_rows, 1u, K, stream)) return false;

    QkvgSplitPtrs qkvg{q_out, k_out, v_out, g_out};
    uint32_t grid_n = 8192u >> 7u;  // 64

    if (M >= 192u) {
        if (!ensure_smem_optin(reinterpret_cast<const void*>(dense_mxfp8_l1_256x128_3stage_kernel<true>),
                               sizeof(SmemL1_256x128))) {
            return false;
        }
        uint32_t grid_m = (M + 255u) >> 8u;
        dense_mxfp8_l1_256x128_3stage_kernel<true><<<grid_m * grid_n, 256, sizeof(SmemL1_256x128), stream>>>(
            xq, xs, w_qkvg, s_qkvg, nullptr, qkvg, M, 8192u, K, grid_m, grid_n);
        return cudaGetLastError() == cudaSuccess;
    }

    if (!ensure_smem_optin(reinterpret_cast<const void*>(dense_mxfp8_l1_128x128_3stage_kernel<true>),
                           sizeof(SmemL1_128x128))) {
        return false;
    }
    uint32_t grid_m = (M + 127u) >> 7u;
    dense_mxfp8_l1_128x128_3stage_kernel<true><<<grid_m * grid_n, 256, sizeof(SmemL1_128x128), stream>>>(
        xq, xs, w_qkvg, s_qkvg, nullptr, qkvg, M, 8192u, K, grid_m, grid_n);
    return cudaGetLastError() == cudaSuccess;
}

// ============================================================================
// 5. Multi-Segment Swizzled Repacked MXFP8 Prefill GEMM (0-ULP Bit-Exact!)
// ============================================================================
namespace {

struct Mxfp8RepackMultiParams {
    const uint8_t* w_l1[MXFP8_MULTI_MAX_SEGS];
    const uint8_t* ws_rm[MXFP8_MULTI_MAX_SEGS];
    uint2*         d_w[MXFP8_MULTI_MAX_SEGS];
    uint16_t*      d_s[MXFP8_MULTI_MAX_SEGS];
    uint32_t       N[MXFP8_MULTI_MAX_SEGS];
    uint32_t       n128_end[MXFP8_MULTI_MAX_SEGS];
    uint32_t       num_segs;
};

struct Mxfp8MultiParams {
    const uint2*    d_w[MXFP8_MULTI_MAX_SEGS];
    const uint16_t* d_s[MXFP8_MULTI_MAX_SEGS];
    __nv_bfloat16*  out[MXFP8_MULTI_MAX_SEGS];
    uint32_t        N[MXFP8_MULTI_MAX_SEGS];
    uint32_t        tn_end[MXFP8_MULTI_MAX_SEGS];
    uint32_t        num_segs;
};

__global__ __launch_bounds__(256, 4)
void repack_mxfp8_multi_v7_kernel(Mxfp8RepackMultiParams params, uint32_t K)
{
    const uint32_t gn128 = blockIdx.y;
    uint32_t seg = 0u;
    uint32_t base_n128 = 0u;
#pragma unroll
    for (uint32_t s = 0u; s < MXFP8_MULTI_MAX_SEGS; s++) {
        if (s < params.num_segs && gn128 >= params.n128_end[s]) {
            seg = s + 1u;
            base_n128 = params.n128_end[s];
        }
    }
    if (seg >= params.num_segs) return;

    const uint32_t n128  = gn128 - base_n128;
    const uint8_t* w_l1  = params.w_l1[seg];
    const uint8_t* ws_rm = params.ws_rm[seg];
    uint2*         w_v7  = params.d_w[seg];
    uint16_t*      ws_v7 = params.d_s[seg];
    const uint32_t N     = params.N[seg];

    constexpr uint32_t P_CHUNK = 8u;
    uint32_t p_base = blockIdx.x * P_CHUNK;
    uint32_t tid    = threadIdx.x;
    uint32_t warp   = tid >> 5u;
    uint32_t lane   = tid & 31u;
    uint32_t P      = K >> 6u;
    uint32_t KB     = K >> 5u;
    uint32_t N8     = N >> 3u;
    uint32_t full_n128 = N >> 7u;
    bool is_tail    = (n128 >= full_n128);
    uint32_t rem_t8 = is_tail ? (N8 & 15u) : 16u;
    uint32_t rem_n  = is_tail ? (N & 127u) : 128u;
    uint32_t p_end  = min(p_base + P_CHUNK, P);

    uint16_t* ws_blk = ws_v7 + size_t(n128) * P * 128u;
    const bool s_u4_aligned = ((KB & 15u) == 0u) && ((reinterpret_cast<uintptr_t>(ws_rm) & 15u) == 0u);
    if (tid < rem_n) {
        uint32_t gn = n128 * 128u + tid;
        if (s_u4_aligned && (p_base + P_CHUNK <= P)) {
            uint4 s16 = *reinterpret_cast<const uint4*>(ws_rm + uint64_t(gn) * KB + 2u * p_base);
            uint32_t w0 = s16.x, w1 = s16.y, w2 = s16.z, w3 = s16.w;
            ws_blk[size_t(p_base + 0u) * size_t(rem_n) + tid] = uint16_t(w0 & 0xFFFFu);
            ws_blk[size_t(p_base + 1u) * size_t(rem_n) + tid] = uint16_t(w0 >> 16u);
            ws_blk[size_t(p_base + 2u) * size_t(rem_n) + tid] = uint16_t(w1 & 0xFFFFu);
            ws_blk[size_t(p_base + 3u) * size_t(rem_n) + tid] = uint16_t(w1 >> 16u);
            ws_blk[size_t(p_base + 4u) * size_t(rem_n) + tid] = uint16_t(w2 & 0xFFFFu);
            ws_blk[size_t(p_base + 5u) * size_t(rem_n) + tid] = uint16_t(w2 >> 16u);
            ws_blk[size_t(p_base + 6u) * size_t(rem_n) + tid] = uint16_t(w3 & 0xFFFFu);
            ws_blk[size_t(p_base + 7u) * size_t(rem_n) + tid] = uint16_t(w3 >> 16u);
        } else {
            for (uint32_t p = p_base; p < p_end; p++) {
                uint8_t s0 = ws_rm[uint64_t(gn) * KB + 2u * p];
                uint8_t s1 = ws_rm[uint64_t(gn) * KB + 2u * p + 1u];
                ws_blk[size_t(p) * size_t(rem_n) + tid] = uint16_t(s0) | (uint16_t(s1) << 8u);
            }
        }
    }

    uint2* w_blk = w_v7 + size_t(n128) * P * 1024u;
    uint32_t t8_stride_elems = rem_t8 * 64u;
    uint64_t src_t8_stride   = uint64_t(K) * 8u;
    uint32_t g   = lane >> 2u;
    uint32_t seg_l = lane & 3u;

    for (uint32_t p = p_base; p < p_end; p++) {
        uint2* dst_p = w_blk + size_t(p) * t8_stride_elems;
#pragma unroll
        for (uint32_t pass = 0u; pass < 2u; pass++) {
            uint32_t t8 = warp + pass * 8u;
            if (t8 < rem_t8) {
                uint4 raw = *reinterpret_cast<const uint4*>(
                    w_l1 + uint64_t(n128 * 16u + t8) * src_t8_stride + uint64_t(p) * 512u + uint64_t(lane) * 16u);
                uint32_t src_k0 = (g << 2u) | (seg_l & 1u);
                uint32_t src_k1 = (g << 2u) | (2u + (seg_l & 1u));
                uint32_t x0 = __shfl_sync(0xFFFFFFFFu, raw.x, src_k0);
                uint32_t y0 = __shfl_sync(0xFFFFFFFFu, raw.y, src_k0);
                uint32_t z0 = __shfl_sync(0xFFFFFFFFu, raw.z, src_k0);
                uint32_t w0 = __shfl_sync(0xFFFFFFFFu, raw.w, src_k0);
                uint32_t x1 = __shfl_sync(0xFFFFFFFFu, raw.x, src_k1);
                uint32_t y1 = __shfl_sync(0xFFFFFFFFu, raw.y, src_k1);
                uint32_t z1 = __shfl_sync(0xFFFFFFFFu, raw.z, src_k1);
                uint32_t w1 = __shfl_sync(0xFFFFFFFFu, raw.w, src_k1);
                uint32_t kb0_0 = (seg_l < 2u) ? x0 : z0;
                uint32_t kb0_1 = (seg_l < 2u) ? y0 : w0;
                uint32_t kb1_0 = (seg_l < 2u) ? x1 : z1;
                uint32_t kb1_1 = (seg_l < 2u) ? y1 : w1;

                uint32_t partner = lane ^ 1u;
                uint32_t o0 = __shfl_sync(0xFFFFFFFFu, kb0_0, partner);
                uint32_t o1 = __shfl_sync(0xFFFFFFFFu, kb0_1, partner);
                uint32_t q0 = __shfl_sync(0xFFFFFFFFu, kb1_0, partner);
                uint32_t q1 = __shfl_sync(0xFFFFFFFFu, kb1_1, partner);
                if ((lane & 1u) == 0u) {
                    uint4* d_u4 = reinterpret_cast<uint4*>(dst_p + t8 * 64u);
                    d_u4[lane >> 1u]         = make_uint4(kb0_0, kb0_1, o0, o1);
                    d_u4[16u + (lane >> 1u)] = make_uint4(kb1_0, kb1_1, q0, q1);
                }
            }
        }
    }
}

__global__ __launch_bounds__(256, 1)
void dense_mxfp8_128x256_multi_3stage_kernel(
    const uint8_t* __restrict__ xq,
    const uint8_t* __restrict__ xs,
    Mxfp8MultiParams params,
    uint32_t M, uint32_t K,
    uint32_t grid_m, uint32_t total_grid_n)
{
    constexpr uint32_t GROUP_M = 8u;
    uint32_t bid = blockIdx.x;
    uint32_t group_tiles = GROUP_M * total_grid_n;
    uint32_t group_id = bid / group_tiles;
    uint32_t first_m  = group_id * GROUP_M;
    uint32_t g_m      = min(GROUP_M, grid_m - first_m);
    uint32_t in_grp   = bid - group_id * group_tiles;
    uint32_t tm       = first_m + (in_grp % g_m);
    uint32_t tn_glob  = in_grp / g_m;
    if (tm >= grid_m || tn_glob >= total_grid_n) return;

    uint32_t seg = 0u;
    uint32_t tn_base = 0u;
#pragma unroll
    for (uint32_t s = 0u; s < MXFP8_MULTI_MAX_SEGS; s++) {
        if (s < params.num_segs && tn_glob >= params.tn_end[s]) {
            seg = s + 1u;
            tn_base = params.tn_end[s];
        }
    }
    if (seg >= params.num_segs) return;

    const uint32_t  tn    = tn_glob - tn_base;
    const uint2*    w_v7  = params.d_w[seg];
    const uint16_t* ws_v7 = params.d_s[seg];
    __nv_bfloat16*  out   = params.out[seg];
    const uint32_t  N     = params.N[seg];

    extern __shared__ uint8_t smem_raw[];
    Smem128x256& sm = *reinterpret_cast<Smem128x256*>(smem_raw);

    uint32_t tid  = threadIdx.x;
    uint32_t warp = tid >> 5u;
    uint32_t lane = tid & 31u;
    uint32_t wy   = warp >> 2u;
    uint32_t wx   = warp & 3u;
    uint32_t g    = lane >> 2u;
    uint32_t t    = lane & 3u;
    bool odd      = (lane & 1u) != 0u;

    uint32_t m_cta  = tm * 128u;
    uint32_t n_cta  = tn * 256u;
    uint32_t m0     = m_cta + wy * 64u;
    uint32_t n0     = n_cta + wx * 64u;
    uint32_t n128_0 = tn * 2u;
    uint32_t n128_1 = n128_0 + 1u;

    uint32_t P  = K >> 6u;
    uint32_t KB = K >> 5u;

    uint32_t full_n128 = N >> 7u;
    uint32_t tail_t8   = (N >> 3u) & 15u;
    uint32_t tail_n    = N & 127u;
    auto n128_info = [&](uint32_t idx128, uint32_t& r_u4, uint32_t& r_n, bool& valid, bool& full) {
        if (idx128 < full_n128) {
            valid = true; full = true; r_u4 = 512u; r_n = 128u;
        } else if (idx128 == full_n128 && tail_t8 > 0u) {
            valid = true; full = false; r_u4 = tail_t8 * 32u; r_n = tail_n;
        } else {
            valid = false; full = false; r_u4 = 0u; r_n = 0u;
        }
    };
    uint32_t r0_u4, r0_n, r1_u4, r1_n;
    bool v0, f0, v1, f1;
    n128_info(n128_0, r0_u4, r0_n, v0, f0);
    n128_info(n128_1, r1_u4, r1_n, v1, f1);

    const uint4*    w_blk0  = v0 ? (reinterpret_cast<const uint4*>(w_v7) + size_t(n128_0) * P * 512u) : nullptr;
    const uint4*    w_blk1  = v1 ? (reinterpret_cast<const uint4*>(w_v7) + size_t(n128_1) * P * 512u) : nullptr;
    const uint16_t* ws_blk0 = v0 ? (ws_v7 + size_t(n128_0) * P * 128u) : nullptr;
    const uint16_t* ws_blk1 = v1 ? (ws_v7 + size_t(n128_1) * P * 128u) : nullptr;

    const bool sa_u4 = ((KB & 15u) == 0u) && ((reinterpret_cast<uintptr_t>(xs) & 15u) == 0u);
    const uint4 pad_sa = make_uint4(0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
    auto load_scales_a_16 = [&](uint32_t p_base) {
        uint32_t k0      = p_base * 2u;
        uint32_t rem     = (KB > k0) ? (KB - k0) : 0u;
        uint32_t r_local = tid >> 1u;
        uint32_t c_half  = (tid & 1u) * 16u;
        if (sa_u4 && rem >= 32u) {
            uint32_t gr = m_cta + r_local;
            *reinterpret_cast<uint4*>(&sm.sa[r_local][c_half >> 1u]) =
                (gr < M) ? *reinterpret_cast<const uint4*>(xs + uint64_t(gr) * KB + k0 + c_half) : pad_sa;
        } else if (tid < 128u) {
            uint32_t gr = m_cta + tid;
            for (uint32_t s = 0u; s < 16u; s++) {
                uint32_t idx = k0 + 2u * s;
                uint8_t s0 = (gr < M && idx < KB)      ? xs[uint64_t(gr) * KB + idx]      : 127u;
                uint8_t s1 = (gr < M && idx + 1u < KB) ? xs[uint64_t(gr) * KB + idx + 1u] : 127u;
                sm.sa[tid][s] = uint16_t(s0) | (uint16_t(s1) << 8u);
            }
        }
    };

    float acc[4][8][4];
#pragma unroll
    for (int mi = 0; mi < 4; mi++)
#pragma unroll
        for (int ni = 0; ni < 8; ni++)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    auto load_stage = [&](uint32_t st, uint32_t p) {
#pragma unroll
        for (uint32_t c = 0u; c < 2u; c++) {
            uint32_t idx = tid + c * 256u;
            uint32_t r   = idx >> 2u;
            uint32_t seg_a = idx & 3u;
            uint32_t swz = seg_a ^ (r & 3u);
            uint32_t gr  = m_cta + r;
            if (gr < M) {
                kimi::cp_async16(&sm.a[st][r][swz * 16u], xq + uint64_t(gr) * K + uint64_t(p) * 64u + seg_a * 16u);
            } else {
                *reinterpret_cast<uint4*>(&sm.a[st][r][swz * 16u]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        uint4* dst_b0 = reinterpret_cast<uint4*>(&sm.b[st][0][0][0]);
        uint4* dst_b1 = reinterpret_cast<uint4*>(&sm.b[st][16][0][0]);
        if (f0) {
            const uint4* src_b0 = w_blk0 + size_t(p) * 512u;
            kimi::cp_async16(dst_b0 + tid,        src_b0 + tid);
            kimi::cp_async16(dst_b0 + tid + 256u, src_b0 + tid + 256u);
        } else if (v0) {
            const uint4* src_b0 = w_blk0 + size_t(p) * r0_u4;
            if (tid < r0_u4)        kimi::cp_async16(dst_b0 + tid, src_b0 + tid);
            else                    dst_b0[tid] = make_uint4(0u, 0u, 0u, 0u);
            if (tid + 256u < r0_u4) kimi::cp_async16(dst_b0 + tid + 256u, src_b0 + tid + 256u);
            else                    dst_b0[tid + 256u] = make_uint4(0u, 0u, 0u, 0u);
        }
        if (f1) {
            const uint4* src_b1 = w_blk1 + size_t(p) * 512u;
            kimi::cp_async16(dst_b1 + tid,        src_b1 + tid);
            kimi::cp_async16(dst_b1 + tid + 256u, src_b1 + tid + 256u);
        } else if (v1) {
            const uint4* src_b1 = w_blk1 + size_t(p) * r1_u4;
            if (tid < r1_u4)        kimi::cp_async16(dst_b1 + tid, src_b1 + tid);
            else                    dst_b1[tid] = make_uint4(0u, 0u, 0u, 0u);
            if (tid + 256u < r1_u4) kimi::cp_async16(dst_b1 + tid + 256u, src_b1 + tid + 256u);
            else                    dst_b1[tid + 256u] = make_uint4(0u, 0u, 0u, 0u);
        } else {
            dst_b1[tid]        = make_uint4(0u, 0u, 0u, 0u);
            dst_b1[tid + 256u] = make_uint4(0u, 0u, 0u, 0u);
        }

        if (tid < 16u) {
            uint32_t c0 = tid * 8u;
            if (c0 < r0_n) kimi::cp_async16(&sm.sb[st][c0], ws_blk0 + size_t(p) * r0_n + c0);
            else           *reinterpret_cast<uint4*>(&sm.sb[st][c0]) = make_uint4(0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
        } else if (tid < 32u) {
            uint32_t c0 = (tid - 16u) * 8u;
            if (c0 < r1_n) kimi::cp_async16(&sm.sb[st][128u + c0], ws_blk1 + size_t(p) * r1_n + c0);
            else           *reinterpret_cast<uint4*>(&sm.sb[st][128u + c0]) = make_uint4(0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
        }
        kimi::cp_async_commit();
    };

    uint32_t seg0 = t & 1u;
    uint32_t seg1 = 2u + (t & 1u);
    uint32_t h8   = (t >> 1u) * 8u;

    load_scales_a_16(0u);
    load_stage(0u, 0u);
    if (P > 1u) load_stage(1u, 1u);
    if (P > 1u) kimi::cp_async_wait<1>();
    else        kimi::cp_async_wait<0>();
    __syncthreads();

    uint32_t cur  = 0u;
    uint32_t nxt2 = 2u;
    uint32_t t8_base = wx * 8u;

    for (uint32_t p = 0u; p < P; p++) {
        uint32_t ps = p & 15u;
        if (ps == 0u && p > 0u) {
            load_scales_a_16(p);
            __syncthreads();
        }
        if (p + 2u < P) {
            load_stage(nxt2, p + 2u);
        }

        uint2 a0[4], a1[4];
        uint32_t sfa[4];
#pragma unroll
        for (uint32_t mi = 0u; mi < 4u; mi++) {
            uint32_t r0 = wy * 64u + mi * 16u + g;
            uint32_t r1 = r0 + 8u;
            a0[mi] = *reinterpret_cast<const uint2*>(&sm.a[cur][r0][((seg0 ^ (r0 & 3u)) << 4u) + h8]);
            a1[mi] = *reinterpret_cast<const uint2*>(&sm.a[cur][r1][((seg0 ^ (r1 & 3u)) << 4u) + h8]);
            sfa[mi] = uint32_t(sm.sa[odd ? r1 : r0][ps] & 0xFFu);
        }

        uint2    b_cur = sm.b[cur][t8_base][0][lane];
        uint32_t s_cur = uint32_t(sm.sb[cur][t8_base * 8u + g] & 0xFFu);
#pragma unroll
        for (uint32_t ni = 0u; ni < 8u; ni++) {
            uint2 b_nxt{};
            uint32_t s_nxt = 0u;
            if (ni + 1u < 8u) {
                uint32_t t8n = t8_base + ni + 1u;
                b_nxt = sm.b[cur][t8n][0][lane];
                s_nxt = uint32_t(sm.sb[cur][t8n * 8u + g] & 0xFFu);
            }
#pragma unroll
            for (uint32_t mi = 0u; mi < 4u; mi++) {
                kimi::mma_mxfp8_m16n8k32(acc[mi][ni], a0[mi].x, a1[mi].x, a0[mi].y, a1[mi].y,
                                         b_cur.x, b_cur.y, sfa[mi], s_cur);
            }
            b_cur = b_nxt;
            s_cur = s_nxt;
        }

#pragma unroll
        for (uint32_t mi = 0u; mi < 4u; mi++) {
            uint32_t r0 = wy * 64u + mi * 16u + g;
            uint32_t r1 = r0 + 8u;
            a0[mi] = *reinterpret_cast<const uint2*>(&sm.a[cur][r0][((seg1 ^ (r0 & 3u)) << 4u) + h8]);
            a1[mi] = *reinterpret_cast<const uint2*>(&sm.a[cur][r1][((seg1 ^ (r1 & 3u)) << 4u) + h8]);
            sfa[mi] = uint32_t(sm.sa[odd ? r1 : r0][ps] >> 8u);
        }

        b_cur = sm.b[cur][t8_base][1][lane];
        s_cur = uint32_t(sm.sb[cur][t8_base * 8u + g] >> 8u);
#pragma unroll
        for (uint32_t ni = 0u; ni < 8u; ni++) {
            uint2 b_nxt{};
            uint32_t s_nxt = 0u;
            if (ni + 1u < 8u) {
                uint32_t t8n = t8_base + ni + 1u;
                b_nxt = sm.b[cur][t8n][1][lane];
                s_nxt = uint32_t(sm.sb[cur][t8n * 8u + g] >> 8u);
            }
#pragma unroll
            for (uint32_t mi = 0u; mi < 4u; mi++) {
                kimi::mma_mxfp8_m16n8k32(acc[mi][ni], a0[mi].x, a1[mi].x, a0[mi].y, a1[mi].y,
                                         b_cur.x, b_cur.y, sfa[mi], s_cur);
            }
            b_cur = b_nxt;
            s_cur = s_nxt;
        }

        if (p + 2u < P) {
            kimi::cp_async_wait<1>();
        } else if (p + 1u < P) {
            kimi::cp_async_wait<0>();
        }
        if (p + 1u < P) __syncthreads();
        cur  = (cur  == 2u) ? 0u : (cur  + 1u);
        nxt2 = (nxt2 == 2u) ? 0u : (nxt2 + 1u);
    }

#pragma unroll
    for (uint32_t mi = 0u; mi < 4u; mi++) {
        uint32_t gr0 = m0 + mi * 16u + g;
        uint32_t gr1 = gr0 + 8u;
#pragma unroll
        for (uint32_t ni = 0u; ni < 8u; ni++) {
            uint32_t gc = n0 + ni * 8u + 2u * t;
            if (gc + 1u < N) {
                if (gr0 < M) {
                    *reinterpret_cast<uint32_t*>(out + uint64_t(gr0) * N + gc) =
                        kimi::f32x2_to_bf16x2(acc[mi][ni][0], acc[mi][ni][1]);
                }
                if (gr1 < M) {
                    *reinterpret_cast<uint32_t*>(out + uint64_t(gr1) * N + gc) =
                        kimi::f32x2_to_bf16x2(acc[mi][ni][2], acc[mi][ni][3]);
                }
            }
        }
    }
}

__global__ __launch_bounds__(256, 2)
void dense_mxfp8_128x128_multi_3stage_kernel(
    const uint8_t* __restrict__ xq,
    const uint8_t* __restrict__ xs,
    Mxfp8MultiParams params,
    uint32_t M, uint32_t K,
    uint32_t grid_m, uint32_t total_grid_n)
{
    constexpr uint32_t GROUP_M = 8u;
    uint32_t bid = blockIdx.x;
    uint32_t group_tiles = GROUP_M * total_grid_n;
    uint32_t group_id = bid / group_tiles;
    uint32_t first_m  = group_id * GROUP_M;
    uint32_t g_m      = min(GROUP_M, grid_m - first_m);
    uint32_t in_grp   = bid - group_id * group_tiles;
    uint32_t tm       = first_m + (in_grp % g_m);
    uint32_t tn_glob  = in_grp / g_m;
    if (tm >= grid_m || tn_glob >= total_grid_n) return;

    uint32_t seg = 0u;
    uint32_t tn_base = 0u;
#pragma unroll
    for (uint32_t s = 0u; s < MXFP8_MULTI_MAX_SEGS; s++) {
        if (s < params.num_segs && tn_glob >= params.tn_end[s]) {
            seg = s + 1u;
            tn_base = params.tn_end[s];
        }
    }
    if (seg >= params.num_segs) return;

    const uint32_t  tn    = tn_glob - tn_base;
    const uint2*    w_v7  = params.d_w[seg];
    const uint16_t* ws_v7 = params.d_s[seg];
    __nv_bfloat16*  out   = params.out[seg];
    const uint32_t  N     = params.N[seg];

    extern __shared__ uint8_t smem_raw[];
    Smem128x128& sm = *reinterpret_cast<Smem128x128*>(smem_raw);

    uint32_t tid  = threadIdx.x;
    uint32_t warp = tid >> 5u;
    uint32_t lane = tid & 31u;
    uint32_t wy   = warp >> 1u;
    uint32_t wx   = warp & 1u;
    uint32_t g    = lane >> 2u;
    uint32_t t    = lane & 3u;
    bool odd      = (lane & 1u) != 0u;

    uint32_t m_cta = tm * 128u;
    uint32_t n_cta = tn * 128u;
    uint32_t m0    = m_cta + wy * 32u;
    uint32_t n0    = n_cta + wx * 64u;

    uint32_t P  = K >> 6u;
    uint32_t KB = K >> 5u;

    uint32_t full_n128 = N >> 7u;
    bool is_tail    = (tn >= full_n128);
    uint32_t rem_t8 = is_tail ? ((N >> 3u) & 15u) : 16u;
    uint32_t rem_n  = is_tail ? (N & 127u) : 128u;
    uint32_t rem_u4 = rem_t8 * 32u;

    const uint4*    w_blk  = reinterpret_cast<const uint4*>(w_v7) + size_t(tn) * P * 512u;
    const uint16_t* ws_blk = ws_v7 + size_t(tn) * P * 128u;

    float acc[2][8][4];
#pragma unroll
    for (int mi = 0; mi < 2; mi++)
#pragma unroll
        for (int ni = 0; ni < 8; ni++)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    auto load_stage = [&](uint32_t st, uint32_t p) {
#pragma unroll
        for (uint32_t c = 0u; c < 2u; c++) {
            uint32_t idx = tid + c * 256u;
            uint32_t r   = idx >> 2u;
            uint32_t seg_a = idx & 3u;
            uint32_t swz = seg_a ^ (r & 3u);
            uint32_t gr  = m_cta + r;
            if (gr < M) {
                kimi::cp_async16(&sm.a[st][r][swz * 16u], xq + uint64_t(gr) * K + uint64_t(p) * 64u + seg_a * 16u);
            } else {
                *reinterpret_cast<uint4*>(&sm.a[st][r][swz * 16u]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        const uint4* src_b = w_blk + size_t(p) * rem_u4;
        uint4* dst_b = reinterpret_cast<uint4*>(&sm.b[st][0][0][0]);
        if (!is_tail) {
            kimi::cp_async16(dst_b + tid,        src_b + tid);
            kimi::cp_async16(dst_b + tid + 256u, src_b + tid + 256u);
        } else {
            if (tid < rem_u4)        kimi::cp_async16(dst_b + tid, src_b + tid);
            else                     dst_b[tid] = make_uint4(0u, 0u, 0u, 0u);
            if (tid + 256u < rem_u4) kimi::cp_async16(dst_b + tid + 256u, src_b + tid + 256u);
            else                     dst_b[tid + 256u] = make_uint4(0u, 0u, 0u, 0u);
        }

        if (tid < 16u) {
            uint32_t c0 = tid * 8u;
            if (c0 < rem_n) kimi::cp_async16(&sm.sb[st][c0], ws_blk + size_t(p) * rem_n + c0);
            else            *reinterpret_cast<uint4*>(&sm.sb[st][c0]) = make_uint4(0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
        } else if (tid >= 128u) {
            uint32_t r  = tid - 128u;
            uint32_t gr = m_cta + r;
            if (gr < M) {
                uint8_t s0 = xs[uint64_t(gr) * KB + 2u * p];
                uint8_t s1 = xs[uint64_t(gr) * KB + 2u * p + 1u];
                sm.sa[st][r] = uint16_t(s0) | (uint16_t(s1) << 8u);
            } else {
                sm.sa[st][r] = uint16_t(0x7F7Fu);
            }
        }
        kimi::cp_async_commit();
    };

    uint32_t seg0 = t & 1u;
    uint32_t seg1 = 2u + (t & 1u);
    uint32_t h8   = (t >> 1u) * 8u;

    load_stage(0u, 0u);
    if (P > 1u) load_stage(1u, 1u);
    if (P > 1u) kimi::cp_async_wait<1>();
    else        kimi::cp_async_wait<0>();
    __syncthreads();

    uint32_t cur  = 0u;
    uint32_t nxt2 = 2u;
    uint32_t t8_base = wx * 8u;

    for (uint32_t p = 0u; p < P; p++) {
        if (p + 2u < P) load_stage(nxt2, p + 2u);

        {
            uint2 a0[2], a1[2];
            uint32_t sfa[2];
#pragma unroll
            for (uint32_t mi = 0u; mi < 2u; mi++) {
                uint32_t r0 = wy * 32u + mi * 16u + g;
                uint32_t r1 = r0 + 8u;
                a0[mi] = *reinterpret_cast<const uint2*>(&sm.a[cur][r0][((seg0 ^ (r0 & 3u)) << 4u) + h8]);
                a1[mi] = *reinterpret_cast<const uint2*>(&sm.a[cur][r1][((seg0 ^ (r1 & 3u)) << 4u) + h8]);
                sfa[mi] = uint32_t(sm.sa[cur][odd ? r1 : r0] & 0xFFu);
            }
#pragma unroll
            for (uint32_t ni = 0u; ni < 8u; ni++) {
                uint32_t t8 = t8_base + ni;
                uint2 b0 = sm.b[cur][t8][0][lane];
                uint32_t sfb = uint32_t(sm.sb[cur][t8 * 8u + g] & 0xFFu);
#pragma unroll
                for (uint32_t mi = 0u; mi < 2u; mi++) {
                    kimi::mma_mxfp8_m16n8k32(acc[mi][ni], a0[mi].x, a1[mi].x, a0[mi].y, a1[mi].y,
                                             b0.x, b0.y, sfa[mi], sfb);
                }
            }
        }
        {
            uint2 a0[2], a1[2];
            uint32_t sfa[2];
#pragma unroll
            for (uint32_t mi = 0u; mi < 2u; mi++) {
                uint32_t r0 = wy * 32u + mi * 16u + g;
                uint32_t r1 = r0 + 8u;
                a0[mi] = *reinterpret_cast<const uint2*>(&sm.a[cur][r0][((seg1 ^ (r0 & 3u)) << 4u) + h8]);
                a1[mi] = *reinterpret_cast<const uint2*>(&sm.a[cur][r1][((seg1 ^ (r1 & 3u)) << 4u) + h8]);
                sfa[mi] = uint32_t(sm.sa[cur][odd ? r1 : r0] >> 8u);
            }
#pragma unroll
            for (uint32_t ni = 0u; ni < 8u; ni++) {
                uint32_t t8 = t8_base + ni;
                uint2 b1 = sm.b[cur][t8][1][lane];
                uint32_t sfb = uint32_t(sm.sb[cur][t8 * 8u + g] >> 8u);
#pragma unroll
                for (uint32_t mi = 0u; mi < 2u; mi++) {
                    kimi::mma_mxfp8_m16n8k32(acc[mi][ni], a0[mi].x, a1[mi].x, a0[mi].y, a1[mi].y,
                                             b1.x, b1.y, sfa[mi], sfb);
                }
            }
        }

        if (p + 2u < P)      kimi::cp_async_wait<1>();
        else if (p + 1u < P) kimi::cp_async_wait<0>();
        if (p + 1u < P) __syncthreads();
        cur  = (cur  == 2u) ? 0u : (cur  + 1u);
        nxt2 = (nxt2 == 2u) ? 0u : (nxt2 + 1u);
    }

#pragma unroll
    for (uint32_t mi = 0u; mi < 2u; mi++) {
        uint32_t gr0 = m0 + mi * 16u + g;
        uint32_t gr1 = gr0 + 8u;
#pragma unroll
        for (uint32_t ni = 0u; ni < 8u; ni++) {
            uint32_t gc = n0 + ni * 8u + 2u * t;
            if (gc + 1u < N) {
                if (gr0 < M) {
                    *reinterpret_cast<uint32_t*>(out + uint64_t(gr0) * N + gc) =
                        kimi::f32x2_to_bf16x2(acc[mi][ni][0], acc[mi][ni][1]);
                }
                if (gr1 < M) {
                    *reinterpret_cast<uint32_t*>(out + uint64_t(gr1) * N + gc) =
                        kimi::f32x2_to_bf16x2(acc[mi][ni][2], acc[mi][ni][3]);
                }
            }
        }
    }
}

}  // namespace

bool launch_repack_mxfp8_multi_v7(
    const Mxfp8RepackSeg* segs, uint32_t num_segs, uint32_t K, cudaStream_t stream)
{
    if (!segs || num_segs == 0u || num_segs > MXFP8_MULTI_MAX_SEGS || K == 0u || (K & 63u) != 0u) {
        return false;
    }
    Mxfp8RepackMultiParams params{};
    params.num_segs = num_segs;
    uint64_t total_n128 = 0ull;
    for (uint32_t s = 0u; s < num_segs; s++) {
        if (!segs[s].w_l1 || !segs[s].ws_rm || !segs[s].d_w || !segs[s].d_s ||
            segs[s].N == 0u || (segs[s].N & 7u) != 0u ||
            ((reinterpret_cast<uintptr_t>(segs[s].w_l1) & 15u) != 0u) ||
            ((reinterpret_cast<uintptr_t>(segs[s].d_w)  & 15u) != 0u) ||
            ((reinterpret_cast<uintptr_t>(segs[s].d_s)  & 15u) != 0u)) {
            return false;
        }
        total_n128 += (uint64_t(segs[s].N) + 127ull) >> 7u;
        if (total_n128 > 65535ull) return false;
        params.w_l1[s]     = segs[s].w_l1;
        params.ws_rm[s]    = segs[s].ws_rm;
        params.d_w[s]      = segs[s].d_w;
        params.d_s[s]      = segs[s].d_s;
        params.N[s]        = segs[s].N;
        params.n128_end[s] = static_cast<uint32_t>(total_n128);
    }
    if (total_n128 == 0ull) return false;
    // Compressed segments (--turbo W4 / W6, default-mode Z2B) are rebuilt straight into their repacked layout; the
    // rest are repacked below.
    uint32_t keep = 0u;
    total_n128 = 0ull;
    for (uint32_t s = 0u; s < num_segs; s++) {
        const int z = kimi::fused_repack_v7(segs[s].w_l1, segs[s].ws_rm, segs[s].N, K, segs[s].d_w, segs[s].d_s,
                                            stream);
        if (z < 0) return false;
        if (z > 0) continue;
        params.w_l1[keep]  = segs[s].w_l1;
        params.ws_rm[keep] = segs[s].ws_rm;
        params.d_w[keep]   = segs[s].d_w;
        params.d_s[keep]   = segs[s].d_s;
        params.N[keep]     = segs[s].N;
        total_n128 += (uint64_t(segs[s].N) + 127ull) >> 7u;
        params.n128_end[keep] = static_cast<uint32_t>(total_n128);
        keep++;
    }
    params.num_segs = keep;
    if (keep == 0u) return true;
    // Remaining turbo keys are expanded to exact MXFP8 L1 copies first (no-op otherwise).
    if (!kimi::turbo_materialize_l1(params.w_l1, params.ws_rm, params.N, keep, K, stream)) return false;
    uint64_t P      = uint64_t(K) >> 6u;
    uint64_t grid_x = (P + 7ull) >> 3u;
    if (grid_x == 0ull || grid_x > 0x7FFFFFFFull) return false;
    dim3 grid(static_cast<uint32_t>(grid_x), static_cast<uint32_t>(total_n128));
    repack_mxfp8_multi_v7_kernel<<<grid, 256, 0, stream>>>(params, K);
    return cudaGetLastError() == cudaSuccess;
}

bool launch_dense_mxfp8_multi_v7(
    const uint8_t* xq, const uint8_t* xs,
    const Mxfp8MultiSeg* segs, uint32_t num_segs,
    uint32_t M, uint32_t K, cudaStream_t stream)
{
#if KIMI_PREFILL_DOWN_OWNER_ROWS
    return launch_dense_mxfp8_multi_v7(xq, xs, segs, num_segs, M, K, stream, M);
}

bool launch_dense_mxfp8_multi_v7(
    const uint8_t* xq, const uint8_t* xs, const Mxfp8MultiSeg* segs, uint32_t num_segs,
    uint32_t M, uint32_t K, cudaStream_t stream, uint32_t grid_rows)
{
    if (grid_rows < M) return false;
#else
    const uint32_t grid_rows = M;
#endif
    if (M == 0u || K == 0u || (K & 63u) != 0u || !xq || !xs || !segs ||
        num_segs == 0u || num_segs > MXFP8_MULTI_MAX_SEGS) {
        return false;
    }
    if ((reinterpret_cast<uintptr_t>(xq) & 15u) != 0u) return false;

    uint32_t max_N = 0u;
    for (uint32_t s = 0u; s < num_segs; s++) {
        if (!segs[s].d_w || !segs[s].d_s || !segs[s].out ||
            segs[s].N == 0u || (segs[s].N & 7u) != 0u ||
            ((reinterpret_cast<uintptr_t>(segs[s].d_w) & 15u) != 0u) ||
            ((reinterpret_cast<uintptr_t>(segs[s].d_s) & 15u) != 0u) ||
            ((reinterpret_cast<uintptr_t>(segs[s].out) & 3u) != 0u)) {
            return false;
        }
        if (segs[s].N > max_N) max_N = segs[s].N;
    }

    const bool use_256 = (max_N > 128u && grid_rows >= 256u);
    Mxfp8MultiParams params{};
    params.num_segs = num_segs;
    uint64_t total_grid_n64 = 0ull;
    for (uint32_t s = 0u; s < num_segs; s++) {
        total_grid_n64 += use_256
            ? ((uint64_t(segs[s].N) + 255ull) >> 8u)
            : ((uint64_t(segs[s].N) + 127ull) >> 7u);
        if (total_grid_n64 > 0x7FFFFFFFull) return false;
        params.d_w[s]    = segs[s].d_w;
        params.d_s[s]    = segs[s].d_s;
        params.out[s]    = segs[s].out;
        params.N[s]      = segs[s].N;
        params.tn_end[s] = static_cast<uint32_t>(total_grid_n64);
    }
    if (total_grid_n64 == 0ull) return false;

    const uint64_t grid_m64  = (uint64_t(grid_rows) + 127ull) >> 7u;
    const uint64_t grid_tot  = grid_m64 * total_grid_n64;
    if (grid_m64 == 0ull || grid_m64 > 0x7FFFFFFFull || grid_tot == 0ull || grid_tot > 0x7FFFFFFFull) {
        return false;
    }
    const uint32_t grid_m       = static_cast<uint32_t>(grid_m64);
    const uint32_t total_grid_n = static_cast<uint32_t>(total_grid_n64);
    const uint32_t grid_blocks  = static_cast<uint32_t>(grid_tot);

    if (use_256) {
        if (!ensure_smem_optin(reinterpret_cast<const void*>(dense_mxfp8_128x256_multi_3stage_kernel),
                               sizeof(Smem128x256))) {
            return false;
        }
        dense_mxfp8_128x256_multi_3stage_kernel<<<grid_blocks, 256, sizeof(Smem128x256), stream>>>(
            xq, xs, params, M, K, grid_m, total_grid_n);
        return cudaGetLastError() == cudaSuccess;
    }

    if (!ensure_smem_optin(reinterpret_cast<const void*>(dense_mxfp8_128x128_multi_3stage_kernel),
                           sizeof(Smem128x128))) {
        return false;
    }
    dense_mxfp8_128x128_multi_3stage_kernel<<<grid_blocks, 256, sizeof(Smem128x128), stream>>>(
        xq, xs, params, M, K, grid_m, total_grid_n);
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace kimi_v7
