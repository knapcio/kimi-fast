// moe_prefill_v7.cu — Zero-Host-Sync Wave-2 Fused FC1 + BM=128 Double-Buffered L2 Down & Scatter
// 100% Bit-Exact Deterministic Ascending-Expert Trellis k1p5 MoE Prefill (sm_121a, 0 B spills, M = 1..4096!)
#include "moe_prefill_v7.cuh"
#include "../include/kimi_ptx.cuh"

#include <cstdlib>

namespace kimi_v7 {

static constexpr uint32_t OFF_GATE_CODES = 0u;
static constexpr uint32_t OFF_UP_CODES   = KIMI_EXPERT_CODES_BYTES;
static constexpr uint32_t OFF_DOWN_CODES = 2u * KIMI_EXPERT_CODES_BYTES;
static constexpr uint32_t OFF_SCALES_F16 = 3u * KIMI_EXPERT_CODES_BYTES;

static constexpr uint32_t SC_GATE_SU = 0u;
static constexpr uint32_t SC_GATE_SV = 3584u;
static constexpr uint32_t SC_UP_SU   = 3584u + 512u;
static constexpr uint32_t SC_UP_SV   = 3584u + 512u + 3584u;
static constexpr uint32_t SC_DOWN_SU = 3584u + 512u + 3584u + 512u;
static constexpr uint32_t SC_DOWN_SV = 3584u + 512u + 3584u + 512u + 512u;

static constexpr uint32_t L2_OB_STEP    = 4u;     // 512 cols per L2 pass (7 passes = 28 ob = 3584 cols)
static constexpr uint32_t L2_OB_PASSES  = 7u;
static constexpr uint32_t L2_SB_MAX_CAP = 65536u; // Keep single super-batch when ext_tile_out fits (7 scatter passes total; standalone clamps to sc.tile_out_rows=8192)
static constexpr uint32_t MAX_WORK_CTRS = 1u + L2_OB_PASSES * MOE_V7_MAX_TILES; // 9,857 uint32 (safe for any sb_cap>=128)

static constexpr uint32_t FC1_L2_KEEP_BIT       = 0x80000000u;
static constexpr uint32_t FC1_EID_MASK          = 0x7FFFFFFFu;
static constexpr float    Q14_17_SCALE          = 131072.0f;               // 2^17 (exact power of 2)
static constexpr float    Q14_17_INV_SCALE      = 1.0f / 131072.0f;        // 2^-17 (exact power of 2)
static constexpr float    Q14_17_MAX_PER_EXPERT = 1023.0f;                 // 16*1023*2^17 < INT32_MAX
static constexpr uint64_t L2_ACC_F32_BUDGET     = 8ull * 1024ull * 1024ull;  // 8 MiB slice (ob_step=4 at M=4096 -> L2-hot on GB10 24 MiB L2)
static constexpr uint64_t L2_POSTWHT_F32_BUDGET = 16ull * 1024ull * 1024ull; // 16 MiB slice (max ob_cnt=8 at M=4096 <= 24 MiB GB10 L2)
static constexpr uint32_t MOE_V7_SIGN_META_SUB  = 9215u;                     // Reserved tail subtile in down_pre_btab slice 0 (max active subtiles <= 8976 < 9215 -> 0 B extra VRAM!)

size_t MoeV7Scratch::calc_total_bytes(bool alloc_tile_out, uint32_t sb_rows) {
    size_t meta = size_t(MOE_V7_MAX_PAIRS) * (2ull * sizeof(uint32_t) + sizeof(float))
                + size_t(MOE_V7_MAX_TILES) * sizeof(MoeV7Tile)
                + size_t(MOE_V7_MAX_TILES_32) * sizeof(MoeV7Tile)
                + size_t(MOE_V7_MAX_TILES) * sizeof(MoeV7SbDesc)
                + (4ull + size_t(MAX_WORK_CTRS)) * sizeof(uint32_t);
    size_t dnb  = 4ull * size_t(MOE_V7_SUB_STRIDE_U32) * sizeof(uint32_t);
    size_t tout = alloc_tile_out ? (size_t(sb_rows) * 512ull * sizeof(float)) : 0ull;
    return meta + dnb + tout;
}

bool MoeV7Scratch::alloc(bool alloc_tile_out, uint32_t sb_rows) {
    free();
    if (alloc_tile_out && sb_rows < MOE_V7_BM) sb_rows = MOE_V7_BM;
    size_t dnb_b  = 4ull * size_t(MOE_V7_SUB_STRIDE_U32) * sizeof(uint32_t);
    size_t tout_b = size_t(sb_rows) * 512ull * sizeof(float);

    if (cudaMalloc(&sorted_tok,    MOE_V7_MAX_PAIRS * sizeof(uint32_t))     != cudaSuccess ||
        cudaMalloc(&sorted_gate,   MOE_V7_MAX_PAIRS * sizeof(float))        != cudaSuccess ||
        cudaMalloc(&pair_loc,      MOE_V7_MAX_PAIRS * sizeof(uint32_t))     != cudaSuccess ||
        cudaMalloc(&tiles,         MOE_V7_MAX_TILES * sizeof(MoeV7Tile))    != cudaSuccess ||
        cudaMalloc(&tiles_fc1,     MOE_V7_MAX_TILES_32 * sizeof(MoeV7Tile)) != cudaSuccess ||
        cudaMalloc(&sbs,           MOE_V7_MAX_TILES * sizeof(MoeV7SbDesc))  != cudaSuccess ||
        cudaMalloc(&d_num_tiles,   4ull * sizeof(uint32_t))                 != cudaSuccess ||
        cudaMalloc(&d_work_ctrs,   size_t(MAX_WORK_CTRS) * sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc(&down_pre_btab, dnb_b)                                   != cudaSuccess ||
        (alloc_tile_out && cudaMalloc(&tile_out, tout_b)                    != cudaSuccess)) {
        free();
        return false;
    }
    tile_out_rows = alloc_tile_out ? sb_rows : 0u;
    total_bytes   = calc_total_bytes(alloc_tile_out, sb_rows);
    return true;
}

void MoeV7Scratch::free() {
    auto sf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    sf(sorted_tok);
    sf(sorted_gate);
    sf(pair_loc);
    sf(tiles);
    sf(tiles_fc1);
    sf(sbs);
    sf(d_num_tiles);
    sf(d_work_ctrs);
    sf(down_pre_btab);
    sf(tile_out);
    tile_out_rows = 0u;
    total_bytes   = 0u;
}

namespace {

__device__ __forceinline__ float4 ld_cs_f4(const float* ptr) {
    float4 v;
    asm volatile("ld.global.cs.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(ptr));
    return v;
}

__device__ __forceinline__ void st_cs_f4(float* ptr, float4 v) {
    asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};"
                 :: "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}

__device__ __forceinline__ void red_add_f32(float* ptr, float val) {
    asm volatile("red.global.add.f32 [%0], %1;"
                 :: "l"(ptr), "f"(val) : "memory");
}

__device__ __forceinline__ void red_add_s32(int32_t* ptr, int32_t val) {
    asm volatile("red.global.add.s32 [%0], %1;"
                 :: "l"(ptr), "r"(val) : "memory");
}

__device__ __forceinline__ void red_max_u32(void* ptr, uint32_t val) {
    asm volatile("red.global.max.u32 [%0], %1;"
                 :: "l"(ptr), "r"(val) : "memory");
}

__device__ __forceinline__ int32_t f32_to_q14_17(float v) {
    // Clamp outliers to +/-1023.0f so summing KIMI_TOP_K=16 experts can NEVER overflow int32_t.
    float vc = fminf(fmaxf(v, -Q14_17_MAX_PER_EXPERT), Q14_17_MAX_PER_EXPERT);
    int32_t q = __float2int_rn(vc * Q14_17_SCALE);
    return isnan(v) ? 0 : q;
}

__device__ __forceinline__ uint32_t pf_bfe_u32(uint32_t src, uint32_t pos, uint32_t len) {
    uint32_t out;
    asm("bfe.u32 %0, %1, %2, %3;" : "=r"(out) : "r"(src), "r"(pos), "r"(len));
    return out;
}

__device__ __forceinline__ void pf_decode_tile_k1p5(
    const uint32_t* tw, const kimi::WordMap& wm, uint32_t frag[4])
{
    uint32_t a = tw[wm.i0];
    uint32_t b = tw[wm.i1];
    uint32_t hi = kimi::shf_l(b, a, wm.sh);
    frag[0] = kimi::decode_pmul1x_f16_int_f16x2(hi >> 12u);
    frag[2] = kimi::decode_pmul1x_f16_int_f16x2(pf_bfe_u32(hi, 9u, 20u));
    frag[1] = kimi::decode_pmul1x_f16_int_f16x2(pf_bfe_u32(hi, 6u, 20u));
    frag[3] = kimi::decode_pmul1x_f16_int_f16x2(pf_bfe_u32(hi, 3u, 20u));
}

__device__ __forceinline__ void half_cta_sync(uint32_t is_up) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    // Unaligned PTX barrier: Gate (warps 0..7, bar 1) and Up (warps 8..15, bar 2) arrive independently on divergent branches.
    if (is_up) asm volatile("barrier.cta.sync 2, 256;" ::: "memory");
    else       asm volatile("barrier.cta.sync 1, 256;" ::: "memory");
#else
    (void)is_up;
    __syncthreads();
#endif
}

__device__ __forceinline__ void ldmatrix_x2_b16(uint32_t& r0, uint32_t& r1, const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
                 : "=r"(r0), "=r"(r1) : "r"(addr) : "memory");
}

__device__ __forceinline__ void ldmatrix_x4_b16(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr)
{
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr) : "memory");
}

__device__ __forceinline__ uint32_t mul_f16x2(uint32_t a, uint32_t b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 530
    uint32_t out;
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(out) : "r"(a), "r"(b));
    return out;
#else
    const __half2 ha = __halves2half2(__ushort_as_half(static_cast<unsigned short>(a & 0xFFFFu)),
                                      __ushort_as_half(static_cast<unsigned short>(a >> 16u)));
    const __half2 hb = __halves2half2(__ushort_as_half(static_cast<unsigned short>(b & 0xFFFFu)),
                                      __ushort_as_half(static_cast<unsigned short>(b >> 16u)));
    const __half2 hc = __hmul2(ha, hb);
    return static_cast<uint32_t>(__half_as_ushort(__low2half(hc))) |
           (static_cast<uint32_t>(__half_as_ushort(__high2half(hc))) << 16u);
#endif
}

template <uint32_t NT, uint32_t CAP>
__device__ __forceinline__ void pf_mma_k1p5_sub(
    const uint32_t* wtiles, const uint32_t* btab, uint32_t j, uint32_t lane,
    const kimi::WordMap& wm, float acc[CAP][4])
{
    const uint32_t* xb = btab + (lane << 1u);
    uint32_t fa_cur[4];
    pf_decode_tile_k1p5(wtiles + j * 12u, wm, fa_cur);
#pragma unroll
    for (uint32_t u = 0u; u < 8u; u++) {
        uint32_t fa_nxt[4];
        if (u + 1u < 8u) pf_decode_tile_k1p5(wtiles + ((u + 1u) * 8u + j) * 12u, wm, fa_nxt);
#pragma unroll
        for (uint32_t ti = 0u; ti < NT; ti++) {
            uint2 b2 = *reinterpret_cast<const uint2*>(xb + ti * 512u + u * 64u);
            uint32_t fb[2] = {b2.x, b2.y};
            kimi::mma_m16n8k16_f16(acc[ti], fa_cur, fb);
        }
        if (u + 1u < 8u) {
            fa_cur[0] = fa_nxt[0]; fa_cur[1] = fa_nxt[1];
            fa_cur[2] = fa_nxt[2]; fa_cur[3] = fa_nxt[3];
        }
    }
}

template <uint32_t CAP>
__device__ __forceinline__ void pf_mma_k1p5_dispatch(
    uint32_t ati, const uint32_t* wtiles, const uint32_t* btab, uint32_t j, uint32_t lane,
    const kimi::WordMap& wm, float acc[CAP][4])
{
    switch (ati) {
        case 1u: pf_mma_k1p5_sub<1u, CAP>(wtiles, btab, j, lane, wm, acc); break;
        case 2u: pf_mma_k1p5_sub<2u, CAP>(wtiles, btab, j, lane, wm, acc); break;
        case 3u: pf_mma_k1p5_sub<3u, CAP>(wtiles, btab, j, lane, wm, acc); break;
        case 4u: pf_mma_k1p5_sub<4u, CAP>(wtiles, btab, j, lane, wm, acc); break;
        default:
            if constexpr (CAP == 5u) {
                pf_mma_k1p5_sub<5u, CAP>(wtiles, btab, j, lane, wm, acc);
            } else if constexpr (CAP >= 8u) {
                switch (ati) {
                    case 5u: pf_mma_k1p5_sub<5u, CAP>(wtiles, btab, j, lane, wm, acc); break;
                    case 6u: pf_mma_k1p5_sub<6u, CAP>(wtiles, btab, j, lane, wm, acc); break;
                    case 7u: pf_mma_k1p5_sub<7u, CAP>(wtiles, btab, j, lane, wm, acc); break;
                    case 8u: pf_mma_k1p5_sub<8u, CAP>(wtiles, btab, j, lane, wm, acc); break;
                    default:
                        if constexpr (CAP == 10u) {
                            if (ati == 9u) pf_mma_k1p5_sub<9u, CAP>(wtiles, btab, j, lane, wm, acc);
                            else           pf_mma_k1p5_sub<10u, CAP>(wtiles, btab, j, lane, wm, acc);
                        }
                        break;
                }
            }
            break;
    }
}

template <uint32_t NT_HI, uint32_t HI_CAP = 8u>
__device__ __forceinline__ void pf_mma_k1p5_hi(
    const uint32_t* wtiles, const uint32_t* btab, uint32_t j, uint32_t lane,
    const kimi::WordMap& wm, float acc_lo[8][4], float (*acc_hi)[4])
{
    const uint32_t* xb = btab + (lane << 1u);
    uint32_t fa_cur[4];
    pf_decode_tile_k1p5(wtiles + j * 12u, wm, fa_cur);
#pragma unroll
    for (uint32_t u = 0u; u < 8u; u++) {
        uint32_t fa_nxt[4];
        if (u + 1u < 8u) pf_decode_tile_k1p5(wtiles + ((u + 1u) * 8u + j) * 12u, wm, fa_nxt);
#pragma unroll
        for (uint32_t ti = 0u; ti < 8u; ti++) {
            uint2 b2 = *reinterpret_cast<const uint2*>(xb + ti * 512u + u * 64u);
            uint32_t fb[2] = {b2.x, b2.y};
            kimi::mma_m16n8k16_f16(acc_lo[ti], fa_cur, fb);
        }
#pragma unroll
        for (uint32_t ti = 0u; ti < NT_HI; ti++) {
            uint2 b2 = *reinterpret_cast<const uint2*>(xb + (8u + ti) * 512u + u * 64u);
            uint32_t fb[2] = {b2.x, b2.y};
            kimi::mma_m16n8k16_f16(acc_hi[ti], fa_cur, fb);
        }
        if (u + 1u < 8u) {
            fa_cur[0] = fa_nxt[0]; fa_cur[1] = fa_nxt[1];
            fa_cur[2] = fa_nxt[2]; fa_cur[3] = fa_nxt[3];
        }
    }
}

__device__ __forceinline__ void pf_mma_k1p5_le10_dispatch(
    uint32_t ati, const uint32_t* wtiles, const uint32_t* btab, uint32_t j, uint32_t lane,
    const kimi::WordMap& wm, float acc_lo[8][4], float acc_hi[2][4])
{
    if (ati <= 8u) {
        pf_mma_k1p5_dispatch<8u>(ati, wtiles, btab, j, lane, wm, acc_lo);
        return;
    }
    if (ati == 9u) pf_mma_k1p5_hi<1u, 2u>(wtiles, btab, j, lane, wm, acc_lo, acc_hi);
    else           pf_mma_k1p5_hi<2u, 2u>(wtiles, btab, j, lane, wm, acc_lo, acc_hi);
}

__device__ __forceinline__ void pf_mma_k1p5_gt10_dispatch(
    uint32_t ati, const uint32_t* wtiles, const uint32_t* btab, uint32_t j, uint32_t lane,
    const kimi::WordMap& wm, float acc_lo[8][4], float acc_hi[8][4])
{
    switch (ati) {
        case 11u: pf_mma_k1p5_hi<3u>(wtiles, btab, j, lane, wm, acc_lo, acc_hi); break;
        case 12u: pf_mma_k1p5_hi<4u>(wtiles, btab, j, lane, wm, acc_lo, acc_hi); break;
        case 13u: pf_mma_k1p5_hi<5u>(wtiles, btab, j, lane, wm, acc_lo, acc_hi); break;
        case 14u: pf_mma_k1p5_hi<6u>(wtiles, btab, j, lane, wm, acc_lo, acc_hi); break;
        case 15u: pf_mma_k1p5_hi<7u>(wtiles, btab, j, lane, wm, acc_lo, acc_hi); break;
        default:  pf_mma_k1p5_hi<8u>(wtiles, btab, j, lane, wm, acc_lo, acc_hi); break;
    }
}

__device__ __forceinline__ void pf_mma_k1p5_bm128_dispatch(
    uint32_t ati, const uint32_t* wtiles, const uint32_t* btab, uint32_t j, uint32_t lane,
    const kimi::WordMap& wm, float acc_lo[8][4], float acc_hi[8][4])
{
    if (ati <= 8u) {
        pf_mma_k1p5_dispatch<8u>(ati, wtiles, btab, j, lane, wm, acc_lo);
        return;
    }
    switch (ati) {
        case 9u:  pf_mma_k1p5_hi<1u>(wtiles, btab, j, lane, wm, acc_lo, acc_hi); break;
        case 10u: pf_mma_k1p5_hi<2u>(wtiles, btab, j, lane, wm, acc_lo, acc_hi); break;
        case 11u: pf_mma_k1p5_hi<3u>(wtiles, btab, j, lane, wm, acc_lo, acc_hi); break;
        case 12u: pf_mma_k1p5_hi<4u>(wtiles, btab, j, lane, wm, acc_lo, acc_hi); break;
        case 13u: pf_mma_k1p5_hi<5u>(wtiles, btab, j, lane, wm, acc_lo, acc_hi); break;
        case 14u: pf_mma_k1p5_hi<6u>(wtiles, btab, j, lane, wm, acc_lo, acc_hi); break;
        case 15u: pf_mma_k1p5_hi<7u>(wtiles, btab, j, lane, wm, acc_lo, acc_hi); break;
        default:  pf_mma_k1p5_hi<8u>(wtiles, btab, j, lane, wm, acc_lo, acc_hi); break;
    }
}

template <uint32_t NT, uint32_t CAP>
__device__ __forceinline__ void pf_mma_k1p5_prewht_sub(
    const uint32_t* wtiles, const uint4* sm_b_u4, uint32_t alpha_h2, uint32_t j, uint32_t lane,
    const kimi::WordMap& wm, float acc[CAP][4])
{
    const uint32_t ld_r = lane & 7u;
    const uint32_t ld_m = (lane >> 3u) & 1u;
    const uint32_t ld_t = lane >> 4u;
    uint32_t fa_cur[4];
    pf_decode_tile_k1p5(wtiles + j * 12u, wm, fa_cur);
#pragma unroll
    for (uint32_t u = 0u; u < 8u; u++) {
        uint32_t fa_nxt[4];
        if (u + 1u < 8u) pf_decode_tile_k1p5(wtiles + ((u + 1u) * 8u + j) * 12u, wm, fa_nxt);
        const uint32_t ld_swz = ((u << 1u) + ld_m) ^ ld_r;
        const uint4* b_u2 = sm_b_u4 + (ld_r << 4u) + ld_swz;
        const uint4* b_u4 = b_u2 + (ld_t << 7u);
#pragma unroll
        for (uint32_t ti = 0u; ti + 1u < NT; ti += 2u) {
            uint32_t fb0[2], fb1[2];
            ldmatrix_x4_b16(fb0[0], fb0[1], fb1[0], fb1[1], b_u4 + (ti << 7u));
            fb0[0] = mul_f16x2(fb0[0], alpha_h2);
            fb0[1] = mul_f16x2(fb0[1], alpha_h2);
            kimi::mma_m16n8k16_f16(acc[ti], fa_cur, fb0);
            fb1[0] = mul_f16x2(fb1[0], alpha_h2);
            fb1[1] = mul_f16x2(fb1[1], alpha_h2);
            kimi::mma_m16n8k16_f16(acc[ti + 1u], fa_cur, fb1);
        }
        if constexpr ((NT & 1u) != 0u) {
            constexpr uint32_t ti_last = NT - 1u;
            uint32_t fb[2];
            ldmatrix_x2_b16(fb[0], fb[1], b_u2 + (ti_last << 7u));
            fb[0] = mul_f16x2(fb[0], alpha_h2);
            fb[1] = mul_f16x2(fb[1], alpha_h2);
            kimi::mma_m16n8k16_f16(acc[ti_last], fa_cur, fb);
        }
        if (u + 1u < 8u) {
            fa_cur[0] = fa_nxt[0]; fa_cur[1] = fa_nxt[1];
            fa_cur[2] = fa_nxt[2]; fa_cur[3] = fa_nxt[3];
        }
    }
}

template <uint32_t CAP>
__device__ __forceinline__ void pf_mma_k1p5_prewht_dispatch(
    uint32_t ati, const uint32_t* wtiles, const uint4* sm_b_u4, uint32_t alpha_h2, uint32_t j, uint32_t lane,
    const kimi::WordMap& wm, float acc[CAP][4])
{
    switch (ati) {
        case 1u: pf_mma_k1p5_prewht_sub<1u, CAP>(wtiles, sm_b_u4, alpha_h2, j, lane, wm, acc); break;
        case 2u: pf_mma_k1p5_prewht_sub<2u, CAP>(wtiles, sm_b_u4, alpha_h2, j, lane, wm, acc); break;
        case 3u: pf_mma_k1p5_prewht_sub<3u, CAP>(wtiles, sm_b_u4, alpha_h2, j, lane, wm, acc); break;
        case 4u: pf_mma_k1p5_prewht_sub<4u, CAP>(wtiles, sm_b_u4, alpha_h2, j, lane, wm, acc); break;
        case 5u: pf_mma_k1p5_prewht_sub<5u, CAP>(wtiles, sm_b_u4, alpha_h2, j, lane, wm, acc); break;
        case 6u: pf_mma_k1p5_prewht_sub<6u, CAP>(wtiles, sm_b_u4, alpha_h2, j, lane, wm, acc); break;
        case 7u: pf_mma_k1p5_prewht_sub<7u, CAP>(wtiles, sm_b_u4, alpha_h2, j, lane, wm, acc); break;
        case 8u: pf_mma_k1p5_prewht_sub<8u, CAP>(wtiles, sm_b_u4, alpha_h2, j, lane, wm, acc); break;
        case 9u: pf_mma_k1p5_prewht_sub<9u, CAP>(wtiles, sm_b_u4, alpha_h2, j, lane, wm, acc); break;
        default: pf_mma_k1p5_prewht_sub<10u, CAP>(wtiles, sm_b_u4, alpha_h2, j, lane, wm, acc); break;
    }
}

// Stage 1A: Deterministic 8-Warp Grouping -> subtile-aligned FC1 + BM=128/80 Down + L2 Super-Batches
// Zero host syncs, zero D2H copies! Clears exactly the needed persistent work counters in parallel.
__global__ __launch_bounds__(256, 1)
void moe_v7_group_hybrid_kernel(
    const uint32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_gates,
    uint32_t* __restrict__ sorted_tok,
    float* __restrict__ sorted_gate,
    uint32_t* __restrict__ pair_loc,
    MoeV7Tile* __restrict__ tiles32,
    MoeV7Tile* __restrict__ tiles128,
    MoeV7SbDesc* __restrict__ d_sbs,
    uint32_t* __restrict__ d_counts,
    uint32_t sb_cap_rows,
    uint32_t fc1_bm,
    uint32_t down_bm,
    uint32_t fc1_l2_share,
    uint32_t* __restrict__ d_work_ctrs,
    uint32_t work_ctrs_to_clear,
    uint32_t M)
{
    uint32_t tid         = threadIdx.x;
    uint32_t warp        = tid >> 5u;
    uint32_t lane        = tid & 31u;
    uint32_t total_pairs = M * KIMI_TOP_K;

    __shared__ uint32_t sm_wcnt[8][KIMI_EXPERTS];
    __shared__ uint32_t sm_cnt[KIMI_EXPERTS];
    __shared__ uint32_t sm_off[KIMI_EXPERTS];
    __shared__ uint32_t sm_t32[KIMI_EXPERTS];
    __shared__ uint32_t sm_t128[KIMI_EXPERTS];
    __shared__ uint32_t sm_sub[KIMI_EXPERTS];

    for (uint32_t e = lane; e < KIMI_EXPERTS; e += 32u) sm_wcnt[warp][e] = 0u;
    for (uint32_t i = tid; i < work_ctrs_to_clear; i += 256u) d_work_ctrs[i] = 0u;
    __syncthreads();

    uint32_t span = (total_pairs + 7u) >> 3u;
    uint32_t lo   = min(total_pairs, warp * span);
    uint32_t hi   = min(total_pairs, lo + span);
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
        uint32_t pair_cur = 0u, t32_cur = 0u, t128_cur = 0u, sub_cur = 0u;
        uint32_t sb_idx = 0u, sb_p0 = 0u, sb_t0 = 0u, sb_sub0 = 0u;
        for (uint32_t e = 0u; e < KIMI_EXPERTS; e++) {
            uint32_t c = sm_cnt[e];
            sm_off[e]  = pair_cur;
            sm_t32[e]  = t32_cur;
            sm_t128[e] = t128_cur;
            sm_sub[e]  = sub_cur;
            uint32_t nt_dn = (c + down_bm - 1u) / down_bm;
            for (uint32_t k = 0u; k < nt_dn; k++) {
                uint32_t nr  = min(down_bm, c - k * down_bm);
                uint32_t ati = (nr + 7u) >> 3u;
                if (d_sbs != nullptr) {
                    uint32_t p_end = pair_cur + k * down_bm + nr;
                    if (t128_cur > sb_t0 && (p_end - sb_p0) > sb_cap_rows) {
                        d_sbs[sb_idx++] = {sb_t0, t128_cur, sb_p0, pair_cur + k * down_bm, sb_sub0, sub_cur};
                        sb_t0   = t128_cur;
                        sb_p0   = pair_cur + k * down_bm;
                        sb_sub0 = sub_cur;
                    }
                }
                sub_cur += ati;
                t128_cur++;
            }
            t32_cur  += (c + fc1_bm - 1u) / fc1_bm;
            pair_cur += c;
        }
        if (d_sbs != nullptr && t128_cur > sb_t0) {
            d_sbs[sb_idx++] = {sb_t0, t128_cur, sb_p0, pair_cur, sb_sub0, sub_cur};
        }
        d_counts[0] = t32_cur;
        d_counts[1] = t128_cur;
        d_counts[2] = sb_idx;
    }
    __syncthreads();

    uint32_t fc1_sub = fc1_bm >> 3u;
    uint32_t dn_sub  = down_bm >> 3u;
    for (uint32_t e = tid; e < KIMI_EXPERTS; e += 256u) {
        uint32_t c = sm_cnt[e];
        if (c > 0u) {
            uint32_t bo    = sm_off[e];
            uint32_t b32   = sm_t32[e];
            uint32_t b128  = sm_t128[e];
            uint32_t bsub  = sm_sub[e];
            uint32_t nt32  = (c + fc1_bm - 1u) / fc1_bm;
            uint32_t nt_dn = (c + down_bm - 1u) / down_bm;
            for (uint32_t k = 0u; k < nt32; k++) {
                uint32_t so = k * fc1_bm;
                uint32_t nr = min(fc1_bm, c - so);
                uint32_t e_tagged = e | ((fc1_l2_share != 0u && (k + 1u < nt32)) ? FC1_L2_KEEP_BIT : 0u);
                tiles32[b32 + k] = {e_tagged, bo + so, nr, bsub + k * fc1_sub};
            }
            for (uint32_t k = 0u; k < nt_dn; k++) {
                uint32_t so = k * down_bm;
                uint32_t nr = min(down_bm, c - so);
                tiles128[b128 + k] = {e, bo + so, nr, bsub + k * dn_sub};
            }
        }
    }
    __syncthreads();

    for (uint32_t p = lo + lane; p < hi; p += 32u) {
        uint32_t e = topk_ids[p];
        if (e < KIMI_EXPERTS) {
            uint32_t pos = sm_off[e] + atomicAdd(&sm_wcnt[warp][e], 1u);
            sorted_tok[pos]  = p / KIMI_TOP_K;
            sorted_gate[pos] = topk_gates[p];
            if (pair_loc != nullptr) pair_loc[p] = pos;
        } else if (pair_loc != nullptr) {
            pair_loc[p] = 0xFFFFFFFFu;
        }
    }
}

// Stage 1B: 16-Thread Bitonic Sort per Token so pair_loc is in strict ascending expert_id order
__global__ __launch_bounds__(256, 4)
void moe_v7_sort_pair_loc_16_kernel(uint32_t* __restrict__ pair_loc, uint32_t M) {
    uint32_t tid = blockIdx.x * 256u + threadIdx.x;
    uint32_t tok = tid >> 4u;
    uint32_t l   = tid & 15u;
    if (tok >= M) return;

    uint32_t v = pair_loc[uint64_t(tok) * KIMI_TOP_K + l];
    auto cmp_swap = [&](uint32_t step_xor, bool dir) {
        uint32_t ov = __shfl_xor_sync(0xFFFFFFFFu, v, step_xor);
        v = (((l & step_xor) != 0u) ? dir : !dir) ? max(v, ov) : min(v, ov);
    };
    cmp_swap(1u, (l & 2u) == 0u);
    cmp_swap(2u, (l & 4u) == 0u); cmp_swap(1u, (l & 4u) == 0u);
    cmp_swap(4u, (l & 8u) == 0u); cmp_swap(2u, (l & 8u) == 0u); cmp_swap(1u, (l & 8u) == 0u);
    cmp_swap(8u, true); cmp_swap(4u, true); cmp_swap(2u, true); cmp_swap(1u, true);
    pair_loc[uint64_t(tok) * KIMI_TOP_K + l] = v;
}

// Stage 1C-0: Initialize MoeV7SignMeta deterministically before sign extraction & verification
__global__ __launch_bounds__(128, 1)
void moe_v7_init_sign_meta_kernel(
    MoeV7SignMeta* __restrict__ meta,
    uint32_t init_in_ok,
    uint32_t init_out_ok)
{
    const uint32_t tid = threadIdx.x;
    if (tid < 112u) {
        meta->sign_in_mask[tid]  = 0u;
        meta->sign_out_mask[tid] = 0u;
    }
    if (tid == 0u) {
        meta->sign_in_ok       = init_in_ok;
        meta->sign_out_ok      = init_out_ok;
        meta->max_abs_in_scale = 0.0f;
        meta->_pad             = 0u;
    }
}

// Stage 1C: Extract normalized layer signs (signs.in / signs.out) & verify exact algebraic factorization
// across ALL 896 experts (fail-closed: rejects Inf/NaN, mixed zeros/+0/-0, or sign mismatch; computes max_abs_in_scale).
__global__ __launch_bounds__(256, 2)
void moe_v7_extract_verify_signs_kernel(
    const uint8_t* __restrict__ moe_blobs,
    MoeV7SignMeta* __restrict__ meta,
    uint32_t check_in,
    uint32_t check_out)
{
    const bool is_out = (check_in != 0u) ? (blockIdx.x >= 28u) : true;
    const uint32_t b  = (check_in != 0u && is_out) ? (blockIdx.x - 28u) : blockIdx.x;
    if (b >= 28u) return;
    if (is_out && check_out == 0u) return;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t hw   = tid >> 4u;  // 0..15 (16 half-warps = 16 experts/iter)
    const uint32_t hl   = tid & 15u;  // 0..15 (16 threads x 8 FP16 = 128 channels = 256 B coalesced)
    const uint64_t pol  = kimi::l2_evict_first_policy();

    __shared__ alignas(16) uint16_t sm_sign_xor[128];
    __shared__ uint32_t sm_ref_e;
    __shared__ uint32_t sm_ref_sc;

    if (tid == 0u) {
        sm_ref_e  = KIMI_EXPERTS;
        sm_ref_sc = is_out ? SC_DOWN_SV : SC_GATE_SU;
    }
    __syncthreads();

    if (warp == 0u) {
        const uint32_t n_sc = is_out ? 1u : 2u;
        for (uint32_t si = 0u; si < n_sc; si++) {
            const uint32_t sc_off = is_out ? SC_DOWN_SV : (si == 0u ? SC_GATE_SU : SC_UP_SU);
            uint32_t found_e = KIMI_EXPERTS;
            for (uint32_t e0 = 0u; e0 < KIMI_EXPERTS; e0 += 32u) {
                const uint32_t e = e0 + lane;
                bool nz = false;
                if (e < KIMI_EXPERTS) {
                    const uint16_t* p = reinterpret_cast<const uint16_t*>(
                        moe_blobs + uint64_t(e) * KIMI_EXPERT_STRIDE_BYTES + OFF_SCALES_F16) + sc_off + (b << 7u);
                    const uint16_t h0  = *p;
                    const uint16_t mag = h0 & 0x7FFFu;
                    nz = (mag > 0u && mag < 0x7C00u);
                }
                const uint32_t mask = __ballot_sync(0xFFFFFFFFu, nz);
                if (mask != 0u) {
                    found_e = e0 + static_cast<uint32_t>(__ffs(static_cast<int>(mask)) - 1);
                    break;
                }
            }
            if (found_e < KIMI_EXPERTS) {
                if (lane == 0u) {
                    sm_ref_e  = found_e;
                    sm_ref_sc = sc_off;
                }
                break;
            }
        }
    }
    __syncthreads();

    if (tid < 128u) {
        uint16_t sx = 0u;
        if (sm_ref_e < KIMI_EXPERTS) {
            const uint16_t* p = reinterpret_cast<const uint16_t*>(
                moe_blobs + uint64_t(sm_ref_e) * KIMI_EXPERT_STRIDE_BYTES + OFF_SCALES_F16) + sm_ref_sc + (b << 7u);
            const uint16_t h0 = p[0];
            const uint16_t hc = p[tid];
            sx = static_cast<uint16_t>((hc ^ h0) & 0x8000u);
        }
        sm_sign_xor[tid] = sx;
    }
    __syncthreads();

    if (warp < 4u) {
        const uint32_t m = __ballot_sync(0xFFFFFFFFu, sm_sign_xor[tid] != 0u);
        if (lane == 0u) {
            uint32_t* dst = is_out ? meta->sign_out_mask : meta->sign_in_mask;
            dst[(b << 2u) + warp] = m;
        }
    }

    const uint32_t* sx_u32 = reinterpret_cast<const uint32_t*>(sm_sign_xor);
    const uint32_t sx01 = sx_u32[(hl << 2u) + 0u];
    const uint32_t sx23 = sx_u32[(hl << 2u) + 1u];
    const uint32_t sx45 = sx_u32[(hl << 2u) + 2u];
    const uint32_t sx67 = sx_u32[(hl << 2u) + 3u];
    const uint32_t src_lane = lane & 16u;

    auto has_nonfinite_h2 = [](uint32_t u) -> bool {
        return ((u & 0x7C00u) == 0x7C00u) || ((u & 0x7C000000u) == 0x7C000000u);
    };

    float local_max_sc = 0.0f;
    auto verify_table = [&](uint32_t sc_off) -> bool {
        bool ok_local = true;
        for (uint32_t e = hw; e < KIMI_EXPERTS; e += 16u) {
            const uint8_t* ptr = moe_blobs + uint64_t(e) * KIMI_EXPERT_STRIDE_BYTES + OFF_SCALES_F16
                               + (uint64_t(sc_off) + (uint64_t(b) << 7u) + (uint64_t(hl) << 3u)) * 2ull;
            const uint4 v = kimi::ld_evict_v4(ptr, pol);
            const uint32_t b0     = __shfl_sync(0xFFFFFFFFu, v.x & 0xFFFFu, src_lane);
            const uint32_t b0_mag = b0 & 0x7FFFu;
            if (b0_mag >= 0x7C00u ||
                has_nonfinite_h2(v.x) || has_nonfinite_h2(v.y) ||
                has_nonfinite_h2(v.z) || has_nonfinite_h2(v.w)) {
                ok_local = false;
            } else {
                const uint32_t b0_pair = (b0 << 16u) | b0;
                if ((v.x != (b0_pair ^ sx01)) || (v.y != (b0_pair ^ sx23)) ||
                    (v.z != (b0_pair ^ sx45)) || (v.w != (b0_pair ^ sx67))) {
                    ok_local = false;
                }
                if (!is_out) {
                    const float sc_abs = __half2float(__ushort_as_half(static_cast<unsigned short>(b0_mag)));
                    local_max_sc = fmaxf(local_max_sc, sc_abs);
                }
            }
        }
        return ok_local;
    };

    bool ok_all = true;
    if (is_out) {
        ok_all = verify_table(SC_DOWN_SV);
    } else {
        // Non-short-circuit evaluation keeps all 32 lanes convergent for __shfl_sync inside verify_table!
        const bool ok_g = verify_table(SC_GATE_SU);
        const bool ok_u = verify_table(SC_UP_SU);
        ok_all = ok_g && ok_u;
        local_max_sc = kimi::warp_max_f32(local_max_sc);
        if (lane == 0u && local_max_sc > 0.0f) {
            red_max_u32(&meta->max_abs_in_scale, __float_as_uint(local_max_sc));
        }
    }
    if (!__all_sync(0xFFFFFFFFu, ok_all)) {
        if (lane == 0u) {
            atomicAnd(is_out ? &meta->sign_out_ok : &meta->sign_in_ok, 0u);
        }
    }
}

// Stage 1D (Lever F2-A): Pre-WHT128 on x_latent -> x_wht_f16 (aliased into dead out_accum, 0 B extra VRAM!)
// Executes WHT128(x * norm_sign_in) ONCE per (tok, kb) instead of 32x inside FC1 (16 experts x Gate/Up).
// Fail-closed: if any transformed block is nonfinite or outside safe FP16 dynamic range, clears sign_in_ok
// so FC1 transparently falls back to exact FP32 pre-scaling with zero host syncs.
__global__ __launch_bounds__(256, 4)
void moe_v7_pre_wht128_kernel(
    const __nv_bfloat16* __restrict__ x_latent,
    MoeV7SignMeta* __restrict__ meta,
    __half* __restrict__ x_wht_f16,
    uint32_t M)
{
    if (meta->sign_in_ok == 0u) return;

    const uint32_t wid = (blockIdx.x * 256u + threadIdx.x) >> 5u;
    if (wid >= M * 28u) return;
    const uint32_t tok  = wid / 28u;
    const uint32_t kb   = wid - tok * 28u;
    const uint32_t lane = threadIdx.x & 31u;

    const uint32_t col = (kb << 7u) + (lane << 2u);
    const uint2 xv = *reinterpret_cast<const uint2*>(x_latent + uint64_t(tok) * KIMI_ROUTED_HIDDEN + col);
    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);

    const uint32_t sw = meta->sign_in_mask[(kb << 2u) + (lane >> 3u)];
    const uint32_t sb = (sw >> ((lane & 7u) << 2u)) & 0xFu;

    float v[4];
    v[0] = __uint_as_float(__float_as_uint(__bfloat162float(x2[0].x)) ^ ((sb & 1u) << 31u));
    v[1] = __uint_as_float(__float_as_uint(__bfloat162float(x2[0].y)) ^ (((sb >> 1u) & 1u) << 31u));
    v[2] = __uint_as_float(__float_as_uint(__bfloat162float(x2[1].x)) ^ (((sb >> 2u) & 1u) << 31u));
    v[3] = __uint_as_float(__float_as_uint(__bfloat162float(x2[1].y)) ^ (((sb >> 3u) & 1u) << 31u));
    kimi::wht128(v, kimi::INV_SQRT128);

    const bool lane_finite = isfinite(v[0]) && isfinite(v[1]) && isfinite(v[2]) && isfinite(v[3]);
    const bool all_finite  = (__all_sync(0xFFFFFFFFu, lane_finite) != 0);
    const float absmax = kimi::warp_max_f32(
        fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))));
    const float max_sc = meta->max_abs_in_scale;
    if (!all_finite || absmax > 32768.0f || (absmax * max_sc) > 65504.0f ||
        (absmax > 0.0f && absmax < 1e-3f)) {
        if (lane == 0u) {
            atomicExch(&meta->sign_in_ok, 0u);
        }
        return;
    }

    uint2 out_h;
    out_h.x = kimi::f32x2_to_f16x2(v[0], v[1]);
    out_h.y = kimi::f32x2_to_f16x2(v[2], v[3]);
    *reinterpret_cast<uint2*>(x_wht_f16 + uint64_t(tok) * KIMI_ROUTED_HIDDEN + col) = out_h;
}

// Shared 512-thread FC1 epilogue flush helper (both Gate warps 0..7 and Up warps 8..15 execute WHT128+SiTU in parallel!)
template <uint32_t MAX_Q>
__device__ __forceinline__ void pf_fc1_flush_sub(
    float* sm_og,
    float* sm_ou,
    uint32_t* sm_ep,
    uint32_t* down_pre_btab,
    uint32_t sub_stride_u32,
    uint32_t sub_off,
    uint32_t c_idx,
    uint32_t nr,
    uint32_t k0,
    uint32_t kc,
    const float* const ff[MAX_Q],
    const float gs[4],
    const float us[4],
    const float ds[4],
    uint32_t tid,
    uint32_t is_up,
    uint32_t j,
    uint32_t lane,
    uint32_t col_o,
    uint32_t r2)
{
    float* dst = is_up ? sm_ou : sm_og;
#pragma unroll
    for (uint32_t q = 0u; q < MAX_Q; q++) {
        if (q >= kc) break;
        float* t = dst + q * 1024u;
        t[r2 * 128u + col_o]             = ff[q][0] * kimi::MUL1_SCALE;
        t[r2 * 128u + col_o + 8u]        = ff[q][2] * kimi::MUL1_SCALE;
        t[(r2 + 1u) * 128u + col_o]      = ff[q][1] * kimi::MUL1_SCALE;
        t[(r2 + 1u) * 128u + col_o + 8u] = ff[q][3] * kimi::MUL1_SCALE;
    }
    __syncthreads();
    constexpr uint32_t PER_HALF = (MAX_Q + 1u) >> 1u;
#pragma unroll
    for (uint32_t s = 0u; s < PER_HALF; s++) {
        uint32_t q = is_up * PER_HALF + s;
        if (q < kc) {
            uint32_t r = (k0 + q) * 8u + j;
            float dv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (r < nr) {
                float4 gf = *reinterpret_cast<const float4*>(sm_og + q * 1024u + j * 128u + (lane << 2u));
                float4 uf = *reinterpret_cast<const float4*>(sm_ou + q * 1024u + j * 128u + (lane << 2u));
                float gv[4] = {gf.x, gf.y, gf.z, gf.w};
                float uv[4] = {uf.x, uf.y, uf.z, uf.w};
                kimi::wht128(gv, kimi::INV_SQRT128);
                kimi::wht128(uv, kimi::INV_SQRT128);
                dv[0] = kimi::situ_join_f32(gv[0] * gs[0], uv[0] * us[0], KIMI_SITU_BETA, KIMI_SITU_LIN_BETA) * ds[0];
                dv[1] = kimi::situ_join_f32(gv[1] * gs[1], uv[1] * us[1], KIMI_SITU_BETA, KIMI_SITU_LIN_BETA) * ds[1];
                dv[2] = kimi::situ_join_f32(gv[2] * gs[2], uv[2] * us[2], KIMI_SITU_BETA, KIMI_SITU_LIN_BETA) * ds[2];
                dv[3] = kimi::situ_join_f32(gv[3] * gs[3], uv[3] * us[3], KIMI_SITU_BETA, KIMI_SITU_LIN_BETA) * ds[3];
                kimi::wht128(dv, kimi::INV_SQRT128);
            }
            kimi::store_bfrag(sm_ep + q * 512u, j, lane, dv);
        }
    }
    __syncthreads();
    uint32_t n_u4    = kc * 128u;
    uint64_t dst_off = uint64_t(c_idx) * sub_stride_u32 + uint64_t(sub_off + k0) * 512u;
    if (tid < n_u4) {
        reinterpret_cast<uint4*>(down_pre_btab + dst_off)[tid] = reinterpret_cast<const uint4*>(sm_ep)[tid];
    }
    __syncthreads();
}

__device__ __forceinline__ void pf_load_fc1_scales(
    const __half* sc_p, uint32_t c_idx, uint32_t lane,
    float gs[4], float us[4], float ds[4])
{
    uint32_t base = (c_idx << 7u) + (lane << 2u);
    uint2 gsv2 = *reinterpret_cast<const uint2*>(sc_p + SC_GATE_SV + base);
    uint2 usv2 = *reinterpret_cast<const uint2*>(sc_p + SC_UP_SV   + base);
    uint2 dsu2 = *reinterpret_cast<const uint2*>(sc_p + SC_DOWN_SU + base);
    const __half2* gsv = reinterpret_cast<const __half2*>(&gsv2);
    const __half2* usv = reinterpret_cast<const __half2*>(&usv2);
    const __half2* dsu = reinterpret_cast<const __half2*>(&dsu2);
    gs[0] = __half2float(gsv[0].x); gs[1] = __half2float(gsv[0].y);
    gs[2] = __half2float(gsv[1].x); gs[3] = __half2float(gsv[1].y);
    us[0] = __half2float(usv[0].x); us[1] = __half2float(usv[0].y);
    us[2] = __half2float(usv[1].x); us[3] = __half2float(usv[1].y);
    ds[0] = __half2float(dsu[0].x); ds[1] = __half2float(dsu[0].y);
    ds[2] = __half2float(dsu[1].x); ds[3] = __half2float(dsu[1].y);
}

// Stage 2A: 512-Thread 4xC BM=32 Fused FC1 (for small M < 512; decoupled half-CTA barriers + parallel epilogue)
__global__ __launch_bounds__(512, 1)
void moe_v7_fc1_4xc_bm32_kernel(
    const __nv_bfloat16* __restrict__ x_latent,
    const uint8_t* __restrict__ moe_blobs,
    const uint32_t* __restrict__ sorted_tok,
    const MoeV7Tile* __restrict__ tiles32,
    const uint32_t* __restrict__ d_counts,
    uint32_t* __restrict__ d_work_ctr,
    uint32_t* __restrict__ down_pre_btab,
    uint32_t sub_stride_u32)
{
    __shared__ alignas(16) uint32_t sm_bg[2048];      //  8 KB
    __shared__ alignas(16) uint32_t sm_bu[2048];      //  8 KB
    __shared__ alignas(16) uint32_t sm_w[2][2][768];  // 12 KB
    __shared__ uint32_t sm_toks[32];

    uint32_t tid   = threadIdx.x;
    uint32_t warp  = tid >> 5u;
    uint32_t lane  = tid & 31u;
    uint32_t is_up = warp >> 3u;
    uint32_t j     = warp & 7u;
    uint32_t l_in  = tid & 255u;

    uint64_t pol = kimi::l2_evict_first_policy();
    kimi::WordMap wm = kimi::map_word_pair<3u>(lane);
    __shared__ uint32_t sm_work;
    uint32_t tot_work = d_counts[0];

    while (true) {
        if (tid == 0u) sm_work = atomicAdd(d_work_ctr, 1u);
        __syncthreads();
        uint32_t t_idx = sm_work;
        if (t_idx >= tot_work) break;

        MoeV7Tile td = tiles32[t_idx];
        const bool keep_l2 = (td.expert_id & FC1_L2_KEEP_BIT) != 0u;
        const uint32_t eid = td.expert_id & FC1_EID_MASK;
        uint32_t nr  = td.nr;
        uint32_t ati = (nr + 7u) >> 3u;
        if (tid < nr) sm_toks[tid] = sorted_tok[td.start_off + tid];
        __syncthreads();

        const uint8_t* blob    = moe_blobs + uint64_t(eid) * KIMI_EXPERT_STRIDE_BYTES;
        const __half*  sc_p    = reinterpret_cast<const __half*>(blob + OFF_SCALES_F16);
        const uint8_t* wc_base = blob + (is_up ? OFF_UP_CODES : OFF_GATE_CODES);
        const __half*  su_p    = sc_p + (is_up ? SC_UP_SU : SC_GATE_SU);
        uint32_t*      sm_b    = is_up ? sm_bu : sm_bg;
        auto ld_wc = [&](const uint8_t* ptr) -> uint4 {
            return keep_l2 ? kimi::ld_stream_v4(ptr) : kimi::ld_evict_v4(ptr, pol);
        };

        float acc0[4][4], acc1[4][4], acc2[4][4], acc3[4][4];
#pragma unroll
        for (uint32_t ti = 0u; ti < 4u; ti++) {
            acc0[ti][0] = acc0[ti][1] = acc0[ti][2] = acc0[ti][3] = 0.0f;
            acc1[ti][0] = acc1[ti][1] = acc1[ti][2] = acc1[ti][3] = 0.0f;
            acc2[ti][0] = acc2[ti][1] = acc2[ti][2] = acc2[ti][3] = 0.0f;
            acc3[ti][0] = acc3[ti][1] = acc3[ti][2] = acc3[ti][3] = 0.0f;
        }

        uint4 rw{};
        if (l_in < 192u) rw = ld_wc(wc_base + uint64_t(l_in) * 16u);

        for (uint32_t kb = 0u; kb < 28u; kb++) {
            if (kb > 0u) half_cta_sync(is_up);
            uint32_t col = (kb << 7u) + (lane << 2u);
            uint2 su2 = *reinterpret_cast<const uint2*>(su_p + col);
            const __half2* su = reinterpret_cast<const __half2*>(&su2);
            float s0 = __half2float(su[0].x), s1 = __half2float(su[0].y);
            float s2 = __half2float(su[1].x), s3 = __half2float(su[1].y);

            for (uint32_t ti = 0u; ti < ati; ti++) {
                uint32_t r = ti * 8u + j;
                float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                if (r < nr) {
                    uint2 xv = *reinterpret_cast<const uint2*>(x_latent + uint64_t(sm_toks[r]) * KIMI_ROUTED_HIDDEN + col);
                    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                    v[0] = __bfloat162float(x2[0].x) * s0;
                    v[1] = __bfloat162float(x2[0].y) * s1;
                    v[2] = __bfloat162float(x2[1].x) * s2;
                    v[3] = __bfloat162float(x2[1].y) * s3;
                    kimi::wht128(v, kimi::INV_SQRT128);
                }
                kimi::store_bfrag(sm_b + ti * 512u, j, lane, v);
            }
            if (l_in < 192u) reinterpret_cast<uint4*>(sm_w[0][is_up])[l_in] = rw;
            half_cta_sync(is_up);

            auto run_c = [&](uint32_t c_idx, float a[4][4]) {
                uint32_t cur = c_idx & 1u, nxt = cur ^ 1u;
                if (c_idx < 3u && l_in < 192u) {
                    rw = ld_wc(
                        wc_base + uint64_t(c_idx + 1u) * 28u * 3072u + uint64_t(kb) * 3072u + uint64_t(l_in) * 16u);
                } else if (c_idx == 3u && kb + 1u < 28u && l_in < 192u) {
                    rw = ld_wc(
                        wc_base + uint64_t(kb + 1u) * 3072u + uint64_t(l_in) * 16u);
                }
                pf_mma_k1p5_dispatch<4u>(ati, sm_w[cur][is_up], sm_b, j, lane, wm, a);
                if (c_idx < 3u) {
                    if (l_in < 192u) reinterpret_cast<uint4*>(sm_w[nxt][is_up])[l_in] = rw;
                    half_cta_sync(is_up);
                }
            };
            run_c(0u, acc0);
            run_c(1u, acc1);
            run_c(2u, acc2);
            run_c(3u, acc3);
        }
        __syncthreads();

        uint32_t col_o = (j << 4u) + (lane >> 2u);
        uint32_t r2    = (lane & 3u) << 1u;
        float*    sm_og = reinterpret_cast<float*>(sm_bg);
        float*    sm_ou = reinterpret_cast<float*>(sm_bu);
        uint32_t* sm_ep = reinterpret_cast<uint32_t*>(sm_w);

        auto emit_c = [&](uint32_t c_idx, float a[4][4]) {
            float gs[4], us[4], ds[4];
            pf_load_fc1_scales(sc_p, c_idx, lane, gs, us, ds);
            const float* ff0[2] = {a[0], a[1]};
            pf_fc1_flush_sub<2u>(sm_og, sm_ou, sm_ep, down_pre_btab, sub_stride_u32, td.sub_off,
                                 c_idx, nr, 0u, min(2u, ati), ff0, gs, us, ds, tid, is_up, j, lane, col_o, r2);
            if (ati > 2u) {
                const float* ff1[2] = {a[2], a[3]};
                pf_fc1_flush_sub<2u>(sm_og, sm_ou, sm_ep, down_pre_btab, sub_stride_u32, td.sub_off,
                                     c_idx, nr, 2u, ati - 2u, ff1, gs, us, ds, tid, is_up, j, lane, col_o, r2);
            }
        };
        emit_c(0u, acc0);
        emit_c(1u, acc1);
        emit_c(2u, acc2);
        emit_c(3u, acc3);
    }
}

// Explicit disjoint SMEM unions for cp.async-SHX FC1 kernels (zero overlap, 0 B spills!)
struct alignas(16) MoeFc1Bm40Smem {
    union {
        struct {
            uint32_t bg[5u * 512u];      // 10,240 B
            uint32_t bu[5u * 512u];      // 10,240 B
            uint32_t w[2][2][768];       // 12,288 B
            uint32_t x[2][40u * 64u];    // 20,480 B -> Total k = 53,248 B
        } k;
        struct {
            float    og[5u * 8u * 132u]; // 21,120 B (bank-conflict-free stride 132!)
            float    ou[5u * 8u * 132u]; // 21,120 B
            uint32_t ep[5u * 512u];      // 10,240 B -> Total e = 52,480 B <= 53,248 B
        } e;
    };
    uint32_t toks[40u];
    uint32_t work;
};

struct alignas(16) MoeFc1Bm80Smem {
    union {
        struct {
            uint32_t bg[10u * 512u];     // 20,480 B
            uint32_t bu[10u * 512u];     // 20,480 B
            uint32_t w[2][2][768];       // 12,288 B
            uint32_t x[2][80u * 64u];    // 40,960 B -> Total k = 94,208 B <= 101,376 B
        } k;
        struct {
            float    og[4u * 1024u];     // 16,384 B
            float    ou[4u * 1024u];     // 16,384 B
            uint32_t ep[4u * 512u];      //  8,192 B -> Total e = 40,960 B <= 94,208 B
        } e;
    };
    uint32_t toks[80u];
    uint32_t work;
};
static_assert(sizeof(MoeFc1Bm40Smem) <= 101376u, "MoeFc1Bm40Smem must fit <= 101,376 B SM121a opt-in SMEM");
static_assert(sizeof(MoeFc1Bm80Smem) == 94544u,  "MoeFc1Bm80Smem must be 94,544 B");
static_assert(sizeof(MoeFc1Bm80Smem) <= 101376u, "MoeFc1Bm80Smem must fit <= 101,376 B SM121a opt-in SMEM");

struct alignas(16) MoeFc1PreWhtBm80Smem {
    union {
        struct {
            uint4    b[2][80u * 16u];    // 40,960 B (double-buffered XOR-swizzled FP16, shared by Gate & Up!)
            uint32_t w[2][2][768];       // 12,288 B -> Total k = 53,248 B
        } k;
        struct {
            float    og[5u * 8u * 132u]; // 21,120 B (bank-conflict-free stride 132!)
            float    ou[5u * 8u * 132u]; // 21,120 B
            uint32_t ep[5u * 512u];      // 10,240 B -> Total e = 52,480 B <= 53,248 B
        } e;
    };
    uint32_t toks[80u];                  //    320 B
    uint32_t work;                       //      4 B -> Total = 53,584 B <= 101,376 B
};
static_assert(sizeof(MoeFc1PreWhtBm80Smem) == 53584u,  "MoeFc1PreWhtBm80Smem must be 53,584 B");
static_assert(sizeof(MoeFc1PreWhtBm80Smem) <= 101376u, "MoeFc1PreWhtBm80Smem must fit <= 101,376 B SM121a opt-in SMEM");

// Stage 2B: Wave-3 512-Thread 4xC BM=40 Shared-X Fused FC1 (0 B spills, 128 regs)
// Double-buffers shared x_latent across Gate & Up via cp.async16 (1x x_latent + 1x wht128 per expert tile)
// and executes a single-pass bank-conflict-free (stride=132) 5-subtile epilogue.
__global__ __launch_bounds__(512, 1)
void moe_v7_fc1_4xc_shx_bm40_kernel(
    const __nv_bfloat16* __restrict__ x_latent,
    const uint8_t* __restrict__ moe_blobs,
    const uint32_t* __restrict__ sorted_tok,
    const MoeV7Tile* __restrict__ tiles_fc1,
    const uint32_t* __restrict__ d_counts,
    uint32_t* __restrict__ d_work_ctr,
    uint32_t* __restrict__ down_pre_btab,
    uint32_t sub_stride_u32)
{
    extern __shared__ __align__(128) unsigned char smem_raw[];
    MoeFc1Bm40Smem& sm = *reinterpret_cast<MoeFc1Bm40Smem*>(smem_raw);

    uint32_t tid   = threadIdx.x;
    uint32_t warp  = tid >> 5u;
    uint32_t lane  = tid & 31u;
    uint32_t is_up = warp >> 3u;
    uint32_t j     = warp & 7u;
    uint32_t l_in  = tid & 255u;

    uint64_t pol = kimi::l2_evict_first_policy();
    kimi::WordMap wm = kimi::map_word_pair<3u>(lane);
    uint32_t tot_work = d_counts[0];

    while (true) {
        if (tid == 0u) sm.work = atomicAdd(d_work_ctr, 1u);
        __syncthreads();
        uint32_t t_idx = sm.work;
        if (t_idx >= tot_work) break;

        MoeV7Tile td = tiles_fc1[t_idx];
        const bool keep_l2 = (td.expert_id & FC1_L2_KEEP_BIT) != 0u;
        const uint32_t eid = td.expert_id & FC1_EID_MASK;
        uint32_t nr  = td.nr;
        uint32_t ati = (nr + 7u) >> 3u;
        if (tid < nr) sm.toks[tid] = sorted_tok[td.start_off + tid];
        __syncthreads();

        const uint8_t* blob    = moe_blobs + uint64_t(eid) * KIMI_EXPERT_STRIDE_BYTES;
        const __half*  sc_p    = reinterpret_cast<const __half*>(blob + OFF_SCALES_F16);
        const uint8_t* wc_base = blob + (is_up ? OFF_UP_CODES : OFF_GATE_CODES);
        const __half*  su_p    = sc_p + (is_up ? SC_UP_SU : SC_GATE_SU);
        uint32_t*      sm_b    = is_up ? sm.k.bu : sm.k.bg;
        auto ld_wc = [&](const uint8_t* ptr) -> uint4 {
            return keep_l2 ? kimi::ld_stream_v4(ptr) : kimi::ld_evict_v4(ptr, pol);
        };

        float acc0[5][4], acc1[5][4], acc2[5][4], acc3[5][4];
#pragma unroll
        for (uint32_t ti = 0u; ti < 5u; ti++) {
            acc0[ti][0] = acc0[ti][1] = acc0[ti][2] = acc0[ti][3] = 0.0f;
            acc1[ti][0] = acc1[ti][1] = acc1[ti][2] = acc1[ti][3] = 0.0f;
            acc2[ti][0] = acc2[ti][1] = acc2[ti][2] = acc2[ti][3] = 0.0f;
            acc3[ti][0] = acc3[ti][1] = acc3[ti][2] = acc3[ti][3] = 0.0f;
        }

        auto cp_x = [&](uint32_t st, uint32_t kb) {
            uint32_t n_u4 = nr * 16u;
            uint32_t* dst = sm.k.x[st];
            for (uint32_t i = tid; i < n_u4; i += 512u) {
                uint32_t r = i >> 4u, c4 = i & 15u;
                kimi::cp_async16(dst + (i << 2u), x_latent + uint64_t(sm.toks[r]) * KIMI_ROUTED_HIDDEN + (kb << 7u) + (c4 << 3u));
            }
            kimi::cp_async_commit();
        };
        cp_x(0u, 0u);
        uint4 rw{};
        if (l_in < 192u) rw = ld_wc(wc_base + uint64_t(l_in) * 16u);

        for (uint32_t kb = 0u; kb < 28u; kb++) {
            kimi::cp_async_wait<0>();
            __syncthreads();
            if (kb + 1u < 28u) cp_x((kb + 1u) & 1u, kb + 1u);

            uint32_t col = (kb << 7u) + (lane << 2u);
            uint2 su2 = *reinterpret_cast<const uint2*>(su_p + col);
            const __half2* su = reinterpret_cast<const __half2*>(&su2);
            float s0 = __half2float(su[0].x), s1 = __half2float(su[0].y);
            float s2 = __half2float(su[1].x), s3 = __half2float(su[1].y);
            const uint32_t* sx = sm.k.x[kb & 1u];

            for (uint32_t ti = 0u; ti < ati; ti++) {
                uint32_t r = ti * 8u + j;
                float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                if (r < nr) {
                    uint2 xv = *reinterpret_cast<const uint2*>(sx + r * 64u + (lane << 1u));
                    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                    v[0] = __bfloat162float(x2[0].x) * s0;
                    v[1] = __bfloat162float(x2[0].y) * s1;
                    v[2] = __bfloat162float(x2[1].x) * s2;
                    v[3] = __bfloat162float(x2[1].y) * s3;
                    kimi::wht128(v, kimi::INV_SQRT128);
                }
                kimi::store_bfrag(sm_b + ti * 512u, j, lane, v);
            }
            if (l_in < 192u) reinterpret_cast<uint4*>(sm.k.w[0][is_up])[l_in] = rw;
            half_cta_sync(is_up);

            auto run_c = [&](uint32_t c_idx, float a[5][4]) {
                uint32_t cur = c_idx & 1u, nxt = cur ^ 1u;
                if (c_idx < 3u && l_in < 192u) {
                    rw = ld_wc(
                        wc_base + uint64_t(c_idx + 1u) * 28u * 3072u + uint64_t(kb) * 3072u + uint64_t(l_in) * 16u);
                } else if (c_idx == 3u && kb + 1u < 28u && l_in < 192u) {
                    rw = ld_wc(
                        wc_base + uint64_t(kb + 1u) * 3072u + uint64_t(l_in) * 16u);
                }
                pf_mma_k1p5_dispatch<5u>(ati, sm.k.w[cur][is_up], sm_b, j, lane, wm, a);
                if (c_idx < 3u) {
                    if (l_in < 192u) reinterpret_cast<uint4*>(sm.k.w[nxt][is_up])[l_in] = rw;
                    half_cta_sync(is_up);
                }
            };
            run_c(0u, acc0);
            run_c(1u, acc1);
            run_c(2u, acc2);
            run_c(3u, acc3);
        }
        __syncthreads();

        uint32_t col_o = (j << 4u) + (lane >> 2u);
        uint32_t r2    = (lane & 3u) << 1u;
        auto emit_c = [&](uint32_t c_idx, float a[5][4]) {
            float gs[4], us[4], ds[4];
            pf_load_fc1_scales(sc_p, c_idx, lane, gs, us, ds);
            float* dst = is_up ? sm.e.ou : sm.e.og;
#pragma unroll
            for (uint32_t q = 0u; q < 5u; q++) {
                if (q >= ati) break;
                float* t = dst + q * (8u * 132u);
                t[r2 * 132u + col_o]             = a[q][0] * kimi::MUL1_SCALE;
                t[r2 * 132u + col_o + 8u]        = a[q][2] * kimi::MUL1_SCALE;
                t[(r2 + 1u) * 132u + col_o]      = a[q][1] * kimi::MUL1_SCALE;
                t[(r2 + 1u) * 132u + col_o + 8u] = a[q][3] * kimi::MUL1_SCALE;
            }
            __syncthreads();
#pragma unroll
            for (uint32_t s = 0u; s < 3u; s++) {
                uint32_t q = is_up * 3u + s;
                if (q < ati) {
                    uint32_t r = q * 8u + j;
                    float dv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    if (r < nr) {
                        float4 gf = *reinterpret_cast<const float4*>(sm.e.og + q * (8u * 132u) + j * 132u + (lane << 2u));
                        float4 uf = *reinterpret_cast<const float4*>(sm.e.ou + q * (8u * 132u) + j * 132u + (lane << 2u));
                        float gv[4] = {gf.x, gf.y, gf.z, gf.w};
                        float uv[4] = {uf.x, uf.y, uf.z, uf.w};
                        kimi::wht128(gv, kimi::INV_SQRT128);
                        kimi::wht128(uv, kimi::INV_SQRT128);
                        dv[0] = kimi::situ_join_f32(gv[0] * gs[0], uv[0] * us[0], KIMI_SITU_BETA, KIMI_SITU_LIN_BETA) * ds[0];
                        dv[1] = kimi::situ_join_f32(gv[1] * gs[1], uv[1] * us[1], KIMI_SITU_BETA, KIMI_SITU_LIN_BETA) * ds[1];
                        dv[2] = kimi::situ_join_f32(gv[2] * gs[2], uv[2] * us[2], KIMI_SITU_BETA, KIMI_SITU_LIN_BETA) * ds[2];
                        dv[3] = kimi::situ_join_f32(gv[3] * gs[3], uv[3] * us[3], KIMI_SITU_BETA, KIMI_SITU_LIN_BETA) * ds[3];
                        kimi::wht128(dv, kimi::INV_SQRT128);
                    }
                    kimi::store_bfrag(sm.e.ep + q * 512u, j, lane, dv);
                }
            }
            __syncthreads();
            uint32_t n_u4    = ati * 128u;
            uint64_t dst_off = uint64_t(c_idx) * sub_stride_u32 + uint64_t(td.sub_off) * 512u;
            if (tid < n_u4)         reinterpret_cast<uint4*>(down_pre_btab + dst_off)[tid]        = reinterpret_cast<const uint4*>(sm.e.ep)[tid];
            if (tid + 512u < n_u4)  reinterpret_cast<uint4*>(down_pre_btab + dst_off)[tid + 512u] = reinterpret_cast<const uint4*>(sm.e.ep)[tid + 512u];
            __syncthreads();
        };
        emit_c(0u, acc0);
        emit_c(1u, acc1);
        emit_c(2u, acc2);
        emit_c(3u, acc3);
    }
}

// Stage 2C: Wave-3 512-Thread 2xC BM=80 Shared-X Fused FC1 (0 B spills, 127 regs; opt-in default 0 for M >= 1024 via KIMI_PF_MOE_FC1_BM80=1)
__global__ __launch_bounds__(512, 1)
void moe_v7_fc1_2xc_shx_bm80_kernel(
    const __nv_bfloat16* __restrict__ x_latent,
    const uint8_t* __restrict__ moe_blobs,
    const uint32_t* __restrict__ sorted_tok,
    const MoeV7Tile* __restrict__ tiles_fc1,
    const uint32_t* __restrict__ d_counts,
    uint32_t* __restrict__ d_work_ctr,
    uint32_t* __restrict__ down_pre_btab,
    uint32_t sub_stride_u32,
    const uint32_t* __restrict__ run_only_if_zero = nullptr)
{
    if (run_only_if_zero != nullptr && *run_only_if_zero != 0u) return;

    extern __shared__ __align__(128) unsigned char smem_raw[];
    MoeFc1Bm80Smem& sm = *reinterpret_cast<MoeFc1Bm80Smem*>(smem_raw);

    uint32_t tid   = threadIdx.x;
    uint32_t warp  = tid >> 5u;
    uint32_t lane  = tid & 31u;
    uint32_t is_up = warp >> 3u;
    uint32_t j     = warp & 7u;
    uint32_t l_in  = tid & 255u;

    uint64_t pol = kimi::l2_evict_first_policy();
    kimi::WordMap wm = kimi::map_word_pair<3u>(lane);
    uint32_t tot_work = d_counts[0];

    while (true) {
        if (tid == 0u) sm.work = atomicAdd(d_work_ctr, 1u);
        __syncthreads();
        uint32_t t_idx = sm.work;
        if (t_idx >= tot_work) break;

        MoeV7Tile td = tiles_fc1[t_idx];
        const bool keep_l2 = (td.expert_id & FC1_L2_KEEP_BIT) != 0u;
        const uint32_t eid = td.expert_id & FC1_EID_MASK;
        uint32_t nr  = td.nr;
        uint32_t ati = (nr + 7u) >> 3u;
        if (tid < nr) sm.toks[tid] = sorted_tok[td.start_off + tid];
        __syncthreads();

        const uint8_t* blob    = moe_blobs + uint64_t(eid) * KIMI_EXPERT_STRIDE_BYTES;
        const __half*  sc_p    = reinterpret_cast<const __half*>(blob + OFF_SCALES_F16);
        const uint8_t* wc_base = blob + (is_up ? OFF_UP_CODES : OFF_GATE_CODES);
        const __half*  su_p    = sc_p + (is_up ? SC_UP_SU : SC_GATE_SU);
        uint32_t*      sm_b    = is_up ? sm.k.bu : sm.k.bg;
        auto ld_wc = [&](const uint8_t* ptr) -> uint4 {
            return keep_l2 ? kimi::ld_stream_v4(ptr) : kimi::ld_evict_v4(ptr, pol);
        };

        for (uint32_t c_pair = 0u; c_pair < 2u; c_pair++) {
            uint32_t c0 = c_pair * 2u;
            uint32_t c1 = c0 + 1u;

            float acc0[10][4], acc1[10][4];
#pragma unroll
            for (uint32_t ti = 0u; ti < 10u; ti++) {
                acc0[ti][0] = acc0[ti][1] = acc0[ti][2] = acc0[ti][3] = 0.0f;
                acc1[ti][0] = acc1[ti][1] = acc1[ti][2] = acc1[ti][3] = 0.0f;
            }

            const uint8_t* wc0 = wc_base + uint64_t(c0) * 28u * 3072u;
            const uint8_t* wc1 = wc_base + uint64_t(c1) * 28u * 3072u;
            auto cp_x = [&](uint32_t st, uint32_t kb) {
                uint32_t n_u4 = nr * 16u;
                uint32_t* dst = sm.k.x[st];
                for (uint32_t i = tid; i < n_u4; i += 512u) {
                    uint32_t r = i >> 4u, c4 = i & 15u;
                    kimi::cp_async16(dst + (i << 2u), x_latent + uint64_t(sm.toks[r]) * KIMI_ROUTED_HIDDEN + (kb << 7u) + (c4 << 3u));
                }
                kimi::cp_async_commit();
            };
            cp_x(0u, 0u);
            uint4 rw{};
            if (l_in < 192u) rw = ld_wc(wc0 + uint64_t(l_in) * 16u);

            for (uint32_t kb = 0u; kb < 28u; kb++) {
                kimi::cp_async_wait<0>();
                __syncthreads();
                if (kb + 1u < 28u) cp_x((kb + 1u) & 1u, kb + 1u);

                uint32_t col = (kb << 7u) + (lane << 2u);
                uint2 su2 = *reinterpret_cast<const uint2*>(su_p + col);
                const __half2* su = reinterpret_cast<const __half2*>(&su2);
                float s0 = __half2float(su[0].x), s1 = __half2float(su[0].y);
                float s2 = __half2float(su[1].x), s3 = __half2float(su[1].y);
                const uint32_t* sx = sm.k.x[kb & 1u];

                for (uint32_t ti = 0u; ti < ati; ti++) {
                    uint32_t r = ti * 8u + j;
                    float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    if (r < nr) {
                        uint2 xv = *reinterpret_cast<const uint2*>(sx + r * 64u + (lane << 1u));
                        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                        v[0] = __bfloat162float(x2[0].x) * s0;
                        v[1] = __bfloat162float(x2[0].y) * s1;
                        v[2] = __bfloat162float(x2[1].x) * s2;
                        v[3] = __bfloat162float(x2[1].y) * s3;
                        kimi::wht128(v, kimi::INV_SQRT128);
                    }
                    kimi::store_bfrag(sm_b + ti * 512u, j, lane, v);
                }
                if (l_in < 192u) reinterpret_cast<uint4*>(sm.k.w[0][is_up])[l_in] = rw;
                half_cta_sync(is_up);

                if (l_in < 192u) rw = ld_wc(wc1 + uint64_t(kb) * 3072u + uint64_t(l_in) * 16u);
                pf_mma_k1p5_dispatch<10u>(ati, sm.k.w[0][is_up], sm_b, j, lane, wm, acc0);
                if (l_in < 192u) reinterpret_cast<uint4*>(sm.k.w[1][is_up])[l_in] = rw;
                half_cta_sync(is_up);

                if (kb + 1u < 28u && l_in < 192u) {
                    rw = ld_wc(wc0 + uint64_t(kb + 1u) * 3072u + uint64_t(l_in) * 16u);
                }
                pf_mma_k1p5_dispatch<10u>(ati, sm.k.w[1][is_up], sm_b, j, lane, wm, acc1);
            }
            __syncthreads();

            uint32_t col_o = (j << 4u) + (lane >> 2u);
            uint32_t r2    = (lane & 3u) << 1u;
            auto emit_c = [&](uint32_t c_idx, float a[10][4]) {
                float gs[4], us[4], ds[4];
                pf_load_fc1_scales(sc_p, c_idx, lane, gs, us, ds);
                const float* ff0[4] = {a[0], a[1], a[2], a[3]};
                pf_fc1_flush_sub<4u>(sm.e.og, sm.e.ou, sm.e.ep, down_pre_btab, sub_stride_u32, td.sub_off,
                                     c_idx, nr, 0u, min(4u, ati), ff0, gs, us, ds, tid, is_up, j, lane, col_o, r2);
                if (ati > 4u) {
                    const float* ff1[4] = {a[4], a[5], a[6], a[7]};
                    pf_fc1_flush_sub<4u>(sm.e.og, sm.e.ou, sm.e.ep, down_pre_btab, sub_stride_u32, td.sub_off,
                                         c_idx, nr, 4u, min(4u, ati - 4u), ff1, gs, us, ds, tid, is_up, j, lane, col_o, r2);
                }
                if (ati > 8u) {
                    const float* ff2[2] = {a[8], a[9]};
                    pf_fc1_flush_sub<2u>(sm.e.og, sm.e.ou, sm.e.ep, down_pre_btab, sub_stride_u32, td.sub_off,
                                         c_idx, nr, 8u, ati - 8u, ff2, gs, us, ds, tid, is_up, j, lane, col_o, r2);
                }
            };
            emit_c(c0, acc0);
            emit_c(c1, acc1);
        }
    }
}

// Bank-conflict-free stride-132 5-subtile FC1 epilogue flush helper (2 flushes for BM=80!)
__device__ __forceinline__ void pf_fc1_flush_sub_132_5(
    float* sm_og,
    float* sm_ou,
    uint32_t* sm_ep,
    uint32_t* down_pre_btab,
    uint32_t sub_stride_u32,
    uint32_t sub_off,
    uint32_t c_idx,
    uint32_t nr,
    uint32_t k0,
    uint32_t kc,
    const float* const ff[5],
    const float gs[4],
    const float us[4],
    const float ds[4],
    uint32_t tid,
    uint32_t is_up,
    uint32_t j,
    uint32_t lane,
    uint32_t col_o,
    uint32_t r2)
{
    float* dst = is_up ? sm_ou : sm_og;
#pragma unroll
    for (uint32_t q = 0u; q < 5u; q++) {
        if (q >= kc) break;
        float* t = dst + q * (8u * 132u);
        t[r2 * 132u + col_o]             = ff[q][0] * kimi::MUL1_SCALE;
        t[r2 * 132u + col_o + 8u]        = ff[q][2] * kimi::MUL1_SCALE;
        t[(r2 + 1u) * 132u + col_o]      = ff[q][1] * kimi::MUL1_SCALE;
        t[(r2 + 1u) * 132u + col_o + 8u] = ff[q][3] * kimi::MUL1_SCALE;
    }
    __syncthreads();
#pragma unroll
    for (uint32_t s = 0u; s < 3u; s++) {
        uint32_t q = is_up * 3u + s;
        if (q < kc) {
            uint32_t r = (k0 + q) * 8u + j;
            float dv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (r < nr) {
                float4 gf = *reinterpret_cast<const float4*>(sm_og + q * (8u * 132u) + j * 132u + (lane << 2u));
                float4 uf = *reinterpret_cast<const float4*>(sm_ou + q * (8u * 132u) + j * 132u + (lane << 2u));
                float gv[4] = {gf.x, gf.y, gf.z, gf.w};
                float uv[4] = {uf.x, uf.y, uf.z, uf.w};
                kimi::wht128(gv, kimi::INV_SQRT128);
                kimi::wht128(uv, kimi::INV_SQRT128);
                dv[0] = kimi::situ_join_f32(gv[0] * gs[0], uv[0] * us[0], KIMI_SITU_BETA, KIMI_SITU_LIN_BETA) * ds[0];
                dv[1] = kimi::situ_join_f32(gv[1] * gs[1], uv[1] * us[1], KIMI_SITU_BETA, KIMI_SITU_LIN_BETA) * ds[1];
                dv[2] = kimi::situ_join_f32(gv[2] * gs[2], uv[2] * us[2], KIMI_SITU_BETA, KIMI_SITU_LIN_BETA) * ds[2];
                dv[3] = kimi::situ_join_f32(gv[3] * gs[3], uv[3] * us[3], KIMI_SITU_BETA, KIMI_SITU_LIN_BETA) * ds[3];
                kimi::wht128(dv, kimi::INV_SQRT128);
            }
            kimi::store_bfrag(sm_ep + q * 512u, j, lane, dv);
        }
    }
    __syncthreads();
    const uint32_t n_u4    = kc * 128u;
    const uint64_t dst_off = uint64_t(c_idx) * sub_stride_u32 + uint64_t(sub_off + k0) * 512u;
    if (tid < n_u4)        reinterpret_cast<uint4*>(down_pre_btab + dst_off)[tid]        = reinterpret_cast<const uint4*>(sm_ep)[tid];
    if (tid + 512u < n_u4) reinterpret_cast<uint4*>(down_pre_btab + dst_off)[tid + 512u] = reinterpret_cast<const uint4*>(sm_ep)[tid + 512u];
    __syncthreads();
}

// Stage 2D (Lever F2-A, KIMI_PF_MOE_PREWHT_FC1=1): 512-Thread 2xC BM=80 Pre-WHT ldmatrix FC1 (53,584 B SMEM, <=124 regs, 0 B spills!)
// Reads pre-WHT'd FP16 activations via cp.async16 into ONE XOR-swizzled sm.k.b[2][80][128] shared by Gate & Up,
// loads B-fragments directly with ldmatrix.x4/x2.b16, and applies per-kb scalar alpha = gate_su/up_su[kb*128+0] via __hmul2.
__global__ __launch_bounds__(512, 1)
void moe_v7_fc1_2xc_prewht_bm80_kernel(
    const __half* __restrict__ x_wht_f16,
    const MoeV7SignMeta* __restrict__ meta,
    const uint8_t* __restrict__ moe_blobs,
    const uint32_t* __restrict__ sorted_tok,
    const MoeV7Tile* __restrict__ tiles_fc1,
    const uint32_t* __restrict__ d_counts,
    uint32_t* __restrict__ d_work_ctr,
    uint32_t* __restrict__ down_pre_btab,
    uint32_t sub_stride_u32)
{
    if (meta->sign_in_ok == 0u) return;

    extern __shared__ __align__(128) unsigned char smem_raw[];
    MoeFc1PreWhtBm80Smem& sm = *reinterpret_cast<MoeFc1PreWhtBm80Smem*>(smem_raw);

    const uint32_t tid   = threadIdx.x;
    const uint32_t warp  = tid >> 5u;
    const uint32_t lane  = tid & 31u;
    const uint32_t is_up = warp >> 3u;
    const uint32_t j     = warp & 7u;
    const uint32_t l_in  = tid & 255u;

    const uint64_t pol       = kimi::l2_evict_first_policy();
    const kimi::WordMap wm   = kimi::map_word_pair<3u>(lane);
    const uint32_t tot_work  = d_counts[0];

    while (true) {
        if (tid == 0u) sm.work = atomicAdd(d_work_ctr, 1u);
        __syncthreads();
        const uint32_t t_idx = sm.work;
        if (t_idx >= tot_work) break;

        const MoeV7Tile td = tiles_fc1[t_idx];
        const bool keep_l2 = (td.expert_id & FC1_L2_KEEP_BIT) != 0u;
        const uint32_t eid = td.expert_id & FC1_EID_MASK;
        const uint32_t nr  = td.nr;
        const uint32_t ati = (nr + 7u) >> 3u;
        if (tid < nr) sm.toks[tid] = sorted_tok[td.start_off + tid];
        __syncthreads();

        const uint8_t* blob    = moe_blobs + uint64_t(eid) * KIMI_EXPERT_STRIDE_BYTES;
        const __half*  sc_p    = reinterpret_cast<const __half*>(blob + OFF_SCALES_F16);
        const uint8_t* wc_base = blob + (is_up ? OFF_UP_CODES : OFF_GATE_CODES);
        const __half*  su_p    = sc_p + (is_up ? SC_UP_SU : SC_GATE_SU);
        auto ld_wc = [&](const uint8_t* ptr) -> uint4 {
            return keep_l2 ? kimi::ld_stream_v4(ptr) : kimi::ld_evict_v4(ptr, pol);
        };

        const uint32_t n_u4   = nr << 4u;
        const uint32_t pad_u4 = ati << 7u;
        auto cp_b = [&](uint32_t st, uint32_t kb) {
            uint4* dst = sm.k.b[st];
            for (uint32_t i = tid; i < n_u4; i += 512u) {
                const uint32_t r   = i >> 4u;
                const uint32_t c16 = i & 15u;
                const uint32_t swz = c16 ^ (r & 7u);
                kimi::cp_async16(dst + (r << 4u) + swz,
                                 x_wht_f16 + uint64_t(sm.toks[r]) * KIMI_ROUTED_HIDDEN + (kb << 7u) + (c16 << 3u));
            }
            if (tid + n_u4 < pad_u4) {
                const uint32_t i   = tid + n_u4;
                const uint32_t r   = i >> 4u;
                const uint32_t c16 = i & 15u;
                const uint32_t swz = c16 ^ (r & 7u);
                dst[(r << 4u) + swz] = make_uint4(0u, 0u, 0u, 0u);
            }
            kimi::cp_async_commit();
        };

        for (uint32_t c_pair = 0u; c_pair < 2u; c_pair++) {
            const uint32_t c0 = c_pair * 2u;
            const uint32_t c1 = c0 + 1u;

            float acc0[10][4], acc1[10][4];
#pragma unroll
            for (uint32_t ti = 0u; ti < 10u; ti++) {
                acc0[ti][0] = acc0[ti][1] = acc0[ti][2] = acc0[ti][3] = 0.0f;
                acc1[ti][0] = acc1[ti][1] = acc1[ti][2] = acc1[ti][3] = 0.0f;
            }

            const uint8_t* wc0 = wc_base + uint64_t(c0) * 28u * 3072u;
            const uint8_t* wc1 = wc_base + uint64_t(c1) * 28u * 3072u;
            cp_b(0u, 0u);
            uint4 rw{};
            if (l_in < 192u) rw = ld_wc(wc0 + uint64_t(l_in) * 16u);
            kimi::cp_async_wait<0>();
            if (l_in < 192u) reinterpret_cast<uint4*>(sm.k.w[0][is_up])[l_in] = rw;
            __syncthreads();

            for (uint32_t kb = 0u; kb < 28u; kb++) {
                const uint32_t cur = kb & 1u, nxt = cur ^ 1u;
                if (kb + 1u < 28u) cp_b(nxt, kb + 1u);

                const uint16_t a_bits   = *reinterpret_cast<const uint16_t*>(su_p + (kb << 7u));
                const uint32_t alpha_h2 = (uint32_t(a_bits) << 16u) | uint32_t(a_bits);

                if (l_in < 192u) rw = ld_wc(wc1 + uint64_t(kb) * 3072u + uint64_t(l_in) * 16u);
                pf_mma_k1p5_prewht_dispatch<10u>(ati, sm.k.w[0][is_up], sm.k.b[cur], alpha_h2, j, lane, wm, acc0);
                if (l_in < 192u) reinterpret_cast<uint4*>(sm.k.w[1][is_up])[l_in] = rw;
                half_cta_sync(is_up);

                if (kb + 1u < 28u && l_in < 192u) {
                    rw = ld_wc(wc0 + uint64_t(kb + 1u) * 3072u + uint64_t(l_in) * 16u);
                }
                pf_mma_k1p5_prewht_dispatch<10u>(ati, sm.k.w[1][is_up], sm.k.b[cur], alpha_h2, j, lane, wm, acc1);
                if (kb + 1u < 28u) {
                    if (l_in < 192u) reinterpret_cast<uint4*>(sm.k.w[0][is_up])[l_in] = rw;
                    kimi::cp_async_wait<0>();
                    __syncthreads();
                }
            }
            __syncthreads();

            const uint32_t col_o = (j << 4u) + (lane >> 2u);
            const uint32_t r2    = (lane & 3u) << 1u;
            auto emit_c = [&](uint32_t c_idx, float a[10][4]) {
                float gs[4], us[4], ds[4];
                pf_load_fc1_scales(sc_p, c_idx, lane, gs, us, ds);
                const float* ff0[5] = {a[0], a[1], a[2], a[3], a[4]};
                pf_fc1_flush_sub_132_5(sm.e.og, sm.e.ou, sm.e.ep, down_pre_btab, sub_stride_u32, td.sub_off,
                                       c_idx, nr, 0u, min(5u, ati), ff0, gs, us, ds, tid, is_up, j, lane, col_o, r2);
                if (ati > 5u) {
                    const float* ff1[5] = {a[5], a[6], a[7], a[8], a[9]};
                    pf_fc1_flush_sub_132_5(sm.e.og, sm.e.ou, sm.e.ep, down_pre_btab, sub_stride_u32, td.sub_off,
                                           c_idx, nr, 5u, ati - 5u, ff1, gs, us, ds, tid, is_up, j, lane, col_o, r2);
                }
            };
            emit_c(c0, acc0);
            emit_c(c1, acc1);
        }
    }
}

// Stage 3: BM=128 Down reading subpacked down_pre_btab -> L2-Resident 512-col tile_out (normal WB store!)
__global__ __launch_bounds__(256, 2)
void moe_v7_down_bm128_subpacked_kernel(
    const uint32_t* __restrict__ down_pre_btab,
    uint32_t sub_stride_u32,
    const uint8_t* __restrict__ moe_blobs,
    const float* __restrict__ sorted_gate,
    const MoeV7Tile* __restrict__ tiles128,
    const MoeV7SbDesc* __restrict__ d_sbs,
    const uint32_t* __restrict__ d_counts,
    uint32_t sb_idx,
    uint32_t ob0,
    uint32_t ob_cnt,
    float* __restrict__ tile_out,
    uint32_t out_stride_cols,
    uint32_t* __restrict__ d_work_ctr)
{
    if (sb_idx >= d_counts[2]) return;
    MoeV7SbDesc sb = d_sbs[sb_idx];
    uint32_t tot_work = (sb.t1 - sb.t0) * ob_cnt;

    __shared__ union {
        struct {
            alignas(16) uint32_t btab[10240]; // 40 KB (double-buffered 2x5120 for ati<=10, single-buffered for ati>10)
            alignas(16) uint32_t wt[2][768];  //  6 KB
        } k;
        alignas(16) float out[10u * 8u * 132u]; // 42,240 B <= 47,104 B (zero bank-conflict stride 132, single pass for ati<=10!)
    } sm;
    __shared__ float sm_gates[128];                   // 512 B -> 47,632 B (2 CTAs/SM!)

    uint32_t tid  = threadIdx.x;
    uint32_t j    = tid >> 5u;
    uint32_t lane = tid & 31u;
    uint64_t pol  = kimi::l2_evict_first_policy();
    kimi::WordMap wm = kimi::map_word_pair<3u>(lane);
    __shared__ uint32_t sm_work;

    while (true) {
        if (tid == 0u) sm_work = atomicAdd(d_work_ctr, 1u);
        __syncthreads();
        uint32_t work = sm_work;
        if (work >= tot_work) break;

        uint32_t bt   = work / ob_cnt;
        uint32_t ob_r = work - bt * ob_cnt;
        uint32_t ob   = ob0 + ob_r;
        MoeV7Tile td  = tiles128[sb.t0 + bt];
        uint32_t nr   = td.nr;
        uint32_t ati  = (nr + 7u) >> 3u;
        uint32_t sb_row0 = td.start_off - sb.pair0;
        if (tid < nr) sm_gates[tid] = sorted_gate[td.start_off + tid];

        const uint8_t*  blob  = moe_blobs + uint64_t(td.expert_id) * KIMI_EXPERT_STRIDE_BYTES;
        const uint8_t*  wbase = blob + OFF_DOWN_CODES + uint64_t(ob) * 4u * 3072u;
        const uint32_t* xbase = down_pre_btab + uint64_t(td.sub_off) * 512u;

        float acc_lo[8][4], acc_hi[8][4];
#pragma unroll
        for (uint32_t ti = 0u; ti < 8u; ti++) {
            acc_lo[ti][0] = acc_lo[ti][1] = acc_lo[ti][2] = acc_lo[ti][3] = 0.0f;
            acc_hi[ti][0] = acc_hi[ti][1] = acc_hi[ti][2] = acc_hi[ti][3] = 0.0f;
        }
        uint32_t nv4 = ati * 128u;
        if (ati <= 10u) {
            auto cp_st = [&](uint32_t st, uint32_t kb) {
                const uint32_t* src = xbase + uint64_t(kb) * sub_stride_u32;
                for (uint32_t i = tid; i < nv4; i += 256u) {
                    kimi::cp_async16(sm.k.btab + st * 5120u + (i << 2u), src + (i << 2u));
                }
                kimi::cp_async_commit();
            };
            cp_st(0u, 0u);
            if (tid < 192u) reinterpret_cast<uint4*>(sm.k.wt[0])[tid] = kimi::ld_evict_v4(wbase + uint64_t(tid) * 16u, pol);
            kimi::cp_async_wait<0>();
            __syncthreads();
            for (uint32_t kb = 0u; kb < 4u; kb++) {
                uint32_t cur = kb & 1u, nxt = cur ^ 1u;
                uint4 rw{};
                if (kb + 1u < 4u) {
                    cp_st(nxt, kb + 1u);
                    if (tid < 192u) rw = kimi::ld_evict_v4(wbase + uint64_t(kb + 1u) * 3072u + uint64_t(tid) * 16u, pol);
                }
                pf_mma_k1p5_bm128_dispatch(ati, sm.k.wt[cur], sm.k.btab + cur * 5120u, j, lane, wm, acc_lo, acc_hi);
                if (kb + 1u < 4u) {
                    if (tid < 192u) reinterpret_cast<uint4*>(sm.k.wt[nxt])[tid] = rw;
                    kimi::cp_async_wait<0>();
                    __syncthreads();
                }
            }
        } else {
            if (tid < 192u) reinterpret_cast<uint4*>(sm.k.wt[0])[tid] = kimi::ld_evict_v4(wbase + uint64_t(tid) * 16u, pol);
            for (uint32_t kb = 0u; kb < 4u; kb++) {
                if (kb > 0u) __syncthreads();
                const uint32_t* src = xbase + uint64_t(kb) * sub_stride_u32;
                for (uint32_t i = tid; i < nv4; i += 256u) {
                    kimi::cp_async16(sm.k.btab + (i << 2u), src + (i << 2u));
                }
                kimi::cp_async_commit();
                uint32_t* cur_w = sm.k.wt[kb & 1u];
                uint32_t* nxt_w = sm.k.wt[(kb & 1u) ^ 1u];
                if (kb + 1u < 4u && tid < 192u) {
                    reinterpret_cast<uint4*>(nxt_w)[tid] = kimi::ld_evict_v4(wbase + uint64_t(kb + 1u) * 3072u + uint64_t(tid) * 16u, pol);
                }
                kimi::cp_async_wait<0>();
                __syncthreads();
                pf_mma_k1p5_bm128_dispatch(ati, cur_w, sm.k.btab, j, lane, wm, acc_lo, acc_hi);
            }
        }
        __syncthreads();

        uint32_t col_o = (j << 4u) + (lane >> 2u);
        uint32_t r2    = (lane & 3u) << 1u;
        uint32_t gbase = (ob << 7u) + (lane << 2u);
        uint32_t cbase = (ob_r << 7u) + (lane << 2u);
        uint2 dsv2 = *reinterpret_cast<const uint2*>(reinterpret_cast<const __half*>(blob + OFF_SCALES_F16) + SC_DOWN_SV + gbase);
        const __half2* dsv = reinterpret_cast<const __half2*>(&dsv2);
        float sc[4] = {__half2float(dsv[0].x), __half2float(dsv[0].y), __half2float(dsv[1].x), __half2float(dsv[1].y)};

        if (ati <= 10u) {
#pragma unroll
            for (uint32_t ti = 0u; ti < 8u; ti++) {
                if (ti >= ati) break;
                float* tile = sm.out + ti * (8u * 132u);
                tile[r2 * 132u + col_o]             = acc_lo[ti][0] * kimi::MUL1_SCALE;
                tile[r2 * 132u + col_o + 8u]        = acc_lo[ti][2] * kimi::MUL1_SCALE;
                tile[(r2 + 1u) * 132u + col_o]      = acc_lo[ti][1] * kimi::MUL1_SCALE;
                tile[(r2 + 1u) * 132u + col_o + 8u] = acc_lo[ti][3] * kimi::MUL1_SCALE;
            }
            if (ati > 8u) {
#pragma unroll
                for (uint32_t ti = 0u; ti < 2u; ti++) {
                    if (8u + ti >= ati) break;
                    float* tile = sm.out + (8u + ti) * (8u * 132u);
                    tile[r2 * 132u + col_o]             = acc_hi[ti][0] * kimi::MUL1_SCALE;
                    tile[r2 * 132u + col_o + 8u]        = acc_hi[ti][2] * kimi::MUL1_SCALE;
                    tile[(r2 + 1u) * 132u + col_o]      = acc_hi[ti][1] * kimi::MUL1_SCALE;
                    tile[(r2 + 1u) * 132u + col_o + 8u] = acc_hi[ti][3] * kimi::MUL1_SCALE;
                }
            }
            __syncthreads();
#pragma unroll
            for (uint32_t ti = 0u; ti < 10u; ti++) {
                if (ti >= ati) break;
                uint32_t r = ti * 8u + j;
                if (r < nr) {
                    float4 yf = *reinterpret_cast<const float4*>(sm.out + ti * (8u * 132u) + j * 132u + (lane << 2u));
                    float yv[4] = {yf.x, yf.y, yf.z, yf.w};
                    kimi::wht128(yv, kimi::INV_SQRT128);
                    float gw = sm_gates[r];
                    float* dst = tile_out + uint64_t(sb_row0 + r) * out_stride_cols + cbase;
                    *reinterpret_cast<float4*>(dst) = make_float4(
                        yv[0] * sc[0] * gw, yv[1] * sc[1] * gw, yv[2] * sc[2] * gw, yv[3] * sc[3] * gw);
                }
            }
            __syncthreads();
        } else {
            auto emit_half = [&](uint32_t ti_base, uint32_t n_sub, const float a[8][4]) {
                if (n_sub == 0u) return;
#pragma unroll
                for (uint32_t ti = 0u; ti < 8u; ti++) {
                    if (ti >= n_sub) break;
                    float* tile = sm.out + ti * (8u * 132u);
                    tile[r2 * 132u + col_o]             = a[ti][0] * kimi::MUL1_SCALE;
                    tile[r2 * 132u + col_o + 8u]        = a[ti][2] * kimi::MUL1_SCALE;
                    tile[(r2 + 1u) * 132u + col_o]      = a[ti][1] * kimi::MUL1_SCALE;
                    tile[(r2 + 1u) * 132u + col_o + 8u] = a[ti][3] * kimi::MUL1_SCALE;
                }
                __syncthreads();
#pragma unroll
                for (uint32_t ti = 0u; ti < 8u; ti++) {
                    uint32_t r = (ti_base + ti) * 8u + j;
                    if (r < nr) {
                        float4 yf = *reinterpret_cast<const float4*>(sm.out + ti * (8u * 132u) + j * 132u + (lane << 2u));
                        float yv[4] = {yf.x, yf.y, yf.z, yf.w};
                        kimi::wht128(yv, kimi::INV_SQRT128);
                        float gw = sm_gates[r];
                        float* dst = tile_out + uint64_t(sb_row0 + r) * out_stride_cols + cbase;
                        *reinterpret_cast<float4*>(dst) = make_float4(
                            yv[0] * sc[0] * gw, yv[1] * sc[1] * gw, yv[2] * sc[2] * gw, yv[3] * sc[3] * gw);
                    }
                }
                __syncthreads();
            };
            emit_half(0u, 8u, acc_lo);
            emit_half(8u, ati - 8u, acc_hi);
        }
    }
}

// Stage 4: Barrierless 1-Warp-Per-Token Scatter-Reduce with ld.global.cs.v4 (consumed once -> zero L2 bloat!)
// Also handles nsb == 0 cleanly on sb_idx == 0 by zero-initializing out_f32 for this ob chunk!
__global__ __launch_bounds__(256, 4)
void moe_v7_scatter_1warp_kernel(
    const float* __restrict__ tile_out,
    const uint32_t* __restrict__ sorted_pair_loc,
    const MoeV7SbDesc* __restrict__ d_sbs,
    const uint32_t* __restrict__ d_counts,
    uint32_t sb_idx,
    uint32_t ob0,
    uint32_t ob_cnt,
    uint32_t tile_stride_cols,
    float* __restrict__ out_f32,
    uint32_t M)
{
    uint32_t nsb = d_counts[2];
    if (sb_idx >= nsb && sb_idx > 0u) return;

    uint32_t tok  = (blockIdx.x * 256u + threadIdx.x) >> 5u;
    if (tok >= M) return;
    uint32_t lane = threadIdx.x & 31u;

    float4* out4   = reinterpret_cast<float4*>(out_f32 + uint64_t(tok) * KIMI_ROUTED_HIDDEN + ob0 * 128u);
    uint32_t max_c4 = ob_cnt * 32u;

    if (nsb == 0u) {
        for (uint32_t c4 = lane; c4 < max_c4; c4 += 32u) out4[c4] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }

    MoeV7SbDesc sb = d_sbs[sb_idx];
    bool is_first  = (sb_idx == 0u);
    uint32_t row_off = 0u, in_sb = 0u;
    if (lane < KIMI_TOP_K) {
        uint32_t pos = sorted_pair_loc[uint64_t(tok) * KIMI_TOP_K + lane];
        in_sb   = (pos >= sb.pair0 && pos < sb.pair1) ? 1u : 0u;
        row_off = pos - sb.pair0;
    }
    uint32_t mask = __ballot_sync(0xFFFFFFFFu, in_sb != 0u);
    if (mask == 0u && !is_first) return;

    if (max_c4 == 128u) {
        float4 a0 = is_first ? make_float4(0.0f, 0.0f, 0.0f, 0.0f) : out4[lane];
        float4 a1 = is_first ? make_float4(0.0f, 0.0f, 0.0f, 0.0f) : out4[lane + 32u];
        float4 a2 = is_first ? make_float4(0.0f, 0.0f, 0.0f, 0.0f) : out4[lane + 64u];
        float4 a3 = is_first ? make_float4(0.0f, 0.0f, 0.0f, 0.0f) : out4[lane + 96u];
        uint32_t m = mask;
        while (m != 0u) {
            uint32_t l0 = static_cast<uint32_t>(__ffs(static_cast<int>(m)) - 1);
            uint32_t m1 = m & (m - 1u);
            uint32_t lr0 = __shfl_sync(0xFFFFFFFFu, row_off, l0);
            const float* s0 = tile_out + uint64_t(lr0) * tile_stride_cols + (lane << 2u);
            float4 v0 = ld_cs_f4(s0);
            float4 v1 = ld_cs_f4(s0 + 128u);
            float4 v2 = ld_cs_f4(s0 + 256u);
            float4 v3 = ld_cs_f4(s0 + 384u);
            if (m1 != 0u) {
                uint32_t l1 = static_cast<uint32_t>(__ffs(static_cast<int>(m1)) - 1);
                uint32_t lr1 = __shfl_sync(0xFFFFFFFFu, row_off, l1);
                const float* s1 = tile_out + uint64_t(lr1) * tile_stride_cols + (lane << 2u);
                float4 u0 = ld_cs_f4(s1);
                float4 u1 = ld_cs_f4(s1 + 128u);
                float4 u2 = ld_cs_f4(s1 + 256u);
                float4 u3 = ld_cs_f4(s1 + 384u);
                a0.x += v0.x; a0.y += v0.y; a0.z += v0.z; a0.w += v0.w;
                a1.x += v1.x; a1.y += v1.y; a1.z += v1.z; a1.w += v1.w;
                a2.x += v2.x; a2.y += v2.y; a2.z += v2.z; a2.w += v2.w;
                a3.x += v3.x; a3.y += v3.y; a3.z += v3.z; a3.w += v3.w;
                a0.x += u0.x; a0.y += u0.y; a0.z += u0.z; a0.w += u0.w;
                a1.x += u1.x; a1.y += u1.y; a1.z += u1.z; a1.w += u1.w;
                a2.x += u2.x; a2.y += u2.y; a2.z += u2.z; a2.w += u2.w;
                a3.x += u3.x; a3.y += u3.y; a3.z += u3.z; a3.w += u3.w;
                m = m1 & (m1 - 1u);
            } else {
                a0.x += v0.x; a0.y += v0.y; a0.z += v0.z; a0.w += v0.w;
                a1.x += v1.x; a1.y += v1.y; a1.z += v1.z; a1.w += v1.w;
                a2.x += v2.x; a2.y += v2.y; a2.z += v2.z; a2.w += v2.w;
                a3.x += v3.x; a3.y += v3.y; a3.z += v3.z; a3.w += v3.w;
                m = 0u;
            }
        }
        out4[lane]       = a0;
        out4[lane + 32u] = a1;
        out4[lane + 64u] = a2;
        out4[lane + 96u] = a3;
        return;
    }

    for (uint32_t c4 = lane; c4 < max_c4; c4 += 32u) {
        float4 acc = is_first ? make_float4(0.0f, 0.0f, 0.0f, 0.0f) : out4[c4];
        uint32_t m = mask;
        while (m != 0u) {
            uint32_t src_lane = static_cast<uint32_t>(__ffs(static_cast<int>(m)) - 1);
            uint32_t lr = __shfl_sync(0xFFFFFFFFu, row_off, src_lane);
            const float* src = tile_out + uint64_t(lr) * tile_stride_cols + (c4 << 2u);
            float4 v = ld_cs_f4(src);
            acc.x += v.x;
            acc.y += v.y;
            acc.z += v.z;
            acc.w += v.w;
            m &= (m - 1u);
        }
        out4[c4] = acc;
    }
}

// Explicit SMEM layouts for Multi-OB Tile-Persistent Fused-Scatter Down kernels
struct alignas(16) MoeDown2CtaSmem {
    union {
        struct {
            uint32_t btab[10240];   // 40,960 B (2x5120 for ati<=10, single-buffered for ati>10)
            uint32_t wt[2][768];    //  6,144 B -> Total k = 47,104 B
        } k;
        float out[10u * 8u * 132u]; // 42,240 B <= 47,104 B (bank-conflict-free stride 132)
    };
    float    gates[128u];           //    512 B
    uint32_t toks[128u];            //    512 B
    uint32_t work;                  //      4 B
    MoeV7Tile td;                   //     16 B -> Total = 48,160 B <= 49,152 B (2 CTAs/SM!)
};
static_assert(sizeof(MoeDown2CtaSmem) <= 49152u, "MoeDown2CtaSmem must fit <= 48 KiB static SMEM for 2 CTAs/SM");

template <uint32_t OUT_SUBS>
struct alignas(16) MoeDownSmemBtabT {
    uint32_t btab[4u * 5120u];              // 81,920 B (ati<=10: all 4 kb SMEM-resident across all ob_r; ati>10: 2x8192 double-buffered)
    union {
        uint32_t wt[2][768];                //  6,144 B
        float    out[OUT_SUBS * 8u * 132u]; // 12,672 B (3 subtiles) or 16,896 B (4 subtiles), stride 132
    } u;
    float    gates[128u];                   //    512 B
    uint32_t toks[128u];                    //    512 B
    uint32_t work;                          //      4 B -> Total = 95,632 B (3 subs) or 99,856 B (4 subs) <= 101,376 B!
};
using MoeDownSmemBtab  = MoeDownSmemBtabT<3u>;
using MoeDownSmemBtab4 = MoeDownSmemBtabT<4u>;
static_assert(sizeof(MoeDownSmemBtab)  == 95632u,  "MoeDownSmemBtab must be 95,632 B");
static_assert(sizeof(MoeDownSmemBtab)  <= 98304u,  "MoeDownSmemBtab must fit <= 96 KiB opt-in SMEM");
static_assert(sizeof(MoeDownSmemBtab4) == 99856u,  "MoeDownSmemBtab4 must be 99,856 B");
static_assert(sizeof(MoeDownSmemBtab4) <= 101376u, "MoeDownSmemBtab4 must fit <= 101,376 B SM121a opt-in SMEM");

struct alignas(16) MoeDownPostWht512Smem {
    uint32_t btab[4u * 5120u];  // 81,920 B (all 4 kb x 10 subtiles SMEM-resident across all ob_r, BM=80 -> ati<=10 always!)
    uint32_t wt[2][2][768];     // 12,288 B (double-buffered trellis codes for Half 0 [ob] & Half 1 [ob+1])
    float    gates[80u];        //    320 B
    uint32_t toks[80u];         //    320 B
    uint32_t work;              //      4 B -> Total = 94,864 B <= 101,376 B (sm.u.out 16,896 B deleted!)
};
static_assert(sizeof(MoeDownPostWht512Smem) == 94864u,  "MoeDownPostWht512Smem must be 94,864 B");
static_assert(sizeof(MoeDownPostWht512Smem) <= 101376u, "MoeDownPostWht512Smem must fit <= 101,376 B SM121a opt-in SMEM");

// Stage 3B: 2-CTA/SM Multi-OB Tile-Persistent Down + ati<=8 2xOB + Fused Q14.17/FP32 Scatter
// Eliminates tile_out DRAM round-trips (det_bit_diffs == 0 for Q14.17 MODE=3, 0 B spills!).
template <int SCATTER_MODE, bool ENABLE_2XOB>
__global__ __launch_bounds__(256, 2)
void moe_v7_down_bm128_fused_scatter_kernel(
    const uint32_t* __restrict__ down_pre_btab,
    uint32_t sub_stride_u32,
    const uint8_t* __restrict__ moe_blobs,
    const uint32_t* __restrict__ sorted_tok,
    const float* __restrict__ sorted_gate,
    const MoeV7Tile* __restrict__ tiles128,
    const uint32_t* __restrict__ d_counts,
    uint32_t ob0,
    uint32_t ob_cnt,
    float* __restrict__ out_f32,
    uint32_t* __restrict__ d_work_ctr,
    const uint32_t* __restrict__ run_only_if_zero = nullptr)
{
    if (run_only_if_zero != nullptr && *run_only_if_zero != 0u) return;

    __shared__ MoeDown2CtaSmem sm;

    const uint32_t tid   = threadIdx.x;
    const uint32_t j     = tid >> 5u;
    const uint32_t lane  = tid & 31u;
    const kimi::WordMap wm = kimi::map_word_pair<3u>(lane);

    auto scatter_4 = [&](uint32_t tok, uint32_t col_base, const float yv[4], const float sc[4], float gw) {
        if constexpr (SCATTER_MODE == 3) {
            int32_t* dst = reinterpret_cast<int32_t*>(out_f32) + uint64_t(tok) * KIMI_ROUTED_HIDDEN + col_base;
            red_add_s32(dst + 0, f32_to_q14_17(yv[0] * sc[0] * gw));
            red_add_s32(dst + 1, f32_to_q14_17(yv[1] * sc[1] * gw));
            red_add_s32(dst + 2, f32_to_q14_17(yv[2] * sc[2] * gw));
            red_add_s32(dst + 3, f32_to_q14_17(yv[3] * sc[3] * gw));
        } else {
            float* dst = out_f32 + uint64_t(tok) * KIMI_ROUTED_HIDDEN + col_base;
            red_add_f32(dst + 0, yv[0] * sc[0] * gw);
            red_add_f32(dst + 1, yv[1] * sc[1] * gw);
            red_add_f32(dst + 2, yv[2] * sc[2] * gw);
            red_add_f32(dst + 3, yv[3] * sc[3] * gw);
        }
    };

    while (true) {
        if (tid == 0u) {
            uint32_t bt = atomicAdd(d_work_ctr, 1u);
            sm.work = bt;
            if (bt < d_counts[1]) sm.td = tiles128[bt];
        }
        __syncthreads();
        if (sm.work >= d_counts[1]) break;

        const uint32_t ati = (sm.td.nr + 7u) >> 3u;
        if (tid < sm.td.nr) {
            sm.gates[tid] = sorted_gate[sm.td.start_off + tid];
            sm.toks[tid]  = sorted_tok[sm.td.start_off + tid];
        }

        auto cp_st = [&](uint32_t st, uint32_t kb) {
            const uint32_t nv4 = ati << 7u;
            const uint32_t* src = down_pre_btab + uint64_t(sm.td.sub_off) * 512u + uint64_t(kb) * sub_stride_u32;
            for (uint32_t i = tid; i < nv4; i += 256u) {
                kimi::cp_async16(sm.k.btab + st * 5120u + (i << 2u), src + (i << 2u));
            }
            kimi::cp_async_commit();
        };

        auto load_down_scales = [&](uint32_t gbase, float sc[4]) {
            const uint8_t* blob = moe_blobs + uint64_t(sm.td.expert_id) * KIMI_EXPERT_STRIDE_BYTES;
            uint2 dsv2 = *reinterpret_cast<const uint2*>(
                reinterpret_cast<const __half*>(blob + OFF_SCALES_F16) + SC_DOWN_SV + gbase);
            const __half2* dsv = reinterpret_cast<const __half2*>(&dsv2);
            sc[0] = __half2float(dsv[0].x);
            sc[1] = __half2float(dsv[0].y);
            sc[2] = __half2float(dsv[1].x);
            sc[3] = __half2float(dsv[1].y);
        };

        auto emit_half = [&](uint32_t col_base, const float sc[4], uint32_t ti_base, uint32_t n_sub, const float a[8][4]) {
            if (n_sub == 0u) return;
            const uint32_t col_o = (j << 4u) + (lane >> 2u);
            const uint32_t r2    = (lane & 3u) << 1u;
#pragma unroll
            for (uint32_t ti = 0u; ti < 8u; ti++) {
                if (ti >= n_sub) break;
                float* tile = sm.out + ti * (8u * 132u);
                tile[r2 * 132u + col_o]             = a[ti][0] * kimi::MUL1_SCALE;
                tile[r2 * 132u + col_o + 8u]        = a[ti][2] * kimi::MUL1_SCALE;
                tile[(r2 + 1u) * 132u + col_o]      = a[ti][1] * kimi::MUL1_SCALE;
                tile[(r2 + 1u) * 132u + col_o + 8u] = a[ti][3] * kimi::MUL1_SCALE;
            }
            __syncthreads();
            const uint32_t nr = sm.td.nr;
#pragma unroll 1
            for (uint32_t ti = 0u; ti < n_sub; ti++) {
                uint32_t r = (ti_base + ti) * 8u + j;
                if (r < nr) {
                    float4 yf = *reinterpret_cast<const float4*>(sm.out + ti * (8u * 132u) + j * 132u + (lane << 2u));
                    float yv[4] = {yf.x, yf.y, yf.z, yf.w};
                    kimi::wht128(yv, kimi::INV_SQRT128);
                    scatter_4(sm.toks[r], col_base, yv, sc, sm.gates[r]);
                }
            }
            __syncthreads();
        };

        uint32_t ob = ob0;
        const uint32_t ob_end = ob0 + ob_cnt;
        // Fast-path for ati <= 8 (<= 64 rows): fuse 2 output blocks (ob, ob+1) in acc_lo/acc_hi
        // reusing the exact same 64 FP32 accumulators (0 extra regs) and halving btab cp.async traffic!
        if constexpr (ENABLE_2XOB) {
            if (ati <= 8u) {
                for (; ob + 1u < ob_end; ob += 2u) {
                    const uint8_t* wbase0 = moe_blobs + uint64_t(sm.td.expert_id) * KIMI_EXPERT_STRIDE_BYTES
                                            + OFF_DOWN_CODES + uint64_t(ob) * 4u * 3072u;

                    float acc_lo[8][4], acc_hi[8][4];
#pragma unroll
                    for (uint32_t ti = 0u; ti < 8u; ti++) {
                        acc_lo[ti][0] = acc_lo[ti][1] = acc_lo[ti][2] = acc_lo[ti][3] = 0.0f;
                        acc_hi[ti][0] = acc_hi[ti][1] = acc_hi[ti][2] = acc_hi[ti][3] = 0.0f;
                    }

                    cp_st(0u, 0u);
                    if (tid < 192u) {
                        reinterpret_cast<uint4*>(sm.k.wt[0])[tid] = kimi::ld_evict_v4(wbase0 + uint64_t(tid) * 16u, kimi::l2_evict_first_policy());
                    }
                    kimi::cp_async_wait<0>();
                    __syncthreads();

                    for (uint32_t kb = 0u; kb < 4u; kb++) {
                        const uint32_t cur = kb & 1u, nxt = cur ^ 1u;
                        if (kb + 1u < 4u) cp_st(nxt, kb + 1u);
                        uint4 rw{};
                        if (tid < 192u) {
                            rw = kimi::ld_evict_v4(wbase0 + uint64_t(kb + 4u) * 3072u + uint64_t(tid) * 16u, kimi::l2_evict_first_policy());
                        }
                        pf_mma_k1p5_dispatch<8u>(ati, sm.k.wt[0], sm.k.btab + cur * 5120u, j, lane, wm, acc_lo);
                        if (tid < 192u) reinterpret_cast<uint4*>(sm.k.wt[1])[tid] = rw;
                        __syncthreads();

                        if (kb + 1u < 4u && tid < 192u) {
                            rw = kimi::ld_evict_v4(wbase0 + uint64_t(kb + 1u) * 3072u + uint64_t(tid) * 16u, kimi::l2_evict_first_policy());
                        }
                        pf_mma_k1p5_dispatch<8u>(ati, sm.k.wt[1], sm.k.btab + cur * 5120u, j, lane, wm, acc_hi);
                        if (kb + 1u < 4u) {
                            if (tid < 192u) reinterpret_cast<uint4*>(sm.k.wt[0])[tid] = rw;
                            kimi::cp_async_wait<0>();
                            __syncthreads();
                        }
                    }
                    __syncthreads();

                    {
                        uint32_t gbase0 = (ob << 7u) + (lane << 2u);
                        float sc0[4];
                        load_down_scales(gbase0, sc0);
                        emit_half(gbase0, sc0, 0u, ati, acc_lo);
                    }
                    {
                        uint32_t gbase1 = ((ob + 1u) << 7u) + (lane << 2u);
                        float sc1[4];
                        load_down_scales(gbase1, sc1);
                        emit_half(gbase1, sc1, 0u, ati, acc_hi);
                    }
                }
            }
        }

        // Standard tile-persistent multi-OB path (handles ati > 8 and odd ob_cnt tail for ati <= 8)
        for (; ob < ob_end; ob++) {
            const uint8_t* wbase = moe_blobs + uint64_t(sm.td.expert_id) * KIMI_EXPERT_STRIDE_BYTES
                                   + OFF_DOWN_CODES + uint64_t(ob) * 4u * 3072u;

            float acc_lo[8][4], acc_hi[8][4];
#pragma unroll
            for (uint32_t ti = 0u; ti < 8u; ti++) {
                acc_lo[ti][0] = acc_lo[ti][1] = acc_lo[ti][2] = acc_lo[ti][3] = 0.0f;
                acc_hi[ti][0] = acc_hi[ti][1] = acc_hi[ti][2] = acc_hi[ti][3] = 0.0f;
            }

            if (ati <= 10u) {
                cp_st(0u, 0u);
                if (tid < 192u) {
                    reinterpret_cast<uint4*>(sm.k.wt[0])[tid] = kimi::ld_evict_v4(wbase + uint64_t(tid) * 16u, kimi::l2_evict_first_policy());
                }
                kimi::cp_async_wait<0>();
                __syncthreads();
                for (uint32_t kb = 0u; kb < 4u; kb++) {
                    const uint32_t cur = kb & 1u, nxt = cur ^ 1u;
                    uint4 rw{};
                    if (kb + 1u < 4u) {
                        cp_st(nxt, kb + 1u);
                        if (tid < 192u) {
                            rw = kimi::ld_evict_v4(wbase + uint64_t(kb + 1u) * 3072u + uint64_t(tid) * 16u, kimi::l2_evict_first_policy());
                        }
                    }
                    pf_mma_k1p5_bm128_dispatch(ati, sm.k.wt[cur], sm.k.btab + cur * 5120u, j, lane, wm, acc_lo, acc_hi);
                    if (kb + 1u < 4u) {
                        if (tid < 192u) reinterpret_cast<uint4*>(sm.k.wt[nxt])[tid] = rw;
                        kimi::cp_async_wait<0>();
                        __syncthreads();
                    }
                }
            } else {
                if (tid < 192u) {
                    reinterpret_cast<uint4*>(sm.k.wt[0])[tid] = kimi::ld_evict_v4(wbase + uint64_t(tid) * 16u, kimi::l2_evict_first_policy());
                }
                for (uint32_t kb = 0u; kb < 4u; kb++) {
                    if (kb > 0u) __syncthreads();
                    const uint32_t nv4 = ati << 7u;
                    const uint32_t* src = down_pre_btab + uint64_t(sm.td.sub_off) * 512u + uint64_t(kb) * sub_stride_u32;
                    for (uint32_t i = tid; i < nv4; i += 256u) {
                        kimi::cp_async16(sm.k.btab + (i << 2u), src + (i << 2u));
                    }
                    kimi::cp_async_commit();
                    uint32_t* cur_w = sm.k.wt[kb & 1u];
                    uint32_t* nxt_w = sm.k.wt[(kb & 1u) ^ 1u];
                    if (kb + 1u < 4u && tid < 192u) {
                        reinterpret_cast<uint4*>(nxt_w)[tid] = kimi::ld_evict_v4(wbase + uint64_t(kb + 1u) * 3072u + uint64_t(tid) * 16u, kimi::l2_evict_first_policy());
                    }
                    kimi::cp_async_wait<0>();
                    __syncthreads();
                    pf_mma_k1p5_bm128_dispatch(ati, cur_w, sm.k.btab, j, lane, wm, acc_lo, acc_hi);
                }
            }
            __syncthreads();

            const uint32_t gbase    = (ob << 7u) + (lane << 2u);
            const uint32_t col_base = gbase;
            float sc[4];
            load_down_scales(gbase, sc);

            if (ati <= 10u) {
                const uint32_t col_o = (j << 4u) + (lane >> 2u);
                const uint32_t r2    = (lane & 3u) << 1u;
#pragma unroll
                for (uint32_t ti = 0u; ti < 8u; ti++) {
                    if (ti >= ati) break;
                    float* tile = sm.out + ti * (8u * 132u);
                    tile[r2 * 132u + col_o]             = acc_lo[ti][0] * kimi::MUL1_SCALE;
                    tile[r2 * 132u + col_o + 8u]        = acc_lo[ti][2] * kimi::MUL1_SCALE;
                    tile[(r2 + 1u) * 132u + col_o]      = acc_lo[ti][1] * kimi::MUL1_SCALE;
                    tile[(r2 + 1u) * 132u + col_o + 8u] = acc_lo[ti][3] * kimi::MUL1_SCALE;
                }
                if (ati > 8u) {
#pragma unroll
                    for (uint32_t ti = 0u; ti < 2u; ti++) {
                        if (8u + ti >= ati) break;
                        float* tile = sm.out + (8u + ti) * (8u * 132u);
                        tile[r2 * 132u + col_o]             = acc_hi[ti][0] * kimi::MUL1_SCALE;
                        tile[r2 * 132u + col_o + 8u]        = acc_hi[ti][2] * kimi::MUL1_SCALE;
                        tile[(r2 + 1u) * 132u + col_o]      = acc_hi[ti][1] * kimi::MUL1_SCALE;
                        tile[(r2 + 1u) * 132u + col_o + 8u] = acc_hi[ti][3] * kimi::MUL1_SCALE;
                    }
                }
                __syncthreads();
                const uint32_t nr = sm.td.nr;
#pragma unroll 1
                for (uint32_t ti = 0u; ti < ati; ti++) {
                    uint32_t r = ti * 8u + j;
                    if (r < nr) {
                        float4 yf = *reinterpret_cast<const float4*>(sm.out + ti * (8u * 132u) + j * 132u + (lane << 2u));
                        float yv[4] = {yf.x, yf.y, yf.z, yf.w};
                        kimi::wht128(yv, kimi::INV_SQRT128);
                        scatter_4(sm.toks[r], col_base, yv, sc, sm.gates[r]);
                    }
                }
                __syncthreads();
            } else {
                emit_half(col_base, sc, 0u, 8u, acc_lo);
                emit_half(col_base, sc, 8u, ati - 8u, acc_hi);
            }
        }
    }
}

// Stage 3C (Default for scatter_mode=3, KIMI_PF_MOE_DOWN_SMEM_BTAB=1): 1-CTA/SM Opt-In SMEM-Resident btab Down
// Loads ALL 4 kb of down_pre_btab ONCE per tile for ati <= 10 (eliminating all L2/DRAM btab re-reads across ob_r!),
// and full 2x8192 double-buffered btab for ati > 10.
// PREFETCH_OPT=true (KIMI_PF_MOE_DOWN_PREFETCH=1, default): prefetches next ob's w[kb=0] (and btab[kb=0] for ati>10)
// before emit_all(ob_r) and expands sm.u.out to 4 subtiles (99,856 B <= 101,376 B).
// ENABLE_2XOB=true (KIMI_PF_MOE_DOWN_2XOB=1, default): fuses 2 output blocks (ob, ob+1) per kb step inside
// the same SMEM budget (<= 99,856 B) and <= 255 regs/thread (0 B spills), halving ati > 10 down_pre_btab loads while
// keeping ob_step=4 L2 atomic footprint tiny!
template <int SCATTER_MODE, bool PREFETCH_OPT = false, bool ENABLE_2XOB = false>
__global__ __launch_bounds__(256, 1)
void moe_v7_down_bm128_fused_smem_btab_kernel(
    const uint32_t* __restrict__ down_pre_btab,
    uint32_t sub_stride_u32,
    const uint8_t* __restrict__ moe_blobs,
    const uint32_t* __restrict__ sorted_tok,
    const float* __restrict__ sorted_gate,
    const MoeV7Tile* __restrict__ tiles128,
    const uint32_t* __restrict__ d_counts,
    uint32_t ob0,
    uint32_t ob_cnt,
    float* __restrict__ out_f32,
    uint32_t* __restrict__ d_work_ctr,
    const uint32_t* __restrict__ run_only_if_zero = nullptr)
{
    if (run_only_if_zero != nullptr && *run_only_if_zero != 0u) return;

    constexpr uint32_t OUT_SUBS = PREFETCH_OPT ? 4u : 3u;
    using SmemT = MoeDownSmemBtabT<OUT_SUBS>;
    extern __shared__ __align__(128) unsigned char smem_raw[];
    SmemT& sm = *reinterpret_cast<SmemT*>(smem_raw);

    const uint32_t tid   = threadIdx.x;
    const uint32_t j     = tid >> 5u;
    const uint32_t lane  = tid & 31u;
    const uint32_t col_o = (j << 4u) + (lane >> 2u);
    const uint32_t r2    = (lane & 3u) << 1u;
    const uint64_t pol   = kimi::l2_evict_first_policy();
    const kimi::WordMap wm = kimi::map_word_pair<3u>(lane);
    const uint32_t tot_tiles = d_counts[1];

    auto scatter_4 = [&](uint32_t tok, uint32_t col_base, const float yv[4], const float sc[4], float gw) {
        if constexpr (SCATTER_MODE == 3) {
            int32_t* dst = reinterpret_cast<int32_t*>(out_f32) + uint64_t(tok) * KIMI_ROUTED_HIDDEN + col_base;
            red_add_s32(dst + 0, f32_to_q14_17(yv[0] * sc[0] * gw));
            red_add_s32(dst + 1, f32_to_q14_17(yv[1] * sc[1] * gw));
            red_add_s32(dst + 2, f32_to_q14_17(yv[2] * sc[2] * gw));
            red_add_s32(dst + 3, f32_to_q14_17(yv[3] * sc[3] * gw));
        } else {
            float* dst = out_f32 + uint64_t(tok) * KIMI_ROUTED_HIDDEN + col_base;
            red_add_f32(dst + 0, yv[0] * sc[0] * gw);
            red_add_f32(dst + 1, yv[1] * sc[1] * gw);
            red_add_f32(dst + 2, yv[2] * sc[2] * gw);
            red_add_f32(dst + 3, yv[3] * sc[3] * gw);
        }
    };

    while (true) {
        if (tid == 0u) sm.work = atomicAdd(d_work_ctr, 1u);
        __syncthreads();
        const uint32_t bt = sm.work;
        if (bt >= tot_tiles) break;

        const MoeV7Tile td = tiles128[bt];
        const uint32_t nr  = td.nr;
        const uint32_t ati = (nr + 7u) >> 3u;
        const uint32_t nv4 = ati * 128u;
        if (tid < nr) {
            sm.gates[tid] = sorted_gate[td.start_off + tid];
            sm.toks[tid]  = sorted_tok[td.start_off + tid];
        }

        const uint8_t*  blob  = moe_blobs + uint64_t(td.expert_id) * KIMI_EXPERT_STRIDE_BYTES;
        const uint32_t* xbase = down_pre_btab + uint64_t(td.sub_off) * 512u;

        auto emit_chunk = [&](uint32_t ti_base, uint32_t n_sub, const float* const ff[OUT_SUBS],
                              uint32_t col_base, const float sc[4]) {
            if (n_sub == 0u) return;
#pragma unroll
            for (uint32_t q = 0u; q < OUT_SUBS; q++) {
                if (q >= n_sub) break;
                float* tile = sm.u.out + q * (8u * 132u);
                tile[r2 * 132u + col_o]             = ff[q][0] * kimi::MUL1_SCALE;
                tile[r2 * 132u + col_o + 8u]        = ff[q][2] * kimi::MUL1_SCALE;
                tile[(r2 + 1u) * 132u + col_o]      = ff[q][1] * kimi::MUL1_SCALE;
                tile[(r2 + 1u) * 132u + col_o + 8u] = ff[q][3] * kimi::MUL1_SCALE;
            }
            __syncthreads();
#pragma unroll 1
            for (uint32_t q = 0u; q < n_sub; q++) {
                uint32_t r = (ti_base + q) * 8u + j;
                if (r < nr) {
                    float4 yf = *reinterpret_cast<const float4*>(sm.u.out + q * (8u * 132u) + j * 132u + (lane << 2u));
                    float yv[4] = {yf.x, yf.y, yf.z, yf.w};
                    kimi::wht128(yv, kimi::INV_SQRT128);
                    scatter_4(sm.toks[r], col_base, yv, sc, sm.gates[r]);
                }
            }
            __syncthreads();
        };

        auto emit_all_le10 = [&](uint32_t ob, const float acc_lo[8][4], const float acc_hi[2][4]) {
            const uint32_t gbase    = (ob << 7u) + (lane << 2u);
            const uint32_t col_base = gbase;
            uint2 dsv2 = *reinterpret_cast<const uint2*>(
                reinterpret_cast<const __half*>(blob + OFF_SCALES_F16) + SC_DOWN_SV + gbase);
            const __half2* dsv = reinterpret_cast<const __half2*>(&dsv2);
            float sc[4] = {__half2float(dsv[0].x), __half2float(dsv[0].y),
                           __half2float(dsv[1].x), __half2float(dsv[1].y)};

            if constexpr (OUT_SUBS == 4u) {
                const float* f0[4] = {acc_lo[0], acc_lo[1], acc_lo[2], acc_lo[3]};
                emit_chunk(0u, min(4u, ati), f0, col_base, sc);
                if (ati > 4u) {
                    const float* f1[4] = {acc_lo[4], acc_lo[5], acc_lo[6], acc_lo[7]};
                    emit_chunk(4u, min(4u, ati - 4u), f1, col_base, sc);
                }
                if (ati > 8u) {
                    const float* f2[4] = {acc_hi[0], acc_hi[1], acc_hi[1], acc_hi[1]};
                    emit_chunk(8u, min(2u, ati - 8u), f2, col_base, sc);
                }
            } else {
                const float* f0[3] = {acc_lo[0], acc_lo[1], acc_lo[2]};
                emit_chunk(0u, min(3u, ati), f0, col_base, sc);
                if (ati > 3u) {
                    const float* f1[3] = {acc_lo[3], acc_lo[4], acc_lo[5]};
                    emit_chunk(3u, min(3u, ati - 3u), f1, col_base, sc);
                }
                if (ati > 6u) {
                    const float* f2[3] = {acc_lo[6], acc_lo[7], acc_lo[7]};
                    emit_chunk(6u, min(2u, ati - 6u), f2, col_base, sc);
                }
                if (ati > 8u) {
                    const float* f3[3] = {acc_hi[0], acc_hi[1], acc_hi[1]};
                    emit_chunk(8u, min(2u, ati - 8u), f3, col_base, sc);
                }
            }
        };

        auto emit_all = [&](uint32_t ob, const float acc_lo[8][4], const float acc_hi[8][4]) {
            const uint32_t gbase    = (ob << 7u) + (lane << 2u);
            const uint32_t col_base = gbase;
            uint2 dsv2 = *reinterpret_cast<const uint2*>(
                reinterpret_cast<const __half*>(blob + OFF_SCALES_F16) + SC_DOWN_SV + gbase);
            const __half2* dsv = reinterpret_cast<const __half2*>(&dsv2);
            float sc[4] = {__half2float(dsv[0].x), __half2float(dsv[0].y),
                           __half2float(dsv[1].x), __half2float(dsv[1].y)};

            if constexpr (OUT_SUBS == 4u) {
                const float* f0[4] = {acc_lo[0], acc_lo[1], acc_lo[2], acc_lo[3]};
                emit_chunk(0u, min(4u, ati), f0, col_base, sc);
                if (ati > 4u) {
                    const float* f1[4] = {acc_lo[4], acc_lo[5], acc_lo[6], acc_lo[7]};
                    emit_chunk(4u, min(4u, ati - 4u), f1, col_base, sc);
                }
                if (ati > 8u) {
                    const float* f2[4] = {acc_hi[0], acc_hi[1], acc_hi[2], acc_hi[3]};
                    emit_chunk(8u, min(4u, ati - 8u), f2, col_base, sc);
                }
                if (ati > 12u) {
                    const float* f3[4] = {acc_hi[4], acc_hi[5], acc_hi[6], acc_hi[7]};
                    emit_chunk(12u, min(4u, ati - 12u), f3, col_base, sc);
                }
            } else {
                const float* f0[3] = {acc_lo[0], acc_lo[1], acc_lo[2]};
                emit_chunk(0u, min(3u, ati), f0, col_base, sc);
                if (ati > 3u) {
                    const float* f1[3] = {acc_lo[3], acc_lo[4], acc_lo[5]};
                    emit_chunk(3u, min(3u, ati - 3u), f1, col_base, sc);
                }
                if (ati > 6u) {
                    const float* f2[3] = {acc_lo[6], acc_lo[7], acc_lo[7]};
                    emit_chunk(6u, min(2u, ati - 6u), f2, col_base, sc);
                }
                if (ati > 8u) {
                    const float* f3[3] = {acc_hi[0], acc_hi[1], acc_hi[2]};
                    emit_chunk(8u, min(3u, ati - 8u), f3, col_base, sc);
                }
                if (ati > 11u) {
                    const float* f4[3] = {acc_hi[3], acc_hi[4], acc_hi[5]};
                    emit_chunk(11u, min(3u, ati - 11u), f4, col_base, sc);
                }
                if (ati > 14u) {
                    const float* f5[3] = {acc_hi[6], acc_hi[7], acc_hi[7]};
                    emit_chunk(14u, min(2u, ati - 14u), f5, col_base, sc);
                }
            }
        };

        if (ati <= 10u) {
            // Load ALL 4 kb of down_pre_btab into SMEM ONCE for the entire ob_r = 0..ob_cnt-1 sweep!
            for (uint32_t kb = 0u; kb < 4u; kb++) {
                const uint32_t* src = xbase + uint64_t(kb) * sub_stride_u32;
                uint32_t* dst = sm.btab + kb * 5120u;
                for (uint32_t i = tid; i < nv4; i += 256u) {
                    kimi::cp_async16(dst + (i << 2u), src + (i << 2u));
                }
            }
            kimi::cp_async_commit();
            uint4 rw0{};
            if (tid < 192u) {
                const uint8_t* w0 = blob + OFF_DOWN_CODES + uint64_t(ob0) * 4u * 3072u;
                rw0 = kimi::ld_evict_v4(w0 + uint64_t(tid) * 16u, pol);
            }
            kimi::cp_async_wait<0>();
            if (tid < 192u) reinterpret_cast<uint4*>(sm.u.wt[0])[tid] = rw0;
            __syncthreads();

            uint32_t ob_r = 0u;
            if constexpr (ENABLE_2XOB) {
                for (; ob_r + 1u < ob_cnt; ob_r += 2u) {
                    const uint32_t ob    = ob0 + ob_r;
                    const uint8_t* wbase = blob + OFF_DOWN_CODES + uint64_t(ob) * 4u * 3072u;
                    if constexpr (!PREFETCH_OPT) {
                        if (ob_r > 0u) {
                            if (tid < 192u) {
                                reinterpret_cast<uint4*>(sm.u.wt[0])[tid] =
                                    kimi::ld_evict_v4(wbase + uint64_t(tid) * 16u, pol);
                            }
                            __syncthreads();
                        }
                    }

                    float acc0_lo[8][4], acc0_hi[2][4];
                    float acc1_lo[8][4], acc1_hi[2][4];
#pragma unroll
                    for (uint32_t ti = 0u; ti < 8u; ti++) {
                        acc0_lo[ti][0] = acc0_lo[ti][1] = acc0_lo[ti][2] = acc0_lo[ti][3] = 0.0f;
                        acc1_lo[ti][0] = acc1_lo[ti][1] = acc1_lo[ti][2] = acc1_lo[ti][3] = 0.0f;
                    }
#pragma unroll
                    for (uint32_t ti = 0u; ti < 2u; ti++) {
                        acc0_hi[ti][0] = acc0_hi[ti][1] = acc0_hi[ti][2] = acc0_hi[ti][3] = 0.0f;
                        acc1_hi[ti][0] = acc1_hi[ti][1] = acc1_hi[ti][2] = acc1_hi[ti][3] = 0.0f;
                    }

                    uint4 rw{};
                    for (uint32_t kb = 0u; kb < 4u; kb++) {
                        if (tid < 192u) {
                            rw = kimi::ld_evict_v4(wbase + uint64_t(4u + kb) * 3072u + uint64_t(tid) * 16u, pol);
                        }
                        pf_mma_k1p5_le10_dispatch(ati, sm.u.wt[0], sm.btab + kb * 5120u, j, lane, wm, acc0_lo, acc0_hi);
                        if (tid < 192u) reinterpret_cast<uint4*>(sm.u.wt[1])[tid] = rw;
                        __syncthreads();

                        if (kb + 1u < 4u) {
                            if (tid < 192u) {
                                rw = kimi::ld_evict_v4(wbase + uint64_t(kb + 1u) * 3072u + uint64_t(tid) * 16u, pol);
                            }
                        } else if constexpr (PREFETCH_OPT) {
                            if (ob_r + 2u < ob_cnt && tid < 192u) {
                                rw = kimi::ld_evict_v4(wbase + 8u * 3072u + uint64_t(tid) * 16u, pol);
                            }
                        }
                        pf_mma_k1p5_le10_dispatch(ati, sm.u.wt[1], sm.btab + kb * 5120u, j, lane, wm, acc1_lo, acc1_hi);
                        if (kb + 1u < 4u) {
                            if (tid < 192u) reinterpret_cast<uint4*>(sm.u.wt[0])[tid] = rw;
                            __syncthreads();
                        }
                    }
                    __syncthreads();
                    emit_all_le10(ob, acc0_lo, acc0_hi);
                    emit_all_le10(ob + 1u, acc1_lo, acc1_hi);
                    if constexpr (PREFETCH_OPT) {
                        if (ob_r + 2u < ob_cnt) {
                            if (tid < 192u) reinterpret_cast<uint4*>(sm.u.wt[0])[tid] = rw;
                            __syncthreads();
                        }
                    }
                }
            }

            for (; ob_r < ob_cnt; ob_r++) {
                const uint32_t ob    = ob0 + ob_r;
                const uint8_t* wbase = blob + OFF_DOWN_CODES + uint64_t(ob) * 4u * 3072u;
                if constexpr (!PREFETCH_OPT) {
                    if (ob_r > 0u) {
                        if (tid < 192u) {
                            reinterpret_cast<uint4*>(sm.u.wt[0])[tid] = kimi::ld_evict_v4(wbase + uint64_t(tid) * 16u, pol);
                        }
                        __syncthreads();
                    }
                }

                float acc_lo[8][4], acc_hi[2][4];
#pragma unroll
                for (uint32_t ti = 0u; ti < 8u; ti++) {
                    acc_lo[ti][0] = acc_lo[ti][1] = acc_lo[ti][2] = acc_lo[ti][3] = 0.0f;
                }
#pragma unroll
                for (uint32_t ti = 0u; ti < 2u; ti++) {
                    acc_hi[ti][0] = acc_hi[ti][1] = acc_hi[ti][2] = acc_hi[ti][3] = 0.0f;
                }

                if constexpr (PREFETCH_OPT) {
                    uint4 rw{};
                    for (uint32_t kb = 0u; kb < 4u; kb++) {
                        const uint32_t cur = kb & 1u, nxt = cur ^ 1u;
                        if ((kb + 1u < 4u || ob_r + 1u < ob_cnt) && tid < 192u) {
                            rw = kimi::ld_evict_v4(wbase + uint64_t(kb + 1u) * 3072u + uint64_t(tid) * 16u, pol);
                        }
                        pf_mma_k1p5_le10_dispatch(ati, sm.u.wt[cur], sm.btab + kb * 5120u, j, lane, wm, acc_lo, acc_hi);
                        if (kb + 1u < 4u) {
                            if (tid < 192u) reinterpret_cast<uint4*>(sm.u.wt[nxt])[tid] = rw;
                            __syncthreads();
                        }
                    }
                    __syncthreads();
                    emit_all_le10(ob, acc_lo, acc_hi);
                    if (ob_r + 1u < ob_cnt) {
                        if (tid < 192u) reinterpret_cast<uint4*>(sm.u.wt[0])[tid] = rw;
                        __syncthreads();
                    }
                } else {
                    for (uint32_t kb = 0u; kb < 4u; kb++) {
                        const uint32_t cur = kb & 1u, nxt = cur ^ 1u;
                        uint4 rw{};
                        if (kb + 1u < 4u && tid < 192u) {
                            rw = kimi::ld_evict_v4(wbase + uint64_t(kb + 1u) * 3072u + uint64_t(tid) * 16u, pol);
                        }
                        pf_mma_k1p5_le10_dispatch(ati, sm.u.wt[cur], sm.btab + kb * 5120u, j, lane, wm, acc_lo, acc_hi);
                        if (kb + 1u < 4u) {
                            if (tid < 192u) reinterpret_cast<uint4*>(sm.u.wt[nxt])[tid] = rw;
                            __syncthreads();
                        }
                    }
                    __syncthreads();
                    emit_all_le10(ob, acc_lo, acc_hi);
                }
            }
        } else {
            // ati > 10: full 2x8192 double-buffered btab inside the 80 KiB sm.btab buffer
            auto cp_st = [&](uint32_t st, uint32_t kb) {
                const uint32_t* src = xbase + uint64_t(kb) * sub_stride_u32;
                uint32_t* dst = sm.btab + st * 8192u;
                for (uint32_t i = tid; i < nv4; i += 256u) {
                    kimi::cp_async16(dst + (i << 2u), src + (i << 2u));
                }
                kimi::cp_async_commit();
            };

            if constexpr (PREFETCH_OPT) {
                cp_st(0u, 0u);
                uint4 rw0{};
                if (tid < 192u) {
                    const uint8_t* w0 = blob + OFF_DOWN_CODES + uint64_t(ob0) * 4u * 3072u;
                    rw0 = kimi::ld_evict_v4(w0 + uint64_t(tid) * 16u, pol);
                }
                kimi::cp_async_wait<0>();
                if (tid < 192u) reinterpret_cast<uint4*>(sm.u.wt[0])[tid] = rw0;
                __syncthreads();
            }

            uint32_t ob_r = 0u;
            if constexpr (ENABLE_2XOB) {
                // Fuse 2 output blocks (ob, ob+1) per kb step: halves down_pre_btab cp.async loads for ati > 10!
                for (; ob_r + 1u < ob_cnt; ob_r += 2u) {
                    const uint32_t ob    = ob0 + ob_r;
                    const uint8_t* wbase = blob + OFF_DOWN_CODES + uint64_t(ob) * 4u * 3072u;
                    if constexpr (!PREFETCH_OPT) {
                        cp_st(0u, 0u);
                        if (tid < 192u) {
                            reinterpret_cast<uint4*>(sm.u.wt[0])[tid] =
                                kimi::ld_evict_v4(wbase + uint64_t(tid) * 16u, pol);
                        }
                        kimi::cp_async_wait<0>();
                        __syncthreads();
                    }

                    float acc0_lo[8][4], acc0_hi[8][4];
                    float acc1_lo[8][4], acc1_hi[8][4];
#pragma unroll
                    for (uint32_t ti = 0u; ti < 8u; ti++) {
                        acc0_lo[ti][0] = acc0_lo[ti][1] = acc0_lo[ti][2] = acc0_lo[ti][3] = 0.0f;
                        acc0_hi[ti][0] = acc0_hi[ti][1] = acc0_hi[ti][2] = acc0_hi[ti][3] = 0.0f;
                        acc1_lo[ti][0] = acc1_lo[ti][1] = acc1_lo[ti][2] = acc1_lo[ti][3] = 0.0f;
                        acc1_hi[ti][0] = acc1_hi[ti][1] = acc1_hi[ti][2] = acc1_hi[ti][3] = 0.0f;
                    }

                    uint4 rw{};
                    for (uint32_t kb = 0u; kb < 4u; kb++) {
                        const uint32_t cur = kb & 1u, nxt = cur ^ 1u;
                        if (kb + 1u < 4u) {
                            cp_st(nxt, kb + 1u);
                        }
                        if (tid < 192u) {
                            rw = kimi::ld_evict_v4(wbase + uint64_t(4u + kb) * 3072u + uint64_t(tid) * 16u, pol);
                        }
                        pf_mma_k1p5_gt10_dispatch(ati, sm.u.wt[0], sm.btab + cur * 8192u, j, lane, wm, acc0_lo, acc0_hi);
                        if (tid < 192u) reinterpret_cast<uint4*>(sm.u.wt[1])[tid] = rw;
                        __syncthreads();

                        if (kb + 1u < 4u) {
                            if (tid < 192u) {
                                rw = kimi::ld_evict_v4(wbase + uint64_t(kb + 1u) * 3072u + uint64_t(tid) * 16u, pol);
                            }
                        } else if constexpr (PREFETCH_OPT) {
                            if (ob_r + 2u < ob_cnt) {
                                cp_st(0u, 0u);
                                if (tid < 192u) {
                                    rw = kimi::ld_evict_v4(wbase + 8u * 3072u + uint64_t(tid) * 16u, pol);
                                }
                            }
                        }
                        pf_mma_k1p5_gt10_dispatch(ati, sm.u.wt[1], sm.btab + cur * 8192u, j, lane, wm, acc1_lo, acc1_hi);
                        if (kb + 1u < 4u) {
                            if (tid < 192u) reinterpret_cast<uint4*>(sm.u.wt[0])[tid] = rw;
                            kimi::cp_async_wait<0>();
                            __syncthreads();
                        }
                    }
                    __syncthreads();
                    emit_all(ob, acc0_lo, acc0_hi);
                    emit_all(ob + 1u, acc1_lo, acc1_hi);
                    if constexpr (PREFETCH_OPT) {
                        if (ob_r + 2u < ob_cnt) {
                            if (tid < 192u) reinterpret_cast<uint4*>(sm.u.wt[0])[tid] = rw;
                            kimi::cp_async_wait<0>();
                            __syncthreads();
                        }
                    }
                }
            }

            for (; ob_r < ob_cnt; ob_r++) {
                const uint32_t ob    = ob0 + ob_r;
                const uint8_t* wbase = blob + OFF_DOWN_CODES + uint64_t(ob) * 4u * 3072u;

                float acc_lo[8][4], acc_hi[8][4];
#pragma unroll
                for (uint32_t ti = 0u; ti < 8u; ti++) {
                    acc_lo[ti][0] = acc_lo[ti][1] = acc_lo[ti][2] = acc_lo[ti][3] = 0.0f;
                    acc_hi[ti][0] = acc_hi[ti][1] = acc_hi[ti][2] = acc_hi[ti][3] = 0.0f;
                }

                if constexpr (PREFETCH_OPT) {
                    uint4 rw{};
                    for (uint32_t kb = 0u; kb < 4u; kb++) {
                        const uint32_t cur = kb & 1u, nxt = cur ^ 1u;
                        if (kb + 1u < 4u) {
                            cp_st(nxt, kb + 1u);
                            if (tid < 192u) {
                                rw = kimi::ld_evict_v4(wbase + uint64_t(kb + 1u) * 3072u + uint64_t(tid) * 16u, pol);
                            }
                        } else if (ob_r + 1u < ob_cnt) {
                            cp_st(0u, 0u);
                            if (tid < 192u) {
                                rw = kimi::ld_evict_v4(wbase + 4u * 3072u + uint64_t(tid) * 16u, pol);
                            }
                        }
                        pf_mma_k1p5_gt10_dispatch(ati, sm.u.wt[cur], sm.btab + cur * 8192u, j, lane, wm, acc_lo, acc_hi);
                        if (kb + 1u < 4u) {
                            if (tid < 192u) reinterpret_cast<uint4*>(sm.u.wt[nxt])[tid] = rw;
                            kimi::cp_async_wait<0>();
                            __syncthreads();
                        }
                    }
                    __syncthreads();
                    emit_all(ob, acc_lo, acc_hi);
                    if (ob_r + 1u < ob_cnt) {
                        if (tid < 192u) reinterpret_cast<uint4*>(sm.u.wt[0])[tid] = rw;
                        kimi::cp_async_wait<0>();
                        __syncthreads();
                    }
                } else {
                    cp_st(0u, 0u);
                    if (tid < 192u) {
                        reinterpret_cast<uint4*>(sm.u.wt[0])[tid] = kimi::ld_evict_v4(wbase + uint64_t(tid) * 16u, pol);
                    }
                    kimi::cp_async_wait<0>();
                    __syncthreads();

                    for (uint32_t kb = 0u; kb < 4u; kb++) {
                        const uint32_t cur = kb & 1u, nxt = cur ^ 1u;
                        uint4 rw{};
                        if (kb + 1u < 4u) {
                            cp_st(nxt, kb + 1u);
                            if (tid < 192u) {
                                rw = kimi::ld_evict_v4(wbase + uint64_t(kb + 1u) * 3072u + uint64_t(tid) * 16u, pol);
                            }
                        }
                        pf_mma_k1p5_gt10_dispatch(ati, sm.u.wt[cur], sm.btab + cur * 8192u, j, lane, wm, acc_lo, acc_hi);
                        if (kb + 1u < 4u) {
                            if (tid < 192u) reinterpret_cast<uint4*>(sm.u.wt[nxt])[tid] = rw;
                            kimi::cp_async_wait<0>();
                            __syncthreads();
                        }
                    }
                    __syncthreads();
                    emit_all(ob, acc_lo, acc_hi);
                }
            }
        }
    }
}

// Stage 3D (Lever F2-B, KIMI_PF_MOE_POSTWHT_4PASS=1): 512-Thread Dual-OB BM=80 SMEM-Resident btab Down
// Warps 0..7 compute `ob`, Warps 8..15 compute `ob+1` in parallel sharing 100% SMEM-resident `sm.btab` (94,864 B <= 101,376 B).
// Each warp holds ONLY 1 ob (`acc_lo[8][4] + acc_hi[2][4]` = 40 acc regs -> ~75 regs/thread, 0 B spills, 16 warps/SM!).
// Directly scatters Q14.17 `red_add_s32` from registers (ZERO WHT128, ZERO sm.u.out transpose, ZERO epilogue sync!).
__global__ __launch_bounds__(512, 1)
void moe_v7_down_bm80_2ob_512_kernel(
    const uint32_t* __restrict__ down_pre_btab,
    uint32_t sub_stride_u32,
    const uint8_t* __restrict__ moe_blobs,
    MoeV7SignMeta* __restrict__ meta,
    const uint32_t* __restrict__ sorted_tok,
    const float* __restrict__ sorted_gate,
    const MoeV7Tile* __restrict__ tiles80,
    const uint32_t* __restrict__ d_counts,
    uint32_t ob0,
    uint32_t ob_cnt,
    float* __restrict__ out_f32,
    uint32_t* __restrict__ d_work_ctr)
{
    if (meta->sign_out_ok == 0u) return;

    extern __shared__ __align__(128) unsigned char smem_raw[];
    MoeDownPostWht512Smem& sm = *reinterpret_cast<MoeDownPostWht512Smem*>(smem_raw);

    const uint32_t tid   = threadIdx.x;
    const uint32_t warp  = tid >> 5u;
    const uint32_t lane  = tid & 31u;
    const uint32_t half  = warp >> 3u;
    const uint32_t j     = warp & 7u;
    const uint32_t l_in  = tid & 255u;
    const uint32_t col0  = (j << 4u) + (lane >> 2u);
    const uint32_t col1  = col0 + 8u;
    const uint32_t r2    = (lane & 3u) << 1u;
    const uint64_t pol   = kimi::l2_evict_first_policy();
    const kimi::WordMap wm = kimi::map_word_pair<3u>(lane);
    const uint32_t tot_tiles = d_counts[1];
    int32_t* const out_i32   = reinterpret_cast<int32_t*>(out_f32);
    bool clipped_local       = false;

    while (true) {
        if (tid == 0u) sm.work = atomicAdd(d_work_ctr, 1u);
        __syncthreads();
        const uint32_t bt = sm.work;
        if (bt >= tot_tiles) break;

        const MoeV7Tile td = tiles80[bt];
        const uint32_t nr  = td.nr;
        const uint32_t ati = (nr + 7u) >> 3u;  // BM=80 guarantees ati in [1..10]
        const uint32_t nv4 = ati * 128u;
        if (tid < nr) {
            sm.gates[tid] = sorted_gate[td.start_off + tid];
            sm.toks[tid]  = sorted_tok[td.start_off + tid];
        }

        const uint8_t*  blob  = moe_blobs + uint64_t(td.expert_id) * KIMI_EXPERT_STRIDE_BYTES;
        const __half*   dsv_p = reinterpret_cast<const __half*>(blob + OFF_SCALES_F16) + SC_DOWN_SV;
        const uint32_t* xbase = down_pre_btab + uint64_t(td.sub_off) * 512u;

        // All 512 threads load all 4 kb of down_pre_btab ONCE into sm.btab
        for (uint32_t kb = 0u; kb < 4u; kb++) {
            const uint32_t* src = xbase + uint64_t(kb) * sub_stride_u32;
            uint32_t* dst = sm.btab + kb * 5120u;
            for (uint32_t i = tid; i < nv4; i += 512u) {
                kimi::cp_async16(dst + (i << 2u), src + (i << 2u));
            }
        }
        kimi::cp_async_commit();

        const bool has_first = (half < ob_cnt);
        uint4 rw0{};
        if (has_first && l_in < 192u) {
            const uint8_t* w0 = blob + OFF_DOWN_CODES + uint64_t(ob0 + half) * 4u * 3072u;
            rw0 = kimi::ld_evict_v4(w0 + uint64_t(l_in) * 16u, pol);
        }
        kimi::cp_async_wait<0>();
        if (has_first && l_in < 192u) reinterpret_cast<uint4*>(sm.wt[0][half])[l_in] = rw0;
        __syncthreads();

        // Both halves run independently with half_cta_sync(half) over sm.btab (read-only) and private sm.wt[0..1][half]
        for (uint32_t ob_r = half; ob_r < ob_cnt; ob_r += 2u) {
            const uint32_t ob          = ob0 + ob_r;
            const uint8_t* wbase       = blob + OFF_DOWN_CODES + uint64_t(ob) * 4u * 3072u;
            const bool     has_next_ob = (ob_r + 2u < ob_cnt);

            float acc_lo[8][4], acc_hi[2][4];
#pragma unroll
            for (uint32_t ti = 0u; ti < 8u; ti++) {
                acc_lo[ti][0] = acc_lo[ti][1] = acc_lo[ti][2] = acc_lo[ti][3] = 0.0f;
            }
#pragma unroll
            for (uint32_t ti = 0u; ti < 2u; ti++) {
                acc_hi[ti][0] = acc_hi[ti][1] = acc_hi[ti][2] = acc_hi[ti][3] = 0.0f;
            }

            uint4 rw{};
            for (uint32_t kb = 0u; kb < 4u; kb++) {
                const uint32_t cur = kb & 1u, nxt = cur ^ 1u;
                if (kb + 1u < 4u) {
                    if (l_in < 192u) {
                        rw = kimi::ld_evict_v4(wbase + uint64_t(kb + 1u) * 3072u + uint64_t(l_in) * 16u, pol);
                    }
                } else if (has_next_ob && l_in < 192u) {
                    // Overlap prefetch of ob+2 (kb=0) across kb=3 MMA and direct Q14.17 scatter!
                    rw = kimi::ld_evict_v4(wbase + 8u * 3072u + uint64_t(l_in) * 16u, pol);
                }
                pf_mma_k1p5_le10_dispatch(ati, sm.wt[cur][half], sm.btab + kb * 5120u, j, lane, wm, acc_lo, acc_hi);
                if (kb + 1u < 4u) {
                    if (l_in < 192u) reinterpret_cast<uint4*>(sm.wt[nxt][half])[l_in] = rw;
                    half_cta_sync(half);
                }
            }

            const float d_sv0_mul1 = __half2float(dsv_p[ob << 7u]) * kimi::MUL1_SCALE;
            const uint32_t gcol0   = (ob << 7u) + col0;
            const uint32_t gcol1   = (ob << 7u) + col1;

            auto check_q14 = [&](float v) -> int32_t {
                if (!isfinite(v) || fabsf(v) > Q14_17_MAX_PER_EXPERT) {
                    clipped_local = true;
                    return 0;
                }
                return f32_to_q14_17(v);
            };
            auto scatter_sub = [&](uint32_t ti, const float a[4]) {
                const uint32_t r_even = (ti << 3u) + r2;
                const uint32_t r_odd  = r_even + 1u;
                if (r_even < nr) {
                    const float s0 = sm.gates[r_even] * d_sv0_mul1;
                    int32_t* row0  = out_i32 + uint64_t(sm.toks[r_even]) * KIMI_ROUTED_HIDDEN;
                    red_add_s32(row0 + gcol0, check_q14(a[0] * s0));
                    red_add_s32(row0 + gcol1, check_q14(a[2] * s0));
                }
                if (r_odd < nr) {
                    const float s1 = sm.gates[r_odd] * d_sv0_mul1;
                    int32_t* row1  = out_i32 + uint64_t(sm.toks[r_odd]) * KIMI_ROUTED_HIDDEN;
                    red_add_s32(row1 + gcol0, check_q14(a[1] * s1));
                    red_add_s32(row1 + gcol1, check_q14(a[3] * s1));
                }
            };

#pragma unroll
            for (uint32_t ti = 0u; ti < 8u; ti++) {
                if (ti >= ati) break;
                scatter_sub(ti, acc_lo[ti]);
            }
            if (ati > 8u) {
                scatter_sub(8u, acc_hi[0]);
                if (ati > 9u) scatter_sub(9u, acc_hi[1]);
            }

            if (has_next_ob) {
                if (l_in < 192u) reinterpret_cast<uint4*>(sm.wt[0][half])[l_in] = rw;
                half_cta_sync(half);
            }
        }
        __syncthreads();
    }

    if (__any_sync(0xFFFFFFFFu, clipped_local)) {
        if (lane == 0u) {
            atomicExch(&meta->sign_out_ok, 0u);
        }
    }
}

// Stage 4C (MODE=3 Finalize): Vectorized in-place int4 (Q14.17) -> float4 convert on L2-hot out_f32 slice
__global__ __launch_bounds__(256, 4)
void moe_v7_i32_to_f32_inplace_kernel(
    float* __restrict__ out_f32,
    uint32_t M,
    uint32_t ob0,
    uint32_t ob_cnt,
    const uint32_t* __restrict__ run_only_if_zero = nullptr)
{
    if (run_only_if_zero != nullptr && *run_only_if_zero != 0u) return;

    const uint32_t cols4  = ob_cnt << 5u;
    const uint32_t tot_v4 = M * cols4;
    const uint32_t idx    = blockIdx.x * 256u + threadIdx.x;
    if (idx >= tot_v4) return;

    const uint32_t tok = idx / cols4;
    const uint32_t c4  = idx - tok * cols4;
    float* ptr = out_f32 + uint64_t(tok) * KIMI_ROUTED_HIDDEN + (ob0 << 7u) + (c4 << 2u);
    const int4 q = *reinterpret_cast<const int4*>(ptr);
    const float4 out_v = make_float4(
        __int2float_rn(q.x) * Q14_17_INV_SCALE,
        __int2float_rn(q.y) * Q14_17_INV_SCALE,
        __int2float_rn(q.z) * Q14_17_INV_SCALE,
        __int2float_rn(q.w) * Q14_17_INV_SCALE);
    st_cs_f4(ptr, out_v);
}

// Stage 4D (Lever F2-B Finalize): In-place int32 Q14.17 -> FP32 * 2^-17 -> WHT128 -> norm_sign_out on L2-hot out_f32 slice
// 1 warp per (tok, ob): 16x fewer WHT128s than inside Down, 100% finalized before pass_cb->on_pass_done!
__global__ __launch_bounds__(256, 4)
void moe_v7_i32_to_f32_wht_kernel(
    float* __restrict__ out_f32,
    const MoeV7SignMeta* __restrict__ meta,
    uint32_t M,
    uint32_t ob0,
    uint32_t ob_cnt)
{
    const uint32_t wid = (blockIdx.x * 256u + threadIdx.x) >> 5u;
    if (wid >= M * ob_cnt) return;
    const uint32_t tok  = wid / ob_cnt;
    const uint32_t ob_r = wid - tok * ob_cnt;
    const uint32_t ob   = ob0 + ob_r;
    const uint32_t lane = threadIdx.x & 31u;

    float* ptr = out_f32 + uint64_t(tok) * KIMI_ROUTED_HIDDEN + (ob << 7u) + (lane << 2u);
    if (meta->sign_out_ok == 0u) {
        // Fail-closed wipe: clear any partial dirty writes from down_bm80_2ob_512 before baseline fallback runs.
        st_cs_f4(ptr, make_float4(0.0f, 0.0f, 0.0f, 0.0f));
        return;
    }

    const int4 q = *reinterpret_cast<const int4*>(ptr);
    if (__all_sync(0xFFFFFFFFu, (q.x | q.y | q.z | q.w) == 0)) {
        st_cs_f4(ptr, make_float4(0.0f, 0.0f, 0.0f, 0.0f));
        return;
    }

    float v[4] = {
        __int2float_rn(q.x) * Q14_17_INV_SCALE,
        __int2float_rn(q.y) * Q14_17_INV_SCALE,
        __int2float_rn(q.z) * Q14_17_INV_SCALE,
        __int2float_rn(q.w) * Q14_17_INV_SCALE
    };
    kimi::wht128(v, kimi::INV_SQRT128);

    const uint32_t sw = meta->sign_out_mask[(ob << 2u) + (lane >> 3u)];
    const uint32_t sb = (sw >> ((lane & 7u) << 2u)) & 0xFu;
    v[0] = __uint_as_float(__float_as_uint(v[0]) ^ ((sb & 1u) << 31u));
    v[1] = __uint_as_float(__float_as_uint(v[1]) ^ (((sb >> 1u) & 1u) << 31u));
    v[2] = __uint_as_float(__float_as_uint(v[2]) ^ (((sb >> 2u) & 1u) << 31u));
    v[3] = __uint_as_float(__float_as_uint(v[3]) ^ (((sb >> 3u) & 1u) << 31u));

    st_cs_f4(ptr, make_float4(v[0], v[1], v[2], v[3]));
}

static bool ensure_moe_smem_optin(const void* kernel, size_t bytes) {
    cudaFuncAttributes attr{};
    if (cudaFuncGetAttributes(&attr, kernel) != cudaSuccess) return false;
    if (attr.maxDynamicSharedSizeBytes < int(bytes)) {
        if (cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(bytes)) != cudaSuccess) {
            return false;
        }
    }
    return true;
}

static uint32_t select_moe_fc1_bm(uint32_t M) {
    if (const char* s = std::getenv("KIMI_PF_MOE_FC1_BM"); s && s[0]) {
        const long env_bm = std::atol(s);
        if (env_bm == 32 || env_bm == 40 || env_bm == 80) {
            return static_cast<uint32_t>(env_bm);
        }
    }
    if (M < 512u) return MOE_V7_FC1_BM;
    bool use_bm80 = false;  // opt-in (default 0); set KIMI_PF_MOE_FC1_BM80=1 for BM=80 on M >= 1024
    if (const char* s80 = std::getenv("KIMI_PF_MOE_FC1_BM80"); s80 && s80[0]) {
        use_bm80 = (std::atol(s80) != 0);
    }
    return (M >= 1024u && use_bm80) ? 80u : 40u;
}

static uint32_t select_moe_sb_cap() {
    static const uint32_t cap = []() -> uint32_t {
        const char* s = std::getenv("KIMI_PF_MOE_SB_CAP");
        if (s && s[0]) {
            long v = std::atol(s);
            if (v >= 128 && v <= 65536) return static_cast<uint32_t>(v);
        }
        return L2_SB_MAX_CAP;
    }();
    return cap;
}

static uint32_t select_moe_fc1_l2_share() {
    const char* s = std::getenv("KIMI_PF_MOE_FC1_L2_SHARE");
    if (s && s[0]) {
        return (std::atol(s) != 0) ? 1u : 0u;
    }
    return 1u;  // default enabled: multi-tile experts share L2 weights via ld_stream_v4
}

static int select_moe_scatter_mode() {
    const char* s = std::getenv("KIMI_PF_MOE_SCATTER_MODE");
    if (s && s[0]) {
        long v = std::atol(s);
        if (v == 0 || v == 2 || v == 3) return int(v);
    }
    return 3;  // default: deterministic in-place Q14.17 red.global.add.s32 + convert
}

static bool select_moe_down_2xob() {
    const char* s = std::getenv("KIMI_PF_MOE_DOWN_2XOB");
    if (s && s[0]) {
        return (std::atol(s) != 0);
    }
    return true;  // default enabled: fuses 2 output blocks (ob, ob+1) per kb step for both 1-CTA SMEM-btab and 2-CTA fallback
}

static bool select_moe_down_smem_btab(int scatter_mode) {
    const char* s = std::getenv("KIMI_PF_MOE_DOWN_SMEM_BTAB");
    if (s && s[0]) {
        return (std::atol(s) != 0);
    }
    return (scatter_mode == 3);  // default 1-CTA/SM opt-in SMEM-resident btab when scatter_mode == 3
}

static bool select_moe_down_prefetch() {
    const char* s = std::getenv("KIMI_PF_MOE_DOWN_PREFETCH");
    if (s && s[0]) {
        return (std::atol(s) != 0);
    }
    return true;  // default enabled: prefetch next ob w[kb=0] across emit_all + 4-subtile sm.u.out
}

static bool select_moe_prewht_fc1() {
    const char* s = std::getenv("KIMI_PF_MOE_PREWHT_FC1");
    if (s && s[0]) {
        return (std::atol(s) != 0);
    }
    return true;  // default 1 (verified Wave F2-A winner)
}

static bool select_moe_postwht_4pass() {
    const char* s = std::getenv("KIMI_PF_MOE_POSTWHT_4PASS");
    if (s && s[0]) {
        return (std::atol(s) != 0);
    }
    return true;  // default 1 (verified Wave F2-B winner)
}

static uint32_t parse_moe_down_ob_step_override(bool allow_8) {
    static constexpr uint32_t kDivs[6] = {28u, 14u, 7u, 4u, 2u, 1u};
    const char* s = std::getenv("KIMI_PF_MOE_DOWN_OB_STEP");
    if (s && s[0]) {
        long v = std::atol(s);
        if (allow_8 && v == 8) return 8u;
        for (uint32_t d : kDivs) {
            if (long(d) == v) return d;
        }
    }
    return 0u;
}

static uint32_t select_moe_down_ob_step(uint32_t M, bool use_postwht_4pass) {
    static constexpr uint32_t kDivs[6] = {28u, 14u, 7u, 4u, 2u, 1u};
    if (const uint32_t ovr = parse_moe_down_ob_step_override(use_postwht_4pass); ovr != 0u) {
        return ovr;
    }
    if (use_postwht_4pass) {
        if (uint64_t(M) * 28ull * 128ull * sizeof(float) <= L2_POSTWHT_F32_BUDGET) return 28u;
        if (uint64_t(M) * 14ull * 128ull * sizeof(float) <= L2_POSTWHT_F32_BUDGET) return 14u;
        return 8u;  // 4 even passes {8, 8, 6, 6} at M=4096 (16.0 MiB <= 24 MiB L2; peer RS <= 2.67 MiB <= 4.0 MiB!)
    }
    for (uint32_t d : kDivs) {
        if (uint64_t(M) * uint64_t(d) * 128ull * sizeof(float) <= L2_ACC_F32_BUDGET) {
            return d;
        }
    }
    return 4u;
}

struct MoeDownPassSchedule {
    uint32_t n_passes   = 0u;
    uint32_t max_ob_cnt = 0u;
    uint32_t ob0[28]    = {};
    uint32_t ob_cnt[28] = {};
};

static bool build_down_pass_schedule(uint32_t ob_step, bool allow_8, MoeDownPassSchedule& sched) {
    sched = {};
    if (ob_step == 8u && allow_8) {
        static constexpr uint32_t kOb0[4] = {0u, 8u, 16u, 22u};
        static constexpr uint32_t kCnt[4] = {8u, 8u,  6u,  6u};
        sched.n_passes   = 4u;
        sched.max_ob_cnt = 8u;
        for (uint32_t i = 0u; i < 4u; i++) {
            sched.ob0[i]    = kOb0[i];
            sched.ob_cnt[i] = kCnt[i];
        }
        return true;
    }
    if (ob_step == 0u || (28u % ob_step) != 0u) return false;
    sched.n_passes   = 28u / ob_step;
    sched.max_ob_cnt = ob_step;
    for (uint32_t i = 0u; i < sched.n_passes; i++) {
        sched.ob0[i]    = i * ob_step;
        sched.ob_cnt[i] = ob_step;
    }
    return true;
}

}  // namespace

bool launch_moe_v7_verify_signs(
    const uint8_t* moe_blobs,
    MoeV7SignMeta* d_out_meta,
    bool check_in,
    bool check_out,
    cudaStream_t stream)
{
    if (!moe_blobs || !d_out_meta) return false;
    moe_v7_init_sign_meta_kernel<<<1, 128, 0, stream>>>(
        d_out_meta, check_in ? 1u : 0u, check_out ? 1u : 0u);
    if (check_in || check_out) {
        const uint32_t sign_blocks = (check_in ? 28u : 0u) + (check_out ? 28u : 0u);
        moe_v7_extract_verify_signs_kernel<<<sign_blocks, 256, 0, stream>>>(
            moe_blobs, d_out_meta, check_in ? 1u : 0u, check_out ? 1u : 0u);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool moe_prefill_v7_prewht_fc1_env() {
    return select_moe_prewht_fc1();
}

bool moe_prefill_v7_postwht_4pass_env() {
    return select_moe_postwht_4pass();
}

uint32_t moe_prefill_v7_down_ob_step_override() {
    return parse_moe_down_ob_step_override(select_moe_postwht_4pass());
}

uint32_t moe_prefill_v7_query_down_ob_step(uint32_t M, int* out_scatter_mode, int postwht_override) {
    const int scatter_mode = select_moe_scatter_mode();
    if (out_scatter_mode) *out_scatter_mode = scatter_mode;
    if (M == 0u || M > MOE_V7_MAX_M) return 0u;
    if (scatter_mode == 2 || scatter_mode == 3) {
        const bool want_postwht = (postwht_override >= 0) ? (postwht_override != 0) : select_moe_postwht_4pass();
        const bool use_postwht  = (scatter_mode == 3) && want_postwht;
        return select_moe_down_ob_step(M, use_postwht);
    }
    return L2_OB_STEP;
}

bool launch_moe_prefill_v7(
    const __nv_bfloat16* x_latent,
    const uint32_t* topk_ids,
    const float* topk_gates,
    const uint8_t* moe_blobs,
    float* out_accum,
    uint32_t M,
    MoeV7Scratch& sc,
    cudaStream_t stream,
    float* ext_tile_out,
    uint32_t ext_tile_out_cap_rows,
    const MoeDownPassCallbacks* pass_cb,
    int prewht_override,
    int postwht_override,
    const MoeV7SignMeta* cached_sign_meta)
{
    if (M == 0u || M > MOE_V7_MAX_M || !x_latent || !topk_ids || !topk_gates || !moe_blobs || !out_accum ||
        !sc.sorted_tok || !sc.sorted_gate || !sc.pair_loc ||
        !sc.tiles || !sc.tiles_fc1 || !sc.sbs || !sc.d_num_tiles || !sc.d_work_ctrs || !sc.down_pre_btab) {
        return false;
    }

    // External bridge buffer capacity is given in 3584-float rows; since each L2 pass stores 512 floats/row (7x narrower),
    // it holds 7x more rows! Enforce >= MOE_V7_BM (128) 512-float rows (sb_cap_rows * 7 >= MOE_V7_BM, i.e. >= 19 rows)
    // so a tiny external buffer cannot overrun a first tile (e.g. up to 16 rows even at M=1); fall back to internal
    // sc.tile_out if present and adequately sized, or fail closed.
    const bool use_ext = (ext_tile_out != nullptr) && (uint64_t(ext_tile_out_cap_rows) * 7ull >= uint64_t(MOE_V7_BM));
    float* sb_buf = use_ext ? ext_tile_out : sc.tile_out;
    uint64_t cap_rows_512 = use_ext
        ? (uint64_t(ext_tile_out_cap_rows) * 7ull)
        : uint64_t(sc.tile_out_rows);
    if (!sb_buf || cap_rows_512 < uint64_t(MOE_V7_BM)) {
        return false;
    }
    int scatter_mode = 0;
    const uint32_t queried_ob_step = moe_prefill_v7_query_down_ob_step(M, &scatter_mode, postwht_override);
    if (pass_cb != nullptr && scatter_mode != 2 && scatter_mode != 3) {
        return false;
    }
    const bool want_postwht      = (postwht_override >= 0) ? (postwht_override != 0) : select_moe_postwht_4pass();
    const bool use_postwht_4pass = (scatter_mode == 3) && want_postwht;
    uint32_t fused_ob_step = (scatter_mode == 2 || scatter_mode == 3) ? queried_ob_step : 0u;
    if (pass_cb != nullptr && pass_cb->ob_step_override != 0u) {
        fused_ob_step = pass_cb->ob_step_override;
    }

    MoeDownPassSchedule pass_sched{};
    if (scatter_mode != 0) {
        if (!build_down_pass_schedule(fused_ob_step, use_postwht_4pass, pass_sched)) {
            return false;
        }
    }

    const uintptr_t x_addr    = reinterpret_cast<uintptr_t>(x_latent);
    const uintptr_t o_addr    = reinterpret_cast<uintptr_t>(out_accum);
    const size_t    x_bytes   = size_t(M) * size_t(KIMI_ROUTED_HIDDEN) * sizeof(__nv_bfloat16);
    const size_t    o_bytes   = size_t(M) * size_t(KIMI_ROUTED_HIDDEN) * sizeof(float);
    const bool      no_alias  = ((o_addr + o_bytes) <= x_addr) || ((x_addr + x_bytes) <= o_addr);
    const bool want_prewht    = (prewht_override >= 0) ? (prewht_override != 0) : select_moe_prewht_fc1();
    const bool use_prewht_fc1 = want_prewht && no_alias && ((o_addr & 15u) == 0u);

    const uint32_t sb_max_cap   = select_moe_sb_cap();
    const uint32_t sb_cap_512   = static_cast<uint32_t>((cap_rows_512 < uint64_t(sb_max_cap)) ? cap_rows_512 : uint64_t(sb_max_cap));
    const uint32_t fc1_bm       = use_prewht_fc1 ? 80u : select_moe_fc1_bm(M);
    const uint32_t down_bm      = use_postwht_4pass ? 80u : MOE_V7_BM;
    const uint32_t fc1_l2_share = select_moe_fc1_l2_share();
    const uint32_t total_pairs  = M * KIMI_TOP_K;

    uint32_t max_sbs = 1u;
    uint32_t work_ctrs_needed = 1u;
    if (scatter_mode == 0) {
        uint32_t eff_sb_min   = (sb_cap_512 > 127u) ? (sb_cap_512 - 127u) : 1u;
        max_sbs               = 1u + (total_pairs / eff_sb_min);
        uint32_t max_tiles128 = (total_pairs / MOE_V7_BM) + KIMI_EXPERTS;
        if (max_sbs > max_tiles128) max_sbs = max_tiles128;
        if (max_sbs < 1u) max_sbs = 1u;
        work_ctrs_needed = 1u + L2_OB_PASSES * max_sbs;
    } else {
        work_ctrs_needed = use_postwht_4pass ? (32u + pass_sched.n_passes) : (1u + pass_sched.n_passes);
    }
    if (work_ctrs_needed > MAX_WORK_CTRS) return false;

    // Zero-extra-VRAM aliasing:
    //  - sign_meta uses reserved tail subtile 9215 of down_pre_btab slice 0 (max active subtiles <= 8976).
    //  - When use_postwht_4pass (scatter_mode == 3), BM=80 Down tiles (<= 1,715) alias into unused sc.pair_loc (256 KiB = 16,384 tiles).
    MoeV7SignMeta* sign_meta = (use_prewht_fc1 || use_postwht_4pass)
        ? reinterpret_cast<MoeV7SignMeta*>(sc.down_pre_btab + uint64_t(MOE_V7_SIGN_META_SUB) * 512u)
        : nullptr;
    MoeV7Tile*   tiles_down = use_postwht_4pass ? reinterpret_cast<MoeV7Tile*>(sc.pair_loc) : sc.tiles;
    uint32_t*    pair_loc_p = use_postwht_4pass ? nullptr : sc.pair_loc;
    MoeV7SbDesc* sbs_p      = use_postwht_4pass ? nullptr : sc.sbs;

    moe_v7_group_hybrid_kernel<<<1, 256, 0, stream>>>(
        topk_ids, topk_gates, sc.sorted_tok, sc.sorted_gate, pair_loc_p,
        sc.tiles_fc1, tiles_down, sbs_p, sc.d_num_tiles,
        sb_cap_512, fc1_bm, down_bm, fc1_l2_share, sc.d_work_ctrs, work_ctrs_needed, M);
    if (scatter_mode == 0) {
        moe_v7_sort_pair_loc_16_kernel<<<(total_pairs + 255u) / 256u, 256, 0, stream>>>(sc.pair_loc, M);
    }
    if (use_prewht_fc1 || use_postwht_4pass) {
        if (cached_sign_meta != nullptr) {
            if (cudaMemcpyAsync(sign_meta, cached_sign_meta, sizeof(MoeV7SignMeta),
                                cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
                return false;
            }
        } else {
            if (!launch_moe_v7_verify_signs(moe_blobs, sign_meta, use_prewht_fc1, use_postwht_4pass, stream)) {
                return false;
            }
        }
    }

    uint32_t fc1_blocks = (M < 64u) ? 24u : 48u;
    if (use_prewht_fc1) {
        constexpr size_t smem_pre = sizeof(MoeFc1PreWhtBm80Smem);
        constexpr size_t smem_fb  = sizeof(MoeFc1Bm80Smem);
        if (!ensure_moe_smem_optin(reinterpret_cast<const void*>(moe_v7_fc1_2xc_prewht_bm80_kernel), smem_pre) ||
            !ensure_moe_smem_optin(reinterpret_cast<const void*>(moe_v7_fc1_2xc_shx_bm80_kernel), smem_fb)) {
            return false;
        }
        __half* x_wht_f16 = reinterpret_cast<__half*>(out_accum);
        const uint32_t pre_blocks = (M * 28u + 7u) >> 3u;
        moe_v7_pre_wht128_kernel<<<pre_blocks, 256, 0, stream>>>(x_latent, sign_meta, x_wht_f16, M);
        moe_v7_fc1_2xc_prewht_bm80_kernel<<<fc1_blocks, 512, smem_pre, stream>>>(
            x_wht_f16, sign_meta, moe_blobs, sc.sorted_tok, sc.tiles_fc1, sc.d_num_tiles,
            sc.d_work_ctrs, sc.down_pre_btab, MOE_V7_SUB_STRIDE_U32);
        // Zero-host-sync fail-closed fallback (exits on instruction 1 when sign_in_ok != 0):
        moe_v7_fc1_2xc_shx_bm80_kernel<<<fc1_blocks, 512, smem_fb, stream>>>(
            x_latent, moe_blobs, sc.sorted_tok, sc.tiles_fc1, sc.d_num_tiles,
            sc.d_work_ctrs, sc.down_pre_btab, MOE_V7_SUB_STRIDE_U32, &sign_meta->sign_in_ok);
    } else if (fc1_bm == 40u) {
        constexpr size_t smem_b = sizeof(MoeFc1Bm40Smem);
        if (!ensure_moe_smem_optin(reinterpret_cast<const void*>(moe_v7_fc1_4xc_shx_bm40_kernel), smem_b)) return false;
        moe_v7_fc1_4xc_shx_bm40_kernel<<<fc1_blocks, 512, smem_b, stream>>>(
            x_latent, moe_blobs, sc.sorted_tok, sc.tiles_fc1, sc.d_num_tiles,
            sc.d_work_ctrs, sc.down_pre_btab, MOE_V7_SUB_STRIDE_U32);
    } else if (fc1_bm == 80u) {
        constexpr size_t smem_b = sizeof(MoeFc1Bm80Smem);
        if (!ensure_moe_smem_optin(reinterpret_cast<const void*>(moe_v7_fc1_2xc_shx_bm80_kernel), smem_b)) return false;
        moe_v7_fc1_2xc_shx_bm80_kernel<<<fc1_blocks, 512, smem_b, stream>>>(
            x_latent, moe_blobs, sc.sorted_tok, sc.tiles_fc1, sc.d_num_tiles,
            sc.d_work_ctrs, sc.down_pre_btab, MOE_V7_SUB_STRIDE_U32);
    } else {
        moe_v7_fc1_4xc_bm32_kernel<<<fc1_blocks, 512, 0, stream>>>(
            x_latent, moe_blobs, sc.sorted_tok, sc.tiles_fc1, sc.d_num_tiles,
            sc.d_work_ctrs, sc.down_pre_btab, MOE_V7_SUB_STRIDE_U32);
    }

    if (scatter_mode == 0) {
        const uint32_t scatter_blocks = (M + 7u) >> 3u;
        const uint32_t dn_blocks      = (M < 64u) ? 48u : 96u;
        for (uint32_t pass = 0u; pass < L2_OB_PASSES; pass++) {
            uint32_t ob0 = pass * L2_OB_STEP;
            for (uint32_t sb = 0u; sb < max_sbs; sb++) {
                uint32_t wid = 1u + pass * max_sbs + sb;
                moe_v7_down_bm128_subpacked_kernel<<<dn_blocks, 256, 0, stream>>>(
                    sc.down_pre_btab, MOE_V7_SUB_STRIDE_U32, moe_blobs, sc.sorted_gate,
                    sc.tiles, sc.sbs, sc.d_num_tiles, sb, ob0, L2_OB_STEP,
                    sb_buf, L2_OB_STEP * 128u, sc.d_work_ctrs + wid);
                moe_v7_scatter_1warp_kernel<<<scatter_blocks, 256, 0, stream>>>(
                    sb_buf, sc.pair_loc, sc.sbs, sc.d_num_tiles, sb, ob0, L2_OB_STEP,
                    L2_OB_STEP * 128u, out_accum, M);
            }
        }
    } else {
        const bool use_smem_btab = select_moe_down_smem_btab(scatter_mode);
        const bool use_2xob      = select_moe_down_2xob();
        const bool use_prefetch  = select_moe_down_prefetch();

        const uint32_t dn_blocks_2cta = (M < 64u) ? 48u : 96u;
        const uint32_t dn_blocks_1cta = (M < 64u) ? 24u : 48u;

        auto smem_btab_kptr = [&]() -> const void* {
            if (scatter_mode == 3) {
                if (use_prefetch) {
                    return use_2xob
                        ? reinterpret_cast<const void*>(moe_v7_down_bm128_fused_smem_btab_kernel<3, true, true>)
                        : reinterpret_cast<const void*>(moe_v7_down_bm128_fused_smem_btab_kernel<3, true, false>);
                }
                return use_2xob
                    ? reinterpret_cast<const void*>(moe_v7_down_bm128_fused_smem_btab_kernel<3, false, true>)
                    : reinterpret_cast<const void*>(moe_v7_down_bm128_fused_smem_btab_kernel<3, false, false>);
            }
            if (use_prefetch) {
                return use_2xob
                    ? reinterpret_cast<const void*>(moe_v7_down_bm128_fused_smem_btab_kernel<2, true, true>)
                    : reinterpret_cast<const void*>(moe_v7_down_bm128_fused_smem_btab_kernel<2, true, false>);
            }
            return use_2xob
                ? reinterpret_cast<const void*>(moe_v7_down_bm128_fused_smem_btab_kernel<2, false, true>)
                : reinterpret_cast<const void*>(moe_v7_down_bm128_fused_smem_btab_kernel<2, false, false>);
        };

        if (use_postwht_4pass) {
            if (!ensure_moe_smem_optin(reinterpret_cast<const void*>(moe_v7_down_bm80_2ob_512_kernel),
                                       sizeof(MoeDownPostWht512Smem))) {
                return false;
            }
        }
        if (use_smem_btab) {
            const size_t smem_b = use_prefetch ? sizeof(MoeDownSmemBtab4) : sizeof(MoeDownSmemBtab);
            if (!ensure_moe_smem_optin(smem_btab_kptr(), smem_b)) return false;
        }

        const size_t out_bytes = size_t(M) * size_t(KIMI_ROUTED_HIDDEN) * sizeof(float);
        if (cudaMemsetAsync(out_accum, 0, out_bytes, stream) != cudaSuccess) return false;

        if (pass_cb && pass_cb->on_fc1_done) {
            pass_cb->on_fc1_done(pass_cb->user, stream);
        }

        const uint32_t* const fb_guard = use_postwht_4pass ? &sign_meta->sign_out_ok : nullptr;

        for (uint32_t pass = 0u; pass < pass_sched.n_passes; pass++) {
            const uint32_t ob0    = pass_sched.ob0[pass];
            const uint32_t ob_cnt = pass_sched.ob_cnt[pass];
            uint32_t* wctr        = sc.d_work_ctrs + 1u + pass;
            uint32_t* wctr_fb     = use_postwht_4pass ? (sc.d_work_ctrs + 32u + pass) : wctr;

            if (use_postwht_4pass) {
                constexpr size_t smem_pw = sizeof(MoeDownPostWht512Smem);
                moe_v7_down_bm80_2ob_512_kernel<<<dn_blocks_1cta, 512, smem_pw, stream>>>(
                    sc.down_pre_btab, MOE_V7_SUB_STRIDE_U32, moe_blobs, sign_meta,
                    sc.sorted_tok, sc.sorted_gate, tiles_down, sc.d_num_tiles,
                    ob0, ob_cnt, out_accum, wctr);
                const uint32_t wht_blocks = (M * ob_cnt + 7u) >> 3u;
                moe_v7_i32_to_f32_wht_kernel<<<wht_blocks, 256, 0, stream>>>(
                    out_accum, sign_meta, M, ob0, ob_cnt);
            }

            if (use_smem_btab) {
                const size_t smem_b = use_prefetch ? sizeof(MoeDownSmemBtab4) : sizeof(MoeDownSmemBtab);
                if (scatter_mode == 3) {
                    if (use_prefetch) {
                        if (use_2xob) {
                            moe_v7_down_bm128_fused_smem_btab_kernel<3, true, true><<<dn_blocks_1cta, 256, smem_b, stream>>>(
                                sc.down_pre_btab, MOE_V7_SUB_STRIDE_U32, moe_blobs, sc.sorted_tok, sc.sorted_gate,
                                tiles_down, sc.d_num_tiles, ob0, ob_cnt, out_accum, wctr_fb, fb_guard);
                        } else {
                            moe_v7_down_bm128_fused_smem_btab_kernel<3, true, false><<<dn_blocks_1cta, 256, smem_b, stream>>>(
                                sc.down_pre_btab, MOE_V7_SUB_STRIDE_U32, moe_blobs, sc.sorted_tok, sc.sorted_gate,
                                tiles_down, sc.d_num_tiles, ob0, ob_cnt, out_accum, wctr_fb, fb_guard);
                        }
                    } else {
                        if (use_2xob) {
                            moe_v7_down_bm128_fused_smem_btab_kernel<3, false, true><<<dn_blocks_1cta, 256, smem_b, stream>>>(
                                sc.down_pre_btab, MOE_V7_SUB_STRIDE_U32, moe_blobs, sc.sorted_tok, sc.sorted_gate,
                                tiles_down, sc.d_num_tiles, ob0, ob_cnt, out_accum, wctr_fb, fb_guard);
                        } else {
                            moe_v7_down_bm128_fused_smem_btab_kernel<3, false, false><<<dn_blocks_1cta, 256, smem_b, stream>>>(
                                sc.down_pre_btab, MOE_V7_SUB_STRIDE_U32, moe_blobs, sc.sorted_tok, sc.sorted_gate,
                                tiles_down, sc.d_num_tiles, ob0, ob_cnt, out_accum, wctr_fb, fb_guard);
                        }
                    }
                } else {
                    if (use_prefetch) {
                        if (use_2xob) {
                            moe_v7_down_bm128_fused_smem_btab_kernel<2, true, true><<<dn_blocks_1cta, 256, smem_b, stream>>>(
                                sc.down_pre_btab, MOE_V7_SUB_STRIDE_U32, moe_blobs, sc.sorted_tok, sc.sorted_gate,
                                tiles_down, sc.d_num_tiles, ob0, ob_cnt, out_accum, wctr_fb, fb_guard);
                        } else {
                            moe_v7_down_bm128_fused_smem_btab_kernel<2, true, false><<<dn_blocks_1cta, 256, smem_b, stream>>>(
                                sc.down_pre_btab, MOE_V7_SUB_STRIDE_U32, moe_blobs, sc.sorted_tok, sc.sorted_gate,
                                tiles_down, sc.d_num_tiles, ob0, ob_cnt, out_accum, wctr_fb, fb_guard);
                        }
                    } else {
                        if (use_2xob) {
                            moe_v7_down_bm128_fused_smem_btab_kernel<2, false, true><<<dn_blocks_1cta, 256, smem_b, stream>>>(
                                sc.down_pre_btab, MOE_V7_SUB_STRIDE_U32, moe_blobs, sc.sorted_tok, sc.sorted_gate,
                                tiles_down, sc.d_num_tiles, ob0, ob_cnt, out_accum, wctr_fb, fb_guard);
                        } else {
                            moe_v7_down_bm128_fused_smem_btab_kernel<2, false, false><<<dn_blocks_1cta, 256, smem_b, stream>>>(
                                sc.down_pre_btab, MOE_V7_SUB_STRIDE_U32, moe_blobs, sc.sorted_tok, sc.sorted_gate,
                                tiles_down, sc.d_num_tiles, ob0, ob_cnt, out_accum, wctr_fb, fb_guard);
                        }
                    }
                }
            } else if (scatter_mode == 3) {
                if (use_2xob) {
                    moe_v7_down_bm128_fused_scatter_kernel<3, true><<<dn_blocks_2cta, 256, 0, stream>>>(
                        sc.down_pre_btab, MOE_V7_SUB_STRIDE_U32, moe_blobs, sc.sorted_tok, sc.sorted_gate,
                        tiles_down, sc.d_num_tiles, ob0, ob_cnt, out_accum, wctr_fb, fb_guard);
                } else {
                    moe_v7_down_bm128_fused_scatter_kernel<3, false><<<dn_blocks_2cta, 256, 0, stream>>>(
                        sc.down_pre_btab, MOE_V7_SUB_STRIDE_U32, moe_blobs, sc.sorted_tok, sc.sorted_gate,
                        tiles_down, sc.d_num_tiles, ob0, ob_cnt, out_accum, wctr_fb, fb_guard);
                }
            } else {
                if (use_2xob) {
                    moe_v7_down_bm128_fused_scatter_kernel<2, true><<<dn_blocks_2cta, 256, 0, stream>>>(
                        sc.down_pre_btab, MOE_V7_SUB_STRIDE_U32, moe_blobs, sc.sorted_tok, sc.sorted_gate,
                        tiles_down, sc.d_num_tiles, ob0, ob_cnt, out_accum, wctr_fb, fb_guard);
                } else {
                    moe_v7_down_bm128_fused_scatter_kernel<2, false><<<dn_blocks_2cta, 256, 0, stream>>>(
                        sc.down_pre_btab, MOE_V7_SUB_STRIDE_U32, moe_blobs, sc.sorted_tok, sc.sorted_gate,
                        tiles_down, sc.d_num_tiles, ob0, ob_cnt, out_accum, wctr_fb, fb_guard);
                }
            }

            if (scatter_mode == 3) {
                const uint32_t cvt_blocks = (M * (ob_cnt << 5u) + 255u) / 256u;
                moe_v7_i32_to_f32_inplace_kernel<<<cvt_blocks, 256, 0, stream>>>(
                    out_accum, M, ob0, ob_cnt, fb_guard);
            }
            if (pass_cb && pass_cb->on_pass_done) {
                pass_cb->on_pass_done(pass_cb->user, pass, pass_sched.n_passes, ob0, ob_cnt, stream);
            }
        }
    }

    return cudaGetLastError() == cudaSuccess;
}

}  // namespace kimi_v7
