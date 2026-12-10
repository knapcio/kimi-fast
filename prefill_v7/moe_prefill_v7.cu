// moe_prefill_v7.cu — Zero-Host-Sync Wave-2 Fused FC1 + BM=128 Double-Buffered L2 Down & Scatter
// 100% Bit-Exact Deterministic Ascending-Expert Trellis k1p5 MoE Prefill (sm_121a, 0 B spills, M = 1..4096!)
#include "moe_prefill_v7.cuh"
#include "moe_prewht_mma.cuh"
#include "../include/kimi_ptx.cuh"
#include "../include/kimi_moe_layout.cuh"
#include <cstddef>
#if KIMI_PREFILL_GROUP_PARALLEL_CHECK || (KIMI_PREFILL_DOWN_TWO_PASS && KIMI_PREFILL_DOWN_TWO_PASS_CHECK) || \
    KIMI_PREFILL_SUPERCHUNK_CHECK
#include <cstdio>
#endif

// Build-time prefill switches (Makefile EXTRA_CXXFLAGS). Both change only how the same values are moved, so the
// outputs are byte-identical with either setting; at 0 the kernels compile exactly as without them.
//   KIMI_PREFILL_TILE_REUSE=1      pre-WHT BM=80 FC1: each Gate / Up half scales the landed x_wht tile by its alpha
//                                  once per kb into SMEM; both output-block passes read the scaled tile.
//   KIMI_PREFILL_DOWN_TRANSPOSED=1 post-WHT BM=80 Down (default 1): Q14.17 updates transposed in SMEM so each red.add
//                                  instruction covers one 128 B token-row segment instead of four rows.
#ifndef KIMI_PREFILL_TILE_REUSE
#define KIMI_PREFILL_TILE_REUSE 0
#endif
#ifndef KIMI_PREFILL_DOWN_TRANSPOSED
#define KIMI_PREFILL_DOWN_TRANSPOSED 1
#endif
// KIMI_PREFILL_ALPHA_ON_WEIGHTS (--turbo: alpha on the FP32 K-block partial) and KIMI_PREFILL_TILE_REUSE (alpha on the
// SMEM tile once per kb) replace the same alpha step of the pre-WHT FC1 differently; they are not combined.
#if KIMI_PREFILL_TILE_REUSE && KIMI_PREFILL_ALPHA_ON_WEIGHTS
#error "KIMI_PREFILL_TILE_REUSE=1 and KIMI_PREFILL_ALPHA_ON_WEIGHTS=1 cannot both be on (both rewrite the pre-WHT FC1 alpha step)"
#endif

// Lossy --turbo routed-MoE FC1 (build switch, default 1; 0 compiles none of it). 1 = Gate/Up on kind::mxf8f6f4 E4M3 x E4M3 with
// MXFP8 activations. Selected per launch by launch_moe_prefill_v7's turbo_fp8 argument.
#ifndef KIMI_TURBO_PREFILL_FP8
#define KIMI_TURBO_PREFILL_FP8 1
#endif
#if KIMI_TURBO_PREFILL_FP8 != 0 && KIMI_TURBO_PREFILL_FP8 != 1
#error "KIMI_TURBO_PREFILL_FP8 must be 0 or 1"
#endif
// KIMI_TURBO_PREFILL_FP8 (--turbo E4M3 pre-WHT FC1) and KIMI_PREFILL_ALPHA_ON_WEIGHTS (--turbo block-scaled alpha in the
// BF16 pre-WHT FC1) replace the same --turbo FC1 launch with different kernels; with both compiled in the FP8 kernel
// would always run and the alpha switch would only change its digest bit, so they are not combined.
#if KIMI_TURBO_PREFILL_FP8 && KIMI_PREFILL_ALPHA_ON_WEIGHTS
#error "KIMI_TURBO_PREFILL_FP8=1 and KIMI_PREFILL_ALPHA_ON_WEIGHTS=1 cannot both be on (both replace the --turbo pre-WHT FC1)"
#endif

namespace kimi_v7 {

DownBuild linked_down_build() { return kDownBuild; }

static constexpr uint32_t OFF_GATE_CODES = 0u;
static constexpr uint32_t OFF_UP_CODES   = KIMI_EXPERT_CODES_BYTES;
static constexpr uint32_t OFF_DOWN_CODES = 2u * KIMI_EXPERT_CODES_BYTES;
static constexpr uint32_t OFF_SCALES_F16 = 3u * KIMI_EXPERT_CODES_BYTES;

// Signed per-column tables of the full layout (gate_sv / up_sv / down_su offsets: kimi::MoeBlobLayout).
static constexpr uint32_t SC_GATE_SU = 0u;
static constexpr uint32_t SC_UP_SU   = 3584u + 512u;
static constexpr uint32_t SC_DOWN_SV = 3584u + 512u + 3584u + 512u + 512u;

static constexpr uint32_t L2_OB_PASSES  = 7u;
static constexpr uint32_t L2_SB_MAX_CAP = 65536u; // Keep single super-batch when ext_tile_out fits (7 scatter passes total; standalone clamps to sc.tile_out_rows=8192)
static constexpr uint32_t MAX_WORK_CTRS = 1u + L2_OB_PASSES * MOE_V7_MAX_TILES; // 9,857 uint32 (safe for any sb_cap>=128)

static constexpr uint32_t FC1_L2_KEEP_BIT       = 0x80000000u;
static constexpr uint32_t FC1_EID_MASK          = 0x7FFFFFFFu;
static constexpr float    Q14_17_SCALE          = 131072.0f;               // 2^17 (exact power of 2)
static constexpr float    Q14_17_INV_SCALE      = 1.0f / 131072.0f;        // 2^-17 (exact power of 2)
static constexpr float    Q14_17_MAX_PER_EXPERT = 1023.0f;                 // 16*1023*2^17 < INT32_MAX
static constexpr uint64_t L2_ACC_F32_BUDGET     = 8ull * 1024ull * 1024ull;  // 8 MiB slice (ob_step=4 at M=4096 -> L2-hot on GB10 24 MiB L2)
static constexpr uint32_t MOE_V7_SIGN_META_SUB  = 9215u;                     // Reserved tail subtile in down_pre_btab slice 0 (max active subtiles <= 8976 < 9215 -> 0 B extra VRAM!)

#if KIMI_PREFILL_GROUP_PARALLEL
// Multi-CTA grouping: CTA b owns pairs [b * 2048, (b + 1) * 2048) (128 rows); each of its 8 warps owns 256
// consecutive pairs, 8 per lane.
static constexpr uint32_t GROUP_CTA_PAIRS  = 2048u;
static constexpr uint32_t GROUP_THREADS    = 256u;
static constexpr uint32_t GROUP_WARPS      = GROUP_THREADS / 32u;
static constexpr uint32_t GROUP_WARP_PAIRS = GROUP_CTA_PAIRS / GROUP_WARPS;  // 256
static constexpr uint32_t GROUP_LANE_PAIRS = GROUP_WARP_PAIRS / 32u;         // 8
static constexpr uint32_t GROUP_MAX_CTAS   = MOE_V7_MAX_PAIRS / GROUP_CTA_PAIRS;  // 32
static constexpr uint32_t GROUP_SCAN_WARPS = KIMI_EXPERTS / 32u;             // 28: one scan thread per expert
static_assert(MOE_V7_MAX_PAIRS % GROUP_CTA_PAIRS == 0u && GROUP_CTA_PAIRS % KIMI_TOP_K == 0u, "whole rows per CTA");
static_assert(KIMI_EXPERTS % 32u == 0u && GROUP_SCAN_WARPS <= 32u, "one scan thread per expert, at most 32 warps");
static constexpr size_t GROUP_PART_WORDS = size_t(GROUP_MAX_CTAS) * KIMI_EXPERTS;
#endif
#if KIMI_PREFILL_GROUP_PARALLEL_CHECK
static constexpr uint32_t GROUP_REF_TILES = MOE_V7_MAX_TILES_32;  // >= BM=80 Down tiles (65536 / 80 + 896)
static constexpr size_t   GROUP_MARK_WORDS = size_t(MOE_V7_MAX_PAIRS) + 4u;  // claim bits + one launch's results
#endif

#if KIMI_PREFILL_GROUP_PARALLEL
static size_t group_scratch_bytes() {
    size_t b = GROUP_PART_WORDS * sizeof(uint32_t);
#if KIMI_PREFILL_GROUP_PARALLEL_CHECK
    b += size_t(MOE_V7_MAX_PAIRS) * (2ull * sizeof(uint32_t) + sizeof(float)) +
         2ull * GROUP_REF_TILES * sizeof(MoeV7Tile) + size_t(MOE_V7_MAX_TILES) * sizeof(MoeV7SbDesc) +
         4ull * sizeof(uint32_t) + GROUP_MARK_WORDS * sizeof(uint32_t);
#endif
    return b;
}

static bool group_scratch_alloc(MoeV7Scratch& s) {
    if (cudaMalloc(&s.group_part, GROUP_PART_WORDS * sizeof(uint32_t)) != cudaSuccess) return false;
#if KIMI_PREFILL_GROUP_PARALLEL_CHECK
    if (cudaMalloc(&s.ref_sorted_tok,  MOE_V7_MAX_PAIRS * sizeof(uint32_t))      != cudaSuccess ||
        cudaMalloc(&s.ref_sorted_gate, MOE_V7_MAX_PAIRS * sizeof(float))         != cudaSuccess ||
        cudaMalloc(&s.ref_pair_loc,    MOE_V7_MAX_PAIRS * sizeof(uint32_t))      != cudaSuccess ||
        cudaMalloc(&s.ref_tiles_dn,    GROUP_REF_TILES * sizeof(MoeV7Tile))      != cudaSuccess ||
        cudaMalloc(&s.ref_tiles_fc1,   GROUP_REF_TILES * sizeof(MoeV7Tile))      != cudaSuccess ||
        cudaMalloc(&s.ref_sbs,         MOE_V7_MAX_TILES * sizeof(MoeV7SbDesc))   != cudaSuccess ||
        cudaMalloc(&s.ref_num_tiles,   4ull * sizeof(uint32_t))                  != cudaSuccess ||
        cudaMalloc(&s.ref_mark,        GROUP_MARK_WORDS * sizeof(uint32_t))      != cudaSuccess) {
        return false;
    }
#endif
    return true;
}
#endif

#if KIMI_PREFILL_SUPERCHUNK
namespace {
constexpr uint32_t kSuperPairs = MOE_V7_SUPER_M * KIMI_TOP_K;
// Each input flag class adds at most one partial tile and subtile per expert.
constexpr uint32_t kClassTiles = kSuperPairs / 80u + KIMI_EXPERTS;
constexpr uint32_t kSuperSubStride = (kSuperPairs / 8u + 2u * KIMI_EXPERTS) * 512u;
struct SuperStorage {
    MoeV7SignMeta meta;
    uint32_t counts[8], counters[36];
    uint32_t sorted_tok[kSuperPairs];
    float sorted_gate[kSuperPairs];
    MoeV7Tile fc1[2u * kClassTiles], down[2u * kClassTiles];
    alignas(16) uint32_t btab[4ull * kSuperSubStride];
#if KIMI_PREFILL_SUPERCHUNK_CHECK
    alignas(16) float reference[size_t(MOE_V7_MAX_M) * KIMI_ROUTED_HIDDEN];
    unsigned long long mismatches;
    uint32_t reference_trace[4], actual_trace[4];
#endif
};
} // namespace

#if KIMI_PREFILL_SUPERCHUNK_CHECK
void MoeV7Scratch::finish_super_step(bool matched) {
    ++super_steps;
    bad_steps += !matched;
    reported_diffs = super_diffs;
    if (check_rank == 0u && (super_steps == 1 || super_steps % 64 == 0 || !matched))
        std::fprintf(stderr, "[superchunk-check] steps=%llu calls=%llu local_mismatches=%llu failed_steps=%llu\n",
                     super_steps, super_checks, super_diffs, bad_steps);
}
#endif

size_t MoeV7Scratch::super_bytes() { return sizeof(SuperStorage); }

bool MoeV7Scratch::reserve_super() {
    if (super_storage) return true;
    if (cudaMalloc(&super_storage, super_bytes()) != cudaSuccess) return false;
    total_bytes += super_bytes();
    return true;
}
#endif

size_t MoeV7Scratch::calc_total_bytes(bool alloc_tile_out, uint32_t sb_rows) {
    size_t meta = size_t(MOE_V7_MAX_PAIRS) * (2ull * sizeof(uint32_t) + sizeof(float))
                + size_t(MOE_V7_MAX_TILES) * sizeof(MoeV7Tile)
                + size_t(MOE_V7_MAX_TILES_32) * sizeof(MoeV7Tile)
                + size_t(MOE_V7_MAX_TILES) * sizeof(MoeV7SbDesc)
                + (4ull + size_t(MAX_WORK_CTRS)) * sizeof(uint32_t);
    size_t dnb  = 4ull * size_t(MOE_V7_SUB_STRIDE_U32) * sizeof(uint32_t);
    size_t tout = alloc_tile_out ? (size_t(sb_rows) * 512ull * sizeof(float)) : 0ull;
    size_t total = meta + dnb + tout;
#if KIMI_PREFILL_GROUP_PARALLEL
    total += group_scratch_bytes();
#endif
#if KIMI_PREFILL_DOWN_LOCAL_AGG
    total += size_t(DOWN_AGG_MAX_CTAS) * size_t(MOE_V7_MAX_M) * 128ull * sizeof(int32_t)
           + size_t(DOWN_AGG_MAX_CTAS) * 128ull * sizeof(uint32_t);
#endif
#if KIMI_PREFILL_DOWN_TWO_PASS && KIMI_PREFILL_DOWN_TWO_PASS_CHECK
    total += down_check_bytes;
#endif
    return total;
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
#if KIMI_PREFILL_GROUP_PARALLEL
    if (!group_scratch_alloc(*this)) {
        free();
        return false;
    }
#endif
#if KIMI_PREFILL_DOWN_LOCAL_AGG
    const size_t agg_b  = size_t(DOWN_AGG_MAX_CTAS) * size_t(MOE_V7_MAX_M) * 128ull * sizeof(int32_t);
    const size_t mask_b = size_t(DOWN_AGG_MAX_CTAS) * 128ull * sizeof(uint32_t);
    if (cudaMalloc(&down_agg, agg_b) != cudaSuccess ||
        cudaMalloc(&down_agg_mask, mask_b) != cudaSuccess) {
        free();
        return false;
    }
#endif
#if KIMI_PREFILL_DOWN_TWO_PASS && KIMI_PREFILL_DOWN_TWO_PASS_CHECK
    if (cudaMalloc(&down_reference, down_reference_bytes) != cudaSuccess ||
        cudaMalloc(&down_mismatches, 2u * sizeof(*down_mismatches)) != cudaSuccess ||
        cudaMemset(down_mismatches, 0, 2u * sizeof(*down_mismatches)) != cudaSuccess ||
        cudaStreamSynchronize(nullptr) != cudaSuccess) {
        free();
        return false;
    }
#endif
    tile_out_rows = alloc_tile_out ? sb_rows : 0u;
    total_bytes   = calc_total_bytes(alloc_tile_out, sb_rows);
    return true;
}

void MoeV7Scratch::free() {
    auto sf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
#if KIMI_PREFILL_SUPERCHUNK
#if KIMI_PREFILL_SUPERCHUNK_CHECK
    if (super_storage && check_rank == 0u)
        std::fprintf(stderr, "[superchunk-check] release steps=%llu calls=%llu local_mismatches=%llu failed_steps=%llu\n",
                     super_steps, super_checks, super_diffs, bad_steps);
    super_steps = super_checks = super_diffs = reported_diffs = bad_steps = 0;
#endif
    sf(super_storage);
#endif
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
#if KIMI_PREFILL_GROUP_PARALLEL
    sf(group_part);
#endif
#if KIMI_PREFILL_DOWN_LOCAL_AGG
    sf(down_agg);
    sf(down_agg_mask);
#endif
#if KIMI_PREFILL_GROUP_PARALLEL_CHECK
    sf(ref_sorted_tok);
    sf(ref_sorted_gate);
    sf(ref_pair_loc);
    sf(ref_tiles_dn);
    sf(ref_tiles_fc1);
    sf(ref_sbs);
    sf(ref_num_tiles);
    sf(ref_mark);
#endif
#if KIMI_PREFILL_DOWN_TWO_PASS && KIMI_PREFILL_DOWN_TWO_PASS_CHECK
    sf(down_reference);
    sf(down_mismatches);
    down_values_checked = 0u;
    down_check_steps = 0u;
#endif
    tile_out_rows = 0u;
    total_bytes   = 0u;
}

#if KIMI_PREFILL_DOWN_TWO_PASS && KIMI_PREFILL_DOWN_TWO_PASS_CHECK
bool MoeV7Scratch::report_down_check(uint32_t rank, bool release) {
    if (!down_mismatches) return true;
    if (!release) ++down_check_steps;
    unsigned long long bad[2]{};
    if (cudaMemcpy(bad, down_mismatches, sizeof(bad), cudaMemcpyDeviceToHost) != cudaSuccess) return false;
    if (rank == 0u && (release || down_check_steps == 1u || down_check_steps % 64u == 0u || bad[0] || bad[1])) {
        std::fprintf(stderr, "[down-check] r0 %s steps=%llu checked_f32=%llu mismatched_f32=%llu flag_mismatches=%llu\n",
                     release ? "release" : "prefill", (unsigned long long)down_check_steps,
                     (unsigned long long)down_values_checked, bad[0], bad[1]);
    }
    return bad[0] == 0 && bad[1] == 0;
}
#endif

namespace {

__device__ __forceinline__ void st_cs_f4(float* ptr, float4 v) {
    asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};"
                 :: "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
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

#if !KIMI_PREFILL_ALPHA_ON_WEIGHTS
// SCALE = false: the tile already holds x_wht * alpha (KIMI_PREFILL_TILE_REUSE), so the fragments go to the MMA as
// loaded. ldmatrix only moves 16-bit values, so a fragment of the scaled tile has the bits of the scaled fragment.
template <uint32_t NT, uint32_t CAP, bool SCALE = true>
__device__ __forceinline__ void pf_mma_k1p5_prewht_sub(
    const uint32_t* wtiles, const uint4* sm_b_u4, uint32_t alpha_h2, uint32_t j, uint32_t lane,
    const kimi::WordMap& wm, float acc[CAP][4])
{
    const uint32_t ld_r = lane & 7u;
    const uint32_t ld_m = (lane >> 3u) & 1u;
    const uint32_t ld_t = lane >> 4u;
    if constexpr (!SCALE) (void)alpha_h2;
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
            if constexpr (SCALE) {
                fb0[0] = mul_f16x2(fb0[0], alpha_h2);
                fb0[1] = mul_f16x2(fb0[1], alpha_h2);
            }
            kimi::mma_m16n8k16_f16(acc[ti], fa_cur, fb0);
            if constexpr (SCALE) {
                fb1[0] = mul_f16x2(fb1[0], alpha_h2);
                fb1[1] = mul_f16x2(fb1[1], alpha_h2);
            }
            kimi::mma_m16n8k16_f16(acc[ti + 1u], fa_cur, fb1);
        }
        if constexpr ((NT & 1u) != 0u) {
            constexpr uint32_t ti_last = NT - 1u;
            uint32_t fb[2];
            ldmatrix_x2_b16(fb[0], fb[1], b_u2 + (ti_last << 7u));
            if constexpr (SCALE) {
                fb[0] = mul_f16x2(fb[0], alpha_h2);
                fb[1] = mul_f16x2(fb[1], alpha_h2);
            }
            kimi::mma_m16n8k16_f16(acc[ti_last], fa_cur, fb);
        }
        if (u + 1u < 8u) {
            fa_cur[0] = fa_nxt[0]; fa_cur[1] = fa_nxt[1];
            fa_cur[2] = fa_nxt[2]; fa_cur[3] = fa_nxt[3];
        }
    }
}

template <uint32_t CAP, bool SCALE = true>
__device__ __forceinline__ void pf_mma_k1p5_prewht_dispatch(
    uint32_t ati, const uint32_t* wtiles, const uint4* sm_b_u4, uint32_t alpha_h2, uint32_t j, uint32_t lane,
    const kimi::WordMap& wm, float acc[CAP][4])
{
    switch (ati) {
        case 1u: pf_mma_k1p5_prewht_sub<1u, CAP, SCALE>(wtiles, sm_b_u4, alpha_h2, j, lane, wm, acc); break;
        case 2u: pf_mma_k1p5_prewht_sub<2u, CAP, SCALE>(wtiles, sm_b_u4, alpha_h2, j, lane, wm, acc); break;
        case 3u: pf_mma_k1p5_prewht_sub<3u, CAP, SCALE>(wtiles, sm_b_u4, alpha_h2, j, lane, wm, acc); break;
        case 4u: pf_mma_k1p5_prewht_sub<4u, CAP, SCALE>(wtiles, sm_b_u4, alpha_h2, j, lane, wm, acc); break;
        case 5u: pf_mma_k1p5_prewht_sub<5u, CAP, SCALE>(wtiles, sm_b_u4, alpha_h2, j, lane, wm, acc); break;
        case 6u: pf_mma_k1p5_prewht_sub<6u, CAP, SCALE>(wtiles, sm_b_u4, alpha_h2, j, lane, wm, acc); break;
        case 7u: pf_mma_k1p5_prewht_sub<7u, CAP, SCALE>(wtiles, sm_b_u4, alpha_h2, j, lane, wm, acc); break;
        case 8u: pf_mma_k1p5_prewht_sub<8u, CAP, SCALE>(wtiles, sm_b_u4, alpha_h2, j, lane, wm, acc); break;
        case 9u: pf_mma_k1p5_prewht_sub<9u, CAP, SCALE>(wtiles, sm_b_u4, alpha_h2, j, lane, wm, acc); break;
        default: pf_mma_k1p5_prewht_sub<10u, CAP, SCALE>(wtiles, sm_b_u4, alpha_h2, j, lane, wm, acc); break;
    }
}
#endif  // !KIMI_PREFILL_ALPHA_ON_WEIGHTS (moe_prewht_mma.cuh has the switch-on forms)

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
    uint32_t M
#if KIMI_PREFILL_SUPERCHUNK
    , const MoeV7SignMeta* slice_meta = nullptr, const uint32_t* previous = nullptr
#endif
    )
{
    uint32_t tid         = threadIdx.x;
    uint32_t warp        = tid >> 5u;
    uint32_t lane        = tid & 31u;
    uint32_t total_pairs = M * KIMI_TOP_K;

#if KIMI_PREFILL_SUPERCHUNK
    uint32_t active = ~0u;
    if (slice_meta) {
        const uint32_t all = (1u << (M / MOE_V7_MAX_M)) - 1u;
        active = (previous ? ~slice_meta->sign_in_ok : slice_meta->sign_in_ok) & all;
        // The first group clears the counters, including when it has no rows.
        if (previous && !active) {
            if (tid == 0u) { d_counts[0] = 0u; d_counts[1] = previous[1]; }
            return;
        }
    }
#endif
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
#if KIMI_PREFILL_SUPERCHUNK
        if (slice_meta && !(active & (1u << (p / MOE_V7_MAX_PAIRS)))) continue;
#endif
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
#if KIMI_PREFILL_SUPERCHUNK
        if (previous) { t128_cur = previous[1]; pair_cur = previous[2]; sub_cur = previous[3]; }
#endif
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
#if KIMI_PREFILL_SUPERCHUNK
        if (slice_meta) { d_counts[2] = pair_cur; d_counts[3] = sub_cur; }
#endif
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
#if KIMI_PREFILL_SUPERCHUNK
        if (slice_meta && !(active & (1u << (p / MOE_V7_MAX_PAIRS)))) continue;
#endif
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

#if KIMI_PREFILL_GROUP_PARALLEL
// Multi-CTA grouping: the same counts, tiles, super-batches and per-expert pair sets as moe_v7_group_hybrid_kernel.
// Within one expert the pairs are listed in
// ascending pair index p = row * 16 + slot: CTA b's pairs precede CTA b + 1's (column prefix over CTAs), warp w's
// precede warp w + 1's (prefix over warps), a lane's 8 pairs are visited in order, and the lanes of one visit are
// ranked by lane index with __match_any_sync (no atomic decides an order).

// First pair of a lane of CTA `cta`; the lane's 8 pairs are 32 apart inside its warp's 256.
__device__ __forceinline__ uint32_t group_first_pair(uint32_t cta, uint32_t warp, uint32_t lane) {
    return cta * GROUP_CTA_PAIRS + warp * GROUP_WARP_PAIRS + lane;
}

// Stage 1A-1: per-CTA expert counts -> part[cta][e]; also clears the work counters as the single-CTA kernel does.
__global__ __launch_bounds__(GROUP_THREADS)
void moe_v7_group_count_kernel(
    const uint32_t* __restrict__ topk_ids,
    uint32_t* __restrict__ part,
    uint32_t* __restrict__ d_work_ctrs,
    uint32_t work_ctrs_to_clear,
    uint32_t total_pairs)
{
    __shared__ uint32_t sm_cnt[KIMI_EXPERTS];
    const uint32_t tid = threadIdx.x;
    for (uint32_t e = tid; e < KIMI_EXPERTS; e += GROUP_THREADS) sm_cnt[e] = 0u;
    for (uint32_t i = blockIdx.x * GROUP_THREADS + tid; i < work_ctrs_to_clear; i += gridDim.x * GROUP_THREADS) {
        d_work_ctrs[i] = 0u;
    }
    const uint32_t p0 = group_first_pair(blockIdx.x, tid >> 5u, tid & 31u);
    uint32_t ids[GROUP_LANE_PAIRS];
#pragma unroll
    for (uint32_t i = 0u; i < GROUP_LANE_PAIRS; i++) {
        const uint32_t p = p0 + i * 32u;
        ids[i] = (p < total_pairs) ? topk_ids[p] : 0xFFFFFFFFu;
    }
    __syncthreads();
#pragma unroll
    for (uint32_t i = 0u; i < GROUP_LANE_PAIRS; i++) {
        if (ids[i] < KIMI_EXPERTS) atomicAdd(&sm_cnt[ids[i]], 1u);
    }
    __syncthreads();
    for (uint32_t e = tid; e < KIMI_EXPERTS; e += GROUP_THREADS) part[blockIdx.x * KIMI_EXPERTS + e] = sm_cnt[e];
}

__device__ __forceinline__ void group_add4(uint4& a, const uint4& b) {
    a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w;
}

// Inclusive scan of (pairs, FC1 tiles, Down tiles, Down subtiles) over the 896 experts (one thread each), in
// expert order. Returns the thread's inclusive value; `total` gets the sum over all experts.
__device__ __forceinline__ uint4 group_block_scan(uint4 v, uint4* sm_wsum, uint4& total) {
    const uint32_t lane = threadIdx.x & 31u, warp = threadIdx.x >> 5u;
#pragma unroll
    for (uint32_t d = 1u; d < 32u; d <<= 1u) {
        uint4 n;
        n.x = __shfl_up_sync(0xFFFFFFFFu, v.x, d);
        n.y = __shfl_up_sync(0xFFFFFFFFu, v.y, d);
        n.z = __shfl_up_sync(0xFFFFFFFFu, v.z, d);
        n.w = __shfl_up_sync(0xFFFFFFFFu, v.w, d);
        if (lane >= d) group_add4(v, n);
    }
    if (lane == 31u) sm_wsum[warp] = v;
    __syncthreads();
    if (warp == 0u) {
        uint4 w = (lane < GROUP_SCAN_WARPS) ? sm_wsum[lane] : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
        for (uint32_t d = 1u; d < 32u; d <<= 1u) {
            uint4 n;
            n.x = __shfl_up_sync(0xFFFFFFFFu, w.x, d);
            n.y = __shfl_up_sync(0xFFFFFFFFu, w.y, d);
            n.z = __shfl_up_sync(0xFFFFFFFFu, w.z, d);
            n.w = __shfl_up_sync(0xFFFFFFFFu, w.w, d);
            if (lane >= d) group_add4(w, n);
        }
        if (lane < GROUP_SCAN_WARPS) sm_wsum[lane] = w;
    }
    __syncthreads();
    if (warp > 0u) group_add4(v, sm_wsum[warp - 1u]);
    total = sm_wsum[GROUP_SCAN_WARPS - 1u];
    return v;
}

// Stage 1A-2 (one CTA, thread e = expert e): expert totals and offsets, FC1 / Down tiles and counts exactly as the
// single-CTA walk emits them; part[cta][e] becomes the first list slot of CTA cta's pairs of expert e. The
// super-batch walk (only when d_sbs != nullptr) stays sequential on thread 0.
__global__ __launch_bounds__(KIMI_EXPERTS, 1)
void moe_v7_group_scan_kernel(
    uint32_t* __restrict__ part,
    uint32_t n_ctas,
    MoeV7Tile* __restrict__ tiles32,
    MoeV7Tile* __restrict__ tiles128,
    MoeV7SbDesc* __restrict__ d_sbs,
    uint32_t* __restrict__ d_counts,
    uint32_t sb_cap_rows,
    uint32_t fc1_bm,
    uint32_t down_bm,
    uint32_t fc1_l2_share)
{
    __shared__ uint4    sm_wsum[GROUP_SCAN_WARPS];
    __shared__ uint32_t sm_cnt[KIMI_EXPERTS];
    __shared__ uint32_t sm_off[KIMI_EXPERTS];
    __shared__ uint32_t sm_t128[KIMI_EXPERTS];
    __shared__ uint32_t sm_sub[KIMI_EXPERTS];
    const uint32_t e = threadIdx.x;

    uint32_t v[GROUP_MAX_CTAS];
#pragma unroll
    for (uint32_t b = 0u; b < GROUP_MAX_CTAS; b++) v[b] = (b < n_ctas) ? part[b * KIMI_EXPERTS + e] : 0u;
    uint32_t c = 0u;
#pragma unroll
    for (uint32_t b = 0u; b < GROUP_MAX_CTAS; b++) c += v[b];

    // Down subtiles of the expert: sum over its Down tiles of ceil(rows / 8), as the walk adds them tile by tile.
    const uint32_t n_full = c / down_bm;
    const uint32_t rem    = c - n_full * down_bm;
    const uint4 mine = make_uint4(c, (c + fc1_bm - 1u) / fc1_bm, (c + down_bm - 1u) / down_bm,
                                  n_full * ((down_bm + 7u) >> 3u) + ((rem + 7u) >> 3u));
    uint4 total;
    uint4 ex = group_block_scan(mine, sm_wsum, total);
    ex.x -= mine.x; ex.y -= mine.y; ex.z -= mine.z; ex.w -= mine.w;

    uint32_t run = ex.x;
#pragma unroll
    for (uint32_t b = 0u; b < GROUP_MAX_CTAS; b++) {
        if (b < n_ctas) part[b * KIMI_EXPERTS + e] = run;
        run += v[b];
    }

    if (c > 0u) {
        const uint32_t fc1_sub = fc1_bm >> 3u;
        const uint32_t dn_sub  = down_bm >> 3u;
        for (uint32_t k = 0u; k < mine.y; k++) {
            const uint32_t so = k * fc1_bm;
            const uint32_t nr = min(fc1_bm, c - so);
            const uint32_t e_tagged = e | ((fc1_l2_share != 0u && (k + 1u < mine.y)) ? FC1_L2_KEEP_BIT : 0u);
            tiles32[ex.y + k] = {e_tagged, ex.x + so, nr, ex.w + k * fc1_sub};
        }
        for (uint32_t k = 0u; k < mine.z; k++) {
            const uint32_t so = k * down_bm;
            const uint32_t nr = min(down_bm, c - so);
            tiles128[ex.z + k] = {e, ex.x + so, nr, ex.w + k * dn_sub};
        }
    }
    if (e == KIMI_EXPERTS - 1u) {
        d_counts[0] = total.y;
        d_counts[1] = total.z;
    }

    if (d_sbs == nullptr) {
        if (e == 0u) d_counts[2] = 0u;
        return;
    }
    sm_cnt[e]  = c;
    sm_off[e]  = ex.x;
    sm_t128[e] = ex.z;
    sm_sub[e]  = ex.w;
    __syncthreads();
    if (e != 0u) return;
    uint32_t sb_idx = 0u, sb_p0 = 0u, sb_t0 = 0u, sb_sub0 = 0u;
    for (uint32_t x = 0u; x < KIMI_EXPERTS; x++) {
        const uint32_t cx = sm_cnt[x];
        if (cx == 0u) continue;
        const uint32_t pair_cur = sm_off[x];
        uint32_t t128_cur = sm_t128[x];
        uint32_t sub_cur  = sm_sub[x];
        const uint32_t nt_dn = (cx + down_bm - 1u) / down_bm;
        for (uint32_t k = 0u; k < nt_dn; k++) {
            const uint32_t nr    = min(down_bm, cx - k * down_bm);
            const uint32_t p_end = pair_cur + k * down_bm + nr;
            if (t128_cur > sb_t0 && (p_end - sb_p0) > sb_cap_rows) {
                d_sbs[sb_idx++] = {sb_t0, t128_cur, sb_p0, pair_cur + k * down_bm, sb_sub0, sub_cur};
                sb_t0   = t128_cur;
                sb_p0   = pair_cur + k * down_bm;
                sb_sub0 = sub_cur;
            }
            sub_cur += (nr + 7u) >> 3u;
            t128_cur++;
        }
    }
    if (total.z > sb_t0) d_sbs[sb_idx++] = {sb_t0, total.z, sb_p0, total.x, sb_sub0, total.w};
    d_counts[2] = sb_idx;
}

// Stage 1A-3: scatter. Per expert, warp w of CTA b starts at part[b][e] plus the pairs of warps 0..w-1; a visit's
// lanes with the same expert take consecutive slots in lane order, so the list stays in ascending pair order.
__global__ __launch_bounds__(GROUP_THREADS)
void moe_v7_group_scatter_kernel(
    const uint32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_gates,
    const uint32_t* __restrict__ part,
    uint32_t* __restrict__ sorted_tok,
    float* __restrict__ sorted_gate,
    uint32_t* __restrict__ pair_loc,
    uint32_t total_pairs)
{
    __shared__ uint32_t sm_slot[GROUP_WARPS][KIMI_EXPERTS];
    const uint32_t tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    for (uint32_t i = tid; i < GROUP_WARPS * KIMI_EXPERTS; i += GROUP_THREADS) (&sm_slot[0][0])[i] = 0u;
    const uint32_t p0 = group_first_pair(blockIdx.x, warp, lane);
    uint32_t ids[GROUP_LANE_PAIRS];
    float    gates[GROUP_LANE_PAIRS];
#pragma unroll
    for (uint32_t i = 0u; i < GROUP_LANE_PAIRS; i++) {
        const uint32_t p = p0 + i * 32u;
        ids[i]   = (p < total_pairs) ? topk_ids[p] : 0xFFFFFFFFu;
        gates[i] = (p < total_pairs) ? topk_gates[p] : 0.0f;
    }
    __syncthreads();
#pragma unroll
    for (uint32_t i = 0u; i < GROUP_LANE_PAIRS; i++) {
        if (ids[i] < KIMI_EXPERTS) atomicAdd(&sm_slot[warp][ids[i]], 1u);
    }
    __syncthreads();
    for (uint32_t e = tid; e < KIMI_EXPERTS; e += GROUP_THREADS) {
        uint32_t run = part[blockIdx.x * KIMI_EXPERTS + e];
#pragma unroll
        for (uint32_t w = 0u; w < GROUP_WARPS; w++) {
            const uint32_t c = sm_slot[w][e];
            sm_slot[w][e] = run;
            run += c;
        }
    }
    __syncthreads();

    const uint32_t lanes_below = (1u << lane) - 1u;
#pragma unroll
    for (uint32_t i = 0u; i < GROUP_LANE_PAIRS; i++) {
        const uint32_t p     = p0 + i * 32u;
        const uint32_t e     = ids[i];
        const bool     valid = e < KIMI_EXPERTS;
        const uint32_t peers = __match_any_sync(0xFFFFFFFFu, e);
        const uint32_t base  = valid ? sm_slot[warp][e] : 0u;
        __syncwarp();
        if (valid && (peers >> lane) == 1u) sm_slot[warp][e] = base + __popc(peers);  // highest lane of the group
        __syncwarp();
        if (valid) {
            const uint32_t pos = base + __popc(peers & lanes_below);
            sorted_tok[pos]  = p / KIMI_TOP_K;
            sorted_gate[pos] = gates[i];
            if (pair_loc != nullptr) pair_loc[p] = pos;
        } else if (pair_loc != nullptr && p < total_pairs) {
            pair_loc[p] = 0xFFFFFFFFu;
        }
    }
}
#endif  // KIMI_PREFILL_GROUP_PARALLEL

#if KIMI_PREFILL_GROUP_PARALLEL_CHECK
// Check build. Order-free metadata (counts, FC1 / Down tiles, super-batches) must be byte-equal between the two
// forms. The order of pairs inside one expert's list is not compared: the single-CTA kernel ranks the lanes of one
// visit with a shared-memory atomic, and no consumer depends on that order. Instead each form's lists must hold
// exactly the expert's (row, gate) pairs (a permutation, checked by claiming every pair once) and each form's
// pair_loc must send every pair to a slot of its own list that holds it.
struct GroupCheckCounters {
    unsigned long long calls;        // grouping launches checked
    unsigned long long words;        // 32-bit words checked
    unsigned long long bad_words;    // words that fail a check
    unsigned long long bad_calls;    // launches with at least one failing word
    unsigned long long order_words;  // information: list words that differ only by the order inside an expert
    uint32_t           first_field;  // first failing launch: field | form << 3, word index, M
    uint32_t           first_index;
    uint32_t           first_m;
    uint32_t           pad;
};
__device__ GroupCheckCounters g_group_check;

enum : uint32_t {
    GROUP_FIELD_COUNTS = 0u, GROUP_FIELD_FC1_TILES, GROUP_FIELD_DOWN_TILES, GROUP_FIELD_SBS,
    GROUP_FIELD_SORTED_TOK, GROUP_FIELD_SORTED_GATE, GROUP_FIELD_PAIR_LOC, GROUP_FIELD_N
};
static constexpr uint32_t GROUP_FIELD_META_N = GROUP_FIELD_SORTED_TOK;  // fields compared byte for byte

struct GroupCheckArgs {
    const uint32_t* a[GROUP_FIELD_N];  // single-CTA outputs
    const uint32_t* b[GROUP_FIELD_N];  // multi-CTA outputs
    const MoeV7Tile* ref_tiles_dn;     // slot -> expert, and the number of listed pairs
    const uint32_t*  topk_ids;
    const uint32_t*  topk_gate_bits;
    uint32_t*        mark;             // [65536] claim bits, zero before the launch
    uint32_t*        launch;           // [3] this launch: failing words, first failure, order-only words
    uint32_t         total_pairs;
    uint32_t         M;
};

static constexpr uint32_t GROUP_CHECK_CTAS    = 32u;
static constexpr uint32_t GROUP_CHECK_THREADS = 256u;

// Expert of list slot s: the Down tile whose rows contain it (tiles are in slot order).
__device__ __forceinline__ uint32_t group_slot_expert(const MoeV7Tile* t, uint32_t n, uint32_t s) {
    uint32_t lo = 0u, hi = n;
    while (hi - lo > 1u) {
        const uint32_t mid = (lo + hi) >> 1u;
        if (t[mid].start_off <= s) lo = mid; else hi = mid;
    }
    return t[lo].expert_id;
}

__device__ __forceinline__ uint32_t group_check_n_pairs(const GroupCheckArgs& g) {
    const uint32_t n_dn = g.a[GROUP_FIELD_COUNTS][1];
    return (n_dn > 0u) ? (g.ref_tiles_dn[n_dn - 1u].start_off + g.ref_tiles_dn[n_dn - 1u].nr) : 0u;
}

__global__ __launch_bounds__(GROUP_CHECK_THREADS)
void moe_v7_group_check_kernel(GroupCheckArgs g)
{
    const uint32_t gtid   = blockIdx.x * GROUP_CHECK_THREADS + threadIdx.x;
    const uint32_t stride = gridDim.x * GROUP_CHECK_THREADS;
    const uint32_t* cnt   = g.a[GROUP_FIELD_COUNTS];
    const uint32_t n_dn   = cnt[1];
    const uint32_t n_pairs = group_check_n_pairs(g);
    uint32_t bad = 0u, first = 0xFFFFFFFFu, order = 0u;
    auto fail = [&](uint32_t code, uint32_t i) {
        bad++;
        first = min(first, (code << 24u) | min(i, 0xFFFFFFu));
    };

    uint32_t n[GROUP_FIELD_META_N];
    n[GROUP_FIELD_COUNTS]     = 3u;
    n[GROUP_FIELD_FC1_TILES]  = cnt[0] * 4u;
    n[GROUP_FIELD_DOWN_TILES] = n_dn * 4u;
    n[GROUP_FIELD_SBS]        = (g.a[GROUP_FIELD_SBS] != nullptr) ? cnt[2] * 6u : 0u;
#pragma unroll
    for (uint32_t f = 0u; f < GROUP_FIELD_META_N; f++) {
        for (uint32_t i = gtid; i < n[f]; i += stride) {
            if (g.a[f][i] != g.b[f][i]) fail(f, i);
        }
    }

#pragma unroll
    for (uint32_t form = 0u; form < 2u; form++) {
        const uint32_t* tok  = form ? g.b[GROUP_FIELD_SORTED_TOK] : g.a[GROUP_FIELD_SORTED_TOK];
        const uint32_t* gate = form ? g.b[GROUP_FIELD_SORTED_GATE] : g.a[GROUP_FIELD_SORTED_GATE];
        const uint32_t* loc  = form ? g.b[GROUP_FIELD_PAIR_LOC] : g.a[GROUP_FIELD_PAIR_LOC];
        const uint32_t claim = 1u << form;
        for (uint32_t s = gtid; s < n_pairs; s += stride) {
            const uint32_t e = group_slot_expert(g.ref_tiles_dn, n_dn, s);
            const uint32_t r = tok[s];
            bool found = false;
            for (uint32_t k = 0u; k < KIMI_TOP_K && r < g.M && !found; k++) {
                const uint32_t p = r * KIMI_TOP_K + k;
                if (g.topk_ids[p] == e && g.topk_gate_bits[p] == gate[s]) {
                    found = (atomicOr(&g.mark[p], claim) & claim) == 0u;
                }
            }
            if (!found) fail(GROUP_FIELD_SORTED_TOK | (form << 3u), s);
            if (form == 0u && (g.a[GROUP_FIELD_SORTED_TOK][s] != g.b[GROUP_FIELD_SORTED_TOK][s] ||
                               g.a[GROUP_FIELD_SORTED_GATE][s] != g.b[GROUP_FIELD_SORTED_GATE][s])) {
                order++;
            }
        }
        if (loc == nullptr) continue;
        const uint32_t slot_claim = 4u << form;
        for (uint32_t p = gtid; p < g.total_pairs; p += stride) {
            const uint32_t e = g.topk_ids[p];
            const uint32_t v = loc[p];
            bool ok;
            if (e >= KIMI_EXPERTS) {
                ok = (v == 0xFFFFFFFFu);
            } else {
                ok = v < n_pairs && tok[v] == p / KIMI_TOP_K && gate[v] == g.topk_gate_bits[p] &&
                     group_slot_expert(g.ref_tiles_dn, n_dn, v) == e &&
                     (atomicOr(&g.mark[v], slot_claim) & slot_claim) == 0u;
            }
            if (!ok) fail(GROUP_FIELD_PAIR_LOC | (form << 3u), p);
        }
    }

    if (gtid == 0u) {
        const uint32_t words = 3u + n[GROUP_FIELD_FC1_TILES] + n[GROUP_FIELD_DOWN_TILES] + n[GROUP_FIELD_SBS] +
                               4u * n_pairs + ((g.a[GROUP_FIELD_PAIR_LOC] != nullptr) ? 2u * g.total_pairs : 0u);
        atomicAdd(&g_group_check.words, (unsigned long long)words);
    }
    if (bad != 0u) {
        atomicAdd(&g.launch[0], bad);
        atomicMin(&g.launch[1], first);
    }
    if (order != 0u) atomicAdd(&g.launch[2], order);
}

// Folds one launch's results into the cumulative counters.
__global__ void moe_v7_group_check_fold_kernel(const uint32_t* __restrict__ launch, uint32_t M)
{
    atomicAdd(&g_group_check.calls, 1ull);
    atomicAdd(&g_group_check.order_words, (unsigned long long)launch[2]);
    if (launch[0] == 0u) return;
    atomicAdd(&g_group_check.bad_words, (unsigned long long)launch[0]);
    if (atomicAdd(&g_group_check.bad_calls, 1ull) == 0ull) {
        g_group_check.first_field = launch[1] >> 24u;
        g_group_check.first_index = launch[1] & 0xFFFFFFu;
        g_group_check.first_m     = M;
    }
}
#endif  // KIMI_PREFILL_GROUP_PARALLEL_CHECK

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

// Stage 1C (compact layout): the layer was verified bitwise when it was compacted (kimi_moe_compact_scales.h),
// so the meta is read from its sign tail. Produces exactly what moe_v7_init_sign_meta_kernel +
// moe_v7_extract_verify_signs_kernel write for a passing full layer: the checked sides' masks (unchecked sides
// zero), sign_*_ok = check_*, and max_abs_in_scale = max |gate_su / up_su block value| when check_in.
// Canonical zero blocks (as validate_compact_layer): if every block value on one side of block b has zero
// magnitude, the full verifier has no reference expert and requires a zero relative sign pattern, so a nonzero
// mask word there clears that side's sign_*_ok (fail closed to the exact fallback) like the full verifier would
// on the expanded layer.
__global__ __launch_bounds__(256, 1)
void moe_v7_compact_sign_meta_kernel(
    const uint8_t* __restrict__ moe_blobs,
    MoeV7SignMeta* __restrict__ meta,
    uint32_t check_in,
    uint32_t check_out)
{
    namespace cs = kimi::moe_cs;
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t* tail = reinterpret_cast<const uint32_t*>(moe_blobs + cs::kSignTailOff);
    float m = 0.0f;
    uint32_t nz_in = 0u, nz_out = 0u;  // bit b: some block value on that side of block b is nonzero
    for (uint32_t e = tid; e < KIMI_EXPERTS; e += 256u) {
        const uint16_t* rec = reinterpret_cast<const uint16_t*>(moe_blobs + uint64_t(e) * cs::kCompactStride + OFF_SCALES_F16);
        for (uint32_t b = 0u; b < cs::kBlocks; b++) {
            const uint32_t g = rec[cs::kMagGateUp + 2u * b] & 0x7FFFu;
            const uint32_t u = rec[cs::kMagGateUp + 2u * b + 1u] & 0x7FFFu;
            const uint32_t d = rec[cs::kMagDown + b] & 0x7FFFu;
            m = fmaxf(m, __half2float(__ushort_as_half(static_cast<unsigned short>(g))));
            m = fmaxf(m, __half2float(__ushort_as_half(static_cast<unsigned short>(u))));
            nz_in  |= ((g | u) != 0u ? 1u : 0u) << b;
            nz_out |= (d != 0u ? 1u : 0u) << b;
        }
    }
    m      = kimi::warp_max_f32(m);
    nz_in  = __reduce_or_sync(0xFFFFFFFFu, nz_in);
    nz_out = __reduce_or_sync(0xFFFFFFFFu, nz_out);
    __shared__ float    sm_max[8];
    __shared__ uint32_t sm_nz[2][8];
    if (lane == 0u) {
        sm_max[tid >> 5u]   = m;
        sm_nz[0][tid >> 5u] = nz_in;
        sm_nz[1][tid >> 5u] = nz_out;
    }
    __syncthreads();
    bool bad_in = false, bad_out = false;
    if (tid < cs::kMaskWords) {
        uint32_t all_in = 0u, all_out = 0u;
        for (uint32_t w = 0u; w < 8u; w++) { all_in |= sm_nz[0][w]; all_out |= sm_nz[1][w]; }
        const uint32_t wi = tail[tid];
        const uint32_t wo = tail[cs::kMaskWords + tid];
        const uint32_t b  = tid >> 2u;  // 4 mask words per 128-column block
        bad_in  = check_in  != 0u && ((all_in  >> b) & 1u) == 0u && wi != 0u;
        bad_out = check_out != 0u && ((all_out >> b) & 1u) == 0u && wo != 0u;
        meta->sign_in_mask[tid]  = check_in  ? wi : 0u;
        meta->sign_out_mask[tid] = check_out ? wo : 0u;
    }
    const int any_bad_in  = __syncthreads_or(bad_in ? 1 : 0);
    const int any_bad_out = __syncthreads_or(bad_out ? 1 : 0);
    if (tid == 0u) {
        float mm = 0.0f;
        for (uint32_t w = 0u; w < 8u; w++) mm = fmaxf(mm, sm_max[w]);
        meta->sign_in_ok       = any_bad_in  ? 0u : check_in;
        meta->sign_out_ok      = any_bad_out ? 0u : check_out;
        meta->max_abs_in_scale = check_in ? mm : 0.0f;
        meta->_pad             = 0u;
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
    uint32_t M
#if KIMI_PREFILL_SUPERCHUNK
    , bool sliced = false
#endif
    )
{
#if KIMI_PREFILL_SUPERCHUNK
    // Each CTA covers eight (row, kb) warps. 4096 * 28 is divisible by eight.
    const uint32_t slice_bit = sliced ? 1u << (blockIdx.x * 8u / (MOE_V7_MAX_M * 28u)) : 1u;
    // A wide warp still transforms all its lanes if another warp has already cleared its bit.
    if (!sliced && meta->sign_in_ok == 0u) return;
#else
    if (meta->sign_in_ok == 0u) return;
#endif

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
#if KIMI_PREFILL_SUPERCHUNK
            atomicAnd(&meta->sign_in_ok, ~slice_bit);
#else
            atomicExch(&meta->sign_in_ok, 0u);
#endif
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

// Signed per-column scale loads shared by both expert layouts. COMPACT rebuilds the full-layout F16 bits from
// the block value and the layer sign tail (kimi_moe_layout.cuh), so every consumer sees identical operands.
template <bool COMPACT>
__device__ __forceinline__ uint2 pf_load_su4(const uint8_t* moe_blobs, const __half* sc_p, const __half* su_p,
                                             uint32_t is_up, uint32_t col) {
    if constexpr (COMPACT) {
        return kimi::moe_cs_scale4(moe_blobs, sc_p, is_up ? kimi::MOE_CS_UP_SU : kimi::MOE_CS_GATE_SU, col);
    } else {
        return *reinterpret_cast<const uint2*>(su_p + col);
    }
}

template <bool COMPACT>
__device__ __forceinline__ uint16_t pf_load_su_b0(const __half* sc_p, const __half* su_p, uint32_t is_up, uint32_t kb) {
    if constexpr (COMPACT) {
        return kimi::moe_cs_block_bits(sc_p, is_up ? kimi::MOE_CS_UP_SU : kimi::MOE_CS_GATE_SU, kb);
    } else {
        return *reinterpret_cast<const uint16_t*>(su_p + (kb << 7u));
    }
}

template <bool COMPACT>
__device__ __forceinline__ uint2 pf_load_down_sv4(const uint8_t* moe_blobs, const uint8_t* blob, uint32_t col) {
    const __half* sc = reinterpret_cast<const __half*>(blob + OFF_SCALES_F16);
    if constexpr (COMPACT) {
        return kimi::moe_cs_scale4(moe_blobs, sc, kimi::MOE_CS_DOWN_SV, col);
    } else {
        return *reinterpret_cast<const uint2*>(sc + SC_DOWN_SV + col);
    }
}

template <bool COMPACT>
__device__ __forceinline__ __half pf_load_down_sv_b0(const uint8_t* blob, const __half* dsv_p, uint32_t ob) {
    if constexpr (COMPACT) {
        return __ushort_as_half(kimi::moe_cs_block_bits(reinterpret_cast<const __half*>(blob + OFF_SCALES_F16),
                                                        kimi::MOE_CS_DOWN_SV, ob));
    } else {
        return dsv_p[ob << 7u];
    }
}

template <bool COMPACT>
__device__ __forceinline__ void pf_load_fc1_scales(
    const __half* sc_p, uint32_t c_idx, uint32_t lane,
    float gs[4], float us[4], float ds[4])
{
    using LY = kimi::MoeBlobLayout<COMPACT>;
    uint32_t base = (c_idx << 7u) + (lane << 2u);
    uint2 gsv2 = *reinterpret_cast<const uint2*>(sc_p + LY::GATE_SV + base);
    uint2 usv2 = *reinterpret_cast<const uint2*>(sc_p + LY::UP_SV   + base);
    uint2 dsu2 = *reinterpret_cast<const uint2*>(sc_p + LY::DOWN_SU + base);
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
template <bool COMPACT>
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

        const uint8_t* blob    = moe_blobs + uint64_t(eid) * kimi::MoeBlobLayout<COMPACT>::STRIDE;
        const __half*  sc_p    = reinterpret_cast<const __half*>(blob + OFF_SCALES_F16);
        const uint8_t* wc_base = blob + (is_up ? OFF_UP_CODES : OFF_GATE_CODES);
        const __half*  su_p    = kimi::moe_full_scale_ptr<COMPACT>(sc_p, is_up ? SC_UP_SU : SC_GATE_SU);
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
            uint2 su2 = pf_load_su4<COMPACT>(moe_blobs, sc_p, su_p, is_up, col);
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
            pf_load_fc1_scales<COMPACT>(sc_p, c_idx, lane, gs, us, ds);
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
#if KIMI_PREFILL_TILE_REUSE
            uint4    s[2][80u * 16u];    // 40,960 B b[cur] * alpha, Gate in s[cur] and Up in s[cur ^ 1], same layout
#endif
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
#if KIMI_PREFILL_TILE_REUSE
static_assert(sizeof(MoeFc1PreWhtBm80Smem) == 94544u,  "MoeFc1PreWhtBm80Smem must be 94,544 B (with the scaled tiles)");
#else
static_assert(sizeof(MoeFc1PreWhtBm80Smem) == 53584u,  "MoeFc1PreWhtBm80Smem must be 53,584 B");
#endif
static_assert(sizeof(MoeFc1PreWhtBm80Smem) <= 101376u, "MoeFc1PreWhtBm80Smem must fit <= 101,376 B SM121a opt-in SMEM");

// Stage 2B: Wave-3 512-Thread 4xC BM=40 Shared-X Fused FC1 (0 B spills, 128 regs)
// Double-buffers shared x_latent across Gate & Up via cp.async16 (1x x_latent + 1x wht128 per expert tile)
// and executes a single-pass bank-conflict-free (stride=132) 5-subtile epilogue.
template <bool COMPACT>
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

        const uint8_t* blob    = moe_blobs + uint64_t(eid) * kimi::MoeBlobLayout<COMPACT>::STRIDE;
        const __half*  sc_p    = reinterpret_cast<const __half*>(blob + OFF_SCALES_F16);
        const uint8_t* wc_base = blob + (is_up ? OFF_UP_CODES : OFF_GATE_CODES);
        const __half*  su_p    = kimi::moe_full_scale_ptr<COMPACT>(sc_p, is_up ? SC_UP_SU : SC_GATE_SU);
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
            uint2 su2 = pf_load_su4<COMPACT>(moe_blobs, sc_p, su_p, is_up, col);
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
            pf_load_fc1_scales<COMPACT>(sc_p, c_idx, lane, gs, us, ds);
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

// Stage 2C: Wave-3 512-Thread 2xC BM=80 Shared-X Fused FC1 (0 B spills, 127 regs; fallback for unverified input signs)
template <bool COMPACT>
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

        const uint8_t* blob    = moe_blobs + uint64_t(eid) * kimi::MoeBlobLayout<COMPACT>::STRIDE;
        const __half*  sc_p    = reinterpret_cast<const __half*>(blob + OFF_SCALES_F16);
        const uint8_t* wc_base = blob + (is_up ? OFF_UP_CODES : OFF_GATE_CODES);
        const __half*  su_p    = kimi::moe_full_scale_ptr<COMPACT>(sc_p, is_up ? SC_UP_SU : SC_GATE_SU);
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
                uint2 su2 = pf_load_su4<COMPACT>(moe_blobs, sc_p, su_p, is_up, col);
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
                pf_load_fc1_scales<COMPACT>(sc_p, c_idx, lane, gs, us, ds);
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

// Stage 2D: 512-Thread 2xC BM=80 Pre-WHT ldmatrix FC1 (53,584 B SMEM)
// Reads pre-WHT'd FP16 activations via cp.async16 into ONE XOR-swizzled sm.k.b[2][80][128] shared by Gate & Up.
// Per-kb scalar alpha = gate_su/up_su[kb*128+0] scales the loaded B fragments or the FP32 block partial.
#if KIMI_PREFILL_ALPHA_ON_WEIGHTS
template <bool COMPACT, bool SCALE_BLOCK = false>
#else
template <bool COMPACT>
#endif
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

        const uint8_t* blob    = moe_blobs + uint64_t(eid) * kimi::MoeBlobLayout<COMPACT>::STRIDE;
        const __half*  sc_p    = reinterpret_cast<const __half*>(blob + OFF_SCALES_F16);
        const uint8_t* wc_base = blob + (is_up ? OFF_UP_CODES : OFF_GATE_CODES);
        const __half*  su_p    = kimi::moe_full_scale_ptr<COMPACT>(sc_p, is_up ? SC_UP_SU : SC_GATE_SU);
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

                const uint16_t a_bits   = pf_load_su_b0<COMPACT>(sc_p, su_p, is_up, kb);
                const uint32_t alpha_h2 = (uint32_t(a_bits) << 16u) | uint32_t(a_bits);

#if KIMI_PREFILL_TILE_REUSE
                // Full layout: this half's rows [0, ati * 8) of b[cur] times alpha into s[is_up ^ cur], once per kb,
                // element by element with the mul.rn.f16x2 of the per-fragment path. Gate and Up swap the two
                // buffers every kb, so the tile address changes with kb like b[cur] (an invariant address lets the
                // compiler keep every ldmatrix address live across the loop, which spills). s[is_up ^ cur] was last
                // read by the other half in kb - 1, before the CTA barrier that ended it. The compact layout keeps
                // the per-fragment scaling: its instantiation spills with the scaled tile.
                if constexpr (!COMPACT) {
                    const uint2* src = reinterpret_cast<const uint2*>(sm.k.b[cur]);
                    uint2* dst = reinterpret_cast<uint2*>(sm.k.s[is_up ^ cur]);
#pragma unroll 1
                    for (uint32_t i = l_in; i < 2u * pad_u4; i += 256u) {
                        uint2 v = src[i];
                        v.x = mul_f16x2(v.x, alpha_h2);
                        v.y = mul_f16x2(v.y, alpha_h2);
                        dst[i] = v;
                    }
                    half_cta_sync(is_up);
                }
#endif
                if (l_in < 192u) rw = ld_wc(wc1 + uint64_t(kb) * 3072u + uint64_t(l_in) * 16u);
#if KIMI_PREFILL_ALPHA_ON_WEIGHTS
                pf_mma_k1p5_prewht_dispatch<SCALE_BLOCK>(ati, sm.k.w[0][is_up], sm.k.b[cur], alpha_h2, j, lane, wm, acc0);
#else
#if KIMI_PREFILL_TILE_REUSE
                if constexpr (!COMPACT) {
                    pf_mma_k1p5_prewht_dispatch<10u, false>(ati, sm.k.w[0][is_up], sm.k.s[is_up ^ cur], alpha_h2, j,
                                                            lane, wm, acc0);
                } else {
                    pf_mma_k1p5_prewht_dispatch<10u>(ati, sm.k.w[0][is_up], sm.k.b[cur], alpha_h2, j, lane, wm, acc0);
                }
#else
                pf_mma_k1p5_prewht_dispatch<10u>(ati, sm.k.w[0][is_up], sm.k.b[cur], alpha_h2, j, lane, wm, acc0);
#endif
#endif
                if (l_in < 192u) reinterpret_cast<uint4*>(sm.k.w[1][is_up])[l_in] = rw;
                half_cta_sync(is_up);

                if (kb + 1u < 28u && l_in < 192u) {
                    rw = ld_wc(wc0 + uint64_t(kb + 1u) * 3072u + uint64_t(l_in) * 16u);
                }
#if KIMI_PREFILL_ALPHA_ON_WEIGHTS
                pf_mma_k1p5_prewht_dispatch<SCALE_BLOCK>(ati, sm.k.w[1][is_up], sm.k.b[cur], alpha_h2, j, lane, wm, acc1);
#else
#if KIMI_PREFILL_TILE_REUSE
                if constexpr (!COMPACT) {
                    pf_mma_k1p5_prewht_dispatch<10u, false>(ati, sm.k.w[1][is_up], sm.k.s[is_up ^ cur], alpha_h2, j,
                                                            lane, wm, acc1);
                } else {
                    pf_mma_k1p5_prewht_dispatch<10u>(ati, sm.k.w[1][is_up], sm.k.b[cur], alpha_h2, j, lane, wm, acc1);
                }
#else
                pf_mma_k1p5_prewht_dispatch<10u>(ati, sm.k.w[1][is_up], sm.k.b[cur], alpha_h2, j, lane, wm, acc1);
#endif
#endif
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
                pf_load_fc1_scales<COMPACT>(sc_p, c_idx, lane, gs, us, ds);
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

#if KIMI_TURBO_PREFILL_FP8
// ============================================================================
// --turbo routed-MoE FC1 on E4M3 tensor cores (KIMI_TURBO_PREFILL_FP8 = 1, lossy)
// ============================================================================
// Activations: the pre-WHT FP16 rows x_wht that the exact kernel reads, quantised once per row to MXFP8 with the
// dense layers' activation rule (act_scale_ue8m0 / quant_e4m3_byte, one UE8M0 scale per 32 columns). The scales are a
// function of the row alone, independent of the expert and of the other rows. Weights: the decoded Trellis integer n
// times the per-(expert, Gate/Up, kb) scalar alpha the exact kernel applies to the activations, rounded once to E4M3
// under a UE8M0 scale that keeps 510 * |alpha| <= 448. Products accumulate in FP32 and feed the exact epilogue, so
// Down, its clip and both chunk-wide fallbacks are those of the exact path, and no row depends on another row.

// Byte offset of column c of a 128-column block in the FP8 operand order. Tile u = c / 16 keeps the m16n8k16 FP16
// A-fragment K order of lane t, {2t, 2t+1, 2t+8, 2t+9}, so one 32-bit load per (lane, tile) pairs with the lane's
// four decoded weights. Tiles 2p and 2p + 1 hold columns 32p..32p+31, one MX scale block; both operands use the same
// order, so every dot product is unchanged.
__host__ __device__ constexpr uint32_t pf_fp8_perm_off(uint32_t c) {
    return ((c >> 4u) << 4u) + (((c & 7u) >> 1u) << 2u) + (((c & 15u) >> 3u) << 1u) + (c & 1u);
}

// x_wht [M, 3584] FP16 -> E4M3 [M, 3584] in pf_fp8_perm_off order + UE8M0 [M, 112]. One warp per (row, kb).
__global__ __launch_bounds__(256)
void moe_v7_quant_xwht_e4m3_kernel(
    const __half* __restrict__ x_wht,
    const MoeV7SignMeta* __restrict__ meta,
    uint8_t* __restrict__ xq,
    uint8_t* __restrict__ xs,
    uint32_t M)
{
    __shared__ uint32_t sm_row[8][32];
    if (meta->sign_in_ok == 0u) return;
    const uint32_t wid  = (blockIdx.x * 256u + threadIdx.x) >> 5u;
    const uint32_t wl   = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    if (wid >= M * 28u) return;
    const uint32_t tok = wid / 28u;
    const uint32_t kb  = wid - tok * 28u;

    const uint64_t src = uint64_t(tok) * KIMI_ROUTED_HIDDEN + (kb << 7u) + (lane << 2u);
    const uint2 hv = *reinterpret_cast<const uint2*>(x_wht + src);
    const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&hv.x));
    const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&hv.y));
    const float v[4] = {f01.x, f01.y, f23.x, f23.y};
    float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));  // lanes 8b..8b+7 cover one 32-column block
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
    const uint32_t e = kimi::act_scale_ue8m0(amax);
    uint8_t* row = reinterpret_cast<uint8_t*>(sm_row[wl]);
#pragma unroll
    for (uint32_t i = 0u; i < 4u; i++) row[pf_fp8_perm_off((lane << 2u) + i)] = kimi::quant_e4m3_byte(v[i], e);
    __syncwarp();
    reinterpret_cast<uint32_t*>(xq + uint64_t(tok) * KIMI_ROUTED_HIDDEN + (kb << 7u))[lane] = sm_row[wl][lane];
    if ((lane & 7u) == 0u) xs[uint64_t(tok) * 112u + (kb << 2u) + (lane >> 3u)] = static_cast<uint8_t>(e);
}

// Weight scale of one (expert, Gate/Up, kb): |n| <= 510, so 2^ea with 510 * |alpha| * 2^-ea <= 448 keeps every
// E4M3(n * alpha * 2^-ea) finite; n * alpha * 2^-ea is exact in FP32 and rounds once. sfa = 127 + ea (UE8M0).
__device__ __forceinline__ void pf_fp8_weight_scale(uint16_t a_bits, float& wsf, uint32_t& sfa) {
    const float alpha = __half2float(__ushort_as_half(a_bits));
    const float m = 510.0f * fabsf(alpha) * (1.0f / 448.0f);
    int ea = 0;
    if (m > 0.0f && isfinite(m)) {
        const uint32_t b = __float_as_uint(m);
        ea = int((b >> 23u) & 0xFFu) - 127 + (((b & 0x7FFFFFu) != 0u) ? 1 : 0);
    }
    ea  = max(-126, min(126, ea));
    sfa = uint32_t(127 + ea);
    wsf = alpha * __uint_as_float(uint32_t(127 - ea) << 23u);
}

__device__ __forceinline__ uint32_t pf_cvt_e4m3x2(float lo, float hi) {
    uint16_t p;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(p) : "f"(hi), "f"(lo));
    return uint32_t(p);
}

// One lane's four decoded weights of one row: h01 = K {2t, 2t+1}, h89 = K {2t+8, 2t+9} (exact FP16 integers).
__device__ __forceinline__ uint32_t pf_e4m3x4(uint32_t h01, uint32_t h89, float wsf) {
    const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&h01));
    const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&h89));
    return pf_cvt_e4m3x2(a.x * wsf, a.y * wsf) | (pf_cvt_e4m3x2(b.x * wsf, b.y * wsf) << 16u);
}

// A = weights (16 output columns of warp j), B = activations (8 rows per m16n8k32), one scale pair per 32 K.
template <uint32_t NT, uint32_t CAP>
__device__ __forceinline__ void pf_mma_fp8_sub(
    const uint32_t* wtiles, const uint8_t* sm_b, const uint32_t* sm_xs, float wsf, uint32_t sfa,
    uint32_t j, uint32_t lane, const kimi::WordMap& wm, float acc[CAP][4])
{
    const uint32_t g = lane >> 2u;
    const uint32_t t = lane & 3u;
#pragma unroll
    for (uint32_t p = 0u; p < 4u; p++) {
        // Rows g / g + 8 of tile 2p -> w0 / w1, of tile 2p + 1 -> w2 / w3.
        uint32_t f[4];
        pf_decode_tile_k1p5(wtiles + ((2u * p) * 8u + j) * 12u, wm, f);
        const uint32_t w0 = pf_e4m3x4(f[0], f[2], wsf), w1 = pf_e4m3x4(f[1], f[3], wsf);
        pf_decode_tile_k1p5(wtiles + ((2u * p + 1u) * 8u + j) * 12u, wm, f);
        const uint32_t w2 = pf_e4m3x4(f[0], f[2], wsf), w3 = pf_e4m3x4(f[1], f[3], wsf);
        const uint32_t o0 = (((2u * p) ^ g) << 4u) + (t << 2u);
        const uint32_t o1 = (((2u * p + 1u) ^ g) << 4u) + (t << 2u);
#pragma unroll
        for (uint32_t ti = 0u; ti < NT; ti++) {
            const uint8_t* row = sm_b + ((ti << 3u) + g) * 128u;
            const uint32_t b0  = *reinterpret_cast<const uint32_t*>(row + o0);
            const uint32_t b1  = *reinterpret_cast<const uint32_t*>(row + o1);
            const uint32_t sfb = (sm_xs[(ti << 3u) + g] >> (p << 3u)) & 0xFFu;
            kimi::mma_mxfp8_m16n8k32(acc[ti], w0, w1, w2, w3, b0, b1, sfa, sfb);
        }
    }
}

template <uint32_t CAP>
__device__ __forceinline__ void pf_mma_fp8_dispatch(
    uint32_t ati, const uint32_t* wtiles, const uint8_t* sm_b, const uint32_t* sm_xs, float wsf, uint32_t sfa,
    uint32_t j, uint32_t lane, const kimi::WordMap& wm, float acc[CAP][4])
{
    switch (ati) {
        case 1u: pf_mma_fp8_sub<1u, CAP>(wtiles, sm_b, sm_xs, wsf, sfa, j, lane, wm, acc); break;
        case 2u: pf_mma_fp8_sub<2u, CAP>(wtiles, sm_b, sm_xs, wsf, sfa, j, lane, wm, acc); break;
        case 3u: pf_mma_fp8_sub<3u, CAP>(wtiles, sm_b, sm_xs, wsf, sfa, j, lane, wm, acc); break;
        case 4u: pf_mma_fp8_sub<4u, CAP>(wtiles, sm_b, sm_xs, wsf, sfa, j, lane, wm, acc); break;
        case 5u: pf_mma_fp8_sub<5u, CAP>(wtiles, sm_b, sm_xs, wsf, sfa, j, lane, wm, acc); break;
        case 6u: pf_mma_fp8_sub<6u, CAP>(wtiles, sm_b, sm_xs, wsf, sfa, j, lane, wm, acc); break;
        case 7u: pf_mma_fp8_sub<7u, CAP>(wtiles, sm_b, sm_xs, wsf, sfa, j, lane, wm, acc); break;
        case 8u: pf_mma_fp8_sub<8u, CAP>(wtiles, sm_b, sm_xs, wsf, sfa, j, lane, wm, acc); break;
        case 9u: pf_mma_fp8_sub<9u, CAP>(wtiles, sm_b, sm_xs, wsf, sfa, j, lane, wm, acc); break;
        default: pf_mma_fp8_sub<10u, CAP>(wtiles, sm_b, sm_xs, wsf, sfa, j, lane, wm, acc); break;
    }
}

struct alignas(16) MoeFc1Fp8Bm80Smem {
    union {
        struct {
            uint4    b[2][80u * 8u];     // 20,480 B E4M3 rows (pf_fp8_perm_off order), 16 B chunk c at c ^ (row & 7)
            uint32_t xs[2][80u];         //    640 B UE8M0 of the kb's four 32-column blocks per row
            uint32_t w[2][2][768];       // 12,288 B -> Total k = 33,408 B
        } k;
        struct {
            float    og[5u * 8u * 132u]; // 21,120 B
            float    ou[5u * 8u * 132u]; // 21,120 B
            uint32_t ep[5u * 512u];      // 10,240 B -> Total e = 52,480 B
        } e;
    };
    uint32_t toks[80u];                  //    320 B
    uint32_t work;                       //      4 B
};
static_assert(sizeof(MoeFc1Fp8Bm80Smem) <= 101376u, "MoeFc1Fp8Bm80Smem must fit <= 101,376 B SM121a opt-in SMEM");

// Tile schedule, weight pipeline and epilogue of moe_v7_fc1_2xc_prewht_bm80_kernel; only the MMA operands differ.
template <bool COMPACT>
__global__ __launch_bounds__(512, 1)
void moe_v7_fc1_2xc_fp8_bm80_kernel(
    const uint8_t* __restrict__ xq,
    const uint8_t* __restrict__ xsg,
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
    MoeFc1Fp8Bm80Smem& sm = *reinterpret_cast<MoeFc1Fp8Bm80Smem*>(smem_raw);

    const uint32_t tid   = threadIdx.x;
    const uint32_t warp  = tid >> 5u;
    const uint32_t lane  = tid & 31u;
    const uint32_t is_up = warp >> 3u;
    const uint32_t j     = warp & 7u;
    const uint32_t l_in  = tid & 255u;

    const uint64_t pol      = kimi::l2_evict_first_policy();
    const kimi::WordMap wm  = kimi::map_word_pair<3u>(lane);
    const uint32_t tot_work = d_counts[0];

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
        const uint32_t pad_rows = ati << 3u;
        if (tid < nr) sm.toks[tid] = sorted_tok[td.start_off + tid];
        __syncthreads();

        const uint8_t* blob    = moe_blobs + uint64_t(eid) * kimi::MoeBlobLayout<COMPACT>::STRIDE;
        const __half*  sc_p    = reinterpret_cast<const __half*>(blob + OFF_SCALES_F16);
        const uint8_t* wc_base = blob + (is_up ? OFF_UP_CODES : OFF_GATE_CODES);
        const __half*  su_p    = kimi::moe_full_scale_ptr<COMPACT>(sc_p, is_up ? SC_UP_SU : SC_GATE_SU);
        auto ld_wc = [&](const uint8_t* ptr) -> uint4 {
            return keep_l2 ? kimi::ld_stream_v4(ptr) : kimi::ld_evict_v4(ptr, pol);
        };

        const uint32_t n_u4   = nr << 3u;
        const uint32_t pad_u4 = pad_rows << 3u;
        auto cp_b = [&](uint32_t st, uint32_t kb) {
            uint4* dst = sm.k.b[st];
            for (uint32_t i = tid; i < n_u4; i += 512u) {
                const uint32_t r = i >> 3u;
                const uint32_t c = i & 7u;
                kimi::cp_async16(dst + (r << 3u) + (c ^ (r & 7u)),
                                 xq + uint64_t(sm.toks[r]) * KIMI_ROUTED_HIDDEN + (kb << 7u) + (c << 4u));
            }
            if (tid + n_u4 < pad_u4) {
                const uint32_t i = tid + n_u4;
                const uint32_t r = i >> 3u;
                const uint32_t c = i & 7u;
                dst[(r << 3u) + (c ^ (r & 7u))] = make_uint4(0u, 0u, 0u, 0u);
            }
            kimi::cp_async_commit();
        };
        // Padding rows (nr..pad_rows) carry zero activations under scale 2^0.
        auto ld_xs = [&](uint32_t kb) -> uint32_t {
            return (tid < nr) ? *reinterpret_cast<const uint32_t*>(xsg + uint64_t(sm.toks[tid]) * 112u + (kb << 2u))
                              : 0x7F7F7F7Fu;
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
            if (tid < pad_rows) sm.k.xs[0][tid] = ld_xs(0u);
            uint4 rw{};
            if (l_in < 192u) rw = ld_wc(wc0 + uint64_t(l_in) * 16u);
            kimi::cp_async_wait<0>();
            if (l_in < 192u) reinterpret_cast<uint4*>(sm.k.w[0][is_up])[l_in] = rw;
            __syncthreads();

            for (uint32_t kb = 0u; kb < 28u; kb++) {
                const uint32_t cur = kb & 1u, nxt = cur ^ 1u;
                uint32_t xs_nxt = 0x7F7F7F7Fu;
                if (kb + 1u < 28u) {
                    cp_b(nxt, kb + 1u);
                    if (tid < pad_rows) xs_nxt = ld_xs(kb + 1u);
                }

                float wsf = 1.0f;
                uint32_t sfa = 127u;
                pf_fp8_weight_scale(pf_load_su_b0<COMPACT>(sc_p, su_p, is_up, kb), wsf, sfa);
                const uint8_t* b_cur = reinterpret_cast<const uint8_t*>(sm.k.b[cur]);

                if (l_in < 192u) rw = ld_wc(wc1 + uint64_t(kb) * 3072u + uint64_t(l_in) * 16u);
                pf_mma_fp8_dispatch<10u>(ati, sm.k.w[0][is_up], b_cur, sm.k.xs[cur], wsf, sfa, j, lane, wm, acc0);
                if (l_in < 192u) reinterpret_cast<uint4*>(sm.k.w[1][is_up])[l_in] = rw;
                half_cta_sync(is_up);

                if (kb + 1u < 28u && l_in < 192u) {
                    rw = ld_wc(wc0 + uint64_t(kb + 1u) * 3072u + uint64_t(l_in) * 16u);
                }
                pf_mma_fp8_dispatch<10u>(ati, sm.k.w[1][is_up], b_cur, sm.k.xs[cur], wsf, sfa, j, lane, wm, acc1);
                if (kb + 1u < 28u) {
                    if (l_in < 192u) reinterpret_cast<uint4*>(sm.k.w[0][is_up])[l_in] = rw;
                    if (tid < pad_rows) sm.k.xs[nxt][tid] = xs_nxt;
                    kimi::cp_async_wait<0>();
                    __syncthreads();
                }
            }
            __syncthreads();

            const uint32_t col_o = (j << 4u) + (lane >> 2u);
            const uint32_t r2    = (lane & 3u) << 1u;
            auto emit_c = [&](uint32_t c_idx, float a[10][4]) {
                float gs[4], us[4], ds[4];
                pf_load_fc1_scales<COMPACT>(sc_p, c_idx, lane, gs, us, ds);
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
#endif  // KIMI_TURBO_PREFILL_FP8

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
using MoeDownSmemBtab4 = MoeDownSmemBtabT<4u>;
static_assert(sizeof(MoeDownSmemBtab4) == 99856u,  "MoeDownSmemBtab4 must be 99,856 B");
static_assert(sizeof(MoeDownSmemBtab4) <= 101376u, "MoeDownSmemBtab4 must fit <= 101,376 B SM121a opt-in SMEM");

struct alignas(16) MoeDownPostWht512Smem {
    uint32_t btab[4u * 5120u];  // 81,920 B (all 4 kb x 10 subtiles SMEM-resident across all ob_r, BM=80 -> ati<=10 always!)
    uint32_t wt[2][2][768];     // 12,288 B (double-buffered trellis codes for Half 0 [ob] & Half 1 [ob+1])
    float    gates[80u];        //    320 B
    uint32_t toks[80u];         //    320 B
    uint32_t work;              //      4 B -> Total = 94,864 B <= 101,376 B (sm.u.out 16,896 B deleted!)
#if KIMI_PREFILL_DOWN_TRANSPOSED
    int32_t  rowt[2][4][136];   //  4,352 B per half: 4 token rows x 128 columns of Q14.17 (stride 136: no bank
                                //          conflicts on the column-pair writes) -> Total = 99,216 B
#endif
};
#if KIMI_PREFILL_DOWN_TRANSPOSED
static_assert(sizeof(MoeDownPostWht512Smem) == 99216u,  "MoeDownPostWht512Smem must be 99,216 B (with the row stage)");
#else
static_assert(sizeof(MoeDownPostWht512Smem) == 94864u,  "MoeDownPostWht512Smem must be 94,864 B");
#endif
static_assert(sizeof(MoeDownPostWht512Smem) <= 101376u, "MoeDownPostWht512Smem must fit <= 101,376 B SM121a opt-in SMEM");

// ati <= 10 sweep of moe_v7_down_bm128_fused_smem_btab_kernel: all 4 kb of down_pre_btab stay SMEM-resident for
// the whole ob_r = 0..ob_cnt-1 sweep (2 output blocks per kb step, then the odd tail block).
template <class SmemT, class EmitF>
__device__ __forceinline__ void pf_down_bm128_le10_sweep(
    SmemT& sm, const uint32_t* xbase, uint32_t sub_stride_u32, uint32_t nv4, const uint8_t* blob,
    uint32_t ob0, uint32_t ob_cnt, uint32_t ati, uint32_t tid, uint32_t j, uint32_t lane,
    const kimi::WordMap& wm, uint64_t pol, EmitF& emit_all_le10)
{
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
    for (; ob_r + 1u < ob_cnt; ob_r += 2u) {
        const uint32_t ob    = ob0 + ob_r;
        const uint8_t* wbase = blob + OFF_DOWN_CODES + uint64_t(ob) * 4u * 3072u;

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
            } else {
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
        if (ob_r + 2u < ob_cnt) {
            if (tid < 192u) reinterpret_cast<uint4*>(sm.u.wt[0])[tid] = rw;
            __syncthreads();
        }
    }

    for (; ob_r < ob_cnt; ob_r++) {
        const uint32_t ob    = ob0 + ob_r;
        const uint8_t* wbase = blob + OFF_DOWN_CODES + uint64_t(ob) * 4u * 3072u;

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
    }
}

// Stage 3C: 1-CTA/SM Opt-In SMEM-Resident btab Down
// Loads ALL 4 kb of down_pre_btab ONCE per tile for ati <= 10 (eliminating all L2/DRAM btab re-reads across ob_r!),
// and full 2x8192 double-buffered btab for ati > 10.
// PREFETCH_OPT=true: prefetches next ob's w[kb=0] (and btab[kb=0] for ati>10)
// before emit_all(ob_r) and expands sm.u.out to 4 subtiles (99,856 B <= 101,376 B).
// ENABLE_2XOB=true: fuses 2 output blocks (ob, ob+1) per kb step inside
// the same SMEM budget (<= 99,856 B) and <= 255 regs/thread (0 B spills), halving ati > 10 down_pre_btab loads while
// keeping ob_step=4 L2 atomic footprint tiny!
template <int SCATTER_MODE, bool PREFETCH_OPT, bool ENABLE_2XOB, bool COMPACT>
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
    const uint32_t* __restrict__ run_only_if_zero = nullptr
#if KIMI_PREFILL_SUPERCHUNK
    , uint32_t slice_mask = 0u
#endif
    )
{
#if KIMI_PREFILL_SUPERCHUNK
    const uint32_t keep = run_only_if_zero ? *run_only_if_zero : 0u;
    if (slice_mask ? keep == slice_mask : keep != 0u) return;
#else
    if (run_only_if_zero != nullptr && *run_only_if_zero != 0u) return;
#endif

    static_assert(SCATTER_MODE == 3 && PREFETCH_OPT && ENABLE_2XOB);
    constexpr uint32_t OUT_SUBS = 4u;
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
#if KIMI_PREFILL_SUPERCHUNK
        if (slice_mask && (keep & (1u << (tok / MOE_V7_MAX_M)))) return;
#endif
        int32_t* dst = reinterpret_cast<int32_t*>(out_f32) + uint64_t(tok) * KIMI_ROUTED_HIDDEN + col_base;
        red_add_s32(dst + 0, f32_to_q14_17(yv[0] * sc[0] * gw));
        red_add_s32(dst + 1, f32_to_q14_17(yv[1] * sc[1] * gw));
        red_add_s32(dst + 2, f32_to_q14_17(yv[2] * sc[2] * gw));
        red_add_s32(dst + 3, f32_to_q14_17(yv[3] * sc[3] * gw));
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

        const uint8_t*  blob  = moe_blobs + uint64_t(td.expert_id) * kimi::MoeBlobLayout<COMPACT>::STRIDE;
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
            uint2 dsv2 = pf_load_down_sv4<COMPACT>(moe_blobs, blob, gbase);
            const __half2* dsv = reinterpret_cast<const __half2*>(&dsv2);
            float sc[4] = {__half2float(dsv[0].x), __half2float(dsv[0].y),
                           __half2float(dsv[1].x), __half2float(dsv[1].y)};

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
        };

        auto emit_all = [&](uint32_t ob, const float acc_lo[8][4], const float acc_hi[8][4]) {
            const uint32_t gbase    = (ob << 7u) + (lane << 2u);
            const uint32_t col_base = gbase;
            uint2 dsv2 = pf_load_down_sv4<COMPACT>(moe_blobs, blob, gbase);
            const __half2* dsv = reinterpret_cast<const __half2*>(&dsv2);
            float sc[4] = {__half2float(dsv[0].x), __half2float(dsv[0].y),
                           __half2float(dsv[1].x), __half2float(dsv[1].y)};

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
        };

        if (ati <= 10u) {
            pf_down_bm128_le10_sweep(sm, xbase, sub_stride_u32, nv4, blob, ob0, ob_cnt, ati, tid, j, lane, wm, pol,
                                     emit_all_le10);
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

            cp_st(0u, 0u);
            uint4 rw0{};
            if (tid < 192u) {
                const uint8_t* w0 = blob + OFF_DOWN_CODES + uint64_t(ob0) * 4u * 3072u;
                rw0 = kimi::ld_evict_v4(w0 + uint64_t(tid) * 16u, pol);
            }
            kimi::cp_async_wait<0>();
            if (tid < 192u) reinterpret_cast<uint4*>(sm.u.wt[0])[tid] = rw0;
            __syncthreads();

            uint32_t ob_r = 0u;
            // Fuse 2 output blocks (ob, ob+1) per kb step: halves down_pre_btab cp.async loads for ati > 10!
            for (; ob_r + 1u < ob_cnt; ob_r += 2u) {
                const uint32_t ob    = ob0 + ob_r;
                const uint8_t* wbase = blob + OFF_DOWN_CODES + uint64_t(ob) * 4u * 3072u;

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
                    } else {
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
                if (ob_r + 2u < ob_cnt) {
                    if (tid < 192u) reinterpret_cast<uint4*>(sm.u.wt[0])[tid] = rw;
                    kimi::cp_async_wait<0>();
                    __syncthreads();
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
            }
        }
    }
}

#if KIMI_PREFILL_DOWN_TWO_PASS
// Every deferred dot has 512 finite FP16 terms with integer weights in [-510,510].
// 1024 leaves a factor of two for FP32 MMA accumulation rounding. Bound the exact
// epilogue scale order; a nonfinite operand makes the tile run all blocks now.
template <bool COMPACT>
__device__ __forceinline__ bool can_defer_down_tile(const MoeDownPostWht512Smem& sm, uint32_t nr,
                                                    const uint8_t* blob, const __half* dsv) {
    const uint32_t lane = threadIdx.x & 31u;
    uint32_t gate = 0u;
    for (uint32_t r = lane; r < nr; r += 32u)
        gate = max(gate, __float_as_uint(sm.gates[r]) & 0x7fffffffu);
    gate = __reduce_max_sync(0xffffffffu, gate);
    float sv = lane < 14u ? __half2float(pf_load_down_sv_b0<COMPACT>(blob, dsv, 14u + lane)) : 0.f;
    uint32_t scale = __reduce_max_sync(0xffffffffu, __float_as_uint(fabsf(sv * kimi::MUL1_SCALE)));
    float factor = __fmul_ru(__uint_as_float(gate), __uint_as_float(scale));

    uint32_t mag = 0u;
    const uint32_t words = ((nr + 7u) / 8u) * 512u;
    for (uint32_t kb = 0; kb < 4u; ++kb) {
        for (uint32_t i = threadIdx.x; i < words; i += blockDim.x) {
            uint32_t h2 = sm.btab[kb * 5120u + i];
            mag = max(mag, max(h2 & 0x7fffu, (h2 >> 16u) & 0x7fffu));
        }
    }
    float x = __half2float(__ushort_as_half(static_cast<uint16_t>(mag)));
    return __syncthreads_and(mag < 0x7c00u && isfinite(factor) &&
                             __fmul_ru(x * (512.f * 1024.f), factor) <= Q14_17_MAX_PER_EXPERT);
}
#endif

// Stage 3D: 512-Thread Dual-OB BM=80 SMEM-Resident btab Down
// Warps 0..7 compute `ob`, Warps 8..15 compute `ob+1` in parallel sharing 100% SMEM-resident `sm.btab` (94,864 B <= 101,376 B).
// Each warp holds ONLY 1 ob (`acc_lo[8][4] + acc_hi[2][4]` = 40 acc regs -> ~75 regs/thread, 0 B spills, 16 warps/SM!).
// Directly scatters Q14.17 `red_add_s32` from registers (ZERO WHT128, ZERO sm.u.out transpose, ZERO epilogue sync!).
#if KIMI_PREFILL_DOWN_TWO_PASS
template <bool COMPACT, bool TWO_PASS = false>
#else
template <bool COMPACT>
#endif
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
    uint32_t* __restrict__ d_work_ctr
#if KIMI_PREFILL_DOWN_TWO_PASS
    , uint32_t* __restrict__ deferred = nullptr
#endif
#if KIMI_PREFILL_SUPERCHUNK
    , bool sliced = false
#endif
    )
{
    // Another CTA of this kernel may clear sign_out_ok on clip/NaN at any time: sample it ONCE per CTA (coherent
    // L2 atomic read) and broadcast via SMEM so the whole CTA exits or proceeds uniformly. A per-thread read could
    // split the CTA and hang the 512-thread __syncthreads / 256-thread half_cta_sync named barriers below.
    __shared__ uint32_t s_sign_ok;
    if (threadIdx.x == 0u) s_sign_ok = atomicAdd(&meta->sign_out_ok, 0u);
    __syncthreads();
    if (s_sign_ok == 0u) return;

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
#if KIMI_PREFILL_SUPERCHUNK
    uint32_t clipped_slices = 0u;
#endif
    bool clipped_local       = false;

    while (true) {
        if (tid == 0u) sm.work = atomicAdd(d_work_ctr, 1u);
        __syncthreads();
        const uint32_t bt = sm.work;
        if (bt >= tot_tiles) break;

#if KIMI_PREFILL_DOWN_TWO_PASS
        if (TWO_PASS && ob0 == 14u && !deferred[bt]) {
            __syncthreads();
            continue;
        }
#endif
        const MoeV7Tile td = tiles80[bt];
        const uint32_t nr  = td.nr;
        const uint32_t ati = (nr + 7u) >> 3u;  // BM=80 guarantees ati in [1..10]
        const uint32_t nv4 = ati * 128u;
        if (tid < nr) {
            sm.gates[tid] = sorted_gate[td.start_off + tid];
            sm.toks[tid]  = sorted_tok[td.start_off + tid];
        }

        const uint8_t*  blob  = moe_blobs + uint64_t(td.expert_id) * kimi::MoeBlobLayout<COMPACT>::STRIDE;
        const __half*   dsv_p = kimi::moe_full_scale_ptr<COMPACT>(reinterpret_cast<const __half*>(blob + OFF_SCALES_F16),
                                                                  SC_DOWN_SV);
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

        uint32_t tile_ob_cnt = ob_cnt;
#if KIMI_PREFILL_DOWN_TWO_PASS
        if (TWO_PASS && ob0 == 0u) {
            const bool safe = can_defer_down_tile<COMPACT>(sm, nr, blob, dsv_p);
            if (tid == 0u) deferred[bt] = safe;
            if (!safe) tile_ob_cnt = 28u;
        }
#endif
        // Both halves run independently with half_cta_sync(half) over sm.btab (read-only) and private sm.wt[0..1][half]
        for (uint32_t ob_r = half; ob_r < tile_ob_cnt; ob_r += 2u) {
            const uint32_t ob          = ob0 + ob_r;
            const uint8_t* wbase       = blob + OFF_DOWN_CODES + uint64_t(ob) * 4u * 3072u;
            const bool     has_next_ob = (ob_r + 2u < tile_ob_cnt);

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

            const float d_sv0_mul1 = __half2float(pf_load_down_sv_b0<COMPACT>(blob, dsv_p, ob)) * kimi::MUL1_SCALE;

            auto check_q14 = [&](float v, uint32_t row) -> int32_t {
                if (!isfinite(v) || fabsf(v) > Q14_17_MAX_PER_EXPERT) {
#if KIMI_PREFILL_SUPERCHUNK
                    if (sliced) clipped_slices |= 1u << (sm.toks[row] / MOE_V7_MAX_M);
                    else
#endif
                    clipped_local = true;
                    return 0;
                }
                return f32_to_q14_17(v);
            };
#if KIMI_PREFILL_DOWN_TRANSPOSED
            // Rows (ti << 3) + 2 q + par of sub-tile ti (q = lane & 3): par 0 holds a[0] / a[2] at col0 / col1,
            // par 1 holds a[1] / a[3]. Per parity, the 8 warps of the half write their Q14.17 values of 4 rows x
            // 16 columns into the stage, then warp j adds stage row j / 2, columns (j & 1) * 64 .. + 63, as two
            // 32-lane red.add rows. Same values, same clip predicate, same number of updates; integer adds make
            // the order irrelevant.
            int32_t (*const stage)[136] = sm.rowt[half];
            const uint32_t q    = lane & 3u;
            const uint32_t srow = j >> 1u;
            const uint32_t scol = (j & 1u) << 6u;
            auto scatter_sub = [&](uint32_t ti, const float a[4]) {
#pragma unroll
                for (uint32_t par = 0u; par < 2u; par++) {
                    const uint32_t r = (ti << 3u) + r2 + par;
                    int32_t v0 = 0, v1 = 0;
                    if (r < nr) {
                        const float s = sm.gates[r] * d_sv0_mul1;
                        v0 = check_q14(a[par] * s, r);
                        v1 = check_q14(a[2u + par] * s, r);
                    }
                    stage[q][col0] = v0;
                    stage[q][col1] = v1;
                    half_cta_sync(half);
                    const uint32_t rr = (ti << 3u) + (srow << 1u) + par;
                    if (rr < nr) {
                        int32_t* row = out_i32 + uint64_t(sm.toks[rr]) * KIMI_ROUTED_HIDDEN + (ob << 7u) + scol;
                        red_add_s32(row + lane, stage[srow][scol + lane]);
                        red_add_s32(row + 32u + lane, stage[srow][scol + 32u + lane]);
                    }
                    half_cta_sync(half);
                }
            };
#else
            const uint32_t gcol0   = (ob << 7u) + col0;
            const uint32_t gcol1   = (ob << 7u) + col1;
            auto scatter_sub = [&](uint32_t ti, const float a[4]) {
                const uint32_t r_even = (ti << 3u) + r2;
                const uint32_t r_odd  = r_even + 1u;
                if (r_even < nr) {
                    const float s0 = sm.gates[r_even] * d_sv0_mul1;
                    int32_t* row0  = out_i32 + uint64_t(sm.toks[r_even]) * KIMI_ROUTED_HIDDEN;
                    red_add_s32(row0 + gcol0, check_q14(a[0] * s0, r_even));
                    red_add_s32(row0 + gcol1, check_q14(a[2] * s0, r_even));
                }
                if (r_odd < nr) {
                    const float s1 = sm.gates[r_odd] * d_sv0_mul1;
                    int32_t* row1  = out_i32 + uint64_t(sm.toks[r_odd]) * KIMI_ROUTED_HIDDEN;
                    red_add_s32(row1 + gcol0, check_q14(a[1] * s1, r_odd));
                    red_add_s32(row1 + gcol1, check_q14(a[3] * s1, r_odd));
                }
            };
#endif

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

#if KIMI_PREFILL_SUPERCHUNK
    if (sliced) {
        const uint32_t bits = __reduce_or_sync(0xffffffffu, clipped_slices);
        if (lane == 0u && bits) atomicAnd(&meta->sign_out_ok, ~bits);
        return;
    }
#endif
    if (__any_sync(0xFFFFFFFFu, clipped_local)) {
        if (lane == 0u) {
            atomicExch(&meta->sign_out_ok, 0u);
        }
    }
}

#if KIMI_PREFILL_DOWN_LOCAL_AGG
// With KIMI_PREFILL_DOWN_TRANSPOSED also on, this kernel replaces the dual-OB Down whose scatter that switch rewrites
// (local aggregation takes precedence; both are byte-identical to the release). KIMI_PREFILL_DOWN_TWO_PASS split
// passes and super-chunk calls (KIMI_PREFILL_SUPERCHUNK) keep the dual-OB kernel (moe_prefill_v7_run, run_super).
// Stage 3E (KIMI_PREFILL_DOWN_LOCAL_AGG=1): Zero-Global-Atomic OB-Partitioned Local-Aggregated BM=80 Down.
// Grid: (n_shards, ob_cnt) <= 48 CTAs (256 threads / 8 warps each). Every CTA owns a private [M, 128] int32
// Q14.17 accumulator shard and a 512 B SMEM touched-token bitmap (zero DRAM zeroing; first touch is a pure
// int4 store, subsequent touches are plain non-atomic int4 load-add-store). All ob_cnt CTAs of the same shard
// step through bt = shard, shard + n_shards, ... in lockstep so down_pre_btab stays L2-resident across obs.
// Duplicate tokens within an 8-row subtile (possible on synthetic skewed routes) are folded in SMEM before write.
// Integer addition is associative/commutative -> bit-identical to red.global.add.s32.
struct alignas(16) MoeDownLocalAggSmem {
    uint32_t btab[4u * 5120u];  // 81,920 B (all 4 kb x 10 subtiles)
    uint32_t wt[2][768];        //  6,144 B (double-buffered trellis codes for 1 ob)
    int32_t  rowt[8][136];      //  4,352 B (8 rows of 1 subtile x 128 cols, stride 136 -> 0 bank conflicts)
    float    gates[80u];        //    320 B
    uint32_t toks[80u];         //    320 B
    uint32_t touched[128u];     //    512 B (4,096-bit touched-token bitmap)
};
static_assert(sizeof(MoeDownLocalAggSmem) == 93568u, "MoeDownLocalAggSmem must be 93,568 B");
static_assert(sizeof(MoeDownLocalAggSmem) <= 101376u, "MoeDownLocalAggSmem must fit <= 101,376 B SM121a opt-in SMEM");

template <bool COMPACT>
__global__ __launch_bounds__(256, 1)
void moe_v7_down_bm80_local_agg_kernel(
    const uint32_t* __restrict__ down_pre_btab,
    uint32_t sub_stride_u32,
    const uint8_t* __restrict__ moe_blobs,
    MoeV7SignMeta* __restrict__ meta,
    const uint32_t* __restrict__ sorted_tok,
    const float* __restrict__ sorted_gate,
    const MoeV7Tile* __restrict__ tiles80,
    const uint32_t* __restrict__ d_counts,
    uint32_t ob0,
    uint32_t M,
    int32_t* __restrict__ down_agg,
    uint32_t* __restrict__ down_agg_mask)
{
    __shared__ uint32_t s_sign_ok;
    if (threadIdx.x == 0u) s_sign_ok = atomicAdd(&meta->sign_out_ok, 0u);
    __syncthreads();
    if (s_sign_ok == 0u) return;

    extern __shared__ __align__(128) unsigned char smem_raw[];
    MoeDownLocalAggSmem& sm = *reinterpret_cast<MoeDownLocalAggSmem*>(smem_raw);

    const uint32_t tid      = threadIdx.x;
    const uint32_t j        = tid >> 5u;    // 0..7
    const uint32_t lane     = tid & 31u;
    const uint32_t col0     = (j << 4u) + (lane >> 2u);
    const uint32_t col1     = col0 + 8u;
    const uint32_t r2       = (lane & 3u) << 1u;
    const uint64_t pol      = kimi::l2_evict_first_policy();
    const kimi::WordMap wm  = kimi::map_word_pair<3u>(lane);
    const uint32_t tot_tiles = d_counts[1];

    const uint32_t shard    = blockIdx.x;
    const uint32_t n_shards = gridDim.x;
    const uint32_t ob_r     = blockIdx.y;
    const uint32_t ob       = ob0 + ob_r;
    const uint32_t cta_id   = ob_r * n_shards + shard;
    int32_t* const shard_base = down_agg + uint64_t(cta_id) * M * 128u;
    uint32_t* const mask_dst  = down_agg_mask + uint64_t(cta_id) * 128u;

    if (tid < 128u) sm.touched[tid] = 0u;
    __syncthreads();

    bool clipped_local = false;
    auto check_q14 = [&](float v) -> int32_t {
        if (!isfinite(v) || fabsf(v) > Q14_17_MAX_PER_EXPERT) {
            clipped_local = true;
            return 0;
        }
        return f32_to_q14_17(v);
    };

    for (uint32_t bt = shard; bt < tot_tiles; bt += n_shards) {
        const MoeV7Tile td = tiles80[bt];
        const uint32_t nr  = td.nr;
        const uint32_t ati = (nr + 7u) >> 3u;  // BM=80 -> ati in [1..10]
        const uint32_t nv4 = ati * 128u;
        if (tid < nr) {
            sm.gates[tid] = sorted_gate[td.start_off + tid];
            sm.toks[tid]  = sorted_tok[td.start_off + tid];
        }

        const uint8_t*  blob  = moe_blobs + uint64_t(td.expert_id) * kimi::MoeBlobLayout<COMPACT>::STRIDE;
        const __half*   dsv_p = kimi::moe_full_scale_ptr<COMPACT>(
            reinterpret_cast<const __half*>(blob + OFF_SCALES_F16), SC_DOWN_SV);
        const uint32_t* xbase = down_pre_btab + uint64_t(td.sub_off) * 512u;
        const uint8_t*  wbase = blob + OFF_DOWN_CODES + uint64_t(ob) * 4u * 3072u;

        for (uint32_t kb = 0u; kb < 4u; kb++) {
            const uint32_t* src = xbase + uint64_t(kb) * sub_stride_u32;
            uint32_t* dst = sm.btab + kb * 5120u;
            for (uint32_t i = tid; i < nv4; i += 256u) {
                kimi::cp_async16(dst + (i << 2u), src + (i << 2u));
            }
        }
        kimi::cp_async_commit();

        uint4 rw0{};
        if (tid < 192u) rw0 = kimi::ld_evict_v4(wbase + uint64_t(tid) * 16u, pol);
        kimi::cp_async_wait<0>();
        if (tid < 192u) reinterpret_cast<uint4*>(sm.wt[0])[tid] = rw0;
        __syncthreads();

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
            if (kb + 1u < 4u && tid < 192u) {
                rw = kimi::ld_evict_v4(wbase + uint64_t(kb + 1u) * 3072u + uint64_t(tid) * 16u, pol);
            }
            pf_mma_k1p5_le10_dispatch(ati, sm.wt[cur], sm.btab + kb * 5120u, j, lane, wm, acc_lo, acc_hi);
            if (kb + 1u < 4u) {
                if (tid < 192u) reinterpret_cast<uint4*>(sm.wt[nxt])[tid] = rw;
                __syncthreads();
            }
        }

        const float d_sv0_mul1 = __half2float(pf_load_down_sv_b0<COMPACT>(blob, dsv_p, ob)) * kimi::MUL1_SCALE;

        auto agg_sub = [&](uint32_t ti, const float a[4]) {
            const uint32_t base_r = ti << 3u;
            const uint32_t r_even = base_r + r2;
            const uint32_t r_odd  = r_even + 1u;
            if (r_even < nr) {
                const float s0 = sm.gates[r_even] * d_sv0_mul1;
                sm.rowt[r2][col0] = check_q14(a[0] * s0);
                sm.rowt[r2][col1] = check_q14(a[2] * s0);
            }
            if (r_odd < nr) {
                const float s1 = sm.gates[r_odd] * d_sv0_mul1;
                sm.rowt[r2 + 1u][col0] = check_q14(a[1] * s1);
                sm.rowt[r2 + 1u][col1] = check_q14(a[3] * s1);
            }
            __syncthreads();

            const uint32_t my_rr = base_r + j;
            if (my_rr < nr) {
                const uint32_t tok = sm.toks[my_rr];
                bool is_dup_later = false;
                uint32_t match_mask = 0u;
#pragma unroll
                for (uint32_t p = 0u; p < 8u; p++) {
                    if (base_r + p < nr && sm.toks[base_r + p] == tok) {
                        if (p < j) is_dup_later = true;
                        else if (p > j) match_mask |= (1u << p);
                    }
                }
                if (!is_dup_later) {
                    int4 v = *reinterpret_cast<const int4*>(&sm.rowt[j][lane << 2u]);
                    if (match_mask != 0u) {
#pragma unroll
                        for (uint32_t p = 0u; p < 8u; p++) {
                            if ((match_mask >> p) & 1u) {
                                const int4 u = *reinterpret_cast<const int4*>(&sm.rowt[p][lane << 2u]);
                                v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w;
                            }
                        }
                    }
                    const uint32_t word_idx = tok >> 5u;
                    const uint32_t bit_mask = 1u << (tok & 31u);
                    uint32_t old_word = 0u;
                    if (lane == 0u) old_word = atomicOr(&sm.touched[word_idx], bit_mask);
                    const bool first = ((__shfl_sync(0xFFFFFFFFu, old_word, 0) & bit_mask) == 0u);
                    int4* dst4 = reinterpret_cast<int4*>(shard_base + uint64_t(tok) * 128u) + lane;
                    if (first) {
                        *dst4 = v;
                    } else {
                        const int4 prev = *dst4;
                        *dst4 = make_int4(prev.x + v.x, prev.y + v.y, prev.z + v.z, prev.w + v.w);
                    }
                }
            }
            __syncthreads();
        };

#pragma unroll
        for (uint32_t ti = 0u; ti < 8u; ti++) {
            if (ti >= ati) break;
            agg_sub(ti, acc_lo[ti]);
        }
        if (ati > 8u) {
            agg_sub(8u, acc_hi[0]);
            if (ati > 9u) agg_sub(9u, acc_hi[1]);
        }
    }

    if (tid < 128u) mask_dst[tid] = sm.touched[tid];
    if (__any_sync(0xFFFFFFFFu, clipped_local)) {
        if (lane == 0u) atomicExch(&meta->sign_out_ok, 0u);
    }
}

// Coalesced shard reduction (+ fused Post-WHT finalize when fused_pack == 0) over touched shards only.
// When meta->sign_out_ok == 0 (clip/NaN fallback), writes zeros so BM=128 fallback starts from a clean slice.
__global__ __launch_bounds__(256, 4)
void moe_v7_reduce_shards_kernel(
    const int32_t* __restrict__ down_agg,
    const uint32_t* __restrict__ down_agg_mask,
    const MoeV7SignMeta* __restrict__ meta,
    float* __restrict__ out_f32,
    uint32_t M,
    uint32_t ob0,
    uint32_t ob_cnt,
    uint32_t n_shards,
    uint32_t fused_pack)
{
    const uint32_t wid = (blockIdx.x * 256u + threadIdx.x) >> 5u;
    if (wid >= M * ob_cnt) return;
    const uint32_t tok  = wid / ob_cnt;
    const uint32_t ob_r = wid - tok * ob_cnt;
    const uint32_t ob   = ob0 + ob_r;
    const uint32_t lane = threadIdx.x & 31u;

    float* dst_ptr = out_f32 + uint64_t(tok) * KIMI_ROUTED_HIDDEN + (ob << 7u) + (lane << 2u);
    if (meta->sign_out_ok == 0u) {
        st_cs_f4(dst_ptr, make_float4(0.0f, 0.0f, 0.0f, 0.0f));
        return;
    }

    const uint32_t word_idx = tok >> 5u;
    const uint32_t bit_mask = 1u << (tok & 31u);
    int4 acc = make_int4(0, 0, 0, 0);
    for (uint32_t s = 0u; s < n_shards; s++) {
        const uint32_t cta_id = ob_r * n_shards + s;
        if ((down_agg_mask[uint64_t(cta_id) * 128u + word_idx] & bit_mask) != 0u) {
            const int4 v = reinterpret_cast<const int4*>(
                down_agg + (uint64_t(cta_id) * M + tok) * 128u)[lane];
            acc.x += v.x;
            acc.y += v.y;
            acc.z += v.z;
            acc.w += v.w;
        }
    }
    if (fused_pack != 0u) {
        *reinterpret_cast<int4*>(dst_ptr) = acc;
    } else {
        st_cs_f4(dst_ptr, kimi::finalize_down_q14(acc, meta->sign_out_mask, ob));
    }
}
#endif  // KIMI_PREFILL_DOWN_LOCAL_AGG

// Stage 4C (MODE=3 Finalize): Vectorized in-place int4 (Q14.17) -> float4 convert on L2-hot out_f32 slice
__global__ __launch_bounds__(256, 4)
void moe_v7_i32_to_f32_inplace_kernel(
    float* __restrict__ out_f32,
    uint32_t M,
    uint32_t ob0,
    uint32_t ob_cnt,
    const uint32_t* __restrict__ run_only_if_zero = nullptr
#if KIMI_PREFILL_SUPERCHUNK
    , bool sliced = false
#endif
    )
{
#if KIMI_PREFILL_SUPERCHUNK
    if (!sliced)
#endif
    if (run_only_if_zero != nullptr && *run_only_if_zero != 0u) return;

    const uint32_t cols4  = ob_cnt << 5u;
    const uint32_t tot_v4 = M * cols4;
    const uint32_t idx    = blockIdx.x * 256u + threadIdx.x;
    if (idx >= tot_v4) return;

    const uint32_t tok = idx / cols4;
#if KIMI_PREFILL_SUPERCHUNK
    if (sliced && (*run_only_if_zero & (1u << (tok / MOE_V7_MAX_M)))) return;
#endif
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
// wipe_only (fused finalize + ReduceScatter pack): only the fail-closed wipe runs; the pack finalizes from Q14.17.
__global__ __launch_bounds__(256, 4)
void moe_v7_i32_to_f32_wht_kernel(
    float* __restrict__ out_f32,
    const MoeV7SignMeta* __restrict__ meta,
    uint32_t M,
    uint32_t ob0,
    uint32_t ob_cnt,
    uint32_t wipe_only
#if KIMI_PREFILL_SUPERCHUNK
    , bool sliced = false
#endif
    )
{
    const uint32_t wid = (blockIdx.x * 256u + threadIdx.x) >> 5u;
    if (wid >= M * ob_cnt) return;
    const uint32_t tok  = wid / ob_cnt;
    const uint32_t ob_r = wid - tok * ob_cnt;
    const uint32_t ob   = ob0 + ob_r;
    const uint32_t lane = threadIdx.x & 31u;

    float* ptr = out_f32 + uint64_t(tok) * KIMI_ROUTED_HIDDEN + (ob << 7u) + (lane << 2u);
#if KIMI_PREFILL_SUPERCHUNK
    const uint32_t bit = sliced ? 1u << (tok / MOE_V7_MAX_M) : 1u;
    if (!(meta->sign_out_ok & bit)) {
#else
    if (meta->sign_out_ok == 0u) {
#endif
        // Fail-closed wipe: clear any partial dirty writes from down_bm80_2ob_512 before baseline fallback runs.
        st_cs_f4(ptr, make_float4(0.0f, 0.0f, 0.0f, 0.0f));
        return;
    }
    if (wipe_only != 0u) return;

    const int4 q = *reinterpret_cast<const int4*>(ptr);
    st_cs_f4(ptr, kimi::finalize_down_q14(q, meta->sign_out_mask, ob));
}

// Zero one pass's [M, ob_cnt * 128] accumulator slice right before its Down pass. Default write-back stores keep
// the slice L2-resident (<= 16 MiB at M=4096) for the Down red.add atomics, instead of one 56 MiB memset whose
// lines are evicted to DRAM and fetched back by the first atomic of every line.
__global__ __launch_bounds__(256)
void moe_v7_zero_slice_kernel(float* __restrict__ out_f32, uint32_t M, uint32_t ob0, uint32_t ob_cnt)
{
    const uint32_t cols4 = ob_cnt << 5u;
    const uint32_t idx   = blockIdx.x * 256u + threadIdx.x;
    if (idx >= M * cols4) return;
    const uint32_t tok = idx / cols4;
    const uint32_t c4  = idx - tok * cols4;
    reinterpret_cast<float4*>(out_f32 + uint64_t(tok) * KIMI_ROUTED_HIDDEN + (ob0 << 7u))[c4] =
        make_float4(0.0f, 0.0f, 0.0f, 0.0f);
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
    return M < 512u ? MOE_V7_FC1_BM : 40u;
}

static uint32_t select_moe_down_ob_step(uint32_t M, bool use_postwht_4pass, bool pack_postwht) {
    static constexpr uint32_t kDivs[6] = {28u, 14u, 7u, 4u, 2u, 1u};
    if (use_postwht_4pass) {
        return postwht_down_ob_step(M, KIMI_PREFILL_DOWN_TWO_PASS && (pack_postwht || KIMI_PREFILL_DOWN_TWO_PASS_LOCAL));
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

static bool build_down_pass_schedule(uint32_t ob_step, bool allow_8, uint32_t plan, MoeDownPassSchedule& sched) {
    sched = {};
    if (ob_step == 8u && allow_8) {
        // Explicit schedules keep the clipping boundaries of their respective passes.
        static constexpr uint32_t kCnt[3][4] = {{8u, 8u, 8u, 4u}, {8u, 8u, 6u, 6u}, {10u, 10u, 8u, 0u}};
        if (plan > MOE_DOWN_PLAN_10_10_8) return false;
        uint32_t ob0 = 0u;
        for (uint32_t i = 0u; i < 4u && kCnt[plan][i] != 0u; i++) {
            sched.ob0[i]    = ob0;
            sched.ob_cnt[i] = kCnt[plan][i];
            sched.max_ob_cnt = (kCnt[plan][i] > sched.max_ob_cnt) ? kCnt[plan][i] : sched.max_ob_cnt;
            ob0 += kCnt[plan][i];
            sched.n_passes++;
        }
        return ob0 == 28u;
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

#if KIMI_PREFILL_GROUP_PARALLEL
// Inputs and outputs of the grouping stage, as moe_prefill_v7_run passes them to moe_v7_group_hybrid_kernel.
struct GroupStageArgs {
    const uint32_t* topk_ids;
    const float*    topk_gates;
    uint32_t*       sorted_tok;
    float*          sorted_gate;
    uint32_t*       pair_loc;    // nullable
    MoeV7Tile*      tiles32;
    MoeV7Tile*      tiles_down;
    MoeV7SbDesc*    sbs;         // nullable
    uint32_t*       counts;
    uint32_t        sb_cap_rows;
    uint32_t        fc1_bm;
    uint32_t        down_bm;
    uint32_t        fc1_l2_share;
    uint32_t*       work_ctrs;
    uint32_t        work_ctrs_to_clear;
    uint32_t        M;
};

MoeV7GroupForm g_group_form = MOE_V7_GROUP_PARALLEL;

void launch_group_serial(const GroupStageArgs& g, cudaStream_t stream) {
    moe_v7_group_hybrid_kernel<<<1, 256, 0, stream>>>(
        g.topk_ids, g.topk_gates, g.sorted_tok, g.sorted_gate, g.pair_loc,
        g.tiles32, g.tiles_down, g.sbs, g.counts,
        g.sb_cap_rows, g.fc1_bm, g.down_bm, g.fc1_l2_share, g.work_ctrs, g.work_ctrs_to_clear, g.M);
}

void launch_group_parallel(const GroupStageArgs& g, uint32_t* part, cudaStream_t stream) {
    const uint32_t total  = g.M * KIMI_TOP_K;
    const uint32_t n_ctas = (total + GROUP_CTA_PAIRS - 1u) / GROUP_CTA_PAIRS;
    moe_v7_group_count_kernel<<<n_ctas, GROUP_THREADS, 0, stream>>>(
        g.topk_ids, part, g.work_ctrs, g.work_ctrs_to_clear, total);
    moe_v7_group_scan_kernel<<<1, KIMI_EXPERTS, 0, stream>>>(
        part, n_ctas, g.tiles32, g.tiles_down, g.sbs, g.counts, g.sb_cap_rows, g.fc1_bm, g.down_bm, g.fc1_l2_share);
    moe_v7_group_scatter_kernel<<<n_ctas, GROUP_THREADS, 0, stream>>>(
        g.topk_ids, g.topk_gates, part, g.sorted_tok, g.sorted_gate, g.pair_loc, total);
}

// The grouping stage of one launch. The check build runs the single-CTA form into the reference buffers first, then
// the multi-CTA form into the live buffers (which the rest of the launch reads), then compares them.
void launch_group_stage(const GroupStageArgs& g, MoeV7Scratch& sc, cudaStream_t stream) {
#if KIMI_PREFILL_GROUP_PARALLEL_CHECK
    GroupStageArgs r = g;
    r.sorted_tok  = sc.ref_sorted_tok;
    r.sorted_gate = sc.ref_sorted_gate;
    r.pair_loc    = g.pair_loc ? sc.ref_pair_loc : nullptr;
    r.tiles32     = sc.ref_tiles_fc1;
    r.tiles_down  = sc.ref_tiles_dn;
    r.sbs         = g.sbs ? sc.ref_sbs : nullptr;
    r.counts      = sc.ref_num_tiles;
    launch_group_serial(r, stream);
    launch_group_parallel(g, sc.group_part, stream);
    GroupCheckArgs c{};
    const uint32_t* ra[GROUP_FIELD_N] = {
        r.counts, reinterpret_cast<const uint32_t*>(r.tiles32), reinterpret_cast<const uint32_t*>(r.tiles_down),
        reinterpret_cast<const uint32_t*>(r.sbs), r.sorted_tok, reinterpret_cast<const uint32_t*>(r.sorted_gate),
        r.pair_loc};
    const uint32_t* gb[GROUP_FIELD_N] = {
        g.counts, reinterpret_cast<const uint32_t*>(g.tiles32), reinterpret_cast<const uint32_t*>(g.tiles_down),
        reinterpret_cast<const uint32_t*>(g.sbs), g.sorted_tok, reinterpret_cast<const uint32_t*>(g.sorted_gate),
        g.pair_loc};
    for (uint32_t f = 0u; f < GROUP_FIELD_N; f++) { c.a[f] = ra[f]; c.b[f] = gb[f]; }
    c.ref_tiles_dn   = r.tiles_down;
    c.topk_ids       = g.topk_ids;
    c.topk_gate_bits = reinterpret_cast<const uint32_t*>(g.topk_gates);
    c.mark           = sc.ref_mark;
    c.launch         = sc.ref_mark + MOE_V7_MAX_PAIRS;
    c.total_pairs    = g.M * KIMI_TOP_K;
    c.M              = g.M;
    cudaMemsetAsync(sc.ref_mark, 0, GROUP_MARK_WORDS * sizeof(uint32_t), stream);
    cudaMemsetAsync(c.launch + 1, 0xFF, sizeof(uint32_t), stream);
    moe_v7_group_check_kernel<<<GROUP_CHECK_CTAS, GROUP_CHECK_THREADS, 0, stream>>>(c);
    moe_v7_group_check_fold_kernel<<<1, 1, 0, stream>>>(c.launch, g.M);
#else
    if (g_group_form == MOE_V7_GROUP_SERIAL) {
        launch_group_serial(g, stream);
    } else {
        launch_group_parallel(g, sc.group_part, stream);
    }
#endif
}
#endif  // KIMI_PREFILL_GROUP_PARALLEL

}  // namespace

bool launch_moe_v7_verify_signs(
    const uint8_t* moe_blobs,
    MoeV7SignMeta* d_out_meta,
    bool check_in,
    bool check_out,
    cudaStream_t stream,
    kimi::MoeLayout layout)
{
    if (!moe_blobs || !d_out_meta) return false;
    if (layout == kimi::MoeLayout::Compact) {
        moe_v7_compact_sign_meta_kernel<<<1, 256, 0, stream>>>(
            moe_blobs, d_out_meta, check_in ? 1u : 0u, check_out ? 1u : 0u);
        return cudaPeekAtLastError() == cudaSuccess;  // a launch error stays pending for the caller to report
    }
    moe_v7_init_sign_meta_kernel<<<1, 128, 0, stream>>>(
        d_out_meta, check_in ? 1u : 0u, check_out ? 1u : 0u);
    if (check_in || check_out) {
        const uint32_t sign_blocks = (check_in ? 28u : 0u) + (check_out ? 28u : 0u);
        moe_v7_extract_verify_signs_kernel<<<sign_blocks, 256, 0, stream>>>(
            moe_blobs, d_out_meta, check_in ? 1u : 0u, check_out ? 1u : 0u);
    }
    return cudaPeekAtLastError() == cudaSuccess;  // a launch error stays pending for the caller to report
}

uint32_t moe_prefill_v7_query_down_ob_step(uint32_t M, int* out_scatter_mode, int postwht_override) {
    if (out_scatter_mode) *out_scatter_mode = 3;
    if (M == 0u || M > MOE_V7_MAX_M) return 0u;
    return select_moe_down_ob_step(M, postwht_override != 0, true);
}

// Copies a launch's (sign_in_ok, sign_out_ok) into `trace` (nullable) on the stream: once after the flags are set up
// and once after the last Down pass, so a cleared flag shows a fallback that fired in this launch.
static bool trace_sign_flags(uint32_t* trace, const MoeV7SignMeta* sign_meta, cudaStream_t stream) {
    static_assert(offsetof(MoeV7SignMeta, sign_out_ok) == offsetof(MoeV7SignMeta, sign_in_ok) + sizeof(uint32_t),
                  "sign_in_ok and sign_out_ok are adjacent");
    if (!trace || !sign_meta) return true;
    return cudaMemcpyAsync(trace, &sign_meta->sign_in_ok, 2u * sizeof(uint32_t), cudaMemcpyDeviceToDevice,
                           stream) == cudaSuccess;
}

#if KIMI_PREFILL_DOWN_TWO_PASS && KIMI_PREFILL_DOWN_TWO_PASS_CHECK
// Compare before a fused pack is allowed to discard its accumulator lines.
__global__ void compare_down_slice(const float* actual, const float* reference, const MoeV7SignMeta* meta,
                                   bool packed, uint32_t rows, uint32_t ob0, unsigned long long* mismatches) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    constexpr uint32_t vecs = 14u * 32u;
    if (i >= rows * vecs) return;
    if (i == 0u && meta->sign_out_ok != meta[1].sign_out_ok) atomicAdd(mismatches + 1u, 1ull);
    uint32_t v = (i / vecs) * (KIMI_ROUTED_HIDDEN / 4u) + ob0 * 32u + i % vecs;
    float4 f;
    if (packed) {
        f = kimi::finalize_down_q14(reinterpret_cast<const int4*>(actual)[v],
                                    meta->sign_out_ok ? meta->sign_out_mask : nullptr, ob0 + (i % vecs) / 32u);
    } else {
        f = reinterpret_cast<const float4*>(actual)[v];
    }
    uint4 r = reinterpret_cast<const uint4*>(reference)[v];
    unsigned bad = (__float_as_uint(f.x) != r.x) + (__float_as_uint(f.y) != r.y) +
                   (__float_as_uint(f.z) != r.z) + (__float_as_uint(f.w) != r.w);
    bad = __reduce_add_sync(0xffffffffu, bad);
    if ((threadIdx.x & 31u) == 0u && bad) atomicAdd(mismatches, (unsigned long long)bad);
}

template <bool COMPACT>
static bool reference_down(const uint8_t* blobs, uint32_t rows, MoeV7Scratch& sc, MoeV7SignMeta* meta,
                           const MoeV7Tile* tiles, cudaStream_t stream) {
    // Two metadata records fit in the reserved tail subtile. Counters 0..33 belong to FC1 and the split Down.
    static_assert(2u * sizeof(*meta) <= 512u * sizeof(uint32_t));
    auto* ref_meta = meta + 1;
    auto* ctr = sc.d_work_ctrs + 34u;
    float* ref = sc.down_reference;
    if (cudaMemcpyAsync(ref_meta, meta, sizeof(*meta), cudaMemcpyDeviceToDevice, stream) != cudaSuccess ||
        cudaMemsetAsync(ctr, 0, 2u * sizeof(*ctr), stream) != cudaSuccess) return false;
    const uint32_t cvt = (rows * 28u * 32u + 255u) / 256u;
    const uint32_t wht = (rows * 28u + 7u) / 8u;
    moe_v7_zero_slice_kernel<<<cvt, 256, 0, stream>>>(ref, rows, 0u, 28u);
    moe_v7_down_bm80_2ob_512_kernel<COMPACT><<<48, 512, sizeof(MoeDownPostWht512Smem), stream>>>(
        sc.down_pre_btab, MOE_V7_SUB_STRIDE_U32, blobs, ref_meta, sc.sorted_tok, sc.sorted_gate, tiles,
        sc.d_num_tiles, 0u, 28u, ref, ctr);
    moe_v7_i32_to_f32_wht_kernel<<<wht, 256, 0, stream>>>(ref, ref_meta, rows, 0u, 28u, 0u);
    moe_v7_down_bm128_fused_smem_btab_kernel<3, true, true, COMPACT><<<48, 256, sizeof(MoeDownSmemBtab4), stream>>>(
        sc.down_pre_btab, MOE_V7_SUB_STRIDE_U32, blobs, sc.sorted_tok, sc.sorted_gate, tiles, sc.d_num_tiles,
        0u, 28u, ref, ctr + 1u, &ref_meta->sign_out_ok);
    moe_v7_i32_to_f32_inplace_kernel<<<cvt, 256, 0, stream>>>(ref, rows, 0u, 28u, &ref_meta->sign_out_ok);
    return cudaPeekAtLastError() == cudaSuccess;
}
#endif

// Pre-WHT routed FC1 of moe_prefill_v7_run: the 128-point WHT of the inputs, the FC1 (FP8 with --turbo
// KIMI_TURBO_PREFILL_FP8, alpha-on-weights with KIMI_PREFILL_ALPHA_ON_WEIGHTS and its scale accumulator, else exact)
// and the shx fallback that exits at once when the input signs verified.
template <bool COMPACT>
static bool launch_prewht_fc1(const __nv_bfloat16* x_latent, MoeV7SignMeta* sign_meta, const uint8_t* moe_blobs,
                              float* out_accum, uint32_t M, MoeV7Scratch& sc, uint32_t fc1_blocks, uint32_t turbo_fp8,
                              cudaStream_t stream) {
    constexpr size_t smem_pre = sizeof(MoeFc1PreWhtBm80Smem);
    constexpr size_t smem_fb  = sizeof(MoeFc1Bm80Smem);
    const void* pre_kernel = reinterpret_cast<const void*>(moe_v7_fc1_2xc_prewht_bm80_kernel<COMPACT>);
#if KIMI_PREFILL_ALPHA_ON_WEIGHTS
    if (sc.scale_block_accum) {
        pre_kernel = reinterpret_cast<const void*>(moe_v7_fc1_2xc_prewht_bm80_kernel<COMPACT, true>);
    }
#endif
    if (!ensure_moe_smem_optin(pre_kernel, smem_pre) ||
        !ensure_moe_smem_optin(reinterpret_cast<const void*>(moe_v7_fc1_2xc_shx_bm80_kernel<COMPACT>), smem_fb)) {
        return false;
    }
    __half* x_wht_f16 = reinterpret_cast<__half*>(out_accum);
    const uint32_t pre_blocks = (M * 28u + 7u) >> 3u;
    moe_v7_pre_wht128_kernel<<<pre_blocks, 256, 0, stream>>>(x_latent, sign_meta, x_wht_f16, M);
    if (turbo_fp8 != 0u) {
#if KIMI_TURBO_PREFILL_FP8
        // x_wht fills the first half of out_accum's bytes; the E4M3 rows and their scales use the second half,
        // which nothing reads before Down zeroes its slices.
        uint8_t* xq = reinterpret_cast<uint8_t*>(out_accum) + size_t(M) * KIMI_ROUTED_HIDDEN * sizeof(__half);
        uint8_t* xs = xq + size_t(M) * KIMI_ROUTED_HIDDEN;
        constexpr size_t smem_f8 = sizeof(MoeFc1Fp8Bm80Smem);
        const void* fc1_f8 = reinterpret_cast<const void*>(moe_v7_fc1_2xc_fp8_bm80_kernel<COMPACT>);
        if (!ensure_moe_smem_optin(fc1_f8, smem_f8)) return false;
        moe_v7_quant_xwht_e4m3_kernel<<<pre_blocks, 256, 0, stream>>>(x_wht_f16, sign_meta, xq, xs, M);
        moe_v7_fc1_2xc_fp8_bm80_kernel<COMPACT><<<fc1_blocks, 512, smem_f8, stream>>>(
            xq, xs, sign_meta, moe_blobs, sc.sorted_tok, sc.tiles_fc1, sc.d_num_tiles,
            sc.d_work_ctrs, sc.down_pre_btab, MOE_V7_SUB_STRIDE_U32);
#endif
    } else
#if KIMI_PREFILL_ALPHA_ON_WEIGHTS
    if (sc.scale_block_accum) {
        moe_v7_fc1_2xc_prewht_bm80_kernel<COMPACT, true><<<fc1_blocks, 512, smem_pre, stream>>>(
            x_wht_f16, sign_meta, moe_blobs, sc.sorted_tok, sc.tiles_fc1, sc.d_num_tiles,
            sc.d_work_ctrs, sc.down_pre_btab, MOE_V7_SUB_STRIDE_U32);
    } else
#endif
    {
        moe_v7_fc1_2xc_prewht_bm80_kernel<COMPACT><<<fc1_blocks, 512, smem_pre, stream>>>(
            x_wht_f16, sign_meta, moe_blobs, sc.sorted_tok, sc.tiles_fc1, sc.d_num_tiles,
            sc.d_work_ctrs, sc.down_pre_btab, MOE_V7_SUB_STRIDE_U32);
    }
    // Zero-host-sync fail-closed fallback (exits on instruction 1 when sign_in_ok != 0):
    moe_v7_fc1_2xc_shx_bm80_kernel<COMPACT><<<fc1_blocks, 512, smem_fb, stream>>>(
        x_latent, moe_blobs, sc.sorted_tok, sc.tiles_fc1, sc.d_num_tiles,
        sc.d_work_ctrs, sc.down_pre_btab, MOE_V7_SUB_STRIDE_U32, &sign_meta->sign_in_ok);
    return true;
}

template <bool COMPACT>
static bool moe_prefill_v7_run(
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
    const MoeV7SignMeta* cached_sign_meta,
    uint32_t* sign_trace,
    uint32_t turbo_fp8)
{
    constexpr kimi::MoeLayout kLayout = COMPACT ? kimi::MoeLayout::Compact : kimi::MoeLayout::Full;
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
    const bool use_postwht_4pass = postwht_override != 0;
    const bool fused_pack = use_postwht_4pass && pass_cb && pass_cb->pack_postwht;
    uint32_t fused_ob_step = select_moe_down_ob_step(M, use_postwht_4pass, fused_pack);
    if (pass_cb != nullptr && pass_cb->ob_step_override != 0u) {
        fused_ob_step = pass_cb->ob_step_override;
    }

#if KIMI_PREFILL_DOWN_TWO_PASS
    const bool preserve_whole_pass = use_postwht_4pass && moe_down_two_pass_rows(M) &&
                                     !(pass_cb && pass_cb->legacy_per_pass_clipping);
    if (preserve_whole_pass && fused_ob_step != 14u && fused_ob_step != 28u) return false;
    const bool split = preserve_whole_pass && fused_ob_step == 14u;
#endif
    MoeDownPassSchedule pass_sched{};
    const uint32_t down_plan = pass_cb ? pass_cb->down_plan : uint32_t(MOE_DOWN_PLAN_AUTO);
    if (!build_down_pass_schedule(fused_ob_step, use_postwht_4pass, down_plan, pass_sched)) {
        return false;
    }

    const uintptr_t x_addr    = reinterpret_cast<uintptr_t>(x_latent);
    const uintptr_t o_addr    = reinterpret_cast<uintptr_t>(out_accum);
    const size_t    x_bytes   = size_t(M) * size_t(KIMI_ROUTED_HIDDEN) * sizeof(__nv_bfloat16);
    const size_t    o_bytes   = size_t(M) * size_t(KIMI_ROUTED_HIDDEN) * sizeof(float);
    const bool      no_alias  = ((o_addr + o_bytes) <= x_addr) || ((x_addr + x_bytes) <= o_addr);
    const bool want_prewht    = prewht_override != 0;
    const bool use_prewht_fc1 = want_prewht && no_alias && ((o_addr & 15u) == 0u);

    const uint32_t sb_max_cap   = L2_SB_MAX_CAP;
    const uint32_t sb_cap_512   = static_cast<uint32_t>((cap_rows_512 < uint64_t(sb_max_cap)) ? cap_rows_512 : uint64_t(sb_max_cap));
    const uint32_t fc1_bm       = use_prewht_fc1 ? 80u : select_moe_fc1_bm(M);
    const uint32_t down_bm      = use_postwht_4pass ? 80u : MOE_V7_BM;
    const uint32_t fc1_l2_share = 1u;
    const uint32_t work_ctrs_needed = use_postwht_4pass ? 32u + pass_sched.n_passes : 1u + pass_sched.n_passes;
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

#if KIMI_PREFILL_GROUP_PARALLEL
    if (!sc.group_part) return false;
    launch_group_stage({topk_ids, topk_gates, sc.sorted_tok, sc.sorted_gate, pair_loc_p,
                        sc.tiles_fc1, tiles_down, sbs_p, sc.d_num_tiles,
                        sb_cap_512, fc1_bm, down_bm, fc1_l2_share, sc.d_work_ctrs, work_ctrs_needed, M},
                       sc, stream);
#else
    moe_v7_group_hybrid_kernel<<<1, 256, 0, stream>>>(
        topk_ids, topk_gates, sc.sorted_tok, sc.sorted_gate, pair_loc_p,
        sc.tiles_fc1, tiles_down, sbs_p, sc.d_num_tiles,
        sb_cap_512, fc1_bm, down_bm, fc1_l2_share, sc.d_work_ctrs, work_ctrs_needed, M);
#endif
    if (use_prewht_fc1 || use_postwht_4pass) {
        if (cached_sign_meta != nullptr) {
            if (cudaMemcpyAsync(sign_meta, cached_sign_meta, sizeof(MoeV7SignMeta),
                                cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
                return false;
            }
        } else {
            if (!launch_moe_v7_verify_signs(moe_blobs, sign_meta, use_prewht_fc1, use_postwht_4pass, stream,
                                            kLayout)) {
                return false;
            }
        }
        if (!trace_sign_flags(sign_trace, sign_meta, stream)) return false;
    }

    uint32_t fc1_blocks = (M < 64u) ? 24u : 48u;
    if (use_prewht_fc1) {
        if (!launch_prewht_fc1<COMPACT>(x_latent, sign_meta, moe_blobs, out_accum, M, sc, fc1_blocks, turbo_fp8, stream))
            return false;
    } else if (fc1_bm == 40u) {
        constexpr size_t smem_b = sizeof(MoeFc1Bm40Smem);
        if (!ensure_moe_smem_optin(reinterpret_cast<const void*>(moe_v7_fc1_4xc_shx_bm40_kernel<COMPACT>), smem_b)) return false;
        moe_v7_fc1_4xc_shx_bm40_kernel<COMPACT><<<fc1_blocks, 512, smem_b, stream>>>(
            x_latent, moe_blobs, sc.sorted_tok, sc.tiles_fc1, sc.d_num_tiles,
            sc.d_work_ctrs, sc.down_pre_btab, MOE_V7_SUB_STRIDE_U32);
    } else {
        moe_v7_fc1_4xc_bm32_kernel<COMPACT><<<fc1_blocks, 512, 0, stream>>>(
            x_latent, moe_blobs, sc.sorted_tok, sc.tiles_fc1, sc.d_num_tiles,
            sc.d_work_ctrs, sc.down_pre_btab, MOE_V7_SUB_STRIDE_U32);
    }

#if KIMI_PREFILL_DOWN_TWO_PASS
    // The upper half can receive early contributions from tiles without a finite no-clip bound.
    // Zero both halves before the first pass. The second pass adds only the deferred tiles.
    // One word per BM80 tile after the launch counters (at most 896 + floor(1170 * 16 / 80)).
    static_assert(MOE_V7_DEFERRED_TILE_OFFSET + KIMI_EXPERTS + kDownSinglePassRows * KIMI_TOP_K / 80u <= MAX_WORK_CTRS);
    uint32_t* deferred = sc.d_work_ctrs + MOE_V7_DEFERRED_TILE_OFFSET;
    if (split && !ensure_moe_smem_optin(reinterpret_cast<const void*>(moe_v7_down_bm80_2ob_512_kernel<COMPACT, true>),
                                        sizeof(MoeDownPostWht512Smem))) return false;
#endif
    const uint32_t dn_blocks_1cta = (M < 64u) ? 24u : 48u;

    if (use_postwht_4pass) {
#if KIMI_PREFILL_DOWN_LOCAL_AGG
        if (!sc.down_agg || !sc.down_agg_mask) return false;
        if (!ensure_moe_smem_optin(reinterpret_cast<const void*>(moe_v7_down_bm80_local_agg_kernel<COMPACT>),
                                   sizeof(MoeDownLocalAggSmem))) {
            return false;
        }
#endif
#if !KIMI_PREFILL_DOWN_LOCAL_AGG || (KIMI_PREFILL_DOWN_TWO_PASS && KIMI_PREFILL_DOWN_TWO_PASS_CHECK)
        // The KIMI_PREFILL_DOWN_TWO_PASS_CHECK reference runs this kernel under KIMI_PREFILL_DOWN_LOCAL_AGG too.
        if (!ensure_moe_smem_optin(reinterpret_cast<const void*>(moe_v7_down_bm80_2ob_512_kernel<COMPACT>),
                                   sizeof(MoeDownPostWht512Smem))) {
            return false;
        }
#endif
    }
    constexpr size_t smem_b = sizeof(MoeDownSmemBtab4);
    if (!ensure_moe_smem_optin(reinterpret_cast<const void*>(moe_v7_down_bm128_fused_smem_btab_kernel<3, true, true, COMPACT>), smem_b)) return false;

    // By default every pass writes only its own [ob0, ob0 + ob_cnt) blocks, so zeroing each slice right before its Down
    // pass is exact and keeps the slice L2-resident; zero_whole_accum keeps the single memset as an A/B reference.
    const bool whole_memset = pass_cb && pass_cb->zero_whole_accum;
    if (whole_memset &&
        cudaMemsetAsync(out_accum, 0, size_t(M) * size_t(KIMI_ROUTED_HIDDEN) * sizeof(float), stream) != cudaSuccess) {
        return false;
    }

    if (pass_cb && pass_cb->on_fc1_done) {
        pass_cb->on_fc1_done(pass_cb->user, stream);
    }

#if KIMI_PREFILL_DOWN_TWO_PASS && KIMI_PREFILL_DOWN_TWO_PASS_CHECK
    if (split && !reference_down<COMPACT>(moe_blobs, M, sc, sign_meta, tiles_down, stream)) return false;
#endif
    const uint32_t* const fb_guard = use_postwht_4pass ? &sign_meta->sign_out_ok : nullptr;

    for (uint32_t pass = 0u; pass < pass_sched.n_passes; pass++) {
        const uint32_t ob0    = pass_sched.ob0[pass];
        const uint32_t ob_cnt = pass_sched.ob_cnt[pass];
        uint32_t* wctr        = sc.d_work_ctrs + 1u + pass;
        uint32_t* wctr_fb     = use_postwht_4pass ? (sc.d_work_ctrs + 32u + pass) : wctr;
        const uint32_t cvt_blocks = (M * (ob_cnt << 5u) + 255u) / 256u;

        if (!whole_memset) {
#if KIMI_PREFILL_DOWN_TWO_PASS
            // A split pass pair zeroes all 28 blocks before its first pass (the deferred tiles add into the upper
            // half in the second); KIMI_PREFILL_DOWN_LOCAL_AGG writes every other post-WHT slice whole.
            uint32_t zero_cnt = split ? (pass == 0u ? 28u : 0u) : ob_cnt;
#if KIMI_PREFILL_DOWN_LOCAL_AGG
            if (use_postwht_4pass && !split) zero_cnt = 0u;
#endif
            if (zero_cnt != 0u) {
                const uint32_t blocks = (M * (zero_cnt << 5u) + 255u) / 256u;
                moe_v7_zero_slice_kernel<<<blocks, 256, 0, stream>>>(out_accum, M, ob0, zero_cnt);
            }
#else
#if KIMI_PREFILL_DOWN_LOCAL_AGG
            if (!use_postwht_4pass)
#endif
            moe_v7_zero_slice_kernel<<<cvt_blocks, 256, 0, stream>>>(out_accum, M, ob0, ob_cnt);
#endif
        }
        if (use_postwht_4pass) {
            // KIMI_PREFILL_DOWN_TWO_PASS split passes (512..1170 rows) always run the dual-OB kernel with its deferred
            // upper half, also under KIMI_PREFILL_DOWN_LOCAL_AGG; every other post-WHT pass uses the selected Down.
            constexpr size_t smem_pw = sizeof(MoeDownPostWht512Smem);
            const uint32_t wht_blocks = (M * ob_cnt + 7u) >> 3u;
#if KIMI_PREFILL_DOWN_TWO_PASS
            if (split) {
                moe_v7_down_bm80_2ob_512_kernel<COMPACT, true><<<dn_blocks_1cta, 512, smem_pw, stream>>>(
                    sc.down_pre_btab, MOE_V7_SUB_STRIDE_U32, moe_blobs, sign_meta, sc.sorted_tok, sc.sorted_gate,
                    tiles_down, sc.d_num_tiles, ob0, ob_cnt, out_accum, wctr, deferred);
                moe_v7_i32_to_f32_wht_kernel<<<wht_blocks, 256, 0, stream>>>(
                    out_accum, sign_meta, M, ob0, ob_cnt, fused_pack ? 1u : 0u);
            } else
#endif
            {
#if KIMI_PREFILL_DOWN_LOCAL_AGG
                (void)smem_pw;
                (void)wctr;
                const uint32_t n_shards = (dn_blocks_1cta >= ob_cnt) ? (dn_blocks_1cta / ob_cnt) : 1u;
                constexpr size_t smem_agg = sizeof(MoeDownLocalAggSmem);
                dim3 g_agg(n_shards, ob_cnt);
                moe_v7_down_bm80_local_agg_kernel<COMPACT><<<g_agg, 256, smem_agg, stream>>>(
                    sc.down_pre_btab, MOE_V7_SUB_STRIDE_U32, moe_blobs, sign_meta,
                    sc.sorted_tok, sc.sorted_gate, tiles_down, sc.d_num_tiles,
                    ob0, M, sc.down_agg, sc.down_agg_mask);
                moe_v7_reduce_shards_kernel<<<wht_blocks, 256, 0, stream>>>(
                    sc.down_agg, sc.down_agg_mask, sign_meta, out_accum,
                    M, ob0, ob_cnt, n_shards, fused_pack ? 1u : 0u);
#else
                moe_v7_down_bm80_2ob_512_kernel<COMPACT><<<dn_blocks_1cta, 512, smem_pw, stream>>>(
                    sc.down_pre_btab, MOE_V7_SUB_STRIDE_U32, moe_blobs, sign_meta,
                    sc.sorted_tok, sc.sorted_gate, tiles_down, sc.d_num_tiles, ob0, ob_cnt, out_accum, wctr);
                moe_v7_i32_to_f32_wht_kernel<<<wht_blocks, 256, 0, stream>>>(
                    out_accum, sign_meta, M, ob0, ob_cnt, fused_pack ? 1u : 0u);
#endif
            }
        }

        moe_v7_down_bm128_fused_smem_btab_kernel<3, true, true, COMPACT><<<dn_blocks_1cta, 256, smem_b, stream>>>(
            sc.down_pre_btab, MOE_V7_SUB_STRIDE_U32, moe_blobs, sc.sorted_tok, sc.sorted_gate,
            tiles_down, sc.d_num_tiles, ob0, ob_cnt, out_accum, wctr_fb, fb_guard);

        if (fused_pack) {
#if KIMI_PREFILL_DOWN_TWO_PASS && KIMI_PREFILL_DOWN_TWO_PASS_CHECK
            if (split) compare_down_slice<<<cvt_blocks, 256, 0, stream>>>(
                out_accum, sc.down_reference, sign_meta, true, M, ob0, sc.down_mismatches);
#endif
            // The slice still holds Q14.17 (either path); the consumer finalizes it straight into staging.
            pass_cb->pack_postwht(pass_cb->user, pass, pass_sched.n_passes, ob0, ob_cnt, sign_meta, stream);
            continue;
        }
        moe_v7_i32_to_f32_inplace_kernel<<<cvt_blocks, 256, 0, stream>>>(
            out_accum, M, ob0, ob_cnt, fb_guard);
#if KIMI_PREFILL_DOWN_TWO_PASS && KIMI_PREFILL_DOWN_TWO_PASS_CHECK
        if (split) compare_down_slice<<<cvt_blocks, 256, 0, stream>>>(
            out_accum, sc.down_reference, sign_meta, false, M, ob0, sc.down_mismatches);
#endif
        if (pass_cb && pass_cb->on_pass_done) {
            pass_cb->on_pass_done(pass_cb->user, pass, pass_sched.n_passes, ob0, ob_cnt, stream);
        }
    }
#if KIMI_PREFILL_DOWN_TWO_PASS && KIMI_PREFILL_DOWN_TWO_PASS_CHECK
    if (split) sc.down_values_checked += uint64_t(M) * KIMI_ROUTED_HIDDEN;
#endif
    if (sign_meta && !trace_sign_flags(sign_trace ? sign_trace + 2u : nullptr, sign_meta, stream)) return false;

    return cudaGetLastError() == cudaSuccess;
}

#if KIMI_PREFILL_SUPERCHUNK
namespace {
__global__ void expand_slice_flags(MoeV7SignMeta* meta, uint32_t all) {
    meta->sign_in_ok = meta->sign_in_ok ? all : 0u;
    meta->sign_out_ok = meta->sign_out_ok ? all : 0u;
}

template <bool COMPACT>
bool run_super(const __nv_bfloat16* x, const uint32_t* ids, const float* gates, const uint8_t* blobs,
               float* out, uint32_t m, SuperStorage& w, cudaStream_t st, const MoeV7SignMeta* cached,
               uint32_t* trace) {
    constexpr auto layout = COMPACT ? kimi::MoeLayout::Compact : kimi::MoeLayout::Full;
    if (cached) {
        if (cudaMemcpyAsync(&w.meta, cached, sizeof(w.meta), cudaMemcpyDeviceToDevice, st) != cudaSuccess)
            return false;
    } else if (!launch_moe_v7_verify_signs(blobs, &w.meta, true, true, st, layout)) return false;
    const uint32_t all = (1u << (m / MOE_V7_MAX_M)) - 1u;
    expand_slice_flags<<<1, 1, 0, st>>>(&w.meta, all);
    if (!trace_sign_flags(trace, &w.meta, st)) return false;
    auto* transformed = reinterpret_cast<__half*>(out);
    moe_v7_pre_wht128_kernel<<<m * 28u / 8u, 256, 0, st>>>(x, &w.meta, transformed, m, true);

    // Pack separately by input arithmetic. Both lists share the Down tiles, sorted
    // pairs and btab, with the second group appending at the first group's ends.
    for (uint32_t group = 0; group < 2; ++group) {
        moe_v7_group_hybrid_kernel<<<1, 256, 0, st>>>(
            ids, gates, w.sorted_tok, w.sorted_gate, nullptr, w.fc1 + group * kClassTiles, w.down,
            nullptr, w.counts + group * 4, 0, 80, 80, 1, w.counters, group ? 0u : 36u, m,
            &w.meta, group ? w.counts : nullptr);
    }
    const size_t fast = sizeof(MoeFc1PreWhtBm80Smem), fb = sizeof(MoeFc1Bm80Smem);
    const size_t down = sizeof(MoeDownPostWht512Smem), down_fb = sizeof(MoeDownSmemBtab4);
    if (!ensure_moe_smem_optin(reinterpret_cast<const void*>(moe_v7_fc1_2xc_prewht_bm80_kernel<COMPACT>), fast) ||
        !ensure_moe_smem_optin(reinterpret_cast<const void*>(moe_v7_fc1_2xc_shx_bm80_kernel<COMPACT>), fb) ||
        !ensure_moe_smem_optin(reinterpret_cast<const void*>(moe_v7_down_bm80_2ob_512_kernel<COMPACT>), down) ||
        !ensure_moe_smem_optin(reinterpret_cast<const void*>(moe_v7_down_bm128_fused_smem_btab_kernel<3,true,true,COMPACT>),
                               down_fb)) return false;
    moe_v7_fc1_2xc_prewht_bm80_kernel<COMPACT><<<48, 512, fast, st>>>(
        transformed, &w.meta, blobs, w.sorted_tok, w.fc1, w.counts, w.counters, w.btab, kSuperSubStride);
    moe_v7_fc1_2xc_shx_bm80_kernel<COMPACT><<<48, 512, fb, st>>>(
        x, blobs, w.sorted_tok, w.fc1 + kClassTiles, w.counts + 4, w.counters + 1, w.btab, kSuperSubStride);
    MoeDownPassSchedule plan{};
    if (!build_down_pass_schedule(select_moe_down_ob_step(MOE_V7_MAX_M, true, false), true, MOE_DOWN_PLAN_AUTO, plan))
        return false;
    for (uint32_t pass = 0; pass < plan.n_passes; ++pass) {
        const uint32_t ob = plan.ob0[pass], n = plan.ob_cnt[pass], blocks = m * n / 8u;
        moe_v7_zero_slice_kernel<<<blocks, 256, 0, st>>>(out, m, ob, n);
        moe_v7_down_bm80_2ob_512_kernel<COMPACT><<<48, 512, down, st>>>(
            w.btab, kSuperSubStride, blobs, &w.meta, w.sorted_tok, w.sorted_gate, w.down, w.counts + 4,
            ob, n, out, w.counters + 2 + pass,
#if KIMI_PREFILL_DOWN_TWO_PASS
            nullptr,
#endif
            true);
        moe_v7_i32_to_f32_wht_kernel<<<blocks, 256, 0, st>>>(out, &w.meta, m, ob, n, 0u, true);
        moe_v7_down_bm128_fused_smem_btab_kernel<3,true,true,COMPACT><<<48, 256, down_fb, st>>>(
            w.btab, kSuperSubStride, blobs, w.sorted_tok, w.sorted_gate, w.down, w.counts + 4, ob, n,
            out, w.counters + 32 + pass, &w.meta.sign_out_ok, all);
        moe_v7_i32_to_f32_inplace_kernel<<<blocks, 256, 0, st>>>(out, m, ob, n, &w.meta.sign_out_ok, true);
    }
    return trace_sign_flags(trace ? trace + 2 : nullptr, &w.meta, st) && cudaGetLastError() == cudaSuccess;
}

#if KIMI_PREFILL_SUPERCHUNK_CHECK
__global__ void compare_super_slice(const uint32_t* actual, const uint32_t* reference, uint32_t n,
                                    const uint32_t* trace, const uint32_t* ref_trace,
                                    uint32_t slice, unsigned long long* diffs) {
    uint32_t bad = 0;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        bad += actual[i] != reference[i];
    if (blockIdx.x == 0 && threadIdx.x < 4)
        bad += ((trace[threadIdx.x] >> slice) & 1u) != ref_trace[threadIdx.x];
    bad = __reduce_add_sync(0xffffffffu, bad);
    if ((threadIdx.x & 31u) == 0u && bad) atomicAdd(diffs, static_cast<unsigned long long>(bad));
}

static bool check_super(const __nv_bfloat16* x, const uint32_t* ids, const float* gates, const uint8_t* blobs,
                        float* out, uint32_t m, MoeV7Scratch& sc, cudaStream_t st, float* ext, uint32_t cap,
                        const MoeV7SignMeta* cached, kimi::MoeLayout layout, const uint32_t* trace) {
    auto& w = *static_cast<SuperStorage*>(sc.super_storage);
    if (cudaMemsetAsync(&w.mismatches, 0, sizeof(w.mismatches), st) != cudaSuccess) return false;
    for (uint32_t r = 0; r < m; r += MOE_V7_MAX_M) {
        const size_t off = size_t(r) * KIMI_ROUTED_HIDDEN;
        if (!launch_moe_prefill_v7(x + off, ids + r * KIMI_TOP_K, gates + r * KIMI_TOP_K, blobs,
                                   w.reference, MOE_V7_MAX_M, sc, st, ext, cap, nullptr, 1, 1, cached,
                                   layout, w.reference_trace)) return false;
        compare_super_slice<<<128, 256, 0, st>>>(reinterpret_cast<uint32_t*>(out + off),
            reinterpret_cast<uint32_t*>(w.reference), MOE_V7_MAX_M * KIMI_ROUTED_HIDDEN,
            trace, w.reference_trace, r / MOE_V7_MAX_M, &w.mismatches);
    }
    unsigned long long bad = 0;
    if (cudaMemcpyAsync(&bad, &w.mismatches, sizeof(bad), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess) return false;
    sc.super_diffs += bad;
    ++sc.super_checks;
    return true;
}
#endif
} // namespace
#endif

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
    const MoeV7SignMeta* cached_sign_meta,
    kimi::MoeLayout layout,
    uint32_t* sign_trace,
    uint32_t turbo_fp8)
{
    if (turbo_fp8 != 0u && turbo_fp8 != uint32_t(KIMI_TURBO_PREFILL_FP8)) return false;  // not compiled in
#if KIMI_PREFILL_SUPERCHUNK
    if (M > MOE_V7_MAX_M) {
        if (M > MOE_V7_SUPER_M || M % MOE_V7_MAX_M || !sc.super_storage || pass_cb || turbo_fp8 != 0u ||
            !prewht_override || !postwht_override || !x_latent || !topk_ids || !topk_gates ||
            !moe_blobs || !out_accum) return false;
        const uintptr_t x = reinterpret_cast<uintptr_t>(x_latent), o = reinterpret_cast<uintptr_t>(out_accum);
        if ((o & 15u) || (x < o + size_t(M) * KIMI_ROUTED_HIDDEN * sizeof(float) &&
                           o < x + size_t(M) * KIMI_ROUTED_HIDDEN * sizeof(__nv_bfloat16))) return false;
        auto& w = *static_cast<SuperStorage*>(sc.super_storage);
#if KIMI_PREFILL_SUPERCHUNK_CHECK
        if (!sign_trace) sign_trace = w.actual_trace;
#endif
        const auto run = layout == kimi::MoeLayout::Compact ? run_super<true> : run_super<false>;
        if (!run(x_latent, topk_ids, topk_gates, moe_blobs, out_accum, M, w, stream, cached_sign_meta,
                 sign_trace)) return false;
#if KIMI_PREFILL_SUPERCHUNK_CHECK
        return check_super(x_latent, topk_ids, topk_gates, moe_blobs, out_accum, M, sc, stream,
                           ext_tile_out, ext_tile_out_cap_rows, cached_sign_meta, layout, sign_trace);
#else
        return true;
#endif
    }
#endif
    if (layout == kimi::MoeLayout::Compact) {
        return moe_prefill_v7_run<true>(x_latent, topk_ids, topk_gates, moe_blobs, out_accum, M, sc, stream,
                                        ext_tile_out, ext_tile_out_cap_rows, pass_cb, prewht_override,
                                        postwht_override, cached_sign_meta, sign_trace, turbo_fp8);
    }
    return moe_prefill_v7_run<false>(x_latent, topk_ids, topk_gates, moe_blobs, out_accum, M, sc, stream,
                                     ext_tile_out, ext_tile_out_cap_rows, pass_cb, prewht_override,
                                     postwht_override, cached_sign_meta, sign_trace, turbo_fp8);
}

uint32_t moe_prefill_v7_turbo_fp8_variant() {
    return uint32_t(KIMI_TURBO_PREFILL_FP8);
}

#if KIMI_PREFILL_GROUP_PARALLEL
void moe_v7_set_group_form(MoeV7GroupForm form) {
    g_group_form = form;
}

bool launch_moe_v7_group_only(const uint32_t* topk_ids, const float* topk_gates, uint32_t M, MoeV7Scratch& sc,
                              uint32_t ext_tile_out_cap_rows, int prewht_override, int postwht_override,
                              MoeV7GroupForm form, cudaStream_t stream)
{
    if (M == 0u || M > MOE_V7_MAX_M || !topk_ids || !topk_gates || !sc.sorted_tok || !sc.sorted_gate ||
        !sc.pair_loc || !sc.tiles || !sc.tiles_fc1 || !sc.sbs || !sc.d_num_tiles || !sc.d_work_ctrs ||
        !sc.group_part) {
        return false;
    }
    const bool use_ext = uint64_t(ext_tile_out_cap_rows) * 7ull >= uint64_t(MOE_V7_BM);
    const uint64_t cap_rows_512 = use_ext ? uint64_t(ext_tile_out_cap_rows) * 7ull : uint64_t(sc.tile_out_rows);
    if ((!use_ext && !sc.tile_out) || cap_rows_512 < uint64_t(MOE_V7_BM)) return false;
    const bool use_postwht_4pass = postwht_override != 0;
    MoeDownPassSchedule pass_sched{};
    if (!build_down_pass_schedule(select_moe_down_ob_step(M, use_postwht_4pass, false), use_postwht_4pass,
                                  MOE_DOWN_PLAN_AUTO, pass_sched)) {
        return false;
    }
    const bool use_prewht_fc1 = prewht_override != 0;
    GroupStageArgs g{};
    g.topk_ids           = topk_ids;
    g.topk_gates         = topk_gates;
    g.sorted_tok         = sc.sorted_tok;
    g.sorted_gate        = sc.sorted_gate;
    g.pair_loc           = use_postwht_4pass ? nullptr : sc.pair_loc;
    g.tiles32            = sc.tiles_fc1;
    g.tiles_down         = use_postwht_4pass ? reinterpret_cast<MoeV7Tile*>(sc.pair_loc) : sc.tiles;
    g.sbs                = use_postwht_4pass ? nullptr : sc.sbs;
    g.counts             = sc.d_num_tiles;
    g.sb_cap_rows        = static_cast<uint32_t>(cap_rows_512 < uint64_t(L2_SB_MAX_CAP) ? cap_rows_512
                                                                                        : uint64_t(L2_SB_MAX_CAP));
    g.fc1_bm             = use_prewht_fc1 ? 80u : select_moe_fc1_bm(M);
    g.down_bm            = use_postwht_4pass ? 80u : MOE_V7_BM;
    g.fc1_l2_share       = 1u;
    g.work_ctrs          = sc.d_work_ctrs;
    g.work_ctrs_to_clear = use_postwht_4pass ? 32u + pass_sched.n_passes : 1u + pass_sched.n_passes;
    g.M                  = M;
    if (form == MOE_V7_GROUP_SERIAL) {
        launch_group_serial(g, stream);
    } else {
        launch_group_parallel(g, sc.group_part, stream);
    }
    return cudaPeekAtLastError() == cudaSuccess;
}
#endif

#if KIMI_PREFILL_GROUP_PARALLEL_CHECK
bool moe_v7_group_check_report(uint32_t rank, const char* why, bool force, cudaStream_t stream) {
    static constexpr unsigned long long kReportEvery = 64ull;
    static unsigned long long reports = 0ull, last_bad = ~0ull;
    static const char* const kField[GROUP_FIELD_N] = {
        "counts", "fc1_tiles", "down_tiles", "super_batches", "lists", "gates", "pair_loc"};
    GroupCheckCounters h{};
    if (cudaStreamSynchronize(stream) != cudaSuccess ||
        cudaMemcpyFromSymbol(&h, g_group_check, sizeof(h)) != cudaSuccess) {
        std::fprintf(stderr, "[group-check] r%u %s: counters unavailable\n", rank, why);
        return false;
    }
    if (!force) reports++;
    if (!force && reports != 1ull && h.bad_words == last_bad && (reports % kReportEvery) != 0ull) return true;
    std::fprintf(stderr, "[group-check] r%u %s chunks=%llu calls=%llu words=%llu mismatch_words=%llu "
                 "mismatch_calls=%llu order_only_words=%llu", rank, why, reports, h.calls, h.words, h.bad_words,
                 h.bad_calls, h.order_words);
    if (h.bad_calls != 0ull) {
        const uint32_t f = h.first_field & 7u;
        std::fprintf(stderr, " first: field=%s form=%s index=%u M=%u", f < GROUP_FIELD_N ? kField[f] : "?",
                     (h.first_field >> 3u) ? "multi-CTA" : "single-CTA", h.first_index, h.first_m);
    }
    std::fprintf(stderr, "\n");
    last_bad = h.bad_words;
    return true;
}
#endif

}  // namespace kimi_v7
