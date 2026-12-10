#pragma once
// kimi_kda_tree_dfs.cuh — one-wave 48-CTA depth-first Tree-KDA with fused o_norm epilogue.
// Included at the end of kimi_kda_tree.cuh (uses tree_silu and the kimi_kernels.cuh constants).
//
// Grid (3 value slices, 16 heads) = 48 CTAs = one CTA per GB10 SM. Slice widths are 43/43/42
// value columns. Thread (warp w, lane l) owns k-rows 32w..32w+31 of two value columns:
//   chain A: v0 + l        (always valid)
//   chain B: v0 + 32 + l   (valid while l < width - 32)
// The per-column arithmetic (32-row FMA chain per warp, left-associated 4-warp sum, identical
// conv / norm / decay expressions) matches tree_forward exactly, so every output is bit-identical.
//
// Tree walk: a single-thread scheduler emits a depth-first op list. Leaf children are stepped
// non-destructively (the decayed state is recomputed from the parent registers instead of being
// stored), so a parent state only needs a checkpoint when it has two or more internal children.
// With leaves excluded, a node that holds a checkpoint while a second one is live needs >= 11
// nodes in its subtree, so a third live checkpoint needs >= 23 > KIMI_MAX_DECODE_M nodes: two
// SMEM slots make every node state computed exactly once. The committed root is re-read from
// global memory (L2) and needs no slot. With fewer slots the scheduler falls back to replaying
// the path from the root, which is slower but still exact.
//
// Phase 1 (conv + SiLU + L2 norm + decay) batches the per-node block reductions: one barrier
// pair for all nodes instead of five barriers per node, with every reduction kept in the same
// lane/warp order as tree_forward.
//
// Linear chains (KIMI_KDA_LINEAR_FAST=1, the default): when every row's parent is the previous row,
// warp 0 detects it with one vote and writes the op list the scheduler produces for a chain
// (EMIT 0, ..., EMIT M-1) instead of running the scheduler. Same ops, so the same bits.
// KIMI_KDA_LINEAR_FAST_CHECK=1 (requires the switch) also runs the scheduler on chains and counts
// differing op lists ("[kda-linear-check]" lines, src/engine_batch.cu).
#ifndef KIMI_KDA_LINEAR_FAST
#define KIMI_KDA_LINEAR_FAST 1
#endif
#ifndef KIMI_KDA_LINEAR_FAST_CHECK
#define KIMI_KDA_LINEAR_FAST_CHECK 0
#endif
static_assert((KIMI_KDA_LINEAR_FAST) == 0 || (KIMI_KDA_LINEAR_FAST) == 1, "KIMI_KDA_LINEAR_FAST must be 0 or 1");
static_assert((KIMI_KDA_LINEAR_FAST_CHECK) == 0 || (KIMI_KDA_LINEAR_FAST_CHECK) == 1,
              "KIMI_KDA_LINEAR_FAST_CHECK must be 0 or 1");
static_assert((KIMI_KDA_LINEAR_FAST_CHECK) == 0 || (KIMI_KDA_LINEAR_FAST) == 1,
              "KIMI_KDA_LINEAR_FAST_CHECK requires KIMI_KDA_LINEAR_FAST=1");

namespace kimi::kda_detail {

static constexpr uint32_t DFS_VSLICES     = 3u;
static constexpr uint32_t DFS_VW          = 43u;
static constexpr uint32_t DFS_MAX_SLOTS   = 2u;
static constexpr uint32_t DFS_SLOT_FLOATS = 32u * KIMI_HEAD_DIM + 32u * 4u * 16u;  // chain A + chain B lanes < 16
static constexpr uint32_t DFS_MAX_OPS     = 192u;
static constexpr uint32_t DFS_ROOT        = KIMI_MAX_DECODE_M;  // virtual node = committed state
static_assert(DFS_VSLICES * DFS_VW >= KIMI_HEAD_DIM && (DFS_VSLICES - 1u) * DFS_VW < KIMI_HEAD_DIM,
              "three slices must tile the 128 value columns");
static_assert(DFS_VW > 32u && DFS_VW - 32u <= 16u, "chain B must fit the 16-lane checkpoint layout");
static_assert(KIMI_MAX_DECODE_M <= 16u, "op encoding stores node ids in 4 bits");

enum : uint32_t {
    DFS_OP_STEP = 0u,     // destructive step, no output (path replay)
    DFS_OP_EMIT = 1u,     // destructive step + y output
    DFS_OP_LEAF = 2u,     // non-destructive step + y output (registers keep the parent state)
    DFS_OP_SAVE = 3u,     // registers -> checkpoint slot
    DFS_OP_RESTORE = 4u,  // checkpoint slot -> registers
    DFS_OP_ROOT = 5u,     // committed root (global) -> registers
};
static constexpr uint8_t DFS_SLOT_NONE   = 0xFFu;
static constexpr uint8_t DFS_SLOT_ROOT   = 0xFEu;
static constexpr uint8_t DFS_SLOT_RECOMP = 0xFDu;

__host__ __device__ constexpr size_t dfs_smem_bytes(uint32_t slots) {
    return size_t(slots) * DFS_SLOT_FLOATS * sizeof(float);
}

// The loaded function holds the opt-in for its own CUDA context.
template <typename Kernel>
inline uint32_t dfs_checkpoint_slots(Kernel kernel) {
    constexpr int bytes = int(dfs_smem_bytes(DFS_MAX_SLOTS));
    cudaFuncAttributes attr{};
    if (cudaFuncGetAttributes(&attr, kernel) != cudaSuccess) return 0u;
    if (attr.maxDynamicSharedSizeBytes >= bytes) return DFS_MAX_SLOTS;
    if (cudaPeekAtLastError() != cudaSuccess) return 0u;  // preserve a prior launch error
    const cudaError_t err = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    if (err == cudaSuccess) return DFS_MAX_SLOTS;
    if (err == cudaErrorInvalidValue || err == cudaErrorNotSupported) (void)cudaGetLastError();
    return 0u;
}

struct KdaTreeIo {
    const __nv_bfloat16* q_raw;
    const __nv_bfloat16* k_raw;
    const __nv_bfloat16* v_raw;
    const __nv_bfloat16* fb_raw;
    const __nv_bfloat16* b_raw;
    const __nv_bfloat16* conv_q;
    const __nv_bfloat16* conv_k;
    const __nv_bfloat16* conv_v;
    const float* dt_bias;
    const float* a_log;
    const __nv_bfloat16* hist_q;
    const __nv_bfloat16* hist_k;
    const __nv_bfloat16* hist_v;
    const float* state;              // [16, 128, 128] committed root (read-only)
    float* tree_log;                 // optional [M, 16, 388]
    __nv_bfloat16* conv_tree_hist;   // optional [M, 9 * 2048]
    float* y_f32;                    // [M, 2048]
    const int32_t* parents;          // nullptr = linear chain
};

struct KdaTreeOut {
    const __nv_bfloat16* g_raw;
    const __nv_bfloat16* o_norm;
    __nv_bfloat16* out_bf16;
    uint8_t* out_fp8;                // optional
    uint8_t* out_fp8_scales;         // optional
};

struct DfsBuild {
    uint32_t kids[KIMI_MAX_DECODE_M + 1];
    uint32_t size[KIMI_MAX_DECODE_M + 1];
    uint32_t rem[KIMI_MAX_DECODE_M + 1];
    uint8_t  node[KIMI_MAX_DECODE_M + 1];
    uint8_t  slot[KIMI_MAX_DECODE_M + 1];
    uint8_t  dirty[KIMI_MAX_DECODE_M + 1];
    uint8_t  path[KIMI_MAX_DECODE_M];
};

struct DfsShared {
    float    q[KIMI_MAX_DECODE_M][KIMI_HEAD_DIM];
    float    k[KIMI_MAX_DECODE_M][KIMI_HEAD_DIM];
    float    dec[KIMI_MAX_DECODE_M][KIMI_HEAD_DIM];
    float    v[KIMI_MAX_DECODE_M][64];
    float    part[4][64];
    float    y[4][64];
    float    red_q[KIMI_MAX_DECODE_M][4];
    float    red_k[KIMI_MAX_DECODE_M][4];
    float    q_inv[KIMI_MAX_DECODE_M];
    float    k_inv[KIMI_MAX_DECODE_M];
    float    rate[KIMI_MAX_DECODE_M];
    float    onorm_red[4];
    float    onorm_inv;
    int32_t  par[KIMI_MAX_DECODE_M];
    uint32_t n_ops;
    uint32_t last;
    DfsBuild b;
    uint8_t  ops[DFS_MAX_OPS];
};

// ---------------------------------------------------------------------------------------------
// Scheduler (one thread)
// ---------------------------------------------------------------------------------------------
template <typename SharedT>
__device__ __forceinline__ void dfs_push_op(SharedT& sm, uint32_t& n, uint32_t kind, uint32_t x) {
    if (n < DFS_MAX_OPS) sm.ops[n] = static_cast<uint8_t>((kind << 4u) | x);
    n++;
}

// Leaves first (non-destructive), then internal children by ascending subtree size, so the
// heaviest subtree is visited last and never needs its parent restored.
__device__ __forceinline__ uint32_t dfs_pick(uint32_t rem, const DfsBuild& b) {
    uint32_t best = 0u, best_key = 0xFFFFFFFFu;
    for (uint32_t m = rem; m; m &= m - 1u) {
        const uint32_t c = uint32_t(__ffs(int(m))) - 1u;
        const uint32_t key = b.kids[c] ? b.size[c] : 0u;
        if (key < best_key) { best_key = key; best = c; }
    }
    return best;
}

template <typename SharedT>
__device__ __forceinline__ void dfs_restore_ops(SharedT& sm, uint32_t& n, uint32_t u, uint8_t slot) {
    if (slot == DFS_SLOT_ROOT) { dfs_push_op(sm, n, DFS_OP_ROOT, 0u); return; }
    if (slot < DFS_MAX_SLOTS)  { dfs_push_op(sm, n, DFS_OP_RESTORE, slot); return; }
    uint32_t len = 0u;  // DFS_SLOT_RECOMP: replay committed root -> u without outputs
    for (int32_t c = int32_t(u); c >= 0; c = sm.par[c]) sm.b.path[len++] = static_cast<uint8_t>(c);
    dfs_push_op(sm, n, DFS_OP_ROOT, 0u);
    while (len) dfs_push_op(sm, n, DFS_OP_STEP, sm.b.path[--len]);
}

// Worst case (0 slots, M = 16) is < 110 ops: 16 outputs plus <= 7 replays of <= 13 ops each.
template <typename SharedT>
__device__ __forceinline__ void dfs_build_schedule(SharedT& sm, uint32_t M, uint32_t nslots) {
    DfsBuild& b = sm.b;
    for (uint32_t u = 0u; u <= DFS_ROOT; u++) { b.kids[u] = 0u; b.size[u] = 1u; }
    for (uint32_t r = 0u; r < M; r++) {
        const int32_t p = sm.par[r];
        b.kids[p < 0 ? DFS_ROOT : uint32_t(p)] |= 1u << r;
    }
    for (uint32_t r = M; r-- > 0u;) {
        const int32_t p = sm.par[r];
        b.size[p < 0 ? DFS_ROOT : uint32_t(p)] += b.size[r];
    }
    uint32_t n = 0u, sp = 1u, free_slots = (1u << nslots) - 1u;
    b.node[0] = static_cast<uint8_t>(DFS_ROOT);
    b.rem[0] = b.kids[DFS_ROOT];
    b.slot[0] = DFS_SLOT_NONE;
    b.dirty[0] = 0u;
    while (sp) {
        const uint32_t f = sp - 1u, u = b.node[f];
        if (!b.rem[f]) { sp--; continue; }
        const uint32_t c = dfs_pick(b.rem[f], b);
        b.rem[f] &= ~(1u << c);
        const bool last = (b.rem[f] == 0u), leaf = (b.kids[c] == 0u);
        if (b.dirty[f]) {
            dfs_restore_ops(sm, n, u, b.slot[f]);
            b.dirty[f] = 0u;
            if (last && b.slot[f] < DFS_MAX_SLOTS) {
                free_slots |= 1u << b.slot[f];
                b.slot[f] = DFS_SLOT_NONE;
            }
        }
        if (leaf && !last) { dfs_push_op(sm, n, DFS_OP_LEAF, c); continue; }
        if (!last) {
            if (b.slot[f] == DFS_SLOT_NONE) {
                if (u == DFS_ROOT) {
                    b.slot[f] = DFS_SLOT_ROOT;
                } else if (free_slots) {
                    const uint32_t s = uint32_t(__ffs(int(free_slots))) - 1u;
                    free_slots &= ~(1u << s);
                    b.slot[f] = static_cast<uint8_t>(s);
                    dfs_push_op(sm, n, DFS_OP_SAVE, s);
                } else {
                    b.slot[f] = DFS_SLOT_RECOMP;
                }
            }
            b.dirty[f] = 1u;
        }
        dfs_push_op(sm, n, DFS_OP_EMIT, c);
        if (!leaf) {
            b.node[sp] = static_cast<uint8_t>(c);
            b.rem[sp] = b.kids[c];
            b.slot[sp] = DFS_SLOT_NONE;
            b.dirty[sp] = 0u;
            sp++;
        }
    }
    sm.n_ops = (n < DFS_MAX_OPS) ? n : DFS_MAX_OPS;
}

// Schedule forms: the scheduler on thread 0, the chain fast path, or both with a comparison.
enum : uint32_t { DFS_SCHED_BUILD = 0u, DFS_SCHED_LINEAR = 1u, DFS_SCHED_CHECK = 2u };
static constexpr uint32_t DFS_SCHED_DEFAULT =
    KIMI_KDA_LINEAR_FAST_CHECK ? DFS_SCHED_CHECK : (KIMI_KDA_LINEAR_FAST ? DFS_SCHED_LINEAR : DFS_SCHED_BUILD);

// Warp 0: true when rows 1..M-1 each hang off the previous row (row 0 always hangs off the root).
template <typename SharedT>
__device__ __forceinline__ bool dfs_is_chain(const SharedT& sm, uint32_t M) {
    const uint32_t lane = threadIdx.x & 31u;
    const bool link = (lane == 0u) || (lane >= M) || (sm.par[lane] == int32_t(lane) - 1);
    return __all_sync(0xFFFFFFFFu, link);
}

// Warp 0: the scheduler's op list for a chain. Each node is its parent's only (last) child, so the
// scheduler emits every node destructively in row order and never saves, restores or replays.
template <typename SharedT>
__device__ __forceinline__ void dfs_emit_chain(SharedT& sm, uint32_t M) {
    const uint32_t lane = threadIdx.x & 31u;
    if (lane < M) sm.ops[lane] = static_cast<uint8_t>((DFS_OP_EMIT << 4u) | lane);
    if (lane == 0u) sm.n_ops = M;
}

#if KIMI_KDA_LINEAR_FAST_CHECK
// Check build counters ([0] schedules (CTA 0 of each launch), [1] chains among them, [2] CTAs whose
// scheduler output differs from the chain op list), one set per translation unit.
static __device__ unsigned long long g_dfs_linear_check[4];

static inline bool dfs_linear_check_read(unsigned long long* out) {
    return cudaMemcpyFromSymbol(out, g_dfs_linear_check, sizeof(g_dfs_linear_check)) == cudaSuccess;
}
#endif

// Warp 0: the scheduler, then on a chain the comparison with the chain op list, which is then used.
template <typename SharedT>
__device__ __forceinline__ void dfs_schedule_checked(SharedT& sm, uint32_t M, uint32_t nslots) {
    const uint32_t lane = threadIdx.x & 31u;
    const bool chain = dfs_is_chain(sm, M);
    if (lane == 0u) dfs_build_schedule(sm, M, nslots);
    __syncwarp();
    bool differs = chain && lane < M && sm.ops[lane] != static_cast<uint8_t>((DFS_OP_EMIT << 4u) | lane);
    differs = __any_sync(0xFFFFFFFFu, differs || (chain && lane == 0u && sm.n_ops != M));
    __syncwarp();
    if (chain) dfs_emit_chain(sm, M);
#if KIMI_KDA_LINEAR_FAST_CHECK
    if (lane == 0u) {
        if (blockIdx.x == 0u && blockIdx.y == 0u) {
            atomicAdd(&g_dfs_linear_check[0], 1ull);
            if (chain) atomicAdd(&g_dfs_linear_check[1], 1ull);
        }
        if (differs) atomicAdd(&g_dfs_linear_check[2], 1ull);
    }
#else
    (void)differs;
#endif
}

// ---------------------------------------------------------------------------------------------
// Phase 1: per-node conv1d + SiLU + L2 norm + decay + rate (all 128 channels, all M nodes)
// ---------------------------------------------------------------------------------------------
__device__ __forceinline__ void dfs_prepare_nodes(DfsShared& sm, const KdaTreeIo& io, uint32_t M,
                                                  uint32_t h, uint32_t v0, uint32_t vw, bool lead) {
    const uint32_t tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    const uint32_t ch = h * KIMI_HEAD_DIM + tid;
    const uint64_t c4 = uint64_t(ch) * 4u;
    const float wq0 = __bfloat162float(io.conv_q[c4 + 0u]), wq1 = __bfloat162float(io.conv_q[c4 + 1u]);
    const float wq2 = __bfloat162float(io.conv_q[c4 + 2u]), wq3 = __bfloat162float(io.conv_q[c4 + 3u]);
    const float wk0 = __bfloat162float(io.conv_k[c4 + 0u]), wk1 = __bfloat162float(io.conv_k[c4 + 1u]);
    const float wk2 = __bfloat162float(io.conv_k[c4 + 2u]), wk3 = __bfloat162float(io.conv_k[c4 + 3u]);
    const float wv0 = __bfloat162float(io.conv_v[c4 + 0u]), wv1 = __bfloat162float(io.conv_v[c4 + 1u]);
    const float wv2 = __bfloat162float(io.conv_v[c4 + 2u]), wv3 = __bfloat162float(io.conv_v[c4 + 3u]);
    const float dtb   = io.dt_bias[ch];
    const float a_exp = expf(io.a_log[h]);
    pdl_wait();
    pdl_launch_dependents();

    for (uint32_t r = 0u; r < M; r++) {
        float hq[3], hk[3], hv[3];
        int32_t cur = sm.par[r];
        int32_t upper = int32_t(r);
        int32_t hist_pos = 2;
#pragma unroll
        for (int32_t lag = 2; lag >= 0; lag--) {
            if (cur >= 0 && cur < upper) {
                hq[lag] = __bfloat162float(io.q_raw[uint64_t(cur) * KIMI_KDA_OUT_TP6 + ch]);
                hk[lag] = __bfloat162float(io.k_raw[uint64_t(cur) * KIMI_KDA_OUT_TP6 + ch]);
                hv[lag] = __bfloat162float(io.v_raw[uint64_t(cur) * KIMI_KDA_OUT_TP6 + ch]);
                upper = cur;
                cur = sm.par[cur];
            } else {
                hq[lag] = __bfloat162float(io.hist_q[uint64_t(hist_pos) * KIMI_KDA_OUT_TP6 + ch]);
                hk[lag] = __bfloat162float(io.hist_k[uint64_t(hist_pos) * KIMI_KDA_OUT_TP6 + ch]);
                hv[lag] = __bfloat162float(io.hist_v[uint64_t(hist_pos) * KIMI_KDA_OUT_TP6 + ch]);
                hist_pos--;
            }
        }
        const uint64_t ro = uint64_t(r) * KIMI_KDA_OUT_TP6 + ch;
        const float rq = __bfloat162float(io.q_raw[ro]);
        const float rk = __bfloat162float(io.k_raw[ro]);
        const float rv = __bfloat162float(io.v_raw[ro]);

        if (io.conv_tree_hist && lead) {
            __nv_bfloat16* ch_dst = io.conv_tree_hist + uint64_t(r) * (9ull * KIMI_KDA_OUT_TP6);
            ch_dst[0u * KIMI_KDA_OUT_TP6 + ch] = __float2bfloat16_rn(hq[1]);
            ch_dst[1u * KIMI_KDA_OUT_TP6 + ch] = __float2bfloat16_rn(hq[2]);
            ch_dst[2u * KIMI_KDA_OUT_TP6 + ch] = io.q_raw[ro];
            ch_dst[3u * KIMI_KDA_OUT_TP6 + ch] = __float2bfloat16_rn(hk[1]);
            ch_dst[4u * KIMI_KDA_OUT_TP6 + ch] = __float2bfloat16_rn(hk[2]);
            ch_dst[5u * KIMI_KDA_OUT_TP6 + ch] = io.k_raw[ro];
            ch_dst[6u * KIMI_KDA_OUT_TP6 + ch] = __float2bfloat16_rn(hv[1]);
            ch_dst[7u * KIMI_KDA_OUT_TP6 + ch] = __float2bfloat16_rn(hv[2]);
            ch_dst[8u * KIMI_KDA_OUT_TP6 + ch] = io.v_raw[ro];
        }

        const float qv = tree_silu(hq[0] * wq0 + hq[1] * wq1 + hq[2] * wq2 + rq * wq3);
        const float kv = tree_silu(hk[0] * wk0 + hk[1] * wk1 + hk[2] * wk2 + rk * wk3);
        const float vv = tree_silu(hv[0] * wv0 + hv[1] * wv1 + hv[2] * wv2 + rv * wv3);
        const float qsq = warp_sum_f32(qv * qv);
        const float ksq = warp_sum_f32(kv * kv);
        if (lane == 0u) {
            sm.red_q[r][warp] = qsq;
            sm.red_k[r][warp] = ksq;
        }

        const float fb      = __bfloat162float(io.fb_raw[ro]) + dtb;
        const float dec_log = (1.0f / (1.0f + expf(-(fb * a_exp)))) * KIMI_GATE_LB;
        const float dec_out = expf(dec_log);
        sm.q[r][tid]   = qv;
        sm.k[r][tid]   = kv;
        sm.dec[r][tid] = dec_out;
        if (tid >= v0 && tid < v0 + vw) sm.v[r][tid - v0] = vv;
        float rate = 0.0f;
        if (tid == 0u) {
            rate = 1.0f / (1.0f + expf(-__bfloat162float(io.b_raw[uint64_t(r) * KIMI_HEADS_TP6 + h])));
            sm.rate[r] = rate;
        }
        if (io.tree_log && lead) {
            float* lp = io.tree_log + (uint64_t(r) * KIMI_HEADS_TP6 + h) * KIMI_KDA_LOG_STRIDE;
            lp[128u + tid] = vv;
            lp[256u + tid] = dec_out;
            if (tid == 0u) lp[384u] = rate;
        }
    }
    __syncthreads();

    for (uint32_t r = warp; r < M; r += 4u) {
        float tq = (lane < 4u) ? sm.red_q[r][lane] : 0.0f;
        float tk = (lane < 4u) ? sm.red_k[r][lane] : 0.0f;
        tq = warp_sum_f32(tq);
        tk = warp_sum_f32(tk);
        if (lane == 0u) {
            sm.q_inv[r] = rsqrtf(tq * (1.0f / 128.0f) + (KIMI_L2_EPS / 128.0f));
            sm.k_inv[r] = rsqrtf(tk * (1.0f / 128.0f) + (KIMI_L2_EPS / 128.0f)) * INV_SQRT128;
        }
    }
    __syncthreads();

    for (uint32_t r = 0u; r < M; r++) {
        const float q_out = sm.q[r][tid] * sm.q_inv[r] * (1.0f / 128.0f);
        const float k_out = sm.k[r][tid] * sm.k_inv[r];
        sm.q[r][tid] = q_out;
        sm.k[r][tid] = k_out;
        if (io.tree_log && lead) io.tree_log[(uint64_t(r) * KIMI_HEADS_TP6 + h) * KIMI_KDA_LOG_STRIDE + tid] = k_out;
    }
    __syncthreads();
}

// ---------------------------------------------------------------------------------------------
// Phase 2: state stepping in registers (two value columns per thread)
// ---------------------------------------------------------------------------------------------
__device__ __forceinline__ void dfs_load_root(float (&sA)[32], float (&sB)[32], const float* s_root,
                                              uint32_t kbase, uint32_t ca, bool bvalid) {
#pragma unroll
    for (uint32_t i = 0u; i < 32u; i++) {
        sA[i] = s_root[(kbase + i) * KIMI_HEAD_DIM + ca];
        sB[i] = bvalid ? s_root[(kbase + i) * KIMI_HEAD_DIM + ca + 32u] : 0.0f;
    }
}

__device__ __forceinline__ void dfs_save(float* ck, const float (&sA)[32], const float (&sB)[32],
                                         uint32_t tid, uint32_t warp, uint32_t lane) {
#pragma unroll
    for (uint32_t i = 0u; i < 32u; i++) {
        ck[i * KIMI_HEAD_DIM + tid] = sA[i];
        if (lane < 16u) ck[32u * KIMI_HEAD_DIM + (i * 4u + warp) * 16u + lane] = sB[i];
    }
}

__device__ __forceinline__ void dfs_restore(const float* ck, float (&sA)[32], float (&sB)[32],
                                            uint32_t tid, uint32_t warp, uint32_t lane) {
#pragma unroll
    for (uint32_t i = 0u; i < 32u; i++) {
        sA[i] = ck[i * KIMI_HEAD_DIM + tid];
        sB[i] = (lane < 16u) ? ck[32u * KIMI_HEAD_DIM + (i * 4u + warp) * 16u + lane] : 0.0f;
    }
}

// Same FP32 operation sequence per value column as tree_forward's path step.
template <uint32_t Mode>
__device__ __forceinline__ void dfs_step(DfsShared& sm, uint32_t node, float (&sA)[32], float (&sB)[32],
                                         uint32_t warp, uint32_t lane, bool bvalid, float* y_row) {
    const uint32_t kbase = warp * 32u;
    const float rate = sm.rate[node];
    float pa = 0.0f, pb = 0.0f;
#pragma unroll
    for (uint32_t i = 0u; i < 32u; i++) {
        const uint32_t kr = kbase + i;
        const float dec = sm.dec[node][kr], kk = sm.k[node][kr];
        const float da = sA[i] * dec;
        const float db = sB[i] * dec;
        if (Mode != DFS_OP_LEAF) { sA[i] = da; sB[i] = db; }
        pa = fmaf(kk, da, pa);
        pb = fmaf(kk, db, pb);
    }
    sm.part[warp][lane]       = pa;
    sm.part[warp][32u + lane] = pb;
    __syncthreads();

    const float pred_a = sm.part[0][lane] + sm.part[1][lane] + sm.part[2][lane] + sm.part[3][lane];
    const float pred_b = sm.part[0][32u + lane] + sm.part[1][32u + lane] +
                         sm.part[2][32u + lane] + sm.part[3][32u + lane];
    const float dv_a = (sm.v[node][lane] - pred_a) * rate;
    const float dv_b = (sm.v[node][32u + lane] - pred_b) * rate;
    if (Mode == DFS_OP_STEP) {
#pragma unroll
        for (uint32_t i = 0u; i < 32u; i++) {
            const float kk = sm.k[node][kbase + i];
            sA[i] = fmaf(kk, dv_a, sA[i]);
            sB[i] = fmaf(kk, dv_b, sB[i]);
        }
    } else {
        float ya = 0.0f, yb = 0.0f;
#pragma unroll
        for (uint32_t i = 0u; i < 32u; i++) {
            const uint32_t kr = kbase + i;
            const float kk = sm.k[node][kr], qq = sm.q[node][kr];
            float na, nb;
            if (Mode == DFS_OP_LEAF) {
                const float dec = sm.dec[node][kr];
                na = fmaf(kk, dv_a, sA[i] * dec);
                nb = fmaf(kk, dv_b, sB[i] * dec);
            } else {
                na = fmaf(kk, dv_a, sA[i]);
                nb = fmaf(kk, dv_b, sB[i]);
                sA[i] = na;
                sB[i] = nb;
            }
            ya = fmaf(qq, na, ya);
            yb = fmaf(qq, nb, yb);
        }
        sm.y[warp][lane]       = ya;
        sm.y[warp][32u + lane] = yb;
        __syncthreads();
        if (warp == 0u) {
            y_row[lane] = sm.y[0][lane] + sm.y[1][lane] + sm.y[2][lane] + sm.y[3][lane];
            if (bvalid) {
                y_row[32u + lane] = sm.y[0][32u + lane] + sm.y[1][32u + lane] +
                                    sm.y[2][32u + lane] + sm.y[3][32u + lane];
            }
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void dfs_run(DfsShared& sm, float* ck_base, const float* s_root, float* y_f32,
                                        uint32_t h, uint32_t v0, uint32_t vw) {
    const uint32_t tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    const uint32_t kbase = warp * 32u, ca = v0 + lane;
    const bool bvalid = (lane + 32u) < vw;
    float sA[32], sB[32];
    dfs_load_root(sA, sB, s_root, kbase, ca, bvalid);
    const uint32_t n = sm.n_ops;
    for (uint32_t i = 0u; i < n; i++) {
        const uint32_t op = sm.ops[i], kind = op >> 4u, x = op & 15u;
        float* y_row = y_f32 + uint64_t(x) * KIMI_KDA_OUT_TP6 + h * KIMI_HEAD_DIM + v0;
        if (kind == DFS_OP_EMIT) {
            dfs_step<DFS_OP_EMIT>(sm, x, sA, sB, warp, lane, bvalid, y_row);
        } else if (kind == DFS_OP_LEAF) {
            dfs_step<DFS_OP_LEAF>(sm, x, sA, sB, warp, lane, bvalid, y_row);
        } else if (kind == DFS_OP_STEP) {
            dfs_step<DFS_OP_STEP>(sm, x, sA, sB, warp, lane, bvalid, y_row);
        } else if (kind == DFS_OP_SAVE) {
            dfs_save(ck_base + x * DFS_SLOT_FLOATS, sA, sB, tid, warp, lane);
        } else if (kind == DFS_OP_RESTORE) {
            dfs_restore(ck_base + x * DFS_SLOT_FLOATS, sA, sB, tid, warp, lane);
        } else {
            dfs_load_root(sA, sB, s_root, kbase, ca, bvalid);
        }
    }
}

// Full forward for one (value slice, head) CTA. Requires 1 <= M <= KIMI_MAX_DECODE_M and
// blockDim.x == 128. Valid parents satisfy 0 <= p < r; anything else attaches to the root
// (identical to tree_forward's conv-history and path rules for topologically ordered trees).
// Sched selects the schedule form (DFS_SCHED_*); every form yields the same op list.
template <uint32_t Sched>
__device__ __forceinline__ void tree_dfs_forward_with(DfsShared& sm, float* ck_base, uint32_t nslots,
                                                      const KdaTreeIo& io, uint32_t M, uint32_t vs, uint32_t h) {
    const uint32_t tid = threadIdx.x;
    const uint32_t v0 = vs * DFS_VW;
    const uint32_t vw = (KIMI_HEAD_DIM - v0 < DFS_VW) ? (KIMI_HEAD_DIM - v0) : DFS_VW;
    for (uint32_t i = tid; i < KIMI_MAX_DECODE_M * 64u; i += blockDim.x) (&sm.v[0][0])[i] = 0.0f;
    if (tid < M) {
        const int32_t p = io.parents ? io.parents[tid] : (int32_t(tid) - 1);
        sm.par[tid] = (p >= 0 && p < int32_t(tid)) ? p : -1;
    }
    __syncthreads();
    if constexpr (Sched == DFS_SCHED_BUILD) {
        if (tid == 0u) dfs_build_schedule(sm, M, nslots);  // overlaps with warps 1..3 starting phase 1
    } else if constexpr (Sched == DFS_SCHED_LINEAR) {
        if (tid < 32u) {
            if (dfs_is_chain(sm, M)) dfs_emit_chain(sm, M);
            else if (tid == 0u) dfs_build_schedule(sm, M, nslots);
        }
    } else {
        if (tid < 32u) dfs_schedule_checked(sm, M, nslots);
    }
    dfs_prepare_nodes(sm, io, M, h, v0, vw, vs == 0u);
    dfs_run(sm, ck_base, io.state + uint64_t(h) * 16384u, io.y_f32, h, v0, vw);
}

__device__ __forceinline__ void tree_dfs_forward(DfsShared& sm, float* ck_base, uint32_t nslots,
                                                 const KdaTreeIo& io, uint32_t M, uint32_t vs, uint32_t h) {
    tree_dfs_forward_with<DFS_SCHED_DEFAULT>(sm, ck_base, nslots, io, M, vs, h);
}

// ---------------------------------------------------------------------------------------------
// Fused o_norm * sigmoid(g) -> BF16 + MXFP8 (same expressions as kimi_kda_onorm_gate_quant_kernel)
// ---------------------------------------------------------------------------------------------
__device__ __forceinline__ void tree_onorm_row(DfsShared& sm, const float* y_f32, const KdaTreeOut& o,
                                               uint32_t r, uint32_t h) {
    const uint32_t tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    const uint64_t idx = uint64_t(r) * KIMI_KDA_OUT_TP6 + h * KIMI_HEAD_DIM + tid;
    const float y_val = __ldcg(y_f32 + idx);
    const float ysq = warp_sum_f32(y_val * y_val);
    if (lane == 0u) sm.onorm_red[warp] = ysq;
    __syncthreads();
    if (warp == 0u) {
        float t = (lane < 4u) ? sm.onorm_red[lane] : 0.0f;
        t = warp_sum_f32(t);
        if (lane == 0u) sm.onorm_inv = rsqrtf(t * (1.0f / 128.0f) + KIMI_RMS_EPS);
    }
    __syncthreads();

    const float on_w    = __bfloat162float(o.o_norm[tid]);
    const float g_sig   = 1.0f / (1.0f + expf(-__bfloat162float(o.g_raw[idx])));
    const float final_y = (y_val * sm.onorm_inv * on_w) * g_sig;
    o.out_bf16[idx] = __float2bfloat16_rn(final_y);
    if (o.out_fp8) {
        const float amax = warp_max_f32(fabsf(final_y));
        const uint32_t sb = act_scale_ue8m0(amax);
        o.out_fp8[idx] = quant_e4m3_byte(final_y, sb);
        if (lane == 0u && o.out_fp8_scales) {
            o.out_fp8_scales[uint64_t(r) * (KIMI_KDA_OUT_TP6 / 32u) + h * 4u + warp] = static_cast<uint8_t>(sb);
        }
    }
    __syncthreads();
}

// Last of the DFS_VSLICES CTAs of a head normalizes all M rows. The counter self-resets
// (atomicInc wraps to 0), so it must start at 0 and launches sharing it must be stream-ordered.
__device__ __forceinline__ void tree_dfs_finish(DfsShared& sm, uint32_t* counter, const float* y_f32,
                                                const KdaTreeOut& o, uint32_t M, uint32_t h) {
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0u) {
        const uint32_t prev = atomicInc(counter, DFS_VSLICES - 1u);
        sm.last = (prev == DFS_VSLICES - 1u) ? 1u : 0u;
    }
    __syncthreads();
    if (!sm.last) return;
    __threadfence();
    for (uint32_t r = 0u; r < M; r++) tree_onorm_row(sm, y_f32, o, r, h);
}

}  // namespace kimi::kda_detail

#include "kimi_kda_tree_dfs_opt.cuh"
