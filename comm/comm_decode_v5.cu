// comm_decode_v5.cu — Split-Phase Zero-SM-Hold Decode Collectives + Fused FP32 Wait+RMSNorm
// + Single-Shot Ragged down_proj + Exact 3-Field (biased, sig, id) Top-16 Router AllGather
#include "kimi_comm_v5.h"
#include "comm_decode_v5.cuh"
#include "comm_ptx_v5.cuh"
#include "../include/kimi_ptx.cuh"
#include "../pack/kimi_shard_geometry.h"
#include <cuda_fp8.h>
#include <math.h>

namespace kimi_comm_v5 {

static constexpr uint32_t DEC_SLOT_IDLE    = 0u;
static constexpr uint32_t DEC_SLOT_SENDING = 1u;
static constexpr uint32_t DEC_SLOT_SENT    = 2u;
static constexpr uint32_t DEC_SLOT_WAITING = 3u;
static constexpr uint32_t DEC_SLOT_STAGING = 4u;

static constexpr uint32_t DEC_MODE_BITONIC_ROUTER = 1u << 0u;

__device__ __forceinline__ uint32_t* ptr_fused_valid(const CommV5DevMem& m, uint32_t slot) {
    return m.gpu_ctl ? &m.gpu_ctl->fused_valid[slot] : &m.ctl->split_pending_valid[slot];
}
__device__ __forceinline__ uint64_t* ptr_fused_seq(const CommV5DevMem& m, uint32_t slot) {
    return m.gpu_ctl ? &m.gpu_ctl->fused_seq[slot] : &m.ctl->split_pending_seq[slot];
}
__device__ __forceinline__ uint32_t* ptr_fused_op(const CommV5DevMem& m, uint32_t slot) {
    return m.gpu_ctl ? &m.gpu_ctl->fused_op[slot] : &m.ctl->split_pending_op[slot];
}
__device__ __forceinline__ uint32_t* ptr_fused_bytes(const CommV5DevMem& m, uint32_t slot) {
    return m.gpu_ctl ? &m.gpu_ctl->fused_bytes[slot] : &m.ctl->split_pending_bytes[slot];
}
__device__ __forceinline__ uint32_t* ptr_fused_grid(const CommV5DevMem& m, uint32_t slot) {
    return m.gpu_ctl ? &m.gpu_ctl->fused_grid[slot] : &m.ctl->fused_active_grid[slot];
}
__device__ __forceinline__ uint64_t* ptr_fused_mask(const CommV5DevMem& m, uint32_t slot) {
    return m.gpu_ctl ? &m.gpu_ctl->fused_follower_mask[slot] : &m.ctl->fused_follower_mask[slot];
}
__device__ __forceinline__ uint32_t* ptr_copy_done_cnt(const CommV5DevMem& m, uint32_t gslot) {
    return m.gpu_ctl ? &m.gpu_ctl->copy_done_cnt[gslot] : &m.ctl->cta_done_cnt[gslot];
}

__device__ __forceinline__ bool fused_stage_barrier(
    const CommV5DevMem& mem, uint32_t gslot, uint32_t tid)
{
    if (gridDim.x <= 1u) {
        __syncthreads();
        return true;
    }
    __syncthreads();
    __shared__ uint32_t sm_go;
    if (tid == 0u) {
        uint32_t* cd = ptr_copy_done_cnt(mem, gslot);
        if (blockIdx.x != 0u) {
            atomic_add_gpu_u32(cd, 1u);
            sm_go = 1u;
        } else {
            const bool use_gpu = (mem.gpu_ctl != nullptr);
            const uint64_t t0 = (mem.timeout_ns != 0ull) ? globaltimer_ns() : 0ull;
            uint32_t spin = 0u;
            uint32_t ok = 1u;
            while ((use_gpu ? ld_acq_gpu_u32(cd) : ld_vol_global_u32(cd)) != (gridDim.x - 1u)) {
                if (spin != 0u && (spin & 255u) == 0u && check_fault_fast(mem)) { ok = 0u; break; }
                if (++spin >= 64u) {
                    if (mem.timeout_ns != 0ull && (globaltimer_ns() - t0) > mem.timeout_ns) {
                        set_gpu_err(mem, COMM_V5_ERR_GPU_TIMEOUT);
                        ok = 0u;
                        break;
                    }
                    sleep_adaptive(spin, 64u);
                }
            }
            if (ok != 0u) *cd = 0u;
            sm_go = ok;
        }
    }
    __syncthreads();
    return sm_go != 0u;
}

// Shared exact rank 0..ranks-1 deterministic reduction bodies (used by both split-phase and fused decode kernels)
__device__ __forceinline__ const uint8_t* decode_recv_ptr(
    const CommV5DevMem& mem, uint32_t slot, uint32_t parity, uint32_t peer)
{
    const uint64_t bank = uint64_t(slot) * COMM_V5_DECODE_PARITIES + parity;
    return mem.decode_recv + (bank * COMM_V5_MAX_RANKS + peer) * COMM_V5_DECODE_SLOT_BYTES;
}

// 0-ULP bit-exact fused residual add: rounds reduced FP32 pair to BF16 (RN) first, then adds
// to BF16 residual in FP32 and rounds to BF16 (RN) — identical to unfused ar_bf16 + add_residual_bf16!
__device__ __forceinline__ uint32_t bf16x2_add_f32x2_rn_bits(uint32_t res_bits, float a0, float a1) {
    __nv_bfloat162 r_h;
    memcpy(&r_h, &res_bits, sizeof(r_h));
    __nv_bfloat162 d_h = __floats2bfloat162_rn(a0, a1);
    float s0 = __bfloat162float(r_h.x) + __bfloat162float(d_h.x);
    float s1 = __bfloat162float(r_h.y) + __bfloat162float(d_h.y);
    __nv_bfloat162 out_h = __floats2bfloat162_rn(s0, s1);
    uint32_t out_bits = 0u;
    memcpy(&out_bits, &out_h, sizeof(out_bits));
    return out_bits;
}

template <bool AddResidual = false>
__device__ __forceinline__ void reduce_ar_bf16_grid(
    const CommV5DevMem& mem, uint32_t slot, uint32_t parity, const uint8_t* self_p,
    __nv_bfloat16* out_bf16, uint32_t num_elems, uint32_t gid, uint32_t stride,
    uint32_t row_stride = 0u, const uint32_t* d_active_rows = nullptr)
{
    uint32_t write_elems = num_elems;
    if constexpr (AddResidual) {
        if (d_active_rows != nullptr && row_stride > 0u) {
            const uint64_t active_lim = uint64_t(*d_active_rows) * uint64_t(row_stride);
            if (active_lim < uint64_t(write_elems)) {
                write_elems = static_cast<uint32_t>(active_lim);
            }
        }
    }
    const bool out_aligned16 = ((reinterpret_cast<uintptr_t>(out_bf16) & 15u) == 0u);
    const uint32_t n_v4      = out_aligned16 ? (write_elems >> 3u) : 0u;
    uint4* out_v4            = reinterpret_cast<uint4*>(out_bf16);

    if (mem.ranks == 6u && n_v4 > 0u) {
        const uint4* p0 = reinterpret_cast<const uint4*>((0u == mem.rank) ? self_p : decode_recv_ptr(mem, slot, parity, 0u));
        const uint4* p1 = reinterpret_cast<const uint4*>((1u == mem.rank) ? self_p : decode_recv_ptr(mem, slot, parity, 1u));
        const uint4* p2 = reinterpret_cast<const uint4*>((2u == mem.rank) ? self_p : decode_recv_ptr(mem, slot, parity, 2u));
        const uint4* p3 = reinterpret_cast<const uint4*>((3u == mem.rank) ? self_p : decode_recv_ptr(mem, slot, parity, 3u));
        const uint4* p4 = reinterpret_cast<const uint4*>((4u == mem.rank) ? self_p : decode_recv_ptr(mem, slot, parity, 4u));
        const uint4* p5 = reinterpret_cast<const uint4*>((5u == mem.rank) ? self_p : decode_recv_ptr(mem, slot, parity, 5u));
        for (uint32_t i = gid; i < n_v4; i += stride) {
            uint4 v0 = p0[i], v1 = p1[i], v2 = p2[i], v3 = p3[i], v4 = p4[i], v5 = p5[i];
            float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            auto accum_u4 = [&](const uint4& v) {
                bf16x2_bits_accum(v.x, acc[0], acc[1]);
                bf16x2_bits_accum(v.y, acc[2], acc[3]);
                bf16x2_bits_accum(v.z, acc[4], acc[5]);
                bf16x2_bits_accum(v.w, acc[6], acc[7]);
            };
            accum_u4(v0); accum_u4(v1); accum_u4(v2); accum_u4(v3); accum_u4(v4); accum_u4(v5);
            uint4 res;
            if constexpr (AddResidual) {
                uint4 cur = out_v4[i];
                res.x = bf16x2_add_f32x2_rn_bits(cur.x, acc[0], acc[1]);
                res.y = bf16x2_add_f32x2_rn_bits(cur.y, acc[2], acc[3]);
                res.z = bf16x2_add_f32x2_rn_bits(cur.z, acc[4], acc[5]);
                res.w = bf16x2_add_f32x2_rn_bits(cur.w, acc[6], acc[7]);
            } else {
                res.x = f32x2_to_bf16x2_bits(acc[0], acc[1]);
                res.y = f32x2_to_bf16x2_bits(acc[2], acc[3]);
                res.z = f32x2_to_bf16x2_bits(acc[4], acc[5]);
                res.w = f32x2_to_bf16x2_bits(acc[6], acc[7]);
            }
            out_v4[i] = res;
        }
    } else {
        for (uint32_t i = gid; i < n_v4; i += stride) {
            float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            for (uint32_t r = 0u; r < mem.ranks; r++) {
                const uint8_t* rp = (r == mem.rank) ? self_p : decode_recv_ptr(mem, slot, parity, r);
                uint4 v = reinterpret_cast<const uint4*>(rp)[i];
                bf16x2_bits_accum(v.x, acc[0], acc[1]);
                bf16x2_bits_accum(v.y, acc[2], acc[3]);
                bf16x2_bits_accum(v.z, acc[4], acc[5]);
                bf16x2_bits_accum(v.w, acc[6], acc[7]);
            }
            uint4 res;
            if constexpr (AddResidual) {
                uint4 cur = out_v4[i];
                res.x = bf16x2_add_f32x2_rn_bits(cur.x, acc[0], acc[1]);
                res.y = bf16x2_add_f32x2_rn_bits(cur.y, acc[2], acc[3]);
                res.z = bf16x2_add_f32x2_rn_bits(cur.z, acc[4], acc[5]);
                res.w = bf16x2_add_f32x2_rn_bits(cur.w, acc[6], acc[7]);
            } else {
                res.x = f32x2_to_bf16x2_bits(acc[0], acc[1]);
                res.y = f32x2_to_bf16x2_bits(acc[2], acc[3]);
                res.z = f32x2_to_bf16x2_bits(acc[4], acc[5]);
                res.w = f32x2_to_bf16x2_bits(acc[6], acc[7]);
            }
            out_v4[i] = res;
        }
    }
    for (uint32_t i = n_v4 * 8u + gid; i < write_elems; i += stride) {
        float acc = 0.0f;
        for (uint32_t r = 0u; r < mem.ranks; r++) {
            const uint8_t* rp = (r == mem.rank) ? self_p : decode_recv_ptr(mem, slot, parity, r);
            acc += __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(rp)[i]);
        }
        if constexpr (AddResidual) {
            float r_val = __bfloat162float(out_bf16[i]);
            float d_val = __bfloat162float(__float2bfloat16_rn(acc));
            out_bf16[i] = __float2bfloat16_rn(r_val + d_val);
        } else {
            out_bf16[i] = __float2bfloat16_rn(acc);
        }
    }
}

__device__ __forceinline__ void reduce_ar_f32_grid(
    const CommV5DevMem& mem, uint32_t slot, uint32_t parity, const uint8_t* self_p,
    float* out_f32, uint32_t num_elems, uint32_t gid, uint32_t stride)
{
    const bool out_aligned16 = ((reinterpret_cast<uintptr_t>(out_f32) & 15u) == 0u);
    const uint32_t n_v4      = out_aligned16 ? (num_elems >> 2u) : 0u;
    float4* out_v4           = reinterpret_cast<float4*>(out_f32);

    if (mem.ranks == 6u && n_v4 > 0u) {
        const float4* p0 = reinterpret_cast<const float4*>((0u == mem.rank) ? self_p : decode_recv_ptr(mem, slot, parity, 0u));
        const float4* p1 = reinterpret_cast<const float4*>((1u == mem.rank) ? self_p : decode_recv_ptr(mem, slot, parity, 1u));
        const float4* p2 = reinterpret_cast<const float4*>((2u == mem.rank) ? self_p : decode_recv_ptr(mem, slot, parity, 2u));
        const float4* p3 = reinterpret_cast<const float4*>((3u == mem.rank) ? self_p : decode_recv_ptr(mem, slot, parity, 3u));
        const float4* p4 = reinterpret_cast<const float4*>((4u == mem.rank) ? self_p : decode_recv_ptr(mem, slot, parity, 4u));
        const float4* p5 = reinterpret_cast<const float4*>((5u == mem.rank) ? self_p : decode_recv_ptr(mem, slot, parity, 5u));
        for (uint32_t i = gid; i < n_v4; i += stride) {
            float4 v0 = p0[i], v1 = p1[i], v2 = p2[i], v3 = p3[i], v4 = p4[i], v5 = p5[i];
            float4 acc;
            acc.x = (((((0.f + v0.x) + v1.x) + v2.x) + v3.x) + v4.x) + v5.x;
            acc.y = (((((0.f + v0.y) + v1.y) + v2.y) + v3.y) + v4.y) + v5.y;
            acc.z = (((((0.f + v0.z) + v1.z) + v2.z) + v3.z) + v4.z) + v5.z;
            acc.w = (((((0.f + v0.w) + v1.w) + v2.w) + v3.w) + v4.w) + v5.w;
            out_v4[i] = acc;
        }
    } else {
        for (uint32_t i = gid; i < n_v4; i += stride) {
            float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
            for (uint32_t r = 0u; r < mem.ranks; r++) {
                const uint8_t* rp = (r == mem.rank) ? self_p : decode_recv_ptr(mem, slot, parity, r);
                float4 v = reinterpret_cast<const float4*>(rp)[i];
                acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
            }
            out_v4[i] = acc;
        }
    }
    for (uint32_t i = n_v4 * 4u + gid; i < num_elems; i += stride) {
        float acc = 0.0f;
        for (uint32_t r = 0u; r < mem.ranks; r++) {
            const uint8_t* rp = (r == mem.rank) ? self_p : decode_recv_ptr(mem, slot, parity, r);
            acc += reinterpret_cast<const float*>(rp)[i];
        }
        out_f32[i] = acc;
    }
}

// Validate non-overlapping, gap-free ragged down_proj descriptor with overflow guards
__host__ __device__ __forceinline__ bool validate_down_router_desc(
    const CommV5DownRouterDesc& desc, uint32_t ranks, uint32_t& out_top_k)
{
    out_top_k = (desc.top_k == 0u) ? COMM_V5_ROUTER_TOP_K : desc.top_k;
    if (out_top_k > COMM_V5_ROUTER_TOP_K || ranks < 2u || ranks > COMM_V5_MAX_RANKS) return false;
    if (desc.total_down_cols > (COMM_V5_DECODE_SLOT_BYTES / 2u)) return false;
    uint64_t sum_cols = 0ull;
    for (uint32_t r = 0u; r < ranks; r++) {
        if (desc.down_cols[r] > (COMM_V5_DECODE_SLOT_BYTES / 2u)) return false;
        uint64_t end_r = uint64_t(desc.down_offs[r]) + uint64_t(desc.down_cols[r]);
        if (end_r > uint64_t(desc.total_down_cols)) return false;
        sum_cols += uint64_t(desc.down_cols[r]);
        for (uint32_t q = 0u; q < r; q++) {
            if (desc.down_cols[r] == 0u || desc.down_cols[q] == 0u) continue;
            uint64_t a0 = desc.down_offs[r], a1 = end_r;
            uint64_t b0 = desc.down_offs[q], b1 = uint64_t(desc.down_offs[q]) + uint64_t(desc.down_cols[q]);
            if (a0 < b1 && b0 < a1) return false;  // Overlapping non-empty output ranges
        }
    }
    return sum_cols == uint64_t(desc.total_down_cols);  // Full contiguous coverage (no unwritten gaps)
}

__host__ __device__ __forceinline__ uint32_t norm_route_scale_bits(float route_scale) {
    float s = (route_scale != 0.0f) ? route_scale : 1.0f;
    uint32_t bits = 0u;
    memcpy(&bits, &s, sizeof(bits));
    return bits;
}

__host__ __device__ __forceinline__ uint64_t make_ar_layout_tag(uint32_t op, uint32_t bytes, uint32_t elem_size) {
    return (uint64_t(op) << 48u) | (uint64_t(elem_size) << 32u) | uint64_t(bytes);
}

__host__ __device__ __forceinline__ uint64_t hash_down_router_desc64(
    const CommV5DownRouterDesc& desc, uint32_t ranks, uint32_t rows, uint32_t top_k)
{
    uint64_t h = 14695981039346656037ull;
    auto mix = [&](uint32_t v) { h ^= uint64_t(v); h *= 1099511628211ull; };
    mix(COMM_V5_OP_ALLGATHER_RAG);
    mix(rows);
    mix(top_k);
    mix(desc.total_down_cols);
    mix(norm_route_scale_bits(desc.route_scale));
    for (uint32_t r = 0u; r < ranks; r++) {
        mix(desc.down_cols[r]);
        mix(desc.down_offs[r]);
    }
    return (h == 0ull) ? 1ull : h;
}

__device__ __forceinline__ bool down_router_desc_equal(
    const CommV5DownRouterDesc& stored, const CommV5DownRouterDesc& desc, uint32_t top_k, uint32_t ranks)
{
    if (stored.total_down_cols != desc.total_down_cols ||
        stored.top_k != top_k ||
        norm_route_scale_bits(stored.route_scale) != norm_route_scale_bits(desc.route_scale)) {
        return false;
    }
    for (uint32_t r = 0u; r < ranks; r++) {
        if (stored.down_cols[r] != desc.down_cols[r] || stored.down_offs[r] != desc.down_offs[r]) return false;
    }
    return true;
}

__host__ __device__ __forceinline__ uint32_t down_router_row_bytes32(uint32_t down_cols, uint32_t top_k) {
    uint32_t down_b = (down_cols * 2u + 7u) & ~7u;
    return down_b + top_k * uint32_t(sizeof(CommV5RouterCand));
}

// Helper: CTA-uniform validation + CTA 0 atomic claim SENT -> WAITING (zero barrier divergence!)
__device__ __forceinline__ bool claim_decode_wait_slot(
    const CommV5DevMem& mem, uint32_t slot, uint32_t expected_op, uint32_t expected_bytes, uint32_t expected_aux,
    bool extra_match = true)
{
    __shared__ uint32_t sm_claim_ok;
    if (threadIdx.x == 0u) {
        bool ok = extra_match &&
                  !check_fault(mem) &&
                  (mem.ctl->split_pending_op[slot] == expected_op) &&
                  (mem.ctl->split_pending_bytes[slot] == expected_bytes) &&
                  (mem.ctl->split_pending_aux[slot] == expected_aux);
        if (ok && blockIdx.x == 0u) {
            // Work around CUDA 13.0.88 ptxas sm_121a bug that drops ULEA.HI when indexing split_pending_valid[slot]
            uint64_t vp_addr = 0ull;
            asm volatile("mad.wide.u32 %0, %2, 4, %1;" : "=l"(vp_addr) : "l"(mem.ctl->split_pending_valid), "r"(slot));
            if (atomic_cas_gpu_u32(reinterpret_cast<uint32_t*>(vp_addr), DEC_SLOT_SENT, DEC_SLOT_WAITING) != DEC_SLOT_SENT) {
                ok = false;
            }
        }
        if (!ok && !check_fault(mem)) {
            set_gpu_err(mem, COMM_V5_ERR_INVALID_ARG);
        }
        sm_claim_ok = ok ? 1u : 0u;
    }
    __syncthreads();
    return sm_claim_ok != 0u;
}

// ============================================================================
// 1. Split-Phase Non-Blocking Send (1 CTA, exits with 0 SMs held!)
// ============================================================================
template <typename Elem>
__global__ __launch_bounds__(256, 2)
void ar_send_kernel(
    CommV5DevMem mem,
    const Elem* __restrict__ local_in,
    uint32_t num_elems,
    uint32_t slot)
{
    const uint32_t tid = threadIdx.x;
    if (num_elems == 0u || slot >= COMM_V5_DECODE_SLOTS) {
        if (tid == 0u) set_gpu_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    if (num_elems > (COMM_V5_DECODE_SLOT_BYTES / uint32_t(sizeof(Elem)))) {
        if (tid == 0u) set_gpu_err(mem, COMM_V5_ERR_GPU_OVERFLOW);
        return;
    }
    const uint32_t bytes = num_elems * uint32_t(sizeof(Elem));

    __shared__ uint64_t sm_ring_idx;
    __shared__ uint64_t sm_seq;
    __shared__ uint32_t sm_ok;

    if (mem.credit_fast != 0u) {
        if (tid < 32u) {
            uint64_t ridx = 0ull, rseq = 0ull;
            bool ok = begin_decode_credit_warp0(
                mem, slot, &mem.ctl->split_pending_valid[slot], DEC_SLOT_IDLE, DEC_SLOT_SENDING, ridx, rseq);
            if (tid == 0u) {
                sm_ok       = ok ? 1u : 0u;
                sm_ring_idx = ridx;
                sm_seq      = rseq;
            }
        }
    } else if (tid == 0u) {
        if (check_fault_fast(mem)) {
            sm_ok = 0u;
        } else if (atomic_cas_gpu_u32(&mem.ctl->split_pending_valid[slot], DEC_SLOT_IDLE, DEC_SLOT_SENDING) != DEC_SLOT_IDLE) {
            set_gpu_err(mem, COMM_V5_ERR_INVALID_ARG);
            sm_ok = 0u;
        } else {
            // Independent per-slot 64-bit seq guarantees strict parity alternation (0<->1)
            // and cross-stream order invariance across ranks!
            const uint64_t seq      = mem.ctl->decode_slot_seq[slot] + 1ull;
            mem.ctl->decode_slot_seq[slot] = seq;
            const uint32_t gslot    = decode_gslot(slot, seq);
            const bool has_prev     = (*ptr_slot_has_sent(mem, gslot) != 0u);
            const uint64_t prev_seq = *ptr_slot_last_seq(mem, gslot);
            const uint64_t idx      = reserve_ring_idx(mem);
            const bool ok           = wait_ring_and_slot_credit(mem, idx, has_prev, gslot, prev_seq);
            sm_ok       = ok ? 1u : 0u;
            sm_ring_idx = idx;
            sm_seq      = seq;
        }
    }
    __syncthreads();
    if (sm_ok == 0u) return;

    uint8_t* dst       = decode_send_ptr(mem, slot, sm_seq);
    const uint8_t* src = reinterpret_cast<const uint8_t*>(local_in);
    copy_bytes_cta(dst, src, bytes, tid);
    __syncthreads();

    if (tid == 0u) {
        const uint32_t gslot = decode_gslot(slot, sm_seq);
        CommV5WorkItem* wi   = &mem.ctl->ring[sm_ring_idx % COMM_V5_RING_CAP];
        if (mem.credit_fast != 0u) {
            wi->epoch      = mem.epoch;
            wi->seq        = sm_seq;
            wi->layout_tag = make_ar_layout_tag(COMM_V5_OP_ALLREDUCE, bytes, uint32_t(sizeof(Elem)));
            wi->op         = COMM_V5_OP_ALLREDUCE;
            wi->slot       = slot;
            wi->bytes      = bytes;
            wi->flags      = COMM_V5_WFLAG_DEC_PARITY_SEND;
            wi->aux0       = bytes;
            wi->aux1       = uint32_t(sizeof(Elem));
            *ptr_slot_last_seq(mem, gslot)     = sm_seq;
            *ptr_slot_has_sent(mem, gslot)     = slot_sent_flag_for_rails(active_rails_for(mem, bytes));
            if (mem.gpu_ctl != nullptr && slot < COMM_V5_SLOT_AUX) {
                mem.ctl->decode_slot_seq[slot] = sm_seq;
            }
            mem.ctl->split_pending_seq[slot]   = sm_seq;
            mem.ctl->split_pending_bytes[slot] = bytes;
            mem.ctl->split_pending_op[slot]    = COMM_V5_OP_ALLREDUCE;
            mem.ctl->split_pending_aux[slot]   = uint32_t(sizeof(Elem));
            fence_sys();
            st_rel_sys_u64(&wi->tag, sm_ring_idx);
            st_rel_gpu_u32(&mem.ctl->split_pending_valid[slot], DEC_SLOT_SENT);
        } else {
            fence_sys();
            wi->epoch      = mem.epoch;
            wi->seq        = sm_seq;
            wi->layout_tag = make_ar_layout_tag(COMM_V5_OP_ALLREDUCE, bytes, uint32_t(sizeof(Elem)));
            wi->op         = COMM_V5_OP_ALLREDUCE;
            wi->slot       = slot;
            wi->bytes      = bytes;
            wi->flags      = COMM_V5_WFLAG_DEC_PARITY_SEND;
            wi->aux0       = bytes;
            wi->aux1       = uint32_t(sizeof(Elem));
            *ptr_slot_last_seq(mem, gslot)      = sm_seq;
            *ptr_slot_has_sent(mem, gslot)      = 1u;
            mem.ctl->decode_last_send_seq[slot] = sm_seq;
            mem.ctl->decode_has_sent[slot]      = 1u;
            mem.ctl->split_pending_seq[slot]    = sm_seq;
            mem.ctl->split_pending_bytes[slot]  = bytes;
            mem.ctl->split_pending_op[slot]     = COMM_V5_OP_ALLREDUCE;
            mem.ctl->split_pending_aux[slot]    = uint32_t(sizeof(Elem));
            st_rel_gpu_u32(&mem.ctl->split_pending_valid[slot], DEC_SLOT_SENT);
            st_rel_sys_u64(&wi->tag, sm_ring_idx);
        }
    }
}

// ============================================================================
// 2. Multi-CTA Split-Phase Wait + Exact Rank-Ordered (0..ranks-1) FP32 Reduce
// ============================================================================
__global__ __launch_bounds__(256, 2)
void ar_wait_bf16_kernel(
    CommV5DevMem mem,
    __nv_bfloat16* __restrict__ out_bf16,
    uint32_t num_elems,
    uint32_t slot,
    const uint8_t* __restrict__ prefetch_ptr,
    uint32_t prefetch_bytes)
{
    if (num_elems == 0u || slot >= COMM_V5_DECODE_SLOTS) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) set_gpu_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    if (num_elems > (COMM_V5_DECODE_SLOT_BYTES / 2u)) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) set_gpu_err(mem, COMM_V5_ERR_GPU_OVERFLOW);
        return;
    }
    const uint32_t bytes = num_elems * 2u;
    if (!claim_decode_wait_slot(mem, slot, COMM_V5_OP_ALLREDUCE, bytes, 2u)) return;

    const uint64_t wait_seq = mem.ctl->split_pending_seq[slot];
    const uint32_t parity   = static_cast<uint32_t>(wait_seq & 1ull);
    const uint32_t gslot    = decode_gslot(slot, wait_seq);
    const uint32_t ar_rails = active_rails_for(mem, bytes);
    const uint64_t tag      = make_ar_layout_tag(COMM_V5_OP_ALLREDUCE, bytes, 2u);

    if (!multi_cta_wait_peers(mem, gslot, wait_seq, tag, ar_rails, prefetch_ptr, prefetch_bytes)) {
        return;  // Fail-stop: never write corrupted output!
    }

    const uint32_t gid       = blockIdx.x * 256u + threadIdx.x;
    const uint32_t stride    = gridDim.x * 256u;
    const uint8_t* self_p    = decode_send_ptr(mem, slot, wait_seq);
    reduce_ar_bf16_grid(mem, slot, parity, self_p, out_bf16, num_elems, gid, stride);

    __syncthreads();
    if (threadIdx.x == 0u) {
        uint32_t arrived = (gridDim.x == 1u) ? 0u : atomic_add_gpu_u32(ptr_cta_done_cnt(mem, gslot), 1u);
        if (arrived + 1u == gridDim.x) {
            *ptr_cta_enter_cnt(mem, gslot) = 0u;
            if (gridDim.x > 1u) *ptr_cta_done_cnt(mem, gslot) = 0u;
            st_rel_gpu_u32(&mem.ctl->split_pending_valid[slot], DEC_SLOT_IDLE);
        }
    }
}

__global__ __launch_bounds__(256, 2)
void ar_wait_f32_kernel(
    CommV5DevMem mem,
    float* __restrict__ out_f32,
    uint32_t num_elems,
    uint32_t slot,
    const uint8_t* __restrict__ prefetch_ptr,
    uint32_t prefetch_bytes)
{
    if (num_elems == 0u || slot >= COMM_V5_DECODE_SLOTS) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) set_gpu_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    if (num_elems > (COMM_V5_DECODE_SLOT_BYTES / 4u)) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) set_gpu_err(mem, COMM_V5_ERR_GPU_OVERFLOW);
        return;
    }
    const uint32_t bytes = num_elems * 4u;
    if (!claim_decode_wait_slot(mem, slot, COMM_V5_OP_ALLREDUCE, bytes, 4u)) return;

    const uint64_t wait_seq = mem.ctl->split_pending_seq[slot];
    const uint32_t parity   = static_cast<uint32_t>(wait_seq & 1ull);
    const uint32_t gslot    = decode_gslot(slot, wait_seq);
    const uint32_t ar_rails = active_rails_for(mem, bytes);
    const uint64_t tag      = make_ar_layout_tag(COMM_V5_OP_ALLREDUCE, bytes, 4u);

    if (!multi_cta_wait_peers(mem, gslot, wait_seq, tag, ar_rails, prefetch_ptr, prefetch_bytes)) {
        return;  // Fail-stop!
    }

    const uint32_t gid       = blockIdx.x * 256u + threadIdx.x;
    const uint32_t stride    = gridDim.x * 256u;
    const uint8_t* self_p    = decode_send_ptr(mem, slot, wait_seq);
    reduce_ar_f32_grid(mem, slot, parity, self_p, out_f32, num_elems, gid, stride);

    __syncthreads();
    if (threadIdx.x == 0u) {
        uint32_t arrived = (gridDim.x == 1u) ? 0u : atomic_add_gpu_u32(ptr_cta_done_cnt(mem, gslot), 1u);
        if (arrived + 1u == gridDim.x) {
            *ptr_cta_enter_cnt(mem, gslot) = 0u;
            if (gridDim.x > 1u) *ptr_cta_done_cnt(mem, gslot) = 0u;
            st_rel_gpu_u32(&mem.ctl->split_pending_valid[slot], DEC_SLOT_IDLE);
        }
    }
}

// ============================================================================
// 3. Fused Split-Phase Wait + Exact Rank-Ordered FP32 Reduce + Overflow-Safe FP32 RMSNorm
// ============================================================================
static constexpr uint32_t NORM_SMEM_MAX = 8192u;

__global__ __launch_bounds__(256, 2)
void ar_wait_fp32_rmsnorm_kernel(
    CommV5DevMem mem,
    const float* __restrict__ resid_f32,
    const void* __restrict__ weight,
    int w_is_bf16,
    float eps,
    __nv_bfloat16* __restrict__ norm_out_bf16,
    float* __restrict__ norm_out_f32,
    float* __restrict__ save_f32,
    uint32_t rows,
    uint32_t width,
    uint32_t slot,
    const uint8_t* __restrict__ prefetch_ptr,
    uint32_t prefetch_bytes)
{
    if (rows == 0u || width == 0u || slot >= COMM_V5_DECODE_SLOTS) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) set_gpu_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    constexpr uint32_t MAX_F32 = COMM_V5_DECODE_SLOT_BYTES / 4u;
    if (rows > MAX_F32 || width > MAX_F32 || uint64_t(rows) * uint64_t(width) > uint64_t(MAX_F32)) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) set_gpu_err(mem, COMM_V5_ERR_GPU_OVERFLOW);
        return;
    }
    const uint32_t bytes = rows * width * 4u;
    if (!claim_decode_wait_slot(mem, slot, COMM_V5_OP_ALLREDUCE, bytes, 4u)) return;

    const uint64_t wait_seq = mem.ctl->split_pending_seq[slot];
    const uint32_t parity   = static_cast<uint32_t>(wait_seq & 1ull);
    const uint32_t gslot    = decode_gslot(slot, wait_seq);
    const uint32_t ar_rails = active_rails_for(mem, bytes);
    const uint64_t tag      = make_ar_layout_tag(COMM_V5_OP_ALLREDUCE, bytes, 4u);

    if (!multi_cta_wait_peers(mem, gslot, wait_seq, tag, ar_rails, prefetch_ptr, prefetch_bytes)) {
        return;  // Fail-stop!
    }

    __shared__ float sm_row[NORM_SMEM_MAX];
    __shared__ float sm_warp[8];
    __shared__ float sm_wmax[8];
    __shared__ float sm_inv;
    __shared__ float sm_amax;
    __shared__ uint32_t sm_need_scale;

    const uint32_t tid    = threadIdx.x;
    const uint32_t warp   = tid >> 5u;
    const uint32_t lane   = tid & 31u;
    const uint8_t* self_p = decode_send_ptr(mem, slot, wait_seq);
    const bool use_smem   = (width <= NORM_SMEM_MAX);
    const __nv_bfloat16* w_bf = reinterpret_cast<const __nv_bfloat16*>(weight);
    const float* w_f32        = reinterpret_cast<const float*>(weight);

    for (uint32_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const uint64_t row_off = uint64_t(row) * uint64_t(width);
        float ss   = 0.0f;
        float amax = 0.0f;

        for (uint32_t c = tid; c < width; c += 256u) {
            uint64_t idx = row_off + c;
            float acc = 0.0f;
            for (uint32_t r = 0u; r < mem.ranks; r++) {
                const uint8_t* rp = (r == mem.rank) ? self_p : decode_recv_ptr(mem, slot, parity, r);
                acc += reinterpret_cast<const float*>(rp)[idx];
            }
            if (resid_f32) acc += resid_f32[idx];
            if (use_smem)  sm_row[c] = acc;
            if (save_f32)  save_f32[idx] = acc;
            amax = fmaxf(amax, fabsf(acc));
            ss  += acc * acc;
        }

        ss   = warp_sum_f32(ss);
        amax = warp_max_f32(amax);
        if (lane == 0u) {
            sm_warp[warp] = ss;
            sm_wmax[warp] = amax;
        }
        __syncthreads();

        if (tid == 0u) {
            float total = 0.0f;
            float rmax  = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; w++) {
                total += sm_warp[w];
                rmax   = fmaxf(rmax, sm_wmax[w]);
            }
            sm_amax = rmax;
            if (isfinite(total) || !isfinite(rmax) || rmax == 0.0f) {
                sm_need_scale = 0u;
                sm_inv        = __frcp_rn(__fsqrt_rn(total / float(width) + eps));
            } else {
                sm_need_scale = 1u;
            }
        }
        __syncthreads();

        if (sm_need_scale != 0u) {
            const float inv_amax = __frcp_rn(sm_amax);
            float s_ss = 0.0f;
            for (uint32_t c = tid; c < width; c += 256u) {
                uint64_t idx = row_off + c;
                float val = 0.0f;
                if (use_smem) {
                    val = sm_row[c];
                } else if (save_f32) {
                    val = save_f32[idx];
                } else {
                    for (uint32_t r = 0u; r < mem.ranks; r++) {
                        const uint8_t* rp = (r == mem.rank) ? self_p : decode_recv_ptr(mem, slot, parity, r);
                        val += reinterpret_cast<const float*>(rp)[idx];
                    }
                    if (resid_f32) val += resid_f32[idx];
                }
                float sv = val * inv_amax;
                s_ss += sv * sv;
            }
            s_ss = warp_sum_f32(s_ss);
            if (lane == 0u) sm_warp[warp] = s_ss;
            __syncthreads();
            if (tid == 0u) {
                float stotal = 0.0f;
#pragma unroll
                for (int w = 0; w < 8; w++) stotal += sm_warp[w];
                float scaled_eps = (eps * inv_amax) * inv_amax;
                sm_inv = __frcp_rn(sm_amax * __fsqrt_rn(stotal / float(width) + scaled_eps));
            }
            __syncthreads();
        }

        const float inv = sm_inv;
        for (uint32_t c = tid; c < width; c += 256u) {
            uint64_t idx = row_off + c;
            float val = 0.0f;
            if (use_smem) {
                val = sm_row[c];
            } else if (save_f32) {
                val = save_f32[idx];
            } else {
                for (uint32_t r = 0u; r < mem.ranks; r++) {
                    const uint8_t* rp = (r == mem.rank) ? self_p : decode_recv_ptr(mem, slot, parity, r);
                    val += reinterpret_cast<const float*>(rp)[idx];
                }
                if (resid_f32) val += resid_f32[idx];
            }
            float wv = w_is_bf16 ? __bfloat162float(w_bf[c]) : w_f32[c];
            float y  = (val * inv) * wv;
            if (norm_out_f32)  norm_out_f32[idx]  = y;
            if (norm_out_bf16) norm_out_bf16[idx] = __float2bfloat16_rn(y);
        }
        __syncthreads();
    }

    if (threadIdx.x == 0u) {
        uint32_t arrived = (gridDim.x == 1u) ? 0u : atomic_add_gpu_u32(ptr_cta_done_cnt(mem, gslot), 1u);
        if (arrived + 1u == gridDim.x) {
            *ptr_cta_enter_cnt(mem, gslot) = 0u;
            if (gridDim.x > 1u) *ptr_cta_done_cnt(mem, gslot) = 0u;
            st_rel_gpu_u32(&mem.ctl->split_pending_valid[slot], DEC_SLOT_IDLE);
        }
    }
}

// ============================================================================
// 4. Single-Shot Ragged AllGather (down_proj slice + 3-Field Router)
//    Carries (biased, sig, id) = 12 B/cand = 192 B/row for top_k=16!
// ============================================================================
__global__ __launch_bounds__(256, 2)
void allgather_down_router_send_kernel(
    CommV5DevMem mem,
    CommV5DownRouterDesc desc,
    const __nv_bfloat16* __restrict__ local_down,
    const CommV5RouterCand* __restrict__ local_cands,
    uint32_t rows,
    uint32_t slot)
{
    const uint32_t tid = threadIdx.x;
    uint32_t top_k = 0u;
    if (rows == 0u || slot >= COMM_V5_DECODE_SLOTS || !validate_down_router_desc(desc, mem.ranks, top_k)) {
        if (tid == 0u) set_gpu_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    if (rows > COMM_V5_DECODE_SLOT_BYTES) {
        if (tid == 0u) set_gpu_err(mem, COMM_V5_ERR_GPU_OVERFLOW);
        return;
    }

    const uint32_t my_cols   = desc.down_cols[mem.rank];
    const uint32_t my_down_b = (my_cols * 2u + 7u) & ~7u;
    const uint32_t my_row_b  = my_down_b + top_k * uint32_t(sizeof(CommV5RouterCand));
    uint32_t max_row_b = my_row_b;
#pragma unroll
    for (uint32_t r = 0u; r < COMM_V5_MAX_RANKS; r++) {
        if (r < mem.ranks) {
            uint32_t rb = down_router_row_bytes32(desc.down_cols[r], top_k);
            if (rb > max_row_b) max_row_b = rb;
        }
    }
    if (max_row_b == 0u || max_row_b > COMM_V5_DECODE_SLOT_BYTES ||
        rows > (COMM_V5_DECODE_SLOT_BYTES / max_row_b)) {
        if (tid == 0u) set_gpu_err(mem, COMM_V5_ERR_GPU_OVERFLOW);
        return;
    }
    const uint32_t my_bytes   = rows * my_row_b;
    const uint32_t max_bytes  = rows * max_row_b;
    const uint64_t layout_tag = hash_down_router_desc64(desc, mem.ranks, rows, top_k);

    __shared__ uint64_t sm_ring_idx;
    __shared__ uint64_t sm_seq;
    __shared__ uint32_t sm_ok;

    if (mem.credit_fast != 0u) {
        if (tid < 32u) {
            uint64_t ridx = 0ull, rseq = 0ull;
            bool ok = begin_decode_credit_warp0(
                mem, slot, &mem.ctl->split_pending_valid[slot], DEC_SLOT_IDLE, DEC_SLOT_SENDING, ridx, rseq);
            if (tid == 0u) {
                sm_ok       = ok ? 1u : 0u;
                sm_ring_idx = ridx;
                sm_seq      = rseq;
            }
        }
    } else if (tid == 0u) {
        if (check_fault_fast(mem)) {
            sm_ok = 0u;
        } else if (atomic_cas_gpu_u32(&mem.ctl->split_pending_valid[slot], DEC_SLOT_IDLE, DEC_SLOT_SENDING) != DEC_SLOT_IDLE) {
            set_gpu_err(mem, COMM_V5_ERR_INVALID_ARG);
            sm_ok = 0u;
        } else {
            const uint64_t seq      = mem.ctl->decode_slot_seq[slot] + 1ull;
            mem.ctl->decode_slot_seq[slot] = seq;
            const uint32_t gslot    = decode_gslot(slot, seq);
            const bool has_prev     = (*ptr_slot_has_sent(mem, gslot) != 0u);
            const uint64_t prev_seq = *ptr_slot_last_seq(mem, gslot);
            const uint64_t idx      = reserve_ring_idx(mem);
            const bool ok           = wait_ring_and_slot_credit(mem, idx, has_prev, gslot, prev_seq);
            sm_ok       = ok ? 1u : 0u;
            sm_ring_idx = idx;
            sm_seq      = seq;
        }
    }
    __syncthreads();
    if (sm_ok == 0u) return;

    uint8_t* send_base = decode_send_ptr(mem, slot, sm_seq);
    for (uint32_t row = 0u; row < rows; row++) {
        uint8_t* dst_row              = send_base + uint64_t(row) * my_row_b;
        const __nv_bfloat16* src_down = local_down + uint64_t(row) * my_cols;
        __nv_bfloat16* dst_down       = reinterpret_cast<__nv_bfloat16*>(dst_row);
        for (uint32_t c = tid; c < my_cols; c += 256u) {
            dst_down[c] = src_down[c];
        }
        if (tid < top_k) {
            CommV5RouterCand* dst_c = reinterpret_cast<CommV5RouterCand*>(dst_row + my_down_b);
            dst_c[tid] = local_cands[uint64_t(row) * top_k + tid];
        }
    }
    __syncthreads();

    if (tid == 0u) {
        const uint32_t gslot = decode_gslot(slot, sm_seq);
        CommV5WorkItem* wi   = &mem.ctl->ring[sm_ring_idx % COMM_V5_RING_CAP];
        if (mem.credit_fast != 0u) {
            wi->epoch      = mem.epoch;
            wi->seq        = sm_seq;
            wi->layout_tag = layout_tag;
            wi->op         = COMM_V5_OP_ALLGATHER_RAG;
            wi->slot       = slot;
            wi->bytes      = my_bytes;
            wi->flags      = COMM_V5_WFLAG_DEC_PARITY_SEND;
            wi->aux0       = max_bytes;
            wi->aux1       = rows;
            *ptr_slot_last_seq(mem, gslot)          = sm_seq;
            *ptr_slot_has_sent(mem, gslot)          = slot_sent_flag_for_rails(active_rails_for(mem, max_bytes));
            if (mem.gpu_ctl != nullptr && slot < COMM_V5_SLOT_AUX) {
                mem.ctl->decode_slot_seq[slot]      = sm_seq;
            }
            mem.ctl->split_pending_seq[slot]        = sm_seq;
            mem.ctl->split_pending_bytes[slot]      = max_bytes;
            mem.ctl->split_pending_op[slot]         = COMM_V5_OP_ALLGATHER_RAG;
            mem.ctl->split_pending_aux[slot]        = rows;
            mem.ctl->split_pending_desc[slot]       = desc;
            mem.ctl->split_pending_desc[slot].top_k = top_k;
            fence_sys();
            st_rel_sys_u64(&wi->tag, sm_ring_idx);
            st_rel_gpu_u32(&mem.ctl->split_pending_valid[slot], DEC_SLOT_SENT);
        } else {
            fence_sys();
            wi->epoch      = mem.epoch;
            wi->seq        = sm_seq;
            wi->layout_tag = layout_tag;
            wi->op         = COMM_V5_OP_ALLGATHER_RAG;
            wi->slot       = slot;
            wi->bytes      = my_bytes;
            wi->flags      = COMM_V5_WFLAG_DEC_PARITY_SEND;
            wi->aux0       = max_bytes;
            wi->aux1       = rows;
            *ptr_slot_last_seq(mem, gslot)      = sm_seq;
            *ptr_slot_has_sent(mem, gslot)      = 1u;
            mem.ctl->decode_last_send_seq[slot] = sm_seq;
            mem.ctl->decode_has_sent[slot]      = 1u;
            mem.ctl->split_pending_seq[slot]    = sm_seq;
            mem.ctl->split_pending_bytes[slot]  = max_bytes;
            mem.ctl->split_pending_op[slot]     = COMM_V5_OP_ALLGATHER_RAG;
            mem.ctl->split_pending_aux[slot]          = rows;
            mem.ctl->split_pending_desc[slot]         = desc;
            mem.ctl->split_pending_desc[slot].top_k   = top_k;
            st_rel_gpu_u32(&mem.ctl->split_pending_valid[slot], DEC_SLOT_SENT);
            st_rel_sys_u64(&wi->tag, sm_ring_idx);
        }
    }
}

__device__ __forceinline__ bool cand_valid(const CommV5RouterCand& c) {
    return (c.id != 0xFFFFFFFFu) && !isnan(c.biased) && !(isinf(c.biased) && c.biased < 0.0f);
}

__device__ __forceinline__ bool cand_better(float sa, uint32_t ia, float sb, uint32_t ib) {
    return (sa > sb) || (sa == sb && ia < ib);
}

// Warp-0 parallel Top-K merge across total_cands <= 96 (12x faster than serial tid==0, 0-byte diff!)
__device__ __forceinline__ void warp0_merge_topk(
    const CommV5RouterCand* sm_cands,
    uint8_t* sm_used,
    float* sm_win_biased,
    float* sm_win_sig,
    uint32_t* sm_win_id,
    uint32_t total_cands,
    uint32_t top_k,
    float route_scale,
    uint32_t row,
    float* out_biased_opt,
    float* out_sig_opt,
    float* out_gates_opt,
    uint32_t* out_ids,
    uint32_t lane)
{
    float sig_sum = 0.0f;
    for (uint32_t k = 0u; k < top_k; k++) {
        int      best_ci = -1;
        float    best_b  = 0.0f;
        uint32_t best_id = 0xFFFFFFFFu;
        for (uint32_t ci = lane; ci < total_cands; ci += 32u) {
            if (sm_used[ci] || !cand_valid(sm_cands[ci])) continue;
            const float b     = sm_cands[ci].biased;
            const uint32_t id = sm_cands[ci].id;
            if (best_ci < 0 || cand_better(b, id, best_b, best_id)) {
                best_ci = int(ci);
                best_b  = b;
                best_id = id;
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            int      oci = __shfl_xor_sync(0xFFFFFFFFu, best_ci, off);
            float    ob  = __shfl_xor_sync(0xFFFFFFFFu, best_b,  off);
            uint32_t oid = __shfl_xor_sync(0xFFFFFFFFu, best_id, off);
            if (oci >= 0 && (best_ci < 0 || cand_better(ob, oid, best_b, best_id) ||
                             (ob == best_b && oid == best_id && oci < best_ci))) {
                best_ci = oci;
                best_b  = ob;
                best_id = oid;
            }
        }
        if (lane == 0u) {
            if (best_ci >= 0) {
                sm_used[best_ci] = 1u;
                sm_win_biased[k] = sm_cands[best_ci].biased;
                sm_win_sig[k]    = sm_cands[best_ci].sig;
                sm_win_id[k]     = sm_cands[best_ci].id;
                sig_sum         += sm_cands[best_ci].sig;
            } else {
                sm_win_biased[k] = -INFINITY;
                sm_win_sig[k]    = 0.0f;
                sm_win_id[k]     = 0xFFFFFFFFu;
            }
        }
        __syncwarp();
    }
    sig_sum = __shfl_sync(0xFFFFFFFFu, sig_sum, 0);
    if (lane < top_k) {
        const uint64_t oidx = uint64_t(row) * top_k + lane;
        out_ids[oidx] = sm_win_id[lane];
        if (out_biased_opt) out_biased_opt[oidx] = sm_win_biased[lane];
        if (out_sig_opt)    out_sig_opt[oidx]    = sm_win_sig[lane];
        if (out_gates_opt) {
            out_gates_opt[oidx] = (sig_sum > 0.0f) ? ((sm_win_sig[lane] / sig_sum) * route_scale) : 0.0f;
        }
    }
}

template <bool DrFast>
struct TopKSharedStorage {
    SortCandV5 top[48];
};
template <>
struct TopKSharedStorage<true> {
    uint64_t top_key[48];
};

template <bool DrFast>
__global__ __launch_bounds__(256, 2)
void allgather_down_router_wait_kernel(
    CommV5DevMem mem,
    CommV5DownRouterDesc desc,
    __nv_bfloat16* __restrict__ out_down,
    float* __restrict__ out_biased_opt,
    float* __restrict__ out_sig_opt,
    float* __restrict__ out_gates_opt,
    uint32_t* __restrict__ out_ids,
    uint32_t rows,
    uint32_t slot,
    uint32_t mode_flags)
{
    const uint32_t tid = threadIdx.x;
    __shared__ uint32_t sm_top_k, sm_max_row_b, sm_init_ok;
    __shared__ uint64_t sm_tag;
    if (tid == 0u) {
        uint32_t tk = 0u;
        uint32_t ok = (rows > 0u && slot < COMM_V5_DECODE_SLOTS &&
                       validate_down_router_desc(desc, mem.ranks, tk)) ? 1u : 0u;
        if (!ok) {
            set_gpu_err(mem, COMM_V5_ERR_INVALID_ARG);
        } else if (rows > COMM_V5_DECODE_SLOT_BYTES) {
            set_gpu_err(mem, COMM_V5_ERR_GPU_OVERFLOW);
            ok = 0u;
        } else {
            uint32_t mrb = 0u;
            for (uint32_t r = 0u; r < mem.ranks; r++) {
                uint32_t rb = down_router_row_bytes32(desc.down_cols[r], tk);
                if (rb > mrb) mrb = rb;
            }
            if (mrb == 0u || mrb > COMM_V5_DECODE_SLOT_BYTES || rows > (COMM_V5_DECODE_SLOT_BYTES / mrb)) {
                set_gpu_err(mem, COMM_V5_ERR_GPU_OVERFLOW);
                ok = 0u;
            } else {
                sm_top_k     = tk;
                sm_max_row_b = mrb;
                sm_tag       = hash_down_router_desc64(desc, mem.ranks, rows, tk);
            }
        }
        sm_init_ok = ok;
    }
    __syncthreads();
    if (sm_init_ok == 0u) return;

    const uint32_t top_k     = sm_top_k;
    const uint32_t max_bytes = rows * sm_max_row_b;
    const uint64_t layout_tag = sm_tag;
    const bool desc_ok = (tid == 0u)
        ? down_router_desc_equal(mem.ctl->split_pending_desc[slot], desc, top_k, mem.ranks)
        : true;
    if (!claim_decode_wait_slot(mem, slot, COMM_V5_OP_ALLGATHER_RAG, max_bytes, rows, desc_ok)) {
        return;
    }

    const uint64_t wait_seq = mem.ctl->split_pending_seq[slot];
    const uint32_t parity   = static_cast<uint32_t>(wait_seq & 1ull);
    const uint32_t gslot    = decode_gslot(slot, wait_seq);
    const uint32_t ar_rails = active_rails_for(mem, max_bytes);

    if (!multi_cta_wait_peers(mem, gslot, wait_seq, layout_tag, ar_rails, nullptr, 0u)) {
        return;  // Fail-stop!
    }

    const uint8_t* self_p   = decode_send_ptr(mem, slot, wait_seq);
    const float route_scale = (desc.route_scale != 0.0f) ? desc.route_scale : 1.0f;

    __shared__ CommV5RouterCand           sm_cands[COMM_V5_MAX_RANKS * COMM_V5_ROUTER_TOP_K];
    __shared__ uint8_t                    sm_used[COMM_V5_MAX_RANKS * COMM_V5_ROUTER_TOP_K];
    __shared__ TopKSharedStorage<DrFast>  sm_top_buf;
    __shared__ float                      sm_win_biased[COMM_V5_ROUTER_TOP_K];
    __shared__ float                      sm_win_sig[COMM_V5_ROUTER_TOP_K];
    __shared__ uint32_t                   sm_win_id[COMM_V5_ROUTER_TOP_K];

    const uint32_t total_cands = mem.ranks * top_k;
    const bool use_bitonic = (mode_flags & DEC_MODE_BITONIC_ROUTER) != 0u;

    for (uint32_t row = blockIdx.x; row < rows; row += gridDim.x) {
        __nv_bfloat16* dst_row = out_down + uint64_t(row) * desc.total_down_cols;
        if constexpr (DrFast) {
            const uint32_t warp = tid >> 5u;
            const uint32_t lane = tid & 31u;
            if (warp < mem.ranks) {
                const uint32_t r        = warp;
                const uint32_t r_cols   = desc.down_cols[r];
                const uint32_t r_off    = desc.down_offs[r];
                const uint32_t r_down_b = static_cast<uint32_t>((uint64_t(r_cols) * 2ull + 7ull) & ~7ull);
                const uint32_t r_row_b  = r_down_b + top_k * uint32_t(sizeof(CommV5RouterCand));
                const uint8_t* r_base   = (r == mem.rank) ? self_p : decode_recv_ptr(mem, slot, parity, r);
                const uint8_t* src_row  = r_base + uint64_t(row) * r_row_b;
                const __nv_bfloat16* src_down = reinterpret_cast<const __nv_bfloat16*>(src_row);
                __nv_bfloat16* dst_seg = dst_row + r_off;
                if (r_cols > 0u) {
                    if (((reinterpret_cast<uintptr_t>(dst_seg) | reinterpret_cast<uintptr_t>(src_down)) & 15u) == 0u &&
                        (r_cols & 7u) == 0u) {
                        const uint32_t n_v4 = r_cols >> 3u;
                        for (uint32_t c = lane; c < n_v4; c += 32u) {
                            reinterpret_cast<uint4*>(dst_seg)[c] = reinterpret_cast<const uint4*>(src_down)[c];
                        }
                    } else {
                        for (uint32_t c = lane; c < r_cols; c += 32u) {
                            dst_seg[c] = src_down[c];
                        }
                    }
                }
                if (lane < top_k) {
                    uint32_t ci  = r * top_k + lane;
                    sm_cands[ci] = reinterpret_cast<const CommV5RouterCand*>(src_row + r_down_b)[lane];
                    if (!use_bitonic) sm_used[ci] = 0u;
                }
            }
        } else {
            for (uint32_t r = 0u; r < mem.ranks; r++) {
                const uint32_t r_cols   = desc.down_cols[r];
                const uint32_t r_off    = desc.down_offs[r];
                const uint32_t r_down_b = static_cast<uint32_t>((uint64_t(r_cols) * 2ull + 7ull) & ~7ull);
                const uint32_t r_row_b  = r_down_b + top_k * uint32_t(sizeof(CommV5RouterCand));
                const uint8_t* r_base   = (r == mem.rank) ? self_p : decode_recv_ptr(mem, slot, parity, r);
                const uint8_t* src_row  = r_base + uint64_t(row) * r_row_b;
                const __nv_bfloat16* src_down = reinterpret_cast<const __nv_bfloat16*>(src_row);
                __nv_bfloat16* dst_seg = dst_row + r_off;
                if (((reinterpret_cast<uintptr_t>(dst_seg) | reinterpret_cast<uintptr_t>(src_down)) & 15u) == 0u &&
                    (r_cols & 7u) == 0u) {
                    const uint32_t n_v4 = r_cols >> 3u;
                    for (uint32_t c = tid; c < n_v4; c += 256u) {
                        reinterpret_cast<uint4*>(dst_seg)[c] = reinterpret_cast<const uint4*>(src_down)[c];
                    }
                } else {
                    for (uint32_t c = tid; c < r_cols; c += 256u) {
                        dst_seg[c] = src_down[c];
                    }
                }
                if (tid < top_k) {
                    uint32_t ci  = r * top_k + tid;
                    sm_cands[ci] = reinterpret_cast<const CommV5RouterCand*>(src_row + r_down_b)[tid];
                    if (!use_bitonic) sm_used[ci] = 0u;
                }
            }
        }
        __syncthreads();

        if (use_bitonic) {
            if constexpr (DrFast) {
                block_bitonic_merge_topk_fast(sm_cands, sm_top_buf.top_key, total_cands, top_k, route_scale, row,
                                              out_biased_opt, out_sig_opt, out_gates_opt, out_ids, tid);
            } else {
                block_bitonic_merge_topk(sm_cands, sm_top_buf.top, total_cands, top_k, route_scale, row,
                                         out_biased_opt, out_sig_opt, out_gates_opt, out_ids, tid);
            }
        } else if (tid < 32u) {
            warp0_merge_topk(sm_cands, sm_used, sm_win_biased, sm_win_sig, sm_win_id,
                             total_cands, top_k, route_scale, row,
                             out_biased_opt, out_sig_opt, out_gates_opt, out_ids, tid);
        }
        __syncthreads();
    }

    if (tid == 0u) {
        uint32_t arrived = (gridDim.x == 1u) ? 0u : atomic_add_gpu_u32(ptr_cta_done_cnt(mem, gslot), 1u);
        if (arrived + 1u == gridDim.x) {
            *ptr_cta_enter_cnt(mem, gslot) = 0u;
            if (gridDim.x > 1u) *ptr_cta_done_cnt(mem, gslot) = 0u;
            st_rel_gpu_u32(&mem.ctl->split_pending_valid[slot], DEC_SLOT_IDLE);
        }
    }
}

// ============================================================================
// 5. v7/v8 Fused Multi-CTA 1-Kernel Decode Collectives
//    All CTAs help stage in parallel -> gpu_ctl staging & arrival barriers
//    (eliminates HOST_NUMA follower polling storms + single-CTA copy bottleneck!)
// ============================================================================
__device__ __forceinline__ bool fused_follower_wait_seq(
    const CommV5DevMem& mem, uint32_t slot, uint32_t expected_op, uint32_t expected_bytes,
    uint64_t& out_seq, bool wait_staging_or_waiting)
{
    __shared__ uint64_t sm_fseq;
    __shared__ uint32_t sm_fok;
    if (threadIdx.x == 0u) {
        uint32_t ok = (blockIdx.x < 64u) ? 1u : 0u;
        if (blockIdx.x >= 64u) set_gpu_err(mem, COMM_V5_ERR_INVALID_ARG);
        uint64_t sq = 0ull;
        if (ok != 0u) {
            const uint64_t t0 = (mem.timeout_ns != 0ull) ? globaltimer_ns() : 0ull;
            uint32_t spin = 0u;
            uint32_t* fv_p = ptr_fused_valid(mem, slot);
            const bool use_gpu = (mem.gpu_ctl != nullptr);
            // Yield briefly so follower CTAs do not contend with CTA 0's HBM slot CAS & work_tail atomic
            sleep_ns(128u);
            for (;;) {
                uint32_t st = use_gpu ? ld_relaxed_gpu_u32(fv_p) : ld_vol_global_u32(fv_p);
                const bool ready = (st == DEC_SLOT_WAITING) || (wait_staging_or_waiting && st == DEC_SLOT_STAGING);
                if (ready) {
                    st = ld_acq_gpu_u32(fv_p);
                    if (st == DEC_SLOT_WAITING || (wait_staging_or_waiting && st == DEC_SLOT_STAGING)) {
                        uint32_t g_act = *ptr_fused_grid(mem, slot);
                        uint32_t op_a  = *ptr_fused_op(mem, slot);
                        uint32_t b_a   = *ptr_fused_bytes(mem, slot);
                        sq             = *ptr_fused_seq(mem, slot);
                        if (g_act != gridDim.x || op_a != expected_op || b_a != expected_bytes) {
                            set_gpu_err(mem, COMM_V5_ERR_INVALID_ARG);
                            ok = 0u;
                            break;
                        }
                        unsigned long long bit  = 1ull << blockIdx.x;
                        unsigned long long prev = atomicOr(
                            reinterpret_cast<unsigned long long*>(ptr_fused_mask(mem, slot)), bit);
                        uint32_t st_chk = ld_relaxed_gpu_u32(fv_p);
                        if ((prev & bit) != 0ull ||
                            !(st_chk == DEC_SLOT_WAITING || (wait_staging_or_waiting && st_chk == DEC_SLOT_STAGING))) {
                            set_gpu_err(mem, COMM_V5_ERR_INVALID_ARG);
                            ok = 0u;
                            break;
                        }
                        break;
                    }
                }
                if ((spin & 31u) == 31u && check_fault_fast(mem)) {
                    ok = 0u;
                    break;
                }
                if (++spin >= 64u && mem.timeout_ns != 0ull && (globaltimer_ns() - t0) > mem.timeout_ns) {
                    set_gpu_err(mem, COMM_V5_ERR_GPU_TIMEOUT);
                    ok = 0u;
                    break;
                }
                sleep_adaptive(spin, 128u);
            }
        }
        sm_fseq = sq;
        sm_fok  = ok;
    }
    __syncthreads();
    out_seq = sm_fseq;
    return sm_fok != 0u;
}

template <bool AddResidual = false, bool AstEarly = false, bool GatherOwned = false>
__global__ __launch_bounds__(256, 2)
void ar_bf16_fused_kernel(
    CommV5DevMem mem,
    const __nv_bfloat16* local_in,
    __nv_bfloat16* out_bf16,
    uint32_t num_elems,
    uint32_t slot,
    const uint8_t* __restrict__ prefetch_ptr,
    uint32_t prefetch_bytes,
    uint32_t row_stride = 0u,
    const uint32_t* d_active_rows = nullptr,
    const uint32_t* row_owners = nullptr)
{
    const uint32_t tid = threadIdx.x;
    if (num_elems == 0u || slot >= COMM_V5_DECODE_SLOTS) {
        if (blockIdx.x == 0u && tid == 0u) set_gpu_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    if (num_elems > (COMM_V5_DECODE_SLOT_BYTES / 2u)) {
        if (blockIdx.x == 0u && tid == 0u) set_gpu_err(mem, COMM_V5_ERR_GPU_OVERFLOW);
        return;
    }
    const uint32_t bytes      = num_elems * 2u;
    const uint64_t tag        = make_ar_layout_tag(COMM_V5_OP_ALLREDUCE, bytes,
        GatherOwned ? (0x80000000u | row_stride) : 2u);
    const bool direct_staged  = (local_in == nullptr);
    const bool single_stage   = direct_staged || (bytes <= 32768u);
    uint64_t wait_seq         = 0ull;
    uint64_t tr_enter         = 0ull;
    uint64_t tr_credit        = 0ull;
    uint64_t tr_doorbell      = 0ull;
    uint64_t tr_first_rx      = 0ull;
    uint64_t tr_last_rx       = 0ull;
    __shared__ uint64_t sm_ring_idx;
    __shared__ uint64_t sm_seq;
    __shared__ uint32_t sm_ok;

    if (blockIdx.x == 0u) {
        if (mem.credit_fast != 0u) {
            if (tid < 32u) {
                if (__builtin_expect(mem.trace_enabled != 0u && tid == 0u, 0)) tr_enter = globaltimer_ns();
                uint64_t ridx = 0ull, rseq = 0ull;
                bool ok = begin_decode_credit_warp0(
                    mem, slot, ptr_fused_valid(mem, slot), DEC_SLOT_IDLE, DEC_SLOT_SENDING, ridx, rseq);
                if (tid == 0u) {
                    if (__builtin_expect(mem.trace_enabled != 0u, 0)) tr_credit = globaltimer_ns();
                    sm_ok       = ok ? 1u : 0u;
                    sm_ring_idx = ridx;
                    sm_seq      = rseq;
                    if (ok && !single_stage && gridDim.x > 1u) {
                        *ptr_fused_mask(mem, slot)  = 0ull;
                        *ptr_fused_grid(mem, slot)  = gridDim.x;
                        *ptr_fused_op(mem, slot)    = COMM_V5_OP_ALLREDUCE;
                        *ptr_fused_bytes(mem, slot) = bytes;
                        *ptr_fused_seq(mem, slot)   = rseq;
                        st_rel_gpu_u32(ptr_fused_valid(mem, slot), DEC_SLOT_STAGING);
                    }
                }
            }
        } else if (tid == 0u) {
            if (__builtin_expect(mem.trace_enabled != 0u, 0)) tr_enter = globaltimer_ns();
            if (check_fault_fast(mem)) {
                sm_ok = 0u;
            } else if (atomic_cas_gpu_u32(ptr_fused_valid(mem, slot), DEC_SLOT_IDLE, DEC_SLOT_SENDING) != DEC_SLOT_IDLE) {
                set_gpu_err(mem, COMM_V5_ERR_INVALID_ARG);
                sm_ok = 0u;
            } else {
                const uint64_t seq      = mem.ctl->decode_slot_seq[slot] + 1ull;
                mem.ctl->decode_slot_seq[slot] = seq;
                const uint32_t gslot    = decode_gslot(slot, seq);
                const bool has_prev     = (*ptr_slot_has_sent(mem, gslot) != 0u);
                const uint64_t prev_seq = *ptr_slot_last_seq(mem, gslot);
                const uint64_t idx      = reserve_ring_idx(mem);
                const bool ok           = wait_ring_and_slot_credit(mem, idx, has_prev, gslot, prev_seq);
                if (__builtin_expect(mem.trace_enabled != 0u, 0)) tr_credit = globaltimer_ns();
                sm_ok       = ok ? 1u : 0u;
                sm_ring_idx = idx;
                sm_seq      = seq;
                if (ok && !single_stage && gridDim.x > 1u) {
                    *ptr_fused_mask(mem, slot)  = 0ull;
                    *ptr_fused_grid(mem, slot)  = gridDim.x;
                    *ptr_fused_op(mem, slot)    = COMM_V5_OP_ALLREDUCE;
                    *ptr_fused_bytes(mem, slot) = bytes;
                    *ptr_fused_seq(mem, slot)   = seq;
                    st_rel_gpu_u32(ptr_fused_valid(mem, slot), DEC_SLOT_STAGING);
                }
            }
        }
        __syncthreads();
        if (sm_ok == 0u) return;
        wait_seq = sm_seq;
    } else {
        if (!fused_follower_wait_seq(mem, slot, COMM_V5_OP_ALLREDUCE, bytes, wait_seq, !single_stage)) return;
    }

    const uint32_t gslot  = decode_gslot(slot, wait_seq);
    const uint32_t gid    = blockIdx.x * 256u + tid;
    const uint32_t stride = gridDim.x * 256u;
    uint8_t* dst = decode_send_ptr(mem, slot, wait_seq);

    if (!direct_staged) {
        if (single_stage) {
            if (blockIdx.x == 0u) {
                copy_bytes_cta(dst, reinterpret_cast<const uint8_t*>(local_in), bytes, tid);
                __syncthreads();
            }
        } else {
            copy_bytes_grid(dst, reinterpret_cast<const uint8_t*>(local_in), bytes, gid, stride);
            if (!fused_stage_barrier(mem, gslot, tid)) return;
        }
    }

    const uint32_t ar_rails = active_rails_for(mem, bytes);
    if (blockIdx.x == 0u) {
        if (tid == 0u) {
            CommV5WorkItem* wi = &mem.ctl->ring[sm_ring_idx % COMM_V5_RING_CAP];
            if (mem.credit_fast != 0u) {
                wi->epoch      = mem.epoch;
                wi->seq        = wait_seq;
                wi->layout_tag = tag;
                wi->op         = COMM_V5_OP_ALLREDUCE;
                wi->slot       = slot;
                wi->bytes      = bytes;
                wi->flags      = COMM_V5_WFLAG_DEC_PARITY_SEND;
                wi->aux0       = bytes;
                wi->aux1       = 2u;
                *ptr_slot_last_seq(mem, gslot) = wait_seq;
                *ptr_slot_has_sent(mem, gslot) = slot_sent_flag_for_rails(ar_rails);
                if (single_stage || gridDim.x == 1u) {
                    *ptr_fused_mask(mem, slot)  = 0ull;
                    *ptr_fused_grid(mem, slot)  = gridDim.x;
                    *ptr_fused_op(mem, slot)    = COMM_V5_OP_ALLREDUCE;
                    *ptr_fused_bytes(mem, slot) = bytes;
                    *ptr_fused_seq(mem, slot)   = wait_seq;
                }
                fence_sys();
                if (__builtin_expect(mem.trace_enabled != 0u, 0)) tr_doorbell = globaltimer_ns();
                st_rel_sys_u64(&wi->tag, sm_ring_idx);
                st_rel_gpu_u32(ptr_fused_valid(mem, slot), DEC_SLOT_WAITING);
            } else {
                fence_sys();
                wi->epoch      = mem.epoch;
                wi->seq        = wait_seq;
                wi->layout_tag = tag;
                wi->op         = COMM_V5_OP_ALLREDUCE;
                wi->slot       = slot;
                wi->bytes      = bytes;
                wi->flags      = COMM_V5_WFLAG_DEC_PARITY_SEND;
                wi->aux0       = bytes;
                wi->aux1       = 2u;
                *ptr_slot_last_seq(mem, gslot)      = wait_seq;
                *ptr_slot_has_sent(mem, gslot)      = 1u;
                mem.ctl->decode_last_send_seq[slot] = wait_seq;
                mem.ctl->decode_has_sent[slot]      = 1u;
                if (single_stage || gridDim.x == 1u) {
                    *ptr_fused_mask(mem, slot)  = 0ull;
                    *ptr_fused_grid(mem, slot)  = gridDim.x;
                    *ptr_fused_op(mem, slot)    = COMM_V5_OP_ALLREDUCE;
                    *ptr_fused_bytes(mem, slot) = bytes;
                    *ptr_fused_seq(mem, slot)   = wait_seq;
                }
                if (__builtin_expect(mem.trace_enabled != 0u, 0)) tr_doorbell = globaltimer_ns();
                st_rel_gpu_u32(ptr_fused_valid(mem, slot), DEC_SLOT_WAITING);
                st_rel_sys_u64(&wi->tag, sm_ring_idx);
            }
        }
        __syncthreads();
    }

    const uint32_t parity   = static_cast<uint32_t>(wait_seq & 1ull);

    if constexpr(AstEarly) kimi::pdl_launch_dependents();
    if (!multi_cta_wait_peers(mem, gslot, wait_seq, tag, ar_rails, prefetch_ptr, prefetch_bytes,
                              &tr_first_rx, &tr_last_rx)) {
        return;
    }

    const uint8_t* self_p = dst;
    if constexpr (GatherOwned) {
        const uint32_t vectors_per_row = row_stride / 8u;
        auto* out = reinterpret_cast<uint4*>(out_bf16);
        for (uint32_t i = gid; i < num_elems / 8u; i += stride) {
            const uint32_t owner = row_owners[i / vectors_per_row];
            if (owner < mem.ranks) {
                const uint8_t* src = owner == mem.rank ? self_p : decode_recv_ptr(mem, slot, parity, owner);
                out[i] = reinterpret_cast<const uint4*>(src)[i];
            }
        }
    } else {
        reduce_ar_bf16_grid<AddResidual>(mem, slot, parity, self_p, out_bf16, num_elems, gid, stride,
                                         row_stride, d_active_rows);
    }

    __syncthreads();
    if (__builtin_expect(mem.trace_enabled != 0u && blockIdx.x == 0u && tid == 0u, 0)) {
        if (CommV5TraceRec* tr = trace_rec_ptr(mem, sm_ring_idx)) {
            tr->t_enter_ns    = tr_enter;
            tr->t_credit_ns   = tr_credit;
            tr->t_doorbell_ns = tr_doorbell;
            tr->t_first_rx_ns = tr_first_rx;
            tr->t_last_rx_ns  = tr_last_rx;
            tr->t_exit_ns     = globaltimer_ns();
            tr->slot          = slot;
            tr->bytes         = bytes;
        }
    }
    if (tid == 0u) {
        uint32_t arrived = (gridDim.x == 1u) ? 0u : atomic_add_gpu_u32(ptr_cta_done_cnt(mem, gslot), 1u);
        if (arrived + 1u == gridDim.x) {
            *ptr_cta_enter_cnt(mem, gslot) = 0u;
            if (gridDim.x > 1u) *ptr_cta_done_cnt(mem, gslot) = 0u;
            st_rel_gpu_u32(ptr_fused_valid(mem, slot), DEC_SLOT_IDLE);
        }
    }
}

// MS_OWNER staging of one [rows, 10752] FP32 input (routed 3584 + shared 7168 columns) into the
// parity send bank (grid-stride over gid / stride; ar_f32_fused_kernel ms_owner path).
__device__ __forceinline__ void ms_owner_pack_send(uint8_t* dst, const float* local_in, uint32_t rows,
                                                   uint32_t gid, uint32_t stride)
{
    // Pack into decode_send[slot]:
    //   [0 .. rows*7168*4): rank-contiguous shared slices (rows * u_cnt[p] floats per p)
    //   [rows*7168*4 .. rows*10752*4): contiguous routed [rows, 3584] floats
    // Single coalesced pass over all [rows, 10752] floats keeps 100% of threads active!
    const bool src_aligned16 = ((reinterpret_cast<uintptr_t>(local_in) & 15u) == 0u);
    if (src_aligned16) {
        const float4* src4   = reinterpret_cast<const float4*>(local_in);
        float4* dst4         = reinterpret_cast<float4*>(dst);
        const uint32_t tot4  = rows * 2688u;  // 10752 / 4 = 2688
        const uint32_t r_off4 = rows * 1792u; // 7168 / 4 = 1792
        for (uint32_t i4 = gid; i4 < tot4; i4 += stride) {
            uint32_t row  = i4 / 2688u;
            uint32_t col4 = i4 - row * 2688u;
            float4   v    = src4[i4];
            if (col4 < 896u) {
                dst4[uint64_t(r_off4) + uint64_t(row) * 896u + col4] = v;
            } else {
                uint32_t sc4 = col4 - 896u;
                uint32_t p_off4, p_cnt4, lc4;
                if (sc4 < 608u) {
                    uint32_t p = (sc4 >= 304u) ? 1u : 0u;
                    p_off4 = p * 304u;
                    p_cnt4 = 304u;
                    lc4    = sc4 - p_off4;
                } else {
                    uint32_t shi  = sc4 - 608u;
                    uint32_t p_hi = shi / 296u;
                    p_off4 = 608u + p_hi * 296u;
                    p_cnt4 = 296u;
                    lc4    = shi - p_hi * 296u;
                }
                dst4[uint64_t(rows) * p_off4 + uint64_t(row) * p_cnt4 + lc4] = v;
            }
        }
    } else {
        float* dst_f = reinterpret_cast<float*>(dst);
        const uint32_t tot = rows * 10752u;
        for (uint32_t i = gid; i < tot; i += stride) {
            uint32_t row = i / 10752u;
            uint32_t col = i - row * 10752u;
            float v      = local_in[i];
            if (col < 3584u) {
                dst_f[uint64_t(rows) * 7168u + uint64_t(row) * 3584u + col] = v;
            } else {
                uint32_t sc = col - 3584u;
                uint32_t p_off, p_cnt, lc;
                if (sc < 2432u) {
                    uint32_t p = (sc >= 1216u) ? 1u : 0u;
                    p_off = p * 1216u;
                    p_cnt = 1216u;
                    lc    = sc - p_off;
                } else {
                    uint32_t shi  = sc - 2432u;
                    uint32_t p_hi = shi / 1184u;
                    p_off = 2432u + p_hi * 1184u;
                    p_cnt = 1184u;
                    lc    = shi - p_hi * 1184u;
                }
                dst_f[uint64_t(rows) * p_off + uint64_t(row) * p_cnt + lc] = v;
            }
        }
    }
}

// DECODE_MS_OWNER ragged descriptor for the proxy, banked by gslot like the parity send buffer.
// Written by CTA 0 thread 0 after wait_slot_send_credit(gslot) and before the ring doorbell.
template <uint32_t World = 6u>
__device__ __forceinline__ void write_ms_owner_desc(const CommV5DevMem& mem, uint32_t gslot,
                                                    uint32_t rows, uint32_t routed_bytes)
{
    mem.ctl->dec_ms_rows[gslot]         = rows;
    mem.ctl->dec_ms_routed_bytes[gslot] = routed_bytes;
    for (uint32_t p = 0u; p < World; p++) {
        const auto cols = kimi::shards::routed_up_rows(World, p);
        mem.ctl->dec_ms_peer_bytes[gslot][p]    = rows * cols.count * 4u;
        mem.ctl->dec_ms_peer_send_off[gslot][p] = rows * cols.first * 4u;
    }
}

__global__ __launch_bounds__(256, 2)
void ar_f32_fused_kernel(
    CommV5DevMem mem,
    const float* local_in,
    float* out_f32,
    uint32_t num_elems,
    uint32_t slot,
    const uint8_t* __restrict__ prefetch_ptr,
    uint32_t prefetch_bytes,
    uint32_t ms_owner_mode)
{
    const uint32_t tid = threadIdx.x;
    if (num_elems == 0u || slot >= COMM_V5_DECODE_SLOTS) {
        if (blockIdx.x == 0u && tid == 0u) set_gpu_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    if (num_elems > (COMM_V5_DECODE_SLOT_BYTES / 4u)) {
        if (blockIdx.x == 0u && tid == 0u) set_gpu_err(mem, COMM_V5_ERR_GPU_OVERFLOW);
        return;
    }

    const bool ms_owner       = (ms_owner_mode != 0u && mem.ranks == 6u && (num_elems % 10752u) == 0u);
    const uint32_t rows       = ms_owner ? (num_elems / 10752u) : 0u;
    const uint32_t op         = ms_owner ? COMM_V5_OP_DECODE_MS_OWNER : COMM_V5_OP_ALLREDUCE;
    const uint32_t bytes      = ms_owner ? (rows * (3584u + 1216u) * 4u) : (num_elems * 4u);
    const uint64_t tag        = make_ar_layout_tag(op, bytes, 4u);
    const bool single_stage   = (!ms_owner && bytes <= 32768u);
    uint64_t wait_seq         = 0ull;
    uint64_t tr_enter         = 0ull;
    uint64_t tr_credit        = 0ull;
    uint64_t tr_doorbell      = 0ull;
    uint64_t tr_first_rx      = 0ull;
    uint64_t tr_last_rx       = 0ull;
    __shared__ uint64_t sm_ring_idx;
    __shared__ uint64_t sm_seq;
    __shared__ uint32_t sm_ok;

    if (blockIdx.x == 0u) {
        if (mem.credit_fast != 0u) {
            if (tid < 32u) {
                if (__builtin_expect(mem.trace_enabled != 0u && tid == 0u, 0)) tr_enter = globaltimer_ns();
                uint64_t ridx = 0ull, rseq = 0ull;
                bool ok = begin_decode_credit_warp0(
                    mem, slot, ptr_fused_valid(mem, slot), DEC_SLOT_IDLE, DEC_SLOT_SENDING, ridx, rseq);
                if (tid == 0u) {
                    if (__builtin_expect(mem.trace_enabled != 0u, 0)) tr_credit = globaltimer_ns();
                    sm_ok       = ok ? 1u : 0u;
                    sm_ring_idx = ridx;
                    sm_seq      = rseq;
                    if (ok && !single_stage && gridDim.x > 1u) {
                        *ptr_fused_mask(mem, slot)  = 0ull;
                        *ptr_fused_grid(mem, slot)  = gridDim.x;
                        *ptr_fused_op(mem, slot)    = op;
                        *ptr_fused_bytes(mem, slot) = bytes;
                        *ptr_fused_seq(mem, slot)   = rseq;
                        st_rel_gpu_u32(ptr_fused_valid(mem, slot), DEC_SLOT_STAGING);
                    }
                }
            }
        } else if (tid == 0u) {
            if (__builtin_expect(mem.trace_enabled != 0u, 0)) tr_enter = globaltimer_ns();
            if (check_fault_fast(mem)) {
                sm_ok = 0u;
            } else if (atomic_cas_gpu_u32(ptr_fused_valid(mem, slot), DEC_SLOT_IDLE, DEC_SLOT_SENDING) != DEC_SLOT_IDLE) {
                set_gpu_err(mem, COMM_V5_ERR_INVALID_ARG);
                sm_ok = 0u;
            } else {
                const uint64_t seq      = mem.ctl->decode_slot_seq[slot] + 1ull;
                mem.ctl->decode_slot_seq[slot] = seq;
                const uint32_t gslot    = decode_gslot(slot, seq);
                const bool has_prev     = (*ptr_slot_has_sent(mem, gslot) != 0u);
                const uint64_t prev_seq = *ptr_slot_last_seq(mem, gslot);
                const uint64_t idx      = reserve_ring_idx(mem);
                const bool ok           = wait_ring_and_slot_credit(mem, idx, has_prev, gslot, prev_seq);
                if (__builtin_expect(mem.trace_enabled != 0u, 0)) tr_credit = globaltimer_ns();
                sm_ok       = ok ? 1u : 0u;
                sm_ring_idx = idx;
                sm_seq      = seq;
                if (ok && !single_stage && gridDim.x > 1u) {
                    *ptr_fused_mask(mem, slot)  = 0ull;
                    *ptr_fused_grid(mem, slot)  = gridDim.x;
                    *ptr_fused_op(mem, slot)    = op;
                    *ptr_fused_bytes(mem, slot) = bytes;
                    *ptr_fused_seq(mem, slot)   = seq;
                    st_rel_gpu_u32(ptr_fused_valid(mem, slot), DEC_SLOT_STAGING);
                }
            }
        }
        __syncthreads();
        if (sm_ok == 0u) return;
        wait_seq = sm_seq;
    } else {
        if (!fused_follower_wait_seq(mem, slot, op, bytes, wait_seq, !single_stage)) return;
    }

    const uint32_t gslot  = decode_gslot(slot, wait_seq);
    const uint32_t gid    = blockIdx.x * 256u + tid;
    const uint32_t stride = gridDim.x * 256u;
    uint8_t* dst = decode_send_ptr(mem, slot, wait_seq);

    if (!ms_owner) {
        if (single_stage) {
            if (blockIdx.x == 0u) {
                copy_bytes_cta(dst, reinterpret_cast<const uint8_t*>(local_in), bytes, tid);
                __syncthreads();
            }
        } else {
            copy_bytes_grid(dst, reinterpret_cast<const uint8_t*>(local_in), bytes, gid, stride);
        }
    } else {
        ms_owner_pack_send(dst, local_in, rows, gid, stride);
    }

    if (!single_stage) {
        if (!fused_stage_barrier(mem, gslot, tid)) return;
    }

    const uint32_t ar_rails = active_rails_for(mem, bytes);
    if (blockIdx.x == 0u) {
        if (tid == 0u) {
            if (ms_owner) write_ms_owner_desc(mem, gslot, rows, rows * 3584u * 4u);
            CommV5WorkItem* wi = &mem.ctl->ring[sm_ring_idx % COMM_V5_RING_CAP];
            if (mem.credit_fast != 0u) {
                wi->epoch      = mem.epoch;
                wi->seq        = wait_seq;
                wi->layout_tag = tag;
                wi->op         = op;
                wi->slot       = slot;
                wi->bytes      = bytes;
                wi->flags      = COMM_V5_WFLAG_DEC_PARITY_SEND;
                wi->aux0       = bytes;
                wi->aux1       = ms_owner ? (rows * 7168u * 4u) : 4u;
                *ptr_slot_last_seq(mem, gslot) = wait_seq;
                *ptr_slot_has_sent(mem, gslot) = slot_sent_flag_for_rails(ar_rails);
                if (single_stage || gridDim.x == 1u) {
                    *ptr_fused_mask(mem, slot)  = 0ull;
                    *ptr_fused_grid(mem, slot)  = gridDim.x;
                    *ptr_fused_op(mem, slot)    = op;
                    *ptr_fused_bytes(mem, slot) = bytes;
                    *ptr_fused_seq(mem, slot)   = wait_seq;
                }
                fence_sys();
                if (__builtin_expect(mem.trace_enabled != 0u, 0)) tr_doorbell = globaltimer_ns();
                st_rel_sys_u64(&wi->tag, sm_ring_idx);
                st_rel_gpu_u32(ptr_fused_valid(mem, slot), DEC_SLOT_WAITING);
            } else {
                fence_sys();
                wi->epoch      = mem.epoch;
                wi->seq        = wait_seq;
                wi->layout_tag = tag;
                wi->op         = op;
                wi->slot       = slot;
                wi->bytes      = bytes;
                wi->flags      = COMM_V5_WFLAG_DEC_PARITY_SEND;
                wi->aux0       = bytes;
                wi->aux1       = ms_owner ? (rows * 7168u * 4u) : 4u;
                *ptr_slot_last_seq(mem, gslot)      = wait_seq;
                *ptr_slot_has_sent(mem, gslot)      = 1u;
                mem.ctl->decode_last_send_seq[slot] = wait_seq;
                mem.ctl->decode_has_sent[slot]      = 1u;
                if (single_stage || gridDim.x == 1u) {
                    *ptr_fused_mask(mem, slot)  = 0ull;
                    *ptr_fused_grid(mem, slot)  = gridDim.x;
                    *ptr_fused_op(mem, slot)    = op;
                    *ptr_fused_bytes(mem, slot) = bytes;
                    *ptr_fused_seq(mem, slot)   = wait_seq;
                }
                if (__builtin_expect(mem.trace_enabled != 0u, 0)) tr_doorbell = globaltimer_ns();
                st_rel_gpu_u32(ptr_fused_valid(mem, slot), DEC_SLOT_WAITING);
                st_rel_sys_u64(&wi->tag, sm_ring_idx);
            }
        }
        __syncthreads();
    }

    const uint32_t parity   = static_cast<uint32_t>(wait_seq & 1ull);

    if (!multi_cta_wait_peers(mem, gslot, wait_seq, tag, ar_rails, prefetch_ptr, prefetch_bytes,
                              &tr_first_rx, &tr_last_rx)) {
        return;
    }

    const uint8_t* self_p = dst;
    if (!ms_owner) {
        reduce_ar_f32_grid(mem, slot, parity, self_p, out_f32, num_elems, gid, stride);
    } else {
        const uint32_t me        = mem.rank;
        const uint32_t my_uoff   = (me < 2u) ? (me * 1216u) : (2432u + (me - 2u) * 1184u);
        const uint32_t my_ucnt   = (me < 2u) ? 1216u : 1184u;
        const uint32_t s_bytes   = rows * my_ucnt * 4u;
        const uint32_t self_soff = rows * my_uoff * 4u;
        const uint32_t self_roff = rows * 7168u * 4u;
        const bool out_aligned16 = ((reinterpret_cast<uintptr_t>(out_f32) & 15u) == 0u);

        const uint8_t* rp_raw[6];
        const uint8_t* sp_raw[6];
        for (uint32_t r = 0u; r < 6u; r++) {
            const uint8_t* recv_r = (r == me) ? nullptr : decode_recv_ptr(mem, slot, parity, r);
            rp_raw[r] = (r == me) ? (self_p + self_roff) : (recv_r + s_bytes);
            sp_raw[r] = (r == me) ? (self_p + self_soff) : recv_r;
        }

        if (out_aligned16) {
            // Combined single-loop reduction over routed [rows, 3584] + owned shared [rows, my_ucnt]
            const uint32_t rcnt4  = 3584u >> 2u;     // 896
            const uint32_t ucnt4  = my_ucnt >> 2u;   // 304 or 296
            const uint32_t wsum4  = rcnt4 + ucnt4;
            const uint32_t tot4   = rows * wsum4;
            const float4* rp4[6] = {
                reinterpret_cast<const float4*>(rp_raw[0]), reinterpret_cast<const float4*>(rp_raw[1]),
                reinterpret_cast<const float4*>(rp_raw[2]), reinterpret_cast<const float4*>(rp_raw[3]),
                reinterpret_cast<const float4*>(rp_raw[4]), reinterpret_cast<const float4*>(rp_raw[5])
            };
            const float4* sp4[6] = {
                reinterpret_cast<const float4*>(sp_raw[0]), reinterpret_cast<const float4*>(sp_raw[1]),
                reinterpret_cast<const float4*>(sp_raw[2]), reinterpret_cast<const float4*>(sp_raw[3]),
                reinterpret_cast<const float4*>(sp_raw[4]), reinterpret_cast<const float4*>(sp_raw[5])
            };
            for (uint32_t i = gid; i < tot4; i += stride) {
                uint32_t row  = i / wsum4;
                uint32_t col4 = i - row * wsum4;
                float4 v0, v1, v2, v3, v4, v5;
                uint64_t out_idx4;
                if (col4 < rcnt4) {
                    uint32_t idx4 = row * rcnt4 + col4;
                    v0 = rp4[0][idx4]; v1 = rp4[1][idx4]; v2 = rp4[2][idx4];
                    v3 = rp4[3][idx4]; v4 = rp4[4][idx4]; v5 = rp4[5][idx4];
                    out_idx4 = uint64_t(row) * 2688u + col4;
                } else {
                    uint32_t sc4  = col4 - rcnt4;
                    uint32_t idx4 = row * ucnt4 + sc4;
                    v0 = sp4[0][idx4]; v1 = sp4[1][idx4]; v2 = sp4[2][idx4];
                    v3 = sp4[3][idx4]; v4 = sp4[4][idx4]; v5 = sp4[5][idx4];
                    out_idx4 = uint64_t(row) * 2688u + ((3584u + my_uoff) >> 2u) + sc4;
                }
                float4 acc;
                acc.x = (((((0.f + v0.x) + v1.x) + v2.x) + v3.x) + v4.x) + v5.x;
                acc.y = (((((0.f + v0.y) + v1.y) + v2.y) + v3.y) + v4.y) + v5.y;
                acc.z = (((((0.f + v0.z) + v1.z) + v2.z) + v3.z) + v4.z) + v5.z;
                acc.w = (((((0.f + v0.w) + v1.w) + v2.w) + v3.w) + v4.w) + v5.w;
                reinterpret_cast<float4*>(out_f32)[out_idx4] = acc;
            }
        } else {
            const uint32_t wsum = 3584u + my_ucnt;
            const uint32_t tot  = rows * wsum;
            for (uint32_t i = gid; i < tot; i += stride) {
                uint32_t row = i / wsum;
                uint32_t col = i - row * wsum;
                float acc = 0.0f;
                if (col < 3584u) {
                    uint32_t idx = row * 3584u + col;
                    for (uint32_t r = 0u; r < 6u; r++) acc += reinterpret_cast<const float*>(rp_raw[r])[idx];
                    out_f32[uint64_t(row) * 10752u + col] = acc;
                } else {
                    uint32_t sc  = col - 3584u;
                    uint32_t idx = row * my_ucnt + sc;
                    for (uint32_t r = 0u; r < 6u; r++) acc += reinterpret_cast<const float*>(sp_raw[r])[idx];
                    out_f32[uint64_t(row) * 10752u + 3584u + my_uoff + sc] = acc;
                }
            }
        }
    }

    __syncthreads();
    if (__builtin_expect(mem.trace_enabled != 0u && blockIdx.x == 0u && tid == 0u, 0)) {
        if (CommV5TraceRec* tr = trace_rec_ptr(mem, sm_ring_idx)) {
            tr->t_enter_ns    = tr_enter;
            tr->t_credit_ns   = tr_credit;
            tr->t_doorbell_ns = tr_doorbell;
            tr->t_first_rx_ns = tr_first_rx;
            tr->t_last_rx_ns  = tr_last_rx;
            tr->t_exit_ns     = globaltimer_ns();
            tr->slot          = slot;
            tr->bytes         = bytes;
        }
    }
    if (tid == 0u) {
        uint32_t arrived = (gridDim.x == 1u) ? 0u : atomic_add_gpu_u32(ptr_cta_done_cnt(mem, gslot), 1u);
        if (arrived + 1u == gridDim.x) {
            *ptr_cta_enter_cnt(mem, gslot) = 0u;
            if (gridDim.x > 1u) *ptr_cta_done_cnt(mem, gslot) = 0u;
            st_rel_gpu_u32(ptr_fused_valid(mem, slot), DEC_SLOT_IDLE);
        }
    }
}

// Shared-only FP32 column-slice owner reduce (routed_bytes = 0).
template <uint32_t World>
__global__ __launch_bounds__(256, 2)
void shared_col_reduce_f32_kernel(
    CommV5DevMem mem,
    const float* __restrict__ local_shared_f32,   // [rows, 7168]
    float* __restrict__ owner_out_f32,           // [rows, my_ucnt] contiguous
    uint32_t rows,
    uint32_t slot)
{
    const uint32_t tid = threadIdx.x;
    if (rows == 0u || rows > COMM_V5_AUX_SHARED_SLOT_ROWS || mem.ranks != World || slot >= COMM_V5_DECODE_SLOTS) {
        if (blockIdx.x == 0u && tid == 0u) set_gpu_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    constexpr uint32_t widest = kimi::shards::routed_up_rows(World, 0u).count;
    const uint32_t ref_bytes  = rows * widest * 4u;
    const uint64_t tag        = make_ar_layout_tag(COMM_V5_OP_DECODE_MS_OWNER, ref_bytes, 4u);
    const bool single_stage   = (rows * 7168u * 4u <= 32768u);
    uint64_t wait_seq         = 0ull;
    uint64_t tr_enter         = 0ull;
    uint64_t tr_credit        = 0ull;
    uint64_t tr_doorbell      = 0ull;
    uint64_t tr_first_rx      = 0ull;
    uint64_t tr_last_rx       = 0ull;
    __shared__ uint64_t sm_ring_idx;
    __shared__ uint64_t sm_seq;
    __shared__ uint32_t sm_ok;

    if (blockIdx.x == 0u) {
        if (mem.credit_fast != 0u) {
            if (tid < 32u) {
                if (__builtin_expect(mem.trace_enabled != 0u && tid == 0u, 0)) tr_enter = globaltimer_ns();
                uint64_t ridx = 0ull, rseq = 0ull;
                bool ok = begin_decode_credit_warp0(
                    mem, slot, ptr_fused_valid(mem, slot), DEC_SLOT_IDLE, DEC_SLOT_SENDING, ridx, rseq);
                if (tid == 0u) {
                    if (__builtin_expect(mem.trace_enabled != 0u, 0)) tr_credit = globaltimer_ns();
                    sm_ok       = ok ? 1u : 0u;
                    sm_ring_idx = ridx;
                    sm_seq      = rseq;
                    if (ok && !single_stage && gridDim.x > 1u) {
                        *ptr_fused_mask(mem, slot)  = 0ull;
                        *ptr_fused_grid(mem, slot)  = gridDim.x;
                        *ptr_fused_op(mem, slot)    = COMM_V5_OP_DECODE_MS_OWNER;
                        *ptr_fused_bytes(mem, slot) = ref_bytes;
                        *ptr_fused_seq(mem, slot)   = rseq;
                        st_rel_gpu_u32(ptr_fused_valid(mem, slot), DEC_SLOT_STAGING);
                    }
                }
            }
        } else if (tid == 0u) {
            if (__builtin_expect(mem.trace_enabled != 0u, 0)) tr_enter = globaltimer_ns();
            if (check_fault_fast(mem)) {
                sm_ok = 0u;
            } else if (atomic_cas_gpu_u32(ptr_fused_valid(mem, slot), DEC_SLOT_IDLE, DEC_SLOT_SENDING) != DEC_SLOT_IDLE) {
                set_gpu_err(mem, COMM_V5_ERR_INVALID_ARG);
                sm_ok = 0u;
            } else {
                const uint64_t seq      = mem.ctl->decode_slot_seq[slot] + 1ull;
                mem.ctl->decode_slot_seq[slot] = seq;
                const uint32_t gslot    = decode_gslot(slot, seq);
                const bool has_prev     = (*ptr_slot_has_sent(mem, gslot) != 0u);
                const uint64_t prev_seq = *ptr_slot_last_seq(mem, gslot);
                const uint64_t idx      = reserve_ring_idx(mem);
                const bool ok           = wait_ring_and_slot_credit(mem, idx, has_prev, gslot, prev_seq);
                if (__builtin_expect(mem.trace_enabled != 0u, 0)) tr_credit = globaltimer_ns();
                sm_ok       = ok ? 1u : 0u;
                sm_ring_idx = idx;
                sm_seq      = seq;
                if (ok && !single_stage && gridDim.x > 1u) {
                    *ptr_fused_mask(mem, slot)  = 0ull;
                    *ptr_fused_grid(mem, slot)  = gridDim.x;
                    *ptr_fused_op(mem, slot)    = COMM_V5_OP_DECODE_MS_OWNER;
                    *ptr_fused_bytes(mem, slot) = ref_bytes;
                    *ptr_fused_seq(mem, slot)   = seq;
                    st_rel_gpu_u32(ptr_fused_valid(mem, slot), DEC_SLOT_STAGING);
                }
            }
        }
        __syncthreads();
        if (sm_ok == 0u) return;
        wait_seq = sm_seq;
    } else {
        if (!fused_follower_wait_seq(mem, slot, COMM_V5_OP_DECODE_MS_OWNER, ref_bytes, wait_seq, !single_stage)) return;
    }

    const uint32_t gslot  = decode_gslot(slot, wait_seq);
    const uint32_t gid    = blockIdx.x * 256u + tid;
    const uint32_t stride = gridDim.x * 256u;
    uint8_t* dst          = decode_send_ptr(mem, slot, wait_seq);

    // Pack [rows, 7168] into rank-contiguous shared slices.
    const uint32_t st_gid    = single_stage ? tid : gid;
    const uint32_t st_stride = single_stage ? 256u : stride;
    if (!single_stage || blockIdx.x == 0u) {
        const float4* src4  = reinterpret_cast<const float4*>(local_shared_f32);
        float4*       dst4  = reinterpret_cast<float4*>(dst);
        const uint32_t tot4 = rows * 1792u;  // 7168 / 4 = 1792
        for (uint32_t i4 = st_gid; i4 < tot4; i4 += st_stride) {
            uint32_t row = i4 / 1792u;
            uint32_t sc4 = i4 - row * 1792u;
            uint32_t p_off4, p_cnt4, lc4;
            if constexpr (World == 5u) {
                constexpr uint32_t widest4 = widest / 4u;
                const auto cols = kimi::shards::routed_up_rows(World, sc4 / widest4);
                p_off4 = cols.first / 4u;
                p_cnt4 = cols.count / 4u;
                lc4 = sc4 - p_off4;
            } else if (sc4 < 608u) {
                uint32_t p = (sc4 >= 304u) ? 1u : 0u;
                p_off4 = p * 304u;
                p_cnt4 = 304u;
                lc4    = sc4 - p_off4;
            } else {
                uint32_t shi  = sc4 - 608u;
                uint32_t p_hi = shi / 296u;
                p_off4 = 608u + p_hi * 296u;
                p_cnt4 = 296u;
                lc4    = shi - p_hi * 296u;
            }
            dst4[uint64_t(rows) * p_off4 + uint64_t(row) * p_cnt4 + lc4] = src4[i4];
        }
        if (single_stage) __syncthreads();
    }

    if (!single_stage) {
        if (!fused_stage_barrier(mem, gslot, tid)) return;
    }

    const uint32_t ar_rails = active_rails_for(mem, ref_bytes);
    if (blockIdx.x == 0u) {
        if (tid == 0u) {
            write_ms_owner_desc<World>(mem, gslot, rows, 0u);
            CommV5WorkItem* wi = &mem.ctl->ring[sm_ring_idx % COMM_V5_RING_CAP];
            if (mem.credit_fast != 0u) {
                wi->epoch      = mem.epoch;
                wi->seq        = wait_seq;
                wi->layout_tag = tag;
                wi->op         = COMM_V5_OP_DECODE_MS_OWNER;
                wi->slot       = slot;
                wi->bytes      = ref_bytes;
                wi->flags      = COMM_V5_WFLAG_DEC_PARITY_SEND;
                wi->aux0       = ref_bytes;
                wi->aux1       = 0u;
                *ptr_slot_last_seq(mem, gslot) = wait_seq;
                *ptr_slot_has_sent(mem, gslot) = slot_sent_flag_for_rails(ar_rails);
                if (single_stage || gridDim.x == 1u) {
                    *ptr_fused_mask(mem, slot)  = 0ull;
                    *ptr_fused_grid(mem, slot)  = gridDim.x;
                    *ptr_fused_op(mem, slot)    = COMM_V5_OP_DECODE_MS_OWNER;
                    *ptr_fused_bytes(mem, slot) = ref_bytes;
                    *ptr_fused_seq(mem, slot)   = wait_seq;
                }
                fence_sys();
                if (__builtin_expect(mem.trace_enabled != 0u, 0)) tr_doorbell = globaltimer_ns();
                st_rel_sys_u64(&wi->tag, sm_ring_idx);
                st_rel_gpu_u32(ptr_fused_valid(mem, slot), DEC_SLOT_WAITING);
            } else {
                fence_sys();
                wi->epoch      = mem.epoch;
                wi->seq        = wait_seq;
                wi->layout_tag = tag;
                wi->op         = COMM_V5_OP_DECODE_MS_OWNER;
                wi->slot       = slot;
                wi->bytes      = ref_bytes;
                wi->flags      = COMM_V5_WFLAG_DEC_PARITY_SEND;
                wi->aux0       = ref_bytes;
                wi->aux1       = 0u;
                *ptr_slot_last_seq(mem, gslot)      = wait_seq;
                *ptr_slot_has_sent(mem, gslot)      = 1u;
                mem.ctl->decode_last_send_seq[slot] = wait_seq;
                mem.ctl->decode_has_sent[slot]      = 1u;
                if (single_stage || gridDim.x == 1u) {
                    *ptr_fused_mask(mem, slot)  = 0ull;
                    *ptr_fused_grid(mem, slot)  = gridDim.x;
                    *ptr_fused_op(mem, slot)    = COMM_V5_OP_DECODE_MS_OWNER;
                    *ptr_fused_bytes(mem, slot) = ref_bytes;
                    *ptr_fused_seq(mem, slot)   = wait_seq;
                }
                if (__builtin_expect(mem.trace_enabled != 0u, 0)) tr_doorbell = globaltimer_ns();
                st_rel_gpu_u32(ptr_fused_valid(mem, slot), DEC_SLOT_WAITING);
                st_rel_sys_u64(&wi->tag, sm_ring_idx);
            }
        }
        __syncthreads();
    }

    const uint32_t parity   = static_cast<uint32_t>(wait_seq & 1ull);
    if (!multi_cta_wait_peers(mem, gslot, wait_seq, tag, ar_rails, nullptr, 0u,
                              &tr_first_rx, &tr_last_rx)) {
        return;
    }

    const uint32_t me        = mem.rank;
    const auto cols          = kimi::shards::routed_up_rows(World, me);
    const uint32_t self_soff = rows * cols.first * 4u;
    const uint32_t tot_u4    = rows * (cols.count >> 2u);

    const float4* sp4[World];
#pragma unroll
    for (uint32_t r = 0u; r < World; r++) {
        sp4[r] = reinterpret_cast<const float4*>(
            (r == me) ? (dst + self_soff) : decode_recv_ptr(mem, slot, parity, r));
    }
    float4* out4 = reinterpret_cast<float4*>(owner_out_f32);
    for (uint32_t i = gid; i < tot_u4; i += stride) {
        float4 acc{};
#pragma unroll
        for (uint32_t r = 0u; r < World; r++) {
            const float4 v = sp4[r][i];
            acc.x += v.x;
            acc.y += v.y;
            acc.z += v.z;
            acc.w += v.w;
        }
        out4[i] = acc;
    }

    __syncthreads();
    if (__builtin_expect(mem.trace_enabled != 0u && blockIdx.x == 0u && tid == 0u, 0)) {
        if (CommV5TraceRec* tr = trace_rec_ptr(mem, sm_ring_idx)) {
            tr->t_enter_ns    = tr_enter;
            tr->t_credit_ns   = tr_credit;
            tr->t_doorbell_ns = tr_doorbell;
            tr->t_first_rx_ns = tr_first_rx;
            tr->t_last_rx_ns  = tr_last_rx;
            tr->t_exit_ns     = globaltimer_ns();
            tr->slot          = slot;
            tr->bytes         = ref_bytes;
        }
    }
    if (tid == 0u) {
        uint32_t arrived = (gridDim.x == 1u) ? 0u : atomic_add_gpu_u32(ptr_cta_done_cnt(mem, gslot), 1u);
        if (arrived + 1u == gridDim.x) {
            *ptr_cta_enter_cnt(mem, gslot) = 0u;
            if (gridDim.x > 1u) *ptr_cta_done_cnt(mem, gslot) = 0u;
            st_rel_gpu_u32(ptr_fused_valid(mem, slot), DEC_SLOT_IDLE);
        }
    }
}

struct DownRouterFastMeta {
    uint64_t layout_tag;
    uint32_t top_k;
    uint32_t my_cols;
    uint32_t my_down_b;
    uint32_t my_row_b;
    uint32_t max_row_b;
};

__device__ __forceinline__ void dr_fused_publish_work(
    const CommV5DevMem& mem, uint32_t slot, uint32_t gslot, uint64_t ring_idx,
    uint64_t wait_seq, uint64_t layout_tag, uint32_t my_bytes, uint32_t max_bytes,
    uint32_t rows, uint32_t ar_rails, bool single_stage, uint64_t& tr_doorbell)
{
    CommV5WorkItem* wi = &mem.ctl->ring[ring_idx % COMM_V5_RING_CAP];
    if (mem.credit_fast != 0u) {
        wi->epoch      = mem.epoch;
        wi->seq        = wait_seq;
        wi->layout_tag = layout_tag;
        wi->op         = COMM_V5_OP_ALLGATHER_RAG;
        wi->slot       = slot;
        wi->bytes      = my_bytes;
        wi->flags      = COMM_V5_WFLAG_DEC_PARITY_SEND;
        wi->aux0       = max_bytes;
        wi->aux1       = rows;
        *ptr_slot_last_seq(mem, gslot) = wait_seq;
        *ptr_slot_has_sent(mem, gslot) = slot_sent_flag_for_rails(ar_rails);
        if (single_stage || gridDim.x == 1u) {
            *ptr_fused_mask(mem, slot)  = 0ull;
            *ptr_fused_grid(mem, slot)  = gridDim.x;
            *ptr_fused_op(mem, slot)    = COMM_V5_OP_ALLGATHER_RAG;
            *ptr_fused_bytes(mem, slot) = max_bytes;
            *ptr_fused_seq(mem, slot)   = wait_seq;
        }
        fence_sys();
        if (__builtin_expect(mem.trace_enabled != 0u, 0)) tr_doorbell = globaltimer_ns();
        st_rel_sys_u64(&wi->tag, ring_idx);
        st_rel_gpu_u32(ptr_fused_valid(mem, slot), DEC_SLOT_WAITING);
    } else {
        fence_sys();
        wi->epoch      = mem.epoch;
        wi->seq        = wait_seq;
        wi->layout_tag = layout_tag;
        wi->op         = COMM_V5_OP_ALLGATHER_RAG;
        wi->slot       = slot;
        wi->bytes      = my_bytes;
        wi->flags      = COMM_V5_WFLAG_DEC_PARITY_SEND;
        wi->aux0       = max_bytes;
        wi->aux1       = rows;
        *ptr_slot_last_seq(mem, gslot)      = wait_seq;
        *ptr_slot_has_sent(mem, gslot)      = 1u;
        mem.ctl->decode_last_send_seq[slot] = wait_seq;
        mem.ctl->decode_has_sent[slot]      = 1u;
        if (single_stage || gridDim.x == 1u) {
            *ptr_fused_mask(mem, slot)  = 0ull;
            *ptr_fused_grid(mem, slot)  = gridDim.x;
            *ptr_fused_op(mem, slot)    = COMM_V5_OP_ALLGATHER_RAG;
            *ptr_fused_bytes(mem, slot) = max_bytes;
            *ptr_fused_seq(mem, slot)   = wait_seq;
        }
        if (__builtin_expect(mem.trace_enabled != 0u, 0)) tr_doorbell = globaltimer_ns();
        st_rel_gpu_u32(ptr_fused_valid(mem, slot), DEC_SLOT_WAITING);
        st_rel_sys_u64(&wi->tag, ring_idx);
    }
}

// The six local 16-candidate sets are ragged across ranks but fixed-width
// inside one rank. Copy a dense row of vectors per 256 threads. Every record
// contains exactly 12 uint4 words of candidates after its 72 or 76 data words.
template<unsigned Pitch>
__device__ __forceinline__ void ast_dr_copy(
    uint8_t* dst, const __nv_bfloat16* down, const CommV5RouterCand* cands,
    uint32_t rows, uint32_t tid) {
    constexpr unsigned tail=12u;
    static_assert(sizeof(CommV5RouterCand)*16u == sizeof(uint4)*tail);
    static_assert(Pitch==72u || Pitch==76u);
    const auto* x=reinterpret_cast<const uint4*>(down);
    const auto* c=reinterpret_cast<const uint4*>(cands);
    auto* out=reinterpret_cast<uint4*>(dst);
#pragma unroll
    for (unsigned j=0u;j<3u;++j) {
        const auto i=tid+j*256u;
        if (i<rows*(Pitch+tail)) {
            const auto row=i/(Pitch+tail);
            const auto col=i-row*(Pitch+tail);
            out[i]=col<Pitch ? x[row*Pitch+col] : c[row*tail+col-Pitch];
        }
    }
}

template <bool DrFast>
__global__ __launch_bounds__(256, 2)
void down_router_ag_fused_kernel(
    CommV5DevMem mem,
    CommV5DownRouterDesc desc,
    DownRouterFastMeta meta,
    const __nv_bfloat16* __restrict__ local_down,
    const CommV5RouterCand* __restrict__ local_cands,
    __nv_bfloat16* __restrict__ out_down,
    float* __restrict__ out_biased_opt,
    float* __restrict__ out_sig_opt,
    float* __restrict__ out_gates_opt,
    uint32_t* __restrict__ out_ids,
    uint32_t rows,
    uint32_t slot,
    uint32_t mode_flags,
    const uint8_t* __restrict__ prefetch_ptr,
    uint32_t prefetch_bytes)
{
    const uint32_t tid        = threadIdx.x;
    const uint32_t top_k      = meta.top_k;
    const uint32_t my_cols    = meta.my_cols;
    const uint32_t my_down_b  = meta.my_down_b;
    const uint32_t my_row_b   = meta.my_row_b;
    const uint32_t my_bytes   = rows * my_row_b;
    const uint32_t max_bytes  = rows * meta.max_row_b;
    const uint64_t layout_tag = meta.layout_tag;
    const bool direct_staged  = (local_down == nullptr);
    const bool single_stage   = direct_staged || (max_bytes <= 32768u);
    uint64_t wait_seq         = 0ull;
    uint64_t tr_enter         = 0ull;
    uint64_t tr_credit        = 0ull;
    uint64_t tr_doorbell      = 0ull;
    uint64_t tr_first_rx      = 0ull;
    uint64_t tr_last_rx       = 0ull;
    __shared__ uint64_t sm_ring_idx;
    __shared__ uint64_t sm_seq;
    __shared__ uint32_t sm_ok;

    if (blockIdx.x == 0u) {
        if (mem.credit_fast != 0u) {
            if (tid < 32u) {
                if (__builtin_expect(mem.trace_enabled != 0u && tid == 0u, 0)) tr_enter = globaltimer_ns();
                uint64_t ridx = 0ull, rseq = 0ull;
                bool ok = begin_decode_credit_warp0(
                    mem, slot, ptr_fused_valid(mem, slot), DEC_SLOT_IDLE, DEC_SLOT_SENDING, ridx, rseq);
                if (tid == 0u) {
                    if (__builtin_expect(mem.trace_enabled != 0u, 0)) tr_credit = globaltimer_ns();
                    sm_ok       = ok ? 1u : 0u;
                    sm_ring_idx = ridx;
                    sm_seq      = rseq;
                    if (ok && !single_stage && gridDim.x > 1u) {
                        *ptr_fused_mask(mem, slot)  = 0ull;
                        *ptr_fused_grid(mem, slot)  = gridDim.x;
                        *ptr_fused_op(mem, slot)    = COMM_V5_OP_ALLGATHER_RAG;
                        *ptr_fused_bytes(mem, slot) = max_bytes;
                        *ptr_fused_seq(mem, slot)   = rseq;
                        st_rel_gpu_u32(ptr_fused_valid(mem, slot), DEC_SLOT_STAGING);
                    }
                }
            }
        } else if (tid == 0u) {
            if (__builtin_expect(mem.trace_enabled != 0u, 0)) tr_enter = globaltimer_ns();
            if (check_fault_fast(mem)) {
                sm_ok = 0u;
            } else if (atomic_cas_gpu_u32(ptr_fused_valid(mem, slot), DEC_SLOT_IDLE, DEC_SLOT_SENDING) != DEC_SLOT_IDLE) {
                set_gpu_err(mem, COMM_V5_ERR_INVALID_ARG);
                sm_ok = 0u;
            } else {
                const uint64_t seq      = mem.ctl->decode_slot_seq[slot] + 1ull;
                mem.ctl->decode_slot_seq[slot] = seq;
                const uint32_t gslot    = decode_gslot(slot, seq);
                const bool has_prev     = (*ptr_slot_has_sent(mem, gslot) != 0u);
                const uint64_t prev_seq = *ptr_slot_last_seq(mem, gslot);
                const uint64_t idx      = reserve_ring_idx(mem);
                const bool ok           = wait_ring_and_slot_credit(mem, idx, has_prev, gslot, prev_seq);
                if (__builtin_expect(mem.trace_enabled != 0u, 0)) tr_credit = globaltimer_ns();
                sm_ok       = ok ? 1u : 0u;
                sm_ring_idx = idx;
                sm_seq      = seq;
                if (ok && !single_stage && gridDim.x > 1u) {
                    *ptr_fused_mask(mem, slot)  = 0ull;
                    *ptr_fused_grid(mem, slot)  = gridDim.x;
                    *ptr_fused_op(mem, slot)    = COMM_V5_OP_ALLGATHER_RAG;
                    *ptr_fused_bytes(mem, slot) = max_bytes;
                    *ptr_fused_seq(mem, slot)   = seq;
                    st_rel_gpu_u32(ptr_fused_valid(mem, slot), DEC_SLOT_STAGING);
                }
            }
        }
        __syncthreads();
        if (sm_ok == 0u) return;
        wait_seq = sm_seq;
    } else {
        if (!fused_follower_wait_seq(mem, slot, COMM_V5_OP_ALLGATHER_RAG, max_bytes, wait_seq, !single_stage)) return;
    }

    const uint32_t gslot = decode_gslot(slot, wait_seq);
    uint8_t* send_base   = decode_send_ptr(mem, slot, wait_seq);
    if (direct_staged) {
        if (blockIdx.x == 0u) {
            const uint32_t tot_c = rows * top_k;
            for (uint32_t ci = tid; ci < tot_c; ci += 256u) {
                const uint32_t row = ci / top_k;
                const uint32_t k   = ci - row * top_k;
                uint8_t* dst_row   = send_base + uint64_t(row) * my_row_b;
                reinterpret_cast<CommV5RouterCand*>(dst_row + my_down_b)[k] = local_cands[ci];
            }
            __syncthreads();
        }
    } else if (!single_stage || blockIdx.x == 0u) {
        if (single_stage && rows<=8u && top_k==16u && (my_cols==608u || my_cols==576u) &&
            my_down_b==my_cols*2u && my_row_b==my_down_b+192u &&
            ((reinterpret_cast<uintptr_t>(send_base) | reinterpret_cast<uintptr_t>(local_down) |
              reinterpret_cast<uintptr_t>(local_cands)) & 15u)==0u) {
            if (my_cols==608u) ast_dr_copy<76u>(send_base,local_down,local_cands,rows,tid);
            else               ast_dr_copy<72u>(send_base,local_down,local_cands,rows,tid);
        } else
        {
            const uint32_t r0     = single_stage ? 0u : blockIdx.x;
            const uint32_t r_step = single_stage ? 1u : gridDim.x;
            for (uint32_t row = r0; row < rows; row += r_step) {
                uint8_t* dst_row              = send_base + uint64_t(row) * my_row_b;
                const __nv_bfloat16* src_down = local_down + uint64_t(row) * my_cols;
                __nv_bfloat16* dst_down       = reinterpret_cast<__nv_bfloat16*>(dst_row);
                if (my_cols > 0u) {
                    if (((reinterpret_cast<uintptr_t>(dst_down) | reinterpret_cast<uintptr_t>(src_down)) & 15u) == 0u &&
                        (my_cols & 7u) == 0u) {
                        const uint32_t n_v4 = my_cols >> 3u;
                        for (uint32_t c = tid; c < n_v4; c += 256u) {
                            reinterpret_cast<uint4*>(dst_down)[c] = reinterpret_cast<const uint4*>(src_down)[c];
                        }
                    } else {
                        for (uint32_t c = tid; c < my_cols; c += 256u) {
                            dst_down[c] = src_down[c];
                        }
                    }
                }
                if (tid < top_k) {
                    CommV5RouterCand* dst_c = reinterpret_cast<CommV5RouterCand*>(dst_row + my_down_b);
                    dst_c[tid] = local_cands[uint64_t(row) * top_k + tid];
                }
            }
        }
        if (single_stage) __syncthreads();
    }

    if (!single_stage) {
        if (!fused_stage_barrier(mem, gslot, tid)) return;
    }

    const uint32_t ar_rails = active_rails_for(mem, max_bytes);
    if (blockIdx.x == 0u) {
        if (tid == 0u) {
            dr_fused_publish_work(mem, slot, gslot, sm_ring_idx, wait_seq, layout_tag,
                                  my_bytes, max_bytes, rows, ar_rails, single_stage, tr_doorbell);
        }
        __syncthreads();
    }

    const uint32_t parity   = static_cast<uint32_t>(wait_seq & 1ull);

    if (!multi_cta_wait_peers(mem, gslot, wait_seq, layout_tag, ar_rails, prefetch_ptr, prefetch_bytes,
                              &tr_first_rx, &tr_last_rx)) {
        return;
    }

    const uint8_t* self_p   = send_base;
    const float route_scale = (desc.route_scale != 0.0f) ? desc.route_scale : 1.0f;

    __shared__ CommV5RouterCand           sm_cands[COMM_V5_MAX_RANKS * COMM_V5_ROUTER_TOP_K];
    __shared__ uint8_t                    sm_used[COMM_V5_MAX_RANKS * COMM_V5_ROUTER_TOP_K];
    __shared__ TopKSharedStorage<DrFast>  sm_top_buf;
    __shared__ float                      sm_win_biased[COMM_V5_ROUTER_TOP_K];
    __shared__ float                      sm_win_sig[COMM_V5_ROUTER_TOP_K];
    __shared__ uint32_t                   sm_win_id[COMM_V5_ROUTER_TOP_K];

    const uint32_t total_cands = mem.ranks * top_k;
    const bool use_bitonic = (mode_flags & DEC_MODE_BITONIC_ROUTER) != 0u;

    for (uint32_t row = blockIdx.x; row < rows; row += gridDim.x) {
        __nv_bfloat16* dst_row = out_down + uint64_t(row) * desc.total_down_cols;
        if constexpr (DrFast) {
            const uint32_t warp = tid >> 5u;
            const uint32_t lane = tid & 31u;
            if (warp < mem.ranks) {
                const uint32_t r        = warp;
                const uint32_t r_cols   = desc.down_cols[r];
                const uint32_t r_off    = desc.down_offs[r];
                const uint32_t r_down_b = (r_cols * 2u + 7u) & ~7u;
                const uint32_t r_row_b  = r_down_b + top_k * uint32_t(sizeof(CommV5RouterCand));
                const uint8_t* r_base   = (r == mem.rank) ? self_p : decode_recv_ptr(mem, slot, parity, r);
                const uint8_t* src_row  = r_base + uint64_t(row) * r_row_b;
                const __nv_bfloat16* src_down = reinterpret_cast<const __nv_bfloat16*>(src_row);
                __nv_bfloat16* dst_seg = dst_row + r_off;
                if (r_cols > 0u) {
                    if (((reinterpret_cast<uintptr_t>(dst_seg) | reinterpret_cast<uintptr_t>(src_down)) & 15u) == 0u &&
                        (r_cols & 7u) == 0u) {
                        const uint32_t n_v4 = r_cols >> 3u;
                        for (uint32_t c = lane; c < n_v4; c += 32u) {
                            reinterpret_cast<uint4*>(dst_seg)[c] = reinterpret_cast<const uint4*>(src_down)[c];
                        }
                    } else {
                        for (uint32_t c = lane; c < r_cols; c += 32u) {
                            dst_seg[c] = src_down[c];
                        }
                    }
                }
                if (lane < top_k) {
                    uint32_t ci  = r * top_k + lane;
                    sm_cands[ci] = reinterpret_cast<const CommV5RouterCand*>(src_row + r_down_b)[lane];
                    if (!use_bitonic) sm_used[ci] = 0u;
                }
            }
        } else {
            for (uint32_t r = 0u; r < mem.ranks; r++) {
                const uint32_t r_cols   = desc.down_cols[r];
                const uint32_t r_off    = desc.down_offs[r];
                const uint32_t r_down_b = (r_cols * 2u + 7u) & ~7u;
                const uint32_t r_row_b  = r_down_b + top_k * uint32_t(sizeof(CommV5RouterCand));
                const uint8_t* r_base   = (r == mem.rank) ? self_p : decode_recv_ptr(mem, slot, parity, r);
                const uint8_t* src_row  = r_base + uint64_t(row) * r_row_b;
                const __nv_bfloat16* src_down = reinterpret_cast<const __nv_bfloat16*>(src_row);
                __nv_bfloat16* dst_seg = dst_row + r_off;
                if (r_cols > 0u) {
                    if (((reinterpret_cast<uintptr_t>(dst_seg) | reinterpret_cast<uintptr_t>(src_down)) & 15u) == 0u &&
                        (r_cols & 7u) == 0u) {
                        const uint32_t n_v4 = r_cols >> 3u;
                        for (uint32_t c = tid; c < n_v4; c += 256u) {
                            reinterpret_cast<uint4*>(dst_seg)[c] = reinterpret_cast<const uint4*>(src_down)[c];
                        }
                    } else {
                        for (uint32_t c = tid; c < r_cols; c += 256u) {
                            dst_seg[c] = src_down[c];
                        }
                    }
                }
                if (tid < top_k) {
                    uint32_t ci  = r * top_k + tid;
                    sm_cands[ci] = reinterpret_cast<const CommV5RouterCand*>(src_row + r_down_b)[tid];
                    if (!use_bitonic) sm_used[ci] = 0u;
                }
            }
        }
        __syncthreads();

        if (use_bitonic) {
            if constexpr (DrFast) {
                block_bitonic_merge_topk_fast(sm_cands, sm_top_buf.top_key, total_cands, top_k, route_scale, row,
                                              out_biased_opt, out_sig_opt, out_gates_opt, out_ids, tid);
            } else {
                block_bitonic_merge_topk(sm_cands, sm_top_buf.top, total_cands, top_k, route_scale, row,
                                         out_biased_opt, out_sig_opt, out_gates_opt, out_ids, tid);
            }
        } else if (tid < 32u) {
            warp0_merge_topk(sm_cands, sm_used, sm_win_biased, sm_win_sig, sm_win_id,
                             total_cands, top_k, route_scale, row,
                             out_biased_opt, out_sig_opt, out_gates_opt, out_ids, tid);
        }
        __syncthreads();
    }

    if (__builtin_expect(mem.trace_enabled != 0u && blockIdx.x == 0u && tid == 0u, 0)) {
        if (CommV5TraceRec* tr = trace_rec_ptr(mem, sm_ring_idx)) {
            tr->t_enter_ns    = tr_enter;
            tr->t_credit_ns   = tr_credit;
            tr->t_doorbell_ns = tr_doorbell;
            tr->t_first_rx_ns = tr_first_rx;
            tr->t_last_rx_ns  = tr_last_rx;
            tr->t_exit_ns     = globaltimer_ns();
            tr->slot          = slot;
            tr->bytes         = my_bytes;
        }
    }
    if (tid == 0u) {
        uint32_t arrived = (gridDim.x == 1u) ? 0u : atomic_add_gpu_u32(ptr_cta_done_cnt(mem, gslot), 1u);
        if (arrived + 1u == gridDim.x) {
            *ptr_cta_enter_cnt(mem, gslot) = 0u;
            if (gridDim.x > 1u) *ptr_cta_done_cnt(mem, gslot) = 0u;
            st_rel_gpu_u32(ptr_fused_valid(mem, slot), DEC_SLOT_IDLE);
        }
    }
}

// ============================================================================
// 6. Fused MoE Top-K=16 Partial Reduce + 3584-Col FP32 AllReduce +
//    Routed RMSNorm + MXFP8 Quant (0-ULP bit-exact with unfused 3-kernel path!)
// ============================================================================
__device__ __forceinline__ uint32_t dec_act_scale_ue8m0(float amax) {
    float v = fmaxf(amax, 1e-4f) * (1.0f / 448.0f);
    uint32_t b = __float_as_uint(v);
    return ((b >> 23u) & 0xFFu) + ((b & 0x7FFFFFu) != 0u);
}

__device__ __forceinline__ uint8_t dec_quant_e4m3_byte(float x, uint32_t e) {
    float inv = __uint_as_float((254u - e) << 23u);
    float q = fminf(fmaxf(x * inv, -448.0f), 448.0f);
    return static_cast<uint8_t>(__nv_cvt_float_to_fp8(q, __NV_SATFINITE, __NV_E4M3));
}

__global__ __launch_bounds__(256, 2)
void ar_f32_routed_norm_quant_fused_kernel(
    CommV5DevMem mem,
    const float* __restrict__ moe_partials,   // [rows, 16, 3584] FP32
    const uint32_t* __restrict__ topk_ids,    // optional [rows, 16] validity guard (< 896)
    const uint32_t* __restrict__ postwht_sign_mask, // optional [112] signs.out: partials are pre-WHT
    const __nv_bfloat16* __restrict__ norm_w, // [3584] BF16
    uint8_t* __restrict__ out_q,              // [rows, 3584] E4M3
    uint8_t* __restrict__ out_s,              // [rows, 112] UE8M0
    uint32_t rows,
    const uint32_t* __restrict__ d_active_rows,
    uint32_t slot,
    const uint8_t* __restrict__ prefetch_ptr,
    uint32_t prefetch_bytes)
{
    constexpr uint32_t ROUTED_W    = 3584u;
    constexpr uint32_t ROUTED_W4   = ROUTED_W >> 2u;  // 896 float4s/row
    constexpr uint32_t TOP_K       = 16u;
    constexpr uint32_t NUM_EXPERTS = 896u;
    constexpr float    RMS_EPS     = 1e-5f;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;

    constexpr uint32_t ROUTED_BLKS = ROUTED_W4 / 32u;  // 28 warp units (128 columns) per row
    static_assert(48u * ROUTED_W * 4u <= COMM_V5_DECODE_SLOT_BYTES,
                  "ar_f32_routed_norm_quant_fused rows=48 exceeds COMM_V5_DECODE_SLOT_BYTES");

    if (rows == 0u || rows > COMM_V5_MS_ROUTED_SLOT_ROWS || slot >= COMM_V5_DECODE_SLOTS) {
        if (blockIdx.x == 0u && tid == 0u) set_gpu_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    const uint32_t bytes     = rows * ROUTED_W * 4u;
    const uint64_t tag       = make_ar_layout_tag(COMM_V5_OP_ALLREDUCE, bytes, 4u);
    const bool single_stage  = (gridDim.x == 1u);

    uint64_t wait_seq    = 0ull;
    uint64_t tr_enter    = 0ull;
    uint64_t tr_credit   = 0ull;
    uint64_t tr_doorbell = 0ull;
    uint64_t tr_first_rx = 0ull;
    uint64_t tr_last_rx  = 0ull;
    __shared__ uint64_t sm_ring_idx;
    __shared__ uint64_t sm_seq;
    __shared__ uint32_t sm_ok;
    __shared__ float    sm_red[8];

    if (blockIdx.x == 0u) {
        if (mem.credit_fast != 0u) {
            if (tid < 32u) {
                if (__builtin_expect(mem.trace_enabled != 0u && tid == 0u, 0)) tr_enter = globaltimer_ns();
                uint64_t ridx = 0ull, rseq = 0ull;
                bool ok = begin_decode_credit_warp0(
                    mem, slot, ptr_fused_valid(mem, slot), DEC_SLOT_IDLE, DEC_SLOT_SENDING, ridx, rseq);
                if (tid == 0u) {
                    if (__builtin_expect(mem.trace_enabled != 0u, 0)) tr_credit = globaltimer_ns();
                    sm_ok       = ok ? 1u : 0u;
                    sm_ring_idx = ridx;
                    sm_seq      = rseq;
                    if (ok && !single_stage) {
                        *ptr_fused_mask(mem, slot)  = 0ull;
                        *ptr_fused_grid(mem, slot)  = gridDim.x;
                        *ptr_fused_op(mem, slot)    = COMM_V5_OP_ALLREDUCE;
                        *ptr_fused_bytes(mem, slot) = bytes;
                        *ptr_fused_seq(mem, slot)   = rseq;
                        st_rel_gpu_u32(ptr_fused_valid(mem, slot), DEC_SLOT_STAGING);
                    }
                }
            }
        } else if (tid == 0u) {
            if (__builtin_expect(mem.trace_enabled != 0u, 0)) tr_enter = globaltimer_ns();
            if (check_fault_fast(mem)) {
                sm_ok = 0u;
            } else if (atomic_cas_gpu_u32(ptr_fused_valid(mem, slot), DEC_SLOT_IDLE, DEC_SLOT_SENDING) != DEC_SLOT_IDLE) {
                set_gpu_err(mem, COMM_V5_ERR_INVALID_ARG);
                sm_ok = 0u;
            } else {
                const uint64_t seq      = mem.ctl->decode_slot_seq[slot] + 1ull;
                mem.ctl->decode_slot_seq[slot] = seq;
                const uint32_t gslot    = decode_gslot(slot, seq);
                const bool has_prev     = (*ptr_slot_has_sent(mem, gslot) != 0u);
                const uint64_t prev_seq = *ptr_slot_last_seq(mem, gslot);
                const uint64_t idx      = reserve_ring_idx(mem);
                const bool ok           = wait_ring_and_slot_credit(mem, idx, has_prev, gslot, prev_seq);
                if (__builtin_expect(mem.trace_enabled != 0u, 0)) tr_credit = globaltimer_ns();
                sm_ok       = ok ? 1u : 0u;
                sm_ring_idx = idx;
                sm_seq      = seq;
                if (ok && !single_stage) {
                    *ptr_fused_mask(mem, slot)  = 0ull;
                    *ptr_fused_grid(mem, slot)  = gridDim.x;
                    *ptr_fused_op(mem, slot)    = COMM_V5_OP_ALLREDUCE;
                    *ptr_fused_bytes(mem, slot) = bytes;
                    *ptr_fused_seq(mem, slot)   = seq;
                    st_rel_gpu_u32(ptr_fused_valid(mem, slot), DEC_SLOT_STAGING);
                }
            }
        }
        __syncthreads();
        if (sm_ok == 0u) return;
        wait_seq = sm_seq;
    } else {
        if (!fused_follower_wait_seq(mem, slot, COMM_V5_OP_ALLREDUCE, bytes, wait_seq, true)) return;
    }

    const uint32_t gslot    = decode_gslot(slot, wait_seq);
    const uint32_t act_rows = d_active_rows ? *d_active_rows : rows;
    uint8_t* dst            = decode_send_ptr(mem, slot, wait_seq);
    float4* dst4_base       = reinterpret_cast<float4*>(dst);

    // Stage phase: reduce moe_partials[row, k=0..15, col] in strict k=0..15 FP32 order directly into decode_send.
    // One warp per (row, 128-column block) unit over the whole grid, so every column is summed the same way
    // for any grid size. Post-WHT needs the whole warp on one block: `blk` and `row` are warp-uniform.
    for (uint32_t u = blockIdx.x * 8u + warp; u < rows * ROUTED_BLKS; u += gridDim.x * 8u) {
        const uint32_t row = u / ROUTED_BLKS;
        const uint32_t blk = u - row * ROUTED_BLKS;
        const uint32_t c4  = blk * 32u + lane;
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#if KIMI_MOE_DOWN_Q1417
        // The slab holds the row's Q14.17 accumulators (kimi_ptx.cuh): one read per column, no top-16 fold.
        (void)NUM_EXPERTS;
        if (row < act_rows) {
            acc = kimi::moe_dec_q1417_fold(moe_partials + uint64_t(row) * (TOP_K * ROUTED_W), blk, postwht_sign_mask);
        }
#else
        if (row < act_rows) {
            const uint32_t id     = (topk_ids != nullptr && lane < TOP_K) ? topk_ids[uint64_t(row) * TOP_K + lane] : 0u;
            const uint32_t kvalid = __ballot_sync(0xFFFFFFFFu, lane < TOP_K && id < NUM_EXPERTS);
            const float4* part4   = reinterpret_cast<const float4*>(moe_partials + uint64_t(row) * (TOP_K * ROUTED_W)) + c4;
#pragma unroll
            for (uint32_t k = 0u; k < TOP_K; k++) {
                if (((kvalid >> k) & 1u) != 0u) {
                    float4 v = part4[uint64_t(k) * ROUTED_W4];
                    acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
                }
            }
            if (postwht_sign_mask != nullptr) {
                float pv[4] = {acc.x, acc.y, acc.z, acc.w};
                kimi::postwht_signs128(pv, postwht_sign_mask, blk);
                acc = make_float4(pv[0], pv[1], pv[2], pv[3]);
            }
        }
#endif
        dst4_base[uint64_t(row) * ROUTED_W4 + c4] = acc;
    }

    if (!fused_stage_barrier(mem, gslot, tid)) return;

    const uint32_t ar_rails = active_rails_for(mem, bytes);
    if (blockIdx.x == 0u) {
        if (tid == 0u) {
            CommV5WorkItem* wi = &mem.ctl->ring[sm_ring_idx % COMM_V5_RING_CAP];
            if (mem.credit_fast != 0u) {
                wi->epoch      = mem.epoch;
                wi->seq        = wait_seq;
                wi->layout_tag = tag;
                wi->op         = COMM_V5_OP_ALLREDUCE;
                wi->slot       = slot;
                wi->bytes      = bytes;
                wi->flags      = COMM_V5_WFLAG_DEC_PARITY_SEND;
                wi->aux0       = bytes;
                wi->aux1       = 4u;
                *ptr_slot_last_seq(mem, gslot) = wait_seq;
                *ptr_slot_has_sent(mem, gslot) = slot_sent_flag_for_rails(ar_rails);
                if (single_stage) {
                    *ptr_fused_mask(mem, slot)  = 0ull;
                    *ptr_fused_grid(mem, slot)  = gridDim.x;
                    *ptr_fused_op(mem, slot)    = COMM_V5_OP_ALLREDUCE;
                    *ptr_fused_bytes(mem, slot) = bytes;
                    *ptr_fused_seq(mem, slot)   = wait_seq;
                }
                fence_sys();
                if (__builtin_expect(mem.trace_enabled != 0u, 0)) tr_doorbell = globaltimer_ns();
                st_rel_sys_u64(&wi->tag, sm_ring_idx);
                st_rel_gpu_u32(ptr_fused_valid(mem, slot), DEC_SLOT_WAITING);
            } else {
                fence_sys();
                wi->epoch      = mem.epoch;
                wi->seq        = wait_seq;
                wi->layout_tag = tag;
                wi->op         = COMM_V5_OP_ALLREDUCE;
                wi->slot       = slot;
                wi->bytes      = bytes;
                wi->flags      = COMM_V5_WFLAG_DEC_PARITY_SEND;
                wi->aux0       = bytes;
                wi->aux1       = 4u;
                *ptr_slot_last_seq(mem, gslot)      = wait_seq;
                *ptr_slot_has_sent(mem, gslot)      = 1u;
                mem.ctl->decode_last_send_seq[slot] = wait_seq;
                mem.ctl->decode_has_sent[slot]      = 1u;
                if (single_stage) {
                    *ptr_fused_mask(mem, slot)  = 0ull;
                    *ptr_fused_grid(mem, slot)  = gridDim.x;
                    *ptr_fused_op(mem, slot)    = COMM_V5_OP_ALLREDUCE;
                    *ptr_fused_bytes(mem, slot) = bytes;
                    *ptr_fused_seq(mem, slot)   = wait_seq;
                }
                if (__builtin_expect(mem.trace_enabled != 0u, 0)) tr_doorbell = globaltimer_ns();
                st_rel_gpu_u32(ptr_fused_valid(mem, slot), DEC_SLOT_WAITING);
                st_rel_sys_u64(&wi->tag, sm_ring_idx);
            }
        }
        __syncthreads();
    }

    const uint32_t parity = static_cast<uint32_t>(wait_seq & 1ull);
    if (!multi_cta_wait_peers(mem, gslot, wait_seq, tag, ar_rails, prefetch_ptr, prefetch_bytes,
                              &tr_first_rx, &tr_last_rx)) {
        return;
    }

    // Epilogue: Exact rank 0..ranks-1 FP32 Reduce + Routed RMSNorm + MXFP8 Quant (0-ULP bit-exact!)
    const uint8_t* self_p = dst;
    const float* p0 = (mem.ranks == 6u) ? reinterpret_cast<const float*>((0u == mem.rank) ? self_p : decode_recv_ptr(mem, slot, parity, 0u)) : nullptr;
    const float* p1 = (mem.ranks == 6u) ? reinterpret_cast<const float*>((1u == mem.rank) ? self_p : decode_recv_ptr(mem, slot, parity, 1u)) : nullptr;
    const float* p2 = (mem.ranks == 6u) ? reinterpret_cast<const float*>((2u == mem.rank) ? self_p : decode_recv_ptr(mem, slot, parity, 2u)) : nullptr;
    const float* p3 = (mem.ranks == 6u) ? reinterpret_cast<const float*>((3u == mem.rank) ? self_p : decode_recv_ptr(mem, slot, parity, 3u)) : nullptr;
    const float* p4 = (mem.ranks == 6u) ? reinterpret_cast<const float*>((4u == mem.rank) ? self_p : decode_recv_ptr(mem, slot, parity, 4u)) : nullptr;
    const float* p5 = (mem.ranks == 6u) ? reinterpret_cast<const float*>((5u == mem.rank) ? self_p : decode_recv_ptr(mem, slot, parity, 5u)) : nullptr;

    for (uint32_t row = blockIdx.x; row < rows; row += gridDim.x) {
        if (row >= act_rows) continue;
        const uint64_t row_off = uint64_t(row) * ROUTED_W;
        float vals[14];
        float sq = 0.0f;
#pragma unroll
        for (int i = 0; i < 14; i++) {
            const uint32_t col = uint32_t(i) * 256u + tid;
            const uint64_t idx = row_off + col;
            float v;
            if (mem.ranks == 6u) {
                v = (((((0.0f + p0[idx]) + p1[idx]) + p2[idx]) + p3[idx]) + p4[idx]) + p5[idx];
            } else {
                v = 0.0f;
                for (uint32_t r = 0u; r < mem.ranks; r++) {
                    const uint8_t* rp = (r == mem.rank) ? self_p : decode_recv_ptr(mem, slot, parity, r);
                    v += reinterpret_cast<const float*>(rp)[idx];
                }
            }
            vals[i] = v;
            sq = fmaf(v, v, sq);
        }
        sq = warp_sum_f32(sq);
        if (lane == 0u) sm_red[warp] = sq;
        __syncthreads();
        if (warp == 0u) {
            float t = (lane < 8u) ? sm_red[lane] : 0.0f;
            t = warp_sum_f32(t);
            if (lane == 0u) sm_red[0] = rsqrtf(t * (1.0f / float(ROUTED_W)) + RMS_EPS);
        }
        __syncthreads();
        const float inv = sm_red[0];

#pragma unroll
        for (int i = 0; i < 14; i++) {
            const uint32_t col = uint32_t(i) * 256u + tid;
            const float y      = vals[i] * inv * __bfloat162float(norm_w[col]);
            const float amax   = warp_max_f32(fabsf(y));
            const uint32_t sb  = dec_act_scale_ue8m0(amax);
            out_q[row_off + col] = dec_quant_e4m3_byte(y, sb);
            if (lane == 0u) {
                out_s[uint64_t(row) * (ROUTED_W / 32u) + (col >> 5u)] = static_cast<uint8_t>(sb);
            }
        }
        if (row + gridDim.x < rows) __syncthreads();
    }

    __syncthreads();
    if (__builtin_expect(mem.trace_enabled != 0u && blockIdx.x == 0u && tid == 0u, 0)) {
        if (CommV5TraceRec* tr = trace_rec_ptr(mem, sm_ring_idx)) {
            tr->t_enter_ns    = tr_enter;
            tr->t_credit_ns   = tr_credit;
            tr->t_doorbell_ns = tr_doorbell;
            tr->t_first_rx_ns = tr_first_rx;
            tr->t_last_rx_ns  = tr_last_rx;
            tr->t_exit_ns     = globaltimer_ns();
            tr->slot          = slot;
            tr->bytes         = bytes;
        }
    }
    if (tid == 0u) {
        uint32_t arrived = (gridDim.x == 1u) ? 0u : atomic_add_gpu_u32(ptr_cta_done_cnt(mem, gslot), 1u);
        if (arrived + 1u == gridDim.x) {
            *ptr_cta_enter_cnt(mem, gslot) = 0u;
            if (gridDim.x > 1u) *ptr_cta_done_cnt(mem, gslot) = 0u;
            st_rel_gpu_u32(ptr_fused_valid(mem, slot), DEC_SLOT_IDLE);
        }
    }
}

// ============================================================================
// --turbo BF16-wire routed c_ms: MoE AllReduce + routed RMSNorm + MXFP8 quant (opt-in --turbo only)
// ============================================================================
// Same collective and epilogue as ar_f32_routed_norm_quant_fused_kernel, but each rank stages its routed MoE output
// as BF16 (RN): rows x 3584 x 2 B on the wire and through the HOST_NUMA send / receive banks instead of x 4 B. The
// FP32 source is either the top-16 partials (folded in k = 0..15 order, + optional Post-WHT signs, exactly as the
// FP32 kernel) or a pre-folded [rows, 3584] FP32 accumulator. Every rank then sums the six BF16 copies (its own
// staged copy included) in FP32 in rank order 0..5, so all ranks hold bit-identical sums, and runs the FP32
// kernel's RMSNorm + E4M3 / UE8M0 epilogue. BF16 keeps 7 mantissa bits, 4 more than the E4M3 output.

__device__ __forceinline__ void bf16w_fused_desc(const CommV5DevMem& mem, uint32_t slot, uint32_t bytes, uint64_t seq) {
    *ptr_fused_mask(mem, slot)  = 0ull;
    *ptr_fused_grid(mem, slot)  = gridDim.x;
    *ptr_fused_op(mem, slot)    = COMM_V5_OP_ALLREDUCE;
    *ptr_fused_bytes(mem, slot) = bytes;
    *ptr_fused_seq(mem, slot)   = seq;
}

// Block 0 claims the decode slot (send credit) and, for multi-CTA grids, publishes the STAGING descriptor the
// other CTAs wait for. Returns false when this CTA must exit (fault, timeout or invalid state; error recorded).
__device__ __forceinline__ bool bf16w_claim_slot(const CommV5DevMem& mem, uint32_t slot, uint32_t bytes,
                                                 bool single_stage, uint64_t& wait_seq, uint64_t& ring_idx,
                                                 uint64_t& tr_enter, uint64_t& tr_credit)
{
    if (blockIdx.x != 0u) return fused_follower_wait_seq(mem, slot, COMM_V5_OP_ALLREDUCE, bytes, wait_seq, true);
    __shared__ uint64_t sm_ring_idx;
    __shared__ uint64_t sm_seq;
    __shared__ uint32_t sm_ok;
    const uint32_t tid = threadIdx.x;
    if (mem.credit_fast != 0u) {
        if (tid < 32u) {
            if (__builtin_expect(mem.trace_enabled != 0u && tid == 0u, 0)) tr_enter = globaltimer_ns();
            uint64_t ridx = 0ull, rseq = 0ull;
            const bool ok = begin_decode_credit_warp0(
                mem, slot, ptr_fused_valid(mem, slot), DEC_SLOT_IDLE, DEC_SLOT_SENDING, ridx, rseq);
            if (tid == 0u) {
                if (__builtin_expect(mem.trace_enabled != 0u, 0)) tr_credit = globaltimer_ns();
                sm_ok       = ok ? 1u : 0u;
                sm_ring_idx = ridx;
                sm_seq      = rseq;
                if (ok && !single_stage) {
                    bf16w_fused_desc(mem, slot, bytes, rseq);
                    st_rel_gpu_u32(ptr_fused_valid(mem, slot), DEC_SLOT_STAGING);
                }
            }
        }
    } else if (tid == 0u) {
        if (__builtin_expect(mem.trace_enabled != 0u, 0)) tr_enter = globaltimer_ns();
        if (check_fault_fast(mem)) {
            sm_ok = 0u;
        } else if (atomic_cas_gpu_u32(ptr_fused_valid(mem, slot), DEC_SLOT_IDLE, DEC_SLOT_SENDING) != DEC_SLOT_IDLE) {
            set_gpu_err(mem, COMM_V5_ERR_INVALID_ARG);
            sm_ok = 0u;
        } else {
            const uint64_t seq      = mem.ctl->decode_slot_seq[slot] + 1ull;
            mem.ctl->decode_slot_seq[slot] = seq;
            const uint32_t gslot    = decode_gslot(slot, seq);
            const bool has_prev     = (*ptr_slot_has_sent(mem, gslot) != 0u);
            const uint64_t prev_seq = *ptr_slot_last_seq(mem, gslot);
            const uint64_t idx      = reserve_ring_idx(mem);
            const bool ok           = wait_ring_and_slot_credit(mem, idx, has_prev, gslot, prev_seq);
            if (__builtin_expect(mem.trace_enabled != 0u, 0)) tr_credit = globaltimer_ns();
            sm_ok       = ok ? 1u : 0u;
            sm_ring_idx = idx;
            sm_seq      = seq;
            if (ok && !single_stage) {
                bf16w_fused_desc(mem, slot, bytes, seq);
                st_rel_gpu_u32(ptr_fused_valid(mem, slot), DEC_SLOT_STAGING);
            }
        }
    }
    __syncthreads();
    ring_idx = sm_ring_idx;
    wait_seq = sm_seq;
    return sm_ok != 0u;
}

// Block 0, thread 0: posts the staged BF16 payload to the proxy (work item + doorbell) and marks the slot WAITING.
__device__ __forceinline__ void bf16w_doorbell(const CommV5DevMem& mem, uint32_t slot, uint32_t gslot,
                                               uint64_t wait_seq, uint64_t ring_idx, uint32_t bytes,
                                               uint32_t ar_rails, bool single_stage, uint64_t& tr_doorbell)
{
    CommV5WorkItem* wi = &mem.ctl->ring[ring_idx % COMM_V5_RING_CAP];
    auto fill = [&]() {
        wi->epoch      = mem.epoch;
        wi->seq        = wait_seq;
        wi->layout_tag = make_ar_layout_tag(COMM_V5_OP_ALLREDUCE, bytes, 2u);
        wi->op         = COMM_V5_OP_ALLREDUCE;
        wi->slot       = slot;
        wi->bytes      = bytes;
        wi->flags      = COMM_V5_WFLAG_DEC_PARITY_SEND;
        wi->aux0       = bytes;
        wi->aux1       = 2u;
    };
    if (mem.credit_fast != 0u) {
        fill();
        *ptr_slot_last_seq(mem, gslot) = wait_seq;
        *ptr_slot_has_sent(mem, gslot) = slot_sent_flag_for_rails(ar_rails);
        if (single_stage) bf16w_fused_desc(mem, slot, bytes, wait_seq);
        fence_sys();
        if (__builtin_expect(mem.trace_enabled != 0u, 0)) tr_doorbell = globaltimer_ns();
        st_rel_sys_u64(&wi->tag, ring_idx);
        st_rel_gpu_u32(ptr_fused_valid(mem, slot), DEC_SLOT_WAITING);
    } else {
        fence_sys();
        fill();
        *ptr_slot_last_seq(mem, gslot)      = wait_seq;
        *ptr_slot_has_sent(mem, gslot)      = 1u;
        mem.ctl->decode_last_send_seq[slot] = wait_seq;
        mem.ctl->decode_has_sent[slot]      = 1u;
        if (single_stage) bf16w_fused_desc(mem, slot, bytes, wait_seq);
        if (__builtin_expect(mem.trace_enabled != 0u, 0)) tr_doorbell = globaltimer_ns();
        st_rel_gpu_u32(ptr_fused_valid(mem, slot), DEC_SLOT_WAITING);
        st_rel_sys_u64(&wi->tag, ring_idx);
    }
}

// Every CTA: trace record (block 0) and slot release by the last CTA to finish.
__device__ __forceinline__ void bf16w_finish(const CommV5DevMem& mem, uint32_t slot, uint32_t gslot, uint64_t ring_idx,
                                             uint32_t bytes, uint64_t tr_enter, uint64_t tr_credit,
                                             uint64_t tr_doorbell, uint64_t tr_first_rx, uint64_t tr_last_rx)
{
    __syncthreads();
    if (__builtin_expect(mem.trace_enabled != 0u && blockIdx.x == 0u && threadIdx.x == 0u, 0)) {
        if (CommV5TraceRec* tr = trace_rec_ptr(mem, ring_idx)) {
            tr->t_enter_ns    = tr_enter;
            tr->t_credit_ns   = tr_credit;
            tr->t_doorbell_ns = tr_doorbell;
            tr->t_first_rx_ns = tr_first_rx;
            tr->t_last_rx_ns  = tr_last_rx;
            tr->t_exit_ns     = globaltimer_ns();
            tr->slot          = slot;
            tr->bytes         = bytes;
        }
    }
    if (threadIdx.x == 0u) {
        const uint32_t arrived = (gridDim.x == 1u) ? 0u : atomic_add_gpu_u32(ptr_cta_done_cnt(mem, gslot), 1u);
        if (arrived + 1u == gridDim.x) {
            *ptr_cta_enter_cnt(mem, gslot) = 0u;
            if (gridDim.x > 1u) *ptr_cta_done_cnt(mem, gslot) = 0u;
            st_rel_gpu_u32(ptr_fused_valid(mem, slot), DEC_SLOT_IDLE);
        }
    }
}

__global__ __launch_bounds__(256, 2)
void ar_bf16w_routed_norm_quant_fused_kernel(
    CommV5DevMem mem,
    const float* __restrict__ moe_partials,   // [rows, 16, 3584] FP32, or nullptr with moe_accum
    const uint32_t* __restrict__ topk_ids,    // optional [rows, 16] validity guard (< 896), partials only
    const uint32_t* __restrict__ postwht_sign_mask, // optional [112] signs.out: partials are pre-WHT
    const float* __restrict__ moe_accum,      // [rows, 3584] FP32 (already folded), or nullptr with moe_partials
    const __nv_bfloat16* __restrict__ norm_w, // [3584] BF16
    uint8_t* __restrict__ out_q,              // [rows, 3584] E4M3
    uint8_t* __restrict__ out_s,              // [rows, 112] UE8M0
    float* __restrict__ out_sum_f32,          // optional [rows, 3584]: the reduced FP32 sum (tests)
    uint32_t rows,
    const uint32_t* __restrict__ d_active_rows,
    uint32_t slot,
    const uint8_t* __restrict__ prefetch_ptr,
    uint32_t prefetch_bytes)
{
    constexpr uint32_t ROUTED_W    = 3584u;
    constexpr uint32_t ROUTED_W4   = ROUTED_W >> 2u;  // 896 float4s / uint2 BF16x4 per row
    constexpr uint32_t TOP_K       = 16u;
    constexpr uint32_t NUM_EXPERTS = 896u;
    constexpr float    RMS_EPS     = 1e-5f;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;

    if (rows == 0u || rows > COMM_V5_MS_BF16W_MAX_ROWS || slot >= COMM_V5_DECODE_SLOTS ||
        (moe_partials == nullptr) == (moe_accum == nullptr)) {
        if (blockIdx.x == 0u && tid == 0u) set_gpu_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    const uint32_t bytes    = rows * ROUTED_W * 2u;
    const uint64_t tag      = make_ar_layout_tag(COMM_V5_OP_ALLREDUCE, bytes, 2u);
    const bool single_stage = (gridDim.x == 1u);

    uint64_t wait_seq = 0ull, ring_idx = 0ull;
    uint64_t tr_enter = 0ull, tr_credit = 0ull, tr_doorbell = 0ull, tr_first_rx = 0ull, tr_last_rx = 0ull;
#if !KIMI_TURBO_CMS_WIDE
    __shared__ uint8_t sm_kvalid[TOP_K];
#endif
    __shared__ float   sm_red[8];
    if (!bf16w_claim_slot(mem, slot, bytes, single_stage, wait_seq, ring_idx, tr_enter, tr_credit)) return;

    const uint32_t gslot    = decode_gslot(slot, wait_seq);
    const uint32_t act_rows = d_active_rows ? *d_active_rows : rows;
    uint8_t* dst            = decode_send_ptr(mem, slot, wait_seq);
    uint2* dst4_base        = reinterpret_cast<uint2*>(dst);

#if KIMI_TURBO_CMS_WIDE
    // Stage: one warp per (row, 128-column block) unit over the whole grid, as the FP32 kernel, so the grid can exceed
    // the row count. Each column is the same FP32 value as in the row-per-CTA form (top-16 fold in k = 0..15 order
    // over the valid slots, optional Post-WHT signs of its block, or the accumulator) rounded to BF16 (RN).
    constexpr uint32_t ROUTED_BLKS = ROUTED_W4 / 32u;  // 28 warp units (128 columns) per row
    for (uint32_t u = blockIdx.x * 8u + warp; u < rows * ROUTED_BLKS; u += gridDim.x * 8u) {
        const uint32_t row = u / ROUTED_BLKS;
        const uint32_t blk = u - row * ROUTED_BLKS;
        const uint32_t c4  = blk * 32u + lane;
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (row < act_rows) {
            if (moe_partials != nullptr) {
#if KIMI_MOE_DOWN_Q1417
                // The slab holds the row's Q14.17 accumulators (kimi_ptx.cuh): one read per column, no top-16 fold,
                // the same value as the row-per-CTA form below.
                (void)NUM_EXPERTS;
                acc = kimi::moe_dec_q1417_fold(moe_partials + uint64_t(row) * (TOP_K * ROUTED_W), blk, postwht_sign_mask);
#else
                const uint32_t id     = (topk_ids != nullptr && lane < TOP_K) ? topk_ids[uint64_t(row) * TOP_K + lane] : 0u;
                const uint32_t kvalid = __ballot_sync(0xFFFFFFFFu, lane < TOP_K && id < NUM_EXPERTS);
                const float4* part4   = reinterpret_cast<const float4*>(moe_partials + uint64_t(row) * (TOP_K * ROUTED_W)) + c4;
#pragma unroll
                for (uint32_t k = 0u; k < TOP_K; k++) {
                    if (((kvalid >> k) & 1u) != 0u) {
                        float4 v = part4[uint64_t(k) * ROUTED_W4];
                        acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
                    }
                }
                if (postwht_sign_mask != nullptr) {
                    float pv[4] = {acc.x, acc.y, acc.z, acc.w};
                    kimi::postwht_signs128(pv, postwht_sign_mask, blk);
                    acc = make_float4(pv[0], pv[1], pv[2], pv[3]);
                }
#endif
            } else {
                acc = reinterpret_cast<const float4*>(moe_accum + uint64_t(row) * ROUTED_W)[c4];
            }
            dst4_base[uint64_t(row) * ROUTED_W4 + c4] =
                make_uint2(f32x2_to_bf16x2_bits(acc.x, acc.y), f32x2_to_bf16x2_bits(acc.z, acc.w));
        } else {
            dst4_base[uint64_t(row) * ROUTED_W4 + c4] = make_uint2(0u, 0u);
        }
    }
#else
    // Stage: FP32 row (top-16 fold in k = 0..15 order, or the accumulator) -> BF16 RN, 4 columns per uint2.
    // Post-WHT partials: each warp owns one whole 128-column block per c4 iteration (warp-uniform trip count).
    for (uint32_t row = blockIdx.x; row < rows; row += gridDim.x) {
        uint2* dst_row4 = dst4_base + uint64_t(row) * ROUTED_W4;
        if (row < act_rows) {
#if KIMI_MOE_DOWN_Q1417
            // The slab holds the row's Q14.17 accumulators (kimi_ptx.cuh): one read per column, no top-16 fold.
            (void)NUM_EXPERTS;
            const float* q_row = moe_partials ? moe_partials + uint64_t(row) * (TOP_K * ROUTED_W) : nullptr;
#else
            if (moe_partials != nullptr) {
                if (tid < TOP_K) {
                    sm_kvalid[tid] = (!topk_ids || topk_ids[uint64_t(row) * TOP_K + tid] < NUM_EXPERTS) ? 1u : 0u;
                }
                __syncthreads();
            }
#endif
            const float4* part_row4 = moe_partials ? reinterpret_cast<const float4*>(
                moe_partials + uint64_t(row) * (TOP_K * ROUTED_W)) : nullptr;
            const float4* acc_row4  = moe_accum ? reinterpret_cast<const float4*>(
                moe_accum + uint64_t(row) * ROUTED_W) : nullptr;
            for (uint32_t c4 = tid; c4 < ROUTED_W4; c4 += 256u) {
                float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#if KIMI_MOE_DOWN_Q1417
                if (q_row != nullptr) {
                    acc = kimi::moe_dec_q1417_fold(q_row, c4 >> 5u, postwht_sign_mask);
                } else
#endif
                if (part_row4 != nullptr) {
#pragma unroll
                    for (uint32_t k = 0u; k < TOP_K; k++) {
                        if (sm_kvalid[k] != 0u) {
                            float4 v = part_row4[uint64_t(k) * ROUTED_W4 + c4];
                            acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
                        }
                    }
                    if (postwht_sign_mask != nullptr) {
                        float pv[4] = {acc.x, acc.y, acc.z, acc.w};
                        kimi::postwht_signs128(pv, postwht_sign_mask, c4 >> 5u);
                        acc = make_float4(pv[0], pv[1], pv[2], pv[3]);
                    }
                } else {
                    acc = acc_row4[c4];
                }
                dst_row4[c4] = make_uint2(f32x2_to_bf16x2_bits(acc.x, acc.y), f32x2_to_bf16x2_bits(acc.z, acc.w));
            }
        } else {
            for (uint32_t c4 = tid; c4 < ROUTED_W4; c4 += 256u) dst_row4[c4] = make_uint2(0u, 0u);
        }
        if (row + gridDim.x < rows) __syncthreads();
    }
#endif

    if (!fused_stage_barrier(mem, gslot, tid)) return;

    const uint32_t ar_rails = active_rails_for(mem, bytes);
    if (blockIdx.x == 0u) {
        if (tid == 0u) {
            bf16w_doorbell(mem, slot, gslot, wait_seq, ring_idx, bytes, ar_rails, single_stage, tr_doorbell);
        }
        __syncthreads();
    }

    const uint32_t parity = static_cast<uint32_t>(wait_seq & 1ull);
    if (!multi_cta_wait_peers(mem, gslot, wait_seq, tag, ar_rails, prefetch_ptr, prefetch_bytes,
                              &tr_first_rx, &tr_last_rx)) {
        return;
    }

    // Epilogue: FP32 sum of the BF16 copies in rank order 0..ranks-1 + routed RMSNorm + MXFP8 quant.
    const uint8_t* self_p = dst;
    auto rank_src = [&](uint32_t r) {
        return reinterpret_cast<const __nv_bfloat16*>((r == mem.rank) ? self_p : decode_recv_ptr(mem, slot, parity, r));
    };
    const bool six = (mem.ranks == 6u);
    const __nv_bfloat16* p0 = six ? rank_src(0u) : nullptr;
    const __nv_bfloat16* p1 = six ? rank_src(1u) : nullptr;
    const __nv_bfloat16* p2 = six ? rank_src(2u) : nullptr;
    const __nv_bfloat16* p3 = six ? rank_src(3u) : nullptr;
    const __nv_bfloat16* p4 = six ? rank_src(4u) : nullptr;
    const __nv_bfloat16* p5 = six ? rank_src(5u) : nullptr;

    for (uint32_t row = blockIdx.x; row < rows; row += gridDim.x) {
        if (row >= act_rows) continue;
        const uint64_t row_off = uint64_t(row) * ROUTED_W;
        float vals[14];
        float sq = 0.0f;
#pragma unroll
        for (int i = 0; i < 14; i++) {
            const uint32_t col = uint32_t(i) * 256u + tid;
            const uint64_t idx = row_off + col;
            float v;
            if (six) {
                v = (((((0.0f + __bfloat162float(p0[idx])) + __bfloat162float(p1[idx])) + __bfloat162float(p2[idx])) +
                      __bfloat162float(p3[idx])) + __bfloat162float(p4[idx])) + __bfloat162float(p5[idx]);
            } else {
                v = 0.0f;
                for (uint32_t r = 0u; r < mem.ranks; r++) v += __bfloat162float(rank_src(r)[idx]);
            }
            if (out_sum_f32 != nullptr) out_sum_f32[idx] = v;
            vals[i] = v;
            sq = fmaf(v, v, sq);
        }
        sq = warp_sum_f32(sq);
        if (lane == 0u) sm_red[warp] = sq;
        __syncthreads();
        if (warp == 0u) {
            float t = (lane < 8u) ? sm_red[lane] : 0.0f;
            t = warp_sum_f32(t);
            if (lane == 0u) sm_red[0] = rsqrtf(t * (1.0f / float(ROUTED_W)) + RMS_EPS);
        }
        __syncthreads();
        const float inv = sm_red[0];

#pragma unroll
        for (int i = 0; i < 14; i++) {
            const uint32_t col = uint32_t(i) * 256u + tid;
            const float y      = vals[i] * inv * __bfloat162float(norm_w[col]);
            const float amax   = warp_max_f32(fabsf(y));
            const uint32_t sb  = dec_act_scale_ue8m0(amax);
            out_q[row_off + col] = dec_quant_e4m3_byte(y, sb);
            if (lane == 0u) {
                out_s[uint64_t(row) * (ROUTED_W / 32u) + (col >> 5u)] = static_cast<uint8_t>(sb);
            }
        }
        if (row + gridDim.x < rows) __syncthreads();
    }

    bf16w_finish(mem, slot, gslot, ring_idx, bytes, tr_enter, tr_credit, tr_doorbell, tr_first_rx, tr_last_rx);
}

}  // namespace kimi_comm_v5

// ============================================================================
// Public C Launchers (launch errors only attributed when pre-launch CUDA was clean)
// ============================================================================
extern "C" {

static inline void check_launch_cuda_err(const CommV5DevMem* mem, cudaError_t pre_err) {
    if (pre_err == cudaSuccess) {
        cudaError_t ce = cudaGetLastError();
        if (ce != cudaSuccess) {
            kimi_comm_v5::host_record_err(mem, COMM_V5_ERR_CUDA);
        }
    }
}

// Cap spin-waiting CTAs across all valid decode sizes.
static inline uint32_t decode_cta_cap(const CommV5DevMem* mem) {
    uint32_t cap = mem->gpu_ctl ? 4u : 8u;
    if (mem->max_wait_ctas > 0u && cap > mem->max_wait_ctas) cap = mem->max_wait_ctas;
    return cap;
}

// Wider grids for the c_attn BF16 and c_ms routed fused collectives. Their follower handshakes
// (fused_valid/grid/mask, copy_done_cnt, cta_enter/done_cnt, wait_done_seq) all live in gpu_ctl
// HBM; without gpu_ctl they would spin on HOST_NUMA words, so that fallback keeps decode_cta_cap.
// Caps and per-CTA work come from a CX-7 loopback sweep (test_comm_v5 --bench-grid): past these
// points the extra spinning CTAs cost more than the parallel copy/reduce saves.
static constexpr uint32_t DECODE_ATTN_WIDE_CTAS = 12u;
static constexpr uint32_t DECODE_MS_WIDE_CTAS   = 16u;
static inline uint32_t decode_wide_cta_cap(const CommV5DevMem* mem, uint32_t want) {
    if (mem->gpu_ctl == nullptr) return decode_cta_cap(mem);
    if (mem->max_wait_ctas > 0u && want > mem->max_wait_ctas) want = mem->max_wait_ctas;
    return want;
}

// c_attn grid (gpu_ctl): min(12, max(4, ceil(tiles / 12))) CTAs over 1024-element tiles, never more
// than tiles. For M rows of 7168 (7M tiles): M <= 6 -> 4, M = 7..15 -> ceil(7M / 12) = 5..9,
// M = 16 or 17 -> 10, M = 18 -> 11, M >= 19 -> 12. Without gpu_ctl the grid is min(tiles, decode_cta_cap).
static inline uint32_t ar_bf16_fused_grid(const CommV5DevMem* mem, uint32_t num_elems) {
    const uint64_t tiles = (uint64_t(num_elems) + 1023ull) / 1024ull;
    uint64_t want = tiles;
    if (mem->gpu_ctl != nullptr) {
        const uint64_t spread = (tiles + 11ull) / 12ull;
        want = (spread > 4ull) ? spread : 4ull;
        if (want > tiles) want = tiles;
    }
    const uint32_t cap = decode_wide_cta_cap(mem, DECODE_ATTN_WIDE_CTAS);
    return (want < 1ull) ? 1u : ((want > uint64_t(cap)) ? cap : static_cast<uint32_t>(want));
}

// c_ms grid: at least one CTA per row for the RMSNorm epilogue, and about three 128-column stage
// units per warp (28 units per row, 8 warps per CTA): M=1 -> 2, M=6 -> 7, M >= 13 -> 16 CTAs.
static inline uint32_t routed_norm_quant_grid(const CommV5DevMem* mem, uint32_t rows) {
    const uint32_t stage = (rows * 28u + 23u) / 24u;
    const uint32_t want  = (stage > rows) ? stage : rows;
    const uint32_t cap   = decode_wide_cta_cap(mem, DECODE_MS_WIDE_CTAS);
    return (want > cap) ? cap : want;
}

void kimi_comm_v5_ar_send_bf16(
    const CommV5DevMem* mem, const comm_v5_bf16_t* local_in,
    uint32_t num_elems, uint32_t slot, cudaStream_t stream)
{
    if (!mem || !mem->ctl) return;
    if (!local_in || num_elems == 0u || slot >= COMM_V5_DECODE_SLOTS) {
        kimi_comm_v5::host_record_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    cudaError_t pre = cudaPeekAtLastError();
    kimi_comm_v5::ar_send_kernel<__nv_bfloat16><<<1, 256, 0, stream>>>(*mem, local_in, num_elems, slot);
    check_launch_cuda_err(mem, pre);
}

void kimi_comm_v5_ar_send_f32(
    const CommV5DevMem* mem, const float* local_in,
    uint32_t num_elems, uint32_t slot, cudaStream_t stream)
{
    if (!mem || !mem->ctl) return;
    if (!local_in || num_elems == 0u || slot >= COMM_V5_DECODE_SLOTS) {
        kimi_comm_v5::host_record_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    cudaError_t pre = cudaPeekAtLastError();
    kimi_comm_v5::ar_send_kernel<float><<<1, 256, 0, stream>>>(*mem, local_in, num_elems, slot);
    check_launch_cuda_err(mem, pre);
}

void kimi_comm_v5_ar_wait_bf16(
    const CommV5DevMem* mem, comm_v5_bf16_t* out_bf16,
    uint32_t num_elems, uint32_t slot,
    const void* l2_prefetch_ptr, uint32_t l2_prefetch_bytes, cudaStream_t stream)
{
    if (!mem || !mem->ctl) return;
    if (!out_bf16 || num_elems == 0u || slot >= COMM_V5_DECODE_SLOTS) {
        kimi_comm_v5::host_record_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    uint64_t tiles = (uint64_t(num_elems) + 2047ull) / 2048ull;
    uint32_t cap   = decode_cta_cap(mem);
    uint32_t grid  = (tiles < 1ull) ? 1u : ((tiles > uint64_t(cap)) ? cap : static_cast<uint32_t>(tiles));
    cudaError_t pre = cudaPeekAtLastError();
    kimi_comm_v5::ar_wait_bf16_kernel<<<grid, 256, 0, stream>>>(
        *mem, out_bf16, num_elems, slot,
        static_cast<const uint8_t*>(l2_prefetch_ptr), l2_prefetch_bytes);
    check_launch_cuda_err(mem, pre);
}

void kimi_comm_v5_ar_wait_f32(
    const CommV5DevMem* mem, float* out_f32,
    uint32_t num_elems, uint32_t slot,
    const void* l2_prefetch_ptr, uint32_t l2_prefetch_bytes, cudaStream_t stream)
{
    if (!mem || !mem->ctl) return;
    if (!out_f32 || num_elems == 0u || slot >= COMM_V5_DECODE_SLOTS) {
        kimi_comm_v5::host_record_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    uint64_t tiles = (uint64_t(num_elems) + 1023ull) / 1024ull;
    uint32_t cap   = decode_cta_cap(mem);
    uint32_t grid  = (tiles < 1ull) ? 1u : ((tiles > uint64_t(cap)) ? cap : static_cast<uint32_t>(tiles));
    cudaError_t pre = cudaPeekAtLastError();
    kimi_comm_v5::ar_wait_f32_kernel<<<grid, 256, 0, stream>>>(
        *mem, out_f32, num_elems, slot,
        static_cast<const uint8_t*>(l2_prefetch_ptr), l2_prefetch_bytes);
    check_launch_cuda_err(mem, pre);
}

void kimi_comm_v5_ar_wait_fp32_rmsnorm(
    const CommV5DevMem* mem,
    const float* resid_f32,
    const void* weight,
    int w_is_bf16,
    float eps,
    comm_v5_bf16_t* norm_out_bf16,
    float* norm_out_f32,
    float* save_f32,
    uint32_t rows,
    uint32_t width,
    uint32_t slot,
    const void* l2_prefetch_ptr,
    uint32_t l2_prefetch_bytes,
    cudaStream_t stream)
{
    if (!mem || !mem->ctl) return;
    if (!weight || rows == 0u || width == 0u || slot >= COMM_V5_DECODE_SLOTS) {
        kimi_comm_v5::host_record_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    uint32_t cap  = decode_cta_cap(mem);
    uint32_t grid = (rows > cap) ? cap : rows;
    cudaError_t pre = cudaPeekAtLastError();
    kimi_comm_v5::ar_wait_fp32_rmsnorm_kernel<<<grid, 256, 0, stream>>>(
        *mem, resid_f32, weight, w_is_bf16, eps,
        norm_out_bf16, norm_out_f32, save_f32,
        rows, width, slot,
        static_cast<const uint8_t*>(l2_prefetch_ptr), l2_prefetch_bytes);
    check_launch_cuda_err(mem, pre);
}

void kimi_comm_v5_allgather_down_router_send(
    const CommV5DevMem* mem,
    const CommV5DownRouterDesc* desc,
    const comm_v5_bf16_t* local_down_bf16,
    const CommV5RouterCand* local_cands,
    uint32_t rows,
    uint32_t slot,
    cudaStream_t stream)
{
    if (!mem || !mem->ctl) return;
    uint32_t top_k = 0u;
    if (!desc || !local_cands ||
        rows == 0u || slot >= COMM_V5_DECODE_SLOTS ||
        !kimi_comm_v5::validate_down_router_desc(*desc, mem->ranks, top_k) ||
        (desc->down_cols[mem->rank] > 0u && !local_down_bf16)) {
        kimi_comm_v5::host_record_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    cudaError_t pre = cudaPeekAtLastError();
    kimi_comm_v5::allgather_down_router_send_kernel<<<1, 256, 0, stream>>>(
        *mem, *desc, local_down_bf16, local_cands, rows, slot);
    check_launch_cuda_err(mem, pre);
}

void kimi_comm_v5_allgather_down_router_wait(
    const CommV5DevMem* mem,
    const CommV5DownRouterDesc* desc,
    comm_v5_bf16_t* out_down_bf16,
    float* out_router_biased_opt,
    float* out_router_sig_opt,
    float* out_router_gates_opt,
    uint32_t* out_router_ids,
    uint32_t rows,
    uint32_t slot,
    cudaStream_t stream)
{
    if (!mem || !mem->ctl) return;
    uint32_t top_k = 0u;
    if (!desc || !out_down_bf16 || !out_router_ids ||
        rows == 0u || slot >= COMM_V5_DECODE_SLOTS ||
        !kimi_comm_v5::validate_down_router_desc(*desc, mem->ranks, top_k)) {
        kimi_comm_v5::host_record_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    uint32_t cap  = decode_cta_cap(mem);
    uint32_t grid = (rows > cap) ? cap : rows;
    constexpr uint32_t mode_flags = kimi_comm_v5::DEC_MODE_BITONIC_ROUTER;
    cudaError_t pre = cudaPeekAtLastError();
    kimi_comm_v5::allgather_down_router_wait_kernel<true><<<grid, 256, 0, stream>>>(
        *mem, *desc, out_down_bf16, out_router_biased_opt, out_router_sig_opt, out_router_gates_opt,
        out_router_ids, rows, slot, mode_flags);
    check_launch_cuda_err(mem, pre);
}

void kimi_comm_v5_ar_bf16_fused(
    const CommV5DevMem* mem,
    const comm_v5_bf16_t* local_in,
    comm_v5_bf16_t* out_bf16,
    uint32_t num_elems,
    uint32_t slot,
    const void* l2_prefetch_ptr,
    uint32_t l2_prefetch_bytes,
    cudaStream_t stream)
{
    if (!mem || !mem->ctl) return;
    if (!out_bf16 || num_elems == 0u || slot >= COMM_V5_DECODE_SLOTS) {
        kimi_comm_v5::host_record_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    uint32_t grid = ar_bf16_fused_grid(mem, num_elems);
    cudaError_t pre = cudaPeekAtLastError();
    kimi_comm_v5::ar_bf16_fused_kernel<false><<<grid, 256, 0, stream>>>(
        *mem, local_in, out_bf16, num_elems, slot,
        static_cast<const uint8_t*>(l2_prefetch_ptr), l2_prefetch_bytes);
    check_launch_cuda_err(mem, pre);
}

void kimi_comm_v5_gather_owned_bf16(
    const CommV5DevMem* mem, const comm_v5_bf16_t* local_in, comm_v5_bf16_t* out_bf16,
    uint32_t rows, uint32_t row_width, const uint32_t* row_owners, uint32_t slot, cudaStream_t stream)
{
    if (!mem || !mem->ctl) return;
    const uint64_t elements = uint64_t(rows) * row_width;
    if (!local_in || !out_bf16 || !row_owners || elements == 0u ||
        (row_width & 7u) != 0u || (reinterpret_cast<uintptr_t>(out_bf16) & 15u) != 0u ||
        elements > COMM_V5_DECODE_SLOT_BYTES / sizeof(comm_v5_bf16_t) || slot >= COMM_V5_DECODE_SLOTS) {
        kimi_comm_v5::host_record_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    const uint32_t grid = ar_bf16_fused_grid(mem, static_cast<uint32_t>(elements));
    const cudaError_t pre = cudaPeekAtLastError();
    kimi_comm_v5::ar_bf16_fused_kernel<false, false, true><<<grid, 256, 0, stream>>>(
        *mem, local_in, out_bf16, static_cast<uint32_t>(elements), slot, nullptr, 0u, row_width, nullptr,
        row_owners);
    check_launch_cuda_err(mem, pre);
}

void kimi_comm_v5_ar_bf16_fused_add_residual(
    const CommV5DevMem* mem,
    const comm_v5_bf16_t* local_in,
    comm_v5_bf16_t* residual_inout,
    uint32_t num_elems,
    uint32_t row_stride,
    const uint32_t* d_active_rows,
    uint32_t slot,
    const void* l2_prefetch_ptr,
    uint32_t l2_prefetch_bytes,
    cudaStream_t stream)
{
    if (!mem || !mem->ctl) return;
    if (!residual_inout || num_elems == 0u || slot >= COMM_V5_DECODE_SLOTS) {
        kimi_comm_v5::host_record_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    uint32_t grid = ar_bf16_fused_grid(mem, num_elems);
    cudaError_t pre = cudaPeekAtLastError();
    kimi_comm_v5::ar_bf16_fused_kernel<true><<<grid, 256, 0, stream>>>(
        *mem, local_in, residual_inout, num_elems, slot,
        static_cast<const uint8_t*>(l2_prefetch_ptr), l2_prefetch_bytes,
        row_stride, d_active_rows);
    check_launch_cuda_err(mem, pre);
}

void kimi_ast_ar_bf16_fused_add_residual(
    const CommV5DevMem* mem,
    const comm_v5_bf16_t* local_in,
    comm_v5_bf16_t* residual_inout,
    uint32_t num_elems,
    uint32_t row_stride,
    const uint32_t* d_active_rows,
    uint32_t slot,
    const void* l2_prefetch_ptr,
    uint32_t l2_prefetch_bytes,
    cudaStream_t stream)
{
    if (!mem || !mem->ctl) return;
    if (!residual_inout || num_elems == 0u || slot >= COMM_V5_DECODE_SLOTS) {
        kimi_comm_v5::host_record_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    uint32_t grid = ar_bf16_fused_grid(mem, num_elems);
    cudaError_t pre = cudaPeekAtLastError();
    kimi_comm_v5::ar_bf16_fused_kernel<true,true><<<grid, 256, 0, stream>>>(
        *mem, local_in, residual_inout, num_elems, slot,
        static_cast<const uint8_t*>(l2_prefetch_ptr), l2_prefetch_bytes,
        row_stride, d_active_rows);
    check_launch_cuda_err(mem, pre);
}

void kimi_comm_v5_ar_f32_routed_norm_quant_fused(
    const CommV5DevMem* mem,
    const float* moe_partials,
    const uint32_t* topk_ids,
    const comm_v5_bf16_t* norm_w,
    uint8_t* out_q,
    uint8_t* out_s,
    uint32_t rows,
    const uint32_t* d_active_rows,
    uint32_t slot,
    const void* l2_prefetch_ptr,
    uint32_t l2_prefetch_bytes,
    cudaStream_t stream)
{
    kimi_comm_v5_ar_f32_routed_norm_quant_fused_postwht(
        mem, moe_partials, topk_ids, nullptr, norm_w, out_q, out_s, rows, d_active_rows, slot,
        l2_prefetch_ptr, l2_prefetch_bytes, stream);
}

void kimi_comm_v5_ar_f32_routed_norm_quant_fused_postwht(
    const CommV5DevMem* mem,
    const float* moe_partials,
    const uint32_t* topk_ids,
    const uint32_t* postwht_sign_mask,
    const comm_v5_bf16_t* norm_w,
    uint8_t* out_q,
    uint8_t* out_s,
    uint32_t rows,
    const uint32_t* d_active_rows,
    uint32_t slot,
    const void* l2_prefetch_ptr,
    uint32_t l2_prefetch_bytes,
    cudaStream_t stream)
{
    if (!mem || !mem->ctl) return;
    if (!moe_partials || !norm_w || !out_q || !out_s ||
        rows == 0u || rows > COMM_V5_MS_ROUTED_SLOT_ROWS || slot >= COMM_V5_DECODE_SLOTS) {
        kimi_comm_v5::host_record_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    uint32_t grid = routed_norm_quant_grid(mem, rows);
    cudaError_t pre = cudaPeekAtLastError();
    kimi_comm_v5::ar_f32_routed_norm_quant_fused_kernel<<<grid, 256, 0, stream>>>(
        *mem, moe_partials, topk_ids, postwht_sign_mask, norm_w, out_q, out_s,
        rows, d_active_rows, slot,
        static_cast<const uint8_t*>(l2_prefetch_ptr), l2_prefetch_bytes);
    check_launch_cuda_err(mem, pre);
}

void kimi_comm_v5_ar_bf16w_routed_norm_quant_fused(
    const CommV5DevMem* mem,
    const float* moe_partials,
    const uint32_t* topk_ids,
    const uint32_t* postwht_sign_mask,
    const float* moe_accum,
    const comm_v5_bf16_t* norm_w,
    uint8_t* out_q,
    uint8_t* out_s,
    float* out_sum_f32,
    uint32_t rows,
    const uint32_t* d_active_rows,
    uint32_t slot,
    const void* l2_prefetch_ptr,
    uint32_t l2_prefetch_bytes,
    cudaStream_t stream)
{
    if (!mem || !mem->ctl) return;
    if ((moe_partials == nullptr) == (moe_accum == nullptr) || !norm_w || !out_q || !out_s ||
        rows == 0u || rows > COMM_V5_MS_BF16W_MAX_ROWS || slot >= COMM_V5_DECODE_SLOTS) {
        kimi_comm_v5::host_record_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
#if KIMI_TURBO_CMS_WIDE
    // The FP32 routed c_ms grid: max(rows, ~3 stage units per warp), capped at DECODE_MS_WIDE_CTAS when the follower
    // handshakes live in gpu_ctl (else decode_cta_cap) and at max_wait_ctas (the SM count: every CTA must be resident).
    static_assert(COMM_V5_MS_BF16W_MAX_ROWS * 3584u * 2u <= COMM_V5_DECODE_SLOT_BYTES,
                  "a BF16-wire c_ms call must fit one decode slot");
    const uint32_t grid = routed_norm_quant_grid(mem, rows);
#else
    uint32_t cap  = decode_cta_cap(mem);
    uint32_t grid = (rows > cap) ? cap : rows;
#endif
    cudaError_t pre = cudaPeekAtLastError();
    kimi_comm_v5::ar_bf16w_routed_norm_quant_fused_kernel<<<grid, 256, 0, stream>>>(
        *mem, moe_partials, topk_ids, postwht_sign_mask, moe_accum, norm_w, out_q, out_s, out_sum_f32,
        rows, d_active_rows, slot,
        static_cast<const uint8_t*>(l2_prefetch_ptr), l2_prefetch_bytes);
    check_launch_cuda_err(mem, pre);
}

static void launch_ar_f32_fused_impl(
    const CommV5DevMem* mem,
    const float* local_in,
    float* out_f32,
    uint32_t num_elems,
    uint32_t slot,
    const void* l2_prefetch_ptr,
    uint32_t l2_prefetch_bytes,
    int default_split_sh,
    cudaStream_t stream)
{
    if (!mem || !mem->ctl) return;
    if (!local_in || !out_f32 || num_elems == 0u || slot >= COMM_V5_DECODE_SLOTS) {
        kimi_comm_v5::host_record_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    bool ms_owner = (slot == COMM_V5_SLOT_MOE_SHARED_AR) && (mem->ranks == 6u) &&
                    ((num_elems % 10752u) == 0u) && ((num_elems / 10752u) <= 16u) &&
                    (mem->loopback_mode == 0u && default_split_sh != 0);
    uint64_t tiles = (uint64_t(num_elems) + 1023ull) / 1024ull;
    uint32_t cap   = decode_cta_cap(mem);
    uint32_t grid  = (tiles < 1ull) ? 1u : ((tiles > uint64_t(cap)) ? cap : static_cast<uint32_t>(tiles));
    cudaError_t pre = cudaPeekAtLastError();
    kimi_comm_v5::ar_f32_fused_kernel<<<grid, 256, 0, stream>>>(
        *mem, local_in, out_f32, num_elems, slot,
        static_cast<const uint8_t*>(l2_prefetch_ptr), l2_prefetch_bytes,
        ms_owner ? 1u : 0u);
    check_launch_cuda_err(mem, pre);
}

void kimi_comm_v5_ar_f32_fused(
    const CommV5DevMem* mem,
    const float* local_in,
    float* out_f32,
    uint32_t num_elems,
    uint32_t slot,
    const void* l2_prefetch_ptr,
    uint32_t l2_prefetch_bytes,
    cudaStream_t stream)
{
    launch_ar_f32_fused_impl(
        mem, local_in, out_f32, num_elems, slot, l2_prefetch_ptr, l2_prefetch_bytes, 0, stream);
}

void kimi_comm_v5_ar_f32_owner_fused(
    const CommV5DevMem* mem,
    const float* local_in,
    float* out_f32,
    uint32_t num_elems,
    uint32_t slot,
    const void* l2_prefetch_ptr,
    uint32_t l2_prefetch_bytes,
    cudaStream_t stream)
{
    launch_ar_f32_fused_impl(
        mem, local_in, out_f32, num_elems, slot, l2_prefetch_ptr, l2_prefetch_bytes, 1, stream);
}

void kimi_comm_v5_ar_f32_plain_fused(
    const CommV5DevMem* mem,
    const float* local_in,
    float* out_f32,
    uint32_t num_elems,
    uint32_t slot,
    const void* l2_prefetch_ptr,
    uint32_t l2_prefetch_bytes,
    cudaStream_t stream)
{
    if (!mem || !mem->ctl) return;
    if (!local_in || !out_f32 || num_elems == 0u || slot >= COMM_V5_DECODE_SLOTS) {
        kimi_comm_v5::host_record_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    uint64_t tiles = (uint64_t(num_elems) + 1023ull) / 1024ull;
    uint32_t cap   = decode_cta_cap(mem);
    uint32_t grid  = (tiles < 1ull) ? 1u : ((tiles > uint64_t(cap)) ? cap : static_cast<uint32_t>(tiles));
    cudaError_t pre = cudaPeekAtLastError();
    kimi_comm_v5::ar_f32_fused_kernel<<<grid, 256, 0, stream>>>(
        *mem, local_in, out_f32, num_elems, slot,
        static_cast<const uint8_t*>(l2_prefetch_ptr), l2_prefetch_bytes, 0u);
    check_launch_cuda_err(mem, pre);
}

void kimi_comm_v5_shared_col_reduce_f32(
    const CommV5DevMem* mem,
    const float* local_shared_f32,
    float* owner_out_f32,
    uint32_t rows,
    uint32_t slot,
    cudaStream_t stream)
{
    if (!mem || !mem->ctl) return;
    if (!local_shared_f32 || !owner_out_f32 || rows == 0u || rows > COMM_V5_AUX_SHARED_SLOT_ROWS ||
        (mem->ranks != 5u && mem->ranks != 6u) || slot >= COMM_V5_DECODE_SLOTS) {
        kimi_comm_v5::host_record_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    // Cap at 2 CTAs (4% of 48 GB10 SMs) so overlap behind MoE causes near-zero SM contention
    uint32_t grid = (mem->max_wait_ctas >= 2u || mem->max_wait_ctas == 0u) ? 2u : 1u;
    cudaError_t pre = cudaPeekAtLastError();
    if (mem->ranks == 5u) {
        kimi_comm_v5::shared_col_reduce_f32_kernel<5u><<<grid, 256, 0, stream>>>(
            *mem, local_shared_f32, owner_out_f32, rows, slot);
    } else {
        kimi_comm_v5::shared_col_reduce_f32_kernel<6u><<<grid, 256, 0, stream>>>(
            *mem, local_shared_f32, owner_out_f32, rows, slot);
    }
    check_launch_cuda_err(mem, pre);
}

void kimi_comm_v5_down_router_ag_fused_pf(
    const CommV5DevMem* mem,
    const CommV5DownRouterDesc* desc,
    const comm_v5_bf16_t* local_down_bf16,
    const CommV5RouterCand* local_cands,
    comm_v5_bf16_t* out_down_bf16,
    float* out_router_biased_opt,
    float* out_router_sig_opt,
    float* out_router_gates_opt,
    uint32_t* out_router_ids,
    uint32_t rows,
    uint32_t slot,
    const void* l2_prefetch_ptr,
    uint32_t l2_prefetch_bytes,
    cudaStream_t stream)
{
    if (!mem || !mem->ctl) return;
    uint32_t top_k = 0u;
    if (!desc || !local_cands || !out_down_bf16 || !out_router_ids ||
        rows == 0u || slot >= COMM_V5_DECODE_SLOTS ||
        !kimi_comm_v5::validate_down_router_desc(*desc, mem->ranks, top_k)) {
        kimi_comm_v5::host_record_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    // Host-precompute DownRouterFastMeta (eliminates redundant O(ranks^2) validation & FNV-1a hash on GPU!)
    const uint32_t my_cols   = desc->down_cols[mem->rank];
    const uint32_t my_down_b = (my_cols * 2u + 7u) & ~7u;
    const uint32_t my_row_b  = my_down_b + top_k * uint32_t(sizeof(CommV5RouterCand));
    uint32_t max_row_b       = my_row_b;
    for (uint32_t r = 0u; r < mem->ranks; r++) {
        uint32_t rb = kimi_comm_v5::down_router_row_bytes32(desc->down_cols[r], top_k);
        if (rb > max_row_b) max_row_b = rb;
    }
    if (max_row_b == 0u || max_row_b > COMM_V5_DECODE_SLOT_BYTES ||
        rows > (COMM_V5_DECODE_SLOT_BYTES / max_row_b)) {
        kimi_comm_v5::host_record_err(mem, COMM_V5_ERR_GPU_OVERFLOW);
        return;
    }
    kimi_comm_v5::DownRouterFastMeta meta{};
    meta.layout_tag = kimi_comm_v5::hash_down_router_desc64(*desc, mem->ranks, rows, top_k);
    meta.top_k      = top_k;
    meta.my_cols    = my_cols;
    meta.my_down_b  = my_down_b;
    meta.my_row_b   = my_row_b;
    meta.max_row_b  = max_row_b;

    uint32_t cap = decode_cta_cap(mem);
    // Match rows up to 6 CTAs for balanced 1-wave M=6 bitonic unpack (0 pre-doorbell barrier via CTA-0 staging!)
    uint32_t dr_cap = (cap < 6u) ? 6u : cap;
    if (mem->max_wait_ctas > 0u && dr_cap > mem->max_wait_ctas) dr_cap = mem->max_wait_ctas;
    uint32_t grid = (rows > dr_cap) ? dr_cap : rows;
    constexpr uint32_t mode_flags = kimi_comm_v5::DEC_MODE_BITONIC_ROUTER;
    cudaError_t pre = cudaPeekAtLastError();
    kimi_comm_v5::down_router_ag_fused_kernel<true><<<grid, 256, 0, stream>>>(
        *mem, *desc, meta, local_down_bf16, local_cands, out_down_bf16,
        out_router_biased_opt, out_router_sig_opt, out_router_gates_opt,
        out_router_ids, rows, slot, mode_flags,
        static_cast<const uint8_t*>(l2_prefetch_ptr), l2_prefetch_bytes);
    check_launch_cuda_err(mem, pre);
}

void kimi_comm_v5_down_router_ag_fused(
    const CommV5DevMem* mem,
    const CommV5DownRouterDesc* desc,
    const comm_v5_bf16_t* local_down_bf16,
    const CommV5RouterCand* local_cands,
    comm_v5_bf16_t* out_down_bf16,
    float* out_router_biased_opt,
    float* out_router_sig_opt,
    float* out_router_gates_opt,
    uint32_t* out_router_ids,
    uint32_t rows,
    uint32_t slot,
    cudaStream_t stream)
{
    kimi_comm_v5_down_router_ag_fused_pf(
        mem, desc, local_down_bf16, local_cands, out_down_bf16,
        out_router_biased_opt, out_router_sig_opt, out_router_gates_opt,
        out_router_ids, rows, slot, nullptr, 0u, stream);
}

}  // extern "C"
