// kimi_comm_v5_ext.cu — 0-Spill Kimi Collectives on comm_v5's Exact Parity/Epoch/Slot Protocol
#include "../sched/sched_page.h"
#include <cstdlib>
#include <type_traits>
#include "longctx_collectives.cuh"
#include "../include/kimi_comm_v5_ext.h"
#if KIMI_DSPARK_SHORTLIST_MERGE
#include "dspark_shortlist.cuh"
#endif
#include "../include/kimi_kernels.cuh"
#include "../include/kimi_ptx.cuh"
#include "../comm/comm_ptx_v5.cuh"

namespace kimi {
namespace {

using namespace kimi_comm_v5;

static constexpr uint32_t EXT_SLOT_IDLE    = 0u;
static constexpr uint32_t EXT_SLOT_SENDING = 1u;
static constexpr uint32_t EXT_SLOT_STAGING = 2u;
static constexpr uint32_t EXT_SLOT_WAITING = 3u;

__device__ __forceinline__ uint32_t* ext_ptr_valid(const CommV5DevMem& m, uint32_t s) {
    return m.gpu_ctl ? &m.gpu_ctl->fused_valid[s] : &m.ctl->split_pending_valid[s];
}
__device__ __forceinline__ uint32_t* ext_ptr_bytes(const CommV5DevMem& m, uint32_t s) {
    return m.gpu_ctl ? &m.gpu_ctl->fused_bytes[s] : &m.ctl->split_pending_bytes[s];
}
__device__ __forceinline__ uint64_t* ext_ptr_seq(const CommV5DevMem& m, uint32_t s) {
    return m.gpu_ctl ? &m.gpu_ctl->fused_seq[s] : &m.ctl->split_pending_seq[s];
}
__device__ __forceinline__ uint32_t* ext_ptr_grid(const CommV5DevMem& m, uint32_t s) {
    return m.gpu_ctl ? &m.gpu_ctl->fused_grid[s] : &m.ctl->fused_active_grid[s];
}
__device__ __forceinline__ uint64_t* ext_ptr_mask(const CommV5DevMem& m, uint32_t s) {
    return m.gpu_ctl ? &m.gpu_ctl->fused_follower_mask[s] : &m.ctl->fused_follower_mask[s];
}

__device__ __forceinline__ bool ext_follower_wait_seq(
    const CommV5DevMem& mem, uint32_t slot, uint32_t expected_bytes, uint64_t& out_seq,
    bool allow_staging = false)
{
    __shared__ uint64_t sm_fseq;
    __shared__ uint32_t sm_fok;
    if (threadIdx.x == 0u) {
        uint32_t ok = (slot < COMM_V5_DECODE_SLOTS && blockIdx.x < 64u) ? 1u : 0u;
        if (slot >= COMM_V5_DECODE_SLOTS || blockIdx.x >= 64u) set_gpu_err(mem, COMM_V5_ERR_INVALID_ARG);
        uint64_t sq = 0ull;
        if (ok != 0u) {
            const uint64_t t0   = (mem.timeout_ns != 0ull) ? globaltimer_ns() : 0ull;
            uint32_t spin       = 0u;
            const bool use_gpu  = (mem.gpu_ctl != nullptr);
            uint32_t* valid_p   = ext_ptr_valid(mem, slot);
            sleep_ns(128u);
            for (;;) {
                uint32_t st = use_gpu ? ld_relaxed_gpu_u32(valid_p) : ld_vol_global_u32(valid_p);
                if (st == EXT_SLOT_WAITING || (allow_staging && st == EXT_SLOT_STAGING)) {
                    st = ld_acq_gpu_u32(valid_p);
                    if (st == EXT_SLOT_WAITING || (allow_staging && st == EXT_SLOT_STAGING)) {
                        uint32_t g_act = *ext_ptr_grid(mem, slot);
                        uint32_t b_a   = *ext_ptr_bytes(mem, slot);
                        sq             = *ext_ptr_seq(mem, slot);
                        if (g_act != gridDim.x || b_a != expected_bytes) {
                            set_gpu_err(mem, COMM_V5_ERR_INVALID_ARG);
                            ok = 0u;
                            break;
                        }
                        unsigned long long bit  = 1ull << blockIdx.x;
                        unsigned long long prev = atomicOr(
                            reinterpret_cast<unsigned long long*>(ext_ptr_mask(mem, slot)), bit);
                        uint32_t st_chk = ld_relaxed_gpu_u32(valid_p);
                        if ((prev & bit) != 0ull ||
                            !(st_chk == EXT_SLOT_WAITING || (allow_staging && st_chk == EXT_SLOT_STAGING))) {
                            set_gpu_err(mem, COMM_V5_ERR_INVALID_ARG);
                            ok = 0u;
                            break;
                        }
                        break;
                    }
                }
                if ((spin & 31u) == 31u && check_fault_fast(mem)) { ok = 0u; break; }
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

__device__ __forceinline__ bool ext_stage_barrier(
    const CommV5DevMem& mem, uint32_t gslot, uint32_t tid)
{
    __shared__ uint32_t sm_go;
    if (gridDim.x <= 1u) {
        if (tid == 0u) sm_go = check_fault_fast(mem) ? 0u : 1u;
        __syncthreads();
        return sm_go != 0u;
    }
    __syncthreads();
    uint32_t* cnt_p = mem.gpu_ctl ? &mem.gpu_ctl->copy_done_cnt[gslot] : &mem.ctl->cta_done_cnt[gslot];
    if (tid == 0u) {
        if (blockIdx.x == 0u) {
            const uint64_t t0  = (mem.timeout_ns != 0ull) ? globaltimer_ns() : 0ull;
            uint32_t spin      = 0u;
            uint32_t ok        = 1u;
            const bool use_gpu = (mem.gpu_ctl != nullptr);
            for (;;) {
                if (spin != 0u && (spin & 63u) == 0u && check_fault_fast(mem)) { ok = 0u; break; }
                uint32_t c = use_gpu ? ld_acq_gpu_u32(cnt_p) : ld_vol_global_u32(cnt_p);
                if (c >= (gridDim.x - 1u)) {
                    if (!use_gpu) (void)ld_acq_gpu_u32(cnt_p);
                    *cnt_p = 0u;
                    break;
                }
                if (++spin >= (use_gpu ? 256u : 2048u)) {
                    if (mem.timeout_ns != 0ull && (globaltimer_ns() - t0) > mem.timeout_ns) {
                        set_gpu_err(mem, COMM_V5_ERR_GPU_TIMEOUT);
                        ok = 0u;
                        break;
                    }
                    sleep_ns(32u);
                }
            }
            sm_go = ok;
        } else {
            atomic_add_gpu_u32(cnt_p, 1u);
            sm_go = check_fault_fast(mem) ? 0u : 1u;
        }
    }
    __syncthreads();
    return sm_go != 0u;
}

__device__ __forceinline__ void ext_end_slot_multi(
    const CommV5DevMem& mem, uint32_t slot, uint64_t seq, uint32_t tid)
{
    __syncthreads();
    if (tid == 0u) {
        const uint32_t gslot = decode_gslot(slot, seq);
        uint32_t arrived = (gridDim.x == 1u) ? 0u : atomic_add_gpu_u32(ptr_cta_done_cnt(mem, gslot), 1u);
        if (arrived + 1u == gridDim.x) {
            *ptr_cta_enter_cnt(mem, gslot) = 0u;
            if (gridDim.x > 1u) *ptr_cta_done_cnt(mem, gslot) = 0u;
            st_rel_gpu_u32(ext_ptr_valid(mem, slot), EXT_SLOT_IDLE);
        }
    }
}

__device__ __forceinline__ const uint8_t* ext_recv_ptr(
    const CommV5DevMem& mem, uint32_t slot, uint32_t parity, uint32_t peer)
{
    const uint64_t bank = uint64_t(slot) * COMM_V5_DECODE_PARITIES + parity;
    return mem.decode_recv + (bank * COMM_V5_MAX_RANKS + peer) * COMM_V5_DECODE_SLOT_BYTES;
}

__device__ __forceinline__ uint64_t ext_layout_tag(uint32_t kind, uint32_t bytes) {
    return (0xE500ull << 48u) | (uint64_t(kind) << 32u) | uint64_t(bytes);
}

// Acquire decode slot credit + next seq + work ring index (parity-buffered send bank)
__device__ __forceinline__ bool ext_begin_slot(
    const CommV5DevMem& mem, uint32_t slot, uint32_t tid,
    uint64_t& sm_ring_idx, uint64_t& sm_seq, uint32_t& sm_ok)
{
    if (mem.credit_fast != 0u) {
        if (tid < 32u) {
            uint64_t ridx = 0ull, rseq = 0ull;
            bool ok = begin_decode_credit_warp0(
                mem, slot, ext_ptr_valid(mem, slot), EXT_SLOT_IDLE, EXT_SLOT_SENDING, ridx, rseq);
            if (tid == 0u) {
                sm_ok       = ok ? 1u : 0u;
                sm_ring_idx = ridx;
                sm_seq      = rseq;
            }
        }
    } else if (tid == 0u) {
        if (check_fault_fast(mem) || slot >= COMM_V5_DECODE_SLOTS) {
            sm_ok = 0u;
        } else if (atomic_cas_gpu_u32(ext_ptr_valid(mem, slot), EXT_SLOT_IDLE, EXT_SLOT_SENDING) != EXT_SLOT_IDLE) {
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
    return sm_ok != 0u;
}

// Post COMM_V5_OP_ALLREDUCE work item & wait for all peers (single CTA, with timeout/epoch check!)
__device__ __forceinline__ bool ext_post_and_wait(
    const CommV5DevMem& mem, uint32_t slot, uint32_t bytes, uint64_t tag,
    uint64_t ring_idx, uint64_t seq, uint32_t tid)
{
    const uint32_t gslot    = decode_gslot(slot, seq);
    const uint32_t ar_rails = active_rails_for(mem, bytes);
    if (tid == 0u) {
        CommV5WorkItem* wi = &mem.ctl->ring[ring_idx % COMM_V5_RING_CAP];
        if (mem.credit_fast != 0u) {
            wi->epoch      = mem.epoch;
            wi->seq        = seq;
            wi->layout_tag = tag;
            wi->op         = COMM_V5_OP_ALLREDUCE;
            wi->slot       = slot;
            wi->bytes      = bytes;
            wi->flags      = COMM_V5_WFLAG_DEC_PARITY_SEND;
            wi->aux0       = bytes;
            wi->aux1       = 1u;
            *ptr_slot_last_seq(mem, gslot) = seq;
            *ptr_slot_has_sent(mem, gslot) = slot_sent_flag_for_rails(ar_rails);
            fence_sys();
            st_rel_sys_u64(&wi->tag, ring_idx);
        } else {
            fence_sys();
            wi->epoch      = mem.epoch;
            wi->seq        = seq;
            wi->layout_tag = tag;
            wi->op         = COMM_V5_OP_ALLREDUCE;
            wi->slot       = slot;
            wi->bytes      = bytes;
            wi->flags      = COMM_V5_WFLAG_DEC_PARITY_SEND;
            wi->aux0       = bytes;
            wi->aux1       = 1u;
            *ptr_slot_last_seq(mem, gslot)      = seq;
            *ptr_slot_has_sent(mem, gslot)      = 1u;
            mem.ctl->decode_last_send_seq[slot] = seq;
            mem.ctl->decode_has_sent[slot]      = 1u;
            st_rel_sys_u64(&wi->tag, ring_idx);
        }
    }
    __syncthreads();
    bool ok = multi_cta_wait_peers(mem, gslot, seq, tag, ar_rails, nullptr, 0u);
    __syncthreads();
    return ok;
}

__device__ __forceinline__ void ext_end_slot(const CommV5DevMem& mem, uint32_t slot, uint64_t seq, uint32_t tid) {
    __syncthreads();
    if (tid == 0u) {
        const uint32_t gslot = decode_gslot(slot, seq);
        *ptr_cta_enter_cnt(mem, gslot) = 0u;
        st_rel_gpu_u32(ext_ptr_valid(mem, slot), EXT_SLOT_IDLE);
    }
}

// ============================================================================
// 1. Multi-CTA output-row up_proj AllGather + fused (prefix + up + shared_f32) residual.
//    Each rank uses the widest shard as its wire stride. A wide TP5 call uses two slots in sequence.
//    With owner_fuse_mode=1 (Breakthrough A): owner computes exact BF16(prefix + up + shared_owned)
//    BEFORE AllGather so all ranks just uint4-copy reduced BF16 into dst_prefix!
// ============================================================================
static constexpr uint32_t EXT_UP_TP5_COLS = shards::routed_up_rows(5u, 0u).count;
static constexpr uint32_t EXT_UP_TP6_COLS = shards::routed_up_rows(6u, 0u).count;
static constexpr uint32_t EXT_UP_MAX_ROWS = 256u;
static constexpr uint32_t EXT_UP_TP5_SLOT_ROWS = COMM_V5_DECODE_SLOT_BYTES / (EXT_UP_TP5_COLS * 2u);

__device__ __forceinline__ uint32_t fuse_up_pair(uint32_t pb, uint32_t ub, float s0, float s1) {
    __nv_bfloat162 p2, u2;
    memcpy(&p2, &pb, sizeof(p2));
    memcpy(&u2, &ub, sizeof(u2));
    float y0 = __bfloat162float(p2.x) + __bfloat162float(u2.x) + s0;
    float y1 = __bfloat162float(p2.y) + __bfloat162float(u2.y) + s1;
    return f32x2_to_bf16x2_bits(y0, y1);
}


template <bool TP5>
__global__ __launch_bounds__(256, 2)
void kimi_comm_v5_up_ag_residual_kernel(
    CommV5DevMem mem,
    const __nv_bfloat16* __restrict__ local_up,
    uint32_t up_count,
    const float* __restrict__ ms_full_f32,
    __nv_bfloat16* __restrict__ dst_prefix,
    const KimiStepState* __restrict__ d_state,
    uint32_t explicit_m,
    uint32_t row_first,
    uint32_t slot,
    uint32_t owner_fuse_mode,
    const uint8_t* __restrict__ prefetch_ptr,
    uint32_t prefetch_bytes)
{
    const uint32_t rows = d_state ? d_state->active_rows : explicit_m;
    if (rows <= row_first) return;
    const uint32_t tid = threadIdx.x;
    constexpr uint32_t geometry_world = TP5 ? 5u : 6u;
    constexpr uint32_t row_bytes = (TP5 ? EXT_UP_TP5_COLS : EXT_UP_TP6_COLS) * 2u;
    const uint32_t M = TP5 ? min(rows - row_first, EXT_UP_TP5_SLOT_ROWS) : rows;
    const uint32_t bytes = M * row_bytes;
    if (rows > EXT_UP_MAX_ROWS || bytes > COMM_V5_DECODE_SLOT_BYTES ||
        (TP5 ? (up_count != shards::routed_up_rows(5u, mem.rank).count ||
                (rows > EXT_UP_TP5_SLOT_ROWS && rows > explicit_m)) : up_count > EXT_UP_TP6_COLS)) {
        if (blockIdx.x == 0u && tid == 0u) set_gpu_err(mem, COMM_V5_ERR_GPU_OVERFLOW);
        return;
    }

    const bool pure_gather      = owner_fuse_mode == 3u;
    const bool owner_fuse_dense = owner_fuse_mode == 2u;
    const bool owner_fuse       = owner_fuse_mode == 1u || owner_fuse_dense;
    if constexpr (TP5) {
        local_up += uint64_t(row_first) * up_count;
        dst_prefix += uint64_t(row_first) * KIMI_HIDDEN;
        if (ms_full_f32) {
            ms_full_f32 += uint64_t(row_first) * (owner_fuse_dense ? up_count : KIMI_MOE_SHARED_COLS);
        }
    }
    const uint64_t tag          = ext_layout_tag(pure_gather ? 12u : (owner_fuse ? 11u : 1u), bytes);
    const bool single_stage     = (bytes <= 32768u);
    uint64_t wait_seq           = 0ull;
    uint64_t tr_enter           = 0ull;
    uint64_t tr_credit          = 0ull;
    uint64_t tr_doorbell        = 0ull;
    uint64_t tr_first_rx        = 0ull;
    uint64_t tr_last_rx         = 0ull;
    __shared__ uint64_t sm_idx, sm_seq;
    __shared__ uint32_t sm_ok;

    if (blockIdx.x == 0u) {
        if (__builtin_expect(mem.trace_enabled != 0u && tid == 0u, 0)) tr_enter = globaltimer_ns();
        if (!ext_begin_slot(mem, slot, tid, sm_idx, sm_seq, sm_ok)) return;
        if (__builtin_expect(mem.trace_enabled != 0u && tid == 0u, 0)) tr_credit = globaltimer_ns();
        if (tid == 0u && !single_stage && gridDim.x > 1u) {
            *ext_ptr_mask(mem, slot)  = 0ull;
            *ext_ptr_grid(mem, slot)  = gridDim.x;
            *ext_ptr_bytes(mem, slot) = bytes;
            *ext_ptr_seq(mem, slot)   = sm_seq;
            st_rel_gpu_u32(ext_ptr_valid(mem, slot), EXT_SLOT_STAGING);
        }
        __syncthreads();
        wait_seq = sm_seq;
    } else {
        if (!ext_follower_wait_seq(mem, slot, bytes, wait_seq, !single_stage)) return;
    }

    const uint32_t gslot  = decode_gslot(slot, wait_seq);
    const uint32_t gid    = blockIdx.x * 256u + tid;
    const uint32_t stride = gridDim.x * 256u;
    uint8_t* send_dst     = decode_send_ptr(mem, slot, wait_seq);

    const uint32_t st_gid    = single_stage ? tid : gid;
    const uint32_t st_stride = single_stage ? 256u : stride;
    if (!single_stage || blockIdx.x == 0u) {
        if (owner_fuse) {
            const uint32_t my_uoff = shards::routed_up_rows(geometry_world, mem.rank).first;
            const bool fuse_vec8   = (mem.credit_fast != 0u) &&
                ((up_count & 7u) == 0u) &&
                (((reinterpret_cast<uintptr_t>(dst_prefix) |
                   reinterpret_cast<uintptr_t>(local_up)   |
                   reinterpret_cast<uintptr_t>(ms_full_f32)|
                   reinterpret_cast<uintptr_t>(send_dst)) & 15u) == 0u);
            if (fuse_vec8) {
                const uint32_t u_v4   = up_count >> 3u;
                const uint32_t tot_v4 = M * u_v4;
                {
                    for (uint32_t i = st_gid; i < tot_v4; i += st_stride) {
                        uint32_t r  = i / u_v4;
                        uint32_t c  = (i - r * u_v4) * 8u;
                        uint32_t gc = my_uoff + c;
                        uint4 pv = *reinterpret_cast<const uint4*>(dst_prefix + uint64_t(r) * KIMI_HIDDEN + gc);
                        uint4 uv = *reinterpret_cast<const uint4*>(local_up + uint64_t(r) * up_count + c);
                        const float4* sp4 = reinterpret_cast<const float4*>(
                            owner_fuse_dense
                                ? (ms_full_f32 + uint64_t(r) * up_count + c)
                                : (ms_full_f32 + uint64_t(r) * KIMI_MOE_SHARED_COLS + KIMI_ROUTED_HIDDEN + gc));
                        float4 s01 = sp4[0];
                        float4 s23 = sp4[1];
                        uint4 out4;
                        out4.x = fuse_up_pair(pv.x, uv.x, s01.x, s01.y);
                        out4.y = fuse_up_pair(pv.y, uv.y, s01.z, s01.w);
                        out4.z = fuse_up_pair(pv.z, uv.z, s23.x, s23.y);
                        out4.w = fuse_up_pair(pv.w, uv.w, s23.z, s23.w);
                        *reinterpret_cast<uint4*>(send_dst + uint64_t(r) * row_bytes + uint64_t(c) * 2u) = out4;
                    }
                }
            } else {
                const uint32_t u_pairs   = up_count >> 1u;
                const uint32_t tot_pairs = M * u_pairs;
                for (uint32_t i = st_gid; i < tot_pairs; i += st_stride) {
                    uint32_t r  = i / u_pairs;
                    uint32_t c  = (i - r * u_pairs) * 2u;
                    uint32_t gc = my_uoff + c;
                    __nv_bfloat162 p2 = *reinterpret_cast<const __nv_bfloat162*>(dst_prefix + uint64_t(r) * KIMI_HIDDEN + gc);
                    __nv_bfloat162 u2 = *reinterpret_cast<const __nv_bfloat162*>(local_up + uint64_t(r) * up_count + c);
                    const float* s_ptr = owner_fuse_dense
                        ? (ms_full_f32 + uint64_t(r) * up_count + c)
                        : (ms_full_f32 + uint64_t(r) * KIMI_MOE_SHARED_COLS + KIMI_ROUTED_HIDDEN + gc);
                    float2 s2 = *reinterpret_cast<const float2*>(s_ptr);
                    float y0 = __bfloat162float(p2.x) + __bfloat162float(u2.x) + s2.x;
                    float y1 = __bfloat162float(p2.y) + __bfloat162float(u2.y) + s2.y;
                    *reinterpret_cast<uint32_t*>(send_dst + uint64_t(r) * row_bytes + uint64_t(c) * 2u) =
                        f32x2_to_bf16x2_bits(y0, y1);
                }
                if ((up_count & 1u) != 0u) {
                    const uint32_t c = up_count - 1u;
                    for (uint32_t r = st_gid; r < M; r += st_stride) {
                        uint32_t gc = my_uoff + c;
                        const float s_val = owner_fuse_dense
                            ? ms_full_f32[uint64_t(r) * up_count + c]
                            : ms_full_f32[uint64_t(r) * KIMI_MOE_SHARED_COLS + KIMI_ROUTED_HIDDEN + gc];
                        float y = __bfloat162float(dst_prefix[uint64_t(r) * KIMI_HIDDEN + gc]) +
                                  __bfloat162float(local_up[uint64_t(r) * up_count + c]) +
                                  s_val;
                        reinterpret_cast<__nv_bfloat16*>(send_dst + uint64_t(r) * row_bytes)[c] =
                            __float2bfloat16_rn(y);
                    }
                }
            }
        } else {
            const bool up_aligned16 =
                (((reinterpret_cast<uintptr_t>(local_up) & 15u) == 0u) && ((up_count & 7u) == 0u));
            if (up_aligned16) {
                const uint32_t u_v4   = up_count >> 3u;
                const uint32_t tot_v4 = M * u_v4;
                for (uint32_t i = st_gid; i < tot_v4; i += st_stride) {
                    uint32_t r  = i / u_v4;
                    uint32_t c4 = i - r * u_v4;
                    reinterpret_cast<uint4*>(send_dst + uint64_t(r) * row_bytes)[c4] =
                        reinterpret_cast<const uint4*>(local_up + uint64_t(r) * up_count)[c4];
                }
            } else {
                const uint32_t tot = M * up_count;
                for (uint32_t i = st_gid; i < tot; i += st_stride) {
                    uint32_t r = i / up_count;
                    uint32_t c = i - r * up_count;
                    reinterpret_cast<__nv_bfloat16*>(send_dst + uint64_t(r) * row_bytes)[c] =
                        local_up[uint64_t(r) * up_count + c];
                }
            }
        }
        if (single_stage) __syncthreads();
    }

    if (!single_stage) {
        if (!ext_stage_barrier(mem, gslot, tid)) return;
    }

    const uint32_t ar_rails = active_rails_for(mem, bytes);
    if (blockIdx.x == 0u) {
        if (tid == 0u) {
            CommV5WorkItem* wi = &mem.ctl->ring[sm_idx % COMM_V5_RING_CAP];
            if (mem.credit_fast != 0u) {
                wi->epoch      = mem.epoch;
                wi->seq        = wait_seq;
                wi->layout_tag = tag;
                wi->op         = COMM_V5_OP_ALLREDUCE;
                wi->slot       = slot;
                wi->bytes      = bytes;
                wi->flags      = COMM_V5_WFLAG_DEC_PARITY_SEND;
                wi->aux0       = bytes;
                wi->aux1       = 1u;
                *ptr_slot_last_seq(mem, gslot) = wait_seq;
                *ptr_slot_has_sent(mem, gslot) = slot_sent_flag_for_rails(ar_rails);
                if (single_stage || gridDim.x == 1u) {
                    *ext_ptr_mask(mem, slot)  = 0ull;
                    *ext_ptr_grid(mem, slot)  = gridDim.x;
                    *ext_ptr_bytes(mem, slot) = bytes;
                    *ext_ptr_seq(mem, slot)   = wait_seq;
                }
                fence_sys();
                if (__builtin_expect(mem.trace_enabled != 0u, 0)) tr_doorbell = globaltimer_ns();
                st_rel_sys_u64(&wi->tag, sm_idx);
                st_rel_gpu_u32(ext_ptr_valid(mem, slot), EXT_SLOT_WAITING);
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
                wi->aux1       = 1u;
                *ptr_slot_last_seq(mem, gslot)      = wait_seq;
                *ptr_slot_has_sent(mem, gslot)      = 1u;
                mem.ctl->decode_last_send_seq[slot] = wait_seq;
                mem.ctl->decode_has_sent[slot]      = 1u;
                if (single_stage || gridDim.x == 1u) {
                    *ext_ptr_mask(mem, slot)  = 0ull;
                    *ext_ptr_grid(mem, slot)  = gridDim.x;
                    *ext_ptr_bytes(mem, slot) = bytes;
                    *ext_ptr_seq(mem, slot)   = wait_seq;
                }
                if (__builtin_expect(mem.trace_enabled != 0u, 0)) tr_doorbell = globaltimer_ns();
                st_rel_gpu_u32(ext_ptr_valid(mem, slot), EXT_SLOT_WAITING);
                st_rel_sys_u64(&wi->tag, sm_idx);
            }
        }
        __syncthreads();
    }

    if (!multi_cta_wait_peers(mem, gslot, wait_seq, tag, ar_rails, prefetch_ptr, prefetch_bytes,
                              &tr_first_rx, &tr_last_rx)) {
        return;
    }

    const uint32_t parity = static_cast<uint32_t>(wait_seq & 1ull);
    if (owner_fuse || pure_gather) {
        const bool dst_aligned16 = ((reinterpret_cast<uintptr_t>(dst_prefix) & 15u) == 0u);
        __shared__ const uint4* sm_src4[COMM_V5_MAX_RANKS];
        if (dst_aligned16) {
            if (tid < mem.ranks) {
                sm_src4[tid] = reinterpret_cast<const uint4*>(
                    (tid == mem.rank) ? send_dst : ext_recv_ptr(mem, slot, parity, tid));
            }
            __syncthreads();
            const uint32_t tot_v4 = M * (KIMI_HIDDEN >> 3u); // 7168 / 8 = 896
            uint4* dst4 = reinterpret_cast<uint4*>(dst_prefix);
            for (uint32_t i4 = gid; i4 < tot_v4; i4 += stride) {
                uint32_t r  = i4 / 896u;
                uint32_t c4 = i4 - r * 896u;
                uint32_t rk, lc4;
                if constexpr (TP5) {
                    constexpr uint32_t vectors_per_shard = EXT_UP_TP5_COLS / 8u;
                    rk = c4 / vectors_per_shard;
                    lc4 = c4 - rk * vectors_per_shard;
                } else if (c4 < 304u) {
                    rk  = (c4 >= 152u) ? 1u : 0u;
                    lc4 = c4 - rk * 152u;
                } else {
                    uint32_t shi = c4 - 304u;
                    uint32_t rhi = shi / 148u;
                    rk  = 2u + rhi;
                    lc4 = shi - rhi * 148u;
                }
                dst4[i4] = sm_src4[rk][uint64_t(r) * (row_bytes >> 4u) + lc4];
            }
        } else {
            for (uint32_t rk = 0u; rk < mem.ranks; rk++) {
                const auto shard = shards::routed_up_rows(geometry_world, rk);
                const uint32_t u_off = shard.first;
                const uint32_t u_cnt = shard.count;
                const uint8_t* base_rk = (rk == mem.rank) ? send_dst : ext_recv_ptr(mem, slot, parity, rk);
                const uint32_t tot = M * u_cnt;
                for (uint32_t i = gid; i < tot; i += stride) {
                    uint32_t r = i / u_cnt;
                    uint32_t c = i - r * u_cnt;
                    dst_prefix[uint64_t(r) * KIMI_HIDDEN + u_off + c] =
                        reinterpret_cast<const __nv_bfloat16*>(base_rk + uint64_t(r) * row_bytes)[c];
                }
            }
        }
    } else {
        for (uint32_t r = blockIdx.x; r < M; r += gridDim.x) {
            __nv_bfloat16* p_row = dst_prefix + uint64_t(r) * KIMI_HIDDEN;
            const float*   s_row = ms_full_f32
                ? (ms_full_f32 + uint64_t(r) * KIMI_MOE_SHARED_COLS + KIMI_ROUTED_HIDDEN) : nullptr;
            for (uint32_t rk = 0u; rk < mem.ranks; rk++) {
                const auto shard = shards::routed_up_rows(geometry_world, rk);
                const uint32_t u_off = shard.first;
                const uint32_t u_cnt = shard.count;
                const uint8_t* base_rk = (rk == mem.rank) ? send_dst : ext_recv_ptr(mem, slot, parity, rk);
                const __nv_bfloat16* u_src = reinterpret_cast<const __nv_bfloat16*>(base_rk + uint64_t(r) * row_bytes);
                for (uint32_t c = tid * 2u; c < u_cnt; c += 512u) {
                    uint32_t gc = u_off + c;
                    __nv_bfloat162 p2 = *reinterpret_cast<const __nv_bfloat162*>(p_row + gc);
                    __nv_bfloat162 u2 = *reinterpret_cast<const __nv_bfloat162*>(u_src + c);
                    float2 s2 = s_row ? *reinterpret_cast<const float2*>(s_row + gc) : make_float2(0.0f, 0.0f);
                    float y0 = __bfloat162float(p2.x) + __bfloat162float(u2.x) + s2.x;
                    float y1 = __bfloat162float(p2.y) + __bfloat162float(u2.y) + s2.y;
                    *reinterpret_cast<uint32_t*>(p_row + gc) = f32x2_to_bf16x2_bits(y0, y1);
                }
            }
        }
    }
    if (__builtin_expect(mem.trace_enabled != 0u && blockIdx.x == 0u && tid == 0u, 0)) {
        if (CommV5TraceRec* tr = trace_rec_ptr(mem, sm_idx)) {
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
    ext_end_slot_multi(mem, slot, wait_seq, tid);
}

// ============================================================================
// 2. Distributed Uneven Vocab Argmax AllGather (8 B/row: {val, id})
// ============================================================================
struct ArgmaxPair { float val; uint32_t id; };
struct ArgmaxPairF64Wire { double score; uint32_t id; uint32_t _pad; };

__global__ __launch_bounds__(256, 2)
void kimi_comm_v5_argmax_f64_ag_kernel(
    CommV5DevMem mem,
    const ArgmaxPairF64Wire* __restrict__ local_pairs,
    const KimiStepState* __restrict__ d_state,
    uint32_t explicit_m,
    uint32_t* __restrict__ out_global_id,
    uint32_t slot)
{
    uint32_t M = d_state ? d_state->active_rows : explicit_m;
    if (M == 0u) return;
    uint32_t tid = threadIdx.x;
    if (M > KIMI_MAX_DECODE_M) {
        if (blockIdx.x == 0u && tid == 0u) set_gpu_err(mem, COMM_V5_ERR_GPU_OVERFLOW);
        return;
    }
    uint32_t bytes = M * uint32_t(sizeof(ArgmaxPairF64Wire));

    __shared__ uint64_t sm_idx, sm_seq;
    __shared__ uint32_t sm_ok;
    if (!ext_begin_slot(mem, slot, tid, sm_idx, sm_seq, sm_ok)) return;

    uint8_t* send_dst = decode_send_ptr(mem, slot, sm_seq);
    if (tid < M) {
        reinterpret_cast<ArgmaxPairF64Wire*>(send_dst)[tid] = local_pairs[tid];
    }
    __syncthreads();

    uint64_t tag = ext_layout_tag(4u, bytes);
    if (!ext_post_and_wait(mem, slot, bytes, tag, sm_idx, sm_seq, tid)) {
        ext_end_slot(mem, slot, sm_seq, tid);
        return;
    }

    uint32_t parity = static_cast<uint32_t>(sm_seq & 1ull);
    if (tid < M) {
        double best_v = -1e300;
        uint32_t best_id = 0xFFFFFFFFu;
        for (uint32_t rk = 0u; rk < mem.ranks; rk++) {
            const uint8_t* base_rk = (rk == mem.rank) ? send_dst : ext_recv_ptr(mem, slot, parity, rk);
            ArgmaxPairF64Wire p = reinterpret_cast<const ArgmaxPairF64Wire*>(base_rk)[tid];
            bool p_ok = (p.score == p.score) && (p.id != 0xFFFFFFFFu);
            if (p_ok && (best_id == 0xFFFFFFFFu || p.score > best_v || (p.score == best_v && p.id < best_id))) {
                best_v = p.score;
                best_id = p.id;
            }
        }
        out_global_id[tid] = (best_id == 0xFFFFFFFFu) ? 0u : best_id;
    }
    ext_end_slot(mem, slot, sm_seq, tid);
}

__global__ __launch_bounds__(256, 2)
void kimi_comm_v5_argmax_ag_kernel(
    CommV5DevMem mem,
    const float* __restrict__ local_val,
    const uint32_t* __restrict__ local_id,
    const KimiStepState* __restrict__ d_state,
    uint32_t explicit_m,
    uint32_t* __restrict__ out_global_id,
    uint32_t slot)
{
    uint32_t M = d_state ? d_state->active_rows : explicit_m;
    if (M == 0u) return;
    uint32_t tid = threadIdx.x;
    if (M > KIMI_MAX_DECODE_M) {
        if (blockIdx.x == 0u && tid == 0u) set_gpu_err(mem, COMM_V5_ERR_GPU_OVERFLOW);
        return;
    }
    uint32_t bytes = M * uint32_t(sizeof(ArgmaxPair));

    __shared__ uint64_t sm_idx, sm_seq;
    __shared__ uint32_t sm_ok;
    if (!ext_begin_slot(mem, slot, tid, sm_idx, sm_seq, sm_ok)) return;

    uint8_t* send_dst = decode_send_ptr(mem, slot, sm_seq);
    if (tid < M) {
        ArgmaxPair* dst = reinterpret_cast<ArgmaxPair*>(send_dst);
        dst[tid].val = local_val[tid];
        dst[tid].id  = local_id[tid];
    }
    __syncthreads();

    uint64_t tag = ext_layout_tag(2u, bytes);
    if (!ext_post_and_wait(mem, slot, bytes, tag, sm_idx, sm_seq, tid)) {
        ext_end_slot(mem, slot, sm_seq, tid);
        return;
    }

    uint32_t parity = static_cast<uint32_t>(sm_seq & 1ull);
    if (tid < M) {
        float best_v = -1e38f;
        uint32_t best_id = 0xFFFFFFFFu;
        for (uint32_t rk = 0u; rk < mem.ranks; rk++) {
            const uint8_t* base_rk = (rk == mem.rank) ? send_dst : ext_recv_ptr(mem, slot, parity, rk);
            ArgmaxPair p = reinterpret_cast<const ArgmaxPair*>(base_rk)[tid];
            bool p_ok = (p.val == p.val);
            if (p_ok && (p.val > best_v || (p.val == best_v && p.id < best_id))) {
                best_v = p.val;
                best_id = p.id;
            }
        }
        // kimi_vocab_local_argmax_kernel starts every shard at (-1e30, id 0) and a NaN never replaces it, so a row
        // with no logit above -1e30 on any rank (all NaN, say) arrives here as token 0. Every rank merges the same
        // pairs, so all of them fail the step together instead of emitting it.
        if (!(best_v > -1e30f)) set_gpu_err(mem, COMM_V5_ERR_INVALID_ARG);
        out_global_id[tid] = (best_id == 0xFFFFFFFFu) ? 0u : best_id;
    }
    ext_end_slot(mem, slot, sm_seq, tid);
}

// ============================================================================
// 3. TP6 DSpark Top-256 Vocab Shortlist AllGather + Exact Global Top-256 + LSE
// ============================================================================
static constexpr uint32_t EXT_SHORT_K         = 256u;
static constexpr uint32_t EXT_SHORT_ROW_BYTES = 2064u;

__global__ __launch_bounds__(256, 2)
void kimi_comm_v5_shortlist_merge_kernel(
    CommV5DevMem mem,
    uint32_t* __restrict__ short_ids,
    float* __restrict__ short_vals,
    float* __restrict__ short_lse,
    uint32_t M_blk,
#if KIMI_DSPARK_SHORTLIST_MERGE_CHECK
    shortlist::CheckCounters* check,
#endif
    uint32_t slot)
{
    if (M_blk == 0u) return;
    uint32_t tid   = threadIdx.x;
    if (M_blk > KIMI_MAX_DECODE_M) {
        if (blockIdx.x == 0u && tid == 0u) set_gpu_err(mem, COMM_V5_ERR_GPU_OVERFLOW);
        return;
    }
#if !KIMI_DSPARK_SHORTLIST_MERGE
    uint32_t warp  = tid >> 5u;
    uint32_t lane  = tid & 31u;
#endif
    uint32_t bytes = M_blk * EXT_SHORT_ROW_BYTES;
    uint64_t tag   = ext_layout_tag(3u, bytes);
    uint64_t wait_seq = 0ull;

    __shared__ uint64_t sm_idx, sm_seq;
    __shared__ uint32_t sm_ok;

    // Multi-CTA Lever A4: CTA 0 stages all M_blk rows alone (<= 33 KiB, zero staging barrier!)
    // while follower CTAs 1..M_blk-1 wait directly for EXT_SLOT_WAITING and merge rows in parallel!
    if (blockIdx.x == 0u) {
        if (!ext_begin_slot(mem, slot, tid, sm_idx, sm_seq, sm_ok)) return;
        wait_seq = sm_seq;
        uint8_t* send_dst0 = decode_send_ptr(mem, slot, wait_seq);
        for (uint32_t r = 0u; r < M_blk; r++) {
            uint8_t* dst_r = send_dst0 + uint64_t(r) * EXT_SHORT_ROW_BYTES;
            reinterpret_cast<uint32_t*>(dst_r)[tid] = short_ids[uint64_t(r) * EXT_SHORT_K + tid];
            reinterpret_cast<float*>(dst_r + 1024u)[tid] = short_vals[uint64_t(r) * EXT_SHORT_K + tid];
            if (tid == 0u) *reinterpret_cast<float*>(dst_r + 2048u) = short_lse[r];
        }
        __syncthreads();
        if (tid == 0u) {
            const uint32_t gslot0   = decode_gslot(slot, wait_seq);
            const uint32_t ar_r0    = active_rails_for(mem, bytes);
            CommV5WorkItem* wi      = &mem.ctl->ring[sm_idx % COMM_V5_RING_CAP];
            if (mem.credit_fast != 0u) {
                wi->epoch      = mem.epoch;
                wi->seq        = wait_seq;
                wi->layout_tag = tag;
                wi->op         = COMM_V5_OP_ALLREDUCE;
                wi->slot       = slot;
                wi->bytes      = bytes;
                wi->flags      = COMM_V5_WFLAG_DEC_PARITY_SEND;
                wi->aux0       = bytes;
                wi->aux1       = 1u;
                *ptr_slot_last_seq(mem, gslot0) = wait_seq;
                *ptr_slot_has_sent(mem, gslot0) = slot_sent_flag_for_rails(ar_r0);
                *ext_ptr_mask(mem, slot)  = 0ull;
                *ext_ptr_grid(mem, slot)  = gridDim.x;
                *ext_ptr_bytes(mem, slot) = bytes;
                *ext_ptr_seq(mem, slot)   = wait_seq;
                fence_sys();
                st_rel_sys_u64(&wi->tag, sm_idx);
                st_rel_gpu_u32(ext_ptr_valid(mem, slot), EXT_SLOT_WAITING);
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
                wi->aux1       = 1u;
                *ptr_slot_last_seq(mem, gslot0)     = wait_seq;
                *ptr_slot_has_sent(mem, gslot0)     = 1u;
                mem.ctl->decode_last_send_seq[slot] = wait_seq;
                mem.ctl->decode_has_sent[slot]      = 1u;
                *ext_ptr_mask(mem, slot)  = 0ull;
                *ext_ptr_grid(mem, slot)  = gridDim.x;
                *ext_ptr_bytes(mem, slot) = bytes;
                *ext_ptr_seq(mem, slot)   = wait_seq;
                st_rel_gpu_u32(ext_ptr_valid(mem, slot), EXT_SLOT_WAITING);
                st_rel_sys_u64(&wi->tag, sm_idx);
            }
        }
        __syncthreads();
    } else {
        if (!ext_follower_wait_seq(mem, slot, bytes, wait_seq, false)) return;
    }

    const uint32_t gslot    = decode_gslot(slot, wait_seq);
    const uint32_t ar_rails = active_rails_for(mem, bytes);
    if (!multi_cta_wait_peers(mem, gslot, wait_seq, tag, ar_rails, nullptr, 0u)) {
        return;
    }

#if KIMI_DSPARK_SHORTLIST_MERGE
    for (uint32_t r = blockIdx.x; r < M_blk; r += gridDim.x) {
        const shortlist::RankRows rows{mem, slot, wait_seq, r};
        if (tid == 0u) short_lse[r] = shortlist::global_lse<COMM_V5_MAX_RANKS>(rows, mem.ranks);
        const auto winner = shortlist::merge_sorted(rows, mem.ranks);
#if KIMI_DSPARK_SHORTLIST_MERGE_CHECK
        const auto ref = shortlist::winner_search<COMM_V5_MAX_RANKS>(rows, mem.ranks);
        const int bad = __syncthreads_count(winner.id != ref.id ||
                                            __float_as_uint(winner.score) != __float_as_uint(ref.score));
        if (tid == 0) {
            atomicAdd(&check->rows, 1ull);
            atomicAdd(&check->mismatches, static_cast<unsigned long long>(bad));
        }
#endif
        short_ids[uint64_t(r) * EXT_SHORT_K + tid]  = winner.id;
        short_vals[uint64_t(r) * EXT_SHORT_K + tid] = winner.score;
        __syncthreads();
    }
#else
    const uint8_t* send_dst = decode_send_ptr(mem, slot, wait_seq);
    const uint32_t parity   = static_cast<uint32_t>(wait_seq & 1ull);
    __shared__ float    sm_wv[8];
    __shared__ uint32_t sm_wi[8];
    __shared__ uint32_t sm_win_slot;
    __shared__ uint32_t sm_out_ids[256];
    __shared__ float    sm_out_vals[256];

    for (uint32_t r = blockIdx.x; r < M_blk; r += gridDim.x) {
        if (tid == 0u) {
            float max_l = -1e30f;
            float lses[COMM_V5_MAX_RANKS];
            for (uint32_t rk = 0u; rk < mem.ranks; rk++) {
                const uint8_t* base_rk = (rk == mem.rank) ? send_dst : ext_recv_ptr(mem, slot, parity, rk);
                lses[rk] = *reinterpret_cast<const float*>(base_rk + uint64_t(r) * EXT_SHORT_ROW_BYTES + 2048u);
                if (lses[rk] > max_l) max_l = lses[rk];
            }
            float s = 0.0f;
            for (uint32_t rk = 0u; rk < mem.ranks; rk++) s += expf(lses[rk] - max_l);
            short_lse[r] = max_l + logf(s);
        }

        uint32_t my_id[COMM_V5_MAX_RANKS];
        float    my_val[COMM_V5_MAX_RANKS];
        for (uint32_t rk = 0u; rk < COMM_V5_MAX_RANKS; rk++) {
            if (rk < mem.ranks) {
                const uint8_t* base_rk = (rk == mem.rank) ? send_dst : ext_recv_ptr(mem, slot, parity, rk);
                const uint8_t* row_p = base_rk + uint64_t(r) * EXT_SHORT_ROW_BYTES;
                my_id[rk]  = reinterpret_cast<const uint32_t*>(row_p)[tid];
                my_val[rk] = reinterpret_cast<const float*>(row_p + 1024u)[tid];
            } else {
                my_id[rk]  = 0xFFFFFFFFu;
                my_val[rk] = -1e38f;
            }
        }

        for (uint32_t k = 0u; k < EXT_SHORT_K; k++) {
            float bv = my_val[0];
            uint32_t bi = my_id[0];
            uint32_t bslot = tid;
            for (uint32_t rk = 1u; rk < COMM_V5_MAX_RANKS; rk++) {
                if (my_val[rk] > bv || (my_val[rk] == bv && my_id[rk] < bi)) {
                    bv = my_val[rk]; bi = my_id[rk]; bslot = rk * 256u + tid;
                }
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
                uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
                uint32_t os = __shfl_xor_sync(0xFFFFFFFFu, bslot, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bslot = os; }
            }
            if (lane == 0u) { sm_wv[warp] = bv; sm_wi[warp] = (bi & 0xFFFFFu) | ((bslot & 0xFFFu) << 20u); }
            __syncthreads();
            if (warp == 0u) {
                float wv = (lane < 8u) ? sm_wv[lane] : -1e38f;
                uint32_t wp = (lane < 8u) ? sm_wi[lane] : 0xFFFFFu;
                uint32_t wi = wp & 0xFFFFFu;
                uint32_t ws = wp >> 20u;
#pragma unroll
                for (int off = 4; off > 0; off >>= 1) {
                    float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, off);
                    uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, off);
                    uint32_t os = __shfl_xor_sync(0xFFFFFFFFu, ws, off);
                    if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; ws = os; }
                }
                if (lane == 0u) {
                    sm_win_slot    = ws;
                    sm_out_ids[k]  = wi;
                    sm_out_vals[k] = wv;
                }
            }
            __syncthreads();
            uint32_t win_s = sm_win_slot;
            if ((win_s & 255u) == tid) {
                uint32_t rk = win_s >> 8u;
                if (rk < COMM_V5_MAX_RANKS) my_val[rk] = -1e38f;
            }
            __syncthreads();
        }

        short_ids[uint64_t(r) * EXT_SHORT_K + tid]  = sm_out_ids[tid];
        short_vals[uint64_t(r) * EXT_SHORT_K + tid] = sm_out_vals[tid];
        __syncthreads();
    }
#endif
    ext_end_slot_multi(mem, slot, wait_seq, tid);
}

// ============================================================================
// 4. Multi-CTA 6-Way Sharded Split-KV MLA Partial AllGather (32.125 KiB/row!)
//    Wire layout per row: acc[16*512 = 8192 floats = 32768 B] || ml[16*2 = 32 floats = 128 B]
//    M_chunk <= 16 -> <= 526,336 B <= 720,896 B (fits inside 1 decode slot!)
// ============================================================================
static constexpr uint32_t EXT_MLA_ACC_FLOATS = 16u * 512u;   // 8192 floats = 32768 B
static constexpr uint32_t EXT_MLA_ML_FLOATS  = 16u * 2u;     // 32 floats = 128 B
static constexpr uint32_t EXT_MLA_ROW_BYTES  = (EXT_MLA_ACC_FLOATS + EXT_MLA_ML_FLOATS) * 4u;  // 32896 B

__global__ __launch_bounds__(256, 2)
void kimi_comm_v5_mla_partial_ag_kernel(
    CommV5DevMem mem,
    const float* __restrict__ local_acc,     // [M_chunk, 8192]
    const float* __restrict__ local_ml,      // [M_chunk, 32]
    float* __restrict__ out_rank_acc,        // [world, M_total, 8192]
    float* __restrict__ out_rank_ml,         // [world, M_total, 32]
    uint32_t M_chunk,
    uint32_t M_total,
    uint32_t row_off,
    uint32_t slot)
{
    if (M_chunk == 0u) return;
    uint32_t tid   = threadIdx.x;
    uint32_t bytes = M_chunk * EXT_MLA_ROW_BYTES;
    if (M_chunk > 16u || bytes > COMM_V5_DECODE_SLOT_BYTES) {
        if (blockIdx.x == 0u && tid == 0u) set_gpu_err(mem, COMM_V5_ERR_GPU_OVERFLOW);
        return;
    }

    uint64_t tag      = ext_layout_tag(5u, bytes);
    uint64_t wait_seq = 0ull;
    __shared__ uint64_t sm_idx, sm_seq;
    __shared__ uint32_t sm_ok;

    if (blockIdx.x == 0u) {
        if (!ext_begin_slot(mem, slot, tid, sm_idx, sm_seq, sm_ok)) return;
        if (tid == 0u && gridDim.x > 1u) {
            *ext_ptr_mask(mem, slot)  = 0ull;
            *ext_ptr_grid(mem, slot)  = gridDim.x;
            *ext_ptr_bytes(mem, slot) = bytes;
            *ext_ptr_seq(mem, slot)   = sm_seq;
            st_rel_gpu_u32(ext_ptr_valid(mem, slot), EXT_SLOT_STAGING);
        }
        __syncthreads();
        wait_seq = sm_seq;
    } else {
        if (!ext_follower_wait_seq(mem, slot, bytes, wait_seq, true)) return;
    }

    uint8_t* send_dst = decode_send_ptr(mem, slot, wait_seq);
    for (uint32_t r = blockIdx.x; r < M_chunk; r += gridDim.x) {
        float4* dst_acc = reinterpret_cast<float4*>(send_dst + uint64_t(r) * EXT_MLA_ROW_BYTES);
        const float4* src_acc = reinterpret_cast<const float4*>(local_acc + uint64_t(r) * EXT_MLA_ACC_FLOATS);
        for (uint32_t i = tid; i < (EXT_MLA_ACC_FLOATS >> 2u); i += 256u) dst_acc[i] = src_acc[i];
        if (tid < EXT_MLA_ML_FLOATS) {
            float* dst_ml = reinterpret_cast<float*>(send_dst + uint64_t(r) * EXT_MLA_ROW_BYTES + EXT_MLA_ACC_FLOATS * 4u);
            dst_ml[tid] = local_ml[uint64_t(r) * EXT_MLA_ML_FLOATS + tid];
        }
    }

    const uint32_t gslot = decode_gslot(slot, wait_seq);
    if (!ext_stage_barrier(mem, gslot, tid)) return;

    const uint32_t ar_rails = active_rails_for(mem, bytes);
    if (blockIdx.x == 0u) {
        if (tid == 0u) {
            CommV5WorkItem* wi = &mem.ctl->ring[sm_idx % COMM_V5_RING_CAP];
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
                if (gridDim.x == 1u) {
                    *ext_ptr_mask(mem, slot)  = 0ull;
                    *ext_ptr_grid(mem, slot)  = gridDim.x;
                    *ext_ptr_bytes(mem, slot) = bytes;
                    *ext_ptr_seq(mem, slot)   = wait_seq;
                }
                fence_sys();
                st_rel_sys_u64(&wi->tag, sm_idx);
                st_rel_gpu_u32(ext_ptr_valid(mem, slot), EXT_SLOT_WAITING);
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
                if (gridDim.x == 1u) {
                    *ext_ptr_mask(mem, slot)  = 0ull;
                    *ext_ptr_grid(mem, slot)  = gridDim.x;
                    *ext_ptr_bytes(mem, slot) = bytes;
                    *ext_ptr_seq(mem, slot)   = wait_seq;
                }
                st_rel_gpu_u32(ext_ptr_valid(mem, slot), EXT_SLOT_WAITING);
                st_rel_sys_u64(&wi->tag, sm_idx);
            }
        }
        __syncthreads();
    }

    if (!multi_cta_wait_peers(mem, gslot, wait_seq, tag, ar_rails, nullptr, 0u)) {
        return;
    }

    uint32_t parity = static_cast<uint32_t>(wait_seq & 1ull);
    for (uint32_t r = blockIdx.x; r < M_chunk; r += gridDim.x) {
        uint32_t gr = row_off + r;
        for (uint32_t rk = 0u; rk < mem.ranks; rk++) {
            const uint8_t* base_rk = (rk == mem.rank) ? send_dst : ext_recv_ptr(mem, slot, parity, rk);
            const uint8_t* rptr    = base_rk + uint64_t(r) * EXT_MLA_ROW_BYTES;
            const float4* src_acc  = reinterpret_cast<const float4*>(rptr);
            float4* dst_acc        = reinterpret_cast<float4*>(
                out_rank_acc + (uint64_t(rk) * M_total + gr) * EXT_MLA_ACC_FLOATS);
            for (uint32_t i = tid; i < (EXT_MLA_ACC_FLOATS >> 2u); i += 256u) dst_acc[i] = src_acc[i];
            if (tid < EXT_MLA_ML_FLOATS) {
                const float* src_ml = reinterpret_cast<const float*>(rptr + EXT_MLA_ACC_FLOATS * 4u);
                out_rank_ml[(uint64_t(rk) * M_total + gr) * EXT_MLA_ML_FLOATS + tid] = src_ml[tid];
            }
        }
    }
    ext_end_slot_multi(mem, slot, wait_seq, tid);
}

// ============================================================================
// 6. 6-Way Sharded DSA Top-2048 AllGather Kernel (0 spills, <= 384 KiB for M=16!)
//    Layout per row in decode_send/recv: [keep_k float scores | keep_k u32 pos | keep_k u32 slots | u32 cnt | 12B pad]
// ============================================================================
#if KIMI_LONGCTX_CTRL_SLIM
template<bool Compact = false>
#endif
__global__ __launch_bounds__(256, 2)
void kimi_comm_v5_dsa_topk_ag_kernel(
    CommV5DevMem mem,
    const float* __restrict__ local_scores,
    const uint32_t* __restrict__ local_pos,
    const uint32_t* __restrict__ local_slots,
    const uint32_t* __restrict__ local_counts,
    uint32_t M,
    uint32_t keep_k,
    uint32_t send_k,
    float* __restrict__ out_rank_scores,
    uint32_t* __restrict__ out_rank_pos,
    uint32_t* __restrict__ out_rank_slots,
    uint32_t* __restrict__ out_rank_counts,
    uint32_t slot
#if KIMI_LONGCTX_CTRL_SLIM
    , const CtxV6BatchDsaSeqDesc* desc = nullptr
#endif
    )
{
    if (M == 0u || keep_k == 0u) return;
    const uint32_t tid        = threadIdx.x;
    const uint32_t eff_send_k = (send_k == 0u || send_k > keep_k) ? keep_k : send_k;
#if KIMI_LONGCTX_CTRL_SLIM
    static_assert(CTX_V6_STAGED_BIT == 0x80000000u && CTX_V6_INVALID_SLOT == 0xffffffffu);
    constexpr uint32_t key_bytes = Compact ? 8u : 12u;
#else
    constexpr uint32_t key_bytes = 12u;
#endif
    const uint32_t row_bytes  = (eff_send_k * key_bytes + 16u) & ~15u;
    const uint32_t bytes      = M * row_bytes;
    if (bytes > COMM_V5_DECODE_SLOT_BYTES) {
        if (blockIdx.x == 0u && tid == 0u) set_gpu_err(mem, COMM_V5_ERR_GPU_OVERFLOW);
        return;
    }
    const uint64_t tag = ext_layout_tag(key_bytes == 8u ? 18u : 6u, bytes);
    uint64_t wait_seq  = 0ull;
    __shared__ uint64_t sm_idx;
    __shared__ uint64_t sm_seq;
    __shared__ uint32_t sm_ok;

    if (blockIdx.x == 0u) {
        if (!ext_begin_slot(mem, slot, tid, sm_idx, sm_seq, sm_ok)) return;
        if (tid == 0u && gridDim.x > 1u) {
            *ext_ptr_mask(mem, slot)  = 0ull;
            *ext_ptr_grid(mem, slot)  = gridDim.x;
            *ext_ptr_bytes(mem, slot) = bytes;
            *ext_ptr_seq(mem, slot)   = sm_seq;
            st_rel_gpu_u32(ext_ptr_valid(mem, slot), EXT_SLOT_STAGING);
        }
        __syncthreads();
        wait_seq = sm_seq;
    } else {
        if (!ext_follower_wait_seq(mem, slot, bytes, wait_seq, true)) return;
    }

    uint8_t* send_dst = decode_send_ptr(mem, slot, wait_seq);
    for (uint32_t r = blockIdx.x; r < M; r += gridDim.x) {
        uint8_t* rp = send_dst + uint64_t(r) * row_bytes;
        float*    ds = reinterpret_cast<float*>(rp);
        uint32_t* dp = reinterpret_cast<uint32_t*>(rp + uint64_t(eff_send_k) * 4u);
        uint32_t* dl = reinterpret_cast<uint32_t*>(rp + uint64_t(eff_send_k) * (key_bytes - 4u));
        uint32_t  cnt = local_counts[r];
        if (cnt > eff_send_k) cnt = eff_send_k;
        const uint64_t off = uint64_t(r) * keep_k;
        for (uint32_t i = tid; i < eff_send_k; i += 256u) {
            ds[i] = (i < cnt) ? local_scores[off + i] : -1e38f;
#if KIMI_LONGCTX_CTRL_SLIM
            if constexpr (!Compact)
#endif
            {
                dp[i] = (i < cnt) ? local_pos[off + i] : 0xFFFFFFFFu;
            }
            dl[i] = (i < cnt) ? local_slots[off + i]  : 0xFFFFFFFFu;
        }
        if (tid == 0u) {
            *reinterpret_cast<uint32_t*>(rp + uint64_t(eff_send_k) * key_bytes) = cnt;
        }
    }

    const uint32_t gslot = decode_gslot(slot, wait_seq);
    if (!ext_stage_barrier(mem, gslot, tid)) return;

    const uint32_t ar_rails = active_rails_for(mem, bytes);
    if (blockIdx.x == 0u) {
        if (tid == 0u) {
            CommV5WorkItem* wi = &mem.ctl->ring[sm_idx % COMM_V5_RING_CAP];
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
                if (gridDim.x == 1u) {
                    *ext_ptr_mask(mem, slot)  = 0ull;
                    *ext_ptr_grid(mem, slot)  = gridDim.x;
                    *ext_ptr_bytes(mem, slot) = bytes;
                    *ext_ptr_seq(mem, slot)   = wait_seq;
                }
                fence_sys();
                st_rel_sys_u64(&wi->tag, sm_idx);
                st_rel_gpu_u32(ext_ptr_valid(mem, slot), EXT_SLOT_WAITING);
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
                if (gridDim.x == 1u) {
                    *ext_ptr_mask(mem, slot)  = 0ull;
                    *ext_ptr_grid(mem, slot)  = gridDim.x;
                    *ext_ptr_bytes(mem, slot) = bytes;
                    *ext_ptr_seq(mem, slot)   = wait_seq;
                }
                st_rel_gpu_u32(ext_ptr_valid(mem, slot), EXT_SLOT_WAITING);
                st_rel_sys_u64(&wi->tag, sm_idx);
            }
        }
        __syncthreads();
    }

    if (!multi_cta_wait_peers(mem, gslot, wait_seq, tag, ar_rails, nullptr, 0u)) {
        return;
    }

    const uint32_t parity = static_cast<uint32_t>(wait_seq & 1ull);
    for (uint32_t r = blockIdx.x; r < M; r += gridDim.x) {
        for (uint32_t rk = 0u; rk < mem.ranks; rk++) {
            const uint8_t* base_rk = (rk == mem.rank) ? send_dst : ext_recv_ptr(mem, slot, parity, rk);
            const uint8_t* rp      = base_rk + uint64_t(r) * row_bytes;
            const float*    ss = reinterpret_cast<const float*>(rp);
            const uint32_t* sp = reinterpret_cast<const uint32_t*>(rp + uint64_t(eff_send_k) * 4u);
            const uint32_t* sl = reinterpret_cast<const uint32_t*>(rp + uint64_t(eff_send_k) * (key_bytes - 4u));
            const uint32_t  cnt = *reinterpret_cast<const uint32_t*>(rp + uint64_t(eff_send_k) * key_bytes);
            const uint64_t dst_off = (uint64_t(r) * mem.ranks + rk) * keep_k;
            for (uint32_t i = tid; i < eff_send_k; i += 256u) {
                out_rank_scores[dst_off + i] = ss[i];
#if KIMI_LONGCTX_CTRL_SLIM
                if constexpr (Compact) {
                    out_rank_pos[dst_off + i] = longctx::position(
                        sl[i], desc->committed_kv_len, desc->d_node_depths, desc->staged_count);
                } else
#endif
                {
                    out_rank_pos[dst_off + i] = sp[i];
                }
                out_rank_slots[dst_off + i]  = sl[i];
            }
            if (tid == 0u) {
                out_rank_counts[uint64_t(r) * mem.ranks + rk] = cnt;
            }
        }
    }
    ext_end_slot_multi(mem, slot, wait_seq, tid);
}

// ============================================================================
// 7. 6-Way Sharded Zero-Head-Mixing Selected-KV AllGather Kernel (0 spills!)
//    Each key = 576 BF16 = 1,152 B = 72 uint4s (shared across all 96 TP heads!).
//    Chunk <= 512 keys -> <= 589,824 B <= 704 KiB COMM_V5_DECODE_SLOT_BYTES!
// ============================================================================
static constexpr uint32_t EXT_KV_DIM        = 576u;
static constexpr uint32_t EXT_KV_UINT4S     = EXT_KV_DIM / 8u;  // 72 uint4s/key
static constexpr uint32_t EXT_KV_BYTES      = EXT_KV_DIM * 2u;  // 1,152 B/key
static constexpr uint32_t EXT_KV_STAGED_BIT = 0x80000000u;

__global__ __launch_bounds__(256, 2)
void kimi_comm_v5_kv_select_ag_chunk_kernel(
    CommV5DevMem mem,
    const __nv_bfloat16* __restrict__ mla_layer_base,
    uint64_t kv_page_stride_elems,
    uint32_t max_local_pages,
    const uint32_t* __restrict__ global_pages,
    uint32_t num_logical_pages,
    const __nv_bfloat16* __restrict__ stage_mla,
    uint32_t staged_count,
    const uint32_t* __restrict__ row_slots,
    const uint32_t* __restrict__ row_count_dev,
    uint32_t k0,
    uint32_t ck,
    __nv_bfloat16* __restrict__ out_row_kv,
    uint32_t slot)
{
    if (ck == 0u) return;
    const uint32_t tid   = threadIdx.x;
    const uint32_t bytes = ck * EXT_KV_BYTES;
    if (bytes > COMM_V5_DECODE_SLOT_BYTES) {
        if (blockIdx.x == 0u && tid == 0u) set_gpu_err(mem, COMM_V5_ERR_GPU_OVERFLOW);
        return;
    }
    const uint32_t valid_total = row_count_dev ? *row_count_dev : (k0 + ck);
    const uint64_t tag = ext_layout_tag(7u, bytes);
    uint64_t wait_seq  = 0ull;
    __shared__ uint64_t sm_idx;
    __shared__ uint64_t sm_seq;
    __shared__ uint32_t sm_ok;

    if (blockIdx.x == 0u) {
        if (!ext_begin_slot(mem, slot, tid, sm_idx, sm_seq, sm_ok)) return;
        if (tid == 0u && gridDim.x > 1u) {
            *ext_ptr_mask(mem, slot)  = 0ull;
            *ext_ptr_grid(mem, slot)  = gridDim.x;
            *ext_ptr_bytes(mem, slot) = bytes;
            *ext_ptr_seq(mem, slot)   = sm_seq;
            st_rel_gpu_u32(ext_ptr_valid(mem, slot), EXT_SLOT_STAGING);
        }
        __syncthreads();
        wait_seq = sm_seq;
    } else {
        if (!ext_follower_wait_seq(mem, slot, bytes, wait_seq, true)) return;
    }

    uint8_t* send_dst = decode_send_ptr(mem, slot, wait_seq);
    // Pack ONLY keys owned by mem.rank into decode_send[parity bank] (bit-exact uint4 copy across CTAs!)
    for (uint32_t j = blockIdx.x; j < ck; j += gridDim.x) {
        uint32_t k = k0 + j;
        if (k >= valid_total) continue;
        uint32_t sv = row_slots[k];
        if ((sv & EXT_KV_STAGED_BIT) != 0u) continue;
        uint32_t lp  = sv >> 8u;
        uint32_t off = sv & 255u;
        if (lp >= num_logical_pages) continue;
        uint32_t gp = global_pages[lp];
        if (gp == 0xFFFFFFFFu || sched_page_owner(gp, lp, mem.ranks) != mem.rank) continue;
        uint32_t local_p = sched_page_local_index(gp, mem.ranks);
        if (local_p >= max_local_pages) continue;
        if (tid < EXT_KV_UINT4S) {
            const uint4* src = reinterpret_cast<const uint4*>(
                mla_layer_base + uint64_t(local_p) * kv_page_stride_elems + uint64_t(off) * EXT_KV_DIM);
            uint4* dst = reinterpret_cast<uint4*>(send_dst + uint64_t(j) * EXT_KV_BYTES);
            dst[tid] = src[tid];
        }
    }

    const uint32_t gslot = decode_gslot(slot, wait_seq);
    if (!ext_stage_barrier(mem, gslot, tid)) return;

    const uint32_t ar_rails = active_rails_for(mem, bytes);
    if (blockIdx.x == 0u) {
        if (tid == 0u) {
            CommV5WorkItem* wi = &mem.ctl->ring[sm_idx % COMM_V5_RING_CAP];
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
                if (gridDim.x == 1u) {
                    *ext_ptr_mask(mem, slot)  = 0ull;
                    *ext_ptr_grid(mem, slot)  = gridDim.x;
                    *ext_ptr_bytes(mem, slot) = bytes;
                    *ext_ptr_seq(mem, slot)   = wait_seq;
                }
                fence_sys();
                st_rel_sys_u64(&wi->tag, sm_idx);
                st_rel_gpu_u32(ext_ptr_valid(mem, slot), EXT_SLOT_WAITING);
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
                if (gridDim.x == 1u) {
                    *ext_ptr_mask(mem, slot)  = 0ull;
                    *ext_ptr_grid(mem, slot)  = gridDim.x;
                    *ext_ptr_bytes(mem, slot) = bytes;
                    *ext_ptr_seq(mem, slot)   = wait_seq;
                }
                st_rel_gpu_u32(ext_ptr_valid(mem, slot), EXT_SLOT_WAITING);
                st_rel_sys_u64(&wi->tag, sm_idx);
            }
        }
        __syncthreads();
    }

    if (!multi_cta_wait_peers(mem, gslot, wait_seq, tag, ar_rails, nullptr, 0u)) {
        return;
    }

    const uint32_t parity = static_cast<uint32_t>(wait_seq & 1ull);
    for (uint32_t j = blockIdx.x; j < ck; j += gridDim.x) {
        uint32_t k = k0 + j;
        if (k >= valid_total) continue;
        uint32_t sv = row_slots[k];
        if (tid < EXT_KV_UINT4S) {
            uint4* dst = reinterpret_cast<uint4*>(out_row_kv + uint64_t(k) * EXT_KV_DIM);
            if ((sv & EXT_KV_STAGED_BIT) != 0u) {
                uint32_t snode = sv & 0xFu;
                if (stage_mla && snode < staged_count) {
                    const uint4* src = reinterpret_cast<const uint4*>(stage_mla + uint64_t(snode) * EXT_KV_DIM);
                    dst[tid] = src[tid];
                } else {
                    dst[tid] = make_uint4(0u, 0u, 0u, 0u);
                }
            } else {
                uint32_t lp = sv >> 8u;
                if (lp < num_logical_pages) {
                    uint32_t owner = sched_page_owner(global_pages[lp], lp, mem.ranks);
                    const uint8_t* base = (owner == mem.rank) ? send_dst : ext_recv_ptr(mem, slot, parity, owner);
                    const uint4* src = reinterpret_cast<const uint4*>(base + uint64_t(j) * EXT_KV_BYTES);
                    dst[tid] = src[tid];
                } else {
                    dst[tid] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
    }
    ext_end_slot_multi(mem, slot, wait_seq, tid);
}

// ============================================================================
// 8. Opt-in Exact Top-K Logprob Shard AllGather (192 B = 12 uint4s per row!)
//    num_rows <= 16 -> <= 3,072 B/rank -> SINGLE RAIL on COMM_V5_SLOT_AUX!
// ============================================================================
static constexpr uint32_t EXT_LOGPROB_SHARD_U4    = 12u;
static constexpr uint32_t EXT_LOGPROB_SHARD_BYTES = 192u;
static_assert(sizeof(KimiLogprobShard) == EXT_LOGPROB_SHARD_BYTES, "KimiLogprobShard wire stride mismatch");

__global__ __launch_bounds__(256, 2)
void kimi_comm_v5_logprobs_ag_kernel(
    CommV5DevMem mem,
    const uint4* __restrict__ local_shards,
    uint4* __restrict__ out_all_shards,
    uint32_t num_rows,
    uint32_t slot)
{
    if (num_rows == 0u) return;
    const uint32_t tid      = threadIdx.x;
    const uint32_t bytes    = num_rows * EXT_LOGPROB_SHARD_BYTES;
    const uint32_t total_u4 = num_rows * EXT_LOGPROB_SHARD_U4;
    if (num_rows > KIMI_MAX_DECODE_M || bytes > COMM_V5_DECODE_SLOT_BYTES) {
        if (tid == 0u) set_gpu_err(mem, COMM_V5_ERR_GPU_OVERFLOW);
        return;
    }

    __shared__ uint64_t sm_idx, sm_seq;
    __shared__ uint32_t sm_ok;
    if (!ext_begin_slot(mem, slot, tid, sm_idx, sm_seq, sm_ok)) return;

    uint8_t* send_dst = decode_send_ptr(mem, slot, sm_seq);
    uint4* dst_send   = reinterpret_cast<uint4*>(send_dst);
    for (uint32_t i = tid; i < total_u4; i += 256u) {
        dst_send[i] = local_shards[i];
    }
    __syncthreads();

    const uint64_t tag = ext_layout_tag(8u, bytes);
    if (!ext_post_and_wait(mem, slot, bytes, tag, sm_idx, sm_seq, tid)) {
        ext_end_slot(mem, slot, sm_seq, tid);
        return;
    }

    if (out_all_shards) {
        const uint32_t parity = static_cast<uint32_t>(sm_seq & 1ull);
        for (uint32_t rk = 0u; rk < mem.ranks; rk++) {
            const uint8_t* base_rk = (rk == mem.rank) ? send_dst : ext_recv_ptr(mem, slot, parity, rk);
            const uint4* src = reinterpret_cast<const uint4*>(base_rk);
            uint4* dst = out_all_shards + uint64_t(rk) * total_u4;
            for (uint32_t i = tid; i < total_u4; i += 256u) {
                dst[i] = src[i];
            }
        }
    }
    ext_end_slot(mem, slot, sm_seq, tid);
}

}  // namespace

void launch_comm_v5_up_allgather_add_residual_f32_pf(
    const CommV5DevMem& mem, const __nv_bfloat16* local_up_bf16, uint32_t up_count,
    const float* ms_full_f32, __nv_bfloat16* dst_prefix, const KimiStepState* d_state,
    uint32_t explicit_m, uint32_t slot, cudaStream_t stream, int split_shared,
    const void* l2_prefetch_ptr, uint32_t l2_prefetch_bytes)
{
    if (slot >= COMM_V5_DECODE_SLOTS) return;
    uint32_t cap = 4u;
    if (d_state == nullptr && explicit_m > 16u) {
        cap = 16u;
    } else {
        cap = mem.gpu_ctl ? 4u : 8u;
    }
    if (mem.max_wait_ctas > 0u && cap > mem.max_wait_ctas) cap = mem.max_wait_ctas;
    uint32_t grid = (explicit_m == 0u) ? 1u : ((explicit_m > cap) ? cap : explicit_m);
    int split_sh = (split_shared >= 0) ? split_shared : 1;
    const bool tp5 = mem.ranks == 5u;
    const bool sharded = tp5 || mem.ranks == 6u;
    bool pure_gather = (split_shared == 3) && sharded && (mem.loopback_mode == 0u);
    bool dense_owner = (split_shared == 4) && (slot == COMM_V5_SLOT_UP_AG) && sharded &&
                       (mem.loopback_mode == 0u) && (ms_full_f32 != nullptr);
    bool owner_fuse  = !pure_gather && !dense_owner && (slot == COMM_V5_SLOT_UP_AG) && sharded &&
                       (ms_full_f32 != nullptr) && ((mem.loopback_mode == 0u && split_sh != 0) || split_sh == 2);
    uint32_t mode    = pure_gather ? 3u : (dense_owner ? 2u : (owner_fuse ? 1u : 0u));
    const auto* prefetch = static_cast<const uint8_t*>(l2_prefetch_ptr);
    if (tp5) {
        kimi_comm_v5_up_ag_residual_kernel<true><<<grid, 256, 0, stream>>>(
            mem, local_up_bf16, up_count, ms_full_f32, dst_prefix, d_state, explicit_m, 0u, slot, mode,
            prefetch, l2_prefetch_bytes);
        if (explicit_m > EXT_UP_TP5_SLOT_ROWS && explicit_m <= EXT_UP_MAX_ROWS) {
            const uint32_t tail_rows = explicit_m - EXT_UP_TP5_SLOT_ROWS;
            const uint32_t tail_grid = tail_rows < cap ? tail_rows : cap;
            kimi_comm_v5_up_ag_residual_kernel<true><<<tail_grid, 256, 0, stream>>>(
                mem, local_up_bf16, up_count, ms_full_f32, dst_prefix, d_state, explicit_m,
                EXT_UP_TP5_SLOT_ROWS, slot, mode, nullptr, 0u);
        }
    } else {
        kimi_comm_v5_up_ag_residual_kernel<false><<<grid, 256, 0, stream>>>(
            mem, local_up_bf16, up_count, ms_full_f32, dst_prefix, d_state, explicit_m, 0u, slot, mode,
            prefetch, l2_prefetch_bytes);
    }
}

void launch_comm_v5_up_allgather_add_residual_f32(
    const CommV5DevMem& mem, const __nv_bfloat16* local_up_bf16, uint32_t up_count,
    const float* ms_full_f32, __nv_bfloat16* dst_prefix, const KimiStepState* d_state,
    uint32_t explicit_m, uint32_t slot, cudaStream_t stream, int split_shared)
{
    launch_comm_v5_up_allgather_add_residual_f32_pf(
        mem, local_up_bf16, up_count, ms_full_f32, dst_prefix, d_state,
        explicit_m, slot, stream, split_shared, nullptr, 0u);
}

void launch_comm_v5_mla_partial_allgather(
    const CommV5DevMem& mem,
    const float* d_local_acc,
    const float* d_local_ml,
    float* d_out_rank_acc,
    float* d_out_rank_ml,
    uint32_t M,
    uint32_t slot,
    cudaStream_t stream)
{
    if (M == 0u || slot >= COMM_V5_DECODE_SLOTS) return;
    uint32_t cap = (mem.max_wait_ctas > 0u && mem.max_wait_ctas < 8u) ? mem.max_wait_ctas : 8u;
    for (uint32_t r0 = 0u; r0 < M; r0 += 16u) {
        uint32_t mc   = ((M - r0) > 16u) ? 16u : (M - r0);
        uint32_t grid = (mc > cap) ? cap : mc;
        kimi_comm_v5_mla_partial_ag_kernel<<<grid, 256, 0, stream>>>(
            mem,
            d_local_acc + uint64_t(r0) * EXT_MLA_ACC_FLOATS,
            d_local_ml  + uint64_t(r0) * EXT_MLA_ML_FLOATS,
            d_out_rank_acc, d_out_rank_ml,
            mc, M, r0, slot);
    }
}

void launch_comm_v5_dsa_topk_allgather_capped(
    const CommV5DevMem& mem,
    const float* d_local_scores,
    const uint32_t* d_local_pos,
    const uint32_t* d_local_slots,
    const uint32_t* d_local_counts,
    uint32_t M,
    uint32_t keep_k,
    uint32_t send_k,
    float* d_out_rank_scores,
    uint32_t* d_out_rank_pos,
    uint32_t* d_out_rank_slots,
    uint32_t* d_out_rank_counts,
    uint32_t slot,
    cudaStream_t stream)
{
    if (M == 0u || keep_k == 0u || slot >= COMM_V5_DECODE_SLOTS) return;
    const uint32_t eff_send_k = (send_k == 0u || send_k > keep_k) ? keep_k : send_k;
    uint32_t cap  = (mem.max_wait_ctas > 0u && mem.max_wait_ctas < 8u) ? mem.max_wait_ctas : 8u;
    uint32_t grid = (M > cap) ? cap : M;
    kimi_comm_v5_dsa_topk_ag_kernel<<<grid, 256, 0, stream>>>(
        mem, d_local_scores, d_local_pos, d_local_slots, d_local_counts,
        M, keep_k, eff_send_k, d_out_rank_scores, d_out_rank_pos, d_out_rank_slots, d_out_rank_counts, slot);
}

#if KIMI_LONGCTX_CTRL_SLIM
void longctx::gather_dsa(const CommV5DevMem& mem, const float* scores, const uint32_t* pos, const uint32_t* slots,
                         const uint32_t* counts, uint32_t rows, uint32_t keep, uint32_t send, DsaOutput out,
                         const CtxV6BatchDsaSeqDesc* desc, cudaStream_t st) {
    if (!desc) {
        launch_comm_v5_dsa_topk_allgather_capped(mem, scores, pos, slots, counts, rows, keep, send,
            out.scores, out.pos, out.slots, out.counts, COMM_V5_SLOT_AUX, st);
        return;
    }
    const uint32_t cap = (mem.max_wait_ctas && mem.max_wait_ctas < 8u) ? mem.max_wait_ctas : 8u;
    kimi_comm_v5_dsa_topk_ag_kernel<true><<<(rows < cap ? rows : cap), 256, 0, st>>>(
        mem, scores, nullptr, slots, counts, rows, keep, send, out.scores, out.pos, out.slots, out.counts,
        COMM_V5_SLOT_AUX, desc);
}
#endif

void launch_comm_v5_dsa_topk_allgather(
    const CommV5DevMem& mem,
    const float* d_local_scores,
    const uint32_t* d_local_pos,
    const uint32_t* d_local_slots,
    const uint32_t* d_local_counts,
    uint32_t M,
    uint32_t keep_k,
    float* d_out_rank_scores,
    uint32_t* d_out_rank_pos,
    uint32_t* d_out_rank_slots,
    uint32_t* d_out_rank_counts,
    uint32_t slot,
    cudaStream_t stream)
{
    launch_comm_v5_dsa_topk_allgather_capped(
        mem, d_local_scores, d_local_pos, d_local_slots, d_local_counts,
        M, keep_k, keep_k, d_out_rank_scores, d_out_rank_pos, d_out_rank_slots, d_out_rank_counts, slot, stream);
}

void launch_comm_v5_kv_select_allgather_row(
    const CommV5DevMem& mem,
    const __nv_bfloat16* d_mla_layer_base,
    uint64_t kv_page_stride_elems,
    uint32_t max_local_pages,
    const uint32_t* d_global_pages,
    uint32_t num_logical_pages,
    const __nv_bfloat16* d_stage_mla,
    uint32_t staged_count,
    const uint32_t* d_row_slots,
    const uint32_t* d_row_count,
    uint32_t max_keys,
    __nv_bfloat16* d_out_row_kv,
    uint32_t slot,
    cudaStream_t stream)
{
    if (max_keys == 0u || slot >= COMM_V5_DECODE_SLOTS) return;
    uint32_t cap = (mem.max_wait_ctas > 0u && mem.max_wait_ctas < 16u) ? mem.max_wait_ctas : 16u;
    for (uint32_t k0 = 0u; k0 < max_keys; k0 += 512u) {
        uint32_t ck   = ((max_keys - k0) > 512u) ? 512u : (max_keys - k0);
        uint32_t grid = (ck > cap) ? cap : ck;
        kimi_comm_v5_kv_select_ag_chunk_kernel<<<grid, 256, 0, stream>>>(
            mem, d_mla_layer_base, kv_page_stride_elems, max_local_pages,
            d_global_pages, num_logical_pages, d_stage_mla, staged_count,
            d_row_slots, d_row_count, k0, ck, d_out_row_kv, slot);
    }
}

void launch_comm_v5_argmax_allgather(
    const CommV5DevMem& mem, const float* local_val, const uint32_t* local_id,
    const KimiStepState* d_state, uint32_t explicit_m, uint32_t* out_global_id,
    uint32_t slot, cudaStream_t stream)
{
    if (slot >= COMM_V5_DECODE_SLOTS) return;
    kimi_comm_v5_argmax_ag_kernel<<<1, 256, 0, stream>>>(
        mem, local_val, local_id, d_state, explicit_m, out_global_id, slot);
}

void launch_comm_v5_argmax_f64_allgather(
    const CommV5DevMem& mem, const void* local_pairs_f64,
    const KimiStepState* d_state, uint32_t explicit_m, uint32_t* out_global_id,
    uint32_t slot, cudaStream_t stream)
{
    if (slot >= COMM_V5_DECODE_SLOTS) return;
    kimi_comm_v5_argmax_f64_ag_kernel<<<1, 256, 0, stream>>>(
        mem, static_cast<const ArgmaxPairF64Wire*>(local_pairs_f64),
        d_state, explicit_m, out_global_id, slot);
}

void launch_comm_v5_shortlist_merge(
    const CommV5DevMem& mem, uint32_t* d_short_ids, float* d_short_vals,
    float* d_short_lse, uint32_t M_blk, uint32_t slot,
#if KIMI_DSPARK_SHORTLIST_MERGE_CHECK
    shortlist::CheckCounters* check,
#endif
    cudaStream_t stream)
{
    if (M_blk == 0u || slot >= COMM_V5_DECODE_SLOTS) return;
    uint32_t grid = M_blk;
    if (mem.max_wait_ctas > 0u && grid > mem.max_wait_ctas) grid = mem.max_wait_ctas;
    if (grid < 1u) grid = 1u;
    kimi_comm_v5_shortlist_merge_kernel<<<grid, 256, 0, stream>>>(
        mem, d_short_ids, d_short_vals, d_short_lse, M_blk,
#if KIMI_DSPARK_SHORTLIST_MERGE_CHECK
        check,
#endif
        slot);
}

void launch_comm_v5_logprobs_allgather(
    const CommV5DevMem& mem, const void* d_local_shards, void* d_out_all_shards,
    uint32_t num_rows, uint32_t slot, cudaStream_t stream)
{
    if (num_rows == 0u || slot >= COMM_V5_DECODE_SLOTS || !d_local_shards) return;
    kimi_comm_v5_logprobs_ag_kernel<<<1, 256, 0, stream>>>(
        mem, static_cast<const uint4*>(d_local_shards), static_cast<uint4*>(d_out_all_shards),
        num_rows, slot);
}

}  // namespace kimi
