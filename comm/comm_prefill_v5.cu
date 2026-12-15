// comm_prefill_v5.cu — High-Throughput Prefill Collectives, Bulk AllGather & Breakthroughs A/B
// Preserves deterministic rank 0..ranks-1 FP32 reduction order across 8 in-flight prefill slots (0..7)
// with atomic per-slot phase claims and independent 64-bit seqs.
#include "../prefill/dsa_dispatch.h"
#include "../sched/sched_page.h"
#include "kimi_comm_v5.h"
#include "prefill_comm_opt.h"
#include "router_rows.h"
#include "comm_prefill_v5.cuh"
#include "comm_ptx_v5.cuh"
#include "../include/kimi_postwht_pack.cuh"
#include <cuda_fp8.h>
#include <atomic>
#include <cstdlib>

namespace kimi_comm_v5 {

static constexpr uint32_t PF_PHASE_IDLE         = 0u;
static constexpr uint32_t PF_PHASE_SC_CLAIM     = 1u;
static constexpr uint32_t PF_PHASE_SCATTER_SENT = 2u;
static constexpr uint32_t PF_PHASE_RD_CLAIM     = 3u;
static constexpr uint32_t PF_PHASE_GATHER_SENT  = 4u;
static constexpr uint32_t PF_PHASE_GA_CLAIM     = 5u;

__host__ __device__ __forceinline__ uint64_t make_prefill_layout_tag(
    uint32_t op, uint32_t chunk_rows, uint32_t cols, uint32_t elem_size)
{
    uint64_t h = 14695981039346656037ull;
    auto mix = [&](uint32_t v) { h ^= uint64_t(v); h *= 1099511628211ull; };
    mix(op); mix(chunk_rows); mix(cols); mix(elem_size);
    return (h == 0ull) ? 1ull : h;
}

__device__ __forceinline__ uint32_t dev_owner_rows(uint32_t r, uint32_t chunk_rows, uint32_t ranks) {
    uint32_t base = chunk_rows / ranks;
    uint32_t rem  = chunk_rows % ranks;
    return base + (r < rem ? 1u : 0u);
}

__device__ __forceinline__ uint32_t dev_owner_begin(uint32_t r, uint32_t chunk_rows, uint32_t ranks) {
    uint32_t base = chunk_rows / ranks;
    uint32_t rem  = chunk_rows % ranks;
    return r * base + (r < rem ? r : rem);
}

__host__ __device__ __forceinline__ uint32_t pf_dr_row_bytes8(uint32_t down_cols, uint32_t top_k) {
    uint32_t down_b = (down_cols * 2u + 7u) & ~7u;
    return down_b + top_k * uint32_t(sizeof(CommV5RouterCand));
}

// Wait for any prior RDMA reads from prefill_send[pslot] on BOTH scatter & gather global slots
__device__ __forceinline__ bool wait_prefill_slot_credits(
    const CommV5DevMem& mem, uint32_t gslot_sc, uint32_t gslot_ga)
{
    if (mem.ctl->slot_has_sent[gslot_sc] != 0u) {
        if (!wait_slot_send_credit(mem, true, gslot_sc, mem.ctl->slot_last_seq[gslot_sc])) {
            return false;
        }
    }
    if (mem.ctl->slot_has_sent[gslot_ga] != 0u) {
        if (!wait_slot_send_credit(mem, true, gslot_ga, mem.ctl->slot_last_seq[gslot_ga])) {
            return false;
        }
    }
    return !check_fault(mem);
}

// Uniform multi-CTA claim (IDLE -> SC_CLAIM) + slot send credit wait + scatter gate release
__device__ __forceinline__ bool prefill_claim_and_gate_send(
    const CommV5DevMem& mem, uint32_t pslot, uint64_t& out_target_gen)
{
    const uint32_t gslot_sc   = COMM_V5_DECODE_GSLOTS + pslot * 2u;
    const uint32_t gslot_ga   = gslot_sc + 1u;
    const uint64_t target_gen = mem.ctl->prefill_scatter_gen[pslot] + 1ull;
    out_target_gen            = target_gen;
    __shared__ uint32_t sm_ok;
    const uint32_t tid   = threadIdx.x;
    const bool use_gpu   = (mem.gpu_ctl != nullptr);
    uint64_t* gate_cnt_p = ptr_scatter_gate_cnt(mem, pslot);
    uint32_t* gate_ok_p  = ptr_scatter_gate_ok(mem, pslot);

    if (blockIdx.x == 0u) {
        if (tid == 0u) {
            bool ok = false;
            if (!check_fault(mem)) {
                if (atomic_cas_gpu_u32(&mem.ctl->prefill_phase[pslot], PF_PHASE_IDLE, PF_PHASE_SC_CLAIM) != PF_PHASE_IDLE) {
                    set_gpu_err(mem, COMM_V5_ERR_INVALID_ARG);
                } else {
                    ok = wait_prefill_slot_credits(mem, gslot_sc, gslot_ga);
                }
            }
            sm_ok = ok ? 1u : 0u;
            if (gridDim.x > 1u) {
                *gate_ok_p = sm_ok;
                st_rel_gpu_u64(gate_cnt_p, target_gen);
            }
        }
        __syncthreads();
    } else {
        if (tid == 0u) {
            const uint64_t t0 = (mem.timeout_ns != 0ull) ? globaltimer_ns() : 0ull;
            uint32_t ok   = 1u;
            uint32_t spin = 0u;
            for (;;) {
                if (spin != 0u && (spin & 63u) == 0u && check_fault(mem)) { ok = 0u; break; }
                uint64_t v = use_gpu ? ld_acq_gpu_u64(gate_cnt_p) : ld_vol_global_u64(gate_cnt_p);
                if (v == target_gen) {
                    if (!use_gpu) (void)ld_acq_sys_u64(gate_cnt_p);
                    ok = (*gate_ok_p != 0u && !check_fault(mem)) ? 1u : 0u;
                    break;
                }
                if (++spin >= (use_gpu ? 128u : 2048u)) {
                    if (mem.timeout_ns != 0ull && (globaltimer_ns() - t0) > mem.timeout_ns) {
                        set_gpu_err(mem, COMM_V5_ERR_GPU_TIMEOUT);
                        ok = 0u;
                        break;
                    }
                    sleep_adaptive(spin, 32u);
                }
            }
            sm_ok = ok;
        }
        __syncthreads();
    }
    return sm_ok != 0u;
}

// CTA-uniform phase validation + CTA 0 atomic phase claim (zero barrier divergence!)
__device__ __forceinline__ bool claim_prefill_phase(
    const CommV5DevMem& mem, uint32_t pslot, uint32_t expect_phase, uint32_t claim_phase,
    uint32_t chunk_rows, uint32_t cols, uint32_t ebytes)
{
    __shared__ uint32_t sm_claim_ok;
    if (threadIdx.x == 0u) {
        bool ok = !check_fault(mem) &&
                  (mem.ctl->prefill_pending_rows[pslot] == chunk_rows) &&
                  (mem.ctl->prefill_pending_cols[pslot] == cols) &&
                  (mem.ctl->prefill_pending_ebytes[pslot] == ebytes);
        if (ok && blockIdx.x == 0u) {
            if (atomic_cas_gpu_u32(&mem.ctl->prefill_phase[pslot], expect_phase, claim_phase) != expect_phase) {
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

// Split-phase 1-CTA (1 warp, 0 B SMEM) peer arrival wait for overlapped st_side collectives
// holds only 1 warp on 1 SM instead of 16 CTAs (33.3% of SMs).
__global__ __launch_bounds__(32, 1)
void prefill_wait_peers_1cta_kernel(
    CommV5DevMem mem,
    uint32_t pslot,
    uint32_t is_gather_phase,
    uint32_t expect_rows,
    uint32_t expect_cols,
    uint32_t expect_ebytes,
    uint64_t expected_layout_tag)
{
    const uint32_t lane         = threadIdx.x;
    uint32_t       claim_ok     = 0u;
    uint64_t       wait_seq     = 0ull;
    const uint32_t gslot        = COMM_V5_DECODE_GSLOTS + pslot * 2u + (is_gather_phase ? 1u : 0u);
    const uint32_t expect_phase = is_gather_phase ? PF_PHASE_GATHER_SENT : PF_PHASE_SCATTER_SENT;
    const uint32_t claim_phase  = is_gather_phase ? PF_PHASE_GA_CLAIM    : PF_PHASE_RD_CLAIM;

    if (lane == 0u) {
        bool ok = (mem.loopback_mode == 0u) &&
                  (pslot < COMM_V5_PREFILL_SLOTS) &&
                  !check_fault(mem) &&
                  (mem.ctl->prefill_pending_rows[pslot] == expect_rows) &&
                  (mem.ctl->prefill_pending_cols[pslot] == expect_cols) &&
                  (mem.ctl->prefill_pending_ebytes[pslot] == expect_ebytes);
        if (ok) {
            if (atomic_cas_gpu_u32(&mem.ctl->prefill_phase[pslot], expect_phase, claim_phase) != expect_phase) {
                ok = false;
            }
        }
        if (ok) {
            uint32_t ent = atomic_add_gpu_u32(ptr_cta_enter_cnt(mem, gslot), 1u);
            if (ent >= 1u) {
                ok = false;
            }
        }
        if (!ok && !check_fault(mem)) {
            set_gpu_err(mem, COMM_V5_ERR_INVALID_ARG);
        }
        if (ok) {
            wait_seq = mem.ctl->prefill_pending_seq[pslot];
            claim_ok = 1u;
        }
    }

    claim_ok = __shfl_sync(0xFFFFFFFFu, claim_ok, 0);
    if (claim_ok == 0u) return;
    wait_seq = static_cast<uint64_t>(__shfl_sync(0xFFFFFFFFu, static_cast<unsigned long long>(wait_seq), 0));

    const uint32_t active_rails = mem.active_rails;
    const uint32_t total_flags  = mem.ranks * active_rails;
    const bool init_fault = (__shfl_sync(0xFFFFFFFFu, (lane == 0u) ? (check_fault_fast(mem) ? 1u : 0u) : 0u, 0) != 0u);
    uint32_t lane_ok = init_fault ? 0u : 1u;

    if (!init_fault && lane < total_flags) {
        const uint32_t peer = lane / active_rails;
        const uint32_t rail = lane % active_rails;
        if (peer != mem.rank) {
            const CommV5Flag* fptr =
                mem.flags + (uint64_t(gslot) * COMM_V5_MAX_RANKS + peer) * COMM_V5_RAILS + rail;
            const uint64_t t0 = (mem.timeout_ns != 0ull) ? globaltimer_ns() : 0ull;
            uint32_t spin = 0u;
            for (;;) {
                if (spin != 0u && (spin & 63u) == 0u && check_fault_fast(mem)) {
                    lane_ok = 0u;
                    break;
                }
                uint64_t got_seq = ld_vol_global_u64(&fptr->seq);
                if (got_seq == wait_seq) {
                    got_seq = ld_acq_sys_u64(&fptr->seq);
                    if (got_seq != wait_seq) continue;
                    uint64_t got_ep  = ld_vol_global_u64(&fptr->epoch);
                    uint64_t got_tag = ld_vol_global_u64(&fptr->layout_tag);
                    if (got_ep == mem.epoch) {
                        if (got_tag != expected_layout_tag) {
                            fence_sys();
                            got_tag = ld_acq_sys_u64(&fptr->layout_tag);
                        }
                        if (got_tag != expected_layout_tag) {
                            set_gpu_err(mem, COMM_V5_ERR_INVALID_ARG);
                            lane_ok = 0u;
                        }
                        break;
                    }
                    if (got_ep != 0ull) {
                        fence_sys();
                        got_ep = ld_acq_sys_u64(&fptr->epoch);
                        if (got_ep == mem.epoch) {
                            got_tag = ld_acq_sys_u64(&fptr->layout_tag);
                            if (got_tag != expected_layout_tag) {
                                set_gpu_err(mem, COMM_V5_ERR_INVALID_ARG);
                                lane_ok = 0u;
                            }
                            break;
                        }
                        set_gpu_err(mem, COMM_V5_ERR_EPOCH_MISMATCH);
                        lane_ok = 0u;
                        break;
                    }
                }
                if (++spin >= 128u) {
                    if (mem.timeout_ns != 0ull && (globaltimer_ns() - t0) > mem.timeout_ns) {
                        set_gpu_err(mem, COMM_V5_ERR_GPU_TIMEOUT);
                        lane_ok = 0u;
                        break;
                    }
                    sleep_adaptive(spin, 64u);
                }
            }
        }
    }

    const uint32_t all_ok = __all_sync(0xFFFFFFFFu, lane_ok != 0u);
    __syncwarp(0xFFFFFFFFu);
    if (lane == 0u) {
        const uint32_t ok = (all_ok && !check_fault_fast(mem)) ? 1u : 0u;
        fence_sys();
        *ptr_wait_done_ok(mem, gslot) = ok;
        st_rel_gpu_u64(ptr_wait_done_seq(mem, gslot), wait_seq);
    }
}

// CTA-uniform verification for the 16-CTA copy/reduce kernel following prefill_wait_peers_1cta_kernel:
// issues system-scope acquire via check_fault(mem) and skips output writes cleanly on any fault/abort.
__device__ __forceinline__ bool prefill_verify_1cta_wait_ready(
    const CommV5DevMem& mem,
    uint32_t pslot,
    uint32_t gslot,
    uint32_t expect_claim_phase,
    uint32_t chunk_rows,
    uint32_t cols,
    uint32_t ebytes)
{
    __shared__ uint32_t sm_ok;
    if (threadIdx.x == 0u) {
        bool ok = !check_fault(mem) &&
                  (ld_acq_gpu_u32(&mem.ctl->prefill_phase[pslot]) == expect_claim_phase) &&
                  (mem.ctl->prefill_pending_rows[pslot] == chunk_rows) &&
                  (mem.ctl->prefill_pending_cols[pslot] == cols) &&
                  (mem.ctl->prefill_pending_ebytes[pslot] == ebytes);
        if (ok) {
            const uint64_t wait_seq = mem.ctl->prefill_pending_seq[pslot];
            const bool     use_gpu  = (mem.gpu_ctl != nullptr);
            uint64_t*      wseq_p   = ptr_wait_done_seq(mem, gslot);
            uint64_t       done_seq = use_gpu ? ld_acq_gpu_u64(wseq_p) : ld_acq_sys_u64(wseq_p);
            ok = (done_seq == wait_seq) && (*ptr_wait_done_ok(mem, gslot) != 0u);
        }
        sm_ok = ok ? 1u : 0u;
    }
    __syncthreads();
    return sm_ok != 0u;
}

__device__ __forceinline__ void prefill_finish_phase_idle(
    const CommV5DevMem& mem, uint32_t pslot, uint32_t gslot, uint32_t tid)
{
    __syncthreads();
    if (tid == 0u) {
        uint32_t arrived = (gridDim.x == 1u)
            ? 0u
            : atomic_add_gpu_u32(ptr_cta_done_cnt(mem, gslot), 1u);
        if (arrived + 1u == gridDim.x) {
            *ptr_cta_enter_cnt(mem, gslot) = 0u;
            if (gridDim.x > 1u) *ptr_cta_done_cnt(mem, gslot) = 0u;
            st_rel_gpu_u32(&mem.ctl->prefill_phase[pslot], PF_PHASE_IDLE);
        }
    }
}

__device__ __forceinline__ void prefill_publish_work_last_cta(
    const CommV5DevMem& mem, uint32_t pslot, uint32_t barrier_gslot, uint32_t post_gslot,
    uint32_t op, uint32_t chunk_rows, uint32_t pending_cols, uint32_t pending_ebytes,
    uint32_t wi_bytes, uint32_t wi_aux0, uint32_t wi_aux1, uint64_t layout_tag,
    uint32_t next_phase, uint64_t target_gen, bool check_post_slot_credit, uint32_t wait_gslot, uint64_t wait_seq)
{
    if (threadIdx.x != 0u) return;
    uint32_t arrived = (gridDim.x == 1u)
        ? 0u
        : atomic_add_gpu_u32(ptr_cta_done_cnt(mem, barrier_gslot), 1u);
    if (arrived + 1u == gridDim.x) {
        if (check_post_slot_credit) *ptr_cta_enter_cnt(mem, wait_gslot) = 0u;
        if (gridDim.x > 1u) *ptr_cta_done_cnt(mem, barrier_gslot) = 0u;
        const uint64_t seq  = mem.ctl->prefill_slot_seq[pslot] + 1ull;
        mem.ctl->prefill_slot_seq[pslot] = seq;
        const uint64_t ridx = reserve_ring_idx(mem);
        if (!wait_ring_and_slot_credit(mem, ridx, check_post_slot_credit, wait_gslot, wait_seq)) return;
        CommV5WorkItem* wi = &mem.ctl->ring[ridx % COMM_V5_RING_CAP];
        wi->epoch      = mem.epoch;
        wi->seq        = seq;
        wi->layout_tag = layout_tag;
        wi->op         = op;
        wi->slot       = pslot;
        wi->bytes      = wi_bytes;
        wi->flags      = 1u | (chunk_rows << 16u);
        wi->aux0       = wi_aux0;
        wi->aux1       = wi_aux1;
        mem.ctl->slot_last_seq[post_gslot]     = seq;
        mem.ctl->slot_has_sent[post_gslot]     = 1u;
        mem.ctl->prefill_pending_seq[pslot]    = seq;
        mem.ctl->prefill_pending_rows[pslot]   = chunk_rows;
        mem.ctl->prefill_pending_cols[pslot]   = pending_cols;
        mem.ctl->prefill_pending_ebytes[pslot] = pending_ebytes;
        if (target_gen != 0ull) mem.ctl->prefill_scatter_gen[pslot] = target_gen;
        fence_sys();
        st_rel_gpu_u32(&mem.ctl->prefill_phase[pslot], next_phase);
        st_rel_sys_u64(&wi->tag, ridx);
    }
}

// ============================================================================
// Phase 1: Pack each owner's token-row slice into prefill_send[pslot][owner]
//          and publish non-blocking COMM_V5_OP_PREFILL_SCATTER
// ============================================================================
template <typename Elem>
__global__ __launch_bounds__(256, 2)
void prefill_scatter_send_kernel(
    CommV5DevMem mem,
    const Elem* __restrict__ local_in,
    uint32_t chunk_rows,
    uint32_t cols,
    uint32_t pslot)
{
    if (mem.loopback_mode != 0u || chunk_rows == 0u || cols == 0u || pslot >= COMM_V5_PREFILL_SLOTS) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) set_gpu_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    if (chunk_rows > 65535u || cols > (mem.prefill_peer_bytes / uint32_t(sizeof(Elem)))) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) set_gpu_err(mem, COMM_V5_ERR_GPU_OVERFLOW);
        return;
    }
    const uint32_t row_bytes  = cols * uint32_t(sizeof(Elem));
    const uint32_t max_o_rows = dev_owner_rows(0u, chunk_rows, mem.ranks);
    if (uint64_t(max_o_rows) * uint64_t(row_bytes) > uint64_t(mem.prefill_peer_bytes)) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) set_gpu_err(mem, COMM_V5_ERR_GPU_OVERFLOW);
        return;
    }

    uint64_t target_gen = 0ull;
    if (!prefill_claim_and_gate_send(mem, pslot, target_gen)) return;

    const uint32_t tid = threadIdx.x;
    for (uint32_t owner = 0u; owner < mem.ranks; owner++) {
        const uint32_t r0 = dev_owner_begin(owner, chunk_rows, mem.ranks);
        const uint32_t rc = dev_owner_rows(owner, chunk_rows, mem.ranks);
        uint8_t* dst_slice = mem.prefill_send +
            (uint64_t(pslot) * COMM_V5_MAX_RANKS + owner) * mem.prefill_peer_bytes;
        for (uint32_t lr = blockIdx.x; lr < rc; lr += gridDim.x) {
            const uint8_t* src_row = reinterpret_cast<const uint8_t*>(local_in + uint64_t(r0 + lr) * cols);
            uint8_t* dst_row       = dst_slice + uint64_t(lr) * row_bytes;
            copy_bytes_cta(dst_row, src_row, row_bytes, tid);
        }
    }
    __syncthreads();

    const uint32_t gslot_sc = COMM_V5_DECODE_GSLOTS + pslot * 2u;
    const uint64_t tag      = make_prefill_layout_tag(COMM_V5_OP_PREFILL_SCATTER, chunk_rows, cols, uint32_t(sizeof(Elem)));
    prefill_publish_work_last_cta(
        mem, pslot, gslot_sc, gslot_sc, COMM_V5_OP_PREFILL_SCATTER,
        chunk_rows, cols, uint32_t(sizeof(Elem)),
        row_bytes, cols, uint32_t(sizeof(Elem)), tag,
        PF_PHASE_SCATTER_SENT, target_gen, false, 0u, 0ull);
}

// ============================================================================
// Phase 2: Wait for scatter arrivals -> reduce owned rows in exact rank 0..ranks-1
//          order -> write prefill_send[pslot][me] (+ owner_out_opt) -> publish GATHER
// ============================================================================
__global__ __launch_bounds__(256, 2)
void prefill_owner_reduce_send_bf16_kernel(
    CommV5DevMem mem,
    __nv_bfloat16* __restrict__ owner_out_opt,
    uint32_t chunk_rows,
    uint32_t cols,
    uint32_t pslot)
{
    if (mem.loopback_mode != 0u || chunk_rows == 0u || cols == 0u || pslot >= COMM_V5_PREFILL_SLOTS) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) set_gpu_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    if (!claim_prefill_phase(mem, pslot, PF_PHASE_SCATTER_SENT, PF_PHASE_RD_CLAIM, chunk_rows, cols, 2u)) return;

    const uint32_t gslot_sc    = COMM_V5_DECODE_GSLOTS + pslot * 2u;
    const uint32_t gslot_ga    = gslot_sc + 1u;
    const uint64_t scatter_seq = mem.ctl->prefill_pending_seq[pslot];
    const uint32_t row_bytes   = cols * 2u;
    const uint64_t sc_tag      = make_prefill_layout_tag(COMM_V5_OP_PREFILL_SCATTER, chunk_rows, cols, 2u);

    if (!multi_cta_wait_peers(mem, gslot_sc, scatter_seq, sc_tag, mem.active_rails, nullptr, 0u)) {
        return;
    }

    const uint32_t my_rows = dev_owner_rows(mem.rank, chunk_rows, mem.ranks);
    const uint32_t elems   = my_rows * cols;
    const uint32_t gid     = blockIdx.x * 256u + threadIdx.x;
    const uint32_t stride  = gridDim.x * 256u;

    uint8_t* my_buf = mem.prefill_send +
        (uint64_t(pslot) * COMM_V5_MAX_RANKS + mem.rank) * mem.prefill_peer_bytes;
    const bool out_aligned16 = (owner_out_opt == nullptr) || ((reinterpret_cast<uintptr_t>(owner_out_opt) & 15u) == 0u);
    const uint32_t n_v4 = out_aligned16 ? (elems >> 3u) : 0u;

    if (mem.ranks == 6u && n_v4 > 0u) {
        auto rx_p = [&](uint32_t r) -> const uint4* {
            return reinterpret_cast<const uint4*>((r == mem.rank)
                ? my_buf
                : (mem.prefill_recv + (uint64_t(pslot * 2u) * COMM_V5_MAX_RANKS + r) * mem.prefill_peer_bytes));
        };
        const uint4* p0 = rx_p(0u); const uint4* p1 = rx_p(1u); const uint4* p2 = rx_p(2u);
        const uint4* p3 = rx_p(3u); const uint4* p4 = rx_p(4u); const uint4* p5 = rx_p(5u);
        uint4* my_u4  = reinterpret_cast<uint4*>(my_buf);
        uint4* out_u4 = reinterpret_cast<uint4*>(owner_out_opt);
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
            res.x = f32x2_to_bf16x2_bits(acc[0], acc[1]);
            res.y = f32x2_to_bf16x2_bits(acc[2], acc[3]);
            res.z = f32x2_to_bf16x2_bits(acc[4], acc[5]);
            res.w = f32x2_to_bf16x2_bits(acc[6], acc[7]);
            my_u4[i] = res;
            if (out_u4) out_u4[i] = res;
        }
    } else {
        for (uint32_t i = gid; i < n_v4; i += stride) {
            float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            for (uint32_t r = 0u; r < mem.ranks; r++) {
                const uint8_t* rp = (r == mem.rank)
                    ? my_buf
                    : (mem.prefill_recv + (uint64_t(pslot * 2u) * COMM_V5_MAX_RANKS + r) * mem.prefill_peer_bytes);
                uint4 v = reinterpret_cast<const uint4*>(rp)[i];
                bf16x2_bits_accum(v.x, acc[0], acc[1]);
                bf16x2_bits_accum(v.y, acc[2], acc[3]);
                bf16x2_bits_accum(v.z, acc[4], acc[5]);
                bf16x2_bits_accum(v.w, acc[6], acc[7]);
            }
            uint4 res;
            res.x = f32x2_to_bf16x2_bits(acc[0], acc[1]);
            res.y = f32x2_to_bf16x2_bits(acc[2], acc[3]);
            res.z = f32x2_to_bf16x2_bits(acc[4], acc[5]);
            res.w = f32x2_to_bf16x2_bits(acc[6], acc[7]);
            reinterpret_cast<uint4*>(my_buf)[i] = res;
            if (owner_out_opt) reinterpret_cast<uint4*>(owner_out_opt)[i] = res;
        }
    }

    for (uint32_t i = n_v4 * 8u + gid; i < elems; i += stride) {
        float acc = 0.0f;
        for (uint32_t r = 0u; r < mem.ranks; r++) {
            const uint8_t* rp = (r == mem.rank)
                ? my_buf
                : (mem.prefill_recv + (uint64_t(pslot * 2u) * COMM_V5_MAX_RANKS + r) * mem.prefill_peer_bytes);
            acc += __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(rp)[i]);
        }
        __nv_bfloat16 y = __float2bfloat16_rn(acc);
        reinterpret_cast<__nv_bfloat16*>(my_buf)[i] = y;
        if (owner_out_opt) owner_out_opt[i] = y;
    }
    __syncthreads();

    const uint64_t ga_tag = make_prefill_layout_tag(COMM_V5_OP_PREFILL_GATHER, chunk_rows, cols, 2u);
    prefill_publish_work_last_cta(
        mem, pslot, gslot_ga, gslot_ga, COMM_V5_OP_PREFILL_GATHER,
        chunk_rows, cols, 2u, row_bytes, cols, 2u, ga_tag,
        PF_PHASE_GATHER_SENT, 0ull, true, gslot_sc, scatter_seq);
}

__device__ __forceinline__ void reduce_owner_rows_f32_body(
    const CommV5DevMem& mem, uint32_t pslot, const uint8_t* my_buf, uint32_t elems,
    uint8_t* dst_buf_opt, float* owner_out, uint32_t gid, uint32_t stride)
{
    const bool aligned16 = (owner_out == nullptr || ((reinterpret_cast<uintptr_t>(owner_out) & 15u) == 0u)) &&
                           (dst_buf_opt == nullptr || ((reinterpret_cast<uintptr_t>(dst_buf_opt) & 15u) == 0u));
    const uint32_t n_v4 = aligned16 ? (elems >> 2u) : 0u;
    if (mem.ranks == 6u && n_v4 > 0u) {
        auto rx_p = [&](uint32_t r) -> const float4* {
            return reinterpret_cast<const float4*>((r == mem.rank)
                ? my_buf
                : (mem.prefill_recv + (uint64_t(pslot * 2u) * COMM_V5_MAX_RANKS + r) * mem.prefill_peer_bytes));
        };
        const float4* p0 = rx_p(0u); const float4* p1 = rx_p(1u); const float4* p2 = rx_p(2u);
        const float4* p3 = rx_p(3u); const float4* p4 = rx_p(4u); const float4* p5 = rx_p(5u);
        float4* dst_f4 = reinterpret_cast<float4*>(dst_buf_opt);
        float4* out_f4 = reinterpret_cast<float4*>(owner_out);
        for (uint32_t i = gid; i < n_v4; i += stride) {
            float4 v0 = p0[i], v1 = p1[i], v2 = p2[i], v3 = p3[i], v4 = p4[i], v5 = p5[i];
            float4 acc;
            acc.x = (((((0.f + v0.x) + v1.x) + v2.x) + v3.x) + v4.x) + v5.x;
            acc.y = (((((0.f + v0.y) + v1.y) + v2.y) + v3.y) + v4.y) + v5.y;
            acc.z = (((((0.f + v0.z) + v1.z) + v2.z) + v3.z) + v4.z) + v5.z;
            acc.w = (((((0.f + v0.w) + v1.w) + v2.w) + v3.w) + v4.w) + v5.w;
            if (dst_f4) dst_f4[i] = acc;
            if (out_f4) out_f4[i] = acc;
        }
    } else {
        for (uint32_t i = gid; i < n_v4; i += stride) {
            float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
            for (uint32_t r = 0u; r < mem.ranks; r++) {
                const uint8_t* rp = (r == mem.rank)
                    ? my_buf
                    : (mem.prefill_recv + (uint64_t(pslot * 2u) * COMM_V5_MAX_RANKS + r) * mem.prefill_peer_bytes);
                float4 v = reinterpret_cast<const float4*>(rp)[i];
                acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
            }
            if (dst_buf_opt) reinterpret_cast<float4*>(dst_buf_opt)[i] = acc;
            if (owner_out)   reinterpret_cast<float4*>(owner_out)[i]   = acc;
        }
    }
    for (uint32_t i = n_v4 * 4u + gid; i < elems; i += stride) {
        float acc = 0.0f;
        for (uint32_t r = 0u; r < mem.ranks; r++) {
            const uint8_t* rp = (r == mem.rank)
                ? my_buf
                : (mem.prefill_recv + (uint64_t(pslot * 2u) * COMM_V5_MAX_RANKS + r) * mem.prefill_peer_bytes);
            acc += reinterpret_cast<const float*>(rp)[i];
        }
        if (dst_buf_opt) reinterpret_cast<float*>(dst_buf_opt)[i] = acc;
        if (owner_out)   owner_out[i] = acc;
    }
}

__global__ __launch_bounds__(256, 2)
void prefill_owner_reduce_send_f32_kernel(
    CommV5DevMem mem,
    float* __restrict__ owner_out_opt,
    uint32_t chunk_rows,
    uint32_t cols,
    uint32_t pslot)
{
    if (mem.loopback_mode != 0u || chunk_rows == 0u || cols == 0u || pslot >= COMM_V5_PREFILL_SLOTS) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) set_gpu_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    if (!claim_prefill_phase(mem, pslot, PF_PHASE_SCATTER_SENT, PF_PHASE_RD_CLAIM, chunk_rows, cols, 4u)) return;

    const uint32_t gslot_sc    = COMM_V5_DECODE_GSLOTS + pslot * 2u;
    const uint32_t gslot_ga    = gslot_sc + 1u;
    const uint64_t scatter_seq = mem.ctl->prefill_pending_seq[pslot];
    const uint32_t row_bytes   = cols * 4u;
    const uint64_t sc_tag      = make_prefill_layout_tag(COMM_V5_OP_PREFILL_SCATTER, chunk_rows, cols, 4u);

    if (!multi_cta_wait_peers(mem, gslot_sc, scatter_seq, sc_tag, mem.active_rails, nullptr, 0u)) {
        return;
    }

    const uint32_t my_rows = dev_owner_rows(mem.rank, chunk_rows, mem.ranks);
    const uint32_t elems   = my_rows * cols;
    uint8_t* my_buf = mem.prefill_send +
        (uint64_t(pslot) * COMM_V5_MAX_RANKS + mem.rank) * mem.prefill_peer_bytes;
    reduce_owner_rows_f32_body(mem, pslot, my_buf, elems, my_buf, owner_out_opt,
                               blockIdx.x * 256u + threadIdx.x, gridDim.x * 256u);
    __syncthreads();

    const uint64_t ga_tag = make_prefill_layout_tag(COMM_V5_OP_PREFILL_GATHER, chunk_rows, cols, 4u);
    prefill_publish_work_last_cta(
        mem, pslot, gslot_ga, gslot_ga, COMM_V5_OP_PREFILL_GATHER,
        chunk_rows, cols, 4u, row_bytes, cols, 4u, ga_tag,
        PF_PHASE_GATHER_SENT, 0ull, true, gslot_sc, scatter_seq);
}

// ============================================================================
// Phase 3: Wait for AllGather arrivals -> assemble complete [chunk_rows, cols]
//          -> transition prefill_phase back to IDLE once all CTAs finish!
// ============================================================================
template <typename Elem>
__global__ __launch_bounds__(256, 2)
void prefill_gather_wait_kernel(
    CommV5DevMem mem,
    Elem* __restrict__ out,
    uint32_t chunk_rows,
    uint32_t cols,
    uint32_t pslot)
{
    if (mem.loopback_mode != 0u || chunk_rows == 0u || cols == 0u || pslot >= COMM_V5_PREFILL_SLOTS) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) set_gpu_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    if (!claim_prefill_phase(mem, pslot, PF_PHASE_GATHER_SENT, PF_PHASE_GA_CLAIM, chunk_rows, cols, uint32_t(sizeof(Elem)))) return;

    const uint32_t gslot_ga   = COMM_V5_DECODE_GSLOTS + pslot * 2u + 1u;
    const uint64_t gather_seq = mem.ctl->prefill_pending_seq[pslot];
    const uint32_t row_bytes  = cols * uint32_t(sizeof(Elem));
    const uint64_t ga_tag     = make_prefill_layout_tag(COMM_V5_OP_PREFILL_GATHER, chunk_rows, cols, uint32_t(sizeof(Elem)));

    if (!multi_cta_wait_peers(mem, gslot_ga, gather_seq, ga_tag, mem.active_rails, nullptr, 0u)) {
        return;
    }

    const uint32_t tid = threadIdx.x;
    for (uint32_t owner = 0u; owner < mem.ranks; owner++) {
        const uint32_t r0 = dev_owner_begin(owner, chunk_rows, mem.ranks);
        const uint32_t rc = dev_owner_rows(owner, chunk_rows, mem.ranks);
        const uint8_t* src_slice = (owner == mem.rank)
            ? (mem.prefill_send + (uint64_t(pslot) * COMM_V5_MAX_RANKS + mem.rank) * mem.prefill_peer_bytes)
            : (mem.prefill_recv + (uint64_t(pslot * 2u + 1u) * COMM_V5_MAX_RANKS + owner) * mem.prefill_peer_bytes);
        for (uint32_t lr = blockIdx.x; lr < rc; lr += gridDim.x) {
            const uint8_t* src_row = src_slice + uint64_t(lr) * row_bytes;
            uint8_t* dst_row       = reinterpret_cast<uint8_t*>(out + uint64_t(r0 + lr) * cols);
            copy_bytes_cta(dst_row, src_row, row_bytes, tid);
        }
    }
    prefill_finish_phase_idle(mem, pslot, gslot_ga, tid);
}

// ============================================================================
// High-Throughput Bulk Prefill DownRouter AllGather (COMM_V5_OP_ALLGATHER_BULK on gslot_ga)
// ============================================================================
__device__ __forceinline__ void pf_warp0_merge_topk(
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
        float best_b    = -INFINITY;
        uint32_t best_id = 0xFFFFFFFFu;
        uint32_t best_ci = 0xFFFFFFFFu;
        float best_s    = 0.0f;
        for (uint32_t ci = lane; ci < total_cands; ci += 32u) {
            if (sm_used[ci] == 0u) {
                CommV5RouterCand rc = sm_cands[ci];
                if (sc_cand_valid(rc)) {
                    if (best_ci == 0xFFFFFFFFu || rc.biased > best_b ||
                        (rc.biased == best_b && rc.id < best_id)) {
                        best_b  = rc.biased;
                        best_s  = rc.sig;
                        best_id = rc.id;
                        best_ci = ci;
                    }
                }
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ob    = __shfl_xor_sync(0xFFFFFFFFu, best_b, off);
            float os    = __shfl_xor_sync(0xFFFFFFFFu, best_s, off);
            uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_id, off);
            uint32_t oc = __shfl_xor_sync(0xFFFFFFFFu, best_ci, off);
            if (oc != 0xFFFFFFFFu &&
                (best_ci == 0xFFFFFFFFu || ob > best_b || (ob == best_b && oi < best_id))) {
                best_b  = ob;
                best_s  = os;
                best_id = oi;
                best_ci = oc;
            }
        }
        if (lane == 0u) {
            if (best_ci != 0xFFFFFFFFu) {
                sm_used[best_ci] = 1u;
                sm_win_biased[k] = best_b;
                sm_win_sig[k]    = best_s;
                sm_win_id[k]     = best_id;
                sig_sum         += best_s;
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
        if (out_gates_opt)  out_gates_opt[oidx]  = (sig_sum > 0.0f) ? ((sm_win_sig[lane] / sig_sum) * route_scale) : 0.0f;
    }
}

__global__ __launch_bounds__(256, 2)
void prefill_bulk_ag_down_router_send_kernel(
    CommV5DevMem mem,
    CommV5DownRouterDesc desc,
    const __nv_bfloat16* __restrict__ local_down,
    const CommV5RouterCand* __restrict__ local_cands,
    uint32_t rows,
    uint32_t pslot)
{
    uint32_t top_k = 0u;
    if (mem.loopback_mode != 0u || rows == 0u || pslot >= COMM_V5_PREFILL_SLOTS ||
        !dr_validate_desc(desc, mem.ranks, 131072u, top_k)) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) set_gpu_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    uint32_t max_rb = 0u;
    for (uint32_t r = 0u; r < mem.ranks; r++) {
        uint32_t rb = pf_dr_row_bytes8(desc.down_cols[r], top_k);
        if (rb > max_rb) max_rb = rb;
    }
    if (rows > 65535u || max_rb == 0u || uint64_t(rows) * uint64_t(max_rb) > uint64_t(mem.prefill_peer_bytes)) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) set_gpu_err(mem, COMM_V5_ERR_GPU_OVERFLOW);
        return;
    }

    uint64_t target_gen = 0ull;
    if (!prefill_claim_and_gate_send(mem, pslot, target_gen)) return;

    const uint32_t tid      = threadIdx.x;
    const uint32_t my_cols  = desc.down_cols[mem.rank];
    const uint32_t my_downb = (my_cols * 2u + 7u) & ~7u;
    const uint32_t my_rowb  = my_downb + top_k * uint32_t(sizeof(CommV5RouterCand));
    uint8_t* my_buf         = mem.prefill_send +
        (uint64_t(pslot) * COMM_V5_MAX_RANKS + mem.rank) * mem.prefill_peer_bytes;

    for (uint32_t row = blockIdx.x; row < rows; row += gridDim.x) {
        uint8_t* dst_row = my_buf + uint64_t(row) * my_rowb;
        if (my_cols > 0u) {
            copy_bytes_cta(dst_row, reinterpret_cast<const uint8_t*>(local_down + uint64_t(row) * my_cols),
                           my_cols * 2u, tid);
        }
        if (tid < top_k) {
            reinterpret_cast<CommV5RouterCand*>(dst_row + my_downb)[tid] =
                local_cands[uint64_t(row) * top_k + tid];
        }
    }
    __syncthreads();

    const uint32_t gslot_ga = COMM_V5_DECODE_GSLOTS + pslot * 2u + 1u;
    const uint32_t my_bytes = rows * my_rowb;
    const uint64_t tag      = make_prefill_layout_tag(COMM_V5_OP_ALLGATHER_BULK, rows, desc.total_down_cols, top_k);
    prefill_publish_work_last_cta(
        mem, pslot, gslot_ga, gslot_ga, COMM_V5_OP_ALLGATHER_BULK,
        rows, desc.total_down_cols, top_k,
        my_bytes, desc.total_down_cols, top_k, tag,
        PF_PHASE_GATHER_SENT, target_gen, false, 0u, 0ull);
}

__global__ __launch_bounds__(256, 2)
void prefill_bulk_ag_down_router_wait_kernel(
    CommV5DevMem mem,
    CommV5DownRouterDesc desc,
    __nv_bfloat16* __restrict__ out_down,
    float* __restrict__ out_biased_opt,
    float* __restrict__ out_sig_opt,
    float* __restrict__ out_gates_opt,
    uint32_t* __restrict__ out_ids,
    uint32_t rows,
    uint32_t pslot,
    uint32_t use_bitonic)
{
    uint32_t top_k = 0u;
    if (mem.loopback_mode != 0u || rows == 0u || pslot >= COMM_V5_PREFILL_SLOTS ||
        !dr_validate_desc(desc, mem.ranks, 131072u, top_k)) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) set_gpu_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    if (!claim_prefill_phase(mem, pslot, PF_PHASE_GATHER_SENT, PF_PHASE_GA_CLAIM, rows, desc.total_down_cols, top_k)) return;

    const uint32_t gslot_ga   = COMM_V5_DECODE_GSLOTS + pslot * 2u + 1u;
    const uint64_t gather_seq = mem.ctl->prefill_pending_seq[pslot];
    const uint64_t ga_tag     = make_prefill_layout_tag(COMM_V5_OP_ALLGATHER_BULK, rows, desc.total_down_cols, top_k);

    if (!multi_cta_wait_peers(mem, gslot_ga, gather_seq, ga_tag, mem.active_rails, nullptr, 0u)) {
        return;
    }

    const uint32_t tid       = threadIdx.x;
    const float route_scale  = (desc.route_scale != 0.0f) ? desc.route_scale : 1.0f;
    const uint32_t tot_cands = mem.ranks * top_k;
    const uint8_t* self_p    = mem.prefill_send +
        (uint64_t(pslot) * COMM_V5_MAX_RANKS + mem.rank) * mem.prefill_peer_bytes;

    __shared__ const uint8_t* sm_r_bases[COMM_V5_MAX_RANKS];
    __shared__ uint32_t       sm_r_downb[COMM_V5_MAX_RANKS];
    __shared__ uint32_t       sm_r_rowb[COMM_V5_MAX_RANKS];
    __shared__ uint32_t       sm_d_off4[COMM_V5_MAX_RANKS];
    __shared__ uint32_t       sm_d_end4[COMM_V5_MAX_RANKS];
    __shared__ uint32_t       sm_can_vec_down;
    if (tid == 0u) {
        bool cv = (((reinterpret_cast<uintptr_t>(out_down) & 15u) == 0u) &&
                   ((desc.total_down_cols & 7u) == 0u));
        for (uint32_t r = 0u; r < mem.ranks; r++) {
            uint32_t rc   = desc.down_cols[r];
            uint32_t ro   = desc.down_offs[r];
            uint32_t db   = (rc * 2u + 7u) & ~7u;
            uint32_t rb   = db + top_k * uint32_t(sizeof(CommV5RouterCand));
            sm_r_downb[r] = db;
            sm_r_rowb[r]  = rb;
            sm_r_bases[r] = (r == mem.rank)
                ? self_p
                : (mem.prefill_recv + (uint64_t(pslot * 2u + 1u) * COMM_V5_MAX_RANKS + r) * mem.prefill_peer_bytes);
            sm_d_off4[r] = ro >> 3u;
            sm_d_end4[r] = (ro >> 3u) + (rc >> 3u);
            if ((rc & 7u) != 0u || (ro & 7u) != 0u || (rb & 15u) != 0u) cv = false;
        }
        sm_can_vec_down = cv ? 1u : 0u;
    }

    __shared__ CommV5RouterCand sm_cands[COMM_V5_MAX_RANKS * COMM_V5_ROUTER_TOP_K];
    __shared__ uint8_t          sm_used[COMM_V5_MAX_RANKS * COMM_V5_ROUTER_TOP_K];
    __shared__ SortCandV5       sm_top[48];
    __shared__ float            sm_win_biased[COMM_V5_ROUTER_TOP_K];
    __shared__ float            sm_win_sig[COMM_V5_ROUTER_TOP_K];
    __shared__ uint32_t         sm_win_id[COMM_V5_ROUTER_TOP_K];
    __syncthreads();
    const bool can_vec_down = (sm_can_vec_down != 0u);

    for (uint32_t row = blockIdx.x; row < rows; row += gridDim.x) {
        __nv_bfloat16* dst_row = out_down + uint64_t(row) * desc.total_down_cols;
        if (can_vec_down) {
            if (tid < tot_cands) {
                uint32_t rk = tid / top_k;
                uint32_t ti = tid - rk * top_k;
                const uint8_t* src_row = sm_r_bases[rk] + uint64_t(row) * sm_r_rowb[rk];
                sm_cands[tid] = reinterpret_cast<const CommV5RouterCand*>(src_row + sm_r_downb[rk])[ti];
                if (use_bitonic == 0u) sm_used[tid] = 0u;
            }
            const uint32_t tot_v4 = desc.total_down_cols >> 3u;
            uint4* dst4 = reinterpret_cast<uint4*>(dst_row);
            for (uint32_t c4 = tid; c4 < tot_v4; c4 += 256u) {
                uint32_t rk = 0u;
                for (uint32_t r = 0u; r < mem.ranks; r++) {
                    if (c4 >= sm_d_off4[r] && c4 < sm_d_end4[r]) { rk = r; break; }
                }
                const uint4* src4 = reinterpret_cast<const uint4*>(sm_r_bases[rk] + uint64_t(row) * sm_r_rowb[rk]);
                dst4[c4] = src4[c4 - sm_d_off4[rk]];
            }
        } else {
            for (uint32_t r = 0u; r < mem.ranks; r++) {
                const uint32_t r_cols  = desc.down_cols[r];
                const uint32_t r_off   = desc.down_offs[r];
                const uint32_t r_down_b = sm_r_downb[r];
                const uint8_t* src_row = sm_r_bases[r] + uint64_t(row) * sm_r_rowb[r];
                if (r_cols > 0u) {
                    copy_bytes_cta(reinterpret_cast<uint8_t*>(dst_row + r_off), src_row, r_cols * 2u, tid);
                }
                if (tid < top_k) {
                    uint32_t ci  = r * top_k + tid;
                    sm_cands[ci] = reinterpret_cast<const CommV5RouterCand*>(src_row + r_down_b)[tid];
                    if (use_bitonic == 0u) sm_used[ci] = 0u;
                }
            }
        }
        __syncthreads();

        if (use_bitonic != 0u) {
            block_bitonic_merge_topk(sm_cands, sm_top, tot_cands, top_k, route_scale, row,
                                     out_biased_opt, out_sig_opt, out_gates_opt, out_ids, tid);
        } else if (tid < 32u) {
            pf_warp0_merge_topk(sm_cands, sm_used, sm_win_biased, sm_win_sig, sm_win_id,
                                tot_cands, top_k, route_scale, row,
                                out_biased_opt, out_sig_opt, out_gates_opt, out_ids, tid);
        }
        __syncthreads();
    }
    prefill_finish_phase_idle(mem, pslot, gslot_ga, tid);
}

// ============================================================================
// Breakthrough A (Shared 7168 cols): Column-Owner Scatter + Exact 0..5 Owner Reduce
// ============================================================================
__global__ __launch_bounds__(256, 2)
void prefill_col_scatter_send_f32_kernel(
    CommV5DevMem mem,
    CommV5ColSliceDesc col_desc,
    const float* __restrict__ local_shared_f32,
    uint32_t chunk_rows,
    uint32_t pslot)
{
    if (mem.loopback_mode != 0u || chunk_rows == 0u || pslot >= COMM_V5_PREFILL_SLOTS ||
        !col_validate_desc(col_desc, mem.ranks)) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) set_gpu_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    uint32_t max_cols = 0u;
    for (uint32_t r = 0u; r < mem.ranks; r++) {
        if (col_desc.col_cnts[r] > max_cols) max_cols = col_desc.col_cnts[r];
    }
    if (chunk_rows > 65535u || uint64_t(chunk_rows) * uint64_t(max_cols) * 4ull > uint64_t(mem.prefill_peer_bytes)) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) set_gpu_err(mem, COMM_V5_ERR_GPU_OVERFLOW);
        return;
    }

    uint64_t target_gen = 0ull;
    if (!prefill_claim_and_gate_send(mem, pslot, target_gen)) return;

    const uint32_t tid = threadIdx.x;
    __shared__ uint32_t sm_off4[COMM_V5_MAX_RANKS], sm_end4[COMM_V5_MAX_RANKS], sm_cnt4[COMM_V5_MAX_RANKS];
    __shared__ float4*  sm_dst4[COMM_V5_MAX_RANKS];
    __shared__ uint32_t sm_can_vec4;
    if (tid == 0u) {
        bool cv = (((reinterpret_cast<uintptr_t>(local_shared_f32) & 15u) == 0u) &&
                   ((col_desc.total_cols & 3u) == 0u));
        for (uint32_t owner = 0u; owner < mem.ranks; owner++) {
            uint32_t co = col_desc.col_offs[owner];
            uint32_t cc = col_desc.col_cnts[owner];
            sm_off4[owner] = co >> 2u;
            sm_cnt4[owner] = cc >> 2u;
            sm_end4[owner] = (co >> 2u) + (cc >> 2u);
            sm_dst4[owner] = reinterpret_cast<float4*>(
                mem.prefill_send + (uint64_t(pslot) * COMM_V5_MAX_RANKS + owner) * mem.prefill_peer_bytes);
            if ((co & 3u) != 0u || (cc & 3u) != 0u) cv = false;
        }
        sm_can_vec4 = cv ? 1u : 0u;
    }
    __syncthreads();

    if (sm_can_vec4 != 0u) {
        const uint32_t gid    = blockIdx.x * 256u + tid;
        const uint32_t stride = gridDim.x * 256u;
        const uint32_t tot_v4 = col_desc.total_cols >> 2u;
        const uint64_t all_v4 = uint64_t(chunk_rows) * uint64_t(tot_v4);
        const float4*  src4   = reinterpret_cast<const float4*>(local_shared_f32);
        for (uint64_t i4 = gid; i4 < all_v4; i4 += stride) {
            uint32_t r  = static_cast<uint32_t>(i4 / tot_v4);
            uint32_t c4 = static_cast<uint32_t>(i4 - uint64_t(r) * tot_v4);
            float4   v  = src4[i4];
            uint32_t own = 0u;
            for (uint32_t rk = 0u; rk < mem.ranks; rk++) {
                if (c4 >= sm_off4[rk] && c4 < sm_end4[rk]) { own = rk; break; }
            }
            sm_dst4[own][uint64_t(r) * sm_cnt4[own] + (c4 - sm_off4[own])] = v;
        }
    } else {
        for (uint32_t r = blockIdx.x; r < chunk_rows; r += gridDim.x) {
            const float* src_r = local_shared_f32 + uint64_t(r) * col_desc.total_cols;
            for (uint32_t owner = 0u; owner < mem.ranks; owner++) {
                const uint32_t c_off     = col_desc.col_offs[owner];
                const uint32_t c_cnt     = col_desc.col_cnts[owner];
                const uint32_t row_bytes = c_cnt * 4u;
                uint8_t* dst_slice = mem.prefill_send +
                    (uint64_t(pslot) * COMM_V5_MAX_RANKS + owner) * mem.prefill_peer_bytes;
                copy_bytes_cta(dst_slice + uint64_t(r) * row_bytes,
                               reinterpret_cast<const uint8_t*>(src_r + c_off), row_bytes, tid);
            }
        }
    }
    __syncthreads();

    const uint32_t gslot_sc = COMM_V5_DECODE_GSLOTS + pslot * 2u;
    if (tid == 0u) {
        uint32_t arrived = (gridDim.x == 1u)
            ? 0u
            : atomic_add_gpu_u32(ptr_cta_done_cnt(mem, gslot_sc), 1u);
        if (arrived + 1u == gridDim.x) {
            if (gridDim.x > 1u) *ptr_cta_done_cnt(mem, gslot_sc) = 0u;
            for (uint32_t p = 0u; p < mem.ranks; p++) {
                mem.ctl->pf_peer_bytes[pslot][p] = chunk_rows * col_desc.col_cnts[p] * 4u;
            }
            const uint64_t seq  = mem.ctl->prefill_slot_seq[pslot] + 1ull;
            mem.ctl->prefill_slot_seq[pslot] = seq;
            const uint64_t ridx = reserve_ring_idx(mem);
            if (!wait_ring_and_slot_credit(mem, ridx, false, 0u, 0ull)) return;
            CommV5WorkItem* wi = &mem.ctl->ring[ridx % COMM_V5_RING_CAP];
            wi->epoch      = mem.epoch;
            wi->seq        = seq;
            wi->layout_tag = make_prefill_layout_tag(COMM_V5_OP_PREFILL_COL_SCAT, chunk_rows, col_desc.total_cols, 4u);
            wi->op         = COMM_V5_OP_PREFILL_COL_SCAT;
            wi->slot       = pslot;
            wi->bytes      = chunk_rows * col_desc.col_cnts[mem.rank] * 4u;
            wi->flags      = 1u | (chunk_rows << 16u);
            wi->aux0       = col_desc.total_cols;
            wi->aux1       = 4u;
            mem.ctl->slot_last_seq[gslot_sc]       = seq;
            mem.ctl->slot_has_sent[gslot_sc]       = 1u;
            mem.ctl->prefill_pending_seq[pslot]    = seq;
            mem.ctl->prefill_pending_rows[pslot]   = chunk_rows;
            mem.ctl->prefill_pending_cols[pslot]   = col_desc.total_cols;
            mem.ctl->prefill_pending_ebytes[pslot] = 4u;
            mem.ctl->prefill_scatter_gen[pslot]    = target_gen;
            fence_sys();
            st_rel_gpu_u32(&mem.ctl->prefill_phase[pslot], PF_PHASE_SCATTER_SENT);
            st_rel_sys_u64(&wi->tag, ridx);
        }
    }
}

__global__ __launch_bounds__(256, 2)
void prefill_col_owner_reduce_f32_kernel(
    CommV5DevMem mem,
    CommV5ColSliceDesc col_desc,
    float* __restrict__ owner_out_f32,
    uint32_t chunk_rows,
    uint32_t pslot,
    uint32_t skip_wait = 0u)
{
    if (mem.loopback_mode != 0u || chunk_rows == 0u || pslot >= COMM_V5_PREFILL_SLOTS ||
        !col_validate_desc(col_desc, mem.ranks)) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) set_gpu_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    const uint32_t gslot_sc = COMM_V5_DECODE_GSLOTS + pslot * 2u;
    if (skip_wait != 0u) {
        if (!prefill_verify_1cta_wait_ready(mem, pslot, gslot_sc, PF_PHASE_RD_CLAIM,
                                            chunk_rows, col_desc.total_cols, 4u)) {
            return;
        }
    } else {
        if (!claim_prefill_phase(mem, pslot, PF_PHASE_SCATTER_SENT, PF_PHASE_RD_CLAIM, chunk_rows, col_desc.total_cols, 4u)) {
            return;
        }
        const uint64_t scatter_seq = mem.ctl->prefill_pending_seq[pslot];
        const uint64_t sc_tag      = make_prefill_layout_tag(COMM_V5_OP_PREFILL_COL_SCAT, chunk_rows, col_desc.total_cols, 4u);
        if (!multi_cta_wait_peers(mem, gslot_sc, scatter_seq, sc_tag, mem.active_rails, nullptr, 0u)) {
            return;
        }
    }

    const uint32_t my_cols = col_desc.col_cnts[mem.rank];
    const uint32_t elems   = chunk_rows * my_cols;
    const uint8_t* my_buf  = mem.prefill_send +
        (uint64_t(pslot) * COMM_V5_MAX_RANKS + mem.rank) * mem.prefill_peer_bytes;
    reduce_owner_rows_f32_body(mem, pslot, my_buf, elems, nullptr, owner_out_f32,
                               blockIdx.x * 256u + threadIdx.x, gridDim.x * 256u);
    prefill_finish_phase_idle(mem, pslot, gslot_sc, threadIdx.x);
}

// ============================================================================
// Breakthrough A Epilogue: Owner computes exact BF16(prefix + up + shared_owned)
//                          -> Bulk 1-phase up_proj AllGather into dst_prefix!
// ============================================================================
__global__ __launch_bounds__(256, 2)
void prefill_bulk_ag_up_residual_send_kernel(
    CommV5DevMem mem,
    CommV5ColSliceDesc col_desc,
    const __nv_bfloat16* __restrict__ local_up_bf16,
    const float* __restrict__ owner_shared_f32,
    const __nv_bfloat16* __restrict__ dst_prefix,
    uint32_t chunk_rows,
    uint32_t pslot)
{
    if (mem.loopback_mode != 0u || chunk_rows == 0u || pslot >= COMM_V5_PREFILL_SLOTS ||
        !col_validate_desc(col_desc, mem.ranks)) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) set_gpu_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    uint32_t max_cols = 0u;
    for (uint32_t r = 0u; r < mem.ranks; r++) {
        if (col_desc.col_cnts[r] > max_cols) max_cols = col_desc.col_cnts[r];
    }
    if (chunk_rows > 65535u || uint64_t(chunk_rows) * uint64_t(max_cols) * 2ull > uint64_t(mem.prefill_peer_bytes)) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) set_gpu_err(mem, COMM_V5_ERR_GPU_OVERFLOW);
        return;
    }

    uint64_t target_gen = 0ull;
    if (!prefill_claim_and_gate_send(mem, pslot, target_gen)) return;

    const uint32_t my_off   = col_desc.col_offs[mem.rank];
    const uint32_t my_cols  = col_desc.col_cnts[mem.rank];
    const uint32_t total_c  = col_desc.total_cols;
    const uint32_t gid      = blockIdx.x * 256u + threadIdx.x;
    const uint32_t stride   = gridDim.x * 256u;
    uint8_t* my_buf         = mem.prefill_send +
        (uint64_t(pslot) * COMM_V5_MAX_RANKS + mem.rank) * mem.prefill_peer_bytes;

    const bool vec2 = ((my_cols & 1u) == 0u) && ((total_c & 1u) == 0u) && ((my_off & 1u) == 0u) &&
                      (((reinterpret_cast<uintptr_t>(dst_prefix + my_off) |
                         reinterpret_cast<uintptr_t>(local_up_bf16)) & 3u) == 0u) &&
                      (owner_shared_f32 == nullptr || ((reinterpret_cast<uintptr_t>(owner_shared_f32) & 7u) == 0u));

    if (vec2) {
        const uint32_t u_pairs   = my_cols >> 1u;
        const uint32_t tot_pairs = chunk_rows * u_pairs;
        for (uint32_t i = gid; i < tot_pairs; i += stride) {
            uint32_t r  = i / u_pairs;
            uint32_t c2 = i - r * u_pairs;
            uint32_t c  = c2 * 2u;
            __nv_bfloat162 p2 = *reinterpret_cast<const __nv_bfloat162*>(dst_prefix + uint64_t(r) * total_c + my_off + c);
            __nv_bfloat162 u2 = *reinterpret_cast<const __nv_bfloat162*>(local_up_bf16 + uint64_t(r) * my_cols + c);
            float2 s2 = owner_shared_f32
                ? *reinterpret_cast<const float2*>(owner_shared_f32 + uint64_t(r) * my_cols + c)
                : make_float2(0.0f, 0.0f);
            float y0 = __bfloat162float(p2.x) + __bfloat162float(u2.x) + s2.x;
            float y1 = __bfloat162float(p2.y) + __bfloat162float(u2.y) + s2.y;
            reinterpret_cast<uint32_t*>(my_buf)[i] = f32x2_to_bf16x2_bits(y0, y1);
        }
    } else {
        const uint32_t tot = chunk_rows * my_cols;
        __nv_bfloat16* dst_b = reinterpret_cast<__nv_bfloat16*>(my_buf);
        for (uint32_t i = gid; i < tot; i += stride) {
            uint32_t r = i / my_cols;
            uint32_t c = i - r * my_cols;
            float p = __bfloat162float(dst_prefix[uint64_t(r) * total_c + my_off + c]);
            float u = __bfloat162float(local_up_bf16[i]);
            float s = owner_shared_f32 ? owner_shared_f32[i] : 0.0f;
            dst_b[i] = __float2bfloat16_rn(p + u + s);
        }
    }
    __syncthreads();

    const uint32_t gslot_ga = COMM_V5_DECODE_GSLOTS + pslot * 2u + 1u;
    const uint32_t my_bytes = chunk_rows * my_cols * 2u;
    const uint64_t tag      = make_prefill_layout_tag(COMM_V5_OP_ALLGATHER_BULK, chunk_rows, total_c, 2u);
    prefill_publish_work_last_cta(
        mem, pslot, gslot_ga, gslot_ga, COMM_V5_OP_ALLGATHER_BULK,
        chunk_rows, total_c, 2u,
        my_bytes, total_c, 2u, tag,
        PF_PHASE_GATHER_SENT, target_gen, false, 0u, 0ull);
}

__global__ __launch_bounds__(256, 2)
void prefill_bulk_ag_up_residual_wait_kernel(
    CommV5DevMem mem,
    CommV5ColSliceDesc col_desc,
    __nv_bfloat16* __restrict__ dst_prefix,
    uint32_t chunk_rows,
    uint32_t pslot)
{
    if (mem.loopback_mode != 0u || chunk_rows == 0u || pslot >= COMM_V5_PREFILL_SLOTS ||
        !col_validate_desc(col_desc, mem.ranks)) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) set_gpu_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    if (!claim_prefill_phase(mem, pslot, PF_PHASE_GATHER_SENT, PF_PHASE_GA_CLAIM, chunk_rows, col_desc.total_cols, 2u)) {
        return;
    }

    const uint32_t gslot_ga   = COMM_V5_DECODE_GSLOTS + pslot * 2u + 1u;
    const uint64_t gather_seq = mem.ctl->prefill_pending_seq[pslot];
    const uint64_t ga_tag     = make_prefill_layout_tag(COMM_V5_OP_ALLGATHER_BULK, chunk_rows, col_desc.total_cols, 2u);

    if (!multi_cta_wait_peers(mem, gslot_ga, gather_seq, ga_tag, mem.active_rails, nullptr, 0u)) {
        return;
    }

    const uint32_t tid     = threadIdx.x;
    const uint32_t total_c = col_desc.total_cols;
    const uint8_t* self_p  = mem.prefill_send +
        (uint64_t(pslot) * COMM_V5_MAX_RANKS + mem.rank) * mem.prefill_peer_bytes;

    __shared__ uint32_t sm_off4[COMM_V5_MAX_RANKS], sm_end4[COMM_V5_MAX_RANKS], sm_cnt4[COMM_V5_MAX_RANKS];
    __shared__ const uint4* sm_src4[COMM_V5_MAX_RANKS];
    __shared__ uint32_t     sm_can_vec8;
    if (tid == 0u) {
        bool cv = (((reinterpret_cast<uintptr_t>(dst_prefix) & 15u) == 0u) && ((total_c & 7u) == 0u));
        for (uint32_t owner = 0u; owner < mem.ranks; owner++) {
            uint32_t oo = col_desc.col_offs[owner];
            uint32_t oc = col_desc.col_cnts[owner];
            sm_off4[owner] = oo >> 3u;
            sm_cnt4[owner] = oc >> 3u;
            sm_end4[owner] = (oo >> 3u) + (oc >> 3u);
            sm_src4[owner] = reinterpret_cast<const uint4*>((owner == mem.rank)
                ? self_p
                : (mem.prefill_recv + (uint64_t(pslot * 2u + 1u) * COMM_V5_MAX_RANKS + owner) * mem.prefill_peer_bytes));
            if ((oo & 7u) != 0u || (oc & 7u) != 0u) cv = false;
        }
        sm_can_vec8 = cv ? 1u : 0u;
    }
    __syncthreads();

    if (sm_can_vec8 != 0u) {
        const uint32_t gid    = blockIdx.x * 256u + tid;
        const uint32_t stride = gridDim.x * 256u;
        const uint32_t tot_v4 = total_c >> 3u;
        const uint64_t all_v4 = uint64_t(chunk_rows) * uint64_t(tot_v4);
        uint4* dst4 = reinterpret_cast<uint4*>(dst_prefix);
        for (uint64_t i4 = gid; i4 < all_v4; i4 += stride) {
            uint32_t r  = static_cast<uint32_t>(i4 / tot_v4);
            uint32_t c4 = static_cast<uint32_t>(i4 - uint64_t(r) * tot_v4);
            uint32_t own = 0u;
            for (uint32_t rk = 0u; rk < mem.ranks; rk++) {
                if (c4 >= sm_off4[rk] && c4 < sm_end4[rk]) { own = rk; break; }
            }
            dst4[i4] = sm_src4[own][uint64_t(r) * sm_cnt4[own] + (c4 - sm_off4[own])];
        }
    } else {
        for (uint32_t r = blockIdx.x; r < chunk_rows; r += gridDim.x) {
            __nv_bfloat16* dst_r = dst_prefix + uint64_t(r) * total_c;
            for (uint32_t owner = 0u; owner < mem.ranks; owner++) {
                const uint32_t o_off     = col_desc.col_offs[owner];
                const uint32_t o_cnt     = col_desc.col_cnts[owner];
                const uint32_t row_bytes = o_cnt * 2u;
                const uint8_t* src_slice = reinterpret_cast<const uint8_t*>(sm_src4[owner]);
                copy_bytes_cta(reinterpret_cast<uint8_t*>(dst_r + o_off),
                               src_slice + uint64_t(r) * row_bytes, row_bytes, tid);
            }
        }
    }
    prefill_finish_phase_idle(mem, pslot, gslot_ga, tid);
}

// ============================================================================
// Breakthrough B (Routed 3584 cols): Owner-Reduce Only -> Owner NormQuant -> MXFP8 Gather
// ============================================================================
__global__ __launch_bounds__(256, 2)
void prefill_owner_reduce_only_f32_kernel(
    CommV5DevMem mem,
    float* __restrict__ owner_out_f32,
    uint32_t chunk_rows,
    uint32_t cols,
    uint32_t pslot)
{
    if (mem.loopback_mode != 0u || chunk_rows == 0u || cols == 0u || pslot >= COMM_V5_PREFILL_SLOTS) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) set_gpu_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    if (!claim_prefill_phase(mem, pslot, PF_PHASE_SCATTER_SENT, PF_PHASE_RD_CLAIM, chunk_rows, cols, 4u)) return;

    const uint32_t gslot_sc    = COMM_V5_DECODE_GSLOTS + pslot * 2u;
    const uint64_t scatter_seq = mem.ctl->prefill_pending_seq[pslot];
    const uint64_t sc_tag      = make_prefill_layout_tag(COMM_V5_OP_PREFILL_SCATTER, chunk_rows, cols, 4u);

    if (!multi_cta_wait_peers(mem, gslot_sc, scatter_seq, sc_tag, mem.active_rails, nullptr, 0u)) {
        return;
    }

    const uint32_t my_rows = dev_owner_rows(mem.rank, chunk_rows, mem.ranks);
    const uint32_t elems   = my_rows * cols;
    const uint8_t* my_buf  = mem.prefill_send +
        (uint64_t(pslot) * COMM_V5_MAX_RANKS + mem.rank) * mem.prefill_peer_bytes;
    if (elems > 0u && owner_out_f32 != nullptr) {
        reduce_owner_rows_f32_body(mem, pslot, my_buf, elems, nullptr, owner_out_f32,
                                   blockIdx.x * 256u + threadIdx.x, gridDim.x * 256u);
    }
    prefill_finish_phase_idle(mem, pslot, gslot_sc, threadIdx.x);
}

// ============================================================================
// Column-Sliced Row-Owner FP32 Scatter & Exact 0..ranks-1 Owner Reduce
// ============================================================================
static constexpr uint32_t PF_TAG_ROW_COL_SCAT_F32 = 0x5Cu;

__global__ __launch_bounds__(256, 2)
void prefill_row_col_scatter_send_f32_kernel(
    CommV5DevMem mem,
    const float* __restrict__ local_in,
    uint32_t total_rows,
    uint32_t total_cols,
    uint32_t col_off,
    uint32_t slice_cols,
    uint32_t pslot)
{
    if (mem.loopback_mode != 0u || !local_in ||
        total_rows == 0u || total_rows > 0xFFFFu ||
        total_cols == 0u || slice_cols == 0u ||
        col_off > 0xFFFFu || slice_cols > 0xFFFFu ||
        uint64_t(col_off) + uint64_t(slice_cols) > uint64_t(total_cols) ||
        pslot >= COMM_V5_PREFILL_SLOTS) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) set_gpu_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    const uint64_t row_bytes64 = uint64_t(slice_cols) * 4ull;
    const uint32_t max_o_rows  = dev_owner_rows(0u, total_rows, mem.ranks);
    if (row_bytes64 > uint64_t(mem.prefill_peer_bytes) ||
        uint64_t(max_o_rows) * row_bytes64 > uint64_t(mem.prefill_peer_bytes)) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) set_gpu_err(mem, COMM_V5_ERR_GPU_OVERFLOW);
        return;
    }
    const uint32_t row_bytes = static_cast<uint32_t>(row_bytes64);

    uint64_t target_gen = 0ull;
    if (!prefill_claim_and_gate_send(mem, pslot, target_gen)) return;

    const uint32_t tid      = threadIdx.x;
    const bool     can_vec4 = (((reinterpret_cast<uintptr_t>(local_in) & 15u) == 0u) &&
                               ((total_cols & 3u) == 0u) &&
                               ((col_off & 3u) == 0u) &&
                               ((slice_cols & 3u) == 0u));

    if (can_vec4) {
        const uint32_t gid      = blockIdx.x * 256u + tid;
        const uint32_t stride   = gridDim.x * 256u;
        const uint32_t slice_v4 = slice_cols >> 2u;
        const uint32_t total_v4 = total_cols >> 2u;
        const uint32_t off_v4   = col_off >> 2u;
        const float4*  src4     = reinterpret_cast<const float4*>(local_in);
        for (uint32_t owner = 0u; owner < mem.ranks; owner++) {
            const uint32_t r0 = dev_owner_begin(owner, total_rows, mem.ranks);
            const uint32_t rc = dev_owner_rows(owner, total_rows, mem.ranks);
            if (rc == 0u) continue;
            float4* dst4 = reinterpret_cast<float4*>(
                mem.prefill_send + (uint64_t(pslot) * COMM_V5_MAX_RANKS + owner) * mem.prefill_peer_bytes);
            const uint32_t owner_v4 = rc * slice_v4;
            for (uint32_t i4 = gid; i4 < owner_v4; i4 += stride) {
                const uint32_t lr = i4 / slice_v4;
                const uint32_t c4 = i4 - lr * slice_v4;
                dst4[i4] = src4[uint64_t(r0 + lr) * total_v4 + off_v4 + c4];
            }
        }
    } else {
        for (uint32_t owner = 0u; owner < mem.ranks; owner++) {
            const uint32_t r0 = dev_owner_begin(owner, total_rows, mem.ranks);
            const uint32_t rc = dev_owner_rows(owner, total_rows, mem.ranks);
            if (rc == 0u) continue;
            uint8_t* dst_slice = mem.prefill_send +
                (uint64_t(pslot) * COMM_V5_MAX_RANKS + owner) * mem.prefill_peer_bytes;
            for (uint32_t lr = blockIdx.x; lr < rc; lr += gridDim.x) {
                const uint8_t* src_row = reinterpret_cast<const uint8_t*>(
                    local_in + uint64_t(r0 + lr) * total_cols + col_off);
                uint8_t* dst_row = dst_slice + uint64_t(lr) * row_bytes;
                copy_bytes_cta(dst_row, src_row, row_bytes, tid);
            }
        }
    }
    __syncthreads();

    const uint32_t gslot_sc       = COMM_V5_DECODE_GSLOTS + pslot * 2u;
    const uint32_t col_key        = (col_off << 16u) | (slice_cols & 0xFFFFu);
    const uint32_t pending_ebytes = (col_off << 16u) | 4u;
    const uint64_t tag            = make_prefill_layout_tag(PF_TAG_ROW_COL_SCAT_F32, total_rows, col_key, total_cols);
    prefill_publish_work_last_cta(
        mem, pslot, gslot_sc, gslot_sc, COMM_V5_OP_PREFILL_SCATTER,
        total_rows, slice_cols, pending_ebytes,
        row_bytes, col_key, total_cols, tag,
        PF_PHASE_SCATTER_SENT, target_gen, false, 0u, 0ull);
}

// Fused MoE Down finalize + row/column-sliced scatter send. Same claim, staging layout, tag and publish as
// prefill_row_col_scatter_send_f32_kernel, but the payload is finalized from the Q14.17 accumulator
// (kimi::finalize_down_q14) instead of copied from an FP32 buffer, so owner_reduce_f32 is unchanged and
// the received bytes are identical to the in-place finalize + FP32 scatter path.
__global__ __launch_bounds__(256, 2)
void prefill_postwht_scatter_send_kernel(
    CommV5DevMem mem,
    const int32_t* __restrict__ accum_q14,
    const uint32_t* __restrict__ sign_ok,
    const uint32_t* __restrict__ sign_mask,
    uint32_t total_rows,
    uint32_t total_cols,
    uint32_t col_off,
    uint32_t slice_cols,
    uint32_t discard_accum,
    uint32_t pslot)
{
    if (mem.loopback_mode != 0u || !accum_q14 || !sign_ok || !sign_mask ||
        total_rows == 0u || total_rows > 0xFFFFu ||
        total_cols == 0u || slice_cols == 0u || ((total_cols | col_off | slice_cols) & 127u) != 0u ||
        col_off > 0xFFFFu || slice_cols > 0xFFFFu ||
        uint64_t(col_off) + uint64_t(slice_cols) > uint64_t(total_cols) ||
        pslot >= COMM_V5_PREFILL_SLOTS) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) set_gpu_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    const uint64_t row_bytes64 = uint64_t(slice_cols) * 4ull;
    const uint32_t max_o_rows  = dev_owner_rows(0u, total_rows, mem.ranks);
    if (uint64_t(max_o_rows) * row_bytes64 > uint64_t(mem.prefill_peer_bytes)) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) set_gpu_err(mem, COMM_V5_ERR_GPU_OVERFLOW);
        return;
    }
    const uint32_t row_bytes = static_cast<uint32_t>(row_bytes64);

    uint64_t target_gen = 0ull;
    if (!prefill_claim_and_gate_send(mem, pslot, target_gen)) return;

    kimi::PostWhtPackArgs a{};
    a.accum       = accum_q14;
    a.dst         = mem.prefill_send + uint64_t(pslot) * COMM_V5_MAX_RANKS * mem.prefill_peer_bytes;
    a.peer_stride = mem.prefill_peer_bytes;
    a.sign_mask   = (*sign_ok != 0u) ? sign_mask : nullptr;  // grid-uniform: written before this launch
    a.rows        = total_rows;
    a.total_cols  = total_cols;
    a.col_off     = col_off;
    a.slice_cols  = slice_cols;
    a.ranks       = mem.ranks;
    a.discard     = discard_accum;
    kimi::postwht_pack_rows<4u>(a, blockIdx.x * 8u + (threadIdx.x >> 5u), gridDim.x * 8u);
    __syncthreads();

    const uint32_t gslot_sc       = COMM_V5_DECODE_GSLOTS + pslot * 2u;
    const uint32_t col_key        = (col_off << 16u) | (slice_cols & 0xFFFFu);
    const uint32_t pending_ebytes = (col_off << 16u) | 4u;
    const uint64_t tag            = make_prefill_layout_tag(PF_TAG_ROW_COL_SCAT_F32, total_rows, col_key, total_cols);
    prefill_publish_work_last_cta(
        mem, pslot, gslot_sc, gslot_sc, COMM_V5_OP_PREFILL_SCATTER,
        total_rows, slice_cols, pending_ebytes,
        row_bytes, col_key, total_cols, tag,
        PF_PHASE_SCATTER_SENT, target_gen, false, 0u, 0ull);
}

__global__ __launch_bounds__(256, 2)
void prefill_row_col_owner_reduce_f32_kernel(
    CommV5DevMem mem,
    float* __restrict__ owner_out_f32,
    uint32_t total_rows,
    uint32_t total_cols,
    uint32_t col_off,
    uint32_t slice_cols,
    uint32_t pslot,
    uint32_t skip_wait = 0u)
{
    if (mem.loopback_mode != 0u ||
        total_rows == 0u || total_rows > 0xFFFFu ||
        total_cols == 0u || slice_cols == 0u ||
        col_off > 0xFFFFu || slice_cols > 0xFFFFu ||
        uint64_t(col_off) + uint64_t(slice_cols) > uint64_t(total_cols) ||
        pslot >= COMM_V5_PREFILL_SLOTS) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) set_gpu_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    const uint64_t row_bytes64 = uint64_t(slice_cols) * 4ull;
    const uint32_t max_o_rows  = dev_owner_rows(0u, total_rows, mem.ranks);
    if (row_bytes64 > uint64_t(mem.prefill_peer_bytes) ||
        uint64_t(max_o_rows) * row_bytes64 > uint64_t(mem.prefill_peer_bytes)) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) set_gpu_err(mem, COMM_V5_ERR_GPU_OVERFLOW);
        return;
    }
    const uint32_t my_rows = dev_owner_rows(mem.rank, total_rows, mem.ranks);
    if (my_rows > 0u && owner_out_f32 == nullptr) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) set_gpu_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }

    const uint32_t gslot_sc       = COMM_V5_DECODE_GSLOTS + pslot * 2u;
    const uint32_t col_key        = (col_off << 16u) | (slice_cols & 0xFFFFu);
    const uint32_t pending_ebytes = (col_off << 16u) | 4u;
    if (skip_wait != 0u) {
        if (!prefill_verify_1cta_wait_ready(mem, pslot, gslot_sc, PF_PHASE_RD_CLAIM,
                                            total_rows, slice_cols, pending_ebytes)) {
            return;
        }
    } else {
        if (!claim_prefill_phase(mem, pslot, PF_PHASE_SCATTER_SENT, PF_PHASE_RD_CLAIM,
                                 total_rows, slice_cols, pending_ebytes)) {
            return;
        }
        const uint64_t scatter_seq = mem.ctl->prefill_pending_seq[pslot];
        const uint64_t sc_tag      = make_prefill_layout_tag(PF_TAG_ROW_COL_SCAT_F32, total_rows, col_key, total_cols);
        if (!multi_cta_wait_peers(mem, gslot_sc, scatter_seq, sc_tag, mem.active_rails, nullptr, 0u)) {
            return;
        }
    }

    if (my_rows > 0u) {
        const uint32_t gid    = blockIdx.x * 256u + threadIdx.x;
        const uint32_t stride = gridDim.x * 256u;
        const uint8_t* my_buf = mem.prefill_send +
            (uint64_t(pslot) * COMM_V5_MAX_RANKS + mem.rank) * mem.prefill_peer_bytes;
        const bool can_vec4 = (((reinterpret_cast<uintptr_t>(owner_out_f32) & 15u) == 0u) &&
                               ((total_cols & 3u) == 0u) &&
                               ((col_off & 3u) == 0u) &&
                               ((slice_cols & 3u) == 0u));

        if (can_vec4) {
            const uint32_t slice_v4 = slice_cols >> 2u;
            const uint32_t total_v4 = total_cols >> 2u;
            const uint32_t off_v4   = col_off >> 2u;
            const uint32_t n_v4     = my_rows * slice_v4;
            float4*        out_f4   = reinterpret_cast<float4*>(owner_out_f32);
            if (mem.ranks == 6u) {
                auto rx_p = [&](uint32_t r) -> const float4* {
                    return reinterpret_cast<const float4*>((r == mem.rank)
                        ? my_buf
                        : (mem.prefill_recv + (uint64_t(pslot * 2u) * COMM_V5_MAX_RANKS + r) * mem.prefill_peer_bytes));
                };
                const float4* p0 = rx_p(0u); const float4* p1 = rx_p(1u); const float4* p2 = rx_p(2u);
                const float4* p3 = rx_p(3u); const float4* p4 = rx_p(4u); const float4* p5 = rx_p(5u);
                for (uint32_t i = gid; i < n_v4; i += stride) {
                    const uint32_t lr = i / slice_v4;
                    const uint32_t c4 = i - lr * slice_v4;
                    float4 v0 = p0[i], v1 = p1[i], v2 = p2[i], v3 = p3[i], v4 = p4[i], v5 = p5[i];
                    float4 acc;
                    acc.x = (((((0.f + v0.x) + v1.x) + v2.x) + v3.x) + v4.x) + v5.x;
                    acc.y = (((((0.f + v0.y) + v1.y) + v2.y) + v3.y) + v4.y) + v5.y;
                    acc.z = (((((0.f + v0.z) + v1.z) + v2.z) + v3.z) + v4.z) + v5.z;
                    acc.w = (((((0.f + v0.w) + v1.w) + v2.w) + v3.w) + v4.w) + v5.w;
                    out_f4[uint64_t(lr) * total_v4 + off_v4 + c4] = acc;
                }
            } else {
                for (uint32_t i = gid; i < n_v4; i += stride) {
                    const uint32_t lr = i / slice_v4;
                    const uint32_t c4 = i - lr * slice_v4;
                    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
                    for (uint32_t r = 0u; r < mem.ranks; r++) {
                        const uint8_t* rp = (r == mem.rank)
                            ? my_buf
                            : (mem.prefill_recv + (uint64_t(pslot * 2u) * COMM_V5_MAX_RANKS + r) * mem.prefill_peer_bytes);
                        float4 v = reinterpret_cast<const float4*>(rp)[i];
                        acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
                    }
                    out_f4[uint64_t(lr) * total_v4 + off_v4 + c4] = acc;
                }
            }
        } else {
            const uint32_t elems = my_rows * slice_cols;
            if (mem.ranks == 6u) {
                auto rx_p = [&](uint32_t r) -> const float* {
                    return reinterpret_cast<const float*>((r == mem.rank)
                        ? my_buf
                        : (mem.prefill_recv + (uint64_t(pslot * 2u) * COMM_V5_MAX_RANKS + r) * mem.prefill_peer_bytes));
                };
                const float* p0 = rx_p(0u); const float* p1 = rx_p(1u); const float* p2 = rx_p(2u);
                const float* p3 = rx_p(3u); const float* p4 = rx_p(4u); const float* p5 = rx_p(5u);
                for (uint32_t i = gid; i < elems; i += stride) {
                    const uint32_t lr = i / slice_cols;
                    const uint32_t c  = i - lr * slice_cols;
                    float acc = (((((0.f + p0[i]) + p1[i]) + p2[i]) + p3[i]) + p4[i]) + p5[i];
                    owner_out_f32[uint64_t(lr) * total_cols + col_off + c] = acc;
                }
            } else {
                for (uint32_t i = gid; i < elems; i += stride) {
                    const uint32_t lr = i / slice_cols;
                    const uint32_t c  = i - lr * slice_cols;
                    float acc = 0.0f;
                    for (uint32_t r = 0u; r < mem.ranks; r++) {
                        const uint8_t* rp = (r == mem.rank)
                            ? my_buf
                            : (mem.prefill_recv + (uint64_t(pslot * 2u) * COMM_V5_MAX_RANKS + r) * mem.prefill_peer_bytes);
                        acc += reinterpret_cast<const float*>(rp)[i];
                    }
                    owner_out_f32[uint64_t(lr) * total_cols + col_off + c] = acc;
                }
            }
        }
    }
    prefill_finish_phase_idle(mem, pslot, gslot_sc, threadIdx.x);
}

__global__ __launch_bounds__(256, 2)
void prefill_routed_mxfp8_gather_send_kernel(
    CommV5DevMem mem,
    const uint8_t* __restrict__ owner_fp8,
    const uint8_t* __restrict__ owner_sc,
    uint32_t chunk_rows,
    uint32_t cols,
    uint32_t pslot)
{
    if (mem.loopback_mode != 0u || chunk_rows == 0u || cols == 0u || (cols & 31u) != 0u ||
        pslot >= COMM_V5_PREFILL_SLOTS) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) set_gpu_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    const uint64_t sc_cols64   = uint64_t(cols >> 5u);
    const uint64_t row_bytes64 = uint64_t(cols) + sc_cols64;
    const uint32_t max_orows   = dev_owner_rows(0u, chunk_rows, mem.ranks);
    if (chunk_rows > 65535u || row_bytes64 > uint64_t(mem.prefill_peer_bytes) ||
        uint64_t(max_orows) * row_bytes64 > uint64_t(mem.prefill_peer_bytes)) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) set_gpu_err(mem, COMM_V5_ERR_GPU_OVERFLOW);
        return;
    }
    const uint32_t sc_cols   = static_cast<uint32_t>(sc_cols64);
    const uint32_t row_bytes = static_cast<uint32_t>(row_bytes64);

    uint64_t target_gen = 0ull;
    if (!prefill_claim_and_gate_send(mem, pslot, target_gen)) return;

    const uint32_t tid     = threadIdx.x;
    const uint32_t my_rows = dev_owner_rows(mem.rank, chunk_rows, mem.ranks);
    uint8_t* my_buf        = mem.prefill_send +
        (uint64_t(pslot) * COMM_V5_MAX_RANKS + mem.rank) * mem.prefill_peer_bytes;

    for (uint32_t lr = blockIdx.x; lr < my_rows; lr += gridDim.x) {
        uint8_t* dst = my_buf + uint64_t(lr) * row_bytes;
        copy_bytes_cta(dst,           owner_fp8 + uint64_t(lr) * cols,    cols,    tid);
        copy_bytes_cta(dst + cols,    owner_sc  + uint64_t(lr) * sc_cols, sc_cols, tid);
    }
    __syncthreads();

    const uint32_t gslot_ga = COMM_V5_DECODE_GSLOTS + pslot * 2u + 1u;
    const uint64_t ga_tag   = make_prefill_layout_tag(COMM_V5_OP_PREFILL_GATHER, chunk_rows, cols, row_bytes);
    prefill_publish_work_last_cta(
        mem, pslot, gslot_ga, gslot_ga, COMM_V5_OP_PREFILL_GATHER,
        chunk_rows, cols, row_bytes,
        row_bytes, cols, row_bytes, ga_tag,
        PF_PHASE_GATHER_SENT, target_gen, false, 0u, 0ull);
}

__global__ __launch_bounds__(256, 2)
void prefill_routed_mxfp8_gather_wait_kernel(
    CommV5DevMem mem,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_sc,
    uint32_t chunk_rows,
    uint32_t cols,
    uint32_t pslot)
{
    if (mem.loopback_mode != 0u || chunk_rows == 0u || cols == 0u || (cols & 31u) != 0u ||
        pslot >= COMM_V5_PREFILL_SLOTS) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) set_gpu_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    const uint64_t sc_cols64   = uint64_t(cols >> 5u);
    const uint64_t row_bytes64 = uint64_t(cols) + sc_cols64;
    if (row_bytes64 > uint64_t(mem.prefill_peer_bytes)) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) set_gpu_err(mem, COMM_V5_ERR_GPU_OVERFLOW);
        return;
    }
    const uint32_t sc_cols   = static_cast<uint32_t>(sc_cols64);
    const uint32_t row_bytes = static_cast<uint32_t>(row_bytes64);
    if (!claim_prefill_phase(mem, pslot, PF_PHASE_GATHER_SENT, PF_PHASE_GA_CLAIM, chunk_rows, cols, row_bytes)) {
        return;
    }

    const uint32_t gslot_ga   = COMM_V5_DECODE_GSLOTS + pslot * 2u + 1u;
    const uint64_t gather_seq = mem.ctl->prefill_pending_seq[pslot];
    const uint64_t ga_tag     = make_prefill_layout_tag(COMM_V5_OP_PREFILL_GATHER, chunk_rows, cols, row_bytes);

    if (!multi_cta_wait_peers(mem, gslot_ga, gather_seq, ga_tag, mem.active_rails, nullptr, 0u)) {
        return;
    }

    const uint32_t tid = threadIdx.x;
    for (uint32_t owner = 0u; owner < mem.ranks; owner++) {
        const uint32_t r0 = dev_owner_begin(owner, chunk_rows, mem.ranks);
        const uint32_t rc = dev_owner_rows(owner, chunk_rows, mem.ranks);
        const uint8_t* src_slice = (owner == mem.rank)
            ? (mem.prefill_send + (uint64_t(pslot) * COMM_V5_MAX_RANKS + mem.rank) * mem.prefill_peer_bytes)
            : (mem.prefill_recv + (uint64_t(pslot * 2u + 1u) * COMM_V5_MAX_RANKS + owner) * mem.prefill_peer_bytes);
        for (uint32_t lr = blockIdx.x; lr < rc; lr += gridDim.x) {
            const uint8_t* src_row = src_slice + uint64_t(lr) * row_bytes;
            copy_bytes_cta(out_fp8 + uint64_t(r0 + lr) * cols,    src_row,        cols,    tid);
            copy_bytes_cta(out_sc  + uint64_t(r0 + lr) * sc_cols, src_row + cols, sc_cols, tid);
        }
    }
    prefill_finish_phase_idle(mem, pslot, gslot_ga, tid);
}

// ============================================================================
// Sequence-Parallel Prefill Collectives (Bit-Exact 1/6 Bank)
//   1) SP BF16 ReduceScatter + Fused Residual Add (COMM_V5_OP_PREFILL_COL_SCAT, phase 0)
//   2) SP MXFP8+UE8M0 AllGather                   (COMM_V5_OP_ALLGATHER_BULK, phase 1)
//   3) SP BF16 (+ optional MXFP8) AllGather       (COMM_V5_OP_ALLGATHER_BULK, phase 1)
//   4) SP Single-Row MXFP8 Broadcast (lm_head)    (COMM_V5_OP_ALLGATHER_BULK, phase 1)
//   5) SP Up All-to-All + Exact (p+u)+s Residual  (COMM_V5_OP_PREFILL_COL_SCAT, phase 0)
// ============================================================================

__global__ __launch_bounds__(256, 2)
void prefill_sp_rs_send_bf16_kernel(
    CommV5DevMem mem,
    const __nv_bfloat16* __restrict__ local_in,
    uint32_t total_rows,
    uint32_t cols,
    uint32_t slice_off,
    uint32_t slice_cap,
    uint32_t pslot)
{
    if (mem.loopback_mode != 0u || total_rows == 0u || cols == 0u || slice_cap == 0u ||
        pslot >= COMM_V5_PREFILL_SLOTS) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) set_gpu_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    const uint64_t row_bytes64 = uint64_t(cols) * 2ull;
    if (total_rows > 65535u || slice_off > 65535u || slice_cap > 65535u ||
        row_bytes64 > uint64_t(mem.prefill_peer_bytes) ||
        uint64_t(slice_cap) * row_bytes64 > uint64_t(mem.prefill_peer_bytes)) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) set_gpu_err(mem, COMM_V5_ERR_GPU_OVERFLOW);
        return;
    }

    uint64_t target_gen = 0ull;
    if (!prefill_claim_and_gate_send(mem, pslot, target_gen)) return;

    const uint32_t tid       = threadIdx.x;
    const uint32_t row_bytes = static_cast<uint32_t>(row_bytes64);
    for (uint32_t owner = 0u; owner < mem.ranks; owner++) {
        const uint32_t own_beg = dev_owner_begin(owner, total_rows, mem.ranks);
        const uint32_t own_tot = dev_owner_rows(owner, total_rows, mem.ranks);
        const uint32_t cnt     = (own_tot > slice_off) ? min(slice_cap, own_tot - slice_off) : 0u;
        if (cnt == 0u) continue;
        uint8_t* dst_slice = mem.prefill_send +
            (uint64_t(pslot) * COMM_V5_MAX_RANKS + owner) * mem.prefill_peer_bytes;
        for (uint32_t lr = blockIdx.x; lr < cnt; lr += gridDim.x) {
            const uint8_t* src_row = reinterpret_cast<const uint8_t*>(
                local_in + uint64_t(own_beg + slice_off + lr) * cols);
            copy_bytes_cta(dst_slice + uint64_t(lr) * row_bytes, src_row, row_bytes, tid);
        }
    }
    __syncthreads();

    const uint32_t gslot_sc  = COMM_V5_DECODE_GSLOTS + pslot * 2u;
    const uint32_t slice_key = (slice_off << 16u) | (slice_cap & 0xFFFFu);
    if (tid == 0u) {
        uint32_t arrived = (gridDim.x == 1u)
            ? 0u
            : atomic_add_gpu_u32(ptr_cta_done_cnt(mem, gslot_sc), 1u);
        if (arrived + 1u == gridDim.x) {
            if (gridDim.x > 1u) *ptr_cta_done_cnt(mem, gslot_sc) = 0u;
            for (uint32_t p = 0u; p < mem.ranks; p++) {
                uint32_t ptot = dev_owner_rows(p, total_rows, mem.ranks);
                uint32_t pcnt = (ptot > slice_off) ? min(slice_cap, ptot - slice_off) : 0u;
                mem.ctl->pf_peer_bytes[pslot][p] = pcnt * row_bytes;
            }
            const uint64_t seq  = mem.ctl->prefill_slot_seq[pslot] + 1ull;
            mem.ctl->prefill_slot_seq[pslot] = seq;
            const uint64_t ridx = reserve_ring_idx(mem);
            if (!wait_ring_and_slot_credit(mem, ridx, false, 0u, 0ull)) return;
            CommV5WorkItem* wi = &mem.ctl->ring[ridx % COMM_V5_RING_CAP];
            wi->epoch      = mem.epoch;
            wi->seq        = seq;
            wi->layout_tag = make_prefill_layout_tag(0x51u, total_rows, slice_key, cols);
            wi->op         = COMM_V5_OP_PREFILL_COL_SCAT;
            wi->slot       = pslot;
            wi->bytes      = mem.ctl->pf_peer_bytes[pslot][mem.rank];
            wi->flags      = 1u | (total_rows << 16u);
            wi->aux0       = cols;
            wi->aux1       = slice_key;
            mem.ctl->slot_last_seq[gslot_sc]       = seq;
            mem.ctl->slot_has_sent[gslot_sc]       = 1u;
            mem.ctl->prefill_pending_seq[pslot]    = seq;
            mem.ctl->prefill_pending_rows[pslot]   = total_rows;
            mem.ctl->prefill_pending_cols[pslot]   = cols;
            mem.ctl->prefill_pending_ebytes[pslot] = slice_key;
            mem.ctl->prefill_scatter_gen[pslot]    = target_gen;
            fence_sys();
            st_rel_gpu_u32(&mem.ctl->prefill_phase[pslot], PF_PHASE_SCATTER_SENT);
            st_rel_sys_u64(&wi->tag, ridx);
        }
    }
}

__device__ __forceinline__ uint32_t bf16x2_add_exact(uint32_t cur_bits, uint32_t ar_bits) {
    float c0 = 0.f, c1 = 0.f;
    bf16x2_bits_accum(cur_bits, c0, c1);
    bf16x2_bits_accum(ar_bits,  c0, c1);
    return f32x2_to_bf16x2_bits(c0, c1);
}

__global__ __launch_bounds__(256, 2)
void prefill_sp_rs_reduce_add_bf16_kernel(
    CommV5DevMem mem,
    __nv_bfloat16* __restrict__ dst_prefix_sp,
    uint32_t total_rows,
    uint32_t cols,
    uint32_t slice_off,
    uint32_t slice_cap,
    uint32_t pslot,
    uint32_t skip_wait = 0u)
{
    if (mem.loopback_mode != 0u || total_rows == 0u || cols == 0u || slice_cap == 0u ||
        pslot >= COMM_V5_PREFILL_SLOTS) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) set_gpu_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    const uint32_t slice_key = (slice_off << 16u) | (slice_cap & 0xFFFFu);
    const uint32_t gslot_sc  = COMM_V5_DECODE_GSLOTS + pslot * 2u;
    if (skip_wait != 0u) {
        if (!prefill_verify_1cta_wait_ready(mem, pslot, gslot_sc, PF_PHASE_RD_CLAIM,
                                            total_rows, cols, slice_key)) {
            return;
        }
    } else {
        if (!claim_prefill_phase(mem, pslot, PF_PHASE_SCATTER_SENT, PF_PHASE_RD_CLAIM, total_rows, cols, slice_key)) {
            return;
        }
        const uint64_t scatter_seq = mem.ctl->prefill_pending_seq[pslot];
        const uint64_t sc_tag      = make_prefill_layout_tag(0x51u, total_rows, slice_key, cols);
        if (!multi_cta_wait_peers(mem, gslot_sc, scatter_seq, sc_tag, mem.active_rails, nullptr, 0u)) {
            return;
        }
    }

    const uint32_t my_tot = dev_owner_rows(mem.rank, total_rows, mem.ranks);
    const uint32_t my_cnt = (my_tot > slice_off) ? min(slice_cap, my_tot - slice_off) : 0u;
    if (my_cnt > 0u && dst_prefix_sp != nullptr) {
        __nv_bfloat16* dst_base = dst_prefix_sp + uint64_t(slice_off) * cols;
        const uint32_t elems    = my_cnt * cols;
        const uint32_t gid      = blockIdx.x * 256u + threadIdx.x;
        const uint32_t stride   = gridDim.x * 256u;
        const uint8_t* my_buf   = mem.prefill_send +
            (uint64_t(pslot) * COMM_V5_MAX_RANKS + mem.rank) * mem.prefill_peer_bytes;
        const bool aligned16 = ((reinterpret_cast<uintptr_t>(dst_base) & 15u) == 0u);
        const uint32_t n_v4  = aligned16 ? (elems >> 3u) : 0u;

        if (mem.ranks == 6u && n_v4 > 0u) {
            auto rx_p = [&](uint32_t r) -> const uint4* {
                return reinterpret_cast<const uint4*>((r == mem.rank)
                    ? my_buf
                    : (mem.prefill_recv + (uint64_t(pslot * 2u) * COMM_V5_MAX_RANKS + r) * mem.prefill_peer_bytes));
            };
            const uint4* p0 = rx_p(0u); const uint4* p1 = rx_p(1u); const uint4* p2 = rx_p(2u);
            const uint4* p3 = rx_p(3u); const uint4* p4 = rx_p(4u); const uint4* p5 = rx_p(5u);
            uint4* dst_u4 = reinterpret_cast<uint4*>(dst_base);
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
                uint4 cur = dst_u4[i];
                uint4 out;
                out.x = bf16x2_add_exact(cur.x, f32x2_to_bf16x2_bits(acc[0], acc[1]));
                out.y = bf16x2_add_exact(cur.y, f32x2_to_bf16x2_bits(acc[2], acc[3]));
                out.z = bf16x2_add_exact(cur.z, f32x2_to_bf16x2_bits(acc[4], acc[5]));
                out.w = bf16x2_add_exact(cur.w, f32x2_to_bf16x2_bits(acc[6], acc[7]));
                dst_u4[i] = out;
            }
        } else {
            for (uint32_t i = gid; i < n_v4; i += stride) {
                float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                for (uint32_t r = 0u; r < mem.ranks; r++) {
                    const uint8_t* rp = (r == mem.rank)
                        ? my_buf
                        : (mem.prefill_recv + (uint64_t(pslot * 2u) * COMM_V5_MAX_RANKS + r) * mem.prefill_peer_bytes);
                    uint4 v = reinterpret_cast<const uint4*>(rp)[i];
                    bf16x2_bits_accum(v.x, acc[0], acc[1]);
                    bf16x2_bits_accum(v.y, acc[2], acc[3]);
                    bf16x2_bits_accum(v.z, acc[4], acc[5]);
                    bf16x2_bits_accum(v.w, acc[6], acc[7]);
                }
                uint4* dst_u4 = reinterpret_cast<uint4*>(dst_base);
                uint4 cur = dst_u4[i];
                uint4 out;
                out.x = bf16x2_add_exact(cur.x, f32x2_to_bf16x2_bits(acc[0], acc[1]));
                out.y = bf16x2_add_exact(cur.y, f32x2_to_bf16x2_bits(acc[2], acc[3]));
                out.z = bf16x2_add_exact(cur.z, f32x2_to_bf16x2_bits(acc[4], acc[5]));
                out.w = bf16x2_add_exact(cur.w, f32x2_to_bf16x2_bits(acc[6], acc[7]));
                dst_u4[i] = out;
            }
        }

        for (uint32_t i = n_v4 * 8u + gid; i < elems; i += stride) {
            float acc = 0.0f;
            for (uint32_t r = 0u; r < mem.ranks; r++) {
                const uint8_t* rp = (r == mem.rank)
                    ? my_buf
                    : (mem.prefill_recv + (uint64_t(pslot * 2u) * COMM_V5_MAX_RANKS + r) * mem.prefill_peer_bytes);
                acc += __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(rp)[i]);
            }
            __nv_bfloat16 ar_b = __float2bfloat16_rn(acc);
            dst_base[i] = __float2bfloat16_rn(__bfloat162float(dst_base[i]) + __bfloat162float(ar_b));
        }
    }
    prefill_finish_phase_idle(mem, pslot, gslot_sc, threadIdx.x);
}

__global__ __launch_bounds__(256, 2)
void prefill_sp_ag_mxfp8_send_kernel(
    CommV5DevMem mem,
    const uint8_t* __restrict__ owner_fp8,
    const uint8_t* __restrict__ owner_sc,
    uint32_t total_rows,
    uint32_t cols,
    uint32_t slice_off,
    uint32_t slice_cap,
    uint32_t pslot)
{
    if (mem.loopback_mode != 0u || total_rows == 0u || cols == 0u || (cols & 31u) != 0u ||
        slice_cap == 0u || pslot >= COMM_V5_PREFILL_SLOTS) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) set_gpu_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    const uint64_t sc_cols64   = uint64_t(cols >> 5u);
    const uint64_t row_bytes64 = uint64_t(cols) + sc_cols64;
    if (total_rows > 65535u || slice_off > 65535u || slice_cap > 65535u ||
        row_bytes64 > uint64_t(mem.prefill_peer_bytes) ||
        uint64_t(slice_cap) * row_bytes64 > uint64_t(mem.prefill_peer_bytes)) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) set_gpu_err(mem, COMM_V5_ERR_GPU_OVERFLOW);
        return;
    }

    uint64_t target_gen = 0ull;
    if (!prefill_claim_and_gate_send(mem, pslot, target_gen)) return;

    const uint32_t tid       = threadIdx.x;
    const uint32_t sc_cols   = static_cast<uint32_t>(sc_cols64);
    const uint32_t row_bytes = static_cast<uint32_t>(row_bytes64);
    const uint32_t my_tot    = dev_owner_rows(mem.rank, total_rows, mem.ranks);
    const uint32_t my_cnt    = (my_tot > slice_off) ? min(slice_cap, my_tot - slice_off) : 0u;
    uint8_t* my_buf          = mem.prefill_send +
        (uint64_t(pslot) * COMM_V5_MAX_RANKS + mem.rank) * mem.prefill_peer_bytes;

    for (uint32_t lr = blockIdx.x; lr < my_cnt; lr += gridDim.x) {
        uint8_t* dst = my_buf + uint64_t(lr) * row_bytes;
        uint32_t sr  = slice_off + lr;
        copy_bytes_cta(dst,        owner_fp8 + uint64_t(sr) * cols,    cols,    tid);
        copy_bytes_cta(dst + cols, owner_sc  + uint64_t(sr) * sc_cols, sc_cols, tid);
    }
    __syncthreads();

    const uint32_t gslot_ga  = COMM_V5_DECODE_GSLOTS + pslot * 2u + 1u;
    const uint32_t slice_key = (slice_off << 16u) | (slice_cap & 0xFFFFu);
    const uint64_t ga_tag    = make_prefill_layout_tag(0x52u, total_rows, slice_key, cols);
    prefill_publish_work_last_cta(
        mem, pslot, gslot_ga, gslot_ga, COMM_V5_OP_ALLGATHER_BULK,
        total_rows, cols, slice_key,
        my_cnt * row_bytes, cols, slice_key, ga_tag,
        PF_PHASE_GATHER_SENT, target_gen, false, 0u, 0ull);
}

__global__ __launch_bounds__(256, 2)
void prefill_sp_ag_mxfp8_wait_kernel(
    CommV5DevMem mem,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_sc,
    uint32_t total_rows,
    uint32_t cols,
    uint32_t slice_off,
    uint32_t slice_cap,
    uint32_t pslot,
    uint32_t skip_wait = 0u)
{
    if (mem.loopback_mode != 0u || total_rows == 0u || cols == 0u || (cols & 31u) != 0u ||
        slice_cap == 0u || pslot >= COMM_V5_PREFILL_SLOTS) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) set_gpu_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    const uint32_t sc_cols   = cols >> 5u;
    const uint32_t row_bytes = cols + sc_cols;
    const uint32_t slice_key = (slice_off << 16u) | (slice_cap & 0xFFFFu);
    const uint32_t gslot_ga  = COMM_V5_DECODE_GSLOTS + pslot * 2u + 1u;
    if (skip_wait != 0u) {
        if (!prefill_verify_1cta_wait_ready(mem, pslot, gslot_ga, PF_PHASE_GA_CLAIM,
                                            total_rows, cols, slice_key)) {
            return;
        }
    } else {
        if (!claim_prefill_phase(mem, pslot, PF_PHASE_GATHER_SENT, PF_PHASE_GA_CLAIM, total_rows, cols, slice_key)) {
            return;
        }
        const uint64_t gather_seq = mem.ctl->prefill_pending_seq[pslot];
        const uint64_t ga_tag     = make_prefill_layout_tag(0x52u, total_rows, slice_key, cols);
        if (!multi_cta_wait_peers(mem, gslot_ga, gather_seq, ga_tag, mem.active_rails, nullptr, 0u)) {
            return;
        }
    }

    const uint32_t tid = threadIdx.x;
    for (uint32_t owner = 0u; owner < mem.ranks; owner++) {
        const uint32_t own_beg = dev_owner_begin(owner, total_rows, mem.ranks);
        const uint32_t own_tot = dev_owner_rows(owner, total_rows, mem.ranks);
        const uint32_t cnt     = (own_tot > slice_off) ? min(slice_cap, own_tot - slice_off) : 0u;
        if (cnt == 0u) continue;
        const uint8_t* src_slice = (owner == mem.rank)
            ? (mem.prefill_send + (uint64_t(pslot) * COMM_V5_MAX_RANKS + mem.rank) * mem.prefill_peer_bytes)
            : (mem.prefill_recv + (uint64_t(pslot * 2u + 1u) * COMM_V5_MAX_RANKS + owner) * mem.prefill_peer_bytes);
        for (uint32_t lr = blockIdx.x; lr < cnt; lr += gridDim.x) {
            const uint8_t* src_row = src_slice + uint64_t(lr) * row_bytes;
            uint32_t gr            = own_beg + slice_off + lr;
            copy_bytes_cta(out_fp8 + uint64_t(gr) * cols,    src_row,        cols,    tid);
            copy_bytes_cta(out_sc  + uint64_t(gr) * sc_cols, src_row + cols, sc_cols, tid);
        }
    }
    prefill_finish_phase_idle(mem, pslot, gslot_ga, tid);
}

__global__ __launch_bounds__(256, 2)
void prefill_sp_ag_bf16_send_kernel(
    CommV5DevMem mem,
    const __nv_bfloat16* __restrict__ owner_bf16,
    const uint8_t* __restrict__ owner_fp8_opt,
    const uint8_t* __restrict__ owner_sc_opt,
    uint32_t total_rows,
    uint32_t cols,
    uint32_t slice_off,
    uint32_t slice_cap,
    uint32_t pslot)
{
    const bool with_mxfp8 = (owner_fp8_opt != nullptr && owner_sc_opt != nullptr);
    if (mem.loopback_mode != 0u || total_rows == 0u || cols == 0u ||
        (with_mxfp8 && (cols & 31u) != 0u) || slice_cap == 0u || pslot >= COMM_V5_PREFILL_SLOTS) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) set_gpu_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    const uint64_t bf16_bytes64 = uint64_t(cols) * 2ull;
    const uint64_t sc_cols64    = with_mxfp8 ? uint64_t(cols >> 5u) : 0ull;
    const uint64_t row_bytes64  = bf16_bytes64 + (with_mxfp8 ? (uint64_t(cols) + sc_cols64) : 0ull);
    if (total_rows > 65535u || slice_off > 65535u || slice_cap > 65535u ||
        row_bytes64 > uint64_t(mem.prefill_peer_bytes) ||
        uint64_t(slice_cap) * row_bytes64 > uint64_t(mem.prefill_peer_bytes)) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) set_gpu_err(mem, COMM_V5_ERR_GPU_OVERFLOW);
        return;
    }

    uint64_t target_gen = 0ull;
    if (!prefill_claim_and_gate_send(mem, pslot, target_gen)) return;

    const uint32_t tid        = threadIdx.x;
    const uint32_t bf16_bytes = static_cast<uint32_t>(bf16_bytes64);
    const uint32_t sc_cols    = static_cast<uint32_t>(sc_cols64);
    const uint32_t row_bytes  = static_cast<uint32_t>(row_bytes64);
    const uint32_t my_tot     = dev_owner_rows(mem.rank, total_rows, mem.ranks);
    const uint32_t my_cnt     = (my_tot > slice_off) ? min(slice_cap, my_tot - slice_off) : 0u;
    uint8_t* my_buf           = mem.prefill_send +
        (uint64_t(pslot) * COMM_V5_MAX_RANKS + mem.rank) * mem.prefill_peer_bytes;

    for (uint32_t lr = blockIdx.x; lr < my_cnt; lr += gridDim.x) {
        uint8_t* dst = my_buf + uint64_t(lr) * row_bytes;
        uint32_t sr  = slice_off + lr;
        copy_bytes_cta(dst, reinterpret_cast<const uint8_t*>(owner_bf16 + uint64_t(sr) * cols), bf16_bytes, tid);
        if (with_mxfp8) {
            copy_bytes_cta(dst + bf16_bytes,        owner_fp8_opt + uint64_t(sr) * cols,    cols,    tid);
            copy_bytes_cta(dst + bf16_bytes + cols, owner_sc_opt  + uint64_t(sr) * sc_cols, sc_cols, tid);
        }
    }
    __syncthreads();

    const uint32_t gslot_ga  = COMM_V5_DECODE_GSLOTS + pslot * 2u + 1u;
    const uint32_t slice_key = (slice_off << 16u) | (slice_cap & 0xFFFFu);
    const uint32_t op_tag    = with_mxfp8 ? 0x54u : 0x53u;
    const uint64_t ga_tag    = make_prefill_layout_tag(op_tag, total_rows, slice_key, cols);
    prefill_publish_work_last_cta(
        mem, pslot, gslot_ga, gslot_ga, COMM_V5_OP_ALLGATHER_BULK,
        total_rows, cols, slice_key,
        my_cnt * row_bytes, cols, slice_key, ga_tag,
        PF_PHASE_GATHER_SENT, target_gen, false, 0u, 0ull);
}

__global__ __launch_bounds__(256, 2)
void prefill_sp_ag_bf16_wait_kernel(
    CommV5DevMem mem,
    __nv_bfloat16* __restrict__ out_bf16,
    uint8_t* __restrict__ out_fp8_opt,
    uint8_t* __restrict__ out_sc_opt,
    uint32_t total_rows,
    uint32_t cols,
    uint32_t slice_off,
    uint32_t slice_cap,
    uint32_t pslot,
    uint32_t skip_wait = 0u)
{
    const bool with_mxfp8 = (out_fp8_opt != nullptr && out_sc_opt != nullptr);
    if (mem.loopback_mode != 0u || total_rows == 0u || cols == 0u ||
        (with_mxfp8 && (cols & 31u) != 0u) || slice_cap == 0u || pslot >= COMM_V5_PREFILL_SLOTS) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) set_gpu_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    const uint32_t bf16_bytes = cols * 2u;
    const uint32_t sc_cols    = with_mxfp8 ? (cols >> 5u) : 0u;
    const uint32_t row_bytes  = bf16_bytes + (with_mxfp8 ? (cols + sc_cols) : 0u);
    const uint32_t slice_key  = (slice_off << 16u) | (slice_cap & 0xFFFFu);
    const uint32_t gslot_ga   = COMM_V5_DECODE_GSLOTS + pslot * 2u + 1u;
    if (skip_wait != 0u) {
        if (!prefill_verify_1cta_wait_ready(mem, pslot, gslot_ga, PF_PHASE_GA_CLAIM,
                                            total_rows, cols, slice_key)) {
            return;
        }
    } else {
        if (!claim_prefill_phase(mem, pslot, PF_PHASE_GATHER_SENT, PF_PHASE_GA_CLAIM, total_rows, cols, slice_key)) {
            return;
        }
        const uint64_t gather_seq = mem.ctl->prefill_pending_seq[pslot];
        const uint32_t op_tag     = with_mxfp8 ? 0x54u : 0x53u;
        const uint64_t ga_tag     = make_prefill_layout_tag(op_tag, total_rows, slice_key, cols);
        if (!multi_cta_wait_peers(mem, gslot_ga, gather_seq, ga_tag, mem.active_rails, nullptr, 0u)) {
            return;
        }
    }

    const uint32_t tid = threadIdx.x;
    for (uint32_t owner = 0u; owner < mem.ranks; owner++) {
        const uint32_t own_beg = dev_owner_begin(owner, total_rows, mem.ranks);
        const uint32_t own_tot = dev_owner_rows(owner, total_rows, mem.ranks);
        const uint32_t cnt     = (own_tot > slice_off) ? min(slice_cap, own_tot - slice_off) : 0u;
        if (cnt == 0u) continue;
        const uint8_t* src_slice = (owner == mem.rank)
            ? (mem.prefill_send + (uint64_t(pslot) * COMM_V5_MAX_RANKS + mem.rank) * mem.prefill_peer_bytes)
            : (mem.prefill_recv + (uint64_t(pslot * 2u + 1u) * COMM_V5_MAX_RANKS + owner) * mem.prefill_peer_bytes);
        for (uint32_t lr = blockIdx.x; lr < cnt; lr += gridDim.x) {
            const uint8_t* src_row = src_slice + uint64_t(lr) * row_bytes;
            uint32_t gr            = own_beg + slice_off + lr;
            copy_bytes_cta(reinterpret_cast<uint8_t*>(out_bf16 + uint64_t(gr) * cols), src_row, bf16_bytes, tid);
            if (with_mxfp8) {
                copy_bytes_cta(out_fp8_opt + uint64_t(gr) * cols,    src_row + bf16_bytes,        cols,    tid);
                copy_bytes_cta(out_sc_opt  + uint64_t(gr) * sc_cols, src_row + bf16_bytes + cols, sc_cols, tid);
            }
        }
    }
    prefill_finish_phase_idle(mem, pslot, gslot_ga, tid);
}

__global__ __launch_bounds__(256, 2)
void prefill_sp_bcast_mxfp8_row_send_kernel(
    CommV5DevMem mem,
    const uint8_t* __restrict__ src_fp8,
    const uint8_t* __restrict__ src_sc,
    uint32_t cols,
    uint32_t src_rank,
    uint32_t pslot)
{
    if (mem.loopback_mode != 0u || cols == 0u || (cols & 31u) != 0u ||
        src_rank >= mem.ranks || pslot >= COMM_V5_PREFILL_SLOTS) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) set_gpu_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    const uint32_t sc_cols   = cols >> 5u;
    const uint32_t row_bytes = cols + sc_cols;
    if (row_bytes > mem.prefill_peer_bytes) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) set_gpu_err(mem, COMM_V5_ERR_GPU_OVERFLOW);
        return;
    }

    uint64_t target_gen = 0ull;
    if (!prefill_claim_and_gate_send(mem, pslot, target_gen)) return;

    const uint32_t tid = threadIdx.x;
    uint32_t my_bytes  = 0u;
    if (mem.rank == src_rank) {
        my_bytes = row_bytes;
        if (blockIdx.x == 0u) {
            uint8_t* my_buf = mem.prefill_send +
                (uint64_t(pslot) * COMM_V5_MAX_RANKS + mem.rank) * mem.prefill_peer_bytes;
            copy_bytes_cta(my_buf,        src_fp8, cols,    tid);
            copy_bytes_cta(my_buf + cols, src_sc,  sc_cols, tid);
        }
    }
    __syncthreads();

    const uint32_t gslot_ga = COMM_V5_DECODE_GSLOTS + pslot * 2u + 1u;
    const uint64_t ga_tag   = make_prefill_layout_tag(0x55u, 1u, src_rank, cols);
    prefill_publish_work_last_cta(
        mem, pslot, gslot_ga, gslot_ga, COMM_V5_OP_ALLGATHER_BULK,
        1u, cols, src_rank,
        my_bytes, cols, src_rank, ga_tag,
        PF_PHASE_GATHER_SENT, target_gen, false, 0u, 0ull);
}

__global__ __launch_bounds__(256, 2)
void prefill_sp_bcast_mxfp8_row_wait_kernel(
    CommV5DevMem mem,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_sc,
    uint32_t cols,
    uint32_t src_rank,
    uint32_t pslot)
{
    if (mem.loopback_mode != 0u || cols == 0u || (cols & 31u) != 0u ||
        src_rank >= mem.ranks || pslot >= COMM_V5_PREFILL_SLOTS) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) set_gpu_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    if (!claim_prefill_phase(mem, pslot, PF_PHASE_GATHER_SENT, PF_PHASE_GA_CLAIM, 1u, cols, src_rank)) {
        return;
    }

    const uint32_t gslot_ga   = COMM_V5_DECODE_GSLOTS + pslot * 2u + 1u;
    const uint64_t gather_seq = mem.ctl->prefill_pending_seq[pslot];
    const uint64_t ga_tag     = make_prefill_layout_tag(0x55u, 1u, src_rank, cols);

    if (!multi_cta_wait_peers(mem, gslot_ga, gather_seq, ga_tag, mem.active_rails, nullptr, 0u)) {
        return;
    }

    const uint32_t tid     = threadIdx.x;
    const uint32_t sc_cols = cols >> 5u;
    if (blockIdx.x == 0u) {
        const uint8_t* src_buf = (src_rank == mem.rank)
            ? (mem.prefill_send + (uint64_t(pslot) * COMM_V5_MAX_RANKS + mem.rank) * mem.prefill_peer_bytes)
            : (mem.prefill_recv + (uint64_t(pslot * 2u + 1u) * COMM_V5_MAX_RANKS + src_rank) * mem.prefill_peer_bytes);
        copy_bytes_cta(out_fp8, src_buf,        cols,    tid);
        copy_bytes_cta(out_sc,  src_buf + cols, sc_cols, tid);
    }
    prefill_finish_phase_idle(mem, pslot, gslot_ga, tid);
}

__global__ __launch_bounds__(256, 2)
void prefill_sp_up_a2a_send_kernel(
    CommV5DevMem mem,
    CommV5ColSliceDesc col_desc,
    const __nv_bfloat16* __restrict__ local_up_bf16,
    const float* __restrict__ owner_shared_f32_opt,
    uint32_t total_rows,
    uint32_t slice_off,
    uint32_t slice_cap,
    uint32_t pslot)
{
    if (mem.loopback_mode != 0u || total_rows == 0u || total_rows > 0xFFFFu ||
        slice_off > 0xFFFFu || slice_cap == 0u || slice_cap > 0xFFFFu ||
        pslot >= COMM_V5_PREFILL_SLOTS || !col_validate_desc(col_desc, mem.ranks)) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) set_gpu_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    const bool has_shared = (owner_shared_f32_opt != nullptr);
    const uint32_t bpc    = has_shared ? 6u : 2u;
    uint32_t max_cols     = 0u;
    for (uint32_t r = 0u; r < mem.ranks; r++) {
        if (col_desc.col_cnts[r] > max_cols) max_cols = col_desc.col_cnts[r];
    }
    if (uint64_t(slice_cap) * uint64_t(max_cols) * uint64_t(bpc) > uint64_t(mem.prefill_peer_bytes)) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) set_gpu_err(mem, COMM_V5_ERR_GPU_OVERFLOW);
        return;
    }

    uint64_t target_gen = 0ull;
    if (!prefill_claim_and_gate_send(mem, pslot, target_gen)) return;

    const uint32_t tid          = threadIdx.x;
    const uint32_t my_cols      = col_desc.col_cnts[mem.rank];
    const uint32_t my_up_bytes  = my_cols * 2u;
    const uint32_t my_sh_bytes  = has_shared ? (my_cols * 4u) : 0u;
    const uint32_t my_row_bytes = my_up_bytes + my_sh_bytes;

    for (uint32_t owner = 0u; owner < mem.ranks; owner++) {
        const uint32_t own_beg = dev_owner_begin(owner, total_rows, mem.ranks);
        const uint32_t own_tot = dev_owner_rows(owner, total_rows, mem.ranks);
        const uint32_t cnt     = (own_tot > slice_off) ? min(slice_cap, own_tot - slice_off) : 0u;
        if (cnt == 0u) continue;
        uint8_t* dst_slice = mem.prefill_send +
            (uint64_t(pslot) * COMM_V5_MAX_RANKS + owner) * mem.prefill_peer_bytes;
        for (uint32_t lr = blockIdx.x; lr < cnt; lr += gridDim.x) {
            uint32_t gr      = own_beg + slice_off + lr;
            uint8_t* dst_row = dst_slice + uint64_t(lr) * my_row_bytes;
            copy_bytes_cta(dst_row,
                           reinterpret_cast<const uint8_t*>(local_up_bf16 + uint64_t(gr) * my_cols),
                           my_up_bytes, tid);
            if (has_shared) {
                copy_bytes_cta(dst_row + my_up_bytes,
                               reinterpret_cast<const uint8_t*>(owner_shared_f32_opt + uint64_t(gr) * my_cols),
                               my_sh_bytes, tid);
            }
        }
    }
    __syncthreads();

    const uint32_t gslot_sc  = COMM_V5_DECODE_GSLOTS + pslot * 2u;
    const uint32_t slice_key = (slice_off << 16u) | (slice_cap & 0xFFFFu);
    const uint32_t op_tag    = has_shared ? 0x56u : 0x57u;
    if (tid == 0u) {
        uint32_t arrived = (gridDim.x == 1u)
            ? 0u
            : atomic_add_gpu_u32(ptr_cta_done_cnt(mem, gslot_sc), 1u);
        if (arrived + 1u == gridDim.x) {
            if (gridDim.x > 1u) *ptr_cta_done_cnt(mem, gslot_sc) = 0u;
            for (uint32_t p = 0u; p < mem.ranks; p++) {
                uint32_t ptot = dev_owner_rows(p, total_rows, mem.ranks);
                uint32_t pcnt = (ptot > slice_off) ? min(slice_cap, ptot - slice_off) : 0u;
                mem.ctl->pf_peer_bytes[pslot][p] = pcnt * my_row_bytes;
            }
            const uint64_t seq  = mem.ctl->prefill_slot_seq[pslot] + 1ull;
            mem.ctl->prefill_slot_seq[pslot] = seq;
            const uint64_t ridx = reserve_ring_idx(mem);
            if (!wait_ring_and_slot_credit(mem, ridx, false, 0u, 0ull)) return;
            CommV5WorkItem* wi = &mem.ctl->ring[ridx % COMM_V5_RING_CAP];
            wi->epoch      = mem.epoch;
            wi->seq        = seq;
            wi->layout_tag = make_prefill_layout_tag(op_tag, total_rows, slice_key, col_desc.total_cols);
            wi->op         = COMM_V5_OP_PREFILL_COL_SCAT;
            wi->slot       = pslot;
            wi->bytes      = mem.ctl->pf_peer_bytes[pslot][mem.rank];
            wi->flags      = 1u | (total_rows << 16u);
            wi->aux0       = col_desc.total_cols;
            wi->aux1       = slice_key;
            mem.ctl->slot_last_seq[gslot_sc]       = seq;
            mem.ctl->slot_has_sent[gslot_sc]       = 1u;
            mem.ctl->prefill_pending_seq[pslot]    = seq;
            mem.ctl->prefill_pending_rows[pslot]   = total_rows;
            mem.ctl->prefill_pending_cols[pslot]   = col_desc.total_cols;
            mem.ctl->prefill_pending_ebytes[pslot] = slice_key;
            mem.ctl->prefill_scatter_gen[pslot]    = target_gen;
            fence_sys();
            st_rel_gpu_u32(&mem.ctl->prefill_phase[pslot], PF_PHASE_SCATTER_SENT);
            st_rel_sys_u64(&wi->tag, ridx);
        }
    }
}

__global__ __launch_bounds__(256, 2)
void prefill_sp_up_a2a_add_wait_kernel(
    CommV5DevMem mem,
    CommV5ColSliceDesc col_desc,
    __nv_bfloat16* __restrict__ dst_prefix_sp,
    uint32_t has_shared_u32,
    uint32_t total_rows,
    uint32_t slice_off,
    uint32_t slice_cap,
    uint32_t pslot,
    uint32_t skip_wait = 0u,
    const float* __restrict__ row_shared_f32_opt = nullptr)
{
    if (mem.loopback_mode != 0u || total_rows == 0u || total_rows > 0xFFFFu ||
        slice_off > 0xFFFFu || slice_cap == 0u || slice_cap > 0xFFFFu ||
        pslot >= COMM_V5_PREFILL_SLOTS || !col_validate_desc(col_desc, mem.ranks) ||
        (has_shared_u32 != 0u && row_shared_f32_opt != nullptr)) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) set_gpu_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    // Shared residual source: 6 B/col wire (has_shared) or the row owner's local FP32 rows.
    const bool has_shared       = (has_shared_u32 != 0u);
    const bool has_local_shared = (!has_shared && row_shared_f32_opt != nullptr);
    const uint32_t bpc          = has_shared ? 6u : 2u;
    uint32_t max_cols = 0u;
    for (uint32_t r = 0u; r < mem.ranks; r++) {
        if (col_desc.col_cnts[r] > max_cols) max_cols = col_desc.col_cnts[r];
    }
    if (uint64_t(slice_cap) * uint64_t(max_cols) * uint64_t(bpc) > uint64_t(mem.prefill_peer_bytes)) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) set_gpu_err(mem, COMM_V5_ERR_GPU_OVERFLOW);
        return;
    }
    const uint32_t slice_key = (slice_off << 16u) | (slice_cap & 0xFFFFu);
    const uint32_t gslot_sc  = COMM_V5_DECODE_GSLOTS + pslot * 2u;
    if (skip_wait != 0u) {
        if (!prefill_verify_1cta_wait_ready(mem, pslot, gslot_sc, PF_PHASE_RD_CLAIM,
                                            total_rows, col_desc.total_cols, slice_key)) {
            return;
        }
    } else {
        if (!claim_prefill_phase(mem, pslot, PF_PHASE_SCATTER_SENT, PF_PHASE_RD_CLAIM,
                                 total_rows, col_desc.total_cols, slice_key)) {
            return;
        }
        const uint64_t scatter_seq = mem.ctl->prefill_pending_seq[pslot];
        const uint32_t op_tag      = has_shared ? 0x56u : 0x57u;
        const uint64_t sc_tag      = make_prefill_layout_tag(op_tag, total_rows, slice_key, col_desc.total_cols);
        if (!multi_cta_wait_peers(mem, gslot_sc, scatter_seq, sc_tag, mem.active_rails, nullptr, 0u)) {
            return;
        }
    }

    const uint32_t tid     = threadIdx.x;
    const uint32_t total_c = col_desc.total_cols;
    const uint32_t my_tot  = dev_owner_rows(mem.rank, total_rows, mem.ranks);
    const uint32_t my_cnt  = (my_tot > slice_off) ? min(slice_cap, my_tot - slice_off) : 0u;

    if (my_cnt > 0u && dst_prefix_sp != nullptr) {
        const uint8_t* self_p = mem.prefill_send +
            (uint64_t(pslot) * COMM_V5_MAX_RANKS + mem.rank) * mem.prefill_peer_bytes;
        const bool local_sh_aligned8 =
            !has_local_shared || ((reinterpret_cast<uintptr_t>(row_shared_f32_opt) & 7u) == 0u);
        for (uint32_t src_rk = 0u; src_rk < mem.ranks; src_rk++) {
            const uint32_t c_off     = col_desc.col_offs[src_rk];
            const uint32_t c_cnt     = col_desc.col_cnts[src_rk];
            const uint32_t up_bytes  = c_cnt * 2u;
            const uint32_t row_bytes = c_cnt * bpc;
            const uint8_t* src_slice = (src_rk == mem.rank)
                ? self_p
                : (mem.prefill_recv + (uint64_t(pslot * 2u) * COMM_V5_MAX_RANKS + src_rk) * mem.prefill_peer_bytes);
            const bool vec2 = ((c_cnt & 1u) == 0u) && ((c_off & 1u) == 0u) && ((total_c & 1u) == 0u) &&
                              ((reinterpret_cast<uintptr_t>(dst_prefix_sp) & 3u) == 0u) &&
                              ((up_bytes & 7u) == 0u) && ((row_bytes & 7u) == 0u) &&
                              local_sh_aligned8;
            if (vec2) {
                const uint32_t c_pairs = c_cnt >> 1u;
                for (uint32_t lr = blockIdx.x; lr < my_cnt; lr += gridDim.x) {
                    const uint64_t dst_off = uint64_t(slice_off + lr) * total_c + c_off;
                    __nv_bfloat16* p_row   = dst_prefix_sp + dst_off;
                    const uint8_t* src_row = src_slice + uint64_t(lr) * row_bytes;
                    const uint32_t* u_p    = reinterpret_cast<const uint32_t*>(src_row);
                    const float2*   s_p    = has_shared
                        ? reinterpret_cast<const float2*>(src_row + up_bytes)
                        : (has_local_shared ? reinterpret_cast<const float2*>(row_shared_f32_opt + dst_off)
                                            : nullptr);
                    uint32_t*       p_u32  = reinterpret_cast<uint32_t*>(p_row);
                    for (uint32_t c2 = tid; c2 < c_pairs; c2 += 256u) {
                        uint32_t pb = p_u32[c2];
                        uint32_t ub = u_p[c2];
                        __nv_bfloat162 p2 = *reinterpret_cast<const __nv_bfloat162*>(&pb);
                        __nv_bfloat162 u2 = *reinterpret_cast<const __nv_bfloat162*>(&ub);
                        float2 s2 = s_p ? s_p[c2] : make_float2(0.0f, 0.0f);
                        float y0 = __bfloat162float(p2.x) + __bfloat162float(u2.x) + s2.x;
                        float y1 = __bfloat162float(p2.y) + __bfloat162float(u2.y) + s2.y;
                        p_u32[c2] = f32x2_to_bf16x2_bits(y0, y1);
                    }
                }
            } else {
                for (uint32_t lr = blockIdx.x; lr < my_cnt; lr += gridDim.x) {
                    const uint64_t dst_off   = uint64_t(slice_off + lr) * total_c + c_off;
                    __nv_bfloat16* p_row     = dst_prefix_sp + dst_off;
                    const uint8_t* src_row   = src_slice + uint64_t(lr) * row_bytes;
                    const __nv_bfloat16* u_p = reinterpret_cast<const __nv_bfloat16*>(src_row);
                    const float* s_p         = has_shared
                        ? reinterpret_cast<const float*>(src_row + up_bytes)
                        : (has_local_shared ? (row_shared_f32_opt + dst_off) : nullptr);
                    for (uint32_t c = tid; c < c_cnt; c += 256u) {
                        float y = __bfloat162float(p_row[c]) + __bfloat162float(u_p[c]) + (s_p ? s_p[c] : 0.0f);
                        p_row[c] = __float2bfloat16_rn(y);
                    }
                }
            }
        }
    }
    prefill_finish_phase_idle(mem, pslot, gslot_sc, tid);
}

// ============================================================================
// Sequence-Parallel BF16-only AllGather Wait + Fused Block-32 MXFP8 Quant
// Pairs with prefill_sp_ag_bf16_send_kernel(owner_bf16, nullptr, nullptr, ...)
// (op_tag = 0x53u, 14,336 B/row for KIMI_HIDDEN=7168).
// ============================================================================
__device__ __forceinline__ uint32_t pf_act_scale_ue8m0(float amax) {
    float v = fmaxf(amax, 1e-4f) * (1.0f / 448.0f);
    uint32_t b = __float_as_uint(v);
    return ((b >> 23u) & 0xFFu) + ((b & 0x7FFFFFu) != 0u);
}

__device__ __forceinline__ uint32_t pf_pack_e4m3x4(
    float y0, float y1, float y2, float y3, float inv_s)
{
    float q0 = fminf(fmaxf(y0 * inv_s, -448.0f), 448.0f);
    float q1 = fminf(fmaxf(y1 * inv_s, -448.0f), 448.0f);
    float q2 = fminf(fmaxf(y2 * inv_s, -448.0f), 448.0f);
    float q3 = fminf(fmaxf(y3 * inv_s, -448.0f), 448.0f);
    uint16_t p01 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(q0, q1), __NV_SATFINITE, __NV_E4M3));
    uint16_t p23 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(q2, q3), __NV_SATFINITE, __NV_E4M3));
    return uint32_t(p01) | (uint32_t(p23) << 16u);
}

__global__ __launch_bounds__(256, 2)
void prefill_sp_ag_bf16_quant_wait_kernel(
    CommV5DevMem mem,
    __nv_bfloat16* __restrict__ out_bf16,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_sc,
    uint32_t total_rows,
    uint32_t cols,
    uint32_t slice_off,
    uint32_t slice_cap,
    uint32_t pslot,
    uint32_t skip_wait = 0u)
{
    if (mem.loopback_mode != 0u || total_rows == 0u || total_rows > 0xFFFFu ||
        cols == 0u || (cols & 31u) != 0u ||
        slice_off > 0xFFFFu || slice_cap == 0u || slice_cap > 0xFFFFu ||
        pslot >= COMM_V5_PREFILL_SLOTS || !out_bf16 || !out_fp8 || !out_sc) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) set_gpu_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    if (uint64_t(slice_cap) * uint64_t(cols) * 2ull > uint64_t(mem.prefill_peer_bytes)) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) set_gpu_err(mem, COMM_V5_ERR_GPU_OVERFLOW);
        return;
    }
    const uint32_t bf16_bytes = cols * 2u;
    const uint32_t sc_cols    = cols >> 5u;
    const uint32_t slice_key  = (slice_off << 16u) | (slice_cap & 0xFFFFu);
    const uint32_t gslot_ga   = COMM_V5_DECODE_GSLOTS + pslot * 2u + 1u;
    if (skip_wait != 0u) {
        if (!prefill_verify_1cta_wait_ready(mem, pslot, gslot_ga, PF_PHASE_GA_CLAIM,
                                            total_rows, cols, slice_key)) {
            return;
        }
    } else {
        if (!claim_prefill_phase(mem, pslot, PF_PHASE_GATHER_SENT, PF_PHASE_GA_CLAIM, total_rows, cols, slice_key)) {
            return;
        }
        const uint64_t gather_seq = mem.ctl->prefill_pending_seq[pslot];
        const uint64_t ga_tag     = make_prefill_layout_tag(0x53u, total_rows, slice_key, cols);
        if (!multi_cta_wait_peers(mem, gslot_ga, gather_seq, ga_tag, mem.active_rails, nullptr, 0u)) {
            return;
        }
    }

    const uint32_t tid   = threadIdx.x;
    const uint32_t lane  = tid & 31u;
    const uint32_t n_v4  = cols >> 3u;  // Always multiple of 4 since (cols & 31u) == 0u
    const bool aligned   = ((reinterpret_cast<uintptr_t>(out_bf16) & 15u) == 0u) &&
                           ((reinterpret_cast<uintptr_t>(out_fp8) & 7u) == 0u);
    const uint8_t* self_p = mem.prefill_send +
        (uint64_t(pslot) * COMM_V5_MAX_RANKS + mem.rank) * mem.prefill_peer_bytes;

    for (uint32_t owner = 0u; owner < mem.ranks; owner++) {
        const uint32_t own_beg = dev_owner_begin(owner, total_rows, mem.ranks);
        const uint32_t own_tot = dev_owner_rows(owner, total_rows, mem.ranks);
        const uint32_t cnt     = (own_tot > slice_off) ? min(slice_cap, own_tot - slice_off) : 0u;
        if (cnt == 0u) continue;
        const uint8_t* src_slice = (owner == mem.rank)
            ? self_p
            : (mem.prefill_recv + (uint64_t(pslot * 2u + 1u) * COMM_V5_MAX_RANKS + owner) * mem.prefill_peer_bytes);
        if (aligned) {
            for (uint32_t lr = blockIdx.x; lr < cnt; lr += gridDim.x) {
                const uint4* src_v4      = reinterpret_cast<const uint4*>(src_slice + uint64_t(lr) * bf16_bytes);
                uint32_t     gr          = own_beg + slice_off + lr;
                uint4*       dst_bf16_v4 = reinterpret_cast<uint4*>(out_bf16 + uint64_t(gr) * cols);
                uint2*       dst_fp8_v2  = reinterpret_cast<uint2*>(out_fp8 + uint64_t(gr) * cols);
                uint8_t*     dst_sc      = out_sc + uint64_t(gr) * sc_cols;
                for (uint32_t base = 0u; base < n_v4; base += 256u) {
                    const uint32_t i = base + tid;
                    float y0 = 0.0f, y1 = 0.0f, y2 = 0.0f, y3 = 0.0f;
                    float y4 = 0.0f, y5 = 0.0f, y6 = 0.0f, y7 = 0.0f;
                    float amax = 0.0f;
                    if (i < n_v4) {
                        uint4 v = src_v4[i];
                        dst_bf16_v4[i] = v;
                        __nv_bfloat162 h0, h1, h2, h3;
                        memcpy(&h0, &v.x, sizeof(h0));
                        memcpy(&h1, &v.y, sizeof(h1));
                        memcpy(&h2, &v.z, sizeof(h2));
                        memcpy(&h3, &v.w, sizeof(h3));
                        y0 = __bfloat162float(h0.x); y1 = __bfloat162float(h0.y);
                        y2 = __bfloat162float(h1.x); y3 = __bfloat162float(h1.y);
                        y4 = __bfloat162float(h2.x); y5 = __bfloat162float(h2.y);
                        y6 = __bfloat162float(h3.x); y7 = __bfloat162float(h3.y);
                        amax = fmaxf(fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3))),
                                     fmaxf(fmaxf(fabsf(y4), fabsf(y5)), fmaxf(fabsf(y6), fabsf(y7))));
                    }
                    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2, 4));
                    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1, 4));
                    if (i < n_v4) {
                        const uint32_t sb = pf_act_scale_ue8m0(amax);
                        const float inv   = __uint_as_float((254u - sb) << 23u);
                        dst_fp8_v2[i] = make_uint2(
                            pf_pack_e4m3x4(y0, y1, y2, y3, inv),
                            pf_pack_e4m3x4(y4, y5, y6, y7, inv));
                        if ((lane & 3u) == 0u) {
                            dst_sc[i >> 2u] = static_cast<uint8_t>(sb);
                        }
                    }
                }
            }
        } else {
            const uint32_t warp = tid >> 5u;
            for (uint32_t lr = blockIdx.x; lr < cnt; lr += gridDim.x) {
                const uint8_t* src_row = src_slice + uint64_t(lr) * bf16_bytes;
                const __nv_bfloat16* src_b = reinterpret_cast<const __nv_bfloat16*>(src_row);
                uint32_t gr = own_beg + slice_off + lr;
                copy_bytes_cta(reinterpret_cast<uint8_t*>(out_bf16 + uint64_t(gr) * cols), src_row, bf16_bytes, tid);
                uint8_t* dst_fp8 = out_fp8 + uint64_t(gr) * cols;
                uint8_t* dst_sc  = out_sc + uint64_t(gr) * sc_cols;
                for (uint32_t blk = warp; blk < sc_cols; blk += 8u) {
                    const uint32_t c = blk * 32u + lane;
                    float v = __bfloat162float(src_b[c]);
                    float amax = warp_max_f32(fabsf(v));
                    uint32_t sb = pf_act_scale_ue8m0(amax);
                    float inv = __uint_as_float((254u - sb) << 23u);
                    float q = fminf(fmaxf(v * inv, -448.0f), 448.0f);
                    dst_fp8[c] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(q, __NV_SATFINITE, __NV_E4M3));
                    if (lane == 0u) dst_sc[blk] = static_cast<uint8_t>(sb);
                }
            }
        }
    }
    prefill_finish_phase_idle(mem, pslot, gslot_ga, tid);
}

// ============================================================================
// Sequence-Parallel Up_A2A 4 B/col FP32 Fused Send/Wait (op_tag = 0x58u)
// Pre-adds float(local_up_bf16) + owner_shared_f32 on sender -> 4 B/col (1-wave at M=4096!)
// ============================================================================
__global__ __launch_bounds__(256, 2)
void prefill_sp_up_a2a_f32_send_kernel(
    CommV5DevMem mem,
    CommV5ColSliceDesc col_desc,
    const __nv_bfloat16* __restrict__ local_up_bf16,
    const float* __restrict__ owner_shared_f32,
    uint32_t total_rows,
    uint32_t slice_off,
    uint32_t slice_cap,
    uint32_t pslot)
{
    if (mem.loopback_mode != 0u || total_rows == 0u || slice_cap == 0u ||
        pslot >= COMM_V5_PREFILL_SLOTS || !local_up_bf16 || !owner_shared_f32 ||
        !col_validate_desc(col_desc, mem.ranks)) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) set_gpu_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    uint32_t max_cols = 0u;
    for (uint32_t r = 0u; r < mem.ranks; r++) {
        if (col_desc.col_cnts[r] > max_cols) max_cols = col_desc.col_cnts[r];
    }
    if (total_rows > 65535u || slice_off > 65535u || slice_cap > 65535u ||
        uint64_t(slice_cap) * uint64_t(max_cols) * 4ull > uint64_t(mem.prefill_peer_bytes)) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) set_gpu_err(mem, COMM_V5_ERR_GPU_OVERFLOW);
        return;
    }

    uint64_t target_gen = 0ull;
    if (!prefill_claim_and_gate_send(mem, pslot, target_gen)) return;

    const uint32_t tid          = threadIdx.x;
    const uint32_t my_cols      = col_desc.col_cnts[mem.rank];
    const uint32_t my_row_bytes = my_cols * 4u;
    const bool vec2 = ((my_cols & 1u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(local_up_bf16) & 3u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(owner_shared_f32) & 7u) == 0u) &&
                      ((my_row_bytes & 7u) == 0u);

    for (uint32_t owner = 0u; owner < mem.ranks; owner++) {
        const uint32_t own_beg = dev_owner_begin(owner, total_rows, mem.ranks);
        const uint32_t own_tot = dev_owner_rows(owner, total_rows, mem.ranks);
        const uint32_t cnt     = (own_tot > slice_off) ? min(slice_cap, own_tot - slice_off) : 0u;
        if (cnt == 0u) continue;
        uint8_t* dst_slice = mem.prefill_send +
            (uint64_t(pslot) * COMM_V5_MAX_RANKS + owner) * mem.prefill_peer_bytes;
        if (vec2) {
            const uint32_t c_pairs = my_cols >> 1u;
            for (uint32_t lr = blockIdx.x; lr < cnt; lr += gridDim.x) {
                const uint32_t  gr     = own_beg + slice_off + lr;
                const uint32_t* u_p    = reinterpret_cast<const uint32_t*>(local_up_bf16 + uint64_t(gr) * my_cols);
                const float2*   s_p    = reinterpret_cast<const float2*>(owner_shared_f32 + uint64_t(gr) * my_cols);
                float2*         dst_f2 = reinterpret_cast<float2*>(dst_slice + uint64_t(lr) * my_row_bytes);
                for (uint32_t c2 = tid; c2 < c_pairs; c2 += 256u) {
                    uint32_t ub = u_p[c2];
                    __nv_bfloat162 u2;
                    memcpy(&u2, &ub, sizeof(u2));
                    float2 s2 = s_p[c2];
                    dst_f2[c2] = make_float2(__bfloat162float(u2.x) + s2.x,
                                             __bfloat162float(u2.y) + s2.y);
                }
            }
        } else {
            for (uint32_t lr = blockIdx.x; lr < cnt; lr += gridDim.x) {
                const uint32_t gr = own_beg + slice_off + lr;
                const __nv_bfloat16* u_p = local_up_bf16 + uint64_t(gr) * my_cols;
                const float*         s_p = owner_shared_f32 + uint64_t(gr) * my_cols;
                float* dst_f = reinterpret_cast<float*>(dst_slice + uint64_t(lr) * my_row_bytes);
                for (uint32_t c = tid; c < my_cols; c += 256u) {
                    dst_f[c] = __bfloat162float(u_p[c]) + s_p[c];
                }
            }
        }
    }
    __syncthreads();

    const uint32_t gslot_sc  = COMM_V5_DECODE_GSLOTS + pslot * 2u;
    const uint32_t slice_key = (slice_off << 16u) | (slice_cap & 0xFFFFu);
    if (tid == 0u) {
        uint32_t arrived = (gridDim.x == 1u)
            ? 0u
            : atomic_add_gpu_u32(ptr_cta_done_cnt(mem, gslot_sc), 1u);
        if (arrived + 1u == gridDim.x) {
            if (gridDim.x > 1u) *ptr_cta_done_cnt(mem, gslot_sc) = 0u;
            for (uint32_t p = 0u; p < mem.ranks; p++) {
                uint32_t ptot = dev_owner_rows(p, total_rows, mem.ranks);
                uint32_t pcnt = (ptot > slice_off) ? min(slice_cap, ptot - slice_off) : 0u;
                mem.ctl->pf_peer_bytes[pslot][p] = pcnt * my_row_bytes;
            }
            const uint64_t seq  = mem.ctl->prefill_slot_seq[pslot] + 1ull;
            mem.ctl->prefill_slot_seq[pslot] = seq;
            const uint64_t ridx = reserve_ring_idx(mem);
            if (!wait_ring_and_slot_credit(mem, ridx, false, 0u, 0ull)) return;
            CommV5WorkItem* wi = &mem.ctl->ring[ridx % COMM_V5_RING_CAP];
            wi->epoch      = mem.epoch;
            wi->seq        = seq;
            wi->layout_tag = make_prefill_layout_tag(0x58u, total_rows, slice_key, col_desc.total_cols);
            wi->op         = COMM_V5_OP_PREFILL_COL_SCAT;
            wi->slot       = pslot;
            wi->bytes      = mem.ctl->pf_peer_bytes[pslot][mem.rank];
            wi->flags      = 1u | (total_rows << 16u);
            wi->aux0       = col_desc.total_cols;
            wi->aux1       = slice_key;
            mem.ctl->slot_last_seq[gslot_sc]       = seq;
            mem.ctl->slot_has_sent[gslot_sc]       = 1u;
            mem.ctl->prefill_pending_seq[pslot]    = seq;
            mem.ctl->prefill_pending_rows[pslot]   = total_rows;
            mem.ctl->prefill_pending_cols[pslot]   = col_desc.total_cols;
            mem.ctl->prefill_pending_ebytes[pslot] = slice_key;
            mem.ctl->prefill_scatter_gen[pslot]    = target_gen;
            fence_sys();
            st_rel_gpu_u32(&mem.ctl->prefill_phase[pslot], PF_PHASE_SCATTER_SENT);
            st_rel_sys_u64(&wi->tag, ridx);
        }
    }
}

__global__ __launch_bounds__(256, 2)
void prefill_sp_up_a2a_f32_add_wait_kernel(
    CommV5DevMem mem,
    CommV5ColSliceDesc col_desc,
    __nv_bfloat16* __restrict__ dst_prefix_sp,
    uint32_t total_rows,
    uint32_t slice_off,
    uint32_t slice_cap,
    uint32_t pslot,
    uint32_t skip_wait = 0u)
{
    if (mem.loopback_mode != 0u || total_rows == 0u || total_rows > 0xFFFFu ||
        slice_off > 0xFFFFu || slice_cap == 0u || slice_cap > 0xFFFFu ||
        pslot >= COMM_V5_PREFILL_SLOTS || !col_validate_desc(col_desc, mem.ranks)) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) set_gpu_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    uint32_t max_cols = 0u;
    for (uint32_t r = 0u; r < mem.ranks; r++) {
        if (col_desc.col_cnts[r] > max_cols) max_cols = col_desc.col_cnts[r];
    }
    if (uint64_t(slice_cap) * uint64_t(max_cols) * 4ull > uint64_t(mem.prefill_peer_bytes)) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) set_gpu_err(mem, COMM_V5_ERR_GPU_OVERFLOW);
        return;
    }
    const uint32_t slice_key = (slice_off << 16u) | (slice_cap & 0xFFFFu);
    const uint32_t gslot_sc  = COMM_V5_DECODE_GSLOTS + pslot * 2u;
    if (skip_wait != 0u) {
        if (!prefill_verify_1cta_wait_ready(mem, pslot, gslot_sc, PF_PHASE_RD_CLAIM,
                                            total_rows, col_desc.total_cols, slice_key)) {
            return;
        }
    } else {
        if (!claim_prefill_phase(mem, pslot, PF_PHASE_SCATTER_SENT, PF_PHASE_RD_CLAIM,
                                 total_rows, col_desc.total_cols, slice_key)) {
            return;
        }
        const uint64_t scatter_seq = mem.ctl->prefill_pending_seq[pslot];
        const uint64_t sc_tag      = make_prefill_layout_tag(0x58u, total_rows, slice_key, col_desc.total_cols);
        if (!multi_cta_wait_peers(mem, gslot_sc, scatter_seq, sc_tag, mem.active_rails, nullptr, 0u)) {
            return;
        }
    }

    const uint32_t tid     = threadIdx.x;
    const uint32_t total_c = col_desc.total_cols;
    const uint32_t my_tot  = dev_owner_rows(mem.rank, total_rows, mem.ranks);
    const uint32_t my_cnt  = (my_tot > slice_off) ? min(slice_cap, my_tot - slice_off) : 0u;

    if (my_cnt > 0u && dst_prefix_sp != nullptr) {
        const uint8_t* self_p = mem.prefill_send +
            (uint64_t(pslot) * COMM_V5_MAX_RANKS + mem.rank) * mem.prefill_peer_bytes;
        for (uint32_t src_rk = 0u; src_rk < mem.ranks; src_rk++) {
            const uint32_t c_off     = col_desc.col_offs[src_rk];
            const uint32_t c_cnt     = col_desc.col_cnts[src_rk];
            const uint32_t row_bytes = c_cnt * 4u;
            const uint8_t* src_slice = (src_rk == mem.rank)
                ? self_p
                : (mem.prefill_recv + (uint64_t(pslot * 2u) * COMM_V5_MAX_RANKS + src_rk) * mem.prefill_peer_bytes);
            const bool vec2 = ((c_cnt & 1u) == 0u) && ((c_off & 1u) == 0u) && ((total_c & 1u) == 0u) &&
                              ((reinterpret_cast<uintptr_t>(dst_prefix_sp) & 3u) == 0u) &&
                              ((row_bytes & 7u) == 0u);
            if (vec2) {
                const uint32_t c_pairs = c_cnt >> 1u;
                for (uint32_t lr = blockIdx.x; lr < my_cnt; lr += gridDim.x) {
                    __nv_bfloat16* p_row   = dst_prefix_sp + uint64_t(slice_off + lr) * total_c + c_off;
                    const float2*  v_p     = reinterpret_cast<const float2*>(src_slice + uint64_t(lr) * row_bytes);
                    uint32_t*      p_u32   = reinterpret_cast<uint32_t*>(p_row);
                    for (uint32_t c2 = tid; c2 < c_pairs; c2 += 256u) {
                        uint32_t pb = p_u32[c2];
                        __nv_bfloat162 p2;
                        memcpy(&p2, &pb, sizeof(p2));
                        float2 v2 = v_p[c2];
                        p_u32[c2] = f32x2_to_bf16x2_bits(__bfloat162float(p2.x) + v2.x,
                                                         __bfloat162float(p2.y) + v2.y);
                    }
                }
            } else {
                for (uint32_t lr = blockIdx.x; lr < my_cnt; lr += gridDim.x) {
                    __nv_bfloat16* p_row = dst_prefix_sp + uint64_t(slice_off + lr) * total_c + c_off;
                    const float*   v_p   = reinterpret_cast<const float*>(src_slice + uint64_t(lr) * row_bytes);
                    for (uint32_t c = tid; c < c_cnt; c += 256u) {
                        p_row[c] = __float2bfloat16_rn(__bfloat162float(p_row[c]) + v_p[c]);
                    }
                }
            }
        }
    }
    prefill_finish_phase_idle(mem, pslot, gslot_sc, tid);
}

// ============================================================================
// Sharded Prefix KV+DSA Bulk AllGather (op_tag = 0x5Au w/ DSA, 0x5Bu MLA-only)
// Packs owned 256-token pages (1,408 B/tok = 576 BF16 MLA + 128 BF16 DSA) from
// sharded sched/DSA slabs into contiguous logical [0..prefix_len) temp buffers.
// ============================================================================
__global__ __launch_bounds__(256, 2)
void prefill_sharded_prefix_kv_dsa_bulk_send_kernel(
    CommV5DevMem mem,
    const __nv_bfloat16* __restrict__ mla_layer_base,
    uint64_t mla_page_stride_elems,
    const __nv_bfloat16* __restrict__ dsa_layer_base_opt,
    uint64_t dsa_page_stride_elems,
    uint32_t max_local_pages,
    const uint32_t* __restrict__ seq_gpages_dev,
    const uint32_t* __restrict__ rank_lps_dev,
    const uint32_t* __restrict__ rank_own_cnts_dev,
    uint32_t max_own_stride,
    uint32_t prefix_len,
    uint32_t page_off,
    uint32_t page_cap,
    uint32_t pslot)
{
    if (mem.loopback_mode != 0u || prefix_len == 0u || prefix_len > 65536u ||
        page_off > 0xFFFFu || page_cap == 0u || page_cap > 0xFFFFu ||
        max_own_stride == 0u || pslot >= COMM_V5_PREFILL_SLOTS ||
        !mla_layer_base || !seq_gpages_dev || !rank_lps_dev || !rank_own_cnts_dev ||
        ((reinterpret_cast<uintptr_t>(mla_layer_base) & 15u) != 0u) ||
        ((mla_page_stride_elems & 7ull) != 0ull) ||
        (dsa_layer_base_opt != nullptr &&
         (((reinterpret_cast<uintptr_t>(dsa_layer_base_opt) & 15u) != 0u) ||
          ((dsa_page_stride_elems & 7ull) != 0ull)))) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) set_gpu_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    const bool     with_dsa   = (dsa_layer_base_opt != nullptr);
    const uint32_t tok_bytes  = with_dsa ? 1408u : 1152u;
    const uint64_t page_bytes = 256ull * uint64_t(tok_bytes);
    if (uint64_t(page_cap) * page_bytes > uint64_t(mem.prefill_peer_bytes)) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) set_gpu_err(mem, COMM_V5_ERR_GPU_OVERFLOW);
        return;
    }

    uint64_t target_gen = 0ull;
    if (!prefill_claim_and_gate_send(mem, pslot, target_gen)) return;

    const uint32_t tid      = threadIdx.x;
    const uint32_t sub      = tid >> 7u;     // 0 or 1 (2 tokens per CTA iteration)
    const uint32_t ltid     = tid & 127u;    // 0..71 MLA (72*16=1152B), 72..87 DSA (16*16=256B)
    const uint32_t* my_lps  = rank_lps_dev + uint64_t(mem.rank) * max_own_stride;
#if KIMI_PREFILL_DSA_THRESH
    const uint32_t my_tot = sched_prefix_page_count(my_lps, rank_own_cnts_dev[mem.rank], prefix_len);
#else
    const uint32_t my_tot   = rank_own_cnts_dev[mem.rank];
#endif
    const uint32_t my_cnt   = (my_tot > page_off) ? min(page_cap, my_tot - page_off) : 0u;
    uint8_t* my_buf         = mem.prefill_send +
        (uint64_t(pslot) * COMM_V5_MAX_RANKS + mem.rank) * mem.prefill_peer_bytes;

    uint32_t my_toks = 0u;
    if (my_cnt > 0u) {
        const uint32_t last_lp  = my_lps[page_off + my_cnt - 1u];
        const uint32_t base_pos = last_lp << 8u;
        const uint32_t last_rem = (prefix_len > base_pos) ? min(256u, prefix_len - base_pos) : 0u;
        my_toks = (my_cnt - 1u) * 256u + last_rem;
    }

    for (uint32_t t = (blockIdx.x << 1u) + sub; t < my_toks; t += (gridDim.x << 1u)) {
        const uint32_t j       = t >> 8u;
        const uint32_t off     = t & 255u;
        const uint32_t lp      = my_lps[page_off + j];
        const uint32_t gp      = seq_gpages_dev[lp];
        const uint32_t local_p = sched_page_local_index(gp, mem.ranks);
        if (gp != 0xFFFFFFFFu && local_p < max_local_pages) {
            uint8_t* dst = my_buf + uint64_t(t) * tok_bytes;
            if (ltid < 72u) {
                const uint4* src = reinterpret_cast<const uint4*>(
                    mla_layer_base + uint64_t(local_p) * mla_page_stride_elems + uint64_t(off) * 576ull);
                reinterpret_cast<uint4*>(dst)[ltid] = src[ltid];
            } else if (with_dsa && ltid < 88u) {
                const uint32_t di = ltid - 72u;
                const uint4* src = reinterpret_cast<const uint4*>(
                    dsa_layer_base_opt + uint64_t(local_p) * dsa_page_stride_elems + uint64_t(off) * 128ull);
                reinterpret_cast<uint4*>(dst + 1152u)[di] = src[di];
            }
        }
    }
    __syncthreads();

    const uint32_t gslot_ga  = COMM_V5_DECODE_GSLOTS + pslot * 2u + 1u;
    const uint32_t num_lp    = (prefix_len + 255u) >> 8u;
    const uint32_t slice_key = (page_off << 16u) | (page_cap & 0xFFFFu);
    const uint32_t op_tag    = with_dsa ? 0x5Au : 0x5Bu;
    const uint64_t ga_tag    = make_prefill_layout_tag(op_tag, prefix_len, slice_key, tok_bytes);
    prefill_publish_work_last_cta(
        mem, pslot, gslot_ga, gslot_ga, COMM_V5_OP_ALLGATHER_BULK,
        num_lp, prefix_len, slice_key,
        my_toks * tok_bytes, prefix_len, slice_key, ga_tag,
        PF_PHASE_GATHER_SENT, target_gen, false, 0u, 0ull);
}

__global__ __launch_bounds__(256, 2)
void prefill_sharded_prefix_kv_dsa_bulk_wait_kernel(
    CommV5DevMem mem,
    const uint32_t* __restrict__ rank_lps_dev,
    const uint32_t* __restrict__ rank_own_cnts_dev,
    uint32_t max_own_stride,
    uint32_t prefix_len,
    uint32_t page_off,
    uint32_t page_cap,
    __nv_bfloat16* __restrict__ out_mla_contig,
    __nv_bfloat16* __restrict__ out_dsa_contig_opt,
    uint32_t pslot)
{
    if (mem.loopback_mode != 0u || prefix_len == 0u || prefix_len > 65536u ||
        page_off > 0xFFFFu || page_cap == 0u || page_cap > 0xFFFFu ||
        max_own_stride == 0u || pslot >= COMM_V5_PREFILL_SLOTS ||
        !rank_lps_dev || !rank_own_cnts_dev || !out_mla_contig ||
        ((reinterpret_cast<uintptr_t>(out_mla_contig) & 15u) != 0u) ||
        (out_dsa_contig_opt != nullptr && ((reinterpret_cast<uintptr_t>(out_dsa_contig_opt) & 15u) != 0u))) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) set_gpu_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    const bool     with_dsa  = (out_dsa_contig_opt != nullptr);
    const uint32_t tok_bytes = with_dsa ? 1408u : 1152u;
    if (uint64_t(page_cap) * 256ull * uint64_t(tok_bytes) > uint64_t(mem.prefill_peer_bytes)) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) set_gpu_err(mem, COMM_V5_ERR_GPU_OVERFLOW);
        return;
    }
    const uint32_t num_lp    = (prefix_len + 255u) >> 8u;
    const uint32_t slice_key = (page_off << 16u) | (page_cap & 0xFFFFu);
    if (!claim_prefill_phase(mem, pslot, PF_PHASE_GATHER_SENT, PF_PHASE_GA_CLAIM, num_lp, prefix_len, slice_key)) {
        return;
    }

    const uint32_t gslot_ga   = COMM_V5_DECODE_GSLOTS + pslot * 2u + 1u;
    const uint64_t gather_seq = mem.ctl->prefill_pending_seq[pslot];
    const uint32_t op_tag     = with_dsa ? 0x5Au : 0x5Bu;
    const uint64_t ga_tag     = make_prefill_layout_tag(op_tag, prefix_len, slice_key, tok_bytes);

    if (!multi_cta_wait_peers(mem, gslot_ga, gather_seq, ga_tag, mem.active_rails, nullptr, 0u)) {
        return;
    }

    const uint32_t tid    = threadIdx.x;
    const uint32_t sub    = tid >> 7u;
    const uint32_t ltid   = tid & 127u;
    const uint8_t* self_p = mem.prefill_send +
        (uint64_t(pslot) * COMM_V5_MAX_RANKS + mem.rank) * mem.prefill_peer_bytes;

    for (uint32_t owner = 0u; owner < mem.ranks; owner++) {
        const uint32_t* own_lps = rank_lps_dev + uint64_t(owner) * max_own_stride;
#if KIMI_PREFILL_DSA_THRESH
        const uint32_t own_tot = sched_prefix_page_count(own_lps, rank_own_cnts_dev[owner], prefix_len);
#else
        const uint32_t own_tot = rank_own_cnts_dev[owner];
#endif
        const uint32_t cnt     = (own_tot > page_off) ? min(page_cap, own_tot - page_off) : 0u;
        if (cnt == 0u) continue;
        const uint32_t last_lp  = own_lps[page_off + cnt - 1u];
        const uint32_t base_pos = last_lp << 8u;
        const uint32_t last_rem = (prefix_len > base_pos) ? min(256u, prefix_len - base_pos) : 0u;
        const uint32_t own_toks = (cnt - 1u) * 256u + last_rem;
        const uint8_t* src_slice = (owner == mem.rank)
            ? self_p
            : (mem.prefill_recv + (uint64_t(pslot * 2u + 1u) * COMM_V5_MAX_RANKS + owner) * mem.prefill_peer_bytes);

        for (uint32_t t = (blockIdx.x << 1u) + sub; t < own_toks; t += (gridDim.x << 1u)) {
            const uint32_t j   = t >> 8u;
            const uint32_t off = t & 255u;
            const uint32_t lp  = own_lps[page_off + j];
            const uint32_t pos = (lp << 8u) + off;
            if (pos < prefix_len) {
                const uint8_t* src = src_slice + uint64_t(t) * tok_bytes;
                if (ltid < 72u) {
                    reinterpret_cast<uint4*>(out_mla_contig + uint64_t(pos) * 576ull)[ltid] =
                        reinterpret_cast<const uint4*>(src)[ltid];
                } else if (with_dsa && ltid < 88u) {
                    const uint32_t di = ltid - 72u;
                    reinterpret_cast<uint4*>(out_dsa_contig_opt + uint64_t(pos) * 128ull)[di] =
                        reinterpret_cast<const uint4*>(src + 1152u)[di];
                }
            }
        }
    }
    prefill_finish_phase_idle(mem, pslot, gslot_ga, tid);
}

// ============================================================================
// Row-owner router merge (local, no wire): the owner holds every rank's router shard, computes the rank-major
// [ranks, own_rows, top_k] candidate lists for its own rows and merges them with the exact block_bitonic
// comparator of prefill_bulk_ag_down_router_wait_kernel. Owned rows carry the sorted winners; all other rows
// carry invalid sentinels. A second merge of {one rank's sorted winners + sentinels} returns the same
// (biased, sig, id) list in the same order, so the receivers' ids and gates are bit-identical.
// ============================================================================
__global__ __launch_bounds__(256, 2)
void router_owner_merge_kernel(
    const CommV5RouterCand* __restrict__ shard_cands,
    uint32_t ranks,
    uint32_t top_k,
    uint32_t own_rows,
    uint32_t own_off,
    CommV5RouterCand* __restrict__ out_cands,
    uint32_t half_rows)
{
    __shared__ CommV5RouterCand sm_cands[COMM_V5_MAX_RANKS * COMM_V5_ROUTER_TOP_K];
    __shared__ SortCandV5       sm_top[48];
    __shared__ float            sm_win_biased[COMM_V5_ROUTER_TOP_K];
    __shared__ float            sm_win_sig[COMM_V5_ROUTER_TOP_K];
    __shared__ uint32_t         sm_win_id[COMM_V5_ROUTER_TOP_K];
    const uint32_t tid = threadIdx.x;
    const uint32_t tot = ranks * top_k;
    for (uint32_t row = blockIdx.x; row < half_rows; row += gridDim.x) {
        CommV5RouterCand* dst = out_cands + uint64_t(row) * top_k;
        if (row < own_off || row - own_off >= own_rows) {  // CTA-uniform branch
            if (tid < top_k) dst[tid] = CommV5RouterCand{-INFINITY, 0.0f, 0xFFFFFFFFu};
            continue;
        }
        const uint32_t lr = row - own_off;
        if (tid < tot) {
            const uint32_t rk = tid / top_k;
            const uint32_t ti = tid - rk * top_k;
            sm_cands[tid] = shard_cands[(uint64_t(rk) * own_rows + lr) * top_k + ti];
        }
        __syncthreads();
        block_bitonic_merge_topk(sm_cands, sm_top, tot, top_k, 1.0f, 0u,
                                 sm_win_biased, sm_win_sig, nullptr, sm_win_id, tid);
        __syncthreads();
        if (tid < top_k) dst[tid] = CommV5RouterCand{sm_win_biased[tid], sm_win_sig[tid], sm_win_id[tid]};
        __syncthreads();
    }
}

// ============================================================================
// DSA query-owner Top-K merge (lossless wire cut vs the all-to-all (score, pos) gather):
//   Phase A: scatter each row's local (score, pos) pairs to its row owner      (8 B/entry)
//   Phase B: the owner runs the unchanged rank-ordered merge (bridge side)
//   Phase C: gather only the winning uint32_t positions from every owner     (4 B/entry)
// Outbound per rank and entry: (5/6) * (8 + 4) = 10 B instead of 5 * 8 = 40 B.
// ============================================================================
static constexpr uint32_t PF_TAG_DSA_OWNER_SCAT = 0x61u;
static constexpr uint32_t PF_TAG_DSA_POS_GATHER = 0x62u;

// Per-peer slice bound shared by all four DSA owner-merge kernels (max owner rows * row bytes).
__device__ __forceinline__ bool dsa_owner_slice_fits(const CommV5DevMem& mem, uint32_t chunk_rows,
                                                     uint64_t row_bytes64) {
    const uint32_t max_o_rows = dev_owner_rows(0u, chunk_rows, mem.ranks);
    return row_bytes64 <= uint64_t(mem.prefill_peer_bytes) &&
           uint64_t(max_o_rows) * row_bytes64 <= uint64_t(mem.prefill_peer_bytes);
}

__global__ __launch_bounds__(256, 2)
void prefill_dsa_owner_scatter_send_kernel(
    CommV5DevMem mem,
    const float* __restrict__ local_scores,
    const uint32_t* __restrict__ local_pos,
    uint32_t chunk_rows,
    uint32_t keep_k,
    uint32_t pslot)
{
    if (mem.loopback_mode != 0u || !local_scores || !local_pos ||
        chunk_rows == 0u || chunk_rows > 0xFFFFu ||
        keep_k == 0u || keep_k > 0xFFFFu ||
        pslot >= COMM_V5_PREFILL_SLOTS) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) set_gpu_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    const uint64_t row_bytes64 = uint64_t(keep_k) * 8ull;
    if (!dsa_owner_slice_fits(mem, chunk_rows, row_bytes64)) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) set_gpu_err(mem, COMM_V5_ERR_GPU_OVERFLOW);
        return;
    }

    uint64_t target_gen = 0ull;
    if (!prefill_claim_and_gate_send(mem, pslot, target_gen)) return;

    const uint64_t gid    = uint64_t(blockIdx.x) * 256ull + threadIdx.x;
    const uint64_t stride = uint64_t(gridDim.x) * 256ull;
    for (uint32_t owner = 0u; owner < mem.ranks; owner++) {
        const uint32_t r0 = dev_owner_begin(owner, chunk_rows, mem.ranks);
        const uint32_t rc = dev_owner_rows(owner, chunk_rows, mem.ranks);
        if (rc == 0u) continue;
        uint2* dst = reinterpret_cast<uint2*>(
            mem.prefill_send + (uint64_t(pslot) * COMM_V5_MAX_RANKS + owner) * mem.prefill_peer_bytes);
        const uint64_t base_off = uint64_t(r0) * uint64_t(keep_k);
        const uint64_t n_items  = uint64_t(rc) * uint64_t(keep_k);
        for (uint64_t i = gid; i < n_items; i += stride) {
            uint2 pr;
            pr.x   = __float_as_uint(local_scores[base_off + i]);
            pr.y   = local_pos[base_off + i];
            dst[i] = pr;
        }
    }
    __syncthreads();

    const uint32_t gslot_sc  = COMM_V5_DECODE_GSLOTS + pslot * 2u;
    const uint32_t row_bytes = static_cast<uint32_t>(row_bytes64);
    const uint64_t sc_tag    = make_prefill_layout_tag(PF_TAG_DSA_OWNER_SCAT, chunk_rows, keep_k, 8u);
    prefill_publish_work_last_cta(
        mem, pslot, gslot_sc, gslot_sc, COMM_V5_OP_PREFILL_SCATTER,
        chunk_rows, keep_k, 8u,
        row_bytes, keep_k, 8u, sc_tag,
        PF_PHASE_SCATTER_SENT, target_gen, false, 0u, 0ull);
}

__global__ __launch_bounds__(256, 2)
void prefill_dsa_owner_scatter_wait_kernel(
    CommV5DevMem mem,
    void* __restrict__ out_rank_pairs,
    uint32_t chunk_rows,
    uint32_t keep_k,
    uint32_t pslot,
    uint32_t skip_wait = 0u)
{
    if (mem.loopback_mode != 0u ||
        chunk_rows == 0u || chunk_rows > 0xFFFFu ||
        keep_k == 0u || keep_k > 0xFFFFu ||
        pslot >= COMM_V5_PREFILL_SLOTS) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) set_gpu_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    const uint64_t row_bytes64 = uint64_t(keep_k) * 8ull;
    if (!dsa_owner_slice_fits(mem, chunk_rows, row_bytes64)) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) set_gpu_err(mem, COMM_V5_ERR_GPU_OVERFLOW);
        return;
    }
    const uint32_t my_rows = dev_owner_rows(mem.rank, chunk_rows, mem.ranks);
    if (my_rows > 0u && out_rank_pairs == nullptr) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) set_gpu_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }

    const uint32_t gslot_sc = COMM_V5_DECODE_GSLOTS + pslot * 2u;
    if (skip_wait != 0u) {
        if (!prefill_verify_1cta_wait_ready(mem, pslot, gslot_sc, PF_PHASE_RD_CLAIM,
                                            chunk_rows, keep_k, 8u)) {
            return;
        }
    } else {
        if (!claim_prefill_phase(mem, pslot, PF_PHASE_SCATTER_SENT, PF_PHASE_RD_CLAIM,
                                 chunk_rows, keep_k, 8u)) {
            return;
        }
        const uint64_t scatter_seq = mem.ctl->prefill_pending_seq[pslot];
        const uint64_t sc_tag      = make_prefill_layout_tag(PF_TAG_DSA_OWNER_SCAT, chunk_rows, keep_k, 8u);
        if (!multi_cta_wait_peers(mem, gslot_sc, scatter_seq, sc_tag, mem.active_rails, nullptr, 0u)) {
            return;
        }
    }

    if (my_rows > 0u) {
        const uint32_t gid        = blockIdx.x * 256u + threadIdx.x;
        const uint32_t stride     = gridDim.x * 256u;
        const uint32_t rank_bytes = my_rows * static_cast<uint32_t>(row_bytes64);
        const uint8_t* self_p     = mem.prefill_send +
            (uint64_t(pslot) * COMM_V5_MAX_RANKS + mem.rank) * mem.prefill_peer_bytes;
        uint8_t* dst_base = reinterpret_cast<uint8_t*>(out_rank_pairs);
        for (uint32_t src_rk = 0u; src_rk < mem.ranks; src_rk++) {
            const uint8_t* src_slice = (src_rk == mem.rank)
                ? self_p
                : (mem.prefill_recv + (uint64_t(pslot * 2u) * COMM_V5_MAX_RANKS + src_rk) * mem.prefill_peer_bytes);
            copy_bytes_grid(dst_base + uint64_t(src_rk) * rank_bytes, src_slice, rank_bytes, gid, stride);
        }
    }
    prefill_finish_phase_idle(mem, pslot, gslot_sc, threadIdx.x);
}

__global__ __launch_bounds__(256, 2)
void prefill_dsa_pos_gather_send_kernel(
    CommV5DevMem mem,
    const uint32_t* __restrict__ owner_pos,
    uint32_t chunk_rows,
    uint32_t keep_k,
    uint32_t pslot)
{
    if (mem.loopback_mode != 0u ||
        chunk_rows == 0u || chunk_rows > 0xFFFFu ||
        keep_k == 0u || keep_k > 0xFFFFu ||
        pslot >= COMM_V5_PREFILL_SLOTS) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) set_gpu_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    const uint64_t row_bytes64 = uint64_t(keep_k) * 4ull;
    if (!dsa_owner_slice_fits(mem, chunk_rows, row_bytes64)) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) set_gpu_err(mem, COMM_V5_ERR_GPU_OVERFLOW);
        return;
    }
    const uint32_t my_rows = dev_owner_rows(mem.rank, chunk_rows, mem.ranks);
    if (my_rows > 0u && owner_pos == nullptr) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) set_gpu_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }

    uint64_t target_gen = 0ull;
    if (!prefill_claim_and_gate_send(mem, pslot, target_gen)) return;

    const uint32_t row_bytes = static_cast<uint32_t>(row_bytes64);
    if (my_rows > 0u) {
        const uint32_t gid    = blockIdx.x * 256u + threadIdx.x;
        const uint32_t stride = gridDim.x * 256u;
        uint8_t* my_buf = mem.prefill_send +
            (uint64_t(pslot) * COMM_V5_MAX_RANKS + mem.rank) * mem.prefill_peer_bytes;
        copy_bytes_grid(my_buf, reinterpret_cast<const uint8_t*>(owner_pos), my_rows * row_bytes, gid, stride);
    }
    __syncthreads();

    const uint32_t gslot_ga = COMM_V5_DECODE_GSLOTS + pslot * 2u + 1u;
    const uint64_t ga_tag   = make_prefill_layout_tag(PF_TAG_DSA_POS_GATHER, chunk_rows, keep_k, 4u);
    prefill_publish_work_last_cta(
        mem, pslot, gslot_ga, gslot_ga, COMM_V5_OP_PREFILL_GATHER,
        chunk_rows, keep_k, 4u,
        row_bytes, keep_k, 4u, ga_tag,
        PF_PHASE_GATHER_SENT, target_gen, false, 0u, 0ull);
}

__global__ __launch_bounds__(256, 2)
void prefill_dsa_pos_gather_wait_kernel(
    CommV5DevMem mem,
    uint32_t* __restrict__ out_global_pos,
    uint32_t chunk_rows,
    uint32_t keep_k,
    uint32_t pslot,
    uint32_t skip_wait = 0u)
{
    if (mem.loopback_mode != 0u || !out_global_pos ||
        chunk_rows == 0u || chunk_rows > 0xFFFFu ||
        keep_k == 0u || keep_k > 0xFFFFu ||
        pslot >= COMM_V5_PREFILL_SLOTS) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) set_gpu_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    const uint64_t row_bytes64 = uint64_t(keep_k) * 4ull;
    if (!dsa_owner_slice_fits(mem, chunk_rows, row_bytes64)) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) set_gpu_err(mem, COMM_V5_ERR_GPU_OVERFLOW);
        return;
    }

    const uint32_t gslot_ga = COMM_V5_DECODE_GSLOTS + pslot * 2u + 1u;
    if (skip_wait != 0u) {
        if (!prefill_verify_1cta_wait_ready(mem, pslot, gslot_ga, PF_PHASE_GA_CLAIM,
                                            chunk_rows, keep_k, 4u)) {
            return;
        }
    } else {
        if (!claim_prefill_phase(mem, pslot, PF_PHASE_GATHER_SENT, PF_PHASE_GA_CLAIM,
                                 chunk_rows, keep_k, 4u)) {
            return;
        }
        const uint64_t gather_seq = mem.ctl->prefill_pending_seq[pslot];
        const uint64_t ga_tag     = make_prefill_layout_tag(PF_TAG_DSA_POS_GATHER, chunk_rows, keep_k, 4u);
        if (!multi_cta_wait_peers(mem, gslot_ga, gather_seq, ga_tag, mem.active_rails, nullptr, 0u)) {
            return;
        }
    }

    const uint32_t tid       = threadIdx.x;
    const uint32_t gid       = blockIdx.x * 256u + tid;
    const uint32_t stride    = gridDim.x * 256u;
    const uint32_t row_bytes = static_cast<uint32_t>(row_bytes64);
    const uint8_t* self_p    = mem.prefill_send +
        (uint64_t(pslot) * COMM_V5_MAX_RANKS + mem.rank) * mem.prefill_peer_bytes;
    uint8_t* dst_base = reinterpret_cast<uint8_t*>(out_global_pos);

    for (uint32_t owner = 0u; owner < mem.ranks; owner++) {
        const uint32_t r0 = dev_owner_begin(owner, chunk_rows, mem.ranks);
        const uint32_t rc = dev_owner_rows(owner, chunk_rows, mem.ranks);
        if (rc == 0u) continue;
        const uint8_t* src_slice = (owner == mem.rank)
            ? self_p
            : (mem.prefill_recv + (uint64_t(pslot * 2u + 1u) * COMM_V5_MAX_RANKS + owner) * mem.prefill_peer_bytes);
        copy_bytes_grid(dst_base + uint64_t(r0) * row_bytes, src_slice, rc * row_bytes, gid, stride);
    }
    prefill_finish_phase_idle(mem, pslot, gslot_ga, tid);
}

}  // namespace kimi_comm_v5

// ============================================================================
// Public C Launchers
// ============================================================================
extern "C" {

static inline void prefill_check_cuda_err(const CommV5DevMem* mem, cudaError_t pre_err) {
    if (pre_err == cudaSuccess) {
        cudaError_t ce = cudaGetLastError();
        if (ce != cudaSuccess) {
            kimi_comm_v5::host_record_err(mem, COMM_V5_ERR_CUDA);
        }
    }
}

static std::atomic<int> g_pf_wait_1cta{0};

static inline bool pf_wait_1cta_enabled() {
    return g_pf_wait_1cta.load(std::memory_order_acquire) != 0;
}

void kimi_comm_v5_set_pf_wait_1cta(int enable) {
    g_pf_wait_1cta.store(enable ? 1 : 0, std::memory_order_release);
}

int kimi_comm_v5_get_pf_wait_1cta(void) {
    return pf_wait_1cta_enabled() ? 1 : 0;
}

static inline uint32_t prefill_grid(const CommV5DevMem* mem, uint64_t work_units) {
    uint32_t hw_cap = (mem->max_wait_ctas > 0u) ? mem->max_wait_ctas : 48u;
    uint32_t cap = (hw_cap < 16u) ? hw_cap : 16u;
    if (work_units < 1ull) return 1u;
    return (work_units > uint64_t(cap)) ? cap : static_cast<uint32_t>(work_units);
}

void kimi_comm_v5_prefill_scatter_send_bf16(
    const CommV5DevMem* mem, const comm_v5_bf16_t* local_in,
    uint32_t chunk_rows, uint32_t cols, uint32_t prefill_slot, cudaStream_t stream)
{
    if (!mem || !mem->ctl) return;
    if (!local_in || chunk_rows == 0u || cols == 0u || prefill_slot >= COMM_V5_PREFILL_SLOTS || mem->loopback_mode) {
        kimi_comm_v5::host_record_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    uint32_t max_r = kimi_comm_v5_owner_row_count(0u, chunk_rows, mem->ranks);
    cudaError_t pre = cudaPeekAtLastError();
    kimi_comm_v5::prefill_scatter_send_kernel<__nv_bfloat16><<<prefill_grid(mem, max_r), 256, 0, stream>>>(
        *mem, local_in, chunk_rows, cols, prefill_slot);
    prefill_check_cuda_err(mem, pre);
}

void kimi_comm_v5_prefill_scatter_send_f32(
    const CommV5DevMem* mem, const float* local_in,
    uint32_t chunk_rows, uint32_t cols, uint32_t prefill_slot, cudaStream_t stream)
{
    if (!mem || !mem->ctl) return;
    if (!local_in || chunk_rows == 0u || cols == 0u || prefill_slot >= COMM_V5_PREFILL_SLOTS || mem->loopback_mode) {
        kimi_comm_v5::host_record_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    uint32_t max_r = kimi_comm_v5_owner_row_count(0u, chunk_rows, mem->ranks);
    cudaError_t pre = cudaPeekAtLastError();
    kimi_comm_v5::prefill_scatter_send_kernel<float><<<prefill_grid(mem, max_r), 256, 0, stream>>>(
        *mem, local_in, chunk_rows, cols, prefill_slot);
    prefill_check_cuda_err(mem, pre);
}

void kimi_comm_v5_prefill_owner_reduce_send_bf16(
    const CommV5DevMem* mem, comm_v5_bf16_t* owner_out_opt,
    uint32_t chunk_rows, uint32_t cols, uint32_t prefill_slot, cudaStream_t stream)
{
    if (!mem || !mem->ctl) return;
    if (chunk_rows == 0u || cols == 0u || prefill_slot >= COMM_V5_PREFILL_SLOTS || mem->loopback_mode) {
        kimi_comm_v5::host_record_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    uint32_t my_r  = kimi_comm_v5_owner_row_count(mem->rank, chunk_rows, mem->ranks);
    uint64_t tiles = (uint64_t(my_r) * uint64_t(cols) + 2047ull) / 2048ull;
    cudaError_t pre = cudaPeekAtLastError();
    kimi_comm_v5::prefill_owner_reduce_send_bf16_kernel<<<prefill_grid(mem, tiles), 256, 0, stream>>>(
        *mem, owner_out_opt, chunk_rows, cols, prefill_slot);
    prefill_check_cuda_err(mem, pre);
}

void kimi_comm_v5_prefill_owner_reduce_send_f32(
    const CommV5DevMem* mem, float* owner_out_opt,
    uint32_t chunk_rows, uint32_t cols, uint32_t prefill_slot, cudaStream_t stream)
{
    if (!mem || !mem->ctl) return;
    if (chunk_rows == 0u || cols == 0u || prefill_slot >= COMM_V5_PREFILL_SLOTS || mem->loopback_mode) {
        kimi_comm_v5::host_record_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    uint32_t my_r  = kimi_comm_v5_owner_row_count(mem->rank, chunk_rows, mem->ranks);
    uint64_t tiles = (uint64_t(my_r) * uint64_t(cols) + 1023ull) / 1024ull;
    cudaError_t pre = cudaPeekAtLastError();
    kimi_comm_v5::prefill_owner_reduce_send_f32_kernel<<<prefill_grid(mem, tiles), 256, 0, stream>>>(
        *mem, owner_out_opt, chunk_rows, cols, prefill_slot);
    prefill_check_cuda_err(mem, pre);
}

void kimi_comm_v5_prefill_gather_wait_bf16(
    const CommV5DevMem* mem, comm_v5_bf16_t* out_bf16,
    uint32_t chunk_rows, uint32_t cols, uint32_t prefill_slot, cudaStream_t stream)
{
    if (!mem || !mem->ctl) return;
    if (!out_bf16 || chunk_rows == 0u || cols == 0u || prefill_slot >= COMM_V5_PREFILL_SLOTS || mem->loopback_mode) {
        kimi_comm_v5::host_record_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    uint32_t max_r = kimi_comm_v5_owner_row_count(0u, chunk_rows, mem->ranks);
    cudaError_t pre = cudaPeekAtLastError();
    kimi_comm_v5::prefill_gather_wait_kernel<__nv_bfloat16><<<prefill_grid(mem, max_r), 256, 0, stream>>>(
        *mem, out_bf16, chunk_rows, cols, prefill_slot);
    prefill_check_cuda_err(mem, pre);
}

void kimi_comm_v5_prefill_gather_wait_f32(
    const CommV5DevMem* mem, float* out_f32,
    uint32_t chunk_rows, uint32_t cols, uint32_t prefill_slot, cudaStream_t stream)
{
    if (!mem || !mem->ctl) return;
    if (!out_f32 || chunk_rows == 0u || cols == 0u || prefill_slot >= COMM_V5_PREFILL_SLOTS || mem->loopback_mode) {
        kimi_comm_v5::host_record_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    uint32_t max_r = kimi_comm_v5_owner_row_count(0u, chunk_rows, mem->ranks);
    cudaError_t pre = cudaPeekAtLastError();
    kimi_comm_v5::prefill_gather_wait_kernel<float><<<prefill_grid(mem, max_r), 256, 0, stream>>>(
        *mem, out_f32, chunk_rows, cols, prefill_slot);
    prefill_check_cuda_err(mem, pre);
}

void kimi_comm_v5_prefill_bulk_ag_down_router_send(
    const CommV5DevMem* mem,
    const CommV5DownRouterDesc* desc,
    const comm_v5_bf16_t* local_down_bf16,
    const CommV5RouterCand* local_cands,
    uint32_t rows,
    uint32_t prefill_slot,
    cudaStream_t stream)
{
    if (!mem || !mem->ctl) return;
    uint32_t top_k = 0u;
    if (!desc || !local_cands || rows == 0u || prefill_slot >= COMM_V5_PREFILL_SLOTS || mem->loopback_mode ||
        !kimi_comm_v5::dr_validate_desc(*desc, mem->ranks, 131072u, top_k) ||
        (desc->down_cols[mem->rank] > 0u && !local_down_bf16)) {
        kimi_comm_v5::host_record_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    cudaError_t pre = cudaPeekAtLastError();
    kimi_comm_v5::prefill_bulk_ag_down_router_send_kernel<<<prefill_grid(mem, rows), 256, 0, stream>>>(
        *mem, *desc, local_down_bf16, local_cands, rows, prefill_slot);
    prefill_check_cuda_err(mem, pre);
}

void kimi_comm_v5_prefill_bulk_ag_down_router_wait(
    const CommV5DevMem* mem,
    const CommV5DownRouterDesc* desc,
    comm_v5_bf16_t* out_down_bf16,
    float* out_router_biased_opt,
    float* out_router_sig_opt,
    float* out_router_gates_opt,
    uint32_t* out_router_ids,
    uint32_t rows,
    uint32_t prefill_slot,
    cudaStream_t stream)
{
    if (!mem || !mem->ctl) return;
    uint32_t top_k = 0u;
    if (!desc || !out_down_bf16 || !out_router_ids || rows == 0u ||
        prefill_slot >= COMM_V5_PREFILL_SLOTS || mem->loopback_mode ||
        !kimi_comm_v5::dr_validate_desc(*desc, mem->ranks, 131072u, top_k)) {
        kimi_comm_v5::host_record_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    uint32_t use_bitonic = 1u;
    cudaError_t pre = cudaPeekAtLastError();
    kimi_comm_v5::prefill_bulk_ag_down_router_wait_kernel<<<prefill_grid(mem, rows), 256, 0, stream>>>(
        *mem, *desc, out_down_bf16, out_router_biased_opt, out_router_sig_opt,
        out_router_gates_opt, out_router_ids, rows, prefill_slot, use_bitonic);
    prefill_check_cuda_err(mem, pre);
}

void kimi_comm_v5_prefill_col_scatter_send_f32(
    const CommV5DevMem* mem,
    const CommV5ColSliceDesc* col_desc,
    const float* local_shared_f32,
    uint32_t chunk_rows,
    uint32_t prefill_slot,
    cudaStream_t stream)
{
    if (!mem || !mem->ctl) return;
    if (!col_desc || !local_shared_f32 || chunk_rows == 0u || prefill_slot >= COMM_V5_PREFILL_SLOTS ||
        mem->loopback_mode || !kimi_comm_v5::col_validate_desc(*col_desc, mem->ranks)) {
        kimi_comm_v5::host_record_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    cudaError_t pre = cudaPeekAtLastError();
    kimi_comm_v5::prefill_col_scatter_send_f32_kernel<<<prefill_grid(mem, chunk_rows), 256, 0, stream>>>(
        *mem, *col_desc, local_shared_f32, chunk_rows, prefill_slot);
    prefill_check_cuda_err(mem, pre);
}

void kimi_comm_v5_prefill_col_owner_reduce_f32(
    const CommV5DevMem* mem,
    const CommV5ColSliceDesc* col_desc,
    float* owner_out_f32,
    uint32_t chunk_rows,
    uint32_t prefill_slot,
    cudaStream_t stream)
{
    if (!mem || !mem->ctl) return;
    if (!col_desc || !owner_out_f32 || chunk_rows == 0u || prefill_slot >= COMM_V5_PREFILL_SLOTS ||
        mem->loopback_mode || !kimi_comm_v5::col_validate_desc(*col_desc, mem->ranks)) {
        kimi_comm_v5::host_record_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    uint64_t tiles = (uint64_t(chunk_rows) * uint64_t(col_desc->col_cnts[mem->rank]) + 1023ull) / 1024ull;
    const uint32_t skip_wait = pf_wait_1cta_enabled() ? 1u : 0u;
    cudaError_t pre = cudaPeekAtLastError();
    if (skip_wait != 0u) {
        const uint64_t sc_tag = kimi_comm_v5::make_prefill_layout_tag(
            COMM_V5_OP_PREFILL_COL_SCAT, chunk_rows, col_desc->total_cols, 4u);
        kimi_comm_v5::prefill_wait_peers_1cta_kernel<<<1, 32, 0, stream>>>(
            *mem, prefill_slot, 0u, chunk_rows, col_desc->total_cols, 4u, sc_tag);
    }
    kimi_comm_v5::prefill_col_owner_reduce_f32_kernel<<<prefill_grid(mem, tiles), 256, 0, stream>>>(
        *mem, *col_desc, owner_out_f32, chunk_rows, prefill_slot, skip_wait);
    prefill_check_cuda_err(mem, pre);
}

void kimi_comm_v5_prefill_bulk_ag_up_residual_send(
    const CommV5DevMem* mem,
    const CommV5ColSliceDesc* col_desc,
    const comm_v5_bf16_t* local_up_bf16,
    const float* owner_shared_f32,
    const comm_v5_bf16_t* dst_prefix,
    uint32_t chunk_rows,
    uint32_t prefill_slot,
    cudaStream_t stream)
{
    if (!mem || !mem->ctl) return;
    if (!col_desc || !local_up_bf16 || !dst_prefix || chunk_rows == 0u ||
        prefill_slot >= COMM_V5_PREFILL_SLOTS || mem->loopback_mode ||
        !kimi_comm_v5::col_validate_desc(*col_desc, mem->ranks)) {
        kimi_comm_v5::host_record_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    uint64_t tiles = (uint64_t(chunk_rows) * uint64_t(col_desc->col_cnts[mem->rank]) + 511ull) / 512ull;
    cudaError_t pre = cudaPeekAtLastError();
    kimi_comm_v5::prefill_bulk_ag_up_residual_send_kernel<<<prefill_grid(mem, tiles), 256, 0, stream>>>(
        *mem, *col_desc, local_up_bf16, owner_shared_f32, dst_prefix, chunk_rows, prefill_slot);
    prefill_check_cuda_err(mem, pre);
}

void kimi_comm_v5_prefill_bulk_ag_up_residual_wait(
    const CommV5DevMem* mem,
    const CommV5ColSliceDesc* col_desc,
    comm_v5_bf16_t* dst_prefix,
    uint32_t chunk_rows,
    uint32_t prefill_slot,
    cudaStream_t stream)
{
    if (!mem || !mem->ctl) return;
    if (!col_desc || !dst_prefix || chunk_rows == 0u || prefill_slot >= COMM_V5_PREFILL_SLOTS ||
        mem->loopback_mode || !kimi_comm_v5::col_validate_desc(*col_desc, mem->ranks)) {
        kimi_comm_v5::host_record_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    cudaError_t pre = cudaPeekAtLastError();
    kimi_comm_v5::prefill_bulk_ag_up_residual_wait_kernel<<<prefill_grid(mem, chunk_rows), 256, 0, stream>>>(
        *mem, *col_desc, dst_prefix, chunk_rows, prefill_slot);
    prefill_check_cuda_err(mem, pre);
}

void kimi_comm_v5_prefill_owner_reduce_only_f32(
    const CommV5DevMem* mem,
    float* owner_out_f32,
    uint32_t chunk_rows,
    uint32_t cols,
    uint32_t prefill_slot,
    cudaStream_t stream)
{
    if (!mem || !mem->ctl) return;
    uint32_t my_r = kimi_comm_v5_owner_row_count(mem->rank, chunk_rows, mem->ranks);
    if (chunk_rows == 0u || cols == 0u || prefill_slot >= COMM_V5_PREFILL_SLOTS || mem->loopback_mode ||
        (my_r > 0u && !owner_out_f32)) {
        kimi_comm_v5::host_record_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    uint64_t tiles = (uint64_t(my_r) * uint64_t(cols) + 1023ull) / 1024ull;
    cudaError_t pre = cudaPeekAtLastError();
    kimi_comm_v5::prefill_owner_reduce_only_f32_kernel<<<prefill_grid(mem, tiles), 256, 0, stream>>>(
        *mem, owner_out_f32, chunk_rows, cols, prefill_slot);
    prefill_check_cuda_err(mem, pre);
}

void kimi_comm_v5_prefill_row_col_scatter_send_f32(
    const CommV5DevMem* mem,
    const float* local_in,
    uint32_t total_rows,
    uint32_t total_cols,
    uint32_t col_off,
    uint32_t slice_cols,
    uint32_t prefill_slot,
    cudaStream_t stream)
{
    if (!mem || !mem->ctl) return;
    if (!local_in ||
        total_rows == 0u || total_rows > 0xFFFFu ||
        total_cols == 0u || slice_cols == 0u ||
        col_off > 0xFFFFu || slice_cols > 0xFFFFu ||
        uint64_t(col_off) + uint64_t(slice_cols) > uint64_t(total_cols) ||
        prefill_slot >= COMM_V5_PREFILL_SLOTS || mem->loopback_mode) {
        kimi_comm_v5::host_record_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    const uint32_t max_o_rows  = kimi_comm_v5_owner_row_count(0u, total_rows, mem->ranks);
    const uint64_t row_bytes64 = uint64_t(slice_cols) * 4ull;
    if (row_bytes64 > uint64_t(mem->prefill_peer_bytes) ||
        uint64_t(max_o_rows) * row_bytes64 > uint64_t(mem->prefill_peer_bytes)) {
        kimi_comm_v5::host_record_err(mem, COMM_V5_ERR_GPU_OVERFLOW);
        return;
    }
    const uint64_t tiles = (uint64_t(max_o_rows) * uint64_t(slice_cols) + 1023ull) / 1024ull;
    cudaError_t pre = cudaPeekAtLastError();
    kimi_comm_v5::prefill_row_col_scatter_send_f32_kernel<<<prefill_grid(mem, tiles), 256, 0, stream>>>(
        *mem, local_in, total_rows, total_cols, col_off, slice_cols, prefill_slot);
    prefill_check_cuda_err(mem, pre);
}

void kimi_comm_v5_prefill_postwht_scatter_send(
    const CommV5DevMem* mem,
    const float* accum_q14,
    const uint32_t* sign_ok,
    const uint32_t* sign_mask,
    uint32_t total_rows,
    uint32_t total_cols,
    uint32_t col_off,
    uint32_t slice_cols,
    uint32_t discard_accum,
    uint32_t prefill_slot,
    cudaStream_t stream)
{
    if (!mem || !mem->ctl) return;
    if (!accum_q14 || !sign_ok || !sign_mask ||
        (reinterpret_cast<uintptr_t>(accum_q14) & 127u) != 0u ||
        total_rows == 0u || total_rows > 0xFFFFu || total_cols == 0u || slice_cols == 0u ||
        ((total_cols | col_off | slice_cols) & 127u) != 0u ||
        uint64_t(col_off) + uint64_t(slice_cols) > uint64_t(total_cols) ||
        prefill_slot >= COMM_V5_PREFILL_SLOTS || mem->loopback_mode) {
        kimi_comm_v5::host_record_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    const uint32_t max_o_rows = kimi_comm_v5_owner_row_count(0u, total_rows, mem->ranks);
    if (uint64_t(max_o_rows) * uint64_t(slice_cols) * 4ull > uint64_t(mem->prefill_peer_bytes)) {
        kimi_comm_v5::host_record_err(mem, COMM_V5_ERR_GPU_OVERFLOW);
        return;
    }
    const uint64_t tiles = (uint64_t(max_o_rows) * uint64_t(slice_cols) + 1023ull) / 1024ull;
    cudaError_t pre = cudaPeekAtLastError();
    kimi_comm_v5::prefill_postwht_scatter_send_kernel<<<prefill_grid(mem, tiles), 256, 0, stream>>>(
        *mem, reinterpret_cast<const int32_t*>(accum_q14), sign_ok, sign_mask,
        total_rows, total_cols, col_off, slice_cols, discard_accum ? 1u : 0u, prefill_slot);
    prefill_check_cuda_err(mem, pre);
}

void kimi_comm_v5_prefill_row_col_owner_reduce_f32(
    const CommV5DevMem* mem,
    float* owner_out_f32,
    uint32_t total_rows,
    uint32_t total_cols,
    uint32_t col_off,
    uint32_t slice_cols,
    uint32_t prefill_slot,
    cudaStream_t stream)
{
    if (!mem || !mem->ctl) return;
    const uint32_t my_rows = kimi_comm_v5_owner_row_count(mem->rank, total_rows, mem->ranks);
    if (total_rows == 0u || total_rows > 0xFFFFu ||
        total_cols == 0u || slice_cols == 0u ||
        col_off > 0xFFFFu || slice_cols > 0xFFFFu ||
        uint64_t(col_off) + uint64_t(slice_cols) > uint64_t(total_cols) ||
        prefill_slot >= COMM_V5_PREFILL_SLOTS || mem->loopback_mode ||
        (my_rows > 0u && !owner_out_f32)) {
        kimi_comm_v5::host_record_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    const uint32_t max_o_rows  = kimi_comm_v5_owner_row_count(0u, total_rows, mem->ranks);
    const uint64_t row_bytes64 = uint64_t(slice_cols) * 4ull;
    if (row_bytes64 > uint64_t(mem->prefill_peer_bytes) ||
        uint64_t(max_o_rows) * row_bytes64 > uint64_t(mem->prefill_peer_bytes)) {
        kimi_comm_v5::host_record_err(mem, COMM_V5_ERR_GPU_OVERFLOW);
        return;
    }
    const uint64_t tiles          = (uint64_t(my_rows) * uint64_t(slice_cols) + 1023ull) / 1024ull;
    const uint32_t skip_wait      = pf_wait_1cta_enabled() ? 1u : 0u;
    const uint32_t col_key        = (col_off << 16u) | (slice_cols & 0xFFFFu);
    const uint32_t pending_ebytes = (col_off << 16u) | 4u;
    cudaError_t pre = cudaPeekAtLastError();
    if (skip_wait != 0u) {
        const uint64_t sc_tag = kimi_comm_v5::make_prefill_layout_tag(
            kimi_comm_v5::PF_TAG_ROW_COL_SCAT_F32, total_rows, col_key, total_cols);
        kimi_comm_v5::prefill_wait_peers_1cta_kernel<<<1, 32, 0, stream>>>(
            *mem, prefill_slot, 0u, total_rows, slice_cols, pending_ebytes, sc_tag);
    }
    kimi_comm_v5::prefill_row_col_owner_reduce_f32_kernel<<<prefill_grid(mem, tiles), 256, 0, stream>>>(
        *mem, owner_out_f32, total_rows, total_cols, col_off, slice_cols, prefill_slot, skip_wait);
    prefill_check_cuda_err(mem, pre);
}

void kimi_comm_v5_prefill_routed_mxfp8_gather_send(
    const CommV5DevMem* mem,
    const uint8_t* owner_fp8,
    const uint8_t* owner_sc,
    uint32_t chunk_rows,
    uint32_t cols,
    uint32_t prefill_slot,
    cudaStream_t stream)
{
    if (!mem || !mem->ctl) return;
    uint32_t my_r = kimi_comm_v5_owner_row_count(mem->rank, chunk_rows, mem->ranks);
    if (chunk_rows == 0u || cols == 0u || (cols & 31u) != 0u || prefill_slot >= COMM_V5_PREFILL_SLOTS ||
        mem->loopback_mode || (my_r > 0u && (!owner_fp8 || !owner_sc))) {
        kimi_comm_v5::host_record_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    cudaError_t pre = cudaPeekAtLastError();
    kimi_comm_v5::prefill_routed_mxfp8_gather_send_kernel<<<prefill_grid(mem, my_r), 256, 0, stream>>>(
        *mem, owner_fp8, owner_sc, chunk_rows, cols, prefill_slot);
    prefill_check_cuda_err(mem, pre);
}

void kimi_comm_v5_prefill_routed_mxfp8_gather_wait(
    const CommV5DevMem* mem,
    uint8_t* out_fp8,
    uint8_t* out_sc,
    uint32_t chunk_rows,
    uint32_t cols,
    uint32_t prefill_slot,
    cudaStream_t stream)
{
    if (!mem || !mem->ctl) return;
    if (!out_fp8 || !out_sc || chunk_rows == 0u || cols == 0u || (cols & 31u) != 0u ||
        prefill_slot >= COMM_V5_PREFILL_SLOTS || mem->loopback_mode) {
        kimi_comm_v5::host_record_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    uint32_t max_r = kimi_comm_v5_owner_row_count(0u, chunk_rows, mem->ranks);
    cudaError_t pre = cudaPeekAtLastError();
    kimi_comm_v5::prefill_routed_mxfp8_gather_wait_kernel<<<prefill_grid(mem, max_r), 256, 0, stream>>>(
        *mem, out_fp8, out_sc, chunk_rows, cols, prefill_slot);
    prefill_check_cuda_err(mem, pre);
}

void kimi_comm_v5_prefill_sp_rs_send_bf16(
    const CommV5DevMem* mem,
    const comm_v5_bf16_t* local_in,
    uint32_t total_rows,
    uint32_t cols,
    uint32_t slice_off,
    uint32_t slice_cap,
    uint32_t prefill_slot,
    cudaStream_t stream)
{
    if (!mem || !mem->ctl) return;
    if (!local_in || total_rows == 0u || cols == 0u || slice_cap == 0u ||
        prefill_slot >= COMM_V5_PREFILL_SLOTS || mem->loopback_mode) {
        kimi_comm_v5::host_record_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    uint32_t max_tot = kimi_comm_v5_owner_row_count(0u, total_rows, mem->ranks);
    uint32_t max_cnt = (max_tot > slice_off) ? ((max_tot - slice_off < slice_cap) ? (max_tot - slice_off) : slice_cap) : 1u;
    cudaError_t pre = cudaPeekAtLastError();
    kimi_comm_v5::prefill_sp_rs_send_bf16_kernel<<<prefill_grid(mem, max_cnt), 256, 0, stream>>>(
        *mem, local_in, total_rows, cols, slice_off, slice_cap, prefill_slot);
    prefill_check_cuda_err(mem, pre);
}

void kimi_comm_v5_prefill_sp_rs_reduce_add_bf16(
    const CommV5DevMem* mem,
    comm_v5_bf16_t* dst_prefix_sp,
    uint32_t total_rows,
    uint32_t cols,
    uint32_t slice_off,
    uint32_t slice_cap,
    uint32_t prefill_slot,
    cudaStream_t stream)
{
    if (!mem || !mem->ctl) return;
    uint32_t my_tot = kimi_comm_v5_owner_row_count(mem->rank, total_rows, mem->ranks);
    uint32_t my_cnt = (my_tot > slice_off) ? ((my_tot - slice_off < slice_cap) ? (my_tot - slice_off) : slice_cap) : 0u;
    if (total_rows == 0u || cols == 0u || slice_cap == 0u ||
        prefill_slot >= COMM_V5_PREFILL_SLOTS || mem->loopback_mode || (my_cnt > 0u && !dst_prefix_sp)) {
        kimi_comm_v5::host_record_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    uint64_t tiles = (uint64_t(my_cnt) * uint64_t(cols) + 2047ull) / 2048ull;
    const uint32_t skip_wait = pf_wait_1cta_enabled() ? 1u : 0u;
    cudaError_t pre = cudaPeekAtLastError();
    if (skip_wait != 0u) {
        const uint32_t slice_key = (slice_off << 16u) | (slice_cap & 0xFFFFu);
        const uint64_t sc_tag    = kimi_comm_v5::make_prefill_layout_tag(0x51u, total_rows, slice_key, cols);
        kimi_comm_v5::prefill_wait_peers_1cta_kernel<<<1, 32, 0, stream>>>(
            *mem, prefill_slot, 0u, total_rows, cols, slice_key, sc_tag);
    }
    kimi_comm_v5::prefill_sp_rs_reduce_add_bf16_kernel<<<prefill_grid(mem, tiles), 256, 0, stream>>>(
        *mem, dst_prefix_sp, total_rows, cols, slice_off, slice_cap, prefill_slot, skip_wait);
    prefill_check_cuda_err(mem, pre);
}

void kimi_comm_v5_prefill_sp_ag_mxfp8_send(
    const CommV5DevMem* mem,
    const uint8_t* owner_fp8,
    const uint8_t* owner_sc,
    uint32_t total_rows,
    uint32_t cols,
    uint32_t slice_off,
    uint32_t slice_cap,
    uint32_t prefill_slot,
    cudaStream_t stream)
{
    if (!mem || !mem->ctl) return;
    uint32_t my_tot = kimi_comm_v5_owner_row_count(mem->rank, total_rows, mem->ranks);
    uint32_t my_cnt = (my_tot > slice_off) ? ((my_tot - slice_off < slice_cap) ? (my_tot - slice_off) : slice_cap) : 0u;
    if (total_rows == 0u || cols == 0u || (cols & 31u) != 0u || slice_cap == 0u ||
        prefill_slot >= COMM_V5_PREFILL_SLOTS || mem->loopback_mode ||
        (my_cnt > 0u && (!owner_fp8 || !owner_sc))) {
        kimi_comm_v5::host_record_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    cudaError_t pre = cudaPeekAtLastError();
    kimi_comm_v5::prefill_sp_ag_mxfp8_send_kernel<<<prefill_grid(mem, my_cnt), 256, 0, stream>>>(
        *mem, owner_fp8, owner_sc, total_rows, cols, slice_off, slice_cap, prefill_slot);
    prefill_check_cuda_err(mem, pre);
}

void kimi_comm_v5_prefill_sp_ag_mxfp8_wait(
    const CommV5DevMem* mem,
    uint8_t* out_fp8,
    uint8_t* out_sc,
    uint32_t total_rows,
    uint32_t cols,
    uint32_t slice_off,
    uint32_t slice_cap,
    uint32_t prefill_slot,
    cudaStream_t stream)
{
    if (!mem || !mem->ctl) return;
    if (!out_fp8 || !out_sc || total_rows == 0u || cols == 0u || (cols & 31u) != 0u ||
        slice_cap == 0u || prefill_slot >= COMM_V5_PREFILL_SLOTS || mem->loopback_mode) {
        kimi_comm_v5::host_record_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    uint32_t max_tot = kimi_comm_v5_owner_row_count(0u, total_rows, mem->ranks);
    uint32_t max_cnt = (max_tot > slice_off) ? ((max_tot - slice_off < slice_cap) ? (max_tot - slice_off) : slice_cap) : 1u;
    const uint32_t skip_wait = pf_wait_1cta_enabled() ? 1u : 0u;
    cudaError_t pre = cudaPeekAtLastError();
    if (skip_wait != 0u) {
        const uint32_t slice_key = (slice_off << 16u) | (slice_cap & 0xFFFFu);
        const uint64_t ga_tag    = kimi_comm_v5::make_prefill_layout_tag(0x52u, total_rows, slice_key, cols);
        kimi_comm_v5::prefill_wait_peers_1cta_kernel<<<1, 32, 0, stream>>>(
            *mem, prefill_slot, 1u, total_rows, cols, slice_key, ga_tag);
    }
    kimi_comm_v5::prefill_sp_ag_mxfp8_wait_kernel<<<prefill_grid(mem, max_cnt), 256, 0, stream>>>(
        *mem, out_fp8, out_sc, total_rows, cols, slice_off, slice_cap, prefill_slot, skip_wait);
    prefill_check_cuda_err(mem, pre);
}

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
    cudaStream_t stream)
{
    if (!mem || !mem->ctl) return;
    bool with_mxfp8 = (owner_fp8_opt != nullptr || owner_sc_opt != nullptr);
    uint32_t my_tot = kimi_comm_v5_owner_row_count(mem->rank, total_rows, mem->ranks);
    uint32_t my_cnt = (my_tot > slice_off) ? ((my_tot - slice_off < slice_cap) ? (my_tot - slice_off) : slice_cap) : 0u;
    if (total_rows == 0u || cols == 0u || slice_cap == 0u ||
        prefill_slot >= COMM_V5_PREFILL_SLOTS || mem->loopback_mode ||
        (with_mxfp8 && (!owner_fp8_opt || !owner_sc_opt || (cols & 31u) != 0u)) ||
        (my_cnt > 0u && !owner_bf16)) {
        kimi_comm_v5::host_record_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    cudaError_t pre = cudaPeekAtLastError();
    kimi_comm_v5::prefill_sp_ag_bf16_send_kernel<<<prefill_grid(mem, my_cnt), 256, 0, stream>>>(
        *mem, owner_bf16, owner_fp8_opt, owner_sc_opt, total_rows, cols, slice_off, slice_cap, prefill_slot);
    prefill_check_cuda_err(mem, pre);
}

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
    cudaStream_t stream)
{
    if (!mem || !mem->ctl) return;
    bool with_mxfp8 = (out_fp8_opt != nullptr || out_sc_opt != nullptr);
    if (!out_bf16 || total_rows == 0u || cols == 0u || slice_cap == 0u ||
        prefill_slot >= COMM_V5_PREFILL_SLOTS || mem->loopback_mode ||
        (with_mxfp8 && (!out_fp8_opt || !out_sc_opt || (cols & 31u) != 0u))) {
        kimi_comm_v5::host_record_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    uint32_t max_tot = kimi_comm_v5_owner_row_count(0u, total_rows, mem->ranks);
    uint32_t max_cnt = (max_tot > slice_off) ? ((max_tot - slice_off < slice_cap) ? (max_tot - slice_off) : slice_cap) : 1u;
    const uint32_t skip_wait = pf_wait_1cta_enabled() ? 1u : 0u;
    cudaError_t pre = cudaPeekAtLastError();
    if (skip_wait != 0u) {
        const uint32_t slice_key = (slice_off << 16u) | (slice_cap & 0xFFFFu);
        const uint32_t op_tag    = with_mxfp8 ? 0x54u : 0x53u;
        const uint64_t ga_tag    = kimi_comm_v5::make_prefill_layout_tag(op_tag, total_rows, slice_key, cols);
        kimi_comm_v5::prefill_wait_peers_1cta_kernel<<<1, 32, 0, stream>>>(
            *mem, prefill_slot, 1u, total_rows, cols, slice_key, ga_tag);
    }
    kimi_comm_v5::prefill_sp_ag_bf16_wait_kernel<<<prefill_grid(mem, max_cnt), 256, 0, stream>>>(
        *mem, out_bf16, out_fp8_opt, out_sc_opt, total_rows, cols, slice_off, slice_cap, prefill_slot, skip_wait);
    prefill_check_cuda_err(mem, pre);
}

void kimi_comm_v5_prefill_sp_bcast_mxfp8_row_send(
    const CommV5DevMem* mem,
    const uint8_t* src_fp8,
    const uint8_t* src_sc,
    uint32_t cols,
    uint32_t src_rank,
    uint32_t prefill_slot,
    cudaStream_t stream)
{
    if (!mem || !mem->ctl) return;
    if (cols == 0u || (cols & 31u) != 0u || src_rank >= mem->ranks ||
        prefill_slot >= COMM_V5_PREFILL_SLOTS || mem->loopback_mode ||
        (mem->rank == src_rank && (!src_fp8 || !src_sc))) {
        kimi_comm_v5::host_record_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    cudaError_t pre = cudaPeekAtLastError();
    kimi_comm_v5::prefill_sp_bcast_mxfp8_row_send_kernel<<<1, 256, 0, stream>>>(
        *mem, src_fp8, src_sc, cols, src_rank, prefill_slot);
    prefill_check_cuda_err(mem, pre);
}

void kimi_comm_v5_prefill_sp_bcast_mxfp8_row_wait(
    const CommV5DevMem* mem,
    uint8_t* out_fp8,
    uint8_t* out_sc,
    uint32_t cols,
    uint32_t src_rank,
    uint32_t prefill_slot,
    cudaStream_t stream)
{
    if (!mem || !mem->ctl) return;
    if (!out_fp8 || !out_sc || cols == 0u || (cols & 31u) != 0u || src_rank >= mem->ranks ||
        prefill_slot >= COMM_V5_PREFILL_SLOTS || mem->loopback_mode) {
        kimi_comm_v5::host_record_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    cudaError_t pre = cudaPeekAtLastError();
    kimi_comm_v5::prefill_sp_bcast_mxfp8_row_wait_kernel<<<1, 256, 0, stream>>>(
        *mem, out_fp8, out_sc, cols, src_rank, prefill_slot);
    prefill_check_cuda_err(mem, pre);
}

void kimi_comm_v5_prefill_sp_up_a2a_send(
    const CommV5DevMem* mem,
    const CommV5ColSliceDesc* col_desc,
    const comm_v5_bf16_t* local_up_bf16,
    const float* owner_shared_f32_opt,
    uint32_t total_rows,
    uint32_t slice_off,
    uint32_t slice_cap,
    uint32_t prefill_slot,
    cudaStream_t stream)
{
    if (!mem || !mem->ctl) return;
    if (!col_desc || !local_up_bf16 || total_rows == 0u || slice_cap == 0u ||
        prefill_slot >= COMM_V5_PREFILL_SLOTS || mem->loopback_mode ||
        !kimi_comm_v5::col_validate_desc(*col_desc, mem->ranks)) {
        kimi_comm_v5::host_record_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    uint32_t max_tot = kimi_comm_v5_owner_row_count(0u, total_rows, mem->ranks);
    uint32_t max_cnt = (max_tot > slice_off) ? ((max_tot - slice_off < slice_cap) ? (max_tot - slice_off) : slice_cap) : 1u;
    cudaError_t pre = cudaPeekAtLastError();
    kimi_comm_v5::prefill_sp_up_a2a_send_kernel<<<prefill_grid(mem, max_cnt), 256, 0, stream>>>(
        *mem, *col_desc, local_up_bf16, owner_shared_f32_opt, total_rows, slice_off, slice_cap, prefill_slot);
    prefill_check_cuda_err(mem, pre);
}

void kimi_comm_v5_prefill_sp_up_a2a_add_wait(
    const CommV5DevMem* mem,
    const CommV5ColSliceDesc* col_desc,
    comm_v5_bf16_t* dst_prefix_sp,
    uint32_t has_shared_u32,
    uint32_t total_rows,
    uint32_t slice_off,
    uint32_t slice_cap,
    uint32_t prefill_slot,
    cudaStream_t stream)
{
    if (!mem || !mem->ctl) return;
    uint32_t my_tot = kimi_comm_v5_owner_row_count(mem->rank, total_rows, mem->ranks);
    uint32_t my_cnt = (my_tot > slice_off) ? ((my_tot - slice_off < slice_cap) ? (my_tot - slice_off) : slice_cap) : 0u;
    if (!col_desc || total_rows == 0u || total_rows > 0xFFFFu ||
        slice_off > 0xFFFFu || slice_cap == 0u || slice_cap > 0xFFFFu ||
        prefill_slot >= COMM_V5_PREFILL_SLOTS || mem->loopback_mode ||
        !kimi_comm_v5::col_validate_desc(*col_desc, mem->ranks) ||
        (my_cnt > 0u && !dst_prefix_sp)) {
        kimi_comm_v5::host_record_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    const uint32_t bpc = (has_shared_u32 != 0u) ? 6u : 2u;
    uint32_t max_cols = 0u;
    for (uint32_t r = 0u; r < mem->ranks; r++) {
        if (col_desc->col_cnts[r] > max_cols) max_cols = col_desc->col_cnts[r];
    }
    if (uint64_t(slice_cap) * uint64_t(max_cols) * uint64_t(bpc) > uint64_t(mem->prefill_peer_bytes)) {
        kimi_comm_v5::host_record_err(mem, COMM_V5_ERR_GPU_OVERFLOW);
        return;
    }
    const uint32_t skip_wait = pf_wait_1cta_enabled() ? 1u : 0u;
    cudaError_t pre = cudaPeekAtLastError();
    if (skip_wait != 0u) {
        const uint32_t slice_key = (slice_off << 16u) | (slice_cap & 0xFFFFu);
        const uint32_t op_tag    = (has_shared_u32 != 0u) ? 0x56u : 0x57u;
        const uint64_t sc_tag    = kimi_comm_v5::make_prefill_layout_tag(op_tag, total_rows, slice_key, col_desc->total_cols);
        kimi_comm_v5::prefill_wait_peers_1cta_kernel<<<1, 32, 0, stream>>>(
            *mem, prefill_slot, 0u, total_rows, col_desc->total_cols, slice_key, sc_tag);
    }
    kimi_comm_v5::prefill_sp_up_a2a_add_wait_kernel<<<prefill_grid(mem, my_cnt), 256, 0, stream>>>(
        *mem, *col_desc, dst_prefix_sp, has_shared_u32, total_rows, slice_off, slice_cap, prefill_slot, skip_wait);
    prefill_check_cuda_err(mem, pre);
}

void kimi_comm_v5_prefill_sp_ag_bf16_quant_wait(
    const CommV5DevMem* mem,
    comm_v5_bf16_t* out_bf16,
    uint8_t* out_fp8,
    uint8_t* out_sc,
    uint32_t total_rows,
    uint32_t cols,
    uint32_t slice_off,
    uint32_t slice_cap,
    uint32_t prefill_slot,
    cudaStream_t stream)
{
    if (!mem || !mem->ctl) return;
    if (!out_bf16 || !out_fp8 || !out_sc ||
        total_rows == 0u || total_rows > 0xFFFFu ||
        cols == 0u || (cols & 31u) != 0u ||
        slice_off > 0xFFFFu || slice_cap == 0u || slice_cap > 0xFFFFu ||
        uint64_t(slice_cap) * uint64_t(cols) * 2ull > uint64_t(mem->prefill_peer_bytes) ||
        prefill_slot >= COMM_V5_PREFILL_SLOTS || mem->loopback_mode) {
        kimi_comm_v5::host_record_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    uint32_t max_tot = kimi_comm_v5_owner_row_count(0u, total_rows, mem->ranks);
    uint32_t max_cnt = (max_tot > slice_off) ? ((max_tot - slice_off < slice_cap) ? (max_tot - slice_off) : slice_cap) : 1u;
    const uint32_t skip_wait = pf_wait_1cta_enabled() ? 1u : 0u;
    cudaError_t pre = cudaPeekAtLastError();
    if (skip_wait != 0u) {
        const uint32_t slice_key = (slice_off << 16u) | (slice_cap & 0xFFFFu);
        const uint64_t ga_tag    = kimi_comm_v5::make_prefill_layout_tag(0x53u, total_rows, slice_key, cols);
        kimi_comm_v5::prefill_wait_peers_1cta_kernel<<<1, 32, 0, stream>>>(
            *mem, prefill_slot, 1u, total_rows, cols, slice_key, ga_tag);
    }
    kimi_comm_v5::prefill_sp_ag_bf16_quant_wait_kernel<<<prefill_grid(mem, max_cnt), 256, 0, stream>>>(
        *mem, out_bf16, out_fp8, out_sc, total_rows, cols, slice_off, slice_cap, prefill_slot, skip_wait);
    prefill_check_cuda_err(mem, pre);
}

void kimi_comm_v5_prefill_sp_up_a2a_f32_send(
    const CommV5DevMem* mem,
    const CommV5ColSliceDesc* col_desc,
    const comm_v5_bf16_t* local_up_bf16,
    const float* owner_shared_f32,
    uint32_t total_rows,
    uint32_t slice_off,
    uint32_t slice_cap,
    uint32_t prefill_slot,
    cudaStream_t stream)
{
    if (!mem || !mem->ctl) return;
    if (!col_desc || !local_up_bf16 || !owner_shared_f32 ||
        total_rows == 0u || total_rows > 0xFFFFu ||
        slice_off > 0xFFFFu || slice_cap == 0u || slice_cap > 0xFFFFu ||
        prefill_slot >= COMM_V5_PREFILL_SLOTS || mem->loopback_mode ||
        !kimi_comm_v5::col_validate_desc(*col_desc, mem->ranks)) {
        kimi_comm_v5::host_record_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    uint32_t max_cols = 0u;
    for (uint32_t r = 0u; r < mem->ranks; r++) {
        if (col_desc->col_cnts[r] > max_cols) max_cols = col_desc->col_cnts[r];
    }
    if (uint64_t(slice_cap) * uint64_t(max_cols) * 4ull > uint64_t(mem->prefill_peer_bytes)) {
        kimi_comm_v5::host_record_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    uint32_t max_tot = kimi_comm_v5_owner_row_count(0u, total_rows, mem->ranks);
    uint32_t max_cnt = (max_tot > slice_off) ? ((max_tot - slice_off < slice_cap) ? (max_tot - slice_off) : slice_cap) : 1u;
    cudaError_t pre = cudaPeekAtLastError();
    kimi_comm_v5::prefill_sp_up_a2a_f32_send_kernel<<<prefill_grid(mem, max_cnt), 256, 0, stream>>>(
        *mem, *col_desc, local_up_bf16, owner_shared_f32, total_rows, slice_off, slice_cap, prefill_slot);
    prefill_check_cuda_err(mem, pre);
}

void kimi_comm_v5_prefill_sp_up_a2a_f32_add_wait(
    const CommV5DevMem* mem,
    const CommV5ColSliceDesc* col_desc,
    comm_v5_bf16_t* dst_prefix_sp,
    uint32_t total_rows,
    uint32_t slice_off,
    uint32_t slice_cap,
    uint32_t prefill_slot,
    cudaStream_t stream)
{
    if (!mem || !mem->ctl) return;
    uint32_t my_tot = kimi_comm_v5_owner_row_count(mem->rank, total_rows, mem->ranks);
    uint32_t my_cnt = (my_tot > slice_off) ? ((my_tot - slice_off < slice_cap) ? (my_tot - slice_off) : slice_cap) : 0u;
    if (!col_desc ||
        total_rows == 0u || total_rows > 0xFFFFu ||
        slice_off > 0xFFFFu || slice_cap == 0u || slice_cap > 0xFFFFu ||
        prefill_slot >= COMM_V5_PREFILL_SLOTS || mem->loopback_mode ||
        !kimi_comm_v5::col_validate_desc(*col_desc, mem->ranks) ||
        (my_cnt > 0u && !dst_prefix_sp)) {
        kimi_comm_v5::host_record_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    uint32_t max_cols = 0u;
    for (uint32_t r = 0u; r < mem->ranks; r++) {
        if (col_desc->col_cnts[r] > max_cols) max_cols = col_desc->col_cnts[r];
    }
    if (uint64_t(slice_cap) * uint64_t(max_cols) * 4ull > uint64_t(mem->prefill_peer_bytes)) {
        kimi_comm_v5::host_record_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    const uint32_t skip_wait = pf_wait_1cta_enabled() ? 1u : 0u;
    cudaError_t pre = cudaPeekAtLastError();
    if (skip_wait != 0u) {
        const uint32_t slice_key = (slice_off << 16u) | (slice_cap & 0xFFFFu);
        const uint64_t sc_tag    = kimi_comm_v5::make_prefill_layout_tag(0x58u, total_rows, slice_key, col_desc->total_cols);
        kimi_comm_v5::prefill_wait_peers_1cta_kernel<<<1, 32, 0, stream>>>(
            *mem, prefill_slot, 0u, total_rows, col_desc->total_cols, slice_key, sc_tag);
    }
    kimi_comm_v5::prefill_sp_up_a2a_f32_add_wait_kernel<<<prefill_grid(mem, my_cnt), 256, 0, stream>>>(
        *mem, *col_desc, dst_prefix_sp, total_rows, slice_off, slice_cap, prefill_slot, skip_wait);
    prefill_check_cuda_err(mem, pre);
}

void kimi_comm_v5_sharded_prefix_kv_dsa_bulk_send(
    const CommV5DevMem* mem,
    const comm_v5_bf16_t* mla_layer_base,
    uint64_t mla_page_stride_elems,
    const comm_v5_bf16_t* dsa_layer_base_opt,
    uint64_t dsa_page_stride_elems,
    uint32_t max_local_pages,
    const uint32_t* seq_gpages_dev,
    const uint32_t* rank_lps_dev,
    const uint32_t* rank_own_cnts_dev,
    uint32_t max_own_stride,
    uint32_t prefix_len,
    uint32_t page_off,
    uint32_t page_cap,
    uint32_t prefill_slot,
    cudaStream_t stream)
{
    if (!mem || !mem->ctl) return;
    const uint64_t tok_bytes = dsa_layer_base_opt ? 1408ull : 1152ull;
    if (!mla_layer_base || !seq_gpages_dev || !rank_lps_dev || !rank_own_cnts_dev ||
        prefix_len == 0u || prefix_len > 65536u ||
        page_off > 0xFFFFu || page_cap == 0u || page_cap > 0xFFFFu ||
        max_own_stride == 0u || prefill_slot >= COMM_V5_PREFILL_SLOTS || mem->loopback_mode ||
        uint64_t(page_cap) * 256ull * tok_bytes > uint64_t(mem->prefill_peer_bytes) ||
        ((reinterpret_cast<uintptr_t>(mla_layer_base) & 15u) != 0u) ||
        ((mla_page_stride_elems & 7ull) != 0ull) ||
        (dsa_layer_base_opt != nullptr &&
         (((reinterpret_cast<uintptr_t>(dsa_layer_base_opt) & 15u) != 0u) ||
          ((dsa_page_stride_elems & 7ull) != 0ull)))) {
        kimi_comm_v5::host_record_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    uint64_t work = uint64_t(page_cap) * 128ull;
    cudaError_t pre = cudaPeekAtLastError();
    kimi_comm_v5::prefill_sharded_prefix_kv_dsa_bulk_send_kernel<<<prefill_grid(mem, work), 256, 0, stream>>>(
        *mem, mla_layer_base, mla_page_stride_elems, dsa_layer_base_opt, dsa_page_stride_elems,
        max_local_pages, seq_gpages_dev, rank_lps_dev, rank_own_cnts_dev, max_own_stride,
        prefix_len, page_off, page_cap, prefill_slot);
    prefill_check_cuda_err(mem, pre);
}

void kimi_comm_v5_sharded_prefix_kv_dsa_bulk_wait(
    const CommV5DevMem* mem,
    const uint32_t* rank_lps_dev,
    const uint32_t* rank_own_cnts_dev,
    uint32_t max_own_stride,
    uint32_t prefix_len,
    uint32_t page_off,
    uint32_t page_cap,
    comm_v5_bf16_t* out_mla_contig,
    comm_v5_bf16_t* out_dsa_contig_opt,
    uint32_t prefill_slot,
    cudaStream_t stream)
{
    if (!mem || !mem->ctl) return;
    const uint64_t tok_bytes = out_dsa_contig_opt ? 1408ull : 1152ull;
    if (!rank_lps_dev || !rank_own_cnts_dev || !out_mla_contig ||
        prefix_len == 0u || prefix_len > 65536u ||
        page_off > 0xFFFFu || page_cap == 0u || page_cap > 0xFFFFu ||
        max_own_stride == 0u || prefill_slot >= COMM_V5_PREFILL_SLOTS || mem->loopback_mode ||
        uint64_t(page_cap) * 256ull * tok_bytes > uint64_t(mem->prefill_peer_bytes) ||
        ((reinterpret_cast<uintptr_t>(out_mla_contig) & 15u) != 0u) ||
        (out_dsa_contig_opt != nullptr && ((reinterpret_cast<uintptr_t>(out_dsa_contig_opt) & 15u) != 0u))) {
        kimi_comm_v5::host_record_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    uint64_t work = uint64_t(page_cap) * 128ull;
    cudaError_t pre = cudaPeekAtLastError();
    kimi_comm_v5::prefill_sharded_prefix_kv_dsa_bulk_wait_kernel<<<prefill_grid(mem, work), 256, 0, stream>>>(
        *mem, rank_lps_dev, rank_own_cnts_dev, max_own_stride,
        prefix_len, page_off, page_cap, out_mla_contig, out_dsa_contig_opt, prefill_slot);
    prefill_check_cuda_err(mem, pre);
}

// Validates rank geometry before the host-side owner helpers divide by mem->ranks.
static inline bool pf_owner_geometry_ok(const CommV5DevMem* mem) {
    return mem->ranks >= 1u && mem->ranks <= COMM_V5_MAX_RANKS && mem->rank < mem->ranks;
}

void kimi_comm_v5_prefill_sp_up_a2a_add_local_shared_wait(
    const CommV5DevMem* mem,
    const CommV5ColSliceDesc* col_desc,
    comm_v5_bf16_t* dst_prefix_sp,
    const float* row_shared_f32_opt,
    uint32_t total_rows,
    uint32_t slice_off,
    uint32_t slice_cap,
    uint32_t prefill_slot,
    cudaStream_t stream)
{
    if (!mem || !mem->ctl) return;
    if (!pf_owner_geometry_ok(mem)) {
        kimi_comm_v5::host_record_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    uint32_t my_tot = kimi_comm_v5_owner_row_count(mem->rank, total_rows, mem->ranks);
    uint32_t my_cnt = (my_tot > slice_off) ? ((my_tot - slice_off < slice_cap) ? (my_tot - slice_off) : slice_cap) : 0u;
    if (!col_desc || total_rows == 0u || total_rows > 0xFFFFu ||
        slice_off > 0xFFFFu || slice_cap == 0u || slice_cap > 0xFFFFu ||
        prefill_slot >= COMM_V5_PREFILL_SLOTS || mem->loopback_mode ||
        !kimi_comm_v5::col_validate_desc(*col_desc, mem->ranks) ||
        (my_cnt > 0u && !dst_prefix_sp)) {
        kimi_comm_v5::host_record_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    uint32_t max_cols = 0u;
    for (uint32_t r = 0u; r < mem->ranks; r++) {
        if (col_desc->col_cnts[r] > max_cols) max_cols = col_desc->col_cnts[r];
    }
    if (uint64_t(slice_cap) * uint64_t(max_cols) * 2ull > uint64_t(mem->prefill_peer_bytes)) {
        kimi_comm_v5::host_record_err(mem, COMM_V5_ERR_GPU_OVERFLOW);
        return;
    }
    const uint32_t skip_wait = pf_wait_1cta_enabled() ? 1u : 0u;
    cudaError_t pre = cudaPeekAtLastError();
    if (skip_wait != 0u) {
        const uint32_t slice_key = (slice_off << 16u) | (slice_cap & 0xFFFFu);
        const uint64_t sc_tag    = kimi_comm_v5::make_prefill_layout_tag(0x57u, total_rows, slice_key, col_desc->total_cols);
        kimi_comm_v5::prefill_wait_peers_1cta_kernel<<<1, 32, 0, stream>>>(
            *mem, prefill_slot, 0u, total_rows, col_desc->total_cols, slice_key, sc_tag);
    }
    kimi_comm_v5::prefill_sp_up_a2a_add_wait_kernel<<<prefill_grid(mem, my_cnt), 256, 0, stream>>>(
        *mem, *col_desc, dst_prefix_sp, 0u, total_rows, slice_off, slice_cap, prefill_slot, skip_wait,
        row_shared_f32_opt);
    prefill_check_cuda_err(mem, pre);
}

// Host-side mirror of the device per-peer slice bound for the DSA owner-merge collectives.
static inline bool pf_dsa_owner_slice_fits(const CommV5DevMem* mem, uint32_t chunk_rows, uint64_t row_bytes64) {
    const uint32_t max_o_rows = kimi_comm_v5_owner_row_count(0u, chunk_rows, mem->ranks);
    return row_bytes64 <= uint64_t(mem->prefill_peer_bytes) &&
           uint64_t(max_o_rows) * row_bytes64 <= uint64_t(mem->prefill_peer_bytes);
}

static inline bool pf_dsa_owner_args_ok(const CommV5DevMem* mem, uint32_t chunk_rows,
                                        uint32_t keep_k, uint32_t prefill_slot) {
    return pf_owner_geometry_ok(mem) &&
           chunk_rows != 0u && chunk_rows <= 0xFFFFu &&
           keep_k != 0u && keep_k <= 0xFFFFu &&
           prefill_slot < COMM_V5_PREFILL_SLOTS && mem->loopback_mode == 0u;
}

void kimi_comm_v5_prefill_dsa_owner_scatter_send(
    const CommV5DevMem* mem,
    const float* local_scores,
    const uint32_t* local_pos,
    uint32_t chunk_rows,
    uint32_t keep_k,
    uint32_t prefill_slot,
    cudaStream_t stream)
{
    if (!mem || !mem->ctl) return;
    if (!local_scores || !local_pos || !pf_dsa_owner_args_ok(mem, chunk_rows, keep_k, prefill_slot)) {
        kimi_comm_v5::host_record_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    if (!pf_dsa_owner_slice_fits(mem, chunk_rows, uint64_t(keep_k) * 8ull)) {
        kimi_comm_v5::host_record_err(mem, COMM_V5_ERR_GPU_OVERFLOW);
        return;
    }
    const uint64_t work = (uint64_t(chunk_rows) * uint64_t(keep_k) + 255ull) >> 8u;
    cudaError_t pre = cudaPeekAtLastError();
    kimi_comm_v5::prefill_dsa_owner_scatter_send_kernel<<<prefill_grid(mem, work), 256, 0, stream>>>(
        *mem, local_scores, local_pos, chunk_rows, keep_k, prefill_slot);
    prefill_check_cuda_err(mem, pre);
}

void kimi_comm_v5_prefill_dsa_owner_scatter_wait(
    const CommV5DevMem* mem,
    void* out_rank_pairs,
    uint32_t chunk_rows,
    uint32_t keep_k,
    uint32_t prefill_slot,
    cudaStream_t stream)
{
    if (!mem || !mem->ctl) return;
    if (!pf_dsa_owner_args_ok(mem, chunk_rows, keep_k, prefill_slot)) {
        kimi_comm_v5::host_record_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    const uint32_t my_rows = kimi_comm_v5_owner_row_count(mem->rank, chunk_rows, mem->ranks);
    if (my_rows > 0u && !out_rank_pairs) {
        kimi_comm_v5::host_record_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    if (!pf_dsa_owner_slice_fits(mem, chunk_rows, uint64_t(keep_k) * 8ull)) {
        kimi_comm_v5::host_record_err(mem, COMM_V5_ERR_GPU_OVERFLOW);
        return;
    }
    const uint64_t work      = (uint64_t(mem->ranks) * uint64_t(my_rows) * uint64_t(keep_k) + 511ull) >> 9u;
    const uint32_t skip_wait = pf_wait_1cta_enabled() ? 1u : 0u;
    cudaError_t pre = cudaPeekAtLastError();
    if (skip_wait != 0u) {
        const uint64_t sc_tag = kimi_comm_v5::make_prefill_layout_tag(
            kimi_comm_v5::PF_TAG_DSA_OWNER_SCAT, chunk_rows, keep_k, 8u);
        kimi_comm_v5::prefill_wait_peers_1cta_kernel<<<1, 32, 0, stream>>>(
            *mem, prefill_slot, 0u, chunk_rows, keep_k, 8u, sc_tag);
    }
    kimi_comm_v5::prefill_dsa_owner_scatter_wait_kernel<<<prefill_grid(mem, work), 256, 0, stream>>>(
        *mem, out_rank_pairs, chunk_rows, keep_k, prefill_slot, skip_wait);
    prefill_check_cuda_err(mem, pre);
}

void kimi_comm_v5_prefill_dsa_pos_gather_send(
    const CommV5DevMem* mem,
    const uint32_t* owner_pos,
    uint32_t chunk_rows,
    uint32_t keep_k,
    uint32_t prefill_slot,
    cudaStream_t stream)
{
    if (!mem || !mem->ctl) return;
    if (!pf_dsa_owner_args_ok(mem, chunk_rows, keep_k, prefill_slot)) {
        kimi_comm_v5::host_record_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    const uint32_t my_rows = kimi_comm_v5_owner_row_count(mem->rank, chunk_rows, mem->ranks);
    if (my_rows > 0u && !owner_pos) {
        kimi_comm_v5::host_record_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    if (!pf_dsa_owner_slice_fits(mem, chunk_rows, uint64_t(keep_k) * 4ull)) {
        kimi_comm_v5::host_record_err(mem, COMM_V5_ERR_GPU_OVERFLOW);
        return;
    }
    const uint64_t work = (uint64_t(my_rows) * uint64_t(keep_k) + 1023ull) >> 10u;
    cudaError_t pre = cudaPeekAtLastError();
    kimi_comm_v5::prefill_dsa_pos_gather_send_kernel<<<prefill_grid(mem, work), 256, 0, stream>>>(
        *mem, owner_pos, chunk_rows, keep_k, prefill_slot);
    prefill_check_cuda_err(mem, pre);
}

void kimi_comm_v5_prefill_dsa_pos_gather_wait(
    const CommV5DevMem* mem,
    uint32_t* out_global_pos,
    uint32_t chunk_rows,
    uint32_t keep_k,
    uint32_t prefill_slot,
    cudaStream_t stream)
{
    if (!mem || !mem->ctl) return;
    if (!out_global_pos || !pf_dsa_owner_args_ok(mem, chunk_rows, keep_k, prefill_slot)) {
        kimi_comm_v5::host_record_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    if (!pf_dsa_owner_slice_fits(mem, chunk_rows, uint64_t(keep_k) * 4ull)) {
        kimi_comm_v5::host_record_err(mem, COMM_V5_ERR_GPU_OVERFLOW);
        return;
    }
    const uint64_t work      = (uint64_t(chunk_rows) * uint64_t(keep_k) + 1023ull) >> 10u;
    const uint32_t skip_wait = pf_wait_1cta_enabled() ? 1u : 0u;
    cudaError_t pre = cudaPeekAtLastError();
    if (skip_wait != 0u) {
        const uint64_t ga_tag = kimi_comm_v5::make_prefill_layout_tag(
            kimi_comm_v5::PF_TAG_DSA_POS_GATHER, chunk_rows, keep_k, 4u);
        kimi_comm_v5::prefill_wait_peers_1cta_kernel<<<1, 32, 0, stream>>>(
            *mem, prefill_slot, 1u, chunk_rows, keep_k, 4u, ga_tag);
    }
    kimi_comm_v5::prefill_dsa_pos_gather_wait_kernel<<<prefill_grid(mem, work), 256, 0, stream>>>(
        *mem, out_global_pos, chunk_rows, keep_k, prefill_slot, skip_wait);
    prefill_check_cuda_err(mem, pre);
}

int kimi_comm_v5_router_owner_merge(
    const CommV5DownRouterDesc* desc,
    uint32_t ranks,
    const CommV5RouterCand* shard_cands,
    uint32_t own_rows,
    uint32_t own_off,
    CommV5RouterCand* out_cands,
    uint32_t half_rows,
    cudaStream_t stream)
{
    uint32_t top_k = 0u;
    if (!desc || !out_cands || half_rows == 0u ||
        !kimi_comm_v5::dr_validate_desc(*desc, ranks, 131072u, top_k) ||
        uint64_t(own_off) + uint64_t(own_rows) > uint64_t(half_rows) ||
        (own_rows > 0u && !shard_cands)) {
        return 0;
    }
    const uint32_t grid = (half_rows < 4096u) ? half_rows : 4096u;
    kimi_comm_v5::router_owner_merge_kernel<<<grid, 256, 0, stream>>>(
        shard_cands, ranks, top_k, own_rows, own_off, out_cands, half_rows);
    return (cudaGetLastError() == cudaSuccess) ? 1 : 0;
}

}  // extern "C"

#if KIMI_PREFILL_SKIP_PLACEHOLDER_ROWS
namespace kimi_comm_v5 {

__device__ __forceinline__ uint32_t compact_down_stride(uint32_t cols) {
    return (cols * 2u + 7u) & ~7u;
}

__global__ __launch_bounds__(256, 2)
void compact_router_send_kernel(CommV5DevMem mem, CommV5DownRouterDesc desc,
                                const __nv_bfloat16* down, const CommV5RouterCand* cands,
                                uint32_t rows, uint32_t slot, RouterRowLayout layout) {
    constexpr uint32_t k = COMM_V5_ROUTER_TOP_K;
    const uint32_t cols = desc.down_cols[mem.rank];
    const uint32_t stride = compact_down_stride(cols);
    const auto& ranges = layout.region[mem.rank];
    const uint32_t owned = ranges[0].count + ranges[1].count;
    const uint64_t bytes = uint64_t(rows) * stride + uint64_t(owned) * k * sizeof(*cands);
    if (bytes > mem.prefill_peer_bytes) {
        if (!blockIdx.x && !threadIdx.x) set_gpu_err(mem, COMM_V5_ERR_GPU_OVERFLOW);
        return;
    }
    uint64_t gen = 0;
    if (!prefill_claim_and_gate_send(mem, slot, gen)) return;
    auto* buf = mem.prefill_send + (uint64_t(slot) * COMM_V5_MAX_RANKS + mem.rank) * mem.prefill_peer_bytes;
    auto* packed = reinterpret_cast<CommV5RouterCand*>(buf + uint64_t(rows) * stride);
    const uint32_t tid = threadIdx.x;
    for (uint32_t row = blockIdx.x; row < rows; row += gridDim.x) {
        if (cols) copy_bytes_cta(buf + uint64_t(row) * stride,
                                 reinterpret_cast<const uint8_t*>(down + uint64_t(row) * cols), cols * 2u, tid);
        int p = router_packed_row(ranges, row);
        if (p >= 0 && tid < k) packed[p * k + tid] = cands[row * k + tid];
    }
    __syncthreads();
    const uint32_t gslot = COMM_V5_DECODE_GSLOTS + slot * 2u + 1u;
    const uint64_t tag = layout.tag ^ make_prefill_layout_tag(COMM_V5_OP_ALLGATHER_BULK, rows, desc.total_down_cols, k);
    prefill_publish_work_last_cta(mem, slot, gslot, gslot, COMM_V5_OP_ALLGATHER_BULK,
                                  rows, desc.total_down_cols, k, uint32_t(bytes), desc.total_down_cols, k, tag,
                                  PF_PHASE_GATHER_SENT, gen, false, 0u, 0ull);
}

__global__ __launch_bounds__(256, 2)
void compact_router_wait_kernel(CommV5DevMem mem, CommV5DownRouterDesc desc, __nv_bfloat16* down,
                                float* gates, uint32_t* ids, uint32_t rows, uint32_t slot, RouterRowLayout layout) {
    constexpr uint32_t k = COMM_V5_ROUTER_TOP_K;
    if (!claim_prefill_phase(mem, slot, PF_PHASE_GATHER_SENT, PF_PHASE_GA_CLAIM, rows, desc.total_down_cols, k)) return;
    const uint32_t gslot = COMM_V5_DECODE_GSLOTS + slot * 2u + 1u;
    const uint64_t tag = layout.tag ^ make_prefill_layout_tag(COMM_V5_OP_ALLGATHER_BULK, rows, desc.total_down_cols, k);
    if (!multi_cta_wait_peers(mem, gslot, mem.ctl->prefill_pending_seq[slot], tag, mem.active_rails, nullptr, 0u)) return;

    __shared__ CommV5RouterCand candidates[COMM_V5_MAX_RANKS * k];
    __shared__ SortCandV5 top[48];
    const uint32_t tid = threadIdx.x;
    const float scale = desc.route_scale != 0.0f ? desc.route_scale : 1.0f;
    const uint32_t r = tid / 32u, lane = tid % 32u;
    for (uint32_t row = blockIdx.x; row < rows; row += gridDim.x) {
        // One warp per sender copies its down columns and restores its rank-major candidate slots.
        if (r < mem.ranks) {
            const uint8_t* buf = r == mem.rank
                ? mem.prefill_send + (uint64_t(slot) * COMM_V5_MAX_RANKS + r) * mem.prefill_peer_bytes
                : mem.prefill_recv + (uint64_t(slot * 2u + 1u) * COMM_V5_MAX_RANKS + r) * mem.prefill_peer_bytes;
            const uint32_t cols = desc.down_cols[r];
            const uint32_t stride = compact_down_stride(cols);
            auto* dst = down + uint64_t(row) * desc.total_down_cols + desc.down_offs[r];
            const auto* src = reinterpret_cast<const __nv_bfloat16*>(buf + uint64_t(row) * stride);
            if (((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src)) & 15u) == 0u &&
                (cols % 8u) == 0u) {
                for (uint32_t i = lane; i < cols / 8u; i += 32u)
                    reinterpret_cast<uint4*>(dst)[i] = reinterpret_cast<const uint4*>(src)[i];
            } else {
                for (uint32_t i = lane; i < cols; i += 32u) dst[i] = src[i];
            }
            if (lane < k) {
                int p = router_packed_row(layout.region[r], row);
                const auto* packed = reinterpret_cast<const CommV5RouterCand*>(buf + uint64_t(rows) * stride);
                candidates[r * k + lane] = p < 0 ? CommV5RouterCand{-INFINITY, 0.0f, 0xffffffffu} : packed[p * k + lane];
            }
        }
        __syncthreads();
        block_bitonic_merge_topk(candidates, top, mem.ranks * k, k, scale, row, nullptr, nullptr, gates, ids, tid);
        __syncthreads();
    }
    prefill_finish_phase_idle(mem, slot, gslot, tid);
}

void compact_router_send(const CommV5DevMem& mem, const CommV5DownRouterDesc& desc,
                         const __nv_bfloat16* down, const CommV5RouterCand* cands,
                         uint32_t rows, uint32_t slot, RouterRowLayout layout, cudaStream_t stream) {
    if (!compact_router_width_supported(desc)) {
        host_record_err(&mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    cudaError_t pre = cudaPeekAtLastError();
    compact_router_send_kernel<<<prefill_grid(&mem, rows), 256, 0, stream>>>(mem, desc, down, cands, rows, slot, layout);
    prefill_check_cuda_err(&mem, pre);
}

void compact_router_wait(const CommV5DevMem& mem, const CommV5DownRouterDesc& desc,
                         __nv_bfloat16* down, float* gates, uint32_t* ids,
                         uint32_t rows, uint32_t slot, RouterRowLayout layout, cudaStream_t stream) {
    if (!compact_router_width_supported(desc)) {
        host_record_err(&mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    cudaError_t pre = cudaPeekAtLastError();
    compact_router_wait_kernel<<<prefill_grid(&mem, rows), 256, 0, stream>>>(mem, desc, down, gates, ids, rows, slot, layout);
    prefill_check_cuda_err(&mem, pre);
}

// Winning-only router wire: packs {float gate, uint32_t id} (8 B/cand) on the row owner in exact
// 0..15 FP32 sum order and copies directly on receive with zero block_bitonic_merge_topk.
static constexpr uint32_t PF_TAG_COMPACT_ROUTER_WIN = 0x64u;

__global__ __launch_bounds__(256, 2)
void compact_router_win_send_kernel(CommV5DevMem mem, CommV5DownRouterDesc desc,
                                    const __nv_bfloat16* down, const CommV5RouterCand* cands,
                                    uint32_t rows, uint32_t slot, RouterRowLayout layout) {
    constexpr uint32_t k = COMM_V5_ROUTER_TOP_K;
    const uint32_t cols = desc.down_cols[mem.rank];
    const uint32_t stride = compact_down_stride(cols);
    const auto& ranges = layout.region[mem.rank];
    const uint32_t owned = ranges[0].count + ranges[1].count;
    const uint64_t bytes = uint64_t(rows) * stride + uint64_t(owned) * k * sizeof(CompactRouterWin);
    if (bytes > mem.prefill_peer_bytes) {
        if (!blockIdx.x && !threadIdx.x) set_gpu_err(mem, COMM_V5_ERR_GPU_OVERFLOW);
        return;
    }
    uint64_t gen = 0;
    if (!prefill_claim_and_gate_send(mem, slot, gen)) return;
    auto* buf = mem.prefill_send + (uint64_t(slot) * COMM_V5_MAX_RANKS + mem.rank) * mem.prefill_peer_bytes;
    auto* packed = reinterpret_cast<CompactRouterWin*>(buf + uint64_t(rows) * stride);
    const uint32_t tid = threadIdx.x;
    const float scale = (desc.route_scale != 0.0f) ? desc.route_scale : 1.0f;
    for (uint32_t row = blockIdx.x; row < rows; row += gridDim.x) {
        if (cols) copy_bytes_cta(buf + uint64_t(row) * stride,
                                 reinterpret_cast<const uint8_t*>(down + uint64_t(row) * cols), cols * 2u, tid);
        const int p = router_packed_row(ranges, row);
        if (p >= 0 && tid < 32u) {
            CommV5RouterCand rc{-INFINITY, 0.0f, 0xFFFFFFFFu};
            bool v = false;
            float my_sig = 0.0f;
            if (tid < k) {
                rc = cands[uint64_t(row) * k + tid];
                v = sc_cand_valid(rc);
                my_sig = v ? rc.sig : 0.0f;
            }
            float sig_sum = 0.0f;
#pragma unroll
            for (uint32_t j = 0u; j < k; j++) sig_sum += __shfl_sync(0xFFFFFFFFu, my_sig, int(j));
            if (tid < k) {
                CompactRouterWin w{};
                w.gate = (v && sig_sum > 0.0f) ? ((rc.sig / sig_sum) * scale) : 0.0f;
                w.id   = v ? rc.id : 0xFFFFFFFFu;
                packed[uint64_t(p) * k + tid] = w;
            }
        }
    }
    __syncthreads();
    const uint32_t gslot = COMM_V5_DECODE_GSLOTS + slot * 2u + 1u;
    const uint64_t tag = layout.tag ^ make_prefill_layout_tag(PF_TAG_COMPACT_ROUTER_WIN, rows, desc.total_down_cols, k);
    prefill_publish_work_last_cta(mem, slot, gslot, gslot, COMM_V5_OP_ALLGATHER_BULK,
                                  rows, desc.total_down_cols, k, uint32_t(bytes), desc.total_down_cols, k, tag,
                                  PF_PHASE_GATHER_SENT, gen, false, 0u, 0ull);
}

__global__ __launch_bounds__(256, 2)
void compact_router_win_wait_kernel(CommV5DevMem mem, CommV5DownRouterDesc desc, __nv_bfloat16* down,
                                    float* gates, uint32_t* ids, uint32_t rows, uint32_t slot, RouterRowLayout layout) {
    constexpr uint32_t k = COMM_V5_ROUTER_TOP_K;
    if (!claim_prefill_phase(mem, slot, PF_PHASE_GATHER_SENT, PF_PHASE_GA_CLAIM, rows, desc.total_down_cols, k)) return;
    const uint32_t gslot = COMM_V5_DECODE_GSLOTS + slot * 2u + 1u;
    const uint64_t tag = layout.tag ^ make_prefill_layout_tag(PF_TAG_COMPACT_ROUTER_WIN, rows, desc.total_down_cols, k);
    if (!multi_cta_wait_peers(mem, gslot, mem.ctl->prefill_pending_seq[slot], tag, mem.active_rails, nullptr, 0u)) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t r = tid / 32u, lane = tid % 32u;
    for (uint32_t row = blockIdx.x; row < rows; row += gridDim.x) {
        if (r < mem.ranks) {
            const uint8_t* buf = r == mem.rank
                ? mem.prefill_send + (uint64_t(slot) * COMM_V5_MAX_RANKS + r) * mem.prefill_peer_bytes
                : mem.prefill_recv + (uint64_t(slot * 2u + 1u) * COMM_V5_MAX_RANKS + r) * mem.prefill_peer_bytes;
            const uint32_t cols = desc.down_cols[r];
            const uint32_t stride = compact_down_stride(cols);
            auto* dst = down + uint64_t(row) * desc.total_down_cols + desc.down_offs[r];
            const auto* src = reinterpret_cast<const __nv_bfloat16*>(buf + uint64_t(row) * stride);
            if (((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src)) & 15u) == 0u &&
                (cols % 8u) == 0u) {
                for (uint32_t i = lane; i < cols / 8u; i += 32u)
                    reinterpret_cast<uint4*>(dst)[i] = reinterpret_cast<const uint4*>(src)[i];
            } else {
                for (uint32_t i = lane; i < cols; i += 32u) dst[i] = src[i];
            }
            const int p = router_packed_row(layout.region[r], row);
            if (p >= 0 && lane < k) {
                const auto* packed = reinterpret_cast<const CompactRouterWin*>(buf + uint64_t(rows) * stride);
                const CompactRouterWin w = packed[uint64_t(p) * k + lane];
                gates[uint64_t(row) * k + lane] = w.gate;
                ids[uint64_t(row) * k + lane]   = w.id;
            }
        }
    }
    prefill_finish_phase_idle(mem, slot, gslot, tid);
}

void compact_router_win_send(const CommV5DevMem& mem, const CommV5DownRouterDesc& desc,
                             const __nv_bfloat16* down, const CommV5RouterCand* cands,
                             uint32_t rows, uint32_t slot, RouterRowLayout layout, cudaStream_t stream) {
    if (!compact_router_width_supported(desc)) {
        host_record_err(&mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    cudaError_t pre = cudaPeekAtLastError();
    compact_router_win_send_kernel<<<prefill_grid(&mem, rows), 256, 0, stream>>>(mem, desc, down, cands, rows, slot, layout);
    prefill_check_cuda_err(&mem, pre);
}

void compact_router_win_wait(const CommV5DevMem& mem, const CommV5DownRouterDesc& desc,
                             __nv_bfloat16* down, float* gates, uint32_t* ids,
                             uint32_t rows, uint32_t slot, RouterRowLayout layout, cudaStream_t stream) {
    if (!compact_router_width_supported(desc)) {
        host_record_err(&mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    cudaError_t pre = cudaPeekAtLastError();
    compact_router_win_wait_kernel<<<prefill_grid(&mem, rows), 256, 0, stream>>>(mem, desc, down, gates, ids, rows, slot, layout);
    prefill_check_cuda_err(&mem, pre);
}
}  // namespace kimi_comm_v5
#endif

namespace kimi_comm_v5 {

// ============================================================================
// Multi-row BF16 Broadcast from `src_rank` -> all ranks (op_tag = 0x66u)
// Supports direct scattered overwrite into ws.bank[0] via `dst_row_indices_opt`.
// ============================================================================
static constexpr uint32_t PF_TAG_BCAST_BF16_ROWS = 0x66u;

__global__ __launch_bounds__(256, 2)
void prefill_bcast_bf16_rows_send_kernel(
    CommV5DevMem mem,
    const __nv_bfloat16* __restrict__ src_bf16,
    uint32_t rows,
    uint32_t cols,
    uint32_t src_rank,
    uint32_t pslot)
{
    if (mem.loopback_mode != 0u || rows == 0u || rows > 0xFFFFu || cols == 0u || (cols & 7u) != 0u ||
        src_rank >= mem.ranks || pslot >= COMM_V5_PREFILL_SLOTS ||
        (mem.rank == src_rank && src_bf16 == nullptr)) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) set_gpu_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    const uint64_t row_bytes64 = uint64_t(cols) * 2ull;
    const uint64_t total_b64   = uint64_t(rows) * row_bytes64;
    if (total_b64 > uint64_t(mem.prefill_peer_bytes)) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) set_gpu_err(mem, COMM_V5_ERR_GPU_OVERFLOW);
        return;
    }

    uint64_t target_gen = 0ull;
    if (!prefill_claim_and_gate_send(mem, pslot, target_gen)) return;

    const uint32_t tid       = threadIdx.x;
    const uint32_t row_bytes = static_cast<uint32_t>(row_bytes64);
    uint32_t my_bytes        = 0u;
    if (mem.rank == src_rank) {
        my_bytes = static_cast<uint32_t>(total_b64);
        uint8_t* my_buf = mem.prefill_send +
            (uint64_t(pslot) * COMM_V5_MAX_RANKS + mem.rank) * mem.prefill_peer_bytes;
        for (uint32_t row = blockIdx.x; row < rows; row += gridDim.x) {
            copy_bytes_cta(my_buf + uint64_t(row) * row_bytes,
                           reinterpret_cast<const uint8_t*>(src_bf16 + uint64_t(row) * cols),
                           row_bytes, tid);
        }
    }
    __syncthreads();

    const uint32_t gslot_ga = COMM_V5_DECODE_GSLOTS + pslot * 2u + 1u;
    const uint64_t ga_tag   = make_prefill_layout_tag(PF_TAG_BCAST_BF16_ROWS, rows, cols, src_rank);
    prefill_publish_work_last_cta(
        mem, pslot, gslot_ga, gslot_ga, COMM_V5_OP_ALLGATHER_BULK,
        rows, cols, src_rank,
        my_bytes, cols, src_rank, ga_tag,
        PF_PHASE_GATHER_SENT, target_gen, false, 0u, 0ull);
}

__global__ __launch_bounds__(256, 2)
void prefill_bcast_bf16_rows_wait_kernel(
    CommV5DevMem mem,
    __nv_bfloat16* __restrict__ out_bf16,
    const int32_t* __restrict__ dst_row_indices_opt,
    uint32_t rows,
    uint32_t cols,
    uint32_t src_rank,
    uint32_t pslot)
{
    if (mem.loopback_mode != 0u || rows == 0u || rows > 0xFFFFu || cols == 0u || (cols & 7u) != 0u ||
        src_rank >= mem.ranks || pslot >= COMM_V5_PREFILL_SLOTS ||
        (dst_row_indices_opt == nullptr && out_bf16 == nullptr)) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) set_gpu_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    const uint64_t row_bytes64 = uint64_t(cols) * 2ull;
    if (uint64_t(rows) * row_bytes64 > uint64_t(mem.prefill_peer_bytes)) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) set_gpu_err(mem, COMM_V5_ERR_GPU_OVERFLOW);
        return;
    }
    if (!claim_prefill_phase(mem, pslot, PF_PHASE_GATHER_SENT, PF_PHASE_GA_CLAIM, rows, cols, src_rank)) {
        return;
    }

    const uint32_t gslot_ga   = COMM_V5_DECODE_GSLOTS + pslot * 2u + 1u;
    const uint64_t gather_seq = mem.ctl->prefill_pending_seq[pslot];
    const uint64_t ga_tag     = make_prefill_layout_tag(PF_TAG_BCAST_BF16_ROWS, rows, cols, src_rank);
    if (!multi_cta_wait_peers(mem, gslot_ga, gather_seq, ga_tag, mem.active_rails, nullptr, 0u)) {
        return;
    }

    const uint32_t tid       = threadIdx.x;
    const uint32_t row_bytes = static_cast<uint32_t>(row_bytes64);
    const uint8_t* src_buf   = (src_rank == mem.rank)
        ? (mem.prefill_send + (uint64_t(pslot) * COMM_V5_MAX_RANKS + mem.rank) * mem.prefill_peer_bytes)
        : (mem.prefill_recv + (uint64_t(pslot * 2u + 1u) * COMM_V5_MAX_RANKS + src_rank) * mem.prefill_peer_bytes);

    for (uint32_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const int32_t dst_row = dst_row_indices_opt ? dst_row_indices_opt[row] : static_cast<int32_t>(row);
        if (dst_row < 0) continue;
        if (out_bf16 == nullptr) {
            if (tid == 0u) set_gpu_err(mem, COMM_V5_ERR_INVALID_ARG);
            continue;
        }
        copy_bytes_cta(reinterpret_cast<uint8_t*>(out_bf16 + uint64_t(dst_row) * cols),
                       src_buf + uint64_t(row) * row_bytes, row_bytes, tid);
    }
    prefill_finish_phase_idle(mem, pslot, gslot_ga, tid);
}

}  // namespace kimi_comm_v5

extern "C" void kimi_comm_v5_prefill_bcast_bf16_rows_send(
    const CommV5DevMem* mem,
    const comm_v5_bf16_t* src_bf16,
    uint32_t rows,
    uint32_t cols,
    uint32_t src_rank,
    uint32_t prefill_slot,
    cudaStream_t stream)
{
    if (!mem || !mem->ctl) return;
    cudaError_t pre = cudaPeekAtLastError();
    const uint32_t grid = prefill_grid(mem, rows);
    kimi_comm_v5::prefill_bcast_bf16_rows_send_kernel<<<grid, 256, 0, stream>>>(
        *mem, reinterpret_cast<const __nv_bfloat16*>(src_bf16), rows, cols, src_rank, prefill_slot);
    prefill_check_cuda_err(mem, pre);
}

extern "C" void kimi_comm_v5_prefill_bcast_bf16_rows_wait(
    const CommV5DevMem* mem,
    comm_v5_bf16_t* out_bf16,
    const int32_t* dst_row_indices_opt,
    uint32_t rows,
    uint32_t cols,
    uint32_t src_rank,
    uint32_t prefill_slot,
    cudaStream_t stream)
{
    if (!mem || !mem->ctl) return;
    cudaError_t pre = cudaPeekAtLastError();
    const uint32_t grid = prefill_grid(mem, rows);
    kimi_comm_v5::prefill_bcast_bf16_rows_wait_kernel<<<grid, 256, 0, stream>>>(
        *mem, reinterpret_cast<__nv_bfloat16*>(out_bf16), dst_row_indices_opt, rows, cols, src_rank, prefill_slot);
    prefill_check_cuda_err(mem, pre);
}

namespace kimi_comm_v5 {

// ============================================================================
// Split-half [H0_own | H1_own] MoE Down FP32 Scatter & Owner Reduce (op_tag = 0x65u)
// Uses COMM_V5_OP_PREFILL_COL_SCAT per-peer byte table so each owner receives its
// exact (owner_rows(r, split) + owner_rows(r, total - split)) * slice_cols * 4 bytes.
// ============================================================================
static constexpr uint32_t PF_TAG_ROW_COL_SCAT_F32_SPLIT = 0x65u;

__device__ __forceinline__ void publish_split_col_scat_last_cta(
    const CommV5DevMem& mem, uint32_t pslot, uint32_t total_rows, uint32_t split_rows,
    uint32_t total_cols, uint32_t col_off, uint32_t slice_cols, uint64_t target_gen)
{
    if (threadIdx.x != 0u) return;
    const uint32_t gslot_sc = COMM_V5_DECODE_GSLOTS + pslot * 2u;
    const uint32_t arrived = (gridDim.x == 1u)
        ? 0u : atomic_add_gpu_u32(ptr_cta_done_cnt(mem, gslot_sc), 1u);
    if (arrived + 1u != gridDim.x) return;
    if (gridDim.x > 1u) *ptr_cta_done_cnt(mem, gslot_sc) = 0u;

    const uint32_t row_bytes = slice_cols * 4u;
    for (uint32_t p = 0u; p < mem.ranks; p++) {
        mem.ctl->pf_peer_bytes[pslot][p] = split_owner_rows(p, total_rows, split_rows, mem.ranks) * row_bytes;
    }
    const uint32_t col_key = (col_off << 16u) | (slice_cols & 0xFFFFu);
    const uint32_t pending_ebytes = (col_off << 16u) | 4u;
    const uint64_t tag = make_prefill_layout_tag(PF_TAG_ROW_COL_SCAT_F32_SPLIT, total_rows, col_key, split_rows);
    const uint64_t seq = mem.ctl->prefill_slot_seq[pslot] + 1ull;
    mem.ctl->prefill_slot_seq[pslot] = seq;
    const uint64_t ridx = reserve_ring_idx(mem);
    if (!wait_ring_and_slot_credit(mem, ridx, false, 0u, 0ull)) return;
    CommV5WorkItem* wi = &mem.ctl->ring[ridx % COMM_V5_RING_CAP];
    wi->epoch      = mem.epoch;
    wi->seq        = seq;
    wi->layout_tag = tag;
    wi->op         = COMM_V5_OP_PREFILL_COL_SCAT;
    wi->slot       = pslot;
    wi->bytes      = mem.ctl->pf_peer_bytes[pslot][mem.rank];
    wi->flags      = 1u | (total_rows << 16u);
    wi->aux0       = col_key;
    wi->aux1       = total_cols;
    mem.ctl->slot_last_seq[gslot_sc]       = seq;
    mem.ctl->slot_has_sent[gslot_sc]       = 1u;
    mem.ctl->prefill_pending_seq[pslot]    = seq;
    mem.ctl->prefill_pending_rows[pslot]   = total_rows;
    mem.ctl->prefill_pending_cols[pslot]   = slice_cols;
    mem.ctl->prefill_pending_ebytes[pslot] = pending_ebytes;
    mem.ctl->prefill_scatter_gen[pslot]    = target_gen;
    fence_sys();
    st_rel_gpu_u32(&mem.ctl->prefill_phase[pslot], PF_PHASE_SCATTER_SENT);
    st_rel_sys_u64(&wi->tag, ridx);
}

__global__ __launch_bounds__(256, 2)
void prefill_row_col_scatter_send_f32_split_kernel(
    CommV5DevMem mem, const float* __restrict__ local_in,
    uint32_t total_rows, uint32_t split_rows, uint32_t total_cols,
    uint32_t col_off, uint32_t slice_cols, uint32_t pslot)
{
    if (mem.loopback_mode != 0u || !local_in ||
        total_rows == 0u || total_rows > 0xFFFFu || split_rows == 0u || split_rows >= total_rows ||
        total_cols == 0u || slice_cols == 0u || col_off > 0xFFFFu || slice_cols > 0xFFFFu ||
        uint64_t(col_off) + uint64_t(slice_cols) > uint64_t(total_cols) || pslot >= COMM_V5_PREFILL_SLOTS) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) set_gpu_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    const uint64_t row_bytes64 = uint64_t(slice_cols) * 4ull;
    const uint32_t max_o_rows  = max_split_owner_rows(total_rows, split_rows, mem.ranks);
    if (row_bytes64 > uint64_t(mem.prefill_peer_bytes) ||
        uint64_t(max_o_rows) * row_bytes64 > uint64_t(mem.prefill_peer_bytes)) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) set_gpu_err(mem, COMM_V5_ERR_GPU_OVERFLOW);
        return;
    }
    uint64_t target_gen = 0ull;
    if (!prefill_claim_and_gate_send(mem, pslot, target_gen)) return;

    const uint32_t row_bytes = static_cast<uint32_t>(row_bytes64);
    const uint32_t tid = threadIdx.x;
    const uint32_t h1_rows = total_rows - split_rows;
    for (uint32_t owner = 0u; owner < mem.ranks; owner++) {
        const uint32_t r0_a = dev_owner_begin(owner, split_rows, mem.ranks);
        const uint32_t rc_a = dev_owner_rows(owner, split_rows, mem.ranks);
        const uint32_t r0_b = split_rows + dev_owner_begin(owner, h1_rows, mem.ranks);
        const uint32_t rc_b = dev_owner_rows(owner, h1_rows, mem.ranks);
        const uint32_t rc   = rc_a + rc_b;
        if (rc == 0u) continue;
        uint8_t* dst_slice = mem.prefill_send + (uint64_t(pslot) * COMM_V5_MAX_RANKS + owner) * mem.prefill_peer_bytes;
        for (uint32_t lr = blockIdx.x; lr < rc; lr += gridDim.x) {
            const uint32_t gr = (lr < rc_a) ? (r0_a + lr) : (r0_b + (lr - rc_a));
            const uint8_t* src_row = reinterpret_cast<const uint8_t*>(local_in + uint64_t(gr) * total_cols + col_off);
            copy_bytes_cta(dst_slice + uint64_t(lr) * row_bytes, src_row, row_bytes, tid);
        }
    }
    __syncthreads();
    publish_split_col_scat_last_cta(mem, pslot, total_rows, split_rows, total_cols, col_off, slice_cols, target_gen);
}

__global__ __launch_bounds__(256, 2)
void prefill_postwht_scatter_send_split_kernel(
    CommV5DevMem mem, const int32_t* __restrict__ accum_q14,
    const uint32_t* __restrict__ sign_ok, const uint32_t* __restrict__ sign_mask,
    uint32_t total_rows, uint32_t split_rows, uint32_t total_cols,
    uint32_t col_off, uint32_t slice_cols, uint32_t discard_accum, uint32_t pslot
    , const uint32_t* __restrict__ zip_sums
    )
{
    if (mem.loopback_mode != 0u || !accum_q14 || !sign_ok || !sign_mask ||
        total_rows == 0u || total_rows > 0xFFFFu || split_rows == 0u || split_rows >= total_rows ||
        total_cols == 0u || slice_cols == 0u || ((total_cols | col_off | slice_cols) & 127u) != 0u ||
        col_off > 0xFFFFu || slice_cols > 0xFFFFu ||
        uint64_t(col_off) + uint64_t(slice_cols) > uint64_t(total_cols) || pslot >= COMM_V5_PREFILL_SLOTS) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) set_gpu_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    const uint64_t row_bytes64 = uint64_t(slice_cols) * 4ull;
    const uint32_t max_o_rows  = max_split_owner_rows(total_rows, split_rows, mem.ranks);
    if (uint64_t(max_o_rows) * row_bytes64 > uint64_t(mem.prefill_peer_bytes)) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) set_gpu_err(mem, COMM_V5_ERR_GPU_OVERFLOW);
        return;
    }
    uint64_t target_gen = 0ull;
    if (!prefill_claim_and_gate_send(mem, pslot, target_gen)) return;

    kimi::PostWhtPackArgs a{};
    a.accum       = accum_q14;
    a.dst         = mem.prefill_send + uint64_t(pslot) * COMM_V5_MAX_RANKS * mem.prefill_peer_bytes;
    a.peer_stride = mem.prefill_peer_bytes;
    a.sign_mask   = (*sign_ok != 0u) ? sign_mask : nullptr;
    a.rows        = total_rows;
    a.total_cols  = total_cols;
    a.col_off     = col_off;
    a.slice_cols  = slice_cols;
    a.ranks       = mem.ranks;
    a.discard     = discard_accum;
    a.split_rows  = split_rows;
    // On clip, wipe and the ordinary fallback have already produced complete plain Q14.
    kimi::postwht_pack_rows<4u>(a, blockIdx.x * 8u + (threadIdx.x >> 5u), gridDim.x * 8u,
                                a.sign_mask ? zip_sums : nullptr);
    __syncthreads();
    publish_split_col_scat_last_cta(mem, pslot, total_rows, split_rows, total_cols, col_off, slice_cols, target_gen);
}

__global__ __launch_bounds__(256, 2)
void prefill_row_col_owner_reduce_f32_split_kernel(
    CommV5DevMem mem, float* __restrict__ owner_out_f32,
    uint32_t total_rows, uint32_t split_rows, uint32_t total_cols,
    uint32_t col_off, uint32_t slice_cols, uint32_t pslot, uint32_t skip_wait = 0u)
{
    if (mem.loopback_mode != 0u ||
        total_rows == 0u || total_rows > 0xFFFFu || split_rows == 0u || split_rows >= total_rows ||
        total_cols == 0u || slice_cols == 0u || col_off > 0xFFFFu || slice_cols > 0xFFFFu ||
        uint64_t(col_off) + uint64_t(slice_cols) > uint64_t(total_cols) || pslot >= COMM_V5_PREFILL_SLOTS) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) set_gpu_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    const uint64_t row_bytes64 = uint64_t(slice_cols) * 4ull;
    const uint32_t max_o_rows  = max_split_owner_rows(total_rows, split_rows, mem.ranks);
    if (row_bytes64 > uint64_t(mem.prefill_peer_bytes) ||
        uint64_t(max_o_rows) * row_bytes64 > uint64_t(mem.prefill_peer_bytes)) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) set_gpu_err(mem, COMM_V5_ERR_GPU_OVERFLOW);
        return;
    }
    const uint32_t my_rows = split_owner_rows(mem.rank, total_rows, split_rows, mem.ranks);
    if (my_rows > 0u && owner_out_f32 == nullptr) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) set_gpu_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    const uint32_t gslot_sc       = COMM_V5_DECODE_GSLOTS + pslot * 2u;
    const uint32_t col_key        = (col_off << 16u) | (slice_cols & 0xFFFFu);
    const uint32_t pending_ebytes = (col_off << 16u) | 4u;
    if (skip_wait != 0u) {
        if (!prefill_verify_1cta_wait_ready(mem, pslot, gslot_sc, PF_PHASE_RD_CLAIM,
                                            total_rows, slice_cols, pending_ebytes)) return;
    } else {
        if (!claim_prefill_phase(mem, pslot, PF_PHASE_SCATTER_SENT, PF_PHASE_RD_CLAIM,
                                 total_rows, slice_cols, pending_ebytes)) return;
        const uint64_t scatter_seq = mem.ctl->prefill_pending_seq[pslot];
        const uint64_t sc_tag = make_prefill_layout_tag(PF_TAG_ROW_COL_SCAT_F32_SPLIT, total_rows, col_key, split_rows);
        if (!multi_cta_wait_peers(mem, gslot_sc, scatter_seq, sc_tag, mem.active_rails, nullptr, 0u)) return;
    }
    if (my_rows > 0u) {
        const uint32_t gid    = blockIdx.x * 256u + threadIdx.x;
        const uint32_t stride = gridDim.x * 256u;
        const uint8_t* my_buf = mem.prefill_send +
            (uint64_t(pslot) * COMM_V5_MAX_RANKS + mem.rank) * mem.prefill_peer_bytes;
        const bool can_vec4 = (((reinterpret_cast<uintptr_t>(owner_out_f32) & 15u) == 0u) &&
                               ((total_cols & 3u) == 0u) && ((col_off & 3u) == 0u) && ((slice_cols & 3u) == 0u));
        if (can_vec4) {
            const uint32_t slice_v4 = slice_cols >> 2u;
            const uint32_t total_v4 = total_cols >> 2u;
            const uint32_t off_v4   = col_off >> 2u;
            const uint32_t n_v4     = my_rows * slice_v4;
            float4* out_f4 = reinterpret_cast<float4*>(owner_out_f32);
            if (mem.ranks == 6u) {
                auto rx_p = [&](uint32_t r) -> const float4* {
                    return reinterpret_cast<const float4*>((r == mem.rank)
                        ? my_buf
                        : (mem.prefill_recv + (uint64_t(pslot * 2u) * COMM_V5_MAX_RANKS + r) * mem.prefill_peer_bytes));
                };
                const float4* p0 = rx_p(0u); const float4* p1 = rx_p(1u); const float4* p2 = rx_p(2u);
                const float4* p3 = rx_p(3u); const float4* p4 = rx_p(4u); const float4* p5 = rx_p(5u);
                for (uint32_t i = gid; i < n_v4; i += stride) {
                    const uint32_t lr = i / slice_v4;
                    const uint32_t c4 = i - lr * slice_v4;
                    float4 v0 = p0[i], v1 = p1[i], v2 = p2[i], v3 = p3[i], v4 = p4[i], v5 = p5[i];
                    float4 acc;
                    acc.x = (((((0.f + v0.x) + v1.x) + v2.x) + v3.x) + v4.x) + v5.x;
                    acc.y = (((((0.f + v0.y) + v1.y) + v2.y) + v3.y) + v4.y) + v5.y;
                    acc.z = (((((0.f + v0.z) + v1.z) + v2.z) + v3.z) + v4.z) + v5.z;
                    acc.w = (((((0.f + v0.w) + v1.w) + v2.w) + v3.w) + v4.w) + v5.w;
                    out_f4[uint64_t(lr) * total_v4 + off_v4 + c4] = acc;
                }
            } else {
                for (uint32_t i = gid; i < n_v4; i += stride) {
                    const uint32_t lr = i / slice_v4;
                    const uint32_t c4 = i - lr * slice_v4;
                    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
                    for (uint32_t r = 0u; r < mem.ranks; r++) {
                        const uint8_t* rp = (r == mem.rank)
                            ? my_buf
                            : (mem.prefill_recv + (uint64_t(pslot * 2u) * COMM_V5_MAX_RANKS + r) * mem.prefill_peer_bytes);
                        float4 v = reinterpret_cast<const float4*>(rp)[i];
                        acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
                    }
                    out_f4[uint64_t(lr) * total_v4 + off_v4 + c4] = acc;
                }
            }
        } else {
            const uint32_t elems = my_rows * slice_cols;
            for (uint32_t i = gid; i < elems; i += stride) {
                const uint32_t lr = i / slice_cols;
                const uint32_t c  = i - lr * slice_cols;
                float acc = 0.0f;
                for (uint32_t r = 0u; r < mem.ranks; r++) {
                    const uint8_t* rp = (r == mem.rank)
                        ? my_buf
                        : (mem.prefill_recv + (uint64_t(pslot * 2u) * COMM_V5_MAX_RANKS + r) * mem.prefill_peer_bytes);
                    acc += reinterpret_cast<const float*>(rp)[i];
                }
                owner_out_f32[uint64_t(lr) * total_cols + col_off + c] = acc;
            }
        }
    }
    prefill_finish_phase_idle(mem, pslot, gslot_sc, threadIdx.x);
}
}  // namespace kimi_comm_v5

extern "C" {

void kimi_comm_v5_prefill_row_col_scatter_send_f32_split(
    const CommV5DevMem* mem, const float* local_in,
    uint32_t total_rows, uint32_t split_rows, uint32_t total_cols,
    uint32_t col_off, uint32_t slice_cols, uint32_t prefill_slot, cudaStream_t stream)
{
    if (split_rows == 0u || split_rows >= total_rows) {
        kimi_comm_v5_prefill_row_col_scatter_send_f32(mem, local_in, total_rows, total_cols,
                                                      col_off, slice_cols, prefill_slot, stream);
        return;
    }
    if (!mem || !mem->ctl) return;
    if (!local_in || total_rows == 0u || total_rows > 0xFFFFu || total_cols == 0u || slice_cols == 0u ||
        col_off > 0xFFFFu || slice_cols > 0xFFFFu ||
        uint64_t(col_off) + uint64_t(slice_cols) > uint64_t(total_cols) ||
        prefill_slot >= COMM_V5_PREFILL_SLOTS || mem->loopback_mode) {
        kimi_comm_v5::host_record_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    const uint32_t max_o = kimi_comm_v5::max_split_owner_rows(total_rows, split_rows, mem->ranks);
    if (uint64_t(max_o) * uint64_t(slice_cols) * 4ull > uint64_t(mem->prefill_peer_bytes)) {
        kimi_comm_v5::host_record_err(mem, COMM_V5_ERR_GPU_OVERFLOW);
        return;
    }
    const uint64_t tiles = (uint64_t(max_o) * uint64_t(slice_cols) + 1023ull) / 1024ull;
    cudaError_t pre = cudaPeekAtLastError();
    kimi_comm_v5::prefill_row_col_scatter_send_f32_split_kernel<<<prefill_grid(mem, tiles), 256, 0, stream>>>(
        *mem, local_in, total_rows, split_rows, total_cols, col_off, slice_cols, prefill_slot);
    prefill_check_cuda_err(mem, pre);
}

void kimi_ast_postwht_zip_send_split(
    const CommV5DevMem* mem, const float* accum_q14,
    const uint32_t* sign_ok, const uint32_t* sign_mask,
    uint32_t total_rows, uint32_t split_rows, uint32_t total_cols,
    uint32_t col_off, uint32_t slice_cols, uint32_t discard_accum,
    uint32_t prefill_slot, cudaStream_t stream, const uint32_t* zip_sums)
{
    if (split_rows == 0u || split_rows >= total_rows) {
        if (zip_sums) {
            if (mem && mem->ctl) kimi_comm_v5::host_record_err(mem, COMM_V5_ERR_INVALID_ARG);
            return;
        }
        kimi_comm_v5_prefill_postwht_scatter_send(mem, accum_q14, sign_ok, sign_mask, total_rows, total_cols,
                                                  col_off, slice_cols, discard_accum, prefill_slot, stream);
        return;
    }
    if (!mem || !mem->ctl) return;
    if (!accum_q14 || !sign_ok || !sign_mask || (reinterpret_cast<uintptr_t>(accum_q14) & 127u) != 0u ||
        total_rows == 0u || total_rows > 0xFFFFu || total_cols == 0u || slice_cols == 0u ||
        ((total_cols | col_off | slice_cols) & 127u) != 0u ||
        uint64_t(col_off) + uint64_t(slice_cols) > uint64_t(total_cols) ||
        prefill_slot >= COMM_V5_PREFILL_SLOTS || mem->loopback_mode) {
        kimi_comm_v5::host_record_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    const uint32_t max_o = kimi_comm_v5::max_split_owner_rows(total_rows, split_rows, mem->ranks);
    if (uint64_t(max_o) * uint64_t(slice_cols) * 4ull > uint64_t(mem->prefill_peer_bytes)) {
        kimi_comm_v5::host_record_err(mem, COMM_V5_ERR_GPU_OVERFLOW);
        return;
    }
    const uint64_t tiles = (uint64_t(max_o) * uint64_t(slice_cols) + 1023ull) / 1024ull;
    cudaError_t pre = cudaPeekAtLastError();
    kimi_comm_v5::prefill_postwht_scatter_send_split_kernel<<<prefill_grid(mem, tiles), 256, 0, stream>>>(
        *mem, reinterpret_cast<const int32_t*>(accum_q14), sign_ok, sign_mask,
        total_rows, split_rows, total_cols, col_off, slice_cols, discard_accum ? 1u : 0u, prefill_slot
        , zip_sums
        );
    prefill_check_cuda_err(mem, pre);
}

void kimi_comm_v5_prefill_postwht_scatter_send_split(
    const CommV5DevMem* mem, const float* accum_q14,
    const uint32_t* sign_ok, const uint32_t* sign_mask,
    uint32_t total_rows, uint32_t split_rows, uint32_t total_cols,
    uint32_t col_off, uint32_t slice_cols, uint32_t discard_accum,
    uint32_t prefill_slot, cudaStream_t stream)
{
    kimi_ast_postwht_zip_send_split(mem, accum_q14, sign_ok, sign_mask, total_rows, split_rows, total_cols,
                                   col_off, slice_cols, discard_accum, prefill_slot, stream, nullptr);
}

void kimi_comm_v5_prefill_row_col_owner_reduce_f32_split(
    const CommV5DevMem* mem, float* owner_out_f32,
    uint32_t total_rows, uint32_t split_rows, uint32_t total_cols,
    uint32_t col_off, uint32_t slice_cols, uint32_t prefill_slot, cudaStream_t stream)
{
    if (split_rows == 0u || split_rows >= total_rows) {
        kimi_comm_v5_prefill_row_col_owner_reduce_f32(mem, owner_out_f32, total_rows, total_cols,
                                                      col_off, slice_cols, prefill_slot, stream);
        return;
    }
    if (!mem || !mem->ctl) return;
    const uint32_t my_rows = kimi_comm_v5::split_owner_rows(mem->rank, total_rows, split_rows, mem->ranks);
    if (total_rows == 0u || total_rows > 0xFFFFu || total_cols == 0u || slice_cols == 0u ||
        col_off > 0xFFFFu || slice_cols > 0xFFFFu ||
        uint64_t(col_off) + uint64_t(slice_cols) > uint64_t(total_cols) ||
        prefill_slot >= COMM_V5_PREFILL_SLOTS || mem->loopback_mode || (my_rows > 0u && !owner_out_f32)) {
        kimi_comm_v5::host_record_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    const uint32_t max_o = kimi_comm_v5::max_split_owner_rows(total_rows, split_rows, mem->ranks);
    if (uint64_t(max_o) * uint64_t(slice_cols) * 4ull > uint64_t(mem->prefill_peer_bytes)) {
        kimi_comm_v5::host_record_err(mem, COMM_V5_ERR_GPU_OVERFLOW);
        return;
    }
    const uint64_t tiles = (uint64_t(my_rows) * uint64_t(slice_cols) + 1023ull) / 1024ull;
    const uint32_t skip_wait = pf_wait_1cta_enabled() ? 1u : 0u;
    const uint32_t col_key = (col_off << 16u) | (slice_cols & 0xFFFFu);
    const uint32_t pending_ebytes = (col_off << 16u) | 4u;
    cudaError_t pre = cudaPeekAtLastError();
    if (skip_wait != 0u) {
        const uint64_t sc_tag = kimi_comm_v5::make_prefill_layout_tag(
            kimi_comm_v5::PF_TAG_ROW_COL_SCAT_F32_SPLIT, total_rows, col_key, split_rows);
        kimi_comm_v5::prefill_wait_peers_1cta_kernel<<<1, 32, 0, stream>>>(
            *mem, prefill_slot, 0u, total_rows, slice_cols, pending_ebytes, sc_tag);
    }
    kimi_comm_v5::prefill_row_col_owner_reduce_f32_split_kernel<<<prefill_grid(mem, tiles), 256, 0, stream>>>(
        *mem, owner_out_f32, total_rows, split_rows, total_cols, col_off, slice_cols, prefill_slot, skip_wait);
    prefill_check_cuda_err(mem, pre);
}

}  // extern "C"
