// kimi_prefill_v7_bridge.cu — Complete High-Throughput M <= 4096 Prefill Engine Bridge
#include "../sched_v7/sched_page.h"
#include "kimi_prefill_v7_bridge.h"
#include "prefill_moe_dispatch.cuh"
#include "../prefill_v7/down_owner_rows.cuh"
#include "moe_rs_overlap.cuh"
#include "../prefill_v7/dsa_pack_shard.cuh"
#if KIMI_DSA_PERSIST_BOUNDS
#include "../sched_v7/prefill_plan.h"
#endif
#include "../include/kimi_comm_v5_ext.h"
#include "../comm_v5/comm_prefill_v5.cuh"
#include "../comm_v5/comm_ptx_v5.cuh"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <vector>

namespace kimi_prefill_v7 {

#if KIMI_PREFILL_DOWN_OWNER_ROWS_CHECK
KimiFastStatus PrefillReplicaSet::report_down(CommV5Handle* comm, uint32_t rank, bool release, cudaError_t sync) const {
    if (!down) return KIMI_FAST_OK;
    if (!release && ++down_chunks != 1 && down_chunks % 64 != 0) return KIMI_FAST_OK;
    owner_down::Report local, all;
    local.ok = sync == cudaSuccess && cudaMemcpy(local.counts[rank], down_counts, sizeof(local.counts[rank]),
                                                 cudaMemcpyDeviceToHost) == cudaSuccess;
    if (!kimi_comm_v5_ctrl_allreduce_and_bytes(comm, reinterpret_cast<const uint8_t*>(&local),
                                               reinterpret_cast<uint8_t*>(&all), sizeof(all))) return KIMI_FAST_ERR_RDMA;
    if (!all.ok) {
        if (rank == 0) std::fprintf(stderr, "[down-owner-check] r0 %s chunks=%llu counter readback failed\n",
                                    release ? "release" : "prefill", (unsigned long long)down_chunks);
        return KIMI_FAST_ERR_CUDA;
    }
    if (rank == 0) {
        unsigned long long rows, mismatches;
        all.totals(rows, mismatches);
        std::fprintf(stderr, "[down-owner-check] r0 %s chunks=%llu receiver_rows=%llu word_mismatches=%llu\n",
                     release ? "release" : "prefill", (unsigned long long)down_chunks, rows, mismatches);
    }
    return KIMI_FAST_OK;
}
#endif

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

// ============================================================================
// 2-Stage Sharded Bulk Prefill (>64K..1M) Helpers & Pipelined ALLGATHER_BULK Kernels
// Strictly uses comm_v5's CPU-proxy ring/slot protocol (ZERO GPU NIC MMIO/doorbells!)
// ============================================================================
static constexpr uint32_t SH_BULK_LP_STRIDE_CAP = 4096u;  // covers up to 1M tokens (4096 pages)
static constexpr uint32_t PF2_PHASE_IDLE        = 0u;
static constexpr uint32_t PF2_PHASE_SC_CLAIM    = 1u;
static constexpr uint32_t PF2_PHASE_GATHER_SENT = 4u;
static constexpr uint32_t PF2_PHASE_GA_CLAIM    = 5u;

__device__ __forceinline__ uint64_t pf2_make_layout_tag(
    uint32_t op, uint32_t a, uint32_t b, uint32_t c)
{
    uint64_t h = 14695981039346656037ull;
    auto mix = [&](uint32_t v) { h ^= uint64_t(v); h *= 1099511628211ull; };
    mix(op); mix(a); mix(b); mix(c);
    return (h == 0ull) ? 1ull : h;
}

__device__ __forceinline__ bool pf2_wait_slot_credits(
    const CommV5DevMem& mem, uint32_t gslot_sc, uint32_t gslot_ga)
{
    if (mem.ctl->slot_has_sent[gslot_sc] != 0u) {
        if (!kimi_comm_v5::wait_slot_send_credit(mem, true, gslot_sc, mem.ctl->slot_last_seq[gslot_sc])) {
            return false;
        }
    }
    if (mem.ctl->slot_has_sent[gslot_ga] != 0u) {
        if (!kimi_comm_v5::wait_slot_send_credit(mem, true, gslot_ga, mem.ctl->slot_last_seq[gslot_ga])) {
            return false;
        }
    }
    return !kimi_comm_v5::check_fault(mem);
}

__device__ __forceinline__ bool pf2_claim_and_gate_send(
    const CommV5DevMem& mem, uint32_t pslot, uint64_t& out_target_gen)
{
    const uint32_t gslot_sc   = COMM_V5_DECODE_GSLOTS + pslot * 2u;
    const uint32_t gslot_ga   = gslot_sc + 1u;
    const uint64_t target_gen = mem.ctl->prefill_scatter_gen[pslot] + 1ull;
    out_target_gen            = target_gen;
    __shared__ uint32_t sm_ok;
    const uint32_t tid   = threadIdx.x;
    const bool use_gpu   = (mem.gpu_ctl != nullptr);
    uint64_t* gate_cnt_p = kimi_comm_v5::ptr_scatter_gate_cnt(mem, pslot);
    uint32_t* gate_ok_p  = kimi_comm_v5::ptr_scatter_gate_ok(mem, pslot);

    if (blockIdx.x == 0u) {
        if (tid == 0u) {
            bool ok = false;
            if (!kimi_comm_v5::check_fault(mem)) {
                if (kimi_comm_v5::atomic_cas_gpu_u32(&mem.ctl->prefill_phase[pslot], PF2_PHASE_IDLE, PF2_PHASE_SC_CLAIM) != PF2_PHASE_IDLE) {
                    kimi_comm_v5::set_gpu_err(mem, COMM_V5_ERR_INVALID_ARG);
                } else {
                    ok = pf2_wait_slot_credits(mem, gslot_sc, gslot_ga);
                }
            }
            sm_ok = ok ? 1u : 0u;
            if (gridDim.x > 1u) {
                *gate_ok_p = sm_ok;
                kimi_comm_v5::st_rel_gpu_u64(gate_cnt_p, target_gen);
            }
        }
        __syncthreads();
    } else {
        if (tid == 0u) {
            const uint64_t t0 = (mem.timeout_ns != 0ull) ? kimi_comm_v5::globaltimer_ns() : 0ull;
            uint32_t ok   = 1u;
            uint32_t spin = 0u;
            for (;;) {
                if (spin != 0u && (spin & 63u) == 0u && kimi_comm_v5::check_fault(mem)) { ok = 0u; break; }
                uint64_t v = use_gpu ? kimi_comm_v5::ld_acq_gpu_u64(gate_cnt_p)
                                     : kimi_comm_v5::ld_vol_global_u64(gate_cnt_p);
                if (v == target_gen) {
                    if (!use_gpu) (void)kimi_comm_v5::ld_acq_sys_u64(gate_cnt_p);
                    ok = (*gate_ok_p != 0u && !kimi_comm_v5::check_fault(mem)) ? 1u : 0u;
                    break;
                }
                if (++spin >= (use_gpu ? 128u : 2048u)) {
                    if (mem.timeout_ns != 0ull && (kimi_comm_v5::globaltimer_ns() - t0) > mem.timeout_ns) {
                        kimi_comm_v5::set_gpu_err(mem, COMM_V5_ERR_GPU_TIMEOUT);
                        ok = 0u;
                        break;
                    }
                    kimi_comm_v5::sleep_adaptive(spin, 32u);
                }
            }
            sm_ok = ok;
        }
        __syncthreads();
    }
    return sm_ok != 0u;
}

__device__ __forceinline__ bool pf2_claim_phase(
    const CommV5DevMem& mem, uint32_t pslot, uint32_t expect_phase, uint32_t claim_phase,
    uint32_t chunk_rows, uint32_t cols, uint32_t ebytes)
{
    __shared__ uint32_t sm_claim_ok;
    if (threadIdx.x == 0u) {
        bool ok = !kimi_comm_v5::check_fault(mem) &&
                  (mem.ctl->prefill_pending_rows[pslot] == chunk_rows) &&
                  (mem.ctl->prefill_pending_cols[pslot] == cols) &&
                  (mem.ctl->prefill_pending_ebytes[pslot] == ebytes);
        if (ok && blockIdx.x == 0u) {
            if (kimi_comm_v5::atomic_cas_gpu_u32(&mem.ctl->prefill_phase[pslot], expect_phase, claim_phase) != expect_phase) {
                ok = false;
            }
        }
        if (!ok && !kimi_comm_v5::check_fault(mem)) {
            kimi_comm_v5::set_gpu_err(mem, COMM_V5_ERR_INVALID_ARG);
        }
        sm_claim_ok = ok ? 1u : 0u;
    }
    __syncthreads();
    return sm_claim_ok != 0u;
}

__device__ __forceinline__ void pf2_publish_ag_bulk_last_cta(
    const CommV5DevMem& mem, uint32_t pslot, uint32_t gslot_ga,
    uint32_t chunk_rows, uint32_t pending_cols, uint32_t pending_ebytes,
    uint32_t wi_bytes, uint32_t wi_aux0, uint32_t wi_aux1, uint64_t layout_tag,
    uint64_t target_gen)
{
    if (threadIdx.x != 0u) return;
    uint32_t arrived = (gridDim.x == 1u)
        ? 0u
        : kimi_comm_v5::atomic_add_gpu_u32(kimi_comm_v5::ptr_cta_done_cnt(mem, gslot_ga), 1u);
    if (arrived + 1u == gridDim.x) {
        if (gridDim.x > 1u) *kimi_comm_v5::ptr_cta_done_cnt(mem, gslot_ga) = 0u;
        const uint64_t seq  = mem.ctl->prefill_slot_seq[pslot] + 1ull;
        mem.ctl->prefill_slot_seq[pslot] = seq;
        const uint64_t ridx = kimi_comm_v5::reserve_ring_idx(mem);
        if (!kimi_comm_v5::wait_ring_and_slot_credit(mem, ridx, false, 0u, 0ull)) return;
        CommV5WorkItem* wi = &mem.ctl->ring[ridx % COMM_V5_RING_CAP];
        wi->epoch      = mem.epoch;
        wi->seq        = seq;
        wi->layout_tag = layout_tag;
        wi->op         = COMM_V5_OP_ALLGATHER_BULK;
        wi->slot       = pslot;
        wi->bytes      = wi_bytes;
        wi->flags      = 1u | (chunk_rows << 16u);
        wi->aux0       = wi_aux0;
        wi->aux1       = wi_aux1;
        mem.ctl->slot_last_seq[gslot_ga]       = seq;
        mem.ctl->slot_has_sent[gslot_ga]       = 1u;
        mem.ctl->prefill_pending_seq[pslot]    = seq;
        mem.ctl->prefill_pending_rows[pslot]   = chunk_rows;
        mem.ctl->prefill_pending_cols[pslot]   = pending_cols;
        mem.ctl->prefill_pending_ebytes[pslot] = pending_ebytes;
        mem.ctl->prefill_scatter_gen[pslot]    = target_gen;
        kimi_comm_v5::fence_sys();
        kimi_comm_v5::st_rel_gpu_u32(&mem.ctl->prefill_phase[pslot], PF2_PHASE_GATHER_SENT);
        kimi_comm_v5::st_rel_sys_u64(&wi->tag, ridx);
    }
}

__device__ __forceinline__ void pf2_finish_phase_idle(
    const CommV5DevMem& mem, uint32_t pslot, uint32_t gslot, uint32_t tid)
{
    __syncthreads();
    if (tid == 0u) {
        uint32_t arrived = (gridDim.x == 1u)
            ? 0u
            : kimi_comm_v5::atomic_add_gpu_u32(kimi_comm_v5::ptr_cta_done_cnt(mem, gslot), 1u);
        if (arrived + 1u == gridDim.x) {
            *kimi_comm_v5::ptr_cta_enter_cnt(mem, gslot) = 0u;
            if (gridDim.x > 1u) *kimi_comm_v5::ptr_cta_done_cnt(mem, gslot) = 0u;
            kimi_comm_v5::st_rel_gpu_u32(&mem.ctl->prefill_phase[pslot], PF2_PHASE_IDLE);
        }
    }
}

static inline uint32_t pf2_grid(const CommV5DevMem* mem, uint64_t work_units) {
    uint32_t hw_cap = (mem && mem->max_wait_ctas > 0u) ? mem->max_wait_ctas : 48u;
    uint32_t cap = (hw_cap < 16u) ? hw_cap : 16u;
    if (work_units < 1ull) return 1u;
    return (work_units > uint64_t(cap)) ? cap : static_cast<uint32_t>(work_units);
}

#if KIMI_DSA_PERSIST_BOUNDS && KIMI_DSA_PERSIST_BOUNDS_CHECK
__global__ void pf_compare_dsa(const uint32_t* pos, const float* scores, const uint32_t* ref_pos,
                               const float* ref_scores, uint32_t n, unsigned long long* diff) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && (pos[i] != ref_pos[i] || __float_as_uint(scores[i]) != __float_as_uint(ref_scores[i])))
        atomicAdd(diff, 1ull);
}

#if KIMI_DSA_ADAPTIVE_STAGE2
__global__ void pf_compare_mla(const __nv_bfloat16* out, const uint8_t* q, const uint8_t* scales,
                               const uint8_t* saved, size_t elems, unsigned long long* diff) {
    size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < elems && (reinterpret_cast<const uint16_t*>(out)[i] != reinterpret_cast<const uint16_t*>(saved)[i] ||
                      q[i] != saved[elems * 2u + i] ||
                      (i < elems / 32u && scales[i] != saved[elems * 3u + i]))) atomicAdd(diff, 1ull);
}
#endif
#endif

// Stage 1: Pipelined ALLGATHER_BULK of local Top-K (score_f32, global_pos_u32) pairs (op_tag = 0x5Cu)
__global__ __launch_bounds__(256, 2)
void pf2_dsa_topk_ag_send_kernel(
    CommV5DevMem mem,
    const float* __restrict__ local_scores,
    const uint32_t* __restrict__ local_pos,
    uint32_t ag_m,
    uint32_t keep_k,
    uint32_t pslot)
{
    if (mem.loopback_mode != 0u || ag_m == 0u || ag_m > 0xFFFFu ||
        keep_k == 0u || keep_k > KIMI_IDX_KEEP || pslot >= COMM_V5_PREFILL_SLOTS ||
        !local_scores || !local_pos) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) kimi_comm_v5::set_gpu_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    const uint64_t total_items = uint64_t(ag_m) * uint64_t(keep_k);
    const uint64_t send_bytes  = total_items * 8ull;
    if (send_bytes > uint64_t(mem.prefill_peer_bytes)) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) kimi_comm_v5::set_gpu_err(mem, COMM_V5_ERR_GPU_OVERFLOW);
        return;
    }

    uint64_t target_gen = 0ull;
    if (!pf2_claim_and_gate_send(mem, pslot, target_gen)) return;

    auto* my_dst = reinterpret_cast<kimi_v7::DsaScorePosV7*>(
        mem.prefill_send + (uint64_t(pslot) * COMM_V5_MAX_RANKS + mem.rank) * mem.prefill_peer_bytes);
    const uint64_t gid    = uint64_t(blockIdx.x) * 256ull + threadIdx.x;
    const uint64_t stride = uint64_t(gridDim.x) * 256ull;
    for (uint64_t i = gid; i < total_items; i += stride) {
        kimi_v7::DsaScorePosV7 pr;
        pr.score  = local_scores[i];
        pr.pos    = local_pos[i];
        my_dst[i] = pr;
    }
    __syncthreads();

    const uint32_t gslot_ga = COMM_V5_DECODE_GSLOTS + pslot * 2u + 1u;
    const uint64_t ga_tag   = pf2_make_layout_tag(0x5Cu, ag_m, keep_k, 8u);
    pf2_publish_ag_bulk_last_cta(
        mem, pslot, gslot_ga, ag_m, keep_k, 8u,
        static_cast<uint32_t>(send_bytes), ag_m, keep_k, ga_tag, target_gen);
}

__global__ __launch_bounds__(256, 2)
void pf2_dsa_topk_ag_wait_kernel(
    CommV5DevMem mem,
    uint32_t ag_m,
    uint32_t keep_k,
    kimi_v7::DsaScorePosV7* __restrict__ out_rank_pairs,
    uint32_t pslot)
{
    if (mem.loopback_mode != 0u || ag_m == 0u || ag_m > 0xFFFFu ||
        keep_k == 0u || keep_k > KIMI_IDX_KEEP || pslot >= COMM_V5_PREFILL_SLOTS ||
        !out_rank_pairs) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) kimi_comm_v5::set_gpu_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    const uint64_t rank_bytes64 = uint64_t(ag_m) * uint64_t(keep_k) * 8ull;
    if (rank_bytes64 > uint64_t(mem.prefill_peer_bytes)) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) kimi_comm_v5::set_gpu_err(mem, COMM_V5_ERR_GPU_OVERFLOW);
        return;
    }
    if (!pf2_claim_phase(mem, pslot, PF2_PHASE_GATHER_SENT, PF2_PHASE_GA_CLAIM, ag_m, keep_k, 8u)) {
        return;
    }

    const uint32_t gslot_ga   = COMM_V5_DECODE_GSLOTS + pslot * 2u + 1u;
    const uint64_t gather_seq = mem.ctl->prefill_pending_seq[pslot];
    const uint64_t ga_tag     = pf2_make_layout_tag(0x5Cu, ag_m, keep_k, 8u);
    if (!kimi_comm_v5::multi_cta_wait_peers(mem, gslot_ga, gather_seq, ga_tag, mem.active_rails, nullptr, 0u)) {
        return;
    }

    const uint32_t tid        = threadIdx.x;
    const uint32_t gid        = blockIdx.x * 256u + tid;
    const uint32_t stride     = gridDim.x * 256u;
    const uint32_t rank_bytes = static_cast<uint32_t>(rank_bytes64);
    const uint8_t* self_p     = mem.prefill_send +
        (uint64_t(pslot) * COMM_V5_MAX_RANKS + mem.rank) * mem.prefill_peer_bytes;
    uint8_t* dst_base = reinterpret_cast<uint8_t*>(out_rank_pairs);

    for (uint32_t owner = 0u; owner < mem.ranks; owner++) {
        const uint8_t* src_slice = (owner == mem.rank)
            ? self_p
            : (mem.prefill_recv + (uint64_t(pslot * 2u + 1u) * COMM_V5_MAX_RANKS + owner) * mem.prefill_peer_bytes);
        kimi_comm_v5::copy_bytes_grid(dst_base + uint64_t(owner) * rank_bytes, src_slice, rank_bytes, gid, stride);
    }
    pf2_finish_phase_idle(mem, pslot, gslot_ga, tid);
}

// Stage 2: 100% Bit-Deterministic 1-CTA Ballot-Scan Partition of d_active_keys[0..num_active-1]
// Produces strictly ascending compact indices per owner rank (identical across all 6 ranks!).
__global__ __launch_bounds__(256, 1)
void pf2_partition_active_keys_kernel(
    const uint32_t* __restrict__ active_keys,
    uint32_t num_active,
    const uint32_t* __restrict__ seq_gpages_dev,
    uint32_t world_size,
    uint32_t rank_stride,
    uint32_t* __restrict__ out_rank_idx,
    uint32_t* __restrict__ out_rank_cnt)
{
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    __shared__ uint32_t sm_total[COMM_V5_MAX_RANKS];
    __shared__ uint32_t sm_base[COMM_V5_MAX_RANKS];
    __shared__ uint32_t sm_wcnt[COMM_V5_MAX_RANKS][8];
    __shared__ uint32_t sm_woff[COMM_V5_MAX_RANKS][8];

    if (tid < COMM_V5_MAX_RANKS) sm_total[tid] = 0u;
    __syncthreads();

    const uint32_t n_round = (num_active + 255u) & ~255u;
    for (uint32_t base = 0u; base < n_round; base += 256u) {
        const uint32_t k = base + tid;
        uint32_t owner = COMM_V5_MAX_RANKS;
        if (k < num_active) {
            const uint32_t pos = active_keys[k];
            const uint32_t gp  = seq_gpages_dev[pos >> 8u];
            if (gp != 0xFFFFFFFFu) owner = sched_page_owner(gp, pos >> 8u, world_size);
        }
        uint32_t my_lane_off = 0u;
        for (uint32_t r = 0u; r < world_size; r++) {
            const uint32_t m = __ballot_sync(0xFFFFFFFFu, owner == r);
            if (lane == 0u) sm_wcnt[r][warp] = __popc(m);
            if (owner == r) my_lane_off = __popc(m & ((1u << lane) - 1u));
        }
        __syncthreads();
        if (tid < world_size) {
            const uint32_t r = tid;
            uint32_t acc = 0u;
            sm_base[r] = sm_total[r];
            for (uint32_t w = 0u; w < 8u; w++) {
                sm_woff[r][w] = acc;
                acc += sm_wcnt[r][w];
            }
            sm_total[r] += acc;
        }
        __syncthreads();
        if (owner < world_size) {
            const uint32_t dst_i = sm_base[owner] + sm_woff[owner][warp] + my_lane_off;
            out_rank_idx[uint64_t(owner) * rank_stride + dst_i] = k;
        }
        __syncthreads();
    }
    if (tid < world_size) out_rank_cnt[tid] = sm_total[tid];
}

// Stage 2: Pipelined ALLGATHER_BULK of Sparse-Union Selected MLA KV (1,152 B/key, op_tag = 0x5Du)
// Reconstructs compact out_compact_mla[0..num_active-1, 576] in exact d_active_keys order!
__global__ __launch_bounds__(256, 2)
void pf2_selected_mla_kv_bulk_send_kernel(
    CommV5DevMem mem,
    const __nv_bfloat16* __restrict__ mla_layer_base,
    uint64_t mla_page_stride_elems,
    uint32_t max_local_pages,
    const uint32_t* __restrict__ seq_gpages_dev,
    const uint32_t* __restrict__ active_keys,
    uint32_t num_active,
    const uint32_t* __restrict__ act_rank_idx,
    const uint32_t* __restrict__ act_rank_cnt,
    uint32_t rank_stride,
    uint32_t key_off,
    uint32_t key_cap,
    uint32_t pslot)
{
    if (mem.loopback_mode != 0u || num_active == 0u || num_active > 0xFFFFFu ||
        key_off > 0xFFFFFu || key_cap == 0u || key_cap > 0xFFFFu ||
        rank_stride == 0u || pslot >= COMM_V5_PREFILL_SLOTS ||
        !mla_layer_base || !seq_gpages_dev || !active_keys || !act_rank_idx || !act_rank_cnt ||
        ((reinterpret_cast<uintptr_t>(mla_layer_base) & 15u) != 0u) ||
        ((mla_page_stride_elems & 7ull) != 0ull)) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) kimi_comm_v5::set_gpu_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    constexpr uint32_t TOK_BYTES = 1152u;  // 576 BF16 = 72 uint4
    if (uint64_t(key_cap) * uint64_t(TOK_BYTES) > uint64_t(mem.prefill_peer_bytes)) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) kimi_comm_v5::set_gpu_err(mem, COMM_V5_ERR_GPU_OVERFLOW);
        return;
    }

    uint64_t target_gen = 0ull;
    if (!pf2_claim_and_gate_send(mem, pslot, target_gen)) return;

    const uint32_t tid      = threadIdx.x;
    const uint32_t sub      = tid >> 7u;    // 0 or 1 (2 tokens/CTA iter)
    const uint32_t ltid     = tid & 127u;   // 0..71 active (72 * 16B = 1152B)
    const uint32_t my_tot   = act_rank_cnt[mem.rank];
    const uint32_t my_cnt   = (my_tot > key_off) ? min(key_cap, my_tot - key_off) : 0u;
    const uint32_t* my_idxs = act_rank_idx + uint64_t(mem.rank) * rank_stride;
    uint8_t* my_buf         = mem.prefill_send +
        (uint64_t(pslot) * COMM_V5_MAX_RANKS + mem.rank) * mem.prefill_peer_bytes;

    for (uint32_t t = (blockIdx.x << 1u) + sub; t < my_cnt; t += (gridDim.x << 1u)) {
        const uint32_t k       = my_idxs[key_off + t];
        const uint32_t pos     = active_keys[k];
        const uint32_t lp      = pos >> 8u;
        const uint32_t off     = pos & 255u;
        const uint32_t gp      = seq_gpages_dev[lp];
        const uint32_t local_p = sched_page_local_index(gp, mem.ranks);
        if (ltid < 72u) {
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (gp != 0xFFFFFFFFu && local_p < max_local_pages) {
                v = reinterpret_cast<const uint4*>(
                    mla_layer_base + uint64_t(local_p) * mla_page_stride_elems + uint64_t(off) * 576ull)[ltid];
            }
            reinterpret_cast<uint4*>(my_buf + uint64_t(t) * TOK_BYTES)[ltid] = v;
        }
    }
    __syncthreads();

    const uint32_t gslot_ga = COMM_V5_DECODE_GSLOTS + pslot * 2u + 1u;
    const uint32_t num_blks = (num_active + 255u) >> 8u;
    const uint64_t ga_tag   = pf2_make_layout_tag(0x5Du, num_active, key_off, key_cap);
    pf2_publish_ag_bulk_last_cta(
        mem, pslot, gslot_ga, num_blks, num_active, key_off,
        my_cnt * TOK_BYTES, key_off, key_cap, ga_tag, target_gen);
}

__global__ __launch_bounds__(256, 2)
void pf2_selected_mla_kv_bulk_wait_kernel(
    CommV5DevMem mem,
    uint32_t num_active,
    const uint32_t* __restrict__ act_rank_idx,
    const uint32_t* __restrict__ act_rank_cnt,
    uint32_t rank_stride,
    uint32_t key_off,
    uint32_t key_cap,
    __nv_bfloat16* __restrict__ out_compact_mla,
    uint32_t pslot)
{
    if (mem.loopback_mode != 0u || num_active == 0u || num_active > 0xFFFFFu ||
        key_off > 0xFFFFFu || key_cap == 0u || key_cap > 0xFFFFu ||
        rank_stride == 0u || pslot >= COMM_V5_PREFILL_SLOTS ||
        !act_rank_idx || !act_rank_cnt || !out_compact_mla ||
        ((reinterpret_cast<uintptr_t>(out_compact_mla) & 15u) != 0u)) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) kimi_comm_v5::set_gpu_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    constexpr uint32_t TOK_BYTES = 1152u;
    if (uint64_t(key_cap) * uint64_t(TOK_BYTES) > uint64_t(mem.prefill_peer_bytes)) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) kimi_comm_v5::set_gpu_err(mem, COMM_V5_ERR_GPU_OVERFLOW);
        return;
    }
    const uint32_t num_blks = (num_active + 255u) >> 8u;
    if (!pf2_claim_phase(mem, pslot, PF2_PHASE_GATHER_SENT, PF2_PHASE_GA_CLAIM, num_blks, num_active, key_off)) {
        return;
    }

    const uint32_t gslot_ga   = COMM_V5_DECODE_GSLOTS + pslot * 2u + 1u;
    const uint64_t gather_seq = mem.ctl->prefill_pending_seq[pslot];
    const uint64_t ga_tag     = pf2_make_layout_tag(0x5Du, num_active, key_off, key_cap);
    if (!kimi_comm_v5::multi_cta_wait_peers(mem, gslot_ga, gather_seq, ga_tag, mem.active_rails, nullptr, 0u)) {
        return;
    }

    const uint32_t tid    = threadIdx.x;
    const uint32_t sub    = tid >> 7u;
    const uint32_t ltid   = tid & 127u;
    const uint8_t* self_p = mem.prefill_send +
        (uint64_t(pslot) * COMM_V5_MAX_RANKS + mem.rank) * mem.prefill_peer_bytes;

    for (uint32_t owner = 0u; owner < mem.ranks; owner++) {
        const uint32_t own_tot = act_rank_cnt[owner];
        const uint32_t cnt     = (own_tot > key_off) ? min(key_cap, own_tot - key_off) : 0u;
        if (cnt == 0u) continue;
        const uint32_t* own_idxs = act_rank_idx + uint64_t(owner) * rank_stride;
        const uint8_t* src_slice = (owner == mem.rank)
            ? self_p
            : (mem.prefill_recv + (uint64_t(pslot * 2u + 1u) * COMM_V5_MAX_RANKS + owner) * mem.prefill_peer_bytes);

        for (uint32_t t = (blockIdx.x << 1u) + sub; t < cnt; t += (gridDim.x << 1u)) {
            const uint32_t k = own_idxs[key_off + t];
            if (k < num_active && ltid < 72u) {
                reinterpret_cast<uint4*>(out_compact_mla + uint64_t(k) * 576ull)[ltid] =
                    reinterpret_cast<const uint4*>(src_slice + uint64_t(t) * TOK_BYTES)[ltid];
            }
        }
    }
    pf2_finish_phase_idle(mem, pslot, gslot_ga, tid);
}

// 1-Stage Bulk Sharded Prefix KV+DSA AllGather for >64K..80K (65537 <= prefix_len <= 81920,
// op_tag = 0x5Eu with_dsa / 0x5Fu mla_only; strictly CPU-proxy COMM_V5_OP_ALLGATHER_BULK!).
__global__ __launch_bounds__(256, 2)
void pf2_sharded_prefix_kv_dsa_bulk_send_kernel(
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
    if (mem.loopback_mode != 0u || prefix_len == 0u || prefix_len > (SH_BULK_LP_STRIDE_CAP << 8u) ||
        page_off > 0xFFFFu || page_cap == 0u || page_cap > 0xFFFFu ||
        max_own_stride == 0u || pslot >= COMM_V5_PREFILL_SLOTS ||
        !mla_layer_base || !seq_gpages_dev || !rank_lps_dev || !rank_own_cnts_dev ||
        ((reinterpret_cast<uintptr_t>(mla_layer_base) & 15u) != 0u) ||
        ((mla_page_stride_elems & 7ull) != 0ull) ||
        (dsa_layer_base_opt != nullptr &&
         (((reinterpret_cast<uintptr_t>(dsa_layer_base_opt) & 15u) != 0u) ||
          ((dsa_page_stride_elems & 7ull) != 0ull)))) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) kimi_comm_v5::set_gpu_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    const bool     with_dsa   = (dsa_layer_base_opt != nullptr);
    const uint32_t tok_bytes  = with_dsa ? 1408u : 1152u;
    const uint64_t page_bytes = 256ull * uint64_t(tok_bytes);
    if (uint64_t(page_cap) * page_bytes > uint64_t(mem.prefill_peer_bytes)) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) kimi_comm_v5::set_gpu_err(mem, COMM_V5_ERR_GPU_OVERFLOW);
        return;
    }

    uint64_t target_gen = 0ull;
    if (!pf2_claim_and_gate_send(mem, pslot, target_gen)) return;

    const uint32_t tid      = threadIdx.x;
    const uint32_t sub      = tid >> 7u;
    const uint32_t ltid     = tid & 127u;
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
    const uint32_t op_tag    = with_dsa ? 0x5Eu : 0x5Fu;
    const uint64_t ga_tag    = pf2_make_layout_tag(op_tag, prefix_len, slice_key, tok_bytes);
    pf2_publish_ag_bulk_last_cta(
        mem, pslot, gslot_ga, num_lp, prefix_len, slice_key,
        my_toks * tok_bytes, prefix_len, slice_key, ga_tag, target_gen);
}

__global__ __launch_bounds__(256, 2)
void pf2_sharded_prefix_kv_dsa_bulk_wait_kernel(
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
    if (mem.loopback_mode != 0u || prefix_len == 0u || prefix_len > (SH_BULK_LP_STRIDE_CAP << 8u) ||
        page_off > 0xFFFFu || page_cap == 0u || page_cap > 0xFFFFu ||
        max_own_stride == 0u || pslot >= COMM_V5_PREFILL_SLOTS ||
        !rank_lps_dev || !rank_own_cnts_dev || !out_mla_contig ||
        ((reinterpret_cast<uintptr_t>(out_mla_contig) & 15u) != 0u) ||
        (out_dsa_contig_opt != nullptr && ((reinterpret_cast<uintptr_t>(out_dsa_contig_opt) & 15u) != 0u))) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) kimi_comm_v5::set_gpu_err(mem, COMM_V5_ERR_INVALID_ARG);
        return;
    }
    const bool     with_dsa  = (out_dsa_contig_opt != nullptr);
    const uint32_t tok_bytes = with_dsa ? 1408u : 1152u;
    if (uint64_t(page_cap) * 256ull * uint64_t(tok_bytes) > uint64_t(mem.prefill_peer_bytes)) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) kimi_comm_v5::set_gpu_err(mem, COMM_V5_ERR_GPU_OVERFLOW);
        return;
    }
    const uint32_t num_lp    = (prefix_len + 255u) >> 8u;
    const uint32_t slice_key = (page_off << 16u) | (page_cap & 0xFFFFu);
    if (!pf2_claim_phase(mem, pslot, PF2_PHASE_GATHER_SENT, PF2_PHASE_GA_CLAIM, num_lp, prefix_len, slice_key)) {
        return;
    }

    const uint32_t gslot_ga   = COMM_V5_DECODE_GSLOTS + pslot * 2u + 1u;
    const uint64_t gather_seq = mem.ctl->prefill_pending_seq[pslot];
    const uint32_t op_tag     = with_dsa ? 0x5Eu : 0x5Fu;
    const uint64_t ga_tag     = pf2_make_layout_tag(op_tag, prefix_len, slice_key, tok_bytes);
    if (!kimi_comm_v5::multi_cta_wait_peers(mem, gslot_ga, gather_seq, ga_tag, mem.active_rails, nullptr, 0u)) {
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
    pf2_finish_phase_idle(mem, pslot, gslot_ga, tid);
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

#if KIMI_DSA_GLOBAL_THRESHOLD_CHECK || KIMI_PREFILL_DSA_THRESH_CHECK
__global__ void dsa_check_positions_kernel(const unsigned* a, const unsigned* b, unsigned n, unsigned* count) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned mask = __ballot_sync(0xffffffffu, i < n && a[i] != b[i]);
    if ((threadIdx.x & 31u) == 0 && mask) atomicAdd(count, __popc(mask));
}

#endif
#if KIMI_PREFILL_DSA_THRESH_CHECK
void PrefillV7Workspace::report_threshold_check(const char* where) const {
    std::fprintf(stderr, "[prefill-dsa-thresh-check] r0 %s chunks=%llu words=%llu mismatch_words=%llu\n",
                 where, threshold_chunks, threshold_entries, threshold_bad);
}
void PrefillV7Workspace::finish_threshold_chunk(const CommV5DevMem* mem, unsigned long long previous_bad) {
    if ((!mem || mem->rank == 0) &&
        (++threshold_chunks == 1 || threshold_chunks % 64 == 0 || threshold_bad != previous_bad))
        report_threshold_check("prefill");
}
// Appended rows are write-only. Preserve the committed prefix and include all writable replicas.
enum class KvCheckPass { save, restore, compare };
struct KvCheckView {
    const uint32_t* pages{};
    unsigned rank{}, world{}, page_cap{};
    __nv_bfloat16 *mla{}, *dsa{};
    uint64_t mla_stride{}, dsa_stride{};
};

__global__ void check_appended_kv(KvCheckView view, unsigned start, unsigned* saved,
                                  KvCheckPass pass, unsigned* count) {
    const unsigned row = blockIdx.x, pos = start + row;
    unsigned page = pos / 256u;
    if (view.pages && (!sched_page_decode_local(view.pages[page], page, view.rank, view.world, true, &page) ||
                       page >= view.page_cap)) return;
    auto* mla = reinterpret_cast<unsigned*>(view.mla + page * view.mla_stride + (pos % 256u) * 576u);
    auto* dsa = view.dsa ? reinterpret_cast<unsigned*>(view.dsa + page * view.dsa_stride +
                                                        (pos % 256u) * KIMI_IDX_DIM) : nullptr;
    const unsigned words = dsa ? threshold_kv_words : 288u;
    if (pass == KvCheckPass::compare && !threadIdx.x) atomicAdd(count + 1, words);
    for (unsigned i = threadIdx.x; i < words; i += blockDim.x) {
        auto& dst = i < 288 ? mla[i] : dsa[i - 288];
        auto& ref = saved[size_t(row) * threshold_kv_words + i];
        if (pass == KvCheckPass::save) ref = dst;
        else if (pass == KvCheckPass::restore) {
            unsigned expected = dst;
            // Restore the old bytes, poisoning any byte that could hide a missed store.
            dst = ref ^ __vcmpeq4(ref, expected);
            ref = expected;
        } else if (dst != ref) atomicAdd(count, 1u);
    }
}

__global__ void save_and_poison(unsigned* live, unsigned* saved, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        unsigned value = live[i];
        saved[i] = value;
        live[i] = ~value;
    }
}
#endif
#if KIMI_DSA_GLOBAL_THRESHOLD_CHECK
void PrefillV7Workspace::report_dsa_check(const char* where) const {
    std::fprintf(stderr, "[dsa-threshold-check] r0 %s steps=%llu slabs=%llu entries=%llu mismatches=%llu\n",
                 where, dsa_check_steps, dsa_check_slabs, dsa_check_entries, dsa_check_bad);
}
#endif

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

// Fixed (non-arena) prefill_v7 scratch bytes used by the 1.50 GiB workspace budget
static size_t calc_v7_fixed_scratch_bytes(const PrefillV7Config& cfg, uint32_t mla_hgrp,
                                          size_t est_bounds_bytes, size_t est_moe_sign_bytes) {
    const size_t   est_mla_bytes =
        size_t(16u) * kimi_v7::MLA_V7_TILE_KEYS * kimi_v7::MLA_V7_NOPE_DIM * sizeof(__nv_bfloat16)
      + size_t(16u) * kimi_v7::MLA_V7_TILE_KEYS * kimi_v7::MLA_V7_V_DIM    * sizeof(__nv_bfloat16)
      + size_t(kimi_v7::MLA_V7_TILE_KEYS) * kimi_v7::MLA_V7_ROPE_DIM * sizeof(__nv_bfloat16)
      + size_t(mla_hgrp) * size_t(cfg.max_chunk_m) * kimi_v7::MLA_V7_V_DIM * sizeof(float)
      + 2ull * size_t(16u) * size_t(cfg.max_chunk_m) * sizeof(float);
    const size_t   su_max_words = (size_t(cfg.max_kv_len) + 31u) >> 5u;
    const size_t   su_max_blks  = std::max<size_t>(1u, (su_max_words + 1023u) / 1024u);
    const size_t   su_mask_u64  = std::max<size_t>(1310720ull, (size_t(cfg.max_kv_len) + 63u) >> 6u);
    const size_t   est_su_bytes = su_max_words * 4ull + 2ull * su_max_blks * 4ull + 4ull
                                + 2ull * size_t(cfg.max_kv_len) * 4ull + su_mask_u64 * 8ull;
    const size_t   shk2_w_stg = 3ull * size_t(KIMI_SHARED_FFN_TP6 / 128u) * (KIMI_HIDDEN / 128u) * 4096ull
                              + 24576ull * sizeof(__half);
    const size_t   shk2_bytes = 2ull * size_t(kimi_v7::SHK2_BATCH_TILES) * (KIMI_HIDDEN / 128u) * 4096ull * 4ull
                              + size_t(kimi_v7::SHK2_BATCH_TILES) * kimi_v7::SHK2_BM * KIMI_SHARED_FFN_TP6 * 4ull
                              + size_t(kimi_v7::SHK2_BATCH_TILES) * (KIMI_SHARED_FFN_TP6 / 128u) * 4096ull * 4ull
                              + shk2_w_stg;
    return kimi_v7::MoeV7Scratch::calc_total_bytes(false)
         + est_moe_sign_bytes
         + shk2_bytes
         + kimi_v7::KdaWyScratch::total_bytes()
#if KIMI_PREFILL_KDA_L2_CHECK && KIMI_PREFILL_SUPERCHUNK
         + kimi_v7::KdaWyCheck::bytes(cfg.capacity())  // super-chunk passes replay up to capacity() rows
#elif KIMI_PREFILL_KDA_L2_CHECK
         + kimi_v7::KdaWyCheck::bytes(cfg.max_chunk_m)
#endif
         + est_mla_bytes
         + est_bounds_bytes
         + est_su_bytes
         + calc_fb_head_scalar_bytes()
         + 3ull * size_t(cfg.max_chunk_m) * sizeof(uint32_t);
}

// Upper-bound arena bytes for a given DSA slab height (mirrors the lifetime-aliased layout in alloc)
static size_t est_v7_arena_for_slab(const PrefillV7Config& cfg, bool seq_parallel_bank,
                                    size_t M, size_t B_ROWS, uint32_t slab_m) {
    size_t o = 0u;
    auto res = [&](size_t b) { o = align256(o) + b; };
    for (uint32_t b = 0u; b <= KIMI_MAX_BANK; b++) res(B_ROWS * KIMI_HIDDEN * 2ull);
    if (cfg.need_dspark_taps) for (int ti = 0; ti < 5; ti++) res(M * KIMI_HIDDEN * 2ull);
#if KIMI_PREFILL_DSA_THRESH_CHECK
    res(threshold_check_bytes(M));
#endif
    res(M * 4ull);
    res(M * KIMI_HIDDEN * 2ull);
    res(M * KIMI_HIDDEN);
    res(M * (KIMI_HIDDEN / 32u));
    res(M * KIMI_HIDDEN * 2ull);
    if (seq_parallel_bank) {
        res(B_ROWS * KIMI_HIDDEN * 2ull);
        res(B_ROWS * KIMI_HIDDEN);
        res(B_ROWS * (KIMI_HIDDEN / 32u));
    }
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
}

#if KIMI_PREFILL_SUPERCHUNK
// Extra TP6 resident bytes above the ordinary 4096-row workspace.
size_t superchunk_reservation(bool taps) {
    PrefillV7Config cfg{};
    cfg.need_dspark_taps = taps;
    const auto arena = [&](size_t rows) {
        return est_v7_arena_for_slab(cfg, true, rows, (rows + 5u) / 6u + 1u, cfg.dsa_slab_m);
    };
    constexpr size_t small = kimi_v7::MOE_V7_MAX_M, large = kimi_v7::MOE_V7_SUPER_M;
    constexpr size_t mla_row = (4u * kimi_v7::MLA_V7_V_DIM + 2u * kimi_v7::MLA_V7_HEADS) * sizeof(float);
    const size_t host_maps = (large * 3u + COMM_V5_MAX_RANKS * SH_BULK_LP_STRIDE_CAP) * sizeof(uint32_t);
    return arena(large) - arena(small) + kimi_v7::MoeV7Scratch::super_bytes() + host_maps
         + (large - small) * (mla_row + 3u * sizeof(uint32_t)
#if KIMI_VISION
                              + sizeof(int32_t)
#endif
                              );
}
#endif

// One budget-shrink step for alloc(): returns false when nothing is left to shrink
static bool shrink_v7_budget_step(PrefillV7Config& cfg, uint32_t& req_sh_mla, uint32_t& req_sh_dsa) {
    if (req_sh_mla > 262144u) {
        req_sh_mla = 262144u;
    } else if (req_sh_mla > 163840u) {
        req_sh_mla = 163840u;
    } else if (req_sh_mla > 131072u) {
        req_sh_mla = 131072u;
    } else if (req_sh_mla > 81920u) {
        req_sh_mla = 81920u;
    } else if (req_sh_mla > 65536u) {
        req_sh_mla = 65536u;
    } else if (cfg.dsa_wave_pages > 20u) {
        cfg.dsa_wave_pages = std::max<uint32_t>(20u, cfg.dsa_wave_pages / 2u);
    } else if (cfg.dsa_slab_m > 64u) {
        cfg.dsa_slab_m = std::max<uint32_t>(64u, ((cfg.dsa_slab_m / 2u) / 64u) * 64u);
    } else if (req_sh_dsa > 65536u) {
        req_sh_dsa = 65536u;
    } else if (req_sh_mla > 0u || req_sh_dsa > 0u) {
        if (req_sh_mla > 4096u || req_sh_dsa > 4096u) {
            if (req_sh_mla > 4096u) req_sh_mla = std::max<uint32_t>(4096u, (req_sh_mla / 2u) & ~255u);
            if (req_sh_dsa > 4096u) req_sh_dsa = std::max<uint32_t>(4096u, (req_sh_dsa / 2u) & ~255u);
        } else {
            req_sh_mla = 0u;
            req_sh_dsa = 0u;
        }
    } else {
        return false;
    }
    return true;
}

static uint32_t prefill_sp_ranks(const PrefillV7Config& cfg) {
    return cfg.rdma_enabled && cfg.world_size >= 2u && cfg.world_size <= COMM_V5_MAX_RANKS ? cfg.world_size : 1u;
}

static uint32_t prefill_bank_rows(uint32_t rows, uint32_t ranks) {
    // Two-half ping-pong ownership can require one extra row.
    return ranks > 1u ? (rows + ranks - 1u) / ranks + 1u : rows;
}

static uint32_t mla_head_group(const PrefillV7Config& cfg) { return cfg.max_chunk_m <= 1536u ? 8u : 4u; }

static size_t prefill_bound_bytes(const PrefillV7Config& cfg) {
    return size_t((cfg.max_kv_len + kimi_v7::DSA_V7_PAGE_TOKENS - 1u) / kimi_v7::DSA_V7_PAGE_TOKENS)
         * sizeof(kimi_v7::DsaPageBoundsV7);
}

static constexpr size_t moe_sign_bytes = size_t(KIMI_NUM_LAYERS) * sizeof(kimi_v7::MoeV7SignMeta);

kimi_v7::PrefillWorkspaceGeometry plan_prefill_workspace(PrefillV7Config cfg) {
    if (!cfg.max_chunk_m || cfg.max_chunk_m > kimi_v7::MOE_V7_MAX_M || !cfg.max_kv_len) return {};
    if (cfg.dsa_slab_m == 0u) cfg.dsa_slab_m = 1024u;
    if (cfg.dsa_slab_m > cfg.max_chunk_m) cfg.dsa_slab_m = cfg.max_chunk_m;
    cfg.dsa_slab_m = ((cfg.dsa_slab_m + 63u) / 64u) * 64u;
    if (cfg.dsa_wave_pages == 0u) cfg.dsa_wave_pages = 32u;
    if (cfg.dsa_wave_pages < 20u) cfg.dsa_wave_pages = 20u;

    // Auto-cap dsa_wave_pages / dsa_slab_m so total workspace stays strictly <= 1.50 GiB
    // even at M=4096, kv_len=65536+, need_dspark_taps=true!
    const bool want_s1_ov = cfg.sharded_kv_bulk_tmp && cfg.rdma_enabled;
    uint32_t req_sh_mla = cfg.sharded_kv_bulk_tmp ? std::min(cfg.max_kv_len, SH_TMP_MLA_CAP) : 0u;
    uint32_t req_sh_dsa = cfg.sharded_kv_bulk_tmp
        ? std::min<uint32_t>(cfg.max_kv_len, 81920u)
        : 0u;
    auto calc_sh_tmp_bytes = [](uint32_t mla_cap, uint32_t dsa_cap) -> size_t {
        if (mla_cap == 0u && dsa_cap == 0u) return 0ull;
        return size_t(mla_cap) * 576ull * sizeof(__nv_bfloat16)
             + size_t(dsa_cap) * KIMI_IDX_DIM * sizeof(__nv_bfloat16)
             + (size_t(COMM_V5_MAX_RANKS) * SH_BULK_LP_STRIDE_CAP + COMM_V5_MAX_RANKS) * sizeof(uint32_t);
    };
    const size_t base_fixed_scratch = calc_v7_fixed_scratch_bytes(cfg, mla_head_group(cfg),
                                                                  prefill_bound_bytes(cfg), moe_sign_bytes);
    constexpr size_t BUDGET_CAP_BYTES = 1536ull * 1024ull * 1024ull;  // 1.50 GiB default ceiling
    const size_t init_s1_alt_bytes = want_s1_ov ? (size_t(cfg.dsa_slab_m) * KIMI_IDX_KEEP * sizeof(float)) : 0ull;
    const size_t budget_cap = BUDGET_CAP_BYTES
#if KIMI_PREFILL_DSA_THRESH_CHECK
        + threshold_check_bytes(cfg.max_chunk_m)
#endif
#if KIMI_PREFILL_DOWN_TWO_PASS && KIMI_PREFILL_DOWN_TWO_PASS_CHECK
        + kimi_v7::MoeV7Scratch::down_check_bytes  // diagnostic storage is admitted separately at startup
#endif
        + init_s1_alt_bytes
        + ((req_sh_mla > 262144u) ? (size_t(req_sh_mla - 262144u) * 576ull * sizeof(__nv_bfloat16)) : 0ull)
        + ((req_sh_dsa > 81920u)  ? (size_t(req_sh_dsa - 81920u)  * KIMI_IDX_DIM * sizeof(__nv_bfloat16)) : 0ull);

    const uint32_t ranks = prefill_sp_ranks(cfg);
    const auto bank_rows = prefill_bank_rows(cfg.max_chunk_m, ranks);
    auto est_total_bytes = [&]() -> size_t {
        return est_v7_arena_for_slab(cfg, ranks > 1, cfg.max_chunk_m, bank_rows, cfg.dsa_slab_m)
             + base_fixed_scratch
             + calc_sh_tmp_bytes(req_sh_mla, req_sh_dsa)
             + calc_dsa_tc_bytes(cfg.dsa_slab_m, cfg.max_kv_len, cfg.dsa_wave_pages)
             + ((want_s1_ov && req_sh_mla > 0u && req_sh_dsa > 0u)
                    ? (size_t(cfg.dsa_slab_m) * KIMI_IDX_KEEP * sizeof(float))
                    : 0ull)
#if KIMI_VISION
               + size_t(PrefillV7Workspace::vision_rows_cap(cfg)) * sizeof(int32_t)
#endif
               ;
    };

    while (est_total_bytes() > budget_cap) {
        if (!shrink_v7_budget_step(cfg, req_sh_mla, req_sh_dsa)) break;
    }
    if (est_total_bytes() > budget_cap) {
        std::fprintf(stderr, "[prefill_v7] Workspace estimate %.1f MiB exceeds strict %.1f MiB ceiling "
                     "(M=%u, kv=%u, sp=%d, taps=%d, sh_mla=%u, sh_dsa=%u); refusing allocation\n",
                     double(est_total_bytes()) / (1024.0 * 1024.0),
                     double(budget_cap) / (1024.0 * 1024.0),
                     cfg.max_chunk_m, cfg.max_kv_len, int(ranks > 1),
                     int(cfg.need_dspark_taps), req_sh_mla, req_sh_dsa);
        return {};
    }
    return {req_sh_mla, req_sh_dsa, cfg.dsa_slab_m, cfg.dsa_wave_pages, cfg.max_chunk_m, cfg.max_kv_len};
}

bool PrefillV7Workspace::alloc(const PrefillV7Config& c) {
    free();
    const auto plan = plan_prefill_workspace(c);
    if (!plan.chunk_rows) return false;
    cfg = c;
    cfg.dsa_slab_m = plan.slab_rows;
    cfg.dsa_wave_pages = plan.wave_pages;
    const auto sp_ranks = prefill_sp_ranks(cfg);
    seq_parallel_bank = sp_ranks > 1;
    bank_rows_cap = prefill_bank_rows(cfg.max_chunk_m, sp_ranks);
#if KIMI_PREFILL_SUPERCHUNK
    if (cfg.superchunk && cfg.max_chunk_m != kimi_v7::MOE_V7_MAX_M) return false;
    arena_rows = cfg.capacity();
    const uint32_t capacity_bank = prefill_bank_rows(arena_rows, sp_ranks);
    if (!layout_arena(arena_rows, capacity_bank, true)) return false;
#else
    if (!layout_arena(cfg.max_chunk_m, bank_rows_cap, true)) return false;
#endif

    // 2. Allocate kernel scratches (bounded & L2-friendly!)
    dsa_bounds_bytes = prefill_bound_bytes(cfg);

    if (!alloc_scratches(mla_head_group(cfg), moe_sign_bytes, cfg.sharded_kv_bulk_tmp && cfg.rdma_enabled,
                         plan.mla_tokens, plan.dsa_tokens)) return false;

#if KIMI_PREFILL_SUPERCHUNK
    if (cfg.superchunk && !select_arena_rows(cfg.max_chunk_m)) return false;
#endif
    initialized = true;
    return true;
}

#if KIMI_PREFILL_SUPERCHUNK
// Bind an ordinary chunk to the original arena offsets. Several overlap decisions
// depend on relative staging offsets. Only the views move between synchronized passes.
bool PrefillV7Workspace::select_arena_rows(uint32_t rows) {
    const uint32_t want = std::max(rows, cfg.max_chunk_m);
    if (!dev_arena || want > cfg.capacity()) return false;
    if (want == arena_rows) return true;
    const uint32_t banks = seq_parallel_bank ? (want + cfg.world_size - 1u) / cfg.world_size + 1u : want;
    if (!layout_arena(want, banks, false)) return false;
    mla_sc.max_m = want;
    mla_sc.acc_cap_elems = mla_sc.max_hgrp * want * kimi_v7::MLA_V7_V_DIM;
    mla_sc.ml_cap_elems = mla_sc.exp_hgrp_cap * want;
    bank_rows_cap = banks;
    arena_rows = want;
    return true;
}
#endif

bool PrefillV7Workspace::layout_arena(size_t M, size_t B_ROWS, bool allocate) {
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
#if KIMI_PREFILL_DSA_THRESH_CHECK
    const size_t off_threshold_ref = reserve(threshold_check_bytes(M));
#endif
    size_t off_dtoks     = reserve(M * sizeof(uint32_t));
    size_t off_norm_bf16 = reserve(M * KIMI_HIDDEN * sizeof(__nv_bfloat16));
    size_t off_norm_fp8  = reserve(M * KIMI_HIDDEN);
    size_t off_norm_sc   = reserve(M * (KIMI_HIDDEN / 32u));
    size_t off_proj_out  = reserve(M * KIMI_HIDDEN * sizeof(__nv_bfloat16));
    size_t off_sp_bf16   = 0u;
    size_t off_sp_fp8    = 0u;
    size_t off_sp_sc     = 0u;
    if (seq_parallel_bank) {
        off_sp_bf16 = reserve(B_ROWS * KIMI_HIDDEN * sizeof(__nv_bfloat16));
        off_sp_fp8  = reserve(B_ROWS * KIMI_HIDDEN);
        off_sp_sc   = reserve(B_ROWS * (KIMI_HIDDEN / 32u));
    }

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

    const size_t attn_dense_end = align256(std::max(std::max(u_kda, u_mla), std::max(u_ar, u_dense)));
    const size_t required = align256(union_end) + 4096ull;
    if (allocate) {
        arena_bytes = required;
        if (cudaMalloc(&dev_arena, arena_bytes) != cudaSuccess) {
            free();
            return false;
        }
    } else if (required > arena_bytes) {
        return false;
    }

    uint8_t* base = static_cast<uint8_t*>(dev_arena);
    auto ptr_at = [&](size_t o) -> void* { return base + o; };

#if KIMI_PREFILL_SKIP_PLACEHOLDER_ROWS_CHECK
    // The aligned arena tail is outside all live activation and weight-staging ranges.
    static_assert(sizeof(RouterCheck) <= 4096);
    router_check = static_cast<RouterCheck*>(ptr_at(align256(union_end)));
#endif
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
    if (seq_parallel_bank) {
        sp_bf16_buf = static_cast<__nv_bfloat16*>(ptr_at(off_sp_bf16));
        sp_fp8_buf  = static_cast<uint8_t*>(ptr_at(off_sp_fp8));
        sp_sc_buf   = static_cast<uint8_t*>(ptr_at(off_sp_sc));
    }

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
#if KIMI_PREFILL_DSA_THRESH_CHECK
    threshold_ref = static_cast<uint32_t*>(ptr_at(off_threshold_ref));
#endif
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

    return true;
}

// Kernel scratches, pinned/event handles, optional caches and sharded-KV temp buffers for alloc()
bool PrefillV7Workspace::alloc_scratches(uint32_t mla_hgrp, size_t est_moe_sign_bytes, bool want_s1_ov,
                                         uint32_t req_sh_mla, uint32_t req_sh_dsa) {
#if KIMI_PREFILL_SUPERCHUNK
    const uint32_t capacity = cfg.capacity();
#else
    const uint32_t capacity = cfg.max_chunk_m;
#endif
    if (!moe_sc.alloc(false) ||
#if KIMI_PREFILL_SUPERCHUNK
        (cfg.superchunk && !moe_sc.reserve_super()) ||
#endif
        !shk2_sc.alloc() ||
        !kda_sc.alloc() ||
#if KIMI_PREFILL_KDA_L2_CHECK
        !kda_check.alloc(capacity, cfg.check_rank) ||
#endif
        !kimi_v7::alloc_flash_mla_v7_scratch(mla_sc, capacity, mla_hgrp) ||
        !dsa_sc.alloc(cfg.dsa_slab_m, cfg.max_kv_len, cfg.dsa_wave_pages) ||
        cudaMalloc(&d_dsa_bounds, dsa_bounds_bytes) != cudaSuccess ||
        !su_sc.alloc(cfg.max_kv_len, 1310720ull) ||
        cudaMalloc(&d_fb_amax_val, sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_fb_amax_id,  sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc(&d_fb_out_tok,  sizeof(uint32_t)) != cudaSuccess ||
        cudaMallocHost(&h_fb_out_tok, sizeof(uint32_t)) != cudaSuccess ||
        cudaMallocHost(&h_act_cnts_pinned, dsa_host_count_words * sizeof(uint32_t)) != cudaSuccess ||
        cudaEventCreateWithFlags(&ev_dr_done, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&ev_pp_a,    cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&ev_pp_b,    cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&ev_pp_c,    cudaEventDisableTiming) != cudaSuccess ||
        cudaMalloc(&d_sh_pf_sr,  size_t(capacity) * sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc(&d_sh_pf_pg,  size_t(capacity) * sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc(&d_sh_pf_off, size_t(capacity) * sizeof(uint32_t)) != cudaSuccess
#if KIMI_VISION
        || cudaMalloc(&d_vision_dst_rows, size_t(capacity) * sizeof(int32_t)) != cudaSuccess
#endif
        ) {
        free();
        return false;
    }

#if KIMI_PREFILL_KDA_L2
    if (seq_parallel_bank) {
        for (auto& pair : kda_h1_time) {
            for (auto& event : pair) {
                if (cudaEventCreate(&event) != cudaSuccess) { free(); return false; }
            }
        }
    }
#endif

    // Required, not optional: whether a pass may merge (one-pass C=1 prefill) depends on it, and every rank must
    // decide that alike, so a rank without it fails the workspace (an agreed failure) instead of planning alone.
    if (cudaMalloc(&moe_sign_trace, size_t(KIMI_NUM_LAYERS) * 4u * sizeof(uint32_t)) != cudaSuccess) {
        moe_sign_trace = nullptr;
        free();
        return false;
    }
    if (cudaMalloc(&moe_sign_cache, est_moe_sign_bytes) == cudaSuccess) {
        moe_sign_cache_bytes = est_moe_sign_bytes;
    } else {
        (void)cudaGetLastError();
        moe_sign_cache       = nullptr;
        moe_sign_cache_bytes = 0u;
    }

    if (want_s1_ov && req_sh_mla > 0u && req_sh_dsa > 0u) {
        const size_t alt_bytes = size_t(cfg.dsa_slab_m) * KIMI_IDX_KEEP * sizeof(float);
        cudaError_t ce = cudaMalloc(&dsa_topk_scores_alt, alt_bytes);
        if (ce == cudaSuccess) {
            dsa_topk_scores_alt_bytes = alt_bytes;
        } else {
            (void)cudaGetLastError();
            dsa_topk_scores_alt       = nullptr;
            dsa_topk_scores_alt_bytes = 0u;
            std::fprintf(stderr,
                         "[prefill_v7] WARNING: optional dsa_topk_scores_alt alloc (%.2f MiB) failed (%s); degrading Stage-1 overlap gracefully\n",
                         double(alt_bytes) / (1024.0 * 1024.0), cudaGetErrorString(ce));
        }
    }

    if (req_sh_mla > 0u && req_sh_dsa > 0u) {
        if (cudaMalloc(&sh_tmp_mla,          size_t(req_sh_mla) * 576ull * sizeof(__nv_bfloat16)) != cudaSuccess ||
            cudaMalloc(&sh_tmp_dsa,          size_t(req_sh_dsa) * KIMI_IDX_DIM * sizeof(__nv_bfloat16)) != cudaSuccess ||
            cudaMalloc(&d_sh_bulk_rank_lps,  size_t(COMM_V5_MAX_RANKS) * SH_BULK_LP_STRIDE_CAP * sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc(&d_sh_bulk_rank_cnts, size_t(COMM_V5_MAX_RANKS) * sizeof(uint32_t)) != cudaSuccess) {
            free();
            return false;
        }
        sh_tmp_cap     = req_sh_mla;
        sh_tmp_dsa_cap = req_sh_dsa;
    }
    return true;
}

#if KIMI_PREFILL_SKIP_PLACEHOLDER_ROWS_CHECK
bool PrefillV7Workspace::report_router_check(uint32_t rank, bool release) {
    if (!release) ++router_chunks;
    if (rank != 0u || !router_check) return true;
    unsigned long long bad = 0;
    if (!release) {
        float digits[2]{};
        if (cudaMemcpy(digits, router_check->mesh_digits, sizeof(digits), cudaMemcpyDeviceToHost) != cudaSuccess) return false;
        bad = static_cast<unsigned long long>(digits[0]) + (static_cast<unsigned long long>(digits[1]) << 16);
        router_bad_words += bad;
    }
    if (release || router_chunks == 1 || router_chunks % 64 == 0 || bad != 0) {
        std::fprintf(stderr, "[router-rows-check] %s chunks=%llu gathers=%llu mismatched_words=%llu\n",
                     release ? "release" : "prefill", router_chunks, router_gathers, router_bad_words);
    }
    return true;
}

// The chunk retirement reduce sums each 16-bit digit exactly in FP32 across all six ranks.
__global__ void router_check_digits(PrefillV7Workspace::RouterCheck* check) {
    unsigned i = threadIdx.x;
    check->mesh_digits[i] = float((check->local_bad >> (16u * i)) & 0xffffu);
}

__global__ void compare_router_words(const uint32_t* ref, const uint32_t* got,
                                     uint32_t words, uint32_t* bad) {
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < words; i += gridDim.x * blockDim.x) {
        if (ref[i] != got[i]) atomicAdd(bad, 1u);
    }
}
#endif

void PrefillV7Workspace::free() {
#if KIMI_PREFILL_SKIP_PLACEHOLDER_ROWS_CHECK
    router_check = nullptr;
    router_gathers = 0;
    router_bad_words = 0;
    router_chunks = 0;
#endif
#if KIMI_PREFILL_DSA_THRESH_CHECK
    threshold_ref = nullptr;
    threshold_chunks = threshold_entries = threshold_bad = 0;
#endif
    if (dev_arena) { cudaFree(dev_arena); dev_arena = nullptr; }
    arena_bytes = 0u;
    bank_rows_cap = 0u;
    seq_parallel_bank = false;
    for (uint32_t b = 0u; b <= KIMI_MAX_BANK; b++) bank[b] = nullptr;
    for (int ti = 0; ti < 5; ti++) taps[ti] = nullptr;
    sp_bf16_buf = nullptr;
    sp_fp8_buf  = nullptr;
    sp_sc_buf   = nullptr;
    moe_sc.free();
    if (moe_sign_cache) { cudaFree(moe_sign_cache); moe_sign_cache = nullptr; }
    if (moe_sign_trace) { cudaFree(moe_sign_trace); moe_sign_trace = nullptr; }
    moe_sign_cache_bytes = 0u;
    std::memset(moe_sign_cache_blobs, 0, sizeof(moe_sign_cache_blobs));
    std::memset(moe_sign_cache_mask,  0, sizeof(moe_sign_cache_mask));
    shk2_sc.free();
    kda_sc.free();
#if KIMI_PREFILL_KDA_L2
    for (auto& pair : kda_h1_time)
        for (auto& event : pair)
            if (event) { cudaEventDestroy(event); event = nullptr; }
#endif
#if KIMI_PREFILL_KDA_L2_CHECK
    kda_check.free();
#endif
    kimi_v7::free_flash_mla_v7_scratch(mla_sc);
    dsa_sc.free();
    if (d_dsa_bounds)        { cudaFree(d_dsa_bounds);        d_dsa_bounds        = nullptr; }
    dsa_bounds_bytes = 0u;
    if (dsa_topk_scores_alt) { cudaFree(dsa_topk_scores_alt); dsa_topk_scores_alt = nullptr; }
    dsa_topk_scores_alt_bytes = 0u;
    su_sc.free();
    if (d_fb_amax_val) { cudaFree(d_fb_amax_val); d_fb_amax_val = nullptr; }
    if (d_fb_amax_id)  { cudaFree(d_fb_amax_id);  d_fb_amax_id  = nullptr; }
    if (d_fb_out_tok)      { cudaFree(d_fb_out_tok);          d_fb_out_tok      = nullptr; }
    if (h_fb_out_tok)      { cudaFreeHost(h_fb_out_tok);      h_fb_out_tok      = nullptr; }
    if (h_act_cnts_pinned) { cudaFreeHost(h_act_cnts_pinned); h_act_cnts_pinned = nullptr; }
    if (ev_dr_done)    { cudaEventDestroy(ev_dr_done); ev_dr_done = nullptr; }
    if (ev_pp_a)       { cudaEventDestroy(ev_pp_a);    ev_pp_a    = nullptr; }
    if (ev_pp_b)       { cudaEventDestroy(ev_pp_b);    ev_pp_b    = nullptr; }
    if (ev_pp_c)       { cudaEventDestroy(ev_pp_c);    ev_pp_c    = nullptr; }
    if (d_sh_pf_sr)    { cudaFree(d_sh_pf_sr);  d_sh_pf_sr  = nullptr; }
    if (d_sh_pf_pg)    { cudaFree(d_sh_pf_pg);  d_sh_pf_pg  = nullptr; }
    if (d_sh_pf_off)   { cudaFree(d_sh_pf_off); d_sh_pf_off = nullptr; }
#if KIMI_VISION
    if (d_vision_dst_rows) { cudaFree(d_vision_dst_rows); d_vision_dst_rows = nullptr; }
#endif
    if (sh_tmp_mla)          { cudaFree(sh_tmp_mla);          sh_tmp_mla          = nullptr; }
    if (sh_tmp_dsa)          { cudaFree(sh_tmp_dsa);          sh_tmp_dsa          = nullptr; }
    if (d_sh_bulk_rank_lps)  { cudaFree(d_sh_bulk_rank_lps);  d_sh_bulk_rank_lps  = nullptr; }
    if (d_sh_bulk_rank_cnts) { cudaFree(d_sh_bulk_rank_cnts); d_sh_bulk_rank_cnts = nullptr; }
    sh_tmp_cap     = 0u;
    sh_tmp_dsa_cap = 0u;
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
    const size_t sh_tmp_bytes = (sh_tmp_cap > 0u && sh_tmp_dsa_cap > 0u)
        ? (size_t(sh_tmp_cap) * 576ull * sizeof(__nv_bfloat16)
         + size_t(sh_tmp_dsa_cap) * KIMI_IDX_DIM * sizeof(__nv_bfloat16)
         + (size_t(COMM_V5_MAX_RANKS) * SH_BULK_LP_STRIDE_CAP + COMM_V5_MAX_RANKS) * sizeof(uint32_t))
        : 0ull;
    return arena_bytes
         + moe_sc.total_bytes
         + moe_sign_cache_bytes
         + shk2_sc.total_bytes
         + kimi_v7::KdaWyScratch::total_bytes()
#if KIMI_PREFILL_KDA_L2_CHECK && KIMI_PREFILL_SUPERCHUNK
         + kimi_v7::KdaWyCheck::bytes(cfg.capacity())  // super-chunk passes replay up to capacity() rows
#elif KIMI_PREFILL_KDA_L2_CHECK
         + kimi_v7::KdaWyCheck::bytes(cfg.max_chunk_m)
#endif
         + mla_sc.total_bytes
         + dsa_bytes
         + dsa_bounds_bytes
         + dsa_topk_scores_alt_bytes
         + su_sc.total_bytes
         + sh_tmp_bytes
#if KIMI_VISION
         + size_t(vision_rows_cap()) * sizeof(int32_t)
#endif
         + calc_fb_head_scalar_bytes();
}

namespace {

static_assert(COMM_V5_PREFILL_SLOTS >= 2u && COMM_V5_PREFILL_SLOTS <= 31u &&
              ((COMM_V5_PREFILL_SLOTS & (COMM_V5_PREFILL_SLOTS - 1u)) == 0u),
              "COMM_V5_PREFILL_SLOTS must be a power of 2 in [2, 31]");
constexpr uint32_t PF_SLOT_MASK = COMM_V5_PREFILL_SLOTS - 1u;
constexpr uint32_t PF_W_MAX     = COMM_V5_PREFILL_SLOTS - 1u;  // always keeps >= 1 clean slot!
constexpr size_t ABS_ROW_BYTES = 16ull * 512ull * sizeof(__nv_bfloat16);
static_assert(offsetof(kimi_v7::DsaScorePosV7, score) == 0u &&
              offsetof(kimi_v7::DsaScorePosV7, pos) == 4u &&
              sizeof(kimi_v7::DsaScorePosV7) == 8u,
              "DsaScorePosV7 must match the 8-byte {float score, uint32_t pos} DSA owner-scatter wire ABI");

static_assert(COMM_V5_MAX_RANKS == KIMI_TP_RANKS, "replica shard tables are indexed by TP rank");
static_assert(sizeof(kimi::RouterCand) == sizeof(CommV5RouterCand) &&
              offsetof(kimi::RouterCand, sig) == offsetof(CommV5RouterCand, sig) &&
              offsetof(kimi::RouterCand, id) == offsetof(CommV5RouterCand, id),
              "router candidates are reinterpreted as the comm_v5 wire record");

// Test 17 shares a device between all TP ranks. Its simulated receivers need every
// producer in the send window to make progress before they start polling.
#ifndef KIMI_PREFILL_SIM_SENDS_READY
#define KIMI_PREFILL_SIM_SENDS_READY(stream) ((void)0)
#endif

#if KIMI_VISION
__global__ __launch_bounds__(256)
void vision_overwrite_rows_bf16_kernel(
    const __nv_bfloat16* __restrict__ src_embeds,
    __nv_bfloat16* __restrict__ dst_bank0,
    const int32_t* __restrict__ dst_bank_rows,
    uint32_t count,
    uint32_t cols)
{
    const uint32_t idx = blockIdx.x;
    if (idx >= count) return;
    const int32_t dst_row = dst_bank_rows[idx];
    if (dst_row < 0) return;
    const __nv_bfloat16* src = src_embeds + uint64_t(idx) * cols;
    __nv_bfloat16*       dst = dst_bank0 + uint64_t(dst_row) * cols;
    if (((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 15u) == 0u &&
        (cols & 7u) == 0u) {
        const uint4* s4 = reinterpret_cast<const uint4*>(src);
        uint4*       d4 = reinterpret_cast<uint4*>(dst);
        const uint32_t n4 = cols >> 3u;
        for (uint32_t i = threadIdx.x; i < n4; i += blockDim.x) {
            d4[i] = s4[i];
        }
    } else {
        for (uint32_t i = threadIdx.x; i < cols; i += blockDim.x) {
            dst[i] = src[i];
        }
    }
}
#endif

struct PrefillCollectives {
    PrefillV7Workspace& ws;
    const PrefillV7RunArgs& args;
    uint32_t sp_ranks{};
    bool dsa_owner_merge = false;  // rank-uniform: Stage-1 DSA merge on query-row owners
    CommV5ColSliceDesc col_desc{};
    uint32_t my_up_cols{};
    uint32_t pf_slot_cur  = 0u;
    uint32_t sc_live_mask = 0u;  // COMM_V5_PREFILL_SLOTS-bit mask of phase-0 slots possibly still read by lagging peers (popcount <= PF_W_MAX)
    uint32_t ga_live_mask = 0u;  // COMM_V5_PREFILL_SLOTS-bit mask of phase-1 slots possibly still read by lagging peers (popcount <= PF_W_MAX)

    // Only the single-device replay shares GPU execution resources between peers.
#if KIMI_PREFILL_DSA_THRESH
    void (*sim_send_barrier)(cudaStream_t, const char*) = nullptr;
#endif
    void sends_ready(cudaStream_t stream, const char* operation) {
#if KIMI_PREFILL_DSA_THRESH
        if (sim_send_barrier) sim_send_barrier(stream, operation);
#else
        (void)stream;
        (void)operation;
#endif
    }

    uint32_t max_owner_chunk_rows(uint32_t row_bytes, uint32_t soft_cap) {
        uint32_t peer_b = args.comm_mem->prefill_peer_bytes;
        uint32_t o_cap  = std::max<uint32_t>(1u, peer_b / std::max<uint32_t>(1u, row_bytes));
        uint32_t c      = std::min<uint32_t>(soft_cap, o_cap * args.comm_mem->ranks);
        while (c > 1u && uint64_t(kimi_comm_v5_owner_row_count(0u, c, args.comm_mem->ranks)) * row_bytes > peer_b) {
            c--;
        }
        return c;
    }

    uint32_t max_full_chunk_rows(uint32_t max_peer_row_bytes, uint32_t soft_cap) {
        uint32_t peer_b = args.comm_mem->prefill_peer_bytes;
        return std::max<uint32_t>(1u, std::min<uint32_t>(soft_cap, peer_b / std::max<uint32_t>(1u, max_peer_row_bytes)));
    }

    uint32_t mask_of_slots(const uint32_t* arr, uint32_t cnt) {
        uint32_t m = 0u;
        for (uint32_t j = 0u; j < cnt; j++) m |= (1u << arr[j]);
        return m;
    }

    uint32_t collect_clean_slots(uint32_t forbid_mask, uint32_t want, uint32_t* out_slots) {
        return collect_prefill_slots(pf_slot_cur, forbid_mask, want, out_slots);
    }

    // Full 6-rank scatter barrier using a guaranteed-clean phase-0 slot (popcount(sc_live_mask) <= PF_W_MAX).
    // Once all 6 peers complete owner_reduce_only(sb), all prior phase-0 and phase-1 reads are retired.
    void fire_pf_barrier(cudaStream_t cst) {
        uint32_t sb = 0u;
        (void)collect_clean_slots(sc_live_mask, 1u, &sb);
        kimi_comm_v5_prefill_scatter_send_f32(args.comm_mem, ws.d_fb_amax_val, 1u, 1u, sb, cst);
        sends_ready(cst, "slot retirement");
        KIMI_PREFILL_SIM_SENDS_READY(cst);
        kimi_comm_v5_prefill_owner_reduce_only_f32(
            args.comm_mem, (args.comm_mem->rank == 0u) ? ws.d_fb_amax_val : nullptr, 1u, 1u, sb, cst);
        sc_live_mask = (1u << sb);
        ga_live_mask = 0u;
        pf_slot_cur  = (sb + 1u) & PF_SLOT_MASK;
    }

#if KIMI_VISION
    // Broadcast [count, KIMI_HIDDEN] BF16 vision embeddings from rank 0 and overwrite owned rows in `bank0`
    // according to `d_dst_bank_rows[0..count-1]` (skipping entries < 0). Runs in peer-slot-sized waves.
    bool bcast_vision_inject_rows(const __nv_bfloat16* src_embeds_r0, __nv_bfloat16* bank0,
                                  const int32_t* d_dst_bank_rows, uint32_t count, cudaStream_t cst) {
        if (count == 0u) return true;
        const uint32_t wave_cap = max_full_chunk_rows(KIMI_HIDDEN * 2u, count);
        for (uint32_t off = 0u; off < count; off += wave_cap) {
            const uint32_t n = std::min<uint32_t>(wave_cap, count - off);
            uint32_t sl = 0u;
            if (collect_clean_slots(ga_live_mask, 1u, &sl) < 1u) {
                fire_pf_barrier(cst);
                (void)collect_clean_slots(ga_live_mask, 1u, &sl);
            }
            const __nv_bfloat16* wave_src = (args.comm_mem->rank == 0u && src_embeds_r0 != nullptr)
                ? (src_embeds_r0 + uint64_t(off) * KIMI_HIDDEN)
                : nullptr;
            kimi_comm_v5_prefill_bcast_bf16_rows_send(args.comm_mem, wave_src, n, KIMI_HIDDEN, 0u, sl, cst);
            KIMI_PREFILL_SIM_SENDS_READY(cst);
            kimi_comm_v5_prefill_bcast_bf16_rows_wait(args.comm_mem, bank0, d_dst_bank_rows + off,
                                                      n, KIMI_HIDDEN, 0u, sl, cst);
            ga_live_mask |= (1u << sl);
            pf_slot_cur   = (sl + 1u) & PF_SLOT_MASK;
        }
        return true;
    }
#endif

    // Sliding-window pipelined prefill AllReduce (BF16), W_win <= PF_W_MAX guarantees >= 1 clean slot always
    void comm_pf_ar_bf16(const __nv_bfloat16* in_p, __nv_bfloat16* out_p,
                         uint32_t rows, uint32_t cols, cudaStream_t cst) {
        const uint32_t cs       = max_owner_chunk_rows(cols * 2u, 2304u);
        constexpr uint32_t W_MAX = PF_W_MAX;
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
            sends_ready(cst, "BF16 scatter");
            for (uint32_t j = 0u; j < w; j++) {
                kimi_comm_v5_prefill_owner_reduce_send_bf16(
                    args.comm_mem, nullptr, chunk_rc(base + j), cols, sl_arr[j], cst);
            }
            sends_ready(cst, "BF16 owner reduction");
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
        pf_slot_cur  = (sl_arr[(n_chunks <= w0) ? (n_chunks - 1u) : ((n_chunks - 1u) % w0)] + 1u) & PF_SLOT_MASK;
    }

    // Sliding-window pipelined prefill AllReduce (FP32)
    void comm_pf_ar_f32(const float* in_p, float* out_p,
                        uint32_t rows, uint32_t cols, cudaStream_t cst) {
        const uint32_t cs        = max_owner_chunk_rows(cols * 4u, 768u);
        constexpr uint32_t W_MAX = PF_W_MAX;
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
        pf_slot_cur  = (sl_arr[(n_chunks <= w0) ? (n_chunks - 1u) : ((n_chunks - 1u) % w0)] + 1u) & PF_SLOT_MASK;
    }

#if KIMI_PREFILL_SKIP_PLACEHOLDER_ROWS
    void comm_replica_dr_ag_rows(uint32_t rows, uint32_t split, uint32_t cols, cudaStream_t st) {
        comm_dr_ag_rows(rows, cols, st, split);
#if KIMI_PREFILL_SKIP_PLACEHOLDER_ROWS_CHECK
        // moe_f32 is dead until the routed FFN, and has room for down (BF16) plus IDs and gates.
        static_assert(KIMI_ROUTED_HIDDEN / 2 + 2 * KIMI_TOP_K <= KIMI_ROUTED_HIDDEN);
        auto* down = reinterpret_cast<uint32_t*>(ws.moe_f32);
        auto* gates = down + rows * (KIMI_ROUTED_HIDDEN / 2);
        auto* ids = gates + rows * KIMI_TOP_K;
        ++ws.router_gathers;
        comm_dr_ag_rows(rows, cols, st, 0u, true);
        compare_router_words<<<64, 256, 0, st>>>(down, reinterpret_cast<const uint32_t*>(ws.down_lat),
                                                 rows * (KIMI_ROUTED_HIDDEN / 2), &ws.router_check->local_bad);
        compare_router_words<<<64, 256, 0, st>>>(gates, reinterpret_cast<const uint32_t*>(ws.topk_gates),
                                                 rows * KIMI_TOP_K, &ws.router_check->local_bad);
        compare_router_words<<<64, 256, 0, st>>>(ids, ws.topk_ids, rows * KIMI_TOP_K, &ws.router_check->local_bad);
#endif
    }
#endif

    // High-throughput Bulk down_proj + Router AG: starts immediately on available clean phase-1 slots
    // (>= 1 guaranteed by popcount(ga_live_mask) <= PF_W_MAX); completion of wait proves all prior slots dead!
    void comm_dr_ag_rows(uint32_t rows, uint32_t down_cols_me, cudaStream_t cst
#if KIMI_PREFILL_SKIP_PLACEHOLDER_ROWS
                         , uint32_t router_split = 0u, [[maybe_unused]] bool reference_wait = false
#endif
    ) {
        uint32_t max_d_rb = 0u;
        for (uint32_t rk = 0u; rk < args.comm_mem->ranks; rk++) {
            uint32_t db = ((args.dr_desc->down_cols[rk] * 2u + 7u) & ~7u) +
                          KIMI_TOP_K * uint32_t(sizeof(CommV5RouterCand));
            if (db > max_d_rb) max_d_rb = db;
        }
        const uint32_t cs       = max_full_chunk_rows(max_d_rb, 2048u);
        constexpr uint32_t W_MAX = PF_W_MAX;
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
#if KIMI_PREFILL_SKIP_PLACEHOLDER_ROWS
                if (router_split) {
                    auto layout = kimi_comm_v5::router_row_layout(sp_ranks, rows, router_split, cr0, crm);
                    kimi_comm_v5::compact_router_send(*args.comm_mem, *args.dr_desc,
                        ws.down_loc + uint64_t(cr0) * down_cols_me,
                        reinterpret_cast<const CommV5RouterCand*>(ws.r_cands + uint64_t(cr0) * KIMI_TOP_K),
                        crm, sl_arr[j], layout, cst);
                    continue;
                }
#endif
                kimi_comm_v5_prefill_bulk_ag_down_router_send(
                    args.comm_mem, args.dr_desc,
                    ws.down_loc + uint64_t(cr0) * down_cols_me,
                    reinterpret_cast<const CommV5RouterCand*>(ws.r_cands + uint64_t(cr0) * KIMI_TOP_K),
                    crm, sl_arr[j], cst);
            }
            KIMI_PREFILL_SIM_SENDS_READY(cst);
            for (uint32_t j = 0u; j < w; j++) {
                const uint32_t cr0 = (c_idx + j) * cs;
                const uint32_t crm = std::min<uint32_t>(cs, rows - cr0);
#if KIMI_PREFILL_SKIP_PLACEHOLDER_ROWS
                if (router_split) {
                    auto layout = kimi_comm_v5::router_row_layout(sp_ranks, rows, router_split, cr0, crm);
                    kimi_comm_v5::compact_router_wait(*args.comm_mem, *args.dr_desc,
                        ws.down_lat + uint64_t(cr0) * KIMI_ROUTED_HIDDEN, ws.topk_gates + uint64_t(cr0) * KIMI_TOP_K,
                        ws.topk_ids + uint64_t(cr0) * KIMI_TOP_K, crm, sl_arr[j], layout, cst);
                    continue;
                }
#if KIMI_PREFILL_SKIP_PLACEHOLDER_ROWS_CHECK
                if (reference_wait) {
                    auto* gates = ws.moe_f32 + rows * (KIMI_ROUTED_HIDDEN / 2);
                    auto* ids = reinterpret_cast<uint32_t*>(gates + rows * KIMI_TOP_K);
                    kimi_comm_v5_prefill_bulk_ag_down_router_wait(args.comm_mem, args.dr_desc,
                        reinterpret_cast<__nv_bfloat16*>(ws.moe_f32) + uint64_t(cr0) * KIMI_ROUTED_HIDDEN,
                        nullptr, nullptr, gates + cr0 * KIMI_TOP_K, ids + cr0 * KIMI_TOP_K, crm, sl_arr[j], cst);
                    continue;
                }
#endif
#endif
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
            pf_slot_cur  = (sl_arr[w - 1u] + 1u) & PF_SLOT_MASK;
            c_idx += w;
        }
    }

    uint32_t popcount_slots(uint32_t m) {
        return static_cast<uint32_t>(__builtin_popcount(m & ((1u << COMM_V5_PREFILL_SLOTS) - 1u)));
    }

    // Breakthrough A (Shared 7168 cols): always keep popcount(sc_live_mask) <= PF_W_MAX so >= 1 clean slot remains!
    void comm_shared_col_reduce(const float* in_sh_f32, float* out_owner_sh,
                                uint32_t rows, cudaStream_t cst) {
        uint32_t max_c = 0u;
        for (uint32_t r = 0u; r < args.comm_mem->ranks; r++) {
            if (col_desc.col_cnts[r] > max_c) max_c = col_desc.col_cnts[r];
        }
        const uint32_t cs       = max_full_chunk_rows(max_c * 4u, 832u);
        constexpr uint32_t W_SC = PF_W_MAX;
        const uint32_t n_chunks = (rows + cs - 1u) / cs;
        uint32_t c_idx = 0u;
        while (c_idx < n_chunks) {
            uint32_t live_cnt = popcount_slots(sc_live_mask);
            uint32_t w = std::min<uint32_t>(W_SC, n_chunks - c_idx);
            if (live_cnt + w > PF_W_MAX) {
                fire_pf_barrier(cst);
                live_cnt = popcount_slots(sc_live_mask);  // == 1u
                w = std::min<uint32_t>(PF_W_MAX - live_cnt, n_chunks - c_idx);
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
            pf_slot_cur   = (sl_arr[w - 1u] + 1u) & PF_SLOT_MASK;
            c_idx += w;
        }
    }

    // One independent SP row partition of the shared FFN output (full M, or one ping-pong half),
    // column-sliced so max_owner_rows * slice_cols * 4 B fits a single prefill peer slot.
    struct SharedRowHalf {
        const float* src    = nullptr;  // [rows, KIMI_HIDDEN] local FP32 shared partial
        float*       dst    = nullptr;  // [owner_rows(rank, rows), KIMI_HIDDEN] FP32 (nullptr iff 0 owned rows)
        uint32_t     rows   = 0u;
        uint32_t     step_c = 0u;
        uint32_t     n_sl   = 0u;
    };

    SharedRowHalf make_shared_row_half(const float* src, float* dst, uint32_t rows, uint32_t my_half_rows) {
        SharedRowHalf h{};
        h.src  = src;
        h.dst  = (my_half_rows > 0u) ? dst : nullptr;
        h.rows = rows;
        if (rows == 0u) return h;
        const uint32_t max_o = kimi_comm_v5_owner_row_count(0u, rows, sp_ranks);
        uint32_t max_c = args.comm_mem->prefill_peer_bytes / std::max<uint32_t>(1u, max_o * 4u);
        if (max_c >= 4u) max_c &= ~3u;  // float4-aligned slices whenever the slot allows it
        if (max_c == 0u) max_c = 1u;
        const uint32_t n_bal = (KIMI_HIDDEN + max_c - 1u) / max_c;
        uint32_t step_c = (KIMI_HIDDEN + n_bal - 1u) / n_bal;  // balanced slices
        if (max_c >= 4u) {
            step_c = (step_c + 3u) & ~3u;
            if (step_c > max_c) step_c = max_c;
        }
        h.step_c = step_c;
        h.n_sl   = (KIMI_HIDDEN + step_c - 1u) / step_c;
        return h;
    }

    // Shared FFN F32 reduce-scatter straight onto the SP row owners (exact rank 0..ranks-1 FP32 fold, the
    // same order as comm_shared_col_reduce). All slices of both halves share one PF_W_MAX slot window.
    void comm_shared_row_rs(const SharedRowHalf* halves, uint32_t n_halves, cudaStream_t cst) {
        const uint32_t n0     = halves[0].n_sl;
        const uint32_t n_segs = n0 + ((n_halves > 1u) ? halves[1].n_sl : 0u);
        auto seg = [&](uint32_t i, uint32_t& c0, uint32_t& sc) -> const SharedRowHalf& {
            const SharedRowHalf& h = (i < n0) ? halves[0] : halves[1];
            c0 = ((i < n0) ? i : (i - n0)) * h.step_c;
            sc = std::min<uint32_t>(h.step_c, KIMI_HIDDEN - c0);
            return h;
        };
        constexpr uint32_t W_SC = PF_W_MAX;
        uint32_t s_idx = 0u;
        while (s_idx < n_segs) {
            uint32_t live_cnt = popcount_slots(sc_live_mask);
            uint32_t w = std::min<uint32_t>(W_SC, n_segs - s_idx);
            if (live_cnt + w > PF_W_MAX) {
                fire_pf_barrier(cst);
                live_cnt = popcount_slots(sc_live_mask);  // == 1u
                w = std::min<uint32_t>(PF_W_MAX - live_cnt, n_segs - s_idx);
            }
            uint32_t sl_arr[W_SC] = {};
            (void)collect_clean_slots(sc_live_mask, w, sl_arr);
            for (uint32_t j = 0u; j < w; j++) {
                uint32_t c0 = 0u, sc = 0u;
                const SharedRowHalf& h = seg(s_idx + j, c0, sc);
                kimi_comm_v5_prefill_row_col_scatter_send_f32(
                    args.comm_mem, h.src, h.rows, KIMI_HIDDEN, c0, sc, sl_arr[j], cst);
            }
            for (uint32_t j = 0u; j < w; j++) {
                uint32_t c0 = 0u, sc = 0u;
                const SharedRowHalf& h = seg(s_idx + j, c0, sc);
                kimi_comm_v5_prefill_row_col_owner_reduce_f32(
                    args.comm_mem, h.dst, h.rows, KIMI_HIDDEN, c0, sc, sl_arr[j], cst);
            }
            sc_live_mask |= mask_of_slots(sl_arr, w);
            ga_live_mask  = 0u;  // every rank scattered after its prior phase-1 waits
            pf_slot_cur   = (sl_arr[w - 1u] + 1u) & PF_SLOT_MASK;
            s_idx += w;
        }
    }

    // Breakthrough B (Routed 3584 cols): 1536-row chunks pipelined across PF_W_MAX slots!
    void comm_routed_norm_mxfp8(const float* in_f32, uint8_t* out_fp8, uint8_t* out_sc,
                                uint32_t rows, float* rt_buf, uint8_t* fp8_buf, uint8_t* sc_buf,
                                uint32_t rt_max_orows, const __nv_bfloat16* norm_w, cudaStream_t cst
#if KIMI_PREFILL_SUPERCHUNK_CHECK
                                , uint32_t layer, uint32_t start_pos
#endif
                                ) {
        const uint32_t rk       = args.comm_mem->ranks;
        const uint32_t me       = args.comm_mem->rank;
        const uint32_t cs       = max_owner_chunk_rows(KIMI_ROUTED_HIDDEN * 4u, 1536u);
        constexpr uint32_t W_MAX = PF_W_MAX;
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
#if KIMI_PREFILL_SUPERCHUNK_CHECK
            if (ws.observe_routed) {
                for (uint32_t j = 0; j < w_cnt; ++j) {
                    const uint32_t pos = start_pos + r0_arr[j] + kimi_comm_v5_owner_row_begin(me, rc_arr[j], rk);
                    ws.observe_routed(ws.routed_observer, layer, pos, rows, false,
                                      rt_buf + size_t(ooff_arr[j]) * KIMI_ROUTED_HIDDEN, myr_arr[j], cst);
                }
            }
#endif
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
            pf_slot_cur  = (sl_arr[w_cnt - 1u] + 1u) & PF_SLOT_MASK;
        }
    }

    void comm_up_ag_residual(uint32_t rows, uint32_t up_cols_me,
                             __nv_bfloat16* dst_prefix_base,
                             const float* owner_sh_f32_opt, const float* /*ms_full_f32_opt*/,
                             cudaStream_t cst) {
        uint32_t max_c = 0u;
        for (uint32_t r = 0u; r < args.comm_mem->ranks; r++) {
            if (col_desc.col_cnts[r] > max_c) max_c = col_desc.col_cnts[r];
        }
        const uint32_t cs       = max_full_chunk_rows(max_c * 2u, 2304u);
        constexpr uint32_t W_MAX = PF_W_MAX;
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
            pf_slot_cur  = (sl_arr[w - 1u] + 1u) & PF_SLOT_MASK;
            c_idx += w;
        }
    }

    // Sequence-Parallel Bank Collectives
    void comm_sp_rs_add_bf16(const __nv_bfloat16* in_p, __nv_bfloat16* dst_prefix_sp,
                             uint32_t rows, uint32_t cols, cudaStream_t cst) {
        const uint32_t rows_max_o = kimi_comm_v5_owner_row_count(0u, rows, sp_ranks);
        const uint32_t sc_cap     = max_full_chunk_rows(cols * 2u, rows_max_o);
        constexpr uint32_t W_SC   = PF_W_MAX;
        const uint32_t n_waves    = (rows_max_o + sc_cap - 1u) / sc_cap;
        uint32_t w_idx = 0u;
        while (w_idx < n_waves) {
            uint32_t live_cnt = popcount_slots(sc_live_mask);
            uint32_t w = std::min<uint32_t>(W_SC, n_waves - w_idx);
            if (live_cnt + w > PF_W_MAX) {
                fire_pf_barrier(cst);
                live_cnt = popcount_slots(sc_live_mask);
                w = std::min<uint32_t>(PF_W_MAX - live_cnt, n_waves - w_idx);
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
            pf_slot_cur   = (sl_arr[w - 1u] + 1u) & PF_SLOT_MASK;
            w_idx += w;
        }
    }

    void comm_sp_ag_mxfp8(const uint8_t* owner_fp8, const uint8_t* owner_sc,
                          uint8_t* out_fp8, uint8_t* out_sc,
                          uint32_t rows, uint32_t cols, cudaStream_t cst) {
        const uint32_t rows_max_o = kimi_comm_v5_owner_row_count(0u, rows, sp_ranks);
        const uint32_t sc_cap     = max_full_chunk_rows(cols + (cols >> 5u), rows_max_o);
        constexpr uint32_t W_MAX  = PF_W_MAX;
        const uint32_t n_waves    = (rows_max_o + sc_cap - 1u) / sc_cap;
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
            KIMI_PREFILL_SIM_SENDS_READY(cst);
            for (uint32_t j = 0u; j < w; j++) {
                kimi_comm_v5_prefill_sp_ag_mxfp8_wait(
                    args.comm_mem, out_fp8, out_sc, rows, cols, (w_idx + j) * sc_cap, sc_cap, sl_arr[j], cst);
            }
            sc_live_mask = 0u;
            ga_live_mask = mask_of_slots(sl_arr, w);
            pf_slot_cur  = (sl_arr[w - 1u] + 1u) & PF_SLOT_MASK;
            w_idx += w;
        }
    }

    void comm_sp_ag_bf16(const __nv_bfloat16* owner_bf16,
                         const uint8_t* owner_fp8_opt, const uint8_t* owner_sc_opt,
                         __nv_bfloat16* out_bf16,
                         uint8_t* out_fp8_opt, uint8_t* out_sc_opt,
                         uint32_t rows, uint32_t cols, cudaStream_t cst) {
        const bool wire_mxfp8     = (owner_fp8_opt != nullptr && owner_sc_opt != nullptr);
        const bool rx_quant       = (!wire_mxfp8 && out_fp8_opt != nullptr && out_sc_opt != nullptr);
        const uint32_t row_b      = cols * 2u + (wire_mxfp8 ? (cols + (cols >> 5u)) : 0u);
        const uint32_t rows_max_o = kimi_comm_v5_owner_row_count(0u, rows, sp_ranks);
        const uint32_t sc_cap     = max_full_chunk_rows(row_b, rows_max_o);
        constexpr uint32_t W_MAX  = PF_W_MAX;
        const uint32_t n_waves    = (rows_max_o + sc_cap - 1u) / sc_cap;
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
            KIMI_PREFILL_SIM_SENDS_READY(cst);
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
            pf_slot_cur  = (sl_arr[w - 1u] + 1u) & PF_SLOT_MASK;
            w_idx += w;
        }
    }

    void comm_sp_bcast_mxfp8_row(const uint8_t* src_fp8, const uint8_t* src_sc,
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
        pf_slot_cur  = (sl + 1u) & PF_SLOT_MASK;
    }

    // row_local_shared: owner_sh_f32_opt is this rank's row-owned [rows_owned, KIMI_HIDDEN] FP32 shared
    // (comm_shared_row_rs) and is added on receive, so only Up crosses the wire (rank-uniform 2 B/col).
    // Otherwise owner_sh_f32_opt is column-owned and travels with Up (6 B/col).
    void comm_sp_up_a2a_residual(uint32_t rows, const __nv_bfloat16* local_up_bf16,
                                 __nv_bfloat16* dst_prefix_sp,
                                 const float* owner_sh_f32_opt, cudaStream_t cst,
                                 bool row_local_shared = false) {
        uint32_t max_c = 0u;
        for (uint32_t r = 0u; r < args.comm_mem->ranks; r++) {
            if (col_desc.col_cnts[r] > max_c) max_c = col_desc.col_cnts[r];
        }
        const bool wire_shared = !row_local_shared && (owner_sh_f32_opt != nullptr);
        const uint32_t bpc = wire_shared ? 6u : 2u;
        const uint32_t rows_max_o = kimi_comm_v5_owner_row_count(0u, rows, sp_ranks);
        const uint32_t sc_cap     = max_full_chunk_rows(max_c * bpc, rows_max_o);
        constexpr uint32_t W_SC   = PF_W_MAX;
        const uint32_t n_waves    = (rows_max_o + sc_cap - 1u) / sc_cap;
        uint32_t w_idx = 0u;
        while (w_idx < n_waves) {
            uint32_t live_cnt = popcount_slots(sc_live_mask);
            uint32_t w = std::min<uint32_t>(W_SC, n_waves - w_idx);
            if (live_cnt + w > PF_W_MAX) {
                fire_pf_barrier(cst);
                live_cnt = popcount_slots(sc_live_mask);
                w = std::min<uint32_t>(PF_W_MAX - live_cnt, n_waves - w_idx);
            }
            uint32_t sl_arr[W_SC] = {};
            (void)collect_clean_slots(sc_live_mask, w, sl_arr);
            for (uint32_t j = 0u; j < w; j++) {
                kimi_comm_v5_prefill_sp_up_a2a_send(
                    args.comm_mem, &col_desc, local_up_bf16, wire_shared ? owner_sh_f32_opt : nullptr,
                    rows, (w_idx + j) * sc_cap, sc_cap, sl_arr[j], cst);
            }
            for (uint32_t j = 0u; j < w; j++) {
                if (row_local_shared) {
                    kimi_comm_v5_prefill_sp_up_a2a_add_local_shared_wait(
                        args.comm_mem, &col_desc, dst_prefix_sp, owner_sh_f32_opt,
                        rows, (w_idx + j) * sc_cap, sc_cap, sl_arr[j], cst);
                } else {
                    kimi_comm_v5_prefill_sp_up_a2a_add_wait(
                        args.comm_mem, &col_desc, dst_prefix_sp, wire_shared ? 1u : 0u,
                        rows, (w_idx + j) * sc_cap, sc_cap, sl_arr[j], cst);
                }
            }
            sc_live_mask |= mask_of_slots(sl_arr, w);
            ga_live_mask  = 0u;
            pf_slot_cur   = (sl_arr[w - 1u] + 1u) & PF_SLOT_MASK;
            w_idx += w;
        }
    }

    void comm_sharded_prefix_kv_bulk(const __nv_bfloat16* mla_base, uint64_t mla_stride,
                                     const __nv_bfloat16* dsa_base_opt, uint64_t dsa_stride,
                                     uint32_t prefix_len, __nv_bfloat16* out_mla,
                                     __nv_bfloat16* out_dsa_opt, cudaStream_t cst) {
        const auto& sb = *args.sharded_bulk_kv;
        if (prefix_len == 0u || sb.max_own_pages == 0u) return;
        const bool with_dsa      = (dsa_base_opt != nullptr && out_dsa_opt != nullptr);
        const uint32_t tok_bytes = with_dsa ? 1408u : 1152u;
        const uint32_t page_cap  = std::max<uint32_t>(1u, args.comm_mem->prefill_peer_bytes / (256u * tok_bytes));
        constexpr uint32_t W_MAX = PF_W_MAX;
        const uint32_t w_lim     = PF_W_MAX;
        const uint32_t n_waves   = (sb.max_own_pages + page_cap - 1u) / page_cap;
        uint32_t w_idx = 0u;
        while (w_idx < n_waves) {
            const uint32_t want = std::min<uint32_t>(w_lim, n_waves - w_idx);
            uint32_t sl_arr[W_MAX] = {};
            uint32_t w = collect_clean_slots(ga_live_mask, want, sl_arr);
            if (w == 0u) {
                fire_pf_barrier(cst);
                w = collect_clean_slots(ga_live_mask, want, sl_arr);
            }
            for (uint32_t j = 0u; j < w; j++) {
                if (prefix_len <= 65536u) {
                    kimi_comm_v5_sharded_prefix_kv_dsa_bulk_send(
                        args.comm_mem, mla_base, mla_stride,
                        with_dsa ? dsa_base_opt : nullptr, dsa_stride,
                        sb.max_local_pages, sb.seq_gpages_dev,
                        sb.rank_lps_dev, sb.rank_own_cnts_dev, sb.max_own_stride,
                        prefix_len, (w_idx + j) * page_cap, page_cap, sl_arr[j], cst);
                } else {
                    const uint32_t g = pf2_grid(args.comm_mem, uint64_t(page_cap) * 128ull);
                    pf2_sharded_prefix_kv_dsa_bulk_send_kernel<<<g, 256, 0, cst>>>(
                        *args.comm_mem, mla_base, mla_stride,
                        with_dsa ? dsa_base_opt : nullptr, dsa_stride,
                        sb.max_local_pages, sb.seq_gpages_dev,
                        sb.rank_lps_dev, sb.rank_own_cnts_dev, sb.max_own_stride,
                        prefix_len, (w_idx + j) * page_cap, page_cap, sl_arr[j]);
                }
            }
            sends_ready(cst, "prefix KV gather");
            for (uint32_t j = 0u; j < w; j++) {
                if (prefix_len <= 65536u) {
                    kimi_comm_v5_sharded_prefix_kv_dsa_bulk_wait(
                        args.comm_mem, sb.rank_lps_dev, sb.rank_own_cnts_dev, sb.max_own_stride,
                        prefix_len, (w_idx + j) * page_cap, page_cap,
                        out_mla, with_dsa ? out_dsa_opt : nullptr, sl_arr[j], cst);
                } else {
                    const uint32_t g = pf2_grid(args.comm_mem, uint64_t(page_cap) * 128ull);
                    pf2_sharded_prefix_kv_dsa_bulk_wait_kernel<<<g, 256, 0, cst>>>(
                        *args.comm_mem, sb.rank_lps_dev, sb.rank_own_cnts_dev, sb.max_own_stride,
                        prefix_len, (w_idx + j) * page_cap, page_cap,
                        out_mla, with_dsa ? out_dsa_opt : nullptr, sl_arr[j]);
                }
            }
            sc_live_mask = 0u;
            ga_live_mask = mask_of_slots(sl_arr, w);
            pf_slot_cur  = (sl_arr[w - 1u] + 1u) & PF_SLOT_MASK;
            w_idx += w;
        }
    }

    // Query rows per DSA owner-merge collective (0 = owner merge unusable, fall back to the all-gather).
    // sh_tmp_dsa holds [ranks, my_r, keep_k] pairs + align256 + [my_r, keep_k] merged positions.
    uint32_t dsa_owner_chunk_rows(uint32_t qm, uint32_t keep_k) const {
        const uint32_t rk = args.comm_mem->ranks;
        if (!dsa_owner_merge || rk < 2u || keep_k == 0u) return 0u;
        const size_t   sh_dsa_bytes    = size_t(ws.sh_tmp_dsa_cap) * KIMI_IDX_DIM * sizeof(__nv_bfloat16);
        const uint32_t max_o_by_peer   = args.comm_mem->prefill_peer_bytes / (keep_k * 8u);
        const size_t   per_o_tmp_bytes = (size_t(rk) * 8ull + 4ull) * size_t(keep_k);
        const uint32_t max_o_by_tmp    = (sh_dsa_bytes > 256ull)
            ? static_cast<uint32_t>(std::min<size_t>((sh_dsa_bytes - 256ull) / per_o_tmp_bytes, 0xFFFFu)) : 0u;
        const uint32_t max_o_cap       = std::min<uint32_t>(max_o_by_peer, max_o_by_tmp);
        if (max_o_cap == 0u) return 0u;
        return std::min<uint32_t>(qm, std::min<uint32_t>(0xFFFFu, max_o_cap * rk));
    }

    // Stage 1 DSA owner merge: A) scatter local (score, pos) rows to their query-row owner (8 B/entry),
    // B) the owner runs the unchanged rank-ordered merge once, C) gather winning positions (4 B/entry).
    // Bit-identical to the all-gather + per-rank merge; local_pos may alias out_global_pos.
    bool comm_dsa_owner_merge(const float* local_scores, const uint32_t* local_pos,
                              uint32_t qm, uint32_t keep_k, uint32_t chunk_m,
                              uint32_t* out_global_pos, cudaStream_t cst
#if KIMI_DSA_GLOBAL_THRESHOLD
                              , uint32_t result_k
#endif
                              ) {
#if !KIMI_DSA_GLOBAL_THRESHOLD
        const uint32_t result_k = keep_k;
#endif
        const uint32_t rk        = args.comm_mem->ranks;
        const uint32_t me        = args.comm_mem->rank;
        constexpr uint32_t W_MAX = PF_W_MAX;
        const uint32_t n_chunks  = (qm + chunk_m - 1u) / chunk_m;
        uint8_t*       tmp_base  = reinterpret_cast<uint8_t*>(ws.sh_tmp_dsa);
        auto*          pairs_buf = reinterpret_cast<kimi_v7::DsaScorePosV7*>(tmp_base);
        uint32_t c_idx = 0u;
        while (c_idx < n_chunks) {
            const uint32_t want = std::min<uint32_t>(W_MAX, n_chunks - c_idx);
            uint32_t sl_arr[W_MAX] = {};
            uint32_t w = collect_clean_slots(sc_live_mask, want, sl_arr);
            if (w == 0u) {
                fire_pf_barrier(cst);
                w = collect_clean_slots(sc_live_mask, want, sl_arr);
            }
            // A (send): every send in the window packs its rows before any C wait rewrites out_global_pos.
            for (uint32_t j = 0u; j < w; j++) {
                const uint32_t cr0 = (c_idx + j) * chunk_m;
                const uint32_t crm = std::min<uint32_t>(chunk_m, qm - cr0);
                kimi_comm_v5_prefill_dsa_owner_scatter_send(
                    args.comm_mem, local_scores + uint64_t(cr0) * keep_k, local_pos + uint64_t(cr0) * keep_k,
                    crm, keep_k, sl_arr[j], cst);
            }
            sends_ready(cst, "DSA owner scatter");
            // A (wait) -> B (owner merge) -> C (send); zero-row owners still join A and C.
            for (uint32_t j = 0u; j < w; j++) {
                const uint32_t cr0  = (c_idx + j) * chunk_m;
                const uint32_t crm  = std::min<uint32_t>(chunk_m, qm - cr0);
                const uint32_t my_r = kimi_comm_v5_owner_row_count(me, crm, rk);
                const size_t pairs_bytes = align256(
                    size_t(rk) * size_t(my_r) * size_t(keep_k) * sizeof(kimi_v7::DsaScorePosV7));
                uint32_t* owner_pos = (my_r > 0u) ? reinterpret_cast<uint32_t*>(tmp_base + pairs_bytes) : nullptr;
                kimi_comm_v5_prefill_dsa_owner_scatter_wait(
                    args.comm_mem, (my_r > 0u) ? static_cast<void*>(pairs_buf) : nullptr, crm, keep_k, sl_arr[j], cst);
                if (my_r > 0u &&
                    !kimi_v7::launch_dsa_merge_ranks_topk_v7(pairs_buf, rk, my_r, keep_k, owner_pos, nullptr, cst
#if KIMI_DSA_GLOBAL_THRESHOLD
                                                               , result_k
#endif
                                                               )) {
                    return false;
                }
                kimi_comm_v5_prefill_dsa_pos_gather_send(args.comm_mem, owner_pos, crm, result_k, sl_arr[j], cst);
            }
            sends_ready(cst, "DSA position gather");
            // C (wait): identical [crm, keep_k] positions on every rank.
            for (uint32_t j = 0u; j < w; j++) {
                const uint32_t cr0 = (c_idx + j) * chunk_m;
                const uint32_t crm = std::min<uint32_t>(chunk_m, qm - cr0);
                kimi_comm_v5_prefill_dsa_pos_gather_wait(
                    args.comm_mem, out_global_pos + uint64_t(cr0) * result_k, crm, result_k, sl_arr[j], cst);
            }
            // C completion proves every peer finished its A reads; the C banks stay live for the next gather.
            sc_live_mask = 0u;
            ga_live_mask = mask_of_slots(sl_arr, w);
            pf_slot_cur  = (sl_arr[w - 1u] + 1u) & PF_SLOT_MASK;
            c_idx += w;
        }
        return cudaGetLastError() == cudaSuccess;
    }

    // Stage 1 (>64K..1M): local Top-2048 (score_f32, global_pos_u32) -> exact rank-ordered merge, either on
    // the query-row owner (dsa_owner_merge) or via the pipelined ALLGATHER_BULK + merge on every rank.
    bool comm_sharded_dsa_topk_bulk_merge(const float* local_scores,
                                          const uint32_t* local_pos,
                                          uint32_t qm, uint32_t keep_k,
                                          uint32_t* out_global_pos,
                                          cudaStream_t cst
#if KIMI_DSA_GLOBAL_THRESHOLD
                                          , uint32_t result_k = 0
#endif
                                          ) {
#if KIMI_DSA_GLOBAL_THRESHOLD
        if (!result_k) result_k = keep_k;
#else
        const uint32_t result_k = keep_k;
#endif
        if (const uint32_t owner_m = dsa_owner_chunk_rows(qm, result_k); owner_m > 0u) {
            return comm_dsa_owner_merge(local_scores, local_pos, qm, keep_k, owner_m, out_global_pos, cst
#if KIMI_DSA_GLOBAL_THRESHOLD
                                        , result_k
#endif
                                        );
        }
        const uint32_t rk         = args.comm_mem->ranks;
        const size_t sh_dsa_bytes = size_t(ws.sh_tmp_dsa_cap) * KIMI_IDX_DIM * sizeof(__nv_bfloat16);
        const uint32_t row_bytes  = keep_k * 8u;
        const uint32_t cap_peer   = args.comm_mem->prefill_peer_bytes / row_bytes;
        const uint32_t cap_tmp    = static_cast<uint32_t>(sh_dsa_bytes / (size_t(rk) * size_t(row_bytes)));
        uint32_t ag_m             = std::min<uint32_t>(cap_peer, cap_tmp);
        if (ag_m == 0u) return false;
        const uint32_t ag_m_cap   = (sh_dsa_bytes >= (24ull << 20)) ? 256u : 147u;
        if (ag_m > ag_m_cap) ag_m = ag_m_cap;
        constexpr uint32_t W_MAX = PF_W_MAX;
        const uint32_t w_lim     = PF_W_MAX;
        const uint32_t n_chunks  = (qm + ag_m - 1u) / ag_m;
        auto* rank_pairs_buf     = reinterpret_cast<kimi_v7::DsaScorePosV7*>(ws.sh_tmp_dsa);

        uint32_t c_idx = 0u;
        while (c_idx < n_chunks) {
            const uint32_t want = std::min<uint32_t>(w_lim, n_chunks - c_idx);
            uint32_t sl_arr[W_MAX] = {};
            uint32_t w = collect_clean_slots(ga_live_mask, want, sl_arr);
            if (w == 0u) {
                fire_pf_barrier(cst);
                w = collect_clean_slots(ga_live_mask, want, sl_arr);
            }
            for (uint32_t j = 0u; j < w; j++) {
                const uint32_t cr0 = (c_idx + j) * ag_m;
                const uint32_t crm = std::min<uint32_t>(ag_m, qm - cr0);
                const uint32_t g   = pf2_grid(args.comm_mem, (uint64_t(crm) * keep_k + 255ull) >> 8u);
                pf2_dsa_topk_ag_send_kernel<<<g, 256, 0, cst>>>(
                    *args.comm_mem,
                    local_scores + uint64_t(cr0) * keep_k,
                    local_pos    + uint64_t(cr0) * keep_k,
                    crm, keep_k, sl_arr[j]);
            }
            for (uint32_t j = 0u; j < w; j++) {
                const uint32_t cr0 = (c_idx + j) * ag_m;
                const uint32_t crm = std::min<uint32_t>(ag_m, qm - cr0);
                const uint32_t g   = pf2_grid(args.comm_mem, (uint64_t(rk) * crm * keep_k + 511ull) >> 9u);
                pf2_dsa_topk_ag_wait_kernel<<<g, 256, 0, cst>>>(
                    *args.comm_mem, crm, keep_k, rank_pairs_buf, sl_arr[j]);
                if (!kimi_v7::launch_dsa_merge_ranks_topk_v7(
                        rank_pairs_buf, rk, crm, keep_k,
                        out_global_pos + uint64_t(cr0) * result_k, nullptr, cst
#if KIMI_DSA_GLOBAL_THRESHOLD
                        , result_k
#endif
                        )) {
                    return false;
                }
            }
            sc_live_mask = 0u;
            ga_live_mask = mask_of_slots(sl_arr, w);
            pf_slot_cur  = (sl_arr[w - 1u] + 1u) & PF_SLOT_MASK;
            c_idx += w;
        }
        return cudaGetLastError() == cudaSuccess;
    }

#if KIMI_DSA_GLOBAL_THRESHOLD || KIMI_PREFILL_DSA_THRESH_CHECK
    // The BF16-only SP gather copies raw row bytes. Give each rank exactly rows
    // rows of 32-bit words. Both the entire input and each peer slice fit one slot.
    bool gather_dsa_words(const void* local, void* gathered, uint32_t rows, uint32_t words, cudaStream_t st) {
        uint32_t slot = 0;
        if (!collect_clean_slots(ga_live_mask, 1, &slot)) {
            fire_pf_barrier(st);
            collect_clean_slots(ga_live_mask, 1, &slot);
        }
        const unsigned total = rows * args.comm_mem->ranks;
        kimi_comm_v5_prefill_sp_ag_bf16_send(args.comm_mem, static_cast<const __nv_bfloat16*>(local),
            nullptr, nullptr, total, words * 2, 0, rows, slot, st);
        sends_ready(st, "DSA word gather");
        kimi_comm_v5_prefill_sp_ag_bf16_wait(args.comm_mem, static_cast<__nv_bfloat16*>(gathered),
            nullptr, nullptr, total, words * 2, 0, rows, slot, st);
        sc_live_mask = 0;
        ga_live_mask = 1u << slot;
        pf_slot_cur = (slot + 1) & PF_SLOT_MASK;
        return cudaGetLastError() == cudaSuccess;
    }

    KimiFastStatus read_dsa_rank_words(const unsigned* local, cudaStream_t st, void* dest,
                                       unsigned width = 1) {
        const auto* mem = args.comm_mem;
        if (!gather_dsa_words(local, dest, 1, width, st)) {
            std::fprintf(stderr, "[prefill] read_dsa_rank_words rank=%u gather launch failed\n", mem->rank);
            return KIMI_FAST_ERR_CUDA;
        }
        auto ce = cudaMemcpyAsync(ws.h_act_cnts_pinned, dest, mem->ranks * width * sizeof(unsigned),
                                  cudaMemcpyDeviceToHost, st);
        if (ce == cudaSuccess) ce = cudaStreamSynchronize(st);
        if (ce != cudaSuccess) {
            std::fprintf(stderr, "[prefill] read_dsa_rank_words rank=%u: %s\n", mem->rank, cudaGetErrorString(ce));
            return KIMI_FAST_ERR_CUDA;
        }
        // A comm wait can retire without unpacking when the proxy or GPU latched a fault.
        if (args.comm) return kimi_comm_v5_get_error(args.comm) == COMM_V5_OK ? KIMI_FAST_OK : KIMI_FAST_ERR_RDMA;
        const auto* ctl = mem->ctl;
        if (!ctl || __atomic_load_n(&ctl->first_err, __ATOMIC_ACQUIRE) ||
            __atomic_load_n(&ctl->err, __ATOMIC_ACQUIRE) || __atomic_load_n(&ctl->gpu_err, __ATOMIC_ACQUIRE) ||
            __atomic_load_n(&ctl->stop, __ATOMIC_ACQUIRE)) {
            std::fprintf(stderr, "[prefill] read_dsa_rank_words rank=%u transport fault\n", mem->rank);
            return KIMI_FAST_ERR_RDMA;
        }
        return KIMI_FAST_OK;
    }

#endif
#if KIMI_DSA_GLOBAL_THRESHOLD
    KimiFastStatus merge_dsa_above_floor(const float* scores, uint32_t* pos, unsigned rows, cudaStream_t st) {
        auto& sc = ws.dsa_sc;
        if (!kimi_v7::launch_dsa_wire_width(scores, sc.d_tau_q, rows, sc.d_wave_pos, st)) return KIMI_FAST_ERR_CUDA;
        auto rc = read_dsa_rank_words(sc.d_wave_pos, st, ws.sh_tmp_dsa);
        if (rc != KIMI_FAST_OK) return rc;
        const unsigned ranks = args.comm_mem->ranks;
        const unsigned width = *std::max_element(ws.h_act_cnts_pinned, ws.h_act_cnts_pinned + ranks);
        if (!width || width > KIMI_IDX_KEEP) {
            std::fprintf(stderr, "[prefill] merge_dsa_above_floor rank=%u invalid gathered width=%u\n",
                         args.comm_mem->rank, width);
            return KIMI_FAST_ERR_RDMA;
        }
        const unsigned* wire_pos = pos;
        if (width < KIMI_IDX_KEEP) {
            const size_t bytes = size_t(width) * sizeof(unsigned);
            const size_t pitch = size_t(KIMI_IDX_KEEP) * sizeof(unsigned);
            if (cudaMemcpy2DAsync(sc.d_wave_scores, bytes, scores, pitch, bytes, rows, cudaMemcpyDeviceToDevice, st) != cudaSuccess ||
                cudaMemcpy2DAsync(sc.d_wave_pos, bytes, pos, pitch, bytes, rows, cudaMemcpyDeviceToDevice, st) != cudaSuccess)
                return KIMI_FAST_ERR_CUDA;
            scores = sc.d_wave_scores;
            wire_pos = sc.d_wave_pos;
        }
        return comm_sharded_dsa_topk_bulk_merge(scores, wire_pos, rows, width, pos, st, KIMI_IDX_KEEP)
            ? KIMI_FAST_OK : KIMI_FAST_ERR_CUDA;
    }
#endif

    // Stage 2 (>64K..1M): Pipelined ALLGATHER_BULK of Sparse-Union Selected MLA KV into compact ws.sh_tmp_mla!
    bool comm_sharded_selected_mla_kv_bulk(const __nv_bfloat16* mla_base, uint64_t mla_stride,
                                           const uint32_t* active_keys_dev, uint32_t num_active,
                                           const uint32_t* act_rank_idx, const uint32_t* act_rank_cnt,
                                           uint32_t rank_stride, uint32_t max_own_active,
                                           __nv_bfloat16* out_compact_mla, cudaStream_t cst) {
        if (num_active == 0u || max_own_active == 0u) return true;
        const auto& sb           = *args.sharded_bulk_kv;
        const uint32_t key_cap   = std::min<uint32_t>(
            0xFFFFu, std::max<uint32_t>(1u, args.comm_mem->prefill_peer_bytes / 1152u));
        constexpr uint32_t W_MAX = PF_W_MAX;
        const uint32_t w_lim     = PF_W_MAX;
        const uint32_t n_waves   = (max_own_active + key_cap - 1u) / key_cap;
        uint32_t w_idx = 0u;
        while (w_idx < n_waves) {
            const uint32_t want = std::min<uint32_t>(w_lim, n_waves - w_idx);
            uint32_t sl_arr[W_MAX] = {};
            uint32_t w = collect_clean_slots(ga_live_mask, want, sl_arr);
            if (w == 0u) {
                fire_pf_barrier(cst);
                w = collect_clean_slots(ga_live_mask, want, sl_arr);
            }
            for (uint32_t j = 0u; j < w; j++) {
                const uint32_t k_off = (w_idx + j) * key_cap;
                const uint32_t g     = pf2_grid(args.comm_mem, (uint64_t(key_cap) + 1ull) >> 1u);
                pf2_selected_mla_kv_bulk_send_kernel<<<g, 256, 0, cst>>>(
                    *args.comm_mem, mla_base, mla_stride, sb.max_local_pages, sb.seq_gpages_dev,
                    active_keys_dev, num_active, act_rank_idx, act_rank_cnt, rank_stride,
                    k_off, key_cap, sl_arr[j]);
            }
            for (uint32_t j = 0u; j < w; j++) {
                const uint32_t k_off = (w_idx + j) * key_cap;
                const uint32_t g     = pf2_grid(args.comm_mem, (uint64_t(key_cap) + 1ull) >> 1u);
                pf2_selected_mla_kv_bulk_wait_kernel<<<g, 256, 0, cst>>>(
                    *args.comm_mem, num_active, act_rank_idx, act_rank_cnt, rank_stride,
                    k_off, key_cap, out_compact_mla, sl_arr[j]);
            }
            sc_live_mask = 0u;
            ga_live_mask = mask_of_slots(sl_arr, w);
            pf_slot_cur  = (sl_arr[w - 1u] + 1u) & PF_SLOT_MASK;
            w_idx += w;
        }
        return cudaGetLastError() == cudaSuccess;
    }
};

struct RawMxfp8Seg {
    const uint8_t* w_l1  = nullptr;
    const uint8_t* ws_rm = nullptr;
    __nv_bfloat16* out   = nullptr;
    uint32_t       N     = 0u;
};

struct MultiRepackCache {
    bool                   valid    = false;
    uint32_t               K        = 0u;
    uint32_t               num_segs = 0u;
    kimi_v7::Mxfp8MultiSeg segs[kimi_v7::MXFP8_MULTI_MAX_SEGS] = {};
};

struct NextLayerProjCache {
    MultiRepackCache       grp1{};
    MultiRepackCache       grp2{};
    kimi_v7::Mxfp8WeightV7 w_qkvg{};
    kimi_v7::Mxfp8WeightV7 w_fa{};
    kimi_v7::Mxfp8WeightV7 w_fb{};
    kimi_v7::Mxfp8WeightV7 w_qa{};
    kimi_v7::Mxfp8WeightV7 w_g{};
    kimi_v7::Mxfp8WeightV7 w_idx_wk{};
    kimi_v7::Mxfp8WeightV7 w_qb{};
    kimi_v7::Mxfp8WeightV7 w_idx_wq{};
};

struct MlaTile {
    const kimi::LoadedLayer& L;
    uint32_t l;
    uint32_t sub_m;
    uint32_t kv_start_pos;
    uint32_t mla_idx;
    uint32_t sub_tot_kv;
    uint32_t abs_max_m;
    bool use_absorbed_sparse;
};

struct PrefillLayer {
    const kimi::LoadedLayer& L;
    uint32_t l;
    __nv_bfloat16* prefix_ptr{};
    bool pp_mlp_norm_ready = false;
    bool pp_moe_h0_done = false;
    kimi_v7::Mxfp8WeightV7 pp_wv7_dn{};
    bool has_next_layer{};
    bool next_writes{};
    uint32_t next_bank_cnt{};
    __nv_bfloat16* next_prefix_ptr{};
    bool want_tap_here = false;
};

// Per-invocation host state. The workspace owns the device buffers.
struct PrefillChunk {
    PrefillV7Workspace& ws;
    const PrefillV7RunArgs& args;
    const uint32_t* h_tokens;
    uint32_t M;
    uint32_t start_pos;
    bool is_last_chunk;
    bool need_head;
    uint32_t* out_next_token;
#if KIMI_TURBO_PREFILL_DYNK
    uint32_t dynk_rows{};
#endif
    PrefillCollectives collectives{ws, args};

    bool sharded_mla{};
    uint32_t total_kv_len{};
    bool rdma{};
    bool tp6_sharded{};
    bool seq_sp{};
    uint32_t sp_rank{};
    uint32_t my_r0{};
    uint32_t my_rows{};
    __nv_bfloat16* sp_bf16_tmp{};
    uint8_t* sp_fp8_tmp{};
    uint8_t* sp_sc_tmp{};
    bool do_head{};
    uint32_t total_mla_layers{};

    cudaStream_t st{};
    cudaStream_t st_side{};
    bool use_side{};
    bool side_pending{};
    bool opt_split_sh{};
    bool opt_routed_norm{};
    bool opt_sh_comm_ov{};
    bool opt_shared_direct_row{};   // requested: shared FFN reduced onto SP row owners (seq_sp + split shared)
    bool use_shared_direct_row{};   // effective for this chunk (also needs the split ms_in_f32 slab)
    const PrefillReplicaSet* rep{};  // prefill-only replicated TP shards (nullptr when unused this chunk)
    bool use_shared_replica{};      // shared FFN computed on the row owner with every TP shard (no shared wire)
#if KIMI_PREFILL_DOWN_OWNER_ROWS
    bool owner_down_layer{};
#endif
    bool use_router_replica{};      // router on the row owner too, so the MLP all-gather carries MXFP8 only
#if KIMI_PREFILL_DSA_THRESH
    kimi_v7::DsaDispatch dsa_policy = kimi_v7::prefill_dsa_dispatch;
#if KIMI_PREFILL_DSA_THRESH_CHECK
    bool check_dispatch = true;
#endif
    uint8_t* dsa_snapshot{};  // test copy before the all-reduce reuses the attention arena
    bool legacy_dsa = false;  // reference uses each shard's historical local cutoff
#else
    static constexpr auto dsa_policy = kimi_v7::legacy_dsa_dispatch;
#endif
    uint32_t stage1_kv_cap{};
    bool opt_moe_prewht_fc1{};
    bool opt_moe_postwht_4pass{};
    bool opt_moe_rs_overlap{};
    int kda_inter48_ovr{};
    int moe_prewht_ovr{};
    int moe_postwht_ovr{};

    uint32_t pp_M0{};
    uint32_t pp_M1{};
    uint32_t h0_r0{};
    uint32_t my_h0{};
    uint32_t h1_r0{};
    uint32_t my_h1{};
    bool pingpong_active{};
    uint32_t my_pp_rows{};
    uint32_t h_2stage_my_pages{};
    uint32_t h_2stage_my_last_lp{};
    bool h_2stage_meta_ready{};

    size_t ms_slab_bytes{};
    bool has_split_slab{};
    uint8_t* ffn_stage_ptr{};
    size_t ffn_stage_cap{};
    float* moe_tile_ptr{};
    uint32_t moe_tile_rows{};
    float* owner_sh{};
    float* owner_rt{};
    uint8_t* owner_fp8{};
    uint8_t* owner_sc{};
    uint32_t rt_orows{};
    uint32_t moe_rs_max_o_rows{};
    uint32_t moe_rs_my_rows{};
    uint32_t moe_rs_ob_step{};
    bool moe_rs_overlap_chunk_ok{};
#if KIMI_PACKED_PREFILL
    bool paired = false;
    bool packed_experts_ready{};
#endif

    bool print_env_prof{};
    bool want_dsa_stats{};
    PrefillV7Profile* prof{};
    const char* prof_mla_path{};
    uint32_t prof_mla_slabs{};
    // MLA layers that ran a path whose result for a row can depend on the other rows of the chunk (the sharded
    // callback path, union-tiled unabsorbed attention, selected-key MLA with its slab fallback); reported through
    // args.out_row_coupled.
    uint32_t row_coupled_paths{};
    uint64_t prof_mla_u_sum{};
    uint32_t prof_mla_u_cnt{};
    double dummy_ms{};

    PrefillV7Profile env_prof{};
    // Construction records the first profiling event after chunk setup.
    std::optional<StageTimer> tmr{};
    uint32_t bank_cnt = 0u;
#if KIMI_PREFILL_KDA_L2
    uint32_t timed_h1_count = 0;
#endif
    uint32_t kda_idx  = 0u;
    uint32_t mla_idx  = 0u;
    bool               pp_next_preloaded = false;
    NextLayerProjCache pp_proj_cache{};

    void bind_sp_buffers() {
        collectives.sp_ranks = seq_sp ? args.comm_mem->ranks : 1u;
        sp_rank = seq_sp ? args.comm_mem->rank  : 0u;
        my_r0 = seq_sp ? kimi_comm_v5_owner_row_begin(sp_rank, M, collectives.sp_ranks) : 0u;
        my_rows = seq_sp ? kimi_comm_v5_owner_row_count(sp_rank, M, collectives.sp_ranks) : M;
        sp_bf16_tmp = ws.proj_out;
        sp_fp8_tmp = reinterpret_cast<uint8_t*>(ws.ar_out);
        sp_sc_tmp = sp_fp8_tmp + align256(size_t(ws.bank_rows_cap) * KIMI_HIDDEN);
    }

    KimiFastStatus validate_chunk() {
        if (!ws.initialized || !args.layers || args.num_layers == 0u || !args.embed_table || !h_tokens) {
            return KIMI_FAST_ERR_INVALID_ARG;
        }
#if KIMI_TURBO_PREFILL_DYNK
        if (dynk_rows > M) return KIMI_FAST_ERR_INVALID_ARG;
#endif
#if KIMI_PREFILL_SUPERCHUNK
        if (M > ws.cfg.max_chunk_m) {
            if (M > ws.cfg.capacity() || !ws.cfg.superchunk || M % kimi_v7::MOE_V7_MAX_M ||
                args.kda_ckpt_count + 1u != M / kimi_v7::MOE_V7_MAX_M ||
                !args.opt_moe_prewht_fc1 || !args.opt_moe_postwht_4pass) return KIMI_FAST_ERR_INVALID_ARG;
            for (uint32_t i = 0; i < args.kda_ckpt_count; ++i)
                if (args.kda_ckpt_rows[i] != (i + 1u) * kimi_v7::MOE_V7_MAX_M) return KIMI_FAST_ERR_INVALID_ARG;
        } else
#endif
        if (M == 0u || M > ws.cfg.max_chunk_m) return KIMI_FAST_ERR_INVALID_ARG;
        if (args.kda_ckpt_count > PrefillV7RunArgs::kKdaCkptMax ||
            (args.moe_sign_trace && args.num_layers > KIMI_NUM_LAYERS)) {
            return KIMI_FAST_ERR_INVALID_ARG;
        }

        // 64-bit overflow-safe position & capacity check
        sharded_mla = (args.sharded_mla_fn != nullptr);
        const uint64_t end_pos64 = uint64_t(start_pos) + uint64_t(M);
        if (!sharded_mla && end_pos64 > uint64_t(ws.cfg.max_kv_len)) return KIMI_FAST_ERR_OOM;
        total_kv_len = static_cast<uint32_t>(end_pos64);

        // Collective / RDMA / TP6 geometry pre-flight validation (BEFORE any GPU launch!)
        rdma = ws.cfg.rdma_enabled;
        tp6_sharded = ws.cfg.tp6_sharded_moe_dense;
        seq_sp = ws.seq_parallel_bank;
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
        bind_sp_buffers();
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
        do_head = (is_last_chunk && need_head);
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
        total_mla_layers = 0u;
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

        st = args.stream_main;
        st_side = args.stream_side ? args.stream_side : st;
        const bool any_side  = (args.stream_side != nullptr || args.ev_split != nullptr || args.ev_join != nullptr);
        use_side = (args.stream_side != nullptr && args.ev_split != nullptr && args.ev_join != nullptr);
        if (rdma && any_side && !use_side) {
            return KIMI_FAST_ERR_INVALID_ARG;
        }
        side_pending = false;
        return KIMI_FAST_OK;
    }

    void abort_comm() {
        if (rdma) {
            if (args.comm) {
                kimi_comm_v5_inject_error(args.comm, COMM_V5_ERR_STOPPED);
#if KIMI_PACKED_PREFILL
                if (paired) kimi_comm_v5_close_ctrl(args.comm);
#endif
            } else if (args.comm_mem && args.comm_mem->ctl) {
                kimi_comm_v5::host_record_err(args.comm_mem, COMM_V5_ERR_STOPPED);
            }
        }
    }

    void drain_all() {
        abort_comm();
        if (use_side && st_side != st) {
            (void)cudaStreamSynchronize(st_side);
        }
        side_pending = false;
        (void)cudaStreamSynchronize(st);
    }

    KimiFastStatus prepare_attention_layout() {
        opt_split_sh = rdma && tp6_sharded && args.comm_mem->ranks == 6u;
        opt_routed_norm = rdma;
        opt_sh_comm_ov = opt_split_sh && use_side && ws.ev_dr_done != nullptr;
        opt_shared_direct_row = seq_sp && opt_split_sh && (args.opt_shared_direct_row != 0);
        collectives.dsa_owner_merge = rdma && args.comm_mem->ranks >= 2u && (args.opt_dsa_owner_merge != 0);
#if KIMI_PREFILL_DSA_THRESH
        const uint32_t opt_sharded_2stage_min_kv = args.sharded_bulk_kv && args.sharded_bulk_kv->early_two_stage
            ? dsa_policy.two_stage : kimi_v7::legacy_dsa_dispatch.two_stage;
#else
        const uint32_t opt_sharded_2stage_min_kv = 16384u;
#endif
        const uint32_t sh_1stage_cap       = std::min<uint32_t>(ws.sh_tmp_cap, ws.sh_tmp_dsa_cap);
        stage1_kv_cap = std::min(sh_1stage_cap, opt_sharded_2stage_min_kv);
        const bool opt_kda_inter48 = args.opt_kda_inter48 != 0;
        opt_moe_prewht_fc1 = args.opt_moe_prewht_fc1 != 0;
        opt_moe_postwht_4pass = args.opt_moe_postwht_4pass != 0;
        opt_moe_rs_overlap = opt_moe_postwht_4pass;
        kda_inter48_ovr = opt_kda_inter48 ? 1 : 0;
        moe_prewht_ovr = opt_moe_prewht_fc1 ? 1 : 0;
        moe_postwht_ovr = opt_moe_postwht_4pass ? 1 : 0;
        if (rdma && seq_sp && !use_side
#if KIMI_PACKED_PREFILL
            && !paired
#endif
        ) {
            static std::atomic<bool> s_warn_pp_side{false};
            if (!s_warn_pp_side.exchange(true, std::memory_order_acq_rel)) {
                std::fprintf(stderr,
                    "[prefill_v7_bridge] WARNING: ping-pong prefill requires rank-uniform "
                    "(stream_side, ev_split, ev_join); falling back to non-pingpong SP path\n");
            }
        }

        pp_M0 = (M / 2u) & ~255u;
        if (pp_M0 == 0u) pp_M0 = M / 2u;
        pp_M1 = M - pp_M0;
        h0_r0 = (seq_sp && pp_M0 > 0u) ? kimi_comm_v5_owner_row_begin(sp_rank, pp_M0, collectives.sp_ranks) : 0u;
        my_h0 = (seq_sp && pp_M0 > 0u) ? kimi_comm_v5_owner_row_count(sp_rank, pp_M0, collectives.sp_ranks) : 0u;
        h1_r0 = (seq_sp && pp_M1 > 0u) ? kimi_comm_v5_owner_row_begin(sp_rank, pp_M1, collectives.sp_ranks) : 0u;
        my_h1 = (seq_sp && pp_M1 > 0u) ? kimi_comm_v5_owner_row_count(sp_rank, pp_M1, collectives.sp_ranks) : 0u;
        const uint32_t max_h0 = (seq_sp && pp_M0 > 0u) ? kimi_comm_v5_owner_row_count(0u, pp_M0, collectives.sp_ranks) : 0u;
        const uint32_t max_h1 = (seq_sp && pp_M1 > 0u) ? kimi_comm_v5_owner_row_count(0u, pp_M1, collectives.sp_ranks) : 0u;
        pingpong_active =
            seq_sp && use_side && (collectives.sp_ranks >= 2u) &&
            (M >= 512u) && (pp_M0 > 0u) && (pp_M1 > 0u) &&
            ((max_h0 + max_h1) <= ws.bank_rows_cap) &&
            (ws.sp_bf16_buf != nullptr) && (ws.sp_fp8_buf != nullptr) && (ws.sp_sc_buf != nullptr) &&
            (ws.ev_pp_a != nullptr) && (ws.ev_pp_b != nullptr) && (ws.ev_pp_c != nullptr);
        my_pp_rows = my_h0 + my_h1;
        if (pingpong_active) {
            sp_bf16_tmp = ws.sp_bf16_buf;
            sp_fp8_tmp  = ws.sp_fp8_buf;
            sp_sc_tmp   = ws.sp_sc_buf;
        }

        // Pre-fetch this rank's owned page count & last logical page ONCE per chunk for >64K 2-stage path!
        h_2stage_my_pages = 0u;
        h_2stage_my_last_lp = 0u;
        h_2stage_meta_ready = false;
        if (sharded_mla && rdma &&
            args.sharded_bulk_kv != nullptr &&
            args.sharded_bulk_kv->rank_own_cnts_dev != nullptr &&
            args.sharded_bulk_kv->rank_lps_dev != nullptr &&
            args.sharded_bulk_kv->max_own_stride > 0u &&
            total_kv_len > stage1_kv_cap &&
            total_kv_len <= ws.cfg.max_kv_len &&
            total_kv_len <= ws.su_sc.max_kv_len) {
#if KIMI_DSA_PERSIST_BOUNDS
            if (args.sharded_bulk_kv->bounds) {
                h_2stage_my_pages = args.sharded_bulk_kv->local_pages;
                h_2stage_my_last_lp = args.sharded_bulk_kv->last_lp;
                h_2stage_meta_ready = true;
                return KIMI_FAST_OK;
            }
#endif
            const uint32_t me = args.comm_mem->rank;
            if (cudaMemcpyAsync(&h_2stage_my_pages,
                                args.sharded_bulk_kv->rank_own_cnts_dev + me,
                                sizeof(uint32_t), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
                cudaStreamSynchronize(st) != cudaSuccess) {
                drain_all();
                return KIMI_FAST_ERR_CUDA;
            }
            if (h_2stage_my_pages > args.sharded_bulk_kv->max_own_pages ||
                h_2stage_my_pages > args.sharded_bulk_kv->max_own_stride) {
                drain_all();
                return KIMI_FAST_ERR_INVALID_ARG;
            }
            if (h_2stage_my_pages > 0u) {
                if (cudaMemcpyAsync(&h_2stage_my_last_lp,
                                    args.sharded_bulk_kv->rank_lps_dev +
                                        uint64_t(me) * args.sharded_bulk_kv->max_own_stride +
                                        (h_2stage_my_pages - 1u),
                                    sizeof(uint32_t), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
                    cudaStreamSynchronize(st) != cudaSuccess) {
                    drain_all();
                    return KIMI_FAST_ERR_CUDA;
                }
            }
            h_2stage_meta_ready = true;
        }
        return KIMI_FAST_OK;
    }

    void start_profiling() {
        print_env_prof = false;
        want_dsa_stats = (args.prof && args.prof->enabled);
        prof = want_dsa_stats ? args.prof : nullptr;
        if (!prof && M >= 512u && (!rdma || args.comm_mem->rank == 0u)) {
            const char* env_p = std::getenv("KIMI_FAST_PREFILL_PROFILE");
            auto is_prof_all = [](const char* s) -> bool {
                if (!s || !s[0]) return false;
                if (std::strcmp(s, "2") == 0) return true;
                return (s[0] == 'a' || s[0] == 'A') &&
                       (s[1] == 'l' || s[1] == 'L') &&
                       (s[2] == 'l' || s[2] == 'L') &&
                       (s[3] == '\0');
            };
            if (env_p && is_prof_all(env_p)) {
                env_prof.enabled = true;
                prof = &env_prof;
                print_env_prof = true;
            } else if (env_p && std::strcmp(env_p, "1") == 0) {
                static std::atomic<bool> s_env_prof_once{false};
                if (!s_env_prof_once.exchange(true, std::memory_order_acq_rel)) {
                    env_prof.enabled = true;
                    prof = &env_prof;
                    print_env_prof = true;
                }
            }
        }
        prof_mla_path = "none";
        prof_mla_slabs = 0u;
        prof_mla_u_sum = 0ull;
        prof_mla_u_cnt = 0u;
        tmr.emplace(prof != nullptr, st);
        dummy_ms = 0.0;
    }

    // Router replica scratch inside one r_scr region: [own_rows, 896] FP32 logits (fallback kernel) followed by
    // rank-major [ranks, own_rows, 16] candidates.
    size_t router_replica_scr_bytes(uint32_t own_rows) const {
        return align256(size_t(own_rows) * KIMI_EXPERTS * sizeof(float)) +
               size_t(collectives.sp_ranks) * own_rows * KIMI_TOP_K * sizeof(kimi::RouterCand);
    }

    // Rank-uniform: the replica set is built in lockstep at boot and every other input is derived from M.
    void select_replicas() {
        rep = nullptr;
        use_shared_replica = false;
        use_router_replica = false;
        const PrefillReplicaSet* r = ws.replicas;
        if (!r || !r->shared || !use_shared_direct_row || !tp6_sharded || !rdma ||
            r->ranks != args.comm_mem->ranks || collectives.sp_ranks != r->ranks) {
            return;
        }
        auto region_fits = [&](uint32_t region_rows) -> bool {
            const uint32_t max_o = kimi_comm_v5_owner_row_count(0u, region_rows, collectives.sp_ranks);
            return router_replica_scr_bytes(max_o) <= size_t(region_rows) * KIMI_EXPERTS * sizeof(float);
        };
        rep = r;
        use_shared_replica = true;
        use_router_replica = r->router && args.dr_desc != nullptr &&
                             (pingpong_active ? (region_fits(pp_M0) && region_fits(pp_M1)) : region_fits(M));
    }

    const PrefillReplicaLayer* sh_rep(const kimi::LoadedLayer& L, uint32_t l) const {
        if (!use_shared_replica || L.is_dense_ffn || !L.shared_gate_k2 || l >= KIMI_NUM_LAYERS) return nullptr;
        const PrefillReplicaLayer& R = rep->layers[l];
        for (uint32_t r = 0u; r < rep->ranks; r++) {
            if (!R.shared_k2[r]) return nullptr;
        }
        return &R;
    }

    const PrefillReplicaLayer* rt_rep(const kimi::LoadedLayer& L, uint32_t l) const {
        const PrefillReplicaLayer* R = use_router_replica ? sh_rep(L, l) : nullptr;
        if (!R) return nullptr;
        for (uint32_t r = 0u; r < rep->ranks; r++) {
            if (!R->router_w[r] || !R->router_bias[r] || R->router_cnt[r] == 0u) return nullptr;
        }
        return R;
    }

    // Full shared FFN on `rows` owner rows: TP shards 0..ranks-1 folded in rank order into the row-owned FP32
    // output, bit-identical to the row-owner reduce of the six TP partials.
    bool run_shared_replica(const PrefillReplicaLayer& R, const __nv_bfloat16* x_own, uint32_t rows,
                            float* out_own, cudaStream_t cst) {
        for (uint32_t r = 0u; r < rep->ranks && rows > 0u; r++) {
            const uint8_t* b = R.shared_k2[r];
            if (!kimi_v7::launch_shared_k2_prefill_v7_fold(
                    x_own, b, b + REP_SH_CODES_BYTES, b + 2u * REP_SH_CODES_BYTES,
                    reinterpret_cast<const __half*>(b + 3u * REP_SH_CODES_BYTES),
                    out_own, rows, r == 0u, ws.shk2_sc, cst)) {
                return false;
            }
        }
        return true;
    }

    // Router for one row region (full M or one ping-pong half): every TP shard's candidates on the owner rows,
    // then the owner merge writes the region's [region_rows, 16] candidate rows (sentinels outside the owner
    // rows) for the down/router all-gather.
    bool run_router_replica(const PrefillReplicaLayer& R, const __nv_bfloat16* x_own, uint32_t own_rows,
                            uint32_t own_off, uint32_t region_rows, kimi::RouterCand* out_cands,
                            float* scr, cudaStream_t cst) {
        auto* cands = reinterpret_cast<kimi::RouterCand*>(
            reinterpret_cast<uint8_t*>(scr) + align256(size_t(own_rows) * KIMI_EXPERTS * sizeof(float)));
        kimi_v7::RouterShardsV7 tab{};
        for (uint32_t r = 0u; r < rep->ranks; r++) {
            tab.w[r]      = R.router_w[r];
            tab.bias[r]   = R.router_bias[r];
            tab.offset[r] = R.router_off[r];
            tab.count[r]  = R.router_cnt[r];
        }
        if (own_rows > 0u &&
            !kimi_v7::launch_router_bf16_tc_local_multi_prefill_v7(x_own, tab, rep->ranks, cands, scr, own_rows, cst)) {
            return false;
        }
        return kimi_comm_v5_router_owner_merge(
                   args.dr_desc, rep->ranks, reinterpret_cast<const CommV5RouterCand*>(cands), own_rows, own_off,
                   reinterpret_cast<CommV5RouterCand*>(out_cands), region_rows, cst) != 0;
    }

    // Row-owner BF16 MLP input of one SP partition (half 0 = H0 or full M, half 1 = H1). Router-replica layers
    // keep only the owner rows, packed [H0 owner rows | H1 owner rows] at the start of ws.norm_bf16, so the
    // replicated shared FFN covers both halves in one launch sequence; otherwise rows sit at gathered positions.
    __nv_bfloat16* own_x(bool rt_local, uint32_t half) const {
        if (!pingpong_active) return ws.norm_bf16 + uint64_t(my_r0) * KIMI_HIDDEN;
        if (rt_local) return ws.norm_bf16 + uint64_t((half == 0u) ? 0u : my_h0) * KIMI_HIDDEN;
        return ws.norm_bf16 + uint64_t((half == 0u) ? h0_r0 : (pp_M0 + h1_r0)) * KIMI_HIDDEN;
    }

    void prepare_ffn_workspace() {
        collectives.col_desc = make_tp6_col_slice_desc(rdma ? args.comm_mem->ranks : 1u);
        collectives.my_up_cols = rdma ? collectives.col_desc.col_cnts[args.comm_mem->rank] : KIMI_HIDDEN;
        const uint32_t max_up_cols = rdma ? collectives.col_desc.col_cnts[0] : KIMI_HIDDEN;
#if KIMI_PREFILL_SUPERCHUNK
        ms_slab_bytes = size_t(ws.arena_rows) * kimi::KIMI_MOE_SHARED_COLS * sizeof(float);
#else
        ms_slab_bytes = size_t(ws.cfg.max_chunk_m) * kimi::KIMI_MOE_SHARED_COLS * 4ull;
#endif
        const size_t stage_bytes   = tp6_sharded ? align256(6ull * 1024ull * 1024ull) : align256(27ull * 1024ull * 1024ull);

        // Direct-row shared owner rows: max over ranks (admission, rank-uniform) and this rank (carving).
        const uint32_t sp = collectives.sp_ranks;
        const uint32_t sh_direct_max_rows = !opt_shared_direct_row ? 0u : (pingpong_active
            ? (kimi_comm_v5_owner_row_count(0u, pp_M0, sp) + kimi_comm_v5_owner_row_count(0u, pp_M1, sp))
            : kimi_comm_v5_owner_row_count(0u, M, sp));
        const uint32_t sh_direct_my_rows = !opt_shared_direct_row ? 0u : (pingpong_active ? my_pp_rows : my_rows);

        auto calc_upper_need = [&](uint32_t rows, uint32_t cols_u, uint32_t sh_rows_direct) -> size_t {
            if (!rdma) return 0ull;
            uint32_t rk = args.comm_mem->ranks;
            size_t s = 0ull;
            if (opt_shared_direct_row) {
                s += align256(size_t(sh_rows_direct) * KIMI_HIDDEN * 4ull);
            } else if (opt_split_sh || opt_routed_norm) {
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
        size_t seq_upper_cap = calc_upper_need(M, max_up_cols, sh_direct_max_rows);
        has_split_slab = rdma && (opt_split_sh || opt_routed_norm) &&
                                    (ms_slab_bytes >= stage_bytes + seq_upper_cap + align256(128ull * KIMI_ROUTED_HIDDEN * 4ull));
        use_shared_direct_row = opt_shared_direct_row && has_split_slab;
        select_replicas();
        start_profiling();

        ffn_stage_ptr = has_split_slab ? ms_base : reinterpret_cast<uint8_t*>(ws.ms_in_f32);
        ffn_stage_cap = has_split_slab ? stage_bytes : ms_slab_bytes;

        size_t upper_used = has_split_slab ? calc_upper_need(M, collectives.my_up_cols, sh_direct_my_rows) : 0ull;
        size_t tile_bytes = (has_split_slab && (ms_slab_bytes > stage_bytes + upper_used))
            ? (ms_slab_bytes - stage_bytes - upper_used) : 0ull;
        moe_tile_ptr = (tile_bytes >= 128ull * KIMI_ROUTED_HIDDEN * 4ull)
            ? reinterpret_cast<float*>(ms_base + stage_bytes) : (has_split_slab ? nullptr : ws.ms_in_f32);
        moe_tile_rows = (moe_tile_ptr == ws.ms_in_f32)
            ? static_cast<uint32_t>(ms_slab_bytes / (KIMI_ROUTED_HIDDEN * 4ull))
            : static_cast<uint32_t>(tile_bytes / (KIMI_ROUTED_HIDDEN * 4ull));

        owner_sh = nullptr;
        owner_rt = nullptr;
        owner_fp8 = nullptr;
        owner_sc = nullptr;
        rt_orows = 0u;

        if (has_split_slab && upper_used > 0ull) {
            uint8_t* up_cur = ms_base + (ms_slab_bytes - upper_used);
            auto take_up = [&](size_t b) -> uint8_t* {
                uint8_t* p = up_cur;
                up_cur += align256(b);
                return p;
            };
            uint32_t rk = args.comm_mem->ranks;
            if (use_shared_direct_row) {
                // Row-owned [sh_direct_my_rows, KIMI_HIDDEN] FP32 (ping-pong: H0 owner rows, then H1).
                if (sh_direct_my_rows > 0u) {
                    owner_sh = reinterpret_cast<float*>(take_up(size_t(sh_direct_my_rows) * KIMI_HIDDEN * 4ull));
                }
            } else if (opt_split_sh || opt_routed_norm) {
                owner_sh = reinterpret_cast<float*>(take_up(size_t(M) * collectives.my_up_cols * 4ull));
            }
            if (opt_routed_norm) {
                rt_orows  = (M + rk - 1u) / rk + 16u;
                owner_rt  = reinterpret_cast<float*>(take_up(size_t(rt_orows) * KIMI_ROUTED_HIDDEN * 4ull));
                owner_fp8 = take_up(size_t(rt_orows) * KIMI_ROUTED_HIDDEN);
                owner_sc  = take_up(size_t(rt_orows) * (KIMI_ROUTED_HIDDEN / 32u));
            }
        }

        // Order-X single-stream MoE Down / row-col ReduceScatter overlap eligibility (rank-uniform across cluster)
        moe_rs_max_o_rows = 0u;
        moe_rs_my_rows = 0u;
        moe_rs_ob_step = 0u;
        moe_rs_overlap_chunk_ok = false;
        if (opt_moe_rs_overlap && rdma && has_split_slab && opt_routed_norm &&
            args.comm_mem != nullptr &&
            args.comm_mem->ranks >= 2u && args.comm_mem->ranks <= COMM_V5_MAX_RANKS &&
            args.comm_mem->rank < args.comm_mem->ranks &&
            ws.moe_f32 != nullptr && ws.routed_fp8 != nullptr && ws.routed_sc != nullptr &&
            owner_rt != nullptr && owner_fp8 != nullptr && owner_sc != nullptr) {
            int moe_scatter_mode = -1;
            const uint32_t moe_ob_step = kimi_v7::moe_prefill_v7_query_down_ob_step(M, &moe_scatter_mode, moe_postwht_ovr);
            const bool postwht_step8 = (moe_scatter_mode == 3 && moe_ob_step == 8u && opt_moe_postwht_4pass);
            if ((moe_scatter_mode == 2 || moe_scatter_mode == 3) &&
                moe_ob_step > 0u && ((28u % moe_ob_step) == 0u || postwht_step8)) {
                const uint32_t moe_n_passes = postwht_step8 ? 4u : (28u / moe_ob_step);
                const uint32_t rk           = args.comm_mem->ranks;
                const uint32_t my_rank      = args.comm_mem->rank;
                moe_rs_max_o_rows           = kimi_comm_v5_owner_row_count(0u, M, rk);
                moe_rs_my_rows              = kimi_comm_v5_owner_row_count(my_rank, M, rk);
                const uint64_t slice_peer_b = uint64_t(moe_rs_max_o_rows) * uint64_t(moe_ob_step * 128u) * 4ull;
                const uint64_t ag_peer_b    = uint64_t(moe_rs_max_o_rows) *
                                              uint64_t(KIMI_ROUTED_HIDDEN + (KIMI_ROUTED_HIDDEN / 32u));
                if (moe_n_passes >= 2u &&
                    moe_rs_max_o_rows > 0u &&
                    moe_rs_max_o_rows <= rt_orows &&
                    slice_peer_b <= uint64_t(args.comm_mem->prefill_peer_bytes) &&
                    ag_peer_b    <= uint64_t(args.comm_mem->prefill_peer_bytes)) {
                    moe_rs_ob_step          = moe_ob_step;
                    moe_rs_overlap_chunk_ok = true;
                }
            }
        }
    }

    KimiFastStatus gather_embeddings() {
#if KIMI_PREFILL_SKIP_PLACEHOLDER_ROWS_CHECK
        static_assert(uint64_t(kimi_v7::MOE_V7_MAX_M) * KIMI_NUM_LAYERS *
                      (KIMI_ROUTED_HIDDEN / 2 + 2 * KIMI_TOP_K) <= UINT32_MAX);
        if (rdma && cudaMemsetAsync(ws.router_check, 0, sizeof(*ws.router_check), st) != cudaSuccess)
            return fail_cuda("router_check_reset", 0);
#endif
        // 1. Copy prompt tokens to device and gather embeddings into ws.bank[0]
        if (cudaMemcpyAsync(ws.d_toks, h_tokens, size_t(M) * sizeof(uint32_t), cudaMemcpyHostToDevice, st) != cudaSuccess) {
            drain_all();
            return KIMI_FAST_ERR_CUDA;
        }
        tmr->record(prof ? prof->ms_embed : dummy_ms, [&]() {
            if (pingpong_active) {
                if (my_h0 > 0u) {
                    kimi::launch_embed_gather(args.embed_table, ws.bank[0], nullptr, ws.d_toks + h0_r0, my_h0, st);
                }
                if (my_h1 > 0u) {
                    kimi::launch_embed_gather(args.embed_table, ws.bank[0] + uint64_t(my_h0) * KIMI_HIDDEN,
                                              nullptr, ws.d_toks + pp_M0 + h1_r0, my_h1, st);
                }
            } else if (seq_sp) {
                if (my_rows > 0u) {
                    kimi::launch_embed_gather(args.embed_table, ws.bank[0], nullptr, ws.d_toks + my_r0, my_rows, st);
                }
            } else {
                kimi::launch_embed_gather(args.embed_table, ws.bank[0], nullptr, ws.d_toks, M, st);
            }
        });
#if KIMI_VISION
        if (args.vision_inject.num_embeds > 0u) {
            kimi::vision::ChunkInjectLayout vlay{};
            vlay.pingpong_active = pingpong_active;
            vlay.seq_sp          = seq_sp;
            vlay.pp_M0           = pp_M0;
            vlay.h0_r0           = h0_r0;
            vlay.my_h0           = my_h0;
            vlay.h1_r0           = h1_r0;
            vlay.my_h1           = my_h1;
            vlay.my_r0           = my_r0;
            vlay.my_rows         = my_rows;
            const bool is_src_rank = !rdma || (args.comm_mem && args.comm_mem->rank == 0u);
            kimi::vision::ChunkInjectPlan local_plan{};
            auto& vplan = args.vision_inject.scratch ? *args.vision_inject.scratch : local_plan;
            if (!kimi::vision::plan_chunk_injection(h_tokens, M, start_pos, args.vision_inject,
                                                    vlay, is_src_rank, vplan)) {
                if (rdma && args.comm) kimi_comm_v5_inject_error(args.comm, COMM_V5_ERR_STOPPED);
                drain_all();
                return KIMI_FAST_ERR_INVALID_ARG;
            }
            if (vplan.chunk_count > 0u) {
                if (!ws.d_vision_dst_rows || vplan.chunk_count > ws.vision_rows_cap()) {
                    if (rdma && args.comm) kimi_comm_v5_inject_error(args.comm, COMM_V5_ERR_STOPPED);
                    drain_all();
                    return KIMI_FAST_ERR_INVALID_ARG;
                }
                if (cudaMemcpyAsync(ws.d_vision_dst_rows, vplan.dst_bank_rows.data(),
                                    size_t(vplan.chunk_count) * sizeof(int32_t),
                                    cudaMemcpyHostToDevice, st) != cudaSuccess ||
                    cudaStreamSynchronize(st) != cudaSuccess) {
                    (void)cudaStreamSynchronize(st);
                    if (rdma && args.comm) kimi_comm_v5_inject_error(args.comm, COMM_V5_ERR_STOPPED);
                    drain_all();
                    return KIMI_FAST_ERR_CUDA;
                }
                const __nv_bfloat16* chunk_src_r0 = is_src_rank
                    ? (static_cast<const __nv_bfloat16*>(args.vision_inject.d_embeds_r0) +
                       uint64_t(vplan.first_embed_idx) * KIMI_HIDDEN)
                    : nullptr;
                tmr->record(prof ? prof->ms_embed : dummy_ms, [&]() {
                    if (rdma) {
                        (void)collectives.bcast_vision_inject_rows(
                            chunk_src_r0, ws.bank[0], ws.d_vision_dst_rows, vplan.chunk_count, st);
                    } else {
                        vision_overwrite_rows_bf16_kernel<<<vplan.chunk_count, 256u, 0, st>>>(
                            chunk_src_r0, ws.bank[0], ws.d_vision_dst_rows, vplan.chunk_count, KIMI_HIDDEN);
                    }
                });
                if (cudaGetLastError() != cudaSuccess) return fail_cuda("vision_inject", 0u);
            }
        }
#endif
        return KIMI_FAST_OK;
    }

    bool run_mxfp8_gemm(const uint8_t* xq, const uint8_t* xs,
                        const uint8_t* w, const uint8_t* s,
                        __nv_bfloat16* out, uint32_t m_rows, uint32_t N, uint32_t K,
                        uint8_t* stage_ptr, size_t stage_cap) {
        if (args.weights_v7_repacked) {
            if (!w || !s || (N & 7u) != 0u || (K & 63u) != 0u) return false;
            kimi_v7::Mxfp8WeightV7 wv7{};
            wv7.N   = N;
            wv7.K   = K;
            wv7.d_w = const_cast<uint2*>(reinterpret_cast<const uint2*>(w));
            wv7.d_s = const_cast<uint16_t*>(reinterpret_cast<const uint16_t*>(s));
            return kimi_v7::launch_dense_mxfp8_prefill_v7(xq, xs, wv7, out, m_rows, st);
        }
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
        return kimi::launch_mxfp8_prefill_gemm(xq, xs, w, s, out, m_rows, N, K, st);
    }

    KimiFastStatus fail_cuda(const char* where, uint32_t layer) {
        cudaError_t ce = cudaGetLastError();
        drain_all();
        std::fprintf(stderr, "[prefill_v7_bridge] CUDA failure at %s (layer=%u M=%u start=%u): %s\n",
                     where, layer, M, start_pos, cudaGetErrorString(ce));
        return KIMI_FAST_ERR_CUDA;
    }

    // Outcome of try_repack_single. kNoStage: the stage cannot hold this tensor (missing, too small or misaligned
    // stage, unsupported shape); nothing was launched and the caller runs its materialized fallback. kFailed: the
    // repack itself failed (a bad compressed key or a failed launch; compressed failures are latched by their hook);
    // the caller must propagate the failure and must not fall back.
    enum class StageRepack : uint8_t { kNoStage, kReady, kFailed };

    StageRepack try_repack_single(const uint8_t* w, const uint8_t* s,
                                  uint32_t N, uint32_t K,
                                  uint8_t* stage_ptr, size_t stage_cap,
                                  kimi_v7::Mxfp8WeightV7& out_w,
                                  size_t* out_used) {
        out_w = {};
        if (out_used) *out_used = 0u;
        if (args.weights_v7_repacked) {
            if (!w || !s || (N & 7u) != 0u || (K & 63u) != 0u) return StageRepack::kNoStage;
            out_w.N   = N;
            out_w.K   = K;
            out_w.d_w = const_cast<uint2*>(reinterpret_cast<const uint2*>(w));
            out_w.d_s = const_cast<uint16_t*>(reinterpret_cast<const uint16_t*>(s));
            return StageRepack::kReady;
        }
        if (!w || !s || !stage_ptr || (N & 7u) != 0u || (K & 63u) != 0u ||
            ((reinterpret_cast<uintptr_t>(w) & 15u) != 0u) ||
            ((reinterpret_cast<uintptr_t>(stage_ptr) & 15u) != 0u)) {
            return StageRepack::kNoStage;
        }
        size_t wb = align256(size_t(N) * size_t(K));
        size_t sb = align256((size_t(N) * size_t(K)) >> 5u);
        if (stage_cap < wb + sb) return StageRepack::kNoStage;
        out_w.N   = N;
        out_w.K   = K;
        out_w.d_w = reinterpret_cast<uint2*>(stage_ptr);
        out_w.d_s = reinterpret_cast<uint16_t*>(stage_ptr + wb);
        if (!kimi_v7::launch_repack_mxfp8_v7(w, s, out_w, st)) {
            out_w = {};
            std::fprintf(stderr, "[prefill_v7_bridge] weight repack failed (N=%u K=%u)\n", N, K);
            return StageRepack::kFailed;
        }
        if (out_used) *out_used = wb + sb;
        return StageRepack::kReady;
    }

    bool try_run_mxfp8_multi(const uint8_t* xq, const uint8_t* xs,
                             const RawMxfp8Seg* rsegs, uint32_t num_segs,
                             uint32_t m_rows, uint32_t K,
                             uint8_t* stage_ptr, size_t stage_cap,
                             MultiRepackCache* out_cache,
                             size_t* out_used,
                             bool& out_launch_ok) {
        out_launch_ok = true;
        if (out_used) *out_used = 0u;
        if (out_cache) out_cache->valid = false;
        if (args.weights_v7_repacked) {
            if (num_segs == 0u || num_segs > kimi_v7::MXFP8_MULTI_MAX_SEGS ||
                (K & 63u) != 0u || ((reinterpret_cast<uintptr_t>(xq) & 15u) != 0u)) {
                return false;
            }
            kimi_v7::Mxfp8MultiSeg gem[kimi_v7::MXFP8_MULTI_MAX_SEGS];
            for (uint32_t s = 0u; s < num_segs; s++) {
                if (!rsegs[s].w_l1 || !rsegs[s].ws_rm || !rsegs[s].out ||
                    rsegs[s].N == 0u || (rsegs[s].N & 7u) != 0u ||
                    ((reinterpret_cast<uintptr_t>(rsegs[s].w_l1)  & 15u) != 0u) ||
                    ((reinterpret_cast<uintptr_t>(rsegs[s].ws_rm) & 15u) != 0u) ||
                    ((reinterpret_cast<uintptr_t>(rsegs[s].out)   & 3u)  != 0u)) {
                    return false;
                }
                gem[s] = {
                    reinterpret_cast<const uint2*>(rsegs[s].w_l1),
                    reinterpret_cast<const uint16_t*>(rsegs[s].ws_rm),
                    rsegs[s].out,
                    rsegs[s].N
                };
            }
            if (!kimi_v7::launch_dense_mxfp8_multi_v7(xq, xs, gem, num_segs, m_rows, K, st)) {
                out_launch_ok = false;
                return true;
            }
            if (out_cache) {
                out_cache->valid    = true;
                out_cache->K        = K;
                out_cache->num_segs = num_segs;
                for (uint32_t s = 0u; s < num_segs; s++) out_cache->segs[s] = gem[s];
            }
            return true;
        }
        if (m_rows < 256u || !stage_ptr ||
            num_segs == 0u || num_segs > kimi_v7::MXFP8_MULTI_MAX_SEGS ||
            (K & 63u) != 0u || ((reinterpret_cast<uintptr_t>(xq) & 15u) != 0u)) {
            return false;
        }
        size_t need = 0u;
        for (uint32_t s = 0u; s < num_segs; s++) {
            if (!rsegs[s].w_l1 || !rsegs[s].ws_rm || !rsegs[s].out ||
                rsegs[s].N == 0u || (rsegs[s].N & 7u) != 0u ||
                ((reinterpret_cast<uintptr_t>(rsegs[s].out) & 3u) != 0u)) {
                return false;
            }
            need += align256(size_t(rsegs[s].N) * size_t(K));
            need += align256((size_t(rsegs[s].N) * size_t(K)) >> 5u);
        }
        if (stage_cap < need) return false;
        // Compressed segments (default-mode Z2B, --turbo W4 / W6) are rebuilt straight into the stage by the repack
        // (kimi::fused_repack_v7): no decode scratch is involved, so any set that fits the stage runs here.

        kimi_v7::Mxfp8RepackSeg rep[kimi_v7::MXFP8_MULTI_MAX_SEGS];
        kimi_v7::Mxfp8MultiSeg  gem[kimi_v7::MXFP8_MULTI_MAX_SEGS];
        size_t cur_off = 0u;
        for (uint32_t s = 0u; s < num_segs; s++) {
            size_t wb = align256(size_t(rsegs[s].N) * size_t(K));
            size_t sb = align256((size_t(rsegs[s].N) * size_t(K)) >> 5u);
            uint2*    dw = reinterpret_cast<uint2*>(stage_ptr + cur_off);
            uint16_t* ds = reinterpret_cast<uint16_t*>(stage_ptr + cur_off + wb);
            cur_off += wb + sb;
            rep[s] = {rsegs[s].w_l1, rsegs[s].ws_rm, dw, ds, rsegs[s].N};
            gem[s] = {dw, ds, rsegs[s].out, rsegs[s].N};
        }
        if (!kimi_v7::launch_repack_mxfp8_multi_v7(rep, num_segs, K, st) ||
            !kimi_v7::launch_dense_mxfp8_multi_v7(xq, xs, gem, num_segs, m_rows, K, st)) {
            out_launch_ok = false;
            return true;
        }
        if (out_used) *out_used = cur_off;
        if (out_cache) {
            out_cache->valid    = true;
            out_cache->K        = K;
            out_cache->num_segs = num_segs;
            for (uint32_t s = 0u; s < num_segs; s++) out_cache->segs[s] = gem[s];
        }
        return true;
    }

    bool run_mxfp8_multi_cached(const uint8_t* xq, const uint8_t* xs,
                                const MultiRepackCache& cache,
                                __nv_bfloat16* const* outs,
                                uint32_t m_rows) {
        kimi_v7::Mxfp8MultiSeg gem[kimi_v7::MXFP8_MULTI_MAX_SEGS];
        for (uint32_t s = 0u; s < cache.num_segs; s++) {
            gem[s]     = cache.segs[s];
            gem[s].out = outs[s];
        }
        return kimi_v7::launch_dense_mxfp8_multi_v7(xq, xs, gem, cache.num_segs, m_rows, cache.K, st);
    }

    void compute_mla_dispatch(const kimi::LoadedLayer& L, uint32_t kv_start_pos, uint32_t full_m,
                              bool& need_dsa, bool& use_sharded_bulk, bool& use_sharded_2stage) {
        const uint32_t sub_tot_kv = kv_start_pos + full_m;
        need_dsa = (sub_tot_kv > KIMI_IDX_KEEP);
        auto can_bulk = [&](uint32_t cap) {
            return sharded_mla && args.sharded_bulk_kv && args.sharded_bulk_kv->layer_view_fn &&
                   args.sharded_bulk_kv->commit_fn && ws.sh_tmp_mla && ws.sh_tmp_dsa &&
                   sub_tot_kv <= cap && sub_tot_kv <= ws.cfg.max_kv_len && rdma &&
                   args.comm_mem->prefill_peer_bytes >= 256u * 1408u;
        };
        use_sharded_bulk = can_bulk(stage1_kv_cap);
        const uint32_t max_local_dsa_pages =
            static_cast<uint32_t>((size_t(ws.sh_tmp_cap) * 576ull) / (size_t(KIMI_IDX_DIM) * 256ull));
        use_sharded_2stage =
            !use_sharded_bulk &&

            h_2stage_meta_ready &&
            sharded_mla &&
            (args.sharded_bulk_kv != nullptr) &&
            (args.sharded_bulk_kv->layer_view_fn != nullptr) &&
            (args.sharded_bulk_kv->commit_fn != nullptr) &&
            (args.sharded_bulk_kv->seq_gpages_dev != nullptr) &&
            (args.sharded_bulk_kv->rank_lps_dev != nullptr) &&
            (args.sharded_bulk_kv->rank_own_cnts_dev != nullptr) &&
            (args.sharded_bulk_kv->max_own_stride >= args.sharded_bulk_kv->max_own_pages) &&
            (args.sharded_bulk_kv->max_own_pages <= max_local_dsa_pages) &&
            (args.sharded_bulk_kv->max_own_pages <= ws.dsa_sc.max_pages) &&
            (size_t(args.sharded_bulk_kv->max_own_pages) * sizeof(kimi_v7::DsaPageBoundsV7) <= ws.dsa_bounds_bytes) &&
            (ws.sh_tmp_mla != nullptr) &&
            (ws.sh_tmp_dsa != nullptr) &&
            (ws.sh_tmp_cap >= 4096u) &&
            (ws.sh_tmp_dsa_cap >= 4096u) &&
            (full_m <= ws.sh_tmp_cap) &&
            (full_m <= ws.sh_tmp_dsa_cap) &&
            (kv_start_pos >= KIMI_IDX_KEEP) &&
            (sub_tot_kv > stage1_kv_cap) &&
            (sub_tot_kv <= ws.cfg.max_kv_len) &&
            (sub_tot_kv <= ws.su_sc.max_kv_len) &&
            (L.w_idx_wk != nullptr && L.idx_knorm_w != nullptr && L.idx_knorm_b != nullptr) &&
            rdma &&
            (args.comm_mem->ranks >= 2u && args.comm_mem->ranks <= COMM_V5_MAX_RANKS) &&
            (args.comm_mem->prefill_peer_bytes >= KIMI_IDX_KEEP * 8u) &&
            (args.comm_mem->prefill_peer_bytes >= 256u * 1408u);
#if KIMI_PREFILL_DSA_THRESH
        // The TC scorer masks by logical position in both layouts. Every global
        // winner is in its owner's first 2048 under the same (score, position) order.
        // A later split may use the complete table on the one-stage gather: unpack
        // masks pos >= prefix_len, and the append writes every new contiguous row.
        // Preserve the historical callback whenever the full two-stage path is ineligible.
        if (use_sharded_2stage && !legacy_dsa && sub_tot_kv <= dsa_policy.two_stage &&
            sub_tot_kv <= ws.sh_tmp_cap && sub_tot_kv <= ws.sh_tmp_dsa_cap
#if KIMI_PACKED_PREFILL
            && !paired
#endif
#if KIMI_DSA_PERSIST_BOUNDS
            && !(args.sharded_bulk_kv->bounds && args.sharded_bulk_kv->bounds->selected_gather)
#endif
            ) {
            use_sharded_2stage = false;
            use_sharded_bulk = true;
        }
        if (args.sharded_bulk_kv && args.sharded_bulk_kv->early_two_stage && !use_sharded_2stage &&
            can_bulk(std::min({kimi_v7::legacy_dsa_dispatch.two_stage, ws.sh_tmp_cap, ws.sh_tmp_dsa_cap})))
            use_sharded_bulk = true;
#endif
    }

    bool run_kda_input_projs(const kimi::LoadedLayer& L, uint32_t r0, uint32_t sub_m,
                             uint8_t* stage_ptr, size_t stage_cap,
                             NextLayerProjCache* cache, bool use_cache) {
        const uint8_t* n_fp8 = ws.norm_fp8 + uint64_t(r0) * KIMI_HIDDEN;
        const uint8_t* n_sc  = ws.norm_sc  + uint64_t(r0) * (KIMI_HIDDEN / 32u);
        __nv_bfloat16* q_o   = ws.q_raw    + uint64_t(r0) * 2048ull;
        __nv_bfloat16* k_o   = ws.k_raw    + uint64_t(r0) * 2048ull;
        __nv_bfloat16* v_o   = ws.v_raw    + uint64_t(r0) * 2048ull;
        __nv_bfloat16* g_o   = ws.g_raw    + uint64_t(r0) * 2048ull;
        __nv_bfloat16* fa_o  = ws.fa_out   + uint64_t(r0) * 128ull;
        __nv_bfloat16* b_o   = ws.b_out    + uint64_t(r0) * 16ull;
        uint8_t*       fa_f8 = ws.fa_fp8   + uint64_t(r0) * 128ull;
        uint8_t*       fa_s  = ws.fa_sc    + uint64_t(r0) * 4ull;
        __nv_bfloat16* fb_o  = ws.fb_out   + uint64_t(r0) * 2048ull;

        bool ok = true;
        tmr->record(prof ? prof->ms_kda_gemms : dummy_ms, [&]() {
            if (use_cache && cache) {
                if (cache->grp1.valid) {
                    __nv_bfloat16* outs[6] = {q_o, k_o, v_o, g_o, fa_o, b_o};
                    ok = ok && run_mxfp8_multi_cached(n_fp8, n_sc, cache->grp1, outs, sub_m);
                } else {
                    if (cache->w_qkvg.d_w) {
                        ok = ok && kimi_v7::launch_dense_mxfp8_prefill_128x256_qkvg(
                            n_fp8, n_sc, cache->w_qkvg, q_o, k_o, v_o, g_o, sub_m, st);
                    } else if (args.weights_v7_repacked) {
                        kimi_v7::Mxfp8WeightV7 wq{};
                        wq.N   = 8192u;
                        wq.K   = KIMI_HIDDEN;
                        wq.d_w = const_cast<uint2*>(reinterpret_cast<const uint2*>(L.w_qkvg));
                        wq.d_s = const_cast<uint16_t*>(reinterpret_cast<const uint16_t*>(L.s_qkvg));
                        ok = ok && kimi_v7::launch_dense_mxfp8_prefill_128x256_qkvg(
                            n_fp8, n_sc, wq, q_o, k_o, v_o, g_o, sub_m, st);
                    } else {
                        ok = ok && kimi_v7::launch_dense_mxfp8_l1_direct_qkvg_v7(
                            n_fp8, n_sc, L.w_qkvg, L.s_qkvg, q_o, k_o, v_o, g_o, sub_m, KIMI_HIDDEN, st);
                    }
                    if (cache->w_fa.d_w) {
                        ok = ok && kimi_v7::launch_dense_mxfp8_prefill_v7(n_fp8, n_sc, cache->w_fa, fa_o, sub_m, st);
                    } else {
                        ok = ok && run_mxfp8_gemm(n_fp8, n_sc, L.w_fa, L.s_fa, fa_o, sub_m, 128u, KIMI_HIDDEN, stage_ptr, stage_cap);
                    }
                    ok = ok && run_mxfp8_gemm(n_fp8, n_sc, L.w_b, L.s_b, b_o, sub_m, 16u, KIMI_HIDDEN, nullptr, 0u);
                }
                kimi::launch_act_quant_bf16_to_mxfp8(fa_o, fa_f8, fa_s, sub_m, 128u, nullptr, st);
                if (cache->w_fb.d_w) {
                    ok = ok && kimi_v7::launch_dense_mxfp8_prefill_v7(fa_f8, fa_s, cache->w_fb, fb_o, sub_m, st);
                } else {
                    ok = ok && run_mxfp8_gemm(fa_f8, fa_s, L.w_fb, L.s_fb, fb_o, sub_m, 2048u, 128u, stage_ptr, stage_cap);
                }
                return;
            }

            size_t stg_off = 0u;
            bool cache_ok = (cache != nullptr);
            const size_t qkv_w_stride = 2048ull * KIMI_HIDDEN;
            const size_t qkv_s_stride = (2048ull * KIMI_HIDDEN) >> 5u;
            RawMxfp8Seg kda_segs[6] = {
                {L.w_qkvg + 0ull * qkv_w_stride, L.s_qkvg + 0ull * qkv_s_stride, q_o,  2048u},
                {L.w_qkvg + 1ull * qkv_w_stride, L.s_qkvg + 1ull * qkv_s_stride, k_o,  2048u},
                {L.w_qkvg + 2ull * qkv_w_stride, L.s_qkvg + 2ull * qkv_s_stride, v_o,  2048u},
                {L.w_qkvg + 3ull * qkv_w_stride, L.s_qkvg + 3ull * qkv_s_stride, g_o,  2048u},
                {L.w_fa,                         L.s_fa,                         fa_o,  128u},
                {L.w_b,                          L.s_b,                          b_o,    16u},
            };
            bool m_ok = true;
            size_t used = 0u;
            if (try_run_mxfp8_multi(n_fp8, n_sc, kda_segs, 6u, sub_m, KIMI_HIDDEN,
                                    stage_ptr, stage_cap, cache_ok ? &cache->grp1 : nullptr, &used, m_ok)) {
                ok = ok && m_ok;
                if (cache_ok) stg_off += used;
            } else {
                kimi_v7::Mxfp8WeightV7 wq{};
                size_t q_used = 0u;
                const StageRepack q_rp = (args.weights_v7_repacked || sub_m >= 256u)
                    ? try_repack_single(L.w_qkvg, L.s_qkvg, 8192u, KIMI_HIDDEN,
                                        stage_ptr ? (stage_ptr + stg_off) : nullptr,
                                        (stage_cap > stg_off) ? (stage_cap - stg_off) : 0u,
                                        wq, &q_used)
                    : StageRepack::kNoStage;
                if (q_rp == StageRepack::kReady) {
                    ok = ok && kimi_v7::launch_dense_mxfp8_prefill_128x256_qkvg(
                        n_fp8, n_sc, wq, q_o, k_o, v_o, g_o, sub_m, st);
                    if (cache_ok) { cache->w_qkvg = wq; stg_off += q_used; }
                } else if (q_rp == StageRepack::kFailed) {
                    cache_ok = false;
                    ok = false;
                } else {
                    cache_ok = false;
                    ok = ok && kimi_v7::launch_dense_mxfp8_l1_direct_qkvg_v7(
                        n_fp8, n_sc, L.w_qkvg, L.s_qkvg, q_o, k_o, v_o, g_o, sub_m, KIMI_HIDDEN, st);
                }
                kimi_v7::Mxfp8WeightV7 wfa{};
                size_t fa_used = 0u;
                const StageRepack fa_rp = (cache_ok && sub_m >= 256u)
                    ? try_repack_single(L.w_fa, L.s_fa, 128u, KIMI_HIDDEN,
                                        stage_ptr ? (stage_ptr + stg_off) : nullptr,
                                        (stage_cap > stg_off) ? (stage_cap - stg_off) : 0u,
                                        wfa, &fa_used)
                    : StageRepack::kNoStage;
                if (fa_rp == StageRepack::kReady) {
                    ok = ok && kimi_v7::launch_dense_mxfp8_prefill_v7(n_fp8, n_sc, wfa, fa_o, sub_m, st);
                    cache->w_fa = wfa;
                    stg_off += fa_used;
                } else if (fa_rp == StageRepack::kFailed) {
                    cache_ok = false;
                    ok = false;
                } else {
                    cache_ok = false;
                    ok = ok && run_mxfp8_gemm(n_fp8, n_sc, L.w_fa, L.s_fa, fa_o, sub_m, 128u, KIMI_HIDDEN,
                                              stage_ptr ? (stage_ptr + stg_off) : nullptr,
                                              (stage_cap > stg_off) ? (stage_cap - stg_off) : 0u);
                }
                ok = ok && run_mxfp8_gemm(n_fp8, n_sc, L.w_b, L.s_b, b_o, sub_m, 16u, KIMI_HIDDEN, nullptr, 0u);
            }
            kimi::launch_act_quant_bf16_to_mxfp8(fa_o, fa_f8, fa_s, sub_m, 128u, nullptr, st);
            kimi_v7::Mxfp8WeightV7 wfb{};
            size_t fb_used = 0u;
            const StageRepack fb_rp = (cache_ok && sub_m >= 256u)
                ? try_repack_single(L.w_fb, L.s_fb, 2048u, 128u,
                                    stage_ptr ? (stage_ptr + stg_off) : nullptr,
                                    (stage_cap > stg_off) ? (stage_cap - stg_off) : 0u,
                                    wfb, &fb_used)
                : StageRepack::kNoStage;
            if (fb_rp == StageRepack::kReady) {
                ok = ok && kimi_v7::launch_dense_mxfp8_prefill_v7(fa_f8, fa_s, wfb, fb_o, sub_m, st);
                cache->w_fb = wfb;
            } else if (fb_rp == StageRepack::kFailed) {
                cache_ok = false;
                ok = false;
            } else {
                ok = ok && run_mxfp8_gemm(fa_f8, fa_s, L.w_fb, L.s_fb, fb_o, sub_m, 2048u, 128u,
                                          stage_ptr ? (stage_ptr + stg_off) : nullptr,
                                          (stage_cap > stg_off) ? (stage_cap - stg_off) : 0u);
            }
        });
        return ok;
    }

    bool run_mla_input_projs(const kimi::LoadedLayer& L, uint32_t r0, uint32_t sub_m,
                             bool need_dsa, bool need_idx_w_f32,
                             uint8_t* stage_ptr, size_t stage_cap,
                             NextLayerProjCache* cache, bool use_cache) {
        const uint8_t* n_fp8 = ws.norm_fp8   + uint64_t(r0) * KIMI_HIDDEN;
        const uint8_t* n_sc  = ws.norm_sc    + uint64_t(r0) * (KIMI_HIDDEN / 32u);
        __nv_bfloat16* qa_o  = ws.mla_qa     + uint64_t(r0) * 1536ull;
        __nv_bfloat16* kva_o = ws.mla_kva    + uint64_t(r0) * 576ull;
        __nv_bfloat16* g_o   = ws.g_raw      + uint64_t(r0) * 2048ull;
        __nv_bfloat16* ik_o  = ws.idx_k      + uint64_t(r0) * 128ull;
        __nv_bfloat16* iw_o  = ws.idx_w      + uint64_t(r0) * 32ull;
        float*         iwf_o = ws.idx_w_f32  + uint64_t(r0) * 32ull;
        uint8_t*       qr_f8 = ws.mla_qr_fp8 + uint64_t(r0) * 1536ull;
        uint8_t*       qr_sc = ws.mla_qr_sc  + uint64_t(r0) * 48ull;
        __nv_bfloat16* qb_o  = ws.mla_qb     + uint64_t(r0) * 3072ull;
        __nv_bfloat16* iq_o  = ws.idx_q      + uint64_t(r0) * 4096ull;

        bool ok = true;
        tmr->record(prof ? prof->ms_mla_gemms : dummy_ms, [&]() {
            if (use_cache && cache) {
                if (cache->grp1.valid) {
                    __nv_bfloat16* outs1[5] = {};
                    uint32_t n1 = 0u;
                    outs1[n1++] = qa_o;
                    outs1[n1++] = kva_o;
                    outs1[n1++] = g_o;
                    if (L.w_idx_wk) outs1[n1++] = ik_o;
                    if (need_dsa && L.w_idx_w) outs1[n1++] = iw_o;
                    ok = ok && run_mxfp8_multi_cached(n_fp8, n_sc, cache->grp1, outs1, sub_m);
                } else {
                    if (cache->w_qa.d_w) ok = ok && kimi_v7::launch_dense_mxfp8_prefill_v7(n_fp8, n_sc, cache->w_qa, qa_o, sub_m, st);
                    else                 ok = ok && run_mxfp8_gemm(n_fp8, n_sc, L.w_qa, L.s_qa, qa_o, sub_m, 1536u, KIMI_HIDDEN, stage_ptr, stage_cap);
                    ok = ok && run_mxfp8_gemm(n_fp8, n_sc, L.w_kva, L.s_kva, kva_o, sub_m, 576u, KIMI_HIDDEN, nullptr, 0u);
                    if (cache->w_g.d_w)  ok = ok && kimi_v7::launch_dense_mxfp8_prefill_v7(n_fp8, n_sc, cache->w_g, g_o, sub_m, st);
                    else                 ok = ok && run_mxfp8_gemm(n_fp8, n_sc, L.w_g, L.s_g, g_o, sub_m, 2048u, KIMI_HIDDEN, stage_ptr, stage_cap);
                    if (L.w_idx_wk) {
                        if (cache->w_idx_wk.d_w) ok = ok && kimi_v7::launch_dense_mxfp8_prefill_v7(n_fp8, n_sc, cache->w_idx_wk, ik_o, sub_m, st);
                        else                     ok = ok && run_mxfp8_gemm(n_fp8, n_sc, L.w_idx_wk, L.s_idx_wk, ik_o, sub_m, 128u, KIMI_HIDDEN, stage_ptr, stage_cap);
                    }
                    if (need_dsa && L.w_idx_w) {
                        ok = ok && run_mxfp8_gemm(n_fp8, n_sc, L.w_idx_w, L.s_idx_w, iw_o, sub_m, 32u, KIMI_HIDDEN, nullptr, 0u);
                    }
                }
                if (need_dsa && L.w_idx_w && need_idx_w_f32) {
                    uint32_t nw = sub_m * KIMI_IDX_HEADS;
                    bf16_to_f32_kernel<<<(nw + 255u) / 256u, 256, 0, st>>>(iw_o, iwf_o, nw);
                }
                kimi::launch_rms_norm_quant(qa_o, L.q_norm, nullptr, qr_f8, qr_sc, 1536u, nullptr, sub_m, st);
                if (cache->grp2.valid) {
                    __nv_bfloat16* outs2[2] = {qb_o, iq_o};
                    ok = ok && run_mxfp8_multi_cached(qr_f8, qr_sc, cache->grp2, outs2, sub_m);
                } else {
                    if (cache->w_qb.d_w) ok = ok && kimi_v7::launch_dense_mxfp8_prefill_v7(qr_f8, qr_sc, cache->w_qb, qb_o, sub_m, st);
                    else                 ok = ok && run_mxfp8_gemm(qr_f8, qr_sc, L.w_qb, L.s_qb, qb_o, sub_m, 3072u, 1536u, stage_ptr, stage_cap);
                    if (need_dsa && L.w_idx_wq) {
                        if (cache->w_idx_wq.d_w) ok = ok && kimi_v7::launch_dense_mxfp8_prefill_v7(qr_f8, qr_sc, cache->w_idx_wq, iq_o, sub_m, st);
                        else                     ok = ok && run_mxfp8_gemm(qr_f8, qr_sc, L.w_idx_wq, L.s_idx_wq, iq_o, sub_m, 4096u, 1536u, stage_ptr, stage_cap);
                    }
                }
                return;
            }

            size_t stg_off = 0u;
            bool cache_ok = (cache != nullptr);
            RawMxfp8Seg segs1[5];
            uint32_t n1 = 0u;
            segs1[n1++] = {L.w_qa,  L.s_qa,  qa_o,  1536u};
            segs1[n1++] = {L.w_kva, L.s_kva, kva_o,  576u};
            segs1[n1++] = {L.w_g,   L.s_g,   g_o,   2048u};
            if (L.w_idx_wk)            segs1[n1++] = {L.w_idx_wk, L.s_idx_wk, ik_o, 128u};
            if (need_dsa && L.w_idx_w) segs1[n1++] = {L.w_idx_w,  L.s_idx_w,  iw_o,  32u};

            bool m1_ok = true;
            size_t u1 = 0u;
            if (try_run_mxfp8_multi(n_fp8, n_sc, segs1, n1, sub_m, KIMI_HIDDEN,
                                    stage_ptr, stage_cap, cache_ok ? &cache->grp1 : nullptr, &u1, m1_ok)) {
                ok = ok && m1_ok;
                if (cache_ok) stg_off += u1;
            } else {
                auto run_or_cache = [&](const uint8_t* w, const uint8_t* s, __nv_bfloat16* out,
                                        uint32_t N, uint32_t K, kimi_v7::Mxfp8WeightV7* slot_w) {
                    kimi_v7::Mxfp8WeightV7 wt{};
                    size_t wu = 0u;
                    const StageRepack rp = (cache_ok && slot_w && sub_m >= 256u)
                        ? try_repack_single(w, s, N, K,
                                            stage_ptr ? (stage_ptr + stg_off) : nullptr,
                                            (stage_cap > stg_off) ? (stage_cap - stg_off) : 0u,
                                            wt, &wu)
                        : StageRepack::kNoStage;
                    if (rp == StageRepack::kReady) {
                        ok = ok && kimi_v7::launch_dense_mxfp8_prefill_v7(n_fp8, n_sc, wt, out, sub_m, st);
                        *slot_w = wt;
                        stg_off += wu;
                    } else if (rp == StageRepack::kFailed) {
                        cache_ok = false;
                        ok = false;
                    } else {
                        cache_ok = false;
                        ok = ok && run_mxfp8_gemm(n_fp8, n_sc, w, s, out, sub_m, N, K,
                                                  stage_ptr ? (stage_ptr + stg_off) : nullptr,
                                                  (stage_cap > stg_off) ? (stage_cap - stg_off) : 0u);
                    }
                };
                run_or_cache(L.w_qa, L.s_qa, qa_o, 1536u, KIMI_HIDDEN, cache ? &cache->w_qa : nullptr);
                ok = ok && run_mxfp8_gemm(n_fp8, n_sc, L.w_kva, L.s_kva, kva_o, sub_m, 576u, KIMI_HIDDEN, nullptr, 0u);
                run_or_cache(L.w_g, L.s_g, g_o, 2048u, KIMI_HIDDEN, cache ? &cache->w_g : nullptr);
                if (L.w_idx_wk) {
                    run_or_cache(L.w_idx_wk, L.s_idx_wk, ik_o, 128u, KIMI_HIDDEN, cache ? &cache->w_idx_wk : nullptr);
                }
                if (need_dsa && L.w_idx_w) {
                    ok = ok && run_mxfp8_gemm(n_fp8, n_sc, L.w_idx_w, L.s_idx_w, iw_o, sub_m, 32u, KIMI_HIDDEN, nullptr, 0u);
                }
            }
            if (need_dsa && L.w_idx_w && need_idx_w_f32) {
                uint32_t nw = sub_m * KIMI_IDX_HEADS;
                bf16_to_f32_kernel<<<(nw + 255u) / 256u, 256, 0, st>>>(iw_o, iwf_o, nw);
            }
            kimi::launch_rms_norm_quant(qa_o, L.q_norm, nullptr, qr_f8, qr_sc, 1536u, nullptr, sub_m, st);

            bool ran_g2 = false;
            if (need_dsa && L.w_idx_wq) {
                RawMxfp8Seg segs2[2] = {
                    {L.w_qb,     L.s_qb,     qb_o, 3072u},
                    {L.w_idx_wq, L.s_idx_wq, iq_o, 4096u},
                };
                bool m2_ok = true;
                size_t u2 = 0u;
                if (try_run_mxfp8_multi(qr_f8, qr_sc, segs2, 2u, sub_m, 1536u,
                                        stage_ptr ? (stage_ptr + stg_off) : nullptr,
                                        (stage_cap > stg_off) ? (stage_cap - stg_off) : 0u,
                                        cache_ok ? &cache->grp2 : nullptr, &u2, m2_ok)) {
                    ok = ok && m2_ok;
                    if (cache_ok) stg_off += u2;
                    ran_g2 = true;
                }
            }
            if (!ran_g2) {
                auto run_or_cache_q = [&](const uint8_t* w, const uint8_t* s, __nv_bfloat16* out,
                                          uint32_t N, kimi_v7::Mxfp8WeightV7* slot_w) {
                    kimi_v7::Mxfp8WeightV7 wt{};
                    size_t wu = 0u;
                    const StageRepack rp = (cache_ok && slot_w && sub_m >= 256u)
                        ? try_repack_single(w, s, N, 1536u,
                                            stage_ptr ? (stage_ptr + stg_off) : nullptr,
                                            (stage_cap > stg_off) ? (stage_cap - stg_off) : 0u,
                                            wt, &wu)
                        : StageRepack::kNoStage;
                    if (rp == StageRepack::kReady) {
                        ok = ok && kimi_v7::launch_dense_mxfp8_prefill_v7(qr_f8, qr_sc, wt, out, sub_m, st);
                        *slot_w = wt;
                        stg_off += wu;
                    } else if (rp == StageRepack::kFailed) {
                        cache_ok = false;
                        ok = false;
                    } else {
                        cache_ok = false;
                        ok = ok && run_mxfp8_gemm(qr_f8, qr_sc, w, s, out, sub_m, N, 1536u,
                                                  stage_ptr ? (stage_ptr + stg_off) : nullptr,
                                                  (stage_cap > stg_off) ? (stage_cap - stg_off) : 0u);
                    }
                };
                run_or_cache_q(L.w_qb, L.s_qb, qb_o, 3072u, cache ? &cache->w_qb : nullptr);
                if (need_dsa && L.w_idx_wq) {
                    run_or_cache_q(L.w_idx_wq, L.s_idx_wq, iq_o, 4096u, cache ? &cache->w_idx_wq : nullptr);
                }
            }
        });
        return ok;
    }

    KimiFastStatus run_full_prefix_mla(const MlaTile& tile,
                                       const __nv_bfloat16* mla_base, uint64_t mla_stride) {
        const auto& L = tile.L;
        const uint32_t l = tile.l;
        bool ok = true;
        // Early 2-stage Stage-2 bonus optimization (sub_tot_kv <= 81,920):
        // 1x MLA-only bulk AG (1,152 B/tok, ZERO DSA RDMA, ZERO 4x re-gather, ZERO partition/sync!).
        tmr->record(prof ? prof->ms_comm : dummy_ms, [&]() {
            collectives.comm_sharded_prefix_kv_bulk(
                mla_base, mla_stride,
                nullptr, 0ull,
                tile.sub_tot_kv, ws.sh_tmp_mla,
                nullptr, st);
        });
        if (tile.use_absorbed_sparse) {
            prof_mla_path = "2s_full_abs";
            uint32_t abs_slab = std::min<uint32_t>(tile.abs_max_m, 2048u);
            abs_slab = std::max<uint32_t>(64u, (abs_slab / 64u) * 64u);
            for (uint32_t q0 = 0u; q0 < tile.sub_m; q0 += abs_slab) {
                const uint32_t qm             = std::min<uint32_t>(abs_slab, tile.sub_m - q0);
                const uint32_t slab_start_pos = tile.kv_start_pos + q0;
                const uint32_t slab_kv_len    = slab_start_pos + qm;
                const size_t   q_abs_bytes    = align256(size_t(qm) * ABS_ROW_BYTES);
                __nv_bfloat16* q_abs_buf      = reinterpret_cast<__nv_bfloat16*>(ws.w_stage_attn);
                __nv_bfloat16* o_abs_buf      = reinterpret_cast<__nv_bfloat16*>(ws.w_stage_attn + q_abs_bytes);
                tmr->record(prof ? prof->ms_mla_flash : dummy_ms, [&]() {
                    ok = kimi_v7::launch_mla_absorbed_topk_tc_v7(
                        ws.mla_qb + uint64_t(q0) * (KIMI_HEADS_TP6 * kimi_v7::MLA_V7_Q_DIM),
                        ws.sh_tmp_mla, L.kv_b_bf16, L.wuv_packed,
                        ws.g_raw + uint64_t(q0) * KIMI_KDA_OUT_TP6,
                        ws.dsa_topk_pos + uint64_t(q0) * KIMI_IDX_KEEP,
                        /*pos_to_uidx=*/nullptr,
                        qm, slab_kv_len, tile.sub_tot_kv, KIMI_IDX_KEEP, slab_start_pos,
                        q_abs_buf, o_abs_buf,
                        ws.attn_out + uint64_t(q0) * KIMI_KDA_OUT_TP6,
                        ws.attn_fp8 + uint64_t(q0) * KIMI_KDA_OUT_TP6,
                        ws.attn_sc  + uint64_t(q0) * (KIMI_KDA_OUT_TP6 / 32u),
                        L.wuk_stride_rows, st);
                });
                if (!ok) return fail_cuda("mla_2stage_full_abs", l);
                prof_mla_slabs++;
            }
        } else {
            prof_mla_path = "2s_full_unabs";
            row_coupled_paths++;
            uint32_t worst_mask_words = (tile.sub_tot_kv + 63u) >> 6u;
            if (worst_mask_words == 0u) worst_mask_words = 1u;
            uint32_t mla_slab = static_cast<uint32_t>(ws.su_sc.max_mask_u64 / size_t(worst_mask_words));
            if (mla_slab < 64u) mla_slab = 64u;
            mla_slab = (mla_slab / 64u) * 64u;
            for (uint32_t q0 = 0u; q0 < tile.sub_m; q0 += mla_slab) {
                const uint32_t qm             = std::min<uint32_t>(mla_slab, tile.sub_m - q0);
                const uint32_t slab_start_pos = tile.kv_start_pos + q0;
                const uint32_t slab_kv_len    = slab_start_pos + qm;
                uint32_t num_active = 0u;
                tmr->record(prof ? prof->ms_dsa_tc : dummy_ms, [&]() {
                    ok = kimi_v7::launch_build_mla_sparse_union_v7(
                        ws.dsa_topk_pos + uint64_t(q0) * KIMI_IDX_KEEP,
                        qm, KIMI_IDX_KEEP, slab_kv_len,
                        ws.su_sc, &num_active, st);
                });
                if (!ok) return fail_cuda("mla_2stage_full_su", l);
                tmr->record(prof ? prof->ms_mla_flash : dummy_ms, [&]() {
                    ok = kimi_v7::launch_flash_mla_unabsorbed_v7(
                        ws.mla_qb + uint64_t(q0) * (KIMI_HEADS_TP6 * kimi_v7::MLA_V7_Q_DIM),
                        ws.sh_tmp_mla, L.kv_b_bf16,
                        ws.g_raw + uint64_t(q0) * KIMI_KDA_OUT_TP6,
                        ws.su_sc.d_active_keys, num_active,
                        slab_start_pos, qm, slab_kv_len,
                        ws.attn_out + uint64_t(q0) * KIMI_KDA_OUT_TP6,
                        ws.attn_fp8 + uint64_t(q0) * KIMI_KDA_OUT_TP6,
                        ws.attn_sc  + uint64_t(q0) * (KIMI_KDA_OUT_TP6 / 32u),
                        ws.mla_sc, st, ws.su_sc.d_active_mask,
                        L.wuk_stride_rows, L.wuv_packed,
                        /*kv_is_compact_active=*/false);
                });
                if (!ok) return fail_cuda("mla_2stage_full_flash", l);
                prof_mla_slabs++;
                prof_mla_u_sum += num_active;
                prof_mla_u_cnt++;
            }
        }
        return KIMI_FAST_OK;
    }

    uint32_t selected_capacity(uint32_t world) const {
        const size_t sh_dsa_u32_cap =
            (size_t(ws.sh_tmp_dsa_cap) * KIMI_IDX_DIM * sizeof(__nv_bfloat16)) / sizeof(uint32_t);
        const uint32_t max_act_by_dsa = (sh_dsa_u32_cap > size_t(world))
            ? static_cast<uint32_t>((sh_dsa_u32_cap - size_t(world)) / size_t(world))
            : 0u;
        return std::min<uint32_t>(ws.sh_tmp_cap, max_act_by_dsa);
    }

    KimiFastStatus run_selected_mla(const MlaTile& tile,
                                    const __nv_bfloat16* mla_base, uint64_t mla_stride, uint32_t world, const ShardedBulkKvArgs& sb
#if KIMI_DSA_PERSIST_BOUNDS
                                    , uint32_t prepared_active = 0u
#endif
                                    ) {
        const auto& L = tile.L;
        const uint32_t l = tile.l;
        bool ok = true;
        const uint32_t stage2_active_cap = selected_capacity(world);
        uint32_t* d_act_rank_idx = reinterpret_cast<uint32_t*>(ws.sh_tmp_dsa);
        uint32_t* d_act_rank_cnt = d_act_rank_idx + size_t(world) * size_t(stage2_active_cap);
        uint32_t init_mla_slab = 1024u;
        if (tile.use_absorbed_sparse) {
            init_mla_slab = std::min<uint32_t>(tile.abs_max_m, 2048u);
        } else {
            const uint32_t max_mask_words_cap = (stage2_active_cap + 63u) >> 6u;
            init_mla_slab = static_cast<uint32_t>(
                ws.su_sc.max_mask_u64 / std::max<size_t>(1u, size_t(max_mask_words_cap)));
            if (init_mla_slab > 1024u) init_mla_slab = 1024u;
        }
        if (init_mla_slab < 64u) init_mla_slab = 64u;
        init_mla_slab = (init_mla_slab / 64u) * 64u;

        prof_mla_path = tile.use_absorbed_sparse ? "2s_sel_abs" : "2s_sel_unabs";
#if KIMI_DSA_PERSIST_BOUNDS
        if (!prepared_active)
#endif
            row_coupled_paths++;
        uint32_t cur_slab_m = init_mla_slab;
        bool need_cb_fallback = (stage2_active_cap == 0u);
        for (uint32_t q0 = 0u; !need_cb_fallback && q0 < tile.sub_m; ) {
            uint32_t cur_m      = std::min<uint32_t>(cur_slab_m, tile.sub_m - q0);
            uint32_t num_active = 0u;
            bool union_fits     = false;
#if KIMI_DSA_PERSIST_BOUNDS
            if (prepared_active) {
                num_active = prepared_active;
                union_fits = true;
            }
#endif
            while (!union_fits) {
                const uint32_t slab_kv_len = tile.kv_start_pos + q0 + cur_m;
                // In absorbed sparse mode, pass max_active_cap=1u so launch_build_mla_sparse_union_v7
                // builds d_active_keys & d_pos_to_uidx cleanly while skipping su_build_query_mask_kernel!
                const uint32_t su_cap = tile.use_absorbed_sparse ? 1u : stage2_active_cap;
                tmr->record(prof ? prof->ms_dsa_tc : dummy_ms, [&]() {
                    ok = kimi_v7::launch_build_mla_sparse_union_v7(
                        ws.dsa_topk_pos + uint64_t(q0) * KIMI_IDX_KEEP,
                        cur_m, KIMI_IDX_KEEP, slab_kv_len,
                        ws.su_sc, &num_active, st, su_cap);
                });
                if (!ok) return fail_cuda("mla_sparse_union_2stage", l);
                if (tile.use_absorbed_sparse) {
                    if (num_active <= stage2_active_cap) {
                        union_fits = true;
                        break;
                    }
                } else {
                    const uint32_t mw = (num_active + 63u) >> 6u;
                    if (num_active <= stage2_active_cap &&
                        size_t(cur_m) * size_t(mw) <= ws.su_sc.max_mask_u64) {
                        union_fits = true;
                        break;
                    }
                }
                if (cur_m <= 64u) break;
                cur_m = std::max<uint32_t>(64u, cur_m / 2u);
                if (cur_m < cur_slab_m) cur_slab_m = cur_m;
            }
            if (!union_fits) {
                need_cb_fallback = true;
                break;
            }

            bool gather = num_active > 0u;
#if KIMI_DSA_PERSIST_BOUNDS
            if (prepared_active && q0 > 0u) gather = false;
#endif
            if (gather) {
                uint32_t h_act_cnts_fb[COMM_V5_MAX_RANKS] = {};
                uint32_t* h_act_cnts = ws.h_act_cnts_pinned ? ws.h_act_cnts_pinned : h_act_cnts_fb;
                tmr->record(prof ? prof->ms_dsa_tc : dummy_ms, [&]() {
                    pf2_partition_active_keys_kernel<<<1, 256, 0, st>>>(
                        ws.su_sc.d_active_keys, num_active,
                        sb.seq_gpages_dev, world, stage2_active_cap,
                        d_act_rank_idx, d_act_rank_cnt);
                });
                uint32_t max_own_active = 0u;
#if KIMI_DSA_PERSIST_BOUNDS
                max_own_active = sched_v7_selected_wave_bound(num_active, world, sb.max_own_pages,
                                                              args.comm_mem->prefill_peer_bytes);
                if (max_own_active == 0u)
#endif
                {
                    if (cudaMemcpyAsync(h_act_cnts, d_act_rank_cnt,
                                        size_t(world) * sizeof(uint32_t),
                                        cudaMemcpyDeviceToHost, st) != cudaSuccess ||
                        cudaStreamSynchronize(st) != cudaSuccess) {
                        return fail_cuda("mla_2stage_part_cnt", l);
                    }
                    for (uint32_t rk = 0u; rk < world; rk++) {
                        if (h_act_cnts[rk] > max_own_active) max_own_active = h_act_cnts[rk];
                    }
                }
                if (max_own_active > 0xFFFFFu) {
                    need_cb_fallback = true;
                    break;
                }
                tmr->record(prof ? prof->ms_comm : dummy_ms, [&]() {
                    ok = collectives.comm_sharded_selected_mla_kv_bulk(
                        mla_base, mla_stride,
                        ws.su_sc.d_active_keys, num_active,
                        d_act_rank_idx, d_act_rank_cnt,
                        stage2_active_cap, max_own_active,
                        ws.sh_tmp_mla, st);
                });
                if (!ok) return fail_cuda("mla_2stage_kv_ag", l);
            }

            const uint32_t slab_start_pos = tile.kv_start_pos + q0;
            const uint32_t slab_kv_len    = slab_start_pos + cur_m;
            tmr->record(prof ? prof->ms_mla_flash : dummy_ms, [&]() {
                if (tile.use_absorbed_sparse && num_active > 0u) {
                    const size_t   q_abs_bytes = align256(size_t(cur_m) * ABS_ROW_BYTES);
                    __nv_bfloat16* q_abs_buf   = reinterpret_cast<__nv_bfloat16*>(ws.w_stage_attn);
                    __nv_bfloat16* o_abs_buf   = reinterpret_cast<__nv_bfloat16*>(ws.w_stage_attn + q_abs_bytes);
                    ok = kimi_v7::launch_mla_absorbed_topk_tc_v7(
                        ws.mla_qb + uint64_t(q0) * (KIMI_HEADS_TP6 * kimi_v7::MLA_V7_Q_DIM),
                        ws.sh_tmp_mla, L.kv_b_bf16, L.wuv_packed,
                        ws.g_raw + uint64_t(q0) * KIMI_KDA_OUT_TP6,
                        ws.dsa_topk_pos + uint64_t(q0) * KIMI_IDX_KEEP,
                        ws.su_sc.d_pos_to_uidx,
                        cur_m, slab_kv_len, num_active, KIMI_IDX_KEEP, slab_start_pos,
                        q_abs_buf, o_abs_buf,
                        ws.attn_out + uint64_t(q0) * KIMI_KDA_OUT_TP6,
                        ws.attn_fp8 + uint64_t(q0) * KIMI_KDA_OUT_TP6,
                        ws.attn_sc  + uint64_t(q0) * (KIMI_KDA_OUT_TP6 / 32u),
                        L.wuk_stride_rows, st);
                } else {
                    ok = kimi_v7::launch_flash_mla_unabsorbed_v7(
                        ws.mla_qb + uint64_t(q0) * (KIMI_HEADS_TP6 * kimi_v7::MLA_V7_Q_DIM),
                        ws.sh_tmp_mla, L.kv_b_bf16,
                        ws.g_raw + uint64_t(q0) * KIMI_KDA_OUT_TP6,
                        ws.su_sc.d_active_keys, num_active,
                        slab_start_pos, cur_m, slab_kv_len,
                        ws.attn_out + uint64_t(q0) * KIMI_KDA_OUT_TP6,
                        ws.attn_fp8 + uint64_t(q0) * KIMI_KDA_OUT_TP6,
                        ws.attn_sc  + uint64_t(q0) * (KIMI_KDA_OUT_TP6 / 32u),
                        ws.mla_sc, st, ws.su_sc.d_active_mask,
                        L.wuk_stride_rows, L.wuv_packed,
                        /*kv_is_compact_active=*/true);
                }
            });
            if (!ok) return fail_cuda("mla_2stage_flash", l);
            prof_mla_slabs++;
            prof_mla_u_sum += num_active;
            prof_mla_u_cnt++;
            q0 += cur_m;
        }

        if (need_cb_fallback) {
            prof_mla_path = "2s_cb_fb";
            KimiFastStatus sh_st = KIMI_FAST_OK;
            tmr->record(prof ? prof->ms_mla_flash : dummy_ms, [&]() {
                sh_st = args.sharded_mla_fn(
                    args.sharded_mla_user, tile.mla_idx, L,
                    ws.mla_qb, ws.mla_kva, ws.idx_k, ws.idx_q, ws.idx_w, ws.g_raw,
                    tile.kv_start_pos, tile.sub_m, ws.attn_out, ws.attn_fp8, ws.attn_sc, st);
            });
            if (sh_st != KIMI_FAST_OK) {
                drain_all();
                return sh_st;
            }
        }
        return KIMI_FAST_OK;
    }

#if KIMI_DSA_GLOBAL_THRESHOLD
#if KIMI_DSA_GLOBAL_THRESHOLD_CHECK
    KimiFastStatus check_global_positions(const unsigned* reference, const unsigned* pos, unsigned rows) {
        unsigned n = rows * KIMI_IDX_KEEP;
        auto* count = ws.dsa_sc.d_wave_pos;
        if (cudaMemsetAsync(count, 0, sizeof(unsigned), st) != cudaSuccess) return KIMI_FAST_ERR_CUDA;
        dsa_check_positions_kernel<<<(n + 255) / 256, 256, 0, st>>>(reference, pos, n, count);
        if (cudaGetLastError() != cudaSuccess) return KIMI_FAST_ERR_CUDA;
        auto rc = collectives.read_dsa_rank_words(count, st, ws.sh_tmp_dsa);
        if (rc != KIMI_FAST_OK) return rc;
        if (args.comm_mem->rank == 0) {
            ++ws.dsa_check_slabs;
            ws.dsa_check_entries += uint64_t(n) * args.comm_mem->ranks;
            for (unsigned r = 0; r < args.comm_mem->ranks; ++r)
                ws.dsa_check_bad += ws.h_act_cnts_pinned[r];
        }
        return KIMI_FAST_OK;
    }
#endif
    KimiFastStatus run_global_dsa(unsigned layer, unsigned chunk_rows, unsigned first_pos,
                                  const __nv_bfloat16* keys, unsigned local_n, const unsigned* lps) {
        auto& sc = ws.dsa_sc;
        const unsigned cap = args.sharded_bulk_kv->max_own_pages;
        for (unsigned q0 = 0; q0 < chunk_rows; q0 += ws.cfg.dsa_slab_m) {
            unsigned rows = std::min(ws.cfg.dsa_slab_m, chunk_rows - q0);
            auto* pos = ws.dsa_topk_pos + size_t(q0) * KIMI_IDX_KEEP;
            auto* scores = ws.dsa_topk_scores;
            auto select = [&](kimi_v7::DsaSeedPhase phase, unsigned* out, kimi_v7::DsaPruneStats* stats) {
                return kimi_v7::launch_dsa_tc_pruned_topk_v7(
                    ws.idx_q + size_t(q0) * KIMI_IDX_HEADS * KIMI_IDX_DIM, ws.idx_w_f32 + size_t(q0) * KIMI_IDX_HEADS,
                    keys, ws.d_dsa_bounds, first_pos + q0, rows, local_n, KIMI_IDX_KEEP, 1, out, scores,
                    sc, stats, st, lps, phase, cap);
            };
#if KIMI_DSA_GLOBAL_THRESHOLD_CHECK
            // proj_out is dead until the attention output projection ([M,7168] BF16).
            auto* reference = reinterpret_cast<unsigned*>(ws.proj_out);
            if ((ws.dsa_threshold_vote & kimi_v7::dsa_check_bit) &&
                (!select(kimi_v7::DsaSeedPhase::reference, reference, nullptr) ||
                 !collectives.comm_sharded_dsa_topk_bulk_merge(scores, reference, rows, KIMI_IDX_KEEP, reference, st)))
                return fail_cuda("dsa_reference", layer);
#endif
            bool ok = true;
            tmr->record(prof ? prof->ms_dsa_tc : dummy_ms, [&]() {
                ok = select(kimi_v7::DsaSeedPhase::seed, pos, nullptr) &&
                     kimi_v7::launch_dsa_seed_samples(scores, rows, sc.d_wave_scores, st);
            });
            if (!ok) return fail_cuda("dsa_global_seed", layer);
            tmr->record(prof ? prof->ms_comm : dummy_ms, [&]() {
                ok = collectives.gather_dsa_words(sc.d_wave_scores, ws.sh_tmp_dsa, rows, kimi_v7::dsa_sample_count, st);
            });
            if (!ok) return fail_cuda("dsa_seed_gather", layer);
            kimi_v7::DsaPruneStats stats{};
            tmr->record(prof ? prof->ms_dsa_tc : dummy_ms, [&]() {
                ok = kimi_v7::launch_dsa_seed_floor(reinterpret_cast<const float*>(ws.sh_tmp_dsa), rows, sc.d_tau_q, st) &&
                     select(kimi_v7::DsaSeedPhase::finish, pos, prof ? &stats : nullptr);
            });
            if (!ok) return fail_cuda("dsa_global_filter", layer);
            if (prof) {
                prof->dsa_total_bp += stats.total_block_pages;
                prof->dsa_pruned_bp += stats.pruned_block_pages;
            }
            KimiFastStatus rc;
            tmr->record(prof ? prof->ms_comm : dummy_ms, [&]() {
                rc = collectives.merge_dsa_above_floor(scores, pos, rows, st);
            });
            if (rc == KIMI_FAST_ERR_CUDA) return fail_cuda("dsa_global_merge", layer);
#if KIMI_DSA_GLOBAL_THRESHOLD_CHECK
            if (rc == KIMI_FAST_OK && (ws.dsa_threshold_vote & kimi_v7::dsa_check_bit)) {
                rc = check_global_positions(reference, pos, rows);
                if (rc == KIMI_FAST_ERR_CUDA) return fail_cuda("dsa_global_check", layer);
            }
#endif
            if (rc != KIMI_FAST_OK) {
                drain_all();
                return rc;
            }
        }
        return KIMI_FAST_OK;
    }
#endif

#if KIMI_DSA_PERSIST_BOUNDS
    KimiFastStatus adaptive_prefix_mla(const MlaTile& tile, const __nv_bfloat16* base, uint64_t stride,
                                       uint32_t world, const ShardedBulkKvArgs& sb) {
        // Gather the union across the tile once. Each absorbed slab uses the full gather's query grouping
        // and original top-k order, including for passes with interior KDA checkpoints.
        const bool full_fits = tile.sub_tot_kv <= ws.sh_tmp_cap;
        auto baseline = [&]() {
            if (full_fits) return run_full_prefix_mla(tile, base, stride);
            return run_selected_mla(tile, base, stride, world, sb);
        };
        if (!sb.bounds || !sb.bounds->selected_gather || !tile.use_absorbed_sparse) return baseline();
        uint32_t active = 0u;
        if (prof && cudaEventRecord(sb.bounds->union_begin, st) != cudaSuccess)
            return fail_cuda("mla_union_timer", tile.l);
        if (!kimi_v7::launch_build_mla_sparse_union_v7(ws.dsa_topk_pos, tile.sub_m, KIMI_IDX_KEEP,
                tile.sub_tot_kv, ws.su_sc, &active, st, 1u)) return fail_cuda("mla_prefix_union", tile.l);
        if (prof) {
            float ms = 0.0f;
            if (cudaEventRecord(sb.bounds->union_end, st) != cudaSuccess ||
                cudaEventSynchronize(sb.bounds->union_end) != cudaSuccess ||
                cudaEventElapsedTime(&ms, sb.bounds->union_begin, sb.bounds->union_end) != cudaSuccess)
                return fail_cuda("mla_union_timer", tile.l);
            prof->ms_dsa_tc += ms;
        }
        if (!sched_v7_gather_selected(active, tile.sub_tot_kv, selected_capacity(world), full_fits))
            return baseline();
        auto rc = run_selected_mla(tile, base, stride, world, sb, active);
#if KIMI_DSA_PERSIST_BOUNDS_CHECK && KIMI_DSA_ADAPTIVE_STAGE2
        if (rc == KIMI_FAST_OK && sb.bounds->check_enabled) {
            // Stage-one reference pairs are dead. One position row (8192 B) holds all 6208 output bytes.
            const size_t elems = size_t(tile.sub_m) * KIMI_KDA_OUT_TP6;
            uint8_t* saved = reinterpret_cast<uint8_t*>(sb.bounds->ref_pos);
            if (cudaMemcpyAsync(saved, ws.attn_out, 2u * elems, cudaMemcpyDeviceToDevice, st) != cudaSuccess ||
                cudaMemcpyAsync(saved + 2u * elems, ws.attn_fp8, elems, cudaMemcpyDeviceToDevice, st) != cudaSuccess ||
                cudaMemcpyAsync(saved + 3u * elems, ws.attn_sc, elems / 32u, cudaMemcpyDeviceToDevice, st) != cudaSuccess)
                return fail_cuda("mla_save_selected", tile.l);
            rc = baseline();
            if (rc == KIMI_FAST_OK) {
                pf_compare_mla<<<(elems + 255u) / 256u, 256, 0, st>>>(ws.attn_out, ws.attn_fp8, ws.attn_sc,
                    saved, elems, sb.bounds->mismatches + 1);
                if (cudaGetLastError() != cudaSuccess) return fail_cuda("mla_compare_selected", tile.l);
            }
        }
#endif
        return rc;
    }
#endif

    KimiFastStatus run_two_stage_mla(const MlaTile& tile) {
        const auto& L = tile.L;
        const uint32_t l = tile.l;
        bool ok = true;
        // =========================================================================
        // 2-Stage Tiled Sharded Bulk Path (>min_kv..1M, <= 110 MiB temp scratch/rank!)
        //   Stage 1: Local-Shard TC Certified-Pruned DSA (ZERO DSA KV RDMA!) +
        //            pipelined Top-2048 ALLGATHER_BULK + exact 6-rank bitonic merge
        //            with double-buffered st/st_side overlap when available.
        //   Stage 2: If sub_tot_kv <= ws.sh_tmp_cap: 1x MLA-only bulk AG into ws.sh_tmp_mla
        //            (ZERO DSA RDMA, ZERO 4x re-gather, ZERO per-slab partition/sync!).
        //            Else: Sparse-Union Selected-MLA-KV ALLGATHER_BULK into compact
        //            ws.sh_tmp_mla (cap=ws.sh_tmp_cap=81,920) + TC FlashMLA / Absorbed Sparse!
        // =========================================================================
        const auto& sb = *args.sharded_bulk_kv;
        const __nv_bfloat16* mla_base = nullptr;
        const __nv_bfloat16* dsa_base = nullptr;
        uint64_t mla_stride = 0ull, dsa_stride = 0ull;
        KimiFastStatus lv_st = sb.layer_view_fn(
            sb.user, tile.mla_idx, &mla_base, &mla_stride, &dsa_base, &dsa_stride, st);
        if (lv_st != KIMI_FAST_OK || !mla_base || !dsa_base) {
            drain_all();
            return (lv_st != KIMI_FAST_OK) ? lv_st : KIMI_FAST_ERR_INVALID_ARG;
        }

        KimiFastStatus commit_st = KIMI_FAST_OK;
        tmr->record(prof ? prof->ms_mla_kv : dummy_ms, [&]() {
            kimi::launch_mla_kv_norm_append(ws.mla_kva, L.kv_norm, ws.sh_tmp_mla,
                                            0u, ws.sh_tmp_cap, nullptr, tile.sub_m, st, nullptr);
            kimi::launch_dsa_k_norm_append(ws.idx_k, L.idx_knorm_w, L.idx_knorm_b, ws.sh_tmp_dsa,
                                           0u, ws.sh_tmp_dsa_cap, nullptr, tile.sub_m, st, nullptr);
            commit_st = sb.commit_fn(sb.user, tile.mla_idx, ws.sh_tmp_mla, ws.sh_tmp_dsa, tile.sub_m, st);
        });
        if (commit_st != KIMI_FAST_OK) {
            drain_all();
            return commit_st;
        }

        const uint32_t my_rank = args.comm_mem->rank;
        const uint32_t world   = args.comm_mem->ranks;
        uint32_t my_n_keys = 0u;
        if (h_2stage_my_pages > 0u) {
            const uint32_t last_base  = h_2stage_my_last_lp << 8u;
            const uint32_t last_valid = (tile.sub_tot_kv > last_base)
                ? std::min<uint32_t>(256u, tile.sub_tot_kv - last_base) : 0u;
            my_n_keys = (h_2stage_my_pages - 1u) * 256u + last_valid;
        }
#if KIMI_PREFILL_DSA_THRESH
        // The global seed exchange requires every shard to have built its bounds.
        // Both pruning paths retain equality with the certified floor, including position ties.
        const uint32_t prune_keys = legacy_dsa ? my_n_keys : sb.min_own_keys;
        const bool prune = ws.cfg.enable_dsa_pruning && prune_keys > KIMI_IDX_KEEP && dsa_policy.prune_shard(prune_keys);
#else
        const bool prune = ws.cfg.enable_dsa_pruning && my_n_keys > 8192u;
#endif
        const uint32_t* my_lps_dev = sb.rank_lps_dev + uint64_t(my_rank) * sb.max_own_stride;
        __nv_bfloat16* local_dsa   = ws.sh_tmp_mla;

#if KIMI_DSA_PERSIST_BOUNDS
        struct ResetView {
            kimi_v7::DsaTcScratch& sc;
            ~ResetView() { sc.paged = {}; }
        } reset{ws.dsa_sc};
        if (sb.bounds) {
            if (tile.mla_idx >= sb.bounds->layers || h_2stage_my_pages > sb.bounds->pages ||
                ws.dsa_sc.max_qblocks * 64u > sb.bounds->rows) return fail_cuda("dsa_bounds_shape", l);
            ws.dsa_sc.paged = sb.bounds->layer(tile.mla_idx, {sb.seq_gpages_dev, dsa_stride, world, sb.max_local_pages});
        }
#endif
        if (my_n_keys > 0u
#if KIMI_PREFILL_DSA_THRESH
            || !legacy_dsa
#endif
        ) {
            tmr->record(prof ? prof->ms_dsa_tc : dummy_ms, [&]() {
#if KIMI_DSA_PERSIST_BOUNDS
                if (sb.bounds) {
                    if (prune) {
#if KIMI_PREFILL_DSA_THRESH
                        if (ws.dsa_sc.trace) ++ws.dsa_sc.trace->bounds;
#endif
                        ok = kimi_v7::launch_dsa_sub_bounds(dsa_base, my_lps_dev, my_n_keys, ws.dsa_sc.paged, st);
                    }
#if KIMI_DSA_PERSIST_BOUNDS_CHECK
                    if (!sb.bounds->check_enabled) return;
#else
                    return;
#endif
                }
#endif
                uint32_t pack_keys = my_n_keys;
#if KIMI_PREFILL_DSA_THRESH
                if (!legacy_dsa) pack_keys = sb.max_own_pages * 256u;
#endif
                uint32_t pgrid = std::min<uint32_t>(256u, (pack_keys + 15u) >> 4u);
                pf2_pack_local_dsa_shard_kernel<<<std::max(1u, pgrid), 256, 0, st>>>(
                    dsa_base, dsa_stride, sb.max_local_pages, world,
                    sb.seq_gpages_dev, my_lps_dev, my_n_keys, local_dsa);
                if (prune) {
#if KIMI_PREFILL_DSA_THRESH
                    if (ws.dsa_sc.trace) ++ws.dsa_sc.trace->bounds;
#endif
                    ok = ok && kimi_v7::launch_dsa_build_page_bounds_v7(
                        local_dsa, my_n_keys, ws.d_dsa_bounds, st);
                }
            });
            if (!ok || cudaGetLastError() != cudaSuccess) return fail_cuda("dsa_2stage_pack_bounds", l);
        }

        auto score_local = [&](uint32_t q0, uint32_t count, uint32_t start, uint32_t prune,
                               float* scores, kimi_v7::DsaPruneStats& stats) {
            const auto* q = ws.idx_q + size_t(q0) * KIMI_IDX_HEADS * KIMI_IDX_DIM;
            const auto* w = ws.idx_w_f32 + size_t(q0) * KIMI_IDX_HEADS;
            auto* pos = ws.dsa_topk_pos + size_t(q0) * KIMI_IDX_KEEP;
            const __nv_bfloat16* keys = local_dsa;
#if KIMI_DSA_PERSIST_BOUNDS
            if (sb.bounds) keys = dsa_base;
#endif
            if (!kimi_v7::launch_dsa_tc_pruned_topk_v7(q, w, keys, ws.d_dsa_bounds, start, count, my_n_keys,
                    KIMI_IDX_KEEP, prune, pos, scores, ws.dsa_sc, want_dsa_stats ? &stats : nullptr, st, my_lps_dev
#if KIMI_PREFILL_DSA_THRESH
#if KIMI_DSA_GLOBAL_THRESHOLD
                    , kimi_v7::DsaSeedPhase::local, 0
#endif
                    , legacy_dsa ? 0u : sb.max_own_pages
#endif
                    ))
                return false;
#if KIMI_DSA_PERSIST_BOUNDS && KIMI_DSA_PERSIST_BOUNDS_CHECK
            if (sb.bounds && sb.bounds->check_enabled) {
                auto view = ws.dsa_sc.paged;
                ws.dsa_sc.paged = {};
                bool ref_ok = kimi_v7::launch_dsa_tc_pruned_topk_v7(q, w, local_dsa, ws.d_dsa_bounds, start,
                    count, my_n_keys, KIMI_IDX_KEEP, prune, sb.bounds->ref_pos, sb.bounds->ref_scores,
                    ws.dsa_sc, nullptr, st, my_lps_dev
#if KIMI_PREFILL_DSA_THRESH
#if KIMI_DSA_GLOBAL_THRESHOLD
                    , kimi_v7::DsaSeedPhase::local, 0
#endif
                    , legacy_dsa ? 0u : sb.max_own_pages
#endif
                    );
                ws.dsa_sc.paged = view;
                if (!ref_ok) return false;
                uint32_t pairs = count * KIMI_IDX_KEEP;
                pf_compare_dsa<<<(pairs + 255u) / 256u, 256, 0, st>>>(pos, scores, sb.bounds->ref_pos,
                    sb.bounds->ref_scores, pairs, sb.bounds->mismatches);
                return cudaGetLastError() == cudaSuccess;
            }
#endif
            return true;
        };
        const uint32_t dsa_slab = ws.cfg.dsa_slab_m;
#if KIMI_PREFILL_DSA_THRESH
        const bool s1_ov_base = use_side && dsa_slab >= 64u && (ws.dsa_overlap & 1u);
        const bool has_alt = ws.dsa_overlap & 2u;
#else
        const bool has_alt = ws.dsa_topk_scores_alt != nullptr;
        const bool s1_ov_base =
            use_side && (dsa_slab >= 64u) &&
            (ws.ev_pp_a != nullptr) && (ws.ev_pp_b != nullptr) && (ws.ev_pp_c != nullptr);
#endif
        const bool s1_ov_full = s1_ov_base && (tile.sub_m > dsa_slab) && has_alt;
        const bool s1_ov_half = s1_ov_base && (tile.sub_m <= dsa_slab) && (tile.sub_m >= 512u);

#if KIMI_DSA_GLOBAL_THRESHOLD
        // All shards must reach seed selection. The minimum uses the shared page table;
        // even a one-key tail in the 33rd page puts that shard above 8192.
        if ((ws.dsa_threshold_vote & kimi_v7::dsa_threshold_bit) && world == kimi_v7::dsa_threshold_ranks &&
#if KIMI_PREFILL_DSA_THRESH
            (legacy_dsa || dsa_policy.prune_shard(sb.min_own_keys)) &&
#endif
            ws.cfg.enable_dsa_pruning && sb.min_own_pages > 32u) {
            const __nv_bfloat16* global_keys = local_dsa;
#if KIMI_DSA_PERSIST_BOUNDS
            // KIMI_DSA_PERSIST_BOUNDS: with a bounds view the shard is not packed; the scorer reads the paged keys.
            if (sb.bounds) global_keys = dsa_base;
#endif
            const auto rc = run_global_dsa(l, tile.sub_m, tile.kv_start_pos, global_keys, my_n_keys, my_lps_dev);
            if (rc != KIMI_FAST_OK) return rc;
        } else
#endif
        if (s1_ov_full || s1_ov_half) {
#if KIMI_PREFILL_DSA_THRESH
            if (ws.dsa_sc.trace) ++ws.dsa_sc.trace->overlaps;
#endif
            // Double-buffered Stage 1 overlap:
            //  - sub_m > dsa_slab (with alt buf): FULL dsa_slab chunks (ZERO slab halving, ZERO extra syncs;
            //    matches serial dsa_slab collective granularity on OOM fallback so ranks never desync!).
            //  - 512 <= sub_m <= dsa_slab (e.g. sub_m == 1024): split into 2 halves (e.g. 512 + 512);
            //    uses {dsa_topk_scores, dsa_topk_scores_alt} when alt exists or disjoint halves of
            //    dsa_topk_scores when alt is null so all ranks post identical collectives.
            const uint32_t step_m = s1_ov_full
                ? dsa_slab
                : (((tile.sub_m / 2u) + 63u) / 64u) * 64u;
            float* scores_buf[2] = {
                ws.dsa_topk_scores,
                has_alt
                    ? ws.dsa_topk_scores_alt
                    : (ws.dsa_topk_scores + size_t(step_m) * KIMI_IDX_KEEP)
            };
            cudaEvent_t ev_ready[2]    = {args.ev_split, ws.ev_pp_c};
            cudaEvent_t ev_buf_free[2] = {ws.ev_pp_a,    ws.ev_pp_b};
            uint32_t slab_idx = 0u;
            for (uint32_t q0 = 0u; q0 < tile.sub_m; q0 += step_m, slab_idx++) {
                const uint32_t buf            = slab_idx & 1u;
                const uint32_t qm             = std::min<uint32_t>(step_m, tile.sub_m - q0);
                const uint32_t slab_start_pos = tile.kv_start_pos + q0;
                const uint32_t do_prune       = prune ? 1u : 0u;
                if (slab_idx >= 2u) {
                    if (cudaStreamWaitEvent(st, ev_buf_free[buf], 0) != cudaSuccess) {
                        return fail_cuda("dsa_2stage_s1_wait_free", l);
                    }
                }
                kimi_v7::DsaPruneStats pstats{};
                tmr->record(prof ? prof->ms_dsa_tc : dummy_ms, [&]() {
                    ok = score_local(q0, qm, slab_start_pos, do_prune, scores_buf[buf], pstats);
                });
                if (!ok) return fail_cuda("dsa_2stage_local_tc_ov", l);
                if (want_dsa_stats) {
                    prof->dsa_total_bp  += pstats.total_block_pages;
                    prof->dsa_pruned_bp += pstats.pruned_block_pages;
                }
                if (cudaEventRecord(ev_ready[buf], st) != cudaSuccess ||
                    cudaStreamWaitEvent(st_side, ev_ready[buf], 0) != cudaSuccess) {
                    return fail_cuda("dsa_2stage_s1_ready", l);
                }
                side_pending = true;
                tmr->stream_record(st_side, prof ? prof->ms_comm : dummy_ms, [&]() {
                    ok = collectives.comm_sharded_dsa_topk_bulk_merge(
                        scores_buf[buf],
                        ws.dsa_topk_pos + uint64_t(q0) * KIMI_IDX_KEEP,
                        qm, KIMI_IDX_KEEP,
                        ws.dsa_topk_pos + uint64_t(q0) * KIMI_IDX_KEEP, st_side);
                });
                if (!ok) return fail_cuda("dsa_2stage_ag_merge_ov", l);
                if (cudaEventRecord(ev_buf_free[buf], st_side) != cudaSuccess) {
                    return fail_cuda("dsa_2stage_s1_ev_free", l);
                }
            }
            if (side_pending) {
                if (cudaEventRecord(args.ev_join, st_side) != cudaSuccess ||
                    cudaStreamWaitEvent(st, args.ev_join, 0) != cudaSuccess) {
                    return fail_cuda("dsa_2stage_s1_join", l);
                }
                side_pending = false;
            }
        } else {
            for (uint32_t q0 = 0u; q0 < tile.sub_m; q0 += dsa_slab) {
                const uint32_t qm             = std::min<uint32_t>(dsa_slab, tile.sub_m - q0);
                const uint32_t slab_start_pos = tile.kv_start_pos + q0;
                const uint32_t do_prune       = prune ? 1u : 0u;
                kimi_v7::DsaPruneStats pstats{};
                tmr->record(prof ? prof->ms_dsa_tc : dummy_ms, [&]() {
                    ok = score_local(q0, qm, slab_start_pos, do_prune, ws.dsa_topk_scores, pstats);
                });
                if (!ok) return fail_cuda("dsa_2stage_local_tc", l);
                if (want_dsa_stats) {
                    prof->dsa_total_bp  += pstats.total_block_pages;
                    prof->dsa_pruned_bp += pstats.pruned_block_pages;
                }

                tmr->record(prof ? prof->ms_comm : dummy_ms, [&]() {
                    ok = collectives.comm_sharded_dsa_topk_bulk_merge(
                        ws.dsa_topk_scores,
                        ws.dsa_topk_pos + uint64_t(q0) * KIMI_IDX_KEEP,
                        qm, KIMI_IDX_KEEP,
                        ws.dsa_topk_pos + uint64_t(q0) * KIMI_IDX_KEEP, st);
                });
                if (!ok) return fail_cuda("dsa_2stage_ag_merge", l);
            }
        }
#if KIMI_DSA_PERSIST_BOUNDS
#if KIMI_PREFILL_DSA_THRESH
        // Early sharding changes key selection only. Retain the full-prefix MLA
        // gather for the layers that used contiguous attention at the old split.
        if (sb.early_two_stage && tile.sub_tot_kv <= std::min(ws.sh_tmp_cap, ws.sh_tmp_dsa_cap))
            return run_full_prefix_mla(tile, mla_base, mla_stride);
#endif
        return adaptive_prefix_mla(tile, mla_base, mla_stride, world, sb);
#else
        if (tile.sub_tot_kv <= ws.sh_tmp_cap) return run_full_prefix_mla(tile, mla_base, mla_stride);
        return run_selected_mla(tile, mla_base, mla_stride, world, sb);
#endif
    }

    KimiFastStatus run_single_stage_mla(const MlaTile& tile,
                                        bool need_dsa, bool use_sharded_bulk) {
        const auto& L = tile.L;
        const uint32_t l = tile.l;
        bool ok = true;
        __nv_bfloat16* mla_kv_buf = nullptr;
        __nv_bfloat16* dsa_kv_buf = nullptr;
        uint32_t       mla_kv_cap = 0u;
        uint32_t       dsa_kv_cap = 0u;
        if (use_sharded_bulk) {
            if (tile.kv_start_pos > 0u) {
                const __nv_bfloat16* mla_base = nullptr;
                const __nv_bfloat16* dsa_base = nullptr;
                uint64_t mla_stride = 0ull, dsa_stride = 0ull;
                KimiFastStatus lv_st = args.sharded_bulk_kv->layer_view_fn(
                    args.sharded_bulk_kv->user, tile.mla_idx,
                    &mla_base, &mla_stride, &dsa_base, &dsa_stride, st);
                if (lv_st != KIMI_FAST_OK) {
                    drain_all();
                    return lv_st;
                }
                const bool ag_dsa = (need_dsa && L.w_idx_wk != nullptr && dsa_base != nullptr);
                tmr->record(prof ? prof->ms_comm : dummy_ms, [&]() {
                    collectives.comm_sharded_prefix_kv_bulk(
                        mla_base, mla_stride,
                        ag_dsa ? dsa_base : nullptr, dsa_stride,
                        tile.kv_start_pos, ws.sh_tmp_mla,
                        ag_dsa ? ws.sh_tmp_dsa : nullptr, st);
                });
            }
            mla_kv_buf = ws.sh_tmp_mla;
            dsa_kv_buf = ws.sh_tmp_dsa;
            mla_kv_cap = ws.sh_tmp_cap;
            dsa_kv_cap = ws.sh_tmp_dsa_cap;
        } else {
            CtxV6LayerPool& pool = args.ctx_pools[tile.mla_idx];
            mla_kv_buf = pool.d_mla_pages;
            dsa_kv_buf = pool.d_dsa_pages;
            mla_kv_cap = pool.cfg.max_context;
            dsa_kv_cap = pool.cfg.max_context;
        }

        KimiFastStatus commit_st = KIMI_FAST_OK;
        tmr->record(prof ? prof->ms_mla_kv : dummy_ms, [&]() {
            kimi::launch_mla_kv_norm_append(ws.mla_kva, L.kv_norm, mla_kv_buf,
                                            tile.kv_start_pos, mla_kv_cap, nullptr, tile.sub_m, st, nullptr);
            const bool do_dsa_k = (L.w_idx_wk && L.idx_knorm_w && L.idx_knorm_b);
            if (do_dsa_k) {
                kimi::launch_dsa_k_norm_append(ws.idx_k, L.idx_knorm_w, L.idx_knorm_b, dsa_kv_buf,
                                               tile.kv_start_pos, dsa_kv_cap, nullptr, tile.sub_m, st, nullptr);
            }
            if (use_sharded_bulk) {
                commit_st = args.sharded_bulk_kv->commit_fn(
                    args.sharded_bulk_kv->user, tile.mla_idx,
                    mla_kv_buf + uint64_t(tile.kv_start_pos) * 576ull,
                    do_dsa_k ? (dsa_kv_buf + uint64_t(tile.kv_start_pos) * KIMI_IDX_DIM) : nullptr,
                    tile.sub_m, st);
            }
        });
        if (commit_st != KIMI_FAST_OK) {
            drain_all();
            return commit_st;
        }

        const uint32_t dense_m = (tile.kv_start_pos >= KIMI_IDX_KEEP)
            ? 0u
            : std::min<uint32_t>(tile.sub_m, KIMI_IDX_KEEP - tile.kv_start_pos);

        if (dense_m > 0u) {
            if (dense_m == tile.sub_m) {
                prof_mla_path = use_sharded_bulk ? "1s_dense" : "loc_dense";
            }
            tmr->record(prof ? prof->ms_mla_flash : dummy_ms, [&]() {
                ok = kimi_v7::launch_flash_mla_unabsorbed_v7(
                    ws.mla_qb, mla_kv_buf, L.kv_b_bf16, ws.g_raw,
                    nullptr, 0u, tile.kv_start_pos, dense_m, tile.kv_start_pos + dense_m,
                    ws.attn_out, ws.attn_fp8, ws.attn_sc,
                    ws.mla_sc, st, nullptr, L.wuk_stride_rows, L.wuv_packed);
            });
            if (!ok) return fail_cuda("mla_flash_dense", l);
            prof_mla_slabs++;
        }

        if (dense_m < tile.sub_m) {
            const bool any_slab_prunes = (ws.cfg.enable_dsa_pruning && dsa_policy.prune_prefix(tile.sub_tot_kv));
            if (any_slab_prunes) {
#if KIMI_PREFILL_DSA_THRESH
                if (ws.dsa_sc.trace) ++ws.dsa_sc.trace->bounds;
#endif
                tmr->record(prof ? prof->ms_dsa_tc : dummy_ms, [&]() {
                    ok = kimi_v7::launch_dsa_build_page_bounds_v7(
                        dsa_kv_buf, tile.sub_tot_kv, ws.d_dsa_bounds, st);
                });
                if (!ok) return fail_cuda("dsa_bounds", l);
            }

            const uint32_t dsa_slab = ws.cfg.dsa_slab_m;
            for (uint32_t q0 = dense_m; q0 < tile.sub_m; q0 += dsa_slab) {
                uint32_t qm = std::min<uint32_t>(dsa_slab, tile.sub_m - q0);
                uint32_t slab_start_pos = tile.kv_start_pos + q0;
                uint32_t slab_kv_len    = slab_start_pos + qm;
                kimi_v7::DsaPruneStats pstats{};
                uint32_t do_prune = (ws.cfg.enable_dsa_pruning && dsa_policy.prune_prefix(slab_kv_len)) ? 1u : 0u;
                tmr->record(prof ? prof->ms_dsa_tc : dummy_ms, [&]() {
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

            if (tile.use_absorbed_sparse) {
                prof_mla_path = use_sharded_bulk ? "1s_abs" : "loc_abs";
                uint32_t abs_slab = std::min<uint32_t>(tile.abs_max_m, 2048u);
                abs_slab = std::max<uint32_t>(64u, (abs_slab / 64u) * 64u);
                for (uint32_t q0 = dense_m; q0 < tile.sub_m; q0 += abs_slab) {
                    uint32_t qm = std::min<uint32_t>(abs_slab, tile.sub_m - q0);
                    uint32_t slab_start_pos = tile.kv_start_pos + q0;
                    uint32_t slab_kv_len    = slab_start_pos + qm;
                    const size_t   q_abs_bytes = align256(size_t(qm) * ABS_ROW_BYTES);
                    __nv_bfloat16* q_abs_buf   = reinterpret_cast<__nv_bfloat16*>(ws.w_stage_attn);
                    __nv_bfloat16* o_abs_buf   = reinterpret_cast<__nv_bfloat16*>(ws.w_stage_attn + q_abs_bytes);
                    tmr->record(prof ? prof->ms_mla_flash : dummy_ms, [&]() {
                        ok = kimi_v7::launch_mla_absorbed_topk_tc_v7(
                            ws.mla_qb + uint64_t(q0) * (KIMI_HEADS_TP6 * kimi_v7::MLA_V7_Q_DIM),
                            mla_kv_buf, L.kv_b_bf16, L.wuv_packed,
                            ws.g_raw + uint64_t(q0) * KIMI_KDA_OUT_TP6,
                            ws.dsa_topk_pos + uint64_t(q0) * KIMI_IDX_KEEP,
                            /*pos_to_uidx=*/nullptr,
                            qm, slab_kv_len, tile.sub_tot_kv, KIMI_IDX_KEEP, slab_start_pos,
                            q_abs_buf, o_abs_buf,
                            ws.attn_out + uint64_t(q0) * KIMI_KDA_OUT_TP6,
                            ws.attn_fp8 + uint64_t(q0) * KIMI_KDA_OUT_TP6,
                            ws.attn_sc  + uint64_t(q0) * (KIMI_KDA_OUT_TP6 / 32u),
                            L.wuk_stride_rows, st);
                    });
                    if (!ok) return fail_cuda("mla_flash_abs_sparse", l);
                    prof_mla_slabs++;
                }
            } else {
                prof_mla_path = use_sharded_bulk ? "1s_unabs" : "loc_unabs";
                row_coupled_paths++;
                uint32_t worst_mask_words = (tile.sub_tot_kv + 63u) >> 6u;
                if (worst_mask_words == 0u) worst_mask_words = 1u;
                uint32_t mla_slab = static_cast<uint32_t>(ws.su_sc.max_mask_u64 / size_t(worst_mask_words));
                if (mla_slab < 64u) mla_slab = 64u;
                mla_slab = (mla_slab / 64u) * 64u;

                for (uint32_t q0 = dense_m; q0 < tile.sub_m; q0 += mla_slab) {
                    uint32_t qm = std::min<uint32_t>(mla_slab, tile.sub_m - q0);
                    uint32_t slab_start_pos = tile.kv_start_pos + q0;
                    uint32_t slab_kv_len    = slab_start_pos + qm;
                    uint32_t num_active     = 0u;

                    tmr->record(prof ? prof->ms_dsa_tc : dummy_ms, [&]() {
                        ok = kimi_v7::launch_build_mla_sparse_union_v7(
                            ws.dsa_topk_pos + uint64_t(q0) * KIMI_IDX_KEEP,
                            qm, KIMI_IDX_KEEP, slab_kv_len,
                            ws.su_sc, &num_active, st);
                    });
                    if (!ok) return fail_cuda("mla_sparse_union", l);

                    tmr->record(prof ? prof->ms_mla_flash : dummy_ms, [&]() {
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
                    prof_mla_slabs++;
                    prof_mla_u_sum += num_active;
                    prof_mla_u_cnt++;
                }
            }
        }
        return KIMI_FAST_OK;
    }

    // KDA layer `kda_idx`'s share of the chunk's interior checkpoints: its layer in every checkpoint slot.
    kimi_v7::KdaWyCheckpoints layer_kda_ckpts(uint32_t kda_idx) const {
        static_assert(PrefillV7RunArgs::kKdaCkptMax == kimi_v7::KDA_WY_MAX_CKPTS, "one KDA checkpoint table size");
        kimi_v7::KdaWyCheckpoints ck{};
        ck.n = args.kda_ckpt_count;
        for (uint32_t i = 0u; i < ck.n; i++) {
            ck.rows[i]  = args.kda_ckpt_rows[i];
            ck.state[i] = args.kda_ckpt_state[i]
                ? args.kda_ckpt_state[i] + uint64_t(kda_idx) * PrefillV7RunArgs::kKdaCkptStateFloats : nullptr;
            ck.conv[i]  = args.kda_ckpt_conv[i]
                ? args.kda_ckpt_conv[i] + uint64_t(kda_idx) * PrefillV7RunArgs::kKdaCkptConvElems : nullptr;
        }
        return ck;
    }

#if KIMI_PREFILL_KDA_L2
    bool run_kda_range(const kimi::LoadedLayer& L, uint32_t idx, uint32_t rows,
                       const kimi_v7::KdaWyCheckpoints& ck, kimi_v7::KdaWyRange range) {
        constexpr size_t hist = 3u * KIMI_KDA_OUT_TP6;
        auto launch = [&](float* state, __nv_bfloat16* ch, __nv_bfloat16* out, uint8_t* fp8,
                          uint8_t* scales, const kimi_v7::KdaWyCheckpoints& cps, kimi_v7::KdaWyRange r) {
            return kimi_v7::launch_kda_wy_prefill_v7(
                ws.q_raw, ws.k_raw, ws.v_raw, ws.g_raw, ws.fb_out, ws.b_out,
                L.conv_q, L.conv_k, L.conv_v, L.dt_bias, L.a_log, L.o_norm, ch, ch + hist, ch + 2 * hist,
                state, out, fp8, scales, rows, ws.kda_sc, st, kda_inter48_ovr, cps.n ? &cps : nullptr, args.kda_turbo_fp16, r);
        };
        float* state = args.kda_states[idx];
        auto* ch = args.conv_hist[idx];
#if KIMI_PREFILL_KDA_L2_CHECK
        constexpr size_t state_bytes = KIMI_HEADS_TP6 * KIMI_HEAD_DIM * KIMI_HEAD_DIM * sizeof(float);
        auto& ref = ws.kda_check;
        if (range.begin == 0) {
            ref.ck.n = ck.n;
            for (uint32_t i = 0; i < ck.n; ++i) ref.ck.rows[i] = ck.rows[i];
            if (cudaMemcpyAsync(ref.state, state, state_bytes, cudaMemcpyDeviceToDevice, st) != cudaSuccess ||
                cudaMemcpyAsync(ref.hist, ch, 3 * hist * 2, cudaMemcpyDeviceToDevice, st) != cudaSuccess ||
                !launch(ref.state, ref.hist, ref.out, ref.fp8, ref.scales, ref.ck,
                        {0, 0, kimi_v7::KDA_WY_MAX_SUB})) return false;
        }
#endif
        if (args.kda_wy_reference) range.slab = kimi_v7::KDA_WY_MAX_SUB;
        if (!launch(state, ch, ws.attn_out, ws.attn_fp8, ws.attn_sc, ck, range)) return false;
#if KIMI_PREFILL_KDA_L2_CHECK
        uint32_t end = range.end ? range.end : rows;
        size_t off = size_t(range.begin) * KIMI_KDA_OUT_TP6;
        size_t n = size_t(end - range.begin) * KIMI_KDA_OUT_TP6;
        if (!ref.compare(ref.out + off, ws.attn_out + off, n * 2, st) ||
            !ref.compare(ref.fp8 + off, ws.attn_fp8 + off, n, st) ||
            !ref.compare(ref.scales + off / 32, ws.attn_sc + off / 32, n / 32, st)) return false;
        if (end == rows) {
            for (uint32_t i = 0; i < ck.n; ++i)
                if (!ref.compare(ref.ck.state[i], ck.state[i], state_bytes, st) ||
                    !ref.compare(ref.ck.conv[i], ck.conv[i], 3 * hist * 2, st)) return false;
            return ref.compare(ref.state, state, state_bytes, st) && ref.compare(ref.hist, ch, 3 * hist * 2, st);
        }
#endif
        return true;
    }
#endif

#if KIMI_PREFILL_DSA_THRESH_CHECK
    KimiFastStatus checked_kv_view(const MlaTile& tile, bool sharded, KvCheckView& v) {
        if (sharded) {
            const auto& sb = *args.sharded_bulk_kv;
            const __nv_bfloat16 *mla{}, *dsa{};
            auto rc = sb.layer_view_fn(sb.user, tile.mla_idx, &mla, &v.mla_stride, &dsa, &v.dsa_stride, st);
            if (rc != KIMI_FAST_OK) return rc;
            v.mla = const_cast<__nv_bfloat16*>(mla);
            v.dsa = const_cast<__nv_bfloat16*>(dsa);
            v.pages = sb.seq_gpages_dev;
            v.page_cap = sb.max_local_pages;
            v.rank = args.comm_mem->rank;
            v.world = args.comm_mem->ranks;
            if (!v.pages) return KIMI_FAST_ERR_INVALID_ARG;
        } else {
            auto& pool = args.ctx_pools[tile.mla_idx];
            if (tile.sub_tot_kv > pool.cfg.max_context) return KIMI_FAST_ERR_INVALID_ARG;
            v.mla = pool.d_mla_pages;
            v.dsa = pool.d_dsa_pages;
            v.mla_stride = 256u * 576u;
            v.dsa_stride = 256u * KIMI_IDX_DIM;
        }
        if (!tile.L.w_idx_wk || !tile.L.idx_knorm_w || !tile.L.idx_knorm_b) v.dsa = nullptr;
        return v.mla ? KIMI_FAST_OK : KIMI_FAST_ERR_INVALID_ARG;
    }

    KimiFastStatus check_selector(const MlaTile& tile, bool two, bool bulk) {
        KvCheckView kv;
        auto rc = checked_kv_view(tile, two || bulk, kv);
        if (rc != KIMI_FAST_OK) return rc;
        auto* kv_ref = ws.threshold_ref + size_t(tile.sub_m) * threshold_output_words;
        auto kv_pass = [&](KvCheckPass pass, unsigned* count = nullptr) {
            check_appended_kv<<<tile.sub_m, 256, 0, st>>>(kv, tile.kv_start_pos, kv_ref, pass, count);
            return cudaGetLastError() == cudaSuccess;
        };
        if (!kv_pass(KvCheckPass::save)) return fail_cuda("dsa_save_kv", tile.l);
        const auto candidate = dsa_policy;
        const auto before = row_coupled_paths;
        const auto cap = stage1_kv_cap;
        const auto timing = tmr->on;
        const auto telemetry = prof;
        const auto stats = want_dsa_stats;
        bool ref_dsa, ref_bulk, ref_two;
        legacy_dsa = true;
        dsa_policy = kimi_v7::legacy_dsa_dispatch;
        stage1_kv_cap = std::min({dsa_policy.two_stage, ws.sh_tmp_cap, ws.sh_tmp_dsa_cap});
        compute_mla_dispatch(tile.L, tile.kv_start_pos, tile.sub_m, ref_dsa, ref_bulk, ref_two);
        tmr->on = false;
        prof = nullptr;
        want_dsa_stats = false;
        auto* trace = ws.dsa_sc.trace;
        ws.dsa_sc.trace = nullptr;
        rc = ref_two ? run_two_stage_mla(tile) : run_single_stage_mla(tile, ref_dsa, ref_bulk);
        ws.dsa_sc.trace = trace;
        tmr->on = timing;
        prof = telemetry;
        want_dsa_stats = stats;
        stage1_kv_cap = cap;
        dsa_policy = candidate;
        legacy_dsa = false;
        row_coupled_paths = before;
        if (rc != KIMI_FAST_OK) return rc;

        // Dense leading rows have no DSA list. All other words are live layer outputs.
        unsigned dense = tile.kv_start_pos < KIMI_IDX_KEEP
            ? std::min(tile.sub_m, KIMI_IDX_KEEP - tile.kv_start_pos) : 0u;
        unsigned chans = tile.sub_m * KIMI_KDA_OUT_TP6;
        unsigned words[] = {(tile.sub_m - dense) * KIMI_IDX_KEEP, chans / 2, chans / 4, chans / 128};
        void* outputs[] = {ws.dsa_topk_pos + size_t(dense) * KIMI_IDX_KEEP, ws.attn_out, ws.attn_fp8, ws.attn_sc};
        size_t offset = 0;
        for (unsigned i = 0; i < 4; ++i) {
            if (words[i]) save_and_poison<<<(words[i] + 255) / 256, 256, 0, st>>>(
                static_cast<unsigned*>(outputs[i]), ws.threshold_ref + offset, words[i]);
            offset += words[i];
        }
        if (!kv_pass(KvCheckPass::restore)) return fail_cuda("dsa_restore_kv", tile.l);
        if (two || bulk) {
            const size_t first = two ? 0u : tile.kv_start_pos;
            if (cudaMemsetAsync(ws.sh_tmp_mla + first * 576, 0xff, size_t(tile.sub_m) * 1152, st) != cudaSuccess ||
                cudaMemsetAsync(ws.sh_tmp_dsa + first * KIMI_IDX_DIM, 0xff,
                                size_t(tile.sub_m) * KIMI_IDX_DIM * sizeof(__nv_bfloat16), st) != cudaSuccess)
                return fail_cuda("dsa_clear_append", tile.l);
        }
        rc = two ? run_two_stage_mla(tile) : run_single_stage_mla(tile, true, bulk);
        if (rc != KIMI_FAST_OK) return rc;
        unsigned* count = ws.dsa_sc.d_wave_pos;
        if (cudaMemsetAsync(count, 0, 2 * sizeof(unsigned), st) != cudaSuccess) return fail_cuda("dsa_count", tile.l);
        if (!kv_pass(KvCheckPass::compare, count)) return fail_cuda("dsa_compare_kv", tile.l);
        offset = 0;
        for (unsigned i = 0; i < 4; ++i) {
            if (words[i]) dsa_check_positions_kernel<<<(words[i] + 255) / 256, 256, 0, st>>>(
                ws.threshold_ref + offset, static_cast<const unsigned*>(outputs[i]), words[i], count);
            offset += words[i];
        }
        if (cudaGetLastError() != cudaSuccess) return fail_cuda("dsa_compare", tile.l);
        auto* totals = ws.h_act_cnts_pinned;
        if (rdma) {
            rc = collectives.read_dsa_rank_words(count, st, ws.dsa_sc.d_wave_scores, 2);
            if (rc != KIMI_FAST_OK) { drain_all(); return rc; }
        } else if (cudaMemcpyAsync(totals, count, 2 * sizeof(unsigned), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
                   cudaStreamSynchronize(st) != cudaSuccess) return fail_cuda("dsa_read_count", tile.l);
        for (unsigned r = 0; r < (rdma ? args.comm_mem->ranks : 1u); ++r) {
            ws.threshold_bad += totals[2 * r];
            ws.threshold_entries += offset + totals[2 * r + 1];
        }
        return KIMI_FAST_OK;
    }
#endif

    KimiFastStatus run_attn_core(const kimi::LoadedLayer& L, uint32_t l, uint32_t sub_m,
                                 uint32_t kv_start_pos, uint32_t kda_idx, uint32_t mla_idx
#if KIMI_PREFILL_KDA_L2
                                 , kimi_v7::KdaWyRange range = {}
#endif
                                 ) {
        const uint32_t sub_tot_kv = kv_start_pos + sub_m;
        bool ok = true;
        if (!L.is_mla) {
            if (!args.kda_states || !args.conv_hist) {
                drain_all();
                return KIMI_FAST_ERR_INVALID_ARG;
            }
#if !KIMI_PREFILL_KDA_L2
            __nv_bfloat16* ch = args.conv_hist[kda_idx];
#endif
            const kimi_v7::KdaWyCheckpoints ckpts = layer_kda_ckpts(kda_idx);
            tmr->record(prof ? prof->ms_kda_core : dummy_ms, [&]() {
#if KIMI_PREFILL_KDA_L2
                ok = run_kda_range(L, kda_idx, sub_m, ckpts, range);
#else
                ok = kimi_v7::launch_kda_wy_prefill_v7(
                    ws.q_raw, ws.k_raw, ws.v_raw, ws.g_raw, ws.fb_out, ws.b_out,
                    L.conv_q, L.conv_k, L.conv_v, L.dt_bias, L.a_log, L.o_norm,
                    ch, ch + 3u * 2048u, ch + 6u * 2048u,
                    args.kda_states[kda_idx], ws.attn_out, ws.attn_fp8, ws.attn_sc,
                    sub_m, ws.kda_sc, st, kda_inter48_ovr, ckpts.n > 0u ? &ckpts : nullptr, args.kda_turbo_fp16);
#endif
            });
            if (!ok) return fail_cuda("kda_wy", l);
            return KIMI_FAST_OK;
        }

        bool need_dsa = false, use_sharded_bulk = false, use_sharded_2stage = false;
        compute_mla_dispatch(L, kv_start_pos, sub_m, need_dsa, use_sharded_bulk, use_sharded_2stage);
        // Carve strictly disjoint q_abs_buf & o_abs_buf from ws.w_stage_attn
        // (guaranteed >= align256(max(u_kda, u_mla, u_ar, u_dense)), dead throughout run_attn_core,
        //  100% non-aliasing with all live MLA/DSA/sh_tmp/su_sc/bank/norm/proj buffers!).
        const uint32_t abs_max_m = (ws.w_stage_attn != nullptr)
            ? static_cast<uint32_t>(ws.w_stage_attn_bytes / (2ull * ABS_ROW_BYTES))
            : 0u;
        const bool use_absorbed_sparse =
            (L.kv_b_bf16 != nullptr) &&
            (L.wuk_stride_rows != 128u || L.wuv_packed != nullptr) &&
            (sub_tot_kv > KIMI_IDX_KEEP) &&
            (abs_max_m >= 64u);
        const MlaTile tile{L, l, sub_m, kv_start_pos, mla_idx, sub_tot_kv, abs_max_m, use_absorbed_sparse};
#if KIMI_PREFILL_DSA_THRESH_CHECK
        if (check_dispatch && !legacy_dsa && need_dsa && (!sharded_mla || use_sharded_bulk || use_sharded_2stage))
            return check_selector(tile, use_sharded_2stage, use_sharded_bulk);
#endif
        if (use_sharded_2stage) {
            return run_two_stage_mla(tile);
        } else if (sharded_mla && !use_sharded_bulk) {
            prof_mla_path = "sh_cb";
            row_coupled_paths++;
            KimiFastStatus sh_st = KIMI_FAST_OK;
            tmr->record(prof ? prof->ms_mla_flash : dummy_ms, [&]() {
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
            return run_single_stage_mla(tile, need_dsa, use_sharded_bulk);
        }
        return KIMI_FAST_OK;
    }

    KimiFastStatus run_attn_sub(const kimi::LoadedLayer& L, uint32_t l,
                                uint32_t r0, uint32_t sub_m, uint32_t kv_start_pos,
                                uint32_t prev_bank_cnt, uint32_t kda_idx, uint32_t mla_idx) {
        if (seq_sp) {
            tmr->record(prof ? prof->ms_attn_res : dummy_ms, [&]() {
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
            tmr->record(prof ? prof->ms_comm : dummy_ms, [&]() {
                collectives.comm_sp_ag_mxfp8(sp_fp8_tmp, sp_sc_tmp, ws.norm_fp8, ws.norm_sc, M, KIMI_HIDDEN, st);
            });
        } else {
            tmr->record(prof ? prof->ms_attn_res : dummy_ms, [&]() {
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

        if (!L.is_mla) {
            if (!args.kda_states || !args.conv_hist) { drain_all(); return KIMI_FAST_ERR_INVALID_ARG; }
            if (!run_kda_input_projs(L, r0, sub_m, ws.w_stage_attn, ws.w_stage_attn_bytes, nullptr, false)) {
                return fail_cuda("kda_gemms", l);
            }
        } else {
            bool need_dsa = false, use_sharded_bulk = false, use_sharded_2stage = false;
            compute_mla_dispatch(L, kv_start_pos, sub_m, need_dsa, use_sharded_bulk, use_sharded_2stage);
            const bool need_idx_w_f32 = (!sharded_mla || use_sharded_bulk || use_sharded_2stage);
            if (!run_mla_input_projs(L, r0, sub_m, need_dsa, need_idx_w_f32,
                                     ws.w_stage_attn, ws.w_stage_attn_bytes, nullptr, false)) {
                return fail_cuda("mla_gemms", l);
            }
        }

        KimiFastStatus cst = run_attn_core(L, l, sub_m, kv_start_pos, kda_idx, mla_idx);
        if (cst != KIMI_FAST_OK) return cst;

#if KIMI_PREFILL_DSA_THRESH
        if (dsa_snapshot) {
            uint8_t* dst = dsa_snapshot;
            const size_t channels = size_t(sub_m) * KIMI_KDA_OUT_TP6;
            auto save = [&](const void* src, size_t bytes) {
                auto rc = cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, st);
                dst += bytes;
                return rc == cudaSuccess;
            };
            if (!save(ws.dsa_topk_pos, size_t(sub_m) * KIMI_IDX_KEEP * sizeof(unsigned)) ||
                !save(ws.attn_out, channels * 2) || !save(ws.attn_fp8, channels) || !save(ws.attn_sc, channels / 32))
                return fail_cuda("dsa_layer_snapshot", l);
        }
#endif
        bool ok = true;
        tmr->record(prof ? prof->ms_oproj : dummy_ms, [&]() {
            ok = run_mxfp8_gemm(ws.attn_fp8, ws.attn_sc, L.w_o, L.s_o,
                                ws.proj_out + uint64_t(r0) * KIMI_HIDDEN,
                                sub_m, KIMI_HIDDEN, 2048u, ws.w_stage_attn, ws.w_stage_attn_bytes);
        });
        if (!ok) return fail_cuda("o_proj", l);
        return KIMI_FAST_OK;
    }

#if KIMI_PREFILL_DOWN_OWNER_ROWS
    // The local shard is either already in v7 format or repacked into the existing 6 MiB FFN stage.
    bool project_owner_down(const PrefillLayer& layer, uint32_t rows) {
        const auto& L = layer.L;
        kimi_v7::Mxfp8WeightV7 w[KIMI_TP_RANKS]{};
        if (try_repack_single(L.w_down_proj, L.s_down_proj, L.down_count, KIMI_HIDDEN,
                              ffn_stage_ptr, ffn_stage_cap, w[sp_rank], nullptr) != StageRepack::kReady) return false;
        for (uint32_t r = 0; r < KIMI_TP_RANKS; ++r) {
            if (r == sp_rank) continue;
            auto* p = const_cast<uint8_t*>(rep->layers[layer.l].down_peer[r]);
            w[r] = {owner_down::cols(r), KIMI_HIDDEN, reinterpret_cast<uint2*>(p),
                    reinterpret_cast<uint16_t*>(p + owner_down::weight_bytes(r))};
        }
#if KIMI_PREFILL_DOWN_OWNER_ROWS_CHECK
        // Match the original columns on all rows, including the unstaged kernel for short L1 inputs.
        const uint32_t first = pingpong_active ? pp_M0 : M;
        auto reference = [&](uint32_t begin, uint32_t count) {
            if (count < 256u && !args.weights_v7_repacked) {
                return run_mxfp8_gemm(ws.norm_fp8 + size_t(begin) * KIMI_HIDDEN,
                    ws.norm_sc + size_t(begin) * (KIMI_HIDDEN / 32), L.w_down_proj, L.s_down_proj,
                    ws.down_loc + size_t(begin) * L.down_count, count, L.down_count, KIMI_HIDDEN, nullptr, 0);
            }
            return kimi_v7::launch_dense_mxfp8_prefill_v7(ws.norm_fp8 + size_t(begin) * KIMI_HIDDEN,
                ws.norm_sc + size_t(begin) * (KIMI_HIDDEN / 32), w[sp_rank],
                ws.down_loc + size_t(begin) * L.down_count, count, st);
        };
        if (!reference(0, first) || (pingpong_active && !reference(first, pp_M1))) return false;
#endif
        return owner_down::project(w, ws.sp_fp8_buf, ws.sp_sc_buf, ws.down_lat, rows,
            owner_down::max_rows(pingpong_active ? pp_M0 : M, pingpong_active ? pp_M1 : 0), st);
    }

    bool pack_owner_region(uint32_t begin, uint32_t owned_begin, uint32_t count,
                           uint32_t packed_begin, uint32_t packed_rows) {
        // The router and shared FFN use norm_bf16. One wire row fits in each unused SP BF16 row.
        static_assert(owner_down::wire_cols <= KIMI_HIDDEN);
        auto* send = ws.sp_bf16_buf;
        const auto* winners = reinterpret_cast<const CommV5RouterCand*>(ws.r_cands) +
                              size_t(begin + owned_begin) * KIMI_TOP_K;
        const float rs = args.dr_desc->route_scale;
        owner_down::pack<<<count, 256, 0, st>>>(ws.down_lat, packed_rows, packed_begin, winners,
                                                rs == 0.0f ? 1.0f : rs, send);
        return cudaGetLastError() == cudaSuccess;
    }

    bool gather_owner_region(uint32_t begin, uint32_t region, uint32_t owned_begin,
                             uint32_t count, uint32_t packed_begin, uint32_t packed_rows) {
        if (!pack_owner_region(begin, owned_begin, count, packed_begin, packed_rows)) return false;
        // The attention output projection has finished on both streams. One wire row fits in its BF16 row.
        collectives.comm_sp_ag_bf16(ws.sp_bf16_buf, nullptr, nullptr, ws.proj_out + size_t(begin) * owner_down::wire_cols,
                                    nullptr, nullptr, region, owner_down::wire_cols, st);
        return true;
    }

    KimiFastStatus finish_owner_down(const PrefillLayer& layer) {
        const uint32_t rows = pingpong_active ? my_pp_rows : my_rows;
        bool ok = true;
        tmr->record(prof ? prof->ms_down_proj : dummy_ms, [&]() { ok = project_owner_down(layer, rows); });
        if (!ok) return fail_cuda("project_owner_down", layer.l);
        tmr->record(prof ? prof->ms_comm : dummy_ms, [&]() {
            if (pingpong_active) {
                ok = gather_owner_region(0, pp_M0, h0_r0, my_h0, 0, rows) &&
                     gather_owner_region(pp_M0, pp_M1, h1_r0, my_h1, my_h0, rows);
            } else {
                ok = gather_owner_region(0, M, my_r0, rows, 0, rows);
            }
            if (!ok) return;
            unsigned long long* counts = nullptr;
#if KIMI_PREFILL_DOWN_OWNER_ROWS_CHECK
            collectives.comm_dr_ag_rows(M, layer.L.down_count, st);
            counts = rep->down_counts;
#endif
            owner_down::unpack<<<M, 256, 0, st>>>(ws.proj_out, ws.down_lat, ws.topk_ids, ws.topk_gates, counts);
            ok = cudaGetLastError() == cudaSuccess;
        });
        return ok ? KIMI_FAST_OK : fail_cuda("gather_owner_down", layer.l);
    }

    // The two owner slices are adjacent in the SP buffers, even when their global ranges are disjoint.
    void owner_norm_ready(uint32_t packed_begin, uint32_t begin, uint32_t region, cudaStream_t stream) {
#if KIMI_PREFILL_DOWN_OWNER_ROWS_CHECK
        collectives.comm_sp_ag_mxfp8(ws.sp_fp8_buf + size_t(packed_begin) * KIMI_HIDDEN,
                                     ws.sp_sc_buf + size_t(packed_begin) * (KIMI_HIDDEN / 32),
                                     ws.norm_fp8 + size_t(begin) * KIMI_HIDDEN,
                                     ws.norm_sc + size_t(begin) * (KIMI_HIDDEN / 32), region, KIMI_HIDDEN, stream);
#else
        (void)packed_begin;
        (void)begin;
        (void)region;
        (void)stream;
#endif
    }
#endif

    // bf16_out (MLP norm only): row-local BF16 destination when the router and shared FFN run on the row
    // owner; nullptr keeps the BF16 rows in sp_bf16_tmp for the BF16+MXFP8 all-gather.
    void launch_pp_attn_res_norm_half(const kimi::LoadedLayer& layer_ref,
                                      uint32_t cand_cnt,
                                      uint32_t bank_row_off,
                                      uint32_t rows_half,
                                      bool is_mlp,
                                      cudaStream_t cst,
                                      __nv_bfloat16* bf16_out = nullptr) {
        if (rows_half == 0u) return;
        kimi::AttnResPtrs ap{};
        ap.num_cands = cand_cnt;
        for (uint32_t b = 0u; b < cand_cnt; b++) {
            ap.cands[b] = ws.bank[b] + uint64_t(bank_row_off) * KIMI_HIDDEN;
        }
        if (is_mlp) {
            kimi::launch_attn_res_norm(
                ap, layer_ref.mlp_res_norm, layer_ref.mlp_res_proj, layer_ref.post_attn_ln,
                bf16_out ? bf16_out : sp_bf16_tmp,
#if KIMI_PREFILL_DOWN_OWNER_ROWS
                owner_down_layer ? ws.sp_fp8_buf + size_t(bank_row_off) * KIMI_HIDDEN : sp_fp8_tmp,
                owner_down_layer ? ws.sp_sc_buf + size_t(bank_row_off) * (KIMI_HIDDEN / 32) : sp_sc_tmp,
#else
                sp_fp8_tmp,
                sp_sc_tmp,
#endif
                nullptr, rows_half, cst);
        } else {
            kimi::launch_attn_res_norm(
                ap, layer_ref.attn_res_norm, layer_ref.attn_res_proj, layer_ref.input_ln,
                sp_bf16_tmp, sp_fp8_tmp, sp_sc_tmp, nullptr, rows_half, cst);
        }
    }

    KimiFastStatus route_first_half_moe(PrefillLayer& layer) {
        const auto& L = layer.L;
        const uint32_t l = layer.l;
        if (cudaStreamWaitEvent(st, ws.ev_pp_b, 0) != cudaSuccess) {
            return fail_cuda("pp_w1_wait_b", l);
        }
        bool ok_h0 = true;
        const PrefillReplicaLayer* rsh = sh_rep(L, l);
        const PrefillReplicaLayer* rrt = rt_rep(L, l);
        if (tp6_sharded) {
            tmr->record(prof ? prof->ms_router : dummy_ms, [&]() {
                ok_h0 = rrt
                    ? run_router_replica(*rrt, own_x(true, 0u), my_h0, h0_r0, pp_M0, ws.r_cands, ws.r_scr, st)
                    : kimi_v7::launch_router_bf16_tc_local_prefill_v7(
                          ws.norm_bf16, L.w_router, L.router_bias,
                          L.router_offset, L.router_count,
                          ws.r_cands, ws.r_scr, pp_M0, st);
            });
            if (!ok_h0) return fail_cuda("router_tp6_h0", l);

#if KIMI_PREFILL_DOWN_OWNER_ROWS
            if (owner_down_layer) {
                layer.pp_moe_h0_done = true;
                return KIMI_FAST_OK;  // project both owner slices after H1 normalization and routing
            }
#endif
            const StageRepack dn_rp = (pp_M0 >= 256u && pp_M1 >= 256u)
                ? try_repack_single(L.w_down_proj, L.s_down_proj, L.down_count, KIMI_HIDDEN,
                                    ffn_stage_ptr, ffn_stage_cap, layer.pp_wv7_dn, nullptr)
                : StageRepack::kNoStage;
            if (dn_rp == StageRepack::kFailed) return fail_cuda("down_proj_tp6_repack", l);
            const bool dn_cached = (dn_rp == StageRepack::kReady);
            tmr->record(prof ? prof->ms_down_proj : dummy_ms, [&]() {
                if (dn_cached) {
                    ok_h0 = kimi_v7::launch_dense_mxfp8_prefill_v7(ws.norm_fp8, ws.norm_sc, layer.pp_wv7_dn, ws.down_loc, pp_M0, st);
                } else {
                    ok_h0 = run_mxfp8_gemm(ws.norm_fp8, ws.norm_sc, L.w_down_proj, L.s_down_proj,
                                           ws.down_loc, pp_M0, L.down_count, KIMI_HIDDEN, ffn_stage_ptr, ffn_stage_cap);
                }
            });
            if (!ok_h0) return fail_cuda("down_proj_tp6_h0", l);
        } else {
            tmr->record(prof ? prof->ms_router : dummy_ms, [&]() {
                ok_h0 = kimi_v7::launch_router_bf16_tc_prefill_v7(
                    ws.norm_bf16, L.w_router, L.router_bias,
                    ws.topk_ids, ws.topk_gates, ws.r_scr, pp_M0, L.router_count, st);
            });
            if (!ok_h0) return fail_cuda("router_full_h0", l);

            const StageRepack dn_rp = (pp_M0 >= 256u && pp_M1 >= 256u)
                ? try_repack_single(L.w_down_proj, L.s_down_proj, KIMI_ROUTED_HIDDEN, KIMI_HIDDEN,
                                    ffn_stage_ptr, ffn_stage_cap, layer.pp_wv7_dn, nullptr)
                : StageRepack::kNoStage;
            if (dn_rp == StageRepack::kFailed) return fail_cuda("down_proj_repack", l);
            const bool dn_cached = (dn_rp == StageRepack::kReady);
            tmr->record(prof ? prof->ms_down_proj : dummy_ms, [&]() {
                if (dn_cached) {
                    ok_h0 = kimi_v7::launch_dense_mxfp8_prefill_v7(ws.norm_fp8, ws.norm_sc, layer.pp_wv7_dn, ws.down_lat, pp_M0, st);
                } else {
                    ok_h0 = run_mxfp8_gemm(ws.norm_fp8, ws.norm_sc, L.w_down_proj, L.s_down_proj,
                                           ws.down_lat, pp_M0, KIMI_ROUTED_HIDDEN, KIMI_HIDDEN, ffn_stage_ptr, ffn_stage_cap);
                }
            });
            if (!ok_h0) return fail_cuda("down_proj_h0", l);
        }
        // Router-replica layers run the replicated shared FFN of both halves together with H1 (packed rows).
        if (L.shared_gate_k2 && !(rsh && rrt)) {
            tmr->record(prof ? prof->ms_shared_k2 : dummy_ms, [&]() {
                ok_h0 = rsh
                    ? run_shared_replica(*rsh, own_x(false, 0u), my_h0, owner_sh, st)
                    : kimi_v7::launch_shared_k2_prefill_v7(
                          ws.norm_bf16, L.shared_gate_k2, L.shared_up_k2, L.shared_down_k2,
                          L.shared_scales, ws.shared_f32, pp_M0, ws.shk2_sc, st);
            });
            if (!ok_h0) return fail_cuda("shared_k2_h0", l);
        }
        layer.pp_moe_h0_done = true;
        return KIMI_FAST_OK;
    }

    bool normalize_pp_mlp_half(const PrefillLayer& layer, uint32_t half, bool rt_local) {
        const uint32_t packed = half ? my_h0 : 0u;
        const uint32_t begin = half ? pp_M0 : 0u;
        const uint32_t region = half ? pp_M1 : pp_M0;
        tmr->stream_record(st_side, prof ? prof->ms_attn_res : dummy_ms, [&]() {
            launch_pp_attn_res_norm_half(layer.L, bank_cnt + 1u, packed, half ? my_h1 : my_h0, true,
                                         st_side, rt_local ? own_x(true, half) : nullptr);
        });
        tmr->stream_record(st_side, prof ? prof->ms_comm : dummy_ms, [&]() {
#if KIMI_PREFILL_DOWN_OWNER_ROWS
            if (owner_down_layer) { owner_norm_ready(packed, begin, region, st_side); return; }
#endif
            const size_t elem = size_t(begin) * KIMI_HIDDEN;
            if (!layer.L.is_dense_ffn && !rt_local) {
                collectives.comm_sp_ag_bf16(sp_bf16_tmp, sp_fp8_tmp, sp_sc_tmp, ws.norm_bf16 + elem,
                                            ws.norm_fp8 + elem, ws.norm_sc + elem / 32, region, KIMI_HIDDEN, st_side);
            } else {
                collectives.comm_sp_ag_mxfp8(sp_fp8_tmp, sp_sc_tmp, ws.norm_fp8 + elem, ws.norm_sc + elem / 32,
                                             region, KIMI_HIDDEN, st_side);
            }
        });
        return cudaEventRecord(half ? args.ev_join : ws.ev_pp_b, st_side) == cudaSuccess;
    }

    KimiFastStatus join_pp_mlp(PrefillLayer& layer) {
        if (!layer.L.is_dense_ffn) {
            const auto rc = route_first_half_moe(layer);
            if (rc != KIMI_FAST_OK) return rc;
        }
        if (cudaStreamWaitEvent(st, args.ev_join, 0) != cudaSuccess) return fail_cuda("pp_w1_join", layer.l);
        side_pending = false;
        layer.pp_mlp_norm_ready = true;
        return KIMI_FAST_OK;
    }

#if KIMI_PREFILL_DOWN_OWNER_ROWS
    bool use_owner_down(const PrefillLayer& layer) const {
        return rep && rep->down && rt_rep(layer.L, layer.l) &&
               owner_down::all_have_rows(pingpong_active ? pp_M0 : M, pingpong_active ? pp_M1 : 0);
    }
#endif

    KimiFastStatus run_layer_attention(PrefillLayer& layer) {
        const auto& L = layer.L;
        const uint32_t l = layer.l;
#if KIMI_PREFILL_DOWN_OWNER_ROWS
        owner_down_layer = use_owner_down(layer);
#endif
        const bool writes = ((l % KIMI_ATTN_RES_BLOCK) == 0u);
        const uint32_t prev_bank_cnt = bank_cnt;
        if (writes && bank_cnt < KIMI_MAX_BANK) {
            bank_cnt++;
        }
        layer.prefix_ptr = ws.bank[bank_cnt];
        if (writes && !pp_next_preloaded) {
            const uint32_t zero_rows = pingpong_active ? my_pp_rows : (seq_sp ? my_rows : M);
            if (zero_rows > 0u &&
                cudaMemsetAsync(layer.prefix_ptr, 0, uint64_t(zero_rows) * KIMI_HIDDEN * 2ull, st) != cudaSuccess) {
                return fail_cuda("bank_zero", l);
            }
        }
        if (prof) {
            if (L.is_mla) prof->mla_layers++; else prof->kda_layers++;
        }

        // Window 1 overlaps attention with MLP normalization and all-gather.
        if (pingpong_active) {
            if (!pp_next_preloaded) {
                // Opening pre-attn norm+AG in 2 halves (H0 then H1) so ws.bank [H0|H1] layout matches all 93 layers!
                tmr->record(prof ? prof->ms_attn_res : dummy_ms, [&]() {
                    launch_pp_attn_res_norm_half(L, prev_bank_cnt + 1u, 0u, my_h0, false, st);
                });
                tmr->record(prof ? prof->ms_comm : dummy_ms, [&]() {
                    collectives.comm_sp_ag_mxfp8(sp_fp8_tmp, sp_sc_tmp, ws.norm_fp8, ws.norm_sc, pp_M0, KIMI_HIDDEN, st);
                });
                tmr->record(prof ? prof->ms_attn_res : dummy_ms, [&]() {
                    launch_pp_attn_res_norm_half(L, prev_bank_cnt + 1u, my_h0, my_h1, false, st);
                });
                tmr->record(prof ? prof->ms_comm : dummy_ms, [&]() {
                    collectives.comm_sp_ag_mxfp8(sp_fp8_tmp, sp_sc_tmp,
                                     ws.norm_fp8 + uint64_t(pp_M0) * KIMI_HIDDEN,
                                     ws.norm_sc  + uint64_t(pp_M0) * (KIMI_HIDDEN / 32u),
                                     pp_M1, KIMI_HIDDEN, st);
                });

                if (!L.is_mla) {
                    if (!args.kda_states || !args.conv_hist) { drain_all(); return KIMI_FAST_ERR_INVALID_ARG; }
                    if (!run_kda_input_projs(L, 0u, M, ws.w_stage_attn, ws.w_stage_attn_bytes, nullptr, false)) {
                        return fail_cuda("kda_gemms", l);
                    }
                } else {
                    bool need_dsa = false, use_sharded_bulk = false, use_sharded_2stage = false;
                    compute_mla_dispatch(L, start_pos, M, need_dsa, use_sharded_bulk, use_sharded_2stage);
                    const bool need_idx_w_f32 = (!sharded_mla || use_sharded_bulk || use_sharded_2stage);
                    if (!run_mla_input_projs(L, 0u, M, need_dsa, need_idx_w_f32,
                                             ws.w_stage_attn, ws.w_stage_attn_bytes, nullptr, false)) {
                        return fail_cuda("mla_gemms", l);
                    }
                }
            } else {
                // H0 input projections already ran during previous layer's Window 2 Step 5; finish H1 reusing cache!
                if (!L.is_mla) {
                    if (!args.kda_states || !args.conv_hist) { drain_all(); return KIMI_FAST_ERR_INVALID_ARG; }
                    if (!run_kda_input_projs(L, pp_M0, pp_M1, ws.w_stage_attn, ws.w_stage_attn_bytes, &pp_proj_cache, true)) {
                        return fail_cuda("kda_gemms_h1", l);
                    }
                } else {
                    bool need_dsa = false, use_sharded_bulk = false, use_sharded_2stage = false;
                    compute_mla_dispatch(L, start_pos, M, need_dsa, use_sharded_bulk, use_sharded_2stage);
                    const bool need_idx_w_f32 = (!sharded_mla || use_sharded_bulk || use_sharded_2stage);
                    if (!run_mla_input_projs(L, pp_M0, pp_M1, need_dsa, need_idx_w_f32,
                                             ws.w_stage_attn, ws.w_stage_attn_bytes, &pp_proj_cache, true)) {
                        return fail_cuda("mla_gemms_h1", l);
                    }
                }
                pp_next_preloaded = false;
                pp_proj_cache = {};
            }

#if KIMI_PREFILL_KDA_L2
            const bool split_kda = !args.kda_wy_reference && !L.is_mla && kda_inter48_ovr && kda_idx < KIMI_NUM_KDA_LAYERS &&
                kimi_v7::kda_wy_cut_valid(pp_M0, args.kda_ckpt_rows, args.kda_ckpt_count);
            KimiFastStatus cst = run_attn_core(L, l, M, start_pos, kda_idx, mla_idx,
                                              {0, split_kda ? pp_M0 : M});
#else
            KimiFastStatus cst = run_attn_core(L, l, M, start_pos, kda_idx, mla_idx);
#endif
            if (cst != KIMI_FAST_OK) return cst;
            if (!L.is_mla) kda_idx++; else mla_idx++;

            // Window 1 (all 93 layers): overlap o_proj(H0/H1) on st with rs_add + attn_res_norm_mlp + ag on st_side!
            // Router and shared FFN on the row owner keep the BF16 MLP input local.
            const bool rt_local = rt_rep(L, l) != nullptr;
            kimi_v7::Mxfp8WeightV7 wv7_o{};
            const StageRepack o_rp = (pp_M0 >= 256u && pp_M1 >= 256u)
                ? try_repack_single(L.w_o, L.s_o, KIMI_HIDDEN, 2048u,
                                    ws.w_stage_attn, ws.w_stage_attn_bytes, wv7_o, nullptr)
                : StageRepack::kNoStage;
            if (o_rp == StageRepack::kFailed) return fail_cuda("o_proj_repack", l);
            const bool o_cached = (o_rp == StageRepack::kReady);
            bool ok_w1 = true;

            // Step 1 (st): o_proj(H0) -> ev_pp_a
            tmr->record(prof ? prof->ms_oproj : dummy_ms, [&]() {
                if (o_cached) {
                    ok_w1 = kimi_v7::launch_dense_mxfp8_prefill_v7(ws.attn_fp8, ws.attn_sc, wv7_o, ws.proj_out, pp_M0, st);
                } else {
                    ok_w1 = run_mxfp8_gemm(ws.attn_fp8, ws.attn_sc, L.w_o, L.s_o, ws.proj_out,
                                           pp_M0, KIMI_HIDDEN, 2048u, ws.w_stage_attn, ws.w_stage_attn_bytes);
                }
            });
            if (!ok_w1) return fail_cuda("o_proj_h0", l);
            if (cudaEventRecord(ws.ev_pp_a, st) != cudaSuccess ||
                cudaStreamWaitEvent(st_side, ws.ev_pp_a, 0) != cudaSuccess) {
                return fail_cuda("pp_w1_sync_a", l);
            }
            side_pending = true;

            // Step 2 (st_side): rs_add(H0) -> attn_res_norm_mlp(H0) -> ag(H0) -> ev_pp_b
            tmr->stream_record(st_side, prof ? prof->ms_comm : dummy_ms, [&]() {
                collectives.comm_sp_rs_add_bf16(ws.proj_out, layer.prefix_ptr, pp_M0, KIMI_HIDDEN, st_side);
            });
            if (!normalize_pp_mlp_half(layer, 0u, rt_local)) return fail_cuda("pp_mlp_norm_h0", l);

#if KIMI_PREFILL_KDA_L2
            // H0 uses the dedicated projection and norm buffers while H1 consumes raw KDA inputs.
            if (split_kda) {
                const uint32_t idx = kda_idx - 1;
                const auto& events = ws.kda_h1_time[idx];
                if (prof && cudaEventRecord(events[0], st) != cudaSuccess) return fail_cuda("kda_h1_begin", l);
                if (!run_kda_range(L, idx, M, layer_kda_ckpts(idx), {pp_M0, M})) return fail_cuda("kda_h1", l);
                if (prof) {
                    if (cudaEventRecord(events[1], st) != cudaSuccess) return fail_cuda("kda_h1_end", l);
                    ++timed_h1_count;
                }
            }
#endif
            // Step 3 (st, concurrent with Step 2!): o_proj(H1) -> ev_pp_c
            tmr->record(prof ? prof->ms_oproj : dummy_ms, [&]() {
                const uint8_t* a_f8_h1 = ws.attn_fp8 + uint64_t(pp_M0) * 2048ull;
                const uint8_t* a_sc_h1 = ws.attn_sc  + uint64_t(pp_M0) * 64ull;
                __nv_bfloat16* po_h1   = ws.proj_out + uint64_t(pp_M0) * KIMI_HIDDEN;
                if (o_cached) {
                    ok_w1 = kimi_v7::launch_dense_mxfp8_prefill_v7(a_f8_h1, a_sc_h1, wv7_o, po_h1, pp_M1, st);
                } else {
                    ok_w1 = run_mxfp8_gemm(a_f8_h1, a_sc_h1, L.w_o, L.s_o, po_h1,
                                           pp_M1, KIMI_HIDDEN, 2048u, ws.w_stage_attn, ws.w_stage_attn_bytes);
                }
            });
            if (!ok_w1) return fail_cuda("o_proj_h1", l);
            if (cudaEventRecord(ws.ev_pp_c, st) != cudaSuccess ||
                cudaStreamWaitEvent(st_side, ws.ev_pp_c, 0) != cudaSuccess) {
                return fail_cuda("pp_w1_sync_c", l);
            }

            // Step 4 (st_side, waits ev_pp_c): rs_add(H1) -> attn_res_norm_mlp(H1) -> ag(H1) -> ev_join
            tmr->stream_record(st_side, prof ? prof->ms_comm : dummy_ms, [&]() {
                collectives.comm_sp_rs_add_bf16(ws.proj_out + uint64_t(pp_M0) * KIMI_HIDDEN,
                                    layer.prefix_ptr  + uint64_t(my_h0) * KIMI_HIDDEN,
                                    pp_M1, KIMI_HIDDEN, st_side);
            });
            if (!normalize_pp_mlp_half(layer, 1u, rt_local)) return fail_cuda("pp_mlp_norm_h1", l);

            return join_pp_mlp(layer);
        } else {
            KimiFastStatus ast = run_attn_sub(L, l, 0u, M, start_pos, prev_bank_cnt, kda_idx, mla_idx);
            if (ast != KIMI_FAST_OK) return ast;
            if (!L.is_mla) kda_idx++; else mla_idx++;

            if (seq_sp) {
                tmr->record(prof ? prof->ms_comm : dummy_ms, [&]() {
                    collectives.comm_sp_rs_add_bf16(ws.proj_out, layer.prefix_ptr, M, KIMI_HIDDEN, st);
                });
            } else {
                if (rdma) {
                    tmr->record(prof ? prof->ms_comm : dummy_ms, [&]() {
                        collectives.comm_pf_ar_bf16(ws.proj_out, ws.ar_out, M, KIMI_HIDDEN, st);
                    });
                }
                kimi::launch_add_residual_bf16(layer.prefix_ptr, rdma ? ws.ar_out : ws.proj_out,
                                               nullptr, KIMI_HIDDEN, nullptr, M, st);
            }
        }
        return KIMI_FAST_OK;
    }

    void run_mlp_res_norm(const PrefillLayer& layer, uint32_t sub_m, bool need_bf16) {
        const auto& L = layer.L;
        if (layer.pp_mlp_norm_ready) return;
        if (seq_sp) {
            // Router and shared FFN on the row owner: keep the BF16 rows local and gather MXFP8 only.
            const bool rt_local = need_bf16 && (rt_rep(L, layer.l) != nullptr);
            __nv_bfloat16* bf16_out = rt_local ? own_x(true, 0u) : sp_bf16_tmp;
            if (rt_local) need_bf16 = false;
            tmr->record(prof ? prof->ms_attn_res : dummy_ms, [&]() {
                if (my_rows > 0u) {
                    kimi::AttnResPtrs ap_mlp{};
                    ap_mlp.num_cands = bank_cnt + 1u;
                    for (uint32_t b = 0u; b < ap_mlp.num_cands; b++) {
                        ap_mlp.cands[b] = ws.bank[b];
                    }
                    kimi::launch_attn_res_norm(
                        ap_mlp, L.mlp_res_norm, L.mlp_res_proj, L.post_attn_ln,
                        bf16_out,
#if KIMI_PREFILL_DOWN_OWNER_ROWS
                        owner_down_layer ? ws.sp_fp8_buf : sp_fp8_tmp,
                        owner_down_layer ? ws.sp_sc_buf : sp_sc_tmp,
#else
                        sp_fp8_tmp,
                        sp_sc_tmp,
#endif
                        nullptr, my_rows, st);
                }
            });
            tmr->record(prof ? prof->ms_comm : dummy_ms, [&]() {
#if KIMI_PREFILL_DOWN_OWNER_ROWS
                if (owner_down_layer) { owner_norm_ready(0, 0, M, st); return; }
#endif
                if (need_bf16) {
                    collectives.comm_sp_ag_bf16(sp_bf16_tmp,
                                    sp_fp8_tmp,
                                    sp_sc_tmp,
                                    ws.norm_bf16, ws.norm_fp8, ws.norm_sc, M, KIMI_HIDDEN, st);
                } else {
                    collectives.comm_sp_ag_mxfp8(sp_fp8_tmp, sp_sc_tmp, ws.norm_fp8, ws.norm_sc, M, KIMI_HIDDEN, st);
                }
            });
        } else {
            tmr->record(prof ? prof->ms_attn_res : dummy_ms, [&]() {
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
    }

    KimiFastStatus run_pp_next_layer_h0_projs(uint32_t next_l, uint8_t* stage_p, size_t stage_c) {
        const kimi::LoadedLayer& nL = args.layers[next_l];
        pp_proj_cache = {};
        if (!nL.is_mla) {
            if (!args.kda_states || !args.conv_hist) { drain_all(); return KIMI_FAST_ERR_INVALID_ARG; }
            if (!run_kda_input_projs(nL, 0u, pp_M0, stage_p, stage_c, &pp_proj_cache, false)) {
                return fail_cuda("kda_gemms_h0", next_l);
            }
        } else {
            bool need_dsa = false, use_sharded_bulk = false, use_sharded_2stage = false;
            compute_mla_dispatch(nL, start_pos, M, need_dsa, use_sharded_bulk, use_sharded_2stage);
            const bool need_idx_w_f32 = (!sharded_mla || use_sharded_bulk || use_sharded_2stage);
            if (!run_mla_input_projs(nL, 0u, pp_M0, need_dsa, need_idx_w_f32,
                                     stage_p, stage_c, &pp_proj_cache, false)) {
                return fail_cuda("mla_gemms_h0", next_l);
            }
        }
        return KIMI_FAST_OK;
    }

    KimiFastStatus run_dense_ffn(const PrefillLayer& layer) {
        const auto& L = layer.L;
        const uint32_t l = layer.l;
        if (prof) prof->dense_layers++;
        run_mlp_res_norm(layer, M, false);
        bool ok = true;
        tmr->record(prof ? prof->ms_dense_ffn : dummy_ms, [&]() {
            RawMxfp8Seg df_segs[2] = {
                {L.w_dense_gate, L.s_dense_gate, ws.dense_gate, 5632u},
                {L.w_dense_up,   L.s_dense_up,   ws.dense_up,   5632u},
            };
            bool df_m_ok = true;
            if (try_run_mxfp8_multi(ws.norm_fp8, ws.norm_sc, df_segs, 2u, M, KIMI_HIDDEN,
                                    ws.w_stage_attn, ws.w_stage_attn_bytes, nullptr, nullptr, df_m_ok)) {
                ok = ok && df_m_ok;
            } else {
                ok = ok && run_mxfp8_gemm(ws.norm_fp8, ws.norm_sc, L.w_dense_gate, L.s_dense_gate, ws.dense_gate, M, 5632u, KIMI_HIDDEN, ws.w_stage_attn, ws.w_stage_attn_bytes);
                ok = ok && run_mxfp8_gemm(ws.norm_fp8, ws.norm_sc, L.w_dense_up,   L.s_dense_up,   ws.dense_up,   M, 5632u, KIMI_HIDDEN, ws.w_stage_attn, ws.w_stage_attn_bytes);
            }
            kimi::launch_situ_quant(ws.dense_gate, ws.dense_up, ws.dense_fp8, ws.dense_sc, 5632u, nullptr, M, st);
        });
        if (!ok) return fail_cuda("dense_ffn_up", l);

        if (pingpong_active && layer.has_next_layer && !(layer.want_tap_here && layer.next_writes && layer.next_bank_cnt == bank_cnt)) {
            // Window 2 for Dense FFN (Layer 0 -> Layer 1): overlap dense_down(H0/H1) with rs_add + L1 norm/AG + L1 H0 projs!
            const kimi::LoadedLayer& next_L = args.layers[l + 1u];
            kimi_v7::Mxfp8WeightV7 wv7_dd{};
            const StageRepack dd_rp = (pp_M0 >= 256u && pp_M1 >= 256u)
                ? try_repack_single(L.w_dense_down, L.s_dense_down, KIMI_HIDDEN, 5632u,
                                    ws.w_stage_attn, ws.w_stage_attn_bytes, wv7_dd, nullptr)
                : StageRepack::kNoStage;
            if (dd_rp == StageRepack::kFailed) return fail_cuda("dense_down_repack", l);
            const bool dd_cached = (dd_rp == StageRepack::kReady);
            // Step 1 (st): dense_down(H0) -> ev_pp_a
            tmr->record(prof ? prof->ms_dense_ffn : dummy_ms, [&]() {
                if (dd_cached) {
                    ok = kimi_v7::launch_dense_mxfp8_prefill_v7(ws.dense_fp8, ws.dense_sc, wv7_dd, ws.proj_out, pp_M0, st);
                } else {
                    ok = run_mxfp8_gemm(ws.dense_fp8, ws.dense_sc, L.w_dense_down, L.s_dense_down,
                                        ws.proj_out, pp_M0, KIMI_HIDDEN, 5632u, ws.w_stage_attn, ws.w_stage_attn_bytes);
                }
            });
            if (!ok) return fail_cuda("dense_down_h0", l);
            if (cudaEventRecord(ws.ev_pp_a, st) != cudaSuccess ||
                cudaStreamWaitEvent(st_side, ws.ev_pp_a, 0) != cudaSuccess) {
                return fail_cuda("pp_w2_df_sync_a", l);
            }
            side_pending = true;

            // Step 2 (st_side): rs_add(H0) -> zero next_prefix[H0] -> attn_res_norm(next_L, H0) -> ag_mxfp8(H0) -> ev_pp_b
            tmr->stream_record(st_side, prof ? prof->ms_comm : dummy_ms, [&]() {
                collectives.comm_sp_rs_add_bf16(ws.proj_out, layer.prefix_ptr, pp_M0, KIMI_HIDDEN, st_side);
            });
            if (layer.next_writes && layer.next_bank_cnt > bank_cnt && my_h0 > 0u) {
                if (cudaMemsetAsync(layer.next_prefix_ptr, 0, uint64_t(my_h0) * KIMI_HIDDEN * 2ull, st_side) != cudaSuccess) {
                    return fail_cuda("pp_w2_df_zero_h0", l + 1u);
                }
            }
            tmr->stream_record(st_side, prof ? prof->ms_attn_res : dummy_ms, [&]() {
                launch_pp_attn_res_norm_half(next_L, bank_cnt + 1u, 0u, my_h0, false, st_side);
            });
            tmr->stream_record(st_side, prof ? prof->ms_comm : dummy_ms, [&]() {
                collectives.comm_sp_ag_mxfp8(sp_fp8_tmp, sp_sc_tmp, ws.norm_fp8, ws.norm_sc, pp_M0, KIMI_HIDDEN, st_side);
            });
            if (cudaEventRecord(ws.ev_pp_b, st_side) != cudaSuccess) {
                return fail_cuda("pp_w2_df_ev_b", l);
            }

            // Step 3 (st, concurrent with Step 2!): dense_down(H1) -> ev_pp_c
            tmr->record(prof ? prof->ms_dense_ffn : dummy_ms, [&]() {
                const uint8_t* df8_h1 = ws.dense_fp8 + uint64_t(pp_M0) * 5632ull;
                const uint8_t* dsc_h1 = ws.dense_sc  + uint64_t(pp_M0) * 176ull;
                __nv_bfloat16* po_h1  = ws.proj_out  + uint64_t(pp_M0) * KIMI_HIDDEN;
                if (dd_cached) {
                    ok = kimi_v7::launch_dense_mxfp8_prefill_v7(df8_h1, dsc_h1, wv7_dd, po_h1, pp_M1, st);
                } else {
                    ok = run_mxfp8_gemm(df8_h1, dsc_h1, L.w_dense_down, L.s_dense_down,
                                        po_h1, pp_M1, KIMI_HIDDEN, 5632u, ws.w_stage_attn, ws.w_stage_attn_bytes);
                }
            });
            if (!ok) return fail_cuda("dense_down_h1", l);
            if (cudaEventRecord(ws.ev_pp_c, st) != cudaSuccess ||
                cudaStreamWaitEvent(st_side, ws.ev_pp_c, 0) != cudaSuccess) {
                return fail_cuda("pp_w2_df_sync_c", l);
            }

            // Step 4 (st_side, waits ev_pp_c): rs_add(H1) -> zero next_prefix[H1] -> attn_res_norm(next_L, H1) -> ag_mxfp8(H1) -> ev_join
            tmr->stream_record(st_side, prof ? prof->ms_comm : dummy_ms, [&]() {
                collectives.comm_sp_rs_add_bf16(ws.proj_out + uint64_t(pp_M0) * KIMI_HIDDEN,
                                    layer.prefix_ptr  + uint64_t(my_h0) * KIMI_HIDDEN,
                                    pp_M1, KIMI_HIDDEN, st_side);
            });
            if (layer.next_writes && layer.next_bank_cnt > bank_cnt && my_h1 > 0u) {
                if (cudaMemsetAsync(layer.next_prefix_ptr + uint64_t(my_h0) * KIMI_HIDDEN, 0,
                                    uint64_t(my_h1) * KIMI_HIDDEN * 2ull, st_side) != cudaSuccess) {
                    return fail_cuda("pp_w2_df_zero_h1", l + 1u);
                }
            }
            tmr->stream_record(st_side, prof ? prof->ms_attn_res : dummy_ms, [&]() {
                launch_pp_attn_res_norm_half(next_L, bank_cnt + 1u, my_h0, my_h1, false, st_side);
            });
            tmr->stream_record(st_side, prof ? prof->ms_comm : dummy_ms, [&]() {
                collectives.comm_sp_ag_mxfp8(sp_fp8_tmp, sp_sc_tmp,
                                 ws.norm_fp8 + uint64_t(pp_M0) * KIMI_HIDDEN,
                                 ws.norm_sc  + uint64_t(pp_M0) * (KIMI_HIDDEN / 32u),
                                 pp_M1, KIMI_HIDDEN, st_side);
            });
            if (cudaEventRecord(args.ev_join, st_side) != cudaSuccess) {
                return fail_cuda("pp_w2_df_ev_join", l);
            }

            // Step 5 (st, waits ev_pp_b, concurrent with Step 4!): start Layer 1 H0 input projections!
            if (cudaStreamWaitEvent(st, ws.ev_pp_b, 0) != cudaSuccess) {
                return fail_cuda("pp_w2_df_wait_b", l);
            }
            KimiFastStatus h0_st = run_pp_next_layer_h0_projs(l + 1u, ws.w_stage_attn, ws.w_stage_attn_bytes);
            if (h0_st != KIMI_FAST_OK) return h0_st;

            if (cudaStreamWaitEvent(st, args.ev_join, 0) != cudaSuccess) {
                return fail_cuda("pp_w2_df_join", l);
            }
            side_pending = false;
            if (layer.next_writes && layer.next_bank_cnt == bank_cnt && my_pp_rows > 0u) {
                if (cudaMemsetAsync(layer.next_prefix_ptr, 0, uint64_t(my_pp_rows) * KIMI_HIDDEN * 2ull, st) != cudaSuccess) {
                    return fail_cuda("pp_w2_df_zero_same", l + 1u);
                }
            }
            pp_next_preloaded = true;
        } else {
            tmr->record(prof ? prof->ms_dense_ffn : dummy_ms, [&]() {
                ok = run_mxfp8_gemm(ws.dense_fp8, ws.dense_sc, L.w_dense_down, L.s_dense_down,
                                    ws.proj_out, M, KIMI_HIDDEN, 5632u, ws.w_stage_attn, ws.w_stage_attn_bytes);
            });
            if (!ok) return fail_cuda("dense_ffn", l);
            if (pingpong_active) {
                tmr->record(prof ? prof->ms_comm : dummy_ms, [&]() {
                    collectives.comm_sp_rs_add_bf16(ws.proj_out, layer.prefix_ptr, pp_M0, KIMI_HIDDEN, st);
                    collectives.comm_sp_rs_add_bf16(ws.proj_out + uint64_t(pp_M0) * KIMI_HIDDEN,
                                        layer.prefix_ptr  + uint64_t(my_h0) * KIMI_HIDDEN,
                                        pp_M1, KIMI_HIDDEN, st);
                });
            } else if (seq_sp) {
                tmr->record(prof ? prof->ms_comm : dummy_ms, [&]() {
                    collectives.comm_sp_rs_add_bf16(ws.proj_out, layer.prefix_ptr, M, KIMI_HIDDEN, st);
                });
            } else {
                if (rdma) {
                    tmr->record(prof ? prof->ms_comm : dummy_ms, [&]() {
                        collectives.comm_pf_ar_bf16(ws.proj_out, ws.ar_out, M, KIMI_HIDDEN, st);
                    });
                }
                kimi::launch_add_residual_bf16(layer.prefix_ptr, rdma ? ws.ar_out : ws.proj_out,
                                               nullptr, KIMI_HIDDEN, nullptr, M, st);
            }
        }
        return KIMI_FAST_OK;
    }

    KimiFastStatus route_moe_and_launch_shared(const PrefillLayer& layer) {
        const auto& L = layer.L;
        const uint32_t l = layer.l;
        if (prof) prof->moe_layers++;
        run_mlp_res_norm(layer, M, true);
        bool ok = true;
        const PrefillReplicaLayer* rsh = sh_rep(L, l);
        const PrefillReplicaLayer* rrt = rt_rep(L, l);

        if (layer.pp_moe_h0_done) {
            // Step 6 of Window 1: H0 router + down_proj + shared_k2 already done!
            // Kick shared_k2(H1) on st_side while st finishes router(H1) + down_proj(H1) + comm_dr_ag_rows(M)!
            if (L.shared_gate_k2) {
                if (cudaEventRecord(args.ev_split, st) != cudaSuccess ||
                    cudaStreamWaitEvent(st_side, args.ev_split, 0) != cudaSuccess) {
                    return fail_cuda("shared_k2_h1_split", l);
                }
                side_pending = true;
                tmr->side_begin(st_side);
                // Router replica: packed [H0 | H1] owner rows -> owner_sh in one pass; else H1 owner rows only.
                const bool sh_ok = rsh
                    ? (rrt ? run_shared_replica(*rsh, own_x(true, 0u), my_pp_rows, owner_sh, st_side)
                           : run_shared_replica(*rsh, own_x(false, 1u), my_h1,
                                                owner_sh ? (owner_sh + uint64_t(my_h0) * KIMI_HIDDEN) : nullptr,
                                                st_side))
                    : kimi_v7::launch_shared_k2_prefill_v7(
                          ws.norm_bf16 + uint64_t(pp_M0) * KIMI_HIDDEN,
                          L.shared_gate_k2, L.shared_up_k2, L.shared_down_k2,
                          L.shared_scales,
                          ws.shared_f32 + uint64_t(pp_M0) * KIMI_HIDDEN,
                          pp_M1, ws.shk2_sc, st_side);
                if (!sh_ok) {
                    return fail_cuda("shared_k2_h1_side", l);
                }
                tmr->side_end(st_side, prof ? prof->ms_shared_k2 : dummy_ms);
                if (rsh || !(opt_sh_comm_ov && has_split_slab)) {
                    if (cudaEventRecord(args.ev_join, st_side) != cudaSuccess) {
                        return fail_cuda("shared_k2_h1_ev_join", l);
                    }
                }
            }

            if (tp6_sharded) {
                tmr->record(prof ? prof->ms_router : dummy_ms, [&]() {
                    ok = rrt
                        ? run_router_replica(*rrt, own_x(true, 1u), my_h1,
                                             h1_r0, pp_M1, ws.r_cands + uint64_t(pp_M0) * KIMI_TOP_K,
                                             ws.r_scr + uint64_t(pp_M0) * KIMI_EXPERTS, st)
                        : kimi_v7::launch_router_bf16_tc_local_prefill_v7(
                              ws.norm_bf16 + uint64_t(pp_M0) * KIMI_HIDDEN,
                              L.w_router, L.router_bias,
                              L.router_offset, L.router_count,
                              ws.r_cands + uint64_t(pp_M0) * KIMI_TOP_K,
                              ws.r_scr   + uint64_t(pp_M0) * KIMI_EXPERTS,
                              pp_M1, st);
                });
                if (!ok) return fail_cuda("router_tp6_h1", l);
#if KIMI_PREFILL_DOWN_OWNER_ROWS
                if (owner_down_layer) return finish_owner_down(layer);
#endif

                tmr->record(prof ? prof->ms_down_proj : dummy_ms, [&]() {
                    const uint8_t* n_f8_h1 = ws.norm_fp8 + uint64_t(pp_M0) * KIMI_HIDDEN;
                    const uint8_t* n_sc_h1 = ws.norm_sc  + uint64_t(pp_M0) * (KIMI_HIDDEN / 32u);
                    __nv_bfloat16* dn_h1   = ws.down_loc + uint64_t(pp_M0) * L.down_count;
                    if (layer.pp_wv7_dn.d_w) {
                        ok = kimi_v7::launch_dense_mxfp8_prefill_v7(n_f8_h1, n_sc_h1, layer.pp_wv7_dn, dn_h1, pp_M1, st);
                    } else {
                        ok = run_mxfp8_gemm(n_f8_h1, n_sc_h1, L.w_down_proj, L.s_down_proj,
                                            dn_h1, pp_M1, L.down_count, KIMI_HIDDEN, ffn_stage_ptr, ffn_stage_cap);
                    }
                });
                if (!ok) return fail_cuda("down_proj_tp6_h1", l);

                if (rdma) {
                    tmr->record(prof ? prof->ms_comm : dummy_ms, [&]() {
#if KIMI_PREFILL_SKIP_PLACEHOLDER_ROWS
                        if (rrt) return collectives.comm_replica_dr_ag_rows(M, pp_M0, L.down_count, st);
#endif
                        collectives.comm_dr_ag_rows(M, L.down_count, st);
                    });
                }
            } else {
                tmr->record(prof ? prof->ms_router : dummy_ms, [&]() {
                    ok = kimi_v7::launch_router_bf16_tc_prefill_v7(
                        ws.norm_bf16 + uint64_t(pp_M0) * KIMI_HIDDEN,
                        L.w_router, L.router_bias,
                        ws.topk_ids   + uint64_t(pp_M0) * KIMI_TOP_K,
                        ws.topk_gates + uint64_t(pp_M0) * KIMI_TOP_K,
                        ws.r_scr      + uint64_t(pp_M0) * KIMI_EXPERTS,
                        pp_M1, L.router_count, st);
                });
                if (!ok) return fail_cuda("router_full_h1", l);

                tmr->record(prof ? prof->ms_down_proj : dummy_ms, [&]() {
                    const uint8_t* n_f8_h1 = ws.norm_fp8 + uint64_t(pp_M0) * KIMI_HIDDEN;
                    const uint8_t* n_sc_h1 = ws.norm_sc  + uint64_t(pp_M0) * (KIMI_HIDDEN / 32u);
                    __nv_bfloat16* dn_h1   = ws.down_lat + uint64_t(pp_M0) * KIMI_ROUTED_HIDDEN;
                    if (layer.pp_wv7_dn.d_w) {
                        ok = kimi_v7::launch_dense_mxfp8_prefill_v7(n_f8_h1, n_sc_h1, layer.pp_wv7_dn, dn_h1, pp_M1, st);
                    } else {
                        ok = run_mxfp8_gemm(n_f8_h1, n_sc_h1, L.w_down_proj, L.s_down_proj,
                                            dn_h1, pp_M1, KIMI_ROUTED_HIDDEN, KIMI_HIDDEN, ffn_stage_ptr, ffn_stage_cap);
                    }
                });
                if (!ok) return fail_cuda("down_proj_h1", l);
            }
        } else {
            if (L.shared_gate_k2) {
                const __nv_bfloat16* x_own = own_x(rrt != nullptr, 0u);
                if (!use_side) {
                    tmr->record(prof ? prof->ms_shared_k2 : dummy_ms, [&]() {
                        ok = rsh
                            ? run_shared_replica(*rsh, x_own, my_rows, owner_sh, st)
                            : kimi_v7::launch_shared_k2_prefill_v7(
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
                    tmr->side_begin(st_side);
                    const bool sh_ok = rsh
                        ? run_shared_replica(*rsh, x_own, my_rows, owner_sh, st_side)
                        : kimi_v7::launch_shared_k2_prefill_v7(
                              ws.norm_bf16, L.shared_gate_k2, L.shared_up_k2, L.shared_down_k2,
                              L.shared_scales, ws.shared_f32, M, ws.shk2_sc, st_side);
                    if (!sh_ok) {
                        return fail_cuda("shared_k2_side", l);
                    }
                    tmr->side_end(st_side, prof ? prof->ms_shared_k2 : dummy_ms);
                    if (rsh || !(opt_sh_comm_ov && has_split_slab)) {
                        if (cudaEventRecord(args.ev_join, st_side) != cudaSuccess) {
                            return fail_cuda("shared_k2_ev_join", l);
                        }
                    }
                }
            }

            if (tp6_sharded) {
                tmr->record(prof ? prof->ms_router : dummy_ms, [&]() {
                    ok = rrt
                        ? run_router_replica(*rrt, own_x(true, 0u), my_rows, my_r0, M,
                                             ws.r_cands, ws.r_scr, st)
                        : kimi_v7::launch_router_bf16_tc_local_prefill_v7(
                              ws.norm_bf16, L.w_router, L.router_bias,
                              L.router_offset, L.router_count,
                              ws.r_cands, ws.r_scr, M, st);
                });
                if (!ok) return fail_cuda("router_tp6", l);
#if KIMI_PREFILL_DOWN_OWNER_ROWS
                if (owner_down_layer) return finish_owner_down(layer);
#endif

                tmr->record(prof ? prof->ms_down_proj : dummy_ms, [&]() {
                    ok = run_mxfp8_gemm(ws.norm_fp8, ws.norm_sc, L.w_down_proj, L.s_down_proj,
                                        ws.down_loc, M, L.down_count, KIMI_HIDDEN, ffn_stage_ptr, ffn_stage_cap);
                });
                if (!ok) return fail_cuda("down_proj_tp6", l);

                if (rdma) {
                    tmr->record(prof ? prof->ms_comm : dummy_ms, [&]() {
#if KIMI_PREFILL_SKIP_PLACEHOLDER_ROWS
                        if (rrt) return collectives.comm_replica_dr_ag_rows(M, M, L.down_count, st);
#endif
                        collectives.comm_dr_ag_rows(M, L.down_count, st);
                    });
                }
            } else {
                tmr->record(prof ? prof->ms_router : dummy_ms, [&]() {
                    ok = kimi_v7::launch_router_bf16_tc_prefill_v7(
                        ws.norm_bf16, L.w_router, L.router_bias,
                        ws.topk_ids, ws.topk_gates, ws.r_scr, M, L.router_count, st);
                });
                if (!ok) return fail_cuda("router_full", l);

                tmr->record(prof ? prof->ms_down_proj : dummy_ms, [&]() {
                    ok = run_mxfp8_gemm(ws.norm_fp8, ws.norm_sc, L.w_down_proj, L.s_down_proj,
                                        ws.down_lat, M, KIMI_ROUTED_HIDDEN, KIMI_HIDDEN, ffn_stage_ptr, ffn_stage_cap);
                });
                if (!ok) return fail_cuda("down_proj", l);
            }
        }
        return KIMI_FAST_OK;
    }

    // Shared FFN reduction into owner_sh: row-owned (direct-row) or column-owned layout.
    void reduce_shared_to_owner(cudaStream_t cst) {
        if (!use_shared_direct_row) {
            collectives.comm_shared_col_reduce(ws.shared_f32, owner_sh, M, cst);
            return;
        }
        PrefillCollectives::SharedRowHalf halves[2];
        uint32_t n_halves = 1u;
        if (pingpong_active) {
            halves[0] = collectives.make_shared_row_half(ws.shared_f32, owner_sh, pp_M0, my_h0);
            halves[1] = collectives.make_shared_row_half(
                ws.shared_f32 + uint64_t(pp_M0) * KIMI_HIDDEN,
                owner_sh ? (owner_sh + uint64_t(my_h0) * KIMI_HIDDEN) : nullptr, pp_M1, my_h1);
            n_halves = 2u;
        } else {
            halves[0] = collectives.make_shared_row_half(ws.shared_f32, owner_sh, M, my_rows);
        }
        collectives.comm_shared_row_rs(halves, n_halves, cst);
    }

    // Shared residual operand for one sequence-parallel up_a2a call (half 0 = H0 or full M, half 1 = H1).
    const float* up_shared_slice(const float* owner_sh_ptr, uint32_t half) const {
        if (!owner_sh_ptr) return nullptr;
        if (use_shared_direct_row) {
            if (half == 0u) return ((pingpong_active ? my_h0 : my_rows) > 0u) ? owner_sh_ptr : nullptr;
            return (my_h1 > 0u) ? (owner_sh_ptr + uint64_t(my_h0) * KIMI_HIDDEN) : nullptr;
        }
        return (half == 0u) ? owner_sh_ptr : (owner_sh_ptr + uint64_t(pp_M0) * collectives.my_up_cols);
    }

    KimiFastStatus project_moe_output(const PrefillLayer& layer, const float* owner_sh_ptr, const float* ms_full) {
        const auto& L = layer.L;
        const uint32_t l = layer.l;
        bool ok = true;
        uint8_t* up_stage = has_split_slab ? ffn_stage_ptr : (rdma ? reinterpret_cast<uint8_t*>(ws.ms_in_f32) : reinterpret_cast<uint8_t*>(ws.moe_f32));
        size_t   up_cap   = has_split_slab ? ffn_stage_cap : (rdma ? ms_slab_bytes : (size_t(ws.cfg.max_chunk_m) * KIMI_ROUTED_HIDDEN * 4ull));

        if (tp6_sharded && rdma) {
            // Window 2 (MoE layers l < num_layers - 1): overlap up_proj(H0/H1) + next_l H0 projs with up_a2a + next_l norm/AG!
            // Non-aliasing address guarantee:
            //   [union_base .. w_stage_attn)        : next_l KDA/MLA outputs written by Step 5 (st)
            //   owner_sh_ptr                        : >= w_stage_attn, inside upper ms_in_f32, read by st_side
            //   pp_up_loc (@ ws.moe_f32)            : strictly > ms_in_f32 end, written Step 1/3, read Step 2/4
            //   pp_attn_stage (@ ws.moe_f32 + up_b) : strictly > pp_up_loc, used by Step 5 (st) & next_l H1!
            const uint8_t* moe_tail_begin = reinterpret_cast<const uint8_t*>(ws.moe_f32);
            const uint8_t* moe_tail_end   = reinterpret_cast<const uint8_t*>(ws.shared_f32)
#if KIMI_PREFILL_SUPERCHUNK
                                          + size_t(ws.arena_rows) * KIMI_HIDDEN * 4ull;
#else
                                          + size_t(ws.cfg.max_chunk_m) * KIMI_HIDDEN * 4ull;
#endif
            const size_t   pp_up_bytes    = align256(size_t(M) * size_t(L.up_count) * sizeof(__nv_bfloat16));
            const bool     pp_w2_safe     =
                pingpong_active && layer.has_next_layer && (ms_full == nullptr) &&
                (ws.w_stage_attn != nullptr) &&
                (owner_sh_ptr == nullptr ||
                 reinterpret_cast<uintptr_t>(owner_sh_ptr) >= reinterpret_cast<uintptr_t>(ws.w_stage_attn)) &&
                (reinterpret_cast<uintptr_t>(moe_tail_begin) >= reinterpret_cast<uintptr_t>(ws.w_stage_attn)) &&
                (moe_tail_end > moe_tail_begin + pp_up_bytes) &&
                !(layer.want_tap_here && layer.next_writes && layer.next_bank_cnt == bank_cnt);

            if (pp_w2_safe) {
                const kimi::LoadedLayer& next_L = args.layers[l + 1u];
                __nv_bfloat16* pp_up_loc     = reinterpret_cast<__nv_bfloat16*>(ws.moe_f32);
                uint8_t*       pp_attn_stage = reinterpret_cast<uint8_t*>(ws.moe_f32) + pp_up_bytes;
                const size_t   pp_attn_cap   = static_cast<size_t>(moe_tail_end - pp_attn_stage);

                kimi_v7::Mxfp8WeightV7 wv7_up{};
                const StageRepack up_rp = (pp_M0 >= 256u && pp_M1 >= 256u)
                    ? try_repack_single(L.w_up_proj, L.s_up_proj, L.up_count, KIMI_ROUTED_HIDDEN,
                                        up_stage, up_cap, wv7_up, nullptr)
                    : StageRepack::kNoStage;
                if (up_rp == StageRepack::kFailed) return fail_cuda("up_proj_tp6_repack", l);
                const bool up_cached = (up_rp == StageRepack::kReady);

                // Step 1 (st): up_proj(H0) -> ev_pp_a
                tmr->record(prof ? prof->ms_up_proj : dummy_ms, [&]() {
                    if (up_cached) {
                        ok = kimi_v7::launch_dense_mxfp8_prefill_v7(ws.routed_fp8, ws.routed_sc, wv7_up, pp_up_loc, pp_M0, st);
                    } else {
                        ok = run_mxfp8_gemm(ws.routed_fp8, ws.routed_sc, L.w_up_proj, L.s_up_proj,
                                            pp_up_loc, pp_M0, L.up_count, KIMI_ROUTED_HIDDEN, up_stage, up_cap);
                    }
                });
                if (!ok) return fail_cuda("up_proj_tp6_h0", l);
                if (cudaEventRecord(ws.ev_pp_a, st) != cudaSuccess ||
                    cudaStreamWaitEvent(st_side, ws.ev_pp_a, 0) != cudaSuccess) {
                    return fail_cuda("pp_w2_sync_a", l);
                }
                side_pending = true;

                // Step 2 (st_side): up_a2a(H0) -> zero next_prefix[H0] -> attn_res_norm_attn(next_L, H0) -> ag_mxfp8(H0) -> ev_pp_b
                tmr->stream_record(st_side, prof ? prof->ms_comm : dummy_ms, [&]() {
                    collectives.comm_sp_up_a2a_residual(pp_M0, pp_up_loc, layer.prefix_ptr,
                                                        up_shared_slice(owner_sh_ptr, 0u), st_side,
                                                        use_shared_direct_row);
                });
                if (layer.next_writes && layer.next_bank_cnt > bank_cnt && my_h0 > 0u) {
                    if (cudaMemsetAsync(layer.next_prefix_ptr, 0, uint64_t(my_h0) * KIMI_HIDDEN * 2ull, st_side) != cudaSuccess) {
                        return fail_cuda("pp_w2_zero_h0", l + 1u);
                    }
                }
                tmr->stream_record(st_side, prof ? prof->ms_attn_res : dummy_ms, [&]() {
                    launch_pp_attn_res_norm_half(next_L, bank_cnt + 1u, 0u, my_h0, false, st_side);
                });
                tmr->stream_record(st_side, prof ? prof->ms_comm : dummy_ms, [&]() {
                    collectives.comm_sp_ag_mxfp8(sp_fp8_tmp, sp_sc_tmp, ws.norm_fp8, ws.norm_sc, pp_M0, KIMI_HIDDEN, st_side);
                });
                if (cudaEventRecord(ws.ev_pp_b, st_side) != cudaSuccess) {
                    return fail_cuda("pp_w2_ev_b", l);
                }

                // Step 3 (st, concurrent with Step 2!): up_proj(H1) -> ev_pp_c
                tmr->record(prof ? prof->ms_up_proj : dummy_ms, [&]() {
                    const uint8_t* r_f8_h1 = ws.routed_fp8 + uint64_t(pp_M0) * KIMI_ROUTED_HIDDEN;
                    const uint8_t* r_sc_h1 = ws.routed_sc  + uint64_t(pp_M0) * (KIMI_ROUTED_HIDDEN / 32u);
                    __nv_bfloat16* up_h1   = pp_up_loc     + uint64_t(pp_M0) * L.up_count;
                    if (up_cached) {
                        ok = kimi_v7::launch_dense_mxfp8_prefill_v7(r_f8_h1, r_sc_h1, wv7_up, up_h1, pp_M1, st);
                    } else {
                        ok = run_mxfp8_gemm(r_f8_h1, r_sc_h1, L.w_up_proj, L.s_up_proj,
                                            up_h1, pp_M1, L.up_count, KIMI_ROUTED_HIDDEN, up_stage, up_cap);
                    }
                });
                if (!ok) return fail_cuda("up_proj_tp6_h1", l);
                if (cudaEventRecord(ws.ev_pp_c, st) != cudaSuccess ||
                    cudaStreamWaitEvent(st_side, ws.ev_pp_c, 0) != cudaSuccess) {
                    return fail_cuda("pp_w2_sync_c", l);
                }

                // Step 4 (st_side, waits ev_pp_c): up_a2a(H1) -> zero next_prefix[H1] -> attn_res_norm_attn(next_L, H1) -> ag_mxfp8(H1) -> ev_join
                tmr->stream_record(st_side, prof ? prof->ms_comm : dummy_ms, [&]() {
                    collectives.comm_sp_up_a2a_residual(
                        pp_M1,
                        pp_up_loc  + uint64_t(pp_M0) * L.up_count,
                        layer.prefix_ptr + uint64_t(my_h0) * KIMI_HIDDEN,
                        up_shared_slice(owner_sh_ptr, 1u),
                        st_side, use_shared_direct_row);
                });
                if (layer.next_writes && layer.next_bank_cnt > bank_cnt && my_h1 > 0u) {
                    if (cudaMemsetAsync(layer.next_prefix_ptr + uint64_t(my_h0) * KIMI_HIDDEN, 0,
                                        uint64_t(my_h1) * KIMI_HIDDEN * 2ull, st_side) != cudaSuccess) {
                        return fail_cuda("pp_w2_zero_h1", l + 1u);
                    }
                }
                tmr->stream_record(st_side, prof ? prof->ms_attn_res : dummy_ms, [&]() {
                    launch_pp_attn_res_norm_half(next_L, bank_cnt + 1u, my_h0, my_h1, false, st_side);
                });
                tmr->stream_record(st_side, prof ? prof->ms_comm : dummy_ms, [&]() {
                    collectives.comm_sp_ag_mxfp8(sp_fp8_tmp, sp_sc_tmp,
                                     ws.norm_fp8 + uint64_t(pp_M0) * KIMI_HIDDEN,
                                     ws.norm_sc  + uint64_t(pp_M0) * (KIMI_HIDDEN / 32u),
                                     pp_M1, KIMI_HIDDEN, st_side);
                });
                if (cudaEventRecord(args.ev_join, st_side) != cudaSuccess) {
                    return fail_cuda("pp_w2_ev_join", l);
                }

                // Step 5 (st, waits ev_pp_b, concurrent with Step 4!): start next_L input projections on H0!
                if (cudaStreamWaitEvent(st, ws.ev_pp_b, 0) != cudaSuccess) {
                    return fail_cuda("pp_w2_wait_b", l);
                }
                KimiFastStatus h0_st = run_pp_next_layer_h0_projs(l + 1u, pp_attn_stage, pp_attn_cap);
                if (h0_st != KIMI_FAST_OK) return h0_st;

                if (cudaStreamWaitEvent(st, args.ev_join, 0) != cudaSuccess) {
                    return fail_cuda("pp_w2_join", l);
                }
                side_pending = false;
                if (layer.next_writes && layer.next_bank_cnt == bank_cnt && my_pp_rows > 0u) {
                    if (cudaMemsetAsync(layer.next_prefix_ptr, 0, uint64_t(my_pp_rows) * KIMI_HIDDEN * 2ull, st) != cudaSuccess) {
                        return fail_cuda("pp_w2_zero_same", l + 1u);
                    }
                }
                pp_next_preloaded = true;
            } else {
                tmr->record(prof ? prof->ms_up_proj : dummy_ms, [&]() {
                    ok = run_mxfp8_gemm(ws.routed_fp8, ws.routed_sc, L.w_up_proj, L.s_up_proj,
                                        ws.up_loc, M, L.up_count, KIMI_ROUTED_HIDDEN, up_stage, up_cap);
                });
                if (!ok) return fail_cuda("up_proj_tp6", l);

                // Extract owner_sh_ptr AFTER up_proj completes so up_stage (@ ws.ms_in_f32) never clobbers it!
                if (!owner_sh_ptr && ms_full && L.shared_gate_k2) {
                    uint32_t my_off = collectives.col_desc.col_offs[args.comm_mem->rank];
                    uint32_t tot_el = M * collectives.my_up_cols;
                    slice_f32_cols_kernel<<<(tot_el + 255u) / 256u, 256, 0, st>>>(
                        ms_full + KIMI_ROUTED_HIDDEN, ws.ms_in_f32, M,
                        kimi::KIMI_MOE_SHARED_COLS, my_off, collectives.my_up_cols);
                    owner_sh_ptr = ws.ms_in_f32;
                }

                tmr->record(prof ? prof->ms_comm : dummy_ms, [&]() {
                    if (pingpong_active) {
                        collectives.comm_sp_up_a2a_residual(pp_M0, ws.up_loc, layer.prefix_ptr,
                                                            up_shared_slice(owner_sh_ptr, 0u), st,
                                                            use_shared_direct_row);
                        collectives.comm_sp_up_a2a_residual(
                            pp_M1,
                            ws.up_loc  + uint64_t(pp_M0) * L.up_count,
                            layer.prefix_ptr + uint64_t(my_h0) * KIMI_HIDDEN,
                            up_shared_slice(owner_sh_ptr, 1u),
                            st, use_shared_direct_row);
                    } else if (seq_sp) {
                        collectives.comm_sp_up_a2a_residual(M, ws.up_loc, layer.prefix_ptr,
                                                            up_shared_slice(owner_sh_ptr, 0u), st,
                                                            use_shared_direct_row);
                    } else {
                        collectives.comm_up_ag_residual(M, L.up_count, layer.prefix_ptr, owner_sh_ptr, ms_full, st);
                    }
                });
            }
        } else {
            tmr->record(prof ? prof->ms_up_proj : dummy_ms, [&]() {
                ok = run_mxfp8_gemm(ws.routed_fp8, ws.routed_sc, L.w_up_proj, L.s_up_proj,
                                    ws.proj_out, M, KIMI_HIDDEN, KIMI_ROUTED_HIDDEN, up_stage, up_cap);
            });
            if (!ok) return fail_cuda("up_proj", l);
            if (!ms_full) {
                // up_proj has already finished with up_stage; ws.ms_in_f32 is strictly disjoint from ws.shared_f32!
                copy_shared_to_ms_f32_kernel<<<(M * KIMI_HIDDEN + 255u) / 256u, 256, 0, st>>>(
                    L.shared_gate_k2 ? ws.shared_f32 : nullptr, ws.ms_in_f32, M);
                ms_full = ws.ms_in_f32;
            }
            if (pingpong_active) {
                if (my_h0 > 0u) {
                    kimi::launch_add_routed_shared_residual_f32(
                        layer.prefix_ptr,
                        ws.proj_out + uint64_t(h0_r0) * KIMI_HIDDEN,
                        ms_full     + uint64_t(h0_r0) * kimi::KIMI_MOE_SHARED_COLS,
                        nullptr, my_h0, st);
                }
                if (my_h1 > 0u) {
                    kimi::launch_add_routed_shared_residual_f32(
                        layer.prefix_ptr  + uint64_t(my_h0) * KIMI_HIDDEN,
                        ws.proj_out + uint64_t(pp_M0 + h1_r0) * KIMI_HIDDEN,
                        ms_full     + uint64_t(pp_M0 + h1_r0) * kimi::KIMI_MOE_SHARED_COLS,
                        nullptr, my_h1, st);
                }
            } else if (seq_sp) {
                if (my_rows > 0u) {
                    kimi::launch_add_routed_shared_residual_f32(
                        layer.prefix_ptr,
                        ws.proj_out + uint64_t(my_r0) * KIMI_HIDDEN,
                        ms_full + uint64_t(my_r0) * kimi::KIMI_MOE_SHARED_COLS,
                        nullptr, my_rows, st);
                }
            } else {
                kimi::launch_add_routed_shared_residual_f32(layer.prefix_ptr, ws.proj_out, ms_full, nullptr, M, st);
            }
        }
        return KIMI_FAST_OK;
    }

    KimiFastStatus run_routed_experts(const PrefillLayer& layer) {
        const auto& L = layer.L;
        const uint32_t l = layer.l;
        bool ok = true;
        bool sh_comm_overlapped = false;
        const bool sh_replica = (sh_rep(L, l) != nullptr);  // shared already final on the row owner, no reduce
        if (L.shared_gate_k2 && !sh_replica && side_pending && opt_sh_comm_ov && has_split_slab) {
            if (cudaEventRecord(ws.ev_dr_done, st) != cudaSuccess ||
                cudaStreamWaitEvent(st_side, ws.ev_dr_done, 0) != cudaSuccess) {
                return fail_cuda("sh_comm_ov_sync", l);
            }
            reduce_shared_to_owner(st_side);
            if (cudaEventRecord(args.ev_join, st_side) != cudaSuccess) {
                return fail_cuda("sh_comm_ov_join", l);
            }
            sh_comm_overlapped = true;
        }

        const bool use_moe_rs_overlap = moe_rs_overlap_chunk_ok && (L.moe_tp6_buf.ptr != nullptr);
        MoeRsOverlapState ov_state{};
        kimi_v7::MoeDownPassCallbacks ov_cb{};
        if (use_moe_rs_overlap) {
            ov_state.comm_mem     = args.comm_mem;
            ov_state.moe_f32      = ws.moe_f32;
            ov_state.owner_rt     = owner_rt;
            ov_state.M            = M;
            ov_state.my_rt_rows   = moe_rs_my_rows;
            ov_state.ev_join      = args.ev_join;
            ov_state.side_pending = &side_pending;
            ov_state.side_has_comm = sh_comm_overlapped;
            ov_cb = ov_state.callbacks(collectives, moe_rs_ob_step);
        }

        const kimi_v7::MoeV7SignMeta* sign_meta_ptr = nullptr;
        if (
#if KIMI_PACKED_PREFILL
            !packed_experts_ready &&
#endif
            L.moe_tp6_buf.ptr && (opt_moe_prewht_fc1 || opt_moe_postwht_4pass) &&
            ws.moe_sign_cache != nullptr && l < KIMI_NUM_LAYERS) {
            const uint8_t* blobs = static_cast<const uint8_t*>(L.moe_tp6_buf.ptr);
            const uint8_t need_bits = (opt_moe_prewht_fc1 ? 1u : 0u) |
                                      (opt_moe_postwht_4pass ? 2u : 0u);
            const bool same_blob    = (ws.moe_sign_cache_blobs[l] == blobs);
            const uint8_t have_bits = same_blob ? ws.moe_sign_cache_mask[l] : 0u;
            if ((have_bits & need_bits) != need_bits) {
                const uint8_t verify_bits = same_blob ? uint8_t(have_bits | need_bits) : need_bits;
                if (!kimi_v7::launch_moe_v7_verify_signs(
                        blobs, ws.moe_sign_cache + l,
                        (verify_bits & 1u) != 0u,
                        (verify_bits & 2u) != 0u, st, L.moe_layout)) {
                    return fail_cuda("moe_verify_signs", l);
                }
                ws.moe_sign_cache_blobs[l] = blobs;
                ws.moe_sign_cache_mask[l]  = verify_bits;
            }
            sign_meta_ptr = ws.moe_sign_cache + l;
        }

        tmr->record(prof ? prof->ms_moe_k1p5 : dummy_ms, [&]() {
#if KIMI_PACKED_PREFILL
            if (packed_experts_ready) return;
#endif
            if (L.moe_tp6_buf.ptr) {
                ok = kimi_v7::launch_moe_prefill_v7(
#if KIMI_TURBO_PREFILL_DYNK
                    l, dynk_rows,
#endif
                    ws.down_lat, ws.topk_ids, ws.topk_gates,
                    static_cast<const uint8_t*>(L.moe_tp6_buf.ptr),
                    ws.moe_f32, M, ws.moe_sc, st,
                    moe_tile_ptr, moe_tile_rows,
                    use_moe_rs_overlap ? &ov_cb : nullptr,
                    moe_prewht_ovr, moe_postwht_ovr, sign_meta_ptr, L.moe_layout,
                    args.moe_sign_trace ? args.moe_sign_trace + uint64_t(l) * 4u : nullptr, args.moe_turbo_fp8);
            } else {
                ok = (cudaMemsetAsync(ws.moe_f32, 0, uint64_t(M) * KIMI_ROUTED_HIDDEN * 4ull, st) == cudaSuccess);
            }
        });
        if (use_moe_rs_overlap && ov_state.join_err != cudaSuccess) {
            return fail_cuda("shared_k2_join_ov", l);
        }
        if (!ok) return fail_cuda("moe_k1p5", l);
        if (use_moe_rs_overlap && !ov_state.has_prev) {
            return fail_cuda("moe_rs_ov_no_pass", l);
        }

        if (side_pending) {
            if (cudaStreamWaitEvent(st, args.ev_join, 0) != cudaSuccess) {
                return fail_cuda("shared_k2_join", l);
            }
            side_pending = false;
        }

        const float* owner_sh_ptr = nullptr;
        const float* ms_full = nullptr;
        if (!rdma) {
            kimi::launch_pack_moe_shared_f32(ws.moe_f32, L.shared_gate_k2 ? ws.shared_f32 : nullptr,
                                             ws.ms_in_f32, nullptr, M, st);
            ms_full = ws.ms_in_f32;
            kimi::launch_routed_norm_quant_packed_f32(ms_full, L.routed_norm, ws.routed_fp8, ws.routed_sc, nullptr, M, st);
        } else if (has_split_slab && (opt_split_sh || opt_routed_norm)) {
            tmr->record(prof ? prof->ms_comm : dummy_ms, [&]() {
                if (use_moe_rs_overlap) {
#if KIMI_PREFILL_SUPERCHUNK_CHECK
                    // The test observer sees the reduced owner rows before routed normalization (inside finish).
                    struct RoutedObs {
                        std::remove_reference_t<decltype(ws)>* w;
                        uint32_t layer, pos, rows;
                    } routed_obs{&ws, l,
                                 start_pos + kimi_comm_v5_owner_row_begin(args.comm_mem->rank, M, args.comm_mem->ranks),
                                 M};
                    if (ws.observe_routed) {
                        ov_state.reduced_ctx = &routed_obs;
                        ov_state.reduced_fn = [](void* c, const float* rt, uint32_t rows, cudaStream_t s) {
                            const auto* o = static_cast<const RoutedObs*>(c);
                            o->w->observe_routed(o->w->routed_observer, o->layer, o->pos, o->rows, true, rt, rows, s);
                        };
                    }
#endif
                    ov_state.finish(L.routed_norm, owner_fp8, owner_sc, ws.routed_fp8, ws.routed_sc,
                                    moe_rs_max_o_rows, st);
                } else if (opt_routed_norm) {
                    collectives.comm_routed_norm_mxfp8(ws.moe_f32, ws.routed_fp8, ws.routed_sc, M,
                                           owner_rt, owner_fp8, owner_sc, rt_orows, L.routed_norm, st
#if KIMI_PREFILL_SUPERCHUNK_CHECK
                                           , l, start_pos
#endif
                                           );
                } else {
                    collectives.comm_pf_ar_f32(ws.moe_f32, ws.moe_f32, M, KIMI_ROUTED_HIDDEN, st);
                    kimi::launch_routed_norm_quant(ws.moe_f32, L.routed_norm, ws.routed_fp8, ws.routed_sc, nullptr, M, st);
                }
                if (L.shared_gate_k2) {
                    if (sh_replica || sh_comm_overlapped) {
                        owner_sh_ptr = owner_sh;
                    } else if (opt_split_sh) {
                        reduce_shared_to_owner(st);
                        owner_sh_ptr = owner_sh;
                    } else {
                        collectives.comm_pf_ar_f32(ws.shared_f32, ws.shared_f32, M, KIMI_HIDDEN, st);
                        uint32_t my_off = collectives.col_desc.col_offs[args.comm_mem->rank];
                        uint32_t tot_el = M * collectives.my_up_cols;
                        slice_f32_cols_kernel<<<(tot_el + 255u) / 256u, 256, 0, st>>>(
                            ws.shared_f32, owner_sh, M, KIMI_HIDDEN, my_off, collectives.my_up_cols);
                        owner_sh_ptr = owner_sh;
                    }
                }
            });
        } else {
            kimi::launch_pack_moe_shared_f32(ws.moe_f32, L.shared_gate_k2 ? ws.shared_f32 : nullptr,
                                             ws.ms_in_f32, nullptr, M, st);
            tmr->record(prof ? prof->ms_comm : dummy_ms, [&]() {
                collectives.comm_pf_ar_f32(ws.ms_in_f32, ws.ms_ar_f32, M, kimi::KIMI_MOE_SHARED_COLS, st);
            });
            ms_full = ws.ms_ar_f32;
            kimi::launch_routed_norm_quant_packed_f32(ms_full, L.routed_norm, ws.routed_fp8, ws.routed_sc, nullptr, M, st);
        }
        return project_moe_output(layer, owner_sh_ptr, ms_full);
    }

    KimiFastStatus run_layer_ffn(PrefillLayer& layer) {
        const auto& L = layer.L;
        const uint32_t l = layer.l;
        layer.has_next_layer = (l + 1u < args.num_layers);
        layer.next_writes    = layer.has_next_layer && (((l + 1u) % KIMI_ATTN_RES_BLOCK) == 0u);
        layer.next_bank_cnt = (layer.next_writes && bank_cnt < KIMI_MAX_BANK) ? (bank_cnt + 1u) : bank_cnt;
        layer.next_prefix_ptr = ws.bank[layer.next_bank_cnt];

        if (args.capture_dspark_taps) {
            uint32_t layer_1b = l + 1u;
            for (uint32_t ti = 0u; ti < 5u; ti++) {
                if (layer_1b == args.dspark_tap_layers[ti]) layer.want_tap_here = true;
            }
        }
        if (L.is_dense_ffn) return run_dense_ffn(layer);
        auto rc = route_moe_and_launch_shared(layer);
        if (rc != KIMI_FAST_OK) return rc;
        return run_routed_experts(layer);
    }

    KimiFastStatus capture_layer_taps(const PrefillLayer& layer) {
        const uint32_t l = layer.l;
        if (args.capture_dspark_taps) {
            uint32_t layer_1b = l + 1u;
            for (uint32_t ti = 0u; ti < 5u; ti++) {
                if (layer_1b == args.dspark_tap_layers[ti]) {
                    if (pingpong_active) {
                        tmr->record(prof ? prof->ms_comm : dummy_ms, [&]() {
                            collectives.comm_sp_ag_bf16(layer.prefix_ptr, nullptr, nullptr,
                                            ws.taps[ti], nullptr, nullptr, pp_M0, KIMI_HIDDEN, st);
                            collectives.comm_sp_ag_bf16(layer.prefix_ptr + uint64_t(my_h0) * KIMI_HIDDEN, nullptr, nullptr,
                                            ws.taps[ti] + uint64_t(pp_M0) * KIMI_HIDDEN, nullptr, nullptr, pp_M1, KIMI_HIDDEN, st);
                        });
                    } else if (seq_sp) {
                        tmr->record(prof ? prof->ms_comm : dummy_ms, [&]() {
                            collectives.comm_sp_ag_bf16(layer.prefix_ptr, nullptr, nullptr,
                                            ws.taps[ti], nullptr, nullptr, M, KIMI_HIDDEN, st);
                        });
                    } else {
                        if (cudaMemcpyAsync(ws.taps[ti], layer.prefix_ptr, uint64_t(M) * KIMI_HIDDEN * 2ull,
                                            cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
                            return fail_cuda("dspark_tap_copy", l);
                        }
                    }
                }
            }
        }
        return KIMI_FAST_OK;
    }

    KimiFastStatus run_layers() {
        for (uint32_t l = 0u; l < args.num_layers; l++) {
            PrefillLayer layer{args.layers[l], l};
            auto rc = run_layer_attention(layer);
            if (rc != KIMI_FAST_OK) return rc;
            rc = run_layer_ffn(layer);
            if (rc != KIMI_FAST_OK) return rc;
            rc = capture_layer_taps(layer);
            if (rc != KIMI_FAST_OK) return rc;
        }
        return KIMI_FAST_OK;
    }

    KimiFastStatus write_final_hidden_and_head(bool& copied_next_tok, uint32_t*& h_otok_used) {
        if (args.out_bank_cnt) *args.out_bank_cnt = bank_cnt;
        if (args.out_final_hidden) {
            if (pingpong_active) {
                tmr->record(prof ? prof->ms_comm : dummy_ms, [&]() {
                    collectives.comm_sp_ag_bf16(ws.bank[bank_cnt], nullptr, nullptr,
                                    args.out_final_hidden, nullptr, nullptr, pp_M0, KIMI_HIDDEN, st);
                    collectives.comm_sp_ag_bf16(ws.bank[bank_cnt] + uint64_t(my_h0) * KIMI_HIDDEN, nullptr, nullptr,
                                    args.out_final_hidden + uint64_t(pp_M0) * KIMI_HIDDEN, nullptr, nullptr, pp_M1, KIMI_HIDDEN, st);
                });
            } else if (seq_sp) {
                tmr->record(prof ? prof->ms_comm : dummy_ms, [&]() {
                    collectives.comm_sp_ag_bf16(ws.bank[bank_cnt], nullptr, nullptr,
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
        if (do_head) {
            float*    amax_v = args.argmax_val     ? args.argmax_val     : ws.d_fb_amax_val;
            uint32_t* amax_i = args.argmax_id      ? args.argmax_id      : ws.d_fb_amax_id;
            uint32_t* d_otok = args.d_out_token    ? args.d_out_token    : ws.d_fb_out_tok;
            uint32_t* h_otok = args.h_pinned_token ? args.h_pinned_token : ws.h_fb_out_tok;

            bool head_ok = true;
            tmr->record(prof ? prof->ms_lm_head : dummy_ms, [&]() {
                if (seq_sp) {
                    uint32_t last_owner = 0u;
                    uint32_t last_local = 0u;
                    if (pingpong_active) {
                        for (uint32_t r = 0u; r < collectives.sp_ranks; r++) {
                            uint32_t rb = kimi_comm_v5_owner_row_begin(r, pp_M1, collectives.sp_ranks);
                            uint32_t rc = kimi_comm_v5_owner_row_count(r, pp_M1, collectives.sp_ranks);
                            if (rc > 0u && (pp_M1 - 1u) >= rb && (pp_M1 - 1u) < rb + rc) {
                                last_owner = r;
                                last_local = my_h0 + ((pp_M1 - 1u) - rb);
                                break;
                            }
                        }
                    } else {
                        for (uint32_t r = 0u; r < collectives.sp_ranks; r++) {
                            uint32_t rb = kimi_comm_v5_owner_row_begin(r, M, collectives.sp_ranks);
                            uint32_t rc = kimi_comm_v5_owner_row_count(r, M, collectives.sp_ranks);
                            if (rc > 0u && (M - 1u) >= rb && (M - 1u) < rb + rc) {
                                last_owner = r;
                                last_local = (M - 1u) - rb;
                                break;
                            }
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
                    collectives.comm_sp_bcast_mxfp8_row(sp_fp8_tmp, sp_sc_tmp, ws.norm_fp8, ws.norm_sc,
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
                if (!kimi::launch_mxfp8_gemv_multi(ws.norm_fp8, ws.norm_sc, &lm_seg, 1u, KIMI_HIDDEN, nullptr, 1u, nullptr, st) ||
                    cudaGetLastError() != cudaSuccess) { head_ok = false; return; }
                if (!args.emit_logits_only) {
                    kimi::launch_vocab_local_argmax(args.logits_local, args.vocab_offset, args.vocab_count,
                                                    amax_v, amax_i, nullptr, 1u, st);
                    if (kimi::attn_res_take_launch_error() != cudaSuccess) {
                        head_ok = false;
                        return;
                    }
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
        return KIMI_FAST_OK;
    }

    KimiFastStatus retire_slots_and_commit(bool copied_next_tok, uint32_t* h_otok_used) {
#if KIMI_PREFILL_DOWN_TWO_PASS && KIMI_PREFILL_DOWN_TWO_PASS_CHECK
        const bool check_down = kimi_v7::moe_down_two_pass_rows(M);
        if (check_down) {
            const bool local_ok = cudaStreamSynchronize(st) == cudaSuccess &&
                ws.moe_sc.report_down_check(rdma ? args.comm_mem->rank : 0u, false);
            if (rdma) {
                // AllReduce before slot retirement, including callers with device memory only.
                vote_down_check(collectives, args.comm_mem, ws.moe_sc.down_reference, local_ok, st);
                if (cudaMemcpyAsync(ws.h_act_cnts_pinned, ws.moe_sc.down_reference, sizeof(float),
                                    cudaMemcpyDeviceToHost, st) != cudaSuccess)
                    return fail_cuda("down_check_vote", args.num_layers);
            } else if (!local_ok) {
                return KIMI_FAST_ERR_CUDA;
            }
        }
#endif
        // Cross-chunk RDMA slot retirement: exec_prefill_chunk_v7 resets (pf_slot_cur, sc_live_mask, ga_live_mask)
        // to 0 on entry, so retire all live phase-0/phase-1 slots on slot PF_W_MAX (7) before local sync.
        // Because the next chunk's first wave only allocates slots in [0..PF_W_MAX-1], slot PF_W_MAX cannot
        // collide with the next chunk before all peers pass through that first wave!
        if (rdma && (collectives.sc_live_mask != 0u || collectives.ga_live_mask != 0u)) {
            tmr->record(prof ? prof->ms_comm : dummy_ms, [&]() {
                if ((collectives.sc_live_mask & (1u << PF_W_MAX)) != 0u) {
                    collectives.fire_pf_barrier(st);
                }
#if KIMI_PREFILL_SKIP_PLACEHOLDER_ROWS_CHECK
                router_check_digits<<<1, 2, 0, st>>>(ws.router_check);
                float* payload = ws.router_check->mesh_digits;
                kimi_comm_v5_prefill_scatter_send_f32(args.comm_mem, payload, 1u, 2u, PF_W_MAX, st);
                kimi_comm_v5_prefill_owner_reduce_only_f32(
                    args.comm_mem, (args.comm_mem->rank == 0u) ? payload : nullptr, 1u, 2u, PF_W_MAX, st);
#else
                kimi_comm_v5_prefill_scatter_send_f32(args.comm_mem, ws.d_fb_amax_val, 1u, 1u, PF_W_MAX, st);
                kimi_comm_v5_prefill_owner_reduce_only_f32(
                    args.comm_mem, (args.comm_mem->rank == 0u) ? ws.d_fb_amax_val : nullptr, 1u, 1u, PF_W_MAX, st);
#endif
                collectives.sc_live_mask = (1u << PF_W_MAX);
                collectives.ga_live_mask = 0u;
                collectives.pf_slot_cur  = 0u;
            });
        }

        tmr->mark_end();

        const auto sync = cudaStreamSynchronize(st);
#if KIMI_PREFILL_DOWN_OWNER_ROWS_CHECK
        if (rep) {
            const auto rc = rep->report_down(args.comm, sp_rank, false, sync);
            if (rc != KIMI_FAST_OK) { drain_all(); return rc; }
        }
#endif
        if (sync != cudaSuccess) {
            return fail_cuda(do_head ? "sync_head" : "sync_end", args.num_layers);
        }

        if (args.comm) {
            if (kimi_comm_v5_get_error(args.comm) != COMM_V5_OK) {
                drain_all();
                return KIMI_FAST_ERR_RDMA;
            }
        } else if (rdma && args.comm_mem && args.comm_mem->ctl) {
            if (__atomic_load_n(&args.comm_mem->ctl->first_err, __ATOMIC_ACQUIRE) != 0ull ||
                __atomic_load_n(&args.comm_mem->ctl->err, __ATOMIC_ACQUIRE) != 0ull ||
                __atomic_load_n(&args.comm_mem->ctl->gpu_err, __ATOMIC_ACQUIRE) != 0ull) {
                drain_all();
                return KIMI_FAST_ERR_RDMA;
            }
        }

#if KIMI_PREFILL_SKIP_PLACEHOLDER_ROWS_CHECK
        if (rdma && !ws.report_router_check(args.comm_mem->rank, false)) return fail_cuda("router_check", args.num_layers);
#endif
#if KIMI_PREFILL_DOWN_TWO_PASS && KIMI_PREFILL_DOWN_TWO_PASS_CHECK
        if (check_down && rdma && ws.h_act_cnts_pinned[0] != 0u) {
            float failed_ranks;
            std::memcpy(&failed_ranks, ws.h_act_cnts_pinned, sizeof(float));
            if (args.comm_mem->rank == 0u)
                std::fprintf(stderr, "[down-check] chunk rejected by %.0f ranks\n", failed_ranks);
            return KIMI_FAST_ERR_CUDA;
        }
#endif
#if KIMI_PREFILL_KDA_L2_CHECK
        if (++ws.kda_check.steps % 64 == 0 && !ws.kda_check.report("periodic"))
            return fail_cuda("kda_check_read", args.num_layers);
#endif
#if KIMI_PREFILL_KDA_L2
        for (uint32_t i = 0; i < timed_h1_count; ++i) {
            float ms = 0;
            const auto& events = ws.kda_h1_time[i];
            if (cudaEventElapsedTime(&ms, events[0], events[1]) != cudaSuccess)
                return fail_cuda("kda_h1_time", args.num_layers);
            prof->ms_kda_core += ms;
            ++prof->kda_split_layers;
        }
#endif
        const double total_prof_ms = tmr->collect_all_ms();

        if (print_env_prof) {
            const uint32_t avg_slabs = (env_prof.mla_layers > 0u) ? (prof_mla_slabs / env_prof.mla_layers) : 0u;
            const uint32_t avg_u     = (prof_mla_u_cnt > 0u) ? static_cast<uint32_t>(prof_mla_u_sum / prof_mla_u_cnt) : 0u;
            std::fprintf(stderr,
                "[prefill_v7 profile M=%u kv=%u] total=%.1f ms | emb=%.1f ares=%.1f kda_g=%.1f kda=%.1f "
                "mla_g=%.1f dsa=%.1f mla=%.1f o=%.1f dfn=%.1f rtr=%.1f dn=%.1f moe=%.1f sh=%.1f up=%.1f comm=%.1f lm=%.1f "
                "| path=%s slabs=%u avgU=%u\n",
                M, total_kv_len, total_prof_ms,
                env_prof.ms_embed, env_prof.ms_attn_res, env_prof.ms_kda_gemms, env_prof.ms_kda_core,
                env_prof.ms_mla_gemms + env_prof.ms_mla_kv, env_prof.ms_dsa_tc, env_prof.ms_mla_flash,
                env_prof.ms_oproj, env_prof.ms_dense_ffn, env_prof.ms_router, env_prof.ms_down_proj,
                env_prof.ms_moe_k1p5, env_prof.ms_shared_k2, env_prof.ms_up_proj, env_prof.ms_comm,
                env_prof.ms_lm_head, prof_mla_path, avg_slabs, avg_u);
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
};

}  // namespace

#if KIMI_PREFILL_DSA_THRESH
KimiFastStatus prepare_bulk_page_table(PrefillV7Workspace& ws, ShardedBulkKvArgs& bulk,
    const CommV5DevMem& mem, uint32_t world, const uint32_t* pages, uint32_t start, uint32_t rows,
    kimi_v7::DsaDispatch policy, uint32_t* counts, std::vector<uint32_t>& logical, cudaStream_t stream) {
    bulk.rank_own_cnts_dev = nullptr;
    const uint32_t end = start + rows, cap = std::min(ws.sh_tmp_cap, ws.sh_tmp_dsa_cap);
    if (!world || world > COMM_V5_MAX_RANKS || !ws.sh_tmp_mla || !ws.sh_tmp_dsa ||
        !ws.d_sh_bulk_rank_lps || !ws.d_sh_bulk_rank_cnts || end > ws.cfg.max_kv_len ||
        mem.prefill_peer_bytes < 256u * 1408u) return KIMI_FAST_OK;
    const auto limit = prefill_table_limit(ws, world, start, rows, policy);
    const bool full = end > std::min(cap, limit);
    if (full && (end > 1048576u || start < KIMI_IDX_KEEP || cap < 4096u ||
                 world < 2 || end > ws.su_sc.max_kv_len)) return KIMI_FAST_OK;
    const unsigned tokens = full ? end : start, num_pages = (tokens + 255u) / 256u;
    std::fill_n(counts, world, 0u);
    for (unsigned lp = 0; lp < num_pages; ++lp) {
        if (pages[lp] != UINT32_MAX) ++counts[sched_page_owner(pages[lp], lp, world)];
    }
    const unsigned most = *std::max_element(counts, counts + world);
    const unsigned stride = std::max(1u, most);
    if (full && (most > ws.dsa_sc.max_pages || most > SH_BULK_LP_STRIDE_CAP ||
        size_t(most) * 256u * KIMI_IDX_DIM > size_t(ws.sh_tmp_cap) * 576u)) return KIMI_FAST_OK;
    if (stride > SH_BULK_LP_STRIDE_CAP) return KIMI_FAST_ERR_INVALID_ARG;
    if (num_pages) {
        logical.assign(size_t(world) * stride, 0u);
        uint32_t cursor[COMM_V5_MAX_RANKS]{};
        for (unsigned lp = 0; lp < num_pages; ++lp) {
            if (pages[lp] == UINT32_MAX) continue;
            const auto owner = sched_page_owner(pages[lp], lp, world);
            logical[size_t(owner) * stride + cursor[owner]++] = lp;
        }
        if (cudaMemcpyAsync(ws.d_sh_bulk_rank_lps, logical.data(), logical.size() * sizeof(uint32_t),
                            cudaMemcpyHostToDevice, stream) != cudaSuccess ||
            cudaMemcpyAsync(ws.d_sh_bulk_rank_cnts, counts, world * sizeof(uint32_t),
                            cudaMemcpyHostToDevice, stream) != cudaSuccess) return KIMI_FAST_ERR_CUDA;
    }
    bulk.max_own_stride = stride;
    bulk.max_own_pages = most;
    bulk.rank_lps_dev = ws.d_sh_bulk_rank_lps;
    bulk.rank_own_cnts_dev = ws.d_sh_bulk_rank_cnts;
    bulk.early_two_stage = full && end <= std::min(kimi_v7::legacy_dsa_dispatch.two_stage, cap);
    if (full) bulk.min_own_keys = kimi_v7::dsa_min_shard_keys(counts, world,
        sched_page_owner(pages[num_pages - 1], num_pages - 1, world), tokens);
#if KIMI_DSA_GLOBAL_THRESHOLD
    if (full) bulk.min_own_pages = *std::min_element(counts, counts + world);
#endif
    return KIMI_FAST_OK;
}

KimiFastStatus replay_dsa_dispatch(PrefillV7Workspace& ws, const PrefillV7RunArgs& args,
                                   unsigned rows, unsigned start, kimi_v7::DsaDispatch limits, bool legacy, uint8_t* snapshot,
                                   void (*sim_send_barrier)(cudaStream_t, const char*)) {
    PrefillChunk chunk{ws, args, nullptr, rows, start, false, false, nullptr};
    chunk.rdma = chunk.sharded_mla = true;
    chunk.total_kv_len = start + rows;
    chunk.st = args.stream_main;
    chunk.use_side = args.stream_side != nullptr;
    chunk.st_side = args.stream_side;
    chunk.dsa_policy = limits;
    chunk.legacy_dsa = legacy;
    chunk.dsa_snapshot = snapshot;
#if KIMI_PREFILL_DSA_THRESH_CHECK
    chunk.check_dispatch = snapshot != nullptr;
#endif
    chunk.collectives.sim_send_barrier = sim_send_barrier;
    chunk.bind_sp_buffers();
    chunk.tmr.emplace(false, chunk.st);
    auto report = [&](const char* step, KimiFastStatus status) {
        if (status != KIMI_FAST_OK)
            std::fprintf(stderr, "[26] replay_dsa_dispatch rank=%u M=%u L=%u step=%s kimi_rc=%d\n",
                         args.comm_mem->rank, rows, start + rows, step, int(status));
        return status;
    };
    auto rc = chunk.prepare_attention_layout();
    if (rc != KIMI_FAST_OK) return report("prepare_attention_layout", rc);
    bool dsa, bulk, two;
    chunk.compute_mla_dispatch(args.layers[0], start, rows, dsa, bulk, two);
    const auto cap = std::min({limits.two_stage, ws.sh_tmp_cap, ws.sh_tmp_dsa_cap});
    if (!dsa || two != (start + rows > cap) || two == bulk) {
        std::fprintf(stderr, "[26] compute_mla_dispatch rank=%u M=%u L=%u cap=%u dsa=%d bulk=%d two=%d\n",
                     args.comm_mem->rank, rows, start + rows, cap, dsa, bulk, two);
        return KIMI_FAST_ERR_INVALID_ARG;
    }
    chunk.prepare_ffn_workspace();
    rc = chunk.run_layers();
    if (rc != KIMI_FAST_OK) return report("run_layers", rc);
    bool copied{};
    uint32_t* token{};
    const auto launch_error = kimi::attn_res_take_launch_error();
    if (launch_error != cudaSuccess) {
        std::fprintf(stderr, "[26] AttnRes rank=%u: %s\n", args.comm_mem->rank, cudaGetErrorString(launch_error));
        return KIMI_FAST_ERR_CUDA;
    }
    return report("write_final_hidden_and_head", chunk.write_final_hidden_and_head(copied, token));
}
#endif

#if KIMI_DSA_GLOBAL_THRESHOLD
// Run stage one in isolation on a packed key shard with a fresh set of collective slots.
KimiFastStatus replay_dsa_stage(PrefillV7Workspace& ws, const PrefillV7RunArgs& args,
                                unsigned rows, unsigned first_pos, const __nv_bfloat16* keys,
                                unsigned local_keys, const unsigned* pages, bool global_floor) {
    PrefillChunk chunk{ws, args, nullptr, rows, first_pos, false, false, nullptr};
    chunk.rdma = true;
    chunk.st = args.stream_main;
    chunk.collectives.dsa_owner_merge = args.opt_dsa_owner_merge != 0;
    chunk.tmr.emplace(false, chunk.st);
    if (global_floor) return chunk.run_global_dsa(0, rows, first_pos, keys, local_keys, pages);

    // Replay the serial local-floor schedule and the full-width serving merge.
    for (unsigned q0 = 0; q0 < rows; q0 += ws.cfg.dsa_slab_m) {
        unsigned n = std::min(ws.cfg.dsa_slab_m, rows - q0);
        auto* pos = ws.dsa_topk_pos + size_t(q0) * KIMI_IDX_KEEP;
        if (!kimi_v7::launch_dsa_tc_pruned_topk_v7(
                ws.idx_q + size_t(q0) * KIMI_IDX_HEADS * KIMI_IDX_DIM, ws.idx_w_f32 + size_t(q0) * KIMI_IDX_HEADS,
                keys, ws.d_dsa_bounds, first_pos + q0, n, local_keys, KIMI_IDX_KEEP, 1, pos, ws.dsa_topk_scores,
                ws.dsa_sc, nullptr, chunk.st, pages) ||
            !chunk.collectives.comm_sharded_dsa_topk_bulk_merge(ws.dsa_topk_scores, pos, n, KIMI_IDX_KEEP, pos, chunk.st))
            return chunk.fail_cuda("dsa_local_replay", 0);
    }
    return KIMI_FAST_OK;
}
#endif

#if KIMI_DSA_PERSIST_BOUNDS && KIMI_DSA_ADAPTIVE_STAGE2
KimiFastStatus test_absorbed_stage2(PrefillV7Workspace& ws, const PrefillV7RunArgs& args,
                                    const __nv_bfloat16* pages, uint64_t stride, uint32_t rows,
                                    uint32_t prefix, bool full_reference) {
    PrefillChunk chunk{ws, args, nullptr, rows, prefix - rows, false, false, nullptr};
    chunk.st = args.stream_main;
    chunk.rdma = true;
    chunk.tmr.emplace(false, chunk.st);
    const uint32_t slab = uint32_t(ws.w_stage_attn_bytes / (2u * ABS_ROW_BYTES));
    const MlaTile tile{args.layers[0], 0u, rows, prefix - rows, 0u, prefix, slab, true};
    if (full_reference) return chunk.run_full_prefix_mla(tile, pages, stride);
    return chunk.adaptive_prefix_mla(tile, pages, stride, args.comm_mem->ranks, *args.sharded_bulk_kv);
}
#endif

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
#if KIMI_TURBO_PREFILL_DYNK
    return exec_prefill_chunk_v7(ws, args, h_tokens, M, start_pos, is_last_chunk, need_head, out_next_token, 0u);
}

KimiFastStatus exec_prefill_chunk_v7(
    PrefillV7Workspace& ws, const PrefillV7RunArgs& args, const uint32_t* h_tokens, uint32_t M,
    uint32_t start_pos, bool is_last_chunk, bool need_head, uint32_t* out_next_token, uint32_t dynk_rows)
{
#endif
#if KIMI_PREFILL_SUPERCHUNK
    if (ws.cfg.superchunk && !ws.select_arena_rows(M)) return KIMI_FAST_ERR_INVALID_ARG;
#endif
    PrefillChunk chunk{ws, args, h_tokens, M, start_pos, is_last_chunk, need_head, out_next_token};
#if KIMI_TURBO_PREFILL_DYNK
    chunk.dynk_rows = dynk_rows;
#endif
    (void)kimi::attn_res_take_launch_error();  // drop errors latched before this chunk
    auto rc = chunk.validate_chunk();
    if (rc != KIMI_FAST_OK) return rc;
    rc = chunk.prepare_attention_layout();
    if (rc != KIMI_FAST_OK) return rc;
    chunk.prepare_ffn_workspace();
    rc = chunk.gather_embeddings();
    if (rc != KIMI_FAST_OK) return rc;
#if KIMI_DSA_GLOBAL_THRESHOLD_CHECK
    const auto previous_slabs = ws.dsa_check_slabs;
    const auto previous_bad = ws.dsa_check_bad;
#endif
#if KIMI_PREFILL_DSA_THRESH_CHECK
    const auto previous_bad_words = ws.threshold_bad;
#endif
    rc = chunk.run_layers();
    if (args.out_row_coupled) *args.out_row_coupled += chunk.row_coupled_paths;
    if (rc != KIMI_FAST_OK) return rc;
    bool copied_next_tok = false;
    uint32_t* h_otok_used = nullptr;
    rc = chunk.write_final_hidden_and_head(copied_next_tok, h_otok_used);
    if (rc != KIMI_FAST_OK) return rc;
    // A failed AttnRes launch must never publish committed_kv_len or the next token.
    if (kimi::attn_res_take_launch_error() != cudaSuccess) return chunk.fail_cuda("attn_res", args.num_layers);
#if KIMI_PREFILL_DSA_THRESH_CHECK
    ws.finish_threshold_chunk(args.comm_mem, previous_bad_words);
#endif
#if KIMI_DSA_GLOBAL_THRESHOLD_CHECK
    if (ws.dsa_check_slabs != previous_slabs) {
        ++ws.dsa_check_steps;
        if (ws.dsa_check_steps == 1 || ws.dsa_check_steps % 64 == 0 || ws.dsa_check_bad != previous_bad)
            ws.report_dsa_check("prefill");
    }
#endif
#if KIMI_PREFILL_GROUP_PARALLEL_CHECK
    rc = chunk.retire_slots_and_commit(copied_next_tok, h_otok_used);
    if (rc == KIMI_FAST_OK &&
        !kimi_v7::moe_v7_group_check_report(args.comm_mem ? args.comm_mem->rank : 0u, "chunk", false,
                                             args.stream_main)) {
        return KIMI_FAST_ERR_CUDA;
    }
    return rc;
#else
    return chunk.retire_slots_and_commit(copied_next_tok, h_otok_used);
#endif
}

#if KIMI_PACKED_PREFILL
namespace {

// AND byte 0 covers local validation/launch/stream errors. AND byte 1
// admits the packed output only if every rank saw row-independent math.
KimiFastStatus packed_moe_vote(CommV5Handle* comm, bool ok, bool clean, bool& replay) {
    uint8_t local[2] = {uint8_t(ok), uint8_t(clean)};
    uint8_t all[2] = {local[0], local[1]};
    if (comm && !kimi_comm_v5_ctrl_allreduce_and_bytes(comm, local, all, sizeof(all))) {
        return KIMI_FAST_ERR_RDMA;
    }
    replay = !all[1];
    return all[0] ? KIMI_FAST_OK : KIMI_FAST_ERR_CUDA;
}

}  // namespace

KimiFastStatus exec_packed_moe_pair_v7(PrefillV7Workspace& ws, const kimi::LoadedLayer& layer,
                                      uint32_t first, uint32_t second, cudaStream_t stream,
                                      CommV5Handle* comm, bool* replayed) {
    const bool valid = packed_pair_fits(first, second, ws.cfg.max_chunk_m) && ws.cfg.rdma_enabled == bool(comm);
    const auto* blobs = static_cast<const uint8_t*>(layer.moe_tp6_buf.ptr);
    const uint32_t l = layer.layer_idx;
    bool ok = valid && ws.initialized && blobs && l < KIMI_NUM_LAYERS && ws.moe_sign_trace && ws.h_act_cnts_pinned;
    const kimi_v7::MoeV7SignMeta* meta = nullptr;
    if (ok && ws.moe_sign_cache) {
        if (ws.moe_sign_cache_blobs[l] != blobs || ws.moe_sign_cache_mask[l] != 3u) {
            ok = kimi_v7::launch_moe_v7_verify_signs(blobs, ws.moe_sign_cache + l, true, true, stream,
                                                    layer.moe_layout);
            if (ok) {
                ws.moe_sign_cache_blobs[l] = blobs;
                ws.moe_sign_cache_mask[l] = 3u;
            }
        }
        meta = ws.moe_sign_cache + l;
    }
    auto launch = [&](uint32_t row, uint32_t rows, uint32_t* trace) {
        // Shared FFN has consumed the normalized input. Its BF16 [M,7168]
        // allocation holds exactly M tiles of 3584 floats each.
        static_assert(KIMI_HIDDEN * sizeof(__nv_bfloat16) == KIMI_ROUTED_HIDDEN * sizeof(float));
        const size_t x = size_t(row) * KIMI_ROUTED_HIDDEN, k = size_t(row) * KIMI_TOP_K;
        return kimi_v7::launch_moe_prefill_v7(ws.down_lat + x, ws.topk_ids + k, ws.topk_gates + k, blobs,
                ws.moe_f32 + x, rows, ws.moe_sc, stream, reinterpret_cast<float*>(ws.norm_bf16), ws.cfg.max_chunk_m,
                nullptr, 1, 1, meta, layer.moe_layout, trace);
    };
    if (ok) ok = launch(0u, first + second, ws.moe_sign_trace);
    static_assert(COMM_V5_MAX_RANKS >= 4u, "pinned attention scratch holds one MoE trace");
    if (ok) ok = cudaMemcpyAsync(ws.h_act_cnts_pinned, ws.moe_sign_trace, 4u * sizeof(uint32_t),
                                 cudaMemcpyDeviceToHost, stream) == cudaSuccess;
    ok = cudaStreamSynchronize(stream) == cudaSuccess && ok;
    bool replay = false;
    bool clean = ok && !packed_moe_needs_replay(ws.h_act_cnts_pinned);
    auto* probe = ws.packed_probe;
    if (probe) ++probe->layers;
    const bool observe = probe && l == probe->target_layer;
    if (observe) {
        clean = clean && !probe->request_replay;
        probe->local_replay = !clean;
    }
    auto rc = packed_moe_vote(comm, ok, clean, replay);
    if (rc != KIMI_FAST_OK) return rc;
    if (probe && !replay && probe->first_clean_layer == UINT32_MAX) probe->first_clean_layer = l;
    if (replayed) *replayed = replay;
    if (!replay) return KIMI_FAST_OK;
    // Replay both members at their original sizes, including the original Down
    // pass boundaries. Neither a consumer nor a collective has seen the trial.
    ok = launch(0u, first, nullptr) && launch(first, second, nullptr);
    ok = cudaStreamSynchronize(stream) == cudaSuccess && ok;
    rc = packed_moe_vote(comm, ok, true, replay);
    if (observe) probe->replayed = rc == KIMI_FAST_OK;
    return rc;
}

namespace {

bool pack_member_supported(const PackedPrefillMember& member) {
    const auto& a = member.args;
    const bool kv_ok = a.sharded_mla_fn
        ? a.sharded_bulk_kv && a.sharded_bulk_kv->seq_gpages_dev && member.ws.cfg.rdma_enabled &&
          uint64_t(member.start) + member.rows <= member.ws.sh_tmp_cap
        : !a.sharded_bulk_kv;
    return member.ws.initialized && kv_ok &&
           (!member.ws.cfg.rdma_enabled || (a.comm && a.comm_mem && a.dr_desc)) &&
           !a.prof && !a.moe_sign_trace && a.opt_moe_prewht_fc1 != 0 && a.opt_moe_postwht_4pass != 0;
}

// Both members issue collectives on the same stream and mesh. Carry the
// live scatter/gather slots across every change of sequence.
void handoff_slots(const PrefillChunk& from, PrefillChunk& to) {
    to.collectives.pf_slot_cur = from.collectives.pf_slot_cur;
    to.collectives.sc_live_mask = from.collectives.sc_live_mask;
    to.collectives.ga_live_mask = from.collectives.ga_live_mask;
}

// Both routes have finished on the main stream. Each original workspace keeps
// its shared-FFN result while the first workspace holds the combined expert rows.
KimiFastStatus packed_layer_experts(PrefillChunk& a, PrefillChunk& b, const kimi::LoadedLayer& layer) {
    const size_t x = size_t(a.M) * KIMI_ROUTED_HIDDEN, k = size_t(a.M) * KIMI_TOP_K;
    const size_t nx = size_t(b.M) * KIMI_ROUTED_HIDDEN, nk = size_t(b.M) * KIMI_TOP_K;
    auto copy = [&](void* dst, const void* src, size_t bytes) {
        return cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, a.st) == cudaSuccess;
    };
    if (!copy(a.ws.down_lat + x, b.ws.down_lat, nx * sizeof(__nv_bfloat16)) ||
        !copy(a.ws.topk_ids + k, b.ws.topk_ids, nk * sizeof(uint32_t)) ||
        !copy(a.ws.topk_gates + k, b.ws.topk_gates, nk * sizeof(float))) return a.fail_cuda("packed_route", layer.layer_idx);
    auto rc = exec_packed_moe_pair_v7(a.ws, layer, a.M, b.M, a.st, a.args.comm);
    if (rc != KIMI_FAST_OK) return rc;
    return copy(b.ws.moe_f32, a.ws.moe_f32 + x, nx * sizeof(float))
        ? KIMI_FAST_OK : a.fail_cuda("packed_output", layer.layer_idx);
}

KimiFastStatus packed_layer_start(PrefillChunk& c, PrefillLayer& layer, bool routed) {
    auto rc = c.run_layer_attention(layer);
    if (rc != KIMI_FAST_OK) return rc;
    if (routed) return c.route_moe_and_launch_shared(layer);
    return c.run_layer_ffn(layer);
}

KimiFastStatus packed_layer_finish(PrefillChunk& c, PrefillLayer& layer, bool routed) {
    if (routed) {
        c.packed_experts_ready = true;
        auto rc = c.run_routed_experts(layer);
        c.packed_experts_ready = false;
        if (rc != KIMI_FAST_OK) return rc;
    }
    return c.capture_layer_taps(layer);
}

KimiFastStatus packed_layers(PrefillChunk& a, PrefillChunk& b) {
    for (uint32_t l = 0; l < a.args.num_layers; ++l) {
        const auto& weights = a.args.layers[l];
        PrefillLayer la{weights, l}, lb{weights, l};
        const bool routed = !weights.is_dense_ffn;
        auto rc = packed_layer_start(a, la, routed);
        handoff_slots(a, b);
        if (rc == KIMI_FAST_OK) rc = packed_layer_start(b, lb, routed);
        handoff_slots(b, a);
        if (routed && rc == KIMI_FAST_OK) rc = packed_layer_experts(a, b, weights);
        if (rc == KIMI_FAST_OK) rc = packed_layer_finish(a, la, routed);
        handoff_slots(a, b);
        if (rc == KIMI_FAST_OK) rc = packed_layer_finish(b, lb, routed);
        handoff_slots(b, a);
        if (rc != KIMI_FAST_OK) return rc;
    }
    return KIMI_FAST_OK;
}

bool packed_attention_supported(PrefillChunk& c) {
    // The DSA pruning path allocates a host survivor-count vector. The
    // unpruned full-prefix path uses only preallocated workspace on every rank.
    if (c.ws.cfg.enable_dsa_pruning && c.total_mla_layers != 0u) {
        const uint64_t max_keys = c.sharded_mla
            ? uint64_t(c.args.sharded_bulk_kv->max_own_pages) * 256u : c.total_kv_len;
        if (max_keys > 8192u) return false;
    }
    for (uint32_t l = 0; l < c.args.num_layers; ++l) {
        const auto& layer = c.args.layers[l];
        if (!layer.is_dense_ffn && !layer.moe_tp6_buf.ptr) return false;
        if (layer.is_mla && c.sharded_mla) {
            bool dsa, bulk, two_stage;
            c.compute_mla_dispatch(layer, c.start_pos, c.M, dsa, bulk, two_stage);
            if (!two_stage || c.total_kv_len > c.ws.sh_tmp_cap) return false;
        }
    }
    return true;
}

void publish_packed_member(PrefillChunk& c, bool copied, uint32_t token) {
    for (uint32_t l = 0; !c.sharded_mla && l < c.total_mla_layers; ++l) {
        c.args.ctx_pools[l].committed_kv_len = c.total_kv_len;
        if (c.args.dsa_bounds_dirty) c.args.dsa_bounds_dirty[l] = true;
    }
    if (copied) *c.out_next_token = token;
    if (c.args.out_row_coupled) *c.args.out_row_coupled += c.row_coupled_paths;
}

}  // namespace

KimiFastStatus exec_packed_prefill_pair_v7(const PackedPrefillMember& first, const PackedPrefillMember& second,
                                         bool* unsupported) {
    if (unsupported) *unsupported = false;
    auto* comm = first.args.comm;
    bool valid = pack_member_supported(first) && pack_member_supported(second) &&
        first.ws.dev_arena != second.ws.dev_arena && first.args.comm == second.args.comm &&
        first.args.comm_mem == second.args.comm_mem && first.ws.cfg.rdma_enabled == bool(comm) &&
        second.ws.cfg.rdma_enabled == bool(comm) && packed_pair_fits(first.rows, second.rows, first.ws.cfg.max_chunk_m) &&
        first.args.layers == second.args.layers && first.args.num_layers == second.args.num_layers &&
        first.args.stream_main == second.args.stream_main;
    auto aa = first.args, ab = second.args;
    // The local shared expert can run on main. Serializing it also lets the two
    // standalone calls and the pair use the same split/join event handles.
    aa.h_pinned_token = first.ws.h_fb_out_tok;
    ab.h_pinned_token = second.ws.h_fb_out_tok;
    aa.stream_side = ab.stream_side = nullptr;
    aa.ev_split = ab.ev_split = aa.ev_join = ab.ev_join = nullptr;
    PrefillChunk a{first.ws, aa, first.tokens, first.rows, first.start, first.need_head,
                   first.need_head, first.next_token};
    PrefillChunk b{second.ws, ab, second.tokens, second.rows, second.start, second.need_head,
                   second.need_head, second.next_token};
    a.paired = b.paired = true;
    auto rc = valid ? a.validate_chunk() : KIMI_FAST_ERR_INVALID_ARG;
    if (rc == KIMI_FAST_OK) rc = b.validate_chunk();
    bool supported = true;
    (void)kimi::attn_res_take_launch_error();
    for (auto* c : {&a, &b}) {
        if (rc != KIMI_FAST_OK) break;
        rc = c->prepare_attention_layout();
        if (rc != KIMI_FAST_OK) break;
        supported &= packed_attention_supported(*c);
        c->prepare_ffn_workspace();
        if (c == &b) handoff_slots(a, b);
        rc = c->gather_embeddings();
    }
    handoff_slots(b, a);
    // Page maps and embeddings are workspace-only. Check the original MLA
    // dispatch on every rank before writing either sequence or running RDMA.
    bool declined = false;
    rc = packed_moe_vote(comm, rc == KIMI_FAST_OK && cudaStreamSynchronize(aa.stream_main) == cudaSuccess,
                         supported, declined);
    if (rc != KIMI_FAST_OK) return rc;
    if (declined) {
        if (unsupported) *unsupported = true;
        return KIMI_FAST_ERR_INVALID_ARG;
    }
#if KIMI_PREFILL_DSA_THRESH_CHECK
    auto previous_bad = a.ws.threshold_bad;
    auto second_bad = b.ws.threshold_bad, second_entries = b.ws.threshold_entries;
#endif
    rc = packed_layers(a, b);
    bool ca = false, cb = false;
    uint32_t *ha = nullptr, *hb = nullptr;
    if (rc == KIMI_FAST_OK) rc = a.write_final_hidden_and_head(ca, ha);
    handoff_slots(a, b);
    if (rc == KIMI_FAST_OK) rc = b.write_final_hidden_and_head(cb, hb);
    if (kimi::attn_res_take_launch_error() != cudaSuccess || cudaPeekAtLastError() != cudaSuccess) {
        rc = KIMI_FAST_ERR_CUDA;
    }
    if (rc != KIMI_FAST_OK) b.abort_comm();
    if (rc == KIMI_FAST_OK && comm) {
        // No subsequent prefill can reuse slot zero until every rank has
        // completed all outstanding waits on this stream and joined the vote.
        rc = cudaStreamSynchronize(a.st) == cudaSuccess && kimi_comm_v5_get_error(comm) == COMM_V5_OK
            ? KIMI_FAST_OK : KIMI_FAST_ERR_RDMA;
        bool unused = false;
        rc = packed_moe_vote(comm, rc == KIMI_FAST_OK, true, unused);
    } else if (cudaStreamSynchronize(a.st) != cudaSuccess) {
        rc = KIMI_FAST_ERR_CUDA;
    }
    if (rc != KIMI_FAST_OK) return rc;
    publish_packed_member(a, ca, ca ? *ha : 0u);
    publish_packed_member(b, cb, cb ? *hb : 0u);
#if KIMI_PREFILL_DSA_THRESH_CHECK
    a.ws.threshold_bad += b.ws.threshold_bad - second_bad;
    a.ws.threshold_entries += b.ws.threshold_entries - second_entries;
    a.ws.finish_threshold_chunk(aa.comm_mem, previous_bad);
#endif
    return KIMI_FAST_OK;
}
#endif

}  // namespace kimi_prefill_v7
