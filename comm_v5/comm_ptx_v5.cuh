// comm_ptx_v5.cuh — Self-contained Blackwell sm_121a PTX & device sync primitives for comm_v5
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include "kimi_comm_v5.h"

namespace kimi_comm_v5 {

__device__ __forceinline__ uint64_t ld_acq_sys_u64(const uint64_t* p) {
    uint64_t v;
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ uint64_t ld_vol_global_u64(const uint64_t* p) {
    uint64_t v;
    asm volatile("ld.volatile.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ void st_rel_sys_u64(uint64_t* p, uint64_t v) {
    asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(p), "l"(v) : "memory");
}

__device__ __forceinline__ uint64_t ld_acq_gpu_u64(const uint64_t* p) {
    uint64_t v;
    asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ void st_rel_gpu_u64(uint64_t* p, uint64_t v) {
    asm volatile("st.release.gpu.global.u64 [%0], %1;" :: "l"(p), "l"(v) : "memory");
}

__device__ __forceinline__ uint32_t atomic_add_gpu_u32(uint32_t* p, uint32_t v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    uint32_t old;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;"
                 : "=r"(old) : "l"(p), "r"(v) : "memory");
    return old;
#else
    __threadfence();
    uint32_t old = ::atomicAdd(p, v);
    __threadfence();
    return old;
#endif
}

__device__ __forceinline__ uint32_t atomic_cas_gpu_u32(uint32_t* p, uint32_t cmp, uint32_t val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    uint32_t old;
    asm volatile("atom.acq_rel.gpu.global.cas.b32 %0, [%1], %2, %3;"
                 : "=r"(old) : "l"(p), "r"(cmp), "r"(val) : "memory");
    return old;
#else
    __threadfence();
    uint32_t old = ::atomicCAS(p, cmp, val);
    __threadfence();
    return old;
#endif
}

__device__ __forceinline__ uint32_t ld_acq_gpu_u32(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ uint32_t ld_vol_global_u32(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ void st_rel_gpu_u32(uint32_t* p, uint32_t v) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ uint64_t atomic_cas_sys_u64(uint64_t* p, uint64_t cmp, uint64_t val) {
    uint64_t old;
    asm volatile("atom.acq_rel.sys.global.cas.b64 %0, [%1], %2, %3;"
                 : "=l"(old) : "l"(p), "l"(cmp), "l"(val) : "memory");
    return old;
}

__device__ __forceinline__ void fence_sys() {
    asm volatile("fence.acq_rel.sys;" ::: "memory");
}

__device__ __forceinline__ uint64_t globaltimer_ns() {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

__device__ __forceinline__ void sleep_ns(uint32_t ns) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("nanosleep.u32 %0;" :: "r"(ns));
#else
    (void)ns;
#endif
}

__device__ __forceinline__ void sleep_adaptive(uint32_t spin, uint32_t min_ns) {
    // Keep fast <= ~200 us waits at minimum interval; yield SMs smoothly under heavy skew/SimMesh contention
    uint32_t ns = (spin < 2048u) ? min_ns : ((spin < 16384u) ? 512u : 4096u);
    sleep_ns(ns);
}

__device__ __forceinline__ void l2_prefetch_128b(const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("prefetch.global.L2::evict_normal [%0];" :: "l"(p));
#else
    (void)p;
#endif
}

// Strict-aliasing-safe BF16x2 pack/unpack helpers
__device__ __forceinline__ uint32_t f32x2_to_bf16x2_bits(float lo, float hi) {
    __nv_bfloat162 h = __floats2bfloat162_rn(lo, hi);
    uint32_t bits = 0u;
    memcpy(&bits, &h, sizeof(bits));
    return bits;
}

__device__ __forceinline__ void bf16x2_bits_accum(uint32_t bits, float& a0, float& a1) {
    __nv_bfloat162 h;
    memcpy(&h, &bits, sizeof(h));
    a0 += __bfloat162float(h.x);
    a1 += __bfloat162float(h.y);
}

__device__ __forceinline__ float warp_sum_f32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_max_f32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

__device__ __forceinline__ uint64_t* ptr_wait_done_seq(const CommV5DevMem& m, uint32_t gs) {
    return m.gpu_ctl ? &m.gpu_ctl->wait_done_seq[gs] : &m.ctl->wait_done_seq[gs];
}
__device__ __forceinline__ uint32_t* ptr_wait_done_ok(const CommV5DevMem& m, uint32_t gs) {
    return m.gpu_ctl ? &m.gpu_ctl->wait_done_ok[gs] : &m.ctl->wait_done_ok[gs];
}
__device__ __forceinline__ uint32_t* ptr_cta_enter_cnt(const CommV5DevMem& m, uint32_t gs) {
    return m.gpu_ctl ? &m.gpu_ctl->cta_enter_cnt[gs] : &m.ctl->cta_enter_cnt[gs];
}
__device__ __forceinline__ uint32_t* ptr_cta_done_cnt(const CommV5DevMem& m, uint32_t gs) {
    return m.gpu_ctl ? &m.gpu_ctl->cta_done_cnt[gs] : &m.ctl->cta_done_cnt[gs];
}
__device__ __forceinline__ uint64_t* ptr_scatter_gate_cnt(const CommV5DevMem& m, uint32_t pslot) {
    return m.gpu_ctl ? &m.gpu_ctl->scatter_gate_cnt[pslot] : &m.ctl->scatter_gate_cnt[pslot];
}
__device__ __forceinline__ uint32_t* ptr_scatter_gate_ok(const CommV5DevMem& m, uint32_t pslot) {
    return m.gpu_ctl ? &m.gpu_ctl->scatter_gate_ok[pslot] : &m.ctl->scatter_gate_ok[pslot];
}
__device__ __forceinline__ uint64_t* ptr_slot_last_seq(const CommV5DevMem& m, uint32_t gslot) {
    return (m.gpu_ctl && gslot < COMM_V5_DECODE_GSLOTS)
        ? &m.gpu_ctl->slot_last_seq[gslot]
        : &m.ctl->slot_last_seq[gslot];
}
__device__ __forceinline__ uint32_t* ptr_slot_has_sent(const CommV5DevMem& m, uint32_t gslot) {
    return (m.gpu_ctl && gslot < COMM_V5_DECODE_GSLOTS)
        ? &m.gpu_ctl->slot_has_sent[gslot]
        : &m.ctl->slot_has_sent[gslot];
}

// Backward-compatible slot_has_sent encoding:
//   0 = never sent
//   1 = sent using all active rails (or legacy external kernel -> conservatively check all rails)
//   3 = sent using rail 0 ONLY (rail 1 never posted DMA -> safe to skip rail 1 slot_send_done check)
static constexpr uint32_t COMM_V5_SENT_ALL_RAILS  = 1u;
static constexpr uint32_t COMM_V5_SENT_RAIL0_ONLY = 3u;

__device__ __forceinline__ uint32_t slot_sent_flag_for_rails(uint32_t ar_rails) {
    return (ar_rails <= 1u) ? COMM_V5_SENT_RAIL0_ONLY : COMM_V5_SENT_ALL_RAILS;
}

__device__ __forceinline__ uint64_t* ptr_decode_slot_seq(const CommV5DevMem& m, uint32_t slot) {
    // Slots 0..4 live in GPU HBM gpu_ctl when credit_fast=1; slot 5 (COMM_V5_SLOT_AUX) stays
    // in ctl so external sharded-KV kernels in engine_batch.cu stay strictly synchronized.
    return (m.credit_fast != 0u && m.gpu_ctl != nullptr && slot < COMM_V5_SLOT_AUX)
        ? &m.gpu_ctl->decode_slot_seq[slot]
        : &m.ctl->decode_slot_seq[slot];
}

// Per-slot parity bank: since each logical slot has its own monotonic 64-bit seq,
// consecutive collectives on the same slot strictly alternate parity 0 <-> 1 regardless
// of how many other slots execute in between!
__device__ __forceinline__ uint32_t decode_gslot(uint32_t slot, uint64_t slot_seq) {
    return slot * COMM_V5_DECODE_PARITIES + static_cast<uint32_t>(slot_seq & 1ull);
}

// Double-buffered parity send bank [COMM_V5_DECODE_SLOTS + gslot] (disjoint from legacy 0..5!)
__device__ __forceinline__ uint8_t* decode_send_ptr(const CommV5DevMem& mem, uint32_t slot, uint64_t slot_seq) {
    return mem.decode_send + uint64_t(COMM_V5_DECODE_SLOTS + decode_gslot(slot, slot_seq)) * COMM_V5_DECODE_SLOT_BYTES;
}

__device__ __forceinline__ CommV5TraceRec* trace_rec_ptr(const CommV5DevMem& mem, uint64_t ring_idx) {
    return (mem.trace_enabled && mem.trace_buf)
        ? &mem.trace_buf[ring_idx & (COMM_V5_TRACE_CAP - 1u)]
        : nullptr;
}

__device__ __forceinline__ uint32_t active_rails_for(const CommV5DevMem& mem, uint32_t bytes) {
    if (mem.active_rails <= 1u) return 1u;
    return (bytes <= mem.single_rail_thresh) ? 1u : COMM_V5_RAILS;
}

// Host-side first-error-wins recorder for C launchers
static inline void host_record_err(const CommV5DevMem* mem, CommV5Status st) {
    if (!mem || !mem->ctl || st == COMM_V5_OK) return;
    uint64_t code = static_cast<uint64_t>(-static_cast<int64_t>(st));
    uint64_t expected = 0ull;
    __atomic_compare_exchange_n(&mem->ctl->first_err, &expected, code, false,
                                __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE);
    expected = 0ull;
    __atomic_compare_exchange_n(&mem->ctl->err, &expected, code, false,
                                __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE);
    expected = 0ull;
    __atomic_compare_exchange_n(&mem->ctl->fault_flag, &expected, code, false,
                                __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE);
}

// Fail-stop check: single system-acquire load on isolated fault_flag (replaces 4 blocking CCTL.IVALL loads!).
__device__ __forceinline__ bool check_fault(const CommV5DevMem& mem) {
    return (ld_acq_sys_u64(&mem.ctl->fault_flag) != 0ull);
}

// Fast non-flushing fault check for hot polling loops (volatile load; escalates to sys-acquire only if non-zero)
__device__ __forceinline__ bool check_fault_fast(const CommV5DevMem& mem) {
    if (__builtin_expect(ld_vol_global_u64(&mem.ctl->fault_flag) == 0ull, 1)) return false;
    return (ld_acq_sys_u64(&mem.ctl->fault_flag) != 0ull);
}

// First-error-wins GPU fault recorder
__device__ __forceinline__ void set_gpu_err(const CommV5DevMem& mem, CommV5Status st) {
    uint64_t code = static_cast<uint64_t>(-static_cast<int64_t>(st));
    atomic_cas_sys_u64(&mem.ctl->first_err, 0ull, code);
    atomic_cas_sys_u64(&mem.ctl->gpu_err, 0ull, code);
    atomic_cas_sys_u64(&mem.ctl->fault_flag, 0ull, code);
}

// Wait for ring credit for an ALREADY-RESERVED 0-based ring_idx AND optional NIC DMA send credit.
// Polls cheaply via ld.volatile.global and issues a SINGLE trailing fence.acq_rel.sys once satisfied
// (replaces 5 back-to-back ld.acquire.sys C2C round-trips on spin 0!).
__device__ __forceinline__ bool wait_ring_and_slot_credit(
    const CommV5DevMem& mem,
    uint64_t reserved_idx,
    bool check_slot,
    uint32_t prev_gslot,
    uint64_t prev_slot_seq)
{
    if (check_fault_fast(mem)) return false;
    uint64_t t0 = (mem.timeout_ns != 0ull) ? globaltimer_ns() : 0ull;
    uint32_t spin = 0u;
    for (;;) {
        if (spin != 0u && (spin & 63u) == 0u && check_fault_fast(mem)) return false;

        bool poll_ok = true;
        for (uint32_t r = 0u; r < mem.active_rails; r++) {
            uint64_t cons = ld_vol_global_u64(&mem.ctl->rail_consumed[r][0]);
            if (static_cast<uint64_t>(reserved_idx - cons) >= COMM_V5_RING_CAP) {
                poll_ok = false;
                break;
            }
            if (check_slot && ld_vol_global_u64(&mem.ctl->slot_send_done[r][prev_gslot]) != prev_slot_seq) {
                poll_ok = false;
                break;
            }
        }
        if (poll_ok) {
            // Single system-scope acquire/release fence orders CPU proxy DMA reads before our reuse writes!
            fence_sys();
            return true;
        }
        if (++spin >= 256u) {
            if (mem.timeout_ns != 0ull && (globaltimer_ns() - t0) > mem.timeout_ns) {
                set_gpu_err(mem, COMM_V5_ERR_GPU_TIMEOUT);
                return false;
            }
            sleep_adaptive(spin, 64u);
        }
    }
}

// Warp-0 parallel decode slot claim + ring/DMA credit acquisition (KIMI_COMM_V5_CREDIT_FAST=1):
//   - Slot CAS, per-slot seq (slots 0..4), and prev_seq/prev_flag all execute in GPU HBM (~40 ns).
//   - Lanes 0..4 issue ONE converged ld.acquire.sys over NVLink-C2C (fault_flag, rail_consumed[0..1],
//     slot_send_done[0..1] skipping rail 1 when prior send was 1-rail-only) IN PARALLEL with
//     Lane 5's atomicAdd(&mem.ctl->work_tail, 1ull) — collapsing 8 serial C2C ops + pre-stage
//     fence_sys() into 1 parallel C2C RTT!
//   - Soundness: ld.acquire.sys on slot_send_done synchronizes with CPU proxy __ATOMIC_RELEASE
//     after NIC CQE completion; warp convergence (__all_sync) + CTA __syncthreads() (or gpu-release
//     to DEC_SLOT_STAGING) strictly orders all subsequent staging writes after the acquire, and
//     the single post-stage fence_sys() flushes staging + wi->* before st.release.sys(&wi->tag).
// MUST be called by all 32 lanes of Warp 0 (converged, mask 0xFFFFFFFFu)!
__device__ __forceinline__ bool begin_decode_credit_warp0(
    const CommV5DevMem& mem,
    uint32_t slot,
    uint32_t* valid_ptr,
    uint32_t idle_val,
    uint32_t sending_val,
    uint64_t& out_ring_idx,
    uint64_t& out_seq)
{
    const uint32_t lane = threadIdx.x & 31u;

    uint32_t cas_ok    = 0u;
    uint32_t gslot     = 0u;
    uint32_t prev_flag = 0u;
    uint64_t seq       = 0ull;
    uint64_t prev_seq  = 0ull;

    if (lane == 0u) {
        if (slot >= COMM_V5_DECODE_SLOTS) {
            set_gpu_err(mem, COMM_V5_ERR_INVALID_ARG);
        } else if (atomic_cas_gpu_u32(valid_ptr, idle_val, sending_val) != idle_val) {
            if (!check_fault_fast(mem)) {
                set_gpu_err(mem, COMM_V5_ERR_INVALID_ARG);
            }
        } else {
            uint64_t* seq_p = ptr_decode_slot_seq(mem, slot);
            seq       = *seq_p + 1ull;
            *seq_p    = seq;
            gslot     = decode_gslot(slot, seq);
            prev_flag = *ptr_slot_has_sent(mem, gslot);
            prev_seq  = *ptr_slot_last_seq(mem, gslot);
            cas_ok    = 1u;
        }
    }

    cas_ok = __shfl_sync(0xFFFFFFFFu, cas_ok, 0);
    if (cas_ok == 0u) return false;

    gslot     = __shfl_sync(0xFFFFFFFFu, gslot, 0);
    prev_flag = __shfl_sync(0xFFFFFFFFu, prev_flag, 0);
    seq       = static_cast<uint64_t>(__shfl_sync(0xFFFFFFFFu, static_cast<unsigned long long>(seq), 0));
    prev_seq  = static_cast<uint64_t>(__shfl_sync(0xFFFFFFFFu, static_cast<unsigned long long>(prev_seq), 0));

    const bool check_slot  = (prev_flag != 0u);
    const bool check_rail1 = (mem.active_rails > 1u) && (prev_flag != COMM_V5_SENT_RAIL0_ONLY);

    const uint64_t* load_ptr = nullptr;
    if (lane == 0u) {
        load_ptr = &mem.ctl->fault_flag;
    } else if (lane == 1u) {
        load_ptr = &mem.ctl->rail_consumed[0][0];
    } else if (lane == 2u) {
        if (mem.active_rails > 1u) load_ptr = &mem.ctl->rail_consumed[1][0];
    } else if (lane == 3u) {
        if (check_slot) load_ptr = &mem.ctl->slot_send_done[0][gslot];
    } else if (lane == 4u) {
        if (check_slot && check_rail1) load_ptr = &mem.ctl->slot_send_done[1][gslot];
    }

    uint64_t my_idx = 0ull;
    if (lane == 5u) {
        my_idx = static_cast<uint64_t>(
            atomicAdd(reinterpret_cast<unsigned long long*>(&mem.ctl->work_tail), 1ull));
    }

    // Converged single system-acquire load across active lanes 0..4 (overlaps C2C RTT with lane 5 atomicAdd!)
    uint64_t val = 0ull;
    if (load_ptr != nullptr) {
        val = ld_acq_sys_u64(load_ptr);
    }

    const uint64_t reserved_idx =
        static_cast<uint64_t>(__shfl_sync(0xFFFFFFFFu, static_cast<unsigned long long>(my_idx), 5));

    const uint32_t fault0 = __shfl_sync(0xFFFFFFFFu, (lane == 0u && val != 0ull) ? 1u : 0u, 0);
    if (fault0 != 0u) {
        // Terminal fault permanently fail-stops the communicator (teardown skips ring drain when
        // fault_flag != 0); restore valid_ptr to idle_val cleanly at zero happy-path cost.
        if (lane == 0u) st_rel_gpu_u32(valid_ptr, idle_val);
        return false;
    }

    auto lane_credit_ok = [&](uint64_t v) -> bool {
        if (lane == 1u) return static_cast<uint64_t>(reserved_idx - v) < COMM_V5_RING_CAP;
        if (lane == 2u && mem.active_rails > 1u) return static_cast<uint64_t>(reserved_idx - v) < COMM_V5_RING_CAP;
        if (lane == 3u && check_slot) return (v == prev_seq);
        if (lane == 4u && check_slot && check_rail1) return (v == prev_seq);
        return true;
    };

    if (__all_sync(0xFFFFFFFFu, lane_credit_ok(val))) {
        // Full-warp barrier establishes CUDA happens-before from lanes 3..4's ld.acquire.sys
        // to lane 0's subsequent DEC_SLOT_STAGING release (before CTA 0 hits __syncthreads()).
        __syncwarp(0xFFFFFFFFu);
        out_ring_idx = reserved_idx;
        out_seq      = seq;
        return true;
    }

    // Rare slow path (ring full or prior NIC DMA still in flight): poll with ld.volatile,
    // then confirm once with converged ld.acquire.sys across active credit lanes.
    const uint64_t t0 = (mem.timeout_ns != 0ull) ? globaltimer_ns() : 0ull;
    uint32_t spin = 0u;
    for (;;) {
        const bool do_fault_chk = (spin != 0u && (spin & 63u) == 0u);
        const uint64_t* poll_p  = (lane == 0u) ? (do_fault_chk ? load_ptr : nullptr) : load_ptr;
        uint64_t pv = (poll_p != nullptr) ? ld_vol_global_u64(poll_p) : 0ull;

        if (do_fault_chk) {
            uint32_t f = __shfl_sync(0xFFFFFFFFu, (lane == 0u && pv != 0ull) ? 1u : 0u, 0);
            if (f != 0u) {
                if (lane == 0u) f = (ld_acq_sys_u64(&mem.ctl->fault_flag) != 0ull) ? 1u : 0u;
                if (__shfl_sync(0xFFFFFFFFu, f, 0) != 0u) {
                    if (lane == 0u) st_rel_gpu_u32(valid_ptr, idle_val);
                    return false;
                }
            }
        }

        if (__all_sync(0xFFFFFFFFu, lane_credit_ok(pv))) {
            uint64_t acq_v = (lane >= 1u && load_ptr != nullptr) ? ld_acq_sys_u64(load_ptr) : 0ull;
            if (__all_sync(0xFFFFFFFFu, lane_credit_ok(acq_v))) {
                __syncwarp(0xFFFFFFFFu);
                out_ring_idx = reserved_idx;
                out_seq      = seq;
                return true;
            }
        }

        if (++spin >= 256u) {
            uint32_t timed_out = 0u;
            if (lane == 0u && mem.timeout_ns != 0ull && (globaltimer_ns() - t0) > mem.timeout_ns) {
                set_gpu_err(mem, COMM_V5_ERR_GPU_TIMEOUT);
                timed_out = 1u;
            }
            if (__shfl_sync(0xFFFFFFFFu, timed_out, 0) != 0u) return false;
            sleep_adaptive(spin, 64u);
        }
    }
}

// Wait only for prior NIC DMA send retirement on prev_gslot (no ring reservation yet).
__device__ __forceinline__ bool wait_slot_send_credit(
    const CommV5DevMem& mem,
    bool check_slot,
    uint32_t prev_gslot,
    uint64_t prev_slot_seq)
{
    if (!check_slot) return !check_fault_fast(mem);
    if (check_fault_fast(mem)) return false;
    uint64_t t0 = (mem.timeout_ns != 0ull) ? globaltimer_ns() : 0ull;
    uint32_t spin = 0u;
    for (;;) {
        if (spin != 0u && (spin & 63u) == 0u && check_fault_fast(mem)) return false;
        bool slot_ok = true;
        for (uint32_t r = 0u; r < mem.active_rails; r++) {
            uint64_t done = ld_vol_global_u64(&mem.ctl->slot_send_done[r][prev_gslot]);
            if (done != prev_slot_seq) {
                slot_ok = false;
                break;
            }
        }
        if (slot_ok) {
            fence_sys();
            return true;
        }
        if (++spin >= 256u) {
            if (mem.timeout_ns != 0ull && (globaltimer_ns() - t0) > mem.timeout_ns) {
                set_gpu_err(mem, COMM_V5_ERR_GPU_TIMEOUT);
                return false;
            }
            sleep_adaptive(spin, 64u);
        }
    }
}

// Multi-CTA peer arrival wait:
// - Checks existing faults BEFORE inspecting flags (prevents spurious secondary errors).
// - CTA 0 warp 0 polls all (peer, rail) 64-bit (epoch, seq) flags for EXACT match:
//     got_seq == wait_seq && got_epoch == mem.epoch (with torn-write guard on initial epoch).
// - CTA 0 warps 1..7 AND follower CTAs 1..grid-1 warps 1..7 cooperatively issue interruptible
//   exact-byte L2 prefetch at 128B cacheline stride, checking volatile sm_poll_done every 4 lines
//   so prefetch aborts in <50 ns upon peer arrival (ZERO added collective latency!).
// - CTA 0 executes __syncthreads() + fence_sys() BEFORE releasing wait_done_ok/wait_done_seq
//   so follower CTAs get a strict transitive happens-before edge from ALL polling lanes!
// - Separate wait_done_ok avoids stealing bit 63 of wait_seq (full 64-bit wrap safe!).
// - Follower CTAs run their own timeout guard so oversubscription fails cleanly instead of hanging.
__device__ __forceinline__ bool multi_cta_wait_peers(
    const CommV5DevMem& mem,
    uint32_t global_slot,
    uint64_t wait_seq,
    uint64_t expected_layout_tag,
    uint32_t active_rails,
    const uint8_t* prefetch_ptr,
    uint32_t prefetch_bytes,
    uint64_t* out_first_rx_ns = nullptr,
    uint64_t* out_last_rx_ns = nullptr)
{
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    __shared__ uint32_t sm_enter_ok;
    __shared__ uint32_t sm_ok;
    __shared__ uint32_t sm_poll_done;

    // Guard against concurrent competing wait launches on the same global_slot!
    // Separate sm_enter_ok from sm_ok so warp 0 polling can never overwrite the entry flag
    // before late warps read it!
    if (tid == 0u) {
        uint32_t ent = atomic_add_gpu_u32(ptr_cta_enter_cnt(mem, global_slot), 1u);
        if (ent >= gridDim.x) {
            set_gpu_err(mem, COMM_V5_ERR_INVALID_ARG);
            sm_enter_ok = 0u;
        } else {
            sm_enter_ok = 1u;
        }
        sm_ok = 1u;
        sm_poll_done = 0u;
    }
    __syncthreads();
    if (sm_enter_ok == 0u) return false;

    if (blockIdx.x == 0u) {
        // Interruptible cooperative L2 prefetch (slice 0) on warps 1..7
        if (warp > 0u && prefetch_ptr != nullptr && prefetch_bytes > 0u) {
            const uint64_t limit     = static_cast<uint64_t>(prefetch_bytes);
            const uint64_t n_lines   = (limit + 127ull) >> 7u;
            const uint64_t lines_cta = (n_lines + uint64_t(gridDim.x) - 1ull) / uint64_t(gridDim.x);
            const uint64_t c1_raw    = lines_cta * 128ull;
            const uint64_t c1        = (c1_raw < limit) ? c1_raw : limit;
            const uint64_t p_tid     = static_cast<uint64_t>(tid - 32u);
            const uint64_t stride    = static_cast<uint64_t>(blockDim.x - 32u) * 128ull;
            uint32_t burst = 0u;
            for (uint64_t off = p_tid * 128ull; off < c1; off += stride) {
                if ((burst & 3u) == 0u && (*reinterpret_cast<volatile uint32_t*>(&sm_poll_done) != 0u)) break;
                l2_prefetch_128b(prefetch_ptr + off);
                burst++;
            }
        }

        if (warp == 0u) {
            const uint32_t lane        = tid & 31u;
            const uint32_t total_flags = mem.ranks * active_rails;
            const bool init_fault      = (__shfl_sync(0xFFFFFFFFu, (lane == 0u) ? (check_fault_fast(mem) ? 1u : 0u) : 0u, 0) != 0u);
            uint32_t lane_ok           = init_fault ? 0u : 1u;
            uint64_t lane_rx_ns        = 0ull;

            if (!init_fault && lane < total_flags) {
                const uint32_t peer = lane / active_rails;
                const uint32_t rail = lane % active_rails;
                if (peer != mem.rank) {
                    const CommV5Flag* fptr =
                        mem.flags + (uint64_t(global_slot) * COMM_V5_MAX_RANKS + peer) * COMM_V5_RAILS + rail;
                    const uint64_t t0 = (mem.timeout_ns != 0ull) ? globaltimer_ns() : 0ull;
                    uint32_t spin = 0u;
                    for (;;) {
                        if (spin != 0u && (spin & 63u) == 0u && check_fault_fast(mem)) {
                            lane_ok = 0u;
                            break;
                        }
                        uint64_t got_seq = ld_vol_global_u64(&fptr->seq);
                        if (got_seq == wait_seq) {
                            // Issue ONE system-scope acquire once seq matches to order payload + header!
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
                    if (__builtin_expect(mem.trace_enabled != 0u && lane_ok != 0u, 0)) {
                        lane_rx_ns = globaltimer_ns();
                    }
                }
            }
            const uint32_t all_ok = __all_sync(0xFFFFFFFFu, lane_ok != 0u);
            if (__builtin_expect(mem.trace_enabled != 0u && out_first_rx_ns != nullptr && out_last_rx_ns != nullptr, 0)) {
                uint64_t t_min = (lane_rx_ns != 0ull) ? lane_rx_ns : UINT64_MAX;
                uint64_t t_max = lane_rx_ns;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    uint64_t o_min = __shfl_xor_sync(0xFFFFFFFFu, t_min, off);
                    uint64_t o_max = __shfl_xor_sync(0xFFFFFFFFu, t_max, off);
                    if (o_min < t_min) t_min = o_min;
                    if (o_max > t_max) t_max = o_max;
                }
                if (lane == 0u) {
                    *out_first_rx_ns = (t_min == UINT64_MAX) ? 0ull : t_min;
                    *out_last_rx_ns  = t_max;
                }
            }
            if (lane == 0u) {
                sm_ok = (all_ok && !check_fault_fast(mem)) ? 1u : 0u;
                *reinterpret_cast<volatile uint32_t*>(&sm_poll_done) = 1u;
            }
        }

        // CTA-wide barrier orders ALL polling lanes' ld.acquire.sys BEFORE CTA 0 releases followers!
        __syncthreads();
        if (tid == 0u && gridDim.x > 1u) {
            fence_sys();
            *ptr_wait_done_ok(mem, global_slot) = sm_ok;
            st_rel_gpu_u64(ptr_wait_done_seq(mem, global_slot), wait_seq);
        }
        return sm_ok != 0u;
    } else {
        // Follower CTAs 1..grid-1: tid 0 polls wait_done_seq while warps 1..7 prefetch disjoint L2 slice!
        if (warp > 0u && prefetch_ptr != nullptr && prefetch_bytes > 0u) {
            const uint64_t limit     = static_cast<uint64_t>(prefetch_bytes);
            const uint64_t n_lines   = (limit + 127ull) >> 7u;
            const uint64_t lines_cta = (n_lines + uint64_t(gridDim.x) - 1ull) / uint64_t(gridDim.x);
            const uint64_t c0        = uint64_t(blockIdx.x) * lines_cta * 128ull;
            const uint64_t c1_raw    = c0 + lines_cta * 128ull;
            const uint64_t c1        = (c1_raw < limit) ? c1_raw : limit;
            const uint64_t p_tid     = static_cast<uint64_t>(tid - 32u);
            const uint64_t stride    = static_cast<uint64_t>(blockDim.x - 32u) * 128ull;
            uint32_t burst = 0u;
            for (uint64_t off = c0 + p_tid * 128ull; off < c1; off += stride) {
                if ((burst & 3u) == 0u && (*reinterpret_cast<volatile uint32_t*>(&sm_poll_done) != 0u)) break;
                l2_prefetch_128b(prefetch_ptr + off);
                burst++;
            }
        }
        if (tid == 0u) {
            uint32_t ok = check_fault_fast(mem) ? 0u : 1u;
            if (ok != 0u) {
                const uint64_t t0 = (mem.timeout_ns != 0ull) ? globaltimer_ns() : 0ull;
                uint32_t spin = 0u;
                uint64_t* wseq_p = ptr_wait_done_seq(mem, global_slot);
                const bool use_gpu = (mem.gpu_ctl != nullptr);
                for (;;) {
                    if (spin != 0u && (spin & 255u) == 0u && check_fault_fast(mem)) {
                        ok = 0u;
                        break;
                    }
                    uint64_t v = use_gpu ? ld_acq_gpu_u64(wseq_p) : ld_vol_global_u64(wseq_p);
                    if (v == wait_seq) {
                        if (!use_gpu) {
                            v = ld_acq_sys_u64(wseq_p);
                            if (v != wait_seq) continue;
                        }
                        ok = (*ptr_wait_done_ok(mem, global_slot) != 0u && ld_vol_global_u64(&mem.ctl->fault_flag) == 0ull) ? 1u : 0u;
                        break;
                    }
                    if (++spin >= (use_gpu ? 64u : 256u)) {
                        if (mem.timeout_ns != 0ull && (globaltimer_ns() - t0) > mem.timeout_ns) {
                            set_gpu_err(mem, COMM_V5_ERR_GPU_TIMEOUT);
                            ok = 0u;
                            break;
                        }
                        sleep_adaptive(spin, 64u);
                    }
                }
            }
            sm_ok = ok;
            *reinterpret_cast<volatile uint32_t*>(&sm_poll_done) = 1u;
        }
        __syncthreads();
        return sm_ok != 0u;
    }
}

// Alignment-safe bulk copy helper (vectorized uint4 when 16B aligned, byte fallback otherwise)
__device__ __forceinline__ void copy_bytes_cta(uint8_t* dst, const uint8_t* src, uint32_t bytes, uint32_t tid) {
    const bool aligned16 = (((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src)) & 15u) == 0u);
    if (aligned16) {
        const uint32_t n_v4 = bytes >> 4u;
        for (uint32_t i = tid; i < n_v4; i += 256u) {
            reinterpret_cast<uint4*>(dst)[i] = reinterpret_cast<const uint4*>(src)[i];
        }
        for (uint32_t b = n_v4 * 16u + tid; b < bytes; b += 256u) {
            dst[b] = src[b];
        }
    } else {
        for (uint32_t b = tid; b < bytes; b += 256u) {
            dst[b] = src[b];
        }
    }
}

__device__ __forceinline__ void copy_bytes_grid(
    uint8_t* dst, const uint8_t* src, uint32_t bytes, uint32_t gid, uint32_t stride) {
    const bool aligned16 = (((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src)) & 15u) == 0u);
    if (aligned16) {
        const uint32_t n_v4 = bytes >> 4u;
        for (uint32_t i = gid; i < n_v4; i += stride) {
            reinterpret_cast<uint4*>(dst)[i] = reinterpret_cast<const uint4*>(src)[i];
        }
        for (uint32_t b = n_v4 * 16u + gid; b < bytes; b += stride) {
            dst[b] = src[b];
        }
    } else {
        for (uint32_t b = gid; b < bytes; b += stride) {
            dst[b] = src[b];
        }
    }
}

// ============================================================================
// Shared DownRouter / ColumnSlice Validators & Bitonic Warp-Shuffle Top-K Merge
// ============================================================================
__host__ __device__ __forceinline__ bool dr_validate_desc(
    const CommV5DownRouterDesc& desc, uint32_t ranks, uint32_t max_bytes, uint32_t& out_top_k)
{
    out_top_k = (desc.top_k == 0u) ? COMM_V5_ROUTER_TOP_K : desc.top_k;
    if (out_top_k > COMM_V5_ROUTER_TOP_K || ranks < 2u || ranks > COMM_V5_MAX_RANKS) return false;
    if (desc.total_down_cols > (max_bytes / 2u)) return false;
    uint64_t sum_cols = 0ull;
    for (uint32_t r = 0u; r < ranks; r++) {
        if (desc.down_cols[r] > (max_bytes / 2u)) return false;
        uint64_t end_r = uint64_t(desc.down_offs[r]) + uint64_t(desc.down_cols[r]);
        if (end_r > uint64_t(desc.total_down_cols)) return false;
        sum_cols += uint64_t(desc.down_cols[r]);
        for (uint32_t q = 0u; q < r; q++) {
            if (desc.down_cols[r] == 0u || desc.down_cols[q] == 0u) continue;
            uint64_t a0 = desc.down_offs[r], a1 = end_r;
            uint64_t b0 = desc.down_offs[q], b1 = uint64_t(desc.down_offs[q]) + uint64_t(desc.down_cols[q]);
            if (a0 < b1 && b0 < a1) return false;
        }
    }
    return sum_cols == uint64_t(desc.total_down_cols);
}

__host__ __device__ __forceinline__ bool col_validate_desc(
    const CommV5ColSliceDesc& desc, uint32_t ranks)
{
    if (ranks < 2u || ranks > COMM_V5_MAX_RANKS || desc.total_cols == 0u) return false;
    uint64_t sum_cols = 0ull;
    for (uint32_t r = 0u; r < ranks; r++) {
        if (desc.col_cnts[r] == 0u) return false;
        uint64_t end_r = uint64_t(desc.col_offs[r]) + uint64_t(desc.col_cnts[r]);
        if (end_r > uint64_t(desc.total_cols)) return false;
        sum_cols += uint64_t(desc.col_cnts[r]);
        for (uint32_t q = 0u; q < r; q++) {
            uint64_t a0 = desc.col_offs[r], a1 = end_r;
            uint64_t b0 = desc.col_offs[q], b1 = uint64_t(desc.col_offs[q]) + uint64_t(desc.col_cnts[q]);
            if (a0 < b1 && b0 < a1) return false;
        }
    }
    return sum_cols == uint64_t(desc.total_cols);
}

struct SortCandV5 {
    float    biased;
    float    sig;
    uint32_t id;
    uint32_t ci;
    uint32_t valid;
};

__device__ __forceinline__ bool sc_cand_valid(const CommV5RouterCand& c) {
    return (c.id != 0xFFFFFFFFu) && !isnan(c.biased) && !(isinf(c.biased) && c.biased < 0.0f);
}

__device__ __forceinline__ bool sc_better(const SortCandV5& a, const SortCandV5& b) {
    if (a.valid != b.valid) return a.valid > b.valid;
    if (a.valid == 0u) return a.ci < b.ci;
    if (a.biased != b.biased) return a.biased > b.biased;
    if (a.id != b.id) return a.id < b.id;
    return a.ci < b.ci;
}

__device__ __forceinline__ SortCandV5 shfl_cand_xor(const SortCandV5& c, int mask) {
    SortCandV5 r;
    r.biased = __shfl_xor_sync(0xFFFFFFFFu, c.biased, mask);
    r.sig    = __shfl_xor_sync(0xFFFFFFFFu, c.sig, mask);
    r.id     = __shfl_xor_sync(0xFFFFFFFFu, c.id, mask);
    r.ci     = __shfl_xor_sync(0xFFFFFFFFu, c.ci, mask);
    r.valid  = __shfl_xor_sync(0xFFFFFFFFu, c.valid, mask);
    return r;
}

// Fast 3-warp bitonic register sort + 1-warp 64-elem bitonic merge -> 100% deterministic Top-K (exact KL=0.0!)
// Caller MUST provide a 256-thread CTA, `sm_cands[96]`, and `sm_top[48]` shared storage (aligned).
__device__ __forceinline__ void block_bitonic_merge_topk(
    const CommV5RouterCand* sm_cands,
    SortCandV5* sm_top,
    uint32_t total_cands,
    uint32_t top_k,
    float route_scale,
    uint32_t row,
    float* out_biased_opt,
    float* out_sig_opt,
    float* out_gates_opt,
    uint32_t* out_ids,
    uint32_t tid)
{
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;

    // 1. When total_cands <= 32 (e.g. 6 ranks with top_k=1..5), only warp 0 is active so warps 1..2
    //    never overwrite sm_top[0..15] with sentinels; for >32 cands warps 0..2 write disjoint slices.
    const uint32_t active_warps = (total_cands <= 32u) ? 1u : 3u;
    if (warp < active_warps) {
        const uint32_t ci = warp * 32u + lane;
        SortCandV5 cur{};
        if (ci < total_cands) {
            CommV5RouterCand rc = sm_cands[ci];
            if (sc_cand_valid(rc)) {
                cur = {rc.biased, rc.sig, rc.id, ci, 1u};
            } else {
                cur = {-INFINITY, 0.0f, 0xFFFFFFFFu, ci, 0u};
            }
        } else {
            cur = {-INFINITY, 0.0f, 0xFFFFFFFFu, ci, 0u};
        }

#pragma unroll
        for (uint32_t k = 2u; k <= 32u; k <<= 1u) {
#pragma unroll
            for (uint32_t j = k >> 1u; j > 0u; j >>= 1u) {
                SortCandV5 o = shfl_cand_xor(cur, int(j));
                bool low = (lane < (lane ^ j));
                bool up  = ((lane & k) == 0u);
                if ((up == low) ? sc_better(o, cur) : sc_better(cur, o)) cur = o;
            }
        }

        if (lane < COMM_V5_ROUTER_TOP_K) {
            SortCandV5 out = (lane < top_k) ? cur : SortCandV5{-INFINITY, 0.0f, 0xFFFFFFFFu, 192u + ci, 0u};
            if (total_cands <= 32u) {
                if (warp == 0u) sm_top[lane] = out;
            } else {
                sm_top[warp * COMM_V5_ROUTER_TOP_K + lane] = out;
            }
        }
    }
    __syncthreads();

    // 2. If total_cands > 32, warp 0 bitonic-sorts the 3 * top_k (<= 48) survivors in registers (0 inner barriers!)
    if (warp == 0u) {
        SortCandV5 a{};
        if (total_cands <= 32u) {
            if (lane < top_k) a = sm_top[lane];
            else a = {-INFINITY, 0.0f, 0xFFFFFFFFu, 96u + lane, 0u};
        } else {
            const uint32_t n_surv = 3u * COMM_V5_ROUTER_TOP_K;  // 48 (padded cleanly by warp 0..2 top_16 slots)
            a = sm_top[lane];
            SortCandV5 b = (lane + 32u < n_surv)
                ? sm_top[lane + 32u]
                : SortCandV5{-INFINITY, 0.0f, 0xFFFFFFFFu, 128u + lane, 0u};

#pragma unroll
            for (uint32_t k = 2u; k <= 64u; k <<= 1u) {
#pragma unroll
                for (uint32_t j = k >> 1u; j > 0u; j >>= 1u) {
                    if (j == 32u) {
                        if (sc_better(b, a)) { SortCandV5 t = a; a = b; b = t; }
                    } else {
                        SortCandV5 oa = shfl_cand_xor(a, int(j));
                        SortCandV5 ob = shfl_cand_xor(b, int(j));
                        bool low  = (lane < (lane ^ j));
                        bool up_a = ((lane & k) == 0u);
                        bool up_b = (((lane + 32u) & k) == 0u);
                        if ((up_a == low) ? sc_better(oa, a) : sc_better(a, oa)) a = oa;
                        if ((up_b == low) ? sc_better(ob, b) : sc_better(b, ob)) b = ob;
                    }
                }
            }
        }

        // Exact sequential 0..top_k-1 FP32 sum to preserve exact bitwise IEEE parity!
        float my_sig = (lane < top_k && a.valid != 0u) ? a.sig : 0.0f;
        float sig_sum = 0.0f;
        for (uint32_t k = 0u; k < top_k; k++) {
            sig_sum += __shfl_sync(0xFFFFFFFFu, my_sig, int(k));
        }

        if (lane < top_k) {
            const uint64_t oidx = uint64_t(row) * top_k + lane;
            const bool v = (a.valid != 0u);
            out_ids[oidx] = v ? a.id : 0xFFFFFFFFu;
            if (out_biased_opt) out_biased_opt[oidx] = v ? a.biased : -INFINITY;
            if (out_sig_opt)    out_sig_opt[oidx]    = v ? a.sig : 0.0f;
            if (out_gates_opt)  out_gates_opt[oidx]  = (v && sig_sum > 0.0f) ? ((a.sig / sig_sum) * route_scale) : 0.0f;
        }
    }
}

// IEEE-754 order-preserving float -> uint32_t key (canonicalizes -0.0f to +0.0f so -0.0f == +0.0f
// tie-breaks on id/ci identically to sc_better). Valid non-NaN, non-(-Inf) floats map into
// [0x00800000u .. 0xFF800000u], strictly > 0.
__device__ __forceinline__ uint32_t float_to_sortable_u32(float f) {
    uint32_t u = __float_as_uint(f);
    if (u == 0x80000000u) u = 0u;
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

// Total-order uint64_t key matching sc_better(a, b) with 0-ULP exactness (id < 2^24, ci < 256):
//   bits 63..32: float_to_sortable_u32(biased) (>= 0x00800000u for valid; 0 for invalid)
//   bits 31..8 : 0xFFFFFFu - (id & 0xFFFFFFu)  (smaller id wins tie)
//   bits  7..0 : 0xFFu - (ci & 0xFFu)          (smaller ci wins tie; recovers ci via 0xFFu - (key & 0xFFu))
__device__ __forceinline__ uint64_t pack_cand_key_u64(const CommV5RouterCand& rc, uint32_t ci) {
    if (!sc_cand_valid(rc)) return 0ull;
    const uint64_t hi     = uint64_t(float_to_sortable_u32(rc.biased)) << 32u;
    const uint64_t id_inv = uint64_t(0xFFFFFFu - (rc.id & 0xFFFFFFu)) << 8u;
    const uint64_t ci_inv = uint64_t(0xFFu - (ci & 0xFFu));
    return hi | id_inv | ci_inv;
}

__device__ __forceinline__ uint64_t shfl_xor_u64(uint64_t v, int mask) {
    return static_cast<uint64_t>(
        __shfl_xor_sync(0xFFFFFFFFu, static_cast<unsigned long long>(v), mask));
}

// Fast packed-u64 3-warp bitonic sort + 2x16 sorted bitonic merges (KIMI_COMM_V5_DR_FAST=1):
//   - 2 shfls/stage vs 5, 1 ISETP.GT.U64 vs 4-branch sc_better, 10 Phase-2 merge stages vs 21 (64-elem).
//   - Caller MUST provide 256-thread CTA, `sm_cands[96]`, and `sm_top_key[48]` shared storage.
//   - 100% bit-exact equivalent to block_bitonic_merge_topk / sc_better.
__device__ __forceinline__ void block_bitonic_merge_topk_fast(
    const CommV5RouterCand* sm_cands,
    uint64_t* sm_top_key,
    uint32_t total_cands,
    uint32_t top_k,
    float route_scale,
    uint32_t row,
    float* out_biased_opt,
    float* out_sig_opt,
    float* out_gates_opt,
    uint32_t* out_ids,
    uint32_t tid)
{
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    __shared__ uint32_t sm_wide_id[3];

    // 1. Phase 1: 1 warp (total_cands <= 32) or 3 warps (<= 96) sort 32-elem slices DESCENDING.
    const uint32_t active_warps = (total_cands <= 32u) ? 1u : 3u;
    uint64_t cur = 0ull;
    if (warp < active_warps) {
        const uint32_t ci = warp * 32u + lane;
        bool lane_wide = false;
        if (ci < total_cands) {
            const CommV5RouterCand rc = sm_cands[ci];
            if (sc_cand_valid(rc)) {
                lane_wide = ((rc.id >> 24u) != 0u);
                cur = pack_cand_key_u64(rc, ci);
            }
        }
        const uint32_t warp_wide = __any_sync(0xFFFFFFFFu, lane_wide) ? 1u : 0u;
        if (lane == 0u) {
            sm_wide_id[warp] = warp_wide;
        }

#pragma unroll
        for (uint32_t k = 2u; k <= 32u; k <<= 1u) {
#pragma unroll
            for (uint32_t j = k >> 1u; j > 0u; j >>= 1u) {
                uint64_t o = shfl_xor_u64(cur, int(j));
                bool low = (lane < (lane ^ j));
                bool up  = ((lane & k) == 0u);
                if ((up == low) ? (o > cur) : (cur > o)) cur = o;
            }
        }

        if (total_cands > 32u && lane < COMM_V5_ROUTER_TOP_K) {
            sm_top_key[warp * COMM_V5_ROUTER_TOP_K + lane] = (lane < top_k) ? cur : 0ull;
        }
    }
    __syncthreads();

    // 2. Phase 2: Warp 0 merges the three already-sorted 16-elem descending slices using two
    //    5-stage 32-elem bitonic merges (20 shfls vs 200+ in full 64-elem bitonic sort!).
    if (warp == 0u) {
        const uint32_t has_wide = sm_wide_id[0] |
            ((total_cands > 32u) ? (sm_wide_id[1] | sm_wide_id[2]) : 0u);

        bool valid      = false;
        uint32_t win_ci = 0u;

        if (__builtin_expect(has_wide == 0u, 1)) {
            if (total_cands > 32u) {
                // Merge 1: slice 0 (desc in lanes 0..15) + slice 1 reversed (asc in lanes 16..31)
                cur = (lane < 16u) ? sm_top_key[lane] : sm_top_key[47u - lane];
#pragma unroll
                for (uint32_t j = 16u; j > 0u; j >>= 1u) {
                    uint64_t o = shfl_xor_u64(cur, int(j));
                    bool low = (lane < (lane ^ j));
                    if (low ? (o > cur) : (cur > o)) cur = o;
                }
                // Merge 2: top-16(slice 0 U slice 1) (desc in lanes 0..15) + slice 2 reversed (asc in lanes 16..31)
                if (lane >= 16u) {
                    cur = sm_top_key[63u - lane];
                }
#pragma unroll
                for (uint32_t j = 16u; j > 0u; j >>= 1u) {
                    uint64_t o = shfl_xor_u64(cur, int(j));
                    bool low = (lane < (lane ^ j));
                    if (low ? (o > cur) : (cur > o)) cur = o;
                }
            }
            valid = (lane < top_k) && (cur != 0ull);
            if (valid) {
                win_ci = 0xFFu - static_cast<uint32_t>(cur & 0xFFull);
            }
        } else {
            // Exact full 32-bit id fallback when any valid candidate has id >= 2^24 (0 extra barriers!).
            uint32_t my_used = 0u;
            for (uint32_t k = 0u; k < top_k; k++) {
                int      best_ci = -1;
                float    best_b  = 0.0f;
                uint32_t best_id = 0xFFFFFFFFu;
                for (uint32_t b = 0u; b < 3u; b++) {
                    const uint32_t ci = lane + b * 32u;
                    if (ci >= total_cands || ((my_used & (1u << b)) != 0u)) continue;
                    const CommV5RouterCand rc = sm_cands[ci];
                    if (!sc_cand_valid(rc)) continue;
                    if (best_ci < 0 || rc.biased > best_b ||
                        (rc.biased == best_b && rc.id < best_id)) {
                        best_ci = int(ci);
                        best_b  = rc.biased;
                        best_id = rc.id;
                    }
                }
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    int      oci = __shfl_xor_sync(0xFFFFFFFFu, best_ci, off);
                    float    ob  = __shfl_xor_sync(0xFFFFFFFFu, best_b,  off);
                    uint32_t oid = __shfl_xor_sync(0xFFFFFFFFu, best_id, off);
                    if (oci >= 0 && (best_ci < 0 || ob > best_b ||
                                     (ob == best_b && (oid < best_id || (oid == best_id && oci < best_ci))))) {
                        best_ci = oci;
                        best_b  = ob;
                        best_id = oid;
                    }
                }
                if (best_ci >= 0 && (static_cast<uint32_t>(best_ci) & 31u) == lane) {
                    my_used |= (1u << (static_cast<uint32_t>(best_ci) >> 5u));
                }
                if (lane == k && best_ci >= 0) {
                    valid  = true;
                    win_ci = static_cast<uint32_t>(best_ci);
                }
            }
        }

        CommV5RouterCand win{-INFINITY, 0.0f, 0xFFFFFFFFu};
        if (valid) {
            win = sm_cands[win_ci];
        }

        // Exact sequential 0..top_k-1 FP32 sum to preserve exact bitwise IEEE parity!
        float my_sig = valid ? win.sig : 0.0f;
        float sig_sum = 0.0f;
        for (uint32_t k = 0u; k < top_k; k++) {
            sig_sum += __shfl_sync(0xFFFFFFFFu, my_sig, int(k));
        }

        if (lane < top_k) {
            const uint64_t oidx = uint64_t(row) * top_k + lane;
            out_ids[oidx] = valid ? win.id : 0xFFFFFFFFu;
            if (out_biased_opt) out_biased_opt[oidx] = valid ? win.biased : -INFINITY;
            if (out_sig_opt)    out_sig_opt[oidx]    = valid ? win.sig : 0.0f;
            if (out_gates_opt)  out_gates_opt[oidx]  = (valid && sig_sum > 0.0f) ? ((win.sig / sig_sum) * route_scale) : 0.0f;
        }
    }
}

}  // namespace kimi_comm_v5
