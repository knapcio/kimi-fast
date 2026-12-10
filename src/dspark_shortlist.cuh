#pragma once
#include "kimi_dspark_shortlist.h"
#include "kimi_fast.h"
#include "../comm_v5/comm_ptx_v5.cuh"
#include <cstddef>

namespace kimi::shortlist {

// One rank's 2064-byte wire row. The LSE is followed by 12 bytes of padding.
struct alignas(16) Row {
    uint32_t ids[kCount];
    float vals[kCount];
    float lse;
};
static_assert(sizeof(Row) == 2064 && offsetof(Row, vals) == 1024 && offsetof(Row, lse) == 2048);
static_assert(KIMI_VOCAB <= kIdMask, "valid shortlist ids fit the winner's 20-bit field");

struct RankRows {
    const CommV5DevMem& mem;
    uint32_t slot;
    uint64_t seq;
    uint32_t row;

    __device__ __forceinline__ const Row* operator()(uint32_t rk) const {
        const uint64_t bank = kimi_comm_v5::decode_gslot(slot, seq);
        const uint8_t* base = rk == mem.rank ? kimi_comm_v5::decode_send_ptr(mem, slot, seq)
            : mem.decode_recv + (bank * COMM_V5_MAX_RANKS + rk) * COMM_V5_DECODE_SLOT_BYTES;
        return reinterpret_cast<const Row*>(base) + row;
    }
};

template <unsigned MaxRanks, class Rows>
__device__ __forceinline__ float global_lse(Rows rows, unsigned ranks) {
    float max_l = -1e30f;
    float lses[MaxRanks];
    for (uint32_t rk = 0; rk < ranks; rk++) {
        lses[rk] = rows(rk)->lse;
        if (lses[rk] > max_l) max_l = lses[rk];
    }
    float s = 0.0f;
    for (uint32_t rk = 0; rk < ranks; rk++) s += expf(lses[rk] - max_l);
    return max_l + logf(s);
}

template <unsigned MaxRanks, class Rows>
__device__ __forceinline__ Entry winner_search(Rows rows, unsigned ranks) {
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ float    sm_wv[8];
    __shared__ uint32_t sm_wi[8];
    __shared__ uint32_t sm_win_slot;
    __shared__ uint32_t sm_out_ids[256];
    __shared__ float    sm_out_vals[256];

    uint32_t my_id[MaxRanks];
    float    my_val[MaxRanks];
    for (uint32_t rk = 0u; rk < MaxRanks; rk++) {
        if (rk < ranks) {
            const auto* row = reinterpret_cast<const uint8_t*>(rows(rk));
            my_id[rk]  = reinterpret_cast<const uint32_t*>(row)[tid];
            my_val[rk] = reinterpret_cast<const float*>(row + 1024u)[tid];
        } else {
            my_id[rk]  = 0xFFFFFFFFu;
            my_val[rk] = -1e38f;
        }
    }

    for (uint32_t k = 0u; k < kCount; k++) {
        float bv = my_val[0];
        uint32_t bi = my_id[0];
        uint32_t bslot = tid;
        for (uint32_t rk = 1u; rk < MaxRanks; rk++) {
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
            if (rk < MaxRanks) my_val[rk] = -1e38f;
        }
        __syncthreads();
    }
    return {sm_out_ids[tid], sm_out_vals[tid]};
}

#if KIMI_DSPARK_SHORTLIST_MERGE
template <class Rows>
__device__ __forceinline__ Entry merge_sorted(Rows rows, uint32_t ranks) {
    __shared__ Entry left[kCount], right[kCount];
    __shared__ uint32_t min_id;
    const unsigned tid = threadIdx.x;
    const Row* first = rows(0);
    Entry best{first->ids[tid], first->vals[tid]};
    uint32_t lane_min = best.id;
    for (uint32_t rk = 1; rk < ranks; ++rk) {
        const Row* next = rows(rk);
        Entry b{next->ids[tid], next->vals[tid]};
        lane_min = min(lane_min, b.id);
        left[tid] = best;
        right[tid] = b;
        __syncthreads();
        best = merge_at(left, right, tid);
        __syncthreads();  // all reads finish before the next rank overwrites the lists
    }
    if (tid == 0) min_id = 0xffffffffu;
    if (__syncthreads_or(best.score == kSpent)) {
        atomicMin(&min_id, lane_min);
        __syncthreads();
        return finish(best, min_id);
    }
    return best;
}
#endif
}  // namespace kimi::shortlist
