// kimi_postwht_pack.cuh — Fused MoE Down finalize + row-owner ReduceScatter staging pack (sm_121a).
//
// Reads the Q14.17 Down accumulator slice [rows, col_off .. col_off + slice_cols) and writes the finalized
// FP32 values straight into the comm_v5 row/column-sliced scatter staging layout:
//
//     dst + owner * peer_stride + (local_row * slice_cols + c) * 4
//
// where owner / local_row follow the balanced row-owner split (first rows % ranks owners take one extra row).
// That is byte-for-byte the layout kimi_comm_v5_prefill_row_col_scatter_send_f32 produces from the FP32
// output of the in-place finalizer, so the receiver's exact rank 0..ranks-1 fold is unchanged.
//
// One warp owns one (row, 128-column block) unit; ILP units are loaded before any is finalized so each warp
// keeps ILP x 512 B of reads in flight. With `discard` the consumed accumulator lines are dropped from L2
// without writeback: the caller guarantees the accumulator is dead until its next full overwrite.
#pragma once

#include "kimi_ptx.cuh"

namespace kimi {

struct PostWhtPackArgs {
    const int32_t*  accum;        // [rows, total_cols] Q14.17 (int32 view of the FP32 Down accumulator)
    uint8_t*        dst;          // owner-0 staging base
    uint64_t        peer_stride;  // bytes between consecutive owners' staging
    const uint32_t* sign_mask;    // MoeV7SignMeta::sign_out_mask, or nullptr for the baseline fallback
    uint32_t        rows;
    uint32_t        total_cols;   // multiple of 128
    uint32_t        col_off;      // multiple of 128
    uint32_t        slice_cols;   // multiple of 128
    uint32_t        ranks;        // >= 1
    uint32_t        discard;      // 1: drop consumed accumulator lines from L2 (accum 128 B aligned)
    uint32_t        split_rows;   // 0: flat [0..rows); >0: split-half [0..split_rows) + [split_rows..rows)
};

__device__ __forceinline__ void postwht_owner_of_row(uint32_t row, uint32_t rows, uint32_t ranks,
                                                     uint32_t& owner, uint32_t& local_row) {
    const uint32_t base = rows / ranks;
    const uint32_t rem  = rows - base * ranks;
    const uint32_t big  = rem * (base + 1u);  // rows held by the first `rem` owners
    if (row < big) {
        owner     = row / (base + 1u);
        local_row = row - owner * (base + 1u);
    } else {
        owner     = rem + (row - big) / base;  // base > 0 here because row < rows
        local_row = row - big - (owner - rem) * base;
    }
}

__device__ __forceinline__ uint32_t postwht_owner_count(uint32_t owner, uint32_t rows, uint32_t ranks) {
    const uint32_t base = rows / ranks;
    const uint32_t rem  = rows - base * ranks;
    return base + ((owner < rem) ? 1u : 0u);
}

__device__ __forceinline__ void postwht_owner_of_row_split(uint32_t row, uint32_t rows, uint32_t split_rows,
                                                           uint32_t ranks, uint32_t& owner, uint32_t& local_row) {
    if (split_rows == 0u || split_rows >= rows) {
        postwht_owner_of_row(row, rows, ranks, owner, local_row);
    } else if (row < split_rows) {
        postwht_owner_of_row(row, split_rows, ranks, owner, local_row);
    } else {
        uint32_t lr_b = 0u;
        postwht_owner_of_row(row - split_rows, rows - split_rows, ranks, owner, lr_b);
        local_row = postwht_owner_count(owner, split_rows, ranks) + lr_b;
    }
}

__device__ __forceinline__ int ast_dzip_part(uint32_t p, uint32_t lane) {
    const int lo = int((p & 65535u) ^ 32768u) - 32768;
    const int hi = int(((p - uint32_t(lo)) >> 16u) ^ 32768u) - 32768;
    return (lane & 2u) ? hi : lo;
}

template <uint32_t ILP>
__device__ __forceinline__ void postwht_pack_rows(
    const PostWhtPackArgs& a, uint32_t gwarp, uint32_t nwarps
    , const uint32_t* zip_sums = nullptr
) {
    const uint32_t lane  = threadIdx.x & 31u;
    const uint32_t obs   = a.slice_cols >> 7u;
    const uint32_t units = a.rows * obs;
    const uint32_t ob_lo = a.col_off >> 7u;
    for (uint32_t u0 = gwarp * ILP; u0 < units; u0 += nwarps * ILP) {
        int4 q[ILP];
        uint4 pairs[ILP];
#pragma unroll
        for (uint32_t k = 0u; k < ILP; k++) {
            const uint32_t u = u0 + k;
            q[k] = make_int4(0, 0, 0, 0);
            if (u < units) {
                const uint32_t row = u / obs;
                const uint32_t obr = u - row * obs;
                const int32_t* src = a.accum + uint64_t(row) * a.total_cols + a.col_off + (obr << 7u);
                q[k] = reinterpret_cast<const int4*>(src)[lane];
                if (zip_sums) {
                    const uint32_t vec = (lane >> 2u) * 2u + (lane & 1u);
                    pairs[k] = reinterpret_cast<const uint4*>(zip_sums + u * 64u)[vec];
                }
            }
        }
#pragma unroll
        for (uint32_t k = 0u; k < ILP; k++) {
            const uint32_t u = u0 + k;  // warp-uniform, so finalize_down_q14 sees a converged warp
            if (u < units) {
                const uint32_t row = u / obs;
                const uint32_t obr = u - row * obs;
                uint32_t owner = 0u, lr = 0u;
                postwht_owner_of_row_split(row, a.rows, a.split_rows, a.ranks, owner, lr);
                float4* dst = reinterpret_cast<float4*>(
                    a.dst + uint64_t(owner) * a.peer_stride +
                    (uint64_t(lr) * a.slice_cols + (obr << 7u)) * 4ull);
                if (zip_sums) {
                    q[k].x += ast_dzip_part(pairs[k].x, lane);
                    q[k].y += ast_dzip_part(pairs[k].y, lane);
                    q[k].z += ast_dzip_part(pairs[k].z, lane);
                    q[k].w += ast_dzip_part(pairs[k].w, lane);
                }
                dst[lane] = finalize_down_q14(q[k], a.sign_mask, ob_lo + obr);
            }
        }
        if (a.discard != 0u) {
            __syncwarp();  // every lane's loads of these lines are consumed before any line is dropped
#pragma unroll
            for (uint32_t k = 0u; k < ILP; k++) {
                const uint32_t u = u0 + k;
                if (u < units && lane < 4u) {
                    const uint32_t row = u / obs;
                    const uint32_t obr = u - row * obs;
                    discard_l2_line(a.accum + uint64_t(row) * a.total_cols + a.col_off + (obr << 7u) + lane * 32u);
                }
            }
        }
    }
}

}  // namespace kimi
