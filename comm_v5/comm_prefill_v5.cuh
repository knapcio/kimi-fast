// comm_prefill_v5.cuh - Lossless prefill wire-cut collectives for comm_v5
//   1. Up-only A2A wait with a row-local FP32 shared residual (shared FFN reduced on the row owner).
//   2. DSA query-owner Top-K merge: (score, pos) scatter to row owners, then position-only gather.
//   3. Row-owner router merge for the replicated router (local kernel feeding the down/router gather).
//   4. Fused MoE Down finalize + row/column-sliced scatter send (no FP32 intermediate store and re-read).
// All preserve the exact rank 0..ranks-1 FP32 fold / merge order of the baseline collectives.
#ifndef KIMI_COMM_PREFILL_V5_CUH
#define KIMI_COMM_PREFILL_V5_CUH

#include "kimi_comm_v5.h"

#ifdef __cplusplus
extern "C" {
#endif

// Sequence-parallel up-only BF16 A2A wait + row-local FP32 shared residual add.
// Pairs with kimi_comm_v5_prefill_sp_up_a2a_send(..., owner_shared_f32_opt = NULL, ...), so the wire
// carries 2 B/col instead of 6 B/col. Each element is bf16_rn((f32(prefix) + f32(up)) + shared), the
// same FP32 order as the 6 B/col path. `row_shared_f32_opt` is [owner_rows(rank, total_rows),
// col_desc->total_cols] FP32 (the full-width row-owner reduce output). It may be NULL when the layer
// has no shared contribution or this rank owns no rows.
void kimi_comm_v5_prefill_sp_up_a2a_add_local_shared_wait(
    const CommV5DevMem* mem,
    const CommV5ColSliceDesc* col_desc,
    comm_v5_bf16_t* dst_prefix_sp,
    const float* row_shared_f32_opt,
    uint32_t total_rows,
    uint32_t slice_off,
    uint32_t slice_cap,
    uint32_t prefill_slot,
    cudaStream_t stream);

// DSA owner merge phase A (send): packs local (score_f32, pos_u32) pairs [chunk_rows, keep_k]
// (8 B/entry) into per-row-owner slices (kimi_comm_v5_owner_row_begin/count) and publishes a scatter.
void kimi_comm_v5_prefill_dsa_owner_scatter_send(
    const CommV5DevMem* mem,
    const float* local_scores,
    const uint32_t* local_pos,
    uint32_t chunk_rows,
    uint32_t keep_k,
    uint32_t prefill_slot,
    cudaStream_t stream);

// DSA owner merge phase A (wait): waits for every peer slice and writes rank-major
// [ranks, my_rows, keep_k] packed {float score, uint32_t pos} pairs into `out_rank_pairs`
// (nullable iff this rank owns no rows of the chunk).
void kimi_comm_v5_prefill_dsa_owner_scatter_wait(
    const CommV5DevMem* mem,
    void* out_rank_pairs,
    uint32_t chunk_rows,
    uint32_t keep_k,
    uint32_t prefill_slot,
    cudaStream_t stream);

// DSA owner merge phase C (send): broadcasts only the merged uint32_t positions
// [owner_rows(rank, chunk_rows), keep_k] (4 B/entry). `owner_pos` is nullable iff my_rows == 0.
void kimi_comm_v5_prefill_dsa_pos_gather_send(
    const CommV5DevMem* mem,
    const uint32_t* owner_pos,
    uint32_t chunk_rows,
    uint32_t keep_k,
    uint32_t prefill_slot,
    cudaStream_t stream);

// DSA owner merge phase C (wait): assembles the identical [chunk_rows, keep_k] uint32_t positions
// on every rank.
void kimi_comm_v5_prefill_dsa_pos_gather_wait(
    const CommV5DevMem* mem,
    uint32_t* out_global_pos,
    uint32_t chunk_rows,
    uint32_t keep_k,
    uint32_t prefill_slot,
    cudaStream_t stream);

// Fused MoE Down finalize + row/column-sliced FP32 scatter send (pairs with the unchanged
// kimi_comm_v5_prefill_row_col_owner_reduce_f32). `accum_q14` is the [total_rows, total_cols] Down accumulator
// still holding Q14.17 int32 (128 B aligned). Each 128-column block of [col_off, col_off + slice_cols) is
// finalized with WHT128 + output signs when *sign_ok != 0, else as plain Q14.17 -> FP32, and written straight
// into the row-owner staging, byte-identical to finalizing in place and calling
// kimi_comm_v5_prefill_row_col_scatter_send_f32. total_cols, col_off and slice_cols must be multiples of 128.
// discard_accum != 0 drops the consumed accumulator lines from L2 without writeback; the caller guarantees
// nothing reads that slice before it is fully rewritten.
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
    cudaStream_t stream);

// Row-owner router merge (local, no wire) for the prefill-only replicated router. `shard_cands` is rank-major
// [ranks, own_rows, top_k]: the candidates every TP rank's router shard produces for this owner's rows.
// Writes `out_cands` [half_rows, top_k]: rows [own_off, own_off + own_rows) receive the merged winners
// (biased, sig, id) in merge order, every other row receives invalid sentinels {-inf, 0, 0xFFFFFFFF}.
// Sending out_cands through kimi_comm_v5_prefill_bulk_ag_down_router_send/_wait (each row owned by
// exactly one rank) reproduces the ids and gates of the full per-rank candidate lists bit for bit.
// Returns 1 on launch, 0 on invalid arguments.
int kimi_comm_v5_router_owner_merge(
    const CommV5DownRouterDesc* desc,
    uint32_t ranks,
    const CommV5RouterCand* shard_cands,
    uint32_t own_rows,
    uint32_t own_off,
    CommV5RouterCand* out_cands,
    uint32_t half_rows,
    cudaStream_t stream);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // KIMI_COMM_PREFILL_V5_CUH
