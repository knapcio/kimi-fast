// comm_decode_v5.cuh — Extended decode collective launchers for comm_v5
#pragma once

#include "kimi_comm_v5.h"

#ifdef __cplusplus
extern "C" {
#endif

// Fused BF16 AllReduce + in-place BF16 residual accumulate (0-ULP bit-exact with
// kimi_comm_v5_ar_bf16_fused followed by launch_add_residual_bf16):
//   residual_inout[i] = bf16_rn(f32(residual_inout[i]) + f32(bf16_rn(sum_r(local_in_r[i]))))
// Keeps the RDMA collective fixed at `num_elems`; when `d_active_rows != NULL && row_stride > 0`,
// skips writing inactive rows `>= *d_active_rows` (matching standalone launch_add_residual_bf16).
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
    cudaStream_t stream);

#ifdef __cplusplus
}
#endif
