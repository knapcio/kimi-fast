#pragma once
#include "../sched_v7/sched_page.h"
#include "../include/kimi_fast.h"
#include <cuda_bf16.h>

namespace kimi_prefill_v7 {
namespace {

__global__ __launch_bounds__(256, 4)
void pf2_pack_local_dsa_shard_kernel(
    const __nv_bfloat16* __restrict__ dsa_layer_base,
    uint64_t dsa_page_stride,
    uint32_t max_local_pages,
    uint32_t world_size,
    const uint32_t* __restrict__ seq_gpages_dev,
    const uint32_t* __restrict__ my_lps_dev,
    uint32_t my_n_keys,
    __nv_bfloat16* __restrict__ out_local_dsa)
{
    const uint32_t tid  = threadIdx.x;
    const uint32_t sub  = tid >> 4u;   // 0..15 (16 tokens/CTA iter)
    const uint32_t ltid = tid & 15u;   // 0..15 (16 * 16B = 256B = 128 BF16)
    for (uint32_t t = (blockIdx.x << 4u) + sub; t < my_n_keys; t += (gridDim.x << 4u)) {
        const uint32_t j       = t >> 8u;
        const uint32_t off     = t & 255u;
        const uint32_t lp      = my_lps_dev[j];
        const uint32_t gp      = seq_gpages_dev[lp];
        const uint32_t local_p = sched_page_local_index(gp, world_size);
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (gp != 0xFFFFFFFFu && local_p < max_local_pages) {
            v = reinterpret_cast<const uint4*>(
                dsa_layer_base + uint64_t(local_p) * dsa_page_stride + uint64_t(off) * KIMI_IDX_DIM)[ltid];
        }
        reinterpret_cast<uint4*>(out_local_dsa + uint64_t(t) * KIMI_IDX_DIM)[ltid] = v;
    }
}

}  // namespace
}  // namespace kimi_prefill_v7
