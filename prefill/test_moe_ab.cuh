// test_moe_ab.cuh — test only. test_moe_ab.cu compiles a second copy of moe_prefill_v7.cu in its own namespace
// (Makefile), so test_prefill_v7 can run both copies in one process on the same inputs and compare them.
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

// One launch_moe_prefill_v7 call. Pointers are device pointers.
struct MoeAbCall {
    const __nv_bfloat16* x     = nullptr;  // [M, 3584]
    const uint32_t*      ids   = nullptr;  // [M, 16]
    const float*         gates = nullptr;  // [M, 16]
    const uint8_t*       blobs = nullptr;
    bool                 compact = false;  // blobs use the compact expert-scale layout
    float*               out   = nullptr;  // [M, 3584]
    uint32_t             M     = 0u;
    float*               ext   = nullptr;  // ext_tile_out
    uint32_t             ext_rows = 0u;
    int                  prewht  = -1;
    int                  postwht = -1;
    const void*          cached_meta = nullptr;  // MoeV7SignMeta of `blobs`, or nullptr to verify in the call
    uint32_t*            sign_trace  = nullptr;  // [4]
    uint32_t             ob_step_override = 0u;
    uint32_t             down_plan = 0u;
    // Non-null: the post-WHT passes take the fused-pack route (as with the ReduceScatter overlap); each pass's
    // Q14.17 slice of `out` is copied here ([M, 3584] int32) and the sign_out_ok its consumer sees to pass_ok[pass].
    int32_t*             q14     = nullptr;
    uint32_t*            pass_ok = nullptr;  // [28]
    cudaEvent_t          ev_fc1  = nullptr;  // recorded on the stream right after the FC1 launches
    uint32_t             turbo_fp8 = 0u;
};

struct MoeAbApi {
    const char* name;
    bool      (*alloc)();        // scratch of this copy (MoeV7Scratch, no tile_out)
    void      (*free)();
    bool      (*run)(const MoeAbCall& call, cudaStream_t stream);
    uint32_t* (*down_pre_btab)();      // this copy's FC1 output scratch
    size_t    (*down_pre_btab_bytes)();
};

namespace p18_reference { MoeAbApi moe_ab_api(); }
