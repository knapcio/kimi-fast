#pragma once
#include "longctx_ctrl.h"
#if KIMI_LONGCTX_CTRL_SLIM
#include "kimi_comm_v5.h"
#include "kimi_ctx_v6.h"

namespace kimi::longctx {
struct KvGather {
    const __nv_bfloat16* slab;
    uint64_t page_stride;
    uint32_t pages;
    const uint64_t* keys;
    const uint32_t* offs;
    const uint32_t* counts;
    const uint32_t* meta;
    const uint32_t* out_rows;
    __nv_bfloat16* out;
};
struct DsaOutput {
    float* scores;
    uint32_t* pos;
    uint32_t* slots;
    uint32_t* counts;
};
void gather_kv(const CommV5DevMem& mem, KvGather a, uint32_t upper, bool slim, cudaStream_t st);
void gather_dsa(const CommV5DevMem& mem, const float* scores, const uint32_t* pos, const uint32_t* slots,
                const uint32_t* counts, uint32_t rows, uint32_t keep, uint32_t send, DsaOutput out,
                const CtxV6BatchDsaSeqDesc* desc, cudaStream_t st);
}
#endif
