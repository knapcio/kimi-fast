#pragma once
#include "decode_pipeline_layout.h"
#if KIMI_AST_GLINT<1 || KIMI_AST_GLINT>2 || !KIMI_L2_PF_WIDE || !KIMI_STATIC_ROW_FUSE || !KIMI_C1_SHORT_UNFUSED
#error "GLINT requires arms 1 and 2, static row fusion, the default short C1 and wide L2 paths"
#endif

namespace kimi {
namespace ast_glint {
constexpr unsigned arm=KIMI_AST_GLINT;
constexpr bool sharded=true;
constexpr bool parallel=arm==2u;
constexpr uint32_t ranks=6u,qa=MlaInputShard::qa_cols,kv=96u;
static_assert(qa*ranks==1536u && kv*ranks==576u);

__host__ __device__ __forceinline__ uint32_t offset(unsigned r,unsigned i) {
    return r*(i==0u?qa:kv);
}

// Same packet as DecodePipeline::mla in the standard (not V7) pack:
// [all rows QA, all rows KVA]. Read only active rows, use exact BF16 words.
__global__ void unpack(const __nv_bfloat16* all,__nv_bfloat16* qa_out,
                       __nv_bfloat16* kv_out,const KimiStepState* state,uint32_t rows) {
    const unsigned r=blockIdx.x,row=blockIdx.y,c=threadIdx.x;
    if(row>=state->active_rows) return;
    const auto* base=all+r*rows*(qa+kv);
    qa_out[row*1536u+offset(r,0u)+c]=base[row*qa+c];
    if(c<kv) kv_out[row*576u+offset(r,1u)+c]=base[rows*qa+row*kv+c];
}

static inline void launch(KimiEngine& e,const Fp8Seg* segs,unsigned n,unsigned rows,cudaStream_t st) {
    const auto& mem=e.comm_mem;
    const auto* state=e.d_state;
    const auto* x=e.norm_fp8;
    const auto* xs=e.norm_sc;
    const auto side=e.stream_side;
    const auto slot=COMM_V5_PREFILL_SLOTS-1u;
    auto record=[](cudaError_t err) {
        if(err!=cudaSuccess)latch_launch_error(err);
        return err==cudaSuccess;
    };
    auto gemv=[&](const Fp8Seg* seg,unsigned count,cudaStream_t s) {
        // Preserve the host thread's scope. Permit the existing reader
        // on the side stream only for this exact short tree.
        const auto outer=ast_jet_tag();
        AstJetScope scope(outer.stream==st && outer.state==state && outer.rows==rows ?
                          AstJetTag{s,state,rows} : AstJetTag{});
        if(!launch_mxfp8_gemv_multi(x,xs,seg,count,KIMI_HIDDEN,state,rows,nullptr,s,false))
            latch_launch_error(cudaErrorLaunchFailure);
    };
    Fp8Seg first[4]={segs[0],segs[1],segs[2],segs[3]};
    if constexpr(sharded) {
        // The fixed-size packet also covers inactive rows. Clear all of
        // them before reusing a tile that may contain previous requests.
        record(cudaMemsetAsync(e.ast_glint_local,0,rows*(qa+kv)*sizeof(__nv_bfloat16),st));
        for(unsigned j=0u;j<2u;j++) {
            const unsigned start=offset(mem.rank,j);
            first[j]={segs[j].w+start*KIMI_HIDDEN,segs[j].s+start*(KIMI_HIDDEN/32u),
                      e.ast_glint_local+(j?rows*qa:0u),j?kv:qa};
        }
    }
    if constexpr(parallel) {
        if(n==4u)first[2]=segs[3];
        gemv(first,n-1u,st);
    } else {
        gemv(first,2u,st);
    }
    // Only the side stream writes G. A failed operation latches a graph
    // error. The local send and matching wait are still issued in order.
    auto start_gate=[&]() {
        const bool fork=record(cudaEventRecord(e.ev_split,st)) &&
                        record(cudaStreamWaitEvent(side,e.ev_split,0u));
        if(fork)gemv(segs+2u,1u,side);
        record(cudaEventRecord(e.ev_join,side));
    };
    if constexpr(sharded) {
        kimi_comm_v5_prefill_sp_ag_bf16_send(&mem,e.ast_glint_local,nullptr,nullptr,
                                            ranks*rows,qa+kv,0u,rows,slot,st);
        if constexpr(arm==1u) gemv(segs+2u,n-2u,st);
        if constexpr(parallel) start_gate();
        kimi_comm_v5_prefill_sp_ag_bf16_wait(&mem,e.ast_glint_all,nullptr,nullptr,
                                            ranks*rows,qa+kv,0u,rows,slot,st);
        unpack<<<dim3(ranks,rows),qa,0u,st>>>(e.ast_glint_all,segs[0].out,segs[1].out,state,rows);
        record(cudaPeekAtLastError());
    }
}

static inline void join(KimiEngine& e,cudaStream_t st) {
    if constexpr(parallel) {
        const cudaError_t err=cudaStreamWaitEvent(st,e.ev_join,0u);
        if(err!=cudaSuccess)latch_launch_error(err);
    }
}
} // namespace ast_glint
} // namespace kimi
