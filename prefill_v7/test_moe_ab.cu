// test_moe_ab.cu — test only (test_prefill_v7 tests 12-14). The Makefile compiles this file once per switch
// setting with -DKIMI_MOE_AB_NS=<namespace> -DKIMI_PREFILL_TILE_REUSE=<0|1> -DKIMI_PREFILL_DOWN_TRANSPOSED=<0|1>.
// Every kimi_v7 name of moe_prefill_v7.cu moves into KIMI_MOE_AB_NS, so the copies link side by side with each
// other and with libkimi_prefill_v7.a.
#include "test_moe_ab.cuh"

#ifndef KIMI_MOE_AB_NS
#error "KIMI_MOE_AB_NS must name the namespace of this copy"
#endif

#define kimi_v7 KIMI_MOE_AB_NS
#include "moe_prefill_v7.cu"
#undef kimi_v7

namespace KIMI_MOE_AB_NS {
namespace {

MoeV7Scratch g_sc{};

#define KIMI_MOE_AB_STR2(x) #x
#define KIMI_MOE_AB_STR(x) KIMI_MOE_AB_STR2(x)

void ab_on_fc1(void* user, cudaStream_t stream) {
    const auto* c = static_cast<const MoeAbCall*>(user);
    if (c->ev_fc1) cudaEventRecord(c->ev_fc1, stream);
}

void ab_on_pack(void* user, uint32_t pass, uint32_t, uint32_t ob0, uint32_t ob_cnt, const MoeV7SignMeta* meta,
                cudaStream_t stream) {
    const auto* c = static_cast<const MoeAbCall*>(user);
    const size_t pitch = size_t(KIMI_ROUTED_HIDDEN) * sizeof(float);
    cudaMemcpy2DAsync(c->q14 + size_t(ob0) * 128u, pitch, c->out + size_t(ob0) * 128u, pitch,
                      size_t(ob_cnt) * 128u * sizeof(int32_t), c->M, cudaMemcpyDeviceToDevice, stream);
    cudaMemcpyAsync(c->pass_ok + pass, &meta->sign_out_ok, sizeof(uint32_t), cudaMemcpyDeviceToDevice, stream);
}

bool ab_alloc() { return g_sc.alloc(false); }
void ab_free() { g_sc.free(); }
uint32_t* ab_btab() { return g_sc.down_pre_btab; }
size_t ab_btab_bytes() { return 4ull * size_t(MOE_V7_SUB_STRIDE_U32) * sizeof(uint32_t); }

// Callbacks without on_pass_done / pack_postwht and with the default plan leave the launch identical to a call
// without callbacks; only the fused-pack route (q14 set) changes the per-pass finalize, as in the engine.
bool ab_run(const MoeAbCall& c, cudaStream_t stream) {
    MoeDownPassCallbacks cb{};
    cb.user             = const_cast<MoeAbCall*>(&c);
    cb.on_fc1_done      = &ab_on_fc1;
    cb.ob_step_override = c.ob_step_override;
    cb.down_plan        = c.down_plan;
    if (c.q14 && c.pass_ok) cb.pack_postwht = &ab_on_pack;
    return launch_moe_prefill_v7(c.x, c.ids, c.gates, c.blobs, c.out, c.M, g_sc, stream, c.ext, c.ext_rows, &cb,
                                 c.prewht, c.postwht, static_cast<const MoeV7SignMeta*>(c.cached_meta),
                                 c.compact ? kimi::MoeLayout::Compact : kimi::MoeLayout::Full, c.sign_trace);
}

}  // namespace

MoeAbApi moe_ab_api() {
    return MoeAbApi{KIMI_MOE_AB_STR(KIMI_MOE_AB_NS), uint32_t(KIMI_PREFILL_TILE_REUSE),
                    uint32_t(KIMI_PREFILL_DOWN_TRANSPOSED), uint32_t(KIMI_PREFILL_DOWN_LOCAL_AGG),
                    &ab_alloc, &ab_free, &ab_run, &ab_btab, &ab_btab_bytes};
}

}  // namespace KIMI_MOE_AB_NS
