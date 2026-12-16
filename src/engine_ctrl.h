#pragma once
#include "../include/kimi_prefill_dynk.h"
#include "../include/kimi_vision_switch.h"
#include "mla_local_mirror.h"
#include "../comm/kimi_comm_v5.h"
#include <cstdint>

namespace kimi::ctrl {
enum CtrlOp : uint32_t {
    CTRL_PREFILL            = 1u,
    CTRL_VERIFY             = 2u,
    CTRL_COMMIT             = 3u,
    CTRL_SHUTDOWN           = 4u,
    CTRL_SET_SAMPLING       = 5u,
    CTRL_BATCH_ACQUIRE      = 6u,
    CTRL_BATCH_STEP         = 7u,
    CTRL_BATCH_RELEASE      = 8u,
    CTRL_SET_LOGPROBS       = 9u,
#if KIMI_VISION
    CTRL_SINGLE_VISION      = 12u,
    CTRL_VISION_PLAN        = 13u,
#endif
    CTRL_BATCH_SET_LOGPROBS = 10u,
    CTRL_PREFILL_REMAINING  = 11u,  // CTRL_PREFILL followed by the prompt's remaining length
    // Keep 12..13 reserved even when vision is off.
    CTRL_GLP_CAPTURE        = 14u,
};
#if KIMI_VISION
static_assert(CTRL_GLP_CAPTURE != CTRL_VISION_PLAN && CTRL_GLP_CAPTURE != CTRL_SINGLE_VISION);
#endif

struct CtrlCmd {
    uint32_t op;
    uint32_t seq_id;
    uint32_t count;
    uint32_t start_pos;
};

}  // namespace kimi::ctrl

namespace kimi {

// Wake peers before synchronizing streams and evicting graphs that reference the owned tier.
template<class Engine, class Status>
Status abort_step(Engine& engine, Status rc) {
    if (engine.comm) {
        kimi_comm_v5_inject_error(engine.comm, COMM_V5_ERR_STOPPED);
        if (engine.has_ctrl) kimi_comm_v5_close_ctrl(engine.comm);
    }
#if KIMI_MLA_MIRROR_COMPACT
    if (engine.batch_arena.needs_mirror_hi_release()) engine.release_mirror_hi();
#endif
    return rc;
}

}  // namespace kimi
