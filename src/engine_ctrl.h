#pragma once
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
    CTRL_BATCH_SET_LOGPROBS = 10u,
};

struct CtrlCmd {
    uint32_t op;
    uint32_t seq_id;
    uint32_t count;
    uint32_t start_pos;
};

}  // namespace kimi::ctrl
