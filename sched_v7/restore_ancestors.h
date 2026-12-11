#pragma once

#include "sched_v7.h"

namespace kimi::sched {

// Holds the verified RAM path across reservation, disk I/O, and commit or abort.
class RestoreAncestors {
public:
    explicit RestoreAncestors(SchedEngine* engine) : eng(engine) {}
    RestoreAncestors(const RestoreAncestors&) = delete;
    ~RestoreAncestors();
    SchedStatus prepare(const uint32_t* tokens, uint32_t len, uint32_t start, uint32_t end, uint32_t* pages, uint32_t* slot);

private:
    SchedEngine* eng;
    uint64_t parent = 0;
};

}  // namespace kimi::sched
