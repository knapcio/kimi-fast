#pragma once

#include "sched_v7.h"

namespace kimi::sched {

enum class DiskRestore { commit, miss, cuda_error, comm_error };

template<class Fence, class Vote, class Abort>
DiskRestore finish_disk_restore(bool copied, Fence fence, Vote vote, Abort abort) {
    // A clean miss may recycle the whole reservation. An unconfirmed fence quarantines it.
    constexpr uint8_t drained = 1, loaded = 2;
    const bool safe = fence();
    const uint8_t local = (safe ? drained : 0) | (copied ? loaded : 0);
    uint8_t agreed = local;
    if (!vote(local, agreed)) {
        if (safe) abort();
        return DiskRestore::comm_error;
    }
    if (!(agreed & drained)) return DiskRestore::cuda_error;
    if (agreed & loaded) return DiskRestore::commit;
    abort();
    return DiskRestore::miss;
}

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
