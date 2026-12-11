#pragma once

#include <array>
#include <cstdint>

namespace kimi::sched {

enum class PageRestore : uint8_t { failed = 0, local = 1, gather = 2, skip = 4 };
using PageRestoreVote = std::array<uint32_t, 5>;

inline PageRestoreVote page_restore_vote(PageRestore mode, uint32_t tokens, uint32_t layers) {
    return {uint32_t(mode), tokens, ~tokens, layers, ~layers};
}

// AND(x) == ~AND(~x) only if every rank supplied the same gather loop bounds.
template<class Reduce, class Gather, class Complete>
bool restore_prepared_pages(const PageRestoreVote& local, Reduce reduce, Gather gather, Complete complete) {
    PageRestoreVote agreed = local;
    if (!reduce(local, agreed) || !agreed[0] || agreed[1] != ~agreed[2] || agreed[3] != ~agreed[4]) return false;
    if (agreed[0] == uint32_t(PageRestore::gather)) {
        gather();
        return complete();
    }
    return true;
}

// Check queued copies before publishing the local context length.
template<class Launch, class Complete, class Publish>
bool finish_page_copy(Launch launch_ok, Complete complete, Publish publish) {
    if (!launch_ok() || !complete()) return false;
    publish();
    return true;
}

}  // namespace kimi::sched
