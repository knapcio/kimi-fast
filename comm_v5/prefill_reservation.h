#pragma once
#include <cstddef>
#include <cstdint>

namespace kimi::comm {
// The unused self-QP on the first rail carries the rank's workspace growth in MiB.
// Zero selects ordinary prefill. Otherwise every rank budgets for the largest build.
template<class HelloTable>
uint32_t prefill_reservation_mib(const HelloTable& peers) {
    uint32_t largest = 0;
    for (std::size_t rank = 0; rank < peers.size(); ++rank) {
        const uint32_t mib = peers[rank].qpn[0][rank];
        if (!mib) return 0;
        if (mib > largest) largest = mib;
    }
    return largest;
}
}  // namespace kimi::comm
