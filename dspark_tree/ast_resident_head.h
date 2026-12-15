#pragma once
#include <cstdint>

struct DSparkTreeCtx;
namespace kimi::dspark {
// A successful DSpark initialization has allocated both arrays, launched
// the INT4 pack for every local group and synchronized the copy. Never
// discount an unmaterialized array, workspace, scratch or graph budget.
template<class T> inline uint64_t packed_head_payload(const T* c,uint32_t expected) {
    if(!c || !c->draft_weights || !c->draft_params || !expected || expected>27312u ||
        expected!=c->local_vocab || expected!=c->w.local_vocab) return 0u;
    static_assert(DSPARK_HIDDEN==7168 && sizeof(*c->draft_weights)==16 && sizeof(*c->draft_params)==2);
    return uint64_t(expected)*(DSPARK_HIDDEN/32u)*(sizeof(*c->draft_weights)+sizeof(*c->draft_params));
}
uint64_t resident_head_bytes(const DSparkTreeCtx*,uint32_t expected);
inline uint64_t remaining_at_vote(uint64_t lazy,uint64_t head_reserve,uint64_t resident) {
    // At most the payload of the smaller of the two TP6 shard sizes
    // plus any extra groups actually stored by this rank. Never round up.
    if(!resident || resident>head_reserve || head_reserve>lazy) return lazy;
    return lazy-resident;
}
}
