#pragma once

#include "kimi_comm_v5.h"
#include "../pack/kimi_shard_geometry.h"

namespace kimi {

// Use the same column boundaries as the weight packer.
inline CommV5DownRouterDesc make_kimi_down_router_desc(uint32_t world_size) {
    CommV5DownRouterDesc desc{};
    uint32_t end = 0u;
    for (uint32_t rank = 0u; rank < world_size && rank < COMM_V5_MAX_RANKS; ++rank) {
        const auto cols = world_size == 5u || world_size == 6u
            ? shards::routed_down_rows(world_size, rank) : shards::Range{end, 3584u / world_size};
        desc.down_offs[rank] = cols.first;
        desc.down_cols[rank] = cols.count;
        end = cols.first + cols.count;
    }
    desc.total_down_cols = end;
    desc.top_k = COMM_V5_ROUTER_TOP_K;
    desc.route_scale = 1.0f;
    return desc;
}

}  // namespace kimi
