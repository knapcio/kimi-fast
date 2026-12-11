#pragma once
#include "kimi_fast.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

namespace dynk_test {

constexpr uint32_t K = KIMI_TOP_K, E = KIMI_EXPERTS, MAXM = KIMI_MAX_DECODE_M, DROP = UINT32_MAX;

struct Routing {
    std::vector<uint32_t> ids;  // 16 slots per row
    std::vector<float> g;
};

// __shfl_down_sync(width 16) tree with distances 8, 4, 2, 1: lane 0's value.
inline float bsum(const float* in) {
    float v[16];
    std::memcpy(v, in, sizeof(v));
    for (uint32_t d = 8u; d > 0u; d >>= 1u)
        for (uint32_t k = 0u; k < d; ++k) v[k] += v[k + d];
    return v[0];
}

using RowMasks = std::array<uint32_t, MAXM>;

// Return the shortest sufficient prefix, retaining the gate-only picks if the sum-order check fails.
inline uint32_t sufficient_prefix(const std::vector<uint32_t>& order, const float* gates,
                                  float total, uint32_t pct, uint32_t fallback) {
    float selected[K]{};
    uint32_t prefix = 0u;
    for (uint32_t slot : order) {
        float before = 0.0f;
        for (float v : selected) before += v;
        if (before * 100.0f >= total * pct) break;
        prefix |= 1u << slot;
        selected[slot] = gates[slot];
    }
    return bsum(selected) * 100.0f >= total * pct ? prefix : fallback;
}

inline std::pair<uint32_t, uint32_t> group_union_cost(const Routing& base, uint32_t M, const RowMasks& masks) {
    uint32_t counts[E]{};
    for (uint32_t r = 0; r < M; ++r)
        for (uint32_t k = 0; k < K; ++k)
            if (masks[r] & (1u << k)) ++counts[base.ids[r * K + k]];
    uint32_t groups = 0, experts = 0;
    for (uint32_t n : counts) {
        groups += (n + 7u) / 8u;
        experts += n != 0u;
    }
    return {groups, experts};
}

// A scalar reference sorts the live slots and builds the gate-only row masks before applying any cuts.
inline Routing reference(const Routing& base, uint32_t M, uint32_t pct, bool aware) {
    Routing out{base.ids, base.g};
    uint32_t votes[E]{};
    RowMasks mask{}, tight{};
    bool filter[MAXM]{};
    float total[MAXM]{};
    for (uint32_t r = 0; r < M; ++r) {
        const uint32_t off = r * K;
        std::vector<uint32_t> order;
        float g[K]{};
        bool valid = true;
        for (uint32_t i = 0; i < K; ++i) {
            if (base.ids[off + i] >= E) continue;
            order.push_back(i);
            g[i] = base.g[off + i];
            valid &= g[i] >= 0.0f && std::isfinite(g[i]);
        }
        total[r] = bsum(g);
        filter[r] = r && valid && total[r] > 0.0f && std::isfinite(total[r] * 100.0f);
        if (filter[r]) {
            std::sort(order.begin(), order.end(), [&](uint32_t i, uint32_t j) {
                if (g[i] != g[j]) return g[i] > g[j];
                if (base.ids[off + i] != base.ids[off + j]) return base.ids[off + i] < base.ids[off + j];
                return i < j;
            });
            for (size_t count : {4u, 8u}) {
                float retained[K]{};
                for (size_t n = 0; n < std::min(count, order.size()); ++n) retained[order[n]] = g[order[n]];
                if (bsum(retained) * 100.0f >= total[r] * pct) {
                    if (count < order.size()) order.resize(count);
                    break;
                }
            }
        }
        for (uint32_t i : order) {
            votes[base.ids[off + i]] |= 1u << r;
            mask[r] |= 1u << i;
        }
        tight[r] = aware && filter[r] ? sufficient_prefix(order, g, total[r], pct, mask[r]) : mask[r];
    }
    if (aware) {
        RowMasks reuse = mask;
        for (uint32_t r = 1u; r < M; ++r) {
            if (!filter[r]) continue;
            const uint32_t off = r * K;
            std::vector<uint32_t> order;
            for (uint32_t i = 0; i < K; ++i) {
                if (base.ids[off + i] < E && votes[base.ids[off + i]]) order.push_back(i);
            }
            std::sort(order.begin(), order.end(), [&](uint32_t i, uint32_t j) {
                const auto a = base.ids[off + i], b = base.ids[off + j];
                const auto va = votes[a], vb = votes[b];
                if ((va ^ vb) & 1u) return (va & 1u) != 0u;
                if (__builtin_popcount(va) != __builtin_popcount(vb)) return __builtin_popcount(va) > __builtin_popcount(vb);
                if (base.g[off + i] != base.g[off + j]) return base.g[off + i] > base.g[off + j];
                return a == b ? i < j : a < b;
            });
            reuse[r] = sufficient_prefix(order, base.g.data() + off, total[r], pct, mask[r]);
        }
        const auto gate_cost = group_union_cost(base, M, mask);
        const auto tight_cost = group_union_cost(base, M, tight);
        const auto reuse_cost = group_union_cost(base, M, reuse);
        if (reuse_cost <= gate_cost && reuse_cost <= tight_cost) mask = reuse;
        else if (tight_cost < gate_cost) mask = tight;
    }
    for (uint32_t r = 1u; r < M; ++r) {
        if (!filter[r]) continue;
        const uint32_t off = r * K;
        float selected[K]{};
        for (uint32_t i = 0; i < K; ++i) if (mask[r] & (1u << i)) selected[i] = base.g[off + i];
        const float mass = bsum(selected);
        for (uint32_t i = 0; i < K; ++i) {
            if (base.ids[off + i] >= E) continue;
            if (!(mask[r] & (1u << i))) { out.ids[off + i] = DROP; out.g[off + i] = 0.0f; }
            else if (mass != total[r]) out.g[off + i] = (base.g[off + i] / mass) * total[r];
        }
    }
    return out;
}

inline uint32_t unique_experts(const std::vector<uint32_t>& ids, uint32_t M) {
    std::vector<uint8_t> seen(E, 0);
    uint32_t u = 0;
    for (uint32_t t = 0; t < M * K; t++) if (ids[t] < E && !seen[ids[t]]) { seen[ids[t]] = 1; u++; }
    return u;
}

inline uint32_t group_count(const std::vector<uint32_t>& ids, uint32_t M) {
    uint32_t occurrences[E]{};
    for (uint32_t t = 0; t < M * K; ++t)
        if (ids[t] < E) ++occurrences[ids[t]];
    uint32_t groups = 0u;
    for (uint32_t n : occurrences) groups += (n + 7u) / 8u;
    return groups;
}

// Each draft has one private expert with the largest gate. The other fifteen carry 86%
// and can be reused from the root (M=2) or from another draft (M=3).
inline Routing overlap_routes(uint32_t M) {
    Routing route;
    route.ids.assign(MAXM * K, DROP);
    route.g.assign(MAXM * K, 0.0f);
    for (uint32_t i = 0; i < K; ++i) {
        route.ids[i] = i;
        route.g[i] = 1.0f / K;
        for (uint32_t r = 1; r < M; ++r) {
            const uint32_t shared = M == 2u ? i : 15u + i;
            const uint32_t own = M == 2u ? K : 30u + r;
            route.ids[r * K + i] = i == 0u ? own : shared;
            route.g[r * K + i] = i == 0u ? 0.14f : 0.86f / 15.0f;
        }
    }
    return route;
}

// A gate-only top four excludes all twelve root picks in the draft. Reusing them pays for one private pick.
inline Routing top_four_routes(uint32_t M = 2u) {
    Routing route = overlap_routes(2u);
    for (uint32_t i = 0u; i < K; ++i) {
        const uint32_t slot = K + (7u * i) % K;
        route.ids[slot] = i < 4u ? K + i : i;
        route.g[slot] = i < 3u ? 0.25f : (i == 3u ? 0.125f : 0.125f / 12.0f);
    }
    for (uint32_t r = 2u; r < M; ++r) {
        std::copy_n(route.ids.begin() + K, K, route.ids.begin() + r * K);
        std::copy_n(route.g.begin() + K, K, route.g.begin() + r * K);
    }
    return route;
}

}  // namespace dynk_test
