// spec_coupled.cpp — Coupled Gumbel-Max (T > 0) host helpers.
//
// The target samples node i of a speculative tree as
//     tok_i = argmax_v  logit_i(v) / T + G(seed, kv_len + depth(i), v)
// with G a Philox4x32-10 Gumbel draw. Because the draw depends only on (seed, absolute position,
// token id) and never on which draft tokens were proposed, matching children against tok_i
// reproduces sequential sampling exactly (KL = 0.0). A draft that ranks candidates by
// draft_logit(v) / T + G(...) proposes the target's own sample whenever its logits agree.
#include "kimi_spec_boost_v7.h"

#include <cmath>

namespace {

void spec_philox4x32_10(uint32_t ctr[4], uint32_t key[2]) {
    for (int r = 0; r < 10; r++) {
        const uint64_t p0 = uint64_t(0xD2511F53u) * uint64_t(ctr[0]);
        const uint64_t p1 = uint64_t(0xCD9E8D57u) * uint64_t(ctr[2]);
        const uint32_t n0 = static_cast<uint32_t>(p1 >> 32) ^ ctr[1] ^ key[0];
        const uint32_t n1 = static_cast<uint32_t>(p1);
        const uint32_t n2 = static_cast<uint32_t>(p0 >> 32) ^ ctr[3] ^ key[1];
        const uint32_t n3 = static_cast<uint32_t>(p0);
        ctr[0] = n0; ctr[1] = n1; ctr[2] = n2; ctr[3] = n3;
        key[0] += 0x9E3779B9u;
        key[1] += 0xBB67AE85u;
    }
}

}  // namespace

extern "C" {

double spec_coupled_gumbel(uint64_t seed, uint64_t pos, uint32_t id) {
    uint32_t ctr[4] = {id, static_cast<uint32_t>(pos), static_cast<uint32_t>(pos >> 32), 0u};
    uint32_t key[2] = {static_cast<uint32_t>(seed), static_cast<uint32_t>(seed >> 32)};
    spec_philox4x32_10(ctr, key);
    const uint64_t bits = (uint64_t(ctr[0]) << 20) ^ (uint64_t(ctr[1]) >> 12);
    const double u = (double(bits & ((1ull << 52) - 1ull)) + 0.5) * (1.0 / double(1ull << 52));
    return -std::log(-std::log(u));
}

uint32_t spec_tree_rng_positions(const int32_t* parents, uint32_t n, uint64_t kv_len,
                                 uint64_t* out_pos) {
    if (!parents || !out_pos || n == 0u || n > DSPARK_MAX_TREE_NODES || parents[0] != -1) return 0u;
    uint32_t depth[DSPARK_MAX_TREE_NODES] = {};
    out_pos[0] = kv_len;
    for (uint32_t i = 1u; i < n; i++) {
        const int32_t p = parents[i];
        if (p < 0 || static_cast<uint32_t>(p) >= i) return 0u;
        depth[i]   = depth[p] + 1u;
        out_pos[i] = kv_len + uint64_t(depth[i]);
    }
    return 1u;
}

}  // extern "C"
