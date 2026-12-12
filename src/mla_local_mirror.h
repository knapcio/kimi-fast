#pragma once
#include <cassert>
#include <cstddef>
#include <cstdint>
#include "../include/kimi_fast.h"

// Replicate the committed MLA rows of one sharded decode sequence inside a fixed window.
#ifndef KIMI_MLA_LOCAL_MIRROR
#define KIMI_MLA_LOCAL_MIRROR 1
#endif
// Compact lossless MLA mirror: share Tier 0 (<=16K) with the mutually-exclusive remote-KV delta cache pool
// (-162 MiB/rank) and activate Tier 1 (>16K..32K) lazily on first use (borrowing idle pf_v7_ws.dev_arena at
// +0 B when large enough, or lazy cudaMalloc with unanimous OOM fallback). Enabled by default with the local mirror.
#ifndef KIMI_MLA_MIRROR_COMPACT
#define KIMI_MLA_MIRROR_COMPACT KIMI_MLA_LOCAL_MIRROR
#endif
// Gather selected rows independently and compare their bytes with the direct attention inputs.
#ifndef KIMI_MLA_LOCAL_MIRROR_CHECK
#define KIMI_MLA_LOCAL_MIRROR_CHECK 0
#endif
static_assert(KIMI_MLA_LOCAL_MIRROR == 0 || KIMI_MLA_LOCAL_MIRROR == 1);
static_assert(KIMI_MLA_MIRROR_COMPACT == 0 || KIMI_MLA_MIRROR_COMPACT == 1);
static_assert(KIMI_MLA_MIRROR_COMPACT == 0 || KIMI_MLA_LOCAL_MIRROR == 1,
              "KIMI_MLA_MIRROR_COMPACT requires KIMI_MLA_LOCAL_MIRROR=1");
static_assert(KIMI_MLA_LOCAL_MIRROR_CHECK == 0 ||
              (KIMI_MLA_LOCAL_MIRROR_CHECK == 1 && KIMI_MLA_LOCAL_MIRROR == 1));

// Inclusive committed-length bounds for the local mirror, in tokens. The compact default reserves Tier 0 at boot
// and extends the window to 32768 on demand. The noncompact default keeps its original 16K reservation.
#ifndef KIMI_MLA_MIRROR_CAPACITY_TOKENS
#define KIMI_MLA_MIRROR_CAPACITY_TOKENS (KIMI_MLA_MIRROR_COMPACT ? 32768 : 16384)
#endif
#ifndef KIMI_MLA_MIRROR_FIRST_TOKENS
#define KIMI_MLA_MIRROR_FIRST_TOKENS 2304
#endif
namespace kimi::mla_mirror {
constexpr uint32_t first_length = KIMI_MLA_MIRROR_FIRST_TOKENS;
constexpr uint32_t capacity = KIMI_MLA_MIRROR_CAPACITY_TOKENS;
constexpr uint32_t page_size = 256u;
static_assert(KIMI_MLA_MIRROR_CAPACITY_TOKENS >= 16384 && KIMI_MLA_MIRROR_CAPACITY_TOKENS <= 131072 &&
              KIMI_MLA_MIRROR_CAPACITY_TOKENS % page_size == 0,
              "MLA mirror capacity must be 16384..131072 in multiples of 256");
static_assert(KIMI_MLA_MIRROR_FIRST_TOKENS == 2049 ||
              (KIMI_MLA_MIRROR_FIRST_TOKENS >= 2304 && KIMI_MLA_MIRROR_FIRST_TOKENS <= capacity &&
               KIMI_MLA_MIRROR_FIRST_TOKENS % page_size == 0),
              "MLA mirror first length must be 2049 or 2304..capacity in multiples of 256");
constexpr uint32_t chunk_rows = capacity < 32768u ? capacity : 32768u;
constexpr uint32_t width = 576u;
constexpr uint64_t layer_elems = uint64_t(capacity) * width;
constexpr uint32_t base_capacity = (KIMI_MLA_MIRROR_COMPACT && capacity > 16384u) ? 16384u : capacity;
constexpr uint64_t base_layer_elems = uint64_t(base_capacity) * width;

constexpr uint64_t layer_elems_for(uint32_t cap) { return uint64_t(cap) * width; }
constexpr uint64_t full_bytes(uint32_t layers) { return layers ? uint64_t(layers) * layer_elems * 2u : 0u; }
constexpr uint64_t base_bytes(uint32_t layers) { return layers ? uint64_t(layers) * base_layer_elems * 2u : 0u; }
constexpr uint64_t shared_rkv_bytes(uint32_t layers, uint64_t rkv_pool_b) {
#if defined(KIMI_REMOTE_KV_CACHE_CHECK) && KIMI_REMOTE_KV_CACHE_CHECK
    (void)layers;
    (void)rkv_pool_b;
    return 0u;
#else
    return (KIMI_MLA_MIRROR_COMPACT && layers)
        ? (base_bytes(layers) < rkv_pool_b ? base_bytes(layers) : rkv_pool_b)
        : 0u;
#endif
}
constexpr uint64_t arena_extra_bytes(uint32_t layers, uint64_t rkv_pool_b) {
    return layers
        ? ((base_bytes(layers) - shared_rkv_bytes(layers, rkv_pool_b)) +
           (KIMI_MLA_LOCAL_MIRROR_CHECK ? 256u : 0u))
        : 0u;
}

inline bool append_slice_cap(uint32_t& valid, uint32_t cap, uint32_t start, uint32_t count) {
    if (!valid || valid != start) { valid = 0u; return false; }
    valid = count <= cap - start ? start + count : 0u;
    return true;
}

// A fill belongs to the decode ticket's epoch, which survives the step's own working-state writes.
struct MirrorState {
    uint32_t len{}, sid = UINT32_MAX, epoch{};
    uint32_t owned_by = UINT32_MAX;  // lazy allocation only, independent of ticket and prefix validity

    bool retire_before_step(uint32_t next) const { return owned_by != UINT32_MAX && owned_by != next; }

    bool release_sequence(uint32_t released) {
        if (released == UINT32_MAX) return false;
        const bool prefix_owner = sid == released;
        if (prefix_owner) {
            len = 0;
            sid = UINT32_MAX;
        }
        return owned_by == released || (owned_by == UINT32_MAX && prefix_owner);
    }

    template<class Ticket>
    bool matches(const Ticket& ticket, uint32_t seq) const {
        return ticket.open && ticket.sid == seq && sid == seq && epoch == ticket.epoch;
    }

    template<class Ticket>
    bool append(const Ticket& ticket, uint32_t seq, uint32_t cap, uint32_t start, uint32_t count) {
        if (!matches(ticket, seq)) len = 0;
        return append_slice_cap(len, cap, start, count);
    }
};

inline bool lazy_fits(uint64_t used, uint64_t ceiling, uint64_t available, uint64_t need) {
    return available >= need && (!ceiling || (used <= ceiling && need <= ceiling - used));
}

// The startup estimate already reserves scheduler slabs, workspaces, graph executables, draft
// storage and the base mirror arena. These separately owned reservations can change afterwards.
struct RamPlan {
    enum Charge { startup, bounds, replicas, ctrl_check, nvme_pages, nvme_kv, nvme_kda,
                  serving_host, scheduler_host, sequence_host, sequence_sams, nvme_cache_host, probe_pinned, probe_host, tier_one, count };
    uint64_t ceiling{};

    void set(Charge owner, uint64_t bytes) {
        total_ -= charges_[owner];
        charges_[owner] = bytes;
        total_ += bytes;
    }

    template<class Vector>
    static uint64_t buffer_bytes(const Vector& buffer) {
        return buffer.capacity() * sizeof(typename Vector::value_type);
    }

    template<class Vector>
    void resize(Charge owner, Vector& buffer, size_t n) {
        buffer.resize(n);
        set(owner, buffer_bytes(buffer));
    }

    uint64_t charged(Charge owner) const { return charges_[owner]; }

    uint64_t total() const {
#ifndef NDEBUG
        uint64_t sum = 0;
        for (auto bytes : charges_) sum += bytes;
        assert(total_ == sum);
#endif
        return total_;
    }

private:
    uint64_t charges_[count]{};
    uint64_t total_{};
};

template<class Error, class LastError>
KimiFastStatus allocation_status(Error rc, Error success, Error oom, LastError last_error) {
    if (rc == success) return KIMI_FAST_OK;
    if (rc == oom) {
        const auto pending = last_error();
        if (pending == success || pending == oom) return KIMI_FAST_ERR_OOM;
    }
    return KIMI_FAST_ERR_CUDA;
}

// One AND reduction carries both "all allocations succeeded" and "no hard CUDA error".
// Successful ranks own only a temporary until everyone has observed the allocation outcome.
template<class Reduce, class Discard>
KimiFastStatus agree_allocation(bool vote, KimiFastStatus status, Reduce reduce, Discard discard) {
    constexpr uint8_t allocated = 1u, healthy = 2u;
    const uint8_t local = status == KIMI_FAST_OK ? allocated | healthy :
                          status == KIMI_FAST_ERR_OOM ? healthy : 0u;
    uint8_t all = local;
    if (vote && !reduce(&local, &all)) status = KIMI_FAST_ERR_RDMA;
    else if (!(all & healthy)) status = KIMI_FAST_ERR_CUDA;
    else if (!(all & allocated)) status = KIMI_FAST_ERR_OOM;
    else return KIMI_FAST_OK;
    discard();
    return status;
}

constexpr bool custom_window = first_length != 8192u || capacity != 16384u;

// Every rank in a mesh that requested the plan vote participates, including the failing rank.
template<class Reduce>
KimiFastStatus agree_plan(bool vote, bool local_fit, Reduce reduce) {
    const uint8_t local = local_fit;
    uint8_t all = local;
    if (vote && !reduce(&local, &all)) return KIMI_FAST_ERR_RDMA;
    return all ? KIMI_FAST_OK : KIMI_FAST_ERR_OOM;
}

// Even a rank whose upload failed must participate before any peer can vote to borrow.
template<class Reduce>
KimiFastStatus agree_prepared(KimiFastStatus local, Reduce reduce) {
    const auto rc = agree_plan(true, local == KIMI_FAST_OK, reduce);
    return rc == KIMI_FAST_ERR_OOM ? KIMI_FAST_ERR_CUDA : rc;
}

struct PrefillBudget {
    uint64_t v7{}, legacy{};

    constexpr uint64_t outstanding(bool v7_ready, bool legacy_ready) const {
        return (v7_ready ? 0u : v7) + (legacy_ready ? 0u : legacy);
    }

    template<class Available>
    bool fits(bool v7_ready, bool legacy_ready, Available available) const {
        const uint64_t need = outstanding(v7_ready, legacy_ready);
        return !need || available() >= need;
    }
};

// Keep the scheduler's 16-page floor and room for the first decode token at window entry.
constexpr uint32_t min_local_kv_pages(uint32_t first, uint32_t ranks) {
    const uint32_t pages = first / page_size + 1u;
    return ((pages < 16u ? 16u : pages) + ranks - 1u) / ranks;
}

inline bool in_window(uint32_t n) { return n >= first_length && n <= capacity; }

// Only consecutive accepted slices extend a materialized prefix. Crossing the upper
// boundary retires it; the commit kernel clips stores in that last slice at capacity.
inline bool append_slice(uint32_t& valid, uint32_t start, uint32_t count) {
    if (!valid || valid != start) { valid = 0u; return false; }
    valid = count <= capacity - start ? start + count : 0u;
    return true;
}

constexpr uint64_t bytes(uint32_t layers) {
    return layers ? layers * layer_elems * 2u + (KIMI_MLA_LOCAL_MIRROR_CHECK ? 256u : 0u) : 0u;
}

// Immutable kernel argument for one page-aligned chunk. Each logical page has a distinct packed range,
// including aliases of a physical page. A partial last page contributes only committed rows.
struct FillPlan {
    uint32_t offsets[8]{}, counts[8]{};
    uint32_t gp[chunk_rows / page_size]{}, packed[chunk_rows / page_size]{};
    uint32_t peak{}, pages{}, first_page{};

    template<class Owner>
    void build(const uint32_t* table, uint32_t start_page, uint32_t rows, uint32_t world, Owner owner) {
        first_page = start_page;
        pages = (rows + page_size - 1u) / page_size;
        for (uint32_t p = 0; p < pages; ++p) {
            gp[p] = table[first_page + p];
            const uint32_t rank = owner(gp[p], first_page + p, world);
            packed[p] = counts[rank];
            const uint32_t left = rows - p * page_size;
            counts[rank] += left < page_size ? left : page_size;
        }
        for (uint32_t r = 0; r < world; ++r) {
            if (r) offsets[r] = offsets[r - 1] + counts[r - 1];
            if (counts[r] > peak) peak = counts[r];
        }
        for (uint32_t p = 0; p < pages; ++p) packed[p] += offsets[owner(gp[p], first_page + p, world)];
    }
};
}
