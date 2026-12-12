#pragma once
// remote_kv_cache.h — Remote-KV delta cache of the C=1 sharded pass (host + device, no CUDA headers required).
//
// Above 2,048 keys the C=1 pass gathers, per MLA layer and step, the KV rows (576 BF16 = 1,152 B) of the union U_t of
// the committed keys its verify rows selected, from the ranks that own them. Consecutive steps select mostly the same
// keys, and a committed row never changes while its sequence lives, so every rank keeps the rows it gathered in a
// fixed per-layer pool and a step fetches only the keys the pool does not hold.
//
//  * Key: the union's own key, owner << 40 | gp << 8 | off (gp = global page id from the page table, REPL bit
//    included). The rows behind a key are immutable for one incarnation of a sequence; the cache never outlives one
//    (Ticket below), so a reused page id can never serve an old row.
//  * Pool: kPoolRows rows per layer at gathered_kv rows kUniqueRows + layer * kPoolRows + slot, after today's unique
//    buffer [0, kUniqueRows). A row stays in the slot it was gathered into until it leaves the cache: nothing moves.
//  * State per layer: header {epoch, n, parity} and two sorted (key, slot | age << 16) arrays, read from one side and
//    written to the other each step.
//  * Plan (Plan::step, one CTA of kThreads threads; bench/test_remote_kv_cache_host.cpp runs the same steps): keys of U_t found in the
//    state are hits and keep their slot; with kSteps > 1, state entries not in U_t stay while younger than kSteps
//    (oldest dropped first, then larger keys, when the pool is full); the i-th miss in key order takes the i-th free
//    slot in ascending order. Output: the sorted miss list in the union's owner-partitioned format, each miss's pool
//    row, row_of_u (pool row of every key of U_t) and the new state. A union larger than the pool takes the identity
//    path (today's gather into [0, U)) and empties the layer.
//  * Every input of the plan is identical on all ranks (the union, the state, the epoch), and the plan has no
//    rank-local input and no order-dependent atomics, so the hit/miss split is the same everywhere.
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include "mla_local_mirror.h"  // KIMI_MLA_LOCAL_MIRROR (default 1) is read below

// Compile-time switch, on by default. make EXTRA_CXXFLAGS=-DKIMI_REMOTE_KV_CACHE=0 builds the C=1 sharded pass without
// the cache (every step gathers the whole union). Builds with and without it refuse to start together
// (StartupDigest config_flags bit 1).
#ifndef KIMI_REMOTE_KV_CACHE
#define KIMI_REMOTE_KV_CACHE 1
#endif
// Debug cross-check (requires the cache): each layer also gathers the full union the old way into separate scratch and
// compares every union row and every attention input entry with it on the device; a summary is printed after the
// first pass, every kCheckReportEvery passes and on every new mismatch. 2 = the same plus a positive control: one
// attention input row is corrupted (one bit) every kCheckCorruptEvery layer plans, and the check must report it.
#ifndef KIMI_REMOTE_KV_CACHE_CHECK
#define KIMI_REMOTE_KV_CACHE_CHECK 0
#endif
constexpr auto kRawRemoteKvCache      = (KIMI_REMOTE_KV_CACHE);
constexpr auto kRawRemoteKvCacheCheck = (KIMI_REMOTE_KV_CACHE_CHECK);
using RawRemoteKvCacheType      = std::remove_cv_t<decltype(kRawRemoteKvCache)>;
using RawRemoteKvCacheCheckType = std::remove_cv_t<decltype(kRawRemoteKvCacheCheck)>;
static_assert(std::is_integral<RawRemoteKvCacheType>::value && !std::is_same<RawRemoteKvCacheType, bool>::value,
              "KIMI_REMOTE_KV_CACHE must be the integer constant 0 or 1");
static_assert(kRawRemoteKvCache == 0 || kRawRemoteKvCache == 1, "KIMI_REMOTE_KV_CACHE must be 0 or 1");
static_assert(std::is_integral<RawRemoteKvCacheCheckType>::value &&
                  !std::is_same<RawRemoteKvCacheCheckType, bool>::value,
              "KIMI_REMOTE_KV_CACHE_CHECK must be the integer constant 0, 1 or 2");
static_assert(kRawRemoteKvCacheCheck >= 0 && kRawRemoteKvCacheCheck <= 2, "KIMI_REMOTE_KV_CACHE_CHECK must be 0, 1 or 2");
static_assert(kRawRemoteKvCacheCheck == 0 || kRawRemoteKvCache == 1,
              "KIMI_REMOTE_KV_CACHE_CHECK requires KIMI_REMOTE_KV_CACHE=1");

#if defined(__CUDACC__)
#define RKV_HD __host__ __device__ __forceinline__
#define RKV_UNROLL _Pragma("unroll")
#else
#define RKV_HD inline
#define RKV_UNROLL
#endif

namespace kimi {
namespace rkv {

constexpr bool     kEnabled    = (kRawRemoteKvCache != 0);
constexpr bool     kCheck      = (kRawRemoteKvCacheCheck != 0);
constexpr bool     kCheckCorrupt = (kRawRemoteKvCacheCheck == 2);  // positive control of the check build
constexpr uint32_t kCheckCorruptEvery = 64u;   // layer plans between two deliberate corruptions
constexpr uint32_t kCheckReportEvery  = 64u;   // passes between two summary lines
constexpr uint32_t kUniqueRows = 16u * 2048u;  // today's gathered_kv rows: CTX_V6_MAX_TREE_M * KIMI_IDX_KEEP
constexpr uint32_t kRowElems   = 576u;         // BF16 per KV row
constexpr uint32_t kRowBytes   = 1152u;
constexpr uint32_t kPoolRows   = 6144u;        // pool rows per MLA layer (24 layers: 169.9 MB)
constexpr uint32_t kSteps      = 1u;           // a row stays while one of the last kSteps unions selected it
constexpr uint32_t kThreads    = 1024u;        // plan CTA
constexpr uint32_t kOwnerSlots = 8u;           // owner offset / count arrays, as uu_owner_offs / uu_owner_cnts
constexpr uint32_t kNoSlot     = 0xFFFFFFFFu;
constexpr uint32_t kStagedBit  = 0x80000000u;  // CTX_V6_STAGED_BIT; CTX_V6_INVALID_SLOT has it set as well

// miss_meta words. [0] and [1] have the uu_meta meaning for the gather: rows, busiest owner's rows.
constexpr uint32_t kMetaRows     = 0u;
constexpr uint32_t kMetaMaxOwner = 1u;
constexpr uint32_t kMetaIdentity = 2u;  // 1: miss list = whole union into rows [0, U) (overflow), remap unchanged
constexpr uint32_t kMetaUnion    = 3u;  // |U_t|
constexpr uint32_t kMetaWords    = 8u;

struct LayerHdr {
    uint32_t epoch;   // epoch the state was written under; any other step epoch reads the state as empty
    uint32_t n;       // entries
    uint32_t parity;  // side of keys / ents holding the entries
    uint32_t pad;
};

// Check build: device counters (unsigned long long for atomicAdd). The reference rows come from a second, unchanged
// gather of the whole union into separate scratch, so no mode (hit, miss, identity) can compare a row with itself.
struct CheckCounters {
    unsigned long long entries;           // attention input entries checked (committed, staged and invalid)
    unsigned long long entry_mismatches;  // entries whose row (or untouched value) differs from the reference
    unsigned long long rows;              // union rows compared with the reference
    unsigned long long row_mismatches;    // union rows that differ
    unsigned long long hit_rows;          // union rows served from the pool without a transfer
    unsigned long long gathered_rows;     // union rows gathered (misses, or the whole union on the identity path)
    unsigned long long layer_plans;       // layer plans checked
    unsigned long long identity;          // layer plans that took the identity path
    unsigned long long injected;          // deliberate corruptions (KIMI_REMOTE_KV_CACHE_CHECK=2)
    unsigned long long first_key;         // first mismatching union row: key, layer, gathered_kv row
    uint32_t           first_layer;
    uint32_t           first_row;
};

// Check build: classification of one attention input entry (v before the translation, t after it).
constexpr uint32_t kCheckEntryOk      = 0u;  // staged / invalid entry left unchanged
constexpr uint32_t kCheckEntryBad     = 1u;  // changed staged entry, or a committed entry outside its rows
constexpr uint32_t kCheckEntryCompare = 2u;  // committed: row t must equal reference row v
RKV_HD uint32_t check_entry(uint32_t v, uint32_t t, uint32_t union_rows, bool identity, uint32_t pool_lo) {
    if ((v & kStagedBit) != 0u || v >= union_rows) return (t == v) ? kCheckEntryOk : kCheckEntryBad;
    if (identity) return (t == v) ? kCheckEntryCompare : kCheckEntryBad;
    return (t >= pool_lo && t < pool_lo + kPoolRows) ? kCheckEntryCompare : kCheckEntryBad;
}

// Check build: gathered_kv row the attention reads for union row u (cache path: its pool row; identity: row u).
RKV_HD uint32_t check_union_row(uint32_t u, bool identity, const uint32_t* row_of_u) {
    return identity ? u : row_of_u[u];
}

RKV_HD uint32_t entry_slot(uint32_t e) { return e & 0xFFFFu; }
RKV_HD uint32_t entry_age(uint32_t e) { return e >> 16u; }
RKV_HD uint32_t make_entry(uint32_t slot, uint32_t age) { return slot | (age << 16u); }
RKV_HD uint32_t key_owner(uint64_t key) { return uint32_t(key >> 40u) & 0xFFu; }

// A remap entry of uu_remap_rows_kernel: index into U_t for a committed key, STAGED_BIT | node or INVALID otherwise.
RKV_HD uint32_t translate_slot(uint32_t v, uint32_t union_rows, const uint32_t* row_of_u) {
    return ((v & kStagedBit) != 0u || v >= union_rows) ? v : row_of_u[v];
}

RKV_HD uint32_t lower_bound_u64(const uint64_t* v, uint32_t n, uint64_t key) {
    uint32_t lo = 0u, hi = n;
    while (lo < hi) {
        const uint32_t mid = (lo + hi) >> 1u;
        if (v[mid] < key) lo = mid + 1u;
        else hi = mid;
    }
    return lo;
}

RKV_HD uint32_t popc32(uint32_t x) {
#if defined(__CUDA_ARCH__)
    return uint32_t(__popc(x));
#else
    return uint32_t(__builtin_popcount(x));
#endif
}

RKV_HD uint32_t ctz32(uint32_t x) {
#if defined(__CUDA_ARCH__)
    return uint32_t(__ffs(int(x)) - 1);
#else
    return uint32_t(__builtin_ctz(x));
#endif
}

RKV_HD void atomic_or_u32(uint32_t* p, uint32_t v) {
#if defined(__CUDA_ARCH__)
    atomicOr(p, v);
#else
    *p |= v;
#endif
}

RKV_HD void atomic_add_u32(uint32_t* p, uint32_t v) {
#if defined(__CUDA_ARCH__)
    atomicAdd(p, v);
#else
    *p += v;
#endif
}

// Hit rows were gathered in earlier steps and are no longer in L2: start loading them while the gather waits.
RKV_HD void prefetch_row(const void* kv_base, uint32_t row) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if (kv_base == nullptr) return;
    const char* p = static_cast<const char*>(kv_base) + uint64_t(row) * kRowBytes;
RKV_UNROLL
    for (uint32_t b = 0u; b < kRowBytes; b += 128u) {
        asm volatile("prefetch.global.L2::evict_normal [%0];" ::"l"(p + b));
    }
#else
    (void)kv_base;
    (void)row;
#endif
}

// One layer's plan inputs and outputs (device pointers on the GPU, host arrays in the host model).
struct PlanArgs {
    const uint64_t* u_keys;     // [U] sorted union (uu_unique_keys)
    const uint32_t* uu_meta;    // [0] = U, [1] = busiest owner's union rows
    const uint32_t* uu_offs;    // [8] owner offsets of the union
    const uint32_t* uu_cnts;    // [8] owner counts of the union
    const uint32_t* epoch;      // step epoch (BatchStepGpuMeta::c1_kv_epoch)
    LayerHdr*       hdr;        // this layer's header
    uint64_t*       keys;       // [2][P] this layer's sorted keys
    uint32_t*       ents;       // [2][P] slot | age << 16
    uint64_t*       miss_keys;  // [kUniqueRows] keys to gather, sorted (owner-partitioned)
    uint32_t*       miss_rows;  // [kUniqueRows] gathered_kv row of each miss
    uint32_t*       miss_offs;  // [8]
    uint32_t*       miss_cnts;  // [8]
    uint32_t*       miss_meta;  // [kMetaWords]
    uint32_t*       row_of_u;   // [P] gathered_kv row of every key of U_t (cache path)
    uint32_t*       kept_prefix;  // [P + 1] kept state entries before each state index (kSteps > 1)
    const void*     kv_base;    // gathered_kv (L2 prefetch of hit rows), may be null
    uint32_t        row_base;   // gathered_kv row of this layer's slot 0
    uint32_t        world;
};

template <uint32_t K, uint32_t P>
struct Plan {
    static_assert(K >= 1u && K < 0xFFFFu, "kSteps must be in [1, 65534]");
    static_assert(P % kThreads == 0u && P % 32u == 0u && P <= 0xFFFFu, "pool rows: a multiple of the CTA size");
    static constexpr uint32_t C = P / kThreads;  // union / state entries per thread (contiguous chunks)
    static constexpr uint32_t W = P / 32u;       // slot bitmap words
    static constexpr uint32_t R = 4u;  // scan rows: misses, free slots, cut-bucket ranks (K > 1), kept (K > 1)
    static constexpr uint32_t kNoRow = R;
    static_assert(W <= kThreads && kThreads == 32u * 32u, "block scan: 32 groups of 32 threads");

    struct Shared {
        uint32_t bitmap[W];  // used slots (hits, kept entries)
        uint32_t scan[R][kThreads];
        uint32_t tot[R][32];
        uint32_t total[R];
        uint32_t own_cnt[kOwnerSlots];
        uint32_t age_cnt[K + 1u];
        uint32_t cut_age;   // kept: age < cut_age, and the first cut_keep (key order) of age == cut_age
        uint32_t cut_keep;
    };

    struct Thread {
        uint32_t U, n_prev, par, epoch;
        bool     overflow;
        uint32_t un;          // union chunk [tid * C, + un)
        uint32_t n_miss;
        uint32_t slot[C];     // hit slot or kNoSlot
        uint32_t lb[C];       // first state index with key >= the union key (K > 1)
        uint32_t jn;          // state chunk [tid * C, + jn) (K > 1)
        uint32_t ulb[C];      // first union index with key >= the state key (K > 1)
        uint32_t age[C];      // age after this step of a state entry that may stay, else kNoSlot (K > 1)
        uint32_t keep;        // bit i: state chunk entry i stays (K > 1)
    };

    static constexpr uint32_t kNumSteps = 13u;

    // Steps 2, 3, 6 and 10 exist only for kSteps > 1; the kernel skips them (and their barrier) otherwise.
    static constexpr RKV_HD bool step_used(uint32_t s) {
        return K > 1u || (s != 2u && s != 3u && s != 6u && s != 10u);
    }

    static RKV_HD uint32_t excl(const Shared& sh, uint32_t row, uint32_t i) {
        return sh.scan[row][i] + sh.tot[row][i >> 5u];
    }

    // Exclusive scan, first level: threads [32 * j, 32 * j + 32) scan row rows[j] in groups of 32 entries.
    static RKV_HD void scan_groups(uint32_t tid, Shared& sh, uint32_t row_a, uint32_t row_b) {
        const uint32_t sel = tid >> 5u, g = tid & 31u;
        const uint32_t row = (sel == 0u) ? row_a : ((sel == 1u) ? row_b : kNoRow);
        if (row >= R) return;
        uint32_t* v = sh.scan[row] + g * 32u;
        uint32_t s = 0u;
        for (uint32_t k = 0u; k < 32u; k++) {
            const uint32_t x = v[k];
            v[k] = s;
            s += x;
        }
        sh.tot[row][g] = s;
    }

    // Second level: thread 0 scans row_a's group totals, thread 32 row_b's.
    static RKV_HD void scan_totals(uint32_t tid, Shared& sh, uint32_t row_a, uint32_t row_b) {
        const uint32_t row = (tid == 0u) ? row_a : ((tid == 32u) ? row_b : kNoRow);
        if (row >= R) return;
        uint32_t s = 0u;
        for (uint32_t g = 0u; g < 32u; g++) {
            const uint32_t x = sh.tot[row][g];
            sh.tot[row][g] = s;
            s += x;
        }
        sh.total[row] = s;
    }

    // Slot of the r-th free slot in ascending order (r < number of free slots).
    static RKV_HD uint32_t free_slot(const Shared& sh, uint32_t r) {
        uint32_t lo = 0u, hi = W - 1u;  // last word whose free-slot prefix is <= r
        while (lo < hi) {
            const uint32_t mid = (lo + hi + 1u) >> 1u;
            if (excl(sh, 1u, mid) <= r) lo = mid;
            else hi = mid - 1u;
        }
        uint32_t m = ~sh.bitmap[lo];
        for (uint32_t n = r - excl(sh, 1u, lo); n > 0u; n--) m &= m - 1u;
        return lo * 32u + ctz32(m);
    }

    static RKV_HD void setup(uint32_t tid, const PlanArgs& a, Shared& sh, Thread& th) {
        th.U = a.uu_meta[0];
        if (th.U > kUniqueRows) th.U = kUniqueRows;
        th.epoch = *a.epoch;
        const uint32_t h_epoch = a.hdr->epoch, h_n = a.hdr->n;
        th.n_prev   = (h_epoch == th.epoch) ? ((h_n < P) ? h_n : P) : 0u;
        th.par      = a.hdr->parity & 1u;
        th.overflow = th.U > P;
        th.un = th.jn = th.n_miss = th.keep = 0u;
        if (tid < W) sh.bitmap[tid] = 0u;
        if (tid < kOwnerSlots) sh.own_cnt[tid] = 0u;
        if (tid <= K) sh.age_cnt[tid] = 0u;
    }

    // Identity path: the whole union is gathered into rows [0, U) as today; the layer's state is emptied at the end.
    static RKV_HD void copy_union(uint32_t tid, const PlanArgs& a, Thread& th) {
        for (uint32_t i = tid; i < th.U; i += kThreads) {
            a.miss_keys[i] = a.u_keys[i];
            a.miss_rows[i] = i;
        }
        if (tid < kOwnerSlots) {
            a.miss_offs[tid] = a.uu_offs[tid];
            a.miss_cnts[tid] = a.uu_cnts[tid];
        }
    }

    static RKV_HD void classify_union(uint32_t tid, const PlanArgs& a, Shared& sh, Thread& th) {
        const uint64_t* pk = a.keys + uint64_t(th.par) * P;
        const uint32_t* pe = a.ents + uint64_t(th.par) * P;
        const uint32_t u0 = tid * C;
        th.un = (th.U > u0) ? ((th.U - u0 < C) ? (th.U - u0) : C) : 0u;
        uint32_t j = (th.un > 0u) ? lower_bound_u64(pk, th.n_prev, a.u_keys[u0]) : 0u;
RKV_UNROLL
        for (uint32_t i = 0u; i < C; i++) {
            if (i >= th.un) break;
            const uint64_t key = a.u_keys[u0 + i];
            while (j < th.n_prev && pk[j] < key) j++;
            th.lb[i] = j;
            const uint32_t s = (j < th.n_prev && pk[j] == key) ? entry_slot(pe[j]) : kNoSlot;
            if (s < P) {
                th.slot[i] = s;
                atomic_or_u32(&sh.bitmap[s >> 5u], 1u << (s & 31u));
            } else {
                th.slot[i] = kNoSlot;
                th.n_miss++;
            }
        }
        sh.scan[0][tid] = th.n_miss;
    }

    // kSteps > 1: state entries not in U_t whose age stays below K may stay; count them per age.
    static RKV_HD void classify_state(uint32_t tid, const PlanArgs& a, Shared& sh, Thread& th) {
        const uint64_t* pk = a.keys + uint64_t(th.par) * P;
        const uint32_t* pe = a.ents + uint64_t(th.par) * P;
        const uint32_t j0 = tid * C;
        th.jn = (th.n_prev > j0) ? ((th.n_prev - j0 < C) ? (th.n_prev - j0) : C) : 0u;
        uint32_t k = (th.jn > 0u) ? lower_bound_u64(a.u_keys, th.U, pk[j0]) : 0u;
RKV_UNROLL
        for (uint32_t i = 0u; i < C; i++) {
            if (i >= th.jn) break;
            const uint64_t key = pk[j0 + i];
            while (k < th.U && a.u_keys[k] < key) k++;
            th.ulb[i] = k;
            const bool in_u = (k < th.U && a.u_keys[k] == key);
            const uint32_t age = entry_age(pe[j0 + i]) + 1u;
            if (!in_u && age < K && entry_slot(pe[j0 + i]) < P) {
                th.age[i] = age;
                atomic_add_u32(&sh.age_cnt[age], 1u);
            } else {
                th.age[i] = kNoSlot;
            }
        }
    }

    // kSteps > 1, thread 0: room for P - U kept entries; younger first.
    static RKV_HD void choose_cut(Shared& sh, const Thread& th) {
        const uint32_t room = P - th.U;
        uint32_t run = 0u;
        sh.cut_age  = K;
        sh.cut_keep = 0u;
        for (uint32_t age = 1u; age < K; age++) {
            if (run + sh.age_cnt[age] > room) {
                sh.cut_age  = age;
                sh.cut_keep = room - run;
                return;
            }
            run += sh.age_cnt[age];
        }
    }

    static RKV_HD void count_cut_bucket(uint32_t tid, Shared& sh, const Thread& th) {
        uint32_t c = 0u;
RKV_UNROLL
        for (uint32_t i = 0u; i < C; i++) {
            if (i < th.jn && th.age[i] == sh.cut_age) c++;
        }
        sh.scan[2][tid] = c;
    }

    static RKV_HD void decide_keep(uint32_t tid, const PlanArgs& a, Shared& sh, Thread& th) {
        const uint32_t* pe = a.ents + uint64_t(th.par) * P;
        uint32_t rank = excl(sh, 2u, tid), kept = 0u;
RKV_UNROLL
        for (uint32_t i = 0u; i < C; i++) {
            if (i >= th.jn || th.age[i] == kNoSlot) continue;
            const uint32_t age = th.age[i];
            const bool keep = age < sh.cut_age || (age == sh.cut_age && rank < sh.cut_keep);
            if (age == sh.cut_age) rank++;
            if (!keep) continue;
            const uint32_t s = entry_slot(pe[tid * C + i]);
            th.keep |= 1u << i;
            atomic_or_u32(&sh.bitmap[s >> 5u], 1u << (s & 31u));
            kept++;
        }
        sh.scan[3][tid] = kept;
    }

    static RKV_HD void write_kept_prefix(uint32_t tid, const PlanArgs& a, const Shared& sh, const Thread& th) {
        uint32_t base = excl(sh, 3u, tid);
RKV_UNROLL
        for (uint32_t i = 0u; i < C; i++) {
            if (i >= th.jn) break;
            a.kept_prefix[tid * C + i] = base;
            if ((th.keep >> i) & 1u) base++;
        }
        if (tid == 0u) a.kept_prefix[th.n_prev] = sh.total[3];
    }

    // Misses take free slots; every union key gets its row; the new state is written in key order.
    static RKV_HD void emit(uint32_t tid, const PlanArgs& a, Shared& sh, const Thread& th) {
        const uint64_t* pk = a.keys + uint64_t(th.par) * P;
        const uint32_t* pe = a.ents + uint64_t(th.par) * P;
        uint64_t* nk = a.keys + uint64_t(th.par ^ 1u) * P;
        uint32_t* ne = a.ents + uint64_t(th.par ^ 1u) * P;
        const uint32_t u0 = tid * C;
        uint32_t r = excl(sh, 0u, tid);
RKV_UNROLL
        for (uint32_t i = 0u; i < C; i++) {
            if (i >= th.un) break;
            const uint64_t key = a.u_keys[u0 + i];
            uint32_t s = th.slot[i];
            if (s == kNoSlot) {
                s = free_slot(sh, r);
                a.miss_keys[r] = key;
                a.miss_rows[r] = a.row_base + s;
                atomic_add_u32(&sh.own_cnt[key_owner(key) & (kOwnerSlots - 1u)], 1u);
                r++;
            } else {
                prefetch_row(a.kv_base, a.row_base + s);
            }
            a.row_of_u[u0 + i] = a.row_base + s;
            const uint32_t pos = u0 + i + ((K > 1u) ? a.kept_prefix[th.lb[i]] : 0u);
            nk[pos] = key;
            ne[pos] = make_entry(s, 0u);
        }
        if (K > 1u) {
RKV_UNROLL
            for (uint32_t i = 0u; i < C; i++) {
                if (i >= th.jn) break;
                if (((th.keep >> i) & 1u) == 0u) continue;
                const uint32_t j   = tid * C + i;
                const uint32_t pos = a.kept_prefix[j] + th.ulb[i];
                nk[pos] = pk[j];
                ne[pos] = make_entry(entry_slot(pe[j]), th.age[i]);
            }
        }
    }

    static RKV_HD void finish(uint32_t tid, const PlanArgs& a, const Shared& sh, const Thread& th) {
        if (tid != 0u) return;
        if (th.overflow) {
            a.miss_meta[kMetaRows]     = th.U;
            a.miss_meta[kMetaMaxOwner] = a.uu_meta[1];
            a.miss_meta[kMetaIdentity] = 1u;
            a.miss_meta[kMetaUnion]    = th.U;
            a.hdr->n      = 0u;
            a.hdr->parity = th.par;
            a.hdr->epoch  = th.epoch;
            return;
        }
        const uint32_t n_miss = sh.total[0];
        uint32_t off = 0u, max_own = 0u;
        for (uint32_t r = 0u; r < kOwnerSlots; r++) {
            const uint32_t c = (r < a.world) ? sh.own_cnt[r] : 0u;
            a.miss_offs[r] = (c > 0u) ? off : n_miss;
            a.miss_cnts[r] = c;
            off += c;
            if (c > max_own) max_own = c;
        }
        a.miss_meta[kMetaRows]     = n_miss;
        a.miss_meta[kMetaMaxOwner] = max_own;
        a.miss_meta[kMetaIdentity] = 0u;
        a.miss_meta[kMetaUnion]    = th.U;
        a.hdr->n      = th.U + ((K > 1u) ? sh.total[3] : 0u);
        a.hdr->parity = th.par ^ 1u;
        a.hdr->epoch  = th.epoch;
    }

    // Step s of the plan for thread tid; the caller places a CTA barrier after every used step.
    static RKV_HD void step(uint32_t s, uint32_t tid, const PlanArgs& a, Shared& sh, Thread& th) {
        if (s == 0u) {
            setup(tid, a, sh, th);
            return;
        }
        if (s == kNumSteps - 1u) {
            finish(tid, a, sh, th);
            return;
        }
        if (th.overflow) {
            if (s == 1u) copy_union(tid, a, th);
            return;
        }
        switch (s) {
            case 1u:
                classify_union(tid, a, sh, th);
                if (K > 1u) classify_state(tid, a, sh, th);
                break;
            case 2u: if (tid == 0u) choose_cut(sh, th); break;
            case 3u: count_cut_bucket(tid, sh, th); break;
            case 4u: scan_groups(tid, sh, 0u, (K > 1u) ? 2u : kNoRow); break;
            case 5u: scan_totals(tid, sh, 0u, (K > 1u) ? 2u : kNoRow); break;
            case 6u: decide_keep(tid, a, sh, th); break;
            case 7u: sh.scan[1][tid] = (tid < W) ? (32u - popc32(sh.bitmap[tid])) : 0u; break;
            case 8u: scan_groups(tid, sh, 1u, (K > 1u) ? 3u : kNoRow); break;
            case 9u: scan_totals(tid, sh, 1u, (K > 1u) ? 3u : kNoRow); break;
            case 10u: write_kept_prefix(tid, a, sh, th); break;
            case 11u: emit(tid, a, sh, th); break;
            default: break;
        }
    }
};

using EnginePlan = Plan<kSteps, kPoolRows>;

// ---------------------------------------------------------------------------------------------------------------
// Arena view: where the cache lives inside the batch arena (BatchExecArena::alloc). The pool rows are part of
// gathered_kv; everything else is one block placed after the arena's other buffers.
// ---------------------------------------------------------------------------------------------------------------
inline size_t align256(size_t n) { return (n + 255u) & ~size_t(255u); }

struct ArenaView {
    uint32_t       layers     = 0u;           // 0: no pool, the C=1 pass uses today's gather
    uint32_t       rows_total = kUniqueRows;  // gathered_kv rows (the attention kernel's bound)
    LayerHdr*      hdr        = nullptr;      // [layers]
    uint64_t*      keys       = nullptr;      // [layers][2][kPoolRows]
    uint32_t*      ents       = nullptr;      // [layers][2][kPoolRows]
    uint64_t*      miss_keys  = nullptr;      // [kUniqueRows]
    uint32_t*      miss_rows  = nullptr;      // [kUniqueRows]
    uint32_t*      miss_offs  = nullptr;      // [kOwnerSlots]
    uint32_t*      miss_cnts  = nullptr;      // [kOwnerSlots]
    uint32_t*      miss_meta  = nullptr;      // [kMetaWords]
    uint32_t*      row_of_u   = nullptr;      // [kPoolRows]
    uint32_t*      kept_prefix = nullptr;     // [kPoolRows + 1]
    CheckCounters* check       = nullptr;     // check build only
    uint32_t*      check_remap = nullptr;     // check build only: [kUniqueRows] remap before translation
    void*          check_ref   = nullptr;     // check build only: [kUniqueRows] reference rows (kRowBytes each)

    static uint64_t pool_bytes(uint32_t n_layers) { return uint64_t(n_layers) * kPoolRows * kRowBytes; }

    static size_t state_bytes(uint32_t n_layers) {
        if (n_layers == 0u) return 0u;
        size_t b = align256(n_layers * sizeof(LayerHdr));
        b += align256(size_t(n_layers) * 2u * kPoolRows * sizeof(uint64_t));
        b += align256(size_t(n_layers) * 2u * kPoolRows * sizeof(uint32_t));
        b += align256(size_t(kUniqueRows) * sizeof(uint64_t)) + align256(size_t(kUniqueRows) * sizeof(uint32_t));
        b += 3u * align256(kMetaWords * sizeof(uint32_t));
        b += align256(kPoolRows * sizeof(uint32_t)) + align256((kPoolRows + 1u) * sizeof(uint32_t));
        if (kCheck) {
            b += align256(sizeof(CheckCounters)) + align256(size_t(kUniqueRows) * sizeof(uint32_t)) +
                 align256(size_t(kUniqueRows) * kRowBytes);
        }
        return b;
    }

    // Lays the state block out at `base` (state_bytes(n_layers) bytes, 256-B aligned).
    void bind(void* base, uint32_t n_layers) {
        *this = ArenaView{};
        if (n_layers == 0u || base == nullptr) return;
        unsigned char* p = static_cast<unsigned char*>(base);
        size_t off = 0u;
        auto take = [&](size_t n) {
            void* r = p + off;
            off += align256(n);
            return r;
        };
        layers      = n_layers;
        rows_total  = kUniqueRows + n_layers * kPoolRows;
        hdr         = static_cast<LayerHdr*>(take(n_layers * sizeof(LayerHdr)));
        keys        = static_cast<uint64_t*>(take(size_t(n_layers) * 2u * kPoolRows * sizeof(uint64_t)));
        ents        = static_cast<uint32_t*>(take(size_t(n_layers) * 2u * kPoolRows * sizeof(uint32_t)));
        miss_keys   = static_cast<uint64_t*>(take(size_t(kUniqueRows) * sizeof(uint64_t)));
        miss_rows   = static_cast<uint32_t*>(take(size_t(kUniqueRows) * sizeof(uint32_t)));
        miss_offs   = static_cast<uint32_t*>(take(kMetaWords * sizeof(uint32_t)));
        miss_cnts   = static_cast<uint32_t*>(take(kMetaWords * sizeof(uint32_t)));
        miss_meta   = static_cast<uint32_t*>(take(kMetaWords * sizeof(uint32_t)));
        row_of_u    = static_cast<uint32_t*>(take(kPoolRows * sizeof(uint32_t)));
        kept_prefix = static_cast<uint32_t*>(take((kPoolRows + 1u) * sizeof(uint32_t)));
        if (kCheck) {
            check       = static_cast<CheckCounters*>(take(sizeof(CheckCounters)));
            check_remap = static_cast<uint32_t*>(take(size_t(kUniqueRows) * sizeof(uint32_t)));
            check_ref   = take(size_t(kUniqueRows) * kRowBytes);
        }
    }

    // Bytes the cache adds to a batch arena of `n_layers` MLA layers (RAM plan).
    static uint64_t arena_bytes(uint32_t n_layers) { return pool_bytes(n_layers) + state_bytes(n_layers); }

    PlanArgs plan_args(uint32_t layer, const uint64_t* u_keys, const uint32_t* uu_meta, const uint32_t* uu_offs,
                       const uint32_t* uu_cnts, const uint32_t* epoch, const void* kv_base, uint32_t world) const {
        PlanArgs a{};
        a.u_keys      = u_keys;
        a.uu_meta     = uu_meta;
        a.uu_offs     = uu_offs;
        a.uu_cnts     = uu_cnts;
        a.epoch       = epoch;
        a.hdr         = hdr + layer;
        a.keys        = keys + uint64_t(layer) * 2u * kPoolRows;
        a.ents        = ents + uint64_t(layer) * 2u * kPoolRows;
        a.miss_keys   = miss_keys;
        a.miss_rows   = miss_rows;
        a.miss_offs   = miss_offs;
        a.miss_cnts   = miss_cnts;
        a.miss_meta   = miss_meta;
        a.row_of_u    = row_of_u;
        a.kept_prefix = kept_prefix;
        a.kv_base     = kv_base;
        a.row_base    = kUniqueRows + layer * kPoolRows;
        a.world       = world;
        return a;
    }
};

// ---------------------------------------------------------------------------------------------------------------
// Host ticket: decides, identically on every rank, when the device state may be continued. A step continues it only
// if it is a C=1 decode step of the sequence the state was built for and nothing touched the single-sequence working
// state (KimiEngine::c1_work_gen) since that sequence's previous successful step that ran the sharded pass. Every
// other case moves the epoch, which empties every layer at its next plan. Release drops the ticket: a released
// sequence id and its pages can come back with other rows.
// ---------------------------------------------------------------------------------------------------------------
struct Ticket {
    uint32_t epoch    = 1u;           // never 0: a zeroed layer header never matches
    uint32_t sid      = 0xFFFFFFFFu;  // sequence the epoch belongs to
    uint64_t work_gen = 0u;           // c1_work_gen at the end of the last step that continued the epoch
    bool     valid    = false;        // the epoch may be continued by the next C=1 decode step of sid
    bool     open     = false;        // inside a C=1 decode step of sid
    bool     pass_ran = false;        // that step launched the sharded pass for sid
    bool     launched = false;        // the current step launched a sharded pass (its collectives ran)

    void next_epoch() { epoch = (epoch == 0xFFFFFFFFu) ? 1u : epoch + 1u; }

    bool continues(uint32_t s, uint64_t gen) const { return valid && sid == s && work_gen == gen; }

    // Start of a C=1 decode step, before the step touches anything.
    void begin_step(uint32_t s, uint64_t gen) {
        if (!continues(s, gen)) {
            next_epoch();
            sid = s;
        }
        valid    = false;
        open     = true;
        pass_ran = false;
        launched = false;
    }

    // Every sharded pass asks for the epoch to upload; a pass outside an open step of its sequence starts cold.
    uint32_t pass_epoch(uint32_t s) {
        if (!open || sid != s) {
            next_epoch();
            sid   = s;
            open  = false;
            valid = false;
        }
        return epoch;
    }

    void pass_launched() {
        pass_ran = open;
        launched = true;
    }

    // End of the C=1 decode step; gen = c1_work_gen after the step's own writes. Every step starts invalid on every
    // rank (begin_step) and becomes valid only here, on success. Returns true when the step failed after its sharded
    // pass was launched: the failure may be local to this rank while the others succeed, so the caller must stop the
    // mesh (as fail_c1_post_verify does) and no later step can plan from tickets that differ between ranks.
    bool end_step(bool ok, uint64_t gen) {
        const bool stop = !ok && launched;
        valid    = ok && open && pass_ran;
        work_gen = gen;
        open     = false;
        pass_ran = false;
        launched = false;
        return stop;
    }

    void release(uint32_t s) {
        if (sid == s) valid = false;
    }
};

// A partial-only build needs the post-launch failure fence without a cache epoch.
struct LaunchFence {
    bool launched = false;
    void begin_step(uint32_t, uint64_t) { launched = false; }
    bool end_step(bool ok, uint64_t) {
        const bool stop = launched && !ok;
        launched = false;
        return stop;
    }
};

#if KIMI_MLA_LOCAL_MIRROR
// The local MLA mirror (mla_local_mirror.h) keys its contents on the ticket's sequence and work generation.
using C1PassState = Ticket;
#else
using C1PassState = std::conditional_t<kEnabled, Ticket, LaunchFence>;
#endif

// Ends the ticket's step on every path out of a C=1 decode step (a failure or an exception leaves it invalid) and
// stops peers on any fatal exit, even if they reached the first vote ahead of this rank.
template<typename State>
class TicketStep {
public:
    using StopFn = void (*)(void*);
    TicketStep(State& t, uint32_t sid, const uint64_t* gen, StopFn stop, void* ctx)
        : t_(t), gen_(gen), stop_(stop), ctx_(ctx) {
        t_.begin_step(sid, *gen_);
    }
    TicketStep(const TicketStep&) = delete;
    TicketStep& operator=(const TicketStep&) = delete;
    ~TicketStep() {
        if (!done_) end(false, false);
    }
    void finish(bool ok, bool admission = false) { end(ok, admission); }

private:
    void end(bool ok, bool admission) {
        done_ = true;
        const bool failed_after_launch = t_.end_step(ok, *gen_);
        if ((!ok && !admission) || failed_after_launch) {
            if (stop_) stop_(ctx_);
        }
    }
    State&          t_;
    const uint64_t* gen_;
    StopFn          stop_;
    void*           ctx_;
    bool            done_ = false;
};

// Wire bytes per rank of one layer's gather: every round is padded to the busiest owner, and each rank sends its round
// to world - 1 peers, so the rows per rank are max_owner * (world - 1) (the overlap probe's "padded per rank").
inline uint64_t padded_wire_bytes(uint32_t max_owner_rows, uint32_t world) {
    return uint64_t(max_owner_rows) * kRowBytes * (world > 0u ? world - 1u : 0u);
}

}  // namespace rkv
}  // namespace kimi

#undef RKV_HD
#undef RKV_UNROLL
