// seq_pool.cpp — Strict Ownership Separation (SequencePool, Shared ExecutionArena,
// Refcounted 4M-7M KV Page Pool, Generation-Safe KDA Slab Pool, Explicit Admission
// Controller, and Independent Per-Sequence Philox4x32 RNG).
#include "sched_internal.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <new>

namespace {

static constexpr uint32_t PHILOX_M0 = 0xD2511F53u;
static constexpr uint32_t PHILOX_M1 = 0xCD9E8D57u;
static constexpr uint32_t PHILOX_W0 = 0x9E3779B9u;
static constexpr uint32_t PHILOX_W1 = 0xBB67AE85u;

static inline void philox4x32_10(uint32_t ctr[4], uint32_t key[2]) {
    for (int r = 0; r < 10; r++) {
        uint64_t p0 = uint64_t(PHILOX_M0) * uint64_t(ctr[0]);
        uint64_t p1 = uint64_t(PHILOX_M1) * uint64_t(ctr[2]);
        uint32_t n0 = static_cast<uint32_t>(p1 >> 32) ^ ctr[1] ^ key[0];
        uint32_t n1 = static_cast<uint32_t>(p1);
        uint32_t n2 = static_cast<uint32_t>(p0 >> 32) ^ ctr[3] ^ key[1];
        uint32_t n3 = static_cast<uint32_t>(p0);
        ctr[0] = n0; ctr[1] = n1; ctr[2] = n2; ctr[3] = n3;
        key[0] += PHILOX_W0;
        key[1] += PHILOX_W1;
    }
}

static inline uint64_t add_u64_sat(uint64_t a, uint64_t b) {
    return (a > std::numeric_limits<uint64_t>::max() - b)
               ? std::numeric_limits<uint64_t>::max()
               : (a + b);
}

static inline uint64_t mul_u64_sat(uint64_t a, uint64_t b) {
    if (a == 0ull || b == 0ull) return 0ull;
    return (a > std::numeric_limits<uint64_t>::max() / b)
               ? std::numeric_limits<uint64_t>::max()
               : (a * b);
}

}  // namespace

uint64_t SchedEngine::poll_completed_gpu_events() {
    uint64_t max_finished = 0ull;
    uint64_t min_pending  = std::numeric_limits<uint64_t>::max();
    size_t n = pending_events.size();
    for (size_t i = 0; i < n; i++) {
        kimi::sched::PendingEpochEvent pe = pending_events.front();
        pending_events.pop_front();
        cudaError_t q = cudaEventQuery(pe.event);
        if (q == cudaSuccess) {
            cudaEventDestroy(pe.event);
            if (pe.epoch > max_finished) max_finished = pe.epoch;
        } else {
            if (pe.epoch < min_pending) min_pending = pe.epoch;
            pending_events.push_back(pe);
        }
    }
    if (max_finished > 0ull) {
        uint64_t adv = max_finished;
        if (min_pending != std::numeric_limits<uint64_t>::max() && adv >= min_pending) {
            adv = (min_pending > 0ull) ? (min_pending - 1ull) : 0ull;
        }
        if (adv > completed_epoch) completed_epoch = adv;
    }
    return min_pending;
}

uint64_t SchedEngine::safe_reclaim_epoch(uint64_t requested_epoch) {
    if (lockstep_reclaim != 0u) {
        // Multi-rank lockstep mode: never advance completed_epoch via async cudaEventQuery().
        // Only explicit synchronized reclaim_explicit() calls advance completed_epoch.
        return completed_epoch;
    }
    uint64_t min_pending = poll_completed_gpu_events();
    uint64_t target = std::max(completed_epoch, requested_epoch);
    if (min_pending != std::numeric_limits<uint64_t>::max() && target >= min_pending) {
        target = (min_pending > 0ull) ? (min_pending - 1ull) : 0ull;
    }
    if (target > completed_epoch) completed_epoch = target;
    return target;
}

uint32_t SchedEngine::reclaim_all(uint64_t requested_epoch) {
    uint64_t safe_ep = safe_reclaim_epoch(requested_epoch);
    uint32_t reclaimed = kda_pool.reclaim(safe_ep);
    reclaimed += kv_pool.reclaim(safe_ep);
    for (auto& s : seqs) {
        if (s.state == SCHED_SEQ_RETIRED && s.retire_epoch <= safe_ep) {
            s.retire_epoch = 0ull;
            s.state = SCHED_SEQ_FREE;
            reclaimed++;
        }
    }
    return reclaimed;
}

uint32_t SchedEngine::reclaim_explicit(uint64_t requested_epoch) {
    if (lockstep_reclaim == 0u) {
        return reclaim_all(requested_epoch);
    }
    // Deterministically synchronize & destroy every pending GPU event with epoch <= capped_req
    // so every rank advances completed_epoch identically and reclaims retired pools in identical order.
    const uint64_t capped_req = std::min<uint64_t>(requested_epoch, current_epoch);
    uint64_t min_pending = std::numeric_limits<uint64_t>::max();
    size_t n = pending_events.size();
    for (size_t i = 0; i < n; i++) {
        kimi::sched::PendingEpochEvent pe = pending_events.front();
        pending_events.pop_front();
        if (pe.epoch <= capped_req && cudaEventSynchronize(pe.event) == cudaSuccess) {
            cudaEventDestroy(pe.event);
        } else {
            // A failed wait is an error, not unfinished work: this rank would keep retired what its peers reuse.
            if (pe.epoch <= capped_req) note_fault(SCHED_ERR_CUDA);
            if (pe.epoch < min_pending) min_pending = pe.epoch;
            pending_events.push_back(pe);
        }
    }
    uint64_t target = std::max(completed_epoch, capped_req);
    if (min_pending != std::numeric_limits<uint64_t>::max() && target >= min_pending) {
        target = (min_pending > 0ull) ? (min_pending - 1ull) : 0ull;
    }
    if (target > completed_epoch) completed_epoch = target;
    uint32_t reclaimed = kda_pool.reclaim(completed_epoch);
    reclaimed += kv_pool.reclaim(completed_epoch);
    for (auto& s : seqs) {
        if (s.state == SCHED_SEQ_RETIRED && s.retire_epoch <= completed_epoch) {
            s.retire_epoch = 0ull;
            s.state = SCHED_SEQ_FREE;
            reclaimed++;
        }
    }
    return reclaimed;
}

SchedStatus SchedEngine::record_epoch_event(uint64_t epoch, cudaStream_t stream) {
    if (!cfg.allocate_gpu_slabs) return SCHED_OK;
    cudaEvent_t ev = nullptr;
    if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) {
        return SCHED_ERR_CUDA;
    }
    if (cudaEventRecord(ev, stream) != cudaSuccess) {
        cudaEventDestroy(ev);
        return SCHED_ERR_CUDA;
    }
    try {
        pending_events.push_back(kimi::sched::PendingEpochEvent{epoch, ev});
    } catch (const std::bad_alloc&) {
        cudaEventDestroy(ev);
        return SCHED_ERR_OOM;
    }
    return SCHED_OK;
}

bool SchedEngine::admission_fits(uint32_t need_kv_pages, uint32_t need_kda_slots, kimi::sched::HeadDemand demand) const {
#if KIMI_REPL_HEAD_DEMOTE
    const uint32_t head_pages = demand.replicas;
    if (demand.deficient_owner(kv_pool) != SCHED_INVALID_SLOT) return false;
#else
    const uint32_t head_pages = demand;
#endif
    const uint32_t free_repl = static_cast<uint32_t>(kv_pool.repl_free.size());
    const uint32_t use_repl = std::min(head_pages, free_repl);
    if (need_kv_pages - use_repl > kv_pool.free_count() - free_repl) return false;
    if (kda_pool.free_list.size() < need_kda_slots) return false;
    uint64_t base = add_u64_sat(
        add_u64_sat(cfg.resident_weights_bytes, physical_plan.effective_arena_bytes),
        cfg.reserve_bytes);
    if (base > cfg.usable_mem_bytes) return false;
    uint64_t kv_b  = mul_u64_sat(need_kv_pages, kv_page_bytes);
    kv_b = add_u64_sat(kv_b, used_kv_bytes());
    kv_b = add_u64_sat(kv_b, use_repl *
                              (physical_plan.local_total_page_bytes - kv_page_bytes));
    uint64_t kda_b = mul_u64_sat(uint64_t(kda_pool.used_slots) + need_kda_slots, kda_slot_bytes);
    return add_u64_sat(kv_b, kda_b) <= (cfg.usable_mem_bytes - base);
}

bool SchedEngine::ensure_admission(uint32_t need_kv_pages, uint32_t need_kda_slots, kimi::sched::HeadDemand demand
#if KIMI_PARTIAL_TIP_CACHE
                                   , uint32_t writable_root
#endif
) {
#if KIMI_REPL_HEAD_DEMOTE
    const uint32_t head_pages = demand.replicas;
#else
    const uint32_t head_pages = demand;
#endif
    // 1) Poll GPU completion events & reclaim any completed KV/KDA/seq retirements
    reclaim_all(completed_epoch);

    // A sequence whose pages are all replicated keeps a batch on the local attention path, so a head page takes a
    // replicated page whenever evicting cached replicated leaves that nothing else references can free one. Leaves
    // holding sharded pages are never evicted for this; without an eligible leaf the head page falls back to sharded.
    // Runs again after every LRU eviction below: evicting a sharded tail for total room can leave its replicated
    // parent an eligible leaf.
    auto top_up_replicas = [&]() {
#if KIMI_REPL_HEAD_DEMOTE
        if (demand.deficient_owner(kv_pool) != SCHED_INVALID_SLOT ||
            need_kv_pages - head_pages > kv_pool.free_count() - kv_pool.repl_free.size()) return;
#endif
        if (repl_head_evict && head_pages > kv_pool.repl_free.size()) {
            kimi::sched::prefix_cache_evict_repl_leaves(this, head_pages);
        }
    };
    auto fits = [&]() {
#if KIMI_PARTIAL_TIP_CACHE
        if (private_root(writable_root)) return admission_fits(need_kv_pages, 0u, demand);
#endif
        return admission_fits(need_kv_pages, need_kda_slots, demand);
    };

    top_up_replicas();
    if (fits()) return true;

    // 2) Evict unreferenced LRU prefix-cache leaf blocks one by one until admission succeeds!
    while (!fits()) {
#if KIMI_REPL_HEAD_DEMOTE
        const uint32_t free_repl = static_cast<uint32_t>(kv_pool.repl_free.size());
        const uint32_t owner = demand.deficient_owner(kv_pool);
        const bool short_sharded = owner != SCHED_INVALID_SLOT ||
            need_kv_pages - std::min(head_pages, free_repl) > kv_pool.free_count() - free_repl;
        uint64_t freed = short_sharded ? kimi::sched::evict_for_sharded_page(this, owner)
                                      : sched_v7_prefix_cache_evict_lru(this, 1ull);
#else
        uint64_t freed = sched_v7_prefix_cache_evict_lru(this, 1ull);
#endif
        reclaim_all(completed_epoch);
        if (freed == 0ull) break;
        top_up_replicas();
    }
    return fits();
}

#if KIMI_REPL_HEAD_DEMOTE
void SchedEngine::mark_long_heads(const kimi::sched::SequenceState& seq) {
    if (seq.committed_pos <= kimi::sched::kHeadPages * SCHED_PAGE_TOKENS) return;
    const size_t n = std::min<size_t>(seq.pinned_prefix_nodes.size(), kimi::sched::kHeadPages);
    for (uint32_t lp = 0; lp < n; ++lp) {
        const auto& node = *prefix_cache.nodes.at(seq.pinned_prefix_nodes[lp]);
        if (node.kv_phys_page & SCHED_PAGE_REPL_BIT) {
            const uint32_t i = kv_pool.index(node.kv_phys_page) - kv_pool.sharded_pages;
            demotions[i] = Demotion{node.node_id, lp};
            has_marked_heads = true;
        }
    }
}

// Explicit reclaim has fenced every former reader up to completed_epoch. Reserve in replica-slot order,
// and keep both pages owned until all local copies finish. Busy nodes and exhausted owners retry at a later explicit reclaim.
void SchedEngine::demote_reclaimed_heads() {
    if (!has_marked_heads || fault != SCHED_OK) return;
    has_marked_heads = false;
    bool pending = false;
    for (uint32_t i = 0; i < demotions.size(); ++i) {
        auto& move = demotions[i];
        if (!move.node) continue;
        const auto it = prefix_cache.nodes.find(move.node);
        const uint32_t src = kv_pool.repl_base + i;
        if (it == prefix_cache.nodes.end() || it->second->kv_phys_page != (SCHED_PAGE_REPL_BIT | src)) {
            move = {};
            continue;
        }
        const auto& node = *it->second;
        if (node.pin_count || node.last_use_epoch > completed_epoch || kv_pool.refcount[kv_pool.sharded_pages + i] != 1u) {
            has_marked_heads = true;
            continue;
        }
        move.destination = kv_pool.alloc_page_for_owner(move.logical, true);
        if (move.destination == SCHED_INVALID_SLOT) {
            has_marked_heads = true;
            continue;
        }
        pending = true;
        if (cfg.allocate_gpu_slabs && move.logical % kv_pool.world_size == cfg.rank &&
            !copy_head_page(src, move.destination / kv_pool.world_size)) {
            note_fault(SCHED_ERR_CUDA);
            return;
        }
    }
    if (!pending) return;
    if (cfg.allocate_gpu_slabs && cudaStreamSynchronize(nullptr) != cudaSuccess) {
        note_fault(SCHED_ERR_CUDA);
        return;
    }
    for (auto& move : demotions) {
        if (move.destination == SCHED_INVALID_SLOT) continue;
        auto& node = *prefix_cache.nodes.at(move.node);
        const uint32_t src = node.kv_phys_page;
        node.kv_phys_page = move.destination;
        kv_pool.in_prefix_cache[move.destination] = 1u;
        // The last reader and the copy have both completed.
        kv_pool.release_immediate(src, true);
        move = {};
    }
}
#endif

// The ids of `drops` whose reference count reaches zero when each occurrence drops one reference, in the order
// release_safe queues them (at the occurrence that drops the last one). Allocates; changes nothing.
template <class RefOf>
static std::vector<uint32_t> last_reference_order(const std::vector<uint32_t>& drops, RefOf ref_of) {
    std::vector<uint32_t> ids(drops);
    std::sort(ids.begin(), ids.end());
    std::vector<uint32_t> seen(ids.size(), 0u);
    std::vector<uint32_t> out;
    out.reserve(drops.size());
    for (uint32_t id : drops) {
        const size_t k = size_t(std::lower_bound(ids.begin(), ids.end(), id) - ids.begin());
        const uint32_t ref = ref_of(id);
        if (ref != 0u && ++seen[k] == ref) out.push_back(id);
    }
    return out;
}

// The retirement half of sched_v7_seq_release. Every retirement-queue entry is pushed first (the only step that
// can fail; undone on failure), then the references are dropped without queueing, so a host allocation failure
// returns SCHED_ERR_OOM with the sequence, its root, pages and prefix pins untouched.
static SchedStatus release_retire(SchedEngine* eng, kimi::sched::SequenceState& seq, uint64_t retire_ep) {
    auto& kda = eng->kda_pool;
    auto& kv  = eng->kv_pool;
    size_t kda_queued = 0u, kv_queued = 0u;
    try {
        std::vector<uint32_t> kda_drops;
        kda_drops.reserve(seq.pending_spec_kda_slots.size() + 1u);
        for (uint32_t s : seq.pending_spec_kda_slots) {
            if (s != seq.kda_root_slot) kda_drops.push_back(s);
        }
        if (seq.kda_root_slot != SCHED_INVALID_SLOT) kda_drops.push_back(seq.kda_root_slot);
        const std::vector<uint32_t> kda_last = last_reference_order(
            kda_drops, [&](uint32_t s) { return s < kda.total_slots ? kda.refcount[s] : 0u; });
        const std::vector<uint32_t> kv_last = last_reference_order(seq.kv_pages, [&](uint32_t p) {
            const uint32_t i = kv.index(p);
            return i < kv.total_pages ? kv.refcount[i] : 0u;
        });
        for (uint32_t s : kda_last) {
            kda.retired.push_back(kimi::sched::RetiredKdaSlot{s, std::max(kda.last_gpu_use_epoch[s], retire_ep)});
            kda_queued++;
        }
        for (uint32_t p : kv_last) {
            kv.retired.push_back(kimi::sched::RetiredKvPage{p, retire_ep});
            kv_queued++;
        }
        if (seq.pending_decode_page != SCHED_INVALID_SLOT) {
            kv.retired.push_back({seq.pending_decode_page, retire_ep});
            ++kv_queued;
        }
    } catch (const std::bad_alloc&) {
        for (; kda_queued > 0u; kda_queued--) kda.retired.pop_back();
        for (; kv_queued > 0u; kv_queued--) kv.retired.pop_back();
        return SCHED_ERR_OOM;
    }

    // 1) Retire any pending speculative KDA slots safely behind retire_ep
    for (uint32_t s : seq.pending_spec_kda_slots) {
        if (s != seq.kda_root_slot) kda.release_safe(s, retire_ep, false, false);
    }
    seq.pending_spec_kda_slots.clear();
    seq.pending_spec_kda_gens.clear();

    // 2) Retire committed KDA root slot safely behind retire_ep
    if (seq.kda_root_slot != SCHED_INVALID_SLOT) {
        kda.release_safe(seq.kda_root_slot, retire_ep, false, false);
        seq.kda_root_slot = SCHED_INVALID_SLOT;
        seq.kda_root_gen = 0ull;
    }

    // 3) Unpin prefix-cache nodes (stamping last_use_epoch = retire_ep!) &
    //    retire ALL sequence KV pages safely behind retire_ep!
#if KIMI_REPL_HEAD_DEMOTE
    eng->mark_long_heads(seq);
#endif
    kimi::sched::prefix_cache_unpin_seq(eng, seq, retire_ep);
    for (uint32_t p : seq.kv_pages) {
        kv.release_safe(p, retire_ep, false, false);
    }
    if (seq.pending_decode_page != SCHED_INVALID_SLOT) {
        kv.release_safe(seq.pending_decode_page, retire_ep, false, false);
        seq.pending_decode_page = SCHED_INVALID_SLOT;
    }
    seq.kv_pages.clear();
    seq.tokens.clear();
    seq.d_page_table_synced = 0u;
    seq.committed_pos = 0u;
    seq.prefill_done = 0u;
    seq.prompt_len = 0u;
    seq.generated_tokens = 0u;
    seq.all_pages_replicated = true;
    seq.sharded_heads = false;
    seq.images.reset();
    seq.prefix_cached_tokens = 0u;
#if KIMI_PARTIAL_TIP_CACHE
    seq.tip_derived = false;
#endif
    seq.no_prefix_publish = false;
    seq.retire_epoch = retire_ep;
    seq.state = SCHED_SEQ_RETIRED;
    return SCHED_OK;
}

extern "C" {

uint64_t sched_v7_kv_page_bytes(uint32_t num_mla_layers, uint32_t world_size, uint32_t kv_precision) {
    if (world_size == 0u) world_size = 1u;
    uint64_t mla_tok_bytes = (kv_precision == SCHED_KV_FP8_MLA_BF16_DSA)
                                 ? uint64_t(SCHED_KV_FP8_MLA_BYTES)
                                 : (uint64_t(CTX_V6_MLA_DIM) * sizeof(__nv_bfloat16));
    uint64_t dsa_tok_bytes = uint64_t(CTX_V6_DSA_DIM) * sizeof(__nv_bfloat16);
    uint64_t per_layer_page_bytes =
        uint64_t(SCHED_PAGE_TOKENS) * (mla_tok_bytes + dsa_tok_bytes) + sizeof(CtxV6PageBounds);
    // Sharded across world_size ranks (rounded up per logical page)
    return (uint64_t(num_mla_layers) * per_layer_page_bytes + world_size - 1ull) / world_size;
}

uint64_t sched_v7_kda_slot_bytes(uint32_t num_kda_layers) {
    uint64_t per_layer = uint64_t(SCHED_KDA_STATE_FLOATS) * sizeof(float) +
                         uint64_t(SCHED_KDA_CONV_ELEMS) * sizeof(__nv_bfloat16);
    return uint64_t(num_kda_layers) * per_layer;
}

SchedStatus sched_v7_compute_physical_plan(const SchedConfig* cfg, SchedPhysicalPlan* out) {
    if (!cfg || !out || cfg->max_seqs == 0u || cfg->max_seqs > SCHED_MAX_SEQS ||
        cfg->max_batch_rows == 0u || cfg->max_batch_rows > SCHED_MAX_BATCH_ROWS ||
        cfg->kv_phys_pages == 0u || cfg->kda_slab_slots < 2u ||
        cfg->num_kda_layers == 0u || cfg->num_mla_layers == 0u ||
        cfg->max_seq_pages == 0u ||
        (cfg->kv_precision != SCHED_KV_BF16_EXACT &&
         cfg->kv_precision != SCHED_KV_FP8_MLA_BF16_DSA)) {
        return SCHED_ERR_INVALID_ARG;
    }
    uint32_t world = cfg->world_size ? cfg->world_size : 1u;
    if (cfg->rank >= world) return SCHED_ERR_INVALID_ARG;

    if (cfg->kv_phys_pages >= SCHED_PAGE_REPL_BIT ||
        cfg->repl_kv_pages >= SCHED_PAGE_REPL_BIT - cfg->kv_phys_pages) return SCHED_ERR_INVALID_ARG;
    std::memset(out, 0, sizeof(*out));
    out->world_size = world;
    out->local_phys_pages = 1u + (cfg->kv_phys_pages - 1u) / world;
    // The cap trims replica pages only (sched_v7_init gives the pool that many): the pool hands out every sharded
    // page, so a cap below them would leave pages with no slab behind them.
    if (cfg->gpu_kv_pages_cap > 0u && cfg->gpu_kv_pages_cap < out->local_phys_pages) return SCHED_ERR_INVALID_ARG;
    out->gpu_kv_pages_allocated = out->local_phys_pages + (world > 1u ? cfg->repl_kv_pages : 0u);
    if (cfg->gpu_kv_pages_cap > 0u)
        out->gpu_kv_pages_allocated = std::min(out->gpu_kv_pages_allocated, cfg->gpu_kv_pages_cap);

    uint64_t mla_tok_bytes = (cfg->kv_precision == SCHED_KV_FP8_MLA_BF16_DSA)
                                 ? uint64_t(SCHED_KV_FP8_MLA_BYTES)
                                 : (uint64_t(CTX_V6_MLA_DIM) * sizeof(__nv_bfloat16));
    uint64_t dsa_tok_bytes = uint64_t(CTX_V6_DSA_DIM) * sizeof(__nv_bfloat16);

    out->local_mla_page_bytes =
        mul_u64_sat(uint64_t(cfg->num_mla_layers), uint64_t(SCHED_PAGE_TOKENS) * mla_tok_bytes);
    out->local_dsa_page_bytes =
        mul_u64_sat(uint64_t(cfg->num_mla_layers), uint64_t(SCHED_PAGE_TOKENS) * dsa_tok_bytes);
    out->local_bounds_page_bytes =
        mul_u64_sat(uint64_t(cfg->num_mla_layers), uint64_t(sizeof(CtxV6PageBounds)));
    out->local_total_page_bytes = add_u64_sat(
        add_u64_sat(out->local_mla_page_bytes, out->local_dsa_page_bytes),
        out->local_bounds_page_bytes);
    out->kv_page_bytes_per_logical =
        sched_v7_kv_page_bytes(cfg->num_mla_layers, world, cfg->kv_precision);
    out->kda_slot_bytes = sched_v7_kda_slot_bytes(cfg->num_kda_layers);

    // Exact ExecutionArena + per-sequence device page table footprint
    uint64_t arena_b = 0ull;
    arena_b = add_u64_sat(arena_b, mul_u64_sat(cfg->max_batch_rows, sizeof(SchedRowDesc)));
    arena_b = add_u64_sat(arena_b, mul_u64_sat(cfg->max_seqs, 3ull * sizeof(uint32_t)));
    arena_b = add_u64_sat(arena_b, mul_u64_sat(cfg->max_batch_rows, 3ull * sizeof(uint32_t)));
    arena_b = add_u64_sat(arena_b,
                          mul_u64_sat(mul_u64_sat(cfg->max_seqs, cfg->max_seq_pages), sizeof(uint32_t)));
    if (cfg->tree_log_decode) arena_b = add_u64_sat(arena_b, mul_u64_sat(
        uint64_t(cfg->max_seqs) * cfg->num_kda_layers, SCHED_KDA_HEADS_TP6 * sizeof(uint32_t)));
    out->arena_and_tables_bytes = arena_b;
    out->effective_arena_bytes  = std::max(cfg->arena_bytes, arena_b);

    out->kda_slab_bytes    = mul_u64_sat(cfg->kda_slab_slots, out->kda_slot_bytes);
    out->mla_kv_slab_bytes = mul_u64_sat(out->gpu_kv_pages_allocated, out->local_mla_page_bytes);
    out->dsa_kv_slab_bytes = mul_u64_sat(out->gpu_kv_pages_allocated, out->local_dsa_page_bytes);
    out->bounds_slab_bytes = mul_u64_sat(out->gpu_kv_pages_allocated, out->local_bounds_page_bytes);
    out->total_kv_slab_bytes = add_u64_sat(
        add_u64_sat(out->mla_kv_slab_bytes, out->dsa_kv_slab_bytes),
        out->bounds_slab_bytes);
    out->total_allocated_gpu_bytes = add_u64_sat(
        add_u64_sat(out->arena_and_tables_bytes, out->kda_slab_bytes),
        out->total_kv_slab_bytes);

    uint64_t budget = cfg->resident_weights_bytes;
    budget = add_u64_sat(budget, out->effective_arena_bytes);
    budget = add_u64_sat(budget, cfg->reserve_bytes);
    budget = add_u64_sat(budget, out->kda_slab_bytes);
    budget = add_u64_sat(budget, out->total_kv_slab_bytes);
    out->total_budget_committed_bytes = budget;
    return SCHED_OK;
}

uint32_t sched_v7_decision_policy_version(uint32_t kv_admission_cap) {
    return SCHED_V7_BUILD_POLICY_VERSION(KIMI_WIDE_COPY_GATE, SCHED_V7_POLICY_SWITCH_BITS |
                                   (kv_admission_cap ? SCHED_V7_POLICY_BIT_KV_ADMISSION_CAP : 0u));
}

SchedConfig sched_v7_default_config(uint32_t kv_precision) {
    SchedConfig c{};
    c.max_seqs               = 16u;
    c.max_batch_rows         = SCHED_MAX_BATCH_ROWS;
    c.world_size             = KIMI_TP_RANKS;      // 6x DGX Spark
    c.rank                   = 0u;
    c.num_kda_layers         = KIMI_NUM_KDA_LAYERS; // 69
    c.num_mla_layers         = KIMI_NUM_MLA_LAYERS; // 24
    c.kv_precision           = kv_precision;
    // 4.0M exact BF16 = 16,384 logical pages (~22.09 GiB/rank);
    // 7.0M FP8-MLA+BF16-DSA = 27,344 logical pages (~22.32 GiB/rank).
    // Make room for one full local copy of each head page within the same ceiling.
    c.kv_phys_pages          = (kv_precision == SCHED_KV_FP8_MLA_BF16_DSA) ? 27344u : 16384u;
    c.repl_kv_pages          = 64u;
    c.kda_slab_slots         = 56u;
    c.max_seq_pages          = 4096u;              // 1M tokens per individual sequence
    c.allocate_gpu_slabs     = 1u;
    c.gpu_kv_pages_cap       = 0u;
    c.usable_mem_bytes       = 120ull << 30;       // 120 GiB usable per DGX Spark GB10
    c.resident_weights_bytes = 90ull << 30;        // ~90 GiB resident sharded weights/rank
    c.arena_bytes            = 1ull << 30;         // 1 shared ExecutionArena (covers arena + page tables)
    c.reserve_bytes          = 2ull << 30;         // 2 GiB OS/RDMA safety headroom
    c.model_precision_id     = (kv_precision == SCHED_KV_FP8_MLA_BF16_DSA)
                                   ? 0x4B494D4933314638ull  // "KIMI31F8"
                                   : 0x4B494D4933314236ull; // "KIMI31B6"
    return c;
}

SchedStatus sched_v7_init(const SchedConfig* cfg, SchedEngine** out_eng) {
    if (!cfg || !out_eng) return SCHED_ERR_INVALID_ARG;
    *out_eng = nullptr;

    SchedPhysicalPlan plan{};
    SchedStatus pst = sched_v7_compute_physical_plan(cfg, &plan);
    if (pst != SCHED_OK) return pst;

    // Enforce unified memory ceiling BEFORE allocating any GPU slabs!
    if (cfg->allocate_gpu_slabs && plan.total_budget_committed_bytes > cfg->usable_mem_bytes) {
        return SCHED_ERR_ADMISSION;
    }

    auto* eng = new (std::nothrow) SchedEngine();
    if (!eng) return SCHED_ERR_OOM;

    eng->cfg = *cfg;
    eng->cfg.world_size = plan.world_size;
    eng->cfg.repl_kv_pages = plan.gpu_kv_pages_allocated -
                             std::min(plan.gpu_kv_pages_allocated, plan.local_phys_pages);
    eng->physical_plan  = plan;
    eng->kv_page_bytes  = plan.kv_page_bytes_per_logical;
    eng->kda_slot_bytes = plan.kda_slot_bytes;
    try {
        eng->kv_pool.init(cfg->kv_phys_pages, plan.world_size, eng->cfg.repl_kv_pages);
#if KIMI_REPL_HEAD_DEMOTE
        eng->demotions.resize(eng->cfg.repl_kv_pages);
#endif
        eng->kda_pool.init(cfg->kda_slab_slots);
        eng->seqs.resize(cfg->max_seqs);
        for (uint32_t i = 0; i < cfg->max_seqs; i++) {
            eng->seqs[i].seq_id = i;
            eng->seqs[i].state  = SCHED_SEQ_FREE;
            // Full capacity up front: sequence creation and page growth then never allocate.
            eng->seqs[i].kv_pages.reserve(cfg->max_seq_pages);
            eng->seqs[i].pinned_prefix_nodes.reserve(cfg->max_seq_pages);
        }
        if (cfg->admission_context) {
            eng->prefix_cache.quote_nodes.resize(eng->kv_pool.total_pages);
            eng->prefix_cache.quote_free.resize(plan.world_size);
            eng->prefix_cache.quote_paths.reserve(eng->kv_pool.total_pages);
        }
        eng->prefix_cache.match_scratch.reserve(cfg->max_seq_pages);
        eng->prefix_cache.reclaim_scan.reserve(eng->kv_pool.total_pages);
        eng->prefix_cache.repl_heap.reserve(eng->kv_pool.total_pages);
    } catch (const std::bad_alloc&) {
        // Free the partly built host containers (nothing is on the GPU yet) and rethrow: callers treat
        // SCHED_ERR_OOM as a recoverable device-memory shortfall, while a host allocation failure must
        // abort the caller's initialisation as it always has.
        sched_v7_free(eng);
        throw;
    }

    // Allocate shared ExecutionArena + exact mode-matched GPU slabs if requested
    if (cfg->allocate_gpu_slabs) {
        auto dalloc = [](auto*& p, size_t n) -> bool {
            return cudaMalloc(reinterpret_cast<void**>(&p), n * sizeof(*p)) == cudaSuccess;
        };
        bool ok = true;
        ok = ok && dalloc(eng->arena.d_rows,          cfg->max_batch_rows);
        ok = ok && dalloc(eng->arena.d_seq_kda_roots, cfg->max_seqs);
        ok = ok && dalloc(eng->arena.d_swap_seqs,     cfg->max_seqs);
        ok = ok && dalloc(eng->arena.d_swap_slots,    cfg->max_seqs);
        ok = ok && dalloc(eng->arena.d_kv_src_rows,   cfg->max_batch_rows);
        ok = ok && dalloc(eng->arena.d_kv_dst_pages,  cfg->max_batch_rows);
        ok = ok && dalloc(eng->arena.d_kv_dst_offs,   cfg->max_batch_rows);

        if (ok) {
            ok = (cudaMemset(eng->arena.d_seq_kda_roots, 0xFF,
                             cfg->max_seqs * sizeof(uint32_t)) == cudaSuccess);
        }

        if (ok && cfg->tree_log_decode) {
            const size_t n = size_t(cfg->max_seqs) * cfg->num_kda_layers * SCHED_KDA_HEADS_TP6;
            ok = dalloc(eng->arena.d_tree_head_arrivals, n) &&
                 cudaMemset(eng->arena.d_tree_head_arrivals, 0, n * sizeof(uint32_t)) == cudaSuccess;
        }

        // Per-sequence stable device page tables
        for (uint32_t i = 0; i < cfg->max_seqs && ok; i++) {
            ok = ok && dalloc(eng->seqs[i].d_page_table, cfg->max_seq_pages);
            if (ok) {
                ok = (cudaMemset(eng->seqs[i].d_page_table, 0xFF,
                                 cfg->max_seq_pages * sizeof(uint32_t)) == cudaSuccess);
            }
        }

        // Pre-allocated KDA state + conv_hist slab pool
        size_t state_elems = size_t(cfg->kda_slab_slots) * cfg->num_kda_layers * SCHED_KDA_STATE_FLOATS;
        size_t conv_elems  = size_t(cfg->kda_slab_slots) * cfg->num_kda_layers * SCHED_KDA_CONV_ELEMS;
        ok = ok && dalloc(eng->d_kda_state_slab, state_elems);
        ok = ok && dalloc(eng->d_kda_conv_slab,  conv_elems);

        // Unified KV slabs matching physical_plan byte-for-byte:
        //   - MLA KV: BF16 (576*2 B/tok) OR FP8+UE8M0 (594 B/tok)
        //   - DSA keys: exact BF16 (128*2 B/tok)
        //   - Certified page bounds: CtxV6PageBounds per (local_page, mla_layer)
        eng->gpu_kv_pages_allocated = plan.gpu_kv_pages_allocated;
        if (cfg->kv_precision == SCHED_KV_FP8_MLA_BF16_DSA) {
            ok = ok && dalloc(eng->d_mla_kv_slab_fp8, size_t(plan.mla_kv_slab_bytes));
        } else {
            size_t mla_elems = size_t(plan.gpu_kv_pages_allocated) * cfg->num_mla_layers *
                               SCHED_PAGE_TOKENS * CTX_V6_MLA_DIM;
            ok = ok && dalloc(eng->d_mla_kv_slab, mla_elems);
        }
        size_t dsa_elems = size_t(plan.gpu_kv_pages_allocated) * cfg->num_mla_layers *
                           SCHED_PAGE_TOKENS * CTX_V6_DSA_DIM;
        size_t bnd_elems = size_t(plan.gpu_kv_pages_allocated) * cfg->num_mla_layers;
        ok = ok && dalloc(eng->d_dsa_kv_slab, dsa_elems);
        ok = ok && dalloc(eng->d_kv_page_bounds, bnd_elems);
        // Zero the bounds and wait for completion so a subsequent nonblocking NVMe restore or spill
        // never races the default-stream memset or reads uninitialized device memory.
        ok = ok && cudaMemset(eng->d_kv_page_bounds, 0, bnd_elems * sizeof(*eng->d_kv_page_bounds)) == cudaSuccess &&
             cudaStreamSynchronize(nullptr) == cudaSuccess;

        if (!ok) {
            sched_v7_free(eng);
            return SCHED_ERR_OOM;
        }
    }

    *out_eng = eng;
    return SCHED_OK;
}

void sched_v7_free(SchedEngine* eng) {
    if (!eng) return;
    while (!eng->pending_events.empty()) {
        if (eng->pending_events.front().event) {
            cudaEventDestroy(eng->pending_events.front().event);
        }
        eng->pending_events.pop_front();
    }
    auto dfree = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    for (auto& s : eng->seqs) {
        dfree(s.d_page_table);
    }
    dfree(eng->arena.d_rows);
    dfree(eng->arena.d_seq_kda_roots);
    dfree(eng->arena.d_tree_head_arrivals);
    dfree(eng->arena.d_swap_seqs);
    dfree(eng->arena.d_swap_slots);
    dfree(eng->arena.d_kv_src_rows);
    dfree(eng->arena.d_kv_dst_pages);
    dfree(eng->arena.d_kv_dst_offs);
    dfree(eng->d_kda_state_slab);
    dfree(eng->d_kda_conv_slab);
    dfree(eng->d_mla_kv_slab);
    dfree(eng->d_mla_kv_slab_fp8);
    dfree(eng->d_dsa_kv_slab);
    dfree(eng->d_kv_page_bounds);
    delete eng;
}

void sched_v7_get_physical_plan(const SchedEngine* eng, SchedPhysicalPlan* out) {
    if (!eng || !out) return;
    *out = eng->physical_plan;
}

void sched_v7_get_mem_usage(const SchedEngine* eng, SchedMemUsage* out) {
    if (!eng || !out) return;
    std::memset(out, 0, sizeof(*out));
    out->usable_bytes           = eng->cfg.usable_mem_bytes;
    out->resident_weights_bytes = eng->cfg.resident_weights_bytes;
    out->arena_bytes            = eng->physical_plan.effective_arena_bytes;
    out->reserve_bytes          = eng->cfg.reserve_bytes;
    out->kv_pages_total         = eng->kv_pool.total_pages;
    out->kv_pages_used          = eng->kv_pool.used_pages;
    out->kv_pages_prefix_cached = eng->kv_pool.count_prefix_cached();
    out->kda_slots_total        = eng->kda_pool.total_slots;
    out->kda_slots_used         = eng->kda_pool.used_slots;
    out->kda_slots_retired_pending = static_cast<uint32_t>(eng->kda_pool.retired.size());
    out->kv_pages_retired_pending  = static_cast<uint32_t>(eng->kv_pool.retired.size());

    uint64_t prefix_kv_bytes = 0u;
    for (uint32_t p = 0u; p < eng->kv_pool.total_pages; p++) {
        if (eng->kv_pool.in_prefix_cache[p] && eng->kv_pool.refcount[p] == 1u)
            prefix_kv_bytes += p < eng->kv_pool.sharded_pages ? eng->kv_page_bytes : eng->physical_plan.local_total_page_bytes;
    }
    uint32_t prefix_only_kda = 0u;
    for (uint32_t s = 0u; s < eng->kda_pool.total_slots; s++) {
        if (eng->kda_pool.in_prefix_cache[s] && eng->kda_pool.refcount[s] == 1u) prefix_only_kda++;
    }

    uint64_t total_kv_b  = eng->used_kv_bytes();
    uint64_t total_kda_b = mul_u64_sat(eng->kda_pool.used_slots, eng->kda_slot_bytes);
    out->prefix_cache_bytes = add_u64_sat(
        prefix_kv_bytes,
        mul_u64_sat(prefix_only_kda, eng->kda_slot_bytes));
    out->active_seq_bytes = add_u64_sat(total_kv_b, total_kda_b) - out->prefix_cache_bytes;
    out->total_committed_bytes = add_u64_sat(
        add_u64_sat(out->resident_weights_bytes, out->arena_bytes),
        add_u64_sat(out->reserve_bytes, add_u64_sat(total_kv_b, total_kda_b)));
    out->free_admission_bytes = (out->usable_bytes > out->total_committed_bytes)
                                    ? (out->usable_bytes - out->total_committed_bytes)
                                    : 0ull;
    for (const auto& s : eng->seqs) {
        if (s.state == SCHED_SEQ_PREFILL || s.state == SCHED_SEQ_DECODE) out->active_seqs++;
        else if (s.state == SCHED_SEQ_QUEUED) out->queued_seqs++;
        else if (s.state == SCHED_SEQ_RETIRED) out->seqs_retired_pending++;
    }
}

void sched_v7_get_repl_head_stats(const SchedEngine* eng, uint64_t* out_evictions, uint64_t* out_sharded_heads,
                                  uint64_t* out_long_prompt) {
    if (out_evictions) *out_evictions = eng ? eng->repl_head_evictions : 0u;
    if (out_sharded_heads) *out_sharded_heads = eng ? eng->kv_pool.head_sharded_fallbacks : 0u;
    if (out_long_prompt) *out_long_prompt = eng ? eng->kv_pool.head_long_prompt : 0u;
}

SchedStatus sched_v7_seq_create(
    SchedEngine* eng,
    const uint32_t* prompt_tokens,
    uint32_t prompt_len,
    uint32_t max_new_tokens,
    uint64_t rng_seed,
    uint32_t enable_prefix_cache,
    uint32_t* out_seq_id,
    SchedPrefixMatch* out_prefix_match)
{
    if (!eng || !prompt_tokens || prompt_len == 0u || !out_seq_id) {
        return SCHED_ERR_INVALID_ARG;
    }
    if (out_prefix_match) std::memset(out_prefix_match, 0, sizeof(*out_prefix_match));
    if (eng->fault != SCHED_OK) return SCHED_ERR_CUDA;

    // Poll GPU completion events & reclaim any completed retired sequence/KV/KDA slots first
    eng->reclaim_all(eng->completed_epoch);

    // Check max_seq_pages bound
    if (eng->cfg.admission_context) {
        const auto status = sched_v7_check_acquire_capacity(eng, prompt_tokens, prompt_len, max_new_tokens,
                                                            enable_prefix_cache);
        if (status != SCHED_OK) return status;
        max_new_tokens = sched_v7_serving_max_tokens(prompt_len, max_new_tokens, eng->cfg.admission_context);
    } else {
        uint32_t total_max_pages = (prompt_len + max_new_tokens + SCHED_PAGE_TOKENS - 1u) >> SCHED_PAGE_SHIFT;
        if (total_max_pages > eng->cfg.max_seq_pages) return SCHED_ERR_ADMISSION;
    }

    // Find a FREE sequence slot (SCHED_SEQ_RETIRED slots stay unavailable until GPU completion!)
    uint32_t sid = SCHED_INVALID_SEQ;
    for (uint32_t i = 0; i < eng->cfg.max_seqs; i++) {
        if (eng->seqs[i].state == SCHED_SEQ_FREE) { sid = i; break; }
    }
    if (sid == SCHED_INVALID_SEQ) return SCHED_ERR_ADMISSION;

    auto& seq = eng->seqs[sid];
    // Take the storage sched_v7_reserve_prompt_tokens set aside when this slot's own is too small.
    if (seq.tokens.capacity() < prompt_len && eng->prompt_stage.capacity() >= prompt_len) {
        seq.tokens.swap(eng->prompt_stage);
    }
    seq.images = eng->acquire_images;
    seq.tokens.assign(prompt_tokens, prompt_tokens + prompt_len);
    seq.prompt_len = prompt_len;
#if KIMI_COALESCE_COLD_PREFIX
    seq.cold_boundary = 0u;
#endif
    seq.max_new_tokens = max_new_tokens;
    seq.generated_tokens = 0u;
    seq.all_pages_replicated = true;
    seq.sharded_heads = prompt_len > kimi::sched::kHeadPages * SCHED_PAGE_TOKENS;
    seq.kv_pages.clear();
    seq.d_page_table_synced = 0u;
    seq.rng_seed = rng_seed;
    seq.rng_step = 0ull;
    seq.prefix_tip_node = 0ull;
    seq.prefix_cached_blocks = 0u;
    seq.prefix_cached_tokens = 0u;
#if KIMI_PARTIAL_TIP_CACHE
    seq.tip_derived = false;
#endif
    seq.no_prefix_publish = false;
    seq.pinned_prefix_nodes.clear();
    seq.pending_spec_kda_slots.clear();
    seq.pending_spec_kda_gens.clear();
    seq.kda_root_slot = SCHED_INVALID_SLOT;
    seq.kda_root_gen  = 0ull;
    seq.retire_epoch  = 0ull;

    // 1) Optional Exact Prefix-Tree Cache Lookup (zero-copy KV pages + exact KDA checkpoint!)
    SchedPrefixMatch pm{};
    pm.kda_ckpt_slot = SCHED_INVALID_SLOT;
    constexpr uint32_t min_lookup = KIMI_PARTIAL_TIP_CACHE ? 2u : SCHED_PAGE_TOKENS;
    if (enable_prefix_cache && prompt_len >= min_lookup) {
        pm = kimi::sched::prefix_cache_lookup_and_pin(eng, seq, prompt_tokens, prompt_len);
    }

#if KIMI_PARTIAL_TIP_CACHE
    if (eng->fault != SCHED_OK) return eng->fault;
#endif
    // 2) Admission check for 1 KDA root slot (if no prefix KDA checkpoint was matched)
    //    plus 1 initial KV page if we have uncached tokens beyond matched_tokens!
    bool need_fresh_kda = (pm.kda_ckpt_slot == SCHED_INVALID_SLOT);
    uint32_t uncached_prompt = prompt_len - pm.matched_tokens;
    const bool partial_hit = KIMI_PARTIAL_TIP_CACHE && pm.matched_tokens % SCHED_PAGE_TOKENS != 0u;
    uint32_t need_init_pages = (uncached_prompt > 0u && !partial_hit) ? 1u : 0u;

    // Short of a KDA slot only: detach a cache-owned checkpoint (its KV pages stay cached) before
    // ensure_admission would evict whole LRU leaves, as the decode planner does.
    if (need_fresh_kda && eng->kda_pool.free_list.empty()) sched_v7_prefix_cache_reclaim_kda_slots(eng, 1u);
    if (!partial_hit &&
        !eng->ensure_admission(need_init_pages, need_fresh_kda ? 1u : 0u,
                               kimi::sched::repl_head_pages(seq, pm.matched_blocks, need_init_pages))) {
        // Roll back any pinned prefix pages cleanly (never exposed to GPU!)
        kimi::sched::prefix_cache_unpin_seq(eng, seq, eng->completed_epoch);
        for (uint32_t p : seq.kv_pages) eng->kv_pool.release_immediate(p, false);
        seq.kv_pages.clear();
        seq.tokens.clear();
        seq.state = SCHED_SEQ_FREE;
        return SCHED_ERR_ADMISSION;
    }

    // 3) Bind KDA root slot (zero-copy retain of prefix checkpoint OR freshly zeroed slot!)
    if (!need_fresh_kda) {
        // A tip handed off under pressure already transferred its cache reference to this sequence.
        if (!KIMI_PARTIAL_TIP_CACHE || seq.kda_root_slot == SCHED_INVALID_SLOT)
            eng->kda_pool.retain(pm.kda_ckpt_slot, false);
        seq.kda_root_slot = pm.kda_ckpt_slot;
        seq.kda_root_gen  = eng->kda_pool.generation[pm.kda_ckpt_slot];
    } else {
        uint64_t gen = 0;
        uint32_t slot = eng->kda_pool.alloc_slot(&gen);
        if (slot == SCHED_INVALID_SLOT) {
            kimi::sched::prefix_cache_unpin_seq(eng, seq, eng->completed_epoch);
            for (uint32_t p : seq.kv_pages) eng->kv_pool.release_immediate(p, false);
            seq.kv_pages.clear();
            seq.tokens.clear();
            seq.state = SCHED_SEQ_FREE;
            return SCHED_ERR_ADMISSION;
        }
        seq.kda_root_slot = slot;
        seq.kda_root_gen  = gen;
        if (eng->cfg.allocate_gpu_slabs) {
            SchedStatus zst = sched_v7_launch_kda_slot_zero(eng, slot, 0);
            if (zst != SCHED_OK) {
                eng->kda_pool.release_safe(slot, eng->current_epoch, false);
                kimi::sched::prefix_cache_unpin_seq(eng, seq, eng->completed_epoch);
                for (uint32_t p : seq.kv_pages) eng->kv_pool.release_immediate(p, false);
                seq.kv_pages.clear();
                seq.tokens.clear();
                seq.kda_root_slot = SCHED_INVALID_SLOT;
                seq.state = SCHED_SEQ_FREE;
                return zst;
            }
        }
    }

    // Allocate initial page for uncached tokens if needed (owner-pinned to logical block index)
    if (need_init_pages > 0u) {
        uint32_t p = kimi::sched::alloc_seq_page(eng->kv_pool, seq, static_cast<uint32_t>(seq.kv_pages.size()));
        if (p == SCHED_INVALID_SLOT) {
            eng->kda_pool.release_safe(seq.kda_root_slot, eng->current_epoch, false);
            kimi::sched::prefix_cache_unpin_seq(eng, seq, eng->completed_epoch);
            for (uint32_t ep : seq.kv_pages) eng->kv_pool.release_immediate(ep, false);
            seq.kv_pages.clear();
            seq.tokens.clear();
            seq.kda_root_slot = SCHED_INVALID_SLOT;
            seq.state = SCHED_SEQ_FREE;
            return SCHED_ERR_ADMISSION;
        }
        seq.append_page(p);
    }

    // Sync device root indirection & page table
    if (eng->cfg.allocate_gpu_slabs) {
        SchedStatus sst = sched_v7_launch_pointer_swap_commit(eng, &sid, &seq.kda_root_slot, 1u, 0);
        if (sst != SCHED_OK) {
            uint64_t r_ep = ++eng->current_epoch;
            if (eng->record_epoch_event(r_ep, 0) == SCHED_OK ||
                cudaStreamSynchronize(0) == cudaSuccess) {
                eng->kda_pool.release_safe(seq.kda_root_slot, r_ep, false);
                kimi::sched::prefix_cache_unpin_seq(eng, seq, r_ep);
                for (uint32_t ep : seq.kv_pages) eng->kv_pool.release_safe(ep, r_ep, false);
                seq.kv_pages.clear();
                seq.tokens.clear();
                seq.kda_root_slot = SCHED_INVALID_SLOT;
                seq.retire_epoch = r_ep;
                seq.state = SCHED_SEQ_RETIRED;
            }
            return sst;
        }
        if (!seq.kv_pages.empty()) {
            if (cudaMemcpy(seq.d_page_table, seq.kv_pages.data(),
                           seq.kv_pages.size() * sizeof(uint32_t),
                           cudaMemcpyHostToDevice) != cudaSuccess) {
                uint64_t r_ep = ++eng->current_epoch;
                if (eng->record_epoch_event(r_ep, 0) == SCHED_OK ||
                    cudaStreamSynchronize(0) == cudaSuccess) {
                    eng->kda_pool.release_safe(seq.kda_root_slot, r_ep, false);
                    kimi::sched::prefix_cache_unpin_seq(eng, seq, r_ep);
                    for (uint32_t ep : seq.kv_pages) eng->kv_pool.release_safe(ep, r_ep, false);
                    seq.kv_pages.clear();
                    seq.tokens.clear();
                    seq.kda_root_slot = SCHED_INVALID_SLOT;
                    seq.retire_epoch = r_ep;
                    seq.state = SCHED_SEQ_RETIRED;
                }
                return SCHED_ERR_CUDA;
            }
            seq.d_page_table_synced = static_cast<uint32_t>(seq.kv_pages.size());
        }
    }

    seq.prefill_done = pm.matched_tokens;
    seq.committed_pos = pm.matched_tokens;
    seq.prefix_cached_tokens = pm.matched_tokens;
    seq.state = (seq.prefill_done < seq.prompt_len) ? SCHED_SEQ_PREFILL : SCHED_SEQ_DECODE;

    *out_seq_id = sid;
    if (out_prefix_match) *out_prefix_match = pm;
    return SCHED_OK;
}

SchedStatus sched_v7_seq_release(SchedEngine* eng, uint32_t seq_id, cudaStream_t stream) {
    if (!eng || seq_id >= eng->cfg.max_seqs) return SCHED_ERR_INVALID_ARG;
    auto& seq = eng->seqs[seq_id];
    if (seq.state == SCHED_SEQ_FREE || seq.state == SCHED_SEQ_RETIRED) {
        return SCHED_ERR_NOT_FOUND;
    }

    // P0 #13: Record a completion CUDA event on `stream` tied to a fresh retire_epoch
    // BEFORE releasing ANY KDA slots, KV pages, or sequence slot (d_page_table)!
    // Neither KV pages, KDA slots, nor seq_id can be reused until `stream` completes!
    uint64_t retire_ep = eng->current_epoch + 1ull;
    if (eng->cfg.allocate_gpu_slabs && eng->record_epoch_event(retire_ep, stream) != SCHED_OK) {
        // No event for retire_ep: the stream is complete once this returns, so nothing pending reads what is
        // retired below and reclaim may pass retire_ep (every rank advances its fence at the same explicit calls).
        if (cudaStreamSynchronize(stream) != cudaSuccess) return SCHED_ERR_CUDA;
    }
    const SchedStatus rst = release_retire(eng, seq, retire_ep);
    if (rst != SCHED_OK) return rst;  // nothing retired
#if KIMI_PREFILL_SUPERCHUNK
    if (eng->prefix_cache.staged_seq == seq_id) sched_v7_discard_staged_prefix(eng);
#endif
    eng->current_epoch = retire_ep;
    return SCHED_OK;
}

SchedStatus sched_v7_seq_disable_prefix_publish(SchedEngine* eng, uint32_t seq_id) {
    if (!eng || seq_id >= eng->cfg.max_seqs) return SCHED_ERR_INVALID_ARG;
    auto& seq = eng->seqs[seq_id];
    if (seq.state != SCHED_SEQ_PREFILL && seq.state != SCHED_SEQ_DECODE) return SCHED_ERR_STATE;
    seq.no_prefix_publish = true;
    return SCHED_OK;
}

uint32_t sched_v7_seq_prefix_publish_allowed(const SchedEngine* eng, uint32_t seq_id) {
    if (!eng || seq_id >= eng->cfg.max_seqs) return 0u;
    const auto& seq = eng->seqs[seq_id];
    if (seq.state != SCHED_SEQ_PREFILL && seq.state != SCHED_SEQ_DECODE) return 0u;
    return seq.no_prefix_publish ? 0u : 1u;
}

SchedStatus sched_v7_seq_info(const SchedEngine* eng, uint32_t seq_id, SchedSeqInfo* out) {
    if (!eng || !out || seq_id >= eng->cfg.max_seqs) return SCHED_ERR_INVALID_ARG;
    const auto& s = eng->seqs[seq_id];
    out->seq_id               = s.seq_id;
    out->state                = s.state;
    out->committed_pos        = s.committed_pos;
    out->prompt_len           = s.prompt_len;
    out->prefill_done         = s.prefill_done;
    out->generated_tokens     = s.generated_tokens;
    out->kda_root_slot        = s.kda_root_slot;
    out->kda_root_gen         = s.kda_root_gen;
    out->num_kv_pages         = static_cast<uint32_t>(s.kv_pages.size());
    out->all_pages_replicated = s.all_pages_replicated;
    out->rng_seed             = s.rng_seed;
    out->rng_step             = s.rng_step;
    out->prefix_cached_tokens = s.prefix_cached_tokens;
    return SCHED_OK;
}

uint32_t sched_v7_reclaim_retired_slots(SchedEngine* eng, uint64_t completed_epoch) {
    if (!eng) return 0u;
#if KIMI_REPL_HEAD_DEMOTE
    uint32_t reclaimed = eng->reclaim_explicit(completed_epoch);
    eng->demote_reclaimed_heads();
    return reclaimed;
#else
    return eng->reclaim_explicit(completed_epoch);
#endif
}

SchedStatus sched_v7_fault_status(const SchedEngine* eng) {
    return eng ? eng->fault : SCHED_ERR_INVALID_ARG;
}

SchedStatus sched_v7_reserve_prompt_tokens(SchedEngine* eng, uint32_t prompt_len) {
    if (!eng) return SCHED_ERR_INVALID_ARG;
    if (eng->prompt_stage.capacity() >= prompt_len) return SCHED_OK;
    // sched_v7_seq_create takes the lowest free slot after its reclaim: the lowest free slot now, or a retired one
    // below it. Stage only when one of those lacks room for the prompt.
    bool short_slot = false;
    for (const auto& s : eng->seqs) {
        if (s.state != SCHED_SEQ_FREE && s.state != SCHED_SEQ_RETIRED) continue;
        if (s.tokens.capacity() < prompt_len) {
            short_slot = true;
            break;
        }
        if (s.state == SCHED_SEQ_FREE) break;
    }
    if (!short_slot) return SCHED_OK;
    try {
        eng->prompt_stage.reserve(prompt_len);
    } catch (const std::bad_alloc&) {
        return SCHED_ERR_OOM;
    }
    return SCHED_OK;
}

uint64_t sched_v7_current_epoch(const SchedEngine* eng) {
    return eng ? eng->current_epoch : 0ull;
}

double sched_v7_philox_uniform(uint64_t seed, uint64_t pos, uint32_t id) {
    uint32_t ctr[4] = {id, static_cast<uint32_t>(pos), static_cast<uint32_t>(pos >> 32), 0u};
    uint32_t key[2] = {static_cast<uint32_t>(seed), static_cast<uint32_t>(seed >> 32)};
    philox4x32_10(ctr, key);
    uint64_t bits = (uint64_t(ctr[0]) << 20) ^ (uint64_t(ctr[1]) >> 12);
    return (double(bits & ((1ull << 52) - 1ull)) + 0.5) * (1.0 / double(1ull << 52));
}

double sched_v7_philox_gumbel(uint64_t seed, uint64_t pos, uint32_t id) {
    double u = sched_v7_philox_uniform(seed, pos, id);
    return -std::log(-std::log(u));
}

uint32_t sched_v7_seq_sample_gumbel(SchedEngine* eng, uint32_t seq_id,
                                    const float* logits, uint32_t vocab, float temperature) {
    if (!eng || seq_id >= eng->cfg.max_seqs || !logits || vocab == 0u) return 0u;
    auto& seq = eng->seqs[seq_id];
    uint64_t step = seq.rng_step++;

    if (temperature <= 0.0f) {
        uint32_t best = 0u;
        float bv = -std::numeric_limits<float>::infinity();
        for (uint32_t i = 0u; i < vocab; i++) {
            float v = logits[i];
            if (std::isfinite(v) && (v > bv || (v == bv && i < best))) { bv = v; best = i; }
        }
        return best;
    }

    double inv_t = 1.0 / double(temperature);
    uint32_t best = 0u;
    double best_sc = -std::numeric_limits<double>::infinity();
    for (uint32_t i = 0u; i < vocab; i++) {
        if (!std::isfinite(logits[i])) continue;
        double sc = double(logits[i]) * inv_t + sched_v7_philox_gumbel(seq.rng_seed, step, i);
        if (sc > best_sc || (sc == best_sc && i < best)) { best_sc = sc; best = i; }
    }
    return best;
}

float* sched_v7_get_kda_state_slab(SchedEngine* eng) {
    return eng ? eng->d_kda_state_slab : nullptr;
}
__nv_bfloat16* sched_v7_get_kda_conv_slab(SchedEngine* eng) {
    return eng ? eng->d_kda_conv_slab : nullptr;
}
__nv_bfloat16* sched_v7_get_mla_kv_slab(SchedEngine* eng) {
    return eng ? eng->d_mla_kv_slab : nullptr;
}
uint8_t* sched_v7_get_mla_kv_slab_fp8(SchedEngine* eng) {
    return eng ? eng->d_mla_kv_slab_fp8 : nullptr;
}
__nv_bfloat16* sched_v7_get_dsa_kv_slab(SchedEngine* eng) {
    return eng ? eng->d_dsa_kv_slab : nullptr;
}
CtxV6PageBounds* sched_v7_get_kv_page_bounds_slab(SchedEngine* eng) {
    return eng ? eng->d_kv_page_bounds : nullptr;
}
uint32_t sched_v7_get_gpu_kv_pages_allocated(const SchedEngine* eng) {
    return eng ? eng->gpu_kv_pages_allocated : 0u;
}
uint32_t* sched_v7_get_seq_kda_roots_dev(SchedEngine* eng) {
    return eng ? eng->arena.d_seq_kda_roots : nullptr;
}
const SchedRowDesc* sched_v7_get_arena_rows_dev(const SchedEngine* eng) {
    return eng ? eng->arena.d_rows : nullptr;
}
const uint32_t* sched_v7_get_seq_page_table_dev(const SchedEngine* eng, uint32_t seq_id) {
    if (!eng || seq_id >= eng->cfg.max_seqs) return nullptr;
    return eng->seqs[seq_id].d_page_table;
}
#if KIMI_DSA_PERSIST_BOUNDS
void sched_v7_prefix_bound_ids(const SchedEngine* eng, uint32_t sid, uint32_t full_prefix,
                               uint64_t* ids, uint32_t pages) {
    if (!ids) return;
    std::fill_n(ids, pages, 0ull);
    if (!eng || sid >= eng->cfg.max_seqs) return;
    const auto& seq = eng->seqs[sid];
    uint32_t end = std::min({pages, full_prefix, uint32_t(seq.pinned_prefix_nodes.size()),
                             uint32_t(seq.kv_pages.size())});
    for (uint32_t p = 0; p < end; ++p) {
        auto it = eng->prefix_cache.nodes.find(seq.pinned_prefix_nodes[p]);
        if (it != eng->prefix_cache.nodes.end() && it->second->kv_phys_page == seq.kv_pages[p])
            ids[p] = it->second->node_id;
    }
}
#endif
SchedStatus sched_v7_get_seq_pages_host(const SchedEngine* eng, uint32_t seq_id,
                                        uint32_t* out_pages, uint32_t max_pages, uint32_t* out_n) {
    if (!eng || !out_pages || !out_n || seq_id >= eng->cfg.max_seqs) return SCHED_ERR_INVALID_ARG;
    const auto& pages = eng->seqs[seq_id].kv_pages;
    uint32_t n = std::min(static_cast<uint32_t>(pages.size()), max_pages);
    if (n > 0u) std::memcpy(out_pages, pages.data(), n * sizeof(uint32_t));
    *out_n = n;
    return SCHED_OK;
}

SchedStatus sched_v7_get_mla_layer_view(const SchedEngine* eng, uint32_t mla_layer,
                                        const __nv_bfloat16** out_base,
                                        uint64_t* out_page_stride_elems) {
    if (!eng || !out_base || !out_page_stride_elems || mla_layer >= eng->cfg.num_mla_layers) {
        return SCHED_ERR_INVALID_ARG;
    }
    if (!eng->d_mla_kv_slab || eng->cfg.kv_precision != SCHED_KV_BF16_EXACT) {
        return SCHED_ERR_STATE;
    }
    uint64_t one_layer_page = uint64_t(SCHED_PAGE_TOKENS) * CTX_V6_MLA_DIM;
    *out_base = eng->d_mla_kv_slab + uint64_t(mla_layer) * one_layer_page;
    *out_page_stride_elems = uint64_t(eng->cfg.num_mla_layers) * one_layer_page;
    return SCHED_OK;
}

SchedStatus sched_v7_build_rank_local_page_table(const SchedEngine* eng, uint32_t seq_id,
                                                 uint32_t* out_local_pt, uint32_t max_logical_pages,
                                                 uint32_t* out_num_logical,
                                                 uint32_t* out_owned_logical,
                                                 uint32_t* out_num_owned) {
    if (!eng || !out_local_pt || !out_num_logical || seq_id >= eng->cfg.max_seqs) {
        return SCHED_ERR_INVALID_ARG;
    }
    const auto& pages = eng->seqs[seq_id].kv_pages;
    uint32_t n = std::min(static_cast<uint32_t>(pages.size()), max_logical_pages);
    uint32_t world = eng->cfg.world_size ? eng->cfg.world_size : 1u;
    uint32_t rank  = eng->cfg.rank;
    uint32_t owned = 0u;
    for (uint32_t lp = 0u; lp < n; lp++) {
        uint32_t gpage = pages[lp];
        uint32_t local_p;
        if (sched_page_decode_local(gpage, lp, rank, world, false, &local_p)) {
            if (eng->gpu_kv_pages_allocated == 0u || local_p < eng->gpu_kv_pages_allocated) {
                out_local_pt[lp] = local_p;
                if (out_owned_logical) out_owned_logical[owned] = lp;
                owned++;
                continue;
            }
        }
        out_local_pt[lp] = CTX_V6_INVALID_SLOT;
    }
    for (uint32_t lp = n; lp < max_logical_pages; lp++) {
        out_local_pt[lp] = CTX_V6_INVALID_SLOT;
    }
    *out_num_logical = n;
    if (out_num_owned) *out_num_owned = owned;
    return SCHED_OK;
}

SchedStatus sched_v7_set_inplace_non_speculative(SchedEngine* eng, uint32_t enable) {
    if (!eng) return SCHED_ERR_INVALID_ARG;
    eng->inplace_non_speculative = (enable != 0u) ? 1u : 0u;
    return SCHED_OK;
}

uint32_t sched_v7_get_inplace_non_speculative(const SchedEngine* eng) {
    return eng ? eng->inplace_non_speculative : 0u;
}

SchedStatus sched_v7_set_lockstep_reclaim(SchedEngine* eng, uint32_t enable) {
    if (!eng) return SCHED_ERR_INVALID_ARG;
    eng->lockstep_reclaim = (enable != 0u) ? 1u : 0u;
    return SCHED_OK;
}

uint32_t sched_v7_get_lockstep_reclaim(const SchedEngine* eng) {
    return eng ? eng->lockstep_reclaim : 0u;
}

}  // extern "C"
