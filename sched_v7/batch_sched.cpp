// batch_sched.cpp — Layer-Coalesced Continuous Batching Scheduler (B_MAX = 64),
// Adaptive SpecTree(C) Budget Policy, and 0-Byte Pointer-Swap KDA Commit.
#include "sched_internal.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {
using ExpertMask = std::array<uint32_t, (KIMI_EXPERTS + 31) / 32>;

ExpertMask expert_mask(const uint32_t* ids) {
    ExpertMask mask{};
    for (uint32_t k = 0; k < KIMI_TOP_K; ++k) {
        const auto id = ids[k];
        if (id < KIMI_EXPERTS) mask[id / 32] |= 1u << (id % 32);
    }
    return mask;
}

// The mandatory root is already allocated. Only the next extension can
// contribute new experts, and only after it wins a row.
const uint32_t* next_mask(const SchedDraftHistory& history, uint32_t allocated) {
    if (allocated > history.extension_rows || allocated >= SCHED_MAX_TREE_PER_SEQ) return nullptr;
    return history.extension_masks[allocated - 1];
}

uint32_t marginal_cost_q4(const SchedDraftHistory& history, uint32_t allocated, const ExpertMask& batch_union) {
    const auto* mask = next_mask(history, allocated);
    if (!mask) return 32 + history.experts_q4;
    uint32_t unseen = 0;
    for (size_t w = 0; w < batch_union.size(); ++w)
        unseen += __builtin_popcount(mask[w] & ~batch_union[w]);
    return 32 + 16 * unseen;
}

// C=2 fills its measured 5+5 budget round-robin. A stream may lead a peer that can still grow
// by at most one row, unless its acceptance exceeds 1.5x the peer's.
bool c2_fill_blocked(const SchedDraftCandidate* candidates, uint32_t count, const uint32_t* rows, uint32_t i) {
    for (uint32_t j = 0; j < count; ++j) {
        if (j == i || rows[j] >= candidates[j].max_rows || rows[i] <= rows[j]) continue;
        if (2ull * candidates[i].history.acceptance_q8 <= 3ull * candidates[j].history.acceptance_q8) return true;
    }
    return false;
}
}

extern "C" {

void sched_v7_update_draft_history(const BatchedStepDescriptor* batch, const SchedSeqCommitReq* commits,
                                   const uint32_t* ids, SchedDraftHistory* histories, uint32_t max_seqs) {
    if (!batch || !commits || !ids || !histories || batch->num_seqs > max_seqs ||
        batch->num_seqs > SCHED_MAX_SEQS || batch->num_rows > SCHED_MAX_BATCH_ROWS) return;
    for (uint32_t i = 0; i < batch->num_seqs; ++i) {
        const auto& slice = batch->seqs[i];
        if (!slice.row_count || slice.row_count > SCHED_MAX_TREE_PER_SEQ || slice.row_start >= batch->num_rows ||
            slice.row_count > batch->num_rows - slice.row_start || commits[i].accepted_count > slice.row_count) return;
    }
    for (uint32_t i = 0; i < batch->num_seqs; ++i) {
        const auto& slice = batch->seqs[i];
        if (!commits[i].accepted_count) continue;
        auto& history = histories[i];
        const auto root = expert_mask(ids + slice.row_start * KIMI_TOP_K);
        std::copy(root.begin(), root.end(), history.root_mask);
        const uint32_t proposed = slice.row_count - 1;
        history.extension_rows = proposed;
        if (!proposed) continue;
        const auto ratio = std::clamp(256 * (commits[i].accepted_count - 1) / proposed, 16u, 248u);
        history.acceptance_q8 = (3 * history.acceptance_q8 + ratio + 2) / 4;

        ExpertMask extensions{};
        for (uint32_t r = 1; r < slice.row_count; ++r) {
            const auto mask = expert_mask(ids + (slice.row_start + r) * KIMI_TOP_K);
            for (size_t w = 0; w < extensions.size(); ++w) {
                history.extension_masks[r - 1][w] = mask[w];
                extensions[w] |= mask[w] & ~root[w];
            }
        }
        uint32_t added = 0;
        for (auto bits : extensions) added += __builtin_popcount(bits);
        history.experts_q4 = (3 * history.experts_q4 + (16 * added + proposed / 2) / proposed + 2) / 4;
    }
}

void sched_v7_waterfill(const SchedDraftCandidate* candidates, uint32_t count,
                        uint32_t concurrency, uint32_t extra_rows, uint32_t* rows) {
    if (!count || count > SCHED_MAX_SEQS) return;
    std::array<uint32_t, SCHED_MAX_SEQS> survival;
    ExpertMask batch_union{};
    uint32_t floor_remaining = 0;
    for (uint32_t i = 0; i < count; ++i) {
        for (size_t w = 0; w < batch_union.size(); ++w)
            batch_union[w] |= candidates[i].history.root_mask[w];
        rows[i] = 1;
        if (candidates[i].max_rows >= 2) ++floor_remaining;
        survival[i] = candidates[i].history.acceptance_q8 << 16;
    }
    // Reference step throughput (tokens/s) at the active concurrency.
    const uint32_t rate = concurrency <= 1 ? 32 : concurrency == 2 ? 41 : concurrency <= 4 ? 58 : 79;
    for (uint32_t total = concurrency; extra_rows; --extra_rows, ++total) {
        uint32_t best = count, best_cost = 0;
        // The Q8 mean per-row acceptance understates deep-row survival. At C=2 the hurdle
        // only prunes beyond the measured ten-row budget (5+5 measured 41.2 tok/s).
        const bool c2_fill = concurrency == 2 && total < 10;
        for (uint32_t i = 0; i < count; ++i) {
            const auto& c = candidates[i];
            if (rows[i] >= c.max_rows || (floor_remaining && rows[i] != 1)) continue;
            if (c2_fill && c2_fill_blocked(candidates, count, rows, i)) continue;
            const uint32_t cost = marginal_cost_q4(c.history, rows[i], batch_union);
            // Use the measured C=2 slope below twelve total rows.
            uint32_t time_q4_us = cost * 440;
            if (concurrency == 2 && total < 12) time_q4_us = std::min(time_q4_us, 16u * 4800);
            if (!floor_remaining && !c2_fill &&
                uint64_t(survival[i]) * 16000000 <= (1ull << 24) * rate * time_q4_us) continue;
            if (best != count) {
                const auto left = uint64_t(survival[i]) * best_cost;
                const auto right = uint64_t(survival[best]) * cost;
                if (left < right || (left == right && c.seq_id >= candidates[best].seq_id)) continue;
            }
            best = i;
            best_cost = cost;
        }
        if (best == count) break;
        const auto& history = candidates[best].history;
        if (const auto* mask = next_mask(history, rows[best])) {
            for (size_t w = 0; w < batch_union.size(); ++w) batch_union[w] |= mask[w];
        }
        if (floor_remaining) --floor_remaining;
        ++rows[best];
        survival[best] = uint32_t(uint64_t(survival[best]) * history.acceptance_q8 / 256);
    }
}

SchedAdaptivePlan sched_v7_adaptive_tree_budget(
    uint32_t concurrency_C, float ema_accept_rate, uint32_t max_batch_rows)
{
    SchedAdaptivePlan plan{};
    if (concurrency_C == 0u) concurrency_C = 1u;
    if (max_batch_rows == 0u || max_batch_rows > SCHED_MAX_BATCH_ROWS) {
        max_batch_rows = SCHED_MAX_BATCH_ROWS;
    }
    float alpha = std::min(std::max(ema_accept_rate, 0.0f), 0.99f);

    uint32_t b_seq = 1u;
    if (concurrency_C == 1u) {
        // C=1: maximize single-stream latency (B = 6..12)
        if (alpha >= 0.75f)      b_seq = 12u;
        else if (alpha >= 0.55f) b_seq = 8u;
        else                     b_seq = 6u;
    } else if (concurrency_C <= 4u) {
        // C=2..4: moderate SpecTree width (B = 2..4/seq) respecting GB10 expert-union knee
        if (alpha >= 0.70f && concurrency_C <= 2u) b_seq = 4u;
        else if (alpha >= 0.50f)                   b_seq = 3u;
        else                                       b_seq = 2u;
    } else if (concurrency_C <= 8u) {
        // At sufficient acceptance, reserve a root plus three drafts.
        b_seq = (alpha >= 0.65f) ? 4u : 1u;
    } else if (concurrency_C <= 16u && alpha >= 0.65f) {
        b_seq = 3u;
    } else {
        // C > 16 or low acceptance: pure continuous batching (B = 1/seq -> max aggregate tok/s!)
        b_seq = 1u;
    }

    // Clamp to global batch row budget and per-sequence tree limit
    uint32_t max_per_seq = std::max(1u, max_batch_rows / concurrency_C);
    b_seq = std::min(b_seq, std::min(max_per_seq, SCHED_MAX_TREE_PER_SEQ));

    uint32_t tot_rows = std::min(concurrency_C * b_seq, max_batch_rows);
    // Expected unique MoE experts out of 896 (KIMI_TOP_K = 16 per row)
    double p_miss = std::pow(1.0 - double(KIMI_TOP_K) / double(KIMI_EXPERTS), double(tot_rows));
    float est_union = float(double(KIMI_EXPERTS) * (1.0 - p_miss));

    plan.concurrency_C    = concurrency_C;
    plan.budget_per_seq   = b_seq;
    plan.total_batch_rows = tot_rows;
    plan.est_expert_union = est_union;
    return plan;
}

namespace {

struct CommitPlan {
    uint32_t seq_id;
    uint32_t slice_idx;
    uint32_t new_kv_pages;
    uint32_t reserved_offset;
    bool     promotes_kda;
};

// Host token storage must be reserved before a commit changes any device root.
static bool reserve_tokens(kimi::sched::SequenceState& seq, size_t need) {
    if (need <= seq.tokens.capacity()) return true;
    try {
        seq.tokens.reserve(std::max(need, 2u * seq.tokens.capacity()));
        return true;
    } catch (const std::bad_alloc&) {}
    try {
        seq.tokens.reserve(need);
        return true;
    } catch (const std::bad_alloc&) {
        return false;
    }
}

#if KIMI_PARTIAL_TIP_CACHE
uint32_t sched_v7_plan_needs_tip_fence(const SchedEngine* eng) {
    return eng && eng->reservation_blocked && sched_v7_has_pending_tip(eng);
}

void sched_v7_discard_unlaunched_batch(SchedEngine* eng, const BatchedStepDescriptor* batch) {
    // Reverse the reservation order to preserve the free list on a retry.
    for (uint32_t i = batch->num_seqs; i > 0; --i) {
        auto& seq = eng->seqs[batch->seqs[i - 1].seq_id];
        for (auto it = seq.pending_spec_kda_slots.rbegin(); it != seq.pending_spec_kda_slots.rend(); ++it)
            if (*it != seq.kda_root_slot) eng->kda_pool.release_immediate(*it, false);
        seq.pending_spec_kda_slots.clear();
        seq.pending_spec_kda_gens.clear();
    }
}
#endif

// Planning installs pending KDA slots that the forward pass may already have
// written. A caller that gives up on a step after a rejected commit retires them
// behind the step so the same sequences can be planned again.
SchedStatus sched_v7_abandon_batch(SchedEngine* eng, const BatchedStepDescriptor* batch, cudaStream_t stream) {
    if (!eng || !batch) return SCHED_ERR_INVALID_ARG;
    // An unlogged in-place slice has already advanced its root, so it cannot be replanned.
    for (uint32_t si = 0u; !batch->tree_log_decode && si < batch->num_seqs && si < SCHED_MAX_SEQS; ++si) {
        const uint32_t sid = batch->seqs[si].seq_id;
        if (sid >= eng->cfg.max_seqs) continue;
        const auto& pending = eng->seqs[sid].pending_spec_kda_slots;
        if (std::find(pending.begin(), pending.end(), eng->seqs[sid].kda_root_slot) != pending.end())
            return SCHED_ERR_STATE;
    }
    const bool fenced = eng->record_epoch_event(batch->step_epoch, stream) == SCHED_OK;
    if (!fenced && cudaStreamSynchronize(stream) != cudaSuccess) return SCHED_ERR_CUDA;
    for (uint32_t si = 0u; si < batch->num_seqs && si < SCHED_MAX_SEQS; ++si) {
        const uint32_t sid = batch->seqs[si].seq_id;
        if (sid >= eng->cfg.max_seqs) continue;
        auto& seq = eng->seqs[sid];
        for (size_t i = 0; i < seq.pending_spec_kda_slots.size(); ++i) {
            const uint32_t slot = seq.pending_spec_kda_slots[i];
            if (slot == seq.kda_root_slot || slot >= eng->kda_pool.total_slots ||
                i >= seq.pending_spec_kda_gens.size() ||
                eng->kda_pool.generation[slot] != seq.pending_spec_kda_gens[i]) continue;
            if (fenced) eng->kda_pool.release_safe(slot, batch->step_epoch, false);
            else eng->kda_pool.release_immediate(slot, false);
        }
        seq.pending_spec_kda_slots.clear();
        seq.pending_spec_kda_gens.clear();
    }
    return SCHED_OK;
}

extern "C++" {
template <typename Batch>
static void fill_log_commit(SchedEngine* eng, const SchedSeqCommitReq* commits, uint32_t num_commits,
                            Batch& accepted) {
    using Mask = decltype(accepted.seqs[0].row_mask);
    for (uint32_t i = 0; i < num_commits; ++i) {
        const auto& cm = commits[i];
        auto& item = accepted.seqs[i];
        item.sid = cm.seq_id;
        item.in_slot = eng->seqs[cm.seq_id].kda_root_slot;
        item.out_slot = cm.accepted_count ? cm.winning_kda_slot : item.in_slot;
        for (uint32_t j = 0; j < cm.accepted_count; ++j)
            item.row_mask |= Mask(1) << cm.accepted_rows[j];
    }
}
}  // extern "C++"

// Steps of at most 16 rows keep the original 256-byte descriptor and entry point.
static SchedStatus launch_log_commit(SchedEngine* eng, const BatchedStepDescriptor* batch,
                                     const SchedSeqCommitReq* commits, uint32_t num_commits,
                                     const float* logs, const __nv_bfloat16* histories,
                                     uint64_t stride, cudaStream_t stream) {
    if (batch->num_rows > KIMI_MAX_DECODE_M) {
        SchedKdaLogBatchWide accepted{};
        fill_log_commit(eng, commits, num_commits, accepted);
        return sched_v7_launch_kda_commit_tree_logs_wide(eng, &accepted, num_commits, logs, histories,
                                                         stride, stream);
    }
    SchedKdaLogBatch accepted{};
    fill_log_commit(eng, commits, num_commits, accepted);
    return sched_v7_launch_batched_kda_commit_log(eng, &accepted, num_commits, logs, histories, stride, stream);
}

static SchedStatus write_accepted_rows(SchedEngine* eng, const BatchedStepDescriptor* batch,
                                       const SchedSeqCommitReq* commits, const CommitPlan* plans,
                                       uint32_t num_commits, const uint32_t* reserved_pages,
                                       const SchedStagedKv& kv, cudaStream_t stream) {
    kimi::sched::AcceptedKvRows rows{};
    uint32_t count = 0;
    for (uint32_t ci = 0; ci < num_commits; ++ci) {
        const auto& pl = plans[ci];
        if (batch->seqs[pl.slice_idx].is_prefill) continue;
        const auto& seq = eng->seqs[pl.seq_id];
        const auto& cm = commits[ci];
        for (uint32_t k = 0; k < cm.accepted_count; ++k) {
            const uint32_t pos = seq.committed_pos + k;
            const uint32_t page = pos >> SCHED_PAGE_SHIFT;
            rows.src[count] = cm.accepted_rows[k];
            rows.page[count] = page < seq.kv_pages.size() ? seq.kv_pages[page] :
                reserved_pages[pl.reserved_offset + (page - seq.kv_pages.size())];
            rows.offset[count++] = pos % SCHED_PAGE_TOKENS;
        }
    }
    return count ? kimi::sched::launch_accepted_kv(eng, kv, rows, count, stream) : SCHED_OK;
}

static void apply_batch_commits(SchedEngine* eng, const BatchedStepDescriptor* batch,
                                const SchedSeqCommitReq* commits, const CommitPlan* plans,
                                uint32_t num_commits, const uint32_t* reserved_pages,
                                uint32_t insert_prefix_cache) {
    // =========================================================================
    // PHASE 2: Infallible Host State Commit (ZERO early returns — 100% atomic!)
    //   Sub-pass 2a registers completed 256-token prefix blocks across all seqs
    //   BEFORE Sub-pass 2b retires any KDA slots at batch->step_epoch so intra-batch
    //   prefix-cache LRU eviction can never observe or reorder earlier seqs' retirements.
    // =========================================================================
    for (uint32_t ci = 0u; ci < num_commits; ci++) {
        const auto& cm  = commits[ci];
        const auto& pl  = plans[ci];
        const auto& slc = batch->seqs[pl.slice_idx];
        auto& seq       = eng->seqs[cm.seq_id];

        // Attach pre-reserved KV pages
        for (uint32_t k = 0u; k < pl.new_kv_pages; k++) {
            seq.append_page(reserved_pages[pl.reserved_offset + k]);
        }
        if (eng->cfg.allocate_gpu_slabs && pl.new_kv_pages > 0u) {
            seq.d_page_table_synced = static_cast<uint32_t>(seq.kv_pages.size());
        }

        // Advance sequence position & register completed 256-token blocks BEFORE retiring
        // non-winning speculative KDA slots so exact boundary checkpoints keep refcount >= 1!
        if (slc.is_prefill) {
            uint32_t old_blocks = seq.committed_pos >> SCHED_PAGE_SHIFT;
            seq.prefill_done  += cm.accepted_count;
            seq.committed_pos += cm.accepted_count;
            uint32_t new_blocks = seq.committed_pos >> SCHED_PAGE_SHIFT;
            if (insert_prefix_cache && new_blocks > old_blocks &&
                cm.winning_kda_slot != SCHED_INVALID_SLOT) {
                kimi::sched::prefix_cache_register_completed_blocks(eng, seq, cm.winning_kda_slot);
            }
            if (seq.prefill_done >= seq.prompt_len) {
                seq.state = SCHED_SEQ_DECODE;
            }
        } else {
            for (uint32_t k = 0u; k < cm.accepted_count; k++) {
                uint32_t pos = seq.committed_pos;
                if (pos >= seq.tokens.size()) {
                    seq.tokens.push_back(cm.accepted_tokens[k]);
                } else {
                    seq.tokens[pos] = cm.accepted_tokens[k];
                }
                seq.committed_pos++;
                seq.generated_tokens++;

                if (insert_prefix_cache && (seq.committed_pos & (SCHED_PAGE_TOKENS - 1u)) == 0u) {
                    uint32_t boundary_slot = batch->rows[cm.accepted_rows[k]].kda_out_slot;
                    if (boundary_slot != SCHED_INVALID_SLOT) {
                        kimi::sched::prefix_cache_register_completed_blocks(eng, seq, boundary_slot);
                    }
                }
            }
        }
    }

    for (uint32_t ci = 0u; ci < num_commits; ci++) {
        const auto& cm = commits[ci];
        const auto& pl = plans[ci];
        auto& seq      = eng->seqs[cm.seq_id];

        // 0-BYTE POINTER-SWAP KDA COMMIT + Generation-Safe Reclamation!
        if (pl.promotes_kda) {
            uint32_t old_root = seq.kda_root_slot;
            seq.kda_root_slot = cm.winning_kda_slot;
            seq.kda_root_gen  = eng->kda_pool.generation[cm.winning_kda_slot];
            if (old_root != SCHED_INVALID_SLOT && old_root != cm.winning_kda_slot) {
                eng->kda_pool.release_safe(old_root, batch->step_epoch, false);
            }
        }

        for (uint32_t s : seq.pending_spec_kda_slots) {
            if (s != seq.kda_root_slot && (!pl.promotes_kda || s != cm.winning_kda_slot)) {
                eng->kda_pool.release_safe(s, batch->step_epoch, false);
            }
        }
        seq.pending_spec_kda_slots.clear();
        seq.pending_spec_kda_gens.clear();

        if (cm.finish_seq || (seq.max_new_tokens > 0u && seq.generated_tokens >= seq.max_new_tokens)) {
            seq.state = SCHED_SEQ_FINISHED;
        }
    }
}

static SchedStatus reserve_single_decode_page(SchedEngine* eng, kimi::sched::SequenceState& seq,
                                               cudaStream_t stream) {
    uint32_t end_pos    = seq.committed_pos + 1u;
    uint32_t need_pages = (end_pos + SCHED_PAGE_TOKENS - 1u) >> SCHED_PAGE_SHIFT;
    uint32_t cur_pages  = static_cast<uint32_t>(seq.kv_pages.size());
    if (need_pages > eng->cfg.max_seq_pages) return SCHED_ERR_ADMISSION;
    if (need_pages > cur_pages) {
        uint32_t need_kv = need_pages - cur_pages;
        if (!eng->ensure_admission(need_kv, 0u, kimi::sched::repl_head_pages(seq, cur_pages, need_kv))) return SCHED_ERR_ADMISSION;
        uint32_t reserved[4] = {};
        std::vector<uint32_t> reserved_heap;
        uint32_t* rp = (need_kv <= 4u) ? reserved : nullptr;
        if (!rp) {
            reserved_heap.resize(need_kv);
            rp = reserved_heap.data();
        }
        bool alloc_ok = true;
        uint32_t got_kv = 0u;
        for (uint32_t k = 0u; k < need_kv; k++) {
            uint32_t p = kimi::sched::alloc_seq_page(eng->kv_pool, seq, cur_pages + k);
            if (p == SCHED_INVALID_SLOT) {
                alloc_ok = false;
                break;
            }
            rp[got_kv++] = p;
        }
        if (!alloc_ok) {
            for (uint32_t k = 0u; k < got_kv; k++) {
                eng->kv_pool.release_immediate(rp[k], false);
            }
            return SCHED_ERR_ADMISSION;
        }
        if (eng->cfg.allocate_gpu_slabs) {
            if (cudaMemcpyAsync(seq.d_page_table + cur_pages, rp,
                                need_kv * sizeof(uint32_t),
                                cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                for (uint32_t k = 0u; k < got_kv; k++) {
                    eng->kv_pool.release_immediate(rp[k], false);
                }
                return SCHED_ERR_CUDA;
            }
        }
        for (uint32_t k = 0u; k < need_kv; k++) {
            seq.append_page(rp[k]);
        }
        if (eng->cfg.allocate_gpu_slabs) {
            seq.d_page_table_synced = static_cast<uint32_t>(seq.kv_pages.size());
        }
    }
    return SCHED_OK;
}

static SchedStatus reserve_decode_tokens(
    SchedEngine* eng,
    const std::vector<uint32_t>& active_decode,
    const uint32_t* seq_tree_nodes,
    const int32_t* const* seq_parents,
    uint32_t default_budget,
    bool tree_log_decode)
{
    for (uint32_t sid : active_decode) {
        auto& seq = eng->seqs[sid];
        if (!seq.pending_spec_kda_slots.empty()) return SCHED_ERR_STATE;
        uint32_t want = (seq_tree_nodes && seq_tree_nodes[sid] > 0u)
                            ? seq_tree_nodes[sid]
                            : default_budget;
        const bool linear = !seq_parents || !seq_parents[sid];
        const uint32_t limit = tree_log_decode && linear ? SCHED_MAX_BATCH_ROWS : SCHED_MAX_TREE_PER_SEQ;
        want = std::min(want, std::min(limit, eng->cfg.max_batch_rows));
        if (want > 0u) {
            if (!reserve_tokens(seq, size_t(seq.committed_pos) + want)) return SCHED_ERR_OOM;
            const size_t need_pages = (size_t(seq.committed_pos) + want + SCHED_PAGE_TOKENS - 1u) >> SCHED_PAGE_SHIFT;
            if (need_pages > seq.kv_pages.capacity()) {
                try {
                    seq.kv_pages.reserve(std::max(need_pages, seq.kv_pages.capacity() * 2u));
                } catch (const std::bad_alloc&) {
                    try {
                        seq.kv_pages.reserve(need_pages);
                    } catch (const std::bad_alloc&) {
                        return SCHED_ERR_OOM;
                    }
                }
            }
        }
    }
    return SCHED_OK;
}

SchedStatus build_batch_impl(
    SchedEngine* eng,
    const uint8_t* allowed_mask,
    const uint32_t* seq_tree_nodes,
    const int32_t* const* seq_parents,
    const uint32_t* const* seq_tokens,
    uint32_t max_prefill_chunk_per_seq,
    float ema_accept_rate,
    BatchedStepDescriptor* out_batch,
    cudaStream_t stream,
    bool upload_arena_rows)
{
    if (!eng || !out_batch) return SCHED_ERR_INVALID_ARG;
    std::memset(out_batch, 0, sizeof(*out_batch));
    if (eng->fault != SCHED_OK) return SCHED_ERR_CUDA;  // sched_v7_fault_status

    // Poll GPU completion events & reclaim any retired KV/KDA/seq slots whose GPU epoch finished
    eng->reclaim_all(eng->completed_epoch);

    // Collect active sequences (DECODE prioritized first, then PREFILL for chunked interleaving)
    std::vector<uint32_t> active_decode, active_prefill;
    for (uint32_t sid = 0u; sid < eng->cfg.max_seqs; sid++) {
        if (allowed_mask && !allowed_mask[sid]) continue;
        const auto& s = eng->seqs[sid];
        if (s.state == SCHED_SEQ_DECODE) active_decode.push_back(sid);
        else if (s.state == SCHED_SEQ_PREFILL) active_prefill.push_back(sid);
    }

    uint32_t C = static_cast<uint32_t>(active_decode.size() + active_prefill.size());
    out_batch->concurrency_C = C;
#if KIMI_PARTIAL_TIP_CACHE
    eng->reservation_blocked = false;
#endif
    if (C == 0u) return SCHED_OK;

    eng->current_epoch++;
    out_batch->step_epoch = eng->current_epoch;

    SchedAdaptivePlan plan = sched_v7_adaptive_tree_budget(C, ema_accept_rate, eng->cfg.max_batch_rows);
    uint32_t prefill_cap = (max_prefill_chunk_per_seq > 0u) ? max_prefill_chunk_per_seq : 16u;

    if (eng->cfg.tree_log_decode && active_prefill.empty() && seq_tree_nodes) {
        uint32_t rows = 0u;
        for (auto sid : active_decode) rows += std::min(SCHED_MAX_BATCH_ROWS,
            seq_tree_nodes[sid] ? seq_tree_nodes[sid] : plan.budget_per_seq);
        out_batch->tree_log_decode = rows > C && C <= KIMI_MAX_DECODE_M && rows <= eng->cfg.max_batch_rows;
    }
    // Reserve decode host token storage upfront so commit cannot fail with OOM after TP6 forward.
    if (SchedStatus rst = reserve_decode_tokens(eng, active_decode, seq_tree_nodes, seq_parents,
                                                plan.budget_per_seq, out_batch->tree_log_decode != 0u);
        rst != SCHED_OK) {
        return rst;
    }
    uint32_t row_cursor = 0u;
    uint32_t seq_cursor = 0u;
    [[maybe_unused]] uint32_t attempted = 0u;

    // 1) Schedule active DECODE sequences (with adaptive or explicit SpecTree topology!)
    for (uint32_t sid : active_decode) {
        if (row_cursor >= eng->cfg.max_batch_rows) break;
        auto& seq = eng->seqs[sid];
        if (!seq.pending_spec_kda_slots.empty()) return SCHED_ERR_STATE;

        uint32_t want_nodes = (seq_tree_nodes && seq_tree_nodes[sid] > 0u)
                                  ? seq_tree_nodes[sid]
                                  : plan.budget_per_seq;
        // A null parent array explicitly describes a linear continuation. Branching
        // trees retain the small mask and shared-memory traversal contract.
        const bool linear = !seq_parents || !seq_parents[sid];
        const uint32_t limit = out_batch->tree_log_decode && linear ? SCHED_MAX_BATCH_ROWS : SCHED_MAX_TREE_PER_SEQ;
        want_nodes = std::min(want_nodes, limit);
        uint32_t rem_rows = eng->cfg.max_batch_rows - row_cursor;
        if (want_nodes > rem_rows) want_nodes = rem_rows;
        if (want_nodes == 0u) break;
        ++attempted;

        const bool logged = out_batch->tree_log_decode != 0u;
        const uint32_t root = seq.kda_root_slot;
        if (logged) {
            want_nodes = std::min(want_nodes, SCHED_PAGE_TOKENS - (seq.committed_pos % SCHED_PAGE_TOKENS));
            if (!eng->private_root(root) && eng->kda_pool.free_list.empty())
                sched_v7_prefix_cache_reclaim_kda_slots(eng, 1u);
        } else {
            while (want_nodes > 1u && !eng->ensure_admission(0u, want_nodes)) --want_nodes;
        }
        // A logged output or a one-row in-place decode may reuse a root made private by eviction.
        const bool inplace = want_nodes == 1u && eng->inplace_non_speculative;
        const uint32_t slots = logged ? 1u : want_nodes;
        if (!((logged || inplace) && eng->private_root(root)) &&
            !eng->ensure_admission(0u, slots
#if KIMI_PARTIAL_TIP_CACHE
                                   , 0u, (logged || inplace) ? root : SCHED_INVALID_SLOT
#endif
                                   )) continue;
        const bool use_root = (logged || inplace) && eng->private_root(root);
        if (use_root && inplace) {
            // Host token storage was reserved up front. Reserve KV before writing the root.
            const SchedStatus st = reserve_single_decode_page(eng, seq, stream);
            if (st == SCHED_ERR_ADMISSION) continue;
            if (st != SCHED_OK) return st;
        }
        if (use_root || logged) {
            const uint32_t out = use_root ? root : eng->kda_pool.alloc_slot();
            if (out == SCHED_INVALID_SLOT) continue;
            seq.pending_spec_kda_slots.assign(1u, out);
            seq.pending_spec_kda_gens.assign(1u, eng->kda_pool.generation[out]);
        } else {
            // Allocate ephemeral KDA output slots for each tree node (NEVER mutates seq.kda_root_slot!)
            seq.pending_spec_kda_slots.resize(want_nodes);
            seq.pending_spec_kda_gens.resize(want_nodes);
            for (uint32_t j = 0u; j < want_nodes; j++) {
                uint64_t g = 0ull;
                uint32_t sl = eng->kda_pool.alloc_slot(&g);
                if (sl == SCHED_INVALID_SLOT) {
                    for (uint32_t k = 0u; k < j; k++) {
                        eng->kda_pool.release_immediate(seq.pending_spec_kda_slots[k], false);
                    }
                    seq.pending_spec_kda_slots.clear();
                    seq.pending_spec_kda_gens.clear();
                    want_nodes = 0u;
                    break;
                }
                seq.pending_spec_kda_slots[j] = sl;
                seq.pending_spec_kda_gens[j]  = g;
            }
            if (want_nodes == 0u) continue;
        }

        uint32_t r0 = row_cursor;
        uint32_t node_depths[SCHED_MAX_BATCH_ROWS] = {};
        uint32_t node_masks[SCHED_MAX_BATCH_ROWS]  = {};

        for (uint32_t j = 0u; j < want_nodes; j++) {
            int32_t local_p = (seq_parents && seq_parents[sid]) ? seq_parents[sid][j] : (int32_t(j) - 1);
            if (j == 0u) local_p = -1;
            if (local_p >= int32_t(j)) local_p = int32_t(j) - 1;

            node_depths[j] = (local_p < 0) ? 0u : (node_depths[local_p] + 1u);
            node_masks[j]  = want_nodes > SCHED_MAX_TREE_PER_SEQ ? 0u :
                (1u << j) | ((local_p < 0) ? 0u : node_masks[local_p]);

            uint32_t tok = (seq_tokens && seq_tokens[sid])
                               ? seq_tokens[sid][j]
                               : (seq.tokens.empty() ? 0u : seq.tokens.back());

            auto& rd = out_batch->rows[row_cursor++];
            rd.seq_id           = sid;
            rd.node_id          = j;
            rd.parent_row       = (local_p < 0) ? -1 : int32_t(r0 + uint32_t(local_p));
            rd.abs_pos          = seq.committed_pos + node_depths[j];
            rd.token_id         = tok;
            rd.kda_in_slot      = (local_p < 0) ? seq.kda_root_slot : seq.pending_spec_kda_slots[logged ? 0u : local_p];
            rd.kda_out_slot     = seq.pending_spec_kda_slots[logged ? 0u : j];
            rd.ancestor_mask    = node_masks[j];
            rd.kv_phys_page     = SCHED_INVALID_SLOT;  // Staged until commit!
            rd.kv_page_off      = 0u;
            rd.flags            = (want_nodes > 1u) ? (1u << 1) : 0u;
            rd.kv_page_table_ptr = reinterpret_cast<uint64_t>(seq.d_page_table);
        }

        auto& slc = out_batch->seqs[seq_cursor++];
        slc.seq_id           = sid;
        slc.row_start        = r0;
        slc.row_count        = want_nodes;
        slc.is_prefill       = 0u;
        slc.draft_budget     = want_nodes;
        slc.kda_root_slot_in = seq.kda_root_slot;
    }

    // 2) Interleave chunked PREFILL sequences into remaining row budget!
    for (uint32_t sid : active_prefill) {
        if (row_cursor >= eng->cfg.max_batch_rows) break;
        auto& seq = eng->seqs[sid];
        if (!seq.pending_spec_kda_slots.empty()) return SCHED_ERR_STATE;

        uint32_t rem_prompt = seq.prompt_len - seq.prefill_done;
        if (rem_prompt == 0u) {
            seq.state = SCHED_SEQ_DECODE;
            continue;
        }
        // Align chunk cleanly to 256-token block boundary so Prefix-Tree Cache gets exact KDA snapshots!
        uint32_t to_blk_end = SCHED_PAGE_TOKENS - (seq.prefill_done & (SCHED_PAGE_TOKENS - 1u));
        uint32_t rem_rows   = eng->cfg.max_batch_rows - row_cursor;
        uint32_t chunk      = std::min({rem_prompt, to_blk_end, prefill_cap, rem_rows});
        if (chunk == 0u) break;
        ++attempted;

        // Prefill chunk uses 0 new KDA slots when in-place non-speculative KDA is safe,
        // else 1 ephemeral KDA slot (updated sequentially along the chunk!).
        // PLUS check if we need a new KV page for `seq.prefill_done`!
        uint32_t lp = seq.prefill_done >> SCHED_PAGE_SHIFT;
        uint32_t need_kv = (lp >= seq.kv_pages.size()) ? 1u : 0u;
#if KIMI_PARTIAL_TIP_CACHE
        const uint32_t root = eng->inplace_non_speculative ? seq.kda_root_slot : SCHED_INVALID_SLOT;
        if (!eng->ensure_admission(need_kv, 1u, kimi::sched::repl_head_pages(seq, lp, need_kv), root)) continue;
        const bool can_inplace_pf_kda = eng->private_root(root);
#else
        const bool can_inplace_pf_kda =
            (eng->inplace_non_speculative != 0u) &&
            (seq.kda_root_slot != SCHED_INVALID_SLOT) &&
            (seq.kda_root_slot < eng->kda_pool.total_slots) &&
            (eng->kda_pool.refcount[seq.kda_root_slot] == 1u) &&
            (eng->kda_pool.in_prefix_cache[seq.kda_root_slot] == 0u);
        uint32_t need_kda = can_inplace_pf_kda ? 0u : 1u;
        if (!eng->ensure_admission(need_kv, need_kda, kimi::sched::repl_head_pages(seq, lp, need_kv))) continue;
#endif

        if (need_kv) {
            uint32_t p = kimi::sched::alloc_seq_page(eng->kv_pool, seq, static_cast<uint32_t>(seq.kv_pages.size()));
            if (p == SCHED_INVALID_SLOT) continue;
            if (eng->cfg.allocate_gpu_slabs && seq.kv_pages.size() < eng->cfg.max_seq_pages) {
                if (cudaMemcpyAsync(seq.d_page_table + seq.kv_pages.size(), &p,
                                    sizeof(uint32_t), cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                    eng->kv_pool.release_immediate(p, false);
                    return SCHED_ERR_CUDA;
                }
            }
            seq.append_page(p);
            if (eng->cfg.allocate_gpu_slabs) {
                seq.d_page_table_synced = static_cast<uint32_t>(seq.kv_pages.size());
            }
        }

        uint32_t chunk_kda_slot = seq.kda_root_slot;
        if (can_inplace_pf_kda) {
            seq.pending_spec_kda_slots.push_back(chunk_kda_slot);
            seq.pending_spec_kda_gens.push_back(eng->kda_pool.generation[chunk_kda_slot]);
        } else {
            uint64_t chunk_gen = 0ull;
            chunk_kda_slot = eng->kda_pool.alloc_slot(&chunk_gen);
            if (chunk_kda_slot == SCHED_INVALID_SLOT) continue;
            seq.pending_spec_kda_slots.push_back(chunk_kda_slot);
            seq.pending_spec_kda_gens.push_back(chunk_gen);
        }

        uint32_t phys_page = seq.kv_pages[lp];
        uint32_t r0 = row_cursor;
        for (uint32_t k = 0u; k < chunk; k++) {
            uint32_t pos = seq.prefill_done + k;
            auto& rd = out_batch->rows[row_cursor++];
            rd.seq_id           = sid;
            rd.node_id          = k;
            rd.parent_row       = (k == 0u) ? -1 : int32_t(r0 + k - 1u);
            rd.abs_pos          = pos;
            rd.token_id         = seq.tokens[pos];
            rd.kda_in_slot      = (k == 0u) ? seq.kda_root_slot : chunk_kda_slot;
            rd.kda_out_slot     = chunk_kda_slot;
            rd.ancestor_mask    = (k < 32u) ? ((2u << k) - 1u) : 0xFFFFFFFFu;
            rd.kv_phys_page     = phys_page;
            rd.kv_page_off      = pos & (SCHED_PAGE_TOKENS - 1u);
            rd.flags            = 1u | (1u << 2);  // is_prefill | write_kv_direct
            rd.kv_page_table_ptr = reinterpret_cast<uint64_t>(seq.d_page_table);
        }

        auto& slc = out_batch->seqs[seq_cursor++];
        slc.seq_id           = sid;
        slc.row_start        = r0;
        slc.row_count        = chunk;
        slc.is_prefill       = 1u;
        slc.draft_budget     = chunk;
        slc.kda_root_slot_in = seq.kda_root_slot;
    }

#if KIMI_PARTIAL_TIP_CACHE
    eng->reservation_blocked = attempted > seq_cursor;
#endif
    out_batch->num_rows = row_cursor;
    out_batch->num_seqs = seq_cursor;

    // P0 #1: Never silently return SCHED_OK with 0 scheduled rows while active sequences exist!
    if (C > 0u && row_cursor == 0u) {
        return SCHED_ERR_ADMISSION;
    }

    // Upload heterogeneous row descriptors to the ONE shared ExecutionArena on GPU
    // (Phase 2a B4: skip unused pageable H2D copy on sched_v7_build_batch_active unless opted in)
    if (upload_arena_rows && eng->cfg.allocate_gpu_slabs && row_cursor > 0u) {
        if (cudaMemcpyAsync(eng->arena.d_rows, out_batch->rows,
                            row_cursor * sizeof(SchedRowDesc),
                            cudaMemcpyHostToDevice, stream) != cudaSuccess) {
            return SCHED_ERR_CUDA;
        }
    }

    return SCHED_OK;
}

}  // namespace

SchedStatus sched_v7_build_batch(
    SchedEngine* eng,
    const uint32_t* seq_tree_nodes,
    const int32_t* const* seq_parents,
    const uint32_t* const* seq_tokens,
    uint32_t max_prefill_chunk_per_seq,
    float ema_accept_rate,
    BatchedStepDescriptor* out_batch,
    cudaStream_t stream)
{
    return build_batch_impl(
        eng, nullptr, seq_tree_nodes, seq_parents, seq_tokens,
        max_prefill_chunk_per_seq, ema_accept_rate, out_batch, stream, true);
}

SchedStatus sched_v7_build_batch_active(
    SchedEngine* eng,
    const uint32_t* active_seq_ids,
    uint32_t num_active_seqs,
    const uint32_t* seq_tree_nodes,
    const int32_t* const* seq_parents,
    const uint32_t* const* seq_tokens,
    uint32_t max_prefill_chunk_per_seq,
    float ema_accept_rate,
    BatchedStepDescriptor* out_batch,
    cudaStream_t stream)
{
    if (!eng || !out_batch) return SCHED_ERR_INVALID_ARG;
    if (num_active_seqs == 0u) {
        std::memset(out_batch, 0, sizeof(*out_batch));
        return SCHED_OK;
    }
    if (!active_seq_ids || num_active_seqs > eng->cfg.max_seqs) {
        return SCHED_ERR_INVALID_ARG;
    }
    uint8_t mask[SCHED_MAX_SEQS] = {};
    for (uint32_t i = 0u; i < num_active_seqs; i++) {
        uint32_t sid = active_seq_ids[i];
        if (sid >= eng->cfg.max_seqs || mask[sid] != 0u) {
            return SCHED_ERR_INVALID_ARG;
        }
        const auto& s = eng->seqs[sid];
        if (s.state != SCHED_SEQ_DECODE && s.state != SCHED_SEQ_PREFILL) {
            return SCHED_ERR_STATE;
        }
        mask[sid] = 1u;
    }
    return build_batch_impl(
        eng, mask, seq_tree_nodes, seq_parents, seq_tokens,
        max_prefill_chunk_per_seq, ema_accept_rate, out_batch, stream, false);
}

SchedStatus sched_v7_commit_batch(
    SchedEngine* eng,
    const BatchedStepDescriptor* batch,
    const SchedSeqCommitReq* commits,
    uint32_t num_commits,
    uint32_t insert_prefix_cache,
    cudaStream_t stream)
{
    return sched_v7_commit_batch_with_logs(eng, batch, commits, num_commits, insert_prefix_cache,
                                           nullptr, nullptr, 0, stream);
}

SchedStatus sched_v7_commit_batch_with_logs(
    SchedEngine* eng,
    const BatchedStepDescriptor* batch,
    const SchedSeqCommitReq* commits,
    uint32_t num_commits,
    uint32_t insert_prefix_cache,
    const float* logs, const __nv_bfloat16* histories, uint64_t stride, cudaStream_t stream)
{
    return sched_v7_commit_staged_batch(eng, batch, commits, num_commits, insert_prefix_cache,
                                        nullptr, logs, histories, stride, stream);
}

SchedStatus sched_v7_commit_staged_batch(
    SchedEngine* eng, const BatchedStepDescriptor* batch, const SchedSeqCommitReq* commits,
    uint32_t num_commits, uint32_t insert_prefix_cache, const SchedStagedKv* kv,
    const float* logs, const __nv_bfloat16* histories, uint64_t stride, cudaStream_t stream)
{
    if (!eng || !batch || (!commits && num_commits > 0u)) return SCHED_ERR_INVALID_ARG;
    if (batch->num_rows > eng->cfg.max_batch_rows || batch->num_seqs > eng->cfg.max_seqs) {
        return SCHED_ERR_INVALID_ARG;
    }
    if (batch->tree_log_decode && (!logs || !histories || batch->num_rows > SCHED_MAX_BATCH_ROWS ||
                                   num_commits > KIMI_MAX_DECODE_M))
        return SCHED_ERR_INVALID_ARG;
    if (kv && (!eng->cfg.allocate_gpu_slabs || kv->row_stride < batch->num_rows)) return SCHED_ERR_INVALID_ARG;
    if (num_commits == 0u) return SCHED_OK;
    if (num_commits > eng->cfg.max_seqs) return SCHED_ERR_INVALID_ARG;

    // Poll any completed GPU events first before validating / reserving resources
    eng->reclaim_all(eng->completed_epoch);

    // =========================================================================
    // PHASE 1: Pure Read-Only Validation & Upfront Resource Reservation
    //   ZERO sequence state or device root is mutated until EVERY sequence in
    //   `commits[0..num_commits-1]` passes ALL invariants and reserves its KV!
    // =========================================================================
    uint32_t slice_for_seq[SCHED_MAX_SEQS];
    for (uint32_t i = 0u; i < SCHED_MAX_SEQS; i++) slice_for_seq[i] = SCHED_INVALID_SEQ;
    for (uint32_t si = 0u; si < batch->num_seqs; si++) {
        const auto& slc = batch->seqs[si];
        if (slc.seq_id >= eng->cfg.max_seqs || slice_for_seq[slc.seq_id] != SCHED_INVALID_SEQ ||
            slc.row_count == 0u || slc.row_start > batch->num_rows ||
            slc.row_count > batch->num_rows - slc.row_start) {
            return SCHED_ERR_INVALID_ARG;
        }
        slice_for_seq[slc.seq_id] = si;
    }

    CommitPlan plans[SCHED_MAX_SEQS] = {};
    bool seen_commit[SCHED_MAX_SEQS] = {};
    bool checkpoint_needs_sync = false;
    uint32_t total_new_kv_pages = 0u;
    kimi::sched::HeadDemand head_pages = 0u;

    for (uint32_t ci = 0u; ci < num_commits; ci++) {
        const auto& cm = commits[ci];
        if (cm.seq_id >= eng->cfg.max_seqs || seen_commit[cm.seq_id]) {
            return SCHED_ERR_INVALID_ARG;
        }
        seen_commit[cm.seq_id] = true;

        uint32_t si = slice_for_seq[cm.seq_id];
        if (si == SCHED_INVALID_SEQ) return SCHED_ERR_INVALID_ARG;
        const auto& slc = batch->seqs[si];
        const auto& seq = eng->seqs[cm.seq_id];

        // Sequence lifecycle must match the batch slice type
        if (slc.is_prefill) {
            if (seq.state != SCHED_SEQ_PREFILL) return SCHED_ERR_STATE;
        } else {
            if (seq.state != SCHED_SEQ_DECODE) return SCHED_ERR_STATE;
        }

        // Verify sequence's committed KDA root slot & generation still match batch entry
        if (seq.kda_root_slot == SCHED_INVALID_SLOT ||
            seq.kda_root_slot >= eng->kda_pool.total_slots ||
            seq.kda_root_slot != slc.kda_root_slot_in ||
            eng->kda_pool.refcount[seq.kda_root_slot] == 0u ||
            seq.kda_root_gen != eng->kda_pool.generation[seq.kda_root_slot]) {
            return SCHED_ERR_STATE;
        }

        // Sequence must have active pending speculative/prefill KDA slots from build_batch
        if (seq.pending_spec_kda_slots.empty() ||
            seq.pending_spec_kda_slots.size() != seq.pending_spec_kda_gens.size()) {
            return SCHED_ERR_STATE;
        }

        auto is_valid_pending_slot = [&](uint32_t slot) -> bool {
            if (slot >= eng->kda_pool.total_slots || eng->kda_pool.refcount[slot] == 0u) {
                return false;
            }
            for (size_t pi = 0; pi < seq.pending_spec_kda_slots.size(); pi++) {
                if (seq.pending_spec_kda_slots[pi] == slot) {
                    return eng->kda_pool.generation[slot] == seq.pending_spec_kda_gens[pi];
                }
            }
            return false;
        };

        if (cm.accepted_count > slc.row_count || cm.accepted_count > SCHED_MAX_BATCH_ROWS) {
            return SCHED_ERR_INVALID_ARG;
        }

        if (slc.is_prefill) {
            if (seq.committed_pos != seq.prefill_done) return SCHED_ERR_STATE;
            // P0 #3: All rows in a prefill chunk sequentially overwrite a single KDA slot, so
            // committing a partial chunk (0 < accepted_count < row_count) would promote unaccepted
            // KDA state. Only full-chunk (row_count) or full-reject (0) commits are valid!
            if (cm.accepted_count != 0u && cm.accepted_count != slc.row_count) {
                return SCHED_ERR_INVALID_ARG;
            }
            if (cm.accepted_count > seq.prompt_len - seq.prefill_done) {
                return SCHED_ERR_INVALID_ARG;
            }
        }

        CommitPlan& pl = plans[ci];
        pl.seq_id          = cm.seq_id;
        pl.slice_idx       = si;
        pl.new_kv_pages    = 0u;
        pl.reserved_offset = total_new_kv_pages;
        pl.promotes_kda    = false;

        if (cm.accepted_count == 0u) {
            if (cm.winning_kda_slot != SCHED_INVALID_SLOT) return SCHED_ERR_INVALID_ARG;
            continue;
        }

        // Validate every accepted row index, parent chain, abs_pos, and KDA slot/generation!
        for (uint32_t k = 0u; k < cm.accepted_count; k++) {
            uint32_t r = cm.accepted_rows[k];
            if (r < slc.row_start || r >= slc.row_start + slc.row_count) {
                return SCHED_ERR_INVALID_ARG;
            }
            const auto& rd = batch->rows[r];
            if (rd.seq_id != cm.seq_id) return SCHED_ERR_INVALID_ARG;
            if (rd.abs_pos != seq.committed_pos + k) return SCHED_ERR_INVALID_ARG;

            if (k == 0u) {
                if (rd.parent_row != -1 || rd.kda_in_slot != seq.kda_root_slot) {
                    return SCHED_ERR_INVALID_ARG;
                }
            } else {
                uint32_t prev_r = cm.accepted_rows[k - 1u];
                if (rd.parent_row != int32_t(prev_r) ||
                    rd.kda_in_slot != batch->rows[prev_r].kda_out_slot) {
                    return SCHED_ERR_INVALID_ARG;
                }
            }

            if (!is_valid_pending_slot(rd.kda_out_slot)) return SCHED_ERR_STATE;

            if (slc.is_prefill) {
                uint32_t lp = rd.abs_pos >> SCHED_PAGE_SHIFT;
                if (lp >= seq.kv_pages.size() || rd.kv_phys_page != seq.kv_pages[lp]) {
                    return SCHED_ERR_STATE;
                }
            }
        }

        // Validate winning_kda_slot matches the final accepted row's kda_out_slot & generation!
        uint32_t last_row = cm.accepted_rows[cm.accepted_count - 1u];
        if (cm.winning_kda_slot == SCHED_INVALID_SLOT ||
            cm.winning_kda_slot != batch->rows[last_row].kda_out_slot) {
            return SCHED_ERR_INVALID_ARG;
        }
        if (!is_valid_pending_slot(cm.winning_kda_slot)) return SCHED_ERR_STATE;

        // Calculate upfront KV pages required for decode sequences
        if (!slc.is_prefill) {
            uint32_t end_pos    = seq.committed_pos + cm.accepted_count;
            checkpoint_needs_sync |= (kv || batch->tree_log_decode) && insert_prefix_cache &&
                                     (end_pos >> SCHED_PAGE_SHIFT) != (seq.committed_pos >> SCHED_PAGE_SHIFT);
            uint32_t need_pages = (end_pos + SCHED_PAGE_TOKENS - 1u) >> SCHED_PAGE_SHIFT;
            if (need_pages > eng->cfg.max_seq_pages) return SCHED_ERR_ADMISSION;
            uint32_t cur_pages  = static_cast<uint32_t>(seq.kv_pages.size());
            if (need_pages > cur_pages) {
                pl.new_kv_pages = need_pages - cur_pages;
                total_new_kv_pages += pl.new_kv_pages;
                head_pages += kimi::sched::repl_head_pages(seq, cur_pages, pl.new_kv_pages);
            }
        }
        pl.promotes_kda = true;
    }

    for (uint32_t ci = 0u; ci < num_commits; ci++) {
        auto& seq = eng->seqs[commits[ci].seq_id];
        if (!batch->seqs[plans[ci].slice_idx].is_prefill &&
            !reserve_tokens(seq, size_t(seq.committed_pos) + commits[ci].accepted_count)) return SCHED_ERR_OOM;
    }

    // Reserve ALL required new KV pages upfront across ALL sequences in this batch (stack-bounded, zero heap alloc)!
    constexpr uint32_t kMaxCommitPages = SCHED_MAX_SEQS * 2u;
    uint32_t reserved_pages[kMaxCommitPages] = {};
    uint32_t reserved_count = 0u;
    if (total_new_kv_pages > 0u) {
        if (total_new_kv_pages > kMaxCommitPages) return SCHED_ERR_STATE;
        if (!eng->ensure_admission(total_new_kv_pages, 0u, head_pages)) {
            return SCHED_ERR_ADMISSION;
        }
        for (uint32_t ci = 0u; ci < num_commits; ci++) {
            const auto& pl = plans[ci];
            if (pl.new_kv_pages == 0u) continue;
            uint32_t base_blk = static_cast<uint32_t>(eng->seqs[pl.seq_id].kv_pages.size());
            for (uint32_t k = 0u; k < pl.new_kv_pages; k++) {
                uint32_t p = kimi::sched::alloc_seq_page(eng->kv_pool, eng->seqs[pl.seq_id], base_blk + k);
                if (p == SCHED_INVALID_SLOT) {
                    for (uint32_t r = 0u; r < reserved_count; r++) eng->kv_pool.release_immediate(reserved_pages[r], false);
                    return SCHED_ERR_ADMISSION;
                }
                reserved_pages[reserved_count++] = p;
            }
        }
    }

    // Build pointer-swap arrays & submit GPU updates BEFORE mutating host metadata
    if (eng->cfg.allocate_gpu_slabs) {
        for (uint32_t ci = 0u; ci < num_commits; ci++) {
            const auto& pl = plans[ci];
            if (pl.new_kv_pages == 0u) continue;
            const auto& seq = eng->seqs[pl.seq_id];
            if (cudaMemcpyAsync(seq.d_page_table + seq.kv_pages.size(),
                                reserved_pages + pl.reserved_offset,
                                pl.new_kv_pages * sizeof(uint32_t),
                                cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                for (uint32_t r = 0u; r < reserved_count; r++) eng->kv_pool.release_immediate(reserved_pages[r], false);
                return SCHED_ERR_CUDA;
            }
        }
        auto rollback_writes = [&](SchedStatus error) {
            // Submitted KV can still reference reservations even if the KDA launch failed.
            if (kv && cudaStreamSynchronize(stream) != cudaSuccess) return SCHED_ERR_CUDA;
            for (uint32_t r = 0u; r < reserved_count; r++) eng->kv_pool.release_immediate(reserved_pages[r]);
            return error;
        };
        if (kv) {
            auto status = write_accepted_rows(eng, batch, commits, plans, num_commits, reserved_pages, *kv, stream);
            if (status != SCHED_OK) return rollback_writes(status);
        }
        if (batch->tree_log_decode) {
            auto status = launch_log_commit(eng, batch, commits, num_commits, logs, histories, stride, stream);
            if (status != SCHED_OK) return rollback_writes(status);
        } else {
            uint32_t swap_seqs[SCHED_MAX_SEQS], swap_slots[SCHED_MAX_SEQS], count = 0u;
            for (uint32_t ci = 0u; ci < num_commits; ++ci) {
                const auto& cm = commits[ci];
                if (plans[ci].promotes_kda && cm.winning_kda_slot != eng->seqs[cm.seq_id].kda_root_slot) {
                    swap_seqs[count] = cm.seq_id;
                    swap_slots[count++] = cm.winning_kda_slot;
                }
            }
            if (count) {
                auto st = sched_v7_launch_pointer_swap_commit(eng, swap_seqs, swap_slots, count, stream);
                if (st != SCHED_OK) return rollback_writes(st);
            }
        }
        SchedStatus est = eng->record_epoch_event(batch->step_epoch, stream);
        // The device roots may already have changed. Complete submitted work
        // synchronously if the epoch event could not be allocated or recorded.
        if ((est != SCHED_OK || checkpoint_needs_sync) && cudaStreamSynchronize(stream) != cudaSuccess)
            return SCHED_ERR_CUDA;
    }

    apply_batch_commits(eng, batch, commits, plans, num_commits, reserved_pages, insert_prefix_cache);
    return SCHED_OK;
}

static SchedStatus prepare_writable_root(SchedEngine* eng, uint32_t seq_id, uint32_t* out_writable_slot,
                                         cudaStream_t stream, [[maybe_unused]] bool wait_for_swap) {
    if (!eng || !out_writable_slot || seq_id >= eng->cfg.max_seqs) return SCHED_ERR_INVALID_ARG;
    if (eng->fault != SCHED_OK) return SCHED_ERR_CUDA;  // sched_v7_fault_status
    auto& seq = eng->seqs[seq_id];
    if (seq.state == SCHED_SEQ_FREE || seq.state == SCHED_SEQ_RETIRED ||
        seq.kda_root_slot == SCHED_INVALID_SLOT ||
        seq.kda_root_slot >= eng->kda_pool.total_slots) {
        return SCHED_ERR_STATE;
    }
    if (eng->private_root(seq.kda_root_slot)) {
        *out_writable_slot = seq.kda_root_slot;
        return SCHED_OK;
    }
#if KIMI_PARTIAL_TIP_CACHE
    const bool room = eng->ensure_admission(0u, 1u, 0u, seq.kda_root_slot);
    if (eng->fault != SCHED_OK) return eng->fault;
    if (eng->private_root(seq.kda_root_slot)) {
        *out_writable_slot = seq.kda_root_slot;
        return SCHED_OK;
    }
#else
    const bool room = eng->ensure_admission(0u, 1u);
#endif
    if (!room) return SCHED_ERR_ADMISSION;
    uint64_t ng = 0ull;
    uint32_t ns = eng->kda_pool.alloc_slot(&ng);
    if (ns == SCHED_INVALID_SLOT) return SCHED_ERR_ADMISSION;

    uint64_t rep = ++eng->current_epoch;
    if (eng->cfg.allocate_gpu_slabs) {
        SchedStatus cst = sched_v7_launch_kda_slot_copy(eng, ns, seq.kda_root_slot, stream);
        if (cst != SCHED_OK) {
            eng->kda_pool.release_immediate(ns, false);
            return cst;
        }
        SchedStatus sst = sched_v7_launch_pointer_swap_commit(eng, &seq_id, &ns, 1u, stream);
#if KIMI_PREFILL_SUPERCHUNK
        // A wide prepare can complete its single root swap here without allocating a queued epoch event.
        if (wait_for_swap && sst == SCHED_OK)
            sst = cudaStreamSynchronize(stream) == cudaSuccess ? SCHED_OK : SCHED_ERR_CUDA;
        else
#endif
        if (sst == SCHED_OK) sst = eng->record_epoch_event(rep, stream);
        if (sst != SCHED_OK) {
            // A submitted swap may already point at ns. Keep it allocated if rollback fails.
            auto restore = cudaMemcpyAsync(eng->arena.d_seq_kda_roots + seq_id, &seq.kda_root_slot,
                                           sizeof(seq.kda_root_slot), cudaMemcpyHostToDevice, stream);
            if (cudaStreamSynchronize(stream) != cudaSuccess || restore != cudaSuccess)
                return SCHED_ERR_CUDA;
            eng->kda_pool.release_immediate(ns, false);
            return sst;
        }
    }
    uint32_t old_root = seq.kda_root_slot;
    seq.kda_root_slot = ns;
    seq.kda_root_gen  = ng;
    eng->kda_pool.release_safe(old_root, rep, false);
    *out_writable_slot = ns;
    return SCHED_OK;
}

SchedStatus sched_v7_prepare_writable_kda_root(SchedEngine* eng, uint32_t seq_id, uint32_t* out_writable_slot,
                                              cudaStream_t stream) {
    return prepare_writable_root(eng, seq_id, out_writable_slot, stream, false);
}

SchedStatus sched_v7_fast_c1_commit(
    SchedEngine* eng,
    uint32_t seq_id,
    const uint32_t* tokens,
    uint32_t count,
    uint32_t is_prefill,
    uint32_t register_prefix_block,
    uint32_t* out_kda_sync_slot,
    uint32_t* out_need_kda_sync,
    cudaStream_t stream)
{
    if (!eng || count == 0u || seq_id >= eng->cfg.max_seqs || (!is_prefill && !tokens)) {
        return SCHED_ERR_INVALID_ARG;
    }
    auto& seq = eng->seqs[seq_id];
    if (is_prefill) {
        if (seq.state != SCHED_SEQ_PREFILL || seq.committed_pos != seq.prefill_done ||
            count > seq.prompt_len - seq.prefill_done) {
            return SCHED_ERR_STATE;
        }
    } else if (seq.state != SCHED_SEQ_DECODE) {
        return SCHED_ERR_STATE;
    }
    if (!seq.pending_spec_kda_slots.empty() ||
        seq.kda_root_slot == SCHED_INVALID_SLOT ||
        seq.kda_root_slot >= eng->kda_pool.total_slots) {
        return SCHED_ERR_STATE;
    }

    uint32_t end_pos    = seq.committed_pos + count;
    if (!is_prefill && !reserve_tokens(seq, end_pos)) return SCHED_ERR_OOM;
    uint32_t need_pages = (end_pos + SCHED_PAGE_TOKENS - 1u) >> SCHED_PAGE_SHIFT;
    if (need_pages > eng->cfg.max_seq_pages) return SCHED_ERR_ADMISSION;
    uint32_t cur_pages  = static_cast<uint32_t>(seq.kv_pages.size());
    uint32_t new_kv_pages = (need_pages > cur_pages) ? (need_pages - cur_pages) : 0u;

    uint32_t reserved_pages[16];
    std::vector<uint32_t> reserved_heap;
    uint32_t* rp_ptr = reserved_pages;
    if (new_kv_pages > 0u) {
        if (!eng->ensure_admission(new_kv_pages, 0u, kimi::sched::repl_head_pages(seq, cur_pages, new_kv_pages))) return SCHED_ERR_ADMISSION;
        if (new_kv_pages > 16u) {
            reserved_heap.resize(new_kv_pages);
            rp_ptr = reserved_heap.data();
        }
        for (uint32_t i = 0u; i < new_kv_pages; i++) {
            uint32_t p = kimi::sched::alloc_seq_page(eng->kv_pool, seq, cur_pages + i);
            if (p == SCHED_INVALID_SLOT) {
                for (uint32_t j = 0u; j < i; j++) eng->kv_pool.release_immediate(rp_ptr[j], false);
                return SCHED_ERR_ADMISSION;
            }
            rp_ptr[i] = p;
        }
    }

    if (eng->cfg.allocate_gpu_slabs && new_kv_pages > 0u) {
        if (cudaMemcpyAsync(seq.d_page_table + cur_pages, rp_ptr,
                            new_kv_pages * sizeof(uint32_t),
                            cudaMemcpyHostToDevice, stream) != cudaSuccess) {
            for (uint32_t i = 0u; i < new_kv_pages; i++) eng->kv_pool.release_immediate(rp_ptr[i], false);
            return SCHED_ERR_CUDA;
        }
    }

    uint32_t sync_slot = seq.kda_root_slot;
    uint32_t need_sync = 0u;
    const bool at_blk_end = (register_prefix_block != 0u) && ((end_pos & (SCHED_PAGE_TOKENS - 1u)) == 0u);
    if (at_blk_end) {
        SchedStatus wst = sched_v7_prepare_writable_kda_root(eng, seq_id, &sync_slot, stream);
        if (wst != SCHED_OK) {
            for (uint32_t i = 0u; i < new_kv_pages; i++) eng->kv_pool.release_immediate(rp_ptr[i], false);
            return wst;
        }
        need_sync = 1u;
    }

    for (uint32_t i = 0u; i < new_kv_pages; i++) {
        seq.append_page(rp_ptr[i]);
    }
    if (eng->cfg.allocate_gpu_slabs && new_kv_pages > 0u) {
        seq.d_page_table_synced = static_cast<uint32_t>(seq.kv_pages.size());
    }

    uint32_t old_blocks = seq.committed_pos >> SCHED_PAGE_SHIFT;
    if (is_prefill) {
        seq.prefill_done  += count;
        seq.committed_pos += count;
        if (seq.prefill_done >= seq.prompt_len) {
            seq.state = SCHED_SEQ_DECODE;
        }
    } else {
        for (uint32_t k = 0u; k < count; k++) {
            uint32_t pos = seq.committed_pos;
            if (pos >= seq.tokens.size()) seq.tokens.push_back(tokens[k]);
            else seq.tokens[pos] = tokens[k];
            seq.committed_pos++;
            seq.generated_tokens++;
        }
    }
    uint32_t new_blocks = seq.committed_pos >> SCHED_PAGE_SHIFT;
    if (at_blk_end && need_sync != 0u && new_blocks > old_blocks) {
        kimi::sched::prefix_cache_register_completed_blocks(eng, seq, sync_slot);
    }

    if (out_kda_sync_slot) *out_kda_sync_slot = sync_slot;
    if (out_need_kda_sync) *out_need_kda_sync = need_sync;
    return SCHED_OK;
}

SchedStatus sched_v7_c1_prepare_step(
    SchedEngine* eng,
    uint32_t seq_id,
    uint32_t target_end_pos,
    uint32_t is_prefill,
    uint32_t prepare_writable_kda,
    uint32_t* out_kda_sync_slot,
    uint32_t* out_need_kda_sync,
    cudaStream_t stream)
{
    if (!eng || seq_id >= eng->cfg.max_seqs) return SCHED_ERR_INVALID_ARG;
    if (eng->fault != SCHED_OK) return SCHED_ERR_CUDA;  // sched_v7_fault_status
    eng->reclaim_all(eng->completed_epoch);

    auto& seq = eng->seqs[seq_id];
    if (is_prefill) {
        if (seq.state != SCHED_SEQ_PREFILL || seq.committed_pos != seq.prefill_done ||
            target_end_pos > seq.prompt_len) {
            return SCHED_ERR_STATE;
        }
    } else if (seq.state != SCHED_SEQ_DECODE) {
        return SCHED_ERR_STATE;
    }
    if (target_end_pos < seq.committed_pos) return SCHED_ERR_INVALID_ARG;
    if (!seq.pending_spec_kda_slots.empty() ||
        seq.kda_root_slot == SCHED_INVALID_SLOT ||
        seq.kda_root_slot >= eng->kda_pool.total_slots) {
        return SCHED_ERR_STATE;
    }

    uint32_t need_pages = (target_end_pos + SCHED_PAGE_TOKENS - 1u) >> SCHED_PAGE_SHIFT;
    if (need_pages > eng->cfg.max_seq_pages) return SCHED_ERR_ADMISSION;
    // Finalize appends after the GPU step. Reserve the host tokens before it runs.
    if (!is_prefill && !reserve_tokens(seq, target_end_pos)) return SCHED_ERR_OOM;
    uint32_t cur_pages    = static_cast<uint32_t>(seq.kv_pages.size());
    uint32_t new_kv_pages = (need_pages > cur_pages) ? (need_pages - cur_pages) : 0u;

#if KIMI_PREFILL_SUPERCHUNK
    uint32_t reserved_pages[16384u / SCHED_PAGE_TOKENS];
#else
    uint32_t reserved_pages[16];
#endif
    std::vector<uint32_t> reserved_heap;
    uint32_t* rp_ptr = reserved_pages;
    if (new_kv_pages > 0u) {
        if (!eng->ensure_admission(new_kv_pages, 0u, kimi::sched::repl_head_pages(seq, cur_pages, new_kv_pages))) return SCHED_ERR_ADMISSION;
        if (new_kv_pages > sizeof(reserved_pages) / sizeof(*reserved_pages)) {
            reserved_heap.resize(new_kv_pages);
            rp_ptr = reserved_heap.data();
        }
        for (uint32_t i = 0u; i < new_kv_pages; i++) {
            uint32_t p = kimi::sched::alloc_seq_page(eng->kv_pool, seq, cur_pages + i);
            if (p == SCHED_INVALID_SLOT) {
                for (uint32_t j = 0u; j < i; j++) eng->kv_pool.release_immediate(rp_ptr[j], false);
                return SCHED_ERR_ADMISSION;
            }
            rp_ptr[i] = p;
        }
        if (eng->cfg.allocate_gpu_slabs) {
            if (cudaMemcpyAsync(seq.d_page_table + cur_pages, rp_ptr,
                                new_kv_pages * sizeof(uint32_t),
                                cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                for (uint32_t i = 0u; i < new_kv_pages; i++) eng->kv_pool.release_immediate(rp_ptr[i], false);
                return SCHED_ERR_CUDA;
            }
        }
    }

    uint32_t sync_slot = seq.kda_root_slot;
    uint32_t need_sync = 0u;
    if (prepare_writable_kda != 0u) {
#if KIMI_PREFILL_SUPERCHUNK
        const bool wide = is_prefill && eng->prefix_cache.reserve.capacity && target_end_pos - seq.committed_pos > 4096u;
        SchedStatus wst = prepare_writable_root(eng, seq_id, &sync_slot, stream, wide);
#else
        SchedStatus wst = sched_v7_prepare_writable_kda_root(eng, seq_id, &sync_slot, stream);
#endif
        if (wst != SCHED_OK) {
            for (uint32_t i = 0u; i < new_kv_pages; i++) eng->kv_pool.release_immediate(rp_ptr[i], false);
            return wst;
        }
        need_sync = 1u;
    }

    for (uint32_t i = 0u; i < new_kv_pages; i++) {
        seq.append_page(rp_ptr[i]);
    }
    if (eng->cfg.allocate_gpu_slabs && new_kv_pages > 0u) {
        seq.d_page_table_synced = static_cast<uint32_t>(seq.kv_pages.size());
    }

    if (out_kda_sync_slot) *out_kda_sync_slot = sync_slot;
    if (out_need_kda_sync) *out_need_kda_sync = need_sync;
    return SCHED_OK;
}

SchedStatus sched_v7_c1_finalize_step(
    SchedEngine* eng,
    uint32_t seq_id,
    const uint32_t* tokens,
    uint32_t count,
    uint32_t is_prefill,
    uint32_t register_prefix_block,
    uint32_t kda_sync_slot,
    cudaStream_t stream)
{
    (void)stream;
    if (!eng || count == 0u || seq_id >= eng->cfg.max_seqs || (!is_prefill && !tokens)) {
        return SCHED_ERR_INVALID_ARG;
    }
    auto& seq = eng->seqs[seq_id];
    if (is_prefill) {
        if (seq.state != SCHED_SEQ_PREFILL || seq.committed_pos != seq.prefill_done ||
            count > seq.prompt_len - seq.prefill_done) {
            return SCHED_ERR_STATE;
        }
    } else if (seq.state != SCHED_SEQ_DECODE) {
        return SCHED_ERR_STATE;
    }
    if (!seq.pending_spec_kda_slots.empty() ||
        seq.kda_root_slot == SCHED_INVALID_SLOT ||
        seq.kda_root_slot >= eng->kda_pool.total_slots) {
        return SCHED_ERR_STATE;
    }

    uint32_t end_pos    = seq.committed_pos + count;
#if KIMI_PREFILL_SUPERCHUNK
    if (!kimi::sched::prefix_can_finalize(eng, seq, end_pos)) return SCHED_ERR_STATE;
#endif
    if (!is_prefill && !reserve_tokens(seq, end_pos)) return SCHED_ERR_OOM;
    uint32_t need_pages = (end_pos + SCHED_PAGE_TOKENS - 1u) >> SCHED_PAGE_SHIFT;
    if (need_pages > seq.kv_pages.size()) return SCHED_ERR_STATE;

    const bool at_blk_end = (register_prefix_block != 0u) && ((end_pos & (SCHED_PAGE_TOKENS - 1u)) == 0u);
    if (at_blk_end) {
        if (kda_sync_slot == SCHED_INVALID_SLOT ||
            kda_sync_slot != seq.kda_root_slot ||
            kda_sync_slot >= eng->kda_pool.total_slots ||
            eng->kda_pool.refcount[kda_sync_slot] == 0u) {
            return SCHED_ERR_STATE;
        }
    }

    uint32_t old_blocks = seq.committed_pos >> SCHED_PAGE_SHIFT;
    if (is_prefill) {
        seq.prefill_done  += count;
        seq.committed_pos += count;
        if (seq.prefill_done >= seq.prompt_len) {
            seq.state = SCHED_SEQ_DECODE;
        }
    } else {
        for (uint32_t k = 0u; k < count; k++) {
            uint32_t pos = seq.committed_pos;
            if (pos >= seq.tokens.size()) seq.tokens.push_back(tokens[k]);
            else seq.tokens[pos] = tokens[k];
            seq.committed_pos++;
            seq.generated_tokens++;
        }
    }
    uint32_t new_blocks = seq.committed_pos >> SCHED_PAGE_SHIFT;
    if (at_blk_end && new_blocks > old_blocks) {
        kimi::sched::prefix_cache_register_completed_blocks(eng, seq, kda_sync_slot);
    }
    return SCHED_OK;
}

// A merged pass is admitted only if its extra pages and checkpoint slots are free now: KV pages up to `pass_end`,
// `n_ckpt` checkpoint slots and a copy-on-write root if the root is shared, all without reclaiming a prefix-cache
// entry, so it never takes more than the chunk plan would at this moment plus what is idle. That holds for the engine's
// merged passes, which start at token 2048 or later (SchedV7C1MergeLimits::min_start), so they take no head page. A
// merge with head pages beyond the free replicated pool would make its prepare evict cached replicated leaves
// (ensure_admission), which an unprepare does not restore.
static bool c1_merged_pass_fits(SchedEngine* eng, const kimi::sched::SequenceState& seq, uint32_t pass_end,
                                uint32_t n_ckpt) {
    const uint32_t need_pages = (pass_end + SCHED_PAGE_TOKENS - 1u) >> SCHED_PAGE_SHIFT;
    if (need_pages > eng->cfg.max_seq_pages) return false;
    const uint32_t cur_pages = static_cast<uint32_t>(seq.kv_pages.size());
    const uint32_t new_pages = (need_pages > cur_pages) ? (need_pages - cur_pages) : 0u;
    const bool root_private = eng->kda_pool.in_prefix_cache[seq.kda_root_slot] == 0u &&
                              eng->kda_pool.refcount[seq.kda_root_slot] == 1u;
    return eng->admission_fits(new_pages, n_ckpt + (root_private ? 0u : 1u),
                               kimi::sched::repl_head_pages(seq, cur_pages, new_pages));
}

SchedStatus sched_v7_c1_prepare_prefill_pass(SchedEngine* eng, uint32_t seq_id, uint32_t chunk_end, uint32_t pass_end,
                                             uint32_t n_ckpt, uint32_t* out_kda_sync_slot, uint32_t* out_need_kda_sync,
                                             uint32_t* out_ckpt_slots, uint32_t* out_merged,
                                             uint32_t* out_pages_before, cudaStream_t stream) {
    if (!eng || seq_id >= eng->cfg.max_seqs || !out_ckpt_slots || !out_merged || !out_pages_before ||
        n_ckpt > SCHED_V7_C1_MAX_KDA_CKPTS || pass_end < chunk_end) {
        return SCHED_ERR_INVALID_ARG;
    }
    if (eng->fault != SCHED_OK) return SCHED_ERR_CUDA;  // sched_v7_fault_status
    *out_merged = 0u;
    auto& seq = eng->seqs[seq_id];
    *out_pages_before = static_cast<uint32_t>(seq.kv_pages.size());
    eng->reclaim_all(eng->completed_epoch);
    const bool merge = n_ckpt > 0u &&
#if !KIMI_COALESCE_COLD_PREFIX
                       pass_end > chunk_end &&
#endif
                       seq.state == SCHED_SEQ_PREFILL &&
                       seq.kda_root_slot < eng->kda_pool.total_slots && c1_merged_pass_fits(eng, seq, pass_end, n_ckpt);
    if (!merge) {
        return sched_v7_c1_prepare_step(eng, seq_id, chunk_end, 1u, 1u, out_kda_sync_slot, out_need_kda_sync, stream);
    }
    const SchedStatus st = sched_v7_c1_prepare_step(eng, seq_id, pass_end, 1u, 1u, out_kda_sync_slot,
                                                    out_need_kda_sync, stream);
    if (st != SCHED_OK) return st;  // prepare_step returned its own pages
    for (uint32_t i = 0u; i < n_ckpt; i++) {
        out_ckpt_slots[i] = eng->kda_pool.alloc_slot();
        if (out_ckpt_slots[i] == SCHED_INVALID_SLOT) {  // not reached: the slots were free above
            sched_v7_c1_unprepare_prefill_pass(eng, seq_id, *out_pages_before, out_ckpt_slots, i);
            return SCHED_ERR_ADMISSION;
        }
    }
    *out_merged = 1u;
    return SCHED_OK;
}

void sched_v7_c1_unprepare_prefill_pass(SchedEngine* eng, uint32_t seq_id, uint32_t pages_before,
                                        const uint32_t* ckpt_slots, uint32_t n_ckpt) {
    if (!eng || seq_id >= eng->cfg.max_seqs) return;
#if KIMI_PREFILL_SUPERCHUNK
    if (eng->prefix_cache.staged_seq == seq_id) sched_v7_discard_staged_prefix(eng);
#endif
    // Reverse allocation order: each pool's free list ends exactly as before the allocations.
    if (ckpt_slots) {
        for (uint32_t i = n_ckpt; i > 0u; i--) eng->kda_pool.release_immediate(ckpt_slots[i - 1u], false);
    }
    auto& seq = eng->seqs[seq_id];
    // The pages were reserved by this prepare and are not read again (never written, or written by a forward that has
    // finished and is discarded): they return to the pool at once, last allocated first.
    while (seq.kv_pages.size() > pages_before) {
        eng->kv_pool.release_immediate(seq.kv_pages.back(), false);
        seq.kv_pages.pop_back();
    }
    seq.all_pages_replicated = true;
    for (uint32_t p : seq.kv_pages) seq.all_pages_replicated &= (p & SCHED_PAGE_REPL_BIT) != 0u;
    if (seq.d_page_table_synced > pages_before) seq.d_page_table_synced = pages_before;
}

SchedStatus sched_v7_c1_finalize_prefill_ckpt(SchedEngine* eng, uint32_t seq_id, uint32_t count, uint32_t ckpt_slot) {
    if (!eng || count == 0u || seq_id >= eng->cfg.max_seqs) return SCHED_ERR_INVALID_ARG;
    auto& seq = eng->seqs[seq_id];
    if (seq.state != SCHED_SEQ_PREFILL || seq.committed_pos != seq.prefill_done ||
        count >= seq.prompt_len - seq.prefill_done || !seq.pending_spec_kda_slots.empty()) {
        return SCHED_ERR_STATE;
    }
    const uint32_t end_pos = seq.committed_pos + count;
#if KIMI_PREFILL_SUPERCHUNK
    if (!kimi::sched::prefix_can_finalize(eng, seq, end_pos)) return SCHED_ERR_STATE;
#endif
    if ((end_pos & (SCHED_PAGE_TOKENS - 1u)) != 0u ||
        ((end_pos + SCHED_PAGE_TOKENS - 1u) >> SCHED_PAGE_SHIFT) > seq.kv_pages.size() ||
        ckpt_slot >= eng->kda_pool.total_slots || ckpt_slot == seq.kda_root_slot ||
        eng->kda_pool.refcount[ckpt_slot] == 0u || eng->kda_pool.in_prefix_cache[ckpt_slot] != 0u) {
        return SCHED_ERR_STATE;
    }
    const uint32_t old_blocks = seq.committed_pos >> SCHED_PAGE_SHIFT;
    seq.prefill_done  += count;
    seq.committed_pos += count;
    if ((seq.committed_pos >> SCHED_PAGE_SHIFT) > old_blocks) {
        kimi::sched::prefix_cache_register_completed_blocks(eng, seq, ckpt_slot);
    }
    return SCHED_OK;
}

// The GPU no longer touches these slots (never launched, or the stream was synchronized after the forward), so the
// pass's reference goes without a retirement epoch. A registered slot keeps the prefix cache's reference; an
// unregistered one (KV-only block, a block that already had a checkpoint) returns to the free list.
void sched_v7_c1_release_kda_ckpts(SchedEngine* eng, const uint32_t* slots, uint32_t n) {
    if (!eng || !slots) return;
    for (uint32_t i = n; i > 0u; i--) eng->kda_pool.release_immediate(slots[i - 1u], false);
}

}  // extern "C"
