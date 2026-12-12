// seq_sam.hpp — Per-sequence SAM copy indexes for batched drafting and the C=1 path (header-only, host-testable).
//
// Every scheduler sequence owns one index: a session-only SamGraceCtx (exact-token SAM + skeleton SAM) and its
// SessionHistory, both holding exactly the sequence's committed tokens (session_history.hpp convention; the pending
// root is never ingested, queries append it). Batched steps fuse the index's continuation into the sequence's DSpark
// tree with the C=1 scoring (sam_grace_fuse_tree) at the rows the step allotted it. The C=1 path reads the same
// index, so a C=1 <-> C>=2 transition never re-ingests the history.
//
// The index is written only at commit boundaries, from the scheduler-committed tokens (BatchSeqMeta::all_tokens):
// a batched step's publish, a prefill chunk's finalize, a C=1 step after its scheduler commit. A lag (prompt tokens,
// a prefix-cache hit) is ingested in bounded slices, and nothing reads the index until it holds exactly the
// committed tokens, so no step does work proportional to the history.
//
// Lockstep: every rank feeds an index from the same committed tokens at the same points, and fusion is host
// arithmetic on rank-identical inputs. Nothing here allocates after the acquire fence: the context and the history
// storage (sized to the sequence's token limit) are created by reserve_spare() before it, the SAM tables are
// reserved at construction and fusion uses fixed arrays.
#pragma once

#include "kimi_spec_boost_v7.h"
#include "session_history.hpp"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <new>
#include <thread>
#include <utility>
#include <vector>
#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace kimi::spec_boost {

// A step always ingests a sequence's own commits of that step (at most a wide copy). A longer lag is ingested in
// slices:
//   batched step: an equal share of kSeqSamCatchupTokens per sequence of the step (at least kSeqSamMinShare), so a
//                 step spends at most about max(kSeqSamCatchupTokens, n_seqs * kSeqSamMinShare) appends and a
//                 sequence's slices do not depend on the order in which the step lists its sequences;
//   C=1 step:     kSeqSamC1Slice (about 1 ms per slice on the host, measure/i5_seq_sam_cost.cpp);
//   prefill chunk (seconds of GPU work per chunk): kSeqSamPrefillTokens.
static constexpr uint32_t kSeqSamStepTokens    = 64u;
static constexpr uint32_t kSeqSamCatchupTokens = 8192u;
static constexpr uint32_t kSeqSamMinShare      = 512u;
static constexpr uint32_t kSeqSamC1Slice       = 512u;
static constexpr uint32_t kSeqSamPrefillTokens = 32768u;
//
// The index state at a committed position is a pure function of the committed tokens: the session context ingests
// token by token (sam_grace_init_session), so its SAM window, skeleton window, classes and rebuild phase follow
// absolute positions whatever the slices, and a prefix-cache hit is seeded with exactly that state
// (sam_grace_seed_session). A request sent cold and again warm from the cache proposes the same drafts.

inline uint32_t seq_sam_step_allowance(uint32_t lag, uint32_t n_seqs) {
    if (lag <= kSeqSamStepTokens) return lag;
    const uint32_t share = std::max(kSeqSamMinShare, kSeqSamCatchupTokens / std::max(n_seqs, 1u));
    return std::min(lag, share);
}

inline uint32_t seq_sam_c1_allowance(uint32_t lag) {
    return lag <= kSeqSamStepTokens ? lag : std::min(lag, kSeqSamC1Slice);
}

// Restricts SAM stats to SAM nodes that survived trimming, i.e. the ones that are actually
// verified. A final node is DSpark-origin if its root path exists in the pre-fuse tree.
// Also remaps DSpark parent margin/IRLS metadata after any SAM node reordering.
inline void clamp_sam_stats_to_tree(const DSparkDraftTree& pre_fuse, DSparkDraftTree& t, SamFuseStats& stats) {
    if (stats.sam_nodes_added == 0u && stats.stitched_nodes == 0u) return;
    int32_t to_pre[DSPARK_MAX_TREE_NODES];
    const uint32_t n = std::min<uint32_t>(t.num_nodes, DSPARK_MAX_TREE_NODES);
    const uint32_t pn = std::min<uint32_t>(pre_fuse.num_nodes, DSPARK_MAX_TREE_NODES);
    uint32_t kept = 0u;
    if (n > 0u) {
        to_pre[0] = 0;
        t.parent_top1_tok[0] = pre_fuse.parent_top1_tok[0];
        t.parent_margin[0]   = pre_fuse.parent_margin[0];
        t.parent_feature[0]  = pre_fuse.parent_feature[0];
        t.parent_cal_prob[0] = pre_fuse.parent_cal_prob[0];
    }
    for (uint32_t k = 1u; k < n; k++) {
        const int32_t p = t.parents[k];
        const int32_t pp = (p >= 0 && uint32_t(p) < k) ? to_pre[p] : -1;
        to_pre[k] = -1;
        for (uint32_t c = 1u; pp >= 0 && c < pn; c++) {
            if (pre_fuse.parents[c] == pp && pre_fuse.tokens[c] == t.tokens[k]) { to_pre[k] = int32_t(c); break; }
        }
        if (to_pre[k] >= 0) {
            const uint32_t o = uint32_t(to_pre[k]);
            t.parent_top1_tok[k] = pre_fuse.parent_top1_tok[o];
            t.parent_margin[k]   = pre_fuse.parent_margin[o];
            t.parent_feature[k]  = pre_fuse.parent_feature[o];
            t.parent_cal_prob[k] = pre_fuse.parent_cal_prob[o];
        } else {
            t.parent_top1_tok[k] = 0xFFFFFFFFu;
            t.parent_margin[k]   = 0.0f;
            t.parent_feature[k]  = 0.0f;
            t.parent_cal_prob[k] = -1.0f;
            kept++;
        }
    }
    stats.sam_nodes_added = std::min(stats.sam_nodes_added, kept);
    stats.stitched_nodes  = std::min(stats.stitched_nodes, kept - stats.sam_nodes_added);
    stats.sam_node_mask  &= (n >= 32u) ? 0xFFFFFFFFu : ((1u << n) - 1u);  // Drop trimmed rows.
}

// One sequence's index. `sam` is null while the slot is unattached; `limit` is the most tokens the history may hold
// (its storage is reserved before the acquire fence, so appends never allocate).
struct SeqSam {
    SamGraceCtx*   sam = nullptr;
    SessionHistory history{true};
    uint32_t       limit = 0u;

    uint32_t size() const { return uint32_t(history.tokens().size()); }
    bool caught_up(uint32_t committed) const { return size() == committed; }

    // Appends all_tokens[size(), committed), at most `max_new` of them and never past `limit`. A history that is
    // longer than `committed` or does not end like all_tokens[0, size()) is cleared and refilled from the start.
    // True when it holds exactly the committed tokens afterwards.
    bool sync(const std::vector<uint32_t>& all_tokens, uint32_t committed, uint32_t max_new = UINT32_MAX) {
        committed = uint32_t(std::min<size_t>(committed, all_tokens.size()));
        uint32_t have = size();
        if (have > committed || (have > 0u && history.tokens().back() != all_tokens[have - 1u])) {
            history.reset(sam);
            have = 0u;
        }
        const uint32_t room = limit > have ? limit - have : 0u;
        const uint32_t n = std::min({committed - have, max_new, room});
        history.append(sam, all_tokens.data() + have, n);
        return have + n == committed;
    }

    uint32_t lag(uint32_t committed) const {
        const uint32_t have = size();
        return committed >= have ? committed - have : committed;  // A shorter target refills from the start.
    }

    // Batched-step update of a step with `n_seqs` sequences.
    bool sync_step(const std::vector<uint32_t>& all_tokens, uint32_t committed, uint32_t n_seqs) {
        return sync(all_tokens, committed, seq_sam_step_allowance(lag(committed), n_seqs));
    }

    // A fresh index takes a committed prefix in one piece (a prefix-cache hit): the history all `n` tokens (at most
    // `limit`), the SAM tables the state a token-by-token ingest of them reaches (sam_grace_seed_session: built from
    // at most the last 32768 tokens). Equal to any other ingest of the same tokens; allocation-free (the history
    // storage is reserved, the SAM tables are fixed).
    void ingest_prefix(const uint32_t* tokens, uint32_t n) {
        history.reset(sam);
        n = std::min(n, limit);
        history.append(nullptr, tokens, n);
        if (sam) sam_grace_seed_session(sam, tokens, n);
    }
};

// A C=1 step's SAM acceptance observation (SAM-only node mask and accepted path), staged by the verify and fed only
// once the scheduler commit succeeded.
struct SeqSamObs {
    bool     valid = false;
    uint32_t mask = 0u;
    uint32_t num_nodes = 0u;
    uint32_t n_draft = 0u;
    uint32_t acc_path[DSPARK_MAX_TREE_NODES] = {};

    void stage(uint32_t sam_mask, uint32_t nodes, const uint32_t* path, uint32_t drafted) {
        valid = true;
        mask = sam_mask;
        num_nodes = nodes;
        n_draft = std::min(drafted, DSPARK_MAX_TREE_NODES - 1u);
        for (uint32_t i = 0u; i <= n_draft; i++) acc_path[i] = path ? path[i] : 0u;
    }
};

// C=1 commit boundary: feeds the staged observation to the sequence's SAM acceptance EMA, then ingests the newly
// committed tokens (and one C=1 slice of any older lag). A step that fails before this point leaves both untouched.
inline bool seq_sam_c1_commit(SeqSam& s, SeqSamObs& obs, const std::vector<uint32_t>& all_tokens,
                              uint32_t committed) {
    if (obs.valid && s.sam) sam_grace_observe_path(s.sam, obs.mask, obs.num_nodes, obs.acc_path, obs.n_draft);
    obs.valid = false;
    return s.sync(all_tokens, committed, seq_sam_c1_allowance(s.lag(committed)));
}

// Batched fusion takes a skeleton (identifier-renaming) branch only from a match over the longest skeleton window
// (compile time, `-DKIMI_BATCH_SAM_SKELETON_FLOOR=0|1`, default 0; its default lives here and in sched_v7/sched_v7.h,
// whose decision-policy version follows it). Over shorter windows its rows enter the best-first selection at 0.55 /
// 0.70 and on mixed batched load were accepted at 1-2 % (0.55-rooted chains: 6 of 885 root rows, 0 of 419
// continuation rows), displacing DSpark rows or filling rows the DSpark tree had pruned. Below the floor a skeleton
// match proposes nothing, so it neither displaces nor adds rows; at the floor it is a 16-token structural match.
// Exact-token branches (verbatim copies, short exact matches included) and the leaf stitch are unchanged, so they
// still fill the rows the step allotted. 0: every window, as before. The C=1 path keeps every window.
#ifndef KIMI_BATCH_SAM_SKELETON_FLOOR
#define KIMI_BATCH_SAM_SKELETON_FLOOR 0
#endif
#if KIMI_BATCH_SAM_SKELETON_FLOOR != 0 && KIMI_BATCH_SAM_SKELETON_FLOOR != 1
#error "KIMI_BATCH_SAM_SKELETON_FLOOR must be 0 or 1"
#endif
static constexpr uint32_t kSeqSamSkeletonMinWindow = (KIMI_BATCH_SAM_SKELETON_FLOOR) ? 16u : 0u;

// Fuses the sequence's SAM / skeleton-SAM continuations into its drafted tree with the C=1 scoring
// (sam_grace_fuse_tree: best-first selection over the DSpark nodes plus the SAM branches and the leaf stitch), keeping
// at most `rows` nodes, then restores the DSpark nodes' IRLS metadata. `rows` is a cap: the fused tree may hold fewer
// nodes than the drafted one (a SAM chain that wins, with no DSpark siblings left to fill the rows) or more (a
// drafted tree below the cap). Skeleton branches need kSeqSamSkeletonMinWindow. `committed` is the step's anchor
// position; an index that does not hold exactly the committed tokens proposes nothing. Returns the SAM-only node mask
// (0: the tree is unchanged).
inline uint32_t fuse_seq_draft(const SeqSam* s, uint32_t committed, uint32_t rows, DSparkDraftTree& tree) {
    if (!s || !s->sam || rows < 2u || tree.num_nodes == 0u || tree.num_nodes > rows || !s->caught_up(committed)) {
        return 0u;
    }
    uint32_t h_len = 0u;
    const uint32_t* h_tail = s->history.tail(64u, &h_len);
    if (h_len == 0u) return 0u;
    const DSparkDraftTree pre_fuse = tree;
    SamFuseStats stats{};
    if (sam_grace_fuse_tree_skeleton_floor(s->sam, h_tail, h_len, rows, 1u, &tree, nullptr, &stats,
                                           kSeqSamSkeletonMinWindow) != KIMI_FAST_OK) {
        tree = pre_fuse;
        return 0u;
    }
    clamp_sam_stats_to_tree(pre_fuse, tree, stats);
    return stats.sam_node_mask;
}

// SAM-only mask of a bypass tree: every non-root row of a tree of `num_nodes` (what the observers count of an
// all-ones mask, sam_grace_count_path_hits).
inline uint32_t sam_tree_rows_mask(uint32_t num_nodes) {
    const uint32_t rows = num_nodes >= 32u ? 0xFFFFFFFFu : ((1u << num_nodes) - 1u);
    return rows & ~1u;
}

// The highest position a sequence can commit: the scheduler admits a commit only while its pages fit the per-sequence
// page table (max_seq_pages pages of page_tokens). Neither max_tokens nor the logical context bounds it inside the
// engine. The token list holds one more entry (the pending root).
inline uint32_t seq_committed_bound(uint32_t n_prompt, uint32_t max_seq_pages, uint32_t page_tokens) {
    const uint64_t pages = uint64_t(max_seq_pages) * page_tokens;
    return uint32_t(std::min<uint64_t>(std::max<uint64_t>(n_prompt, pages), UINT32_MAX - 1u));
}

// Storage a step needs in the token list (`rows` more entries), never beyond what the acquire reserved for the
// sequence (`bound` + 1), so a sequence near its end does not ask for a reallocation.
inline size_t seq_tokens_need(size_t size, uint32_t rows, uint32_t bound) {
    return std::min<size_t>(size + rows, size_t(bound) + 1u);
}

// Debug predicate for engine checks: a SAM mask names only non-root rows of a tree of `num_nodes`.
inline bool sam_mask_in_tree(uint32_t mask, uint32_t num_nodes) {
    const uint32_t rows = num_nodes >= 32u ? 0xFFFFFFFFu : ((1u << num_nodes) - 1u);
    return (mask & ~rows) == 0u && (mask & 1u) == 0u;
}

template <uint32_t N>
class SeqSamTable;

// The SAM context the C=1 path queries for bound sequence `sid` (bypass, fusion, wide-copy fallback): only a decoding
// sequence's index is read, and only once it holds exactly the committed tokens (all_tokens minus the pending root).
// The sequence's state is checked before the index is touched, so a sequence that is not decoding never waits for
// its prefix ingest here.
template <uint32_t N>
SamGraceCtx* seq_sam_c1_query(SeqSamTable<N>& table, uint32_t sid, bool in_decode, size_t all_tokens_size) {
    if (!in_decode) return nullptr;
    SeqSam* s = table.get(sid);
    return (s && size_t(s->size()) + 1u == all_tokens_size) ? s->sam : nullptr;
}

// A released index keeps its reserved history storage for the next sequence (only written pages are resident) unless
// it held more than this many tokens: the storage of a long sequence is freed so its pages do not stay resident.
static constexpr size_t kSeqSamKeptHistoryTokens = size_t(1) << 16;

// Indexes of the scheduler slots plus one spare. Disabled (get() always null) unless enable() ran at boot.
//
// Contexts are never freed while the table lives: a released index goes back to a free pool with its context and
// (unless it held more than kSeqSamKeptHistoryTokens tokens) its history storage, and the next acquire takes it from
// there, so once the pool has reached the highest number of concurrent sequences an acquire allocates nothing. A
// context is reset when it is attached; the reset clears only what its previous sequence wrote.
//
// Prefix-cache hits are ingested on one helper thread per table (start_worker): ingest_prefix_async() queues the
// cached prefix of a just-acquired sequence and returns. Every access to that sequence's index through the table
// waits only for that sequence's own job, never behind other sequences' jobs: get() runs a job the helper has not
// started yet on the calling thread (the same pure function of the tokens) and waits for a running one; detach()
// (release, cancel, slot reuse) drops a job not yet started and waits only for a running one. The engine thread
// therefore never sees a half-built index, and the result is the same on every rank whenever and wherever the job
// ran. attached() reports presence without waiting (for code that must not wait, e.g. before a prefill pass). Jobs
// are queued in fixed storage (one per slot): no allocation per job.
template <uint32_t N>
class SeqSamTable {
public:
    SeqSamTable() = default;
    SeqSamTable(const SeqSamTable&) = delete;
    SeqSamTable& operator=(const SeqSamTable&) = delete;
    ~SeqSamTable() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
        }
        cv_job_.notify_all();
        if (worker_.joinable()) worker_.join();  // finishes the queued jobs first
        for (auto& s : slots_) sam_grace_free(s.sam);
        for (uint32_t i = 0u; i < n_free_; i++) sam_grace_free(free_[i].sam);
        sam_grace_free(spare_.sam);
    }

    void enable(const SamGraceConfig& cfg) {
        cfg_ = cfg;
        enabled_ = true;
    }
    bool enabled() const { return enabled_; }

    // Starts the helper thread once. On Linux it runs on any core except `avoid` (the communicator's pinned proxy
    // cores; -1 = none) at a lower priority (nice +10) than the engine thread. Without it, ingest_prefix_async()
    // ingests synchronously. False when the thread could not be started.
    bool start_worker(const int avoid[2]) {
        if (!enabled_) return false;
        if (worker_.joinable()) return true;
        avoid_[0] = avoid ? avoid[0] : -1;
        avoid_[1] = avoid ? avoid[1] : -1;
        try {
            worker_ = std::thread([this]() { run(); });
        } catch (...) {
            return false;
        }
        return true;
    }

    // Test hook: runs on the helper thread before each job.
    void set_job_hook(void (*hook)(void*), void* arg) {
        hook_ = hook;
        hook_arg_ = arg;
    }

    // Called before an acquire's all-rank fence: makes sure the spare has a context and history storage for
    // `limit` tokens, from the free pool when it has one. False only when that could not be allocated; the fence then
    // rejects the request on every rank. An acquire that ends without attach() calls release_spare().
    bool reserve_spare(uint32_t limit) {
        if (!enabled_) return true;
        try {
            if (!spare_.sam && n_free_ > 0u) std::swap(spare_, free_[--n_free_]);
            if (!spare_.sam) {
                if (sam_grace_init_session(&cfg_, &spare_.sam) != KIMI_FAST_OK) {
                    spare_.sam = nullptr;
                    return false;
                }
                context_bytes_ = sam_grace_reserved_bytes(spare_.sam);
                spare_fresh_ = true;
                if (++contexts_ > N + 1u) fatal("more contexts than sequence slots plus one");
            }
            const size_t old_capacity = spare_.history.capacity();
            spare_.history.reserve(limit);
            history_tokens_ += spare_.history.capacity() - old_capacity;
        } catch (const std::bad_alloc&) {
            return false;
        }
        spare_.limit = limit;
        return true;
    }

    // After the acquire created `sid`: hands it the spare, empty. Without a spare the slot stays unattached.
    void attach(uint32_t sid) {
        if (!enabled_ || sid >= N || !spare_.sam) return;
        detach(sid);
        std::swap(slots_[sid], spare_);  // the spare now holds the detached (empty) slot
        spare_fresh_ = false;
        slots_[sid].history.reset(slots_[sid].sam);
    }

    // An acquire that reserved the spare and ends without attach() (rejected at its fence or admission): a context
    // constructed for it is freed, so retained contexts never exceed the most sequences attached at once. A spare
    // taken from the free pool stays (it is part of the pool).
    void release_spare() {
        if (!spare_fresh_) return;
        spare_fresh_ = false;
        sam_grace_free(spare_.sam);
        spare_.sam = nullptr;
        history_tokens_ -= spare_.history.capacity();
        spare_.history.release();
        spare_.limit = 0u;
        contexts_--;
    }

    // Hands the just-attached `sid` its cached prefix tokens[0, n) (a prefix-cache hit). `tokens` must stay valid
    // and unchanged until the job is joined (the sequence's prompt). Queued on the helper thread when it runs.
    void ingest_prefix_async(uint32_t sid, const uint32_t* tokens, uint32_t n) {
        if (!enabled_ || sid >= N || !slots_[sid].sam || n == 0u) return;
        join(sid);
        if (!worker_.joinable()) {
            slots_[sid].ingest_prefix(tokens, n);
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            jobs_[sid] = Job{tokens, n};
            ring_[(head_ + count_) % N] = sid;
            count_++;
            pending_[sid].store(true, std::memory_order_relaxed);
        }
        cv_job_.notify_one();
    }

    // Makes `sid`'s index complete: a job the helper has not started is taken off the queue and run here; a running
    // one is waited for (a join, not a poll).
    void join(uint32_t sid) {
        if (sid >= N || !pending_[sid].load(std::memory_order_acquire)) return;
        Job job{};
        {
            std::unique_lock<std::mutex> lk(mu_);
            if (!take_queued(sid, &job)) {
                cv_done_.wait(lk, [&]() { return !pending_[sid].load(std::memory_order_acquire); });
                return;
            }
        }
        slots_[sid].ingest_prefix(job.tokens, job.n);
    }

    // Removes a job `sid` no longer needs: one not started is dropped, a running one is waited for.
    void cancel(uint32_t sid) {
        if (sid >= N || !pending_[sid].load(std::memory_order_acquire)) return;
        std::unique_lock<std::mutex> lk(mu_);
        if (take_queued(sid, nullptr)) return;
        cv_done_.wait(lk, [&]() { return !pending_[sid].load(std::memory_order_acquire); });
    }

    // Release: the context becomes the spare, or joins the free pool when a spare exists (reset when it is attached
    // again). The history storage stays with the context unless it held more than kSeqSamKeptHistoryTokens tokens.
    void detach(uint32_t sid) {
        if (sid >= N) return;
        cancel(sid);
        if (!slots_[sid].sam) return;
        SeqSam& s = slots_[sid];
        if (s.size() > kSeqSamKeptHistoryTokens) {
            history_tokens_ -= s.history.capacity();
            s.history.release();
        }
        s.limit = 0u;
        if (!spare_.sam) {
            std::swap(spare_, s);
        } else {
            // At most N + 1 contexts exist and one of them is the spare, so the pool never holds more than N.
            if (n_free_ >= N) fatal("free pool full");
            std::swap(free_[n_free_++], s);
        }
    }

    SeqSam* get(uint32_t sid) {
        if (!attached(sid)) return nullptr;
        join(sid);
        return &slots_[sid];
    }
    // Presence of `sid`'s index without waiting for its ingest.
    bool attached(uint32_t sid) const { return enabled_ && sid < N && slots_[sid].sam != nullptr; }
    bool ingest_pending(uint32_t sid) const { return sid < N && pending_[sid].load(std::memory_order_acquire); }
    bool worker_running() const { return worker_.joinable(); }
    bool has_spare() const { return spare_.sam != nullptr; }
    size_t spare_capacity() const { return spare_.history.capacity(); }
    // Released contexts waiting in the free pool (besides the spare).
    uint32_t pooled() const { return n_free_; }
    // Contexts that exist (attached, spare and pooled).
    uint32_t contexts() const { return contexts_; }
    uint64_t reserved_bytes() const { return contexts_ * context_bytes_ + history_tokens_ * sizeof(uint32_t); }
    // History storage held by all slots, the spare and the free pool, in tokens.
    size_t retained_tokens() {
        size_t n = spare_.history.capacity();
        for (uint32_t i = 0u; i < n_free_; i++) n += free_[i].history.capacity();
        for (uint32_t i = 0u; i < N; i++) {
            join(i);
            n += slots_[i].history.capacity();
        }
        return n;
    }

private:
    [[noreturn]] static void fatal(const char* what) {
        std::fprintf(stderr, "[kimi_fast] per-sequence SAM table: %s\n", what);
        std::abort();
    }

    struct Job {
        const uint32_t* tokens;
        uint32_t        n;
    };

    // Under mu_: takes `sid`'s job off the queue if the helper has not started it (copied to *job when given).
    bool take_queued(uint32_t sid, Job* job) {
        if (!pending_[sid].load(std::memory_order_relaxed) || running_[sid]) return false;
        for (uint32_t i = 0u; i < count_; i++) {
            if (ring_[(head_ + i) % N] != sid) continue;
            for (uint32_t j = i; j + 1u < count_; j++) ring_[(head_ + j) % N] = ring_[(head_ + j + 1u) % N];
            count_--;
            break;
        }
        if (job) *job = jobs_[sid];
        pending_[sid].store(false, std::memory_order_release);
        return true;
    }

    void configure_thread() {
#if defined(__linux__)
        const long ncpu = ::sysconf(_SC_NPROCESSORS_ONLN);
        cpu_set_t set;
        CPU_ZERO(&set);
        int allowed = 0;
        for (long c = 0; c < ncpu && c < CPU_SETSIZE; c++) {
            if (int(c) == avoid_[0] || int(c) == avoid_[1]) continue;
            CPU_SET(int(c), &set);
            allowed++;
        }
        const bool placed = allowed > 0 && pthread_setaffinity_np(pthread_self(), sizeof(set), &set) == 0;
        const bool niced = ::setpriority(PRIO_PROCESS, id_t(::syscall(SYS_gettid)), 10) == 0;
        if (!placed || !niced) {
            std::fprintf(stderr, "[kimi_fast] SAM prefix-ingest helper:%s%s (it runs anyway)\n",
                         placed ? "" : " could not keep off the proxy cores", niced ? "" : " could not lower its priority");
        }
#endif
    }

    void run() {
        configure_thread();
        for (;;) {
            uint32_t sid = N;
            Job job{};
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_job_.wait(lk, [&]() { return stop_ || count_ > 0u; });
                if (count_ == 0u) return;  // stop_ with nothing queued
                sid = ring_[head_];
                head_ = (head_ + 1u) % N;
                count_--;
                job = jobs_[sid];
                running_[sid] = true;
            }
            try {
                if (hook_) hook_(hook_arg_);
                slots_[sid].ingest_prefix(job.tokens, job.n);  // allocation-free (reserved history, fixed tables)
            } catch (...) {
                std::fprintf(stderr, "[kimi_fast] per-sequence SAM prefix ingest failed (sid %u)\n", sid);
                std::abort();
            }
            {
                std::lock_guard<std::mutex> lk(mu_);
                running_[sid] = false;
                pending_[sid].store(false, std::memory_order_release);
            }
            cv_done_.notify_all();
        }
    }

    SamGraceConfig cfg_{};
    bool enabled_ = false;
    SeqSam slots_[N];
    SeqSam spare_;
    SeqSam free_[N];  // released contexts beyond the spare: free_[0, n_free_)
    uint32_t n_free_ = 0u;
    uint64_t context_bytes_ = 0, history_tokens_ = 0;
    uint32_t contexts_ = 0u;    // contexts constructed and not freed
    bool     spare_fresh_ = false;  // the spare was constructed by the acquire in flight
    // Helper thread and its job queue (guarded by mu_; pending_ is also read without it).
    mutable std::mutex mu_;
    mutable std::condition_variable cv_done_;
    std::condition_variable cv_job_;
    std::thread worker_;
    bool stop_ = false;
    int avoid_[2] = {-1, -1};
    Job jobs_[N] = {};
    bool running_[N] = {};  // the helper has taken this slot's job
    uint32_t ring_[N] = {};
    uint32_t head_ = 0u, count_ = 0u;
    std::atomic<bool> pending_[N] = {};
    void (*hook_)(void*) = nullptr;
    void* hook_arg_ = nullptr;
};

}  // namespace kimi::spec_boost
