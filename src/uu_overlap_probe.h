// uu_overlap_probe.h — Host-side step-to-step overlap statistics of the C=1 sharded Unique-Union key sets.
//
// Measurement only (built with -DKIMI_UU_OVERLAP_PROBE=1, rank 0). Sizes a remote-KV delta cache: each rank would
// keep the KV rows it gathered in earlier steps and receive only keys that are new. Keys are the union-kernel
// encoding (owner << 40) | (gp << 8) | off, sorted ascending and unique per MLA layer. The union holds committed
// keys only (uu_build_and_sort_rows_kernel drops staged and invalid slots); the staged rows a verify selects are
// counted separately from the merged per-row selections.
//
// The gather moves every owner's rows in rounds of at most kAuxCap rows, each padded to the busiest owner's count, so
// the per-owner counts, the busiest owner and the round count are recorded next to the union size. Keys on pages
// replicated on every rank (SCHED_PAGE_REPL_BIT in gp) could be read locally without any transfer.
//
// For every step whose predecessor belongs to the same sequence and committed 1..M_prev tokens ("consecutive"), each
// layer's U_t is compared with H_k = U_{t-1} u ... u U_{t-k} for k = 1, 2, 4 (k > 1 only after k consecutive steps).
// Output goes to stderr, prefix "[i1ovl]": one "step" line per step (first kStepLineCap steps), one "win" line per
// layer plus one "wstep" line every kWindowSteps steps, and on release / sequence switch / shutdown the remaining
// partial window followed by a "final" table. "win" lines carry raw sums, so summing them reproduces the totals.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <iterator>
#include <vector>

namespace kimi::uu_probe {

constexpr uint32_t kMaxOwners    = 8u;
constexpr uint32_t kHist         = 10u;
constexpr uint32_t kDepths       = 3u;  // H_1, H_2, H_4
constexpr uint32_t kDepth[kDepths] = {1u, 2u, 4u};
constexpr uint32_t kWindowSteps  = 64u;
constexpr uint64_t kStepLineCap  = 20000u;
constexpr uint32_t kMaxRows      = 16u;
constexpr uint64_t kAuxCap       = 608u;                   // AUX_CAP of launch_uu_and_compact_kv
constexpr uint64_t kReplKeyBit   = uint64_t(0x40000000u) << 8u;  // SCHED_PAGE_REPL_BIT of gp inside a key
constexpr uint32_t kStagedBit    = 0x80000000u;            // CTX_V6_STAGED_BIT
constexpr uint32_t kInvalidSlot  = 0xFFFFFFFFu;            // CTX_V6_INVALID_SLOT

inline uint32_t key_owner(uint64_t k) { return std::min(uint32_t(k >> 40u), kMaxOwners - 1u); }
inline bool key_replicated(uint64_t k) { return (k & kReplKeyBit) != 0u; }
inline uint64_t rounds(uint64_t rows) { return (rows + kAuxCap - 1u) / kAuxCap; }

struct DepthAcc {
    uint64_t steps = 0u;      // steps with k consecutive predecessors
    uint64_t u = 0u;          // sum |U_t|
    uint64_t inter = 0u;      // sum |U_t n H_k|
    uint64_t xu = 0u;         // sum |U_t| over keys not owned by the probe rank
    uint64_t xi = 0u;         // sum |U_t n H_k| over keys not owned by the probe rank
    uint64_t pad_new = 0u;    // sum max_owner |U_t \ H_k|   (padded delta gather rows)
    uint64_t pad_u = 0u;      // sum max_owner |U_t|         (padded full gather rows)
    uint64_t rd_new = 0u;     // sum rounds(max_owner |U_t \ H_k|)
    uint64_t rd_u = 0u;       // sum rounds(max_owner |U_t|)
    uint64_t cache = 0u;      // sum |H_k|                   (rows a k-step cache holds)

    void add(const DepthAcc& b) {
        steps += b.steps; u += b.u; inter += b.inter; xu += b.xu; xi += b.xi;
        pad_new += b.pad_new; pad_u += b.pad_u; rd_new += b.rd_new; rd_u += b.rd_u; cache += b.cache;
    }
};

struct LayerAcc {
    uint64_t n = 0u, u_sum = 0u, u_min = ~0ull, u_max = 0u, m_sum = 0u, bad_order = 0u;
    uint64_t u_owner[kMaxOwners] = {};      // committed union keys by owning rank (all steps)
    uint64_t rd_all = 0u;                   // sum rounds(max_owner |U_t|) (all steps)
    uint64_t rep = 0u, xrep = 0u;           // union keys on replicated pages; of those not owned by the probe rank
    uint64_t sel = 0u, stg = 0u, stg_u = 0u;  // merged per-row selections; staged ones; distinct staged rows
    DepthAcc d[kDepths];
    double   frac_sum = 0.0;                // sum of per-step |U_t n U_{t-1}| / |U_t|
    uint64_t hist[kHist] = {};
    uint64_t new_owner[kMaxOwners] = {};    // U_t \ U_{t-1} by owning rank
    uint64_t fresh_new = 0u;                // new keys at positions committed by the previous step
    uint64_t new_rep = 0u;                  // new keys (k = 1) on replicated pages
    uint64_t pad_new_nr = 0u, rd_new_nr = 0u;  // k = 1 busiest-owner new count / rounds without replicated keys
    uint64_t acc_steps = 0u, acc_u = 0u, acc_inter = 0u;  // k = 1 restricted to steps after an accept > 1

    void add(const LayerAcc& o) {
        n += o.n; u_sum += o.u_sum; m_sum += o.m_sum; bad_order += o.bad_order;
        u_min = std::min(u_min, o.u_min); u_max = std::max(u_max, o.u_max);
        rd_all += o.rd_all; rep += o.rep; xrep += o.xrep; sel += o.sel; stg += o.stg; stg_u += o.stg_u;
        for (uint32_t i = 0u; i < kDepths; i++) d[i].add(o.d[i]);
        frac_sum += o.frac_sum;
        for (uint32_t i = 0u; i < kHist; i++) hist[i] += o.hist[i];
        for (uint32_t i = 0u; i < kMaxOwners; i++) {
            u_owner[i] += o.u_owner[i];
            new_owner[i] += o.new_owner[i];
        }
        fresh_new += o.fresh_new; new_rep += o.new_rep; pad_new_nr += o.pad_new_nr; rd_new_nr += o.rd_new_nr;
        acc_steps += o.acc_steps; acc_u += o.acc_u; acc_inter += o.acc_inter;
    }
};

struct StepAcc {
    uint64_t steps = 0u, cons = 0u, m_sum = 0u, m_min = ~0ull, m_max = 0u;
    uint64_t m_hist[kMaxRows + 1u] = {};
    uint64_t acc_hist[kMaxRows + 1u] = {};   // accepted length of the previous commit (consecutive steps)

    void add(const StepAcc& o) {
        steps += o.steps; cons += o.cons; m_sum += o.m_sum;
        m_min = std::min(m_min, o.m_min); m_max = std::max(m_max, o.m_max);
        for (uint32_t i = 0u; i <= kMaxRows; i++) { m_hist[i] += o.m_hist[i]; acc_hist[i] += o.acc_hist[i]; }
    }
};

class OverlapProbe {
public:
    // Opens a step. Returns the accepted length of the previous commit (0 = not consecutive, history reset).
    uint32_t begin_step(uint32_t sid, uint32_t kv_len, uint32_t rows, uint32_t world, uint32_t self_rank,
                        uint32_t n_layers) {
        if (have_seq_ && sid != sid_) flush("switch");
        const bool cons = have_seq_ && kv_len > prev_kv_ && kv_len - prev_kv_ <= prev_rows_;
        accepted_ = cons ? kv_len - prev_kv_ : 0u;
        if (!cons) chain_ = 0u;
        if (layers_.size() != n_layers) {
            layers_.assign(n_layers, Layer{});
            chain_ = 0u;
            accepted_ = 0u;
        }
        have_seq_ = true;
        sid_ = sid;
        kv_ = kv_len;
        rows_ = rows;
        world_ = std::min(world, kMaxOwners);
        self_ = std::min(self_rank, kMaxOwners - 1u);
        step_sum_ = StepLine{};
        fresh_.clear();
        return accepted_;
    }

    // Keys of positions [prev_kv, kv_len) (committed by the previous step); only for consecutive steps.
    void set_fresh(const uint64_t* keys, size_t n) {
        fresh_.assign(keys, keys + n);
        std::sort(fresh_.begin(), fresh_.end());
    }

    // keys/n: the layer's union; slots/counts: the merged per-row selections ([rows][stride], committed or staged).
    void layer(uint32_t l, const uint64_t* keys, uint32_t n, const uint32_t* slots, const uint32_t* counts,
               uint32_t stride) {
        if (l >= layers_.size()) return;
        Layer& L = layers_[l];
        LayerAcc& w = L.win;
        load_union(w, keys, n);
        count_staged(w, slots, counts, stride);
        const uint64_t U = cur_.size();
        w.n++;
        w.u_sum += U;
        w.u_min = std::min(w.u_min, U);
        w.u_max = std::max(w.u_max, U);
        w.m_sum += rows_;
        step_sum_.u += U;

        uint64_t u_own[kMaxOwners] = {};
        uint64_t rep = 0u, xrep = 0u;
        for (uint64_t k : cur_) {
            u_own[key_owner(k)]++;
            if (key_replicated(k)) {
                rep++;
                xrep += (key_owner(k) != self_) ? 1u : 0u;
            }
        }
        const uint64_t pad_u = *std::max_element(u_own, u_own + kMaxOwners);
        for (uint32_t o = 0u; o < kMaxOwners; o++) w.u_owner[o] += u_own[o];
        w.rep += rep;
        w.xrep += xrep;
        w.rd_all += rounds(pad_u);
        step_sum_.rd_u += rounds(pad_u);
        step_sum_.rep += rep;

        for (uint32_t di = 0u; di < kDepths && chain_ >= kDepth[di]; di++) compare(L, di, u_own, pad_u);
        for (uint32_t j = kDepth[kDepths - 1u] - 1u; j > 0u; j--) L.hist[j].swap(L.hist[j - 1u]);
        L.hist[0].swap(cur_);
    }

    void end_step() {
        chain_ = std::min(chain_ + 1u, kDepth[kDepths - 1u]);
        prev_kv_ = kv_;
        prev_rows_ = rows_;
        win_step_.steps++;
        win_step_.cons += accepted_ ? 1u : 0u;
        win_step_.m_sum += rows_;
        win_step_.m_min = std::min<uint64_t>(win_step_.m_min, rows_);
        win_step_.m_max = std::max<uint64_t>(win_step_.m_max, rows_);
        win_step_.m_hist[std::min(rows_, kMaxRows)]++;
        if (accepted_) win_step_.acc_hist[std::min(accepted_, kMaxRows)]++;
        if (step_lines_ < kStepLineCap) {
            step_lines_++;
            std::fprintf(stderr,
                         "[i1ovl] step sid=%u kv=%u M=%u acc=%u U=%llu i1=%llu xnew1=%llu fresh1=%llu rep=%llu "
                         "stg=%llu rd0=%llu rd1=%llu\n",
                         sid_, kv_, rows_, accepted_, (unsigned long long)step_sum_.u,
                         (unsigned long long)step_sum_.inter, (unsigned long long)step_sum_.xnew,
                         (unsigned long long)step_sum_.fresh, (unsigned long long)step_sum_.rep,
                         (unsigned long long)step_sum_.stg, (unsigned long long)step_sum_.rd_u,
                         (unsigned long long)step_sum_.rd_new);
        }
        if (win_step_.steps >= kWindowSteps) emit_window();
    }

    // Prints the partial window and the final table, then forgets the sequence's statistics.
    void flush(const char* reason) {
        if (!have_seq_) return;
        if (win_step_.steps > 0u) emit_window();
        if (tot_step_.steps > 0u) emit_final(reason);
        for (auto& L : layers_) L = Layer{};
        tot_step_ = StepAcc{};
        have_seq_ = false;
        chain_ = 0u;
    }

    size_t reserved_bytes() const {
        size_t bytes = layers_.capacity() * sizeof(Layer) + staged_.capacity() * sizeof(uint32_t);
        for (const auto& layer : layers_)
            for (const auto& h : layer.hist) bytes += h.capacity() * sizeof(uint64_t);
        return bytes + (cur_.capacity() + merged_.capacity() + tmp_.capacity() + fresh_.capacity()) * sizeof(uint64_t);
    }

    bool active_for(uint32_t sid) const { return have_seq_ && sid_ == sid; }

private:
    struct Layer {
        LayerAcc win, tot;
        std::vector<uint64_t> hist[4];  // U_{t-1} .. U_{t-4}
    };
    struct StepLine { uint64_t u = 0u, inter = 0u, xnew = 0u, fresh = 0u, rep = 0u, stg = 0u, rd_u = 0u, rd_new = 0u; };

    void load_union(LayerAcc& w, const uint64_t* keys, uint32_t n) {
        cur_.assign(keys, keys + n);
        const bool ordered = std::adjacent_find(cur_.begin(), cur_.end(),
                                                [](uint64_t a, uint64_t b) { return a >= b; }) == cur_.end();
        if (!ordered) {
            w.bad_order++;
            std::sort(cur_.begin(), cur_.end());
            cur_.erase(std::unique(cur_.begin(), cur_.end()), cur_.end());
        }
    }

    void count_staged(LayerAcc& w, const uint32_t* slots, const uint32_t* counts, uint32_t stride) {
        if (!slots || !counts) return;
        staged_.clear();
        for (uint32_t r = 0u; r < rows_; r++) {
            const uint32_t c = std::min(counts[r], stride);
            w.sel += c;
            for (uint32_t i = 0u; i < c; i++) {
                const uint32_t sv = slots[uint64_t(r) * stride + i];
                if (sv != kInvalidSlot && (sv & kStagedBit) != 0u) staged_.push_back(sv);
            }
        }
        w.stg += staged_.size();
        step_sum_.stg += staged_.size();
        std::sort(staged_.begin(), staged_.end());
        w.stg_u += uint64_t(std::unique(staged_.begin(), staged_.end()) - staged_.begin());
    }

    // U_t (cur_) against H_k, k = kDepth[di].
    void compare(Layer& L, uint32_t di, const uint64_t* u_own, uint64_t pad_u) {
        LayerAcc& w = L.win;
        const std::vector<uint64_t>* H = &L.hist[0];
        if (kDepth[di] > 1u) {
            merged_.clear();
            for (uint32_t j = 0u; j < kDepth[di]; j++) {
                tmp_.clear();
                std::set_union(merged_.begin(), merged_.end(), L.hist[j].begin(), L.hist[j].end(),
                               std::back_inserter(tmp_));
                merged_.swap(tmp_);
            }
            H = &merged_;
        }
        uint64_t new_own[kMaxOwners] = {}, new_own_nr[kMaxOwners] = {};
        uint64_t inter = 0u, fresh_new = 0u, new_rep = 0u;
        auto h = H->begin();
        auto f = fresh_.begin();
        for (uint64_t k : cur_) {
            while (h != H->end() && *h < k) ++h;
            if (h != H->end() && *h == k) {
                inter++;
                continue;
            }
            new_own[key_owner(k)]++;
            if (key_replicated(k)) new_rep++;
            else new_own_nr[key_owner(k)]++;
            while (f != fresh_.end() && *f < k) ++f;
            if (f != fresh_.end() && *f == k) fresh_new++;
        }
        const uint64_t U = cur_.size();
        const uint64_t pad_new = *std::max_element(new_own, new_own + kMaxOwners);
        DepthAcc& a = w.d[di];
        a.steps++;
        a.u += U;
        a.inter += inter;
        a.xu += U - u_own[self_];
        a.xi += inter - (u_own[self_] - new_own[self_]);
        a.pad_new += pad_new;
        a.pad_u += pad_u;
        a.rd_new += rounds(pad_new);
        a.rd_u += rounds(pad_u);
        a.cache += H->size();
        if (di != 0u) return;
        if (U) {
            const double frac = double(inter) / double(U);
            w.frac_sum += frac;
            w.hist[std::min<uint32_t>(uint32_t(frac * kHist), kHist - 1u)]++;
        }
        for (uint32_t o = 0u; o < kMaxOwners; o++) w.new_owner[o] += new_own[o];
        w.fresh_new += fresh_new;
        w.new_rep += new_rep;
        const uint64_t pad_nr = *std::max_element(new_own_nr, new_own_nr + kMaxOwners);
        w.pad_new_nr += pad_nr;
        w.rd_new_nr += rounds(pad_nr);
        if (accepted_ > 1u) {
            w.acc_steps++;
            w.acc_u += U;
            w.acc_inter += inter;
        }
        step_sum_.inter += inter;
        step_sum_.xnew += (U - inter) - new_own[self_];
        step_sum_.fresh += fresh_new;
        step_sum_.rd_new += rounds(pad_new);
    }

    static void print_list(char* buf, size_t cap, const uint64_t* v, uint32_t n) {
        size_t off = 0u;
        if (cap > 0u) buf[0] = '\0';
        for (uint32_t i = 0u; i < n && off < cap; i++) {
            const int w = std::snprintf(buf + off, cap - off, i ? ",%llu" : "%llu", (unsigned long long)v[i]);
            if (w < 0) break;
            off += size_t(w);
        }
    }

    void emit_window() {
        for (uint32_t l = 0u; l < layers_.size(); l++) {
            const LayerAcc& w = layers_[l].win;
            char hist[200], uo[200], no[200];
            print_list(hist, sizeof(hist), w.hist, kHist);
            print_list(uo, sizeof(uo), w.u_owner, world_);
            print_list(no, sizeof(no), w.new_owner, world_);
            std::fprintf(stderr,
                         "[i1ovl] win sid=%u l=%u kv=%u n=%llu u_sum=%llu u_min=%llu u_max=%llu m_sum=%llu bad=%llu "
                         "uo=%s rd=%llu rep=%llu xrep=%llu sel=%llu stg=%llu stgu=%llu "
                         "fs1=%.6f h1=%s no1=%s fr1=%llu nrep1=%llu pmr1=%llu rdr1=%llu ca=%llu cua=%llu ia=%llu",
                         sid_, l, kv_, (unsigned long long)w.n, (unsigned long long)w.u_sum,
                         (unsigned long long)(w.n ? w.u_min : 0u), (unsigned long long)w.u_max,
                         (unsigned long long)w.m_sum, (unsigned long long)w.bad_order, uo,
                         (unsigned long long)w.rd_all, (unsigned long long)w.rep, (unsigned long long)w.xrep,
                         (unsigned long long)w.sel, (unsigned long long)w.stg, (unsigned long long)w.stg_u,
                         w.frac_sum, hist, no, (unsigned long long)w.fresh_new, (unsigned long long)w.new_rep,
                         (unsigned long long)w.pad_new_nr, (unsigned long long)w.rd_new_nr,
                         (unsigned long long)w.acc_steps, (unsigned long long)w.acc_u,
                         (unsigned long long)w.acc_inter);
            for (uint32_t di = 0u; di < kDepths; di++) {
                const DepthAcc& a = w.d[di];
                const unsigned k = kDepth[di];
                std::fprintf(stderr, " c%u=%llu cu%u=%llu i%u=%llu xu%u=%llu xi%u=%llu pm%u=%llu pu%u=%llu rdn%u=%llu "
                             "rdu%u=%llu hs%u=%llu",
                             k, (unsigned long long)a.steps, k, (unsigned long long)a.u, k,
                             (unsigned long long)a.inter, k, (unsigned long long)a.xu, k, (unsigned long long)a.xi,
                             k, (unsigned long long)a.pad_new, k, (unsigned long long)a.pad_u, k,
                             (unsigned long long)a.rd_new, k, (unsigned long long)a.rd_u, k,
                             (unsigned long long)a.cache);
            }
            std::fprintf(stderr, "\n");
            layers_[l].tot.add(w);
            layers_[l].win = LayerAcc{};
        }
        char mh[200], ah[200];
        print_list(mh, sizeof(mh), win_step_.m_hist, kMaxRows + 1u);
        print_list(ah, sizeof(ah), win_step_.acc_hist, kMaxRows + 1u);
        std::fprintf(stderr, "[i1ovl] wstep sid=%u kv=%u steps=%llu cons=%llu m_sum=%llu m_min=%llu m_max=%llu "
                     "m_hist=%s acc_hist=%s\n",
                     sid_, kv_, (unsigned long long)win_step_.steps, (unsigned long long)win_step_.cons,
                     (unsigned long long)win_step_.m_sum, (unsigned long long)win_step_.m_min,
                     (unsigned long long)win_step_.m_max, mh, ah);
        tot_step_.add(win_step_);
        win_step_ = StepAcc{};
    }

    static double pct(uint64_t a, uint64_t b) { return b ? 100.0 * double(a) / double(b) : 0.0; }
    static double per(uint64_t a, uint64_t b) { return b ? double(a) / double(b) : 0.0; }

    void emit_final(const char* reason) {
        const StepAcc& s = tot_step_;
        std::fprintf(stderr, "[i1ovl] final sid=%u reason=%s kv=%u steps=%llu cons=%llu M_mean=%.2f M_min=%llu "
                     "M_max=%llu\n",
                     sid_, reason, kv_, (unsigned long long)s.steps, (unsigned long long)s.cons,
                     per(s.m_sum, s.steps), (unsigned long long)s.m_min, (unsigned long long)s.m_max);
        // ov = pooled |U_t n H_k| / |U_t| in %, x = keys not owned by this rank, maxown = busiest owner's rows,
        // rounds = gather rounds per step (today / one-step delta), rep = % of union keys on replicated pages.
        std::fprintf(stderr, "[i1ovl] final layer U_mean maxown ov1 ov1_step ov1_acc>1 xov1 ov2 xov2 ov4 xov4 new1 "
                     "maxown_new1 rounds0 rounds1 rep%% fresh1 stg cache4\n");
        LayerAcc all{};
        for (size_t l = 0u; l <= layers_.size(); l++) {
            const bool sum_row = (l == layers_.size());
            const LayerAcc& t = sum_row ? all : layers_[l].tot;
            if (!sum_row) all.add(t);
            const DepthAcc* d = t.d;
            uint64_t frac_n = 0u;
            for (uint32_t i = 0u; i < kHist; i++) frac_n += t.hist[i];
            char name[24] = "all";
            if (!sum_row) std::snprintf(name, sizeof(name), "%zu", l);
            std::fprintf(stderr,
                         "[i1ovl] final %s %.0f %.0f %.1f %.1f %.1f %.1f %.1f %.1f %.1f %.1f %.1f %.1f %.2f %.2f %.1f "
                         "%.1f %.1f %.0f\n",
                         name, per(t.u_sum, t.n), per(d[0].pad_u, d[0].steps), pct(d[0].inter, d[0].u),
                         frac_n ? 100.0 * t.frac_sum / double(frac_n) : 0.0, pct(t.acc_inter, t.acc_u),
                         pct(d[0].xi, d[0].xu), pct(d[1].inter, d[1].u), pct(d[1].xi, d[1].xu),
                         pct(d[2].inter, d[2].u), pct(d[2].xi, d[2].xu), per(d[0].u - d[0].inter, d[0].steps),
                         per(d[0].pad_new, d[0].steps), per(d[0].rd_u, d[0].steps), per(d[0].rd_new, d[0].steps),
                         pct(t.rep, t.u_sum), per(t.fresh_new, d[0].steps), per(t.stg, t.n),
                         per(d[2].cache, d[2].steps));
        }
    }

    std::vector<Layer> layers_;
    std::vector<uint64_t> cur_, merged_, tmp_, fresh_;
    std::vector<uint32_t> staged_;
    StepAcc win_step_, tot_step_;
    StepLine step_sum_;
    bool have_seq_ = false;
    uint32_t sid_ = 0u, kv_ = 0u, rows_ = 0u, prev_kv_ = 0u, prev_rows_ = 0u, accepted_ = 0u;
    uint32_t world_ = 1u, self_ = 0u, chain_ = 0u;
    uint64_t step_lines_ = 0u;
};

}  // namespace kimi::uu_probe
