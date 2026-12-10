// skeleton_sam.cpp — Identifier-agnostic Skeleton copy index (see skeleton_sam.hpp).
#include "skeleton_sam.hpp"

#include <algorithm>
#include <cstring>

namespace kimi::spec_boost {

namespace {

inline uint64_t skel_mix(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ull;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebull;
    x ^= x >> 31;
    return x;
}

constexpr uint32_t kMinCount     = 6u;     // Structural if count >= max(6, N / 192)
constexpr uint32_t kCountDiv     = 192u;
constexpr uint32_t kMaxVerbatim  = 2u;     // Unmapped new parameters tolerated per continuation
constexpr uint32_t kQuerySpan    = 64u;

inline uint32_t next_pow2(uint32_t v) {
    uint32_t p = 1u;
    while (p < v) p <<= 1u;
    return p;
}

// Window-relative encoding of a token sequence held in a flat buffer.
inline uint64_t enc_code(bool is_struct, uint32_t tok, uint32_t back_dist) {
    return is_struct ? ((uint64_t(tok) << 1) | 0ull) : ((uint64_t(back_dist) << 1) | 1ull);
}

}  // namespace

SkeletonSam::SkeletonSam(uint32_t max_tokens, uint32_t vocab)
    : max_tokens_(std::max(max_tokens, 64u)),
      vocab_(std::max(vocab, 1u)),
      slot_mask_(0u),
      next_epoch_(64u) {
    const uint32_t cap = next_pow2(max_tokens_ * NUM_WIN * 2u);
    slot_mask_ = cap - 1u;
    slots_.assign(cap, Slot{0ull, 0u, 0u});
    hist_.reserve(max_tokens_);
    prev_.reserve(max_tokens_);
    rebase_buf_.reserve(max_tokens_ / 2u);
    used_slots_.reserve(cap);
    last_pos_.assign(vocab_, NONE);
    count_.assign(vocab_, 0u);
    struct_.assign(vocab_, 0u);
    override_.assign(vocab_, 0u);
}

size_t SkeletonSam::memory_bytes() const {
    return hist_.capacity() * 4u + prev_.capacity() * 4u + rebase_buf_.capacity() * 4u + last_pos_.capacity() * 4u +
           count_.capacity() * 4u + struct_.capacity() + override_.capacity() +
           slots_.capacity() * sizeof(Slot) + used_slots_.capacity() * 4u;
}

void SkeletonSam::clear_slots() {
    if (!used_slots_overflow_ && used_slots_.size() * 4u < slots_.size()) {
        for (uint32_t i : used_slots_) slots_[i] = Slot{0ull, 0u, 0u};
    } else {
        std::fill(slots_.begin(), slots_.end(), Slot{0ull, 0u, 0u});
    }
    used_slots_.clear();
    used_slots_overflow_ = false;
}

// Called while hist_ still holds the tokens pushed since the last clear.
void SkeletonSam::clear_token_stats() {
    if (hist_.size() * 8u < vocab_) {
        for (uint32_t t : hist_) {
            if (t < vocab_) {
                last_pos_[t] = NONE;
                count_[t] = 0u;
            }
        }
    } else {
        std::fill(last_pos_.begin(), last_pos_.end(), NONE);
        std::fill(count_.begin(), count_.end(), 0u);
    }
}

void SkeletonSam::reset() {
    clear_token_stats();
    hist_.clear();
    prev_.clear();
    std::fill(struct_.begin(), struct_.end(), uint8_t(0));
    clear_slots();
    next_epoch_ = 64u;
}

bool SkeletonSam::structural(uint32_t tok) const {
    if (tok >= vocab_) return true;
    const uint8_t ov = override_[tok];
    if (ov != 0u) return ov == 1u;
    return struct_[tok] != 0u;
}

// Encoding of hist_[pos] relative to a window starting at win_start.
uint64_t SkeletonSam::code_at(uint32_t pos, uint32_t win_start) const {
    const uint32_t tok = hist_[pos];
    if (structural(tok)) return enc_code(true, tok, 0u);
    const uint32_t pp = prev_[pos];
    const uint32_t dist = (pp != NONE && pp >= win_start) ? (pos - pp) : 0u;
    return enc_code(false, tok, dist);
}

uint64_t SkeletonSam::window_key(uint32_t end, uint32_t win) const {
    const uint32_t s = end + 1u - win;
    uint64_t h = 0x84222325CBF29CE4ull ^ uint64_t(win);
    uint32_t n_struct = 0u;
    for (uint32_t i = s; i <= end; i++) {
        const uint64_t c = code_at(i, s);
        n_struct += ((c & 1ull) == 0ull) ? 1u : 0u;
        h = skel_mix(h ^ c) + 0x9E3779B97F4A7C15ull;
    }
    // Windows need structural anchors and at least one parameter (pure-structural windows are
    // already covered by the exact-token SAM).
    if (n_struct * 3u < win || n_struct == win) return 0ull;
    return h | 1ull;
}

void SkeletonSam::index_window(uint32_t end, uint32_t win) {
    if (end + 1u < win) return;
    const uint64_t key = window_key(end, win);
    if (key == 0ull) return;
    uint32_t i = static_cast<uint32_t>(key) & slot_mask_;
    for (uint32_t probe = 0u; probe <= slot_mask_; probe++) {
        Slot& sl = slots_[i];
        if (sl.key == 0ull || (sl.key == key && sl.window == win)) {
            if (sl.key == 0ull) {
                if (used_slots_.size() < used_slots_.capacity()) used_slots_.push_back(i);
                else used_slots_overflow_ = true;
            }
            sl.key = key;
            sl.end_pos = end;  // Most recent occurrence wins (recency for code edits).
            sl.window = win;
            return;
        }
        i = (i + 1u) & slot_mask_;
    }
}

// Windows ending at `end` are indexed once their continuation token end + 1 exists.
void SkeletonSam::index_windows_ending_at(uint32_t end) {
    for (uint32_t w = 0u; w < NUM_WIN; w++) index_window(end, WINDOWS[w]);
}

void SkeletonSam::push_token(uint32_t token) {
    const uint32_t pos = static_cast<uint32_t>(hist_.size());
    hist_.push_back(token);
    if (token < vocab_) {
        prev_.push_back(last_pos_[token]);
        last_pos_[token] = pos;
        if (count_[token] < 0xFFFFFFFFu) count_[token]++;
    } else {
        prev_.push_back(NONE);
    }
}

void SkeletonSam::rebuild() {
    const uint32_t n = static_cast<uint32_t>(hist_.size());
    const uint32_t thr = std::max(kMinCount, n / kCountDiv);
    // Only tokens of hist_ have a count (thr >= kMinCount > 0), so every other class is 0.
    std::fill(struct_.begin(), struct_.end(), uint8_t(0));
    for (uint32_t t : hist_) {
        if (t < vocab_) struct_[t] = (count_[t] >= thr) ? 1u : 0u;
    }
    clear_slots();
    for (uint32_t e = 0u; e + 1u < n; e++) index_windows_ending_at(e);
    rebuilds_++;
    // Epochs at 64, 256, 1024, 4096 tokens, then every 2048 tokens.
    if (n < 4096u) {
        uint32_t e = 64u;
        while (e <= n) e <<= 2u;
        next_epoch_ = e;
    } else {
        next_epoch_ = n + 2048u;
    }
}

void SkeletonSam::rebase_keep_recent_half() {
    const uint32_t n = static_cast<uint32_t>(hist_.size());
    const uint32_t keep = n / 2u;
    rebase_buf_.assign(hist_.end() - keep, hist_.end());  // within the reserved capacity
    clear_token_stats();
    hist_.clear();
    prev_.clear();
    for (uint32_t t : rebase_buf_) push_token(t);
}

void SkeletonSam::append(uint32_t token) {
    if (hist_.size() >= max_tokens_) {
        rebase_keep_recent_half();
        push_token(token);
        rebuild();
        return;
    }
    push_token(token);
    const uint32_t n = static_cast<uint32_t>(hist_.size());
    if (n >= next_epoch_) {
        rebuild();
    } else if (n >= 2u) {
        index_windows_ending_at(n - 2u);
    }
}

void SkeletonSam::append_batch(const uint32_t* tokens, uint32_t count) {
    if (!tokens || count == 0u) return;
    // Only the last max_tokens_ survive the window anyway: ingest just that slice so a long prefill
    // (128K-1M tokens) costs one rebuild instead of one O(vocab) rebase per max_tokens_/2 tokens.
    if (count >= max_tokens_) {
        clear_token_stats();
        hist_.clear();
        prev_.clear();
        tokens += count - max_tokens_;
        count = max_tokens_;
    }
    if (count <= 32u) {
        for (uint32_t i = 0u; i < count; i++) append(tokens[i]);
        return;
    }
    for (uint32_t i = 0u; i < count; i++) {
        if (hist_.size() >= max_tokens_) rebase_keep_recent_half();
        push_token(tokens[i]);
    }
    rebuild();
}

void SkeletonSam::seed(const uint32_t* tokens, uint32_t n) {
    reset();
    if (!tokens || n == 0u) return;
    const uint32_t half = max_tokens_ / 2u;
    if (n <= max_tokens_) {
        for (uint32_t i = 0u; i < n; i++) append(tokens[i]);
        return;
    }
    const uint32_t last_rebase = max_tokens_ + half * ((n - 1u - max_tokens_) / half);
    for (uint32_t i = last_rebase - half; i <= last_rebase; i++) push_token(tokens[i]);
    rebuild();
    for (uint32_t i = last_rebase + 1u; i < n; i++) append(tokens[i]);
}

uint64_t SkeletonSam::digest() const {
    uint64_t h = 1469598103934665603ull;
    auto mix = [&](uint64_t v) {
        h ^= v;
        h *= 1099511628211ull;
    };
    mix(hist_.size());
    for (uint32_t t : hist_) mix(t);
    for (uint32_t p : prev_) mix(p);
    for (uint32_t p : last_pos_) mix(p);
    for (uint32_t c : count_) mix(c);
    for (uint8_t c : struct_) mix(c);
    for (uint8_t c : override_) mix(c);
    for (const Slot& s : slots_) {
        mix(s.key);
        mix(s.end_pos);
        mix(s.window);
    }
    mix(next_epoch_);
    return h;
}

void SkeletonSam::set_class_override(const uint8_t* classes, uint32_t n) {
    std::fill(override_.begin(), override_.end(), uint8_t(0));
    if (classes) std::memcpy(override_.data(), classes, std::min(n, vocab_));
    rebuild();
}

// Exact (collision-free) check that history window [end-win+1, end] p-matches the tail window.
bool SkeletonSam::verify_window(const uint32_t* tail, uint32_t tail_len, uint32_t end,
                                uint32_t win) const {
    const uint32_t hs = end + 1u - win;
    const uint32_t ts = tail_len - win;
    for (uint32_t k = 0u; k < win; k++) {
        const uint32_t tt = tail[ts + k];
        uint32_t td = 0u;
        const bool t_struct = structural(tt);
        if (!t_struct) {
            for (uint32_t j = k; j > 0u; j--) {
                if (tail[ts + j - 1u] == tt) { td = k - (j - 1u); break; }
            }
        }
        if (code_at(hs + k, hs) != enc_code(t_struct, tt, td)) return false;
    }
    return true;
}

// Maps a parameter whose previous occurrence `pp` precedes the matched window by extending the
// alignment (history index x <-> tail index tail_len - 1 - (end - x)) back into the tail, but only
// if the aligned tail token is also a parameter and the +-2 structural neighbourhood agrees.
uint32_t SkeletonSam::map_beyond_window(const uint32_t* tail, uint32_t tail_len, uint32_t end,
                                        uint32_t pp) const {
    const uint32_t back = end - pp;
    if (back >= tail_len) return NONE;
    const uint32_t ti = tail_len - 1u - back;
    if (structural(tail[ti])) return NONE;
    for (int32_t o = -2; o <= 2; o++) {
        if (o == 0) continue;
        const int64_t hx = int64_t(pp) + o;
        const int64_t tx = int64_t(ti) + o;
        if (hx < 0 || tx < 0 || hx > int64_t(end) || tx >= int64_t(tail_len)) continue;
        const uint32_t ht = hist_[uint32_t(hx)], tt = tail[uint32_t(tx)];
        const bool hs_ = structural(ht), ts_ = structural(tt);
        if (hs_ != ts_ || (hs_ && ht != tt)) return NONE;
    }
    return tail[ti];
}

// Replays the history continuation through the parameter renaming implied by the match.
bool SkeletonSam::replay(const uint32_t* tail, uint32_t tail_len, uint32_t end, uint32_t win,
                         SkeletonHit& out) const {
    const uint32_t n = static_cast<uint32_t>(hist_.size());
    const uint32_t hs = end + 1u - win;
    uint32_t virt[64u + SPEC_BOOST_SAM_MAX_CHAIN];
    for (uint32_t k = 0u; k < win; k++) virt[k] = tail[tail_len - win + k];
    out.renamed = 0u;
    for (uint32_t k = 0u; k < win; k++) {
        out.renamed += (hist_[hs + k] != virt[k]) ? 1u : 0u;
    }
    uint32_t verbatim = 0u;
    out.chain_len = 0u;
    for (uint32_t j = 1u; j <= SPEC_BOOST_SAM_MAX_CHAIN && end + j < n; j++) {
        const uint32_t hp = end + j;
        const uint32_t h = hist_[hp];
        uint32_t emit = h;
        if (!structural(h)) {
            const uint32_t pp = prev_[hp];
            uint32_t mapped = NONE;
            if (pp != NONE && pp >= hs) {
                mapped = virt[(win - 1u + j) - (hp - pp)];
            } else if (pp != NONE) {
                mapped = map_beyond_window(tail, tail_len, end, pp);
            }
            if (mapped != NONE) {
                emit = mapped;
            } else if (++verbatim > kMaxVerbatim) {
                break;  // Too many unmapped fresh identifiers: stop the chain.
            }
        }
        virt[win - 1u + j] = emit;
        out.tokens[out.chain_len++] = emit;
    }
    return out.chain_len > 0u;
}

bool SkeletonSam::query(const uint32_t* tail, uint32_t tail_len, SkeletonHit& out) const {
    std::memset(&out, 0, sizeof(out));
    if (!tail || tail_len == 0u || hist_.size() < 8u) return false;
    if (tail_len > kQuerySpan) {
        tail += tail_len - kQuerySpan;
        tail_len = kQuerySpan;
    }
    for (uint32_t w = 0u; w < NUM_WIN; w++) {
        const uint32_t win = WINDOWS[w];
        if (tail_len < win) continue;
        // Encode the tail window and probe the index.
        const uint32_t ts = tail_len - win;
        uint64_t h = 0x84222325CBF29CE4ull ^ uint64_t(win);
        uint32_t n_struct = 0u;
        for (uint32_t k = 0u; k < win; k++) {
            const uint32_t tt = tail[ts + k];
            const bool st = structural(tt);
            uint32_t td = 0u;
            if (!st) {
                for (uint32_t j = k; j > 0u; j--) {
                    if (tail[ts + j - 1u] == tt) { td = k - (j - 1u); break; }
                }
            }
            n_struct += st ? 1u : 0u;
            h = skel_mix(h ^ enc_code(st, tt, td)) + 0x9E3779B97F4A7C15ull;
        }
        if (n_struct * 3u < win || n_struct == win) continue;
        const uint64_t key = h | 1ull;
        uint32_t i = static_cast<uint32_t>(key) & slot_mask_;
        for (uint32_t probe = 0u; probe <= slot_mask_; probe++) {
            const Slot& sl = slots_[i];
            if (sl.key == 0ull) break;
            if (sl.key == key && sl.window == win) {
                if (sl.end_pos + 1u < hist_.size() && verify_window(tail, tail_len, sl.end_pos, win) &&
                    replay(tail, tail_len, sl.end_pos, win, out)) {
                    out.window = win;
                    out.prob = (win >= 16u) ? 0.80f : ((win >= 10u) ? 0.70f : 0.55f);
                    return true;
                }
                break;
            }
            i = (i + 1u) & slot_mask_;
        }
    }
    std::memset(&out, 0, sizeof(out));
    return false;
}

}  // namespace kimi::spec_boost
