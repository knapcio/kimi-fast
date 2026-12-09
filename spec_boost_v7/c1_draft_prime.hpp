// c1_draft_prime.hpp — When the C=1 fast path may draft with DSpark (header-only, host-testable).
//
// The single-slot DSpark context serves one sequence at a time. It is primed for (seq, kv_len) when its KV holds
// that sequence's draft context and the next draft starts at kv_len. A C=1 step drafts only from a primed context
// and keeps the prime only by drafting (its accepted taps refill the context). Batched steps, time-sliced prefill
// and releases drop the prime; a C=1 step that finds the context on another sequence (or on none) resets it.
// Every input is rank-identical, so all ranks take the same decisions without a collective.
#pragma once

#include <cstdint>

namespace kimi::spec_boost {

class C1DraftPrime {
public:
    static constexpr uint32_t kNone = 0xFFFFFFFFu;

    void invalidate() {
        seq_ = kNone;
        kv_len_ = 0u;
    }

    // The context now holds `sid`'s draft context up to kv_len (end of a C=1 prefill).
    void prime(uint32_t sid, uint32_t kv_len) {
        seq_ = sid;
        kv_len_ = kv_len;
    }

    bool primed_for(uint32_t sid) const { return seq_ == sid; }

    bool may_draft(uint32_t sid, uint32_t pos) const { return seq_ == sid && kv_len_ == pos; }

    // After a C=1 step of `sid` that committed n tokens from pos. Only a step that drafted captured taps.
    void advance(bool drafted, uint32_t pos, uint32_t n) {
        if (drafted) kv_len_ = pos + n;
    }

    // A C=1 decode step of `sid` found the context reset (another sequence held it, or none did). With `resume`, the
    // context restarts empty at committed_pos and drafting continues; it refills from this sequence's own accepted
    // taps only. Without, the sequence decodes one token per step until something re-primes it. Returns the drafter
    // KV floor; positions below it are never attended.
    [[nodiscard]] uint32_t switch_to(uint32_t sid, uint32_t committed_pos, uint32_t prefill_pos, bool resume) {
        invalidate();
        if (!resume) return prefill_pos;
        prime(sid, committed_pos);
        return committed_pos;
    }

    // switch_to for the engine: positions come from the scheduler's sequence info (`committed_pos`) and the
    // sequence's metadata (`prefill_pos`, and `resume_c1`, set by a C=1 wide copy and consumed here), so a caller
    // cannot pass one position for the other.
    template <class SeqInfo, class SeqMeta>
    [[nodiscard]] uint32_t switch_to_seq(uint32_t sid, const SeqInfo& info, SeqMeta& m, bool resume_on_switch) {
        const bool resume = resume_on_switch || m.resume_c1;
        m.resume_c1 = false;
        return switch_to(sid, info.committed_pos, m.prefill_pos, resume);
    }

private:
    uint32_t seq_ = kNone;
    uint32_t kv_len_ = 0u;
};

}  // namespace kimi::spec_boost
