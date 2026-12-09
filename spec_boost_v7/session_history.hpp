// session_history.hpp — The C=1 session history the SAM drafters read (header-only, host-testable).
//
// Convention: the history (tokens here, the session SAM and the skeleton SAM) holds exactly the sequence's
// committed tokens, in order. It never holds the pending root, the emitted token that the next step verifies first;
// queries append the root themselves (SamGraceConfig::history_excludes_root). Prefill appends the prompt chunk it
// commits, a C=1 step appends the tokens it commits (root plus accepted draft tokens; its bonus is the next root),
// and a return to the C=1 path rebuilds the history from the sequence's token list, whose last token is the root.
#pragma once

#include "kimi_spec_boost_v7.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <new>
#include <vector>

namespace kimi::spec_boost {

class SessionHistory {
public:
    // committed_only = false keeps the older rebuild, which also ingests the pending root.
    explicit SessionHistory(bool committed_only = true) : committed_only_(committed_only) {}

    void reset(SamGraceCtx* sam) {
        tokens_.clear();
        if (sam) sam_grace_reset_session(sam);
    }

    void append(SamGraceCtx* sam, const uint32_t* tokens, uint32_t count) {
        if (count == 0u) return;
        tokens_.insert(tokens_.end(), tokens, tokens + count);
        if (sam) sam_grace_ingest_session(sam, tokens, count);
    }

    // Grows the capacity for `count` more tokens (doubling), so the next append of up to `count` tokens does not
    // allocate for the history. False on host allocation failure, with the history unchanged.
    bool reserve_more(size_t count) noexcept {
        const size_t need = tokens_.size() + count;
        if (need <= tokens_.capacity()) return true;
        try {
            tokens_.reserve(std::max(need, 2u * tokens_.capacity()));
            return true;
        } catch (const std::bad_alloc&) {}
        try {
            tokens_.reserve(need);
            return true;
        } catch (const std::bad_alloc&) {
            return false;
        }
    }

    // all_tokens: the sequence's committed tokens followed by its pending root (committed_pos of them committed).
    void rebuild(SamGraceCtx* sam, const std::vector<uint32_t>& all_tokens, uint32_t committed_pos) {
        reset(sam);
        const size_t n = committed_only_ ? std::min<size_t>(committed_pos, all_tokens.size()) : all_tokens.size();
        append(sam, all_tokens.data(), uint32_t(n));
    }

    // The last (up to) `max_len` history tokens, for the SAM queries.
    const uint32_t* tail(uint32_t max_len, uint32_t* out_len) const {
        const uint32_t n = uint32_t(std::min<size_t>(tokens_.size(), max_len));
        *out_len = n;
        return n ? tokens_.data() + tokens_.size() - n : nullptr;
    }

    const std::vector<uint32_t>& tokens() const { return tokens_; }

    // Storage control for per-sequence indexes: reserve before the acquire fence, release when the sequence ends.
    void reserve(size_t n) { tokens_.reserve(n); }
    size_t capacity() const { return tokens_.capacity(); }
    void release() { std::vector<uint32_t>().swap(tokens_); }

private:
    bool committed_only_;
    std::vector<uint32_t> tokens_;
};

}  // namespace kimi::spec_boost
