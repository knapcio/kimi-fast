#pragma once

#include "target_root_decode.h"

#include <memory>
#include <vector>

namespace kimi {

constexpr uint32_t TP5_PREFILL_ROWS = 16u;

// Borrowed from a single rank's checked TP5 pack.
struct Tp5RootModel {
    const std::vector<LoadedLayer>& layers;
    const __nv_bfloat16* embed;
    const uint8_t* lm_w;
    const uint8_t* lm_s;
    const __nv_bfloat16* final_norm;
    const __nv_bfloat16* res_norm;
    const __nv_bfloat16* res_proj;
};

// One target-only sequence. Transport and model must outlive the decoder.
// A step is submitted on one stream and published after that stream completes.
class Tp5RootDecoder {
public:
    Tp5RootDecoder();
    ~Tp5RootDecoder();
    Tp5RootDecoder(const Tp5RootDecoder&) = delete;
    Tp5RootDecoder& operator=(const Tp5RootDecoder&) = delete;

    KimiFastStatus init(const Tp5RootModel& model, const CommV5DevMem& comm, uint32_t max_context);
    KimiFastStatus reset();

    KimiFastStatus decode(uint32_t token, uint32_t& next_token, cudaStream_t stream);
    KimiFastStatus ingest(uint32_t token, cudaStream_t stream);
    KimiFastStatus prefill(const uint32_t* tokens, uint32_t rows, uint32_t& next_token,
                           cudaStream_t stream, bool sample);
    uint32_t length() const;
    KimiFastStatus save_prefix(cudaStream_t stream);
    KimiFastStatus restore_prefix(uint32_t length, cudaStream_t stream);

    // The same submission path split at collective boundaries, for schedulers
    // hosting several ranks on one GPU. Advance every rank before waiting.
    KimiFastStatus begin(uint32_t token, cudaStream_t stream, bool sample = true);
    KimiFastStatus begin_prefill(const uint32_t* tokens, uint32_t rows, cudaStream_t stream, bool sample);
    KimiFastStatus advance(bool& pending);
    KimiFastStatus finish(uint32_t& next_token);

private:
    KimiFastStatus run(uint32_t token, uint32_t& next_token, cudaStream_t stream, bool sample);
    KimiFastStatus complete(KimiFastStatus submitted, uint32_t& next_token);
    struct State;
    std::unique_ptr<State> state_;
};

}  // namespace kimi
