#include "tp5_root_decoder.h"
#include "verbs_rails.h"
#include "engine_ctrl.h"
#include "kimi_fast_batch.h"
#include "kimi_pack_bridge.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#include <vector>

using namespace kimi::ctrl;

namespace {

constexpr uint32_t ranks = 5u;
constexpr uint32_t context_limit = 524288u;
constexpr uint64_t boot_protocol = 0x35544F4F42355054ull; // TP5BOOT5
constexpr uint32_t ctrl_save_prefix = 32u;
constexpr uint32_t ctrl_restore_prefix = 33u;

bool requested_layers(uint32_t& layers) {
    layers = KIMI_NUM_LAYERS;
    const char* text = std::getenv("KIMI_FAST_LAYERS");
    if (!text) return true;
    const auto* end = text + std::strlen(text);
    auto read = std::from_chars(text, end, layers);
    return read.ec == std::errc{} && read.ptr == end && layers > 0u && layers <= KIMI_NUM_LAYERS;
}

bool valid_tokens(const uint32_t* tokens, uint32_t count) {
    return tokens && count && std::all_of(tokens, tokens + count, [](uint32_t t) { return t < KIMI_VOCAB; });
}

}  // namespace

struct KimiFastHandle {
    ~KimiFastHandle() {
        decoder.reset();
        if (stream) cudaStreamDestroy(stream);
        if (comm) kimi_comm_v5_shutdown(comm);
        embed.free();
        kimi::free_pack_v6_bridge(pack);
    }

    uint32_t rank = 0u;
    uint32_t capacity = 0u;
    bool pending_commit = false;
    bool ready = false;
    cudaStream_t stream = nullptr;
    CommV5Handle* comm = nullptr;
    kimi::PackV6OwnedHandle* pack = nullptr;
    kimi::HostNumaBuf embed;
    std::vector<kimi::LoadedLayer> layers;
    std::vector<uint32_t> input;
    std::vector<uint32_t> prefix;
    uint32_t prefix_next_token = 0u;
    std::unique_ptr<kimi::Tp5RootDecoder> decoder;

    KimiFastStatus abort(KimiFastStatus status) {
        kimi_comm_v5_inject_error(comm, COMM_V5_ERR_STOPPED);
        kimi_comm_v5_close_ctrl(comm);
        ready = false;
        return status;
    }

    bool acquire(uint32_t start, uint32_t count) const {
        return count && start <= capacity && count <= capacity - start &&
               (start == 0u || start == decoder->length());
    }

    KimiFastStatus consume(const uint32_t* tokens, uint32_t count, uint32_t start,
                           bool sample, uint32_t& output) {
        if (start == 0u) {
            const auto status = decoder->reset();
            if (status != KIMI_FAST_OK) return status;
            pending_commit = false;
            prefix.clear();
        }
        for (uint32_t first = 0u; first < count;) {
            const uint32_t rows = std::min(kimi::TP5_PREFILL_ROWS, count - first);
            const auto status = decoder->prefill(tokens + first, rows, output, stream,
                                                 sample && first + rows == count);
            if (status != KIMI_FAST_OK) return status;
            first += rows;
        }
        return KIMI_FAST_OK;
    }

    bool agree_boot(uint32_t count) const {
        using Profile = std::array<uint64_t, 4>;
        const uint64_t common = kimi::pack_v6_tp5_common_hash(pack);
        const Profile local{boot_protocol, common, count, capacity};
        Profile head{};
        if (rank == 0u) {
            head = local;
            if (!kimi_comm_v5_bcast_ctrl(comm, &head, sizeof(head))) return false;
        } else if (!kimi_comm_v5_recv_ctrl_idle(comm, &head, sizeof(head))) {
            return false;
        }
        const uint8_t same = common != 0u && local == head;
        uint8_t agreed = 0u;
        return kimi_comm_v5_ctrl_allreduce_and_bytes(comm, &same, &agreed, sizeof(agreed)) && agreed != 0u;
    }

    KimiFastStatus sync_prefix(uint32_t op, uint32_t length) {
        if (rank == 0u) {
            const CtrlCmd cmd{op, 0u, 0u, length};
            if (!kimi_comm_v5_bcast_ctrl(comm, &cmd, sizeof(cmd))) return abort(KIMI_FAST_ERR_RDMA);
        }
        const auto status = op == ctrl_save_prefix ?
            (decoder->length() == length ? decoder->save_prefix(stream) : KIMI_FAST_ERR_FORMAT) :
            decoder->restore_prefix(length, stream);
        const uint8_t local = status == KIMI_FAST_OK;
        uint8_t all = 0u;
        if (!kimi_comm_v5_ctrl_allreduce_and_bytes(comm, &local, &all, sizeof(all))) {
            return abort(KIMI_FAST_ERR_RDMA);
        }
        if (!all) return abort(status == KIMI_FAST_OK ? KIMI_FAST_ERR_FORMAT : status);
        return KIMI_FAST_OK;
    }
};

extern "C" {

KimiFastStatus kimi_fast_init(const KimiFastConfig* cfg, KimiFastHandle** out_handle) {
    if (!out_handle) return KIMI_FAST_ERR_INVALID_ARG;
    *out_handle = nullptr;
    uint32_t count = 0u;
    if (!cfg || cfg->world_size != ranks || cfg->rank >= ranks || cfg->enable_dspark || cfg->enable_ec_mxfp8 ||
        !cfg->max_context || cfg->max_context > context_limit || !cfg->pack_path || !*cfg->pack_path ||
        !cfg->peers || !*cfg->peers || std::strcmp(cfg->peers, "loopback") == 0 || !cfg->rdma_devs ||
        !requested_layers(count)) return KIMI_FAST_ERR_INVALID_ARG;
    try {
        kimi::VerbsRails rails;
        std::string err;
        if (!kimi::parse_verbs(cfg->rdma_devs, rails, err)) {
            std::fprintf(stderr, "[kimi-tp5] --verbs: %s\n", err.c_str());
            return KIMI_FAST_ERR_INVALID_ARG;
        }
        auto h = std::make_unique<KimiFastHandle>();
        h->rank = cfg->rank;
        h->capacity = cfg->max_context;
        // The socket layer can then reject a whole chunk before receiving its payload.
        if (h->rank != 0u) h->input.resize(h->capacity);
        else h->prefix.reserve(h->capacity);

        uint8_t *lm_w = nullptr, *lm_s = nullptr;
        __nv_bfloat16 *final_norm = nullptr, *res_norm = nullptr, *res_proj = nullptr;
        kimi::LoadedDSpark draft;
        if (!kimi::try_load_pack_v6_bridge(cfg->pack_path, cfg->rank, ranks, count, false,
                &h->pack, h->layers, h->embed, &lm_w, &lm_s, &final_norm, &res_norm, &res_proj, draft)) {
            return KIMI_FAST_ERR_IO;
        }

        CommV5Config network{};
        network.rank = cfg->rank;
        network.world_size = ranks;
        network.dev0 = rails.dev[0].c_str();
        network.dev1 = rails.dev[1].c_str();
        network.gid_idx = rails.gid[0];
        network.gid_idx1 = rails.gid[1];
        network.gid_idx1_set = 1u;
        network.peers_csv = cfg->peers;
        network.max_send_wr = 64u;
        network.signal_interval = 1u;
        network.single_rail_thresh = 22528u;
        network.prefill_peer_bytes = 256u * 1024u;
        network.timeout_ms = 30000u;
        network.proxy_cores[0] = network.proxy_cores[1] = -1;
        if (kimi_comm_v5_init(&network, &h->comm) != COMM_V5_OK) return KIMI_FAST_ERR_RDMA;
        if (!h->agree_boot(count)) {
            std::fprintf(stderr, "[kimi-tp5 r%u] ranks disagree on packs or context capacity\n", h->rank);
            return h->abort(KIMI_FAST_ERR_FORMAT);
        }

        auto status = KIMI_FAST_ERR_CUDA;
        if (cudaStreamCreateWithFlags(&h->stream, cudaStreamNonBlocking) == cudaSuccess) {
            h->decoder = std::make_unique<kimi::Tp5RootDecoder>();
            const kimi::Tp5RootModel model{h->layers, static_cast<const __nv_bfloat16*>(h->embed.ptr),
                                           lm_w, lm_s, final_norm, res_norm, res_proj};
            status = h->decoder->init(model, kimi_comm_v5_dev_mem(h->comm), h->capacity);
        }
        const uint8_t local_ready = status == KIMI_FAST_OK;
        uint8_t all_ready = 0u;
        if (!kimi_comm_v5_ctrl_allreduce_and_bytes(h->comm, &local_ready, &all_ready, sizeof(all_ready))) {
            return h->abort(KIMI_FAST_ERR_RDMA);
        }
        if (!all_ready) return h->abort(status == KIMI_FAST_OK ? KIMI_FAST_ERR_OOM : status);
        h->ready = true;
        std::fprintf(stderr, "[kimi-tp5 r%u] ready: %u layers, %u tokens, local manifest %016llx, common %016llx\n",
                     h->rank, count, h->capacity,
                     static_cast<unsigned long long>(kimi::pack_v6_manifest_hash(h->pack)),
                     static_cast<unsigned long long>(kimi::pack_v6_tp5_common_hash(h->pack)));
        *out_handle = h.release();
        return KIMI_FAST_OK;
    } catch (const std::bad_alloc&) {
        return KIMI_FAST_ERR_OOM;
    } catch (...) {
        return KIMI_FAST_ERR_CUDA;
    }
}

KimiFastStatus kimi_fast_init_v2(const KimiFastConfig* cfg, const KimiFastInitOptions* opts,
                                  KimiFastHandle** out_handle) {
    if (!opts || (opts->struct_size != offsetof(KimiFastInitOptions, kv_admission_cap) &&
                  opts->struct_size != sizeof(*opts)) || opts->enable_turbo ||
        (opts->struct_size == sizeof(*opts) && opts->kv_admission_cap > 1u)) {
        if (out_handle) *out_handle = nullptr;
        return KIMI_FAST_ERR_INVALID_ARG;
    }
    return kimi_fast_init(cfg, out_handle);
}

int32_t kimi_fast_query_caps(KimiFastHandle* h, KimiFastCaps* caps) {
    if (!h || !h->ready || !caps) return KIMI_BATCH_ERR_INVALID_ARG;
    *caps = {};
    caps->abi_version = KIMI_BATCH_ABI_VERSION;
    caps->max_context_tokens = h->capacity;
    caps->max_concurrency = 1u;
    caps->kv_pool_tokens = h->capacity;
    caps->supports_prefix_cache = 1u;
    caps->reserved[0] = KIMI_CAP_SINGLE_NATIVE_CONTEXT;
    return KIMI_BATCH_OK;
}

KimiFastStatus kimi_fast_prefill_chunk_remaining(KimiFastHandle* h, uint32_t seq_id, const uint32_t* tokens,
                                                uint32_t count, uint32_t start, uint32_t remaining,
                                                uint32_t* next_token) {
    if (!h || !h->ready || h->rank != 0u || seq_id != 0u || !next_token ||
        remaining < count || !h->acquire(start, remaining) ||
        !valid_tokens(tokens, count)) return KIMI_FAST_ERR_INVALID_ARG;
    const bool sample = remaining == count;
    const CtrlCmd cmd{sample ? CTRL_PREFILL : CTRL_PREFILL_REMAINING, 0u, count, start};
    if (!kimi_comm_v5_bcast_ctrl(h->comm, &cmd, sizeof(cmd)) ||
        (!sample && !kimi_comm_v5_bcast_ctrl(h->comm, &remaining, sizeof(remaining))) ||
        !kimi_comm_v5_bcast_ctrl(h->comm, tokens, size_t(count) * sizeof(uint32_t))) return h->abort(KIMI_FAST_ERR_RDMA);
    const auto status = h->consume(tokens, count, start, sample, *next_token);
    return status == KIMI_FAST_OK ? status : h->abort(status);
}

KimiFastStatus kimi_fast_prefill_chunk(KimiFastHandle* h, uint32_t seq_id, const uint32_t* tokens,
                                       uint32_t count, uint32_t start, uint32_t* next_token) {
    return kimi_fast_prefill_chunk_remaining(h, seq_id, tokens, count, start, count, next_token);
}

KimiFastStatus kimi_fast_single_lookup_prefix(KimiFastHandle* h, const uint32_t* tokens, uint32_t count,
                                              uint32_t* cached_tokens, uint32_t* next_token) {
    if (!h || !h->ready || h->rank != 0u || !tokens || count == 0u || count > h->capacity ||
        !cached_tokens || !next_token || h->pending_commit) return KIMI_FAST_ERR_INVALID_ARG;
    *cached_tokens = 0u;
    if (h->prefix.empty() || count < h->prefix.size() || !std::equal(h->prefix.begin(), h->prefix.end(), tokens)) {
        return KIMI_FAST_OK;
    }
    const auto length = static_cast<uint32_t>(h->prefix.size());
    const auto status = h->sync_prefix(ctrl_restore_prefix, length);
    if (status != KIMI_FAST_OK) return status;
    *cached_tokens = length;
    *next_token = h->prefix_next_token;
    return KIMI_FAST_OK;
}

KimiFastStatus kimi_fast_single_save_prefix(KimiFastHandle* h, const uint32_t* tokens, uint32_t count,
                                            uint32_t next_token) {
    if (!h || !h->ready || h->rank != 0u || h->pending_commit || count != h->decoder->length() ||
        !valid_tokens(tokens, count) || next_token >= KIMI_VOCAB) return KIMI_FAST_ERR_INVALID_ARG;
    const auto status = h->sync_prefix(ctrl_save_prefix, count);
    if (status != KIMI_FAST_OK) return status;
    h->prefix.assign(tokens, tokens + count);
    h->prefix_next_token = next_token;
    return KIMI_FAST_OK;
}

KimiFastStatus kimi_fast_step_verify(KimiFastHandle* h, const KimiStepState* state,
                                      uint32_t* tokens, uint32_t* accepted) {
    if (accepted) *accepted = 0u;
    if (!h || !h->ready || h->rank != 0u || !state || !tokens || !accepted || h->pending_commit ||
        state->seq_id != 0u || state->active_rows != 1u || state->flags != 1u ||
        state->positions[0] != state->kv_len || state->kv_len != h->decoder->length() ||
        state->kv_len >= h->capacity || state->tokens[0] >= KIMI_VOCAB) return KIMI_FAST_ERR_INVALID_ARG;

    const CtrlCmd cmd{CTRL_VERIFY, 0u, state->tokens[0], state->kv_len};
    if (!kimi_comm_v5_bcast_ctrl(h->comm, &cmd, sizeof(cmd))) return h->abort(KIMI_FAST_ERR_RDMA);
    const auto status = h->decoder->decode(state->tokens[0], tokens[0], h->stream);
    if (status != KIMI_FAST_OK) return h->abort(status);
    *accepted = 1u;
    h->pending_commit = true;
    return KIMI_FAST_OK;
}

KimiFastStatus kimi_fast_commit(KimiFastHandle* h, uint32_t seq_id, const uint32_t* path, uint32_t count) {
    if (!h || !h->ready || h->rank != 0u || seq_id || count != 1u || !path || path[0] || !h->pending_commit) {
        return KIMI_FAST_ERR_INVALID_ARG;
    }
    h->pending_commit = false;
    return KIMI_FAST_OK;
}

KimiFastStatus kimi_fast_set_sampling(KimiFastHandle* h, float temperature, uint64_t) {
    return h && h->ready && temperature == 0.0f ? KIMI_FAST_OK : KIMI_FAST_ERR_INVALID_ARG;
}

KimiFastStatus kimi_fast_run_follower(KimiFastHandle* h) {
    if (!h || !h->ready || h->rank == 0u) return KIMI_FAST_ERR_INVALID_ARG;
    for (;;) {
        CtrlCmd cmd{};
        if (!kimi_comm_v5_recv_ctrl_idle(h->comm, &cmd, sizeof(cmd))) return h->abort(KIMI_FAST_ERR_RDMA);
        if (cmd.op == CTRL_SHUTDOWN) return KIMI_FAST_OK;
        if (cmd.seq_id) return h->abort(KIMI_FAST_ERR_FORMAT);
        uint32_t next_token = 0u;
        KimiFastStatus status = KIMI_FAST_ERR_INVALID_ARG;
        if (cmd.op == CTRL_PREFILL || cmd.op == CTRL_PREFILL_REMAINING) {
            uint32_t remaining = cmd.count;
            if (cmd.op == CTRL_PREFILL_REMAINING &&
                !kimi_comm_v5_recv_ctrl(h->comm, &remaining, sizeof(remaining))) return h->abort(KIMI_FAST_ERR_RDMA);
            if (!cmd.count || remaining < cmd.count || !h->acquire(cmd.start_pos, remaining)) {
                return h->abort(KIMI_FAST_ERR_FORMAT);
            }
            if (!kimi_comm_v5_recv_ctrl(h->comm, h->input.data(), size_t(cmd.count) * sizeof(uint32_t))) {
                return h->abort(KIMI_FAST_ERR_RDMA);
            }
            if (valid_tokens(h->input.data(), cmd.count)) {
                status = h->consume(h->input.data(), cmd.count, cmd.start_pos, remaining == cmd.count, next_token);
            }
        } else if (cmd.op == CTRL_VERIFY && cmd.count < KIMI_VOCAB &&
                   cmd.start_pos == h->decoder->length() && cmd.start_pos < h->capacity) {
            status = h->decoder->decode(cmd.count, next_token, h->stream);
        } else if ((cmd.op == ctrl_save_prefix || cmd.op == ctrl_restore_prefix) && cmd.count == 0u &&
                   cmd.start_pos > 0u && cmd.start_pos <= h->capacity) {
            status = h->sync_prefix(cmd.op, cmd.start_pos);
        }
        if (status != KIMI_FAST_OK) return h->abort(status);
    }
}

void kimi_fast_free(KimiFastHandle* h) {
    if (h && h->ready && h->rank == 0u) {
        const CtrlCmd bye{CTRL_SHUTDOWN, 0u, 0u, 0u};
        if (!kimi_comm_v5_bcast_ctrl(h->comm, &bye, sizeof(bye))) h->abort(KIMI_FAST_ERR_RDMA);
    }
    delete h;
}

const char* kimi_fast_version() { return "libkimi_fast/tp5-target-512k-v5"; }

}  // extern "C"
