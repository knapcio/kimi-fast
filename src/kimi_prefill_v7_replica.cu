// kimi_prefill_v7_replica.cu - Boot-time gather of the prefill-only replicated shared K2 + router shards.
//
// Every rank sends its own TP6 shard blob of each MoE layer through the comm_v5 sequence-parallel all-gather
// (pure byte copy) and keeps the five peer blobs in one HOST_NUMA buffer. The prefill row owner then computes
// the shared FFN and the router for its own rows with all six shards, so neither the shared FFN partials nor
// the BF16 MLP input of other ranks' rows cross the wire. Decode is untouched (own shard only).
//
// Per-rank blob layout (identical size on every rank, whole 8 KiB gather rows):
//   [0, REP_SH_BLOB_BYTES)             shared K2 gate | up | down | F16 scales (the live LoadedLayer layout)
//   [+0, +REP_RT_HDR_BYTES)            RepRouterHdr (router only)
//   [+256, +256 + cnt * 14336)         router weights BF16 [cnt, 7168]
//   [..., + cnt * 4)                   router bias FP32 [cnt], zero padding to REP_RT_BLOB_BYTES
#include "kimi_prefill_v7_bridge.h"

#include <algorithm>
#include <array>
#include <iterator>

namespace kimi_prefill_v7 {
namespace {

constexpr uint32_t REP_HDR_MAGIC = 0x52504C31u;  // "RPL1"

struct RepRouterHdr {
    uint32_t magic;
    uint32_t layer;
    uint32_t rank;
    uint32_t router_off;
    uint32_t router_cnt;
    uint32_t reserved[3];
};
static_assert(sizeof(RepRouterHdr) <= REP_RT_HDR_BYTES, "router header must fit its reserved bytes");
static_assert(REP_RT_HDR_BYTES % 256u == 0u, "router weights must stay 256-byte aligned");

bool layer_has_shared(const kimi::LoadedLayer& L) {
    return !L.is_dense_ffn && L.shared_gate_k2 != nullptr;
}

bool own_shared_contiguous(const kimi::LoadedLayer& L) {
    const uint8_t* g = L.shared_gate_k2;
    return g != nullptr && L.shared_k2_bytes >= REP_SH_BLOB_BYTES &&
           L.shared_up_k2 == g + REP_SH_CODES_BYTES &&
           L.shared_down_k2 == g + 2u * REP_SH_CODES_BYTES &&
           reinterpret_cast<const uint8_t*>(L.shared_scales) == g + 3u * REP_SH_CODES_BYTES;
}

bool own_router_ok(const kimi::LoadedLayer& L) {
    return L.w_router != nullptr && L.router_bias != nullptr &&
           L.router_w_bytes >= size_t(L.router_count) * KIMI_HIDDEN * sizeof(__nv_bfloat16) &&
           L.router_bias_bytes >= size_t(L.router_count) * sizeof(float) &&
           L.router_count > 0u && L.router_count <= REP_RT_MAX_ROWS &&
           uint64_t(L.router_offset) + uint64_t(L.router_count) <= uint64_t(KIMI_EXPERTS);
}

size_t rep_blob_bytes(bool with_router) {
    return REP_SH_BLOB_BYTES + (with_router ? REP_RT_BLOB_BYTES : 0u);
}

// Reduce each failure class independently so every rank sees the same result, even on mixed failures.
KimiFastStatus agree_status(CommV5Handle* comm, KimiFastStatus local) {
    constexpr KimiFastStatus errors[] = {KIMI_FAST_ERR_RDMA, KIMI_FAST_ERR_CUDA, KIMI_FAST_ERR_FORMAT,
                                         KIMI_FAST_ERR_OOM};
    uint8_t ok[std::size(errors)], all[std::size(errors)];
    for (size_t i = 0; i < std::size(errors); ++i) ok[i] = local != errors[i];
    if (!kimi_comm_v5_ctrl_allreduce_and_bytes(comm, ok, all, sizeof(ok))) return KIMI_FAST_ERR_RDMA;
    for (size_t i = 0; i < std::size(errors); ++i) {
        if (!all[i]) return errors[i];
    }
    return KIMI_FAST_OK;
}

KimiFastStatus allocation_status(cudaError_t rc) {
    if (rc == cudaSuccess) return KIMI_FAST_OK;
    if (rc != cudaErrorMemoryAllocation) return KIMI_FAST_ERR_CUDA;
    const cudaError_t pending = cudaGetLastError();
    return (pending == cudaSuccess || pending == cudaErrorMemoryAllocation) ? KIMI_FAST_ERR_OOM : KIMI_FAST_ERR_CUDA;
}

struct RepGather {
    CommV5Handle*            comm;
    const CommV5DevMem*      mem;
    const kimi::LoadedLayer* layers;
    bool                     with_router;
    cudaStream_t             st;
    PrefillReplicaSet&       out;

    uint32_t rk = 0u, me = 0u, rows_per_rank = 0u, wave_rows = 0u, slot = 0u;
    size_t   blob = 0u;
    uint8_t* stage_src = nullptr;
    uint8_t* stage_dst = nullptr;
    const PrefillReplicaLayout& layout;
    std::array<RepRouterHdr, KIMI_NUM_LAYERS> hdr_send{};
    std::array<RepRouterHdr, KIMI_NUM_LAYERS * COMM_V5_MAX_RANKS> hdr_recv{};
    bool local_ok = true;

    RepGather(CommV5Handle* c, const CommV5DevMem* m, const kimi::LoadedLayer* ls, bool rt, cudaStream_t s,
              PrefillReplicaSet& o, const PrefillReplicaLayout& plan)
        : comm(c), mem(m), layers(ls), with_router(rt), st(s), out(o), layout(plan) {
        rk            = m->ranks;
        me            = m->rank;
        blob          = rep_blob_bytes(rt);
#if KIMI_PREFILL_DOWN_OWNER_ROWS
        if (layout.down) blob += owner_down::padded_bytes;
#endif
        rows_per_rank = uint32_t(blob / REP_ROW_BYTES);
        wave_rows     = std::min<uint32_t>(rows_per_rank, uint32_t(m->prefill_peer_bytes / REP_ROW_BYTES));
    }

    KimiFastStatus allocate() {
        for (uint32_t i = 0; i < layout.count; ++i) {
            const auto& layer = layers[layout.indices[i]];
            if (!own_shared_contiguous(layer) || (with_router && !own_router_ok(layer))) return KIMI_FAST_ERR_FORMAT;
#if KIMI_PREFILL_DOWN_OWNER_ROWS
            if (layout.down && (!layer.w_down_proj || !layer.s_down_proj || layer.down_count != owner_down::cols(me) ||
                                layer.down_offset != owner_down::offset(me))) return KIMI_FAST_ERR_FORMAT;
#endif
        }
        if (!wave_rows || uint64_t(rk) * rows_per_rank > 0xFFFFull) return KIMI_FAST_ERR_RDMA;
        cudaError_t rc = out.buf.alloc_cuda(layout.peer_bytes(rk, with_router));
        if (rc == cudaSuccess) rc = cudaMalloc(&stage_src, blob);
        if (rc == cudaSuccess) rc = cudaMalloc(&stage_dst, size_t(rk) * blob);
#if KIMI_PREFILL_DOWN_OWNER_ROWS_CHECK
        if (rc == cudaSuccess && layout.down) {
            out.down_counts = reinterpret_cast<unsigned long long*>(
                static_cast<uint8_t*>(out.buf.ptr) + layout.count * (rk - 1u) * blob);
            rc = cudaMemsetAsync(out.down_counts, 0, 2 * sizeof(unsigned long long), st);
        }
#endif
        return allocation_status(rc);
    }

    KimiFastStatus barrier() {
        const cudaError_t rc = cudaStreamSynchronize(st);
        if (kimi_comm_v5_get_error(comm) != COMM_V5_OK) return agree_status(comm, KIMI_FAST_ERR_RDMA);
        return agree_status(comm, local_ok && rc == cudaSuccess ? KIMI_FAST_OK : KIMI_FAST_ERR_CUDA);
    }

    uint8_t* peer_slot(uint32_t i, uint32_t r) const {
        const uint32_t pi = (r < me) ? r : (r - 1u);
        return static_cast<uint8_t*>(out.buf.ptr) + (size_t(i) * (rk - 1u) + pi) * blob;
    }

    void stage_own_blob(uint32_t i) {
        const kimi::LoadedLayer& L = layers[layout.indices[i]];
        local_ok &= cudaMemcpyAsync(stage_src, L.shared_gate_k2, REP_SH_BLOB_BYTES,
                                    cudaMemcpyDefault, st) == cudaSuccess;
        if (!with_router) return;
        uint8_t* rt = stage_src + REP_SH_BLOB_BYTES;
        hdr_send[i] = RepRouterHdr{REP_HDR_MAGIC, layout.indices[i], me, L.router_offset, L.router_count, {0u, 0u, 0u}};
        const size_t w_bytes = size_t(L.router_count) * KIMI_HIDDEN * sizeof(__nv_bfloat16);
        local_ok &= cudaMemsetAsync(rt, 0, REP_RT_BLOB_BYTES, st) == cudaSuccess;
        local_ok &= cudaMemcpyAsync(rt, &hdr_send[i], sizeof(RepRouterHdr), cudaMemcpyHostToDevice, st) == cudaSuccess;
        local_ok &= cudaMemcpyAsync(rt + REP_RT_HDR_BYTES, L.w_router, w_bytes, cudaMemcpyDefault, st) == cudaSuccess;
        local_ok &= cudaMemcpyAsync(rt + REP_RT_HDR_BYTES + w_bytes, L.router_bias,
                                    size_t(L.router_count) * sizeof(float), cudaMemcpyDefault, st) == cudaSuccess;
    }

#if KIMI_PREFILL_DOWN_OWNER_ROWS
    bool stage_down(const kimi::LoadedLayer& L) {
        uint8_t* dst = stage_src + rep_blob_bytes(true);
        const size_t wb = owner_down::weight_bytes(me);
        // Every rank sends whole, equally sized gather rows, including the narrower shards' padding.
        if (cudaMemsetAsync(dst + wb + wb / 32, 0, owner_down::padded_bytes - wb - wb / 32, st)
            != cudaSuccess) return false;
        if (layout.weights_v7) {
            return cudaMemcpyAsync(dst, L.w_down_proj, wb, cudaMemcpyDefault, st) == cudaSuccess &&
                   cudaMemcpyAsync(dst + wb, L.s_down_proj, wb / 32, cudaMemcpyDefault, st) == cudaSuccess;
        }
        kimi_v7::Mxfp8WeightV7 w{L.down_count, KIMI_HIDDEN, reinterpret_cast<uint2*>(dst),
                                 reinterpret_cast<uint16_t*>(dst + wb)};
        return kimi_v7::launch_repack_mxfp8_v7(L.w_down_proj, L.s_down_proj, w, st);
    }
#endif

    void send_wave(uint32_t off) {
        kimi_comm_v5_prefill_sp_ag_bf16_send(mem, reinterpret_cast<const comm_v5_bf16_t*>(stage_src),
                                             nullptr, nullptr, rk * rows_per_rank, REP_ROW_BYTES / 2u,
                                             off, wave_rows, slot, st);
    }

    void wait_wave(uint32_t off) {
        kimi_comm_v5_prefill_sp_ag_bf16_wait(mem, reinterpret_cast<comm_v5_bf16_t*>(stage_dst),
                                             nullptr, nullptr, rk * rows_per_rank, REP_ROW_BYTES / 2u,
                                             off, wave_rows, slot, st);
        ++slot;
    }

    void store_shards(uint32_t i) {
        for (uint32_t r = 0u; r < rk; r++) {
            const uint8_t* src = stage_dst + size_t(r) * blob;
            if (with_router) {
                local_ok &= cudaMemcpyAsync(&hdr_recv[size_t(i) * rk + r], src + REP_SH_BLOB_BYTES,
                                            sizeof(RepRouterHdr), cudaMemcpyDeviceToHost, st) == cudaSuccess;
            }
            if (r != me) {
                local_ok &= cudaMemcpyAsync(peer_slot(i, r), src, blob, cudaMemcpyDefault, st) == cudaSuccess;
            }
        }
    }

    // Every rank issues the same collectives even after a local copy failure.
    KimiFastStatus gather_layer(uint32_t i) {
        stage_own_blob(i);
#if KIMI_PREFILL_DOWN_OWNER_ROWS
        if (layout.down) local_ok &= stage_down(layers[layout.indices[i]]);
#endif
        for (uint32_t off = 0u; off < rows_per_rank; off += wave_rows) {
            if (slot == COMM_V5_PREFILL_SLOTS - 1u) {
                const KimiFastStatus rc = barrier();
                if (rc != KIMI_FAST_OK) return rc;
                slot = 0u;
            }
            send_wave(off);
            wait_wave(off);
        }
        store_shards(i);
        return KIMI_FAST_OK;
    }

    // Peer router headers must describe the exact contiguous TP partition of all experts.
    bool headers_ok() const {
        for (size_t i = 0u; i < layout.count; i++) {
            uint32_t next_off = 0u;
            for (uint32_t r = 0u; r < rk; r++) {
                const RepRouterHdr& h = hdr_recv[i * rk + r];
                if (h.magic != REP_HDR_MAGIC || h.layer != layout.indices[i] || h.rank != r ||
                    h.router_cnt == 0u || h.router_cnt > REP_RT_MAX_ROWS || h.router_off != next_off) {
                    return false;
                }
                next_off += h.router_cnt;
            }
            if (next_off != KIMI_EXPERTS) return false;
        }
        return true;
    }

    void bind_pointers() {
        for (size_t i = 0u; i < layout.count; i++) {
            const kimi::LoadedLayer& L = layers[layout.indices[i]];
            PrefillReplicaLayer& R = out.layers[layout.indices[i]];
            for (uint32_t r = 0u; r < rk; r++) {
                const uint8_t* b = (r == me) ? L.shared_gate_k2 : peer_slot(uint32_t(i), r);
                R.shared_k2[r] = b;
#if KIMI_PREFILL_DOWN_OWNER_ROWS
                if (layout.down && r != me) R.down_peer[r] = b + rep_blob_bytes(true);
#endif
                if (!with_router) continue;
                const RepRouterHdr& h = hdr_recv[i * rk + r];
                const uint8_t* rt = (r == me) ? nullptr : b + REP_SH_BLOB_BYTES + REP_RT_HDR_BYTES;
                R.router_w[r]    = (r == me) ? L.w_router : reinterpret_cast<const __nv_bfloat16*>(rt);
                R.router_bias[r] = (r == me) ? L.router_bias
                    : reinterpret_cast<const float*>(rt + size_t(h.router_cnt) * KIMI_HIDDEN * sizeof(__nv_bfloat16));
                R.router_off[r]  = h.router_off;
                R.router_cnt[r]  = h.router_cnt;
            }
        }
    }

    KimiFastStatus free_stage() {
        const cudaError_t src_rc = stage_src ? cudaFree(stage_src) : cudaSuccess;
        const cudaError_t dst_rc = stage_dst ? cudaFree(stage_dst) : cudaSuccess;
        return src_rc == cudaSuccess && dst_rc == cudaSuccess ? KIMI_FAST_OK : KIMI_FAST_ERR_CUDA;
    }
};

}  // namespace

bool PrefillReplicaSet::free() {
    const bool ok = buf.free();
#if KIMI_PREFILL_DOWN_OWNER_ROWS
    down = false;
#endif
#if KIMI_PREFILL_DOWN_OWNER_ROWS_CHECK
    down_chunks = 0;
    down_counts = nullptr;
#endif
    shared = false;
    router = false;
    ranks  = 0u;
    for (auto& L : layers) L = PrefillReplicaLayer{};
    return ok;
}

KimiFastStatus agree_prefill_replica_layout(CommV5Handle* comm, const kimi::LoadedLayer* layers,
                                           uint32_t num_layers, PrefillReplicaLayout& layout) {
    layout.count = 0;
    // AND retains a bit only when all ranks agree on presence (2) or absence (1).
    std::array<uint8_t, KIMI_NUM_LAYERS> local{}, all{};
    for (size_t l = 0; l < local.size(); ++l) {
        local[l] = layers && l < num_layers && layer_has_shared(layers[l]) ? 2u : 1u;
    }
    if (!kimi_comm_v5_ctrl_allreduce_and_bytes(comm, local.data(), all.data(), all.size())) return KIMI_FAST_ERR_RDMA;
    for (uint32_t l = 0; l < all.size(); ++l) {
        if (!all[l]) return KIMI_FAST_ERR_FORMAT;
        if (all[l] == 2u) layout.indices[layout.count++] = l;
    }
    return KIMI_FAST_OK;
}

uint64_t PrefillReplicaLayout::peer_bytes(uint32_t ranks, bool with_router) const {
    if (ranks < 2u || ranks > COMM_V5_MAX_RANKS) return 0;
#if KIMI_PREFILL_DOWN_OWNER_ROWS
    if (with_router && down) {
        uint64_t payload = uint64_t(count) * (ranks - 1u) * (rep_blob_bytes(true) + owner_down::padded_bytes);
#if KIMI_PREFILL_DOWN_OWNER_ROWS_CHECK
        payload += 2 * sizeof(unsigned long long);
#endif
        return payload;
    }
#endif
    return uint64_t(count) * (ranks - 1u) * rep_blob_bytes(with_router);
}

KimiFastStatus build_prefill_replicas(CommV5Handle* comm, const CommV5DevMem* mem,
                                      const kimi::LoadedLayer* layers, const PrefillReplicaLayout& layout,
                                      bool with_router, cudaStream_t st, PrefillReplicaSet& out) {
    out.free();
    if (!comm || !mem || !mem->ctl || mem->loopback_mode != 0u || !layers ||
        !layout.count || layout.count > KIMI_NUM_LAYERS || mem->ranks < 2u ||
        mem->ranks > COMM_V5_MAX_RANKS || mem->rank >= mem->ranks) {
        return KIMI_FAST_ERR_INVALID_ARG;
    }
#if KIMI_PREFILL_DOWN_OWNER_ROWS
    if (layout.down && (!with_router || mem->ranks != KIMI_TP_RANKS)) return KIMI_FAST_ERR_INVALID_ARG;
#endif
    RepGather g(comm, mem, layers, with_router, st, out, layout);

    KimiFastStatus rc = agree_status(comm, g.allocate());
    for (uint32_t i = 0; rc == KIMI_FAST_OK && i < layout.count; ++i) {
        rc = g.gather_layer(i);
    }
    if (rc == KIMI_FAST_OK) rc = g.barrier();
    const KimiFastStatus cleanup = g.free_stage();
    if (rc == KIMI_FAST_ERR_OOM) {
        const bool replica_freed = out.free();
        return agree_status(comm, replica_freed && cleanup == KIMI_FAST_OK ? rc : KIMI_FAST_ERR_CUDA);
    }
    if (rc == KIMI_FAST_OK) {
        KimiFastStatus local = cleanup;
        if (local == KIMI_FAST_OK && with_router && !g.headers_ok()) local = KIMI_FAST_ERR_FORMAT;
        rc = agree_status(comm, local);
    }
    if (rc != KIMI_FAST_OK) {
        out.free();
        return rc;
    }
    g.bind_pointers();
#if KIMI_PREFILL_DOWN_OWNER_ROWS
    out.down = layout.down;
#endif
    out.ranks  = g.rk;
    out.shared = true;
    out.router = with_router;
    return KIMI_FAST_OK;
}

}  // namespace kimi_prefill_v7
