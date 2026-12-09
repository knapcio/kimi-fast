// z2b_boot.cu — Default-mode boot compression of MXFP8 dense decode weights to lossless Z2B-MXFP8 blobs.
//
// Per group of consecutive layers (about kGroupBlobBytes of blobs):
//   1. (once, all layers) measure every candidate on the CPU pool: histogram, escape counts, exact blob size,
//   2. encode on the CPU pool into a reused host-visible VMM staging buffer (work items = blob metadata + runs
//      of half-groups) and validate every blob on the host,
//   3. copy the group's blobs into one cudaMalloc arena and decode each one on the GPU against its MXFP8 source,
//      byte for byte. The blobs live in cudaMalloc memory because the GB10 GPU streams it measurably faster than
//      HOST_NUMA VMM memory (bench/test_z2b_engine_wire --placement),
//   4. relocate every other SEC_DENSE tensor the group's layers still reference (failed candidates included)
//      into a VMM arena, register the verified blobs under their MXFP8 keys and release the dead MXFP8 slabs.
// Steps 1-3 change nothing visible, so any failure there keeps the group's MXFP8 weights (its spans stay live).
#include "z2b_boot.h"

#include "dense_slab_plan.h"
#include "kimi_pack_bridge.h"
#include "kimi_z2b_mxfp8.h"
#include "kimi_z2b_mxfp8_cuda.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <exception>
#include <thread>

namespace kimi {

namespace {

using kimi_z2b::Z2bEncodePlan;
using slab::ArenaGuard;
using slab::ConvTensor;
using slab::Reloc;
using slab::align256;

constexpr const char* kTag = "z2b";
constexpr uint64_t kGroupBlobBytes        = 512ull << 20;  // blobs per arena: bounds peak RAM, amortizes 2 MiB rounding
constexpr uint64_t kLmHeadCarveoutReserve = 184ull << 20;  // reserved carve-out budget so lm_head (~170 MiB) always fits
constexpr uint32_t kMaxGroupCands         = 64u;
constexpr uint32_t kChunkGroups           = 512u;          // half-groups per encode work item
// Z2B blobs stay GPU_CACHEABLE_YES in the display carve-out: Z2B kernels share 128 B metadata/escape lines
// across warps, up_proj relies on L2 prefetch, and fused Z2B prefill GEMM (M < 256) reuses weight tiles across
// M-tiles (GPU_CACHEABLE_NO regressed lm_head by ~9-14% and M=128 fused prefill by 1.82x on GB10).
constexpr bool kCarveoutGpuCacheable = true;
// One stream's MXFP8 decode scratch: the largest set one consumer decodes at once is a KDA qkvg (+ f_a + b)
// copy, 8336 x 7168 tiles + scales = 61.6 MB. Prefill decodes the layer-0 dense {gate, up} pair (83.1 MB) one
// tensor at a time (41.6 MB each; z2b_l1_decode_bytes).
constexpr size_t kScratchBytes = kZ2bDecodeScratchBytes;
// KDA f_a [128, 7168] and b [16, 7168] ride in the fused qkvg decode GEMV: compressing them keeps that launch a
// single Z2B kernel instead of a Z2B launch plus a small MXFP8 launch.
constexpr bool kCompressKdaFaB = true;
// MLA fused decode input launch {q_a [1536], kv_a [576], g_proj [2048], indexer wk [128]} x 7168: compressed as one
// launch (bench/test_z2b_engine_wire, rank 3, all 24 MLA layers: 141 -> 126 us at M = 1 / 6 / 16; any Z2B + MXFP8
// split of it measured slower). q_b [3072, 1536] is no faster from Z2B in the engine (+0.1 / +0.2 us at M = 1 / 6),
// and compressing the indexer wq_b without it slows their fused launch, so both stay MXFP8, as does the indexer
// weights_proj [32, 7168] (launched alone, no faster from Z2B).
constexpr bool kCompressMla = true;
// Layer-0 dense FFN: only the fused {gate, up} decode GEMV (2 x [5632, 7168]) is faster on Z2B. down [7168, 5632]
// shrinks by only 2 % and its GEMV is no faster (bench/bench_z2b_moe_dense), so it stays MXFP8.
constexpr uint32_t kDenseFfnRows = 5632u;

using Clock = std::chrono::steady_clock;
double since(Clock::time_point t0) { return std::chrono::duration<double>(Clock::now() - t0).count(); }

unsigned pool_threads() {
    const unsigned n = std::thread::hardware_concurrency();
    return std::max(1u, std::min(n ? n : 8u, 64u));
}

// Runs fn(i) for i in [0, n) on `nt` threads (the caller is one of them). Returns false if any call threw.
template <class F>
bool run_pool(size_t n, unsigned nt, F&& fn) {
    std::atomic<size_t> next{0};
    std::atomic<bool> ok{true};
    auto worker = [&]() {
        for (size_t i = next.fetch_add(1); i < n; i = next.fetch_add(1)) {
            try {
                fn(i);
            } catch (...) {
                ok = false;
            }
        }
    };
    nt = unsigned(std::max<size_t>(1u, std::min<size_t>(nt, n)));
    std::vector<std::thread> pool;
    try {
        pool.reserve(nt - 1u);
        for (unsigned t = 1u; t < nt; t++) pool.emplace_back(worker);
    } catch (...) {
        ok = false;  // fewer helpers; the caller still drains every item
    }
    worker();
    for (auto& th : pool) th.join();
    return ok.load();
}

struct Cand {
    uint32_t      layer = 0u;   // loop position in `layers`
    ConvTensor    t{};
    Z2bEncodePlan plan;
    bool          measured = false;
    uint64_t      off = 0ull;   // blob offset inside the group's staging buffer and device arena
    uint8_t*      host = nullptr;  // staging copy (CPU encoder output)
    uint8_t*      blob = nullptr;  // device copy (registered)
    bool          verified = false;
};

// Device arena owned until handed to the boot state: GB10 display carve-out first, cudaMalloc fallback.
struct DevArena {
    Gb10CarveoutGuard guard;
    uint8_t* p() const { return guard.bytes_ptr(); }
    size_t   bytes() const { return guard.buf.bytes; }
    bool     is_carveout() const { return guard.buf.is_carveout; }
    size_t   carveout_bytes() const { return guard.buf.is_carveout ? guard.buf.alloc_bytes : 0u; }
    bool alloc(size_t n, bool try_carveout) {
        if (try_carveout) return guard.alloc(n, kCarveoutGpuCacheable, /*allow_fallback=*/true);
        (void)gb10_carveout_free(guard.buf);
        void* raw = nullptr;
        if (cudaMalloc(&raw, n) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        guard.buf.ptr           = raw;
        guard.buf.bytes         = n;
        guard.buf.alloc_bytes   = n;
        guard.buf.vmm_handle    = 0ull;
        guard.buf.is_carveout   = false;
        guard.buf.gpu_cacheable = true;
        return true;
    }
    Gb10CarveoutBuf release() { return guard.release(); }
};

// Host-visible staging for the CPU encoder, reused by every group (freed when boot compression ends).
struct Staging {
    HostNumaBuf buf{};
    Staging() = default;
    Staging(const Staging&) = delete;
    Staging& operator=(const Staging&) = delete;
    ~Staging() { if (buf.ptr) buf.free(); }
    uint8_t* get(size_t n) {
        if (buf.ptr && buf.bytes >= n) return static_cast<uint8_t*>(buf.ptr);
        if (buf.ptr) buf.free();
        return buf.alloc(n) ? static_cast<uint8_t*>(buf.ptr) : nullptr;
    }
};

// cudaMalloc rounds to 2 MiB pages on GB10; used for the RAM report only.
uint64_t dev_bytes(uint64_t n) { return (n + (2ull << 20) - 1u) & ~((2ull << 20) - 1u); }

uint64_t raw_bytes(const ConvTensor& t) {
    const uint64_t wb = uint64_t(t.N) * t.K;
    return wb + (wb >> 5u);
}

kimi_z2b::Z2bView view_of(const Cand& c) { return kimi_z2b::z2b_view_from_blob(c.blob, c.plan.hdr); }

void collect_cands(const std::vector<LoadedLayer>& layers, uint32_t nl, const std::vector<PackDenseSpan>& spans,
                   std::vector<Cand>& out, Z2bBootState& st) {
    for (uint32_t l = 0u; l < nl; l++) {
        const LoadedLayer& L = layers[l];
        auto add = [&](uint8_t* w, uint8_t* s, uint32_t N, uint32_t K) {
            if (!w || !s) return;
            const ConvTensor t{w, s, N, K};
            if (!kimi_z2b::z2b_shape_ok(N, K) || !slab::is_exact_pack_tensor(spans, t)) {
                st.kept_raw++;
                return;
            }
            Cand c;
            c.layer = l;
            c.t = t;
            out.push_back(std::move(c));
        };
        if (!L.is_mla) {
            add(L.w_qkvg, L.s_qkvg, 8192u, KIMI_HIDDEN);
            if (kCompressKdaFaB) {
                add(L.w_fa, L.s_fa, 128u, KIMI_HIDDEN);
                add(L.w_b, L.s_b, 16u, KIMI_HIDDEN);
            }
        } else if (kCompressMla) {
            add(L.w_qa, L.s_qa, 1536u, KIMI_HIDDEN);
            add(L.w_kva, L.s_kva, 576u, KIMI_HIDDEN);
            add(L.w_g, L.s_g, 2048u, KIMI_HIDDEN);
            add(L.w_idx_wk, L.s_idx_wk, 128u, KIMI_HIDDEN);
        }
        add(L.w_o, L.s_o, KIMI_HIDDEN, 2048u);
        if (L.is_dense_ffn) {
            add(L.w_dense_gate, L.s_dense_gate, kDenseFfnRows, KIMI_HIDDEN);
            add(L.w_dense_up, L.s_dense_up, kDenseFfnRows, KIMI_HIDDEN);
        } else if (L.up_count < KIMI_HIDDEN) {
            // TP6 MoE up_proj shard only [1216 | 1184, 3584] (the measured shape). down_proj [608 | 576, 7168] stays
            // MXFP8: its Z2B GEMV is slower cold and on wide verification rows, faster only behind the L2 prefetch.
            add(L.w_up_proj, L.s_up_proj, L.up_count, KIMI_ROUTED_HIDDEN);
        }
    }
}

// Encodes every measured candidate of [c0, c1) into its staging slot and validates the blobs on the host.
bool encode_cands(std::vector<Cand>& cands, size_t c0, size_t c1, unsigned nt) {
    struct Item { uint32_t c; uint32_t g0; uint32_t g1; };  // g0 == g1 == ~0: metadata item
    std::vector<Item> items;
    for (size_t i = c0; i < c1; i++) {
        if (!cands[i].measured) continue;
        items.push_back({uint32_t(i), ~0u, ~0u});
        const uint32_t ng = cands[i].plan.layout.ngroups;
        for (uint32_t g = 0u; g < ng; g += kChunkGroups) items.push_back({uint32_t(i), g, std::min(ng, g + kChunkGroups)});
    }
    const bool enc_ok = run_pool(items.size(), nt, [&](size_t k) {
        const Item& it = items[k];
        Cand& c = cands[it.c];
        if (it.g0 == ~0u) kimi_z2b::z2b_encode_meta(c.plan, c.t.s, c.host);
        else              kimi_z2b::z2b_encode_groups(c.plan, c.t.w, c.host, it.g0, it.g1);
    });
    if (!enc_ok) return false;
    return run_pool(c1 - c0, nt, [&](size_t k) {
        Cand& c = cands[c0 + k];
        if (c.measured && !kimi_z2b::z2b_validate_blob(c.host, c.plan.layout.total)) {
            std::fprintf(stderr, "[z2b] L-pos %u: encoded blob (N=%u K=%u) failed validation; keeping MXFP8\n",
                         c.layer, c.t.N, c.t.K);
            c.measured = false;
        }
    });
}

// Copies the staged blobs [host, host + bytes) to the device arena, then decodes every measured candidate of
// [c0, c1) on the GPU and compares it with its MXFP8 source; sets c.verified.
bool verify_cands(std::vector<Cand>& cands, size_t c0, size_t c1, const uint8_t* host, uint8_t* dev, size_t bytes,
                  uint8_t* scratch, uint32_t* d_flags, cudaStream_t stream) {
    const size_t n = c1 - c0;
    bool ok = cudaMemcpyAsync(dev, host, bytes, cudaMemcpyDefault, stream) == cudaSuccess &&
              cudaMemsetAsync(d_flags, 0, n * sizeof(uint32_t), stream) == cudaSuccess;
    for (size_t i = 0; i < n && ok; i++) {
        const Cand& c = cands[c0 + i];
        if (!c.measured) continue;
        ok = launch_z2b_verify_l1(view_of(c), c.t.w, c.t.s, scratch, kScratchBytes, d_flags + i, stream);
    }
    const cudaError_t sync_err = cudaStreamSynchronize(stream);  // always: queued copies / kernels use the buffers
    if (!ok || sync_err != cudaSuccess) {
        std::fprintf(stderr, "[z2b] GPU verification failed to run (%s)\n",
                     cudaGetErrorString(sync_err != cudaSuccess ? sync_err : cudaGetLastError()));
        return false;
    }
    std::vector<uint32_t> flags(n, 1u);
    if (cudaMemcpy(flags.data(), d_flags, n * sizeof(uint32_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
        std::fprintf(stderr, "[z2b] GPU verification failed to read flags (%s)\n", cudaGetErrorString(cudaGetLastError()));
        return false;
    }
    for (size_t i = 0; i < n; i++) {
        Cand& c = cands[c0 + i];
        c.verified = c.measured && flags[i] == 0u;
        if (c.measured && !c.verified) {
            std::fprintf(stderr, "[z2b] L-pos %u: GPU decode of tensor N=%u K=%u differs from MXFP8; keeping MXFP8\n",
                         c.layer, c.t.N, c.t.K);
        }
    }
    return true;
}

// Every span layer `l` references or is labeled with stays live for good (its MXFP8 weights are kept).
void pin_layer(const LoadedLayer& L, const std::vector<PackDenseSpan>& spans, std::vector<uint8_t>& pinned) {
    for (size_t i = 0; i < spans.size(); i++) {
        if (spans[i].layer == L.layer_idx) pinned[i] = 1u;
    }
    slab::for_each_layer_ptr(L, [&](auto& f) {
        const long si = slab::span_index(spans, slab::addr_of(f));
        if (si >= 0) pinned[size_t(si)] = 1u;
    });
}

struct GroupCtx {
    std::vector<LoadedLayer>*         layers;
    const std::vector<PackDenseSpan>* spans;
    std::vector<Cand>*                cands;
    Staging*                          staging;
    uint8_t*                          scratch;
    uint32_t*                         d_flags;
    unsigned                          nt;
    cudaStream_t                      stream;
    bool*                             unsafe;  // set while an exception would leave half-registered blobs
};

// Keys of layer l that stay registry keys: its measured (planning) or verified (commit) candidates.
void layer_keys(const GroupCtx& g, uint32_t l, size_t c0, size_t c1, bool verified_only, std::vector<ConvTensor>& conv) {
    conv.clear();
    for (size_t i = c0; i < c1; i++) {
        const Cand& c = (*g.cands)[i];
        if (c.layer == l && (verified_only ? c.verified : c.measured)) conv.push_back(c.t);
    }
}

// Every other SEC_DENSE tensor layer l references, placed at relocation offsets from `cursor`.
bool layer_relocs(const GroupCtx& g, uint32_t l, const std::vector<ConvTensor>& conv, std::vector<Reloc>& rel,
                  uint64_t& cursor) {
    std::vector<long> rel_idx;
    if (!slab::plan_relocations((*g.layers)[l], *g.spans, conv.data(), uint32_t(conv.size()), rel_idx, kTag)) {
        return false;
    }
    rel.clear();
    for (long si : rel_idx) {
        rel.push_back({(*g.spans)[si].ptr, (*g.spans)[si].bytes, cursor});
        cursor += align256((*g.spans)[si].bytes);
    }
    return true;
}

// One group. Returns 1 when committed, 0 when the group keeps its MXFP8 weights (nothing visible
// changed), -1 when boot must abort (registry insertion or pointer check failed after the commit started).
int run_group(const GroupCtx& g, uint32_t l0, uint32_t l1, size_t c0, size_t c1, uint64_t carveout_budget,
              Z2bBootState& st, bool* out_carveout_fell_back) {
    auto& cands = *g.cands;
    uint64_t blob_end = 0ull;
    for (size_t i = c0; i < c1; i++) {
        if (!cands[i].measured) continue;
        cands[i].off = blob_end;
        blob_end += align256(cands[i].plan.layout.total);
    }
    // Relocation plan assuming every candidate verifies; any layer whose live tensors cannot be planned keeps MXFP8.
    uint64_t reserve = 0ull;
    std::vector<Reloc> rel;
    std::vector<ConvTensor> conv;
    for (uint32_t l = l0; l < l1; l++) {
        layer_keys(g, l, c0, c1, false, conv);
        if (!layer_relocs(g, l, conv, rel, reserve)) return 0;
    }
    if (blob_end + reserve == 0ull) return 1;
    st.arenas.reserve(st.arenas.size() + 1u);  // the hand-offs below cannot throw once the arenas exist
    st.dev_arenas.reserve(st.dev_arenas.size() + 1u);
    DevArena dev;
    const bool try_carveout = (blob_end > 0ull) && (gb10_carveout_align(blob_end) <= carveout_budget);
    uint8_t* host = blob_end ? g.staging->get(blob_end) : nullptr;
    if (blob_end && (!host || !dev.alloc(blob_end, try_carveout))) {
        std::fprintf(stderr, "[z2b] L%02u..L%02u: staging / arena alloc of %llu B failed; keeping MXFP8\n",
                     (*g.layers)[l0].layer_idx, (*g.layers)[l1 - 1u].layer_idx, (unsigned long long)blob_end);
        return 0;
    }
    if (try_carveout && !dev.is_carveout() && out_carveout_fell_back) *out_carveout_fell_back = true;
    for (size_t i = c0; i < c1; i++) {
        cands[i].host = cands[i].measured ? host + cands[i].off : nullptr;
        cands[i].blob = cands[i].measured ? dev.p() + cands[i].off : nullptr;
    }
    auto t0 = Clock::now();
    if (!encode_cands(cands, c0, c1, g.nt)) return 0;
    st.encode_sec += since(t0);
    t0 = Clock::now();
    if (blob_end && !verify_cands(cands, c0, c1, host, dev.p(), blob_end, g.scratch, g.d_flags, g.stream)) return 0;
    st.verify_sec += since(t0);

    // Exact relocation plan for the verified set (a candidate that failed is now a live MXFP8 tensor).
    std::vector<std::vector<Reloc>> rels(l1 - l0);
    uint64_t need = 0ull;
    for (uint32_t l = l0; l < l1; l++) {
        layer_keys(g, l, c0, c1, true, conv);
        if (!layer_relocs(g, l, conv, rels[l - l0], need)) return 0;
    }
    ArenaGuard rel_arena;
    if (need > 0u && !rel_arena.buf.alloc(need)) return 0;
    uint8_t* rbase = static_cast<uint8_t*>(rel_arena.buf.ptr);
    bool ok = true;
    uint64_t moved = 0ull;
    for (const auto& lr : rels) {
        for (size_t i = 0; i < lr.size() && ok; i++) {
            ok = cudaMemcpyAsync(rbase + lr[i].dst_off, reinterpret_cast<const void*>(lr[i].src), lr[i].bytes,
                                 cudaMemcpyDefault, g.stream) == cudaSuccess;
            moved += lr[i].bytes;
        }
    }
    const cudaError_t sync_err = cudaStreamSynchronize(g.stream);  // always: queued copies write the arena
    if (!ok || sync_err != cudaSuccess) {
        std::fprintf(stderr, "[z2b] relocation copies failed (%s); keeping MXFP8\n", cudaGetErrorString(sync_err));
        return 0;
    }
    // Commit: register, then rewrite pointers. From here on a failure (or an exception) aborts boot.
    *g.unsafe = true;
    for (size_t i = c0; i < c1; i++) {
        const Cand& c = cands[i];
        if (c.verified && !z2b_register(&st, c.t.w, c.t.s, view_of(c))) {
            std::fprintf(stderr, "[z2b] registering tensor N=%u K=%u failed\n", c.t.N, c.t.K);
            return -1;
        }
    }
    const auto& spans = *g.spans;
    for (uint32_t l = l0; l < l1; l++) {
        LoadedLayer& L = (*g.layers)[l];
        slab::apply_relocations(L, rels[l - l0], rbase);
        layer_keys(g, l, c0, c1, true, conv);
        if (!slab::verify_no_stale(L, spans.front().ptr, spans.back().ptr + spans.back().bytes, conv.data(),
                                   uint32_t(conv.size()), kTag)) {
            return -1;
        }
    }
    for (size_t i = c0; i < c1; i++) {
        const Cand& c = cands[i];
        if (c.verified) {
            st.tensors++;
            st.raw_bytes += raw_bytes(c.t);
            st.z2b_bytes += c.plan.layout.total;
        } else {
            st.kept_raw++;
        }
    }
    st.relocated_bytes += moved;
    const uint64_t dev_phys = dev.is_carveout() ? dev.carveout_bytes() : dev_bytes(dev.bytes());
    st.carveout_bytes += dev.carveout_bytes();
    st.arena_bytes += rel_arena.buf.alloc_bytes + dev_phys;
    if (rel_arena.buf.ptr) st.arenas.push_back(rel_arena.release());
    if (dev.p()) st.dev_arenas.push_back(dev.release());
    *g.unsafe = false;  // the state owns every registered blob again
    return 1;
}

void report(const char* what, uint32_t rank, const Z2bBootState& st) {
    const double linux_arenas = double(st.arena_bytes - st.carveout_bytes);
    std::fprintf(stderr,
                 "[z2b r%u] %s: %u tensors lossless Z2B-MXFP8 (%u kept MXFP8), MXFP8 %.1f MiB -> Z2B %.1f MiB, "
                 "%.1f MiB relocated, arenas %.1f MiB (carveout %.1f MiB), %.1f MiB released, scratch %.0f MiB, "
                 "net %+.1f MiB; measure %.2f s, encode %.2f s, verify %.2f s, total %.2f s\n",
                 rank, what, st.tensors, st.kept_raw, double(st.raw_bytes) / 1048576.0, double(st.z2b_bytes) / 1048576.0,
                 double(st.relocated_bytes) / 1048576.0, double(st.arena_bytes) / 1048576.0,
                 double(st.carveout_bytes) / 1048576.0, double(st.released_bytes) / 1048576.0,
                 double(st.scratch_bytes) / 1048576.0,
                 (double(st.released_bytes) - linux_arenas - double(st.scratch_bytes)) / 1048576.0,
                 st.measure_sec, st.encode_sec, st.verify_sec, st.total_sec);
}

// An exception (bad_alloc, thread creation) outside a commit / slab-release window leaves only fully committed
// tensors behind, so boot continues and everything not yet committed stays MXFP8. Inside such a window the
// registry or the pack mappings may be half-updated, so boot must abort.
bool on_boot_exception(const char* where, const char* what, uint32_t rank, bool unsafe) {
    std::fprintf(stderr, "[z2b r%u] %s: exception (%s)%s\n", rank, where, what,
                 unsafe ? " during commit; aborting" : "; keeping MXFP8 for every tensor not yet committed");
    return !unsafe;
}

struct DevFlags {
    uint32_t* d = nullptr;
    DevFlags() = default;
    DevFlags(const DevFlags&) = delete;
    DevFlags& operator=(const DevFlags&) = delete;
    ~DevFlags() { if (d) cudaFree(d); }
};

bool compress_layers(std::vector<LoadedLayer>& layers, uint32_t num_layers, PackV6OwnedHandle* pack, uint32_t rank,
                     Z2bBootState& st, cudaStream_t stream, bool& unsafe) {
    const auto t_all = Clock::now();
    std::vector<PackDenseSpan> spans;
    if (!pack || !pack_v6_dense_spans(pack, spans) || spans.empty()) return true;  // nothing to release: keep MXFP8
    const uint32_t nl = std::min<uint32_t>(num_layers, uint32_t(layers.size()));
    std::vector<uint32_t> last_use;
    if (!slab::validate_spans(spans, kTag, rank) || !slab::plan_retirement(layers, nl, spans, last_use, kTag)) {
        return true;
    }
    if (!z2b_claim(&st)) return true;
    uint8_t* scratch = z2b_scratch(&st, stream, kScratchBytes);
    DevFlags flags;
    if (!scratch || cudaMalloc(&flags.d, kMaxGroupCands * sizeof(uint32_t)) != cudaSuccess) {
        flags.d = nullptr;
        std::fprintf(stderr, "[z2b r%u] decode scratch / flag allocation failed; keeping MXFP8\n", rank);
        cudaGetLastError();
        return true;
    }
    if (st.scratch_bytes == 0ull) st.scratch_bytes = kScratchBytes;

    std::vector<Cand> cands;
    collect_cands(layers, nl, spans, cands, st);
    const unsigned nt = pool_threads();
    auto t0 = Clock::now();
    std::vector<size_t> order(cands.size());
    for (size_t i = 0; i < order.size(); i++) order[i] = i;
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return raw_bytes(cands[a].t) > raw_bytes(cands[b].t); });
    run_pool(order.size(), nt, [&](size_t k) {
        Cand& c = cands[order[k]];
        c.measured = kimi_z2b::z2b_measure(c.t.w, c.t.s, c.t.N, c.t.K, 1u, c.plan) &&
                     c.plan.layout.total < raw_bytes(c.t);
    });
    st.measure_sec += since(t0);
    for (Cand& c : cands) {
        if (c.measured) continue;
        std::fprintf(stderr, "[z2b r%u] L%02u tensor %ux%u kept MXFP8 (Z2B %llu B >= MXFP8 %llu B)\n", rank,
                     layers[c.layer].layer_idx, c.t.N, c.t.K, (unsigned long long)c.plan.layout.total,
                     (unsigned long long)raw_bytes(c.t));
        c.plan = Z2bEncodePlan{};
    }

    std::vector<uint8_t> live(spans.size(), 1u), pinned(spans.size(), 0u);
    Staging staging;
    const GroupCtx g{&layers, &spans, &cands, &staging, scratch, flags.d, nt, stream, &unsafe};
    size_t c0 = 0u;
    bool dense_carveout_active = true;
    for (uint32_t l0 = 0u; l0 < nl;) {
        const uint64_t rem_total  = dense_carveout_active ? gb10_carveout_remaining_bytes() : 0ull;
        const uint64_t rem_layers =
            (rem_total > kLmHeadCarveoutReserve) ? (rem_total - kLmHeadCarveoutReserve) : 0ull;
        uint64_t first_layer_bytes = 0ull;
        for (size_t e = c0; e < cands.size() && cands[e].layer == l0; e++) {
            if (cands[e].measured) first_layer_bytes += align256(cands[e].plan.layout.total);
        }
        const bool pack_carveout =
            (first_layer_bytes > 0ull) && (gb10_carveout_align(first_layer_bytes) <= rem_layers);
        const uint64_t carveout_budget = pack_carveout ? rem_layers : 0ull;
        const uint64_t group_cap = pack_carveout ? std::min<uint64_t>(kGroupBlobBytes, rem_layers) : kGroupBlobBytes;

        uint32_t l1 = l0;
        size_t c1 = c0;
        uint64_t bytes = 0ull;
        while (l1 < nl) {
            size_t e = c1;
            uint64_t layer_bytes = 0ull;
            while (e < cands.size() && cands[e].layer == l1) {
                if (cands[e].measured) layer_bytes += align256(cands[e].plan.layout.total);
                e++;
            }
            if (l1 > l0 && e - c0 > kMaxGroupCands) break;
            if (pack_carveout && l1 > l0 && gb10_carveout_align(bytes + layer_bytes) > group_cap) break;
            if (!pack_carveout && l1 > l0 && bytes >= kGroupBlobBytes) break;
            bytes += layer_bytes;
            c1 = e;
            l1++;
            if (!pack_carveout && bytes >= kGroupBlobBytes) break;
        }
        bool fell_back = false;
        const int r = run_group(g, l0, l1, c0, c1, carveout_budget, st, &fell_back);
        if (fell_back) dense_carveout_active = false;
        if (r < 0) return false;
        if (r == 0) {
            for (size_t i = c0; i < c1; i++) st.kept_raw++;
            for (uint32_t l = l0; l < l1; l++) pin_layer(layers[l], spans, pinned);
        }
        for (size_t i = 0; i < spans.size(); i++) {
            if (last_use[i] < l1 && !pinned[i]) live[i] = 0u;
        }
        uint64_t released = 0ull;
        unsafe = true;
        const bool ok = pack_v6_release_dense_slabs(pack, spans, live, &released);
        unsafe = false;
        st.released_bytes += released;
        if (!ok) {
            std::fprintf(stderr, "[z2b r%u] releasing SEC_DENSE slabs after L%02u failed\n", rank, layers[l1 - 1u].layer_idx);
            return false;
        }
        for (size_t i = c0; i < c1; i++) cands[i].plan = Z2bEncodePlan{};  // drop the offset tables early
        l0 = l1;
        c0 = c1;
    }
    st.total_sec += since(t_all);
    report("dense decode weights", rank, st);
    return true;
}

bool compress_lm_head(PackV6OwnedHandle* pack, const uint8_t* w_lm, const uint8_t* s_lm, uint32_t rows,
                      __nv_bfloat16** const* reloc, uint32_t n_reloc, uint32_t rank, Z2bBootState& st,
                      cudaStream_t stream, bool& unsafe) {
    const auto t_all = Clock::now();
    std::vector<PackDenseSpan> spans;
    if (!pack || !w_lm || !s_lm || !pack_v6_vocab_spans(pack, spans) || spans.empty() ||
        !slab::validate_spans(spans, kTag, rank)) {
        return true;
    }
    Cand c;
    c.t = ConvTensor{const_cast<uint8_t*>(w_lm), const_cast<uint8_t*>(s_lm), rows, KIMI_HIDDEN};
    if (!kimi_z2b::z2b_shape_ok(rows, KIMI_HIDDEN) || !slab::is_exact_pack_tensor(spans, c.t)) {
        st.kept_raw++;
        return true;
    }
    // Every other SEC_VOCAB tensor must be one of the relocatable engine pointers, or nothing can be released.
    std::vector<Reloc> rel;
    std::vector<uint32_t> rel_of(n_reloc, ~0u);
    uint64_t cursor = 0ull;
    for (const PackDenseSpan& sp : spans) {
        if (sp.ptr == uintptr_t(w_lm) || sp.ptr == uintptr_t(s_lm)) continue;
        bool owned = false;
        for (uint32_t i = 0u; i < n_reloc; i++) {
            const uintptr_t p = reinterpret_cast<uintptr_t>(*reloc[i]);
            if (p >= sp.ptr && p < sp.ptr + sp.bytes) {
                if (!owned) rel.push_back({sp.ptr, sp.bytes, 0ull});
                owned = true;
                rel_of[i] = uint32_t(rel.size() - 1u);
            }
        }
        if (!owned) {
            std::fprintf(stderr, "[z2b r%u] SEC_VOCAB holds a tensor at %p the engine cannot relocate; "
                         "keeping lm_head MXFP8\n", rank, reinterpret_cast<void*>(sp.ptr));
            st.kept_raw++;
            return true;
        }
    }
    if (!z2b_claim(&st)) return true;
    uint8_t* scratch = z2b_scratch(&st, stream, kScratchBytes);
    DevFlags flags;
    if (!scratch || cudaMalloc(&flags.d, sizeof(uint32_t)) != cudaSuccess) {
        flags.d = nullptr;
        cudaGetLastError();
        st.kept_raw++;
        return true;
    }
    if (st.scratch_bytes == 0ull) st.scratch_bytes = kScratchBytes;
    const unsigned nt = pool_threads();
    auto t0 = Clock::now();
    c.measured = kimi_z2b::z2b_measure(c.t.w, c.t.s, c.t.N, c.t.K, nt, c.plan) && c.plan.layout.total < raw_bytes(c.t);
    st.measure_sec += since(t0);
    if (!c.measured) {
        st.kept_raw++;
        return true;
    }
    for (Reloc& r : rel) {
        r.dst_off = cursor;
        cursor += align256(r.bytes);
    }
    const uint64_t blob_bytes = align256(c.plan.layout.total);
    st.arenas.reserve(st.arenas.size() + 1u);
    st.dev_arenas.reserve(st.dev_arenas.size() + 1u);
    Staging staging;
    DevArena dev;
    ArenaGuard rel_arena;
    uint8_t* host = staging.get(blob_bytes);
    if (!host || !dev.alloc(blob_bytes, /*try_carveout=*/true) || (cursor > 0u && !rel_arena.buf.alloc(cursor))) {
        st.kept_raw++;
        return true;
    }
    c.host = host;
    c.blob = dev.p();
    std::vector<Cand> one(1);
    one[0] = std::move(c);
    t0 = Clock::now();
    if (!encode_cands(one, 0u, 1u, nt)) {
        st.kept_raw++;
        return true;
    }
    st.encode_sec += since(t0);
    t0 = Clock::now();
    if (!verify_cands(one, 0u, 1u, host, dev.p(), blob_bytes, scratch, flags.d, stream)) {
        return false;  // fatal CUDA launch/sync/copy error: fail the cluster readiness vote
    }
    if (!one[0].verified) {
        st.kept_raw++;
        return true;
    }
    st.verify_sec += since(t0);
    auto* rbase = static_cast<uint8_t*>(rel_arena.buf.ptr);
    bool ok = true;
    for (const Reloc& r : rel) {
        ok = ok && cudaMemcpyAsync(rbase + r.dst_off, reinterpret_cast<const void*>(r.src), r.bytes, cudaMemcpyDefault,
                                   stream) == cudaSuccess;
    }
    if (cudaStreamSynchronize(stream) != cudaSuccess || !ok) {
        return false;  // fatal CUDA sync/copy error: fail the cluster readiness vote
    }
    const std::vector<uint8_t> dead(spans.size(), 0u);  // allocated before the commit window opens
    const Cand& lm = one[0];
    // z2b_register changes nothing when it fails (or throws), and no pointer was rewritten yet: keep MXFP8.
    if (!z2b_register(&st, lm.t.w, lm.t.s, view_of(lm))) {
        std::fprintf(stderr, "[z2b r%u] registering lm_head failed; keeping MXFP8\n", rank);
        st.kept_raw++;
        return true;
    }
    unsafe = true;  // the registry now points at `dev`; from here on a failure aborts boot
    for (uint32_t i = 0u; i < n_reloc; i++) {
        if (rel_of[i] == ~0u) continue;
        const Reloc& r = rel[rel_of[i]];
        *reloc[i] = reinterpret_cast<__nv_bfloat16*>(rbase + r.dst_off + (reinterpret_cast<uintptr_t>(*reloc[i]) - r.src));
    }
    st.tensors++;
    st.raw_bytes += raw_bytes(lm.t);
    st.z2b_bytes += lm.plan.layout.total;
    const uint64_t dev_phys = dev.is_carveout() ? dev.carveout_bytes() : dev_bytes(dev.bytes());
    st.carveout_bytes += dev.carveout_bytes();
    st.arena_bytes += rel_arena.buf.alloc_bytes + dev_phys;
    for (const Reloc& r : rel) st.relocated_bytes += r.bytes;
    if (rel_arena.buf.ptr) st.arenas.push_back(rel_arena.release());
    st.dev_arenas.push_back(dev.release());
    uint64_t released = 0ull;
    const bool rel_ok = pack_v6_release_vocab_slabs(pack, spans, dead, &released);
    st.released_bytes += released;
    st.total_sec += since(t_all);
    if (!rel_ok) {
        std::fprintf(stderr, "[z2b r%u] releasing SEC_VOCAB slabs failed\n", rank);
        return false;
    }
    report("dense + lm_head decode weights", rank, st);
    return true;
}

}  // namespace

bool z2b_compress_layers(std::vector<LoadedLayer>& layers, uint32_t num_layers, PackV6OwnedHandle* pack,
                         uint32_t rank, Z2bBootState& st, cudaStream_t stream) {
    bool unsafe = false;
    try {
        return compress_layers(layers, num_layers, pack, rank, st, stream, unsafe);
    } catch (const std::exception& e) {
        return on_boot_exception("dense decode weights", e.what(), rank, unsafe);
    } catch (...) {
        return on_boot_exception("dense decode weights", "unknown", rank, unsafe);
    }
}

bool z2b_compress_lm_head(PackV6OwnedHandle* pack, const uint8_t* w_lm, const uint8_t* s_lm, uint32_t rows,
                          __nv_bfloat16** const* reloc, uint32_t n_reloc, uint32_t rank, Z2bBootState& st,
                          cudaStream_t stream) {
    bool unsafe = false;
    try {
        return compress_lm_head(pack, w_lm, s_lm, rows, reloc, n_reloc, rank, st, stream, unsafe);
    } catch (const std::exception& e) {
        return on_boot_exception("lm_head", e.what(), rank, unsafe);
    } catch (...) {
        return on_boot_exception("lm_head", "unknown", rank, unsafe);
    }
}

void z2b_release(Z2bBootState& state) {
    z2b_unregister_all(&state);
    if (!state.dev_arenas.empty()) cudaDeviceSynchronize();  // queued decode GEMVs may still read the blobs
    std::vector<Gb10CarveoutBuf> retained;
    for (auto& a : state.dev_arenas) {
        if (!gb10_carveout_free(a)) {
            std::fprintf(stderr, "[z2b] WARNING: failed to release device arena (%llu B, carveout=%d)\n",
                         (unsigned long long)a.alloc_bytes, int(a.is_carveout));
            retained.push_back(a);
        }
    }
    state.dev_arenas = std::move(retained);
    for (auto& a : state.arenas) a.free();
    state.arenas.clear();
}

}  // namespace kimi
