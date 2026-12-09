// turbo_boot.h — Opt-in `--turbo` boot conversion of dense decode weights to W4 (MXFP4) / W6 (MXFP6) tiles.
//
// Weight profile (compile time, one `--turbo` flag at run time; build with
// `make EXTRA_CXXFLAGS=-DKIMI_TURBO_PROFILE=<n>`; the default is 2):
//   0 = W4      every converted dense tensor -> W4A8 (E2M1); lm_head stays MXFP8 (v1.2.0 behavior).
//   1 = W6      every converted dense tensor and lm_head -> W6A8 (E2M3).
//   2 = HYBRID  KDA w_qkvg -> W4A8; every other converted tensor and lm_head -> W6A8.
// The active profile is part of the startup digest and the NVMe prefix-cache fingerprint whenever --turbo is on,
// so ranks built with different profiles fail closed at startup. With --turbo off the profile has no effect.
#pragma once

#include <cuda_runtime.h>
#include <stdint.h>
#include <vector>
#include "kimi_loader.h"

namespace kimi {

struct PackV6OwnedHandle;

constexpr uint32_t kTurboProfileW4     = 0u;
constexpr uint32_t kTurboProfileW6     = 1u;
constexpr uint32_t kTurboProfileHybrid = 2u;

// KIMI_TURBO_PROFILE of this build (0, 1 or 2) and its name ("W4", "W6", "HYBRID").
uint32_t turbo_profile();
const char* turbo_profile_name(uint32_t profile);

// Foveated-EDV MoE (compile time, `make EXTRA_CXXFLAGS=-DKIMI_TURBO_EDV_MAX_U=<n>`, default 36, 0 = off, else
// 31..255; only with --turbo): in a C=1 speculative tree verify (2..16 rows) each MoE layer streams at most n unique
// routed experts. Row 0 (the committed root) keeps its full top-16 and stays bit-identical; every draft row keeps its
// largest-gate pick and every other pick whose expert made the cut (ranked by sum_r path_prob[r] * gate),
// renormalized. Lossy for draft rows (the verified distribution of rows >= 1 changes), so the cap is part of the
// startup digest (sched_ready bits 3..10) and the NVMe prefix-cache fingerprint whenever --turbo is on, and a request
// that commits a filtered draft row never publishes to the prefix caches (KimiEngine::edv_tainted).
// See launch_moe_group_dispatch.
constexpr uint32_t kTurboEdvMinU = 16u + 15u;  // row 0's top-16 + one pinned pick per draft row (M <= 16)
uint32_t turbo_edv_max_u();
// Draft-row gate renormalization of the EDV filter (compile time, `-DKIMI_TURBO_EDV_RENORM=0|1`, default 1). With 0
// the kept draft-row gates keep their router values (no rescale to the original row sum); synthetic rank2.kimi
// routing measured a lower draft-row MoE rel_L2 that way at the same cosine. Only a --turbo build with the filter on
// and renormalization off sets its startup digest / NVMe fingerprint bit (sched_ready bit 25), so default and
// renorm-on builds keep the 446f893 digest.
bool turbo_edv_renorm();

struct TurboBootState {
    // One cudaMalloc arena per converted layer (+ lm_head): tiles + scales + relocated tensors. Written only by GPU
    // copies / the boot quantizer and read only by GPU kernels (no CPU access). Against the v1.3.0 HOST_NUMA VMM
    // arenas: more MemAvailable and a faster conversion; GEMV speed within the per-allocation spread
    // (bench/test_turbo_nvfp4 --pack-rank placement check).
    std::vector<void*> dev_arenas;
    uint64_t arena_bytes     = 0ull;     // requested arena bytes (cudaMalloc rounds large blocks to 2 MiB pages)
    uint32_t tensors         = 0u;       // converted weight tensors
    uint32_t w4_tensors      = 0u;       // ... stored as W4 tiles
    uint32_t w6_tensors      = 0u;       // ... stored as W6 tiles
    uint64_t mxfp8_bytes     = 0ull;     // MXFP8 weight + scale bytes that were converted
    uint64_t w4_bytes        = 0ull;     // W4 weight + scale bytes
    uint64_t w6_bytes        = 0ull;     // W6 weight + scale bytes
    uint64_t lm_head_bytes   = 0ull;     // W6 lm_head weight + scale bytes (its MXFP8 copy is kept, see below)
    uint64_t relocated_bytes = 0ull;     // small live tensors moved out of SEC_DENSE
    uint64_t released_bytes  = 0ull;     // SEC_DENSE physical memory returned to the OS
};

// Converts w_qkvg, w_o, w_qa, w_qb, w_kva, w_g, w_idx_wq, the layer-0 dense FFN and the TP6 MoE
// w_down_proj / w_up_proj of every layer to the profile's format (routed experts, shared experts, the small
// KDA/DSA projections and kv_b, which has no MXFP8 runtime consumer, stay MXFP8 / native). Converted tensors keep
// their original pointers as registry keys.
// With pack_v6 (pack != nullptr) every other live SEC_DENSE tensor is relocated into the layer arena and each
// MXFP8 slab is released once the last layer that references any tensor in it has been converted, so peak RAM
// stays at the baseline plus one layer arena and one slab. Released slabs are re-backed by a read-only zero page.
// Without pack_v6 the MXFP8 arenas are kept (no RAM saving). Returns false on any failure (engine init aborts):
// another --turbo engine owning the registry, malformed SEC_DENSE metadata, NaN weights or scales, an allocation,
// launch or VMM re-mapping failure.
bool turbo_convert_layers(std::vector<LoadedLayer>& layers, uint32_t num_layers, PackV6OwnedHandle* pack,
                          uint32_t rank, TurboBootState& state, cudaStream_t stream);

// Profiles 1 and 2: converts the rank's lm_head shard (rows x KIMI_HIDDEN MXFP8 L1, rows % 8 == 0) to W6 and
// registers it, so every lm_head GEMV (decode, batch, wide verify, prefill head) runs on W6A8. The MXFP8 copy is
// kept: it lives in the vocab section next to the embedding/norms (not separable into its own slabs) and the
// DSpark drafter packs its draft head from it. Profile 0: no-op (lm_head stays MXFP8). Call after
// turbo_convert_layers. Returns false on NaN weights/scales or an allocation, launch or registration failure.
bool turbo_convert_lm_head(uint8_t* w, uint8_t* s, uint32_t rows, uint32_t rank, TurboBootState& state,
                           cudaStream_t stream);

// Pre-allocates the W4/W6 -> MXFP8 prefill expansion scratch of each stream (call after the conversions), so
// an allocation failure stops boot rather than the first prefill.
bool turbo_reserve_expansion_scratch(TurboBootState& state, const cudaStream_t* streams, uint32_t count);

// Unregisters this state's tensors (a no-op if it never owned the registry), frees the expansion scratch and the
// W4/W6 arenas. Call before freeing the pack.
void turbo_release(TurboBootState& state);

}  // namespace kimi
