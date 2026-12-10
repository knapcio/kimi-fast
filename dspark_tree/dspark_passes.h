// dspark_passes.h — Compile-time C=1 draft pass count and pass-2 root band (speed A/B builds).
//
// `-DKIMI_SPEC_PASSES=2` turns on the 2-fork Causal Beam-Tree pass. Pass 1 then replays the cached single-pass
// graph (its tree is the result whenever pass 2 does not run) and pass 2 re-runs the backbone over the best two
// root forks when both carry calibrated probability >= 0.05.
// `-DKIMI_SPEC_PASS2_BAND_LO=<permille> -DKIMI_SPEC_PASS2_BAND_HI=<permille>` (default 0 / 1000: every step) run
// pass 2 only when the calibrated root top-1 probability lies in [LO, HI] / 1000. That probability comes from the
// merged root shortlist, which every rank holds, so all ranks take the same decision and build the same tree.
// Both change draft trees, so they enter StartupDigest spec_beam_passes (startup_digest_spec_passes: the pass count and
// both band endpoints, distinct for every legal combination), and builds that differ refuse to boot together. They do
// not change the KV cache, so the NVMe fingerprint takes the one-pass value.
//
// Measured on six ranks (30-prompt quick set, T=0, same boot order off / always / band 300-820 / off): 31.94 /
// 29.97 / 30.42 / 32.09 tok/s. The second pass adds about 3.2 ms of draft time per step in which it runs and does not
// raise the committed tokens per step in any root-probability bucket, so the default stays one pass; the variant is
// kept for experiments only.
#pragma once

#ifndef KIMI_SPEC_PASSES
#define KIMI_SPEC_PASSES 1u
#endif
#ifndef KIMI_SPEC_PASS2_BAND_LO
#define KIMI_SPEC_PASS2_BAND_LO 0
#endif
#ifndef KIMI_SPEC_PASS2_BAND_HI
#define KIMI_SPEC_PASS2_BAND_HI 1000
#endif

#if KIMI_SPEC_PASSES != 1 && KIMI_SPEC_PASSES != 2
#error "KIMI_SPEC_PASSES must be 1 or 2"
#endif
#if KIMI_SPEC_PASS2_BAND_LO < 0 || KIMI_SPEC_PASS2_BAND_LO > KIMI_SPEC_PASS2_BAND_HI || KIMI_SPEC_PASS2_BAND_HI > 1000
#error "KIMI_SPEC_PASS2_BAND_LO / KIMI_SPEC_PASS2_BAND_HI must be integers with 0 <= LO <= HI <= 1000"
#endif

#define KIMI_SPEC_PASS2_BANDED (KIMI_SPEC_PASS2_BAND_LO > 0 || KIMI_SPEC_PASS2_BAND_HI < 1000)
#if KIMI_SPEC_PASS2_BANDED && KIMI_SPEC_PASSES != 2
#error "KIMI_SPEC_PASS2_BAND_LO / KIMI_SPEC_PASS2_BAND_HI need KIMI_SPEC_PASSES=2"
#endif
