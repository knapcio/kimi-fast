// kimi_turbo_tc.h — Defaults of the --turbo tensor-core attention switches. The kernels (include/kimi_mla_tc.cuh,
// ctx_v6/dsa_indexer.cu), their declarations (include/kimi_kernels.cuh, ctx_v6/kimi_ctx_v6.h) and the engine's
// dispatch all read these values, so every translation unit sees the same setting.
#pragma once

// 1 = compile the --turbo tensor-core MLA kernels (default), 0 = compiled out.
#ifndef KIMI_TURBO_MLA_TC
#define KIMI_TURBO_MLA_TC 1
#endif
// 1 = compile the --turbo tensor-core strided DSA scorer (default), 0 = compiled out.
#ifndef KIMI_TURBO_DSA_TC
#define KIMI_TURBO_DSA_TC 1
#endif
