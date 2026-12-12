/* include/kimi_wide_copy_switch.h — defaults of KIMI_WIDE_COPY_ADAPTIVE and KIMI_WIDE_COPY_FIXED_CAP (C and C++).
 *
 * KIMI_WIDE_COPY_ADAPTIVE (default 1 since v1.6.0): per-sequence wide-copy bet size (24/32/40/48/64 or the exact available width) chosen by
 * expected accepted tokens per millisecond against the narrow horizon; host-side and lossless
 * (spec_boost_v7/wide_copy_policy.hpp). KIMI_WIDE_COPY_FIXED_CAP=32 or 64 takes the available width up to that
 * cap instead (A/B builds). Every unit that tests the switch includes this header, so struct layouts (CopyBet), the
 * batch ABI and the startup agreement see one value. */
#ifndef KIMI_WIDE_COPY_SWITCH_H
#define KIMI_WIDE_COPY_SWITCH_H

#ifndef KIMI_WIDE_COPY_ADAPTIVE
#define KIMI_WIDE_COPY_ADAPTIVE 1
#endif
#ifndef KIMI_WIDE_COPY_FIXED_CAP
#define KIMI_WIDE_COPY_FIXED_CAP 0
#endif
#if KIMI_WIDE_COPY_ADAPTIVE != 0 && KIMI_WIDE_COPY_ADAPTIVE != 1
#error "KIMI_WIDE_COPY_ADAPTIVE must be 0 or 1"
#endif
#if KIMI_WIDE_COPY_ADAPTIVE && KIMI_WIDE_COPY_FIXED_CAP != 0 && KIMI_WIDE_COPY_FIXED_CAP != 32 && KIMI_WIDE_COPY_FIXED_CAP != 64
#error "KIMI_WIDE_COPY_FIXED_CAP must be 0, 32 or 64"
#endif

#endif
