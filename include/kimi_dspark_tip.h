#pragma once

// Keep the C=1 drafter's sliding KV window with a released conversation's RAM radix tip.
#ifndef KIMI_DSPARK_CTX_WITH_TIP
#define KIMI_DSPARK_CTX_WITH_TIP 0
#endif
#if KIMI_DSPARK_CTX_WITH_TIP != 0 && KIMI_DSPARK_CTX_WITH_TIP != 1
#error "KIMI_DSPARK_CTX_WITH_TIP must be 0 or 1"
#endif
