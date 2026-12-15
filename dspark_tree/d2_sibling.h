#pragma once

#include "kimi_dspark_tree.h"

#include <cstring>

// Report the policy compiled into the translation unit containing the tree kernel.
extern "C" void dspark_tree_d2_build_config(uint32_t bits[4]);


namespace kimi::dspark {
static inline void d2_build_config(uint32_t bits[4]) {
    bits[0] = bits[1] = bits[2] = bits[3] = 0u;
}
}
