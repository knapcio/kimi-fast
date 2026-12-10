#include "short_routed.cuh"
#include <cassert>
#include <cstdio>

using kimi::short_decode_shape;

static_assert(short_decode_shape(1, false, 1, 2032));
static_assert(short_decode_shape(1, false, 12, 2036));
static_assert(!short_decode_shape(1, false, 12, 2037));
static_assert(!short_decode_shape(1, false, 1, UINT32_MAX));
static_assert(!short_decode_shape(1, true, 4, 0));
static_assert(!short_decode_shape(2, false, 6, 0));
static_assert(!short_decode_shape(1, false, 13, 0));
static_assert(!short_decode_shape(1, false, 0, 0));

int main() {
    unsigned long long steps = 0;
    for (unsigned verify = 1; verify <= 129; ++verify) {
        assert(!kimi::short_check_due(false, false, steps));
        assert(kimi::short_check_due(false, true, steps) == (verify == 1 || verify % 64 == 0));
        assert(kimi::short_check_due(true, false, steps));
        assert(steps == verify);
    }
    std::puts("short routed selection and report cadence passed");
}
