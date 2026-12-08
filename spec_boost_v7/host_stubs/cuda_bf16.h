// Host-only stand-in for <cuda_bf16.h> (see cuda_runtime.h in this directory).
#pragma once
#include <stdint.h>
typedef struct __nv_bfloat16 { uint16_t x; } __nv_bfloat16;
