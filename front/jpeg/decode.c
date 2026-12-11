#include <stdlib.h>

// Covers all component planes, progressive coefficients and scanline buffers.
// JPEG-only stb never reallocates. Each validation/decode starts a fresh budget.
static _Thread_local size_t remaining;
static void *bounded_malloc(size_t size) {
    if (size > remaining) return NULL;
    remaining -= size;
    return malloc(size);
}

#define STBI_MALLOC bounded_malloc
#define STBI_FREE free
#define STBI_REALLOC(p, n) NULL
#define STBI_ONLY_JPEG
#define STBI_NO_SIMD
#define STBI_NO_STDIO
#define STBI_NO_HDR
#define STBI_NO_LINEAR
#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#include "vendor/stb_image.h"

int kimi_jpeg_dimensions(const unsigned char *data, int len, int *w, int *h) {
    remaining = sizeof(stbi__jpeg);
    return stbi_info_from_memory(data, len, w, h, NULL);
}

int kimi_jpeg_read(const unsigned char *data, int len, unsigned char *dst, int w, int h,
                   size_t budget) {
    int width = 0, height = 0;
    stbi__context input;
    stbi__jpeg jpeg = {0};
    remaining = budget;
    stbi__start_mem(&input, data, len);
    jpeg.s = &input;
    stbi__setup_jpeg(&jpeg);
    return load_jpeg_image(&jpeg, &width, &height, NULL, 4, dst, (size_t)w * h * 4)
        && width == w && height == h;
}
