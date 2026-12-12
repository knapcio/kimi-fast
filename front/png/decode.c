#include <png.h>
#include <stdint.h>
#include <string.h>

struct source {
    const uint8_t *data;
    size_t left;
};

static void read_bytes(png_structp png, png_bytep dst, size_t count) {
    struct source *src = png_get_io_ptr(png);
    if (count > src->left) png_error(png, "truncated PNG");
    memcpy(dst, src->data, count);
    src->data += count;
    src->left -= count;
}

static void decode_error(png_structp png, png_const_charp msg) {
    (void)msg;
    png_longjmp(png, 1);
}

// Decode IDAT (the default image of an APNG). Preserve unscaled grayscale16
// samples and perform only channel expansion on the 8-bit RGBA path.
int kimi_png_read(const uint8_t *data, size_t len, uint32_t w, uint32_t h,
                  int gray16, uint8_t *dst, size_t bytes, int *gray_key) {
    png_structp png = png_create_read_struct(PNG_LIBPNG_VER_STRING, NULL, decode_error, decode_error);
    if (!png) return 0;
    png_infop info = png_create_info_struct(png);
    if (!info) {
        png_destroy_read_struct(&png, NULL, NULL);
        return 0;
    }
    if (setjmp(png_jmpbuf(png))) {
        png_destroy_read_struct(&png, &info, NULL);
        return 0;
    }
    struct source src = {data, len};
    png_set_read_fn(png, &src, read_bytes);
    png_set_user_limits(png, w, h);
    png_set_chunk_malloc_max(png, 1u << 20);
    png_set_chunk_cache_max(png, 64);
    // Ancillary metadata is unnecessary except for the transparency key.
    png_set_keep_unknown_chunks(png, PNG_HANDLE_CHUNK_NEVER, NULL, -1);
    png_read_info(png, info);
    const int depth = png_get_bit_depth(png, info);
    const int color = png_get_color_type(png, info);
    if (png_get_image_width(png, info) != w || png_get_image_height(png, info) != h ||
        gray16 != (color == PNG_COLOR_TYPE_GRAY && depth == 16)) png_error(png, "IHDR mismatch");
    if (!dst) {
        png_destroy_read_struct(&png, &info, NULL);
        return 1;
    }
    png_color_16p key = NULL;
    int transparent = png_get_tRNS(png, info, NULL, NULL, &key) != 0;
    if (key && color == PNG_COLOR_TYPE_GRAY) *gray_key = key->gray & 255;
    if (!gray16) {
        if (depth == 16) png_set_strip_16(png);
        if (color == PNG_COLOR_TYPE_PALETTE) png_set_palette_to_rgb(png);
        if (color == PNG_COLOR_TYPE_GRAY && depth < 8) png_set_expand_gray_1_2_4_to_8(png);
        if (color == PNG_COLOR_TYPE_GRAY || color == PNG_COLOR_TYPE_GRAY_ALPHA) png_set_gray_to_rgb(png);
        if (transparent && color == PNG_COLOR_TYPE_PALETTE) png_set_tRNS_to_alpha(png);
        else if (!(color & PNG_COLOR_MASK_ALPHA)) png_set_add_alpha(png, 255, PNG_FILLER_AFTER);
    }
    const int passes = png_set_interlace_handling(png);
    png_read_update_info(png, info);
    const size_t stride = png_get_rowbytes(png, info);
    if (stride != (size_t)w * (gray16 ? 2 : 4) || stride > bytes / h) png_error(png, "row size mismatch");
    for (int pass = 0; pass < passes; ++pass)
        for (uint32_t y = 0; y < h; ++y) png_read_row(png, dst + y * stride, NULL);
    png_read_end(png, NULL);
    if (src.left) png_error(png, "data after IEND");
    png_destroy_read_struct(&png, &info, NULL);
    return 1;
}
