use super::{Image, MAX_IMAGE_BYTES, ResizePlan, patchify, resize};
use std::ffi::c_int;

unsafe extern "C" {
    fn kimi_jpeg_dimensions(data: *const u8, len: c_int, w: *mut c_int, h: *mut c_int) -> c_int;
    fn kimi_jpeg_read(
        data: *const u8,
        len: c_int,
        dst: *mut u8,
        w: c_int,
        h: c_int,
        budget: usize,
    ) -> c_int;
}

pub(super) fn dimensions(data: &[u8]) -> Result<(usize, usize), String> {
    if data.len() > MAX_IMAGE_BYTES
        || !data.starts_with(&[0xff, 0xd8])
        || !data.ends_with(&[0xff, 0xd9])
    {
        return Err("invalid or truncated JPEG".into());
    }
    let (mut w, mut h) = (0, 0);
    // Header mode parses the frame without allocating component planes.
    if unsafe { kimi_jpeg_dimensions(data.as_ptr(), data.len() as c_int, &mut w, &mut h) } == 0 {
        return Err("invalid or unsupported JPEG header".into());
    }
    Ok((w as usize, h as usize))
}

pub(super) fn decode(data: &[u8], plan: ResizePlan) -> Result<Image, String> {
    let ResizePlan {
        w,
        h,
        nw,
        nh,
        gh,
        gw,
    } = plan;
    let mut rgba = vec![[0u8; 4]; w * h];
    // MCU padding adds at most 31 pixels per axis. Each of three planes takes
    // one byte per sample plus two for progressive coefficients, a scanline
    // and alignment. The decoded RGBA raster uses the same pixel cap as PNG.
    let scratch = 9 * (w + 31) * (h + 31) + 3 * (w + 3 + 30);
    // Pillow uses the stored orientation. The decoder checks output capacity
    // before writing and verifies the dimensions against the charged plan.
    let ok = unsafe {
        kimi_jpeg_read(
            data.as_ptr(),
            data.len() as c_int,
            rgba.as_mut_ptr().cast(),
            w as c_int,
            h as c_int,
            scratch,
        )
    };
    if ok == 0 {
        return Err("invalid or unsupported JPEG".into());
    }
    let rgba = resize(rgba, w, h, nw, nh, false, false);
    Ok(patchify(&rgba, nw, nh, gh, gw))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decoder_scratch_budget_is_hard_and_resets_after_failure() {
        let data = include_bytes!("../../tests/fixtures/vision/progressive-41x27.jpg");
        let (w, h) = dimensions(data).unwrap();
        let mut dst = vec![0x5a; w * h * 4];
        let mut read = |budget| unsafe {
            kimi_jpeg_read(
                data.as_ptr(),
                data.len() as c_int,
                dst.as_mut_ptr(),
                w as c_int,
                h as c_int,
                budget,
            )
        };
        assert_eq!(read(1024), 0);
        assert_ne!(read(1 << 20), 0);
    }
}
