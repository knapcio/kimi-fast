unsafe extern "C" {
    fn kimi_png_read(
        data: *const u8,
        len: usize,
        w: u32,
        h: u32,
        gray16: i32,
        dst: *mut u8,
        bytes: usize,
        gray_key: *mut i32,
    ) -> i32;
}

/// The C reader rechecks both IHDR dimensions and the output stride before writing.
pub fn read(
    data: &[u8],
    w: u32,
    h: u32,
    gray16: bool,
    dst: &mut [u8],
) -> Result<Option<u8>, &'static str> {
    if w == 0 || h == 0 {
        return Err("invalid PNG dimensions");
    }
    let mut gray_key = -1;
    let ok = unsafe {
        kimi_png_read(
            data.as_ptr(),
            data.len(),
            w,
            h,
            i32::from(gray16),
            dst.as_mut_ptr(),
            dst.len(),
            &mut gray_key,
        )
    };
    if ok == 0 {
        return Err("invalid PNG");
    }
    Ok(u8::try_from(gray_key).ok())
}
