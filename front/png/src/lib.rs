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

/// Validate the PNG header through the first IDAT, without allocating a raster.
pub fn dimensions(data: &[u8], max_side: u32) -> Result<(usize, usize), &'static str> {
    if data.len() < 33 || &data[..8] != b"\x89PNG\r\n\x1a\n" || &data[12..16] != b"IHDR" {
        return Err("invalid PNG header");
    }
    let w = u32::from_be_bytes(data[16..20].try_into().unwrap());
    let h = u32::from_be_bytes(data[20..24].try_into().unwrap());
    if w == 0 || h == 0 || w.max(h) > max_side {
        return Err("invalid PNG source dimensions");
    }
    let gray16 = data[25] == 0 && data[24] == 16;
    let ok = unsafe {
        kimi_png_read(
            data.as_ptr(),
            data.len(),
            w,
            h,
            i32::from(gray16),
            std::ptr::null_mut(),
            0,
            std::ptr::null_mut(),
        )
    };
    if ok == 0 {
        return Err("invalid PNG header");
    }
    Ok((w as usize, h as usize))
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
