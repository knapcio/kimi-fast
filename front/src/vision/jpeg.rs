use super::{Image, ResizePlan, patchify, resize};
use crate::ffi::DlHandle;
use std::ffi::{c_int, c_ulong, c_void};
use std::sync::OnceLock;

type Handle = *mut c_void;
type Init = unsafe extern "C" fn() -> Handle;
type Destroy = unsafe extern "C" fn(Handle) -> c_int;
type Header = unsafe extern "C" fn(
    Handle,
    *const u8,
    c_ulong,
    *mut c_int,
    *mut c_int,
    *mut c_int,
    *mut c_int,
) -> c_int;
type Decode = unsafe extern "C" fn(
    Handle,
    *const u8,
    c_ulong,
    *mut u8,
    c_int,
    c_int,
    c_int,
    c_int,
    c_int,
) -> c_int;

struct TurboJpeg {
    _lib: DlHandle,
    init: Init,
    destroy: Destroy,
    header: Header,
    decode: Decode,
}

impl TurboJpeg {
    fn load() -> Option<Self> {
        #[cfg(target_os = "macos")]
        let name = c"libturbojpeg.0.dylib";
        #[cfg(not(target_os = "macos"))]
        let name = c"libturbojpeg.so.0";
        let lib = DlHandle::open_optional(name)?;
        // The v0 soname exports these signatures on both ARM64 platforms.
        unsafe {
            Some(Self {
                init: std::mem::transmute::<*mut c_void, Init>(lib.symbol(c"tjInitDecompress")?),
                destroy: std::mem::transmute::<*mut c_void, Destroy>(lib.symbol(c"tjDestroy")?),
                header: std::mem::transmute::<*mut c_void, Header>(
                    lib.symbol(c"tjDecompressHeader3")?,
                ),
                decode: std::mem::transmute::<*mut c_void, Decode>(lib.symbol(c"tjDecompress2")?),
                _lib: lib,
            })
        }
    }
}

struct Decoder<'a>(&'a TurboJpeg, Handle);
impl Drop for Decoder<'_> {
    fn drop(&mut self) {
        unsafe {
            (self.0.destroy)(self.1);
        }
    }
}

fn decoder() -> Result<Decoder<'static>, String> {
    static LIB: OnceLock<Option<TurboJpeg>> = OnceLock::new();
    let lib = LIB
        .get_or_init(TurboJpeg::load)
        .as_ref()
        .ok_or("JPEG decoder unavailable (libturbojpeg); send PNG")?;
    let handle = unsafe { (lib.init)() };
    if handle.is_null() {
        return Err("cannot initialize JPEG decoder".into());
    }
    Ok(Decoder(lib, handle))
}

pub(super) fn dimensions(data: &[u8]) -> Result<(usize, usize), String> {
    let Decoder(lib, handle) = &decoder()?;
    let (mut width, mut height, mut subsampling, mut color) = (0, 0, 0, 0);
    let size = c_ulong::try_from(data.len()).map_err(|_| "JPEG too large")?;
    // Header and decode operate on the same immutable compressed bytes. A zero pitch uses packed RGBA.
    if unsafe {
        (lib.header)(
            *handle,
            data.as_ptr(),
            size,
            &mut width,
            &mut height,
            &mut subsampling,
            &mut color,
        )
    } != 0
        || width < 1
        || height < 1
    {
        return Err("invalid JPEG header".into());
    }
    if !(0..=2).contains(&color) {
        return Err("JPEG requires grayscale, RGB or YCbCr color".into());
    }
    Ok((width as usize, height as usize))
}

pub(super) fn decode(data: &[u8], plan: ResizePlan) -> Result<Image, String> {
    let Decoder(lib, handle) = &decoder()?;
    let ResizePlan {
        w,
        h,
        nw,
        nh,
        gh,
        gw,
    } = plan;
    let mut rgba = vec![[0u8; 4]; w * h];
    const TJPF_RGBA: c_int = 7;
    const FLAGS: c_int = 4096 | 8192 | 32768; // accurate IDCT, stop on warning, limit progressive scans
    if unsafe {
        (lib.decode)(
            *handle,
            data.as_ptr(),
            data.len() as c_ulong,
            rgba.as_mut_ptr().cast(),
            w as c_int,
            0,
            h as c_int,
            TJPF_RGBA,
            FLAGS,
        )
    } != 0
    {
        return Err("invalid or unsupported JPEG".into());
    }
    let rgba = resize(rgba, w, h, nw, nh, false, false);
    Ok(patchify(&rgba, nw, nh, gh, gw))
}
