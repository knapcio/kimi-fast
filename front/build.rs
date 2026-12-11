fn main() {
    #[cfg(feature = "KIMI_VISION")]
    {
        println!("cargo:rerun-if-changed=jpeg/decode.c");
        println!("cargo:rerun-if-changed=jpeg/vendor/stb_image.h");
        cc::Build::new()
            .file("jpeg/decode.c")
            .std("c11")
            .warnings(false)
            .compile("kimi_jpeg");
    }
}
