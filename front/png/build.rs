use std::{env, path::PathBuf, process::Command};

fn config(arg: &str) -> String {
    let output = Command::new("libpng-config")
        .arg(arg)
        .output()
        .expect("install the libpng development package for the vision frontend");
    assert!(output.status.success(), "libpng-config {arg} failed");
    String::from_utf8(output.stdout).expect("invalid libpng flags")
}

fn main() {
    println!("cargo:rerun-if-changed=decode.c");
    for var in ["CC", "AR", "PATH"] {
        println!("cargo:rerun-if-env-changed={var}");
    }
    let dir = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let obj = dir.join("decode.o");
    assert!(
        Command::new(env::var_os("CC").unwrap_or("cc".into()))
            .args(config("--cflags").split_whitespace())
            .args(["-std=c99", "-O2", "-fPIC", "-c", "decode.c", "-o"])
            .arg(&obj)
            .status()
            .expect("C compiler unavailable")
            .success()
    );
    assert!(
        Command::new(env::var_os("AR").unwrap_or("ar".into()))
            .arg("rcs")
            .arg(dir.join("libkimi_png.a"))
            .arg(obj)
            .status()
            .expect("archiver unavailable")
            .success()
    );
    println!("cargo:rustc-link-search=native={}", dir.display());
    println!("cargo:rustc-link-lib=static=kimi_png");
    for flag in config("--ldflags").split_whitespace() {
        if let Some(path) = flag.strip_prefix("-L") {
            println!("cargo:rustc-link-search=native={path}");
        } else if let Some(lib) = flag.strip_prefix("-l") {
            println!("cargo:rustc-link-lib={lib}");
        }
    }
}
