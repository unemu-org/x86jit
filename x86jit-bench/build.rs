use std::{env, path::PathBuf, process::Command};

fn main() {
    println!("cargo:rustc-check-cfg=cfg(bench_cachegrind)");
    println!("cargo:rerun-if-changed=examples/dispatch_support/cachegrind.c");
    println!("cargo:rerun-if-env-changed=VALGRIND_INCLUDE");
    // Ordinary --all-features checks need neither Valgrind nor its headers.
    if env::var_os("CARGO_FEATURE_CACHEGRIND").is_none()
        || env::var_os("VALGRIND_INCLUDE").is_none()
    {
        return;
    }
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let mut cc = Command::new("cc");
    cc.args(["-O2", "-c", "examples/dispatch_support/cachegrind.c", "-o"])
        .arg(out.join("cachegrind.o"));
    if let Some(include) = env::var_os("VALGRIND_INCLUDE") {
        cc.arg("-I").arg(include);
    }
    assert!(cc
        .status()
        .expect("C compiler for Cachegrind shim")
        .success());
    assert!(Command::new("ar")
        .arg("crs")
        .arg(out.join("libbench_cachegrind.a"))
        .arg(out.join("cachegrind.o"))
        .status()
        .expect("archive Cachegrind shim")
        .success());
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=bench_cachegrind");
    println!("cargo:rustc-cfg=bench_cachegrind");
}
