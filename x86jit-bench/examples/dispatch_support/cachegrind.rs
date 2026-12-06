pub fn enabled() -> bool {
    cfg!(bench_cachegrind) && std::env::var_os("X86JIT_CACHEGRIND").is_some()
}

#[cfg(bench_cachegrind)]
unsafe extern "C" {
    fn bench_cachegrind_start();
    fn bench_cachegrind_stop();
}

pub fn start() {
    #[cfg(bench_cachegrind)]
    // SAFETY: the shim takes no arguments and issues a Valgrind client request.
    unsafe {
        bench_cachegrind_start()
    }
}

pub fn stop() {
    #[cfg(bench_cachegrind)]
    // SAFETY: the shim takes no arguments and issues a Valgrind client request.
    unsafe {
        bench_cachegrind_stop()
    }
}
