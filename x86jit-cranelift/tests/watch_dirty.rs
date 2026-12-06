//! The Cranelift JIT inlines guest stores as raw host writes, so it must feed the
//! embedder's watched-data-range dirty tracking (`watch_range` / `take_dirty_ranges`)
//! the same way the interpreter's `Memory::note_write` does.
//! These tests run the same store under the interpreter and under a JIT-compiled block
//! (forced via `set_tier_up_after(Some(0))`, which compiles on first resolve) and assert
//! identical dirty output. Unhooked, the JIT run reports nothing at all.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use x86jit_core::features::GuestCpuFeatures;
use x86jit_core::memory::HostRam;
use x86jit_core::{Backend, Exit, InterpreterBackend, Prot, Reg, RegionKind, Vm, VmConfig};
use x86jit_cranelift::JitBackend;

const RAM: u64 = 0x10000;
const ENTRY: u64 = 0x1000;
const TARGET: u64 = 0x4000; // watched data page, distinct from the code page

/// Assemble `code` at `ENTRY`, watch `[TARGET, TARGET+0x100)`, run to `hlt` under the
/// given backend, and return the drained dirty ranges. `regs` seeds registers before
/// each run.
///
/// For the JIT, `tier_up_after(Some(0))` compiles the block *after* its first execution,
/// so a single run would still execute interpreted. We therefore run once to warm up
/// (which compiles + swaps in the block), drain that run's dirty output, then run a
/// second time — now executing the JIT-compiled block — and return *its* dirty output.
/// That guarantees the reported ranges come from the inlined-store path, so a missing
/// hook makes the test fail (not pass trivially).
fn run_dirty(jit: bool, code: &[u8], regs: &[(Reg, u64)]) -> Vec<(u64, u64)> {
    run_dirty_features(jit, code, regs, None)
}

fn run_dirty_features(
    jit: bool,
    code: &[u8],
    regs: &[(Reg, u64)],
    features: Option<GuestCpuFeatures>,
) -> Vec<(u64, u64)> {
    let backend: Box<dyn Backend> = if jit {
        Box::new(JitBackend::new())
    } else {
        Box::new(InterpreterBackend)
    };
    let mut vm = Vm::with_backend(VmConfig::flat(RAM), backend);
    if let Some(f) = features {
        vm.set_guest_cpu_features(f);
    }
    if jit {
        vm.set_tier_up_after(Some(0));
    }
    vm.map(0, RAM as usize, Prot::RWX, RegionKind::Ram).unwrap();
    vm.write_bytes(ENTRY, code).unwrap();
    vm.watch_range(TARGET, 0x100);

    let run_once = |vm: &Vm| {
        let mut cpu = vm.new_vcpu();
        cpu.set_reg(Reg::Rip, ENTRY);
        for &(r, v) in regs {
            cpu.set_reg(r, v);
        }
        match cpu.run(vm, None) {
            Exit::Hlt => {}
            other => panic!("unexpected exit: {other:?}"),
        }
    };

    run_once(&vm);
    if jit {
        // Discard the warmup (interpreted) run's dirty output; the block is now compiled.
        vm.take_dirty_ranges();
        run_once(&vm);
    }
    vm.take_dirty_ranges()
}

#[test]
fn jit_store_feeds_watched_dirty_ranges_like_interp() {
    // mov [rdi], eax ; hlt   — a single inlined store into the watched page.
    let code = [0x89, 0x07, 0xF4];
    let regs = [(Reg::Rdi, TARGET), (Reg::Rax, 0xdead_beef)];

    let interp = run_dirty(false, &code, &regs);
    let jit = run_dirty(true, &code, &regs);

    assert!(
        !interp.is_empty(),
        "interp must report the watched store as dirty"
    );
    assert_eq!(
        jit, interp,
        "JIT-compiled store must produce the same dirty ranges as the interpreter"
    );
    // The reported range must cover the written address.
    assert!(
        jit.iter().any(|&(a, n)| TARGET >= a && TARGET < a + n),
        "dirty range {jit:?} must cover the store at {TARGET:#x}"
    );
}

/// The multi-vCPU 0→nonzero race. A JIT'd vCPU whose run STARTED with
/// `watch_count == 0` runs a long store loop; another thread installs the first watch
/// (0→nonzero) while that loop is mid-run. The stores after the watch must show up in
/// `take_dirty_ranges` before the storing vCPU exits — which requires the JIT store gate
/// to read `watch_count` LIVE, not from a run-start snapshot. With the old snapshot gate
/// this test reports nothing (the snapshot was frozen at 0).
#[test]
fn jit_store_seen_when_watch_installed_mid_run_by_another_thread() {
    const READY: u64 = 0x5000; // an UN-watched page the guest stamps once it is running

    // mov dword [rsi], 1   ; signal "running" (READY, not watched) — runs once
    // L: mov [rdi], eax    ; store into the (soon-to-be) watched TARGET, every iteration
    //    dec ecx           ; RCX seeded by the host per run (short warmup / long main)
    //    jnz L
    //    hlt
    let code: &[u8] = &[
        0xC7, 0x06, 0x01, 0x00, 0x00, 0x00, // mov dword [rsi], 1
        0x89, 0x07, // L: mov [rdi], eax
        0xFF, 0xC9, // dec ecx
        0x75, 0xFA, // jnz L
        0xF4, // hlt
    ];

    let mut vm = Vm::with_backend(VmConfig::flat(RAM), Box::new(JitBackend::new()));
    vm.set_tier_up_after(Some(0)); // compile after the first run; the SECOND run is JIT'd
    vm.map(0, RAM as usize, Prot::RWX, RegionKind::Ram).unwrap();
    vm.write_bytes(ENTRY, code).unwrap();

    let run = |vm: &Vm, iters: u64| {
        let mut cpu = vm.new_vcpu();
        cpu.set_reg(Reg::Rip, ENTRY);
        cpu.set_reg(Reg::Rdi, TARGET);
        cpu.set_reg(Reg::Rsi, READY);
        cpu.set_reg(Reg::Rax, 0xdead_beef);
        cpu.set_reg(Reg::Rcx, iters);
        assert!(matches!(cpu.run(vm, None), Exit::Hlt));
    };

    // Warmup: a short interpreted run that COMPILES the loop block. TARGET isn't watched
    // yet, so nothing is recorded; drain to be sure.
    run(&vm, 4);
    vm.take_dirty_ranges();
    vm.write_bytes(READY, &[0u8; 4]).unwrap(); // clear the warmup's READY stamp

    // Main run: the block is now JIT-compiled, so its stores are the inlined-store path.
    // The run STARTS with TARGET unwatched (snapshot == 0). Another thread installs the
    // first watch mid-run; the live gate must still catch the post-watch JIT'd stores.
    let done = AtomicBool::new(false);
    std::thread::scope(|s| {
        s.spawn(|| {
            run(&vm, 5_000_000);
            done.store(true, Ordering::SeqCst);
        });

        // Wait until the JIT'd run is definitely underway (its run-start snapshot captured),
        // so watch_range() is a genuine mid-run 0→nonzero transition.
        let deadline = Instant::now() + Duration::from_secs(10);
        let mut ready = [0u8; 4];
        loop {
            vm.read_bytes(READY, &mut ready).unwrap();
            if u32::from_le_bytes(ready) == 1 {
                break;
            }
            assert!(Instant::now() < deadline, "guest never signalled READY");
            std::hint::spin_loop();
        }

        // Install the first watch mid-run; give coherence a moment so the live count is
        // visible to the running vCPU while millions of loop iterations remain.
        vm.watch_range(TARGET, 0x100);
        std::thread::sleep(Duration::from_millis(5));
    });

    assert!(done.load(Ordering::SeqCst));
    let dirty = vm.take_dirty_ranges();
    assert!(
        dirty.iter().any(|&(a, n)| TARGET >= a && TARGET < a + n),
        "a JIT'd store into a range watched mid-run (0→nonzero) must be reported; \
         got {dirty:?} — the store gate is reading a stale run-start snapshot"
    );
}

/// The vector store emitters (`VStore`, `VStoreWide`, `VExtractLaneWideM`,
/// `VStoreHalf`) and the `Call` return-address push inlined raw host writes without
/// calling `note_watched_store`, so a watched range rewritten by SSE/AVX moves (a guest
/// `memcpy`, a managed-runtime dynamic vertex buffer) was invisible to `take_dirty_ranges`.
/// Only the scalar/atomic/string paths were hooked — and only those were tested.
#[test]
fn jit_vector_and_call_stores_feed_watched_dirty_ranges_like_interp() {
    // Every case ends in `hlt` and writes into the watched page via RDI (or, for the
    // call, via a stack pointer parked inside it).
    let cases: [(&str, &[u8], Option<GuestCpuFeatures>); 6] = [
        // movdqu [rdi], xmm0 — VStore, 16 bytes
        ("movdqu", &[0xF3, 0x0F, 0x7F, 0x07, 0xF4], None),
        // movd [rdi], xmm0 — VStore, 4 bytes
        ("movd", &[0x66, 0x0F, 0x7E, 0x07, 0xF4], None),
        // vmovdqu [rdi], ymm0 — VStoreWide, 32 bytes
        ("vmovdqu ymm", &[0xC5, 0xFE, 0x7F, 0x07, 0xF4], None),
        // vextracti128 [rdi], ymm0, 1 — VExtractLaneWideM, 16 bytes. The VEX
        // memory-destination form lifts, so this needs no EVEX/v4 fallback.
        (
            "vextracti128",
            &[0xC4, 0xE3, 0x7D, 0x39, 0x07, 0x01, 0xF4],
            None,
        ),
        // movhps [rdi], xmm0 — VStoreHalf, 8 bytes
        ("movhps", &[0x0F, 0x17, 0x07, 0xF4], None),
        // call $+5 (falls through to hlt) — the return-address push, 8 bytes
        ("call push", &[0xE8, 0x00, 0x00, 0x00, 0x00, 0xF4], None),
    ];

    for (name, code, feats) in cases {
        // The call case writes at RSP-8, so park RSP inside the watched range; the
        // others write at RDI. Seeding both keeps one helper for all cases.
        let regs = [(Reg::Rdi, TARGET), (Reg::Rsp, TARGET + 0x80)];

        let interp = run_dirty_features(false, code, &regs, feats);
        let jit = run_dirty_features(true, code, &regs, feats);

        assert!(
            !interp.is_empty(),
            "{name}: interp must report the watched store as dirty"
        );
        assert_eq!(
            jit, interp,
            "{name}: JIT-compiled store must produce the same dirty ranges as the \
             interpreter — a vector/call store path is missing note_watched_store"
        );
    }
}

/// The watch table was sized with the SMC code-page function, capping it at
/// CODE_WINDOW (4 GiB), so `watch_range` above that was silently dropped and
/// `take_dirty_ranges` stayed empty forever — measured in a downstream embedder whose GPU
/// buffers live near 41 GiB. This is the Cranelift half; the interpreter half is
/// `watch_works_above_the_4gib_code_window` in x86jit-core::memory.
#[test]
fn jit_store_above_the_4gib_code_window_is_reported() {
    // The guest arena starts 41 GiB up and is only 64 KiB long — an identity-mapped
    // high arena, as an embedder actually maps it. A `Reserved` span of 41 GiB would
    // instead allocate 41 GiB of backing, which a CI runner refuses outright.
    const HIGH: u64 = 41 << 30;
    const LEN: usize = 0x10000;
    const CODE_AT: u64 = HIGH + 0x1000; // guest code, also above CODE_WINDOW
    const DATA: u64 = HIGH + 0x4000; // the watched data page

    // mov [rdi], eax ; hlt
    let code = [0x89, 0x07, 0xF4];

    let run = |jit: bool| -> Vec<(u64, u64)> {
        let backend: Box<dyn Backend> = if jit {
            Box::new(JitBackend::new())
        } else {
            Box::new(InterpreterBackend)
        };
        let mut buf = vec![0u8; LEN].into_boxed_slice();
        let ptr = buf.as_mut_ptr();
        std::mem::forget(buf);
        let ram = HostRam {
            ptr,
            len: LEN,
            guest_base: HIGH,
            dtor: Box::new(|p, l| {
                // SAFETY: `p`/`l` are the leaked `Box<[u8]>` allocated just above.
                drop(unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(p, l)) });
            }),
            protect: None,
        };
        let cfg = VmConfig::reserved(HIGH + LEN as u64);
        let mut vm = unsafe {
            // SAFETY: the fixture transfers its live, correctly sized and aligned allocation with a matching destructor; only VM APIs write it thereafter.
            Vm::with_backend_host_ram(cfg, backend, ram)
        }
        .unwrap();
        if jit {
            vm.set_tier_up_after(Some(0));
        }
        vm.map(HIGH, LEN, Prot::RWX, RegionKind::Ram).unwrap();
        vm.write_bytes(CODE_AT, &code).unwrap();
        vm.watch_range(DATA, 0x1000);

        let once = |vm: &Vm| {
            let mut cpu = vm.new_vcpu();
            cpu.set_reg(Reg::Rip, CODE_AT);
            cpu.set_reg(Reg::Rdi, DATA);
            cpu.set_reg(Reg::Rax, 0xdead_beef);
            assert!(matches!(cpu.run(vm, None), Exit::Hlt));
        };
        once(&vm);
        if jit {
            vm.take_dirty_ranges(); // discard the warmup run; the block is compiled now
            once(&vm);
        }
        vm.take_dirty_ranges()
    };

    let want = vec![(DATA, 4096)];
    assert_eq!(run(false), want, "interp must report a store 41 GiB up");
    assert_eq!(run(true), want, "JIT must report a store 41 GiB up");
}

#[test]
fn jit_rep_stos_feeds_watched_dirty_ranges_like_interp() {
    // rep stosb ; hlt   — a bulk string store into the watched page.
    let code = [0xF3, 0xAA, 0xF4];
    let regs = [
        (Reg::Rdi, TARGET),
        (Reg::Rcx, 64),
        (Reg::Rax, 0x5A),
        // DF is 0 by default (forward), so RDI counts up from TARGET.
    ];

    let interp = run_dirty(false, &code, &regs);
    let jit = run_dirty(true, &code, &regs);

    assert!(!interp.is_empty(), "interp must report the rep-stos writes");
    assert!(
        !jit.is_empty(),
        "JIT rep-stos must report watched writes (string helper coverage)"
    );
    // Both must cover the 64-byte destination; the JIT path may over-approximate by up
    // to one element (documented, conservative), so require coverage, not byte-equality.
    for ranges in [&interp, &jit] {
        assert!(
            ranges
                .iter()
                .any(|&(a, n)| a <= TARGET && TARGET + 64 <= a + n),
            "dirty {ranges:?} must cover [{TARGET:#x}, {:#x})",
            TARGET + 64
        );
    }
}

/// A store that straddles a page boundary must record BOTH pages.
///
/// The guard for the per-page watch-bit test that generated stores run behind the
/// process-wide `watch_count` gate. The obvious implementation — test the page of the
/// store's first byte — silently drops a straddling store whose *second* page is the
/// watched one, so `note_store` routes any crossing store to the helper, which walks
/// every page the store touches. This facility has already
/// shipped two silent under-reporting bugs — unhooked vector/call stores, and a watch
/// table capped at the 4 GiB code window — both of which reached an embedder as visible
/// corruption, so the crossing case gets a test that fails against the naive version
/// rather than a comment.
#[test]
fn a_store_straddling_a_page_boundary_records_both_pages() {
    const PAGE_A: u64 = 0x4000;
    const PAGE_B: u64 = 0x5000;
    const STRADDLE: u64 = PAGE_B - 8; // 16-byte store: 8 bytes in A, 8 in B

    // movdqu [rdi], xmm0 ; hlt
    let code = [0xF3, 0x0F, 0x7F, 0x07, 0xF4];

    // Watch each page in turn. Watching only B is the case a first-page-only test
    // misses; watching only A is the mirror, and both must report their page.
    for (watched, label) in [(PAGE_B, "second page"), (PAGE_A, "first page")] {
        let run = |jit: bool| -> Vec<(u64, u64)> {
            let backend: Box<dyn Backend> = if jit {
                Box::new(JitBackend::new())
            } else {
                Box::new(InterpreterBackend)
            };
            let mut vm = Vm::with_backend(VmConfig::flat(RAM), backend);
            if jit {
                vm.set_tier_up_after(Some(0));
            }
            vm.map(0, RAM as usize, Prot::RWX, RegionKind::Ram).unwrap();
            vm.write_bytes(ENTRY, &code).unwrap();
            vm.watch_range(watched, 0x1000);

            let once = |vm: &Vm| {
                let mut cpu = vm.new_vcpu();
                cpu.set_reg(Reg::Rip, ENTRY);
                cpu.set_reg(Reg::Rdi, STRADDLE);
                assert!(matches!(cpu.run(vm, None), Exit::Hlt));
            };
            once(&vm);
            if jit {
                vm.take_dirty_ranges(); // discard the warmup; the block is compiled now
                once(&vm);
            }
            vm.take_dirty_ranges()
        };

        let want = vec![(watched, 4096)];
        assert_eq!(
            run(false),
            want,
            "{label}: interp must report the straddled watched page"
        );
        assert_eq!(
            run(true),
            want,
            "{label}: JIT must report the straddled watched page — a store at {STRADDLE:#x} \
             spans {PAGE_A:#x} and {PAGE_B:#x}, so testing only the first byte's page \
             loses it"
        );
    }
}

/// A bounded publication stress witness, also run on the aarch64 CI lanes.
/// Scheduling cannot deterministically force a weak-memory observation. In
/// particular, the existing long-loop witness can hide one missed store behind
/// later successful stores. Here each published count gets exactly one store to
/// its newly watched page, checked before the next registration.
#[test]
fn each_published_watch_count_reports_its_first_compiled_store() {
    const FIRST: u64 = 0x20000; // outside the compiled code watermark
    const ROUNDS: usize = 8192;
    let size = FIRST + ROUNDS as u64 * 0x1000;
    let mut vm = Vm::with_backend(VmConfig::flat(size), Box::new(JitBackend::new()));
    vm.set_tier_up_after(None);
    vm.map(0, size as usize, Prot::RWX, RegionKind::Ram)
        .unwrap();
    vm.write_bytes(ENTRY, &[0x89, 0x07, 0xf4]).unwrap(); // mov [rdi],eax; hlt
    let mut cpu = vm.new_vcpu();
    cpu.set_reg(Reg::Rip, ENTRY);
    cpu.set_reg(Reg::Rdi, FIRST);
    assert!(matches!(cpu.run(&vm, None), Exit::Hlt));
    assert!(vm.backend().compile_ns() > 0);
    assert!(vm.take_dirty_ranges().is_empty());
    drop(cpu);

    // SAFETY: watch_count_ptr names the aligned AtomicUsize in this live,
    // immutably borrowed Vm. Registration never replaces its allocation.
    let count = unsafe { &*(vm.memory().watch_count_ptr() as *const AtomicUsize) };
    let completed = AtomicUsize::new(0);
    let deadline = Instant::now() + Duration::from_secs(30);
    std::thread::scope(|scope| {
        scope.spawn(|| {
            let mut cpu = vm.new_vcpu();
            for i in 0..ROUNDS {
                // No acquire handshake before the guest store: the generated
                // gate must load the count relaxed and fence on its nonzero path
                // before the bitmap probe. A relaxed acknowledgement
                // keeps the publisher from racing the subsequent dirty drain.
                while count.load(Ordering::Relaxed) != i + 1 {
                    assert!(Instant::now() < deadline, "watch publication timed out");
                    std::hint::spin_loop();
                }
                let addr = FIRST + i as u64 * 0x1000;
                cpu.set_reg(Reg::Rip, ENTRY);
                cpu.set_reg(Reg::Rdi, addr);
                cpu.set_reg(Reg::Rax, i as u64 + 1);
                assert!(matches!(cpu.run(&vm, None), Exit::Hlt));
                assert_eq!(
                    vm.take_dirty_ranges(),
                    vec![(addr, 0x1000)],
                    "count {}",
                    i + 1
                );
                completed.store(i + 1, Ordering::Relaxed);
            }
        });
        for i in 0..ROUNDS {
            vm.watch_range(FIRST + i as u64 * 0x1000, 0x1000);
            while completed.load(Ordering::Relaxed) != i + 1 {
                assert!(Instant::now() < deadline, "compiled store timed out");
                std::hint::spin_loop();
            }
        }
    });
}
