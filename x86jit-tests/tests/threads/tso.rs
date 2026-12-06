//! End-to-end memory ordering (§8.2.3); the reusable runner is in the library.
use iced_x86::code_asm::*;
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::time::{Duration, Instant};
use x86jit_core::{Exit, MemConsistency, Prot, Reg, RegionCaps, RegionKind, Vm, VmConfig};
use x86jit_cranelift::JitBackend;
use x86jit_tests::tso::{run_shape, run_suite, Counts, Shape};

const CAPS: RegionCaps = RegionCaps {
    max_blocks: 32,
    max_icount: 512,
};
const BACKENDS: [&str; 3] = ["interp", "block", "region"];
const TIERS: [MemConsistency; 3] = [
    MemConsistency::Fast,
    MemConsistency::AcqRel,
    MemConsistency::FullTso,
];

fn factory(backend: &str, config: VmConfig) -> Vm {
    match backend {
        "interp" => Vm::new(config),
        "block" => Vm::with_backend(config, Box::new(JitBackend::new())),
        "region" => {
            let mut vm = Vm::with_backend(config, Box::new(JitBackend::with_superblocks(CAPS)));
            // No explicit OptLevel: this must exercise for_tiering(true) = Speed.
            vm.set_tier_up_after(Some(1));
            vm
        }
        _ => panic!("unknown backend {backend}"),
    }
}

fn expected_failure(backend: &str, row: &Counts) -> Option<&'static str> {
    // The ordinary interpreter-tier hole is fixed on main. Keep its regression
    // cells strict. The remaining §8.2.3 LL/SC locked-op gap belongs to xj-0w3.4.
    if cfg!(target_arch = "aarch64")
        && backend != "interp"
        && matches!(row.shape, Shape::SbXchg | Shape::SbLockAdd)
        && row.tier != MemConsistency::FullTso
    {
        Some("xj-0w3.4: aarch64 compiled locked-op ordering")
    } else {
        None
    }
}

fn check(backend: &str, row: &Counts) {
    assert!(row.relaxed <= row.trials);
    if backend != "interp" {
        assert!(row.compiled_entries > 0, "{backend}: no compiled execution");
    }
    if backend == "region" {
        assert!(row.regions > 0, "region leg did not form regions");
    }
    if let Some(owner) = expected_failure(backend, row) {
        eprintln!(
            "{} {backend}/{:?}/{:?}: {owner}",
            if row.violates() {
                "XFAIL"
            } else {
                "XPASS (no violation observed)"
            },
            row.tier,
            row.shape
        );
    } else {
        assert!(!row.violates(), "{backend}: {row:?}");
    }
}

#[test]
fn matrix() {
    const TRIALS: u64 = 20_000;
    eprintln!(
        "host={} trials={TRIALS}; each entry relaxed@seconds (setup included)",
        std::env::consts::ARCH
    );
    eprintln!(
        "| backend | tier | SB | SB+mfence | SB+xchg | SB+lock add | MP | LB | 2+2W | IRIW |"
    );
    eprintln!("|---|---|---|---|---|---|---|---|---|---|");
    let mut failures = Vec::new();
    for backend in BACKENDS {
        for tier in TIERS {
            let mut entries = Vec::new();
            for shape in Shape::ALL {
                let row =
                    run_shape(|config| factory(backend, config), tier, shape, TRIALS).unwrap();
                if shape == Shape::Sb {
                    eprintln!(
                        "{backend}/{tier:?} source publication: {:?}",
                        row.source_barrier_mode
                    );
                }
                entries.push(format!("{}@{:.3}", row.relaxed, row.elapsed.as_secs_f64()));
                if std::panic::catch_unwind(|| check(backend, &row)).is_err() {
                    failures.push(format!("{backend}/{tier:?}/{shape:?}"));
                }
            }
            eprintln!("| {backend} | {tier:?} | {} |", entries.join(" | "));
        }
    }
    assert!(failures.is_empty(), "failed cells: {failures:?}");
}

/// A short strict subset stays in the fast tier even when the matrix is slow.
#[test]
fn smoke() {
    // Exercise the same public entry point an embedder calls, with a tiny corpus.
    let rows = run_suite(Vm::new, 1).unwrap();
    assert_eq!(rows.len(), 24);
    for row in rows {
        check("interp", &row);
    }
    for backend in BACKENDS {
        for tier in TIERS {
            for shape in [Shape::SbMfence, Shape::Mp] {
                let row = run_shape(|config| factory(backend, config), tier, shape, 32).unwrap();
                check(backend, &row);
            }
        }
    }
}

/// Removing MFENCE turns the same SB program into plain SB. Assert sensitivity
/// separately from the architectural promises; FullTso may suppress plain SB.
/// This is the x86-64 JIT sensitivity assertion too (xj-0w3.1 regression).
#[test]
fn fenceless_negative_control() {
    // macOS's production source-publication fallback fences every store, masking
    // SB even in Fast. This existing test hook suppresses that unrelated fence.
    // Code is immutable, precompiled on this thread, and never patched. This is
    // a sensitivity control, not a production host-TSO qualification result.
    let mut observed = 0;
    for _ in 0..3 {
        let row = x86jit_core::with_barrier_success(|| {
            run_shape(
                |config| factory("region", config),
                MemConsistency::Fast,
                Shape::Sb,
                100_000,
            )
            .unwrap()
        });
        assert_eq!(
            row.uncached_executions, 0,
            "negative control must execute precompiled code"
        );
        check("region", &row);
        eprintln!(
            "fence-less control: {} / {} in {:?}",
            row.relaxed, row.trials, row.elapsed
        );
        observed += row.relaxed;
        let mut missing_fence = row;
        missing_fence.shape = Shape::SbMfence;
        if observed != 0 {
            assert!(
                missing_fence.violates(),
                "MFENCE oracle must reject the fence-less outcome"
            );
            break;
        }
    }
    let fenced = x86jit_core::with_barrier_success(|| {
        run_shape(
            |config| factory("region", config),
            MemConsistency::Fast,
            Shape::SbMfence,
            100_000,
        )
        .unwrap()
    });
    check("region", &fenced);
    eprintln!("test-only source-publication bypass: fence-less SB={observed}, SB+mfence={} / {} trials per attempt; fenced {:?}", fenced.relaxed, fenced.trials, fenced.elapsed);
    assert!(observed > 0, "no SB sensitivity in negative control");
}

// A subprocess also bounds a compiler bug that defeats the region fuel gate.
// A killed child is never accepted as a successful positive witness.
fn spin_child(backend: &str, tier: usize, merged: bool) -> (bool, Duration) {
    let started = Instant::now();
    let mut child = Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "tso::spin_worker", "--ignored", "--nocapture"])
        .env(
            "X86JIT_SPIN_WORKER",
            format!("{backend},{tier},{}", u8::from(merged)),
        )
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let timeout = if merged {
        Duration::from_secs(2)
    } else {
        Duration::from_secs(10)
    };
    loop {
        if let Some(status) = child.try_wait().unwrap() {
            let output = child.wait_with_output().unwrap();
            eprint!("{}", String::from_utf8_lossy(&output.stderr));
            assert!(status.success(), "spin child failed: {status}");
            assert!(
                String::from_utf8_lossy(&output.stderr).contains("SPIN_RELEASED"),
                "child did not release flag"
            );
            return (true, started.elapsed());
        }
        if started.elapsed() > timeout {
            child.kill().unwrap();
            let output = child.wait_with_output().unwrap();
            eprint!("{}", String::from_utf8_lossy(&output.stderr));
            assert!(
                String::from_utf8_lossy(&output.stderr).contains("SPIN_RELEASED"),
                "timeout before child released flag"
            );
            return (false, started.elapsed());
        }
        std::thread::sleep(Duration::from_millis(10));
    }
}

#[test]
fn spin_wait_and_merged_negative_control() {
    // Plain-load progress is required in every tier (§8.2.3). The load must be
    // re-executed to participate in coherent memory (SDM Vol 3A §11.2.2).
    for backend in BACKENDS {
        for (tier, consistency) in TIERS.iter().enumerate() {
            let (terminated, elapsed) = spin_child(backend, tier, false);
            eprintln!(
                "spin {backend}/{:?}: terminated={terminated}, {elapsed:?}",
                consistency
            );
            assert!(
                terminated,
                "spin did not terminate: {backend}/{:?}",
                consistency
            );
        }
    }
    for (tier, consistency) in TIERS.iter().enumerate() {
        let (terminated, elapsed) = spin_child("region", tier, true);
        eprintln!(
            "merged-load negative control {:?}: terminated={terminated}, {elapsed:?}",
            consistency
        );
        assert!(!terminated, "merged load escaped detection");
    }
}

#[test]
#[ignore = "subprocess fixture; run through spin_wait_and_merged_negative_control"]
fn spin_worker() {
    let params = std::env::var("X86JIT_SPIN_WORKER").unwrap();
    let fields: Vec<_> = params.split(',').collect();
    let backend = fields[0];
    let tier = TIERS[fields[1].parse::<usize>().unwrap()];
    let merged = fields[2] == "1";
    const CODE: u64 = 0x1000;
    const FLAG: u64 = 0x8000;
    const ENTERED: u64 = 0x8100;
    let mut config = VmConfig::flat(0x10000);
    config.consistency = tier;
    let mut vm = factory(backend, config);
    vm.map(0, 0x10000, Prot::RW, RegionKind::Ram).unwrap();
    let mut a = CodeAssembler::new(64).unwrap();
    let mut spin = a.create_label();
    if merged {
        a.mov(rax, qword_ptr(FLAG)).unwrap();
    }
    a.mov(qword_ptr(ENTERED), 1).unwrap();
    a.jmp(spin).unwrap();
    a.set_label(&mut spin).unwrap();
    if !merged {
        a.mov(rax, qword_ptr(FLAG)).unwrap();
    }
    a.test(rax, rax).unwrap();
    a.jz(spin).unwrap();
    a.hlt().unwrap();
    vm.write_bytes(CODE, &a.assemble(CODE).unwrap()).unwrap();
    // Warm while flag=1 so tier-up materializes the loop without hanging.
    vm.memory().write(FLAG, 1, 8).unwrap();
    for _ in 0..8 {
        let mut warm = vm.new_vcpu();
        warm.set_reg(Reg::Rip, CODE);
        assert!(matches!(warm.run(&vm, Some(100)), Exit::Hlt));
    }
    if backend == "region" {
        // Force this loop entry after the normal policy has selected Speed.
        // Flag=1 warm-up doesn't take the backedge often enough to form it.
        vm.test_support_force_region(CODE, CAPS, 0).unwrap();
        assert!(vm.cache_stats().regions > 0);
    }
    vm.memory().write(FLAG, 0, 8).unwrap();
    vm.memory().write(ENTERED, 0, 8).unwrap();
    let vm = Arc::new(vm);
    let worker_vm = vm.clone();
    let worker = std::thread::spawn(move || {
        let mut cpu = worker_vm.new_vcpu();
        cpu.set_reg(Reg::Rip, CODE);
        assert!(matches!(cpu.run(&worker_vm, None), Exit::Hlt));
    });
    let deadline = Instant::now() + Duration::from_secs(5);
    while vm.memory().read(ENTERED, 8).unwrap() == 0 {
        assert!(Instant::now() < deadline, "worker never entered spin");
        std::thread::sleep(Duration::from_millis(1));
    }
    // Ensure the first load has executed before release, including a deliberately
    // hoisted load. There are no stores inside the load/test/backedge loop.
    std::thread::sleep(Duration::from_millis(30));
    vm.memory().write(FLAG, 1, 8).unwrap();
    eprintln!("SPIN_RELEASED {backend}/{tier:?} merged={merged}");
    worker.join().unwrap();
}
