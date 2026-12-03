//! xj-to9.140: compiled Machine stores in Degraded source ordering (§10).
//!
//! A lift tags a page, fences and re-reads its bytes; a writer stores, then
//! reads the tag. Without a full fence between a writer's store and its tag
//! load both loads may miss the other store (SDM 325462-092US Vol 3A
//! §11.2.3.4, Example 11-3), and the lift publishes the old bytes while the
//! store queues no notice. Degraded mode has no process barrier to fence the
//! writers, so once a second vCPU is admitted every writer fences. An inline
//! store calls the fenced notifier on every store, as an Application store does; a REP
//! string run fences between its host stores and its tag re-read.
//!
//! The reordering itself is the host's store buffer: no program point lies
//! between a compiled store and its tag load, so no hook can order a lift
//! there. The witnesses count the writer fences on the vCPU's thread instead:
//! a compiled store on an untagged data page reaches one, and the string run
//! keeps its bulk path (one fence per run, not per element). Each program
//! also runs in lockstep against the reference interpreter in Degraded mode.
use super::machine_j1_lockstep::{answer, asm, lockstep_subject, machine, Setup, Subject, MODELS};
use super::machine_j34_paged::{PAGED, PAGED_USER};
use iced_x86::code_asm::*;
use x86jit_core::{
    degraded_writer_fences_for_test, with_barrier_unavailable, Exit, MachineJitMode,
    SourceBarrierMode, StepOptions, StepStop, Vcpu, Vm,
};
use x86jit_cranelift::JitBackend;

const LOOPS: u32 = 200;
/// A data page no program executes from.
const DATA: u64 = 0x6000;

fn setups() -> [(&'static str, Setup); 3] {
    [
        ("flat", Setup::default()),
        ("paged", PAGED),
        ("paged-cpl3", PAGED_USER),
    ]
}

/// `LOOPS` iterations of one 32-bit store to [`DATA`] (SDM Vol 2B §4.3 MOV
/// 89 /r), then HLT.
fn scalar_stores() -> Vec<u8> {
    asm(|a| {
        let mut top = a.create_label();
        a.mov(edx, LOOPS).unwrap();
        a.mov(ebx, DATA as u32).unwrap();
        a.set_label(&mut top).unwrap();
        a.mov(dword_ptr(ebx), edx).unwrap();
        a.dec(edx).unwrap();
        a.jnz(top).unwrap();
        a.hlt().unwrap();
    })
}

/// `LOOPS` iterations of REP STOSB of 64 bytes to [`DATA`] (SDM Vol 2B
/// STOS, REP), then HLT.
fn string_stores() -> Vec<u8> {
    asm(|a| {
        let mut top = a.create_label();
        a.mov(edx, LOOPS).unwrap();
        a.cld().unwrap();
        a.set_label(&mut top).unwrap();
        a.mov(edi, DATA as u32).unwrap();
        a.mov(ecx, 64u32).unwrap();
        a.mov(eax, edx).unwrap();
        a.rep().stosb().unwrap();
        a.dec(edx).unwrap();
        a.jnz(top).unwrap();
        a.hlt().unwrap();
    })
}

/// Run `code` Forced in a Degraded VM; the writer fences this thread made
/// and the compiled instructions retired.
fn fences(code: &[u8], setup: Setup, what: &str, second: bool) -> (u64, u64) {
    let (vm, mut cpu) = with_barrier_unavailable(|| {
        machine(
            JitBackend::new(),
            MODELS[0],
            code,
            Subject::Mode(MachineJitMode::Forced),
            setup,
            7,
        )
    });
    let _second = second.then(|| vm.new_vcpu());
    run_fences(&vm, &mut cpu, what)
}

fn run_fences(vm: &Vm, cpu: &mut Vcpu, what: &str) -> (u64, u64) {
    let stats = vm.memory_stats();
    assert_eq!(stats.source_barrier_mode, SourceBarrierMode::Degraded);
    let before = degraded_writer_fences_for_test();
    for _ in 0..1000 {
        let run = cpu
            .run_steps(vm, 1_000_000, StepOptions::default())
            .unwrap();
        // HLT ends the program; at CPL 3 it raises #GP (SDM Vol 2A HLT).
        if matches!(
            run.stop(),
            StepStop::Exit(Exit::Hlt | Exit::Exception { vector: 13, .. })
        ) {
            break;
        }
        assert!(answer(cpu, run.stop()), "{what}: {:?}", run.stop());
    }
    let fences = degraded_writer_fences_for_test() - before;
    assert!(!vm.mem.is_code_page(DATA >> 12), "{what}");
    let stats = vm.memory_stats();
    assert_eq!(stats.source_barrier_calls, 0, "{what}");
    assert_eq!(stats.source_barrier_ns, 0, "{what}");
    (fences, cpu.machine_jit_counters_for_test().compiled_retired)
}

/// Each compiled scalar store on an untagged data page fences before its
/// precise tag check (`machine_note`).
#[test]
fn degraded_compiled_stores_fence_on_untagged_pages() {
    let code = scalar_stores();
    for (name, setup) in setups() {
        let (fences, retired) = fences(&code, setup, name, true);
        assert!(
            retired >= u64::from(LOOPS) * 3 / 2,
            "{name}: {retired} compiled"
        );
        assert!(fences >= u64::from(LOOPS), "{name}: {fences} fences");
    }
}

/// A compiled REP STOS run fences between its host stores and its tag
/// re-read, and keeps its bulk path: one fence per run, not one per element.
#[test]
fn degraded_compiled_string_runs_fence_once_per_run() {
    let code = string_stores();
    for (name, setup) in setups() {
        let (fences, retired) = fences(&code, setup, name, true);
        assert!(retired >= u64::from(LOOPS), "{name}: {retired} compiled");
        assert!(fences >= u64::from(LOOPS), "{name}: {fences} fences");
        assert!(fences < u64::from(LOOPS) * 8, "{name}: {fences} fences");
    }
}

#[test]
fn degraded_single_vcpu_keeps_scalar_fast_path() {
    for (name, setup) in setups() {
        let (fences, retired) = fences(&scalar_stores(), setup, name, false);
        assert!(
            retired >= u64::from(LOOPS) * 3 / 2,
            "{name}: {retired} compiled"
        );
        assert!(fences < 8, "{name}: {fences} fences");
    }
}

#[test]
fn degraded_single_vcpu_keeps_bulk_string_fast_path() {
    for (name, setup) in setups() {
        let (fences, retired) = fences(&string_stores(), setup, name, false);
        assert!(retired >= u64::from(LOOPS), "{name}: {retired} compiled");
        assert!(fences < 8, "{name}: {fences} fences");
    }
}

#[test]
fn degraded_second_vcpu_switches_existing_code_and_stays_forced() {
    for code in [scalar_stores(), string_stores()] {
        let (vm, mut cpu) = with_barrier_unavailable(|| {
            machine(
                JitBackend::new(),
                MODELS[0],
                &code,
                Subject::Mode(MachineJitMode::Forced),
                Setup::default(),
                7,
            )
        });
        let pointer = vm.mem.watch_count_ptr();
        assert!(run_fences(&vm, &mut cpu, "single").0 < 8);
        let second = vm.new_vcpu_with_source_id(42).unwrap();
        assert_eq!(pointer, vm.mem.watch_count_ptr());
        // Reuse both the vCPU's private translations and the compiled units.
        cpu.cpu.rip = 0x1000;
        assert!(run_fences(&vm, &mut cpu, "second").0 >= u64::from(LOOPS));
        drop(second);
        vm.watch_range(DATA, 64);
        vm.unwatch_range(DATA, 64);
        cpu.cpu.rip = 0x1000;
        assert!(run_fences(&vm, &mut cpu, "dropped").0 >= u64::from(LOOPS));
    }
}

#[test]
fn degraded_dropped_vcpu_handle_does_not_force_its_replacement() {
    let (vm, mut cpu) = with_barrier_unavailable(|| {
        machine(
            JitBackend::new(),
            MODELS[0],
            &scalar_stores(),
            Subject::Mode(MachineJitMode::Forced),
            Setup::default(),
            7,
        )
    });
    let state = cpu.cpu.clone();
    let handle = cpu.exit_request();
    drop(cpu);
    cpu = vm.new_vcpu();
    // The retained exit handle owns no execution context.
    cpu.cpu = state;
    assert!(run_fences(&vm, &mut cpu, "replacement").0 < 8);
    assert!(!handle.is_requested());
}

#[test]
fn degraded_shared_address_space_child_forces_parent_stores() {
    let (vm, mut cpu) = with_barrier_unavailable(|| {
        machine(
            JitBackend::new(),
            MODELS[0],
            &scalar_stores(),
            Subject::Mode(MachineJitMode::Forced),
            Setup::default(),
            7,
        )
    });
    assert!(run_fences(&vm, &mut cpu, "single").0 < 8);
    let _child = vm.child_view(x86jit_core::CpuMode::Compat32);
    cpu.cpu.rip = 0x1000;
    assert!(run_fences(&vm, &mut cpu, "shared").0 >= u64::from(LOOPS));
}

#[test]
fn degraded_two_vcpus_match_reference_at_every_run() {
    use super::machine_j1_lockstep::{same, same_memory, SPANS};
    for code in [scalar_stores(), string_stores()] {
        let ((avm, mut a), (mut bvm, mut b)) = with_barrier_unavailable(|| {
            (
                machine(
                    JitBackend::new(),
                    MODELS[0],
                    &code,
                    Subject::Mode(MachineJitMode::Forced),
                    Setup::default(),
                    7,
                ),
                machine(
                    JitBackend::new(),
                    MODELS[0],
                    &code,
                    Subject::Mode(MachineJitMode::Off),
                    Setup::default(),
                    7,
                ),
            )
        });
        bvm.set_reference_mode_for_test(true);
        let _second = avm.new_vcpu();
        for call in 0..1000 {
            let budget = [1, 3, 64, 1000][call % 4];
            let ar = a.run_steps(&avm, budget, StepOptions::default()).unwrap();
            let br = b.run_steps(&bvm, budget, StepOptions::default()).unwrap();
            assert_eq!(format!("{ar:?}"), format!("{br:?}"));
            same(&a, &b, "two vCPUs");
            same_memory(&avm, &bvm, &SPANS, "two vCPUs");
            let go = answer(&mut a, ar.stop());
            answer(&mut b, br.stop());
            if !go {
                break;
            }
            assert!(call < 999, "program did not terminate");
        }
    }
}

/// Both programs against the reference interpreter in Degraded mode, at
/// small and large budgets, Forced, Delayed and in the background tier.
#[test]
fn degraded_compiled_stores_match_the_reference() {
    for (program, code) in [("scalar", scalar_stores()), ("string", string_stores())] {
        for (name, setup) in setups() {
            for subject in [
                Subject::Mode(MachineJitMode::Forced),
                Subject::Mode(MachineJitMode::Delayed(2)),
                Subject::Background(1),
            ] {
                let what = format!("{program} {name} {subject:?}");
                with_barrier_unavailable(|| {
                    lockstep_subject(
                        MODELS[0],
                        &code,
                        subject,
                        setup,
                        7,
                        &mut |call| [1, 3, 64, 1000][call % 4],
                        &what,
                    )
                });
            }
        }
    }
}

#[test]
fn degraded_admission_races_explicit_requests_exactly_once() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{mpsc, Barrier};
    use std::time::Duration;

    let (done, completed) = mpsc::channel();
    let worker = std::thread::spawn(move || {
        let code = asm(|a| {
            let mut top = a.create_label();
            a.set_label(&mut top).unwrap();
            a.inc(eax).unwrap();
            a.jmp(top).unwrap();
        });
        for iteration in 0..32 {
            let (vm, mut cpu) = with_barrier_unavailable(|| {
                machine(
                    JitBackend::new(),
                    MODELS[0],
                    &code,
                    Subject::Mode(MachineJitMode::Forced),
                    Setup::default(),
                    7,
                )
            });
            // Warm the units before racing an admission against compiled chains.
            cpu.run_steps(&vm, 32, StepOptions::default()).unwrap();
            let start = Barrier::new(3);
            let payload = AtomicUsize::new(0);
            let request = cpu.exit_request();
            let explicit = iteration % 4 != 0;
            let mut interruptions = 0;
            std::thread::scope(|scope| {
                let switch = scope.spawn(|| {
                    start.wait();
                    vm.new_vcpu()
                });
                let requester = scope.spawn(|| {
                    start.wait();
                    for _ in 0..iteration % 8 {
                        std::thread::yield_now();
                    }
                    if explicit {
                        payload.store(42, Ordering::Relaxed);
                        request.request_exit();
                    }
                });
                start.wait();
                let run = cpu.run_steps(&vm, 1000, StepOptions::default()).unwrap();
                if matches!(run.stop(), StepStop::Exit(Exit::Interrupted)) {
                    interruptions += 1;
                    assert_eq!(payload.load(Ordering::Relaxed), 42);
                } else {
                    assert!(matches!(run.stop(), StepStop::Exit(Exit::BudgetExhausted)));
                    assert_eq!(run.steps(), 1000);
                }
                requester.join().unwrap();
                let _second = switch.join().unwrap();
                for _ in 0..2 {
                    let run = cpu.run_steps(&vm, 1, StepOptions::default()).unwrap();
                    if matches!(run.stop(), StepStop::Exit(Exit::Interrupted)) {
                        interruptions += 1;
                        assert_eq!(payload.load(Ordering::Relaxed), 42);
                    } else {
                        assert!(matches!(run.stop(), StepStop::Exit(Exit::BudgetExhausted)));
                        assert_eq!(run.steps(), 1);
                    }
                }
            });
            assert_eq!(interruptions, usize::from(explicit), "round {iteration}");
            assert!(!request.is_requested());
        }
        done.send(()).unwrap();
    });
    completed
        .recv_timeout(Duration::from_secs(2))
        .expect("admission race deadlocked");
    worker.join().unwrap();
}

#[test]
fn degraded_single_vcpu_one_step_loop() {
    let code = asm(|a| {
        let mut top = a.create_label();
        a.set_label(&mut top).unwrap();
        a.inc(eax).unwrap();
        a.jmp(top).unwrap();
    });
    let (vm, mut cpu) = with_barrier_unavailable(|| {
        machine(
            JitBackend::new(),
            MODELS[0],
            &code,
            Subject::Mode(MachineJitMode::Forced),
            Setup::default(),
            7,
        )
    });
    let started = std::time::Instant::now();
    for _ in 0..2000 {
        let run = cpu.run_steps(&vm, 1, StepOptions::default()).unwrap();
        assert_eq!(run.steps(), 1);
        assert!(matches!(run.stop(), StepStop::Exit(Exit::BudgetExhausted)));
    }
    assert!(started.elapsed() < std::time::Duration::from_secs(2));
}
