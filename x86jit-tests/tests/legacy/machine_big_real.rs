//! Decision-34 §10 (J5e): compiled unpaged Checked blocks, big real mode and
//! unpaged V86, against the interpreter in lockstep at every
//! `run_steps_with_devices` call. The reference interprets the Checked
//! multi-instruction blocks of xj-to9.103; the subject compiles them with the
//! Cranelift backend at their first execution (Forced), a few turns later
//! (Delayed) or in the background, with chains on and off. After every call
//! the stop, the steps, the full state (selectors and segment caches
//! included), the retired count and the device transcript (every request
//! with its positions) must agree, and the RAM at the end.
//!
//! The programs are the Checked ones of `legacy_checked_blocks` (a
//! firmware-style timer loop whose IN and OUT a device serves inside the
//! block; ports, MMIO, ES reloads, a store into the running block's next
//! instruction and CLI/STI windows; a firmware's unreal-mode entry: CR0.PE
//! set, FS loaded with a 4 GiB data descriptor, PE cleared, accesses above
//! 1 MiB with A20 switched through a port), and these: operands at every
//! offset around a retained data limit, and past FFFFFFFFh with the linear
//! address wrapping mod 2^32 (#GP); pushes, pops, CALL and RET around SP = 0
//! and FFFFh and an SS limit below FFFFh (#SS); a taken Jcc and LOOP whose
//! target lies past the CS limit (#GP, LOOP's count not written); and a
//! routine on another page whose bytes the loop rewrites (CS = 1000h, base
//! 10000h). Sources: SDM Vol 3A §§12.9.1-12.9.2 and decision-20 (a
//! real-mode reload keeps the cached limit); SDM Vol 3B §23.1.1 and 80386
//! PRM §14.6 Table 14-1 p. 14-5 (the whole-operand limit, #GP and #SS in
//! real mode); 80386 PRM §15.1.2 p. 15-2 (the V86 64 KiB bound).
use super::legacy_checked_blocks::{
    assemble, firmware_program, live, machine_on, mixed_program, protected_program,
    real286_program, schedule, timer_program, Env, Recorder, BUDGETS, CODE, CODE_SEGMENT, END,
    MEMORY, MMIO, MODELS,
};
use super::machine_j1_lockstep::{add, Subject};
use iced_x86::code_asm::{
    al, ax, bx, byte_ptr, cx, di, ds, dword_ptr, dx, ebx, edi, edx, es, esi, fs, gs, ptr, si,
    word_ptr, CodeAssembler,
};
use x86jit_core::{
    derive_legacy_context, CpuModel, DeviceStop, Exit, MachineJitCounters, MachineJitMode, PortDir,
    SegmentCache, SegmentClass, StepOptions, StepStop, Vcpu, Vm, VmConfig,
};
use x86jit_cranelift::JitBackend;

const MODES: [Subject; 5] = [
    Subject::Mode(MachineJitMode::Forced),
    Subject::Mode(MachineJitMode::Delayed(1)),
    Subject::Mode(MachineJitMode::Delayed(3)),
    Subject::Background(1),
    Subject::Background(3),
];

/// How a lockstep run is set up beyond its program.
#[derive(Clone, Copy)]
struct Run {
    subject: Subject,
    chain_off: bool,
    a20_off: bool,
    /// A state change both machines take before the first call.
    tweak: fn(&mut Vcpu, u64),
    /// The tweak's argument.
    arg: u64,
}

const PLAIN: Run = Run {
    subject: Subject::Mode(MachineJitMode::Forced),
    chain_off: false,
    a20_off: false,
    tweak: |_, _| {},
    arg: 0,
};

/// The reference (interpreted) and the subject (compiling) machines.
fn pair(
    model: CpuModel,
    env: Env,
    program: &[(u64, Vec<u8>)],
    loops: u32,
    run: Run,
) -> ((Vm, Vcpu), (Vm, Vcpu)) {
    let reference = machine_on(
        Vm::new(VmConfig::flat(MEMORY)),
        model,
        env,
        program,
        loops,
        true,
    );
    let mut vm = Vm::with_backend(VmConfig::flat(MEMORY), Box::new(JitBackend::new()));
    match run.subject {
        Subject::Mode(mode) => vm.set_machine_jit_for_test(mode),
        Subject::Background(t1) => {
            vm.set_machine_jit_for_test(MachineJitMode::Off);
            vm.set_tier_up_after(Some(t1));
            vm.set_tier_up_background(true);
        }
    }
    if run.chain_off {
        vm.set_machine_chains_for_test(false);
    }
    let mut subject = machine_on(vm, model, env, program, loops, true);
    let mut reference = reference;
    for cpu in [&mut reference.1, &mut subject.1] {
        if run.a20_off {
            cpu.set_a20_enabled(false);
        }
        (run.tweak)(cpu, run.arg);
    }
    (reference, subject)
}

/// What a lockstep run met besides the subject's counters.
#[derive(Default, Debug)]
struct Seen {
    /// Faults that ended a run: (vector, count).
    faults: std::collections::BTreeMap<u8, u64>,
    /// Port requests the subject's handler answered.
    ports: u64,
    ended: bool,
}

/// Run both machines with these budgets until the program's final OUT, or a
/// #GP or #SS of a big-real program (Outward delivery); a V86 #GP is the
/// monitor's to emulate (IN reads FFh, the rest is skipped). Returns the
/// subject's counters.
#[allow(clippy::too_many_arguments)]
fn lockstep(
    model: CpuModel,
    env: Env,
    (program, patch): (&[(u64, Vec<u8>)], u64),
    loops: u32,
    run: Run,
    budgets: &mut dyn FnMut(usize) -> u64,
    what: &str,
    seen: &mut Seen,
) -> MachineJitCounters {
    let ((bvm, mut b), (avm, mut a)) = pair(model, env, program, loops, run);
    let recorder = || Recorder {
        patch,
        ..Recorder::default()
    };
    let (mut subject, mut reference) = (recorder(), recorder());
    let same_ram = |what: &str| {
        for (start, end) in [(0, MMIO), (MMIO + 0x1000, MEMORY)] {
            let mut am = vec![0; (end - start) as usize];
            let mut bm = am.clone();
            avm.read_bytes(start, &mut am).unwrap();
            bvm.read_bytes(start, &mut bm).unwrap();
            assert!(am == bm, "{what}: RAM differs in {start:#x}..{end:#x}");
        }
    };
    for call in 0..1_000_000 {
        let budget = budgets(call);
        let what = format!("{what} call {call} budget {budget}");
        let ar = a
            .run_steps_with_devices(&avm, budget, StepOptions::default(), Some(&mut subject))
            .unwrap();
        let br = b
            .run_steps_with_devices(&bvm, budget, StepOptions::default(), Some(&mut reference))
            .unwrap();
        assert_eq!(
            format!("{:?}", ar.stop()),
            format!("{:?}", br.stop()),
            "{what}"
        );
        assert_eq!(ar.steps(), br.steps(), "{what}");
        assert_eq!(live(&a.cpu), live(&b.cpu), "{what}");
        assert_eq!(a.retired_instructions(), b.retired_instructions(), "{what}");
        assert!(
            subject.requests == reference.requests,
            "{what}: device transcripts differ at {:?}",
            subject
                .requests
                .iter()
                .zip(&reference.requests)
                .find(|(x, y)| x != y)
                .or_else(|| {
                    let n = subject.requests.len().min(reference.requests.len());
                    subject.requests.get(n).zip(reference.requests.get(n))
                })
        );
        if call % 64 == 0 {
            same_ram(&what);
        }
        match ar.into_stop() {
            StepStop::Exit(Exit::BudgetExhausted) => {}
            StepStop::Exit(Exit::PortIo { port: END, .. }) => {
                same_ram(&what);
                seen.ports += subject.requests.len() as u64;
                seen.ended = true;
                return a.machine_jit_counters_for_test();
            }
            StepStop::Exit(Exit::PortIo { port, dir, .. }) => {
                assert_eq!(port, 0x44, "{what}");
                if dir == PortDir::In {
                    let value = a.retired_instructions() ^ 0x3c;
                    a.complete_port_in(value);
                    b.complete_port_in(value);
                }
            }
            StepStop::Exit(Exit::MmioRead { addr, .. }) => {
                a.complete_mmio_read(addr ^ 0x77);
                b.complete_mmio_read(addr ^ 0x77);
            }
            StepStop::Exit(Exit::MmioWrite { .. }) => {
                a.complete_mmio_write();
                b.complete_mmio_write();
            }
            StepStop::Exit(Exit::Device(DeviceStop::IntrReady)) => {
                subject.intr = false;
                reference.intr = false;
                a.set_intr(false);
                b.set_intr(false);
            }
            StepStop::Exit(Exit::Device(DeviceStop::Fault { .. })) => {
                let value = a.retired_instructions() ^ 0x5a5a;
                assert!(a.complete_device_fault(value), "{what}");
                assert!(b.complete_device_fault(value), "{what}");
            }
            StepStop::Exit(Exit::Device(DeviceStop::Deadline { .. }) | Exit::Interrupted) => {}
            StepStop::Exit(Exit::Exception { vector, .. })
                if env == Env::BigReal && matches!(vector, 12 | 13) =>
            {
                same_ram(&what);
                *seen.faults.entry(vector).or_default() += 1;
                return a.machine_jit_counters_for_test();
            }
            StepStop::Exit(Exit::Exception { vector: 13, .. }) => {
                let linear = u64::from(a.cpu.legacy.segments[0].base) + a.cpu.rip;
                let mut opcode = [0];
                avm.read_bytes(linear, &mut opcode).unwrap();
                let len = match opcode[0] {
                    0xe4 => 2,
                    0xcd => 2,
                    0xfa | 0xfb | 0x9c | 0x9d => 1,
                    other => panic!("{what}: #GP at {other:#x}"),
                };
                for cpu in [&mut a, &mut b] {
                    if opcode[0] == 0xe4 {
                        cpu.cpu.gpr[0] |= 0xff;
                    }
                    cpu.cpu.rip += len;
                }
            }
            other => panic!("{what}: {other:?}"),
        }
    }
    panic!("{what}: the program did not end");
}

/// Every mode at these budgets, a mixed schedule, chains off; the counters
/// summed over the Forced runs.
fn sweep(
    model: CpuModel,
    env: Env,
    program: (&[(u64, Vec<u8>)], u64),
    loops: u32,
    base: Run,
    name: &str,
    seen: &mut Seen,
) -> MachineJitCounters {
    let mut forced = MachineJitCounters::default();
    for subject in MODES {
        for budget in BUDGETS {
            let what = format!("{name} {model:?} {env:?} {subject:?} budget {budget}");
            let run = Run { subject, ..base };
            let c = lockstep(
                model,
                env,
                program,
                loops,
                run,
                &mut |_| budget,
                &what,
                seen,
            );
            if subject == Subject::Mode(MachineJitMode::Forced) {
                add(&mut forced, c);
            }
        }
        let what = format!("{name} {model:?} {env:?} {subject:?} mixed");
        let run = Run { subject, ..base };
        lockstep(
            model,
            env,
            program,
            loops,
            run,
            &mut schedule(1),
            &what,
            seen,
        );
    }
    let what = format!("{name} {model:?} {env:?} chains off");
    let run = Run {
        chain_off: true,
        ..base
    };
    lockstep(
        model,
        env,
        program,
        loops,
        run,
        &mut |_| 100_000,
        &what,
        seen,
    );
    forced
}

/// Compiled code ran, chained and completed blocks.
fn ran(c: &MachineJitCounters, what: &str) {
    assert!(c.compiled > 0, "{what}: {c:?}");
    assert!(c.compiled_retired > 100, "{what}: {c:?}");
    assert!(c.chained > 0, "{what}: {c:?}");
    assert!(c.continues > 0, "{what}: {c:?}");
}

/// The firmware-style timer loop, big real and V86 at IOPL 3: the routine's
/// IN and OUT complete in compiled blocks (V86 IN and OUT carry the bitmap
/// test, which stays interpreted), at every budget 1-64.
#[test]
fn compiled_checked_timer_loop_equals_the_interpreter() {
    for model in MODELS {
        for v86 in [false, true] {
            let env = if v86 {
                Env::V86 { iopl: 3 }
            } else {
                Env::BigReal
            };
            let program = timer_program(v86);
            let program = (&program[..], 0);
            let mut seen = Seen::default();
            let name = format!("timer v86={v86}");
            let mut c = sweep(model, env, program, 6, PLAIN, &name, &mut seen);
            for budget in 1..=64u64 {
                let what = format!("{name} {model:?} every budget {budget}");
                add(
                    &mut c,
                    lockstep(
                        model,
                        env,
                        program,
                        2,
                        PLAIN,
                        &mut |_| budget,
                        &what,
                        &mut seen,
                    ),
                );
            }
            ran(&c, &name);
            assert!(seen.ports > 0, "{name}: {seen:?}");
            // A port served in a compiled block completes there: big real
            // runs more compiled instructions than it defers turns.
            if !v86 {
                assert!(c.compiled_retired > 10 * c.helper_defers, "{name}: {c:?}");
            }
        }
    }
}

/// Ports of every outcome, MMIO, ES and FS reloads (inline in compiled
/// blocks since J5b, decision-34 §5), a store into the running block,
/// CLI/STI windows; V86 at IOPL 3 and IOPL 0, whose CLI, STI and INT n are
/// #GP singletons. An inline load never defers.
#[test]
fn compiled_checked_device_outcomes_equal_the_interpreter() {
    for model in MODELS {
        for env in [Env::BigReal, Env::V86 { iopl: 3 }, Env::V86 { iopl: 0 }] {
            let (program, patch) = mixed_program();
            let mut seen = Seen::default();
            let name = format!("mixed {env:?}");
            let c = sweep(model, env, (&program, patch), 8, PLAIN, &name, &mut seen);
            ran(&c, &name);
            let loads: u64 = MachineJitCounters::DEFER_CAUSE_NAMES
                .iter()
                .zip(c.defer_causes)
                .filter(|(name, _)| name.starts_with("load"))
                .map(|(_, n)| n)
                .sum();
            assert_eq!(loads, 0, "{name}: {c:?}");
        }
    }
}

/// The unreal-mode entry (PE set, FS loaded with a 4 GiB descriptor, PE
/// cleared) and loads through FS above 1 MiB, with A20 on and off at the
/// start and switched by the program's port 49h.
#[test]
fn compiled_unreal_entry_and_a20_equal_the_interpreter() {
    let program = firmware_program();
    for model in MODELS {
        for a20_off in [false, true] {
            let mut seen = Seen::default();
            let name = format!("firmware a20_off={a20_off}");
            let base = Run { a20_off, ..PLAIN };
            let c = sweep(
                model,
                Env::BigReal,
                (&program, 0),
                8,
                base,
                &name,
                &mut seen,
            );
            assert!(c.compiled_retired > 100, "{name}: {c:?}");
        }
    }
}

/// `top: <body>; inc esi; dec edi; jnz top; out END, al`.
fn looped(body: impl Fn(&mut CodeAssembler)) -> Vec<(u64, Vec<u8>)> {
    vec![(
        0,
        assemble(0, |a| {
            let mut top = a.create_label();
            a.set_label(&mut top).unwrap();
            body(a);
            a.inc(esi).unwrap();
            a.dec(edi).unwrap();
            a.jne(top).unwrap();
            a.out(END as u32, al).unwrap();
        }),
    )]
}

/// DS's retained limit (`arg` above bit 32) and ESI (below it).
fn limit_tweak(cpu: &mut Vcpu, arg: u64) {
    let (limit, start) = (arg >> 32, arg & 0xffff_ffff);
    let data = &mut cpu.cpu.legacy.segments[1];
    data.limit = limit as u32;
    // The wrap case: base 100000h, so the operand's linear address wraps
    // past 2^32 into low RAM.
    data.base = if limit == 0xffff_ffff { 0x10_0000 } else { 0 };
    cpu.cpu.gpr[6] = start;
}

/// Loads and stores of 1, 2 and 4 bytes at every offset around a data limit
/// (above 1 MiB, with A20 on and off) and around FFFFFFFFh: the first
/// operand past the limit raises #GP(0) at its instruction, after compiled
/// instructions of its block.
#[test]
fn compiled_checked_data_limits_fault_at_every_ordinal() {
    let loads = looped(|a| {
        a.mov(al, byte_ptr(esi)).unwrap();
        a.mov(bx, word_ptr(esi)).unwrap();
        a.mov(edx, dword_ptr(esi)).unwrap();
        a.add(byte_ptr(esi), al).unwrap();
    });
    let stores = looped(|a| {
        a.mov(dword_ptr(esi), edx).unwrap();
        a.add(byte_ptr(esi + 1), al).unwrap();
        a.mov(cx, word_ptr(esi + 2)).unwrap();
    });
    let mut forced = MachineJitCounters::default();
    let mut seen = Seen::default();
    for model in MODELS {
        for (name, program) in [("loads", &loads), ("stores", &stores)] {
            for limit in [0x10_0fffu64, 0xffff_ffff] {
                for k in 0..8u64 {
                    let start = (limit - 12 + k) & 0xffff_ffff;
                    for a20_off in [false, true] {
                        for subject in [MODES[0], MODES[2], MODES[3]] {
                            for budget in [1u64, 3, 1000] {
                                let what = format!(
                                    "{name} {model:?} limit {limit:#x} esi {start:#x} \
                                     a20_off={a20_off} {subject:?} budget {budget}"
                                );
                                let run = Run {
                                    subject,
                                    a20_off,
                                    tweak: limit_tweak,
                                    arg: (limit << 32) | start,
                                    ..PLAIN
                                };
                                let c = lockstep(
                                    model,
                                    Env::BigReal,
                                    (program, 0),
                                    100,
                                    run,
                                    &mut |_| budget,
                                    &what,
                                    &mut seen,
                                );
                                if subject == MODES[0] {
                                    add(&mut forced, c);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    assert!(!seen.ended, "{seen:?}");
    assert_eq!(
        seen.faults.keys().copied().collect::<Vec<_>>(),
        [13],
        "{seen:?}"
    );
    assert!(forced.compiled_retired > 1000, "{forced:?}");
    assert!(forced.helper_defers > 0, "{forced:?}");
    // Suffixes that faulted.
    assert!(forced.suffix[3] > 0, "{forced:?}");
}

/// SP and an SS limit packed in `arg`: the limit above, SP below.
fn stack_tweak(cpu: &mut Vcpu, arg: u64) {
    cpu.cpu.legacy.segments[3].limit = (arg >> 32) as u32;
    cpu.cpu.gpr[4] = arg & 0xffff;
}

/// Pushes, pops, a near CALL and RET around SP = 0 and FFFFh with SS's
/// 64 KiB limit, and around an SS limit of 7FFFh: the first stack operand
/// past the limit raises #SS(0) (80386 PRM §14.6 Table 14-1 p. 14-5).
#[test]
fn compiled_checked_stack_limits_fault_at_every_ordinal() {
    let program = looped(|a| {
        let mut sub = a.create_label();
        let mut over = a.create_label();
        a.push(ax).unwrap();
        a.push(bx).unwrap();
        a.pop(cx).unwrap();
        a.pop(dx).unwrap();
        a.call(sub).unwrap();
        a.jmp(over).unwrap();
        a.set_label(&mut sub).unwrap();
        a.inc(si).unwrap();
        a.ret().unwrap();
        a.set_label(&mut over).unwrap();
    });
    let mut forced = MachineJitCounters::default();
    let mut seen = Seen::default();
    let starts = [
        (
            0xffffu64,
            [0u64, 1, 2, 3, 4, 5, 0xfffd, 0xfffe, 0xffff, 0x8000],
        ),
        (
            0x7fff,
            [
                0x7ffe, 0x7fff, 0x8000, 0x8001, 0x8002, 0x8003, 0x8004, 0x8005, 0x8006, 0x8008,
            ],
        ),
    ];
    for model in MODELS {
        for (limit, sps) in starts {
            for sp in sps {
                for subject in [MODES[0], MODES[1], MODES[3]] {
                    for budget in [1u64, 2, 5, 1000] {
                        let what = format!(
                            "stack {model:?} limit {limit:#x} sp {sp:#x} {subject:?} budget {budget}"
                        );
                        let run = Run {
                            subject,
                            tweak: stack_tweak,
                            arg: (limit << 32) | sp,
                            ..PLAIN
                        };
                        let c = lockstep(
                            model,
                            Env::BigReal,
                            (&program, 0),
                            20,
                            run,
                            &mut |_| budget,
                            &what,
                            &mut seen,
                        );
                        if subject == MODES[0] {
                            add(&mut forced, c);
                        }
                    }
                }
            }
        }
    }
    assert!(seen.ended, "{seen:?}");
    assert_eq!(
        seen.faults.keys().copied().collect::<Vec<_>>(),
        [12],
        "{seen:?}"
    );
    assert!(forced.compiled_retired > 500, "{forced:?}");
    assert!(forced.helper_defers > 0, "{forced:?}");
    assert!(forced.suffix[3] > 0, "{forced:?}");
}

/// CS's retained limit: `arg`, and AX = 0.
fn code_limit_tweak(cpu: &mut Vcpu, arg: u64) {
    cpu.cpu.legacy.segments[0].limit = arg as u32;
    cpu.cpu.gpr[0] = 0;
    cpu.cpu.gpr[3] = 0;
}

/// A taken Jcc and a taken LOOP whose target lies one byte past a retained
/// CS limit raise #GP(0) at the transfer (SDM Vol 2A Jcc and LOOP/LOOPcc,
/// "Operation": the target is checked before LOOP writes its count), after
/// iterations whose transfers stay inside the limit.
#[test]
fn compiled_checked_code_limit_faults_at_the_transfer() {
    // inc ax; cmp ax, 5; je past; mov cx, 1; inc bx; cmp bx, 7; jne L;
    // mov cx, 2; L: loop past; ...; past: hlt.
    let program = |jcc: bool| {
        let code = assemble(0, |a| {
            let mut top = a.create_label();
            let mut past = a.create_label();
            let mut skip = a.create_label();
            a.set_label(&mut top).unwrap();
            a.inc(ax).unwrap();
            a.cmp(ax, if jcc { 5 } else { 0x7fff }).unwrap();
            a.je(past).unwrap();
            a.mov(cx, 1u32).unwrap();
            a.inc(bx).unwrap();
            a.cmp(bx, if jcc { 0x7fff } else { 7 }).unwrap();
            a.jne(skip).unwrap();
            a.mov(cx, 2u32).unwrap();
            a.set_label(&mut skip).unwrap();
            a.loop_(past).unwrap();
            a.dec(edi).unwrap();
            a.jne(top).unwrap();
            a.out(END as u32, al).unwrap();
            a.set_label(&mut past).unwrap();
            a.hlt().unwrap();
        });
        vec![(0, code)]
    };
    let mut forced = MachineJitCounters::default();
    let mut seen = Seen::default();
    for model in MODELS {
        for jcc in [true, false] {
            let program = program(jcc);
            // `past` is the last byte; the limit ends just before it.
            let limit = program[0].1.len() as u64 - 2;
            for subject in MODES {
                for budget in [1u64, 2, 3, 1000] {
                    let what = format!("cs jcc={jcc} {model:?} {subject:?} budget {budget}");
                    let run = Run {
                        subject,
                        tweak: code_limit_tweak,
                        arg: limit,
                        ..PLAIN
                    };
                    let c = lockstep(
                        model,
                        Env::BigReal,
                        (&program, 0),
                        100,
                        run,
                        &mut |_| budget,
                        &what,
                        &mut seen,
                    );
                    if subject == MODES[0] {
                        add(&mut forced, c);
                    }
                }
            }
        }
    }
    assert_eq!(
        seen.faults.get(&13).copied(),
        Some(2 * 2 * 4 * 5),
        "{seen:?}"
    );
    assert!(!seen.ended, "{seen:?}");
    assert!(forced.compiled_retired > 50, "{forced:?}");
    assert!(forced.helper_defers > 0, "{forced:?}");
}

/// Decision-34 §4 (the J5d review's shape, in big real mode): a unit is
/// keyed and tagged at its bus address, the CS base (10000h) plus IP. The
/// loop calls a routine on another page and rewrites its immediate through
/// a CS-override store after each call (real mode checks no rights on it,
/// SDM Vol 3B §23.1.1), so the store drops the routine's unit and the next
/// call runs the patched routine.
#[test]
fn compiled_checked_units_are_keyed_at_their_linear_address() {
    let main = assemble(0, |a| {
        let mut top = a.create_label();
        a.set_label(&mut top).unwrap();
        a.call(0x1000u64).unwrap();
        a.add(byte_ptr(0x1001).cs(), 2).unwrap();
        a.dec(edi).unwrap();
        a.jne(top).unwrap();
        a.out(END as u32, al).unwrap();
    });
    // mov ax, 1; add bx, ax; ret
    let routine = vec![0xb8, 0x01, 0x00, 0x01, 0xc3, 0xc3];
    let program = vec![(0, main), (0x1000, routine)];
    assert_ne!(CODE, 0);
    assert_eq!(u64::from(CODE_SEGMENT) << 4, CODE);
    for model in MODELS {
        for chain_off in [false, true] {
            for subject in MODES {
                let what = format!("smc-far {model:?} {subject:?} chain_off={chain_off}");
                let run = Run {
                    subject,
                    chain_off,
                    ..PLAIN
                };
                let mut seen = Seen::default();
                let c = lockstep(
                    model,
                    Env::BigReal,
                    (&program, 0),
                    12,
                    run,
                    &mut |_| 1000,
                    &what,
                    &mut seen,
                );
                assert!(seen.ended, "{what}");
                if subject == MODES[0] {
                    assert!(c.compiled >= 4, "{what}: {c:?}");
                    assert!(c.compiled_retired > 20, "{what}: {c:?}");
                }
            }
        }
    }
}

/// The 80286's Checked real mode (a LOADALL-style cache) and a Checked
/// protected-mode state compile nothing (decision-23 §8; decision-34 §2:
/// J5e admits the real and V86 regimes of the 80386 and the Intel486).
#[test]
fn other_checked_states_stay_interpreted() {
    let cases = [
        (CpuModel::I80286, Env::Real286, real286_program()),
        (CpuModel::I80386, Env::Protected, protected_program()),
        (CpuModel::I80486Dx, Env::Protected, protected_program()),
    ];
    for (model, env, program) in cases {
        let what = format!("{model:?} {env:?}");
        let mut seen = Seen::default();
        let c = lockstep(
            model,
            env,
            (&program, 0),
            20,
            PLAIN,
            &mut |_| 1000,
            &what,
            &mut seen,
        );
        assert!(seen.ended, "{what}");
        assert_eq!(c.compiled_retired, 0, "{what}: {c:?}");
        assert_eq!(c.entries, 0, "{what}: {c:?}");
    }
}

/// Decision-34 §5 (J5b): the DS, ES, FS and GS loads of a Checked block's
/// loop, by MOV, POP, LDS, LES, LFS and LGS, each followed by operands
/// through the loaded segment; in big real mode also a 32-bit offset past
/// FFFFh through the reloaded DS, which keeps its retained limit.
fn loads_program(v86: bool) -> Vec<(u64, Vec<u8>)> {
    let home = if v86 { 0x9000u32 } else { 0 };
    vec![(
        0,
        assemble(0, |a| {
            let mut top = a.create_label();
            a.mov(cx, 30u32).unwrap();
            a.set_label(&mut top).unwrap();
            a.mov(ax, cx).unwrap();
            a.and(ax, 3).unwrap();
            a.add(ax, 0x9000).unwrap();
            a.mov(ds, ax).unwrap();
            a.add(bx, word_ptr(0x10)).unwrap();
            a.mov(es, ax).unwrap();
            a.mov(word_ptr(0x20).es(), bx).unwrap();
            a.push(ds).unwrap();
            a.pop(fs).unwrap();
            a.add(bx, word_ptr(0x30).fs()).unwrap();
            a.mov(gs, ax).unwrap();
            a.add(bx, word_ptr(0x40).gs()).unwrap();
            a.mov(word_ptr(0x50), 0x60u32).unwrap();
            a.mov(word_ptr(0x52), 0x9001u32).unwrap();
            a.lds(si, ptr(0x50)).unwrap();
            a.add(bx, word_ptr(si)).unwrap();
            a.les(di, ptr(0x50)).unwrap();
            a.lfs(di, ptr(0x50)).unwrap();
            a.lgs(di, ptr(0x50)).unwrap();
            a.add(bx, word_ptr(di).es()).unwrap();
            a.add(bx, word_ptr(di + 2).fs()).unwrap();
            a.add(bx, word_ptr(di + 4).gs()).unwrap();
            if !v86 {
                a.mov(esi, 0x1_2340u32).unwrap();
                a.add(ebx, dword_ptr(esi)).unwrap();
            }
            a.mov(ax, home).unwrap();
            a.mov(ds, ax).unwrap();
            a.mov(es, ax).unwrap();
            a.dec(cx).unwrap();
            a.jne(top).unwrap();
            a.out(END as u32, al).unwrap();
        }),
    )]
}

/// The `RET_MACHINE_BOUNDARY` turns, which a block that completed a load
/// ends with.
fn boundaries(c: &MachineJitCounters) -> u64 {
    let index = MachineJitCounters::CHAIN_END_NAMES
        .iter()
        .position(|n| *n == "boundary")
        .unwrap();
    c.chain_ends[index]
}

/// Decision-34 §5 (J5b): loads inside Checked blocks lower inline, in big
/// real mode as `reload_real` (base = selector << 4, the limit and the
/// attributes retained; SDM Vol 3B §23.1.1, decision-18 §1), in V86 as
/// `reload_virtual8086` (SDM Vol 3B §23.2 p. 23-5; 80386 PRM §15.1.2 pp.
/// 15-2-3): every mode, budget and schedule in lockstep, and the Forced
/// runs complete the loads' blocks in compiled code without a defer.
/// In big real mode also with FS and GS unusable at entry (loaded with a
/// null selector in protected mode): the real-mode reload makes them usable
/// (`reload`).
#[test]
fn compiled_checked_segment_loads_equal_the_interpreter() {
    fn unusable(cpu: &mut Vcpu, _: u64) {
        for cache in &mut cpu.cpu.legacy.segments[4..] {
            cache.unusable = 1;
        }
    }
    for model in MODELS {
        for (env, base) in [
            (Env::BigReal, PLAIN),
            (
                Env::BigReal,
                Run {
                    tweak: unusable,
                    ..PLAIN
                },
            ),
            (Env::V86 { iopl: 3 }, PLAIN),
        ] {
            let program = loads_program(env != Env::BigReal);
            let mut seen = Seen::default();
            let name = format!("loads {env:?}");
            let c = sweep(model, env, (&program, 0), 1, base, &name, &mut seen);
            assert!(seen.ended, "{name}");
            // Eight Forced runs (`BUDGETS`) of 30 iterations; the budgets of
            // one to three steps run no block whole. Every block that holds
            // a load ends its turn, so none chains.
            assert!(c.compiled > 0, "{name} {model:?}: {c:?}");
            assert!(boundaries(&c) > 4 * 30, "{name} {model:?}: {c:?}");
            assert!(c.compiled_retired > 4 * 30 * 20, "{name} {model:?}: {c:?}");
            assert_eq!(c.unconditional_defers, 0, "{name} {model:?}: {c:?}");
            // Only the final OUT, a device's, defers.
            let index = MachineJitCounters::DEFER_CAUSE_NAMES
                .iter()
                .position(|n| *n == "device or hole")
                .unwrap();
            assert_eq!(
                c.helper_defers, c.defer_causes[index],
                "{name} {model:?}: {c:?}"
            );
        }
    }
}

/// Big real mode whose only non-reset cache is DS's base (`Checked`): the
/// block's first load makes every cache reset-style, so the state is Direct
/// after it. The interpreted walk runs the rest of the block's Checked ops
/// and derives the class where the block ends; the compiled block does the
/// same and ends with the context change.
fn ds_base_only(cpu: &mut Vcpu, _: u64) {
    let selectors = [
        cpu.cpu.cs, cpu.cpu.ds, cpu.cpu.es, cpu.cpu.ss, cpu.cpu.fs, cpu.cpu.gs,
    ];
    for (i, selector) in selectors.into_iter().enumerate() {
        cpu.cpu.legacy.segments[i] = SegmentCache {
            base: u32::from(selector) << 4,
            limit: 0xffff,
            attributes: if i == 0 { 0x9b } else { 0x93 },
            ..SegmentCache::default()
        };
    }
    cpu.cpu.legacy.segments[1].base += 0x10;
}

#[test]
fn a_load_that_makes_a_checked_state_direct_equals_the_interpreter() {
    for model in MODELS {
        // The program without the 32-bit offset, which the 64 KiB limits
        // would refuse.
        let program = loads_program(true);
        let mut seen = Seen::default();
        let base = Run {
            tweak: ds_base_only,
            ..PLAIN
        };
        let name = "checked to direct";
        let c = sweep(model, Env::BigReal, (&program, 0), 1, base, name, &mut seen);
        assert!(seen.ended, "{name}");
        assert!(boundaries(&c) > 0, "{name} {model:?}: {c:?}");
        // The state before the first load is Checked, the one after Direct.
        let ((_, mut cpu), _) = pair(model, Env::BigReal, &program, 1, base);
        let context = |cpu: &Vcpu| {
            derive_legacy_context(cpu.legacy_cpu_model().unwrap(), &cpu.cpu)
                .unwrap()
                .segment_class
        };
        assert_eq!(context(&cpu), SegmentClass::Checked);
        cpu.cpu.legacy.segments[1].base = u32::from(cpu.cpu.ds) << 4;
        assert_eq!(context(&cpu), SegmentClass::Direct);
    }
}
