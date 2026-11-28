//! xj-to9.76: compiled Flat32 Machine blocks run MOVS, STOS and LODS, with
//! and without REP, as the one instruction of a string singleton. The
//! interpreter runs a REP one element per turn (SDM Vol 2B REP: the
//! iterations are interruptible, with ESI, EDI and ECX updated each time),
//! each a step that retires nothing until the last; compiled code takes as
//! many elements as the turn's budget allows and reports their steps.
//!
//! Each program runs on two machines in lockstep at every `run_steps` call:
//! the reference interprets, the subject compiles. After every call the
//! full state (CR2 included), the step result, the retired count, the TLB
//! and the RAM must agree. The programs cover every element size, both
//! directions, counts 0, 1 and several pages, overlapping moves either way,
//! sources in ROM, pages the view does not hold, a device page, the 4 GiB
//! end, a store into code that patches the next instruction (directly, and
//! paged through a second linear mapping), and #PF at a page crossing from
//! a not-present, supervisor or read-only page, paged at CPL 0 and CPL 3.
#[path = "../support/descriptor_fixture.rs"]
#[allow(dead_code)]
mod fixture;
use super::machine_j1_lockstep::{
    answer, machine, same, same_memory, Setup, Subject, CODE_ALIAS, MMIO, MODELS, NOT_PRESENT, ROM,
    SPANS, SUPERVISOR, SUPERVISOR_READ_ONLY, USER_READ_ONLY,
};
use super::machine_j34_paged::{PAGED, PAGED_USER};
use iced_x86::code_asm::*;
use x86jit_core::{
    CpuModel, Exit, MachineJitCounters, MachineJitMode, StepOptions, StepStop, Vcpu, Vm,
};
use x86jit_cranelift::JitBackend;

const UNPAGED: Setup = Setup {
    paged: false,
    ..PAGED
};

const SUBJECTS: [Subject; 4] = [
    Subject::Mode(MachineJitMode::Forced),
    Subject::Mode(MachineJitMode::Delayed(1)),
    Subject::Mode(MachineJitMode::Scripted(7)),
    Subject::Background(1),
];

fn asm(build: impl Fn(&mut CodeAssembler)) -> Vec<u8> {
    let mut a = CodeAssembler::new(32).unwrap();
    build(&mut a);
    a.assemble(0x1000).unwrap()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Movs,
    Stos,
    Lods,
}

/// One string instruction of `kind` and `elem` bytes, REP or not.
fn string(a: &mut CodeAssembler, kind: Kind, elem: u8, rep: bool) {
    let a = if rep { a.rep() } else { a };
    match (kind, elem) {
        (Kind::Movs, 1) => a.movsb(),
        (Kind::Movs, 2) => a.movsw(),
        (Kind::Movs, _) => a.movsd(),
        (Kind::Stos, 1) => a.stosb(),
        (Kind::Stos, 2) => a.stosw(),
        (Kind::Stos, _) => a.stosd(),
        (Kind::Lods, 1) => a.lodsb(),
        (Kind::Lods, 2) => a.lodsw(),
        (Kind::Lods, _) => a.lodsd(),
    }
    .unwrap();
}

/// `(ESI, EDI, ECX)` cases for one kind, size and direction: counts 0, 1,
/// 2 and 6 inside a page, runs over several pages (the destination in the
/// pages from 10000h, the source there or in ROM), moves whose source and
/// destination overlap by less than an element, by one element and by
/// several, in both directions, and a run from the RAM before the device
/// page into it, which the interpreter completes with an exit per element.
fn cases(kind: Kind, elem: u8, back: bool) -> Vec<(u32, u32, u32)> {
    let e = u32::from(elem);
    // A start that leaves `n` elements' room in the string's direction.
    let at = |base: u32, n: u32| if back { base + n * e } else { base };
    let mut cases = vec![
        (at(0x6100, 2), at(0x7100, 2), 0),
        (at(0x6100, 2), at(0x7100, 2), 1),
        (at(0x6103, 3), at(0x7105, 3), 2),
        (at(0x6200, 8), at(0x7300, 8), 6),
        // Several pages, unaligned to the element.
        (at(0x10001, 9000 / e), at(0x14003, 9000 / e), 9000 / e),
        (
            at(ROM as u32 + 0x10, 400 / e),
            at(0x18000, 400 / e),
            400 / e,
        ),
        // The destination ahead of the source by one byte, one element and
        // three elements, in the string's direction; and behind it.
        (0x6800, if back { 0x67ff } else { 0x6801 }, 40),
        (0x6800, if back { 0x6800 - e } else { 0x6800 + e }, 40),
        (
            0x6800,
            if back { 0x6800 - 3 * e } else { 0x6800 + 3 * e },
            40,
        ),
        (0x6800, if back { 0x6801 } else { 0x67ff }, 40),
        (0x6800, 0x6800, 9),
    ];
    if kind != Kind::Lods {
        // Into the device page, and across the end of the page before it.
        let n = 6;
        let edge = if back {
            MMIO as u32 + 2 * e
        } else {
            MMIO as u32 - 3 * e
        };
        cases.push((0x6000, edge, n));
    }
    if kind != Kind::Stos {
        cases.push((MMIO as u32 + 4, 0x7800, 3));
    }
    cases
}

/// Every case of `cases` in turn, then HLT. Each case loads ESI, EDI and
/// ECX, sets DF and runs the string; EAX seeds a STOS. A string without
/// REP runs twice per case.
fn program(kind: Kind, elem: u8, back: bool, rep: bool) -> Vec<u8> {
    asm(|a| {
        a.mov(eax, 0x8765_4321u32).unwrap();
        for (source, target, count) in cases(kind, elem, back) {
            a.mov(esi, source).unwrap();
            a.mov(edi, target).unwrap();
            a.mov(ecx, count).unwrap();
            if back {
                a.std().unwrap();
            } else {
                a.cld().unwrap();
            }
            string(a, kind, elem, rep);
            if !rep {
                string(a, kind, elem, rep);
            }
            a.add(eax, 0x0101_0101).unwrap();
        }
        a.cld().unwrap();
        a.hlt().unwrap();
    })
}

/// Run both machines with this budget schedule and options until the
/// program ends, comparing every call; the subject's counters and its last
/// stop.
#[allow(clippy::too_many_arguments)]
fn lockstep(
    model: CpuModel,
    code: &[u8],
    subject: Subject,
    setup: Setup,
    tweak: &dyn Fn(&Vm, &mut Vcpu),
    options: StepOptions,
    budgets: &mut dyn FnMut(usize) -> u64,
    what: &str,
) -> (MachineJitCounters, StepStop) {
    let (bvm, mut b) = machine(
        JitBackend::new(),
        model,
        code,
        Subject::Mode(MachineJitMode::Off),
        setup,
        5,
    );
    tweak(&bvm, &mut b);
    let (avm, mut a) = machine(JitBackend::new(), model, code, subject, setup, 5);
    tweak(&avm, &mut a);
    for call in 0..200_000 {
        let budget = budgets(call);
        let ar = a.run_steps(&avm, budget, options).unwrap();
        let br = b.run_steps(&bvm, budget, options).unwrap();
        let at = format!("{what} call {call} budget {budget}");
        assert_eq!(format!("{ar:?}"), format!("{br:?}"), "{at}");
        same(&a, &b, &at);
        same_memory(&avm, &bvm, &[(0x1000, 0x3000), (0x6000, 0x9000)], &at);
        let go = match ar.stop() {
            StepStop::IrqReady => true,
            stop => answer(&mut a, stop),
        };
        if go {
            answer(&mut b, br.stop());
        }
        same(&a, &b, &at);
        if !go {
            same_memory(&avm, &bvm, &SPANS, what);
            return (a.machine_jit_counters_for_test(), ar.into_stop());
        }
    }
    panic!("{what}: the program did not end");
}

fn plain(_: &Vm, _: &mut Vcpu) {}

/// Distinct bytes in the data pages and the pages from 10000h, so an
/// overlapping move's result shows its element order.
fn pattern(vm: &Vm, _: &mut Vcpu) {
    for (start, end) in [(0x6000u64, MMIO), (0x10000, 0x20000)] {
        let bytes: Vec<u8> = (start..end).map(|i| (i * 37 + i / 251) as u8).collect();
        vm.write_bytes(start, &bytes).unwrap();
    }
}

fn add(sum: &mut MachineJitCounters, c: MachineJitCounters) {
    sum.string_steps += c.string_steps;
    sum.compiled_retired += c.compiled_retired;
    sum.helper_defers += c.helper_defers;
    for (s, c) in sum.defer_causes.iter_mut().zip(c.defer_causes) {
        *s += c;
    }
}

fn cause(name: &str) -> usize {
    MachineJitCounters::DEFER_CAUSE_NAMES
        .iter()
        .position(|n| *n == name)
        .unwrap()
}

/// Every kind, size and direction, REP and not, unpaged and paged at CPL 0
/// and CPL 3, in every compiled mode, at several constant budgets.
#[test]
fn strings_equal_the_interpreter_at_every_call() {
    let mut sum = MachineJitCounters::default();
    for kind in [Kind::Movs, Kind::Stos, Kind::Lods] {
        for elem in [1, 2, 4] {
            for back in [false, true] {
                for rep in [true, false] {
                    let code = program(kind, elem, back, rep);
                    for (name, setup) in [
                        ("unpaged", UNPAGED),
                        ("paged", PAGED),
                        ("paged-cpl3", PAGED_USER),
                    ] {
                        for subject in SUBJECTS {
                            for budget in [2u64, 7, 64, 100_000] {
                                let what = format!(
                                    "{kind:?} {elem} back={back} rep={rep} {name} \
                                     {subject:?} budget={budget}"
                                );
                                let (c, stop) = lockstep(
                                    CpuModel::I80386,
                                    &code,
                                    subject,
                                    setup,
                                    &pattern,
                                    StepOptions::default(),
                                    &mut |_| budget,
                                    &what,
                                );
                                // HLT at CPL 3 is #GP(0) (SDM Vol 2A HLT).
                                assert!(
                                    matches!(
                                        stop,
                                        StepStop::Exit(
                                            Exit::Hlt | Exit::Exception { vector: 13, .. }
                                        )
                                    ),
                                    "{what}: {stop:?}"
                                );
                                if subject == Subject::Mode(MachineJitMode::Forced) {
                                    add(&mut sum, c);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    assert!(sum.string_steps > 100_000, "{sum:?}");
    for name in ["tlb miss", "clean write", "page crossing", "device or hole"] {
        assert!(sum.defer_causes[cause(name)] > 0, "{name}: {sum:?}");
    }
}

/// A short REP stopped at every element boundary: each budget from 1 to
/// past the count, and the budget changing each call, with and without
/// `stop_when_irq_ready` (IF = 0, so blocks run whole) and the 486.
#[test]
fn a_short_string_stops_at_every_element_boundary() {
    for model in MODELS {
        for kind in [Kind::Movs, Kind::Stos, Kind::Lods] {
            for back in [false, true] {
                let code = asm(|a| {
                    for count in [5u32, 0, 3] {
                        a.mov(esi, if back { 0x6040u32 } else { 0x6000 }).unwrap();
                        a.mov(edi, if back { 0x7044u32 } else { 0x7004 }).unwrap();
                        a.mov(ecx, count).unwrap();
                        if back {
                            a.std().unwrap();
                        } else {
                            a.cld().unwrap();
                        }
                        string(a, kind, 4, true);
                        a.inc(ebx).unwrap();
                    }
                    a.hlt().unwrap();
                });
                for setup in [UNPAGED, PAGED] {
                    for subject in [
                        Subject::Mode(MachineJitMode::Forced),
                        Subject::Mode(MachineJitMode::Scripted(7)),
                    ] {
                        for ready in [false, true] {
                            let options = StepOptions::default().with_stop_when_irq_ready(ready);
                            for budget in 1u64..=8 {
                                let what = format!(
                                    "{model:?} {kind:?} back={back} paged={} {subject:?} \
                                     ready={ready} budget={budget}",
                                    setup.paged
                                );
                                let (c, _) = lockstep(
                                    model,
                                    &code,
                                    subject,
                                    setup,
                                    &pattern,
                                    options,
                                    &mut |_| budget,
                                    &what,
                                );
                                if subject == Subject::Mode(MachineJitMode::Forced) && budget >= 2 {
                                    assert!(c.string_steps > 0, "{what}: {c:?}");
                                }
                            }
                            let what = format!("{model:?} {kind:?} back={back} varying");
                            lockstep(
                                model,
                                &code,
                                subject,
                                setup,
                                &pattern,
                                options,
                                &mut |call| 1 + (call as u64 * 7) % 5,
                                &what,
                            );
                        }
                    }
                }
            }
        }
    }
}

/// #PF inside a string (SDM Vol 3A §7.15, Event 14, p. 7-47): the elements
/// before the faulting page complete, and the first element in a
/// not-present page, a supervisor page read at CPL 3 or a read-only page
/// written with WP set raises #PF with CR2 at its address and ESI, EDI and
/// ECX naming it, whichever direction the string crosses into it. A write
/// at CPL 3 to a user read-only page faults at the first element. Unpaged,
/// a move past the end of RAM ends at the unmapped exit, and one across
/// the 4 GiB end raises #GP.
#[test]
fn a_fault_inside_a_string_lands_at_its_element() {
    let faulting = |page: u64, back: bool, read: bool, elem: u8| {
        asm(move |a| {
            let e = u32::from(elem);
            let start = if back {
                page as u32 + 0x1000 + 3 * e
            } else {
                page as u32 - 3 * e - 1
            };
            let other = if back { 0x7800u32 } else { 0x7000 };
            if read {
                a.mov(esi, start).unwrap();
                a.mov(edi, other).unwrap();
            } else {
                a.mov(esi, other - 0x1000).unwrap();
                a.mov(edi, start).unwrap();
            }
            a.mov(ecx, 40u32).unwrap();
            if back {
                a.std().unwrap();
            } else {
                a.cld().unwrap();
            }
            string(a, Kind::Movs, elem, true);
            a.cld().unwrap();
            a.hlt().unwrap();
        })
    };
    let wp = Setup { wp: true, ..PAGED };
    for model in MODELS {
        for elem in [1, 2, 4] {
            for subject in SUBJECTS {
                // (page, DF, read, setup, faults); the page the string
                // starts in is an ordinary one.
                let mut runs = vec![
                    (NOT_PRESENT, false, false, PAGED, true),
                    (NOT_PRESENT, false, true, PAGED, true),
                    (NOT_PRESENT, false, false, PAGED_USER, true),
                    (NOT_PRESENT, true, false, PAGED, true),
                    (SUPERVISOR, true, true, PAGED_USER, true),
                    (SUPERVISOR_READ_ONLY, true, false, PAGED, false),
                ];
                if model != CpuModel::I80386 {
                    runs.push((SUPERVISOR_READ_ONLY, true, false, wp, true));
                }
                for (page, back, read, setup, faults) in runs {
                    for budget in [2u64, 5, 100_000] {
                        let what = format!(
                            "{model:?} {elem} page {page:#x} back={back} read={read} user={} \
                             wp={} {subject:?} budget={budget}",
                            setup.user, setup.wp
                        );
                        let (c, stop) = lockstep(
                            model,
                            &faulting(page, back, read, elem),
                            subject,
                            setup,
                            &plain,
                            StepOptions::default(),
                            &mut |_| budget,
                            &what,
                        );
                        if subject == Subject::Mode(MachineJitMode::Forced) {
                            assert!(c.string_steps > 0, "{what}: {c:?}");
                        }
                        assert_eq!(
                            matches!(stop, StepStop::Exit(Exit::Exception { vector: 14, .. })),
                            faults,
                            "{what}: {stop:?}"
                        );
                    }
                }
                let user_write = asm(|a| {
                    a.mov(esi, 0x6000u32).unwrap();
                    a.mov(edi, USER_READ_ONLY as u32 + 8).unwrap();
                    a.mov(ecx, 40u32).unwrap();
                    string(a, Kind::Movs, elem, true);
                    a.hlt().unwrap();
                });
                let (_, stop) = lockstep(
                    model,
                    &user_write,
                    subject,
                    PAGED_USER,
                    &plain,
                    StepOptions::default(),
                    &mut |_| 7,
                    "user write",
                );
                assert!(
                    matches!(stop, StepStop::Exit(Exit::Exception { vector: 14, .. })),
                    "{stop:?}"
                );
            }
        }
    }
    let ends = [
        asm(|a| {
            a.mov(esi, 0x6000u32).unwrap();
            a.mov(edi, 0x11_ff00u32).unwrap();
            a.mov(ecx, 0x100u32).unwrap();
            a.rep().movsd().unwrap();
            a.hlt().unwrap();
        }),
        asm(|a| {
            a.mov(eax, 7u32).unwrap();
            a.mov(edi, 0xffff_fff2u32).unwrap();
            a.mov(ecx, 8u32).unwrap();
            a.rep().stosd().unwrap();
            a.hlt().unwrap();
        }),
    ];
    for code in &ends {
        for subject in SUBJECTS {
            for budget in [2u64, 100_000] {
                let what = format!("end {subject:?} budget={budget}");
                let (_, stop) = lockstep(
                    CpuModel::I80386,
                    code,
                    subject,
                    UNPAGED,
                    &plain,
                    StepOptions::default(),
                    &mut |_| budget,
                    &what,
                );
                assert!(
                    matches!(
                        stop,
                        StepStop::Exit(Exit::UnmappedMemory { .. } | Exit::Exception { .. })
                    ),
                    "{what}: {stop:?}"
                );
            }
        }
    }
}

/// A store into code mid-string (SDM Vol 3A §14.6). A loop runs eight INC
/// EAX, then a REP MOVSB copies NOPs over them, directly and, paged, through
/// the second linear mapping of the code page, and the loop runs them again
/// patched. A REP STOSB then writes a NOP over its own REP prefix: the
/// string ends after that element, and the next turn fetches the NOP and a
/// STOSB without REP. A REP STOSD fills code-page bytes no instruction
/// holds, and watched data pages see every store.
#[test]
fn a_string_that_writes_code_ends_at_that_element() {
    let patch = |alias: bool| {
        let build = |target: u32, own: u32| {
            asm(move |a| {
                let mut top = a.create_label();
                let mut done = a.create_label();
                a.mov(ebp, 2u32).unwrap();
                a.mov(eax, 0u32).unwrap();
                a.set_label(&mut top).unwrap();
                for _ in 0..8 {
                    a.inc(eax).unwrap();
                }
                a.dec(ebp).unwrap();
                a.jz(done).unwrap();
                a.mov(esi, 0x6000u32).unwrap();
                a.mov(edi, target).unwrap();
                a.mov(ecx, 8u32).unwrap();
                a.cld().unwrap();
                a.rep().movsb().unwrap();
                a.jmp(top).unwrap();
                a.set_label(&mut done).unwrap();
                a.mov(edi, 0x1c00u32).unwrap();
                a.mov(ecx, 0x100u32).unwrap();
                a.rep().stosd().unwrap();
                a.mov(esi, 0x6000u32).unwrap();
                a.mov(edi, 0x7000u32).unwrap();
                a.mov(ecx, 0x400u32).unwrap();
                a.rep().movsd().unwrap();
                a.mov(eax, 0x9090_9090u32).unwrap();
                a.mov(edi, own).unwrap();
                a.mov(ecx, 4u32).unwrap();
                a.cld().unwrap();
                // REP STOSB, INC EBX twice, HLT: five bytes.
                a.rep().stosb().unwrap();
                a.inc(ebx).unwrap();
                a.inc(ebx).unwrap();
                a.hlt().unwrap();
            })
        };
        // The loop's body follows MOV EBP and MOV EAX (ten bytes).
        let target = 0x100a + if alias { CODE_ALIAS as u32 - 0x1000 } else { 0 };
        let own = 0x1000 + build(target, 0).len() as u32 - 5;
        let code = build(target, own);
        assert_eq!(code[(own - 0x1000) as usize], 0xf3);
        assert_eq!(code[0xa], 0x40, "INC EAX at the loop's start");
        code
    };
    let nops = |vm: &Vm, _: &mut Vcpu| vm.write_bytes(0x6000, &[0x90; 8]).unwrap();
    for model in MODELS {
        for (alias, setup) in [
            (false, UNPAGED),
            (false, PAGED),
            (true, PAGED),
            (
                false,
                Setup {
                    watch: true,
                    ..UNPAGED
                },
            ),
            (
                true,
                Setup {
                    watch: true,
                    ..PAGED
                },
            ),
        ] {
            for subject in SUBJECTS {
                for budget in [2u64, 3, 7, 100_000] {
                    let what = format!(
                        "{model:?} alias={alias} paged={} watch={} {subject:?} budget={budget}",
                        setup.paged, setup.watch
                    );
                    let (c, stop) = lockstep(
                        model,
                        &patch(alias),
                        subject,
                        setup,
                        &nops,
                        StepOptions::default(),
                        &mut |_| budget,
                        &what,
                    );
                    assert!(matches!(stop, StepStop::Exit(Exit::Hlt)), "{what}");
                    if subject == Subject::Mode(MachineJitMode::Forced) {
                        assert!(c.string_steps > 0, "{what}: {c:?}");
                    }
                }
            }
        }
    }
}

/// The strings run compiled: a page-sized REP MOVSD and REP STOSB complete
/// in one turn each, a step per element; paged, only the first touch of a
/// page the TLB does not hold runs an element interpreted.
#[test]
fn a_rep_string_runs_compiled() {
    let code = asm(|a| {
        let mut top = a.create_label();
        a.mov(ebp, 50u32).unwrap();
        a.set_label(&mut top).unwrap();
        a.mov(esi, 0x10000u32).unwrap();
        a.mov(edi, 0x20000u32).unwrap();
        a.mov(ecx, 0x400u32).unwrap();
        a.rep().movsd().unwrap();
        a.mov(edi, 0x40000u32).unwrap();
        a.mov(ecx, 0x1000u32).unwrap();
        a.rep().stosb().unwrap();
        a.dec(ebp).unwrap();
        a.jne(top).unwrap();
        a.hlt().unwrap();
    });
    for (name, setup) in [("unpaged", UNPAGED), ("paged", PAGED)] {
        let (c, stop) = lockstep(
            CpuModel::I80386,
            &code,
            Subject::Mode(MachineJitMode::Forced),
            setup,
            &plain,
            StepOptions::default(),
            &mut |_| 1_000_000,
            name,
        );
        assert!(matches!(stop, StepStop::Exit(Exit::Hlt)), "{name}");
        // Each deferred element is one interpreted step.
        assert_eq!(
            c.string_steps + c.helper_defers,
            50 * (0x400 + 0x1000),
            "{name}: {c:?}"
        );
        assert!(c.helper_defers <= 8, "{name}: {c:?}");
        let string = MachineJitCounters::CHAIN_END_NAMES
            .iter()
            .position(|n| *n == "string")
            .unwrap();
        assert!(c.chain_ends[string] >= 100, "{name}: {c:?}");
    }
}

/// The process's retired host instructions (macOS only, 0 elsewhere).
#[cfg(target_os = "macos")]
fn host_instructions() -> u64 {
    let mut usage = std::mem::MaybeUninit::<libc::rusage_info_v4>::uninit();
    // SAFETY: V4 writes the matching structure, read only after success.
    unsafe {
        if libc::proc_pid_rusage(
            libc::getpid(),
            libc::RUSAGE_INFO_V4,
            usage.as_mut_ptr().cast(),
        ) != 0
        {
            return 0;
        }
        usage.assume_init().ri_instructions
    }
}
#[cfg(not(target_os = "macos"))]
fn host_instructions() -> u64 {
    0
}

/// A REP-heavy loop, measured: the host instructions each element costs
/// interpreted (one turn per element) and compiled, for REP MOVSD, REP
/// STOSD and REP MOVSB of 64 elements and of a page, unpaged and paged.
/// Prints only; meaningful in a release build.
#[test]
fn rep_string_host_instructions_per_element() {
    for (name, setup) in [("unpaged", UNPAGED), ("paged", PAGED)] {
        for (string, count) in [
            ("movsd", 64u32),
            ("movsd", 1024),
            ("stosd", 1024),
            ("movsb", 64),
        ] {
            let code = asm(|a| {
                let mut top = a.create_label();
                a.mov(ebp, 200u32).unwrap();
                a.set_label(&mut top).unwrap();
                a.mov(esi, 0x10000u32).unwrap();
                a.mov(edi, 0x20000u32).unwrap();
                a.mov(ecx, count).unwrap();
                match string {
                    "movsd" => a.rep().movsd(),
                    "stosd" => a.rep().stosd(),
                    _ => a.rep().movsb(),
                }
                .unwrap();
                a.dec(ebp).unwrap();
                a.jne(top).unwrap();
                a.hlt().unwrap();
            });
            let mut costs = Vec::new();
            for subject in [
                Subject::Mode(MachineJitMode::Off),
                Subject::Mode(MachineJitMode::Forced),
            ] {
                let (vm, mut cpu) = machine(
                    JitBackend::new(),
                    CpuModel::I80386,
                    &code,
                    subject,
                    setup,
                    5,
                );
                // Warm: the first iteration compiles and fills the TLB.
                cpu.run_steps(&vm, 2_000, StepOptions::default()).unwrap();
                let before = host_instructions();
                let run = cpu
                    .run_steps(&vm, u64::MAX >> 1, StepOptions::default())
                    .unwrap();
                let host = host_instructions() - before;
                assert!(matches!(run.stop(), StepStop::Exit(Exit::Hlt)));
                costs.push(host as f64 / run.steps() as f64);
            }
            println!(
                "{name} rep {string} x{count}: host instructions per step interpreted {:.1}, compiled {:.1}",
                costs[0], costs[1]
            );
        }
    }
}

/// Two guest views of one shared file, declared a code alias
/// (`Memory::declare_code_alias`), at these addresses.
#[cfg(unix)]
const ALIAS_VIEWS: [u64; 2] = [0x10000, 0x20000];
#[cfg(unix)]
const ALIAS_LEN: usize = 0x40000;

/// A Flat32 CPL-0 machine without paging whose RAM at both `ALIAS_VIEWS`
/// is one 4 KiB shared page, declared to the engine as an alias.
#[cfg(unix)]
fn alias_machine(code: &[u8], mode: MachineJitMode) -> (Vm, Vcpu) {
    use std::os::fd::{AsRawFd, FromRawFd};
    use x86jit_core::{ExceptionDelivery, HostRam, Prot, RegionKind, VmConfig};
    let mut name = std::env::temp_dir()
        .join("x86jit-rep-alias-XXXXXX")
        .into_os_string()
        .into_encoded_bytes();
    name.push(0);
    // SAFETY: mkstemp takes a writable NUL-terminated template; the
    // descriptor moves to File, and unlink removes only its fresh name.
    let file = unsafe {
        let fd = libc::mkstemp(name.as_mut_ptr().cast());
        assert!(fd >= 0);
        assert_eq!(libc::unlink(name.as_ptr().cast()), 0);
        std::fs::File::from_raw_fd(fd)
    };
    file.set_len(0x1000).unwrap();
    // SAFETY: a fresh anonymous reservation; MAP_FIXED replaces only its
    // pages at the views with the shared file.
    let ptr = unsafe {
        let ptr = libc::mmap(
            std::ptr::null_mut(),
            ALIAS_LEN,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANON,
            -1,
            0,
        );
        assert_ne!(ptr, libc::MAP_FAILED);
        for view in ALIAS_VIEWS {
            let at = ptr.cast::<u8>().add(view as usize).cast();
            assert_eq!(
                libc::mmap(
                    at,
                    0x1000,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_SHARED | libc::MAP_FIXED,
                    file.as_raw_fd(),
                    0,
                ),
                at
            );
        }
        ptr.cast::<u8>()
    };
    let ram = HostRam {
        ptr,
        len: ALIAS_LEN,
        guest_base: 0,
        dtor: Box::new(|ptr, len| {
            // SAFETY: the reservation above, including its views.
            assert_eq!(unsafe { libc::munmap(ptr.cast(), len) }, 0);
        }),
        protect: None,
    };
    let mut vm = Vm::with_backend_host_ram(
        VmConfig::reserved(ALIAS_LEN as u64),
        Box::new(JitBackend::new()),
        ram,
    )
    .unwrap();
    vm.map(0, ALIAS_LEN, Prot::RWX, RegionKind::Ram).unwrap();
    vm.mem
        .declare_code_alias(ALIAS_VIEWS[0], ALIAS_VIEWS[1], 0x1000)
        .unwrap();
    vm.set_cpu_model(CpuModel::I80386);
    vm.set_exception_delivery(ExceptionDelivery::Outward);
    vm.set_machine_jit_for_test(mode);
    vm.write_bytes(0x1000, code).unwrap();
    let bytes: Vec<u8> = (0..0x1000u32).map(|i| (i * 37 + 11) as u8).collect();
    vm.write_bytes(ALIAS_VIEWS[0], &bytes).unwrap();
    fixture::descriptor(&vm, 0x2008, 0, u32::MAX, 0xc09b);
    fixture::descriptor(&vm, 0x2010, 0, u32::MAX, 0xc093);
    let mut cpu = vm.new_vcpu();
    cpu.cpu.rip = 0x1000;
    cpu.cpu.legacy.cr0 = 1;
    cpu.cpu.legacy.gdtr.base = 0x2000;
    cpu.cpu.legacy.gdtr.limit = 0x7f;
    for (i, cache) in cpu.cpu.legacy.segments.iter_mut().enumerate() {
        cache.base = 0;
        cache.limit = u32::MAX;
        cache.attributes = if i == 0 { 0x409b } else { 0x4093 };
    }
    cpu.cpu.cs = 8;
    for selector in [
        &mut cpu.cpu.ds,
        &mut cpu.cpu.es,
        &mut cpu.cpu.ss,
        &mut cpu.cpu.fs,
        &mut cpu.cpu.gs,
    ] {
        *selector = 16;
    }
    cpu.cpu.gpr[4] = 0x8000;
    (vm, cpu)
}

/// A move between two views of one storage overlaps there although the
/// host addresses do not (`Memory::declare_code_alias`): the destination
/// one byte, or two, ahead of the source in the string's direction repeats
/// the elements as the interpreter's iterations do, forward and backward.
#[cfg(unix)]
#[test]
fn a_move_between_aliased_views_repeats_as_its_iterations_do() {
    let [a, b] = ALIAS_VIEWS.map(|view| view as u32);
    let code = asm(|asm| {
        for (source, target, count, elem, back) in [
            (a, b + 1, 16u32, 1u8, false),
            (b + 0x100, a + 0x102, 16, 4, false),
            (a + 0x2ff, b + 0x2fe, 16, 1, true),
            (b + 0x400, a + 0x3fe, 12, 2, true),
        ] {
            asm.mov(esi, source).unwrap();
            asm.mov(edi, target).unwrap();
            asm.mov(ecx, count).unwrap();
            if back {
                asm.std().unwrap();
            } else {
                asm.cld().unwrap();
            }
            string(asm, Kind::Movs, elem, true);
        }
        asm.cld().unwrap();
        asm.hlt().unwrap();
    });
    let (bvm, mut b) = alias_machine(&code, MachineJitMode::Off);
    let (avm, mut a) = alias_machine(&code, MachineJitMode::Forced);
    for budget in [2u64, 7, 100_000] {
        let br = b.run_steps(&bvm, budget, StepOptions::default()).unwrap();
        let ar = a.run_steps(&avm, budget, StepOptions::default()).unwrap();
        let at = format!("budget {budget}");
        assert_eq!(format!("{ar:?}"), format!("{br:?}"), "{at}");
        same(&a, &b, &at);
        same_memory(&avm, &bvm, &[(0, ALIAS_LEN as u64)], &at);
        if matches!(br.stop(), StepStop::Exit(Exit::Hlt)) {
            break;
        }
    }
    let mut bytes = [0u8; 2];
    bvm.read_bytes(ALIAS_VIEWS[1], &mut bytes).unwrap();
    // The first byte, copied onward through the alias.
    assert_eq!(bytes, [11, 11]);
    assert!(a.machine_jit_counters_for_test().string_steps > 0);
}
