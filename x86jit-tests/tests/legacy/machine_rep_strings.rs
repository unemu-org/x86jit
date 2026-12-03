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
fn string_code_writes(segmented: bool) {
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
    let nops = |vm: &Vm, cpu: &mut Vcpu| {
        vm.write_bytes(0x6000, &[0x90; 8]).unwrap();
        if segmented {
            cpu.cpu.legacy.segments[1].limit = 0x000f_ffff;
        }
    };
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
            if segmented && !setup.paged {
                continue;
            }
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

#[test]
fn a_string_that_writes_code_ends_at_that_element() {
    string_code_writes(false);
}

#[test]
fn a_segmented_string_that_writes_code_ends_at_that_element() {
    string_code_writes(true);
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
        assert!(c.string_entries >= 100, "{name}: {c:?}");
        assert!(c.string_chains >= 90, "{name}: {c:?}");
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
    let mut vm = unsafe {
        // SAFETY: the fixture transfers its live, correctly sized and aligned allocation with a matching destructor; only VM APIs write it thereafter.
        Vm::with_backend_host_ram(
            VmConfig::reserved(ALIAS_LEN as u64),
            Box::new(JitBackend::new()),
            ram,
        )
    }
    .unwrap();
    vm.map(0, ALIAS_LEN, Prot::RWX, RegionKind::Ram).unwrap();
    vm.memory()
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

// SDM Vol 2A §3.3 CMPS/LODS; Vol 2B §4.3 MOVS/STOS/SCAS/REP: address size selects
// indices/count independently of operand size; ES is the fixed destination.
fn paged_string_bytes(
    code_bits: u32,
    address_bits: u32,
    elem: u8,
    kind: u8,
    repeat: u8,
    source: u8,
) -> Vec<u8> {
    let mut bytes = Vec::new();
    if repeat != 0 {
        bytes.push(repeat);
    }
    if address_bits != code_bits {
        bytes.push(0x67);
    }
    if elem != 1 && u32::from(elem) * 8 != code_bits {
        bytes.push(0x66);
    }
    bytes.push(source);
    bytes.push(kind + u8::from(elem != 1));
    bytes
}

fn paged_segment_setup(vm: &Vm, cpu: &mut Vcpu, code_bits: u32) {
    use x86jit_core::legacy::SegmentId;
    if code_bits == 16 {
        cpu.cpu.legacy.segments[SegmentId::Cs as usize].attributes &= !0x4000;
    }
    cpu.cpu.legacy.segments[SegmentId::Ds as usize].base = 0x10000;
    cpu.cpu.legacy.segments[SegmentId::Es as usize].base = 0x20000;
    cpu.cpu.legacy.segments[SegmentId::Fs as usize].base = 0x10000;
    vm.write_bytes(0x10000, &vec![0x11; 0x10000]).unwrap();
    vm.write_bytes(0x20000, &vec![0x11; 0x10000]).unwrap();
}

fn paged_sizes(model: CpuModel, code_bits: u32) {
    for address_bits in [16, 32] {
        for elem in [1, 2, 4] {
            for back in [false, true] {
                for setup in [PAGED, PAGED_USER] {
                    let mut a = CodeAssembler::new(code_bits).unwrap();
                    let mut top = a.create_label();
                    a.mov(ebp, 3u32).unwrap();
                    a.mov(eax, 0x1111_1111u32).unwrap();
                    a.set_label(&mut top).unwrap();
                    if back {
                        a.std().unwrap();
                    } else {
                        a.cld().unwrap();
                    }
                    for kind in [0xa4, 0xaa, 0xac, 0xa6, 0xae] {
                        for repeat in if kind == 0xa6 || kind == 0xae {
                            vec![0, 0xf3, 0xf2]
                        } else {
                            vec![0, 0xf3]
                        } {
                            for count in [0, 1, 7, 257] {
                                let upper = if address_bits == 16 { 0x1234_0000 } else { 0 };
                                // Include both directions through the 16-bit index wrap.
                                let index = if count == 257 && address_bits == 16 {
                                    if back {
                                        0
                                    } else {
                                        0x10000 - u32::from(elem)
                                    }
                                } else if back {
                                    0x6800
                                } else {
                                    0x6000
                                };
                                a.mov(esi, upper | index).unwrap();
                                a.mov(edi, upper | index).unwrap();
                                a.mov(ecx, upper | count).unwrap();
                                a.db(&paged_string_bytes(
                                    code_bits,
                                    address_bits,
                                    elem,
                                    kind,
                                    repeat,
                                    if count & 1 == 0 { 0x64 } else { 0x3e },
                                ))
                                .unwrap();
                                a.inc(ebx).unwrap();
                            }
                        }
                    }
                    a.dec(ebp).unwrap();
                    a.jne(top).unwrap();
                    a.hlt().unwrap();
                    let code = a.assemble(0x1000).unwrap();
                    assert!(code.len() < 0x1000);
                    for subject in [
                        Subject::Mode(MachineJitMode::Forced),
                        Subject::Mode(MachineJitMode::Delayed(1)),
                    ] {
                        for budget in [3, 17, 100_000] {
                            let what = format!("{model:?} code={code_bits} addr={address_bits} elem={elem} back={back} user={} {subject:?} budget={budget}", setup.user);
                            let (c, stop) = lockstep(
                                model,
                                &code,
                                subject,
                                setup,
                                &|vm, cpu| paged_segment_setup(vm, cpu, code_bits),
                                StepOptions::default(),
                                &mut |_| budget,
                                &what,
                            );
                            assert!(
                                matches!(
                                    stop,
                                    StepStop::Exit(Exit::Hlt | Exit::Exception { vector: 13, .. })
                                ),
                                "{what}: {stop:?}"
                            );
                            if subject == Subject::Mode(MachineJitMode::Forced) {
                                assert!(
                                    c.string_entries > 0 && c.string_steps > 0,
                                    "{what}: {c:?}"
                                );
                                if budget == 100_000 {
                                    assert!(c.string_chains > 0, "{what}: {c:?}");
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn paged_segmented_strings_sizes_386_16() {
    paged_sizes(CpuModel::I80386, 16);
}
#[test]
fn paged_segmented_strings_sizes_386_32() {
    paged_sizes(CpuModel::I80386, 32);
}
#[test]
fn paged_segmented_strings_sizes_486_16() {
    paged_sizes(CpuModel::I80486Dx, 16);
}
#[test]
fn paged_segmented_strings_sizes_486_32() {
    paged_sizes(CpuModel::I80486Dx, 32);
}

/// The comparison flags at entry differ from the flags of the equal
/// iterations. A fault after several successful comparisons must restore
/// that entry image (SDM Vol 2B §4.3 REPE/REPNE), across every host slice.
#[test]
fn paged_comparison_fault_restores_the_original_flags() {
    for model in MODELS {
        for setup in [PAGED, PAGED_USER] {
            for kind in [0xa6, 0xae] {
                for source_fault in [false, true] {
                    if kind == 0xae && source_fault {
                        continue;
                    }
                    for budget in 1..=12 {
                        let source = if source_fault {
                            NOT_PRESENT - 8
                        } else {
                            0x6000
                        };
                        let dest = if source_fault {
                            0x7000
                        } else {
                            NOT_PRESENT - 8
                        };
                        let code = asm(|a| {
                            a.mov(eax, 0x1111_1111u32).unwrap();
                            a.mov(esi, source as u32).unwrap();
                            a.mov(edi, dest as u32).unwrap();
                            a.mov(ecx, 20u32).unwrap();
                            a.db(&[0x39, 0xc8]).unwrap(); // CMP EAX,ECX
                            a.db(&paged_string_bytes(32, 32, 2, kind, 0xf3, 0x3e))
                                .unwrap();
                            a.hlt().unwrap();
                        });
                        let (c, stop) = lockstep(model, &code, Subject::Mode(MachineJitMode::Forced), setup,
                            &|vm, _| {
                                vm.write_bytes(0x6000, &[0x11; 64]).unwrap();
                                vm.write_bytes(0x7000, &[0x11; 64]).unwrap();
                                vm.write_bytes(NOT_PRESENT - 16, &[0x11; 16]).unwrap();
                            }, StepOptions::default(), &mut |_| budget,
                            &format!("comparison fault {model:?} kind={kind:x} source={source_fault} budget={budget}"));
                        assert!(
                            matches!(stop, StepStop::Exit(Exit::Exception { vector: 14, .. })),
                            "{stop:?}"
                        );
                        if budget > 1 {
                            assert!(c.string_steps > 0, "{c:?}");
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn paged_segment_checks_and_operand_handoffs_keep_their_order() {
    use x86jit_core::legacy::SegmentId;
    for model in MODELS {
        for setup in [PAGED, PAGED_USER] {
            for (source, dest, source_limit, target_limit, readonly) in [
                (0x6000, 0x7000, 0x6005, u32::MAX, false),
                (0x6000, 0x7000, u32::MAX, 0x7005, false),
                (0x6000, 0x7000, u32::MAX, u32::MAX, true),
                (MMIO as u32, 0x7000, u32::MAX, u32::MAX, false),
                (0x6000, MMIO as u32, u32::MAX, u32::MAX, false),
                (ROM as u32, 0x7000, u32::MAX, u32::MAX, false),
                (0x6000, ROM as u32, u32::MAX, u32::MAX, false),
                (SUPERVISOR as u32 - 4, 0x7000, u32::MAX, u32::MAX, false),
                (0x6000, USER_READ_ONLY as u32 - 4, u32::MAX, u32::MAX, false),
                (NOT_PRESENT as u32, 0x7000, u32::MAX, 0, true),
            ] {
                for kind in [0xa4, 0xaa, 0xac, 0xa6, 0xae] {
                    let code = asm(|a| {
                        a.mov(esi, source).unwrap();
                        a.mov(edi, dest).unwrap();
                        a.mov(ecx, 7u32).unwrap();
                        a.mov(eax, 0x1111_1111u32).unwrap();
                        a.cld().unwrap();
                        a.db(&paged_string_bytes(32, 32, 2, kind, 0xf3, 0x64))
                            .unwrap();
                        a.hlt().unwrap();
                    });
                    for budget in 1..=10 {
                        lockstep(model, &code, Subject::Mode(MachineJitMode::Forced), setup,
                            &|vm, cpu| {
                                vm.write_bytes(0x6000, &[0x11; 64]).unwrap();
                                vm.write_bytes(0x7000, &[0x11; 64]).unwrap();
                                let segments = &mut cpu.cpu.legacy.segments;
                                segments[SegmentId::Ds as usize].limit = 0xfffe;
                                segments[SegmentId::Fs as usize].limit = source_limit;
                                segments[SegmentId::Es as usize].limit = target_limit;
                                if readonly { segments[SegmentId::Es as usize].attributes &= !2; }
                            }, StepOptions::default(), &mut |_| budget,
                            &format!("operand order {model:?} user={} kind={kind:x} src={source:x} dst={dest:x} sl={source_limit:x} dl={target_limit:x} ro={readonly} budget={budget}", setup.user));
                    }
                }
            }
        }
    }
}

#[test]
fn two_vcpus_run_paged_strings_with_separate_budgets() {
    let code = asm(|a| {
        let mut top = a.create_label();
        a.mov(ebp, 30u32).unwrap();
        a.set_label(&mut top).unwrap();
        a.mov(esi, ebx).unwrap();
        a.mov(edi, edx).unwrap();
        a.mov(ecx, 257u32).unwrap();
        a.rep().movsw().unwrap();
        a.dec(ebp).unwrap();
        a.jne(top).unwrap();
        a.hlt().unwrap();
    });
    let (avm, a0) = machine(
        JitBackend::new(),
        CpuModel::I80486Dx,
        &code,
        Subject::Mode(MachineJitMode::Forced),
        PAGED,
        5,
    );
    let (bvm, b0) = machine(
        JitBackend::new(),
        CpuModel::I80486Dx,
        &code,
        Subject::Mode(MachineJitMode::Off),
        PAGED,
        5,
    );
    let mut a1 = avm.new_vcpu();
    let mut b1 = bvm.new_vcpu();
    a1.cpu = a0.cpu.clone();
    b1.cpu = b0.cpu.clone();
    for vm in [&avm, &bvm] {
        for i in 0..2u64 {
            let bytes: Vec<u8> = (0..514).map(|j| (j * 37 + i) as u8).collect();
            vm.write_bytes(0x11000 + i * 0x2000, &bytes).unwrap();
        }
    }
    std::thread::scope(|scope| {
        let handles: Vec<_> = [(a0, b0), (a1, b1)]
            .into_iter()
            .enumerate()
            .map(|(i, (mut a, mut b))| {
                let avm = &avm;
                let bvm = &bvm;
                scope.spawn(move || {
                    for cpu in [&mut a, &mut b] {
                        cpu.cpu.gpr[3] = 0x1000 + i as u64 * 0x2000;
                        cpu.cpu.gpr[2] = 0x8000 + i as u64 * 0x2000;
                        cpu.cpu.legacy.segments[1].base = 0x10000;
                        cpu.cpu.legacy.segments[2].base = 0x20000;
                    }
                    for call in 0..10_000 {
                        let budget = 1 + (call * 31 + i as u64 * 7) % 521;
                        let ar = a.run_steps(avm, budget, StepOptions::default()).unwrap();
                        let br = b.run_steps(bvm, budget, StepOptions::default()).unwrap();
                        assert_eq!(format!("{ar:?}"), format!("{br:?}"));
                        same(&a, &b, "two vCPUs");
                        if matches!(ar.stop(), StepStop::Exit(Exit::Hlt)) {
                            assert!(a.machine_jit_counters_for_test().string_steps > 1000);
                            return;
                        }
                    }
                    panic!("a vCPU did not finish");
                })
            })
            .collect();
        for handle in handles {
            handle.join().unwrap();
        }
    });
    same_memory(&avm, &bvm, &SPANS, "two vCPUs");
}

#[test]
fn paged_strings_resume_at_each_element_after_external_events() {
    for kind in [0xa4, 0xaa, 0xac, 0xa6, 0xae] {
        let code = asm(|a| {
            a.mov(esi, 0x6000u32).unwrap();
            a.mov(edi, 0x7000u32).unwrap();
            a.mov(ecx, 17u32).unwrap();
            a.mov(eax, 0x1111_1111u32).unwrap();
            a.cld().unwrap();
            a.db(&paged_string_bytes(32, 16, 2, kind, 0xf3, 0x3e))
                .unwrap();
            a.hlt().unwrap();
        });
        for elements in 1..17 {
            for event in 0..3 {
                let (avm, mut a) = machine(
                    JitBackend::new(),
                    CpuModel::I80486Dx,
                    &code,
                    Subject::Mode(MachineJitMode::Forced),
                    PAGED,
                    5,
                );
                let (bvm, mut b) = machine(
                    JitBackend::new(),
                    CpuModel::I80486Dx,
                    &code,
                    Subject::Mode(MachineJitMode::Off),
                    PAGED,
                    5,
                );
                for vm in [&avm, &bvm] {
                    vm.write_bytes(0x6000, &[0x11; 64]).unwrap();
                    vm.write_bytes(0x7000, &[0x11; 64]).unwrap();
                }
                let ar = a
                    .run_steps(&avm, 5 + elements, StepOptions::default())
                    .unwrap();
                let br = b
                    .run_steps(&bvm, 5 + elements, StepOptions::default())
                    .unwrap();
                assert_eq!(format!("{ar:?}"), format!("{br:?}"));
                same(&a, &b, "before external event");
                assert_eq!(a.cpu.gpr[1], 17 - elements);
                for cpu in [&mut a, &mut b] {
                    match event {
                        0 => cpu.exit_request().request_exit(),
                        1 => {
                            cpu.cpu.flags.if_ = true;
                            cpu.inject_irq(0x40);
                        }
                        _ => cpu.nmi_line().unwrap().raise(),
                    }
                }
                let options = StepOptions::default().with_stop_when_irq_ready(true);
                let ar = a.run_steps(&avm, 100, options).unwrap();
                let br = b.run_steps(&bvm, 100, options).unwrap();
                assert_eq!(format!("{ar:?}"), format!("{br:?}"));
                same(&a, &b, "after external event");
                same_memory(&avm, &bvm, &SPANS, "external event");
                if event == 0 {
                    assert!(matches!(ar.stop(), StepStop::Exit(Exit::Interrupted)));
                    let ar = a.run_steps(&avm, 100, StepOptions::default()).unwrap();
                    let br = b.run_steps(&bvm, 100, StepOptions::default()).unwrap();
                    assert_eq!(format!("{ar:?}"), format!("{br:?}"));
                    same(&a, &b, "resumed after stop");
                }
            }
        }
    }
}

#[test]
fn a_device_after_a_chained_rep_observes_both_counts() {
    use x86jit_core::{
        DeviceContext, DeviceDeadline, DeviceIo, DeviceRange, DeviceRequest, DeviceResult,
    };
    #[derive(Default)]
    struct Port(Vec<DeviceRequest>);
    impl DeviceIo for Port {
        fn access(
            &mut self,
            request: &DeviceRequest,
            context: &mut DeviceContext<'_>,
        ) -> DeviceResult {
            self.0.push(request.clone());
            if self.0.len().is_multiple_of(3) {
                context
                    .set_deadline(DeviceDeadline::Steps(request.position.steps + 17))
                    .unwrap();
            }
            DeviceResult::Handled(0)
        }
    }
    for mmio in [false, true] {
        let code = asm(|a| {
            let mut top = a.create_label();
            a.mov(ebp, 30u32).unwrap();
            a.set_label(&mut top).unwrap();
            a.mov(esi, 0x6000u32).unwrap();
            a.mov(edi, 0x7000u32).unwrap();
            a.mov(ecx, 37u32).unwrap();
            a.rep().movsb().unwrap();
            if mmio {
                // Two accesses make the compiled unit defer: its slow walk must
                // own this block's IR after a cold string-chain continuation.
                a.mov(al, byte_ptr(MMIO as u32)).unwrap();
                a.mov(ah, byte_ptr(MMIO as u32 + 1)).unwrap();
            } else {
                a.in_(al, 0x61i32).unwrap();
            }
            a.dec(ebp).unwrap();
            a.jne(top).unwrap();
            a.hlt().unwrap();
        });
        for budget in [7, 100_000] {
            let (mut avm, mut a) = machine(
                JitBackend::new(),
                CpuModel::I80386,
                &code,
                Subject::Mode(MachineJitMode::Forced),
                PAGED,
                5,
            );
            let (mut bvm, mut b) = machine(
                JitBackend::new(),
                CpuModel::I80386,
                &code,
                Subject::Mode(MachineJitMode::Off),
                PAGED,
                5,
            );
            let range = if mmio {
                DeviceRange::Mmio(MMIO..MMIO + 2)
            } else {
                DeviceRange::Ports(0x61..0x62)
            };
            avm.register_device_range(range.clone()).unwrap();
            bvm.register_device_range(range).unwrap();
            let (mut ad, mut bd) = (Port::default(), Port::default());
            for call in 0..10_000 {
                let slice = if call == 0 { budget.min(100) } else { budget };
                let ar = a
                    .run_steps_with_devices(&avm, slice, StepOptions::default(), Some(&mut ad))
                    .unwrap();
                let br = b
                    .run_steps_with_devices(&bvm, slice, StepOptions::default(), Some(&mut bd))
                    .unwrap();
                assert_eq!(format!("{ar:?}"), format!("{br:?}"));
                same(&a, &b, "device after REP");
                assert_eq!(ad.0, bd.0);
                if matches!(ar.stop(), StepStop::Exit(Exit::Hlt)) {
                    break;
                }
            }
            assert_eq!(ad.0.len(), if mmio { 60 } else { 30 });
            if budget > 100 {
                // First-entry strings end their turn. Require the device
                // observations to include continuation from a chained string.
                assert!(
                    a.machine_jit_counters_for_test().string_chains > 0,
                    "{:?}",
                    a.machine_jit_counters_for_test()
                );
            }
        }
    }
}

#[test]
fn paged_segmented_overlapping_copies_follow_df() {
    for elem in [1, 2, 4] {
        for back in [false, true] {
            for ahead in [false, true] {
                let code = asm(|a| {
                    a.mov(esi, 0x6800u32).unwrap();
                    a.mov(edi, if ahead == back { 0x67ffu32 } else { 0x6801 })
                        .unwrap();
                    a.mov(ecx, 17u32).unwrap();
                    if back {
                        a.std().unwrap();
                    } else {
                        a.cld().unwrap();
                    }
                    a.db(&paged_string_bytes(32, 16, elem, 0xa4, 0xf3, 0x3e))
                        .unwrap();
                    a.hlt().unwrap();
                });
                for budget in 1..=20 {
                    lockstep(CpuModel::I80386, &code, Subject::Mode(MachineJitMode::Forced), PAGED,
                        &|vm, cpu| {
                            let bytes: Vec<u8> = (0..4096).map(|i| (i * 37 + i / 251) as u8).collect();
                            vm.write_bytes(0x16000, &bytes).unwrap();
                            cpu.cpu.legacy.segments[1].base = 0x10000;
                            cpu.cpu.legacy.segments[2].base = 0x10000;
                        }, StepOptions::default(), &mut |_| budget,
                        &format!("segmented overlap elem={elem} back={back} ahead={ahead} budget={budget}"));
                }
            }
        }
    }
}

/// Two vCPUs share the compiled units and their link slots, while each
/// resolves its own block for the same instruction. The first vCPU runs the
/// loop until its string is a chained unit; the second then starts a REPNE
/// SCASB or REPE CMPSW whose first slice arrives through that chain and whose
/// later slice faults on a not-present page. The fault restores the flags from
/// before the repeated instruction (SDM Vol 2B §4.3 REPE/REPNE), whichever
/// block each slice ran from: the delivered EFLAGS and, delivered in the
/// guest, the pushed image (SDM Vol 3A §6.12.1) equal the interpreter's.
#[test]
fn a_chained_comparison_fault_on_a_second_vcpu_restores_the_original_flags() {
    use super::machine_j1_lockstep::with_exception_delivery;
    use x86jit_core::legacy::SegmentId;
    use x86jit_core::ExceptionDelivery;
    const HANDLER: u64 = 0x1c00;
    const IDT: u64 = 0x2800;
    let subjects = [
        Subject::Mode(MachineJitMode::Forced),
        Subject::Mode(MachineJitMode::Delayed(1)),
        Subject::Background(1),
    ];
    for model in MODELS {
        for code_bits in [16u32, 32] {
            for setup in [PAGED, PAGED_USER] {
                for (kind, elem, repeat) in [(0xae, 1, 0xf2), (0xa6, 2, 0xf3)] {
                    let mut a = CodeAssembler::new(code_bits).unwrap();
                    let mut top = a.create_label();
                    a.set_label(&mut top).unwrap();
                    a.mov(eax, 0x2222_2222u32).unwrap();
                    a.mov(esi, 0x6000u32).unwrap();
                    a.mov(edi, NOT_PRESENT as u32 - 8).unwrap();
                    a.mov(ecx, ebx).unwrap();
                    a.db(&[0x39, 0xc8]).unwrap(); // CMP (E)AX,(E)CX
                    a.db(&paged_string_bytes(code_bits, 32, elem, kind, repeat, 0x3e))
                        .unwrap();
                    a.dec(ebp).unwrap();
                    a.jne(top).unwrap();
                    // JMP $, which CPL 3 may execute.
                    a.db(&[0xeb, 0xfe]).unwrap();
                    let code = a.assemble(0x1000).unwrap();
                    assert!(code.len() < (HANDLER - 0x1000) as usize);
                    let end = 0x1000 + code.len() as u64 - 2;
                    for subject in subjects {
                        for budget in [2u64, 3, 5, 9] {
                            let what = format!(
                                "{model:?} code={code_bits} user={} kind={kind:x} {subject:?} budget={budget}",
                                setup.user
                            );
                            let backend = JitBackend::new();
                            let handle = backend.tier_up_handle();
                            let pair = with_exception_delivery(ExceptionDelivery::InGuest, || {
                                [
                                    machine(backend, model, &code, subject, setup, 5),
                                    machine(
                                        JitBackend::new(),
                                        model,
                                        &code,
                                        Subject::Mode(MachineJitMode::Off),
                                        setup,
                                        5,
                                    ),
                                ]
                            });
                            let mut vcpus = Vec::new();
                            let vms: Vec<Vm> = pair
                                .into_iter()
                                .map(|(vm, mut first)| {
                                    vm.write_bytes(0x6000, &[0x11; 64]).unwrap();
                                    vm.write_bytes(NOT_PRESENT - 16, &[0x11; 16]).unwrap();
                                    vm.write_bytes(HANDLER, &[0xeb, 0xfe]).unwrap(); // JMP $
                                                                                     // A 32-bit interrupt gate to the handler (SDM Vol 3A §6.11).
                                    let selector = first.cpu.cs as u64;
                                    let gate = (HANDLER & 0xffff)
                                        | selector << 16
                                        | 0x8e << 40
                                        | (HANDLER >> 16) << 48;
                                    vm.write_bytes(IDT + 14 * 8, &gate.to_le_bytes()).unwrap();
                                    first.cpu.legacy.idtr.base = IDT as u32;
                                    first.cpu.legacy.idtr.limit = 0x7ff;
                                    if code_bits == 16 {
                                        first.cpu.legacy.segments[SegmentId::Cs as usize]
                                            .attributes &= !0x4000;
                                    }
                                    let mut second = vm.new_vcpu();
                                    second.cpu = first.cpu.clone();
                                    // The first vCPU's strings end before the
                                    // not-present page; the second's reach it once.
                                    first.cpu.gpr[3] = 4;
                                    first.cpu.gpr[5] = 50;
                                    second.cpu.gpr[3] = 20;
                                    second.cpu.gpr[5] = 1;
                                    vcpus.push((first, second));
                                    vm
                                })
                                .collect();
                            let (mut s0, mut s1) = vcpus.remove(0);
                            let (mut r0, mut r1) = vcpus.remove(0);
                            let (svm, rvm) = (&vms[0], &vms[1]);
                            // Warm and publish the units, then fill the links.
                            let start = s0.cpu.clone();
                            for pass in 0..2 {
                                if pass == 1 {
                                    handle.wait_idle();
                                    s0.cpu = start.clone();
                                    r0.cpu = start.clone();
                                }
                                let sr = s0.run_steps(svm, 2_000, StepOptions::default()).unwrap();
                                let rr = r0.run_steps(rvm, 2_000, StepOptions::default()).unwrap();
                                assert_eq!(s0.cpu.rip, end, "{what}: {sr:?}");
                                assert_eq!(format!("{sr:?}"), format!("{rr:?}"), "{what}");
                                same(&s0, &r0, &what);
                            }
                            for call in 0..40 {
                                let at = format!("{what} call {call}");
                                let sr = s1.run_steps(svm, budget, StepOptions::default()).unwrap();
                                let rr = r1.run_steps(rvm, budget, StepOptions::default()).unwrap();
                                assert_eq!(format!("{sr:?}"), format!("{rr:?}"), "{at}");
                                same(&s1, &r1, &at);
                                same_memory(svm, rvm, &SPANS, &at);
                            }
                            assert_eq!(s1.cpu.rip, HANDLER, "{what}: the fault was delivered");
                            if subject == Subject::Mode(MachineJitMode::Forced) {
                                let c = s1.machine_jit_counters_for_test();
                                assert!(c.string_chains > 0 || c.chained > 0, "{what}: {c:?}");
                            }
                        }
                    }
                }
            }
        }
    }
}
