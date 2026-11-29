//! xj-to9.93: dead-flag elision in compiled Machine blocks, against the
//! interpreter in lockstep at every `run_steps` call.
//!
//! A compiled Machine block omits a flag no later op of its block reads
//! before another op writes it, across the Machine ops that read none
//! (address checks, live fields, selectors, the privilege and alignment
//! gates) and across its inline loads and stores, which leave the omitted
//! flags to the exits that recover them. Each program here sets flags, then
//! leaves the block through an edge whose EFLAGS the interpreter's state
//! must match: a #PF from a load or a store, a #GP from the Flat32 end of
//! the linear space, a device access that defers to the interpreter's exit,
//! a budget stop at every ordinal, a chain edge and the block end. The flags
//! the faulting access interrupts are dead in the block: the fault is the
//! only reader. LOOPE and LOOPNE read ZF across a store (SDM Vol 2A
//! LOOP/LOOPcc, Operation).
use super::machine_j1_lockstep::{
    add, asm, lockstep_subject, looped, Setup, Subject, MMIO, MODELS, MODES, NOT_PRESENT,
    USER_READ_ONLY,
};
use super::machine_j34_paged::{lockstep as paged_lockstep, plain, PAGED, PAGED_USER};
use iced_x86::code_asm::*;
use x86jit_core::{Exit, MachineJitCounters, MachineJitMode, StepStop};

/// Every compiled test mode and the production background tier-up.
fn subjects() -> impl Iterator<Item = Subject> {
    MODES
        .into_iter()
        .map(Subject::Mode)
        .chain([Subject::Background(1)])
}

/// The flag writers placed before an access: their results feed no later
/// instruction, and each flag they write is overwritten before any read.
const WRITERS: [&str; 6] = ["add", "cmp", "inc", "shl", "imul", "neg"];

fn writer(a: &mut CodeAssembler, which: &str) {
    match which {
        "add" => a.add(eax, ecx).unwrap(),
        "cmp" => a.cmp(eax, ecx).unwrap(),
        "inc" => a.inc(eax).unwrap(),
        "shl" => a.shl(eax, 3).unwrap(),
        "imul" => a.imul_2(eax, ecx).unwrap(),
        "neg" => a.neg(ecx).unwrap(),
        _ => unreachable!(),
    }
}

/// `writer`; the access; `xor ebx, ebx` (a full writer, SDM Vol 2B XOR,
/// Flags Affected), `hlt`: the access is the only reader of the writer's
/// flags.
fn dead_into(which: &str, access: impl Fn(&mut CodeAssembler)) -> Vec<u8> {
    asm(|a| {
        a.mov(esi, 1u32).unwrap();
        writer(a, which);
        access(a);
        a.xor(ebx, ebx).unwrap();
        a.hlt().unwrap();
    })
}

/// Budgets that stop compiled blocks at every ordinal, then larger slices.
fn budgets(call: usize) -> u64 {
    [1, 2, 3, 5, 7, 64][call % 6]
}

/// Device and Flat32-end exits after a flag writer, unpaged at CPL 0: the
/// store and the load into the MMIO page defer to the interpreter, which
/// issues the exit; the dword at FFFFFFFDh fails the Flat32 whole-operand
/// check and the interpreter raises #GP.
#[test]
fn device_and_segment_exits_observe_omitted_flags() {
    let device = MMIO as u32 + 0x10;
    for model in MODELS {
        let mut forced = MachineJitCounters::default();
        for which in WRITERS {
            let programs: [(&str, Vec<u8>); 4] = [
                (
                    "store-into-device",
                    looped(|a| {
                        writer(a, which);
                        a.mov(dword_ptr(device), edx).unwrap();
                        a.xor(ebx, ebx).unwrap();
                    }),
                ),
                (
                    "load-from-device",
                    looped(|a| {
                        writer(a, which);
                        a.mov(edx, dword_ptr(device + 4)).unwrap();
                        a.or(ebx, ebx).unwrap();
                    }),
                ),
                (
                    "rmw-then-device",
                    looped(|a| {
                        writer(a, which);
                        a.add(dword_ptr(0x6000), eax).unwrap();
                        a.mov(dword_ptr(device), edx).unwrap();
                        a.sub(ebx, edi).unwrap();
                    }),
                ),
                (
                    "flat32-end",
                    dead_into(which, |a| a.mov(edx, dword_ptr(0xffff_fffdu32)).unwrap()),
                ),
            ];
            for (name, code) in programs {
                for subject in subjects() {
                    for schedule in [budgets as fn(usize) -> u64, |_| 64] {
                        let what = format!("{name} {which} {model:?} {subject:?}");
                        let c = lockstep_subject(
                            model,
                            &code,
                            subject,
                            Setup::default(),
                            3,
                            &mut |call| schedule(call),
                            &what,
                        );
                        if subject == Subject::Mode(MachineJitMode::Forced) {
                            add(&mut forced, c);
                        }
                    }
                }
            }
        }
        assert!(forced.compiled_retired > 0, "{model:?}: {forced:?}");
        assert!(forced.helper_defers > 0, "{model:?}: {forced:?}");
    }
}

/// #PF from a load and a store right after a flag writer whose flags only
/// the fault reads, paged at CPL 0 and CPL 3: the compiled block defers the
/// access (a TLB miss or a missing right) and the interpreter raises the
/// fault with the writer's EFLAGS in its state.
#[test]
fn page_faults_observe_omitted_flags() {
    let not_present = NOT_PRESENT as u32 + 0x800;
    let read_only = USER_READ_ONLY as u32 + 0x800;
    for model in MODELS {
        let mut faults = 0;
        for which in WRITERS {
            let cases = [
                (
                    "load-pf",
                    PAGED,
                    dead_into(which, |a| a.mov(edx, dword_ptr(not_present)).unwrap()),
                ),
                (
                    "store-pf",
                    PAGED,
                    dead_into(which, |a| a.mov(dword_ptr(not_present), edx).unwrap()),
                ),
                (
                    "push-pf",
                    PAGED,
                    dead_into(which, |a| {
                        a.mov(esp, not_present).unwrap();
                        a.push(edx).unwrap();
                    }),
                ),
                (
                    "user-store-read-only",
                    PAGED_USER,
                    dead_into(which, |a| a.mov(dword_ptr(read_only), edx).unwrap()),
                ),
                (
                    "user-load-not-present",
                    PAGED_USER,
                    dead_into(which, |a| a.mov(edx, dword_ptr(not_present)).unwrap()),
                ),
            ];
            for (name, setup, code) in cases {
                for subject in subjects() {
                    let what = format!("{name} {which} {model:?} {subject:?}");
                    let (_, stop) =
                        paged_lockstep(model, &code, subject, setup, 5, &plain, &mut |_| 64, &what);
                    if matches!(stop, StepStop::Exit(Exit::Exception { vector: 14, .. })) {
                        faults += 1;
                    }
                }
            }
        }
        assert_eq!(faults, WRITERS.len() * 5 * subjects().count(), "{model:?}");
    }
}

/// LOOPE and LOOPNE read ZF, set before a store, across that store and its
/// address check; the loops run compiled, with budget stops at every
/// ordinal, flags carried over chain edges and the stored counts compared.
#[test]
fn loop_conditions_read_zf_across_stores() {
    let programs: [(&str, Vec<u8>); 3] = [
        (
            "loopne",
            asm(|a| {
                let mut top = a.create_label();
                a.mov(ecx, 9u32).unwrap();
                a.xor(edx, edx).unwrap();
                a.set_label(&mut top).unwrap();
                a.inc(edx).unwrap();
                a.cmp(edx, 5).unwrap();
                a.mov(dword_ptr(0x6000), edx).unwrap();
                a.loopne(top).unwrap();
                a.hlt().unwrap();
            }),
        ),
        (
            "loope",
            asm(|a| {
                let mut top = a.create_label();
                a.mov(ecx, 9u32).unwrap();
                a.xor(edx, edx).unwrap();
                a.set_label(&mut top).unwrap();
                a.add(edx, 2).unwrap();
                a.test(edx, 4).unwrap();
                a.mov(dword_ptr(0x6004), ecx).unwrap();
                a.mov(eax, dword_ptr(0x6008)).unwrap();
                a.loope(top).unwrap();
                a.hlt().unwrap();
            }),
        ),
        (
            "chain",
            looped(|a| {
                let mut next = a.create_label();
                a.add(eax, ecx).unwrap();
                a.mov(dword_ptr(0x6000), eax).unwrap();
                a.sub(ebx, edx).unwrap();
                a.jmp(next).unwrap();
                a.set_label(&mut next).unwrap();
                a.adc(esi, edi).unwrap();
                a.mov(dword_ptr(0x6004), esi).unwrap();
                a.setb(dl).unwrap();
            }),
        ),
    ];
    for model in MODELS {
        let mut forced = MachineJitCounters::default();
        for (name, code) in &programs {
            for subject in subjects() {
                for seed in [1, 2] {
                    let what = format!("{name} {model:?} {subject:?} seed {seed}");
                    let c = lockstep_subject(
                        model,
                        code,
                        subject,
                        Setup::default(),
                        seed,
                        &mut budgets,
                        &what,
                    );
                    if subject == Subject::Mode(MachineJitMode::Forced) {
                        add(&mut forced, c);
                    }
                }
            }
        }
        assert!(forced.compiled_retired > 0, "{model:?}: {forced:?}");
        assert!(forced.chained > 0, "{model:?}: {forced:?}");
    }
}
