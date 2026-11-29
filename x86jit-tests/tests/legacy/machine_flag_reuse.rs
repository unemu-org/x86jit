//! xj-to9.97: a compiled Machine block evaluates a condition from the flag
//! values it computed itself, not from a reload of `CpuState`, against the
//! interpreter in lockstep at every `run_steps` call.
//!
//! Every condition code (SDM Vol 1 Appendix B, Table B-1) follows every
//! flag producer of this list in the same block: directly, across a device
//! load that defers to the interpreter's exit, and across a join where only
//! one path writes the flags again. SETcc to memory and CMOVcc test all
//! sixteen codes after each producer, and ADC reads the carry after the
//! join. The producers include the ones that leave flags as they were: INC
//! and DEC keep CF (SDM Vol 2A INC, DEC, Flags Affected), a shift or rotate
//! by a count of zero keeps every flag (SDM Vol 2B SAL/SAR/SHL/SHR, Vol 2A
//! RCL/RCR/ROL/ROR, Flags Affected), and IMUL and MUL set CF and OF from
//! the upper half (SDM Vol 2A IMUL, MUL, Flags Affected), and CMPS and
//! SCAS set the flags of their last comparison (SDM Vol 2A CMPS/CMPSB,
//! Vol 2B SCAS/SCASB, Flags Affected) and POPFD loads them; those run as
//! their own blocks or in the interpreter, so the condition after them
//! reads flags from block entry.
use super::machine_j1_lockstep::{
    add, asm, lockstep_subject, machine, same, same_memory, Setup, Subject, MMIO, MODELS, SPANS,
};
use iced_x86::code_asm::*;
use x86jit_core::{
    DeviceContext, DeviceIo, DeviceRange, DeviceRequest, DeviceResult, Exit, MachineJitCounters,
    MachineJitMode, StepOptions, StepStop,
};
use x86jit_cranelift::JitBackend;

/// The flag producers, each preceded in the loop by `cmp ebp, 4`, which sets
/// CF, ZF and SF differently on the iterations, so a producer that keeps a
/// flag keeps a varying one.
const PRODUCERS: [&str; 30] = [
    "add",
    "sub",
    "cmp",
    "test",
    "and",
    "or",
    "xor",
    "adc",
    "sbb",
    "inc",
    "dec",
    "neg",
    "add16",
    "dec8",
    "cmp8",
    "shl1",
    "shl0",
    "shl-cl",
    "shr1",
    "sar-cl",
    "rol1",
    "rcl-cl",
    "shld-cl",
    "imul2",
    "imul1",
    "mul",
    "repe-cmpsb",
    "cmpsd",
    "repne-scasb",
    "popfd",
];

fn producer(a: &mut CodeAssembler, which: &str) {
    match which {
        "add" => a.add(eax, ecx).unwrap(),
        "sub" => a.sub(eax, ecx).unwrap(),
        "cmp" => a.cmp(eax, ecx).unwrap(),
        "test" => a.test(eax, ecx).unwrap(),
        "and" => a.and(eax, ecx).unwrap(),
        "or" => a.or(eax, ecx).unwrap(),
        "xor" => a.xor(eax, ecx).unwrap(),
        "adc" => a.adc(eax, ecx).unwrap(),
        "sbb" => a.sbb(eax, ecx).unwrap(),
        "inc" => a.inc(eax).unwrap(),
        "dec" => a.dec(eax).unwrap(),
        "neg" => a.neg(eax).unwrap(),
        "add16" => a.add(ax, cx).unwrap(),
        "dec8" => a.dec(al).unwrap(),
        "cmp8" => a.cmp(al, cl).unwrap(),
        "shl1" => a.shl(eax, 1).unwrap(),
        "shl0" => a.shl(eax, 0).unwrap(),
        // EBP runs 6..1, so the count reaches zero on the last iteration.
        "shl-cl" => {
            a.lea(ecx, ebp - 1).unwrap();
            a.shl(eax, cl).unwrap();
        }
        "shr1" => a.shr(eax, 1).unwrap(),
        "sar-cl" => {
            a.lea(ecx, ebp - 1).unwrap();
            a.sar(eax, cl).unwrap();
        }
        "rol1" => a.rol(eax, 1).unwrap(),
        "rcl-cl" => {
            a.lea(ecx, ebp - 1).unwrap();
            a.rcl(eax, cl).unwrap();
        }
        "shld-cl" => {
            a.lea(ecx, ebp * 4 - 4).unwrap();
            a.shld(eax, esi, cl).unwrap();
        }
        "imul2" => a.imul_2(eax, ecx).unwrap(),
        "imul1" => a.imul(ecx).unwrap(),
        "mul" => a.mul(ecx).unwrap(),
        // The strings start equal when EBP is 4 and one byte apart around it.
        "repe-cmpsb" | "cmpsd" | "repne-scasb" => {
            a.mov(esi, 0x6000u32).unwrap();
            a.lea(edi, esi + ebp - 4).unwrap();
            a.mov(ecx, 3u32).unwrap();
            match which {
                "repe-cmpsb" => a.repe().cmpsb().unwrap(),
                "cmpsd" => a.cmpsd().unwrap(),
                _ => a.repne().scasb().unwrap(),
            }
        }
        // POPFD replaces the flags OR computed (SDM Vol 2B POPF/POPFD,
        // Operation); the image changes only CF, PF, AF, ZF, SF and OF.
        "popfd" => {
            a.pushfd().unwrap();
            a.pop(edx).unwrap();
            a.and(edx, !0x8d5).unwrap();
            a.mov(ecx, eax).unwrap();
            a.xor(ecx, ebp).unwrap();
            a.and(ecx, 0x8d5).unwrap();
            a.or(edx, ecx).unwrap();
            a.push(edx).unwrap();
            a.popfd().unwrap();
        }
        _ => unreachable!("{which}"),
    }
}

/// `jcc` for condition code `cc` (the low nibble of 0F 80+cc).
fn jcc(a: &mut CodeAssembler, cc: u8, to: CodeLabel) {
    match cc {
        0 => a.jo(to),
        1 => a.jno(to),
        2 => a.jb(to),
        3 => a.jae(to),
        4 => a.je(to),
        5 => a.jne(to),
        6 => a.jbe(to),
        7 => a.ja(to),
        8 => a.js(to),
        9 => a.jns(to),
        10 => a.jp(to),
        11 => a.jnp(to),
        12 => a.jl(to),
        13 => a.jge(to),
        14 => a.jle(to),
        _ => a.jg(to),
    }
    .unwrap()
}

/// `setcc byte [at]` for condition code `cc`.
fn setcc(a: &mut CodeAssembler, cc: u8, at: u32) {
    let m = byte_ptr(at);
    match cc {
        0 => a.seto(m),
        1 => a.setno(m),
        2 => a.setb(m),
        3 => a.setae(m),
        4 => a.sete(m),
        5 => a.setne(m),
        6 => a.setbe(m),
        7 => a.seta(m),
        8 => a.sets(m),
        9 => a.setns(m),
        10 => a.setp(m),
        11 => a.setnp(m),
        12 => a.setl(m),
        13 => a.setge(m),
        14 => a.setle(m),
        _ => a.setg(m),
    }
    .unwrap()
}

/// `cmovcc ebx, esi` for condition code `cc`.
fn cmovcc(a: &mut CodeAssembler, cc: u8) {
    match cc {
        0 => a.cmovo(ebx, esi),
        1 => a.cmovno(ebx, esi),
        2 => a.cmovb(ebx, esi),
        3 => a.cmovae(ebx, esi),
        4 => a.cmove(ebx, esi),
        5 => a.cmovne(ebx, esi),
        6 => a.cmovbe(ebx, esi),
        7 => a.cmova(ebx, esi),
        8 => a.cmovs(ebx, esi),
        9 => a.cmovns(ebx, esi),
        10 => a.cmovp(ebx, esi),
        11 => a.cmovnp(ebx, esi),
        12 => a.cmovl(ebx, esi),
        13 => a.cmovge(ebx, esi),
        14 => a.cmovle(ebx, esi),
        _ => a.cmovg(ebx, esi),
    }
    .unwrap()
}

/// `mov ebp, 6; L: cmp ebp, 4; <producer>; middle; jcc skip; <fall-through>;
/// skip: tail; dec ebp; jnz L; hlt`. EDI counts the taken Jcc; ESI and EAX
/// stir the operands without touching the flags.
fn program(
    which: &str,
    cc: u8,
    middle: impl Fn(&mut CodeAssembler),
    fall: impl Fn(&mut CodeAssembler),
    tail: impl Fn(&mut CodeAssembler),
) -> Vec<u8> {
    asm(|a| {
        let mut top = a.create_label();
        let mut skip = a.create_label();
        a.mov(ebp, 6u32).unwrap();
        a.set_label(&mut top).unwrap();
        a.cmp(ebp, 4).unwrap();
        producer(a, which);
        middle(a);
        jcc(a, cc, skip);
        a.lea(edi, edi + 1).unwrap();
        fall(a);
        a.set_label(&mut skip).unwrap();
        tail(a);
        a.lea(esi, esi + eax * 2 + 0x2468_ace1).unwrap();
        a.lea(ecx, ecx + esi * 4 + 0x1357_9bdf).unwrap();
        a.dec(ebp).unwrap();
        a.jne(top).unwrap();
        a.hlt().unwrap();
    })
}

fn programs(which: &str) -> Vec<(String, Vec<u8>)> {
    let device = MMIO as u32 + 0x20;
    let nothing = |_: &mut CodeAssembler| {};
    let mut out = Vec::new();
    for cc in 0..16u8 {
        out.push((
            format!("direct cc{cc}"),
            program(which, cc, nothing, nothing, nothing),
        ));
        out.push((
            format!("device cc{cc}"),
            program(
                which,
                cc,
                |a| a.mov(edx, dword_ptr(device)).unwrap(),
                nothing,
                nothing,
            ),
        ));
    }
    // Every SETcc and CMOVcc after the producer; on the fall-through path
    // `add edx, edi` writes the flags again, so the ADC, SETcc and CMOVcc
    // after the join read one of two writers.
    let all = |a: &mut CodeAssembler| {
        for cc in 0..16u8 {
            setcc(a, cc, 0x6100 + u32::from(cc));
            cmovcc(a, cc);
        }
    };
    for cc in [2u8, 5, 12] {
        out.push((
            format!("setcc-cmovcc-join cc{cc}"),
            program(
                which,
                cc,
                all,
                |a| a.add(edx, edi).unwrap(),
                |a| {
                    a.adc(esi, edx).unwrap();
                    setcc(a, cc ^ 1, 0x6110);
                    cmovcc(a, cc ^ 7);
                },
            ),
        ));
    }
    out
}

#[test]
fn every_condition_after_every_producer_equals_the_interpreter() {
    let subjects = [
        Subject::Mode(MachineJitMode::Forced),
        Subject::Mode(MachineJitMode::Scripted(7)),
        Subject::Background(1),
    ];
    for model in MODELS {
        let mut forced = MachineJitCounters::default();
        for which in PRODUCERS {
            for (name, code) in programs(which) {
                for subject in subjects {
                    let what = format!("{name} after {which} {model:?} {subject:?}");
                    let c = lockstep_subject(
                        model,
                        &code,
                        subject,
                        Setup::default(),
                        u64::from(code.len() as u32) * 7 + 1,
                        &mut |call| [64, 1, 3, 64, 2, 7][call % 6],
                        &what,
                    );
                    if subject == Subject::Mode(MachineJitMode::Forced) {
                        add(&mut forced, c);
                    }
                }
            }
        }
        assert!(forced.compiled_retired > 0, "{model:?}: {forced:?}");
        assert!(forced.helper_defers > 0, "{model:?}: {forced:?}");
    }
}

/// Ports 40h-43h served in process: an IN reads the port number mixed with
/// the request's position, an OUT is accepted.
#[derive(Default)]
struct Ports {
    transcript: Vec<DeviceRequest>,
}

impl DeviceIo for Ports {
    fn access(&mut self, r: &DeviceRequest, _: &mut DeviceContext<'_>) -> DeviceResult {
        self.transcript.push(r.clone());
        DeviceResult::Handled(r.address ^ r.position.retired_instructions)
    }
}

/// A served OUT, and an IN that overwrites AL, between a producer and the
/// condition that reads its flags (SDM Vol 2A IN, Vol 2B OUT: Flags
/// Affected, none), in lockstep with the interpreter at every call.
#[test]
fn served_port_io_between_producer_and_condition_equals_the_interpreter() {
    let subjects = [
        Subject::Mode(MachineJitMode::Forced),
        Subject::Mode(MachineJitMode::Scripted(7)),
        Subject::Background(1),
    ];
    for model in MODELS {
        let mut forced = MachineJitCounters::default();
        for which in ["cmp", "dec", "add16", "imul2"] {
            for cc in 0..16u8 {
                let io = |a: &mut CodeAssembler| {
                    a.out(0x40, al).unwrap();
                    a.in_(al, 0x41).unwrap();
                };
                let code = program(which, cc, io, |_| {}, |a| setcc(a, cc, 0x6120));
                for subject in subjects {
                    let what = format!("port cc{cc} after {which} {model:?} {subject:?}");
                    let c = port_lockstep(model, &code, subject, cc.into(), &what);
                    if subject == Subject::Mode(MachineJitMode::Forced) {
                        add(&mut forced, c);
                    }
                }
            }
        }
        assert!(forced.compiled_retired > 0, "{model:?}: {forced:?}");
    }
}

fn port_lockstep(
    model: x86jit_core::CpuModel,
    code: &[u8],
    subject: Subject,
    seed: u64,
    what: &str,
) -> MachineJitCounters {
    let off = Subject::Mode(MachineJitMode::Off);
    let (mut bvm, mut b) = machine(JitBackend::new(), model, code, off, Setup::default(), seed);
    let (mut avm, mut a) = machine(
        JitBackend::new(),
        model,
        code,
        subject,
        Setup::default(),
        seed,
    );
    for vm in [&mut avm, &mut bvm] {
        vm.register_device_range(DeviceRange::Ports(0x40..0x44))
            .unwrap();
    }
    let (mut ad, mut bd) = (Ports::default(), Ports::default());
    for call in 0..4000 {
        let budget = [64, 1, 3, 64, 2, 7][call % 6];
        let options = StepOptions::default();
        let ar = a
            .run_steps_with_devices(&avm, budget, options, Some(&mut ad))
            .unwrap()
            .into_run();
        let br = b
            .run_steps_with_devices(&bvm, budget, options, Some(&mut bd))
            .unwrap()
            .into_run();
        let at = format!("{what} call {call} budget {budget}");
        assert_eq!(format!("{ar:?}"), format!("{br:?}"), "{at}");
        same(&a, &b, &at);
        same_memory(&avm, &bvm, &[(0, MMIO)], &at);
        assert_eq!(ad.transcript, bd.transcript, "{at}: ports");
        match br.stop() {
            StepStop::Exit(Exit::BudgetExhausted) => {}
            StepStop::Exit(Exit::Hlt) => break,
            other => panic!("{at}: {other:?}"),
        }
    }
    same_memory(&avm, &bvm, &SPANS, what);
    assert_eq!(bd.transcript.len(), 12, "{what}: six OUT and six IN served");
    a.machine_jit_counters_for_test()
}
