//! Decision-34 §10 (J5a): compiled protected-mode Segmented blocks against
//! the interpreter, in lockstep at every `run_steps` call
//! (`machine_j34_paged::lockstep`: the stop, the steps, the full state with
//! every selector and segment cache, the retired count, the TLB entries and
//! the written RAM after each call, all RAM at the end).
//!
//! The machines run 16-bit (CS.D = 0) and 16:32 (CS.D = 1) code with
//! non-zero segment bases on the 80386 and the Intel486, at CPL 0 and 3,
//! paged and unpaged, under the Forced, Delayed and Scripted modes and the
//! background tier-up, at several budget schedules, chains on and off. CS
//! has base F00h, so a block's linear address is not its EIP and its page
//! offset is not its EIP's. Every program addresses DS and ES (expand-up
//! data), FS (expand-down data, B = 0 or 1), GS (a readable code segment
//! used as data), CS-override table reads and the stack, which is
//! expand-up or expand-down with SS.B = 0 or 1.
//!
//! The fault witnesses walk an operand across each segment boundary, one
//! byte per iteration, with sizes 1, 2 and 4, loads and stores: the
//! expand-up limit, the expand-down limit and its B-dependent upper bound,
//! and the stack's limit for PUSH, POP, CALL and RET at SP 0, 1 and FFFFh.
//! The rights witnesses use a null (unusable) DS, a write to read-only
//! data, a write to a readable code segment, and a read of an execute-only
//! CS through a CS override; a near JMP, a Jcc and a LOOP to a target past
//! the CS limit. Each fault is raised by the interpreter after the compiled
//! block defers: #GP(0) or #SS(0) with error code 0.
//!
//! Sources: SDM Vol 3A §§3.4.5.1, 6.3-6.4 pp. 3-13, 6-4-6-5 and 80386 PRM
//! §§6.3.1.1-6.3.1.2 pp. 6-3-6-5 (type rights, whole-operand limits, the
//! expand-down bound given by B); SDM Vol 2A Jcc, JMP, LOOP/LOOPcc and
//! Vol 2B RET, "Operation" (the target's CS limit check); SDM Vol 3A §6.4.1
//! p. 6-6 (a null selector's use raises #GP(0)); SDM Vol 3A §7.15 p. 7-24,
//! Interrupts 12 and 13 (#SS(0) for a stack-segment limit violation, #GP(0)
//! otherwise).
#[path = "../support/descriptor_fixture.rs"]
#[allow(dead_code)]
mod fixture;
use super::machine_j1_lockstep::{add, Setup, Subject, MODELS};
use super::machine_j34_paged::{lockstep, PAGED, PAGED_USER};
use iced_x86::code_asm::*;
use x86jit_core::{
    derive_legacy_context, CpuModel, Exit, MachineJitCounters, MachineJitMode, SegmentClass,
    SegmentId, StepStop, Vcpu, Vm,
};

pub(super) const UNPAGED: Setup = Setup {
    paged: false,
    ..PAGED
};
pub(super) const UNPAGED_USER: Setup = Setup {
    paged: false,
    ..PAGED_USER
};

/// The code segment's base: the code `machine` writes at linear 1000h
/// starts at EIP 100h.
pub(super) const CS_BASE: u32 = 0xf00;
pub(super) const ENTRY: u64 = 0x100;
/// Selectors (index | TI = 0); the RPL is the CPL.
pub(super) const CS1: u16 = 0x18;
pub(super) const CS2: u16 = 0x20;
pub(super) const DS: u16 = 0x28;
pub(super) const ES: u16 = 0x30;
pub(super) const SS: u16 = 0x38;
pub(super) const FS: u16 = 0x40;
pub(super) const GS: u16 = 0x48;
/// The first of the 64 data selectors of the shared-routine witness.
const MANY: u16 = 0x50;
pub(super) const GDT: u64 = 0x2000;

/// The segment configuration beyond the CPL and paging.
#[derive(Clone, Copy, Debug)]
pub(super) struct Env {
    /// CS.D.
    pub(super) code32: bool,
    /// SS.B.
    pub(super) stack32: bool,
    /// An expand-down stack segment.
    pub(super) stack_down: bool,
    /// FS.B of the expand-down data segment.
    pub(super) fs_big: bool,
    /// DS based above 1 MiB (the A20 witness).
    pub(super) ds_high: bool,
    /// The CS limit.
    pub(super) cs_limit: u32,
    /// A conforming CS of DPL 0, which CPL 3 code runs in too (SDM Vol 3A
    /// §6.8.1.2 p. 6-12: the CPL does not change).
    pub(super) conforming: bool,
}

pub(super) const ENV: Env = Env {
    code32: false,
    stack32: false,
    stack_down: false,
    fs_big: false,
    ds_high: false,
    cs_limit: 0xffff,
    conforming: false,
};

/// The stack configurations: (SS.B, expand-down).
pub(super) const STACKS: [(bool, bool); 4] =
    [(false, false), (true, false), (false, true), (true, true)];

/// The SS cache of `env`: base, limit, attributes without DPL, and the
/// initial ESP, which names linear 7F00h in every form.
fn stack(env: Env) -> (u32, u32, u16, u64) {
    match (env.stack32, env.stack_down) {
        (false, false) => (0x7000, 0xfff, 0x93, 0xf00),
        (true, false) => (0x7000, 0xfff, 0x4093, 0xf00),
        // Valid offsets F000h-FFFFh: base + F000h = 7000h mod 2^32.
        (false, true) => (0xffff_8000, 0xefff, 0x97, 0xff00),
        // Valid offsets FFFFF000h-FFFFFFFFh, page-granular limit.
        (true, true) => (0x8000, 0xffff_efff, 0xc097, 0xffff_ff00),
    }
}

/// Load a cache and its selector, and write the matching GDT descriptor.
fn segment(
    vm: &Vm,
    cpu: &mut Vcpu,
    id: SegmentId,
    selector: u16,
    base: u32,
    limit: u32,
    attr: u16,
) {
    let dpl = u16::from(cpu.cpu.legacy.cpl) << 5;
    let rpl = u16::from(cpu.cpu.legacy.cpl);
    let cache = &mut cpu.cpu.legacy.segments[id as usize];
    cache.base = base;
    cache.limit = limit;
    cache.attributes = attr | dpl;
    cache.unusable = 0;
    let value = selector | rpl;
    match id {
        SegmentId::Cs => cpu.cpu.cs = value,
        SegmentId::Ds => cpu.cpu.ds = value,
        SegmentId::Es => cpu.cpu.es = value,
        SegmentId::Ss => cpu.cpu.ss = value,
        SegmentId::Fs => cpu.cpu.fs = value,
        SegmentId::Gs => cpu.cpu.gs = value,
    }
    fixture::descriptor(vm, GDT + u64::from(selector), base, limit, attr | dpl);
}

/// The Segmented state of `env` on a machine `machine_j1_lockstep::machine`
/// built (flat caches, CR0.PE, paging per its setup).
pub(super) fn segmented(vm: &Vm, cpu: &mut Vcpu, env: Env) {
    cpu.cpu.legacy.gdtr.base = GDT as u32;
    cpu.cpu.legacy.gdtr.limit = 0x27f;
    let d = if env.code32 { 0x4000 } else { 0 };
    segment(vm, cpu, SegmentId::Cs, CS1, CS_BASE, env.cs_limit, 0x9b | d);
    if env.conforming {
        // Type 1111b: code, conforming, readable, accessed; DPL 0.
        cpu.cpu.legacy.segments[SegmentId::Cs as usize].attributes = 0x9f | d;
        fixture::descriptor(vm, GDT + u64::from(CS1), CS_BASE, env.cs_limit, 0x9f | d);
    }
    // The same base under a shorter limit (the two-descriptor witness).
    let dpl = u16::from(cpu.cpu.legacy.cpl) << 5;
    fixture::descriptor(vm, GDT + u64::from(CS2), CS_BASE, 0x3ff, 0x9b | d | dpl);
    let data = if env.ds_high { 0x10_5f00 } else { 0x5f00 };
    segment(vm, cpu, SegmentId::Ds, DS, data, 0x1ff, 0x93);
    segment(vm, cpu, SegmentId::Es, ES, 0x6000, 0xfff, 0x93);
    let (base, limit, attr, top) = stack(env);
    segment(vm, cpu, SegmentId::Ss, SS, base, limit, attr);
    // Expand-down data: offsets 8000h up name linear 6000h up.
    let big = if env.fs_big { 0x4000 } else { 0 };
    segment(vm, cpu, SegmentId::Fs, FS, 0xffff_e000, 0x7fff, 0x97 | big);
    // A readable code segment, read as data.
    segment(vm, cpu, SegmentId::Gs, GS, 0x6000, 0xfff, 0x9b);
    for i in 0..64u32 {
        fixture::descriptor(
            vm,
            GDT + u64::from(MANY) + 8 * u64::from(i),
            0x6000 + 4 * i,
            0xff,
            0x93 | dpl,
        );
    }
    cpu.cpu.rip = ENTRY;
    cpu.cpu.gpr[4] = top;
    if vm.cpu_model() != Some(CpuModel::I80286) {
        let context = derive_legacy_context(cpu.legacy_cpu_model().unwrap(), &cpu.cpu).unwrap();
        assert_eq!(context.segment_class, SegmentClass::Segmented, "{env:?}");
    }
}

pub(super) fn assembler(env: Env) -> CodeAssembler {
    CodeAssembler::new(if env.code32 { 32 } else { 16 }).unwrap()
}

/// The ordinary-block program: DS and ES expand-up data, FS expand-down
/// data, GS readable code, CS-override reads, pushes and pops of registers
/// and memory, a near CALL and RET, a Jcc loop and a LOOP.
fn mix(env: Env) -> Vec<u8> {
    let mut a = assembler(env);
    let mut top = a.create_label();
    let mut sub = a.create_label();
    let mut again = a.create_label();
    if env.code32 {
        a.mov(ecx, 20u32).unwrap();
        a.mov(esi, 0x100u32).unwrap();
        a.mov(edi, 0x10u32).unwrap();
        a.set_label(&mut top).unwrap();
        a.mov(eax, dword_ptr(esi)).unwrap();
        a.add(eax, dword_ptr(edi).es()).unwrap();
        a.mov(dword_ptr(esi + 4), eax).unwrap();
        a.add(byte_ptr(edi + 1).es(), al).unwrap();
        a.mov(edx, dword_ptr(esi + 0x7f00).fs()).unwrap();
        a.add(edx, dword_ptr(edi).gs()).unwrap();
        a.mov(dword_ptr(esi + 0x7f08).fs(), edx).unwrap();
        a.push(eax).unwrap();
        a.push(dword_ptr(esi + 8)).unwrap();
        // EBP-based operands default to SS (SDM Vol 1 §3.7.4 Table 3-5 p. 3-22).
        a.mov(ebp, esp).unwrap();
        a.add(edx, dword_ptr(ebp + 4)).unwrap();
        a.add(dword_ptr(ebp), eax).unwrap();
        // 16-bit addressing (67h) in CS.D = 1 code: DS through SI, SS
        // through BP, whose offset is EBP's low word (the 16-bit address
        // cannot reach an expand-down stack with SS.B = 1).
        a.add(dx, word_ptr(si + 0x10)).unwrap();
        if !(env.stack32 && env.stack_down) {
            a.add(dx, word_ptr(bp + 2)).unwrap();
            a.mov(word_ptr(bp + di), dx).unwrap();
        }
        a.call(sub).unwrap();
        a.pop(edx).unwrap();
        a.pop(eax).unwrap();
        a.mov(ebx, dword_ptr(0x300).cs()).unwrap();
        a.add(esi, 4).unwrap();
        a.and(esi, 0x7c).unwrap();
        a.or(esi, 0x100).unwrap();
        a.inc(edi).unwrap();
        a.and(edi, 0x3f).unwrap();
        a.dec(ecx).unwrap();
        a.jne(top).unwrap();
        a.mov(ecx, 3u32).unwrap();
        a.set_label(&mut again).unwrap();
        a.inc(eax).unwrap();
        a.loop_(again).unwrap();
        a.hlt().unwrap();
        a.set_label(&mut sub).unwrap();
        a.xor(eax, edx).unwrap();
        a.ret().unwrap();
    } else {
        a.mov(cx, 20u32).unwrap();
        a.mov(si, 0x100u32).unwrap();
        a.mov(di, 0x10u32).unwrap();
        a.set_label(&mut top).unwrap();
        a.mov(ax, word_ptr(si)).unwrap();
        a.add(ax, word_ptr(di).es()).unwrap();
        a.mov(word_ptr(si + 2), ax).unwrap();
        a.add(byte_ptr(di + 1).es(), al).unwrap();
        a.mov(dx, word_ptr(si + 0x7f00).fs()).unwrap();
        a.add(dx, word_ptr(di).gs()).unwrap();
        a.mov(word_ptr(si + 0x7f04).fs(), dx).unwrap();
        a.push(ax).unwrap();
        a.push(word_ptr(si + 4)).unwrap();
        // BP-based operands default to SS (SDM Vol 1 §3.7.4 Table 3-5 p. 3-22); a 16-bit BP
        // cannot reach an expand-down stack with SS.B = 1, so that form
        // takes EBP (67h).
        if env.stack32 && env.stack_down {
            a.mov(ebp, esp).unwrap();
            a.add(dx, word_ptr(ebp + 2)).unwrap();
            a.add(word_ptr(ebp), ax).unwrap();
        } else {
            a.mov(bp, sp).unwrap();
            a.add(dx, word_ptr(bp + 2)).unwrap();
            a.add(word_ptr(bp), ax).unwrap();
            a.mov(word_ptr(bp + di), dx).unwrap();
        }
        a.call(sub).unwrap();
        a.pop(dx).unwrap();
        a.pop(ax).unwrap();
        a.mov(bx, word_ptr(0x300).cs()).unwrap();
        a.add(si, 2).unwrap();
        a.and(si, 0x7e).unwrap();
        a.or(si, 0x100).unwrap();
        a.inc(di).unwrap();
        a.and(di, 0x3f).unwrap();
        a.dec(cx).unwrap();
        a.jne(top).unwrap();
        a.mov(cx, 3u32).unwrap();
        a.set_label(&mut again).unwrap();
        a.inc(ax).unwrap();
        a.loop_(again).unwrap();
        a.hlt().unwrap();
        a.set_label(&mut sub).unwrap();
        a.xor(ax, dx).unwrap();
        a.ret().unwrap();
    }
    a.assemble(ENTRY).unwrap()
}

/// `machine`'s code plus the CS-override table at EIP 300h.
fn with_table(vm: &Vm) {
    vm.write_bytes(u64::from(CS_BASE) + 0x300, &0x5678_1234u32.to_le_bytes())
        .unwrap();
}

/// One lockstep run of `code` in `env`, ended by its HLT (#GP(0) at CPL 3)
/// or by a fault; the subject's counters and the last stop.
#[allow(clippy::too_many_arguments)]
pub(super) fn run(
    model: CpuModel,
    code: &[u8],
    env: Env,
    setup: Setup,
    subject: Subject,
    budgets: &mut dyn FnMut(usize) -> u64,
    extra: &dyn Fn(&Vm, &mut Vcpu),
    what: &str,
) -> (MachineJitCounters, StepStop) {
    let tweak = |vm: &Vm, cpu: &mut Vcpu| {
        segmented(vm, cpu, env);
        with_table(vm);
        extra(vm, cpu);
    };
    lockstep(model, code, subject, setup, 7, &tweak, budgets, what)
}

pub(super) fn nothing(_: &Vm, _: &mut Vcpu) {}

pub(super) const SUBJECTS: [(Subject, bool); 7] = [
    (Subject::Mode(MachineJitMode::Forced), false),
    (Subject::Mode(MachineJitMode::Forced), true),
    (Subject::Mode(MachineJitMode::Delayed(1)), false),
    (Subject::Mode(MachineJitMode::Delayed(3)), false),
    (Subject::Mode(MachineJitMode::Scripted(7)), false),
    (Subject::Background(1), false),
    (Subject::Background(3), false),
];

/// The setups: (name, setup) for paged or not, CPL 0 and 3.
pub(super) fn setups(paged: bool) -> [(&'static str, Setup); 2] {
    if paged {
        [("paged", PAGED), ("paged-cpl3", PAGED_USER)]
    } else {
        [("unpaged", UNPAGED), ("unpaged-cpl3", UNPAGED_USER)]
    }
}

/// The mix program in every stack and code-size form, every subject, at
/// budgets 1, 7 and 1000 and first budgets 0-3 (then 7); the Forced counters
/// per CPL.
fn mix_matrix(model: CpuModel, paged: bool) {
    for (name, setup) in setups(paged) {
        let mut forced = MachineJitCounters::default();
        for code32 in [false, true] {
            for (stack32, stack_down) in STACKS {
                for fs_big in [false, true] {
                    let env = Env {
                        code32,
                        stack32,
                        stack_down,
                        fs_big,
                        ..ENV
                    };
                    let code = mix(env);
                    for (subject, chain_off) in SUBJECTS {
                        let setup = Setup { chain_off, ..setup };
                        let budgets: &[u64] = match subject {
                            Subject::Mode(MachineJitMode::Forced) if !chain_off => &[1, 7, 1000],
                            _ => &[7],
                        };
                        for &budget in budgets {
                            let what = format!(
                                "mix {name} {model:?} {env:?} {subject:?} chain_off={chain_off} budget={budget}"
                            );
                            let (c, stop) = run(
                                model,
                                &code,
                                env,
                                setup,
                                subject,
                                &mut |_| budget,
                                &nothing,
                                &what,
                            );
                            ended(&stop, setup, &what);
                            if subject == Subject::Mode(MachineJitMode::Forced) && !chain_off {
                                add(&mut forced, c);
                            }
                        }
                        if subject == Subject::Mode(MachineJitMode::Forced) && !chain_off {
                            for first in 0..4u64 {
                                let what = format!("mix {name} {model:?} {env:?} first={first}");
                                run(
                                    model,
                                    &code,
                                    env,
                                    setup,
                                    subject,
                                    &mut |call| if call == 0 { first } else { 7 },
                                    &nothing,
                                    &what,
                                );
                            }
                        }
                    }
                }
            }
        }
        // Done-when (§10 J5a): compiled code retired Segmented
        // instructions, chained, and at CPL 3 and paged where set.
        assert!(forced.compiled > 0, "{name} {model:?}: {forced:?}");
        assert!(
            forced.compiled_retired > 10_000,
            "{name} {model:?}: {forced:?}"
        );
        assert!(forced.chained > 0, "{name} {model:?}: {forced:?}");
        if setup.user {
            assert!(forced.compiled_retired_cpl3 > 10_000, "{name}: {forced:?}");
        } else {
            assert_eq!(forced.compiled_retired_cpl3, 0, "{name}: {forced:?}");
        }
        assert_eq!(forced.paged_entries > 0, paged, "{name}: {forced:?}");
    }
}

/// The program ended at its HLT: the stop at CPL 0, #GP(0) at CPL 3 (SDM
/// Vol 2A HLT, "Protected Mode Exceptions").
pub(super) fn ended(stop: &StepStop, setup: Setup, what: &str) {
    if setup.user {
        fault(stop, 13, what);
    } else {
        assert!(
            matches!(stop, StepStop::Exit(Exit::Hlt)),
            "{what}: {stop:?}"
        );
    }
}

/// The run ended at a fault with this vector and error code 0.
fn fault(stop: &StepStop, vector: u8, what: &str) {
    let StepStop::Exit(exit @ Exit::Exception { vector: v, .. }) = stop else {
        panic!("{what}: {stop:?}");
    };
    assert_eq!(*v, vector, "{what}: {stop:?}");
    assert_eq!(
        exit.fault_metadata().unwrap().error_code(),
        x86jit_core::fault::ErrorCode::bits(0, 0xffff),
        "{what}"
    );
}

#[test]
fn segmented_blocks_equal_the_interpreter_unpaged_386() {
    mix_matrix(CpuModel::I80386, false);
}

#[test]
fn segmented_blocks_equal_the_interpreter_unpaged_486() {
    mix_matrix(CpuModel::I80486Dx, false);
}

#[test]
fn segmented_blocks_equal_the_interpreter_paged_386() {
    mix_matrix(CpuModel::I80386, true);
}

#[test]
fn segmented_blocks_equal_the_interpreter_paged_486() {
    mix_matrix(CpuModel::I80486Dx, true);
}

/// What a walker does each iteration at its offset register.
#[derive(Clone, Copy, Debug)]
enum Walk {
    Load(SegmentId, u8),
    Store(SegmentId, u8),
}

/// `mov (e)si, start; L: <access>; inc/dec (e)si; jmp L`: the access walks
/// one byte per iteration until its segment check faults.
fn walker(env: Env, walk: Walk, start: u32, up: bool) -> Vec<u8> {
    walker_on(env, walk, start, up, false, !env.code32)
}

/// [`walker`] through BP or EBP when `via_bp`, whose default segment is SS (SDM
/// Vol 1 §3.7.4 Table 3-5 p. 3-22): an SS walk takes no prefix, any other
/// segment an override. `addr16` selects 16-bit addressing, with a 67h
/// prefix in CS.D = 1 code.
fn walker_on(env: Env, walk: Walk, start: u32, up: bool, via_bp: bool, addr16: bool) -> Vec<u8> {
    let mut a = assembler(env);
    let mut top = a.create_label();
    let (Walk::Load(segment, size) | Walk::Store(segment, size)) = walk;
    let store = matches!(walk, Walk::Store(..));
    let over = |m: AsmMemoryOperand| match segment {
        SegmentId::Ss if via_bp => m,
        SegmentId::Cs => m.cs(),
        SegmentId::Ds => m.ds(),
        SegmentId::Es => m.es(),
        SegmentId::Ss => m.ss(),
        SegmentId::Fs => m.fs(),
        SegmentId::Gs => m.gs(),
    };
    let (r16, r32) = if via_bp { (bp, ebp) } else { (si, esi) };
    if addr16 {
        a.mov(r16, start).unwrap();
    } else {
        a.mov(r32, start).unwrap();
    }
    a.set_label(&mut top).unwrap();
    macro_rules! access {
        ($ptr:ident, $reg:expr) => {{
            let m = if addr16 {
                over($ptr(r16))
            } else {
                over($ptr(r32))
            };
            if store {
                a.mov(m, $reg).unwrap();
            } else {
                a.mov($reg, m).unwrap();
            }
        }};
    }
    match size {
        1 => access!(byte_ptr, al),
        2 => access!(word_ptr, ax),
        _ => access!(dword_ptr, eax),
    }
    match (addr16, up) {
        (false, true) => a.inc(r32).unwrap(),
        (false, false) => a.dec(r32).unwrap(),
        (true, true) => a.inc(r16).unwrap(),
        (true, false) => a.dec(r16).unwrap(),
    }
    a.jmp(top).unwrap();
    a.assemble(ENTRY).unwrap()
}

/// The fault subjects: Forced chains on and off, Delayed(1), background.
pub(super) const FAULT_SUBJECTS: [(Subject, bool); 4] = [
    (Subject::Mode(MachineJitMode::Forced), false),
    (Subject::Mode(MachineJitMode::Forced), true),
    (Subject::Mode(MachineJitMode::Delayed(1)), false),
    (Subject::Background(1), false),
];

/// Every walker at budgets 1, 2, 3 and 64 in every fault subject; it ends at
/// the fault with `vector` and error code 0. Forced at budget 64 with chains
/// on, the walk's accesses before the edge complete in compiled code: a
/// lowering that deferred every one of them would leave the lockstep equal.
fn walk_faults(model: CpuModel, setup: Setup, env: Env, code: &[u8], vector: u8, what: &str) {
    for (subject, chain_off) in FAULT_SUBJECTS {
        let setup = Setup { chain_off, ..setup };
        for budget in [1u64, 2, 3, 64] {
            let what = format!(
                "{what} {model:?} {env:?} {subject:?} chain_off={chain_off} budget={budget}"
            );
            let (c, stop) = run(
                model,
                code,
                env,
                setup,
                subject,
                &mut |_| budget,
                &nothing,
                &what,
            );
            fault(&stop, vector, &what);
            if subject == Subject::Mode(MachineJitMode::Forced) && !chain_off && budget == 64 {
                assert!(c.compiled_retired > 4, "{what}: {c:?}");
            }
        }
    }
}

/// Decision-34 §12: a limit fault at every boundary byte, for loads and
/// stores of 1, 2 and 4 bytes: DS's expand-up limit 1FFh, FS's expand-down
/// limit 7FFFh walked down, and FS's upper bound walked up (FFFFh with B = 0,
/// where a 16-bit offset reaches it; with B = 1 a 16-bit offset wraps to 0,
/// at or below the limit). Each walk starts eight bytes before the edge.
fn data_limits(model: CpuModel, paged: bool) {
    for (name, setup) in setups(paged) {
        for code32 in [false, true] {
            for size in [1u8, 2, 4] {
                for store in [false, true] {
                    let walk = |segment| {
                        if store {
                            Walk::Store(segment, size)
                        } else {
                            Walk::Load(segment, size)
                        }
                    };
                    let env = Env { code32, ..ENV };
                    let up = walker(env, walk(SegmentId::Ds), 0x1ff - 8, true);
                    walk_faults(
                        model,
                        setup,
                        env,
                        &up,
                        13,
                        &format!("ds limit {name} {size} {store}"),
                    );
                    let down = walker(env, walk(SegmentId::Fs), 0x8008, false);
                    walk_faults(
                        model,
                        setup,
                        env,
                        &down,
                        13,
                        &format!("fs limit {name} {size} {store}"),
                    );
                    if !code32 {
                        for fs_big in [false, true] {
                            let env = Env { fs_big, ..env };
                            let bound = walker(env, walk(SegmentId::Fs), 0xfff8, true);
                            walk_faults(
                                model,
                                setup,
                                env,
                                &bound,
                                13,
                                &format!("fs bound {name} {size} {store} B={fs_big}"),
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn data_limit_faults_at_every_boundary_byte_unpaged() {
    for model in MODELS {
        data_limits(model, false);
    }
}

#[test]
fn data_limit_faults_at_every_boundary_byte_paged() {
    for model in MODELS {
        data_limits(model, true);
    }
}

/// Review (J5a): BP- and EBP-based operands, whose default segment is SS (SDM
/// Vol 1 §3.7.4 Table 3-5 p. 3-22), walked across the stack's edge: an
/// expand-down SS walked down past its limit (B = 0 with 16-bit and 32-bit
/// addresses, B = 1 with 32-bit ones) and an expand-up SS walked up past
/// FFFh raise #SS(0); the same BP walk with a DS override, across DS's limit
/// 1FFh, raises #GP(0) (SDM Vol 3A §7.15 p. 7-24, Interrupts 12 and 13). In
/// 16-bit, 16:32 and 16:32 code with 16-bit addresses (67h), loads and
/// stores of 1, 2 and 4 bytes.
fn bp_limits(model: CpuModel, paged: bool) {
    for (name, setup) in setups(paged) {
        for (code32, addr16) in [(false, true), (true, false), (true, true)] {
            for size in [1u8, 2, 4] {
                for store in [false, true] {
                    let walk = |segment| {
                        if store {
                            Walk::Store(segment, size)
                        } else {
                            Walk::Load(segment, size)
                        }
                    };
                    let what = |kind: &str| {
                        format!("bp {kind} {name} code32={code32} addr16={addr16} {size} {store}")
                    };
                    let mut stacks =
                        vec![(false, true, 0xf008u32, false), (false, false, 0xff8, true)];
                    if !addr16 {
                        stacks.push((true, true, 0xffff_f008, false));
                    }
                    for (stack32, stack_down, start, up) in stacks {
                        let env = Env {
                            code32,
                            stack32,
                            stack_down,
                            ..ENV
                        };
                        let code = walker_on(env, walk(SegmentId::Ss), start, up, true, addr16);
                        walk_faults(
                            model,
                            setup,
                            env,
                            &code,
                            12,
                            &what(&format!("ss B={stack32} down={stack_down}")),
                        );
                    }
                    // The DS override; SS is expand-down, so a missed
                    // override faults with the other vector.
                    let env = Env {
                        code32,
                        stack_down: true,
                        ..ENV
                    };
                    let code = walker_on(env, walk(SegmentId::Ds), 0x1ff - 8, true, true, addr16);
                    walk_faults(model, setup, env, &code, 13, &what("ds override"));
                }
            }
        }
    }
}

#[test]
fn bp_operands_fault_through_ss_and_through_an_override_unpaged() {
    for model in MODELS {
        bp_limits(model, false);
    }
}

#[test]
fn bp_operands_fault_through_ss_and_through_an_override_paged() {
    for model in MODELS {
        bp_limits(model, true);
    }
}

/// Review (J5a): the mix program in a conforming code segment of DPL 0, at
/// CPL 0 and at CPL 3 (SDM Vol 3A §6.8.1.2 p. 6-12: code in a conforming
/// segment runs at its caller's CPL), paged and unpaged, 16-bit and 16:32,
/// in lockstep with the interpreter; compiled code retires at both CPLs.
#[test]
fn a_conforming_code_segment_runs_compiled_at_cpl_0_and_3() {
    for model in MODELS {
        for paged in [false, true] {
            for (name, setup) in setups(paged) {
                let mut forced = MachineJitCounters::default();
                for code32 in [false, true] {
                    for (stack32, stack_down) in [(false, false), (true, true)] {
                        let env = Env {
                            code32,
                            stack32,
                            stack_down,
                            conforming: true,
                            ..ENV
                        };
                        let code = mix(env);
                        for (subject, chain_off) in FAULT_SUBJECTS {
                            let setup = Setup { chain_off, ..setup };
                            for budget in [1u64, 7, 1000] {
                                let what = format!(
                                    "conforming {name} {model:?} {env:?} {subject:?} chain_off={chain_off} budget={budget}"
                                );
                                let (c, stop) = run(
                                    model,
                                    &code,
                                    env,
                                    setup,
                                    subject,
                                    &mut |_| budget,
                                    &nothing,
                                    &what,
                                );
                                ended(&stop, setup, &what);
                                if subject == Subject::Mode(MachineJitMode::Forced) && !chain_off {
                                    add(&mut forced, c);
                                }
                            }
                        }
                    }
                }
                assert!(
                    forced.compiled_retired > 1_000,
                    "{name} {model:?}: {forced:?}"
                );
                if setup.user {
                    assert!(forced.compiled_retired_cpl3 > 1_000, "{name}: {forced:?}");
                }
            }
        }
    }
}

/// A stack walker: `L: <op>; jmp L` (CALL L for the call walk), from ESP
/// `sp`; the RET walk returns to a RET at EIP 202h, whose address fills the
/// stack page.
fn stack_walker(env: Env, op: &str) -> Vec<u8> {
    let mut a = assembler(env);
    let mut top = a.create_label();
    a.set_label(&mut top).unwrap();
    match (op, env.code32) {
        ("push", true) => a.push(eax).unwrap(),
        ("push", false) => a.push(ax).unwrap(),
        ("pop", true) => a.pop(eax).unwrap(),
        ("pop", false) => a.pop(ax).unwrap(),
        ("call", _) => {
            a.call(top).unwrap();
        }
        ("ret", _) => {
            a.jmp(0x202u64).unwrap();
        }
        _ => unreachable!(),
    }
    a.jmp(top).unwrap();
    a.assemble(ENTRY).unwrap()
}

/// Decision-34 §12: #SS(0) on PUSH, POP, CALL and RET at the stack's edges:
/// SP 0 and 1 below an expand-up SS (a word at FFFEh and FFFFh, past the
/// limit FFFh), the limit walked up by POP and RET, and an expand-down
/// stack walked down past its limit, with SS.B = 0 and 1.
fn stack_limits(model: CpuModel, paged: bool) {
    for (name, setup) in setups(paged) {
        for code32 in [false, true] {
            for (stack32, stack_down) in STACKS {
                let env = Env {
                    code32,
                    stack32,
                    stack_down,
                    ..ENV
                };
                let (_, limit, _, _) = stack(env);
                let mask = if stack32 { u64::MAX >> 32 } else { 0xffff };
                // (op, starting SPs): the edge a few operands away.
                let starts: Vec<(&str, Vec<u64>)> = if stack_down {
                    let edge = u64::from(limit) + 1;
                    vec![
                        ("push", vec![edge + 8, edge + 9]),
                        ("call", vec![edge + 8, edge + 9]),
                        ("pop", vec![mask - 7, mask - 6]),
                        ("ret", vec![mask - 7]),
                    ]
                } else {
                    vec![
                        ("push", vec![0x10, 0x11, 0]),
                        ("call", vec![0x10, 0x11, 1]),
                        (
                            "pop",
                            vec![u64::from(limit) - 7, u64::from(limit) - 6, 0xffff],
                        ),
                        ("ret", vec![u64::from(limit) - 7]),
                    ]
                };
                for (op, sps) in starts {
                    let code = stack_walker(env, op);
                    for start in sps {
                        let ret_fill = |vm: &Vm, cpu: &mut Vcpu| {
                            cpu.cpu.gpr[4] = start;
                            vm.write_bytes(u64::from(CS_BASE) + 0x202, &[0xc3]).unwrap();
                            let fill: Vec<u8> = if code32 {
                                (0..0x400).flat_map(|_| 0x202u32.to_le_bytes()).collect()
                            } else {
                                vec![0x02; 0x1000]
                            };
                            vm.write_bytes(0x7000, &fill).unwrap();
                        };
                        for (subject, chain_off) in FAULT_SUBJECTS {
                            let setup = Setup { chain_off, ..setup };
                            for budget in [1u64, 3, 64] {
                                let what = format!(
                                    "stack {op} sp={start:#x} {name} {model:?} {env:?} {subject:?} chain_off={chain_off} budget={budget}"
                                );
                                let (_, stop) = run(
                                    model,
                                    &code,
                                    env,
                                    setup,
                                    subject,
                                    &mut |_| budget,
                                    &ret_fill,
                                    &what,
                                );
                                fault(&stop, 12, &what);
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn stack_limit_faults_on_push_pop_call_and_ret_unpaged() {
    for model in MODELS {
        stack_limits(model, false);
    }
}

#[test]
fn stack_limit_faults_on_push_pop_call_and_ret_paged() {
    for model in MODELS {
        stack_limits(model, true);
    }
}

/// Decision-34 §12: rights and null-selector faults, #GP(0) each, after a
/// few completed instructions of the same block: a load through a null DS,
/// a store to read-only data, a store to GS (readable code), a read and a
/// write through an execute-only CS, and a near JMP, a taken Jcc and a
/// taken LOOP past the CS limit.
#[test]
fn rights_null_and_code_limit_faults() {
    let prefix = |a: &mut CodeAssembler| {
        a.mov(si, 0x10u32).unwrap();
        a.mov(ax, word_ptr(si)).unwrap();
        a.inc(ax).unwrap();
    };
    let build = |f: &dyn Fn(&mut CodeAssembler)| {
        let mut a = CodeAssembler::new(16).unwrap();
        prefix(&mut a);
        f(&mut a);
        a.hlt().unwrap();
        a.assemble(ENTRY).unwrap()
    };
    type Tweak = Box<dyn Fn(&Vm, &mut Vcpu)>;
    let cases: Vec<(&str, Vec<u8>, Tweak)> = vec![
        (
            "null es",
            build(&|a| a.mov(ax, word_ptr(si).es()).unwrap()),
            Box::new(|_, cpu: &mut Vcpu| {
                cpu.cpu.es = 0;
                cpu.cpu.legacy.segments[SegmentId::Es as usize].unusable = 1;
            }),
        ),
        (
            "read-only ds",
            build(&|a| a.mov(word_ptr(si + 2), ax).unwrap()),
            Box::new(|_, cpu: &mut Vcpu| {
                cpu.cpu.legacy.segments[SegmentId::Ds as usize].attributes &= !2;
            }),
        ),
        (
            "code gs",
            build(&|a| a.mov(word_ptr(si).gs(), ax).unwrap()),
            Box::new(|_, _: &mut Vcpu| {}),
        ),
        (
            "execute-only cs read",
            build(&|a| a.mov(ax, word_ptr(0x300).cs()).unwrap()),
            Box::new(|_, cpu: &mut Vcpu| {
                cpu.cpu.legacy.segments[SegmentId::Cs as usize].attributes &= !2;
            }),
        ),
        (
            "cs write",
            build(&|a| a.mov(word_ptr(0x300).cs(), ax).unwrap()),
            Box::new(|_, _: &mut Vcpu| {}),
        ),
        (
            "jmp past cs",
            build(&|a| a.jmp(0x400u64).unwrap()),
            Box::new(|_, cpu: &mut Vcpu| {
                cpu.cpu.legacy.segments[SegmentId::Cs as usize].limit = 0x3ff;
            }),
        ),
        (
            "jcc past cs",
            build(&|a| {
                a.cmp(ax, ax).unwrap();
                a.je(0x400u64).unwrap();
            }),
            Box::new(|_, cpu: &mut Vcpu| {
                cpu.cpu.legacy.segments[SegmentId::Cs as usize].limit = 0x3ff;
            }),
        ),
        (
            "loop past cs",
            build(&|a| {
                a.mov(cx, 5u32).unwrap();
                a.loop_(0x400u64).unwrap();
            }),
            Box::new(|_, cpu: &mut Vcpu| {
                cpu.cpu.legacy.segments[SegmentId::Cs as usize].limit = 0x3ff;
            }),
        ),
    ];
    let mut forced = MachineJitCounters::default();
    for model in MODELS {
        for paged in [false, true] {
            for (setup_name, setup) in setups(paged) {
                for (name, code, tweak) in &cases {
                    for (subject, chain_off) in FAULT_SUBJECTS {
                        let setup = Setup { chain_off, ..setup };
                        for budget in [1u64, 2, 64] {
                            let what = format!(
                                "{name} {setup_name} {model:?} {subject:?} chain_off={chain_off} budget={budget}"
                            );
                            let (c, stop) = run(
                                model,
                                code,
                                ENV,
                                setup,
                                subject,
                                &mut |_| budget,
                                &**tweak,
                                &what,
                            );
                            fault(&stop, 13, &what);
                            if subject == Subject::Mode(MachineJitMode::Forced) && !chain_off {
                                add(&mut forced, c);
                            }
                        }
                    }
                }
            }
        }
    }
    // The faulting instructions defer from compiled blocks: their segment
    // checks are the cause, and the prefix before them ran compiled.
    let segment = MachineJitCounters::DEFER_CAUSE_NAMES
        .iter()
        .position(|n| *n == "segment")
        .unwrap();
    assert!(forced.defer_causes[segment] > 0, "{forced:?}");
    assert!(forced.compiled_retired > 0, "{forced:?}");
}

/// Decision-34 §12, A20: DS based at 105F00h; with A20 off the 80386 and
/// the Intel486 drive A20 low, so the operands reach 5F00h up (paging
/// fixtures map the linear address to itself first).
#[test]
fn a_data_segment_above_one_megabyte_follows_a20() {
    let env = Env {
        ds_high: true,
        ..ENV
    };
    let code = mix(env);
    for model in MODELS {
        for paged in [false, true] {
            for (name, setup) in setups(paged) {
                for a20_off in [false, true] {
                    let setup = Setup { a20_off, ..setup };
                    for (subject, chain_off) in FAULT_SUBJECTS {
                        let setup = Setup { chain_off, ..setup };
                        for budget in [1u64, 7, 1000] {
                            let what = format!(
                                "a20 {name} {model:?} a20_off={a20_off} {subject:?} budget={budget}"
                            );
                            let (_, stop) = run(
                                model,
                                &code,
                                env,
                                setup,
                                subject,
                                &mut |_| budget,
                                &nothing,
                                &what,
                            );
                            ended(&stop, setup, &what);
                        }
                    }
                }
            }
        }
    }
}

/// Decision-34 §12: a store into a compiled block from another page, with
/// CS base F00h. The loop at linear 1000h patches the immediate of `mov ax,
/// imm; ret` at linear 5000h (EIP 4100h) through ES (base 0) before every
/// near call to it; BX sums what the routine returns.
#[test]
fn a_store_into_a_routine_on_another_page_is_fetched() {
    for code32 in [false, true] {
        let env = Env { code32, ..ENV };
        let mut a = assembler(env);
        let mut top = a.create_label();
        if code32 {
            a.mov(ecx, 30u32).unwrap();
            a.xor(ebx, ebx).unwrap();
            a.set_label(&mut top).unwrap();
            a.mov(dword_ptr(0x5001).es(), ecx).unwrap();
            a.call(0x4100u64).unwrap();
            a.add(ebx, eax).unwrap();
            a.loop_(top).unwrap();
        } else {
            a.mov(cx, 30u32).unwrap();
            a.xor(bx, bx).unwrap();
            a.set_label(&mut top).unwrap();
            a.mov(word_ptr(0x5001).es(), cx).unwrap();
            a.call(0x4100u64).unwrap();
            a.add(bx, ax).unwrap();
            a.loop_(top).unwrap();
        }
        a.hlt().unwrap();
        let code = a.assemble(ENTRY).unwrap();
        let routine: &[u8] = if code32 {
            &[0xb8, 0, 0, 0, 0, 0xc3]
        } else {
            &[0xb8, 0, 0, 0xc3]
        };
        let extra = |vm: &Vm, cpu: &mut Vcpu| {
            vm.write_bytes(0x5000, routine).unwrap();
            let cache = &mut cpu.cpu.legacy.segments[SegmentId::Es as usize];
            cache.base = 0;
            cache.limit = 0xffff;
        };
        for model in MODELS {
            for paged in [false, true] {
                for (name, setup) in setups(paged) {
                    for (subject, chain_off) in SUBJECTS {
                        let setup = Setup { chain_off, ..setup };
                        for budget in [1u64, 7, 1000] {
                            let what = format!(
                                "smc {name} {model:?} code32={code32} {subject:?} chain_off={chain_off} budget={budget}"
                            );
                            let (_, stop) = run(
                                model,
                                &code,
                                env,
                                setup,
                                subject,
                                &mut |_| budget,
                                &extra,
                                &what,
                            );
                            ended(&stop, setup, &what);
                        }
                    }
                }
            }
        }
    }
}

/// `mov cx, 12; L: call sub; dec cx; jz done; test cl, 1; jnz odd; jmp far
/// a:L; odd: jmp far b:L; done: hlt; sub: inc ax; ret`. L is EIP 103h.
fn far_loop(a_sel: u16, b_sel: u16) -> Vec<u8> {
    let mut a = CodeAssembler::new(16).unwrap();
    let mut sub = a.create_label();
    let mut odd = a.create_label();
    let mut done = a.create_label();
    a.mov(cx, 12u32).unwrap();
    let mut top = a.create_label();
    a.set_label(&mut top).unwrap();
    a.call(sub).unwrap();
    a.dec(cx).unwrap();
    a.je(done).unwrap();
    a.test(cl, 1).unwrap();
    a.jne(odd).unwrap();
    a.db(&[0xea, 0x03, 0x01]).unwrap();
    a.dw(&[a_sel]).unwrap();
    a.set_label(&mut odd).unwrap();
    a.db(&[0xea, 0x03, 0x01]).unwrap();
    a.dw(&[b_sel]).unwrap();
    a.set_label(&mut done).unwrap();
    a.hlt().unwrap();
    a.set_label(&mut sub).unwrap();
    a.inc(ax).unwrap();
    a.ret().unwrap();
    a.assemble(ENTRY).unwrap()
}

/// Decision-34 §§4, 7 and 12: the same bytes at the same EIP reached
/// through two code descriptors with one base and different limits (FFFFh
/// and 3FFh). Far JMPs alternate between them, so each turn's CS differs
/// from the last unit's: the units are keyed by the whole CS cache (two
/// units per block), the return ring is emptied when the cache changes, and
/// a RET_LINK's slot is filled only under its own CS. Against the run that
/// jumps through one descriptor, the two-descriptor run compiles more.
#[test]
fn two_code_descriptors_key_their_own_units() {
    for model in MODELS {
        for paged in [false, true] {
            for (name, setup) in setups(paged) {
                let rpl = if setup.user { 3 } else { 0 };
                let one = far_loop(CS1 | rpl, CS1 | rpl);
                let two = far_loop(CS1 | rpl, CS2 | rpl);
                let mut compiled = [0; 2];
                for (index, code) in [&one, &two].into_iter().enumerate() {
                    for (subject, chain_off) in SUBJECTS {
                        let setup = Setup { chain_off, ..setup };
                        for budget in [1u64, 7, 1000] {
                            let what = format!(
                                "far {index} {name} {model:?} {subject:?} chain_off={chain_off} budget={budget}"
                            );
                            let (c, stop) = run(
                                model,
                                code,
                                ENV,
                                setup,
                                subject,
                                &mut |_| budget,
                                &nothing,
                                &what,
                            );
                            ended(&stop, setup, &what);
                            if subject == Subject::Mode(MachineJitMode::Forced)
                                && !chain_off
                                && budget == 1000
                            {
                                assert!(c.compiled_retired > 0, "{what}: {c:?}");
                                compiled[index] = c.compiled;
                            }
                        }
                    }
                }
                assert!(compiled[1] > compiled[0], "{name} {model:?}: {compiled:?}");
            }
        }
    }
}

/// Decision-34 §12: one routine called under 64 data segments (each call
/// loads DS from the next selector; since J5b the load completes in the
/// compiled caller, `machine_j5b_loads`). Units are keyed without the data
/// caches, so the routine and the loop compile as often as under one data
/// segment, and the results agree.
#[test]
fn shared_code_under_many_data_segments_compiles_once() {
    let build = |step: u16| {
        let mut a = CodeAssembler::new(16).unwrap();
        let mut top = a.create_label();
        let mut sub = a.create_label();
        a.mov(cx, 64u32).unwrap();
        a.mov(dx, 0x50u32).unwrap();
        a.xor(bx, bx).unwrap();
        a.set_label(&mut top).unwrap();
        a.mov(ds, dx).unwrap();
        a.call(sub).unwrap();
        a.add(dx, u32::from(step)).unwrap();
        a.dec(cx).unwrap();
        a.jne(top).unwrap();
        a.hlt().unwrap();
        a.set_label(&mut sub).unwrap();
        a.mov(ax, word_ptr(0)).unwrap();
        a.add(bx, ax).unwrap();
        a.add(word_ptr(2), ax).unwrap();
        a.ret().unwrap();
        a.assemble(ENTRY).unwrap()
    };
    for model in MODELS {
        for paged in [false, true] {
            for (name, setup) in setups(paged) {
                let rpl = u8::from(setup.user) * 3;
                let mut compiled = [0; 2];
                for (index, step) in [0u16, 8].into_iter().enumerate() {
                    let mut code = build(step);
                    // `mov dx, 50h | RPL`.
                    let at = code.iter().position(|&b| b == 0xba).unwrap();
                    code[at + 1] |= rpl;
                    for (subject, chain_off) in SUBJECTS {
                        let setup = Setup { chain_off, ..setup };
                        for budget in [1u64, 1000] {
                            let what = format!(
                                "many ds step={step} {name} {model:?} {subject:?} chain_off={chain_off} budget={budget}"
                            );
                            let (c, stop) = run(
                                model,
                                &code,
                                ENV,
                                setup,
                                subject,
                                &mut |_| budget,
                                &nothing,
                                &what,
                            );
                            ended(&stop, setup, &what);
                            if subject == Subject::Mode(MachineJitMode::Forced)
                                && !chain_off
                                && budget == 1000
                            {
                                assert!(c.compiled_retired > 0, "{what}: {c:?}");
                                compiled[index] = c.compiled;
                            }
                        }
                    }
                }
                assert_eq!(compiled[0], compiled[1], "{name} {model:?}");
            }
        }
    }
}

/// Decision-34 §2 and Q7: the 80286 and CPL 1 compile nothing in the same
/// Segmented state.
#[test]
fn the_80286_and_cpl_1_compile_nothing() {
    let code = mix(ENV);
    let (c, _) = run(
        CpuModel::I80286,
        &code,
        ENV,
        UNPAGED,
        Subject::Mode(MachineJitMode::Forced),
        &mut |_| 1000,
        &nothing,
        "80286",
    );
    assert_eq!(c.compiled_retired, 0, "{c:?}");
    assert_eq!(c.compiled, 0, "{c:?}");
    let cpl1 = |_: &Vm, cpu: &mut Vcpu| {
        cpu.cpu.legacy.cpl = 1;
        for cache in cpu.cpu.legacy.segments.iter_mut() {
            cache.attributes = (cache.attributes & !0x60) | 0x20;
        }
        let c = &mut cpu.cpu;
        for selector in [
            &mut c.cs, &mut c.ds, &mut c.es, &mut c.ss, &mut c.fs, &mut c.gs,
        ] {
            *selector = (*selector & !3) | 1;
        }
    };
    let (c, _) = run(
        CpuModel::I80386,
        &code,
        ENV,
        UNPAGED,
        Subject::Mode(MachineJitMode::Forced),
        &mut |_| 1000,
        &cpl1,
        "cpl 1",
    );
    assert_eq!(c.compiled_retired, 0, "{c:?}");
}

/// The stack shape of an embedder's 16-bit CPL-3 code: SS.B = 0 with ESP's
/// upper half non-zero, EBP's too; segment pushes and pops, POP r16, near
/// CALL and RET, a far return with an immediate, BP-based operands and
/// ENTER/LEAVE. A 16-bit stack uses SP and leaves ESP's upper half as it is
/// (80386 PRM §17.1.3 pp. 17-1-17-2; SDM Vol 2B POP, "Operation"), and BP
/// addressing uses BP alone (SDM Vol 2A §2.1.5 Table 2-1).
fn upper_half_program() -> Vec<u8> {
    let mut a = CodeAssembler::new(16).unwrap();
    let mut top = a.create_label();
    let mut near = a.create_label();
    let mut far = a.create_label();
    a.mov(cx, 12u32).unwrap();
    a.set_label(&mut top).unwrap();
    a.push(ds).unwrap();
    a.push(es).unwrap();
    a.pop(ax).unwrap();
    a.pop(bx).unwrap();
    a.push(ds).unwrap();
    a.pop(ds).unwrap();
    a.push(es).unwrap();
    a.pop(es).unwrap();
    a.push(fs).unwrap();
    a.pop(fs).unwrap();
    a.push(gs).unwrap();
    a.pop(gs).unwrap();
    a.push(ax).unwrap();
    a.push(bx).unwrap();
    a.pop(dx).unwrap();
    a.pop(dx).unwrap();
    a.call(near).unwrap();
    a.push(0x1234u32).unwrap();
    a.push(cs).unwrap();
    a.call(far).unwrap();
    a.mov(bp, sp).unwrap();
    a.mov(word_ptr(bp - 2), ax).unwrap();
    a.add(ax, word_ptr(bp - 2)).unwrap();
    a.mov(si, 0u32).unwrap();
    a.add(dx, word_ptr(bp + si - 4)).unwrap();
    a.enter(4u32, 0u32).unwrap();
    a.mov(word_ptr(bp - 2), dx).unwrap();
    a.leave().unwrap();
    a.dec(cx).unwrap();
    a.jne(top).unwrap();
    a.hlt().unwrap();
    a.set_label(&mut near).unwrap();
    a.inc(ax).unwrap();
    a.ret().unwrap();
    a.set_label(&mut far).unwrap();
    a.add(ax, 3).unwrap();
    a.retf_1(2u32).unwrap();
    a.assemble(ENTRY).unwrap()
}

/// Review of the landed J5a: a 16-bit stack (SS.B = 0) with garbage in
/// ESP's and EBP's upper halves, expand-up and expand-down, under non-zero
/// CS and SS bases, paged and unpaged, CPL 0 and 3, in lockstep.
#[test]
fn a_16_bit_stack_ignores_the_upper_halves_of_esp_and_ebp() {
    let mut forced = MachineJitCounters::default();
    for model in MODELS {
        for paged in [false, true] {
            for (name, setup) in setups(paged) {
                for stack_down in [false, true] {
                    let env = Env { stack_down, ..ENV };
                    let code = upper_half_program();
                    let upper = |_: &Vm, cpu: &mut Vcpu| {
                        cpu.cpu.gpr[4] |= 0x0050_0000;
                        cpu.cpu.gpr[5] = 0x0137_0000;
                    };
                    for (subject, chain_off) in FAULT_SUBJECTS {
                        let setup = Setup { chain_off, ..setup };
                        for budget in [1u64, 3, 1000] {
                            let what = format!(
                                "upper half {name} {model:?} down={stack_down} {subject:?} chain_off={chain_off} budget={budget}"
                            );
                            let (c, stop) = run(
                                model,
                                &code,
                                env,
                                setup,
                                subject,
                                &mut |_| budget,
                                &upper,
                                &what,
                            );
                            ended(&stop, setup, &what);
                            if subject == Subject::Mode(MachineJitMode::Forced) && !chain_off {
                                add(&mut forced, c);
                            }
                        }
                    }
                }
            }
        }
    }
    assert!(forced.compiled_retired > 1_000, "{forced:?}");
}

/// A second stack segment: base 7000h like SS, limit FFFFh.
const SS2: u16 = 0x258;

/// Two XCHGs of AX with the stack word at `[bp + disp]`, which leave both as
/// they were: an XCHG with memory is locked (SDM Vol 2B XCHG) and defers
/// in compiled code. Since J5b a POP DS completes compiled (decision-34
/// §5), so the chained-defer witnesses defer here, before it: the rest the
/// interpreter would walk holds the stack proofs of the BP operand, the
/// POP DS and the RET.
fn locked_pair(a: &mut CodeAssembler, disp: i32) {
    a.xchg(word_ptr(bp + disp), ax).unwrap();
    a.xchg(word_ptr(bp + disp), ax).unwrap();
}

/// `call a` three times under SS, then MOV SS to [`SS2`] with ESP 00508E7Eh
/// (SP past SS's limit FFFh) and three more calls; `a: add ax, 1; jmp b`,
/// `b: push ds; push dx; push ax; pop ax; pop dx; mov bp, sp; xchg [bp],
/// ax; xchg [bp], ax; pop ds; ret`. The JMP chains A into B; the POPs of AX
/// and DX complete compiled, the first XCHG defers (`locked_pair`). With `data`, MOV DS to the first [`MANY`] selector (base
/// 6000h) instead, and B is `b: inc bx; xchg [10h], ax; ret`: the XCHG with memory
/// defers (a locked operand) and must exchange at 6010h, not at DS's old
/// 5F10h.
fn second_stack_program(rpl: u16, data: bool) -> Vec<u8> {
    let mut a = CodeAssembler::new(16).unwrap();
    let mut first = a.create_label();
    let mut second = a.create_label();
    let mut sub = a.create_label();
    let mut next = a.create_label();
    a.mov(cx, 3u32).unwrap();
    a.set_label(&mut first).unwrap();
    a.call(sub).unwrap();
    a.loop_(first).unwrap();
    if data {
        a.mov(dx, u32::from(MANY | rpl)).unwrap();
        a.mov(ds, dx).unwrap();
    } else {
        a.mov(dx, u32::from(SS2 | rpl)).unwrap();
        a.mov(ss, dx).unwrap();
        // SP 8E7Eh, ESP's upper half 0050h, as the embedder's 16-bit task
        // left it (SS.B = 0 ignores it).
        a.mov(esp, 0x0050_8e7eu32).unwrap();
    }
    a.mov(cx, 3u32).unwrap();
    a.set_label(&mut second).unwrap();
    a.call(sub).unwrap();
    a.loop_(second).unwrap();
    a.hlt().unwrap();
    a.set_label(&mut sub).unwrap();
    a.add(ax, 1).unwrap();
    a.jmp(next).unwrap();
    a.set_label(&mut next).unwrap();
    if data {
        a.inc(bx).unwrap();
        a.xchg(word_ptr(0x10), ax).unwrap();
    } else {
        a.push(ds).unwrap();
        a.push(dx).unwrap();
        a.push(ax).unwrap();
        a.pop(ax).unwrap();
        a.pop(dx).unwrap();
        a.mov(bp, sp).unwrap();
        locked_pair(&mut a, 0);
        a.pop(ds).unwrap();
    }
    a.ret().unwrap();
    a.assemble(ENTRY).unwrap()
}

/// Review of the landed J5a (an embedder's boot): a compiled unit's key does
/// not name the data and stack caches, so a unit entered under another SS
/// chains through a slot filled under the first one. The chained block's
/// deferred instruction must then run under the stack segment it executes
/// in, not under the one the slot's IR was lifted with: POP DS at SP 8E7Eh
/// is within SS2's limit (80386 PRM §17.1.3; SDM Vol 2B POP, "Operation"),
/// and an XCHG after a DS reload exchanges through the new DS cache (an
/// unpaged lift bakes the data caches too). Each variant asserts that a
/// chained DEFER ended its turn on the changed identity
/// (`chained_defers[1]`), and each fails when the rest is walked instead
/// (xj-to9.108), but the paged DS reload: its identity names CS and SS only,
/// and the rest is walked in the turn (decision-34 §7, J5a note 8).
#[test]
fn a_chained_block_defers_under_the_live_segment_caches() {
    for (model, data) in MODELS.into_iter().flat_map(|m| [(m, false), (m, true)]) {
        for paged in [false, true] {
            for (name, setup) in setups(paged) {
                let rpl = if setup.user { 3 } else { 0 };
                let code = second_stack_program(rpl, data);
                let what = format!("second stack data={data} {name} {model:?}");
                let forced = chained_defer_variant(model, &code, setup, &second_stack, &what);
                // A paged identity names CS and SS only (`paging::State::baked`):
                // after a DS reload the slot's IR checks DS live, and its rest
                // is walked in the turn. Every other variant changed what the
                // slot's IR baked, and its DEFER ended the turn.
                if data && paged {
                    assert_eq!(forced.chained_defers[1], 0, "{what}: {forced:?}");
                } else {
                    assert!(forced.chained_defers[1] > 0, "{what}: {forced:?}");
                }
                // The calls before the change defer under the slot's identity.
                assert!(forced.chained_defers[0] > 0, "{what}: {forced:?}");
                assert!(forced.compiled_retired > 0, "{what}: {forced:?}");
            }
        }
    }
}

/// [`SS2`]'s descriptor at the CPL.
fn second_stack(vm: &Vm, cpu: &mut Vcpu) {
    let dpl = u16::from(cpu.cpu.legacy.cpl) << 5;
    fixture::descriptor(vm, GDT + u64::from(SS2), 0x7000, 0xffff, 0x93 | dpl);
}

/// One variant of a chained-defer witness: `code` with `extra` in lockstep
/// under every subject, chains on and off, at budgets 1, 7 and 1000; the
/// Forced counters with chains on.
fn chained_defer_variant(
    model: CpuModel,
    code: &[u8],
    setup: Setup,
    extra: &dyn Fn(&Vm, &mut Vcpu),
    what: &str,
) -> MachineJitCounters {
    let mut forced = MachineJitCounters::default();
    for (subject, chain_off) in SUBJECTS {
        let setup = Setup { chain_off, ..setup };
        for budget in [1u64, 7, 1000] {
            let what = format!("{what} {subject:?} chain_off={chain_off} budget={budget}");
            let (c, stop) = run(
                model,
                code,
                ENV,
                setup,
                subject,
                &mut |_| budget,
                extra,
                &what,
            );
            ended(&stop, setup, &what);
            if subject == Subject::Mode(MachineJitMode::Forced) && !chain_off {
                add(&mut forced, c);
            }
        }
    }
    forced
}

/// Six calls of `b: push ds; push dx; push ax; pop ax; pop dx; mov bp, sp;
/// xchg [bp], ax; xchg [bp], ax; pop ds; ret` through `a: add ax, 1; jmp
/// b` on one stack: the shape of
/// [`second_stack_program`] without the stack change.
fn one_stack_program() -> Vec<u8> {
    let mut a = CodeAssembler::new(16).unwrap();
    let mut top = a.create_label();
    let mut sub = a.create_label();
    let mut next = a.create_label();
    a.mov(cx, 6u32).unwrap();
    a.set_label(&mut top).unwrap();
    a.call(sub).unwrap();
    a.loop_(top).unwrap();
    a.hlt().unwrap();
    a.set_label(&mut sub).unwrap();
    a.add(ax, 1).unwrap();
    a.jmp(next).unwrap();
    a.set_label(&mut next).unwrap();
    a.push(ds).unwrap();
    a.push(dx).unwrap();
    a.push(ax).unwrap();
    a.pop(ax).unwrap();
    a.pop(dx).unwrap();
    a.mov(bp, sp).unwrap();
    locked_pair(&mut a, 0);
    a.pop(ds).unwrap();
    a.ret().unwrap();
    a.assemble(ENTRY).unwrap()
}

/// Decision-34 §7 (J5a note 8): a DEFER in a chained Segmented block whose
/// slot was filled under the live identity walks the rest of its block in
/// the same turn (`chained_defers[0]`), and none ends a turn
/// (`chained_defers[1]`): the stack proofs hold. After MOV SS to
/// another stack ([`second_stack_program`]) the same DEFER ends the turn.
/// Both in lockstep with the interpreter, unpaged and paged, CPL 0 and 3.
#[test]
fn a_chained_defer_walks_on_under_an_unchanged_identity() {
    for model in MODELS {
        for paged in [false, true] {
            for (name, setup) in setups(paged) {
                let what = format!("one stack {name} {model:?}");
                let forced =
                    chained_defer_variant(model, &one_stack_program(), setup, &nothing, &what);
                assert!(forced.chained_defers[0] > 0, "{what}: {forced:?}");
                assert_eq!(forced.chained_defers[1], 0, "{what}: {forced:?}");
                let rpl = if setup.user { 3 } else { 0 };
                let what = format!("changed stack {name} {model:?}");
                let forced = chained_defer_variant(
                    model,
                    &second_stack_program(rpl, false),
                    setup,
                    &second_stack,
                    &what,
                );
                assert!(forced.chained_defers[1] > 0, "{what}: {forced:?}");
            }
        }
    }
}

/// `call a` three times, then MOV ES to the second [`MANY`] selector (base
/// 6004h, ES's was 6000h), a store of 1234h at ES:[10h] and three more
/// calls; `a: add ax, 1; jmp b`, `b: inc bx; xchg [10h], ax; mov si,
/// es:[10h]; add di, si; ret`. The JMP chains A into B; the XCHG defers (a
/// locked operand) under a DS proof that still holds, and the only stale
/// proof of the rest is the later MOV's ES one.
fn later_stale_program(rpl: u16) -> Vec<u8> {
    let mut a = CodeAssembler::new(16).unwrap();
    let mut first = a.create_label();
    let mut second = a.create_label();
    let mut sub = a.create_label();
    let mut next = a.create_label();
    a.mov(cx, 3u32).unwrap();
    a.set_label(&mut first).unwrap();
    a.call(sub).unwrap();
    a.loop_(first).unwrap();
    a.mov(dx, u32::from((MANY + 8) | rpl)).unwrap();
    a.mov(es, dx).unwrap();
    a.mov(word_ptr(0x10).es(), 0x1234u32).unwrap();
    a.mov(cx, 3u32).unwrap();
    a.set_label(&mut second).unwrap();
    a.call(sub).unwrap();
    a.loop_(second).unwrap();
    a.hlt().unwrap();
    a.set_label(&mut sub).unwrap();
    a.add(ax, 1).unwrap();
    a.jmp(next).unwrap();
    a.set_label(&mut next).unwrap();
    a.inc(bx).unwrap();
    a.xchg(word_ptr(0x10), ax).unwrap();
    a.mov(si, word_ptr(0x10).es()).unwrap();
    a.add(di, si).unwrap();
    a.ret().unwrap();
    a.assemble(ENTRY).unwrap()
}

/// Decision-34 §7 (J5a note 9): `stale_proofs` tests every proof of the
/// rest a chained DEFER would walk, not only the deferred instruction's. An
/// unpaged lift baked ES, so after the ES reload the chained XCHG's DEFER
/// ends the turn, and the later MOV reads ES:[10h] at the new base (SDM
/// Vol 3A §3.4.3: a segment register load replaces the cache). A paged lift
/// checks ES live, and the rest is walked in the turn. In lockstep,
/// unpaged and paged, CPL 0 and 3, on the 386 and 486.
#[test]
fn a_stale_proof_after_the_deferred_instruction_ends_the_turn() {
    for model in MODELS {
        for paged in [false, true] {
            for (name, setup) in setups(paged) {
                let rpl = if setup.user { 3 } else { 0 };
                let what = format!("later stale {name} {model:?}");
                let forced =
                    chained_defer_variant(model, &later_stale_program(rpl), setup, &nothing, &what);
                if paged {
                    assert_eq!(forced.chained_defers[1], 0, "{what}: {forced:?}");
                } else {
                    assert!(forced.chained_defers[1] > 0, "{what}: {forced:?}");
                }
                assert!(forced.chained_defers[0] > 0, "{what}: {forced:?}");
            }
        }
    }
}

/// A third stack segment: base 10000h, limit FFFFh.
const SS3: u16 = 0x260;

/// An embedder's DOS-extender startup: one call site calls `r` three times
/// on one 16-bit stack (base C000h, limit FFFFh, SP F00h), then, after MOV
/// SS to [`SS3`] (base 10000h) with ESP `upper` | 215Ah, three more times;
/// `r: push bp; mov bp, sp; push MANY; xchg [bp-2], ax; xchg [bp-2], ax;
/// pop ds; pop bp; ret`. The CALL chains into R through the slot filled on
/// the first stack; R's PUSH writes the selector through the live SS, and
/// its first XCHG defers (`locked_pair`), before the POP DS.
fn pop_ds_routine_program(rpl: u16, upper: u32) -> Vec<u8> {
    let mut a = CodeAssembler::new(16).unwrap();
    let mut top = a.create_label();
    let mut call = a.create_label();
    let mut routine = a.create_label();
    a.mov(cx, 6u32).unwrap();
    a.set_label(&mut top).unwrap();
    a.cmp(cx, 3).unwrap();
    a.jne(call).unwrap();
    a.mov(dx, u32::from(SS3 | rpl)).unwrap();
    a.mov(ss, dx).unwrap();
    a.mov(esp, upper | 0x215a).unwrap();
    a.set_label(&mut call).unwrap();
    a.call(routine).unwrap();
    a.loop_(top).unwrap();
    a.hlt().unwrap();
    a.set_label(&mut routine).unwrap();
    a.push(bp).unwrap();
    a.mov(bp, sp).unwrap();
    a.push(i32::from(MANY | rpl)).unwrap();
    locked_pair(&mut a, -2);
    a.pop(ds).unwrap();
    a.pop(bp).unwrap();
    a.ret().unwrap();
    a.assemble(ENTRY).unwrap()
}

/// Review of the landed J5a (an embedder's DOS-extender startup): the same
/// mechanism as [`a_chained_block_defers_under_the_live_segment_caches`]
/// with the stale stack proof naming another base: the deferred POP DS
/// read its selector at the old stack's address, found zero and loaded a
/// null DS. Unpaged and paged, CPL 0 and 3, ESP's upper half zero and
/// 0050h; DS must be the pushed selector (SDM Vol 2B POP, "Operation").
/// Each variant asserts that a chained DEFER ended its turn
/// (`chained_defers[1]`), and each fails when the rest is walked instead.
#[test]
fn a_chained_pop_ds_reads_the_selector_from_the_live_stack() {
    for model in MODELS {
        for paged in [false, true] {
            for (name, setup) in setups(paged) {
                let rpl = if setup.user { 3 } else { 0 };
                for upper in [0u32, 0x0050_0000] {
                    let code = pop_ds_routine_program(rpl, upper);
                    let what = format!("pop ds {name} {model:?} upper={upper:#x}");
                    let forced = chained_defer_variant(model, &code, setup, &pop_ds_stacks, &what);
                    assert!(forced.chained_defers[1] > 0, "{what}: {forced:?}");
                    assert!(forced.compiled_retired > 0, "{what}: {forced:?}");
                }
            }
        }
    }
}

/// SS at base C000h, limit FFFFh, and [`SS3`]'s descriptor, at the CPL.
fn pop_ds_stacks(vm: &Vm, cpu: &mut Vcpu) {
    let dpl = u16::from(cpu.cpu.legacy.cpl) << 5;
    let cache = &mut cpu.cpu.legacy.segments[SegmentId::Ss as usize];
    cache.base = 0xc000;
    cache.limit = 0xffff;
    fixture::descriptor(vm, GDT + u64::from(SS), 0xc000, 0xffff, 0x93 | dpl);
    fixture::descriptor(vm, GDT + u64::from(SS3), 0x1_0000, 0xffff, 0x93 | dpl);
}

// Decision-30 §3 includes LEAVE. Decision-34 keeps the ordinary-walk
// requirement: unpaged Segmented LEAVE remains an interpreted singleton.
#[test]
fn leave_entry_matches_the_interpreter_at_every_budget() {
    for model in MODELS {
        for code32 in [false, true] {
            for (stack32, stack_down) in STACKS {
                let env = Env {
                    code32,
                    stack32,
                    stack_down,
                    ..ENV
                };
                let (_, _, _, top) = stack(env);
                for size in [2, 4] {
                    let mut code = vec![];
                    if (size == 4) != code32 {
                        code.push(0x66);
                    }
                    code.extend([0xc9, 0xf4]);
                    for paged in [false, true] {
                        for (name, setup) in setups(paged) {
                            for budget in 1..=8 {
                                let extra = |vm: &Vm, cpu: &mut Vcpu| {
                                    // Nonzero upper EBP and ESP distinguish stack width
                                    // from operand width (SDM Vol 2A §3.3 LEAVE).
                                    cpu.cpu.gpr[5] = top | if stack32 { 0 } else { 0x1234_0000 };
                                    cpu.cpu.gpr[4] |= if stack32 { 0 } else { 0x5678_0000 };
                                    vm.write_bytes(0x7f00, &0x8765_4321u32.to_le_bytes())
                                        .unwrap();
                                };
                                let what = format!(
                                    "leave {model:?} {env:?} size={size} {name} budget={budget}"
                                );
                                let (c, stop) = run(
                                    model,
                                    &code,
                                    env,
                                    setup,
                                    Subject::Mode(MachineJitMode::Forced),
                                    &mut |_| budget,
                                    &extra,
                                    &what,
                                );
                                ended(&stop, setup, &what);
                                assert_eq!(
                                    c.entries,
                                    u64::from(paged && budget > 1),
                                    "{what}: {c:?}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn leave_limits_and_pages_defer_before_either_register_commit() {
    use super::machine_j1_lockstep::{NOT_PRESENT, SUPERVISOR};
    for model in MODELS {
        for (stack32, stack_down) in STACKS {
            let env = Env {
                stack32,
                stack_down,
                ..ENV
            };
            let (_, limit, _, top) = stack(env);
            let bound = if stack32 { u32::MAX } else { 0xffff };
            for size in [2u8, 4] {
                let code = if size == 2 {
                    vec![0xc9, 0xf4]
                } else {
                    vec![0x66, 0xc9, 0xf4]
                };
                let offsets = if stack_down {
                    [limit, bound - u32::from(size) + 2]
                } else {
                    [limit - u32::from(size) + 2, bound]
                };
                for (name, setup) in setups(true) {
                    for (offset, page) in offsets
                        .into_iter()
                        .map(|o| (u64::from(o), None))
                        .chain([(top, Some(NOT_PRESENT)), (top, Some(SUPERVISOR))])
                    {
                        if page == Some(SUPERVISOR) && !setup.user {
                            continue;
                        }
                        for budget in 1..=8 {
                            let extra = |_: &Vm, cpu: &mut Vcpu| {
                                cpu.cpu.gpr[5] = offset | if stack32 { 0 } else { 0x1234_0000 };
                                if let Some(page) = page {
                                    cpu.cpu.legacy.segments[3].base =
                                        (page as u32).wrapping_sub(offset as u32);
                                }
                            };
                            let what = format!("leave fault {model:?} {env:?} size={size} {name} offset={offset:x} page={page:?} budget={budget}");
                            let (c, stop) = run(
                                model,
                                &code,
                                env,
                                setup,
                                Subject::Mode(MachineJitMode::Forced),
                                &mut |_| budget,
                                &extra,
                                &what,
                            );
                            if page.is_some() {
                                assert!(
                                    matches!(
                                        stop,
                                        StepStop::Exit(Exit::Exception { vector: 14, .. })
                                    ),
                                    "{what}: {stop:?}"
                                );
                            } else {
                                fault(&stop, 12, &what);
                            }
                            if budget > 1 {
                                assert!(c.compiled > 0 && c.helper_defers > 0, "{what}: {c:?}");
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn leave_warm_loops_retire_compiled_with_live_stack_segments() {
    for model in MODELS {
        for code32 in [false, true] {
            for (stack32, stack_down) in STACKS {
                let env = Env {
                    code32,
                    stack32,
                    stack_down,
                    ..ENV
                };
                let mut a = assembler(env);
                let mut top = a.create_label();
                a.mov(cx, 12u32).unwrap();
                a.set_label(&mut top).unwrap();
                if code32 {
                    a.push(ebp).unwrap();
                    a.mov(ebp, esp).unwrap();
                } else if stack32 {
                    a.push(bp).unwrap();
                    a.mov(ebp, esp).unwrap();
                } else {
                    a.push(bp).unwrap();
                    a.mov(bp, sp).unwrap();
                }
                a.leave().unwrap();
                a.dec(cx).unwrap();
                a.jne(top).unwrap();
                a.hlt().unwrap();
                let code = a.assemble(ENTRY).unwrap();
                for (name, setup) in setups(true) {
                    for budget in 1..=12 {
                        let what = format!("leave loop {model:?} {env:?} {name} budget={budget}");
                        let extra = |_: &Vm, cpu: &mut Vcpu| {
                            if !stack32 {
                                cpu.cpu.gpr[4] |= 0x5678_0000;
                                cpu.cpu.gpr[5] = 0x1234_0000;
                            }
                        };
                        let (c, stop) = run(
                            model,
                            &code,
                            env,
                            setup,
                            Subject::Mode(MachineJitMode::Forced),
                            &mut |_| budget,
                            &extra,
                            &what,
                        );
                        ended(&stop, setup, &what);
                        if budget >= 6 {
                            assert!(c.compiled_retired >= 24, "{what}: {c:?}");
                            assert_eq!(c.unconditional_defers, 0, "{what}: {c:?}");
                            assert!(c.helper_defers <= 2, "{what}: {c:?}");
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn leave_rechecks_a_reloaded_stack_limit_with_a_warm_translation() {
    use super::machine_j1_lockstep::{machine, same, same_memory, SPANS};
    use x86jit_core::StepOptions;
    use x86jit_cranelift::JitBackend;
    for model in MODELS {
        for (stack32, stack_down) in STACKS {
            let env = Env {
                stack32,
                stack_down,
                ..ENV
            };
            let (_, _, _, top) = stack(env);
            for (_, setup) in setups(true) {
                for budget in 1..=8 {
                    let code = [0xc9, 0xf4];
                    let (avm, mut a) = machine(
                        JitBackend::new(),
                        model,
                        &code,
                        Subject::Mode(MachineJitMode::Forced),
                        setup,
                        7,
                    );
                    let (bvm, mut b) = machine(
                        JitBackend::new(),
                        model,
                        &code,
                        Subject::Mode(MachineJitMode::Off),
                        setup,
                        7,
                    );
                    for (vm, cpu) in [(&avm, &mut a), (&bvm, &mut b)] {
                        segmented(vm, cpu, env);
                        cpu.cpu.gpr[5] = top;
                        let saved = cpu.cpu.clone();
                        for _ in 0..3 {
                            cpu.cpu = saved.clone();
                            cpu.run_steps(vm, 2, StepOptions::default()).unwrap();
                        }
                        cpu.cpu = saved;
                        cpu.cpu.legacy.segments[3].limit = if stack_down {
                            top as u32
                        } else {
                            top as u32 - 1
                        };
                    }
                    assert!(a.machine_jit_counters_for_test().compiled_retired > 0);
                    let ar = a.run_steps(&avm, budget, StepOptions::default()).unwrap();
                    let br = b.run_steps(&bvm, budget, StepOptions::default()).unwrap();
                    let what = format!(
                        "warm leave {model:?} {env:?} user={} budget={budget}",
                        setup.user
                    );
                    assert_eq!(format!("{ar:?}"), format!("{br:?}"), "{what}");
                    fault(ar.stop(), 12, &what);
                    same(&a, &b, &what);
                    same_memory(&avm, &bvm, &SPANS, &what);
                }
            }
        }
    }
}
