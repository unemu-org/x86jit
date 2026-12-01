//! Decision-34 §5 (J5b): DS, ES, FS and GS loads inside compiled Machine
//! blocks, against the interpreter in lockstep at every `run_steps` call
//! (`machine_j34_paged::lockstep`: the stop, the steps, the full state with
//! every selector and segment cache, the retired count, the TLB entries and
//! the written RAM after each call, all RAM at the end).
//!
//! Protected mode (the Segmented machines of `machine_j5_segmented`, 16-bit
//! and 16:32 code, paged and unpaged, CPL 0 and 3, the 80386 and the
//! Intel486, every compiled mode, chains on and off, several budgets): loads
//! by MOV, POP, LDS-style pointers (LES, LFS, LGS), from the GDT and from an
//! LDT whose first descriptor lies in a supervisor-only page, whose second
//! has a doubleword across a page boundary and whose third lies in a
//! read-only user page; a null selector; a descriptor whose accessed bit the
//! program clears before each load (the helper defers, the interpreter sets
//! A); a descriptor the program rewrites after loading it (both tiers keep
//! the loaded cache, SDM Vol 3A §3.4.3 p. 3-8); at CPL 0 paged, a CR3 reload
//! that empties the TLB before the loads (the descriptor pages miss). The
//! fault witnesses load a selector outside the GDT and outside the LDT, a
//! system descriptor, an execute-only code segment, a data segment of DPL 0
//! through RPL 3, and a segment not present: #GP(selector) or #NP(selector)
//! (SDM Vol 2B §4.3 MOV, "Protected Mode Exceptions"; Vol 3A §§6.3, 6.6,
//! 6.7; 80386 PRM §17 MOV pp. 17-109-110), raised by the interpreter after
//! the compiled block deferred the load.
//!
//! Flat32: FS and GS loads, DS and ES loads that keep the class, and a DS
//! load that leaves it (the helper defers; the interpreted walk loads and
//! ends the block, `reload_continues`); and a Segmented state whose DS load
//! makes it Flat32, which the walk of the rest of the block follows.
//!
//! Every witness asserts compiled coverage: blocks that hold a load complete
//! in compiled code (their `RET_MACHINE_BOUNDARY` turns, "boundary" chain
//! ends), and the loads defer only for the causes of §5.
use super::machine_j1_lockstep::{add, Setup, Subject, MODELS};
use super::machine_j34_paged::{lockstep, PAGED, PAGED_USER};
use super::machine_j5_segmented::{
    assembler, ended, nothing, run, setups, Env, DS, ENTRY, ENV, ES, FAULT_SUBJECTS, GDT, SUBJECTS,
    UNPAGED,
};
use iced_x86::code_asm::*;
use x86jit_core::{
    CpuModel, Exit, MachineJitCounters, MachineJitMode, SegmentCache, SegmentId, StepStop,
    SystemSegment, Vcpu, Vm,
};

#[path = "../support/descriptor_fixture.rs"]
#[allow(dead_code)]
mod fixture;

/// The first of `machine_j5_segmented`'s 64 data descriptors.
const MANY: u16 = 0x50;
/// GDT descriptors past the J5a ones: a flat data segment over the low
/// 64 KiB (the program's view of the descriptor tables), the LDT, a data
/// segment whose A bit the program clears, one whose base it rewrites, and
/// the fault cases: a system descriptor, an execute-only code segment, data
/// of DPL 0 and a data segment not present.
const TBL: u16 = 0x250;
const LDT: u16 = 0x258;
const ACLR: u16 = 0x260;
const EDIT: u16 = 0x268;
const SYS: u16 = 0x270;
const XO: u16 = 0x278;
const DPL0: u16 = 0x280;
const NP: u16 = 0x288;
const GDT_LIMIT: u16 = 0x28f;
/// The LDT: descriptor 0 in the supervisor-only page 31000h, descriptor 1
/// with its second doubleword across 32000h, descriptor 2 in the read-only
/// user page 32000h (`machine_j1_lockstep::paging_fixture`).
const LDT_BASE: u32 = 0x31ff2;
const LDT_LIMIT: u32 = 0x17;
const LDT0: u16 = 0x04;
const LDT1: u16 = 0x0c;
const LDT2: u16 = 0x14;
/// DS offsets of the far pointers the loop loads (DS base 5F00h).
const POINTERS: u16 = 0x40;

/// The CPL of a setup, which every selector's RPL names.
fn rpl(setup: Setup) -> u16 {
    if setup.user {
        3
    } else {
        0
    }
}

/// The descriptors and the LDT of the load witnesses, and the far pointers
/// at DS:40h, 48h and 50h (LDT2, ES, TBL), in the offset size of `env`.
fn tables(vm: &Vm, cpu: &mut Vcpu, env: Env) {
    let cpl = cpu.cpu.legacy.cpl;
    let dpl = u16::from(cpl) << 5;
    let rpl = u16::from(cpl);
    cpu.cpu.legacy.gdtr.limit = GDT_LIMIT;
    let at = |selector: u16| GDT + u64::from(selector);
    fixture::descriptor(vm, at(TBL), 0, 0xffff, 0x93 | dpl);
    fixture::descriptor(vm, at(LDT), LDT_BASE, LDT_LIMIT, 0x82);
    // Type 2: data, read/write, A clear.
    fixture::descriptor(vm, at(ACLR), 0x6180, 0xff, 0x92 | dpl);
    fixture::descriptor(vm, at(EDIT), 0x6140, 0xff, 0x93 | dpl);
    fixture::descriptor(vm, at(SYS), LDT_BASE, LDT_LIMIT, 0x82 | dpl);
    fixture::descriptor(vm, at(XO), 0x6000, 0xff, 0x99 | dpl);
    fixture::descriptor(vm, at(DPL0), 0x6000, 0xff, 0x93);
    fixture::descriptor(vm, at(NP), 0x6000, 0xff, 0x13 | dpl);
    for (index, base) in [0x6080u32, 0x60c0, 0x6100].into_iter().enumerate() {
        fixture::descriptor(
            vm,
            u64::from(LDT_BASE) + 8 * index as u64,
            base,
            0xff,
            0x93 | dpl,
        );
    }
    cpu.cpu.legacy.ldtr = SystemSegment {
        selector: LDT,
        reserved: 0,
        cache: SegmentCache {
            base: LDT_BASE,
            limit: LDT_LIMIT,
            attributes: 0x82,
            ..SegmentCache::default()
        },
    };
    let data = u64::from(cpu.cpu.legacy.segments[SegmentId::Ds as usize].base);
    for (offset, (target, selector)) in [(0x10u32, LDT2), (0x20, ES), (0, TBL)]
        .into_iter()
        .enumerate()
    {
        let at = data + u64::from(POINTERS) + 8 * offset as u64;
        let mut bytes = if env.code32 {
            target.to_le_bytes().to_vec()
        } else {
            (target as u16).to_le_bytes().to_vec()
        };
        bytes.extend((selector | rpl).to_le_bytes());
        vm.write_bytes(at, &bytes).unwrap();
    }
}

/// The load loop: 24 iterations of loads of every completing form, with BX
/// summing what each new segment reads; ends at HLT. A near JMP to the next
/// instruction ends each group's block, so a group whose load defers leaves
/// the others compiled. With `flush` (CPL 0, paged) a CR3 reload before the
/// loads empties the TLB every eighth iteration.
fn loads(env: Env, rpl: u16, flush: bool) -> Vec<u8> {
    let mut a = assembler(env);
    let mut top = a.create_label();
    let sel = |s: u16| u32::from(s | rpl);
    let split = |a: &mut CodeAssembler| {
        let mut next = a.create_label();
        a.jmp(next).unwrap();
        a.set_label(&mut next).unwrap();
    };
    a.mov(cx, 24u32).unwrap();
    a.xor(bx, bx).unwrap();
    a.set_label(&mut top).unwrap();
    if flush {
        let mut kept = a.create_label();
        a.test(cl, 7).unwrap();
        a.jne(kept).unwrap();
        a.mov(eax, cr3).unwrap();
        a.mov(cr3, eax).unwrap();
        a.set_label(&mut kept).unwrap();
    }
    // MOV FS from the GDT: one of eight data segments, by the count.
    a.mov(ax, cx).unwrap();
    a.and(ax, 7).unwrap();
    a.shl(ax, 3).unwrap();
    a.add(ax, sel(MANY)).unwrap();
    a.mov(fs, ax).unwrap();
    a.add(bx, word_ptr(0x10).fs()).unwrap();
    split(&mut a);
    // The LDT: a descriptor in a supervisor-only page, one across a page.
    a.mov(ax, sel(LDT0)).unwrap();
    a.mov(gs, ax).unwrap();
    a.add(bx, word_ptr(4).gs()).unwrap();
    a.mov(ax, sel(LDT1)).unwrap();
    a.mov(es, ax).unwrap();
    a.add(bx, word_ptr(8).es()).unwrap();
    split(&mut a);
    // LFS, LES and LGS from DS's far pointers: LDT2, the ES data segment,
    // TBL.
    let pointer = |offset: u16| ptr(u32::from(POINTERS + offset));
    if env.code32 {
        a.lfs(esi, pointer(0)).unwrap();
        a.add(bx, word_ptr(esi).fs()).unwrap();
        a.les(edi, pointer(8)).unwrap();
        a.add(bx, word_ptr(edi).es()).unwrap();
        a.lgs(edx, pointer(16)).unwrap();
    } else {
        a.lfs(si, pointer(0)).unwrap();
        a.add(bx, word_ptr(si).fs()).unwrap();
        a.les(di, pointer(8)).unwrap();
        a.add(bx, word_ptr(di).es()).unwrap();
        a.lgs(dx, pointer(16)).unwrap();
    }
    split(&mut a);
    // A null DS, then POP DS.
    a.push(ds).unwrap();
    a.mov(ax, u32::from(rpl)).unwrap();
    a.mov(ds, ax).unwrap();
    a.pop(ds).unwrap();
    split(&mut a);
    // Clear ACLR's A bit through GS (TBL), then load it.
    a.and(byte_ptr(GDT as u32 + u32::from(ACLR) + 5).gs(), 0xfe)
        .unwrap();
    a.mov(ax, sel(ACLR)).unwrap();
    a.mov(es, ax).unwrap();
    a.add(bx, word_ptr(0).es()).unwrap();
    split(&mut a);
    // Load FS from EDIT, rewrite EDIT's base, read through FS: the cache
    // loaded before the store.
    a.mov(ax, sel(EDIT)).unwrap();
    a.mov(fs, ax).unwrap();
    a.mov(word_ptr(GDT as u32 + u32::from(EDIT) + 2).gs(), cx)
        .unwrap();
    a.add(bx, word_ptr(0).fs()).unwrap();
    a.mov(ax, sel(ES)).unwrap();
    a.mov(es, ax).unwrap();
    a.dec(cx).unwrap();
    a.jne(top).unwrap();
    a.hlt().unwrap();
    a.assemble(ENTRY).unwrap()
}

/// The entry of `names` in the defer-cause census.
fn cause(c: &MachineJitCounters, name: &str) -> u64 {
    let index = MachineJitCounters::DEFER_CAUSE_NAMES
        .iter()
        .position(|n| *n == name)
        .unwrap();
    c.defer_causes[index]
}

/// The turns whose compiled block returned `RET_MACHINE_BOUNDARY`.
fn boundaries(c: &MachineJitCounters) -> u64 {
    let index = MachineJitCounters::CHAIN_END_NAMES
        .iter()
        .position(|n| *n == "boundary")
        .unwrap();
    c.chain_ends[index]
}

/// The defers of the load helper, all four causes.
fn load_defers(c: &MachineJitCounters) -> u64 {
    MachineJitCounters::DEFER_CAUSE_NAMES
        .iter()
        .zip(c.defer_causes)
        .filter(|(name, _)| name.starts_with("load"))
        .map(|(_, n)| n)
        .sum()
}

/// The load loop in every code size, setup and subject, at budgets 1, 7 and
/// 1000 (Forced with chains on) and first budgets 0-3; the Forced counters
/// show the loads completing in compiled blocks.
fn load_matrix(model: CpuModel, paged: bool) {
    for (name, setup) in setups(paged) {
        let mut forced = MachineJitCounters::default();
        let mut runs = 0;
        for code32 in [false, true] {
            let env = Env { code32, ..ENV };
            let code = loads(env, rpl(setup), paged && !setup.user);
            let extra = |vm: &Vm, cpu: &mut Vcpu| tables(vm, cpu, env);
            for (subject, chain_off) in SUBJECTS {
                let setup = Setup { chain_off, ..setup };
                let budgets: &[u64] = match subject {
                    Subject::Mode(MachineJitMode::Forced) if !chain_off => &[1, 7, 1000],
                    _ => &[7, 1000],
                };
                for &budget in budgets {
                    let what = format!(
                        "loads {name} {model:?} code32={code32} {subject:?} chain_off={chain_off} budget={budget}"
                    );
                    let (c, stop) = run(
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
                    if subject == Subject::Mode(MachineJitMode::Forced)
                        && !chain_off
                        && budget == 1000
                    {
                        add(&mut forced, c);
                        runs += 1;
                    }
                }
                if subject == Subject::Mode(MachineJitMode::Forced) && !chain_off {
                    for first in 0..4u64 {
                        let what = format!("loads {name} {model:?} code32={code32} first={first}");
                        run(
                            model,
                            &code,
                            env,
                            setup,
                            subject,
                            &mut |call| if call == 0 { first } else { 7 },
                            &extra,
                            &what,
                        );
                    }
                }
            }
        }
        // Blocks holding loads completed in compiled code: at least three
        // of the five groups of each iteration of the Forced runs at budget
        // 1000 (the A bit's defers every time, and with paging the LDT
        // group's descriptor across a page).
        assert!(
            boundaries(&forced) >= 3 * 21 * runs,
            "{name} {model:?}: {forced:?}"
        );
        assert!(
            forced.compiled_retired > 15 * 24 * runs,
            "{name} {model:?}: {forced:?}"
        );
        // §5's causes only: the clear A bit every iteration, and with
        // paging the descriptor doubleword across a page and the TLB
        // misses; nothing faults and no class is left.
        assert!(
            cause(&forced, "load: accessed clear") >= 21 * runs,
            "{name}: {forced:?}"
        );
        assert_eq!(
            cause(&forced, "load: descriptor read") > 0,
            paged,
            "{name}: {forced:?}"
        );
        assert_eq!(cause(&forced, "load: fault"), 0, "{name}: {forced:?}");
        assert_eq!(
            cause(&forced, "load: leaves flat32"),
            0,
            "{name}: {forced:?}"
        );
        // Each iteration holds eleven loads; the A bit's and the
        // page-crossing descriptor's defer (and after the CR3 reload, those
        // whose descriptor page missed): the rest complete compiled.
        assert!(load_defers(&forced) <= 4 * 24 * runs, "{name}: {forced:?}");
        if setup.user {
            assert!(forced.compiled_retired_cpl3 > 0, "{name}: {forced:?}");
        }
    }
}

#[test]
fn segment_loads_complete_in_compiled_blocks_unpaged_386() {
    load_matrix(CpuModel::I80386, false);
}

#[test]
fn segment_loads_complete_in_compiled_blocks_unpaged_486() {
    load_matrix(CpuModel::I80486Dx, false);
}

#[test]
fn segment_loads_complete_in_compiled_blocks_paged_386() {
    load_matrix(CpuModel::I80386, true);
}

#[test]
fn segment_loads_complete_in_compiled_blocks_paged_486() {
    load_matrix(CpuModel::I80486Dx, true);
}

/// The run ended at a fault with this vector and error code.
fn fault(stop: &StepStop, vector: u8, code: u16, what: &str) {
    let StepStop::Exit(exit @ Exit::Exception { vector: v, .. }) = stop else {
        panic!("{what}: {stop:?}");
    };
    assert_eq!(*v, vector, "{what}: {stop:?}");
    assert_eq!(
        exit.fault_metadata().unwrap().error_code(),
        x86jit_core::fault::ErrorCode::bits(u32::from(code), 0xffff),
        "{what}"
    );
}

/// Decision-34 §12: a load that faults, after compiled instructions of the
/// same block: the helper defers it, having written nothing, and the
/// interpreter raises #GP(selector) or #NP(selector) (SDM Vol 2B §4.3 MOV,
/// "Protected Mode Exceptions"): a selector past the GDT limit and one past
/// the LDT's, a system descriptor, execute-only code, data of DPL 0 named
/// with RPL 3, a segment not present; by MOV, POP and LES.
#[test]
fn segment_load_faults_are_the_interpreters() {
    // (name, selector without RPL, the RPL to name it with, vector).
    let cases: [(&str, u16, Option<u16>, u8); 7] = [
        ("past the gdt", GDT_LIMIT + 1, None, 13),
        ("past the ldt", 0x1c, None, 13),
        ("system", SYS, None, 13),
        ("execute-only", XO, None, 13),
        ("dpl 0 rpl 3", DPL0, Some(3), 13),
        ("not present", NP, None, 11),
        ("not present by les", NP, None, 11),
    ];
    let mut forced = MachineJitCounters::default();
    for model in MODELS {
        for paged in [false, true] {
            for (setup_name, setup) in setups(paged) {
                for (name, selector, named, vector) in cases {
                    let value = selector | named.unwrap_or(rpl(setup));
                    let env = ENV;
                    let mut a = assembler(env);
                    a.mov(si, 0x10u32).unwrap();
                    a.mov(ax, word_ptr(si)).unwrap();
                    a.inc(ax).unwrap();
                    match name {
                        "past the ldt" => {
                            a.push(i32::from(value)).unwrap();
                            a.pop(es).unwrap();
                        }
                        "not present by les" => {
                            a.les(di, ptr(u32::from(POINTERS) + 0x18)).unwrap();
                        }
                        _ => {
                            a.mov(ax, u32::from(value)).unwrap();
                            a.mov(ds, ax).unwrap();
                        }
                    }
                    a.hlt().unwrap();
                    let code = a.assemble(ENTRY).unwrap();
                    let extra = move |vm: &Vm, cpu: &mut Vcpu| {
                        tables(vm, cpu, env);
                        let data = u64::from(cpu.cpu.legacy.segments[SegmentId::Ds as usize].base);
                        let at = data + u64::from(POINTERS) + 0x18;
                        vm.write_bytes(at, &[0x30, 0, value as u8, (value >> 8) as u8])
                            .unwrap();
                    };
                    for (subject, chain_off) in FAULT_SUBJECTS {
                        let setup = Setup { chain_off, ..setup };
                        for budget in [1u64, 2, 64] {
                            let what = format!(
                                "{name} {setup_name} {model:?} {subject:?} chain_off={chain_off} budget={budget}"
                            );
                            let (c, stop) = run(
                                model,
                                &code,
                                env,
                                setup,
                                subject,
                                &mut |_| budget,
                                &extra,
                                &what,
                            );
                            fault(&stop, vector, selector, &what);
                            if subject == Subject::Mode(MachineJitMode::Forced) && !chain_off {
                                add(&mut forced, c);
                            }
                        }
                    }
                }
            }
        }
    }
    // The faulting loads deferred from compiled blocks for their fault, and
    // the instructions before them ran compiled.
    assert!(cause(&forced, "load: fault") > 0, "{forced:?}");
    assert_eq!(cause(&forced, "load: accessed clear"), 0, "{forced:?}");
    assert!(forced.compiled_retired > 0, "{forced:?}");
}

/// Decision-34 §12: one routine called under 64 data segments, each call
/// loading DS from the next selector inside the compiled caller (J5a's
/// witness, `shared_code_under_many_data_segments_compiles_once`, with the
/// loads now compiled): the loads complete in compiled blocks.
#[test]
fn a_routine_under_many_data_segments_loads_them_compiled() {
    let mut a = CodeAssembler::new(16).unwrap();
    let mut top = a.create_label();
    let mut sub = a.create_label();
    a.mov(cx, 64u32).unwrap();
    a.mov(dx, u32::from(MANY)).unwrap();
    a.xor(bx, bx).unwrap();
    a.set_label(&mut top).unwrap();
    a.mov(ds, dx).unwrap();
    a.call(sub).unwrap();
    a.add(dx, 8).unwrap();
    a.dec(cx).unwrap();
    a.jne(top).unwrap();
    a.hlt().unwrap();
    a.set_label(&mut sub).unwrap();
    a.mov(ax, word_ptr(0)).unwrap();
    a.add(bx, ax).unwrap();
    a.add(word_ptr(2), ax).unwrap();
    a.ret().unwrap();
    let code = a.assemble(ENTRY).unwrap();
    for model in MODELS {
        let (c, stop) = run(
            model,
            &code,
            ENV,
            UNPAGED,
            Subject::Mode(MachineJitMode::Forced),
            &mut |_| 1000,
            &nothing,
            "many ds",
        );
        ended(&stop, UNPAGED, "many ds");
        assert!(boundaries(&c) >= 60, "{model:?}: {c:?}");
        assert_eq!(load_defers(&c), 0, "{model:?}: {c:?}");
        assert_eq!(c.unconditional_defers, 0, "{model:?}: {c:?}");
    }
}

/// Selectors of the Flat32 load witness, in `machine_j1_lockstep::machine`'s
/// GDT (code 8, flat data 10h): a data segment at 6000h with a 4 KiB limit
/// and a second flat data segment.
const NARROW: u16 = 0x18;
const FLAT: u16 = 0x20;

/// The Flat32 machine's extra descriptors, at the setup's CPL.
fn flat_tables(vm: &Vm, cpu: &mut Vcpu) {
    let dpl = u16::from(cpu.cpu.legacy.cpl) << 5;
    fixture::descriptor(vm, 0x2000 + u64::from(NARROW), 0x6000, 0xfff, 0x93 | dpl);
    fixture::descriptor(vm, 0x2000 + u64::from(FLAT), 0, u32::MAX, 0xc093 | dpl);
}

/// Flat32 loads: FS and GS from the narrow segment (the class keeps), DS
/// and ES from the second flat one (the class keeps; the walk goes on),
/// then DS from the narrow one, which leaves Flat32: the helper defers, the
/// interpreted walk loads it and ends the block, and the next turn runs
/// Segmented code, whose DS load to the flat segment makes the state Flat32
/// again within that block.
fn flat_loads(rpl: u16) -> Vec<u8> {
    let mut a = CodeAssembler::new(32).unwrap();
    let mut top = a.create_label();
    let sel = |s: u16| u32::from(s | rpl);
    a.mov(ecx, 30u32).unwrap();
    a.set_label(&mut top).unwrap();
    a.mov(eax, sel(NARROW)).unwrap();
    a.mov(fs, eax).unwrap();
    a.add(ebx, dword_ptr(0x20).fs()).unwrap();
    a.mov(gs, eax).unwrap();
    a.mov(dword_ptr(0x24).gs(), ebx).unwrap();
    a.mov(eax, sel(FLAT)).unwrap();
    a.mov(ds, eax).unwrap();
    a.mov(es, eax).unwrap();
    a.add(ebx, dword_ptr(0x6010)).unwrap();
    a.mov(eax, sel(NARROW)).unwrap();
    a.mov(ds, eax).unwrap();
    a.add(ebx, dword_ptr(0x10)).unwrap();
    a.mov(eax, sel(FLAT)).unwrap();
    a.mov(ds, eax).unwrap();
    a.add(ebx, dword_ptr(0x6018)).unwrap();
    a.dec(ecx).unwrap();
    a.jne(top).unwrap();
    a.hlt().unwrap();
    a.assemble(0x1000).unwrap()
}

#[test]
fn flat32_loads_keep_or_leave_the_class_as_the_interpreter() {
    for model in MODELS {
        for (name, setup) in [
            (
                "unpaged",
                Setup {
                    paged: false,
                    ..PAGED
                },
            ),
            (
                "unpaged-cpl3",
                Setup {
                    paged: false,
                    ..PAGED_USER
                },
            ),
            ("paged", PAGED),
            ("paged-cpl3", PAGED_USER),
        ] {
            let code = flat_loads(rpl(setup));
            let mut forced = MachineJitCounters::default();
            for (subject, chain_off) in SUBJECTS {
                let setup = Setup { chain_off, ..setup };
                for budget in [1u64, 3, 7, 1000] {
                    let what = format!(
                        "flat loads {name} {model:?} {subject:?} chain_off={chain_off} budget={budget}"
                    );
                    let (c, stop) = lockstep(
                        model,
                        &code,
                        subject,
                        setup,
                        3,
                        &flat_tables,
                        &mut |_| budget,
                        &what,
                    );
                    ended(&stop, setup, &what);
                    if subject == Subject::Mode(MachineJitMode::Forced) && !chain_off {
                        add(&mut forced, c);
                    }
                }
            }
            assert!(boundaries(&forced) > 30, "{name} {model:?}: {forced:?}");
            assert!(
                cause(&forced, "load: leaves flat32") > 0,
                "{name} {model:?}: {forced:?}"
            );
            assert_eq!(cause(&forced, "load: fault"), 0, "{name}: {forced:?}");
        }
    }
}

/// Decision-34 §12, on J5a's machine (CS base F00h): a store that rewrites
/// a descriptor the block loaded before completes in compiled code, and the
/// cache stays the loaded one in both tiers (SDM Vol 3A §3.4.3 p. 3-8).
#[test]
fn a_descriptor_edited_after_its_load_keeps_the_loaded_cache() {
    let mut a = CodeAssembler::new(16).unwrap();
    let mut top = a.create_label();
    a.mov(cx, 40u32).unwrap();
    a.mov(ax, u32::from(TBL)).unwrap();
    a.mov(gs, ax).unwrap();
    a.set_label(&mut top).unwrap();
    a.mov(ax, u32::from(EDIT)).unwrap();
    a.mov(fs, ax).unwrap();
    a.mov(word_ptr(GDT as u32 + u32::from(EDIT) + 2).gs(), cx)
        .unwrap();
    a.add(bx, word_ptr(0).fs()).unwrap();
    a.mov(word_ptr(2).fs(), bx).unwrap();
    a.dec(cx).unwrap();
    a.jne(top).unwrap();
    a.hlt().unwrap();
    let code = a.assemble(ENTRY).unwrap();
    for model in MODELS {
        for paged in [false, true] {
            let setup = setups(paged)[0].1;
            let extra = |vm: &Vm, cpu: &mut Vcpu| tables(vm, cpu, ENV);
            for (subject, chain_off) in SUBJECTS {
                let setup = Setup { chain_off, ..setup };
                let what = format!("edit {model:?} paged={paged} {subject:?} {chain_off}");
                let (c, stop) = run(
                    model,
                    &code,
                    ENV,
                    setup,
                    subject,
                    &mut |_| 1000,
                    &extra,
                    &what,
                );
                ended(&stop, setup, &what);
                if subject == Subject::Mode(MachineJitMode::Forced) && !chain_off {
                    // The first iterations' descriptor and data pages miss
                    // the TLB once, with paging on.
                    assert!(boundaries(&c) >= 36, "{what}: {c:?}");
                    assert!(load_defers(&c) <= 1, "{what}: {c:?}");
                }
            }
        }
    }
}

/// Ring-0 flat code and data and a TSS, past the load witnesses' GDT
/// entries.
const KERNEL_CODE: u16 = 0x290;
const KERNEL_DATA: u16 = 0x298;
const KERNEL_TSS: u16 = 0x2a0;

/// A ring-0 flat kernel for the Segmented machine: a DPL-3 32-bit
/// interrupt gate for vector 80h to `1800h: inc esi; add dword [ss:6040h],
/// 1; iretd` in a flat code segment of DPL 0 (the delivery leaves DS the
/// interrupted code's, so the handler writes through its flat SS), and a
/// TSS whose ring-0 stack is the flat data segment at 7800h (SDM Vol 3A
/// §§6.12.1, 7.2.1).
fn segmented_kernel(vm: &Vm, cpu: &mut Vcpu) {
    tables(vm, cpu, ENV);
    cpu.cpu.legacy.gdtr.limit = KERNEL_TSS + 7;
    let at = |selector: u16| GDT + u64::from(selector);
    fixture::descriptor(vm, at(KERNEL_CODE), 0, u32::MAX, 0xc09b);
    fixture::descriptor(vm, at(KERNEL_DATA), 0, u32::MAX, 0xc093);
    fixture::descriptor(vm, at(KERNEL_TSS), 0x2e00, 0x67, 0x8b);
    let handler = 0x1800u32;
    let low = (u32::from(KERNEL_CODE) << 16) | (handler & 0xffff);
    let high = (handler & 0xffff_0000) | 0xee00;
    vm.write_bytes(0x2800 + 8 * 0x80, &low.to_le_bytes())
        .unwrap();
    vm.write_bytes(0x2800 + 8 * 0x80 + 4, &high.to_le_bytes())
        .unwrap();
    vm.write_bytes(0x2e04, &0x7800u32.to_le_bytes()).unwrap();
    vm.write_bytes(0x2e08, &u32::from(KERNEL_DATA).to_le_bytes())
        .unwrap();
    // inc esi; add dword [ss:6040h], 1; iretd.
    vm.write_bytes(
        0x1800,
        &[0x46, 0x36, 0x83, 0x05, 0x40, 0x60, 0x00, 0x00, 0x01, 0xcf],
    )
    .unwrap();
    cpu.cpu.legacy.idtr = x86jit_core::TableRegister {
        base: 0x2800,
        limit: 0x7ff,
        reserved: 0,
    };
    cpu.cpu.legacy.tr = SystemSegment {
        selector: KERNEL_TSS,
        reserved: 0,
        cache: SegmentCache {
            base: 0x2e00,
            limit: 0x67,
            attributes: 0x8b,
            ..SegmentCache::default()
        },
    };
}

/// Interrupt delivery from ring-3 Segmented code to a ring-0 flat handler
/// and back: a CPL-3 loop whose compiled blocks hold memory operands and a
/// DS load, calling the kernel through INT 80h (a singleton the interpreter
/// delivers through the gate and the TSS's ring-0 stack, SDM Vol 3A §6.12.1)
/// whose handler returns with IRETD to CPL 3 (SDM Vol 2A IRET, "Operation",
/// RETURN-TO-OUTER-PRIVILEGE-LEVEL). Paged and unpaged, 16-bit and 16:32
/// code, every compiled mode with chains on, at several budgets: the run
/// reaches its HLT (#GP(0) at CPL 3), so retired advances past every
/// delivery, and the CPL-3 blocks and the ring-0 handler ran compiled.
#[test]
fn ring3_segmented_code_takes_interrupts_through_a_ring0_flat_kernel() {
    for model in MODELS {
        for paged in [false, true] {
            let setup = setups(paged)[1].1;
            assert!(setup.user);
            for code32 in [false, true] {
                let env = Env { code32, ..ENV };
                let mut a = assembler(env);
                let mut top = a.create_label();
                a.mov(cx, 30u32).unwrap();
                a.mov(dx, u32::from(DS | 3)).unwrap();
                a.set_label(&mut top).unwrap();
                a.inc(ax).unwrap();
                a.add(word_ptr(0x10), ax).unwrap();
                a.mov(ds, dx).unwrap();
                a.add(bx, word_ptr(0x12)).unwrap();
                a.int(0x80).unwrap();
                a.add(bx, si).unwrap();
                a.mov(word_ptr(0x14), bx).unwrap();
                a.dec(cx).unwrap();
                a.jne(top).unwrap();
                a.hlt().unwrap();
                let code = a.assemble(ENTRY).unwrap();
                let hlt = ENTRY + code.len() as u64 - 1;
                let mut forced = MachineJitCounters::default();
                for (subject, chain_off) in SUBJECTS {
                    if chain_off {
                        continue;
                    }
                    for budget in [1u64, 2, 7, 64, 1000] {
                        let what = format!(
                            "ring3 int {model:?} paged={paged} code32={code32} {subject:?} budget={budget}"
                        );
                        let (c, stop) = run(
                            model,
                            &code,
                            env,
                            setup,
                            subject,
                            &mut |_| budget,
                            &segmented_kernel,
                            &what,
                        );
                        // The HLT's #GP(0), at the HLT (EIP = its offset).
                        ended(&stop, setup, &what);
                        assert!(
                            matches!(stop, StepStop::Exit(Exit::Exception { addr, .. })
                                if addr == hlt),
                            "{what}: {stop:?}"
                        );
                        if subject == Subject::Mode(MachineJitMode::Forced) {
                            add(&mut forced, c);
                        }
                    }
                }
                let what = format!("ring3 int {model:?} paged={paged} code32={code32}");
                assert!(forced.compiled_retired_cpl3 > 200, "{what}: {forced:?}");
                // The handler's ring-0 flat block.
                assert!(
                    forced.compiled_retired > forced.compiled_retired_cpl3,
                    "{what}: {forced:?}"
                );
                assert!(boundaries(&forced) > 0, "{what}: {forced:?}");
            }
        }
    }
}

/// A second stack segment past the load witnesses' GDT entries: base 7800h,
/// limit FFFh.
const STACK2: u16 = 0x2a8;

/// Three calls under SS, then MOV SS to [`STACK2`] and three more; `a: add
/// ax, 1; jmp b`, `b: mov ds, di; add bx, [10h]; mov bp, sp; xchg [bp], ax;
/// xchg [bp], ax; add si, [14h]; push ax; pop ax; ret`, DI the first
/// [`MANY`] selector. The JMP chains A into B, whose DS load completes
/// compiled and whose XCHG then defers (locked, SDM Vol 2B XCHG).
fn chained_load_program(rpl: u16) -> Vec<u8> {
    let mut a = CodeAssembler::new(16).unwrap();
    let mut first = a.create_label();
    let mut second = a.create_label();
    let mut sub = a.create_label();
    let mut next = a.create_label();
    a.mov(di, u32::from(MANY | rpl)).unwrap();
    a.mov(cx, 3u32).unwrap();
    a.set_label(&mut first).unwrap();
    a.call(sub).unwrap();
    a.loop_(first).unwrap();
    a.mov(dx, u32::from(STACK2 | rpl)).unwrap();
    a.mov(ss, dx).unwrap();
    a.mov(sp, 0xf00u32).unwrap();
    a.mov(cx, 3u32).unwrap();
    a.set_label(&mut second).unwrap();
    a.call(sub).unwrap();
    a.loop_(second).unwrap();
    a.hlt().unwrap();
    a.set_label(&mut sub).unwrap();
    a.add(ax, 1).unwrap();
    a.jmp(next).unwrap();
    a.set_label(&mut next).unwrap();
    a.mov(ds, di).unwrap();
    a.add(bx, word_ptr(0x10)).unwrap();
    a.mov(bp, sp).unwrap();
    a.xchg(word_ptr(bp), ax).unwrap();
    a.xchg(word_ptr(bp), ax).unwrap();
    a.add(si, word_ptr(0x14)).unwrap();
    a.push(ax).unwrap();
    a.pop(ax).unwrap();
    a.ret().unwrap();
    a.assemble(ENTRY).unwrap()
}

/// Decision-34 §§5, 7 (J5b on J5a note 9): a chained Segmented block whose
/// DS load completed compiled defers later in the block. On the first
/// stack the rest's proofs are the live caches' and the interpreter walks
/// it in the turn; after MOV SS the rest's stack proofs are stale and the
/// turn ends at the XCHG (`chained_defer`). Either way the turn reports
/// the load's context change, so the next turn resolves under the new DS
/// (an unpaged lift bakes DS into the later `add si, [14h]`). In lockstep
/// in every mode, unpaged and paged, CPL 0 and 3, on the 386 and 486; the
/// Forced runs load DS compiled and meet both kinds of chained DEFER.
#[test]
fn a_chained_block_defers_after_a_compiled_segment_load() {
    let stacks = |vm: &Vm, cpu: &mut Vcpu| {
        let dpl = u16::from(cpu.cpu.legacy.cpl) << 5;
        cpu.cpu.legacy.gdtr.limit = STACK2 + 7;
        fixture::descriptor(vm, GDT + u64::from(STACK2), 0x7800, 0xfff, 0x93 | dpl);
    };
    for model in MODELS {
        for paged in [false, true] {
            for (name, setup) in setups(paged) {
                let code = chained_load_program(rpl(setup));
                let mut forced = MachineJitCounters::default();
                for (subject, chain_off) in SUBJECTS {
                    let setup = Setup { chain_off, ..setup };
                    for budget in [1u64, 2, 7, 1000] {
                        let what = format!(
                            "chained load {name} {model:?} {subject:?} chain_off={chain_off} budget={budget}"
                        );
                        let (c, stop) = run(
                            model,
                            &code,
                            ENV,
                            setup,
                            subject,
                            &mut |_| budget,
                            &stacks,
                            &what,
                        );
                        ended(&stop, setup, &what);
                        if subject == Subject::Mode(MachineJitMode::Forced) && !chain_off {
                            add(&mut forced, c);
                        }
                    }
                }
                let what = format!("chained load {name} {model:?}");
                assert!(forced.chained_defers[0] > 0, "{what}: {forced:?}");
                assert!(forced.chained_defers[1] > 0, "{what}: {forced:?}");
                // The load completes compiled: with paging a run's first
                // read of the GDT page may miss the TLB, nothing else defers.
                assert_eq!(
                    load_defers(&forced),
                    cause(&forced, "load: descriptor read"),
                    "{what}: {forced:?}"
                );
                if !paged {
                    assert_eq!(load_defers(&forced), 0, "{what}: {forced:?}");
                }
                assert!(forced.compiled_retired > 0, "{what}: {forced:?}");
            }
        }
    }
}

/// Decision-34 §5: a completed reload's successor must use the live caches.
/// SDM Vol 3A §3.4.3: loading a selector replaces its hidden descriptor
/// cache; editing the descriptor alone leaves the loaded cache intact.
/// Separate blocks put the successor's baked proofs across the boundary.
fn reload_boundary_matrix(model: CpuModel, paged: bool) {
    for (name, setup) in setups(paged) {
        for code32 in [false, true] {
            let env = Env { code32, ..ENV };
            for variant in 0..3 {
                let mut a = assembler(env);
                let mut top = a.create_label();
                let mut body = a.create_label();
                a.mov(cx, 24u32).unwrap();
                a.mov(dx, u32::from(MANY | rpl(setup))).unwrap();
                a.mov(ax, u32::from(TBL | rpl(setup))).unwrap();
                a.mov(gs, ax).unwrap();
                a.set_label(&mut top).unwrap();
                a.mov(ds, dx).unwrap();
                a.jmp(body).unwrap();
                a.set_label(&mut body).unwrap();
                a.add(bx, word_ptr(0x10)).unwrap();
                a.mov(word_ptr(0x12), bx).unwrap();
                if variant == 1 {
                    a.xor(dx, 8).unwrap();
                } else if variant == 2 {
                    // Next reload of the same selector changes both base
                    // and limit (6000h/FFh <-> 6200h/7Fh).
                    a.xor(word_ptr(GDT as u32 + u32::from(MANY) + 2).gs(), 0x200)
                        .unwrap();
                    a.xor(byte_ptr(GDT as u32 + u32::from(MANY)).gs(), 0x80)
                        .unwrap();
                }
                a.dec(cx).unwrap();
                a.jne(top).unwrap();
                a.hlt().unwrap();
                let code = a.assemble(ENTRY).unwrap();
                let extra = |vm: &Vm, cpu: &mut Vcpu| {
                    tables(vm, cpu, env);
                    let dpl = u16::from(cpu.cpu.legacy.cpl) << 5;
                    fixture::descriptor(vm, GDT + u64::from(MANY), 0x6000, 0xff, 0x93 | dpl);
                    fixture::descriptor(vm, GDT + u64::from(MANY + 8), 0x6200, 0x7f, 0x93 | dpl);
                    vm.write_bytes(0x6010, &0x1234u16.to_le_bytes()).unwrap();
                    vm.write_bytes(0x6210, &0x5678u16.to_le_bytes()).unwrap();
                };
                for (subject, chain_off) in SUBJECTS
                    .into_iter()
                    .filter(|(_, off)| !off)
                    .flat_map(|(subject, _)| [(subject, false), (subject, true)])
                {
                    let setup = Setup { chain_off, ..setup };
                    for budget in (1..=24).chain([64, 1000]) {
                        let what = format!(
                            "reload boundary {name} {model:?} code32={code32} variant={variant} {subject:?} chain_off={chain_off} budget={budget}"
                        );
                        let (c, stop) = run(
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
                        if subject == Subject::Mode(MachineJitMode::Forced) && budget == 1000 {
                            assert!(c.compiled_retired > 120, "{what}: {c:?}");
                            assert!(boundaries(&c) >= 20, "{what}: {c:?}");
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn reload_boundaries_revalidate_successor_proofs_unpaged_386() {
    reload_boundary_matrix(MODELS[0], false);
}

#[test]
fn reload_boundaries_revalidate_successor_proofs_unpaged_486() {
    reload_boundary_matrix(MODELS[1], false);
}

#[test]
fn reload_boundaries_revalidate_successor_proofs_paged_386() {
    reload_boundary_matrix(MODELS[0], true);
}

#[test]
fn reload_boundaries_revalidate_successor_proofs_paged_486() {
    reload_boundary_matrix(MODELS[1], true);
}

/// Decision-34 §7: delivery between reload turns still selects the
/// handler's context and the returned context. SDM Vol 3A §6.12.1 and
/// Vol 2A IRET, "Operation": the gate and return use the live CS and SS.
#[test]
fn an_interrupt_between_reload_turns_keeps_live_proofs() {
    use super::machine_j1_lockstep::{machine, same, same_memory, SPANS};
    use super::machine_j5_segmented::segmented;
    use x86jit_core::StepOptions;
    use x86jit_cranelift::JitBackend;

    for model in MODELS {
        for paged in [false, true] {
            for (name, setup) in setups(paged) {
                for code32 in [false, true] {
                    let env = Env { code32, ..ENV };
                    let mut a = assembler(env);
                    let mut top = a.create_label();
                    a.mov(cx, 100u32).unwrap();
                    a.mov(dx, u32::from(DS | rpl(setup))).unwrap();
                    a.set_label(&mut top).unwrap();
                    a.mov(ds, dx).unwrap();
                    a.add(word_ptr(0x10), 1).unwrap();
                    a.dec(cx).unwrap();
                    a.jne(top).unwrap();
                    a.hlt().unwrap();
                    let code = a.assemble(ENTRY).unwrap();
                    for (subject, chain_off) in SUBJECTS
                        .into_iter()
                        .filter(|(_, off)| !off)
                        .flat_map(|(subject, _)| [(subject, false), (subject, true)])
                    {
                        let setup = Setup { chain_off, ..setup };
                        let what = format!("reload irq {name} {model:?} code32={code32} {subject:?} chain_off={chain_off}");
                        let build = |subject| {
                            let (vm, mut cpu) =
                                machine(JitBackend::new(), model, &code, subject, setup, 7);
                            segmented(&vm, &mut cpu, env);
                            segmented_kernel(&vm, &mut cpu);
                            // A same-level interrupt keeps the segmented SS;
                            // this offset fits it and the flat ring-0 stack.
                            vm.write_bytes(0x1804, &0x40u32.to_le_bytes()).unwrap();
                            cpu.cpu.flags.if_ = true;
                            (vm, cpu)
                        };
                        for budget in if paged {
                            (1..=24).collect::<Vec<_>>()
                        } else {
                            vec![7]
                        } {
                            let (avm, mut a) = build(subject);
                            let (bvm, mut b) = build(Subject::Mode(MachineJitMode::Off));
                            b.set_complete_paged_identity_for_test(true);
                            let mut delivered = 0;
                            let mut done = false;
                            for call in 0..2000 {
                                if delivered < 3 && call >= 4 * (delivered + 1) && a.irq_ready() {
                                    assert!(a.irq_ready() && b.irq_ready(), "{what}");
                                    a.inject_irq(0x80);
                                    b.inject_irq(0x80);
                                    delivered += 1;
                                }
                                let ar = a.run_steps(&avm, budget, StepOptions::default()).unwrap();
                                let br = b.run_steps(&bvm, budget, StepOptions::default()).unwrap();
                                assert_eq!(
                                    format!("{ar:?}"),
                                    format!("{br:?}"),
                                    "{what} call={call}"
                                );
                                same(&a, &b, &what);
                                same_memory(&avm, &bvm, &SPANS, &what);
                                if !matches!(ar.stop(), StepStop::Exit(Exit::BudgetExhausted)) {
                                    ended(ar.stop(), setup, &what);
                                    done = true;
                                    break;
                                }
                            }
                            assert!(done, "{what}");
                            assert_eq!(delivered, 3, "{what}");
                            if subject == Subject::Mode(MachineJitMode::Forced) {
                                let c = a.machine_jit_counters_for_test();
                                if budget >= 7 {
                                    assert!(c.compiled_retired > 80, "{what}: {c:?}");
                                    assert!(boundaries(&c) > 15, "{what}: {c:?}");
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
fn paged_defer_after_a_compiled_load_preserves_reselection() {
    // SDM Vol 3A §§3.4.5, 5.10.4.1: B belongs to the loaded cache;
    // INVLPG removes the data translation before the following ADD.
    let mut a = CodeAssembler::new(32).unwrap();
    let mut top = a.create_label();
    let mut b = a.create_label();
    let mut c = a.create_label();
    a.mov(ecx, 32u32).unwrap();
    a.mov(esi, 16u32).unwrap();
    a.mov(edi, 24u32).unwrap();
    a.set_label(&mut top).unwrap();
    a.invlpg(byte_ptr(0x6000)).unwrap();
    a.mov(eax, esi).unwrap();
    a.jmp(b).unwrap();
    a.set_label(&mut b).unwrap();
    a.mov(ds, eax).unwrap();
    a.add(ebx, dword_ptr(0x6000)).unwrap();
    a.jmp(c).unwrap();
    a.set_label(&mut c).unwrap();
    a.xchg(esi, edi).unwrap();
    a.dec(ecx).unwrap();
    a.jne(top).unwrap();
    a.hlt().unwrap();
    let code = a.assemble(0x1000).unwrap();
    for budget in [1, 7, 1000] {
        let (counters, stop) = lockstep(
            CpuModel::I80486Dx,
            &code,
            Subject::Mode(MachineJitMode::Forced),
            PAGED,
            1,
            &|vm, _| {
                fixture::descriptor(vm, 0x2018, 0, u32::MAX, 0x8093);
                vm.write_bytes(0x6000, &7u32.to_le_bytes()).unwrap();
            },
            &mut |_| budget,
            "paged load then deferred ADD",
        );
        assert!(matches!(stop, StepStop::Exit(Exit::Hlt)));
        if budget == 1000 {
            assert!(counters.compiled_retired > 32, "{counters:?}");
            assert!(cause(&counters, "tlb miss") >= 31, "{counters:?}");
        }
    }
}

// SDM Vol 3A §§3.4.2, 3.4.5.1, 6.3: loaded caches, null selectors,
// presence, inclusive limits and the B-dependent expand-down upper bound.
#[test]
fn paged_data_register_loads_match_complete_selections() {
    for (name, setup) in setups(true) {
        for (index, register) in [ds, es, fs, gs].into_iter().enumerate() {
            for kind in 0..8 {
                let mut a = assembler(ENV);
                a.mov(cx, 12u32).unwrap();
                let mut top = a.create_label();
                let mut body = a.create_label();
                a.set_label(&mut top).unwrap();
                a.mov(
                    ax,
                    if kind == 6 {
                        0
                    } else {
                        u32::from(MANY | rpl(setup))
                    },
                )
                .unwrap();
                a.mov(register, ax).unwrap();
                a.jmp(body).unwrap();
                a.set_label(&mut body).unwrap();
                let offset = if (2..=4).contains(&kind) {
                    0xffff
                } else {
                    0x80
                };
                let operand = match index {
                    0 => word_ptr(offset).ds(),
                    1 => word_ptr(offset).es(),
                    2 => word_ptr(offset).fs(),
                    _ => word_ptr(offset).gs(),
                };
                a.mov(bx, operand).unwrap();
                a.dec(cx).unwrap();
                a.jne(top).unwrap();
                a.hlt().unwrap();
                let code = a.assemble(ENTRY).unwrap();
                let extra = |vm: &Vm, cpu: &mut Vcpu| {
                    tables(vm, cpu, ENV);
                    let dpl = u16::from(cpu.cpu.legacy.cpl) << 5;
                    let (limit, attributes) = match kind {
                        0 => (u32::MAX, 0xc093),
                        1 => (0x7f, 0x93),
                        2 => (0x1f, 0x97),
                        3 => (0x1f, 0x4097),
                        4 => (0x1ffff, 0x4093),
                        5 => (0xffff, 0x13),
                        _ => (0xffff, 0x93),
                    };
                    fixture::descriptor(vm, GDT + u64::from(MANY), 0x6000, limit, attributes | dpl);
                    vm.write_bytes(0x6080, &0x1234u16.to_le_bytes()).unwrap();
                    vm.write_bytes(0x15fff, &0x5678u16.to_le_bytes()).unwrap();
                };
                let mut random = 0xabcdef01u32;
                let (counts, stop) = run(
                    CpuModel::I80386,
                    &code,
                    ENV,
                    setup,
                    Subject::Mode(MachineJitMode::Forced),
                    &mut |call| {
                        random ^= random << 13;
                        random ^= random >> 17;
                        random ^= random << 5;
                        if call < 24 {
                            call as u64 + 1
                        } else {
                            1 + u64::from(random % 97)
                        }
                    },
                    &extra,
                    &format!("{name} register={index} kind={kind}"),
                );
                match kind {
                    1 | 2 | 6 => fault(&stop, 13, 0, name),
                    5 => fault(&stop, 11, MANY, name),
                    _ => ended(&stop, setup, name),
                }
                if matches!(kind, 0 | 3 | 4 | 7) {
                    assert!(
                        counts.compiled_retired > 10,
                        "{name} {index} {kind}: {counts:?}"
                    );
                }
            }
        }
    }
}
