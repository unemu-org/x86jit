//! The lazy TLB-window lane of paged ordinary blocks, abandoned after its
//! instruction began: a `Fast` instruction (one RAM operand) runs in the
//! block walk and proves its operand window from the TLB at its first
//! access; an address op that faults first, or an access the TLB does not
//! prove (a miss, a clean page for a write, a window crossing into another
//! page), sends it to the operand transaction with only temporaries changed.
//! Each witness runs a block through Machine dispatch (`run_steps`) and the
//! same instructions one at a time on the singleton Checked reference entry
//! (`interpret_paged_for_test`, which never takes the ordinary walk) of a
//! fresh vCPU, and compares the exit, the registers, CR2 and every byte of
//! the page tables and data.
use x86jit_core::fault::ErrorCode;
use x86jit_core::{
    CpuModel, ExceptionDelivery, Exit, Prot, RegionKind, StepOptions, StepStop, Vcpu, Vm, VmConfig,
};

const MODELS: [CpuModel; 2] = [CpuModel::I80386, CpuModel::I80486Dx];
const MEMORY: u64 = 0x20000;
const PD: u64 = 0x1000;
const PT: u64 = 0x2000;
const CODE: u64 = 0x4000;
const DATA: u32 = 0x8000;
const A: u32 = 0x20;
const D: u32 = 0x40;

/// How the data segments are described: base 0 and a 4 GiB limit (the
/// Flat32 class) or a byte-granular segment at `DATA` (the Segmented class).
#[derive(Clone, Copy, Debug)]
enum Data {
    Flat,
    Segmented { limit: u32 },
}

#[derive(Clone, Copy, Debug)]
struct Setup {
    model: CpuModel,
    cpl: u8,
    data: Data,
}

/// One paged machine: the first 32 pages identity-mapped (U/S, R/W, P, A
/// and D clear) through one table, `code` at `CODE`, the `pte` overrides
/// applied, and the registers set.
fn machine(setup: Setup, code: &[u8], pte: &[(u32, u32)], gpr: &[(usize, u64)]) -> (Vm, Vcpu) {
    let mut vm = Vm::new(VmConfig::flat(MEMORY));
    // One region, so no region boundary refuses a window between pages.
    vm.map(0, MEMORY as usize, Prot::RWX, RegionKind::Ram)
        .unwrap();
    vm.set_cpu_model(setup.model);
    vm.set_exception_delivery(ExceptionDelivery::Outward);
    vm.write_bytes(PD, &(PT as u32 | 7).to_le_bytes()).unwrap();
    for page in 0..(MEMORY >> 12) as u32 {
        let entry = pte
            .iter()
            .find(|&&(p, _)| p == page)
            .map_or((page << 12) | 7, |&(_, e)| e);
        vm.write_bytes(PT + 4 * u64::from(page), &entry.to_le_bytes())
            .unwrap();
    }
    vm.write_bytes(CODE, code).unwrap();
    let mut cpu = vm.new_vcpu();
    cpu.cpu.rip = CODE;
    cpu.cpu.legacy.cr0 = 0x8000_0001;
    cpu.cpu.legacy.cr2 = 0xdead_beef;
    cpu.cpu.legacy.cr3 = PD as u32;
    cpu.cpu.legacy.cpl = setup.cpl;
    let dpl = u16::from(setup.cpl) << 5;
    for (i, segment) in cpu.cpu.legacy.segments.iter_mut().enumerate() {
        // CS, and SS, stay flat; DS and ES take the data class.
        let (base, limit) = match setup.data {
            Data::Segmented { limit } if i == 1 || i == 2 => (DATA, limit),
            _ => (0, u32::MAX),
        };
        segment.base = base;
        segment.limit = limit;
        segment.attributes = (if i == 0 { 0x9b } else { 0x93 }) | dpl | (1 << 14);
        segment.unusable = 0;
    }
    for &(reg, value) in gpr {
        cpu.cpu.gpr[reg] = value;
    }
    (vm, cpu)
}

/// Every byte the machine has: tables, code and data.
fn image(vm: &Vm) -> Vec<u8> {
    let mut bytes = vec![0; MEMORY as usize];
    for (page, bytes) in bytes.chunks_mut(0x1000).enumerate() {
        vm.read_bytes(page as u64 * 0x1000, bytes).unwrap();
    }
    bytes
}

fn word(vm: &Vm, at: u64) -> u32 {
    let mut bytes = [0; 4];
    vm.read_bytes(at, &mut bytes).unwrap();
    u32::from_le_bytes(bytes)
}

/// The block through Machine dispatch and, on a fresh machine, the same
/// instructions one at a time on the reference entry; both must stop with
/// the same exit, registers, CR2 and memory. Returns the dispatched machine
/// and its exit.
fn against_reference(
    setup: Setup,
    code: &[u8],
    pte: &[(u32, u32)],
    gpr: &[(usize, u64)],
) -> (Vm, Vcpu, Exit) {
    let (vm, mut cpu) = machine(setup, code, pte, gpr);
    let run = cpu.run_steps(&vm, 64, StepOptions::default()).unwrap();
    let StepStop::Exit(exit) = run.stop() else {
        panic!("{setup:?}: {run:?}")
    };
    let exit = exit.clone();
    let (reference_vm, mut reference) = machine(setup, code, pte, gpr);
    let mut steps = 0;
    let reference_exit = loop {
        if let Err(exit) = reference.interpret_paged_for_test(&reference_vm) {
            break exit;
        }
        steps += 1;
        assert!(steps < 64, "{setup:?}: the reference never stopped");
    };
    assert_eq!(
        format!("{exit:?}"),
        format!("{reference_exit:?}"),
        "{setup:?}: exit"
    );
    let (got, want) = (&cpu.cpu, &reference.cpu);
    assert_eq!(got.gpr, want.gpr, "{setup:?}: registers");
    assert_eq!(got.rip, want.rip, "{setup:?}: RIP");
    assert_eq!(
        format!("{:?}", got.flags),
        format!("{:?}", want.flags),
        "{setup:?}: flags"
    );
    assert_eq!(got.legacy.cr2, want.legacy.cr2, "{setup:?}: CR2");
    assert_eq!(
        format!("{:?}", got.legacy),
        format!("{:?}", want.legacy),
        "{setup:?}: system state"
    );
    assert!(
        image(&vm) == image(&reference_vm),
        "{setup:?}: memory differs from the reference"
    );
    (vm, cpu, exit)
}

fn exception(exit: &Exit) -> (u8, u32) {
    let Exit::Exception { vector, .. } = exit else {
        panic!("{exit:?}")
    };
    let code = match exit.fault_metadata().map(|m| m.error_code()) {
        Some(ErrorCode::Bits { value, .. }) => value,
        other => panic!("{exit:?}: {other:?}"),
    };
    (*vector, code)
}

const EAX: usize = 0;
const ECX: usize = 1;
const EDX: usize = 2;
const EBX: usize = 3;
const ESI: usize = 6;

/// A Segmented `MOV [m], r` whose address op exceeds the data segment's
/// limit: the address op fails before the operand's first access, so the
/// lazy instruction is abandoned and the transaction raises #GP(0) with
/// nothing written and CR2 kept (SDM Vol 3A §6.3; 80386 PRM §6.3.1.1,
/// §9.8.13 p. 9-17). With the page present, a store before it
/// leaves the page in the TLB and dirty, so the window the store would
/// prove exists; with the page absent, the #GP still comes first:
/// segmentation precedes paging (80386 PRM §§6.4.3–6.5 pp. 6-21–22;
/// Intel486 PRM §6.9 p. 6-25).
#[test]
fn a_segment_limit_fault_abandons_the_lazy_store() {
    for model in MODELS {
        for cpl in [0, 3] {
            for absent in [false, true] {
                let setup = Setup {
                    model,
                    cpl,
                    data: Data::Segmented { limit: 0x7ff },
                };
                // [mov [esi],ecx;] inc ecx; mov [ebx],eax; inc edx; ud2. The
                // dword at 7FEh straddles the limit, inside one page.
                let code: &[u8] = if absent {
                    &[0x41, 0x89, 0x03, 0x42, 0x0f, 0x0b]
                } else {
                    &[0x89, 0x0e, 0x41, 0x89, 0x03, 0x42, 0x0f, 0x0b]
                };
                let pte: &[(u32, u32)] = if absent { &[(8, 0)] } else { &[] };
                let gpr = [(EAX, 0x1122_3344), (ECX, 0x10), (EBX, 0x7fe), (ESI, 0)];
                let (vm, cpu, exit) = against_reference(setup, code, pte, &gpr);
                assert_eq!(exception(&exit), (13, 0), "{setup:?}");
                let at = if absent { 1 } else { 3 };
                assert_eq!(cpu.cpu.rip, CODE + at, "{setup:?}");
                assert_eq!(cpu.cpu.gpr[ECX], 0x11, "{setup:?}");
                assert_eq!(cpu.cpu.gpr[EDX], 0, "{setup:?}");
                assert_eq!(cpu.cpu.legacy.cr2, 0xdead_beef, "{setup:?}");
                assert_eq!(word(&vm, u64::from(DATA) + 0x7fc), 0, "{setup:?}");
                assert_eq!(word(&vm, u64::from(DATA) + 0x800), 0, "{setup:?}");
                let pte = if absent { 0 } else { DATA | 7 | A | D };
                assert_eq!(word(&vm, PT + 4 * 8), pte, "{setup:?}");
                if !absent {
                    assert_eq!(word(&vm, u64::from(DATA)), 0x10, "{setup:?}");
                }
            }
        }
    }
}

/// A `MOV [m]` whose page the TLB does not hold: the operand access finds
/// no window, the instruction is abandoned, and the transaction walks,
/// setting A (and D for a write) as the reference does (SDM Vol 3A §5.8;
/// 80386 PRM §5.2.4.3 p. 5-10), or faults with #PF naming the linear
/// address in CR2 and the access in the error code (SDM Vol 3A §7.15,
/// Event 14; 80386 PRM §9.8.14 pp. 9-17–19). The second store of the
/// block hits a page the TLB holds clean, which a write window does not
/// admit either.
#[test]
fn a_tlb_miss_abandons_the_lazy_access() {
    for model in MODELS {
        for cpl in [0, 3] {
            for data in [Data::Flat, Data::Segmented { limit: 0xffff }] {
                let base = match data {
                    Data::Flat => DATA,
                    Data::Segmented { .. } => 0,
                };
                let setup = Setup { model, cpl, data };
                let at = u64::from(base + 0x10);
                // mov eax,[ebx]; mov [ebx],ecx; mov [ebx+4],eax; inc edx; ud2
                let code = [0x8b, 0x03, 0x89, 0x0b, 0x89, 0x43, 0x04, 0x42, 0x0f, 0x0b];
                let gpr = [(ECX, 0x5566_7788), (EBX, at)];
                let (vm, cpu, exit) = against_reference(setup, &code, &[], &gpr);
                assert!(
                    matches!(exit, Exit::Exception { vector: 6, .. }),
                    "{setup:?}: {exit:?}"
                );
                assert_eq!(cpu.cpu.gpr[EDX], 1);
                assert_eq!(word(&vm, u64::from(DATA) + 0x10), 0x5566_7788);
                assert_eq!(word(&vm, PT + 4 * 8), DATA | 7 | A | D, "{setup:?}");
                // An absent page for a read and a write, and at CPL 3 a
                // read-only user page for a write and a supervisor page for a
                // read: (PTE, write, error code without U/S).
                for (entry, write, error) in [
                    (0, false, 0),
                    (0, true, 2),
                    (DATA | 5, true, 3),
                    (DATA | 3, false, 1),
                ] {
                    if entry != 0 && cpl != 3 {
                        continue;
                    }
                    // inc ecx; mov [ebx],ecx | mov eax,[ebx]; inc edx; ud2
                    let code: &[u8] = if write {
                        &[0x41, 0x89, 0x0b, 0x42, 0x0f, 0x0b]
                    } else {
                        &[0x41, 0x8b, 0x03, 0x42, 0x0f, 0x0b]
                    };
                    let (vm, cpu, exit) = against_reference(setup, code, &[(8, entry)], &gpr);
                    let error = error | if cpl == 3 { 4 } else { 0 };
                    assert_eq!(exception(&exit), (14, error), "{setup:?} {entry:#x}");
                    assert_eq!(cpu.cpu.legacy.cr2, DATA + 0x10, "{setup:?}");
                    assert_eq!(cpu.cpu.rip, CODE + 1, "{setup:?}");
                    assert_eq!(cpu.cpu.gpr[ECX], 0x5566_7789, "{setup:?}");
                    assert_eq!(word(&vm, u64::from(DATA) + 0x10), 0, "{setup:?}");
                }
            }
        }
    }
}

/// An instruction whose operand crosses into a second page that faults:
/// the first page is in the TLB, present and dirty, from the store before
/// it, so only the second page refuses; nothing of either part is written
/// (paging design §3.4; the #PF names the second page's first byte, SDM
/// Vol 3A §7.15, Event 14; 80386 PRM §9.8.14 pp. 9-17–19). A store and
/// a read-modify-write, both lazy `Fast` shapes.
#[test]
fn a_second_page_fault_commits_nothing_of_a_lazy_operand() {
    for model in MODELS {
        for cpl in [0, 3] {
            for data in [Data::Flat, Data::Segmented { limit: 0xffff }] {
                for rmw in [false, true] {
                    for next in [0, DATA + 0x1001] {
                        if next != 0 && cpl != 3 {
                            continue;
                        }
                        let base = match data {
                            Data::Flat => DATA,
                            Data::Segmented { .. } => 0,
                        };
                        let setup = Setup { model, cpl, data };
                        // mov [esi],ecx; mov|add [ebx],eax; inc edx; ud2
                        let code = [
                            0x89,
                            0x0e,
                            if rmw { 0x01 } else { 0x89 },
                            0x03,
                            0x42,
                            0x0f,
                            0x0b,
                        ];
                        let gpr = [
                            (EAX, 0x1122_3344),
                            (ECX, 0x0bad_f00d),
                            (EBX, u64::from(base + 0xffe)),
                            (ESI, u64::from(base + 0x800)),
                        ];
                        let (vm, cpu, exit) = against_reference(setup, &code, &[(9, next)], &gpr);
                        let error = 2 | u32::from(next != 0) | if cpl == 3 { 4 } else { 0 };
                        assert_eq!(exception(&exit), (14, error), "{setup:?} rmw={rmw}");
                        assert_eq!(cpu.cpu.legacy.cr2, DATA + 0x1000, "{setup:?}");
                        assert_eq!(cpu.cpu.rip, CODE + 2, "{setup:?}");
                        assert_eq!(word(&vm, u64::from(DATA) + 0x800), 0x0bad_f00d);
                        assert_eq!(word(&vm, u64::from(DATA) + 0xffc), 0, "{setup:?}");
                        assert_eq!(word(&vm, u64::from(DATA) + 0x1000), 0, "{setup:?}");
                        assert_eq!(word(&vm, PT + 4 * 8), DATA | 7 | A | D, "{setup:?}");
                    }
                }
            }
        }
    }
}

/// One slice of the mixed-mode loop: its stop, the steps, the retired count,
/// the whole CPU state, the TLB and a hash of the RAM below B0000h, where
/// every table, stack, code and data byte of the loop lies.
type Slice = (String, u64, u64, String, String, u64);

/// The mixed-mode loop (`paged_churn::setup_os16`) of `iterations` in slices
/// of `budget` steps, the port inputs answered, until its HLT; and its RAM.
fn mixed_mode_slices(iterations: u32, budget: u64) -> (Vec<Slice>, Vec<u8>) {
    use std::hash::{Hash, Hasher};
    use x86jit_tests::paged_churn;
    let (vm, mut cpu) = paged_churn::setup_os16(CpuModel::I80486Dx, iterations);
    let mut slices = Vec::new();
    let mut memory = vec![0; 0xb_0000];
    loop {
        let run = cpu.run_steps(&vm, budget, StepOptions::default()).unwrap();
        vm.read_bytes(0, &mut memory).unwrap();
        let mut hash = std::collections::hash_map::DefaultHasher::new();
        memory.hash(&mut hash);
        slices.push((
            format!("{:?}", run.stop()),
            run.steps(),
            cpu.retired_instructions(),
            format!("{:?}", cpu.cpu),
            format!("{:x?}", cpu.paging_tlb_for_test()),
            hash.finish(),
        ));
        match run.into_stop() {
            StepStop::Exit(Exit::PortIo { dir, .. }) => {
                if dir == x86jit_core::PortDir::In {
                    cpu.complete_port_in(0x5a);
                }
            }
            StepStop::Exit(Exit::BudgetExhausted) => {}
            StepStop::Exit(Exit::Hlt) => {
                let mut all = vec![0; paged_churn::MEMORY as usize];
                vm.read_bytes(0, &mut all).unwrap();
                return (slices, all);
            }
            stop => panic!("{stop:?}"),
        }
        assert!(slices.len() < 10_000, "the loop ends");
    }
}

/// The TLB lane (`paging::execute_tlb_fast`) runs the instructions that
/// have no operand window before they start but make every access that can
/// miss before their first write: string elements, IN and OUT, INT n through
/// an interrupt gate from V86 and from CPL 3, POP Sreg, LES, PUSHA, POPA,
/// PUSHF, POPF, PUSH and POP of memory, CLI, STI and DIV. The mixed-mode loop
/// (ring 0, V86 at IOPL 3 and 16-bit code at CPL 3, paged) takes it on each
/// of those, and ends every slice, at every step budget, as it does with
/// every lane off (the operand transaction): the stop, the steps, the CPU,
/// the TLB and RAM.
#[test]
fn the_tlb_lane_runs_a_mixed_mode_loop_as_the_transaction_does() {
    let hits = x86jit_core::interp::paging_fast_lane_hits_for_test;
    for (iterations, budget) in [(4, 1), (12, 7), (24, 64)] {
        let before = hits();
        let (lanes, ram) = mixed_mode_slices(iterations, budget);
        let taken = hits() - before;
        let (transaction, reference_ram) =
            x86jit_core::interp::without_paging_fast_lanes_for_test(|| {
                mixed_mode_slices(iterations, budget)
            });
        assert_eq!(hits() - before, taken, "a lane ran while off");
        // About 35 an iteration: 20 string elements, 2 ports, 2 INT, the
        // stack, flag and segment loads, and the IRETs (`execute_iret_fast`).
        assert!(
            taken > 30 * u64::from(iterations),
            "budget {budget}: {taken} lanes"
        );
        assert_eq!(lanes.len(), transaction.len(), "budget {budget}");
        for (index, (lane, reference)) in lanes.iter().zip(&transaction).enumerate() {
            assert_eq!(lane.0, reference.0, "budget {budget} slice {index}: stop");
            assert_eq!(
                (lane.1, lane.2),
                (reference.1, reference.2),
                "budget {budget} slice {index}: steps, retired"
            );
            assert_eq!(lane.3, reference.3, "budget {budget} slice {index}: CPU");
            assert_eq!(lane.4, reference.4, "budget {budget} slice {index}: TLB");
            assert_eq!(lane.5, reference.5, "budget {budget} slice {index}: RAM");
        }
        if ram != reference_ram {
            let at = ram.iter().zip(&reference_ram).position(|(a, b)| a != b);
            panic!("budget {budget}: RAM differs first at {at:x?}");
        }
    }
}

/// One slice of a fallback witness: the stop, the steps, the retired count,
/// the CPU, the TLB and every byte of RAM (the tables' A and D bits
/// included).
type Fallback = (String, u64, u64, String, String, Vec<u8>);

/// `machine` with `prepare` applied, run in slices of `budget` steps until
/// it stops with anything but the budget.
fn fallback_slices(
    setup: Setup,
    code: &[u8],
    pte: &[(u32, u32)],
    gpr: &[(usize, u64)],
    prepare: &dyn Fn(&Vm, &mut Vcpu),
    budget: u64,
) -> Vec<Fallback> {
    let (vm, mut cpu) = machine(setup, code, pte, gpr);
    prepare(&vm, &mut cpu);
    let mut slices = Vec::new();
    loop {
        let run = cpu.run_steps(&vm, budget, StepOptions::default()).unwrap();
        let stop = format!("{:?}", run.stop());
        slices.push((
            stop,
            run.steps(),
            cpu.retired_instructions(),
            format!("{:?}", cpu.cpu),
            format!("{:x?}", cpu.paging_tlb_for_test()),
            image(&vm),
        ));
        if !matches!(run.stop(), StepStop::Exit(Exit::BudgetExhausted)) || slices.len() == 64 {
            return slices;
        }
    }
}

/// The instruction `code` starts with ends, on the TLB lane
/// (`paging::execute_tlb_fast`) and its fallback, as with every lane off:
/// on the 386 and the 486, at step budgets 1 and 64, every slice's stop,
/// CPU, TLB and RAM are those of the operand transaction, and the run
/// ends in the stop `ends` names.
#[allow(clippy::too_many_arguments)]
fn falls_back_exactly(
    name: &str,
    ends: &str,
    cpl: u8,
    code: &[u8],
    pte: &[(u32, u32)],
    gpr: &[(usize, u64)],
    prepare: &dyn Fn(&Vm, &mut Vcpu),
) {
    for model in MODELS {
        let setup = Setup {
            model,
            cpl,
            data: Data::Flat,
        };
        for budget in [1, 64] {
            let lanes = fallback_slices(setup, code, pte, gpr, prepare, budget);
            let transaction = x86jit_core::interp::without_paging_fast_lanes_for_test(|| {
                fallback_slices(setup, code, pte, gpr, prepare, budget)
            });
            assert_eq!(lanes.len(), transaction.len(), "{name} {model:?} {budget}");
            for (index, (lane, reference)) in lanes.iter().zip(&transaction).enumerate() {
                let at = format!("{name} {model:?} budget {budget} slice {index}");
                assert_eq!(lane.0, reference.0, "{at}: stop");
                assert_eq!((lane.1, lane.2), (reference.1, reference.2), "{at}");
                assert_eq!(lane.3, reference.3, "{at}: CPU");
                assert_eq!(lane.4, reference.4, "{at}: TLB");
                if lane.5 != reference.5 {
                    let first = lane.5.iter().zip(&reference.5).position(|(a, b)| a != b);
                    panic!("{at}: RAM differs first at {first:x?}");
                }
            }
            let stop = &lanes.last().unwrap().0;
            assert!(stop.contains(ends), "{name} {model:?}: {stop}");
        }
    }
}

const ESP: usize = 4;
const EDI: usize = 7;
/// The page past `DATA` (9000h), the one past it (A000h), and the stack's
/// pages (B000h below C000h).
const NEXT: u32 = 0x9000;
const FAR: u32 = 0xa000;
const STACK_TOP: u64 = 0xc000;

fn none(_: &Vm, _: &mut Vcpu) {}

/// A GDT at 5000h whose selector 10h is `descriptor`.
fn gdt(descriptor: u64) -> impl Fn(&Vm, &mut Vcpu) {
    move |vm: &Vm, cpu: &mut Vcpu| {
        vm.write_bytes(0x5010, &descriptor.to_le_bytes()).unwrap();
        cpu.cpu.legacy.gdtr.base = 0x5000;
        cpu.cpu.legacy.gdtr.limit = 0x17;
    }
}

/// MOVS whose source the TLB holds and whose destination is not present,
/// read-only at CPL 3, or clean (every page starts with D clear); REP MOVS
/// across a missing page. A page fault, or the D update, falls back before
/// the store (80386 PRM §5.2.4.3 p. 5-10, §9.8.14 pp. 9-17–19).
#[test]
fn movs_falls_back_exactly_before_its_store() {
    // MOV EAX,[ESI]; MOVSD; HLT
    let movs = [0x8b, 0x06, 0xa5, 0xf4];
    let gpr = [(ESI, u64::from(DATA)), (EDI, u64::from(FAR))];
    falls_back_exactly(
        "movs absent",
        "vector: 14",
        0,
        &movs,
        &[(FAR >> 12, 0)],
        &gpr,
        &none,
    );
    falls_back_exactly(
        "movs read-only",
        "vector: 14",
        3,
        &movs,
        &[(FAR >> 12, FAR | 5)],
        &gpr,
        &none,
    );
    falls_back_exactly("movs clean", "Hlt", 0, &movs, &[], &gpr, &none);
    // REP MOVSD of 8 into a missing page from A000h - 10h.
    falls_back_exactly(
        "rep movs",
        "vector: 14",
        0,
        &[0xf3, 0xa5, 0xf4],
        &[(FAR >> 12, 0)],
        &[
            (ESI, u64::from(DATA)),
            (EDI, u64::from(FAR) - 0x10),
            (ECX, 8),
        ],
        &none,
    );
}

/// PUSH m with an absent stack page, POP m with an absent destination, and
/// PUSHAD whose frame crosses into an absent page.
#[test]
fn stack_operations_fall_back_exactly() {
    let stack = [(0xb, 0)];
    // PUSH DWORD [8000h]; HLT
    falls_back_exactly(
        "push m",
        "vector: 14",
        0,
        &[0xff, 0x35, 0x00, 0x80, 0x00, 0x00, 0xf4],
        &stack,
        &[(ESP, STACK_TOP)],
        &none,
    );
    // POP DWORD [A000h]; HLT
    falls_back_exactly(
        "pop m",
        "vector: 14",
        0,
        &[0x8f, 0x05, 0x00, 0xa0, 0x00, 0x00, 0xf4],
        &[(FAR >> 12, 0)],
        &[(ESP, STACK_TOP - 0x100)],
        &none,
    );
    // PUSHAD at ESP C010h: the frame crosses into B000h.
    falls_back_exactly(
        "pushad",
        "vector: 14",
        0,
        &[0x60, 0xf4],
        &stack,
        &[(ESP, STACK_TOP + 0x10)],
        &none,
    );
}

/// DIV of a memory operand that holds zero: the divide error is an exit
/// the lane does not keep (SDM Vol 2A DIV, Protected Mode Exceptions).
#[test]
fn a_divide_error_falls_back_exactly() {
    // DIV DWORD [ESI]; HLT
    falls_back_exactly(
        "div m",
        "vector: 0,",
        0,
        &[0xf7, 0x36, 0xf4],
        &[],
        &[(ESI, u64::from(NEXT)), (EAX, 7)],
        &none,
    );
}

/// POP DS of a descriptor whose accessed bit is clear, of one not present,
/// and from a GDT page not present; LES from a GDT page not present.
#[test]
fn segment_loads_fall_back_exactly() {
    // PUSH 10h; POP DS; HLT
    let pop = [0x6a, 0x10, 0x1f, 0xf4];
    let gpr = [(ESP, STACK_TOP)];
    falls_back_exactly(
        "pop ds a",
        "Hlt",
        0,
        &pop,
        &[],
        &gpr,
        &gdt(0x00cf_9200_0000_ffff),
    );
    falls_back_exactly(
        "pop ds absent",
        "vector: 11",
        0,
        &pop,
        &[],
        &gpr,
        &gdt(0x00cf_1300_0000_ffff),
    );
    falls_back_exactly(
        "pop ds gdt page",
        "vector: 14",
        0,
        &pop,
        &[(5, 0)],
        &gpr,
        &gdt(0x00cf_9300_0000_ffff),
    );
    // LES EAX,[ESI] with the far pointer 10h:0 at DATA; HLT
    let far = |vm: &Vm, cpu: &mut Vcpu| {
        gdt(0x00cf_9300_0000_ffff)(vm, cpu);
        vm.write_bytes(u64::from(DATA), &[0, 0, 0, 0, 0x10, 0])
            .unwrap();
    };
    falls_back_exactly(
        "les gdt page",
        "vector: 14",
        0,
        &[0xc4, 0x06, 0xf4],
        &[(5, 0)],
        &[(ESI, u64::from(DATA))],
        &far,
    );
}

/// IN at CPL 3 above IOPL 0, whose 386 TSS's I/O map lies on a page not
/// present: the map read faults inside the privilege check (80386 PRM
/// §8.3.2 pp. 8-5–6).
#[test]
fn an_io_map_on_an_absent_page_falls_back_exactly() {
    let tss = |vm: &Vm, cpu: &mut Vcpu| {
        // The map base, 1000h past the TSS at 6000h: the map at 7000h.
        vm.write_bytes(0x6066, &0x1000u16.to_le_bytes()).unwrap();
        cpu.cpu.legacy.tr.selector = 0x18;
        cpu.cpu.legacy.tr.cache.base = 0x6000;
        cpu.cpu.legacy.tr.cache.limit = 0x2067;
        cpu.cpu.legacy.tr.cache.attributes = 0x8b;
    };
    // IN AL,DX; HLT
    falls_back_exactly(
        "in",
        "vector: 14",
        3,
        &[0xec, 0xf4],
        &[(7, 0)],
        &[(EDX, 0x80)],
        &tss,
    );
}
