//! Paged Segmented and V86 proofs under the reduced paging identity
//! (xj-to9.104, decision-20 amendment of 2026-11-29): the identity names the
//! CS cache, the SS cache (Segmented, whose lift bakes it) or SS.B (Checked
//! and V86) and EFLAGS.VM, and every DS, ES, FS and GS operand is a live
//! check of the live cache. Each program runs on two machines, one with the
//! reduced identity and one with the complete stamp and its baked data
//! segments (`Vcpu::set_complete_paged_identity_for_test`), which must agree
//! after every call.
use x86jit_core::{CpuModel, Exit, StepOptions, StepStop, Vcpu, Vm};
use x86jit_tests::paged_churn;

#[path = "../support/descriptor_fixture.rs"]
#[allow(dead_code)]
mod fixture;

const MODELS: [CpuModel; 2] = [CpuModel::I80386, CpuModel::I80486Dx];
// Step budgets per call, in turn: single steps, short slices, a whole block
// and more, so a call ends at every position of a block.
const SCHEDULE: [u64; 10] = [1, 2, 3, 7, 13, 64, 997, 5, 4096, 100_000];

/// Runs the program `make` builds on two machines, the reduced paging
/// identity against the complete one, for about `total` steps or until it
/// exits, comparing the step result, the registers, the retired count and
/// the RAM after every call. Returns each machine's paged lifts.
fn lockstep(what: &str, make: &dyn Fn() -> (Vm, Vcpu), total: u64) -> [u64; 2] {
    let (vm_a, mut a) = make();
    let (vm_b, mut b) = make();
    b.set_complete_paged_identity_for_test(true);
    let size = paged_churn::MEMORY as usize;
    let (mut ram_a, mut ram_b) = (vec![0; size], vec![0; size]);
    let mut steps = 0;
    let mut call = 0;
    let mut skipped = 0;
    'run: loop {
        for &budget in &SCHEDULE {
            a.take_skipped_paged_selections_for_test();
            let ra = a.run_steps(&vm_a, budget, StepOptions::default());
            skipped += a.take_skipped_paged_selections_for_test();
            let rb = b.run_steps(&vm_b, budget, StepOptions::default());
            let at = format!("{what}: call {call}, budget {budget}");
            assert_eq!(format!("{ra:?}"), format!("{rb:?}"), "{at}");
            assert_eq!(format!("{:?}", a.cpu), format!("{:?}", b.cpu), "{at}");
            assert_eq!(a.retired_instructions(), b.retired_instructions(), "{at}");
            vm_a.read_bytes(0, &mut ram_a).unwrap();
            vm_b.read_bytes(0, &mut ram_b).unwrap();
            assert!(ram_a == ram_b, "{at}: RAM differs");
            call += 1;
            let run = ra.unwrap();
            steps += run.steps();
            let exited = !matches!(run.stop(), StepStop::Exit(Exit::BudgetExhausted));
            if exited || steps >= total {
                break 'run;
            }
        }
    }
    assert!(skipped > 0, "{what}: no retained selections");
    [a.paging_cache_for_test().2, b.paging_cache_for_test().2]
}

// The segment-reload loops of `machine32_paged_churn` (`seg16:T`,
// `v86seg:T`): 16-bit code at CPL 3 (paged Segmented) and in V86 at IOPL 3
// that loads DS and ES from 256 pairs at distinct bases each iteration, with
// near and far calls and DS, ES and SS operands. The complete identity lifts
// the loop under every pair; the reduced one lifts it once per code segment.
#[test]
fn paged_segment_reload_loops_match_the_complete_identity() {
    for model in MODELS {
        for v86 in [false, true] {
            let what = format!("{model:?} v86={v86}");
            let make = move || paged_churn::setup_segments(model, 3000, 256, v86);
            let [reduced, complete] = lockstep(&what, &make, u64::MAX);
            assert!(
                reduced * 20 < complete,
                "{what}: {reduced} lifts against {complete}"
            );
        }
    }
}

// `paged_churn::setup_segment_faults`: the same reload loop, with data and
// stack segments whose limits and types fault after the reload: a 7Fh DS
// limit, expand-down DS limits and a null DS (#GP(0), SDM Vol 3A §§3.4.2,
// 6.3); a word at offset FFFFh through DS and ES, past a 64 KiB bound and
// an expand-down segment's with B clear, within one with B set (§3.4.5.1);
// a 67h 32-bit offset of 12340h in 16-bit code; a small ES
// limit, expand-down ES and a read-only ES under a read-modify-write
// (§§3.4.5.1, 6.4), and SS with a 7FFFh limit or an expand-down limit at
// the stack pointer, with B clear and set (#SS(0), §6.3), plus CLI at CPL 3
// and IOPL 0 (#GP(0), Vol 2A CLI). In V86 at IOPL 0 (SDM Vol 3B §20.2.7):
// CLI, PUSHF and INT n (#GP(0)), and a word at offset FFFFh and the 67h
// offset (#GP(0), §20.1.1). A ring-0 handler skips each faulting
// instruction, so one block runs under every segment set, faulting or not,
// at every position.
#[test]
fn paged_segment_faults_after_reloads_match_the_complete_identity() {
    for model in MODELS {
        for v86 in [false, true] {
            let what = format!("{model:?} v86={v86}");
            let make = move || paged_churn::setup_segment_faults(model, v86);
            let [reduced, complete] = lockstep(&what, &make, 400_000);
            assert!(
                reduced < complete,
                "{what}: {reduced} lifts against {complete}"
            );
            // Both handlers ran: the program faults as intended.
            let (vm, mut cpu) = make();
            cpu.run_steps(&vm, 20_000, StepOptions::default()).unwrap();
            let mut counts = [0; 8];
            vm.read_bytes(paged_churn::FAULT_COUNTERS, &mut counts)
                .unwrap();
            let gp = u32::from_le_bytes(counts[..4].try_into().unwrap());
            let ss = u32::from_le_bytes(counts[4..].try_into().unwrap());
            assert!(gp > 100, "{what}: {gp} #GP");
            assert_eq!(ss > 100, !v86, "{what}: {ss} #SS");
        }
    }
}

// Random slices follow budgets 1..32, ending at every position in the
// reload/far-call loop. The complete reference also selects complete stamps.
#[test]
fn paged_selection_random_slices_match_complete_in_both_tiers() {
    use x86jit_core::MachineJitMode;
    use x86jit_cranelift::JitBackend;
    for model in MODELS {
        for v86 in [false, true] {
            for mode in [MachineJitMode::Off, MachineJitMode::Forced] {
                let make = || {
                    let (vm, original) = paged_churn::setup_segments(model, 64, 256, v86);
                    let mut image = vec![0; paged_churn::MEMORY as usize];
                    vm.read_bytes(0, &mut image).unwrap();
                    let mut vm = Vm::with_backend(
                        x86jit_core::VmConfig::flat(paged_churn::MEMORY),
                        Box::new(JitBackend::new()),
                    );
                    vm.set_cpu_model(model);
                    vm.map(
                        0,
                        image.len(),
                        x86jit_core::Prot::RWX,
                        x86jit_core::RegionKind::Ram,
                    )
                    .unwrap();
                    vm.write_bytes(0, &image).unwrap();
                    vm.set_machine_jit_for_test(mode);
                    let mut cpu = vm.new_vcpu();
                    cpu.cpu = original.cpu;
                    (vm, cpu)
                };
                let (avm, mut a) = make();
                let (bvm, mut b) = make();
                b.set_complete_paged_identity_for_test(true);
                let mut random = 0x13579bdfu32;
                let mut ended = false;
                let mut skipped = 0;
                for call in 0..512 {
                    random ^= random << 13;
                    random ^= random >> 17;
                    random ^= random << 5;
                    let budget = if call < 32 {
                        call + 1
                    } else {
                        1 + u64::from(random % 97)
                    };
                    let what = format!("{model:?} v86={v86} {mode:?} call={call} budget={budget}");
                    a.take_skipped_paged_selections_for_test();
                    let ar = a.run_steps(&avm, budget, StepOptions::default());
                    skipped += a.take_skipped_paged_selections_for_test();
                    let br = b.run_steps(&bvm, budget, StepOptions::default());
                    assert_eq!(format!("{ar:?}"), format!("{br:?}"), "{what}");
                    super::machine_j1_lockstep::same(&a, &b, &what);
                    assert_eq!(a.paging_tlb_for_test(), b.paging_tlb_for_test(), "{what}");
                    let mut am = vec![0; paged_churn::MEMORY as usize];
                    let mut bm = vec![0; am.len()];
                    avm.read_bytes(0, &mut am).unwrap();
                    bvm.read_bytes(0, &mut bm).unwrap();
                    assert!(am == bm, "{what}: RAM");
                    if !matches!(ar.unwrap().stop(), StepStop::Exit(Exit::BudgetExhausted)) {
                        ended = true;
                        break;
                    }
                }
                assert!(ended);
                if mode == MachineJitMode::Forced && v86 {
                    // Canonical reload chains no longer request reselection
                    // (decision-34 §7); require the continuation instead.
                    assert!(a.machine_jit_counters_for_test().chained_loads > 0);
                } else {
                    assert!(skipped > 10, "{model:?} {mode:?} v86={v86}: {skipped}");
                }
                if mode == MachineJitMode::Forced {
                    let counts = a.machine_jit_counters_for_test();
                    assert!(
                        counts.compiled_retired > 50,
                        "{model:?} v86={v86}: {counts:?}"
                    );
                }
            }
        }
    }
}

// Flat 32-bit code and data at CPL 0 with the low 4 MiB identity-mapped,
// for the witnesses that leave a paged walk other than by its end.
mod leaving {
    use super::super::machine_j1_lockstep::{same, same_memory};
    use x86jit_core::{
        CpuModel, ExceptionDelivery, Exit, MachineJitMode, Prot, RegionKind, SegmentCache,
        StepOptions, StepStop, Vcpu, Vm, VmConfig,
    };
    use x86jit_cranelift::JitBackend;

    const TIERS: [MachineJitMode; 2] = [MachineJitMode::Off, MachineJitMode::Forced];
    const PG: u32 = 1 << 31;
    /// Flat code and data, then data of limit FFFh, of limit 7FFFh and with
    /// the D/B bit clear, 32-bit code of limit FFFFFh, and an unmapped one.
    const CODE: u16 = 0x08;
    const FLAT: u16 = 0x10;
    const SMALL: u16 = 0x18;
    const CODE_LIMITED: u16 = 0x30;
    const DATA: [(u16, u32, u16); 4] = [
        (FLAT, u32::MAX, 0xc093),
        (SMALL, 0xfff, 0x4093),
        (0x20, 0x7fff, 0x4093),
        (0x28, u32::MAX, 0x8093),
    ];
    const DEVICE: u32 = 0xc000;
    const HANDLER: u32 = 0xe000;

    fn cache(limit: u32, attributes: u16) -> SegmentCache {
        SegmentCache {
            limit,
            attributes,
            ..SegmentCache::default()
        }
    }

    fn machine(mode: MachineJitMode, code: &[u8]) -> (Vm, Vcpu) {
        let mut vm = Vm::with_backend(VmConfig::flat(0x20_0000), Box::new(JitBackend::new()));
        vm.set_cpu_model(CpuModel::I80386);
        vm.set_exception_delivery(ExceptionDelivery::Outward);
        let device = u64::from(DEVICE);
        vm.map(0, DEVICE as usize, Prot::RWX, RegionKind::Ram)
            .unwrap();
        vm.map(device, 0x1000, Prot::RW, RegionKind::Trap).unwrap();
        let above = device + 0x1000;
        vm.map(
            above,
            0x20_0000 - above as usize,
            Prot::RWX,
            RegionKind::Ram,
        )
        .unwrap();
        vm.set_machine_jit_for_test(mode);
        // SDM Vol 3A §5.3: one directory entry, 1024 identity pages.
        vm.write_bytes(0x10000, &0x11007u32.to_le_bytes()).unwrap();
        for page in 0..1024u32 {
            let at = 0x11000 + 4 * u64::from(page);
            vm.write_bytes(at, &((page << 12) | 7).to_le_bytes())
                .unwrap();
        }
        // SDM Vol 3A §3.4.5: segment descriptors.
        let code_flat = [(CODE, u32::MAX, 0xc09b), (CODE_LIMITED, 0xf_ffff, 0x409b)];
        for (selector, limit, attributes) in DATA.into_iter().chain(code_flat) {
            super::fixture::descriptor(&vm, 0x12000 + u64::from(selector), 0, limit, attributes);
        }
        // SDM Vol 3A §7.11: a 32-bit interrupt gate whose handler returns.
        let gate = u64::from(HANDLER) | (u64::from(CODE) << 16) | (0x8e00 << 32);
        vm.write_bytes(0x13000 + 8 * 0x30, &gate.to_le_bytes())
            .unwrap();
        vm.write_bytes(u64::from(HANDLER), &[0x43, 0xcf]).unwrap();
        vm.write_bytes(0x1000, code).unwrap();
        let mut cpu = vm.new_vcpu();
        let l = &mut cpu.cpu.legacy;
        l.cr0 = PG | 1;
        l.cr3 = 0x10000;
        l.a20_enabled = 1;
        (l.gdtr.base, l.gdtr.limit) = (0x12000, 0x37);
        (l.idtr.base, l.idtr.limit) = (0x13000, 8 * 0x31 - 1);
        l.segments = [cache(u32::MAX, 0xc093); 6];
        l.segments[0] = cache(u32::MAX, 0xc09b);
        let c = &mut cpu.cpu;
        (c.cs, c.ds, c.es, c.ss, c.fs, c.gs) = (CODE, FLAT, FLAT, FLAT, FLAT, FLAT);
        c.gpr[4] = 0xbf00;
        c.rip = 0x1000;
        c.flags.if_ = true;
        (vm, cpu)
    }

    /// Runs at `budget` steps a call until the machine exits.
    fn run(vm: &Vm, cpu: &mut Vcpu, budget: u64) -> Exit {
        for _ in 0..1000 {
            let run = cpu.run_steps(vm, budget, StepOptions::default()).unwrap();
            match run.stop() {
                StepStop::Exit(Exit::BudgetExhausted) => {}
                StepStop::Exit(exit) => return exit.clone(),
                stop => panic!("{stop:?}"),
            }
        }
        panic!("no exit");
    }

    #[track_caller]
    fn limited(exit: Exit, cpu: &Vcpu, what: &str) {
        assert!(
            matches!(exit, Exit::Exception { vector: 13, .. }),
            "{what}: {exit:?}"
        );
        assert_eq!(cpu.cpu.gpr[1], 0, "{what}");
    }

    fn load(segment: u8, selector: u16) -> Vec<u8> {
        // MOV EAX, imm32; MOV Sreg, EAX.
        let mut code = vec![0xb8];
        code.extend(u32::from(selector).to_le_bytes());
        code.extend([0x8e, 0xc0 | (segment << 3)]);
        code
    }

    fn paging(enabled: bool) -> Vec<u8> {
        let mut code = vec![0x0f, 0x20, 0xc0];
        code.push(if enabled { 0x0d } else { 0x25 });
        code.extend((if enabled { PG } else { !PG }).to_le_bytes());
        code.extend([0x0f, 0x22, 0xc0, 0xeb, 0]);
        code
    }

    /// `MOV ECX, Sreg:[offset]`.
    fn read(prefix: u8, offset: u32) -> Vec<u8> {
        let mut code = vec![prefix, 0x8b, 0x0d];
        code.extend(offset.to_le_bytes());
        code
    }

    // A DS load in an interval with CR0.PG clear, which the guest leaves and
    // enters by MOV CR0, keeps its limit (SDM Vol 3A §§3.4.3, 6.3).
    #[test]
    fn a_load_in_a_guest_unpaged_interval_keeps_its_limit() {
        let code = [
            paging(false),
            load(3, SMALL),
            paging(true),
            read(0x3e, 0x8000),
            vec![0xf4],
        ]
        .concat();
        for mode in TIERS {
            for budget in [1, 2, 3, 5, 1000] {
                let (vm, mut cpu) = machine(mode, &code);
                let exit = run(&vm, &mut cpu, budget);
                limited(exit, &cpu, &format!("{mode:?} budget {budget}"));
            }
        }
    }

    // The embedder clears CR0.PG between runs; the guest loads DS and sets it.
    #[test]
    fn a_load_in_an_embedder_unpaged_interval_keeps_its_limit() {
        let code = [
            vec![0x43, 0x43, 0xeb, 0],
            load(3, SMALL),
            paging(true),
            read(0x3e, 0x8000),
            vec![0xf4],
        ]
        .concat();
        for mode in TIERS {
            for budget in [1, 2, 3, 5, 1000] {
                let (vm, mut cpu) = machine(mode, &code);
                cpu.run_steps(&vm, 3, StepOptions::default()).unwrap();
                cpu.cpu.legacy.cr0 &= !PG;
                let exit = run(&vm, &mut cpu, budget);
                limited(exit, &cpu, &format!("{mode:?} budget {budget}"));
            }
        }
    }

    // A block that loads DS and then faults is abandoned: the embedder
    // restores the state from before it.
    #[test]
    fn a_restore_after_a_failing_block_keeps_the_next_limit() {
        let failing = [load(3, SMALL), read(0x3e, 0x100100), vec![0xf4]].concat();
        let next = [
            load(0, FLAT),
            vec![0xeb, 0],
            load(3, SMALL),
            vec![0xeb, 0],
            read(0x3e, 0x8000),
            vec![0xf4],
        ]
        .concat();
        for mode in TIERS {
            for budget in [1, 2, 3, 5, 1000] {
                let what = format!("{mode:?} budget {budget}");
                let (vm, mut cpu) = machine(mode, &failing);
                vm.write_bytes(0x4000, &next).unwrap();
                cpu.cpu.es = DATA[2].0;
                cpu.cpu.legacy.segments[2] = cache(DATA[2].1, DATA[2].2);
                let saved = cpu.cpu.clone();
                let exit = run(&vm, &mut cpu, 1000);
                assert!(matches!(exit, Exit::Exception { vector: 13, .. }));
                cpu.cpu = saved;
                cpu.cpu.rip = 0x4000;
                let exit = run(&vm, &mut cpu, budget);
                limited(exit, &cpu, &what);
            }
        }
    }

    // Random programs of segment loads, limit-checked operands, MOV CR0
    // round trips, far jumps, interrupts and device reads, in random slices
    // from one step up, with embedder edits of CR0.PG, the segment caches and
    // A20 and restores of earlier states between the slices, against the
    // interpreter under complete identities.
    #[test]
    fn embedder_edits_between_slices_match_the_complete_identity() {
        let (mut skipped, mut faults) = (0, 0);
        for mode in TIERS {
            for seed in 1..=6u32 {
                let mut random = seed.wrapping_mul(0x9e37_79b9);
                let mut pick = move |n: u32| {
                    random ^= random << 13;
                    random ^= random >> 17;
                    random ^= random << 5;
                    (random >> 8) % n
                };
                let mut code = Vec::new();
                let mut starts = Vec::new();
                for _ in 0..96 {
                    starts.push(0x1000 + code.len() as u64);
                    // DS, ES, FS and GS: encodings and override prefixes.
                    let (segment, prefix) =
                        [(3, 0x3e), (0, 0x26), (4, 0x64), (5, 0x65)][pick(4) as usize];
                    match pick(16) {
                        0..=4 => code.extend(load(segment, DATA[pick(4) as usize].0)),
                        5..=8 => {
                            let offset = [0x6010, 0x610, 0x9010, 0x100][pick(4) as usize];
                            code.extend(read(prefix, offset));
                        }
                        9 => code.extend(read(prefix, DEVICE)),
                        10 | 11 => code.extend([0xeb, 0]),
                        12 => code.extend(paging(pick(3) != 0)),
                        13 => {
                            let target = 0x1000 + code.len() as u32 + 7;
                            code.push(0xea);
                            code.extend(target.to_le_bytes());
                            let selector = if pick(2) == 0 { CODE } else { CODE_LIMITED };
                            code.extend(selector.to_le_bytes());
                        }
                        14 => code.extend([0xcd, 0x30]),
                        _ => code.push(0x43),
                    }
                }
                let back = -(code.len() as i32) - 5;
                code.push(0xe9);
                code.extend(back.to_le_bytes());

                let (avm, mut a) = machine(mode, &code);
                let (bvm, mut b) = machine(MachineJitMode::Off, &code);
                b.set_complete_paged_identity_for_test(true);
                let mut saved = a.cpu.clone();
                for call in 0..600 {
                    let budget = 1 + u64::from(pick(1 + call / 8));
                    let what = format!("{mode:?} seed {seed} call {call} budget {budget}");
                    a.take_skipped_paged_selections_for_test();
                    let ar = a.run_steps(&avm, budget, StepOptions::default());
                    skipped += a.take_skipped_paged_selections_for_test();
                    let br = b.run_steps(&bvm, budget, StepOptions::default());
                    assert_eq!(format!("{ar:?}"), format!("{br:?}"), "{what}");
                    same(&a, &b, &what);
                    if call % 100 == 99 {
                        same_memory(&avm, &bvm, &[(0, u64::from(DEVICE))], &what);
                    }
                    let mut restore = pick(24) == 0;
                    match ar.unwrap().stop() {
                        StepStop::Exit(Exit::BudgetExhausted) => {}
                        StepStop::Exit(Exit::MmioRead { .. }) => {
                            if pick(4) == 0 {
                                let enabled = !a.a20_enabled();
                                a.set_a20_enabled(enabled);
                                b.set_a20_enabled(enabled);
                            }
                            a.complete_mmio_read(0x1234);
                            b.complete_mmio_read(0x1234);
                            continue;
                        }
                        StepStop::Exit(Exit::Exception { vector: 13, .. }) => {
                            faults += 1;
                            restore = true;
                        }
                        stop => panic!("{what}: {stop:?}"),
                    }
                    if pick(8) == 0 {
                        saved = a.cpu.clone();
                    }
                    let rip = starts[pick(starts.len() as u32) as usize];
                    let index = [1, 2, 4, 5][pick(4) as usize];
                    let (selector, limit, attributes) = DATA[pick(4) as usize];
                    let edit = pick(40);
                    for cpu in [&mut a, &mut b] {
                        if restore {
                            cpu.cpu = saved.clone();
                            cpu.cpu.rip = rip;
                        }
                        match edit {
                            0 | 1 => cpu.cpu.legacy.cr0 ^= PG,
                            2 | 3 => {
                                cpu.cpu.legacy.segments[index] = cache(limit, attributes);
                                match index {
                                    1 => cpu.cpu.ds = selector,
                                    2 => cpu.cpu.es = selector,
                                    4 => cpu.cpu.fs = selector,
                                    _ => cpu.cpu.gs = selector,
                                }
                            }
                            4 => {
                                let enabled = !cpu.a20_enabled();
                                cpu.set_a20_enabled(enabled);
                            }
                            5 => cpu.inject_irq(0x30),
                            _ => {}
                        }
                    }
                }
            }
        }
        assert!(skipped > 100, "{skipped} retained selections");
        assert!(faults > 100, "{faults} limit faults");
    }
}
