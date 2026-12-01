//! Budget-by-budget parity with each paged optimization disabled separately.
//! Fault ordering and restart state: SDM Vol 3A §§7.5–7.6, 80386 PRM
//! §9.8.14. Stack widths: SDM Vol 2A §3.3 LEAVE, Vol 2B §4.3 POPA/PUSHA.
use x86jit_core::{
    CpuModel, CpuState, ExceptionDelivery, Prot, RegionKind, StepOptions, Vcpu, Vm, VmConfig,
};

#[derive(Clone, Copy, Debug)]
struct Mode {
    bits: u8,
    cpl: u8,
    v86: bool,
    iopl: u8,
}

const MODES: [Mode; 6] = [
    Mode {
        bits: 16,
        cpl: 0,
        v86: false,
        iopl: 3,
    },
    Mode {
        bits: 16,
        cpl: 3,
        v86: false,
        iopl: 3,
    },
    Mode {
        bits: 32,
        cpl: 0,
        v86: false,
        iopl: 3,
    },
    Mode {
        bits: 32,
        cpl: 3,
        v86: false,
        iopl: 0,
    },
    Mode {
        bits: 16,
        cpl: 3,
        v86: true,
        iopl: 0,
    },
    Mode {
        bits: 16,
        cpl: 3,
        v86: true,
        iopl: 3,
    },
];

#[derive(Clone, Copy, Debug)]
enum Case {
    Stack,
    StackSmc,
    All { pop: bool, slot: u8 },
    Shadow,
    Leave,
    Popf(u32),
    String { compare: bool, smc: bool },
    Denied,
}

fn machine(model: CpuModel, mode: Mode, case: Case, missing: u32) -> (Vm, Vcpu) {
    let mut vm = Vm::new(VmConfig::flat(0x10000));
    vm.map(0, 0x10000, Prot::RWX, RegionKind::Ram).unwrap();
    vm.set_cpu_model(model);
    vm.set_exception_delivery(ExceptionDelivery::Outward);
    vm.write_bytes(0x1000, &0x2007u32.to_le_bytes()).unwrap();
    for page in 0..16u32 {
        let pte = (page * 4096) | if page == missing { 6 } else { 7 };
        vm.write_bytes(0x2000 + u64::from(page * 4), &pte.to_le_bytes())
            .unwrap();
    }
    let mut code = match case {
        Case::Stack | Case::StackSmc => vec![0x90, 0x9c, 0x60, 0x61, 0x9d, 0x90],
        Case::All { pop, .. } => vec![0x90, if pop { 0x61 } else { 0x60 }],
        Case::Shadow => vec![0xfb, 0x9c, 0x9d, 0x90],
        Case::Leave => vec![0x90, 0xc9, 0x90],
        Case::Popf(_) => {
            let mut code = vec![0x9d, 0xa1, 1, 0x80];
            if mode.bits == 32 {
                code.extend([0, 0]);
            }
            code
        }
        Case::String { compare, .. } => vec![0xf3, if compare { 0xa7 } else { 0xa5 }],
        Case::Denied => vec![0x0f, 0x06, 0x90],
    };
    code.extend([0x0f, 0x0b]);
    vm.write_bytes(0x4000, &code).unwrap();
    vm.write_bytes(0x8ff0, &[0x90; 32]).unwrap();
    vm.write_bytes(0xaff0, &[0x90; 32]).unwrap();
    let mut cpu = vm.new_vcpu();
    cpu.cpu = CpuState::legacy_real_entry([0; 6]);
    let state = &mut cpu.cpu;
    state.rip = 0x4000;
    state.legacy.cr0 = 0x8004_0001;
    state.legacy.cr3 = 0x1000;
    state.legacy.cr2 = 0xdead_beef;
    state.legacy.cpl = mode.cpl;
    state.rflags_system = u64::from(mode.iopl) << 12 | if mode.v86 { 1 << 17 } else { 0 };
    let dpl = if mode.v86 {
        0
    } else {
        u16::from(mode.cpl) << 5
    };
    for (index, cache) in state.legacy.segments.iter_mut().enumerate() {
        cache.base = 0;
        cache.limit = if mode.bits == 16 { 0xffff } else { u32::MAX };
        cache.attributes =
            (if index == 0 { 0x9b } else { 0x93 }) | dpl | if mode.bits == 32 { 0x4000 } else { 0 };
        cache.unusable = 0;
    }
    if missing == 16 && !mode.v86 {
        state.legacy.segments[3].limit = 0x8fff;
    }
    if missing == 17 && !mode.v86 {
        state.legacy.segments[1].limit = 0x8fff;
        state.legacy.segments[2].limit = 0x8fff;
    }
    if missing == 18 {
        state.rflags_system |= 1 << 18;
    }
    state.gpr[1] = 4;
    state.gpr[4] = 0x9008;
    if matches!(case, Case::StackSmc) {
        state.gpr[4] = 0x4008;
    }
    state.gpr[5] = 0x8ffe;
    state.gpr[6] = 0x8ffe;
    state.gpr[7] = 0xaffe;
    if let Case::All { pop, slot } = case {
        let delta = u64::from(slot) * u64::from(mode.bits / 8);
        state.gpr[4] = if pop { 0x9000 - delta } else { 0x9000 + delta };
    }
    if let Case::Popf(image) = case {
        state.gpr[4] = 0x8ffe;
        vm.write_bytes(0x8ffe, &image.to_le_bytes()).unwrap();
        if image & 0x200 != 0 {
            cpu.inject_irq(0x40);
        }
    }
    if matches!(case, Case::Shadow) {
        cpu.inject_irq(0x40);
    }
    if let Case::String { smc: true, .. } = case {
        cpu.cpu.gpr[7] = 0x4000;
    }
    (vm, cpu)
}

#[derive(Debug, PartialEq, Eq)]
struct Snapshot {
    result: String,
    state: String,
    retired: u64,
    memory: Vec<u8>,
}

fn snapshot(vm: &Vm, cpu: &Vcpu, result: String) -> Snapshot {
    let mut state = cpu.cpu.clone();
    state.mmio_parts[usize::from(state.mmio_parts_len)..].fill((0, 0));
    let mut memory = vec![0; 0x10000];
    vm.read_bytes(0, &mut memory).unwrap();
    Snapshot {
        result,
        state: format!("{state:?}"),
        retired: cpu.retired_instructions(),
        memory,
    }
}

fn parity(mask: u8) {
    for model in [CpuModel::I80386, CpuModel::I80486Dx] {
        for mode in MODES {
            for case in [
                Case::Stack,
                Case::StackSmc,
                Case::Leave,
                Case::Popf(0x3202),
                Case::Popf(0x3102),
                Case::Popf(0x43002),
                Case::Denied,
                Case::Shadow,
                Case::String {
                    compare: false,
                    smc: false,
                },
                Case::String {
                    compare: true,
                    smc: false,
                },
                Case::String {
                    compare: false,
                    smc: true,
                },
            ] {
                for missing in [u32::MAX, 8, 9, 10, 11, 16, 17, 18] {
                    for budget in 1..=8 {
                        let run = || {
                            let (vm, mut cpu) = machine(model, mode, case, missing);
                            let result = cpu.run_steps(
                                &vm,
                                budget,
                                StepOptions::default().with_stop_when_irq_ready(true),
                            );
                            let result = result.unwrap();
                            if missing == u32::MAX && matches!(case, Case::Stack | Case::Leave) {
                                let completed = if matches!(case, Case::Leave) {
                                    3
                                } else if mode.v86 && mode.iopl == 0 {
                                    1
                                } else {
                                    6
                                };
                                assert_eq!(
                                    result.steps(),
                                    budget.min(completed),
                                    "{model:?}, {mode:?}, {case:?}: live execution"
                                );
                            }
                            snapshot(&vm, &cpu, format!("{result:?}"))
                        };
                        let fast = run();
                        let reference =
                            x86jit_core::interp::without_paged_optimizations_for_test(mask, run);
                        assert_eq!(fast, reference,
                            "mask {mask}, {model:?}, {mode:?}, {case:?}, missing {missing}, budget {budget}");
                    }
                }
            }
        }
    }
}

#[test]
fn metadata_matches_scans_at_every_budget() {
    parity(1);
}
#[test]
fn stack_walk_matches_singletons_at_every_budget() {
    parity(2);
}
#[test]
fn single_pass_faults_match_replay_at_every_budget() {
    parity(4);
}
#[test]
fn rollback_groups_match_full_images_at_every_budget() {
    parity(8);
}
#[test]
fn string_runs_match_elements_at_every_budget() {
    parity(32);
}

#[test]
fn far_gate_and_outward_return_match_transactions_at_every_budget() {
    use x86jit_tests::paged_churn;
    for model in [CpuModel::I80386, CpuModel::I80486Dx] {
        for budget in 1..=32 {
            let run = || {
                let (vm, mut cpu) = paged_churn::setup_far_gate(model, 1);
                let mut trace = Vec::new();
                for _ in 0..128 {
                    let result = cpu.run_steps(&vm, budget, StepOptions::default()).unwrap();
                    let mut state = cpu.cpu.clone();
                    state.mmio_parts[usize::from(state.mmio_parts_len)..].fill((0, 0));
                    trace.push((
                        format!("{result:?}"),
                        format!("{state:?}"),
                        cpu.retired_instructions(),
                    ));
                    match result.stop() {
                        x86jit_core::StepStop::Exit(x86jit_core::Exit::BudgetExhausted) => {}
                        x86jit_core::StepStop::Exit(x86jit_core::Exit::Hlt) => break,
                        other => panic!("{other:?}"),
                    }
                }
                let mut memory = vec![0; 0xb0000];
                vm.read_bytes(0, &mut memory).unwrap();
                (trace, memory)
            };
            let hits = x86jit_core::interp::paging_fast_lane_hits_for_test;
            let before = hits();
            let fast = run();
            let fast_hits = hits() - before;
            let before = hits();
            let reference = x86jit_core::interp::without_paged_optimizations_for_test(16, run);
            let reference_hits = hits() - before;
            assert!(fast_hits > reference_hits, "the new far lane ran");
            assert_eq!(fast, reference, "{model:?}, budget {budget}");
        }
    }
}

#[test]
fn every_pusha_and_popa_slot_matches_the_transaction() {
    for model in [CpuModel::I80386, CpuModel::I80486Dx] {
        for mode in MODES {
            for pop in [false, true] {
                for slot in 0..8 {
                    for missing in [8, 9] {
                        for budget in 1..=3 {
                            let run = || {
                                let (vm, mut cpu) =
                                    machine(model, mode, Case::All { pop, slot }, missing);
                                let result =
                                    cpu.run_steps(&vm, budget, StepOptions::default()).unwrap();
                                snapshot(&vm, &cpu, format!("{result:?}"))
                            };
                            let fast = run();
                            for mask in [2, 4, 8] {
                                assert_eq!(fast, x86jit_core::interp::without_paged_optimizations_for_test(mask, run),
                                    "{model:?}, {mode:?}, pop {pop}, slot {slot}, missing {missing}, budget {budget}, mask {mask}");
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn two_vcpus_keep_independent_string_progress_and_hooks() {
    let mode = MODES[1];
    let (vm, mut first) = machine(
        CpuModel::I80486Dx,
        mode,
        Case::String {
            compare: false,
            smc: false,
        },
        u32::MAX,
    );
    let mut second = vm.new_vcpu();
    second.cpu = first.cpu.clone();
    second.cpu.gpr[7] = 0xcffe;
    std::thread::scope(|scope| {
        let vm = &vm;
        let a = scope.spawn(move || {
            let run = first.run_steps(vm, 4, StepOptions::default()).unwrap();
            assert_eq!(run.steps(), 4);
            assert_eq!(first.cpu.gpr[1], 0);
            assert_eq!(first.retired_instructions(), 1);
        });
        let b = scope.spawn(move || {
            x86jit_core::interp::without_paged_optimizations_for_test(63, || {
                let run = second.run_steps(vm, 4, StepOptions::default()).unwrap();
                assert_eq!(run.steps(), 4);
                assert_eq!(second.cpu.gpr[1], 0);
                assert_eq!(second.retired_instructions(), 1);
            });
        });
        a.join().unwrap();
        b.join().unwrap();
    });
    let mut first = [0; 8];
    let mut second = [0; 8];
    vm.read_bytes(0xaffe, &mut first).unwrap();
    vm.read_bytes(0xcffe, &mut second).unwrap();
    assert_eq!(first, [0x90; 8]);
    assert_eq!(second, first);
}

#[test]
fn far_access_faults_match_transactions_at_every_budget() {
    use x86jit_tests::paged_churn;
    for model in [CpuModel::I80386, CpuModel::I80486Dx] {
        for returning in [false, true] {
            for fault in 0..10 {
                for budget in 1..=8 {
                    let run = || {
                        let (vm, mut cpu) = paged_churn::setup_far_gate(model, 1);
                        // Warm the same path first, stopping just before the
                        // memory-pointer call or the outward return.
                        let mut reached = false;
                        for _ in 0..512 {
                            reached = if returning {
                                cpu.cpu.rip == 0x14001 && cpu.cpu.legacy.cpl == 0
                            } else {
                                cpu.cpu.rip == 5
                                    && cpu.cpu.legacy.cpl == 3
                                    && cpu.cpu.legacy.segments[0].base == 0x60000
                            };
                            if reached {
                                break;
                            }
                            cpu.run_steps(&vm, 1, StepOptions::default()).unwrap();
                        }
                        assert!(reached, "the far boundary ran");
                        // The pointer crosses a page. SDM Vol 2A §3.3 CALL:
                        // the offset precedes the selector in memory.
                        vm.write_bytes(0x70040, &[0; 4]).unwrap();
                        vm.write_bytes(0x70ffe, &[0, 0, 0x93, 0]).unwrap();
                        vm.write_bytes(0x60007, &[0xfe, 0x0f]).unwrap();
                        if fault < 7 {
                            let page = [0, 5, 8, 0x70, 0x71, 0xaf, 0x14][fault];
                            vm.write_bytes(
                                0x2000 + page * 4,
                                &((page as u32 * 4096) | 6).to_le_bytes(),
                            )
                            .unwrap();
                        } else if fault == 7 {
                            cpu.cpu.legacy.gdtr.limit = 0x8f;
                        } else if fault == 8 {
                            cpu.cpu.legacy.segments[3].limit = 0;
                        } else {
                            cpu.cpu.legacy.cr0 |= 1 << 18;
                            cpu.cpu.rflags_system |= 1 << 18;
                        }
                        let mut image = vec![0; 0xb0000];
                        vm.read_bytes(0, &mut image).unwrap();
                        let mut vm = Vm::new(VmConfig::flat(0xb0000));
                        vm.map(0, 0xb0000, Prot::RWX, RegionKind::Ram).unwrap();
                        vm.set_cpu_model(model);
                        vm.set_exception_delivery(ExceptionDelivery::Outward);
                        vm.write_bytes(0, &image).unwrap();
                        let mut fresh = vm.new_vcpu();
                        fresh.cpu = cpu.cpu.clone();
                        let result = fresh
                            .run_steps(&vm, budget, StepOptions::default())
                            .unwrap();
                        let mut memory = vec![0; 0xb0000];
                        vm.read_bytes(0, &mut memory).unwrap();
                        let mut state = fresh.cpu.clone();
                        state.mmio_parts[usize::from(state.mmio_parts_len)..].fill((0, 0));
                        (
                            format!("{result:?}"),
                            format!("{state:?}"),
                            fresh.retired_instructions(),
                            memory,
                        )
                    };
                    let fast = run();
                    let reference =
                        x86jit_core::interp::without_paged_optimizations_for_test(16, run);
                    assert_eq!(
                        fast, reference,
                        "{model:?}, returning {returning}, fault {fault}, budget {budget}"
                    );
                }
            }
        }
    }
}

#[test]
fn paged_strings_keep_irq_and_stack_shadows_at_every_budget() {
    for model in [CpuModel::I80386, CpuModel::I80486Dx] {
        for mode in MODES {
            for stack_shadow in [false, true] {
                for budget in 1..=8 {
                    let run = || {
                        let (vm, mut cpu) = machine(
                            model,
                            mode,
                            Case::String {
                                compare: false,
                                smc: false,
                            },
                            u32::MAX,
                        );
                        vm.write_bytes(
                            0x4000,
                            &[
                                if stack_shadow { 0x17 } else { 0xfb },
                                0xf3,
                                0xa5,
                                0x0f,
                                0x0b,
                            ],
                        )
                        .unwrap();
                        if stack_shadow {
                            // SDM Vol 3A §7.8.3: POP SS inhibits interrupts
                            // through the next instruction boundary.
                            let selector = 0x10u32 | u32::from(mode.cpl);
                            vm.write_bytes(0x9008, &selector.to_le_bytes()).unwrap();
                            let descriptor = 0x0000_9300_0000_ffffu64
                                | (u64::from(mode.cpl) << 45)
                                | if mode.bits == 32 {
                                    0x00cf_0000_0000_0000
                                } else {
                                    0
                                };
                            vm.write_bytes(0x510, &descriptor.to_le_bytes()).unwrap();
                            cpu.cpu.legacy.gdtr.base = 0x500;
                            cpu.cpu.legacy.gdtr.limit = 0x17;
                            cpu.cpu.flags.if_ = true;
                            let prefix = cpu.run_steps(&vm, 1, StepOptions::default()).unwrap();
                            assert_eq!(prefix.steps(), 1, "POP SS ran: {model:?}, {mode:?}");
                            assert_eq!(cpu.cpu.rip, 0x4001);
                        }
                        cpu.inject_irq(0x40);
                        let result = cpu
                            .run_steps(
                                &vm,
                                budget,
                                StepOptions::default().with_stop_when_irq_ready(true),
                            )
                            .unwrap();
                        snapshot(&vm, &cpu, format!("{result:?}"))
                    };
                    let fast = run();
                    let reference =
                        x86jit_core::interp::without_paged_optimizations_for_test(32, run);
                    assert_eq!(
                        fast, reference,
                        "{model:?}, {mode:?}, stack shadow {stack_shadow}, budget {budget}"
                    );
                }
            }
        }
    }
}

fn separate_fixture_pages(vm: &mut Vm) {
    let mut image = vec![0; 0x10000];
    vm.read_bytes(0, &mut image).unwrap();
    vm.unmap(0, 0x10000).unwrap();
    for (page, bytes) in image.chunks(0x1000).enumerate() {
        let address = (page * 0x1000) as u64;
        vm.map(address, 0x1000, Prot::RWX, RegionKind::Ram).unwrap();
        vm.write_bytes(address, bytes).unwrap();
    }
}

#[test]
fn event_delivery_reselects_a_restored_run_entry_namespace() {
    use x86jit_core::legacy::{SegmentCache, SystemSegment};
    // SDM Vol 3A §§6.3, 7.12.1: delivery selects the handler's code and stack.
    // Replacing public CPU inputs at the next entry must select their namespace.
    for irq in [false, true] {
        let run = || {
            let mut vm = Vm::new(VmConfig::flat(0x10000));
            vm.map(0, 0x10000, Prot::RWX, RegionKind::Ram).unwrap();
            vm.set_cpu_model(CpuModel::I80486Dx);
            vm.set_exception_delivery(ExceptionDelivery::InGuest);
            vm.write_bytes(0x1000, &0x2007u32.to_le_bytes()).unwrap();
            for page in 0..16u32 {
                vm.write_bytes(
                    0x2000 + u64::from(page * 4),
                    &((page * 4096) | 7).to_le_bytes(),
                )
                .unwrap();
            }
            for (index, descriptor) in [
                (1, 0x0000_9b00_0000_ffffu64),
                (2, 0x0000_9300_0000_ffff),
                (3, 0x0000_fb00_0000_ffff),
                (4, 0x0000_f300_0100_ffff),
                (5, 0x0000_8b00_5000_0067),
            ] {
                vm.write_bytes(0x500 + index * 8, &descriptor.to_le_bytes())
                    .unwrap();
            }
            let vector = if irq { 0x40 } else { 6 };
            vm.write_bytes(0x800 + vector * 8, &0x0000_8e00_0008_4010u64.to_le_bytes())
                .unwrap();
            vm.write_bytes(0x5004, &0xb000u32.to_le_bytes()).unwrap();
            vm.write_bytes(0x5008, &0x10u32.to_le_bytes()).unwrap();
            vm.write_bytes(0x4000, &[0x90, 0x0f, 0x0b]).unwrap();
            vm.write_bytes(
                0x4010,
                &[0x66, 0x68, 0x44, 0x33, 0x22, 0x11, 0x90, 0x90, 0xf4],
            )
            .unwrap();
            vm.write_bytes(0x9004, &[0xaa; 4]).unwrap();
            let mut cpu = vm.new_vcpu();
            cpu.cpu = CpuState::legacy_real_entry([0; 6]);
            cpu.cpu.rip = 0x4000;
            cpu.cpu.legacy.cr0 = 0x8000_0001;
            cpu.cpu.legacy.cr3 = 0x1000;
            cpu.cpu.legacy.cpl = 3;
            cpu.cpu.cs = 0x1b;
            cpu.cpu.ss = 0x23;
            cpu.cpu.ds = 0x23;
            cpu.cpu.es = 0x23;
            for (index, cache) in cpu.cpu.legacy.segments.iter_mut().enumerate() {
                *cache = SegmentCache {
                    base: if index == 0 { 0 } else { 0x100 },
                    limit: 0xffff,
                    attributes: if index == 0 { 0xfb } else { 0xf3 },
                    ..Default::default()
                };
            }
            cpu.cpu.legacy.gdtr.base = 0x500;
            cpu.cpu.legacy.gdtr.limit = 0x2f;
            cpu.cpu.legacy.idtr.base = 0x800;
            cpu.cpu.legacy.idtr.limit = 0x7ff;
            cpu.cpu.legacy.tr = SystemSegment {
                selector: 0x28,
                cache: SegmentCache {
                    base: 0x5000,
                    limit: 0x67,
                    attributes: 0x8b,
                    ..Default::default()
                },
                ..Default::default()
            };
            cpu.cpu.gpr[4] = 0x9008;
            cpu.cpu.flags.if_ = irq;
            let warm = cpu.run_steps(&vm, 1, StepOptions::default()).unwrap();
            assert_eq!(warm.steps(), 1);
            let saved = cpu.cpu.clone();
            if irq {
                cpu.inject_irq(0x40);
            }
            let handler = cpu.run_steps(&vm, 16, StepOptions::default()).unwrap();
            assert!(
                matches!(
                    handler.stop(),
                    x86jit_core::StepStop::Exit(x86jit_core::Exit::Hlt)
                ),
                "{handler:?}"
            );
            assert_eq!(
                (cpu.cpu.legacy.cpl, cpu.cpu.legacy.segments[3].base),
                (0, 0)
            );
            cpu.cpu = saved;
            cpu.cpu.rip = 0x4010;
            let restored = cpu.run_steps(&vm, 1, StepOptions::default()).unwrap();
            assert_eq!(restored.steps(), 1);
            let mut bytes = [0; 4];
            vm.read_bytes(0x9104, &mut bytes).unwrap();
            assert_eq!(bytes, 0x1122_3344u32.to_le_bytes());
            vm.read_bytes(0x9004, &mut bytes).unwrap();
            assert_eq!(bytes, [0xaa; 4]);
            snapshot(&vm, &cpu, format!("{handler:?}; {restored:?}"))
        };
        let fast = run();
        let reference = x86jit_core::interp::without_paged_optimizations_for_test(4, run);
        assert_eq!(fast, reference, "irq {irq}");
    }
}

#[test]
fn rep_device_elements_close_their_retry_before_the_next_element() {
    use x86jit_core::{Exit, StepStop};
    // SDM Vol 2B §4.3 REP: each completed element advances the string cursor.
    // Retry evidence describes only the current element (spec.md §5.2).
    for model in [CpuModel::I80386, CpuModel::I80486Dx] {
        for (opcode, destination) in [(0xa5, false), (0xa5, true), (0xad, false), (0xab, true)] {
            for page_fault in [false, true] {
                for budget in [1, 2, 1000] {
                    let run = || {
                        let (mut vm, mut cpu) = machine(
                            model,
                            MODES[2],
                            Case::String {
                                compare: false,
                                smc: false,
                            },
                            if page_fault { 9 } else { u32::MAX },
                        );
                        separate_fixture_pages(&mut vm);
                        vm.write_bytes(0x4000, &[0xf3, opcode]).unwrap();
                        vm.unmap(0x8000, 0x1000).unwrap();
                        vm.map(0x8000, 0x1000, Prot::RWX, RegionKind::Trap).unwrap();
                        let values: Vec<u8> = (0..200u32)
                            .flat_map(|i| (0x1234_0000 + i).to_le_bytes())
                            .collect();
                        vm.write_bytes(0xace0, &values).unwrap();
                        cpu.cpu.gpr[0] = 0x5566_7788;
                        cpu.cpu.gpr[1] = 201;
                        cpu.cpu.gpr[6] = if destination { 0xace0 } else { 0x8ce0 };
                        cpu.cpu.gpr[7] = if destination { 0x8ce0 } else { 0xace0 };
                        if !page_fault {
                            cpu.cpu.legacy.segments[if destination { 2 } else { 1 }].limit = 0x8fff;
                        }
                        let mut transfers = 0;
                        let mut steps = 0;
                        let mut trace = Vec::new();
                        for _ in 0..500 {
                            let result =
                                cpu.run_steps(&vm, budget, StepOptions::default()).unwrap();
                            steps += result.steps();
                            trace.push((
                                format!("{result:?}"),
                                format!("{:?}", cpu.cpu),
                                cpu.retired_instructions(),
                            ));
                            match result.stop() {
                                StepStop::Exit(Exit::MmioRead { addr, size, .. }) => {
                                    assert!(!destination);
                                    assert_eq!((*addr, *size), (0x8ce0 + transfers * 4, 4));
                                    assert_eq!(cpu.cpu.mmio_parts_len, 0);
                                    cpu.complete_mmio_read(0x1234_0000 + transfers);
                                    transfers += 1;
                                }
                                StepStop::Exit(Exit::MmioWrite {
                                    addr, size, value, ..
                                }) => {
                                    assert!(destination);
                                    assert_eq!((*addr, *size), (0x8ce0 + transfers * 4, 4));
                                    assert_eq!(
                                        *value,
                                        if opcode == 0xab {
                                            0x5566_7788
                                        } else {
                                            0x1234_0000 + transfers
                                        }
                                    );
                                    assert_eq!(cpu.cpu.mmio_parts_len, 0);
                                    cpu.complete_mmio_write();
                                    transfers += 1;
                                }
                                StepStop::Exit(exit @ Exit::Exception { vector, .. }) => {
                                    assert_eq!(*vector, if page_fault { 14 } else { 13 });
                                    assert_eq!(transfers, 200);
                                    assert_eq!(steps, 200);
                                    assert_eq!(cpu.cpu.gpr[1], 1);
                                    assert_eq!(cpu.cpu.rip, 0x4000);
                                    assert_eq!(cpu.retired_instructions(), 0);
                                    assert!(exit
                                        .fault_metadata()
                                        .unwrap()
                                        .progress()
                                        .acknowledged_transfers()
                                        .is_empty());
                                    if page_fault {
                                        assert_eq!(cpu.cpu.legacy.cr2, 0x9000);
                                    }
                                    let mut ram = Vec::new();
                                    for page in [0, 1, 2, 10, 11] {
                                        let mut bytes = vec![0; 0x1000];
                                        vm.read_bytes(page * 4096, &mut bytes).unwrap();
                                        ram.extend(bytes);
                                    }
                                    return (trace, ram);
                                }
                                StepStop::Exit(Exit::BudgetExhausted) => {}
                                other => panic!("{other:?}"),
                            }
                        }
                        panic!("device string did not reach its fault");
                    };
                    let fast = run();
                    let reference =
                        x86jit_core::interp::without_paged_optimizations_for_test(32, run);
                    assert_eq!(fast, reference, "{model:?}, opcode {opcode:x}, destination {destination}, page fault {page_fault}, budget {budget}");
                }
            }
        }
    }
}

#[test]
fn leave_unmapped_operand_evidence_matches_the_helper() {
    use x86jit_core::{Exit, Knowledge, StepStop};
    for model in [CpuModel::I80386, CpuModel::I80486Dx] {
        for mode in MODES {
            for unmapped in [8, 9] {
                let run = || {
                    let (mut vm, mut cpu) = machine(model, mode, Case::Leave, u32::MAX);
                    separate_fixture_pages(&mut vm);
                    vm.unmap(unmapped * 4096, 0x1000).unwrap();
                    let result = cpu.run_steps(&vm, 2, StepOptions::default()).unwrap();
                    if mode.bits == 16 && unmapped == 9 {
                        assert_eq!(result.steps(), 2);
                    } else {
                        let StepStop::Exit(exit @ Exit::UnmappedMemory { .. }) = result.stop()
                        else {
                            panic!("{result:?}");
                        };
                        let metadata = exit.fault_metadata().unwrap();
                        assert_eq!(metadata.operand_base(), Knowledge::Unknown);
                        assert_eq!(metadata.operand_size(), Knowledge::Unknown);
                        assert_eq!(result.steps(), 1);
                        assert_eq!(cpu.cpu.rip, 0x4001);
                        assert_eq!(cpu.cpu.gpr[4], 0x9008);
                        assert_eq!(cpu.cpu.gpr[5], 0x8ffe);
                    }
                    let mut state = cpu.cpu.clone();
                    state.mmio_parts[usize::from(state.mmio_parts_len)..].fill((0, 0));
                    (
                        format!("{result:?}"),
                        format!("{state:?}"),
                        cpu.retired_instructions(),
                    )
                };
                assert_eq!(
                    run(),
                    x86jit_core::interp::without_paged_optimizations_for_test(2, run)
                );
            }
        }
    }
}
