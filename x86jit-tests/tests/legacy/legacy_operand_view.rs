//! Interpreter operands with and without the compiled TLB view. The fixture's
//! full CPU image, TLB, memory, A/D bytes, stops and retirement are compared at
//! every budget boundary; device replies are replayed identically.
use super::machine_j1_lockstep::{
    answer, families, machine, programs, same, same_memory, Setup, Subject, MODELS, SPANS,
};
use super::machine_j34_paged::{PAGED, PAGED_USER};
use x86jit_core::jit_abi::machine::{
    operand_view_hits_for_test, operand_view_lane_hits_for_test, without_operand_view_for_test,
    OperandViewLane,
};
use x86jit_core::{CpuModel, MachineJitMode, StepOptions, Vcpu, Vm};
use x86jit_cranelift::JitBackend;

fn compare(model: CpuModel, code: &[u8], setup: Setup, tweak: impl Fn(&Vm, &mut Vcpu)) {
    let (avm, mut a) = machine(
        JitBackend::new(),
        model,
        code,
        Subject::Mode(MachineJitMode::Off),
        setup,
        19,
    );
    let (bvm, mut b) = machine(
        JitBackend::new(),
        model,
        code,
        Subject::Mode(MachineJitMode::Off),
        setup,
        19,
    );
    a.enable_delivery_log(64).unwrap();
    b.enable_delivery_log(64).unwrap();
    tweak(&avm, &mut a);
    tweak(&bvm, &mut b);
    for call in 0..256 {
        let budget = [1, 2, 7, 31][call % 4];
        let ar = a.run_steps(&avm, budget, StepOptions::default()).unwrap();
        let br = without_operand_view_for_test(|| {
            b.run_steps(&bvm, budget, StepOptions::default()).unwrap()
        });
        let at = format!(
            "{model:?} paged={} user={} call={call}",
            setup.paged, setup.user
        );
        assert_eq!(format!("{ar:?}"), format!("{br:?}"), "{at}");
        same(&a, &b, &at);
        assert_eq!(
            format!("{:?}", a.delivery_log_mut().unwrap().take()),
            format!("{:?}", b.delivery_log_mut().unwrap().take()),
            "{at}"
        );
        same_memory(&avm, &bvm, &[(0, 0x9000), (0x30000, 0x70000)], &at);
        assert_eq!(avm.take_dirty_ranges(), bvm.take_dirty_ranges(), "{at}");
        let go = answer(&mut a, ar.stop());
        assert_eq!(go, answer(&mut b, br.stop()));
        if !go {
            same_memory(&avm, &bvm, &SPANS, &at);
            return;
        }
    }
    same_memory(&avm, &bvm, &SPANS, "bounded prefix");
}

fn matrix(model: CpuModel) {
    for setup in [
        Setup::default(),
        Setup {
            user: true,
            ..Setup::default()
        },
        PAGED,
        PAGED_USER,
    ] {
        let lanes: &[OperandViewLane] = if setup.paged {
            &[
                OperandViewLane::Lazy,
                OperandViewLane::Fast,
                OperandViewLane::Tlb,
            ]
        } else {
            &[OperandViewLane::Unpaged]
        };
        let before: Vec<_> = lanes
            .iter()
            .map(|&lane| operand_view_lane_hits_for_test(lane))
            .collect();
        for (_, code, extra) in programs(model) {
            compare(
                model,
                &code,
                Setup {
                    a20_off: extra.a20_off,
                    watch: extra.watch,
                    ..setup
                },
                |_, _| {},
            );
        }
        for (_, code) in families(model) {
            compare(model, &code, setup, |_, _| {});
        }
        for (&lane, before) in lanes.iter().zip(before) {
            assert!(
                operand_view_lane_hits_for_test(lane) > before,
                "{model:?} {lane:?} paged={} user={}: no view hit",
                setup.paged,
                setup.user
            );
        }
    }
}

#[test]
fn operands_equal_the_old_path_386() {
    matrix(CpuModel::I80386);
}
#[test]
fn operands_equal_the_old_path_486() {
    matrix(CpuModel::I80486Dx);
}

#[test]
fn segmented_and_checked_operands_use_the_view() {
    use super::machine_j5_segmented::{segmented, Env, ENV};
    use iced_x86::code_asm::*;
    for model in MODELS {
        for paged in [false, true] {
            for user in [false, true] {
                let mut a = CodeAssembler::new(32).unwrap();
                let mut again = a.create_label();
                a.mov(ebp, 5).unwrap();
                a.set_label(&mut again).unwrap();
                a.mov(eax, dword_ptr(0x100)).unwrap();
                a.inc(eax).unwrap();
                a.mov(dword_ptr(0x100), eax).unwrap();
                a.push(eax).unwrap();
                a.pop(ebx).unwrap();
                a.dec(ebp).unwrap();
                a.jnz(again).unwrap();
                a.hlt().unwrap();
                let code = a.assemble(0x100).unwrap();
                compare(
                    model,
                    &code,
                    Setup {
                        paged,
                        user,
                        ..Setup::default()
                    },
                    |vm, cpu| {
                        segmented(
                            vm,
                            cpu,
                            Env {
                                code32: true,
                                ..ENV
                            },
                        );
                    },
                );
            }
        }
        // Real-mode Direct and retained wide data caches (Checked).
        for checked in [false, true] {
            let code = b"\xbd\x05\x00\xa1\x00\x01\x40\xa3\x00\x01\x50\x5b\x4d\x75\xf3\xf4";
            let lane = if checked {
                OperandViewLane::Unpaged
            } else {
                OperandViewLane::Bus
            };
            let before = operand_view_lane_hits_for_test(lane);
            compare(model, code, Setup::default(), |_, cpu| {
                cpu.cpu.legacy.cr0 = 0;
                cpu.cpu.cs = 0x100;
                cpu.cpu.ds = 0x600;
                cpu.cpu.es = 0x600;
                cpu.cpu.ss = 0x700;
                cpu.cpu.fs = 0x600;
                cpu.cpu.gs = 0x600;
                cpu.cpu.rip = 0;
                cpu.cpu.legacy = x86jit_core::CpuState::legacy_real_entry([
                    cpu.cpu.cs, cpu.cpu.ds, cpu.cpu.es, cpu.cpu.ss, cpu.cpu.fs, cpu.cpu.gs,
                ])
                .legacy;
                if checked {
                    for segment in &mut cpu.cpu.legacy.segments[1..] {
                        segment.limit = u32::MAX;
                    }
                }
            });
            assert!(
                operand_view_lane_hits_for_test(lane) > before,
                "{model:?} {lane:?}"
            );
        }
    }
}

#[test]
fn two_vcpus_keep_views_private_across_remaps() {
    use super::machine_j1_lockstep::PAGE_TABLE;
    use std::sync::{Arc, Barrier};
    // SDM Vol 3A §5.10.4.1: each vCPU invalidates its own translation.
    let code = b"\x0f\x01\x3d\x00\x60\x00\x00\xa1\x00\x60\x00\x00\x8b\x1d\x00\x60\x00\x00\xeb\xec";
    fn run(code: &[u8], off: bool) -> Vec<Vec<(u64, u64, u64)>> {
        let (vm, first) = machine(
            JitBackend::new(),
            CpuModel::I80486Dx,
            code,
            Subject::Mode(MachineJitMode::Off),
            PAGED,
            1,
        );
        vm.write_bytes(0x60000, &0x11223344u32.to_le_bytes())
            .unwrap();
        vm.write_bytes(0x61000, &0x55667788u32.to_le_bytes())
            .unwrap();
        let mut second = vm.new_vcpu();
        second.cpu = first.cpu.clone();
        vm.write_bytes(
            0x2200,
            &[
                0xc7, 5, 1, 0x20, 6, 0, 1, 0, 0, 0, 0xc7, 5, 1, 0x20, 6, 0, 1, 0, 0, 0, 0xc7, 5, 1,
                0x20, 6, 0, 2, 0, 0, 0, 0xf4,
            ],
        )
        .unwrap();
        vm.write_bytes(0x62000, &[0xb8, 1, 0, 0, 0, 0xf4]).unwrap();
        let barrier = Arc::new(Barrier::new(3));
        std::thread::scope(|scope| {
            let handles: Vec<_> = [first, second]
                .into_iter()
                .enumerate()
                .map(|(index, mut cpu)| {
                    let barrier = &barrier;
                    let vm = &vm;
                    scope.spawn(move || {
                        let mut samples = Vec::new();
                        for phase in 0..24 {
                            barrier.wait();
                            let mut work = || {
                                let result = cpu.run_steps(vm, 4, StepOptions::default()).unwrap();
                                assert_eq!(result.steps(), 4);
                            };
                            if off {
                                without_operand_view_for_test(work);
                            } else {
                                work();
                            }
                            let expected = if phase % 2 == 0 {
                                0x11223344
                            } else {
                                0x55667788
                            };
                            assert_eq!(cpu.cpu.gpr[0], expected);
                            assert_eq!(cpu.cpu.gpr[3], expected);
                            samples.push((
                                cpu.cpu.gpr[0],
                                cpu.cpu.gpr[3],
                                cpu.retired_instructions(),
                            ));
                            barrier.wait();
                        }
                        let run = |cpu: &mut Vcpu, steps| {
                            let mut work =
                                || cpu.run_steps(vm, steps, StepOptions::default()).unwrap();
                            let result = if off {
                                without_operand_view_for_test(work)
                            } else {
                                work()
                            };
                            assert_eq!(result.steps(), steps);
                        };
                        if index == 0 {
                            cpu.cpu.rip = 0x2200;
                            let before = operand_view_hits_for_test();
                            run(&mut cpu, 2);
                            if !off {
                                assert!(
                                    operand_view_hits_for_test() > before,
                                    "writer did not warm its entry"
                                );
                            }
                        }
                        barrier.wait();
                        if index == 1 {
                            cpu.cpu.rip = 0x62000;
                            run(&mut cpu, 1);
                            assert_eq!(cpu.cpu.gpr[0], 1);
                        }
                        barrier.wait();
                        if index == 0 {
                            let before = operand_view_hits_for_test();
                            run(&mut cpu, 1);
                            assert_eq!(
                                operand_view_hits_for_test(),
                                before,
                                "a cross-vCPU code tag must reject the warmed store"
                            );
                        }
                        barrier.wait();
                        if index == 1 {
                            cpu.cpu.rip = 0x62000;
                            run(&mut cpu, 1);
                            assert_eq!(cpu.cpu.gpr[0], 2, "cross-vCPU code store was not observed");
                        }
                        barrier.wait();
                        samples.push((cpu.cpu.gpr[0], cpu.cpu.rip, cpu.retired_instructions()));
                        samples
                    })
                })
                .collect();
            for phase in 0..24 {
                let frame = if phase % 2 == 0 { 0x60000u32 } else { 0x61000 };
                vm.write_bytes(PAGE_TABLE + 6 * 4, &(frame | 7).to_le_bytes())
                    .unwrap();
                barrier.wait();
                barrier.wait();
            }
            for _ in 0..4 {
                barrier.wait();
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        })
    }
    assert_eq!(run(code, false), run(code, true));
}

#[test]
fn guest_flushes_between_operands_equal_the_old_path() {
    use super::machine_j1_lockstep::{asm, PAGE_TABLE};
    use iced_x86::code_asm::*;
    // SDM Vol 3A §§5.8, 5.10.4.1: cached A/D and translations survive
    // table stores until the explicit invalidation; CR0.WP changes rights.
    for model in MODELS {
        let code = asm(|a| {
            let mut again = a.create_label();
            a.mov(ebp, 4).unwrap();
            a.set_label(&mut again).unwrap();
            a.mov(eax, dword_ptr(0x6000)).unwrap();
            a.mov(dword_ptr(PAGE_TABLE as u32 + 24), 0x61007u32)
                .unwrap();
            a.mov(ebx, dword_ptr(0x6000)).unwrap();
            a.mov(ecx, cr3).unwrap();
            a.mov(cr3, ecx).unwrap();
            a.mov(edx, dword_ptr(0x6000)).unwrap();
            if model != CpuModel::I80386 {
                a.invlpg(dword_ptr(0x6000)).unwrap();
                a.mov(eax, cr0).unwrap();
                a.xor(eax, 1 << 16).unwrap();
                a.mov(cr0, eax).unwrap();
            }
            a.add(dword_ptr(0x6000), 1).unwrap();
            a.dec(ebp).unwrap();
            a.jnz(again).unwrap();
            a.hlt().unwrap();
        });
        compare(model, &code, PAGED, |_, _| {});
    }
}

#[test]
fn string_elements_use_the_view_in_both_directions() {
    use super::machine_j1_lockstep::asm;
    use iced_x86::code_asm::*;
    for model in MODELS {
        for setup in [Setup::default(), PAGED, PAGED_USER] {
            for size in [1, 2, 4] {
                for back in [false, true] {
                    let code = asm(|a| {
                        if back {
                            a.std().unwrap();
                        } else {
                            a.cld().unwrap();
                        }
                        a.mov(esi, 0x6ffdu32).unwrap();
                        a.mov(edi, 0x7ffdu32).unwrap();
                        a.mov(ecx, 12).unwrap();
                        match size {
                            1 => a.rep().movsb().unwrap(),
                            2 => a.rep().movsw().unwrap(),
                            _ => a.rep().movsd().unwrap(),
                        }
                        a.hlt().unwrap();
                    });
                    let before = operand_view_hits_for_test();
                    compare(model, &code, setup, |_, _| {});
                    assert!(
                        operand_view_hits_for_test() > before,
                        "string never hit the view"
                    );
                }
            }
        }
    }
}

#[test]
fn locked_operands_keep_the_existing_path() {
    use super::machine_j1_lockstep::asm;
    use iced_x86::code_asm::*;
    for model in MODELS {
        for setup in [Setup::default(), PAGED, PAGED_USER] {
            for address in [0x6000u32, 0x6001, 0x6fff] {
                let code = asm(|a| {
                    a.mov(eax, dword_ptr(0x6000)).unwrap();
                    a.add(dword_ptr(0x6000), 1).unwrap();
                    a.lock().inc(dword_ptr(address)).unwrap();
                    a.mov(eax, dword_ptr(0x6000)).unwrap();
                    a.hlt().unwrap();
                });
                let (vm, mut cpu) = machine(
                    JitBackend::new(),
                    model,
                    &code,
                    Subject::Mode(MachineJitMode::Off),
                    setup,
                    19,
                );
                assert_eq!(
                    cpu.run_steps(&vm, 2, StepOptions::default())
                        .unwrap()
                        .steps(),
                    2
                );
                let before = operand_view_hits_for_test();
                assert_eq!(
                    cpu.run_steps(&vm, 1, StepOptions::default())
                        .unwrap()
                        .steps(),
                    1
                );
                assert_eq!(
                    operand_view_hits_for_test(),
                    before,
                    "{model:?} {address:#x}"
                );
                assert_eq!(
                    cpu.run_steps(&vm, 1, StepOptions::default())
                        .unwrap()
                        .steps(),
                    1
                );
                assert!(
                    operand_view_hits_for_test() > before,
                    "ordinary load did not resume the view"
                );
            }
        }
    }
}

#[test]
fn register_only_single_steps_do_not_allocate_a_view() {
    use x86jit_core::jit_abi::machine::operand_view_allocations_for_test;
    use x86jit_core::{CpuState, Prot, Reg, RegionKind, VmConfig};
    for model in [CpuModel::I80286, CpuModel::I80386, CpuModel::I80486Dx] {
        let mut vm = Vm::new(VmConfig::flat(0x100000));
        vm.set_cpu_mode(x86jit_core::CpuMode::Real16);
        vm.set_cpu_model(model);
        vm.set_machine_jit_for_test(MachineJitMode::Off);
        vm.map(0, 0xa0000, Prot::RWX, RegionKind::Ram).unwrap();
        vm.write_bytes(0x1fff8, &[0x90, 0x90, 0x42, 0xe9, 0x02, 0x01])
            .unwrap();
        vm.write_bytes(0x10100, &[0xe9, 0xf5, 0xfe]).unwrap();
        let mut cpu = vm.new_vcpu();
        cpu.set_reg(Reg::Cs, 0x1000);
        cpu.set_reg(Reg::Rip, 0xfff8);
        cpu.set_reg(Reg::Ds, 0x1000);
        cpu.set_reg(Reg::Es, 0x1000);
        cpu.set_reg(Reg::Ss, 0);
        cpu.set_reg(Reg::Rsp, 0x7000);
        let c = &cpu.cpu;
        cpu.cpu.legacy = CpuState::legacy_real_entry([c.cs, c.ds, c.es, c.ss, c.fs, c.gs]).legacy;
        cpu.set_a20_enabled(true);
        let before = operand_view_allocations_for_test();
        for _ in 0..15 {
            assert_eq!(
                cpu.run_steps(&vm, 1, StepOptions::default())
                    .unwrap()
                    .steps(),
                1
            );
        }
        assert_eq!(operand_view_allocations_for_test(), before, "{model:?}");
    }
}

#[test]
fn real16_operands_and_interrupts_equal_the_old_path_286() {
    use x86jit_core::{CpuMode, CpuState, Prot, Reg, RegionKind, VmConfig};
    for a20 in [false, true] {
        for checked in [false, true] {
            let build = || {
                let mut vm = Vm::new(VmConfig::flat(0x100000));
                vm.set_cpu_mode(CpuMode::Real16);
                vm.set_cpu_model(CpuModel::I80286);
                vm.set_machine_jit_for_test(MachineJitMode::Off);
                vm.map(0, 0xa0000, Prot::RWX, RegionKind::Ram).unwrap();
                vm.write_bytes(
                    0x1000,
                    &[0xa1, 0, 0x60, 0x40, 0xa3, 0, 0x60, 0xcd, 0x40, 0xeb, 0xf5],
                )
                .unwrap();
                vm.write_bytes(0x100, &[0, 0x20, 0, 0]).unwrap();
                vm.write_bytes(0x2000, &[0xcf]).unwrap();
                let mut cpu = vm.new_vcpu();
                cpu.set_reg(Reg::Rip, 0x1000);
                cpu.set_reg(Reg::Rsp, 0x8000);
                cpu.cpu.legacy = CpuState::legacy_real_entry([0; 6]).legacy;
                if checked {
                    cpu.cpu.legacy.segments[1].limit = 0x7fff;
                }
                cpu.set_a20_enabled(a20);
                cpu.enable_delivery_log(64).unwrap();
                (vm, cpu)
            };
            let (avm, mut a) = build();
            let (bvm, mut b) = build();
            let before = operand_view_lane_hits_for_test(OperandViewLane::Unpaged);
            for call in 0..32 {
                let budget = [1, 2, 7, 31][call % 4];
                let ar = a.run_steps(&avm, budget, StepOptions::default()).unwrap();
                let br = without_operand_view_for_test(|| {
                    b.run_steps(&bvm, budget, StepOptions::default()).unwrap()
                });
                assert_eq!(format!("{ar:?}"), format!("{br:?}"));
                assert_eq!(ar.steps(), budget);
                same(&a, &b, "286 operands and interrupt return");
                same_memory(
                    &avm,
                    &bvm,
                    &[(0, 0x9000)],
                    "286 operands and interrupt return",
                );
                assert_eq!(
                    format!("{:?}", a.delivery_log_mut().unwrap().take()),
                    format!("{:?}", b.delivery_log_mut().unwrap().take())
                );
                assert_eq!(avm.take_dirty_ranges(), bvm.take_dirty_ranges());
            }
            assert!(
                operand_view_lane_hits_for_test(OperandViewLane::Unpaged) > before,
                "286 lane did not hit: A20={a20} checked={checked}"
            );
        }
    }
}

#[test]
fn device_refusals_do_not_survive_ram_replacement_on_two_vcpus() {
    use x86jit_core::{
        CpuState, DeviceContext, DeviceDirection, DeviceIo, DeviceRange, DeviceRequest,
        DeviceResult, Prot, Reg, RegionKind, VmConfig,
    };
    struct Device {
        calls: u64,
        address: u64,
        value: u64,
    }
    impl DeviceIo for Device {
        fn access(&mut self, request: &DeviceRequest, _: &mut DeviceContext<'_>) -> DeviceResult {
            assert_eq!(request.address, self.address);
            assert_eq!(request.size, 1);
            match request.direction {
                DeviceDirection::Read => assert_eq!(request.instruction_ip, 0x1002),
                DeviceDirection::Write => {
                    assert_eq!(request.instruction_ip, 0x1000);
                    assert_eq!(request.value, self.value);
                }
                direction => panic!("unexpected device direction: {direction:?}"),
            }
            self.calls += 1;
            DeviceResult::Handled(0x35)
        }
    }
    for jit in [MachineJitMode::Off, MachineJitMode::Forced] {
        let mut vm = Vm::with_backend(VmConfig::flat(0x20000), Box::new(JitBackend::new()));
        vm.set_cpu_model(CpuModel::I80386);
        vm.set_machine_jit_for_test(jit);
        vm.map(0x1000, 0x1000, Prot::RWX, RegionKind::Ram).unwrap();
        vm.map(0x6000, 0x1000, Prot::RW, RegionKind::Trap).unwrap();
        vm.register_device_range(DeviceRange::Mmio(0x6000..0x7000))
            .unwrap();
        // SDM Vol 2B §4.3 MOV; Vol 2A §3.2 JMP. Each vCPU owns distinct bytes.
        // MOV [SI],AL; MOV BL,[SI]; JMP start.
        vm.write_bytes(0x1000, &[0x88, 0x04, 0x8a, 0x1c, 0xeb, 0xfa])
            .unwrap();
        let mut cpus: Vec<_> = (0..2)
            .map(|id| {
                let mut cpu = vm.new_vcpu();
                cpu.cpu = CpuState::legacy_real_entry([0; 6]);
                cpu.set_reg(Reg::Rsi, 0x6000 + id * 8);
                cpu.set_reg(Reg::Rax, 0x41 + id);
                cpu
            })
            .collect();
        for phase in 0..5 {
            let ram = phase % 2 == 1;
            if phase != 0 {
                vm.unmap(0x6000, 0x1000).unwrap();
                vm.map(
                    0x6000,
                    0x1000,
                    Prot::RW,
                    if ram {
                        RegionKind::Ram
                    } else {
                        RegionKind::Trap
                    },
                )
                .unwrap();
            }
            cpus = std::thread::scope(|scope| {
                let handles: Vec<_> = cpus
                    .into_iter()
                    .enumerate()
                    .map(|(id, mut cpu)| {
                        let vm = &vm;
                        scope.spawn(move || {
                            cpu.cpu.rip = 0x1000;
                            let before = cpu.retired_instructions();
                            let mut device = Device {
                                calls: 0,
                                address: 0x6000 + id as u64 * 8,
                                value: 0x41 + id as u64,
                            };
                            let mut steps = 0;
                            for budget in [0, 1, 2, 7, 31, 1, 2, 7] {
                                let result = cpu
                                    .run_steps_with_devices(
                                        vm,
                                        budget,
                                        StepOptions::default(),
                                        Some(&mut device),
                                    )
                                    .unwrap()
                                    .into_run();
                                assert_eq!(result.steps(), budget);
                                steps += budget;
                                assert_eq!(cpu.retired_instructions() - before, steps);
                            }
                            assert_eq!(cpu.retired_instructions() - before, 51);
                            assert_eq!(
                                cpu.reg(Reg::Rbx),
                                if ram { 0x41 + id as u64 } else { 0x35 }
                            );
                            assert_eq!(device.calls, if ram { 0 } else { 34 });
                            cpu
                        })
                    })
                    .collect();
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });
        }
    }
}
