//! Compiled far CALL/RETF: SDM Vol 3A §§6.3, 6.8; Vol 2A §3.3 CALL;
//! Vol 2B §4.3 RET. Compare complete state, RAM, translations and stops
//! against the interpreter at each budget boundary.
#[path = "../support/descriptor_fixture.rs"]
#[allow(dead_code)]
mod fixture;
use super::machine_j1_lockstep::{Subject, MODELS};
use super::machine_j5_segmented::{run, setups, Env, CS2, ENV, GDT};
use x86jit_core::{MachineJitMode, Vcpu, Vm};

fn program(code32: bool, selector: u16, indirect: bool, extra: bool) -> Vec<u8> {
    let mut code = vec![0xb9];
    if code32 {
        code.extend(24u32.to_le_bytes());
    } else {
        code.extend(24u16.to_le_bytes());
    }
    let top = code.len();
    code.extend([0x8c, 0xda, 0x8e, 0xda, 0x8e, 0xc2]);
    if extra {
        code.extend([0x50, 0x50]);
    }
    if indirect {
        code.extend([0xff, if code32 { 0x1d } else { 0x1e }]);
        if code32 {
            code.extend(0x10u32.to_le_bytes());
        } else {
            code.extend(0x10u16.to_le_bytes());
        }
    } else {
        code.push(0x9a);
        if code32 {
            code.extend(0x100u32.to_le_bytes());
        } else {
            code.extend(0x100u16.to_le_bytes());
        }
        code.extend(selector.to_le_bytes());
    }
    code.extend([0x49, 0x75]);
    code.push((top as isize - code.len() as isize - 1) as u8);
    code.push(0xf4);
    code
}

fn target(vm: &Vm, cpu: &mut Vcpu, env: Env, ldt: bool, extra: bool, attr: u16, limit: u32) {
    let table = if ldt { 0xd000 } else { GDT };
    if ldt {
        cpu.cpu.legacy.ldtr.selector = 0x50;
        cpu.cpu.legacy.ldtr.cache = x86jit_core::legacy::SegmentCache {
            base: table as u32,
            limit: 0xff,
            attributes: 0x82,
            ..Default::default()
        };
    }
    fixture::descriptor(
        vm,
        table + u64::from(CS2),
        0xc000,
        limit,
        attr | if env.code32 { 0x4000 } else { 0 } | (u16::from(cpu.cpu.legacy.cpl) << 5),
    );
    let mut callee = vec![0x40];
    if extra {
        callee.push(0xca);
        callee.extend((if env.code32 { 8u16 } else { 4u16 }).to_le_bytes());
    } else {
        callee.push(0xcb);
    }
    vm.write_bytes(0xc100, &callee).unwrap();
    let mut pointer = if env.code32 {
        0x100u32.to_le_bytes().to_vec()
    } else {
        0x100u16.to_le_bytes().to_vec()
    };
    pointer.extend((CS2 | if ldt { 4 } else { 0 } | u16::from(cpu.cpu.legacy.cpl)).to_le_bytes());
    vm.write_bytes(0x5f10, &pointer).unwrap();
}

#[test]
fn far_pairs_match_at_every_budget() {
    for model in MODELS {
        for paged in [false, true] {
            for (_, setup) in setups(paged) {
                for code32 in [false, true] {
                    for stack32 in [false, true] {
                        for (indirect, ldt, extra) in [
                            (false, false, false),
                            (false, true, true),
                            (true, true, false),
                        ] {
                            let env = Env {
                                code32,
                                stack32,
                                ..ENV
                            };
                            let selector =
                                CS2 | if ldt { 4 } else { 0 } | if setup.user { 3 } else { 0 };
                            let code = program(code32, selector, indirect, extra);
                            for subject in [
                                Subject::Mode(MachineJitMode::Forced),
                                Subject::Mode(MachineJitMode::Delayed(1)),
                                Subject::Background(1),
                            ] {
                                for budget in 1..=12 {
                                    let (c, _) = run(model, &code, env, setup, subject,
                                        &mut |_| budget,
                                        &|vm, cpu| target(vm, cpu, env, ldt, extra, 0x9a, 0xffff),
                                        &format!("far {model:?} pg={paged} cpl3={} {env:?} indirect={indirect} ldt={ldt} extra={extra} {subject:?} budget={budget}", setup.user));
                                    if subject == Subject::Mode(MachineJitMode::Forced)
                                        && budget == 12
                                    {
                                        assert!(
                                            c.compiled_far_calls > 0 && c.compiled_far_returns > 0,
                                            "{c:?}"
                                        );
                                        assert!(c.far_chains > 0, "{c:?}");
                                    }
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
fn descriptor_refusals_match_the_interpreter() {
    for subject in [
        Subject::Mode(MachineJitMode::Forced),
        Subject::Mode(MachineJitMode::Delayed(1)),
        Subject::Background(1),
    ] {
        for paged in [false, true] {
            for (_, setup) in setups(paged) {
                for (attr, limit) in [
                    (0x93, 0xffff),
                    (0x1b, 0xffff),
                    (0x9f, 0xffff),
                    (0x84, 0xffff),
                    (0x89, 0xffff),
                    (0x9b, 0),
                ] {
                    let code = program(false, CS2 | if setup.user { 3 } else { 0 }, false, false);
                    for budget in 1..=12 {
                        let (c, _) = run(
                            x86jit_core::CpuModel::I80386,
                            &code,
                            ENV,
                            setup,
                            subject,
                            &mut |_| budget,
                            &|vm, cpu| target(vm, cpu, ENV, false, false, attr, limit),
                            "far descriptor refusal",
                        );
                        assert_eq!(
                            c.compiled_far_calls, 0,
                            "attr={attr:x} limit={limit:x} {c:?}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn stack_descriptor_and_page_refusals_preserve_fault_order() {
    for subject in [
        Subject::Mode(MachineJitMode::Forced),
        Subject::Mode(MachineJitMode::Delayed(1)),
        Subject::Background(1),
    ] {
        use super::machine_j1_lockstep::{NOT_PRESENT, PAGE_TABLE, SUPERVISOR_READ_ONLY};
        for model in MODELS {
            for paged in [false, true] {
                for (_, setup) in setups(paged) {
                    for case in 0..16 {
                        for budget in 1..=8 {
                            let code = program(
                                false,
                                CS2 | if case >= 14 { 4 } else { 0 }
                                    | if setup.user { 3 } else { 0 },
                                false,
                                false,
                            );
                            run(model, &code, ENV, setup, subject,
                            &mut |_| budget, &|vm, cpu| {
                                target(vm, cpu, ENV, case >= 14, false, if case == 9 { 0x9b } else { 0x9a }, 0xffff);
                                match case {
                                    0..=4 => cpu.cpu.gpr[4] = [0, 1, 2, 3, 0xffff][case],
                                    5 | 6 => {
                                        cpu.cpu.legacy.segments[3].base = 0x2f000;
                                        cpu.cpu.legacy.segments[3].limit = 0xffff;
                                        cpu.cpu.gpr[4] = 0x1002;
                                        if case == 6 {
                                            vm.write_bytes(PAGE_TABLE + 4 * (NOT_PRESENT >> 12), &0x30007u32.to_le_bytes()).unwrap();
                                            vm.write_bytes(PAGE_TABLE + 4 * 0x2f, &0u32.to_le_bytes()).unwrap();
                                        }
                                    }
                                    7 => cpu.cpu.legacy.segments[3].base = 0x8102,
                                    8 | 9 => {
                                        let mut bytes = [0; 0x80];
                                        vm.read_bytes(GDT, &mut bytes).unwrap();
                                        vm.write_bytes(SUPERVISOR_READ_ONLY, &bytes).unwrap();
                                        cpu.cpu.legacy.gdtr.base = SUPERVISOR_READ_ONLY as u32;
                                        if model != x86jit_core::CpuModel::I80386 { cpu.cpu.legacy.cr0 |= 1 << 16; }
                                    }
                                    10 => cpu.cpu.legacy.gdtr.base = 0x9000,
                                    11 => cpu.cpu.legacy.gdtr.limit = 0x20,
                                    12 => fixture::descriptor(vm, GDT + u64::from(CS2), 0xc000, 0xffff, if setup.user { 0x9b } else { 0xfb }),
                                    13 => cpu.cpu.legacy.segments[3].limit = 0xefc,
                                    14 => cpu.cpu.legacy.ldtr.selector = 0,
                                    _ => cpu.cpu.legacy.ldtr.cache.limit = 0x20,
                                }
                            }, &format!("far fault {model:?} pg={paged} cpl3={} case={case} budget={budget}", setup.user));
                        }
                    }
                }
            }
        }
    }
}

fn machines() -> Vec<(Vm, Vcpu)> {
    use super::machine_j1_lockstep::machine;
    use super::machine_j34_paged::PAGED_USER;
    let mut code = program(false, CS2 | 7, false, false);
    code[1..3].copy_from_slice(&4096u16.to_le_bytes());
    [
        Subject::Mode(MachineJitMode::Forced),
        Subject::Mode(MachineJitMode::Delayed(1)),
        Subject::Background(1),
        Subject::Mode(MachineJitMode::Off),
    ]
    .into_iter()
    .map(|subject| {
        let (vm, mut cpu) = machine(
            x86jit_cranelift::JitBackend::new(),
            x86jit_core::CpuModel::I80486Dx,
            &code,
            subject,
            PAGED_USER,
            7,
        );
        super::machine_j5_segmented::segmented(&vm, &mut cpu, ENV);
        target(&vm, &mut cpu, ENV, true, false, 0x9b, 0xffff);
        (vm, cpu)
    })
    .collect()
}

fn step(ms: &mut [(Vm, Vcpu)], budget: u64, options: x86jit_core::StepOptions) {
    use super::machine_j1_lockstep::{same, same_memory};
    let results: Vec<_> = ms
        .iter_mut()
        .map(|(vm, cpu)| cpu.run_steps(vm, budget, options).unwrap())
        .collect();
    for i in 1..ms.len() {
        assert_eq!(
            format!("{:?}", results[0]),
            format!("{:?}", results[i]),
            "budget {budget}"
        );
        same(&ms[0].1, &ms[i].1, "far edited boundary");
        same_memory(
            &ms[0].0,
            &ms[i].0,
            &[(0, 0x9000), (0xa000, 0xb000), (0xb000, 0x10000)],
            "far edited RAM and A/D",
        );
    }
}

#[test]
fn remaps_descriptor_edits_and_second_vcpu_at_each_boundary() {
    use x86jit_core::StepOptions;
    let mut ms = machines();
    step(&mut ms, 96, StepOptions::default());
    for boundary in 0..64 {
        for (vm, cpu) in &mut ms {
            // SDM Vol 3A §3.4.3: editing a descriptor preserves loaded caches.
            fixture::descriptor(
                vm,
                0xd000 + u64::from(CS2),
                0xc000,
                if boundary % 2 == 0 { 0xffff } else { 0x3ff },
                0xfb,
            );
            fixture::descriptor(
                vm,
                GDT + 0x18,
                0xf00,
                if boundary % 2 == 0 { 0xffff } else { 0x3ff },
                0xfb,
            );
            vm.write_bytes(0xe100, &[if boundary % 2 == 0 { 0x40 } else { 0x43 }, 0xcb])
                .unwrap();
            // Change address spaces between CALL and RETF so an old edge
            // must prove the live frame (SDM Vol 3A §4.10.4.1).
            vm.write_bytes(0x2a000, &0x2b007u32.to_le_bytes()).unwrap();
            let mut table = [0; 0x1000];
            vm.read_bytes(0x4000, &mut table).unwrap();
            let frame = if boundary % 2 == 0 { 0xc007u32 } else { 0xe007 };
            table[4 * 0xc..4 * 0xd].copy_from_slice(&frame.to_le_bytes());
            vm.write_bytes(0x2b000, &table).unwrap();
            cpu.cpu.legacy.cr3 = if boundary % 2 == 0 { 0x3000 } else { 0x2a000 };
            // A second vCPU updates the descriptor's A byte through guest code.
            vm.write_bytes(0xf100, &[0xc6, 0x06, 0x25, 0xd0, 0xfa, 0xf4])
                .unwrap();
            let mut writer = vm.new_vcpu();
            writer.cpu = x86jit_core::CpuState::legacy_real_entry([0; 6]);
            writer.cpu.rip = 0xf100;
            writer.run_steps(vm, 2, StepOptions::default()).unwrap();
            // Embedder edits are reconciled on the next entry.
            cpu.cpu.legacy.segments[1].base = 0x5f00 + 4 * (boundary % 2);
        }
        step(
            &mut ms,
            1 + u64::from(boundary % 12),
            StepOptions::default(),
        );
    }
    assert!(ms[0].1.machine_jit_counters_for_test().compiled_far_returns > 0);
}

#[test]
fn pending_irq_nmi_and_tf_at_each_far_boundary() {
    use x86jit_core::StepOptions;
    for boundary in 0..20 {
        for event in 0..3 {
            let mut ms = machines();
            step(&mut ms, 96 + boundary, StepOptions::default());
            for (_, cpu) in &mut ms {
                match event {
                    0 => {
                        cpu.cpu.flags.if_ = true;
                        cpu.inject_irq(0x31);
                    }
                    1 => {
                        cpu.raise_nmi().unwrap();
                    }
                    _ => cpu.cpu.rflags_system |= 1 << 8,
                }
            }
            step(
                &mut ms,
                16,
                StepOptions::default().with_stop_when_irq_ready(true),
            );
        }
    }
}

#[test]
fn callee_default_size_and_page_crossing() {
    for subject in [
        Subject::Mode(MachineJitMode::Forced),
        Subject::Mode(MachineJitMode::Delayed(1)),
        Subject::Background(1),
    ] {
        for code32 in [false, true] {
            for crossing in [false, true] {
                let env = Env { code32, ..ENV };
                let mut code = program(code32, CS2 | 3, false, false);
                if crossing {
                    let at = if code32 { 12 } else { 10 };
                    if code32 {
                        code[at..at + 4].copy_from_slice(&0xfffu32.to_le_bytes());
                    } else {
                        code[at..at + 2].copy_from_slice(&0xfffu16.to_le_bytes());
                    }
                }
                for budget in 1..=12 {
                    run(
                        x86jit_core::CpuModel::I80486Dx,
                        &code,
                        env,
                        super::machine_j34_paged::PAGED_USER,
                        subject,
                        &mut |_| budget,
                        &|vm, cpu| {
                            target(vm, cpu, env, false, false, 0x9b, 0xffff);
                            fixture::descriptor(
                                vm,
                                GDT + u64::from(CS2),
                                0xc000,
                                0xffff,
                                0xfb | if code32 { 0 } else { 0x4000 },
                            );
                            vm.write_bytes(
                                if crossing { 0xcfff } else { 0xc100 },
                                &[0x66, 0x40, 0x66, 0xcb],
                            )
                            .unwrap();
                        },
                        "far target defaults and page crossing",
                    );
                }
            }
        }
    }
}

#[test]
fn two_vcpu_threads_preserve_far_frames_during_accessed_updates() {
    use x86jit_core::{CpuState, Exit, StepOptions, StepStop};
    let (vm, mut cpu) = machines().remove(0);
    // SDM Vol 3A §§3.4.5.1, 11.1.2.1: competing accessed-byte updates
    // must preserve the frame and the descriptor's other bits.
    vm.write_bytes(
        0xf100,
        &[
            0xc6, 0x06, 0x25, 0xd0, 0xfa, 0xc6, 0x06, 0x25, 0xd0, 0xfb, 0xeb, 0xf4,
        ],
    )
    .unwrap();
    std::thread::scope(|scope| {
        let writer = scope.spawn(|| {
            let mut writer = vm.new_vcpu();
            writer.cpu = CpuState::legacy_real_entry([0; 6]);
            writer.cpu.rip = 0xf100;
            let run = writer
                .run_steps(&vm, 10000, StepOptions::default())
                .unwrap();
            assert!(matches!(run.stop(), StepStop::Exit(Exit::BudgetExhausted)));
        });
        let run = cpu.run_steps(&vm, 4096, StepOptions::default()).unwrap();
        assert!(matches!(run.stop(), StepStop::Exit(Exit::BudgetExhausted)));
        writer.join().unwrap();
    });
    let counters = cpu.machine_jit_counters_for_test();
    assert!(
        counters.compiled_far_calls > 0 && counters.compiled_far_returns > 0,
        "{counters:?}"
    );
    assert_eq!(
        cpu.cpu.gpr[4] & 0xffff,
        if cpu.cpu.cs & 4 == 0 { 0xf00 } else { 0xefc }
    );
    assert_eq!(fixture::value(&vm, 0xd025, 1) & !1, 0xfa);
}

#[test]
fn a_callee_can_edit_its_own_ldt_descriptor() {
    for subject in [
        Subject::Mode(MachineJitMode::Forced),
        Subject::Mode(MachineJitMode::Delayed(1)),
        Subject::Background(1),
    ] {
        // SDM Vol 3A §§3.4.3, 3.4.5.1: cached CS survives a descriptor store;
        // the next far load observes it and sets A again.
        let code = program(false, CS2 | 7, false, false);
        for budget in 1..=12 {
            run(
                x86jit_core::CpuModel::I80486Dx,
                &code,
                ENV,
                super::machine_j34_paged::PAGED_USER,
                subject,
                &mut |_| budget,
                &|vm, cpu| {
                    target(vm, cpu, ENV, true, false, 0x9b, 0xffff);
                    vm.write_bytes(0xc100, &[0x64, 0xc6, 0x06, 0x25, 0xf0, 0xfa, 0x40, 0xcb])
                        .unwrap();
                },
                "far self descriptor edit",
            );
        }
    }
}

#[test]
fn far_callee_device_requests_keep_the_live_cs_and_position() {
    use x86jit_core::{
        DeviceContext, DeviceIo, DeviceRange, DeviceRequest, DeviceResult, StepOptions,
    };
    #[derive(Default)]
    struct Recorder(Vec<DeviceRequest>);
    impl DeviceIo for Recorder {
        fn access(&mut self, request: &DeviceRequest, _: &mut DeviceContext<'_>) -> DeviceResult {
            self.0.push(request.clone());
            DeviceResult::Handled(0x1234)
        }
    }
    let mut ms = machines();
    let mut handlers: Vec<_> = (0..ms.len()).map(|_| Recorder::default()).collect();
    for (vm, _) in &mut ms {
        vm.register_device_range(DeviceRange::Mmio(0x9000..0x9002))
            .unwrap();
        vm.write_bytes(0xc100, &[0x64, 0xa1, 0x00, 0xb0, 0x40, 0xcb])
            .unwrap();
    }
    for boundary in 0..96 {
        let budget = if boundary < 2 { 96 } else { 1 + boundary % 12 };
        let results: Vec<_> = ms
            .iter_mut()
            .zip(&mut handlers)
            .map(|((vm, cpu), handler)| {
                cpu.run_steps_with_devices(vm, budget, StepOptions::default(), Some(handler))
                    .unwrap()
            })
            .collect();
        for i in 1..ms.len() {
            assert_eq!(format!("{:?}", results[0]), format!("{:?}", results[i]));
            super::machine_j1_lockstep::same(&ms[0].1, &ms[i].1, "far device boundary");
            assert_eq!(handlers[0].0, handlers[i].0, "boundary {boundary}");
        }
    }
    assert!(!handlers[0].0.is_empty());
    assert!(handlers[0]
        .0
        .iter()
        .all(|request| request.code_segment == CS2 | 7));
    assert!(ms[0].1.machine_jit_counters_for_test().far_chains > 0);
}

#[test]
fn paged_strings_before_far_transfers_keep_their_counts_and_context() {
    use iced_x86::code_asm::*;

    for model in MODELS {
        for (_, setup) in setups(true) {
            for code32 in [false, true] {
                let env = Env { code32, ..ENV };
                let mut a = CodeAssembler::new(if code32 { 32 } else { 16 }).unwrap();
                let mut top = a.create_label();
                a.mov(ebp, 24u32).unwrap();
                a.set_label(&mut top).unwrap();
                a.mov(esi, 0x100u32).unwrap();
                a.mov(edi, 0x200u32).unwrap();
                a.mov(ecx, 8u32).unwrap();
                a.rep().movsb().unwrap();
                a.mov(ecx, 8u32).unwrap();
                let mut second = a.create_label();
                a.jmp(second).unwrap();
                a.set_label(&mut second).unwrap();
                a.rep().movsb().unwrap();
                a.inc(eax).unwrap();
                let mut call = vec![0x9a];
                if code32 {
                    call.extend(0x100u32.to_le_bytes());
                } else {
                    call.extend(0x100u16.to_le_bytes());
                }
                call.extend((CS2 | if setup.user { 3 } else { 0 }).to_le_bytes());
                a.db(&call).unwrap();
                a.dec(ebp).unwrap();
                a.jne(top).unwrap();
                a.hlt().unwrap();
                let code = a.assemble(0x100).unwrap();
                for subject in [
                    Subject::Mode(MachineJitMode::Forced),
                    Subject::Mode(MachineJitMode::Delayed(1)),
                ] {
                    for budget in (1..=16).chain([10_000]) {
                        let (c, _) = run(
                            model,
                            &code,
                            env,
                            setup,
                            subject,
                            &mut |_| budget,
                            &|vm, cpu| target(vm, cpu, env, false, false, 0x9a, 0xffff),
                            "paged strings before far transfers",
                        );
                        if subject == Subject::Mode(MachineJitMode::Forced) && budget == 10_000 {
                            assert!(c.string_entries > 0 && c.string_chains > 0, "{c:?}");
                            assert!(
                                c.compiled_far_calls > 0 && c.compiled_far_returns > 0,
                                "{c:?}"
                            );
                        }
                    }
                }
            }
        }
    }
}
#[test]
fn a_far_target_whose_chain_ends_at_an_unequal_edge() {
    // The far target is a near JMP to a block on another linear page, so
    // its chain segment ends at an unequal paged edge (decision-32 §4).
    // That end is no far completion: before the fix its code matched the
    // far continuation test, and the far note panicked on the JMP block.
    for subject in [
        Subject::Mode(MachineJitMode::Forced),
        Subject::Mode(MachineJitMode::Delayed(1)),
        Subject::Mode(MachineJitMode::Scripted(7)),
    ] {
        for (_, setup) in setups(true) {
            let code = program(false, CS2 | if setup.user { 3 } else { 0 }, false, false);
            let (c, _) = run(
                x86jit_core::CpuModel::I80486Dx,
                &code,
                ENV,
                setup,
                subject,
                &mut |_| 64,
                &|vm, cpu| {
                    target(vm, cpu, ENV, false, false, 0x9b, 0xffff);
                    // JMP 1200h (rel16 from 103h), then INC AX; RETF there.
                    vm.write_bytes(0xc100, &[0xe9, 0xfd, 0x10]).unwrap();
                    vm.write_bytes(0xd200, &[0x40, 0xcb]).unwrap();
                },
                &format!("far target unequal edge {subject:?} cpl3={}", setup.user),
            );
            if subject == Subject::Mode(MachineJitMode::Forced) {
                assert!(c.far_chains > 0, "{c:?}");
            }
        }
    }
}

/// [`machines`] for `setup`, with the target routine at C100h and another at
/// C140h, the same EIP under a CS base 40h higher (one linear page).
fn rebased_machines(setup: super::machine_j1_lockstep::Setup) -> Vec<(Vm, Vcpu)> {
    use super::machine_j1_lockstep::machine;
    let mut code = program(false, CS2 | 7, false, false);
    code[1..3].copy_from_slice(&4096u16.to_le_bytes());
    [
        Subject::Mode(MachineJitMode::Off),
        Subject::Mode(MachineJitMode::Forced),
        Subject::Mode(MachineJitMode::Delayed(1)),
        Subject::Background(1),
    ]
    .into_iter()
    .map(|subject| {
        let (vm, mut cpu) = machine(
            x86jit_cranelift::JitBackend::new(),
            x86jit_core::CpuModel::I80486Dx,
            &code,
            subject,
            setup,
            7,
        );
        super::machine_j5_segmented::segmented(&vm, &mut cpu, ENV);
        target(&vm, &mut cpu, ENV, true, false, 0x9b, 0xffff);
        vm.write_bytes(0xc140, &[0x43, 0xcb]).unwrap();
        (vm, cpu)
    })
    .collect()
}

#[test]
fn a_selector_repointed_between_chains_enters_its_own_unit() {
    // SDM Vol 3A §3.4.3: the CALL loads the edited descriptor. The far
    // site's slot still names the unit compiled under the old CS cache,
    // at the same EIP and linear page (so the paged edge agrees): only the
    // complete CS key test refuses it. The routines differ (INC AX, INC BX).
    use super::machine_j34_paged::PAGED_USER;
    use super::machine_j5_segmented::UNPAGED_USER;
    use x86jit_core::StepOptions;
    for setup in [PAGED_USER, UNPAGED_USER] {
        let mut ms = rebased_machines(setup);
        step(&mut ms, 96, StepOptions::default());
        for boundary in 0..48u64 {
            for (vm, _) in &mut ms {
                let base = if boundary % 2 == 0 { 0xc040 } else { 0xc000 };
                fixture::descriptor(vm, 0xd000 + u64::from(CS2), base, 0xffff, 0xfb);
            }
            step(&mut ms, 4 + boundary % 9, StepOptions::default());
        }
        let c = ms[1].1.machine_jit_counters_for_test();
        assert!(c.far_chains > 0 && c.compiled_far_calls > 0, "{c:?}");
    }
}

#[test]
fn a_frame_that_wraps_a_64_kib_stack_faults_whole() {
    // SDM Vol 2A §3.3 CALL, Operation: the far CALL checks room for the
    // whole frame before it pushes. A 64 KiB expand-up stack (SS.B = 0)
    // with SP 2 (16-bit frame) or 4 (32-bit frame) holds each slot, the
    // first at offset 0 and the second at FFFCh or FFFEh, but the frame
    // wraps: #SS(0), raised by the interpreter after the helper defers.
    for subject in [
        Subject::Mode(MachineJitMode::Forced),
        Subject::Mode(MachineJitMode::Delayed(1)),
        Subject::Background(1),
    ] {
        for paged in [false, true] {
            for (_, setup) in setups(paged) {
                for code32 in [false, true] {
                    for sp in [2u64, 4, 6] {
                        let env = Env { code32, ..ENV };
                        let code =
                            program(code32, CS2 | if setup.user { 3 } else { 0 }, false, false);
                        for budget in [1, 6, 64] {
                            let (_, stop) = run(
                                x86jit_core::CpuModel::I80386,
                                &code,
                                env,
                                setup,
                                subject,
                                &mut |_| budget,
                                &|vm, cpu| {
                                    target(vm, cpu, env, false, false, 0x9b, 0xffff);
                                    let ss = &mut cpu.cpu.legacy.segments[3];
                                    ss.base = 0x10000;
                                    ss.limit = 0xffff;
                                    cpu.cpu.gpr[4] = sp;
                                },
                                &format!("far frame wrap {subject:?} pg={paged} cpl3={} code32={code32} sp={sp} budget={budget}", setup.user),
                            );
                            if code32 == (sp == 4) && sp != 6 {
                                assert!(
                                    matches!(
                                        stop,
                                        x86jit_core::StepStop::Exit(x86jit_core::Exit::Exception {
                                            vector: 12,
                                            ..
                                        })
                                    ),
                                    "{stop:?}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}
