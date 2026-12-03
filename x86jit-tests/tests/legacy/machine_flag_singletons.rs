//! Segmented flag transfers and interrupt boundaries against the reference walk.
//! SDM Vol 2A §3.3 CLI Table 3-7; Vol 2B §4.3 POPF Table 4-20,
//! PUSHF, STI Table 4-22; Vol 3A §7.8.3 (older editions §6.8.3).
use super::machine_j1_lockstep::{machine, same, same_memory, Setup, Subject, MODELS};
use super::machine_j34_paged::lockstep;
use super::machine_j5_segmented::{segmented, Env, ENV};
use x86jit_core::{CpuModel, Exit, MachineJitMode, SegmentId, StepOptions, StepStop, Vcpu, Vm};
use x86jit_cranelift::JitBackend;

fn prepare(vm: &Vm, cpu: &mut Vcpu, env: Env, iopl: u64, virtual_flags: u64) {
    segmented(vm, cpu, env);
    cpu.cpu.rflags_system = (iopl << 12) | virtual_flags;
    if !env.stack32 {
        cpu.cpu.gpr[4] |= 0x1234_0000;
    }
    vm.write_bytes(0x7f00, &0xffff_feffu32.to_le_bytes())
        .unwrap();
}

fn matrix(model: CpuModel, paged: bool) {
    for code32 in [false, true] {
        for stack32 in [false, true] {
            for user in [false, true] {
                for iopl in 0..=3 {
                    for virtual_flags in [0, 0x180000] {
                        for old_if in [false, true] {
                            for opcode in [
                                vec![0x9c],
                                vec![0x9d],
                                vec![0x66, 0x9c],
                                vec![0x66, 0x9d],
                                vec![0xfa],
                                vec![0xfb],
                            ] {
                                let mut code = opcode.clone();
                                code.extend([0x43, 0xfa, 0xf4]);
                                let env = Env {
                                    code32,
                                    stack32,
                                    ..ENV
                                };
                                let what = format!("{model:?} paged={paged} {env:?} user={user} IOPL={iopl} VIF/VIP={virtual_flags:x} IF={old_if} {opcode:x?}");
                                lockstep(
                                    model,
                                    &code,
                                    Subject::Mode(MachineJitMode::Forced),
                                    Setup {
                                        paged,
                                        user,
                                        ..Setup::default()
                                    },
                                    7,
                                    &|vm, cpu| {
                                        prepare(vm, cpu, env, iopl, virtual_flags);
                                        cpu.cpu.flags.if_ = old_if;
                                    },
                                    &mut |call| 1 + call as u64 % 4,
                                    &what,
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
fn segmented_flag_matrix() {
    matrix(CpuModel::I80386, false);
}
#[test]
fn segmented_flags_paged_386() {
    matrix(CpuModel::I80386, true);
}
#[test]
fn segmented_flags_unpaged_486() {
    matrix(CpuModel::I80486Dx, false);
}
#[test]
fn segmented_flags_paged_486() {
    matrix(CpuModel::I80486Dx, true);
}

#[test]
fn stack_faults_preserve_flags_and_sp() {
    use super::machine_j1_lockstep::{NOT_PRESENT, SUPERVISOR, USER_READ_ONLY};
    for model in MODELS {
        for user in [false, true] {
            for stack32 in [false, true] {
                for push in [false, true] {
                    for case in 0..8 {
                        let code = [0x66, if push { 0x9c } else { 0x9d }, 0xf4];
                        let env = Env { stack32, ..ENV };
                        let what = format!(
                            "{model:?} user={user} stack32={stack32} push={push} fault={case}"
                        );
                        lockstep(
                            model,
                            &code,
                            Subject::Mode(MachineJitMode::Forced),
                            Setup {
                                paged: true,
                                user,
                                ..Setup::default()
                            },
                            7,
                            &|vm, cpu| {
                                prepare(vm, cpu, env, 3, 0);
                                cpu.cpu.gpr[4] += if push { 2 } else { 0 };
                                let ss = &mut cpu.cpu.legacy.segments[SegmentId::Ss as usize];
                                match case {
                                    0 => ss.limit = 0xeff,
                                    1 => ss.unusable = 1,
                                    2 => ss.attributes &= !2,
                                    3..=5 => {
                                        ss.base = (match case {
                                            3 => NOT_PRESENT,
                                            4 => SUPERVISOR,
                                            _ => USER_READ_ONLY,
                                        } as u32)
                                            .wrapping_sub(0xf00)
                                    }
                                    6 => {
                                        ss.base += 1;
                                        cpu.cpu.legacy.cr0 |= 1 << 18;
                                        cpu.cpu.rflags_system |= 1 << 18;
                                    }
                                    _ => {
                                        cpu.cpu.gpr[4] = if push { 1 } else { 0xffff };
                                        ss.limit = 0xffff;
                                    }
                                }
                            },
                            &mut |_| 4,
                            &what,
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn flag_units_retire_in_every_tier() {
    // PUSHF; CLI; POPF; CLI; STI; NOP; INC BX; JMP start.
    let code = [0x9c, 0xfa, 0x9d, 0xfa, 0xfb, 0x90, 0x43, 0xeb, 0xf7];
    for model in MODELS {
        for paged in [false, true] {
            for subject in [
                Subject::Mode(MachineJitMode::Forced),
                Subject::Mode(MachineJitMode::Delayed(2)),
                Subject::Background(2),
            ] {
                let setup = Setup {
                    paged,
                    ..Setup::default()
                };
                let (avm, mut a) = machine(JitBackend::new(), model, &code, subject, setup, 7);
                let (mut bvm, mut b) = machine(
                    JitBackend::new(),
                    model,
                    &code,
                    Subject::Mode(MachineJitMode::Off),
                    setup,
                    7,
                );
                bvm.set_reference_mode_for_test(true);
                for (vm, cpu) in [(&avm, &mut a), (&bvm, &mut b)] {
                    prepare(vm, cpu, ENV, 3, 0);
                }
                let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
                loop {
                    let before = a.machine_jit_counters_for_test();
                    let ar = a.run_steps(&avm, 2000, StepOptions::default()).unwrap();
                    let br = b.run_steps(&bvm, 2000, StepOptions::default()).unwrap();
                    let what = format!("{model:?} paged={paged} {subject:?}");
                    assert_eq!(format!("{ar:?}"), format!("{br:?}"), "{what}");
                    same(&a, &b, &what);
                    same_memory(&avm, &bvm, &[(0, 0x9000)], &what);
                    let after = a.machine_jit_counters_for_test();
                    // Seven of eight instructions compile; only the NOP under
                    // STI's hold remains interpreted. This floor needs every
                    // flag opcode to retire compiled, not just its neighbours.
                    if after.compiled_retired - before.compiled_retired >= 1740
                        && after.helper_defers == before.helper_defers
                    {
                        break;
                    }
                    assert!(std::time::Instant::now() < deadline, "{what}: {after:?}");
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
            }
        }
    }
}

#[test]
fn pending_events_observe_sti_and_ss_holds() {
    for model in MODELS {
        for paged in [false, true] {
            for instruction in [vec![0xfb], vec![0x8e, 0xd0], vec![0x17], vec![0x9d]] {
                for event_at in 0..=3 {
                    for event in 0..3 {
                        let mut code = instruction.clone();
                        code.extend([0x43, 0xfa, 0x43, 0xf4]);
                        let setup = Setup {
                            paged,
                            ..Setup::default()
                        };
                        let (avm, mut a) = machine(
                            JitBackend::new(),
                            model,
                            &code,
                            Subject::Mode(MachineJitMode::Forced),
                            setup,
                            7,
                        );
                        let (mut bvm, mut b) = machine(
                            JitBackend::new(),
                            model,
                            &code,
                            Subject::Mode(MachineJitMode::Off),
                            setup,
                            7,
                        );
                        bvm.set_reference_mode_for_test(true);
                        for (vm, cpu) in [(&avm, &mut a), (&bvm, &mut b)] {
                            prepare(vm, cpu, ENV, 3, 0);
                            cpu.cpu.gpr[0] = u64::from(cpu.cpu.ss);
                            cpu.cpu.flags.if_ = instruction[0] != 0xfb;
                            vm.write_bytes(
                                0x7f00,
                                &if instruction[0] == 0x17 {
                                    u32::from(cpu.cpu.ss)
                                } else {
                                    0x3202
                                }
                                .to_le_bytes(),
                            )
                            .unwrap();
                        }
                        for step in 0..6 {
                            if step == event_at {
                                for cpu in [&mut a, &mut b] {
                                    match event {
                                        0 => cpu.inject_irq(0x20),
                                        1 => cpu.raise_nmi().unwrap(),
                                        _ => cpu.cpu.rflags_system |= 0x100,
                                    }
                                }
                            }
                            let ar = a.run_steps(&avm, 1, StepOptions::default()).unwrap();
                            let br = b.run_steps(&bvm, 1, StepOptions::default()).unwrap();
                            let what = format!("{model:?} paged={paged} {instruction:x?} event={event}/{event_at} step={step}");
                            assert_eq!(format!("{ar:?}"), format!("{br:?}"), "{what}");
                            same(&a, &b, &what);
                            assert_eq!(a.irq_ready(), b.irq_ready(), "{what}");
                            assert_eq!(a.nmi_ready(), b.nmi_ready(), "{what}");
                            same_memory(&avm, &bvm, &[(0, 0x9000)], &what);
                            if !matches!(ar.stop(), StepStop::Exit(Exit::BudgetExhausted)) {
                                break;
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn vm_and_virtual_flags_keep_the_privilege_table() {
    // SDM Vol 2A CLI Table 3-7; Vol 2B STI Table 4-22 and POPF
    // Table 4-20: with CR4 unavailable, VIF/VIP grant no privilege.
    for model in MODELS {
        for paged in [false, true] {
            for iopl in 0..=3 {
                for virtual_flags in [0, 0x80000, 0x100000, 0x180000] {
                    for opcode in [0xfa, 0xfb, 0x9c, 0x9d] {
                        let (_, stop) = lockstep(model, &[opcode, 0xf4], Subject::Mode(MachineJitMode::Forced), Setup { paged, user: true, ..Setup::default() }, 7,
                            &|vm, cpu| {
                                cpu.cpu = x86jit_core::CpuState::legacy_real_entry([0x100, 0x600, 0x700, 0x800, 0, 0]);
                                cpu.cpu.legacy.cr0 = 1 | if paged { 0x80000000 } else { 0 };
                                if paged { cpu.cpu.legacy.cr3 = super::machine_j1_lockstep::PAGE_DIRECTORY as u32; }
                                cpu.cpu.legacy.cpl = 3;
                                cpu.cpu.rflags_system = 0x20000 | (iopl << 12) | virtual_flags;
                                cpu.cpu.gpr[4] = 0x800;
                                vm.write_bytes(0x8800, &0xffff_ffffu32.to_le_bytes()).unwrap();
                            }, &mut |_| 1, &format!("VM {model:?} pg={paged} IOPL={iopl} virtual={virtual_flags:x} op={opcode:x}"));
                        assert!(matches!(
                            stop,
                            StepStop::Exit(Exit::Exception { vector: 13, .. })
                        ));
                    }
                }
            }
        }
    }
}

#[test]
fn flag_images_and_privilege_masks_by_value() {
    // SDM Vol 2B §4.3 PUSHF Operation and POPF Table 4-20.
    for model in MODELS {
        for user in [false, true] {
            for iopl in 0..=3 {
                for pop in [false, true] {
                    let code = [0x66, if pop { 0x9d } else { 0x9c }];
                    let (vm, mut cpu) = machine(
                        JitBackend::new(),
                        model,
                        &code,
                        Subject::Mode(MachineJitMode::Forced),
                        Setup {
                            user,
                            ..Setup::default()
                        },
                        7,
                    );
                    prepare(&vm, &mut cpu, ENV, iopl, 0);
                    cpu.cpu.flags = x86jit_core::Flags::default();
                    cpu.cpu.flags.cf = true;
                    cpu.cpu.flags.if_ = !pop;
                    let run = cpu.run_steps(&vm, 1, StepOptions::default()).unwrap();
                    assert_eq!(run.steps(), 1);
                    assert_eq!(cpu.cpu.rflags_system & 0x30000, 0);
                    if pop {
                        assert_eq!(cpu.cpu.flags.if_, !user || iopl == 3);
                        assert_eq!(
                            cpu.cpu.rflags_system & 0x3000,
                            if user { iopl << 12 } else { 0x3000 }
                        );
                        assert_eq!(cpu.cpu.gpr[4], 0x1234_0f04);
                    } else {
                        let mut image = [0; 4];
                        vm.read_bytes(0x7efc, &mut image).unwrap();
                        assert_eq!(u32::from_le_bytes(image), 0x203 | (iopl as u32) << 12);
                        assert_eq!(cpu.cpu.gpr[4], 0x1234_0efc);
                    }
                }
            }
        }
    }
}
