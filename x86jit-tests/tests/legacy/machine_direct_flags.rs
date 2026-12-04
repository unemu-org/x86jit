//! Direct flag singletons against the reference interpreter.
//! SDM Vol 2A §3.3 CLI Table 3-7; Vol 2B §4.3 POPF Table 4-20,
//! PUSHF, STI Table 4-22; Vol 3A §7.8.1.
use super::machine_j1_lockstep::{machine, same, same_memory, Setup, Subject, MODELS};
use super::machine_j34_paged::lockstep;
use x86jit_core::{CpuState, Exit, MachineJitMode, StepOptions, StepStop, Vcpu, Vm};
use x86jit_cranelift::JitBackend;

fn real(vm: &Vm, cpu: &mut Vcpu, a20_off: bool, ss: u16) {
    cpu.cpu = CpuState::legacy_real_entry([0x100, 0x600, 0x500, ss, 0, 0]);
    cpu.cpu.gpr[4] = 0x1234_0f00;
    cpu.set_a20_enabled(!a20_off);
    vm.write_bytes(
        (u64::from(ss) * 16 + 0xf00) & if a20_off { 0xfffff } else { u64::MAX },
        &0x3203u32.to_le_bytes(),
    )
    .unwrap();
}

#[test]
fn direct_flag_matrix() {
    for model in MODELS {
        for a20_off in [false, true] {
            for iopl in 0..=3 {
                for old_if in [false, true] {
                    for virtual_flags in [0, 0x180000] {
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
                            let what = format!("{model:?} A20off={a20_off} IOPL={iopl} IF={old_if} virtual={virtual_flags:x} {opcode:x?}");
                            let (c, _) = lockstep(
                                model,
                                &code,
                                Subject::Mode(MachineJitMode::Forced),
                                Setup::default(),
                                7,
                                &|vm, cpu| {
                                    real(vm, cpu, a20_off, 0x700);
                                    cpu.cpu.rflags_system = (iopl << 12) | virtual_flags;
                                    cpu.cpu.flags.if_ = old_if;
                                },
                                &mut |call| 2 + call as u64 % 4,
                                &what,
                            );
                            assert!(c.compiled_retired > 0, "{what}: {c:?}");
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn real_flag_values_ignore_iopl() {
    // SDM Vol 2B §4.3 POPF Table 4-20: real mode loads IF and IOPL
    // for either operand size. PUSHF clears RF/VM in the pushed image.
    for model in MODELS {
        for a20_off in [false, true] {
            for size in [2, 4] {
                for iopl in 0..=3 {
                    for op in [0x9c, 0x9d, 0xfa, 0xfb] {
                        let code = if size == 4 {
                            vec![0x66, op, 0xf4]
                        } else {
                            vec![op, 0xf4]
                        };
                        let (vm, mut cpu) = machine(
                            JitBackend::new(),
                            model,
                            &code,
                            Subject::Mode(MachineJitMode::Forced),
                            Setup::default(),
                            7,
                        );
                        real(&vm, &mut cpu, a20_off, 0x700);
                        cpu.cpu.rflags_system = iopl << 12;
                        cpu.cpu.flags = x86jit_core::Flags::default();
                        cpu.cpu.flags.cf = true;
                        cpu.cpu.flags.if_ = op == 0x9c || op == 0xfa;
                        let run = cpu.run_steps(&vm, 8, StepOptions::default()).unwrap();
                        assert!(run.steps() >= 1);
                        let c = cpu.machine_jit_counters_for_test();
                        assert_eq!(c.compiled_retired, 1, "{model:?} {code:x?}: {c:?}");
                        match op {
                            0x9d => {
                                assert!(cpu.cpu.flags.if_);
                                assert_eq!(cpu.cpu.rflags_system & 0x3000, 0x3000);
                                assert_eq!(cpu.cpu.gpr[4], 0x1234_0f00 + size);
                            }
                            0x9c => {
                                let mut image = [0; 4];
                                vm.read_bytes(0x7f00 - size, &mut image[..size as usize])
                                    .unwrap();
                                assert_eq!(u32::from_le_bytes(image), 0x203 | (iopl as u32) << 12);
                                assert_eq!(cpu.cpu.gpr[4], 0x1234_0f00 - size);
                            }
                            _ => assert_eq!(cpu.cpu.flags.if_, op == 0xfb),
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn direct_stack_limits_and_a20_wrap() {
    for model in MODELS {
        for a20_off in [false, true] {
            for ss in [0x700, 0xffff] {
                for size in [2, 4] {
                    for pop in [false, true] {
                        for sp in [0, 1, 15, 16, 17, 0xfffc, 0xfffe, 0xffff] {
                            let mut code = if size == 4 { vec![0x66] } else { vec![] };
                            code.extend([if pop { 0x9d } else { 0x9c }, 0xf4]);
                            lockstep(model, &code, Subject::Mode(MachineJitMode::Forced), Setup::default(), 7,
                                &|vm, cpu| {
                                    real(vm, cpu, a20_off, ss);
                                    cpu.cpu.gpr[4] = 0x1234_0000 | sp;
                                    cpu.cpu.rflags_system = 0x3000;
                                }, &mut |_| 1, &format!("{model:?} A20off={a20_off} SS={ss:x} size={size} pop={pop} SP={sp:x}"));
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn direct_pending_events_and_sti_shadow() {
    for model in MODELS {
        for a20_off in [false, true] {
            for instruction in [
                vec![0x9c],
                vec![0x9d],
                vec![0x66, 0x9c],
                vec![0x66, 0x9d],
                vec![0xfa],
                vec![0xfb],
            ] {
                for event in 0..3 {
                    for event_at in 0..=3 {
                        let mut code = instruction.clone();
                        code.extend([0x43, 0xfa, 0x43, 0xf4]);
                        let (avm, mut a) = machine(
                            JitBackend::new(),
                            model,
                            &code,
                            Subject::Mode(MachineJitMode::Forced),
                            Setup::default(),
                            7,
                        );
                        let (mut bvm, mut b) = machine(
                            JitBackend::new(),
                            model,
                            &code,
                            Subject::Mode(MachineJitMode::Off),
                            Setup::default(),
                            7,
                        );
                        bvm.set_reference_mode_for_test(true);
                        for (vm, cpu) in [(&avm, &mut a), (&bvm, &mut b)] {
                            real(vm, cpu, a20_off, 0x700);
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
                            let what = format!("{model:?} A20off={a20_off} op={instruction:x?} event={event}/{event_at} step={step}");
                            assert_eq!(format!("{ar:?}"), format!("{br:?}"), "{what}");
                            same(&a, &b, &what);
                            same_memory(&avm, &bvm, &[(0, 0x9000)], &what);
                            assert_eq!(a.irq_ready(), b.irq_ready(), "{what}");
                            assert_eq!(a.nmi_ready(), b.nmi_ready(), "{what}");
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
fn direct_flags_retire_in_every_tier() {
    // Seven of eight compile. The NOP under STI's hold stays interpreted.
    let code = [0x9c, 0xfa, 0x9d, 0xfa, 0xfb, 0x90, 0x43, 0xeb, 0xf7];
    for model in MODELS {
        for a20_off in [false, true] {
            for subject in [
                Subject::Mode(MachineJitMode::Forced),
                Subject::Mode(MachineJitMode::Delayed(2)),
                Subject::Background(2),
            ] {
                let (avm, mut a) = machine(
                    JitBackend::new(),
                    model,
                    &code,
                    subject,
                    Setup::default(),
                    7,
                );
                let (mut bvm, mut b) = machine(
                    JitBackend::new(),
                    model,
                    &code,
                    Subject::Mode(MachineJitMode::Off),
                    Setup::default(),
                    7,
                );
                bvm.set_reference_mode_for_test(true);
                for (vm, cpu) in [(&avm, &mut a), (&bvm, &mut b)] {
                    real(vm, cpu, a20_off, 0x700);
                }
                let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
                loop {
                    let before = a.machine_jit_counters_for_test();
                    let ar = a.run_steps(&avm, 2000, StepOptions::default()).unwrap();
                    let br = b.run_steps(&bvm, 2000, StepOptions::default()).unwrap();
                    let what = format!("{model:?} A20off={a20_off} {subject:?}");
                    assert_eq!(format!("{ar:?}"), format!("{br:?}"), "{what}");
                    same(&a, &b, &what);
                    same_memory(&avm, &bvm, &[(0, 0x9000)], &what);
                    let after = a.machine_jit_counters_for_test();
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
fn compiled_sti_returns_its_shadow_to_dispatch() {
    // SDM Vol 3A §7.8.1: pending IRQ waits for STI's successor.
    for model in MODELS {
        for a20_off in [false, true] {
            let code = [0xfb, 0x43, 0xfa, 0xf4];
            let (vm, mut cpu) = machine(
                JitBackend::new(),
                model,
                &code,
                Subject::Mode(MachineJitMode::Forced),
                Setup::default(),
                7,
            );
            real(&vm, &mut cpu, a20_off, 0x700);
            // Two steps allow the singleton to compile, then execute its held INC.
            let run = cpu.run_steps(&vm, 2, StepOptions::default()).unwrap();
            assert_eq!(run.steps(), 2);
            assert_eq!(cpu.cpu.rip, 2);
            assert!(cpu.cpu.flags.if_);
            let c = cpu.machine_jit_counters_for_test();
            assert_eq!(c.compiled_retired, 1, "{model:?} A20off={a20_off}: {c:?}");
            assert_eq!(c.refusals[6], 1, "the held INC is interpreted: {c:?}");
            assert!(cpu.irq_ready(), "the STI hold ends after INC");
        }
    }
}
