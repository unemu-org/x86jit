//! Compiled SS completion, with the reference interpreter as a separate walk.
//! SDM Vol 2B §4.3 MOV/POP; Vol 2A §3.3 LSS; Vol 3A §7.8.3:
//! MOV/POP inhibit events for one successor; LSS does not inhibit them.
//! NMI inhibition: SDM Vol 3C §27.4.2 Table 27-3, bit 1.
use super::machine_j1_lockstep::{machine, same, same_memory, Setup, Subject, MODELS};
use super::machine_j34_paged::lockstep;
use super::machine_j5_segmented::{segmented, Env, ENV, GDT};
use x86jit_core::{CpuState, Exit, MachineJitMode, SegmentId, StepOptions, StepStop, Vcpu, Vm};
use x86jit_cranelift::JitBackend;

#[path = "../support/descriptor_fixture.rs"]
#[allow(dead_code)]
mod fixture;

#[derive(Clone, Copy, Debug, Default)]
struct Context {
    real: bool,
    code32: bool,
    stack32: bool,
    paged: bool,
    user: bool,
    a20_off: bool,
}
impl Context {
    fn setup(self) -> Setup {
        Setup {
            paged: self.paged,
            user: self.user,
            ..Setup::default()
        }
    }
}
fn contexts(real: bool) -> Vec<Context> {
    let mut contexts = Vec::new();
    for code32 in [false, true] {
        for stack32 in [false, true] {
            for paged in [false, true] {
                for user in [false, true] {
                    if real && (code32 || stack32 || paged || user) {
                        continue;
                    }
                    contexts.push(Context {
                        real,
                        code32,
                        stack32,
                        paged,
                        user,
                        a20_off: false,
                    });
                }
            }
        }
    }
    contexts
}

// Register MOV, memory MOV, POP, LSS DX/EDX, LSS SP/ESP.
fn instruction(form: u8, c: Context, wide: bool) -> Vec<u8> {
    let mut code = if wide != c.code32 && form >= 2 {
        vec![0x66]
    } else {
        vec![]
    };
    if form == 0 {
        return vec![0x8e, 0xd0];
    }
    if form == 2 {
        code.push(0x17);
        return code;
    }
    if form == 1 {
        code.push(0x8e);
    } else {
        code.extend([0x0f, 0xb2]);
    }
    code.push(if form == 4 { 0x20 } else { 0x10 } | if c.code32 { 5 } else { 6 });
    code.extend(if c.code32 {
        0x40u32.to_le_bytes().to_vec()
    } else {
        0x40u16.to_le_bytes().to_vec()
    });
    code
}
fn prepare(vm: &Vm, cpu: &mut Vcpu, c: Context, form: u8, wide: bool, selector: Option<u16>) {
    if c.real {
        cpu.cpu = CpuState::legacy_real_entry([0x100, 0x600, 0x500, 0x700, 0, 0]);
        cpu.cpu.rip = 0;
        cpu.cpu.gpr[4] = 0x1234_0f00;
    } else {
        segmented(
            vm,
            cpu,
            Env {
                code32: c.code32,
                stack32: c.stack32,
                ..ENV
            },
        );
        if !c.stack32 {
            cpu.cpu.gpr[4] |= 0x1234_0000;
        }
    }
    cpu.set_a20_enabled(!c.a20_off);
    cpu.cpu.flags.if_ = true;
    let sel = selector.unwrap_or(cpu.cpu.ss);
    cpu.cpu.gpr[0] = u64::from(sel);
    let data = u64::from(cpu.cpu.legacy.segments[SegmentId::Ds as usize].base);
    let sp = cpu.cpu.gpr[4] & if c.stack32 { 0xffff_ffff } else { 0xffff };
    let stack = u64::from(cpu.cpu.legacy.segments[SegmentId::Ss as usize].base) + sp;
    vm.write_bytes(stack, &u32::from(sel).to_le_bytes())
        .unwrap();
    vm.write_bytes(data + 0x40, &sel.to_le_bytes()).unwrap();
    if form >= 3 {
        vm.write_bytes(data + 0x40, &0xf00u32.to_le_bytes())
            .unwrap();
        vm.write_bytes(data + 0x40 + if wide { 4 } else { 2 }, &sel.to_le_bytes())
            .unwrap();
    }
}

fn matrix(real: bool) {
    for model in MODELS {
        for mut c in contexts(real) {
            for a20_off in [false, true] {
                c.a20_off = a20_off;
                for form in 0..5 {
                    for wide in [false, true] {
                        let mut code = instruction(form, c, wide);
                        code.extend([0x43, 0x90, 0xf4]);
                        for budget in 1..=5 {
                            let what =
                                format!("{model:?} {c:?} form={form} wide={wide} budget={budget}");
                            let (counts, _) = lockstep(
                                model,
                                &code,
                                Subject::Mode(MachineJitMode::Forced),
                                c.setup(),
                                7,
                                &|vm, cpu| prepare(vm, cpu, c, form, wide, None),
                                &mut |_| budget,
                                &what,
                            );
                            if budget > 1 {
                                assert!(counts.compiled_retired > 0, "{what}: {counts:?}");
                            }
                        }
                    }
                }
            }
        }
    }
}
#[test]
fn direct_ss_loads() {
    matrix(true);
}
#[test]
fn segmented_ss_loads() {
    matrix(false);
}

#[test]
fn selector_faults_commit_nothing() {
    // SDM Vol 2B §4.3 MOV/POP and Vol 2A §3.3 LSS: invalid SS =>
    // #GP(selector), not-present SS => #SS(selector); data loads use #NP.
    for model in MODELS {
        for c in contexts(false) {
            for form in 0..5 {
                for (sel, attr, vector) in [
                    (0, 0x93, 13),
                    (0xfff8, 0x93, 13),
                    (0x250, 0x91, 13),
                    (0x250, 0x9b, 13),
                    (0x250, 0x13, 12),
                ] {
                    let selector = sel | if c.user { 3 } else { 0 };
                    let mut code = instruction(form, c, c.code32);
                    code.push(0xf4);
                    let (counts, stop) = lockstep(
                        model,
                        &code,
                        Subject::Mode(MachineJitMode::Forced),
                        c.setup(),
                        7,
                        &|vm, cpu| {
                            prepare(vm, cpu, c, form, c.code32, Some(selector));
                            cpu.cpu.legacy.gdtr.limit = 0x257;
                            fixture::descriptor(
                                vm,
                                GDT + 0x250,
                                0x7000,
                                0xfff,
                                attr | if c.user { 0x60 } else { 0 },
                            );
                        },
                        &mut |_| 4,
                        &format!("{model:?} {c:?} form={form} sel={selector:x} attr={attr:x}"),
                    );
                    assert!(
                        matches!(stop, StepStop::Exit(Exit::Exception { vector: v, .. }) if v == vector),
                        "{stop:?}"
                    );
                    assert_eq!(counts.compiled_retired, 0);
                    assert!(counts.helper_defers > 0, "{counts:?}");
                }
            }
            let (_, stop) = lockstep(
                model,
                &[0x8e, 0xd8, 0xf4],
                Subject::Mode(MachineJitMode::Forced),
                c.setup(),
                7,
                &|vm, cpu| {
                    prepare(vm, cpu, c, 0, false, Some(0x250 | (u16::from(c.user) * 3)));
                    cpu.cpu.legacy.gdtr.limit = 0x257;
                    fixture::descriptor(
                        vm,
                        GDT + 0x250,
                        0x6000,
                        0xfff,
                        0x13 | if c.user { 0x60 } else { 0 },
                    );
                },
                &mut |_| 4,
                "not-present DS control",
            );
            assert!(matches!(
                stop,
                StepStop::Exit(Exit::Exception { vector: 11, .. })
            ));
        }
    }
}

#[test]
fn shadows_return_to_dispatch() {
    for model in MODELS {
        for c in contexts(true).into_iter().chain(contexts(false)) {
            for form in [0, 2, 3] {
                for event in 0..3 {
                    let mut code = vec![0x90];
                    code.extend(instruction(form, c, c.code32));
                    let next = if c.real { 0 } else { 0x100 } + code.len() as u64;
                    code.extend([0x43, 0x90, 0xf4]);
                    let (avm, mut a) = machine(
                        JitBackend::new(),
                        model,
                        &code,
                        Subject::Mode(MachineJitMode::Forced),
                        c.setup(),
                        7,
                    );
                    let (mut bvm, mut b) = machine(
                        JitBackend::new(),
                        model,
                        &code,
                        Subject::Mode(MachineJitMode::Off),
                        c.setup(),
                        7,
                    );
                    bvm.set_reference_mode_for_test(true);
                    for (vm, cpu) in [(&avm, &mut a), (&bvm, &mut b)] {
                        prepare(vm, cpu, c, form, c.code32, None);
                        // Warm descriptor/operand translations, then restart
                        // after the warm successor has consumed its hold.
                        let saved = cpu.cpu.clone();
                        cpu.run_steps(vm, 3, StepOptions::default()).unwrap();
                        cpu.cpu = saved;
                    }
                    let before = a.machine_jit_counters_for_test();
                    for step in 0..3 {
                        if step == 1 {
                            for cpu in [&mut a, &mut b] {
                                match event {
                                    0 => cpu.inject_irq(0x20),
                                    1 => cpu.raise_nmi().unwrap(),
                                    _ => cpu.cpu.rflags_system |= 0x100,
                                }
                            }
                            assert_eq!(
                                a.irq_ready(),
                                form == 3 && event != 1,
                                "MOV/POP SS holds IRQ"
                            );
                            assert_eq!(a.nmi_ready(), form == 3, "MOV/POP SS holds NMI");
                        }
                        let bx = a.cpu.gpr[3];
                        let ar = a
                            .run_steps(&avm, if step == 0 { 2 } else { 1 }, StepOptions::default())
                            .unwrap();
                        let br = b
                            .run_steps(&bvm, if step == 0 { 2 } else { 1 }, StepOptions::default())
                            .unwrap();
                        let what = format!("{model:?} {c:?} form={form} event={event} step={step}");
                        assert_eq!(format!("{ar:?}"), format!("{br:?}"), "{what}");
                        same(&a, &b, &what);
                        same_memory(&avm, &bvm, &[(0, 0x9000)], &what);
                        if step == 0 {
                            assert_eq!(a.cpu.rip, next, "{what}");
                            assert_eq!(
                                a.machine_jit_counters_for_test().compiled_retired
                                    - before.compiled_retired,
                                2,
                                "{what}"
                            );
                        }
                        if step == 1 && form != 3 {
                            assert_eq!(
                                a.cpu.gpr[3] as u16,
                                (bx as u16).wrapping_add(1),
                                "held INC completes: {what}"
                            );
                            assert_eq!(
                                a.machine_jit_counters_for_test().refusals
                                    [if event == 2 { 5 } else { 6 }]
                                    - before.refusals[if event == 2 { 5 } else { 6 }],
                                1,
                                "held INC is interpreted: {what}"
                            );
                        }
                        if !matches!(ar.stop(), StepStop::Exit(Exit::BudgetExhausted)) {
                            break;
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn ss_units_retire_in_every_tier() {
    // MOV AX,SS; MOV SS,AX; NOP; PUSH SS; POP SS; NOP; INC BX; JMP.
    let code = [
        0x8c, 0xd0, 0x8e, 0xd0, 0x90, 0x16, 0x17, 0x90, 0x43, 0xeb, 0xf5,
    ];
    for model in MODELS {
        for c in [
            Context {
                real: true,
                ..Context::default()
            },
            Context::default(),
            Context {
                paged: true,
                user: true,
                ..Context::default()
            },
        ] {
            for subject in [
                Subject::Mode(MachineJitMode::Forced),
                Subject::Mode(MachineJitMode::Delayed(2)),
                Subject::Background(2),
            ] {
                let (avm, mut a) = machine(JitBackend::new(), model, &code, subject, c.setup(), 7);
                let (mut bvm, mut b) = machine(
                    JitBackend::new(),
                    model,
                    &code,
                    Subject::Mode(MachineJitMode::Off),
                    c.setup(),
                    7,
                );
                bvm.set_reference_mode_for_test(true);
                for (vm, cpu) in [(&avm, &mut a), (&bvm, &mut b)] {
                    prepare(vm, cpu, c, 0, false, None);
                }
                let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
                loop {
                    let before = a.machine_jit_counters_for_test();
                    let ar = a.run_steps(&avm, 800, StepOptions::default()).unwrap();
                    let br = b.run_steps(&bvm, 800, StepOptions::default()).unwrap();
                    assert_eq!(format!("{ar:?}"), format!("{br:?}"));
                    same(&a, &b, "SS tier coverage");
                    same_memory(&avm, &bvm, &[(0, 0x9000)], "SS tier coverage");
                    let after = a.machine_jit_counters_for_test();
                    if after.compiled_retired - before.compiled_retired >= 600
                        && after.helper_defers == before.helper_defers
                    {
                        break;
                    }
                    assert!(
                        std::time::Instant::now() < deadline,
                        "{model:?} {c:?} {subject:?}: {after:?}"
                    );
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
            }
        }
    }
}

// A same-selector reload can still change every cached stack proof.
fn compiled_changed_image(model: x86jit_core::CpuModel, c: Context, form: u8, flip_stack: bool) {
    let mut code = vec![0x90];
    code.extend(instruction(form, c, c.code32));
    code.extend([0x90, 0x53, 0xf4]); // held NOP; PUSH BX/EBX; HLT
    let (avm, mut a) = machine(
        JitBackend::new(),
        model,
        &code,
        Subject::Mode(MachineJitMode::Forced),
        c.setup(),
        7,
    );
    let (mut bvm, mut b) = machine(
        JitBackend::new(),
        model,
        &code,
        Subject::Mode(MachineJitMode::Off),
        c.setup(),
        7,
    );
    bvm.set_reference_mode_for_test(true);
    for (vm, cpu) in [(&avm, &mut a), (&bvm, &mut b)] {
        prepare(vm, cpu, c, form, c.code32, None);
        cpu.cpu.gpr[4] = 0xf00;
        let saved = cpu.cpu.clone();
        // Warm the descriptor without changing its cache, consume the hold,
        // and restart. The selector's descriptor now names a different image.
        cpu.run_steps(vm, 3, StepOptions::default()).unwrap();
        cpu.cpu = saved;
        // SDM Vol 3A §§3.4.3, 3.4.5: a reload refreshes the hidden cache.
        fixture::descriptor(
            vm,
            GDT + u64::from(cpu.cpu.ss & !7),
            0x7100,
            0xfff,
            0x93 | if c.user { 0x60 } else { 0 } | if c.stack32 != flip_stack { 0x4000 } else { 0 },
        );
    }
    let before = a.machine_jit_counters_for_test().compiled_retired;
    let what = format!("compiled changed SS {model:?} {c:?} form={form} flip={flip_stack}");
    let mut after_ss = None;
    for budget in [2, 3] {
        let ar = a.run_steps(&avm, budget, StepOptions::default()).unwrap();
        let br = b.run_steps(&bvm, budget, StepOptions::default()).unwrap();
        assert_eq!(format!("{ar:?}"), format!("{br:?}"), "{what}");
        same(&a, &b, &what);
        same_memory(&avm, &bvm, &[(0, 0x9000)], &what);
        let compiled = a.machine_jit_counters_for_test().compiled_retired - before;
        if budget == 2 {
            assert_eq!(compiled, 2, "SS completion is compiled: {what}");
            after_ss = Some((a.cpu.clone(), b.cpu.clone()));
        }
    }
    // The first stack access may need a paging walk. Repeat its warmed unit,
    // after the hold has been consumed, under the reselected SS image.
    let (acpu, bcpu) = after_ss.unwrap();
    a.cpu = acpu;
    b.cpu = bcpu;
    for cpu in [&mut a, &mut b] {
        cpu.cpu.rip = 0x100 + code.len() as u64 - 2;
    }
    let before = a.machine_jit_counters_for_test().compiled_retired;
    let ar = a.run_steps(&avm, 2, StepOptions::default()).unwrap();
    let br = b.run_steps(&bvm, 2, StepOptions::default()).unwrap();
    assert_eq!(format!("{ar:?}"), format!("{br:?}"), "{what}");
    same(&a, &b, &what);
    same_memory(&avm, &bvm, &[(0, 0x9000)], &what);
    assert!(
        a.machine_jit_counters_for_test().compiled_retired > before,
        "new-image PUSH is compiled: {what}"
    );
}

#[test]
fn changed_ss_context_and_faulting_operands() {
    for model in MODELS {
        for c in contexts(false) {
            for form in 0..5 {
                for flip_stack in [false, true] {
                    compiled_changed_image(model, c, form, flip_stack);
                }
                let mut code = instruction(form, c, c.code32);
                code.extend([0x43, 0x90, 0xf4]);
                for budget in 1..=5 {
                    lockstep(
                        model,
                        &code,
                        Subject::Mode(MachineJitMode::Forced),
                        c.setup(),
                        7,
                        &|vm, cpu| {
                            prepare(
                                vm,
                                cpu,
                                c,
                                form,
                                c.code32,
                                Some(0x250 | (u16::from(c.user) * 3)),
                            );
                            cpu.cpu.legacy.gdtr.limit = 0x257;
                            fixture::descriptor(
                                vm,
                                GDT + 0x250,
                                0x7100,
                                0xfff,
                                0x93 | if c.user { 0x60 } else { 0 }
                                    | if c.stack32 { 0 } else { 0x4000 },
                            );
                        },
                        &mut |_| budget,
                        &format!("changed SS {model:?} {c:?} form={form} budget={budget}"),
                    );
                }
                if form == 0 {
                    continue;
                }
                let (_, stop) = lockstep(
                    model,
                    &code,
                    Subject::Mode(MachineJitMode::Forced),
                    c.setup(),
                    7,
                    &|vm, cpu| {
                        prepare(vm, cpu, c, form, c.code32, None);
                        // SDM Vol 3A §6.3: the complete operand must fit.
                        if form == 2 {
                            cpu.cpu.legacy.segments[SegmentId::Ss as usize].limit = 0xf00;
                        } else {
                            cpu.cpu.legacy.segments[SegmentId::Ds as usize].limit = 0x40;
                        }
                    },
                    &mut |_| 4,
                    "SS source operand bound",
                );
                assert!(matches!(
                    stop,
                    StepStop::Exit(Exit::Exception {
                        vector: 12 | 13,
                        ..
                    })
                ));
            }
        }
        for a20_off in [false, true] {
            for form in [1, 2, 3] {
                let c = Context {
                    real: true,
                    a20_off,
                    ..Context::default()
                };
                let mut code = instruction(form, c, true);
                code.extend([0x43, 0xf4]);
                lockstep(
                    model,
                    &code,
                    Subject::Mode(MachineJitMode::Forced),
                    c.setup(),
                    7,
                    &|vm, cpu| {
                        prepare(vm, cpu, c, form, true, None);
                        // SDM Vol 3B §23.1.1: paragraph addressing; the bus
                        // model applies A20 to each transfer (spec.md §17.10).
                        let seg = if form == 2 {
                            SegmentId::Ss
                        } else {
                            SegmentId::Ds
                        };
                        let sel = if form == 2 { 0x710 } else { 0x700 };
                        let base = 0xffff0;
                        if form == 2 {
                            cpu.cpu.ss = 0xffff;
                            cpu.cpu.gpr[4] = 0x20;
                        } else {
                            cpu.cpu.ds = 0xffff;
                        }
                        cpu.cpu.legacy.segments[seg as usize].base = base;
                        let at = (u64::from(base) + if form == 2 { 0x20 } else { 0x40 })
                            & if a20_off { 0xfffff } else { u64::MAX };
                        if form == 3 {
                            vm.write_bytes(at, &0xf00u32.to_le_bytes()).unwrap();
                            vm.write_bytes(at + 4, &u16::to_le_bytes(sel)).unwrap();
                        } else {
                            vm.write_bytes(at, &u16::to_le_bytes(sel)).unwrap();
                        }
                    },
                    &mut |call| 1 + call as u64 % 5,
                    "SS loads across A20",
                );
            }
        }
    }
}
