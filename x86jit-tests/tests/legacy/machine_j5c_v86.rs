//! Decision-34 §§2–7: paged V86 blocks and IOPL-3 flag singletons.
//! SDM Vol 3B §§23.2, 23.2.7; 80386 PRM §15.1.2: live paragraphs,
//! fixed 64 KiB bounds and valid V86 caches. Every slice compares the full
//! state, retired count, stop, TLB and RAM including paging A/D writes.
use super::machine_j1_lockstep::{machine, same, same_memory, Subject, MODELS, SPANS};
use super::machine_j34_paged::PAGED_USER;
use iced_x86::code_asm::*;
use x86jit_core::{
    CpuModel, Exit, MachineJitMode, SegmentCache, SegmentId, StepOptions, StepStop, Vcpu, Vm,
};
use x86jit_cranelift::JitBackend;

type Pair = [(Vm, Vcpu); 2];
const SUBJECTS: [Subject; 3] = [
    Subject::Mode(MachineJitMode::Forced),
    Subject::Mode(MachineJitMode::Delayed(2)),
    Subject::Background(2),
];

fn at(ip: u64, build: impl FnOnce(&mut CodeAssembler)) -> Vec<u8> {
    let mut a = CodeAssembler::new(16).unwrap();
    build(&mut a);
    a.assemble(ip).unwrap()
}

fn segment(cpu: &mut Vcpu, id: SegmentId, selector: u16) {
    match id {
        SegmentId::Cs => cpu.cpu.cs = selector,
        SegmentId::Ds => cpu.cpu.ds = selector,
        SegmentId::Es => cpu.cpu.es = selector,
        SegmentId::Ss => cpu.cpu.ss = selector,
        SegmentId::Fs => cpu.cpu.fs = selector,
        SegmentId::Gs => cpu.cpu.gs = selector,
    }
    cpu.cpu.legacy.segments[id as usize] = SegmentCache {
        base: u32::from(selector) << 4,
        limit: 0xffff,
        attributes: if id == SegmentId::Cs { 0x9b } else { 0x93 },
        ..Default::default()
    };
}

fn pair(model: CpuModel, subject: Subject, code: &[u8], iopl: u64) -> Pair {
    [subject, Subject::Mode(MachineJitMode::Off)].map(|mode| {
        let (vm, mut cpu) = machine(JitBackend::new(), model, code, mode, PAGED_USER, 7);
        for (id, selector) in [
            (SegmentId::Cs, 0x100),
            (SegmentId::Ds, 0x600),
            (SegmentId::Es, 0x700),
            (SegmentId::Ss, 0x800),
            (SegmentId::Fs, 0x600),
            (SegmentId::Gs, 0x700),
        ] {
            segment(&mut cpu, id, selector);
        }
        cpu.cpu.rflags_system = (1 << 17) | (iopl << 12);
        cpu.cpu.rip = 0;
        cpu.cpu.gpr[4] = 0x1234_0800;
        (vm, cpu)
    })
}

fn step(ms: &mut Pair, budget: u64) -> StepStop {
    let results = ms
        .each_mut()
        .map(|(vm, cpu)| cpu.run_steps(vm, budget, StepOptions::default()).unwrap());
    assert_eq!(format!("{:?}", results[0]), format!("{:?}", results[1]));
    same(&ms[0].1, &ms[1].1, "paged V86 slice");
    same_memory(&ms[0].0, &ms[1].0, &SPANS, "paged V86 RAM and A/D");
    results.into_iter().next().unwrap().into_stop()
}

#[test]
fn ordinary_forms_and_inline_loads_at_every_budget() {
    let code = at(0, |a| {
        let mut top = a.create_label();
        let mut sub = a.create_label();
        a.set_label(&mut top).unwrap();
        a.mov(ax, 0x600u32).unwrap();
        a.mov(ds, ax).unwrap();
        a.push(ds).unwrap();
        a.pop(es).unwrap();
        a.mov(fs, ax).unwrap();
        a.mov(gs, ax).unwrap();
        a.mov(si, 0x100u32).unwrap();
        a.mov(di, 0x102u32).unwrap();
        a.mov(bx, 0x104u32).unwrap();
        a.mov(bp, 0x106u32).unwrap();
        a.mov(ax, word_ptr(si)).unwrap();
        a.add(word_ptr(di).es(), ax).unwrap();
        a.adc(byte_ptr(bx).fs(), al).unwrap();
        a.sbb(dword_ptr(0x108).gs(), eax).unwrap();
        a.xor(word_ptr(bp).ss(), ax).unwrap();
        a.mov(dx, word_ptr(0).cs()).unwrap();
        a.mov(edx, dword_ptr(esi)).unwrap();
        a.push(eax).unwrap();
        a.pop(edx).unwrap();
        a.call(sub).unwrap();
        a.jmp(top).unwrap();
        a.set_label(&mut sub).unwrap();
        a.push(bp).unwrap();
        a.mov(bp, sp).unwrap();
        a.ror(ax, 3).unwrap();
        a.shl(eax, 1).unwrap();
        a.pop(bp).unwrap();
        a.ret().unwrap();
    });
    for model in MODELS {
        for subject in SUBJECTS {
            for iopl in [0, 3] {
                let mut ms = pair(model, subject, &code, iopl);
                ms[0].1.cpu.gpr[6] = 0x100;
                ms[1].1.cpu.gpr[6] = 0x100;
                for budget in 1..=64 {
                    assert!(matches!(
                        step(&mut ms, budget),
                        StepStop::Exit(Exit::BudgetExhausted)
                    ));
                }
                // A publication may initially cover only blocks without loads.
                // Wait for a chain after a load, rather than a fixed delay.
                let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
                loop {
                    step(&mut ms, 4096);
                    let c = ms[0].1.machine_jit_counters_for_test();
                    if c.entries > 0 && c.compiled_retired > 0 && c.chained_loads > 0 {
                        break;
                    }
                    assert!(
                        matches!(subject, Subject::Background(_))
                            && std::time::Instant::now() < deadline,
                        "{model:?} {subject:?}: no compiled load continuation: {c:?}"
                    );
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
            }
        }
    }
}

#[test]
fn natural_flag_singletons_compile_without_page_end_placement() {
    let cases: [(&str, &[u8]); 8] = [
        ("plain", &[0x40, 0x43, 0x41, 0x42, 0x46, 0xeb, 0xf9]),
        ("cli", &[0x40, 0xfa, 0x43, 0xfa, 0x41, 0xeb, 0xf9]),
        ("sti", &[0x40, 0xfb, 0x43, 0xfb, 0x41, 0xeb, 0xf9]),
        ("pushf-mid", &[0x40, 0x9c, 0x5b, 0x41, 0x42, 0xeb, 0xf9]),
        ("pushf-first", &[0x9c, 0x5b, 0x40, 0x41, 0x42, 0xeb, 0xf9]),
        ("popf-first", &[0x9d, 0x40, 0x9c, 0x43, 0x41, 0xeb, 0xf9]),
        ("popf-mid", &[0x40, 0x9c, 0x9d, 0x43, 0x41, 0xeb, 0xf9]),
        (
            "pushfd-popfd",
            &[0x40, 0x66, 0x9c, 0x66, 0x9d, 0x43, 0x41, 0xeb, 0xf7],
        ),
    ];
    for model in MODELS {
        for subject in SUBJECTS {
            for (name, code) in cases {
                let mut ms = pair(model, subject, code, 3);
                for (vm, _) in &ms {
                    vm.write_bytes(0x8800, &0x3002u32.to_le_bytes()).unwrap();
                }
                for budget in 1..=32 {
                    assert!(matches!(
                        step(&mut ms, budget),
                        StepStop::Exit(Exit::BudgetExhausted)
                    ));
                }
                // Require the sensitive units themselves to publish, not just
                // an ordinary prefix.
                let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
                loop {
                    let before = ms[0].1.machine_jit_counters_for_test();
                    assert!(matches!(
                        step(&mut ms, 20_000),
                        StepStop::Exit(Exit::BudgetExhausted)
                    ));
                    let after = ms[0].1.machine_jit_counters_for_test();
                    let retired = after.compiled_retired - before.compiled_retired;
                    if retired >= 19_990 {
                        assert_eq!(after.helper_defers, before.helper_defers);
                        assert_eq!(after.unconditional_defers, before.unconditional_defers);
                        eprintln!(
                            "{model:?} {subject:?} {name}: compiled={retired}, entries={}",
                            after.entries - before.entries
                        );
                        break;
                    }
                    assert!(
                        matches!(subject, Subject::Background(_))
                            && std::time::Instant::now() < deadline,
                        "{model:?} {subject:?} {name}: compiled only {retired}/20000"
                    );
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
                if name != "plain" {
                    let mut denied = pair(model, subject, code, 0);
                    for (_, cpu) in &mut denied {
                        segment(cpu, SegmentId::Ss, 0x3000);
                        cpu.cpu.legacy.cr2 = 0x12345;
                    }
                    assert!(matches!(
                        step(&mut denied, 20),
                        StepStop::Exit(Exit::Exception { vector: 13, .. })
                    ));
                    assert_eq!(denied[0].1.cpu.legacy.cr2, 0x12345);
                    assert!(
                        denied[0].1.machine_jit_counters_for_test().compiled_retired
                            <= u64::from(code[0] == 0x40)
                    );
                }
            }
        }
    }
}

#[test]
fn flag_images_privilege_order_and_stack_wrap() {
    // Keep page-end coverage as well as the natural singleton boundaries.
    let mut code = vec![0xf4; 0x6010];
    let pieces = [
        (
            0,
            at(0, |a| {
                a.jmp(0xfffu64).unwrap();
            }),
        ),
        (0xfff, vec![0x9c]),
        (
            0x1000,
            at(0x1000, |a| {
                a.pop(ax).unwrap();
                a.push(ax).unwrap();
                a.jmp(0x1fffu64).unwrap();
            }),
        ),
        (0x1fff, vec![0x9d]),
        (
            0x2000,
            at(0x2000, |a| {
                a.jmp(0x2ffeu64).unwrap();
            }),
        ),
        (0x2ffe, vec![0x66, 0x9c]),
        (
            0x3000,
            at(0x3000, |a| {
                a.pop(eax).unwrap();
                a.push(eax).unwrap();
                a.jmp(0x3ffeu64).unwrap();
            }),
        ),
        (0x3ffe, vec![0x66, 0x9d]),
        (
            0x4000,
            at(0x4000, |a| {
                a.jmp(0x4fffu64).unwrap();
            }),
        ),
        (0x4fff, vec![0xfa]),
        (
            0x5000,
            at(0x5000, |a| {
                a.inc(bx).unwrap();
                a.jmp(0x5fffu64).unwrap();
            }),
        ),
        (0x5fff, vec![0xfb]),
        (
            0x6000,
            at(0x6000, |a| {
                a.inc(dx).unwrap();
                a.jmp(0u64).unwrap();
            }),
        ),
    ];
    for (ip, bytes) in pieces {
        code[ip..ip + bytes.len()].copy_from_slice(&bytes);
    }
    for model in MODELS {
        for subject in SUBJECTS {
            for stack in [0u64, 2, 0xfffe, 0x800] {
                let mut ms = pair(model, subject, &[0x90], 3);
                for (vm, cpu) in &mut ms {
                    segment(cpu, SegmentId::Cs, 0x2000);
                    vm.write_bytes(0x20000, &code).unwrap();
                    cpu.cpu.gpr[4] = 0xdead_0000 | stack;
                }
                for budget in 1..=32 {
                    step(&mut ms, budget);
                }
                step(&mut ms, 4096);
                if matches!(subject, Subject::Mode(MachineJitMode::Forced)) {
                    assert!(ms[0].1.machine_jit_counters_for_test().compiled_retired > 0);
                }
            }
        }
        // A denied flag instruction faults before a missing stack page.
        for bytes in [
            &[0xfa][..],
            &[0xfb],
            &[0x9c],
            &[0x9d],
            &[0x66, 0x9c],
            &[0x66, 0x9d],
        ] {
            let mut ms = pair(model, Subject::Mode(MachineJitMode::Forced), bytes, 0);
            for (_, cpu) in &mut ms {
                segment(cpu, SegmentId::Ss, 0x3000);
                cpu.cpu.gpr[4] = 2;
                cpu.cpu.legacy.cr2 = 0x12345;
            }
            assert!(
                matches!(step(&mut ms, 8), StepStop::Exit(Exit::Exception { vector: 13, ref metadata, .. }) if matches!(metadata.as_ref().unwrap().error_code(), x86jit_core::ErrorCode::Bits { value: 0, .. }))
            );
            assert_eq!(ms[0].1.cpu.legacy.cr2, 0x12345);
            assert_eq!(ms[0].1.machine_jit_counters_for_test().entries, 0);
        }
    }
}

#[test]
fn whole_operand_limits_and_user_paging_rights() {
    for model in MODELS {
        for (selector, offset, write, vector, error) in [
            (0x600u16, 0xffffu32, false, 13, 0),
            (0x600, 0x10000, true, 13, 0),
            (0x3000, 0, false, 14, 4),
            (0x3100, 0, false, 14, 5),
            (0x3200, 0, true, 14, 7),
            (0x3300, 0, true, 14, 7),
        ] {
            let code = at(0, |a| {
                a.inc(bx).unwrap();
                a.mov(esi, offset).unwrap();
                if write {
                    a.mov(dword_ptr(esi), eax).unwrap();
                } else {
                    a.mov(eax, dword_ptr(esi)).unwrap();
                }
                a.hlt().unwrap();
            });
            for budget in 1..=4 {
                let mut ms = pair(model, Subject::Mode(MachineJitMode::Forced), &code, 3);
                for (_, cpu) in &mut ms {
                    segment(cpu, SegmentId::Ds, selector);
                }
                let mut stop = step(&mut ms, budget);
                if matches!(stop, StepStop::Exit(Exit::BudgetExhausted)) {
                    stop = step(&mut ms, 8);
                }
                assert!(
                    matches!(stop, StepStop::Exit(Exit::Exception { vector: v, ref metadata, .. }) if v == vector && matches!(metadata.as_ref().unwrap().error_code(), x86jit_core::ErrorCode::Bits { value, .. } if value == error)),
                    "{stop:?}"
                );
                assert!(ms[0].1.machine_jit_counters_for_test().entries > 0 || budget == 1);
                if vector == 14 {
                    assert_eq!(ms[0].1.cpu.legacy.cr2, (u32::from(selector) << 4) + offset);
                }
            }
        }
    }
}

#[test]
fn every_selector_and_shared_unit_reads_live_paragraphs() {
    let code = at(0, |a| {
        a.mov(ds, ax).unwrap();
        a.mov(dx, ds).unwrap();
        a.add(ebx, edx).unwrap();
        a.inc(ax).unwrap();
        a.jmp(0u64).unwrap();
    });
    for model in MODELS {
        let mut ms = pair(model, Subject::Mode(MachineJitMode::Forced), &code, 0);
        for (_, cpu) in &mut ms {
            cpu.cpu.gpr[0] = 0xabcd_0000;
            cpu.cpu.gpr[1] = 0;
            cpu.cpu.gpr[2] = 0;
            cpu.cpu.gpr[3] = 0;
        }
        // Run every selector through the inline load, including 0000h and
        // FFFFh, and preserve the high halves of the 16-bit destinations.
        for _ in 0..80 {
            step(&mut ms, 4096);
        }
        assert_eq!(ms[0].1.cpu.gpr[0], 0xabcd_0000);
        assert_eq!(ms[0].1.cpu.gpr[3], 0x7fff_8000);
        assert!(ms[0].1.machine_jit_counters_for_test().compiled_retired > 300_000);
    }
}

#[test]
fn cross_page_chains_revalidate_frames_and_observe_writes() {
    let code = at(0, |a| {
        a.inc(ax).unwrap();
        a.call(0xb000u64).unwrap();
        a.jmp(0u64).unwrap();
    });
    let target = at(0xb000, |a| {
        a.inc(bx).unwrap();
        a.ret().unwrap();
    });
    let alternate = at(0xb000, |a| {
        a.inc(dx).unwrap();
        a.ret().unwrap();
    });
    for model in MODELS {
        let mut ms = pair(model, Subject::Mode(MachineJitMode::Forced), &code, 0);
        for (vm, _) in &ms {
            vm.write_bytes(0xc000, &target).unwrap();
            vm.write_bytes(0xd000, &alternate).unwrap();
        }
        step(&mut ms, 1024);
        for budget in 1..=64 {
            step(&mut ms, budget);
        }
        assert!(ms[0].1.machine_jit_counters_for_test().cross_page_follows > 100);
        // 80386 PRM §5.2.4: an edit alone keeps the existing translation.
        for (vm, _) in &ms {
            vm.write_bytes(0x4030, &0xd007u32.to_le_bytes()).unwrap();
        }
        step(&mut ms, 128);
        // CR3 selects an alternate frame while the return predictions and
        // compiled link slots still contain the original target.
        for (vm, cpu) in &mut ms {
            let mut table = vec![0; 4096];
            vm.read_bytes(0x4000, &mut table).unwrap();
            vm.write_bytes(0x2b000, &table).unwrap();
            vm.write_bytes(0x2a000, &0x2b007u32.to_le_bytes()).unwrap();
            cpu.cpu.legacy.cr3 = 0x2a000;
        }
        // Fetch the new target first, keeping the source's retained edge
        // pointed at its old descriptor. A data-only TLB entry is insufficient.
        for (_, cpu) in &mut ms {
            cpu.cpu.rip = 0xb000;
        }
        step(&mut ms, 1);
        for (_, cpu) in &mut ms {
            cpu.cpu.rip = 0;
        }
        for budget in 1..=32 {
            step(&mut ms, budget);
        }
        // Host-side code publication uses the same physical invalidation
        // path as an in-process device write.
        for (vm, _) in &ms {
            vm.write_bytes(0xd000, &target).unwrap();
        }
        step(&mut ms, 256);
    }
}

#[derive(Default)]
struct PatchDevice<'a> {
    calls: Vec<String>,
    patch: Option<u64>,
    writer: Option<(
        &'a std::sync::mpsc::Sender<u8>,
        &'a std::sync::mpsc::Receiver<()>,
    )>,
}

impl x86jit_core::DeviceIo for PatchDevice<'_> {
    fn access(
        &mut self,
        request: &x86jit_core::DeviceRequest,
        context: &mut x86jit_core::DeviceContext<'_>,
    ) -> x86jit_core::DeviceResult {
        self.calls.push(format!("{request:?}"));
        if let Some(patch) = self.patch {
            let byte = if self.calls.len().is_multiple_of(2) {
                0x43
            } else {
                0x42
            };
            if let Some((send, done)) = self.writer {
                send.send(byte).unwrap();
                done.recv_timeout(std::time::Duration::from_secs(10))
                    .unwrap();
            } else {
                context.write_ram(patch, &[byte]).unwrap();
            }
        }
        x86jit_core::DeviceResult::Handled(0)
    }
}

#[test]
fn self_alias_device_and_second_vcpu_smc_keep_device_positions() {
    use x86jit_core::DeviceRange;
    for model in MODELS {
        for writer in 0..3 {
            let code = at(0, |a| {
                a.inc(ax).unwrap();
                a.mov(si, ds).unwrap();
                a.mov(ds, si).unwrap();
                a.jmp(0xb000u64).unwrap();
            });
            let target = at(0xb000, |a| {
                a.inc(bx).unwrap();
                a.mov(dx, word_ptr(0x9000)).unwrap();
                if writer == 0 {
                    // DS=0: a second mapping of the source frame.
                    a.xor(byte_ptr(0).gs(), 2).unwrap();
                }
                a.jmp(0u64).unwrap();
            });
            let mut ms = pair(model, Subject::Mode(MachineJitMode::Forced), &code, 0);
            let mut transcripts = Vec::new();
            for (index, (vm, cpu)) in ms.iter_mut().enumerate() {
                segment(cpu, SegmentId::Ds, 0);
                segment(cpu, SegmentId::Gs, 0x5000);
                vm.write_bytes(0xc000, &target).unwrap();
                vm.register_device_range(DeviceRange::Mmio(0x9000..0x9004))
                    .unwrap();
                let mut handler = PatchDevice::default();
                // Warm the units before enabling code writes.
                let warm = cpu
                    .run_steps_with_devices(vm, 256, StepOptions::default(), Some(&mut handler))
                    .unwrap();
                assert!(matches!(warm.stop(), StepStop::Exit(Exit::BudgetExhausted)));
                if index == 0 {
                    assert!(cpu.machine_jit_counters_for_test().entries > 0);
                    if writer != 0 {
                        assert!(cpu.machine_jit_counters_for_test().chained_loads > 0);
                    }
                }
                if writer != 0 {
                    handler.patch = Some(0x1000);
                }
                // The second vCPU writes from V86 too. Its terminal OUT
                // stays interpreted and hands control back after the store.
                let other_code = at(0xd000, |a| {
                    a.mov(byte_ptr(0x1000), al).unwrap();
                    a.out(0x80, al).unwrap();
                });
                vm.write_bytes(0xe000, &other_code).unwrap();
                let mut other = vm.new_vcpu();
                other.cpu = cpu.cpu.clone();
                let (send, receive) = std::sync::mpsc::channel();
                let (done, completed) = std::sync::mpsc::channel();
                std::thread::scope(|scope| {
                    if writer == 2 {
                        let shared: &Vm = vm;
                        scope.spawn(move || {
                            while let Ok(byte) =
                                receive.recv_timeout(std::time::Duration::from_secs(10))
                            {
                                if byte == 0 {
                                    break;
                                }
                                other.cpu.rip = 0xd000;
                                other.cpu.gpr[0] = u64::from(byte);
                                // The OUT's denied bitmap is a #GP handoff.
                                let run =
                                    other.run_steps(shared, 8, StepOptions::default()).unwrap();
                                assert!(matches!(
                                    run.stop(),
                                    StepStop::Exit(Exit::Exception { vector: 13, .. })
                                ));
                                done.send(()).unwrap();
                            }
                        });
                        handler.writer = Some((&send, &completed));
                    }
                    for budget in 1..=64 {
                        let run = cpu
                            .run_steps_with_devices(
                                vm,
                                budget,
                                StepOptions::default(),
                                Some(&mut handler),
                            )
                            .unwrap();
                        assert!(matches!(run.stop(), StepStop::Exit(Exit::BudgetExhausted)));
                    }
                    handler.writer = None;
                    if writer == 2 {
                        send.send(0).unwrap();
                    }
                });
                transcripts.push(handler.calls);
            }
            same(&ms[0].1, &ms[1].1, "V86 SMC and device positions");
            same_memory(&ms[0].0, &ms[1].0, &SPANS, "V86 SMC RAM");
            assert_eq!(transcripts[0], transcripts[1]);
        }
    }
}

#[test]
fn a_retained_chain_checks_live_iopl_before_changing_if() {
    let code = at(0, |a| {
        a.inc(ax).unwrap();
        a.jmp(0xfffu64).unwrap();
    });
    for model in MODELS {
        let mut ms = pair(model, Subject::Mode(MachineJitMode::Forced), &code, 3);
        for (vm, cpu) in &mut ms {
            segment(cpu, SegmentId::Cs, 0x2000);
            vm.write_bytes(0x20000, &code).unwrap();
            vm.write_bytes(0x20fff, &[0xfa]).unwrap();
            vm.write_bytes(
                0x21000,
                &at(0x1000, |a| {
                    a.jmp(0u64).unwrap();
                }),
            )
            .unwrap();
        }
        step(&mut ms, 128);
        for (_, cpu) in &mut ms {
            cpu.cpu.rip = 0;
            cpu.cpu.rflags_system &= !0x3000;
            cpu.cpu.flags.if_ = true;
        }
        assert!(matches!(
            step(&mut ms, 64),
            StepStop::Exit(Exit::Exception { vector: 13, .. })
        ));
        assert!(ms[0].1.cpu.flags.if_);
    }
}

#[test]
fn user_operands_cannot_use_a_cached_supervisor_tag() {
    for model in MODELS {
        let code = at(0, |a| {
            a.inc(bx).unwrap();
            a.mov(ax, word_ptr(0)).unwrap();
            a.jmp(0u64).unwrap();
        });
        let mut ms = pair(model, Subject::Mode(MachineJitMode::Forced), &code, 0);
        let mut a = CodeAssembler::new(32).unwrap();
        a.mov(eax, dword_ptr(0x31000)).unwrap();
        a.jmp(0x20000u64).unwrap();
        let warm = a.assemble(0x20000).unwrap();
        for (vm, cpu) in &mut ms {
            let saved = cpu.cpu.clone();
            vm.write_bytes(0x20000, &warm).unwrap();
            for (i, cache) in cpu.cpu.legacy.segments.iter_mut().enumerate() {
                cache.base = 0;
                cache.limit = u32::MAX;
                cache.attributes = if i == 0 { 0x409b } else { 0x4093 };
            }
            cpu.cpu.legacy.cpl = 0;
            cpu.cpu.rflags_system = 0;
            cpu.cpu.rip = 0x20000;
            cpu.run_steps(vm, 128, StepOptions::default()).unwrap();
            cpu.cpu = saved;
            segment(cpu, SegmentId::Ds, 0x3100);
        }
        assert!(matches!(
            step(&mut ms, 64),
            StepStop::Exit(Exit::Exception { vector: 14, .. })
        ));
        assert_eq!(ms[0].1.cpu.legacy.cr2, 0x31000);
    }
}

#[test]
fn ordinary_families_with_operand_and_address_overrides() {
    use iced_x86::{BlockEncoder, BlockEncoderOptions, Decoder, DecoderOptions, InstructionBlock};
    for model in MODELS {
        for (name, code) in super::machine_j1_lockstep::families(model) {
            if name == "call-ret" {
                continue;
            } // Fixed external targets have their own witness.
            let instructions: Vec<_> = Decoder::with_ip(32, &code, 0x1000, DecoderOptions::NONE)
                .into_iter()
                .collect();
            let code = BlockEncoder::encode(
                16,
                InstructionBlock::new(&instructions, 0),
                BlockEncoderOptions::NONE,
            )
            .unwrap()
            .code_buffer;
            for subject in SUBJECTS {
                let mut ms = pair(model, subject, &code, 0);
                for budget in 1..=32 {
                    if !matches!(step(&mut ms, budget), StepStop::Exit(Exit::BudgetExhausted)) {
                        break;
                    }
                }
                if matches!(subject, Subject::Mode(MachineJitMode::Forced)) {
                    assert!(
                        ms[0].1.machine_jit_counters_for_test().compiled_retired > 0,
                        "{name}"
                    );
                }
            }
        }
    }
}

#[test]
fn flag_images_use_the_v86_stack_and_preserve_iopl_and_vm() {
    // SDM Vol 2B §4.3 PUSHF/POPF; Vol 3B §23.2.7: VM is clear in
    // the pushed image and IOPL cannot be changed by V86 POPF.
    for model in MODELS {
        for (code, size) in [(&[0x9c][..], 2usize), (&[0x66, 0x9c][..], 4)] {
            let mut bytes = code.to_vec();
            bytes.push(0xf4);
            let mut ms = pair(model, Subject::Mode(MachineJitMode::Forced), &bytes, 3);
            for (_, cpu) in &mut ms {
                cpu.cpu.flags = x86jit_core::Flags {
                    cf: true,
                    df: true,
                    if_: true,
                    ..Default::default()
                };
            }
            step(&mut ms, 2);
            for (_, cpu) in &mut ms {
                cpu.cpu.rip = 0;
                cpu.cpu.gpr[4] = 0x1234_0800;
            }
            step(&mut ms, 2);
            let mut bytes = vec![0; size];
            ms[0]
                .0
                .read_bytes(0x8800 - size as u64, &mut bytes)
                .unwrap();
            assert_eq!(bytes, 0x3603u32.to_le_bytes()[..size]);
            assert_eq!(
                ms[0].1.machine_jit_counters_for_test().compiled_retired,
                1,
                "{:?}",
                ms[0].1.machine_jit_counters_for_test()
            );
        }
        let mut ms = pair(
            model,
            Subject::Mode(MachineJitMode::Forced),
            &[0x66, 0x9d],
            3,
        );
        for (vm, _) in &ms {
            vm.write_bytes(0x8800, &0x603u32.to_le_bytes()).unwrap();
        }
        step(&mut ms, 1);
        assert_eq!(ms[0].1.cpu.rflags_system & 0x23000, 0x23000);
        assert!(ms[0].1.cpu.flags.cf && ms[0].1.cpu.flags.df && ms[0].1.cpu.flags.if_);
    }
}

#[test]
fn a_whole_operand_limit_precedes_a_warm_non_crossing_page_probe() {
    for model in MODELS {
        let warm = at(0, |a| {
            a.mov(eax, dword_ptr(0xf).gs()).unwrap();
            a.jmp(0u64).unwrap();
        });
        let bad = at(0x100, |a| {
            a.inc(bx).unwrap();
            a.mov(esi, 0xffffu32).unwrap();
            a.mov(eax, dword_ptr(esi)).unwrap();
            a.hlt().unwrap();
        });
        let mut ms = pair(model, Subject::Mode(MachineJitMode::Forced), &warm, 0);
        for (vm, cpu) in &mut ms {
            // Both operands form 1600Fh; only DS:FFFFh crosses its segment
            // bound. Neither operand crosses a page (80386 PRM §15.1.2).
            segment(cpu, SegmentId::Gs, 0x1600);
            segment(cpu, SegmentId::Ds, 0x601);
            vm.write_bytes(0x1100, &bad).unwrap();
        }
        step(&mut ms, 128);
        for (_, cpu) in &mut ms {
            cpu.cpu.rip = 0x100;
        }
        assert!(matches!(
            step(&mut ms, 8),
            StepStop::Exit(Exit::Exception { vector: 13, .. })
        ));
    }
}

#[test]
fn alignment_and_iopl_faults_keep_the_interpreter_order() {
    // SDM Vol 3A §7.15, Event 17; Vol 3B §23.2.7: V86 is CPL 3,
    // and a denied sensitive instruction checks IOPL before its stack.
    for (bytes, iopl) in [(&[0xa1, 1, 0][..], 3), (&[0x9c][..], 0)] {
        let mut ms = pair(
            CpuModel::I80486Dx,
            Subject::Mode(MachineJitMode::Forced),
            bytes,
            iopl,
        );
        for (_, cpu) in &mut ms {
            cpu.cpu.legacy.cr0 |= 1 << 18;
            cpu.cpu.rflags_system |= 1 << 18;
            cpu.cpu.gpr[4] = 3;
        }
        let stop = step(&mut ms, 8);
        if iopl == 0 {
            assert!(matches!(
                stop,
                StepStop::Exit(Exit::Exception { vector: 13, .. })
            ));
        } else {
            assert!(matches!(
                stop,
                StepStop::Exit(Exit::UnsupportedSystemContext {
                    operation: x86jit_core::UnsupportedSystemOperation::LegacyAlignmentCheck,
                    ..
                })
            ));
        }
    }
}

#[test]
fn a_live_paragraph_uses_the_selector_times_sixteen() {
    for model in MODELS {
        let code = at(0, |a| {
            a.mov(ax, word_ptr(0)).unwrap();
            a.jmp(0u64).unwrap();
        });
        let mut ms = pair(model, Subject::Mode(MachineJitMode::Forced), &code, 0);
        let mut a = CodeAssembler::new(32).unwrap();
        a.mov(eax, dword_ptr(0x6000)).unwrap();
        a.mov(ebx, dword_ptr(0x3000)).unwrap();
        a.jmp(0x20000u64).unwrap();
        let warm = a.assemble(0x20000).unwrap();
        for (vm, cpu) in &mut ms {
            let saved = cpu.cpu.clone();
            vm.write_bytes(0x6000, &0x1234u16.to_le_bytes()).unwrap();
            vm.write_bytes(0x20000, &warm).unwrap();
            for (i, cache) in cpu.cpu.legacy.segments.iter_mut().enumerate() {
                cache.base = 0;
                cache.limit = u32::MAX;
                cache.attributes = if i == 0 { 0x409b } else { 0x4093 };
            }
            cpu.cpu.legacy.cpl = 0;
            cpu.cpu.rflags_system = 0;
            cpu.cpu.rip = 0x20000;
            cpu.run_steps(vm, 128, StepOptions::default()).unwrap();
            cpu.cpu = saved;
        }
        step(&mut ms, 32);
        assert_eq!(ms[0].1.cpu.gpr[0] as u16, 0x1234);
        assert!(ms[0].1.machine_jit_counters_for_test().compiled_retired > 0);
    }
}

#[test]
fn a_store_to_the_running_blocks_next_immediate_is_observed() {
    // Decision-32 §4: both tiers stop after the store and resolve the
    // modified instruction again (SDM Vol 3A §11.1.3).
    let code = [0xb0, 0x34, 0x2e, 0xa2, 7, 0, 0xbb, 0x78, 0x56, 0xf4];
    for model in MODELS {
        for subject in SUBJECTS {
            let mut ms = pair(model, subject, &code, 0);
            let stop = step(&mut ms, 16);
            assert!(matches!(
                stop,
                StepStop::Exit(Exit::Exception { vector: 13, .. })
            ));
            assert_eq!(ms[0].1.cpu.gpr[3] as u16, 0x5634);
        }
    }
}

#[test]
fn natural_flag_singletons_keep_device_positions() {
    let code = at(0, |a| {
        a.inc(ax).unwrap();
        a.pushf().unwrap();
        a.pop(bx).unwrap();
        a.mov(dx, word_ptr(0x9000)).unwrap();
        a.jmp(0u64).unwrap();
    });
    for model in MODELS {
        let mut ms = pair(model, Subject::Mode(MachineJitMode::Forced), &code, 3);
        for (vm, cpu) in &mut ms {
            segment(cpu, SegmentId::Ds, 0);
            vm.register_device_range(x86jit_core::DeviceRange::Mmio(0x9000..0x9004))
                .unwrap();
        }
        let mut devices = [PatchDevice::default(), PatchDevice::default()];
        for budget in 1..=64 {
            let runs: Vec<_> = ms
                .iter_mut()
                .zip(&mut devices)
                .map(|((vm, cpu), device)| {
                    cpu.run_steps_with_devices(vm, budget, StepOptions::default(), Some(device))
                        .unwrap()
                })
                .collect();
            assert_eq!(format!("{:?}", runs[0]), format!("{:?}", runs[1]));
            same(&ms[0].1, &ms[1].1, "mixed V86 flags and device");
            same_memory(&ms[0].0, &ms[1].0, &SPANS, "mixed V86 RAM");
            assert_eq!(devices[0].calls, devices[1].calls);
        }
        assert!(ms[0].1.machine_jit_counters_for_test().compiled_retired > 0);
        assert_eq!(
            ms[0].1.machine_jit_counters_for_test().unconditional_defers,
            0
        );
    }
}

// SDM Vol 3B §§23.1.1, 23.2: MOV/POP paragraph loads preserve Direct
// and V86 caches. The clean RAM image permits every paragraph operand.
fn paragraph_pair(model: CpuModel, subject: Subject, code: &[u8], v86: bool, a20: bool) -> Pair {
    static RAM: std::sync::OnceLock<Vec<u8>> = std::sync::OnceLock::new();
    let ram = RAM.get_or_init(|| {
        // Fold every bus-address byte into the value: in particular, every
        // byte differs from its alias with address bit 20 inverted.
        (0..0x120000u32)
            .map(|bus| (bus ^ (bus >> 8) ^ (bus >> 16)) as u8)
            .collect()
    });
    assert_ne!(&ram[0x10..0x12], &ram[0x100010..0x100012]);
    [subject, Subject::Mode(MachineJitMode::Off)].map(|mode| {
        let mut vm = Vm::with_backend(
            x86jit_core::VmConfig::flat(0x120000),
            Box::new(JitBackend::new()),
        );
        vm.map(
            0,
            0x120000,
            x86jit_core::Prot::RWX,
            x86jit_core::RegionKind::Ram,
        )
        .unwrap();
        vm.set_cpu_model(model);
        vm.set_exception_delivery(x86jit_core::ExceptionDelivery::Outward);
        match mode {
            Subject::Mode(mode) => vm.set_machine_jit_for_test(mode),
            Subject::Background(t1) => {
                vm.set_machine_jit_for_test(MachineJitMode::Off);
                vm.set_tier_up_after(Some(t1));
                vm.set_tier_up_background(true);
            }
        }
        vm.write_bytes(0, ram).unwrap();
        vm.write_bytes(0x1000, code).unwrap();
        let mut cpu = vm.new_vcpu();
        cpu.cpu =
            x86jit_core::CpuState::legacy_real_entry([0x100, 0x600, 0x600, 0x800, 0x600, 0x600]);
        cpu.cpu.gpr[4] = 0x800;
        cpu.set_a20_enabled(a20);
        if v86 {
            vm.write_bytes(0x3000, &0x4007u32.to_le_bytes()).unwrap();
            for page in 0..0x120u32 {
                vm.write_bytes(
                    0x4000 + u64::from(page) * 4,
                    &((page << 12) | 7).to_le_bytes(),
                )
                .unwrap();
            }
            cpu.cpu.legacy.cr0 = 0x8000_0001;
            cpu.cpu.legacy.cr3 = 0x3000;
            cpu.cpu.legacy.cpl = 3;
            cpu.cpu.rflags_system = (1 << 17) | (3 << 12);
        }
        (vm, cpu)
    })
}

fn paragraph_load_boundaries(counts: &x86jit_core::MachineJitCounters) -> u64 {
    let at = x86jit_core::MachineJitCounters::CHAIN_END_NAMES
        .iter()
        .position(|name| *name == "boundary")
        .unwrap();
    counts.chain_ends[at]
}

fn paragraph_program(exhaustive: bool) -> Vec<u8> {
    at(0, |a| {
        let mut top = a.create_label();
        a.set_label(&mut top).unwrap();
        for (reg, id) in [
            (ds, SegmentId::Ds),
            (es, SegmentId::Es),
            (fs, SegmentId::Fs),
            (gs, SegmentId::Gs),
        ] {
            for form in 0..3 {
                match form {
                    0 => a.mov(reg, ax).unwrap(),
                    1 => {
                        a.mov(word_ptr(0x10).ss(), ax).unwrap();
                        a.mov(reg, word_ptr(0x10).ss()).unwrap();
                    }
                    _ => {
                        a.push(ax).unwrap();
                        a.pop(reg).unwrap();
                    }
                }
                a.mov(dx, reg).unwrap();
                let mem = |offset| match id {
                    SegmentId::Ds => word_ptr(offset).ds(),
                    SegmentId::Es => word_ptr(offset).es(),
                    SegmentId::Fs => word_ptr(offset).fs(),
                    _ => word_ptr(offset).gs(),
                };
                a.add(bx, mem(0x20)).unwrap();
                let mut next = a.create_label();
                a.jmp(next).unwrap();
                a.set_label(&mut next).unwrap();
                a.add(cx, mem(0x22)).unwrap();
            }
        }
        if exhaustive {
            a.inc(ax).unwrap();
        }
        a.jmp(top).unwrap();
    })
}

#[test]
fn paragraph_load_forms_chain_with_live_operands_and_monitor_edits() {
    let code = paragraph_program(false);
    for model in MODELS {
        for subject in SUBJECTS {
            for v86 in [false, true] {
                for a20 in [false, true] {
                    let mut ms = paragraph_pair(model, subject, &code, v86, a20);
                    for budget in 1u64..=96 {
                        // Embedder edits between runs must invalidate any
                        // prior assumption about the selector/cache pair.
                        for (vm, cpu) in &mut ms {
                            for id in [SegmentId::Ds, SegmentId::Es, SegmentId::Fs, SegmentId::Gs] {
                                segment(cpu, id, 0x900 + budget as u16);
                            }
                            cpu.cpu.gpr[0] = [0, 1, 0x600, 0xf800, 0xffff][budget as usize % 5];
                            if v86 && budget.is_multiple_of(7) {
                                // SDM Vol 3A §4.10.4.1: reload CR3 to
                                // observe the monitor's changed data PTE.
                                let frame = if budget.is_multiple_of(2) {
                                    0x7000u32
                                } else {
                                    0x6000
                                };
                                vm.write_bytes(0x4018, &(frame | 7).to_le_bytes()).unwrap();
                                cpu.cpu.legacy.cr3 = if cpu.cpu.legacy.cr3 == 0x3000 {
                                    0x5000
                                } else {
                                    0x3000
                                };
                                vm.write_bytes(0x5000, &0x4007u32.to_le_bytes()).unwrap();
                            }
                        }
                        step(&mut ms, budget);
                    }
                    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
                    loop {
                        step(&mut ms, 4096);
                        let counts = ms[0].1.machine_jit_counters_for_test();
                        let completed = if v86 || a20 {
                            counts.chained_loads
                        } else {
                            assert_eq!(counts.chained_loads, 0);
                            paragraph_load_boundaries(&counts)
                        };
                        if completed > 12 {
                            break;
                        }
                        assert!(
                            matches!(subject, Subject::Background(_))
                                && std::time::Instant::now() < deadline
                        );
                        std::thread::yield_now();
                    }
                }
            }
        }
    }
}

#[test]
fn paragraph_load_forms_cover_every_selector_and_a20_wrap() {
    let code = paragraph_program(true);
    // Four groups of MOV register (5), MOV memory (6), POP (6),
    // followed by INC AX and the back edge: 70 instructions per selector.
    let per_selector = 70;
    for v86 in [false, true] {
        for a20 in [false, true] {
            let mut ms = paragraph_pair(CpuModel::I80386, SUBJECTS[0], &code, v86, a20);
            for _ in 0..256 {
                step(&mut ms, per_selector * 256);
            }
            assert_eq!(ms[0].1.cpu.gpr[0], 0);
            let counts = ms[0].1.machine_jit_counters_for_test();
            if v86 || a20 {
                assert!(counts.chained_loads > 65536);
            } else {
                assert_eq!(counts.chained_loads, 0);
                assert!(paragraph_load_boundaries(&counts) > 65536);
            }
        }
    }
}

#[test]
fn checked_real_loads_keep_the_context_boundary() {
    let code = at(0, |a| {
        a.mov(ds, ax).unwrap();
        a.mov(bx, word_ptr(0x20)).unwrap();
        a.jmp(0u64).unwrap();
    });
    for model in MODELS {
        // Retained attributes, unreal limit and non-paragraph base must
        // each keep Checked's boundary, even though the load repairs base.
        for kind in 0..3 {
            let mut ms = paragraph_pair(model, SUBJECTS[0], &code, false, true);
            step(&mut ms, 128);
            for (_, cpu) in &mut ms {
                cpu.cpu.rip = 0;
                let cache = &mut cpu.cpu.legacy.segments[SegmentId::Ds as usize];
                match kind {
                    0 => cache.attributes = 0x4093,
                    1 => cache.limit = 0x1ffff,
                    _ => cache.base = 0x6010,
                }
                cpu.cpu.gpr[0] = 0x601;
            }
            step(&mut ms, 128);
            let boundary = x86jit_core::MachineJitCounters::CHAIN_END_NAMES
                .iter()
                .position(|name| *name == "boundary")
                .unwrap();
            let counts = ms[0].1.machine_jit_counters_for_test();
            assert!(counts.chain_ends[boundary] > 0, "{kind}: {counts:?}");
        }
    }
}

#[test]
fn a_last_instruction_paragraph_load_keeps_its_fallthrough_edge() {
    for (reg, id) in [
        (ds, SegmentId::Ds),
        (es, SegmentId::Es),
        (fs, SegmentId::Fs),
        (gs, SegmentId::Gs),
    ] {
        for form in 0..3 {
            let load = at(0, |a| match form {
                0 => a.mov(reg, ax).unwrap(),
                1 => a.mov(reg, word_ptr(0x10).ss()).unwrap(),
                _ => a.pop(reg).unwrap(),
            });
            let start = 0x1000 - load.len() as u64;
            let tail = at(0x1000, |a| {
                let mem = match id {
                    SegmentId::Ds => word_ptr(0x20).ds(),
                    SegmentId::Es => word_ptr(0x20).es(),
                    SegmentId::Fs => word_ptr(0x20).fs(),
                    _ => word_ptr(0x20).gs(),
                };
                a.add(bx, mem).unwrap();
                a.jmp(start).unwrap();
            });
            let mut code = vec![0xf4; 0x1000];
            code[start as usize..].copy_from_slice(&load);
            code.extend(tail);
            for v86 in [false, true] {
                let mut ms = paragraph_pair(CpuModel::I80386, SUBJECTS[0], &code, v86, true);
                for budget in 1..=16 {
                    for (vm, cpu) in &mut ms {
                        cpu.cpu.rip = start;
                        cpu.cpu.gpr[0] = 0xffff;
                        cpu.cpu.gpr[4] = 0x800;
                        vm.write_bytes(0x8010, &0xffffu16.to_le_bytes()).unwrap();
                        vm.write_bytes(0x8800, &[0xff; 64]).unwrap();
                    }
                    step(&mut ms, budget);
                }
                assert!(ms[0].1.machine_jit_counters_for_test().chained_loads > 0);
            }
        }
    }
}

#[test]
fn paragraph_load_boundaries_observe_irq_nmi_and_tf() {
    let code = paragraph_program(false);
    for v86 in [false, true] {
        for event in 0..3 {
            for boundary in 0..=70 {
                let mut ms = paragraph_pair(CpuModel::I80386, SUBJECTS[0], &code, v86, true);
                step(&mut ms, 280);
                for (_, cpu) in &mut ms {
                    cpu.cpu.rip = 0;
                }
                step(&mut ms, boundary);
                for (_, cpu) in &mut ms {
                    match event {
                        0 => {
                            cpu.cpu.flags.if_ = true;
                            cpu.inject_irq(0x80);
                        }
                        1 => cpu.nmi_line().unwrap().raise(),
                        _ => cpu.cpu.rflags_system |= 1 << 8,
                    }
                }
                step(&mut ms, 16);
            }
        }
    }
}

#[test]
fn paragraph_load_chains_keep_word_epoch_and_nmi_edge_checks() {
    use x86jit_core::ChainEdgeAction;
    let code = paragraph_program(false);
    for v86 in [false, true] {
        for action in [
            ChainEdgeAction::ExitRequest,
            ChainEdgeAction::NmiEdge,
            ChainEdgeAction::CodeWrite(0x1000),
            ChainEdgeAction::Retire,
            ChainEdgeAction::CodeSpaceExhausted,
        ] {
            for edge in 0..12 {
                let mut ms = paragraph_pair(CpuModel::I80386, SUBJECTS[0], &code, v86, true);
                step(&mut ms, 280);
                let start = ms[0].1.retired_instructions();
                Vcpu::raise_at_chain_edge_for_test(edge, action);
                let ar = ms[0]
                    .1
                    .run_steps(&ms[0].0, 1000, StepOptions::default())
                    .unwrap();
                let raised = Vcpu::chain_edge_raised_at_for_test().expect("a load chain edge");
                let before = ms[1]
                    .1
                    .run_steps(&ms[1].0, raised - start, StepOptions::default())
                    .unwrap();
                match action {
                    ChainEdgeAction::ExitRequest => ms[1].1.exit_request().request_exit(),
                    ChainEdgeAction::NmiEdge => ms[1].1.nmi_line().unwrap().raise(),
                    _ => {}
                }
                let after = ms[1]
                    .1
                    .run_steps(&ms[1].0, 1000 - (raised - start), StepOptions::default())
                    .unwrap();
                assert_eq!(ar.steps(), before.steps() + after.steps());
                assert_eq!(format!("{:?}", ar.stop()), format!("{:?}", after.stop()));
                same(&ms[0].1, &ms[1].1, "load chain edge");
                same_memory(&ms[0].0, &ms[1].0, &[(0, 0x120000)], "load chain edge RAM");
            }
        }
    }
}

#[test]
fn a_fault_after_a_paragraph_load_keeps_its_position_and_metadata() {
    // SDM Vol 3B §23.2; Vol 3A §§4.7, 4.8: whole-operand limits
    // precede translation; #PF publishes CR2 and the access error code.
    let code = at(0, |a| {
        a.mov(ds, ax).unwrap();
        let mut next = a.create_label();
        a.jmp(next).unwrap();
        a.set_label(&mut next).unwrap();
        a.mov(bx, word_ptr(esi)).unwrap();
        a.jmp(0u64).unwrap();
    });
    for model in MODELS {
        for v86 in [false, true] {
            for page_fault in [false, true] {
                if page_fault && !v86 {
                    continue;
                }
                for budget in 1..=8 {
                    let mut ms = paragraph_pair(model, SUBJECTS[0], &code, v86, true);
                    for (_, cpu) in &mut ms {
                        cpu.cpu.gpr[0] = 0x600;
                        cpu.cpu.gpr[6] = 0x20;
                    }
                    step(&mut ms, 128);
                    for (vm, cpu) in &mut ms {
                        cpu.cpu.rip = 0;
                        if page_fault {
                            vm.write_bytes(0x4018, &0u32.to_le_bytes()).unwrap();
                            vm.write_bytes(0x5000, &0x4007u32.to_le_bytes()).unwrap();
                            cpu.cpu.legacy.cr3 = 0x5000;
                        } else {
                            cpu.cpu.gpr[6] = 0xffff;
                        }
                    }
                    let mut stop = step(&mut ms, budget);
                    if matches!(stop, StepStop::Exit(Exit::BudgetExhausted)) {
                        stop = step(&mut ms, 8);
                    }
                    assert!(
                        matches!(stop, StepStop::Exit(Exit::Exception { vector, .. })
                        if vector == if page_fault { 14 } else { 13 })
                    );
                }
            }
        }
    }
}

#[test]
fn far_pointer_loads_into_sp_keep_the_context_boundary() {
    for v86 in [false, true] {
        for form in 0..4 {
            let code = at(0, |a| {
                match form {
                    0 => a.lds(sp, ptr(0x40)).unwrap(),
                    1 => a.les(sp, ptr(0x40)).unwrap(),
                    2 => a.lfs(sp, ptr(0x40)).unwrap(),
                    _ => a.lgs(sp, ptr(0x40)).unwrap(),
                }
                a.jmp(0u64).unwrap();
            });
            let mut ms = paragraph_pair(CpuModel::I80386, SUBJECTS[0], &code, v86, true);
            for (vm, _) in &ms {
                vm.write_bytes(0x6040, &[0, 4, 0, 6]).unwrap();
            }
            step(&mut ms, 128);
            let boundary = x86jit_core::MachineJitCounters::CHAIN_END_NAMES
                .iter()
                .position(|name| *name == "boundary")
                .unwrap();
            assert!(ms[0].1.machine_jit_counters_for_test().chain_ends[boundary] > 0);
        }
    }
}

#[test]
fn operand_size_overrides_on_paragraph_loads_keep_live_selectors() {
    // SDM Vol 2B §4.3 MOV, POP: the selector is 16 bits even with a
    // 32-bit register source or a doubleword stack transfer.
    for (reg, pop32, operand) in [
        (ds, &[0x66, 0x1f][..], word_ptr(0x20).ds()),
        (es, &[0x66, 0x07][..], word_ptr(0x20).es()),
        (fs, &[0x66, 0x0f, 0xa1][..], word_ptr(0x20).fs()),
        (gs, &[0x66, 0x0f, 0xa9][..], word_ptr(0x20).gs()),
    ] {
        let code = at(0, |a| {
            a.mov(reg, eax).unwrap();
            a.mov(dx, reg).unwrap();
            a.add(bx, operand).unwrap();
            let mut next = a.create_label();
            a.jmp(next).unwrap();
            a.set_label(&mut next).unwrap();
            a.push(eax).unwrap();
            a.db(pop32).unwrap();
            a.mov(dx, reg).unwrap();
            a.add(cx, operand).unwrap();
            a.jmp(0u64).unwrap();
        });
        for model in MODELS {
            for subject in SUBJECTS {
                for v86 in [false, true] {
                    for a20 in [false, true] {
                        let mut ms = paragraph_pair(model, subject, &code, v86, a20);
                        for budget in 1..=32 {
                            for (_, cpu) in &mut ms {
                                cpu.cpu.gpr[0] =
                                    0xabcd_0000 | [0, 1, 0xfff0, 0xffff][budget as usize % 4];
                            }
                            step(&mut ms, budget);
                        }
                        step(&mut ms, 4096);
                        let mut counts = ms[0].1.machine_jit_counters_for_test();
                        // A background publication may lag the loop: wait for
                        // a chained load or a load boundary rather than a fixed
                        // delay.
                        let deadline =
                            std::time::Instant::now() + std::time::Duration::from_secs(20);
                        while if v86 || a20 {
                            counts.chained_loads == 0
                        } else {
                            paragraph_load_boundaries(&counts) == 0
                        } {
                            assert!(
                                matches!(subject, Subject::Background(_))
                                    && std::time::Instant::now() < deadline,
                                "{model:?} {subject:?} v86={v86} a20={a20}: {counts:?}"
                            );
                            std::thread::sleep(std::time::Duration::from_millis(1));
                            step(&mut ms, 4096);
                            counts = ms[0].1.machine_jit_counters_for_test();
                        }
                        if !(v86 || a20) {
                            assert_eq!(counts.chained_loads, 0);
                        }
                    }
                }
            }
        }
    }
}

fn real_a20_reload_observes_the_masked_operand(deferred: bool) {
    // SDM Vol 3B §23.1.1; Vol 3A §11.7.13.4: paragraph addressing
    // precedes the board's address-bit-20 gate.
    for (reg, operand) in [
        (ds, word_ptr(0x20).ds()),
        (es, word_ptr(0x20).es()),
        (fs, word_ptr(0x20).fs()),
        (gs, word_ptr(0x20).gs()),
    ] {
        let code = at(0, |a| {
            a.mov(reg, ax).unwrap();
            let mut next = a.create_label();
            a.jmp(next).unwrap();
            a.set_label(&mut next).unwrap();
            if deferred {
                a.inc(cx).unwrap();
                a.shld(dx, cx, 3).unwrap();
            }
            a.mov(bx, operand).unwrap();
            a.jmp(0u64).unwrap();
        });
        for warm_a20 in [false, true] {
            let mut ms = paragraph_pair(CpuModel::I80386, SUBJECTS[0], &code, false, warm_a20);
            for (vm, cpu) in &mut ms {
                cpu.cpu.gpr[0] = 0x600;
                vm.write_bytes(0x10, &0x1111u16.to_le_bytes()).unwrap();
                vm.write_bytes(0x100010, &0x2222u16.to_le_bytes()).unwrap();
            }
            step(&mut ms, 1536);
            let before = ms[0].1.machine_jit_counters_for_test();
            assert!(before.entries > 0);
            if deferred {
                assert!(before.unconditional_defers > 0, "{before:?}");
            }
            for (_, cpu) in &mut ms {
                cpu.cpu.rip = 0;
                cpu.cpu.gpr[0] = 0xffff;
                cpu.cpu.gpr[3] = 0;
                cpu.set_a20_enabled(false);
            }
            step(&mut ms, if deferred { 5 } else { 3 });
            assert_eq!(ms[0].1.cpu.gpr[3] as u16, 0x1111);
            let after = ms[0].1.machine_jit_counters_for_test();
            assert!(
                after.entries > before.entries,
                "a compiled reload: {after:?}"
            );
            assert!(paragraph_load_boundaries(&after) > paragraph_load_boundaries(&before));
        }
    }
}

#[test]
fn a20_off_segment_reload_refreshes_the_next_shared_walk() {
    real_a20_reload_observes_the_masked_operand(false);
}

#[test]
fn a20_off_segment_reload_cannot_chain_into_a_raw_deferred_suffix() {
    real_a20_reload_observes_the_masked_operand(true);
}
