//! Proposed decision-32 amendment: cross-page chains preserve every boundary.
use super::machine_j1_lockstep::{machine, same, same_memory, Subject};
use super::machine_j34_paged::{PAGED, PAGED_USER};
use iced_x86::code_asm::*;
use x86jit_core::{CpuModel, MachineJitMode, StepOptions, Vcpu, Vm};
use x86jit_cranelift::JitBackend;

fn at(address: u64, build: impl FnOnce(&mut CodeAssembler)) -> Vec<u8> {
    let mut a = CodeAssembler::new(32).unwrap();
    build(&mut a);
    a.assemble(address).unwrap()
}

// Reference 1 keeps the original page rule; reference 2 disables chains.
fn machines(code: &[u8], target: &[u8], user: bool) -> Vec<(Vm, Vcpu)> {
    (0..4)
        .map(|reference| {
            let (mut vm, cpu) = machine(
                JitBackend::new(),
                CpuModel::I80486Dx,
                code,
                Subject::Mode(if reference == 3 {
                    MachineJitMode::Off
                } else {
                    MachineJitMode::Forced
                }),
                if user { PAGED_USER } else { PAGED },
                7,
            );
            vm.set_machine_page_chains_for_test(reference != 1);
            vm.set_machine_chains_for_test(reference != 2);
            vm.write_bytes(0xc000, target).unwrap();
            (vm, cpu)
        })
        .collect()
}

fn step(machines: &mut [(Vm, Vcpu)], budget: u64) {
    let stops: Vec<_> = machines
        .iter_mut()
        .map(|(vm, cpu)| cpu.run_steps(vm, budget, StepOptions::default()).unwrap())
        .collect();
    for i in 1..machines.len() {
        assert_eq!(format!("{:?}", stops[0]), format!("{:?}", stops[i]));
        same(&machines[0].1, &machines[i].1, "cross-page boundary");
        same_memory(
            &machines[0].0,
            &machines[i].0,
            &[
                (0, 0x9000),
                (0xa000, 0xb000),
                (0xb000, 0x10000),
                (0x2a000, 0x2c000),
            ],
            "cross-page RAM and A/D",
        );
    }
}

#[test]
fn cross_page_loops_and_returns_at_every_budget() {
    for user in [false, true] {
        for returns in [false, true] {
            let code = at(0x1000, |a| {
                a.inc(eax).unwrap();
                if returns {
                    a.call(0xc000u64).unwrap();
                    a.inc(ecx).unwrap();
                    a.jmp(0x1000u64).unwrap();
                } else {
                    a.jmp(0xc000u64).unwrap();
                }
            });
            let target = at(0xc000, |a| {
                a.add(ebx, eax).unwrap();
                if returns {
                    a.ret().unwrap();
                } else {
                    a.jmp(0x1000u64).unwrap();
                }
            });
            let mut ms = machines(&code, &target, user);
            step(&mut ms, 256);
            for budget in 1..=64 {
                step(&mut ms, budget);
            }
            assert!(ms[0].1.machine_jit_counters_for_test().cross_page_follows > 100);
            assert_eq!(
                ms[1].1.machine_jit_counters_for_test().cross_page_follows,
                0
            );
            assert_eq!(ms[2].1.machine_jit_counters_for_test().chained, 0);
        }
    }
}

#[test]
fn remaps_flushes_and_evictions_before_cross_page_edges() {
    // SDM Vol 3A §§5.10.2, 5.10.4: a PTE edit may retain a translation;
    // INVLPG and CR3 loads invalidate it. Compare the existing policy exactly.
    for mode in 0..4 {
        let code = at(0x1000, |a| {
            a.xor(dword_ptr(0x4030), 0x1000).unwrap();
            match mode {
                1 => {
                    a.invlpg(byte_ptr(0xc000)).unwrap();
                }
                2 => {
                    a.mov(edx, cr3).unwrap();
                    a.mov(cr3, edx).unwrap();
                }
                3 => {
                    a.mov(edx, dword_ptr(0x10e000)).unwrap();
                }
                _ => {}
            }
            a.inc(eax).unwrap();
            a.jmp(0xc000u64).unwrap();
        });
        let target = at(0xc000, |a| {
            a.inc(ebx).unwrap();
            a.jmp(0x1000u64).unwrap();
        });
        let alternate = at(0xc000, |a| {
            a.inc(ecx).unwrap();
            a.jmp(0x1000u64).unwrap();
        });
        let mut ms = machines(&code, &target, false);
        for (vm, _) in &ms {
            vm.write_bytes(0xd000, &alternate).unwrap();
        }
        step(&mut ms, 256);
        for budget in 1..=32 {
            step(&mut ms, budget);
        }
        // Between runs, replace the PTE and change CR3 to a second directory
        // that maps the target to a different frame; retained slots must fail.
        for (vm, cpu) in &mut ms {
            vm.write_bytes(0x4030, &0xd007u32.to_le_bytes()).unwrap();
            vm.write_bytes(0x2a000, &0x2b007u32.to_le_bytes()).unwrap();
            let mut table = vec![0; 4096];
            vm.read_bytes(0x4000, &mut table).unwrap();
            vm.write_bytes(0x2b000, &table).unwrap();
            cpu.cpu.legacy.cr3 = 0x2a000;
        }
        for budget in 1..=32 {
            step(&mut ms, budget);
        }
    }
}

#[test]
fn target_writes_retirement_and_irq_boundaries() {
    let code = at(0x1000, |a| {
        a.inc(eax).unwrap();
        a.jmp(0xc000u64).unwrap();
    });
    let target = at(0xc000, |a| {
        a.inc(ebx).unwrap();
        a.jmp(0x1000u64).unwrap();
    });
    let mut ms = machines(&code, &target, false);
    step(&mut ms, 256);
    for boundary in 1..=32 {
        step(&mut ms, boundary);
        for (vm, cpu) in &mut ms {
            // Host-visible code writes retire/demote the target's unit.
            vm.write_bytes(0xc000, &[if boundary % 2 == 0 { 0x43 } else { 0x41 }])
                .unwrap();
            cpu.cpu.flags.if_ = true;
            cpu.inject_irq(0x31);
        }
        let ready: Vec<_> = ms
            .iter_mut()
            .map(|(vm, cpu)| {
                let run = cpu
                    .run_steps(
                        vm,
                        64,
                        StepOptions::default().with_stop_when_irq_ready(true),
                    )
                    .unwrap();
                cpu.cpu.flags.if_ = false;
                format!("{run:?}")
            })
            .collect();
        assert!(ready.iter().all(|run| *run == ready[0]));
        step(&mut ms, 64);
    }
}

#[test]
fn a_straddling_target_stays_out_of_compiled_chains() {
    let code = at(0x1000, |a| {
        a.inc(eax).unwrap();
        a.jmp(0xcfffu64).unwrap();
    });
    let target = at(0xcfff, |a| {
        a.add(ebx, 0x1234).unwrap();
        a.jmp(0x1000u64).unwrap();
    });
    let mut ms = machines(&code, &[], false);
    for (vm, _) in &ms {
        vm.write_bytes(0xcfff, &target).unwrap();
    }
    step(&mut ms, 256);
    for budget in 1..=32 {
        step(&mut ms, budget);
    }
    let index = x86jit_core::MachineJitCounters::REFUSAL_NAMES
        .iter()
        .position(|name| *name == "E9 page crossing")
        .unwrap();
    assert!(ms[0].1.machine_jit_counters_for_test().refusals[index] > 0);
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
        let byte = if self.calls.len().is_multiple_of(2) {
            0x43
        } else {
            0x41
        };
        let Some(patch) = self.patch else {
            return x86jit_core::DeviceResult::Handled(0);
        };
        if let Some((send, done)) = self.writer {
            send.send(byte).unwrap();
            done.recv().unwrap();
        } else {
            context.write_ram(patch, &[byte]).unwrap();
        }
        x86jit_core::DeviceResult::Handled(0)
    }
}

#[test]
fn self_device_and_second_vcpu_writes_to_the_chained_target() {
    use super::machine_j1_lockstep::MMIO;
    use x86jit_core::{DeviceRange, Exit, StepStop};
    for writer in 0..3 {
        for patch in [0x1000, 0xc000] {
            let code = at(0x1000, |a| {
                a.inc(eax).unwrap();
                a.jmp(0xc000u64).unwrap();
            });
            let target = at(0xc000, |a| {
                a.inc(ebx).unwrap();
                a.mov(edx, dword_ptr(MMIO as u32)).unwrap();
                if writer == 0 {
                    let mut skip = a.create_label();
                    a.test(ecx, ecx).unwrap();
                    a.je(skip).unwrap();
                    a.xor(byte_ptr(patch), 2).unwrap();
                    a.set_label(&mut skip).unwrap();
                }
                a.jmp(0x1000u64).unwrap();
            });
            let mut ms = machines(&code, &target, false);
            let mut transcripts = Vec::new();
            for (reference, (vm, cpu)) in ms.iter_mut().enumerate() {
                vm.register_device_range(DeviceRange::Mmio(MMIO..MMIO + 4))
                    .unwrap();
                let mut handler = PatchDevice::default();
                cpu.cpu.gpr[1] = 0;
                // No device access in P1: the served access in P2 must see
                // the hook advanced by the crossed edge, including warmup.
                let warm = cpu
                    .run_steps_with_devices(vm, 256, StepOptions::default(), Some(&mut handler))
                    .unwrap();
                assert!(matches!(warm.stop(), StepStop::Exit(Exit::BudgetExhausted)));
                if reference == 0 {
                    assert!(cpu.machine_jit_counters_for_test().cross_page_follows > 0);
                }
                cpu.cpu.gpr[1] = 1;
                let writer_code = at(0xe000, |a| {
                    a.mov(byte_ptr(patch), al).unwrap();
                    a.hlt().unwrap();
                });
                vm.write_bytes(0xe000, &writer_code).unwrap();
                let mut other = vm.new_vcpu();
                other.cpu = cpu.cpu.clone();
                let (send, receive) = std::sync::mpsc::channel();
                let (done, completed) = std::sync::mpsc::channel();
                if writer != 0 {
                    handler.patch = Some(patch);
                }
                std::thread::scope(|scope| {
                    if writer == 2 {
                        let shared: &Vm = vm;
                        scope.spawn(move || {
                            while let Ok(byte) = receive.recv() {
                                if byte == 0 {
                                    break;
                                }
                                other.cpu.rip = 0xe000;
                                other.cpu.gpr[0] = u64::from(byte);
                                let run =
                                    other.run_steps(shared, 16, StepOptions::default()).unwrap();
                                assert!(matches!(run.stop(), StepStop::Exit(Exit::Hlt)));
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
                assert!(!handler.calls.is_empty());
                transcripts.push(handler.calls);
            }
            for i in 1..ms.len() {
                same(&ms[0].1, &ms[i].1, "SMC after a crossed device edge");
                same_memory(
                    &ms[0].0,
                    &ms[i].0,
                    &[
                        (0, 0x9000),
                        (0xa000, 0xb000),
                        (0xb000, 0x10000),
                        (0x2a000, 0x2c000),
                    ],
                    "SMC RAM",
                );
                assert_eq!(
                    transcripts[0].len(),
                    transcripts[i].len(),
                    "device call count"
                );
                for (request, (actual, expected)) in
                    transcripts[0].iter().zip(&transcripts[i]).enumerate()
                {
                    assert_eq!(
                        actual, expected,
                        "device request {request}: positions and calls"
                    );
                }
            }
        }
    }
}

#[test]
fn return_predictions_under_another_cr3_reject_the_old_frame() {
    // SDM Vol 3A §5.10.4: a CR3 load invalidates cached translations.
    let code = at(0x1000, |a| {
        a.inc(eax).unwrap();
        a.call(0xc000u64).unwrap();
        a.inc(ebx).unwrap();
        a.jmp(0x1000u64).unwrap();
    });
    let mut target = at(0xc000, |a| {
        // First seed the continuation slot without changing address spaces;
        // the next call then retains that slot across a CR3 change.
        a.inc(edi).unwrap();
        a.test(edi, 1).unwrap();
        a.jne(0xc080u64).unwrap();
        a.mov(edx, cr3).unwrap();
        a.xor(edx, 0x3000 ^ 0x2a000).unwrap();
        a.mov(cr3, edx).unwrap();
        a.jmp(0xc080u64).unwrap();
    });
    target.resize(0x80, 0xf4);
    target.extend(at(0xc080, |a| {
        a.jmp(0x1800u64).unwrap();
    }));
    target.resize(0x100, 0xf4);
    target.extend(at(0xc100, |a| {
        a.inc(ebp).unwrap();
        a.ret().unwrap();
    }));
    let trampoline = at(0x1800, |a| {
        a.inc(esi).unwrap();
        a.jmp(0xc100u64).unwrap();
    });
    let mut ms = machines(&code, &target, false);
    for (vm, cpu) in &mut ms {
        cpu.cpu.gpr[7] = 0;
        vm.write_bytes(0x1800, &trampoline).unwrap();
        let mut alternate = vec![0; 4096];
        vm.read_bytes(0x1000, &mut alternate).unwrap();
        alternate[0] = 0x41; // inc ecx
        vm.write_bytes(0xf000, &alternate).unwrap();
        vm.write_bytes(0x2a000, &0x2b007u32.to_le_bytes()).unwrap();
        let mut table = vec![0; 4096];
        vm.read_bytes(0x4000, &mut table).unwrap();
        table[4..8].copy_from_slice(&0xf007u32.to_le_bytes());
        vm.write_bytes(0x2b000, &table).unwrap();
    }
    step(&mut ms, 256);
    for budget in 1..=64 {
        step(&mut ms, budget);
    }
    let c = ms[0].1.machine_jit_counters_for_test();
    assert!(c.cross_page_follows > 0);
    let page = x86jit_core::MachineJitCounters::CHAIN_END_NAMES
        .iter()
        .position(|name| *name == "page")
        .unwrap();
    assert!(c.chain_ends[page] > 0);
}

#[test]
fn a_request_at_a_crossed_chain_edge_ends_the_chain_there() {
    use x86jit_core::{ChainEdgeAction, Exit, MachineJitCounters, StepStop};
    let code = at(0x1000, |a| {
        a.inc(eax).unwrap();
        a.jmp(0xc000u64).unwrap();
    });
    let target = at(0xc000, |a| {
        a.inc(ebx).unwrap();
        a.jmp(0x1000u64).unwrap();
    });
    for action in [
        ChainEdgeAction::ExitRequest,
        ChainEdgeAction::NmiEdge,
        ChainEdgeAction::CodeWrite(0xc000),
        ChainEdgeAction::Retire,
    ] {
        // Every selected edge enters P2 from the run's initial page P1.
        for edge in [0, 2, 10, 40] {
            let mut ms = machines(&code, &target, false);
            step(&mut ms, 256);
            assert_eq!(ms[0].1.cpu.rip, 0x1000);
            let before = ms[0].1.machine_jit_counters_for_test();
            assert!(before.cross_page_follows > 0);
            let (avm, a) = &mut ms[0];
            let start = a.retired_instructions();
            Vcpu::raise_at_chain_edge_for_test(edge, action);
            let budget = 2 * (edge + 1) + 2;
            let ar = a.run_steps(avm, budget, StepOptions::default()).unwrap();
            let raised = Vcpu::chain_edge_raised_at_for_test().expect("crossed edge raised");
            assert_eq!(raised - start, 2 * (edge + 1));
            let after = a.machine_jit_counters_for_test();
            // The chosen edge was not followed within the chain. This pins
            // CodeWrite/Retire, whose unchanged bytes leave final state equal.
            assert_eq!(
                after.cross_page_follows - before.cross_page_follows,
                edge / 2
            );
            let name = if action == ChainEdgeAction::Retire {
                "epoch"
            } else {
                "word"
            };
            let reason = MachineJitCounters::CHAIN_END_NAMES
                .iter()
                .position(|n| *n == name)
                .unwrap();
            assert!(
                after.chain_ends[reason] > before.chain_ends[reason],
                "{action:?} edge {edge}"
            );
            for (bvm, b) in &mut ms[1..] {
                let first = b
                    .run_steps(bvm, raised - start, StepOptions::default())
                    .unwrap();
                assert!(matches!(
                    first.stop(),
                    StepStop::Exit(Exit::BudgetExhausted)
                ));
                match action {
                    ChainEdgeAction::ExitRequest => b.exit_request().request_exit(),
                    ChainEdgeAction::NmiEdge => b.nmi_line().unwrap().raise(),
                    _ => {}
                }
                let second = b
                    .run_steps(bvm, budget - (raised - start), StepOptions::default())
                    .unwrap();
                assert_eq!(ar.steps(), first.steps() + second.steps());
                assert_eq!(format!("{:?}", ar.stop()), format!("{:?}", second.stop()));
            }
            for i in 1..ms.len() {
                same(&ms[0].1, &ms[i].1, "request at a crossed edge");
                same_memory(
                    &ms[0].0,
                    &ms[i].0,
                    &[(0, 0x9000), (0xa000, 0xb000), (0xb000, 0x10000)],
                    "edge request RAM",
                );
            }
            if action == ChainEdgeAction::ExitRequest {
                assert!(matches!(ar.stop(), StepStop::Exit(Exit::Interrupted)));
                assert_eq!(ar.steps(), raised - start);
            }
        }
    }
}

#[test]
fn a_supervisor_fetch_in_an_irq_handler_cannot_authorize_a_user_chain() {
    use x86jit_core::{Exit, SegmentCache, StepStop, SystemSegment, TableRegister};
    // SDM Vol 3A §§5.6.1, 5.7, 5.10.4: a user fetch from a supervisor
    // translation faults even when its frame is unchanged after INVLPG.
    // §§7.12.1, 10.2.1: the interrupt gate uses the TSS's CPL-0 stack.
    let code = at(0x40000, |a| {
        a.inc(eax).unwrap();
        a.jmp(0x41000u64).unwrap();
    });
    let target = at(0x41000, |a| {
        a.inc(ebx).unwrap();
        a.jmp(0x40000u64).unwrap();
    });
    let handler = at(0x41100, |a| {
        a.inc(esi).unwrap();
        a.iretd().unwrap();
    });
    let invalidate = at(0xe000, |a| {
        a.invlpg(byte_ptr(0x41000)).unwrap();
    });
    let mut ms = machines(&[], &[], true);
    for (vm, cpu) in &mut ms {
        vm.write_bytes(0x40000, &code).unwrap();
        vm.write_bytes(0x41000, &target).unwrap();
        vm.write_bytes(0x41100, &handler).unwrap();
        vm.write_bytes(0xe000, &invalidate).unwrap();
        // Flat CPL-0 code/data and a busy 32-bit TSS descriptor.
        for (address, value) in [
            (0x2018, [0xffffu32, 0x00cf9b00]),
            (0x2020, [0xffff, 0x00cf9300]),
            (0x2028, [0x2e000067, 0x00008b00]),
        ] {
            vm.write_bytes(address, &value[0].to_le_bytes()).unwrap();
            vm.write_bytes(address + 4, &value[1].to_le_bytes())
                .unwrap();
        }
        let vector = 0x31u64;
        let low = (0x18u32 << 16) | 0x1100;
        let high = 0x0004_8e00u32;
        vm.write_bytes(0x2800 + 8 * vector, &low.to_le_bytes())
            .unwrap();
        vm.write_bytes(0x2804 + 8 * vector, &high.to_le_bytes())
            .unwrap();
        vm.write_bytes(0x2e04, &0x7800u32.to_le_bytes()).unwrap();
        vm.write_bytes(0x2e08, &0x20u32.to_le_bytes()).unwrap();
        cpu.cpu.legacy.idtr = TableRegister {
            base: 0x2800,
            limit: 0x7ff,
            reserved: 0,
        };
        cpu.cpu.legacy.tr = SystemSegment {
            selector: 0x28,
            reserved: 0,
            cache: SegmentCache {
                base: 0x2e00,
                limit: 0x67,
                attributes: 0x8b,
                ..Default::default()
            },
        };
        cpu.cpu.rip = 0x40000;
        cpu.cpu.gpr[6] = 0;
    }
    step(&mut ms, 256);
    assert!(ms[0].1.machine_jit_counters_for_test().cross_page_follows > 0);
    for (vm, cpu) in &mut ms {
        assert_eq!(cpu.cpu.rip, 0x40000);
        vm.write_bytes(0x4104, &0x41003u32.to_le_bytes()).unwrap();
        // Run only INVLPG in a separate CPL-0 fixture context, preserving
        // the warmed user context and its compiled links for the IRQ return.
        let user = cpu.cpu.clone();
        cpu.cpu.legacy.cpl = 0;
        cpu.cpu.cs = 0x18;
        cpu.cpu.legacy.segments[0].attributes = 0x409b;
        cpu.cpu.rip = 0xe000;
        let run = cpu.run_steps(vm, 1, StepOptions::default()).unwrap();
        assert!(matches!(run.stop(), StepStop::Exit(Exit::BudgetExhausted)));
        assert!(!cpu
            .paging_tlb_for_test()
            .iter()
            .any(|entry| entry.1 == 0x41));
        cpu.cpu = user;
        cpu.cpu.flags.if_ = true;
        cpu.inject_irq(0x31);
    }
    step(&mut ms, 2);
    for (_, cpu) in &ms {
        assert_eq!(cpu.cpu.rip, 0x40000, "IRET returned to the warm user block");
        assert_eq!(cpu.cpu.legacy.cpl, 3);
        assert_eq!(cpu.cpu.gpr[6], 1, "IRQ handler ran and returned");
        assert!(
            cpu.paging_tlb_for_test()
                .iter()
                .any(|&(_, page, frame, _, rights, fetched)| page == 0x41
                    && frame == 0x41000
                    && rights & 4 == 0
                    && fetched),
            "IRQ left a fetched supervisor translation"
        );
    }
    let stops: Vec<_> = ms
        .iter_mut()
        .map(|(vm, cpu)| {
            let run = cpu.run_steps(vm, 64, StepOptions::default()).unwrap();
            let StepStop::Exit(exit @ Exit::Exception { vector: 14, .. }) = run.stop() else {
                panic!("expected user fetch #PF: {run:?}");
            };
            let error = exit.fault_metadata().unwrap().error_code();
            assert_eq!(error.bit(0), Some(true), "protection fault");
            assert_eq!(error.bit(1), Some(false), "fetch is not a write");
            assert_eq!(error.bit(2), Some(true), "user access");
            assert_eq!(cpu.cpu.legacy.cr2, 0x41000);
            assert_eq!(cpu.cpu.rip, 0x41000);
            assert_eq!(cpu.cpu.legacy.cpl, 3);
            assert_eq!(cpu.cpu.gpr[6], 1, "IRQ handler ran and returned");
            format!("{run:?}")
        })
        .collect();
    for i in 1..ms.len() {
        assert_eq!(stops[0], stops[i]);
        same(&ms[0].1, &ms[i].1, "supervisor fetch after IRQ return");
        same_memory(
            &ms[0].0,
            &ms[i].0,
            &[(0, 0x9000), (0x40000, 0x42000)],
            "IRQ stack, PTEs and A/D",
        );
    }
}

#[test]
fn paged_strings_cross_code_pages_at_every_budget() {
    for user in [false, true] {
        let code = at(0x1000, |a| {
            a.mov(esi, 0x6000u32).unwrap();
            a.mov(edi, 0x7000u32).unwrap();
            a.mov(ecx, 8u32).unwrap();
            a.jmp(0xc000u64).unwrap();
        });
        let target = at(0xc000, |a| {
            a.rep().movsb().unwrap();
            a.inc(eax).unwrap();
            a.jmp(0x1000u64).unwrap();
        });
        let mut ms = machines(&code, &target, user);
        step(&mut ms, 1024);
        for budget in 1..=64 {
            step(&mut ms, budget);
        }
        let c = ms[0].1.machine_jit_counters_for_test();
        assert!(c.cross_page_follows > 0 && c.string_chains > 0, "{c:?}");
        assert_eq!(
            ms[1].1.machine_jit_counters_for_test().cross_page_follows,
            0
        );
        assert_eq!(ms[2].1.machine_jit_counters_for_test().chained, 0);
    }
}

/// A chain's link to a string singleton on another code page is filled while
/// the target's linear page maps one frame; the guest then remaps it to a
/// frame with another string (SDM Vol 3A §§5.10.2, 5.10.4: INVLPG and a CR3
/// load invalidate the translation, a PTE edit alone may retain it). The cold
/// string edge enters the linked unit only after the complete identity check
/// the ordinary edge makes, so every run equals the interpreter's.
#[test]
fn a_remapped_string_target_fails_its_cold_edge_identity() {
    for mode in 0..3 {
        let code = at(0x1000, |a| {
            let mut body = a.create_label();
            a.xor(dword_ptr(0x4030), 0x1000).unwrap();
            match mode {
                1 => {
                    a.invlpg(byte_ptr(0xc000)).unwrap();
                }
                2 => {
                    a.mov(edx, cr3).unwrap();
                    a.mov(cr3, edx).unwrap();
                }
                _ => {}
            }
            // A compiled unit of its own reaches the string through its link.
            a.jmp(body).unwrap();
            a.set_label(&mut body).unwrap();
            a.mov(edi, 0x7000u32).unwrap();
            a.mov(ecx, 8u32).unwrap();
            a.inc(eax).unwrap();
            a.jmp(0xc000u64).unwrap();
        });
        let target = at(0xc000, |a| {
            a.rep().stosb().unwrap();
            a.jmp(0x1000u64).unwrap();
        });
        let alternate = at(0xc000, |a| {
            a.rep().stosd().unwrap();
            a.jmp(0x1000u64).unwrap();
        });
        assert_eq!(target.len(), alternate.len());
        // INVLPG and MOV CR3 are CPL 0 instructions.
        for user in [false, true].into_iter().filter(|&user| mode == 0 || !user) {
            let mut ms = machines(&code, &target, user);
            for (vm, _) in &ms {
                vm.write_bytes(0xd000, &alternate).unwrap();
            }
            step(&mut ms, 256);
            for budget in 1..=40 {
                step(&mut ms, budget);
            }
            let c = ms[0].1.machine_jit_counters_for_test();
            assert!(c.string_entries > 0, "mode {mode}: {c:?}");
        }
    }
}
