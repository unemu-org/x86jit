//! An interrupt input that waits for IF at a chain edge (xj-to9.145). While an
//! IRQ is pending, INTR is asserted or the embedder stops at the first ready
//! boundary, and IF = 0, the dispatcher runs a block that can set IF before
//! its last instruction one unit at a time. A chain enters such a block without
//! the dispatcher: its deferred STI or POPF must end the turn as that unit.
//! Maskable interrupts are recognized at the boundary after POPF sets IF, and
//! at the one after the instruction that follows STI (SDM Vol 2B STI p. 4-672;
//! Vol 3A §7.8.1 p. 7-8).
use super::machine_j1_lockstep::{live, Subject};
use x86jit_core::*;
use x86jit_cranelift::{JitBackend, TierUpHandle};

const CODE: u64 = 0x4000;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Class {
    Real,
    BigReal,
    V86,
    PagedV86,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Input {
    /// `StepOptions::with_stop_when_irq_ready`.
    Stop,
    /// `Vcpu::inject_irq`.
    Irq,
    /// `Vcpu::set_intr`, in a run with a device handler.
    Intr,
}

struct Nothing;
impl DeviceIo for Nothing {
    fn access(&mut self, _: &DeviceRequest, _: &mut DeviceContext<'_>) -> DeviceResult {
        DeviceResult::Fallback
    }
}

fn machine(
    class: Class,
    model: CpuModel,
    subject: Subject,
    code: &[u8],
) -> (Vm, Vcpu, TierUpHandle) {
    let jit = JitBackend::new();
    let handle = jit.tier_up_handle();
    let mut vm = Vm::with_backend(VmConfig::flat(0x20000), Box::new(jit));
    vm.map(0, 0x20000, Prot::RWX, RegionKind::Ram).unwrap();
    vm.set_cpu_model(model);
    match subject {
        Subject::Mode(mode) => vm.set_machine_jit_for_test(mode),
        Subject::Background(t1) => {
            vm.set_machine_jit_for_test(MachineJitMode::Off);
            vm.set_tier_up_after(Some(t1));
            vm.set_tier_up_background(true);
        }
    }
    vm.write_bytes(CODE, code).unwrap();
    // A delivered interrupt stops at HLT: the real-mode vector and the
    // 32-bit interrupt gate (SDM Vol 3A §6.11) of every class.
    vm.write_bytes(0x6000, &[0xf4]).unwrap();
    let vector = 0x31;
    let v86 = matches!(class, Class::V86 | Class::PagedV86);
    if v86 {
        vm.set_exception_delivery(ExceptionDelivery::InGuest);
        let gate = 0x6000u64 | 8 << 16 | 0xee << 40;
        for vector in 0..0x100 {
            vm.write_bytes(0x3000 + 8 * vector, &gate.to_le_bytes())
                .unwrap();
        }
        // Flat ring-0 code and data (SDM Vol 3A §3.4.5), and the 32-bit TSS.
        vm.write_bytes(0x508, &0x00cf_9b00_0000_ffffu64.to_le_bytes())
            .unwrap();
        vm.write_bytes(0x510, &0x00cf_9300_0000_ffffu64.to_le_bytes())
            .unwrap();
        vm.write_bytes(0x3804, &0x7ff0u32.to_le_bytes()).unwrap();
        vm.write_bytes(0x3808, &0x10u32.to_le_bytes()).unwrap();
        vm.write_bytes(0x1000, &0x2007u32.to_le_bytes()).unwrap();
        for page in 0..0x20u32 {
            vm.write_bytes(
                0x2000 + 4 * u64::from(page),
                &(page << 12 | 0x67).to_le_bytes(),
            )
            .unwrap();
        }
    } else {
        vm.write_bytes(4 * vector, &0x6000u32.to_le_bytes())
            .unwrap();
    }
    let mut cpu = vm.new_vcpu();
    // Selectors of 0: the real-mode and the V86 caches alike (SDM Vol 3B
    // §20.1.1).
    cpu.cpu = CpuState::legacy_real_entry([0; 6]);
    let s = &mut cpu.cpu;
    s.rip = CODE;
    s.gpr[4] = 0x7000;
    if class == Class::BigReal {
        s.legacy.segments[1].limit = u32::MAX;
    }
    if v86 {
        s.legacy.cr0 = 0x11 | u32::from(class == Class::PagedV86) << 31;
        s.legacy.cr3 = 0x1000;
        s.legacy.cpl = 3;
        s.rflags_system = 1 << 17 | 3 << 12;
        s.legacy.idtr.base = 0x3000;
        s.legacy.idtr.limit = 0x7ff;
        s.legacy.gdtr.base = 0x500;
        s.legacy.gdtr.limit = 0x1ff;
        s.legacy.tr.selector = 0x88;
        s.legacy.tr.cache.base = 0x3800;
        s.legacy.tr.cache.limit = 0x67;
        s.legacy.tr.cache.attributes = 0x8b;
    }
    (vm, cpu, handle)
}

/// `jmp +0` into a block whose instruction 2 sets IF, then ADD and NOP up to
/// the block's end and HLT. Returns also the step of the first ready boundary.
fn program(popf: bool) -> (Vec<u8>, u64) {
    let mut code = vec![0xeb, 0];
    // INC AX, then PUSH 0202h; POPF or STI.
    code.push(0x40);
    if popf {
        code.extend([0x68, 0x02, 0x02, 0x9d]);
    } else {
        code.extend([0x43, 0xfb]);
    }
    code.extend([0x40; 8]);
    code.push(0xf4);
    // JMP, INC, then PUSH and POPF (ready after it), or INC, STI and its
    // shadow's INC.
    (code, if popf { 4 } else { 5 })
}

#[test]
fn a_chained_block_that_sets_if_stops_at_the_first_ready_boundary() {
    let mut chained = 0;
    for model in [CpuModel::I80386, CpuModel::I80486Dx] {
        for class in [Class::Real, Class::BigReal, Class::V86, Class::PagedV86] {
            for popf in [false, true] {
                let (code, ready) = program(popf);
                for input in [Input::Stop, Input::Irq, Input::Intr] {
                    for mode in [
                        Subject::Mode(MachineJitMode::Forced),
                        Subject::Mode(MachineJitMode::Delayed(1)),
                        Subject::Mode(MachineJitMode::Scripted(7)),
                        Subject::Background(1),
                    ] {
                        for chains in [true, false] {
                            chained += run(model, class, popf, &code, ready, input, mode, chains);
                        }
                    }
                }
            }
        }
    }
    assert!(chained > 0, "no chain reached the block that sets IF");
}

#[allow(clippy::too_many_arguments)]
fn run(
    model: CpuModel,
    class: Class,
    popf: bool,
    code: &[u8],
    ready: u64,
    input: Input,
    mode: Subject,
    chains: bool,
) -> u64 {
    let (avm, mut a, _) = machine(class, model, Subject::Mode(MachineJitMode::Off), code);
    let (mut bvm, mut b, handle) = machine(class, model, mode, code);
    bvm.set_machine_chains_for_test(chains);
    let initial = a.cpu.clone();
    let before = |c: &Vcpu| c.machine_jit_counters_for_test().chained;
    // Warm passes with no input: units compile and the JMP's link fills.
    for pass in 0..6 {
        for (vm, cpu) in [(&avm, &mut a), (&bvm, &mut b)] {
            cpu.cpu = initial.clone();
            let stop = cpu.run_steps(vm, 100, StepOptions::default()).unwrap();
            assert!(
                matches!(stop.stop(), StepStop::Exit(Exit::Hlt)),
                "{class:?} warm pass {pass}: {stop:?} {:?}",
                cpu.cpu.legacy
            );
        }
        assert_eq!(live(&a.cpu), live(&b.cpu));
        if matches!(mode, Subject::Background(_)) {
            handle.wait_idle();
        }
    }
    let warm = before(&b);
    let mut edges = 0;
    for budget in [100, 1, 2, 3, 4, 5, 6, 7, 100] {
        let what = format!(
            "{model:?} {class:?} popf={popf} {input:?} {mode:?} chains={chains} budget {budget}"
        );
        let mut results = Vec::new();
        for (vm, cpu) in [(&avm, &mut a), (&bvm, &mut b)] {
            cpu.cpu = initial.clone();
            cpu.set_intr(input == Input::Intr);
            if input == Input::Irq {
                cpu.inject_irq(0x31);
            }
            let mut calls = Vec::new();
            for _ in 0..4 {
                let options = StepOptions::default().with_stop_when_irq_ready(input == Input::Stop);
                let device: Option<&mut dyn DeviceIo> = if input == Input::Intr {
                    Some(&mut Nothing)
                } else {
                    None
                };
                let run = cpu
                    .run_steps_with_devices(vm, budget, options, device)
                    .unwrap();
                calls.push((
                    format!("{run:?}"),
                    live(&cpu.cpu),
                    cpu.retired_instructions(),
                    cpu.irq_ready(),
                ));
                if !matches!(run.stop(), StepStop::Exit(Exit::BudgetExhausted)) {
                    break;
                }
            }
            results.push(calls);
            // An IRQ still pending would be the next pass's.
            while cpu.has_pending_irq() {
                cpu.cpu = initial.clone();
                cpu.cpu.flags.if_ = true;
                let _ = cpu.run_steps(vm, 2, StepOptions::default()).unwrap();
            }
        }
        assert_eq!(results[0], results[1], "{what}");
        if budget == 100 {
            let steps = |text: &str| text.contains(&format!("steps: {ready},"));
            if input != Input::Irq {
                assert!(steps(&results[0][0].0), "{what}: {:?}", results[0][0].0);
            }
            edges = before(&b) - warm;
        }
    }
    if !chains {
        assert_eq!(edges, 0);
    }
    if chains && mode == Subject::Mode(MachineJitMode::Forced) {
        assert!(
            edges > 0,
            "{model:?} {class:?} popf={popf} {input:?}: no chain"
        );
    }
    edges
}
