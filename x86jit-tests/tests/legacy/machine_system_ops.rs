//! xj-to9.79: compiled Flat32 Machine blocks complete CLI, STI, IN, OUT,
//! PUSHF and POPF, each a singleton block outside the ordinary walk. Each
//! program runs on two machines with the same recording port handler: the
//! reference interprets, the subject compiles (forced, forced with chains
//! off, or the production background configuration). After every call the
//! state, the RAM, the step result, the retired count and the device
//! transcript (every request, with its positions) must agree.
//!
//! The ports cover a handled access, one whose handler raises INTR (its
//! result settles at the re-execution's exit, the handler called once), a
//! Fallback and an unregistered port (both exits to the embedder), and a
//! DeviceFault. Interrupts come either from an INTR line the harness raises
//! at a fixed step interval, or from an embedder interrupt controller that
//! runs with `StepOptions::with_stop_when_irq_ready` until the vCPU can take
//! its request; both meet the STI shadow and the IF a POPF restores. At CPL 3
//! with IOPL 0, IN and CLI raise #GP(0) through the interpreter.
#[path = "../support/descriptor_fixture.rs"]
#[allow(dead_code)]
mod fixture;
use fixture::descriptor;
use iced_x86::code_asm::*;
use x86jit_core::{
    CpuModel, DeviceContext, DeviceError, DeviceIo, DeviceRange, DeviceRequest, DeviceResult,
    DeviceStop, ExceptionDelivery, Exit, MachineJitCounters, MachineJitMode, PortDir, Prot,
    RegionKind, StepOptions, StepStop, Vcpu, Vm, VmConfig,
};
use x86jit_cranelift::JitBackend;

const SIZE: u64 = 0x20000;
const MAIN: u64 = 0x1000;
const HANDLER: u64 = 0x1800;
const IDT: u64 = 0x2800;
const TICKS: u64 = 0x5000;
const TRAPS: u64 = 0x5004;
const DEBUG_HANDLER: u64 = 0x1c00;
const VECTOR: u8 = 0x20;

/// Answers reads from the port and the request's position and records every
/// request. Port 61h raises INTR on every fifth read and 64h on every
/// third; 62h falls back; 63h returns DeviceFault on every fourth read.
#[derive(Default)]
struct Ports {
    requests: Vec<DeviceRequest>,
}

impl DeviceIo for Ports {
    fn access(&mut self, request: &DeviceRequest, context: &mut DeviceContext<'_>) -> DeviceResult {
        self.requests.push(request.clone());
        let n = self
            .requests
            .iter()
            .filter(|r| r.address == request.address)
            .count();
        match request.address {
            0x61 if n % 5 == 2 => context.set_intr(true),
            0x64 if n % 3 == 1 => context.set_intr(true),
            0x62 => return DeviceResult::Fallback,
            0x63 if n % 4 == 1 => return DeviceResult::DeviceFault(DeviceError::new(3)),
            _ => {}
        }
        DeviceResult::Handled(request.address ^ request.position.retired_instructions)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Subject {
    Interpreted,
    Forced,
    ForcedChainOff,
    Background,
}

#[derive(Clone, Copy, Default)]
struct Ring {
    user: bool,
    iopl: u8,
    /// Paging on, every page identity-mapped and user-writable through the
    /// directory at 3000h and the table at 4000h (80386 PRM §5.2 Figs.
    /// 5-8-10 pp. 5-7-9).
    paged: bool,
    /// Exceptions delivered through the IDT (the #DB of a POPF that set TF).
    in_guest: bool,
    i486: bool,
}

fn asm(at: u64, build: impl FnOnce(&mut CodeAssembler)) -> Vec<u8> {
    let mut a = CodeAssembler::new(32).unwrap();
    build(&mut a);
    a.assemble(at).unwrap()
}

/// The single-step handler: count, clear TF in the saved EFLAGS, IRETD.
fn debug_handler() -> Vec<u8> {
    asm(DEBUG_HANDLER, |a| {
        a.inc(dword_ptr(TRAPS as u32)).unwrap();
        a.and(dword_ptr(esp + 8), !0x100i32).unwrap();
        a.iretd().unwrap();
    })
}

/// The timer handler: count, end of interrupt at port 20h, IRETD.
fn handler() -> Vec<u8> {
    asm(HANDLER, |a| {
        a.push(eax).unwrap();
        a.inc(dword_ptr(TICKS as u32)).unwrap();
        a.mov(al, 0x20).unwrap();
        a.out(0x20, al).unwrap();
        a.pop(eax).unwrap();
        a.iretd().unwrap();
    })
}

/// Every port form and flag instruction in one loop: IN and OUT with imm8
/// and DX at 8, 16 and 32 bits; PUSHFD/CLI/POPFD restoring IF; CLI/STI with
/// the shadow and an STI with IF already set; a POPFD that toggles IOPL;
/// 16-bit PUSHF/POPF. Inside both IF = 0 windows a read of port 64h raises
/// INTR every third time, so the POPFD and the STI that set IF meet an
/// asserted INTR: it is taken after the POPFD and after the instruction
/// that follows the STI (SDM Vol 2B §4.3 STI).
fn program(iterations: u32) -> Vec<u8> {
    asm(MAIN, |a| {
        let mut top = a.create_label();
        a.sti().unwrap();
        a.mov(ebp, iterations).unwrap();
        a.set_label(&mut top).unwrap();
        a.in_(al, 0x60).unwrap();
        a.movzx(ebx, al).unwrap();
        a.add(esi, ebx).unwrap();
        a.mov(dx, 0x3c8).unwrap();
        a.out(dx, al).unwrap();
        a.inc(dx).unwrap();
        a.in_(ax, dx).unwrap();
        a.add(esi, eax).unwrap();
        a.out(dx, eax).unwrap();
        a.in_(eax, 0x61).unwrap();
        a.add(edi, eax).unwrap();
        a.in_(al, 0x62).unwrap();
        a.add(esi, eax).unwrap();
        a.out(0x62, al).unwrap();
        a.in_(al, 0x63).unwrap();
        a.add(edi, eax).unwrap();
        a.out(0x80, al).unwrap();
        a.in_(ax, 0x81).unwrap();
        a.add(esi, eax).unwrap();
        a.pushfd().unwrap();
        a.cli().unwrap();
        a.in_(al, 0x64).unwrap();
        a.add(ecx, esi).unwrap();
        a.xor(ecx, edi).unwrap();
        a.popfd().unwrap();
        a.add(esi, 1).unwrap();
        a.cli().unwrap();
        a.in_(al, 0x64).unwrap();
        a.add(eax, ecx).unwrap();
        a.sti().unwrap();
        a.inc(ebx).unwrap();
        a.sti().unwrap();
        a.pushfd().unwrap();
        a.pop(eax).unwrap();
        a.xor(eax, 0x3000).unwrap();
        a.push(eax).unwrap();
        a.popfd().unwrap();
        a.pushf().unwrap();
        a.add(word_ptr(esp), 1).unwrap();
        a.popf().unwrap();
        a.dec(ebp).unwrap();
        a.jne(top).unwrap();
        a.cli().unwrap();
        a.hlt().unwrap();
    })
}

fn machine(code: &[u8], subject: Subject, ring: Ring) -> (Vm, Vcpu) {
    let mut vm = Vm::with_backend(VmConfig::flat(SIZE), Box::new(JitBackend::new()));
    vm.map(0, SIZE as usize, Prot::RWX, RegionKind::Ram)
        .unwrap();
    vm.set_cpu_model(if ring.i486 {
        CpuModel::I80486Dx
    } else {
        CpuModel::I80386
    });
    vm.set_exception_delivery(if ring.in_guest {
        ExceptionDelivery::InGuest
    } else {
        ExceptionDelivery::Outward
    });
    for ports in [0x20..0x22, 0x60..0x65, 0x3c8..0x3ca] {
        vm.register_device_range(DeviceRange::Ports(ports)).unwrap();
    }
    match subject {
        Subject::Interpreted => vm.set_machine_jit_for_test(MachineJitMode::Off),
        Subject::Forced => vm.set_machine_jit_for_test(MachineJitMode::Forced),
        Subject::ForcedChainOff => {
            vm.set_machine_jit_for_test(MachineJitMode::Forced);
            vm.set_machine_chains_for_test(false);
        }
        Subject::Background => {
            vm.set_machine_jit_for_test(MachineJitMode::Off);
            vm.set_tier_up_after(Some(2));
            vm.set_tier_up_background(true);
        }
    }
    vm.write_bytes(MAIN, code).unwrap();
    vm.write_bytes(HANDLER, &handler()).unwrap();
    descriptor(&vm, 0x2008, 0, u32::MAX, 0xc09b);
    descriptor(&vm, 0x2010, 0, u32::MAX, 0xc093);
    // 80386 PRM §9.5: a 32-bit interrupt gate.
    let gate = [HANDLER as u8, (HANDLER >> 8) as u8, 8, 0, 0, 0x8e, 0, 0];
    vm.write_bytes(IDT + u64::from(VECTOR) * 8, &gate).unwrap();
    // Vector 1, #DB: the single-step trap's handler (`debug_handler`).
    let gate = [
        DEBUG_HANDLER as u8,
        (DEBUG_HANDLER >> 8) as u8,
        8,
        0,
        0,
        0x8e,
        0,
        0,
    ];
    vm.write_bytes(IDT + 8, &gate).unwrap();
    vm.write_bytes(DEBUG_HANDLER, &debug_handler()).unwrap();
    let mut cpu = vm.new_vcpu();
    cpu.cpu.rip = MAIN;
    cpu.cpu.legacy.cr0 = 1;
    cpu.cpu.legacy.gdtr.base = 0x2000;
    cpu.cpu.legacy.gdtr.limit = 0x2f;
    cpu.cpu.legacy.idtr.base = IDT as u32;
    cpu.cpu.legacy.idtr.limit = 0x7ff;
    for (i, cache) in cpu.cpu.legacy.segments.iter_mut().enumerate() {
        cache.base = 0;
        cache.limit = u32::MAX;
        cache.attributes = if i == 0 { 0x409b } else { 0x4093 };
    }
    cpu.cpu.cs = 8;
    cpu.cpu.ds = 16;
    cpu.cpu.es = 16;
    cpu.cpu.ss = 16;
    if ring.user {
        // DPL 3 caches and descriptors, RPL 3 selectors (SDM Vol 3A §5.5).
        cpu.cpu.legacy.cpl = 3;
        for cache in cpu.cpu.legacy.segments.iter_mut() {
            cache.attributes |= 0x60;
        }
        cpu.cpu.cs = 8 | 3;
        cpu.cpu.ds = 16 | 3;
        cpu.cpu.es = 16 | 3;
        cpu.cpu.ss = 16 | 3;
        descriptor(&vm, 0x2008, 0, u32::MAX, 0xc0fb);
        descriptor(&vm, 0x2010, 0, u32::MAX, 0xc0f3);
    }
    // EFLAGS.IOPL, bits 13:12 (SDM Vol 1 §3.4.3.3).
    cpu.cpu.rflags_system |= u64::from(ring.iopl) << 12;
    if ring.paged {
        vm.write_bytes(0x3000, &0x4007u32.to_le_bytes()).unwrap();
        for page in 0..SIZE >> 12 {
            vm.write_bytes(0x4000 + 4 * page, &((page << 12) as u32 | 7).to_le_bytes())
                .unwrap();
        }
        cpu.cpu.legacy.cr0 = 0x8000_0001;
        cpu.cpu.legacy.cr3 = 0x3000;
    }
    cpu.cpu.gpr[4] = 0x8000;
    (vm, cpu)
}

/// How the harness raises interrupts.
#[derive(Clone, Copy, Debug)]
enum Irq {
    /// The INTR line, asserted every this many steps; a run stops at
    /// `IntrReady` and the harness injects the vector.
    Line(u64),
    /// An interrupt controller with a request every this many steps,
    /// injected once `irq_ready`; until then each call runs with
    /// `with_stop_when_irq_ready`.
    Controller(u64),
}

/// Run reference and subject in lockstep with this budget until HLT or an
/// exception exit, which is returned with the subject's counters.
fn lockstep(
    code: &[u8],
    subject: Subject,
    ring: Ring,
    budget: u64,
    irq: Irq,
) -> (Exit, MachineJitCounters, Vcpu) {
    let (bvm, mut b) = machine(code, Subject::Interpreted, ring);
    let (avm, mut a) = machine(code, subject, ring);
    a.enable_class_census_for_test();
    let (mut ad, mut bd) = (Ports::default(), Ports::default());
    let period = match irq {
        Irq::Line(n) | Irq::Controller(n) => n,
    };
    let mut next_tick = period;
    let mut requested = false;
    let mut steps = 0;
    for call in 0..200_000 {
        let what = format!("{subject:?} {irq:?} budget {budget} call {call}");
        if matches!(irq, Irq::Controller(_)) {
            assert_eq!(a.irq_ready(), b.irq_ready(), "{what}");
            if requested && b.irq_ready() {
                a.inject_irq(VECTOR);
                b.inject_irq(VECTOR);
                requested = false;
            }
        }
        let options = StepOptions::default().with_stop_when_irq_ready(requested);
        let ar = a
            .run_steps_with_devices(&avm, budget, options, Some(&mut ad))
            .unwrap();
        let br = b
            .run_steps_with_devices(&bvm, budget, options, Some(&mut bd))
            .unwrap();
        assert_eq!(
            format!("{:?}", ar.stop()),
            format!("{:?}", br.stop()),
            "{what}"
        );
        assert_eq!(ar.steps(), br.steps(), "{what}");
        assert_eq!(format!("{:?}", a.cpu), format!("{:?}", b.cpu), "{what}");
        assert_eq!(a.retired_instructions(), b.retired_instructions(), "{what}");
        assert_eq!(
            ad.requests, bd.requests,
            "{what}: device transcripts differ"
        );
        let mut am = vec![0; SIZE as usize];
        let mut bm = vec![0; SIZE as usize];
        avm.read_bytes(0, &mut am).unwrap();
        bvm.read_bytes(0, &mut bm).unwrap();
        assert!(am == bm, "{what}: RAM differs");
        steps += ar.steps();
        match ar.into_stop() {
            StepStop::Exit(Exit::BudgetExhausted) => {}
            StepStop::IrqReady => {}
            StepStop::Exit(Exit::Device(DeviceStop::IntrReady)) => {
                for cpu in [&mut a, &mut b] {
                    cpu.inject_irq(VECTOR);
                    cpu.set_intr(false);
                }
            }
            StepStop::Exit(Exit::Device(DeviceStop::Fault { .. })) => {
                let value = a.retired_instructions() ^ 0x5a;
                assert!(a.complete_device_fault(value), "{what}");
                assert!(b.complete_device_fault(value), "{what}");
            }
            StepStop::Exit(Exit::PortIo { port, dir, .. }) => {
                if dir == PortDir::In {
                    let value = u64::from(port) ^ a.retired_instructions();
                    a.complete_port_in(value);
                    b.complete_port_in(value);
                }
            }
            StepStop::Exit(exit @ (Exit::Hlt | Exit::Exception { .. })) => {
                let c = a.machine_jit_counters_for_test();
                return (exit, c, a);
            }
            other => panic!("{what}: {other:?}"),
        }
        while steps >= next_tick {
            match irq {
                Irq::Line(_) => {
                    a.set_intr(true);
                    b.set_intr(true);
                }
                Irq::Controller(_) => requested = true,
            }
            next_tick += period;
        }
    }
    panic!("{subject:?} {irq:?} budget {budget}: the program did not end");
}

/// The class census rows of the E2 walk refusals that name a lowered
/// instruction, for a subject that compiles at the first execution: none
/// for CLI, STI, PUSHF and POPF. A port access is refused while the run has
/// no in-block hook, which a vCPU asks for at its first served port
/// (`Compiling::ports_wanted`), so only the first run's accesses (at most
/// a few iterations) and the unregistered ports 80h (OUT imm8, 1 byte) and
/// 81h (IN imm8, 2 bytes) stay interpreted.
fn lowered_walk_refusals(cpu: &Vcpu) -> Vec<String> {
    cpu.class_census_for_test()
        .unwrap()
        .classes
        .into_iter()
        .filter(|((row, class), (turns, _))| {
            let class = class.trim_start_matches("paged ");
            let port = class.starts_with("IN ") || class.starts_with("OUT ");
            let unregistered = class == "OUT imm8 size 1" || class == "IN imm8 size 2";
            row.starts_with("E2 walk")
                && if port {
                    !unregistered && *turns > 16
                } else {
                    ["CLI", "STI", "PUSHF", "POPF"]
                        .iter()
                        .any(|name| class.starts_with(name))
                }
        })
        .map(|((row, class), (turns, _))| format!("{row} / {class}: {turns}"))
        .collect()
}

#[test]
fn port_and_flag_instructions_equal_the_interpreter() {
    let code = program(150);
    for paged in [false, true] {
        let ring = Ring {
            paged,
            ..Ring::default()
        };
        for subject in [
            Subject::Forced,
            Subject::ForcedChainOff,
            Subject::Background,
        ] {
            for irq in [Irq::Line(97), Irq::Controller(131)] {
                for budget in [1, 2, 3, 7, 13, 64, 100_000] {
                    let (exit, c, a) = lockstep(&code, subject, ring, budget, irq);
                    assert!(matches!(exit, Exit::Hlt), "{exit:?}");
                    if subject != Subject::Background && budget >= 2 {
                        assert!(c.compiled_retired > 0, "{c:?}");
                        assert_eq!(c.paged_entries > 0, paged, "{c:?}");
                        let refused = lowered_walk_refusals(&a);
                        assert!(
                            refused.is_empty(),
                            "{subject:?} {irq:?} {budget}: {refused:?}"
                        );
                    }
                }
            }
        }
    }
}

/// Paged: the deferred singletons (a Fallback port, an INTR or DeviceFault
/// answer, a stack page the compiled view does not hold yet) take the paged
/// protected walk (`execute_paged`), and the handled ports complete in
/// compiled code with the interpreter's positions.
#[test]
fn paged_port_and_flag_instructions_run_compiled() {
    let ring = Ring {
        paged: true,
        ..Ring::default()
    };
    let (exit, c, _) = lockstep(&program(150), Subject::Forced, ring, 100_000, Irq::Line(97));
    assert!(matches!(exit, Exit::Hlt), "{exit:?}");
    assert!(c.paged_entries > 0 && c.helper_defers > 0, "{c:?}");
    assert!(c.compiled_retired > 150 * 30, "{c:?}");
}

/// Each iteration: POPFDs that set and clear NT and toggle AC and ID, then
/// one that sets TF, whose single-step trap is taken after the instruction
/// that follows it (SDM Vol 3B §18.3.1.4; 80386 PRM §12.3.1.4 p. 12-8); its
/// handler clears TF in the frame. The 80386 loads neither AC nor ID, and
/// an Intel486 without CPUID loads AC only (`model::EARLY_FLAGS_FIXED_ZERO`).
fn flags_program(iterations: u32) -> Vec<u8> {
    asm(MAIN, |a| {
        let mut top = a.create_label();
        a.mov(ebp, iterations).unwrap();
        a.set_label(&mut top).unwrap();
        for bit in [0x4000u32, 0x4000, 0x4_0000, 0x20_0000] {
            a.pushfd().unwrap();
            a.xor(dword_ptr(esp), bit as i32).unwrap();
            a.popfd().unwrap();
            a.add(eax, ebp).unwrap();
        }
        a.pushfd().unwrap();
        a.or(dword_ptr(esp), 0x100).unwrap();
        a.popfd().unwrap();
        a.add(ebx, eax).unwrap();
        a.inc(ecx).unwrap();
        a.dec(ebp).unwrap();
        a.jne(top).unwrap();
        a.hlt().unwrap();
    })
}

/// A POPF that changes a system flag returns at a boundary with the
/// interpreted walk's outcome: a context change for NT, the trap after the
/// next instruction for TF, paged and unpaged, on the 80386 and Intel486.
#[test]
fn popf_of_tf_nt_ac_and_id_equals_the_interpreter() {
    let code = flags_program(40);
    for i486 in [false, true] {
        for paged in [false, true] {
            let ring = Ring {
                paged,
                in_guest: true,
                i486,
                ..Ring::default()
            };
            for subject in [
                Subject::Forced,
                Subject::ForcedChainOff,
                Subject::Background,
            ] {
                for budget in [1, 2, 3, 7, 64, 100_000] {
                    let (exit, c, _) = lockstep(&code, subject, ring, budget, Irq::Line(1 << 40));
                    assert!(matches!(exit, Exit::Hlt), "{exit:?}");
                    if subject == Subject::Forced && budget >= 64 {
                        let boundary = MachineJitCounters::CHAIN_END_NAMES
                            .iter()
                            .position(|name| *name == "boundary")
                            .unwrap();
                        // NT twice and TF; on the Intel486 also AC (this
                        // model has no CPUID, so ID does not load).
                        let per = if i486 { 4 } else { 3 };
                        assert!(c.chain_ends[boundary] >= per * 40, "{i486} {paged}: {c:?}");
                    }
                }
            }
        }
    }
}

/// The lowered instructions complete in compiled code: their blocks chain,
/// a handled port access continues the block, and the STI and POPF that set
/// IF return to the dispatcher at the boundary after them.
#[test]
fn port_and_flag_instructions_run_compiled() {
    let (exit, c, _) = lockstep(
        &program(150),
        Subject::Forced,
        Ring::default(),
        100_000,
        Irq::Line(97),
    );
    assert!(matches!(exit, Exit::Hlt), "{exit:?}");
    let boundary = MachineJitCounters::CHAIN_END_NAMES
        .iter()
        .position(|name| *name == "boundary")
        .unwrap();
    // Per iteration: the POPFD that restores IF, the STI that sets it and
    // the POPFD that toggles IOPL return at a boundary.
    assert!(c.chain_ends[boundary] >= 3 * 150, "{c:?}");
    assert!(c.chained > 0, "{c:?}");
    // The deferred port accesses: Fallback (two), the unregistered ports
    // (two), the INTR and DeviceFault answers; the handled ones complete.
    assert!(c.helper_defers <= 150 * 6 + 150 / 2, "{c:?}");
    assert!(c.compiled_retired > 150 * 30, "{c:?}");
}

/// CPL 3: with IOPL 3 the instructions run compiled at CPL 3; with IOPL 0
/// the first IN raises #GP(0), and a CLI does, through the interpreter (SDM
/// Vol 2A CLI and IN, "Protected Mode Exceptions"; the 80386 consults the
/// I/O permission bitmap of a 386 TSS, which this TR does not name).
#[test]
fn iopl_denial_at_cpl_3_raises_gp_through_the_interpreter() {
    let user = asm(MAIN, |a| {
        let mut top = a.create_label();
        a.mov(ebp, 40u32).unwrap();
        a.set_label(&mut top).unwrap();
        a.in_(al, 0x60).unwrap();
        a.add(ebx, eax).unwrap();
        a.mov(dx, 0x3c8).unwrap();
        a.out(dx, al).unwrap();
        a.cli().unwrap();
        a.add(ecx, ebx).unwrap();
        a.sti().unwrap();
        a.dec(ebp).unwrap();
        a.jne(top).unwrap();
        // HLT at CPL 3 is #GP(0) (SDM Vol 2A HLT): the end of the program.
        a.hlt().unwrap();
    });
    let cli_first = asm(MAIN, |a| {
        a.cli().unwrap();
        a.hlt().unwrap();
    });
    for paged in [false, true] {
        for subject in [Subject::Forced, Subject::Background] {
            for budget in [1, 3, 64, 100_000] {
                let open = Ring {
                    user: true,
                    iopl: 3,
                    paged,
                    ..Ring::default()
                };
                let (exit, c, _) = lockstep(&user, subject, open, budget, Irq::Line(1 << 40));
                assert!(
                    matches!(exit, Exit::Exception { vector: 13, .. }),
                    "{exit:?}"
                );
                if subject == Subject::Forced && budget >= 64 {
                    assert!(c.compiled_retired_cpl3 > 40 * 3, "{c:?}");
                }
                let closed = Ring {
                    user: true,
                    iopl: 0,
                    paged,
                    ..Ring::default()
                };
                for code in [&user, &cli_first] {
                    let (exit, _, a) = lockstep(code, subject, closed, budget, Irq::Line(1 << 40));
                    assert!(
                        matches!(exit, Exit::Exception { vector: 13, .. }),
                        "{exit:?}"
                    );
                    assert_eq!(a.retired_instructions(), 1 - u64::from(code == &cli_first));
                }
            }
        }
    }
}
