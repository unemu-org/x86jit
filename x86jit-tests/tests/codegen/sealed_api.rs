//! The public VM boundary owns translation invalidation.
use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc,
};
use x86jit_core::{
    Backend, CachedBlock, CompiledPtr, Exit, GuestUnit, InterpreterBackend, IrBlock,
    MemConsistency, Prot, Reg, RegionKind, Vcpu, Vm, VmConfig,
};
use x86jit_cranelift::JitBackend;

struct Probe {
    calls: Arc<AtomicUsize>,
}

// SAFETY: the probe returns owned interpreter IR and never supplies executable code.
unsafe impl Backend for Probe {
    fn compiles_machine(&self) -> bool {
        true
    }

    fn materialize(
        &self,
        ir: &IrBlock,
        consistency: MemConsistency,
        mmio: Option<(u64, u64)>,
        guest_base: u64,
    ) -> CachedBlock {
        self.calls.fetch_add(1, Ordering::Relaxed);
        InterpreterBackend.materialize(ir, consistency, mmio, guest_base)
    }

    fn materialize_machine(
        &self,
        _: &IrBlock,
        _: MemConsistency,
        _: u64,
        _: GuestUnit,
    ) -> Option<CompiledPtr> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        None
    }
}

#[test]
fn backend_swap_discards_compiled_units_and_idle_vcpu_predictions() {
    let mut vm = Vm::with_backend(VmConfig::flat(0x4000), Box::new(JitBackend::new()));
    vm.map(0x1000, 0x1000, Prot::RX, RegionKind::Ram).unwrap();
    vm.write_bytes(0x1000, b"\xb8\x07\x00\x00\x00\xf4").unwrap();
    let mut cpus = [vm.new_vcpu(), vm.new_vcpu()];
    for cpu in &mut cpus {
        cpu.set_reg(Reg::Rip, 0x1000);
        assert!(matches!(cpu.run(&vm, Some(8)), Exit::Hlt));
    }
    assert!(vm.cache_stats().compiled_entries > 0);
    assert!(vm.memory().is_code_page(1));
    let calls = Arc::new(AtomicUsize::new(0));
    vm.set_backend(Box::new(Probe {
        calls: calls.clone(),
    }));
    assert!(vm.backend().compiles_machine());
    assert_eq!(vm.cache_stats().compiled_entries, 0);
    assert!(!vm.memory().is_code_page(1));
    for cpu in &mut cpus {
        cpu.set_reg(Reg::Rip, 0x1000);
        cpu.set_reg(Reg::Rax, 0);
        assert!(matches!(cpu.run(&vm, Some(8)), Exit::Hlt));
        assert_eq!(cpu.reg(Reg::Rax), 7);
        assert_eq!(
            calls.load(Ordering::Relaxed),
            1,
            "each idle vCPU must use the replacement, never its old compiled entry"
        );
    }
    assert_eq!(vm.cache_stats().compiled_entries, 0);
}

#[test]
fn memory_inspection_exposes_sparse_and_code_page_state() {
    let mut vm = Vm::sparse(VmConfig::flat(0x4000)).unwrap();
    assert!(vm.memory().is_sparse());
    assert!(!vm.memory().is_code_page(1));
    vm.map(0x1000, 0x1000, Prot::RX, RegionKind::Ram).unwrap();
    vm.write_bytes(0x1000, &[0xf4]).unwrap();
    let mut cpu = vm.new_vcpu();
    cpu.set_reg(Reg::Rip, 0x1000);
    assert!(matches!(cpu.run(&vm, Some(8)), Exit::Hlt));
    assert!(vm.memory().is_code_page(1));
}

#[test]
fn mapping_trap_expands_compiled_window_and_invalidates_private_entries() {
    let mut vm = Vm::with_backend(VmConfig::flat(0x5000), Box::new(JitBackend::new()));
    vm.map(0x1000, 0x1000, Prot::RX, RegionKind::Ram).unwrap();
    vm.map(0x2000, 0x1000, Prot::RW, RegionKind::Ram).unwrap();
    vm.write_bytes(0x1000, b"\x48\x8b\x07\xf4").unwrap();
    vm.write_bytes(0x2000, &42u64.to_le_bytes()).unwrap();
    let mut cpu = vm.new_vcpu();
    for _ in 0..2 {
        cpu.set_reg(Reg::Rip, 0x1000);
        cpu.set_reg(Reg::Rdi, 0x2000);
        assert!(matches!(cpu.run(&vm, Some(8)), Exit::Hlt));
        assert_eq!(cpu.reg(Reg::Rax), 42);
    }
    assert!(vm.cache_stats().compiled_entries > 0);
    vm.unmap(0x2000, 0x1000).unwrap();
    // The code's source bytes are elsewhere; only the Trap-window change
    // requires its eviction.
    assert!(vm.cache_stats().compiled_entries > 0);
    vm.map(0x2000, 0x1000, Prot::RW, RegionKind::Trap).unwrap();
    assert_eq!(vm.memory().trap_window(), Some((0x2000, 0x3000)));
    assert_eq!(vm.cache_stats().compiled_entries, 0);
    cpu.set_reg(Reg::Rip, 0x1000);
    assert!(matches!(
        cpu.run(&vm, Some(8)),
        Exit::MmioRead {
            addr: 0x2000,
            size: 8,
            ..
        }
    ));
}

#[test]
fn backend_swap_starts_a_new_code_space_notification_lifetime() {
    let mut vm = Vm::with_backend(VmConfig::flat(0x2000), Box::new(Exhausted));
    vm.map(0x1000, 0x1000, Prot::RX, RegionKind::Ram).unwrap();
    vm.write_bytes(0x1000, &[0xf4]).unwrap();
    let mut cpu = vm.new_vcpu();
    cpu.set_reg(Reg::Rip, 0x1000);
    assert!(matches!(
        cpu.run(&vm, Some(8)),
        Exit::CodeSpaceExhausted { .. }
    ));
    vm.set_backend(Box::new(InterpreterBackend));
    assert!(matches!(cpu.run(&vm, Some(8)), Exit::Hlt));
    vm.set_backend(Box::new(Exhausted));
    cpu.set_reg(Reg::Rip, 0x1000);
    assert!(matches!(
        cpu.run(&vm, Some(8)),
        Exit::CodeSpaceExhausted { .. }
    ));
    // An unreported old notification must not keep the replacement in its
    // outer dispatcher after a swap.
    vm.set_backend(Box::new(InterpreterBackend));
    let mut fresh = vm.new_vcpu();
    fresh.set_reg(Reg::Rip, 0x1000);
    vm.set_backend(Box::new(Exhausted));
    vm.set_backend(Box::new(InterpreterBackend));
    assert!(matches!(fresh.run(&vm, Some(8)), Exit::Hlt));
}

#[test]
fn real16_backend_swap_starts_a_new_code_space_notification_lifetime() {
    use x86jit_core::{CpuMode, StepOptions, StepStop};

    for stepped in [false, true] {
        let mut vm = Vm::with_backend(VmConfig::flat(0x10000), Box::new(Exhausted));
        vm.set_cpu_mode(CpuMode::Real16);
        vm.map(0x1000, 0x1000, Prot::RX, RegionKind::Ram).unwrap();
        vm.write_bytes(0x1000, &[0xf4]).unwrap();
        let mut cpu = vm.new_vcpu();
        cpu.set_reg(Reg::Rip, 0x1000);
        let mut run = |vm: &Vm| {
            if stepped {
                match cpu.run_steps(vm, 8, StepOptions::default()).unwrap().stop() {
                    StepStop::Exit(exit) => exit.clone(),
                    stop => panic!("{stop:?}"),
                }
            } else {
                cpu.run(vm, Some(8))
            }
        };
        assert!(matches!(run(&vm), Exit::CodeSpaceExhausted { .. }));
        vm.set_backend(Box::new(InterpreterBackend));
        assert!(matches!(run(&vm), Exit::Hlt));
        vm.set_backend(Box::new(Exhausted));
        assert!(matches!(run(&vm), Exit::CodeSpaceExhausted { .. }));
    }
}

struct Exhausted;
// SAFETY: this backend only interprets and owns no executable storage or workers.
unsafe impl Backend for Exhausted {
    fn code_space_exhausted(&self) -> bool {
        true
    }
    fn materialize(
        &self,
        ir: &IrBlock,
        consistency: MemConsistency,
        mmio: Option<(u64, u64)>,
        base: u64,
    ) -> CachedBlock {
        InterpreterBackend.materialize(ir, consistency, mmio, base)
    }
    fn register_dispatch_word(&self, word: &Arc<std::sync::atomic::AtomicU64>) {
        word.fetch_or(x86jit_core::vm::CODE_SPACE_EXHAUSTED, Ordering::Release);
    }
}

#[test]
fn foreign_backend_swap_does_not_stall_a_warm_compiled_entry() {
    let mut a = Vm::new(VmConfig::flat(0x2000));
    let mut b = Vm::with_backend(VmConfig::flat(0x2000), Box::new(JitBackend::new()));
    b.map(0x1000, 0x1000, Prot::RX, RegionKind::Ram).unwrap();
    b.write_bytes(0x1000, b"\xb8\x07\x00\x00\x00\xf4").unwrap();
    let mut cpu = a.new_vcpu();
    cpu.set_reg(Reg::Rip, 0x1000);
    assert!(matches!(cpu.run(&b, Some(8)), Exit::Hlt));
    assert!(b.cache_stats().compiled_entries > 0);
    a.set_backend(Box::new(Exhausted));
    let mut cpu = run_healthy_with_deadline(cpu, b);
    // Ignoring A's notification in B must not consume A's own exhaustion exit.
    assert!(matches!(
        cpu.run(&a, Some(8)),
        Exit::CodeSpaceExhausted { .. }
    ));
}

#[test]
fn foreign_backend_exhaustion_without_replacement_does_not_stall_a_warm_entry() {
    let jit = JitBackend::new();
    jit.set_compile_limit(0);
    let mut a = Vm::with_backend(VmConfig::flat(0x2000), Box::new(jit));
    a.map(0x1000, 0x1000, Prot::RX, RegionKind::Ram).unwrap();
    a.write_bytes(0x1000, &[0xf4]).unwrap();
    let mut b = Vm::with_backend(VmConfig::flat(0x2000), Box::new(JitBackend::new()));
    b.map(0x1000, 0x1000, Prot::RX, RegionKind::Ram).unwrap();
    b.write_bytes(0x1000, b"\xb8\x07\x00\x00\x00\xf4").unwrap();
    let mut cpu = a.new_vcpu();
    cpu.set_reg(Reg::Rip, 0x1000);
    assert!(matches!(cpu.run(&b, Some(8)), Exit::Hlt));
    assert!(b.cache_stats().compiled_entries > 0);
    let mut other = a.new_vcpu();
    other.set_reg(Reg::Rip, 0x1000);
    assert!(matches!(
        other.run(&a, Some(8)),
        Exit::CodeSpaceExhausted { .. }
    ));
    let mut cpu = run_healthy_with_deadline(cpu, b);
    assert!(matches!(
        cpu.run(&a, Some(8)),
        Exit::CodeSpaceExhausted { .. }
    ));
}

fn run_healthy_with_deadline(mut cpu: Vcpu, b: Vm) -> Vcpu {
    cpu.set_reg(Reg::Rip, 0x1000);
    cpu.set_reg(Reg::Rax, 0);
    let request = cpu.exit_request();
    let (send, receive) = std::sync::mpsc::channel();
    let worker = std::thread::spawn(move || {
        let exit = cpu.run(&b, Some(8));
        send.send((cpu, exit)).unwrap();
    });
    let result = receive.recv_timeout(std::time::Duration::from_secs(5));
    if result.is_err() {
        // Stop a stalled dispatch loop so a failing witness leaves no busy thread.
        request.request_exit();
        if receive
            .recv_timeout(std::time::Duration::from_secs(5))
            .is_ok()
        {
            worker.join().unwrap();
        }
        panic!("a foreign exhaustion notification stalled a bounded compiled run");
    }
    worker.join().unwrap();
    let (cpu, exit) = result.unwrap();
    assert!(matches!(exit, Exit::Hlt), "{exit:?}");
    assert_eq!(cpu.reg(Reg::Rax), 7);
    cpu
}
