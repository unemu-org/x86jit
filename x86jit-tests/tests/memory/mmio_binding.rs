//! MMIO answers belong to the request that produced them (spec.md §5.2).
use iced_x86::code_asm::*;
use x86jit_core::{
    Backend, CpuMode, Exit, InterpreterBackend, Prot, Reg, RegionKind, Vm, VmConfig,
};
use x86jit_cranelift::JitBackend;

const CODE: u64 = 0x1000;
const IO: u64 = 0x4000;
fn fixture(backend: Box<dyn Backend>, code: &[u8]) -> Vm {
    let mut vm = Vm::with_backend(VmConfig::flat(0x10000), backend);
    vm.map(0, 0x4000, Prot::RWX, RegionKind::Ram).unwrap();
    vm.map(IO, 0x1000, Prot::RW, RegionKind::Trap).unwrap();
    vm.write_bytes(CODE, code).unwrap();
    vm
}
fn request(exit: Exit, store: bool, addr: u64, size: u8) {
    match exit {
        Exit::MmioRead {
            addr: a, size: s, ..
        } if !store => assert_eq!((a, s), (addr, size)),
        Exit::MmioWrite {
            addr: a, size: s, ..
        } if store => assert_eq!((a, s), (addr, size)),
        other => panic!("expected MMIO {addr:#x}/{size}, got {other:?}"),
    }
}
fn complete(cpu: &mut x86jit_core::Vcpu, store: bool) {
    if store {
        cpu.complete_mmio_write();
    } else {
        cpu.complete_mmio_read(0x1234);
    }
}
fn redirected(backend: Box<dyn Backend>, store: bool) {
    let op = if store { 0x89 } else { 0x8b };
    let vm = fixture(backend, &[0x48, op, 0x03, 0x48, op, 0x03, 0xf4]);
    let mut cpu = vm.new_vcpu();
    cpu.set_reg(Reg::Rip, CODE);
    cpu.set_reg(Reg::Rbx, IO);
    request(cpu.run(&vm, None), store, IO, 8);
    cpu.set_reg(Reg::Rip, CODE + 3);
    complete(&mut cpu, store);
    request(cpu.run(&vm, None), store, IO, 8);
    complete(&mut cpu, store);
    assert!(matches!(cpu.run(&vm, None), Exit::Hlt));
}
fn changed_transfer(backend: Box<dyn Backend>, store: bool, address: bool) {
    let mut a = CodeAssembler::new(64).unwrap();
    // SDM Vol 2B, MOVDQU/VMOVDQU8/16/32/64, Operation (EVEX masked forms).
    if store {
        a.vmovdqu64(zmmword_ptr(rbx).k1(), zmm0).unwrap();
    } else {
        a.vmovdqu64(zmm0.k1(), zmmword_ptr(rbx)).unwrap();
    }
    a.hlt().unwrap();
    let vm = fixture(backend, &a.assemble(CODE).unwrap());
    let mut cpu = vm.new_vcpu();
    cpu.set_reg(Reg::Rip, CODE);
    cpu.set_reg(Reg::Rbx, IO);
    cpu.set_kmask(1, 1);
    request(cpu.run(&vm, None), store, IO, 8);
    complete(&mut cpu, store);
    if address {
        cpu.set_reg(Reg::Rbx, IO + 8);
    } else {
        cpu.set_kmask(1, 2);
    }
    request(cpu.run(&vm, None), store, IO + 8, 8);
    complete(&mut cpu, store);
    assert!(matches!(cpu.run(&vm, None), Exit::Hlt));
}
macro_rules! cases {
    ($($name:ident: $backend:expr),*) => { $(
        mod $name {
            use super::*;
            #[test] fn redirected_read() { redirected(Box::new($backend),false); }
            #[test] fn redirected_write() { redirected(Box::new($backend),true); }
            #[test] fn changed_mask_read() { changed_transfer(Box::new($backend),false,false); }
            #[test] fn changed_mask_write() { changed_transfer(Box::new($backend),true,false); }
            #[test] fn changed_address_read() { changed_transfer(Box::new($backend),false,true); }
            #[test] fn changed_address_write() { changed_transfer(Box::new($backend),true,true); }
        }
    )* };
}
cases!(interp: InterpreterBackend, jit: JitBackend::new());

#[test]
fn changed_decode_mode() {
    // MOV AL,[RBX] / MOV AL,[BP+DI]: identical byte transfer, RIP and CS.
    let vm = fixture(Box::new(InterpreterBackend), &[0x8a, 0x03, 0xf4]);
    let mut cpu = vm.new_vcpu();
    cpu.set_reg(Reg::Rip, CODE);
    cpu.set_reg(Reg::Rbx, IO);
    cpu.set_reg(Reg::Rbp, IO);
    request(cpu.run(&vm, Some(1)), false, IO, 1);
    cpu.complete_mmio_read(0x5a);
    let mut info = x86jit_core::interp::RetireInfo::default();
    let result = x86jit_core::interp::step_one(
        vm.memory(),
        &mut cpu.cpu,
        CpuMode::Real16,
        &mut Vec::new(),
        &mut info,
    );
    match result {
        x86jit_core::StepResult::Exit(exit) => request(exit, false, IO, 1),
        _ => panic!("completion consumed across decode modes"),
    }
    assert_eq!(info.retired, 0);
}

fn ledger_changes(backend: Box<dyn Backend>, rewrite: bool, store: bool) {
    // SDM Vol 2B, MOVDQU, Operation: the unaligned operand has two quadwords.
    let op = if store { 0x7f } else { 0x6f };
    let mut vm = fixture(backend, &[0xf3, 0x0f, op, 0x03, 0xf4]);
    let mut cpu = vm.new_vcpu();
    cpu.set_reg(Reg::Rip, CODE);
    cpu.set_reg(Reg::Rbx, IO);
    request(cpu.run(&vm, None), store, IO, 8);
    complete(&mut cpu, store);
    request(cpu.run(&vm, None), store, IO + 8, 8);
    cpu.exit_request().request_exit();
    assert!(matches!(cpu.run(&vm, None), Exit::Interrupted));
    if rewrite {
        // Same destination and transfer width, different source-address register.
        vm.write_bytes(CODE + 3, &[0x01]).unwrap();
        cpu.set_reg(Reg::Rcx, IO);
        complete(&mut cpu, store);
        request(cpu.run(&vm, None), store, IO, 8);
    } else {
        vm.unmap(IO, 0x1000).unwrap();
        vm.map(IO, 0x1000, Prot::RW, RegionKind::Ram).unwrap();
        vm.write_bytes(IO, &[0xa5; 16]).unwrap();
        complete(&mut cpu, store);
        assert!(matches!(cpu.run(&vm, None), Exit::Hlt));
        if store {
            let mut bytes = [0; 16];
            vm.read_bytes(IO, &mut bytes).unwrap();
            assert_eq!(bytes, [0; 16]);
        } else {
            assert_eq!(cpu.xmm(0), u128::from_le_bytes([0xa5; 16]));
        }
    }
}

fn string_changed_operand(backend: Box<dyn Backend>) {
    // SDM Vol 2B, MOVS, Operation; REP completes each element before the next.
    let vm = fixture(backend, &[0xf3, 0xa4, 0xf4]);
    let mut cpu = vm.new_vcpu();
    cpu.set_reg(Reg::Rip, CODE);
    cpu.set_reg(Reg::Rsi, IO);
    cpu.set_reg(Reg::Rdi, IO + 0x100);
    cpu.set_reg(Reg::Rcx, 2);
    request(cpu.run(&vm, None), false, IO, 1);
    cpu.complete_mmio_read(0x33);
    request(cpu.run(&vm, None), true, IO + 0x100, 1);
    cpu.set_reg(Reg::Rsi, IO + 0x10);
    cpu.complete_mmio_write();
    request(cpu.run(&vm, None), false, IO + 0x10, 1);
    cpu.complete_mmio_read(0x44);
    request(cpu.run(&vm, None), true, IO + 0x100, 1);
    cpu.complete_mmio_write();
    request(cpu.run(&vm, None), false, IO + 0x11, 1);
    cpu.complete_mmio_read(0x55);
    request(cpu.run(&vm, None), true, IO + 0x101, 1);
    cpu.complete_mmio_write();
    assert!(matches!(cpu.run(&vm, None), Exit::Hlt));
    assert_eq!(cpu.reg(Reg::Rcx), 0);
}

fn unsolicited(backend: Box<dyn Backend>) {
    let vm = fixture(backend, &[0x48, 0x8b, 0x03, 0x48, 0x89, 0x03, 0xf4]);
    let mut cpu = vm.new_vcpu();
    cpu.set_reg(Reg::Rip, CODE);
    cpu.set_reg(Reg::Rbx, IO);
    cpu.complete_mmio_read(0xdead);
    cpu.complete_mmio_write();
    request(cpu.run(&vm, None), false, IO, 8);
    cpu.complete_mmio_write();
    request(cpu.run(&vm, None), false, IO, 8);
    cpu.complete_mmio_read(0x1234);
    request(cpu.run(&vm, None), true, IO, 8);
    assert_eq!(cpu.reg(Reg::Rax), 0x1234);
    cpu.complete_mmio_read(0xbeef);
    request(cpu.run(&vm, None), true, IO, 8);
    cpu.complete_mmio_write();
    assert!(matches!(cpu.run(&vm, None), Exit::Hlt));
}

macro_rules! ledger_cases {
    ($($name:ident: $backend:expr),*) => { $(
        mod $name {
            use super::*;
            #[test] fn rewritten_load() { ledger_changes(Box::new($backend),true,false); }
            #[test] fn rewritten_store() { ledger_changes(Box::new($backend),true,true); }
            #[test] fn remapped_load() { ledger_changes(Box::new($backend),false,false); }
            #[test] fn remapped_store() { ledger_changes(Box::new($backend),false,true); }
            #[test] fn rep_changed_operand() { string_changed_operand(Box::new($backend)); }
            #[test] fn no_request_and_wrong_direction() { unsolicited(Box::new($backend)); }
        }
    )* };
}
ledger_cases!(ledger_interp: InterpreterBackend, ledger_jit: JitBackend::new());

#[test]
fn machine_changed_transfer() {
    use x86jit_core::{CpuModel, SegmentId};
    for model in [
        CpuModel::I8088,
        CpuModel::I8086,
        CpuModel::NecV20,
        CpuModel::NecV30,
        CpuModel::I80286,
        CpuModel::I80386,
    ] {
        for store in [false, true] {
            let mut vm = fixture(
                Box::new(InterpreterBackend),
                &[if store { 0x88 } else { 0x8a }, 0x07, 0xf4],
            );
            vm.set_cpu_model(model);
            let mut cpu = vm.new_vcpu();
            for id in [SegmentId::Cs, SegmentId::Ds, SegmentId::Ss] {
                let c = &mut cpu.cpu.legacy.segments[id as usize];
                c.base = 0;
                c.limit = 0xffff;
                c.attributes = if id == SegmentId::Cs { 0x9b } else { 0x93 };
            }
            cpu.set_reg(Reg::Rip, CODE);
            cpu.set_reg(Reg::Rbx, IO);
            request(cpu.run(&vm, Some(8)), store, IO, 1);
            complete(&mut cpu, store);
            cpu.set_reg(Reg::Rbx, IO + 8);
            request(cpu.run(&vm, Some(8)), store, IO + 8, 1);
            complete(&mut cpu, store);
            assert!(matches!(cpu.run(&vm, Some(8)), Exit::Hlt), "{model:?}");
        }
    }
}
