//! MMIO answers belong to the request that produced them (spec.md §5.2).
use iced_x86::code_asm::*;
use x86jit_core::{
    Backend, CpuMode, CpuModel, CpuState, Exit, InterpreterBackend, Prot, Reg, RegionKind,
    SegmentClass, SegmentId, StepOptions, StepStop, Vcpu, Vm, VmConfig,
};
use x86jit_cranelift::JitBackend;

const CODE: u64 = 0x1000;
const IO: u64 = 0x4000;

fn frame_fixture(enter: bool, machine_class: Option<SegmentClass>) -> (Vm, Vcpu) {
    // SDM Vol 2A §3.3, ENTER and CALL, Operation: ENTER saves BP, the display
    // and frame pointer; a real-mode far CALL saves CS before the return IP.
    let mut vm = Vm::new(VmConfig::flat(0x10000));
    if machine_class.is_some() {
        vm.set_cpu_model(CpuModel::I80386);
    } else {
        vm.set_cpu_mode(CpuMode::Real16);
    }
    vm.map(0, CODE as usize, Prot::RW, RegionKind::Trap)
        .unwrap();
    vm.map(CODE, 0x10000 - CODE as usize, Prot::RWX, RegionKind::Ram)
        .unwrap();
    vm.write_bytes(
        CODE,
        if enter {
            &[0xc8, 0, 0, 2]
        } else {
            &[0x9a, 0, 0x20, 0, 0]
        },
    )
    .unwrap();
    vm.write_bytes(0x30f2, &[0x11, 0x11]).unwrap();
    let mut cpu = vm.new_vcpu();
    if machine_class.is_some() {
        cpu.cpu = CpuState::legacy_real_entry([if enter { 0 } else { 0xf4 }, 0, 0, 0, 0, 0]);
        if machine_class == Some(SegmentClass::Checked) {
            cpu.cpu.legacy.segments[SegmentId::Ds as usize].limit = 0xfffe;
        }
    }
    cpu.set_reg(Reg::Cs, if enter { 0 } else { 0xf4 });
    cpu.set_reg(Reg::Rip, if enter { CODE } else { 0xc0 });
    cpu.set_reg(Reg::Rsp, 0x1002);
    cpu.set_reg(Reg::Rbp, 0x30f4);
    (vm, cpu)
}

fn self_modifying_frame(enter: bool, stepped: bool, machine_class: Option<SegmentClass>) {
    let (vm, mut cpu) = frame_fixture(enter, machine_class);
    let run = |cpu: &mut x86jit_core::Vcpu| {
        if stepped {
            let result = cpu.run_steps(&vm, 1, StepOptions::default()).unwrap();
            assert_eq!(
                result.steps(),
                u64::from(matches!(
                    result.stop(),
                    StepStop::Exit(Exit::BudgetExhausted)
                )),
                "{:?}",
                result.stop()
            );
            let StepStop::Exit(exit) = result.stop() else {
                panic!("unexpected stop: {:?}", result.stop());
            };
            exit.clone()
        } else {
            cpu.run(&vm, Some(1))
        }
    };
    let store = |exit, addr, value| match exit {
        Exit::MmioWrite {
            addr: a,
            size,
            value: v,
            ..
        } => assert_eq!((a, size, v), (addr, 2, value)),
        other => panic!("expected frame store, got {other:?}"),
    };
    store(run(&mut cpu), 0xffe, if enter { 0x1111 } else { 0xc5 });
    let mut bytes = [0; 2];
    vm.read_bytes(CODE, &mut bytes).unwrap();
    assert_eq!(bytes, if enter { [0xf4, 0x30] } else { [0xf4, 0] });
    assert_eq!((cpu.reg(Reg::Rsp), cpu.reg(Reg::Rbp)), (0x1002, 0x30f4));
    if machine_class.is_none() {
        let a20 = cpu.a20_enabled();
        cpu.set_a20_enabled(!a20);
        assert_eq!(cpu.pending_a20_enabled(), None);
        cpu.set_a20_enabled(a20);
    }
    cpu.complete_mmio_write();
    let probe = cpu.run_steps(&vm, 0, StepOptions::default()).unwrap();
    assert_eq!(probe.steps(), 0);
    assert!(matches!(
        probe.stop(),
        StepStop::Exit(Exit::BudgetExhausted)
    ));
    if enter {
        store(run(&mut cpu), 0xffc, 0x1000);
        cpu.complete_mmio_write();
    }
    assert!(matches!(run(&mut cpu), Exit::BudgetExhausted));
    assert_eq!(cpu.reg(Reg::Rip), if enter { 0x1004 } else { 0x2000 });
    assert_eq!(cpu.reg(Reg::Cs), 0);
    assert_eq!(cpu.reg(Reg::Rsp), if enter { 0xffc } else { 0xffe });
    assert_eq!(cpu.reg(Reg::Rbp), if enter { 0x1000 } else { 0x30f4 });
    assert_eq!(cpu.retired_instructions(), 1);
}

#[test]
fn alias_frame_edits_abandon_the_continuation() {
    for rewrite in [true, false] {
        let (vm, mut cpu) = frame_fixture(true, None);
        request(cpu.run(&vm, Some(1)), true, 0xffe, 2);
        cpu.complete_mmio_write();
        if rewrite {
            // Decision-42: an external code edit invalidates Application ownership.
            vm.write_bytes(CODE, &[0x43]).unwrap(); // inc bx
        } else {
            cpu.set_reg(Reg::Ds, 1);
        }
        let run = cpu.run_steps(&vm, 1, StepOptions::default()).unwrap();
        assert_eq!(run.steps(), 1);
        assert!(matches!(run.stop(), StepStop::Exit(Exit::BudgetExhausted)) == rewrite);
        if !rewrite {
            assert!(matches!(run.stop(), StepStop::Exit(Exit::Hlt)));
        }
        assert_eq!(cpu.reg(Reg::Rbx), u64::from(rewrite));
        assert_eq!(cpu.reg(Reg::Rip), CODE + 1);
        assert_eq!((cpu.reg(Reg::Rsp), cpu.reg(Reg::Rbp)), (0x1002, 0x30f4));
    }
}

#[test]
fn alias_frame_retains_only_the_unfinished_instruction() {
    for stepped in [true, false] {
        let (vm, mut cpu) = frame_fixture(true, None);
        // SDM Vol 2A §3.3, ENTER: at SP=1004h the final saved frame pointer
        // is 1002h; the preceding stores overwrite both ENTER and its prologue.
        vm.write_bytes(CODE, &[0x43, 0x90, 0xc8, 0, 0, 2, 0x42, 0xf4])
            .unwrap(); // inc bx; nop; enter 0,2; inc dx; hlt
        cpu.set_reg(Reg::Rsp, 0x1004);
        if stepped {
            let run = cpu.run_steps(&vm, 64, StepOptions::default()).unwrap();
            assert_eq!(run.steps(), 2);
            assert!(matches!(
                run.stop(),
                StepStop::Exit(Exit::MmioWrite {
                    addr: 0xffe,
                    size: 2,
                    value: 0x1002,
                    ..
                })
            ));
        } else {
            request(cpu.run(&vm, Some(1)), true, 0xffe, 2);
        }
        assert_eq!(cpu.reg(Reg::Rbx), 1);
        cpu.complete_mmio_write();
        vm.write_bytes(CODE + 6, &[0x41]).unwrap(); // inc cx
        if stepped {
            let run = cpu.run_steps(&vm, 1, StepOptions::default()).unwrap();
            assert_eq!(run.steps(), 1);
            assert!(matches!(run.stop(), StepStop::Exit(Exit::BudgetExhausted)));
        } else {
            assert!(matches!(cpu.run(&vm, Some(1)), Exit::BudgetExhausted));
        }
        assert_eq!(cpu.reg(Reg::Rip), CODE + 6);
        assert_eq!((cpu.reg(Reg::Rsp), cpu.reg(Reg::Rbp)), (0xffe, 0x1002));
        assert_eq!(cpu.retired_instructions(), 3);
        assert!(matches!(cpu.run(&vm, Some(2)), Exit::Hlt));
        assert_eq!(
            (cpu.reg(Reg::Rbx), cpu.reg(Reg::Rcx), cpu.reg(Reg::Rdx)),
            (1, 1, 0)
        );
    }
}

#[test]
fn enter_self_modification_alias() {
    self_modifying_frame(true, true, None);
}

#[test]
fn enter_self_modification_alias_run() {
    self_modifying_frame(true, false, None);
}

#[test]
fn far_call_self_modification_alias() {
    self_modifying_frame(false, true, None);
}

#[test]
fn far_call_self_modification_alias_run() {
    self_modifying_frame(false, false, None);
}

#[test]
fn self_modifying_frames_machine_controls() {
    for class in [SegmentClass::Direct, SegmentClass::Checked] {
        for enter in [true, false] {
            for stepped in [true, false] {
                self_modifying_frame(enter, stepped, Some(class));
            }
        }
    }
}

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
