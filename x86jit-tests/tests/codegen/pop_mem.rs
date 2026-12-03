//! POP memory destinations use the incremented stack pointer in both tiers.
use x86jit_core::{Backend, CpuMode, GuestCpuFeatures, InterpreterBackend};
use x86jit_cranelift::JitBackend;
use x86jit_tests::oracle::{run_with_backend_mode, RunOutcome, VectorInput};
use x86jit_tests::vector::{CpuSnapshot, ExitKind, MemChunk, MemKind, RunSpec};

const CODE: u64 = 0x1000;
const STACK: u64 = 0x8000;
const SP: u64 = STACK + 0x100;

fn witness(mode: CpuMode, word: bool, addr32: bool, form: u8, jit: bool) {
    let size = if word {
        2
    } else if mode == CpuMode::Long64 {
        8
    } else {
        4
    };
    let mut code = Vec::new();
    if word {
        code.push(0x66);
    }
    if addr32 && mode == CpuMode::Long64 {
        code.push(0x67);
    }
    let displacement = match form {
        0 => {
            code.extend_from_slice(&[0x8f, 0x04, 0x24]);
            0
        }
        1 => {
            code.extend_from_slice(&[0x8f, 0x44, 0x24, 0x08]);
            8
        }
        2 => {
            code.extend_from_slice(&[0x8f, 0x04, 0xc4]);
            24
        }
        _ => unreachable!(),
    };
    code.push(0xf4);
    let mut stack = vec![0xa5; 0x1000];
    let value = &0x1122_3344_5566_7788u64.to_le_bytes()[..size];
    stack[0x100..0x100 + size].copy_from_slice(value);
    let mut expected = stack.clone();
    let dst = 0x100 + size + displacement;
    expected[dst..dst + size].copy_from_slice(value);
    let mut cpu_init = CpuSnapshot {
        rip: CODE,
        ..Default::default()
    };
    cpu_init.gpr[0] = 3;
    cpu_init.gpr[4] = SP;
    let input = VectorInput {
        cpu_init,
        mem_init: vec![
            MemChunk {
                addr: CODE,
                bytes: code,
                kind: MemKind::Ram,
            },
            MemChunk {
                addr: STACK,
                bytes: stack,
                kind: MemKind::Ram,
            },
        ],
        entry: CODE,
        run: RunSpec::UntilExit,
    };
    // SDM Vol 2B §4.3 POP: an ESP-based memory destination is addressed
    // after the stack-pointer increment, including a 16-bit operand-size override.
    let check = |out: &RunOutcome| {
        assert_eq!(out.exit, ExitKind::Hlt);
        assert_eq!(out.cpu.gpr[4], SP + size as u64);
        assert!(
            out.mem[1].bytes == expected,
            "destination must use post-pop SP"
        );
        assert_eq!(out.cpu.flags, input.cpu_init.flags);
    };
    let backend: Box<dyn Backend> = if jit {
        Box::new(JitBackend::new())
    } else {
        Box::new(InterpreterBackend)
    };
    check(&run_with_backend_mode(
        &input,
        backend,
        GuestCpuFeatures::default(),
        mode,
    ));
}

macro_rules! cases {
    ($name:ident, $mode:ident, $word:literal, $addr32:literal, $form:literal) => {
        mod $name {
            use super::*;
            #[test]
            fn interpreter() {
                witness(CpuMode::$mode, $word, $addr32, $form, false);
            }
            #[test]
            fn jit() {
                witness(CpuMode::$mode, $word, $addr32, $form, true);
            }
        }
    };
}

cases!(rsp_qword, Long64, false, false, 0);
cases!(rsp_disp_qword, Long64, false, false, 1);
cases!(rsp_index_qword, Long64, false, false, 2);
cases!(rsp_word, Long64, true, false, 0);
cases!(rsp_disp_word, Long64, true, false, 1);
cases!(rsp_index_word, Long64, true, false, 2);
cases!(esp_long_qword, Long64, false, true, 0);
cases!(esp_long_disp_qword, Long64, false, true, 1);
cases!(esp_long_index_qword, Long64, false, true, 2);
cases!(esp_long_word, Long64, true, true, 0);
cases!(esp_long_disp_word, Long64, true, true, 1);
cases!(esp_long_index_word, Long64, true, true, 2);
cases!(esp_dword, Compat32, false, true, 0);
cases!(esp_disp_dword, Compat32, false, true, 1);
cases!(esp_index_dword, Compat32, false, true, 2);
cases!(esp_word, Compat32, true, true, 0);
cases!(esp_disp_word, Compat32, true, true, 1);
cases!(esp_index_word, Compat32, true, true, 2);

fn fault_witness(jit: bool) {
    use x86jit_core::{AccessKind, Exit, Prot, Reg, RegionKind, Vm, VmConfig};

    const TOP: u64 = STACK + 0x1000;
    for mode in [CpuMode::Long64, CpuMode::Compat32] {
        for word in [false, true] {
            let size = if word {
                2
            } else if mode == CpuMode::Long64 {
                8
            } else {
                4
            };
            let mut code = Vec::new();
            if word {
                code.push(0x66);
            }
            code.extend_from_slice(&[0x8f, 0x04, 0x24, 0xf4]);
            let backend: Box<dyn Backend> = if jit {
                Box::new(JitBackend::new())
            } else {
                Box::new(InterpreterBackend)
            };
            let mut vm = Vm::with_backend(VmConfig::flat(TOP), backend);
            vm.set_cpu_mode(mode);
            vm.map(CODE, 0x1000, Prot::RX, RegionKind::Ram).unwrap();
            vm.map(STACK, 0x1000, Prot::RW, RegionKind::Ram).unwrap();
            vm.write_bytes(CODE, &code).unwrap();
            let sp = TOP - size;
            let value = vec![0x5a; size as usize];
            vm.write_bytes(sp, &value).unwrap();
            let mut cpu = vm.new_vcpu();
            cpu.set_reg(Reg::Rip, CODE);
            cpu.set_reg(Reg::Rsp, sp);
            // SDM Vol 2B §4.3 POP: post-increment addressing targets the
            // unmapped page. Fault-before-commit (§16) leaves the source intact.
            assert!(matches!(
                cpu.run(&vm, Some(4)),
                Exit::UnmappedMemory {
                    addr: TOP,
                    access: AccessKind::Write,
                    ..
                }
            ));
            assert_eq!(cpu.reg(Reg::Rsp), sp);
            assert_eq!(cpu.reg(Reg::Rip), CODE);
            let mut actual = vec![0; size as usize];
            vm.read_bytes(sp, &mut actual).unwrap();
            assert_eq!(actual, value);
        }
    }
}

#[test]
fn fault_preserves_rsp_interpreter() {
    fault_witness(false);
}

#[test]
fn fault_preserves_rsp_jit() {
    fault_witness(true);
}
