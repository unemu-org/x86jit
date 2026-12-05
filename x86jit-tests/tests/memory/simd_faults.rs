//! Precise SIMD faults: SDM Vol 3A §6.5; masked memory suppression:
//! Vol 2A §2.8.4, Table 2-51 (E4); Vol 2C §5.2, VPCMP/VPTEST.
use iced_x86::code_asm::*;
use x86jit_core::{Backend, Exit, InterpreterBackend, Prot, Reg, RegionKind, Vm, VmConfig};
use x86jit_cranelift::JitBackend;

const CODE: u64 = 0x1000;
const END: u64 = 0x10000;

fn gfni_rip(backend: impl Fn() -> Box<dyn Backend>) {
    for mode in 0..3 {
        let mut a = CodeAssembler::new(64).unwrap();
        a.inc(ecx).unwrap();
        match mode {
            0 => a.vgf2p8mulb(ymm0, ymm0, ymmword_ptr(rax)),
            1 => a.vgf2p8affineqb(ymm0, ymm0, ymmword_ptr(rax), 0),
            _ => a.vgf2p8affineinvqb(ymm0, ymm0, ymmword_ptr(rax), 0),
        }
        .unwrap();
        a.hlt().unwrap();
        let mut vm = Vm::with_backend(VmConfig::flat(END), backend());
        vm.map(0, END as usize, Prot::RWX, RegionKind::Ram).unwrap();
        vm.write_bytes(CODE, &a.assemble(CODE).unwrap()).unwrap();
        vm.write_bytes(END - 16, &[1; 16]).unwrap();
        let mut cpu = vm.new_vcpu();
        cpu.set_reg(Reg::Rip, CODE);
        cpu.set_reg(Reg::Rax, END - 16);
        cpu.set_xmm(0, u128::MAX);
        cpu.set_ymm_hi(0, u128::MAX);
        for _ in 0..2 {
            assert!(matches!(
                cpu.run(&vm, None),
                Exit::UnmappedMemory { addr: END, .. }
            ));
            assert_eq!(cpu.reg(Reg::Rip), CODE + 2, "mode={mode}");
            assert_eq!(cpu.reg(Reg::Rcx), 1, "earlier side effect repeated");
            assert_eq!(cpu.xmm(0), u128::MAX);
            assert_eq!(cpu.ymm_hi(0), u128::MAX);
        }
        cpu.set_reg(Reg::Rax, END - 32);
        assert!(matches!(cpu.run(&vm, None), Exit::Hlt));
        assert_eq!(cpu.reg(Reg::Rcx), 1);
    }
}

fn masked_compare(backend: impl Fn() -> Box<dyn Backend>) {
    for test in [false, true] {
        for trap in [false, true] {
            for active in [0, 1 << 9] {
                let base = if trap { END } else { END - 10 };
                let mut a = CodeAssembler::new(64).unwrap();
                // Destination aliases the writemask, so it must survive a fault.
                if test {
                    a.vptestmb(k1.k1(), xmm0, xmmword_ptr(rax)).unwrap();
                } else {
                    a.vpcmpb(k1.k1(), xmm0, xmmword_ptr(rax), 0).unwrap();
                }
                a.hlt().unwrap();
                let mut vm = Vm::with_backend(
                    VmConfig::flat(if trap { END + 0x1000 } else { END }),
                    backend(),
                );
                vm.map(0, END as usize, Prot::RWX, RegionKind::Ram).unwrap();
                if trap {
                    vm.map(END, 0x1000, Prot::RW, RegionKind::Trap).unwrap();
                }
                vm.write_bytes(CODE, &a.assemble(CODE).unwrap()).unwrap();
                vm.write_bytes(END - 1, &[1]).unwrap();
                let mut cpu = vm.new_vcpu();
                cpu.set_reg(Reg::Rip, CODE);
                cpu.set_reg(Reg::Rax, base);
                cpu.set_xmm(0, u128::from_le_bytes([1; 16]));
                cpu.set_kmask(1, active);
                if trap && active != 0 {
                    let exit = cpu.run(&vm, None);
                    assert!(
                        matches!(exit, Exit::MmioRead { addr, size: 1, .. } if addr == END + 9),
                        "{exit:?}"
                    );
                    assert_eq!(cpu.kmask(1), active);
                    assert_eq!(cpu.reg(Reg::Rip), CODE);
                    cpu.complete_mmio_read(1);
                }
                let exit = cpu.run(&vm, None);
                assert!(
                    matches!(exit, Exit::Hlt),
                    "test={test}, trap={trap}, active={active:#x}: {exit:?}"
                );
                assert_eq!(cpu.kmask(1), active);
            }
        }
    }
}

#[test]
fn gfni_oob_rip_interp() {
    gfni_rip(|| Box::new(InterpreterBackend));
}
#[test]
fn gfni_oob_rip_jit() {
    gfni_rip(|| Box::new(JitBackend::new()));
}
#[test]
fn masked_compare_test_interp() {
    masked_compare(|| Box::new(InterpreterBackend));
}
#[test]
fn masked_compare_test_jit() {
    masked_compare(|| Box::new(JitBackend::new()));
}

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[test]
fn masked_compare_test_native() {
    use x86jit_tests::{
        oracle::VectorInput,
        vector::{CpuSnapshot, ExitKind, MemChunk, MemKind, RunSpec},
    };
    if !(std::is_x86_feature_detected!("avx512f")
        && std::is_x86_feature_detected!("avx512vl")
        && std::is_x86_feature_detected!("avx512bw"))
    {
        return;
    }
    const ENTRY: u64 = 0x21_0000;
    const DATA: u64 = 0x22_0000;
    for test in [false, true] {
        for sparse in [false, true] {
            let mut a = CodeAssembler::new(64).unwrap();
            a.mov(ecx, if sparse { 1 << 9 } else { 0 }).unwrap();
            a.kmovw(k1, ecx).unwrap();
            a.mov(
                rax,
                if sparse {
                    DATA + 4096 - 10
                } else {
                    0x0000_8000_0000_0000
                },
            )
            .unwrap();
            if test {
                a.vptestmb(k1.k1(), xmm0, xmmword_ptr(rax)).unwrap();
            } else {
                a.vpcmpb(k1.k1(), xmm0, xmmword_ptr(rax), 0).unwrap();
            }
            a.kmovw(eax, k1).unwrap();
            a.hlt().unwrap();
            let mut cpu_init = CpuSnapshot::default();
            cpu_init.xmm[0] = u128::from_le_bytes([1; 16]);
            let input = VectorInput {
                cpu_init,
                mem_init: vec![
                    MemChunk {
                        addr: ENTRY,
                        bytes: a.assemble(ENTRY).unwrap(),
                        kind: MemKind::Ram,
                    },
                    MemChunk {
                        addr: DATA,
                        bytes: vec![1; 4096],
                        kind: MemKind::Ram,
                    },
                ],
                entry: ENTRY,
                run: RunSpec::UntilExit,
            };
            let out = x86jit_tests::native::run_native(&input)
                .expect("AVX-512 host runs masked compare/test");
            assert_eq!(out.exit, ExitKind::Hlt);
            assert_eq!(out.cpu.gpr[0], if sparse { 1 << 9 } else { 0 });
        }
    }
}

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[test]
fn gfni_oob_rip_native() {
    use x86jit_tests::{
        native::{run_native_fault, NativeFault},
        oracle::VectorInput,
        vector::{CpuSnapshot, ExitKind, MemChunk, MemKind, RunSpec},
    };
    if !(std::is_x86_feature_detected!("gfni") && std::is_x86_feature_detected!("avx2")) {
        return;
    }
    const ENTRY: u64 = 0x21_0000;
    const DATA: u64 = 0x22_0000;
    for mode in 0..3 {
        let mut a = CodeAssembler::new(64).unwrap();
        a.inc(ecx).unwrap();
        match mode {
            0 => a.vgf2p8mulb(ymm0, ymm0, ymmword_ptr(rax)),
            1 => a.vgf2p8affineqb(ymm0, ymm0, ymmword_ptr(rax), 0),
            _ => a.vgf2p8affineinvqb(ymm0, ymm0, ymmword_ptr(rax), 0),
        }
        .unwrap();
        a.hlt().unwrap();
        let mut cpu_init = CpuSnapshot::default();
        cpu_init.gpr[0] = DATA + 4096 - 16;
        cpu_init.xmm[0] = u128::MAX;
        cpu_init.ymm_hi[0] = u128::MAX;
        let input = VectorInput {
            cpu_init,
            mem_init: vec![
                MemChunk {
                    addr: ENTRY,
                    bytes: a.assemble(ENTRY).unwrap(),
                    kind: MemKind::Ram,
                },
                MemChunk {
                    addr: DATA,
                    bytes: vec![1; 4096],
                    kind: MemKind::Ram,
                },
            ],
            entry: ENTRY,
            run: RunSpec::UntilExit,
        };
        let out = run_native_fault(&input, NativeFault::PageFault { addr: DATA + 4096 })
            .expect("GFNI host captures a straddling memory operand's page fault");
        assert!(matches!(out.exit, ExitKind::UnmappedMemory { addr, .. } if addr == DATA + 4096));
        assert_eq!(out.cpu.rip, ENTRY + 2);
        assert_eq!(out.cpu.gpr[1], 1);
        assert_eq!(out.cpu.xmm[0], u128::MAX);
        assert_eq!(out.cpu.ymm_hi[0], u128::MAX);
    }
}
