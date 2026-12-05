//! SDM Vol 2A §3.3, VADDPD and Vol 2B §4.3, PXOR/VPXOR, Description:
//! VEX.256 writes clear bits MAXVL-1:256 of the corresponding ZMM destination.
use iced_x86::code_asm::*;
use x86jit_core::{Backend, InterpreterBackend};
use x86jit_cranelift::JitBackend;
use x86jit_tests::{
    oracle::{run_with_backend, RunOutcome, VectorInput},
    vector::{CpuSnapshot, ExitKind, MemChunk, MemKind, RunSpec},
};

const CODE: u64 = 0x21_0000;
const DATA: u64 = 0x22_0000;

fn upper_input(case: usize) -> VectorInput {
    let mut a = CodeAssembler::new(64).unwrap();
    a.mov(rax, DATA).unwrap();
    a.vmovdqu64(zmm0, zmmword_ptr(rax)).unwrap();
    match case {
        0 => a.vpxor(ymm0, ymm0, ymm0),
        1 => a.vaddpd(ymm0, ymm0, ymm0),
        2 => a.vpaddb(ymm0, ymm0, ymm0),
        3 => a.vpshufd(ymm0, ymm0, 0),
        4 => a.vpslld(ymm0, ymm0, 1),
        5 => a.vmovdqu(ymm0, ymmword_ptr(rax)),
        6 => a.vmovdqu(ymm0, ymm1),
        7 => a.vextracti128(xmm1, ymm0, 0),
        8 => a.vmovdqu(ymmword_ptr(rax), ymm0),
        9 => a.vptest(ymm0, ymm0),
        10 => a.vtestps(ymm0, ymm0),
        11 => a.vtestpd(ymm0, ymm0),
        12 => a.evex().vaddpd(ymm0, ymm0, ymm0),
        _ => unreachable!(),
    }
    .unwrap();
    a.vmovdqu64(zmmword_ptr(rax + 64), zmm0).unwrap();
    a.hlt().unwrap();
    VectorInput {
        cpu_init: CpuSnapshot::default(),
        mem_init: vec![
            MemChunk {
                addr: CODE,
                bytes: a.assemble(CODE).unwrap(),
                kind: MemKind::Ram,
            },
            MemChunk {
                addr: DATA,
                bytes: vec![0xab; 128],
                kind: MemKind::Ram,
            },
        ],
        entry: CODE,
        run: RunSpec::UntilExit,
    }
}

fn check_upper(out: &RunOutcome, case: usize) {
    assert_eq!(out.exit, ExitKind::Hlt, "case={case}");
    let bytes = &out.mem[1].bytes[64..128];
    if case < 7 || case == 12 {
        assert_eq!(&bytes[32..], &[0; 32], "case={case}: stale ZMM upper");
    } else {
        assert_eq!(bytes, &[0xab; 64], "source-only operand must survive");
    }
    if case == 0 {
        assert_eq!(bytes, &[0; 64]);
    }
    if case == 5 {
        assert_eq!(&bytes[..32], &[0xab; 32]);
    }
}

fn upper(backend: impl Fn() -> Box<dyn Backend>) {
    for case in 0..13 {
        check_upper(&run_with_backend(&upper_input(case), backend()), case);
    }
}

#[test]
fn vex256_upper_interp() {
    upper(|| Box::new(InterpreterBackend));
}
#[test]
fn vex256_upper_jit() {
    upper(|| Box::new(JitBackend::new()));
}

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[test]
fn vex256_upper_native() {
    if !(std::is_x86_feature_detected!("avx512f")
        && std::is_x86_feature_detected!("avx512vl")
        && std::is_x86_feature_detected!("avx2"))
    {
        return;
    }
    for case in 0..13 {
        let out = x86jit_tests::native::run_native(&upper_input(case))
            .expect("AVX-512 host runs the guest-established ZMM witness");
        check_upper(&out, case);
    }
}
