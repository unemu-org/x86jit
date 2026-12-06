//! SDM Vol 2A §3.3, KORTESTW/KORTESTB/KORTESTQ/KORTESTD, Operation and Flags Affected.
use iced_x86::code_asm::*;
use x86jit_core::{CpuMode, GuestCpuFeatures, InterpreterBackend};
use x86jit_cranelift::JitBackend;
use x86jit_tests::{
    compare::compare,
    oracle::{run_with_backend_mode, RunOutcome, VectorInput},
    vector::{CpuSnapshot, ExitKind, MemChunk, MemKind, RunSpec, SnapFlags},
};

const CODE: u64 = 0x21_0000;

fn input(width: u32, a: u64, b: u64, dirty_flags: bool) -> VectorInput {
    let mut asm = CodeAssembler::new(64).unwrap();
    // Establish masks in guest code: the native capture stub cannot seed opmasks.
    asm.mov(rax, a).unwrap();
    asm.kmovq(k1, rax).unwrap();
    asm.mov(rax, b).unwrap();
    asm.kmovq(k2, rax).unwrap();
    match width {
        8 => asm.kortestb(k1, k2),
        16 => asm.kortestw(k1, k2),
        32 => asm.kortestd(k1, k2),
        64 => asm.kortestq(k1, k2),
        _ => unreachable!(),
    }
    .unwrap();
    asm.setz(al).unwrap();
    asm.setc(bl).unwrap();
    asm.hlt().unwrap();
    VectorInput {
        cpu_init: CpuSnapshot {
            rip: CODE,
            flags: SnapFlags::from_rflags(if dirty_flags { 0x8d5 } else { 0 }),
            ..Default::default()
        },
        entry: CODE,
        run: RunSpec::UntilExit,
        mem_init: vec![MemChunk {
            addr: CODE,
            bytes: asm.assemble(CODE).unwrap(),
            kind: MemKind::Ram,
        }],
    }
}

fn witness(out: &RunOutcome, zf: bool, cf: bool, context: &str) {
    assert_eq!(out.exit, ExitKind::Hlt, "{context}");
    assert_eq!(
        out.cpu.flags.to_rflags() & 0x8d5,
        (u64::from(zf) << 6) | u64::from(cf),
        "{context}"
    );
    assert_eq!(out.cpu.gpr[0] & 0xff, u64::from(zf), "SETZ; {context}");
    assert_eq!(out.cpu.gpr[3] & 0xff, u64::from(cf), "SETC; {context}");
}

fn check(width: u32) {
    let mask = u64::MAX >> (64 - width);
    let top = 1u64 << (width - 1);
    // Literal ZF/CF expectations distinguish OR from AND and test ignored upper bits.
    let cases = [
        (0, 0, true, false),
        (1, 0, false, false),
        (0, top, false, false),
        (top, top, false, false),
        (mask, 0, false, true),
        (0, mask, false, true),
        (mask ^ top, top, false, true),
        (mask ^ 1, 0, false, false),
        (!mask, !mask, true, false),
        (!mask | (mask ^ top), top, false, true),
    ];
    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    let native = std::is_x86_feature_detected!("avx512f")
        && std::is_x86_feature_detected!("avx512bw")
        && std::is_x86_feature_detected!("avx512dq");
    #[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
    let native = false;
    if !native {
        eprintln!("KORTEST{width}: native skipped: needs Linux x86-64 AVX-512F/BW/DQ (KMOVQ setup); Unicorn does not support opmask instructions");
    }
    for (a, b, zf, cf) in cases {
        for dirty in [false, true] {
            let input = input(width, a, b, dirty);
            let context = format!("KORTEST{width} a={a:#x} b={b:#x} dirty={dirty}");
            let interp = run_with_backend_mode(
                &input,
                Box::new(InterpreterBackend),
                GuestCpuFeatures::v4(),
                CpuMode::Long64,
            );
            let jit = run_with_backend_mode(
                &input,
                Box::new(JitBackend::new()),
                GuestCpuFeatures::v4(),
                CpuMode::Long64,
            );
            witness(&interp, zf, cf, &context);
            witness(&jit, zf, cf, &context);
            assert_eq!(compare(&interp, &jit, &[]), None, "{context}");
            #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
            if native {
                let hw = x86jit_tests::native::run_native(&input).expect("native capture");
                witness(&hw, zf, cf, &context);
                assert_eq!(compare(&hw, &interp, &[]), None, "{context}");
            }
        }
    }
}

#[test]
fn kortestb_flags() {
    check(8);
}
#[test]
fn kortestw_flags() {
    check(16);
}
#[test]
fn kortestd_flags() {
    check(32);
}
#[test]
fn kortestq_flags() {
    check(64);
}
