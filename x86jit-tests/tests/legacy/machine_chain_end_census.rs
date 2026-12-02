//! The chain-end census (`Vcpu::enable_chain_end_census_for_test`): each
//! chain end the aggregate counter counts is charged to the block whose
//! exit ended the chain, with the form of that block's last instruction.
//! A Flat32 program under Forced mode runs an indirect-JMP loop, whose
//! `jmp ecx` block ends its chain unchained, and a RET loop without CALLs,
//! whose `push imm; ret` block finds no return frame. Its final state must
//! equal the interpreter's.
use super::machine_j1_lockstep::{answer, machine, Setup, Subject};
use x86jit_core::{
    ChainEndCensus, CpuModel, LastTransfer, MachineJitCounters, MachineJitMode, StepOptions, Vcpu,
    Vm,
};
use x86jit_cranelift::JitBackend;

/// Iterations of each loop.
const N: u32 = 200;
/// The indirect JMP block (`jmp ecx`).
const JMP_BLOCK: u64 = 0x1017;
/// The RET block (`push 1810h; ret`).
const RET_BLOCK: u64 = 0x1817;

/// The program, from 1000h (below the fixture's GDT at 2000h):
///   1000h mov ebp,N; mov ecx,1010h; jmp 1010h
///   1010h dec ebp; jz 1800h
///   1017h jmp ecx
///   1800h mov ebp,N; jmp 1810h
///   1810h dec ebp; jz 1C00h
///   1817h push 1810h; ret
///   1C00h hlt
fn program() -> Vec<u8> {
    let mut code = vec![0x90; 0xc01];
    let mut put = |at: usize, bytes: &[u8]| code[at..at + bytes.len()].copy_from_slice(bytes);
    let n = N.to_le_bytes();
    put(0x000, &[0xbd, n[0], n[1], n[2], n[3]]);
    put(0x005, &[0xb9, 0x10, 0x10, 0, 0, 0xeb, 0x04]);
    put(0x010, &[0x4d, 0x0f, 0x84, 0xe9, 0x07, 0, 0]);
    put(0x017, &[0xff, 0xe1]);
    put(0x800, &[0xbd, n[0], n[1], n[2], n[3], 0xeb, 0x09]);
    put(0x810, &[0x4d, 0x0f, 0x84, 0xe9, 0x03, 0, 0]);
    put(0x817, &[0x68, 0x10, 0x18, 0, 0, 0xc3]);
    put(0xc00, &[0xf4]);
    code
}

fn run(vm: &Vm, cpu: &mut Vcpu) {
    for _ in 0..10_000 {
        let run = cpu.run_steps(vm, 64, StepOptions::default()).unwrap();
        if !answer(cpu, run.stop()) {
            assert_eq!(cpu.cpu.rip, 0x1c01, "{:?}", run.stop());
            return;
        }
    }
    panic!("the program did not halt");
}

fn reason(name: &str) -> usize {
    MachineJitCounters::CHAIN_END_NAMES
        .iter()
        .position(|n| *n == name)
        .unwrap()
}

/// The census row of the block at `eip`.
fn row(census: &ChainEndCensus, eip: u64) -> x86jit_core::ChainEndStats {
    let rows: Vec<_> = census
        .blocks
        .iter()
        .filter(|(key, _)| u64::from(key.1) == eip)
        .collect();
    assert_eq!(rows.len(), 1, "{eip:#x}: {rows:?}");
    let ((bus, _, _), stats) = rows[0];
    // Flat and unpaged: the bus, linear and guest addresses agree.
    assert_eq!((*bus, stats.linear, stats.guest_start), (eip, eip, eip));
    *stats
}

#[test]
fn chain_ends_are_charged_to_the_block_that_ended_the_chain() {
    let code = program();
    let model = CpuModel::I80386;
    let subject = Subject::Mode(MachineJitMode::Forced);
    let (vm, mut cpu) = machine(
        JitBackend::new(),
        model,
        &code,
        subject,
        Setup::default(),
        1,
    );
    cpu.cpu.gpr[4] = 0x8000;
    let before = cpu.machine_jit_counters_for_test().chain_ends;
    cpu.enable_chain_end_census_for_test();
    run(&vm, &mut cpu);
    let (rvm, mut reference) = machine(
        JitBackend::new(),
        model,
        &code,
        Subject::Mode(MachineJitMode::Off),
        Setup::default(),
        1,
    );
    reference.cpu.gpr[4] = 0x8000;
    run(&rvm, &mut reference);
    assert_eq!(format!("{:?}", cpu.cpu), format!("{:?}", reference.cpu));

    let census = cpu.chain_end_census_for_test().expect("enabled");
    print!("{}", census.report(4));
    // The census's rows sum to the aggregate counter's delta.
    let mut delta = cpu.machine_jit_counters_for_test().chain_ends;
    for (d, b) in delta.iter_mut().zip(before) {
        *d -= b;
    }
    assert_eq!(census.totals(), delta);

    let jmp = row(&census, JMP_BLOCK);
    assert_eq!(jmp.last, LastTransfer::JmpIndirect);
    assert_eq!(jmp.icount, 1);
    assert!(jmp.ends[reason("unchained")] >= u64::from(N) - 2, "{jmp:?}");
    let ret = row(&census, RET_BLOCK);
    assert_eq!(ret.last, LastTransfer::Ret);
    assert_eq!(ret.icount, 2);
    assert!(
        ret.ends[reason("return miss")] >= u64::from(N) - 2,
        "{ret:?}"
    );
    // The loops' Jcc blocks chain to them, so they end no chain there.
    for eip in [0x1010u32, 0x1810] {
        let ends: u64 = census
            .blocks
            .iter()
            .filter(|(key, _)| key.1 == eip)
            .map(|(_, s)| s.ends[reason("unchained")] + s.ends[reason("return miss")])
            .sum();
        assert!(ends < 4, "{eip:#x}: {ends}");
    }
}
