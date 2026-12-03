//! Decision-37 (option A1): with `Vm::set_tier_up_background(false)` and
//! `Vm::set_tier_up_after(Some(T1))`, a Machine block that reaches T1 is
//! compiled on the vCPU and entered at once, so the switch from the
//! interpreter lands at the same retired count in every run of one vCPU.
//!
//! Each program runs against the reference interpreter in lockstep at T1 = 1
//! and T1 = 50 (guest results and step counts equal, decision-23 §8); one
//! guest runs twice and both runs must give the same per-call trace of
//! retired instructions and compiled entries, the same counters and the same
//! state; background tier-up still goes through the worker; and without a
//! threshold nothing compiles.
use super::machine_j1_lockstep::{
    answer, asm, live, machine, programs, same, same_memory, Setup, Subject, MMIO, MODELS, SPANS,
};
use iced_x86::code_asm::*;
use x86jit_core::{CpuModel, MachineJitCounters, MachineJitMode, StepOptions, Vcpu, Vm};
use x86jit_cranelift::JitBackend;

/// A Flat32 machine with production tier-up at `t1`, background off unless
/// `background`; `None` sets no threshold.
fn subject(
    model: CpuModel,
    code: &[u8],
    t1: Option<u32>,
    background: bool,
    setup: Setup,
) -> (Vm, Vcpu) {
    let (mut vm, cpu) = machine(
        JitBackend::new(),
        model,
        code,
        Subject::Mode(MachineJitMode::Off),
        setup,
        3,
    );
    vm.set_tier_up_after(t1);
    vm.set_tier_up_background(background);
    (vm, cpu)
}

/// `mov edi, n; mov esi, 6000h; L: inc eax; add [esi], eax; dec edi; jnz L;
/// hlt`: a loop that reaches any threshold below `n` mid-run.
fn long_loop(n: u32) -> Vec<u8> {
    asm(|a| {
        let mut top = a.create_label();
        a.mov(edi, n).unwrap();
        a.mov(esi, 0x6000u32).unwrap();
        a.set_label(&mut top).unwrap();
        a.inc(eax).unwrap();
        a.add(dword_ptr(esi), eax).unwrap();
        a.dec(edi).unwrap();
        a.jne(top).unwrap();
        a.hlt().unwrap();
    })
}

fn run_to_end(vm: &Vm, cpu: &mut Vcpu) {
    for _ in 0..1_000 {
        let r = cpu.run_steps(vm, 10_000, StepOptions::default()).unwrap();
        if !answer(cpu, r.stop()) {
            return;
        }
    }
    panic!("the program did not end");
}

/// Run the inline subject at `t1` and the reference interpreter with the same
/// budget at every call, for at most 4,000 calls (some programs loop until
/// stopped), as `lockstep_subject` does; state, step result, retired count and
/// written memory must agree after every call, and all memory at the end.
fn lockstep_inline(
    model: CpuModel,
    code: &[u8],
    t1: u32,
    setup: Setup,
    budget: u64,
    what: &str,
) -> MachineJitCounters {
    let (mut bvm, mut b) = machine(
        JitBackend::new(),
        model,
        code,
        Subject::Mode(MachineJitMode::Off),
        setup,
        3,
    );
    bvm.set_reference_mode_for_test(true);
    let (avm, mut a) = subject(model, code, Some(t1), false, setup);
    for call in 0..4000 {
        let ar = a.run_steps(&avm, budget, StepOptions::default()).unwrap();
        let br = b.run_steps(&bvm, budget, StepOptions::default()).unwrap();
        let at = format!("{what} call {call}");
        assert_eq!(format!("{ar:?}"), format!("{br:?}"), "{at}");
        same(&a, &b, &at);
        same_memory(&avm, &bvm, &[(0, MMIO), (0x100000, 0x101000)], &at);
        let go = answer(&mut a, ar.stop());
        answer(&mut b, br.stop());
        same(&a, &b, &at);
        if !go {
            break;
        }
    }
    same_memory(&avm, &bvm, &SPANS, what);
    a.machine_jit_counters_for_test()
}

/// The witness programs of the Forced mode at T1 = 1 and T1 = 50, and a long
/// loop that compiles mid-run, equal the interpreter at every call.
#[test]
fn inline_tier_up_equals_the_interpreter() {
    for model in MODELS {
        for (name, code, setup) in programs(model) {
            for t1 in [1, 50] {
                for budget in [7, 64] {
                    let what = format!("{name} {model:?} inline t1={t1} budget={budget}");
                    lockstep_inline(model, &code, t1, setup, budget, &what);
                }
            }
        }
        for t1 in [1, 50] {
            let what = format!("long loop {model:?} inline t1={t1}");
            let c = lockstep_inline(model, &long_loop(2_000), t1, Setup::default(), 97, &what);
            assert!(c.compiled > 0 && c.entries > 0, "{what}: {c:?}");
        }
    }
}

/// One run of the long loop in calls of seven steps: the retired count and
/// compiled entries after every call, the retired count after the first call
/// that entered compiled code, the counters, the registers and the memory.
fn traced(model: CpuModel, t1: u32) -> (Vec<(u64, u64)>, u64, MachineJitCounters, String, Vec<u8>) {
    let (vm, mut cpu) = subject(model, &long_loop(3_000), Some(t1), false, Setup::default());
    let mut trace = Vec::new();
    let mut first = None;
    for _ in 0..10_000 {
        let r = cpu.run_steps(&vm, 7, StepOptions::default()).unwrap();
        let entries = cpu.machine_jit_counters_for_test().entries;
        trace.push((cpu.retired_instructions(), entries));
        if entries > 0 && first.is_none() {
            first = Some(cpu.retired_instructions());
        }
        if !answer(&mut cpu, r.stop()) {
            let mut memory = vec![0; MMIO as usize];
            vm.read_bytes(0, &mut memory).unwrap();
            let counters = cpu.machine_jit_counters_for_test();
            assert_eq!(vm.memory_stats().cache.tier_bg_submitted, 0);
            return (trace, first.unwrap(), counters, live(&cpu.cpu), memory);
        }
    }
    panic!("{model:?} t1={t1}: the loop did not end");
}

/// Two runs of one guest with background off switch to compiled code at the
/// same retired count, enter the same units as often and end in the same
/// state. At T1 = 50 the switch comes later than at T1 = 1, after interpreted
/// turns of the cold blocks.
#[test]
fn inline_tier_up_switches_at_the_same_retired_count_every_run() {
    for model in MODELS {
        let (trace, first, counters, registers, memory) = traced(model, 50);
        assert!(counters.compiled > 0, "{model:?}: {counters:?}");
        // Row 0 of `no_unit` is "cold": turns below T1.
        assert!(counters.no_unit[0] > 0, "{model:?}: no cold turn");
        for run in 1..3 {
            let again = traced(model, 50);
            let what = format!("{model:?} run {run}");
            assert_eq!(again.1, first, "{what}: first compiled entry");
            assert_eq!(again.0, trace, "{what}: per-call trace");
            assert_eq!(again.2, counters, "{what}: counters");
            assert_eq!(again.3, registers, "{what}: registers");
            assert!(again.4 == memory, "{what}: memory");
        }
        let (_, eager, ..) = traced(model, 1);
        assert!(
            eager < first,
            "{model:?}: T1 = 1 at {eager}, T1 = 50 at {first}"
        );
    }
}

/// Background on keeps the worker: requests are submitted to it and the
/// guest's result equals the inline run's.
#[test]
fn background_tier_up_still_submits_to_the_worker() {
    let code = long_loop(50_000);
    let model = CpuModel::I80386;
    let (vm, mut cpu) = subject(model, &code, Some(50), true, Setup::default());
    let (ivm, mut inline) = subject(model, &code, Some(50), false, Setup::default());
    for (vm, cpu) in [(&vm, &mut cpu), (&ivm, &mut inline)] {
        run_to_end(vm, cpu);
    }
    assert!(vm.memory_stats().cache.tier_bg_submitted > 0);
    assert_eq!(ivm.memory_stats().cache.tier_bg_submitted, 0);
    assert!(inline.machine_jit_counters_for_test().compiled > 0);
    assert_eq!(live(&cpu.cpu), live(&inline.cpu));
    same_memory(&vm, &ivm, &SPANS, "background against inline");
}

/// Background off without a threshold stays interpreted: no unit compiles.
#[test]
fn no_threshold_stays_interpreted() {
    let model = CpuModel::I80386;
    let (vm, mut cpu) = subject(model, &long_loop(2_000), None, false, Setup::default());
    run_to_end(&vm, &mut cpu);
    let c = cpu.machine_jit_counters_for_test();
    assert_eq!((c.compiled, c.entries), (0, 0), "{c:?}");
}
