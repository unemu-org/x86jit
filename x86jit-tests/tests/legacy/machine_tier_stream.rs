//! Background tier-up over a stream of fresh hot code (xj-to9.109): 32-bit
//! protected-mode code at CPL 3 (Segmented: CS, DS and SS based at 1000h with
//! byte-granular limits) runs phases in turn, each a lukewarm loop that
//! reaches the threshold and is left, then a hot loop of two blocks, each
//! phase at new addresses. The worker compiles Machine requests newest
//! first and, where the code provider keeps page tails, publishes each unit
//! alone; neither may change what the guest computes, and units finalized
//! one at a time must still share pages. With four compile workers
//! (xj-to9.111) units are generated in parallel and published in groups,
//! also while the guest rewrites code whose requests are in flight.
use iced_x86::code_asm::*;
use x86jit_core::{
    CpuMode, CpuModel, ExceptionDelivery, Exit, MachineJitMode, Prot, Reg, RegionKind, Vcpu, Vm,
    VmConfig,
};
use x86jit_cranelift::JitBackend;

const MEMORY: u64 = 0x10_0000;
const BASE: u64 = 0x1000;
const CODE: u64 = 0x1_0000;
const PHASES: u32 = 48;

fn guest() -> Vec<u8> {
    let mut a = CodeAssembler::new(32).unwrap();
    for i in 0..PHASES {
        let mut warm = a.create_label();
        a.mov(esi, 60u32).unwrap();
        a.set_label(&mut warm).unwrap();
        a.add(ebp, (i + 1) as i32).unwrap();
        a.dec(esi).unwrap();
        a.jnz(warm).unwrap();
        let mut top = a.create_label();
        let mut skip = a.create_label();
        a.mov(ecx, 400u32).unwrap();
        a.set_label(&mut top).unwrap();
        a.add(eax, (2 * i + 1) as i32).unwrap();
        a.xor(ebx, eax).unwrap();
        a.test(eax, 2).unwrap();
        a.jz(skip).unwrap();
        a.inc(edx).unwrap();
        a.set_label(&mut skip).unwrap();
        a.dec(ecx).unwrap();
        a.jnz(top).unwrap();
    }
    a.hlt().unwrap();
    a.assemble(CODE).unwrap()
}

fn setup(vm: &mut Vm, code: &[u8]) -> Vcpu {
    vm.set_cpu_mode(CpuMode::Compat32);
    vm.set_cpu_model(CpuModel::I80386);
    vm.set_exception_delivery(ExceptionDelivery::Outward);
    vm.map(0, MEMORY as usize, Prot::RWX, RegionKind::Ram)
        .unwrap();
    vm.write_bytes(BASE + CODE, code).unwrap();
    let mut cpu = vm.new_vcpu();
    cpu.cpu.legacy.cr0 = 1;
    cpu.cpu.legacy.cpl = 3;
    for (i, segment) in cpu.cpu.legacy.segments.iter_mut().enumerate() {
        segment.base = BASE as u32;
        segment.limit = (MEMORY - BASE - 1) as u32;
        segment.attributes = (if i == 0 { 0x9b } else { 0x93 }) | 0x4000 | (3 << 5);
        segment.unusable = 0;
    }
    cpu.cpu.cs = 11;
    cpu.cpu.ds = 19;
    cpu.cpu.es = 19;
    cpu.cpu.ss = 27;
    cpu.set_a20_enabled(true);
    cpu
}

/// One pass from the first phase; CPL 3 stops at HLT with #GP(0) (SDM Vol 2A
/// HLT).
fn pass(vm: &Vm, cpu: &mut Vcpu) -> [u64; 5] {
    for reg in [Reg::Rax, Reg::Rbx, Reg::Rdx, Reg::Rbp] {
        cpu.set_reg(reg, 0);
    }
    cpu.set_reg(Reg::Rip, CODE);
    cpu.set_reg(Reg::Rsp, 0x8000);
    let before = cpu.retired_instructions();
    let exit = cpu.run(vm, None);
    assert!(
        matches!(exit, Exit::Exception { vector: 13, .. }),
        "{exit:?}"
    );
    [
        cpu.retired_instructions() - before,
        cpu.reg(Reg::Rax),
        cpu.reg(Reg::Rbx),
        cpu.reg(Reg::Rdx),
        cpu.reg(Reg::Rbp),
    ]
}

#[test]
fn fresh_code_stream_matches_the_interpreter_and_packs_units_alone() {
    fresh_code_stream(1);
}

#[test]
fn fresh_code_stream_with_four_compile_workers_matches_the_interpreter() {
    fresh_code_stream(4);
}

fn fresh_code_stream(workers: usize) {
    let code = guest();
    let mut reference = Vm::new(VmConfig::flat(MEMORY));
    let mut rcpu = setup(&mut reference, &code);
    let expected = pass(&reference, &mut rcpu);

    let jit = JitBackend::new().with_compile_workers(workers);
    let handle = jit.tier_up_handle();
    let mut vm = Vm::with_backend(VmConfig::flat(MEMORY), Box::new(jit));
    // The production background tier, whatever X86JIT_TEST_MACHINE_JIT names.
    vm.set_machine_jit_for_test(MachineJitMode::Off);
    vm.set_tier_up_after(Some(50));
    vm.set_tier_up_background(true);
    let mut cpu = setup(&mut vm, &code);
    // Each pass but the first runs after every request completed, so it enters
    // the published units. An optimized interpreter ends a pass while the
    // queue is full: refused blocks count toward the threshold again, and a
    // later pass requests them.
    assert_eq!(pass(&vm, &mut cpu), expected);
    let mut compiled = 0;
    for _ in 0..8 {
        handle.wait_idle();
        let before = cpu.machine_jit_counters_for_test().compiled_retired;
        assert_eq!(pass(&vm, &mut cpu), expected);
        compiled = cpu.machine_jit_counters_for_test().compiled_retired - before;
        if compiled * 10 > expected[0] * 9 {
            break;
        }
    }
    assert!(
        compiled * 10 > expected[0] * 9,
        "the last pass ran compiled: {compiled} of {}",
        expected[0]
    );
    // A compile that completes after a pass's last turn is published at the
    // first turn of the next pass: pass again until none is left over.
    handle.wait_idle();
    let mut stats = vm.memory_stats();
    for _ in 0..8 {
        if stats.cache.tier_bg_published == stats.backend.compiled_units_total {
            break;
        }
        assert_eq!(pass(&vm, &mut cpu), expected);
        handle.wait_idle();
        stats = vm.memory_stats();
    }
    let units = stats.backend.compiled_units_total;
    // Each phase requests its lukewarm loop and its hot loop's blocks.
    assert!(units >= u64::from(PHASES) * 2, "{units} units");
    assert_eq!(stats.cache.tier_bg_published, units);
    if stats.backend.code_regions != 0 {
        // A provider that keeps tails: units finalized one at a time share
        // pages, so committed code stays within the emitted bytes plus one
        // page of slack per module and region (decision-17).
        let page = 64 << 10;
        assert!(
            stats.backend.code_bytes_committed
                <= stats.backend.code_bytes_used + 2 * stats.backend.code_regions * page,
            "committed {} used {} emitted {} for {units} units",
            stats.backend.code_bytes_committed,
            stats.backend.code_bytes_used,
            stats.backend.code_bytes_emitted
        );
        // Finalized alone, each unit would hold at least a page of its own.
        assert!(
            stats.backend.code_bytes_committed < units * 2048,
            "committed {} for {units} units",
            stats.backend.code_bytes_committed
        );
    }
}

/// Phases of [`patching_guest`].
const PATCHED: usize = 16;

/// Like [`guest`], with each phase's hot loop adding an imm32 that the phase
/// rewrites through DS once the loop ends (`add dword [imm], 10001h`): a code
/// write into blocks whose requests may still be in flight, so each pass runs
/// different bytes. `at` holds the immediates' offsets, from a first assembly.
fn patching_guest(at: &[u64]) -> (Vec<u8>, Vec<u64>) {
    let mut a = CodeAssembler::new(32).unwrap();
    let mut labels = Vec::new();
    for i in 0..PATCHED {
        let mut warm = a.create_label();
        a.mov(esi, 60u32).unwrap();
        a.set_label(&mut warm).unwrap();
        a.add(ebp, (i + 1) as i32).unwrap();
        a.dec(esi).unwrap();
        a.jnz(warm).unwrap();
        let mut top = a.create_label();
        let mut skip = a.create_label();
        a.mov(ecx, 400u32).unwrap();
        a.set_label(&mut top).unwrap();
        // 05 id: the immediate is the instruction's bytes 1-4.
        a.add(eax, 0x1234_0001 + 0x100 * i as i32).unwrap();
        a.xor(ebx, eax).unwrap();
        a.test(eax, 2).unwrap();
        a.jz(skip).unwrap();
        a.inc(edx).unwrap();
        a.set_label(&mut skip).unwrap();
        a.dec(ecx).unwrap();
        a.jnz(top).unwrap();
        a.add(dword_ptr(at.get(i).copied().unwrap_or(0)), 0x1_0001)
            .unwrap();
        labels.push(top);
    }
    a.hlt().unwrap();
    let result = a
        .assemble_options(
            CODE,
            iced_x86::BlockEncoderOptions::RETURN_NEW_INSTRUCTION_OFFSETS,
        )
        .unwrap();
    let imms = labels
        .iter()
        .map(|label| result.label_ip(label).unwrap() + 1)
        .collect();
    (result.inner.code_buffer, imms)
}

/// xj-to9.111 stress: four compile workers while the guest rewrites the code
/// of requests in flight, so units compiled for a proof generation that has
/// moved arrive, and published units are retired and reclaimed while the
/// workers compile. Every pass equals the interpreter, which runs the same
/// rewrites: no stale unit is ever entered. The first pass runs with the
/// compiler held, so its units compile after the code they were requested for
/// was rewritten, and those completions are rejected.
#[test]
fn four_compile_workers_under_code_writes_and_retirement_match_the_interpreter() {
    let (_, imms) = patching_guest(&[]);
    let (code, again) = patching_guest(&imms);
    // [disp32] keeps its length: the second assembly has the same layout.
    assert_eq!(imms, again);
    let mut reference = Vm::new(VmConfig::flat(MEMORY));
    let mut rcpu = setup(&mut reference, &code);

    let jit = JitBackend::new().with_compile_workers(4);
    let handle = jit.tier_up_handle();
    let mut vm = Vm::with_backend(VmConfig::flat(MEMORY), Box::new(jit));
    vm.set_machine_jit_for_test(MachineJitMode::Off);
    vm.set_tier_up_after(Some(50));
    vm.set_tier_up_background(true);
    let mut cpu = setup(&mut vm, &code);
    for round in 0..6 {
        let expected = pass(&reference, &mut rcpu);
        // The first pass, before any unit of this code was published (whose
        // drops would demote its page): its requests wait while it rewrites.
        let held = (round == 0).then(|| handle.pause_compiler());
        assert_eq!(pass(&vm, &mut cpu), expected, "pass {round}");
        drop(held);
        if round % 2 == 0 {
            handle.wait_idle();
        }
    }
    handle.wait_idle();
    // A last pass drains every completion.
    let expected = pass(&reference, &mut rcpu);
    assert_eq!(pass(&vm, &mut cpu), expected, "last pass");
    let mut written = vec![0u8; code.len()];
    vm.read_bytes(BASE + CODE, &mut written).unwrap();
    let mut reference_code = vec![0u8; code.len()];
    reference
        .read_bytes(BASE + CODE, &mut reference_code)
        .unwrap();
    assert_eq!(written, reference_code);
    let stats = vm.memory_stats();
    assert!(stats.backend.compiled_units_total > 0);
    assert!(
        stats.cache.tier_bg_rejected > 0,
        "no completion for moved code was rejected: {:?}",
        stats.cache
    );
    // Whether a unit lands between two rewrites is the host's timing.
    println!(
        "published {}, rejected {}, compiled retired {}",
        stats.cache.tier_bg_published,
        stats.cache.tier_bg_rejected,
        cpu.machine_jit_counters_for_test().compiled_retired
    );
}
