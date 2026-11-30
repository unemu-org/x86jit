//! Background tier-up over a stream of fresh hot code (xj-to9.109): 32-bit
//! protected-mode code at CPL 3 (Segmented: CS, DS and SS based at 1000h with
//! byte-granular limits) runs phases in turn, each a lukewarm loop that
//! reaches the threshold and is left, then a hot loop of two blocks, each
//! phase at new addresses. The worker compiles Machine requests newest
//! first and, where the code provider keeps page tails, publishes each unit
//! alone; neither may change what the guest computes, and units finalized
//! one at a time must still share pages.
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
    let code = guest();
    let mut reference = Vm::new(VmConfig::flat(MEMORY));
    let mut rcpu = setup(&mut reference, &code);
    let expected = pass(&reference, &mut rcpu);

    let jit = JitBackend::new();
    let handle = jit.tier_up_handle();
    let mut vm = Vm::with_backend(VmConfig::flat(MEMORY), Box::new(jit));
    // The production background tier, whatever X86JIT_TEST_MACHINE_JIT names.
    vm.set_machine_jit_for_test(MachineJitMode::Off);
    vm.set_tier_up_after(Some(50));
    vm.set_tier_up_background(true);
    let mut cpu = setup(&mut vm, &code);
    // The first pass races the worker; the second runs after every request
    // completed, so it enters the published units.
    assert_eq!(pass(&vm, &mut cpu), expected);
    handle.wait_idle();
    let before = cpu.machine_jit_counters_for_test().compiled_retired;
    assert_eq!(pass(&vm, &mut cpu), expected);
    let compiled = cpu.machine_jit_counters_for_test().compiled_retired - before;
    assert!(
        compiled * 10 > expected[0] * 9,
        "the second pass ran compiled: {compiled} of {}",
        expected[0]
    );
    let stats = vm.memory_stats();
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
