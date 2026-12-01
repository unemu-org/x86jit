//! xj-to9.112: the code-churn census (`Vcpu::enable_churn_census_for_test`)
//! on a paged CPL 3 Segmented program that keeps generating small routines
//! into a code page and calls each many times, as a graphics layer that
//! builds its blit routines at run time does, with its data stores on the
//! code page (interleaved) or on a page of their own (apart). The final
//! state must equal the interpreter's; the census report is printed.
use super::machine_j1_lockstep::{machine, Subject};
use super::machine_j34_paged::PAGED_USER;
use iced_x86::code_asm::*;
use x86jit_core::{
    derive_legacy_context, ChurnCensus, CpuModel, Exit, MachineJitMode, SegmentClass, SegmentId,
    StepOptions, StepStop, Vcpu, Vm,
};
use x86jit_cranelift::JitBackend;

/// DS's base: a DS offset X names linear 10000h + X, which makes the
/// context Segmented (CS, ES, SS and FS stay flat).
const DS_BASE: u32 = 0x10000;
/// The code page the routines are generated into (linear, identity-mapped,
/// user-writable), four 64-byte slots.
const GEN: u32 = 0x20000;
/// The routine templates (linear), eight of 64 bytes, read through DS.
const TEMPLATES: u32 = 0x40000;
/// A data page apart from the code page (linear).
const APART: u32 = 0x60000;
/// Generations.
const GENERATIONS: u32 = 64;

/// The routine of template `v`: a 16-iteration mix over a counter at
/// linear `data`, which it reads and writes back. Position independent;
/// clobbers EAX, ECX and EDX.
fn routine(v: u32, data: u32) -> Vec<u8> {
    let mut a = CodeAssembler::new(32).unwrap();
    let mut top = a.create_label();
    let offset = data - DS_BASE;
    a.mov(eax, dword_ptr(offset)).unwrap();
    a.add(eax, v * 0x9e37 + 1).unwrap();
    a.mov(ecx, 16u32).unwrap();
    a.set_label(&mut top).unwrap();
    a.add(edx, eax).unwrap();
    a.rol(edx, 3u32).unwrap();
    a.xor(eax, edx).unwrap();
    a.dec(ecx).unwrap();
    a.jnz(top).unwrap();
    a.mov(dword_ptr(offset), eax).unwrap();
    a.ret().unwrap();
    let mut bytes = a.assemble(0).unwrap();
    assert!(bytes.len() <= 64, "{}", bytes.len());
    bytes.resize(64, 0x90);
    bytes
}

/// The generator: each generation copies template `k & 7` into slot
/// `k & 3` of [`GEN`], calls it `calls` times, storing the call count
/// at linear `data + 80h` after each call, then halts after
/// [`GENERATIONS`] (a HLT, which faults at CPL 3).
fn program(data: u32, calls: u32) -> Vec<u8> {
    let mut a = CodeAssembler::new(32).unwrap();
    let mut outer = a.create_label();
    let mut inner = a.create_label();
    let offset = data - DS_BASE;
    a.xor(ebx, ebx).unwrap();
    a.set_label(&mut outer).unwrap();
    // DS:ESI = the template, ES:EDI = the slot (ES is flat).
    a.mov(eax, ebx).unwrap();
    a.and(eax, 7u32).unwrap();
    a.shl(eax, 6u32).unwrap();
    a.lea(esi, dword_ptr(eax + (TEMPLATES - DS_BASE))).unwrap();
    a.mov(eax, ebx).unwrap();
    a.and(eax, 3u32).unwrap();
    a.shl(eax, 6u32).unwrap();
    a.lea(edi, dword_ptr(eax + GEN)).unwrap();
    a.mov(ecx, 16u32).unwrap();
    a.rep().movsd().unwrap();
    a.sub(edi, 64u32).unwrap();
    a.mov(ebp, calls).unwrap();
    a.set_label(&mut inner).unwrap();
    a.call(edi).unwrap();
    a.mov(dword_ptr(offset + 0x80), ebp).unwrap();
    a.dec(ebp).unwrap();
    a.jnz(inner).unwrap();
    a.inc(ebx).unwrap();
    a.cmp(ebx, GENERATIONS).unwrap();
    a.jne(outer).unwrap();
    a.hlt().unwrap();
    a.assemble(0x1000).unwrap()
}

/// A paged CPL 3 machine running [`program`] with its data at `data`.
fn churn_machine(subject: Subject, data: u32, calls: u32) -> (Vm, Vcpu) {
    let (vm, mut cpu) = machine(
        JitBackend::new(),
        CpuModel::I80486Dx,
        &program(data, calls),
        subject,
        PAGED_USER,
        7,
    );
    for v in 0..8 {
        vm.write_bytes(u64::from(TEMPLATES + 64 * v), &routine(v, data))
            .unwrap();
    }
    // A byte-granular DS of 1 MiB at 10000h (DPL 3, read-write data).
    let cache = &mut cpu.cpu.legacy.segments[SegmentId::Ds as usize];
    cache.base = DS_BASE;
    cache.limit = 0xf_ffff;
    cache.attributes = 0x40f3;
    let context = derive_legacy_context(cpu.legacy_cpu_model().unwrap(), &cpu.cpu).unwrap();
    assert_eq!(context.segment_class, SegmentClass::Segmented);
    (vm, cpu)
}

/// The process's retired host instructions.
#[cfg(target_os = "macos")]
fn host_instructions() -> u64 {
    let mut usage = std::mem::MaybeUninit::<libc::rusage_info_v4>::uninit();
    // SAFETY: V4 writes the matching structure, read only after success.
    unsafe {
        if libc::proc_pid_rusage(
            libc::getpid(),
            libc::RUSAGE_INFO_V4,
            usage.as_mut_ptr().cast(),
        ) != 0
        {
            return 0;
        }
        usage.assume_init().ri_instructions
    }
}
#[cfg(not(target_os = "macos"))]
fn host_instructions() -> u64 {
    0
}

fn run(vm: &Vm, cpu: &mut Vcpu) {
    for _ in 0..100_000 {
        let run = cpu
            .run_steps(vm, 1_000_000, StepOptions::default())
            .unwrap();
        match run.stop() {
            StepStop::Exit(Exit::BudgetExhausted) => {}
            // HLT at CPL 3 raises #GP(0) (SDM Vol 2A HLT, "Protected Mode
            // Exceptions"), which outward delivery returns: the end.
            StepStop::Exit(Exit::Exception { vector: 13, .. }) => return,
            other => panic!("{other:?}"),
        }
    }
    panic!("the program did not halt");
}

/// Run the background tier-up with the census on, and the interpreter;
/// the census, the compiled share and the report.
fn census(data: u32, calls: u32) -> (ChurnCensus, u64, u64) {
    let (vm, mut cpu) = churn_machine(Subject::Background(50), data, calls);
    cpu.enable_churn_census_for_test();
    let host = host_instructions();
    run(&vm, &mut cpu);
    let host = host_instructions() - host;
    let (rvm, mut reference) = churn_machine(Subject::Mode(MachineJitMode::Off), data, calls);
    run(&rvm, &mut reference);
    assert_eq!(format!("{:?}", cpu.cpu), format!("{:?}", reference.cpu));
    assert_eq!(cpu.retired_instructions(), reference.retired_instructions());
    for (start, end) in [
        (u64::from(GEN), u64::from(GEN) + 0x1000),
        (0x60000, 0x61000),
    ] {
        let mut a = vec![0; (end - start) as usize];
        let mut b = a.clone();
        vm.read_bytes(start, &mut a).unwrap();
        rvm.read_bytes(start, &mut b).unwrap();
        assert!(a == b, "memory at {start:#x}");
    }
    let census = cpu.churn_census_for_test().expect("enabled");
    let compiled = cpu.machine_jit_counters_for_test().compiled_retired;
    let retired = cpu.retired_instructions();
    // A test build's cost, background compiles included: for comparing
    // the variants only.
    println!(
        "host instructions per retired (test build) {:.1}",
        host as f64 / retired as f64
    );
    print!("{}", census.report(retired, compiled));
    (census, retired, compiled)
}

/// The routines' data on their own code page: every data store of the
/// routine and its caller is a store into a page holding live code.
#[test]
fn generated_routines_with_data_on_their_code_page() {
    let (census, retired, _) = census(GEN + 0xf00, 400);
    let stores: u64 = census.stores.iter().sum();
    assert!(stores > 0, "no code store was drained");
    assert!(census.interleaved_pages() > 0);
    assert!(census.interpreted.values().map(|r| r[1]).sum::<u64>() <= retired);
}

/// The same program with its data on a page of its own: only the copies of
/// the templates store into the code page.
#[test]
fn generated_routines_with_data_apart() {
    let (census, ..) = census(APART + 0xf00, 400);
    let stores: u64 = census.stores.iter().sum();
    assert!(stores > 0, "no code store was drained");
}

/// Short-lived routines: each generation's routine is called 60 times, about
/// the tier-up threshold, so its unit is published, if at all, after its
/// generation has passed.
#[test]
fn short_lived_generated_routines() {
    let (census, retired, compiled) = census(APART + 0xf00, 60);
    // The share depends on compile latency; the census accounts for it.
    assert!(compiled < retired, "{compiled} of {retired} compiled");
    assert!(census.units[3] <= census.units[0]);
    // Whether a routine's unit is published before its slot is rewritten,
    // and so dropped with an age, is the compile latency this census
    // measures: only units published under the census are aged.
    assert!(census.dropped_ages.iter().sum::<u64>() <= census.units[3]);
}
