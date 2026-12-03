//! A paged CPL-3 Segmented routine rewritten between calls. The caller, on the routine's own page,
//! calls it continuously and every few calls rewrites it in one of four
//! ways: a different immediate, a different opcode byte, the same bytes
//! again (a copy of the routine's template over itself), or no rewrite but
//! a data store right after the routine, in its 64-byte granule. The final
//! state must equal the interpreter's; the churn census and the compiles
//! per million retired are printed, and the compiles are bounded.
#[path = "../support/descriptor_fixture.rs"]
#[allow(dead_code)]
mod fixture;
use super::machine_j1_lockstep::Setup;
use super::machine_j1_lockstep::{machine as first_generation_machine, Subject};

// These witnesses isolate retained-unit behavior after a previous rewrite.
// The unprimed burst and one-shot witnesses below exercise history discovery.
fn machine(
    backend: JitBackend,
    model: CpuModel,
    code: &[u8],
    subject: Subject,
    setup: Setup,
    seed: u64,
) -> (Vm, Vcpu) {
    let (vm, cpu) = first_generation_machine(backend, model, code, subject, setup, seed);
    for page in 0..128 {
        unsafe {
            // SAFETY: the witness controls publications and invalidation before executing cached code.
            vm.test_support_cache()
        }
        .remember_machine_rewrite_for_test(page * 4096);
    }
    (vm, cpu)
}
use super::machine_j34_paged::{lockstep, lockstep_backend, PAGED_USER};
use iced_x86::code_asm::*;
use x86jit_core::{
    derive_legacy_context, ChurnCensus, CpuModel, Exit, MachineJitMode, SegmentClass, SegmentId,
    StepOptions, StepStop, Vcpu, Vm,
};
use x86jit_cranelift::JitBackend;

/// DS's base: a DS offset X names linear 10000h + X (a Segmented context).
const DS_BASE: u32 = 0x10000;
/// The routine, on the caller's code page (linear).
const ROUTINE: u32 = 0x1800;
/// The routine's template (linear), read through DS at offset F000h.
const TEMPLATE: u32 = 0x1f000;
/// The routine's counter (linear), on the template's page, at DS offset
/// FF00h: both within 16-bit offsets.
const DATA: u32 = 0x1ff00;
/// Calls, and calls between two rewrites.
const CALLS: u32 = 60_000;
const EVERY: u32 = 8;

/// How the caller writes the routine's page.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Rewrite {
    /// A different ADD immediate every `EVERY` calls.
    Immediate,
    /// Different ADD and XOR immediates every `EVERY` calls: each field
    /// patched once per pass.
    Immediates,
    /// `ROL EDX, 3` and `ROR EDX, 3` in turn (a ModRM byte) every `EVERY`
    /// calls.
    Opcode,
    /// The template copied over the routine every `EVERY` calls: the same
    /// bytes.
    Identical,
    /// The template copied over the routine, then a different ADD
    /// immediate, every `EVERY` calls: a generator that emits the routine
    /// anew with one parameter.
    CopyPatched,
    /// No rewrite; a store after the routine's last byte, in its granule,
    /// every call.
    Neighbour,
    /// The same store to a data page, for measuring the drain premium.
    NeighbourElsewhere,
    /// A code byte changed and restored two instructions later, before the
    /// routine runs again, every `EVERY` calls (32-bit): a generator whose
    /// emissions overlap.
    Transient,
}

/// The routine's code size: 16 or 32 (CS.D).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Bits(pub(crate) u32);

/// The routine's bytes, and the offsets of its ADD and XOR immediates and of
/// the ModRM byte of its ROL.
fn routine(bits: Bits) -> (Vec<u8>, u32, u32, u32) {
    let mut a = CodeAssembler::new(bits.0).unwrap();
    let mut top = a.create_label();
    let data = DATA - DS_BASE;
    if bits.0 == 32 {
        a.mov(eax, dword_ptr(data)).unwrap();
        a.add(eax, 0x1234_5678).unwrap();
        a.xor(eax, 0x0bad_f00du32 as i32).unwrap();
        a.mov(ecx, 8u32).unwrap();
        a.set_label(&mut top).unwrap();
        a.add(edx, eax).unwrap();
        a.rol(edx, 3u32).unwrap();
        a.dec(ecx).unwrap();
        a.jnz(top).unwrap();
        a.mov(dword_ptr(data), eax).unwrap();
    } else {
        a.mov(ax, word_ptr(data)).unwrap();
        a.add(ax, 0x1234).unwrap();
        a.xor(ax, 0x0bad).unwrap();
        a.mov(cx, 8u32).unwrap();
        a.set_label(&mut top).unwrap();
        a.add(dx, ax).unwrap();
        a.rol(dx, 3u32).unwrap();
        a.dec(cx).unwrap();
        a.jnz(top).unwrap();
        a.mov(word_ptr(data), ax).unwrap();
    }
    a.ret().unwrap();
    let mut bytes = a.assemble(u64::from(ROUTINE)).unwrap();
    // SDM Vol 2B §4.3 MOV, Vol 2A §3.3 ADD, Vol 2D §6.1 XOR:
    // the accumulator encodings locate the fields patched by this fixture.
    assert_eq!(bytes[0], 0xa1);
    let disp = bits.0 / 8;
    let add = 1 + disp;
    assert_eq!(bytes[add as usize], 0x05);
    let xor = add + 1 + disp;
    assert_eq!(bytes[xor as usize], 0x35);
    // SDM Vol 2B §4.3 RCL/RCR/ROL/ROR: C1 /0 ib locates this rotation.
    let rol = bytes
        .windows(3)
        .position(|w| w == [0xc1, 0xc2, 0x03])
        .unwrap() as u32;
    while !bytes.len().is_multiple_of(4) {
        bytes.push(0x90);
    }
    (bytes, add + 1, xor + 1, rol + 1)
}

/// The caller at 1000h: `CALLS` calls of the routine, rewriting it as
/// `rewrite` says, then HLT (which faults at CPL 3). Code of the routine's
/// size; its stores name the routine through flat ES (DS's base lies above
/// it).
fn program(rewrite: Rewrite, bits: Bits, calls: u32, every: u32) -> Vec<u8> {
    program_with_warmup(rewrite, bits, calls, every, 0)
}

fn program_with_warmup(
    rewrite: Rewrite,
    bits: Bits,
    calls: u32,
    every: u32,
    warmup: u32,
) -> Vec<u8> {
    if bits.0 == 16 {
        return program16(rewrite, calls, every, warmup);
    }
    let (bytes, add, xor, modrm) = routine(bits);
    let mut a = CodeAssembler::new(32).unwrap();
    let mut top = a.create_label();
    let mut skip = a.create_label();
    let at = |offset: u32| ROUTINE + offset;
    a.xor(ebx, ebx).unwrap();
    a.set_label(&mut top).unwrap();
    a.mov(eax, ROUTINE).unwrap();
    a.call(eax).unwrap();
    a.inc(ebx).unwrap();
    if matches!(rewrite, Rewrite::Neighbour | Rewrite::NeighbourElsewhere) {
        let target = if rewrite == Rewrite::Neighbour {
            at(bytes.len() as u32)
        } else {
            0x6800
        };
        a.mov(dword_ptr(target).es(), ebx).unwrap();
    } else {
        if warmup != 0 {
            a.mov(dword_ptr(at(bytes.len() as u32)).es(), ebx).unwrap();
            a.cmp(ebx, warmup).unwrap();
            a.jb(skip).unwrap();
        }
        a.test(ebx, every - 1).unwrap();
        a.jnz(skip).unwrap();
        let copy = |a: &mut CodeAssembler| {
            a.mov(esi, TEMPLATE - DS_BASE).unwrap();
            a.mov(edi, ROUTINE).unwrap();
            a.mov(ecx, bytes.len() as u32 / 4).unwrap();
            a.rep().movsd().unwrap();
        };
        match rewrite {
            Rewrite::Immediate => a.mov(dword_ptr(at(add)).es(), ebx).unwrap(),
            Rewrite::Immediates => {
                a.mov(dword_ptr(at(add)).es(), ebx).unwrap();
                a.lea(esi, dword_ptr(ebx * 2 + 1)).unwrap();
                a.mov(dword_ptr(at(xor)).es(), esi).unwrap();
            }
            Rewrite::Opcode => a.xor(byte_ptr(at(modrm)).es(), 0x08u32).unwrap(),
            Rewrite::Transient => {
                a.xor(byte_ptr(at(modrm)).es(), 0x08u32).unwrap();
                a.nop().unwrap();
                a.xor(byte_ptr(at(modrm)).es(), 0x08u32).unwrap();
            }
            Rewrite::Identical => copy(&mut a),
            Rewrite::CopyPatched => {
                copy(&mut a);
                a.mov(dword_ptr(at(add)).es(), ebx).unwrap();
            }
            Rewrite::Neighbour | Rewrite::NeighbourElsewhere => unreachable!(),
        }
        a.set_label(&mut skip).unwrap();
    }
    a.cmp(ebx, calls).unwrap();
    a.jne(top).unwrap();
    a.hlt().unwrap();
    let code = a.assemble(0x1000).unwrap();
    assert!(code.len() <= (ROUTINE - 0x1000) as usize);
    code
}

/// [`program`] in 16-bit code (CS.D = 0): 16-bit offsets and fields.
fn program16(rewrite: Rewrite, calls: u32, every: u32, warmup: u32) -> Vec<u8> {
    let (bytes, add, xor, modrm) = routine(Bits(16));
    let mut a = CodeAssembler::new(16).unwrap();
    let mut top = a.create_label();
    let mut skip = a.create_label();
    let at = |offset: u32| ROUTINE + offset;
    a.xor(bx, bx).unwrap();
    a.set_label(&mut top).unwrap();
    a.mov(ax, ROUTINE).unwrap();
    a.call(ax).unwrap();
    a.inc(bx).unwrap();
    if matches!(rewrite, Rewrite::Neighbour | Rewrite::NeighbourElsewhere) {
        let target = if rewrite == Rewrite::Neighbour {
            at(bytes.len() as u32)
        } else {
            0x6800
        };
        a.mov(word_ptr(target).es(), bx).unwrap();
    } else {
        if warmup != 0 {
            a.mov(word_ptr(at(bytes.len() as u32)).es(), bx).unwrap();
            a.cmp(bx, warmup).unwrap();
            a.jb(skip).unwrap();
        }
        a.test(bx, every - 1).unwrap();
        a.jnz(skip).unwrap();
        let copy = |a: &mut CodeAssembler| {
            a.mov(si, TEMPLATE - DS_BASE).unwrap();
            a.mov(di, ROUTINE).unwrap();
            a.mov(cx, bytes.len() as u32 / 2).unwrap();
            a.rep().movsw().unwrap();
        };
        match rewrite {
            Rewrite::Immediate => a.mov(word_ptr(at(add)).es(), bx).unwrap(),
            Rewrite::Immediates => {
                a.mov(word_ptr(at(add)).es(), bx).unwrap();
                a.mov(si, bx).unwrap();
                a.add(si, si).unwrap();
                a.inc(si).unwrap();
                a.mov(word_ptr(at(xor)).es(), si).unwrap();
            }
            Rewrite::Opcode => a.xor(byte_ptr(at(modrm)).es(), 0x08u32).unwrap(),
            Rewrite::Identical => copy(&mut a),
            Rewrite::CopyPatched => {
                copy(&mut a);
                a.mov(word_ptr(at(add)).es(), bx).unwrap();
            }
            Rewrite::Transient => {
                a.xor(byte_ptr(at(modrm)).es(), 0x08u32).unwrap();
                a.nop().unwrap();
                a.xor(byte_ptr(at(modrm)).es(), 0x08u32).unwrap();
            }
            Rewrite::Neighbour | Rewrite::NeighbourElsewhere => unreachable!(),
        }
        a.set_label(&mut skip).unwrap();
    }
    a.cmp(bx, calls).unwrap();
    a.jne(top).unwrap();
    a.hlt().unwrap();
    let code = a.assemble(0x1000).unwrap();
    assert!(code.len() <= (ROUTINE - 0x1000) as usize);
    code
}

/// A paged CPL 3 Segmented machine running [`program`] in `bits`-bit
/// code: a 16-bit CS is a 64 KiB code segment at base 0 (CS.D = 0).
pub(crate) fn rewrite_machine(
    subject: Subject,
    rewrite: Rewrite,
    bits: Bits,
    model: CpuModel,
    (calls, every): (u32, u32),
) -> (Vm, Vcpu) {
    let (vm, mut cpu) = machine(
        JitBackend::new(),
        model,
        &program(rewrite, bits, calls, every),
        subject,
        PAGED_USER,
        11,
    );
    setup(&vm, &mut cpu, bits);
    (vm, cpu)
}

/// The routine, its template and the segments of `rewrite_machine`.
fn setup(vm: &Vm, cpu: &mut Vcpu, bits: Bits) {
    let (bytes, ..) = routine(bits);
    vm.write_bytes(u64::from(ROUTINE), &bytes).unwrap();
    vm.write_bytes(u64::from(TEMPLATE), &bytes).unwrap();
    // SDM Vol 3A §3.4.5: byte-granular read/write DS, DPL 3 or 0.
    let cache = &mut cpu.cpu.legacy.segments[SegmentId::Ds as usize];
    cache.base = DS_BASE;
    cache.limit = 0xf_ffff;
    cache.attributes = if cpu.cpu.legacy.cpl == 3 {
        0x40f3
    } else {
        0x4093
    };
    if bits.0 == 16 {
        // DPL 3 execute/read code, byte-granular, D = 0 (SDM Vol 3A §3.4.5).
        let code = &mut cpu.cpu.legacy.segments[SegmentId::Cs as usize];
        code.limit = 0xffff;
        code.attributes = if cpu.cpu.legacy.cpl == 3 {
            0x00fb
        } else {
            0x009b
        };
        fixture::descriptor(vm, 0x2008, 0, 0xffff, 0x00fb);
    }
    let context = derive_legacy_context(cpu.legacy_cpu_model().unwrap(), &cpu.cpu).unwrap();
    assert_eq!(context.segment_class, SegmentClass::Segmented);
    assert_eq!(u32::from(context.default_operand_bits), bits.0);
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
            // SDM Vol 2A §3.3 HLT, Protected Mode Exceptions: CPL 3
            // raises #GP(0), which outward delivery returns: the end.
            StepStop::Exit(Exit::Exception { vector: 13, .. }) => return,
            other => panic!("{other:?}"),
        }
    }
    panic!("the program did not halt");
}

/// What a census run of `rewrite` did.
struct Outcome {
    census: ChurnCensus,
    retired: u64,
    compiled: u64,
    /// Units published (this vCPU's `compiled` counter).
    units: u64,
}

/// Run `rewrite` with forced publication and the census on, and the
/// interpreter, and compare them.
fn outcome(rewrite: Rewrite, bits: Bits) -> Outcome {
    let (vm, mut cpu) = rewrite_machine(
        Subject::Mode(MachineJitMode::Forced),
        rewrite,
        bits,
        CpuModel::I80486Dx,
        (CALLS, EVERY),
    );
    cpu.enable_churn_census_for_test();
    let host = host_instructions();
    run(&vm, &mut cpu);
    let host = host_instructions() - host;
    let census = cpu.churn_census_for_test().expect("enabled");
    cpu.disable_churn_census_for_test();
    let (rvm, mut reference) = rewrite_machine(
        Subject::Mode(MachineJitMode::Off),
        rewrite,
        bits,
        CpuModel::I80486Dx,
        (CALLS, EVERY),
    );
    run(&rvm, &mut reference);
    assert_eq!(format!("{:?}", cpu.cpu), format!("{:?}", reference.cpu));
    assert_eq!(cpu.retired_instructions(), reference.retired_instructions());
    for (start, end) in [(0x1000u64, 0x2000u64), (0x6000, 0x7000), (0x1f000, 0x20000)] {
        let mut a = vec![0; (end - start) as usize];
        let mut b = a.clone();
        vm.read_bytes(start, &mut a).unwrap();
        rvm.read_bytes(start, &mut b).unwrap();
        assert!(a == b, "{rewrite:?}: memory at {start:#x}");
    }
    assert_eq!(census.lost, 0, "the census must retain every event");
    let counters = cpu.machine_jit_counters_for_test();
    let retired = cpu.retired_instructions();
    let units = counters.compiled;
    println!(
        "{rewrite:?} {}-bit: compiled {:.1} %, host instructions per retired (test build) {:.1}, \
         units published {units} ({:.1} per million retired)",
        bits.0,
        100.0 * counters.compiled_retired as f64 / retired as f64,
        host as f64 / retired as f64,
        units as f64 * 1e6 / retired as f64,
    );
    print!("{}", census.report(retired, counters.compiled_retired));
    Outcome {
        census,
        retired,
        compiled: counters.compiled_retired,
        units,
    }
}

/// The store kinds of [`ChurnCensus::stores`] by name.
fn stores(census: &ChurnCensus, name: &str) -> u64 {
    let at = ChurnCensus::STORE_NAMES
        .iter()
        .position(|n| n.starts_with(name))
        .unwrap();
    census.stores[at]
}

/// A data store beside the routine, in its granule, drops nothing: no
/// store hits its code, its units are published once.
#[test]
fn a_store_beside_a_routine_drops_none_of_its_units() {
    for bits in [Bits(32), Bits(16)] {
        let o = outcome(Rewrite::Neighbour, bits);
        assert!(o.census.units[0] <= 16, "requests {}", o.census.units[0]);
        assert!(o.units <= 16, "{bits:?}: {} units", o.units);
        assert!(
            o.compiled * 100 > o.retired * 95,
            "{bits:?}: {} of {}",
            o.compiled,
            o.retired
        );
    }
}

/// Rewriting identical bytes drops interpreter proofs and revalidates compiled units.
#[test]
fn an_identical_rewrite_keeps_the_routine_compiled() {
    for bits in [Bits(32), Bits(16)] {
        let o = outcome(Rewrite::Identical, bits);
        assert!(o.census.units[0] <= 16, "requests {}", o.census.units[0]);
        assert!(o.units <= 16, "{bits:?}: {} units", o.units);
        assert!(
            o.compiled * 100 > o.retired * 95,
            "{bits:?}: {} of {}",
            o.compiled,
            o.retired
        );
    }
}

/// Patched immediates become live fields (xj-to9.46), 16-bit code too,
/// each field patched once per pass included: the routine stays compiled.
#[test]
fn patched_immediates_stay_compiled_as_live_fields() {
    for bits in [Bits(32), Bits(16)] {
        for rewrite in [Rewrite::Immediate, Rewrite::Immediates] {
            let o = outcome(rewrite, bits);
            assert!(
                stores(&o.census, "absorbed") > 0,
                "{rewrite:?} {bits:?}: no store absorbed"
            );
            assert!(o.units <= 32, "{rewrite:?} {bits:?}: {} units", o.units);
        }
    }
}

/// Every rewrite, against the interpreter in lockstep at every call
/// (`machine_j34_paged::lockstep`: the stop, the steps, the full state,
/// the TLB and the written RAM), under the Forced, Delayed and background
/// modes, chains on and off, in 16- and 32-bit code.
#[test]
fn rewritten_routines_equal_the_interpreter() {
    const SUBJECTS: [(Subject, bool, u64); 5] = [
        (Subject::Mode(MachineJitMode::Forced), false, 97),
        (Subject::Mode(MachineJitMode::Forced), true, 1000),
        (Subject::Mode(MachineJitMode::Delayed(3)), false, 1000),
        (Subject::Background(1), false, 1000),
        (Subject::Background(50), true, 997),
    ];
    let mut background = 0;
    for bits in [Bits(32), Bits(16)] {
        for rewrite in [
            Rewrite::Identical,
            Rewrite::CopyPatched,
            Rewrite::Transient,
            Rewrite::Opcode,
            Rewrite::Immediates,
            Rewrite::Neighbour,
        ] {
            for (subject, chain_off, budget) in SUBJECTS {
                let what = format!("{rewrite:?} {bits:?} {subject:?} chain_off={chain_off}");
                // A background worker is drained after the first call, which
                // requested the routine's blocks: a short program need not
                // outlast the host's compile latency.
                let backend = JitBackend::new();
                let idle = backend.tier_up_handle();
                let is_background = matches!(subject, Subject::Background(_));
                let (counters, stop) = lockstep_backend(
                    backend,
                    CpuModel::I80486Dx,
                    &program(rewrite, bits, 600, EVERY),
                    subject,
                    Setup {
                        chain_off,
                        ..PAGED_USER
                    },
                    11,
                    &|vm, cpu| setup(vm, cpu, bits),
                    &mut |call| {
                        if is_background && call == 1 {
                            idle.wait_idle();
                        }
                        budget
                    },
                    &what,
                );
                assert!(
                    matches!(stop, StepStop::Exit(Exit::Exception { vector: 13, .. })),
                    "{what}: {stop:?}"
                );
                // A rewrite can still cancel a background unit of a program.
                if is_background {
                    background += counters.entries;
                } else {
                    assert!(counters.entries > 0, "{what}: nothing ran compiled");
                }
            }
        }
    }
    assert!(background > 0, "no background unit ran");
}

/// The routine's bytes differ only while it does not run.
#[test]
fn a_transient_change_keeps_the_routine_compiled() {
    let o = outcome(Rewrite::Transient, Bits(32));
    assert!(
        o.compiled * 100 > o.retired * 95,
        "{} of {}",
        o.compiled,
        o.retired
    );
}

/// Source rewrites at varied instruction budgets, including entry while the
/// changed opcode is still visible, across the compiled protected classes.
#[test]
fn rewrites_revalidate_in_every_protected_fetch_context() {
    for model in [CpuModel::I80386, CpuModel::I80486Dx] {
        for bits in [Bits(16), Bits(32)] {
            for paged in [false, true] {
                for user in [false, true] {
                    for cs_base in [0, 0x10000] {
                        for (subject, chain_off) in [
                            (Subject::Mode(MachineJitMode::Forced), false),
                            (Subject::Mode(MachineJitMode::Forced), true),
                            (Subject::Mode(MachineJitMode::Delayed(3)), false),
                            (Subject::Background(1), true),
                        ] {
                            for rewrite in [
                                Rewrite::Identical,
                                Rewrite::Transient,
                                Rewrite::Opcode,
                                Rewrite::CopyPatched,
                            ] {
                                let code = program(rewrite, bits, 24, EVERY);
                                let what = format!("{model:?} {bits:?} paged={paged} user={user} CS={cs_base:x} {subject:?} {rewrite:?}");
                                let (_, stop) = lockstep(
                                    model,
                                    &code,
                                    subject,
                                    Setup {
                                        paged,
                                        user,
                                        chain_off,
                                        ..Setup::default()
                                    },
                                    11,
                                    &|vm, cpu| {
                                        setup(vm, cpu, bits);
                                        // SDM Vol 3A §3.4.3: CS supplies the fetch base;
                                        // ES supplies the rewrite alias's independent base.
                                        cpu.cpu.legacy.segments[SegmentId::Cs as usize].base =
                                            cs_base;
                                        cpu.cpu.legacy.segments[SegmentId::Es as usize].base =
                                            cs_base;
                                        vm.write_bytes(0x1000 + u64::from(cs_base), &code).unwrap();
                                        vm.write_bytes(
                                            u64::from(ROUTINE + cs_base),
                                            &routine(bits).0,
                                        )
                                        .unwrap();
                                    },
                                    &mut |call| 1 + (call as u64 % 67),
                                    &what,
                                );
                                assert!(
                                    !matches!(stop, StepStop::Exit(Exit::BudgetExhausted)),
                                    "{what}: did not finish"
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum Origin {
    Embedder,
    AliasVcpu,
    Device,
}

struct CodeWriter(u8);

impl x86jit_core::DeviceIo for CodeWriter {
    fn access(
        &mut self,
        _: &x86jit_core::DeviceRequest,
        context: &mut x86jit_core::DeviceContext<'_>,
    ) -> x86jit_core::DeviceResult {
        context.write_ram(0x1000, &[self.0]).unwrap();
        x86jit_core::DeviceResult::Handled(0)
    }
}

fn external_pair(subject: Subject, model: CpuModel, state: Setup, real: bool) -> (Vm, Vcpu) {
    let (mut vm, mut cpu) = machine(
        JitBackend::new(),
        model,
        &[0x40, 0x43, 0xeb, 0xfc],
        subject,
        state,
        11,
    );
    vm.register_device_range(x86jit_core::DeviceRange::Mmio(0x9000..0x9001))
        .unwrap();
    if real {
        cpu.cpu = x86jit_core::CpuState::legacy_real_entry([0; 6]);
        cpu.cpu.rip = 0x1000;
    }
    (vm, cpu)
}

fn rewrite_external(vm: &Vm, cpu: &Vcpu, origin: Origin, byte: u8, real: bool) {
    if matches!(origin, Origin::Embedder) {
        vm.write_bytes(0x1000, &[byte]).unwrap();
        return;
    }
    let mut writer = vm.new_vcpu();
    writer.cpu = cpu.cpu.clone();
    writer.cpu.rip = 0x7000;
    let mut a = CodeAssembler::new(if real { 16 } else { 32 }).unwrap();
    if matches!(origin, Origin::Device) {
        a.mov(al, byte_ptr(0x9000)).unwrap();
    } else {
        // 80386 PRM §5.2: the fixture maps 50000h to the code frame.
        a.mov(
            byte_ptr(super::machine_j1_lockstep::CODE_ALIAS as u32),
            u32::from(byte),
        )
        .unwrap();
    }
    vm.write_bytes(0x7000, &a.assemble(0x7000).unwrap())
        .unwrap();
    let run = writer
        .run_steps_with_devices(vm, 1, StepOptions::default(), Some(&mut CodeWriter(byte)))
        .unwrap();
    assert_eq!(run.steps(), 1);
    assert!(matches!(run.stop(), StepStop::Exit(Exit::BudgetExhausted)));
}

/// The source proof used for revalidation belongs to the reader, even when
/// another vCPU, a second mapping or a device produced the store.
#[test]
fn external_rewrites_and_middle_entries_equal_the_interpreter() {
    use super::machine_j1_lockstep::{same, same_memory};
    for model in [CpuModel::I80386, CpuModel::I80486Dx] {
        for (real, paged, user) in [
            (true, false, false),
            (false, false, false),
            (false, false, true),
            (false, true, false),
            (false, true, true),
        ] {
            for origin in [Origin::Embedder, Origin::AliasVcpu, Origin::Device] {
                if matches!(origin, Origin::AliasVcpu) && (!paged || real) {
                    continue;
                }
                for (subject, chain_off) in [
                    (Subject::Mode(MachineJitMode::Forced), false),
                    (Subject::Mode(MachineJitMode::Delayed(3)), true),
                    (Subject::Background(1), false),
                ] {
                    let state = Setup {
                        paged,
                        user,
                        chain_off,
                        ..Setup::default()
                    };
                    let (avm, mut a) = external_pair(subject, model, state, real);
                    let (bvm, mut b) =
                        external_pair(Subject::Mode(MachineJitMode::Off), model, state, real);
                    // Warm the reader before exercising writes: 256 calls, and
                    // past them, while nothing ran compiled, until a background
                    // publication lands, bounded by a deadline.
                    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
                    for call in 0.. {
                        let ar = a.run_steps(&avm, 1024, StepOptions::default()).unwrap();
                        let br = b.run_steps(&bvm, 1024, StepOptions::default()).unwrap();
                        assert_eq!(format!("{ar:?}"), format!("{br:?}"));
                        same(&a, &b, "warm reader");
                        let entries = a.machine_jit_counters_for_test().entries;
                        if entries > 8 || (call >= 255 && entries > 0) {
                            break;
                        }
                        assert!(
                            call < 255
                                || matches!(subject, Subject::Background(_))
                                    && std::time::Instant::now() < deadline,
                            "{model:?} {subject:?} real={real}: nothing ran compiled"
                        );
                        std::thread::yield_now();
                    }
                    assert!(
                        a.machine_jit_counters_for_test().entries > 0,
                        "{model:?} {subject:?} real={real}"
                    );
                    let what = format!(
                        "{model:?} {origin:?} {subject:?} real={real} paged={paged} user={user}"
                    );
                    for pass in 0..96 {
                        let changed = if pass % 4 == 0 { 0x48 } else { 0x40 };
                        rewrite_external(&avm, &a, origin, changed, real);
                        rewrite_external(&bvm, &b, origin, changed, real);
                        // Half the transient changes restore before entry;
                        // the others execute while the changed byte is visible.
                        if pass % 8 == 0 {
                            rewrite_external(&avm, &a, origin, 0x40, real);
                            rewrite_external(&bvm, &b, origin, 0x40, real);
                        }
                        let budget = 1 + pass % 31;
                        let ar = a.run_steps(&avm, budget, StepOptions::default()).unwrap();
                        let br = b.run_steps(&bvm, budget, StepOptions::default()).unwrap();
                        assert_eq!(format!("{ar:?}"), format!("{br:?}"), "{what} pass={pass}");
                        same(&a, &b, &what);
                        same_memory(&avm, &bvm, &[(0x1000, 0x5000)], &what);
                        let memory = avm.memory_stats();
                        assert!(memory.cache.compiled_entries <= 8, "{what}: {memory:?}");
                        assert!(memory.backend.code_units_live <= 16, "{what}: {memory:?}");
                    }
                }
            }
        }
    }
}

/// Both programs execute the same number of stores and instructions. Only
/// the destination page differs: a tagged code page or an ordinary data page.
#[test]
fn neighboring_stores_measure_the_drain_premium() {
    let adjacent = outcome(Rewrite::Neighbour, Bits(32));
    let separate = outcome(Rewrite::NeighbourElsewhere, Bits(32));
    assert_eq!(adjacent.retired, separate.retired);
    assert_eq!(stores(&adjacent.census, "dropped a compiled unit"), 0);
    // xj-to9.116: they change no code byte.
    assert_eq!(adjacent.census.drains, 0);
    assert_eq!(separate.census.drains, 0);
}

/// Background publication starts from a compiled routine. Rewriting faster
/// than a worker can compile a cold routine belongs to the cancellation case.
#[test]
fn a_warm_background_routine_revalidates_without_requests() {
    use super::machine_j1_lockstep::same;
    for bits in [Bits(16), Bits(32)] {
        for rewrite in [Rewrite::Identical, Rewrite::Transient] {
            const WARMUP: u32 = 4096;
            let code = program_with_warmup(rewrite, bits, WARMUP + 6000, EVERY * 2, WARMUP);
            let spawn = |backend, subject| {
                let (vm, mut cpu) =
                    machine(backend, CpuModel::I80486Dx, &code, subject, PAGED_USER, 11);
                setup(&vm, &mut cpu, bits);
                (vm, cpu)
            };
            let backend = JitBackend::new();
            let idle = backend.tier_up_handle();
            let (avm, mut a) = spawn(backend, Subject::Background(50));
            let (bvm, mut b) = spawn(JitBackend::new(), Subject::Mode(MachineJitMode::Off));
            let mut warm = false;
            for _ in 0..4096 {
                // The warmup publishes the routine whatever the host's
                // compile latency: the worker is drained before each call.
                idle.wait_idle();
                let ar = a.run_steps(&avm, 256, StepOptions::default()).unwrap();
                let br = b.run_steps(&bvm, 256, StepOptions::default()).unwrap();
                assert_eq!(format!("{ar:?}"), format!("{br:?}"));
                same(&a, &b, "background warmup");
                let calls = a.cpu.gpr[3] & if bits.0 == 16 { 0xffff } else { 0xffff_ffff };
                if calls >= u64::from(WARMUP - 64) {
                    warm = true;
                    break;
                }
                std::thread::yield_now();
            }
            assert!(
                warm && a.machine_jit_counters_for_test().compiled >= 6,
                "worker did not finish warmup"
            );
            a.enable_churn_census_for_test();
            let before = a.machine_jit_counters_for_test().compiled_retired;
            let retired = a.retired_instructions();
            run(&avm, &mut a);
            let census = a.churn_census_for_test().unwrap();
            a.disable_churn_census_for_test();
            run(&bvm, &mut b);
            same(&a, &b, "background rewrite");
            let count = a.machine_jit_counters_for_test().compiled_retired - before;
            let retired = a.retired_instructions() - retired;
            println!("{rewrite:?} {bits:?}: background compiled {count}/{retired}, requests {}, revalidated {}", census.units[0], census.revalidated);
            assert_eq!(census.lost, 0);
            assert!(census.revalidated > 100);
            assert!(census.units[0] <= 20, "requests {}", census.units[0]);
            assert!(count * 100 > retired * 95, "{count}/{retired}");
        }
    }
}

/// A worker completion keeps the original cancellation, including when the
/// source is restored before the completion becomes available to the reader.
#[test]
fn a_rewrite_during_an_inflight_compile_cancels_publication() {
    use super::machine_j1_lockstep::same;
    use std::sync::{
        atomic::{AtomicBool, Ordering},
        mpsc, Arc, Mutex,
    };
    use std::time::Duration;
    for restored in [false, true] {
        let backend = JitBackend::new();
        let idle = backend.tier_up_handle();
        let (arrived_tx, arrived_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let release_rx = Mutex::new(release_rx);
        let first = Arc::new(AtomicBool::new(true));
        backend.set_compiled_code_observer(move |code| {
            if code.guest_rip == 0x1000 && first.swap(false, Ordering::SeqCst) {
                arrived_tx.send(()).unwrap();
                release_rx
                    .lock()
                    .unwrap()
                    .recv_timeout(Duration::from_secs(10))
                    .unwrap();
            }
        });
        let code = [0x40, 0x43, 0xeb, 0xfc];
        let (avm, mut a) = machine(
            backend,
            CpuModel::I80486Dx,
            &code,
            Subject::Background(1),
            PAGED_USER,
            11,
        );
        let (bvm, mut b) = machine(
            JitBackend::new(),
            CpuModel::I80486Dx,
            &code,
            Subject::Mode(MachineJitMode::Off),
            PAGED_USER,
            11,
        );
        a.enable_churn_census_for_test();
        let compare = |a: &mut Vcpu, b: &mut Vcpu, budget| {
            let ar = a.run_steps(&avm, budget, StepOptions::default()).unwrap();
            let br = b.run_steps(&bvm, budget, StepOptions::default()).unwrap();
            assert_eq!(format!("{ar:?}"), format!("{br:?}"));
            same(a, b, "in-flight rewrite");
        };
        compare(&mut a, &mut b, 100);
        arrived_rx.recv_timeout(Duration::from_secs(10)).unwrap();
        avm.write_bytes(0x1000, &[0x48]).unwrap();
        bvm.write_bytes(0x1000, &[0x48]).unwrap();
        compare(&mut a, &mut b, 13);
        if restored {
            avm.write_bytes(0x1000, &[0x40]).unwrap();
            bvm.write_bytes(0x1000, &[0x40]).unwrap();
            compare(&mut a, &mut b, 13);
        }
        release_tx.send(()).unwrap();
        let mut cancelled = false;
        for _ in 0..2048 {
            // The released completion reaches the VM at the next turn.
            idle.wait_idle();
            compare(&mut a, &mut b, 31);
            let census = a.churn_census_for_test().unwrap();
            if census
                .rejected
                .get("cancelled by a store")
                .copied()
                .unwrap_or(0)
                > 0
            {
                cancelled = true;
                break;
            }
            std::thread::yield_now();
        }
        assert!(
            cancelled,
            "restored={restored}: completion was not cancelled"
        );
        a.disable_churn_census_for_test();
    }
}

/// Retained executable allocations count against the same cache and backend
/// gauges, and leave through the existing flush, unmap and domain reset paths.
#[test]
fn suspect_capacity_and_teardown_account_for_real_code() {
    for release in ["flush", "unmap", "reset"] {
        let (mut vm, mut cpu) = external_pair(
            Subject::Mode(MachineJitMode::Forced),
            CpuModel::I80486Dx,
            Setup::default(),
            false,
        );
        vm.write_bytes(0x6000, &[0x90, 0xeb, 0xfd]).unwrap();
        cpu.cpu.rip = 0x6000;
        cpu.run_steps(&vm, 16, StepOptions::default()).unwrap();
        for index in 0..280u64 {
            let at = 0x10000 + index * 16;
            vm.write_bytes(at, &[0x40, 0x43, 0xeb, 0xfc]).unwrap();
            cpu.cpu.rip = at;
            let run = cpu.run_steps(&vm, 3, StepOptions::default()).unwrap();
            assert_eq!(run.steps(), 3);
            vm.write_bytes(at, &[0x40]).unwrap();
            cpu.cpu.rip = 0x6000;
            cpu.run_steps(&vm, 16, StepOptions::default()).unwrap();
        }
        let before = vm.memory_stats();
        // Dispatcher prefixes and the last undrained unit add at most three live units.
        assert!(
            (280..=283).contains(&before.cache.compiled_entries),
            "{release}: {before:?}"
        );
        assert_eq!(
            before.backend.code_units_live, before.cache.compiled_entries,
            "{release}: {before:?}"
        );
        assert!(before.backend.code_bytes_live > 0);
        match release {
            "flush" => {
                unsafe {
                    // SAFETY: the witness controls publications and invalidation before executing cached code.
                    vm.test_support_cache()
                }
                .invalidate_overlapping(0, u64::MAX, || {});
            }
            "unmap" => {
                vm.unmap(0xb000, (super::machine_j1_lockstep::SIZE - 0xb000) as usize)
                    .unwrap();
            }
            "reset" => {
                vm.set_backend(Box::new(JitBackend::new()));
                cpu.cpu.rip = 0x6000;
                cpu.run_steps(&vm, 16, StepOptions::default()).unwrap();
            }
            _ => unreachable!(),
        }
        let after = vm.memory_stats();
        if release == "flush" {
            assert_eq!(after.cache.compiled_entries, 0, "{release}: {after:?}");
        } else {
            assert!(after.cache.compiled_entries <= 3, "{release}: {after:?}");
        }
        assert_eq!(
            after.backend.code_units_live, after.cache.compiled_entries,
            "{release}: {after:?}"
        );
        assert!(after.backend.code_bytes_live < before.backend.code_bytes_live);
        unsafe {
            // SAFETY: the witness controls publications and invalidation before executing cached code.
            vm.test_support_cache()
        }
        .invalidate_overlapping(0, u64::MAX, || {});
        assert_eq!(vm.memory_stats().backend.code_bytes_live, 0);
    }
}

fn rewrite_step(vm: &Vm, cpu: &mut Vcpu, reference: &Vm, other: &mut Vcpu, steps: u64) {
    let a = cpu.run_steps(vm, steps, StepOptions::default()).unwrap();
    let b = other
        .run_steps(reference, steps, StepOptions::default())
        .unwrap();
    assert_eq!(format!("{a:?}"), format!("{b:?}"));
    super::machine_j1_lockstep::same(cpu, other, "rewrite source ownership");
}

fn code_tag_survives(release: &str) {
    for paged in [false, true] {
        if release == "evict" && !paged {
            continue;
        }
        let code = [0xb8, 1, 0, 0, 0, 0xeb, 0xf9];
        let make = |mode| {
            let (mut vm, cpu) = machine(
                JitBackend::new(),
                CpuModel::I80486Dx,
                &code,
                Subject::Mode(mode),
                Setup {
                    paged,
                    ..Setup::default()
                },
                11,
            );
            vm.set_machine_chains_for_test(false);
            vm.write_bytes(0x6000, &[0x90, 0xeb, 0xfd]).unwrap();
            (vm, cpu)
        };
        let (mut vm, mut cpu) = make(MachineJitMode::Forced);
        let (mut reference, mut other) = make(MachineJitMode::Off);
        rewrite_step(&vm, &mut cpu, &reference, &mut other, 2);
        vm.write_bytes(0x1000, &code).unwrap();
        reference.write_bytes(0x1000, &code).unwrap();
        cpu.enable_churn_census_for_test();
        rewrite_step(&vm, &mut cpu, &reference, &mut other, 2);
        let census = cpu.churn_census_for_test().unwrap();
        cpu.disable_churn_census_for_test();
        assert_eq!(census.revalidated, 1);
        match release {
            "drop" => {
                let state = cpu.cpu.clone();
                drop(cpu);
                cpu = vm.new_vcpu();
                cpu.cpu = state;
                let state = other.cpu.clone();
                drop(other);
                other = reference.new_vcpu();
                other.cpu = state;
            }
            "unmap" => {
                vm.unmap(0xa000, 0x1000).unwrap();
                reference.unmap(0xa000, 0x1000).unwrap();
                cpu.cpu.rip = 0x6000;
                other.cpu.rip = 0x6000;
                rewrite_step(&vm, &mut cpu, &reference, &mut other, 2);
            }
            "evict" => {
                cpu.set_paged_proof_bound_for_test(1);
                other.set_paged_proof_bound_for_test(1);
                vm.write_bytes(0x6000, &[0x90, 0xeb, 0xfd]).unwrap();
                reference.write_bytes(0x6000, &[0x90, 0xeb, 0xfd]).unwrap();
                for index in 0..8 {
                    let at = 0x6000 + index * 4;
                    vm.write_bytes(at, &[0x90, 0xeb, 0xfd]).unwrap();
                    reference.write_bytes(at, &[0x90, 0xeb, 0xfd]).unwrap();
                    cpu.cpu.rip = at;
                    other.cpu.rip = at;
                    rewrite_step(&vm, &mut cpu, &reference, &mut other, 2);
                }
            }
            _ => unreachable!(),
        }
        let tagged = vm.memory().is_code_page(1);
        vm.write_bytes(0x1001, &2u32.to_le_bytes()).unwrap();
        reference.write_bytes(0x1001, &2u32.to_le_bytes()).unwrap();
        cpu.cpu.rip = 0x1000;
        other.cpu.rip = 0x1000;
        // SDM Vol 2B §4.3 MOV: the immediate is the new accumulator value.
        rewrite_step(&vm, &mut cpu, &reference, &mut other, 2);
        assert_eq!(cpu.cpu.gpr[0], 2, "{release} paged={paged}");
        assert!(
            tagged,
            "compiled source lost its sticky tag: {release} paged={paged}"
        );
    }
}

#[test]
fn reactivated_code_stays_tagged_after_its_vcpu_drops() {
    code_tag_survives("drop");
}
#[test]
fn reactivated_code_stays_tagged_after_an_unrelated_unmap() {
    code_tag_survives("unmap");
}
#[test]
fn reactivated_code_stays_tagged_after_proof_eviction() {
    code_tag_survives("evict");
}

#[test]
fn live_field_patches_cannot_bypass_a_suspects_baked_bytes() {
    for paged in [false, true] {
        for second in [false, true] {
            for displacement in [false, true] {
                for patches in 2..=4 {
                    let field = if displacement { 0x6000u32 } else { 1 };
                    let changed = if displacement { 0x6100u32 } else { 2 };
                    let mut code = vec![if displacement { 0xa1 } else { 0xb8 }];
                    code.extend_from_slice(&field.to_le_bytes());
                    code.extend_from_slice(&[0xeb, 0xf9]);
                    let make = |mode| {
                        let (vm, cpu) = machine(
                            JitBackend::new(),
                            CpuModel::I80486Dx,
                            &code,
                            Subject::Mode(mode),
                            Setup {
                                paged,
                                ..Setup::default()
                            },
                            11,
                        );
                        vm.write_bytes(0x6000, &1u32.to_le_bytes()).unwrap();
                        vm.write_bytes(0x6100, &2u32.to_le_bytes()).unwrap();
                        (vm, cpu)
                    };
                    let (vm, mut cpu) = make(MachineJitMode::Forced);
                    let (reference, mut other) = make(MachineJitMode::Off);
                    rewrite_step(&vm, &mut cpu, &reference, &mut other, 2);
                    let patch = |vm: &Vm, cpu: &mut Vcpu, value: u32| {
                        let saved = cpu.cpu.clone();
                        let mut a = CodeAssembler::new(32).unwrap();
                        a.mov(dword_ptr(0x1001), value).unwrap();
                        vm.write_bytes(0x7000, &a.assemble(0x7000).unwrap())
                            .unwrap();
                        if second {
                            let mut writer = vm.new_vcpu();
                            writer.cpu = saved;
                            writer.cpu.rip = 0x7000;
                            assert_eq!(
                                writer
                                    .run_steps(vm, 1, StepOptions::default())
                                    .unwrap()
                                    .steps(),
                                1
                            );
                        } else {
                            cpu.cpu.rip = 0x7000;
                            assert_eq!(
                                cpu.run_steps(vm, 1, StepOptions::default())
                                    .unwrap()
                                    .steps(),
                                1
                            );
                            cpu.cpu = saved;
                        }
                    };
                    for value in [changed, field] {
                        patch(&vm, &mut cpu, value);
                        patch(&reference, &mut other, value);
                        cpu.cpu.rip = 0x1000;
                        other.cpu.rip = 0x1000;
                        // SDM Vol 3B §20.3.1.1: this successful MOV leaves RF
                        // clear. The existing RF refusal makes the lift interpret.
                        cpu.cpu.rflags_system |= 1 << 16;
                        other.cpu.rflags_system |= 1 << 16;
                        rewrite_step(&vm, &mut cpu, &reference, &mut other, 1);
                        assert_eq!(cpu.cpu.rflags_system & (1 << 16), 0);
                    }
                    for _ in 0..patches {
                        patch(&vm, &mut cpu, changed);
                        patch(&reference, &mut other, changed);
                    }
                    cpu.cpu.rip = 0x1000;
                    other.cpu.rip = 0x1000;
                    rewrite_step(&vm, &mut cpu, &reference, &mut other, 2);
                    assert_eq!(cpu.cpu.gpr[0], 2, "paged={paged} second={second} displacement={displacement} patches={patches}");
                }
            }
        }
    }
}

#[test]
fn absorbed_live_fields_do_not_relift_a_suspects_private_proof() {
    use x86jit_core::{ReliftCause, StoreClass};
    for paged in [false, true] {
        let make = |mode| {
            machine(
                JitBackend::new(),
                CpuModel::I80486Dx,
                &[0xb8, 1, 0, 0, 0, 0xeb, 0xf9],
                Subject::Mode(mode),
                Setup {
                    paged,
                    ..Setup::default()
                },
                11,
            )
        };
        let (vm, mut cpu) = make(MachineJitMode::Forced);
        let (reference, mut other) = make(MachineJitMode::Off);
        let mut a = CodeAssembler::new(32).unwrap();
        a.mov(dword_ptr(0x1001), ecx).unwrap();
        let writer = a.assemble(0x7000).unwrap();
        for memory in [&vm, &reference] {
            memory.write_bytes(0x7000, &writer).unwrap();
        }
        rewrite_step(&vm, &mut cpu, &reference, &mut other, 2);
        let patch = |memory: &Vm, target: &mut Vcpu, value: u64| {
            let saved = target.cpu.clone();
            target.cpu.rip = 0x7000;
            target.cpu.gpr[1] = value;
            target.run_steps(memory, 1, StepOptions::default()).unwrap();
            target.cpu = saved;
            target.cpu.rip = 0x1000;
            // SDM Vol 3B §20.3.1.1: successful execution clears RF.
            // Keep the unit suspect while the private proof reads the field.
            target.cpu.rflags_system |= 1 << 16;
            target.run_steps(memory, 1, StepOptions::default()).unwrap();
        };
        for value in [2, 1] {
            patch(&vm, &mut cpu, value);
            patch(&reference, &mut other, value);
        }
        vm.relift_diagnostics(true);
        reference.relift_diagnostics(true);
        for value in (0..256).map(|i| 1 + i % 2) {
            patch(&vm, &mut cpu, value);
            patch(&reference, &mut other, value);
            assert_eq!(format!("{:?}", cpu.cpu), format!("{:?}", other.cpu));
        }
        let cause = ReliftCause::Store(StoreClass::LiveField);
        let actual = vm.relift_diagnostics(false).lifts(None, cause);
        let expected = reference.relift_diagnostics(false).lifts(None, cause);
        assert_eq!(actual, expected, "paged={paged}: Store(LiveField) relifts");
        assert_eq!(
            actual, 0,
            "absorbed field stores preserve the private proof"
        );
        cpu.cpu.rip = 0x1000;
        other.cpu.rip = 0x1000;
        rewrite_step(&vm, &mut cpu, &reference, &mut other, 2);
        assert_eq!(format!("{:?}", cpu.cpu), format!("{:?}", other.cpu));
        println!("live-field paged={paged}: Store(LiveField) {actual}, interpreter {expected}");
    }
}

#[test]
fn first_time_paged_lifts_skip_images_until_a_compiled_rewrite() {
    let make = |mode| {
        first_generation_machine(
            JitBackend::new(),
            CpuModel::I80486Dx,
            &[0x40, 0xeb, 0xfd],
            Subject::Mode(mode),
            Setup {
                paged: true,
                ..Setup::default()
            },
            11,
        )
    };
    let (vm, mut cpu) = make(MachineJitMode::Forced);
    let (reference, mut other) = make(MachineJitMode::Off);
    let mut code = vec![0x90; 5000 * 4];
    for block in code.chunks_mut(4) {
        block[..3].copy_from_slice(&[0x40, 0xeb, 0xfd]);
    }
    for memory in [&vm, &reference] {
        memory.write_bytes(0x10000, &code).unwrap();
    }
    cpu.enable_churn_census_for_test();
    for index in 0..5000u64 {
        for target in [&mut cpu, &mut other] {
            target.cpu.rip = 0x10000 + index * 4;
            // SDM Vol 3B §20.3.1.1: RF clears after the first instruction.
            target.cpu.rflags_system |= 1 << 16;
        }
        rewrite_step(&vm, &mut cpu, &reference, &mut other, 1);
    }
    let cold = cpu.churn_census_for_test().unwrap();
    assert_eq!(
        cold.diagnostics
            .get("capture/recorded")
            .copied()
            .unwrap_or(0),
        0
    );
    assert_eq!(cold.units[0], 0);
    for target in [&mut cpu, &mut other] {
        target.cpu.rip = 0x1000;
    }
    rewrite_step(&vm, &mut cpu, &reference, &mut other, 2);
    assert_eq!(cpu.churn_census_for_test().unwrap().units[0], 1);
    for _ in 0..2 {
        for memory in [&vm, &reference] {
            memory.write_bytes(0x1000, &[0x40]).unwrap();
        }
        rewrite_step(&vm, &mut cpu, &reference, &mut other, 2);
    }
    let hot = cpu.churn_census_for_test().unwrap();
    assert_eq!(hot.units[0], 2, "only the first rewrite recompiles");
    assert_eq!(hot.units[5], 1);
    assert_eq!(hot.suspected, 1);
    assert_eq!(hot.revalidated, 1);
    assert_eq!(format!("{:?}", cpu.cpu), format!("{:?}", other.cpu));
    assert_eq!(hot.diagnostics.get("image/request/attached"), Some(&1));
    println!(
        "one-shot paged: 5000 lifts, 0 captured; hot requests {}, suspects {}, revalidated {}",
        hot.units[0], hot.suspected, hot.revalidated
    );
    cpu.disable_churn_census_for_test();
    unsafe {
        // SAFETY: the witness controls publications and invalidation before executing cached code.
        vm.test_support_cache()
    }
    .invalidate_overlapping(0, u64::MAX, || {});
    assert_eq!(vm.memory_stats().cache.compiled_entries, 0);
    assert_eq!(vm.memory_stats().backend.code_bytes_live, 0);
}

#[test]
fn continually_different_rewrites_compile_only_two_units() {
    for rewrites in [4, 20, 100, 1000] {
        let (vm, mut cpu) = machine(
            JitBackend::new(),
            CpuModel::I80486Dx,
            &[0x40, 0xeb, 0xfd],
            Subject::Mode(MachineJitMode::Forced),
            Setup::default(),
            11,
        );
        let (reference, mut other) = machine(
            JitBackend::new(),
            CpuModel::I80486Dx,
            &[0x40, 0xeb, 0xfd],
            Subject::Mode(MachineJitMode::Off),
            Setup::default(),
            11,
        );
        for round in 0..rewrites {
            let opcode = 0x40 + (round % 8) as u8;
            vm.write_bytes(0x1000, &[opcode]).unwrap();
            reference.write_bytes(0x1000, &[opcode]).unwrap();
            rewrite_step(&vm, &mut cpu, &reference, &mut other, 2);
        }
        assert_eq!(
            cpu.machine_jit_counters_for_test().compiled,
            2,
            "rewrites={rewrites}"
        );
    }
}

#[test]
fn opcode_rewrites_measure_the_demoted_turn_cost() {
    let _ = outcome(Rewrite::Opcode, Bits(32));
}

#[test]
fn a_demoted_proof_probes_for_a_unit_only_once() {
    let code = [0x40, 0xeb, 0xfd];
    let (vm, mut cpu) = machine(
        JitBackend::new(),
        CpuModel::I80486Dx,
        &code,
        Subject::Mode(MachineJitMode::Forced),
        Setup::default(),
        11,
    );
    cpu.enable_churn_census_for_test();
    for value in [0x40, 0x48, 0x40, 0x48, 0x40, 0x48] {
        vm.write_bytes(0x1000, &[value]).unwrap();
        cpu.cpu.rip = 0x1000;
        cpu.run_steps(&vm, 2, StepOptions::default()).unwrap();
    }
    let before = unsafe {
        // SAFETY: the witness controls publications and invalidation before executing cached code.
        vm.test_support_cache()
    }
    .machine_revalidation_lookups_for_test();
    assert!(before > 0, "the census must observe the initial probes");
    for _ in 0..1000 {
        cpu.cpu.rip = 0x1000;
        cpu.run_steps(&vm, 2, StepOptions::default()).unwrap();
    }
    assert_eq!(
        unsafe {
            // SAFETY: the witness controls publications and invalidation before executing cached code.
            vm.test_support_cache()
        }
        .machine_revalidation_lookups_for_test(),
        before
    );
}

#[test]
fn a_partial_turn_can_publish_a_second_entry_key() {
    let (vm, mut cpu) = machine(
        JitBackend::new(),
        CpuModel::I80486Dx,
        &[0xb8, 1, 0, 0, 0, 0xeb, 0xf9],
        Subject::Mode(MachineJitMode::Forced),
        Setup::default(),
        11,
    );
    // 80386 PRM §17.2 MOV pp. 17-109–110 and JMP p. 17-83.
    // A one-instruction slice stops after MOV. A concurrent code notice can
    // produce this same boundary, independently of the caller's full budget.
    cpu.run_steps(&vm, 1, StepOptions::default()).unwrap();
    assert_eq!(cpu.cpu.rip, 0x1005);
    cpu.run_steps(&vm, 2, StepOptions::default()).unwrap();
    assert_eq!(cpu.cpu.rip, 0x1005);
    cpu.cpu.rip = 0x1000;
    cpu.run_steps(&vm, 2, StepOptions::default()).unwrap();
    assert_eq!(
        unsafe {
            // SAFETY: the witness controls publications and invalidation before executing cached code.
            vm.test_support_cache()
        }
        .assert_machine_publications_for_test(),
        (2, 0)
    );
    assert_eq!(vm.memory_stats().cache.compiled_entries, 2);
    unsafe {
        // SAFETY: the witness controls publications and invalidation before executing cached code.
        vm.test_support_cache()
    }
    .invalidate_overlapping(0, u64::MAX, || {});
    assert_eq!(vm.memory_stats().cache.compiled_entries, 0);
    assert_eq!(vm.memory_stats().backend.code_bytes_live, 0);
}

#[test]
fn two_vcpus_revalidate_and_retire_with_four_compile_workers() {
    use std::sync::{mpsc, Arc};
    let code = [0xb8, 1, 0, 0, 0, 0xeb, 0xf9];
    let jit = JitBackend::new().with_compile_workers(4);
    let handle = jit.tier_up_handle();
    let (vm, mut warm) = machine(
        jit,
        CpuModel::I80486Dx,
        &code,
        Subject::Background(1),
        Setup::default(),
        11,
    );
    for _ in 0..10_000 {
        handle.wait_idle();
        warm.run_steps(&vm, 2, StepOptions::default()).unwrap();
        if warm.machine_jit_counters_for_test().entries > 0 {
            break;
        }
        std::thread::yield_now();
    }
    assert!(warm.machine_jit_counters_for_test().entries > 0);
    let compatibility_identity = warm
        .cpu_model()
        .is_none()
        .then(|| warm.legacy_cpu_model().unwrap().model_semantics_id);
    let state = warm.cpu.clone();
    let drain_state = state.clone();
    drop(warm);
    let vm = Arc::new(vm);
    let phases = Arc::new(std::sync::Barrier::new(2));
    let (send, receive) = mpsc::channel();
    let mut joins = Vec::new();
    for thread in 0..2 {
        let vm = vm.clone();
        let send = send.clone();
        let state = state.clone();
        let phases = phases.clone();
        joins.push(std::thread::spawn(move || {
            let mut cpu = vm.new_vcpu();
            cpu.cpu = state.clone();
            let make_reference = || {
                machine(
                    JitBackend::new(),
                    CpuModel::I80486Dx,
                    &code,
                    Subject::Mode(MachineJitMode::Off),
                    Setup::default(),
                    11,
                )
            };
            let (reference, mut other) = match compatibility_identity {
                Some(identity) => {
                    super::machine_j1_lockstep::with_model_identity(identity, make_reference)
                }
                None => make_reference(),
            };
            other.cpu = state;
            cpu.enable_churn_census_for_test();
            for round in 0..512 {
                // Both vCPUs can race suspension, relifting and publication.
                // A request owns its key until its completion is consumed.
                let version = round / 16;
                let opcode = if version % 2 == 0 { 0xb8 } else { 0xb9 };
                let immediate = (version as u32 + 1).to_le_bytes();
                // SDM Vol 2B §4.3 MOV: B8+rd selects the destination register.
                // Writers own disjoint fields; neither writes during execution.
                if thread == 0 {
                    vm.write_bytes(0x1001, &immediate).unwrap();
                } else {
                    vm.write_bytes(0x1000, &[opcode]).unwrap();
                }
                reference.write_bytes(0x1000, &[opcode]).unwrap();
                reference.write_bytes(0x1001, &immediate).unwrap();
                phases.wait();
                if round % 7 == 6 {
                    unsafe {
                        // SAFETY: the witness controls publications and invalidation before executing cached code.
                        vm.test_support_cache()
                    }
                    .invalidate_overlapping(0x1000, 0x1007, || {});
                }
                rewrite_step(&vm, &mut cpu, &reference, &mut other, 2);
                // Concurrent invalidation may stop after MOV, creating a
                // second complete key at the branch. Count states per key.
                unsafe {
                    // SAFETY: the witness controls publications and invalidation before executing cached code.
                    vm.test_support_cache()
                }
                .assert_machine_publications_for_test();
                if round % 16 == 0 {
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
                phases.wait();
            }
            let revalidated = cpu.churn_census_for_test().unwrap().revalidated;
            cpu.disable_churn_census_for_test();
            send.send(revalidated).unwrap();
        }));
    }
    drop(send);
    let mut revalidated = 0;
    for _ in 0..2 {
        revalidated += receive
            .recv_timeout(std::time::Duration::from_secs(30))
            .unwrap();
    }
    assert!(
        revalidated > 0,
        "the concurrent runs must recover retained code"
    );
    for join in joins {
        join.join().unwrap();
    }
    handle.wait_idle();
    let mut drain = vm.new_vcpu();
    // Completions own allocations until a dispatcher consumes them.
    drain.cpu = drain_state;
    drain.cpu.rflags_system |= 1 << 16;
    drain.run_steps(&vm, 1, StepOptions::default()).unwrap();
    unsafe {
        // SAFETY: the witness controls publications and invalidation before executing cached code.
        vm.test_support_cache()
    }
    .invalidate_overlapping(0, u64::MAX, || {});
    assert_eq!(vm.memory_stats().cache.compiled_entries, 0);
    assert_eq!(vm.memory_stats().backend.code_bytes_live, 0);
}

#[test]
fn lift_images_leave_with_proof_turnover_and_flush() {
    for identity in [None, Some(0x113)] {
        let run = || {
            for paged in [false, true] {
                let (vm, mut cpu) = machine(
                    JitBackend::new(),
                    CpuModel::I80486Dx,
                    &[0x40, 0xeb, 0xfd],
                    Subject::Background(50),
                    Setup {
                        paged,
                        ..Setup::default()
                    },
                    50,
                );
                // No block reaches T1: the only image owners are the proofs
                // and the successor links that retain those same IR blocks.
                if paged {
                    cpu.set_paged_proof_bound_for_test(4);
                }
                cpu.enable_churn_census_for_test();
                for block in 0..32u64 {
                    let at = 0x6000 + block * 16;
                    vm.write_bytes(at, &[0x40, 0xeb, 0xfd]).unwrap();
                }
                for block in 0..32u64 {
                    cpu.cpu.rip = 0x6000 + block * 16;
                    cpu.run_steps(&vm, 2, StepOptions::default()).unwrap();
                }
                let live = unsafe {
                    // SAFETY: the witness controls publications and invalidation before executing cached code.
                    vm.test_support_cache()
                }
                .live_machine_images_for_test();
                assert!(live > 0);
                if paged {
                    assert!(
                        live <= 4,
                        "evicted proof images must leave with their IR: {live}"
                    );
                }
                assert_eq!(cpu.churn_census_for_test().unwrap().units[0], 0);
                unsafe {
                    // SAFETY: the witness controls publications and invalidation before executing cached code.
                    vm.test_support_cache()
                }
                .invalidate_overlapping(0, u64::MAX, || {});
                assert_eq!(
                    unsafe {
                        // SAFETY: the witness controls publications and invalidation before executing cached code.
                        vm.test_support_cache()
                    }
                    .live_machine_images_for_test(),
                    live,
                    "a flush leaves private IR alive until its map reconciles"
                );
                // Flush also clears rewrite history. Isolate a fresh owned
                // image after the previous private proof images have left.
                unsafe {
                    // SAFETY: the witness controls publications and invalidation before executing cached code.
                    vm.test_support_cache()
                }
                .remember_machine_rewrite_for_test(0x1000);
                cpu.cpu.rip = 0x1000;
                cpu.run_steps(&vm, 2, StepOptions::default()).unwrap();
                assert_eq!(
                    unsafe {
                        // SAFETY: the witness controls publications and invalidation before executing cached code.
                        vm.test_support_cache()
                    }
                    .live_machine_images_for_test(),
                    1
                );
                cpu.disable_churn_census_for_test();
                drop(cpu);
                assert_eq!(
                    unsafe {
                        // SAFETY: the witness controls publications and invalidation before executing cached code.
                        vm.test_support_cache()
                    }
                    .live_machine_images_for_test(),
                    0
                );
            }
            let (vm, mut cpu) = external_pair(
                Subject::Mode(MachineJitMode::Forced),
                CpuModel::I80486Dx,
                Setup::default(),
                true,
            );
            cpu.enable_churn_census_for_test();
            cpu.run_steps(&vm, 3, StepOptions::default()).unwrap();
            assert_eq!(
                unsafe {
                    // SAFETY: the witness controls publications and invalidation before executing cached code.
                    vm.test_support_cache()
                }
                .live_machine_images_for_test(),
                1
            );
            unsafe {
                // SAFETY: the witness controls publications and invalidation before executing cached code.
                vm.test_support_cache()
            }
            .invalidate_overlapping(0, u64::MAX, || {});
            assert_eq!(
                unsafe {
                    // SAFETY: the witness controls publications and invalidation before executing cached code.
                    vm.test_support_cache()
                }
                .live_machine_images_for_test(),
                1,
                "the Direct memo owns both the IR and its image after a flush"
            );
            cpu.reset_execution_state(x86jit_core::ResetOptions::default());
            assert_eq!(
                unsafe {
                    // SAFETY: the witness controls publications and invalidation before executing cached code.
                    vm.test_support_cache()
                }
                .live_machine_images_for_test(),
                0
            );
            cpu.disable_churn_census_for_test();
        };
        if let Some(identity) = identity {
            super::machine_j1_lockstep::with_model_identity(identity, run);
        } else {
            run();
        }
    }
}

#[test]
fn a_precompilation_lift_is_replaced_by_an_exact_compiling_lift() {
    for (setup, real) in [
        (Setup::default(), true),
        (Setup::default(), false),
        (
            Setup {
                paged: true,
                ..Setup::default()
            },
            false,
        ),
    ] {
        let (mut vm, mut cpu) = external_pair(
            Subject::Mode(MachineJitMode::Off),
            CpuModel::I80486Dx,
            setup,
            real,
        );
        cpu.run_steps(&vm, 3, StepOptions::default()).unwrap();
        assert_eq!(
            unsafe {
                // SAFETY: the witness controls publications and invalidation before executing cached code.
                vm.test_support_cache()
            }
            .live_machine_images_for_test(),
            0
        );
        vm.set_machine_jit_for_test(MachineJitMode::Forced);
        cpu.enable_churn_census_for_test();
        cpu.run_steps(&vm, 3, StepOptions::default()).unwrap();
        assert_eq!(cpu.machine_jit_counters_for_test().compiled, 1);
        let census = cpu.churn_census_for_test().unwrap();
        assert_eq!(census.units[0], 1);
        assert_eq!(census.diagnostics.get("image/request/attached"), Some(&1));
        assert_eq!(census.diagnostics.get("image/request/no-record"), None);
    }
}

#[test]
fn unpublished_lifts_never_request_machine_units() {
    for (setup, real) in [
        (Setup::default(), true),
        (Setup::default(), false),
        (PAGED_USER, false),
    ] {
        let make = |mode| {
            x86jit_core::with_barrier_success(|| {
                external_pair(Subject::Mode(mode), CpuModel::I80486Dx, setup, real)
            })
        };
        let (vm, mut cpu) = make(MachineJitMode::Forced);
        let (reference, mut other) = make(MachineJitMode::Off);
        cpu.enable_churn_census_for_test();
        x86jit_core::with_barrier_flush_failure(|| {
            rewrite_step(&vm, &mut cpu, &reference, &mut other, 3);
        });
        let census = cpu.churn_census_for_test().unwrap();
        assert_eq!(census.units[0], 0);
        assert_eq!(cpu.machine_jit_counters_for_test().entries, 0);
        assert_eq!(
            unsafe {
                // SAFETY: the witness controls publications and invalidation before executing cached code.
                vm.test_support_cache()
            }
            .live_machine_images_for_test(),
            0
        );
        assert!(vm.memory_stats().source_barrier_failures > 0);
    }
}

/// Long bursts with a writer in another code segment. Data stores on the
/// burst's page are interleaved with it, before the next request can reach
/// T1 = 50.
mod burst_shape {
    use super::*;
    use std::sync::{mpsc, Mutex};
    use std::time::{Duration, Instant};
    use x86jit_core::{
        CpuGeneration, ExceptionDelivery, LegacyCpuModel, Prot, RegionKind, VmConfig,
    };

    const CS_BASE: u32 = 0x8014_15c0;
    const ENTRY: u32 = 0x934;
    const PHYSICAL: u64 = 0x10ef4;
    const WRITER: u64 = 0x20000;
    const LOOPS: u32 = 5136;
    const LOOP_STEPS: u64 = 99;
    const FRAMES: usize = 4;
    const WORKING_SET: usize = 5000;
    const WORKING_BASE: u64 = 0x24000;
    const ROUTINE_CS: u16 = 0x2b;
    const WRITER_CS: u16 = 0x1b;
    const ALIAS: u16 = 0x23;

    fn bytes() -> Vec<u8> {
        let mut a = CodeAssembler::new(32).unwrap();
        a.add(eax, 0x1122_3344).unwrap();
        a.xor(edx, 0x5566_7788).unwrap();
        a.rol(ebx, 3u32).unwrap();
        a.mov(esi, 0x1234_5678u32).unwrap();
        a.lea(edi, dword_ptr(edi + 4)).unwrap();
        let mut template = a.assemble(u64::from(ENTRY)).unwrap();
        assert_eq!(template.len(), 22);
        template.resize(33, 0x90);
        template.extend_from_slice(&[0xeb, 0]);
        let mut code = template.repeat(4);
        code.extend_from_slice(&[0x90; 20]);
        code.extend_from_slice(&[0xeb, 0]);
        code.extend_from_slice(&[0x90; 8]);
        code.push(0x4d);
        code.extend_from_slice(&[0x0f, 0x85]);
        code.extend_from_slice(&(-177i32).to_le_bytes());
        // SDM Vol 2A §3.3 JMP: EA ptr16:32 selects the 16-bit writer CS.
        code.push(0xea);
        code.extend_from_slice(&0u32.to_le_bytes());
        code.extend_from_slice(&WRITER_CS.to_le_bytes());
        assert_eq!(code.len(), 0xb8);
        let instructions: Vec<_> =
            iced_x86::Decoder::with_ip(32, &code, u64::from(ENTRY), iced_x86::DecoderOptions::NONE)
                .into_iter()
                .collect();
        assert_eq!(instructions.len(), 4 * 17 + 21 + 10 + 1);
        assert_eq!((CS_BASE + ENTRY) & 0xfff, 0xef4);
        code
    }

    fn writer(original: &[u8]) -> Vec<u8> {
        let mut a = CodeAssembler::new(16).unwrap();
        let mut table = a.create_label();
        a.mov(cx, 256u32).unwrap();
        a.mov(bx, 0x100u32).unwrap();
        a.set_label(&mut table).unwrap();
        a.mov(word_ptr(bx).fs(), ax).unwrap();
        a.add(bx, 2).unwrap();
        a.loop_(table).unwrap();
        a.mov(dword_ptr(ENTRY - 4).fs(), 0u32).unwrap();
        a.mov(di, ENTRY).unwrap();
        // SDM Vol 2B §4.3 MOVS and REP: DS:SI to ES:DI with a CX repeat count.
        for _ in 0..4 {
            a.mov(si, 0x6000u32).unwrap();
            a.mov(cx, 35u32).unwrap();
            a.rep().movsb().unwrap();
        }
        for chunk in 0..4 {
            a.mov(byte_ptr(ENTRY + chunk * 35).fs(), 0u32).unwrap();
        }
        for _ in 0..11 {
            a.nop().unwrap();
        }
        for (index, offset) in [0u32, 30, 60, 90, 120, 140, 152, 164]
            .into_iter()
            .enumerate()
        {
            if index < 4 {
                let value = u16::from_le_bytes(
                    original[offset as usize..offset as usize + 2]
                        .try_into()
                        .unwrap(),
                );
                a.mov(word_ptr(ENTRY + offset).fs(), u32::from(value))
                    .unwrap();
            } else {
                let value = u32::from_le_bytes(
                    original[offset as usize..offset as usize + 4]
                        .try_into()
                        .unwrap(),
                );
                a.mov(dword_ptr(ENTRY + offset).fs(), value).unwrap();
            }
        }
        for chunk in 0..4 {
            a.mov(
                byte_ptr(ENTRY + chunk * 35).fs(),
                u32::from(original[chunk as usize * 35]),
            )
            .unwrap();
        }
        a.mov(ebp, LOOPS).unwrap();
        let mut code = a.assemble(0).unwrap();
        // SDM Vol 2A §3.3 JMP: ptr16:16 in D=0 selects the D=1 routine CS.
        code.push(0xea);
        code.extend_from_slice(&(ENTRY as u16).to_le_bytes());
        code.extend_from_slice(&ROUTINE_CS.to_le_bytes());
        code
    }

    #[allow(deprecated)]
    fn setup(backend: JitBackend, compiled: bool, compatibility_id: bool) -> (Vm, Vcpu) {
        let mut vm = Vm::with_backend(VmConfig::flat(0x40000), Box::new(backend));
        vm.map(0, 0x40000, Prot::RWX, RegionKind::Ram).unwrap();
        if compatibility_id {
            vm.set_legacy_cpu_model(LegacyCpuModel {
                generation: CpuGeneration::I386,
                model_semantics_id: 0x113,
            });
        } else {
            vm.set_cpu_model(CpuModel::I80486Dx);
        }
        vm.set_exception_delivery(ExceptionDelivery::Outward);
        vm.set_machine_jit_for_test(MachineJitMode::Off);
        if compiled {
            vm.set_tier_up_after(Some(50));
            vm.set_tier_up_background(true);
        }
        // 80386 PRM §5.2: user-writable two-level mappings. The high linear
        // code/data alias maps the same physical page as the low mapping.
        vm.write_bytes(0x3000, &0x4007u32.to_le_bytes()).unwrap();
        for page in 0..64u32 {
            vm.write_bytes(
                0x4000 + u64::from(page) * 4,
                &((page << 12) | 7).to_le_bytes(),
            )
            .unwrap();
        }
        let linear = CS_BASE + ENTRY;
        vm.write_bytes(
            0x3000 + u64::from(linear >> 22) * 4,
            &0x5007u32.to_le_bytes(),
        )
        .unwrap();
        vm.write_bytes(
            0x5000 + u64::from((linear >> 12) & 1023) * 4,
            &0x10007u32.to_le_bytes(),
        )
        .unwrap();
        // SDM Vol 3A §3.4.5: byte-granular DPL-3 code/data descriptors;
        // the non-aligned code and writable alias share their base.
        fixture::descriptor(&vm, 0x2010, 0, u32::MAX, 0xc0f3);
        fixture::descriptor(&vm, 0x2018, WRITER as u32, 0xffff, 0x00fb);
        fixture::descriptor(&vm, 0x2020, CS_BASE, 0xffff, 0x40f3);
        fixture::descriptor(&vm, 0x2028, CS_BASE, 0xffff, 0x40fb);
        let code = bytes();
        vm.write_bytes(PHYSICAL, &code).unwrap();
        vm.write_bytes(0x6000, &code[..35]).unwrap();
        vm.write_bytes(WRITER, &writer(&code)).unwrap();
        vm.write_bytes(WORKING_BASE, &[0x40, 0xeb, 0xfd, 0x90].repeat(WORKING_SET))
            .unwrap();
        let mut a = CodeAssembler::new(32).unwrap();
        a.mov(word_ptr(0x300).fs(), ax).unwrap();
        for _ in 0..30 {
            a.nop().unwrap();
        }
        let mut data_code = a.assemble(0x400).unwrap();
        data_code.extend_from_slice(&[0xeb, (-(data_code.len() as i32) - 2) as u8]);
        vm.write_bytes(0x109c0, &data_code).unwrap();
        let mut cpu = vm.new_vcpu();
        cpu.cpu.legacy.cr0 = 0x8000_0001;
        cpu.cpu.legacy.cr3 = 0x3000;
        cpu.cpu.legacy.cpl = 3;
        cpu.cpu.legacy.gdtr.base = 0x2000;
        cpu.cpu.legacy.gdtr.limit = 0x7f;
        for cache in &mut cpu.cpu.legacy.segments {
            cache.base = 0;
            cache.limit = u32::MAX;
            cache.attributes = 0x40f3;
        }
        let code_cache = &mut cpu.cpu.legacy.segments[SegmentId::Cs as usize];
        code_cache.base = CS_BASE;
        code_cache.limit = 0xffff;
        code_cache.attributes = 0x40fb;
        for segment in [SegmentId::Es, SegmentId::Fs] {
            let cache = &mut cpu.cpu.legacy.segments[segment as usize];
            cache.base = CS_BASE;
            cache.limit = 0xffff;
        }
        cpu.cpu.cs = ROUTINE_CS;
        cpu.cpu.ds = 0x13;
        cpu.cpu.ss = 0x13;
        cpu.cpu.gs = 0x13;
        cpu.cpu.fs = ALIAS;
        cpu.cpu.es = ALIAS;
        cpu.cpu.gpr[4] = 0x8000;
        cpu.cpu.gpr[5] = u64::from(LOOPS);
        cpu.cpu.rip = u64::from(ENTRY);
        cpu.set_a20_enabled(true);
        let context = derive_legacy_context(cpu.legacy_cpu_model().unwrap(), &cpu.cpu).unwrap();
        assert_eq!(context.segment_class, SegmentClass::Segmented);
        assert_eq!(context.default_operand_bits, 32);
        assert_eq!(context.cpl, 3);
        (vm, cpu)
    }

    fn diagnostic(census: &ChurnCensus, name: &str) -> u64 {
        census.diagnostics.get(name).copied().unwrap_or(0)
    }

    fn measure(controlled: bool, compatibility_id: bool) {
        let jit = JitBackend::new().with_compile_workers(1);
        let (arrive, arrived) = mpsc::channel();
        let (permit, permitted) = mpsc::channel();
        let permitted = Mutex::new(permitted);
        // The observer runs before the completion is returned to the VM.
        // A single worker supplies the production delay, or a bounded gate.
        let observed = std::sync::atomic::AtomicUsize::new(0);
        jit.set_compiled_code_observer(move |unit| {
            if (u64::from(ENTRY)..u64::from(ENTRY + 0xb8)).contains(&unit.guest_rip) {
                if controlled && observed.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 6 {
                    arrive.send(()).unwrap();
                    permitted
                        .lock()
                        .unwrap()
                        .recv_timeout(Duration::from_secs(30))
                        .unwrap();
                } else {
                    std::thread::sleep(Duration::from_micros(72));
                }
            }
        });
        let (vm, mut cpu) = setup(jit, true, compatibility_id);
        let (reference, mut other) = setup(JitBackend::new(), false, compatibility_id);
        let mut working = vm.new_vcpu();
        working.cpu = cpu.cpu.clone();
        let mut working_reference = reference.new_vcpu();
        working_reference.cpu = other.cpu.clone();
        for worker in [&mut working, &mut working_reference] {
            worker.cpu.legacy.segments[SegmentId::Cs as usize].base = 0;
            worker.cpu.legacy.segments[SegmentId::Cs as usize].limit = u32::MAX;
        }
        rewrite_step(&vm, &mut cpu, &reference, &mut other, 1);
        cpu.cpu.rip = u64::from(ENTRY);
        other.cpu.rip = u64::from(ENTRY);
        cpu.enable_churn_census_for_test();
        working.enable_churn_census_for_test();
        let host = host_instructions();
        let start = Instant::now();
        let mut permits = 0;
        for frame in 0..FRAMES {
            for interval in 0..650 {
                rewrite_step(&vm, &mut cpu, &reference, &mut other, 7 * LOOP_STEPS);
                assert_eq!(cpu.cpu.rip, u64::from(ENTRY));
                if interval == 0 {
                    cpu.churn_census_for_test();
                    // Keep more than the former image-store cap alive while
                    // all six routine entries are still counting toward T1.
                    for block in 0..WORKING_SET {
                        for worker in [&mut working, &mut working_reference] {
                            worker.cpu.rip = WORKING_BASE + block as u64 * 4;
                            // RF makes this turn interpreted, without changing
                            // whether its ordinary block can later be compiled.
                            worker.cpu.rflags_system |= 1 << 16;
                        }
                        rewrite_step(&vm, &mut working, &reference, &mut working_reference, 1);
                    }
                    working.churn_census_for_test();
                }
                cpu.cpu.rip = 0x400;
                other.cpu.rip = 0x400;
                rewrite_step(&vm, &mut cpu, &reference, &mut other, 32);
                assert_eq!(cpu.cpu.rip, 0x400);
                cpu.cpu.rip = u64::from(ENTRY);
                other.cpu.rip = u64::from(ENTRY);
                if controlled && frame == 0 && interval % 100 == 99 {
                    arrived.recv_timeout(Duration::from_secs(30)).unwrap();
                    if permits == 0 {
                        assert_eq!(
                            cpu.machine_jit_counters_for_test().compiled,
                            0,
                            "the single worker must not publish past its gate"
                        );
                    }
                    permit.send(()).unwrap();
                    permits += 1;
                }
            }
            rewrite_step(
                &vm,
                &mut cpu,
                &reference,
                &mut other,
                (u64::from(LOOPS) - 4550) * LOOP_STEPS + 1,
            );
            assert_eq!(cpu.cpu.cs, WRITER_CS);
            let mut returned = false;
            for _ in 0..4096 {
                rewrite_step(&vm, &mut cpu, &reference, &mut other, 1);
                if cpu.cpu.cs == ROUTINE_CS {
                    assert_eq!(cpu.cpu.rip, u64::from(ENTRY));
                    returned = true;
                    break;
                }
            }
            assert!(returned, "writer must return within its instruction bound");
            let mut actual = vec![0; 0x1000];
            let mut expected = actual.clone();
            vm.read_bytes(0x10000, &mut actual).unwrap();
            reference.read_bytes(0x10000, &mut expected).unwrap();
            assert_eq!(actual, expected);
            assert_eq!(&actual[0xef4..0xfac], bytes());
        }
        if controlled {
            assert_eq!(permits, 6);
        }
        let host = host_instructions() - host;
        let census = cpu.churn_census_for_test().unwrap();
        let working_census = working.churn_census_for_test().unwrap();
        cpu.disable_churn_census_for_test();
        let count = cpu.machine_jit_counters_for_test();
        let retired = cpu.retired_instructions();
        println!(
            "working set: {} captured, {} evicted",
            diagnostic(&working_census, "capture/recorded"),
            diagnostic(&working_census, "capture/evicted")
        );
        assert_eq!(
            diagnostic(&working_census, "capture/recorded"),
            0,
            "one-shot pages must not retain byte images"
        );
        println!("burst controlled={controlled} compatibility-id={compatibility_id}: {retired} retired, {:.2}% compiled, {:.1} host instructions/retired (both lockstep legs), {:.3}s", count.compiled_retired as f64 * 100.0 / retired as f64, host as f64 / retired as f64, start.elapsed().as_secs_f64());
        print!("{}", census.report(retired, count.compiled_retired));
        assert_eq!(diagnostic(&working_census, "capture/evicted"), 0);
        assert_eq!(census.lost, 0);
        // The stores into code: 140 template bytes and 16 patches a frame. The
        // 256-word table, the 650 data stores and the dword before the entry
        // queue no notice (`CodeCover`).
        assert_eq!(census.stores.iter().sum::<u64>(), FRAMES as u64 * 156);
        assert!(vm.memory().filtered_code_stores_for_test() >= FRAMES as u64 * 907);
        assert!(census.pages.get(&0x10).is_some_and(|p| p.published >= 6));
        assert_eq!(census.suspected, 18);
        assert_eq!(census.revalidated, 12);
        // A data store ends no compiled block, so no unit starts after one.
        assert_eq!(census.units[0], 13);
        assert_eq!(census.units[3], 13);
        assert_eq!(census.units[5], 6);
        assert_eq!(diagnostic(&census, "image/request/attached"), 6);
        assert_eq!(diagnostic(&census, "image/key/model"), 0);
        assert_eq!(diagnostic(&census, "suspect-rejected/no-image"), 6);
        assert!(!census.demoted_pages.contains(&0x10));
        assert!(!census.demotion_noticed_pages.contains_key(&0x10));
        assert!(census.demotion_noticed_pages.contains_key(&(WRITER >> 12)));
    }

    #[test]
    fn background_bursts_with_publication_latency() {
        for compatibility_id in [false, true] {
            measure(false, compatibility_id);
        }
    }

    #[test]
    fn background_bursts_with_controlled_publication() {
        for compatibility_id in [false, true] {
            measure(true, compatibility_id);
        }
    }
}

#[test]
fn lifted_requests_attach_images_under_the_executing_model_identity() {
    use super::machine_j1_lockstep::with_model_identity;
    for (state, real) in [
        (Setup::default(), true),
        (Setup::default(), false),
        (PAGED_USER, false),
    ] {
        with_model_identity(0x113, || {
            let (vm, mut cpu) = external_pair(
                Subject::Mode(MachineJitMode::Forced),
                CpuModel::I80486Dx,
                state,
                real,
            );
            let (reference, mut other) = external_pair(
                Subject::Mode(MachineJitMode::Off),
                CpuModel::I80486Dx,
                state,
                real,
            );
            cpu.enable_churn_census_for_test();
            rewrite_step(&vm, &mut cpu, &reference, &mut other, 3);
            let census = cpu.churn_census_for_test().unwrap();
            cpu.disable_churn_census_for_test();
            assert_eq!(census.units[0], 1, "real={real} paged={}", state.paged);
            assert_eq!(
                census.diagnostics.get("image/request/attached"),
                Some(&1),
                "real={real} paged={}",
                state.paged
            );
            assert!(!census
                .diagnostics
                .contains_key("image/request/extent-key-mismatch"));
        });
    }
}

#[test]
fn two_model_identities_never_take_each_others_units_or_images() {
    use super::machine_j1_lockstep::with_model_identity;
    for paged in [false, true] {
        let code = [0xb8, 1, 0, 0, 0, 0xeb, 0xf9];
        let make = |mode| {
            machine(
                JitBackend::new(),
                CpuModel::I80486Dx,
                &code,
                Subject::Mode(mode),
                Setup {
                    paged,
                    ..Setup::default()
                },
                11,
            )
        };
        let (vm, mut first) = make(MachineJitMode::Forced);
        let (_origin, mut second) = with_model_identity(0x113, || make(MachineJitMode::Forced));
        let (reference, mut a) = make(MachineJitMode::Off);
        let (_reference_origin, mut b) = with_model_identity(0x113, || make(MachineJitMode::Off));
        assert_ne!(first.legacy_cpu_model(), second.legacy_cpu_model());
        first.enable_churn_census_for_test();
        rewrite_step(&vm, &mut first, &reference, &mut a, 2);
        first.disable_churn_census_for_test();
        second.enable_churn_census_for_test();
        rewrite_step(&vm, &mut second, &reference, &mut b, 2);
        let census = second.churn_census_for_test().unwrap();
        second.disable_churn_census_for_test();
        assert_eq!(first.machine_jit_counters_for_test().compiled, 1);
        assert_eq!(second.machine_jit_counters_for_test().compiled, 1);
        assert_eq!(census.diagnostics.get("image/request/attached"), Some(&1));
        assert!(!census.diagnostics.contains_key("image/key/model"));
        assert_eq!(vm.memory_stats().cache.compiled_entries, 2);
        for target in [&vm, &reference] {
            target.write_bytes(0x1000, &code).unwrap();
        }
        first.enable_churn_census_for_test();
        rewrite_step(&vm, &mut first, &reference, &mut a, 2);
        assert_eq!(first.churn_census_for_test().unwrap().revalidated, 1);
        first.disable_churn_census_for_test();
        second.enable_churn_census_for_test();
        rewrite_step(&vm, &mut second, &reference, &mut b, 2);
        assert_eq!(second.churn_census_for_test().unwrap().revalidated, 1);
        second.disable_churn_census_for_test();
        assert_eq!(first.machine_jit_counters_for_test().compiled, 1);
        assert_eq!(second.machine_jit_counters_for_test().compiled, 1);
    }
}

mod compatibility_identity {
    macro_rules! witness {
        ($($name:ident),* $(,)?) => {$ (
            #[test]
            fn $name() {
                super::super::machine_j1_lockstep::with_model_identity(0x113, super::$name);
            }
        )*};
    }
    witness!(
        a_store_beside_a_routine_drops_none_of_its_units,
        an_identical_rewrite_keeps_the_routine_compiled,
        patched_immediates_stay_compiled_as_live_fields,
        rewritten_routines_equal_the_interpreter,
        a_transient_change_keeps_the_routine_compiled,
        rewrites_revalidate_in_every_protected_fetch_context,
        external_rewrites_and_middle_entries_equal_the_interpreter,
        neighboring_stores_measure_the_drain_premium,
        a_warm_background_routine_revalidates_without_requests,
        a_precompilation_lift_is_replaced_by_an_exact_compiling_lift,
        unpublished_lifts_never_request_machine_units,
        a_rewrite_during_an_inflight_compile_cancels_publication,
        suspect_capacity_and_teardown_account_for_real_code,
        reactivated_code_stays_tagged_after_its_vcpu_drops,
        reactivated_code_stays_tagged_after_an_unrelated_unmap,
        reactivated_code_stays_tagged_after_proof_eviction,
        live_field_patches_cannot_bypass_a_suspects_baked_bytes,
        absorbed_live_fields_do_not_relift_a_suspects_private_proof,
        first_time_paged_lifts_skip_images_until_a_compiled_rewrite,
        continually_different_rewrites_compile_only_two_units,
        opcode_rewrites_measure_the_demoted_turn_cost,
        a_demoted_proof_probes_for_a_unit_only_once,
        a_partial_turn_can_publish_a_second_entry_key,
        two_vcpus_revalidate_and_retire_with_four_compile_workers,
    );
}
