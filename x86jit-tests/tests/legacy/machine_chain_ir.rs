//! Decision-31 §2.2: the block a chained DEFER walks reads live every field
//! its unit reads live. A unit that reads a patched field live outlives the
//! field's demotion, and is entered for a relift that bakes the field; a
//! target that kept that relift would walk a stale value after the next patch,
//! which drops the relift's proof but neither the unit nor its chain edges
//! (self-modifying code takes effect at the next fetch: SDM Vol 3A §11.1.3;
//! 80386 PRM §17.2 encodes the fields patched here).
//!
//! The program is a loop of blocks on one page: A jumps to B, whose second
//! instruction defers (a load that misses the TLB, or a form the lowering
//! leaves to the interpreter) and whose patched field lies in its rest. The
//! host or C rewrites the field, or the byte before it. Each subject runs in
//! lockstep with the interpreter.
#[path = "../support/descriptor_fixture.rs"]
#[allow(dead_code)]
mod fixture;
use super::machine_j1_lockstep::{add, machine, same, same_memory, Setup, Subject, MODELS, SPANS};
use super::machine_j34_paged::{PAGED, PAGED_USER};
use super::machine_j5_segmented::{UNPAGED, UNPAGED_USER};
use fixture::descriptor;
use iced_x86::code_asm::*;
use x86jit_core::{
    derive_legacy_context, CpuModel, DeviceContext, DeviceIo, DeviceRange, DeviceRequest,
    DeviceResult, Exit, MachineJitCounters, MachineJitMode, Prot, RegionKind, SegmentClass,
    SegmentId, StepOptions, StepStop, Vcpu, Vm, VmConfig,
};
use x86jit_cranelift::JitBackend;

const A: u64 = 0x1000;
const B: u64 = 0x1100;
const C0: u64 = 0x1140;
const C1: u64 = 0x1150;
const C: u64 = 0x1200;
const D: u64 = 0x12c0;
/// The word C acts on (bit 0: patch the field, bit 1: store the byte before
/// it), and the values it stores.
const CTRL: u64 = 0x6f00;
const VALUE: u64 = 0x6f04;
const OPCODE: u64 = 0x6f08;
/// The table a patched displacement points into.
const TABLE: u64 = 0x6e00;

/// Which field of B the program patches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Field {
    /// MOV EAX, imm32.
    Immediate,
    /// MOV EAX, [disp32].
    Displacement,
    /// JMP rel8, to C0 or C1.
    Branch,
}

/// What B's second instruction is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Defer {
    /// A load from one of two pages that share a TLB entry, in turn.
    TlbMiss,
    /// A 16-bit SHLD, which the lowering does not complete.
    Unlowered,
    /// None: B completes compiled, and its successor is checked.
    None,
}

fn asm_at(at: u64, build: impl Fn(&mut CodeAssembler)) -> Vec<u8> {
    let mut a = CodeAssembler::new(32).unwrap();
    build(&mut a);
    a.assemble(at).unwrap()
}

/// The program and the address of B's field; the byte before the
/// field is its instruction's opcode or ModRM byte.
fn program(field: Field, defer: Defer) -> (Vec<u8>, u64) {
    let a = asm_at(A, |a| {
        a.inc(ebx).unwrap();
        a.mov(ecx, ebx).unwrap();
        a.and(ecx, 1).unwrap();
        a.imul_3(ecx, ecx, 0x10_2000).unwrap();
        a.add(ecx, 0x6_0000).unwrap();
        a.jmp(B).unwrap();
    });
    let head = asm_at(B, |a| {
        a.inc(esi).unwrap();
        match defer {
            Defer::TlbMiss => a.mov(edx, dword_ptr(ecx)).unwrap(),
            Defer::Unlowered => a.shld(dx, di, 3).unwrap(),
            Defer::None => a.add(edx, ecx).unwrap(),
        }
    });
    let mut b = head.clone();
    // 80386 PRM §17.2.1: B8+rd id, 8B /r with mod 00 r/m 101 (disp32), EB cb.
    let at = match field {
        Field::Immediate => {
            b.extend(b"\xb8\x01\x00\x00\x00");
            B + head.len() as u64 + 1
        }
        Field::Displacement => {
            b.extend(b"\x8b\x05");
            b.extend((TABLE as u32).to_le_bytes());
            B + head.len() as u64 + 2
        }
        Field::Branch => {
            b.extend(b"\xeb");
            let at = B + b.len() as u64;
            b.push((C0 - at - 1) as u8);
            at
        }
    };
    let width = if field == Field::Branch { 1 } else { 4 };
    let tail = B + b.len() as u64;
    b.extend(asm_at(tail, |a| {
        a.add(edi, eax).unwrap();
        a.jmp(C).unwrap();
    }));
    assert!(B + b.len() as u64 <= C0);
    let landing = |at, value: i32| {
        asm_at(at, |a| {
            a.add(edi, value).unwrap();
            a.jmp(C).unwrap();
        })
    };
    let c = asm_at(C, |a| {
        let mut opcode = a.create_label();
        let mut done = a.create_label();
        a.mov(edx, dword_ptr(CTRL)).unwrap();
        a.test(edx, edx).unwrap();
        a.je(D).unwrap();
        a.test(edx, 1).unwrap();
        a.je(opcode).unwrap();
        if width == 4 {
            a.mov(eax, dword_ptr(VALUE)).unwrap();
            a.mov(dword_ptr(at), eax).unwrap();
        } else {
            a.mov(al, byte_ptr(VALUE)).unwrap();
            a.mov(byte_ptr(at), al).unwrap();
        }
        a.set_label(&mut opcode).unwrap();
        a.test(edx, 2).unwrap();
        a.je(done).unwrap();
        a.mov(al, byte_ptr(OPCODE)).unwrap();
        a.mov(byte_ptr(at - 1), al).unwrap();
        a.set_label(&mut done).unwrap();
        a.mov(dword_ptr(CTRL), 0).unwrap();
        a.jmp(D).unwrap();
    });
    let d = asm_at(D, |a| {
        a.dec(ebp).unwrap();
        a.jne(A).unwrap();
        a.hlt().unwrap();
    });
    let mut bytes = vec![0xf4; 0x300];
    for (start, code) in [
        (A, a),
        (B, b),
        (C0, landing(C0, 0x10)),
        (C1, landing(C1, 0x100)),
        (C, c),
        (D, d),
    ] {
        let start = (start - A) as usize;
        bytes[start..start + code.len()].copy_from_slice(&code);
    }
    (bytes, at)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Class {
    Flat32,
    Segmented,
}

/// A configuration of a witness.
#[derive(Clone, Copy, Debug)]
struct Case {
    model: CpuModel,
    class: Class,
    setup: Setup,
    subject: Subject,
    field: Field,
    defer: Defer,
}

/// The subject and the interpreter, each with two vCPUs on one VM, stepped
/// alternately.
struct Pair {
    case: Case,
    what: String,
    avm: Vm,
    a: [Vcpu; 2],
    bvm: Vm,
    b: [Vcpu; 2],
    field: u64,
}

fn second(vm: &Vm, first: &Vcpu) -> Vcpu {
    let mut cpu = vm.new_vcpu();
    cpu.cpu = first.cpu.clone();
    cpu
}

fn prepare(vm: &Vm, cpu: &mut Vcpu, class: Class) {
    cpu.cpu.gpr[5] = 1 << 24;
    for (i, word) in (0..16u32).enumerate() {
        vm.write_bytes(
            TABLE + 4 * i as u64,
            &word.wrapping_mul(0x0101_0307).to_le_bytes(),
        )
        .unwrap();
    }
    if class == Class::Segmented {
        // SDM Vol 3A §3.4.5: a byte-granular DS below 4 GiB.
        let cache = &mut cpu.cpu.legacy.segments[SegmentId::Ds as usize];
        cache.limit = 0xf_ffff;
        if cpu.cpu.legacy.cr0 >> 31 != 0 {
            cache.limit = 0x1f_ffff;
        }
    }
    let context = derive_legacy_context(cpu.legacy_cpu_model().unwrap(), &cpu.cpu).unwrap();
    assert_eq!(
        context.segment_class,
        match class {
            Class::Flat32 => SegmentClass::Flat32,
            Class::Segmented => SegmentClass::Segmented,
        }
    );
}

impl Pair {
    /// Both machines, the field patched until it is live (`live.rs`) while
    /// both interpret, so that no drop of a unit demotes its page
    /// (decision-27 §2.5), then the subject compiling.
    fn new(case: Case) -> Self {
        let (code, field) = program(case.field, case.defer);
        let off = Subject::Mode(MachineJitMode::Off);
        let build = || {
            let (vm, mut cpu) = machine(JitBackend::new(), case.model, &code, off, case.setup, 5);
            prepare(&vm, &mut cpu, case.class);
            let other = second(&vm, &cpu);
            (vm, [cpu, other])
        };
        let (avm, a) = build();
        let (bvm, b) = build();
        let mut pair = Self {
            case,
            what: format!("{case:?}"),
            avm,
            a,
            bvm,
            b,
            field,
        };
        for i in 0..6u32 {
            pair.run(0, 40);
            pair.host_patch(i);
        }
        pair.run(0, 200);
        match case.subject {
            Subject::Mode(mode) => pair.avm.set_machine_jit_for_test(mode),
            Subject::Background(t1) => {
                pair.avm.set_tier_up_after(Some(t1));
                pair.avm.set_tier_up_background(true);
            }
        }
        // A page that lost a unit to a rewrite keeps images (decision-27).
        unsafe {
            // SAFETY: the witness controls publications and invalidation before executing cached code.
            pair.avm.test_support_cache()
        }
        .remember_machine_rewrite_for_test(A);
        pair.settle();
        pair
    }

    /// The bytes of patch `i`.
    fn value(&self, i: u32) -> Vec<u8> {
        match self.case.field {
            // INC and DEC of EAX and EDI and NOP, so that a vCPU that runs the
            // field's bytes as code (E4) does so under every patch.
            Field::Immediate => (0..4)
                .map(|at| [0x40, 0x47, 0x48, 0x4f, 0x90][((i >> (2 * at)) + at) as usize % 5])
                .collect(),
            Field::Displacement => (TABLE as u32 + 4 * (i % 16)).to_le_bytes().to_vec(),
            Field::Branch => {
                let target = if i.is_multiple_of(2) { C0 } else { C1 };
                vec![(target - self.field - 1) as u8]
            }
        }
    }

    fn write(&self, at: u64, bytes: &[u8]) {
        self.avm.write_bytes(at, bytes).unwrap();
        self.bvm.write_bytes(at, bytes).unwrap();
    }

    fn host_patch(&self, i: u32) {
        self.write(self.field, &self.value(i));
    }

    /// C patches the field with patch `i` and, with `opcode`, then stores the
    /// byte before it.
    fn guest(&self, patch: Option<u32>, opcode: Option<u8>) {
        if let Some(i) = patch {
            let mut value = self.value(i);
            value.resize(4, 0);
            self.write(VALUE, &value);
        }
        if let Some(byte) = opcode {
            self.write(OPCODE, &[byte, 0, 0, 0]);
        }
        let ctrl = u32::from(patch.is_some()) | u32::from(opcode.is_some()) << 1;
        self.write(CTRL, &ctrl.to_le_bytes());
    }

    fn opcode(&self) -> u8 {
        let mut byte = [0];
        self.bvm.read_bytes(self.field - 1, &mut byte).unwrap();
        byte[0]
    }

    /// Both machines' vCPU `cpu` for `budget` steps.
    fn run(&mut self, cpu: usize, budget: u64) {
        let ar = self.a[cpu]
            .run_steps(&self.avm, budget, StepOptions::default())
            .unwrap();
        let br = self.b[cpu]
            .run_steps(&self.bvm, budget, StepOptions::default())
            .unwrap();
        assert_eq!(format!("{ar:?}"), format!("{br:?}"), "{}", self.what);
        assert!(
            matches!(ar.stop(), StepStop::Exit(Exit::BudgetExhausted)),
            "{}: {ar:?}",
            self.what
        );
        same(&self.a[cpu], &self.b[cpu], &self.what);
        same_memory(
            &self.avm,
            &self.bvm,
            &[(0x1000, 0x2000), (0x6000, 0x7000)],
            &self.what,
        );
    }

    /// Runs until the units are published: once, or while the worker compiles.
    fn settle(&mut self) {
        self.run(0, 600);
        if matches!(self.case.subject, Subject::Background(_)) {
            for _ in 0..8 {
                std::thread::sleep(std::time::Duration::from_millis(2));
                self.run(0, 300);
            }
        }
    }

    fn counters(&self) -> MachineJitCounters {
        let mut total = MachineJitCounters::default();
        for cpu in &self.a {
            add(&mut total, cpu.machine_jit_counters_for_test());
        }
        total
    }

    fn finish(self) -> MachineJitCounters {
        same_memory(&self.avm, &self.bvm, &SPANS, &self.what);
        self.counters()
    }
}

/// How the field loses its live state while its unit keeps reading it live.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Demotion {
    /// E2: the host stores the byte before the field, unchanged.
    Host,
    /// E3: the guest stores it, unchanged.
    Guest,
    /// E4: a second vCPU runs the field's bytes as code and goes on in the
    /// loop.
    Decode,
}

fn witness(case: Case, demotion: Demotion) -> MachineJitCounters {
    let mut pair = Pair::new(case);
    pair.what = format!("{demotion:?} {case:?}");
    match demotion {
        Demotion::Host => {
            let byte = pair.opcode();
            pair.write(pair.field - 1, &[byte]);
        }
        Demotion::Guest => {
            let byte = pair.opcode();
            pair.guest(None, Some(byte));
        }
        Demotion::Decode => {
            assert_eq!(case.field, Field::Immediate);
            let cpu = pair.a[0].cpu.clone();
            for other in [&mut pair.a[1], &mut pair.b[1]] {
                other.cpu = cpu.clone();
                other.cpu.rip = pair.field;
            }
            pair.run(1, 400);
        }
    }
    pair.settle();
    let cpus = if demotion == Demotion::Decode { 2 } else { 1 };
    // The first patch may still end every chain (E4: the second vCPU's unit
    // covers the field); the next meets edges made after the demotion.
    for i in 0..6u32 {
        if i.is_multiple_of(2) {
            pair.guest(Some(100 + i), None);
        } else {
            pair.host_patch(100 + i);
        }
        for cpu in 0..cpus {
            pair.run(cpu, 250);
        }
    }
    pair.finish()
}

const SUBJECTS: [(Subject, bool); 6] = [
    (Subject::Mode(MachineJitMode::Forced), false),
    (Subject::Mode(MachineJitMode::Forced), true),
    (Subject::Mode(MachineJitMode::Delayed(1)), false),
    (Subject::Mode(MachineJitMode::Scripted(7)), false),
    (Subject::Background(1), false),
    (Subject::Background(1), true),
];

fn matrix(class: Class, paged: bool) {
    let setups = if paged {
        [("paged", PAGED), ("paged-cpl3", PAGED_USER)]
    } else {
        [("unpaged", UNPAGED), ("unpaged-cpl3", UNPAGED_USER)]
    };
    let defers: &[Defer] = if paged {
        &[Defer::TlbMiss, Defer::Unlowered, Defer::None]
    } else {
        &[Defer::Unlowered, Defer::None]
    };
    for (index, model) in MODELS.into_iter().enumerate() {
        for (name, setup) in setups {
            for (subject, chain_off) in SUBJECTS {
                for &defer in defers {
                    let mut total = MachineJitCounters::default();
                    for field in [Field::Immediate, Field::Displacement, Field::Branch] {
                        // Each model runs every demotion, and the 486 the
                        // fields other than the immediate.
                        if index == 0 && field != Field::Immediate {
                            continue;
                        }
                        for demotion in [Demotion::Host, Demotion::Guest, Demotion::Decode] {
                            if demotion == Demotion::Decode && field != Field::Immediate {
                                continue;
                            }
                            let case = Case {
                                model,
                                class,
                                setup: Setup { chain_off, ..setup },
                                subject,
                                field,
                                defer,
                            };
                            add(&mut total, witness(case, demotion));
                        }
                    }
                    if subject == Subject::Mode(MachineJitMode::Forced) {
                        let what = format!("{class:?} {name} {defer:?} {total:?}");
                        assert!(total.compiled_retired > 0, "{what}");
                        assert_eq!(total.chained > 0, !chain_off, "{what}");
                        let defers = total.unconditional_defers + total.helper_defers;
                        assert!(defers > 0 || defer == Defer::None, "{what}");
                    }
                }
            }
        }
    }
}

#[test]
fn a_chained_defer_reads_the_fields_its_unit_reads_live_flat32_paged() {
    matrix(Class::Flat32, true);
}

#[test]
fn a_chained_defer_reads_the_fields_its_unit_reads_live_flat32_unpaged() {
    matrix(Class::Flat32, false);
}

#[test]
fn a_chained_defer_reads_the_fields_its_unit_reads_live_segmented_paged() {
    matrix(Class::Segmented, true);
}

#[test]
fn a_chained_defer_reads_the_fields_its_unit_reads_live_segmented_unpaged() {
    matrix(Class::Segmented, false);
}

/// Random patches of the field, rewrites of the byte before it with the same
/// and another byte, by the host, the guest and a second vCPU, and runs of
/// the field's bytes as code, at random budgets, in lockstep.
fn random(class: Class, paged: bool, seeds: std::ops::Range<u64>) {
    let mut total = MachineJitCounters::default();
    for seed in seeds {
        let mut z = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
        let mut next = |n: u64| {
            z ^= z << 13;
            z ^= z >> 7;
            z ^= z << 17;
            (z >> 11) % n
        };
        let field = [Field::Immediate, Field::Displacement, Field::Branch][next(3) as usize];
        let defer = [Defer::TlbMiss, Defer::Unlowered, Defer::None][next(3) as usize];
        let (subject, chain_off) = SUBJECTS[next(SUBJECTS.len() as u64) as usize];
        let user = next(2) == 1;
        let setup = match (paged, user) {
            (true, false) => PAGED,
            (true, true) => PAGED_USER,
            (false, false) => UNPAGED,
            (false, true) => UNPAGED_USER,
        };
        let case = Case {
            model: MODELS[next(2) as usize],
            class,
            setup: Setup { chain_off, ..setup },
            subject,
            field,
            // Unpaged, the load never misses: it reads past the span.
            defer: if paged || defer != Defer::TlbMiss {
                defer
            } else {
                Defer::Unlowered
            },
        };
        let mut pair = Pair::new(case);
        let original = pair.opcode();
        let cpu = pair.a[0].cpu.clone();
        pair.a[1].cpu = cpu.clone();
        pair.b[1].cpu = cpu;
        let mut log = Vec::new();
        for i in 0..40u32 {
            let cpu = next(2) as usize;
            let op = next(8);
            let same = next(3) != 0;
            // MOV EAX -> MOV ECX (B8, B9; ModRM 05, 0D), JMP -> JZ rel8.
            let other = match field {
                Field::Immediate => 0xb9,
                Field::Displacement => 0x0d,
                Field::Branch => 0x74,
            };
            let byte = if same {
                pair.opcode()
            } else if pair.opcode() == original {
                other
            } else {
                original
            };
            match op {
                0 | 1 => pair.host_patch(i),
                2 | 3 => pair.guest(Some(i), None),
                4 => pair.write(pair.field - 1, &[byte]),
                5 => pair.guest(None, Some(byte)),
                6 => pair.guest(Some(i), Some(byte)),
                _ => {
                    if field == Field::Immediate {
                        for other in [&mut pair.a[1], &mut pair.b[1]] {
                            other.cpu.rip = pair.field;
                        }
                    }
                }
            }
            let budget = [1, 7, 40, 150, 300][next(5) as usize];
            log.push((i, cpu, op, byte, budget));
            pair.what = format!("seed {seed} {case:?} {log:?}");
            pair.run(cpu, budget);
        }
        add(&mut total, pair.finish());
    }
    assert!(total.chained > 0 && total.helper_defers + total.unconditional_defers > 0);
}

#[test]
fn random_patches_and_rewrites_equal_the_interpreter_flat32_paged() {
    random(Class::Flat32, true, 0..60);
}

#[test]
fn random_patches_and_rewrites_equal_the_interpreter_flat32_unpaged() {
    random(Class::Flat32, false, 1000..1060);
}

#[test]
fn random_patches_and_rewrites_equal_the_interpreter_segmented_paged() {
    random(Class::Segmented, true, 2000..2060);
}

#[test]
fn random_patches_and_rewrites_equal_the_interpreter_segmented_unpaged() {
    random(Class::Segmented, false, 3000..3060);
}

/// Keeps every request of the MMIO page; each third read raises INTR, an
/// effect that ends the block at the access.
#[derive(Default)]
struct Raiser {
    requests: Vec<DeviceRequest>,
}

impl DeviceIo for Raiser {
    fn access(&mut self, request: &DeviceRequest, context: &mut DeviceContext<'_>) -> DeviceResult {
        self.requests.push(request.clone());
        if self.requests.len().is_multiple_of(3) {
            context.set_intr(true);
        }
        DeviceResult::Handled(0x1111 * self.requests.len() as u64)
    }
}

/// Decision-31 amendment 5, decision-34 §7: a device access that a chained
/// Segmented block deferred after its handler ran is completed before the
/// next boundary, though a later proof of the block's rest is stale: the
/// turn does not end at the access with the handler's result unclaimed, and
/// the handler runs once per access.
#[test]
fn a_chained_device_access_is_settled_before_a_stale_proof_ends_the_turn() {
    const MMIO: u64 = 0x9000;
    // `mov ss, bx; jmp a`, `a: inc eax; jmp b`, `b: inc ecx; mov edx, [MMIO];
    // push edx; pop esi; add edi, esi; jmp c`: SS is based at 0 and, in four
    // passes of eight, at 100h. The edge A to B is filled under the one, and
    // B's PUSH and POP, after the access, bake its proof.
    let code = asm_at(A, |a| {
        let mut top = a.create_label();
        let mut first = a.create_label();
        let mut next = a.create_label();
        let mut b = a.create_label();
        let mut c = a.create_label();
        a.mov(ebp, 48u32).unwrap();
        a.set_label(&mut top).unwrap();
        a.mov(ebx, 0x20u32).unwrap();
        a.test(ebp, 4).unwrap();
        a.je(first).unwrap();
        a.mov(ebx, 0x28u32).unwrap();
        a.set_label(&mut first).unwrap();
        a.mov(ss, bx).unwrap();
        a.nop().unwrap();
        a.jmp(next).unwrap();
        a.set_label(&mut next).unwrap();
        a.inc(eax).unwrap();
        a.jmp(b).unwrap();
        a.set_label(&mut b).unwrap();
        a.inc(ecx).unwrap();
        a.mov(edx, dword_ptr(MMIO)).unwrap();
        a.push(edx).unwrap();
        a.pop(esi).unwrap();
        a.add(edi, esi).unwrap();
        a.jmp(c).unwrap();
        a.set_label(&mut c).unwrap();
        a.dec(ebp).unwrap();
        a.jne(top).unwrap();
        a.hlt().unwrap();
    });
    let build = |mode| {
        let mut vm = Vm::with_backend(VmConfig::flat(0x20000), Box::new(JitBackend::new()));
        vm.map(0, MMIO as usize, Prot::RWX, RegionKind::Ram)
            .unwrap();
        vm.map(MMIO, 0x1000, Prot::RW, RegionKind::Trap).unwrap();
        vm.set_cpu_model(CpuModel::I80386);
        vm.register_device_range(DeviceRange::Mmio(MMIO..MMIO + 0x100))
            .unwrap();
        vm.set_machine_jit_for_test(mode);
        vm.write_bytes(A, &code).unwrap();
        let mut cpu = vm.new_vcpu();
        cpu.cpu.rip = A;
        cpu.cpu.legacy.cr0 = 0x8000_0001;
        cpu.cpu.legacy.cr3 = 0x3000;
        cpu.cpu.legacy.gdtr.base = 0x2000;
        cpu.cpu.legacy.gdtr.limit = 0x7f;
        for (i, cache) in cpu.cpu.legacy.segments.iter_mut().enumerate() {
            cache.base = 0;
            cache.limit = u32::MAX;
            cache.attributes = if i == 0 { 0x409b } else { 0x4093 };
        }
        // SDM Vol 3A §3.4.5: DS byte-granular; the two SS descriptors.
        cpu.cpu.legacy.segments[SegmentId::Ds as usize].limit = 0xf_ffff;
        (cpu.cpu.cs, cpu.cpu.ds, cpu.cpu.es, cpu.cpu.ss) = (8, 16, 16, 24);
        cpu.cpu.gpr[4] = 0x8000;
        descriptor(&vm, 0x2008, 0, u32::MAX, 0xc09b);
        descriptor(&vm, 0x2010, 0, 0xf_ffff, 0x4093);
        descriptor(&vm, 0x2018, 0, u32::MAX, 0xc093);
        descriptor(&vm, 0x2020, 0, 0xffff, 0x4093);
        descriptor(&vm, 0x2028, 0x100, 0xffff, 0x4093);
        vm.write_bytes(0x3000, &0x4007u32.to_le_bytes()).unwrap();
        for page in 0..32u32 {
            vm.write_bytes(
                0x4000 + 4 * u64::from(page),
                &((page << 12) | 7).to_le_bytes(),
            )
            .unwrap();
        }
        let context = derive_legacy_context(cpu.legacy_cpu_model().unwrap(), &cpu.cpu).unwrap();
        assert_eq!(context.segment_class, SegmentClass::Segmented);
        (vm, cpu)
    };
    for budget in [7, 1000] {
        let (avm, mut a) = build(MachineJitMode::Forced);
        let (bvm, mut b) = build(MachineJitMode::Off);
        let (mut ad, mut bd) = (Raiser::default(), Raiser::default());
        loop {
            let options = StepOptions::default();
            let ar = a
                .run_steps_with_devices(&avm, budget, options, Some(&mut ad))
                .unwrap();
            let br = b
                .run_steps_with_devices(&bvm, budget, options, Some(&mut bd))
                .unwrap();
            assert_eq!(format!("{:?}", ar.stop()), format!("{:?}", br.stop()));
            assert_eq!(ar.steps(), br.steps());
            same(&a, &b, "device");
            assert_eq!(ad.requests, bd.requests);
            a.set_intr(false);
            b.set_intr(false);
            match ar.into_stop() {
                StepStop::Exit(Exit::Hlt) => break,
                StepStop::Exit(Exit::BudgetExhausted | Exit::Device(_)) => {}
                other => panic!("{other:?}"),
            }
        }
        assert_eq!(ad.requests.len(), 48, "one call per access");
        let c = a.machine_jit_counters_for_test();
        if budget == 1000 {
            assert!(c.chained > 0 && c.helper_defers > 0, "{c:?}");
        }
    }
}
