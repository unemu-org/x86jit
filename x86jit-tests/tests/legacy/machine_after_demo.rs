//! xj-to9.90: random flat protected-mode programs in the shape of a game
//! that hands back to a real-mode environment, compiled against interpreted.
//!
//! Each seed builds a CPL-0 Flat32 main loop from a menu of instruction
//! shapes: arithmetic and memory operands, calls, PUSHAD/POPAD, MOV SS,
//! a data-segment reload to a based segment and back, loads and stores in a
//! device page served in process (some answered by fallback exits), IN and
//! OUT of served ports (some by fallback exits), REP MOVS/STOS/CMPS/SCAS and
//! single MOVS/STOS/LODS, CLI ... STI and PUSHFD; CLI ... POPFD windows,
//! INT 30h through an interrupt gate, a #UD handled in the guest, an x87
//! load and store, a store into an immediate the loop then calls, and calls
//! that leave protected mode: through a 16-bit code segment into real-mode
//! code (an IVT, INT 21h, a timer handler, REP MOVSW, A20 off and on through
//! port 92h) and back by SDM Vol 3A §10.9.1 and §10.9.2, or by clearing PE
//! from 32-bit code and setting it again before the far jump.
//!
//! The embedder raises a timer request every 3,001 steps and injects it
//! between calls once the vCPU can take it, running with
//! `stop_when_irq_ready` meanwhile; the device sets step and retired
//! deadlines, asserts INTR, requests host stops, writes the patched
//! immediate and switches A20. After every call the stop, the step count,
//! `retired_instructions()`, the register state, the delivery log and the
//! device transcript must equal the interpreter's.
#[path = "../support/descriptor_fixture.rs"]
#[allow(dead_code)]
mod fixture;
use super::machine_j1_lockstep::{live, Subject};
use fixture::descriptor;
use iced_x86::code_asm::*;
use x86jit_core::{
    CpuModel, DeviceContext, DeviceDeadline, DeviceDirection, DeviceIo, DeviceRange, DeviceRequest,
    DeviceResult, DeviceSpace, DeviceStop, ExceptionDelivery, Exit, MachineJitMode, Prot,
    RegionKind, StepOptions, StepStop, Vcpu, Vm, VmConfig,
};
use x86jit_cranelift::JitBackend;

const SIZE: u64 = 0x40000;
const MAIN: u64 = 0x1000;
const SUB: u64 = 0x2400;
const HANDLER: u64 = 0x2800;
const INT30: u64 = 0x2a00;
const PM16: u64 = 0x3000;
const TRIP: u64 = 0x2c00;
const PATCH: u64 = 0x2e00;
const UD: u64 = 0x2f00;
const REAL16: u64 = 0x3400;
const BACK32: u64 = 0x3800;
const RHANDLER: u64 = 0x3c00;
const RINT21: u64 = 0x3d00;
const SAVED_ESP: u32 = 0x5008;
const REAL_IDTR: u32 = 0x5020;
const PM_IDTR: u32 = 0x5028;
const COUNTER: u32 = 0x5040;
const DATA: u32 = 0x8000;
const BUF: u32 = 0x10000;
const MMIO: u64 = 0x30000;
const GDT: u64 = 0x4000;
const IDT: u64 = 0x4800;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

fn asm(bits: u32, at: u64, build: impl FnOnce(&mut CodeAssembler)) -> Vec<u8> {
    let mut a = CodeAssembler::new(bits).unwrap();
    build(&mut a);
    a.assemble(at).unwrap()
}

fn body(a: &mut CodeAssembler, rng: &mut Rng, len: usize, top: bool) {
    for _ in 0..len {
        let d = DATA + (rng.below(64) as u32) * 4;
        match rng.below(34) {
            0 => a.add(eax, ebx).unwrap(),
            1 => a.xor(ebx, dword_ptr(d)).unwrap(),
            2 => a.add(dword_ptr(d), eax).unwrap(),
            3 => a.imul_3(edx, eax, 7).unwrap(),
            4 => {
                a.push(eax).unwrap();
                a.pop(edx).unwrap();
            }
            5 if top => a.call(SUB).unwrap(),
            6 => a.mov(eax, dword_ptr(MMIO + 8 * rng.below(4))).unwrap(),
            31 => a.add(ebx, dword_ptr(MMIO + 0x18)).unwrap(),
            32 => {
                a.mov(al, bl).unwrap();
                a.out(0x63, al).unwrap();
            }
            7 => a
                .mov(dword_ptr(MMIO + 0x20 + 4 * rng.below(4)), ebx)
                .unwrap(),
            8 => a
                .in_(al, [0x60u32, 0x61, 0x62][rng.below(3) as usize])
                .unwrap(),
            9 => {
                a.mov(dx, 0x3c9).unwrap();
                a.out(dx, al).unwrap();
            }
            10 => {
                a.cld().unwrap();
                a.mov(esi, BUF + rng.below(0x100) as u32).unwrap();
                a.mov(edi, BUF + 0x4000 + rng.below(0x100) as u32).unwrap();
                a.mov(ecx, rng.below(40) as u32).unwrap();
                match rng.below(5) {
                    0 => a.rep().movsb().unwrap(),
                    1 => a.rep().stosd().unwrap(),
                    2 => a.rep().movsw().unwrap(),
                    3 => a.repe().cmpsb().unwrap(),
                    _ => a.repne().scasb().unwrap(),
                }
            }
            11 => {
                a.mov(esi, BUF + rng.below(0x100) as u32).unwrap();
                a.lodsd().unwrap();
            }
            12 => {
                a.cli().unwrap();
                a.add(ebx, 3).unwrap();
                a.sti().unwrap();
            }
            13 => {
                a.pushfd().unwrap();
                a.cli().unwrap();
                a.inc(dword_ptr(d)).unwrap();
                a.popfd().unwrap();
            }
            14 => {
                a.mov(ax, 0x10).unwrap();
                a.mov(ds, ax).unwrap();
            }
            15 => a.int(0x30).unwrap(),
            16 => {
                a.fld(dword_ptr(d)).unwrap();
                a.fstp(dword_ptr(DATA + 0x200)).unwrap();
            }
            17 => {
                a.xor(edx, edx).unwrap();
                a.mov(ebp, ebx).unwrap();
                a.or(ebp, 1).unwrap();
                a.div(ebp).unwrap();
            }
            18 => {
                a.mov(ax, ss).unwrap();
                a.mov(ss, ax).unwrap();
                a.add(eax, 1).unwrap();
            }
            19 => {
                a.pushad().unwrap();
                a.popad().unwrap();
            }
            20 => a.lea(edx, dword_ptr(eax + ebx * 2 + 5)).unwrap(),
            21 => {
                let mut l = a.create_label();
                a.mov(ecx, 1 + rng.below(20) as u32).unwrap();
                a.set_label(&mut l).unwrap();
                a.add(eax, ecx).unwrap();
                a.dec(ecx).unwrap();
                a.jne(l).unwrap();
            }
            22 => {
                let mut l = a.create_label();
                a.test(eax, 1).unwrap();
                a.je(l).unwrap();
                a.add(ebx, 9).unwrap();
                a.set_label(&mut l).unwrap();
            }
            23 if top => {
                // A real-mode trip.
                a.call(TRIP).unwrap();
            }
            24 => {
                a.mov(al, 2).unwrap();
                a.out(0x92, al).unwrap();
            }
            25 => a.xchg(dword_ptr(d), eax).unwrap(),
            26 => {
                a.mov(edi, BUF + 0x8000 + rng.below(0x100) as u32).unwrap();
                a.stosb().unwrap();
                a.movsd().unwrap();
            }
            27 => {
                if rng.below(2) == 0 {
                    a.mov(dword_ptr(PATCH + 1), eax).unwrap();
                }
                a.call(PATCH).unwrap();
                a.add(ebx, ebp).unwrap();
            }
            29 => a.ud2().unwrap(),
            30 if top => {
                a.mov(ax, 0x28).unwrap();
                a.mov(ds, ax).unwrap();
                body(a, rng, 4, false);
                a.add(dword_ptr(d), ebx).unwrap();
                a.mov(ax, 0x10).unwrap();
                a.mov(ds, ax).unwrap();
            }
            28 => {
                a.mov(eax, dword_ptr(COUNTER)).unwrap();
                a.rol(eax, 3).unwrap();
            }
            _ => a.sub(ebx, eax).unwrap(),
        }
    }
}

fn pieces(seed: u64) -> Vec<(u64, Vec<u8>)> {
    let mut rng = Rng(seed | 1);
    let main = asm(32, MAIN, |a| {
        let mut top = a.create_label();
        a.sti().unwrap();
        a.set_label(&mut top).unwrap();
        body(a, &mut rng, 50, true);
        a.inc(dword_ptr(COUNTER)).unwrap();
        a.cmp(dword_ptr(COUNTER), 300).unwrap();
        a.jb(top).unwrap();
        a.cli().unwrap();
        a.hlt().unwrap();
    });
    assert!(main.len() < 0x1400, "{}", main.len());
    let mut rng2 = Rng(seed.wrapping_mul(3) | 1);
    let sub = asm(32, SUB, |a| {
        body(a, &mut rng2, 4, false);
        a.ret().unwrap();
    });
    let handler = asm(32, HANDLER, |a| {
        a.pushad().unwrap();
        a.inc(dword_ptr(DATA + 0x300)).unwrap();
        a.mov(eax, dword_ptr(MMIO)).unwrap();
        a.mov(al, 0x20).unwrap();
        a.out(0x20, al).unwrap();
        a.popad().unwrap();
        a.iretd().unwrap();
    });
    let int30 = asm(32, INT30, |a| {
        a.add(dword_ptr(DATA + 0x304), eax).unwrap();
        a.iretd().unwrap();
    });
    let patch = asm(32, PATCH, |a| {
        a.mov(ebp, 0x1234u32).unwrap();
        a.ret().unwrap();
    });
    let ud = asm(32, UD, |a| {
        a.add(dword_ptr(esp), 2).unwrap();
        a.inc(dword_ptr(DATA + 0x310)).unwrap();
        a.iretd().unwrap();
    });
    let trip = asm(32, TRIP, |a| {
        let mut direct = a.create_label();
        a.cli().unwrap();
        a.mov(dword_ptr(SAVED_ESP), esp).unwrap();
        a.test(dword_ptr(COUNTER), 1).unwrap();
        a.jne(direct).unwrap();
        a.mov(ax, 0x20).unwrap();
        a.mov(ds, ax).unwrap();
        a.mov(es, ax).unwrap();
        a.jmp_far(0x18, PM16 as u32).unwrap();
        // PE cleared from 32-bit code: the flat caches stay until reloaded.
        a.set_label(&mut direct).unwrap();
        a.lidt(dword_ptr(REAL_IDTR)).unwrap();
        a.mov(eax, cr0).unwrap();
        a.and(al, 0xfe).unwrap();
        a.mov(cr0, eax).unwrap();
        a.add(ebx, 1).unwrap();
        a.mov(ecx, dword_ptr(DATA)).unwrap();
        a.add(dword_ptr(DATA + 4), ecx).unwrap();
        a.xor(eax, eax).unwrap();
        a.mov(ds, ax).unwrap();
        a.add(dword_ptr(DATA + 8), ebx).unwrap();
        a.mov(ax, 0x100).unwrap();
        a.mov(es, ax).unwrap();
        a.mov(dword_ptr(DATA + 0xc), ebx).unwrap();
        a.add(ebx, dword_ptr(DATA + 0x10)).unwrap();
        a.push(ebx).unwrap();
        a.pop(edx).unwrap();
        a.in_(al, 0x60).unwrap();
        a.add(ebx, eax).unwrap();
        a.lidt(dword_ptr(PM_IDTR)).unwrap();
        a.mov(eax, cr0).unwrap();
        a.or(al, 1).unwrap();
        a.mov(cr0, eax).unwrap();
        a.add(ebx, 2).unwrap();
        a.jmp_far(0x08, BACK32 as u32).unwrap();
    });
    let pm16 = asm(16, PM16, |a| {
        a.mov(ax, 0x20).unwrap();
        a.mov(ss, ax).unwrap();
        a.lidt(word_ptr(REAL_IDTR)).unwrap();
        a.mov(eax, cr0).unwrap();
        a.and(al, 0xfe).unwrap();
        a.mov(cr0, eax).unwrap();
        a.jmp_far(0, REAL16 as u32).unwrap();
    });
    let real16 = asm(16, REAL16, |a| {
        let mut work = a.create_label();
        a.xor(ax, ax).unwrap();
        a.mov(ds, ax).unwrap();
        a.mov(es, ax).unwrap();
        a.mov(ss, ax).unwrap();
        a.mov(esp, 0x6000u32).unwrap();
        a.sti().unwrap();
        a.mov(cx, 50).unwrap();
        a.set_label(&mut work).unwrap();
        a.add(bx, cx).unwrap();
        a.loop_(work).unwrap();
        a.int(0x21).unwrap();
        a.cld().unwrap();
        a.mov(si, 0x6000).unwrap();
        a.mov(di, 0x6800).unwrap();
        a.mov(cx, 20).unwrap();
        a.rep().movsw().unwrap();
        a.in_(al, 0x60).unwrap();
        a.mov(al, 0).unwrap();
        a.out(0x92, al).unwrap();
        a.mov(al, 2).unwrap();
        a.out(0x92, al).unwrap();
        a.cli().unwrap();
        a.lidt(word_ptr(PM_IDTR)).unwrap();
        a.mov(eax, cr0).unwrap();
        a.or(al, 1).unwrap();
        a.mov(cr0, eax).unwrap();
        a.jmp_far(0x08, BACK32 as u32).unwrap();
    });
    let back32 = asm(32, BACK32, |a| {
        a.mov(ax, 0x10).unwrap();
        a.mov(ds, ax).unwrap();
        a.mov(es, ax).unwrap();
        a.mov(ss, ax).unwrap();
        a.mov(esp, dword_ptr(SAVED_ESP)).unwrap();
        a.sti().unwrap();
        a.ret().unwrap();
    });
    let rhandler = asm(16, RHANDLER, |a| {
        a.push(ax).unwrap();
        a.inc(word_ptr(DATA + 0x308)).unwrap();
        a.mov(al, 0x20).unwrap();
        a.out(0x20, al).unwrap();
        a.pop(ax).unwrap();
        a.iret().unwrap();
    });
    let rint21 = asm(16, RINT21, |a| {
        a.add(word_ptr(DATA + 0x30c), ax).unwrap();
        a.iret().unwrap();
    });
    vec![
        (MAIN, main),
        (SUB, sub),
        (HANDLER, handler),
        (INT30, int30),
        (TRIP, trip),
        (PATCH, patch),
        (UD, ud),
        (PM16, pm16),
        (REAL16, real16),
        (BACK32, back32),
        (RHANDLER, rhandler),
        (RINT21, rint21),
    ]
}

#[derive(Default)]
struct Dev {
    requests: Vec<DeviceRequest>,
}

impl DeviceIo for Dev {
    fn access(&mut self, r: &DeviceRequest, context: &mut DeviceContext<'_>) -> DeviceResult {
        self.requests.push(r.clone());
        let n = self.requests.len() as u64;
        if r.space == DeviceSpace::Port
            && r.address == 0x92
            && r.direction == DeviceDirection::Write
        {
            context.set_a20_enabled(r.value & 2 != 0);
        }
        if r.space == DeviceSpace::Port && r.address == 0x60 && n.is_multiple_of(4) {
            context
                .write_ram(PATCH + 1, &(n as u32).to_le_bytes())
                .unwrap();
        }
        if r.address == 0x61 && n.is_multiple_of(3) {
            let _ = context.set_deadline(DeviceDeadline::Steps(r.position.steps + 17 + n % 13));
        }
        if r.address == MMIO + 8 && n.is_multiple_of(5) {
            let _ = context.set_deadline(DeviceDeadline::RetiredInstructions(
                r.position.retired_instructions + 3 + n % 7,
            ));
        }
        if n.is_multiple_of(11) {
            context.set_intr(true);
        }
        if r.address == MMIO + 0x10 && n.is_multiple_of(7) {
            context.request_host_stop();
        }
        if (r.space == DeviceSpace::Port && (r.address == 0x62 || r.address == 0x63))
            || r.address == MMIO + 0x18
        {
            return DeviceResult::Fallback;
        }
        match r.direction {
            DeviceDirection::Read => DeviceResult::Handled(
                (r.position.retired_instructions ^ r.position.steps ^ n) & 0x7f,
            ),
            _ => DeviceResult::Handled(0),
        }
    }
}

fn machine(seed: u64, subject: Subject, log: bool) -> (Vm, Vcpu) {
    let mut vm = Vm::with_backend(VmConfig::flat(SIZE), Box::new(JitBackend::new()));
    vm.map(0, MMIO as usize, Prot::RWX, RegionKind::Ram)
        .unwrap();
    vm.map(MMIO, 0x1000, Prot::RW, RegionKind::Trap).unwrap();
    vm.map(
        MMIO + 0x1000,
        (SIZE - MMIO - 0x1000) as usize,
        Prot::RWX,
        RegionKind::Ram,
    )
    .unwrap();
    vm.set_cpu_model(CpuModel::I80486Dx);
    vm.set_exception_delivery(ExceptionDelivery::InGuest);
    vm.register_device_range(DeviceRange::Mmio(MMIO..MMIO + 0x100))
        .unwrap();
    for ports in [0x20..0x22, 0x60..0x64, 0x92..0x93, 0x3c8..0x3ca] {
        vm.register_device_range(DeviceRange::Ports(ports)).unwrap();
    }
    match subject {
        Subject::Mode(mode) => vm.set_machine_jit_for_test(mode),
        Subject::Background(t1) => {
            vm.set_machine_jit_for_test(MachineJitMode::Off);
            vm.set_tier_up_after(Some(t1));
            vm.set_tier_up_background(true);
        }
    }
    for (at, code) in pieces(seed) {
        vm.write_bytes(at, &code).unwrap();
    }
    descriptor(&vm, GDT + 8, 0, u32::MAX, 0xc09b);
    descriptor(&vm, GDT + 0x10, 0, u32::MAX, 0xc093);
    descriptor(&vm, GDT + 0x18, 0, 0xffff, 0x9b);
    descriptor(&vm, GDT + 0x20, 0, 0xffff, 0x93);
    descriptor(&vm, GDT + 0x28, 0x1000, 0x3_e000, 0x4093);
    let gate = |h: u64| [h as u8, (h >> 8) as u8, 8, 0, 0, 0x8e, 0, 0];
    vm.write_bytes(IDT + 0x20 * 8, &gate(HANDLER)).unwrap();
    vm.write_bytes(IDT + 0x30 * 8, &gate(INT30)).unwrap();
    vm.write_bytes(IDT + 6 * 8, &gate(UD)).unwrap();
    vm.write_bytes(0x20 * 4, &[RHANDLER as u8, (RHANDLER >> 8) as u8, 0, 0])
        .unwrap();
    vm.write_bytes(0x21 * 4, &[RINT21 as u8, (RINT21 >> 8) as u8, 0, 0])
        .unwrap();
    vm.write_bytes(u64::from(REAL_IDTR), &[0xff, 3, 0, 0, 0, 0])
        .unwrap();
    vm.write_bytes(
        u64::from(PM_IDTR),
        &[0xff, 7, IDT as u8, (IDT >> 8) as u8, 0, 0],
    )
    .unwrap();
    let mut cpu = vm.new_vcpu();
    cpu.cpu.rip = MAIN;
    cpu.cpu.legacy.cr0 = 1;
    cpu.cpu.legacy.gdtr.base = GDT as u32;
    cpu.cpu.legacy.gdtr.limit = 0x3f;
    cpu.cpu.legacy.idtr.base = IDT as u32;
    cpu.cpu.legacy.idtr.limit = 0x7ff;
    for (i, cache) in cpu.cpu.legacy.segments.iter_mut().enumerate() {
        cache.base = 0;
        cache.limit = u32::MAX;
        cache.attributes = if i == 0 { 0xc09b } else { 0xc093 };
    }
    cpu.cpu.cs = 8;
    cpu.cpu.ds = 16;
    cpu.cpu.es = 16;
    cpu.cpu.ss = 16;
    cpu.cpu.fs = 16;
    cpu.cpu.gs = 16;
    cpu.cpu.gpr[4] = 0x7f00;
    cpu.set_a20_enabled(true);
    if log {
        cpu.enable_delivery_log(64).unwrap();
    }
    (vm, cpu)
}

/// Run seed `seed` to its HLT as `subject` and interpreted, in lockstep;
/// the subject's compiled-retired count.
fn lockstep(seed: u64, subject: Subject, log: bool, budgets: &[u64]) -> u64 {
    const TICK: u64 = 3001;
    let what = format!("seed {seed} {subject:?} log={log} budgets={budgets:?}");
    let (avm, mut a) = machine(seed, subject, log);
    let (bvm, mut b) = machine(seed, Subject::Mode(MachineJitMode::Off), log);
    let (mut ad, mut bd) = (Dev::default(), Dev::default());
    let mut next = TICK;
    let mut requested = false;
    let mut steps = 0u64;
    for call in 0.. {
        assert!(call < 400_000, "{what}: did not end");
        if steps >= next {
            requested = true;
            next += TICK;
        }
        assert_eq!(a.irq_ready(), b.irq_ready(), "{what} call {call}");
        if requested && b.irq_ready() {
            a.inject_irq(0x20);
            b.inject_irq(0x20);
            requested = false;
        }
        let options = StepOptions::default().with_stop_when_irq_ready(requested);
        let budget = budgets[call % budgets.len()];
        let ar = a
            .run_steps_with_devices(&avm, budget, options, Some(&mut ad))
            .unwrap();
        let br = b
            .run_steps_with_devices(&bvm, budget, options, Some(&mut bd))
            .unwrap();
        let at = format!(
            "{what} call {call} budget {budget} steps {steps} retired {} at {:x}:{:x}",
            b.retired_instructions(),
            b.cpu.cs,
            b.cpu.rip
        );
        assert_eq!(
            format!("{:?}", ar.stop()),
            format!("{:?}", br.stop()),
            "{at}"
        );
        assert_eq!(ar.steps(), br.steps(), "{at}");
        assert_eq!(a.retired_instructions(), b.retired_instructions(), "{at}");
        assert_eq!(live(&a.cpu), live(&b.cpu), "{at}");
        if let (Some(la), Some(lb)) = (a.delivery_log(), b.delivery_log()) {
            assert_eq!(format!("{la:?}"), format!("{lb:?}"), "{at}: log");
        }
        assert_eq!(ad.requests, bd.requests, "{at}: device transcripts");
        steps += ar.steps();
        match ar.into_stop() {
            StepStop::Exit(
                Exit::BudgetExhausted
                | Exit::Interrupted
                | Exit::Device(DeviceStop::Deadline { .. }),
            )
            | StepStop::IrqReady => {}
            StepStop::Exit(Exit::Device(DeviceStop::IntrReady)) => {
                for cpu in [&mut a, &mut b] {
                    cpu.inject_irq(0x20);
                    cpu.set_intr(false);
                }
            }
            StepStop::Exit(Exit::PortIo { port, .. }) => {
                a.complete_port_in(u64::from(port) ^ steps);
                b.complete_port_in(u64::from(port) ^ steps);
            }
            StepStop::Exit(Exit::MmioRead { addr, .. }) => {
                a.complete_mmio_read(addr ^ steps);
                b.complete_mmio_read(addr ^ steps);
            }
            StepStop::Exit(Exit::Hlt) => break,
            other => panic!("{at}: {other:?}"),
        }
    }
    for (start, end) in [(0, MMIO), (MMIO + 0x1000, SIZE)] {
        let mut am = vec![0; (end - start) as usize];
        let mut bm = vec![0; (end - start) as usize];
        avm.read_bytes(start, &mut am).unwrap();
        bvm.read_bytes(start, &mut bm).unwrap();
        assert!(am == bm, "{what}: RAM differs");
    }
    let c = a.machine_jit_counters_for_test();
    println!(
        "{what}: retired {}, compiled_retired {}, chained {}",
        a.retired_instructions(),
        c.compiled_retired,
        c.chained
    );
    c.compiled_retired
}

#[test]
fn random_flat_programs_that_leave_protected_mode_equal_the_interpreter() {
    for seed in 1..=8u64 {
        for log in [true, false] {
            for subject in [
                Subject::Mode(MachineJitMode::Forced),
                Subject::Background(2),
            ] {
                for budgets in [&[5000u64][..], &[10_000, 1, 997, 7, 97, 3, 64, 2][..]] {
                    let compiled = lockstep(seed * 7919, subject, log, budgets);
                    if subject == Subject::Mode(MachineJitMode::Forced) {
                        assert!(compiled > 0, "seed {seed}: nothing compiled");
                    }
                }
            }
        }
    }
}
