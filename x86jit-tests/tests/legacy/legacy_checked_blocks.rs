//! xj-to9.103: unpaged Checked states (big real mode, unpaged V86) lift
//! multi-instruction blocks under a reduced identity, and an IN or OUT that a
//! device served in process completes inside the block. Each program runs on
//! two machines with the same recording handler: the reference lifts one
//! instruction per block and hands every port transfer off
//! (`Vm::set_checked_blocks_for_test(false)`), the subject runs the blocks.
//! After every call the step result, the steps, the registers, the retired
//! count, the RAM and the device transcript (every request with its
//! positions) must agree.
//!
//! Sources: SDM Vol 3A §§12.9.1-12.9.2 and decision-20 (a real-mode reload
//! keeps the cached limit, "big real"); SDM Vol 3B §§23.2.1, 23.2.4
//! pp. 23-6-8 and 80386 PRM §§15.1-15.2 pp. 15-1-4 (V86 at CPL 3, 16-bit
//! defaults); SDM Vol 1 §20.5.2 pp. 20-4-5 and 80386 PRM §8.3.2 pp. 8-5-6
//! (V86 IN and OUT consult the TSS I/O permission bitmap, whatever IOPL).
use iced_x86::code_asm::{
    ah, al, ax, bl, bp, bx, byte_ptr, cr0, cx, di, ds, dword_ptr, dx, eax, ebp, ebx, ecx, edi, edx,
    es, esi, fs, ptr, si, word_ptr, CodeAssembler,
};
use iced_x86::{Code, Instruction};
use x86jit_core::{
    CpuModel, CpuState, DeviceContext, DeviceDeadline, DeviceError, DeviceIo, DeviceRange,
    DeviceRequest, DeviceResult, DeviceStop, ExceptionDelivery, Exit, PortDir, Prot, RegionKind,
    SegmentCache, StepOptions, StepStop, SystemSegment, Vcpu, Vm, VmConfig,
};

pub(super) const MODELS: [CpuModel; 2] = [CpuModel::I80386, CpuModel::I80486Dx];
pub(super) const MEMORY: u64 = 0x20_0000;
pub(super) const CODE_SEGMENT: u16 = 0x1000;
pub(super) const CODE: u64 = (CODE_SEGMENT as u64) << 4;
/// The device page (a Trap region), reached through FS = A000h.
pub(super) const MMIO: u64 = 0xa_0000;
const TSS: u64 = 0x3000;
const IO_MAP: u16 = 0x80;
/// The port whose Fallback ends a program.
pub(super) const END: u16 = 0x48;
const _: () = assert!(END == 0x48);
/// The ES values the mixed program rotates through.
const ROTATE: u16 = 0x9000;

/// The handler: ports 40h-43h are a PIT-like counter (OUT 43h latches a
/// count from the request's position, IN 40h returns its low byte, then its
/// high); 44h and 48h fall back; a write to 45h writes RAM every third time
/// (an effect, so the transfer is handed off) and the code byte at `patch`
/// every seventh; a read of 46h changes INTR every fifth time; a read of 47h
/// is a DeviceFault every fourth time; a write to 49h changes A20 every
/// third time and sets a deadline three instructions on every fourth; a
/// read of 4Ah raises NMI every fifth time and asks the host to stop every
/// seventh. MMIO reads return the address and position, writes are
/// accepted, and `MMIO + F0h` falls back.
#[derive(Default)]
pub(super) struct Recorder {
    pub(super) requests: Vec<DeviceRequest>,
    pub(super) latch: u16,
    pub(super) high: bool,
    pub(super) intr: bool,
    /// The code byte a write to port 45h patches (offset in CS).
    pub(super) patch: u64,
}

impl DeviceIo for Recorder {
    fn access(&mut self, request: &DeviceRequest, context: &mut DeviceContext<'_>) -> DeviceResult {
        self.requests.push(request.clone());
        let n = self
            .requests
            .iter()
            .filter(|r| (r.space, r.address) == (request.space, request.address))
            .count() as u64;
        let retired = request.position.retired_instructions;
        if request.space == x86jit_core::DeviceSpace::Mmio {
            return if request.address == MMIO + 0xf0 {
                DeviceResult::Fallback
            } else {
                DeviceResult::Handled(request.address ^ retired)
            };
        }
        match request.address {
            0x43 => {
                self.latch = 0xffff - (retired / 4) as u16;
                self.high = false;
                DeviceResult::Handled(0)
            }
            0x40 => {
                let byte = if self.high {
                    self.latch >> 8
                } else {
                    self.latch & 0xff
                };
                self.high = !self.high;
                DeviceResult::Handled(u64::from(byte))
            }
            0x44 | 0x48 => DeviceResult::Fallback,
            0x45 => {
                if n.is_multiple_of(3) {
                    context
                        .write_ram(0x8000 + (n % 8) * 4, &(retired as u32).to_le_bytes())
                        .unwrap();
                }
                if n.is_multiple_of(7) && self.patch != 0 {
                    context
                        .write_ram(CODE + self.patch, &[n as u8 & 0x3f])
                        .unwrap();
                }
                DeviceResult::Handled(0)
            }
            0x46 => {
                if n.is_multiple_of(5) {
                    self.intr = !self.intr;
                    context.set_intr(self.intr);
                }
                DeviceResult::Handled(n)
            }
            0x47 if n % 4 == 1 => DeviceResult::DeviceFault(DeviceError::new(7)),
            // The A20 gate through a port, as a board's keyboard controller
            // or port 92h answers firmware, and a deadline.
            0x49 => {
                if n.is_multiple_of(3) {
                    context.set_a20_enabled(n % 2 == 1);
                }
                if n % 4 == 1 {
                    context
                        .set_deadline(DeviceDeadline::RetiredInstructions(retired + 3))
                        .unwrap();
                }
                DeviceResult::Handled(0)
            }
            0x4a => {
                if n % 5 == 2 {
                    context.assert_nmi();
                }
                if n % 7 == 3 {
                    context.request_host_stop();
                }
                DeviceResult::Handled(n)
            }
            port => DeviceResult::Handled(port ^ retired),
        }
    }
}

pub(super) fn assemble(at: u64, build: impl FnOnce(&mut CodeAssembler)) -> Vec<u8> {
    let mut a = CodeAssembler::new(16).unwrap();
    build(&mut a);
    a.assemble(at).unwrap()
}

const WAIT: u64 = 0x100;
const TIMER: u64 = 0x200;
const MIXED: u64 = 0x300;

/// The firmware-style timer read in a udelay-style busy wait: `loops` waits
/// of `DELTA` ticks, each calling the timer routine (OUT 43h, IN 40h twice,
/// ES reloaded twice, RETD) until the deadline passes.
pub(super) fn timer_program(v86: bool) -> Vec<(u64, Vec<u8>)> {
    let segment = if v86 { 0x9000u32 } else { 0 };
    let at = |offset: u32| {
        if v86 {
            dword_ptr(offset).es()
        } else {
            dword_ptr(ecx + offset).es()
        }
    };
    let (last, ticks) = if v86 {
        (0x10, 0x14)
    } else {
        (0x10_0000, 0x10_0004)
    };
    let main = assemble(0, |a| {
        let mut top = a.create_label();
        a.set_label(&mut top).unwrap();
        a.call(WAIT).unwrap();
        a.dec(edi).unwrap();
        a.jne(top).unwrap();
        a.out(END as u32, al).unwrap();
    });
    let wait = assemble(WAIT, |a| {
        let mut spin = a.create_label();
        let mut done = a.create_label();
        let mut check = a.create_label();
        a.add_instruction(Instruction::with_branch(Code::Call_rel32_32, TIMER).unwrap())
            .unwrap();
        a.mov(esi, eax).unwrap();
        a.add(esi, 60).unwrap();
        a.set_label(&mut spin).unwrap();
        a.call(check).unwrap();
        a.test(al, al).unwrap();
        a.jne(done).unwrap();
        a.pause().unwrap();
        a.jmp(spin).unwrap();
        a.set_label(&mut done).unwrap();
        a.ret().unwrap();
        a.set_label(&mut check).unwrap();
        a.add_instruction(Instruction::with_branch(Code::Call_rel32_32, TIMER).unwrap())
            .unwrap();
        a.sub(eax, esi).unwrap();
        a.test(eax, eax).unwrap();
        a.setg(al).unwrap();
        a.ret().unwrap();
    });
    let timer = assemble(TIMER, |a| {
        let mut skip = a.create_label();
        a.push(ebx).unwrap();
        a.mov(al, 0).unwrap();
        a.out(0x43, al).unwrap();
        a.in_(al, 0x40).unwrap();
        a.movzx(ebx, al).unwrap();
        a.in_(al, 0x40).unwrap();
        a.mov(ecx, segment).unwrap();
        a.mov(es, cx).unwrap();
        a.mov(edx, at(last)).unwrap();
        a.shl(eax, 8).unwrap();
        a.or(eax, ebx).unwrap();
        a.movzx(eax, ax).unwrap();
        a.mov(at(last), eax).unwrap();
        a.neg(eax).unwrap();
        a.add(eax, edx).unwrap();
        a.movzx(eax, ax).unwrap();
        a.cmp(eax, 0x8000).unwrap();
        a.jae(skip).unwrap();
        a.add(at(ticks), eax).unwrap();
        a.set_label(&mut skip).unwrap();
        a.mov(es, cx).unwrap();
        a.mov(eax, at(ticks)).unwrap();
        a.pop(ebx).unwrap();
        a.add_instruction(Instruction::with(Code::Retnd)).unwrap();
    });
    vec![(0, main), (WAIT, wait), (TIMER, timer)]
}

/// Port and MMIO transfers of every outcome between ordinary instructions:
/// served (both directions, imm8 and DX forms, 8/16/32 bits), Fallback, a
/// DeviceFault, effects (a RAM write, a code write into the running block,
/// an INTR change), MMIO reads and writes, ES reloaded with rotating values,
/// a store into an immediate later in the same block, and STI/CLI windows.
/// Returns the program and the offset of the patched `ADD EBP, imm8`.
pub(super) fn mixed_program() -> (Vec<(u64, Vec<u8>)>, u64) {
    let main = assemble(0, |a| {
        let mut top = a.create_label();
        a.set_label(&mut top).unwrap();
        a.call(MIXED).unwrap();
        a.dec(edi).unwrap();
        a.jne(top).unwrap();
        a.out(END as u32, al).unwrap();
    });
    let mut a = CodeAssembler::new(16).unwrap();
    let mut patch = a.create_label();
    a.mov(al, 0).unwrap();
    a.out(0x43, al).unwrap();
    a.in_(al, 0x40).unwrap();
    a.mov(ah, al).unwrap();
    a.in_(al, 0x40).unwrap();
    a.add(ebx, eax).unwrap();
    // ES rotates through four values from ROTATE.
    a.mov(cx, di).unwrap();
    a.and(cx, 3).unwrap();
    a.add(cx, ROTATE as u32).unwrap();
    a.mov(es, cx).unwrap();
    a.mov(word_ptr(0x20).es(), bx).unwrap();
    a.mov(dx, 0x45).unwrap();
    a.out(dx, eax).unwrap();
    a.in_(ax, 0x46).unwrap();
    a.add(esi, eax).unwrap();
    // Denied by the V86 bitmap after earlier instructions of the block.
    a.inc(bp).unwrap();
    a.in_(al, 0x4b).unwrap();
    a.add(esi, eax).unwrap();
    // The IVT round trip in real mode; #GP in V86.
    a.int(0x21).unwrap();
    a.mov(cx, (MMIO >> 4) as u32).unwrap();
    a.mov(fs, cx).unwrap();
    a.mov(eax, dword_ptr(0x10).fs()).unwrap();
    a.add(ebx, eax).unwrap();
    a.mov(dword_ptr(0x14).fs(), ebx).unwrap();
    a.in_(eax, 0x47).unwrap();
    a.xor(esi, eax).unwrap();
    a.in_(al, 0x44).unwrap();
    a.add(bl, al).unwrap();
    a.mov(dword_ptr(0xf0).fs(), ebx).unwrap();
    a.sti().unwrap();
    a.nop().unwrap();
    a.cli().unwrap();
    a.out(0x41, al).unwrap();
    a.and(bl, 0x3f).unwrap();
    // Patch the immediate of the ADD below, in this block.
    a.mov(byte_ptr(0).cs(), bl).unwrap();
    a.set_label(&mut patch).unwrap();
    a.add(ebp, 0x11).unwrap();
    a.inc(ebp).unwrap();
    a.ret().unwrap();
    let result = a
        .assemble_options(
            MIXED,
            iced_x86::BlockEncoderOptions::RETURN_NEW_INSTRUCTION_OFFSETS,
        )
        .unwrap();
    let at = result.label_ip(&patch).unwrap();
    let mut body = result.inner.code_buffer;
    // The store's disp16 is its instruction's last two bytes: point it at
    // the ADD's immediate (66 83 C5 ib).
    let store = (at - MIXED) as usize;
    assert_eq!(body[store..store + 3], [0x66, 0x83, 0xc5], "ADD EBP, imm8");
    body[store - 2..store].copy_from_slice(&((at + 3) as u16).to_le_bytes());
    (vec![(0, main), (MIXED, body)], at + 3)
}

/// The state a program runs in.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Env {
    /// Big real mode: DS, ES, FS and GS keep 4 GiB limits.
    BigReal,
    /// Unpaged V86 at this IOPL, the TSS bitmap permitting every port but
    /// 4Bh; the IDT limit is zero, so INT n is #GP(n*8+2).
    V86 { iopl: u8 },
    /// 80286 real mode after a LOADALL-style load: DS's cache base is not
    /// its selector times 16 (I286 PRM App. B LOADALL).
    Real286,
    /// 16-bit protected mode at CPL 3 and IOPL 0, Checked because GS holds
    /// a not-present cache; the TSS bitmap permits every port but 4Bh, the
    /// IDT limit is zero.
    Protected,
}

/// The IVT entries of INT 21h and NMI: `INC BP; IRET` at CS:700h and CS:710h.
const INT21: u64 = 0x700;
const NMI_HANDLER: u64 = 0x710;
/// The GDT: 8 a 16-bit code segment at `CODE`, 10h a 4 GiB data segment,
/// 1Bh a DPL-3 code segment at `CODE`, 23h DPL-3 data at 2000h, 2Bh DPL-3
/// data at `MMIO`.
const GDT: u64 = 0x500;

fn descriptor(vm: &Vm, selector: u64, base: u32, limit: u32, access: u8, granular: bool) {
    let (limit, flags) = if granular {
        (limit >> 12, 0x80u8)
    } else {
        (limit, 0)
    };
    let bytes = [
        limit as u8,
        (limit >> 8) as u8,
        base as u8,
        (base >> 8) as u8,
        (base >> 16) as u8,
        access,
        flags | ((limit >> 16) as u8 & 0xf),
        (base >> 24) as u8,
    ];
    vm.write_bytes(GDT + (selector & !7), &bytes).unwrap();
}

/// A Machine with the program at CS:0 (CS = 1000h, or the selector 1Bh at
/// the same base) and EDI = `loops`.
fn machine(
    model: CpuModel,
    env: Env,
    program: &[(u64, Vec<u8>)],
    loops: u32,
    blocks: bool,
) -> (Vm, Vcpu) {
    machine_on(
        Vm::new(VmConfig::flat(MEMORY)),
        model,
        env,
        program,
        loops,
        blocks,
    )
}

/// [`machine`] on `vm`, a flat VM of `MEMORY` bytes with nothing mapped
/// (decision-34 J5e's witnesses pass one with the JIT backend).
pub(super) fn machine_on(
    mut vm: Vm,
    model: CpuModel,
    env: Env,
    program: &[(u64, Vec<u8>)],
    loops: u32,
    blocks: bool,
) -> (Vm, Vcpu) {
    vm.set_cpu_model(model);
    vm.set_exception_delivery(ExceptionDelivery::Outward);
    vm.set_checked_blocks_for_test(blocks);
    vm.map(0, MMIO as usize, Prot::RWX, RegionKind::Ram)
        .unwrap();
    vm.map(MMIO, 0x1000, Prot::RW, RegionKind::Trap).unwrap();
    vm.map(
        MMIO + 0x1000,
        (MEMORY - MMIO - 0x1000) as usize,
        Prot::RWX,
        RegionKind::Ram,
    )
    .unwrap();
    vm.register_device_range(DeviceRange::Ports(0x40..0x4c))
        .unwrap();
    vm.register_device_range(DeviceRange::Mmio(MMIO..MMIO + 0x100))
        .unwrap();
    for (offset, bytes) in program {
        vm.write_bytes(CODE + offset, bytes).unwrap();
    }
    // Real-mode IVT entries (SDM Vol 3B §23.1.4) and their handlers.
    for (vector, handler) in [(0x21u64, INT21), (2, NMI_HANDLER)] {
        vm.write_bytes(vector * 4, &(handler as u16).to_le_bytes())
            .unwrap();
        vm.write_bytes(vector * 4 + 2, &CODE_SEGMENT.to_le_bytes())
            .unwrap();
        vm.write_bytes(CODE + handler, &[0x45, 0xcf]).unwrap();
    }
    descriptor(&vm, 0x08, CODE as u32, 0xffff, 0x9b, false);
    descriptor(&vm, 0x10, 0, u32::MAX, 0x93, true);
    descriptor(&vm, 0x1b, CODE as u32, 0xffff, 0xfb, false);
    descriptor(&vm, 0x23, 0x2000, 0xffff, 0xf3, false);
    descriptor(&vm, 0x2b, MMIO as u32, 0xfff, 0xf3, false);
    let mut cpu = vm.new_vcpu();
    let data = if matches!(env, Env::V86 { .. }) {
        0x9000
    } else {
        0
    };
    cpu.cpu = CpuState::legacy_real_entry([CODE_SEGMENT, data, data, 0x2000, 0, 0]);
    cpu.cpu.legacy.gdtr.base = GDT as u32;
    cpu.cpu.legacy.gdtr.limit = 0x2f;
    cpu.cpu.gpr[4] = 0xfff0;
    cpu.cpu.gpr[7] = u64::from(loops);
    let tss = |cpu: &mut Vcpu| {
        cpu.cpu.legacy.tr = SystemSegment {
            selector: 0x28,
            cache: SegmentCache {
                base: TSS as u32,
                limit: u32::from(IO_MAP) + 0x2000,
                attributes: 0x8b,
                ..Default::default()
            },
            ..Default::default()
        };
        vm.write_bytes(TSS + 0x66, &IO_MAP.to_le_bytes()).unwrap();
        // Port 4Bh is denied (SDM Vol 1 §20.5.2 pp. 20-4-5).
        vm.write_bytes(TSS + u64::from(IO_MAP) + 9, &[1 << 3])
            .unwrap();
        vm.write_bytes(TSS + u64::from(IO_MAP) + 0x2000, &[0xff])
            .unwrap();
        cpu.cpu.legacy.idtr.limit = 0;
    };
    match env {
        Env::V86 { iopl } => {
            cpu.cpu.legacy.cr0 = 1;
            cpu.cpu.legacy.cpl = 3;
            cpu.cpu.rflags_system |= (1 << 17) | (u64::from(iopl) << 12);
            tss(&mut cpu);
        }
        Env::BigReal => {
            for cache in &mut cpu.cpu.legacy.segments[1..] {
                if cache.attributes & 8 == 0 && cache.limit == 0xffff {
                    cache.limit = u32::MAX;
                    cache.attributes |= 0x8000;
                }
            }
            // SS keeps its 64 KiB limit.
            cpu.cpu.legacy.segments[3].limit = 0xffff;
            cpu.cpu.legacy.segments[3].attributes &= !0x8000;
        }
        Env::Real286 => {
            cpu.cpu.legacy.segments[1].base = 0x5_0000;
        }
        Env::Protected => {
            cpu.cpu.legacy.cr0 = 1;
            cpu.cpu.legacy.cpl = 3;
            cpu.cpu.cs = 0x1b;
            cpu.cpu.legacy.segments[0].attributes = 0xfb;
            (cpu.cpu.ds, cpu.cpu.es, cpu.cpu.ss) = (0x23, 0x23, 0x23);
            for i in 1..4 {
                cpu.cpu.legacy.segments[i] = SegmentCache {
                    base: 0x2000,
                    limit: 0xffff,
                    attributes: 0xf3,
                    ..Default::default()
                };
            }
            // GS: a not-present cache, which keeps the state Checked.
            cpu.cpu.legacy.segments[5] = SegmentCache::default();
            tss(&mut cpu);
        }
    }
    (vm, cpu)
}

/// The registers without the retry ledger's dead entries.
pub(super) fn live(cpu: &CpuState) -> String {
    let mut cpu = cpu.clone();
    cpu.mmio_parts[usize::from(cpu.mmio_parts_len)..].fill((0, 0));
    format!("{cpu:?}")
}

/// Turns (dispatcher blocks) the calling thread ran since the last call.
fn turns() -> u64 {
    Vcpu::take_machine_counters_for_test()[0]
}

/// What a lockstep run met: the stops by kind, the device requests by port,
/// the retired instructions and the final BP (the INT 21h and NMI handlers
/// count in it).
#[derive(Default, Debug)]
struct Seen {
    stops: std::collections::BTreeMap<String, u64>,
    ports: std::collections::BTreeMap<u64, u64>,
    retired: u64,
    bp: u64,
}

thread_local! {
    static SEEN: std::cell::RefCell<Seen> = std::cell::RefCell::default();
}

/// Run the reference and the subject in lockstep with these budgets until
/// the program's final OUT; returns the turns each took. `SEEN` records what
/// the run met.
fn lockstep(
    model: CpuModel,
    env: Env,
    (program, patch): (&[(u64, Vec<u8>)], u64),
    loops: u32,
    budgets: &mut dyn FnMut(usize) -> u64,
    what: &str,
) -> (u64, u64) {
    let (bvm, mut b) = machine(model, env, program, loops, false);
    let (avm, mut a) = machine(model, env, program, loops, true);
    let recorder = || Recorder {
        patch,
        ..Recorder::default()
    };
    let (mut subject, mut reference) = (recorder(), recorder());
    let (mut aturns, mut bturns) = (0, 0);
    turns();
    for call in 0..1_000_000 {
        let budget = budgets(call);
        let what = format!("{what} call {call} budget {budget}");
        let ar = a
            .run_steps_with_devices(&avm, budget, StepOptions::default(), Some(&mut subject))
            .unwrap();
        aturns += turns();
        let br = b
            .run_steps_with_devices(&bvm, budget, StepOptions::default(), Some(&mut reference))
            .unwrap();
        bturns += turns();
        assert_eq!(
            format!("{:?}", ar.stop()),
            format!("{:?}", br.stop()),
            "{what}"
        );
        assert_eq!(ar.steps(), br.steps(), "{what}");
        assert_eq!(live(&a.cpu), live(&b.cpu), "{what}");
        assert_eq!(a.retired_instructions(), b.retired_instructions(), "{what}");
        assert!(
            subject.requests == reference.requests,
            "{what}: device transcripts differ at {:?}",
            subject
                .requests
                .iter()
                .zip(&reference.requests)
                .find(|(x, y)| x != y)
                .or_else(|| {
                    let n = subject.requests.len().min(reference.requests.len());
                    subject.requests.get(n).zip(reference.requests.get(n))
                })
        );
        if call % 64 == 0 {
            let mut am = vec![0; MMIO as usize];
            let mut bm = vec![0; MMIO as usize];
            avm.read_bytes(0, &mut am).unwrap();
            bvm.read_bytes(0, &mut bm).unwrap();
            assert!(am == bm, "{what}: RAM differs");
        }
        let stop = ar.into_stop();
        SEEN.with(|seen| {
            let mut seen = seen.borrow_mut();
            let kind = format!("{stop:?}");
            let kind = kind
                .split([' ', '(', '{'])
                .take(3)
                .collect::<Vec<_>>()
                .join(" ");
            *seen.stops.entry(kind).or_default() += 1;
        });
        match stop {
            StepStop::Exit(Exit::BudgetExhausted) => {}
            StepStop::Exit(Exit::PortIo { port: END, .. }) => {
                let mut am = vec![0; (MEMORY - MMIO - 0x1000) as usize];
                let mut bm = am.clone();
                avm.read_bytes(MMIO + 0x1000, &mut am).unwrap();
                bvm.read_bytes(MMIO + 0x1000, &mut bm).unwrap();
                assert!(am == bm, "{what}: high RAM differs");
                SEEN.with(|seen| {
                    let mut seen = seen.borrow_mut();
                    for r in &subject.requests {
                        *seen.ports.entry(r.address).or_default() += 1;
                    }
                    seen.retired = a.retired_instructions();
                    seen.bp = a.cpu.gpr[5] & 0xffff;
                });
                return (aturns, bturns);
            }
            StepStop::Exit(Exit::PortIo { port, dir, .. }) => {
                assert_eq!(port, 0x44, "{what}");
                if dir == PortDir::In {
                    let value = a.retired_instructions() ^ 0x3c;
                    a.complete_port_in(value);
                    b.complete_port_in(value);
                }
            }
            StepStop::Exit(Exit::MmioRead { addr, .. }) => {
                a.complete_mmio_read(addr ^ 0x77);
                b.complete_mmio_read(addr ^ 0x77);
            }
            StepStop::Exit(Exit::MmioWrite { .. }) => {
                a.complete_mmio_write();
                b.complete_mmio_write();
            }
            StepStop::Exit(Exit::Device(DeviceStop::IntrReady)) => {
                subject.intr = false;
                reference.intr = false;
                a.set_intr(false);
                b.set_intr(false);
            }
            StepStop::Exit(Exit::Device(DeviceStop::Fault { .. })) => {
                let value = a.retired_instructions() ^ 0x5a5a;
                assert!(a.complete_device_fault(value), "{what}");
                assert!(b.complete_device_fault(value), "{what}");
            }
            // The deadline and the host stop the handler asked for.
            StepStop::Exit(Exit::Device(DeviceStop::Deadline { .. }) | Exit::Interrupted) => {}
            // A V86 or protected #GP the monitor emulates: IN reads FFh, the
            // rest is skipped.
            StepStop::Exit(Exit::Exception { vector: 13, .. }) => {
                let linear = u64::from(a.cpu.legacy.segments[0].base) + a.cpu.rip;
                let mut opcode = [0];
                avm.read_bytes(linear, &mut opcode).unwrap();
                let len = match opcode[0] {
                    0xe4 => 2,
                    0xcd => 2,
                    0xfa | 0xfb | 0x9c | 0x9d => 1,
                    other => panic!("{what}: #GP at {other:#x}"),
                };
                for cpu in [&mut a, &mut b] {
                    if opcode[0] == 0xe4 {
                        cpu.cpu.gpr[0] |= 0xff;
                    }
                    cpu.cpu.rip += len;
                }
            }
            other => panic!("{what}: {other:?}"),
        }
    }
    panic!("{what}: the program did not end");
}

pub(super) const BUDGETS: [u64; 8] = [1, 2, 3, 7, 13, 64, 997, 100_000];

/// A mixed schedule: every budget of `BUDGETS` in turn, rotated by `seed`.
pub(super) fn schedule(seed: usize) -> impl FnMut(usize) -> u64 {
    move |call| BUDGETS[(call * 5 + seed) % BUDGETS.len()]
}

#[test]
fn checked_timer_loop_matches_the_one_instruction_lift() {
    for model in MODELS {
        for v86 in [false, true] {
            let env = if v86 {
                Env::V86 { iopl: 3 }
            } else {
                Env::BigReal
            };
            let program = timer_program(v86);
            let program = (&program[..], 0);
            for budget in BUDGETS {
                let what = format!("timer {model:?} v86 {v86} budget {budget}");
                let loops = if budget < 64 { 3 } else { 40 };
                let (a, b) = lockstep(model, env, program, loops, &mut |_| budget, &what);
                if budget == 100_000 {
                    // The routine's three ports stay inside its blocks: the
                    // subject takes about a fifth of the reference's turns.
                    assert!(a * 3 < b, "{what}: {a} turns against {b}");
                }
            }
            let what = format!("timer {model:?} v86 {v86} mixed");
            lockstep(model, env, program, 20, &mut schedule(3), &what);
        }
    }
}

#[test]
fn checked_device_outcomes_match_the_one_instruction_lift() {
    for model in MODELS {
        // V86 at IOPL 0: STI, CLI and INT 21h are #GP, as is the denied IN.
        for env in [Env::BigReal, Env::V86 { iopl: 3 }, Env::V86 { iopl: 0 }] {
            let (program, patch) = mixed_program();
            let program = (&program[..], patch);
            for budget in BUDGETS {
                let what = format!("mixed {model:?} {env:?} budget {budget}");
                let loops = if budget < 64 { 12 } else { 60 };
                let (a, b) = lockstep(model, env, program, loops, &mut |_| budget, &what);
                if budget == 100_000 {
                    assert!(a < b, "{what}: {a} turns against {b}");
                }
            }
            for seed in 0..3 {
                let what = format!("mixed {model:?} {env:?} schedule {seed}");
                lockstep(model, env, program, 30, &mut schedule(seed), &what);
            }
        }
    }
}

/// A firmware's unreal-mode entry and device traffic, in big real mode, each
/// iteration: CR0.PE set, a far JMP to a 16-bit code segment, FS loaded with
/// a 4 GiB data descriptor, PE cleared, a far JMP back (SDM Vol 3A
/// §§12.9.1-12.9.2); SMSW and LMSW; an INT 21h and IRET round trip through
/// the IVT; the PIT-like reads; the A20 and deadline port 49h; the NMI and
/// host-stop port 4Ah; and a load through FS above 1 MiB, which A20 decides.
pub(super) fn firmware_program() -> Vec<(u64, Vec<u8>)> {
    const BODY: u64 = 0x400;
    let main = assemble(0, |a| {
        let mut top = a.create_label();
        a.set_label(&mut top).unwrap();
        a.call(BODY).unwrap();
        a.dec(edi).unwrap();
        a.jne(top).unwrap();
        a.out(END as u32, al).unwrap();
    });
    let mut a = CodeAssembler::new(16).unwrap();
    a.mov(eax, cr0).unwrap();
    a.or(al, 1).unwrap();
    a.mov(cr0, eax).unwrap();
    // JMP FAR 0008h:pm, patched below.
    a.db(&[0xea, 0, 0, 0x08, 0]).unwrap();
    a.mov(ax, 0x10).unwrap();
    a.mov(fs, ax).unwrap();
    a.mov(eax, cr0).unwrap();
    a.and(al, 0xfe).unwrap();
    a.mov(cr0, eax).unwrap();
    // JMP FAR 1000h:rm, patched below.
    a.db(&[0xea, 0, 0, 0x00, 0x10]).unwrap();
    a.smsw(ax).unwrap();
    a.lmsw(ax).unwrap();
    a.int(0x21).unwrap();
    a.mov(al, 0).unwrap();
    a.out(0x43, al).unwrap();
    a.in_(al, 0x40).unwrap();
    a.mov(ah, al).unwrap();
    a.in_(al, 0x40).unwrap();
    a.out(0x49, al).unwrap();
    a.in_(al, 0x4a).unwrap();
    a.mov(ebx, dword_ptr(esi).fs()).unwrap();
    a.add(edx, ebx).unwrap();
    a.add(edx, eax).unwrap();
    a.ret().unwrap();
    let mut body = a.assemble(BODY).unwrap();
    // Patch the two far JMPs' offsets: each targets the byte after itself.
    let mut at = 0;
    for _ in 0..2 {
        at += body[at..].iter().position(|&b| b == 0xea).unwrap();
        let target = BODY + at as u64 + 5;
        body[at + 1..at + 3].copy_from_slice(&(target as u16).to_le_bytes());
        at += 5;
    }
    vec![(0, main), (BODY, body)]
}

/// The 80286 in real mode with a LOADALL-style DS (`Env::Real286`): ports,
/// ES reloaded with rotating values, loads through DS, effects, Fallback and
/// an INT 21h and IRET round trip, in 16-bit code.
pub(super) fn real286_program() -> Vec<(u64, Vec<u8>)> {
    let main = assemble(0, |a| {
        let mut top = a.create_label();
        a.set_label(&mut top).unwrap();
        a.mov(al, 0).unwrap();
        a.out(0x43, al).unwrap();
        a.in_(al, 0x40).unwrap();
        a.mov(ah, al).unwrap();
        a.in_(al, 0x40).unwrap();
        a.add(bx, ax).unwrap();
        a.mov(cx, di).unwrap();
        a.and(cx, 3).unwrap();
        a.add(cx, ROTATE as u32).unwrap();
        a.mov(es, cx).unwrap();
        a.mov(word_ptr(0x20).es(), bx).unwrap();
        a.mov(ax, word_ptr(0x10)).unwrap();
        a.add(si, ax).unwrap();
        a.mov(dx, 0x45).unwrap();
        a.out(dx, al).unwrap();
        a.in_(ax, 0x46).unwrap();
        a.in_(al, 0x44).unwrap();
        a.int(0x21).unwrap();
        a.dec(di).unwrap();
        a.jne(top).unwrap();
        a.out(END as u32, al).unwrap();
    });
    vec![(0, main)]
}

/// 16-bit protected code at CPL 3 with IOPL 0 (`Env::Protected`): ports the
/// TSS bitmap permits, ES and FS loaded from the GDT inside the block, MMIO
/// through FS, a denied IN, CLI and INT 21h (each #GP) after committed
/// instructions of their block, an effect port and a Fallback.
pub(super) fn protected_program() -> Vec<(u64, Vec<u8>)> {
    let main = assemble(0, |a| {
        let mut top = a.create_label();
        a.set_label(&mut top).unwrap();
        a.mov(al, 0).unwrap();
        a.out(0x43, al).unwrap();
        a.in_(al, 0x40).unwrap();
        a.mov(ah, al).unwrap();
        a.in_(al, 0x40).unwrap();
        a.add(bx, ax).unwrap();
        a.mov(cx, 0x23).unwrap();
        a.mov(es, cx).unwrap();
        a.mov(word_ptr(0x20).es(), bx).unwrap();
        a.mov(cx, 0x2b).unwrap();
        a.mov(fs, cx).unwrap();
        a.mov(ax, word_ptr(0x10).fs()).unwrap();
        a.mov(word_ptr(0x14).fs(), bx).unwrap();
        a.add(si, ax).unwrap();
        a.inc(bp).unwrap();
        a.in_(al, 0x4b).unwrap();
        a.inc(bp).unwrap();
        a.cli().unwrap();
        a.inc(bp).unwrap();
        a.int(0x21).unwrap();
        a.mov(dx, 0x45).unwrap();
        a.out(dx, al).unwrap();
        a.in_(al, 0x44).unwrap();
        a.dec(di).unwrap();
        a.jne(top).unwrap();
        a.out(END as u32, al).unwrap();
    });
    vec![(0, main)]
}

/// Every budget and a mixed schedule of one program in one state; what the
/// runs met, summed.
fn lockstep_all(model: CpuModel, env: Env, program: &[(u64, Vec<u8>)], name: &str) -> Seen {
    let mut all = Seen::default();
    let mut add = || {
        let seen = SEEN.with(|seen| std::mem::take(&mut *seen.borrow_mut()));
        for (k, v) in seen.stops {
            *all.stops.entry(k).or_default() += v;
        }
        for (k, v) in seen.ports {
            *all.ports.entry(k).or_default() += v;
        }
        all.retired += seen.retired;
        all.bp += seen.bp;
    };
    SEEN.with(|seen| std::mem::take(&mut *seen.borrow_mut()));
    for budget in BUDGETS {
        let what = format!("{name} {model:?} {env:?} budget {budget}");
        let loops = if budget < 64 { 8 } else { 40 };
        let (a, b) = lockstep(model, env, (program, 0), loops, &mut |_| budget, &what);
        if budget == 100_000 {
            assert!(a < b, "{what}: {a} turns against {b}");
        }
        add();
    }
    for seed in 0..2 {
        let what = format!("{name} {model:?} {env:?} schedule {seed}");
        lockstep(model, env, (program, 0), 20, &mut schedule(seed), &what);
        add();
    }
    all
}

#[test]
fn checked_firmware_mode_switches_and_device_effects_match_the_one_instruction_lift() {
    let program = firmware_program();
    for model in MODELS {
        let seen = lockstep_all(model, Env::BigReal, &program, "firmware");
        // Deadlines and host stops were met, and NMIs taken through the IVT
        // (BP counts INT 21h, once an iteration, and the NMIs).
        assert!(seen.stops.contains_key("Exit Device Deadline"), "{seen:?}");
        assert!(seen.stops.contains_key("Exit Interrupted)"), "{seen:?}");
        assert!(seen.bp > seen.ports[&0x49], "{seen:?}");
    }
}

#[test]
fn checked_loadall_style_80286_state_matches_the_one_instruction_lift() {
    let seen = lockstep_all(CpuModel::I80286, Env::Real286, &real286_program(), "286");
    // One INT 21h round trip an iteration (one write to port 45h).
    assert_eq!(seen.bp, seen.ports[&0x45], "{seen:?}");
}

#[test]
fn checked_protected_state_above_iopl_matches_the_one_instruction_lift() {
    let program = protected_program();
    for model in MODELS {
        let seen = lockstep_all(model, Env::Protected, &program, "protected");
        // The denied IN, CLI and INT 21h: three #GP an iteration.
        assert_eq!(
            seen.stops["Exit Exception "],
            3 * seen.ports[&0x45],
            "{seen:?}"
        );
    }
}

/// One identity witness: `code` lifted under state `a` and then run under
/// state `b` must do what a vCPU that only ever ran `b` does; `shared` says
/// whether `b` keeps `a`'s identity (no lift) or names another (lifts).
struct IdentityCase {
    name: &'static str,
    v86: bool,
    code: fn(&mut CodeAssembler),
    budget: u64,
    a: fn(&mut CpuState),
    b: fn(&mut CpuState),
    shared: bool,
}

fn env(v86: bool) -> Env {
    if v86 {
        Env::V86 { iopl: 3 }
    } else {
        Env::BigReal
    }
}

fn identity_run(
    case: &IdentityCase,
    model: CpuModel,
    state: fn(&mut CpuState),
    cpu: &mut Vcpu,
    vm: &Vm,
) -> (String, u64) {
    let initial = machine(model, env(case.v86), &[], 0, true).1.cpu;
    cpu.cpu = initial;
    cpu.cpu.rip = MIXED;
    state(&mut cpu.cpu);
    let run = cpu
        .run_steps(vm, case.budget, StepOptions::default())
        .unwrap();
    (format!("{:?}", run.stop()), run.steps())
}

// xj-to9.103: the unpaged Checked identity names the model, CR0.PE, AM and
// PG, the CPL, A20, the reset-fetch and NEC state, EFLAGS.VM, the CS cache
// and SS.B, the inputs of a Checked lift; every other field is read live
// where an instruction uses it. Each case lifts under state A and runs
// under state B: the data caches and selectors (live `Address` checks of the
// live cache, `legacy::access` and `legacy::virtual8086_access`; MOV r,Sreg),
// IDTR for a real-mode INT (SDM Vol 3B §23.1.4), GDTR and IDTR read by
// SGDT and SIDT, the V86 I/O permission bitmap through TR (SDM Vol 1 §20.5.2
// pp. 20-4-5) and IOPL for a V86 CLI (SDM Vol 3B §23.2.7 p. 23-10) share
// the identity and must reuse the proof; A20, the CS limit, SS.B and CS.D
// split it.
#[test]
fn a_checked_identity_reuses_its_proofs_exactly() {
    fn put(cpu: &mut CpuState, segment: usize, selector: u16, base: u32, limit: u32) {
        match segment {
            1 => cpu.ds = selector,
            2 => cpu.es = selector,
            3 => cpu.ss = selector,
            _ => unreachable!(),
        }
        cpu.legacy.segments[segment].base = base;
        cpu.legacy.segments[segment].limit = limit;
    }
    let cases = [
        IdentityCase {
            name: "data caches and selectors",
            v86: false,
            // MOV EAX,[EBX]; MOV ECX,ES:[EBX+4]; PUSH EAX; POP EDX;
            // MOV SI,DS; MOV DI,ES; JMP $.
            code: |a| {
                a.mov(eax, dword_ptr(ebx)).unwrap();
                a.mov(ecx, dword_ptr(ebx + 4).es()).unwrap();
                a.push(eax).unwrap();
                a.pop(edx).unwrap();
                a.mov(si, ds).unwrap();
                a.mov(di, es).unwrap();
            },
            budget: 6,
            a: |c| c.gpr[3] = 0x1_2000,
            b: |c| {
                c.gpr[3] = 0x1_2000;
                put(c, 1, 0x300, 0x3000, u32::MAX);
                // ES now has a 64 KiB limit: the ES operand faults.
                put(c, 2, 0x400, 0x4000, 0xffff);
            },
            shared: true,
        },
        IdentityCase {
            name: "INT through IDTR, SIDT and SGDT",
            v86: false,
            // SIDT [100h]; SGDT [108h]; INT 30h.
            code: |a| {
                a.sidt(ptr(0x100u32)).unwrap();
                a.sgdt(ptr(0x108u32)).unwrap();
                a.int(0x30).unwrap();
            },
            budget: 3,
            a: |_| {},
            b: |c| {
                c.legacy.idtr.base = 0x800;
                c.legacy.gdtr = x86jit_core::TableRegister {
                    base: 0x1234,
                    limit: 0x57,
                    reserved: 0,
                };
            },
            shared: true,
        },
        IdentityCase {
            name: "V86 IN through TR",
            v86: true,
            code: |a| {
                a.inc(ebx).unwrap();
                a.in_(al, 0x44).unwrap();
                a.inc(ebx).unwrap();
            },
            budget: 3,
            a: |_| {},
            // A TSS whose bitmap denies every port.
            b: |c| c.legacy.tr.cache.base = 0x6000,
            shared: true,
        },
        IdentityCase {
            name: "V86 CLI, IOPL",
            v86: true,
            code: |a| {
                a.inc(ebx).unwrap();
                a.cli().unwrap();
                a.inc(ebx).unwrap();
            },
            budget: 3,
            a: |_| {},
            b: |c| c.rflags_system &= !0x3000,
            shared: true,
        },
        IdentityCase {
            name: "V86 ES",
            v86: true,
            code: |a| {
                a.mov(eax, dword_ptr(0x10).es()).unwrap();
                a.inc(ebx).unwrap();
            },
            budget: 2,
            a: |_| {},
            b: |c| {
                c.es = 0x9100;
                c.legacy.segments[2].base = 0x91000;
            },
            shared: true,
        },
        IdentityCase {
            name: "A20",
            v86: false,
            code: |a| {
                a.mov(eax, dword_ptr(ebx)).unwrap();
                a.inc(ebx).unwrap();
            },
            budget: 2,
            a: |c| c.gpr[3] = 0x10_0000,
            b: |c| {
                c.gpr[3] = 0x10_0000;
                c.legacy.a20_enabled = 0;
            },
            shared: false,
        },
        IdentityCase {
            name: "SS.B",
            v86: false,
            code: |a| {
                a.push(eax).unwrap();
                a.pop(edx).unwrap();
            },
            budget: 2,
            a: |c| c.gpr[0] = 0x55,
            b: |c| {
                c.gpr[0] = 0x55;
                c.legacy.segments[3].attributes |= 0x4000;
            },
            shared: false,
        },
        IdentityCase {
            name: "CS limit",
            v86: false,
            // Three INCs; under B the CS limit ends inside the second, whose
            // fetch faults (SDM Vol 3B §23.1.4 Table 23-1).
            code: |a| {
                a.inc(ebx).unwrap();
                a.inc(ecx).unwrap();
                a.inc(edx).unwrap();
            },
            budget: 3,
            a: |_| {},
            b: |c| c.legacy.segments[0].limit = MIXED as u32 + 3,
            shared: false,
        },
        IdentityCase {
            name: "CS.D",
            v86: false,
            // B8 imm16 under CS.D = 0; B8 imm32 under CS.D = 1.
            code: |a| {
                a.mov(ax, 0x1234).unwrap();
                a.mov(ax, 0x5678).unwrap();
                a.inc(ebx).unwrap();
            },
            budget: 2,
            a: |_| {},
            b: |c| c.legacy.segments[0].attributes |= 0x4000,
            shared: false,
        },
    ];
    for model in MODELS {
        for case in &cases {
            let what = format!("{} ({model:?})", case.name);
            let code = assemble(MIXED, case.code);
            let prepare = |vm: &Vm| {
                vm.write_bytes(CODE + MIXED, &code).unwrap();
                // Real-mode IVT entries for INT 30h at 0 and at 800h.
                vm.write_bytes(0x30 * 4, &[0x00, 0x05, 0x00, 0x10]).unwrap();
                vm.write_bytes(0x800 + 0x30 * 4, &[0x00, 0x06, 0x00, 0x10])
                    .unwrap();
                vm.write_bytes(CODE + 0x500, &[0x43, 0xeb, 0xfe]).unwrap();
                vm.write_bytes(CODE + 0x600, &[0x47, 0xeb, 0xfe]).unwrap();
                vm.write_bytes(0x1_2000, &0x1122_3344u32.to_le_bytes())
                    .unwrap();
                vm.write_bytes(0x3000 + 0x1_2000, &0x5566_7788u32.to_le_bytes())
                    .unwrap();
                vm.write_bytes(0x9_1010, &0x99aa_bbccu32.to_le_bytes())
                    .unwrap();
                // V86: a TSS at 6000h whose bitmap denies every port.
                vm.write_bytes(0x6066, &IO_MAP.to_le_bytes()).unwrap();
                vm.write_bytes(0x6000 + u64::from(IO_MAP), &[0xff; 0x2001])
                    .unwrap();
            };
            let (vm, mut cpu) = machine(model, env(case.v86), &[], 0, true);
            prepare(&vm);
            identity_run(case, model, case.a, &mut cpu, &vm);
            Vcpu::take_machine_counters_for_test();
            let reused = identity_run(case, model, case.b, &mut cpu, &vm);
            let lifts = Vcpu::take_machine_counters_for_test()[2];
            let (fresh_vm, mut fresh) = machine(model, env(case.v86), &[], 0, true);
            prepare(&fresh_vm);
            let expected = identity_run(case, model, case.b, &mut fresh, &fresh_vm);
            assert_eq!(reused, expected, "{what}");
            assert_eq!(live(&cpu.cpu), live(&fresh.cpu), "{what}");
            let mut am = vec![0; 0x2000];
            let mut bm = vec![0; 0x2000];
            vm.read_bytes(0, &mut am).unwrap();
            fresh_vm.read_bytes(0, &mut bm).unwrap();
            assert!(am == bm, "{what}: RAM differs");
            assert_eq!(lifts == 0, case.shared, "{what}: {lifts} lifts");
        }
    }
}
