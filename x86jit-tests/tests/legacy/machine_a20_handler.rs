//! xj-to9.147/148: an A20 change a device handler makes through its
//! `DeviceContext` inside a run reaches the next instruction fetch, in the
//! interpreter and in every compiling mode, as one made between runs does.
//!
//! The program at linear 100100h adds 1111h to BX, makes its device accesses
//! (an MMIO load, an OUT, an INS, or a REP INS or LODS of two elements) and loops
//! seven times; physical 100h holds the same program adding 2222h. The
//! handler turns A20 off at the first access of the fourth iteration, so the
//! last three iterations fetch the alias at 100h and BX ends at
//! 4 * 1111h + 3 * 2222h = AAAAh, whatever the budget of each run call. A
//! change made inside an instruction applies when it completes, or between
//! REP iterations (decision-22; SDM Vol 2B REP, p. 4-564).
//! Sources: SDM Vol 3A §11.7.13.4 (physical bit 20); SDM Vol 3B §§23.1.1,
//! 25.33.1 and 80386 PRM §14.7 item 18 (the real-address wrap past FFFFFh);
//! 80386 PRM §5.2 Figs. 5-8-10 (the page tables) and §§15.1-15.2 (V86);
//! SDM Vol 1 §20.5.2 (V86 IN and OUT consult the TSS I/O permission bitmap).
use iced_x86::code_asm::{al, bp, bx, byte_ptr, cx, ebp, esi, si, CodeAssembler};
use x86jit_core::{
    derive_legacy_context, CpuModel, CpuState, DeviceContext, DeviceIo, DeviceRange, DeviceRequest,
    DeviceResult, ExceptionDelivery, Exit, MachineJitMode, Prot, RegionKind, SegmentCache,
    SegmentClass, StepOptions, StepStop, SystemSegment, Vcpu, Vm, VmConfig,
};
use x86jit_cranelift::JitBackend;

const MEMORY: u64 = 0x20_0000;
const MMIO: u64 = 0xa_0000;
const PORT: u32 = 0x92;
const HIGH: u64 = 0x10_0100;
const ALIAS: u64 = 0x100;
const TSS: u64 = 0x5000;
const IO_MAP: u16 = 0x80;
const PAGE_DIRECTORY: u64 = 0x3000;
const PAGE_TABLE: u64 = 0x4000;
const LOOPS: u64 = 7;
const EXPECTED: u64 = 4 * 0x1111 + 3 * 0x2222;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Env {
    /// Protected mode, 4 GiB flat 32-bit segments.
    Flat32,
    /// 16-bit protected mode, CS based at 100000h.
    Segmented,
    /// Real mode, CS = FFFFh, DS with a 4 GiB limit.
    BigReal,
    /// Real mode with 64 KiB limits.
    Direct,
    /// V86 with paging on, every page identity-mapped.
    V86Paged,
}

#[derive(Clone, Copy, Debug)]
enum Subject {
    Mode(MachineJitMode),
    Background(u32),
}

const SUBJECTS: [Subject; 5] = [
    Subject::Mode(MachineJitMode::Off),
    Subject::Mode(MachineJitMode::Forced),
    Subject::Mode(MachineJitMode::Delayed(1)),
    Subject::Mode(MachineJitMode::Delayed(3)),
    Subject::Background(1),
];

#[derive(Clone, Copy, Debug, PartialEq)]
enum Access {
    /// `mov al, [MMIO]`.
    Mmio,
    /// `out 92h, al`.
    Out,
    /// `insb` from port 92h (the store at ES:DI, low RAM).
    Ins,
    /// `mov cx, 2; rep insb`.
    RepIns,
    /// `mov (e)si, MMIO; mov cx, 2; rep lodsb`.
    RepLods,
}

impl Access {
    fn per_iteration(self) -> u64 {
        if matches!(self, Access::RepIns | Access::RepLods) {
            2
        } else {
            1
        }
    }
}

/// Turns A20 off at access `off_at`.
struct Gate {
    accesses: u64,
    off_at: u64,
}

impl DeviceIo for Gate {
    fn access(&mut self, _: &DeviceRequest, context: &mut DeviceContext<'_>) -> DeviceResult {
        self.accesses += 1;
        if self.accesses == self.off_at {
            context.set_a20_enabled(false);
        }
        DeviceResult::Handled(0)
    }
}

/// `L: add bx, imm; <access>; dec (e)bp; jnz L; hlt`, assembled at `ip`.
fn program(bits: u32, ip: u64, imm: u16, access: Access) -> Vec<u8> {
    let mut a = CodeAssembler::new(bits).unwrap();
    let mut top = a.create_label();
    a.set_label(&mut top).unwrap();
    a.add(bx, imm as i32).unwrap();
    match access {
        // Through DS: based at the device page but in Flat32.
        Access::Mmio => a
            .mov(al, byte_ptr(if bits == 32 { MMIO } else { 0 }))
            .unwrap(),
        Access::Out => a.out(PORT, al).unwrap(),
        Access::Ins => a.insb().unwrap(),
        Access::RepIns => {
            a.mov(cx, 2).unwrap();
            a.rep().insb().unwrap();
        }
        Access::RepLods => {
            if bits == 32 {
                a.mov(esi, MMIO as u32).unwrap();
            } else {
                a.mov(si, 0).unwrap();
            }
            a.mov(cx, 2).unwrap();
            a.rep().lodsb().unwrap();
        }
    }
    if bits == 32 {
        a.dec(ebp).unwrap();
    } else {
        a.dec(bp).unwrap();
    }
    a.jne(top).unwrap();
    a.hlt().unwrap();
    a.assemble(ip).unwrap()
}

fn machine(env: Env, subject: Subject, chains: bool, access: Access) -> (Vm, Vcpu) {
    let mut vm = Vm::with_backend(VmConfig::flat(MEMORY), Box::new(JitBackend::new()));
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
    vm.set_cpu_model(CpuModel::I80386);
    vm.set_exception_delivery(ExceptionDelivery::Outward);
    vm.register_device_range(DeviceRange::Mmio(MMIO..MMIO + 0x100))
        .unwrap();
    vm.register_device_range(DeviceRange::Ports(PORT..PORT + 1))
        .unwrap();
    match subject {
        Subject::Mode(mode) => vm.set_machine_jit_for_test(mode),
        Subject::Background(t1) => {
            vm.set_machine_jit_for_test(MachineJitMode::Off);
            vm.set_tier_up_after(Some(t1));
            vm.set_tier_up_background(true);
        }
    }
    if !chains {
        vm.set_machine_chains_for_test(false);
    }
    let bits = if env == Env::Flat32 { 32 } else { 16 };
    // The same offsets in both copies: CS:IP reaches either through A20.
    let ip = match env {
        Env::Flat32 => HIGH,
        Env::Segmented => HIGH - 0x10_0000,
        _ => HIGH - 0xffff0,
    };
    vm.write_bytes(HIGH, &program(bits, ip, 0x1111, access))
        .unwrap();
    vm.write_bytes(ALIAS, &program(bits, ip, 0x2222, access))
        .unwrap();
    let mut cpu = vm.new_vcpu();
    cpu.cpu = CpuState::legacy_real_entry([0xffff, 0xa000, 0, 0x2000, 0, 0]);
    cpu.cpu.rip = ip;
    cpu.cpu.gpr[4] = 0xfff0;
    cpu.cpu.gpr[5] = LOOPS;
    // INS stores at ES:DI, low RAM in every environment; DX names the port.
    cpu.cpu.gpr[7] = 0x40;
    cpu.cpu.gpr[2] = u64::from(PORT);
    let segments = &mut cpu.cpu.legacy.segments;
    match env {
        Env::Flat32 => {
            cpu.cpu.legacy.cr0 = 1;
            for (i, cache) in segments.iter_mut().enumerate() {
                *cache = SegmentCache {
                    base: 0,
                    limit: u32::MAX,
                    attributes: if i == 0 { 0xc09b } else { 0xc093 },
                    ..Default::default()
                };
            }
            (cpu.cpu.cs, cpu.cpu.ds, cpu.cpu.es, cpu.cpu.ss) = (8, 16, 16, 16);
            (cpu.cpu.fs, cpu.cpu.gs) = (16, 16);
        }
        Env::Segmented => {
            cpu.cpu.legacy.cr0 = 1;
            segments[0].base = 0x10_0000;
            (cpu.cpu.cs, cpu.cpu.ds, cpu.cpu.es, cpu.cpu.ss) = (8, 16, 24, 24);
            (cpu.cpu.fs, cpu.cpu.gs) = (24, 24);
        }
        Env::BigReal => {
            segments[1].limit = u32::MAX;
            segments[1].attributes |= 0x8000;
        }
        Env::Direct => {}
        Env::V86Paged => {
            vm.write_bytes(PAGE_DIRECTORY, &(PAGE_TABLE as u32 | 7).to_le_bytes())
                .unwrap();
            for page in 0..(MEMORY >> 12) {
                vm.write_bytes(
                    PAGE_TABLE + 4 * page,
                    &((page << 12) as u32 | 7).to_le_bytes(),
                )
                .unwrap();
            }
            cpu.cpu.legacy.cr0 = 0x8000_0001;
            cpu.cpu.legacy.cr3 = PAGE_DIRECTORY as u32;
            cpu.cpu.legacy.cpl = 3;
            cpu.cpu.rflags_system |= 1 << 17;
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
            // Every port permitted (SDM Vol 1 §20.5.2), the IDT empty.
            vm.write_bytes(TSS + 0x66, &IO_MAP.to_le_bytes()).unwrap();
            vm.write_bytes(TSS + u64::from(IO_MAP) + 0x2000, &[0xff])
                .unwrap();
            cpu.cpu.legacy.idtr.limit = 0;
        }
    }
    assert!(cpu.a20_enabled());
    let class = derive_legacy_context(cpu.legacy_cpu_model().unwrap(), &cpu.cpu)
        .unwrap()
        .segment_class;
    let expected = match env {
        Env::Flat32 => Some(SegmentClass::Flat32),
        Env::Segmented => Some(SegmentClass::Segmented),
        Env::BigReal => Some(SegmentClass::Checked),
        Env::Direct => Some(SegmentClass::Direct),
        Env::V86Paged => None,
    };
    assert!(
        expected.is_none_or(|expected| class == expected),
        "{env:?}: {class:?}"
    );
    (vm, cpu)
}

/// Run to HLT in calls of `budget` steps; BX and the handler's count.
fn run(env: Env, subject: Subject, chains: bool, access: Access, budget: u64) -> (u64, u64) {
    let (vm, mut cpu) = machine(env, subject, chains, access);
    let k = access.per_iteration();
    let mut gate = Gate {
        accesses: 0,
        off_at: 3 * k + 1,
    };
    for _ in 0..10_000 {
        let result = cpu
            .run_steps_with_devices(&vm, budget, StepOptions::default(), Some(&mut gate))
            .unwrap();
        match result.stop() {
            StepStop::Exit(Exit::BudgetExhausted) => {}
            // HLT at CPL 3 is #GP(0) (80386 PRM §17 HLT p. 17-60): V86 ends there.
            StepStop::Exit(Exit::Hlt) | StepStop::Exit(Exit::Exception { vector: 13, .. })
                if env == Env::V86Paged || matches!(result.stop(), StepStop::Exit(Exit::Hlt)) =>
            {
                assert!(!cpu.a20_enabled());
                return (cpu.cpu.gpr[3] & 0xffff, gate.accesses);
            }
            other => panic!("{env:?} {subject:?} budget {budget}: {other:?}"),
        }
    }
    panic!("{env:?} {subject:?} budget {budget}: no HLT");
}

fn check(envs: &[Env], access: Access) {
    let mut failures = Vec::new();
    for &env in envs {
        for subject in SUBJECTS {
            for chains in [true, false] {
                for budget in [1, 2, 3, 5, 40, 1000] {
                    let (value, accesses) = run(env, subject, chains, access, budget);
                    if (value, accesses) != (EXPECTED, LOOPS * access.per_iteration()) {
                        failures.push(format!(
                        "{env:?} {subject:?} chains {chains} budget {budget}: BX {value:#x}, {accesses} accesses"
                    ));
                    }
                }
            }
        }
    }
    assert!(failures.is_empty(), "{access:?}:\n{}", failures.join("\n"));
}

const ALL: [Env; 5] = [
    Env::Flat32,
    Env::Segmented,
    Env::BigReal,
    Env::Direct,
    Env::V86Paged,
];

#[test]
fn an_mmio_handlers_a20_change_reaches_the_next_fetch() {
    check(&ALL, Access::Mmio);
}

#[test]
fn an_out_handlers_a20_change_reaches_the_next_fetch() {
    check(&ALL, Access::Out);
}

#[test]
fn an_ins_handlers_a20_change_reaches_the_next_fetch() {
    check(&ALL, Access::Ins);
}

#[test]
fn a_rep_ins_handlers_a20_change_between_iterations_reaches_the_next_fetch() {
    check(&ALL, Access::RepIns);
}

#[test]
fn a_rep_lods_handlers_a20_change_between_iterations_reaches_the_next_fetch() {
    check(&ALL, Access::RepLods);
}
