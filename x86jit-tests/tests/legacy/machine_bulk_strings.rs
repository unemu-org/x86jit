//! Decision-36 (xj-eio.1): bulk string port I/O. A device that serves REP
//! INS and OUTS in chunks (`DeviceIo::string_transfer`) leaves the guest
//! exactly as the same device served one element at a time: registers,
//! memory, the device's element log with each element's position and unit
//! start (`StringRequest` gives them per element), the steps,
//! retired instructions and stop of every run call. Three machines run each
//! program in lockstep: the chunking device in the subject mode, the same
//! device without `string_transfer` in that mode, and the reference mode
//! (`Vm::set_reference_mode_for_test`, chunks off) interpreting.
//!
//! The programs cover INSB/W/D and OUTSB/W/D, DF=0 and DF=1, 32- and 16-bit
//! address sizes (the 64 KiB index wrap), counts 0, 1 and many, chunks that
//! end at a page, an MMIO page, ROM, a code page, a watched page, unmapped
//! memory, a not-present and a supervisor page (#PF), a segment limit (#GP),
//! the TSS, the TSS I/O bitmap through a paging or A20 alias, and a device
//! interrupt at a sector end; and budgets from one step.
//! Sources: SDM Vol 2A §3.3 INS (pp. 3-464–465), Vol 2B §4.3 OUTS and REP
//! (p. 4-564): elements move the index by their size, down with DF=1, and
//! a REP stops between iterations with the index and count naming the next.
use super::machine_j1_lockstep::{
    answer, machine, same, same_memory, Setup, Subject, SIZE, SPANS, SUPERVISOR_READ_ONLY,
};
use x86jit_core::{
    DeviceContext, DeviceDeadline, DeviceDirection, DeviceIo, DevicePosition, DeviceRange,
    DeviceRequest, DeviceResult, DeviceStop, Exit, MachineJitMode, StepOptions, StepStop,
    StringRequest, StringResult, Vcpu, Vm,
};
use x86jit_cranelift::JitBackend;

pub(crate) const PORT: u16 = 0x1f0;
/// Elements per device sector: a chunk the device returns ends at one.
pub(crate) const SECTOR: u64 = 256;

#[derive(Clone, Copy, PartialEq)]
enum Answer {
    Serve,
    Fallback,
    Fault,
    BadCount,
    /// Handled with a deadline set inside the chunk.
    EarlyDeadline,
}

/// Where an element ran: its position and its unit's start.
type At = (DevicePosition, DevicePosition);

/// A data port: reads give a seeded sequence, writes are logged. Every
/// element is logged with its direction, size, value, position and unit
/// start.
pub(crate) struct Disk {
    bulk: bool,
    irq: bool,
    answer: Answer,
    seed: u32,
    done: u64,
    calls: u64,
    /// Elements per sector.
    sector: u64,
    /// At the first sector's end, a RAM write staged to this guest address,
    /// whose host page is then made read-only, so that it fails to commit.
    failing_write: Option<(u64, *mut libc::c_void)>,
    log: Vec<(bool, u8, u64, At)>,
}

impl Disk {
    pub(crate) fn new(bulk: bool, irq: bool) -> Self {
        Self {
            bulk,
            irq,
            answer: Answer::Serve,
            seed: 0x1234_5678,
            done: 0,
            calls: 0,
            sector: SECTOR,
            failing_write: None,
            log: Vec::new(),
        }
    }
    fn element(&mut self, out: bool, size: u8, value: u64, at: At) -> u64 {
        let value = if out {
            value
        } else {
            self.seed = self.seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            u64::from(self.seed) & (u64::MAX >> (64 - 8 * u32::from(size)))
        };
        self.log.push((out, size, value, at));
        self.done += 1;
        value
    }
    /// The effects of a sector's end.
    fn sector_end(&mut self, context: &mut DeviceContext<'_>) {
        if !self.done.is_multiple_of(self.sector) {
            return;
        }
        if self.irq {
            context.set_intr(true);
        }
        if let Some((guest, host)) = self.failing_write.take() {
            context.write_ram(guest, &[1]).unwrap();
            // SAFETY: one host page of the VM's backing, which outlives the run.
            assert_eq!(unsafe { libc::mprotect(host, page(), libc::PROT_READ) }, 0);
        }
    }
}

fn page() -> usize {
    // SAFETY: sysconf has no pointer argument.
    unsafe { libc::sysconf(libc::_SC_PAGESIZE) as usize }
}

impl DeviceIo for Disk {
    fn access(&mut self, r: &DeviceRequest, context: &mut DeviceContext<'_>) -> DeviceResult {
        self.calls += 1;
        match self.answer {
            Answer::Fallback => return DeviceResult::Fallback,
            Answer::Fault => return DeviceResult::DeviceFault(x86jit_core::DeviceError::new(9)),
            _ => {}
        }
        let out = r.direction == DeviceDirection::Write;
        let value = self.element(out, r.size, r.value, (r.position, r.unit_start));
        self.sector_end(context);
        DeviceResult::Handled(value)
    }
    fn string_transfer(
        &mut self,
        r: &StringRequest,
        buf: &mut [u8],
        context: &mut DeviceContext<'_>,
    ) -> StringResult {
        if !self.bulk {
            return StringResult::NotSupported;
        }
        self.calls += 1;
        match self.answer {
            Answer::Fallback => return StringResult::Fallback,
            Answer::Fault => return StringResult::DeviceFault(x86jit_core::DeviceError::new(9)),
            Answer::BadCount => return StringResult::Handled(r.elements + 1),
            Answer::EarlyDeadline => {
                let inside = DeviceDeadline::Steps(r.position.steps + 1);
                context.set_deadline(inside).unwrap();
                return StringResult::Handled(r.elements);
            }
            Answer::Serve => {}
        }
        // The chunk ends at the sector's end, where the interrupt is raised.
        let k = u64::from(r.elements).min(self.sector - self.done % self.sector);
        let size = usize::from(r.size);
        let out = r.direction == DeviceDirection::Write;
        for (i, bytes) in buf.chunks_exact_mut(size).take(k as usize).enumerate() {
            let mut le = [0u8; 8];
            le[..size].copy_from_slice(bytes);
            // Element i's position, by the rule `StringRequest` documents.
            let (mut position, mut unit) = (r.position, r.unit_start);
            position.steps += i as u64;
            if i as u32 + 1 == r.elements {
                position = r.last;
            }
            unit.steps += i as u64;
            let value = self.element(out, r.size, u64::from_le_bytes(le), (position, unit));
            bytes.copy_from_slice(&value.to_le_bytes()[..size]);
        }
        self.sector_end(context);
        StringResult::Handled(k as u32)
    }
}

#[derive(Clone, Copy, Default)]
struct Case {
    size: u8,
    df: bool,
    a16: bool,
    dst: u32,
    count: u32,
    setup: Setup,
    /// CPL 3 with IOPL 3.
    iopl3: bool,
    /// The TSS inside the destination.
    tss: bool,
    /// A 386 TSS at this linear address whose I/O map, at 68h, permits
    /// every port.
    io_map: Option<u32>,
    /// ES limited to end inside the destination.
    es_limit: Option<u32>,
    irq: bool,
}

/// `[sti]; cld|std; mov edx, PORT; mov edi, dst; mov ecx, count; rep ins;
/// mov esi, dst; mov ecx, count; rep outs; hlt`, with the operand and
/// address size prefixes the case asks for.
fn program(c: &Case) -> Vec<u8> {
    let mut code = Vec::new();
    if c.irq {
        code.push(0xfb);
    }
    code.push(if c.df { 0xfd } else { 0xfc });
    let imm = |code: &mut Vec<u8>, op: u8, v: u32| {
        code.push(op);
        code.extend(v.to_le_bytes());
    };
    imm(&mut code, 0xba, u32::from(PORT));
    for (index, opcode) in [(0xbf, 0x6c), (0xbe, 0x6e)] {
        imm(&mut code, index, c.dst);
        imm(&mut code, 0xb9, c.count);
        code.push(0xf3);
        if c.a16 {
            code.push(0x67);
        }
        if c.size == 2 {
            code.push(0x66);
        }
        code.push(opcode + u8::from(c.size != 1));
    }
    code.push(0xf4);
    code
}

fn build(c: &Case, subject: Subject, reference: bool) -> (Vm, Vcpu) {
    let (mut vm, mut cpu) = machine(
        JitBackend::new(),
        x86jit_core::CpuModel::I80486Dx,
        &program(c),
        subject,
        c.setup,
        7,
    );
    vm.set_reference_mode_for_test(reference);
    vm.register_device_range(DeviceRange::Ports(u32::from(PORT)..u32::from(PORT) + 1))
        .unwrap();
    if c.iopl3 {
        cpu.cpu.rflags_system |= 3 << 12;
    }
    if c.tss {
        cpu.cpu.legacy.tr.cache.base = c.dst + 0x300;
        cpu.cpu.legacy.tr.cache.limit = 0x67;
    }
    if let Some(base) = c.io_map {
        // An available 386 TSS (SDM Vol 3A §10.2.2) with a full bitmap.
        let tr = &mut cpu.cpu.legacy.tr.cache;
        (tr.base, tr.limit, tr.attributes) = (base, 0x68 + 0x2000, 0x89);
        vm.write_bytes(u64::from(base) + 0x66, &0x68u16.to_le_bytes())
            .unwrap();
    }
    if let Some(limit) = c.es_limit {
        cpu.cpu.legacy.segments[2].limit = limit;
    }
    (vm, cpu)
}

/// The window the program writes and reads, and a margin.
fn window(c: &Case) -> Vec<(u64, u64)> {
    let len = u64::from(c.count) * u64::from(c.size) + 0x2000;
    let lo = u64::from(c.dst).saturating_sub(len);
    let hi = (u64::from(c.dst) + len).min(SIZE);
    SPANS
        .iter()
        .filter_map(|&(s, e)| (s.max(lo) < e.min(hi)).then_some((s.max(lo), e.min(hi))))
        .chain(c.a16.then_some((0, 0x1000)))
        .collect()
}

/// Run the case on the three machines with this budget; return the bulk
/// device's calls and the per-element device's.
fn lockstep(c: &Case, mode: MachineJitMode, budget: u64, what: &str) -> (u64, u64) {
    let build = |subject, reference| build(c, subject, reference);
    lockstep_with(&build, c.irq, &window(c), mode, budget, what)
}

/// Run the machines `build` makes (a subject, or the reference mode
/// interpreting) in lockstep, comparing `spans` after every call and all
/// memory at the end; return the bulk device's calls and the per-element
/// device's.
pub(crate) fn lockstep_with(
    build: &dyn Fn(Subject, bool) -> (Vm, Vcpu),
    irq: bool,
    spans: &[(u64, u64)],
    mode: MachineJitMode,
    budget: u64,
    what: &str,
) -> (u64, u64) {
    let subject = Subject::Mode(mode);
    let reference = Subject::Mode(MachineJitMode::Off);
    let mut machines = [
        build(subject, false),
        build(subject, false),
        build(reference, true),
    ];
    let mut disks = [
        Disk::new(true, irq),
        Disk::new(false, irq),
        Disk::new(true, irq),
    ];
    for call in 0..20_000 {
        let at = format!("{what} budget {budget} call {call}");
        let mut stops = Vec::new();
        for ((vm, cpu), disk) in machines.iter_mut().zip(disks.iter_mut()) {
            let run = cpu
                .run_steps_with_devices(vm, budget, StepOptions::default(), Some(disk))
                .unwrap();
            stops.push((run.steps(), format!("{:?}", run.stop()), run.into_stop()));
        }
        let [(a, ac), (b, bc), (r, rc)] = &machines;
        for (other, cpu, vm, disk, name) in [
            (0, ac, a, &disks[0], "bulk"),
            (1, bc, b, &disks[1], "per element"),
        ] {
            let at = format!("{at}: {name} vs reference");
            assert_eq!(
                (stops[other].0, &stops[other].1),
                (stops[2].0, &stops[2].1),
                "{at}: steps and stop"
            );
            same(cpu, rc, &at);
            same_memory(vm, r, spans, &at);
            assert_eq!(disk.log, disks[2].log, "{at}: device log");
        }
        let stop = stops.pop().unwrap().2;
        let go_on = match &stop {
            StepStop::Exit(Exit::Device(DeviceStop::IntrReady)) => true,
            StepStop::Exit(Exit::Hlt) => false,
            other => answer(&mut machines[2].1, other),
        };
        if !go_on {
            let [(a, _), (b, _), (r, _)] = &machines;
            same_memory(a, r, &SPANS, what);
            same_memory(b, r, &SPANS, what);
            return (disks[0].calls, disks[1].calls);
        }
        for (i, (_, cpu)) in machines.iter_mut().enumerate() {
            if matches!(stop, StepStop::Exit(Exit::Device(DeviceStop::IntrReady))) {
                cpu.set_intr(false);
            } else if i != 2 {
                answer(cpu, &stop);
            }
        }
    }
    panic!("{what}: no end");
}

pub(crate) const BUDGETS: [u64; 8] = [1, 2, 3, 7, 64, 255, 1000, 1 << 20];
pub(crate) const MODES: [MachineJitMode; 2] = [MachineJitMode::Off, MachineJitMode::Forced];

fn matrix(cases: &[(&str, Case)]) {
    for (name, c) in cases {
        for mode in MODES {
            for budget in BUDGETS {
                lockstep(c, mode, budget, &format!("{name} {mode:?}"));
            }
        }
    }
}

/// Every direction and count of one element size, across two page ends,
/// or with 16-bit addresses across the 64 KiB wrap.
fn sizes_and_directions(size: u8, a16: bool) {
    let mut cases = Vec::new();
    for df in [false, true] {
        let dst = match (a16, df) {
            (false, false) => 0x2_0f10,
            (false, true) => 0x2_1f10,
            (true, false) => 0xff00,
            (true, true) => 0x0100,
        };
        for count in [0, 1, 700] {
            let case = Case {
                size,
                df,
                a16,
                dst,
                count,
                ..Case::default()
            };
            cases.push((format!("size {size} df {df} a16 {a16} count {count}"), case));
        }
    }
    let cases: Vec<_> = cases.iter().map(|(n, c)| (n.as_str(), *c)).collect();
    matrix(&cases);
}

#[test]
fn byte_chunks_match_single_elements() {
    sizes_and_directions(1, false);
}

#[test]
fn word_chunks_match_single_elements() {
    sizes_and_directions(2, false);
}

#[test]
fn dword_chunks_match_single_elements() {
    sizes_and_directions(4, false);
}

#[test]
fn chunks_with_16_bit_addresses_end_at_the_wrap() {
    for size in [1, 2, 4] {
        sizes_and_directions(size, true);
    }
}

fn words(dst: u32, df: bool) -> Case {
    Case {
        size: 2,
        df,
        dst,
        count: 300,
        ..Case::default()
    }
}

#[test]
fn chunks_end_before_memory_that_is_not_plain_ram() {
    matrix(&[
        ("into MMIO", words(0x8f00, false)),
        ("down into ROM", words(0xb0f0, true)),
        ("in the code page", words(0x1800, false)),
        (
            "out of a watched page",
            Case {
                setup: Setup {
                    watch: true,
                    ..Setup::default()
                },
                ..words(0x7f00, false)
            },
        ),
        ("into unmapped memory", words(SIZE as u32 - 0x100, false)),
        (
            "the TSS in the destination",
            Case {
                tss: true,
                ..words(0x2_0000, false)
            },
        ),
        (
            "past the ES limit",
            Case {
                es_limit: Some(0x2_0fff),
                ..words(0x2_0e00, false)
            },
        ),
    ]);
}

#[test]
fn paged_chunks_stop_at_the_faulting_element() {
    let paged = Setup {
        paged: true,
        wp: true,
        ..Setup::default()
    };
    matrix(&[
        (
            "paged",
            Case {
                setup: paged,
                count: 700,
                ..words(0x2_0f10, false)
            },
        ),
        (
            "into a not-present page",
            Case {
                setup: paged,
                ..words(0x2_ff00, false)
            },
        ),
        (
            "user, down into a supervisor page",
            Case {
                setup: Setup {
                    user: true,
                    ..paged
                },
                iopl3: true,
                ..words(SUPERVISOR_READ_ONLY as u32 + 0x1100, true)
            },
        ),
    ]);
}

#[test]
fn an_interrupt_at_a_sector_end_stops_both_paths_after_that_element() {
    matrix(&[(
        "sector interrupts",
        Case {
            irq: true,
            count: 600,
            ..words(0x2_0f10, false)
        },
    )]);
}

/// One device call per chunk: a 512-byte sector of REP INSW in one page is
/// one call, across a page end two, where per element it is 256.
#[test]
fn a_sector_costs_one_or_two_calls_instead_of_256() {
    for (dst, chunks) in [(0x2_0000, 1), (0x2_0f00, 2)] {
        let case = Case {
            count: 256,
            ..words(dst, false)
        };
        for mode in MODES {
            let (bulk, single) = lockstep(&case, mode, 1 << 20, "one sector");
            // The OUTS that sends the sector back costs the same.
            assert_eq!(
                (bulk, single),
                (2 * chunks, 2 * 256),
                "{mode:?} at {dst:#x}"
            );
        }
    }
}

/// Fallback and DeviceFault take no element: the run stops at element 0 as
/// when `access` answers so. A count outside `1..=elements`, or a deadline
/// set inside the chunk the device took, is a handler failure that poisons
/// the VM: the device took elements that no retry may take again.
#[test]
fn a_refused_chunk_takes_no_element() {
    let case = Case {
        count: 300,
        ..words(0x2_0f10, false)
    };
    for answer in [Answer::Fallback, Answer::Fault] {
        let mut runs = Vec::new();
        for bulk in [true, false] {
            let (vm, mut cpu) = build(&case, Subject::Mode(MachineJitMode::Off), false);
            let mut disk = Disk::new(bulk, false);
            // Serve the first sector, then refuse.
            let first = cpu
                .run_steps_with_devices(&vm, 10_000, StepOptions::default(), Some(&mut disk))
                .unwrap();
            disk.answer = answer;
            let run = cpu
                .run_steps_with_devices(&vm, 10_000, StepOptions::default(), Some(&mut disk))
                .unwrap();
            let mut ram = vec![0; 0x2000];
            vm.read_bytes(0x2_0000, &mut ram).unwrap();
            runs.push((
                format!("{:?} {:?} {:?}", first.stop(), run.stop(), run.request()),
                run.steps(),
                format!("{:?}", cpu.cpu),
                cpu.retired_instructions(),
                ram,
                disk.log,
            ));
        }
        assert!(
            runs[0] == runs[1],
            "{:?}: {:?} vs {:?}",
            answer as u8,
            runs[0].0,
            runs[1].0
        );
    }
    for answer in [Answer::BadCount, Answer::EarlyDeadline] {
        let (vm, mut cpu) = build(&case, Subject::Mode(MachineJitMode::Off), false);
        let mut disk = Disk::new(true, false);
        disk.answer = answer;
        let run = cpu
            .run_steps_with_devices(&vm, 10_000, StepOptions::default(), Some(&mut disk))
            .unwrap();
        assert!(
            matches!(
                run.stop(),
                StepStop::Exit(Exit::Device(DeviceStop::HandlerFailed))
            ),
            "{:?}: {:?}",
            answer as u8,
            run.stop()
        );
        assert!(vm.device_poisoned());
    }
}

/// A chunk that ends the instruction: its last element sees the instruction
/// retired, as that element served alone does (the walk retires a string at
/// its last element's issue), and every element sees its own unit start.
#[test]
fn the_element_that_ends_the_instruction_sees_it_retired() {
    let case = Case {
        count: 257,
        ..words(0x2_0000, false)
    };
    for mode in MODES {
        let mut logs = Vec::new();
        for bulk in [true, false] {
            let (vm, mut cpu) = build(&case, Subject::Mode(mode), false);
            let mut disk = Disk::new(bulk, false);
            disk.sector = 1024;
            let run = cpu
                .run_steps_with_devices(&vm, 1 << 20, StepOptions::default(), Some(&mut disk))
                .unwrap();
            assert!(matches!(run.stop(), StepStop::Exit(Exit::Hlt)));
            // The INSW and the OUTSW took one call each.
            assert_eq!(disk.calls, if bulk { 2 } else { 2 * 257 });
            logs.push(disk.log);
        }
        let (first, last) = (logs[1][0].3 .0, logs[1][256].3 .0);
        assert_eq!(
            last.retired_instructions,
            first.retired_instructions + 1,
            "{mode:?}"
        );
        assert_eq!(logs[0], logs[1], "{mode:?}");
    }
}

/// The I/O bitmap test of every element reads the TSS (SDM Vol 1 §20.5.2):
/// an INS at CPL 3 with IOPL 0 whose destination reaches the bitmap's
/// pointer at TSS+66h through another linear address, by a paging alias
/// (linear 120000h on frame A0000h) or with A20 masked (linear 120000h on
/// 20000h), changes the test of the elements after it, which no chunk may
/// cross.
#[test]
fn chunks_end_at_an_alias_of_the_io_bitmap() {
    let user = Setup {
        user: true,
        ..Setup::default()
    };
    matrix(&[
        (
            "paging alias",
            Case {
                setup: Setup {
                    paged: true,
                    ..user
                },
                io_map: Some(0xa_0000),
                ..words(SIZE as u32, false)
            },
        ),
        (
            "A20 alias",
            Case {
                setup: Setup {
                    a20_off: true,
                    ..user
                },
                io_map: Some(0x2_0000),
                ..words(SIZE as u32, false)
            },
        ),
    ]);
}

/// A chunk whose last element's settle fails (here a device RAM write
/// whose host page was made read-only) after its earlier elements ran:
/// the run reports their steps and the failed element's request, as the
/// same failure of that element served alone does.
#[cfg(all(
    any(target_os = "linux", target_os = "macos"),
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
#[test]
fn a_chunk_whose_settle_fails_counts_its_elements() {
    let case = Case {
        count: 300,
        ..words(0x2_0000, false)
    };
    use super::legacy_paging::paged_signal as signal;
    let status = signal::child(|| {
        // SAFETY: a forked child; the handler recovers the Rust copy
        // routines' host faults (`set_host_fault_recovery`).
        unsafe { signal::install() };
        let mut runs = Vec::new();
        for bulk in [true, false] {
            let (mut vm, mut cpu) = build(&case, Subject::Mode(MachineJitMode::Off), false);
            vm.set_host_fault_recovery(true);
            let guest = 0x10_0000;
            let host = vm.memory().host_base() as usize + guest as usize;
            let host = (host & !(page() - 1)) as *mut libc::c_void;
            let mut disk = Disk::new(bulk, false);
            disk.failing_write = Some((guest, host));
            let run = cpu
                .run_steps_with_devices(&vm, 10_000, StepOptions::default(), Some(&mut disk))
                .unwrap();
            assert!(disk.failing_write.is_none() && vm.device_poisoned());
            let writable = libc::PROT_READ | libc::PROT_WRITE;
            // SAFETY: the page `sector_end` protected, before the VM drops.
            assert_eq!(unsafe { libc::mprotect(host, page(), writable) }, 0);
            runs.push((
                format!("{:?} {:?}", run.stop(), run.request()),
                run.steps(),
                format!("{:?}", cpu.cpu),
                cpu.retired_instructions(),
                disk.log,
            ));
        }
        assert!(
            runs[0] == runs[1],
            "{:?} vs {:?}",
            (&runs[0].0, runs[0].1),
            (&runs[1].0, runs[1].1)
        );
    });
    assert_eq!(status, 0);
}
