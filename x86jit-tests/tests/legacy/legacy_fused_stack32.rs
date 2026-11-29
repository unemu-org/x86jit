//! The Machine block walk's fused Flat32 stack sequences (xj-to9.96) against
//! the unfused walk.
//!
//! A Flat32 PUSH, POP, near CALL or near RET lifts to one header op in front
//! of its unchanged sequence (`lift::fused`), and the ordinary block walk,
//! unpaged and paged, runs the header instead of the sequence. That is an
//! equivalence, not a hardware fact: each program here runs twice, with the
//! headers and without (`set_stack_fusion_for_test`), and every stop, the
//! registers, the flags, the system state (CR2 included), the retired count,
//! the dirty ranges and every byte of memory (the page tables' accessed and
//! dirty bits included) must agree. The census covers register, immediate,
//! memory, ESP, segment-register and operand-size pushes and pops, near CALL
//! (direct, register, memory, through an ESP-relative operand, into a device
//! page, with a 16-bit operand) and RET, RET imm16 and 16-bit RET, a flag
//! producer before a push, and a LOOP around a push and pop; at an ordinary
//! ESP, ESP 0 and 8 (the pushes wrap to FFFFFFFCh, mapped when paged, and
//! RET imm16 wraps ESP back past 0), ESP values whose slot crosses the 4 GiB end
//! (#SS), a slot across two pages (one of them absent, read-only or clean),
//! a stack on a device page, a watched stack and a stack on the running code
//! page; cut into budgets of one, two, three and many instructions; with TF
//! set; on the 80386 and Intel486, at CPL 0 and 3, paged and unpaged, with
//! the 486 alignment check armed on a misaligned stack. A counter of the
//! headers the walks ran shows that both walks take them, and only when
//! fused.
use x86jit_core::{
    CpuModel, DeviceContext, DeviceIo, DeviceRange, DeviceRequest, DeviceResult, ExceptionDelivery,
    Exit, Prot, RegionKind, StepOptions, StepStop, Vcpu, Vm, VmConfig,
};

const MEMORY: u64 = 0x20000;
const PD: u64 = 0x1000;
const PT: u64 = 0x2000;
const CODE: u64 = 0x4000;
const DATA: u64 = 0xa000;
/// A device page: the stack or a CALL target on it reaches the embedder.
const TRAP: u64 = 0x18000;
const STACK: u64 = 0x9000;
/// The page table of the last 4 MiB of the linear space.
const HIGH_PT: u64 = 0x3000;

const PROGRAMS: [(&str, &[u8]); 15] = [
    // PUSH EAX; PUSH EBX; POP ECX; POP EDX; PUSH ESP; POP ESP; UD2
    ("registers", b"\x50\x53\x59\x5a\x54\x5c\x0f\x0b"),
    // PUSH 12345678h; POP EBX; PUSH -80h; POP ECX; UD2
    ("immediate", b"\x68\x78\x56\x34\x12\x5b\x6a\x80\x59\x0f\x0b"),
    // PUSH AX; POP BX; PUSH 1234h (16-bit); POP CX; UD2
    (
        "operand-size",
        b"\x66\x50\x66\x5b\x66\x68\x34\x12\x66\x59\x0f\x0b",
    ),
    // CALL +2; UD2; callee: PUSH EAX; POP EAX; RET
    ("call-ret", b"\xe8\x02\x00\x00\x00\x0f\x0b\x50\x58\xc3"),
    // PUSH EAX; CALL +2; UD2; callee: RET 4
    ("ret-imm", b"\x50\xe8\x02\x00\x00\x00\x0f\x0b\xc2\x04\x00"),
    // MOV ESI,4020h; CALL ESI; MOV DWORD [A010h],4020h; CALL [A010h]; UD2;
    // NOP pad; 4020h: RET
    (
        "call-indirect",
        b"\xbe\x20\x40\x00\x00\xff\xd6\xc7\x05\x10\xa0\x00\x00\x20\x40\x00\x00\
          \xff\x15\x10\xa0\x00\x00\x0f\x0b\x90\x90\x90\x90\x90\x90\x90\xc3",
    ),
    // PUSH [EBX]; POP ECX; PUSH [EBX+4]; POP [EBX+8]; UD2 (EBX = DATA)
    ("memory", b"\xff\x33\x59\xff\x73\x04\x8f\x43\x08\x0f\x0b"),
    // MOV ECX,5; L: PUSH EAX; POP EBX; LOOP L; UD2
    ("loop", b"\xb9\x05\x00\x00\x00\x50\x5b\xe2\xfc\x0f\x0b"),
    // CMP EAX,EBX; PUSH EAX; POP ECX; JNZ +0; PUSHFD; POP EDX; UD2
    ("flags", b"\x39\xd8\x50\x59\x75\x00\x9c\x5a\x0f\x0b"),
    // MOV EDI,18000h; CALL EDI; UD2: a target on a device page
    ("call-device", b"\xbf\x00\x80\x01\x00\xff\xd7\x0f\x0b"),
    // PUSH 30000h; RET: a target beyond memory
    ("ret-unmapped", b"\x68\x00\x00\x03\x00\xc3"),
    // PUSH DS; PUSH ES; PUSH SS; PUSH FS; PUSH GS; POP EAX (five times); UD2
    (
        "segments",
        b"\x1e\x06\x16\x0f\xa0\x0f\xa8\x58\x58\x58\x58\x58\x0f\x0b",
    ),
    // CALL +2 with a 16-bit operand (target and return IP below 64 KiB);
    // UD2; callee: RET with a 16-bit operand
    ("call-ret-16", b"\x66\xe8\x02\x00\x0f\x0b\x66\xc3"),
    // PUSH 4020h; PUSH EAX; CALL [ESP+4]; UD2; NOP pad; 4020h: RET 8
    (
        "call-stack-operand",
        b"\x68\x20\x40\x00\x00\x50\xff\x54\x24\x04\x0f\x0b\x90\x90\x90\x90\
          \x90\x90\x90\x90\x90\x90\x90\x90\x90\x90\x90\x90\x90\x90\x90\x90\xc2\x08\x00",
    ),
    // PUSH EAX; PUSH EAX; CALL +2; UD2; callee: RET 8. From ESP 8 the
    // return address lands at FFFFFFFCh and RET 8 wraps ESP back to 8.
    (
        "ret-imm-wrap",
        b"\x50\x50\xe8\x02\x00\x00\x00\x0f\x0b\xc2\x08\x00",
    ),
];

#[derive(Clone, Copy, Debug)]
struct Setup {
    model: CpuModel,
    cpl: u8,
    paged: bool,
}

/// One run's stack, page table and stepping.
#[derive(Clone, Copy, Debug)]
struct Case {
    esp: u64,
    slice: u64,
    tf: bool,
    watch: bool,
    /// One page-table entry replaced: (page, entry).
    pte: Option<(u32, u32)>,
    /// Every identity entry has A and D set, so writes take the TLB window.
    dirty: bool,
    /// The 486 alignment check: CR0.AM and EFLAGS.AC set.
    align: bool,
    /// The device page is served in process ([`Served`]).
    served: bool,
}

/// Answers every read from its address and position and accepts every
/// write, recording each request.
#[derive(Default)]
struct Served(Vec<String>);

impl DeviceIo for Served {
    fn access(&mut self, request: &DeviceRequest, _: &mut DeviceContext<'_>) -> DeviceResult {
        self.0.push(format!("{request:?}"));
        DeviceResult::Handled(request.address ^ request.position.retired_instructions)
    }
}

#[derive(Debug, PartialEq)]
struct Outcome {
    stops: Vec<(u64, String)>,
    requests: Vec<String>,
    /// The dispatch counters: blocks, reselections, lifts, proofs, walks
    /// and links. A handoff the fused walk took where the unfused walk
    /// completed in its pass would show as more blocks.
    counters: [u64; 6],
    gpr: [u64; 16],
    rip: u64,
    flags: String,
    rflags_system: u64,
    legacy: String,
    retired: u64,
    memory: Vec<u8>,
    dirty: Vec<(u64, u64)>,
}

fn machine(setup: Setup, code: &[u8], case: Case) -> (Vm, Vcpu) {
    let mut vm = Vm::new(VmConfig::flat(MEMORY));
    vm.map(0, TRAP as usize, Prot::RWX, RegionKind::Ram)
        .unwrap();
    vm.map(TRAP, 0x1000, Prot::RWX, RegionKind::Trap).unwrap();
    vm.map(
        TRAP + 0x1000,
        (MEMORY - TRAP - 0x1000) as usize,
        Prot::RWX,
        RegionKind::Ram,
    )
    .unwrap();
    vm.set_cpu_model(setup.model);
    vm.set_exception_delivery(ExceptionDelivery::Outward);
    if case.served {
        vm.register_device_range(DeviceRange::Mmio(TRAP..TRAP + 0x1000))
            .unwrap();
    }
    let flags: u32 = if case.dirty { 0x67 } else { 7 };
    vm.write_bytes(PD, &(PT as u32 | 7).to_le_bytes()).unwrap();
    // Paged, the last linear page (FFFFF000h) is frame 13h, through the
    // table at HIGH_PT: a stack at the 4 GiB end has RAM under it.
    vm.write_bytes(PD + 0xffc, &(HIGH_PT as u32 | 7).to_le_bytes())
        .unwrap();
    vm.write_bytes(HIGH_PT + 0xffc, &(0x13000 | flags).to_le_bytes())
        .unwrap();
    for page in 0..(MEMORY >> 12) as u32 {
        let entry = match case.pte {
            Some((p, entry)) if p == page => entry,
            // The stack pages 8-10 live in frames 10h-12h: a linear
            // address taken for a physical one shows.
            _ if (8..=0xa).contains(&page) => ((page + 8) << 12) | flags,
            _ => (page << 12) | flags,
        };
        vm.write_bytes(PT + 4 * u64::from(page), &entry.to_le_bytes())
            .unwrap();
    }
    vm.write_bytes(CODE, &[0x90; 0x80]).unwrap();
    vm.write_bytes(CODE, code).unwrap();
    vm.write_bytes(DATA, &[0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88])
        .unwrap();
    let mut cpu = vm.new_vcpu();
    cpu.cpu.rip = CODE;
    cpu.cpu.legacy.cr0 = if setup.paged { 0x8000_0001 } else { 1 };
    if case.align {
        cpu.cpu.legacy.cr0 |= 1 << 18;
        cpu.cpu.rflags_system |= 1 << 18;
    }
    if case.tf {
        cpu.cpu.rflags_system |= 0x100;
    }
    cpu.cpu.legacy.cr2 = 0xdead_beef;
    cpu.cpu.legacy.cr3 = PD as u32;
    cpu.cpu.legacy.cpl = setup.cpl;
    let dpl = u16::from(setup.cpl) << 5;
    for (i, segment) in cpu.cpu.legacy.segments.iter_mut().enumerate() {
        segment.base = 0;
        segment.limit = u32::MAX;
        segment.attributes = (if i == 0 { 0x9b } else { 0x93 }) | dpl | (1 << 14);
        segment.unusable = 0;
    }
    for (reg, value) in [
        (0, 0x1234_8001),
        (1, 0x0007_0000),
        (2, 0x00ff_00ff),
        (3, DATA),
        (4, case.esp),
    ] {
        cpu.cpu.gpr[reg] = value;
    }
    (vm, cpu)
}

fn run(setup: Setup, code: &[u8], case: Case, fused: bool) -> Outcome {
    x86jit_core::lift::set_stack_fusion_for_test(fused);
    let (vm, mut cpu) = machine(setup, code, case);
    if case.watch {
        vm.watch_range(STACK - 0x1000, 0x2000);
        vm.watch_range(CODE, 0x1000);
    }
    Vcpu::take_machine_counters_for_test();
    let mut stops = Vec::new();
    let mut served = Served::default();
    let mut steps = 0;
    while steps < 100 && stops.len() < 200 {
        let budget = case.slice.min(100 - steps);
        let handler: Option<&mut dyn DeviceIo> = if case.served { Some(&mut served) } else { None };
        let Ok(result) = cpu.run_steps_with_devices(&vm, budget, StepOptions::default(), handler)
        else {
            stops.push((0, "error".to_string()));
            break;
        };
        steps += result.steps();
        stops.push((result.steps(), format!("{:?}", result.stop())));
        // A device stop is answered and the instruction replayed.
        match result.stop() {
            StepStop::Exit(Exit::BudgetExhausted) if result.steps() != 0 => {}
            StepStop::Exit(Exit::MmioRead { addr, .. }) => {
                cpu.complete_mmio_read(0x4000_be00 | (*addr & 0xff));
            }
            StepStop::Exit(Exit::MmioWrite { .. }) => cpu.complete_mmio_write(),
            _ => break,
        }
    }
    x86jit_core::lift::set_stack_fusion_for_test(true);
    let mut memory = vec![0; TRAP as usize];
    for (page, bytes) in memory.chunks_mut(0x1000).enumerate() {
        vm.read_bytes(page as u64 * 0x1000, bytes).unwrap();
    }
    let c = &cpu.cpu;
    Outcome {
        stops,
        requests: served.0,
        counters: Vcpu::take_machine_counters_for_test(),
        gpr: c.gpr,
        rip: c.rip,
        flags: format!("{:?}", c.flags),
        rflags_system: c.rflags_system,
        legacy: format!("{:?}", c.legacy),
        retired: cpu.retired_instructions(),
        memory,
        dirty: vm.take_dirty_ranges(),
    }
}

fn cases(setup: Setup) -> Vec<Case> {
    let case = |esp, slice| Case {
        esp,
        slice,
        tf: false,
        watch: false,
        pte: None,
        dirty: false,
        align: false,
        served: false,
    };
    let mut cases = Vec::new();
    // An ordinary stack; ESP 0 and 8, whose pushes wrap to FFFFFFFCh;
    // FFFFFFFCh, whose pops wrap ESP to 0; slots that cross the 4 GiB end
    // (#SS); a slot across pages 9 and 10; a stack on the device page and
    // on the running code page.
    for esp in [
        STACK,
        0,
        8,
        0xffff_fffc,
        2,
        0xffff_fffe,
        0xffff_fffd,
        0xa002,
        TRAP + 0x100,
        CODE + 0x60,
    ] {
        for slice in [1, 1000] {
            cases.push(case(esp, slice));
        }
    }
    for slice in [2, 3] {
        cases.push(case(STACK, slice));
    }
    // The stack on the device page, served in process: the unpaged walk
    // completes a whole-operand transfer in its pass (`BlockPass::device`).
    for slice in [1, 3, 1000] {
        cases.push(Case {
            served: true,
            ..case(TRAP + 0x100, slice)
        });
    }
    for slice in [1, 1000] {
        cases.push(Case {
            tf: true,
            ..case(STACK, slice)
        });
        for esp in [STACK, 0xa002, CODE + 0x60] {
            cases.push(Case {
                watch: true,
                ..case(esp, slice)
            });
        }
    }
    if setup.paged {
        for slice in [1, 1000] {
            // Every write proved from the TLB at once.
            cases.push(Case {
                dirty: true,
                ..case(STACK, slice)
            });
            for pte in [
                // The upper page of the crossing slot absent; the lower
                // absent; page 8 read-only (a CPL 3 write faults) and
                // supervisor-only; page 9 read-only, accessed and dirty.
                (0xa, 0),
                (0x9, 0),
                (0x8, 0x8005),
                (0x8, 0x8003),
                (0x9, 0x9065),
            ] {
                for esp in [STACK, 0xa002] {
                    cases.push(Case {
                        pte: Some(pte),
                        ..case(esp, slice)
                    });
                }
            }
        }
    }
    if setup.model == CpuModel::I80486Dx && setup.cpl == 3 {
        for esp in [STACK, STACK + 1, STACK + 2] {
            cases.push(Case {
                align: true,
                ..case(esp, 1000)
            });
        }
    }
    cases
}

fn census(model: CpuModel, paged: bool) {
    for cpl in [0, 3] {
        let setup = Setup { model, cpl, paged };
        for case in cases(setup) {
            for (name, code) in PROGRAMS {
                let fused = run(setup, code, case, true);
                let unfused = run(setup, code, case, false);
                assert_eq!(fused, unfused, "{setup:?} {name} {case:?}");
            }
        }
    }
}

#[test]
fn unpaged_i80386_matches_the_unfused_walk() {
    census(CpuModel::I80386, false);
}

#[test]
fn unpaged_i80486_matches_the_unfused_walk() {
    census(CpuModel::I80486Dx, false);
}

#[test]
fn paged_i80386_matches_the_unfused_walk() {
    census(CpuModel::I80386, true);
}

#[test]
fn paged_i80486_matches_the_unfused_walk() {
    census(CpuModel::I80486Dx, true);
}

#[test]
fn both_walks_run_the_headers_and_only_when_fused() {
    // The equivalence above is vacuous unless the fused runs take the
    // headers: count the headers each walk ran in place of its sequence.
    // "registers" has six, "call-ret" four (CALL, PUSH, POP, RET).
    for model in [CpuModel::I80386, CpuModel::I80486Dx] {
        for paged in [false, true] {
            for cpl in [0, 3] {
                let setup = Setup { model, cpl, paged };
                for dirty in [false, true] {
                    let case = Case {
                        esp: STACK,
                        slice: 1000,
                        tf: false,
                        watch: false,
                        pte: None,
                        dirty,
                        align: false,
                        served: false,
                    };
                    for ((name, code), headers) in [(PROGRAMS[0], 6), (PROGRAMS[3], 4)] {
                        for fused in [true, false] {
                            x86jit_core::lift::take_fused_headers_for_test();
                            let outcome = run(setup, code, case, fused);
                            assert!(
                                outcome.stops.last().unwrap().1.contains("vector: 6"),
                                "{setup:?} {name}: {:?}",
                                outcome.stops
                            );
                            let taken = x86jit_core::lift::take_fused_headers_for_test();
                            if !fused {
                                assert_eq!(taken, 0, "{setup:?} {name}");
                            } else if paged {
                                // A paged instruction whose window the TLB
                                // does not hold yet runs on its own.
                                assert!((1..=headers).contains(&taken), "{setup:?} {name}");
                            } else {
                                assert_eq!(taken, headers, "{setup:?} {name}");
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn every_program_runs_to_its_end_on_an_ordinary_stack() {
    // The census compares runs; this shows each program runs as written: it
    // ends at its UD2 (or its unmapped or device target), and from ESP 8 the
    // paged RET 8 returns through FFFFFFFCh and leaves ESP at 8.
    for model in [CpuModel::I80386, CpuModel::I80486Dx] {
        for paged in [false, true] {
            for cpl in [0, 3] {
                let setup = Setup { model, cpl, paged };
                for (name, code) in PROGRAMS {
                    let case = Case {
                        esp: STACK,
                        slice: 1000,
                        tf: false,
                        watch: false,
                        pte: None,
                        dirty: false,
                        align: false,
                        served: false,
                    };
                    let stop = run(setup, code, case, true).stops.pop().unwrap().1;
                    // Paged, the target beyond memory has no translation.
                    let end = match name {
                        "call-device" => "UnmappedMemory",
                        "ret-unmapped" if paged => "vector: 14",
                        "ret-unmapped" => "UnmappedMemory",
                        _ => "vector: 6",
                    };
                    assert!(stop.contains(end), "{setup:?} {name}: {stop}");
                }
                if paged {
                    let (_, code) = PROGRAMS[14];
                    let case = Case {
                        esp: 8,
                        slice: 1000,
                        tf: false,
                        watch: false,
                        pte: None,
                        dirty: false,
                        align: false,
                        served: false,
                    };
                    let outcome = run(setup, code, case, true);
                    let stop = &outcome.stops.last().unwrap().1;
                    assert!(stop.contains("vector: 6"), "{setup:?}: {stop}");
                    assert_eq!(outcome.gpr[4], 8, "{setup:?}");
                }
            }
        }
    }
}
