//! Decision-36 (xj-eio.1), second landing: bulk string port I/O in real
//! mode, big real mode, V86 (paged and unpaged) and on the twenty-bit models
//! (NEC V20/V30 INM and OUTM, the shared walk's `IrOp::PortString`). The
//! same three machines as `machine_bulk_strings` run each program in
//! lockstep: the chunking device, the same device without
//! `string_transfer`, and the reference mode interpreting.
//!
//! Sources: SDM Vol 2A §3.3 INS (pp. 3-464–465), Vol 2B §4.3 OUTS and REP
//! (p. 4-564); SDM Vol 3B §23.1.4 (real-mode operands past FFFFh raise
//! #GP); SDM Vol 3A §20.2.8.1 and Vol 1 §20.5.2 (V86 port access through the
//! TSS I/O map); NEC V20/V30 UM pp. 12-28–29 INM/OUTM (DS1:IY and DS0:IX,
//! bytes wrapping inside the segment).
use super::machine_bulk_strings::{lockstep_with, BUDGETS, MODES, PORT};
use super::machine_j1_lockstep::{machine, Setup, Subject, MMIO, NOT_PRESENT, ROM, SIZE, SPANS};
use x86jit_core::legacy::SystemSegment;
use x86jit_core::{CpuModel, MachineJitMode, Prot, RegionKind, SegmentCache, Vcpu, Vm, VmConfig};
use x86jit_cranelift::JitBackend;

/// The V86 task's TSS and its I/O map offset: every port allowed.
const TSS: u64 = 0x5000;
const MAP: u32 = 0x80;

#[derive(Clone, Copy, Default, PartialEq, Debug)]
enum Regime {
    #[default]
    Real,
    /// Real mode with ES and DS limits from `Case::limit`.
    BigReal,
    V86,
    /// A twenty-bit model (`Case::model`).
    Twenty,
}

#[derive(Clone, Copy, Default)]
struct Case {
    regime: Regime,
    model: Option<CpuModel>,
    size: u8,
    df: bool,
    /// 32-bit addresses (an address-size prefix).
    a32: bool,
    /// ES and DS.
    segment: u16,
    dst: u32,
    count: u32,
    setup: Setup,
    limit: Option<u32>,
    iopl: u64,
    irq: bool,
}

/// `[sti]; cld|std; mov dx, PORT; mov (e)di, dst; mov (e)cx, count; rep ins;
/// mov (e)si, dst; mov (e)cx, count; rep outs; hlt` as 16-bit code.
fn program(c: &Case) -> Vec<u8> {
    let mut code = Vec::new();
    if c.irq {
        code.push(0xfb);
    }
    code.push(if c.df { 0xfd } else { 0xfc });
    code.push(0xba);
    code.extend(PORT.to_le_bytes());
    let imm = |code: &mut Vec<u8>, op: u8, v: u32| {
        if c.a32 {
            code.extend([0x66, op]);
            code.extend(v.to_le_bytes());
        } else {
            code.push(op);
            code.extend((v as u16).to_le_bytes());
        }
    };
    for (index, opcode) in [(0xbf, 0x6c), (0xbe, 0x6e)] {
        imm(&mut code, index, c.dst);
        imm(&mut code, 0xb9, c.count);
        code.push(0xf3);
        if c.a32 {
            code.push(0x67);
        }
        if c.size == 4 {
            code.push(0x66);
        }
        code.push(opcode + u8::from(c.size != 1));
    }
    code.push(0xf4);
    code
}

/// A real-mode cache, which is also the V86 one (SDM Vol 3B §23.2).
fn cache(selector: u16, limit: u32, code: bool) -> SegmentCache {
    SegmentCache {
        base: u32::from(selector) << 4,
        limit,
        attributes: if code { 0x9b } else { 0x93 },
        ..Default::default()
    }
}

fn build(c: &Case, subject: Subject, reference: bool) -> (Vm, Vcpu) {
    let code = program(c);
    let (mut vm, mut cpu) = if c.regime == Regime::Twenty {
        twenty(c.model.unwrap(), &code, subject)
    } else {
        machine(
            JitBackend::new(),
            c.model.unwrap_or(CpuModel::I80486Dx),
            &code,
            subject,
            c.setup,
            7,
        )
    };
    vm.set_reference_mode_for_test(reference);
    vm.register_device_range(x86jit_core::DeviceRange::Ports(
        u32::from(PORT)..u32::from(PORT) + 1,
    ))
    .unwrap();
    cpu.cpu.rip = 0;
    cpu.cpu.cs = 0x100;
    cpu.cpu.ss = 0;
    cpu.cpu.gpr[4] = 0x8000;
    (cpu.cpu.ds, cpu.cpu.es, cpu.cpu.fs, cpu.cpu.gs) = (c.segment, c.segment, 0, 0);
    if c.regime == Regime::Twenty {
        return (vm, cpu);
    }
    let v86 = c.regime == Regime::V86;
    let limit = c.limit.unwrap_or(0xffff);
    let segments = &mut cpu.cpu.legacy.segments;
    for (i, selector) in [0x100, c.segment, c.segment, 0, 0, 0]
        .into_iter()
        .enumerate()
    {
        let data = matches!(i, 1 | 2);
        segments[i] = cache(selector, if data { limit } else { 0xffff }, i == 0);
    }
    if v86 {
        cpu.cpu.rflags_system = (1 << 17) | (c.iopl << 12);
        cpu.cpu.legacy.cpl = 3;
        cpu.cpu.legacy.tr = SystemSegment {
            selector: 0x28,
            cache: SegmentCache {
                base: TSS as u32,
                limit: MAP + 0x40,
                attributes: 0x8b,
                ..Default::default()
            },
            ..Default::default()
        };
        vm.write_bytes(TSS + 0x66, &(MAP as u16).to_le_bytes())
            .unwrap();
    } else {
        cpu.cpu.legacy.cr0 = 0;
        cpu.cpu.legacy.cpl = 0;
    }
    (vm, cpu)
}

/// The twenty-bit machine: `machine`'s memory map, real-mode reset state.
fn twenty(model: CpuModel, code: &[u8], subject: Subject) -> (Vm, Vcpu) {
    let mut vm = Vm::with_backend(VmConfig::flat(SIZE), Box::new(JitBackend::new()));
    vm.map(0, MMIO as usize, Prot::RWX, RegionKind::Ram)
        .unwrap();
    vm.map(MMIO, 0x1000, Prot::RW, RegionKind::Trap).unwrap();
    vm.map(ROM, 0x1000, Prot::RX, RegionKind::Rom).unwrap();
    vm.map(
        ROM + 0x1000,
        (SIZE - ROM - 0x1000) as usize,
        Prot::RWX,
        RegionKind::Ram,
    )
    .unwrap();
    vm.set_cpu_model(model);
    let Subject::Mode(mode) = subject else {
        unreachable!()
    };
    vm.set_machine_jit_for_test(mode);
    let rom: Vec<u8> = (0..0x1000u32).map(|i| (i * 7 + 3) as u8).collect();
    vm.write_bytes(ROM, &rom).unwrap();
    vm.write_bytes(0x1000, code).unwrap();
    let cpu = vm.new_vcpu();
    (vm, cpu)
}

/// The linear bytes the program can reach, their A20 aliases, and the low
/// page a twenty-bit or A20 wrap lands in, inside RAM and ROM.
fn window(c: &Case) -> Vec<(u64, u64)> {
    let base = u64::from(c.segment) << 4;
    let len = u64::from(c.count) * u64::from(c.size) + 0x1000;
    let (lo, hi) = if c.a32 {
        let at = base + u64::from(c.dst);
        (at.saturating_sub(len), at + len)
    } else {
        (base.saturating_sub(0x1000), base + 0x11000)
    };
    let alias = (hi > 0x10_0000).then(|| (lo.max(0x10_0000) - 0x10_0000, hi - 0x10_0000));
    [(lo, hi), (0, 0x1000)]
        .into_iter()
        .chain(alias)
        .flat_map(|(lo, hi)| {
            SPANS.iter().filter_map(move |&(s, e)| {
                (s.max(lo) < e.min(hi)).then_some((s.max(lo), e.min(hi)))
            })
        })
        .collect()
}

fn lockstep(c: &Case, mode: MachineJitMode, budget: u64, what: &str) -> (u64, u64) {
    let build = |subject, reference| build(c, subject, reference);
    lockstep_with(&build, c.irq, &window(c), mode, budget, what)
}

fn matrix(cases: &[(String, Case)]) {
    for (name, c) in cases {
        for mode in MODES {
            for budget in BUDGETS {
                lockstep(c, mode, budget, &format!("{name} {mode:?}"));
            }
        }
    }
}

/// Bytes and words (and dwords where the model has them) in both
/// directions, counts 0, 1 and many, across a page end and the 64 KiB wrap
/// of 16-bit addresses.
fn directions(base: Case, sizes: &[u8]) -> Vec<(String, Case)> {
    let mut cases = Vec::new();
    for &size in sizes {
        for df in [false, true] {
            for (dst, count) in [(0x0f10, 0), (0x0f10, 1), (0xff00, 700), (0x0100, 700)] {
                let dst = if df { dst + 0x20 } else { dst };
                let case = Case {
                    size,
                    df,
                    dst,
                    count,
                    ..base
                };
                let name = format!(
                    "{:?} size {size} df {df} dst {dst:#x} count {count}",
                    base.regime
                );
                cases.push((name, case));
            }
        }
    }
    cases
}

fn real() -> Case {
    Case {
        segment: 0x2000,
        ..Case::default()
    }
}

fn v86(paged: bool, iopl: u64) -> Case {
    Case {
        regime: Regime::V86,
        setup: Setup {
            paged,
            user: true,
            ..Setup::default()
        },
        iopl,
        ..real()
    }
}

fn twenty_bit(model: CpuModel) -> Case {
    Case {
        regime: Regime::Twenty,
        model: Some(model),
        ..real()
    }
}

#[test]
fn real_mode_chunks_match_single_elements() {
    matrix(&directions(real(), &[1, 2, 4]));
}

#[test]
fn big_real_chunks_match_single_elements_and_stop_at_the_limit() {
    let big = Case {
        regime: Regime::BigReal,
        segment: 0,
        limit: Some(u32::MAX),
        a32: true,
        size: 2,
        count: 700,
        ..Case::default()
    };
    let mut cases = Vec::new();
    for df in [false, true] {
        for (name, dst, limit) in [
            ("above 1 MiB", 0x10_0f10, None),
            ("below the limit", 0x2_0e00, Some(0x2_0fff)),
        ] {
            let c = Case {
                df,
                dst: if df { dst + 0x300 } else { dst },
                limit: limit.or(big.limit),
                ..big
            };
            cases.push((format!("big real {name} df {df}"), c));
        }
    }
    matrix(&cases);
}

#[test]
fn v86_chunks_match_single_elements() {
    let mut cases = directions(v86(false, 0), &[2, 4]);
    cases.extend(directions(v86(true, 3), &[1, 2]));
    cases.push((
        "V86 sector interrupts".into(),
        Case {
            irq: true,
            size: 2,
            dst: 0x0f10,
            count: 600,
            ..v86(true, 3)
        },
    ));
    matrix(&cases);
}

#[test]
fn paged_v86_chunks_stop_at_a_not_present_page() {
    let base = v86(true, 0);
    matrix(&[(
        "V86 into a not-present page".into(),
        Case {
            segment: (NOT_PRESENT >> 4) as u16 - 0x100,
            dst: 0x0f00,
            size: 2,
            count: 300,
            ..base
        },
    )]);
}

/// SDM Vol 3A §21.1.1 (address wraparound with A20 masked): with A20 off a
/// chunk that starts below 1 MiB ends at it, and the next element is at 0.
#[test]
fn chunks_end_at_the_one_megabyte_edge_with_a20_on_and_off() {
    let mut cases = Vec::new();
    for a20_off in [false, true] {
        for (regime, segment, dst, df) in [
            (Regime::Real, 0xf000, 0xff00, false),
            (Regime::Real, 0xffff, 0x0110, true),
            (Regime::V86, 0xf000, 0xff00, false),
        ] {
            let base = if regime == Regime::V86 {
                v86(false, 3)
            } else {
                real()
            };
            let c = Case {
                segment,
                dst,
                df,
                size: 2,
                count: 300,
                setup: Setup {
                    a20_off,
                    ..base.setup
                },
                ..base
            };
            cases.push((
                format!("{regime:?} {segment:#x}:{dst:#x} df {df} A20 off {a20_off}"),
                c,
            ));
        }
    }
    matrix(&cases);
}

#[test]
fn real_mode_chunks_end_before_memory_that_is_not_plain_ram() {
    let words = |segment: u16, dst: u32, df: bool| Case {
        segment,
        dst,
        df,
        size: 2,
        count: 300,
        ..real()
    };
    matrix(&[
        ("into MMIO".into(), words(0x800, 0xf00, false)),
        ("down into ROM".into(), words(0xa00, 0x10f0, true)),
        ("in the code page".into(), words(0x100, 0x800, false)),
        (
            "out of a watched page".into(),
            Case {
                setup: Setup {
                    watch: true,
                    ..Setup::default()
                },
                ..words(0x700, 0xf00, false)
            },
        ),
        (
            "an odd word at the 64 KiB end".into(),
            words(0x2000, 0xff01, false),
        ),
        (
            "a sector interrupt".into(),
            Case {
                irq: true,
                count: 600,
                ..words(0x2000, 0x0f10, false)
            },
        ),
    ]);
}

#[test]
fn twenty_bit_chunks_match_single_elements() {
    for model in [CpuModel::NecV20, CpuModel::NecV30] {
        let mut cases = directions(twenty_bit(model), &[1, 2]);
        let words = |segment: u16, dst: u32, df: bool| Case {
            segment,
            dst,
            df,
            size: 2,
            count: 300,
            ..twenty_bit(model)
        };
        cases.extend([
            (
                "twenty-bit wrap at 1 MiB".into(),
                words(0xf000, 0xff00, false),
            ),
            (
                "twenty-bit odd word at 64 KiB".into(),
                words(0x2000, 0xff01, false),
            ),
            ("twenty-bit into MMIO".into(), words(0x800, 0xf00, false)),
            (
                "twenty-bit in the code page".into(),
                words(0x100, 0x800, false),
            ),
            (
                "twenty-bit sector interrupt".into(),
                Case {
                    irq: true,
                    count: 600,
                    ..words(0x2000, 0x0f10, false)
                },
            ),
        ]);
        matrix(&cases);
    }
}

/// One device call per chunk: a 512-byte sector of REP INSW in one page is
/// one call, across a page end two, where per element it is 256; the REP
/// OUTSW that sends it back costs the same.
#[test]
fn a_real_mode_sector_costs_one_or_two_calls_instead_of_256() {
    for base in [
        real(),
        v86(false, 0),
        v86(true, 3),
        twenty_bit(CpuModel::NecV30),
    ] {
        for (dst, chunks) in [(0x0000, 1), (0x0f00, 2)] {
            let case = Case {
                dst,
                size: 2,
                count: 256,
                ..base
            };
            for mode in MODES {
                let (bulk, single) = lockstep(&case, mode, 1 << 20, "one sector");
                assert_eq!(
                    (bulk, single),
                    (2 * chunks, 2 * 256),
                    "{:?} {mode:?} at {dst:#x}",
                    base.regime
                );
            }
        }
    }
}
