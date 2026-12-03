//! SDM Vol 2A §3.2, FCMOVcc, FCOM/FCOMP/FCOMPP, FUCOM/FUCOMP/FUCOMPP,
//! FTST, FXAM, FSQRT, FPREM1 and FSCALE: executable witnesses for the result
//! tables, condition codes, exceptions and stack effects. The same bodies run
//! on both backends and, on x86-64 Linux, on the native oracle.

use iced_x86::code_asm::*;
use x86jit_core::{CpuMode, GuestCpuFeatures, InterpreterBackend};
use x86jit_tests::oracle::{run_with_backend_mode, RunOutcome, VectorInput};
use x86jit_tests::vector::{CpuSnapshot, ExitKind, MemChunk, MemKind, RunSpec};

const CODE: u64 = 0x21_0000;
const DATA: u64 = 0x22_0000;
const ENV: usize = 128;
const C0: u16 = 0x0100;
const C1: u16 = 0x0200;
const C2: u16 = 0x0400;
const C3: u16 = 0x4000;
const EXCEPTIONS: u16 = 0x80ff;
const CODES: u16 = C0 | C1 | C2 | C3;

fn enc(sig: u64, se: u16) -> [u8; 10] {
    let mut b = [0; 10];
    b[..8].copy_from_slice(&sig.to_le_bytes());
    b[8..].copy_from_slice(&se.to_le_bytes());
    b
}
fn number(n: i64) -> [u8; 10] {
    x86jit_core::f80::F80::from_i64(n).to_bytes()
}
fn classes() -> Vec<[u8; 10]> {
    vec![
        number(3),
        number(-3),
        enc(1, 0),
        enc(1, 0x8000),
        enc(0, 0),
        enc(0, 0x8000),
        enc(1 << 63, 0x7fff),
        enc(1 << 63, 0xffff),
        enc(0xc000_0000_0000_1234, 0x7fff),
        enc(0x8000_0000_0000_1234, 0x7fff),
        enc(1, 0x3fff), // unsupported unnormal, SDM Vol 1 §8.2.2 Table 8-3
    ]
}

fn input(
    op: &[u8],
    a: Option<[u8; 10]>,
    b: Option<[u8; 10]>,
    cw: u16,
    flags: u64,
    bits: u32,
) -> VectorInput {
    let mut asm = CodeAssembler::new(bits).unwrap();
    asm.fninit().unwrap();
    asm.fldcw(word_ptr(DATA + 64)).unwrap();
    if b.is_some() {
        asm.fld(tbyte_ptr(DATA + 16)).unwrap();
    }
    if a.is_some() {
        asm.fld(tbyte_ptr(DATA)).unwrap();
    }
    // Reserve an empty ST(0) with ST(1) live when a is absent.
    if a.is_none() && b.is_some() {
        asm.fldenv(dword_ptr(DATA + 96)).unwrap();
    }
    let mut code = asm.assemble(CODE).unwrap();
    code.extend_from_slice(op);
    let mut tail = CodeAssembler::new(bits).unwrap();
    tail.fnstenv(dword_ptr(DATA + ENV as u64)).unwrap();
    tail.hlt().unwrap();
    code.extend(tail.assemble(CODE + code.len() as u64).unwrap());
    let mut page = vec![0; 4096];
    if let Some(a) = a {
        page[..10].copy_from_slice(&a);
    }
    if let Some(b) = b {
        page[16..26].copy_from_slice(&b);
    }
    page[64..66].copy_from_slice(&cw.to_le_bytes());
    page[96..98].copy_from_slice(&cw.to_le_bytes());
    page[100..102].copy_from_slice(&0x3000u16.to_le_bytes());
    if let Some(b) = b {
        let sig = u64::from_le_bytes(b[..8].try_into().unwrap());
        let exp = u16::from_le_bytes([b[8], b[9]]) & 0x7fff;
        let tag = if exp == 0 && sig == 0 {
            1
        } else if exp == 0 || exp == 0x7fff || sig >> 63 == 0 {
            2
        } else {
            0
        };
        page[104..106].copy_from_slice(&(0x3fffu16 | tag << 14).to_le_bytes());
    }
    VectorInput {
        cpu_init: CpuSnapshot {
            flags: x86jit_tests::vector::SnapFlags {
                cf: flags & 1 != 0,
                pf: flags & 4 != 0,
                zf: flags & 0x40 != 0,
                ..Default::default()
            },
            ..Default::default()
        },
        mem_init: vec![
            MemChunk {
                addr: CODE,
                bytes: code,
                kind: MemKind::Ram,
            },
            MemChunk {
                addr: DATA,
                bytes: page,
                kind: MemKind::Ram,
            },
        ],
        entry: CODE,
        run: RunSpec::UntilExit,
    }
}

fn env(out: &RunOutcome) -> (u16, u16) {
    let m = &out.mem.iter().find(|m| m.addr == DATA).unwrap().bytes;
    (
        u16::from_le_bytes([m[ENV + 4], m[ENV + 5]]),
        u16::from_le_bytes([m[ENV + 8], m[ENV + 9]]),
    )
}

fn seed_codes(p: &mut VectorInput, top: u16, codes: u16) {
    let code = &mut p.mem_init[0].bytes;
    let mut decoder = iced_x86::Decoder::with_ip(64, code, CODE, 0);
    let at = decoder
        .iter()
        .take_while(|i| i.mnemonic() != iced_x86::Mnemonic::Fnstenv)
        .last()
        .unwrap()
        .ip();
    let mut asm = CodeAssembler::new(64).unwrap();
    asm.fnstenv(dword_ptr(DATA + 96)).unwrap();
    asm.mov(word_ptr(DATA + 100), ((top << 11) | codes) as i32)
        .unwrap();
    asm.fldenv(dword_ptr(DATA + 96)).unwrap();
    code.splice(
        (at - CODE) as usize..(at - CODE) as usize,
        asm.assemble(at).unwrap(),
    );
}

fn check(input: VectorInput, mask: u16, mode: CpuMode) -> RunOutcome {
    check_with_native(input, mask, mode, true)
}

fn check_with_native(input: VectorInput, mask: u16, mode: CpuMode, native: bool) -> RunOutcome {
    check_with_native_mask(input, mask, mode, native, mask)
}

fn check_with_native_mask(
    input: VectorInput,
    mask: u16,
    mode: CpuMode,
    _native: bool,
    _native_mask: u16,
) -> RunOutcome {
    let interp = run_with_backend_mode(
        &input,
        Box::new(InterpreterBackend),
        GuestCpuFeatures::default(),
        mode,
    );
    assert_eq!(interp.exit, ExitKind::Hlt, "op must execute");
    let jit = run_with_backend_mode(
        &input,
        Box::new(x86jit_cranelift::JitBackend::new()),
        GuestCpuFeatures::default(),
        mode,
    );
    assert_eq!(jit.exit, ExitKind::Hlt);
    let assert_same = |other: &RunOutcome, mask: u16| {
        let data = &input.mem_init[1].bytes;
        let context = format!(
            "code={:02x?}, operands={:02x?}, cw={:02x?}",
            input.mem_init[0].bytes,
            &data[..32],
            &data[64..66]
        );
        let (sw, tw) = env(&interp);
        let (osw, otw) = env(other);
        assert_eq!(
            sw & (mask | 0x3800),
            osw & (mask | 0x3800),
            "status word: {context}"
        );
        assert_eq!(tw, otw, "physical tag word: {context}");
        for i in 0..8 {
            if (tw >> (2 * ((interp.cpu.fpu_top as usize + i) & 7))) & 3 != 3 {
                assert_eq!(interp.cpu.st[i], other.cpu.st[i], "ST({i}): {context}");
            }
        }
    };
    assert_same(&jit, mask);
    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    if _native && mode == CpuMode::Long64 {
        let native = x86jit_tests::native::run_native(&input).expect("native x87 witness");
        assert_same(&native, _native_mask);
    }
    interp
}

fn run(op: &[u8], a: Option<[u8; 10]>, b: Option<[u8; 10]>, mask: u16) -> RunOutcome {
    check(
        input(op, a, b, 0x037f, 2, 64),
        mask | EXCEPTIONS,
        CpuMode::Long64,
    )
}

#[test]
fn fcmov_all_conditions_and_classes() {
    // SDM Vol 2A §3.2 FCMOVcc, opcode table: CF, ZF, CF|ZF, PF and complements.
    for (byte, inverse) in [(0xda, false), (0xdb, true)] {
        for (i, selector) in [1u64, 0x40, 0x41, 4].into_iter().enumerate() {
            for flags in [0, 1, 4, 0x40, 0x45] {
                for b in classes() {
                    let out = check(
                        input(
                            &[byte, 0xc1 + 8 * i as u8],
                            Some(number(7)),
                            Some(b),
                            0x037f,
                            flags,
                            64,
                        ),
                        EXCEPTIONS | C1,
                        CpuMode::Long64,
                    );
                    let take = (flags & selector != 0) ^ inverse;
                    assert_eq!(out.cpu.st[0], if take { b } else { number(7) });
                    assert_eq!(out.cpu.flags.to_rflags(), flags | 2);
                    assert_eq!(
                        env(&out).0 & EXCEPTIONS,
                        0,
                        "move must not signal on NaNs or denormals"
                    );
                }
            }
        }
    }
}

#[test]
fn fcmov_empty_sources_and_destination() {
    for (a, b) in [
        (None, None),
        (Some(number(7)), None),
        (None, Some(number(3))),
        (Some(enc(0xc000_0000_0000_1234, 0x7fff)), None),
        (None, Some(enc(0xc000_0000_0000_1234, 0x7fff))),
        (Some(enc(0x8000_0000_0000_1234, 0x7fff)), None),
        (None, Some(enc(0x8000_0000_0000_1234, 0x7fff))),
    ] {
        for byte in [0xda, 0xdb] {
            for base in [0xc1, 0xc9, 0xd1, 0xd9] {
                for flags in [0, 0x45] {
                    let out = check(
                        input(&[byte, base], a, b, 0x037f, flags, 64),
                        EXCEPTIONS | C1,
                        CpuMode::Long64,
                    );
                    assert_eq!(env(&out).0 & (EXCEPTIONS | C1), 0x41);
                    assert_eq!(out.cpu.st[0], enc(0xc000_0000_0000_0000, 0xffff));
                    assert_eq!(out.cpu.flags.to_rflags(), flags | 2);
                }
            }
        }
    }
}

fn check_stack_underflow_compare_and_exchange_nan() {
    // SDM Vol 1 §§4.9.2, 8.5.1.1; §8.5.1.2 Table 8-10: FXCH
    // substitutes indefinite only for empty registers, then exchanges them.
    // Vol 2A §3.2 FCOM/FUCOM/FCOMI: masked #IS reports unordered.
    for nan in [
        enc(0xc000_0000_0000_1234, 0x7fff),
        enc(0x8000_0000_0000_1234, 0x7fff),
    ] {
        for (a, b) in [(Some(nan), None), (None, Some(nan))] {
            for (op, pops, eflags) in [
                ([0xd8, 0xd1], 0, false),
                ([0xd8, 0xd9], 1, false),
                ([0xde, 0xd9], 2, false),
                ([0xdd, 0xe1], 0, false),
                ([0xdd, 0xe9], 1, false),
                ([0xda, 0xe9], 2, false),
                ([0xdb, 0xe9], 0, true),
                ([0xdf, 0xe9], 1, true),
                ([0xdb, 0xf1], 0, true),
                ([0xdf, 0xf1], 1, true),
            ] {
                let out = run(&op, a, b, if eflags { C1 } else { CODES });
                assert_eq!(env(&out).0 & (EXCEPTIONS | C1), 0x41);
                if eflags {
                    assert_eq!(out.cpu.flags.to_rflags(), 0x47);
                } else {
                    assert_eq!(env(&out).0 & CODES, C0 | C2 | C3);
                }
                assert_eq!(
                    out.cpu.fpu_top,
                    (if a.is_some() { 7 } else { 6 } + pops) & 7
                );
            }
            let out = run(&[0xd9, 0xc9], a, b, C1);
            assert_eq!(env(&out).0 & (EXCEPTIONS | C1), 0x41);
            let indefinite = enc(0xc000_0000_0000_0000, 0xffff);
            assert_eq!(out.cpu.st[0], b.unwrap_or(indefinite));
            assert_eq!(out.cpu.st[1], a.unwrap_or(indefinite));
        }
    }
}

#[test]
fn binary_stack_underflow_precedes_nan_propagation() {
    check_stack_underflow_compare_and_exchange_nan();
    // SDM Vol 1 §4.9.2: #IS precedes SNaNs and QNaNs; §8.5.1.1:
    // masked #IS writes indefinite, unmasked #IS preserves operands and TOP.
    let mut forms = vec![
        ([0xd9, 0xf8], 0, false), // fprem
        ([0xd9, 0xf5], 0, false), // fprem1
        ([0xd9, 0xfd], 0, false), // fscale
        ([0xd9, 0xf3], 1, true),  // fpatan
        ([0xd9, 0xf1], 1, true),  // fyl2x
        ([0xd9, 0xf9], 1, true),  // fyl2xp1
    ];
    for group in [0, 1, 4, 5, 6, 7] {
        // FADD/FMUL/FSUB/FSUBR/FDIV/FDIVR, both destinations and pop forms.
        for (prefix, dst, pop) in [(0xd8, 0, false), (0xdc, 1, false), (0xde, 1, true)] {
            forms.push(([prefix, 0xc1 + group * 8], dst, pop));
        }
    }
    let indefinite = enc(0xc000_0000_0000_0000, 0xffff);
    let mut failures = Vec::new();
    for (op, dst, pop) in forms {
        for nan in [
            enc(0xc000_0000_0000_1234, 0x7fff),
            enc(0x8000_0000_0000_1234, 0x7fff),
        ] {
            for (a, b) in [(Some(nan), None), (None, Some(nan))] {
                for masked in [true, false] {
                    let p = input(&op, a, b, if masked { 0x037f } else { 0x037e }, 2, 64);
                    for precision in [
                        x86jit_core::state::X87Precision::Fast,
                        x86jit_core::state::X87Precision::Extended,
                    ] {
                        for (tier, backend) in [
                            (
                                "interp",
                                Box::new(InterpreterBackend) as Box<dyn x86jit_core::Backend>,
                            ),
                            ("jit", Box::new(x86jit_cranelift::JitBackend::new())),
                        ] {
                            let out =
                                x86jit_tests::oracle::run_with_backend_x87(&p, backend, precision);
                            let context = format!(
                                "{tier} {precision:?} op={op:02x?} a={a:02x?} masked={masked}"
                            );
                            assert_eq!(out.exit, ExitKind::Hlt, "{context}");
                            assert_eq!(
                                env(&out).0 & (EXCEPTIONS | C1),
                                if masked { 0x41 } else { 0x80c1 },
                                "{context}"
                            );
                            let top = if a.is_some() { 7 } else { 6 };
                            assert_eq!(
                                out.cpu.fpu_top,
                                (top + u8::from(masked && pop)) & 7,
                                "{context}"
                            );
                            if masked {
                                let result_slot = if pop { 0 } else { dst };
                                if out.cpu.st[result_slot] != indefinite {
                                    failures.push(format!(
                                        "{context}: result={:02x?}",
                                        out.cpu.st[result_slot]
                                    ));
                                }
                            } else {
                                let slot = usize::from(a.is_none());
                                assert_eq!(out.cpu.st[slot], nan, "{context}");
                                assert_eq!(env(&out).1, 0xbfff, "{context}");
                            }
                        }
                    }
                }
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn fsqrt_precision_rounding_and_exceptions() {
    // SDM Vol 1 §8.1.5.2 and Vol 2A §3.2 FSQRT, result table and C1.
    for pc in [0, 2, 3] {
        for rc in 0..4 {
            for a in classes()
                .into_iter()
                .chain([number(2), number(4), enc(u64::MAX, 0x7ffe)])
            {
                check(
                    input(
                        &[0xd9, 0xfa],
                        Some(a),
                        None,
                        0x7f | pc << 8 | rc << 10,
                        2,
                        64,
                    ),
                    EXCEPTIONS | C1,
                    CpuMode::Long64,
                );
            }
            let (down, up, nearest) = match pc {
                0 => (0xb504_f300_0000_0000, 0xb504_f400_0000_0000, false),
                2 => (0xb504_f333_f9de_6000, 0xb504_f333_f9de_6800, true),
                _ => (0xb504_f333_f9de_6484, 0xb504_f333_f9de_6485, false),
            };
            let round_up = rc == 2 || (rc == 0 && nearest);
            let out = check(
                input(
                    &[0xd9, 0xfa],
                    Some(number(2)),
                    None,
                    0x7f | pc << 8 | rc << 10,
                    2,
                    64,
                ),
                EXCEPTIONS | C1,
                CpuMode::Long64,
            );
            assert_eq!(out.cpu.st[0], enc(if round_up { up } else { down }, 0x3fff));
            assert_eq!(
                env(&out).0 & (EXCEPTIONS | C1),
                0x20 | if round_up { C1 } else { 0 }
            );
        }
    }
    let out = run(&[0xd9, 0xfa], Some(number(2)), None, C1);
    assert_eq!(out.cpu.st[0], enc(0xb504_f333_f9de_6484, 0x3fff));
    assert_eq!(env(&out).0 & (EXCEPTIONS | C1), 0x20);
    let out = run(&[0xd9, 0xfa], Some(number(-1)), None, C1);
    assert_eq!(env(&out).0 & EXCEPTIONS, 1);
    let out = run(&[0xd9, 0xfa], None, None, C1);
    assert_eq!(env(&out).0 & (EXCEPTIONS | C1), 0x41);
    assert_eq!(
        run(&[0xd9, 0xfa], Some(enc(0, 0x8000)), None, C1).cpu.st[0],
        enc(0, 0x8000)
    );
}

#[test]
fn fprem_exact_reduction_and_quotient_bits() {
    // SDM Vol 2A §3.3 FPREM/FPREM1: exact RC/PC-independent remainders;
    // D < 64 completes, D >= 64 requires another iteration with C2 set.
    for nearest in [false, true] {
        let op = [0xd9, if nearest { 0xf5 } else { 0xf8 }];
        for rc in 0..4 {
            for pc in [0, 0x200, 0x300] {
                for (a, b, remainder, q) in [
                    (
                        number(7),
                        number(2),
                        number(if nearest { -1 } else { 1 }),
                        if nearest { 4 } else { 3 },
                    ),
                    (enc(u64::MAX, 0x403e), number(1), number(0), 7),
                    (
                        enc((1 << 63) + 5, 0x3fff),
                        enc(1 << 63, 0x3fc0),
                        number(0),
                        5,
                    ),
                    (
                        enc((1 << 63) + 5, 0x3fff),
                        number(2),
                        if nearest {
                            enc(u64::MAX - 9, 0xbffe)
                        } else {
                            enc((1 << 63) + 5, 0x3fff)
                        },
                        u16::from(nearest),
                    ),
                ] {
                    let out = check(
                        input(&op, Some(a), Some(b), 0x7f | pc | rc << 10, 2, 64),
                        EXCEPTIONS | CODES,
                        CpuMode::Long64,
                    );
                    assert_eq!(out.cpu.st[0], remainder);
                    assert_eq!(
                        env(&out).0 & (EXCEPTIONS | CODES),
                        ((q & 4) << 6) | ((q & 2) << 13) | ((q & 1) << 9)
                    );
                }
            }
        }
        for exponent in [63, 64, 65, 100, 127, 1024, 16383] {
            for sign in [0, 0x8000] {
                let a = enc(1 << 63, (16383 + exponent) as u16 | sign);
                let once = check_with_native(
                    input(&op, Some(a), Some(number(3)), 0x37f, 2, 64),
                    EXCEPTIONS | C2,
                    CpuMode::Long64,
                    exponent < 65,
                );
                assert_eq!(
                    env(&once).0 & (EXCEPTIONS | C2),
                    if exponent >= 65 { C2 } else { 0 }
                );
                if exponent >= 65 {
                    let reduced = x86jit_core::f80::F80::from_bytes(&once.cpu.st[0]);
                    assert!(reduced.exp <= exponent - 32);
                }
                let mut asm = CodeAssembler::new(64).unwrap();
                let mut again = asm.create_label();
                asm.set_label(&mut again).unwrap();
                if nearest {
                    asm.fprem1().unwrap();
                } else {
                    asm.fprem().unwrap();
                }
                asm.fnstsw(ax).unwrap();
                asm.test(ah, 4).unwrap();
                asm.jnz(again).unwrap();
                let out = check(
                    input(
                        &asm.assemble(CODE).unwrap(),
                        Some(a),
                        Some(number(3)),
                        0x37f,
                        2,
                        64,
                    ),
                    EXCEPTIONS | C2,
                    CpuMode::Long64,
                );
                let remainder = if exponent % 2 == 0 {
                    1
                } else if nearest {
                    -1
                } else {
                    2
                };
                assert_eq!(
                    out.cpu.st[0],
                    number(if sign != 0 { -remainder } else { remainder })
                );
                assert_eq!(env(&out).0 & (EXCEPTIONS | C2), 0);
            }
        }
    }
}

#[test]
fn fprem1_nearest_even_quotient_and_exact_remainder() {
    // SDM Vol 2A §3.2 FPREM1: Q2 -> C0, Q1 -> C3, Q0 -> C1; exact, RC independent.
    for (a, b, rem, q) in [
        (7, 2, -1, 4),
        (5, 2, 1, 2),
        (3, 2, -1, 2),
        (11, 2, -1, 6),
        (15, 2, -1, 8),
        (2, 2, 0, 1),
        (6, 2, 0, 3),
        (10, 2, 0, 5),
        (14, 2, 0, 7),
    ] {
        for sign in [1, -1] {
            for rc in 0..4 {
                let out = check(
                    input(
                        &[0xd9, 0xf5],
                        Some(number(a * sign)),
                        Some(number(b)),
                        0x037f | rc << 10,
                        2,
                        64,
                    ),
                    EXCEPTIONS | CODES,
                    CpuMode::Long64,
                );
                assert_eq!(
                    out.cpu.st[0],
                    if rem == 0 && sign < 0 {
                        enc(0, 0x8000)
                    } else {
                        number(rem * sign)
                    }
                );
                let codes = (((q & 4 != 0) as u16) * C0)
                    | (((q & 2 != 0) as u16) * C3)
                    | (((q & 1 != 0) as u16) * C1);
                assert_eq!(env(&out).0 & (CODES | EXCEPTIONS), codes);
            }
        }
    }
    for a in classes().into_iter().map(Some).chain([None]) {
        for b in classes().into_iter().map(Some).chain([None]) {
            run(&[0xd9, 0xf5], a, b, C2 | C1);
        }
    }
    // Exponent differences 63 (complete) and 64+ (partial) straddle the SDM
    // threshold. 2^n mod 3 = (-1)^n for the nearest-integer remainder.
    for exponent in [63, 64, 65, 127, 1024, 16383] {
        let a = enc(1 << 63, (16383 + exponent) as u16);
        let once = check_with_native(
            input(&[0xd9, 0xf5], Some(a), Some(number(3)), 0x037f, 2, 64),
            EXCEPTIONS | C2 | C1,
            CpuMode::Long64,
            exponent - 1 < 64,
        );
        assert_eq!(env(&once).0 & C2, if exponent > 64 { C2 } else { 0 });
        // Partial results may differ with the implementation-dependent N (SDM
        // Vol 2A §3.2 FPREM1); compare the final result against hardware instead.
        let mut asm = CodeAssembler::new(64).unwrap();
        let mut again = asm.create_label();
        asm.set_label(&mut again).unwrap();
        asm.fprem1().unwrap();
        asm.fnstsw(ax).unwrap();
        asm.test(ah, 4).unwrap();
        asm.jnz(again).unwrap();
        let op = asm.assemble(CODE).unwrap(); // position-independent relative branch
        let out = run(&op, Some(a), Some(number(3)), CODES);
        assert_eq!(
            out.cpu.st[0],
            number(if exponent % 2 == 0 { 1 } else { -1 })
        );
        assert_eq!(env(&out).0 & (EXCEPTIONS | C2), 0);
    }
}

#[test]
fn fscale_truncates_and_preserves_extended_precision() {
    // SDM Vol 2A §3.2 FSCALE Table 3-36; PC does not narrow its significand.
    for pc in [0, 2, 3] {
        for rc in 0..4 {
            for a in classes().into_iter().chain([
                enc(u64::MAX, 0x7ffe),
                enc(1 << 63, 1),
                enc(1 << 63 | 1, 1),
            ]) {
                for b in classes().into_iter().chain([
                    number(20000),
                    number(-20000),
                    enc(0xe000_0000_0000_0000, 0x3fff),
                ]) {
                    check(
                        input(
                            &[0xd9, 0xfd],
                            Some(a),
                            Some(b),
                            0x7f | pc << 8 | rc << 10,
                            2,
                            64,
                        ),
                        EXCEPTIONS | C1,
                        CpuMode::Long64,
                    );
                }
            }
        }
    }
    let a = enc(0x8000_0000_0000_0001, 0x3fff);
    let out = run(
        &[0xd9, 0xfd],
        Some(a),
        Some(enc(0xe000_0000_0000_0000, 0x3fff)),
        C1,
    );
    assert_eq!(out.cpu.st[0], enc(0x8000_0000_0000_0001, 0x4000));
    let out = run(
        &[0xd9, 0xfd],
        Some(a),
        Some(enc(0xe000_0000_0000_0000, 0xbfff)),
        C1,
    );
    assert_eq!(out.cpu.st[0], enc(0x8000_0000_0000_0001, 0x3ffe));
    // SDM Vol 1 §4.9.1.4 Table 4-11 and §4.9.1.5: directed overflow,
    // gradual underflow, ties to even, UE only for tiny AND inexact when masked.
    for rc in 0..4 {
        for sign in [false, true] {
            let se = if sign { 0x8000 } else { 0 };
            let inf = rc == 0 || (rc == 1 && sign) || (rc == 2 && !sign);
            let out = check(
                input(
                    &[0xd9, 0xfd],
                    Some(enc(u64::MAX, 0x7ffe | se)),
                    Some(number(1)),
                    0x037f | rc << 10,
                    2,
                    64,
                ),
                EXCEPTIONS | C1,
                CpuMode::Long64,
            );
            assert_eq!(
                out.cpu.st[0],
                if inf {
                    enc(1 << 63, 0x7fff | se)
                } else {
                    enc(u64::MAX, 0x7ffe | se)
                }
            );
            assert_eq!(
                env(&out).0 & (EXCEPTIONS | C1),
                0x28 | if inf { C1 } else { 0 }
            );
            let up = (rc == 1 && sign) || (rc == 2 && !sign);
            let out = check(
                input(
                    &[0xd9, 0xfd],
                    Some(enc(1, se)),
                    Some(number(-1)),
                    0x037f | rc << 10,
                    2,
                    64,
                ),
                EXCEPTIONS | C1,
                CpuMode::Long64,
            );
            assert_eq!(out.cpu.st[0], enc(u64::from(up), se));
            assert_eq!(
                env(&out).0 & (EXCEPTIONS | C1),
                0x32 | if up { C1 } else { 0 }
            );
        }
        let out = check(
            input(
                &[0xd9, 0xfd],
                Some(enc(1 << 63, 1)),
                Some(number(-1)),
                0x037f | rc << 10,
                2,
                64,
            ),
            EXCEPTIONS | C1,
            CpuMode::Long64,
        );
        assert_eq!(out.cpu.st[0], enc(1 << 62, 0));
        assert_eq!(env(&out).0 & (EXCEPTIONS | C1), 0);
    }
    for (a, b) in [
        (None, None),
        (Some(number(1)), None),
        (None, Some(number(1))),
    ] {
        assert_eq!(
            env(&run(&[0xd9, 0xfd], a, b, C1)).0 & (EXCEPTIONS | C1),
            0x41
        );
    }
}

#[test]
fn fscale_massive_range_exceptions_report_precision_and_rounding() {
    // SDM Vol 1 §§4.9.1.4–4.9.1.6, 8.5.4–8.5.6; Vol 2A §3.2 FSCALE.
    // AMD APM Vol 1 §§6.8.2.7, 6.8.4.1–6.8.4.2, Tables 6-21/6-22;
    // Vol 5 §FSCALE: PE accompanies an inexact register result under either
    // exception mask. Massive unmasked overflow stores infinity (C1=1),
    // massive unmasked underflow stores zero (C1=0), regardless of RC/PC.
    for pc in [0, 2, 3] {
        for rc in 0..4 {
            for sign in [false, true] {
                let se = if sign { 0x8000 } else { 0 };
                for (scale, range) in [(65536, 8), (-65536, 0x10)] {
                    for unmask in [0, range, 0x20, range | 0x20] {
                        let cw = (0x007f | pc << 8 | rc << 10) & !unmask;
                        let out = check(
                            input(
                                &[0xd9, 0xfd],
                                Some(number(if sign { -1 } else { 1 })),
                                Some(number(scale)),
                                cw,
                                2,
                                64,
                            ),
                            EXCEPTIONS | C1,
                            CpuMode::Long64,
                        );
                        let range_unmasked = unmask & range != 0;
                        let directed_up = (rc == 1 && sign) || (rc == 2 && !sign);
                        let (result, up) = if scale > 0 {
                            let inf = range_unmasked || rc == 0 || directed_up;
                            (
                                if inf {
                                    enc(1 << 63, 0x7fff | se)
                                } else {
                                    enc(u64::MAX, 0x7ffe | se)
                                },
                                inf,
                            )
                        } else {
                            let up = !range_unmasked && directed_up;
                            (enc(u64::from(up), se), up)
                        };
                        let context = format!("scale={scale}, sign={sign}, cw={cw:04x}");
                        assert_eq!(out.cpu.st[0], result, "{context}");
                        assert_eq!(out.cpu.st[1], number(scale), "{context}");
                        assert_eq!(out.cpu.fpu_top, 6, "{context}");
                        assert_eq!(
                            env(&out).0 & (EXCEPTIONS | C1),
                            range
                                | 0x20
                                | if up { C1 } else { 0 }
                                | if unmask != 0 { 0x8080 } else { 0 },
                            "{context}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn fcom_fucom_ftst_and_fxam_classes() {
    // SDM Vol 1 §4.9.2: invalid and QNaN responses precede denormal.
    for (op, nan, expected) in [
        (
            [0xd8, 0xd1],
            enc(0xc000_0000_0000_1234, 0x7fff),
            C3 | C2 | C0 | 1,
        ),
        (
            [0xdd, 0xe1],
            enc(0xc000_0000_0000_1234, 0x7fff),
            C3 | C2 | C0,
        ),
        (
            [0xdd, 0xe1],
            enc(0x8000_0000_0000_1234, 0x7fff),
            C3 | C2 | C0 | 1,
        ),
    ] {
        assert_eq!(
            env(&run(&op, Some(nan), Some(enc(1, 0)), CODES)).0 & (CODES | EXCEPTIONS),
            expected
        );
    }
    for op in [[0xd8, 0xd1], [0xdd, 0xe1]] {
        for (a, b, codes) in [
            (number(1), number(2), C0),
            (number(3), number(2), 0),
            (number(0), enc(0, 0x8000), C3),
            (number(2), number(2), C3),
            (enc(1, 0), number(1), C0 | 2),
            (enc(1 << 63, 0x3ffe), number(0), 0),
            (enc(1 << 63, 0xbffe), number(0), C0),
        ] {
            assert_eq!(
                env(&run(&op, Some(a), Some(b), CODES)).0 & (CODES | EXCEPTIONS),
                codes
            );
        }
    }
    for (op, unordered, pops) in [
        (&[0xd8, 0xd1][..], false, 0),
        (&[0xd8, 0xd9], false, 1),
        (&[0xde, 0xd9], false, 2),
        (&[0xdd, 0xe1], true, 0),
        (&[0xdd, 0xe9], true, 1),
        (&[0xda, 0xe9], true, 2),
    ] {
        for a in classes().into_iter().map(Some).chain([None]) {
            for b in classes().into_iter().map(Some).chain([None]) {
                let out = run(op, a, b, CODES);
                if let Some(a) = a {
                    if b == Some(number(3)) && a[8..] == [0xff, 0x7f] {
                        let nan = u64::from_le_bytes(a[..8].try_into().unwrap());
                        if nan > 1 << 63 {
                            assert_eq!(
                                env(&out).0 & (CODES | 1),
                                C3 | C2 | C0 | u16::from(!unordered || nan & (1 << 62) == 0)
                            );
                        }
                    }
                }
                if a.is_some() && b.is_some() {
                    assert_eq!(out.cpu.fpu_top, (6 + pops) & 7);
                }
            }
        }
    }
    for a in classes().into_iter().map(Some).chain([None]) {
        run(&[0xd9, 0xe4], a, None, CODES);
    }
    for (a, codes) in [
        (number(1), 0),
        (number(-1), C0),
        (number(0), C3),
        (enc(0, 0x8000), C3),
        (enc(1, 0), 2),
        (enc(0xc000_0000_0000_1234, 0x7fff), C0 | C2 | C3 | 1),
    ] {
        assert_eq!(
            env(&run(&[0xd9, 0xe4], Some(a), None, CODES)).0 & (CODES | EXCEPTIONS),
            codes
        );
    }
    // SDM Vol 2A §3.2 FXAM Table 3-44, including sign of an empty register.
    for (a, codes) in [
        (number(3), C2),
        (number(0), C3),
        (enc(1, 0), C3 | C2),
        (enc(1 << 63, 0x7fff), C2 | C0),
        (enc(0xc000_0000_0000_1234, 0x7fff), C0),
        (enc(0x8000_0000_0000_1234, 0x7fff), C0),
        (enc(1, 0x3fff), 0),
    ] {
        for sign in [0, 0x80] {
            let mut a = a;
            a[9] |= sign;
            let out = run(&[0xd9, 0xe5], Some(a), None, CODES);
            assert_eq!(
                env(&out).0 & (CODES | EXCEPTIONS),
                codes | if sign != 0 { C1 } else { 0 }
            );
        }
    }
    let out = run(&[0xd9, 0xe5], None, None, CODES);
    assert_eq!(env(&out).0 & (CODES | EXCEPTIONS) & !C1, C3 | C0);
    // Mark a negative register empty, then examine it: C1 still reads its sign.
    let mut p = input(&[0xd9, 0xe5], None, Some(number(-3)), 0x037f, 2, 64);
    p.mem_init[1].bytes[100..102].copy_from_slice(&0x3800u16.to_le_bytes());
    p.mem_init[1].bytes[104..106].copy_from_slice(&0xffffu16.to_le_bytes());
    let out = check(p, EXCEPTIONS | CODES, CpuMode::Long64);
    assert_eq!(env(&out).0 & (CODES | EXCEPTIONS), C3 | C1 | C0);

    // SDM Vol 2A §3.2 FCOM: m32/m64, including a signaling NaN whose
    // quiet bit must survive widening until the compare reports IE.
    for width in [4, 8] {
        let values: Vec<(u64, u16)> = if width == 4 {
            vec![
                (2f32.to_bits() as u64, C0),
                (1f32.to_bits() as u64, C3),
                (0, 0),
                (0x8000_0000, 0),
                (1, 2),
                (0x7f80_0000, C0),
                (0xff80_0000, 0),
                (0x7fc0_1234, C3 | C2 | C0 | 1),
                (0x7f80_1234, C3 | C2 | C0 | 1),
            ]
        } else {
            vec![
                (2f64.to_bits(), C0),
                (1f64.to_bits(), C3),
                (0, 0),
                (1 << 63, 0),
                (1, 2),
                (f64::INFINITY.to_bits(), C0),
                (f64::NEG_INFINITY.to_bits(), 0),
                (0x7ff8_0000_0000_1234, C3 | C2 | C0 | 1),
                (0x7ff0_0000_0000_1234, C3 | C2 | C0 | 1),
            ]
        };
        for pop in [false, true] {
            let mut op = vec![0x48, 0xb8]; // mov rax, memory operand
            op.extend_from_slice(&(DATA + 32).to_le_bytes());
            op.extend_from_slice(&[
                if width == 4 { 0xd8 } else { 0xdc },
                if pop { 0x18 } else { 0x10 },
            ]);
            for (bits, expected) in &values {
                let mut p = input(&op, Some(number(1)), None, 0x037f, 2, 64);
                p.mem_init[1].bytes[32..32 + width].copy_from_slice(&bits.to_le_bytes()[..width]);
                let out = check(p, EXCEPTIONS | CODES, CpuMode::Long64);
                assert_eq!(env(&out).0 & (EXCEPTIONS | CODES), *expected);
                assert_eq!(out.cpu.fpu_top, if pop { 0 } else { 7 });
            }
        }
    }
}

#[test]
fn x87_new_encodings_lift_in_both_modes() {
    let mut forms = vec![
        vec![0xd9, 0xfa],
        vec![0xd9, 0xf5],
        vec![0xd9, 0xfd],
        vec![0xd9, 0xe4],
        vec![0xd9, 0xe5],
        vec![0xde, 0xd9],
        vec![0xda, 0xe9],
    ];
    for i in 0..8 {
        for (prefix, bases) in [
            (0xda, &[0xc0, 0xc8, 0xd0, 0xd8][..]),
            (0xdb, &[0xc0, 0xc8, 0xd0, 0xd8]),
            (0xd8, &[0xd0, 0xd8]),
            (0xdc, &[0xd0, 0xd8]),
            (0xdd, &[0xe0, 0xe8]),
            (0xde, &[0xd0]),
        ] {
            for base in bases {
                forms.push(vec![prefix, base + i]);
            }
        }
    }
    for prefix in [0xd8, 0xdc] {
        for group in [0x10, 0x18] {
            forms.push(vec![prefix, group]);
        }
    }
    let mut missing = Vec::new();
    for mode in [CpuMode::Long64, CpuMode::Compat32] {
        for form in &forms {
            let mut mem = x86jit_core::Memory::new(x86jit_core::MemoryModel::Flat { size: 4096 });
            mem.map(
                0,
                4096,
                x86jit_core::Prot::RWX,
                x86jit_core::RegionKind::Ram,
            )
            .unwrap();
            mem.write_bytes(0, form).unwrap();
            if x86jit_core::lift::lift_one(&mem, x86jit_core::lift::FetchAddr::flat(0), mode)
                .is_err()
            {
                missing.push(format!("{mode:?} {form:02x?}"));
            }
        }
    }
    assert!(missing.is_empty(), "missing: {missing:?}");
    for op in [
        [0xda, 0xc1],
        [0xdb, 0xc9],
        [0xd9, 0xfa],
        [0xd9, 0xf5],
        [0xd9, 0xfd],
        [0xd8, 0xd1],
        [0xdc, 0xd1],
        [0xdc, 0xd9],
        [0xde, 0xd1],
        [0xde, 0xd9],
        [0xdd, 0xe1],
        [0xdd, 0xe9],
        [0xda, 0xe9],
        [0xd9, 0xe4],
        [0xd9, 0xe5],
    ] {
        for (mode, bits) in [(CpuMode::Long64, 64), (CpuMode::Compat32, 32)] {
            check(
                input(&op, Some(number(3)), Some(number(2)), 0x037f, 1, bits),
                EXCEPTIONS | CODES,
                mode,
            );
        }
    }
}

#[test]
fn new_x87_unmasked_exceptions_commit_per_class_and_defer_mf() {
    // SDM Vol 1 §4.9.2, §8.5.1.1–§8.5.6 and §8.6: pre-operation faults
    // retain operands; post-operation faults store their rounded/biased result.
    let mut cases = vec![
        ([0xda, 0xc1], Some(number(1)), None, 1, 0x41),
        ([0xd9, 0xfa], Some(number(-1)), None, 1, 1),
        ([0xd9, 0xfa], Some(enc(1, 0)), None, 2, 2),
        ([0xd9, 0xfa], Some(number(2)), None, 0x20, 0x20),
        (
            [0xd9, 0xfd],
            Some(enc(u64::MAX, 0x7ffe)),
            Some(number(1)),
            8,
            8,
        ),
        (
            [0xd9, 0xfd],
            Some(enc(1 << 63, 1)),
            Some(number(-1)),
            0x10,
            0x10,
        ),
        ([0xd9, 0xf5], Some(number(1)), Some(number(0)), 1, 1),
        ([0xd9, 0xf5], Some(enc(1, 0)), Some(number(1)), 2, 2),
        (
            [0xd8, 0xd1],
            Some(enc(0xc000_0000_0000_1234, 0x7fff)),
            Some(number(1)),
            1,
            1,
        ),
        ([0xde, 0xd9], Some(number(1)), None, 1, 0x41),
        (
            [0xdd, 0xe9],
            Some(enc(0x8000_0000_0000_1234, 0x7fff)),
            Some(number(1)),
            1,
            1,
        ),
        ([0xda, 0xe9], Some(number(1)), Some(enc(1, 0)), 2, 2),
        ([0xd9, 0xe4], None, None, 1, 0x41),
        ([0xd9, 0xfd], Some(number(1)), Some(number(65536)), 8, 0x28),
        (
            [0xd9, 0xfd],
            Some(number(1)),
            Some(number(-65536)),
            0x10,
            0x30,
        ),
        (
            [0xd9, 0xfd],
            Some(enc(u64::MAX, 0x7ffe)),
            Some(number(1)),
            0x20,
            0x28,
        ),
        ([0xd9, 0xfd], Some(enc(1, 0)), Some(number(-1)), 0x20, 0x32),
        ([0xd9, 0xf5], Some(enc(3, 0)), Some(enc(2, 0)), 0x10, 0x12),
    ];
    for base in [0xc1, 0xc9, 0xd1, 0xd9] {
        for byte in [0xda, 0xdb] {
            cases.push(([byte, base], Some(number(1)), None, 1, 0x41));
        }
    }
    for (op, a, b, unmask, expected) in cases {
        let mut p = input(&op, a, b, 0x037f & !unmask, 2, 64);
        let comparison = matches!(
            op,
            [0xd8, 0xd1] | [0xde, 0xd9] | [0xdd, 0xe9] | [0xda, 0xe9] | [0xd9, 0xe4]
        );
        if comparison {
            seed_codes(
                &mut p,
                if b.is_some() {
                    6
                } else if a.is_some() {
                    7
                } else {
                    0
                },
                C0 | C1 | C2,
            );
        }
        let result = match (op, unmask) {
            ([0xd9, 0xfa], 0x20) => Some(enc(0xb504_f333_f9de_6484, 0x3fff)),
            ([0xd9, 0xfd], 8) => Some(if b == Some(number(65536)) {
                enc(1 << 63, 0x7fff)
            } else {
                enc(u64::MAX, 0x1fff)
            }),
            ([0xd9, 0xfd], 0x10) => Some(if b == Some(number(-65536)) {
                number(0)
            } else {
                enc(1 << 63, 0x6000)
            }),
            ([0xd9, 0xfd], 0x20) => Some(if a == Some(enc(u64::MAX, 0x7ffe)) {
                enc(1 << 63, 0x7fff)
            } else {
                number(0)
            }),
            ([0xd9, 0xf5], 0x10) => Some(enc(1 << 63, 0xdfc2)),
            _ => a,
        };
        // FNSTENV saves pending status without waiting, so these unmasked
        // cases can also be witnessed natively without delivering SIGFPE.
        // SDM Vol 2A §3.2 FCOM/FUCOM, Operation gates unordered codes on
        // IM=1, and Vol 1 §8.5.1.2 sets the codes only for a masked #IA;
        // Vol 1 §§4.9.2, 8.6 abandon an unmasked pre-operation fault.
        // Measured on an AMD Zen 4 CPU, whose APM Vol 5 FCOMx page states the
        // unordered result without an IM condition: native FCOM QNaN, ST(1)=1,
        // CW=0x037e, seeded TOP=6 and C0|C1|C2 gives SW=0xF581 versus the SDM
        // response 0xB581. The engine follows the SDM. Exclude only
        // native C0/C2/C3 for unmasked invalid comparisons; retain C1, all
        // exception bits, TOP, tags, operands and the full interp/JIT checks.
        // FUCOMPP's unmasked denormal case still compares all condition codes.
        let native_codes = if comparison && unmask != 1 { CODES } else { C1 };
        let exact_scale_overflow = op == [0xd9, 0xfd]
            && unmask == 8
            && a == Some(enc(u64::MAX, 0x7ffe))
            && b == Some(number(1));
        // SDM Vol 1 §§4.9.1.4, 8.5.4, 8.5.6; Vol 2A §3.2 FSCALE:
        // the unmasked result is biased by 2^-24576 and rounded to 64 bits.
        // Here only the exponent changes: enc(u64::MAX, 0x1fff) is exact,
        // so PE=0 and C1=0. AMD APM Vol 1 §§6.8.2.7, 6.8.4.2, Table 6-22,
        // and Vol 5 §FSCALE give the same rounding and precision rules.
        // Measured on AMD Ryzen 7 7840HS (Zen 4): SW=0xB2A8 versus the
        // manual response 0xB088. Exclude only native PE/C1 for this input;
        // retain OE, ES/B, TOP, tags, operands and full interp/JIT checks.
        let native_mask = (EXCEPTIONS | native_codes)
            & if exact_scale_overflow {
                !(0x20 | C1)
            } else {
                u16::MAX
            };
        let observed = check_with_native_mask(
            p.clone(),
            EXCEPTIONS | if comparison { CODES } else { C1 },
            CpuMode::Long64,
            true,
            native_mask,
        );
        assert_eq!(env(&observed).0 & EXCEPTIONS, expected | 0x8080);
        if exact_scale_overflow {
            assert_eq!(env(&observed).0 & C1, 0);
        }
        if op == [0xd9, 0xfd] && matches!(b, Some(v) if v == number(65536) || v == number(-65536)) {
            assert_eq!(env(&observed).0 & C1, if expected == 0x28 { C1 } else { 0 });
        }
        if comparison {
            assert_eq!(
                env(&observed).0 & CODES,
                if unmask == 2 { 0 } else { C0 | C2 }
            );
        }
        if let Some(result) = result {
            assert_eq!(observed.cpu.st[0], result);
        }
        let code = &mut p.mem_init[0].bytes;
        let mut decoder = iced_x86::Decoder::with_ip(64, code, CODE, 0);
        let end = decoder
            .iter()
            .filter(|i| i.mnemonic() == iced_x86::Mnemonic::Fnstenv)
            .last()
            .unwrap()
            .ip();
        code.truncate((end - CODE) as usize);
        let mut tail = CodeAssembler::new(64).unwrap();
        tail.fnstsw(word_ptr(DATA + 80)).unwrap();
        let marker = end + tail.assemble(end).unwrap().len() as u64;
        tail.fsqrt().unwrap();
        tail.hlt().unwrap();
        code.extend(tail.assemble(end).unwrap());
        for backend in [
            Box::new(InterpreterBackend) as Box<dyn x86jit_core::Backend>,
            Box::new(x86jit_cranelift::JitBackend::new()),
        ] {
            let out = x86jit_tests::oracle::run_with_backend(&p, backend);
            assert_eq!(
                out.exit,
                ExitKind::Exception {
                    addr: marker,
                    vector: 16
                },
                "op={op:02x?}"
            );
            assert_eq!(out.cpu.rip, marker);
            let data = &out.mem.iter().find(|m| m.addr == DATA).unwrap().bytes;
            let sw = u16::from_le_bytes([data[80], data[81]]);
            assert_eq!(sw & EXCEPTIONS, expected | 0x8080, "op={op:02x?}");
            if exact_scale_overflow {
                assert_eq!(sw & C1, 0, "op={op:02x?}");
            }
            if op == [0xd9, 0xfd]
                && matches!(b, Some(v) if v == number(65536) || v == number(-65536))
            {
                assert_eq!(sw & C1, if expected == 0x28 { C1 } else { 0 });
            }
            if comparison {
                assert_eq!(
                    sw & CODES,
                    if unmask == 2 { 0 } else { C0 | C2 },
                    "op={op:02x?}"
                );
            }
            if let Some(result) = result {
                assert_eq!(out.cpu.st[0], result);
            }
            if let Some(b) = b {
                assert_eq!(out.cpu.st[1], b);
            }
            assert_eq!(
                out.cpu.fpu_top,
                if b.is_some() {
                    6
                } else if a.is_some() {
                    7
                } else {
                    0
                }
            );
        }
    }
}

// SDM Vol 2A §3.2 FCOM/FUCOM/FICOM/FTST/FCOMI/FUCOMI, Operation:
// the relation CASE is unconditional; only invalid operands gate it on IM.
// Vol 1 §8.5.2 retains TOP and source operands on an unmasked #D, and §8.6
// defers #MF. AMD APM Vol 5 §FCOMx/§FUCOMx/§FICOMx/§FTST/§FCOMIx/§FUCOMIx,
// x87 Condition Code and rFLAGS Affected tables, give the same relation bits.
fn check_unmasked_denormal_compares(jit: bool) {
    let mut cases = Vec::new();
    for op in [
        [0xd8, 0xd1],
        [0xd8, 0xd9],
        [0xde, 0xd9], // FCOM/FCOMP/FCOMPP
        [0xdd, 0xe1],
        [0xdd, 0xe9],
        [0xda, 0xe9], // FUCOM/FUCOMP/FUCOMPP
        [0xdb, 0xf1],
        [0xdf, 0xf1], // FCOMI/FCOMIP
        [0xdb, 0xe9],
        [0xdf, 0xe9], // FUCOMI/FUCOMIP
    ] {
        for (a, b, codes) in [
            (number(1), enc(1, 0), 0),
            (enc(1, 0), number(1), C0),
            (enc(1, 0), enc(1, 0), C3),
        ] {
            cases.push((op.to_vec(), a, Some(b), codes, false));
        }
    }
    for (a, codes) in [(enc(1, 0), 0), (enc(1, 0x8000), C0)] {
        cases.push((vec![0xd9, 0xe4], a, None, codes, false)); // FTST
        for byte in [0xda, 0xde, 0xd8, 0xdc] {
            for modrm in [0x14, 0x1c] {
                // FICOM/FICOMP and FCOM/FCOMP memory
                let mut op = vec![byte, modrm, 0x25];
                op.extend_from_slice(&((DATA + 32) as u32).to_le_bytes());
                if matches!(byte, 0xd8 | 0xdc) && codes == 0 {
                    cases.push((op.clone(), number(1), None, 0, true));
                }
                cases.push((op, a, None, codes, false));
            }
        }
    }
    for (op, a, b, codes, denormal_memory) in cases {
        let integer_flags = matches!(op[..2], [0xdb | 0xdf, 0xe9 | 0xf1]);
        let top = if b.is_some() { 6 } else { 7 };
        let mut p = input(&op, Some(a), b, 0x037d, 0x45, 64);
        if denormal_memory {
            p.mem_init[1].bytes[32..40].copy_from_slice(&1u64.to_le_bytes());
        }
        seed_codes(&mut p, top, C0 | C1 | C2);
        let run = |p: &VectorInput| {
            let backend: Box<dyn x86jit_core::Backend> = if jit {
                Box::new(x86jit_cranelift::JitBackend::new())
            } else {
                Box::new(InterpreterBackend)
            };
            x86jit_tests::oracle::run_with_backend(p, backend)
        };
        let verify = |out: &RunOutcome, codes_mask: u16| {
            assert_eq!(out.exit, ExitKind::Hlt, "op={op:02x?}");
            let (sw, tw) = env(out);
            assert_eq!(sw & EXCEPTIONS, 0x8082, "op={op:02x?}");
            assert_eq!(sw & 0x3800, top << 11, "op={op:02x?}");
            assert_eq!(
                sw & codes_mask,
                (if integer_flags { C0 | C2 } else { codes }) & codes_mask,
                "op={op:02x?}"
            );
            assert_eq!(out.cpu.st[0], a, "op={op:02x?}");
            if let Some(b) = b {
                assert_eq!(out.cpu.st[1], b, "op={op:02x?}");
            }
            // No pop may mark either input empty (SDM Vol 1 §8.5.2).
            assert_ne!((tw >> (2 * top)) & 3, 3, "op={op:02x?}");
            if b.is_some() {
                assert_ne!((tw >> (2 * (top + 1))) & 3, 3, "op={op:02x?}");
            }
            if integer_flags {
                assert_eq!(
                    (out.cpu.flags.zf, out.cpu.flags.pf, out.cpu.flags.cf),
                    (codes & C3 != 0, false, codes & C0 != 0),
                    "op={op:02x?}"
                );
            }
        };
        verify(&run(&p), CODES);
        #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
        if !jit {
            // SDM Vol 2A §3.2 FCOMI/FUCOMI, FPU Flags Affected: C1 is
            // cleared, including on unmasked #D. Measured on AMD Ryzen 7
            // 7840HS (Zen 4), FCOMI [db, f1], CW=0x037d, seeded C0|C1|C2:
            // native CODES=0x700 versus the SDM/engine 0x500. AMD APM Vol 5
            // §FCOMIx/§FUCOMIx only specifies C1=0 for stack underflow.
            // Exclude only native C1 for the integer-flag compare family;
            // retain relation flags, other codes, exceptions, TOP and operands.
            verify(
                &x86jit_tests::native::run_native(&p).expect("native unmasked #D compare"),
                if integer_flags { CODES & !C1 } else { CODES },
            );
        }

        let code = &mut p.mem_init[0].bytes;
        let mut decoder = iced_x86::Decoder::with_ip(64, code, CODE, 0);
        let end = decoder
            .iter()
            .filter(|i| i.mnemonic() == iced_x86::Mnemonic::Fnstenv)
            .last()
            .unwrap()
            .ip();
        code.truncate((end - CODE) as usize);
        let mut tail = CodeAssembler::new(64).unwrap();
        tail.fnstsw(word_ptr(DATA + 80)).unwrap();
        let marker = end + tail.assemble(end).unwrap().len() as u64;
        tail.wait().unwrap();
        tail.hlt().unwrap();
        code.extend(tail.assemble(end).unwrap());
        let out = run(&p);
        assert_eq!(
            out.exit,
            ExitKind::Exception {
                addr: marker,
                vector: 16
            },
            "op={op:02x?}"
        );
        assert_eq!(out.cpu.rip, marker);
        assert_eq!(out.cpu.fpu_top as u16, top, "op={op:02x?}");
        assert_eq!(out.cpu.st[0], a, "op={op:02x?}");
        if let Some(b) = b {
            assert_eq!(out.cpu.st[1], b, "op={op:02x?}");
        }
        let data = &out.mem.iter().find(|m| m.addr == DATA).unwrap().bytes;
        let sw = u16::from_le_bytes([data[80], data[81]]);
        assert_eq!(sw & EXCEPTIONS, 0x8082, "op={op:02x?}");
        assert_eq!(
            sw & CODES,
            if integer_flags { C0 | C2 } else { codes },
            "op={op:02x?}"
        );
        if integer_flags {
            assert_eq!(
                (out.cpu.flags.zf, out.cpu.flags.pf, out.cpu.flags.cf),
                (codes & C3 != 0, false, codes & C0 != 0),
                "op={op:02x?}"
            );
        }
    }
}

#[test]
fn x87_compare_unmasked_denormal_interp() {
    check_unmasked_denormal_compares(false);
}

#[test]
fn x87_compare_unmasked_denormal_jit() {
    check_unmasked_denormal_compares(true);
}
