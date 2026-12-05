//! SDM Vol 1 §4.8.4.1 Table 4-9, §§8.1.3.2, 8.1.5.2, 8.5.4–8.5.6;
//! Vol 2A §3.3 FST/FSTP, FIST/FISTP, FISTTP, FBSTP.
//! Expected bytes are derived from the destination grids; Linux also runs the CPU oracle.
use iced_x86::code_asm::*;
use x86jit_core::{Backend, InterpreterBackend};
use x86jit_tests::oracle::{run_with_backend, RunOutcome, VectorInput};
use x86jit_tests::vector::{ExitKind, MemChunk, MemKind, RunSpec};

const CODE: u64 = 0x21_0000;
const DATA: u64 = 0x22_0000;
const DEST: usize = 32;
const SW: usize = 80;
const STATUS: u16 = 0x82ff;

fn enc(sig: u64, exp: i32, negative: bool) -> [u8; 10] {
    let mut b = [0; 10];
    b[..8].copy_from_slice(&sig.to_le_bytes());
    b[8..].copy_from_slice(&((exp as u16) | (u16::from(negative) << 15)).to_le_bytes());
    b
}

#[derive(Clone, Copy, Debug)]
enum Store {
    Real(usize, bool),
    Int(usize, bool),
}

fn program(value: [u8; 10], cw: u16, store: Store, arithmetic: u8) -> VectorInput {
    let mut a = CodeAssembler::new(64).unwrap();
    a.fninit().unwrap();
    a.fldcw(word_ptr(DATA + 64)).unwrap();
    a.fld(tbyte_ptr(DATA)).unwrap();
    // Exact stores must clear a previous roundup indicator too.
    a.fnstenv(dword_ptr(DATA + 96)).unwrap();
    a.or(word_ptr(DATA + 100), 0x200).unwrap();
    a.fldenv(dword_ptr(DATA + 96)).unwrap();
    if arithmetic == 1 {
        a.fdiv(qword_ptr(DATA + 16)).unwrap();
    } else if arithmetic == 2 {
        a.fld(tbyte_ptr(DATA + 16)).unwrap();
        a.fmulp(st1, st0).unwrap();
    }
    a.fnstsw(word_ptr(DATA + SW as u64 + 2)).unwrap();
    match store {
        Store::Real(4, false) => a.fst(dword_ptr(DATA + DEST as u64)),
        Store::Real(4, true) => a.fstp(dword_ptr(DATA + DEST as u64)),
        Store::Real(8, false) => a.fst(qword_ptr(DATA + DEST as u64)),
        Store::Real(8, true) => a.fstp(qword_ptr(DATA + DEST as u64)),
        Store::Real(10, true) => a.fstp(tbyte_ptr(DATA + DEST as u64)),
        Store::Int(2, false) => a.fistp(word_ptr(DATA + DEST as u64)),
        Store::Int(4, false) => a.fistp(dword_ptr(DATA + DEST as u64)),
        Store::Int(8, false) => a.fistp(qword_ptr(DATA + DEST as u64)),
        Store::Int(2, true) => a.fisttp(word_ptr(DATA + DEST as u64)),
        Store::Int(4, true) => a.fisttp(dword_ptr(DATA + DEST as u64)),
        Store::Int(8, true) => a.fisttp(qword_ptr(DATA + DEST as u64)),
        _ => unreachable!(),
    }
    .unwrap();
    a.fnstsw(word_ptr(DATA + SW as u64)).unwrap();
    a.hlt().unwrap();
    let mut page = vec![0; 4096];
    page[..10].copy_from_slice(&value);
    page[16..24].copy_from_slice(&4.0f64.to_le_bytes());
    if arithmetic == 2 {
        page[16..26].copy_from_slice(&enc(0x8000_0000_0000_0001, 0x3ffd, false));
    }
    page[DEST..DEST + 10].fill(0xa5);
    page[64..66].copy_from_slice(&cw.to_le_bytes());
    VectorInput {
        cpu_init: Default::default(),
        mem_init: vec![
            MemChunk {
                addr: CODE,
                bytes: a.assemble(CODE).unwrap(),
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

fn data(out: &RunOutcome) -> &[u8] {
    &out.mem.iter().find(|m| m.addr == DATA).unwrap().bytes
}
fn sw(out: &RunOutcome, offset: usize) -> u16 {
    u16::from_le_bytes(data(out)[offset..offset + 2].try_into().unwrap())
}
fn check(p: &VectorInput, backend: fn() -> Box<dyn Backend>, case: &str) -> RunOutcome {
    let out = run_with_backend(p, backend());
    assert_eq!(out.exit, ExitKind::Hlt, "{case}");
    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    {
        let native = x86jit_tests::native::run_native(p)
            .unwrap_or_else(|| panic!("{case}: native run unavailable"));
        assert_eq!(native.exit, ExitKind::Hlt, "{case}: native exit");
        assert_eq!(
            &data(&out)[DEST..DEST + 10],
            &data(&native)[DEST..DEST + 10],
            "{case}: native bytes"
        );
        for offset in [SW, SW + 2] {
            assert_eq!(
                sw(&out, offset) & (STATUS | 0x3800),
                sw(&native, offset) & (STATUS | 0x3800),
                "{case}: native SW at {offset}"
            );
        }
        assert_eq!(out.cpu.fpu_top, native.cpu.fpu_top, "{case}: native TOP");
    }
    out
}

fn away(rc: u16, negative: bool) -> bool {
    (rc == 1 && negative) || (rc == 2 && !negative)
}

fn real_stores(backend: fn() -> Box<dyn Backend>, destination_width: usize) {
    // PC does not govern conversion (Vol 1 §8.1.5.2); no intermediate f64.
    for (width, low, source) in [
        (8, 0x3ff0_0000_0000_0000u64, 0x8000_0000_0000_0001),
        (4, 0x3f80_0000, 0x8000_0080_0000_0008), // 1 + 2^-24 + 2^-60: above the f32 tie
    ] {
        if width != destination_width {
            continue;
        }
        for pc in [0, 2, 3] {
            for rc in 0..4 {
                for negative in [false, true] {
                    for pop in [false, true] {
                        for unmask in [false, true] {
                            let cw =
                                (0x003f | pc << 8 | rc << 10) & if unmask { !0x20 } else { !0 };
                            let up = away(rc, negative) || (rc == 0 && width == 4);
                            let sign = u64::from(negative) << (width * 8 - 1);
                            let expected = sign | (low + u64::from(up));
                            let case = format!("real m{width} above-tie rc={rc} pc={pc} negative={negative} pop={pop} unmask-P={unmask}");
                            let p = program(
                                enc(source, 0x3fff, negative),
                                cw,
                                Store::Real(width, pop),
                                0,
                            );
                            let out = check(&p, backend, &case);
                            assert_eq!(
                                &data(&out)[DEST..DEST + width],
                                &expected.to_le_bytes()[..width],
                                "{case}: bits"
                            );
                            assert_eq!(
                                sw(&out, SW) & STATUS,
                                0x20 | (u16::from(up) << 9) | if unmask { 0x8080 } else { 0 },
                                "{case}: PE/C1"
                            );
                            assert_eq!(out.cpu.fpu_top, if pop { 0 } else { 7 }, "{case}: pop");
                            if !pop {
                                assert_eq!(
                                    out.cpu.st[0],
                                    enc(source, 0x3fff, negative),
                                    "{case}: source unchanged"
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}

fn denormal_arithmetic(backend: fn() -> Box<dyn Backend>) {
    // SDM Vol 1 §8.1.5.2 p. 8-8 and §4.8.3.2 pp. 4-15–4-16;
    // AMD APM Vol 1 §6.3.5 p. 309, §6.3.3.2 pp. 303–304:
    // reduced precision zeros the unused right-hand bits; denormalization
    // consumes the field's leading bits. DERIVED: m80 steps are 2^40, 2^11,
    // and 1 for PC=24, 53, and 64, even with two leading zeros after /4.
    for pc in [0u16, 2, 3] {
        for rc in 0..4 {
            for negative in [false, true] {
                let step = match pc {
                    0 => 1 << 40,
                    2 => 1 << 11,
                    _ => 1,
                };
                for (name, extra, nearest_up, inexact) in [
                    ("below-tie", 1, false, true),
                    ("tie-even", 2 * step, false, true),
                    ("above-tie", 2 * step + 1, true, true),
                    ("exact", 4 * step, false, false),
                ] {
                    let up = inexact && (away(rc, negative) || (rc == 0 && nearest_up));
                    let expected = enc(
                        0x2000_0000_0000_0000 + if up || !inexact { step } else { 0 },
                        0,
                        negative,
                    );
                    let case = format!(
                        "denormal arithmetic /4 {name} rc={rc} pc={pc} negative={negative}"
                    );
                    let p = program(
                        enc(0x8000_0000_0000_0000 + extra, 1, negative),
                        0x003f | pc << 8 | rc << 10,
                        Store::Real(10, true),
                        1,
                    );
                    let out = check(&p, backend, &case);
                    assert_eq!(&data(&out)[DEST..DEST + 10], &expected, "{case}: result");
                    assert_eq!(
                        sw(&out, SW + 2) & STATUS,
                        if inexact {
                            0x30 | (u16::from(up) << 9)
                        } else {
                            0
                        },
                        "{case}: arithmetic UE/PE/C1"
                    );
                    assert_eq!(
                        sw(&out, SW) & 0x3f,
                        if inexact { 0x30 } else { 0 },
                        "{case}: store preserves flags"
                    );
                }
            }
        }
    }
}

fn denormal_double_rounding(backend: fn() -> Box<dyn Backend>) {
    // DERIVED: (2^63+1)^2 * 2^(-16384-126) is just above a tie on
    // the extended denormal grid. Rounding first to 64 bits erases that fact.
    for rc in 0..4 {
        for negative in [false, true] {
            let up = rc == 0 || away(rc, negative);
            let case = format!("extended denormal above-tie product rc={rc} negative={negative}");
            let p = program(
                enc(0x8000_0000_0000_0001, 1, negative),
                0x037f | rc << 10,
                Store::Real(10, true),
                2,
            );
            let out = check(&p, backend, &case);
            assert_eq!(
                &data(&out)[DEST..DEST + 10],
                &enc(0x2000_0000_0000_0000 + u64::from(up), 0, negative),
                "{case}: single rounding"
            );
            assert_eq!(
                sw(&out, SW + 2) & STATUS,
                0x30 | (u16::from(up) << 9),
                "{case}: UE/PE/C1"
            );
        }
    }
}

fn range_stores(backend: fn() -> Box<dyn Backend>) {
    for (width, emin, emax, frac_bits) in [(4, -126, 127, 23), (8, -1022, 1023, 52)] {
        for rc in 0..4 {
            for negative in [false, true] {
                for pop in [false, true] {
                    // Exact denormal, inexact denormal, half minimum denormal,
                    // below half, and a finite overflowing source.
                    for (name, exp, sig, rounded, inexact, overflow) in [
                        (
                            "exact-denormal",
                            emin - 1,
                            1u64 << 63,
                            1u64 << (frac_bits - 1),
                            false,
                            false,
                        ),
                        (
                            "inexact-denormal",
                            emin - 1,
                            (1 << 63) + 1,
                            (1 << (frac_bits - 1)) + u64::from(away(rc, negative)),
                            true,
                            false,
                        ),
                        (
                            "half-minimum",
                            emin - frac_bits - 1,
                            1 << 63,
                            u64::from(away(rc, negative)),
                            true,
                            false,
                        ),
                        (
                            "below-half",
                            emin - frac_bits - 2,
                            1 << 63,
                            u64::from(away(rc, negative)),
                            true,
                            false,
                        ),
                        (
                            "extended-denormal",
                            -16445,
                            1 << 63,
                            u64::from(away(rc, negative)),
                            true,
                            false,
                        ),
                        ("overflow", emax + 1, 1 << 63, 0, true, true),
                    ] {
                        for unmask in [false, true] {
                            let range_flag = if overflow { 8 } else { 16 };
                            let cw = (0x037f | rc << 10) & if unmask { !range_flag } else { !0 };
                            let case = format!("{name} m{width} rc={rc} negative={negative} pop={pop} unmask={unmask}");
                            let source = if name == "extended-denormal" {
                                enc(1, 0, negative)
                            } else {
                                enc(sig, exp + 16383, negative)
                            };
                            let p = program(source, cw, Store::Real(width, pop), 0);
                            let out = check(&p, backend, &case);
                            if unmask {
                                assert_eq!(
                                    &data(&out)[DEST..DEST + 10],
                                    &[0xa5; 10],
                                    "{case}: suppressed store"
                                );
                                assert_eq!(
                                    sw(&out, SW) & STATUS,
                                    range_flag | 0x8080,
                                    "{case}: only range exception"
                                );
                                assert_eq!(out.cpu.fpu_top, 7, "{case}: suppressed pop");
                                assert_eq!(out.cpu.st[0], source, "{case}: source unchanged");
                            } else {
                                let up = inexact && (away(rc, negative) || (overflow && rc == 0));
                                let infinity = ((1u64 << (width * 8 - frac_bits as usize - 1)) - 1)
                                    << frac_bits;
                                let magnitude = if overflow {
                                    if up {
                                        infinity
                                    } else {
                                        infinity - 1
                                    }
                                } else {
                                    rounded
                                };
                                let expected = magnitude | u64::from(negative) << (width * 8 - 1);
                                assert_eq!(
                                    &data(&out)[DEST..DEST + width],
                                    &expected.to_le_bytes()[..width],
                                    "{case}: range result"
                                );
                                assert_eq!(
                                    sw(&out, SW) & STATUS,
                                    if inexact {
                                        range_flag | 0x20 | (u16::from(up) << 9)
                                    } else {
                                        0
                                    },
                                    "{case}: range flags"
                                );
                                assert_eq!(out.cpu.fpu_top, if pop { 0 } else { 7 }, "{case}: pop");
                            }
                        }
                    }
                }
            }
        }
    }
}

fn special_stores(backend: fn() -> Box<dyn Backend>) {
    for width in [4, 8, 10] {
        let frac_bits = if width == 4 { 23 } else { 52 };
        let infinity = if width == 4 {
            0x7f80_0000
        } else {
            0x7ff0_0000_0000_0000
        };
        for (name, sig, exp, magnitude, invalid) in [
            ("zero", 0, 0, 0, false),
            (
                "exact-one",
                1 << 63,
                0x3fff,
                if width == 4 {
                    0x3f80_0000
                } else {
                    0x3ff0_0000_0000_0000
                },
                false,
            ),
            ("infinity", 1 << 63, 0x7fff, infinity, false),
            (
                "qnan",
                0xc000_0000_0000_0001,
                0x7fff,
                infinity | (1 << (frac_bits - 1)),
                false,
            ),
            (
                "snan",
                0x8000_0000_0000_0001,
                0x7fff,
                infinity | (1 << (frac_bits - 1)),
                true,
            ),
            (
                "unsupported",
                1,
                0x3fff,
                infinity | (1 << (frac_bits - 1)),
                true,
            ),
        ] {
            for negative in [false, true] {
                for unmask in [false, true] {
                    let cw = if unmask { 0x037e } else { 0x037f };
                    let value = enc(sig, exp, negative);
                    let case = format!("{name} m{width} negative={negative} unmask-I={unmask}");
                    let p = program(value, cw, Store::Real(width, true), 0);
                    let out = check(&p, backend, &case);
                    if width == 10 {
                        assert_eq!(&data(&out)[DEST..DEST + 10], &value, "{case}: verbatim m80");
                        assert_eq!(sw(&out, SW) & STATUS, 0, "{case}: exact transfer");
                    } else if invalid && unmask {
                        assert_eq!(
                            &data(&out)[DEST..DEST + 10],
                            &[0xa5; 10],
                            "{case}: invalid suppression"
                        );
                        assert_eq!(sw(&out, SW) & STATUS, 0x8081, "{case}: IE only");
                        assert_eq!(out.cpu.fpu_top, 7, "{case}: no pop");
                        assert_eq!(out.cpu.st[0], value, "{case}: source unchanged");
                        continue;
                    } else {
                        let expected = magnitude
                            | u64::from(negative || name == "unsupported") << (width * 8 - 1);
                        assert_eq!(
                            &data(&out)[DEST..DEST + width],
                            &expected.to_le_bytes()[..width],
                            "{case}: bits"
                        );
                        assert_eq!(
                            sw(&out, SW) & STATUS,
                            u16::from(invalid),
                            "{case}: IE/no PE or C1"
                        );
                    }
                    assert_eq!(out.cpu.fpu_top, 0, "{case}: pop");
                }
            }
        }
    }
}

fn boundary_stores(backend: fn() -> Box<dyn Backend>) {
    // Vol 1 §4.9.1.5: tininess uses the result rounded with an unbounded
    // exponent. A value rounded to minimum normal there does not raise UE.
    for (width, emin, p) in [(4, -126, 24), (8, -1022, 53)] {
        for rc in 0..4 {
            for negative in [false, true] {
                for (name, sig, tiny) in [
                    (
                        "just-below-normal",
                        u64::MAX,
                        rc != 0 && !away(rc, negative),
                    ),
                    ("denormal-tie", u64::MAX - ((1 << (64 - p)) - 1), true),
                ] {
                    for unmask in [false, true] {
                        let cw = (0x037f | rc << 10) & if unmask { !0x10 } else { !0 };
                        let case = format!(
                            "{name} m{width} rc={rc} negative={negative} unmask-U={unmask}"
                        );
                        let source = enc(sig, emin - 1 + 16383, negative);
                        let out = check(
                            &program(source, cw, Store::Real(width, true), 0),
                            backend,
                            &case,
                        );
                        if tiny && unmask {
                            assert_eq!(
                                &data(&out)[DEST..DEST + 10],
                                &[0xa5; 10],
                                "{case}: suppressed"
                            );
                            assert_eq!(sw(&out, SW) & STATUS, 0x8090, "{case}: UE only");
                            assert_eq!(out.cpu.fpu_top, 7, "{case}: no pop");
                        } else {
                            let up = rc == 0 || away(rc, negative);
                            let magnitude = (1u64 << (p - 1)) - u64::from(!up);
                            let expected = magnitude | u64::from(negative) << (width * 8 - 1);
                            assert_eq!(
                                &data(&out)[DEST..DEST + width],
                                &expected.to_le_bytes()[..width],
                                "{case}: boundary bits"
                            );
                            assert_eq!(
                                sw(&out, SW) & STATUS,
                                0x20 | (u16::from(tiny) << 4) | (u16::from(up) << 9),
                                "{case}: tininess/PE/C1"
                            );
                            assert_eq!(out.cpu.fpu_top, 0, "{case}: pop");
                        }
                    }
                }
            }
        }
    }
}

fn integral_and_m80_stores(backend: fn() -> Box<dyn Backend>) {
    // Vol 1 §8.5.5: integer/BCD tiny values round to 0 or 1, with PE,
    // never UE or DE. m80 is an exact transfer (Vol 2A FST/FSTP).
    for rc in 0..4 {
        for negative in [false, true] {
            for value in [
                enc(1, 0, negative),
                enc(0xc000_0000_0000_0000, 0x3fff, negative),
            ] {
                for store in [
                    Store::Int(2, false),
                    Store::Int(4, false),
                    Store::Int(8, false),
                    Store::Int(2, true),
                    Store::Int(4, true),
                    Store::Int(8, true),
                    Store::Real(10, true),
                ] {
                    let case = format!(
                        "integral/m80 {store:?} rc={rc} negative={negative} value={value:02x?}"
                    );
                    let p = program(value, 0x037f | rc << 10, store, 0);
                    let out = check(&p, backend, &case);
                    let tiny = value[8] == 0 && value[9] & 0x7f == 0;
                    let trunc = matches!(store, Store::Int(_, true));
                    let up = !trunc && (away(rc, negative) || (rc == 0 && !tiny));
                    let n = u64::from(!tiny) + u64::from(up);
                    match store {
                        Store::Real(..) => {
                            assert_eq!(
                                &data(&out)[DEST..DEST + 10],
                                &value,
                                "{case}: verbatim m80"
                            );
                            assert_eq!(sw(&out, SW) & 0x3f, 0, "{case}: no exceptions");
                        }
                        Store::Int(width, _) => {
                            let n = if negative { -(n as i64) } else { n as i64 };
                            assert_eq!(
                                &data(&out)[DEST..DEST + width],
                                &n.to_le_bytes()[..width],
                                "{case}: integer"
                            );
                            assert_eq!(
                                sw(&out, SW) & STATUS,
                                0x20 | (u16::from(up) << 9),
                                "{case}: PE/C1 only"
                            );
                        }
                    }
                }
            }
        }
    }
}

macro_rules! witnesses {
    ($name:ident, $backend:expr) => {
        mod $name {
            use super::*;
            #[test]
            fn real32() {
                real_stores($backend, 4);
            }
            #[test]
            fn real64() {
                real_stores($backend, 8);
            }
            #[test]
            fn special() {
                special_stores($backend);
            }
            #[test]
            fn boundary() {
                boundary_stores($backend);
            }
            #[test]
            fn denormal() {
                denormal_arithmetic($backend);
            }
            #[test]
            fn denormal_tie() {
                denormal_double_rounding($backend);
            }
            #[test]
            fn range() {
                range_stores($backend);
            }
            #[test]
            fn integral_and_m80() {
                integral_and_m80_stores($backend);
            }
        }
    };
}
witnesses!(interp, || Box::new(InterpreterBackend));
witnesses!(jit, || Box::new(x86jit_cranelift::JitBackend::new()));
