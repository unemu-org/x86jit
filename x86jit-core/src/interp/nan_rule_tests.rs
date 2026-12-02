use super::*;

const QNAN_A: u32 = 0x7FC0_1234;
const QNAN_B: u32 = 0x7FC0_5678;
const SNAN_A: u32 = 0x7F80_1234; // exponent all ones, MSB of the fraction clear
const ORDINARY: u32 = 0x4048_0000; // 3.125

fn f(b: u32) -> f32 {
    f32::from_bits(b)
}

/// The rule itself, and the test that actually pins it: every other test in this
/// module composes it, and a composition can agree with an unconstrained compiler by
/// luck. This one cannot — it asserts both operand orders.
#[test]
fn sse_binary_ops_deliver_the_first_nan_source_operand() {
    let mul = |x, y| sse_binop_f32(f(x), f(y), |a, b| a * b).to_bits();
    // "Two QNaNs → first source operand" — and the reverse order gives the other one,
    // which is the whole point: the rule is order-dependent.
    assert_eq!(mul(QNAN_A, QNAN_B), QNAN_A);
    assert_eq!(mul(QNAN_B, QNAN_A), QNAN_B);
    // "QNaN and a floating-point value → QNaN source operand", either side.
    assert_eq!(mul(QNAN_A, ORDINARY), QNAN_A);
    assert_eq!(mul(ORDINARY, QNAN_A), QNAN_A);
    // "SNaN and a floating-point value → SNaN source operand, converted into a QNaN".
    assert_eq!(mul(SNAN_A, ORDINARY), SNAN_A | 0x0040_0000);
    // "SNaN and QNaN → first source operand (quieted if it is an SNaN)".
    assert_eq!(mul(SNAN_A, QNAN_B), SNAN_A | 0x0040_0000);
    assert_eq!(mul(QNAN_B, SNAN_A), QNAN_B);
    // No NaN anywhere: ordinary arithmetic, untouched.
    assert_eq!(
        mul(ORDINARY, ORDINARY),
        (f(ORDINARY) * f(ORDINARY)).to_bits()
    );
}

#[test]
fn dpps_propagates_the_first_nan_in_sdm_tree_order() {
    // imm 0x9D: products 0 and 3 selected, result broadcast to lanes 0, 2, 3.
    // P0 is a NaN and P3 is a different NaN, so the sum `(P0+P1)+(P2+P3)` must
    // deliver P0's — the first source operand of the final add.
    let a = (ORDINARY as u128) | ((ORDINARY as u128) << 96);
    let b = (QNAN_A as u128) | ((QNAN_B as u128) << 96);
    let r = dpps(a, b, 0x9D);
    for lane in [0, 2, 3] {
        assert_eq!(
            (r >> (lane * 32)) as u32,
            QNAN_A,
            "lane {lane} takes the first NaN, not the last"
        );
    }
    assert_eq!((r >> 32) as u32, 0, "a deselected output lane is zeroed");
}

#[test]
fn round_quiets_its_nan_source_without_touching_the_payload() {
    // vround, packed f32, mode 3 (truncate). A one-operand op returns its NaN source
    // operand converted to a QNaN (SDM Vol 1 Table 4-8, the single-operand rows).
    let src = (SNAN_A as u128) | ((QNAN_B as u128) << 32);
    let r = vround(0, src, FPrec::F32, 3, false);
    assert_eq!(r as u32, SNAN_A | 0x0040_0000, "SNaN is quieted in place");
    assert_eq!((r >> 32) as u32, QNAN_B, "a QNaN passes through unchanged");
}

#[test]
fn fma_takes_x_then_y_then_z_and_ignores_the_sign_variant() {
    // SDM Vol 1 Table 14-17: Q(x), else Q(y), else Q(z) — the same for every sign
    // variant, so the neg_prod/neg_add flips must not reach the NaN that is returned.
    let e = |x: u32, y: u32, z: u32, np, na| {
        fma_elem(x as u64, y as u64, z as u64, false, np, na) as u32
    };
    assert_eq!(e(QNAN_A, QNAN_B, QNAN_B, false, false), QNAN_A);
    assert_eq!(e(ORDINARY, QNAN_A, QNAN_B, false, false), QNAN_A);
    assert_eq!(e(ORDINARY, ORDINARY, QNAN_B, false, false), QNAN_B);
    // Negating the product must not flip the sign of the NaN that comes back.
    assert_eq!(e(QNAN_A, ORDINARY, ORDINARY, true, false), QNAN_A);
    assert_eq!(e(ORDINARY, ORDINARY, QNAN_B, false, true), QNAN_B);
    // No NaN source, but an invalid operation: the QNaN indefinite, not any NaN.
    let inf = f32::INFINITY.to_bits();
    assert_eq!(e(inf, 0, ORDINARY, false, false), F32_INDEFINITE);
}

/// The most reachable instance of the rule: every SSE/AVX add, subtract, multiply and
/// divide goes through `apply_f32`/`apply_f64`.
#[test]
fn packed_and_scalar_arithmetic_takes_the_first_nan_source_operand() {
    for op in [
        FloatBinOp::Add,
        FloatBinOp::Sub,
        FloatBinOp::Mul,
        FloatBinOp::Div,
    ] {
        assert_eq!(apply_f32(f(QNAN_A), f(QNAN_B), op).to_bits(), QNAN_A);
        assert_eq!(apply_f32(f(QNAN_B), f(QNAN_A), op).to_bits(), QNAN_B);
        assert_eq!(
            apply_f32(f(SNAN_A), f(ORDINARY), op).to_bits(),
            SNAN_A | 0x0040_0000
        );
        assert_eq!(apply_f32(f(ORDINARY), f(QNAN_B), op).to_bits(), QNAN_B);
    }
    let d = |b: u64| f64::from_bits(b);
    const DQ_A: u64 = 0x7FF8_1234_5678_9ABC;
    const DQ_B: u64 = 0x7FF8_0000_DEAD_BEEF;
    assert_eq!(apply_f64(d(DQ_A), d(DQ_B), FloatBinOp::Mul).to_bits(), DQ_A);
    assert_eq!(apply_f64(d(DQ_B), d(DQ_A), FloatBinOp::Mul).to_bits(), DQ_B);
}

/// min/max keep the OPPOSITE rule and must not be routed through the helper: "if only
/// one value is a NaN ... the second operand ... is written to the result", and an
/// SNaN there is "forwarded unchanged" (SDM Vol 2 MINPS/MAXPS). A refactor that
/// swept every arm of `apply_f32` into `sse_binop_f32` would break exactly this.
#[test]
fn min_and_max_return_the_second_operand_unquieted() {
    for op in [FloatBinOp::Min, FloatBinOp::Max] {
        assert_eq!(apply_f32(f(QNAN_A), f(ORDINARY), op).to_bits(), ORDINARY);
        assert_eq!(apply_f32(f(ORDINARY), f(SNAN_A), op).to_bits(), SNAN_A);
        assert_eq!(apply_f32(f(QNAN_A), f(SNAN_A), op).to_bits(), SNAN_A);
    }
}

/// One-operand ops: the NaN source quieted, and the QNaN indefinite for an invalid
/// operand that is not itself a NaN (SDM Vol 1 §4.8.3.7).
#[test]
fn sqrt_quiets_its_nan_and_gives_the_indefinite_for_a_negative() {
    assert_eq!(
        apply_un_f32(f(SNAN_A), FloatUnOp::Sqrt).to_bits(),
        SNAN_A | 0x0040_0000
    );
    assert_eq!(apply_un_f32(f(QNAN_B), FloatUnOp::Sqrt).to_bits(), QNAN_B);
    assert_eq!(
        apply_un_f32(-1.0f32, FloatUnOp::Sqrt).to_bits(),
        F32_INDEFINITE
    );
    assert_eq!(
        apply_un_f32(-1.0f32, FloatUnOp::Rsqrt).to_bits(),
        F32_INDEFINITE
    );
    assert_eq!(
        apply_un_f64(-1.0f64, FloatUnOp::Sqrt).to_bits(),
        F64_INDEFINITE
    );
    // A valid operand is untouched.
    assert_eq!(apply_un_f32(4.0f32, FloatUnOp::Sqrt), 2.0f32);
}

/// `dppd`, the double-precision twin of `dpps`.
#[test]
fn dppd_propagates_the_first_nan() {
    const DQ_A: u64 = 0x7FF8_1234_5678_9ABC;
    let ord = 3.5f64.to_bits() as u128;
    let a = ord | (ord << 64);
    let b = (DQ_A as u128) | ((3.5f64.to_bits() as u128) << 64);
    // imm 0x33: bits 5:4 select both products, bits 1:0 write both output qwords.
    let r = dppd(a, b, 0x33);
    assert_eq!(r as u64, DQ_A, "the first NaN wins the sum");
    assert_eq!((r >> 64) as u64, DQ_A);
}

/// f32↔f64 conversions carry the payload by 29 bits and quiet an SNaN. The values are
/// MEASURED on hardware through the native oracle (see `f32_nan_to_f64`), not derived
/// from what a Rust `as` cast happens to do — which is the whole point, since `as`
/// guarantees neither the payload nor the SNaN conversion.
#[test]
fn float_to_float_conversion_carries_the_nan_payload() {
    assert_eq!(
        f32_nan_to_f64(f(0x7FC0_1234)).to_bits(),
        0x7FF8_0246_8000_0000
    );
    assert_eq!(
        f32_nan_to_f64(f(0x7F80_1234)).to_bits(),
        0x7FF8_0246_8000_0000
    );
    assert_eq!(
        f32_nan_to_f64(f(0xFFC0_1234)).to_bits(),
        0xFFF8_0246_8000_0000
    );
    assert_eq!(
        f32_nan_to_f64(f(0x7F80_0001)).to_bits(),
        0x7FF8_0000_2000_0000
    );
    let d = f64::from_bits;
    assert_eq!(
        f64_nan_to_f32(d(0x7FF8_1234_5678_9ABC)).to_bits(),
        0x7FC0_91A2
    );
    assert_eq!(
        f64_nan_to_f32(d(0x7FF0_1234_5678_9ABC)).to_bits(),
        0x7FC0_91A2
    );
    assert_eq!(
        f64_nan_to_f32(d(0xFFF8_1234_5678_9ABC)).to_bits(),
        0xFFC0_91A2
    );
    // A payload that does not survive the narrowing is lost, not rounded up.
    assert_eq!(
        f64_nan_to_f32(d(0x7FF8_0000_0000_0001)).to_bits(),
        0x7FC0_0000
    );
}

#[test]
fn cvtps2ph_keeps_the_carried_payload_instead_of_forcing_a_bit() {
    // A source NaN whose top-10 carried significand bits are zero converts to the
    // bare half QNaN 0x7E00; forcing bit 0 to "keep it a NaN" corrupts it (0x7E00
    // already is one).
    assert_eq!(f32_to_f16(f(0x7F80_0001), 0), 0x7E00);
    // A payload that does survive the shift is carried, not overwritten.
    assert_eq!(f32_to_f16(f(0x7FC0_2000), 0), 0x7E01);
}
