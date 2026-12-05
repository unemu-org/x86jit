//! Software 80-bit extended-precision float — the x87 register content (§14).
//!
//! x87 rounds every operation to a 64-bit significand; an `f64`-backed register file
//! only keeps 53, so a chain of x87 ops (e.g. musl's `printf` long-double formatting)
//! rounds the last digit differently from real hardware. This type carries the full
//! 80-bit format (sign + 15-bit exponent + explicit-integer-bit 64-bit significand)
//! and rounds each op to nearest-even at 64 bits, matching the hardware Unicorn and
//! native execution model.
//!
//! Pure Rust (no host x87 asm) so it is identical on x86-64 and ARM64 hosts.

/// A decoded 80-bit extended float. For a `Normal`, the value is
/// `(-1)^sign * sig * 2^(exp - 63)` with `sig` in `[2^63, 2^64)` (bit 63 = the
/// explicit integer bit). `exp` is the *unbiased* exponent of that integer bit.
#[derive(Copy, Clone, Debug)]
pub struct F80 {
    pub sign: bool,
    pub class: Class,
    /// Unbiased exponent of bit 63 (only meaningful for `Normal`).
    pub exp: i32,
    /// 64-bit significand with the integer bit at bit 63 (only for `Normal`).
    pub sig: u64,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Class {
    Zero,
    Normal,
    Inf,
    Nan,
    /// An encoding the x87 does not support as an operand: a pseudo-NaN, a
    /// pseudo-infinity, or an unnormal — every double-extended value whose explicit
    /// integer bit is clear while its biased exponent is not zero (SDM Vol 1 §8.2.2,
    /// Table 8-3). "The Intel 387 math coprocessor and later IA-32 processors generate an
    /// invalid-operation exception when these encodings are encountered as operands", so
    /// with that exception masked the result is the QNaN floating-point indefinite.
    ///
    /// Pseudo-denormals are deliberately NOT here: the same section says they "are
    /// handled correctly, considering the biased exponent as 1", i.e. as ordinary
    /// denormals, and `from_bytes` decodes them that way.
    Unsupported,
}

/// The x87 control word's rounding-control and precision-control fields — the two that
/// govern how a result is rounded (SDM Vol 1 §8.1.5).
///
/// Carried as the raw control word so a caller passes `cpu.fpu_cw` straight through and
/// nothing has to stay in sync with a second encoding.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Ctl(pub u16);

impl Ctl {
    /// The control word after `finit`: round to nearest even, 64-bit significand, every
    /// exception masked (SDM Vol 2A FINIT/FNINIT — "The FPU control word is set to 037FH").
    pub const RESET: Ctl = Ctl(0x037F);

    /// Rounding control, bits 11:10 — 00 nearest (ties to even), 01 toward −∞, 10 toward
    /// +∞, 11 toward zero (SDM Vol 1 §4.8.4.1, Table 4-9).
    pub fn rc(self) -> u8 {
        ((self.0 >> 10) & 3) as u8
    }

    /// Whether the underflow exception is masked (UM, control-word bit 4 — SDM Vol 1
    /// §8.1.5, Figure 8-6). Underflow's reporting rule differs by mask, so the rounding
    /// path needs this and not just RC/PC.
    pub fn masks_underflow(self) -> bool {
        self.0 & (1 << 4) != 0
    }

    /// Significand width from precision control, bits 9:8 — `00` single (24 bits), `10`
    /// double (53), `11` double extended (64); `01` is reserved (SDM Vol 1 §8.1.5.2,
    /// Table 8-2). "When reduced precision is specified, the rounding of the significand
    /// value clears the unused bits on the right to zeros", which is what a narrower
    /// width does here.
    pub fn sig_bits(self) -> u32 {
        match (self.0 >> 8) & 3 {
            0 => 24,
            2 => 53,
            _ => 64,
        }
    }
}

/// The six x87 floating-point exception flags an operation can raise
/// (SDM Vol 1 §8.1.3, Figure 8-4), in their status-word bit positions.
///
/// Returned alongside the value rather than derived from it, because the two conditions
/// that matter most cannot be recovered from the result: an inexact result looks exactly
/// like an exact one, and a masked overflow's ±largest-finite is a perfectly ordinary
/// number. The rounding path is the only place that knows.
///
/// `ES` (bit 7) and `B` (bit 15) are deliberately NOT here — they are a function of the
/// control word's masks, not of the operation (SDM Vol 1 §8.1.3.3: "if an exception flag
/// is masked, the x87 FPU will still set the appropriate flag ... but it will not set the
/// ES flag"), so `x87.rs` derives them where the control word lives.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Exc(pub u16);

impl Exc {
    pub const NONE: Exc = Exc(0);
    /// Invalid operation (#IA / #IS).
    pub const IE: Exc = Exc(1 << 0);
    /// Denormal operand.
    pub const DE: Exc = Exc(1 << 1);
    pub const ZE: Exc = Exc(1 << 2);
    pub const OE: Exc = Exc(1 << 3);
    pub const UE: Exc = Exc(1 << 4);
    /// Inexact result (#P).
    pub const PE: Exc = Exc(1 << 5);
    /// Stack fault (SF, bit 6). Not one of the six *exception* flags — it is a qualifier
    /// that accompanies IE to say the invalid operation was a stack overflow or
    /// underflow (#IS) rather than an arithmetic one (#IA), with C1 distinguishing the
    /// two (SDM Vol 1 §8.1.3.4, "Stack Fault Flag"). Carried here so a raise can report
    /// both at once.
    pub const SF: Exc = Exc(1 << 6);

    #[must_use]
    pub const fn with(self, o: Exc) -> Exc {
        Exc(self.0 | o.0)
    }
    #[must_use]
    pub const fn has(self, o: Exc) -> bool {
        self.0 & o.0 != 0
    }
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }
}

/// IE from the operands alone, for a two-operand op.
fn binary_operand_exc(a: F80, b: F80) -> Exc {
    if a.operand_raises_invalid() || b.operand_raises_invalid() {
        Exc::IE
    } else {
        Exc::NONE
    }
}

const BIAS: i32 = 16383;
const EXP_MAX: i32 = 0x7fff;
/// Largest/smallest unbiased exponent of a normal (integer-bit) value.
const EMAX: i32 = EXP_MAX - 1 - BIAS; // 16383
const EMIN: i32 = 1 - BIAS; // -16382

impl Default for F80 {
    fn default() -> Self {
        F80::ZERO
    }
}

// The arithmetic is exposed as explicit `F80::add(a, b)` static methods (they read
// clearly at the x87 call sites and take two operands, not `self`), not the `std::ops`
// traits — the lint that flags the name overlap is intentional here.
#[allow(clippy::should_implement_trait)]
impl F80 {
    pub const ZERO: F80 = F80 {
        sign: false,
        class: Class::Zero,
        exp: 0,
        sig: 0,
    };

    pub fn inf(sign: bool) -> F80 {
        F80 {
            sign,
            class: Class::Inf,
            exp: 0,
            sig: 0,
        }
    }
    pub fn nan() -> F80 {
        F80 {
            sign: false,
            class: Class::Nan,
            exp: 0,
            sig: 0,
        }
    }
    pub fn zero(sign: bool) -> F80 {
        F80 {
            sign,
            class: Class::Zero,
            exp: 0,
            sig: 0,
        }
    }
    /// The QNaN floating-point indefinite in the double-extended format (SDM Vol 1
    /// §4.8.3.7 and Table 4-3): sign 1, exponent all ones, integer bit 1, fraction
    /// `100…0`. What a masked invalid-operation exception delivers.
    pub fn indefinite() -> F80 {
        F80 {
            sign: true,
            class: Class::Nan,
            exp: 0,
            sig: 0xC000_0000_0000_0000,
        }
    }

    pub fn is_nan(&self) -> bool {
        self.class == Class::Nan
    }

    /// True for a NaN whose quiet bit (the significand MSB below the integer bit) is
    /// clear — a signaling NaN.
    fn is_snan(&self) -> bool {
        self.class == Class::Nan && self.sig & 0x4000_0000_0000_0000 == 0
    }

    /// Whether an operand makes the operation invalid on its own (#IA, SDM Vol 1 §8.5.1):
    /// a signaling NaN, or an unsupported double-extended encoding (Table 8-3).
    ///
    /// Separate from the NaN *result* rules, because the two answer different questions.
    /// `binary_nan` decides WHICH NaN comes out; this decides whether IE is raised. An
    /// SNaN operand raises IE and still produces a quieted NaN — the value alone cannot
    /// tell you it happened, which is why this is computed from the operands.
    fn operand_raises_invalid(self) -> bool {
        self.is_snan() || self.class == Class::Unsupported
    }

    /// An SNaN converted to a QNaN by setting the most-significant fraction bit
    /// (SDM Vol 1 §4.8.3.5); a QNaN is returned unchanged.
    fn quieted(mut self) -> F80 {
        self.sig |= 0x4000_0000_0000_0000;
        self
    }

    /// The result of an x87 arithmetic operation whose operands include a NaN or an
    /// unsupported encoding, or `None` when neither applies and ordinary arithmetic
    /// should run.
    ///
    /// The x87 rule is NOT the SSE one, which is why this is a separate function from
    /// `interp::sse_binop_f32`. SDM Vol 1 §4.8.3.5, Table 4-8, the "X87 FPU" rows:
    /// an SNaN paired with a QNaN yields **the QNaN**; two NaNs of the same kind yield
    /// **the one with the larger significand**; an SNaN is converted to a QNaN on the way
    /// out. SSE instead takes the first source operand regardless. Getting this from the
    /// SSE side would be wrong in both directions.
    ///
    /// An unsupported operand outranks all of it: it raises invalid-operation, so masked
    /// it produces the indefinite rather than any operand's payload (§8.2.2).
    pub fn binary_nan(a: F80, b: F80) -> Option<F80> {
        if a.class == Class::Unsupported || b.class == Class::Unsupported {
            return Some(F80::indefinite());
        }
        match (a.class == Class::Nan, b.class == Class::Nan) {
            (false, false) => None,
            (true, false) => Some(a.quieted()),
            (false, true) => Some(b.quieted()),
            (true, true) => {
                // "SNaN and QNaN → QNaN source operand"; otherwise the larger significand.
                let pick = match (a.is_snan(), b.is_snan()) {
                    (true, false) => b,
                    (false, true) => a,
                    _ if b.sig > a.sig => b,
                    _ => a,
                };
                Some(pick.quieted())
            }
        }
    }

    /// [`binary_nan`](Self::binary_nan) for a one-operand op: the NaN source operand,
    /// quieted (SDM Vol 1 Table 4-8, the single-operand rows).
    pub fn unary_nan(a: F80) -> Option<F80> {
        match a.class {
            Class::Unsupported => Some(F80::indefinite()),
            Class::Nan => Some(a.quieted()),
            _ => None,
        }
    }

    // ---- 80-bit memory encoding (the `tbyte` / fxsave slot) ----

    /// Decode the 10-byte 80-bit format.
    pub fn from_bytes(b: &[u8; 10]) -> F80 {
        let sig = u64::from_le_bytes(b[0..8].try_into().unwrap());
        let se = u16::from_le_bytes([b[8], b[9]]);
        let sign = (se >> 15) & 1 != 0;
        let biased = (se & 0x7fff) as i32;
        // The explicit integer bit is what separates the supported encodings from the
        // rest (SDM Vol 1 §8.2.2, Table 8-3): with a non-zero biased exponent it must be
        // set, and with a zero biased exponent it must be clear. The two violations have
        // opposite fates — integer bit clear above zero exponent is a pseudo-NaN,
        // pseudo-infinity or unnormal, all *unsupported* operands; integer bit set at
        // zero exponent is a pseudo-denormal, which is supported and "handled correctly,
        // considering the biased exponent as 1".
        let integer_bit = sig & 0x8000_0000_0000_0000 != 0;
        if biased == EXP_MAX {
            if !integer_bit {
                // Pseudo-NaN or pseudo-infinity. `exp` carries the RAW biased exponent
                // for this class so the encoding round-trips byte-for-byte: `fld` of an
                // unsupported value writes the register unchanged on hardware, and only
                // *arithmetic* on it raises invalid.
                return F80 {
                    sign,
                    class: Class::Unsupported,
                    exp: biased,
                    sig,
                };
            }
            if sig == 0x8000_0000_0000_0000 {
                return F80::inf(sign);
            }
            return F80 {
                sign,
                class: Class::Nan,
                exp: 0,
                sig,
            };
        }
        if biased == 0 {
            if sig == 0 {
                return F80::zero(sign);
            }
            // Denormal, or a pseudo-denormal: both have unbiased exponent -16382 and are
            // normalized into the working form here. `leading_zeros()` is 0 for a
            // pseudo-denormal, so it lands on EMIN with its significand unchanged —
            // exactly "considering the biased exponent as 1".
            let shift = sig.leading_zeros();
            return F80 {
                sign,
                class: Class::Normal,
                exp: EMIN - shift as i32,
                sig: sig << shift,
            };
        }
        if !integer_bit {
            // Unnormal: a finite-looking encoding the 387 and later refuse as an operand.
            // `exp` is the raw biased exponent here too — see the pseudo-NaN arm.
            return F80 {
                sign,
                class: Class::Unsupported,
                exp: biased,
                sig,
            };
        }
        // Normal: exponent of bit 63 is (biased - BIAS).
        F80 {
            sign,
            class: Class::Normal,
            exp: biased - BIAS,
            sig,
        }
    }

    /// Encode to the 10-byte 80-bit format (denormalizing tiny values as needed).
    pub fn to_bytes(&self) -> [u8; 10] {
        self.to_bytes_ctl(Ctl::RESET).0
    }

    /// SDM Vol 1 §§4.8.4.1, 8.5.5–8.5.6: encode on the extended denormal
    /// grid using RC. Arithmetic must retain its guard/remainder until this grid
    /// is selected, rather than round at an unbounded exponent first.
    pub(crate) fn to_bytes_ctl(self, ctl: Ctl) -> ([u8; 10], Exc, bool) {
        let mut exc = Exc::NONE;
        let mut up = false;
        let (sig, biased): (u64, u16) = match self.class {
            Class::Zero => (0, 0),
            Class::Inf => (0x8000_0000_0000_0000, EXP_MAX as u16),
            // The payload is kept: only the explicit integer bit is forced, because a
            // supported double-extended NaN has it set (SDM Vol 1 Table 8-3 — with it
            // clear the encoding is a *pseudo*-NaN, which is unsupported). ORing in
            // `0xC000…` instead would also force the quiet bit, making every signaling
            // NaN come back quiet.
            Class::Nan => (self.sig | 0x8000_0000_0000_0000, EXP_MAX as u16),
            // Re-encoded exactly as it was decoded. `fld tbyte` of an unsupported value
            // writes the register unchanged — measured against hardware, which leaves the
            // raw unnormal in the register and only produces the indefinite when the
            // value reaches arithmetic. Turning it into the indefinite here would make
            // the LOAD lossy, which no SDM rule asks for.
            Class::Unsupported => (self.sig, self.exp as u16),
            Class::Normal => {
                let mut e = self.exp + BIAS;
                if e >= EXP_MAX {
                    (0x8000_0000_0000_0000, EXP_MAX as u16) // overflow -> inf
                } else if e <= 0 {
                    // Denormal: shift the significand right until the exponent is 1.
                    let shift = (1 - e) as u32;
                    let (kept, inexact, roundup) =
                        round_bits(self.sig as u128, shift as i32, None, self.sign, ctl.rc());
                    up = roundup;
                    if inexact {
                        exc = Exc::UE.with(Exc::PE);
                    }
                    let sig = kept as u64;
                    (sig, u16::from(sig >> 63 != 0))
                } else {
                    if e < 0 {
                        e = 0;
                    }
                    (self.sig, e as u16)
                }
            }
        };
        let mut out = [0u8; 10];
        out[0..8].copy_from_slice(&sig.to_le_bytes());
        let se = ((self.sign as u16) << 15) | (biased & 0x7fff);
        out[8..10].copy_from_slice(&se.to_le_bytes());
        (out, exc, up)
    }

    // ---- conversions to/from the f64 the rest of the engine uses ----

    pub fn from_f64(bits: u64) -> F80 {
        let sign = (bits >> 63) & 1 != 0;
        let exp = ((bits >> 52) & 0x7ff) as i32;
        let frac = bits & 0xf_ffff_ffff_ffff;
        if exp == 0x7ff {
            return if frac == 0 {
                F80::inf(sign)
            } else {
                F80 {
                    sign,
                    class: Class::Nan,
                    exp: 0,
                    sig: (frac << 11) | 0xC000_0000_0000_0000,
                }
            };
        }
        if exp == 0 {
            if frac == 0 {
                return F80::zero(sign);
            }
            // Subnormal f64: normalize (its value is exact in f80). The leading 1
            // moves up to bit 63, i.e. shift left by `frac.leading_zeros()`.
            let shift = frac.leading_zeros() - 11;
            return F80 {
                sign,
                class: Class::Normal,
                exp: (1 - 1023) - shift as i32,
                sig: frac << (shift + 11),
            };
        }
        // Normal f64: significand = 1.frac, integer bit at 63.
        F80 {
            sign,
            class: Class::Normal,
            exp: exp - 1023,
            sig: (1 << 63) | (frac << 11),
        }
    }

    /// Round to the nearest `f64` (ties to even). Returns the raw `f64` bits.
    pub fn to_f64(&self) -> u64 {
        match self.class {
            Class::Zero => (self.sign as u64) << 63,
            Class::Inf => ((self.sign as u64) << 63) | (0x7ff << 52),
            Class::Nan => {
                ((self.sign as u64) << 63)
                    | (0x7ff << 52)
                    | (self.sig >> 11 & 0xf_ffff_ffff_ffff).max(1)
            }
            // Invalid operation, masked → the double-precision indefinite.
            Class::Unsupported => 0xFFF8_0000_0000_0000,
            Class::Normal => {
                let sign = (self.sign as u64) << 63;
                let mut e = self.exp;
                // Round the 64-bit significand to 53 bits (integer + 52 fraction),
                // nearest-even; a carry can push it to 2^53 (bump the exponent).
                let mut m = round_shift(self.sig, 11);
                if m >> 53 != 0 {
                    m >>= 1;
                    e += 1;
                }
                let biased = e + 1023;
                if biased >= 0x7ff {
                    return sign | (0x7ff << 52); // overflow -> inf
                }
                if biased <= 0 {
                    // Underflow to a subnormal (or zero) f64: shift the full significand.
                    let shift = (1 - biased) as u32 + 11;
                    if shift >= 64 {
                        return sign;
                    }
                    return sign | round_shift(self.sig, shift);
                }
                let f52 = m & 0xf_ffff_ffff_ffff; // drop the integer bit (bit 52)
                sign | ((biased as u64) << 52) | f52
            }
        }
    }

    /// SDM Vol 2A §3.3 FST/FSTP; Vol 1 §§8.1.5.2, 8.5.4–8.5.6:
    /// convert directly to the destination real format, ignoring PC. Stores never
    /// raise DE; unmasked range exceptions suppress PE and the rounding indicator.
    pub(crate) fn to_real_ctl(self, bytes: usize, ctl: Ctl) -> (u64, Exc, bool) {
        let (p, emin, emax, bias) = if bytes == 4 {
            (24, -126, 127, 127)
        } else {
            (53, -1022, 1023, 1023)
        };
        let sign = u64::from(self.sign) << (bytes * 8 - 1);
        let infinity = ((emax + bias + 1) as u64) << (p - 1);
        match self.class {
            Class::Zero => (sign, Exc::NONE, false),
            Class::Inf => (sign | infinity, Exc::NONE, false),
            Class::Unsupported => (
                (1u64 << (bytes * 8 - 1)) | infinity | (1 << (p - 2)),
                Exc::IE,
                false,
            ),
            Class::Nan => (
                sign | infinity | (self.sig >> (64 - p) & ((1 << (p - 1)) - 1)) | (1 << (p - 2)),
                if self.is_snan() { Exc::IE } else { Exc::NONE },
                false,
            ),
            Class::Normal => {
                // Tininess is tested after rounding with an unbounded exponent
                // (Vol 1 §4.9.1.5); the delivered value is rounded once to its grid.
                let (normal, _, _) =
                    round_bits(self.sig as u128, 64 - p, None, self.sign, ctl.rc());
                let exp = self.exp + i32::from(normal >> p != 0);
                if exp > emax {
                    if ctl.0 & Exc::OE.0 == 0 {
                        return (0, Exc::OE, false);
                    }
                    let up = ctl.rc() == 0
                        || (ctl.rc() == 1 && self.sign)
                        || (ctl.rc() == 2 && !self.sign);
                    return (
                        sign | if up { infinity } else { infinity - 1 },
                        Exc::OE.with(Exc::PE),
                        up,
                    );
                }
                let tiny = exp < emin;
                if tiny && !ctl.masks_underflow() {
                    return (0, Exc::UE, false);
                }
                let drop = (64 - p).max(64 - p + emin - self.exp);
                let (mut kept, inexact, up) =
                    round_bits(self.sig as u128, drop, None, self.sign, ctl.rc());
                let mut exp = self.exp.max(emin);
                if kept >> p != 0 {
                    kept >>= 1;
                    exp += 1;
                }
                let biased = if kept < 1 << (p - 1) { 0 } else { exp + bias };
                let bits =
                    sign | ((biased as u64) << (p - 1)) | (kept as u64 & ((1 << (p - 1)) - 1));
                let exc = if inexact {
                    if tiny {
                        Exc::UE.with(Exc::PE)
                    } else {
                        Exc::PE
                    }
                } else {
                    Exc::NONE
                };
                (bits, exc, up)
            }
        }
    }

    // ---- integer conversions ----

    pub fn from_i64(v: i64) -> F80 {
        if v == 0 {
            return F80::zero(false);
        }
        let sign = v < 0;
        let mag = (v as i128).unsigned_abs() as u64;
        let shift = mag.leading_zeros();
        F80 {
            sign,
            class: Class::Normal,
            exp: 63 - shift as i32,
            sig: mag << shift,
        }
    }

    /// Round to a signed 64-bit integer using x87 rounding mode `rc`
    /// (0=nearest, 1=down, 2=up, 3=truncate). Invalid conversion returns
    /// `i64::MIN`, the 64-bit integer indefinite (SDM Vol 1 §8.2.1).
    pub fn to_i64_rc(&self, rc: u8) -> i64 {
        self.to_int_rc(64, rc).0
    }

    /// SDM Vol 1 §§4.2.1.2, 8.2.1, 8.5.1.2 Table 8-10; Vol 2A §3.3
    /// FIST/FISTP, FISTTP: round before checking the destination's signed range.
    /// Returns the value, exceptions and whether the magnitude rounded upward
    /// (C1 for FIST/FISTP, Vol 1 §8.5.6). Invalid takes priority over precision
    /// (§4.9.2), and the indefinite has only the destination sign bit set.
    pub(crate) fn to_int_rc(self, bits: u32, rc: u8) -> (i64, Exc, bool) {
        let limit = 1u64 << (bits - 1);
        let invalid = (apply_sign(limit, true), Exc::IE, false);
        match self.class {
            Class::Zero => (0, Exc::NONE, false),
            Class::Nan | Class::Inf | Class::Unsupported => invalid,
            Class::Normal => {
                let e = self.exp;
                if e > 63 {
                    return invalid;
                }
                let (mag, inexact, up) = if e == 63 {
                    (self.sig, false, false)
                } else if e < -1 {
                    let up = round_fraction_up(self.sig, 0, self.sign, rc, true);
                    (up as u64, true, up)
                } else if e == -1 {
                    let up = decide_round(0, self.sig, 1u64 << 63, self.sign, rc);
                    (up as u64, true, up)
                } else {
                    let shift = (63 - e) as u32;
                    let int = self.sig >> shift;
                    let frac = self.sig & ((1u64 << shift) - 1);
                    let up = decide_round(int, frac, 1u64 << (shift - 1), self.sign, rc);
                    (int + up as u64, frac != 0, up)
                };
                if mag > limit || (mag == limit && !self.sign) {
                    return invalid;
                }
                (
                    apply_sign(mag, self.sign),
                    if inexact { Exc::PE } else { Exc::NONE },
                    up,
                )
            }
        }
    }

    /// SDM Vol 2A §3.2 FRNDINT: round to an integral extended value using RC,
    /// independently of PC, without narrowing through a host integer format.
    pub(crate) fn round_integral(self, ctl: Ctl) -> (F80, Exc, bool) {
        let base = if self.operand_raises_invalid() {
            Exc::IE
        } else {
            Exc::NONE
        };
        if let Some(n) = F80::unary_nan(self) {
            return (n, base, false);
        }
        if self.class != Class::Normal || self.exp >= 63 {
            return (self, base, false);
        }
        let (kept, lost, half) = if self.exp < -1 {
            (0, self.sig, core::cmp::Ordering::Less)
        } else if self.exp == -1 {
            (0, self.sig, self.sig.cmp(&(1 << 63)))
        } else {
            let shift = (63 - self.exp) as u32;
            let lost = self.sig & ((1u64 << shift) - 1);
            (self.sig >> shift, lost, lost.cmp(&(1u64 << (shift - 1))))
        };
        let up = rounds_up(ctl.rc(), self.sign, kept & 1 != 0, half, lost != 0);
        let mag = kept + u64::from(up);
        let r = if mag == 0 {
            F80::zero(self.sign)
        } else {
            let sh = mag.leading_zeros();
            F80 {
                sign: self.sign,
                class: Class::Normal,
                exp: 63 - sh as i32,
                sig: mag << sh,
            }
        };
        (r, if lost != 0 { Exc::PE } else { Exc::NONE }, up)
    }

    /// SDM Vol 2A §3.2 FXTRACT; Vol 1 §§4.8.3.3, 4.8.3.5, 8.5.1.2 Table 8-10,
    /// 8.5.3: exact significand/exponent pair, including special values.
    pub(crate) fn extract(self) -> (F80, F80, Exc) {
        let base = if self.operand_raises_invalid() {
            Exc::IE
        } else {
            Exc::NONE
        };
        if let Some(n) = F80::unary_nan(self) {
            return (n, n, base);
        }
        match self.class {
            Class::Zero => (self, F80::inf(true), Exc::ZE),
            Class::Inf => (self, F80::inf(false), Exc::NONE),
            _ => (
                F80 { exp: 0, ..self },
                F80::from_i64(self.exp as i64),
                Exc::NONE,
            ),
        }
    }

    // ---- arithmetic (round to nearest even at 64 bits) ----

    pub fn add(a: F80, b: F80) -> F80 {
        add_sub(a, b, false, Ctl::RESET).0
    }
    pub fn sub(a: F80, b: F80) -> F80 {
        add_sub(a, b, true, Ctl::RESET).0
    }

    /// `fadd`/`fsub` under the guest's control word. See [`mul_ctl`](Self::mul_ctl).
    pub fn add_ctl(a: F80, b: F80, ctl: Ctl) -> (F80, Exc) {
        let (r, exc, _) = Self::add_rounded(a, b, ctl);
        (r, exc)
    }
    pub fn sub_ctl(a: F80, b: F80, ctl: Ctl) -> (F80, Exc) {
        let (r, exc, _) = Self::sub_rounded(a, b, ctl);
        (r, exc)
    }

    // SDM Vol 1 §§8.5.4–8.5.6: preserve the significand rounding direction
    // for C1, including results committed with an unmasked range exception.
    pub(crate) fn add_rounded(a: F80, b: F80, ctl: Ctl) -> (F80, Exc, bool) {
        add_sub(a, b, false, ctl)
    }
    pub(crate) fn sub_rounded(a: F80, b: F80, ctl: Ctl) -> (F80, Exc, bool) {
        add_sub(a, b, true, ctl)
    }

    pub fn mul(a: F80, b: F80) -> F80 {
        F80::mul_ctl(a, b, Ctl::RESET).0
    }

    /// `fmul` under the guest's control word: precision control chooses the significand
    /// width and rounding control the direction (SDM Vol 1 §8.1.5.2, §4.8.4.1). PC is
    /// listed as affecting exactly this instruction family.
    pub fn mul_ctl(a: F80, b: F80, ctl: Ctl) -> (F80, Exc) {
        let (r, exc, _) = Self::mul_rounded(a, b, ctl);
        (r, exc)
    }

    pub(crate) fn mul_rounded(a: F80, b: F80, ctl: Ctl) -> (F80, Exc, bool) {
        let sign = a.sign ^ b.sign;
        use Class::*;
        let base = binary_operand_exc(a, b);
        if let Some(n) = F80::binary_nan(a, b) {
            return (n, base, false);
        }
        match (a.class, b.class) {
            // `binary_nan` consumed every NaN and unsupported operand above.
            (Nan | Unsupported, _) | (_, Nan | Unsupported) => {
                (F80::indefinite(), base.with(Exc::IE), false)
            }
            // 0 × ∞ is an invalid operation with no NaN source → the indefinite.
            (Inf, Zero) | (Zero, Inf) => (F80::indefinite(), base.with(Exc::IE), false),
            (Inf, _) | (_, Inf) => (F80::inf(sign), base, false),
            (Zero, _) | (_, Zero) => (F80::zero(sign), base, false),
            (Normal, Normal) => {
                let m = (a.sig as u128) * (b.sig as u128);
                // value = m * 2^(a.exp + b.exp - 126); ref exponent (bit 127) = +1.
                let (v, e, up) = normalize_round_exc(sign, a.exp + b.exp + 1, m, ctl);
                (v, base.with(e), up)
            }
        }
    }

    pub fn div(a: F80, b: F80) -> F80 {
        F80::div_ctl(a, b, Ctl::RESET).0
    }

    /// `fdiv` under the guest's control word. See [`mul_ctl`](Self::mul_ctl).
    pub fn div_ctl(a: F80, b: F80, ctl: Ctl) -> (F80, Exc) {
        let (r, exc, _) = Self::div_rounded(a, b, ctl);
        (r, exc)
    }

    pub(crate) fn div_rounded(a: F80, b: F80, ctl: Ctl) -> (F80, Exc, bool) {
        let sign = a.sign ^ b.sign;
        use Class::*;
        let base = binary_operand_exc(a, b);
        if let Some(n) = F80::binary_nan(a, b) {
            return (n, base, false);
        }
        match (a.class, b.class) {
            (Nan | Unsupported, _) | (_, Nan | Unsupported) => {
                (F80::indefinite(), base.with(Exc::IE), false)
            }
            // ∞/∞ and 0/0 are invalid operations with no NaN source.
            (Inf, Inf) | (Zero, Zero) => (F80::indefinite(), base.with(Exc::IE), false),
            (Inf, _) => (F80::inf(sign), base, false),
            (_, Inf) => (F80::zero(sign), base, false),
            // finite / 0 — the divide-by-zero exception (#Z), NOT invalid: the result is
            // a correctly signed infinity, which is why this arm looks like a success.
            (_, Zero) => (F80::inf(sign), base.with(Exc::ZE), false),
            (Zero, _) => (F80::zero(sign), base, false),
            (Normal, Normal) => {
                // q = (a.sig << 64) / b.sig, a 65-bit quotient with 64 fraction bits.
                let num = (a.sig as u128) << 64;
                let q = num / (b.sig as u128);
                let rem = num % (b.sig as u128);
                // The true quotient is `q + rem/b.sig`. Compare that fraction against
                // 1/2 exactly — `2*rem` vs the divisor — rather than folding "nonzero"
                // into q's low bit, which is not a sticky bit at this width.
                let frac = (rem != 0).then(|| (2 * rem).cmp(&(b.sig as u128)));
                // q = (a.sig << 64) / b.sig carries a 2^-64 scale, so
                // value = q * 2^(a.exp - b.exp - 64) = q * 2^(ref_exp - 127) with
                // ref_exp = a.exp - b.exp + 63.
                let (v, e, up) =
                    normalize_round_frac_rounded(sign, a.exp - b.exp + 63, q, frac, ctl);
                (v, base.with(e), up)
            }
        }
    }

    pub fn sqrt(a: F80) -> F80 {
        F80::sqrt_ctl(a, Ctl::RESET).0
    }

    /// Square root under the guest's control word (SDM Vol 2A §3.2 FSQRT;
    /// Vol 1 §8.1.5.2 for precision control).
    pub fn sqrt_ctl(a: F80, ctl: Ctl) -> (F80, Exc) {
        use Class::*;
        let base = if a.operand_raises_invalid() {
            Exc::IE
        } else {
            Exc::NONE
        };
        if let Some(n) = F80::unary_nan(a) {
            return (n, base);
        }
        match a.class {
            Nan | Unsupported => (F80::indefinite(), base.with(Exc::IE)),
            Zero => (F80::zero(a.sign), base),
            // sqrt of a negative: invalid operation, no NaN source → the indefinite.
            _ if a.sign => (F80::indefinite(), base.with(Exc::IE)),
            Inf => (F80::inf(false), base),
            Normal => {
                // value = sig * 2^e2. Scale the significand by 2^s (s ≡ e2 mod 2 so
                // e2-s is even) into [2^126, 2^128) so its integer sqrt has ~64 bits;
                // then sqrt(value) = isqrt(sig<<s) * 2^((e2-s)/2).
                let e2 = a.exp - 63;
                let s: u32 = if e2 & 1 == 0 { 64 } else { 63 };
                let x = (a.sig as u128) << s;
                let (root, rem) = isqrt128(x);
                // sqrt(x) lies in [root, root+1). It exceeds the midpoint root+1/2 iff
                // x > (root+1/2)^2 = root^2 + root + 1/4, i.e. iff rem > root — the 1/4
                // cannot matter because both sides are integers. An exact tie is
                // impossible: it would need x = root^2 + root + 1/4, which is not an
                // integer, so sqrt never rounds to even.
                let frac = (rem != 0).then_some(if rem > root {
                    core::cmp::Ordering::Greater
                } else {
                    core::cmp::Ordering::Less
                });
                let (v, e) =
                    normalize_round_frac_exc(false, (e2 - s as i32) / 2 + 127, root, frac, ctl);
                (v, base.with(e))
            }
        }
    }

    /// SDM Vol 2A §3.3 FPREM, Operation: one exact truncating reduction step.
    pub fn rem(a: F80, b: F80) -> F80 {
        Self::rem_quotient(a, b, Ctl::RESET, false).0
    }

    /// SDM Vol 2A §3.3 FPREM/FPREM1, Operation: exact truncating/nearest-even
    /// quotient reduction, independent of RC and PC. Partial reductions truncate
    /// with N = 32..63, as permitted by both instructions.
    pub(crate) fn rem_quotient(a: F80, b: F80, ctl: Ctl, nearest: bool) -> (F80, Exc, bool, u8) {
        use Class::*;
        let base = binary_operand_exc(a, b);
        let finish = |mut r: F80, partial: bool, q: u8| {
            // SDM Vol 1 §8.5.5: an unmasked register underflow stores the
            // exact remainder with an exponent biased upward by 24576.
            let exc = if r.class == Normal && r.exp < EMIN && !ctl.masks_underflow() {
                r.exp += 24576;
                base.with(Exc::UE)
            } else {
                base
            };
            (r, exc, partial, q)
        };
        if let Some(n) = F80::binary_nan(a, b) {
            return (n, base, false, 0);
        }
        if a.class == Inf || b.class == Zero {
            return (F80::indefinite(), base.with(Exc::IE), false, 0);
        }
        if a.class == Zero || b.class == Inf {
            return finish(a, false, 0);
        }
        let d = a.exp - b.exp;
        let partial = d >= 64;
        let (mut q, remainder, exp, negative) = if d < -1 || (!nearest && d < 0) {
            return finish(a, false, 0);
        } else if d == -1 {
            if a.sig <= b.sig {
                return finish(a, false, 0);
            }
            (1, 2 * b.sig as u128 - a.sig as u128, a.exp, true)
        } else {
            let n = if partial { 32 + d % 32 } else { d };
            let numerator = (a.sig as u128) << n;
            let divisor = b.sig as u128;
            let mut q = numerator / divisor;
            let r = numerator % divisor;
            let up = nearest && !partial && (2 * r > divisor || (2 * r == divisor && q & 1 != 0));
            if up {
                q += 1;
            }
            (q, if up { divisor - r } else { r }, b.exp + d - n, up)
        };
        // Quotient condition codes encode its magnitude (SDM Vol 1 §8.1.3.2,
        // FPREM/FPREM1 quotient bits). The remainder's sign can change on rounding.
        q &= 7;
        let r = if remainder == 0 {
            F80::zero(a.sign)
        } else {
            let shift = (remainder as u64).leading_zeros();
            F80 {
                sign: a.sign ^ negative,
                class: Normal,
                exp: exp - shift as i32,
                sig: (remainder as u64) << shift,
            }
        };
        finish(r, partial, q as u8)
    }

    /// SDM Vol 2A §3.2 FSCALE, Table 3-36 and FPU Flags Affected. Scaling does
    /// not apply PC: it changes the exponent, rounding only on a range exception.
    pub(crate) fn scale(a: F80, b: F80, ctl: Ctl) -> (F80, Exc, bool) {
        use Class::*;
        let base = binary_operand_exc(a, b);
        if let Some(n) = F80::binary_nan(a, b) {
            return (n, base, false);
        }
        if b.class == Inf {
            return match (a.class, b.sign) {
                (Zero, false) | (Inf, true) => (F80::indefinite(), base.with(Exc::IE), false),
                (_, true) => (F80::zero(a.sign), base, false),
                _ => (F80::inf(a.sign), base, false),
            };
        }
        if matches!(a.class, Zero | Inf) {
            return (a, base, false);
        }
        let scale = if b.class == Zero || b.exp < 0 {
            0
        } else if b.exp >= 16 {
            if b.sign {
                -65536
            } else {
                65536
            }
        } else {
            b.to_i64_rc(3) as i32
        };
        let exp = a.exp + scale;
        if exp > EMAX {
            // SDM Vol 1 §8.5.4: an unmasked register overflow stores a result
            // biased downward by 24576; massive FSCALE overflow stores infinity.
            if ctl.0 & Exc::OE.0 == 0 {
                if exp - 24576 > EMAX {
                    // SDM Vol 1 §§4.9.1.6, 8.5.6; AMD APM Vol 1
                    // §§6.8.2.7, 6.8.4.2 Table 6-22; Vol 5 §FSCALE:
                    // finite -> infinity is inexact and rounds up in magnitude.
                    return (F80::inf(a.sign), base.with(Exc::OE).with(Exc::PE), true);
                }
                let r = F80 {
                    exp: exp - 24576,
                    ..a
                };
                return (r, base.with(Exc::OE), false);
            }
            let (r, e) = finish_exc(a.sign, exp, a.sig, Ctl(ctl.0 | 0x300), false);
            return (r, base.with(e), r.class == Inf);
        }
        if exp >= EMIN {
            return (F80 { exp, ..a }, base, false);
        }
        // SDM Vol 1 §8.5.5: register underflow uses the opposite bias, with
        // no significand loss. Massive FSCALE underflow stores signed zero.
        if !ctl.masks_underflow() {
            if exp + 24576 < EMIN {
                // SDM Vol 1 §§4.9.1.6, 8.5.6; AMD APM Vol 1
                // §§6.8.2.7, 6.8.4.2 Table 6-22; Vol 5 §FSCALE:
                // nonzero -> zero is inexact and rounds toward zero (C1=0).
                return (F80::zero(a.sign), base.with(Exc::UE).with(Exc::PE), false);
            }
            let r = F80 {
                exp: exp + 24576,
                ..a
            };
            return (r, base.with(Exc::UE), false);
        }
        let drop = (EMIN - exp) as u32;
        let kept = if drop >= 64 { 0 } else { a.sig >> drop };
        let lost = if drop >= 64 {
            a.sig
        } else {
            a.sig & ((1u64 << drop) - 1)
        };
        let cmp_half = if drop > 64 {
            core::cmp::Ordering::Less
        } else {
            lost.cmp(&(1u64 << (drop - 1)))
        };
        let up = rounds_up(ctl.rc(), a.sign, kept & 1 != 0, cmp_half, lost != 0);
        let kept = kept + u64::from(up);
        let r = if kept == 0 {
            F80::zero(a.sign)
        } else {
            let sh = kept.leading_zeros();
            F80 {
                sign: a.sign,
                class: Normal,
                exp: EMIN - sh as i32,
                sig: kept << sh,
            }
        };
        let e = if lost != 0 {
            Exc::UE.with(Exc::PE)
        } else {
            Exc::NONE
        };
        (r, base.with(e), up)
    }

    /// SDM Vol 1 §8.5.1.2 Table 8-10; Vol 2A §3.3 FCOM/FUCOM/FCOMI/FUCOMI:
    /// ordered compares reject any NaN; unordered compares reject only SNaNs
    /// and unsupported formats.
    pub(crate) fn compare_x87(a: F80, b: F80, unordered: bool) -> ((bool, bool, bool), Exc) {
        let invalid =
            binary_operand_exc(a, b).has(Exc::IE) || (!unordered && (a.is_nan() || b.is_nan()));
        let codes = if a.is_nan() || b.is_nan() || invalid {
            (true, true, true)
        } else {
            F80::compare(a, b)
        };
        (codes, if invalid { Exc::IE } else { Exc::NONE })
    }

    /// Compare for x87 `fcom`/`fucomi`: returns `(zf, pf, cf)` where unordered
    /// (a NaN operand) sets all three (matching the `ucomisd` mapping).
    pub fn compare(a: F80, b: F80) -> (bool, bool, bool) {
        use Class::*;
        if a.class == Nan || b.class == Nan {
            return (true, true, true);
        }
        let av = ordered_key(a);
        let bv = ordered_key(b);
        if av == bv {
            (true, false, false)
        } else if av < bv {
            (false, false, true)
        } else {
            (false, false, false)
        }
    }

    pub fn abs(mut self) -> F80 {
        self.sign = false;
        self
    }
    pub fn neg(mut self) -> F80 {
        self.sign = !self.sign;
        self
    }

    // --- Transcendentals ---
    //
    // x87 fsin/fcos/… cannot be made bit-exact to real Intel hardware (the FPU uses
    // proprietary 68-bit-internal polynomials + range reduction with documented
    // inaccuracies), so there is no bit-exact oracle. These use the host `f64` libm and
    // are validated to a bounded ULP against libm/Unicorn (see the x87 transcendental
    // differential). Isolating them behind these methods leaves a clean seam for a
    // future higher-precision full-80-bit implementation, selectable per-run.

    /// Apply an `f64` function through a round-trip to `f64` precision.
    #[inline]
    fn map_f64(self, f: impl Fn(f64) -> f64) -> F80 {
        F80::from_f64(f(f64::from_bits(self.to_f64())).to_bits())
    }

    /// `sin(x)` (x87 `fsin`).
    pub fn sin(self) -> F80 {
        self.map_f64(f64::sin)
    }

    /// `cos(x)` (x87 `fcos`).
    pub fn cos(self) -> F80 {
        self.map_f64(f64::cos)
    }

    /// `tan(x)` (x87 `fptan`, before the trailing `1.0` push).
    pub fn tan(self) -> F80 {
        self.map_f64(f64::tan)
    }

    /// `2^x - 1` (x87 `f2xm1`; the input is architecturally in `[-1, 1]`).
    pub fn exp2m1(self) -> F80 {
        self.map_f64(|x| x.exp2() - 1.0)
    }

    /// `atan2(y, x)` (x87 `fpatan` computes `atan(ST1/ST0)` with full quadrant range).
    pub fn atan2(y: F80, x: F80) -> F80 {
        let (yf, xf) = (f64::from_bits(y.to_f64()), f64::from_bits(x.to_f64()));
        F80::from_f64(yf.atan2(xf).to_bits())
    }

    /// `y * log2(x)` (x87 `fyl2x`).
    pub fn ylog2x(y: F80, x: F80) -> F80 {
        F80::mul(y, x.map_f64(f64::log2))
    }

    /// `y * log2(x + 1)` (x87 `fyl2xp1`; accurate for small `x` via `ln_1p`).
    pub fn ylog2xp1(y: F80, x: F80) -> F80 {
        let xf = f64::from_bits(x.to_f64());
        let l = xf.ln_1p() / core::f64::consts::LN_2;
        F80::mul(y, F80::from_f64(l.to_bits()))
    }
}

// --- Extended (full-80-bit) transcendentals ---
//
// The `Fast` path above rounds through `f64`/libm (~53-bit). This `Extended` path keeps
// the full 64-bit F80 significand via range reduction + Taylor/atanh series — every term
// is a factorial/odd-reciprocal (no minimax coefficients to get wrong), so it is correct
// by construction and validated by F80 self-consistency identities (sin²+cos²=1,
// exp2(log2 x)=x to ~80-bit), which the `f64` path cannot satisfy.
impl F80 {
    // 80-bit constants: the x87 fldpi/fldln2/fldl2e significands (bit 63 = integer bit).
    const PI: F80 = F80 {
        sign: false,
        class: Class::Normal,
        exp: 1,
        sig: 0xC90F_DAA2_2168_C235,
    };
    const HALF_PI: F80 = F80 {
        sign: false,
        class: Class::Normal,
        exp: 0,
        sig: 0xC90F_DAA2_2168_C235,
    };
    const QUARTER_PI: F80 = F80 {
        sign: false,
        class: Class::Normal,
        exp: -1,
        sig: 0xC90F_DAA2_2168_C235,
    };
    const LN2: F80 = F80 {
        sign: false,
        class: Class::Normal,
        exp: -1,
        sig: 0xB172_17F7_D1CF_79AC,
    };
    const LOG2E: F80 = F80 {
        sign: false,
        class: Class::Normal,
        exp: 0,
        sig: 0xB8AA_3B29_5C17_F0BC,
    };
    const ONE: F80 = F80 {
        sign: false,
        class: Class::Normal,
        exp: 0,
        sig: 0x8000_0000_0000_0000,
    };

    #[inline]
    fn fi(i: i64) -> F80 {
        F80::from_i64(i)
    }

    /// `sin(r)` and `cos(r)` for `r` in ~[-π/4, π/4] via Taylor series with incremental
    /// term update (denominators stay small — no overflowing factorials).
    fn sincos_poly(r: F80) -> (F80, F80) {
        let neg_r2 = F80::mul(r, r).neg();
        let (mut sterm, mut s) = (F80::ONE, F80::ONE); // S = sin(r)/r
        let (mut cterm, mut c) = (F80::ONE, F80::ONE); // C = cos(r)
        let mut k = 1i64;
        while k <= 11 {
            let k2 = 2 * k;
            sterm = F80::div(F80::mul(sterm, neg_r2), F80::fi(k2 * (k2 + 1)));
            s = F80::add(s, sterm);
            cterm = F80::div(F80::mul(cterm, neg_r2), F80::fi((k2 - 1) * k2));
            c = F80::add(c, cterm);
            k += 1;
        }
        (F80::mul(r, s), c)
    }

    /// Round `q` to the nearest `i64` (ties away from zero). Robust across the whole
    /// range — unlike `to_i64_rc`, which shift-overflows for `|q|` in [0.5, 1).
    fn round_to_i64(q: F80) -> i64 {
        match q.class {
            Class::Normal => {
                let e = q.exp; // value = (sig/2^63) * 2^e, sig bit 63 = integer bit
                if e < -1 {
                    return 0; // |q| < 0.5
                }
                if e == -1 {
                    return if q.sign { -1 } else { 1 }; // 0.5 <= |q| < 1
                }
                if e >= 63 {
                    return if q.sign { i64::MIN } else { i64::MAX }; // saturate (out of x87 domain)
                }
                let shift = (63 - e) as u32; // e in [0,62] → shift in [1,63]
                let int = q.sig >> shift;
                let frac = q.sig & ((1u64 << shift) - 1);
                let half = 1u64 << (shift - 1);
                let mag = int + (frac >= half) as u64;
                if q.sign {
                    (mag as i64).wrapping_neg()
                } else {
                    mag as i64
                }
            }
            _ => 0,
        }
    }

    /// Reduce `x` to `(r, quadrant & 3)` with `r` in ~[-π/4, π/4], `x ≈ r + quadrant*(π/2)`.
    fn reduce_quadrant(x: F80) -> (F80, i64) {
        let k = F80::round_to_i64(F80::div(x, F80::HALF_PI));
        let r = F80::sub(x, F80::mul(F80::fi(k), F80::HALF_PI));
        (r, k & 3)
    }

    /// `sin(x)` (Extended).
    pub fn sin_ext(self) -> F80 {
        if !matches!(self.class, Class::Normal | Class::Zero) {
            return self.map_f64(f64::sin);
        }
        let (r, q) = F80::reduce_quadrant(self);
        let (s, c) = F80::sincos_poly(r);
        match q {
            0 => s,
            1 => c,
            2 => s.neg(),
            _ => c.neg(),
        }
    }

    /// `cos(x)` (Extended).
    pub fn cos_ext(self) -> F80 {
        if !matches!(self.class, Class::Normal | Class::Zero) {
            return self.map_f64(f64::cos);
        }
        let (r, q) = F80::reduce_quadrant(self);
        let (s, c) = F80::sincos_poly(r);
        match q {
            0 => c,
            1 => s.neg(),
            2 => c.neg(),
            _ => s,
        }
    }

    /// `tan(x)` (Extended) = sin/cos through the quadrant.
    pub fn tan_ext(self) -> F80 {
        if !matches!(self.class, Class::Normal | Class::Zero) {
            return self.map_f64(f64::tan);
        }
        let (r, q) = F80::reduce_quadrant(self);
        let (s, c) = F80::sincos_poly(r);
        let (sin, cos) = match q {
            0 => (s, c),
            1 => (c, s.neg()),
            2 => (s.neg(), c.neg()),
            _ => (c.neg(), s),
        };
        F80::div(sin, cos)
    }

    /// `2^x - 1` (Extended) via `expm1(x·ln2)` — no cancellation near 0.
    pub fn exp2m1_ext(self) -> F80 {
        if !matches!(self.class, Class::Normal | Class::Zero) {
            return self.map_f64(|v| v.exp2() - 1.0);
        }
        let y = F80::mul(self, F80::LN2);
        let mut term = y; // k=1 term
        let mut acc = y;
        let mut k = 2i64;
        while k <= 24 {
            term = F80::div(F80::mul(term, y), F80::fi(k));
            acc = F80::add(acc, term);
            k += 1;
        }
        acc
    }

    /// `2·atanh(u) = ln((1+u)/(1-u))` via the odd-power series (`|u|` small ⇒ fast).
    fn two_atanh(u: F80) -> F80 {
        let u2 = F80::mul(u, u);
        let mut term = F80::ONE; // u^0
        let mut acc = F80::ONE;
        let mut k = 1i64;
        while k <= 30 {
            term = F80::mul(term, u2);
            acc = F80::add(acc, F80::div(term, F80::fi(2 * k + 1)));
            k += 1;
        }
        F80::mul(F80::mul(F80::fi(2), u), acc)
    }

    /// `log2(x)` for `x > 0` (Extended). `x = m·2^e`, `m` folded to ~[√½, √2), then
    /// `log2(x) = e + ln(m)·log2(e)` with `ln(m) = 2·atanh((m-1)/(m+1))`.
    fn log2_ext(x: F80) -> F80 {
        // Just above √2 (0xB504F333F9DE6485 ≈ 1.41421356): halve the mantissa, bump e.
        const SQRT2_SIG: u64 = 0xB504_F333_F9DE_6485;
        let (m, e) = if x.sig >= SQRT2_SIG {
            (
                F80 {
                    sign: false,
                    class: Class::Normal,
                    exp: -1,
                    sig: x.sig,
                },
                x.exp + 1,
            )
        } else {
            (
                F80 {
                    sign: false,
                    class: Class::Normal,
                    exp: 0,
                    sig: x.sig,
                },
                x.exp,
            )
        };
        let u = F80::div(F80::sub(m, F80::ONE), F80::add(m, F80::ONE));
        F80::add(F80::fi(e as i64), F80::mul(F80::two_atanh(u), F80::LOG2E))
    }

    /// `y · log2(x)` (Extended `fyl2x`).
    pub fn ylog2x_ext(y: F80, x: F80) -> F80 {
        if !matches!(x.class, Class::Normal) {
            return F80::ylog2x(y, x);
        }
        F80::mul(y, F80::log2_ext(x))
    }

    /// `y · log2(x + 1)` (Extended `fyl2xp1`). `ln(1+x) = 2·atanh(x/(2+x))` — accurate
    /// for small `x` (no `1+x` cancellation).
    pub fn ylog2xp1_ext(y: F80, x: F80) -> F80 {
        if !matches!(x.class, Class::Normal | Class::Zero) {
            return F80::ylog2xp1(y, x);
        }
        let u = F80::div(x, F80::add(F80::fi(2), x));
        let ln1px = F80::two_atanh(u);
        F80::mul(y, F80::mul(ln1px, F80::LOG2E))
    }

    /// `atan(t)` for `t >= 0` (Extended). Fold with π/4 when `t > tan(π/8)` so the series
    /// argument stays `< ~0.42`, then the alternating odd-power series.
    fn atan_nonneg(t: F80) -> F80 {
        let tanpi8 = F80::from_f64(0.414_213_562_373_095_f64.to_bits());
        let (w, base) = if ordered_key(t) > ordered_key(tanpi8) {
            (
                F80::div(F80::sub(t, F80::ONE), F80::add(t, F80::ONE)),
                F80::QUARTER_PI,
            )
        } else {
            (t, F80::zero(false))
        };
        let neg_w2 = F80::mul(w, w).neg();
        let mut term = w;
        let mut acc = w;
        let mut k = 1i64;
        while k <= 32 {
            term = F80::mul(term, neg_w2);
            acc = F80::add(acc, F80::div(term, F80::fi(2 * k + 1)));
            k += 1;
        }
        F80::add(base, acc)
    }

    /// `atan2(y, x)` (Extended `fpatan`), full quadrant range.
    pub fn atan2_ext(y: F80, x: F80) -> F80 {
        if !matches!(y.class, Class::Normal | Class::Zero)
            || !matches!(x.class, Class::Normal | Class::Zero)
        {
            return F80::atan2(y, x);
        }
        let (ay, ax) = (y.abs(), x.abs());
        let core = if matches!(ax.class, Class::Zero) {
            F80::HALF_PI // |y|/0 → π/2
        } else {
            let t = F80::div(ay, ax);
            if ordered_key(t) > ordered_key(F80::ONE) {
                F80::sub(F80::HALF_PI, F80::atan_nonneg(F80::div(ax, ay)))
            } else {
                F80::atan_nonneg(t)
            }
        };
        // Quadrant: x<0 reflects across π/2 (→ π − core); the sign of y flips the result.
        let mag = if x.sign {
            F80::sub(F80::PI, core)
        } else {
            core
        };
        if y.sign {
            mag.neg()
        } else {
            mag
        }
    }
}

/// Total-order key for finite/inf comparison (NaN handled by the caller).
fn ordered_key(a: F80) -> i128 {
    let mag: i128 = match a.class {
        Class::Zero => 0,
        Class::Inf => i128::MAX / 2,
        Class::Nan | Class::Unsupported => 0,
        // Normalized denormals can reach EMIN-63. Bias every finite magnitude
        // above zero before applying its sign (SDM Vol 2A §3.2 FCOM, Table 3-23).
        Class::Normal => (((a.exp + BIAS + 64) as i128) << 64) | a.sig as i128,
    };
    if a.sign {
        -mag
    } else {
        mag
    }
}

fn apply_sign(mag: u64, sign: bool) -> i64 {
    if sign {
        (mag as i64).wrapping_neg()
    } else {
        mag as i64
    }
}

/// Round-half-to-even decision for the integer part given the fractional bits.
fn decide_round(int: u64, frac: u64, half: u64, sign: bool, rc: u8) -> bool {
    match rc {
        1 => sign && frac != 0,  // toward -inf (down): round away only if negative
        2 => !sign && frac != 0, // toward +inf (up)
        3 => false,              // truncate (toward zero)
        _ => frac > half || (frac == half && (int & 1) != 0), // nearest even
    }
}

fn round_fraction_up(sig: u64, _pad: u32, sign: bool, rc: u8, below_half_possible: bool) -> bool {
    // Whole value is a pure fraction in (0, 0.5]; decide rounding to 0 or ±1.
    let _ = below_half_possible;
    match rc {
        1 => sign,
        2 => !sign,
        3 => false,
        _ => {
            // nearest: exactly 0.5 rounds to 0 (even); >0.5 impossible here (exp<-1)
            let _ = sig;
            false
        }
    }
}

/// Shift `v` right by `n`, rounding to nearest even (for f64 subnormal encode).
fn round_shift(v: u64, n: u32) -> u64 {
    if n == 0 {
        return v;
    }
    if n >= 64 {
        return 0;
    }
    let dropped = v & ((1u64 << n) - 1);
    let half = 1u64 << (n - 1);
    let mut r = v >> n;
    if dropped > half || (dropped == half && (r & 1) != 0) {
        r += 1;
    }
    r
}

/// Normalize `value = m * 2^(ref_exp - 127)` (where `ref_exp` is the exponent of
/// bit 127 of `m`) to a 64-bit significand with the integer bit at 63, rounding to
/// nearest even. Handles overflow to inf and underflow to denormal/zero.
fn normalize_round_exc(sign: bool, ref_exp: i32, m: u128, ctl: Ctl) -> (F80, Exc, bool) {
    normalize_round_frac_rounded(sign, ref_exp, m, None, ctl)
}

/// Should the kept significand be incremented, given the rounding mode, the sign, whether
/// the kept low bit is odd, how the discarded part compares with half a unit in the last
/// place, and whether anything was discarded at all?
///
/// SDM Vol 1 §4.8.4.1, Table 4-9. The directed modes care only about the *sign* and about
/// inexactness — "closest to but no greater than", "no less than", "no greater in
/// absolute value" — which is why they do not consult the tie at all.
fn rounds_up(
    rc: u8,
    sign: bool,
    lsb_odd: bool,
    cmp_half: core::cmp::Ordering,
    inexact: bool,
) -> bool {
    use core::cmp::Ordering::*;
    match rc {
        0 => cmp_half == Greater || (cmp_half == Equal && lsb_odd),
        1 => inexact && sign,  // toward −∞: away from zero only for negatives
        2 => inexact && !sign, // toward +∞
        _ => false,            // toward zero: truncate
    }
}

/// Round once at a binary grid, keeping division/square-root remainder below
/// `m` separately. Handles grids below all 128 source bits as well as exact ties.
fn round_bits(
    m: u128,
    drop: i32,
    frac: Option<core::cmp::Ordering>,
    sign: bool,
    rc: u8,
) -> (u128, bool, bool) {
    use core::cmp::Ordering::*;
    let (kept, cmp, inexact) = if drop > 0 {
        let (kept, lost, cmp) = if drop > 128 {
            (0, m, Less)
        } else if drop == 128 {
            (0, m, m.cmp(&(1 << 127)))
        } else {
            let lost = m & ((1u128 << drop) - 1);
            (m >> drop, lost, lost.cmp(&(1 << (drop - 1))))
        };
        let cmp = if cmp == Equal && frac.is_some() {
            Greater
        } else {
            cmp
        };
        (kept, cmp, lost != 0 || frac.is_some())
    } else {
        let cmp = if drop == 0 {
            frac.unwrap_or(Less)
        } else {
            Less
        };
        (m << -drop, cmp, frac.is_some())
    };
    let up = rounds_up(rc, sign, kept & 1 != 0, cmp, inexact);
    (kept + u128::from(up), inexact, up)
}

/// [`normalize_round`] where the true value is `m + f`, `0 < f < 1` in units of `m`'s
/// lowest bit, and `frac` is `f` compared against `1/2`. `None` means the value is
/// exactly `m`. Reports the exceptions it raised alongside the result.
///
/// This exists because the obvious shortcut is wrong in both directions. Folding "there
/// is a remainder" into `m`'s low bit — `m | 1` — is only a sticky bit when the value
/// is later shifted right far enough to discard that bit. When `m` is already 64 bits
/// nothing is shifted, so the OR changes the result outright; and when `m` is 65 bits
/// the discarded position IS the guard bit, so the OR forces a tie where the true value
/// rounded down. Doing that in `div` and `sqrt` is 1 ULP wrong on inexact results — on
/// nearly all of `sqrt`'s, since its significand is always 64 bits.
///
/// There is deliberately no flag-less wrapper: every caller wants the flags, and a
/// convenience overload nobody needs is how a site quietly stops reporting.
fn normalize_round_frac_exc(
    sign: bool,
    ref_exp: i32,
    m: u128,
    frac: Option<core::cmp::Ordering>,
    ctl: Ctl,
) -> (F80, Exc) {
    let (r, exc, _) = normalize_round_frac_rounded(sign, ref_exp, m, frac, ctl);
    (r, exc)
}

fn normalize_round_frac_rounded(
    sign: bool,
    ref_exp: i32,
    m: u128,
    frac: Option<core::cmp::Ordering>,
    ctl: Ctl,
) -> (F80, Exc, bool) {
    if m == 0 {
        return (F80::zero(sign), Exc::NONE, false);
    }
    // Precision control chooses how many significand bits survive; the rounding decision
    // is made ONCE, against that width, rather than by rounding to 64 and again to the
    // narrower one (which would double-round).
    let p = ctl.sig_bits();
    let hb = 127 - m.leading_zeros() as i32; // index of top set bit
    let mut exp = ref_exp - (127 - hb); // exponent of bit `hb`
    let drop = hb - (p as i32 - 1); // bits of `m` that fall below the kept field

    let (kept, inexact, mut up) = round_bits(m, drop, frac, sign, ctl.rc());
    let mut kept = kept as u64;
    if up && kept == 0 && p == 64 {
        exp += 1;
        kept = 1 << 63;
    } else if p < 64 && kept >> p != 0 {
        kept >>= 1;
        exp += 1;
    }
    // SDM Vol 1 §8.1.5.2 (p. 8-8): reduced precision clears the unused
    // right-hand significand bits. §4.8.3.2 (pp. 4-15–4-16): denormalization
    // inserts leading zeros, reducing significant bits within that same field.
    // DERIVED: at EMIN the denormal grid is 2^(EMIN-(p-1)), including for
    // PC=24/53. Round the original significand/remainder once on that grid
    // (§§4.9.1.5, 8.5.5), retaining guard bits through denormalization.
    if exp < EMIN && ctl.masks_underflow() {
        let grid = EMIN - ref_exp + 128 - p as i32;
        let (den, inexact, roundup) = round_bits(m, grid, frac, sign, ctl.rc());
        up = roundup;
        let exc = if inexact {
            Exc::UE.with(Exc::PE)
        } else {
            Exc::NONE
        };
        if den == 0 {
            return (F80::zero(sign), exc, up);
        }
        let hb = 127 - den.leading_zeros() as i32;
        return (
            F80 {
                sign,
                class: Class::Normal,
                exp: ref_exp - 127 + grid + hb,
                sig: (den as u64) << (63 - hb),
            },
            exc,
            up,
        );
    }
    // Place the kept field's top bit at bit 63, zeroing the unused low bits.
    let (r, exc) = pack_normal_exc(sign, exp, kept << (64 - p), ctl, inexact);
    // SDM Vol 1 §8.5.4, Table 4-11: masked overflow rounds to infinity
    // or the largest finite magnitude; unmasked overflow retains `up`.
    let up = if exc.has(Exc::OE) && ctl.0 & Exc::OE.0 != 0 {
        r.class == Class::Inf
    } else {
        up
    };
    (r, exc, up)
}

fn pack_normal_exc(sign: bool, exp: i32, mut sig: u64, ctl: Ctl, inexact: bool) -> (F80, Exc) {
    // Ensure the integer bit is set (renormalize if a subtraction cancelled it).
    if sig == 0 {
        // An exact zero out of cancellation raises nothing; a zero that came from
        // rounding a tiny value away is handled in `finish_exc`, which sees the real
        // exponent.
        return (F80::zero(sign), if inexact { Exc::PE } else { Exc::NONE });
    }
    if sig >> 63 == 0 {
        let sh = sig.leading_zeros();
        sig <<= sh;
        // exp of bit 63 decreases by sh
        return finish_exc(sign, exp - sh as i32, sig, ctl, inexact);
    }
    finish_exc(sign, exp, sig, ctl, inexact)
}

/// The largest finite double-extended value: significand all ones at the top exponent.
/// The masked response to overflow under three of the four rounding modes (SDM Vol 1
/// Table 4-11).
fn max_finite(sign: bool) -> F80 {
    F80 {
        sign,
        class: Class::Normal,
        exp: EMAX,
        sig: u64::MAX,
    }
}

/// Range-clamp the rounded value and report overflow / underflow.
///
/// `inexact` is the rounding path's own verdict, and it is a parameter rather than
/// something recomputed here because underflow's rule depends on it — and does so
/// differently depending on the mask (SDM Vol 1 §4.9.1.5):
///
/// - **UE masked** — reported "only when the result is both tiny and inexact".
/// - **UE not masked** — reported "when the result is non-zero tiny, regardless of
///   inexactness".
///
/// Getting that backwards over-reports underflow on every exact denormal result, which
/// is why it is spelled out rather than folded into one condition.
///
/// The masked OVERFLOW response is not simply ±∞ either: SDM Vol 1 Table 4-11 returns
/// the largest finite value in the direction the rounding mode leans away from infinity.
/// Returning `inf` for every mode makes `fmul` under round-toward-zero produce +∞ where
/// hardware produces the largest finite number.
fn finish_exc(sign: bool, exp: i32, sig: u64, ctl: Ctl, inexact: bool) -> (F80, Exc) {
    let mut exc = if inexact { Exc::PE } else { Exc::NONE };
    // SDM Vol 1 §§8.5.4–8.5.6: an unmasked register range exception
    // retains the rounded significand and biases the exponent by 24576.
    if (exp > EMAX && ctl.0 & Exc::OE.0 == 0) || (exp < EMIN && !ctl.masks_underflow()) {
        let (exp, range) = if exp > EMAX {
            (exp - 24576, Exc::OE)
        } else {
            (exp + 24576, Exc::UE)
        };
        return (
            F80 {
                sign,
                class: Class::Normal,
                exp,
                sig,
            },
            exc.with(range),
        );
    }
    if exp > EMAX {
        // Table 4-11, indexed by (rounding mode, sign of the true result).
        let to_inf = match ctl.rc() {
            0 => true,  // to nearest: ±∞
            1 => sign,  // toward -∞: -∞ for negative, max for positive
            2 => !sign, // toward +∞: +∞ for positive, max for negative
            _ => false, // toward zero: ±largest finite
        };
        let v = if to_inf {
            F80::inf(sign)
        } else {
            max_finite(sign)
        };
        // An overflowed result is inexact by construction — the true value did not fit.
        return (v, exc.with(Exc::OE).with(Exc::PE));
    }
    if exp < EMIN {
        let value = F80 {
            sign,
            class: Class::Normal,
            exp,
            sig,
        };
        let (bytes, encode_exc, _) = value.to_bytes_ctl(ctl);
        exc = exc.with(encode_exc);
        if inexact {
            exc = exc.with(Exc::UE);
        }
        return (F80::from_bytes(&bytes), exc);
    }
    (
        F80 {
            sign,
            class: Class::Normal,
            exp,
            sig,
        },
        exc,
    )
}

fn add_sub(a: F80, mut b: F80, subtract: bool, ctl: Ctl) -> (F80, Exc, bool) {
    use Class::*;
    let base = binary_operand_exc(a, b);
    // Before the sign flip, not after: a NaN result is the *source* operand, and
    // `fsub`'s negation of the subtrahend must not reach it. Flipping first yields a NaN
    // whose sign bit is inverted, where hardware keeps the source operand's sign.
    if let Some(n) = F80::binary_nan(a, b) {
        return (n, base, false);
    }
    if subtract {
        b.sign = !b.sign;
    }
    match (a.class, b.class) {
        (Nan | Unsupported, _) | (_, Nan | Unsupported) => {
            (F80::indefinite(), base.with(Exc::IE), false)
        }
        (Inf, Inf) => {
            if a.sign == b.sign {
                (F80::inf(a.sign), base, false)
            } else {
                // ∞ − ∞: invalid, no NaN source.
                (F80::indefinite(), base.with(Exc::IE), false)
            }
        }
        (Inf, _) => (F80::inf(a.sign), base, false),
        (_, Inf) => (F80::inf(b.sign), base, false),
        (Zero, Zero) => (F80::zero(a.sign && b.sign), base, false),
        (Zero, _) => (b, base, false),
        (_, Zero) => (a, base, false),
        (Normal, Normal) => {
            // Align to a common exponent using 128-bit significands (guard bits below).
            let (hi, lo) = if a.exp >= b.exp { (a, b) } else { (b, a) };
            let shift = (hi.exp - lo.exp) as u32;
            let hm = (hi.sig as u128) << 64;
            let lm = if shift >= 128 {
                if lo.sig != 0 {
                    1
                } else {
                    0
                }
            } else {
                let base = (lo.sig as u128) << 64;
                let shifted = base >> shift;
                // sticky: OR in whether any 1 bits were shifted out
                if shift > 0 && (base & ((1u128 << shift) - 1)) != 0 {
                    shifted | 1
                } else {
                    shifted
                }
            };
            // `hm = hi.sig << 64` moves hi.sig's bit 63 to bit 127 without changing its
            // value, so the exponent of bit 127 is `hi.exp` — which is what the
            // `normalize_round_exc` calls below pass.
            if hi.sign == lo.sign {
                let (sum, carry) = hm.overflowing_add(lm);
                if carry {
                    // Shouldn't happen: both < 2^127, sum < 2^128.
                    let (v, e, up) =
                        normalize_round_exc(hi.sign, hi.exp + 1, sum >> 1 | (1 << 127), ctl);
                    return (v, base.with(e), up);
                }
                let (v, e, up) = normalize_round_exc(hi.sign, hi.exp, sum, ctl);
                (v, base.with(e), up)
            } else {
                // Opposite signs: subtract magnitudes.
                if hm >= lm {
                    let diff = hm - lm;
                    if diff == 0 {
                        return (F80::zero(false), base, false);
                    }
                    let (v, e, up) = normalize_round_exc(hi.sign, hi.exp, diff, ctl);
                    (v, base.with(e), up)
                } else {
                    let (v, e, up) = normalize_round_exc(lo.sign, hi.exp, lm - hm, ctl);
                    (v, base.with(e), up)
                }
            }
        }
    }
}

/// Integer square root of a u128: `(floor(sqrt(x)), x - floor(sqrt(x))^2)`.
///
/// The remainder, not just an is-exact flag, because correctly rounding a square root
/// needs to know *where* between `root` and `root+1` the true value falls, and the
/// remainder is the only thing that says so.
fn isqrt128(x: u128) -> (u128, u128) {
    if x == 0 {
        return (0, 0);
    }
    // Newton's method with a good initial estimate.
    let mut r = 1u128 << ((128 - x.leading_zeros()) / 2 + 1);
    loop {
        let nr = (r + x / r) / 2;
        if nr >= r {
            break;
        }
        r = nr;
    }
    while r * r > x {
        r -= 1;
    }
    (r, x - r * r)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f(x: f64) -> F80 {
        F80::from_f64(x.to_bits())
    }
    fn back(a: F80) -> f64 {
        f64::from_bits(a.to_f64())
    }

    #[test]
    fn extended_encode_rounds_at_the_denormal_grid() {
        // SDM Vol 1 §4.8.4.1 Table 4-9, §§8.5.5–8.5.6:
        // include a tie, a carry to minimum normal, and complete significand loss.
        for (exp, sig, truncated, nearest) in [
            (EMIN - 2, (1 << 63) + 1, 1 << 61, 1 << 61),
            (EMIN - 1, u64::MAX, (1 << 63) - 1, 1 << 63),
            (EMIN - 64, 1 << 63, 0, 0),
            (EMIN - 64, (1 << 63) + 1, 0, 1),
            (EMIN - 200, u64::MAX, 0, 0),
        ] {
            for sign in [false, true] {
                for rc in 0..4 {
                    let ctl = Ctl(0x037f | rc << 10);
                    let up = (rc == 1 && sign) || (rc == 2 && !sign);
                    let expected = if rc == 0 {
                        nearest
                    } else {
                        truncated + u64::from(up)
                    };
                    let value = F80 {
                        sign,
                        class: Class::Normal,
                        exp,
                        sig,
                    };
                    let (bytes, exc, roundup) = value.to_bytes_ctl(ctl);
                    assert_eq!(
                        u64::from_le_bytes(bytes[..8].try_into().unwrap()),
                        expected,
                        "exp={exp} sig={sig:016x} sign={sign} rc={rc}"
                    );
                    assert_eq!(
                        u16::from_le_bytes(bytes[8..].try_into().unwrap()),
                        (u16::from(sign) << 15) | u16::from(expected >> 63 != 0)
                    );
                    assert_eq!(exc, Exc::UE.with(Exc::PE));
                    assert_eq!(roundup, expected > truncated);
                }
            }
        }
    }

    #[test]
    fn scale_massive_overflow_is_inexact_and_rounds_up() {
        // SDM Vol 1 §§8.5.4, 4.9.1.6; AMD APM Vol 1 §§6.8.2.7,
        // 6.8.4.2 Table 6-22; Vol 5 §FSCALE: finite -> infinity loses
        // precision and rounds upward in magnitude, even after exponent biasing.
        for sign in [false, true] {
            for rc in 0..4 {
                for pm in [0, 0x20] {
                    let ctl = Ctl((0x037f & !(0x08 | pm)) | rc << 10);
                    let (r, exc, up) =
                        F80::scale(f(if sign { -1.0 } else { 1.0 }), f(65536.0), ctl);
                    assert_eq!(r.to_bytes(), F80::inf(sign).to_bytes());
                    assert_eq!(exc.0, 0x28, "sign={sign}, cw={:04x}", ctl.0);
                    assert!(up, "sign={sign}, cw={:04x}", ctl.0);
                }
            }
        }
    }

    #[test]
    fn scale_massive_underflow_is_inexact_and_rounds_toward_zero() {
        // SDM Vol 1 §§8.5.5, 4.9.1.6; AMD APM Vol 1 §§6.8.2.7,
        // 6.8.4.2 Table 6-22; Vol 5 §FSCALE: nonzero -> zero loses
        // precision and rounds toward zero, even after exponent biasing.
        for sign in [false, true] {
            for rc in 0..4 {
                for pm in [0, 0x20] {
                    let ctl = Ctl((0x037f & !(0x10 | pm)) | rc << 10);
                    let (r, exc, up) =
                        F80::scale(f(if sign { -1.0 } else { 1.0 }), f(-65536.0), ctl);
                    assert_eq!(r.to_bytes(), F80::zero(sign).to_bytes());
                    assert_eq!(exc.0, 0x30, "sign={sign}, cw={:04x}", ctl.0);
                    assert!(!up, "sign={sign}, cw={:04x}", ctl.0);
                }
            }
        }
    }

    /// f64 ULP distance (finite values).
    fn ulp(a: f64, b: f64) -> u64 {
        let key = |x: f64| {
            let bits = x.to_bits() as i64;
            if bits < 0 {
                i64::MIN - bits
            } else {
                bits
            }
        };
        key(a).abs_diff(key(b))
    }

    /// Magnitude of the binary exponent of `|v|` (how many bits below 1.0). Used to show
    /// an identity residual is ~80-bit small, not just ~53-bit.
    fn exp_of(v: F80) -> i32 {
        match v.class {
            Class::Zero => -200,
            Class::Normal => v.exp,
            _ => 200,
        }
    }

    #[test]
    fn to_i64_rc_handles_half_to_one_range() {
        // |x| in [0.5,1) must not panic and must round per mode.
        // rc: 0=nearest-even, 1=down(-inf), 2=up(+inf), 3=trunc(0).
        assert_eq!(f(0.75).to_i64_rc(0), 1); // nearest
        assert_eq!(f(0.75).to_i64_rc(1), 0); // down
        assert_eq!(f(0.75).to_i64_rc(2), 1); // up
        assert_eq!(f(0.75).to_i64_rc(3), 0); // trunc
        assert_eq!(f(0.5).to_i64_rc(0), 0); // ties-to-even → 0
        assert_eq!(f(0.5).to_i64_rc(2), 1);
        assert_eq!(f(0.9).to_i64_rc(0), 1);
        assert_eq!(f(-0.75).to_i64_rc(0), -1);
        assert_eq!(f(-0.75).to_i64_rc(1), -1); // down (-inf)
        assert_eq!(f(-0.75).to_i64_rc(2), 0); // up (+inf)
        assert_eq!(f(-0.75).to_i64_rc(3), 0); // trunc
                                              // Boundaries just below 0.5 and at/above 1 still behave.
        assert_eq!(f(0.4).to_i64_rc(0), 0);
        assert_eq!(f(1.5).to_i64_rc(0), 2); // nearest-even
    }

    #[test]
    fn extended_transcendentals_round_to_libm() {
        // The Extended F80 result must round to the correct f64 (within 1 ULP of libm).
        for &x in &[0.1, 0.5, 0.7, 1.0, 1.3, 2.5, -0.4, -2.0, 3.0] {
            assert!(ulp(back(f(x).sin_ext()), x.sin()) <= 1, "sin({x})");
            assert!(ulp(back(f(x).cos_ext()), x.cos()) <= 1, "cos({x})");
            assert!(ulp(back(f(x).tan_ext()), x.tan()) <= 2, "tan({x})");
        }
        for &x in &[-1.0, -0.5, 0.0, 0.3, 0.75, 1.0] {
            assert!(
                ulp(back(f(x).exp2m1_ext()), x.exp2() - 1.0) <= 1,
                "exp2m1({x})"
            );
        }
        for &(y, x) in &[
            (1.0, 2.0),
            (-3.0, 1.0),
            (1.0, -1.0),
            (-2.0, -0.5),
            (5.0, 0.0),
        ] {
            assert!(
                ulp(back(F80::atan2_ext(f(y), f(x))), y.atan2(x)) <= 2,
                "atan2({y},{x})"
            );
        }
        for &(y, x) in &[(3.0, 8.0), (1.5, 10.0), (2.0, 0.5)] {
            assert!(
                ulp(back(F80::ylog2x_ext(f(y), f(x))), y * x.log2()) <= 2,
                "ylog2x({y},{x})"
            );
        }
        for &(y, x) in &[(2.0f64, 0.25f64), (1.0, 0.001), (3.0, -0.5)] {
            let want = y * (x.ln_1p() / std::f64::consts::LN_2);
            assert!(
                ulp(back(F80::ylog2xp1_ext(f(y), f(x))), want) <= 2,
                "ylog2xp1({y},{x})"
            );
        }
    }

    #[test]
    fn extended_beats_f64_on_identities() {
        // sin²+cos²=1 must hold to ~80-bit under Extended, but only ~53-bit under Fast —
        // proving the extra precision is real (not just an f64 result widened to F80).
        for &x in &[0.3f64, 0.7, 1.2, 2.9, -1.5] {
            let xf = f(x);
            let (se, ce) = (xf.sin_ext(), xf.cos_ext());
            let res_ext = F80::sub(F80::add(F80::mul(se, se), F80::mul(ce, ce)), F80::ONE);
            // Extended residual is below 2^-60 (near F80 epsilon 2^-63).
            assert!(
                exp_of(res_ext) <= -60,
                "sin²+cos²-1 exponent {} not ~80-bit for x={x}",
                exp_of(res_ext)
            );
            // Fast path residual is far larger (~2^-52), so Extended is strictly tighter.
            let (sf, cf) = (xf.sin(), xf.cos());
            let res_fast = F80::sub(F80::add(F80::mul(sf, sf), F80::mul(cf, cf)), F80::ONE);
            assert!(
                exp_of(res_ext) < exp_of(res_fast),
                "Extended residual (2^{}) not tighter than Fast (2^{}) for x={x}",
                exp_of(res_ext),
                exp_of(res_fast)
            );
        }
        // exp2(log2(x)) == x to ~80-bit: 2^(log2 x) via ylog2x(1,x) then exp2m1+1.
        for &x in &[1.5f64, 3.0, 7.5, 0.75] {
            let l = F80::ylog2x_ext(F80::ONE, f(x)); // log2(x)
            let back_x = F80::add(l.exp2m1_ext(), F80::ONE); // 2^l
            let res = F80::sub(back_x, f(x));
            let rel = exp_of(res) - exp_of(f(x));
            assert!(rel <= -58, "exp2(log2({x})) rel-exp {rel} not ~80-bit");
        }
    }

    #[test]
    fn roundtrip_f64() {
        for x in [
            0.0, 1.0, -1.0, 0.5, 2.0, 3.0, 1e300, 1e-300, 123456.789, -0.1,
        ] {
            assert_eq!(back(f(x)), x, "roundtrip {x}");
        }
    }

    #[test]
    fn basic_arith_matches_f64_when_exact() {
        // Values whose f64 arithmetic is exact must match f80 arithmetic exactly.
        assert_eq!(back(F80::add(f(1.0), f(2.0))), 3.0);
        assert_eq!(back(F80::sub(f(5.0), f(3.0))), 2.0);
        assert_eq!(back(F80::mul(f(3.0), f(4.0))), 12.0);
        assert_eq!(back(F80::div(f(12.0), f(4.0))), 3.0);
        assert_eq!(back(F80::div(f(1.0), f(2.0))), 0.5);
        assert_eq!(back(F80::sqrt(f(16.0))), 4.0);
        assert_eq!(back(F80::sqrt(f(2.0))), 2.0_f64.sqrt());
    }

    #[test]
    fn transcendentals_match_f64_libm() {
        // f64-precision transcendentals: the F80 result rounds back to the exact libm
        // f64 value.
        assert_eq!(back(f(0.7).sin()), 0.7_f64.sin());
        assert_eq!(back(f(0.7).cos()), 0.7_f64.cos());
        assert_eq!(back(f(0.6).tan()), 0.6_f64.tan());
        assert_eq!(back(f(0.3).exp2m1()), 0.3_f64.exp2() - 1.0);
        assert_eq!(back(F80::atan2(f(1.0), f(2.0))), 1.0_f64.atan2(2.0));
        // fyl2x: y * log2(x) — 3 * log2(8) = 9 exactly.
        assert_eq!(back(F80::ylog2x(f(3.0), f(8.0))), 9.0);
        // fyl2xp1: y * log2(1 + x).
        let want = 2.0 * (0.25_f64.ln_1p() / core::f64::consts::LN_2);
        assert_eq!(back(F80::ylog2xp1(f(2.0), f(0.25))), want);
    }

    #[test]
    fn extended_precision_beats_f64() {
        // (1 + 2^-60) computed in f80 keeps the low bit that f64 would drop; the
        // product with itself differs from the f64 result — proving >53-bit mantissa.
        let one = f(1.0);
        let tiny = F80::from_bytes(&{
            // 2^-60 as f80
            let v = F80 {
                sign: false,
                class: Class::Normal,
                exp: -60,
                sig: 1 << 63,
            };
            v.to_bytes()
        });
        let s = F80::add(one, tiny); // 1 + 2^-60, representable in f80, not f64
        assert_eq!(back(tiny), 2f64.powi(-60));
        // s rounded back to f64 is 1.0 (f64 can't hold it), but s*s in f80 keeps it.
        assert_eq!(back(s), 1.0);
        let sq = F80::mul(s, s); // 1 + 2^-59 + 2^-120
                                 // sq back to f64 = 1 + 2^-59 (the cross term survives; f64(1+2^-60)^2 == 1)
        assert_eq!(back(sq), 1.0 + 2f64.powi(-59));
    }

    #[test]
    fn to_int_rounding_modes() {
        // 1.5 under each RC: nearest->2 (even), truncate->1, down->1, up->2.
        assert_eq!(f(1.5).to_i64_rc(0), 2);
        assert_eq!(f(1.5).to_i64_rc(3), 1);
        assert_eq!(f(1.5).to_i64_rc(1), 1);
        assert_eq!(f(1.5).to_i64_rc(2), 2);
        assert_eq!(f(2.5).to_i64_rc(0), 2); // ties to even
        assert_eq!(f(-1.5).to_i64_rc(0), -2);
        assert_eq!(f(-1.5).to_i64_rc(3), -1);
        assert_eq!(f(3.7).to_i64_rc(0), 4);
        assert_eq!(f(3.7).to_i64_rc(3), 3);
        assert_eq!(F80::from_i64(42).to_i64_rc(0), 42);
    }

    #[test]
    fn bytes_roundtrip() {
        for x in [1.0, -2.5, 0.0, 1e100] {
            let a = f(x);
            let b = F80::from_bytes(&a.to_bytes());
            assert_eq!(back(b), x);
        }
    }

    /// `div` and `sqrt` must round exactly as the hardware does.
    ///
    /// The values are the real x87's, captured on an x86-64 host with `long double`
    /// arithmetic and written out here so this runs on ARM too — bit-identical 80-bit
    /// results on any host is the whole reason F80 exists, and a comparison that only
    /// works where the hardware lives would not check that.
    ///
    /// A sample of a wider sweep of 1799 cases; the sticky-bit shortcut these guard
    /// against is described on `normalize_round_frac_exc`.
    #[test]
    fn div_and_sqrt_round_like_the_hardware() {
        let bytes = |v: F80| {
            let b = v.to_bytes();
            (
                u64::from_le_bytes(b[0..8].try_into().unwrap()),
                u16::from_le_bytes([b[8], b[9]]),
            )
        };
        let of = |n: u32| F80::from_f64((n as f64).to_bits());

        #[allow(clippy::unreadable_literal)]
        let sqrts: &[(u32, u64, u16)] = &[
            (2, 0xb504f333f9de6484, 0x3fff),
            (3, 0xddb3d742c265539e, 0x3fff),
            (4, 0x8000000000000000, 0x4000),
            (5, 0x8f1bbcdcbfa53e0b, 0x4000),
            (6, 0x9cc470a0490973e8, 0x4000),
            (7, 0xa953fd4e97c74dbc, 0x4000),
            (8, 0xb504f333f9de6484, 0x4000),
            (9, 0xc000000000000000, 0x4000),
            (10, 0xca62c1d6d2da9490, 0x4000),
            (11, 0xd443949feb79a0b4, 0x4000),
            (12, 0xddb3d742c265539e, 0x4000),
            (13, 0xe6c15a230acf9b08, 0x4000),
            (14, 0xef77508b41fa4903, 0x4000),
            (15, 0xf7def58a7a76cd8c, 0x4000),
            (16, 0x8000000000000000, 0x4001),
            (17, 0x83f07b357f6837ad, 0x4001),
            (18, 0x87c3b666fb66cb63, 0x4001),
            (19, 0x8b7c19a3226fc42f, 0x4001),
            (20, 0x8f1bbcdcbfa53e0b, 0x4001),
            (21, 0x92a475c8a8f4299a, 0x4001),
            (22, 0x9617e2caa2b53669, 0x4001),
            (23, 0x997773abb820b3db, 0x4001),
            (24, 0x9cc470a0490973e8, 0x4001),
            (25, 0xa000000000000000, 0x4001),
            (26, 0xa32b2af8917fb30c, 0x4001),
            (27, 0xa646e17211cbfeb6, 0x4001),
            (28, 0xa953fd4e97c74dbc, 0x4001),
            (29, 0xac53452546cf9aa1, 0x4001),
            (30, 0xaf456e91b52c7784, 0x4001),
        ];
        for &(n, sig, exp) in sqrts {
            assert_eq!(bytes(F80::sqrt(of(n))), (sig, exp), "sqrt({n})", n = n);
        }

        #[allow(clippy::unreadable_literal)]
        let divs: &[(u32, u32, u64, u16)] = &[
            (1, 1, 0x8000000000000000, 0x3fff),
            (1, 2, 0x8000000000000000, 0x3ffe),
            (1, 3, 0xaaaaaaaaaaaaaaab, 0x3ffd),
            (1, 4, 0x8000000000000000, 0x3ffd),
            (1, 5, 0xcccccccccccccccd, 0x3ffc),
            (1, 6, 0xaaaaaaaaaaaaaaab, 0x3ffc),
            (1, 7, 0x9249249249249249, 0x3ffc),
            (1, 8, 0x8000000000000000, 0x3ffc),
            (1, 9, 0xe38e38e38e38e38e, 0x3ffb),
            (1, 10, 0xcccccccccccccccd, 0x3ffb),
            (2, 1, 0x8000000000000000, 0x4000),
            (2, 2, 0x8000000000000000, 0x3fff),
            (2, 3, 0xaaaaaaaaaaaaaaab, 0x3ffe),
            (2, 4, 0x8000000000000000, 0x3ffe),
            (2, 5, 0xcccccccccccccccd, 0x3ffd),
            (2, 6, 0xaaaaaaaaaaaaaaab, 0x3ffd),
            (2, 7, 0x9249249249249249, 0x3ffd),
            (2, 8, 0x8000000000000000, 0x3ffd),
            (2, 9, 0xe38e38e38e38e38e, 0x3ffc),
            (2, 10, 0xcccccccccccccccd, 0x3ffc),
            (3, 1, 0xc000000000000000, 0x4000),
            (3, 2, 0xc000000000000000, 0x3fff),
            (3, 3, 0x8000000000000000, 0x3fff),
            (3, 4, 0xc000000000000000, 0x3ffe),
            (3, 5, 0x999999999999999a, 0x3ffe),
            (3, 6, 0x8000000000000000, 0x3ffe),
            (3, 7, 0xdb6db6db6db6db6e, 0x3ffd),
            (3, 8, 0xc000000000000000, 0x3ffd),
            (3, 9, 0xaaaaaaaaaaaaaaab, 0x3ffd),
            (3, 10, 0x999999999999999a, 0x3ffd),
            (4, 1, 0x8000000000000000, 0x4001),
            (4, 2, 0x8000000000000000, 0x4000),
            (4, 3, 0xaaaaaaaaaaaaaaab, 0x3fff),
            (4, 4, 0x8000000000000000, 0x3fff),
            (4, 5, 0xcccccccccccccccd, 0x3ffe),
            (4, 6, 0xaaaaaaaaaaaaaaab, 0x3ffe),
            (4, 7, 0x9249249249249249, 0x3ffe),
            (4, 8, 0x8000000000000000, 0x3ffe),
            (4, 9, 0xe38e38e38e38e38e, 0x3ffd),
            (4, 10, 0xcccccccccccccccd, 0x3ffd),
            (5, 1, 0xa000000000000000, 0x4001),
            (5, 2, 0xa000000000000000, 0x4000),
            (5, 3, 0xd555555555555555, 0x3fff),
            (5, 4, 0xa000000000000000, 0x3fff),
            (5, 5, 0x8000000000000000, 0x3fff),
            (5, 6, 0xd555555555555555, 0x3ffe),
            (5, 7, 0xb6db6db6db6db6db, 0x3ffe),
            (5, 8, 0xa000000000000000, 0x3ffe),
            (5, 9, 0x8e38e38e38e38e39, 0x3ffe),
            (5, 10, 0x8000000000000000, 0x3ffe),
            (6, 1, 0xc000000000000000, 0x4001),
            (6, 2, 0xc000000000000000, 0x4000),
            (6, 3, 0x8000000000000000, 0x4000),
            (6, 4, 0xc000000000000000, 0x3fff),
            (6, 5, 0x999999999999999a, 0x3fff),
            (6, 6, 0x8000000000000000, 0x3fff),
            (6, 7, 0xdb6db6db6db6db6e, 0x3ffe),
            (6, 8, 0xc000000000000000, 0x3ffe),
            (6, 9, 0xaaaaaaaaaaaaaaab, 0x3ffe),
            (6, 10, 0x999999999999999a, 0x3ffe),
            (7, 1, 0xe000000000000000, 0x4001),
            (7, 2, 0xe000000000000000, 0x4000),
            (7, 3, 0x9555555555555555, 0x4000),
            (7, 4, 0xe000000000000000, 0x3fff),
            (7, 5, 0xb333333333333333, 0x3fff),
            (7, 6, 0x9555555555555555, 0x3fff),
            (7, 7, 0x8000000000000000, 0x3fff),
            (7, 8, 0xe000000000000000, 0x3ffe),
            (7, 9, 0xc71c71c71c71c71c, 0x3ffe),
            (7, 10, 0xb333333333333333, 0x3ffe),
            (8, 1, 0x8000000000000000, 0x4002),
            (8, 2, 0x8000000000000000, 0x4001),
            (8, 3, 0xaaaaaaaaaaaaaaab, 0x4000),
            (8, 4, 0x8000000000000000, 0x4000),
            (8, 5, 0xcccccccccccccccd, 0x3fff),
            (8, 6, 0xaaaaaaaaaaaaaaab, 0x3fff),
            (8, 7, 0x9249249249249249, 0x3fff),
            (8, 8, 0x8000000000000000, 0x3fff),
            (8, 9, 0xe38e38e38e38e38e, 0x3ffe),
            (8, 10, 0xcccccccccccccccd, 0x3ffe),
            (9, 1, 0x9000000000000000, 0x4002),
            (9, 2, 0x9000000000000000, 0x4001),
            (9, 3, 0xc000000000000000, 0x4000),
            (9, 4, 0x9000000000000000, 0x4000),
            (9, 5, 0xe666666666666666, 0x3fff),
            (9, 6, 0xc000000000000000, 0x3fff),
            (9, 7, 0xa492492492492492, 0x3fff),
            (9, 8, 0x9000000000000000, 0x3fff),
            (9, 9, 0x8000000000000000, 0x3fff),
            (9, 10, 0xe666666666666666, 0x3ffe),
            (10, 1, 0xa000000000000000, 0x4002),
            (10, 2, 0xa000000000000000, 0x4001),
            (10, 3, 0xd555555555555555, 0x4000),
            (10, 4, 0xa000000000000000, 0x4000),
            (10, 5, 0x8000000000000000, 0x4000),
            (10, 6, 0xd555555555555555, 0x3fff),
            (10, 7, 0xb6db6db6db6db6db, 0x3fff),
            (10, 8, 0xa000000000000000, 0x3fff),
            (10, 9, 0x8e38e38e38e38e39, 0x3fff),
            (10, 10, 0x8000000000000000, 0x3fff),
        ];
        for &(a, b, sig, exp) in divs {
            assert_eq!(
                bytes(F80::div(of(a), of(b))),
                (sig, exp),
                "{a}/{b}",
                a = a,
                b = b
            );
        }
    }
}
