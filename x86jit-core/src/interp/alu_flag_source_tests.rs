use super::*;

fn decoded(r: &AluResult) -> (bool, bool) {
    let mut flags = CpuState::new().flags;
    apply(&mut flags, FlagMask::ALL, r);
    (flags.pf(), flags.af())
}

#[test]
fn add_and_sub_sources_decode_to_the_defined_pf_and_af() {
    for size in [1u8, 2, 4, 8] {
        for a in (0..=0x1ffu64).chain([u64::MAX, 0x8000_0000_0000_000f]) {
            for b in (0..=0x2fu64).chain([0xff, 0xffff, u64::MAX >> 1]) {
                for c in [0, 1] {
                    let (am, bm) = (a & mask(size), b & mask(size));
                    let even = |v: u64| (v as u8).count_ones().is_multiple_of(2);
                    let r = alu_add(a, b, c, size);
                    let wide = u128::from(am) + u128::from(bm) + u128::from(c);
                    assert_eq!(r.res, wide as u64 & mask(size));
                    assert_eq!(
                        r.cf,
                        wide >> (size * 8) != 0,
                        "add {size} {a:#x} {b:#x} {c}"
                    );
                    let carry3 = (am & 0xf) + (bm & 0xf) + c > 0xf;
                    assert_eq!(
                        decoded(&r),
                        (even(r.res), carry3),
                        "add {size} {a:#x} {b:#x} {c}"
                    );
                    let r = alu_sub(a, b, c, size);
                    let borrow3 = (am & 0xf) < (bm & 0xf) + c;
                    assert_eq!(
                        decoded(&r),
                        (even(r.res), borrow3),
                        "sub {size} {a:#x} {b:#x} {c}"
                    );
                }
            }
        }
    }
    for v in [0u64, 1, 3, 0x80, 0x1ff, u64::MAX] {
        let r = alu_logic(v, 8);
        assert_eq!(
            decoded(&r),
            ((v as u8).count_ones().is_multiple_of(2), false)
        );
    }
}
