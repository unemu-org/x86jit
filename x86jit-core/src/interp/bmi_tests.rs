use super::bmi_result;
use crate::ir::BmiOp::*;

#[test]
fn bmi_result_semantics() {
    // andn: ~a & b
    assert_eq!(bmi_result(0xF0, 0x0F, 1, Andn), (0x0F, false));
    assert_eq!(bmi_result(0xFF, 0x0F, 1, Andn), (0x00, false));
    // blsi: isolate lowest set bit; CF = a != 0
    assert_eq!(bmi_result(0x0C, 0, 4, Blsi), (0x04, true));
    assert_eq!(bmi_result(0, 0, 4, Blsi), (0, false));
    // blsr: clear lowest set bit; CF = a == 0
    assert_eq!(bmi_result(0x0C, 0, 4, Blsr), (0x08, false));
    assert_eq!(bmi_result(0, 0, 4, Blsr), (0, true));
    // blsmsk: mask up to lowest set bit; CF = a == 0
    assert_eq!(bmi_result(0x0C, 0, 4, Blsmsk), (0x07, false));
    assert_eq!(bmi_result(0, 0, 4, Blsmsk), (0xFFFF_FFFF, true));
    // bextr: extract `len` bits from `start` (ctrl = start | len<<8)
    assert_eq!(bmi_result(0xABCD, 4 | (8 << 8), 4, Bextr), (0xBC, false));
    // bzhi: zero bits from index up; CF = index > width-1
    assert_eq!(bmi_result(0xFFFF, 8, 4, Bzhi), (0xFF, false));
    assert_eq!(bmi_result(0xFFFF, 40, 4, Bzhi), (0xFFFF, true)); // idx > 31
                                                                 // pdep: deposit low bits of a into mask positions (1,2,4).
    assert_eq!(bmi_result(0b1011, 0b1_0110, 4, Pdep), (0b0_0110, false));
    // pext: pack a's bits at mask positions (1,2,4) low.
    assert_eq!(bmi_result(0b1_0110, 0b1_0110, 4, Pext), (0b111, false));
}
