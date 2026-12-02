use super::*;
use crate::{MemoryModel, Prot, RegionKind};

#[test]
fn trap_ranges_match_individual_transfers_across_wraps() {
    // SDM Vol 2B §4.3, REP/MOVS Operation: wrap each next index to
    // address size, then add the segment base; element bytes stay contiguous.
    let intervals = [(0, 4), (0x20, 0x25), (0xfffe, 0x10002)];
    let mut mem = Memory::new(MemoryModel::Flat { size: 0x20000 });
    for (first, end) in intervals {
        mem.map(first, (end - first) as usize, Prot::RW, RegionKind::Trap)
            .unwrap();
    }
    for bits in [16, 32, 64] {
        let mask = u64::MAX >> (64 - bits);
        for elem in [1, 2, 4, 8] {
            for start in [0, 1, 0x10, 0x1f, 0x25, 0xfffd, mask - 8, mask - 1, mask] {
                for base in [0, 0x20, u64::MAX - 0x10] {
                    for df in [false, true] {
                        for count in [0, 1, 2, 3, 9] {
                            let mut cpu = CpuState::new();
                            cpu.gpr[RCX] = count;
                            cpu.gpr[RSI] = start;
                            cpu.flags.df = df;
                            let mut index = start & mask;
                            let mut expected = false;
                            for _ in 0..count {
                                let at = base.wrapping_add(index);
                                for byte in 0..elem {
                                    let a = at.wrapping_add(u64::from(byte));
                                    expected |=
                                        intervals.iter().any(|&(lo, end)| lo <= a && a < end);
                                }
                                index = if df {
                                    index.wrapping_sub(u64::from(elem))
                                } else {
                                    index.wrapping_add(u64::from(elem))
                                } & mask;
                            }
                            assert_eq!(string_touches_trap(&cpu, &mem, StrOp::Lods, elem, RepKind::Rep, bits, base, 0), expected, "bits={bits} elem={elem} start={start:x} base={base:x} df={df} count={count}");
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn complete_offset_cycles_and_non_repeated_zero_count() {
    let mut mem = Memory::new(MemoryModel::Flat { size: 0x10000 });
    mem.map(0x1234, 1, Prot::RW, RegionKind::Trap).unwrap();
    let mut cpu = CpuState::new();
    for bits in [16, 32, 64] {
        cpu.gpr[RCX] = u64::MAX;
        for df in [false, true] {
            cpu.flags.df = df;
            assert!(string_touches_trap(
                &cpu,
                &mem,
                StrOp::Stos,
                8,
                RepKind::Rep,
                bits,
                0,
                0
            ));
        }
    }
    cpu.gpr[RCX] = 0;
    cpu.gpr[RDI] = 0x1234;
    assert!(!string_touches_trap(
        &cpu,
        &mem,
        StrOp::Stos,
        1,
        RepKind::Rep,
        64,
        0,
        0
    ));
    assert!(string_touches_trap(
        &cpu,
        &mem,
        StrOp::Stos,
        1,
        RepKind::None,
        64,
        0,
        0
    ));
}
