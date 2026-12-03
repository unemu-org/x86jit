//! Embedder-provided widths are validated before any transfer or device verdict.
use x86jit_core::{MemTrap, Memory, MemoryModel, Prot, RegionKind, RmwOp};

fn memory(recovery: bool) -> Memory {
    let mut mem = Memory::new(MemoryModel::Flat { size: 0x1000 });
    for (addr, kind) in [
        (0x100, RegionKind::Ram),
        (0x200, RegionKind::Rom),
        (0x300, RegionKind::Trap),
    ] {
        mem.map(addr, 0x40, Prot::RW, kind).unwrap();
        mem.write_bytes(addr, &[0xa5; 0x40]).unwrap();
    }
    mem.set_host_fault_recovery(recovery);
    mem
}

#[test]
fn unsupported_widths_fail_before_touching_memory() {
    for recovery in [false, true] {
        let mem = memory(recovery);
        mem.mark_code(0x100, 0x240);
        mem.watch_range(0x100, 0x240);
        // Aligned, misaligned, region-crossing, ROM, MMIO, absent and overflowing.
        for addr in [0x100, 0x101, 0x13c, 0x200, 0x300, 0x400, u64::MAX] {
            for size in 0..=u8::MAX {
                if !(1..=8).contains(&size) {
                    // In particular, read(addr, 9) cannot copy past its u64 buffer.
                    assert_eq!(mem.read(addr, size), Err(MemTrap::Unmapped));
                    assert_eq!(mem.write(addr, 0, size), Err(MemTrap::Unmapped));
                }
                if !matches!(size, 1 | 2 | 4 | 8) {
                    assert_eq!(
                        mem.atomic_rmw(addr, 0, size, RmwOp::Xchg),
                        Err(MemTrap::Unmapped)
                    );
                    assert_eq!(mem.atomic_cas(addr, 0, 0, size), Err(MemTrap::Unmapped));
                }
            }
        }
        for addr in [0x100, 0x200, 0x300] {
            let mut bytes = [0; 0x40];
            mem.read_bytes(addr, &mut bytes).unwrap();
            assert_eq!(bytes, [0xa5; 0x40]);
        }
        assert!(unsafe {
            // SAFETY: this bookkeeping witness has no runnable stale translation; invalidation precedes resumed execution.
            mem.test_support_take_dirty_code()
        }
        .is_empty());
        assert!(mem.take_dirty_ranges().is_empty());
    }
}

#[test]
fn scalar_transfers_accept_every_one_to_eight_byte_width() {
    for recovery in [false, true] {
        let mem = memory(recovery);
        for addr in [0x100, 0x101] {
            for size in 1..=8 {
                mem.write_bytes(0x100, &[0xa5; 0x40]).unwrap();
                let value = 0x8877_6655_4433_2211;
                let expected = value & (u64::MAX >> ((8 - size) * 8));
                assert_eq!(mem.probe_write(addr, size), Ok(()));
                assert_eq!(mem.write(addr, value, size), Ok(()));
                assert_eq!(mem.read(addr, size), Ok(expected));
                let mut bytes = [0; 9];
                mem.read_bytes(addr, &mut bytes).unwrap();
                assert_eq!(
                    &bytes[..size as usize],
                    &value.to_le_bytes()[..size as usize]
                );
                assert!(bytes[size as usize..].iter().all(|&b| b == 0xa5));
            }
        }
        // probe_write copies nothing, so every width the wide-store helpers
        // probe (x87 and vector images included) stays valid within the region.
        assert_eq!(mem.probe_write(0x100, 16), Ok(()));
        assert_eq!(mem.probe_write(0x100, 48), Ok(()));
    }
}

#[test]
fn scalar_atomics_accept_exactly_their_supported_widths() {
    for recovery in [false, true] {
        let mem = memory(recovery);
        for addr in [0x100, 0x101] {
            for size in [1, 2, 4, 8] {
                mem.write(addr, 1, size).unwrap();
                assert_eq!(mem.atomic_rmw(addr, 2, size, RmwOp::Add), Ok(1));
                assert_eq!(mem.atomic_cas(addr, 3, 5, size), Ok(3));
                assert_eq!(mem.read(addr, size), Ok(5));
            }
        }
    }
}

#[test]
fn slice_transfers_keep_their_arbitrary_lengths() {
    for recovery in [false, true] {
        let mem = memory(recovery);
        for size in [0, 9, 16, 17, 32, 64] {
            let expected = vec![0x5a; size];
            let mut actual = vec![0; size];
            mem.write_bytes(0x100, &expected).unwrap();
            mem.read_bytes(0x100, &mut actual).unwrap();
            assert_eq!(actual, expected);
            assert_eq!(mem.code_slice(0x100, size).unwrap(), expected);
            assert!(mem.write_ram_guest(0x100, &expected));
            actual.fill(0);
            assert!(mem.read_ram_guest(0x100, &mut actual));
            assert_eq!(actual, expected);
        }
    }
}
