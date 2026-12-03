//! Which stores into a tagged page queue a notice (`CodeCover`, xj-to9.116):
//! each source of coverage, its edges, its end, and its publication order.
use super::*;
use crate::{Prot, Vm, VmConfig};
use std::sync::atomic::{AtomicU32, AtomicU8};

thread_local! {
    /// Runs once between a store's read of the window and of the cover.
    pub(super) static BETWEEN_READS: Cell<Option<fn(&CodeCover)>> = const { Cell::new(None) };
}

const PAGES: u64 = 0x10;

fn vm() -> Vm {
    let mut vm = Vm::new(VmConfig::flat(PAGES << 12));
    vm.map(0, (PAGES << 12) as usize, Prot::RWX, RegionKind::Ram)
        .unwrap();
    // Every page tested holds code elsewhere, so its tag never comes or goes.
    for page in 1..8 {
        vm.mem.mark_code_sources((page << 12) + 0xf00, 1);
    }
    vm.mem.take_dirty_code();
    vm
}

/// Whether a store of `len` bytes at `addr` queues a notice.
fn noticed(mem: &Memory, addr: u64, len: usize) -> bool {
    mem.note_write(addr, len);
    let noticed = mem.has_dirty_code();
    mem.take_dirty_code();
    noticed
}

/// The bytes `[lo, hi)`, and no other near them, are covered.
fn covers_exactly(mem: &Memory, lo: u64, hi: u64) {
    for len in [1u64, 2, 3, 4, 8, 16] {
        for addr in lo - 20..hi + 20 {
            assert_eq!(
                noticed(mem, addr, len as usize),
                addr < hi && addr + len > lo,
                "{len} bytes at {addr:#x} against {lo:#x}..{hi:#x}"
            );
        }
    }
}

const EDGES: [(u64, u32); 8] = [
    (0x1100, 1),
    (0x1100, 6),
    (0x113d, 6),
    (0x1140, 64),
    (0x113f, 66),
    (0x1201, 300),
    (0x1ffd, 6),
    (0x2000, 5),
];

#[cfg(debug_assertions)]
#[test]
fn coverage_assertion_detects_holes_across_granules_and_pages() {
    for (start, len) in EDGES {
        let end = start + u64::from(len);
        let vm = vm();
        vm.mem.mark_code_sources(start, len);
        vm.mem.assert_code_covered(start, end);
        vm.mem.assert_code_covered(start, start);
        for hole in [
            start,
            start + 1,
            end - 1,
            (start | 63) + 1,
            (start | 0xfff) + 1,
        ]
        .into_iter()
        .filter(|&hole| hole < end)
        {
            let vm = self::vm();
            if hole > start {
                vm.mem.mark_code_sources(start, (hole - start) as u32);
            }
            if hole + 1 < end {
                vm.mem.mark_code_sources(hole + 1, (end - hole - 1) as u32);
            }
            assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                vm.mem.assert_code_covered(start, end);
            }))
            .is_err());
        }
    }
}

#[test]
fn sources_of_shared_code_are_covered_to_the_byte() {
    for (start, len) in EDGES {
        let vm = vm();
        assert!(!noticed(&vm.mem, start, len as usize));
        vm.mem.mark_code_sources(start, len);
        covers_exactly(&vm.mem, start, start + u64::from(len));
    }
}

#[test]
fn sources_of_private_proofs_are_covered_to_the_byte() {
    for (start, len) in EDGES {
        let vm = vm();
        let _owner = vm.mem.register_code_sources(&[(start, len)]);
        covers_exactly(&vm.mem, start, start + u64::from(len));
    }
    let vm = vm();
    let _owner = vm.mem.register_code_sources(&[(0x1100, 4), (0x2040, 4)]);
    covers_exactly(&vm.mem, 0x1100, 0x1104);
    covers_exactly(&vm.mem, 0x2040, 0x2044);
}

#[test]
fn a_lift_window_covers_its_pages_until_the_lift_ends() {
    for (start, len) in EDGES {
        let vm = vm();
        let lift = LiftSource::new(&vm.mem);
        lift.watch(start, len as usize);
        let end = start + u64::from(len);
        for addr in start..end {
            assert!(noticed(&vm.mem, addr, 1), "{addr:#x}");
        }
        assert!(noticed(&vm.mem, start - 1, 2));
        assert!(noticed(&vm.mem, end - 1, 4));
        assert!(!noticed(&vm.mem, 0x3100, 4));
        // Another lift of the page keeps the window open.
        let other = LiftSource::new(&vm.mem);
        other.watch(start, 1);
        other.watch(start, 1);
        drop(lift);
        assert!(noticed(&vm.mem, start, 1));
        drop(other);
        assert!(!noticed(&vm.mem, start, len as usize));
    }
}

#[test]
fn a_lift_window_hands_over_to_its_sources() {
    let vm = vm();
    let lift = LiftSource::new(&vm.mem);
    lift.watch(0x1100, 15);
    let owner = vm.mem.register_code_sources(&[(0x1100, 5)]);
    drop(lift);
    covers_exactly(&vm.mem, 0x1100, 0x1105);
    drop(owner);
}

#[test]
fn a_store_between_a_lifts_cover_and_its_windows_close_sees_one_of_them() {
    let vm = vm();
    vm.mem.code_cover.open_window(1);
    // The lift registers its source and ends between the store's two reads.
    BETWEEN_READS.set(Some(|cover| {
        cover.cover(1, 0x1100, 0x1104);
        cover.close_window(1);
    }));
    let cover = &vm.mem.code_cover;
    assert!(cover.overlaps(cover.slot(1), 0x1100, 0x1101));
    assert!(BETWEEN_READS.take().is_none());
}

#[test]
fn a_page_marked_by_the_embedder_or_a_fetch_policy_is_covered_whole() {
    let vm = vm();
    vm.mem.mark_code(0x1100, 1);
    for addr in [0x1000, 0x1200, 0x1fff] {
        assert!(noticed(&vm.mem, addr, 1));
    }
    assert!(!noticed(&vm.mem, 0x2100, 1));
    let mut vm = self::vm();
    assert!(!noticed(&vm.mem, 0x2100, 1));
    vm.mem
        .set_fetch_policy(Arc::new(|_| crate::FetchVerdict::Allow));
    assert!(noticed(&vm.mem, 0x2100, 1));
}

#[test]
fn pages_with_declared_views_are_covered_whole() {
    // Declared before and after the code is tagged.
    for before in [false, true] {
        let vm = vm();
        if before {
            vm.mem.declare_code_alias(0x1000, 0x9000, 0x1000).unwrap();
        }
        vm.mem.mark_code_sources(0x1100, 4);
        if !before {
            assert!(!noticed(&vm.mem, 0x1104, 1));
            vm.mem.declare_code_alias(0x1000, 0x9000, 0x1000).unwrap();
        }
        for addr in [0x1100, 0x9100, 0x1800, 0x9800] {
            assert!(noticed(&vm.mem, addr, 1), "{addr:#x} {before}");
        }
        // A lift through one view, a store through the other.
        let lift = LiftSource::new(&vm.mem);
        lift.watch(0x9200, 4);
        assert!(noticed(&vm.mem, 0x1200, 1));
        drop(lift);
        vm.mem.remove_code_alias(0x1000, 0x9000, 0x1000);
        assert!(noticed(&vm.mem, 0x1100, 1));
    }
}

#[test]
fn a_store_reaches_the_running_block_whether_or_not_it_is_filtered() {
    // The walk learns of its own block's bytes by host address, before the
    // tag; the filter may skip the notice of bytes nobody registered.
    struct Seen<'a>(&'a Memory, Cell<bool>);
    impl InterpreterMemory for Seen<'_> {
        fn normal(&self) -> &Memory {
            self.0
        }
        fn note_host_block_write(&self, _: u64, _: u64, _: usize) {
            self.1.set(true);
        }
        fn read<const ROUTED: bool>(&self, _: u64, _: u8) -> Result<u64, MemTrap> {
            unreachable!()
        }
        fn write<const ROUTED: bool>(&self, _: u64, _: u64, _: u8) -> Result<(), MemTrap> {
            unreachable!()
        }
        fn probe_write<const ROUTED: bool>(&self, _: u64, _: u8) -> Result<(), MemTrap> {
            unreachable!()
        }
        fn wide_read<const ROUTED: bool>(&self, _: u64, _: &mut [u8]) -> Result<(), u64> {
            unreachable!()
        }
        fn wide_write<const ROUTED: bool>(&self, _: u64, _: &[u8]) -> Result<(), u64> {
            unreachable!()
        }
    }
    let vm = vm();
    let seen = Seen(&vm.mem, Cell::new(false));
    vm.mem.note_write_observed(0x1100, 4, &seen);
    assert!(seen.1.get() && !vm.mem.has_dirty_code());
}

#[test]
fn coverage_ends_with_the_tag_and_returns_with_new_code() {
    let mut vm = Vm::new(VmConfig::flat(PAGES << 12));
    vm.map(0, (PAGES << 12) as usize, Prot::RWX, RegionKind::Ram)
        .unwrap();
    for round in 0..4u64 {
        // Private registrations, shared marks, and a whole-cache clear.
        let owner = vm.mem.register_code_sources(&[(0x1100, 4)]);
        assert!(noticed(&vm.mem, 0x1100, 1));
        assert!(!noticed(&vm.mem, 0x1800, 1));
        drop(owner);
        assert!(!vm.mem.is_code_page(1));
        vm.mem.mark_code_sources(0x1800 + round, 4);
        assert!(!noticed(&vm.mem, 0x1100, 1), "round {round}: stale");
        assert!(noticed(&vm.mem, 0x1800 + round, 1));
        match round {
            0 => vm.mem.clear_code_page(1),
            1 => vm.mem.release_code_registration(1),
            _ => vm.mem.clear_all_code_pages(),
        }
        assert!(!vm.mem.is_code_page(1));
        vm.mem.mark_code_sources(0x1f00, 4);
        assert!(!noticed(&vm.mem, 0x1800 + round, 1), "round {round}: stale");
        vm.mem.clear_code_page(1);
    }
    // A registration that outlives its memory's tables.
    let owner = vm.mem.register_code_sources(&[(0x1100, 4)]);
    drop(vm);
    drop(owner);
}

#[test]
fn private_proofs_stay_covered_when_shared_code_is_cleared() {
    let vm = vm();
    let _owner = vm.mem.register_code_sources(&[(0x1100, 4)]);
    vm.mem.mark_code_sources(0x1200, 4);
    for clear in 0..3 {
        match clear {
            0 => vm.mem.clear_code_page(1),
            1 => vm.mem.release_code_registration(1),
            _ => vm.mem.clear_all_code_pages(),
        }
        assert!(vm.mem.is_code_page(1));
        covers_exactly(&vm.mem, 0x1100, 0x1104);
    }
}

#[test]
fn pages_that_share_a_slot_merge_and_outlive_each_other() {
    let far = 1 + COVER_SLOTS;
    let size = (far + 2) << 12;
    let mut vm = Vm::new(VmConfig::flat(size));
    vm.map(0, size as usize, Prot::RWX, RegionKind::Ram)
        .unwrap();
    let near = vm.mem.register_code_sources(&[(0x1100, 4)]);
    let other = vm.mem.register_code_sources(&[((far << 12) + 0x200, 4)]);
    assert!(noticed(&vm.mem, 0x1100, 1));
    assert!(noticed(&vm.mem, (far << 12) + 0x200, 1));
    // Merged: only more notices.
    assert!(noticed(&vm.mem, 0x1200, 1));
    drop(near);
    assert!(noticed(&vm.mem, (far << 12) + 0x200, 1));
    let near = vm.mem.register_code_sources(&[(0x1300, 4)]);
    drop(other);
    assert!(noticed(&vm.mem, 0x1300, 1));
    drop(near);
    let again = vm.mem.register_code_sources(&[(0x1500, 4)]);
    assert!(!noticed(&vm.mem, 0x1300, 1));
    drop(again);
}

/// The store-buffering litmus of the handshake alone, on one byte: the store
/// writes it and reads the window, the lift opens the window and reads it.
/// Each side's load hits a copy it read before the round, so either fence
/// missing lets both read the old value. No other barrier takes part: the
/// store side calls no `writer_fence`.
#[test]
fn a_store_and_a_lift_never_both_miss_each_other() {
    const ROUNDS: u32 = 1_000_000;
    #[repr(align(256))]
    struct Line<T>(T);
    let cover = CodeCover::new(16);
    let byte = Line(AtomicU32::new(0));
    let (ready, go, done) = (
        Line(AtomicU32::new(0)),
        Line(AtomicU32::new(0)),
        Line(AtomicU32::new(0)),
    );
    let missed = Line(AtomicU32::new(0));
    let closed = Line(AtomicU32::new(0));
    let wait = |word: &AtomicU32, value: u32| {
        let mut spins = 0u32;
        while word.load(Ordering::Acquire) != value {
            spins += 1;
            if spins.is_multiple_of(1 << 14) {
                std::thread::yield_now();
            }
            std::hint::spin_loop();
        }
    };
    let mut forbidden = 0;
    std::thread::scope(|scope| {
        scope.spawn(|| {
            for round in 1..=ROUNDS {
                wait(&closed.0, round - 1);
                // Own copies of the words the store reads.
                assert!(!cover.touches(0x1100, 0x1101));
                ready.0.store(round, Ordering::Release);
                wait(&go.0, round);
                byte.0.store(round, Ordering::Relaxed);
                let noticed = cover.touches(0x1100, 0x1101);
                missed.0.store(u32::from(!noticed), Ordering::Relaxed);
                done.0.store(round, Ordering::Release);
            }
        });
        for round in 1..=ROUNDS {
            wait(&ready.0, round);
            std::hint::black_box(byte.0.load(Ordering::Relaxed));
            go.0.store(round, Ordering::Release);
            for _ in 0..round % 96 {
                std::hint::spin_loop();
            }
            cover.open_window(1);
            let read = byte.0.load(Ordering::Relaxed);
            wait(&done.0, round);
            if missed.0.load(Ordering::Relaxed) != 0 && read != round {
                forbidden += 1;
            }
            cover.close_window(1);
            closed.0.store(round, Ordering::Release);
        }
    });
    assert_eq!(forbidden, 0, "of {ROUNDS} rounds");
}

/// A store that races a lift: either it queues a notice, or the lift read the
/// byte it wrote. The page stays tagged, so no process barrier takes part.
#[test]
fn a_racing_store_is_noticed_or_read_by_the_lift() {
    const ROUNDS: u32 = if cfg!(debug_assertions) {
        30_000
    } else {
        400_000
    };
    let vm = vm();
    let mem = &vm.mem;
    let host = mem.host_base() as usize;
    // A new granule and byte most rounds; the sticky coverage of past rounds
    // is cleared often.
    let start = AtomicU32::new(0);
    let ended = AtomicU32::new(0);
    let byte = |round: u32| 0x1040 + u64::from(round % 16) * 64 + u64::from(round % 61);
    // SAFETY: mapped RAM, accessed atomically on both sides.
    let cell = |round: u32| unsafe { &*((host + byte(round) as usize) as *const AtomicU8) };
    let wait = |word: &AtomicU32, value: u32| {
        let mut spins = 0u32;
        while word.load(Ordering::Acquire) != value {
            spins += 1;
            if spins.is_multiple_of(1024) {
                std::thread::yield_now();
            }
            std::hint::spin_loop();
        }
    };
    std::thread::scope(|scope| {
        scope.spawn(|| {
            for round in 1..=ROUNDS {
                wait(&start, round);
                for _ in 0..round % 7 {
                    std::hint::spin_loop();
                }
                cell(round).store(round as u8 | 1, Ordering::Relaxed);
                mem.note_write(byte(round), 1);
                ended.store(round, Ordering::Release);
            }
        });
        for round in 1..=ROUNDS {
            cell(round).store(0, Ordering::Relaxed);
            start.store(round, Ordering::Release);
            for _ in 0..round % 5 {
                std::hint::spin_loop();
            }
            let lift = LiftSource::new(mem);
            lift.watch(byte(round), 1);
            let read = cell(round).load(Ordering::Relaxed);
            let owner = mem.register_code_sources(&[(byte(round), 1)]);
            drop(lift);
            wait(&ended, round);
            let noticed = mem.has_dirty_code();
            assert!(
                noticed || read == round as u8 | 1,
                "round {round}: lifted a stale byte with no notice"
            );
            mem.take_dirty_code();
            drop(owner);
            if round.is_multiple_of(64) {
                // Clear the sticky coverage of the rounds since.
                for page in 1..8 {
                    mem.clear_code_page(page);
                }
                for page in 1..8 {
                    mem.mark_code_sources((page << 12) + 0xf00, 1);
                }
            }
        }
    });
}
