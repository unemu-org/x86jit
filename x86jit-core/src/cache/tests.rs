use super::*;

fn compiled() -> CachedBlock {
    CachedBlock::Compiled {
        entry: CompiledPtr::EMPTY,
    }
}

/// A Long64 key at `addr` — the shape most cache tests key by.
fn k(addr: u64) -> BlockKey {
    BlockKey::new(addr, CpuMode::Long64)
}

#[test]
fn dispatch_hash_spreads_aligned_addresses_and_keys_all_modes() {
    use std::hash::{BuildHasher, BuildHasherDefault};
    let hasher = BuildHasherDefault::<cache_hash::BlockHasher>::default();
    for stride in [1, 16, 32, 4096, 65536] {
        let mut buckets = [0; 4096];
        let mut hashes = HashSet::new();
        for i in 0..4096 {
            let hash = hasher.hash_one(k(0x10000 + i * stride));
            assert!(hashes.insert(hash));
            buckets[hash as usize & 4095] += 1;
        }
        assert!(buckets.iter().filter(|&&n| n != 0).count() > 2300);
        assert!(buckets.into_iter().max().unwrap() < 12);
    }
    let mut hashes = HashSet::new();
    for mode in [CpuMode::Long64, CpuMode::Compat32, CpuMode::Real16] {
        for mxcsr in [0, 0x2000, 0x4000, 0x6000, 0x8000, 0x40, 0xe040] {
            assert!(hashes.insert(hasher.hash_one(BlockKey::with_mxcsr(0, mode, mxcsr))));
        }
    }
}

#[test]
fn overlap_counts_are_exact_past_narrow_overflow_and_release_early() {
    let mut coverage = CoverageIndex::default();
    coverage.cover(0, 63, 66);
    let single = coverage.bytes;
    for _ in 1..600 {
        coverage.cover(0, 63, 66);
    }
    let extra = coverage.page_mut(0).extra.as_ref().unwrap();
    assert_eq!(extra.overflow.len(), 3);
    assert_eq!(
        coverage.bytes,
        single
            + std::mem::size_of::<ExtraCoverage>() as u64
            + 4 * std::mem::size_of::<(u16, usize)>() as u64
    );
    for owners in (1..600).rev() {
        coverage.uncover(0, 63, 66);
        assert_eq!(coverage.page(0).unwrap()[0], 1 << 63);
        assert_eq!(coverage.page(0).unwrap()[1], 3);
        if owners == 16 {
            let extra = coverage.page_mut(0).extra.as_ref().unwrap();
            assert_eq!(extra.overflow.capacity(), 0);
            assert_eq!(
                coverage.bytes,
                single + std::mem::size_of::<ExtraCoverage>() as u64
            );
        }
        if owners == 1 {
            assert_eq!(coverage.bytes, single);
            assert!(coverage.page_mut(0).extra.is_none());
        }
    }
    coverage.uncover(0, 63, 66);
    assert!(coverage.page(0).unwrap().iter().all(|&bits| bits == 0));
    coverage.remove_page(0);
    assert_eq!(coverage.bytes, 0);
}

#[test]
fn index_memory_counts_unregistered_and_cancelled_pending_slots() {
    let c = TranslationCache::new();
    assert!(c.try_begin_tier_up(k(0x1000)));
    let claim = c.memory_stats().coverage_index_bytes;
    assert!(claim > 0);
    assert!(c
        .prepare_tier_up(
            k(0x1000),
            vec![(0x1000, 4)],
            c.publication_generation(),
            |_| {}
        )
        .is_some());
    assert!(c.memory_stats().coverage_index_bytes > claim);
    c.invalidate_overlapping(0x1000, 0x1001, || {});
    assert_eq!(c.memory_stats().coverage_index_bytes, claim);
    c.end_tier_up(k(0x1000));
    assert_eq!(c.memory_stats().coverage_index_bytes, 0);
}

#[test]
fn compact_membership_checks_gaps_and_repeated_spans() {
    let mut index = <SourceIndex>::default();
    index.insert(k(0), vec![(10, 4), (100, 4), (10, 4)]);
    assert!(index.victims(50, 51).is_empty());
    assert_eq!(index.victims(103, 104), vec![k(0)]);
    index.remove(&k(0));
    assert_eq!(index.bytes(), 0);
    assert_eq!(std::mem::size_of::<(BlockKey, PageSpans)>(), 24);
}

#[test]
fn index_memory_reclaims_full_membership_tables_after_removal() {
    let mut index = <SourceIndex>::default();
    for i in 0..1792 {
        index.insert(k(i), vec![(0, 1)]);
    }
    for i in 0..1792 {
        index.remove(&k(i));
    }
    assert_eq!(index.bytes(), 0);
}

#[test]
fn index_memory_counts_retained_pending_capacity_after_deletion() {
    let c = TranslationCache::new();
    for i in 0..1792 {
        assert!(c.try_begin_tier_up(k(i)));
    }
    let allocated = c.memory_stats().coverage_index_bytes;
    for i in 0..1791 {
        c.end_tier_up(k(i));
        assert_eq!(c.memory_stats().coverage_index_bytes, allocated);
    }
    c.end_tier_up(k(1791));
    assert_eq!(c.memory_stats().coverage_index_bytes, 0);
}

#[test]
fn realistic_cache_index_memory_report() {
    let c = TranslationCache::new();
    for i in 0..31_000u64 {
        let page = (i / 32 + 1) * 4096;
        let slot = i % 32;
        let spans = if slot < 16 {
            vec![(page + slot * 128, 64)]
        } else {
            (0..4)
                .map(|j| {
                    (
                        page + ((slot - 16 + j) % 16) * 128 + u64::from(j == 0) * 4,
                        if j == 0 { 60 } else { 64 },
                    )
                })
                .collect()
        };
        c.insert(
            k(page + (slot % 16) * 128 + u64::from(slot >= 16) * 4),
            compiled(),
            spans,
            |_| {},
        );
    }
    let bytes = c.memory_stats().coverage_index_bytes;
    println!("cache_index,keys=31000,keys_per_page=32,bytes={bytes}");
    // Same workload measured on main 73ed5d6, including membership tables
    // and source-vector capacity with the same table allocation estimate.
    const MAIN_INDEX_BYTES: u64 = 5_112_784;
    assert!(bytes <= 2 * MAIN_INDEX_BYTES, "index bytes: {bytes}");
    let spans = c.spans.read().unwrap();
    let index = &spans.cached;
    let allocations = index
        .units
        .values()
        .map(|spans| spans.capacity() * std::mem::size_of::<(u64, u32)>())
        .sum::<usize>() as u64
        + index
            .pages
            .values()
            .map(|membership| membership.bytes)
            .sum::<u64>();
    assert_eq!(index.allocation_bytes, allocations);
}

#[test]
fn disjoint_writes_share_the_span_read_lock_with_registered_sources() {
    use std::sync::mpsc;
    use std::time::Duration;
    for pending in [false, true] {
        let c = Arc::new(TranslationCache::new());
        if pending {
            pending_region(&c);
        } else {
            c.insert(k(0x1000), compiled(), vec![(0x1000, 4)], |_| {});
        }
        let generation = c.publication_generation();
        let reader = c.spans.read().unwrap();
        let (tx, rx) = mpsc::channel();
        let writer = {
            let c = c.clone();
            std::thread::spawn(move || {
                let result = c.invalidate_written(0x3800, 0x3801, |empty| {
                    assert_eq!(empty, !pending);
                });
                tx.send(result).unwrap();
            })
        };
        let result = rx.recv_timeout(Duration::from_secs(5));
        drop(reader);
        writer.join().unwrap();
        assert!(!result.expect("disjoint write must finish with a shared reader"));
        assert_eq!(c.publication_generation(), generation + 1);
    }
}

#[test]
fn removing_sources_never_rebuilds_unrelated_page_survivors() {
    for pending in [false, true] {
        let c = TranslationCache::new();
        for i in 0..1000 {
            let key = k(0x4000 + i);
            if pending {
                assert!(c.try_begin_tier_up(key));
                assert!(c
                    .prepare_tier_up(
                        key,
                        vec![(0x3000 + i, 1)],
                        c.publication_generation(),
                        |_| {}
                    )
                    .is_some());
            } else {
                c.insert(key, compiled(), vec![(0x3000 + i, 1)], |_| {});
            }
        }
        let victim = k(0x1000);
        // Repeated and overlapping spans within one unit count separately.
        let source = vec![(0x1000, 4), (0x3000, 66), (0x3040, 4), (0x3000, 66)];
        if pending {
            assert!(c.try_begin_tier_up(victim));
            assert!(c
                .prepare_tier_up(victim, source, c.publication_generation(), |_| {})
                .is_some());
        } else {
            c.insert(victim, compiled(), source, |_| {});
        }
        let victims = c.invalidate_overlapping(0x1000, 0x1001, || {});
        assert_eq!(victims, if pending { vec![] } else { vec![victim] });
        let spans = c.spans.read().unwrap();
        let index = if pending {
            &spans.pending_sources
        } else {
            &spans.cached
        };
        assert_eq!(index.coverage.uncovered_ranges, 4);
        assert_eq!(index.units.len(), 1000);
        assert_eq!(index.victims(0x3041, 0x3042), vec![k(0x4041)]);
        assert!(!index.coverage_overlap(0x33e8, 0x33e9).0);
    }
}

#[test]
fn many_page_victims_are_emitted_once_per_unit() {
    let mut index = <SourceIndex>::default();
    let spans: Vec<_> = (1..=2048).rev().map(|page| (page * 4096 + 63, 2)).collect();
    index.insert(k(0x1000), spans.clone());
    index.insert(k(0x2000), spans);
    let mut victims = index.victims(0, u64::MAX);
    victims.sort_by_key(|key| key.guest_addr);
    assert_eq!(victims, vec![k(0x1000), k(0x2000)]);
    assert_eq!(index.victims(0x1040, 0x1041).len(), 2);
    assert!(index.victims(0x1041, 0x2000).is_empty());
    index.remove(&k(0x1000));
    assert_eq!(index.victims(0, u64::MAX), vec![k(0x2000)]);
    index.remove(&k(0x2000));
    assert_eq!(index.coverage.bytes, 0);
}

#[test]
fn byte_coverage_preserves_shared_tails_and_reclaims_sparse_storage() {
    let c = TranslationCache::new();
    let entries = [
        (k(0x1000), vec![(0x103f, 66), (0x1ffe, 4)]),
        (k(0x1100), vec![(0x1040, 2), (0x2000, 4)]),
        (k(u64::MAX - 8), vec![(u64::MAX - 8, 4)]),
    ];
    for (key, spans) in &entries {
        c.insert(*key, compiled(), spans.clone(), |_| {});
    }
    assert!(c.memory_stats().coverage_index_bytes >= 3 * 512);
    for addr in 0x1000..0x3000 {
        for bytes in [1, 2, 8, 65] {
            let end = addr + bytes;
            let expected = entries
                .iter()
                .flat_map(|(_, spans)| spans)
                .any(|&(start, len)| start < end && addr < start + u64::from(len));
            assert_eq!(
                c.spans.read().unwrap().cached.coverage_overlap(addr, end).0,
                expected,
                "coverage at {addr:#x}..{end:#x}"
            );
        }
    }
    assert_eq!(
        c.invalidate_overlapping(0x103f, 0x1040, || {}),
        vec![entries[0].0]
    );
    // The removed block shared these bytes with a different unit.
    assert_eq!(
        c.invalidate_overlapping(0x1041, 0x1042, || {}),
        vec![entries[1].0]
    );
    assert!(c.invalidate_overlapping(0x2000, 0x2001, || {}).is_empty());
    assert_eq!(
        c.invalidate_overlapping(u64::MAX - 5, u64::MAX - 4, || {}),
        vec![entries[2].0]
    );
    assert_eq!(c.memory_stats().coverage_index_bytes, 0);
    c.insert(k(0), compiled(), vec![(0, 1)], |_| {});
    assert_eq!(
        c.memory_stats().coverage_index_bytes,
        std::mem::size_of::<PageCoverage>() as u64
            + table_bytes::<(BlockKey, Vec<(u64, u32)>)>(3)
            + table_bytes::<(u64, PageMembership<BlockKey, std::hash::RandomState>)>(3)
            + table_bytes::<(BlockKey, PageSpans)>(3)
            + std::mem::size_of::<(u64, u32)>() as u64
    );
    assert_eq!(c.invalidate_overlapping(0, 1, || {}), vec![k(0)]);
    assert_eq!(c.memory_stats().coverage_index_bytes, 0);
}

#[test]
fn concurrent_rejected_writes_both_advance_publication_generation() {
    let c = TranslationCache::new();
    c.insert(k(0x1000), compiled(), vec![(0x1000, 4)], |_| {});
    let generation = c.publication_generation();
    let rendezvous = std::sync::Barrier::new(2);
    std::thread::scope(|scope| {
        for lo in [0x1800, 0x1801] {
            let rendezvous = &rendezvous;
            let c = &c;
            scope.spawn(move || {
                assert!(!c.invalidate_written(lo, lo + 1, |empty| {
                    assert!(!empty);
                    rendezvous.wait();
                }));
            });
        }
    });
    assert_eq!(c.publication_generation(), generation + 2);
    assert!(!c.upgrade(k(0x1000), compiled(), (0x1000, 4), generation));
}

#[test]
fn disjoint_write_cancels_unregistered_request_without_exclusive_lock() {
    let c = TranslationCache::new();
    assert!(c.try_begin_tier_up(k(0x1000)));
    let reader = c.spans.read().unwrap();
    assert!(c.invalidate_overlapping(0x1800, 0x1801, || {}).is_empty());
    drop(reader);
    // Re-reading the generation must not revive a claim canceled during its
    // source-read window. Ownership still lasts until end_tier_up.
    assert!(c
        .prepare_tier_up(
            k(0x1000),
            vec![(0x1000, 4)],
            c.publication_generation(),
            |_| {}
        )
        .is_none());
    assert!(!c.try_begin_tier_up(k(0x1000)));
    c.end_tier_up(k(0x1000));
}

#[test]
fn pending_coverage_is_reclaimed_on_end_and_cancellation() {
    let c = TranslationCache::new();
    pending_region(&c);
    let with_pending = c.memory_stats().coverage_index_bytes;
    c.end_tier_up(k(0x1000));
    assert!(c.memory_stats().coverage_index_bytes < with_pending);
    let cached_only = c.memory_stats().coverage_index_bytes;
    let id = pending_region(&c);
    c.invalidate_overlapping(0x3001, 0x3002, || {});
    assert!(c.memory_stats().coverage_index_bytes > cached_only);
    assert!(!c.publish_tier_up(k(0x1000), compiled(), None, id, |_| {}));
    c.invalidate_overlapping(0x1000, 0x1004, || {});
    assert_eq!(c.memory_stats().coverage_index_bytes, 0);
}

#[test]
fn abandoning_request_releases_index_and_tags_but_preserves_lift_owner() {
    let mem = crate::Memory::new(crate::MemoryModel::Flat { size: 0x6000 });
    let cache = TranslationCache::new();
    let lift = crate::memory::LiftSource::new(&mem);
    lift.watch(0x3000, 4);
    assert!(cache.try_begin_tier_up(k(0x1000)));
    cache
        .prepare_tier_up(
            k(0x1000),
            vec![(0x3000, 4)],
            cache.publication_generation(),
            |_| mem.mark_code(0x3000, 4),
        )
        .unwrap();
    cache.abandon_tier_up(k(0x1000), &mem);
    assert_eq!(cache.tier_pending_len(), 0);
    assert_eq!(cache.memory_stats().coverage_index_bytes, 0);
    assert!(mem.is_code_page(3));
    drop(lift);
    assert!(!mem.is_code_page(3));
}

#[test]
fn retiring_request_tags_preserves_other_owners() {
    let mem = crate::Memory::new(crate::MemoryModel::Flat { size: 0x6000 });
    let cache = TranslationCache::new();
    let source = vec![(0x3000, 4), (0x4000, 4)];
    for key in [k(0x1000), k(0x2000)] {
        assert!(cache.try_begin_tier_up(key));
        cache
            .prepare_tier_up(key, source.clone(), cache.publication_generation(), |sp| {
                for &(start, len) in sp {
                    mem.mark_code(start, len);
                }
            })
            .unwrap();
    }
    cache.end_tier_up(k(0x1000));
    cache.release_source_tags(&mem, &source);
    assert!(mem.is_code_page(3)); // the other registered request
    cache.insert(k(0x4000), compiled(), vec![(0x4000, 4)], |_| {
        mem.mark_code(0x4000, 4)
    });
    cache.end_tier_up(k(0x2000));
    cache.release_source_tags(&mem, &source);
    assert!(!mem.is_code_page(3));
    assert!(mem.is_code_page(4)); // a cached owner on the same page
}

#[test]
fn byte_overlap_keeps_other_modes_and_crossing_page_tags() {
    let c = TranslationCache::new();
    let crossing = k(0x1ffe);
    let modes = [CpuMode::Long64, CpuMode::Compat32, CpuMode::Real16];
    c.insert(crossing, compiled(), vec![(0x1ffe, 4)], |_| {});
    for mode in modes {
        for mxcsr in [0, 0x2000] {
            let key = BlockKey::with_mxcsr(0x2100, mode, mxcsr);
            c.insert(key, compiled(), vec![(0x2100, 8)], |_| {});
        }
    }
    let epoch = c.epoch();
    assert!(c
        .invalidate_overlapping(0x2f00, 0x2f01, || panic!("live page"))
        .is_empty());
    assert_eq!(c.epoch(), epoch);
    assert_eq!(
        c.invalidate_overlapping(0x2000, 0x2001, || panic!("live page")),
        vec![crossing]
    );
    let spans = c.spans.read().unwrap();
    assert!(!spans.cached.pages.contains_key(&1));
    assert_eq!(spans.cached.pages[&2].entries.len(), 6);
    drop(spans);
    let victims = c.invalidate_overlapping(0x2107, 0x2108, || {});
    assert_eq!(victims.len(), 6);
    assert!(c.spans.read().unwrap().cached.pages.is_empty());
}

#[test]
fn replacement_and_region_upgrade_update_every_page() {
    let c = TranslationCache::new();
    let key = k(0x1000);
    c.insert(key, compiled(), vec![(0x1000, 4), (0x3ffe, 4)], |_| {});
    c.insert(key, compiled(), vec![(0x5000, 2)], |_| {});
    assert!(c.invalidate_overlapping(0x1000, 0x5000, || {}).is_empty());
    assert!(c.upgrade(key, compiled(), (0x6000, 2), c.publication_generation()));
    assert!(c.invalidate_overlapping(0x5000, 0x6000, || {}).is_empty());
    assert!(c.upgrade_region(
        key,
        compiled(),
        vec![(0x7fff, 2), (0xa000, 4)],
        c.publication_generation(),
        |_| {}
    ));
    assert!(c.invalidate_overlapping(0x6000, 0x7000, || {}).is_empty());
    assert_eq!(c.invalidate_overlapping(0x8000, 0x8001, || {}), vec![key]);
    assert!(c.spans.read().unwrap().cached.pages.is_empty());
    c.insert(key, compiled(), vec![(0x1000, 4), (0xffff_0000, 4)], |_| {});
    assert_eq!(c.invalidate_overlapping(0, u64::MAX, || {}), vec![key]);
    assert!(c.spans.read().unwrap().cached.pages.is_empty());
}

/// No race: a tier-up whose generation still matches commits, and the block
/// stays invalidatable (its span is present).
#[test]
fn tier_up_commits_and_keeps_span() {
    let c = TranslationCache::new();
    c.insert(k(0x1000), compiled(), vec![(0x1000, 4)], |_| {});
    let e = c.publication_generation();
    assert!(c.upgrade(k(0x1000), compiled(), (0x1000, 4), e));
    // A later write to the block's page must still find it via its span.
    assert_eq!(
        c.invalidate_overlapping(0x1000, 0x1004, || {}),
        vec![k(0x1000)]
    );
}

/// An `invalidate_overlapping` drops the unit between the tier-up's generation
/// snapshot and its `upgrade`. `upgrade` must reject
/// the stale compile rather than resurrect a spanless — permanently
/// uninvalidatable — block.
#[test]
fn tier_up_rejected_when_invalidated_mid_upgrade() {
    let c = TranslationCache::new();
    c.insert(k(0x1000), compiled(), vec![(0x1000, 4)], |_| {});
    let e = c.publication_generation(); // snapshot BEFORE the racing invalidation

    // Concurrent SMC drop: removes the unit and bumps the epoch.
    assert_eq!(
        c.invalidate_overlapping(0x1000, 0x1004, || {}),
        vec![k(0x1000)]
    );
    assert!(c.get(k(0x1000)).is_none(), "invalidation dropped the block");

    // The stale tier-up now tries to commit with the pre-drop generation.
    assert!(
        !c.upgrade(k(0x1000), compiled(), (0x1000, 4), e),
        "upgrade must reject a compile the SMC drop raced past"
    );
    assert!(
        c.get(k(0x1000)).is_none(),
        "must not resurrect the block (a spanless entry would be permanent)"
    );
}

/// The background tier-up in-flight set. A pc is claimable
/// once; a second claim while pending is rejected (no double-submit); `end_tier_up`
/// releases it and is idempotent.
#[test]
fn tier_pending_set_transitions() {
    let c = TranslationCache::new();

    assert!(c.try_begin_tier_up(k(0x1000)), "first claim owns the slot");
    assert!(
        !c.try_begin_tier_up(k(0x1000)),
        "double-begin rejected while pending"
    );

    c.end_tier_up(k(0x1000));
    assert!(c.try_begin_tier_up(k(0x1000)), "claimable again after end");

    // Idempotent: extra ends are harmless, and a distinct pc is independent.
    c.end_tier_up(k(0x1000));
    c.end_tier_up(k(0x1000));
    assert!(
        c.try_begin_tier_up(k(0x1000)),
        "still claimable after double-end"
    );
    assert!(
        c.try_begin_tier_up(k(0x2000)),
        "a different pc has its own slot"
    );
    c.end_tier_up(k(0x1000));
    c.end_tier_up(k(0x2000));
}

/// A canceled request retains its slot until completion, so re-lifting cannot
/// enqueue duplicate work while the old compile is still running.
#[test]
fn invalidate_retains_pending_marker_until_completion() {
    let c = TranslationCache::new();
    c.insert(k(0x1000), compiled(), vec![(0x1000, 4)], |_| {});
    assert!(c.try_begin_tier_up(k(0x1000)), "claim the in-flight slot");

    assert_eq!(
        c.invalidate_overlapping(0x1000, 0x1004, || {}),
        vec![k(0x1000)]
    );

    assert!(
        !c.try_begin_tier_up(k(0x1000)),
        "canceled request still owns the slot"
    );
    c.end_tier_up(k(0x1000));
    assert!(c.try_begin_tier_up(k(0x1000)));
}

/// The background tier-up "fires" counters start at zero and count monotonically.
#[test]
fn tier_bg_counters_count() {
    let c = TranslationCache::new();
    assert_eq!((c.tier_bg_published(), c.tier_bg_rejected()), (0, 0));
    c.record_tier_bg_published();
    c.record_tier_bg_published();
    c.record_tier_bg_rejected();
    assert_eq!((c.tier_bg_published(), c.tier_bg_rejected()), (2, 1));
}

/// §17.4: the block key carries the decode mode, so the same guest address holds
/// **distinct** translations under Long64 vs Compat32 — they never alias.
#[test]
fn same_addr_distinct_entry_per_mode() {
    let c = TranslationCache::new();
    let long = BlockKey::new(0x1000, CpuMode::Long64);
    let compat = BlockKey::new(0x1000, CpuMode::Compat32);
    assert_ne!(long, compat);

    c.insert(long, compiled(), vec![(0x1000, 4)], |_| {});
    assert!(c.get(long).is_some(), "the Long64 translation is present");
    assert!(
        c.get(compat).is_none(),
        "the same address in Compat32 is a distinct, absent key"
    );

    c.insert(compat, compiled(), vec![(0x1000, 4)], |_| {});
    assert!(
        c.get(long).is_some() && c.get(compat).is_some(),
        "both modes coexist at one address"
    );

    // SMC to the page is address-scoped: it drops both mode's translations.
    let victims = c.invalidate_overlapping(0x1000, 0x1004, || {});
    assert_eq!(victims.len(), 2, "SMC drops every mode at the address");
    assert!(c.get(long).is_none() && c.get(compat).is_none());
}

/// `insert` tags the page and `invalidate_overlapping` clears it, both
/// through their callbacks under the spans lock — so an insert's mark and an SMC
/// drop's clear can't interleave and wipe a live block's tag.
#[test]
fn insert_marks_and_invalidate_clears_page_tag() {
    use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
    let c = TranslationCache::new();
    let tag = AtomicBool::new(false);
    c.insert(k(0x1000), compiled(), vec![(0x1000, 4)], |_| {
        tag.store(true, Relaxed)
    });
    assert!(tag.load(Relaxed), "insert tagged the page");
    let v = c.invalidate_overlapping(0x1000, 0x2000, || tag.store(false, Relaxed));
    assert_eq!(v, vec![k(0x1000)]);
    assert!(!tag.load(Relaxed), "invalidate cleared the page tag");
}

/// An entry resolved before an invalidation must NOT be published after it (R1).
///
/// This is the deterministic half of the link/IBTC race. The real interleaving —
/// vcpu A between `resolve` and its slot store while vcpu B drops the translation —
/// cannot be forced from a test without a hook in the dispatcher that the core does
/// not have and should not grow for this. What CAN be pinned exactly is the rule the
/// dispatcher hands the decision to, and that is what this does: publish with a
/// stale epoch and it must be refused, with the closure never run.
#[test]
fn a_publish_from_a_stale_epoch_is_refused() {
    use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
    let c = TranslationCache::new();
    c.insert(k(0x1000), compiled(), vec![(0x1000, 4)], |_| {});

    // What a vcpu snapshots before calling `resolve`.
    let since = c.epoch();

    // ...and what another vcpu does while it resolves. Only a real drop bumps the
    // epoch, so this also checks that the guard keys off invalidation rather than
    // off any cache activity.
    let v = c.invalidate_overlapping(0x1000, 0x2000, || {});
    assert_eq!(v, vec![k(0x1000)], "the drop must produce a victim");
    assert_ne!(c.epoch(), since, "a real drop moves the epoch");

    let published = AtomicBool::new(false);
    assert!(
        !c.publish_if_current(since, || published.store(true, Relaxed)),
        "a stale publish must be refused"
    );
    assert!(
        !published.load(Relaxed),
        "refused means the slot store never ran — reporting false after publishing \
         would leave the stale pointer in the slot, which is the whole defect"
    );

    // The current epoch still publishes, so the guard is a gate and not a wall.
    assert!(c.publish_if_current(c.epoch(), || published.store(true, Relaxed)));
    assert!(published.load(Relaxed));
}

/// A write to a page with no translations must not move the epoch, or every data
/// store would make every in-flight link publish spuriously fail.
#[test]
fn a_write_with_no_victims_leaves_the_epoch_alone() {
    let c = TranslationCache::new();
    c.insert(k(0x1000), compiled(), vec![(0x1000, 4)], |_| {});
    let since = c.epoch();
    let v = c.invalidate_overlapping(0x9000, 0xa000, || {});
    assert!(v.is_empty());
    assert_eq!(c.epoch(), since);
    assert!(c.publish_if_current(since, || {}));
}

fn pending_region(c: &TranslationCache) -> u64 {
    let ir = Arc::new(IrBlock {
        legacy_context: None,
        mode: CpuMode::Long64,
        guest_start: 0x1000,
        guest_len: 4,
        icount: 1,
        temp_count: 0,
        ops: Vec::new(),
        link_exit: false,
    });
    c.insert(
        k(0x1000),
        CachedBlock::Interpreted(ir),
        vec![(0x1000, 4)],
        |_| {},
    );
    let generation = c.publication_generation();
    assert!(c.try_begin_tier_up(k(0x1000)));
    c.prepare_tier_up(
        k(0x1000),
        vec![(0x1000, 4), (0x3000, 4)],
        generation,
        |_| {},
    )
    .unwrap()
}

#[test]
fn deterministic_failure_stays_suppressed_until_any_source_is_invalidated() {
    for reason in [
        crate::CompileFailureReason::DescriptorLimit,
        crate::CompileFailureReason::OtherBackendError,
    ] {
        for (lo, hi) in [(0x1001, 0x1002), (0x3001, 0x3002)] {
            let c = TranslationCache::new();
            let id = pending_region(&c);
            let interpreted = c.get(k(0x1000)).unwrap();
            assert!(!c.publish_tier_up(
                k(0x1000),
                interpreted,
                Some(reason),
                id,
                |spans| assert_eq!(spans.len(), 2)
            ));
            assert_eq!(c.tier_pending_len(), 0);
            for _ in 0..32 {
                assert!(!c.try_begin_tier_up(k(0x1000)));
            }
            let stats = c.memory_stats();
            assert_eq!(stats.tier_bg_interpreter_only, 1);
            assert_eq!(stats.tier_bg_interpreter_only_skipped, 32);
            assert_eq!(stats.tier_bg_rejected_compile_failed, 1);
            assert_eq!(
                stats.tier_bg_failed_descriptor_limit + stats.tier_bg_failed_other_backend,
                1
            );
            assert!(c.invalidate_overlapping(0x3800, 0x3801, || {}).is_empty());
            assert!(!c.try_begin_tier_up(k(0x1000)));
            assert_eq!(c.invalidate_overlapping(lo, hi, || {}), vec![k(0x1000)]);
            assert!(c.try_begin_tier_up(k(0x1000)));
        }
    }
}

#[test]
fn stale_failure_cannot_suppress_new_bytes() {
    let c = TranslationCache::new();
    let id = pending_region(&c);
    c.invalidate_overlapping(0x3000, 0x3001, || {});
    let interpreted = c.get(k(0x1000)).unwrap();
    assert!(!c.publish_tier_up(
        k(0x1000),
        interpreted,
        Some(crate::CompileFailureReason::DescriptorLimit),
        id,
        |_| panic!("stale failure")
    ));
    assert!(c.try_begin_tier_up(k(0x1000)));
    assert_eq!(c.memory_stats().tier_bg_interpreter_only, 0);
    assert_eq!(c.memory_stats().tier_bg_rejected_generation, 1);
}

#[test]
fn superseded_failure_cannot_suppress_a_newer_pending_request() {
    let c = TranslationCache::new();
    let old = pending_region(&c);
    let interpreted = c.get(k(0x1000)).unwrap();
    c.end_tier_up(k(0x1000));
    let new = pending_region(&c);
    assert!(!c.publish_tier_up(
        k(0x1000),
        interpreted,
        Some(crate::CompileFailureReason::DescriptorLimit),
        old,
        |_| panic!("superseded failure")
    ));
    assert_eq!(c.tier_pending_len(), 1);
    assert_eq!(c.memory_stats().tier_bg_interpreter_only, 0);
    assert_eq!(c.memory_stats().tier_bg_superseded, 1);
    assert!(c.publish_tier_up(k(0x1000), compiled(), None, new, |_| {}));
}

#[test]
fn unclassified_failure_is_counted_without_permanent_suppression() {
    let c = TranslationCache::new();
    let id = pending_region(&c);
    let interpreted = c.get(k(0x1000)).unwrap();
    assert!(!c.publish_tier_up(k(0x1000), interpreted, None, id, |_| {}));
    assert_eq!(c.memory_stats().tier_bg_failed_other_backend, 1);
    assert_eq!(c.memory_stats().tier_bg_interpreter_only, 0);
    assert!(c.try_begin_tier_up(k(0x1000)));
    c.end_tier_up(k(0x1000));
    let id = pending_region(&c);
    let interpreted = c.get(k(0x1000)).unwrap();
    assert!(!c.publish_tier_up(
        k(0x1000),
        interpreted,
        Some(crate::CompileFailureReason::Unclassified),
        id,
        |_| {}
    ));
    assert_eq!(c.memory_stats().tier_bg_failed_other_backend, 2);
    assert_eq!(c.memory_stats().tier_bg_interpreter_only, 0);
    assert!(c.try_begin_tier_up(k(0x1000)));
}

#[test]
fn pending_sources_cancel_only_on_overlap() {
    for (lo, hi, publish) in [
        (0x1800, 0x1801, true),
        (0x3800, 0x3801, true),
        (0x1003, 0x1004, false),
        (0x3001, 0x3002, false),
    ] {
        let c = TranslationCache::new();
        let id = pending_region(&c);
        c.invalidate_overlapping(lo, hi, || {});
        assert_eq!(c.tier_pending_len(), 1);
        assert!(!c.try_begin_tier_up(k(0x1000)));
        assert_eq!(
            c.publish_tier_up(k(0x1000), compiled(), None, id, |_| {}),
            publish
        );
        assert_eq!(c.tier_pending_len(), 0);
        assert_eq!(
            c.memory_stats().tier_bg_rejected_generation,
            u64::from(!publish)
        );
    }
}

#[test]
fn pending_uncached_successor_preserves_page_tracking() {
    let c = TranslationCache::new();
    let id = pending_region(&c);
    c.invalidate_overlapping(0x3800, 0x3801, || {
        panic!("pending successor needs its page tag")
    });
    c.invalidate_child_written(0x3000, 0x4000, || {});
    assert!(!c.publish_tier_up(k(0x1000), compiled(), None, id, |_| panic!("canceled")));
    assert_eq!(c.memory_stats().tier_bg_rejected_generation, 1);
}

#[test]
fn old_completion_does_not_release_new_request() {
    let c = TranslationCache::new();
    let old = pending_region(&c);
    c.end_tier_up(k(0x1000));
    let new = pending_region(&c);
    assert_ne!(old, new);
    assert!(!c.publish_tier_up(k(0x1000), compiled(), None, old, |_| panic!("superseded")));
    assert_eq!(c.tier_pending_len(), 1);
    assert!(c.publish_tier_up(k(0x1000), compiled(), None, new, |_| {}));
    assert_eq!(c.memory_stats().tier_bg_superseded, 1);
    assert_eq!(c.tier_pending_len(), 0);
}

#[test]
fn invalidation_before_slot_claim_prevents_registration_by_generation() {
    let c = TranslationCache::new();
    let generation = c.publication_generation();
    let source_spans = vec![(0x1000, 4), (0x3000, 4)];
    let epoch = c.epoch();

    // No pending slot exists for invalidation to cancel during the source read.
    c.invalidate_overlapping(0x3000, 0x3001, || {});
    assert_eq!(c.epoch(), epoch);
    assert_ne!(c.publication_generation(), generation);
    assert!(c.try_begin_tier_up(k(0x1000)));
    assert!(!c.spans.read().unwrap().pending[&k(0x1000)].cancelled);
    assert!(c
        .prepare_tier_up(k(0x1000), source_spans, generation, |_| {})
        .is_none());
    c.end_tier_up(k(0x1000));
    assert_eq!(c.tier_pending_len(), 0);
}

#[test]
fn invalidation_during_source_read_prevents_registration() {
    let c = TranslationCache::new();
    let generation = c.publication_generation();
    assert!(c.try_begin_tier_up(k(0x1000)));
    c.invalidate_overlapping(0x3000, 0x3001, || {});
    assert!(c
        .prepare_tier_up(
            k(0x1000),
            vec![(0x1000, 4), (0x3000, 4)],
            generation,
            |_| panic!("stale source")
        )
        .is_none());
    c.end_tier_up(k(0x1000));
    assert_eq!(c.tier_pending_len(), 0);
}
/// The byte images the Machine units and the Machine requests own.
fn machine_images(
    cache: &TranslationCache,
) -> (
    MachineMap<Arc<MachineLiftImage>>,
    Vec<Arc<MachineLiftImage>>,
) {
    let spans = cache.spans.read().unwrap();
    let requests = spans.machine.as_ref().map_or(Vec::new(), |machine| {
        machine
            .pending
            .values()
            .filter_map(|request| request.image.clone())
            .collect()
    });
    let units = cache
        .machine
        .get()
        .map_or(MachineMap::default(), |machine| {
            machine
                .map
                .read()
                .unwrap()
                .iter()
                .filter_map(|(key, unit)| Some((*key, unit.image.clone()?)))
                .collect()
        });
    (units, requests)
}

fn machine_key_for_test(pc: u64) -> MachineBlockKey {
    MachineBlockKey {
        physical_pc: pc,
        decode_ip: pc as u32,
        model_semantics_id: 1,
        flags: 0,
        mxcsr_mode: 0,
        guest_len: 3,
        icount: 2,
        code_segment: (0, 0, 0),
    }
}

fn machine_ir(key: MachineBlockKey) -> Arc<IrBlock> {
    Arc::new(IrBlock {
        ops: Vec::new(),
        guest_start: u64::from(key.decode_ip),
        guest_len: key.guest_len,
        icount: key.icount,
        temp_count: 0,
        mode: CpuMode::Compat32,
        legacy_context: None,
        link_exit: false,
    })
}

fn machine_publication(
    cache: &TranslationCache,
    key: MachineBlockKey,
    bytes: &[u8],
) -> CompiledPtr {
    let ir = machine_ir(key);
    let _owner = &ir;
    let _image_ir = cache.machine_lift_image(key, cache.proof_generation(), bytes.to_vec());
    let id = cache
        .begin_machine_tier_up(
            key,
            cache.proof_generation(),
            vec![(key.physical_pc, key.guest_len)],
            _image_ir.as_ref(),
            None,
            |_| {},
        )
        .unwrap();
    let entry = unsafe {
        // SAFETY: the fixture retains these extents as opaque identities, never executed.
        cache.code_lifetime().register(
            CompiledPtr::new((key.physical_pc + 0x100000) as *const u8),
            64,
        )
    }
    .entry();
    assert!(cache.publish_machine(key, CachedBlock::Compiled { entry }, None, id, |_| {}));
    cache.machine_request(id);
    entry
}

fn suspended_request(
    cache: &TranslationCache,
    key: MachineBlockKey,
) -> (CompiledPtr, Arc<MachineLiftImage>, u64) {
    let entry = machine_publication(cache, key, &[0x40, 0xeb, 0xfd]);
    cache.invalidate_written_recorded(key.physical_pc, key.physical_pc + 1, |_| {});
    let image = cache
        .machine_lift_image(key, cache.proof_generation(), vec![0x40, 0xeb, 0xfd])
        .unwrap();
    let id = cache
        .begin_machine_tier_up(
            key,
            cache.proof_generation(),
            vec![(key.physical_pc, key.guest_len)],
            Some(&image),
            None,
            |_| {},
        )
        .unwrap();
    (entry, image, id)
}

#[test]
fn differing_live_field_sets_keep_the_units_original_baked_coverage() {
    // Revalidation may retain either lowering. Only the old lowering's
    // baked bytes authorize it: promoted fields still covered by old code
    // cannot be absorbed; old live reads remain live after field demotion.
    for old_live in [false, true] {
        for fresh_live in [false, true] {
            for changed in [false, true] {
                let lifetime = Arc::new(crate::code_lifetime::CodeLifetime::managed());
                let cache = TranslationCache::with_code_lifetime(Some(lifetime));
                let key = machine_key_for_test(0x1000);
                let original = cache
                    .machine_lift_image(key, cache.proof_generation(), vec![0x40, 1, 0xfd])
                    .unwrap();
                let coverage = if old_live {
                    vec![(0x1000, 1), (0x1002, 1)]
                } else {
                    vec![(0x1000, 3)]
                };
                let id = cache
                    .begin_machine_tier_up(
                        key,
                        cache.proof_generation(),
                        coverage.clone(),
                        Some(&original),
                        None,
                        |_| {},
                    )
                    .unwrap();
                let entry = unsafe {
                    // SAFETY: the fixture retains these extents as opaque identities, never executed.
                    cache
                        .code_lifetime()
                        .register(CompiledPtr::new(0x200000 as *const u8), 64)
                }
                .entry();
                assert!(cache.publish_machine(
                    key,
                    CachedBlock::Compiled { entry },
                    None,
                    id,
                    |_| {}
                ));
                assert_eq!(cache.absorb_written(0x1001, 0x1002), old_live);
                cache.invalidate_written_recorded(0x1000, 0x1001, |_| {});
                let mut ir = (*machine_ir(key)).clone();
                if fresh_live {
                    ir.ops
                        .push(crate::IrOp::Legacy(crate::legacy::LegacyOp::LiveField {
                            dst: 0,
                            bus: 0x1001,
                            bytes: 1,
                            extend: 0,
                        }));
                }
                let fresh = cache
                    .machine_lift_image(
                        key,
                        cache.proof_generation(),
                        vec![0x40, if changed { 2 } else { 1 }, 0xfd],
                    )
                    .unwrap();
                let found = cache.revalidate_machine_unit(
                    &key,
                    cache.proof_generation(),
                    &ir,
                    Some(&fresh),
                    |_| {},
                );
                assert_eq!(
                    found.is_some(),
                    old_live || !changed,
                    "old_live={old_live} fresh_live={fresh_live} changed={changed}"
                );
                if found.is_some() {
                    assert_eq!(
                        cache
                            .spans
                            .read()
                            .unwrap()
                            .machine
                            .as_ref()
                            .unwrap()
                            .cached
                            .units[&key],
                        coverage
                    );
                    assert_eq!(cache.absorb_written(0x1001, 0x1002), old_live);
                }
                cache.invalidate_overlapping(0, u64::MAX, || {});
                assert_eq!(cache.memory_stats().compiled_entries, 0);
                assert_eq!(cache.memory_stats().region_entries, 0);
            }
        }
    }
}

/// A unit that reads a field live owns the block it was compiled from,
/// as suspect too: its target takes that block whatever lift fills the
/// slot. Retirement, cancellation, abandonment, rejection, a cleared
/// cache and teardown each release it and its charge.
#[test]
fn a_live_field_unit_gives_its_targets_its_own_block_until_it_retires() {
    let lifetime = Arc::new(crate::code_lifetime::CodeLifetime::managed());
    let cache = TranslationCache::with_code_lifetime(Some(lifetime.clone()));
    let key = machine_key_for_test(0x1000);
    let other = machine_key_for_test(0x1010);
    let live = machine_ir(key);
    let weight = ir_weight(&live);
    let sources = vec![(0x1000, 1), (0x1002, 1)];
    let charged = |cache: &TranslationCache| {
        let (units, requests) = machine_images(cache);
        let images: usize = units
            .values()
            .chain(&requests)
            .map(|image| image.weight())
            .sum();
        let spans = cache.spans.read().unwrap();
        spans.machine.as_ref().unwrap().snapshot_bytes - images as u64
    };
    let request = |cache: &TranslationCache| {
        let image = cache.machine_lift_image(key, cache.proof_generation(), vec![0x40, 1, 0xfd]);
        let id = cache
            .begin_machine_tier_up(
                key,
                cache.proof_generation(),
                sources.clone(),
                image.as_ref(),
                Some(&live),
                |_| {},
            )
            .unwrap();
        assert_eq!((Arc::strong_count(&live), charged(cache)), (2, weight));
        id
    };
    let released = |cache: &TranslationCache| {
        assert_eq!((Arc::strong_count(&live), charged(cache)), (1, 0));
    };
    let start = std::cell::Cell::new(0x300000usize);
    let publish = |cache: &TranslationCache, id| {
        start.set(start.get() + 64);
        let entry = unsafe {
            // SAFETY: the fixture retains these extents as opaque identities, never executed.
            lifetime.register(CompiledPtr::new(start.get() as *const u8), 64)
        }
        .entry();
        let block = CachedBlock::Compiled { entry };
        let published = cache.publish_machine(key, block, None, id, |_| {});
        cache.machine_request(id);
        (entry, published)
    };
    let slots = std::cell::RefCell::new(Vec::new());
    let fill = |cache: &TranslationCache, key, entry, lookup: &Arc<IrBlock>| {
        let edge = crate::code_lifetime::MachineEdge {
            #[cfg(debug_assertions)]
            source_bytes: Vec::new(),
            flags: 0,
            edge: 0,
            code_segment: (0, 0, 0),
            mxcsr_mode: 0,
        };
        let slot = Arc::new(AtomicU64::new(0));
        lifetime.register_slot(&slot);
        slots.borrow_mut().push(slot.clone());
        let address = Arc::as_ptr(&slot) as u64;
        // SAFETY: `slots` keeps the slot to the end of the test.
        let filled = unsafe {
            cache.publish_machine_target_if_current(
                cache.epoch(),
                key,
                entry,
                lookup,
                edge,
                address,
            )
        };
        let stored = slot.load(Ordering::Acquire) as *const crate::code_lifetime::MachineTarget;
        // SAFETY: a stored descriptor is live in this epoch.
        let stored = unsafe { stored.as_ref() }.map(|target| target.ir().clone());
        assert_eq!(filled, stored.is_some());
        stored
    };
    // A published unit, then a suspect one that a fresh lift revives.
    let (entry, published) = publish(&cache, request(&cache));
    assert!(published);
    let baked = machine_ir(key);
    assert!(Arc::ptr_eq(
        &fill(&cache, &key, entry, &baked).unwrap(),
        &live
    ));
    assert!(fill(&cache, &other, entry, &baked).is_none(), "not its key");
    cache.invalidate_written_recorded(0x1000, 0x1001, |_| {});
    assert!(fill(&cache, &key, entry, &baked).is_none(), "suspect");
    assert_eq!(charged(&cache), weight);
    let image = cache.machine_lift_image(key, cache.proof_generation(), vec![0x40, 2, 0xfd]);
    assert!(cache
        .revalidate_machine_unit(
            &key,
            cache.proof_generation(),
            &baked,
            image.as_ref(),
            |_| {}
        )
        .is_some());
    assert!(Arc::ptr_eq(
        &fill(&cache, &key, entry, &baked).unwrap(),
        &live
    ));
    // Retired: the descriptors hold it until grace.
    cache.invalidate_overlapping(0x1000, 0x1001, || {});
    lifetime.collect_ibtc_descriptors();
    released(&cache);
    // A unit that bakes every byte takes the block of the filling turn.
    let baker = machine_publication(&cache, other, &[0x40, 0xeb, 0xfd]);
    let lookup = machine_ir(other);
    assert!(Arc::ptr_eq(
        &fill(&cache, &other, baker, &lookup).unwrap(),
        &lookup
    ));
    // Cancelled by a store, abandoned, refused as already published.
    let id = request(&cache);
    cache.invalidate_written_recorded(0x1002, 0x1003, |_| {});
    released(&cache);
    assert!(!publish(&cache, id).1);
    let id = request(&cache);
    cache.machine_request(id);
    cache.abandon_machine_tier_up(
        key,
        &crate::Memory::new(crate::MemoryModel::Flat { size: 0x2000 }),
    );
    released(&cache);
    let (_, published) = publish(&cache, request(&cache));
    assert!(published);
    let id = cache
        .begin_machine_tier_up(
            key,
            cache.proof_generation(),
            sources.clone(),
            None,
            Some(&live),
            |_| {},
        )
        .unwrap();
    assert_eq!((Arc::strong_count(&live), charged(&cache)), (3, 2 * weight));
    assert!(!publish(&cache, id).1);
    assert_eq!((Arc::strong_count(&live), charged(&cache)), (2, weight));
    // A cleared cache and a dropped one.
    cache.invalidate_overlapping(0, u64::MAX, || {});
    released(&cache);
    assert!(publish(&cache, request(&cache)).1);
    drop(cache);
    assert_eq!(Arc::strong_count(&live), 1);
}

#[test]
fn absorbed_writes_retire_only_the_suspects_that_bake_them() {
    let lifetime = Arc::new(crate::code_lifetime::CodeLifetime::managed());
    let cache = TranslationCache::with_code_lifetime(Some(lifetime.clone()));
    let a = machine_key_for_test(0x1000);
    let b = machine_key_for_test(0x1020);
    let old = machine_publication(&cache, a, &[0x40, 1, 0xfd]);
    let other = machine_publication(&cache, b, &[0x40, 1, 0xfd]);
    cache.invalidate_written_recorded(0x1000, 0x1021, |_| {});
    let before = cache.proof_generation();
    assert!(cache.absorb_written(0x1001, 0x1002));
    assert_eq!(cache.proof_generation(), before);
    assert!(cache.registered_machine_unit(&a).is_none());
    assert!(cache
        .spans
        .read()
        .unwrap()
        .machine
        .as_ref()
        .unwrap()
        .suspect
        .units
        .contains_key(&b));
    let image = cache.machine_lift_image(b, before, vec![0x40, 1, 0xfd]);
    assert_eq!(
        cache
            .revalidate_machine_unit(&b, before, &machine_ir(b), image.as_ref(), |_| {})
            .map(|e| e.generation()),
        Some(other.generation())
    );
    let mut participant = lifetime.participant();
    assert!(!participant.enter().admits(old));
    cache.invalidate_overlapping(0, u64::MAX, || {});
    assert_eq!(cache.memory_stats().compiled_entries, 0);
}

fn at(slot: &Arc<AtomicU64>) -> u64 {
    Arc::as_ptr(slot) as u64
}

#[test]
fn a_suspended_or_retired_unit_visits_only_its_own_slots() {
    let lifetime = Arc::new(crate::code_lifetime::CodeLifetime::managed());
    let cache = TranslationCache::with_code_lifetime(Some(lifetime.clone()));
    let mut units = Vec::new();
    for index in 0..256u64 {
        let key = machine_key_for_test(0x10000 + index * 0x1000);
        let entry = machine_publication(&cache, key, &[0x40, 0xeb, 0xfd]);
        let slots: Vec<_> = (0..index % 4)
            .map(|_| {
                let slot = Arc::new(AtomicU64::new(0));
                lifetime.register_slot(&slot);
                // SAFETY: a live registered slot.
                assert!(unsafe {
                    cache.publish_link_if_current(lifetime.epoch(), entry, at(&slot))
                });
                slot
            })
            .collect();
        units.push((key, entry, slots));
    }
    for victim in [3usize, 4, 5, 6, 7] {
        let (key, entry, slots) = &units[victim];
        let (visits, passes, epoch) = (
            lifetime.slot_visits_for_test(),
            lifetime.slot_clear_passes_for_test(),
            lifetime.epoch(),
        );
        if victim == 7 {
            cache.invalidate_overlapping(key.physical_pc, key.physical_pc + 1, || {});
        } else {
            cache.invalidate_written_recorded(key.physical_pc, key.physical_pc + 1, |_| {});
        }
        assert_eq!(lifetime.slot_visits_for_test() - visits, slots.len() as u64);
        assert_eq!(lifetime.slot_clear_passes_for_test(), passes);
        assert_eq!(lifetime.epoch(), epoch + 1);
        assert!(slots.iter().all(|slot| slot.load(Ordering::SeqCst) == 0));
        for slot in slots {
            // SAFETY: a live registered slot.
            assert!(!unsafe { cache.publish_link_if_current(lifetime.epoch(), *entry, at(slot)) });
        }
    }
    for (index, (_, entry, slots)) in units.iter().enumerate() {
        if !(3..=7).contains(&index) {
            assert!(slots
                .iter()
                .all(|slot| slot.load(Ordering::SeqCst) == entry.address() as u64));
        }
    }
    lifetime.check_slots_for_test();
}

#[test]
fn machine_key_hash_covers_every_compared_field() {
    use std::hash::BuildHasher;
    let hasher = MachineHasher::default();
    let base = machine_key_for_test(0x1000);
    let edits: [fn(&mut MachineBlockKey); 10] = [
        |k| k.physical_pc ^= 1 << 12,
        |k| k.decode_ip ^= 1,
        |k| k.model_semantics_id ^= 1,
        |k| k.flags ^= 1 << 13,
        |k| k.mxcsr_mode ^= 1 << 13,
        |k| k.guest_len += 1,
        |k| k.icount += 1,
        |k| k.code_segment.0 ^= 1 << 31,
        |k| k.code_segment.1 ^= 1,
        |k| k.code_segment.2 ^= 1 << 15,
    ];
    for edit in edits {
        let mut key = base;
        edit(&mut key);
        assert_ne!(key, base);
        assert_ne!(hasher.hash_one(key), hasher.hash_one(base));
    }
    // Page-aligned, dense and segment-shifted keys spread over the buckets.
    for stride in [1, 3, 16, 4096] {
        let mut buckets = [0; 4096];
        let mut hashes = HashSet::new();
        for i in 0..4096u64 {
            let mut key = base;
            key.physical_pc = 0x10000 + i * stride;
            key.decode_ip = (key.physical_pc as u32).wrapping_add(0x8000_0000);
            let hash = hasher.hash_one(key);
            assert!(hashes.insert(hash));
            buckets[hash as usize & 4095] += 1;
        }
        assert!(buckets.iter().filter(|&&n| n != 0).count() > 2300);
        assert!(buckets.into_iter().max().unwrap() < 12);
    }
}

#[test]
fn bulk_machine_drops_clear_slots_once() {
    for count in [32, MACHINE_SUSPECT_CAP + 8] {
        for store in [false, true] {
            let lifetime = Arc::new(crate::code_lifetime::CodeLifetime::managed());
            let cache = TranslationCache::with_code_lifetime(Some(lifetime.clone()));
            let mut slots = Vec::new();
            for index in 0..count {
                let key = machine_key_for_test(0x10000 + index as u64 * 16);
                machine_publication(&cache, key, &[0x40, 0xeb, 0xfd]);
                let slot = Arc::new(AtomicU64::new(1));
                lifetime.register_slot(&slot);
                slots.push(slot);
            }
            let passes = lifetime.slot_clear_passes_for_test();
            let epoch = lifetime.epoch();
            if store {
                cache.invalidate_written_recorded(0x10000, 0x10000 + count as u64 * 16, |_| {});
            } else {
                cache.invalidate_overlapping(0x10000, 0x10000 + count as u64 * 16, || {});
            }
            assert_eq!(lifetime.slot_clear_passes_for_test() - passes, 1);
            assert_eq!(lifetime.epoch() - epoch, 1);
            assert!(slots.iter().all(|slot| slot.load(Ordering::Relaxed) == 0));
            if store {
                let passes = lifetime.slot_clear_passes_for_test();
                cache.invalidate_overlapping(0x10000, 0x10000 + count as u64 * 16, || {});
                assert_eq!(lifetime.slot_clear_passes_for_test() - passes, 1);
            }
            assert_eq!(cache.memory_stats().compiled_entries, 0);
            assert!(lifetime.live_units().is_empty());
        }
    }
}

#[test]
fn absorbed_fields_retire_many_model_variants_with_one_epoch_advance() {
    let lifetime = Arc::new(crate::code_lifetime::CodeLifetime::managed());
    let cache = TranslationCache::with_code_lifetime(Some(lifetime.clone()));
    let mut slots = Vec::new();
    for variant in 0..32 {
        let mut key = machine_key_for_test(0x10000);
        key.model_semantics_id = variant + 1;
        key.guest_len = 5;
        key.icount = 1;
        let generation = cache.proof_generation();
        let image = cache.machine_lift_image(key, generation, vec![0xb8, 1, 0, 0, 0]);
        let id = cache
            .begin_machine_tier_up(
                key,
                generation,
                vec![(0x10000, 5)],
                image.as_ref(),
                None,
                |_| {},
            )
            .unwrap();
        let entry = unsafe {
            // SAFETY: the fixture retains these extents as opaque identities, never executed.
            lifetime.register(CompiledPtr::new((0x100000 + variant * 64) as *const u8), 64)
        }
        .entry();
        assert!(cache.publish_machine(key, CachedBlock::Compiled { entry }, None, id, |_| {}));
        cache.machine_request(id);
        let slot = Arc::new(AtomicU64::new(0));
        lifetime.register_slot(&slot);
        // SAFETY: a live registered slot.
        assert!(unsafe { cache.publish_link_if_current(lifetime.epoch(), entry, at(&slot)) });
        slots.push(slot);
    }
    let passes = lifetime.slot_clear_passes_for_test();
    cache.invalidate_written_recorded(0x10001, 0x10002, |_| {});
    assert_eq!(lifetime.slot_clear_passes_for_test() - passes, 1);
    assert!(slots.iter().all(|slot| slot.load(Ordering::Relaxed) == 0));
    // Suspended units hold no slots: nothing is left to clear.
    let (passes, visits) = (
        lifetime.slot_clear_passes_for_test(),
        lifetime.slot_visits_for_test(),
    );
    let epoch = lifetime.epoch();
    assert!(cache.absorb_written(0x10001, 0x10002));
    assert_eq!(lifetime.slot_clear_passes_for_test(), passes);
    assert_eq!(lifetime.slot_visits_for_test(), visits);
    assert_eq!(lifetime.epoch(), epoch + 1);
    assert_eq!(cache.memory_stats().compiled_entries, 0);
    assert!(lifetime.live_units().is_empty());
}

#[test]
fn an_old_lift_leaves_a_suspect_for_the_next_fresh_lift() {
    let cache = TranslationCache::new();
    let key = machine_key_for_test(0x1000);
    let entry = machine_publication(&cache, key, &[0x40, 0xeb, 0xfd]);
    let old = cache.proof_generation();
    let old_image = cache.machine_lift_image(key, old, vec![0x40, 0xeb, 0xfd]);
    cache.invalidate_written_recorded(0x1000, 0x1001, |_| {});
    assert!(cache
        .revalidate_machine_unit(&key, old, &machine_ir(key), old_image.as_ref(), |_| {})
        .is_none());
    assert_eq!(cache.memory_stats().compiled_entries, 1);
    let generation = cache.proof_generation();
    let fresh = cache.machine_lift_image(key, generation, vec![0x40, 0xeb, 0xfd]);
    assert_eq!(
        cache
            .revalidate_machine_unit(&key, generation, &machine_ir(key), fresh.as_ref(), |_| {})
            .unwrap()
            .generation(),
        entry.generation()
    );
}

#[test]
fn rewrite_history_is_bounded_and_only_follows_compiled_store_drops() {
    let cache = TranslationCache::new();
    let key = machine_key_for_test(0x1000);
    assert!(!cache.machine_capture_wanted(key.physical_pc));
    machine_publication(&cache, key, &[0x40, 0xeb, 0xfd]);
    cache.invalidate_written_recorded(0x3000, 0x3001, |_| {});
    assert!(!cache.machine_capture_wanted(key.physical_pc));
    cache.invalidate_written_recorded(0x1000, 0x1001, |_| {});
    assert!(cache.machine_capture_wanted(key.physical_pc));
    cache.invalidate_overlapping(0x3000, 0x4000, || {});
    assert!(cache.machine_capture_wanted(key.physical_pc));
    cache.invalidate_overlapping(0x1000, 0x2000, || {});
    assert!(!cache.machine_capture_wanted(key.physical_pc));
    let history = RewriteHistory::default();
    history.record(0x1000);
    // A direct-map collision forgets an old page; it grants no proof.
    let collision = (1u64 << 14) << 12;
    assert_eq!(
        RewriteHistory::slot(1),
        RewriteHistory::slot(collision >> 12)
    );
    history.record(collision);
    assert!(!history.contains(0x1000));
    assert!(history.contains(collision));
    history.forget(0x1000, 0x2000);
    assert!(history.contains(collision));
    history.record(0x3000);
    history.record(0x4000);
    history.record(0x5000);
    history.forget(0x3001, 0x5000);
    assert!(!history.contains(0x3000));
    assert!(!history.contains(0x4000));
    assert!(history.contains(0x5000));
    history.forget(0, u64::MAX);
    assert!(!history.contains(collision));
}

#[test]
fn publication_replaces_a_suspect_atomically() {
    let lifetime = Arc::new(crate::code_lifetime::CodeLifetime::managed());
    let cache = TranslationCache::with_code_lifetime(Some(lifetime.clone()));
    let key = machine_key_for_test(0x1000);
    let (old, _, id) = suspended_request(&cache, key);
    let next = unsafe {
        // SAFETY: the fixture retains these extents as opaque identities, never executed.
        lifetime.register(CompiledPtr::new(0x200000 as *const u8), 64)
    }
    .entry();
    assert!(cache.publish_machine(key, CachedBlock::Compiled { entry: next }, None, id, |_| {}));
    let mut participant = lifetime.participant();
    let guard = participant.enter();
    assert!(!guard.admits(old));
    assert!(guard.admits(next));
    assert_eq!(cache.memory_stats().compiled_entries, 1);
    assert!(cache
        .spans
        .read()
        .unwrap()
        .machine
        .as_ref()
        .unwrap()
        .suspect
        .units
        .is_empty());
    drop(guard);
    cache.invalidate_overlapping(0, u64::MAX, || {});
    assert_eq!(cache.memory_stats().compiled_entries, 0);
    assert_eq!(lifetime.live_units().len(), 0);
}

#[test]
fn reactivation_wins_over_an_inflight_replacement() {
    let lifetime = Arc::new(crate::code_lifetime::CodeLifetime::managed());
    let cache = TranslationCache::with_code_lifetime(Some(lifetime.clone()));
    let key = machine_key_for_test(0x1000);
    let (old, image, id) = suspended_request(&cache, key);
    let next = unsafe {
        // SAFETY: the fixture retains these extents as opaque identities, never executed.
        lifetime.register(CompiledPtr::new(0x200000 as *const u8), 64)
    }
    .entry();
    assert_eq!(
        cache
            .revalidate_machine_unit(
                &key,
                cache.proof_generation(),
                &machine_ir(key),
                Some(&image),
                |_| {}
            )
            .map(|entry| entry.generation()),
        Some(old.generation())
    );
    assert!(!cache.publish_machine(key, CachedBlock::Compiled { entry: next }, None, id, |_| {}));
    let mut participant = lifetime.participant();
    let guard = participant.enter();
    assert!(guard.admits(old));
    assert!(!guard.admits(next));
    assert_eq!(cache.memory_stats().compiled_entries, 1);
    drop(guard);
    cache.invalidate_overlapping(0, u64::MAX, || {});
    assert_eq!(cache.memory_stats().compiled_entries, 0);
    assert_eq!(lifetime.live_units().len(), 0);
}

#[test]
fn two_reactivations_share_one_publication() {
    let lifetime = Arc::new(crate::code_lifetime::CodeLifetime::managed());
    let cache = Arc::new(TranslationCache::with_code_lifetime(Some(lifetime.clone())));
    let key = machine_key_for_test(0x1000);
    let old = machine_publication(&cache, key, &[0x40, 0xeb, 0xfd]);
    cache.invalidate_written_recorded(0x1000, 0x1001, |_| {});
    let image = cache
        .machine_lift_image(key, cache.proof_generation(), vec![0x40, 0xeb, 0xfd])
        .unwrap();
    let barrier = Arc::new(std::sync::Barrier::new(2));
    let old_generation = old.generation();
    std::thread::scope(|scope| {
        let joins: Vec<_> = (0..2)
            .map(|_| {
                let barrier = barrier.clone();
                let cache = &cache;
                let image = &image;
                scope.spawn(move || {
                    barrier.wait();
                    assert_eq!(
                        cache
                            .revalidate_machine_unit(
                                &key,
                                cache.proof_generation(),
                                &machine_ir(key),
                                Some(image),
                                |_| {}
                            )
                            .map(|entry| entry.generation()),
                        Some(old_generation)
                    );
                })
            })
            .collect();
        for join in joins {
            join.join().unwrap();
        }
    });
    assert_eq!(cache.memory_stats().compiled_entries, 1);
    cache.invalidate_overlapping(0, u64::MAX, || {});
    assert_eq!(cache.memory_stats().compiled_entries, 0);
    assert_eq!(lifetime.live_units().len(), 0);
}

#[test]
fn suspect_machine_unit_requires_a_fresh_exact_lift() {
    let lifetime = Arc::new(crate::code_lifetime::CodeLifetime::managed());
    let cache = TranslationCache::with_code_lifetime(Some(lifetime.clone()));
    let key = machine_key_for_test(0x1000);
    let ir = machine_ir(key);
    let _owner = &ir;
    let bytes = [0x40, 0xeb, 0xfd];
    let entry = machine_publication(&cache, key, &bytes);
    let slot = Arc::new(AtomicU64::new(0));
    lifetime.register_slot(&slot);
    // SAFETY: a live registered slot.
    assert!(unsafe { cache.publish_link_if_current(lifetime.epoch(), entry, at(&slot)) });
    let mut participant = lifetime.participant();
    let guard = participant.enter();
    let before = cache.proof_generation();
    cache.invalidate_written_recorded(0x1000, 0x1001, |_| {});
    assert_eq!(slot.load(Ordering::SeqCst), 0);
    assert!(!guard.admits(entry));
    assert!(cache.registered_machine_unit(&key).is_none());
    assert!(
        lifetime.retired_units().is_empty(),
        "suspect allocation is retained"
    );
    drop(guard);
    // Old lift bytes are not registered after a store, even if equal.
    let _image_ir = cache.machine_lift_image(key, before, bytes.to_vec());
    let _image_ir = cache.machine_lift_image(key, cache.proof_generation(), bytes.to_vec());
    assert_eq!(
        cache
            .revalidate_machine_unit(
                &key,
                cache.proof_generation(),
                &ir,
                _image_ir.as_ref(),
                |_| {}
            )
            .unwrap()
            .generation(),
        entry.generation()
    );
    assert!(participant.enter().admits(entry));
    assert_eq!(
        slot.load(Ordering::SeqCst),
        0,
        "reactivation never restores old edges"
    );
    // A different opcode with identical extent/key must retire the old unit.
    cache.invalidate_written_recorded(0x1000, 0x1001, |_| {});
    let _image_ir = cache.machine_lift_image(key, cache.proof_generation(), vec![0x48, 0xeb, 0xfd]);
    assert!(cache
        .revalidate_machine_unit(
            &key,
            cache.proof_generation(),
            &ir,
            _image_ir.as_ref(),
            |_| {}
        )
        .is_none());
    assert_eq!(lifetime.retired_units().len(), 1);
    assert!(machine_images(&cache).0.is_empty());
}

#[test]
fn suspect_machine_units_are_bounded_and_flushed_with_ownership() {
    let lifetime = Arc::new(crate::code_lifetime::CodeLifetime::managed());
    let cache = TranslationCache::with_code_lifetime(Some(lifetime.clone()));
    #[cfg(feature = "test-hooks")]
    crate::churn::set_on(true);
    #[cfg(feature = "test-hooks")]
    let mut pressure = (0u64, 0u32);
    for index in 0..MACHINE_SUSPECT_CAP as u64 + 44 {
        let key = machine_key_for_test(0x1000 + index * 16);
        machine_publication(&cache, key, &[0x40, 0xeb, 0xfd]);
        cache.invalidate_written_recorded(key.physical_pc, key.physical_pc + 1, |_| {});
        #[cfg(feature = "test-hooks")]
        {
            let mut events = Vec::new();
            crate::churn::take(&mut events);
            for event in events {
                match event {
                    crate::churn::Event::Diagnostic("suspect-pressure", "cap-evicted") => {
                        pressure.0 += 1
                    }
                    crate::churn::Event::SuspectPressure(count, cap) => {
                        pressure.1 = pressure.1.max(count);
                        assert_eq!(cap as usize, MACHINE_SUSPECT_CAP);
                    }
                    _ => {}
                }
            }
        }
    }
    assert_eq!(
        cache
            .spans
            .read()
            .unwrap()
            .machine
            .as_ref()
            .unwrap()
            .suspect
            .units
            .len(),
        MACHINE_SUSPECT_CAP
    );
    assert_eq!(lifetime.retired_units().len(), 44);
    #[cfg(feature = "test-hooks")]
    {
        assert_eq!(pressure, (44, MACHINE_SUSPECT_CAP as u32));
        crate::churn::set_on(false);
    }
    let oldest = machine_key_for_test(0x1000);
    let newest = machine_key_for_test(0x1000 + (MACHINE_SUSPECT_CAP as u64 + 43) * 16);
    let ir = machine_ir(newest);
    let _owner = &ir;
    let _image_ir =
        cache.machine_lift_image(newest, cache.proof_generation(), vec![0x40, 0xeb, 0xfd]);
    assert!(cache
        .revalidate_machine_unit(
            &newest,
            cache.proof_generation(),
            &ir,
            _image_ir.as_ref(),
            |_| {}
        )
        .is_some());
    assert!(!cache
        .machine
        .get()
        .unwrap()
        .map
        .read()
        .unwrap()
        .contains_key(&oldest));
    cache.invalidate_overlapping(0, u64::MAX, || {});
    assert_eq!(lifetime.retired_units().len(), MACHINE_SUSPECT_CAP + 44);
    assert!(cache.machine.get().unwrap().map.read().unwrap().is_empty());
    assert!(machine_images(&cache).0.is_empty());
    let spans = cache.spans.read().unwrap();
    let machine = spans.machine.as_ref().unwrap();
    assert!(machine.suspect.units.is_empty());
    assert!(cache
        .memory_counts
        .iter()
        .take(3)
        .all(|n| n.load(Ordering::Relaxed) == 0));
}

#[test]
fn a_machine_request_stored_to_is_still_cancelled() {
    let cache = TranslationCache::new();
    let key = machine_key_for_test(0x1000);
    let ir = machine_ir(key);
    let _owner = &ir;
    let _image_ir = cache.machine_lift_image(key, cache.proof_generation(), vec![0x40, 0xeb, 0xfd]);
    let id = cache
        .begin_machine_tier_up(
            key,
            cache.proof_generation(),
            vec![(0x1000, 3)],
            _image_ir.as_ref(),
            None,
            |_| {},
        )
        .unwrap();
    cache.invalidate_written_recorded(0x1000, 0x1001, |_| {});
    assert!(!cache.publish_machine(key, compiled(), None, id, |_| {}));
    let (units, requests) = machine_images(&cache);
    assert!(requests.is_empty() && units.is_empty());
}
#[test]
fn a_suspect_is_released_on_unmap_and_code_lifetime_reset() {
    for reset in [false, true] {
        let lifetime = Arc::new(crate::code_lifetime::CodeLifetime::managed());
        let cache = TranslationCache::with_code_lifetime(Some(lifetime.clone()));
        let key = machine_key_for_test(0x1000);
        machine_publication(&cache, key, &[0x40, 0xeb, 0xfd]);
        cache.invalidate_written_recorded(0x1000, 0x1001, |_| {});
        assert!(lifetime.retired_units().is_empty());
        if reset {
            // SAFETY: no participant executes this synthetic allocation.
            unsafe { lifetime.retire_all() };
            assert!(cache.reconcile_code_lifetime(
                Arc::new(crate::code_lifetime::CodeLifetime::managed()),
                |_| {}
            ));
        } else {
            cache.invalidate_overlapping(0x1000, 0x2000, || {});
        }
        assert_eq!(lifetime.retired_units().len(), 1);
        assert!(cache.machine.get().unwrap().map.read().unwrap().is_empty());
        assert!(cache
            .memory_counts
            .iter()
            .take(3)
            .all(|n| n.load(Ordering::Relaxed) == 0));
    }
}

#[test]
fn repeated_stores_to_a_suspect_need_no_further_unit_invalidation() {
    let lifetime = Arc::new(crate::code_lifetime::CodeLifetime::managed());
    let cache = TranslationCache::with_code_lifetime(Some(lifetime.clone()));
    let key = machine_key_for_test(0x1000);
    let ir = machine_ir(key);
    let _owner = &ir;
    let entry = machine_publication(&cache, key, &[0x40, 0xeb, 0xfd]);
    cache.invalidate_written_recorded(0x1000, 0x1001, |_| {});
    let epoch = cache.epoch();
    let invalidated = cache.invalidated_blocks();
    for _ in 0..200 {
        cache.invalidate_written_recorded(0x1000, 0x1001, |_| {});
    }
    assert_eq!(cache.epoch(), epoch);
    assert_eq!(cache.invalidated_blocks(), invalidated);
    let _image_ir = cache.machine_lift_image(key, cache.proof_generation(), vec![0x40, 0xeb, 0xfd]);
    assert_eq!(
        cache
            .revalidate_machine_unit(
                &key,
                cache.proof_generation(),
                &ir,
                _image_ir.as_ref(),
                |_| {}
            )
            .unwrap()
            .generation(),
        entry.generation()
    );
    let (units, requests) = machine_images(&cache);
    let bytes: usize = requests
        .iter()
        .chain(units.values())
        .map(|b| b.weight())
        .sum();
    let spans = cache.spans.read().unwrap();
    let machine = spans.machine.as_ref().unwrap();
    assert_eq!(machine.snapshot_bytes, bytes as u64);
}
#[test]
fn simultaneous_lifts_keep_their_own_source_snapshots() {
    let lifetime = Arc::new(crate::code_lifetime::CodeLifetime::managed());
    let cache = TranslationCache::with_code_lifetime(Some(lifetime.clone()));
    let key = machine_key_for_test(0x1000);
    let a = machine_ir(key);
    let _owner = &a;
    let b = machine_ir(key);
    let _owner = &b;
    let generation = cache.proof_generation();
    let _image_a = cache.machine_lift_image(key, generation, vec![0x40, 0xeb, 0xfd]);
    let _image_b = cache.machine_lift_image(key, generation, vec![0x48, 0xeb, 0xfd]);
    let request = cache
        .begin_machine_tier_up(
            key,
            generation,
            vec![(0x1000, 3)],
            _image_a.as_ref(),
            None,
            |_| {},
        )
        .unwrap();
    let entry = unsafe {
        // SAFETY: the fixture retains these extents as opaque identities, never executed.
        lifetime.register(CompiledPtr::new(0x100000 as *const u8), 64)
    }
    .entry();
    assert!(cache.publish_machine(key, CachedBlock::Compiled { entry }, None, request, |_| {}));
    cache.machine_request(request);
    cache.invalidate_written_recorded(0x1000, 0x1001, |_| {});
    let c = machine_ir(key);
    let _image_c = cache.machine_lift_image(key, cache.proof_generation(), vec![0x48, 0xeb, 0xfd]);
    assert!(
        cache
            .revalidate_machine_unit(
                &key,
                cache.proof_generation(),
                &c,
                _image_c.as_ref(),
                |_| {}
            )
            .is_none(),
        "unit A must not have acquired lift B's bytes"
    );
    assert_eq!(lifetime.retired_units().len(), 1);
}

#[test]
fn a_reconciled_lift_keeps_its_bytes_across_disjoint_stores() {
    let lifetime = Arc::new(crate::code_lifetime::CodeLifetime::managed());
    let cache = TranslationCache::with_code_lifetime(Some(lifetime.clone()));
    let key = machine_key_for_test(0x1000);
    let a = machine_ir(key);
    let _owner = &a;
    let bytes = vec![0x40, 0xeb, 0xfd];
    let _image_a = cache.machine_lift_image(key, cache.proof_generation(), bytes.clone());
    for _ in 0..50 {
        cache.invalidate_written_recorded(0x1800, 0x1801, |_| {});
    }
    // The owning proof retained this IR across the disjoint writes.
    _image_a
        .as_ref()
        .unwrap()
        .reconcile(cache.proof_generation());
    let request = cache
        .begin_machine_tier_up(
            key,
            cache.proof_generation(),
            vec![(0x1000, 3)],
            _image_a.as_ref(),
            None,
            |_| {},
        )
        .unwrap();
    let entry = unsafe {
        // SAFETY: the fixture retains these extents as opaque identities, never executed.
        lifetime.register(CompiledPtr::new(0x100000 as *const u8), 64)
    }
    .entry();
    assert!(cache.publish_machine(key, CachedBlock::Compiled { entry }, None, request, |_| {}));
    cache.machine_request(request);
    cache.invalidate_written_recorded(0x1000, 0x1001, |_| {});
    let b = machine_ir(key);
    let _owner = &b;
    let _image_b = cache.machine_lift_image(key, cache.proof_generation(), bytes);
    assert_eq!(
        cache
            .revalidate_machine_unit(
                &key,
                cache.proof_generation(),
                &b,
                _image_b.as_ref(),
                |_| {}
            )
            .unwrap()
            .generation(),
        entry.generation()
    );
    assert!(lifetime.retired_units().is_empty());
}
#[test]
fn a_live_machine_lookup_requires_the_reconciled_image() {
    let cache = TranslationCache::new();
    let key = machine_key_for_test(0x1000);
    let entry = machine_publication(&cache, key, &[0x40, 0xeb, 0xfd]);
    let original = cache.proof_generation();
    let image = cache
        .machine_lift_image(key, original, vec![0x40, 0xeb, 0xfd])
        .unwrap();
    cache.invalidate_written_recorded(0x1800, 0x1801, |_| {});
    let generation = cache.proof_generation();
    assert!(cache.machine_unit(&key, generation, &image).is_none());
    image.reconcile(generation);
    assert_eq!(image.generation, original);
    assert_eq!(
        cache
            .machine_unit(&key, generation, &image)
            .unwrap()
            .generation(),
        entry.generation()
    );
    let mut other = key;
    other.model_semantics_id += 1;
    let other = cache
        .machine_lift_image(other, generation, vec![0x40, 0xeb, 0xfd])
        .unwrap();
    assert!(cache.machine_unit(&key, generation, &other).is_none());
}

#[test]
fn a_request_cannot_claim_an_image_from_before_an_unseen_store() {
    let cache = TranslationCache::new();
    let key = machine_key_for_test(0x1000);
    let image = cache.machine_lift_image(key, cache.proof_generation(), vec![0x40, 0xeb, 0xfd]);
    cache.invalidate_written_recorded(0x1000, 0x1001, |_| {});
    assert!(matches!(
        cache.begin_machine_tier_up(
            key,
            cache.proof_generation(),
            vec![(0x1000, 3)],
            image.as_ref(),
            None,
            |_| {}
        ),
        Err(Unclaimed::Generation)
    ));
    assert!(cache
        .spans
        .read()
        .unwrap()
        .machine
        .as_ref()
        .unwrap()
        .pending
        .is_empty());
}

#[test]
fn a_raced_revalidation_keeps_the_suspect_until_a_fresh_retry() {
    let lifetime = Arc::new(crate::code_lifetime::CodeLifetime::managed());
    let cache = TranslationCache::with_code_lifetime(Some(lifetime.clone()));
    let key = machine_key_for_test(0x1000);
    machine_publication(&cache, key, &[0x40, 0xeb, 0xfd]);
    cache.invalidate_written_recorded(0x1000, 0x1001, |_| {});
    let ir = machine_ir(key);
    let _owner = &ir;
    let generation = cache.proof_generation();
    let _image_ir = cache.machine_lift_image(key, generation, vec![0x40, 0xeb, 0xfd]);
    cache.invalidate_written_recorded(0x1800, 0x1801, |_| {});
    assert!(cache
        .revalidate_machine_unit(&key, generation, &ir, _image_ir.as_ref(), |_| {})
        .is_none());
    assert!(lifetime.retired_units().is_empty());
    assert!(cache
        .machine
        .get()
        .unwrap()
        .map
        .read()
        .unwrap()
        .contains_key(&key));
    let fresh = cache.machine_lift_image(key, cache.proof_generation(), vec![0x48, 0xeb, 0xfd]);
    assert!(cache
        .revalidate_machine_unit(&key, cache.proof_generation(), &ir, fresh.as_ref(), |_| {})
        .is_none());
    assert_eq!(lifetime.retired_units().len(), 1);
    machine_publication(&cache, key, &[0x48, 0xeb, 0xfd]);
    assert!(cache.registered_machine_unit(&key).is_some());
}

#[test]
fn a_current_lookup_cannot_reuse_a_pre_store_lift_image() {
    let lifetime = Arc::new(crate::code_lifetime::CodeLifetime::managed());
    let cache = TranslationCache::with_code_lifetime(Some(lifetime.clone()));
    let key = machine_key_for_test(0x1000);
    machine_publication(&cache, key, &[0x40, 0xeb, 0xfd]);
    let ir = machine_ir(key);
    let _owner = &ir;
    let _image_ir = cache.machine_lift_image(key, cache.proof_generation(), vec![0x40, 0xeb, 0xfd]);
    cache.invalidate_written_recorded(0x1000, 0x1001, |_| {});
    // The lookup samples the new generation, but this exact IR read before
    // the store. Equality of its stale snapshot cannot license entry.
    assert!(cache
        .revalidate_machine_unit(
            &key,
            cache.proof_generation(),
            &ir,
            _image_ir.as_ref(),
            |_| {}
        )
        .is_none());
    assert!(lifetime.retired_units().is_empty());
    assert_eq!(cache.memory_stats().compiled_entries, 1);
}

#[test]
fn a_busy_retry_keeps_the_original_lift_image() {
    let cache = TranslationCache::new();
    let mem = crate::Memory::new(crate::MemoryModel::Flat { size: 0x4000 });
    let key = machine_key_for_test(0x1000);
    let ir = machine_ir(key);
    let _owner = &ir;
    let bytes = vec![0x40, 0xeb, 0xfd];
    let _image_ir = cache.machine_lift_image(key, cache.proof_generation(), bytes.clone());
    for _ in 0..3 {
        let id = cache
            .begin_machine_tier_up(
                key,
                cache.proof_generation(),
                vec![(0x1000, 3)],
                _image_ir.as_ref(),
                None,
                |_| {},
            )
            .unwrap();
        cache.machine_request(id);
        cache.abandon_machine_tier_up(key, &mem);
    }
    let id = cache
        .begin_machine_tier_up(
            key,
            cache.proof_generation(),
            vec![(0x1000, 3)],
            _image_ir.as_ref(),
            None,
            |_| {},
        )
        .unwrap();
    let entry = unsafe {
        // SAFETY: the fixture retains these extents as opaque identities, never executed.
        cache
            .code_lifetime()
            .register(CompiledPtr::new(0x100000 as *const u8), 64)
    }
    .entry();
    assert!(cache.publish_machine(key, CachedBlock::Compiled { entry }, None, id, |_| {}));
    assert_eq!(&**machine_images(&cache).0[&key], bytes);
    cache.invalidate_written_recorded(0x1000, 0x1001, |_| {});
    assert!(cache
        .spans
        .read()
        .unwrap()
        .machine
        .as_ref()
        .unwrap()
        .suspect
        .units
        .contains_key(&key));
}

#[test]
fn publication_can_replace_a_suspect_missed_by_lookup() {
    let lifetime = Arc::new(crate::code_lifetime::CodeLifetime::managed());
    let cache = TranslationCache::with_code_lifetime(Some(lifetime.clone()));
    let key = machine_key_for_test(0x1000);
    machine_publication(&cache, key, &[0x40, 0xeb, 0xfd]);
    cache.invalidate_written_recorded(0x1000, 0x1001, |_| {});
    let ir = machine_ir(key);
    let _owner = &ir;
    let _image_ir = cache.machine_lift_image(key, cache.proof_generation(), vec![0x48, 0xeb, 0xfd]);
    let id = cache
        .begin_machine_tier_up(
            key,
            cache.proof_generation(),
            vec![(0x1000, 3)],
            _image_ir.as_ref(),
            None,
            |_| {},
        )
        .unwrap();
    let entry = unsafe {
        // SAFETY: the fixture retains these extents as opaque identities, never executed.
        lifetime.register(CompiledPtr::new(0x200000 as *const u8), 64)
    }
    .entry();
    assert!(cache.publish_machine(key, CachedBlock::Compiled { entry }, None, id, |_| {}));
    assert_eq!(
        cache.registered_machine_unit(&key).unwrap().generation(),
        entry.generation()
    );
    assert_eq!(lifetime.retired_units().len(), 1);
}
#[cfg(feature = "test-hooks")]
#[test]
fn churn_diagnostics_distinguish_missing_images_and_comparisons() {
    crate::churn::set_on(true);
    let mut events = Vec::new();
    crate::churn::take(&mut events);
    events.clear();
    let cache = TranslationCache::with_code_lifetime(Some(Arc::new(
        crate::code_lifetime::CodeLifetime::managed(),
    )));
    let key = machine_key_for_test(0x1000);
    let ir = machine_ir(key);
    let _owner = &ir;
    let mut captured_key = key;
    captured_key.model_semantics_id ^= 1;
    let _image_ir = cache.machine_lift_image(
        captured_key,
        cache.proof_generation(),
        vec![0x40, 0xeb, 0xfd],
    );
    let id = cache
        .begin_machine_tier_up(
            key,
            cache.proof_generation(),
            vec![(0x1000, 3)],
            _image_ir.as_ref(),
            None,
            |_| {},
        )
        .unwrap();
    let entry = unsafe {
        // SAFETY: the fixture retains these extents as opaque identities, never executed.
        cache
            .code_lifetime()
            .register(CompiledPtr::new(0x100000 as *const u8), 64)
    }
    .entry();
    assert!(cache.publish_machine(key, CachedBlock::Compiled { entry }, None, id, |_| {}));
    cache.machine_request(id);
    cache.invalidate_written_recorded(0x1000, 0x1001, |_| {});
    assert!(cache.registered_machine_unit(&key).is_none());
    machine_publication(&cache, key, &[0x40, 0xeb, 0xfd]);
    cache.invalidate_written_recorded(0x1000, 0x1001, |_| {});
    let _image_ir = cache.machine_lift_image(key, cache.proof_generation(), vec![0x48, 0xeb, 0xfd]);
    assert!(cache
        .revalidate_machine_unit(
            &key,
            cache.proof_generation(),
            &ir,
            _image_ir.as_ref(),
            |_| {}
        )
        .is_none());
    crate::churn::take(&mut events);
    crate::churn::set_on(false);
    let mut census = crate::churn::ChurnCensus::default();
    census.ingest(&mut events, 0, |_, _| false);
    for (name, count) in [
        ("image/request/extent-key-mismatch", 1),
        ("image/key/model", 1),
        ("suspect-rejected/no-image", 1),
        ("suspect/no-image/extent-key-mismatch", 1),
        ("image/request/attached", 1),
        ("reactivate/bytes-differ", 1),
    ] {
        assert_eq!(census.diagnostics.get(name), Some(&count), "{name}");
    }
    assert_eq!(census.first_differing_offsets.get(&0), Some(&1));
    assert!(census
        .report(0, 0)
        .contains("diagnostic suspect-rejected/suspend-refused: 0"));
}
