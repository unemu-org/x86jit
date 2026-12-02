use super::*;

#[test]
fn segment_contributions_distinguish_class_and_key_inputs() {
    let model = crate::LegacyCpuModel {
        generation: crate::CpuGeneration::I386,
        model_semantics_id: 1,
    };
    let mut cpu = CpuState::default();
    cpu.legacy.cr0 = 0x80000001;
    for (i, cache) in cpu.legacy.segments.iter_mut().enumerate() {
        cache.limit = u32::MAX;
        cache.attributes = if i == 0 { 0x409b } else { 0x4093 };
    }
    let initial = cpu.clone();
    let mut memo = SegmentClasses::default();
    memo.seed(&cpu);
    let original = memo.bits();
    // The size bit participates in Flat32 identity even for a data cache.
    cpu.legacy.segments[1].attributes ^= 0x4000;
    memo.loaded(1, &cpu.legacy.segments[1], 0);
    assert_eq!(memo.bits() ^ original, 1 << 10);
    cpu = initial;
    memo.seed(&cpu);
    let mut classes = std::collections::HashMap::new();
    classes.insert(
        memo.bits(),
        legacy::derive_legacy_context(model, &cpu).unwrap(),
    );
    let mut random = 0x12345678u32;
    for ordinal in 0..8192 {
        if ordinal == 4096 {
            cpu.legacy.cpl = 3;
            memo.refresh(&cpu);
            assert_eq!((memo.bits() >> 48) & 3, 3);
        }
        random ^= random << 13;
        random ^= random >> 17;
        random ^= random << 5;
        let index = if ordinal < 2 { 1 } else { random as usize % 6 };
        let old = cpu.legacy.segments[index];
        let mut new = old;
        if ordinal < 2 {
            new.base = 1;
            if ordinal == 1 {
                new.attributes &= !0x80;
            }
        } else {
            new.base = random & 0x1fff;
            new.limit = match random % 5 {
                0 => u32::MAX,
                1 => 0xffff,
                2 => 0x7f,
                3 => 0x1ffff,
                _ => random,
            };
            new.attributes = (if index == 0 { 0x9b } else { 0x93 }) | ((random as u16) & 0x4004);
            if random & 0x10 != 0 {
                new.attributes &= !0x80;
            }
            new.unusable = u8::from(index != 0 && index != 3 && random & 0x20 != 0);
        }
        cpu.legacy.segments[index] = new;
        memo.loaded(index, &new, cpu.legacy.cpl);
        let mut fresh = SegmentClasses::default();
        fresh.seed(&cpu);
        assert_eq!(memo.bits(), fresh.bits(), "edit {ordinal}");
        let class = legacy::derive_legacy_context(model, &cpu).unwrap();
        assert_eq!(
            *classes.entry(memo.bits()).or_insert(class),
            class,
            "edit {ordinal}"
        );
    }
    cpu.legacy.cpl = 3;
    cpu.rflags_system = 0;
    for (i, cache) in cpu.legacy.segments.iter_mut().enumerate() {
        *cache = legacy::virtual8086_cache(0, i == 0);
    }
    memo.seed(&cpu);
    let protected = legacy::derive_legacy_context(model, &cpu).unwrap();
    let before = memo.bits();
    cpu.rflags_system |= 1 << 17;
    memo.refresh(&cpu);
    assert_eq!(memo.bits() ^ before, 1 << 52);
    assert_ne!(
        legacy::derive_legacy_context(model, &cpu).unwrap(),
        protected
    );
}
