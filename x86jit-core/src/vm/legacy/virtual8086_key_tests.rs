use super::*;

#[test]
fn virtual8086_key_and_stamp_separate_identical_fetch_addresses() {
    let model = crate::CpuModel::I80386.legacy_model();
    let mut cpu = CpuState::legacy_real_entry([0; 6]);
    let real = LegacyContextStamp::new(&cpu, model);
    let key = LegacyBlockKey {
        owner_id: 1,
        context_id: 1,
        model_semantics_id: model.model_semantics_id,
        decode_bits: 16,
        stack_bits: 16,
        regime: MachineRegime::Real,
        decode_ip: 0x1000,
        linear_fetch: 0x1000,
        mxcsr_mode: 0,
    };
    let v86_key = LegacyBlockKey {
        regime: MachineRegime::Virtual8086,
        ..key
    };
    let mut keys = std::collections::HashSet::new();
    keys.insert(key);
    keys.insert(v86_key);
    assert_eq!(keys.len(), 2);
    cpu.rflags_system |= 1 << 17;
    assert!(LegacyContextStamp::new(&cpu, model) != real);
    cpu.rflags_system = 0;
    assert!(LegacyContextStamp::new(&cpu, model) == real);
}

#[test]
fn block_key_hash_reads_every_field() {
    // The packed `Hash` keeps every field: changing any one moves the hash.
    use std::hash::BuildHasher;
    let hasher = std::hash::BuildHasherDefault::<crate::cache::cache_hash::BlockHasher>::default();
    let key = LegacyBlockKey {
        owner_id: 1,
        context_id: 1,
        model_semantics_id: 7,
        decode_bits: 16,
        stack_bits: 16,
        regime: MachineRegime::Real,
        decode_ip: 0x1000,
        linear_fetch: 0x1000,
        mxcsr_mode: 0,
    };
    let mut hashes = std::collections::HashSet::from([hasher.hash_one(key)]);
    let changes: [fn(&mut LegacyBlockKey); 9] = [
        |k| k.owner_id = 2,
        |k| k.context_id = 2,
        |k| k.model_semantics_id = 8,
        |k| k.decode_bits = 32,
        |k| k.stack_bits = 32,
        |k| k.regime = MachineRegime::Protected,
        |k| k.decode_ip = 0x1001,
        |k| k.linear_fetch = 0x1001,
        |k| k.mxcsr_mode = 0x6000,
    ];
    for change in changes {
        let mut changed = key;
        change(&mut changed);
        assert!(hashes.insert(hasher.hash_one(changed)));
    }
}
