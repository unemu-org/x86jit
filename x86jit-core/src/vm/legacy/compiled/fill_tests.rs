use super::Fill;
use crate::legacy::SegmentCache;

/// Decision-34 §7 (J5e): a link is filled only by an entry under the CS
/// cache it was left under. A big-real handler that an NMI delivered
/// through the IVT between the leave and the entry, at the same IP, with
/// the same retired count and key flags (the delivery keeps CS's limit
/// and attributes), is refused: its unit is not the link's successor.
#[test]
fn a_link_is_filled_only_under_the_cs_it_was_left_under() {
    let cs = |base: u32, limit: u32| SegmentCache {
        base,
        limit,
        attributes: 0x9b,
        ..SegmentCache::default()
    };
    let left = cs(0x1_0000, u32::MAX);
    let fill = Fill {
        slot: 0,
        target: 0x40,
        flags: 0x123,
        epoch: 1,
        retired: 7,
        code_segment: left,
    };
    assert!(fill.admits(7, 0x40, 0x123, &left));
    // The NMI handler Y:0040h: another base, the same limit and rights.
    assert!(!fill.admits(7, 0x40, 0x123, &cs(0x2_0000, u32::MAX)));
    // The same base under another retained limit.
    assert!(!fill.admits(7, 0x40, 0x123, &cs(0x1_0000, 0xffff)));
    assert!(!fill.admits(8, 0x40, 0x123, &left));
    assert!(!fill.admits(7, 0x41, 0x123, &left));
    assert!(!fill.admits(7, 0x40, 0x124, &left));
}
#[test]
fn a_missing_source_defers_a_suspect_until_a_fresh_proof() {
    use crate::{
        CachedBlock, CompiledPtr, CpuGeneration, CpuMode, CpuState, IrBlock, LegacyCpuModel, Vm,
        VmConfig,
    };
    use std::sync::Arc;
    let vm = Vm::new(VmConfig::flat(0x4000));
    let cpu = CpuState::legacy_real_entry([0; 6]);
    let model = LegacyCpuModel {
        generation: CpuGeneration::I386,
        model_semantics_id: 0x113,
    };
    let context = crate::derive_legacy_context(model, &cpu).unwrap();
    let ir = Arc::new(IrBlock {
        ops: Vec::new(),
        guest_start: 0x1000,
        guest_len: 3,
        icount: 2,
        temp_count: 0,
        mode: CpuMode::Real16,
        legacy_context: Some(context),
        link_exit: false,
    });
    let token = super::machine_model_id(Some(model), context.generation);
    let key = super::machine_key(&ir, 0x1000, context, &cpu, token);
    let generation = vm.cache.proof_generation();
    let image = vm
        .cache
        .machine_lift_image(key, generation, vec![0x40, 0xeb, 0xfd]);
    let id = vm
        .cache
        .begin_machine_tier_up(
            key,
            generation,
            vec![(0x1000, 3)],
            image.as_ref(),
            None,
            |_| {},
        )
        .unwrap();
    let lifetime = vm.cache.code_lifetime();
    let entry = unsafe {
        // SAFETY: the fixture retains these extents as opaque identities, never executed.
        lifetime.register(CompiledPtr::new(0x100000 as *const u8), 64)
    }
    .entry();
    assert!(vm
        .cache
        .publish_machine(key, CachedBlock::Compiled { entry }, None, id, |_| {}));
    vm.cache.machine_request(id);
    vm.cache.invalidate_written_recorded(0x1000, 0x1001, |_| {});
    let generation = vm.cache.proof_generation();
    assert!(super::fresh_lookup(
        &vm,
        &ir,
        Some(0x1000),
        context,
        &cpu,
        token,
        generation,
        None
    )
    .is_none());
    assert_eq!(vm.cache.memory_stats().compiled_entries, 1);
    assert!(lifetime.retired_units().is_empty());
    let image = vm
        .cache
        .machine_lift_image(key, generation, vec![0x40, 0xeb, 0xfd]);
    let source = super::super::MachineSource { image };
    assert_eq!(
        super::fresh_lookup(
            &vm,
            &ir,
            Some(0x1000),
            context,
            &cpu,
            token,
            generation,
            Some(&source)
        )
        .unwrap()
        .generation(),
        entry.generation()
    );
    vm.cache.invalidate_written_recorded(0x1000, 0x1001, |_| {});
    assert!(vm
        .cache
        .revalidate_machine_unit(&key, vm.cache.proof_generation(), &ir, None, |_| {})
        .is_none());
    assert_eq!(vm.cache.memory_stats().compiled_entries, 0);
}

#[test]
fn live_fields_leave_exact_ordered_unit_sources() {
    let mut ir = crate::IrBlock {
        ops: Vec::new(),
        guest_start: 0x1000,
        temp_count: 1,
        guest_len: 16,
        icount: 1,
        mode: crate::CpuMode::Compat32,
        legacy_context: None,
        link_exit: false,
    };
    for fields in [
        vec![(0x1004, 2), (0x100c, 2)],
        vec![(0x1000, 4), (0x100c, 4)],
        vec![(0x0ffe, 4), (0x1008, 8)],
        vec![(0x1004, 8), (0x1006, 2), (0x1002, 4)],
        vec![(0x1000, 16)],
    ] {
        ir.ops = fields
            .iter()
            .map(|&(bus, bytes)| {
                crate::IrOp::Legacy(crate::legacy::LegacyOp::LiveField {
                    dst: 0,
                    bus,
                    bytes,
                    extend: 0,
                })
            })
            .collect();
        let spans = super::unit_sources(&ir, 0x1000);
        let found: Vec<_> = spans
            .iter()
            .flat_map(|&(start, len)| start..start + u64::from(len))
            .collect();
        let expected: Vec<_> = (0x1000..0x1010)
            .filter(|byte| {
                !fields
                    .iter()
                    .any(|&(bus, len)| bus <= *byte && *byte < bus + u64::from(len))
            })
            .collect();
        assert_eq!(found, expected);
    }
}

fn key_for_model(
    ir: &crate::IrBlock,
    physical: u64,
    context: crate::MachineContext,
    cpu: &crate::CpuState,
    model: crate::LegacyCpuModel,
) -> crate::cache::MachineBlockKey {
    super::machine_key(
        ir,
        physical,
        context,
        cpu,
        super::machine_model_id(Some(model), context.generation),
    )
}

#[test]
fn machine_keys_preserve_selected_identity_and_all_lift_inputs() {
    let model = crate::LegacyCpuModel {
        generation: crate::CpuGeneration::I386,
        model_semantics_id: 0x113,
    };
    let cpu = crate::CpuState::legacy_real_entry([0; 6]);
    let context = crate::derive_legacy_context(model, &cpu).unwrap();
    let ir = crate::IrBlock {
        ops: Vec::new(),
        guest_start: 0x1000,
        guest_len: 3,
        icount: 2,
        temp_count: 0,
        mode: crate::CpuMode::Real16,
        legacy_context: Some(context),
        link_exit: false,
    };
    let key = key_for_model(&ir, 0x1000, context, &cpu, model);
    assert_eq!(key.model_semantics_id, model.model_semantics_id);
    assert_ne!(
        key,
        key_for_model(
            &ir,
            0x1000,
            context,
            &cpu,
            crate::LegacyCpuModel {
                model_semantics_id: 0x114,
                ..model
            }
        )
    );
    for change in 0..5 {
        let mut changed = cpu.clone();
        match change {
            0 => changed.legacy.a20_enabled ^= 1,
            1 => changed.legacy.cr0 ^= 1 << 18,
            2 => changed.legacy.segments[0].base ^= 0x1000,
            3 => changed.legacy.segments[0].limit ^= 1,
            _ => changed.legacy.segments[0].attributes ^= 1,
        }
        assert_ne!(key, key_for_model(&ir, 0x1000, context, &changed, model));
    }
    for change in 0..3 {
        let mut changed = ir.clone();
        match change {
            0 => changed.guest_start += 1,
            1 => changed.guest_len += 1,
            _ => changed.icount += 1,
        }
        assert_ne!(key, key_for_model(&changed, 0x1000, context, &cpu, model));
    }
    assert_ne!(key, key_for_model(&ir, 0x2000, context, &cpu, model));
    for change in 0..7 {
        let mut changed = context;
        match change {
            0 => changed.default_operand_bits = 32,
            1 => changed.default_address_bits = 32,
            2 => changed.stack_address_bits = 32,
            3 => changed.cpl = 3,
            4 => changed.paging_enabled = true,
            5 => changed.regime = crate::MachineRegime::Protected,
            _ => changed.segment_class = crate::SegmentClass::Segmented,
        }
        assert_ne!(key, key_for_model(&ir, 0x1000, changed, &cpu, model));
    }
    #[cfg(debug_assertions)]
    assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        key_for_model(
            &ir,
            0x1000,
            crate::MachineContext {
                generation: crate::CpuGeneration::I286,
                ..context
            },
            &cpu,
            model,
        )
    }))
    .is_err());
}
