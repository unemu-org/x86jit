use super::*;

#[test]
fn a_completed_paged_load_rederives_class_and_advances_observation_stamps() {
    let mut vm = Vm::new(VmConfig::flat(0x10000));
    vm.set_cpu_model(crate::CpuModel::I80386);
    let mut cpu = vm.new_vcpu();
    cpu.cpu.legacy.cr0 = 0x80000001;
    cpu.cpu.legacy.a20_enabled = 1;
    for (i, cache) in cpu.cpu.legacy.segments.iter_mut().enumerate() {
        cache.limit = u32::MAX;
        cache.attributes = if i == 0 { 0x409b } else { 0x4093 };
    }
    cpu.cpu.legacy.segments[1].limit = 0xffff;
    cpu.legacy_execution = Some(Box::new(Execution::new()));
    let context = cpu.reselect_paged_context().unwrap();
    assert_eq!(context.segment_class, crate::SegmentClass::Segmented);
    let before = cpu.legacy_execution.as_ref().unwrap();
    let (id, epoch, serial, slot) = (
        before.context_id,
        before.context_epoch,
        before.recent.selection,
        before.recent.paged_current,
    );
    cpu.cpu.legacy.segments[1].base = 0x100;
    cpu.legacy_execution
        .as_mut()
        .unwrap()
        .paging
        .as_mut()
        .unwrap()
        .tlb
        .get_mut()
        .segments
        .refresh(&cpu.cpu);
    assert!(cpu.unchanged_paged_load_context(context));
    let after = cpu.legacy_execution.as_ref().unwrap();
    assert_eq!(after.context_id, id);
    assert_eq!(after.context_epoch, epoch + 1);
    assert_ne!(after.recent.selection, serial);
    assert_eq!(after.recent.paged_current, slot);
    // An A20 change is no class input, but the identity names the line.
    cpu.set_a20_enabled(false);
    assert!(!cpu.unchanged_paged_load_context(context));
    cpu.set_a20_enabled(true);
    assert!(!cpu.unchanged_paged_load_context(context));
    assert_eq!(cpu.reselect_paged_context().unwrap(), context);
    assert!(cpu.unchanged_paged_load_context(context));
    cpu.cpu.legacy.segments[1].base = 0;
    cpu.cpu.legacy.segments[1].limit = u32::MAX;
    cpu.legacy_execution
        .as_mut()
        .unwrap()
        .paging
        .as_mut()
        .unwrap()
        .tlb
        .get_mut()
        .segments
        .refresh(&cpu.cpu);
    assert!(!cpu.unchanged_paged_load_context(context));
    let flat = cpu.reselect_paged_context().unwrap();
    assert_eq!(flat.segment_class, crate::SegmentClass::Flat32);
    cpu.cpu.legacy.segments[1].attributes ^= 0x4000;
    cpu.legacy_execution
        .as_mut()
        .unwrap()
        .paging
        .as_mut()
        .unwrap()
        .tlb
        .get_mut()
        .segments
        .refresh(&cpu.cpu);
    assert!(!cpu.unchanged_paged_load_context(flat));
}
