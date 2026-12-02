use super::{edge_key, paged_chain_target, STRING_EDGE};
use crate::{CpuModel, Prot, RegionKind, Vm, VmConfig};

#[test]
fn cross_page_edges_require_a_live_permitted_matching_frame() {
    // SDM Vol 3A §§5.6, 5.10.2: cached page rights and translations;
    // A20 is applied by the existing physical-span boundary.
    let mut vm = Vm::new(VmConfig::flat(0x50000));
    vm.set_cpu_model(CpuModel::I80486Dx);
    vm.map(0, 0x50000, Prot::RWX, RegionKind::Ram).unwrap();
    vm.write_bytes(0x1000, &0x2007u32.to_le_bytes()).unwrap();
    vm.write_bytes(0x2018, &0x47003u32.to_le_bytes()).unwrap();
    let mut cpu = vm.new_vcpu().cpu;
    cpu.legacy.cr0 = 0x80000001;
    cpu.legacy.cr3 = 0x1000;
    let paging = crate::vm::legacy::paging::State::default();
    let flags = (1 << 11) | (1 << 12);
    let first = edge_key(flags, 0x1000, 0x1000);
    let target = edge_key(flags, 0x6000, 0x47000);
    let follows = |cpu: &crate::CpuState, target, first| {
        paged_chain_target(
            cpu,
            Some(&paging),
            target,
            first,
            &vm,
            &mut Default::default(),
            true,
        )
    };
    assert!(!follows(&cpu, target, first), "missing fetch entry");
    let wrote = std::cell::Cell::new(false);
    crate::interp::legacy::paging::translate_fetch(
        &mut cpu,
        &vm.mem,
        0x6000,
        &wrote,
        Some(&paging.tlb),
    )
    .unwrap();
    assert!(follows(&cpu, target, first));
    assert!(
        !follows(&cpu, edge_key(flags, 0x6000, 0x46000), first),
        "stale frame"
    );
    assert!(
        !follows(&cpu, edge_key(flags, 0x104000, 0x47000), first),
        "absent page"
    );
    assert!(!follows(&cpu, STRING_EDGE, first));
    assert!(!follows(&cpu, target, first ^ (1 << 12)), "A20 flags");
    assert!(
        !follows(&cpu, target, edge_key(flags, 0x6000, 0x46000)),
        "same page, another frame"
    );
    cpu.legacy.cpl = 3;
    let user = flags | (3 << 9);
    assert!(
        !follows(
            &cpu,
            edge_key(user, 0x6000, 0x47000),
            edge_key(user, 0x1000, 0x1000)
        ),
        "supervisor-only entry at CPL 3"
    );
    cpu.legacy.cpl = 0;
    // A PTE edit alone leaves the cached frame usable; a CR3 change
    // reconciled before entry empties that translation.
    vm.write_bytes(0x2018, &0x46007u32.to_le_bytes()).unwrap();
    assert!(follows(&cpu, target, first));
    cpu.legacy.cr3 = 0x3000;
    paging.tlb.borrow_mut().reconcile(&cpu);
    assert!(!follows(&cpu, target, first), "CR3 flush");
}

#[test]
fn a_data_only_entry_is_not_marked_fetched_by_a_chain_probe() {
    let mut vm = Vm::new(VmConfig::flat(0x50000));
    vm.set_cpu_model(CpuModel::I80486Dx);
    vm.map(0, 0x50000, Prot::RWX, RegionKind::Ram).unwrap();
    vm.write_bytes(0x1000, &0x2007u32.to_le_bytes()).unwrap();
    vm.write_bytes(0x2014, &0x5007u32.to_le_bytes()).unwrap();
    vm.write_bytes(0x2018, &0x47007u32.to_le_bytes()).unwrap();
    vm.write_bytes(0x5000, &[0xa1, 0x00, 0x60, 0x00, 0x00])
        .unwrap();
    let mut cpu = vm.new_vcpu();
    cpu.cpu.rip = 0x5000;
    cpu.cpu.legacy.cr0 = 0x80000001;
    cpu.cpu.legacy.cr3 = 0x1000;
    for (i, segment) in cpu.cpu.legacy.segments.iter_mut().enumerate() {
        segment.base = 0;
        segment.limit = u32::MAX;
        segment.attributes = if i == 0 { 0x409b } else { 0x4093 };
    }
    cpu.run_steps(&vm, 1, crate::StepOptions::default())
        .unwrap();
    let paging = cpu
        .legacy_execution
        .as_ref()
        .unwrap()
        .paging
        .as_deref()
        .unwrap();
    let flags = (1 << 11) | (1 << 12);
    assert!(!paged_chain_target(
        &cpu.cpu,
        Some(paging),
        edge_key(flags, 0x6000, 0x47000),
        edge_key(flags, 0x5000, 0x5000),
        &vm,
        &mut Default::default(),
        true,
    ));
    assert!(
        crate::interp::legacy::paging::fetched_bus(&cpu.cpu, &paging.tlb.borrow(), 0x6000,)
            .is_none()
    );
}
