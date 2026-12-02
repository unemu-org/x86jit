use super::*;
use crate::{CpuGeneration, Prot, RegionKind, Vm, VmConfig};

fn image(base: u16, attr: u8) -> u64 {
    u64::from_le_bytes([0xff, 0xff, base as u8, (base >> 8) as u8, 0, attr, 0, 0])
}

#[test]
fn ltr_cas_preserves_competing_descriptor_edits_and_reloads_the_cache() {
    // SDM Vol 2A §3.3 LTR p. 3-576; 386 PRM §7.6.1 p. 7-10:
    // the busy update is locked. Inject an edit after the descriptor read
    // and before CAS; both the competing base/DPL and busy bit must survive.
    for generation in [CpuGeneration::I286, CpuGeneration::I386] {
        let mut vm = Vm::new(VmConfig::flat(0x10000));
        vm.map(0, 0x10000, Prot::RWX, RegionKind::Ram).unwrap();
        vm.mem.write(0x2008, image(0x4000, 0x81), 8).unwrap();
        let mut cpu = CpuState::default();
        cpu.legacy.gdtr.base = 0x102000;
        cpu.legacy.gdtr.limit = 15;
        cpu.legacy.a20_enabled = 0;
        DESCRIPTOR_UPDATE.with(|update| update.set(Some((0x2008, image(0x5000, 0xa1)))));
        load_system_segment(
            &mut cpu,
            &LegacyAccess::<false, 0>::new(&vm.mem, legacy::physical_mask(generation)),
            SystemRegister::Tr,
            8,
            1 << 1,
            generation,
        )
        .unwrap();
        assert_eq!(vm.mem.read(0x2008, 8).unwrap(), image(0x5000, 0xa3));
        assert_eq!(cpu.legacy.tr.cache.base, 0x5000);
        assert_eq!(cpu.legacy.tr.cache.attributes, 0xa3);
        DESCRIPTOR_UPDATE.with(|update| assert!(update.get().is_none()));
    }
}

#[test]
fn ltr_cas_failure_rechecks_type_and_presence_without_installing_tr() {
    // SDM Vol 2A §3.3 LTR pp. 3-576–577: a busy or wrong-type
    // descriptor faults with #GP(selector); an absent TSS with #NP(selector).
    for generation in [CpuGeneration::I286, CpuGeneration::I386] {
        for (attr, vector) in [(0x83, 13), (0x82, 13), (0x91, 13), (0x01, 11)] {
            let mut vm = Vm::new(VmConfig::flat(0x10000));
            vm.map(0, 0x10000, Prot::RWX, RegionKind::Ram).unwrap();
            vm.mem.write(0x2008, image(0x4000, 0x81), 8).unwrap();
            let mut cpu = CpuState::default();
            cpu.legacy.cr0 = 1;
            cpu.legacy.gdtr.base = 0x2000;
            cpu.legacy.gdtr.limit = 15;
            let before = cpu.legacy.tr;
            DESCRIPTOR_UPDATE.with(|update| update.set(Some((0x2008, image(0x5000, attr)))));
            let exit = load_system_segment(
                &mut cpu,
                &LegacyAccess::<false, 0>::new(&vm.mem, legacy::physical_mask(generation)),
                SystemRegister::Tr,
                11,
                1 << 1,
                generation,
            )
            .unwrap_err();
            assert!(matches!(exit, Exit::Exception { vector: actual, .. } if actual == vector));
            assert_eq!(
                exit.fault_metadata().unwrap().error_code(),
                crate::fault::ErrorCode::bits(8, 0xffff)
            );
            assert_eq!(cpu.legacy.tr, before);
            assert_eq!(vm.mem.read(0x2008, 8).unwrap(), image(0x5000, attr));
        }
    }
}

#[test]
fn accessed_cas_preserves_competing_gdt_and_ldt_edits_through_a20() {
    // SDM Vol 3A §§3.4.5.1, 11.1.2.1 p. 11-3: setting A follows
    // LOCK semantics. Inject a DPL/base edit in the read/write window.
    for generation in [CpuGeneration::I286, CpuGeneration::I386] {
        for ldt in [false, true] {
            let mut vm = Vm::new(VmConfig::flat(0x10000));
            vm.map(0, 0x10000, Prot::RWX, RegionKind::Ram).unwrap();
            vm.mem.write(0x2008, image(0x4000, 0x92), 8).unwrap();
            let mut cpu = CpuState::default();
            cpu.legacy.cr0 = 1;
            cpu.legacy.a20_enabled = 0;
            cpu.legacy.gdtr.base = 0x102000;
            cpu.legacy.gdtr.limit = 15;
            cpu.legacy.ldtr.selector = 16;
            cpu.legacy.ldtr.cache.base = 0x102000;
            cpu.legacy.ldtr.cache.limit = 15;
            cpu.legacy.ldtr.cache.unusable = 0;
            DESCRIPTOR_UPDATE.with(|update| update.set(Some((0x2008, image(0x5000, 0xb2)))));
            load_segment(
                &mut cpu,
                &LegacyAccess::<false, 0>::new(&vm.mem, legacy::physical_mask(generation)),
                SegmentId::Ds,
                if ldt { 12 } else { 8 },
                generation,
            )
            .unwrap();
            assert_eq!(vm.mem.read(0x2008, 8).unwrap(), image(0x5000, 0xb3));
            assert_eq!(
                cpu.legacy.segments[SegmentId::Ds as usize].attributes & 1,
                1
            );
            DESCRIPTOR_UPDATE.with(|update| assert!(update.get().is_none()));
        }
    }
}
