use super::*;
use crate::{CpuGeneration, LegacyCpuModel, Prot, RegionKind, Vm, VmConfig};

#[test]
fn loadall_outside_privilege_level_zero_faults_before_reading_the_table() {
    // Intel, "Undocumented iAPX 286 Test Instruction", p. 1: in protected
    // mode at a privilege level other than 0, exception 13 with an error
    // code of 0. The test exercises the instruction directly at each
    // CPL. The table lies in a device region, so a read would stop with
    // an MMIO exit instead.
    let mut vm = Vm::new(VmConfig::flat(0x10000));
    vm.map(0, 0x10000, Prot::RWX, RegionKind::Trap).unwrap();
    for cpl in 0..=3u8 {
        let mut cpu = CpuState::legacy_real_entry([u16::from(cpl), 0, 0, u16::from(cpl), 0, 0]);
        cpu.rip = 0x1000;
        cpu.legacy.cr0 = 1;
        cpu.legacy.cpl = cpl;
        let context = legacy::derive_legacy_context(
            LegacyCpuModel {
                generation: CpuGeneration::I286,
                model_semantics_id: 0,
            },
            &cpu,
        )
        .unwrap();
        let ir = crate::lift::legacy::instruction(b"\x0f\x05", 0x1000, context).unwrap();
        let before = format!("{cpu:?}");
        let exit = execute::<false, 0, false>(
            &ir,
            &mut cpu,
            &vm.mem,
            &mut Vec::new(),
            &mut tasks::SwitchState::default(),
        )
        .err()
        .unwrap();
        if cpl == 0 {
            assert!(
                matches!(
                    exit,
                    Exit::MmioRead {
                        addr: 0x800,
                        size: 2,
                        ..
                    }
                ),
                "{exit:?}"
            );
        } else {
            assert!(
                matches!(exit, Exit::Exception { vector: 13, .. }),
                "{exit:?}"
            );
            assert_eq!(
                exit.fault_metadata().unwrap().error_code(),
                crate::fault::ErrorCode::bits(0, 0xffff)
            );
            assert_eq!(format!("{cpu:?}"), before);
        }
    }
}
