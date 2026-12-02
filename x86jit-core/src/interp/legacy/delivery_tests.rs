use super::*;
use crate::{CpuGeneration, LegacyCpuModel, Prot, RegionKind, Vm, VmConfig};

#[test]
fn every_supported_exception_vector_uses_its_gate_width_and_error_code() {
    // I286 PRM §§9.4–9.6 pp. 9-4–10; I386 PRM §§9.6–9.8,
    // Tables 9-6/9-7 pp. 9-20–21: vectors, error codes and frame slots.
    for generation in [CpuGeneration::I286, CpuGeneration::I386] {
        for size in [2u8, 4] {
            if generation == CpuGeneration::I286 && size == 4 {
                continue;
            }
            let mut vm = Vm::new(VmConfig::flat(0x10000));
            vm.map(0, 0x10000, Prot::RWX, RegionKind::Ram).unwrap();
            vm.write_bytes(0x2008, &[0xff, 0xff, 0, 0, 0, 0x9b, 0, 0])
                .unwrap();
            for vector in [0, 1, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 16] {
                let error_code = match vector {
                    8 => Some(0),
                    10..=13 => Some(24),
                    _ => None,
                };
                let mut cpu = CpuState::legacy_real_entry([8, 0, 0, 16, 0, 0]);
                cpu.rip = 0x1000;
                cpu.gpr[RSP] = 0x8000;
                cpu.flags.if_ = true;
                cpu.rflags_system = 0x4100;
                cpu.legacy.cr0 = 1;
                cpu.legacy.segments[SegmentId::Cs as usize].base = 0;
                cpu.legacy.segments[SegmentId::Ss as usize].base = 0;
                cpu.legacy.gdtr.base = 0x2000;
                cpu.legacy.gdtr.limit = 15;
                cpu.legacy.idtr.base = 0x3000;
                cpu.legacy.idtr.limit = 0x7ff;
                let context = legacy::derive_legacy_context(
                    LegacyCpuModel {
                        generation,
                        model_semantics_id: 0,
                    },
                    &cpu,
                )
                .unwrap();
                vm.write_bytes(
                    0x3000 + u64::from(vector) * 8,
                    &[0, 0x18, 8, 0, 0, if size == 4 { 0x8e } else { 0x86 }, 0, 0],
                )
                .unwrap();
                deliver_interrupt::<false, 0>(
                    &mut cpu,
                    &vm.mem,
                    context,
                    legacy::LegacyEvent {
                        vector,
                        saved_ip: 0x1000,
                        software: false,
                        external: true,
                        error_code,
                        fault: !matches!(vector, 1 | 3 | 4),
                    },
                    &mut tasks::SwitchState::default(),
                )
                .unwrap();
                let sp = 0x8000 - u64::from(size) * (3 + u64::from(error_code.is_some()));
                assert_eq!((cpu.cs, cpu.rip, cpu.gpr[RSP]), (8, 0x1800, sp));
                let mut image = [0; 4];
                vm.read_bytes(sp, &mut image[..size as usize]).unwrap();
                assert_eq!(u32::from_le_bytes(image), error_code.unwrap_or(0x1000));
                assert!(!cpu.flags.if_);
                assert_eq!(cpu.rflags_system & 0x14100, 0);
            }
        }
    }
}

#[test]
fn software_gate_dpl_check_precedes_presence_and_external_delivery_bypasses_dpl() {
    // I286 PRM §9.4 Table 9-1 p. 9-6; I386 PRM §17 INT p. 17-70.
    // The public dispatcher restricts CPL to zero. Exercise the gate check
    // directly at CPL 3, where a lower gate DPL is representable.
    for generation in [CpuGeneration::I286, CpuGeneration::I386] {
        let mut vm = Vm::new(VmConfig::flat(0x10000));
        vm.map(0, 0x10000, Prot::RWX, RegionKind::Ram).unwrap();
        let mut cpu = CpuState::legacy_real_entry([3, 0, 0, 3, 0, 0]);
        cpu.rip = 0x1000;
        cpu.legacy.cr0 = 1;
        cpu.legacy.cpl = 3;
        cpu.legacy.idtr.base = 0x3000;
        cpu.legacy.idtr.limit = 0x7ff;
        let context = legacy::derive_legacy_context(
            LegacyCpuModel {
                generation,
                model_semantics_id: 0,
            },
            &cpu,
        )
        .unwrap();
        let event = legacy::LegacyEvent {
            vector: 0x30,
            saved_ip: 0x1002,
            software: true,
            external: false,
            error_code: None,
            fault: false,
        };
        for (attr, software, external, expected, code) in [
            (0xc6, true, false, 13, 0x182),
            (0x46, true, false, 13, 0x182),
            (0x46, false, true, 11, 0x183),
            (0x66, true, false, 11, 0x182),
        ] {
            vm.write_bytes(0x3180, &[0, 0x18, 8, 0, 0, attr, 0, 0])
                .unwrap();
            let exit = deliver_interrupt::<false, 0>(
                &mut cpu,
                &vm.mem,
                context,
                legacy::LegacyEvent {
                    software,
                    external,
                    ..event
                },
                &mut tasks::SwitchState::default(),
            )
            .unwrap_err();
            assert!(matches!(exit, Exit::Exception { vector, .. } if vector == expected));
            assert_eq!(
                exit.fault_metadata().unwrap().error_code(),
                crate::fault::ErrorCode::bits(code, 0xffff)
            );
            assert_eq!(cpu.rip, 0x1000);
        }
    }
}
