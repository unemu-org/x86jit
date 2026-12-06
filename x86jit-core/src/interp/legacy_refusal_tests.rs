use super::*;

#[test]
fn cached_and_stepped_walks_refuse_before_scratch_or_bookkeeping() {
    struct NoScratch;
    impl ScratchBuffer for NoScratch {
        fn zeroed(&mut self, _: usize) -> &mut [u64] {
            panic!("legacy IR allocated interpreter scratch")
        }
    }
    let mut mem = Memory::new(crate::MemoryModel::Flat { size: 4096 });
    mem.map(0, 4096, crate::Prot::RWX, crate::RegionKind::Ram)
        .unwrap();
    mem.write_bytes(0, &[0xb8, 0x34, 0x12, 0, 0, 0xf4]).unwrap();
    let mut ir = crate::lift::lift_block(
        &mem,
        crate::lift::FetchAddr::flat(0),
        crate::CpuMode::Long64,
    )
    .unwrap();
    ir.legacy_context = Some(
        crate::derive_legacy_context(
            crate::LegacyCpuModel {
                generation: crate::CpuGeneration::I386,
                model_semantics_id: 1,
            },
            &CpuState::legacy_real_entry([0; 6]),
        )
        .unwrap(),
    );
    let mut cpu = CpuState::default();
    let before = format!("{cpu:?}");
    for consistency in [
        crate::MemConsistency::Fast,
        crate::MemConsistency::AcqRel,
        crate::MemConsistency::FullTso,
    ] {
        let mut info = RetireInfo {
            retired: 17,
            sti_shadow: true,
            ss_shadow: true,
            consistency,
            ..RetireInfo::default()
        };
        let bookkeeping = format!("{info:?}");
        let mut steps = StepContext::new(1);
        for result in [
            interpret_block_fp::<false, true, false>(
                &ir,
                &mut cpu,
                &mem,
                &mut NoScratch,
                &mut info,
            ),
            interpret_block_fp::<true, false, false>(
                &ir,
                &mut cpu,
                &mem,
                &mut NoScratch,
                &mut info,
            ),
            interpret_block_steps::<false, true, false, false>(
                &ir,
                &mut cpu,
                &mem,
                &mut NoScratch,
                &mut info,
                &mut steps,
            ),
            interpret_block_steps::<true, false, true, false>(
                &ir,
                &mut cpu,
                &mem,
                &mut NoScratch,
                &mut info,
                &mut steps,
            ),
        ] {
            assert!(matches!(
                result.into_step(),
                StepResult::Exit(Exit::UnsupportedSystemContext {
                    operation: crate::UnsupportedSystemOperation::LegacyExecution,
                    ..
                })
            ));
        }
        assert_eq!(steps.remaining, 1);
        assert_eq!(format!("{info:?}"), bookkeeping);
        assert_eq!(format!("{cpu:?}"), before);
    }
}
