//! SDM Vol 2B §4.3 RDRAND/RDSEED, Protected/Real-Address Mode Exceptions:
//! hidden instructions raise #UD. Historical model decode sets also exclude them.
#[path = "../support/descriptor_fixture.rs"]
#[allow(dead_code)]
mod fixture;
use std::sync::{
    atomic::{AtomicU64, Ordering},
    Arc,
};
use x86jit_core::{
    CpuModel, CpuSource, ExceptionDelivery, Exit, Feature, GuestCpuFeatures, MachineJitMode, Prot,
    RandomKind, RegionKind, SegmentCache, StepOptions, StepStop, TscSample, Vm, VmConfig,
};
use x86jit_cranelift::JitBackend;

#[derive(Debug, Default)]
struct Source(AtomicU64);
impl CpuSource for Source {
    fn read_tsc(&self, _: u64) -> TscSample {
        unreachable!()
    }
    fn read_random(&self, _: u64, _: RandomKind, _: u8) -> Option<u64> {
        self.0.fetch_add(1, Ordering::SeqCst);
        Some(42)
    }
}

#[test]
fn legacy_models_reject_random_without_sampling_or_committing() {
    // 286/386/486 model instruction sets exclude both encodings, irrespective of
    // an embedder's application feature projection. 8086-family 0F aliases retain
    // their historical decode policy (SDM Vol 3B §25.15).
    for model in [
        CpuModel::I80286,
        CpuModel::I80386,
        CpuModel::I80486Dx,
        CpuModel::I80486DxCpuid,
    ] {
        for jit in [MachineJitMode::Off, MachineJitMode::Forced] {
            for protected in [false, true] {
                for opcode in [0xf0, 0xf8] {
                    for wide in [false, true] {
                        if wide && model == CpuModel::I80286 {
                            continue;
                        }
                        let mut bytes = vec![];
                        if wide {
                            bytes.push(0x66);
                        }
                        bytes.extend([0x0f, 0xc7, opcode]);
                        for advertised in [false, true] {
                            let mut vm = Vm::with_backend(
                                VmConfig::flat(0x10000),
                                Box::new(JitBackend::new()),
                            );
                            vm.set_cpu_model(model);
                            if advertised {
                                vm.set_guest_cpu_features(
                                    GuestCpuFeatures::default()
                                        .with(Feature::Rdrand)
                                        .with(Feature::Rdseed),
                                );
                            }
                            vm.set_exception_delivery(ExceptionDelivery::Outward);
                            vm.set_machine_jit_for_test(jit);
                            let source = Arc::new(Source::default());
                            vm.set_cpu_source(Some(source.clone()));
                            vm.map(0, 0x10000, Prot::RWX, RegionKind::Ram).unwrap();
                            vm.write_bytes(0x1000, &bytes).unwrap();
                            let mut cpu = vm.new_vcpu();
                            cpu.cpu.rip = 0x1000;
                            cpu.cpu.legacy.cr0 = if protected { 1 } else { 0 };
                            cpu.cpu.cs = if protected { 8 } else { 0 };
                            cpu.cpu.legacy.segments[0] = SegmentCache {
                                limit: 0xffff,
                                attributes: 0x9b,
                                ..Default::default()
                            };
                            cpu.cpu.gpr[0] = 0x1234_5678_9abc_def0;
                            cpu.cpu.flags.cf = true;
                            cpu.cpu.flags.of = true;
                            for _ in 0..2 {
                                let before = format!("{:?}", cpu.cpu);
                                let result = cpu.run_steps(&vm, 1, StepOptions::default()).unwrap();
                                assert_eq!(result.steps(), 0);
                                let StepStop::Exit(
                                    exit @ Exit::Exception {
                                        vector: 6,
                                        addr: 0x1000,
                                        ..
                                    },
                                ) = result.stop()
                                else {
                                    panic!("{model:?}/{jit:?}: {:?}", result.stop());
                                };
                                assert_eq!(exit.fault_metadata().unwrap().saved_rip(), 0x1000);
                                assert_eq!(format!("{:?}", cpu.cpu), before);
                                assert_eq!(source.0.load(Ordering::SeqCst), 0);
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn legacy_cpuid_model_hides_both_random_bits() {
    // Embedded Intel486 DM §§D.2–D.3: the model's CPUID projection is FPU-only.
    // SDM Vol 2B §4.3 RDRAND/RDSEED: feature positions ECX[30] / EBX[18].
    for leaf in [1, 7] {
        let (vm, mut cpu) = fixture::setup(CpuModel::I80486DxCpuid, &[0x0f, 0xa2]);
        // Application features do not change a historical model's CPUID.
        cpu.cpu.features = GuestCpuFeatures::default()
            .with(Feature::Rdrand)
            .with(Feature::Rdseed);
        cpu.cpu.gpr[0] = leaf;
        cpu.cpu.gpr[1] = 0;
        fixture::steps(&mut cpu, &vm, 1);
        assert_eq!(cpu.cpu.gpr[1] & (1 << 30), 0);
        assert_eq!(cpu.cpu.gpr[3] & (1 << 18), 0);
    }
}
