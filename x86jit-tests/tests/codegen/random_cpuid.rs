//! SDM Vol 2B §4.3 RDRAND/RDSEED, Protected/Real/Compatibility/64-Bit Mode
//! Exceptions: #UD when CPUID.01H:ECX[30] / CPUID.07H.00H:EBX[18] is zero.
//! SDM Vol 3A §7.5: faults preserve the faulting instruction's input state.
use std::sync::{Arc, Mutex};
use x86jit_core::fault::{ErrorCode, FaultCause, FaultClass, FaultOrigin, Knowledge};
use x86jit_core::{
    Backend, CachedBlock, CpuMode, CpuSource, CpuidLeaf, CpuidOutOfRange, CpuidOverride,
    CpuidRegisters as R, CpuidTable, Exit, Feature, Flags, GuestCpuFeatures, InterpreterBackend,
    Prot, RandomKind, Reg, RegionKind, TscSample, Vm, VmConfig,
};
use x86jit_cranelift::JitBackend;

const ENTRY: u64 = 0x1000;
const SAMPLE: u64 = 0xfedc_ba98_7654_3210;
const INITIAL: u64 = 0x1234_5678_9abc_def0;
const STATUS: u64 = 0x8d5;

#[derive(Debug)]
struct Source {
    sample: Option<u64>,
    calls: Mutex<Vec<(u64, RandomKind, u8)>>,
}
impl Source {
    fn new(sample: Option<u64>) -> Arc<Self> {
        Arc::new(Self {
            sample,
            calls: Mutex::default(),
        })
    }
}
impl CpuSource for Source {
    fn read_tsc(&self, _: u64) -> TscSample {
        unreachable!()
    }
    fn read_random(&self, id: u64, kind: RandomKind, size: u8) -> Option<u64> {
        self.calls.lock().unwrap().push((id, kind, size));
        self.sample
    }
}

#[derive(Clone, Copy, Debug)]
enum Tier {
    Interpreter,
    Eager,
    Cold,
}
const TIERS: [Tier; 3] = [Tier::Interpreter, Tier::Eager, Tier::Cold];
const KINDS: [RandomKind; 2] = [RandomKind::Rdrand, RandomKind::Rdseed];
fn features() -> GuestCpuFeatures {
    GuestCpuFeatures::default()
        .with(Feature::Rdrand)
        .with(Feature::Rdseed)
}
fn feature(kind: RandomKind) -> Feature {
    match kind {
        RandomKind::Rdrand => Feature::Rdrand,
        RandomKind::Rdseed => Feature::Rdseed,
    }
}
fn vm(tier: Tier, bytes: &[u8]) -> Vm {
    let backend: Box<dyn Backend> = match tier {
        Tier::Interpreter => Box::new(InterpreterBackend),
        _ => Box::new(JitBackend::new()),
    };
    let mut vm = Vm::with_backend(VmConfig::flat(0x3000), backend);
    if matches!(tier, Tier::Cold) {
        vm.set_tier_up_after(Some(u32::MAX));
    }
    vm.map(ENTRY, 0x1000, Prot::RX, RegionKind::Ram).unwrap();
    vm.write_bytes(ENTRY, bytes).unwrap();
    vm.set_guest_cpu_features(features());
    vm
}
fn assert_tier(vm: &Vm, tier: Tier) {
    let stats = vm.cache_stats();
    assert_eq!(stats.misses, 1, "{tier:?}: must reuse cached code/IR");
    match tier {
        Tier::Eager => assert!(stats.compiled_entries > 0),
        _ => {
            assert_eq!(stats.compiled_entries, 0);
            assert!(stats.interpreted_entries > 0);
        }
    }
}
fn instruction(kind: RandomKind, size: u8) -> Vec<u8> {
    // Include a prefix for every width: the fault must name its first byte.
    let mut bytes = vec![match size {
        2 => 0x66,
        4 => 0x2e,
        8 => 0x48,
        _ => unreachable!(),
    }];
    bytes.extend([
        0x0f,
        0xc7,
        match kind {
            RandomKind::Rdrand => 0xf0,
            RandomKind::Rdseed => 0xf8,
        },
    ]);
    bytes
}
fn table(advertised: GuestCpuFeatures) -> CpuidTable {
    let mut table = CpuidTable::new(CpuidOutOfRange::Fixed(R::ZERO));
    for leaf in [0, 1, 7] {
        table
            .leaves
            .insert(leaf, CpuidLeaf::Constant(advertised.cpuid(leaf, 0)));
    }
    table
}
fn check_ud(exit: &Exit, rip: u64) {
    assert!(
        matches!(exit, Exit::Exception { addr, vector: 6, .. } if *addr == rip),
        "{exit:?}"
    );
    let m = exit.fault_metadata().expect("normal exception metadata");
    assert_eq!(
        m.origin(),
        FaultOrigin::GuestException(FaultCause::InvalidOpcode)
    );
    assert_eq!(m.class(), FaultClass::Fault);
    assert_eq!(m.vector(), Knowledge::Known(6));
    assert_eq!(m.error_code(), ErrorCode::NoCode);
    assert_eq!(m.saved_rip(), rip);
    assert_eq!(m.instruction_rip(), Knowledge::Known(rip));
}
fn flags() -> Flags {
    let mut flags = Flags::default();
    flags.set_flags16(0xed7);
    flags
}

#[test]
fn hidden_random_faults_atomically_inside_blocks_on_every_tier() {
    for kind in KINDS {
        for size in [2, 4, 8] {
            for tier in TIERS {
                for use_table in [false, true] {
                    let mut bytes = vec![0x48, 0x01, 0xdb]; // add rbx,rbx
                    bytes.extend(instruction(kind, size));
                    // A later, advertised instruction must not sample either.
                    bytes.extend(instruction(
                        if kind == RandomKind::Rdrand {
                            RandomKind::Rdseed
                        } else {
                            RandomKind::Rdrand
                        },
                        8,
                    ));
                    bytes.extend([0x45, 0x31, 0xc0, 0xf4]); // xor r8d,r8d; hlt
                    let mut vm = vm(tier, &bytes);
                    let mut ir = x86jit_core::lift::lift_block(
                        vm.memory(),
                        x86jit_core::lift::FetchAddr::flat(ENTRY),
                        CpuMode::Long64,
                    )
                    .unwrap();
                    x86jit_core::lift::elide_dead_flags(&mut ir.ops);
                    assert!(
                        ir.ops.iter().any(|op| matches!(op,
                            x86jit_core::IrOp::Add { set_flags, .. } if set_flags.is_none()
                        )),
                        "the JIT must recover pending ADD flags on #UD"
                    );
                    let hidden = features().without(feature(kind));
                    if use_table {
                        vm.set_cpuid_table(Some(table(hidden)));
                    } else {
                        vm.set_guest_cpu_features(hidden);
                    }
                    let source = Source::new(Some(SAMPLE));
                    vm.set_cpu_source(Some(source.clone()));
                    let mut cpu = vm.new_vcpu();
                    for _ in 0..2 {
                        // eager first entry, then cached JIT
                        cpu.cpu.rip = ENTRY;
                        cpu.set_reg(Reg::Rax, INITIAL);
                        cpu.set_reg(Reg::Rbx, 0x8000_0000_0000_0000);
                        cpu.set_reg(Reg::R8, INITIAL);
                        cpu.set_flags(flags());
                        let random_state = cpu.cpu.random_state;
                        let exit = cpu.run(&vm, Some(20));
                        check_ud(&exit, ENTRY + 3);
                        assert_eq!(cpu.cpu.rip, ENTRY + 3);
                        assert_eq!(cpu.reg(Reg::Rax), INITIAL, "{tier:?}/{kind:?}/{size}");
                        assert_eq!(cpu.reg(Reg::Rbx), 0); // earlier ADD retired
                        assert_eq!(cpu.reg(Reg::R8), INITIAL); // later XOR did not
                                                               // SDM Vol 2A §3.3 ADD: this sum sets CF/PF/ZF/OF.
                        assert_eq!(cpu.flags().to_rflags() & STATUS, 0x845);
                        assert_eq!(u64::from(cpu.flags().to_flags16()) & 0x600, 0x600);
                        assert_eq!(cpu.cpu.random_state, random_state);
                        assert!(source.calls.lock().unwrap().is_empty());
                    }
                    assert_tier(&vm, tier);
                }
            }
        }
    }
}

#[test]
fn advertised_random_samples_and_failures_keep_all_width_semantics() {
    // SDM Vol 2B §4.3 RDRAND/RDSEED, Operation/Flags Affected;
    // Vol 1 §3.4.1.1: AX preserves upper bits, EAX zero-extends.
    for kind in KINDS {
        for size in [2, 4, 8] {
            for tier in TIERS {
                for sample in [None, Some(0), Some(SAMPLE)] {
                    let mut bytes = instruction(kind, size);
                    bytes.push(0xf4);
                    let mut vm = vm(tier, &bytes);
                    // The table, rather than the empty feature projection, advertises.
                    vm.set_guest_cpu_features(GuestCpuFeatures::empty());
                    vm.set_cpuid_table(Some(table(features())));
                    let source = Source::new(sample);
                    vm.set_cpu_source(Some(source.clone()));
                    let mut cpu = vm.new_vcpu();
                    for n in 1..=2 {
                        cpu.cpu.rip = ENTRY;
                        cpu.set_reg(Reg::Rax, INITIAL);
                        cpu.set_flags(flags());
                        assert!(matches!(cpu.run(&vm, Some(20)), Exit::Hlt));
                        let value = sample.unwrap_or(0);
                        let expected = match size {
                            2 => (INITIAL & !0xffff) | (value & 0xffff),
                            4 => value & 0xffff_ffff,
                            _ => value,
                        };
                        assert_eq!(cpu.reg(Reg::Rax), expected);
                        assert_eq!(
                            cpu.flags().to_rflags() & STATUS,
                            u64::from(sample.is_some())
                        );
                        assert_eq!(u64::from(cpu.flags().to_flags16()) & 0x600, 0x600);
                        assert_eq!(
                            *source.calls.lock().unwrap(),
                            vec![(cpu.cpu.source_id, kind, size); n]
                        );
                    }
                    assert_tier(&vm, tier);
                }
            }
        }
    }
}

#[test]
fn cached_random_follows_live_features_tables_and_overrides_per_vcpu() {
    for kind in KINDS {
        for tier in TIERS {
            for description in 0..3 {
                let mut bytes = instruction(kind, 4);
                bytes.push(0xf4);
                let mut vm = vm(tier, &bytes);
                let source = Source::new(Some(SAMPLE));
                vm.set_cpu_source(Some(source.clone()));
                let mut cpu = vm.new_vcpu();
                let mut other = vm.new_vcpu();
                let mut calls = 0;
                for advertised in [false, true, true, false, true] {
                    let selected = if advertised {
                        features()
                    } else {
                        features().without(feature(kind))
                    };
                    match description {
                        0 => cpu.cpu.features = selected,
                        1 => cpu.cpu.cpuid_table = Some(Arc::new(table(selected))),
                        _ => {
                            let (leaf, mask) = match kind {
                                RandomKind::Rdrand => (1, R::new(0, 0, 1 << 30, 0)),
                                RandomKind::Rdseed => (7, R::new(0, 1 << 18, 0, 0)),
                            };
                            cpu.cpu.cpuid_overrides.leaves.insert(
                                (leaf, 0),
                                CpuidOverride {
                                    mask,
                                    value: if advertised { mask } else { R::ZERO },
                                },
                            );
                        }
                    }
                    cpu.cpu.rip = ENTRY;
                    cpu.set_reg(Reg::Rax, INITIAL);
                    cpu.set_flags(flags());
                    let exit = cpu.run(&vm, Some(20));
                    if advertised {
                        assert!(matches!(exit, Exit::Hlt));
                        assert_eq!(cpu.reg(Reg::Rax), SAMPLE & 0xffff_ffff);
                        calls += 1;
                    } else {
                        check_ud(&exit, ENTRY);
                        assert_eq!(cpu.reg(Reg::Rax), INITIAL);
                        assert_eq!(cpu.flags(), flags());
                    }
                    assert_eq!(source.calls.lock().unwrap().len(), calls);
                    // Another vCPU uses the same translation with its own CPUID.
                    other.cpu.rip = ENTRY;
                    assert!(matches!(other.run(&vm, Some(20)), Exit::Hlt));
                    calls += 1;
                    assert_eq!(source.calls.lock().unwrap().len(), calls);
                }
                assert_tier(&vm, tier);
            }
        }
    }
}

#[test]
fn hidden_random_preserves_the_no_source_fallback_stream() {
    for kind in KINDS {
        for tier in TIERS {
            let mut bytes = instruction(kind, 8);
            bytes.push(0xf4);
            let mut vm = vm(tier, &bytes);
            vm.set_guest_cpu_features(features().without(feature(kind)));
            let mut cpu = vm.new_vcpu();
            cpu.cpu.rip = ENTRY;
            let initial = cpu.cpu.random_state;
            check_ud(&cpu.run(&vm, Some(20)), ENTRY);
            assert_eq!(cpu.cpu.random_state, initial);
            cpu.cpu.features = features();
            for sample in [0xff1c_1522_4c36_be38, 0x44a7_2703_e495_37d9] {
                cpu.cpu.rip = ENTRY;
                assert!(matches!(cpu.run(&vm, Some(20)), Exit::Hlt));
                assert_eq!(cpu.reg(Reg::Rax), sample);
                assert_eq!(cpu.flags().to_rflags() & STATUS, 1);
            }
            assert_tier(&vm, tier);
        }
    }
}

#[test]
fn lifting_and_compiling_random_never_samples_the_source() {
    for kind in KINDS {
        let mut bytes = instruction(kind, 8);
        bytes.push(0xf4);
        let mut vm = vm(Tier::Eager, &bytes);
        let source = Source::new(Some(SAMPLE));
        vm.set_cpu_source(Some(source.clone()));
        let _cpu = vm.new_vcpu();
        let ir = x86jit_core::lift::lift_block(
            vm.memory(),
            x86jit_core::lift::FetchAddr::flat(ENTRY),
            CpuMode::Long64,
        )
        .unwrap();
        assert!(source.calls.lock().unwrap().is_empty());
        let compiled = vm.backend().materialize(&ir, vm.consistency, None, 0);
        assert!(matches!(compiled, CachedBlock::Compiled { .. }));
        assert!(source.calls.lock().unwrap().is_empty());
    }
}
