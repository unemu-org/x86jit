//! Entry admission remains subordinate to the proof and executable lifetime
//! (decision-27). These witnesses warm the memo before changing its inputs.
use super::machine_j1_lockstep::{machine, same, same_memory, Setup, Subject, SPANS};
use x86jit_core::{CpuModel, MachineJitMode, Prot, RegionKind, StepOptions, StepStop, Vcpu, Vm};
use x86jit_cranelift::JitBackend;

// Four instructions, a memory read/write, and a linked back edge. Force a
// dispatcher turn between units so every repetition consults entry admission.
const CODE: [u8; 7] = [0x8b, 0x1e, 0x43, 0x89, 0x1e, 0xeb, 0xf9];

fn pair(mode: MachineJitMode) -> (Vm, Vcpu) {
    let (vm, mut cpu) = machine(
        JitBackend::new(),
        CpuModel::I80486Dx,
        &CODE,
        Subject::Mode(mode),
        Setup {
            chain_off: true,
            ..Setup::default()
        },
        11,
    );
    cpu.cpu.gpr[6] = 0x106000;
    vm.write_bytes(0x6000, &100u32.to_le_bytes()).unwrap();
    vm.write_bytes(0x106000, &200u32.to_le_bytes()).unwrap();
    // This cache selects the existing Segmented class without changing the
    // loop's operands; changing DS below then exercises live operand checks.
    cpu.cpu.legacy.segments[2].base = 0x100;
    (vm, cpu)
}

fn step(vm: &Vm, cpu: &mut Vcpu, reference: &Vm, other: &mut Vcpu, budget: u64) {
    let a = cpu.run_steps(vm, budget, StepOptions::default()).unwrap();
    let b = other
        .run_steps(reference, budget, StepOptions::default())
        .unwrap();
    assert_eq!(a.steps(), b.steps());
    assert_eq!(format!("{:?}", a.stop()), format!("{:?}", b.stop()));
    same(cpu, other, "entry admission");
    same_memory(vm, reference, &SPANS, "entry admission");
}

#[derive(Clone, Copy)]
enum Change {
    Store,
    Remap,
    Cpl,
    Segment,
    A20,
    Paging,
    Flush,
    Demotion,
}

fn witness(change: Change) {
    let (mut vm, mut cpu) = pair(MachineJitMode::Forced);
    let (mut reference, mut other) = pair(MachineJitMode::Off);
    for _ in 0..3 {
        step(&vm, &mut cpu, &reference, &mut other, 16);
    }
    let warm = cpu.machine_jit_counters_for_test();
    assert!(warm.entries > 0);
    for (target, c) in [(&mut vm, &mut cpu), (&mut reference, &mut other)] {
        match change {
            Change::Store | Change::Demotion => target.write_bytes(0x1002, &[0x4b]).unwrap(),
            Change::Remap => {
                target.unmap(0, 0x9000).unwrap();
                target.map(0, 0x9000, Prot::RWX, RegionKind::Ram).unwrap();
                let mut changed = CODE;
                changed[2] = 0x4b;
                target.write_bytes(0x1000, &changed).unwrap();
            }
            Change::Cpl => c.cpu.legacy.cpl = 1,
            Change::Segment => c.cpu.legacy.segments[1].limit = 0x100,
            Change::A20 => c.set_a20_enabled(false),
            Change::Paging => {
                super::machine_j1_lockstep::paging_fixture(target);
                target
                    .write_bytes(0x4000 + 4 * 0x106, &0x6007u32.to_le_bytes())
                    .unwrap();
                c.cpu.legacy.cr3 = 0x3000;
                c.cpu.legacy.cr0 |= 1 << 31;
            }
            Change::Flush => {
                unsafe {
                    // SAFETY: the witness flushes entries before another run and holds no live links.
                    target.test_support_cache()
                }
                .invalidate_overlapping(0, u64::MAX, || {});
            }
        }
    }
    // Each small budget probes the cached unit's exact entry boundary too.
    for budget in [0, 1, 3, 4, 5, 16, 0, 4] {
        step(&vm, &mut cpu, &reference, &mut other, budget);
    }
    if matches!(change, Change::Cpl) {
        assert_eq!(cpu.machine_jit_counters_for_test().entries, warm.entries);
    }
    if matches!(change, Change::Flush) {
        assert!(cpu.machine_jit_counters_for_test().compiled > warm.compiled);
    }
    if matches!(change, Change::Demotion) {
        for byte in [0x40, 0x42, 0x41, 0x45] {
            for target in [&vm, &reference] {
                target.write_bytes(0x1002, &[byte]).unwrap();
            }
            step(&vm, &mut cpu, &reference, &mut other, 16);
        }
        assert!(cpu.machine_jit_counters_for_test().no_unit[3] > 0);
    }
}

macro_rules! witnesses {
    ($($name:ident => $change:ident),* $(,)?) => {$ (
        #[test]
        fn $name() { witness(Change::$change); }
    )*};
}
// Engine-behaviour witnesses. The memoized answer depends on the block's IR
// only, so most mutations of the memo are equivalent; the demotion, CPL,
// budget and paging-reconcile mutations are killed here.
witnesses! {
    source_store => Store,
    source_remap => Remap,
    live_cpl => Cpl,
    live_segment => Segment,
    live_a20 => A20,
    live_paging => Paging,
    retired_flush => Flush,
    demoted_page => Demotion,
}

#[test]
fn model_identity() {
    // Kills sharing an admitted unit across distinct lowering identities.
    super::machine_j1_lockstep::with_model_identity(0x113, || witness(Change::Flush));
    let (vm, mut cpu) = pair(MachineJitMode::Forced);
    let (reference, mut other) = pair(MachineJitMode::Off);
    step(&vm, &mut cpu, &reference, &mut other, 16);
    let (_origin, mut changed) =
        super::machine_j1_lockstep::with_model_identity(0x113, || pair(MachineJitMode::Forced));
    let (_origin, mut changed_reference) =
        super::machine_j1_lockstep::with_model_identity(0x113, || pair(MachineJitMode::Off));
    assert_ne!(cpu.legacy_cpu_model(), changed.legacy_cpu_model());
    // Separate memory effects from the already-warmed program's writes.
    changed.cpu = cpu.cpu.clone();
    changed_reference.cpu = other.cpu.clone();
    step(&vm, &mut changed, &reference, &mut changed_reference, 16);
    assert!(changed.machine_jit_counters_for_test().compiled > 0);
    assert!(matches!(
        changed
            .run_steps(&vm, 0, StepOptions::default())
            .unwrap()
            .stop(),
        StepStop::Exit(x86jit_core::Exit::BudgetExhausted)
    ));
}
