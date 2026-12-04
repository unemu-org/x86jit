//! Seeded Machine interpreter/JIT lockstep at every embedder boundary: one
//! generated guest runs with no compiled unit and every interpreter cache off
//! (`Vm::set_reference_mode_for_test`) and, with the same embedder steps,
//! Forced, Delayed, on the background tier and (where the mode has units: class 1)
//! Scripted. After every call the exit, the steps, both CPU
//! states, the RAM, the retired counts and the device accesses with their
//! positions must be equal.
//!
//! Replay: X86JIT_MACHINE_RANDOM_START=<seed> X86JIT_MACHINE_RANDOM_SEEDS=1.
//! Long run: X86JIT_MACHINE_RANDOM_SEEDS=<count>. Both run the seeds of `KNOWN`.
//! X86JIT_MACHINE_RANDOM_MINIMIZE=1 prints a reduced sequence per failing seed.
#[path = "machine_random/generator.rs"]
mod generator;
use super::machine_j1_lockstep::live;
use generator::{make, Dev, Guest, Subject, R, SPANS};
use std::panic::{catch_unwind, AssertUnwindSafe};
use x86jit_core::*;

const CALLS: usize = 40;
/// The seeds of each class without the environment variables: the first one and
/// their number. Short, and above the floors of `campaign`.
const DEFAULT_SEEDS: [(u64, u64); 3] = [(0, 4), (6, 5), (6, 6)];
/// (class, seed) of the known failures, skipped by the default run: all that the
/// first 5,000 seeds of each class gave. The divergences are Forced alone and end
/// with chains off; the assertions fail only with debug assertions on. Remove an
/// entry when its defect is fixed.
const KNOWN: &[(u8, u64)] = &[
    // Assertion, in the interpreted run: a stamped field changed at an unchanged
    // selection serial.
    (2, 2),
    // Assertion, in the interpreted run: an A20 change queued at an armed walk.
    (0, 4542),
    (1, 523),
    (1, 1372),
    (1, 2512),
    (1, 3868),
    (2, 136),
    (2, 4542),
    // Assertion: a lifted proof must retain its request key. Forced and Delayed,
    // then on the background tier, where the timing decides.
    (1, 990),
    (2, 772),
    (0, 1106),
    (0, 2193),
    (0, 2865),
    (1, 246),
    (1, 310),
    (1, 442),
    (1, 458),
    (1, 1383),
    (1, 1504),
    (1, 1926),
    (1, 2193),
    (1, 2388),
    (1, 2520),
    (1, 2690),
    (1, 3046),
    (1, 3094),
    (1, 3202),
    (1, 3318),
    (1, 3333),
    (1, 3348),
    (1, 3396),
    (1, 3704),
    (1, 3746),
    (1, 3802),
    (1, 4025),
    (1, 4198),
    (1, 4204),
    (1, 4438),
    (1, 4489),
    (1, 4640),
    (1, 4729),
    (1, 4762),
    (1, 4796),
    (2, 604),
    (2, 1634),
    (2, 2010),
    (2, 2116),
    (2, 2822),
    (2, 3202),
    (2, 3792),
];

fn digest(vm: &Vm) -> u64 {
    let mut hash = 1u64;
    let mut bytes = [0; 0x1000];
    for (start, size) in SPANS {
        for page in (0..size).step_by(bytes.len()) {
            vm.read_bytes(start + page as u64, &mut bytes).unwrap();
            for word in bytes.as_chunks::<8>().0 {
                hash = (hash ^ u64::from_le_bytes(*word))
                    .wrapping_mul(0x100000001b3)
                    .rotate_left(23);
            }
        }
    }
    hash
}

/// One embedder step: an edit, then one run call.
#[derive(Clone, Debug)]
struct Call {
    index: usize,
    vcpu: usize,
    edit: u64,
    address: u64,
    value: u64,
    budget: u64,
    stop_when_irq_ready: bool,
    /// The answer to an exit, or the next start when the call ends the program.
    answer: u64,
}

const NO_EDIT: u64 = u64::MAX;

fn script(seed: u64) -> Vec<Call> {
    let mut r = R(seed ^ 0x5678);
    (0..CALLS)
        .map(|index| Call {
            index,
            vcpu: usize::from(r.c(25)),
            edit: if index < 12 { NO_EDIT } else { r.b(34) },
            address: r.pick(&[0x4000, 0x8000, 0xa000]),
            value: r.n(),
            budget: if index == 0 { 300 } else { 1 + r.b(300) },
            stop_when_irq_ready: r.c(15),
            answer: r.n(),
        })
        .collect()
}

fn edit(g: &mut Guest, saved: &mut CpuState, e: &Call) {
    let vm = &mut g.vm;
    let cpu = &mut g.cpus[e.vcpu];
    let patch = g.initial.rip + 1 + g.base;
    let v86 = Guest::virtual8086(&cpu.cpu);
    let protected = cpu.cpu.legacy.cr0 & 1 != 0;
    match e.edit {
        0 => vm.write_bytes(patch, &[e.value as u8]).unwrap(),
        1 => {
            // SAFETY: this fixture owns mapped RAM covering patch; the two
            // vCPUs are idle and interleaved by this thread. Notify the code
            // tracker exactly as an embedder writing its backing must do.
            unsafe {
                vm.memory()
                    .host_base()
                    .cast_mut()
                    .add(patch as usize)
                    .write(e.value as u8);
            }
            vm.memory().note_write(patch, 1);
        }
        2 => {
            // Same-byte opcode rewrite after repeated immediate patches.
            let mut byte = [0];
            vm.read_bytes(patch - 1, &mut byte).unwrap();
            vm.write_bytes(patch - 1, &byte).unwrap();
        }
        3 => generator::write_code(vm, g.initial.rip + g.base, &g.code),
        4 => {
            let mut bytes = [0; 0x1000];
            vm.read_bytes(e.address, &mut bytes).unwrap();
            vm.unmap(e.address, 0x1000).unwrap();
            vm.map(e.address, 0x1000, Prot::RWX, RegionKind::Ram)
                .unwrap();
            vm.write_bytes(e.address, &bytes).unwrap();
        }
        5 => cpu.set_a20_enabled(e.value & 1 == 0),
        // Segment caches, in the order of `SegmentId`: CS 0, DS 1, ES 2, SS 3.
        6 if !v86 => {
            let segment = [1, 2, 3][e.value as usize % 3];
            cpu.cpu.legacy.segments[segment].base = (e.value >> 8) as u32 & 0x100;
        }
        7 if !v86 => {
            // A short limit and expand-down (SDM Vol 3A §3.4.5.1).
            let cache = &mut cpu.cpu.legacy.segments[[1, 2, 3][e.value as usize % 3]];
            cache.limit = if e.value & 16 == 0 { 0x8fff } else { 0xffff };
            cache.attributes &= !0x8000;
            cache.attributes ^= if e.value & 32 == 0 { 4 } else { 0 };
        }
        8 if protected => {
            // PG; WP and AM from the 80486 on (SDM Vol 3A §2.5).
            let bits = if g.model == CpuModel::I80486Dx {
                1 << 31 | 1 << 16 | 1 << 18
            } else {
                1 << 31
            };
            cpu.cpu.legacy.cr0 ^= e.value as u32 & bits;
        }
        9 => cpu.cpu.legacy.cr3 = if e.value & 1 == 0 { 0x1000 } else { 0x9000 },
        10 => cpu.invalidate_paging(),
        11 => cpu.cpu = g.initial.clone(),
        12 => cpu.inject_irq(0x40 + (e.value & 3) as u8),
        13 => {
            let _ = cpu.raise_nmi();
        }
        14 => cpu.set_intr(e.value & 1 == 0),
        15 => cpu.cpu.rflags_system ^= 1 << 8,
        16 => cpu.exit_request().request_exit(),
        17 | 18 => {
            // Remap a data page, or the first code page onto another program,
            // with and without INVLPG.
            let (entry, frames) = if e.value & 4 == 0 {
                (0x2020, [0x8000u32, 0xa000])
            } else {
                (0x2010, [0x4000, 0x100000])
            };
            let frame = frames[e.value as usize & 1];
            vm.write_bytes(entry, &(frame | 7).to_le_bytes()).unwrap();
            if e.value & 2 == 0 {
                cpu.invalidate_paging();
            }
        }
        19 => {
            let _ = vm.memory().declare_code_alias(0x4000, 0xa000, 0x1000);
        }
        // An LDT data selector without its cache (SDM Vol 3A §3.4.2).
        20 if !v86 => cpu.cpu.ds = 0x14 | u16::from(cpu.cpu.legacy.cpl),
        21 => *saved = cpu.cpu.clone(),
        22 => cpu.cpu = saved.clone(),
        // CS: the default size, or the base.
        23 if !v86 && protected => cpu.cpu.legacy.segments[0].attributes ^= 0x4000,
        24 if !v86 => cpu.cpu.legacy.segments[0].base ^= 0x100,
        25 => cpu.cpu.flags.if_ = !cpu.cpu.flags.if_,
        _ => {}
    }
    if (1..=10).contains(&e.index) {
        cpu.cpu = g.initial.clone();
    }
    // Force the live-field pattern: patch until the field is live, rewrite the
    // opcode with the same byte, patch again.
    if matches!(e.index, 2..=5 | 7..=10) {
        vm.write_bytes(patch, &[e.index as u8]).unwrap();
    }
    if e.index == 6 {
        vm.write_bytes(patch - 1, &[g.code[0]]).unwrap();
    }
    Guest::assert_v86_caches(&g.cpus[e.vcpu].cpu);
}

fn answer(cpu: &mut Vcpu, stop: &StepStop, value: u64) -> bool {
    match stop {
        StepStop::IrqReady => {
            cpu.inject_irq(0x41);
            true
        }
        StepStop::Exit(Exit::BudgetExhausted | Exit::Interrupted) => true,
        StepStop::Exit(Exit::MmioRead { .. }) => {
            cpu.complete_mmio_read(value);
            true
        }
        StepStop::Exit(Exit::MmioWrite { .. }) => {
            cpu.complete_mmio_write();
            true
        }
        StepStop::Exit(Exit::PortIo {
            dir: PortDir::In, ..
        }) => {
            cpu.complete_port_in(value);
            true
        }
        StepStop::Exit(Exit::PortIo { .. }) => true,
        StepStop::Exit(Exit::Device(DeviceStop::IntrReady)) => {
            cpu.set_intr(false);
            cpu.inject_irq(0x42);
            true
        }
        StepStop::Exit(Exit::Device(DeviceStop::Deadline { .. })) => true,
        _ => false,
    }
}

#[derive(Default, Debug)]
struct Coverage {
    calls: u64,
    retired: u64,
    compiled: u64,
    entries: u64,
    compiled_retired: u64,
    chained: u64,
    continues: u64,
    paged: u64,
    cpl3: u64,
    /// Instructions compiled code completed in calls that began in V86 (its
    /// ring-0 monitor's among them), unpaged and paged.
    v86: [u64; 2],
    /// Why turns ran interpreted (`MachineJitCounters::REFUSAL_NAMES`).
    refusals: [u64; MachineJitCounters::REFUSAL_NAMES.len()],
}

impl Coverage {
    fn refuse(&mut self, refusals: &[u64]) {
        for (total, n) in self.refusals.iter_mut().zip(refusals) {
            *total += n;
        }
    }
    fn add(&mut self, o: &Self) {
        self.calls += o.calls;
        self.retired += o.retired;
        self.compiled += o.compiled;
        self.entries += o.entries;
        self.compiled_retired += o.compiled_retired;
        self.chained += o.chained;
        self.continues += o.continues;
        self.paged += o.paged;
        self.cpl3 += o.cpl3;
        self.v86[0] += o.v86[0];
        self.v86[1] += o.v86[1];
        self.refuse(&o.refusals);
    }
}

fn pair(seed: u64, class: u8, mode: Subject, calls: &[Call], drop: u32, chains: bool) -> Coverage {
    let mut a = make(seed, class, Subject::Mode(MachineJitMode::Off), drop);
    // The reference interprets with every cache off, the subject with all on.
    a.vm.set_reference_mode_for_test(true);
    let mut b = make(seed, class, mode, drop);
    if !chains {
        b.vm.set_machine_chains_for_test(false);
    }
    let device = || Dev {
        r: R(seed ^ 77),
        log: String::new(),
        n: 0,
        wild: seed & 1 == 0,
        intr: false,
    };
    let (mut da, mut db) = (device(), device());
    let (mut sa, mut sb) = (a.initial.clone(), b.initial.clone());
    let mut coverage = Coverage::default();
    for call in calls {
        edit(&mut a, &mut sa, call);
        edit(&mut b, &mut sb, call);
        let ci = call.vcpu;
        let options = StepOptions::default().with_stop_when_irq_ready(call.stop_when_irq_ready);
        // Requests of the earlier calls are published now or stay refused.
        if mode == Subject::Background {
            b.handle.wait_idle();
        }
        let before = b.cpus[ci].machine_jit_counters_for_test().compiled_retired;
        let start = &b.cpus[ci].cpu;
        let v86 = Guest::virtual8086(start).then(|| usize::from(start.legacy.cr0 >> 31 != 0));
        let ar = a.cpus[ci].run_steps_with_devices(&a.vm, call.budget, options, Some(&mut da));
        let br = b.cpus[ci].run_steps_with_devices(&b.vm, call.budget, options, Some(&mut db));
        let at = || {
            format!(
                "class={class} seed={seed} {mode:?} {call:?}\ncode={:02x?}",
                a.code
            )
        };
        assert_eq!(format!("{ar:?}"), format!("{br:?}"), "{}: result", at());
        for j in 0..2 {
            let (x, y) = (&a.cpus[j], &b.cpus[j]);
            let (lx, ly) = (live(&x.cpu), live(&y.cpu));
            assert_eq!(lx, ly, "{}: cpu {j}", at());
            let inputs = |c: &Vcpu| {
                (
                    c.retired_instructions(),
                    c.irq_ready(),
                    c.has_pending_irq(),
                    c.pending_a20_enabled(),
                    c.intr_asserted(),
                    format!("{:?}", c.device_request()),
                )
            };
            assert_eq!(
                inputs(x),
                inputs(y),
                "{}: cpu {j} inputs; result={ar:?}",
                at()
            );
        }
        assert_eq!(digest(&a.vm), digest(&b.vm), "{}: RAM and tables", at());
        assert_eq!(da.log, db.log, "{}: devices and positions", at());
        coverage.calls += 1;
        if let Some(paged) = v86 {
            coverage.v86[paged] +=
                b.cpus[ci].machine_jit_counters_for_test().compiled_retired - before;
        }
        let go = ar.is_ok_and(|run| {
            let stop = run.into_run().into_stop();
            let go = answer(&mut a.cpus[ci], &stop, call.answer);
            assert_eq!(go, answer(&mut b.cpus[ci], &stop, call.answer));
            go
        });
        if !go {
            // Restore a saved architectural state; compiled units remain shared
            // with the other vCPU and must recheck their entry assumptions.
            let next = a.starts[call.answer as usize % a.starts.len()];
            for g in [&mut a, &mut b] {
                g.cpus[ci].cpu = g.initial.clone();
                g.cpus[ci].cpu.rip = next;
            }
        }
    }
    for cpu in &b.cpus {
        let c = cpu.machine_jit_counters_for_test();
        coverage.retired += cpu.retired_instructions();
        coverage.compiled += c.compiled;
        coverage.entries += c.entries;
        coverage.compiled_retired += c.compiled_retired;
        coverage.chained += c.chained;
        coverage.continues += c.continues;
        coverage.paged += c.paged_entries;
        coverage.cpl3 += c.compiled_retired_cpl3;
        coverage.refuse(&c.refusals);
    }
    coverage
}

/// Drop calls, edits and instructions while the pair still fails.
fn minimize(seed: u64, class: u8, mode: Subject) {
    let hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let fails = |calls: &[Call], drop| {
        catch_unwind(AssertUnwindSafe(|| {
            pair(seed, class, mode, calls, drop, true)
        }))
        .is_err()
    };
    let (mut calls, mut drop) = (script(seed), 0u32);
    let mut changed = true;
    while changed {
        changed = false;
        for i in (0..calls.len()).rev() {
            let mut fewer = calls.clone();
            fewer.remove(i);
            if fails(&fewer, drop) {
                (calls, changed) = (fewer, true);
            } else if calls[i].edit != NO_EDIT {
                let mut plain = calls.clone();
                plain[i].edit = NO_EDIT;
                if fails(&plain, drop) {
                    (calls, changed) = (plain, true);
                }
            }
        }
        for i in 0..make(seed, class, Subject::Environment, 0)
            .instructions
            .min(32)
        {
            if drop >> i & 1 == 0 && fails(&calls, drop | 1 << i) {
                (drop, changed) = (drop | 1 << i, true);
            }
        }
    }
    let unchained = catch_unwind(AssertUnwindSafe(|| {
        pair(seed, class, mode, &calls, drop, false)
    }));
    std::panic::set_hook(hook);
    let g = make(seed, class, Subject::Environment, drop);
    let s = &g.initial;
    eprintln!(
        "MINIMIZED class={class} seed={seed} {mode:?} {:?} fails without chains: {} \
         drop={drop:#x} rip={:#x} cs={:#x} cpl={} cr0={:#x} system={:#x} code={:02x?}",
        g.model,
        unchained.is_err(),
        s.rip,
        s.cs,
        s.legacy.cpl,
        s.legacy.cr0,
        s.rflags_system,
        g.code
    );
    for call in &calls {
        eprintln!("  {call:?}");
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        pair(seed, class, mode, &calls, drop, true)
    }));
}

fn variable(name: &str) -> Option<u64> {
    let value = std::env::var(name).ok()?;
    Some(value.parse().expect(name))
}

fn campaign(class: u8) {
    let count = variable("X86JIT_MACHINE_RANDOM_SEEDS");
    let start = variable("X86JIT_MACHINE_RANDOM_START");
    let chosen = count.is_some() || start.is_some();
    let default = DEFAULT_SEEDS[usize::from(class)];
    let count = count.unwrap_or(if chosen { 1 } else { default.1 });
    let start = start.unwrap_or(if chosen { 0 } else { default.0 });
    assert!(count > 0);
    let modes = |seed| {
        let mut modes = vec![
            Subject::Mode(MachineJitMode::Forced),
            Subject::Mode(MachineJitMode::Delayed(2)),
            Subject::Background,
        ];
        // Scripted units are unpaged Flat32 at CPL 0 alone.
        if class == 1 {
            modes.push(Subject::Mode(MachineJitMode::Scripted(seed)));
        }
        modes
    };
    let mut totals: [Coverage; 4] = Default::default();
    let mut failures = Vec::new();
    for seed in start..start + count {
        if !chosen && KNOWN.contains(&(class, seed)) {
            continue;
        }
        let calls = script(seed);
        for (mode, total) in modes(seed).into_iter().zip(&mut totals) {
            match catch_unwind(AssertUnwindSafe(|| {
                pair(seed, class, mode, &calls, 0, true)
            })) {
                Ok(c) => total.add(&c),
                Err(_) => {
                    failures.push((seed, mode));
                    if variable("X86JIT_MACHINE_RANDOM_MINIMIZE").is_some() {
                        minimize(seed, class, mode);
                    }
                }
            }
        }
    }
    for (mode, total) in modes(0).iter().zip(&totals) {
        eprintln!("class={class} seeds={count} {mode:?} {total:?}");
    }
    assert!(
        failures.is_empty(),
        "class={class} failing seeds/modes: {failures:?}"
    );
    if count < default.1 {
        return;
    }
    // The run must not pass by not running. A scripted unit runs no generated
    // code, and a background compile lands when its worker gets to it.
    let seeds = totals[0].calls / CALLS as u64;
    for (mode, total) in modes(0).iter().zip(&totals) {
        let floor = match mode {
            Subject::Mode(MachineJitMode::Forced | MachineJitMode::Delayed(_)) => seeds,
            _ => 1,
        };
        assert!(total.calls >= seeds * CALLS as u64, "{mode:?}: {total:?}");
        assert!(total.entries >= 50 * floor, "{mode:?}: {total:?}");
        assert!(total.compiled_retired >= 50 * floor, "{mode:?}: {total:?}");
        assert!(total.chained >= 10 * floor, "{mode:?}: {total:?}");
        assert!(total.continues >= 10 * floor, "{mode:?}: {total:?}");
        if !matches!(mode, Subject::Mode(MachineJitMode::Scripted(_))) {
            assert!(total.compiled >= 5, "{mode:?}: {total:?}");
            assert!(class == 0 || total.cpl3 > 0, "{mode:?}: {total:?}");
            assert!(class != 2 || total.paged > 0, "{mode:?}: {total:?}");
            // Unpaged V86. Paged V86 is interpreted on this base: its count is
            // the monitor's. A base that compiles it takes the same floor.
            assert!(class != 2 || total.v86[0] > 0, "{mode:?}: {total:?}");
        }
    }
}

#[test]
fn real_and_big_real() {
    campaign(0);
}

#[test]
fn direct_flag_splits_preserve_walk_and_sti_fault_state() {
    for seed in [879, 974, 1330, 1391] {
        for mode in [
            Subject::Mode(MachineJitMode::Forced),
            Subject::Mode(MachineJitMode::Delayed(2)),
            Subject::Background,
        ] {
            pair(seed, 0, mode, &script(seed), 0, true);
        }
    }
}
#[test]
fn protected_and_segmented() {
    campaign(1);
}
#[test]
fn paged_and_v86() {
    campaign(2);
}

/// A lane that names a Machine mode in the environment enters units.
#[test]
fn environment_compiles_machine_entries() {
    let Ok(mode) = std::env::var("X86JIT_TEST_MACHINE_JIT") else {
        return;
    };
    // Unpaged Flat32 at CPL 0: every mode has units there.
    let mut g = (0..)
        .map(|seed| make(seed, 1, Subject::Environment, 0))
        .find(|g| g.initial.cs == 8 && g.base == 0)
        .unwrap();
    // INC EAX; JMP $-1.
    g.vm.write_bytes(g.initial.rip + g.base, &[0x40, 0xeb, 0xfd])
        .unwrap();
    g.cpus[0]
        .run_steps(&g.vm, 300, StepOptions::default())
        .unwrap();
    let counters = g.cpus[0].machine_jit_counters_for_test();
    assert!(counters.entries > 0, "{mode}: {counters:?}");
    assert!(counters.compiled_retired > 0, "{mode}: {counters:?}");
}
