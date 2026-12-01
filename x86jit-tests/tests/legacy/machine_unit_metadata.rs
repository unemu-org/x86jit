//! Decision-35 §5: the `GuestUnit` a compiled Machine unit is published with
//! names the guest code it runs, in every regime compiled Machine blocks cover
//! and from both the foreground (Forced) and the background request. Its linear
//! address is CS base + the decode IP (SDM Vol 3A §3.4), its physical address
//! the translation of that (SDM Vol 3A §5.3), and its context the one the
//! block was lifted under.
use super::machine_j1_lockstep::{machine, Setup, Subject, CODE_ALIAS, MODELS};
use super::machine_j34_paged::{PAGED, PAGED_USER};
use super::machine_j5_segmented::{segmented, Env, CS_BASE, ENTRY, ENV, UNPAGED, UNPAGED_USER};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use x86jit_core::{
    derive_legacy_context, CpuModel, GuestUnitKind, MachineJitMode, SegmentClass, SegmentId,
    StepOptions, Vcpu, Vm,
};
use x86jit_cranelift::{CodeLifecycleKind, CompiledCode, JitBackend};

/// INC (E)AX; DEC (E)CX; JNZ back; HLT: one loop in either operand size.
const CODE: [u8; 5] = [0x40, 0x49, 0x75, 0xfc, 0xf4];
const LOOP: (u32, u32) = (4, 3);

/// Real-mode-style caches (base = selector << 4) with code at linear 1000h.
fn real_caches(cpu: &mut Vcpu) {
    for cache in cpu.cpu.legacy.segments.iter_mut() {
        cache.base = 0x800;
        cache.limit = 0xffff;
        cache.attributes = 0x93;
    }
    cpu.cpu.legacy.segments[SegmentId::Cs as usize].attributes = 0x9b;
    let selectors = &mut cpu.cpu;
    (selectors.cs, selectors.ds, selectors.es) = (0x80, 0x80, 0x80);
    (selectors.ss, selectors.fs, selectors.gs) = (0x80, 0x80, 0x80);
    cpu.cpu.rip = 0x800;
}

fn real(_: &Vm, cpu: &mut Vcpu) {
    cpu.cpu.legacy.cr0 = 0;
    real_caches(cpu);
}

fn big_real(vm: &Vm, cpu: &mut Vcpu) {
    real(vm, cpu);
    cpu.cpu.legacy.segments[SegmentId::Ds as usize].limit = u32::MAX;
}

fn v86(_: &Vm, cpu: &mut Vcpu) {
    cpu.cpu.rflags_system |= 1 << 17;
    cpu.cpu.legacy.cpl = 3;
    real_caches(cpu);
}

fn alias(_: &Vm, cpu: &mut Vcpu) {
    cpu.cpu.rip = CODE_ALIAS;
}

fn code16(vm: &Vm, cpu: &mut Vcpu) {
    segmented(vm, cpu, ENV);
}

fn code32(vm: &Vm, cpu: &mut Vcpu) {
    segmented(
        vm,
        cpu,
        Env {
            code32: true,
            ..ENV
        },
    );
}

/// Run the loop until a unit is published; everything published.
fn published(
    model: CpuModel,
    subject: Subject,
    setup: Setup,
    tweak: fn(&Vm, &mut Vcpu),
    what: &str,
) -> (Vec<CompiledCode>, Vcpu, u64) {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let backend = JitBackend::new();
    let observed = seen.clone();
    backend.set_code_lifecycle_observer(move |event| {
        if event.kind == CodeLifecycleKind::Publish {
            observed.lock().unwrap().push(event.code);
        }
    });
    let (vm, mut cpu) = machine(backend, model, &CODE, subject, setup, 7);
    tweak(&vm, &mut cpu);
    let entry = cpu.cpu.rip;
    let deadline = Instant::now() + Duration::from_secs(20);
    loop {
        cpu.cpu.rip = entry;
        cpu.cpu.gpr[1] = 500;
        cpu.run_steps(&vm, 2000, StepOptions::default()).unwrap();
        if !seen.lock().unwrap().is_empty() {
            let units = seen.lock().unwrap().clone();
            return (units, cpu, entry);
        }
        assert!(Instant::now() < deadline, "{what}: nothing compiled");
        std::thread::sleep(Duration::from_millis(1));
    }
}

#[test]
fn published_machine_units_name_their_linear_address_and_context() {
    type Tweak = fn(&Vm, &mut Vcpu);
    let plain: Tweak = |_, _| {};
    let cases: [(&str, &str, SegmentClass, u32, u64, Setup, Tweak); 11] = [
        (
            "flat",
            "pm32 r0 ",
            SegmentClass::Flat32,
            0,
            0x1000,
            UNPAGED,
            plain,
        ),
        (
            "user",
            "pm32 r3 ",
            SegmentClass::Flat32,
            0,
            0x1000,
            UNPAGED_USER,
            plain,
        ),
        (
            "paged",
            "pm32 r0 pg ",
            SegmentClass::Flat32,
            0,
            0x1000,
            PAGED,
            plain,
        ),
        (
            "alias",
            "pm32 r3 pg ",
            SegmentClass::Flat32,
            0,
            0x1000,
            PAGED_USER,
            alias,
        ),
        (
            "16:16",
            "pm16 r0 ",
            SegmentClass::Segmented,
            CS_BASE,
            0x1000,
            UNPAGED,
            code16,
        ),
        (
            "16:32",
            "pm32 r3 ",
            SegmentClass::Segmented,
            CS_BASE,
            0x1000,
            UNPAGED_USER,
            code32,
        ),
        (
            "16:16 paged",
            "pm16 r3 pg ",
            SegmentClass::Segmented,
            CS_BASE,
            0x1000,
            PAGED_USER,
            code16,
        ),
        (
            "real",
            "real r0 ",
            SegmentClass::Direct,
            0x800,
            0x1000,
            UNPAGED,
            real,
        ),
        (
            "big real",
            "bigreal r0 ",
            SegmentClass::Checked,
            0x800,
            0x1000,
            UNPAGED,
            big_real,
        ),
        (
            "v86",
            "v86 r3 ",
            SegmentClass::Checked,
            0x800,
            0x1000,
            UNPAGED,
            v86,
        ),
        (
            "paged v86",
            "v86 r3 pg ",
            SegmentClass::Checked,
            0x800,
            0x1000,
            PAGED_USER,
            v86,
        ),
    ];
    for (name, prefix, class, base, physical, setup, tweak) in cases {
        for model in MODELS {
            for subject in [
                Subject::Mode(MachineJitMode::Forced),
                Subject::Background(1),
            ] {
                let what = format!("{name} {model:?} {subject:?}");
                let (units, cpu, entry) = published(model, subject, setup, tweak, &what);
                let context =
                    derive_legacy_context(cpu.legacy_cpu_model().unwrap(), &cpu.cpu).unwrap();
                assert_eq!(context.segment_class, class, "{what}");
                assert_eq!(
                    cpu.cpu.legacy.segments[SegmentId::Cs as usize].base,
                    base,
                    "{what}"
                );
                for code in &units {
                    let unit = code.guest;
                    assert_eq!(unit.kind, GuestUnitKind::Block, "{what}");
                    assert_eq!(code.guest_rip, unit.decode_ip, "{what}");
                    assert_eq!(
                        unit.linear,
                        u64::from(base) + unit.decode_ip,
                        "{what}: {unit:?}"
                    );
                    let offset = unit.decode_ip - entry;
                    assert!(offset < CODE.len() as u64, "{what}: {unit:?}");
                    assert_eq!(unit.physical_pc, Some(physical + offset), "{what}");
                    assert_eq!(unit.context, Some(context), "{what}");
                    assert_eq!(
                        unit.symbol(),
                        format!("{prefix}0x{:08x}", unit.linear),
                        "{what}"
                    );
                }
                let unit = units
                    .iter()
                    .map(|code| code.guest)
                    .find(|unit| unit.decode_ip == entry)
                    .unwrap_or_else(|| panic!("{what}: the loop's block"));
                assert_eq!((unit.guest_len, unit.instructions), LOOP, "{what}");
            }
        }
    }
    assert_eq!(ENTRY + u64::from(CS_BASE), 0x1000);
}
