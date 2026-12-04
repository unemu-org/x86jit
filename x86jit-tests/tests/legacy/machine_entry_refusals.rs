//! Bounded admission census: each guest starts with one named instruction.
use super::machine_j1_lockstep::{machine, Setup, Subject};
use super::machine_j5_segmented::{segmented, Env, ENV};
use x86jit_core::{CpuModel, CpuState, MachineJitMode, StepOptions};
use x86jit_cranelift::JitBackend;

#[test]
fn segment_classes_keep_their_singleton_refusals() {
    let instructions: [(&str, &[u8]); 9] = [
        ("ordinary", &[0x90]),
        ("load", &[0x8e, 0xd8]),
        ("leave", &[0xc9]),
        ("pushf", &[0x9c]),
        ("popf", &[0x9d]),
        ("cli", &[0xfa]),
        ("sti", &[0xfb, 0x90, 0x90]),
        ("ss", &[0x8e, 0xd0, 0x90, 0x90]),
        ("string", &[0xf3, 0xa4]),
    ];
    for shape in [
        "seg16",
        "seg32",
        "paged16",
        "direct",
        "checked",
        "paged-v86",
    ] {
        let paged = shape.starts_with("paged");
        let real = matches!(shape, "direct" | "checked" | "paged-v86");
        for (name, bytes) in instructions {
            let mut code = bytes.to_vec();
            code.push(0xf4);
            let setup = Setup {
                paged,
                user: !real,
                ..Setup::default()
            };
            let (vm, mut cpu) = machine(
                JitBackend::new(),
                CpuModel::I80386,
                &code,
                Subject::Mode(MachineJitMode::Forced),
                setup,
                7,
            );
            if real {
                cpu.cpu = CpuState::legacy_real_entry([0x100, 0x600, 0x500, 0x700, 0, 0]);
                cpu.cpu.rip = 0;
                cpu.cpu.gpr[4] = 0xf00;
                cpu.cpu.gpr[5] = 0xf00;
                if shape == "checked" {
                    cpu.cpu.legacy.segments[4].limit = u32::MAX;
                }
                if paged {
                    cpu.cpu.legacy.cr0 = 0x8000_0001;
                    cpu.cpu.legacy.cr3 = super::machine_j1_lockstep::PAGE_DIRECTORY as u32;
                    cpu.cpu.legacy.cpl = 3;
                    cpu.cpu.rflags_system |= 0x23000;
                }
            } else {
                segmented(
                    &vm,
                    &mut cpu,
                    Env {
                        code32: shape == "seg32",
                        ..ENV
                    },
                );
                cpu.cpu.gpr[5] = 0xf00;
                cpu.cpu.rflags_system |= 0x3000;
            }
            cpu.cpu.gpr[0] = u64::from(cpu.cpu.ds);
            cpu.cpu.gpr[1] = 3;
            cpu.cpu.gpr[6] = 0x100;
            cpu.cpu.gpr[7] = 0x100;
            cpu.enable_segment_census_for_test();
            cpu.run_steps(&vm, 16, StepOptions::default()).unwrap();
            let census = cpu.segment_census_for_test().unwrap();
            let (turns, retired) = census
                .rows
                .iter()
                .filter(|(row, _)| row.walk != "singleton HLT")
                .fold((0, 0), |(t, r), (_, &(dt, dr))| (t + dt, r + dr));
            let c = cpu.machine_jit_counters_for_test();
            let shadow = c.refusals[6];
            eprintln!(
                "entry {shape} {name}: E2 {turns}/{retired}, shadow {shadow}, entries {}",
                c.entries
            );
            if name == "leave" {
                assert_eq!(
                    c.entries > 0,
                    matches!(shape, "direct" | "paged16"),
                    "{shape}: {c:?}"
                );
            }
            if name == "string" && shape == "paged16" {
                assert!(c.string_entries > 0 && c.string_steps > 0, "{shape}: {c:?}");
            } else if matches!(name, "pushf" | "popf" | "string") {
                if matches!(
                    shape,
                    "direct" | "seg16" | "seg32" | "paged16" | "paged-v86"
                ) && name != "string"
                {
                    assert!(c.entries > 0, "{shape} {name}: {c:?}");
                } else {
                    assert_eq!(c.entries, 0, "{shape} {name}: {c:?}");
                    assert!(turns > 0, "{shape} {name}");
                }
            }
        }
    }
}
