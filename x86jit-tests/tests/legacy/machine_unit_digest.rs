//! The generated-unit digest: a fixed corpus of Machine programs runs under
//! Forced mode, and every unit the backend generates is hashed in its
//! normalized form (`JitBackend::set_unit_digest_observer`: placeholder host
//! addresses, a fixed target of the host architecture), CLIF text and machine
//! code together. One line per unit, `<id> <context> <hash>`, and the total,
//! are compared with `machine_unit_digest/<arch>.txt`. A refactor that must
//! not change generated code shows "identical"; an intended change shows the
//! named units it changed, and is blessed.
//!
//! The corpus: the J1 lockstep programs (`machine_j1_lockstep::programs`) on
//! the 80386, Flat32 at CPL 0, and its op families on the Intel486 paged at
//! CPL 3; and the seeded Machine programs of `machine_random` for its three
//! classes (real and big real: Direct and Checked; protected: Segmented and
//! Flat32 at CPL 0 and 3; paged and V86), with their devices.
//!
//! Bless: `X86JIT_BLESS_DIGEST=1 cargo nextest run -p x86jit-tests --test legacy
//! machine_unit_digest`. A missing expectation file (a host architecture not
//! yet blessed) skips the comparison. `X86JIT_DIGEST_DUMP=<dir>` writes each
//! unit's normalized CLIF there, for a diff of two trees.
#[path = "machine_random/generator.rs"]
#[allow(dead_code)]
mod generator;
use super::machine_j1_lockstep::{answer, families, machine, programs, Setup, Subject, MODELS};
use std::fmt::Write as _;
use std::sync::{Arc, Mutex};
use x86jit_core::{
    CpuModel, DeviceStop, Exit, MachineJitMode, PortDir, StepOptions, StepStop, Vcpu, Vm,
};
use x86jit_cranelift::{JitBackend, UnitDigest};

/// FNV-1a, 64 bits: fixed by its definition, unlike the standard hasher.
fn fnv(hash: u64, bytes: &[u8]) -> u64 {
    bytes.iter().fold(hash, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}
const FNV: u64 = 0xcbf2_9ce4_8422_2325;

type Units = Arc<Mutex<Vec<UnitDigest>>>;

fn observed() -> (JitBackend, Units) {
    let backend = JitBackend::new();
    let units = Units::default();
    let sink = units.clone();
    backend.set_unit_digest_observer(move |unit| sink.lock().unwrap().push(unit));
    (backend, units)
}

/// The context a unit was lifted under, without spaces.
fn context(unit: &UnitDigest) -> String {
    let Some(c) = unit.guest.context else {
        return "application".to_string();
    };
    format!(
        "{:?}/{:?}/{:?}/o{}a{}s{}/cpl{}/{}",
        c.segment_class,
        c.regime,
        c.generation,
        c.default_operand_bits,
        c.default_address_bits,
        c.stack_address_bits,
        c.cpl,
        if c.paging_enabled { "pg" } else { "nopg" }
    )
}

struct Row {
    id: String,
    context: String,
    hash: u64,
    clif: String,
}

/// The rows of one program's run, in generation order.
fn rows(program: &str, units: &Units, out: &mut Vec<Row>) {
    for (index, unit) in std::mem::take(&mut *units.lock().unwrap())
        .into_iter()
        .enumerate()
    {
        let hash = fnv(fnv(FNV, unit.clif.as_bytes()), &unit.code);
        out.push(Row {
            id: format!("{program}/{index:02}@{:x}", unit.guest.linear),
            context: context(&unit),
            hash,
            clif: unit.clif,
        });
    }
}

fn model_name(model: CpuModel) -> &'static str {
    match model {
        CpuModel::I8086 => "8086",
        CpuModel::I80386 => "386",
        CpuModel::I80486Dx => "486",
        _ => "other",
    }
}

fn run_j1(vm: &Vm, cpu: &mut Vcpu) {
    for _ in 0..2000 {
        let run = cpu.run_steps(vm, 64, StepOptions::default()).unwrap();
        if !answer(cpu, run.stop()) {
            return;
        }
    }
}

/// The lockstep programs on the 80386, Flat32 at CPL 0 unpaged; the op
/// families on the Intel486 paged at CPL 3.
fn j1(out: &mut Vec<Row>) {
    let paged_user = Setup {
        paged: true,
        user: true,
        ..Setup::default()
    };
    let mut corpus: Vec<(CpuModel, String, Vec<u8>, Setup)> = programs(CpuModel::I80386)
        .into_iter()
        .map(|(program, code, setup)| (CpuModel::I80386, program, code, setup))
        .collect();
    for (family, code) in families(CpuModel::I80486Dx) {
        let program = format!("{family}-paged-user");
        corpus.push((CpuModel::I80486Dx, program, code, paged_user));
    }
    for (model, program, code, setup) in corpus {
        let (backend, units) = observed();
        let mode = Subject::Mode(MachineJitMode::Forced);
        let (vm, mut cpu) = machine(backend, model, &code, mode, setup, 1);
        run_j1(&vm, &mut cpu);
        rows(&format!("j1/{}/{program}", model_name(model)), &units, out);
    }
}

/// The answer of `machine_random` to an exit, with fixed values.
fn answer_random(cpu: &mut Vcpu, stop: &StepStop) -> bool {
    match stop {
        StepStop::IrqReady => {
            cpu.inject_irq(0x41);
            true
        }
        StepStop::Exit(Exit::BudgetExhausted | Exit::Interrupted) => true,
        StepStop::Exit(Exit::MmioRead { .. }) => {
            cpu.complete_mmio_read(0x1234_5678);
            true
        }
        StepStop::Exit(Exit::MmioWrite { .. }) => {
            cpu.complete_mmio_write();
            true
        }
        StepStop::Exit(Exit::PortIo {
            dir: PortDir::In, ..
        }) => {
            cpu.complete_port_in(0x5a);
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

/// Seeds of each `machine_random` class: between them Direct and Checked
/// real mode; Flat32 and Segmented at CPL 0 and 3; paged Segmented, paged
/// V86 and paged Flat32 at CPL 3. Seeds whose edits churn a page into
/// hundreds of recompiles are left out.
const RANDOM_SEEDS: [(u8, &[u64]); 3] =
    [(0, &[2, 3, 5]), (1, &[0, 1, 2, 3, 4]), (2, &[0, 3, 4, 5])];

fn random(out: &mut Vec<Row>) {
    for (class, seeds) in RANDOM_SEEDS {
        for &seed in seeds {
            let (backend, units) = observed();
            let mode = generator::Subject::Mode(MachineJitMode::Forced);
            let mut g = generator::make_with_backend(seed, class, mode, 0, backend);
            let mut dev = generator::Dev {
                r: generator::R(seed ^ 77),
                log: String::new(),
                n: 0,
                wild: false,
                intr: false,
            };
            let mut next = 0;
            for call in 0..60u64 {
                let cpu = &mut g.cpus[0];
                let run = cpu.run_steps_with_devices(
                    &g.vm,
                    50 + call * 7 % 200,
                    StepOptions::default(),
                    Some(&mut dev),
                );
                let go = run.is_ok_and(|run| {
                    let stop = run.into_run().into_stop();
                    answer_random(cpu, &stop)
                });
                if !go {
                    // Restart at the next instruction start, as the pair does.
                    next += 1;
                    cpu.cpu = g.initial.clone();
                    cpu.cpu.rip = g.starts[next % g.starts.len()];
                }
            }
            rows(&format!("random/c{class}/s{seed}"), &units, out);
        }
    }
}

/// Decision-40: pin each new SS singleton, including the paged helper.
fn ss_loads(out: &mut Vec<Row>) {
    use super::machine_j5_segmented::{segmented, ENV};
    use x86jit_core::{CpuState, Reg, SegmentId};
    for (name, real, paged) in [
        ("direct", true, false),
        ("segmented", false, false),
        ("paged", false, true),
    ] {
        for (form, code) in [
            ("mov", &b"\x8c\xd0\x8e\xd0\x90\xf4"[..]),
            ("pop", &b"\x16\x17\x90\xf4"[..]),
            ("lss", &b"\x0f\xb2\x16\x40\x00\x90\xf4"[..]),
        ] {
            let (backend, units) = observed();
            let (vm, mut cpu) = machine(
                backend,
                CpuModel::I80386,
                code,
                Subject::Mode(MachineJitMode::Forced),
                Setup {
                    paged,
                    user: paged,
                    ..Setup::default()
                },
                7,
            );
            if real {
                cpu.cpu = CpuState::legacy_real_entry([0x100, 0x600, 0x500, 0x700, 0, 0]);
            } else {
                segmented(&vm, &mut cpu, ENV);
            }
            let data = u64::from(cpu.cpu.legacy.segments[SegmentId::Ds as usize].base);
            vm.write_bytes(data + 0x40, &0xf00u16.to_le_bytes())
                .unwrap();
            vm.write_bytes(data + 0x42, &cpu.cpu.ss.to_le_bytes())
                .unwrap();
            for _ in 0..3 {
                cpu.set_reg(Reg::Rip, if real { 0 } else { 0x100 });
                cpu.set_reg(Reg::Rsp, 0xf00);
                run_j1(&vm, &mut cpu);
            }
            rows(&format!("ss/{name}/{form}"), &units, out);
        }
    }
}

fn corpus() -> Vec<Row> {
    let mut out = Vec::new();
    j1(&mut out);
    random(&mut out);
    ss_loads(&mut out);
    out
}

fn render(rows: &[Row]) -> String {
    let arch = std::env::consts::ARCH;
    let mut text = format!(
        "# Generated-unit digest, {arch} (x86jit-tests/tests/legacy/machine_unit_digest.rs).\n\
         # One line per unit: <id> <context> <FNV-1a of normalized CLIF and machine code>.\n\
         # Regenerate: X86JIT_BLESS_DIGEST=1 cargo nextest run -p x86jit-tests --test legacy machine_unit_digest\n"
    );
    let mut total = FNV;
    for row in rows {
        let line = format!("{} {} {:016x}\n", row.id, row.context, row.hash);
        total = fnv(total, line.as_bytes());
        text.push_str(&line);
    }
    let _ = writeln!(text, "total {} {total:016x}", rows.len());
    text
}

/// `<id> <context> <hash>` lines of an expectation text, by id.
fn lines(text: &str) -> Vec<(String, String)> {
    text.lines()
        .filter(|l| !l.starts_with('#') && !l.starts_with("total "))
        .filter_map(|l| {
            let (id, rest) = l.split_once(' ')?;
            Some((id.to_string(), rest.to_string()))
        })
        .collect()
}

#[test]
fn generated_units_match_the_blessed_digest() {
    let rows = corpus();
    if let Some(dir) = std::env::var_os("X86JIT_DIGEST_DUMP") {
        let dir = std::path::PathBuf::from(dir);
        std::fs::create_dir_all(&dir).unwrap();
        for row in &rows {
            let name = row.id.replace(['/', '@'], "_");
            std::fs::write(dir.join(format!("{name}.clif")), &row.clif).unwrap();
        }
    }
    // The corpus must keep covering every class.
    for class in ["Flat32", "Segmented", "Direct", "Checked"] {
        assert!(
            rows.iter().any(|r| r.context.starts_with(class)),
            "no {class} unit in the corpus"
        );
    }
    for needle in ["Virtual8086", "/pg", "/cpl3"] {
        assert!(
            rows.iter().any(|r| r.context.contains(needle)),
            "no {needle} unit in the corpus"
        );
    }
    let mut seen = std::collections::HashSet::new();
    for row in &rows {
        assert!(seen.insert(&row.id), "duplicate unit id {}", row.id);
    }
    let actual = render(&rows);
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/legacy/machine_unit_digest")
        .join(format!("{}.txt", std::env::consts::ARCH));
    if std::env::var_os("X86JIT_BLESS_DIGEST").is_some() {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, &actual).unwrap();
        eprintln!("blessed {} ({} units)", path.display(), rows.len());
        return;
    }
    let Ok(expected) = std::fs::read_to_string(&path) else {
        eprintln!(
            "SKIPPED: no generated-unit digest for {} at {}; bless it on this host with \
             X86JIT_BLESS_DIGEST=1 cargo nextest run -p x86jit-tests --test legacy \
             machine_unit_digest, and commit the file",
            std::env::consts::ARCH,
            path.display()
        );
        return;
    };
    if expected == actual {
        return;
    }
    let (old, new) = (lines(&expected), lines(&actual));
    let old_map: std::collections::HashMap<_, _> = old.iter().cloned().collect();
    let new_map: std::collections::HashMap<_, _> = new.iter().cloned().collect();
    let mut report = String::new();
    for (id, value) in &new {
        match old_map.get(id) {
            None => {
                let _ = writeln!(report, "  added   {id} {value}");
            }
            Some(was) if was != value => {
                let _ = writeln!(report, "  changed {id} {was} -> {value}");
            }
            _ => {}
        }
    }
    for (id, value) in &old {
        if !new_map.contains_key(id) {
            let _ = writeln!(report, "  removed {id} {value}");
        }
    }
    if report.is_empty() {
        report.push_str("  (only the header or the order of the lines differs)\n");
    }
    panic!(
        "generated units differ from {}:\n{report}\
         If the change is intended, bless it: X86JIT_BLESS_DIGEST=1 cargo nextest run \
         -p x86jit-tests --test legacy machine_unit_digest (on each host architecture \
         that has a file); X86JIT_DIGEST_DUMP=<dir> writes each unit's CLIF for a diff.",
        path.display()
    );
}

/// The normalized form does not depend on where this process allocated the
/// link slots or anything else: two runs of a program on two backends give
/// equal units.
#[test]
fn generated_unit_digest_is_reproducible_in_one_process() {
    let run = || {
        let mut out = Vec::new();
        for model in MODELS {
            for (program, code) in families(model).into_iter().take(4) {
                let (backend, units) = observed();
                let mode = Subject::Mode(MachineJitMode::Forced);
                let (vm, mut cpu) = machine(backend, model, &code, mode, Setup::default(), 1);
                run_j1(&vm, &mut cpu);
                rows(program, &units, &mut out);
            }
        }
        out.into_iter()
            .map(|r| (r.id, r.hash, r.clif))
            .collect::<Vec<_>>()
    };
    let (a, b) = (run(), run());
    assert!(!a.is_empty());
    for (x, y) in a.iter().zip(&b) {
        assert_eq!(x.0, y.0);
        assert_eq!(x.2, y.2, "{}: CLIF", x.0);
        assert_eq!(x.1, y.1, "{}: machine code", x.0);
    }
    assert_eq!(a.len(), b.len());
}
