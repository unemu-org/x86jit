//! First-use and replay cost of 1,024 distinct Machine blocks.
//! Arguments: blocks (default 1024), rounds (default 3), optional class,
//! optional uses (otherwise 1, 5, 20, 100). Setup is outside the counters.
use iced_x86::code_asm::*;
use x86jit_core::{
    CpuModel, CpuState, ExceptionDelivery, Exit, Prot, RegionKind, StepOptions, StepStop, Vcpu, Vm,
    VmConfig,
};

const CODE: u64 = 0x10000;
const SIZE: u64 = 0x40000;
const DATA: u32 = 0x6000;

#[derive(Clone, Copy, Debug)]
enum Class {
    Real16,
    Flat32,
    Paged32,
    Paged16,
}
impl Class {
    fn name(self) -> &'static str {
        match self {
            Self::Real16 => "real16",
            Self::Flat32 => "flat32",
            Self::Paged32 => "paged32",
            Self::Paged16 => "paged16",
        }
    }
    fn short(self) -> bool {
        matches!(self, Self::Real16 | Self::Paged16)
    }
    fn paged(self) -> bool {
        matches!(self, Self::Paged32 | Self::Paged16)
    }
}

fn setup(class: Class, blocks: u32, uses: u32) -> (Vm, Vcpu) {
    assert!((1..=1024).contains(&blocks));
    let mut vm = Vm::new(VmConfig::flat(SIZE));
    vm.map(0, SIZE as usize, Prot::RWX, RegionKind::Ram)
        .unwrap();
    vm.set_cpu_model(CpuModel::I80386);
    vm.set_exception_delivery(ExceptionDelivery::Outward);
    for i in 0..blocks {
        let at = u64::from(i) * 32;
        let mut a = CodeAssembler::new(if class.short() { 16 } else { 32 }).unwrap();
        let mut body = a.create_label();
        if class.short() {
            a.mov(cx, uses).unwrap();
        } else {
            a.mov(ecx, uses).unwrap();
        }
        a.set_label(&mut body).unwrap();
        if class.short() {
            a.add(ax, 1).unwrap();
            a.xor(bx, ax).unwrap();
            a.add(word_ptr(DATA as u16), ax).unwrap();
            a.dec(cx).unwrap();
        } else {
            a.add(eax, 1).unwrap();
            a.xor(ebx, eax).unwrap();
            a.add(dword_ptr(DATA), eax).unwrap();
            a.dec(ecx).unwrap();
        }
        a.jne(body).unwrap();
        let target = if i + 1 == blocks { 0x9000 } else { at + 32 };
        a.jmp(if class.short() { target } else { CODE + target })
            .unwrap();
        let bytes = a
            .assemble(if class.short() { at } else { CODE + at })
            .unwrap();
        assert!(bytes.len() <= 32);
        vm.write_bytes(CODE + at, &bytes).unwrap();
    }
    if class.paged() {
        // SDM Vol 3A §4.3: present, writable, user-accessible mappings.
        vm.write_bytes(0x1000, &0x2007u32.to_le_bytes()).unwrap();
        for page in 0..SIZE as u32 / 4096 {
            vm.write_bytes(
                0x2000 + u64::from(page * 4),
                &((page * 4096) | 7).to_le_bytes(),
            )
            .unwrap();
        }
    }
    let mut cpu = vm.new_vcpu();
    if matches!(class, Class::Real16) {
        cpu.cpu = CpuState::legacy_real_entry([0x1000, 0, 0, 0, 0, 0]);
    } else {
        // SDM Vol 3A §3.4.5: retained segment caches and default sizes.
        cpu.cpu.legacy.cr0 = if class.paged() { 0x80000001 } else { 1 };
        cpu.cpu.legacy.cr3 = 0x1000;
        cpu.cpu.legacy.cpl = if class.paged() { 3 } else { 0 };
        cpu.cpu.cs = if class.paged() { 11 } else { 8 };
        cpu.cpu.ds = if class.paged() { 19 } else { 16 };
        cpu.cpu.es = cpu.cpu.ds;
        cpu.cpu.ss = cpu.cpu.ds;
        for (i, cache) in cpu.cpu.legacy.segments.iter_mut().enumerate() {
            cache.base = if class.short() && i == 0 {
                CODE as u32
            } else {
                0
            };
            cache.limit = if class.short() { 0xffff } else { u32::MAX };
            cache.attributes = (if i == 0 { 0x9b } else { 0x93 })
                | (u16::from(cpu.cpu.legacy.cpl) << 5)
                | if class.short() { 0 } else { 0x4000 };
            cache.unusable = 0;
        }
        cpu.cpu.rip = if class.short() { 0 } else { CODE };
    }
    cpu.cpu.gpr[4] = 0x8000;
    (vm, cpu)
}

#[cfg(target_os = "macos")]
fn instructions() -> u64 {
    let mut usage = std::mem::MaybeUninit::<libc::rusage_info_v4>::uninit();
    // SAFETY: V4 initializes the matching structure on success.
    unsafe {
        assert_eq!(
            libc::proc_pid_rusage(
                libc::getpid(),
                libc::RUSAGE_INFO_V4,
                usage.as_mut_ptr().cast()
            ),
            0
        );
        let count = usage.assume_init().ri_instructions;
        assert_ne!(count, 0, "host instruction counter unavailable");
        count
    }
}
#[cfg(not(target_os = "macos"))]
fn instructions() -> u64 {
    0
}

fn main() {
    if cfg!(debug_assertions) {
        eprintln!("run with --release");
        std::process::exit(1);
    }
    let args: Vec<_> = std::env::args().collect();
    let blocks = args.get(1).map_or(1024, |s| s.parse().unwrap());
    let rounds = args.get(2).map_or(3, |s| s.parse().unwrap());
    assert!(args.len() <= 5 && rounds > 0);
    if !cfg!(target_os = "macos") {
        eprintln!("host instruction counter unavailable; instruction columns are zero");
    }
    println!("class,uses,round,blocks,steps,cold_per_step,warm_per_step");
    for class in [Class::Real16, Class::Flat32, Class::Paged32, Class::Paged16] {
        if args.get(3).is_some_and(|s| s != class.name()) {
            continue;
        }
        for uses in [1u32, 5, 20, 100] {
            if args
                .get(4)
                .is_some_and(|s| s.parse::<u32>().unwrap() != uses)
            {
                continue;
            }
            for round in 0..rounds {
                let (vm, mut cpu) = setup(class, blocks, uses);
                let initial = cpu.cpu.clone();
                let steps = u64::from(blocks) * (2 + 5 * u64::from(uses));
                let mut samples = [0; 2];
                let mut expected = None;
                for sample in &mut samples {
                    cpu.cpu = initial.clone();
                    vm.write_bytes(u64::from(DATA), &[0; 4]).unwrap();
                    let retired = cpu.retired_instructions();
                    let before = instructions();
                    let run = cpu.run_steps(&vm, steps, StepOptions::default()).unwrap();
                    *sample = instructions() - before;
                    assert_eq!(run.steps(), steps);
                    assert!(
                        matches!(run.stop(), StepStop::Exit(Exit::BudgetExhausted)),
                        "{run:?}"
                    );
                    assert_eq!(cpu.retired_instructions() - retired, steps);
                    let mut data = [0; 4];
                    vm.read_bytes(u64::from(DATA), &mut data).unwrap();
                    let n = u64::from(blocks) * u64::from(uses);
                    let mask = if class.short() {
                        0xffff
                    } else {
                        u64::from(u32::MAX)
                    };
                    let xor = match n & 3 {
                        0 => n,
                        1 => 1,
                        2 => n + 1,
                        _ => 0,
                    };
                    assert_eq!(cpu.cpu.gpr[0], n & mask);
                    assert_eq!(cpu.cpu.gpr[3], xor & mask);
                    assert_eq!(cpu.cpu.gpr[1], 0);
                    assert_eq!(
                        u64::from(u32::from_le_bytes(data)),
                        (n * (n + 1) / 2) & mask
                    );
                    assert_eq!(
                        cpu.cpu.rip,
                        if class.short() { 0x9000 } else { CODE + 0x9000 }
                    );
                    let result = (format!("{:?}", cpu.cpu), data);
                    if let Some(expected) = &expected {
                        assert_eq!(&result, expected);
                    } else {
                        expected = Some(result);
                    }
                }
                println!(
                    "{},{uses},{round},{blocks},{steps},{:.3},{:.3}",
                    class.name(),
                    samples[0] as f64 / steps as f64,
                    samples[1] as f64 / steps as f64
                );
            }
        }
    }
}
