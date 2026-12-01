//! A 32-bit paged CPL-3 routine that rewrites a table of 256 words
//! (xj-to9.116): stores beside live code, or on a page without code.
//! Arguments: passes (default 20,000), rounds (default 3), `interp`, `bg`
//! (T1 = 50, background) or, with `--features test-hooks`, `forced`, then
//! `same` or `other` for the table's page, and the stores per pass (default
//! 256). Prints host instructions and nanoseconds per retired instruction.
use iced_x86::code_asm::*;
use std::time::Instant;
use x86jit_core::{
    CpuMode, CpuModel, ExceptionDelivery, Exit, Prot, Reg, RegionKind, Vcpu, Vm, VmConfig,
};
use x86jit_cranelift::{JitBackend, OptLevel};

const CODE: u32 = 0x4000;
const SIZE: u64 = 0x20000;

#[cfg(target_os = "macos")]
fn instructions() -> u64 {
    let mut usage = std::mem::MaybeUninit::<libc::rusage_info_v4>::uninit();
    // SAFETY: V4 writes the matching structure, read only after success.
    unsafe {
        assert_eq!(
            libc::proc_pid_rusage(
                libc::getpid(),
                libc::RUSAGE_INFO_V4,
                usage.as_mut_ptr().cast()
            ),
            0
        );
        usage.assume_init().ri_instructions
    }
}
#[cfg(not(target_os = "macos"))]
fn instructions() -> u64 {
    0
}

fn setup(mode: &str, same: bool, passes: u32, stores: u32) -> (Vm, Vcpu) {
    let config = VmConfig::flat(SIZE);
    let mut vm = if mode == "interp" {
        Vm::new(config)
    } else {
        let mut vm = Vm::with_backend(
            config,
            Box::new(JitBackend::with_opt_level(OptLevel::Speed)),
        );
        vm.set_tier_up_after(Some(50));
        vm.set_tier_up_background(true);
        #[cfg(feature = "test-hooks")]
        if mode == "forced" {
            vm.set_machine_jit_for_test(x86jit_core::MachineJitMode::Forced);
        }
        vm
    };
    vm.set_cpu_mode(CpuMode::Compat32);
    vm.set_cpu_model(CpuModel::I80486Dx);
    vm.set_exception_delivery(ExceptionDelivery::Outward);
    vm.map(0, SIZE as usize, Prot::RWX, RegionKind::Ram)
        .unwrap();
    let table = if same { CODE + 0x800 } else { CODE + 0x1800 };
    let mut a = CodeAssembler::new(32).unwrap();
    let (mut top, mut next) = (a.create_label(), a.create_label());
    a.set_label(&mut top).unwrap();
    a.mov(esi, table).unwrap();
    a.mov(ecx, stores).unwrap();
    a.set_label(&mut next).unwrap();
    a.add(eax, 0x1235).unwrap();
    a.mov(word_ptr(esi), ax).unwrap();
    a.add(esi, 2).unwrap();
    a.dec(ecx).unwrap();
    a.jne(next).unwrap();
    a.dec(edi).unwrap();
    a.jne(top).unwrap();
    a.hlt().unwrap();
    let code = a.assemble(u64::from(CODE)).unwrap();
    vm.write_bytes(u64::from(CODE), &code).unwrap();
    // Identity pages, user and writable (SDM Vol 3A §5.3).
    vm.write_bytes(0x1000, &0x2067u32.to_le_bytes()).unwrap();
    for page in 0..(SIZE / 4096) as u32 {
        vm.write_bytes(
            0x2000 + u64::from(4 * page),
            &((page << 12) | 0x67).to_le_bytes(),
        )
        .unwrap();
    }
    let mut cpu = vm.new_vcpu();
    cpu.cpu.legacy.cr0 = 0x8000_0001;
    cpu.cpu.legacy.cr3 = 0x1000;
    cpu.cpu.legacy.cpl = 3;
    for (i, segment) in cpu.cpu.legacy.segments.iter_mut().enumerate() {
        segment.base = 0;
        segment.limit = u32::MAX;
        segment.attributes = (if i == 0 { 0x9b } else { 0x93 }) | 0x4060;
        segment.unusable = 0;
    }
    cpu.set_a20_enabled(true);
    cpu.set_reg(Reg::Rip, u64::from(CODE));
    cpu.set_reg(Reg::Rdi, u64::from(passes));
    cpu.set_reg(Reg::Rsp, 0x9000);
    (vm, cpu)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let arg = |i: usize, default: &'static str| args.get(i).map_or(default, String::as_str);
    let passes: u32 = arg(1, "20000").parse().unwrap();
    let rounds: u32 = arg(2, "3").parse().unwrap();
    let (mode, page) = (arg(3, "interp"), arg(4, "same"));
    let stores: u32 = arg(5, "256").parse().unwrap();
    println!("mode,page,stores,round,retired,host_per_step,ns_per_step");
    for round in 0..rounds {
        let (vm, mut cpu) = setup(mode, page == "same", passes, stores);
        let host = instructions();
        let start = Instant::now();
        let exit = cpu.run(&vm, None);
        let seconds = start.elapsed().as_secs_f64();
        let host = instructions() - host;
        // SDM Vol 2A HLT: #GP(0) at CPL 3, without retiring.
        assert!(
            matches!(exit, Exit::Exception { vector: 13, .. }),
            "{exit:?}"
        );
        let retired = cpu.retired_instructions();
        assert_eq!(retired, (u64::from(stores) * 5 + 4) * u64::from(passes));
        println!(
            "{mode},{page},{stores},{round},{retired},{:.1},{:.2}",
            host as f64 / retired as f64,
            seconds * 1e9 / retired as f64
        );
    }
}
