//! Paged string units: short/long REP and non-REP index loops.
//! Arguments: iterations (default 2000), rounds (default 3).
#[path = "dispatch_support/usage.rs"]
mod usage;
use iced_x86::code_asm::*;
use x86jit_core::{
    CpuModel, ExceptionDelivery, Exit, Prot, RegionKind, StepOptions, StepStop, Vm, VmConfig,
};
use x86jit_cranelift::{JitBackend, OptLevel};

fn code(bits: u32, work: &str) -> (Vec<u8>, u64) {
    let mut a = CodeAssembler::new(bits).unwrap();
    let mut top = a.create_label();
    a.set_label(&mut top).unwrap();
    a.mov(esi, 0x6000u32).unwrap();
    a.mov(edi, 0x7000u32).unwrap();
    let elements = match work {
        "rep-short" => 8,
        "rep-long" => 512,
        _ => 1,
    };
    a.mov(ecx, elements as u32).unwrap();
    match work {
        "rep-short" | "rep-long" => a.rep().movsw(),
        "lods" => a.lodsw(),
        _ => a.stosw(),
    }
    .unwrap();
    a.dec(ebp).unwrap();
    a.jne(top).unwrap();
    a.hlt().unwrap();
    (a.assemble(0x1000).unwrap(), elements)
}

fn main() {
    if cfg!(debug_assertions) {
        eprintln!("use --release");
        std::process::exit(1);
    }
    let args: Vec<_> = std::env::args().collect();
    let n: u64 = args.get(1).map_or(2000, |s| s.parse().unwrap());
    let rounds: usize = args.get(2).map_or(3, |s| s.parse().unwrap());
    assert!(n > 0 && n <= u32::MAX as u64 && rounds > 0);
    println!("workload,path,round,steps,retired,host_per_step");
    for bits in [16, 32] {
        for segmented in [false, true] {
            if bits == 16 && !segmented {
                continue;
            }
            for user in [false, true] {
                for background in [false, true] {
                    for work in ["rep-short", "rep-long", "lods", "stos"] {
                        let (code, elements) = code(bits, work);
                        let mut vm = Vm::with_backend(
                            VmConfig::flat(0x40000),
                            Box::new(JitBackend::with_opt_level(OptLevel::Speed)),
                        );
                        vm.map(0, 0x40000, Prot::RWX, RegionKind::Ram).unwrap();
                        vm.set_cpu_model(CpuModel::I80486Dx);
                        vm.set_exception_delivery(ExceptionDelivery::Outward);
                        vm.set_tier_up_after(background.then_some(50));
                        vm.set_tier_up_background(background);
                        vm.write_bytes(0x1000, &code).unwrap();
                        vm.write_bytes(0x3000, &0x4007u32.to_le_bytes()).unwrap();
                        for page in 0..64u32 {
                            vm.write_bytes(
                                0x4000 + u64::from(page) * 4,
                                &((page * 4096) | 7).to_le_bytes(),
                            )
                            .unwrap();
                        }
                        let base = if segmented { 0x10000 } else { 0 };
                        vm.write_bytes(base + 0x6000, &[0x5a; 1024]).unwrap();
                        let mut cpu = vm.new_vcpu();
                        cpu.cpu.legacy.cr0 = 0x8000_0001;
                        cpu.cpu.legacy.cr3 = 0x3000;
                        cpu.cpu.legacy.cpl = if user { 3 } else { 0 };
                        cpu.cpu.cs = if user { 11 } else { 8 };
                        cpu.cpu.ds = if user { 19 } else { 16 };
                        cpu.cpu.es = cpu.cpu.ds;
                        cpu.cpu.ss = cpu.cpu.ds;
                        for (i, cache) in cpu.cpu.legacy.segments.iter_mut().enumerate() {
                            cache.base = if i == 1 || i == 2 { base as u32 } else { 0 };
                            cache.limit = u32::MAX;
                            cache.attributes = (if i == 0 { 0x9b } else { 0x93 })
                                | if bits == 32 || i != 0 { 0x4000 } else { 0 }
                                | if user { 0x60 } else { 0 };
                        }
                        for round in 0..=rounds {
                            let count = if round == 0 { 1000 } else { n };
                            cpu.cpu.rip = 0x1000;
                            cpu.cpu.gpr[5] = count;
                            cpu.cpu.gpr[0] = 0x5a5a;
                            let before = cpu.retired_instructions();
                            let host = usage::retired();
                            let result = cpu
                                .run_steps(&vm, count * (elements + 5) + 1, StepOptions::default())
                                .unwrap();
                            let host = usage::retired() - host;
                            let retired = cpu.retired_instructions() - before;
                            assert!(matches!(
                                result.stop(),
                                StepStop::Exit(Exit::Hlt | Exit::Exception { vector: 13, .. })
                            ));
                            let halt = u64::from(!user);
                            assert_eq!(retired, count * 6 + halt);
                            assert_eq!(result.steps(), count * (elements + 5) + halt);
                            let mut value = [0; 2];
                            vm.read_bytes(base + 0x7000, &mut value).unwrap();
                            if work == "lods" {
                                assert_eq!(cpu.cpu.gpr[0] as u16, 0x5a5a);
                            } else {
                                assert_eq!(value, [0x5a; 2]);
                            }
                            if round > 0 {
                                println!(
                                    "{work},paged{bits}-{}-cpl{}{},{} ,{}, {},{:.6}",
                                    if segmented { "seg" } else { "flat" },
                                    if user { 3 } else { 0 },
                                    if background { "-bg" } else { "" },
                                    round - 1,
                                    result.steps(),
                                    retired,
                                    host as f64 / result.steps() as f64
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}
