//! Interpreted Machine loops with a borrowed device handler and an exact deadline.
//! The retained segment-cache and paging fixtures follow machine32_loops::setup.
//! Arguments: steps, rounds, backend (plain/none/cold/50), work (alu/vga),
//! optional model/path substring. `cold` keeps admission active below its
//! threshold; `50` detects whether that configuration still refuses compilation.
//! Every cell asserts zero compiled units. Host counts use macOS ri_instructions;
//! on Linux, count the process externally with perf stat -e instructions:u.
use x86jit_core::*;
use x86jit_cranelift::{JitBackend, OptLevel};

#[path = "dispatch_support/usage.rs"]
mod usage;

struct Timer {
    steps: u64,
    stores: u64,
}
impl DeviceIo for Timer {
    fn access(&mut self, r: &DeviceRequest, c: &mut DeviceContext<'_>) -> DeviceResult {
        if r.space == DeviceSpace::Port {
            c.set_deadline(DeviceDeadline::Steps(self.steps)).unwrap();
        } else {
            self.stores += 1;
        }
        DeviceResult::Handled(0)
    }
}

fn setup(model: CpuModel, path: &str, backend: &str, vga: bool) -> (Vm, Vcpu) {
    let config = VmConfig::flat(1 << 32);
    let mut vm = if backend == "plain" {
        Vm::sparse(config).unwrap()
    } else {
        Vm::with_backend_sparse(
            config,
            Box::new(JitBackend::with_opt_level(OptLevel::Speed)),
        )
        .unwrap()
    };
    vm.set_tier_up_after(match backend {
        "cold" => Some(u32::MAX),
        "50" => Some(50),
        _ => None,
    });
    vm.set_tier_up_background(false);
    vm.set_cpu_model(model);
    vm.set_exception_delivery(ExceptionDelivery::Outward);
    vm.map(0, 0xa0000, Prot::RWX, RegionKind::Ram).unwrap();
    vm.map(0xa0000, 0x10000, Prot::RW, RegionKind::Trap)
        .unwrap();
    vm.map(0xb0000, 0x50000, Prot::RWX, RegionKind::Ram)
        .unwrap();
    vm.register_device_range(DeviceRange::Ports(0x80..0x81))
        .unwrap();
    vm.register_device_range(DeviceRange::Mmio(0xa0000..0xb0000))
        .unwrap();
    let real = path == "real16";
    let flat = path.starts_with("flat");
    let paged = path.contains("paged");
    let bytes = if vga {
        vec![
            0xe4,
            0x80,
            0x89,
            if real { 0x04 } else { 0x06 },
            0x40,
            0xeb,
            0xfb,
        ]
    } else {
        vec![0xe4, 0x80, 0x40, 0x01, 0xc3, 0x31, 0xda, 0x4f, 0xeb, 0xf8]
    };
    vm.write_bytes(0xf8000, &bytes).unwrap();
    if paged {
        vm.write_bytes(0x1000, &0x2003u32.to_le_bytes()).unwrap();
        for page in 0..256u32 {
            vm.write_bytes(
                0x2000 + u64::from(page * 4),
                &((page * 4096) | 3).to_le_bytes(),
            )
            .unwrap();
        }
    }
    let mut cpu = vm.new_vcpu();
    cpu.cpu = CpuState::legacy_real_entry([0xf800, if vga { 0xa000 } else { 0 }, 0, 0, 0, 0]);
    cpu.set_a20_enabled(true);
    if !real {
        cpu.cpu.legacy.cr0 = if paged { 0x80000001 } else { 1 };
        cpu.cpu.legacy.cr3 = 0x1000;
        cpu.cpu.cs = 8;
        cpu.cpu.ds = 16;
        cpu.cpu.ss = 16;
        for (i, segment) in cpu.cpu.legacy.segments.iter_mut().enumerate() {
            segment.base = if i == 0 && !flat { 0xf8000 } else { 0 };
            segment.limit = if i == 0 && !flat { 0xffff } else { u32::MAX };
            segment.attributes = if i == 0 { 0x409b } else { 0x4093 };
            segment.unusable = 0;
        }
    }
    cpu.set_reg(Reg::Rsi, if real { 0 } else { 0xa0000 });
    cpu.set_reg(Reg::Rip, if flat { 0xf8000 } else { 0 });
    (vm, cpu)
}

fn main() {
    let args: Vec<_> = std::env::args().collect();
    let steps: u64 = args.get(1).map_or(1_000_000, |s| s.parse().unwrap());
    let rounds: usize = args.get(2).map_or(3, |s| s.parse().unwrap());
    let backend = args.get(3).map_or("none", String::as_str);
    let work = args.get(4).map_or("alu", String::as_str);
    let filter = args.get(5).map_or("", String::as_str);
    println!("model,path,backend,work,round,steps,retired,stores,host_per_step");
    for (name, model) in [
        ("286", CpuModel::I80286),
        ("386", CpuModel::I80386),
        ("486", CpuModel::I80486Dx),
    ] {
        for path in ["real16", "protected32", "paged32", "flat32", "flat-paged32"] {
            if (name == "286" && path != "real16") || !format!("{name}/{path}").contains(filter) {
                continue;
            }
            let (vm, mut cpu) = setup(model, path, backend, work == "vga");
            let start = if path.starts_with("flat") { 0xf8000 } else { 0 };
            let mut timer = Timer {
                steps: 10000,
                stores: 0,
            };
            let warm = cpu
                .run_steps_with_devices(&vm, 10100, StepOptions::default(), Some(&mut timer))
                .unwrap();
            assert_eq!(warm.steps(), 10000, "{:?}", warm.stop());
            for round in 0..rounds {
                cpu.set_reg(Reg::Rip, start);
                timer.steps = steps;
                timer.stores = 0;
                let retired = cpu.retired_instructions();
                let before = usage::retired();
                let run = cpu
                    .run_steps_with_devices(
                        &vm,
                        steps + 100,
                        StepOptions::default(),
                        Some(&mut timer),
                    )
                    .unwrap();
                let host = usage::retired() - before;
                assert_eq!(run.steps(), steps, "{:?}", run.stop());
                assert_eq!(
                    vm.memory_stats().backend.compiled_units_total,
                    0,
                    "unexpected compilation"
                );
                let retired = cpu.retired_instructions() - retired;
                assert_eq!(retired, steps);
                println!(
                    "{name},{path},{backend},{work},{round},{steps},{retired},{},{:.6}",
                    timer.stores,
                    host as f64 / steps as f64
                );
            }
        }
    }
}
