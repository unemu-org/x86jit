//! Counted short paged units and frequent borrowed-device/IRQ boundaries.
//! machine_entry [iterations=100000] [rounds=3] [short|boundaries].
use x86jit_core::{
    CpuModel, DeviceContext, DeviceIo, DeviceRange, DeviceRequest, DeviceResult, DeviceStop, Exit,
    Prot, RegionKind, StepOptions, StepStop, Vcpu, Vm, VmConfig,
};
use x86jit_cranelift::{JitBackend, OptLevel};

#[cfg(target_os = "macos")]
fn instructions() -> u64 {
    let mut usage = std::mem::MaybeUninit::<libc::rusage_info_v4>::uninit();
    // SAFETY: V4 writes the matching structure; success precedes the read.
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

fn setup(boundaries: bool) -> (Vm, Vcpu) {
    use iced_x86::code_asm::*;
    let mut vm = Vm::with_backend(
        VmConfig::flat(0x20000),
        Box::new(JitBackend::with_opt_level(OptLevel::None)),
    );
    vm.set_cpu_model(CpuModel::I80486Dx);
    vm.set_tier_up_after(Some(1));
    vm.set_tier_up_background(true);
    #[cfg(feature = "test-hooks")]
    vm.set_machine_jit_for_test(x86jit_core::MachineJitMode::Forced);
    vm.map(0, 0x20000, Prot::RWX, RegionKind::Ram).unwrap();
    vm.register_device_range(DeviceRange::Ports(0x80..0x81))
        .unwrap();
    // SDM Vol 3A §3.4.5: full-limit code/stack and data based at 8000h.
    vm.write_bytes(0x3008, &0x00cf_9b00_0000_ffffu64.to_le_bytes())
        .unwrap();
    vm.write_bytes(0x3010, &0x00cf_9300_0000_ffffu64.to_le_bytes())
        .unwrap();
    vm.write_bytes(0x3018, &0x00cf_9300_8000_ffffu64.to_le_bytes())
        .unwrap();
    // SDM Vol 3A §4.3: identity-mapped two-level paging, A/D initially clear.
    vm.write_bytes(0x1000, &0x2003u32.to_le_bytes()).unwrap();
    for page in 0..32u32 {
        vm.write_bytes(
            0x2000 + u64::from(page * 4),
            &((page * 4096) | 3).to_le_bytes(),
        )
        .unwrap();
    }
    vm.write_bytes(0x8000, &3u32.to_le_bytes()).unwrap();
    let mut a = CodeAssembler::new(32).unwrap();
    let mut labels: Vec<_> = (0..16).map(|_| a.create_label()).collect();
    for i in 0..labels.len() {
        a.set_label(&mut labels[i]).unwrap();
        // Four instructions per ordinary unit, linked within one code page.
        a.mov(ds, ax).unwrap();
        a.add(ebx, dword_ptr(esi)).unwrap();
        if boundaries {
            a.out(0x80, al).unwrap();
        }
        a.dec(ecx).unwrap();
        a.jne(labels[(i + 1) % labels.len()]).unwrap();
        a.hlt().unwrap();
    }
    vm.write_bytes(0x10000, &a.assemble(0x10000).unwrap())
        .unwrap();
    let mut cpu = vm.new_vcpu();
    cpu.cpu.rip = 0x10000;
    cpu.cpu.legacy.cr0 = 0x8000_0001;
    cpu.cpu.legacy.cr3 = 0x1000;
    cpu.cpu.legacy.gdtr.base = 0x3000;
    cpu.cpu.legacy.gdtr.limit = 0x1f;
    for (i, c) in cpu.cpu.legacy.segments.iter_mut().enumerate() {
        c.base = if i == 1 { 0x8000 } else { 0 };
        c.limit = u32::MAX;
        c.attributes = if i == 0 { 0x409b } else { 0x4093 };
        c.unusable = 0;
    }
    cpu.cpu.cs = 8;
    cpu.cpu.ss = 0x10;
    cpu.cpu.ds = 0x18;
    cpu.cpu.gpr[0] = 0x18;
    cpu.cpu.gpr[4] = 0xf000;
    cpu.cpu.flags.if_ = boundaries;
    (vm, cpu)
}

#[derive(Default)]
struct Device(u64);
impl DeviceIo for Device {
    fn access(&mut self, _: &DeviceRequest, context: &mut DeviceContext<'_>) -> DeviceResult {
        self.0 += 1;
        context.set_intr(self.0 & 1 != 0);
        DeviceResult::Handled(0)
    }
}

fn run(vm: &Vm, cpu: &mut Vcpu, n: u64, boundaries: bool) {
    cpu.cpu.rip = 0x10000;
    cpu.cpu.gpr[1] = n;
    cpu.cpu.gpr[3] = 0;
    let before = cpu.retired_instructions();
    if boundaries {
        let mut device = Device::default();
        let mut steps = 0;
        let mut irq_ready = 0;
        loop {
            let result = cpu
                .run_steps_with_devices(vm, 23, StepOptions::default(), Some(&mut device))
                .unwrap();
            steps += result.steps();
            match result.stop() {
                StepStop::Exit(Exit::BudgetExhausted) => {}
                StepStop::Exit(Exit::Device(DeviceStop::IntrReady)) => {
                    assert_eq!(steps, 5 * (device.0 - 1) + 3);
                    irq_ready += 1;
                    cpu.set_intr(false);
                }
                StepStop::Exit(Exit::Hlt) => break,
                stop => panic!("{stop:?}"),
            }
        }
        assert_eq!(device.0, n);
        assert_eq!(irq_ready, n.div_ceil(2));
        assert_eq!(steps, 5 * n + 1);
    } else {
        assert!(matches!(cpu.run(vm, None), Exit::Hlt));
    }
    assert_eq!(cpu.cpu.gpr[3], 3 * n);
    assert_eq!(
        cpu.retired_instructions() - before,
        (if boundaries { 5 } else { 4 }) * n + 1
    );
}

fn main() {
    let args: Vec<_> = std::env::args().collect();
    let n: u64 = args.get(1).map_or(100_000, |s| s.parse().unwrap());
    let rounds: usize = args.get(2).map_or(3, |s| s.parse().unwrap());
    assert!(n > 0 && n <= u64::from(u32::MAX) / 3);
    let boundaries = match args.get(3).map(String::as_str).unwrap_or("short") {
        "short" => false,
        "boundaries" => true,
        other => panic!("unknown cell {other}"),
    };
    println!("cell,round,retired,host_per_step");
    for round in 0..rounds {
        let (vm, mut cpu) = setup(boundaries);
        run(&vm, &mut cpu, 1024, boundaries);
        let before = cpu.retired_instructions();
        let host = instructions();
        run(&vm, &mut cpu, n, boundaries);
        let host = instructions() - host;
        let retired = cpu.retired_instructions() - before;
        println!(
            "{},{round},{retired},{:.3}",
            if boundaries { "boundaries" } else { "short" },
            host as f64 / retired as f64
        );
    }
}
