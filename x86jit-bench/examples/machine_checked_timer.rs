//! A firmware-style timer read inside a udelay-style busy wait, the hot code
//! of a protected-mode operating system's boot that runs in the Checked class
//! (xj-to9.103): big real mode (CR0.PE = 0 with 4 GiB data caches) and
//! unpaged V86. The timer routine latches and reads a PIT-like counter through
//! ports 43h and 40h, served in process by a device handler, keeps its last
//! count and the elapsed ticks in memory through ES, and returns with RETD;
//! the busy wait calls it until a deadline passes.
//!
//! Arguments: steps per sample (default 4M), samples (default 3), optional
//! path (`bigreal`, `v86`; default both; `bigreal-bg` and `v86-bg` compile
//! the Checked blocks with background tier-up at T1 = 50, decision-34 J5e). Path `paged-after` runs the big
//! real loop to warm up, then a paged Flat32 register loop on the same vCPU
//! in calls of 64 steps, as a protected-mode operating system runs long
//! after its firmware (the in-block hook's cost per run). MACHINE32_MODEL=486 selects the
//! I80486Dx, otherwise the I80386. Prints host instructions per retired step
//! and, with `--features test-hooks`, dispatcher turns and lifts per retired
//! instruction.
use iced_x86::code_asm::*;
use iced_x86::{Code, Instruction};
use x86jit_core::{
    CpuModel, CpuState, DeviceContext, DeviceIo, DeviceRange, DeviceRequest, DeviceResult,
    ExceptionDelivery, Exit, Prot, RegionKind, SegmentCache, StepOptions, StepStop, Vcpu, Vm,
    VmConfig,
};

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
        let count = usage.assume_init().ri_instructions;
        assert_ne!(count, 0, "host instruction counter unavailable");
        count
    }
}
#[cfg(not(target_os = "macos"))]
fn instructions() -> u64 {
    0
}

const MEMORY: u64 = 0x20_0000;
const CODE_SEGMENT: u16 = 0x1000;
const WAIT: u64 = 0x100;
const TIMER: u64 = 0x200;
/// Big real: the last count and the ticks above the first megabyte, through
/// ES = 0 with a 4 GiB limit. V86: ES = 9000h, offsets 10h and 14h.
const BIG_LAST: u32 = 0x10_0000;
const V86_DATA: u16 = 0x9000;
const TSS: u64 = 0x3000;
const IO_MAP: u16 = 0x80;
/// The busy wait's deadline, in timer ticks.
const DELTA: u32 = 100;

/// A PIT-like counter 0: OUT 43h latches a count that falls by one every
/// four retired instructions; IN 40h returns its low byte, then its high.
#[derive(Default)]
pub struct Pit {
    latch: u16,
    high: bool,
    pub calls: u64,
}

impl DeviceIo for Pit {
    fn access(&mut self, request: &DeviceRequest, _: &mut DeviceContext<'_>) -> DeviceResult {
        self.calls += 1;
        match (request.address, request.value) {
            (0x43, _) => {
                self.latch = 0xffff - (request.position.retired_instructions / 4) as u16;
                self.high = false;
                DeviceResult::Handled(0)
            }
            (0x40, _) => {
                let byte = if self.high {
                    self.latch >> 8
                } else {
                    self.latch & 0xff
                };
                self.high = !self.high;
                DeviceResult::Handled(u64::from(byte))
            }
            _ => DeviceResult::Handled(0),
        }
    }
}

fn assemble(at: u64, build: impl FnOnce(&mut CodeAssembler)) -> Vec<u8> {
    let mut a = CodeAssembler::new(16).unwrap();
    build(&mut a);
    a.assemble(at).unwrap()
}

/// The code at CS:0 (the outer loop), CS:WAIT and CS:TIMER, as bytes at
/// those offsets.
pub fn program(v86: bool) -> [(u64, Vec<u8>); 3] {
    let segment = if v86 { u32::from(V86_DATA) } else { 0 };
    let (last, ticks) = if v86 {
        (0x10, 0x14)
    } else {
        (BIG_LAST, BIG_LAST + 4)
    };
    // Big real addresses the data through a 32-bit address size, with ECX
    // (the ES value, 0) as its base register.
    let at = |offset: u32| {
        if v86 {
            dword_ptr(offset).es()
        } else {
            dword_ptr(ecx + offset).es()
        }
    };
    let main = assemble(0, |a| {
        let mut top = a.create_label();
        a.set_label(&mut top).unwrap();
        a.call(WAIT).unwrap();
        a.dec(edi).unwrap();
        a.jne(top).unwrap();
        a.hlt().unwrap();
    });
    let wait = assemble(WAIT, |a| {
        let mut spin = a.create_label();
        let mut done = a.create_label();
        let mut check = a.create_label();
        a.add_instruction(Instruction::with_branch(Code::Call_rel32_32, TIMER).unwrap())
            .unwrap();
        a.mov(esi, eax).unwrap();
        a.add(esi, DELTA).unwrap();
        a.set_label(&mut spin).unwrap();
        a.call(check).unwrap();
        a.test(al, al).unwrap();
        a.jne(done).unwrap();
        a.pause().unwrap();
        a.jmp(spin).unwrap();
        a.set_label(&mut done).unwrap();
        a.ret().unwrap();
        a.set_label(&mut check).unwrap();
        a.add_instruction(Instruction::with_branch(Code::Call_rel32_32, TIMER).unwrap())
            .unwrap();
        a.sub(eax, esi).unwrap();
        a.test(eax, eax).unwrap();
        a.setg(al).unwrap();
        a.ret().unwrap();
    });
    let timer = assemble(TIMER, |a| {
        let mut skip = a.create_label();
        a.push(ebx).unwrap();
        a.mov(al, 0).unwrap();
        a.out(0x43, al).unwrap();
        a.in_(al, 0x40).unwrap();
        a.movzx(ebx, al).unwrap();
        a.in_(al, 0x40).unwrap();
        a.mov(ecx, segment).unwrap();
        a.mov(es, cx).unwrap();
        a.mov(edx, at(last)).unwrap();
        a.shl(eax, 8).unwrap();
        a.or(eax, ebx).unwrap();
        a.movzx(eax, ax).unwrap();
        a.mov(at(last), eax).unwrap();
        a.neg(eax).unwrap();
        a.add(eax, edx).unwrap();
        a.movzx(eax, ax).unwrap();
        a.cmp(eax, 0x8000).unwrap();
        a.jae(skip).unwrap();
        a.add(at(ticks), eax).unwrap();
        a.set_label(&mut skip).unwrap();
        a.mov(es, cx).unwrap();
        a.mov(eax, at(ticks)).unwrap();
        a.pop(ebx).unwrap();
        a.add_instruction(Instruction::with(Code::Retnd)).unwrap();
    });
    [(0, main), (WAIT, wait), (TIMER, timer)]
}

/// A Machine with the program loaded and the vCPU at CS:0 with EDI = `loops`;
/// with `jit`, the Cranelift backend and background tier-up at T1 = 50.
pub fn machine(model: CpuModel, v86: bool, loops: u32, jit: bool) -> (Vm, Vcpu) {
    let mut vm = if jit {
        let mut vm = Vm::with_backend(
            VmConfig::flat(MEMORY),
            Box::new(x86jit_cranelift::JitBackend::with_opt_level(
                x86jit_cranelift::OptLevel::Speed,
            )),
        );
        vm.set_tier_up_after(Some(50));
        vm.set_tier_up_background(true);
        vm
    } else {
        Vm::new(VmConfig::flat(MEMORY))
    };
    vm.set_cpu_model(model);
    vm.set_exception_delivery(ExceptionDelivery::Outward);
    vm.map(0, MEMORY as usize, Prot::RWX, RegionKind::Ram)
        .unwrap();
    vm.register_device_range(DeviceRange::Ports(0x40..0x44))
        .unwrap();
    let base = u64::from(CODE_SEGMENT) << 4;
    for (offset, bytes) in program(v86) {
        vm.write_bytes(base + offset, &bytes).unwrap();
    }
    let mut cpu = vm.new_vcpu();
    let data = if v86 { V86_DATA } else { 0 };
    cpu.cpu = CpuState::legacy_real_entry([CODE_SEGMENT, data, data, 0x2000, 0, 0]);
    cpu.cpu.gpr[4] = 0xfff0;
    cpu.cpu.gpr[7] = u64::from(loops);
    if v86 {
        // Unpaged V86 at IOPL 0: IN and OUT consult the TSS bitmap (SDM
        // Vol 1 §20.5.2 pp. 20-4-5; 80386 PRM §8.3.2 pp. 8-5-6), which
        // permits every port.
        cpu.cpu.legacy.cr0 = 1;
        cpu.cpu.legacy.cpl = 3;
        cpu.cpu.rflags_system |= 1 << 17;
        cpu.cpu.legacy.tr = x86jit_core::SystemSegment {
            selector: 0x28,
            cache: SegmentCache {
                base: TSS as u32,
                limit: u32::from(IO_MAP) + 0x2000,
                attributes: 0x8b,
                ..Default::default()
            },
            ..Default::default()
        };
        vm.write_bytes(TSS + 0x66, &IO_MAP.to_le_bytes()).unwrap();
        vm.write_bytes(TSS + u64::from(IO_MAP) + 0x2000, &[0xff])
            .unwrap();
    } else {
        // Big real: DS and ES keep 4 GiB limits from protected mode (SDM
        // Vol 3A §§12.9.1-12.9.2; decision-20).
        for cache in &mut cpu.cpu.legacy.segments[1..3] {
            cache.limit = u32::MAX;
            cache.attributes |= 0x8000;
        }
    }
    (vm, cpu)
}

/// `paged-after`: see the module comment.
fn paged_after(model: CpuModel, steps: u64, samples: usize) {
    const PD: u64 = 0x1f_0000;
    const PT: u64 = 0x1f_1000;
    const LOOP: u64 = 0x3_0000;
    let mut rates = vec![];
    for _ in 0..samples {
        let (vm, mut cpu) = machine(model, false, u32::MAX, false);
        let mut pit = Pit::default();
        // Two firmware runs: the first hands its ports off, the second
        // completes them in its blocks.
        for _ in 0..2 {
            cpu.run_steps_with_devices(&vm, 200_000, StepOptions::default(), Some(&mut pit))
                .unwrap();
        }
        // INC EAX; INC EBX; JMP $-4, at linear 30000h, identity-paged.
        vm.write_bytes(LOOP, &[0x40, 0x43, 0xeb, 0xfc]).unwrap();
        vm.write_bytes(PD, &(PT as u32 | 3).to_le_bytes()).unwrap();
        for page in 0..(MEMORY >> 12) as u32 {
            vm.write_bytes(PT + 4 * u64::from(page), &((page << 12) | 3).to_le_bytes())
                .unwrap();
        }
        cpu.cpu.rip = LOOP;
        cpu.cpu.legacy.cr3 = PD as u32;
        cpu.cpu.legacy.cr0 = 0x8000_0001;
        for (i, cache) in cpu.cpu.legacy.segments.iter_mut().enumerate() {
            *cache = SegmentCache {
                base: 0,
                limit: u32::MAX,
                attributes: if i == 0 { 0xc09b } else { 0xc093 },
                ..Default::default()
            };
        }
        cpu.invalidate_paging();
        let mut run = |n: u64| {
            for _ in 0..n / 64 {
                let r = cpu
                    .run_steps_with_devices(&vm, 64, StepOptions::default(), Some(&mut pit))
                    .unwrap();
                assert!(
                    matches!(r.stop(), StepStop::Exit(Exit::BudgetExhausted)),
                    "{:?}",
                    r.stop()
                );
            }
        };
        run(64_000);
        let before = instructions();
        run(steps);
        rates.push((instructions() - before) as f64 / steps as f64);
    }
    rates.sort_by(f64::total_cmp);
    println!(
        "paged-after {model:?}: host instructions/step median {:.1} (samples {:?})",
        rates[rates.len() / 2],
        rates.iter().map(|r| format!("{r:.1}")).collect::<Vec<_>>()
    );
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let steps: u64 = args.get(1).map_or(4_000_000, |s| s.parse().unwrap());
    let samples: usize = args.get(2).map_or(3, |s| s.parse().unwrap());
    let paths: Vec<&str> = match args.get(3).map(String::as_str) {
        Some(path) => vec![path],
        None => vec!["bigreal", "v86"],
    };
    let model = match std::env::var("MACHINE32_MODEL").as_deref() {
        Ok("486") => CpuModel::I80486Dx,
        _ => CpuModel::I80386,
    };
    for path in paths {
        if path == "paged-after" {
            paged_after(model, steps, samples);
            continue;
        }
        let jit = path.ends_with("-bg");
        let v86 = match path.trim_end_matches("-bg") {
            "bigreal" => false,
            "v86" => true,
            _ => panic!("unknown path {path}"),
        };
        let mut rates = vec![];
        for _ in 0..samples {
            let (vm, mut cpu) = machine(model, v86, u32::MAX, jit);
            let mut pit = Pit::default();
            // Warm-up.
            let warm = cpu
                .run_steps_with_devices(&vm, 200_000, StepOptions::default(), Some(&mut pit))
                .unwrap();
            assert!(
                matches!(warm.stop(), StepStop::Exit(Exit::BudgetExhausted)),
                "{:?}",
                warm.stop()
            );
            #[cfg(feature = "test-hooks")]
            Vcpu::take_machine_counters_for_test();
            let retired = cpu.retired_instructions();
            let calls = pit.calls;
            let before = instructions();
            let run = cpu
                .run_steps_with_devices(&vm, steps, StepOptions::default(), Some(&mut pit))
                .unwrap();
            let host = instructions() - before;
            assert!(
                matches!(run.stop(), StepStop::Exit(Exit::BudgetExhausted)),
                "{:?}",
                run.stop()
            );
            assert_eq!(run.steps(), steps);
            let retired = cpu.retired_instructions() - retired;
            let ticks = {
                let mut word = [0; 4];
                let at = if v86 {
                    (u64::from(V86_DATA) << 4) + 0x14
                } else {
                    u64::from(BIG_LAST) + 4
                };
                vm.read_bytes(at, &mut word).unwrap();
                u32::from_le_bytes(word)
            };
            assert!(ticks > 0, "the timer never advanced");
            #[cfg(feature = "test-hooks")]
            {
                let [blocks, _, lifts, ..] = Vcpu::take_machine_counters_for_test();
                eprintln!(
                    "{path}: turns/insn {:.4}  lifts/M steps {:.1}  port calls/insn {:.4}",
                    blocks as f64 / retired as f64,
                    lifts as f64 * 1e6 / steps as f64,
                    (pit.calls - calls) as f64 / retired as f64
                );
            }
            #[cfg(not(feature = "test-hooks"))]
            let _ = (calls, retired);
            rates.push(host as f64 / steps as f64);
        }
        rates.sort_by(f64::total_cmp);
        println!(
            "{path} {model:?}: host instructions/step median {:.1} (samples {:?})",
            rates[rates.len() / 2],
            rates.iter().map(|r| format!("{r:.1}")).collect::<Vec<_>>()
        );
    }
}
