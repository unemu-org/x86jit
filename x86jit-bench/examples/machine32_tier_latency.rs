//! Background tier-up latency on a stream of fresh hot code (xj-to9.109):
//! 32-bit protected-mode code at CPL 3 runs P phases in turn, each at its own
//! addresses. A phase first runs W lukewarm loops of L iterations (each one
//! block that reaches the threshold, requests a unit, and is not run again),
//! then a hot loop of K iterations whose body is two blocks. Every phase's
//! code is new, so its hot loop runs interpreted from its request until the
//! background worker's unit is published: the "no unit, awaiting" share of an
//! embedder's census.
//!
//! Arguments: P (default 1500), K (default 3000), W (default 0), L (default
//! 60), rounds (default 3), and `flat` or `seg` (default `seg`: CS, DS and SS
//! based at 1000h with byte-granular limits to 4 MiB, the Segmented class; `flat`:
//! zero bases and 4 GiB limits, Flat32). The background tier-up runs at
//! T1 = 50. `TIER_LATENCY_OPT=none` builds the backend at `OptLevel::None`,
//! `TIER_LATENCY_T1` sets another threshold, `TIER_LATENCY_WORKERS` the
//! backend's compile workers (xj-to9.111; default 1). Each round builds a fresh VM,
//! checks the final registers against the interpreter, and prints retired
//! instructions, seconds, guest MIPS and published units; with
//! `TIER_LATENCY_TIME=1` the worker's busy share of the run
//! (`TimeStats::background_compile_ns`, time accounting on; summed over the
//! compile workers, so it exceeds 100 with more than one); with
//! `--features test-hooks` the compiled share and the census's no-unit rows.
use iced_x86::code_asm::*;
use std::time::Instant;
use x86jit_core::{
    CpuMode, CpuModel, ExceptionDelivery, Exit, Prot, Reg, RegionKind, Vm, VmConfig,
};
use x86jit_cranelift::{JitBackend, OptLevel};

const MEMORY: u64 = 0x40_0000;
const BASE: u64 = 0x1000;
const CODE: u64 = 0x1_0000;

fn guest(p: u32, k: u32, w: u32, l: u32) -> Vec<u8> {
    let mut a = CodeAssembler::new(32).unwrap();
    for i in 0..p {
        for j in 0..w {
            let mut lw = a.create_label();
            a.mov(esi, l).unwrap();
            a.set_label(&mut lw).unwrap();
            a.add(ebp, (i * 64 + j + 1) as i32).unwrap();
            a.dec(esi).unwrap();
            a.jnz(lw).unwrap();
        }
        let mut top = a.create_label();
        let mut skip = a.create_label();
        a.mov(ecx, k).unwrap();
        a.set_label(&mut top).unwrap();
        a.add(eax, (2 * i + 1) as i32).unwrap();
        a.xor(ebx, eax).unwrap();
        a.test(eax, 2).unwrap();
        a.jz(skip).unwrap();
        a.inc(edx).unwrap();
        a.set_label(&mut skip).unwrap();
        a.dec(ecx).unwrap();
        a.jnz(top).unwrap();
    }
    a.hlt().unwrap();
    a.assemble(CODE).unwrap()
}

fn setup(code: &[u8], jit: bool, seg: bool) -> (Vm, x86jit_core::Vcpu) {
    let mut vm = if jit {
        let mut vm = Vm::with_backend(
            VmConfig::flat(MEMORY),
            Box::new(
                JitBackend::with_opt_level(
                    if std::env::var("TIER_LATENCY_OPT").as_deref() == Ok("none") {
                        OptLevel::None
                    } else {
                        OptLevel::Speed
                    },
                )
                .with_compile_workers(
                    std::env::var("TIER_LATENCY_WORKERS").map_or(1, |s| s.parse().unwrap()),
                ),
            ),
        );
        vm.set_tier_up_after(Some(
            std::env::var("TIER_LATENCY_T1").map_or(50, |s| s.parse().unwrap()),
        ));
        vm.set_tier_up_background(true);
        vm
    } else {
        Vm::new(VmConfig::flat(MEMORY))
    };
    vm.set_cpu_mode(CpuMode::Compat32);
    vm.set_cpu_model(CpuModel::I80386);
    vm.set_exception_delivery(ExceptionDelivery::Outward);
    vm.map(0, MEMORY as usize, Prot::RWX, RegionKind::Ram)
        .unwrap();
    let base = if seg { BASE } else { 0 };
    vm.write_bytes(base + CODE, code).unwrap();
    let mut cpu = vm.new_vcpu();
    cpu.cpu.legacy.cr0 = 1;
    cpu.cpu.legacy.cpl = 3;
    for (i, segment) in cpu.cpu.legacy.segments.iter_mut().enumerate() {
        segment.base = base as u32;
        segment.limit = if seg {
            0x3f_ffff - BASE as u32
        } else {
            u32::MAX
        };
        segment.attributes = (if i == 0 { 0x9b } else { 0x93 }) | 0x4000 | (3 << 5);
        segment.unusable = 0;
    }
    cpu.cpu.cs = 11;
    cpu.cpu.ds = 19;
    cpu.cpu.es = 19;
    cpu.cpu.ss = 27;
    cpu.set_a20_enabled(true);
    cpu.set_reg(Reg::Rip, CODE);
    cpu.set_reg(Reg::Rsp, 0x8000);
    (vm, cpu)
}

fn run(vm: &Vm, cpu: &mut x86jit_core::Vcpu) {
    // SDM Vol 2A HLT: CPL 3 stops at #GP(0).
    let exit = cpu.run(vm, None);
    assert!(
        matches!(exit, Exit::Exception { vector: 13, .. }),
        "{exit:?}"
    );
}

fn main() {
    let args: Vec<_> = std::env::args().collect();
    let arg = |i: usize, d: u32| args.get(i).map_or(d, |s| s.parse().unwrap());
    let (p, k, w, l) = (arg(1, 1500), arg(2, 3000), arg(3, 0), arg(4, 60));
    let rounds = arg(5, 3);
    let seg = args.get(6).is_none_or(|s| s != "flat");
    let time = std::env::var("TIER_LATENCY_TIME").as_deref() == Ok("1");
    let code = guest(p, k, w, l);
    assert!(CODE + code.len() as u64 + BASE < MEMORY);
    let (rvm, mut reference) = setup(&code, false, seg);
    let start = Instant::now();
    run(&rvm, &mut reference);
    let interp_s = start.elapsed().as_secs_f64();
    let retired = reference.retired_instructions();
    println!(
        "interp: retired {retired}, {interp_s:.3} s, {:.1} MIPS",
        retired as f64 / interp_s / 1e6
    );
    println!(
        "round,retired,seconds,mips,compiled_pct,cold_pct,awaiting_pct,\
         interpreter_only_pct,generation_moved_pct,units,worker_busy_pct"
    );
    for round in 0..rounds {
        let (mut vm, mut cpu) = setup(&code, true, seg);
        vm.set_time_accounting(time);
        let start = Instant::now();
        run(&vm, &mut cpu);
        let seconds = start.elapsed().as_secs_f64();
        assert_eq!(cpu.retired_instructions(), retired);
        for reg in [Reg::Rax, Reg::Rbx, Reg::Rdx, Reg::Rbp] {
            assert_eq!(cpu.reg(reg), reference.reg(reg));
        }
        let pct = |n: u64| 100.0 * n as f64 / retired as f64;
        // Compiled, then the no-unit rows: cold, awaiting (a request in
        // flight), interpreter only, generation moved.
        #[cfg(feature = "test-hooks")]
        let shares = {
            let c = cpu.machine_jit_counters_for_test();
            [
                pct(c.compiled_retired),
                pct(c.no_unit_retired[0]),
                pct(c.no_unit_retired[1]),
                pct(c.no_unit_retired[6]),
                pct(c.no_unit_retired[7]),
            ]
        };
        #[cfg(not(feature = "test-hooks"))]
        let shares = [0.0; 5];
        let _ = pct;
        let worker = vm.time_stats().background_compile_ns as f64 / 1e9;
        println!(
            "{round},{retired},{seconds:.4},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2},{},{:.0}",
            retired as f64 / seconds / 1e6,
            shares[0],
            shares[1],
            shares[2],
            shares[3],
            shares[4],
            vm.memory_stats().cache.tier_bg_published,
            100.0 * worker / seconds
        );
    }
}
