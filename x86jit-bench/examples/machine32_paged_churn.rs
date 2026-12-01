//! The paged TLB-churn loop of `x86jit_tests::paged_churn` (xj-to9.70): a
//! ring-0 kernel loop over more data pages than the TLB holds, with INVLPG,
//! CR0.TS toggles, a V86 round trip and a second data selector per iteration.
//! Arguments: iterations (default 200k), rounds (default 3), and `rotate` or
//! `rotate128` for the variants that reload DS, ES, FS and GS from a table of
//! 32 or 128 flat and non-flat selector sets each iteration (xj-to9.75; the
//! 128 sets outrun the 64 retained paged identities), `wide:B:K` (B blocks
//! under K CR3 values), `stores:B:S` and `datastores:B:S` (B blocks, a store
//! every S to a data word beside the code or on a page without code,
//! xj-to9.85), `contexts:B:N` (B resident blocks, then N ES data segments
//! in turn, N Segmented stamps before xj-to9.104), and
//! `seg16:T` and `v86seg:T` (16-bit code at CPL 3 or in V86 that loads DS
//! and ES from T pairs at distinct bases each iteration, xj-to9.104).
//! `blocks:B:I` selects B blocks of I instructions and reports lifts per loop
//! with `--features test-hooks`; `unpaged:B:I` selects the same blocks without
//! paging. `proofs` cycles 40,000 paged blocks. Append `-bg` to select background
//! compilation for any cell. Prints host instructions per retired guest
//! instruction and, with `--features
//! test-hooks`, the relift diagnostics and lifts per thousand retired.
use std::time::Instant;
use x86jit_core::{CpuModel, Exit};
use x86jit_tests::paged_churn;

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

// A variant named by the third argument.
#[derive(Clone, Copy)]
enum Variant {
    Churn(u32),
    // `wide:B:K`: B blocks under K CR3 values.
    Wide(u32, u32),
    Blocks(u32, u32),
    // `stores:B:S` / `datastores:B:S`: B blocks, a store every S.
    Stores(u32, u32, paged_churn::Stores),
    // `contexts:B:N`: B resident blocks, N Segmented stamps in turn.
    Contexts(u32, u32),
    // `os16`: ring 0, V86 and 16-bit CPL 3 in each iteration.
    Os16,
    FarGate,
    Denied,
    StringRun,
    // `seg16:T` / `v86seg:T`: T DS and ES pairs, CPL 3 or V86.
    Segments(u32, bool),
}

fn variant(arg: Option<&str>) -> Variant {
    let arg = arg.map(|s| s.strip_suffix("-bg").unwrap_or(s));
    let Some(arg) = arg else {
        return Variant::Churn(paged_churn::FIXED);
    };
    let numbers = |rest: &str| -> (u32, u32) {
        let mut parts = rest.split(':').map(|p| p.parse().unwrap());
        (parts.next().unwrap(), parts.next().unwrap())
    };
    if let Some(rest) = arg
        .strip_prefix("blocks:")
        .or_else(|| arg.strip_prefix("unpaged:"))
    {
        let (b, i) = numbers(rest);
        return Variant::Blocks(b, i);
    }
    if let Some(rest) = arg.strip_prefix("wide:") {
        let (b, k) = numbers(rest);
        return Variant::Wide(b, k);
    }
    if let Some(rest) = arg.strip_prefix("stores:") {
        let (b, s) = numbers(rest);
        return Variant::Stores(b, s, paged_churn::Stores::CodePage);
    }
    if let Some(rest) = arg.strip_prefix("datastores:") {
        let (b, s) = numbers(rest);
        return Variant::Stores(b, s, paged_churn::Stores::Data);
    }
    if let Some(rest) = arg.strip_prefix("contexts:") {
        let (b, n) = numbers(rest);
        return Variant::Contexts(b, n);
    }
    if let Some(rest) = arg.strip_prefix("seg16:") {
        return Variant::Segments(rest.parse().unwrap(), false);
    }
    if let Some(rest) = arg.strip_prefix("v86seg:") {
        return Variant::Segments(rest.parse().unwrap(), true);
    }
    match arg {
        "rotate" => Variant::Churn(paged_churn::ROTATE),
        "rotate128" => Variant::Churn(paged_churn::ROTATE_MANY),
        "os16" => Variant::Os16,
        "fargate" => Variant::FarGate,
        "denied" => Variant::Denied,
        "strings" => Variant::StringRun,
        "proofs" => Variant::Wide(40_000, 1),
        _ => Variant::Churn(paged_churn::FIXED),
    }
}

fn main() {
    #[cfg(feature = "test-hooks")]
    {
        let mask = std::env::args().nth(4).map_or(0, |s| s.parse().unwrap());
        x86jit_core::interp::without_paged_optimizations_for_test(mask, bench);
    }
    #[cfg(not(feature = "test-hooks"))]
    bench();
}

fn bench() {
    let args: Vec<String> = std::env::args().collect();
    let n: u32 = args.get(1).map_or(200_000, |s| s.parse().unwrap());
    let rounds: usize = args.get(2).map_or(3, |s| s.parse().unwrap());
    let background = args.get(3).is_some_and(|s| s.ends_with("-bg"));
    let variant = variant(args.get(3).map(String::as_str));
    let unpaged = args.get(3).is_some_and(|s| s.starts_with("unpaged:"));
    let workload = match (variant, args.get(3)) {
        (Variant::Churn(paged_churn::ROTATE), _) => "paged-churn-rotate",
        (Variant::Churn(paged_churn::ROTATE_MANY), _) => "paged-churn-rotate128",
        (Variant::Churn(_), _) => "paged-churn",
        (_, Some(arg)) => arg.as_str(),
        (_, None) => unreachable!(),
    };
    println!(
        "workload,round,iterations,retired,seconds,mips,host_per_step,lifts_per_k,lifts_per_loop"
    );
    for round in 0..rounds {
        let model = CpuModel::I80486Dx;
        let (vm, mut cpu) = match variant {
            Variant::Blocks(blocks, width) => {
                if !cfg!(feature = "test-hooks") {
                    eprintln!("blocks cells require test-hooks");
                    std::process::exit(2);
                }
                if unpaged {
                    paged_churn::setup_unpaged_blocks(model, n, blocks, width)
                } else {
                    paged_churn::setup_blocks(model, n, blocks, width, 1)
                }
            }
            Variant::Wide(blocks, directories) => {
                paged_churn::setup_wide(model, n, blocks, directories)
            }
            Variant::Stores(blocks, stride, stores) => {
                paged_churn::setup_stores(model, n, blocks, stride, stores)
            }
            Variant::Contexts(blocks, stamps) => {
                paged_churn::setup_contexts(model, n, blocks, stamps)
            }
            Variant::Churn(rotate) => paged_churn::setup_with(model, n, rotate),
            Variant::Os16 => paged_churn::setup_os16(model, n),
            Variant::FarGate => paged_churn::setup_far_gate(model, n),
            Variant::Denied => paged_churn::setup_denied(model, n),
            Variant::StringRun => paged_churn::setup_string_run(model, n),
            Variant::Segments(tuples, v86) => paged_churn::setup_segments(model, n, tuples, v86),
        };
        let vm = if std::env::var_os("PAGED_CHURN_JIT").is_some() {
            let backend =
                x86jit_cranelift::JitBackend::with_opt_level(x86jit_cranelift::OptLevel::None);
            let mut compiled = vm.fork_with_backend(Box::new(backend)).unwrap();
            compiled.set_tier_up_after(Some(1));
            compiled.set_tier_up_background(true);
            #[cfg(feature = "test-hooks")]
            compiled.set_machine_jit_for_test(x86jit_core::MachineJitMode::Forced);
            let mut next = compiled.new_vcpu();
            next.cpu = cpu.cpu;
            cpu = next;
            compiled
        } else if background {
            let backend =
                x86jit_cranelift::JitBackend::with_opt_level(x86jit_cranelift::OptLevel::Speed);
            let mut compiled = vm.fork_with_backend(Box::new(backend)).unwrap();
            compiled.set_tier_up_after(Some(50));
            compiled.set_tier_up_background(true);
            let mut next = compiled.new_vcpu();
            next.cpu = cpu.cpu.clone();
            cpu = next;
            compiled
        } else {
            vm
        };
        #[cfg(feature = "test-hooks")]
        {
            vm.relift_diagnostics(!matches!(variant, Variant::Blocks(..)));
            x86jit_core::Vcpu::take_machine_counters_for_test();
        }
        let host_before = instructions();
        let start = Instant::now();
        #[allow(unused_mut)]
        let mut loop_lifts: Vec<u64> = Vec::new();
        let mut exit = if let Variant::Blocks(blocks, width) = variant {
            for _ in 0..n {
                #[cfg(feature = "test-hooks")]
                let before = cpu.paging_cache_for_test().2;
                let steps = u64::from(blocks) * u64::from(width) + 6;
                assert_eq!(
                    cpu.run_steps(&vm, steps, Default::default())
                        .unwrap()
                        .steps(),
                    steps
                );
                #[cfg(feature = "test-hooks")]
                loop_lifts.push(if unpaged {
                    x86jit_core::Vcpu::take_machine_counters_for_test()[2]
                } else {
                    cpu.paging_cache_for_test().2 - before
                });
            }
            cpu.run(&vm, None)
        } else {
            cpu.run(&vm, None)
        };
        while let Exit::PortIo { dir, .. } = exit {
            if dir == x86jit_core::PortDir::In {
                cpu.complete_port_in(0x5a);
            }
            exit = cpu.run(&vm, None);
        }
        let seconds = start.elapsed().as_secs_f64();
        let host = instructions() - host_before;
        assert!(matches!(exit, Exit::Hlt), "{exit:?}");
        let retired = cpu.retired_instructions();
        match variant {
            Variant::Blocks(blocks, width) => assert_eq!(
                retired,
                (u64::from(blocks) * u64::from(width) + 6) * u64::from(n) + 1
            ),
            Variant::Wide(blocks, _) => {
                assert_eq!(retired, paged_churn::expected_retired_wide(n, blocks));
            }
            Variant::Stores(blocks, stride, _) => {
                assert_eq!(
                    retired,
                    paged_churn::expected_retired_stores(n, blocks, stride)
                );
            }
            Variant::Contexts(blocks, _) => {
                assert_eq!(retired, paged_churn::expected_retired_contexts(n, blocks));
            }
            Variant::Segments(_, v86) => {
                assert_eq!(retired, paged_churn::expected_retired_segments(n, v86));
            }
            Variant::Os16 | Variant::FarGate | Variant::StringRun | Variant::Denied => {
                let mut word = [0; 4];
                vm.read_bytes(paged_churn::MONITOR_COUNTER, &mut word)
                    .unwrap();
                assert_eq!(u32::from_le_bytes(word), n);
            }
            Variant::Churn(rotate) => {
                assert_eq!(retired, paged_churn::expected_retired_with(n, rotate));
                assert_eq!(cpu.cpu.gpr[5] as u32, paged_churn::expected_sum(n));
            }
        }
        #[allow(unused_mut, unused_assignments)]
        let mut lifts = 0;
        #[cfg(feature = "test-hooks")]
        {
            lifts = x86jit_core::Vcpu::take_machine_counters_for_test()[2];
            if unpaged {
                lifts += loop_lifts.iter().sum::<u64>();
            }
            if round == 0 {
                eprintln!("{}", vm.relift_diagnostics(true));
                if unpaged {
                    let (now, peak) = cpu.take_proof_bytes_for_test();
                    eprintln!("unpaged proofs: {now} bytes now, peak {peak}");
                } else {
                    let (now, peak, count) = cpu.take_paged_proof_bytes_for_test();
                    let index = cpu.paged_proof_index_bytes_for_test();
                    eprintln!(
                        "paged proofs: {count}, {now} bytes now ({} per proof), peak {peak}; \
                     source index {index} bytes ({} per proof)",
                        now / count.max(1),
                        index / count.max(1)
                    );
                }
            }
        }
        println!(
            "{workload},{round},{n},{retired},{seconds:.6},{:.3},{:.1},{:.3},{}",
            retired as f64 / seconds / 1e6,
            host as f64 / retired as f64,
            lifts as f64 * 1000.0 / retired as f64,
            loop_lifts
                .iter()
                .map(u64::to_string)
                .collect::<Vec<_>>()
                .join(";")
        );
    }
}
