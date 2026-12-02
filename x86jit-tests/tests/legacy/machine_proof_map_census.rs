//! The proof-map census (`Vcpu::enable_proof_map_census_for_test`, bead
//! xj-to9.153): a paged loop through more code pages than a small paged
//! proof bound sweeps the map, and each lift of a block a sweep evicted
//! counts as a re-resolve.
use super::machine_j1_lockstep::{machine, Setup, Subject};
use x86jit_core::{CpuModel, Exit, MachineJitMode, ReliftCause, StepOptions, StepStop};
use x86jit_cranelift::JitBackend;

/// Code pages of the loop, each one block.
const PAGES: u32 = 48;
/// Its iterations.
const N: u64 = 8;
/// The paged proof bound under test.
const BOUND: usize = 16;
const LOOP: u32 = 0x60000;

/// 1000h: JMP 60000h. Page k at 60000h + k * 1000h: ADD EBX, k + 1; JMP to
/// the next page; the last page instead DEC EDI; JNZ 60000h; HLT.
fn program() -> (Vec<u8>, Vec<u8>) {
    let rel = |from: u32, to: u32| (to.wrapping_sub(from) as i32).to_le_bytes();
    let mut entry = vec![0xe9];
    entry.extend(rel(0x1005, LOOP));
    let mut pages = vec![0x90; (PAGES * 0x1000) as usize];
    for k in 0..PAGES {
        let at = (k * 0x1000) as usize;
        let here = LOOP + k * 0x1000;
        let mut block = vec![0x81, 0xc3];
        block.extend((k + 1).to_le_bytes());
        if k + 1 < PAGES {
            block.push(0xe9);
            block.extend(rel(here + 11, here + 0x1000));
        } else {
            block.extend([0x4f, 0x0f, 0x85]);
            block.extend(rel(here + 13, LOOP));
            block.push(0xf4);
        }
        pages[at..at + block.len()].copy_from_slice(&block);
    }
    (entry, pages)
}

fn cause(cause: ReliftCause) -> usize {
    ReliftCause::ALL.iter().position(|&c| c == cause).unwrap()
}

#[test]
fn a_loop_over_more_pages_than_the_bound_sweeps_and_re_resolves() {
    let (entry, pages) = program();
    let (vm, mut cpu) = machine(
        JitBackend::new(),
        CpuModel::I80486Dx,
        &entry,
        Subject::Mode(MachineJitMode::Off),
        Setup {
            paged: true,
            ..Setup::default()
        },
        1,
    );
    vm.write_bytes(u64::from(LOOP), &pages).unwrap();
    cpu.cpu.gpr[3] = 0;
    cpu.cpu.gpr[7] = N;
    assert!(cpu.proof_map_census_for_test().is_none(), "off by default");
    cpu.set_paged_proof_bound_for_test(BOUND);
    cpu.enable_proof_map_census_for_test();
    for _ in 0..1000 {
        let run = cpu.run_steps(&vm, 10_000, StepOptions::default()).unwrap();
        match run.stop() {
            StepStop::Exit(Exit::BudgetExhausted) => {}
            StepStop::Exit(Exit::Hlt) => break,
            other => panic!("{other:?}"),
        }
    }
    let sum = u64::from(PAGES * (PAGES + 1) / 2);
    assert_eq!(cpu.cpu.gpr[3], N * sum);
    let census = cpu.proof_map_census_for_test().unwrap();
    let report = census.report(5);
    let paged = census.paged.as_ref().unwrap();
    assert_eq!(paged.bound, BOUND, "{report}");
    assert!(paged.entries <= BOUND && paged.entries > 0, "{report}");
    assert!(paged.bytes > 0 && paged.bytes <= paged.budget, "{report}");
    assert!(paged.sweeps > 0, "{report}");
    assert!(paged.swept >= paged.sweeps, "{report}");
    assert!(paged.visited >= paged.swept, "{report}");
    assert!(paged.swept_hot <= paged.swept, "{report}");
    // Only sweeps remove for the bound.
    assert_eq!(
        paged.removed[cause(ReliftCause::Bound)],
        paged.swept,
        "{report}"
    );
    // Every block lifts first once; a block evicted by a sweep lifts again,
    // under the cause the relift diagnostics name.
    let lifts: u64 = paged.lifts.iter().sum();
    assert!(
        paged.lifts[cause(ReliftCause::First)] >= u64::from(PAGES),
        "{report}"
    );
    assert!(paged.reresolved > 0, "{report}");
    assert_eq!(
        paged.reresolved,
        paged.lifts[cause(ReliftCause::Bound)],
        "{report}"
    );
    assert!(paged.misses > 0 && lifts >= paged.misses, "{report}");
    // The program never runs unpaged.
    assert_eq!(
        census.unpaged.as_ref().unwrap().lifts.iter().sum::<u64>(),
        0,
        "{report}"
    );
    // Taking an interval restarts the counts, not the map.
    let taken = cpu.take_proof_map_census_for_test().unwrap();
    assert_eq!(taken, census);
    let after = cpu.proof_map_census_for_test().unwrap();
    let after_paged = after.paged.as_ref().unwrap();
    assert_eq!((after_paged.sweeps, after_paged.misses), (0, 0));
    assert_eq!(after_paged.entries, paged.entries);
}
