//! Paged Segmented and V86 proofs under the reduced paging identity
//! (xj-to9.104, decision-20 amendment of 2026-11-29): the identity names the
//! CS cache, the SS cache (Segmented, whose lift bakes it) or SS.B (Checked
//! and V86) and EFLAGS.VM, and every DS, ES, FS and GS operand is a live
//! check of the live cache. Each program runs on two machines, one with the
//! reduced identity and one with the complete stamp and its baked data
//! segments (`Vcpu::set_complete_paged_identity_for_test`), which must agree
//! after every call.
use x86jit_core::{CpuModel, Exit, StepOptions, StepStop, Vcpu, Vm};
use x86jit_tests::paged_churn;

const MODELS: [CpuModel; 2] = [CpuModel::I80386, CpuModel::I80486Dx];
// Step budgets per call, in turn: single steps, short slices, a whole block
// and more, so a call ends at every position of a block.
const SCHEDULE: [u64; 10] = [1, 2, 3, 7, 13, 64, 997, 5, 4096, 100_000];

/// Runs the program `make` builds on two machines, the reduced paging
/// identity against the complete one, for about `total` steps or until it
/// exits, comparing the step result, the registers, the retired count and
/// the RAM after every call. Returns each machine's paged lifts.
fn lockstep(what: &str, make: &dyn Fn() -> (Vm, Vcpu), total: u64) -> [u64; 2] {
    let (vm_a, mut a) = make();
    let (vm_b, mut b) = make();
    b.set_complete_paged_identity_for_test(true);
    let size = paged_churn::MEMORY as usize;
    let (mut ram_a, mut ram_b) = (vec![0; size], vec![0; size]);
    let mut steps = 0;
    let mut call = 0;
    'run: loop {
        for &budget in &SCHEDULE {
            let ra = a.run_steps(&vm_a, budget, StepOptions::default());
            let rb = b.run_steps(&vm_b, budget, StepOptions::default());
            let at = format!("{what}: call {call}, budget {budget}");
            assert_eq!(format!("{ra:?}"), format!("{rb:?}"), "{at}");
            assert_eq!(format!("{:?}", a.cpu), format!("{:?}", b.cpu), "{at}");
            assert_eq!(a.retired_instructions(), b.retired_instructions(), "{at}");
            vm_a.read_bytes(0, &mut ram_a).unwrap();
            vm_b.read_bytes(0, &mut ram_b).unwrap();
            assert!(ram_a == ram_b, "{at}: RAM differs");
            call += 1;
            let run = ra.unwrap();
            steps += run.steps();
            let exited = !matches!(run.stop(), StepStop::Exit(Exit::BudgetExhausted));
            if exited || steps >= total {
                break 'run;
            }
        }
    }
    [a.paging_cache_for_test().2, b.paging_cache_for_test().2]
}

// The segment-reload loops of `machine32_paged_churn` (`seg16:T`,
// `v86seg:T`): 16-bit code at CPL 3 (paged Segmented) and in V86 at IOPL 3
// that loads DS and ES from 256 pairs at distinct bases each iteration, with
// near and far calls and DS, ES and SS operands. The complete identity lifts
// the loop under every pair; the reduced one lifts it once per code segment.
#[test]
fn paged_segment_reload_loops_match_the_complete_identity() {
    for model in MODELS {
        for v86 in [false, true] {
            let what = format!("{model:?} v86={v86}");
            let make = move || paged_churn::setup_segments(model, 3000, 256, v86);
            let [reduced, complete] = lockstep(&what, &make, u64::MAX);
            assert!(
                reduced * 20 < complete,
                "{what}: {reduced} lifts against {complete}"
            );
        }
    }
}

// `paged_churn::setup_segment_faults`: the same reload loop, with data and
// stack segments whose limits and types fault after the reload: a 7Fh DS
// limit, expand-down DS limits and a null DS (#GP(0), SDM Vol 3A §§3.4.2,
// 6.3); a word at offset FFFFh through DS and ES, past a 64 KiB bound and
// an expand-down segment's with B clear, within one with B set (§3.4.5.1);
// a 67h 32-bit offset of 12340h in 16-bit code; a small ES
// limit, expand-down ES and a read-only ES under a read-modify-write
// (§§3.4.5.1, 6.4), and SS with a 7FFFh limit or an expand-down limit at
// the stack pointer, with B clear and set (#SS(0), §6.3), plus CLI at CPL 3
// and IOPL 0 (#GP(0), Vol 2A CLI). In V86 at IOPL 0 (SDM Vol 3B §20.2.7):
// CLI, PUSHF and INT n (#GP(0)), and a word at offset FFFFh and the 67h
// offset (#GP(0), §20.1.1). A ring-0 handler skips each faulting
// instruction, so one block runs under every segment set, faulting or not,
// at every position.
#[test]
fn paged_segment_faults_after_reloads_match_the_complete_identity() {
    for model in MODELS {
        for v86 in [false, true] {
            let what = format!("{model:?} v86={v86}");
            let make = move || paged_churn::setup_segment_faults(model, v86);
            let [reduced, complete] = lockstep(&what, &make, 400_000);
            assert!(
                reduced < complete,
                "{what}: {reduced} lifts against {complete}"
            );
            // Both handlers ran: the program faults as intended.
            let (vm, mut cpu) = make();
            cpu.run_steps(&vm, 20_000, StepOptions::default()).unwrap();
            let mut counts = [0; 8];
            vm.read_bytes(paged_churn::FAULT_COUNTERS, &mut counts)
                .unwrap();
            let gp = u32::from_le_bytes(counts[..4].try_into().unwrap());
            let ss = u32::from_le_bytes(counts[4..].try_into().unwrap());
            assert!(gp > 100, "{what}: {gp} #GP");
            assert_eq!(ss > 100, !v86, "{what}: {ss} #SS");
        }
    }
}
