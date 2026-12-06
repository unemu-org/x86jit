//! Compiled Machine blocks in the Machine turn (decision-29, J1): the entry
//! contract, the call, and the conversion of its return into the walk result
//! the interpreted walk of the same block returns. Admitted only by the
//! test-only [`MachineJitMode`]; production runs never reach this module.
use super::*;
use crate::code_lifetime::MachineTarget;
use crate::interp::legacy::machine_jit;
use crate::interp::legacy::Progress;
mod far;

use crate::jit_abi::{
    MemCtx, RET_CHAIN, RET_CONTINUE, RET_LINK, RET_MACHINE_BOUNDARY, RET_MACHINE_DEFER,
    RET_MACHINE_FAR_RESULT, RET_MACHINE_STOP, RET_MACHINE_STRING, RET_MACHINE_STRING_CHAIN,
    RET_RETURN_MISS,
};

use crate::jit_abi::machine::HELPER_DEFER;

#[cfg(any(test, feature = "test-hooks"))]
mod chain_end_census;
#[cfg(any(test, feature = "test-hooks"))]
pub use chain_end_census::ChainEndCensus;
#[cfg(feature = "test-hooks")]
pub use chain_end_census::{ChainEndStats, LastTransfer};
#[cfg(any(test, feature = "test-hooks"))]
mod segment_census;
#[cfg(any(test, feature = "test-hooks"))]
pub use segment_census::SegmentCensus;
#[cfg(feature = "test-hooks")]
pub use segment_census::{SegmentRow, SegmentStart, SmcCensus};

/// Which compiled Machine units a VM admits (decision-29 §9). `Off` is the only
/// value production code can hold; the others are set by
/// `Vm::set_machine_jit_for_test` or, with `test-hooks`, the
/// `X86JIT_TEST_MACHINE_JIT` environment variable (`forced`, `delayed:N`,
/// `scripted:SEED`).
#[doc(hidden)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MachineJitMode {
    /// No compiled Machine unit is ever entered.
    #[default]
    Off,
    /// Mode 2: every eligible block compiles synchronously at its first
    /// execution and is entered from then on.
    Forced,
    /// Mode 3: as `Forced`, but a unit is entered only after this many more
    /// eligible turns of its block: publication lands mid-run.
    Delayed(u32),
    /// Mode 4: no generated code. A scripted unit completes a prefix of the
    /// block on the interpreter and returns CONTINUE, DEFER(c) or STOP(c)
    /// chosen from this seed, at every ordinal over a run.
    Scripted(u64),
}

impl MachineJitMode {
    /// The mode named by `X86JIT_TEST_MACHINE_JIT`, read once per process.
    pub(crate) fn from_environment() -> Self {
        #[cfg(all(feature = "environment", any(test, feature = "test-hooks")))]
        {
            static MODE: std::sync::OnceLock<MachineJitMode> = std::sync::OnceLock::new();
            *MODE.get_or_init(|| {
                let Some(value) = crate::environment::test_machine_jit() else {
                    return MachineJitMode::Off;
                };
                let (name, arg) = value.split_once(':').unwrap_or((value.as_str(), ""));
                match name {
                    "forced" => MachineJitMode::Forced,
                    "delayed" => MachineJitMode::Delayed(arg.parse().unwrap_or(1)),
                    "scripted" => MachineJitMode::Scripted(arg.parse().unwrap_or(1)),
                    _ => MachineJitMode::Off,
                }
            })
        }
        #[cfg(not(all(feature = "environment", any(test, feature = "test-hooks"))))]
        MachineJitMode::Off
    }
}

/// Compiled-Machine counters (decision-29 §10 item 2): what compiled units did,
/// so that a forced witness can show it was not vacuous.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MachineJitCounters {
    /// Units this vCPU published: compiled synchronously (modes 2-3), or
    /// compiled by the background worker (production tier-up) and published
    /// when this vCPU drained the completion (`drain`). A unit another vCPU
    /// published, entered here through the shared map, is not counted.
    pub compiled: u64,
    /// Compiled (or scripted) units entered.
    pub entries: u64,
    /// Instructions completed by compiled (or scripted) code.
    pub compiled_retired: u64,
    /// `RET_CONTINUE` returns.
    pub continues: u64,
    /// `RET_MACHINE_STOP` returns.
    pub stops: u64,
    /// `RET_MACHINE_DEFER` returns at an instruction the lowering does not complete.
    pub unconditional_defers: u64,
    /// `RET_MACHINE_DEFER` returns from an access helper.
    pub helper_defers: u64,
    /// Defers at ordinal 0.
    pub defers_at_zero: u64,
    /// How the deferred suffixes ended: completed, a handoff or exit outcome,
    /// an MMIO exit, an exception, another exit.
    pub suffix: [u64; 5],
    /// Turns of an admitted block (E2) that ran the interpreted walk because
    /// another entry condition (E3-E8) failed.
    pub refused: u64,
    /// Units retired: released blocks, a cleared map, a changed code lifetime.
    pub retired: u64,
    /// Compiled-to-compiled transfers without a turn (decision-31).
    pub chained: u64,
    /// Why each compiled turn's last block was the last, indexed by the
    /// `CHAIN_END_*` constants (decision-31 §8 done-when 1).
    pub chain_ends: [u64; CHAIN_ENDS],
    /// Run-time defers by cause (decision-32 §9 done-when 1), named by
    /// [`Self::DEFER_CAUSE_NAMES`].
    pub defer_causes: [u64; machine_jit::CAUSES],
    /// Instructions completed by compiled (or scripted) code at CPL 3.
    pub compiled_retired_cpl3: u64,
    /// Compiled (or scripted) entries with paging on.
    pub paged_entries: u64,
    /// Turns that ran the interpreted walk because an entry condition failed,
    /// by the first failing condition, named by [`Self::REFUSAL_NAMES`]: the
    /// class tests (E2; a block outside the ordinary walk by whether it holds
    /// a string instruction, a port access, or neither), then E3-E10 in the
    /// order `machine_progress` tests them. The E3-E10 entries, from
    /// [`Self::FIRST_ENTRY_REFUSAL`] on, sum to [`Self::refused`].
    pub refusals: [u64; REFUSALS],
    /// Turns of an admitted, eligible block that ran the interpreted walk
    /// because it had no unit to enter, named by [`Self::NO_UNIT_NAMES`].
    pub no_unit: [u64; NO_UNITS],
    /// The instructions the interpreted walks of [`Self::refusals`]' turns
    /// retired, row by row. Counted, as `refusals` is, only with test-hooks;
    /// zero without.
    pub refusals_retired: [u64; REFUSALS],
    /// The instructions the interpreted walks of [`Self::no_unit`]'s turns
    /// retired, row by row. Counted, as `no_unit` is, only with test-hooks;
    /// zero without.
    pub no_unit_retired: [u64; NO_UNITS],
    /// Steps compiled string singletons took (xj-to9.76), one per element.
    pub string_steps: u64,
    /// DEFERs in a chained Segmented block (decision-34 §7, J5a note 8):
    /// whose rest the interpreter walked in the same turn, every proof of
    /// it the live caches' (`stale_proofs`), and those that ended the turn
    /// at the deferred instruction instead. Counted only with test-hooks;
    /// zero without.
    pub chained_defers: [u64; 2],
    /// Paged transfers validated by the cross-page fetch-TLB check.
    pub cross_page_follows: u64,
    /// MOV/POP data-segment loads whose completed unit chained onward.
    /// Counted only with test-hooks; zero without.
    pub chained_loads: u64,
    #[cfg(any(test, feature = "test-hooks"))]
    pub compiled_far_calls: u64,
    #[cfg(any(test, feature = "test-hooks"))]
    pub compiled_far_returns: u64,
    #[cfg(any(test, feature = "test-hooks"))]
    pub far_chains: u64,
    /// Compiled entries into a string singleton.
    #[cfg(any(test, feature = "test-hooks"))]
    pub string_entries: u64,
    /// Transfers from a completed compiled string to a compiled successor.
    #[cfg(any(test, feature = "test-hooks"))]
    pub string_chains: u64,
}

/// Entry refusals (`MachineJitCounters::refusals`): E2's class tests, then
/// E3 by its cause, E4, E5 by its input, E6-E8, and the paged entry's three
/// tests (decision-32 §2).
// Read by the test-only census alone (`Vcpu::refusal`, `walk_refusal`).
#[cfg_attr(not(any(test, feature = "test-hooks")), allow(dead_code))]
mod refuse {
    pub(super) const REFUSE_SEGMENT_CLASS: usize = 0;
    pub(super) const REFUSE_CPL: usize = 1;
    pub(super) const REFUSE_WALK_STRING: usize = 2;
    pub(super) const REFUSE_WALK_PORT: usize = 3;
    pub(super) const REFUSE_WALK: usize = 4;
    pub(super) const REFUSE_TRAP_FLAG: usize = 5;
    pub(super) const REFUSE_SHADOW: usize = 6;
    pub(super) const REFUSE_IRQ_PENDING: usize = 7;
    pub(super) const REFUSE_DEVICE_INTR: usize = 8;
    pub(super) const REFUSE_ONE_STEP_OTHER: usize = 9;
    pub(super) const REFUSE_BUDGET: usize = 10;
    pub(super) const REFUSE_RETRY: usize = 11;
    pub(super) const REFUSE_TASK: usize = 12;
    pub(super) const REFUSE_PENDING_IO: usize = 13;
    pub(super) const REFUSE_FETCH_POLICY: usize = 14;
    pub(super) const REFUSE_MXCSR: usize = 15;
    pub(super) const REFUSE_RF: usize = 16;
    pub(super) const REFUSE_PAGE_CROSSING: usize = 17;
    pub(super) const REFUSE_PAGED_BUSY: usize = 18;
    pub(super) const REFUSE_PAGED_PROOF: usize = 19;
    pub(super) const REFUSALS: usize = 20;
}
use refuse::*;

/// Why an eligible block had no unit (`MachineJitCounters::no_unit`).
const NO_UNIT_COLD: usize = 0;
const NO_UNIT_AWAITING: usize = 1;
const NO_UNIT_FAILED: usize = 2;
const NO_UNIT_DEMOTED: usize = 3;
const NO_UNIT_DELAYED: usize = 4;
/// Counting toward T1 again after the backend refused the request as busy.
const NO_UNIT_BUSY: usize = 5;
/// xj-to9.109: the slot waits, as "awaiting" does, but no request of its key
/// is in flight: the key is interpreter-only after a deterministic compile
/// failure until its bytes change ...
const NO_UNIT_SUPPRESSED: usize = 6;
/// ... or a code write moved the proof generation past the one this turn's
/// proofs were reconciled to, and the claim was refused.
const NO_UNIT_RACED: usize = 7;
const NO_UNITS: usize = 8;

/// The churn census's names of the no-unit rows
/// (`MachineJitCounters::NO_UNIT_NAMES`).
#[cfg(feature = "test-hooks")]
const CHURN_NO_UNIT: [&str; NO_UNITS] = [
    "no unit: cold",
    "no unit: awaiting",
    "no unit: failed",
    "no unit: demoted page",
    "no unit: delayed",
    "no unit: busy recount",
    "no unit: interpreter only",
    "no unit: generation moved",
];

/// Test-only: note the page of this turn's block in the churn census, and
/// whether a unit it knows lives there, for the turn's walk
/// (`Vcpu::census_retired`).
#[cfg(feature = "test-hooks")]
#[cold]
#[inline(never)]
fn churn_turn(
    churn: &mut crate::churn::ChurnCensus,
    cpu: &CpuState,
    paging: Option<&super::paging::State>,
    context: MachineContext,
    ir: &IrBlock,
) {
    let page = block_bus(cpu, paging, context, ir)
        .map_or(u64::MAX, |bus| bus >> crate::memory::CODE_PAGE_BITS);
    churn.pending = Some((page, page != u64::MAX && churn.unit_page(page)));
}

/// Test-only tally of a missing unit (`MachineJitCounters::no_unit`) in
/// `$counters`, and the row the turn's walk retires into in `$row`
/// (`Compiling::row`), which exists only with test-hooks.
macro_rules! tally_no_unit {
    ($counters:expr, $row:expr, $index:expr) => {
        #[cfg(any(test, feature = "test-hooks"))]
        {
            $counters.no_unit[$index] += 1;
            *$row = Some((REFUSALS + $index) as u8);
        }
        #[cfg(not(any(test, feature = "test-hooks")))]
        let _ = (&$counters, $index);
    };
}

// After `tally_no_unit`, which `enter` expands.
mod admit;
mod chain;
mod enter;
mod publish;
use admit::*;
use chain::*;
use enter::*;
pub(super) use enter::{capture_admitted, capture_context, capture_lift, captures};
pub(super) use publish::drain;

/// Chain-end reasons (decision-31 §8): the edge's budget test, the dispatch
/// word, the execution epoch, the flags compare, an empty slot (`RET_LINK`),
/// a return-ring miss, an unchained exit (`RET_CONTINUE`, or a `RET_CHAIN`
/// with no chain started: chains off or the cold epilogue), DEFER, STOP, and
/// a paged target without a validated fetch translation (decision-32 §4).
const CHAIN_END_BUDGET: usize = 0;
const CHAIN_END_WORD: usize = 1;
const CHAIN_END_EPOCH: usize = 2;
const CHAIN_END_FLAGS: usize = 3;
const CHAIN_END_EMPTY_SLOT: usize = 4;
const CHAIN_END_RETURN_MISS: usize = 5;
const CHAIN_END_UNCHAINED: usize = 6;
const CHAIN_END_DEFER: usize = 7;
const CHAIN_END_STOP: usize = 8;
/// A paged target whose fetch translation was not validated.
const CHAIN_END_PAGE: usize = 9;
/// xj-to9.79: a CLI/STI or POPF whose outcome the next boundary must see
/// (`RET_MACHINE_BOUNDARY`).
const CHAIN_END_BOUNDARY: usize = 10;
/// A string stopped at an element boundary.
const CHAIN_END_STRING: usize = 11;
const STRING_EDGE: u64 = 1 << 63;
/// Private segment result for an unequal edge, never a compiled-block code.
const UNEQUAL_EDGE: u64 = u64::MAX;
/// An invalid native return that must not be mistaken for `UNEQUAL_EDGE`.
const INVALID_SEGMENT_RETURN: u64 = u64::MAX - 1;
const CHAIN_ENDS: usize = 12;

impl MachineJitCounters {
    /// The names of [`Self::defer_causes`]' entries, in order.
    pub const DEFER_CAUSE_NAMES: [&'static str; machine_jit::CAUSES] = [
        "tlb miss",
        "rights",
        "clean write",
        "page crossing",
        "device or hole",
        "ac gate",
        "segment",
        "other",
        "load: descriptor read",
        "load: fault",
        "load: accessed clear",
        "load: leaves flat32",
    ];

    /// The names of [`Self::refusals`]' entries, in order.
    pub const REFUSAL_NAMES: [&'static str; REFUSALS] = [
        "E2 segment class",
        "E2 cpl 1 or 2",
        "E2 walk: string",
        "E2 walk: port io",
        "E2 walk: other",
        "E3 trap flag",
        "E3 sti or ss shadow",
        "E3 irq pending",
        "E3 device intr",
        "E3 other one-step",
        "E4 budget",
        "E5 retry",
        "E5 task switch",
        "E5 pending io",
        "E6 fetch policy",
        "E7 mxcsr",
        "E8 rf",
        "E9 page crossing",
        "E9 paged transaction",
        "E10 paged proof",
    ];

    /// The index of the first E3-E10 entry of [`Self::refusals`].
    pub const FIRST_ENTRY_REFUSAL: usize = REFUSE_TRAP_FLAG;

    /// The names of [`Self::no_unit`]'s entries, in order.
    pub const NO_UNIT_NAMES: [&'static str; NO_UNITS] = [
        "cold",
        "awaiting",
        "failed",
        "demoted",
        "delayed",
        "busy recount",
        "interpreter only",
        "generation moved",
    ];

    /// The names of [`Self::chain_ends`]' entries, in order.
    pub const CHAIN_END_NAMES: [&'static str; CHAIN_ENDS] = [
        "budget",
        "word",
        "epoch",
        "flags",
        "empty slot",
        "return miss",
        "unchained",
        "defer",
        "stop",
        "page",
        "boundary",
        "string",
    ];
}

/// The blocks a compiled turn completed before its last one (decision-31
/// §2.3): the dispatcher charges `prefix` first, then handles the result as
/// that of `ir`, the last block.
pub(super) struct Chain {
    pub(super) prefix: u64,
    pub(super) ir: Arc<IrBlock>,
}

/// A slot a `RET_LINK` left to fill (decision-31 §2.4): published by the next
/// compiled entry of this vCPU when nothing retired in between, its block
/// starts at `target` under the same key flags and the same CS cache, and
/// `epoch` is still current.
#[derive(Clone, Copy)]
struct Fill {
    slot: u64,
    target: u64,
    flags: u32,
    epoch: u64,
    retired: u64,
    /// The CS cache the `RET_LINK` left under (decision-34 §7, J5e). A
    /// delivery that retires nothing (an NMI, an IRQ, a fault delivered
    /// through the IVT) can move CS between the leave and the next entry,
    /// and in big real mode it keeps the limit and attributes, so the key
    /// flags agree; a handler at the same IP under another CS is then
    /// another unit, which the link's static successor is not. A real-mode
    /// IP names its code only with the CS base, and a Checked unit's lift
    /// names the whole cache (`machine_key`).
    code_segment: crate::legacy::SegmentCache,
}

impl Fill {
    /// Whether the block an entry starts, at `target` with key flags `flags`
    /// under `code_segment` after `retired` instructions, is this link's
    /// static successor: the unit the leave's chain would have entered.
    #[inline(always)]
    fn admits(
        &self,
        retired: u64,
        target: u64,
        flags: u32,
        code_segment: &crate::legacy::SegmentCache,
    ) -> bool {
        self.retired == retired
            && self.target == target
            && self.flags == flags
            && self.code_segment == *code_segment
    }
}

/// Test-only (decision-31 §8, chains broken mid-run): what to raise at a
/// chosen chain edge, before the edge's tests.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChainEdgeAction {
    /// The host's exit request (`ExitRequest::request_exit`).
    ExitRequest,
    /// An NMI edge (`NmiLine::raise`).
    NmiEdge,
    /// A store by another vCPU into code at this bus address (its bytes
    /// unchanged): `DISPATCH_DIRTY` in every vCPU's word.
    CodeWrite(u64),
    /// Every link slot cleared and the execution epoch advanced, as a
    /// retirement does.
    Retire,
    /// The backend's code space ran out.
    CodeSpaceExhausted,
}

macro_rules! machine_result_decoder {
    ($(#[$attr:meta])* $name:ident, $tail:literal) => {
        $(#[$attr])*
    /// A compiled block's return, for `ir`, the block that returned it, with
    /// `remaining` its budget (decision-29 §3; decision-31 Q4: `RET_CHAIN`
    /// that ends a chain, `RET_LINK` and `RET_RETURN_MISS` are completions).
    #[allow(clippy::too_many_arguments)]
    fn $name<const ROUTED: bool, const ORDER: u8>(
        &mut self,
        vm: &Vm,
        ir: &Arc<IrBlock>,
        context: MachineContext,
        code: u64,
        ordinal: u64,
        remaining: u64,
        exit_word: &AtomicU64,
    ) -> Compiled {
        let n = u64::from(ir.icount);
        #[cfg(debug_assertions)]
        if code != RET_MACHINE_STRING_CHAIN {
            // The cold string result decodes its final code and ordinal below.
            machine_jit::assert_canonical_loads(
            &self.cpu,
            ir,
            if matches!(code, RET_MACHINE_STOP | RET_MACHINE_DEFER) {
                ordinal & !HELPER_DEFER
            } else {
                n
            },
            );
        }
        let counters = self
            .legacy_execution
            .as_mut()
            .unwrap()
            .machine_jit
            .counters();
        match code {
            RET_CONTINUE | RET_CHAIN | RET_LINK | RET_RETURN_MISS => {
                debug_assert!(
                    static_successor(ir, self.cpu.rip),
                    "a completed block left RIP at {:#x}, no successor of {:#x}",
                    self.cpu.rip,
                    ir.guest_start
                );
                #[cfg(any(test, feature = "test-hooks"))]
                {
                    counters.continues += 1;
                    counters.compiled_retired += n;
                }
                match code {
                    RET_CONTINUE => census(counters, CHAIN_END_UNCHAINED),
                    RET_LINK => census(counters, CHAIN_END_EMPTY_SLOT),
                    RET_RETURN_MISS => census(counters, CHAIN_END_RETURN_MISS),
                    // Counted at the edge that ended the chain, or as
                    // unchained where no chain started (`machine_progress`).
                    _ => {}
                }
                Compiled::Done {
                    count: n,
                    stop: false,
                }
            }
            RET_MACHINE_STOP => {
                debug_assert_eq!(
                    self.cpu.rip,
                    instruction_addr(ir, ordinal),
                    "a STOP leaves RIP at its ordinal's instruction"
                );
                counters.stops += 1;
                counters.compiled_retired += ordinal;
                census(counters, CHAIN_END_STOP);
                debug_assert!(ordinal != 0 && ordinal < n, "a STOP inside its block");
                // Decision-34 §5 (J5b): the interpreted walk that stops here
                // reports the context change of the loads it completed
                // (`BlockPass::commit`); the dispatcher derives the context
                // again before the next turn.
                if machine_jit::loads_before(ir, ordinal) {
                    return Compiled::Walk(machine_jit::completed_at_boundary(
                        ordinal, false, true,
                    ));
                }
                Compiled::Done {
                    count: ordinal,
                    stop: true,
                }
            }
            RET_MACHINE_DEFER => {
                let c = ordinal & !HELPER_DEFER;
                if ordinal & HELPER_DEFER != 0 {
                    counters.helper_defers += 1;
                    #[cfg(any(test, feature = "test-hooks"))]
                    {
                        let cause = machine_jit::take_defer_cause(ir, c, &self.cpu);
                        counters.defer_causes[usize::from(cause)] += 1;
                    }
                } else {
                    counters.unconditional_defers += 1;
                }
                census(counters, CHAIN_END_DEFER);
                let mut progress =
                    self.deferred::<ROUTED, ORDER>(vm, ir, context, c, remaining, exit_word);
                // J5b: the walk of the whole block reports the context
                // change of a load the compiled prefix completed where it
                // ends with an outcome (`BlockPass::commit`), as the suffix
                // reports its own; a failing walk reports none.
                if c != 0 && machine_jit::loads_before(ir, c) {
                    match &mut progress.outcome {
                        Some(Ok(outcome)) => outcome.context_changed = true,
                        None => {
                            progress.outcome =
                                machine_jit::completed_at_boundary(progress.retired, false, true)
                                    .outcome;
                        }
                        Some(Err(_)) => {}
                    }
                }
                Compiled::Walk(progress)
            }
            // xj-to9.79: a CLI/STI or POPF singleton completed with an
            // outcome the next boundary must see. The walk result is the
            // interpreted walk's for that instruction (`execute_checked`).
            RET_MACHINE_BOUNDARY => {
                use crate::jit_abi::machine::{
                    BOUNDARY_ARM_SS, BOUNDARY_ARM_STI, BOUNDARY_CONTEXT, BOUNDARY_SEGMENT_LOAD,
                };
                debug_assert!(
                    static_successor(ir, self.cpu.rip),
                    "a boundary left RIP at {:#x}, no successor of {:#x}",
                    self.cpu.rip,
                    ir.guest_start
                );
                #[cfg(any(test, feature = "test-hooks"))]
                {
                    counters.continues += 1;
                    counters.compiled_retired += n;
                }
                census(counters, CHAIN_END_BOUNDARY);
                if ordinal == BOUNDARY_CONTEXT | BOUNDARY_SEGMENT_LOAD
                    && if context.paging_enabled {
                        self.unchanged_paged_load_context(context)
                    } else {
                        self.unchanged_load_context(context)
                    }
                {
                    return Compiled::Done { count: n, stop: false };
                }
                if ordinal & BOUNDARY_ARM_SS != 0 {
                    return Compiled::Walk(machine_jit::completed_ss_at_boundary(
                        n, ordinal & BOUNDARY_CONTEXT != 0,
                    ));
                }
                Compiled::Walk(machine_jit::completed_at_boundary(
                    n,
                    ordinal & BOUNDARY_ARM_STI != 0,
                    ordinal & BOUNDARY_CONTEXT != 0,
                ))
            }
            RET_MACHINE_STRING => {
                if $tail { unreachable!("a string in an ordinary chain tail"); }
                self.string_result::<ROUTED, ORDER>(vm, ir, context, ordinal, remaining, exit_word)
            }
            RET_MACHINE_FAR_RESULT => self.far_result::<ROUTED, ORDER>(
                vm,
                ir,
                context,
                (ordinal >> 32) & 0x1f,
                ordinal & (HELPER_DEFER | u64::from(u32::MAX)),
                remaining,
                exit_word,
            ),
            other => {
                if $tail { unreachable!("unexpected ordinary chain tail {other}"); }
                self.cold_machine_result::<ROUTED, ORDER>(vm, ir, context, other, remaining, exit_word)
            }
        }
    }
    };
}

/// A compiled walk result (decision-30 §6): either `count` lowered
/// instructions completed with the default outcome, which the dispatcher
/// charges on its fast arm, or the walk result of a deferred suffix.
pub(super) enum Compiled {
    /// `RET_CONTINUE` (`stop` false, `count` the block's) or `RET_MACHINE_STOP`.
    Done { count: u64, stop: bool },
    /// A `RET_MACHINE_DEFER`, merged with the interpreted suffix, or the
    /// interpreter's own result for a scripted prefix.
    Walk(Progress),
}

// Preserve the base ordinary return allocation.
const _: () = assert!(std::mem::size_of::<Compiled>() == std::mem::size_of::<Progress>());

/// The walk result of `count` completed compiled instructions.
pub(super) fn completed(count: u64) -> Progress {
    machine_jit::completed(count)
}

/// Where a block's compiled unit stands, for one vCPU.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Request {
    /// Not requested: counting toward the tier-up threshold.
    None,
    /// Requested or published elsewhere: look the unit up again when the
    /// cache's Machine publication count moves past this value.
    Waiting(u64),
    /// The unit cannot be compiled (a deterministic failure, an unsupported
    /// backend): the block stays interpreted while this slot lives.
    Failed,
}

/// How a slot's block was admitted when the slot was made: an answer that
/// depends on the block's IR only, so it holds in every epoch and before the
/// block has a unit. The turn's live tests still run every turn.
// Optimization row: admission memo.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Admission {
    Direct,
    Segmented,
    Other,
    Checked,
}

// The answer reads the block's IR alone, which the slot's address names
// while the block lives: no clock (xj-zw2.5).
impl crate::vm::invalidation::Assumes for Admission {
    const ASSUMES: crate::vm::invalidation::ClockSet = crate::vm::invalidation::ClockSet::EMPTY;
}
pub(in crate::vm) const ADMISSION_MEMO_ASSUMES: crate::vm::invalidation::ClockSet =
    <Admission as crate::vm::invalidation::Assumes>::ASSUMES;

/// A block's compiled entry as this vCPU caches it: the slot a proof or a
/// link reaches through the block it returns (decision-30 §2, §6).
// Optimization row: memo entry.
pub(super) struct Slot {
    // Keeps the block's address from being reused while it names this slot.
    // Weak, so that the memo does not make the block's proof look held
    // (`Arc::strong_count`, the proof maps' bound eviction): a compiling
    // vCPU's 256 slots would otherwise pin up to 256 proofs.
    ir: std::sync::Weak<IrBlock>,
    entry: Option<(crate::CompiledPtr, u64)>,
    admission: Admission,
    hot: u32,
    request: Request,
    delay: u32,
    runs: u64,
    /// Decision-32 Q7: the shared Machine map was looked up once, on the
    /// slot's first eligible turn.
    looked: bool,
    /// The block's bus address, the key's `physical_pc`, once computed.
    bus: u64,
    /// The backend refused this slot's last request as busy, and the slot
    /// counts toward T1 again (the census's "busy recount").
    busy: bool,
    /// While `request` is `Waiting`, the census row its turns count under:
    /// awaiting, interpreter only or generation moved (xj-to9.109).
    held: u8,
}

// The entry is admitted in an epoch and called only in it: a later epoch
// asks the lifetime again (`ExecutionGuard::admits`) (xj-zw2.5).
impl crate::vm::invalidation::Assumes for Slot {
    const ASSUMES: crate::vm::invalidation::ClockSet =
        crate::vm::invalidation::ClockSet::of(&[crate::vm::invalidation::Clock::Lifetime]);
}
pub(in crate::vm) const MEMO_ENTRY_ASSUMES: crate::vm::invalidation::ClockSet =
    <Slot as crate::vm::invalidation::Assumes>::ASSUMES;

/// A block's identity in the cold census: its bus address (`u64::MAX` if the
/// TLB holds none), its EIP and its key flags (`MachineBlockKey`'s parts that
/// vary within one run).
#[cfg(any(test, feature = "test-hooks"))]
#[doc(hidden)]
pub type ColdKey = (u64, u32, u32);

/// Test-only: the chain-end census's view of a compiled turn's start
/// (`Vcpu::chain_end_before`).
#[cfg(any(test, feature = "test-hooks"))]
pub(super) struct ChainEndBefore {
    ends: [u64; CHAIN_ENDS],
    far_chains: u64,
    flags: u32,
    cs_base: u32,
}

/// Test-only: one block key's history in [`ColdCensus`].
#[cfg(any(test, feature = "test-hooks"))]
#[doc(hidden)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ColdKeyStats {
    /// Its "no_unit cold" turns.
    pub cold_turns: u64,
    /// The instructions those turns' interpreted walks retired.
    pub cold_retired: u64,
    /// Memo slots created for it: its first, and one after each conflict or
    /// relift that took its slot.
    pub slots: u64,
    /// The highest hotness one of its slots reached.
    pub max_hot: u32,
    /// Whether one of its slots reached the threshold or found a unit.
    pub reached: bool,
}

/// Test-only: where the "no_unit cold" turns of a vCPU went, by block key,
/// and what each new memo slot replaced. Recorded while
/// `Vcpu::enable_cold_census_for_test` is on.
#[cfg(any(test, feature = "test-hooks"))]
#[doc(hidden)]
#[derive(Clone, Debug, Default)]
pub struct ColdCensus {
    pub keys: std::collections::HashMap<ColdKey, ColdKeyStats>,
    /// New slots over an empty index.
    pub slots_empty: u64,
    /// New slots over another live block's slot (a memo conflict).
    pub slots_conflict: u64,
    /// New slots over a dropped block's slot.
    pub slots_dropped: u64,
    /// Conflicts that evicted a slot without a unit and with a count.
    pub conflicts_cold: u64,
    /// Slot changes that took the block's slot back from the victim table.
    pub victims_restored: u64,
    pending: Option<ColdKey>,
}

/// Test-only: the E2 walk refusals by the instruction class that kept their
/// block off the ordinary walk, and the "E3 other one-step" refusals by the
/// boundary term that forced one step (xj-to9.79). Keyed by the refusal row's
/// name (`MachineJitCounters::REFUSAL_NAMES`) and the class; each value is
/// the turns and the instructions their interpreted walks retired. Recorded
/// while `Vcpu::enable_class_census_for_test` is on.
#[cfg(any(test, feature = "test-hooks"))]
#[doc(hidden)]
#[derive(Clone, Debug, Default)]
pub struct ClassCensus {
    pub classes: std::collections::BTreeMap<(&'static str, &'static str), (u64, u64)>,
    pending: Option<(&'static str, &'static str)>,
}

/// One vCPU's view of the shared compiled Machine units (decision-30 §2).
/// The units belong to the VM's translation cache and its code lifetime; this
/// state caches their entries and holds the vCPU's execution participation,
/// entered around every call, so retired code is not reclaimed while it runs
/// (spec §9.1; decision-17).
/// A page where code writes dropped compiled units (decision-27 §2.5).
// Optimization row: hot pages.
#[derive(Clone, Copy, Default)]
struct HotPage {
    page: u64,
    drops: u32,
    first: u64,
    last: u64,
    demoted: bool,
}

/// Demotion window, in this vCPU's retired instructions: two drops within it
/// stop compiling the page until it passes with no further drop. Retired
/// instructions keep the policy deterministic; it affects cost only.
const DEMOTION_WINDOW: u64 = 1 << 20;

#[derive(Default)]
pub(super) struct State {
    /// Shared by interpreted operands and compiled entries, allocated on first use.
    pub(super) view: crate::jit_abi::machine::OperandView,
    /// Allocated by the first run that compiles (`begin_run`): a vCPU that
    /// compiles no Machine code allocates nothing for it.
    pub(super) compiling: Option<Box<CompilingAllocation>>,
    lifetime: Option<Arc<crate::code_lifetime::CodeLifetime>>,
    participant: Option<crate::code_lifetime::ExecutionParticipant>,
}

/// Keep the ordinary compiled state at offset zero, with its original layout.
/// Only string helpers reach the tail; ordinary entries retain the base offsets.
#[repr(C)]
#[derive(Default)]
pub(super) struct CompilingAllocation {
    plain: Compiling,
    string: std::cell::UnsafeCell<crate::jit_abi::machine::StringRun>,
}

impl std::ops::Deref for CompilingAllocation {
    type Target = Compiling;
    fn deref(&self) -> &Compiling {
        &self.plain
    }
}

impl std::ops::DerefMut for CompilingAllocation {
    fn deref_mut(&mut self) -> &mut Compiling {
        &mut self.plain
    }
}

/// # Safety
/// `view` must name the compiled cell of a live per-vCPU allocation. String
/// execution and its result consumer exclusively access that allocation's tail.
#[inline]
pub(crate) unsafe fn compiled_string_state(
    view: *mut crate::jit_abi::machine::MachineTlb,
) -> *mut crate::jit_abi::machine::StringRun {
    // SAFETY: the cell belongs to the allocation's offset-zero ordinary state.
    let allocation = unsafe {
        view.cast::<u8>()
            .sub(std::mem::offset_of!(Compiling, tlb))
            .cast::<CompilingAllocation>()
    };
    // SAFETY: the retained allocation contains this initialized tail cell.
    unsafe { std::cell::UnsafeCell::raw_get(std::ptr::addr_of!((*allocation).string)) }
}

/// The state only a run that compiles uses.
pub(super) struct Compiling {
    pub(super) images_enabled: bool,
    /// The run stops at the first boundary where an IRQ is deliverable
    /// (`StepOptions::with_stop_when_irq_ready`), for `Vcpu::deferred_alone`.
    stop_when_ready: bool,
    // A requested Direct memo can outlive its shared proof after a flush.
    // These strong pairs retain that IR's image until the next run or reset;
    // lookup still requires a current registered proof.
    // Optimization row: direct images.
    direct_images: Vec<(Arc<IrBlock>, Arc<crate::cache::MachineLiftImage>)>,
    pub(super) counters: MachineJitCounters,
    memo: Box<[Option<Slot>]>,
    /// Slots that memo conflicts evicted (`save_victim`), allocated at the
    /// first such conflict.
    victims: Option<Box<[Option<Slot>]>>,
    hot_pages: [HotPage; 16],
    /// Inline compiled view, shared with interpreter probes through its owning
    /// vCPU's OperandView. The cell permits those probes during admission reads.
    pub(super) tlb: std::cell::UnsafeCell<crate::jit_abi::machine::MachineTlb>,
    fill: Option<Fill>,
    /// The epoch the shadow return ring's continuation slots belong to: a new
    /// epoch discards them (decision-31 §5), as Application's `fast_clear`.
    ring_epoch: u64,
    /// The CS cache the ring's frames were pushed under (decision-34, J5d):
    /// a frame names an IP, which names the same code only in the same code
    /// segment. CS changes only between compiled turns (every instruction
    /// that loads it is interpreted), so a turn under another CS empties the
    /// ring. J5e: the whole cache, base, limit and attributes, as the unit
    /// key names it: a Checked unit's lift checked its fetches against that
    /// limit, and a real-mode mode switch can keep the base and change the
    /// limit. Flat32's cache is the flat one.
    ring_base: crate::legacy::SegmentCache,
    /// Test-only: the census row this turn went to, for its walk's retired
    /// count (`Vcpu::census_retired`): a refusal index, or `REFUSALS` plus a
    /// no-unit index.
    #[cfg(any(test, feature = "test-hooks"))]
    row: Option<u8>,
    #[cfg(any(test, feature = "test-hooks"))]
    cold: Option<Box<ColdCensus>>,
    #[cfg(any(test, feature = "test-hooks"))]
    chain_end: Option<Box<ChainEndCensus>>,
    #[cfg(any(test, feature = "test-hooks"))]
    classes: Option<Box<ClassCensus>>,
    #[cfg(any(test, feature = "test-hooks"))]
    segments: Option<Box<SegmentCensus>>,
    #[cfg(feature = "test-hooks")]
    churn: Option<Box<crate::churn::ChurnCensus>>,
    /// A compiled IN or OUT of a port served in process was refused for
    /// want of the run's in-block hook (`system_admitted`): runs create it
    /// from now on.
    ports_wanted: bool,
    /// Kept suffixes of real-mode Direct blocks (`direct_suffix`).
    // Optimization row: direct suffixes.
    suffixes: Box<[Option<DirectSuffix>]>,
}

/// A kept suffix (`Compiling::direct_suffix`): its block, held weakly, the
/// ordinal it starts at, and the suffix block.
type DirectSuffix = (std::sync::Weak<IrBlock>, u64, Arc<IrBlock>);

/// Entries of `Compiling::suffixes`.
const DIRECT_SUFFIXES: usize = 16;

impl Default for Compiling {
    fn default() -> Self {
        Self {
            images_enabled: false,
            stop_when_ready: false,
            direct_images: Vec::new(),
            counters: MachineJitCounters::default(),
            memo: (0..MEMO).map(|_| None).collect(),
            victims: None,
            hot_pages: [HotPage::default(); 16],
            tlb: std::cell::UnsafeCell::new(crate::jit_abi::machine::MachineTlb::default()),
            fill: None,
            ring_epoch: 0,
            ring_base: crate::legacy::SegmentCache::default(),
            #[cfg(any(test, feature = "test-hooks"))]
            row: None,
            #[cfg(any(test, feature = "test-hooks"))]
            cold: None,
            #[cfg(any(test, feature = "test-hooks"))]
            chain_end: None,
            #[cfg(any(test, feature = "test-hooks"))]
            classes: None,
            #[cfg(any(test, feature = "test-hooks"))]
            segments: None,
            #[cfg(feature = "test-hooks")]
            churn: None,
            ports_wanted: false,
            suffixes: (0..DIRECT_SUFFIXES).map(|_| None).collect(),
        }
    }
}

impl State {
    /// Test-only: the code lifetime this vCPU's compiled runs announce in.
    #[cfg(feature = "test-hooks")]
    pub(super) fn lifetime_for_test(&self) -> Option<&Arc<crate::code_lifetime::CodeLifetime>> {
        self.lifetime.as_ref()
    }

    #[inline(always)]
    fn admitted_ir(&self, ir: &Arc<IrBlock>, admission: Admission) -> bool {
        let Some(slot) = self
            .compiling
            .as_deref()
            .and_then(|state| state.memo[memo_index(ir)].as_ref())
        else {
            return false;
        };
        // The slot's weak reference keeps its block's address from being
        // reused, and a shared block is immutable.
        let admitted =
            slot.admission == admission && std::ptr::eq(slot.ir.as_ptr(), Arc::as_ptr(ir));
        #[cfg(any(test, feature = "test-hooks"))]
        if admitted {
            crate::vm::invalidation::kept(crate::vm::invalidation::Dependent::AdmissionMemo);
        }
        admitted
    }
}

impl Compiling {
    #[cold]
    pub(super) fn clear_direct_images(&mut self) {
        self.direct_images.clear();
    }
    /// The suffix of the real-mode Direct block `ir` from its instruction
    /// `c` (decision-34, J5d): its ops from that instruction's marker, the
    /// block's own temporaries (each instruction defines the temporaries it
    /// reads), its walk marker and context. Kept per block and ordinal, so
    /// a block that defers at the same instruction on every turn builds it
    /// once. A kept entry holds its block weakly, so the address it names
    /// is not reused while it is kept.
    #[cold]
    #[inline(never)]
    pub(super) fn direct_suffix(&mut self, ir: &Arc<IrBlock>, c: u64) -> Arc<IrBlock> {
        let index = (memo_index(ir) ^ c as usize) % DIRECT_SUFFIXES;
        if let Some((block, at, suffix)) = &self.suffixes[index] {
            if *at == c
                && std::ptr::eq(block.as_ptr(), Arc::as_ptr(ir))
                && block.strong_count() != 0
            {
                return suffix.clone();
            }
        }
        let from = machine_jit::instruction_op(ir, c);
        let IrOp::InsnStart { guest_addr } = ir.ops[from] else {
            unreachable!("an instruction marker");
        };
        let suffix = Arc::new(IrBlock {
            ops: ir.ops[from..].to_vec(),
            guest_start: guest_addr,
            guest_len: (ir.guest_start + u64::from(ir.guest_len) - guest_addr) as u32,
            icount: ir.icount - c as u32,
            temp_count: ir.temp_count,
            mode: ir.mode,
            legacy_context: ir.legacy_context,
            link_exit: ir.link_exit,
        });
        self.suffixes[index] = Some((Arc::downgrade(ir), c, suffix.clone()));
        suffix
    }

    /// A drained code write dropped compiled units while this vCPU ran the
    /// code page `page` (decision-27 §2.5).
    #[cold]
    pub(super) fn note_code_drop(&mut self, page: u64, retired: u64) {
        #[cfg(feature = "test-hooks")]
        if crate::churn::on() {
            crate::churn::diagnostic("demotion", "noticing-called");
            if crate::churn::on() {
                crate::churn::note(crate::churn::Event::HintPage(page));
            }
            if !self
                .hot_pages
                .iter()
                .any(|p| p.drops != 0 && p.page == page)
            {
                crate::churn::diagnostic("demotion", "list-new");
                if self.hot_pages.iter().all(|p| p.drops != 0) {
                    crate::churn::diagnostic("demotion", "list-full-evicted");
                }
            }
        }
        let index = self
            .hot_pages
            .iter()
            .position(|p| p.drops != 0 && p.page == page)
            .unwrap_or_else(|| {
                (0..self.hot_pages.len())
                    .min_by_key(|&i| (self.hot_pages[i].drops != 0, self.hot_pages[i].last))
                    .unwrap()
            });
        let hot = &mut self.hot_pages[index];
        #[cfg(feature = "test-hooks")]
        let was_demoted = hot.demoted && hot.page == page;
        #[cfg(feature = "test-hooks")]
        if hot.drops != 0 && retired.saturating_sub(hot.first) >= DEMOTION_WINDOW {
            crate::churn::diagnostic("demotion", "window-reset");
        }
        if hot.drops == 0
            || hot.page != page
            || retired.saturating_sub(hot.first) >= DEMOTION_WINDOW
        {
            *hot = HotPage {
                page,
                drops: 0,
                first: retired,
                last: retired,
                demoted: hot.page == page && hot.demoted,
            };
        }
        hot.drops += 1;
        hot.last = retired;
        hot.demoted |= hot.drops >= 2;
        #[cfg(feature = "test-hooks")]
        if hot.demoted && !was_demoted {
            crate::churn::diagnostic("demotion", "became-demoted");
        }
    }

    /// Whether `page` is demoted: it stays interpreted.
    fn demoted(&mut self, page: u64, retired: u64) -> bool {
        let Some(hot) = self
            .hot_pages
            .iter_mut()
            .find(|p| p.demoted && p.page == page)
        else {
            #[cfg(feature = "test-hooks")]
            if crate::churn::on() {
                crate::churn::diagnostic(
                    "demotion",
                    if self
                        .hot_pages
                        .iter()
                        .any(|p| p.drops != 0 && p.page == page)
                    {
                        "query-not-demoted"
                    } else {
                        "query-page-not-listed"
                    },
                );
            }
            return false;
        };
        if retired.saturating_sub(hot.last) < DEMOTION_WINDOW {
            #[cfg(feature = "test-hooks")]
            crate::churn::diagnostic("demotion", "query-demoted");
            return true;
        }
        #[cfg(feature = "test-hooks")]
        crate::churn::diagnostic("demotion", "expired");
        *hot = HotPage::default();
        false
    }
}

impl State {
    /// Test-only: the segment census's self-modified page counts, when the
    /// census is on (xj-to9.106).
    #[cfg(any(test, feature = "test-hooks"))]
    #[cold]
    #[inline(never)]
    pub(super) fn smc_census(&mut self) -> Option<&mut segment_census::SmcCensus> {
        self.compiling
            .as_deref_mut()?
            .segments
            .as_deref_mut()
            .map(|census| &mut census.smc)
    }

    /// The share of a run that compiles: it exists.
    #[cfg(any(test, feature = "test-hooks"))]
    fn compiling(&mut self) -> &mut Compiling {
        self.compiling
            .as_deref_mut()
            .expect("compiled Machine state outside a compiling run")
    }

    /// The counters of a run that compiles: its share exists.
    pub(super) fn counters(&mut self) -> &mut MachineJitCounters {
        &mut self
            .compiling
            .as_deref_mut()
            .expect("compiled Machine counters outside a compiling run")
            .counters
    }

    /// A drained code write dropped compiled units while this vCPU ran the
    /// code page `page` (decision-27 §2.5).
    #[cold]
    pub(super) fn note_code_drop(&mut self, page: u64, retired: u64) {
        if let Some(compiling) = &mut self.compiling {
            compiling.note_code_drop(page, retired);
        } else {
            #[cfg(feature = "test-hooks")]
            crate::churn::diagnostic("demotion", "noticing-no-compiling-state");
        }
    }

    /// At run entry: follow the VM's code lifetime, forgetting every entry of
    /// a previous one, and hold a participation in it.
    pub(super) fn begin_run(
        &mut self,
        lifetime: Arc<crate::code_lifetime::CodeLifetime>,
        mapping: Arc<()>,
    ) {
        let compiling = self.compiling.get_or_insert_with(Box::default);
        // A census can allocate this state before the first compiling run.
        self.view.attach(&compiling.tlb);
        // A link is filled only in the run that left it (decision-31 §2.4).
        compiling.fill = None;
        compiling.direct_images.clear();
        self.view.begin_run(mapping);
        if self
            .lifetime
            .as_ref()
            .is_some_and(|current| Arc::ptr_eq(current, &lifetime))
        {
            return;
        }
        // SAFETY: run setup and compiled execution never overlap.
        unsafe {
            (*compiled_string_state(compiling.tlb.get())).lifetime = Some(lifetime.clone());
        }
        compiling.memo.iter_mut().for_each(|slot| *slot = None);
        compiling.victims = None;
        // Epoch numbers belong to a domain.
        // SAFETY: this vCPU alone accesses its compiled cell.
        unsafe { &mut *compiling.tlb.get() }.ring.sp = 0;
        compiling.ring_epoch = 0;
        self.participant = Some(lifetime.participant());
        self.lifetime = Some(lifetime);
    }
}

#[derive(Clone, Copy)]
#[repr(transparent)]
pub(super) struct MachineModelId(u64);

#[inline(always)]
pub(super) fn machine_model_id(
    model: Option<LegacyCpuModel>,
    generation: crate::CpuGeneration,
) -> MachineModelId {
    MachineModelId(model.map_or(0, |model| {
        debug_assert_eq!(model.generation, generation);
        model.model_semantics_id
    }))
}

/// The compiled identity of a block (decision-27 §1, decision-30 §2,
/// decision-34 §4): everything its lift and lowering read besides its
/// bytes, and the extent of those bytes. The instruction that ended a block
/// is not among its sources, so a later lift at the same address may run
/// further. A real-mode Direct block's lift reads CS (its fetches and IP
/// arithmetic, checked against the FFFFh limit of the reset-style cache the
/// class proves), the regime, CS.D = 0 and SS.B = 0 (the class), A20 and
/// the model; its data segments are read live. The bus address, IP and A20
/// determine the CS base already (a base is below 100000h, so two bases
/// never alias under the A20 mask), and the key names the cache as well.
/// A Checked block's lift (J5e) reads the same, with the whole CS cache
/// (base, limit, attributes: the fetch checks and the target checks; CS.D)
/// and SS.B; it bakes no data cache, so those are read live, and the CS
/// cache is the key's whenever the unit runs.
pub(super) fn machine_key(
    ir: &IrBlock,
    physical: u64,
    context: MachineContext,
    cpu: &CpuState,
    model: MachineModelId,
) -> crate::cache::MachineBlockKey {
    CodeShape::new(context, cpu, model.0).unit_key(&code_place(ir, cpu, physical))
}

/// The place of `ir` at the bus address `bus` (`CodePlace`).
#[inline(always)]
fn code_place(ir: &IrBlock, cpu: &CpuState, bus: u64) -> CodePlace {
    CodePlace {
        decode_ip: ir.guest_start as u32,
        linear: code_linear(cpu, ir.guest_start & 0xffff_ffff),
        bus,
        extent: (ir.guest_len, ir.icount),
    }
}

impl Vcpu {
    /// Run entry of a Machine run on a VM that requests compilation
    /// (`Vm::machine_compile_requested`): whether this run compiles
    /// ([`compiles`]), and if so `State::begin_run` (decision-29: compiled
    /// units live in the VM's code lifetime). Returns the compiled TLB view
    /// that `MemCtx::ret_stack` holds for compiled loads and stores
    /// (decision-30 §4; Machine code has no shadow return stack), or 0 when
    /// this run does not compile.
    #[cold]
    #[inline(never)]
    pub(super) fn begin_machine_compile(&mut self, vm: &Vm, stop_when_ready: bool) -> u64 {
        if !compiles(vm) {
            return 0;
        }
        let mut lifetime = vm.cache.code_lifetime();
        if !lifetime.is_open() {
            if let Some(next) = vm.backend.code_lifetime() {
                if vm
                    .cache
                    .reconcile_code_lifetime(next.clone(), |page| vm.mem.clear_code_page(page))
                {
                    vm.backend.invalidate_links();
                    lifetime = next;
                }
            }
        }

        let state = &mut self.legacy_execution.as_mut().unwrap().machine_jit;
        state.begin_run(lifetime, vm.mem.mapping_identity());
        if !matches!(vm.machine_jit, MachineJitMode::Scripted(_)) {
            self.enable_machine_images(vm);
        }
        let state = &mut self.legacy_execution.as_mut().unwrap().machine_jit;
        state.compiling.as_deref_mut().unwrap().stop_when_ready = stop_when_ready;
        #[cfg(feature = "test-hooks")]
        crate::churn::set_on(
            state
                .compiling
                .as_deref()
                .is_some_and(|c| c.churn.is_some()),
        );
        state.compiling.as_deref().unwrap().tlb.get() as u64
    }

    /// Decision-27 §2.5: a drained code write dropped shared units while this
    /// vCPU ran a compiling turn at its EIP. Notes the page the compiled key
    /// names: the Flat32 EIP through the bus mask, or with paging through the
    /// TLB entry its fetch used ([`block_bus`]).
    #[cold]
    #[inline(never)]
    pub(super) fn note_machine_code_drop(&mut self, paging_enabled: bool, physical_mask: u32) {
        let execution = self.legacy_execution.as_mut().unwrap();
        let eip = code_linear(&self.cpu, self.cpu.rip & 0xffff_ffff);
        let fetched = if paging_enabled {
            execution.paging.as_deref().and_then(|state| {
                crate::interp::legacy::paging::fetched_bus(
                    &self.cpu,
                    &state.tlb.borrow(),
                    eip as u32,
                )
            })
        } else {
            Some(crate::legacy::physical_span(&self.cpu, physical_mask, eip, 1).0)
        };
        #[cfg(feature = "test-hooks")]
        if fetched.is_none() {
            crate::churn::diagnostic("demotion", "noticing-no-fetch");
        }
        if let Some(fetched) = fetched {
            execution
                .machine_jit
                .note_code_drop(fetched >> crate::memory::CODE_PAGE_BITS, self.retired);
        }
    }

    /// Whether this vCPU's compiled IN or OUT wants the in-block hook in a
    /// run whose devices are ports only (`Compiling::ports_wanted`).
    #[cold]
    #[inline(never)]
    pub(super) fn machine_ports_wanted(&self) -> bool {
        self.legacy_execution
            .as_ref()
            .and_then(|e| e.machine_jit.compiling.as_deref())
            .is_some_and(|c| c.ports_wanted)
    }

    /// The compiled-Machine counters of this vCPU since it was created.
    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn machine_jit_counters_for_test(&self) -> MachineJitCounters {
        self.legacy_execution
            .as_ref()
            .and_then(|e| e.machine_jit.compiling.as_deref())
            .map_or_else(MachineJitCounters::default, |c| c.counters)
    }

    /// Test-only: record [`ColdCensus`] on this vCPU from its next turn on.
    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn enable_cold_census_for_test(&mut self) {
        if let Some(execution) = self.legacy_execution.as_mut() {
            execution
                .machine_jit
                .compiling
                .get_or_insert_with(Box::default)
                .cold
                .get_or_insert_with(Box::default);
        }
    }

    /// Test-only: the cold census, if it was enabled.
    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn cold_census_for_test(&self) -> Option<ColdCensus> {
        self.legacy_execution
            .as_ref()
            .and_then(|e| e.machine_jit.compiling.as_deref())
            .and_then(|c| c.cold.as_deref().cloned())
    }

    /// Test-only: record [`ChainEndCensus`] on this vCPU from its next turn
    /// on. While it is off, a compiled turn pays one test of an empty option
    /// (`chain_end_before`).
    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn enable_chain_end_census_for_test(&mut self) {
        if let Some(execution) = self.legacy_execution.as_mut() {
            execution
                .machine_jit
                .compiling
                .get_or_insert_with(Box::default)
                .chain_end
                .get_or_insert_with(Box::default);
        }
    }

    /// Test-only: the chain-end census, if it was enabled.
    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn chain_end_census_for_test(&self) -> Option<ChainEndCensus> {
        self.legacy_execution
            .as_ref()
            .and_then(|e| e.machine_jit.compiling.as_deref())
            .and_then(|c| c.chain_end.as_deref().cloned())
    }

    /// Test-only: what the chain-end census needs from before a compiled
    /// turn, if it is on: the aggregate chain ends and far chains, the key
    /// flags and the CS base.
    #[cfg(any(test, feature = "test-hooks"))]
    #[inline(always)]
    pub(super) fn chain_end_before(&self, context: MachineContext) -> Option<ChainEndBefore> {
        let state = self
            .legacy_execution
            .as_ref()?
            .machine_jit
            .compiling
            .as_deref()?;
        state
            .chain_end
            .is_some()
            .then(|| self.chain_end_snapshot(state, context))
    }

    #[cfg(any(test, feature = "test-hooks"))]
    #[cold]
    #[inline(never)]
    fn chain_end_snapshot(&self, state: &Compiling, context: MachineContext) -> ChainEndBefore {
        ChainEndBefore {
            ends: state.counters.chain_ends,
            far_chains: state.counters.far_chains,
            flags: CodeShape::live(context, &self.cpu, self.legacy_model).unit_flags(),
            cs_base: self.cpu.legacy.segments[crate::legacy::SegmentId::Cs as usize].base,
        }
    }

    /// Test-only: charge the chain ends counted since `before` to `exiting`,
    /// the turn's last block: the block whose exit ended its chain.
    #[cfg(any(test, feature = "test-hooks"))]
    #[cold]
    #[inline(never)]
    pub(super) fn chain_end_after(
        &mut self,
        before: ChainEndBefore,
        context: MachineContext,
        exiting: &IrBlock,
    ) {
        let Some(execution) = self.legacy_execution.as_mut() else {
            return;
        };
        let paging = execution.paging.as_deref();
        let Some(state) = execution.machine_jit.compiling.as_deref_mut() else {
            return;
        };
        let mut delta = state.counters.chain_ends;
        for (d, b) in delta.iter_mut().zip(before.ends) {
            *d -= b;
        }
        if delta.iter().all(|&d| d == 0) {
            return;
        }
        // A far chain changed CS and the flags within the turn: then take
        // the CPU's after it, best effort.
        let (flags, cs_base) = if state.counters.far_chains == before.far_chains {
            (before.flags, before.cs_base)
        } else {
            (
                CodeShape::live(context, &self.cpu, self.legacy_model).unit_flags(),
                self.cpu.legacy.segments[crate::legacy::SegmentId::Cs as usize].base,
            )
        };
        let linear = (u64::from(cs_base) + (exiting.guest_start & 0xffff_ffff)) & 0xffff_ffff;
        let bus = linear_bus(&self.cpu, paging, context, linear).unwrap_or(u64::MAX);
        if let Some(census) = state.chain_end.as_deref_mut() {
            census.record(
                (bus, exiting.guest_start as u32, flags),
                linear,
                exiting,
                &delta,
            );
        }
    }

    /// Test-only: record [`ClassCensus`] on this vCPU from its next turn on.
    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn enable_class_census_for_test(&mut self) {
        if let Some(execution) = self.legacy_execution.as_mut() {
            execution
                .machine_jit
                .compiling
                .get_or_insert_with(Box::default)
                .classes
                .get_or_insert_with(Box::default);
        }
    }

    /// Test-only: the class census, if it was enabled.
    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn class_census_for_test(&self) -> Option<ClassCensus> {
        self.legacy_execution
            .as_ref()
            .and_then(|e| e.machine_jit.compiling.as_deref())
            .and_then(|c| c.classes.as_deref().cloned())
    }

    /// Test-only: record [`SegmentCensus`] (decision-34 §10, J5-0) on this
    /// vCPU from its next turn on.
    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn enable_segment_census_for_test(&mut self) {
        if let Some(execution) = self.legacy_execution.as_mut() {
            execution
                .machine_jit
                .compiling
                .get_or_insert_with(Box::default)
                .segments
                .get_or_insert_with(Box::default);
        }
    }

    /// Test-only: the segment census, if it was enabled.
    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn segment_census_for_test(&self) -> Option<SegmentCensus> {
        self.legacy_execution
            .as_ref()
            .and_then(|e| e.machine_jit.compiling.as_deref())
            .and_then(|c| c.segments.as_deref().cloned())
    }

    /// Test-only: record [`crate::churn::ChurnCensus`] (xj-to9.112) on this
    /// vCPU from its next run on. While it is off, a turn pays one test of
    /// an empty option (`machine_progress`), and the shared side one
    /// thread-local load where it would note an event.
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn enable_churn_census_for_test(&mut self) {
        if let Some(execution) = self.legacy_execution.as_mut() {
            execution
                .machine_jit
                .compiling
                .get_or_insert_with(Box::default)
                .churn
                .get_or_insert_with(Box::default);
        }
    }

    /// Test-only: stop recording the churn census and forget it.
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn disable_churn_census_for_test(&mut self) {
        if let Some(compiling) = self
            .legacy_execution
            .as_mut()
            .and_then(|e| e.machine_jit.compiling.as_deref_mut())
        {
            compiling.churn = None;
        }
        crate::churn::set_on(false);
        let mut events = Vec::new();
        crate::churn::take(&mut events);
    }

    /// Test-only: the churn census, if it was enabled, with the events this
    /// thread noted since its last turn; read between runs on the thread
    /// that ran the vCPU.
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn churn_census_for_test(&mut self) -> Option<crate::churn::ChurnCensus> {
        self.churn_ingest();
        let state = self
            .legacy_execution
            .as_ref()?
            .machine_jit
            .compiling
            .as_deref()?;
        let mut census = state.churn.as_deref()?.clone();
        census.demoted_pages = state
            .hot_pages
            .iter()
            .filter(|p| p.demoted && self.retired.saturating_sub(p.last) < DEMOTION_WINDOW)
            .map(|p| p.page)
            .collect();
        census.demoted_pages.sort_unstable();
        Some(census)
    }

    /// Test-only: move this thread's churn events into the census, if on.
    #[cfg(feature = "test-hooks")]
    #[cold]
    #[inline(never)]
    pub(super) fn churn_ingest(&mut self) {
        let retired = self.retired;
        let Some(execution) = self.legacy_execution.as_mut() else {
            return;
        };
        let Some(churn) = execution
            .machine_jit
            .compiling
            .as_deref_mut()
            .and_then(|c| c.churn.as_deref_mut())
        else {
            return;
        };
        let mut events = Vec::new();
        crate::churn::take(&mut events);
        if events.is_empty() {
            return;
        }
        let (paging, flat32) = (&mut execution.paging, &mut execution.flat32);
        churn.ingest(&mut events, retired, |lo, hi| {
            paging
                .as_deref_mut()
                .is_some_and(|p| p.proof_overlaps(lo, hi))
                || flat32.proof_overlaps(lo, hi)
        });
    }

    /// Test-only: a turn drained code stores (`counted_drop`).
    #[cfg(feature = "test-hooks")]
    #[cold]
    #[inline(never)]
    pub(super) fn churn_drained(&mut self) {
        let Some(churn) = self
            .legacy_execution
            .as_mut()
            .and_then(|e| e.machine_jit.compiling.as_deref_mut())
            .and_then(|c| c.churn.as_deref_mut())
        else {
            return;
        };
        churn.drains += 1;
        self.churn_ingest();
    }

    /// Test-only: an interpreted walk that followed a census entry retired
    /// `retired` instructions; charge them to the entry's row.
    #[cfg(any(test, feature = "test-hooks"))]
    #[cold]
    #[inline(never)]
    pub(super) fn census_retired(&mut self, retired: u64) {
        let Some(state) = self
            .legacy_execution
            .as_mut()
            .and_then(|e| e.machine_jit.compiling.as_deref_mut())
        else {
            return;
        };
        let state = &mut state.plain;
        #[cfg(feature = "test-hooks")]
        if let Some(churn) = state.churn.as_deref_mut() {
            let reason = match state.row.map(usize::from) {
                Some(row) if row < REFUSALS => MachineJitCounters::REFUSAL_NAMES[row],
                Some(row) => CHURN_NO_UNIT[row - REFUSALS],
                None => "no row (no bus address, scripted)",
            };
            churn.interpreted(reason, retired);
            self.churn_ingest();
            let Some(state) = self
                .legacy_execution
                .as_mut()
                .and_then(|e| e.machine_jit.compiling.as_deref_mut())
            else {
                return;
            };
            return Self::census_rows(state, retired);
        }
        Self::census_rows(state, retired);
    }

    /// `census_retired`'s rows.
    #[cfg(any(test, feature = "test-hooks"))]
    fn census_rows(state: &mut Compiling, retired: u64) {
        if let Some(row) = state.row.take() {
            let row = usize::from(row);
            if row < REFUSALS {
                state.counters.refusals_retired[row] += retired;
            } else {
                state.counters.no_unit_retired[row - REFUSALS] += retired;
            }
        }
        if let Some(cold) = state.cold.as_deref_mut() {
            if let Some(key) = cold.pending.take() {
                cold.keys.entry(key).or_default().cold_retired += retired;
            }
        }
        if let Some(classes) = state.classes.as_deref_mut() {
            if let Some(key) = classes.pending.take() {
                classes.classes.entry(key).or_default().1 += retired;
            }
        }
        if let Some(segments) = state.segments.as_deref_mut() {
            segments.retired(retired);
        }
    }

    /// Decision-29 §2: the walk result of this turn's block from a compiled
    /// unit, or `None` for the interpreted walk.
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn machine_progress<const ROUTED: bool, const ORDER: u8>(
        &mut self,
        vm: &Vm,
        ir: &Arc<IrBlock>,
        walk: BlockWalk,
        context: MachineContext,
        mut remaining: u64,
        boundary: &mut MachineBoundary,
        ctx: &mut MemCtx,
        exit_word: &AtomicU64,
        hook: Option<&crate::vm::device::InBlock>,
    ) -> Option<(Compiled, Option<Chain>)> {
        let n = u64::from(ir.icount);
        let execution = self.legacy_execution.as_mut().unwrap();
        #[cfg(feature = "test-hooks")]
        if let Some(churn) = execution
            .machine_jit
            .compiling
            .as_deref_mut()
            .and_then(|state| state.churn.as_deref_mut())
        {
            churn_turn(churn, &self.cpu, execution.paging.as_deref(), context, ir);
        }
        // A pending fill is offered to this turn's entry only.
        let fill = execution
            .machine_jit
            .compiling
            .as_deref_mut()
            .and_then(|state| state.fill.take());
        // The complete-stamp test reference names data selectors, so it
        // cannot preserve identity across these loads. Keep its interpreted
        // reload boundary while the live-identity subject exercises chaining.
        #[cfg(feature = "test-hooks")]
        if context.paging_enabled
            && execution.paging.as_deref().is_some_and(|p| p.test_complete)
            && machine_jit::continuing_loads(ir, u64::from(ir.icount)) != 0
        {
            return None;
        }
        // E2: the admitted class (decision-32 §2): Flat32 at CPL 0 or 3, the
        // unpaged ordinary walk or the paged one. CPL 1 and 2 stay
        // interpreted (Q5). E3-E5: no boundary is due inside the block. E6: no
        // fetch policy. Decision-29 adds two: compiled code assumes the
        // default MXCSR mode and does not clear RF, which a retiring
        // instruction does (SDM Vol 3B §20.3.1.1), so RF=1 stays interpreted.
        // Paged, E9 and E10 (`paged_entry`).
        // xj-to9.79: a singleton block outside the ordinary walk whose one
        // instruction compiled code completes (`system_singleton`): CLI,
        // STI, IN, OUT, PUSHF, POPF. Entered only when it would complete:
        // CPL <= IOPL, read live, and for IN or OUT a port the armed
        // in-block hook's handler serves (`system_entry`). Otherwise the
        // walk refuses it, as before, without an entry and a defer.
        // xj-to9.76: a MOVS, STOS or LODS singleton (`string_singleton`).
        let paged = context.paging_enabled;
        let cpl = self.cpu.legacy.cpl;
        let singleton = matches!(walk, BlockWalk::Protected)
            && singleton_admitted(
                &self.cpu,
                vm,
                ir,
                hook,
                execution
                    .machine_jit
                    .compiling
                    .as_deref_mut()
                    .map(|state| &mut state.plain),
            );
        // Decision-34 §2 (J5d): a real-mode Direct block on the 80386 or the
        // Intel486, its ordinary walk the Shared one (`direct_block`). Real
        // mode is CPL 0 and unpaged (SDM Vol 3A §§2.5, 9.1.1). J5b: also on
        // the ordinary Direct walk, which a block holding a segment load
        // takes (`direct_ordinary_admitted`).
        let direct = context.segment_class == crate::SegmentClass::Direct
            && direct_admitted(&self.cpu, ir, walk, &execution.machine_jit);
        // Decision-34 §2: Checked ordinary blocks, including paged V86
        // (J5c), and its admitted IOPL-3 singletons. Every unit lies in
        // one linear page (`checked_page`, `paged_entry`).
        let checked = context.segment_class == crate::SegmentClass::Checked
            && checked_admitted(
                &self.cpu,
                ir,
                walk,
                paged,
                singleton,
                &execution.machine_jit,
            );
        // Decision-34 §2 (J5a): a protected-mode Segmented block on the
        // 80386 or the Intel486 at CPL 0 or 3 (`segmented_block`, which
        // reads the context's CPL), on its ordinary walk: unpaged the
        // ordinary one, paged the paged one. Its bytes lie in one linear
        // page (`checked_page`; with paging on, `paged_entry`).
        let segmented = context.segment_class == crate::SegmentClass::Segmented
            && segmented_admitted(
                &self.cpu,
                ir,
                walk,
                paged,
                singleton,
                &execution.machine_jit,
            );
        if !(direct
            || checked
            || segmented
            || context.segment_class == crate::SegmentClass::Flat32
                && (cpl == 0 || cpl == 3)
                && (singleton
                    || if paged {
                        matches!(walk, BlockWalk::Paged)
                    } else {
                        matches!(walk, BlockWalk::Direct)
                    }))
        {
            #[cfg(any(test, feature = "test-hooks"))]
            {
                let reason = if context.segment_class != crate::SegmentClass::Flat32 {
                    REFUSE_SEGMENT_CLASS
                } else if cpl != 0 && cpl != 3 {
                    REFUSE_CPL
                } else {
                    walk_refusal(ir)
                };
                let state = execution.machine_jit.compiling();
                tally_refusal(state, reason);
                if matches!(reason, REFUSE_WALK_STRING | REFUSE_WALK_PORT | REFUSE_WALK) {
                    tally_class(state, reason, || walk_class(ir, paged));
                }
                if reason == REFUSE_SEGMENT_CLASS && state.segments.is_some() {
                    segment_census::tally_segment(
                        state,
                        &self.cpu,
                        ir,
                        walk,
                        context,
                        boundary.one_step,
                    );
                }
            }
            return None;
        }
        // Optimization row: compiled held instruction.
        // Entry is still behind the dispatcher's event checks. The unit
        // fits the existing whole-unit budget. A pending event caps that budget
        // at one, admitting only a singleton at the exposed boundary.
        let held = boundary.one_step
            && (direct || segmented)
            && (self.sti_shadow || self.ss_shadow & SS_HOLD != 0)
            && !machine_jit::string_singleton(ir);
        let eligible = (!boundary.one_step || held)
            && remaining >= n
            && !boundary.instruction_retry
            && !boundary.task_pending
            && !boundary.pending_io
            && execution.event_retry.is_none()
            && self.cpu.port_string_in.is_none()
            && !self.cpu.mmio_retry_active
            && vm.mem.fetch_policy.is_none()
            && self.cpu.mxcsr & crate::jit_abi::fp::MODE_MASK == 0
            && self.cpu.rflags_system & (1 << 16) == 0
            && (!paged || paged_entry(&self.cpu, execution.paging.as_deref(), ir));
        if !eligible {
            execution.machine_jit.counters().refused += 1;
            #[cfg(any(test, feature = "test-hooks"))]
            {
                let reason = self.refusal(vm, ir, boundary, remaining, paged, held);
                let state = self
                    .legacy_execution
                    .as_mut()
                    .unwrap()
                    .machine_jit
                    .compiling();
                tally_refusal(state, reason);
                if reason == REFUSE_ONE_STEP_OTHER {
                    tally_class(state, reason, || one_step_class(boundary.one_step_why));
                }
            }
            return None;
        }
        let index = memo_index(ir);
        #[cfg(any(test, feature = "test-hooks"))]
        let census_key = execution
            .machine_jit
            .compiling
            .as_deref()
            .is_some_and(|state| state.cold.is_some())
            .then(|| {
                (
                    block_bus(&self.cpu, execution.paging.as_deref(), context, ir)
                        .unwrap_or(u64::MAX),
                    ir.guest_start as u32,
                    CodeShape::live(context, &self.cpu, self.legacy_model).unit_flags(),
                )
            });
        {
            // `begin_run` allocated the share: this run compiles.
            // SAFETY: this vCPU alone accesses the cell throughout its run.
            let tlb = unsafe {
                &mut *execution
                    .machine_jit
                    .compiling
                    .as_deref()
                    .unwrap()
                    .tlb
                    .get()
            };
            tlb.reconcile(
                self.cpu.legacy.a20_enabled != 0,
                crate::legacy::physical_mask(context.generation),
                paged,
            );
            if paged {
                // `paged_entry` found the paging state.
                tlb.sync(&self.cpu, &execution.paging.as_deref().unwrap().tlb);
            }
            let state: &mut Compiling = execution.machine_jit.compiling.as_deref_mut().unwrap();
            if !state.memo[index]
                .as_ref()
                .is_some_and(|slot| std::ptr::eq(slot.ir.as_ptr(), Arc::as_ptr(ir)))
            {
                #[cfg(any(test, feature = "test-hooks"))]
                if let (Some(key), Some(cold)) = (census_key, state.cold.as_deref_mut()) {
                    match &state.memo[index] {
                        None => cold.slots_empty += 1,
                        Some(old) if old.ir.strong_count() != 0 => {
                            cold.slots_conflict += 1;
                            cold.conflicts_cold += u64::from(
                                old.entry.is_none() && old.request == Request::None && old.hot != 0,
                            );
                        }
                        Some(_) => cold.slots_dropped += 1,
                    }
                    cold.keys.entry(key).or_default().slots += 1;
                }
                // Take this block's kept slot before saving the evicted one,
                // which may land in the same set and would otherwise replace it.
                let kept = take_victim(&mut state.victims, ir);
                if state.memo[index].is_some() {
                    save_victim(&mut state.victims, &mut state.memo[index]);
                }
                #[cfg(any(test, feature = "test-hooks"))]
                if let Some(cold) = state.cold.as_deref_mut() {
                    cold.victims_restored += u64::from(kept.is_some());
                }
                state.memo[index] = Some(kept.unwrap_or_else(|| Slot {
                    ir: Arc::downgrade(ir),
                    entry: None,
                    admission: if direct {
                        Admission::Direct
                    } else if segmented {
                        Admission::Segmented
                    } else if checked {
                        Admission::Checked
                    } else {
                        Admission::Other
                    },
                    hot: 0,
                    request: Request::None,
                    delay: match vm.machine_jit {
                        MachineJitMode::Delayed(k) => k,
                        _ => 0,
                    },
                    runs: 0,
                    looked: false,
                    bus: 0,
                    busy: false,
                    held: NO_UNIT_AWAITING as u8,
                }));
            }
            let slot = state.memo[index].as_mut().unwrap();
            slot.runs += 1;
            if let MachineJitMode::Scripted(seed) = vm.machine_jit {
                // A scripted STOP at a random ordinal starts the next turn
                // inside the block, which lifts a block there. The lift-count
                // witnesses read such lifts as lost proofs (the unpaged
                // reduced identity, decision-30 §7, shared across IOPL) or
                // as a paged working set past its bound, so scripted units
                // stay in the J2 class: unpaged, CPL 0. Paged and CPL-3
                // units are witnessed in the Forced, Delayed and background
                // modes.
                // Its prefix walk is the ordinary one: singletons outside
                // it run interpreted (`system_singleton`).
                if paged || cpl != 0 || singleton || direct || checked || segmented {
                    return None;
                }
                let runs = slot.runs;
                // A scripted chain resolves its next block, which may lift it:
                // the lift and proof-map witnesses count that. It chains the
                // J2 class only, unpaged at CPL 0; paged and CPL-3 scripted
                // units complete, defer and stop without chaining.
                let chain = chains(vm) && !boundary.compiled_epilogue && !paged && cpl == 0;
                let before = state.counters.compiled_retired;
                let result = self.scripted::<ROUTED, ORDER>(
                    vm, ir, context, remaining, seed, runs, exit_word, chain, hook,
                );
                self.count_privilege(paged, cpl, before);
                return Some(result);
            }
        }
        // A Direct block comes from the code cache, resolved this turn after
        // the dispatcher drained its code writes (`resolve_direct`): it holds
        // the bytes as of the cache's generation now.
        let generation = if paged {
            execution.paging.as_deref().unwrap().proof_generation()
        } else if direct {
            vm.cache.proof_generation()
        } else {
            execution.flat32.generation()
        };
        // The block's bus address (`block_bus`).
        let paging = execution.paging.as_deref();
        let physical = || block_bus(&self.cpu, paging, context, ir);
        let model = machine_model_id(self.legacy_model, context.generation);
        let retired = self.retired;
        let State {
            compiling,
            participant,
            lifetime,
            ..
        } = &mut *execution.machine_jit;
        let state: &mut Compiling = compiling.as_deref_mut().unwrap();
        let cold = state.memo[index]
            .as_ref()
            .is_some_and(|slot| slot.entry.is_none() && slot.request == Request::None)
            && physical()
                .is_none_or(|bus| state.demoted(bus >> crate::memory::CODE_PAGE_BITS, retired));
        if cold
            && (state.memo[index].as_ref().unwrap().looked
                || !demoted_unit_available(
                    vm,
                    ir,
                    physical(),
                    context,
                    &self.cpu,
                    model,
                    generation,
                    super::ProofImages {
                        flat32: &execution.flat32,
                        paging: execution.paging.as_deref(),
                        links: &execution.links,
                    },
                    participant.as_mut().expect("a Machine run participant"),
                ))
        {
            #[cfg(feature = "test-hooks")]
            crate::churn::diagnostic("demotion", "request-refused");
            state.memo[index].as_mut().unwrap().looked = true;
            tally_no_unit!(state.counters, &mut state.row, NO_UNIT_DEMOTED);
            return None;
        }
        let Compiling {
            counters,
            direct_images,
            tlb,
            memo,
            ring_epoch,
            ring_base,
            fill: next_fill,
            #[cfg(any(test, feature = "test-hooks"))]
                row: census_row,
            #[cfg(any(test, feature = "test-hooks"))]
                cold: cold_census,
            #[cfg(feature = "test-hooks")]
                churn: churn_census,
            ..
        } = state;
        // SAFETY: the compiled call and interpreter probes never overlap.
        let tlb = unsafe { &mut *tlb.get() };
        // Participation precedes probing or calling any executable pointer
        // (`code_lifetime::ExecutionParticipant`); it lasts through the call.
        let guard = participant
            .as_mut()
            .expect("a Machine run participant")
            .enter();
        let epoch = guard.epoch();
        let slot = memo[index].as_mut().unwrap();
        #[cfg(any(test, feature = "test-hooks"))]
        if let Some((_, at)) = slot.entry {
            use crate::vm::invalidation::{kept, refused, Dependent};
            if at == epoch {
                kept(Dependent::MemoEntry);
            } else {
                refused(Dependent::MemoEntry, 1);
            }
        }
        let entry = match slot.entry {
            Some((entry, at)) if at == epoch => Some(entry),
            Some((entry, _)) => {
                // A unit's retirement advanced the epoch; this one may still
                // be live. A retired one is dropped, never called.
                let live = guard.admits(entry);
                slot.entry = live.then_some((entry, epoch));
                if !live {
                    slot.request = Request::None;
                    #[cfg(feature = "test-hooks")]
                    if let Some(churn) = churn_census.as_deref_mut() {
                        churn.slot_retired();
                    }
                }
                live.then_some(entry)
            }
            None => None,
        };
        let entry = match entry {
            Some(entry) if slot.delay == 0 => entry,
            Some(_) => {
                slot.delay -= 1;
                tally_no_unit!(counters, census_row, NO_UNIT_DELAYED);
                return None;
            }
            None => acquire_machine_entry::<ROUTED, ORDER>(
                vm,
                ir,
                &self.cpu,
                context,
                model,
                generation,
                physical(),
                super::ProofImages {
                    flat32: &execution.flat32,
                    paging: execution.paging.as_deref(),
                    links: &execution.links,
                },
                slot,
                counters,
                direct_images,
                #[cfg(any(test, feature = "test-hooks"))]
                census_row,
                #[cfg(any(test, feature = "test-hooks"))]
                cold_census,
                #[cfg(feature = "test-hooks")]
                churn_census,
                epoch,
                exit_word,
                #[cfg(any(test, feature = "test-hooks"))]
                census_key,
            )?,
        };
        if let Some(fill) = fill {
            let shape = CodeShape::new(context, &self.cpu, model.0);
            if fill.admits(
                retired,
                ir.guest_start,
                shape.unit_flags(),
                &self.cpu.legacy.segments[crate::legacy::SegmentId::Cs as usize],
            ) {
                let place = code_place(ir, &self.cpu, slot.bus);
                fill_slot(vm, fill, entry, &shape.unit_key(&place), ir, place.linear);
            }
        }
        // Continuation slots pushed in an earlier epoch may name retired
        // units (decision-31 §5).
        #[cfg(any(test, feature = "test-hooks"))]
        if tlb.ring.sp != 0 {
            use crate::vm::invalidation::{kept, refused, Dependent};
            if *ring_epoch == epoch {
                kept(Dependent::Ring);
            } else {
                refused(
                    Dependent::Ring,
                    tlb.ring.sp.min(crate::jit_abi::RET_STACK_LEN as u64),
                );
            }
        }
        if *ring_epoch != epoch {
            tlb.ring.sp = 0;
            *ring_epoch = epoch;
        }
        let code_segment = self.cpu.legacy.segments[crate::legacy::SegmentId::Cs as usize];
        if *ring_base != code_segment {
            tlb.ring.sp = 0;
            *ring_base = code_segment;
        }
        let lifetime = lifetime.as_deref().expect("a Machine run lifetime");
        // The hot path's counters exist for the witnesses only.
        #[cfg(any(test, feature = "test-hooks"))]
        let before = counters.compiled_retired;
        #[cfg(any(test, feature = "test-hooks"))]
        {
            counters.entries += 1;
        }
        ctx.machine_ordinal = 0;
        // xj-to9.76: the steps a string singleton may take. Only a turn's
        // first block can be one (`fill_slot`), so this one store before the
        // first call serves every string unit; the helper defers an element
        // when it finds none.
        tlb.budget = remaining;
        if vm.time_enabled {
            crate::time_stats::compiled();
        }
        #[cfg(debug_assertions)]
        if let Some(bus) = physical() {
            vm.mem
                .sample_code_covered(bus, bus + u64::from(ir.guest_len));
        }
        // SAFETY: `entry` is a Machine unit compiled to this ABI and live in
        // the guard's epoch, which this vCPU announces until the call returns.
        let mut code = unsafe { crate::jit_abi::call_block_in_mode(entry, &mut self.cpu, ctx) };
        // Decision-31 §2.3: the chain loop. No chain starts under the cold
        // epilogue's A20 and NMI terms (Q6, amended: the delivery log has
        // nothing to record for a completed compiled block). `cur` is the
        // running block's target; `None` for the first block, which `ir`
        // names.
        // A quiet entry's completed instruction consumes the only one-step
        // term. Eventful entries retain their cap and dispatcher epilogue.
        if boundary.one_step {
            let prefix = match code {
                RET_MACHINE_DEFER | RET_MACHINE_STOP => ctx.machine_ordinal & !HELPER_DEFER,
                // A flag/SS singleton's outcome still needs the incoming hold.
                RET_MACHINE_BOUNDARY => 0,
                _ => n,
            };
            if remaining > 1 && prefix != 0 {
                // SDM Vol 3A §7.8.3; Vol 2B §4.3 STI: the prefix consumed it.
                self.sti_shadow = false;
                self.ss_shadow = 0;
                boundary.one_step = false;
            } else {
                if code == RET_MACHINE_DEFER {
                    remaining = remaining.min(1);
                }
                boundary.compiled_epilogue = true;
            }
        }
        let chain = code == RET_CHAIN && !boundary.compiled_epilogue && chains(vm);
        #[cfg(feature = "test-hooks")]
        let chain = chain && !execution.paging.as_deref().is_some_and(|p| p.test_complete);
        if code == RET_CHAIN && !chain {
            census(counters, CHAIN_END_UNCHAINED);
        }
        let (mut cur, mut prefix, flags) = if chain {
            let shape = CodeShape::new(context, &self.cpu, model.0);
            let chain_flags = shape.unit_flags();
            let chain_edge = shape.edge(
                code_linear(&self.cpu, ir.guest_start & 0xffff_ffff),
                slot.bus,
            );
            let (next_code, cur, prefix) = run_machine_chain(
                &mut self.cpu,
                ctx,
                ir,
                &guard,
                lifetime,
                exit_word,
                remaining,
                chain_flags,
                chain_edge,
                execution.paging.as_deref(),
                &mut self.chained,
                hook,
                #[cfg(any(test, feature = "test-hooks"))]
                counters,
                #[cfg(any(test, feature = "test-hooks"))]
                vm,
                #[cfg(any(test, feature = "test-hooks"))]
                retired,
            );
            code = next_code;
            (cur, prefix, Some(chain_flags))
        } else {
            (None, 0, None)
        };
        if code == RET_LINK {
            if ctx.machine_ordinal & crate::jit_abi::machine::FAR_TRANSFER != 0 {
                let (next_code, next_cur, next_prefix) = far::finish(far::Turn {
                    cpu: &mut self.cpu,
                    ctx,
                    ir,
                    guard: &guard,
                    lifetime,
                    exit_word,
                    remaining,
                    model: self.legacy_model,
                    cur,
                    prefix,
                    context,
                    paging: execution.paging.as_deref(),
                    chained: &mut self.chained,
                    hook,
                    boundary,
                    vm,
                    epoch,
                    retired,
                    next_fill,
                    #[cfg(any(test, feature = "test-hooks"))]
                    counters,
                });
                code = next_code;
                cur = next_cur;
                prefix = next_prefix;
            } else {
                let n_last = cur.map_or(n, |t| u64::from(t.icount));
                *next_fill = Some(Fill {
                    slot: ctx.link_slot,
                    target: self.cpu.rip,
                    flags: flags.unwrap_or_else(|| {
                        CodeShape::live(context, &self.cpu, self.legacy_model).unit_flags()
                    }),
                    epoch,
                    retired: retired + prefix + n_last,
                    code_segment: self.cpu.legacy.segments[crate::legacy::SegmentId::Cs as usize],
                });
            }
        }
        let last = cur.map(|t| t.ir().clone());
        drop(guard);
        if vm.time_enabled {
            crate::time_stats::interpreted();
        }
        let ordinal = ctx.machine_ordinal;
        #[cfg(not(any(test, feature = "test-hooks")))]
        let before = 0;
        let Some(mut last) = last else {
            let result = self.machine_result::<ROUTED, ORDER>(
                vm, ir, context, code, ordinal, remaining, exit_word,
            );
            self.count_privilege(paged, cpl, before);
            return Some((result, None));
        };
        // Decision-34 §7 (J5a): a chained Segmented block's IR is the one its
        // slot was filled with, lifted under the data and stack caches of that
        // turn, which the unit's key does not name; the caches may have
        // changed since (a segment load, a task's other stack). Its compiled
        // code read them live, but its baked SS proof (and an unpaged lift's
        // DS, ES, FS and GS proofs) need not hold now. When a proof of its
        // rest differs from the live one (`stale_proofs`), the interpreter
        // does not walk that rest: the completed prefix ends the turn at the
        // deferred instruction, and the next turn resolves the block there
        // under the live identity. Otherwise the rest is walked in this turn.
        if code == RET_MACHINE_DEFER
            && context.segment_class == crate::SegmentClass::Segmented
            && stale_proofs(&self.cpu, &last, ordinal & !HELPER_DEFER)
        {
            // A device access whose handler already ran must hand its result
            // over before any boundary (decision-31, the J2b amendment's item
            // 5): the turn goes on, under the proofs the live caches give.
            if hook.is_some_and(crate::vm::device::InBlock::decided) {
                last = Arc::new(live_proofs(&self.cpu, &last));
            } else {
                let result = self.chained_defer(&last, ordinal);
                self.count_privilege(paged, cpl, before);
                return Some((result, Some(Chain { prefix, ir: last })));
            }
        }
        #[cfg(any(test, feature = "test-hooks"))]
        if code == RET_MACHINE_DEFER && context.segment_class == crate::SegmentClass::Segmented {
            let execution = self.legacy_execution.as_mut().unwrap();
            execution.machine_jit.counters().chained_defers[0] += 1;
        }
        // A string edge's cold dispatcher owns its element accounting and
        // returns RET_MACHINE_STRING_CHAIN, never a raw string result.
        assert!(
            code != RET_MACHINE_STRING,
            "a chain entered a string singleton"
        );
        // §4.4: a DEFER's suffix serves its transfers for the last block.
        if let Some(hook) = hook {
            hook.advance(&last, 0);
        }
        let result = self.machine_result::<ROUTED, ORDER>(
            vm,
            &last,
            context,
            code,
            ordinal,
            remaining - prefix,
            exit_word,
        );
        self.count_privilege(paged, cpl, before);
        Some((result, Some(Chain { prefix, ir: last })))
    }

    /// Test-only: a compiled turn's instructions at CPL 3 and its entries
    /// with paging on (decision-32 §9 done-when 1), from its compiled-retired
    /// count `before` the turn.
    #[inline(always)]
    fn count_privilege(&mut self, paged: bool, cpl: u8, before: u64) {
        #[cfg(any(test, feature = "test-hooks"))]
        {
            let counters = self
                .legacy_execution
                .as_mut()
                .unwrap()
                .machine_jit
                .counters();
            if cpl == 3 {
                counters.compiled_retired_cpl3 += counters.compiled_retired - before;
            }
            counters.paged_entries += u64::from(paged);
        }
        #[cfg(not(any(test, feature = "test-hooks")))]
        let _ = (paged, cpl, before);
    }

    machine_result_decoder!(machine_result, false);
    machine_result_decoder!(
        #[cold]
        machine_tail_result,
        true
    );

    /// Decision-34 §5: equality with the selected identity proves that a
    /// completed reload left the context and every baked proof unchanged.
    /// This compares the dispatcher's stamp, never the compiled unit key,
    /// which deliberately omits data caches and SS. A reduced Checked stamp
    /// omits the caches that can change its class, so it takes full reselection.
    #[inline(never)]
    fn unchanged_load_context(&self, context: MachineContext) -> bool {
        let execution = self.legacy_execution.as_ref().unwrap();
        let model = self.legacy_model.unwrap();
        let class = context.segment_class;
        execution.task_switch.context().is_none()
            && execution.stamp.as_ref().is_some_and(|stamp| {
                if LegacyContextStamp::reduced(&self.cpu, class) {
                    class != crate::SegmentClass::Checked
                        && stamp.is_reduced_identity(&self.cpu, model, class)
                        && (class != crate::SegmentClass::Flat32 || flat32_segments(&self.cpu))
                } else {
                    stamp.is_identity_of(&self.cpu, model)
                }
            })
    }

    #[cold]
    #[inline(never)]
    fn prepare_string_result(&mut self, ir: &Arc<IrBlock>, prefix: u64) {
        let comparing = ir.ops.last().is_some_and(|op| {
            matches!(
                op,
                IrOp::Legacy(crate::legacy::LegacyOp::String {
                    kind: crate::ir::StrOp::Cmps | crate::ir::StrOp::Scas,
                    rep: crate::ir::RepKind::Repe | crate::ir::RepKind::Repne,
                    ..
                })
            )
        });
        let model = self.legacy_model.unwrap();
        let execution = self.legacy_execution.as_mut().unwrap();
        if !comparing {
            execution.rep_flags = None;
            return;
        }
        // SAFETY: the helper has returned and this view belongs to the vCPU.
        let run = unsafe {
            &(*compiled_string_state(execution.machine_jit.compiling.as_ref().unwrap().tlb.get()))
        };
        let continuing = execution.rep_flags.as_ref().is_some_and(|s| {
            s.same_instruction(ir)
                && s.retired == self.retired + prefix
                && s.cursor == run.cursor
                && s.flags == run.before
                && s.system_flags == self.cpu.rflags_system
                && s.stamp.matches(&self.cpu, model)
        });
        if !continuing {
            execution.rep_flags = Some(Box::new(RepFlags {
                ir: ir.clone(),
                stamp: LegacyContextStamp::new(&self.cpu, model),
                cursor: RepFlags::cursor(&self.cpu),
                flags: self.cpu.flags,
                system_flags: self.cpu.rflags_system,
                origin: run.before,
                retired: self.retired,
            }));
        } else {
            execution.rep_flags.as_mut().unwrap().retired = self.retired;
        }
    }

    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn cold_machine_result<const ROUTED: bool, const ORDER: u8>(
        &mut self,
        vm: &Vm,
        ir: &Arc<IrBlock>,
        context: MachineContext,
        code: u64,
        remaining: u64,
        exit_word: &AtomicU64,
    ) -> Compiled {
        assert_eq!(
            code, RET_MACHINE_STRING_CHAIN,
            "compiled Machine block returned invalid ABI code {code}"
        );
        self.string_chain_result::<ROUTED, ORDER>(vm, ir, context, remaining, exit_word)
    }

    // Keep this existing arm's call weights in the ordinary result decoder.
    // Only string returns reach it; its continuation remains out of line.
    #[inline(never)]
    fn string_result<const ROUTED: bool, const ORDER: u8>(
        &mut self,
        vm: &Vm,
        ir: &Arc<IrBlock>,
        context: MachineContext,
        ordinal: u64,
        remaining: u64,
        exit_word: &AtomicU64,
    ) -> Compiled {
        use crate::jit_abi::machine::STRING_RETIRED;
        // Snapshot before a suffix can call devices or run another vCPU.
        // SAFETY: this vCPU's helper has returned and its view remains live.
        let ctx_ptr = unsafe {
            std::mem::take(
                &mut (*compiled_string_state(
                    self.legacy_execution
                        .as_ref()
                        .unwrap()
                        .machine_jit
                        .compiling
                        .as_ref()
                        .unwrap()
                        .tlb
                        .get(),
                ))
                .ctx,
            )
        };
        let result =
            self.finish_string::<ROUTED, ORDER>(vm, ir, context, ordinal, remaining, exit_word, 0);
        if ordinal & STRING_RETIRED == 0 {
            return result;
        }
        // These protected-mode strings cannot change the compiled epilogue's
        // terms (`machine_boundary`): queued A20 or blocked NMI. Query them
        // here so ordinary singleton admission keeps its original arguments.
        if ctx_ptr == 0
            || !chains(vm)
            || self.pending_a20_enabled().is_some()
            || self.nmi_state != 0
            || exit_word.load(Ordering::Relaxed) != 0
        {
            return result;
        }
        let execution = self.legacy_execution.as_mut().unwrap();
        let state = &mut execution.machine_jit;
        let compiling = state.compiling.as_mut().unwrap();
        let Some((entry, epoch)) = compiling.memo[memo_index(ir)]
            .as_ref()
            .filter(|s| std::ptr::eq(s.ir.as_ptr(), Arc::as_ptr(ir)))
            .and_then(|s| s.entry)
        else {
            return result;
        };
        let mut participant = state.participant.as_mut().unwrap().for_dispatch();
        let guard = participant.enter();
        // The original guard was dropped before result handling. Revalidate
        // the unit before reading its link slot; an epoch change ends the turn.
        if guard.epoch() != epoch || !guard.admits(entry) {
            return result;
        }
        // SAFETY: machine_string recorded this live run's MemCtx; its caller
        // does not access it again until this cold result handler returns.
        let ctx = unsafe { &mut *(ctx_ptr as *mut MemCtx) };
        // SAFETY: the revalidated unit owns this slot, pinned by guard.
        let next = unsafe { (*(ctx.link_slot as *const AtomicU64)).load(Ordering::Acquire) };
        if next == 0 {
            state.compiling.as_mut().unwrap().fill = Some(Fill {
                slot: ctx.link_slot,
                target: self.cpu.rip,
                flags: CodeShape::live(context, &self.cpu, self.legacy_model).unit_flags(),
                epoch,
                retired: self.retired + 1,
                code_segment: self.cpu.legacy.segments[crate::legacy::SegmentId::Cs as usize],
            });
            return result;
        }
        // A first-entry string ends this turn. A chain that reaches its
        // STRING_EDGE handles the successor and both counts entirely cold.
        result
    }

    #[cold]
    #[inline(never)]
    fn string_chain_result<const ROUTED: bool, const ORDER: u8>(
        &mut self,
        vm: &Vm,
        ir: &Arc<IrBlock>,
        context: MachineContext,
        remaining: u64,
        exit_word: &AtomicU64,
    ) -> Compiled {
        let state = &mut self.legacy_execution.as_mut().unwrap().machine_jit;
        // SAFETY: compiled execution and its cold chain have ended.
        let result = unsafe {
            (*compiled_string_state(state.compiling.as_ref().unwrap().tlb.get()))
                .result
                .take()
        }
        .expect("a cold string chain result");
        if result.link_slot != 0 {
            let n = if result.code == RET_MACHINE_STRING {
                1
            } else {
                u64::from(ir.icount)
            };
            state.compiling.as_mut().unwrap().fill = Some(Fill {
                slot: result.link_slot,
                target: self.cpu.rip,
                flags: CodeShape::live(context, &self.cpu, self.legacy_model).unit_flags(),
                epoch: result.epoch,
                retired: self.retired + result.prefix_retired + n,
                code_segment: self.cpu.legacy.segments[crate::legacy::SegmentId::Cs as usize],
            });
        }
        let last = if result.code == RET_MACHINE_STRING {
            self.finish_string::<ROUTED, ORDER>(
                vm,
                ir,
                context,
                result.ordinal,
                remaining - result.prefix_steps,
                exit_word,
                result.prefix_retired,
            )
        } else {
            self.legacy_execution.as_mut().unwrap().rep_flags = None;
            if result.code == RET_MACHINE_DEFER
                && context.segment_class == crate::SegmentClass::Segmented
                && stale_proofs(&self.cpu, ir, result.ordinal & !HELPER_DEFER)
            {
                self.chained_defer(ir, result.ordinal)
            } else {
                #[cfg(any(test, feature = "test-hooks"))]
                if result.code == RET_MACHINE_DEFER
                    && context.segment_class == crate::SegmentClass::Segmented
                {
                    self.legacy_execution
                        .as_mut()
                        .unwrap()
                        .machine_jit
                        .counters()
                        .chained_defers[0] += 1;
                }
                self.machine_tail_result::<ROUTED, ORDER>(
                    vm,
                    ir,
                    context,
                    result.code,
                    result.ordinal,
                    remaining - result.prefix_steps,
                    exit_word,
                )
            }
        };
        let (mut progress, stop) = match last {
            Compiled::Done { count, stop } => (completed(count), stop),
            Compiled::Walk(progress) => (progress, false),
        };
        progress.steps += result.prefix_steps;
        progress.retired += result.prefix_retired;
        if stop {
            // Stop is a resolver hint: the next turn must use a guarded lookup.
            self.legacy_execution.as_mut().unwrap().links.clear();
        }
        Compiled::Walk(progress)
    }

    /// `RET_MACHINE_STRING` (xj-to9.76): a string singleton took
    /// `ordinal`'s steps. The walk result is the interpreted walk's of as
    /// many turns, one element each (`execute_checked`): none retired but
    /// the last, at the instruction's completion, with RIP held at it until
    /// then. Out of line, so the block results of other units keep their
    /// code.
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn finish_string<const ROUTED: bool, const ORDER: u8>(
        &mut self,
        vm: &Vm,
        ir: &Arc<IrBlock>,
        context: MachineContext,
        ordinal: u64,
        remaining: u64,
        exit_word: &AtomicU64,
        prefix_retired: u64,
    ) -> Compiled {
        use crate::jit_abi::machine::{STRING_DEFER, STRING_RETIRED, STRING_STEPS};
        let steps = ordinal & STRING_STEPS;
        let retired = ordinal & STRING_RETIRED != 0;
        let deferred = ordinal & STRING_DEFER != 0;
        self.prepare_string_result(ir, prefix_retired);
        let counters = self
            .legacy_execution
            .as_mut()
            .unwrap()
            .machine_jit
            .counters();
        counters.string_steps += steps;
        #[cfg(any(test, feature = "test-hooks"))]
        {
            counters.string_entries += 1;
        }
        census(counters, CHAIN_END_STRING);
        if deferred {
            counters.helper_defers += 1;
        } else {
            #[cfg(any(test, feature = "test-hooks"))]
            {
                counters.continues += 1;
                counters.compiled_retired += u64::from(retired);
            }
        }
        debug_assert!(steps <= remaining, "a string past its budget");
        debug_assert!(
            if retired {
                static_successor(ir, self.cpu.rip)
            } else {
                self.cpu.rip == ir.guest_start
            },
            "a string left RIP at {:#x}",
            self.cpu.rip
        );
        // `execute_protected_block` and `execute_paged` drop a
        // comparison's saved flags before any other string.
        let execution = self.legacy_execution.as_mut().unwrap();
        if let Some(saved) = execution.rep_flags.as_mut() {
            saved.cursor = RepFlags::cursor(&self.cpu);
            saved.flags = self.cpu.flags;
            saved.system_flags = self.cpu.rflags_system;
        }
        if !deferred {
            if retired {
                execution.rep_flags = None;
            } else if let Some(saved) = execution.rep_flags.as_mut() {
                saved.retired += prefix_retired;
            }
            return Compiled::Walk(machine_jit::string_progress(steps, retired));
        }
        debug_assert!(!retired && steps < remaining);
        #[cfg(any(test, feature = "test-hooks"))]
        {
            let cause = machine_jit::take_defer_cause(ir, 0, &self.cpu);
            execution.machine_jit.counters().defer_causes[usize::from(cause)] += 1;
        }
        let suffix =
            self.deferred::<ROUTED, ORDER>(vm, ir, context, 0, remaining - steps, exit_word);
        if let Some(saved) = self.legacy_execution.as_mut().unwrap().rep_flags.as_mut() {
            saved.retired += prefix_retired;
        }
        Compiled::Walk(Progress {
            steps: steps + suffix.steps,
            ..suffix
        })
    }

    /// Mode 4: complete a scripted prefix on the interpreter, then return as a
    /// compiled unit would. Deferring or stopping is legal at any instruction
    /// start, so every choice must equal the interpreted walk. A completed
    /// block also ends with a seeded `RET_CHAIN` to the block the resolver
    /// returns next, `RET_LINK` or `RET_CONTINUE` (decision-31 §8), so the
    /// chain loop's half in the dispatcher meets every end reason after every
    /// block, and DEFER and STOP at every ordinal of every chained block.
    #[allow(clippy::too_many_arguments)]
    fn scripted<const ROUTED: bool, const ORDER: u8>(
        &mut self,
        vm: &Vm,
        ir: &Arc<IrBlock>,
        context: MachineContext,
        remaining: u64,
        seed: u64,
        runs: u64,
        exit_word: &AtomicU64,
        chain: bool,
        hook: Option<&crate::vm::device::InBlock>,
    ) -> (Compiled, Option<Chain>) {
        let flags = CodeShape::live(context, &self.cpu, self.legacy_model).unit_flags();
        let model = self.legacy_model.unwrap_or(LegacyCpuModel {
            generation: CpuGeneration::I286,
            model_semantics_id: 0,
        });
        // The running block, at a stable address the device hook may name.
        let mut cur = ir.clone();
        let mut prefix = 0u64;
        loop {
            let n = u64::from(cur.icount);
            let (result, z) = self.scripted_block::<ROUTED, ORDER>(
                vm,
                &cur,
                context,
                remaining - prefix,
                seed,
                runs.wrapping_add(prefix.wrapping_mul(0x1_0000_0001)),
                exit_word,
            );
            let execution = self.legacy_execution.as_mut().unwrap();
            let counters = execution.machine_jit.counters();
            let complete = matches!(result, Compiled::Done { stop: false, .. });
            let end = if !complete {
                None
            } else if !chain {
                Some(CHAIN_END_UNCHAINED)
            } else {
                #[cfg(any(test, feature = "test-hooks"))]
                if (z >> 40) % 3 == 0 {
                    edge_hook(vm, exit_word, self.retired + prefix + n);
                }
                match (z >> 40) % 3 {
                    1 => Some(CHAIN_END_EMPTY_SLOT),
                    2 => Some(CHAIN_END_UNCHAINED),
                    _ if exit_word.load(Ordering::Relaxed) != 0 => Some(CHAIN_END_WORD),
                    _ if CodeShape::live(context, &self.cpu, self.legacy_model).unit_flags()
                        != flags =>
                    {
                        Some(CHAIN_END_FLAGS)
                    }
                    _ => None,
                }
            };
            if let Some(reason) = end {
                census(counters, reason);
            }
            if !complete || end.is_some() {
                return (result, (prefix != 0).then_some(Chain { prefix, ir: cur }));
            }
            // The block the next turn would resolve here.
            let next = if execution.context_id == u64::MAX {
                None
            } else {
                execution
                    .resolve::<MACHINE_DISPATCH>(vm, &self.cpu, model, context, exit_word)
                    .ok()
                    .filter(|(_, walk)| matches!(walk, BlockWalk::Direct))
            };
            let counters = self
                .legacy_execution
                .as_mut()
                .unwrap()
                .machine_jit
                .counters();
            let Some((next, _)) = next else {
                census(counters, CHAIN_END_UNCHAINED);
                return (result, (prefix != 0).then_some(Chain { prefix, ir: cur }));
            };
            if remaining - prefix - n < u64::from(next.icount) {
                census(counters, CHAIN_END_BUDGET);
                return (result, (prefix != 0).then_some(Chain { prefix, ir: cur }));
            }
            counters.chained += 1;
            self.chained += 1;
            #[cfg(any(test, feature = "test-hooks"))]
            crate::vm::invalidation::kept(crate::vm::invalidation::Dependent::ChainSlots);
            prefix += n;
            cur = next;
            if let Some(hook) = hook {
                hook.advance(&cur, n);
            }
        }
    }

    /// One scripted block (mode 4), and the seeded draw it made.
    #[allow(clippy::too_many_arguments)]
    fn scripted_block<const ROUTED: bool, const ORDER: u8>(
        &mut self,
        vm: &Vm,
        ir: &Arc<IrBlock>,
        context: MachineContext,
        remaining: u64,
        seed: u64,
        runs: u64,
        exit_word: &AtomicU64,
    ) -> (Compiled, u64) {
        let n = u64::from(ir.icount);
        // SplitMix64 over the seed, the block and its run count.
        let mut z = seed
            .wrapping_add(ir.guest_start.wrapping_mul(0x9e37_79b9_7f4a_7c15))
            .wrapping_add(runs.wrapping_mul(0xbf58_476d_1ce4_e5b9));
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        let c = z % (n + 1);
        let kind = (z >> 32) % 3;
        self.legacy_execution
            .as_mut()
            .unwrap()
            .machine_jit
            .counters()
            .entries += 1;
        let prefix = if c == 0 {
            machine_jit::completed(0)
        } else {
            let execution = self.legacy_execution.as_mut().unwrap();
            crate::interp::legacy::execute_instructions::<ROUTED, ORDER, false>(
                ir,
                &mut self.cpu,
                &vm.mem,
                &mut self.interp_scratch,
                c,
                exit_word,
                &mut execution.task_switch,
            )
        };
        let counters = self
            .legacy_execution
            .as_mut()
            .unwrap()
            .machine_jit
            .counters();
        if !machine_jit::is_completed(&prefix, c) {
            // The interpreter itself ended the prefix: its result is the walk's.
            census(counters, CHAIN_END_UNCHAINED);
            return (Compiled::Walk(prefix), z);
        }
        if c == n {
            counters.continues += 1;
            counters.compiled_retired += n;
            return (
                Compiled::Done {
                    count: n,
                    stop: false,
                },
                z,
            );
        }
        // A compiled store that leaves the dispatch word set stops the block
        // after its instruction (`jit_abi::machine::ACCESS_STOP`); a prefix
        // that did so cannot continue.
        let stop = c != 0 && exit_word.load(Ordering::Relaxed) != 0;
        if (kind == 0 || stop) && c != 0 {
            counters.stops += 1;
            counters.compiled_retired += c;
            census(counters, CHAIN_END_STOP);
            return (
                Compiled::Done {
                    count: c,
                    stop: true,
                },
                z,
            );
        }
        counters.unconditional_defers += 1;
        census(counters, CHAIN_END_DEFER);
        (
            Compiled::Walk(
                self.deferred::<ROUTED, ORDER>(vm, ir, context, c, remaining, exit_word),
            ),
            z,
        )
    }
}

#[cfg(test)]
mod fill_tests;

#[cfg(test)]
mod operand_view_tests;

#[cfg(test)]
mod selection_tests;

#[cfg(test)]
mod page_chain_tests;
