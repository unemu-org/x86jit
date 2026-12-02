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

/// xj-to9.79: whether a singleton block outside the ordinary walk is one
/// compiled code completes now (`machine_jit::system_singleton`,
/// `system_entry`). An IN or OUT of a port the device table serves needs the
/// run's in-block hook; without one it stays interpreted, and the vCPU asks
/// for the hook from its next run on (`Compiling::ports_wanted`), so a run
/// whose code never reaches such a port arms none. xj-to9.76: a MOVS, STOS
/// or LODS singleton (`machine_jit::string_singleton`) is admitted too. Out
/// of line: the turn of an ordinary block never reaches it.
#[cold]
#[inline(never)]
fn singleton_admitted(
    cpu: &CpuState,
    vm: &Vm,
    ir: &IrBlock,
    hook: Option<&crate::vm::device::InBlock>,
    compiling: Option<&mut Compiling>,
) -> bool {
    if !machine_jit::system_singleton(ir) {
        return machine_jit::string_singleton(ir);
    }
    machine_jit::system_entry(ir, cpu, |port, size| {
        let served =
            vm.device_table
                .serves(crate::vm::device::DeviceSpace::Port, u64::from(port), size);
        if served && hook.is_none() {
            if let Some(state) = compiling {
                state.ports_wanted = true;
            }
        }
        served && hook.is_some()
    })
}

/// Test-only: which E2 walk refusal a block outside the ordinary walk is.
#[cfg(any(test, feature = "test-hooks"))]
#[cold]
#[inline(never)]
fn walk_refusal(ir: &IrBlock) -> usize {
    use crate::ir::IrOp;
    use crate::legacy::LegacyOp as L;
    let has = |f: fn(&IrOp) -> bool| ir.ops.iter().any(f);
    if has(|op| matches!(op, IrOp::Legacy(L::String { .. }))) {
        REFUSE_WALK_STRING
    } else if has(|op| {
        matches!(
            op,
            IrOp::PortIo { .. }
                | IrOp::PortString { .. }
                | IrOp::Legacy(L::Privileged {
                    kind: crate::legacy::PrivilegeCheck::IoPort { .. }
                        | crate::legacy::PrivilegeCheck::RepIoPort { .. }
                })
        )
    }) {
        REFUSE_WALK_PORT
    } else {
        REFUSE_WALK
    }
}

/// Test-only tally of a refusal (`MachineJitCounters::refusals`), and the
/// row the turn's walk retires into (`Compiling::row`).
#[cfg(any(test, feature = "test-hooks"))]
#[inline(always)]
fn tally_refusal(state: &mut Compiling, index: usize) {
    state.counters.refusals[index] += 1;
    state.row = Some(index as u8);
}

/// Test-only tally of a refusal's class (`ClassCensus`), when the census is
/// on, for the walk's retired count to follow.
#[cfg(any(test, feature = "test-hooks"))]
#[cold]
#[inline(never)]
fn tally_class(state: &mut Compiling, index: usize, class: impl FnOnce() -> &'static str) {
    if let Some(classes) = state.classes.as_deref_mut() {
        let key = (MachineJitCounters::REFUSAL_NAMES[index], class());
        classes.classes.entry(key).or_default().0 += 1;
        classes.pending = Some(key);
    }
}

/// Test-only: the boundary terms that forced one step (`MachineBoundary`'s
/// `one_step_why`), named for the class census.
#[cfg(any(test, feature = "test-hooks"))]
#[cold]
#[inline(never)]
fn one_step_class(why: u8) -> &'static str {
    let names = [
        "single-step run",
        "a20 pending",
        "stop when irq ready",
        "external one-step",
    ];
    let named: Vec<&str> = names
        .iter()
        .enumerate()
        .filter(|(bit, _)| why & (1 << bit) != 0)
        .map(|(_, name)| *name)
        .collect();
    if named.is_empty() {
        "unnamed"
    } else {
        intern(named.join(" + "))
    }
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

/// Whether compiled Machine blocks chain (decision-31 §8: the test-only
/// chain-off switch, `Vm::set_machine_chains_for_test`).
#[inline(always)]
fn chains(vm: &Vm) -> bool {
    #[cfg(any(test, feature = "test-hooks"))]
    return !vm.machine_chain_off;
    #[cfg(not(any(test, feature = "test-hooks")))]
    {
        let _ = vm;
        true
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

#[cfg(any(test, feature = "test-hooks"))]
thread_local! {
    // (edges to pass first, the action, the retired count it was raised at).
    static EDGE_HOOK: std::cell::Cell<(u64, Option<ChainEdgeAction>, Option<u64>)> =
        const { std::cell::Cell::new((0, None, None)) };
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
                    BOUNDARY_ARM_STI, BOUNDARY_CONTEXT, BOUNDARY_SEGMENT_LOAD,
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
                    return Compiled::Done {
                        count: n,
                        stop: false,
                    };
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

impl Vcpu {
    /// Test-only (decision-31 §8): raise `action` on this thread at the
    /// `edge`-th chain edge from now (0: the next one), once.
    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn raise_at_chain_edge_for_test(edge: u64, action: ChainEdgeAction) {
        EDGE_HOOK.with(|hook| hook.set((edge, Some(action), None)));
    }

    /// Test-only: the retired-instruction count at which the action of
    /// [`Self::raise_at_chain_edge_for_test`] was raised, if it was.
    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn chain_edge_raised_at_for_test() -> Option<u64> {
        EDGE_HOOK.with(|hook| hook.get().2)
    }
}

#[cfg(any(test, feature = "test-hooks"))]
#[cold]
#[inline(never)]
fn edge_hook(vm: &Vm, exit_word: &AtomicU64, retired: u64) {
    EDGE_HOOK.with(|hook| {
        if hook.get().1.is_some() {
            active_edge_hook(vm, exit_word, retired, hook);
        }
    });
}

#[cfg(any(test, feature = "test-hooks"))]
#[cold]
#[inline(never)]
fn active_edge_hook(
    vm: &Vm,
    exit_word: &AtomicU64,
    retired: u64,
    hook: &std::cell::Cell<(u64, Option<ChainEdgeAction>, Option<u64>)>,
) {
    let (edge, action, raised) = hook.get();
    let Some(action) = action else {
        return;
    };
    if edge != 0 {
        hook.set((edge - 1, Some(action), raised));
        return;
    }
    match action {
        ChainEdgeAction::ExitRequest => {
            exit_word.fetch_or(crate::vm::EXIT_REQUESTED, Ordering::Release);
        }
        ChainEdgeAction::NmiEdge => {
            exit_word.fetch_or(crate::vm::NMI_EDGE, Ordering::Release);
        }
        ChainEdgeAction::CodeWrite(address) => vm.mem.note_write(address, 1),
        ChainEdgeAction::Retire => vm
            .cache
            .code_lifetime()
            .on(crate::vm::invalidation::Event::UnitRetire),
        ChainEdgeAction::CodeSpaceExhausted => {
            exit_word.fetch_or(crate::vm::CODE_SPACE_EXHAUSTED, Ordering::Release);
        }
    }
    hook.set((0, None, Some(retired)));
}

#[inline(always)]
fn census(counters: &mut MachineJitCounters, reason: usize) {
    #[cfg(any(test, feature = "test-hooks"))]
    {
        counters.chain_ends[reason] += 1;
    }
    #[cfg(not(any(test, feature = "test-hooks")))]
    let _ = (counters, reason);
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

/// Test-only: `name`, interned for the class census.
#[cfg(any(test, feature = "test-hooks"))]
fn intern(name: String) -> &'static str {
    static NAMES: std::sync::Mutex<Option<std::collections::HashSet<&'static str>>> =
        std::sync::Mutex::new(None);
    let mut names = NAMES.lock().unwrap();
    let names = names.get_or_insert_with(Default::default);
    if let Some(known) = names.get(name.as_str()) {
        return known;
    }
    let leaked: &'static str = Box::leak(name.into_boxed_str());
    names.insert(leaked);
    leaked
}

/// Test-only: a short name of the instruction class of an E2 walk refusal's
/// block: the first op outside the ordinary Flat32 walk (`flat32_ordinary`),
/// with port accesses, CLI/STI and PUSHF/POPF named by instruction.
#[cfg(any(test, feature = "test-hooks"))]
#[cold]
#[inline(never)]
fn walk_class(ir: &IrBlock, paged: bool) -> &'static str {
    use crate::ir::{IrOp, Val};
    use crate::legacy::LegacyOp as L;
    let variant = |debug: String| {
        debug
            .split(|c: char| !c.is_alphanumeric())
            .next()
            .unwrap_or("op")
            .to_owned()
    };
    let name = ir
        .ops
        .iter()
        .find_map(|op| match op {
            IrOp::PortIo {
                port,
                size,
                dir_out,
                ..
            } => Some(format!(
                "{} {} size {size}",
                if *dir_out { "OUT" } else { "IN" },
                if matches!(port, Val::Imm(_)) {
                    "imm8"
                } else {
                    "DX"
                }
            )),
            _ => None,
        })
        .or_else(|| {
            ir.ops.iter().find_map(|op| match op {
                IrOp::SetIf { value: false } => Some("CLI".to_owned()),
                IrOp::SetIf { value: true } => Some("STI".to_owned()),
                IrOp::Hlt => Some("HLT".to_owned()),
                IrOp::Legacy(L::Flags { pop: false, size }) => Some(format!("PUSHF size {size}")),
                IrOp::Legacy(L::Flags { pop: true, size }) => Some(format!("POPF size {size}")),
                IrOp::Legacy(L::Privileged { .. }) | IrOp::InsnStart { .. } => None,
                IrOp::Legacy(inner) if machine_jit::outside_ordinary_walk(op) => {
                    Some(variant(format!("{inner:?}")))
                }
                op if machine_jit::outside_ordinary_walk(op) => Some(variant(format!("{op:?}"))),
                _ => None,
            })
        })
        .or_else(|| {
            ir.ops.iter().find_map(|op| match op {
                IrOp::Legacy(L::Privileged { kind }) => Some(format!("privileged {kind:?}")),
                _ => None,
            })
        })
        .unwrap_or_else(|| "ordinary".to_owned());
    intern(if paged { format!("paged {name}") } else { name })
}

/// Slots of the per-vCPU memo: a direct-mapped table keyed by the block a
/// proof or a link returned (decision-30 §6: no units lookup). A conflict
/// moves the evicted slot to the victim table (`save_victim`), from which
/// its block's next turn takes it back.
const MEMO: usize = 256;

#[inline(always)]
fn memo_index(ir: &Arc<IrBlock>) -> usize {
    let address = Arc::as_ptr(ir) as usize as u64;
    (address.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> (64 - MEMO.trailing_zeros())) as usize
}

/// The victim table (xj-to9.78): slots that memo conflicts evicted, kept for
/// their blocks. A working set wider than the memo would otherwise restart
/// every count a conflict evicts, and a block run fewer than T1 times between
/// two conflicts would never be compiled. A kept slot holds its block weakly,
/// as the memo does: a dropped proof leaves it dead, so the count still
/// restarts with a new proof (decision-27 §2.1 item 2, "stable").
/// `VICTIM_SETS` sets of `VICTIM_WAYS`, indexed by a hash of the block's
/// address independent of `memo_index`, so that the blocks that share a memo
/// slot spread over the sets.
///
/// Cost: 4,096 slots of at most 88 bytes, about 352 KiB per vCPU that
/// compiles, allocated at its first memo conflict and freed only when its
/// code lifetime changes (`State::begin_run`). The cache's byte accounting
/// does not count it. A kept slot of a dropped block is pruned when its set
/// is next scanned (`prune`); until then its weak reference keeps the
/// block's allocation, which the proof maps count as freed.
// Optimization row: victim table.
const VICTIM_SETS: usize = 512;
const VICTIM_WAYS: usize = 8;
const _: () = assert!(std::mem::size_of::<Option<Slot>>() <= 88);

#[inline(always)]
fn victim_set(ir: *const IrBlock) -> usize {
    let address = ir as usize as u64;
    let set = address.wrapping_mul(0xbf58_476d_1ce4_e5b9) >> (64 - VICTIM_SETS.trailing_zeros());
    set as usize * VICTIM_WAYS
}

/// What keeping a slot saves: nothing for a dead block's; little for one
/// with a unit, which a fresh slot finds again by one lookup (decision-32
/// Q7); its count, request or failure for one without, which a fresh slot
/// would restart.
fn victim_value(slot: &Slot) -> u32 {
    if slot.ir.strong_count() == 0 {
        0
    } else if slot.entry.is_some() {
        1
    } else {
        slot.hot.saturating_add(2)
    }
}

/// Drop the kept slots of dropped blocks in a set: their weak references
/// would keep the blocks' allocations, which the proof maps count as freed.
#[inline(always)]
fn prune(ways: &mut [Option<Slot>]) {
    for way in ways {
        if way.as_ref().is_some_and(|slot| slot.ir.strong_count() == 0) {
            *way = None;
        }
    }
}

/// Keep a slot a memo conflict evicts, over the way of its set that saves
/// the least, if it saves at least as much.
#[cold]
#[inline(never)]
fn save_victim(victims: &mut Option<Box<[Option<Slot>]>>, slot: &mut Option<Slot>) {
    let value = victim_value(slot.as_ref().unwrap());
    if value == 0 {
        return;
    }
    let victims =
        victims.get_or_insert_with(|| (0..VICTIM_SETS * VICTIM_WAYS).map(|_| None).collect());
    let set = victim_set(slot.as_ref().unwrap().ir.as_ptr());
    let ways = &mut victims[set..set + VICTIM_WAYS];
    // One visit per way: a kept slot's value reads its block's reference
    // counts, and zero is a dropped block's (`prune`).
    let (mut way, mut least) = (0, u32::MAX);
    for (i, kept) in ways.iter_mut().enumerate() {
        let value = kept.as_ref().map_or(0, victim_value);
        if value == 0 {
            *kept = None;
        }
        if value < least {
            (way, least) = (i, value);
        }
    }
    if value >= least {
        ways[way] = slot.take();
    }
}

/// The slot a memo conflict kept for `ir`, taken out of the table.
#[inline(always)]
fn take_victim(victims: &mut Option<Box<[Option<Slot>]>>, ir: &Arc<IrBlock>) -> Option<Slot> {
    let victims = victims.as_deref_mut()?;
    let set = victim_set(Arc::as_ptr(ir));
    let ways = &mut victims[set..set + VICTIM_WAYS];
    prune(ways);
    // A kept slot's weak reference keeps its block's allocation, so an equal
    // address is this very block, alive while `ir` holds it.
    ways.iter_mut()
        .find(|way| {
            way.as_ref()
                .is_some_and(|slot| std::ptr::eq(slot.ir.as_ptr(), Arc::as_ptr(ir)))
        })?
        .take()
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

/// Whether a VM compiles its Flat32 blocks in production (decision-30 §2,
/// items 1-3): hotness-gated background tier-up and [`admits`].
pub(super) fn production(vm: &Vm) -> bool {
    vm.tier_up_after.is_some() && vm.tier_up_background && admits(vm)
}

/// Whether this run of a Machine VM compiles: in production, or under a test
/// mode. Scripted units run no generated code, so they need no admission.
fn compiles(vm: &Vm) -> bool {
    production(vm)
        || match vm.machine_jit {
            MachineJitMode::Off => false,
            MachineJitMode::Scripted(_) => true,
            _ => admits(vm),
        }
}

/// Whether a VM may run compiled Machine code at all, in production or in
/// a test mode: a backend that compiles Machine IR and has code space left,
/// and memory that does not recover host faults (decision-30 Q7). Sparse
/// backing compiles too (decision-33; the Application profile keeps it on
/// the checked interpreter, spec §4.1).
///
/// Decision-33 invariant: every host byte a compiled Machine unit reads or
/// writes inline lies in a mapped region, hence on a committed host page
/// (`Memory::map` commits before it publishes the region). The view fills
/// only frames inside one RAM or ROM region (`Memory::fast_frame`); live
/// fields lie in their unit's fetched bytes, and `Vm::unmap` drops the
/// units of the frames it unmaps; regions change only under `&mut Vm`, and
/// `State::begin_run` empties the view when the mapping changed. A new
/// inline access class must keep it.
pub(super) fn admits(vm: &Vm) -> bool {
    !vm.mem.host_fault_recovery()
        && vm.backend.compiles_machine()
        && !vm.backend.code_space_exhausted()
}

/// The linear address of the instruction at `eip` in the code segment:
/// the CS base plus the offset, mod 2^32 (SDM Vol 3A §3.4.3). Flat32's base
/// is zero; a real-mode Direct block's is CS << 4 (80386 PRM §14.1 p. 14-1),
/// and its blocks name IPs (`IrBlock::guest_start`). A Checked block's is
/// its cache's (J5e): kept from protected mode or a reset fetch in big
/// real mode, CS << 4 in V86.
#[inline(always)]
fn code_linear(cpu: &CpuState, eip: u64) -> u64 {
    let base = cpu.legacy.segments[crate::legacy::SegmentId::Cs as usize].base;
    (u64::from(base) + eip) & 0xffff_ffff
}

/// The bus address of a block (decision-30 §2, decision-32 §4, decision-34
/// §4): its linear start (`code_linear`) through the model's bus mask and
/// A20 with paging off; with paging on, through the TLB entry its fetch
/// used, which a held paged proof keeps (`paging::State::holds`, the TLB
/// token). `None` if the TLB holds none.
fn block_bus(
    cpu: &CpuState,
    paging: Option<&super::paging::State>,
    context: MachineContext,
    ir: &IrBlock,
) -> Option<u64> {
    linear_bus(
        cpu,
        paging,
        context,
        code_linear(cpu, ir.guest_start & 0xffff_ffff),
    )
}

/// [`block_bus`] of a linear start.
#[inline(always)]
fn linear_bus(
    cpu: &CpuState,
    paging: Option<&super::paging::State>,
    context: MachineContext,
    linear: u64,
) -> Option<u64> {
    if !context.paging_enabled {
        return Some(
            crate::legacy::physical_span(
                cpu,
                crate::legacy::physical_mask(context.generation),
                linear,
                1,
            )
            .0,
        );
    }
    crate::interp::legacy::paging::fetched_bus(cpu, &paging?.tlb.borrow(), linear as u32)
}

/// Decision-34 §4 (J5e): a Checked block's bytes lie in one 4 KiB linear
/// page, so its bus span (`unit_sources`) is one span under A20 and the
/// bus mask, which never split a page. The lift ends a block at its
/// linear page's end, but keeps a first instruction that straddles one.
/// J5a: an unpaged Segmented block's too, and every paged block's, whose
/// one page is then one frame (`paged_entry`); Flat32's linear address is
/// its EIP.
#[inline(always)]
fn checked_page(cpu: &CpuState, ir: &IrBlock) -> bool {
    (code_linear(cpu, ir.guest_start & 0xffff_ffff) & 0xfff) + u64::from(ir.guest_len) <= 0x1000
}

/// Decision-34 §2: Checked ordinary blocks and paged V86 flag
/// singletons. The memo records the IR's lowering classification; the walk
/// and single-page checks still belong to this entry.
#[inline(never)]
fn checked_admitted(
    cpu: &CpuState,
    ir: &Arc<IrBlock>,
    walk: BlockWalk,
    paged: bool,
    singleton: bool,
    state: &State,
) -> bool {
    let walked = if paged {
        matches!(walk, BlockWalk::Paged) || singleton
    } else {
        matches!(walk, BlockWalk::Direct)
    };
    walked
        && checked_page(cpu, ir)
        && (!paged || cpu.rflags_system & 0x3000 == 0x3000 || !machine_jit::system_singleton(ir))
        && (state.admitted_ir(ir, Admission::Checked) || machine_jit::checked_block(ir))
}

/// Decision-34 §2 (J5a): whether a Segmented block is admitted: on its
/// ordinary walk, unpaged the ordinary one with its bytes in one linear page
/// (`checked_page`), paged the paged one (whose page `paged_entry` tests),
/// and a block `machine_jit::segmented_block` lowers. Out of line, so the
/// Flat32 turn keeps its code.
#[inline(never)]
fn segmented_admitted(
    cpu: &CpuState,
    ir: &Arc<IrBlock>,
    walk: BlockWalk,
    paged: bool,
    singleton: bool,
    state: &State,
) -> bool {
    let walked = if paged {
        matches!(walk, BlockWalk::Paged) || singleton
    } else {
        matches!(walk, BlockWalk::Direct) && checked_page(cpu, ir)
    };
    if !walked {
        return ir.link_exit && far::admitted(cpu, ir);
    }
    state.admitted_ir(ir, Admission::Segmented) || machine_jit::segmented_block(ir)
}

/// Decision-34 §2 (J5d): whether a real-mode Direct block is admitted: a
/// block `machine_jit::direct_block` lowers, on the Shared walk (its lift
/// ends in the walk marker) or (J5b) on the ordinary Direct walk, which a
/// block holding a shared helper op (a segment load, a far transfer,
/// PUSHF/POPF, ENTER/LEAVE) takes. On the ordinary walk only a block the
/// Direct resolver lifted: the masked-bus lift (A20 off with a selector
/// above F000h, not `raw_direct`) takes the same walk one instruction at a
/// time, and stays interpreted. Out of line, so the Flat32 turn keeps its
/// code.
#[inline(never)]
fn direct_admitted(cpu: &CpuState, ir: &Arc<IrBlock>, walk: BlockWalk, state: &State) -> bool {
    let shared = machine_jit::shared_walk(ir);
    let walked = match walk {
        BlockWalk::Shared => shared,
        BlockWalk::Direct => !shared && super::raw_direct(cpu),
        _ => false,
    };
    walked && (state.admitted_ir(ir, Admission::Direct) || machine_jit::direct_block(ir))
}

/// Decision-32 §2: a paged block may enter a compiled unit when its bytes
/// lie in one 4 KiB linear page (so one frame), no paged transaction or port
/// completion is outstanding (E9), and the block came from a paged proof
/// this turn, by a hit or a link the paged path validated (E10): its TLB
/// token is the entry check that the fetch translation is the lifted one.
/// The page is the block's linear one (decision-34 §4, J5a): a Segmented
/// block's EIP is an offset in a code segment whose base need not be page
/// aligned (`checked_page`).
#[inline(always)]
fn paged_entry(cpu: &CpuState, paging: Option<&super::paging::State>, ir: &Arc<IrBlock>) -> bool {
    checked_page(cpu, ir) && paging.is_some_and(|state| state.idle() && state.holds(ir))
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
    crate::cache::MachineBlockKey {
        physical_pc: physical,
        decode_ip: ir.guest_start as u32,
        model_semantics_id: model.0,
        flags: key_flags(context, cpu),
        mxcsr_mode: cpu.mxcsr & crate::jit_abi::fp::MODE_MASK,
        guest_len: ir.guest_len,
        icount: ir.icount,
        code_segment: if context.segment_class == crate::SegmentClass::Flat32 {
            (0, 0, 0)
        } else {
            let cs = &cpu.legacy.segments[crate::legacy::SegmentId::Cs as usize];
            (cs.base, cs.limit, cs.attributes)
        },
    }
}

/// `MachineBlockKey::flags`: the context, A20 and CR0.AM.
#[inline(always)]
fn key_flags(context: MachineContext, cpu: &CpuState) -> u32 {
    let wide = |bits: u8| u32::from(bits == 32);
    (context.regime as u32)
        | wide(context.default_operand_bits) << 2
        | wide(context.default_address_bits) << 3
        | wide(context.stack_address_bits) << 4
        | (context.segment_class as u32) << 5
        | u32::from(context.cpl) << 9
        | u32::from(context.paging_enabled) << 11
        | u32::from(cpu.legacy.a20_enabled != 0) << 12
        | u32::from(cpu.legacy.cr0 & (1 << 18) != 0) << 13
}

/// A chain edge's key (`MachineTarget::edge`): the key flags, and with
/// paging on (flags bit 11) the block's linear page and bus frame
/// (decision-32 §4), packed above them.
#[inline(always)]
fn edge_key(flags: u32, linear: u64, bus: u64) -> u64 {
    let paged = u64::from((flags >> 11) & 1);
    let page = (((linear >> 12) & 0xf_ffff) << 14) | (((bus >> 12) & 0xf_ffff) << 34);
    u64::from(flags) | (paged * page)
}

/// Decision-32, proposed amendment of 2026-12-01: only the unequal-edge
/// arm probes the vCPU's reconciled fetch TLB. Compiled helpers never refill
/// it. Every descriptor was filled at an entry satisfying `paged_entry`,
/// including its single-page condition. Require a previously fetched entry
/// before checking rights, so even a refused edge changes no TLB marker.
#[cold]
#[inline(never)]
fn paged_chain_target(
    cpu: &CpuState,
    paging: Option<&super::paging::State>,
    target_edge: u64,
    chain_edge: u64,
    #[cfg(any(test, feature = "test-hooks"))] vm: &Vm,
    #[cfg(any(test, feature = "test-hooks"))] counters: &mut MachineJitCounters,
    #[cfg(any(test, feature = "test-hooks"))] budget_fits: bool,
) -> bool {
    #[cfg(any(test, feature = "test-hooks"))]
    if vm.machine_page_chain_off {
        return false;
    }
    const FLAGS: u64 = (1 << 14) - 1;
    const PAGE: u64 = 0xf_ffff << 14;
    if target_edge & STRING_EDGE != 0
        || target_edge & FLAGS != chain_edge & FLAGS
        || chain_edge & (1 << 11) == 0
        || target_edge & PAGE == chain_edge & PAGE
    {
        return false;
    }
    let Some(paging) = paging else { return false };
    let linear = ((target_edge >> 14) as u32 & 0xf_ffff) << 12;
    let mut tlb = paging.tlb.borrow_mut();
    if crate::interp::legacy::paging::fetched_bus(cpu, &tlb, linear).is_none() {
        return false;
    }
    let Some(physical) = tlb.fetch_hit(cpu, linear) else {
        return false;
    };
    let bus = crate::legacy::physical_span(cpu, u32::MAX, u64::from(physical), 1).0;
    let matches = bus >> 12 == target_edge >> 34;
    #[cfg(any(test, feature = "test-hooks"))]
    if matches && budget_fits {
        counters.cross_page_follows += 1;
    }
    matches
}

/// Publish a `RET_LINK`'s slot with the unit this turn enters (decision-31
/// §2.4): a descriptor, stored with Release under the lifetime's lock only
/// while `fill.epoch` is current and `entry` live, so a slot that a
/// retirement cleared is never refilled with a dead entry. `ir` is the block
/// the turn resolved and `key` its unit's; the descriptor is made from the
/// unit's record, and one that reads a field live gives the target its own
/// block (`MachineUnit::target_ir`).
#[cold]
#[inline(never)]
fn fill_slot(
    vm: &Vm,
    fill: Fill,
    entry: crate::CompiledPtr,
    key: &crate::cache::MachineBlockKey,
    ir: &Arc<IrBlock>,
    linear: u64,
) {
    let edge = crate::code_lifetime::MachineEdge {
        flags: fill.flags,
        code_segment: (
            fill.code_segment.base,
            fill.code_segment.limit,
            fill.code_segment.attributes,
        ),
        mxcsr_mode: 0,
        edge: edge_key(fill.flags, linear, key.physical_pc)
            | if machine_jit::string_singleton(ir) {
                STRING_EDGE
            } else {
                0
            },
    };
    // SAFETY: the slot is live whenever `fill.epoch` is current. Its unit ran
    // under a guard of that epoch, and releasing the unit needs its retirement,
    // which advances the epoch.
    let _ = unsafe {
        vm.cache
            .publish_machine_target_if_current(fill.epoch, key, entry, ir, edge, fill.slot)
    };
}

/// Decision-34 §7 (J5a note 8): whether the rest of a chained Segmented
/// block's IR, from its deferred instruction `c` on, holds a segment proof
/// the live cache no longer gives. The slot's IR was lifted under the caches
/// of the turn that filled it, and what its lift bakes of them is exactly its
/// `SegmentedAddress` proofs (`flat32::specialize_segments`): an unpaged
/// lift's of every segment, a paged lift's of CS and SS
/// (`paging::State::baked`), none of a segment an earlier instruction of
/// the block reloads. CS cannot change in a chain and the key flags are the
/// edge's. Walking an IR whose remaining proofs equal the live ones is
/// equivalent to walking the IR a resolve would lift now.
#[cold]
#[inline(never)]
fn stale_proofs(cpu: &CpuState, ir: &IrBlock, c: u64) -> bool {
    ir.ops[machine_jit::instruction_op(ir, c)..]
        .iter()
        .any(|op| match *op {
            IrOp::Legacy(crate::legacy::LegacyOp::SegmentedAddress {
                segment,
                access,
                proof,
                ..
            }) => {
                proof
                    != crate::legacy::SegmentAccessProof::new(
                        cpu.legacy.segments[segment as usize],
                        access,
                    )
            }
            _ => false,
        })
}

/// `ir` with each segment proof the live cache's: what a chained DEFER walks
/// when the turn may not end at it. An operand whose segment an earlier
/// instruction of the block loads holds no proof (`specialize_segments`).
#[cold]
#[inline(never)]
fn live_proofs(cpu: &CpuState, ir: &IrBlock) -> IrBlock {
    let mut ir = ir.clone();
    for op in &mut ir.ops {
        if let IrOp::Legacy(crate::legacy::LegacyOp::SegmentedAddress {
            segment,
            access,
            proof,
            ..
        }) = op
        {
            *proof = crate::legacy::SegmentAccessProof::new(
                cpu.legacy.segments[*segment as usize],
                *access,
            );
        }
    }
    ir
}

/// The bytes a compiled unit of `ir` depends on: its bus span minus the live
/// fields it reads live (decision-27 §3.1), so a store absorbed by a field
/// keeps the unit.
fn unit_sources(ir: &IrBlock, physical: u64) -> Vec<(u64, u32)> {
    let mut sources = vec![(physical, ir.guest_len)];
    for op in &ir.ops {
        if let IrOp::Legacy(crate::legacy::LegacyOp::LiveField { bus, bytes, .. }) = op {
            let (lo, hi) = (*bus, *bus + u64::from(*bytes));
            let mut index = 0;
            while index < sources.len() {
                let (start, len) = sources[index];
                let end = start + u64::from(len);
                if hi <= start || end <= lo {
                    index += 1;
                } else if start < lo {
                    sources[index].1 = (lo - start) as u32;
                    index += 1;
                    if hi < end {
                        sources.insert(index, (hi, (end - hi) as u32));
                        index += 1;
                    }
                } else if hi < end {
                    sources[index] = (hi, (end - hi) as u32);
                    index += 1;
                } else {
                    sources.remove(index);
                }
            }
        }
    }
    sources
}

/// Publish the Machine compiles the worker finished (decision-30 §2), at the
/// top of a turn, as `drain_tier_up` does for Application.
#[cold]
#[inline(never)]
pub(super) fn drain(vm: &Vm, exit_word: &AtomicU64, sections: &AtomicU64) -> u64 {
    use crate::interruption::{CriticalSectionKind, EngineSection};
    let _section = EngineSection::enter(exit_word, sections, CriticalSectionKind::TierUpWait);
    let mut count = 0;
    let finished = vm.backend.tier_up_finished();
    #[cfg(feature = "test-hooks")]
    let _scope = crate::churn::Scope::enter(if finished.len() > 1 {
        "background/batch"
    } else {
        "background/per-unit"
    });
    for fin in finished {
        vm.handle_smc(exit_word);
        vm.cache.record_tier_bg_completed();
        let Some(key) = vm.cache.machine_request(fin.epoch) else {
            super::super::discard_materialized(vm, &fin.block);
            continue;
        };
        let _publish = EngineSection::enter(exit_word, sections, CriticalSectionKind::Publish);
        let published = vm.cache.publish_machine(
            key,
            fin.block.clone(),
            fin.compile_failure,
            fin.epoch,
            |sp| {
                for &(start, len) in sp {
                    vm.mem.mark_code_sources(start, len);
                }
            },
        );
        if published {
            count += 1;
        } else {
            vm.cache.release_source_tags(&vm.mem, &fin.spans);
            super::super::discard_materialized(vm, &fin.block);
        }
    }
    count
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
            flags: key_flags(context, &self.cpu),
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
                key_flags(context, &self.cpu),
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
        remaining: u64,
        boundary: &MachineBoundary,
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
        let eligible = !boundary.one_step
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
                let reason = self.refusal(vm, ir, boundary, remaining, paged);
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
                    key_flags(context, &self.cpu),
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
            if fill.admits(
                retired,
                ir.guest_start,
                key_flags(context, &self.cpu),
                &self.cpu.legacy.segments[crate::legacy::SegmentId::Cs as usize],
            ) {
                let linear = code_linear(&self.cpu, ir.guest_start & 0xffff_ffff);
                let key = machine_key(ir, slot.bus, context, &self.cpu, model);
                fill_slot(vm, fill, entry, &key, ir, linear);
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
        // SAFETY: `entry` is a Machine unit compiled to this ABI and live in
        // the guard's epoch, which this vCPU announces until the call returns.
        let mut code = unsafe { crate::jit_abi::call_block_in_mode(entry, &mut self.cpu, ctx) };
        // Decision-31 §2.3: the chain loop. No chain starts under the cold
        // epilogue's A20 and NMI terms (Q6, amended: the delivery log has
        // nothing to record for a completed compiled block). `cur` is the
        // running block's target; `None` for the first block, which `ir`
        // names.
        let chain = code == RET_CHAIN && !boundary.compiled_epilogue && chains(vm);
        #[cfg(feature = "test-hooks")]
        let chain = chain && !execution.paging.as_deref().is_some_and(|p| p.test_complete);
        if code == RET_CHAIN && !chain {
            census(counters, CHAIN_END_UNCHAINED);
        }
        let (mut cur, mut prefix, flags) = if chain {
            let chain_flags = key_flags(context, &self.cpu);
            let chain_edge = edge_key(
                chain_flags,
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
                    flags: flags.unwrap_or_else(|| key_flags(context, &self.cpu)),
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

    /// `RET_MACHINE_DEFER` at `ordinal` of a chained Segmented block whose
    /// rest holds a proof the live caches no longer give (decision-34 §7,
    /// J5a note 8, `stale_proofs`): its `ordinal` completed instructions end
    /// the turn, with RIP at the deferred instruction, as a STOP does;
    /// nothing of that instruction committed (decision-30 §3).
    #[cold]
    #[inline(never)]
    fn chained_defer(&mut self, ir: &IrBlock, ordinal: u64) -> Compiled {
        let c = ordinal & !HELPER_DEFER;
        debug_assert_eq!(
            self.cpu.rip,
            instruction_addr(ir, c),
            "a DEFER leaves RIP at its instruction"
        );
        let counters = self
            .legacy_execution
            .as_mut()
            .unwrap()
            .machine_jit
            .counters();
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
        counters.defers_at_zero += u64::from(c == 0);
        counters.compiled_retired += c;
        census(counters, CHAIN_END_DEFER);
        #[cfg(any(test, feature = "test-hooks"))]
        {
            counters.chained_defers[1] += 1;
        }
        // Decision-34 §5 (J5b): a chained block may hold a load before the
        // deferred instruction (only its own exits end the chain); the turn
        // then ends with that load's context change, as a STOP does.
        if machine_jit::loads_before(ir, c) {
            return Compiled::Walk(machine_jit::completed_at_boundary(c, false, true));
        }
        Compiled::Done {
            count: c,
            stop: true,
        }
    }

    /// Test-only: the first entry condition (E3-E10) that refused this
    /// turn's admitted block, as `machine_progress` tests them.
    #[cfg(any(test, feature = "test-hooks"))]
    #[cold]
    #[inline(never)]
    fn refusal(
        &self,
        vm: &Vm,
        ir: &Arc<IrBlock>,
        boundary: &MachineBoundary,
        remaining: u64,
        paged: bool,
    ) -> usize {
        let execution = self.legacy_execution.as_ref().unwrap();
        let paging = execution.paging.as_deref();
        if boundary.one_step {
            return if boundary.single_step {
                REFUSE_TRAP_FLAG
            } else if self.sti_shadow || self.ss_shadow & SS_HOLD != 0 {
                REFUSE_SHADOW
            } else if boundary.irq_pending {
                REFUSE_IRQ_PENDING
            } else if (self.device_cpu().intr && self.cpu.flags.if_) || self.device_cpu().invalidate
            {
                REFUSE_DEVICE_INTR
            } else {
                REFUSE_ONE_STEP_OTHER
            };
        }
        if remaining < u64::from(ir.icount) {
            REFUSE_BUDGET
        } else if boundary.instruction_retry
            || execution.event_retry.is_some()
            || self.cpu.mmio_retry_active
        {
            REFUSE_RETRY
        } else if boundary.task_pending {
            REFUSE_TASK
        } else if boundary.pending_io || self.cpu.port_string_in.is_some() {
            REFUSE_PENDING_IO
        } else if vm.mem.fetch_policy.is_some() {
            REFUSE_FETCH_POLICY
        } else if self.cpu.mxcsr & crate::jit_abi::fp::MODE_MASK != 0 {
            REFUSE_MXCSR
        } else if self.cpu.rflags_system & (1 << 16) != 0 {
            REFUSE_RF
        } else if !paged {
            unreachable!("an unpaged block refused by no condition")
        } else if !checked_page(&self.cpu, ir) {
            REFUSE_PAGE_CROSSING
        } else if paging.is_none_or(|state| !state.idle()) {
            REFUSE_PAGED_BUSY
        } else {
            REFUSE_PAGED_PROOF
        }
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
                flags: key_flags(context, &self.cpu),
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
                flags: key_flags(context, &self.cpu),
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

    /// `RET_MACHINE_DEFER` at ordinal `c`: the interpreter walks the rest of
    /// the block in this turn, and the two counts merge (decision-29 §4).
    fn deferred<const ROUTED: bool, const ORDER: u8>(
        &mut self,
        vm: &Vm,
        ir: &Arc<IrBlock>,
        context: MachineContext,
        c: u64,
        remaining: u64,
        exit_word: &AtomicU64,
    ) -> Progress {
        debug_assert!(c < u64::from(ir.icount), "a DEFER inside its block");
        debug_assert_eq!(
            self.cpu.rip,
            match ir.ops[machine_jit::instruction_op(ir, c)] {
                IrOp::InsnStart { guest_addr } => guest_addr,
                _ => unreachable!(),
            },
            "a DEFER leaves RIP at its instruction"
        );
        // Decision-34 (J5d): a real-mode Direct block's rest takes the walk
        // its block takes interpreted: the Shared one, or (J5b) for a block
        // holding a shared helper op the ordinary one below.
        let direct = ir
            .legacy_context
            .is_some_and(|c| c.segment_class == crate::SegmentClass::Direct);
        // Only a Direct block completes instructions before one that sets IF
        // (an STI); its other classes end blocks there.
        let remaining = if direct && !self.cpu.flags.if_ {
            self.deferred_alone(ir, c, remaining)
        } else {
            remaining
        };
        if direct && machine_jit::shared_walk(ir) {
            return self.deferred_direct::<ROUTED, ORDER>(vm, ir, c, remaining, exit_word);
        }
        // A device transfer the suffix serves in its pass is counted from c.
        if c != 0 {
            crate::vm::device::advance_armed(c);
        }
        let from = machine_jit::instruction_op(ir, c);
        // Decision-34 (J5e, J5c): a Checked block's rest takes its
        // ordinary walk (`execute_instructions_from`, the V86 pass in V86),
        // including paged V86. Unpaged Checked blocks may serve a port in
        // process inside the block (`BlockPass::port`); paged V86 port
        // instructions stay interpreted singletons.
        // A Direct block's (J5b) takes the ordinary walk as well; its IN and
        // OUT always defer.
        let checked = ir
            .legacy_context
            .is_some_and(|c| c.segment_class == crate::SegmentClass::Checked);
        if checked {
            self.want_port(vm, &ir.ops[from..]);
        }
        // xj-to9.79: a singleton outside the ordinary walk takes the walk the
        // dispatcher gives it (`BlockWalk::Protected`), which raises the
        // #GP, consults the I/O bitmap and issues the port exit itself.
        if !direct
            && ir.icount == 1
            && (machine_jit::system_singleton(ir) || !checked && !machine_jit::ordinary_walk(ir))
        {
            let suffix = if context.paging_enabled {
                // A compiled string resumes after filling its missing view
                // entry; only the deferred element belongs to this suffix.
                self.execute_paged::<ROUTED, ORDER>(vm, ir, context, 1, false)
            } else {
                let model = self.legacy_model.unwrap();
                let retired = self.retired;
                self.legacy_execution
                    .as_mut()
                    .unwrap()
                    .execute_protected_block::<ROUTED, ORDER>(
                        ir,
                        &mut self.cpu,
                        &vm.mem,
                        &mut self.interp_scratch,
                        model,
                        retired,
                    )
            };
            let counters = self
                .legacy_execution
                .as_mut()
                .unwrap()
                .machine_jit
                .counters();
            counters.defers_at_zero += 1;
            counters.suffix[machine_jit::suffix_kind(&suffix)] += 1;
            return suffix;
        }
        // Decision-32 §3: a paged block's rest takes the paged walk, which
        // walks, sets A and D, raises #PF and publishes CR2 itself.
        let suffix = if self.cpu.legacy.cr0 & (1 << 31) != 0 {
            self.execute_paged_from::<ROUTED, ORDER>(vm, ir, remaining - c, from)
        } else {
            let execution = self.legacy_execution.as_mut().unwrap();
            machine_jit::execute_suffix::<ROUTED, ORDER>(
                ir,
                &mut self.cpu,
                &vm.mem,
                &mut self.interp_scratch,
                remaining - c,
                exit_word,
                &mut execution.task_switch,
                from,
            )
        };
        // Ordinary blocks hold no string instruction but a Direct block's
        // (J5b), whose REP iterations are steps that retire nothing: every
        // other step the suffix took retired one, and RIP stands where the
        // merged count says.
        debug_assert!(
            direct || suffix.steps == suffix.retired,
            "a suffix step that retired nothing"
        );
        debug_assert!(
            c + suffix.retired >= u64::from(ir.icount)
                || self.cpu.rip == instruction_addr(ir, c + suffix.retired),
            "a suffix stopped at {:#x} after {} instructions",
            self.cpu.rip,
            c + suffix.retired
        );
        let execution = self.legacy_execution.as_mut().unwrap();
        let counters = execution.machine_jit.counters();
        counters.compiled_retired += c;
        counters.defers_at_zero += u64::from(c == 0);
        counters.suffix[machine_jit::suffix_kind(&suffix)] += 1;
        Progress {
            steps: c + suffix.steps,
            retired: c + suffix.retired,
            ..suffix
        }
    }

    /// The budget of a deferred rest with IF = 0: its deferred instruction
    /// alone while an interrupt input waits for IF (a pending IRQ, INTR or a
    /// stop-when-ready run) and the block can set IF before its last
    /// instruction. The dispatcher runs such a block one unit at a time
    /// (`stop_when_ready_capped`, `device::Run::cap`), so a turn's first
    /// block that can is never compiled in it; but a chain enters one without
    /// the dispatcher, and compiled code never sets IF inside a block, so the
    /// chained block reaches the instruction that does by a DEFER. The
    /// interrupt is recognized at the boundary after that instruction, or the
    /// one after the STI shadow's (SDM Vol 2B STI p. 4-672; Vol 3A §7.8.1
    /// p. 7-8), which the next turns find (xj-to9.145).
    #[cold]
    #[inline(never)]
    fn deferred_alone(&self, ir: &IrBlock, c: u64, remaining: u64) -> u64 {
        let stop_when_ready = self
            .legacy_execution
            .as_ref()
            .and_then(|execution| execution.machine_jit.compiling.as_deref())
            .is_some_and(|state| state.stop_when_ready);
        if (self.pending_irq.is_some() || self.device_cpu().intr || stop_when_ready)
            && crate::vm::device::sets_if_before_last(ir)
        {
            remaining.min(c + 1)
        } else {
            remaining
        }
    }

    /// `RET_MACHINE_DEFER` at ordinal `c` of a real-mode Direct block
    /// (decision-34, J5d): the Shared walk of its instructions from `c`, in
    /// this turn, as `execute_block` walks the whole block. The walk starts
    /// at a block's first op, so from `c` > 0 it walks the block's suffix
    /// (`direct_suffix`), a block of the same instructions whose armed
    /// in-block hook counts from `c`. Nothing the compiled prefix completed
    /// arms a shadow or takes an event (E3: none was pending at entry), so
    /// the walk starts with none.
    #[cold]
    #[inline(never)]
    fn deferred_direct<const ROUTED: bool, const ORDER: u8>(
        &mut self,
        vm: &Vm,
        ir: &Arc<IrBlock>,
        c: u64,
        remaining: u64,
        exit_word: &AtomicU64,
    ) -> Progress {
        let suffix = if c == 0 {
            ir.clone()
        } else {
            let suffix = self
                .legacy_execution
                .as_mut()
                .unwrap()
                .machine_jit
                .compiling
                .as_deref_mut()
                .expect("a compiling run")
                .direct_suffix(ir, c);
            crate::vm::device::rebase_armed(&suffix, c);
            suffix
        };
        self.want_port(vm, &suffix.ops);
        let progress = crate::interp::legacy::execute_shared::<ROUTED, ORDER, false, true>(
            &suffix,
            &mut self.cpu,
            &vm.mem,
            &mut self.interp_scratch,
            remaining - c,
            exit_word,
            false,
            0,
            false,
            self.nmi_state & NMI_BLOCKED != 0,
        );
        if c != 0 {
            crate::vm::device::rebase_armed(ir, 0);
        }
        let counters = self
            .legacy_execution
            .as_mut()
            .unwrap()
            .machine_jit
            .counters();
        counters.compiled_retired += c;
        counters.defers_at_zero += u64::from(c == 0);
        counters.suffix[machine_jit::suffix_kind(&progress)] += 1;
        Progress {
            steps: c + progress.steps,
            retired: c + progress.retired,
            ..progress
        }
    }

    /// A deferred Direct or Checked instruction, `ops` from its marker, that
    /// is an IN or OUT of a port served in process, in a run without the
    /// in-block hook: runs create it from now on (`Compiling::ports_wanted`),
    /// as `singleton_admitted` asks.
    fn want_port(&mut self, vm: &Vm, ops: &[IrOp]) {
        let port = ops
            .iter()
            .skip(1)
            .take_while(|op| !matches!(op, IrOp::InsnStart { .. }));
        let Some((port, size)) = port
            .filter_map(|op| match op {
                IrOp::PortIo { port, size, .. } => Some((*port, *size)),
                _ => None,
            })
            .next()
        else {
            return;
        };
        let port = match port {
            crate::ir::Val::Imm(port) => port & 0xffff,
            crate::ir::Val::Temp(_) => self.cpu.gpr[2] & 0xffff,
        };
        if vm
            .device_table
            .serves(crate::vm::device::DeviceSpace::Port, port, size)
        {
            if let Some(state) = self
                .legacy_execution
                .as_mut()
                .unwrap()
                .machine_jit
                .compiling
                .as_deref_mut()
            {
                state.ports_wanted = true;
            }
        }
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
        let flags = key_flags(context, &self.cpu);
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
                    _ if key_flags(context, &self.cpu) != flags => Some(CHAIN_END_FLAGS),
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
            crate::interp::legacy::execute_instructions::<ROUTED, ORDER>(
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

// Probe unequal edges after the equal-edge loop returns, so its current
// target and prefix need not stay live across a probe inside that loop.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn run_machine_chain<'g>(
    cpu: &mut CpuState,
    ctx: &mut MemCtx,
    ir: &IrBlock,
    guard: &'g crate::code_lifetime::ExecutionGuard<'_>,
    lifetime: &crate::code_lifetime::CodeLifetime,
    exit_word: &AtomicU64,
    remaining: u64,
    chain_flags: u32,
    chain_edge: u64,
    paging: Option<&super::paging::State>,
    chained: &mut u64,
    hook: Option<&crate::vm::device::InBlock>,
    #[cfg(any(test, feature = "test-hooks"))] counters: &mut MachineJitCounters,
    #[cfg(any(test, feature = "test-hooks"))] vm: &Vm,
    #[cfg(any(test, feature = "test-hooks"))] retired: u64,
) -> (u64, Option<&'g MachineTarget>, u64) {
    let mut start: Option<&MachineTarget> = None;
    let mut prefix = 0;
    loop {
        let first = start.map_or(ir, |t| &**t.ir());
        let (code, last, local) = run_machine_chain_segment(
            cpu,
            ctx,
            first,
            guard,
            lifetime,
            exit_word,
            remaining - prefix,
            chain_edge,
            chained,
            hook,
            #[cfg(any(test, feature = "test-hooks"))]
            counters,
            #[cfg(any(test, feature = "test-hooks"))]
            vm,
            #[cfg(any(test, feature = "test-hooks"))]
            {
                retired + prefix
            },
        );
        assert!(
            code != INVALID_SEGMENT_RETURN,
            "invalid compiled Machine return code"
        );
        prefix += local;
        let cur = last.or(start);
        if code != UNEQUAL_EDGE {
            return (code, cur, prefix);
        }
        let code = RET_CHAIN;
        // SAFETY: the segment loaded this descriptor under the same guard;
        // `ctx` is per-vCPU and unchanged since that segment returned.
        let t = unsafe { &*(ctx.next_entry as *const MachineTarget) };
        let completed = cur.map_or(u64::from(ir.icount), |t| u64::from(t.icount));
        let done = prefix + completed;
        let fits = remaining - done >= u64::from(t.icount);
        let matched = paged_chain_target(
            cpu,
            paging,
            t.edge,
            chain_edge,
            #[cfg(any(test, feature = "test-hooks"))]
            vm,
            #[cfg(any(test, feature = "test-hooks"))]
            counters,
            #[cfg(any(test, feature = "test-hooks"))]
            fits,
        );
        if !matched || !fits {
            if t.edge & STRING_EDGE != 0 {
                return string_edge(
                    cpu,
                    ctx,
                    u64::from(ir.icount),
                    guard.epoch(),
                    lifetime,
                    exit_word,
                    remaining,
                    chain_flags,
                    chain_edge,
                    paging,
                    chained,
                    cur,
                    prefix,
                    t,
                    #[cfg(any(test, feature = "test-hooks"))]
                    counters,
                    #[cfg(any(test, feature = "test-hooks"))]
                    vm,
                    #[cfg(any(test, feature = "test-hooks"))]
                    retired,
                );
            }
            let reason = if matched {
                CHAIN_END_BUDGET
            } else if t.flags != chain_flags {
                CHAIN_END_FLAGS
            } else {
                CHAIN_END_PAGE
            };
            #[cfg(any(test, feature = "test-hooks"))]
            census(counters, reason);
            #[cfg(not(any(test, feature = "test-hooks")))]
            let _ = reason;
            return (code, cur, prefix);
        }
        debug_assert_eq!(cpu.rip, t.ir().guest_start, "a chained block's entry");
        #[cfg(any(test, feature = "test-hooks"))]
        {
            counters.continues += 1;
            counters.compiled_retired += completed;
            counters.entries += 1;
            counters.chained += 1;
            crate::vm::invalidation::kept(crate::vm::invalidation::Dependent::ChainSlots);
            counters.chained_loads +=
                machine_jit::continuing_loads(cur.map_or(ir, |t| &**t.ir()), completed);
        }
        if let Some(hook) = hook {
            hook.advance(t.ir(), completed);
        }
        *chained += 1;
        prefix = done;
        start = Some(t);
        ctx.machine_ordinal = 0;
        debug_assert!(
            !machine_jit::string_singleton(t.ir()),
            "a chain entered a string singleton"
        );
        // SAFETY: the segment validated the word and epoch, the cold probe
        // validated this fetch, and the same guard still pins the entry.
        let code = unsafe { crate::jit_abi::call_block_in_mode(t.entry, cpu, ctx) };
        if code != RET_CHAIN {
            return (code, start, prefix);
        }
    }
}

// Image ownership and request arguments never enter this loop's register set.
// The caller's guard pins every descriptor and unit until it clones the last IR.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn run_machine_chain_segment<'g>(
    cpu: &mut CpuState,
    ctx: &mut MemCtx,
    ir: &IrBlock,
    guard: &'g crate::code_lifetime::ExecutionGuard<'_>,
    lifetime: &crate::code_lifetime::CodeLifetime,
    exit_word: &AtomicU64,
    remaining: u64,
    chain_edge: u64,
    chained: &mut u64,
    hook: Option<&crate::vm::device::InBlock>,
    #[cfg(any(test, feature = "test-hooks"))] counters: &mut MachineJitCounters,
    #[cfg(any(test, feature = "test-hooks"))] vm: &Vm,
    #[cfg(any(test, feature = "test-hooks"))] retired: u64,
) -> (u64, Option<&'g MachineTarget>, u64) {
    let epoch = guard.epoch();
    let n = u64::from(ir.icount);
    let mut cur: Option<&MachineTarget> = None;
    let mut prefix = 0;
    let mut code = RET_CHAIN;
    loop {
        let completed = cur.map_or(n, |t| u64::from(t.icount));
        #[cfg(debug_assertions)]
        machine_jit::assert_canonical_loads(cpu, cur.map_or(ir, |t| &**t.ir()), completed);
        debug_assert!(
            static_successor(cur.map_or(ir, |t| &**t.ir()), cpu.rip),
            "a chained block completed at {:#x}, no successor of its block",
            cpu.rip
        );
        // SAFETY: a filled Machine slot holds a `MachineTarget`,
        // published with Release and loaded with acquire; this vCPU
        // has participated in `epoch` since before that load, so the
        // descriptor is not reclaimed until the guard drops.
        let t = unsafe { &*(ctx.next_entry as *const MachineTarget) };
        let done = prefix + completed;
        #[cfg(any(test, feature = "test-hooks"))]
        edge_hook(vm, exit_word, retired + done);
        // §4.3 the dispatch word, §5 the epoch, §2.5 the flags, §4.1
        // the budget (E4 at every chained entry).
        let end = if exit_word.load(Ordering::Relaxed) != 0 {
            Some(CHAIN_END_WORD)
        } else if lifetime.epoch() != epoch {
            Some(CHAIN_END_EPOCH)
        } else if t.edge != chain_edge {
            return (UNEQUAL_EDGE, cur, prefix);
        } else if remaining - done < u64::from(t.icount) {
            Some(CHAIN_END_BUDGET)
        } else {
            None
        };
        if let Some(reason) = end {
            // A completion of `cur`, at RIP = t's start.
            #[cfg(any(test, feature = "test-hooks"))]
            census(counters, reason);
            #[cfg(not(any(test, feature = "test-hooks")))]
            let _ = reason;
            break;
        }
        debug_assert_eq!(cpu.rip, t.ir().guest_start, "a chained block's entry");
        #[cfg(any(test, feature = "test-hooks"))]
        {
            counters.continues += 1;
            counters.compiled_retired += completed;
            counters.entries += 1;
            counters.chained += 1;
            crate::vm::invalidation::kept(crate::vm::invalidation::Dependent::ChainSlots);
            counters.chained_loads +=
                machine_jit::continuing_loads(cur.map_or(ir, |t| &**t.ir()), completed);
        }
        // §4.4: the in-block device hook follows the running block.
        if let Some(hook) = hook {
            hook.advance(t.ir(), completed);
        }
        *chained += 1;
        prefix = done;
        cur = Some(t);
        ctx.machine_ordinal = 0;
        debug_assert!(
            !machine_jit::string_singleton(t.ir()),
            "a chain entered a string singleton"
        );
        // SAFETY: published only while live (`fill_slot`), and its
        // retirement would have advanced the epoch the edge tested,
        // which the guard pins against reclamation.
        code = unsafe { crate::jit_abi::call_block_in_mode(t.entry, cpu, ctx) };
        if code != RET_CHAIN {
            if code == UNEQUAL_EDGE {
                return (INVALID_SEGMENT_RETURN, cur, prefix);
            }
            break;
        }
    }
    (code, cur, prefix)
}

// A cold caller already running the string dispatcher encountered another
// string target in the plain loop. Return its untouched edge to that caller.
const RET_STRING_EDGE: u64 = u64::MAX - 2;

// Keep cold Rust accounting behind the same non-unwinding boundary as native
// helper calls, preserving the ordinary chain's and entry's unwind properties.
#[inline(always)]
fn native_string_boundary<F: FnOnce() -> R, R>(body: F) -> R {
    #[cold]
    #[inline(never)]
    unsafe extern "C" fn invoke<F: FnOnce() -> R, R>(opaque: *mut u8) {
        // SAFETY: the initialized payload is exclusive and live for this call.
        let payload =
            unsafe { &mut *opaque.cast::<(std::mem::MaybeUninit<F>, std::mem::MaybeUninit<R>)>() };
        // SAFETY: this thunk consumes the initialized closure exactly once.
        let body = unsafe { payload.0.as_ptr().read() };
        payload.1.write(body());
    }
    let mut payload = (
        std::mem::MaybeUninit::new(body),
        std::mem::MaybeUninit::<R>::uninit(),
    );
    // SAFETY: invoke consumes F and initializes R before returning. Its C
    // boundary cannot unwind past the payload, whose moved F is never dropped twice.
    unsafe {
        invoke::<F, R>(std::ptr::from_mut(&mut payload).cast());
        payload.1.assume_init()
    }
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn string_edge<'g>(
    cpu: &mut CpuState,
    ctx: &mut MemCtx,
    n: u64,
    epoch: u64,
    lifetime: &crate::code_lifetime::CodeLifetime,
    exit_word: &AtomicU64,
    remaining: u64,
    chain_flags: u32,
    chain_edge: u64,
    paging: Option<&super::paging::State>,
    chained: &mut u64,
    cur: Option<&'g MachineTarget>,
    prefix: u64,
    target: &'g MachineTarget,
    #[cfg(any(test, feature = "test-hooks"))] counters: &mut MachineJitCounters,
    #[cfg(any(test, feature = "test-hooks"))] vm: &Vm,
    #[cfg(any(test, feature = "test-hooks"))] retired: u64,
) -> (u64, Option<&'g MachineTarget>, u64) {
    native_string_boundary(|| {
        // SAFETY: the compiling run retains this vCPU's view.
        let view = ctx.ret_stack as *mut crate::jit_abi::machine::MachineTlb;
        if unsafe { (*compiled_string_state(view)).active } {
            return (RET_STRING_EDGE, cur, prefix);
        }
        let completed = cur.map_or(n, |t| u64::from(t.icount));
        let done = prefix + completed;
        if let Some(reason) = string_edge_end(
            cpu,
            target,
            lifetime,
            epoch,
            exit_word,
            remaining - done,
            chain_flags,
            chain_edge,
            paging,
            #[cfg(any(test, feature = "test-hooks"))]
            vm,
            #[cfg(any(test, feature = "test-hooks"))]
            counters,
        ) {
            #[cfg(any(test, feature = "test-hooks"))]
            census(counters, reason);
            #[cfg(not(any(test, feature = "test-hooks")))]
            let _ = reason;
            return (RET_CHAIN, cur, prefix);
        }
        // A separate announcement keeps the plain loop's guard and its initial
        // IR pointer out of the loop's live register set.
        // SAFETY: this vCPU's view is retained by the run.
        let domain = unsafe {
            (*compiled_string_state(view))
                .lifetime
                .as_ref()
                .unwrap()
                .clone()
        };
        let mut participant = domain.participant();
        let guard = participant.enter();
        if guard.epoch() != epoch {
            return (RET_CHAIN, cur, prefix);
        }
        #[cfg(any(test, feature = "test-hooks"))]
        {
            counters.continues += 1;
            counters.compiled_retired += completed;
        }
        let (code, last, prefix) = crate::vm::device::with_in_block(|hook| {
            if let Some(hook) = hook {
                hook.advance(target.ir(), completed);
            }
            run_string_units(
                cpu,
                ctx,
                &guard,
                lifetime,
                exit_word,
                remaining,
                chain_flags,
                chain_edge,
                paging,
                chained,
                hook,
                done,
                done,
                target,
                #[cfg(any(test, feature = "test-hooks"))]
                counters,
                #[cfg(any(test, feature = "test-hooks"))]
                vm,
                #[cfg(any(test, feature = "test-hooks"))]
                retired,
            )
        });
        // SAFETY: the caller's original epoch announcement remains active until
        // it clones this descriptor's IR. It pins every unit the cold guard used.
        (
            code,
            last.map(|t| unsafe { &*(t as *const MachineTarget) }),
            prefix,
        )
    })
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn string_edge_end(
    cpu: &CpuState,
    target: &MachineTarget,
    lifetime: &crate::code_lifetime::CodeLifetime,
    epoch: u64,
    word: &AtomicU64,
    remaining: u64,
    flags: u32,
    edge: u64,
    paging: Option<&super::paging::State>,
    #[cfg(any(test, feature = "test-hooks"))] vm: &Vm,
    #[cfg(any(test, feature = "test-hooks"))] counters: &mut MachineJitCounters,
) -> Option<usize> {
    if word.load(Ordering::Relaxed) != 0 {
        Some(CHAIN_END_WORD)
    } else if lifetime.epoch() != epoch {
        Some(CHAIN_END_EPOCH)
    } else if target.edge & !STRING_EDGE != edge
        && !paged_chain_target(
            cpu,
            paging,
            target.edge & !STRING_EDGE,
            edge,
            #[cfg(any(test, feature = "test-hooks"))]
            vm,
            #[cfg(any(test, feature = "test-hooks"))]
            counters,
            #[cfg(any(test, feature = "test-hooks"))]
            {
                remaining >= u64::from(target.icount)
            },
        )
    {
        Some(if target.flags != flags {
            CHAIN_END_FLAGS
        } else {
            CHAIN_END_PAGE
        })
    } else if remaining < u64::from(target.icount) {
        Some(CHAIN_END_BUDGET)
    } else {
        None
    }
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn run_string_units<'g>(
    cpu: &mut CpuState,
    ctx: &mut MemCtx,
    guard: &'g crate::code_lifetime::ExecutionGuard<'_>,
    lifetime: &crate::code_lifetime::CodeLifetime,
    exit_word: &AtomicU64,
    remaining: u64,
    flags: u32,
    edge: u64,
    paging: Option<&super::paging::State>,
    chained: &mut u64,
    hook: Option<&crate::vm::device::InBlock>,
    mut prefix_steps: u64,
    mut prefix_retired: u64,
    mut target: &'g MachineTarget,
    #[cfg(any(test, feature = "test-hooks"))] counters: &mut MachineJitCounters,
    #[cfg(any(test, feature = "test-hooks"))] vm: &Vm,
    #[cfg(any(test, feature = "test-hooks"))] retired: u64,
) -> (u64, Option<&'g MachineTarget>, u64) {
    use crate::jit_abi::machine::{MachineTlb, StringChainResult, STRING_RETIRED, STRING_STEPS};
    let view = ctx.ret_stack as *mut MachineTlb;
    // SAFETY: this vCPU alone runs this cold dispatcher.
    unsafe {
        (*compiled_string_state(view)).active = true;
    }
    let (code, ordinal, slot) = loop {
        #[cfg(any(test, feature = "test-hooks"))]
        {
            counters.entries += 1;
            counters.chained += 1;
            crate::vm::invalidation::kept(crate::vm::invalidation::Dependent::ChainSlots);
        }
        *chained += 1;
        if target.edge & STRING_EDGE != 0 {
            // SAFETY: this vCPU's helper is not running while its budget is set.
            unsafe {
                (*view).budget = remaining - prefix_steps;
            }
        }
        ctx.machine_ordinal = 0;
        // SAFETY: the validated descriptor and executable entry are pinned by guard.
        let mut code = unsafe { crate::jit_abi::call_block_in_mode(target.entry, cpu, ctx) };
        if code == RET_CHAIN {
            let (next_code, last, prefix) = run_machine_chain(
                cpu,
                ctx,
                target.ir(),
                guard,
                lifetime,
                exit_word,
                remaining - prefix_steps,
                flags,
                edge,
                paging,
                chained,
                hook,
                #[cfg(any(test, feature = "test-hooks"))]
                counters,
                #[cfg(any(test, feature = "test-hooks"))]
                vm,
                #[cfg(any(test, feature = "test-hooks"))]
                (retired + prefix_retired),
            );
            code = next_code;
            target = last.unwrap_or(target);
            prefix_steps += prefix;
            prefix_retired += prefix;
        }
        let ordinal = ctx.machine_ordinal;
        if code == RET_LINK && ordinal & crate::jit_abi::machine::FAR_TRANSFER != 0 {
            // CS changed: complete through the far result's full context refresh.
            // Its next turn performs the ordinary guarded far-target lookup.
            #[cfg(any(test, feature = "test-hooks"))]
            far::note_far(counters, target.ir());
            break (
                RET_MACHINE_FAR_RESULT,
                (RET_LINK << 32) | (ordinal & (HELPER_DEFER | u64::from(u32::MAX))),
                0,
            );
        }
        let string = code == RET_MACHINE_STRING;
        let completed = if string { 1 } else { u64::from(target.icount) };
        let steps = if string {
            ordinal & STRING_STEPS
        } else {
            completed
        };
        if string && ordinal & STRING_RETIRED == 0 {
            break (code, ordinal, 0);
        }
        let next = if string {
            // SAFETY: this slot belongs to the unit just called under guard.
            let next = unsafe { (*(ctx.link_slot as *const AtomicU64)).load(Ordering::Acquire) };
            if next == 0 {
                break (code, ordinal, ctx.link_slot);
            }
            // SAFETY: filled slots name immutable descriptors retained by guard.
            unsafe { &*(next as *const MachineTarget) }
        } else if code == RET_STRING_EDGE {
            // SAFETY: the plain loop returned this still-pinned string edge.
            unsafe { &*(ctx.next_entry as *const MachineTarget) }
        } else {
            break (
                code,
                ordinal,
                if code == RET_LINK { ctx.link_slot } else { 0 },
            );
        };
        #[cfg(any(test, feature = "test-hooks"))]
        if string {
            edge_hook(vm, exit_word, retired + prefix_retired + completed);
        }
        if let Some(reason) = string_edge_end(
            cpu,
            next,
            lifetime,
            guard.epoch(),
            exit_word,
            remaining - prefix_steps - steps,
            flags,
            edge,
            paging,
            #[cfg(any(test, feature = "test-hooks"))]
            vm,
            #[cfg(any(test, feature = "test-hooks"))]
            counters,
        ) {
            #[cfg(any(test, feature = "test-hooks"))]
            census(counters, reason);
            #[cfg(not(any(test, feature = "test-hooks")))]
            let _ = reason;
            break (if string { code } else { RET_CHAIN }, ordinal, 0);
        }
        #[cfg(any(test, feature = "test-hooks"))]
        {
            counters.continues += 1;
            counters.compiled_retired += completed;
            if string {
                counters.string_steps += steps;
                counters.string_entries += 1;
                counters.string_chains += 1;
            }
        }
        if let Some(hook) = hook {
            if string {
                hook.advance_string(next.ir(), steps);
            } else {
                hook.advance(next.ir(), completed);
            }
        }
        prefix_retired += completed;
        prefix_steps += steps;
        target = next;
    };
    // SAFETY: the caller consumes this payload after compiled execution ends.
    unsafe {
        (*compiled_string_state(view)).ctx = 0;
        (*compiled_string_state(view)).active = false;
        (*compiled_string_state(view)).result = Some(StringChainResult {
            code,
            ordinal,
            prefix_steps,
            prefix_retired,
            epoch: guard.epoch(),
            link_slot: slot,
        });
    }
    (RET_MACHINE_STRING_CHAIN, Some(target), 0)
}

/// Resolve an empty executable slot off the compiled turn's hot path.
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn acquire_machine_entry<const ROUTED: bool, const ORDER: u8>(
    vm: &Vm,
    ir: &Arc<IrBlock>,
    cpu: &CpuState,
    context: MachineContext,
    model: MachineModelId,
    generation: crate::vm::invalidation::SourceGeneration,
    physical: Option<u64>,
    proofs: super::ProofImages<'_>,
    slot: &mut Slot,
    counters: &mut MachineJitCounters,
    direct_images: &mut Vec<(Arc<IrBlock>, Arc<crate::cache::MachineLiftImage>)>,
    #[cfg(any(test, feature = "test-hooks"))] census_row: &mut Option<u8>,
    #[cfg(any(test, feature = "test-hooks"))] cold_census: &mut Option<Box<ColdCensus>>,
    #[cfg(feature = "test-hooks")] churn_census: &mut Option<Box<crate::churn::ChurnCensus>>,
    epoch: u64,
    exit_word: &AtomicU64,
    #[cfg(any(test, feature = "test-hooks"))] census_key: Option<ColdKey>,
) -> Option<crate::CompiledPtr> {
    let mut source = || {
        let source = proofs.source(vm, cpu, context, ir, generation)?;
        if context.segment_class == crate::SegmentClass::Direct {
            if let Some(image) = &source.image {
                if !direct_images
                    .iter()
                    .any(|(known, _)| Arc::ptr_eq(known, ir))
                {
                    if direct_images.len() == 8 {
                        direct_images.remove(0);
                    }
                    direct_images.push((ir.clone(), image.clone()));
                }
            }
        }
        Some(source)
    };
    // Decision-32 Q7: a fresh slot (a new lift of a block, after a
    // relift that a CR3 load forced, or a memo conflict) looks the
    // shared map up once, so a unit another lift, address space
    // or vCPU published is entered at once.
    let found = if slot.looked {
        None
    } else {
        slot.looked = true;
        if physical.is_some_and(|physical| {
            vm.cache
                .machine_key_present(&machine_key(ir, physical, context, cpu, model))
        }) {
            fresh_lookup(
                vm,
                ir,
                physical,
                context,
                cpu,
                model,
                generation,
                source().as_ref(),
            )
        } else {
            None
        }
    };
    let ready = match slot.request {
        _ if found.is_some() => true,
        Request::None => {
            slot.hot += 1;
            vm.machine_jit != MachineJitMode::Off || slot.hot >= vm.tier_up_after.unwrap_or(1)
        }
        // Look again after a publication, and retry a request
        // that was refused or rejected every threshold's turns.
        Request::Waiting(seen) => {
            slot.hot += 1;
            vm.cache.machine_published() != seen || slot.hot >= vm.tier_up_after.unwrap_or(1)
        }
        Request::Failed => false,
    };
    if !ready {
        let reason = match slot.request {
            Request::None if slot.busy => NO_UNIT_BUSY,
            Request::None => NO_UNIT_COLD,
            // A retry the backend refused: nothing is in flight.
            Request::Waiting(_) if slot.busy => NO_UNIT_BUSY,
            Request::Waiting(_) => usize::from(slot.held),
            Request::Failed => NO_UNIT_FAILED,
        };
        tally_no_unit!(counters, census_row, reason);
        #[cfg(any(test, feature = "test-hooks"))]
        if let (Some(key), Some(cold)) = (census_key, cold_census.as_deref_mut()) {
            let stats = cold.keys.entry(key).or_default();
            stats.max_hot = stats.max_hot.max(slot.hot);
            if reason == NO_UNIT_COLD {
                stats.cold_turns += 1;
                cold.pending = Some(key);
            }
        }
        return None;
    }
    #[cfg(any(test, feature = "test-hooks"))]
    if let (Some(key), Some(cold)) = (census_key, cold_census.as_deref_mut()) {
        let stats = cold.keys.entry(key).or_default();
        stats.max_hot = stats.max_hot.max(slot.hot);
        stats.reached = true;
    }
    let physical = physical?;
    let (found, compiled) = if let Some(found) = found {
        (found, false)
    } else {
        let key = machine_key(ir, physical, context, cpu, model);
        // `tier_up` names the unit by it (decision-35 §5); Flat32's
        // key leaves it out, as its class implies a zero base.
        debug_assert_eq!(
            key.code_segment.0,
            cpu.legacy.segments[crate::legacy::SegmentId::Cs as usize].base
        );
        let config = crate::jit_abi::machine::access_config(
            crate::legacy::physical_mask(context.generation),
            ROUTED,
            ORDER,
        ) | if cpu.legacy.a20_enabled != 0 {
            crate::jit_abi::machine::CONFIG_A20_ENABLED
        } else {
            0
        };
        let Some(unit) = tier_up(
            vm,
            ir,
            key,
            physical,
            generation,
            config,
            source().as_ref(),
            slot,
            exit_word,
        ) else {
            let reason = match slot.request {
                Request::Failed => NO_UNIT_FAILED,
                Request::Waiting(_) if !slot.busy => usize::from(slot.held),
                Request::Waiting(_) | Request::None => NO_UNIT_BUSY,
            };
            tally_no_unit!(counters, census_row, reason);
            return None;
        };
        unit
    };
    counters.compiled += u64::from(compiled);
    slot.entry = Some((found, epoch));
    slot.bus = physical;
    #[cfg(feature = "test-hooks")]
    if let Some(churn) = churn_census.as_deref_mut() {
        churn.adopted(machine_key(ir, physical, context, cpu, model));
    }
    if slot.delay != 0 {
        tally_no_unit!(counters, census_row, NO_UNIT_DELAYED);
        return None;
    }
    Some(found)
}

/// Keep only bytes read inside the validated lift window, under that proof's
/// generation. A later request may consume them; a later lift may compare them.
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn capture_lift(
    vm: &Vm,
    cpu: &CpuState,
    context: MachineContext,
    model: MachineModelId,
    ir: &Arc<IrBlock>,
    physical: u64,
    generation: crate::vm::invalidation::SourceGeneration,
    bytes: Vec<u8>,
) -> Option<Arc<crate::cache::MachineLiftImage>> {
    if !capture_admitted(cpu, context, ir) {
        return None;
    }
    let key = machine_key(ir, physical, context, cpu, model);
    vm.cache.machine_lift_image(key, generation, bytes)
}

#[cold]
pub(super) fn captures(vm: &Vm) -> bool {
    compiles(vm) && !matches!(vm.machine_jit, MachineJitMode::Scripted(_))
}

/// The lift's read buffer is retained only for runs and contexts that compile.
pub(super) fn capture_context(enabled: bool, context: MachineContext) -> bool {
    enabled
        && context.generation == crate::CpuGeneration::I386
        && matches!(context.cpl, 0 | 3)
        && (context.segment_class != crate::SegmentClass::Checked
            || !context.paging_enabled
            || context.regime == crate::MachineRegime::Virtual8086)
}

#[cold]
pub(super) fn capture_admitted(cpu: &CpuState, context: MachineContext, ir: &IrBlock) -> bool {
    if context.paging_enabled && !checked_page(cpu, ir) {
        return false;
    }
    match context.segment_class {
        crate::SegmentClass::Direct => machine_jit::direct_block(ir),
        crate::SegmentClass::Checked => checked_page(cpu, ir) && machine_jit::checked_block(ir),
        crate::SegmentClass::Segmented => {
            checked_page(cpu, ir)
                && (machine_jit::segmented_block(ir) || machine_jit::string_singleton(ir))
        }
        crate::SegmentClass::Flat32 => {
            matches!(BlockWalk::for_flat32(ir), BlockWalk::Direct)
                || machine_jit::system_singleton(ir)
                || machine_jit::string_singleton(ir)
        }
    }
}

// Demotion gates new compilation. A retained unit can be revalidated under
// its fresh source proof, without extending any value's hot-path lifetime.
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn demoted_unit_available(
    vm: &Vm,
    ir: &Arc<IrBlock>,
    physical: Option<u64>,
    context: MachineContext,
    cpu: &CpuState,
    model: MachineModelId,
    generation: crate::vm::invalidation::SourceGeneration,
    proofs: super::ProofImages<'_>,
    participant: &mut crate::code_lifetime::ExecutionParticipant,
) -> bool {
    if !physical.is_some_and(|bus| {
        vm.cache
            .machine_key_present(&machine_key(ir, bus, context, cpu, model))
    }) {
        return false;
    }
    let _guard = participant.enter();
    let source = proofs.source(vm, cpu, context, ir, generation);
    fresh_lookup(
        vm,
        ir,
        physical,
        context,
        cpu,
        model,
        generation,
        source.as_ref(),
    )
    .is_some()
}

/// Decision-32 Q7: the shared unit of a block's key, looked up once when a
/// vCPU first meets that lift.
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn fresh_lookup(
    vm: &Vm,
    ir: &Arc<IrBlock>,
    physical: Option<u64>,
    context: MachineContext,
    cpu: &CpuState,
    model: MachineModelId,
    generation: crate::vm::invalidation::SourceGeneration,
    source: Option<&super::MachineSource>,
) -> Option<crate::CompiledPtr> {
    let source = source?;
    let key = machine_key(ir, physical?, context, cpu, model);
    let image = source.image.as_ref();
    vm.cache
        .revalidate_machine_unit(&key, generation, ir, image, |sources| {
            for &(start, len) in sources {
                vm.mem.mark_code_sources(start, len);
            }
        })
}

/// Find or start this block's shared unit (decision-30 §2). A published unit
/// is returned, with whether this call compiled it; otherwise a request is made: background in production, a
/// synchronous compile in the Forced and Delayed test modes (decision-29 §9).
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn tier_up(
    vm: &Vm,
    ir: &Arc<IrBlock>,
    key: crate::cache::MachineBlockKey,
    physical: u64,
    generation: crate::vm::invalidation::SourceGeneration,
    config: u64,
    source: Option<&super::MachineSource>,
    slot: &mut Slot,
    exit_word: &AtomicU64,
) -> Option<(crate::CompiledPtr, bool)> {
    let seen = vm.cache.machine_published();
    if let Some(image) = source.and_then(|source| source.image.as_ref()) {
        debug_assert_eq!(image.key, key, "a lifted proof must retain its request key");
    }
    let Some(source) = source else {
        // A failed source barrier permits this snapshot only in the interpreter.
        // It owns no published proof and cannot request or take a shared unit.
        #[cfg(feature = "test-hooks")]
        crate::churn::diagnostic("image/request", "no-record");
        slot.hot = 0;
        slot.request = Request::Waiting(seen);
        slot.busy = false;
        slot.held = NO_UNIT_RACED as u8;
        return None;
    };
    let image = source.image.as_ref();
    if let Some(entry) = vm
        .cache
        .machine_unit_from_proof(&key, generation, image.map(Arc::as_ref))
    {
        return Some((entry, false));
    }
    let mark = |sp: &[(u64, u32)]| {
        for &(start, len) in sp {
            vm.mem.mark_code_sources(start, len);
        }
    };
    let sources = unit_sources(ir, physical);
    // A unit whose sources leave out a byte reads that field live.
    let live_ir = (sources != [(physical, ir.guest_len)]).then_some(ir);
    let claimed =
        vm.cache
            .begin_machine_tier_up(key, generation, sources.clone(), image, live_ir, mark);
    let id = match claimed {
        Ok(id) => id,
        Err(why) => {
            #[cfg(feature = "test-hooks")]
            if crate::churn::on() {
                crate::churn::note(crate::churn::Event::NotRequested);
            }
            // In flight elsewhere, suppressed, or a code write moved the
            // generation: look again after the next publication.
            slot.hot = 0;
            slot.request = Request::Waiting(seen);
            // Whatever refused an earlier request, this claim names why.
            slot.busy = false;
            slot.held = match why {
                crate::cache::Unclaimed::InFlight => NO_UNIT_AWAITING,
                crate::cache::Unclaimed::Suppressed => NO_UNIT_SUPPRESSED,
                crate::cache::Unclaimed::Generation => NO_UNIT_RACED,
            } as u8;
            return None;
        }
    };
    let guest = crate::GuestUnit::machine(ir, key.code_segment.0, physical);
    if vm.machine_jit == MachineJitMode::Off {
        let request = crate::TierUpRequest {
            machine_config: Some(config),
            precise_split_stores: vm.precise_split_stores,
            mxcsr_mode: key.mxcsr_mode,
            pc: physical,
            unit: crate::TierUpUnit::Block(ir.clone()),
            consistency: vm.consistency,
            mmio: None,
            guest_base: vm.mem.guest_base(),
            spans: sources.clone(),
            epoch: id,
            guest,
        };
        match vm.backend.tier_up_async(request) {
            crate::TierUpSubmit::Queued => {
                #[cfg(feature = "test-hooks")]
                if crate::churn::on() {
                    crate::churn::note(crate::churn::Event::Requested);
                }
                vm.cache.record_tier_bg_submitted();
                slot.busy = false;
                slot.hot = 0;
                slot.request = Request::Waiting(seen);
                slot.held = NO_UNIT_AWAITING as u8;
            }
            crate::TierUpSubmit::Busy => {
                #[cfg(feature = "test-hooks")]
                if crate::churn::on() {
                    crate::churn::note(crate::churn::Event::Busy);
                }
                vm.cache.machine_request(id);
                vm.cache.abandon_machine_tier_up(key, &vm.mem);
                slot.busy = true;
                slot.hot = 0;
            }
            crate::TierUpSubmit::Unsupported => {
                vm.cache.machine_request(id);
                vm.cache.abandon_machine_tier_up(key, &vm.mem);
                slot.request = Request::Failed;
            }
        }
        return None;
    }
    #[cfg(feature = "test-hooks")]
    if crate::churn::on() {
        crate::churn::note(crate::churn::Event::Requested);
    }
    let compiled = vm
        .backend
        .materialize_machine(ir, vm.consistency, config, guest);
    vm.cache.machine_request(id);
    vm.handle_smc(exit_word);
    let Some(entry) = compiled else {
        vm.cache.abandon_machine_tier_up(key, &vm.mem);
        slot.request = Request::Failed;
        return None;
    };
    let block = crate::CachedBlock::Compiled { entry };
    #[cfg(feature = "test-hooks")]
    let _scope = crate::churn::Scope::enter("foreground/per-unit");
    if vm.cache.publish_machine(key, block.clone(), None, id, mark) {
        Some((entry, true))
    } else {
        vm.cache.release_source_tags(&vm.mem, &sources);
        super::super::discard_materialized(vm, &block);
        slot.hot = 0;
        slot.request = Request::Waiting(seen);
        slot.held = NO_UNIT_AWAITING as u8;
        None
    }
}

/// The address of instruction `ordinal` of `ir` (its `InsnStart`).
fn instruction_addr(ir: &IrBlock, ordinal: u64) -> u64 {
    match ir.ops[machine_jit::instruction_op(ir, ordinal)] {
        IrOp::InsnStart { guest_addr } => guest_addr,
        _ => unreachable!("an instruction marker"),
    }
}

/// Whether `rip` is where a block that completed may leave it: a static
/// target of its last transfer, its end after a fall-through, or anywhere
/// after an indirect one. A count charged for a block that stopped short
/// would leave RIP inside it (xj-to9.80).
fn static_successor(ir: &IrBlock, rip: u64) -> bool {
    use crate::legacy::LegacyOp;
    let last = ir
        .ops
        .iter()
        .rev()
        .find(|op| !matches!(op, IrOp::Legacy(LegacyOp::SharedWalk)));
    match last {
        Some(IrOp::Branch {
            taken, fallthrough, ..
        })
        | Some(IrOp::LoopCx {
            taken, fallthrough, ..
        }) => rip == *taken || rip == *fallthrough,
        Some(IrOp::Legacy(LegacyOp::Loop { taken, next, .. })) => {
            rip == u64::from(*taken) || rip == u64::from(*next)
        }
        Some(IrOp::Jump {
            target: crate::ir::Val::Imm(target),
        }) => rip == *target,
        Some(IrOp::Jump { .. }) => true,
        Some(op) if machine_jit::far_op(op) => true,
        _ => rip == ir.guest_start + u64::from(ir.guest_len),
    }
}

#[cfg(test)]
mod fill_tests {
    use super::Fill;
    use crate::legacy::SegmentCache;

    /// Decision-34 §7 (J5e): a link is filled only by an entry under the CS
    /// cache it was left under. A big-real handler that an NMI delivered
    /// through the IVT between the leave and the entry, at the same IP, with
    /// the same retired count and key flags (the delivery keeps CS's limit
    /// and attributes), is refused: its unit is not the link's successor.
    #[test]
    fn a_link_is_filled_only_under_the_cs_it_was_left_under() {
        let cs = |base: u32, limit: u32| SegmentCache {
            base,
            limit,
            attributes: 0x9b,
            ..SegmentCache::default()
        };
        let left = cs(0x1_0000, u32::MAX);
        let fill = Fill {
            slot: 0,
            target: 0x40,
            flags: 0x123,
            epoch: 1,
            retired: 7,
            code_segment: left,
        };
        assert!(fill.admits(7, 0x40, 0x123, &left));
        // The NMI handler Y:0040h: another base, the same limit and rights.
        assert!(!fill.admits(7, 0x40, 0x123, &cs(0x2_0000, u32::MAX)));
        // The same base under another retained limit.
        assert!(!fill.admits(7, 0x40, 0x123, &cs(0x1_0000, 0xffff)));
        assert!(!fill.admits(8, 0x40, 0x123, &left));
        assert!(!fill.admits(7, 0x41, 0x123, &left));
        assert!(!fill.admits(7, 0x40, 0x124, &left));
    }
    #[test]
    fn a_missing_source_defers_a_suspect_until_a_fresh_proof() {
        use crate::{
            CachedBlock, CompiledPtr, CpuGeneration, CpuMode, CpuState, IrBlock, LegacyCpuModel,
            Vm, VmConfig,
        };
        use std::sync::Arc;
        let vm = Vm::new(VmConfig::flat(0x4000));
        let cpu = CpuState::legacy_real_entry([0; 6]);
        let model = LegacyCpuModel {
            generation: CpuGeneration::I386,
            model_semantics_id: 0x113,
        };
        let context = crate::derive_legacy_context(model, &cpu).unwrap();
        let ir = Arc::new(IrBlock {
            ops: Vec::new(),
            guest_start: 0x1000,
            guest_len: 3,
            icount: 2,
            temp_count: 0,
            mode: CpuMode::Real16,
            legacy_context: Some(context),
            link_exit: false,
        });
        let token = super::machine_model_id(Some(model), context.generation);
        let key = super::machine_key(&ir, 0x1000, context, &cpu, token);
        let generation = vm.cache.proof_generation();
        let image = vm
            .cache
            .machine_lift_image(key, generation, vec![0x40, 0xeb, 0xfd]);
        let id = vm
            .cache
            .begin_machine_tier_up(
                key,
                generation,
                vec![(0x1000, 3)],
                image.as_ref(),
                None,
                |_| {},
            )
            .unwrap();
        let lifetime = vm.cache.code_lifetime();
        let entry = lifetime
            .register(CompiledPtr::new(0x100000 as *const u8), 64)
            .entry();
        assert!(vm
            .cache
            .publish_machine(key, CachedBlock::Compiled { entry }, None, id, |_| {}));
        vm.cache.machine_request(id);
        vm.cache.invalidate_written_recorded(0x1000, 0x1001, |_| {});
        let generation = vm.cache.proof_generation();
        assert!(super::fresh_lookup(
            &vm,
            &ir,
            Some(0x1000),
            context,
            &cpu,
            token,
            generation,
            None
        )
        .is_none());
        assert_eq!(vm.cache.memory_stats().compiled_entries, 1);
        assert!(lifetime.retired_units().is_empty());
        let image = vm
            .cache
            .machine_lift_image(key, generation, vec![0x40, 0xeb, 0xfd]);
        let source = super::super::MachineSource { image };
        assert_eq!(
            super::fresh_lookup(
                &vm,
                &ir,
                Some(0x1000),
                context,
                &cpu,
                token,
                generation,
                Some(&source)
            )
            .unwrap()
            .generation(),
            entry.generation()
        );
        vm.cache.invalidate_written_recorded(0x1000, 0x1001, |_| {});
        assert!(vm
            .cache
            .revalidate_machine_unit(&key, vm.cache.proof_generation(), &ir, None, |_| {})
            .is_none());
        assert_eq!(vm.cache.memory_stats().compiled_entries, 0);
    }

    #[test]
    fn live_fields_leave_exact_ordered_unit_sources() {
        let mut ir = crate::IrBlock {
            ops: Vec::new(),
            guest_start: 0x1000,
            temp_count: 1,
            guest_len: 16,
            icount: 1,
            mode: crate::CpuMode::Compat32,
            legacy_context: None,
            link_exit: false,
        };
        for fields in [
            vec![(0x1004, 2), (0x100c, 2)],
            vec![(0x1000, 4), (0x100c, 4)],
            vec![(0x0ffe, 4), (0x1008, 8)],
            vec![(0x1004, 8), (0x1006, 2), (0x1002, 4)],
            vec![(0x1000, 16)],
        ] {
            ir.ops = fields
                .iter()
                .map(|&(bus, bytes)| {
                    crate::IrOp::Legacy(crate::legacy::LegacyOp::LiveField {
                        dst: 0,
                        bus,
                        bytes,
                        extend: 0,
                    })
                })
                .collect();
            let spans = super::unit_sources(&ir, 0x1000);
            let found: Vec<_> = spans
                .iter()
                .flat_map(|&(start, len)| start..start + u64::from(len))
                .collect();
            let expected: Vec<_> = (0x1000..0x1010)
                .filter(|byte| {
                    !fields
                        .iter()
                        .any(|&(bus, len)| bus <= *byte && *byte < bus + u64::from(len))
                })
                .collect();
            assert_eq!(found, expected);
        }
    }

    fn key_for_model(
        ir: &crate::IrBlock,
        physical: u64,
        context: crate::MachineContext,
        cpu: &crate::CpuState,
        model: crate::LegacyCpuModel,
    ) -> crate::cache::MachineBlockKey {
        super::machine_key(
            ir,
            physical,
            context,
            cpu,
            super::machine_model_id(Some(model), context.generation),
        )
    }

    #[test]
    fn machine_keys_preserve_selected_identity_and_all_lift_inputs() {
        let model = crate::LegacyCpuModel {
            generation: crate::CpuGeneration::I386,
            model_semantics_id: 0x113,
        };
        let cpu = crate::CpuState::legacy_real_entry([0; 6]);
        let context = crate::derive_legacy_context(model, &cpu).unwrap();
        let ir = crate::IrBlock {
            ops: Vec::new(),
            guest_start: 0x1000,
            guest_len: 3,
            icount: 2,
            temp_count: 0,
            mode: crate::CpuMode::Real16,
            legacy_context: Some(context),
            link_exit: false,
        };
        let key = key_for_model(&ir, 0x1000, context, &cpu, model);
        assert_eq!(key.model_semantics_id, model.model_semantics_id);
        assert_ne!(
            key,
            key_for_model(
                &ir,
                0x1000,
                context,
                &cpu,
                crate::LegacyCpuModel {
                    model_semantics_id: 0x114,
                    ..model
                }
            )
        );
        for change in 0..5 {
            let mut changed = cpu.clone();
            match change {
                0 => changed.legacy.a20_enabled ^= 1,
                1 => changed.legacy.cr0 ^= 1 << 18,
                2 => changed.legacy.segments[0].base ^= 0x1000,
                3 => changed.legacy.segments[0].limit ^= 1,
                _ => changed.legacy.segments[0].attributes ^= 1,
            }
            assert_ne!(key, key_for_model(&ir, 0x1000, context, &changed, model));
        }
        for change in 0..3 {
            let mut changed = ir.clone();
            match change {
                0 => changed.guest_start += 1,
                1 => changed.guest_len += 1,
                _ => changed.icount += 1,
            }
            assert_ne!(key, key_for_model(&changed, 0x1000, context, &cpu, model));
        }
        assert_ne!(key, key_for_model(&ir, 0x2000, context, &cpu, model));
        for change in 0..7 {
            let mut changed = context;
            match change {
                0 => changed.default_operand_bits = 32,
                1 => changed.default_address_bits = 32,
                2 => changed.stack_address_bits = 32,
                3 => changed.cpl = 3,
                4 => changed.paging_enabled = true,
                5 => changed.regime = crate::MachineRegime::Protected,
                _ => changed.segment_class = crate::SegmentClass::Segmented,
            }
            assert_ne!(key, key_for_model(&ir, 0x1000, changed, &cpu, model));
        }
        #[cfg(debug_assertions)]
        assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            key_for_model(
                &ir,
                0x1000,
                crate::MachineContext {
                    generation: crate::CpuGeneration::I286,
                    ..context
                },
                &cpu,
                model,
            )
        }))
        .is_err());
    }
}

#[cfg(test)]
mod operand_view_tests {
    use super::*;

    #[test]
    fn preallocated_compiling_state_shares_the_operand_view() {
        let mut vm = Vm::new(crate::VmConfig::flat(0x10000));
        vm.map(0, 0x10000, crate::Prot::RWX, crate::RegionKind::Ram)
            .unwrap();
        vm.write_bytes(0x5000, &[17]).unwrap();
        let mut state = State {
            compiling: Some(Box::default()),
            ..State::default()
        };
        for _ in 0..2 {
            state.begin_run(vm.cache.code_lifetime(), vm.mem.mapping_identity());
            assert_eq!(state.view.read_bus::<false>(&vm.mem, 0x5000, 1), Some(17));
            let cell = &state.compiling.as_deref().unwrap().tlb;
            // SAFETY: this test is the sole accessor of the retained cell.
            assert_eq!(unsafe { &*cell.get() }.entries[5].bus_read_tag, 6);
        }
    }
}

#[cfg(test)]
mod selection_tests {
    use super::*;

    #[test]
    fn a_completed_paged_load_rederives_class_and_advances_observation_stamps() {
        let mut vm = Vm::new(VmConfig::flat(0x10000));
        vm.set_cpu_model(crate::CpuModel::I80386);
        let mut cpu = vm.new_vcpu();
        cpu.cpu.legacy.cr0 = 0x80000001;
        cpu.cpu.legacy.a20_enabled = 1;
        for (i, cache) in cpu.cpu.legacy.segments.iter_mut().enumerate() {
            cache.limit = u32::MAX;
            cache.attributes = if i == 0 { 0x409b } else { 0x4093 };
        }
        cpu.cpu.legacy.segments[1].limit = 0xffff;
        cpu.legacy_execution = Some(Box::new(Execution::new()));
        let context = cpu.reselect_paged_context().unwrap();
        assert_eq!(context.segment_class, crate::SegmentClass::Segmented);
        let before = cpu.legacy_execution.as_ref().unwrap();
        let (id, epoch, serial, slot) = (
            before.context_id,
            before.context_epoch,
            before.recent.selection,
            before.recent.paged_current,
        );
        cpu.cpu.legacy.segments[1].base = 0x100;
        cpu.legacy_execution
            .as_mut()
            .unwrap()
            .paging
            .as_mut()
            .unwrap()
            .tlb
            .get_mut()
            .segments
            .refresh(&cpu.cpu);
        assert!(cpu.unchanged_paged_load_context(context));
        let after = cpu.legacy_execution.as_ref().unwrap();
        assert_eq!(after.context_id, id);
        assert_eq!(after.context_epoch, epoch + 1);
        assert_ne!(after.recent.selection, serial);
        assert_eq!(after.recent.paged_current, slot);
        // An A20 change is no class input, but the identity names the line.
        cpu.set_a20_enabled(false);
        assert!(!cpu.unchanged_paged_load_context(context));
        cpu.set_a20_enabled(true);
        assert!(!cpu.unchanged_paged_load_context(context));
        assert_eq!(cpu.reselect_paged_context().unwrap(), context);
        assert!(cpu.unchanged_paged_load_context(context));
        cpu.cpu.legacy.segments[1].base = 0;
        cpu.cpu.legacy.segments[1].limit = u32::MAX;
        cpu.legacy_execution
            .as_mut()
            .unwrap()
            .paging
            .as_mut()
            .unwrap()
            .tlb
            .get_mut()
            .segments
            .refresh(&cpu.cpu);
        assert!(!cpu.unchanged_paged_load_context(context));
        let flat = cpu.reselect_paged_context().unwrap();
        assert_eq!(flat.segment_class, crate::SegmentClass::Flat32);
        cpu.cpu.legacy.segments[1].attributes ^= 0x4000;
        cpu.legacy_execution
            .as_mut()
            .unwrap()
            .paging
            .as_mut()
            .unwrap()
            .tlb
            .get_mut()
            .segments
            .refresh(&cpu.cpu);
        assert!(!cpu.unchanged_paged_load_context(flat));
    }
}

#[cfg(test)]
mod page_chain_tests {
    use super::{edge_key, paged_chain_target, STRING_EDGE};
    use crate::{CpuModel, Prot, RegionKind, Vm, VmConfig};

    #[test]
    fn cross_page_edges_require_a_live_permitted_matching_frame() {
        // SDM Vol 3A §§5.6, 5.10.2: cached page rights and translations;
        // A20 is applied by the existing physical-span boundary.
        let mut vm = Vm::new(VmConfig::flat(0x50000));
        vm.set_cpu_model(CpuModel::I80486Dx);
        vm.map(0, 0x50000, Prot::RWX, RegionKind::Ram).unwrap();
        vm.write_bytes(0x1000, &0x2007u32.to_le_bytes()).unwrap();
        vm.write_bytes(0x2018, &0x47003u32.to_le_bytes()).unwrap();
        let mut cpu = vm.new_vcpu().cpu;
        cpu.legacy.cr0 = 0x80000001;
        cpu.legacy.cr3 = 0x1000;
        let paging = crate::vm::legacy::paging::State::default();
        let flags = (1 << 11) | (1 << 12);
        let first = edge_key(flags, 0x1000, 0x1000);
        let target = edge_key(flags, 0x6000, 0x47000);
        let follows = |cpu: &crate::CpuState, target, first| {
            paged_chain_target(
                cpu,
                Some(&paging),
                target,
                first,
                &vm,
                &mut Default::default(),
                true,
            )
        };
        assert!(!follows(&cpu, target, first), "missing fetch entry");
        let wrote = std::cell::Cell::new(false);
        crate::interp::legacy::paging::translate_fetch(
            &mut cpu,
            &vm.mem,
            0x6000,
            &wrote,
            Some(&paging.tlb),
        )
        .unwrap();
        assert!(follows(&cpu, target, first));
        assert!(
            !follows(&cpu, edge_key(flags, 0x6000, 0x46000), first),
            "stale frame"
        );
        assert!(
            !follows(&cpu, edge_key(flags, 0x104000, 0x47000), first),
            "absent page"
        );
        assert!(!follows(&cpu, STRING_EDGE, first));
        assert!(!follows(&cpu, target, first ^ (1 << 12)), "A20 flags");
        assert!(
            !follows(&cpu, target, edge_key(flags, 0x6000, 0x46000)),
            "same page, another frame"
        );
        cpu.legacy.cpl = 3;
        let user = flags | (3 << 9);
        assert!(
            !follows(
                &cpu,
                edge_key(user, 0x6000, 0x47000),
                edge_key(user, 0x1000, 0x1000)
            ),
            "supervisor-only entry at CPL 3"
        );
        cpu.legacy.cpl = 0;
        // A PTE edit alone leaves the cached frame usable; a CR3 change
        // reconciled before entry empties that translation.
        vm.write_bytes(0x2018, &0x46007u32.to_le_bytes()).unwrap();
        assert!(follows(&cpu, target, first));
        cpu.legacy.cr3 = 0x3000;
        paging.tlb.borrow_mut().reconcile(&cpu);
        assert!(!follows(&cpu, target, first), "CR3 flush");
    }

    #[test]
    fn a_data_only_entry_is_not_marked_fetched_by_a_chain_probe() {
        let mut vm = Vm::new(VmConfig::flat(0x50000));
        vm.set_cpu_model(CpuModel::I80486Dx);
        vm.map(0, 0x50000, Prot::RWX, RegionKind::Ram).unwrap();
        vm.write_bytes(0x1000, &0x2007u32.to_le_bytes()).unwrap();
        vm.write_bytes(0x2014, &0x5007u32.to_le_bytes()).unwrap();
        vm.write_bytes(0x2018, &0x47007u32.to_le_bytes()).unwrap();
        vm.write_bytes(0x5000, &[0xa1, 0x00, 0x60, 0x00, 0x00])
            .unwrap();
        let mut cpu = vm.new_vcpu();
        cpu.cpu.rip = 0x5000;
        cpu.cpu.legacy.cr0 = 0x80000001;
        cpu.cpu.legacy.cr3 = 0x1000;
        for (i, segment) in cpu.cpu.legacy.segments.iter_mut().enumerate() {
            segment.base = 0;
            segment.limit = u32::MAX;
            segment.attributes = if i == 0 { 0x409b } else { 0x4093 };
        }
        cpu.run_steps(&vm, 1, crate::StepOptions::default())
            .unwrap();
        let paging = cpu
            .legacy_execution
            .as_ref()
            .unwrap()
            .paging
            .as_deref()
            .unwrap();
        let flags = (1 << 11) | (1 << 12);
        assert!(!paged_chain_target(
            &cpu.cpu,
            Some(paging),
            edge_key(flags, 0x6000, 0x47000),
            edge_key(flags, 0x5000, 0x5000),
            &vm,
            &mut Default::default(),
            true,
        ));
        assert!(
            crate::interp::legacy::paging::fetched_bus(&cpu.cpu, &paging.tlb.borrow(), 0x6000,)
                .is_none()
        );
    }
}
