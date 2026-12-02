//! Invalidation clocks (xj-zw2.5).
//!
//! Derived state (translations, proofs, views, links, compiled units) is
//! reconciled lazily against a few clocks rather than dropped where an input
//! changes. Two small tables say what must be refused when:
//!
//! - an [`Event`] advances a fixed set of [`Clock`]s, written once, in
//!   [`clocks`];
//! - a dependent declares the clocks it assumes unchanged, `ASSUMES`
//!   ([`Assumes`]), beside its type, and is listed in [`Dependent`].
//!
//! A dependent whose clock set meets an event's must refuse its entries made
//! before that event; every other dependent keeps them. A compile-time
//! assertion below rejects a dependent that assumes a clock no event advances,
//! since nothing would ever refuse its entries.
//!
//! A converted owner (the state an event changes, which advances the clock)
//! takes events through one `#[inline(always)] fn on(&mut self, Event)` whose
//! `match` names every event, with no wildcard arm: a new event does not
//! compile until each owner has decided what it does. Called with a constant
//! event, `on` folds to the direct call it replaces. Use-time checks (a
//! generation or context compare where an entry is read) keep their inlined
//! compares; nothing on a hit path reads these tables.
//!
//! Converted owners: the paging TLB (`interp::legacy::paging::Tlb::on`),
//! whose clock is [`Clock::Tlb`], the code lifetime
//! (`code_lifetime::MachineDropBatch::on`), whose clock is
//! [`Clock::Lifetime`], the translation cache
//! (`cache::TranslationCache::on`), whose clock is [`Clock::Source`], and
//! the per-vCPU execution state: the dispatcher's selection
//! (`vm::legacy::Execution::on`, [`Clock::Selection`]), its successor links
//! (`links::Links::on`, [`Clock::Run`]) and its proof maps
//! (`proof_map::ProofMap::on`, [`Clock::ProofMap`]). The mapping identity
//! is named here so the event table is complete; `Memory` advances it by
//! direct calls.
//!
//! The clock set of an event is the set it *may* advance: a store that
//! retires no unit advances no lifetime epoch, but the store event lists it.

/// One clock that derived state is reconciled against.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Clock {
    /// S: the source generation and its written-range log
    /// (`TranslationCache::proof_generation`).
    Source,
    /// U: the code-lifetime epoch and its slot clearing (`code_lifetime.rs`).
    Lifetime,
    /// T: the paging TLB's generation and its view log
    /// (`interp::legacy::paging::Tlb`).
    Tlb,
    /// X: the dispatcher's selection serial and context epoch, and the
    /// identities they select (`Execution::on`).
    Selection,
    /// V: a proof map's version (`ProofMap::on`).
    ProofMap,
    /// M: the memory mapping identity (`Memory::mapping_identity`).
    Mapping,
    /// R: the run serial of the successor links (`Links::on`).
    Run,
}

impl Clock {
    pub const ALL: [Self; 7] = [
        Self::Source,
        Self::Lifetime,
        Self::Tlb,
        Self::Selection,
        Self::ProofMap,
        Self::Mapping,
        Self::Run,
    ];
}

/// The marker types of [`Stamp`], one per clock the dispatcher compares.
/// Two clocks have none: the mapping identity is an `Arc` compared by
/// address (`Memory::mapping_identity`), a type of its own, and the
/// lifetime epoch is a `u64` of the embedder and backend API
/// (`TranslationCache::epoch`) that generated code compares in the return
/// ring and the participants' announcements (`code_lifetime.rs`).
pub mod clock {
    /// [`super::Clock::Source`]: the proof generation
    /// (`TranslationCache::proof_generation`).
    pub enum Source {}
    /// [`super::Clock::Tlb`].
    pub enum Tlb {}
    /// [`super::Clock::Selection`]: the selection serial.
    pub enum Selection {}
    /// [`super::Clock::ProofMap`].
    pub enum ProofMap {}
    /// [`super::Clock::Run`].
    pub enum Run {}
}

/// A value of the clock `C`: the same integer, a type per clock, so a TLB
/// generation compared with a source generation does not compile.
#[repr(transparent)]
pub struct Stamp<C>(u64, std::marker::PhantomData<fn() -> C>);

pub type SourceGeneration = Stamp<clock::Source>;
pub type TlbGeneration = Stamp<clock::Tlb>;
pub type SelectionSerial = Stamp<clock::Selection>;
pub type ProofMapVersion = Stamp<clock::ProofMap>;
pub type RunSerial = Stamp<clock::Run>;

impl<C> Stamp<C> {
    pub const ZERO: Self = Self::new(0);

    #[inline(always)]
    pub const fn new(value: u64) -> Self {
        Self(value, std::marker::PhantomData)
    }

    #[inline(always)]
    pub const fn get(self) -> u64 {
        self.0
    }

    /// The next value, wrapping.
    #[inline(always)]
    #[must_use]
    pub const fn next(self) -> Self {
        Self::new(self.0.wrapping_add(1))
    }
}

impl<C> Clone for Stamp<C> {
    #[inline(always)]
    fn clone(&self) -> Self {
        *self
    }
}
impl<C> Copy for Stamp<C> {}
impl<C> Default for Stamp<C> {
    #[inline(always)]
    fn default() -> Self {
        Self::ZERO
    }
}
impl<C> PartialEq for Stamp<C> {
    #[inline(always)]
    fn eq(&self, other: &Self) -> bool {
        self.0 == other.0
    }
}
impl<C> Eq for Stamp<C> {}
impl<C> PartialOrd for Stamp<C> {
    #[inline(always)]
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl<C> Ord for Stamp<C> {
    #[inline(always)]
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.0.cmp(&other.0)
    }
}
impl<C> std::hash::Hash for Stamp<C> {
    #[inline(always)]
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.0.hash(state);
    }
}
impl<C> std::fmt::Debug for Stamp<C> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.0.fmt(f)
    }
}

// The integer's layout: a stamp stands where the integer stood.
const _: () = assert!(
    std::mem::size_of::<Stamp<clock::Tlb>>() == 8 && std::mem::align_of::<Stamp<clock::Tlb>>() == 8
);

/// A set of [`Clock`]s, one bit each.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ClockSet(u8);

impl ClockSet {
    pub const EMPTY: Self = Self(0);

    pub const fn of(clocks: &[Clock]) -> Self {
        let mut bits = 0;
        let mut i = 0;
        while i < clocks.len() {
            bits |= 1 << clocks[i] as u8;
            i += 1;
        }
        Self(bits)
    }

    pub const fn has(self, clock: Clock) -> bool {
        self.0 & (1 << clock as u8) != 0
    }

    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    pub const fn intersects(self, other: Self) -> bool {
        self.0 & other.0 != 0
    }

    /// Whether every clock of `other` is in this set.
    pub const fn contains(self, other: Self) -> bool {
        other.0 & !self.0 == 0
    }
}

/// Something that changes an input of derived state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Event {
    /// A guest store into a code page (`Memory::note_write` from a store,
    /// drained by `Vm::handle_smc`).
    CodeStore,
    /// An embedder or device write into a code page (`Memory::note_write`).
    HostWrite,
    /// A store absorbed by a live field (`vm/legacy/live.rs`): it advances
    /// no source generation.
    LivePatch,
    /// A field becomes live: a recorded advance over its instruction's bytes.
    Promotion,
    /// A live field returns to normal. It advances no clock: the hole behind
    /// xj-to9.139, where a unit revived over a demoted field's bytes.
    Demotion,
    /// A region is mapped (`Vm::map`).
    Map,
    /// A region is unmapped (`Vm::unmap`).
    Unmap,
    /// A guest CR3 load, equal values included, or a task switch's.
    Cr3Load,
    /// INVLPG of the page of `linear`.
    Invlpg { linear: u32 },
    /// A change of a CR0 walk input: PG, WP, PE, CD or NW
    /// (`interp::legacy::paging::translation_context`).
    PagingControl,
    /// A change of a stamped input that is no walk input: CPL, a segment,
    /// V86, another CR0 bit (`Execution::context_dirty`).
    Selection,
    /// The A20 line changes (`Vcpu::set_a20_enabled`).
    A20,
    /// A compiled unit is published. It advances only the publication count.
    UnitPublish,
    /// A unit's sources were written: it is suspended.
    UnitSuspend,
    /// A suspended unit's sources compare equal again and it runs again.
    UnitRevive,
    /// A unit is released.
    UnitRetire,
    /// A proof map drops a proof to stay within its bound.
    ProofEviction,
    /// A run of the dispatcher starts.
    RunBoundary,
    /// The embedder resets the vCPU, restores it, or discards its paging
    /// state (`Vcpu::reset_execution_state`, `Vcpu::invalidate_paging`).
    /// Written bytes reach the source clock separately (`note_write`).
    Restore,
}

/// The clocks `event` may advance: the one place this table is written.
pub const fn clocks(event: Event) -> ClockSet {
    use Clock::{Lifetime as U, Mapping as M, ProofMap as V, Run as R, Selection as X};
    use Clock::{Source as S, Tlb as T};
    match event {
        // A proof the written bytes overlap leaves its map at the map's
        // next reconcile (`ProofMap::reconcile`), which advances V.
        Event::CodeStore | Event::HostWrite => ClockSet::of(&[S, U, V]),
        Event::LivePatch => ClockSet::of(&[U]),
        Event::Promotion => ClockSet::of(&[S, V]),
        Event::Demotion => ClockSet::EMPTY,
        // A mapping change also drops the paging state, TLB, proofs and
        // identities included (`vm/legacy/paging.rs`, `State::reconcile`);
        // a Trap map drops every unit (`Vm::map`).
        Event::Map => ClockSet::of(&[M, S, U, T, V, X]),
        Event::Unmap => ClockSet::of(&[M, S, U, T, V, X]),
        Event::Cr3Load => ClockSet::of(&[T, X]),
        Event::Invlpg { .. } => ClockSet::of(&[T]),
        Event::PagingControl | Event::A20 => ClockSet::of(&[T, X]),
        Event::Selection => ClockSet::of(&[X]),
        Event::UnitPublish | Event::UnitRevive => ClockSet::EMPTY,
        Event::UnitSuspend | Event::UnitRetire => ClockSet::of(&[U]),
        Event::ProofEviction => ClockSet::of(&[V]),
        Event::RunBoundary => ClockSet::of(&[R]),
        // The paging state's proofs and the links go with the selection.
        Event::Restore => ClockSet::of(&[T, X, V, R]),
    }
}

/// Every event, one of each kind (payloads zero), for the witnesses.
pub const EVENTS: [Event; 19] = [
    Event::CodeStore,
    Event::HostWrite,
    Event::LivePatch,
    Event::Promotion,
    Event::Demotion,
    Event::Map,
    Event::Unmap,
    Event::Cr3Load,
    Event::Invlpg { linear: 0 },
    Event::PagingControl,
    Event::Selection,
    Event::A20,
    Event::UnitPublish,
    Event::UnitSuspend,
    Event::UnitRevive,
    Event::UnitRetire,
    Event::ProofEviction,
    Event::RunBoundary,
    Event::Restore,
];

/// The position of `event` in [`EVENTS`]. Exhaustive, so a new event needs
/// a position; the assertion below then needs it listed.
const fn position(event: Event) -> usize {
    match event {
        Event::CodeStore => 0,
        Event::HostWrite => 1,
        Event::LivePatch => 2,
        Event::Promotion => 3,
        Event::Demotion => 4,
        Event::Map => 5,
        Event::Unmap => 6,
        Event::Cr3Load => 7,
        Event::Invlpg { .. } => 8,
        Event::PagingControl => 9,
        Event::Selection => 10,
        Event::A20 => 11,
        Event::UnitPublish => 12,
        Event::UnitSuspend => 13,
        Event::UnitRevive => 14,
        Event::UnitRetire => 15,
        Event::ProofEviction => 16,
        Event::RunBoundary => 17,
        Event::Restore => 18,
    }
}

/// The clocks some event advances.
const ADVANCED: ClockSet = {
    let mut set = ClockSet::EMPTY;
    let mut i = 0;
    while i < EVENTS.len() {
        assert!(
            position(EVENTS[i]) == i,
            "EVENTS lists each event once, in order"
        );
        set = set.union(clocks(EVENTS[i]));
        i += 1;
    }
    set
};

/// A dependent's clocks: the derived state it holds stays valid while none
/// of them advances.
pub trait Assumes {
    const ASSUMES: ClockSet;
}

/// The dependents declared so far: those of the converted owners.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dependent {
    /// A paged proof's code pages, translated at a TLB generation
    /// (`vm/legacy/paging.rs`, `Proof::validated`).
    ProofPages,
    /// The compiled TLB view (`jit_abi::machine::MachineTlb`) a compiled
    /// paged entry reads.
    CompiledView,
    /// The interpreter's operand view (`jit_abi::machine::OperandView`). It
    /// shares the compiled view's storage once a compiled run attaches it.
    OperandView,
    /// A filled link slot and the chain descriptor it holds
    /// (`code_lifetime::MachineTarget`), cleared by the lifetime's owner.
    ChainSlots,
    /// The shadow return ring's frames (`jit_abi::RetStack`), stamped with
    /// the epoch they were pushed in (`Compiling::ring_epoch`).
    Ring,
    /// A memo slot's compiled entry, stamped with the epoch it was admitted
    /// in (`vm/legacy/compiled.rs`, `Slot::entry`).
    MemoEntry,
    /// A proof's registered source bytes and the image it owns, paged or
    /// unpaged (`vm/legacy/proof_map.rs`, `ProofMap::reconcile`).
    ProofBytes,
    /// The paging identity as last compared at a selection serial
    /// (`vm/legacy/paging.rs`, `State::reconcile`), and the dispatcher's
    /// recent entries that name it (`Execution::paging_selection`).
    SelectionStamps,
    /// A paged block's instruction table, kept at a proof-map version
    /// (`vm/legacy/paging.rs`, `State::lanes_for`).
    LaneSlots,
    /// A successor link (`vm/legacy/links.rs`): a run, a source generation,
    /// a selection and a proof-map version; a paged link's code pages stand
    /// in for the TLB generation.
    SuccessorLinks,
    /// A memo slot's admission (`vm/legacy/compiled.rs`, `Admission`): a
    /// function of the block's IR alone.
    AdmissionMemo,
}

impl Dependent {
    pub const ALL: [Self; 11] = [
        Self::ProofPages,
        Self::CompiledView,
        Self::OperandView,
        Self::ChainSlots,
        Self::Ring,
        Self::MemoEntry,
        Self::ProofBytes,
        Self::SelectionStamps,
        Self::LaneSlots,
        Self::SuccessorLinks,
        Self::AdmissionMemo,
    ];

    pub const fn assumes(self) -> ClockSet {
        match self {
            Self::ProofPages => super::legacy::PROOF_PAGES_ASSUMES,
            Self::CompiledView => <crate::jit_abi::machine::MachineTlb as Assumes>::ASSUMES,
            Self::OperandView => <crate::jit_abi::machine::OperandView as Assumes>::ASSUMES,
            Self::ChainSlots => <crate::code_lifetime::MachineTarget as Assumes>::ASSUMES,
            Self::Ring => <crate::jit_abi::RetStack as Assumes>::ASSUMES,
            Self::MemoEntry => super::legacy::MEMO_ENTRY_ASSUMES,
            Self::ProofBytes => super::legacy::PROOF_BYTES_ASSUMES,
            Self::SelectionStamps => super::legacy::SELECTION_STAMPS_ASSUMES,
            Self::LaneSlots => super::legacy::LANE_SLOTS_ASSUMES,
            Self::SuccessorLinks => super::legacy::SUCCESSOR_LINKS_ASSUMES,
            Self::AdmissionMemo => super::legacy::ADMISSION_MEMO_ASSUMES,
        }
    }

    /// The row of the test-only counts: the two views share one.
    #[cfg(any(test, feature = "test-hooks"))]
    const fn row(self) -> usize {
        match self {
            Self::ProofPages => 0,
            Self::CompiledView | Self::OperandView => 1,
            Self::ChainSlots => 2,
            Self::Ring => 3,
            Self::MemoEntry => 4,
            Self::ProofBytes => 5,
            Self::SelectionStamps => 6,
            Self::LaneSlots => 7,
            Self::SuccessorLinks => 8,
            Self::AdmissionMemo => 9,
        }
    }
}

const _: () = {
    let mut i = 0;
    while i < Dependent::ALL.len() {
        assert!(
            ADVANCED.contains(Dependent::ALL[i].assumes()),
            "a dependent assumes a clock that no event advances"
        );
        i += 1;
    }
};

// Test-only: per dependent, entries refused (dropped, cleared, or found
// stale and checked again) and entries used as kept. The two views share one
// count: they share their storage (`OperandView::attach`).
#[cfg(any(test, feature = "test-hooks"))]
thread_local! {
    static REACHED: std::cell::Cell<[[u64; 2]; 10]> = const { std::cell::Cell::new([[0; 2]; 10]) };
    static AT_MARK: std::cell::Cell<Option<[[u64; 2]; 10]>> = const { std::cell::Cell::new(None) };
}

#[cfg(any(test, feature = "test-hooks"))]
fn count(dependent: Dependent, kept: bool, n: u64) {
    REACHED.with(|cell| {
        let mut counts = cell.get();
        counts[dependent.row()][usize::from(kept)] += n;
        cell.set(counts);
    });
}

/// Test-only: `n` entries of `dependent` were refused.
#[cfg(any(test, feature = "test-hooks"))]
#[inline(always)]
pub(crate) fn refused(dependent: Dependent, n: u64) {
    count(dependent, false, n);
}

/// Test-only: an entry of `dependent` was used as kept.
#[cfg(any(test, feature = "test-hooks"))]
#[inline(always)]
pub(crate) fn kept(dependent: Dependent) {
    count(dependent, true, 1);
}

/// Entries of `dependent` refused and kept on this thread so far.
#[cfg(any(test, feature = "test-hooks"))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Reached {
    pub refused: u64,
    pub kept: u64,
}

#[cfg(any(test, feature = "test-hooks"))]
pub fn reached_for_test(dependent: Dependent) -> Reached {
    let [refused, kept] = REACHED.with(std::cell::Cell::get)[dependent.row()];
    Reached { refused, kept }
}

/// Test-only: remember the counts now, for [`reached_at_mark_for_test`]
/// (an event fired inside a run, `Vcpu::event_at_for_test`).
#[cfg(any(test, feature = "test-hooks"))]
pub(crate) fn mark(on: bool) {
    let counts = on.then(|| REACHED.with(std::cell::Cell::get));
    AT_MARK.with(|mark| mark.set(counts));
}

/// The counts of `dependent` at the last mark, if one was made since the
/// event was set (`Vcpu::event_at_for_test`).
#[cfg(any(test, feature = "test-hooks"))]
pub fn reached_at_mark_for_test(dependent: Dependent) -> Option<Reached> {
    let [refused, kept] = AT_MARK.with(std::cell::Cell::get)?[dependent.row()];
    Some(Reached { refused, kept })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_clock_has_an_event_and_demotion_advances_none() {
        for clock in Clock::ALL {
            assert!(ADVANCED.has(clock), "{clock:?}");
        }
        assert_eq!(clocks(Event::Demotion), ClockSet::EMPTY);
        for (i, event) in EVENTS.into_iter().enumerate() {
            assert_eq!(position(event), i);
        }
    }
}
