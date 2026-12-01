//! Test-only: the code-churn census (bead xj-to9.112). Where a compiling
//! Machine run's code goes between its stores into code pages and the
//! dispatcher's turns: what each drained code store hit, what happened to
//! each compiled Machine unit (requested, published, rejected, dropped and
//! how soon after publication), why proofs relifted, and why turns on pages
//! that hold compiled units ran the interpreted walk, by page.
//!
//! Recorded only while `Vcpu::enable_churn_census_for_test` is on. The VM's
//! shared side (the translation cache, the drain, the proof maps' lifts)
//! notes events in a buffer of the thread that caused them, gated by one
//! thread-local flag a run sets from its vCPU's census; the vCPU moves them
//! into its census at the points that already run out of line (a turn that
//! drained code stores, a publication, an interpreted turn) and when read.
//! Code stores are noted by recording drains only (`Vm::invalidate_dirty`),
//! which every run that compiles Machine blocks makes once its first private
//! proof exists. Compiled only with test-hooks.
//!
//! Enable with `Vcpu::enable_churn_census_for_test`, read with
//! `Vcpu::churn_census_for_test` and [`ChurnCensus::report`].
use crate::cache::MachineBlockKey;
use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;

/// What a drained code store's bytes hit in the shared cache
/// (`Vm::invalidate_dirty`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SharedHit {
    /// A live instruction field absorbed it (xj-to9.48): nothing dropped.
    Absorbed,
    /// It dropped a shared (Application or real-mode Direct) block.
    Block,
    /// Nothing shared but, possibly, Machine units (`Event::UnitDropped`
    /// just before it).
    None,
}

/// A shared-side event, in the order the thread met them.
pub(crate) enum Event {
    Diagnostic(&'static str, &'static str),
    FirstDifference(u32),
    HintPage(u64),
    /// A drained code store `[lo, hi)`. The `UnitDropped` and
    /// `RequestCancelled` events since the previous store are its own.
    Store {
        lo: u64,
        hi: u64,
        hit: SharedHit,
    },
    /// A store dropped a published Machine unit.
    UnitDropped(MachineBlockKey),
    /// A store revoked entry while retaining the allocation for comparison.
    UnitSuspected(MachineBlockKey),
    SuspectPressure(u32, u32),
    /// A fresh lift matched a suspect unit's compiled source bytes.
    UnitRevalidated(MachineBlockKey),
    /// Comparison, eviction or replacement retired a store-suspect allocation.
    UnitRetired(MachineBlockKey),
    /// A store cancelled an in-flight Machine request.
    RequestCancelled,
    /// A code-lifetime change dropped every Machine unit.
    UnitsCleared(u64),
    /// A Machine request was queued (or, in a synchronous test mode, made).
    Requested,
    /// No request was made: one was in flight, the key was suppressed, or a
    /// code write moved the proof generation since the proof reconciled.
    NotRequested,
    /// The backend refused the request as busy.
    Busy,
    /// A finished compile was published.
    Published(MachineBlockKey),
    /// A finished compile was not published, and why.
    Rejected(&'static str),
    /// A proof lift (`ProofMap::record_lift`): its class, cause and the bus
    /// address of the block's first byte, when the dropped proof named one.
    Relift {
        class: crate::vm::ProofClass,
        cause: crate::vm::ReliftCause,
        bus: Option<u64>,
    },
}

thread_local! {
    static SCOPE: Cell<&'static str> = const { Cell::new("coverage") };
    static ON: Cell<bool> = const { Cell::new(false) };
    static EVENTS: RefCell<Vec<Event>> = const { RefCell::new(Vec::new()) };
}

/// Diagnostic provenance never changes the operation it describes.
pub(crate) struct Scope(Option<&'static str>);
impl Scope {
    pub(crate) fn enter(reason: &'static str) -> Self {
        Self(on().then(|| SCOPE.with(|scope| scope.replace(reason))))
    }
}
impl Drop for Scope {
    fn drop(&mut self) {
        if let Some(previous) = self.0 {
            SCOPE.with(|scope| scope.set(previous));
        }
    }
}
pub(crate) fn scope() -> &'static str {
    SCOPE.with(Cell::get)
}
pub(crate) fn diagnostic(category: &'static str, reason: &'static str) {
    if on() {
        note(Event::Diagnostic(category, reason));
    }
}

/// Stable report rows include zeroes so an absent event is distinguishable
/// from instrumentation missing at the call site. Additional key details are
/// printed after these rows.
const DIAGNOSTICS: &[(&str, &[&str])] = &[
    ("history", &["recorded"]),
    ("suspect-pressure", &["cap-evicted"]),
    (
        "capture",
        &[
            "recorded",
            "no-history",
            "size-rejected",
            "generation-rejected",
            "evicted",
        ],
    ),
    (
        "image/request",
        &[
            "attached",
            "history-skipped",
            "no-record",
            "evicted",
            "generation-rejected",
            "size-rejected",
            "generation-newer",
            "weak-gone",
            "identity-mismatch",
            "extent-key-mismatch",
            "same-key-other-ir",
        ],
    ),
    (
        "image/key",
        &[
            "physical",
            "decode-ip",
            "extent",
            "model",
            "flags",
            "fp-mode",
            "segment",
        ],
    ),
    (
        "publication/no-image",
        &[
            "foreground/per-unit",
            "background/per-unit",
            "background/batch",
            "coverage",
        ],
    ),
    (
        "publication/with-image",
        &[
            "foreground/per-unit",
            "background/per-unit",
            "background/batch",
            "coverage",
        ],
    ),
    (
        "suspect-rejected",
        &[
            "store-flag-unset",
            "cap",
            "no-image",
            "not-compiled",
            "suspend-refused",
        ],
    ),
    (
        "suspect/store-flag",
        &["coverage", "child", "clear", "map", "lifetime"],
    ),
    (
        "suspect/no-image",
        &[
            "no-record",
            "evicted",
            "generation-rejected",
            "size-rejected",
            "generation-newer",
            "weak-gone",
            "identity-mismatch",
            "extent-key-mismatch",
            "publication-unclassified",
            "history-skipped",
        ],
    ),
    (
        "suspend/refused",
        &["unregistered", "allocation-generation"],
    ),
    ("suspend/observed", &["domain-closed"]),
    (
        "retired",
        &[
            "coverage",
            "child",
            "clear",
            "map",
            "lifetime",
            "capacity",
            "revalidation",
            "replacement",
            "absorption",
        ],
    ),
    (
        "reactivate",
        &[
            "no-suspect",
            "lookup-generation",
            "capture-missing",
            "capture-generation",
            "capture-key",
            "weak-gone",
            "capture-identity",
            "unit-image-missing",
            "bytes-differ",
            "lost-race",
            "success",
        ],
    ),
    ("reactivate/observed", &["live-field-set-differs"]),
    (
        "reactivate/already-retired",
        &[
            "coverage",
            "child",
            "clear",
            "map",
            "lifetime",
            "capacity",
            "revalidation",
            "replacement",
            "absorption",
        ],
    ),
    (
        "reactivate/refused",
        &["domain-closed", "unregistered", "allocation-generation"],
    ),
    (
        "demotion",
        &[
            "dispatcher-drop",
            "noticing-called",
            "noticing-no-fetch",
            "noticing-no-compiling-state",
            "noticing-no-drop",
            "class-or-walk-filtered",
            "not-a-compiling-turn",
            "drain-another-path",
            "drop-drained-outside-dispatcher",
            "query-page-not-listed",
            "query-not-demoted",
            "query-demoted",
            "list-new",
            "list-full-evicted",
            "window-reset",
            "became-demoted",
            "expired",
            "request-refused",
        ],
    ),
];

/// Events a thread keeps before it drops new ones (`ChurnCensus::lost`).
const EVENTS_KEPT: usize = 1 << 16;
static LOST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Set once any vCPU of the process enables the census: until then a
/// caller's test is one relaxed load, not a thread-local access (a call on
/// some hosts), on paths such as the code-store drain that a store next
/// to code takes every step.
static EVER: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether this thread's running vCPU records the census.
#[inline(always)]
pub(crate) fn on() -> bool {
    EVER.load(std::sync::atomic::Ordering::Relaxed) && ON.with(Cell::get)
}

/// Set at each compiling run's entry from its vCPU's census.
pub(crate) fn set_on(on: bool) {
    if on {
        EVER.store(true, std::sync::atomic::Ordering::Relaxed);
    }
    if on || EVER.load(std::sync::atomic::Ordering::Relaxed) {
        ON.with(|flag| flag.set(on));
    }
}

/// Note `event`; callers test [`on`] first.
#[cold]
#[inline(never)]
pub(crate) fn note(event: Event) {
    EVENTS.with(|events| {
        let mut events = events.borrow_mut();
        if events.len() < EVENTS_KEPT {
            events.push(event);
        } else {
            LOST.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    });
}

/// Move this thread's events into `into`.
pub(crate) fn take(into: &mut Vec<Event>) {
    EVENTS.with(|events| into.append(&mut events.borrow_mut()));
}

/// Units dropped by age at the drop, in this vCPU's retired instructions
/// since their publication: under 4 Ki, 64 Ki, 1 Mi, and more.
pub const AGE_NAMES: [&str; AGES] = ["< 4 Ki", "< 64 Ki", "< 1 Mi", ">= 1 Mi"];
const AGES: usize = 4;

fn age_bucket(age: u64) -> usize {
    match age {
        0..0x1000 => 0,
        0x1000..0x1_0000 => 1,
        0x1_0000..0x10_0000 => 2,
        _ => 3,
    }
}

/// Drained code stores by what their bytes hit, named by
/// [`ChurnCensus::STORE_NAMES`].
const STORE_ABSORBED: usize = 0;
const STORE_UNIT: usize = 1;
const STORE_BLOCK: usize = 2;
const STORE_PROOF: usize = 3;
const STORE_DATA: usize = 4;
const STORE_SUSPECT: usize = 5;
const STORES: usize = 6;

/// One bus page's churn (4 KiB, `memory::CODE_PAGE_BITS`).
#[doc(hidden)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ChurnPage {
    /// Drained stores that hit live code: a unit, a shared block or a
    /// private proof (absorbed ones are not counted here).
    pub code_stores: u64,
    /// Drained stores that hit no live code on the page: data beside code,
    /// or bytes whose code a store already dropped.
    pub data_stores: u64,
    /// Stores a live field absorbed.
    pub absorbed: u64,
    /// Machine units stores dropped.
    pub unit_drops: u64,
    /// Proof lifts of blocks starting here other than first ones.
    pub relifts: u64,
    /// Units published here (seen by this census), and live now.
    pub published: u64,
    pub live_units: u64,
    /// Interpreted turns of blocks starting here, and their retired
    /// instructions; of those, turns while a unit lived on the page.
    pub interpreted_turns: u64,
    pub interpreted_retired: u64,
    pub unit_page_turns: u64,
    pub unit_page_retired: u64,
}

/// A unit the census saw published or adopted.
#[derive(Clone, Copy, Debug)]
struct Unit {
    /// This vCPU's retired count at its publication; `None` for a unit
    /// first seen when a slot adopted it.
    published: Option<u64>,
    /// A slot of this vCPU took its entry.
    adopted: bool,
}

/// The code-churn census (xj-to9.112).
#[doc(hidden)]
#[derive(Clone, Debug, Default)]
pub struct ChurnCensus {
    /// Test-hooks-only decision counters, named as category/reason.
    pub diagnostics: BTreeMap<String, u64>,
    /// First differing source offset only; guest byte values are never recorded.
    pub first_differing_offsets: BTreeMap<u32, u64>,
    pub demotion_noticed_pages: BTreeMap<u64, u64>,
    pub demoted_pages: Vec<u64>,
    /// Drained code stores by what their bytes hit, named by
    /// [`Self::STORE_NAMES`].
    pub stores: [u64; STORES],
    /// Turns whose dispatcher drained code stores.
    pub drains: u64,
    /// Units made non-enterable by stores, retaining their allocations.
    pub suspected: u64,
    /// Highest occupancy observed on this thread's shared-cache events.
    pub suspects_peak: u32,
    pub suspects_last: u32,
    pub suspects_cap: u32,
    /// Suspect units a fresh lift restored without a request.
    pub revalidated: u64,
    /// Machine unit life, named by [`Self::UNIT_NAMES`].
    pub units: [u64; UNIT_EVENTS],
    /// Rejected publications by reason.
    pub rejected: BTreeMap<&'static str, u64>,
    /// Units stores dropped, by age at the drop ([`AGE_NAMES`]); units
    /// published before the census are not aged.
    pub dropped_ages: [u64; AGES],
    /// Of the aged dropped units: no slot of this vCPU had taken them.
    pub dropped_unadopted: u64,
    /// Proof lifts by class and cause.
    pub relifts: BTreeMap<(String, String), u64>,
    /// Interpreted turns of a compiling run by the reason the turn's block
    /// entered no unit (`MachineJitCounters::REFUSAL_NAMES`, then the
    /// no-unit names prefixed "no unit:"): turns, retired, and of those the
    /// turns and retired on a page holding a live unit.
    pub interpreted: BTreeMap<&'static str, [u64; 4]>,
    /// Per bus page.
    pub pages: HashMap<u64, ChurnPage>,
    /// Events a full thread buffer dropped (all threads).
    pub lost: u64,
    live: HashMap<MachineBlockKey, Unit>,
    suspects: HashMap<MachineBlockKey, Unit>,
    /// The page of this turn's block and whether a unit lived there, for its
    /// walk's retired count (`Vcpu::census_retired`).
    pub(crate) pending: Option<(u64, bool)>,
    /// Units a store dropped since the last store event.
    store_units: u64,
    store_suspects: u64,
}

const UNIT_REQUESTED: usize = 0;
const UNIT_NOT_REQUESTED: usize = 1;
const UNIT_BUSY: usize = 2;
const UNIT_PUBLISHED: usize = 3;
const UNIT_REJECTED: usize = 4;
const UNIT_DROPPED: usize = 5;
const UNIT_CANCELLED: usize = 6;
const UNIT_CLEARED: usize = 7;
const UNIT_ADOPTED: usize = 8;
const UNIT_SLOT_RETIRED: usize = 9;
const UNIT_EVENTS: usize = 10;

impl ChurnCensus {
    pub const STORE_NAMES: [&'static str; STORES] = [
        "absorbed by a live field",
        "dropped a compiled unit",
        "dropped a shared block",
        "dropped a private proof only",
        "hit no live code (data on a code page)",
        "made a compiled unit suspect",
    ];

    pub const UNIT_NAMES: [&'static str; UNIT_EVENTS] = [
        "requested",
        "not requested (in flight, suppressed or generation moved)",
        "refused busy",
        "published",
        "rejected at publication",
        "dropped by a store",
        "requests cancelled by a store",
        "dropped by a code-lifetime change",
        "taken by a slot",
        "slot found its unit retired",
    ];

    fn page(&mut self, page: u64) -> &mut ChurnPage {
        self.pages.entry(page).or_default()
    }

    /// Whether a unit this census knows lives on `page`.
    pub(crate) fn unit_page(&self, page: u64) -> bool {
        self.pages.get(&page).is_some_and(|p| p.live_units != 0)
    }

    fn live(&mut self, key: MachineBlockKey, unit: Unit) {
        if self.live.insert(key, unit).is_none() {
            self.page(key.physical_pc >> crate::memory::CODE_PAGE_BITS)
                .live_units += 1;
        }
    }

    fn gone(&mut self, key: &MachineBlockKey) -> Option<Unit> {
        let unit = self.live.remove(key)?;
        let page = self.page(key.physical_pc >> crate::memory::CODE_PAGE_BITS);
        page.live_units = page.live_units.saturating_sub(1);
        Some(unit)
    }

    fn retired(&mut self, key: MachineBlockKey, retired: u64) {
        self.units[UNIT_DROPPED] += 1;
        self.page(key.physical_pc >> crate::memory::CODE_PAGE_BITS)
            .unit_drops += 1;
        if let Some(unit) = self.gone(&key).or_else(|| self.suspects.remove(&key)) {
            if let Some(at) = unit.published {
                self.dropped_ages[age_bucket(retired.saturating_sub(at))] += 1;
                self.dropped_unadopted += u64::from(!unit.adopted);
            }
        }
    }

    /// Ingest `events` at `retired`; `proof` tells whether a store range
    /// overlaps a private proof of this vCPU.
    pub(crate) fn ingest(
        &mut self,
        events: &mut Vec<Event>,
        retired: u64,
        mut proof: impl FnMut(u64, u64) -> bool,
    ) {
        self.lost = LOST.load(std::sync::atomic::Ordering::Relaxed);
        for event in events.drain(..) {
            match event {
                Event::Diagnostic(category, reason) => {
                    *self
                        .diagnostics
                        .entry(format!("{category}/{reason}"))
                        .or_default() += 1;
                }
                Event::FirstDifference(offset) => {
                    *self.first_differing_offsets.entry(offset).or_default() += 1;
                }
                Event::HintPage(page) => {
                    *self.demotion_noticed_pages.entry(page).or_default() += 1;
                }
                Event::Store { lo, hi, hit } => {
                    let page = lo >> crate::memory::CODE_PAGE_BITS;
                    let kind = match hit {
                        SharedHit::Absorbed => STORE_ABSORBED,
                        _ if self.store_units != 0 => STORE_UNIT,
                        _ if self.store_suspects != 0 => STORE_SUSPECT,
                        SharedHit::Block => STORE_BLOCK,
                        SharedHit::None if proof(lo, hi) => STORE_PROOF,
                        SharedHit::None => STORE_DATA,
                    };
                    self.store_units = 0;
                    self.store_suspects = 0;
                    self.stores[kind] += 1;
                    let p = self.page(page);
                    match kind {
                        STORE_ABSORBED => p.absorbed += 1,
                        STORE_DATA => p.data_stores += 1,
                        _ => p.code_stores += 1,
                    }
                }
                Event::UnitDropped(key) => {
                    self.store_units += 1;
                    self.retired(key, retired);
                }
                Event::UnitRetired(key) => self.retired(key, retired),
                Event::SuspectPressure(count, cap) => {
                    self.suspects_last = count;
                    self.suspects_peak = self.suspects_peak.max(count);
                    self.suspects_cap = cap;
                }
                Event::UnitSuspected(key) => {
                    self.suspected += 1;
                    self.store_suspects += 1;
                    if let Some(unit) = self.gone(&key) {
                        self.suspects.insert(key, unit);
                    }
                }
                Event::UnitRevalidated(key) => {
                    self.revalidated += 1;
                    let unit = self.suspects.remove(&key).unwrap_or(Unit {
                        published: None,
                        adopted: false,
                    });
                    self.live(key, unit);
                }
                Event::RequestCancelled => self.units[UNIT_CANCELLED] += 1,
                Event::UnitsCleared(n) => {
                    self.units[UNIT_CLEARED] += n;
                    self.live.clear();
                    self.suspects.clear();
                    self.suspects_last = 0;
                    for page in self.pages.values_mut() {
                        page.live_units = 0;
                    }
                }
                Event::Requested => self.units[UNIT_REQUESTED] += 1,
                Event::NotRequested => self.units[UNIT_NOT_REQUESTED] += 1,
                Event::Busy => self.units[UNIT_BUSY] += 1,
                Event::Published(key) => {
                    self.units[UNIT_PUBLISHED] += 1;
                    self.page(key.physical_pc >> crate::memory::CODE_PAGE_BITS)
                        .published += 1;
                    // A synchronous compile's slot may have taken it first.
                    match self.live.get_mut(&key) {
                        Some(unit) => unit.published = Some(retired),
                        None => self.live(
                            key,
                            Unit {
                                published: Some(retired),
                                adopted: false,
                            },
                        ),
                    }
                }
                Event::Rejected(why) => {
                    self.units[UNIT_REJECTED] += 1;
                    *self.rejected.entry(why).or_default() += 1;
                }
                Event::Relift { class, cause, bus } => {
                    *self
                        .relifts
                        .entry((format!("{class:?}"), format!("{cause:?}")))
                        .or_default() += 1;
                    if cause != crate::vm::ReliftCause::First {
                        if let Some(bus) = bus {
                            self.page(bus >> crate::memory::CODE_PAGE_BITS).relifts += 1;
                        }
                    }
                }
            }
        }
    }

    /// A slot of this vCPU took the unit of `key`.
    pub(crate) fn adopted(&mut self, key: MachineBlockKey) {
        self.units[UNIT_ADOPTED] += 1;
        match self.live.get_mut(&key) {
            Some(unit) => unit.adopted = true,
            None => self.live(
                key,
                Unit {
                    published: None,
                    adopted: true,
                },
            ),
        }
    }

    /// A slot's unit was retired since it took it.
    pub(crate) fn slot_retired(&mut self) {
        self.units[UNIT_SLOT_RETIRED] += 1;
    }

    /// The pending turn's walk, refused or without a unit for `reason`,
    /// retired `retired`.
    pub(crate) fn interpreted(&mut self, reason: &'static str, retired: u64) {
        let (page, unit_page) = self.pending.take().unwrap_or((u64::MAX, false));
        let row = self.interpreted.entry(reason).or_default();
        row[0] += 1;
        row[1] += retired;
        if unit_page {
            row[2] += 1;
            row[3] += retired;
        }
        if page != u64::MAX {
            let p = self.page(page);
            p.interpreted_turns += 1;
            p.interpreted_retired += retired;
            if unit_page {
                p.unit_page_turns += 1;
                p.unit_page_retired += retired;
            }
        }
    }

    /// Pages with both stores that hit live code and stores that hit none.
    pub fn interleaved_pages(&self) -> usize {
        self.pages
            .values()
            .filter(|p| p.code_stores != 0 && p.data_stores != 0)
            .count()
    }

    /// The census as text. `retired` and `compiled_retired` are the vCPU's
    /// retired instructions and those compiled code completed over the same
    /// span (`Vcpu::retired_instructions`,
    /// `MachineJitCounters::compiled_retired`).
    pub fn report(&self, retired: u64, compiled_retired: u64) -> String {
        let mut out = String::new();
        let pct = |n: u64, of: u64| 100.0 * n as f64 / of.max(1) as f64;
        let interpreted: u64 = self.interpreted.values().map(|r| r[1]).sum();
        let on_units: u64 = self.interpreted.values().map(|r| r[3]).sum();
        let _ = writeln!(
            out,
            "churn census: {retired} retired, compiled {compiled_retired} ({:.1} %), \
             interpreted turns of a compiling run retired {interpreted} ({:.1} %), \
             {on_units} on pages holding a unit ({:.1} %)",
            pct(compiled_retired, retired),
            pct(interpreted, retired),
            pct(on_units, retired),
        );
        let stores: u64 = self.stores.iter().sum();
        let cells: Vec<String> = Self::STORE_NAMES
            .iter()
            .zip(self.stores)
            .map(|(name, n)| format!("{name} {n}"))
            .collect();
        let _ = writeln!(
            out,
            "  code stores drained {stores} in {} turns: {}",
            self.drains,
            cells.join("; ")
        );
        let _ = writeln!(
            out,
            "  pages with live-code and no-code stores both: {}",
            self.interleaved_pages()
        );
        let cells: Vec<String> = Self::UNIT_NAMES
            .iter()
            .zip(self.units)
            .map(|(name, n)| format!("{name} {n}"))
            .collect();
        let _ = writeln!(out, "  units: {}", cells.join("; "));
        let _ = writeln!(
            out,
            "  suspect transitions {}, revalidated {}; occupancy last {} peak {} cap {}",
            self.suspected,
            self.revalidated,
            self.suspects_last,
            self.suspects_peak,
            self.suspects_cap
        );
        for &(category, reasons) in DIAGNOSTICS {
            for reason in reasons {
                let name = format!("{category}/{reason}");
                let _ = writeln!(
                    out,
                    "  diagnostic {name}: {}",
                    self.diagnostics.get(&name).copied().unwrap_or(0)
                );
            }
        }
        for (name, count) in &self.diagnostics {
            if !DIAGNOSTICS.iter().any(|(category, reasons)| {
                reasons
                    .iter()
                    .any(|reason| name == &format!("{category}/{reason}"))
            }) {
                let _ = writeln!(out, "  diagnostic {name}: {count}");
            }
        }
        let _ = writeln!(
            out,
            "  first differing offsets (no bytes): {:?}",
            self.first_differing_offsets
        );
        let _ = writeln!(
            out,
            "  demotion noticed pages: {:?}; currently demoted: {:?}",
            self.demotion_noticed_pages, self.demoted_pages
        );
        if !self.rejected.is_empty() {
            let cells: Vec<String> = self
                .rejected
                .iter()
                .map(|(why, n)| format!("{why} {n}"))
                .collect();
            let _ = writeln!(out, "  rejected: {}", cells.join("; "));
        }
        let cells: Vec<String> = AGE_NAMES
            .iter()
            .zip(self.dropped_ages)
            .map(|(name, n)| format!("{name} {n}"))
            .collect();
        let _ = writeln!(
            out,
            "  dropped units by retired since publication: {}; never taken by a slot {}",
            cells.join("; "),
            self.dropped_unadopted
        );
        let mut relifts: Vec<_> = self.relifts.iter().collect();
        relifts.sort_by_key(|(key, &n)| (std::cmp::Reverse(n), (*key).clone()));
        let cells: Vec<String> = relifts
            .iter()
            .map(|((class, cause), n)| format!("{class} {cause} {n}"))
            .collect();
        let _ = writeln!(
            out,
            "  lifts {}: {}",
            self.relifts.values().sum::<u64>(),
            if cells.is_empty() {
                "none".to_owned()
            } else {
                cells.join("; ")
            }
        );
        let mut rows: Vec<_> = self.interpreted.iter().collect();
        rows.sort_by_key(|(name, r)| (std::cmp::Reverse(r[1]), **name));
        let _ = writeln!(
            out,
            "  interpreted turns by reason          |      turns |    retired | % all |  unit-page turns | unit-page retired"
        );
        for (name, r) in rows {
            let _ = writeln!(
                out,
                "    {name:<34} | {:>10} | {:>10} | {:>5.1} | {:>16} | {:>17}",
                r[0],
                r[1],
                pct(r[1], retired),
                r[2],
                r[3]
            );
        }
        let mut top = |title: &str, key: &dyn Fn(&ChurnPage) -> u64| {
            let mut pages: Vec<_> = self.pages.iter().filter(|(_, p)| key(p) != 0).collect();
            pages.sort_by_key(|(page, p)| (std::cmp::Reverse(key(p)), **page));
            let _ = writeln!(
                out,
                "  top pages by {title}: page | code stores | data stores | absorbed | unit drops | \
                 relifts | published | live | interp turns | interp retired | on unit page"
            );
            for (page, p) in pages.into_iter().take(16) {
                let _ = writeln!(
                    out,
                    "    {:#x} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {}",
                    page << crate::memory::CODE_PAGE_BITS,
                    p.code_stores,
                    p.data_stores,
                    p.absorbed,
                    p.unit_drops,
                    p.relifts,
                    p.published,
                    p.live_units,
                    p.interpreted_turns,
                    p.interpreted_retired,
                    p.unit_page_retired
                );
            }
        };
        top("drops", &|p| p.unit_drops + p.relifts);
        top("interpreted retired", &|p| p.interpreted_retired);
        if self.lost != 0 {
            let _ = writeln!(out, "  events lost to a full buffer: {}", self.lost);
        }
        out
    }
}
