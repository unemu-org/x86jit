//! Compiled-unit retirement and execution grace (spec §9.1; decision-17).
//!
//! This is a cold ownership registry, separate from the signal-reader protocol.
//! Retirement does not remove code-map ranges or authorize storage reuse.

use crate::cache::{CachedBlock, CompiledPtr};
use crate::vm::invalidation::{Assumes, Clock, ClockSet, Event};
use std::collections::HashMap;
use std::hash::BuildHasherDefault;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, Weak};

static NEXT_GENERATION: AtomicU64 = AtomicU64::new(1);

/// Identity of one allocated unit. Generations never wrap or repeat, even
/// across backends. Addresses alone cannot identify a unit after reuse.
///
/// ```compile_fail,E0451
/// use x86jit_core::code_lifetime::CodeUnit;
/// let _ = CodeUnit { generation: 1, host_start: 1, host_len: 1 };
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CodeUnit {
    generation: u64,
    host_start: usize,
    host_len: u32,
}

impl CodeUnit {
    /// Reserve an identity before an allocation can be published. Failed and
    /// unpublished allocations also consume identities; generations never repeat.
    ///
    /// # Safety
    /// The provider must own the complete, non-wrapping `host_len`-byte extent at
    /// `host_start`, with the alignment its generated code requires. Before
    /// exposing an entry it must finalize executable code there, and retain the extent
    /// through execution and signal-reader grace and removal of compiler references.
    /// Non-executable test extents must never be resolved or entered as code.
    pub unsafe fn new(host_start: usize, host_len: u32) -> Self {
        let generation = NEXT_GENERATION
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |old| {
                old.checked_add(1)
            })
            .expect("code allocation generations exhausted");
        Self {
            generation,
            host_start,
            host_len,
        }
    }

    /// Reconstruct an identity reserved by the same provider before finalization.
    ///
    /// # Safety
    /// In addition to [`Self::new`]'s allocation contract, `generation` must be
    /// the unique identity already reserved for this exact extent. Do not expose
    /// its entry before the executable code has been finalized. Opaque diagnostic
    /// test descriptors may spoof an identity only if never registered or entered.
    pub unsafe fn with_generation(host_start: usize, host_len: u32, generation: u64) -> Self {
        Self {
            host_start,
            host_len,
            generation,
        }
    }

    pub fn generation(self) -> u64 {
        self.generation
    }
    pub fn host_start(self) -> usize {
        self.host_start
    }
    pub fn host_len(self) -> u32 {
        self.host_len
    }

    /// Entry identity; execution still requires the domain's execution guard.
    pub fn entry(self) -> CompiledPtr {
        CompiledPtr::with_generation(self.host_start as *const u8, self.generation)
    }
}

/// An unlinked unit awaiting execution grace, then code-map reader grace.
#[derive(Clone, Copy, Debug)]
pub struct RetiredCodeUnit {
    unit: CodeUnit,
    epoch: u64,
}

impl RetiredCodeUnit {
    pub fn unit(&self) -> CodeUnit {
        self.unit
    }
}

struct PublishedUnit {
    unit: CodeUnit,
    publications: usize,
    suspended: bool,
}

#[derive(Default)]
struct State {
    live: HashMap<usize, PublishedUnit>,
    #[cfg(test)]
    slot_clear_passes: u64,
    /// The epoch current when a revocation last cleared slots.
    #[cfg(test)]
    slots_cleared_at: u64,
    retired: Vec<RetiredCodeUnit>,
    retired_by_generation: HashMap<u64, usize>,
    retirement_cursor: usize,
    /// Units whose publication is being observed ([`CodeLifetime::hold`]).
    held: Vec<u64>,
    slots: SlotIndex,
    participants: Vec<Weak<AtomicU64>>,
    /// Descriptors no slot holds, each with the epoch at which the last slot
    /// that could hold it was cleared or refilled: freed after that grace.
    retired_descriptors: Vec<(u64, Descriptor)>,
    // Live and retired descriptors: IBTC, Machine targets.
    ibtc_descriptors: usize,
    machine_targets: usize,
    // Reused by `MachineDropBatch::revoke_units`.
    revoking: Vec<CompiledPtr>,
}

impl State {
    fn count(&mut self, descriptor: &Descriptor, up: bool) {
        let count = match descriptor {
            Descriptor::Ibtc(_) => &mut self.ibtc_descriptors,
            Descriptor::Machine(_) => &mut self.machine_targets,
        };
        *count = if up { *count + 1 } else { *count - 1 };
    }
}

/// What a filled slot points to, when it does not hold an entry address
/// itself. Boxed: generated code loads the address.
enum Descriptor {
    Ibtc(Box<[u64; 2]>),
    Machine(Box<MachineTarget>),
}

impl Descriptor {
    fn address(&self) -> u64 {
        match self {
            Self::Ibtc(d) => &**d as *const [u64; 2] as u64,
            Self::Machine(d) => &**d as *const MachineTarget as u64,
        }
    }
}

const NO_SLOT: u32 = u32::MAX;

/// Nodes one registration examines for dead slots: a dead one is freed within
/// `nodes / PRUNE_STEP` further registrations, so the index stays proportional
/// to the live slots and no single operation scans it.
const PRUNE_STEP: usize = 2;

/// Dead registrations one descriptor collection looks for.
const COLLECT_PRUNE: usize = 64;

/// Units dropped at once from which, when they are most of the live ones, one
/// pass over every slot serves instead of one list per unit.
const BULK_REVOCATION: usize = 32;

struct SlotNode {
    /// Dangling in a free node.
    slot: Weak<AtomicU64>,
    /// The entry address of the unit the slot was last filled with, whose list
    /// this node is on; 0 while the slot is empty.
    target: usize,
    prev: u32,
    next: u32,
    descriptor: Option<Descriptor>,
}

/// Every registered slot, and for every entry address the slots that were last
/// filled with it. Under the registry lock like the fills and the revocations:
///
/// - **No fill is missed.** Generated code never writes a slot. Every fill
///   (a compile worker's or another vCPU's publication, a `RET_LINK` or IBTC
///   refill) goes through [`CodeLifetime::fill`], which under this lock checks
///   the epoch and that the target is live and not suspended, links the node
///   and stores the slot. A revocation holds the same lock, so a fill either
///   precedes it and is on the target's list, or follows it and finds the
///   advanced epoch and the changed state. A registration alone publishes
///   nothing: the new slot is empty and its unit not yet entered.
/// - **No wrong slot is cleared.** A node is on the list of its `target` only:
///   a refill moves it under the same lock before it stores, so the list of
///   the earlier target no longer names the slot.
/// - **Order.** A revocation clears the unit's slots (SeqCst), then advances
///   the epoch, then changes the unit's state, as a pass over every slot does
///   in the same place: a participant in the new epoch cannot load the entry
///   from a slot, and the ticket's epoch pins one that did earlier.
/// - **Memory.** One node per registered slot plus pruned ones awaiting reuse;
///   a `Weak` keeps a dead slot's address from being registered again before
///   its node is pruned.
#[derive(Default)]
struct SlotIndex {
    nodes: Vec<SlotNode>,
    free: Vec<u32>,
    by_address: HashMap<usize, u32, BuildHasherDefault<crate::cache::cache_hash::BlockHasher>>,
    heads: HashMap<usize, u32, BuildHasherDefault<crate::cache::cache_hash::BlockHasher>>,
    prune_at: usize,
    /// Descriptors a refill or a dead slot left, until the next revocation
    /// stamps them: only an epoch advance orders a slot's store before the
    /// participants that enter after it.
    superseded: Vec<Descriptor>,
    /// Slots the revocations visited.
    #[cfg(test)]
    visits: u64,
}

impl SlotIndex {
    fn register(&mut self, slot: &Arc<AtomicU64>) {
        self.prune(PRUNE_STEP);
        let address = Arc::as_ptr(slot) as usize;
        if self.by_address.contains_key(&address) {
            return;
        }
        let node = SlotNode {
            slot: Arc::downgrade(slot),
            target: 0,
            prev: NO_SLOT,
            next: NO_SLOT,
            descriptor: None,
        };
        let at = match self.free.pop() {
            Some(at) => {
                self.nodes[at as usize] = node;
                at
            }
            None => {
                let at = u32::try_from(self.nodes.len()).expect("link slots exhausted");
                assert_ne!(at, NO_SLOT, "link slots exhausted");
                self.nodes.push(node);
                at
            }
        };
        self.by_address.insert(address, at);
    }

    fn unlink(&mut self, at: u32) {
        let node = &mut self.nodes[at as usize];
        let (target, prev, next) = (node.target, node.prev, node.next);
        if target == 0 {
            return;
        }
        node.target = 0;
        node.prev = NO_SLOT;
        node.next = NO_SLOT;
        if next != NO_SLOT {
            self.nodes[next as usize].prev = prev;
        }
        if prev != NO_SLOT {
            self.nodes[prev as usize].next = next;
        } else if next != NO_SLOT {
            self.heads.insert(target, next);
        } else {
            self.heads.remove(&target);
        }
    }

    fn link(&mut self, at: u32, target: usize) {
        debug_assert_ne!(target, 0);
        let head = self.heads.insert(target, at).unwrap_or(NO_SLOT);
        if head != NO_SLOT {
            self.nodes[head as usize].prev = at;
        }
        let node = &mut self.nodes[at as usize];
        node.target = target;
        node.prev = NO_SLOT;
        node.next = head;
    }

    fn release(&mut self, at: u32) {
        self.unlink(at);
        let node = &mut self.nodes[at as usize];
        let slot = std::mem::take(&mut node.slot);
        self.superseded.extend(node.descriptor.take());
        self.by_address.remove(&(slot.as_ptr() as usize));
        self.free.push(at);
    }

    /// Examine up to `count` nodes, in rotation, and free the dead ones.
    fn prune(&mut self, count: usize) {
        for _ in 0..count.min(self.nodes.len()) {
            if self.prune_at >= self.nodes.len() {
                self.prune_at = 0;
            }
            let at = self.prune_at;
            self.prune_at += 1;
            if self.nodes[at].slot.strong_count() == 0 && !self.is_free(at as u32) {
                self.release(at as u32);
            }
        }
        if self.by_address.is_empty() {
            debug_assert!(self.heads.is_empty());
            self.nodes = Vec::new();
            self.free = Vec::new();
        }
    }

    fn is_free(&self, at: u32) -> bool {
        std::ptr::eq(
            self.nodes[at as usize].slot.as_ptr(),
            Weak::<AtomicU64>::new().as_ptr(),
        )
    }

    /// Empty the slots that hold `target`, taking their descriptors.
    fn clear_target(&mut self, target: usize) -> bool {
        let Some(mut at) = self.heads.remove(&target) else {
            return false;
        };
        while at != NO_SLOT {
            #[cfg(test)]
            {
                self.visits += 1;
            }
            #[cfg(any(test, feature = "test-hooks"))]
            crate::vm::invalidation::refused(crate::vm::invalidation::Dependent::ChainSlots, 1);
            let node = &mut self.nodes[at as usize];
            debug_assert_eq!(node.target, target);
            let next = node.next;
            node.target = 0;
            node.prev = NO_SLOT;
            node.next = NO_SLOT;
            self.superseded.extend(node.descriptor.take());
            if let Some(slot) = node.slot.upgrade() {
                slot.store(0, Ordering::SeqCst);
            }
            at = next;
        }
        true
    }

    /// Empty every slot, and prune the dead ones.
    fn clear_all(&mut self) {
        self.heads.clear();
        for at in 0..self.nodes.len() {
            let node = &mut self.nodes[at];
            #[cfg(any(test, feature = "test-hooks"))]
            if node.target != 0 {
                crate::vm::invalidation::refused(crate::vm::invalidation::Dependent::ChainSlots, 1);
            }
            node.target = 0;
            node.prev = NO_SLOT;
            node.next = NO_SLOT;
            self.superseded.extend(node.descriptor.take());
            if let Some(slot) = node.slot.upgrade() {
                #[cfg(test)]
                {
                    self.visits += 1;
                }
                slot.store(0, Ordering::SeqCst);
            } else if !self.is_free(at as u32) {
                self.release(at as u32);
            }
        }
    }
}

/// What a filled Machine link slot points to (decision-31 §2.2): the
/// successor unit's entry, the block a chained DEFER walks (the one it was
/// entered for, or, when the unit reads a field live, the one it was compiled
/// from: `cache::MachineUnit::target_ir`), its instruction count and its key
/// flags, which a chain edge reads after one dependent load.
/// Made only from the unit's record ([`Self::new`]), immutable once
/// published, and retired with the IBTC descriptors: when slots are cleared,
/// then freed after execution grace.
// Optimization row: chain slots.
pub struct MachineTarget {
    #[cfg(debug_assertions)]
    source_bytes: Vec<(u64, u8)>,
    pub entry: CompiledPtr,
    ir: Arc<crate::ir::IrBlock>,
    pub icount: u32,
    /// The successor's `MachineBlockKey::flags`.
    pub flags: u32,
    /// `flags`, and with paging on also the successor's linear page and bus
    /// frame (decision-32 §4): one compare tests both; an unequal page
    /// requires the proposed amendment's fetch-TLB validation.
    pub edge: u64,
    /// CS cache and FP mode of the complete compiled key.
    pub code_segment: (u32, u32, u16),
    pub mxcsr_mode: u32,
}

// A filled slot and its descriptor name a unit that was live and not
// suspended at the fill: they hold while the lifetime epoch holds, which
// every suspension and retirement advances after clearing the unit's slots
// (xj-zw2.5). The descriptor's IR is the unit's record's.
impl Assumes for MachineTarget {
    const ASSUMES: ClockSet = ClockSet::of(&[Clock::Lifetime]);
}

/// The parts of a [`MachineTarget`] the filling turn gives: its edge's key
/// (`MachineTarget::flags`, `edge`, `code_segment`, `mxcsr_mode`).
pub(crate) struct MachineEdge {
    #[cfg(debug_assertions)]
    pub(crate) source_bytes: Vec<(u64, u8)>,
    pub(crate) flags: u32,
    pub(crate) edge: u64,
    pub(crate) code_segment: (u32, u32, u16),
    pub(crate) mxcsr_mode: u32,
}

impl MachineTarget {
    /// The descriptor of `unit`, entered for `lookup` by the filling turn:
    /// the unit chooses the block (`MachineUnit::target_ir`).
    pub(crate) fn new(
        unit: &crate::cache::MachineUnit,
        lookup: &Arc<crate::ir::IrBlock>,
        edge: MachineEdge,
    ) -> Self {
        let ir = unit.target_ir(lookup).clone();
        // One key, one extent: a lift of it decodes the same instructions.
        debug_assert_eq!(ir.icount, lookup.icount);
        #[cfg(debug_assertions)]
        let source_bytes = {
            let mut source_bytes = edge.source_bytes;
            for op in &ir.ops {
                if let crate::ir::IrOp::Legacy(crate::legacy::LegacyOp::LiveField {
                    bus,
                    bytes,
                    ..
                }) = op
                {
                    let field = *bus..*bus + u64::from(*bytes);
                    source_bytes.retain(|(bus, _)| !field.contains(bus));
                }
            }
            source_bytes
        };
        Self {
            #[cfg(debug_assertions)]
            source_bytes,
            entry: unit.entry(),
            icount: ir.icount,
            ir,
            flags: edge.flags,
            edge: edge.edge,
            code_segment: edge.code_segment,
            mxcsr_mode: edge.mxcsr_mode,
        }
    }

    #[cfg(debug_assertions)]
    pub(crate) fn assert_sources(&self, ctx: &crate::jit_abi::MemCtx) {
        // Sample DEFERs only, so ordinary chain hits cannot consume their checks.
        std::thread_local! {
            static DEFERS: std::cell::Cell<u16> = const { std::cell::Cell::new(0) };
        }
        if !DEFERS.with(|hits| {
            let n = hits.get();
            hits.set(n.wrapping_add(1) & 1023);
            n == 0
        }) {
            return;
        }
        // SAFETY: the dispatcher retains MemCtx's Memory through every compiled call.
        let memory = unsafe { &*(ctx.mem_self as *const crate::Memory) };
        for &(bus, expected) in &self.source_bytes {
            memory.assert_code_covered(bus, bus + 1);
            let mut byte = [0];
            debug_assert!(memory.read_bytes(bus, &mut byte).is_ok());
            debug_assert_eq!(
                byte[0], expected,
                "a chained DEFER's descriptor bytes must equal memory at {bus:#x}"
            );
        }
    }

    /// The block a chained DEFER walks.
    #[inline(always)]
    pub fn ir(&self) -> &Arc<crate::ir::IrBlock> {
        &self.ir
    }
}

/// Shared by a backend and every cache publishing its units. No registry lock is
/// held while executing code, invoking an observer or entering a signal handler.
pub struct CodeLifetime {
    epoch: AtomicU64,
    require_generation: bool,
    closed: AtomicBool,
    maintenance: Condvar,
    reclamation_workers: Mutex<Vec<std::thread::JoinHandle<()>>>,
    state: Mutex<State>,
}

/// A cache mutation holds its publication locks until this batch is dropped.
/// Revoke predictions before the first change, and stamp all retirements with
/// that same epoch; new registry admissions wait for the complete mutation.
pub(crate) struct MachineDropBatch<'a> {
    domain: &'a CodeLifetime,
    state: Option<std::sync::MutexGuard<'a, State>>,
    // Before the last advance of this batch.
    epoch: Option<u64>,
    // Every slot was cleared, and none can be filled while the batch lives.
    all: bool,
    retired: bool,
}

impl<'a> MachineDropBatch<'a> {
    fn state(&mut self) -> &mut State {
        let domain = self.domain;
        self.state
            .get_or_insert_with(|| domain.state.lock().unwrap())
    }

    /// The lifetime's invalidation entry point (xj-zw2.5,
    /// `vm::invalidation`): what `event` does to the whole domain, under this
    /// batch's lock, beyond the units the cache names. Every event has an
    /// arm; only the arms of events whose clocks include `Clock::Lifetime`
    /// clear slots or advance the epoch, which debug builds check. The units
    /// an event names the cache hands over itself, before the event's first
    /// change: [`Self::revoke_units`] and [`Self::suspend`] (a suspension),
    /// [`Self::remove_publications`] (a retirement) and [`Self::advance`]
    /// (blocks without units). With a constant event `on` folds to the one
    /// call of its arm.
    #[inline(always)]
    pub(crate) fn on(&mut self, event: Event) {
        #[cfg(debug_assertions)]
        let before = (self.epoch, self.all);
        match event {
            // A code write, a live field's absorbed store, a mapping change,
            // a suspension or a retirement, where a prediction may name a
            // unit or fetch the event changed that the cache cannot name:
            // every slot is emptied and the epoch advances. That refuses
            // every link and chain descriptor, memo entry, ring frame and
            // pending fill made before it (decision-31 §5).
            Event::CodeStore
            | Event::HostWrite
            | Event::LivePatch
            | Event::Map
            | Event::Unmap
            | Event::UnitSuspend
            | Event::UnitRetire => self.revoke(),
            // A publication and a revival change no unit a slot names: a
            // fill checks the target live and unsuspended under the lock.
            Event::UnitPublish | Event::UnitRevive => {}
            // A promotion advances the source clock alone
            // (`TranslationCache::advance_for_promotion`) and drops no unit;
            // a demotion advances nothing (xj-to9.139); a proof eviction
            // drops a proof, not a unit.
            Event::Promotion | Event::Demotion | Event::ProofEviction => {}
            // Translation and selection inputs: an entry compares its key and
            // a chain edge the successor's flags and page
            // (`MachineTarget::edge`) at use; a run keeps the epoch.
            Event::Cr3Load
            | Event::Invlpg { .. }
            | Event::PagingControl
            | Event::Selection
            | Event::A20
            | Event::RunBoundary => {}
            // A reset's or restore's written bytes arrive as host writes
            // (`Memory::note_write`).
            Event::Restore => {}
        }
        #[cfg(debug_assertions)]
        debug_assert!(
            crate::vm::invalidation::clocks(event).has(Clock::Lifetime)
                || (self.epoch, self.all) == before,
            "{event:?} advanced the lifetime clock its table entry omits"
        );
    }

    /// Clear every slot: what the mutation invalidates is not a set of units.
    fn revoke(&mut self) {
        if !self.all {
            self.all = true;
            let domain = self.domain;
            domain.clear_slots(self.state());
            self.epoch = Some(domain.advance());
        }
    }

    /// Advance the epoch, unless a revocation of this batch did: resolutions
    /// and predictions made before the mutation are refused.
    pub(crate) fn advance(&mut self) {
        if self.epoch.is_none() {
            let domain = self.domain;
            domain.retire_descriptors(self.state());
            self.epoch = Some(domain.advance());
        }
    }

    /// Revoke the units of every compiled block before the first change: one
    /// epoch advance for all of them.
    pub(crate) fn revoke_units<'b>(&mut self, blocks: impl Iterator<Item = &'b CachedBlock>) {
        let mut entries = std::mem::take(&mut self.state().revoking);
        for block in blocks {
            if let CachedBlock::Compiled { entry } = block {
                entries.push(*entry);
            }
        }
        if !entries.is_empty() {
            let domain = self.domain;
            let cleared = domain.clear_targets(self.state(), &entries);
            // Clear precedes advance: a slot emptied after this batch's
            // advance needs another one, so that no participant of the new
            // epoch can have loaded it.
            if cleared || self.epoch.is_none() {
                domain.retire_descriptors(self.state());
                self.epoch = Some(domain.advance());
            }
        }
        entries.clear();
        self.state().revoking = entries;
    }

    fn revoke_unit(&mut self, entry: CompiledPtr) -> u64 {
        self.revoke_units(std::iter::once(&CachedBlock::Compiled { entry }));
        self.epoch.expect("a revocation advanced the epoch")
    }

    pub(crate) fn suspend(&mut self, entry: CompiledPtr) -> bool {
        #[cfg(feature = "test-hooks")]
        if crate::churn::on() {
            use crate::churn::diagnostic;
            if !self.domain.is_open() {
                diagnostic("suspend/observed", "domain-closed");
            }
            match self.state().live.get(&(entry.address() as usize)) {
                None => diagnostic("suspend/refused", "unregistered"),
                Some(unit) if unit.unit.generation != entry.generation() => {
                    diagnostic("suspend/refused", "allocation-generation")
                }
                _ => {}
            }
        }

        let start = entry.address() as usize;
        let Some(unit) = self
            .state()
            .live
            .get(&start)
            .filter(|u| u.unit.generation == entry.generation())
        else {
            return false;
        };
        if !unit.suspended {
            self.revoke_unit(entry);
            self.state().live.get_mut(&start).unwrap().suspended = true;
        }
        true
    }

    pub(crate) fn remove_publications<'b>(
        &mut self,
        blocks: impl Iterator<Item = &'b CachedBlock> + Clone,
    ) {
        // A drop of interpreted blocks only names no unit.
        if !blocks
            .clone()
            .any(|block| matches!(block, CachedBlock::Compiled { .. }))
        {
            return;
        }
        // Also the units that keep another publication, and untracked entries.
        self.revoke_units(blocks.clone());
        for block in blocks {
            let CachedBlock::Compiled { entry } = block else {
                continue;
            };
            let start = entry.address() as usize;
            let Some(unit) = self
                .state()
                .live
                .get_mut(&start)
                .filter(|u| u.unit.generation == entry.generation())
            else {
                continue;
            };
            assert_ne!(unit.publications, 0);
            unit.publications -= 1;
            if unit.publications == 0 {
                let epoch = self.revoke_unit(*entry);
                let unit = self.state().live.remove(&start).unwrap();
                let index = self.state().retired.len();
                self.state()
                    .retired_by_generation
                    .insert(unit.unit.generation, index);
                self.state().retired.push(RetiredCodeUnit {
                    unit: unit.unit,
                    epoch,
                });
                self.retired = true;
            }
        }
    }
}

impl Drop for MachineDropBatch<'_> {
    fn drop(&mut self) {
        if self.retired {
            self.domain.maintenance.notify_all();
        }
    }
}

/// Keeps one unit's retirement pending until dropped ([`CodeLifetime::hold`]).
/// Reclamation and shutdown wait for the unit, so a backend holds it briefly.
#[doc(hidden)]
pub struct UnitHold {
    lifetime: Arc<CodeLifetime>,
    generation: u64,
}

impl Drop for UnitHold {
    fn drop(&mut self) {
        let mut state = self
            .lifetime
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if let Some(index) = state.held.iter().position(|g| *g == self.generation) {
            state.held.swap_remove(index);
        }
        self.lifetime.maintenance.notify_all();
    }
}

impl Default for CodeLifetime {
    fn default() -> Self {
        Self {
            epoch: AtomicU64::new(1),
            require_generation: false,
            closed: AtomicBool::new(false),
            maintenance: Condvar::new(),
            reclamation_workers: Mutex::default(),
            state: Mutex::default(),
        }
    }
}

impl CodeLifetime {
    /// A domain whose cache rejects address-only entries, including entries
    /// returned by a wrapper that drops the underlying backend's generation.
    pub fn managed() -> Self {
        Self {
            require_generation: true,
            ..Self::default()
        }
    }

    pub fn epoch(&self) -> u64 {
        self.epoch.load(Ordering::SeqCst)
    }

    pub(crate) fn advance(&self) -> u64 {
        self.epoch
            .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |old| old.checked_add(1))
            .expect("execution epochs exhausted")
    }

    /// [`MachineDropBatch::on`] in a batch of its own, for an event outside
    /// a cache mutation: it takes the registry lock only for an arm that
    /// clears.
    #[inline(always)]
    pub(crate) fn on(&self, event: Event) {
        self.machine_drop_batch().on(event);
    }

    /// Called after finalization and code-map registration, before exposing the
    /// pointer. Physical extents and compiler records remain provider-owned.
    ///
    /// # Safety
    /// The caller must own the finalized `host_len`-byte executable extent at
    /// `entry.address()`, aligned for its code, and retain it through execution
    /// and signal-reader grace and removal of compiler references. The entry
    /// must satisfy [`CompiledPtr::new`]'s contract and be registered only once.
    /// Non-executable test extents must never be resolved or entered as code.
    pub unsafe fn register(&self, entry: CompiledPtr, host_len: u32) -> CodeUnit {
        assert_eq!(
            entry.generation(),
            0,
            "entry already has an allocation identity"
        );
        // SAFETY: the caller owns and retains this extent through both grace periods.
        let unit = unsafe { CodeUnit::new(entry.address() as usize, host_len) };
        // SAFETY: new reserves a fresh identity; the caller guarantees finalized
        // code, ownership and retention through both grace periods.
        unsafe { self.register_unit(unit) };
        unit
    }

    /// Bind a provider allocation identity after finalization and registration.
    ///
    /// # Safety
    /// The identity must be freshly reserved, never previously registered, and
    /// owned by this backend. Its non-wrapping extent must contain finalized
    /// executable code, aligned for and obeying the compiled-block ABI (§8.2.1).
    /// It must remain allocated and unmodified through execution and signal-reader
    /// grace and removal of compiler references. Opaque test extents must never
    /// be resolved or entered as code.
    pub unsafe fn register_unit(&self, unit: CodeUnit) {
        assert_ne!(unit.generation, 0);
        let previous = self.state.lock().unwrap().live.insert(
            unit.host_start,
            PublishedUnit {
                unit,
                publications: 0,
                suspended: false,
            },
        );
        assert!(
            previous.is_none(),
            "compiled allocation is already registered"
        );
    }

    /// Keep `generation`'s unit off the collector until the hold drops: it can
    /// be retired (unlinked, refused by caches) meanwhile, but it is not a
    /// retirement candidate, so its extent and records stay. Nothing waits for
    /// a hold. Taken before [`Self::register_unit`], it covers the unit from
    /// its first visibility.
    #[doc(hidden)]
    #[must_use = "dropping the hold at once protects nothing; keeping it blocks reclamation"]
    pub fn hold(self: &Arc<Self>, generation: u64) -> UnitHold {
        self.state.lock().unwrap().held.push(generation);
        UnitHold {
            lifetime: self.clone(),
            generation,
        }
    }

    fn matches(&self, state: &State, entry: CompiledPtr) -> bool {
        if !self.is_open() {
            return false;
        }
        match state.live.get(&(entry.address() as usize)) {
            Some(live) => entry.generation() == live.unit.generation && !live.suspended,
            None => !self.require_generation && entry.generation() == 0,
        }
    }

    pub(crate) fn machine_drop_batch(&self) -> MachineDropBatch<'_> {
        MachineDropBatch {
            domain: self,
            state: None,
            epoch: None,
            all: false,
            retired: false,
        }
    }

    #[cfg(test)]
    pub(crate) fn slot_clear_passes_for_test(&self) -> u64 {
        self.state.lock().unwrap().slot_clear_passes
    }

    /// Slots visited by revocations.
    #[cfg(test)]
    pub(crate) fn slot_visits_for_test(&self) -> u64 {
        self.state.lock().unwrap().slots.visits
    }

    /// The whole index against the slots: every nonzero slot is on the list of
    /// the entry it holds, every list names a live, unsuspended unit (or an
    /// untracked entry), and no node is lost.
    #[cfg(test)]
    pub(crate) fn check_slots_for_test(&self) -> usize {
        let state = self.state.lock().unwrap();
        let slots = &state.slots;
        let mut listed = std::collections::HashSet::new();
        for (&target, &head) in &slots.heads {
            assert!(
                state.live.get(&target).is_none_or(|u| !u.suspended),
                "a suspended unit is reachable from a slot"
            );
            assert!(
                state.live.contains_key(&target) || !self.require_generation,
                "a retired unit is reachable from a slot"
            );
            let (mut at, mut prev) = (head, NO_SLOT);
            while at != NO_SLOT {
                let node = &slots.nodes[at as usize];
                assert_eq!((node.target, node.prev), (target, prev));
                assert!(listed.insert(at));
                (prev, at) = (at, node.next);
            }
        }
        let mut free = 0;
        for (at, node) in slots.nodes.iter().enumerate() {
            let at = at as u32;
            assert_eq!(node.target != 0, listed.contains(&at));
            assert!(node.descriptor.is_none() || node.target != 0);
            if slots.is_free(at) {
                free += 1;
                assert_eq!(node.target, 0);
                continue;
            }
            assert_eq!(slots.by_address[&(node.slot.as_ptr() as usize)], at);
            let value = node.slot.upgrade().map_or(0, |s| s.load(Ordering::SeqCst));
            if value != 0 {
                let held = match &node.descriptor {
                    None => value as usize,
                    Some(descriptor) => {
                        assert_eq!(descriptor.address(), value);
                        match descriptor {
                            Descriptor::Ibtc(d) => d[1] as usize,
                            Descriptor::Machine(d) => d.entry.address() as usize,
                        }
                    }
                };
                assert_eq!(held, node.target, "a slot is indexed under its entry");
            }
        }
        assert_eq!(free, slots.free.len());
        assert_eq!(free + slots.by_address.len(), slots.nodes.len());
        slots.nodes.len()
    }

    pub(crate) fn reactivate(&self, entry: CompiledPtr) -> bool {
        let mut state = self.state.lock().unwrap();
        #[cfg(feature = "test-hooks")]
        if crate::churn::on() {
            use crate::churn::diagnostic;
            if !self.is_open() {
                diagnostic("reactivate/refused", "domain-closed");
            }
            match state.live.get(&(entry.address() as usize)) {
                None => diagnostic("reactivate/refused", "unregistered"),
                Some(unit) if unit.unit.generation != entry.generation() => {
                    diagnostic("reactivate/refused", "allocation-generation")
                }
                _ => {}
            }
        }

        if !self.is_open() {
            return false;
        }
        let Some(unit) = state
            .live
            .get_mut(&(entry.address() as usize))
            .filter(|u| u.unit.generation == entry.generation())
        else {
            return false;
        };
        unit.suspended = false;
        true
    }

    /// Register the stable slot before generated code can load its address.
    pub fn register_slot(&self, slot: &Arc<AtomicU64>) {
        self.state.lock().unwrap().slots.register(slot);
    }

    /// Stamp the descriptors no slot holds any more with the epoch that the
    /// caller advances next, under the same lock.
    fn retire_descriptors(&self, state: &mut State) {
        let epoch = self.epoch();
        let State {
            slots,
            retired_descriptors,
            ..
        } = state;
        retired_descriptors.extend(slots.superseded.drain(..).map(|d| (epoch, d)));
        if !retired_descriptors.is_empty() {
            self.maintenance.notify_all();
        }
    }

    fn clear_slots(&self, state: &mut State) {
        #[cfg(test)]
        {
            state.slot_clear_passes += 1;
            state.slots_cleared_at = self.epoch();
        }
        state.slots.clear_all();
        self.retire_descriptors(state);
    }

    /// Empty the slots that hold any of `entries` ([`SlotIndex`]); whether any
    /// did. A bulk drop takes one pass over every slot instead.
    fn clear_targets(&self, state: &mut State, entries: &[CompiledPtr]) -> bool {
        if entries.len() >= BULK_REVOCATION && entries.len() * 2 > state.live.len() {
            self.clear_slots(state);
            return true;
        }
        let mut cleared = false;
        for entry in entries {
            let start = entry.address() as usize;
            // A later unit at the address is not this one's.
            if state
                .live
                .get(&start)
                .is_none_or(|u| u.unit.generation == entry.generation())
            {
                cleared |= state.slots.clear_target(start);
            }
        }
        #[cfg(test)]
        if cleared {
            state.slots_cleared_at = self.epoch();
        }
        cleared
    }

    pub(crate) fn publish_if_current(&self, epoch: u64, publish: impl FnOnce()) -> bool {
        let state = self.state.lock().unwrap();
        if self.epoch() != epoch {
            return false;
        }
        // A caller's publication panic must not poison the lifetime registry:
        // cache/backend destruction still needs it to retire owned entries.
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(publish));
        drop(state);
        match result {
            Ok(()) => true,
            Err(payload) => std::panic::resume_unwind(payload),
        }
    }

    /// Publish a link slot's target: the only writer of nonzero slot values.
    /// Under the registry lock, and only while `epoch` is current and `entry`
    /// live, the slot is indexed under `entry` and stored. No revocation clears
    /// an unregistered slot, so it takes only an entry that is never revoked.
    ///
    /// # Safety
    /// `slot` is the address of an `AtomicU64` that is live whenever `epoch` is
    /// current: it is not read or written otherwise.
    unsafe fn fill(
        &self,
        epoch: u64,
        entry: CompiledPtr,
        slot: u64,
        descriptor: impl FnOnce() -> Option<Descriptor>,
    ) -> bool {
        let mut state = self.state.lock().unwrap();
        if self.epoch() != epoch || !self.matches(&state, entry) {
            return false;
        }
        let start = entry.address() as usize;
        let at = state.slots.by_address.get(&(slot as usize)).copied();
        let descriptor = descriptor();
        if at.is_none() && (descriptor.is_some() || state.live.contains_key(&start)) {
            return false;
        }
        let value = descriptor
            .as_ref()
            .map_or(start as u64, Descriptor::address);
        if let Some(descriptor) = &descriptor {
            state.count(descriptor, true);
        }
        if let Some(at) = at {
            let slots = &mut state.slots;
            slots.unlink(at);
            slots.link(at, start);
            let old = std::mem::replace(&mut slots.nodes[at as usize].descriptor, descriptor);
            slots.superseded.extend(old);
        }
        // SAFETY: the caller's: `epoch` is current, and stays so under the
        // lock. Release: a reader depends on the descriptor
        // behind the pointer (an entry address needs no ordering).
        unsafe { (*(slot as *const AtomicU64)).store(value, Ordering::Release) };
        true
    }

    /// Publish a direct edge's slot with an entry address.
    ///
    /// # Safety
    /// As [`Self::fill`].
    pub(crate) unsafe fn publish_link_if_current(
        &self,
        epoch: u64,
        entry: CompiledPtr,
        slot: u64,
    ) -> bool {
        // SAFETY: the caller's.
        unsafe { self.fill(epoch, entry, slot, || None) }
    }

    /// Publish an indirect site's slot with a new immutable `{target, entry}`
    /// descriptor, owned by the execution domain even when its cache is
    /// destroyed while an older participant is still active.
    ///
    /// # Safety
    /// As [`Self::fill`].
    pub unsafe fn publish_ibtc_if_current(
        &self,
        epoch: u64,
        entry: CompiledPtr,
        target: u64,
        slot: u64,
    ) -> bool {
        // SAFETY: the caller's.
        unsafe {
            self.fill(epoch, entry, slot, || {
                Some(Descriptor::Ibtc(Box::new([target, entry.address() as u64])))
            })
        }
    }

    fn retire(&self, state: &mut State, start: usize) {
        self.retire_many(state, [start]);
    }

    fn retire_many(&self, state: &mut State, starts: impl IntoIterator<Item = usize>) {
        let entries: Vec<_> = starts
            .into_iter()
            .filter_map(|start| state.live.get(&start).map(|u| u.unit.entry()))
            .collect();
        if entries.is_empty() {
            return;
        }
        // Cache publication locks exclude pointer resolution/publication while
        // shared links are cleared. Old execution participants may still follow
        // a previously loaded pointer; their epoch pins this generation.
        self.clear_targets(state, &entries);
        let units: Vec<_> = entries
            .iter()
            .filter_map(|entry| state.live.remove(&(entry.address() as usize)))
            .collect();
        self.retire_descriptors(state);
        let epoch = self.advance();
        self.maintenance.notify_all();
        for unit in units {
            let index = state.retired.len();
            state
                .retired_by_generation
                .insert(unit.unit.generation, index);
            state.retired.push(RetiredCodeUnit {
                unit: unit.unit,
                epoch,
            });
        }
    }

    pub(crate) fn remove_publications<'a>(&self, blocks: impl Iterator<Item = &'a CachedBlock>) {
        let mut state = self.state.lock().unwrap();
        let mut retiring = Vec::new();
        for block in blocks {
            if let CachedBlock::Compiled { entry } = block {
                let start = entry.address() as usize;
                if let Some(unit) = state
                    .live
                    .get_mut(&start)
                    .filter(|u| u.unit.generation == entry.generation())
                {
                    assert_ne!(unit.publications, 0);
                    unit.publications -= 1;
                    if unit.publications == 0 {
                        retiring.push(start);
                    }
                }
            }
        }
        self.retire_many(&mut state, retiring);
    }

    pub(crate) fn replace(&self, old: Option<&CachedBlock>, new: Option<&CachedBlock>) -> bool {
        fn entry(block: Option<&CachedBlock>) -> Option<CompiledPtr> {
            match block {
                Some(CachedBlock::Compiled { entry }) => Some(*entry),
                _ => None,
            }
        }
        let old = entry(old);
        let new = entry(new);
        let mut state = self.state.lock().unwrap();
        if new.is_some_and(|entry| !self.matches(&state, entry)) {
            return false;
        }
        if old.map(|e| (e.address(), e.generation())) == new.map(|e| (e.address(), e.generation()))
        {
            return true;
        }
        if let Some(unit) = new.and_then(|entry| state.live.get_mut(&(entry.address() as usize))) {
            unit.publications += 1;
        }
        if let Some(entry) = old {
            let start = entry.address() as usize;
            if let Some(unit) = state
                .live
                .get_mut(&start)
                .filter(|u| u.unit.generation == entry.generation())
            {
                assert_ne!(unit.publications, 0);
                unit.publications -= 1;
                if unit.publications == 0 {
                    self.retire(&mut state, start);
                }
            }
        }
        true
    }

    /// Discard an unpublished completion. A cloned entry already published under
    /// another cache key retains its publication ownership.
    pub fn discard(&self, block: &CachedBlock) {
        if let CachedBlock::Compiled { entry } = block {
            let mut state = self.state.lock().unwrap();
            let start = entry.address() as usize;
            if state
                .live
                .get(&start)
                .is_some_and(|u| u.unit.generation == entry.generation() && u.publications == 0)
            {
                self.retire(&mut state, start);
            }
        }
    }

    /// Backend teardown, after compilation has stopped and workers have joined.
    ///
    /// # Safety
    /// Direct ABI callers must stop using the backend at teardown. This closes
    /// the domain before retirement: caches reject future compiled resolution
    /// and publication, and the epoch change clears private predictions.
    pub unsafe fn retire_all(&self) {
        let mut state = self.state.lock().unwrap();
        if !self.closed.swap(true, Ordering::SeqCst) {
            self.clear_slots(&mut state);
            self.advance();
        }
        let starts: Vec<_> = state.live.keys().copied().collect();
        self.retire_many(&mut state, starts);
    }

    /// One predictable cache-resolution check after backend teardown.
    pub fn is_open(&self) -> bool {
        !self.closed.load(Ordering::Acquire)
    }

    pub fn has_pending_reclamation(&self) -> bool {
        let state = self.state.lock().unwrap();
        !state.retired.is_empty() || !state.retired_descriptors.is_empty()
    }

    /// Park without polling while idle; pending grace periods are retried at
    /// `interval`. Retirement and shutdown notify under the same state mutex.
    pub fn wait_for_reclamation(&self, stop: &AtomicBool, interval: std::time::Duration) -> bool {
        let mut state = self.state.lock().unwrap();
        while state.retired.is_empty() && state.retired_descriptors.is_empty() {
            if stop.load(Ordering::Acquire) {
                return false;
            }
            state = self.maintenance.wait(state).unwrap();
        }
        if !stop.load(Ordering::Acquire) {
            let _wait = self.maintenance.wait_timeout(state, interval).unwrap();
        }
        !stop.load(Ordering::Acquire)
    }

    /// Wake a parked collector after setting its stop flag.
    pub fn wake_maintenance(&self) {
        let _state = self.state.lock().unwrap();
        self.maintenance.notify_all();
    }

    /// Retain a deferred backend's worker in the cache domain, including after
    /// public backend replacement. VM shutdown must join it before a host fork.
    pub fn retain_reclamation_worker(&self, worker: std::thread::JoinHandle<()>) {
        self.reclamation_workers.lock().unwrap().push(worker);
    }

    /// Join deferred teardown after grace completes. Pending grace is reported
    /// without blocking on execution participants or signal readers.
    pub fn join_reclamation_workers(&self) -> Result<(), crate::ShutdownError> {
        if self.has_pending_reclamation() {
            return Err(crate::ShutdownError::LiveResources {
                resource: "code reclamation",
                report: crate::ShutdownReport {
                    outstanding_handles: 1,
                    ..Default::default()
                },
            });
        }
        let mut workers = self.reclamation_workers.lock().unwrap();
        let mut panicked = false;
        for worker in workers.drain(..) {
            if let Err(payload) = worker.join() {
                panicked = true;
                std::mem::forget(payload);
            }
        }
        if panicked {
            Err(crate::ShutdownError::WorkerPanicked {
                report: crate::ShutdownReport::default(),
            })
        } else {
            Ok(())
        }
    }

    /// Cold diagnostic/maintenance snapshot. A ticket is not permission to reuse
    /// its extent: signal-reader grace and module-record retirement are separate.
    pub fn retired_units(&self) -> Vec<RetiredCodeUnit> {
        self.state.lock().unwrap().retired.clone()
    }

    /// Bounded, rotating maintenance snapshot. Rotation lets a collector revisit
    /// pending grace periods without pinning its scan to the oldest batch.
    pub fn retirement_candidates(&self, limit: usize) -> Vec<RetiredCodeUnit> {
        let mut state = self.state.lock().unwrap();
        let len = state.retired.len();
        if len == 0 {
            return Vec::new();
        }
        let start = state.retirement_cursor % len;
        let count = limit.min(len);
        let tickets = (0..count)
            .map(|i| state.retired[(start + i) % len])
            .filter(|ticket| !state.held.contains(&ticket.unit.generation))
            .collect();
        state.retirement_cursor = (start + count) % len;
        tickets
    }

    pub fn has_retired_units(&self) -> bool {
        !self.state.lock().unwrap().retired.is_empty()
    }

    /// Consume a completed retirement without retaining a per-unit tombstone.
    ///
    /// # Safety
    /// Execution grace, range removal and its signal-reader grace must be
    /// complete. The caller must have disposed of the compiler references and
    /// either retained the extent or returned it to its owning provider.
    pub unsafe fn finish_retirement(&self, ticket: RetiredCodeUnit) {
        let mut state = self.state.lock().unwrap();
        let index = state
            .retired_by_generation
            .remove(&ticket.unit.generation)
            .expect("retirement belongs to this domain and is not already consumed");
        assert_eq!(state.retired[index].epoch, ticket.epoch);
        assert_eq!(state.retired[index].unit, ticket.unit);
        state.retired.swap_remove(index);
        if let Some(moved) = state.retired.get(index) {
            let generation = moved.unit.generation;
            state.retired_by_generation.insert(generation, index);
        }
    }

    pub fn live_units(&self) -> Vec<CodeUnit> {
        self.state
            .lock()
            .unwrap()
            .live
            .values()
            .map(|u| u.unit)
            .collect()
    }

    /// Has this domain passed the ticket's execution grace period? New entrants
    /// announce a later epoch and cannot prolong it. Idle participants announce 0.
    pub fn execution_complete(&self, ticket: RetiredCodeUnit) -> bool {
        let mut state = self.state.lock().unwrap();
        assert!(state
            .retired_by_generation
            .contains_key(&ticket.unit.generation));
        let mut complete = !state.held.contains(&ticket.unit.generation);
        state.participants.retain(|weak| {
            if let Some(participant) = weak.upgrade() {
                let epoch = participant.load(Ordering::SeqCst);
                complete &= epoch == 0 || epoch > ticket.epoch;
                true
            } else {
                false
            }
        });
        complete
    }

    /// Publish a Machine link slot's target descriptor (decision-31 §2.2),
    /// cold, as [`Self::publish_ibtc_if_current`]. A refused publication
    /// registers nothing: the target is dropped here.
    ///
    /// # Safety
    /// As [`Self::fill`].
    pub(crate) unsafe fn publish_machine_target_if_current(
        &self,
        epoch: u64,
        entry: CompiledPtr,
        target: MachineTarget,
        slot: u64,
    ) -> bool {
        // SAFETY: the caller's.
        unsafe {
            self.fill(epoch, entry, slot, || {
                Some(Descriptor::Machine(Box::new(target)))
            })
        }
    }

    /// Machine target descriptors, published and awaiting grace.
    pub fn machine_target_count(&self) -> usize {
        self.state.lock().unwrap().machine_targets
    }

    /// Collect immutable descriptors (IBTC and Machine targets) only after
    /// slots were cleared and every participant which could have loaded their
    /// pointers has left execution.
    pub fn collect_ibtc_descriptors(&self) {
        let mut state = self.state.lock().unwrap();
        if state.retired_descriptors.is_empty() {
            return;
        }
        state.slots.prune(COLLECT_PRUNE);
        let oldest = state
            .participants
            .iter()
            .filter_map(Weak::upgrade)
            .map(|p| p.load(Ordering::SeqCst))
            .filter(|e| *e != 0)
            .min();
        let mut retired = std::mem::take(&mut state.retired_descriptors);
        retired.retain(|(epoch, descriptor)| {
            let keep = oldest.is_some_and(|old| old <= *epoch);
            if !keep {
                state.count(descriptor, false);
            }
            keep
        });
        state.retired_descriptors = retired;
    }

    pub fn ibtc_descriptor_count(&self) -> usize {
        self.state.lock().unwrap().ibtc_descriptors
    }

    pub fn unit_at(&self, address: usize) -> Option<CodeUnit> {
        self.state
            .lock()
            .unwrap()
            .live
            .get(&address)
            .map(|u| u.unit)
    }

    /// Gauges of registered units, excluding cumulative compilation statistics.
    pub fn unit_stats(&self) -> (u64, u64, u64, u64) {
        let state = self.state.lock().unwrap();
        (
            state
                .live
                .values()
                .map(|u| u64::from(u.unit.host_len))
                .sum(),
            state
                .retired
                .iter()
                .map(|u| u64::from(u.unit.host_len))
                .sum(),
            state.live.len() as u64,
            state.retired.len() as u64,
        )
    }

    pub fn participant(self: &Arc<Self>) -> ExecutionParticipant {
        let epoch = Arc::new(AtomicU64::new(0));
        let mut state = self.state.lock().unwrap();
        state.participants.retain(|p| p.strong_count() != 0);
        state.participants.push(Arc::downgrade(&epoch));
        ExecutionParticipant {
            domain: self.clone(),
            epoch,
        }
    }
}

/// A thread's execution announcement. Enter before resolving any pointer and
/// retain the guard through chains, helper calls and cold fault decoding. Drop
/// predictions from earlier epochs before resolving again. Do not use in signals.
pub struct ExecutionParticipant {
    domain: Arc<CodeLifetime>,
    epoch: Arc<AtomicU64>,
}

impl ExecutionParticipant {
    // The dispatcher holds exclusive Vcpu access. The stored participant is
    // never entered while this local copy exists, including during unwinding.
    pub(crate) fn for_dispatch(&mut self) -> Self {
        Self {
            domain: self.domain.clone(),
            epoch: self.epoch.clone(),
        }
    }

    pub fn enter(&mut self) -> ExecutionGuard<'_> {
        self.enter_probed(|| {})
    }

    fn enter_probed(&mut self, mut probe: impl FnMut()) -> ExecutionGuard<'_> {
        loop {
            let epoch = self.domain.epoch();
            probe();
            self.epoch.store(epoch, Ordering::SeqCst);
            probe();
            if self.domain.epoch() == epoch {
                return ExecutionGuard {
                    participant: self,
                    epoch,
                };
            }
            self.epoch.store(0, Ordering::SeqCst);
        }
    }
}

#[must_use = "retain participation through compiled calls and cold fault decoding"]
pub struct ExecutionGuard<'a> {
    participant: &'a mut ExecutionParticipant,
    epoch: u64,
}

impl ExecutionGuard<'_> {
    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    /// Validate a direct ABI entry before calling it. Keep this guard through
    /// execution and cold fault decoding. A stale identity cannot resolve to a
    /// later unit at the same address. Discard predictions on an epoch change.
    pub fn admits(&self, entry: CompiledPtr) -> bool {
        let domain = &self.participant.domain;
        let state = domain.state.lock().unwrap();
        domain.epoch() == self.epoch && domain.matches(&state, entry)
    }
}

impl Drop for ExecutionGuard<'_> {
    fn drop(&mut self) {
        self.participant.epoch.store(0, Ordering::SeqCst);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cache::{BlockKey, TranslationCache};
    use crate::CpuMode;

    fn compiled(domain: &CodeLifetime, start: usize) -> CachedBlock {
        let entry = unsafe {
            // SAFETY: the fixture retains ABI-compatible executable code, or uses this only as an opaque identity that is never entered.
            CompiledPtr::new(start as *const u8)
        };
        let entry = unsafe {
            // SAFETY: the fixture retains these extents as opaque identities, never executed.
            domain.register(entry, 16)
        }
        .entry();
        CachedBlock::Compiled { entry }
    }

    fn at(slot: &Arc<AtomicU64>) -> u64 {
        Arc::as_ptr(slot) as u64
    }

    fn link(
        cache: &TranslationCache,
        epoch: u64,
        entry: CompiledPtr,
        slot: &Arc<AtomicU64>,
    ) -> bool {
        // SAFETY: `slot` is live.
        unsafe { cache.publish_link_if_current(epoch, entry, at(slot)) }
    }

    fn ibtc(domain: &CodeLifetime, entry: CompiledPtr, slot: &Arc<AtomicU64>) -> bool {
        // SAFETY: `slot` is live.
        unsafe { domain.publish_ibtc_if_current(domain.epoch(), entry, 0x2000, at(slot)) }
    }

    fn key(start: u64) -> BlockKey {
        BlockKey::new(start, CpuMode::Long64)
    }

    #[test]
    fn current_epoch_cannot_publish_retired_or_reused_target() {
        let domain = Arc::new(CodeLifetime::managed());
        let cache = TranslationCache::with_code_lifetime(Some(domain.clone()));
        let block = compiled(&domain, 0x1000);
        let CachedBlock::Compiled { entry } = block.clone() else {
            unreachable!()
        };
        cache.insert(key(0x2000), block, vec![(0x2000, 16)], |_| {});
        let mut participant = domain.participant();
        let held = participant.enter();
        cache.invalidate_overlapping(0x2000, 0x2010, || {});
        assert_ne!(held.epoch(), cache.epoch());
        let slot = Arc::new(AtomicU64::new(0));
        domain.register_slot(&slot);
        assert!(!link(&cache, cache.epoch(), entry, &slot));
        let replacement = compiled(&domain, 0x1000);
        assert!(!link(&cache, cache.epoch(), entry, &slot));
        let CachedBlock::Compiled { entry: current } = replacement else {
            unreachable!()
        };
        assert!(link(&cache, cache.epoch(), current, &slot));
        assert_eq!(slot.load(Ordering::Acquire), 0x1000);
    }

    #[test]
    fn completed_retirement_backlog_requires_multiple_candidate_batches() {
        let domain = CodeLifetime::managed();
        for i in 0..129 {
            let block = compiled(&domain, 0x1000 + i * 16);
            domain.discard(&block);
        }
        let mut batches = 0;
        let mut counts = Vec::new();
        while domain.has_retired_units() {
            let tickets = domain.retirement_candidates(64);
            counts.push(tickets.len());
            for ticket in tickets {
                assert!(domain.execution_complete(ticket));
                // SAFETY: this registry-only fixture owns no executable storage,
                // code-map range or compiler records; execution grace is complete.
                unsafe { domain.finish_retirement(ticket) };
            }
            batches += 1;
        }
        assert_eq!(counts, [64, 64, 1]);
        assert_eq!(batches, 3, "a poll interval cannot bound backlog latency");
    }

    #[test]
    fn maintenance_parks_until_retirement_prediction_retirement_or_stop() {
        use std::sync::mpsc;
        use std::time::Duration;
        let domain = Arc::new(CodeLifetime::managed());
        let block = compiled(&domain, 0x1000);
        let stop = Arc::new(AtomicBool::new(false));
        let (tx, rx) = mpsc::channel();
        let worker_domain = domain.clone();
        let worker_stop = stop.clone();
        let worker = std::thread::spawn(move || {
            while worker_domain.wait_for_reclamation(&worker_stop, Duration::from_millis(1)) {
                tx.send(()).unwrap();
                worker_domain.collect_ibtc_descriptors();
            }
        });
        assert!(rx.recv_timeout(Duration::from_millis(40)).is_err());
        let CachedBlock::Compiled { entry } = block.clone() else {
            unreachable!()
        };
        let slot = Arc::new(AtomicU64::new(0));
        domain.register_slot(&slot);
        assert!(ibtc(&domain, entry, &slot));
        domain.on(Event::HostWrite);
        rx.recv_timeout(Duration::from_secs(2)).unwrap();
        // A descriptor-only retirement must wake maintenance as well as a unit.
        domain.discard(&block);
        rx.recv_timeout(Duration::from_secs(2)).unwrap();
        stop.store(true, Ordering::Release);
        domain.wake_maintenance();
        worker.join().unwrap();
        // Stop also wakes a completely idle domain.
        let idle = CodeLifetime::managed();
        assert!(!idle.wait_for_reclamation(&stop, Duration::from_secs(1)));
    }

    #[test]
    fn cache_drop_and_prediction_flush_keep_descriptors_until_execution_grace() {
        let domain = Arc::new(CodeLifetime::managed());
        let cache = TranslationCache::with_code_lifetime(Some(domain.clone()));
        let block = compiled(&domain, 0x1000);
        let CachedBlock::Compiled { entry } = block.clone() else {
            unreachable!()
        };
        cache.insert(key(0x2000), block, vec![(0x2000, 16)], |_| {});
        let slot = Arc::new(AtomicU64::new(0));
        domain.register_slot(&slot);
        let mut participant = domain.participant();
        let held = participant.enter();
        assert!(ibtc(&domain, entry, &slot));
        let address = slot.load(Ordering::Acquire);
        drop(cache);
        assert_eq!(slot.load(Ordering::SeqCst), 0);
        domain.collect_ibtc_descriptors();
        assert_eq!(domain.ibtc_descriptor_count(), 1);
        // SAFETY: the active participant still owns the loaded descriptor.
        assert_eq!(unsafe { *(address as *const [u64; 2]) }, [0x2000, 0x1000]);
        drop(held);
        domain.collect_ibtc_descriptors();
        assert_eq!(domain.ibtc_descriptor_count(), 0);
        let capacity = domain.state.lock().unwrap().retired_descriptors.capacity();
        let block = compiled(&domain, 0x3000);
        let CachedBlock::Compiled { entry } = block else {
            unreachable!()
        };
        for _ in 0..64 {
            assert!(ibtc(&domain, entry, &slot));
            domain.on(Event::HostWrite);
            domain.collect_ibtc_descriptors();
            assert_eq!(domain.ibtc_descriptor_count(), 0);
            assert_eq!(
                domain.state.lock().unwrap().retired_descriptors.capacity(),
                capacity
            );
        }
    }

    #[test]
    fn stale_completion_cannot_publish_or_discard_a_later_address_generation() {
        let domain = Arc::new(CodeLifetime::managed());
        let cache = TranslationCache::with_code_lifetime(Some(domain.clone()));
        let stale = compiled(&domain, 0x1000);
        cache.insert(key(0x2000), stale.clone(), vec![(0x2000, 16)], |_| {});
        cache.invalidate_overlapping(0x2000, 0x2010, || {});
        assert!(domain.execution_complete(domain.retired_units()[0]));
        // Registry-only fixture: model a later provider generation at the same
        // address. No executable storage or code-map range is reused here.
        let current = compiled(&domain, 0x1000);
        let generation = domain.live_units()[0].generation;
        domain.discard(&stale);
        assert_eq!(domain.live_units()[0].generation, generation);
        assert!(!cache.upgrade(
            key(0x2000),
            stale.clone(),
            (0x2000, 16),
            cache.publication_generation()
        ));
        assert!(!cache.upgrade_region(
            key(0x2000),
            stale.clone(),
            vec![(0x2000, 16)],
            cache.publication_generation(),
            |_| {}
        ));
        assert!(!cache.insert_checked(key(0x2000), stale.clone(), vec![(0x2000, 16)], |_| true));
        assert!(cache.get(key(0x2000)).is_none());
        assert_eq!(cache.memory_stats().compiled_entries, 0);

        cache.insert(
            key(0x2000),
            CachedBlock::Interpreted(Arc::new(crate::IrBlock {
                mode: CpuMode::Long64,
                legacy_context: None,
                guest_start: 0x2000,
                guest_len: 16,
                icount: 1,
                temp_count: 0,
                ops: Vec::new(),
                link_exit: false,
            })),
            vec![(0x2000, 16)],
            |_| {},
        );
        assert!(cache.try_begin_tier_up(key(0x2000)));
        let request = cache
            .prepare_tier_up(
                key(0x2000),
                vec![(0x2000, 16)],
                cache.publication_generation(),
                |_| {},
            )
            .unwrap();
        assert!(!cache.publish_tier_up(key(0x2000), stale, None, request, |_| {}));
        assert_eq!(cache.memory_stats().interpreted_entries, 1);
        assert!(cache.upgrade(
            key(0x2000),
            current,
            (0x2000, 16),
            cache.publication_generation()
        ));
        assert_eq!(cache.memory_stats().compiled_entries, 1);
        assert_eq!(domain.retired_units().len(), 1);
    }

    #[test]
    fn managed_admission_rejects_untracked_and_foreign_entries() {
        let domain = Arc::new(CodeLifetime::managed());
        let foreign = CodeLifetime::managed();
        let cache = TranslationCache::with_code_lifetime(Some(domain.clone()));
        let block = compiled(&domain, 0x1000);
        let raw = CachedBlock::Compiled {
            entry: unsafe {
                // SAFETY: the fixture retains ABI-compatible executable code, or uses this only as an opaque identity that is never entered.
                CompiledPtr::new(0x1000 as *const u8)
            },
        };
        assert!(!cache.upgrade(key(0x2000), raw, (0x2000, 16), 0));
        let wrong_domain = compiled(&foreign, 0x1000);
        assert!(!cache.upgrade(key(0x2000), wrong_domain.clone(), (0x2000, 16), 0));
        domain.discard(&wrong_domain);
        assert_eq!(domain.live_units().len(), 1);
        assert!(cache.upgrade(key(0x2000), block, (0x2000, 16), 0));
        assert_eq!(cache.memory_stats().compiled_entries, 1);
    }

    #[test]
    fn direct_admission_requires_current_guard_and_matching_generation() {
        let domain = Arc::new(CodeLifetime::managed());
        let block = compiled(&domain, 0x1000);
        let CachedBlock::Compiled { entry } = block.clone() else {
            unreachable!()
        };
        let mut participant = domain.participant();
        let guard = participant.enter();
        assert!(guard.admits(entry));
        assert!(!guard.admits(unsafe {
            // SAFETY: the fixture retains ABI-compatible executable code, or uses this only as an opaque identity that is never entered.
            CompiledPtr::new(entry.address())
        }));
        domain.discard(&block);
        assert!(!guard.admits(entry));
        assert!(!domain.execution_complete(domain.retired_units()[0]));
        drop(guard);
        let current = compiled(&domain, 0x1000);
        let CachedBlock::Compiled { entry: new_entry } = current else {
            unreachable!()
        };
        let guard = participant.enter();
        assert!(!guard.admits(entry));
        assert!(guard.admits(new_entry));
    }

    #[test]
    fn retirement_during_source_validation_is_checked_before_cache_admission() {
        let domain = Arc::new(CodeLifetime::managed());
        let cache = TranslationCache::with_code_lifetime(Some(domain.clone()));
        let block = compiled(&domain, 0x1000);
        assert!(
            !cache.insert_checked(key(0x2000), block.clone(), vec![(0x2000, 16)], |_| {
                domain.discard(&block);
                true
            })
        );
        assert!(cache.get(key(0x2000)).is_none());
        assert_eq!(domain.retired_units().len(), 1);
    }

    #[test]
    fn retired_generation_waits_for_execution_but_not_idle_or_new_participants() {
        let domain = Arc::new(CodeLifetime::default());
        let block = compiled(&domain, 0x1000);
        let mut old = domain.participant();
        let old_guard = old.enter();
        let _idle = domain.participant();
        domain.discard(&block);
        let ticket = domain.retired_units()[0];
        let mut new = domain.participant();
        let _new_guard = new.enter();
        assert!(!domain.execution_complete(ticket));
        drop(old_guard);
        assert!(domain.execution_complete(ticket));
        assert!(domain.live_units().is_empty());
    }

    #[test]
    fn retirement_at_each_entry_boundary_requires_revalidation_before_resolution() {
        for boundary in 0..2 {
            let domain = Arc::new(CodeLifetime::default());
            let block = compiled(&domain, 0x1000);
            let mut participant = domain.participant();
            let mut calls = 0;
            let guard = participant.enter_probed(|| {
                if calls == boundary {
                    domain.discard(&block);
                    let ticket = domain.retired_units()[0];
                    assert_eq!(domain.execution_complete(ticket), boundary == 0);
                }
                calls += 1;
            });
            assert!(calls >= 4, "entry retried after retirement");
            assert_eq!(guard.epoch(), domain.epoch());
            assert!(domain.execution_complete(domain.retired_units()[0]));
        }
    }

    #[test]
    fn unwinding_and_dropping_participants_release_execution_grace() {
        let domain = Arc::new(CodeLifetime::default());
        let block = compiled(&domain, 0x1000);
        let mut participant = domain.participant();
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guard = participant.enter();
            domain.discard(&block);
            panic!("leave a compiled helper");
        }));
        assert!(result.is_err());
        assert!(domain.execution_complete(domain.retired_units()[0]));
        drop(participant);
        assert!(domain.execution_complete(domain.retired_units()[0]));
    }

    #[test]
    fn last_cache_publication_retires_unit_and_clears_links_before_epoch_change() {
        let domain = Arc::new(CodeLifetime::default());
        let cache = TranslationCache::with_code_lifetime(Some(domain.clone()));
        let block = compiled(&domain, 0x1000);
        let CachedBlock::Compiled { entry } = block.clone() else {
            unreachable!()
        };
        let slot = Arc::new(AtomicU64::new(0));
        domain.register_slot(&slot);
        assert!(link(&cache, domain.epoch(), entry, &slot));
        cache.insert(key(0x2000), block.clone(), vec![(0x2000, 16)], |_| {});
        cache.insert(key(0x3000), block.clone(), vec![(0x3000, 16)], |_| {});
        domain.discard(&block);
        cache.invalidate_overlapping(0x2000, 0x2010, || {});
        assert!(domain.retired_units().is_empty());
        assert_eq!(
            slot.load(Ordering::SeqCst),
            0,
            "a dropped key's unit loses its links, published elsewhere or not"
        );
        let epoch = domain.epoch();
        assert!(link(&cache, epoch, entry, &slot));
        let mut participant = domain.participant();
        let guard = participant.enter();
        cache.invalidate_overlapping(0x3000, 0x3010, || {});
        assert!(domain.epoch() > epoch);
        assert_eq!(slot.load(Ordering::SeqCst), 0);
        let ticket = domain.retired_units()[0];
        assert!(!domain.execution_complete(ticket));
        assert!(!cache.publish_if_current(epoch, || panic!("stale publication")));
        assert!(!link(&cache, epoch, entry, &slot));
        drop(guard);
        assert!(domain.execution_complete(ticket));
    }

    #[test]
    fn replacement_rejected_completions_and_cache_drop_transfer_unit_ownership() {
        let domain = Arc::new(CodeLifetime::default());
        let cache = TranslationCache::with_code_lifetime(Some(domain.clone()));
        let old = compiled(&domain, 0x1000);
        let old_id = domain.live_units()[0].generation;
        cache.insert(key(0x2000), old, vec![(0x2000, 16)], |_| {});
        let new = compiled(&domain, 0x1100);
        assert!(cache.upgrade(key(0x2000), new, (0x2000, 16), 0));
        assert_eq!(domain.retired_units()[0].unit().generation, old_id);
        let rejected = compiled(&domain, 0x1200);
        assert!(!cache.upgrade(key(0x2000), rejected, (0x2000, 16), u64::MAX));
        let rejected = compiled(&domain, 0x1300);
        assert!(!cache.publish_tier_up(key(0x4000), rejected, None, 1, |_| {}));
        assert_eq!(domain.retired_units().len(), 3);
        drop(cache);
        assert_eq!(domain.retired_units().len(), 4);
        assert!(domain.live_units().is_empty());
    }

    #[test]
    fn publication_panic_still_allows_teardown_to_retire_owned_units() {
        let domain = Arc::new(CodeLifetime::default());
        let cache = TranslationCache::with_code_lifetime(Some(domain.clone()));
        cache.insert(
            key(0x2000),
            compiled(&domain, 0x1000),
            vec![(0x2000, 16)],
            |_| {},
        );
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            cache.publish_if_current(cache.epoch(), || panic!("slot fill failed"))
        }));
        assert!(result.is_err());
        drop(cache);
        assert!(domain.live_units().is_empty());
        assert_eq!(domain.retired_units().len(), 1);
    }

    fn entry_of(block: &CachedBlock) -> CompiledPtr {
        let CachedBlock::Compiled { entry } = block else {
            unreachable!()
        };
        *entry
    }

    #[test]
    fn a_refilled_slot_belongs_to_its_last_target_only() {
        let domain = Arc::new(CodeLifetime::managed());
        let [a, b] = [0x1000, 0x2000].map(|start| compiled(&domain, start));
        let (first, second) = (entry_of(&a), entry_of(&b));
        let slots: Vec<_> = (0..3).map(|_| Arc::new(AtomicU64::new(0))).collect();
        for slot in &slots {
            domain.register_slot(slot);
            assert!(ibtc(&domain, first, slot));
        }
        // The middle of the list moves to the other unit.
        assert!(ibtc(&domain, second, &slots[1]));
        let kept = slots[1].load(Ordering::SeqCst);
        domain.check_slots_for_test();
        domain.discard(&a);
        assert_eq!(slots[0].load(Ordering::SeqCst), 0);
        assert_eq!(slots[1].load(Ordering::SeqCst), kept);
        assert_eq!(slots[2].load(Ordering::SeqCst), 0);
        domain.check_slots_for_test();
        // The other unit's descriptor outlives the collection that frees the
        // cleared and the superseded ones.
        assert_eq!(domain.ibtc_descriptor_count(), 4);
        domain.collect_ibtc_descriptors();
        assert_eq!(domain.ibtc_descriptor_count(), 1);
        // SAFETY: the slot still publishes the descriptor.
        assert_eq!(unsafe { *(kept as *const [u64; 2]) }, [0x2000, 0x2000]);
        domain.discard(&b);
        assert_eq!(slots[1].load(Ordering::SeqCst), 0);
        domain.collect_ibtc_descriptors();
        assert_eq!(domain.ibtc_descriptor_count(), 0);
    }

    #[test]
    fn a_superseded_descriptor_waits_for_the_next_revocation_and_grace() {
        let domain = Arc::new(CodeLifetime::managed());
        let [a, b] = [0x1000, 0x2000].map(|start| compiled(&domain, start));
        let slot = Arc::new(AtomicU64::new(0));
        domain.register_slot(&slot);
        let mut participant = domain.participant();
        let guard = participant.enter();
        assert!(ibtc(&domain, entry_of(&a), &slot));
        assert!(ibtc(&domain, entry_of(&b), &slot));
        domain.collect_ibtc_descriptors();
        assert_eq!(domain.ibtc_descriptor_count(), 2);
        domain.discard(&a);
        domain.collect_ibtc_descriptors();
        assert_eq!(domain.ibtc_descriptor_count(), 2, "the participant pins it");
        drop(guard);
        domain.collect_ibtc_descriptors();
        assert_eq!(domain.ibtc_descriptor_count(), 1);
    }

    #[test]
    fn a_fill_resolved_before_a_suspension_is_refused_after_the_revival() {
        let domain = Arc::new(CodeLifetime::managed());
        let entry = entry_of(&compiled(&domain, 0x1000));
        let slot = Arc::new(AtomicU64::new(0));
        domain.register_slot(&slot);
        let resolved = domain.epoch();
        assert!(domain.machine_drop_batch().suspend(entry));
        assert!(domain.reactivate(entry));
        // SAFETY: `slot` is live.
        unsafe {
            assert!(!domain.publish_link_if_current(resolved, entry, at(&slot)));
            assert_eq!(slot.load(Ordering::SeqCst), 0);
            assert!(domain.publish_link_if_current(domain.epoch(), entry, at(&slot)));
        }
    }

    #[test]
    fn a_batch_advances_again_after_clearing_slots_past_its_first_advance() {
        let domain = Arc::new(CodeLifetime::managed());
        let entries = [0x1000, 0x2000, 0x3000].map(|s| entry_of(&compiled(&domain, s)));
        let slots = [0; 2].map(|_| Arc::new(AtomicU64::new(0)));
        for (slot, entry) in slots.iter().zip(entries) {
            domain.register_slot(slot);
            assert!(ibtc(&domain, entry, slot));
        }
        let epoch = domain.epoch();
        let mut batch = domain.machine_drop_batch();
        for (entry, advances) in entries.into_iter().zip([1, 2, 2]) {
            assert!(batch.suspend(entry));
            // The third unit is in no slot: nothing to order.
            assert_eq!(domain.epoch(), epoch + advances);
        }
        drop(batch);
        domain.check_slots_for_test();
    }

    /// Every revocation clears before it advances: a participant of the new
    /// epoch loads no cleared entry, which the ticket would not pin for it.
    #[test]
    fn slots_are_cleared_in_the_epoch_the_revocation_ends() {
        type Revoke = fn(&Arc<CodeLifetime>, &CachedBlock);
        let revocations: [(&str, Revoke); 5] = [
            ("suspend", |d, b| {
                assert!(d.machine_drop_batch().suspend(entry_of(b)))
            }),
            ("batch", |d, b| {
                d.machine_drop_batch().revoke_units(std::iter::once(b))
            }),
            ("retire", |d, b| d.discard(b)),
            ("flush", |d, _| d.on(Event::UnitRetire)),
            ("all", |d, _| {
                d.machine_drop_batch().on(Event::CodeStore);
            }),
        ];
        for (name, revoke) in revocations {
            let domain = Arc::new(CodeLifetime::managed());
            let block = compiled(&domain, 0x1000);
            let slot = Arc::new(AtomicU64::new(0));
            domain.register_slot(&slot);
            assert!(ibtc(&domain, entry_of(&block), &slot));
            let epoch = domain.epoch();
            revoke(&domain, &block);
            assert_eq!(slot.load(Ordering::SeqCst), 0, "{name}");
            assert_eq!(domain.epoch(), epoch + 1, "{name}");
            let state = domain.state.lock().unwrap();
            assert_eq!(state.slots_cleared_at, epoch, "{name}");
            // The descriptor's and the unit's grace cover that epoch, not more.
            assert_eq!(state.retired_descriptors[0].0, epoch, "{name}");
            if name == "retire" {
                assert_eq!(state.retired[0].epoch, epoch);
            }
        }
    }

    #[test]
    fn dropping_an_interpreted_block_advances_the_epoch_and_keeps_the_links() {
        let domain = Arc::new(CodeLifetime::managed());
        let cache = TranslationCache::with_code_lifetime(Some(domain.clone()));
        let block = compiled(&domain, 0x1000);
        let slot = Arc::new(AtomicU64::new(0));
        domain.register_slot(&slot);
        assert!(link(&cache, domain.epoch(), entry_of(&block), &slot));
        cache.insert(key(0x2000), block, vec![(0x2000, 16)], |_| {});
        let interpreted = CachedBlock::Interpreted(Arc::new(crate::IrBlock {
            mode: CpuMode::Long64,
            legacy_context: None,
            guest_start: 0x3000,
            guest_len: 16,
            icount: 1,
            temp_count: 0,
            ops: Vec::new(),
            link_exit: false,
        }));
        cache.insert(key(0x3000), interpreted, vec![(0x3000, 16)], |_| {});
        let epoch = domain.epoch();
        cache.invalidate_overlapping(0x3000, 0x3010, || {});
        assert_eq!(domain.epoch(), epoch + 1);
        assert_eq!(slot.load(Ordering::SeqCst), 0x1000);
    }

    #[test]
    fn an_unregistered_slot_takes_no_revocable_unit() {
        let domain = Arc::new(CodeLifetime::default());
        let unit = entry_of(&compiled(&domain, 0x1000));
        let slot = Arc::new(AtomicU64::new(0));
        let raw = unsafe {
            // SAFETY: the fixture retains ABI-compatible executable code, or uses this only as an opaque identity that is never entered.
            CompiledPtr::new(0x2000 as *const u8)
        };
        let epoch = domain.epoch();
        // SAFETY: `slot` is live.
        unsafe {
            assert!(!domain.publish_link_if_current(epoch, unit, at(&slot)));
            assert!(!domain.publish_ibtc_if_current(epoch, raw, 0, at(&slot)));
            assert!(domain.publish_link_if_current(epoch, raw, at(&slot)));
        }
        assert_eq!(slot.load(Ordering::SeqCst), 0x2000);
    }

    #[test]
    fn dead_slots_are_pruned_in_constant_steps_and_the_index_stays_bounded() {
        let domain = CodeLifetime::managed();
        let unit = compiled(&domain, 0x1000);
        let mut live = std::collections::VecDeque::new();
        for _ in 0..20_000 {
            let slot = Arc::new(AtomicU64::new(0));
            domain.register_slot(&slot);
            assert!(ibtc(&domain, entry_of(&unit), &slot));
            live.push_back(slot);
            if live.len() > 100 {
                live.pop_front();
            }
        }
        assert!(domain.check_slots_for_test() < 400);
        let visits = domain.slot_visits_for_test();
        domain.discard(&unit);
        assert!(domain.slot_visits_for_test() - visits < 400);
        live.clear();
        for _ in 0..400 {
            domain.register_slot(&Arc::new(AtomicU64::new(0)));
        }
        assert!(domain.check_slots_for_test() < 400);
    }

    /// Slots are registered, filled, refilled and dropped by four threads while
    /// two suspend, revive, retire and replace units, one at a time or in bulk.
    /// At no point is a suspended or retired unit's entry in a slot.
    #[test]
    fn no_revoked_entry_is_reachable_while_slots_are_filled_concurrently() {
        const UNITS: usize = 24;
        const ROUNDS: usize = if cfg!(debug_assertions) { 1500 } else { 6000 };
        let domain = Arc::new(CodeLifetime::managed());
        let block = |i: usize| compiled(&domain, 0x10000 + i * 0x100);
        let units: Vec<_> = (0..UNITS).map(|i| Mutex::new(block(i))).collect();
        let shared: Vec<_> = (0..32).map(|_| Arc::new(AtomicU64::new(0))).collect();
        for slot in &shared {
            domain.register_slot(slot);
        }
        let stop = AtomicBool::new(false);
        let draw = |seed: &mut u64| {
            *seed ^= *seed << 13;
            *seed ^= *seed >> 7;
            *seed ^= *seed << 17;
            (*seed >> 16) as usize
        };
        std::thread::scope(|scope| {
            for thread in 0..4u64 {
                let (domain, units, shared, stop) = (&domain, &units, &shared, &stop);
                scope.spawn(move || {
                    let mut seed = 0x9e37_79b9 + thread;
                    let mut own = Vec::new();
                    let mut entries: Vec<_> =
                        units.iter().map(|u| entry_of(&u.lock().unwrap())).collect();
                    let mut participant = domain.participant();
                    while !stop.load(Ordering::Relaxed) {
                        let guard = participant.enter();
                        // Mostly stale entries: their units are suspended,
                        // revived, retired or replaced meanwhile.
                        let i = draw(&mut seed) % UNITS;
                        if draw(&mut seed) % 4 == 0 {
                            entries[i] = entry_of(&units[i].lock().unwrap());
                        }
                        let entry = entries[i];
                        let epoch = match draw(&mut seed) % 2 {
                            0 => guard.epoch(),
                            _ => domain.epoch(),
                        };
                        let slot = &shared[draw(&mut seed) % shared.len()];
                        // SAFETY: registered slots this scope keeps alive.
                        unsafe {
                            if draw(&mut seed) % 2 == 0 {
                                domain.publish_link_if_current(epoch, entry, at(slot));
                            } else {
                                domain.publish_ibtc_if_current(epoch, entry, 0x2000, at(slot));
                            }
                        }
                        if own.len() < 16 {
                            let slot = Arc::new(AtomicU64::new(0));
                            domain.register_slot(&slot);
                            own.push(slot);
                        }
                        let at_own = draw(&mut seed) % own.len();
                        // SAFETY: as above.
                        unsafe {
                            domain.publish_link_if_current(epoch, entry, at(&own[at_own]));
                        }
                        if draw(&mut seed) % 8 == 0 {
                            own.swap_remove(at_own);
                        }
                        drop(guard);
                        if draw(&mut seed) % 64 == 0 {
                            domain.collect_ibtc_descriptors();
                        }
                    }
                });
            }
            let mutators: Vec<_> = (0..2u64)
                .map(|thread| {
                    let (domain, units, shared, block) = (&domain, &units, &shared, &block);
                    scope.spawn(move || {
                        let mut seed = 0x1234_5678 + thread;
                        for round in 0..ROUNDS {
                            let i = draw(&mut seed) % UNITS;
                            let mut unit = units[i].lock().unwrap();
                            let entry = entry_of(&unit);
                            let holds = || {
                                shared.iter().any(|slot| {
                                    slot.load(Ordering::SeqCst) == entry.address() as u64
                                })
                            };
                            match draw(&mut seed) % 4 {
                                0 => {
                                    domain.discard(&unit);
                                    assert!(!holds(), "retired");
                                    *unit = block(i);
                                }
                                1 => domain.on(Event::UnitSuspend),
                                _ => {
                                    let epoch = domain.epoch();
                                    assert!(domain.machine_drop_batch().suspend(entry));
                                    assert!(domain.epoch() > epoch);
                                    for _ in 0..4 {
                                        assert!(!holds(), "suspended");
                                        std::hint::spin_loop();
                                    }
                                    assert!(domain.reactivate(entry));
                                }
                            }
                            drop(unit);
                            if round % 16 == 0 {
                                domain.check_slots_for_test();
                            }
                        }
                    })
                })
                .collect();
            for mutator in mutators {
                mutator.join().unwrap();
            }
            stop.store(true, Ordering::Relaxed);
        });
        assert!(domain.check_slots_for_test() < 256);
    }
}
