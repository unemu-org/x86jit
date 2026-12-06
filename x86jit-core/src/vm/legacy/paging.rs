//! Internal paging fetch/proofs (paging design §§3.2, 3.5;
//! spec.md §17.10). No shared dispatch entry or compiled materialization.
use super::*;
#[cfg(feature = "test-hooks")]
use crate::interp::legacy::paging::execute_for_test;
use crate::interp::legacy::paging::{optimization_enabled, Insn, METADATA, STRING_RUN};
use crate::interp::legacy::paging::{publish_cr2, translate_fetch};
use crate::vm::invalidation::{Assumes, Clock, ClockSet, Event};
use crate::vm::invalidation::{ProofMapVersion, SelectionSerial, SourceGeneration, TlbGeneration};
use std::cell::Cell;

// Bytes bind before this defensive count limit, even for singleton proofs.
const MAX_BLOCKS: usize = 1 << 20;
// Vm::set_paged_proof_budget bounds proof allocations and pooled backing per
// vCPU, using a System allocator size-class model. VM-wide
// tracking, successor links and compiled code have separate lifetimes/budgets.
// Honest charging of a measured 42K-proof menu working set (~4.2 KB per
// large OS block) needs more than 128 MiB; 256 MiB leaves working-set headroom.
pub(crate) const DEFAULT_PROOF_BUDGET: usize = 256 << 20;
const MAX_CONTEXTS: usize = 64;
// Evicted interned stamps whose ids (and proofs) are kept for their return
// (`State::evict_context`). A stamp is about 200 bytes: the two maps hold
// at most 4,160, about 1 MB per vCPU with the retired order, beside the
// proof map's configurable byte budget.
const MAX_RETIRED: usize = 4096;

#[derive(Clone, Copy, PartialEq, Eq)]
struct Key {
    segment_class: crate::SegmentClass,
    // The singleton reference entry (`interpret_*_for_test`) never shares
    // an ordinary multi-instruction block.
    ordinary: bool,
    decode: LegacyBlockKey,
    // The bus address the block's first byte translates to (xj-to9.75), in
    // place of CR3: one proof serves every address space that maps the
    // code to the same frame (a kernel entered from many processes), and a
    // linear address another directory maps elsewhere is another key.
    bus: u64,
    // `LegacyContextStamp::new_paged`'s CR0: MP, EM and TS clear.
    cr0: u32,
}
#[cfg(feature = "test-hooks")]
impl super::diag::DiagKey for Key {
    fn site(&self) -> u64 {
        super::diag::DiagKey::site(&self.decode)
    }
    fn fields(&self) -> Vec<(&'static str, u64)> {
        let mut fields = super::diag::DiagKey::fields(&self.decode);
        fields.extend([
            ("class", self.segment_class as u64),
            ("ordinary", u64::from(self.ordinary)),
            ("bus", self.bus),
            ("cr0", u64::from(self.cr0)),
        ]);
        fields
    }
}

// An interned stamp's proofs leave together when a full retired map forgets
// it (`State::evict_context`): its id is their group. A Flat32 identity's id
// (`LegacyContextStamp::reduced_word`, bit 63 set) is never forgotten.
impl super::proof_map::ProofKey for Key {
    #[inline]
    fn group(&self) -> Option<u64> {
        let id = self.decode.context_id;
        (id >> 63 == 0).then_some(id)
    }
}

impl Hash for Key {
    // Every field, packed losslessly: one `BlockHasher` round per word.
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.decode.hash(state);
        state.write_u64(self.bus);
        state.write_u64(
            u64::from(self.cr0)
                | ((self.segment_class as u64) << 32)
                | (u64::from(self.ordinary) << 40),
        );
    }
}

// Optimization row: paged proof pages.
struct Proof {
    ir: Arc<IrBlock>,
    // Computed once at lift: whether the block takes the ordinary walk.
    ordinary: bool,
    // The instruction table, built with the proof.
    lanes: Option<Arc<[Insn]>>,
    plan: Plan,
    permit: Option<crate::FetchPermit>,
    // Each code page's first fetched byte: its linear address and the bus
    // address its fetch translated it to (xj-to9.70).
    pages: Arc<[(u32, u64)]>,
    // The TLB generation at which every page of `pages` last translated to
    // its bus address. While the generation holds, no entry a fetch used
    // has left the TLB, so the translations still hold.
    validated: Cell<TlbGeneration>,
    // Ordered post-A20 bus spans, never a linear length applied to one frame.
    _registration: crate::memory::CodeRegistration,
}

fn allocation_weights(
    ir: &IrBlock,
    lanes: Option<&[Insn]>,
    pages: usize,
    registration: &crate::memory::CodeRegistration,
    image: Option<&crate::cache::MachineLiftImage>,
    _sources: usize,
) -> [usize; 7] {
    use super::proof_map::allocation_weight as alloc;
    let arc = 2 * std::mem::size_of::<usize>();
    [
        alloc(ir.ops.capacity() * std::mem::size_of::<IrOp>()),
        alloc(std::mem::size_of::<IrBlock>() + arc),
        lanes.map_or(0, |l| alloc(std::mem::size_of_val(l) + arc)),
        alloc(pages * std::mem::size_of::<(u32, u64)>() + arc),
        registration.heap_weight(alloc),
        image.map_or(0, |i| i.allocation_sizes().into_iter().map(alloc).sum()),
        if cfg!(any(debug_assertions, feature = "test-hooks")) {
            alloc(_sources * 16)
        } else {
            0
        },
    ]
}

// `pages` hold while the TLB generation holds (`validated`); the proof's
// bytes and identity are the proof map's (xj-zw2.5).
impl Assumes for Proof {
    const ASSUMES: ClockSet = ClockSet::of(&[Clock::Tlb]);
}
pub(in crate::vm) const PROOF_PAGES_ASSUMES: ClockSet = Proof::ASSUMES;

#[derive(Default)]
pub(super) struct State {
    // The TLB generation last reconciled.
    generation: TlbGeneration,
    pub(super) tlb: std::cell::RefCell<crate::interp::legacy::paging::Tlb>,
    mapping: Option<Arc<()>>,
    stamp: Option<LegacyContextStamp>,
    pub(super) context_id: u64,
    // Each retained stamp's identity id and last use (`uses`). An id names
    // one stamp until `invalidate`, which restarts `next_context`: an
    // evicted stamp leaves its id in `retired`, and takes it again when it
    // returns, so an equal stamp never forks its proofs' keys (xj-to9.75),
    // with its last use. A Flat32 identity is not interned: its id is its
    // stamp (`LegacyContextStamp::reduced_word`).
    contexts: EngineMap<LegacyContextStamp, (u64, u64)>,
    // Optimization row: paged identity table.
    retired: EngineMap<Arc<LegacyContextStamp>, (u64, u64)>,
    // `retired` by last use and id, least recent first (xj-to9.85): a full
    // map finds the stamp it forgets without a scan.
    retired_by_use: std::collections::BTreeMap<(u64, u64), Arc<LegacyContextStamp>>,
    next_context: u64,
    model: Option<LegacyCpuModel>,
    memory: usize,
    blocks: super::proof_map::ProofMap<Key, Proof>,
    // Clock: none; configuration refreshed on resolution, not proof validity.
    proof_budget: Option<usize>,
    // The block `resolve` last returned a proof for and the map's version
    // then (`holds`).
    last: Option<(usize, ProofMapVersion)>,
    pub(super) lifts: u64,
    before_publication: Option<fn(&Vm)>,
    pub(super) port_input: Option<crate::interp::legacy::paging::PortPlan>,
    pub(super) transaction: Option<crate::interp::legacy::paging::Transaction>,
    pub(super) event_transaction: Option<crate::interp::legacy::paging::Transaction>,
    // Every entry is a member of `contexts`; the least recently used one
    // (`uses`) leaves first.
    recent: Box<[Option<Recent>; 4]>,
    uses: u64,
    // `LegacyContextStamp::quick` of `stamp`.
    quick: u64,
    // The selection serial (`Execution::selection`) and segment class at
    // which `stamp` last matched the live state;
    // `None` after any other comparison (xj-to9.59).
    // Optimization row: paged selection skip.
    synced: Option<(SelectionSerial, crate::SegmentClass)>,
    // Resolves that found the serial unchanged and compared nothing.
    #[cfg(test)]
    skips: u64,
    // The instruction tables of ordinary blocks resolve returned from a
    // proof, direct-mapped by block address (`lanes_slot`) and empty until
    // the first. A slot names the map's version when it was filled: an
    // unchanged version means the proof that held the block still holds it,
    // alive, so its address names that block (`holds`). Successor links
    // name the version too, so a block run after any change of it was
    // resolved again first and its slot refilled.
    // Optimization row: paged lane slots.
    lane_slots: Vec<Option<LaneSlot>>,
    // The table of an ordinary block run without one in `lane_slots`.
    lane_scratch: Vec<Insn>,
    // A smaller proof count bound than `MAX_BLOCKS`, for the witnesses of
    // the bound's sweep (`Vcpu::set_paged_proof_bound_for_test`).
    #[cfg(feature = "test-hooks")]
    test_bound: Option<usize>,
    // The complete stamp and its baked data segments for paged Segmented
    // and Checked states, as before xj-to9.104: the reference of the
    // live-segment identity's lockstep witnesses
    // (`Vcpu::set_complete_paged_identity_for_test`).
    #[cfg(feature = "test-hooks")]
    pub(super) test_complete: bool,
}

#[cfg(feature = "test-hooks")]
impl State {
    /// Test-only: start the proof-map census of the paged map.
    pub(super) fn enable_census(&mut self) {
        self.blocks.enable_census();
    }

    /// Test-only: the paged map's proof-map census, if it is on.
    pub(super) fn census(&self) -> Option<super::proof_census::ProofMapStats> {
        self.blocks.census(
            self.test_bound.unwrap_or(MAX_BLOCKS),
            self.proof_budget.unwrap_or(DEFAULT_PROOF_BUDGET),
        )
    }

    /// Test-only: as `census`, restarting its counts.
    pub(super) fn take_census(&mut self) -> Option<super::proof_census::ProofMapStats> {
        self.blocks.take_census(
            self.test_bound.unwrap_or(MAX_BLOCKS),
            self.proof_budget.unwrap_or(DEFAULT_PROOF_BUDGET),
        )
    }
}

struct LaneSlot {
    ir: usize,
    version: ProofMapVersion,
    insns: Arc<[Insn]>,
    plan: Plan,
}

// A slot's table is its block's while the proof map's version holds: no
// proof was dropped or replaced since, so the block's address names it
// (xj-zw2.5).
impl Assumes for LaneSlot {
    const ASSUMES: ClockSet = ClockSet::of(&[Clock::ProofMap]);
}
pub(in crate::vm) const LANE_SLOTS_ASSUMES: ClockSet = LaneSlot::ASSUMES;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Plan {
    ordinary: bool,
    comparing: bool,
    string: bool,
}

impl Plan {
    fn of(ir: &IrBlock) -> Self {
        Self {
            ordinary: crate::interp::legacy::paged_ordinary(ir),
            string: ir.icount == 1
                && ir.ops.iter().any(|op| {
                    matches!(op,
                        IrOp::Legacy(crate::legacy::LegacyOp::String { kind, .. })
                            if !matches!(kind, crate::ir::StrOp::Ins | crate::ir::StrOp::Outs)
                    )
                }),
            comparing: ir.ops.iter().any(|op| {
                matches!(
                    op,
                    IrOp::Legacy(crate::legacy::LegacyOp::String {
                        kind: crate::ir::StrOp::Cmps | crate::ir::StrOp::Scas,
                        rep: crate::ir::RepKind::Repe | crate::ir::RepKind::Repne,
                        ..
                    })
                )
            }),
        }
    }
}

const LANE_SLOTS: usize = 512;

/// The `lane_slots` index of the block at `ir`.
#[inline(always)]
fn lanes_slot(ir: *const IrBlock) -> usize {
    ((ir as usize >> 4).wrapping_mul(0x9e37_79b9) >> 7) & (LANE_SLOTS - 1)
}

/// Keep the table of the block a proof of map version `version` just
/// returned, for its run (`State::lane_slots`).
#[inline(always)]
fn remember_lanes(
    slots: &mut Vec<Option<LaneSlot>>,
    version: ProofMapVersion,
    ir: &Arc<IrBlock>,
    lanes: Option<&Arc<[Insn]>>,
    plan: Plan,
) {
    let Some(lanes) = lanes else {
        return;
    };
    if slots.is_empty() {
        slots.resize_with(LANE_SLOTS, || None);
    }
    let address = Arc::as_ptr(ir) as usize;
    let slot = &mut slots[lanes_slot(Arc::as_ptr(ir))];
    #[cfg(any(test, feature = "test-hooks"))]
    if slot
        .as_ref()
        .is_some_and(|slot| slot.ir == address && slot.version != version)
    {
        crate::vm::invalidation::refused(crate::vm::invalidation::Dependent::LaneSlots, 1);
    }
    if !slot
        .as_ref()
        .is_some_and(|slot| slot.ir == address && slot.version == version)
    {
        *slot = Some(LaneSlot {
            ir: address,
            version,
            insns: lanes.clone(),
            plan,
        });
    }
}

#[derive(Clone, Copy)]
struct Recent {
    stamp: LegacyContextStamp,
    id: u64,
    quick: u64,
    used: u64,
    // The `Execution` identity id that determines this stamp, or
    // `u64::MAX` (`Execution::paging_selection`).
    complete: u64,
}

impl State {
    #[cold]
    pub(super) fn prepare_images(&mut self, vm: &Vm) {
        // A compiling run cannot capture bytes for IR decoded before it.
        self.blocks.reset(vm.cache.proof_generation(), why!(First));
    }

    pub(super) fn image(&self, ir: &Arc<IrBlock>) -> Option<Arc<crate::cache::MachineLiftImage>> {
        self.blocks.image(ir)
    }

    /// Test-only (the churn census): whether a proof's registered bytes
    /// overlap `[lo, hi)`.
    #[cfg(feature = "test-hooks")]
    pub(super) fn proof_overlaps(&mut self, lo: u64, hi: u64) -> bool {
        self.blocks.overlaps(lo, hi)
    }

    /// Advances whenever `blocks` may drop or replace a proof, and with it
    /// its registration, or `contexts` may give an identity to another
    /// stamp (it clears `blocks` then); successor links (`links.rs`) name it.
    pub(super) fn version(&self) -> ProofMapVersion {
        self.blocks.version()
    }

    /// A reset's remainder after `invalidate(Event::Restore)`: no operand
    /// transaction, event transaction or port completion stays open.
    pub(super) fn end_transactions(&mut self) {
        self.transaction = None;
        self.event_transaction = None;
        self.port_input = None;
    }

    /// Whether a proof holds this very block. Links record the block the
    /// last resolve returned: the map's version advances whenever a proof
    /// may be dropped or replaced, so an unchanged version means the proof
    /// that returned it still holds it, alive, and its address names it.
    /// It does not mark the proof used: the resolve that returned the block
    /// just did (a hit) or just inserted it, and the link made from it then
    /// holds the block, which `make_room_paged`'s `hot` counts while it does.
    pub(super) fn holds(&self, ir: &Arc<IrBlock>) -> bool {
        self.last == Some((Arc::as_ptr(ir) as usize, self.blocks.version()))
    }

    pub(super) fn link_pages(
        &mut self,
        cpu: &CpuState,
        context: MachineContext,
        owner_id: u64,
        ir: &Arc<IrBlock>,
    ) -> Option<Arc<[(u32, u64)]>> {
        if !self.holds(ir) {
            return None;
        }
        let linear = Self::linear_fetch(cpu, context).ok()?;
        let physical = self.tlb.get_mut().fetch_hit(cpu, linear)?;
        let bus = crate::legacy::physical_span(cpu, u32::MAX, u64::from(physical), 1).0;
        let key = self.key(cpu, self.model?, context, owner_id, true, linear, bus);
        self.blocks.get(&key).map(|proof| proof.pages.clone())
    }

    /// A successor link that names a held block stood in for this turn's
    /// resolve (`Execution::follow_link`): the proof still holds it, as an
    /// unchanged version shows, so it is the block the resolve returned.
    #[inline(always)]
    pub(super) fn linked(&mut self, ir: &Arc<IrBlock>) {
        self.last = Some((Arc::as_ptr(ir) as usize, self.blocks.version()));
    }

    /// The instruction table of the ordinary block `ir` (`lanes`): the one
    /// its proof keeps, or one built into the scratch buffer for a retained
    /// retry slice, a snapshot run once unpublished, or a slot another block
    /// took; with the operand transaction and the TLB its walk takes.
    #[allow(clippy::type_complexity)]
    #[inline(always)]
    pub(super) fn lanes_for(
        &mut self,
        ir: &Arc<IrBlock>,
    ) -> (
        &[Insn],
        &mut Option<crate::interp::legacy::paging::Transaction>,
        &std::cell::RefCell<crate::interp::legacy::paging::Tlb>,
    ) {
        let version = self.blocks.version();
        #[cfg(any(test, feature = "test-hooks"))]
        if let Some(Some(slot)) = self.lane_slots.get(lanes_slot(Arc::as_ptr(ir))) {
            if slot.ir == Arc::as_ptr(ir) as usize {
                if slot.version == version {
                    crate::vm::invalidation::kept(crate::vm::invalidation::Dependent::LaneSlots);
                } else {
                    crate::vm::invalidation::refused(
                        crate::vm::invalidation::Dependent::LaneSlots,
                        1,
                    );
                }
            }
        }
        let insns: &[Insn] = match self.lane_slots.get(lanes_slot(Arc::as_ptr(ir))) {
            Some(Some(slot))
                if optimization_enabled(METADATA)
                    && slot.ir == Arc::as_ptr(ir) as usize
                    && slot.version == version =>
            {
                &slot.insns
            }
            _ => {
                crate::interp::legacy::paging::lanes_into(ir, &mut self.lane_scratch);
                &self.lane_scratch
            }
        };
        (insns, &mut self.transaction, &self.tlb)
    }

    #[inline]
    pub(super) fn plan_for(&self, ir: &IrBlock) -> Plan {
        match self.lane_slots.get(lanes_slot(ir as *const IrBlock)) {
            Some(Some(slot))
                if optimization_enabled(METADATA)
                    && slot.ir == ir as *const IrBlock as usize
                    && slot.version == self.blocks.version() =>
            {
                slot.plan
            }
            _ => Plan::of(ir),
        }
    }

    /// The proof generation the paged proofs were last reconciled to.
    pub(super) fn proof_generation(&self) -> SourceGeneration {
        self.blocks.generation()
    }

    /// Decision-32 §2, E9: no operand transaction, event transaction or port
    /// completion is outstanding, so a compiled block may run.
    #[inline(always)]
    pub(super) fn idle(&self) -> bool {
        self.transaction.is_none() && self.event_transaction.is_none() && self.port_input.is_none()
    }

    /// Test-only: [`super::proof_map::ProofMap::on`] of the paged proofs.
    #[cfg(feature = "test-hooks")]
    pub(super) fn proof_map_on_for_test(&mut self, event: Event) {
        self.blocks.on(event);
    }

    /// Drop every proof and identity, and flush the TLB for `event`: a
    /// mapping change or a restore (`Tlb::on`).
    pub(super) fn invalidate(&mut self, event: Event) {
        #[cfg(feature = "test-hooks")]
        crate::vm::invalidation::refused(
            crate::vm::invalidation::Dependent::ProofPages,
            self.blocks.len() as u64,
        );
        self.blocks.clear(why!(Paging));
        // Every slot names an older version now; drop the tables they keep.
        #[cfg(feature = "test-hooks")]
        {
            use crate::vm::invalidation::{refused, Dependent};
            refused(
                Dependent::LaneSlots,
                self.lane_slots.iter().flatten().count() as u64,
            );
        }
        self.lane_slots.clear();
        self.tlb.get_mut().on(event);
        self.generation = self.tlb.get_mut().generation;
        self.stamp = None;
        self.forget_synced();
        self.contexts.clear();
        self.retired.clear();
        self.retired_by_use.clear();
        self.next_context = 0;
        *self.recent = [None; 4];
    }

    /// Brings the context identity, the TLB context and the proofs up to
    /// the live state, whose segment class is `class` (the identity of a
    /// Flat32 state is reduced, xj-to9.75). `selection` is
    /// `Execution::paging_selection` for the dispatcher's per-turn resolve,
    /// `None` for every other caller: while its serial is the one this
    /// identity was last compared at, no stamped field has changed, and the
    /// stamp is not compared again. Its identity id determines the proof
    /// identity (a complete stamp or a live-segment selection with a rederived
    /// class), so a recent entry recorded for that id is it, unread.
    pub(super) fn reconcile(
        &mut self,
        vm: &Vm,
        cpu: &CpuState,
        model: LegacyCpuModel,
        class: crate::SegmentClass,
        selection: Option<(SelectionSerial, Option<u64>)>,
    ) {
        let memory = &vm.mem as *const Memory as usize;
        if self.model != Some(model)
            || self.memory != memory
            || self
                .mapping
                .as_ref()
                .is_none_or(|m| !vm.mem.is_mapping_identity(m))
        {
            #[cfg(feature = "test-hooks")]
            crate::vm::invalidation::refused(
                crate::vm::invalidation::Dependent::ProofPages,
                self.blocks.len() as u64,
            );
            self.blocks
                .reset(vm.cache.proof_generation(), why!(Mapping));
            // The first resolve, another memory, or a mapping change: the
            // TLB handles a map and an unmap alike.
            self.invalidate(Event::Map);
            self.model = Some(model);
            self.memory = memory;
            self.mapping = Some(vm.mem.mapping_identity());
        }
        // A write drops the proofs whose bus sources it overlaps.
        self.blocks.reconcile(&vm.cache);
        let serial = selection.map(|(serial, _)| (serial, class));
        #[cfg(any(test, feature = "test-hooks"))]
        if let (Some(serial), Some(synced)) = (serial, self.synced) {
            if serial.0 == synced.0 && self.stamp.is_some() {
                crate::vm::invalidation::kept(crate::vm::invalidation::Dependent::SelectionStamps);
            } else if serial.0 != synced.0 {
                crate::vm::invalidation::refused(
                    crate::vm::invalidation::Dependent::SelectionStamps,
                    1,
                );
            }
        }
        if serial.is_none() || self.synced != serial || self.stamp.is_none() || reference_on() {
            let complete = selection.and_then(|(_, id)| id);
            self.reconcile_identity(cpu, model, class, complete);
            self.synced = serial;
        } else {
            // Every writer of a stamped field outside a block walk marks it
            // (`Execution::context_dirty`); a walk reports its own. Every
            // test build checks that none was missed.
            #[cfg(any(test, debug_assertions))]
            assert!(
                self.stamp.as_ref().is_some_and(|s| s.is_paged_identity(
                    cpu,
                    model,
                    class,
                    self.live(cpu, class)
                )),
                "a stamped field changed at an unchanged selection serial"
            );
            #[cfg(test)]
            {
                self.skips += 1;
            }
        }
        self.tlb.get_mut().reconcile(cpu);
        self.reconcile_generation();
    }

    /// Links belong to one run: the memory mapping and model are fixed.
    /// An unchanged selection names the same stamped inputs. An unchanged
    /// source generation needs no reconciliation.
    #[inline]
    pub(super) fn reconcile_link(
        &mut self,
        vm: &Vm,
        cpu: &CpuState,
        class: crate::SegmentClass,
        selection: (SelectionSerial, Option<u64>),
    ) -> SourceGeneration {
        if self.synced == Some((selection.0, class)) {
            #[cfg(any(test, feature = "test-hooks"))]
            crate::vm::invalidation::kept(crate::vm::invalidation::Dependent::SelectionStamps);
            self.blocks.reconcile(&vm.cache);
        } else {
            self.reconcile(
                vm,
                cpu,
                vm.cpu_model.unwrap().legacy_model(),
                class,
                Some(selection),
            );
        }
        #[cfg(any(test, debug_assertions))]
        assert!(self.stamp.as_ref().is_some_and(|stamp| {
            stamp.is_paged_identity(cpu, self.model.unwrap(), class, self.live(cpu, class))
        }));
        self.blocks.generation()
    }

    /// The TLB context alone, after a walk changed the CPU context: the
    /// identity waits for the next resolve, after the dispatcher's
    /// `sync_class` has advanced the selection serial.
    pub(super) fn reconcile_translation(&mut self, cpu: &CpuState) {
        self.tlb.get_mut().reconcile(cpu);
        self.reconcile_generation();
    }

    /// Whether the paged proofs' identity of `class` here is the
    /// live-segment one (`LegacyContextStamp::live_segments`, xj-to9.104),
    /// whose lift bakes only the CS cache (`baked`).
    #[inline(always)]
    fn live(&self, cpu: &CpuState, class: crate::SegmentClass) -> bool {
        #[cfg(feature = "test-hooks")]
        if self.test_complete {
            return false;
        }
        LegacyContextStamp::live_segments(cpu, class)
    }

    /// The segments whose caches a lift of `class` here may bake
    /// (`flat32::specialize_segments`): the ones its identity names, CS and
    /// SS under the live-segment identity.
    fn baked(&self, cpu: &CpuState, class: crate::SegmentClass) -> u8 {
        if self.live(cpu, class) {
            (1 << SegmentId::Cs as u8) | (1 << SegmentId::Ss as u8)
        } else {
            u8::MAX
        }
    }

    // The identity of `cpu` as `class` (`LegacyContextStamp::is_paged_identity`):
    // the last one, a recent one or a retained one, compared where it is
    // kept (`quick` first for a complete stamp), or a new one.
    fn reconcile_identity(
        &mut self,
        cpu: &CpuState,
        model: LegacyCpuModel,
        class: crate::SegmentClass,
        complete: Option<u64>,
    ) {
        if class == crate::SegmentClass::Flat32 {
            self.reconcile_flat32(cpu, model);
            return;
        }
        let live = self.live(cpu, class);
        if live || LegacyContextStamp::reduced(cpu, class) {
            self.reconcile_reduced(cpu, model, class, live.then_some(complete));
            return;
        }
        if let Some(complete) = complete {
            if let Some(slot) = self
                .recent
                .iter()
                .position(|r| r.as_ref().is_some_and(|r| r.complete == complete))
            {
                let entry = self.recent[slot].as_mut().unwrap();
                debug_assert!(entry.stamp.matches_paged(cpu, model));
                if self.context_id != entry.id || self.stamp.is_none() {
                    self.uses += 1;
                    entry.used = self.uses;
                    self.context_id = entry.id;
                    self.stamp = Some(entry.stamp);
                    self.quick = entry.quick;
                }
                return;
            }
        }
        let quick = LegacyContextStamp::quick_paged(cpu);
        let complete = complete.unwrap_or(u64::MAX);
        if self.quick == quick
            && self
                .stamp
                .as_ref()
                .is_some_and(|s| s.matches_paged(cpu, model))
        {
            if complete != u64::MAX {
                if let Some(entry) = self
                    .recent
                    .iter_mut()
                    .flatten()
                    .find(|r| r.id == self.context_id)
                {
                    entry.complete = complete;
                }
            }
            return;
        }
        self.uses += 1;
        if let Some(slot) = self.recent.iter().position(|r| {
            r.as_ref()
                .is_some_and(|r| r.quick == quick && r.stamp.matches_paged(cpu, model))
        }) {
            let entry = self.recent[slot].as_mut().unwrap();
            entry.used = self.uses;
            if complete != u64::MAX {
                entry.complete = complete;
            }
            self.context_id = entry.id;
            self.stamp = Some(entry.stamp);
            self.quick = quick;
            return;
        }
        self.intern(LegacyContextStamp::new_paged(cpu, model), quick, complete);
    }

    // `reconcile_identity` of Flat32: the reduced identity, whose id is the
    // stamp itself (`reduced_word`), so it needs no interning, recency or
    // eviction, and its proofs leave only by the proof map's bound.
    fn reconcile_flat32(&mut self, cpu: &CpuState, model: LegacyCpuModel) {
        let class = crate::SegmentClass::Flat32;
        if self
            .stamp
            .as_ref()
            .is_some_and(|s| s.is_reduced_identity(cpu, model, class))
        {
            return;
        }
        let stamp = LegacyContextStamp::reduced_identity(cpu, model, class);
        self.context_id = stamp.reduced_word();
        self.stamp = Some(stamp);
        self.quick = 0;
    }

    // `reconcile_identity` of a paged Segmented or Checked state, whose
    // identity is the live-segment one (`live`, xj-to9.104), or of another
    // reduced class (an unpaged Segmented or Checked state, which only the
    // reference entries resolve here): the identity is compared with the
    // last and the recent ones before it is built, then interned. Its
    // `quick` word is zero, which no complete comparison reads alone
    // (`matches_paged` rejects a reduced stamp by its class tag). The two
    // kinds never meet: a live-segment identity names CR0.PG set, an
    // unpaged reduced one clear.
    //
    // `live` holds the dispatcher's id that determines the live-segment
    // identity (`Execution::paging_selection`), or `Some(None)` without one;
    // it is `None` for other reduced classes. A complete stamp determines
    // the class and live-segment identity; a reduced selection names that
    // identity directly and rederives the class after changes. A recent
    // entry recorded for either id can therefore be reused without comparison.
    fn reconcile_reduced(
        &mut self,
        cpu: &CpuState,
        model: LegacyCpuModel,
        class: crate::SegmentClass,
        live: Option<Option<u64>>,
    ) {
        if let Some(Some(complete)) = live {
            // The class tag too: the shortcut never answers for another class.
            let tag = 1 + class as u32;
            if let Some(slot) = self.recent.iter().position(|r| {
                r.as_ref()
                    .is_some_and(|r| r.complete == complete && r.stamp.state.cr2 == tag)
            }) {
                let entry = self.recent[slot].as_mut().unwrap();
                debug_assert!(entry.stamp.is_live_identity(cpu, model, class));
                if self.context_id != entry.id || self.stamp.is_none() {
                    self.uses += 1;
                    entry.used = self.uses;
                    self.context_id = entry.id;
                    self.stamp = Some(entry.stamp);
                    self.quick = entry.quick;
                }
                return;
            }
        }
        let complete = live.flatten().unwrap_or(u64::MAX);
        let is = |s: &LegacyContextStamp| {
            if live.is_some() {
                s.is_live_identity(cpu, model, class)
            } else {
                s.is_reduced_identity(cpu, model, class)
            }
        };
        if self.stamp.as_ref().is_some_and(is) {
            if complete != u64::MAX {
                let id = self.context_id;
                if let Some(entry) = self.recent.iter_mut().flatten().find(|r| r.id == id) {
                    entry.complete = complete;
                }
            }
            return;
        }
        self.uses += 1;
        if let Some(slot) = self
            .recent
            .iter()
            .position(|r| r.as_ref().is_some_and(|r| is(&r.stamp)))
        {
            let entry = self.recent[slot].as_mut().unwrap();
            entry.used = self.uses;
            if complete != u64::MAX {
                entry.complete = complete;
            }
            self.context_id = entry.id;
            self.stamp = Some(entry.stamp);
            self.quick = entry.quick;
            return;
        }
        let stamp = if live.is_some() {
            LegacyContextStamp::live_identity(cpu, model, class)
        } else {
            LegacyContextStamp::reduced_identity(cpu, model, class)
        };
        self.intern(stamp, 0, complete);
    }

    // Selects `stamp`, which no recent entry holds: its retained id, or a new
    // one, and a recent entry for it.
    fn intern(&mut self, stamp: LegacyContextStamp, quick: u64, complete: u64) {
        let id = if let Some((id, used)) = self.contexts.get_mut(&stamp) {
            *used = self.uses;
            *id
        } else {
            // Bound context identities as well as blocks: evict the least
            // recently used identity, as the dispatcher's retained contexts
            // do (`Execution::enter_context`), keeping its id and proofs
            // (`evict_context`).
            // A complete stamp (an unpaged reference entry's, or the
            // lockstep reference's) names CR3, so a guest with many address
            // spaces keeps one per CR3 (xj-to9.70); a reduced or
            // live-segment one does not, and its proofs are keyed by the
            // frame their code is fetched from (`Key::bus`), whatever the CR3.
            if self.contexts.len() == MAX_CONTEXTS {
                self.evict_context();
            }
            let id = self
                .retired
                .remove(&stamp)
                .map(|(id, used)| {
                    self.retired_by_use.remove(&(used, id));
                    id
                })
                .unwrap_or_else(|| {
                    let id = self.next_context;
                    self.next_context += 1;
                    id
                });
            self.contexts.insert(stamp, (id, self.uses));
            id
        };
        let slot = self
            .recent
            .iter()
            .position(Option::is_none)
            .unwrap_or_else(|| {
                (0..self.recent.len())
                    .min_by_key(|&i| self.recent[i].as_ref().unwrap().used)
                    .unwrap()
            });
        self.recent[slot] = Some(Recent {
            stamp,
            id,
            quick,
            used: self.uses,
            complete,
        });
        self.context_id = id;
        self.stamp = Some(stamp);
        self.quick = quick;
    }

    // Every advance, a flush of a new translation context (CR3, the paging
    // bits of CR0, A20, the model) included, only makes the proofs validated
    // before it translate their code pages again on their next hit
    // (`resolve`): a proof whose pages walk to the frames it was fetched
    // from still holds its bytes, which their physical registration guards.
    // Only `invalidate` (a reset, a mapping change or the embedder's
    // explicit invalidation) drops them.
    fn reconcile_generation(&mut self) {
        self.generation = self.tlb.get_mut().generation;
    }

    /// A guest CR3 load, equal values included: flush the TLB and keep the
    /// proofs, which revalidate (xj-to9.70). A load of another value also
    /// changes the context identity, which names CR3.
    pub(super) fn load_cr3(&mut self) {
        self.tlb.get_mut().on(Event::Cr3Load);
        self.generation = self.tlb.get_mut().generation;
        self.forget_synced();
    }

    /// The identity compares its stamp again at its next reconcile.
    fn forget_synced(&mut self) {
        #[cfg(feature = "test-hooks")]
        crate::vm::invalidation::refused(
            crate::vm::invalidation::Dependent::SelectionStamps,
            u64::from(self.synced.is_some()),
        );
        self.synced = None;
    }

    /// The dispatcher restarted its identity ids
    /// (`Execution::invalidate_translations`, after a CR3 load or an epoch
    /// rollover): none names a recent entry any more.
    pub(super) fn forget_dispatch_ids(&mut self) {
        self.forget_synced();
        for entry in self.recent.iter_mut().flatten() {
            entry.complete = u64::MAX;
        }
    }

    // The least recently used identity leaves the table, not its proofs
    // (xj-to9.75): its id waits in `retired` for the same stamp, which then
    // finds them again, and the proof map's bound sweeps them meanwhile. A
    // full `retired` forgets its least recently used stamp, and only that
    // stamp's proofs leave with it: no stamp can name its id again. The
    // recent entries' uses are the latest; the map records the rest. Once
    // `retired` is full, each new interned stamp forgets the first of
    // `retired_by_use` and walks the forgotten id's proofs
    // (`ProofMap::remove_group`, xj-to9.85): no scan of the proofs or the
    // retired stamps. Each selection takes the next use, so uses are
    // distinct and the order is the least recent use's.
    #[cold]
    fn evict_context(&mut self) {
        for recent in self.recent.iter().flatten() {
            if let Some((_, used)) = self.contexts.get_mut(&recent.stamp) {
                *used = (*used).max(recent.used);
            }
        }
        let Some((&stamp, &(id, used))) = self.contexts.iter().min_by_key(|(_, &(_, used))| used)
        else {
            return;
        };
        self.contexts.remove(&stamp);
        for slot in self.recent.iter_mut() {
            if slot.is_some_and(|r| r.id == id) {
                *slot = None;
            }
        }
        if self.retired.len() == MAX_RETIRED {
            if let Some(((_, gone), oldest)) = self.retired_by_use.pop_first() {
                self.retired.remove(&*oldest);
                self.blocks.remove_group(gone, why!(ContextEvicted));
                self.lane_slots.clear();
            }
        }
        let stamp = Arc::new(stamp);
        self.retired_by_use.insert((used, id), stamp.clone());
        self.retired.insert(stamp, (id, used));
    }

    // The linear address of the block's first byte: the CS check a fetch
    // makes first.
    fn linear_fetch(cpu: &CpuState, context: MachineContext) -> Result<u32, Exit> {
        Ok(crate::legacy::access(
            cpu,
            context.generation,
            SegmentId::Cs,
            cpu.rip,
            1,
            crate::AccessKind::Execute,
        )? as u32)
    }

    // The bus address `linear` fetches from now: through a TLB entry that
    // permits the fetch, or else through the walk the fetch would make
    // (which sets A bits, reported in `wrote`, and fills the TLB). `None`
    // when the walk faults: the lift fetches again and takes the fault.
    fn code_bus(
        &mut self,
        vm: &Vm,
        cpu: &mut CpuState,
        context: MachineContext,
        linear: u32,
        wrote: &Cell<bool>,
    ) -> Option<u64> {
        if !context.paging_enabled {
            return Some(crate::legacy::physical_span(cpu, u32::MAX, u64::from(linear), 1).0);
        }
        if let Some(physical) = self.tlb.get_mut().fetch_hit(cpu, linear) {
            return Some(crate::legacy::physical_span(cpu, u32::MAX, u64::from(physical), 1).0);
        }
        translate_fetch(cpu, &vm.mem, linear, wrote, Some(&self.tlb)).ok()
    }

    #[allow(clippy::too_many_arguments)]
    fn key(
        &self,
        cpu: &CpuState,
        model: LegacyCpuModel,
        context: MachineContext,
        owner_id: u64,
        ordinary: bool,
        linear_fetch: u32,
        bus: u64,
    ) -> Key {
        let shape = CodeShape::new(context, cpu, model.model_semantics_id);
        Key {
            segment_class: shape.class,
            ordinary,
            decode: shape.private_key(owner_id, self.context_id, cpu.rip as u32, linear_fetch),
            bus,
            cr0: cpu.legacy.cr0 & super::PAGED_IDENTITY_CR0,
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn resolve(
        &mut self,
        vm: &Vm,
        cpu: &mut CpuState,
        model: LegacyCpuModel,
        context: MachineContext,
        owner_id: u64,
        exit_word: &AtomicU64,
        ordinary: bool,
        selection: Option<(SelectionSerial, Option<u64>)>,
    ) -> Result<(Arc<IrBlock>, bool), Exit> {
        self.proof_budget = Some(vm.paged_proof_budget());
        let walk_wrote = Cell::new(false);
        loop {
            vm.handle_smc(exit_word);
            self.reconcile(vm, cpu, model, context.segment_class, selection);
            // The dispatcher's context notes and the TLB's generation
            // advances, which only this resolver reaches on paged paths.
            #[cfg(feature = "test-hooks")]
            {
                super::diag::drain_contexts(&vm.live_fields.diag);
                vm.live_fields.diag.tlb(&mut self.tlb.get_mut().advances);
            }
            let linear = Self::linear_fetch(cpu, context)?;
            let wrote = Cell::new(false);
            let bus = self.code_bus(vm, cpu, context, linear, &wrote);
            walk_wrote.set(walk_wrote.get() | wrote.get());
            if wrote.get() {
                // The walk's A update may have written code: drain it and
                // look again (the entry now hits).
                continue;
            }
            // An untranslatable first byte has no proof: the lift faults.
            let key = self.key(
                cpu,
                model,
                context,
                owner_id,
                ordinary,
                linear,
                bus.unwrap_or(u64::MAX),
            );
            let generation = self.tlb.get_mut().generation;
            let mut moved = false;
            let found = bus
                .and_then(|_| self.blocks.lookup_hit(&key))
                .filter(|p| p.permit.as_ref().is_none_or(|p| p.is_current()));
            if found.is_some() && reference_on() {
                // A reference run lifts again: the proof is dropped as one
                // whose pages moved is.
                moved = true;
            } else if let Some(proof) = found {
                // A fetched entry left the TLB since this proof's code pages
                // last translated: translate them again, as the fetch would.
                let mut held = true;
                #[cfg(feature = "test-hooks")]
                if proof.validated.get() == generation {
                    crate::vm::invalidation::kept(crate::vm::invalidation::Dependent::ProofPages);
                } else {
                    crate::vm::invalidation::refused(
                        crate::vm::invalidation::Dependent::ProofPages,
                        1,
                    );
                }
                if proof.validated.get() != generation {
                    let wrote = Cell::new(false);
                    // The key lookup already translated the first byte. A
                    // one-page proof has no other translation to validate.
                    held = if let [(first, physical)] = &*proof.pages {
                        debug_assert_eq!((*first, *physical), (linear, key.bus));
                        true
                    } else {
                        pages_hold(vm, cpu, &proof.pages, &self.tlb, &wrote)
                    };
                    walk_wrote.set(walk_wrote.get() | wrote.get());
                    #[cfg(feature = "test-hooks")]
                    vm.live_fields.diag.revalidated(held);
                    if wrote.get() {
                        // A walk's A update may have written code: drain it
                        // and look again (the entries now hit).
                        continue;
                    }
                    if held && self.tlb.get_mut().generation == generation {
                        proof.validated.set(generation);
                    }
                }
                if held {
                    probe!(PROOFS);
                    let version = self.blocks.version();
                    self.last = Some((Arc::as_ptr(&proof.ir) as usize, version));
                    remember_lanes(
                        &mut self.lane_slots,
                        version,
                        &proof.ir,
                        proof.lanes.as_ref(),
                        proof.plan,
                    );
                    return Ok((proof.ir.clone(), proof.ordinary));
                }
                moved = true;
            }
            if moved {
                self.blocks.remove(&key, why!(Translation));
            }
            return self.resolve_cold(
                vm,
                cpu,
                model,
                context,
                owner_id,
                exit_word,
                ordinary,
                selection,
                Some((linear, bus)),
                walk_wrote.get(),
            );
        }
    }

    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn resolve_cold(
        &mut self,
        vm: &Vm,
        cpu: &mut CpuState,
        model: LegacyCpuModel,
        context: MachineContext,
        owner_id: u64,
        exit_word: &AtomicU64,
        ordinary: bool,
        selection: Option<(SelectionSerial, Option<u64>)>,
        mut prepared: Option<(u32, Option<u64>)>,
        initial_wrote: bool,
    ) -> Result<(Arc<IrBlock>, bool), Exit> {
        let walk_wrote = Cell::new(initial_wrote);
        #[cfg(feature = "test-hooks")]
        let mut retry = None;
        loop {
            let (linear, bus) = if let Some(prepared) = prepared.take() {
                prepared
            } else {
                vm.handle_smc(exit_word);
                self.reconcile(vm, cpu, model, context.segment_class, selection);
                // The dispatcher's context notes and the TLB's generation
                // advances, which only this resolver reaches on paged paths.
                #[cfg(feature = "test-hooks")]
                {
                    super::diag::drain_contexts(&vm.live_fields.diag);
                    vm.live_fields.diag.tlb(&mut self.tlb.get_mut().advances);
                }
                let linear = Self::linear_fetch(cpu, context)?;
                let wrote = Cell::new(false);
                let bus = self.code_bus(vm, cpu, context, linear, &wrote);
                walk_wrote.set(walk_wrote.get() | wrote.get());
                if wrote.get() {
                    // The walk's A update may have written code: drain it and
                    // look again (the entry now hits).
                    continue;
                }
                (linear, bus)
            };
            // An untranslatable first byte has no proof: the lift faults.
            let key = self.key(
                cpu,
                model,
                context,
                owner_id,
                ordinary,
                linear,
                bus.unwrap_or(u64::MAX),
            );
            let generation = self.tlb.get_mut().generation;
            let mut moved = false;
            let found = bus
                .and_then(|_| self.blocks.lookup(&key))
                .filter(|p| p.permit.as_ref().is_none_or(|p| p.is_current()));
            if found.is_some() && reference_on() {
                // A reference run lifts again: the proof is dropped as one
                // whose pages moved is.
                moved = true;
            } else if let Some(proof) = found {
                // A fetched entry left the TLB since this proof's code pages
                // last translated: translate them again, as the fetch would.
                let mut held = true;
                #[cfg(feature = "test-hooks")]
                if proof.validated.get() == generation {
                    crate::vm::invalidation::kept(crate::vm::invalidation::Dependent::ProofPages);
                } else {
                    crate::vm::invalidation::refused(
                        crate::vm::invalidation::Dependent::ProofPages,
                        1,
                    );
                }
                if proof.validated.get() != generation {
                    let wrote = Cell::new(false);
                    held = pages_hold(vm, cpu, &proof.pages, &self.tlb, &wrote);
                    walk_wrote.set(walk_wrote.get() | wrote.get());
                    #[cfg(feature = "test-hooks")]
                    vm.live_fields.diag.revalidated(held);
                    if wrote.get() {
                        // A walk's A update may have written code: drain it
                        // and look again (the entries now hit).
                        continue;
                    }
                    if held && self.tlb.get_mut().generation == generation {
                        proof.validated.set(generation);
                    }
                }
                if held {
                    probe!(PROOFS);
                    let version = self.blocks.version();
                    self.last = Some((Arc::as_ptr(&proof.ir) as usize, version));
                    remember_lanes(
                        &mut self.lane_slots,
                        version,
                        &proof.ir,
                        proof.lanes.as_ref(),
                        proof.plan,
                    );
                    return Ok((proof.ir.clone(), proof.ordinary));
                }
                moved = true;
            }
            if moved {
                self.blocks.remove(&key, why!(Translation));
            }
            probe!(LIFTS);
            #[cfg(feature = "test-hooks")]
            vm.live_fields.diag.segment_lift(&context);
            #[cfg(feature = "test-hooks")]
            self.blocks.record_lift(
                vm,
                super::diag::ProofClass::Paged,
                &key,
                retry.take(),
                key.decode.decode_ip,
                context,
            );
            let source = crate::memory::LiftSource::new(&vm.mem);
            let generation = vm.cache.proof_generation();
            let permit = vm.mem.fetch_permit();
            let mut live = super::live::Plan::default();
            // The generation the lift's translations hold at: a lift whose
            // walks replace a fetched entry revalidates on its first hit.
            let validated = self.tlb.get_mut().generation;
            let baked = self.baked(cpu, context.segment_class);
            let capturing = super::compiled::capture_context(vm.machine_compile_requested, context)
                && vm.cache.machine_capture_wanted(bus.unwrap_or(u64::MAX))
                && super::compiled::captures(vm);
            let (ir, sources, pages, bytes) = with_lift_scratch(|scratch| {
                lift(
                    vm,
                    cpu,
                    context,
                    &source,
                    &walk_wrote,
                    &self.tlb,
                    ordinary,
                    baked,
                    &mut live,
                    capturing,
                    scratch,
                )
            })
            .map_err(|mut exit| {
                if walk_wrote.get() {
                    if let Exit::UnmappedMemory {
                        metadata: Some(m), ..
                    }
                    | Exit::Exception {
                        metadata: Some(m), ..
                    } = &mut exit
                    {
                        m.progress.ram = crate::fault::MemoryEffects::PossiblyPartial;
                    }
                }
                exit
            })?;
            if !source.validate() || permit.as_ref().is_some_and(|p| !p.is_current()) {
                #[cfg(feature = "test-hooks")]
                {
                    retry = Some(super::diag::RetryKind::SourceChanged);
                }
                continue;
            }
            if let Some(hook) = self.before_publication.take() {
                hook(vm);
            }
            #[cfg(test)]
            vm.after_source_read();
            vm.handle_smc(exit_word);
            // A/D CAS can touch executable table storage during this fetch.
            // Its notifications must be drained before physical registration.
            if vm.cache.proof_generation() != generation {
                #[cfg(feature = "test-hooks")]
                {
                    retry = Some(super::diag::RetryKind::Registration);
                }
                continue;
            }
            #[cfg(feature = "test-hooks")]
            let promoting = live.promotes();
            if !vm.live_fields.commit(&vm.cache, &vm.mem, live) {
                #[cfg(feature = "test-hooks")]
                {
                    retry = Some(if promoting {
                        super::diag::RetryKind::Promotion
                    } else {
                        super::diag::RetryKind::Demotion
                    });
                }
                continue;
            }
            self.reconcile_generation();
            // Keyed by the bus address the lift fetched its first byte from.
            let bus = pages.first().map_or_else(
                || crate::legacy::physical_span(cpu, u32::MAX, u64::from(linear), 1).0,
                |&(_, bus)| bus,
            );
            let key = self.key(cpu, model, context, owner_id, ordinary, linear, bus);
            self.lifts += 1;
            let link_exit = super::links::link_exit(&ir);
            let mut ir = ir;
            let ops_capacity = ir.ops.capacity() * std::mem::size_of::<IrOp>();
            ir.ops.shrink_to_fit();
            let ir = Arc::new(IrBlock { link_exit, ..ir });
            if !source.publishable() {
                #[cfg(feature = "test-hooks")]
                vm.live_fields.diag.uncached(super::diag::ProofClass::Paged);
                // The interpreter may use this snapshot once, without a proof.
                self.blocks.remove_unpublished(&key);
                self.last = None;
                let ir = retry_instruction(&ir, cpu.rip);
                let ordinary =
                    ordinary && ordinary_block(context, &ir, vm.machine_compile_requested);
                return Ok((ir, ordinary));
            }
            let ordinary = ordinary && ordinary_block(context, &ir, vm.machine_compile_requested);
            let mut registration = None;
            if !vm.cache.register_private_sources(generation, || {
                registration = Some(vm.mem.register_code_sources(&sources));
            }) || permit.as_ref().is_some_and(|p| !p.is_current())
            {
                #[cfg(feature = "test-hooks")]
                {
                    retry = Some(super::diag::RetryKind::Registration);
                }
                continue;
            }
            let image = if capturing {
                super::compiled::capture_lift(
                    vm,
                    cpu,
                    context,
                    super::compiled::machine_model_id(Some(model), context.generation),
                    &ir,
                    bus,
                    generation,
                    bytes,
                )
            } else {
                None
            };
            let lanes = Some(crate::interp::legacy::paging::lanes(&ir));
            let plan = Plan::of(&ir);
            let mut weights = allocation_weights(
                &ir,
                lanes.as_deref(),
                pages.len(),
                registration.as_ref().unwrap(),
                image.as_deref(),
                sources.len(),
            );
            weights[0] = super::proof_map::shrink_weight(
                ops_capacity,
                ir.ops.capacity() * std::mem::size_of::<IrOp>(),
            );
            let weight = weights.into_iter().sum();
            if self.blocks.prepare_paged(
                &key,
                &sources,
                image.is_some(),
                weight,
                vm.paged_proof_budget(),
            ) {
                #[cfg(feature = "test-hooks")]
                let bound = self.test_bound.unwrap_or(MAX_BLOCKS);
                #[cfg(not(feature = "test-hooks"))]
                let bound = MAX_BLOCKS;
                self.blocks.make_room_paged(
                    bound,
                    self.proof_budget.unwrap_or(DEFAULT_PROOF_BUDGET),
                    weight,
                    why!(Bound),
                    |proof| Arc::strong_count(&proof.ir) > 1,
                );
            } else {
                return Ok((ir, ordinary));
            }
            self.blocks.insert_image(
                key,
                Proof {
                    ir: ir.clone(),
                    ordinary,
                    lanes: lanes.clone(),
                    plan,
                    permit,
                    pages: pages.into(),
                    validated: Cell::new(validated),
                    _registration: registration.unwrap(),
                },
                &sources,
                weight,
                image.map(|image| (Arc::as_ptr(&ir) as usize, image)),
            );
            #[cfg(debug_assertions)]
            self.blocks.assert_code_covered(&key, &vm.mem);
            self.last = Some((Arc::as_ptr(&ir) as usize, self.blocks.version()));
            let version = self.blocks.version();
            remember_lanes(&mut self.lane_slots, version, &ir, lanes.as_ref(), plan);
            return Ok((ir, ordinary));
        }
    }
}

/// The vCPU's paging state, made on first use.
#[inline(always)]
pub(super) fn paging_state(paging: &mut Option<Box<State>>) -> &mut State {
    if paging.is_none() {
        new_paging_state(paging);
    }
    paging.as_deref_mut().unwrap()
}

#[cold]
#[inline(never)]
fn new_paging_state(paging: &mut Option<Box<State>>) {
    *paging = Some(Box::default());
}

/// Whether a paged block takes the ordinary Flat32, Segmented or V86 walk.
fn ordinary_block(context: MachineContext, ir: &IrBlock, compiling: bool) -> bool {
    ordinary_context(context)
        && crate::interp::legacy::paged_ordinary(ir)
        // Decision-34 §6: compiling V86 VMs isolate flag instructions;
        // interpreter-only VMs retain their ordinary blocks and walk.
        && !((context.segment_class == crate::SegmentClass::Flat32
            || compiling && context.regime == MachineRegime::Virtual8086)
            && ir.ops.iter().any(|op| {
                matches!(op, IrOp::Legacy(
                    crate::legacy::LegacyOp::Flags { .. }
                    | crate::legacy::LegacyOp::Privileged {
                        kind: crate::legacy::PrivilegeCheck::Iopl
                    }
                ))
            }))
}

/// Paged contexts whose ordinary instructions share blocks. V86 addresses
/// are live paragraph arithmetic (`legacy::virtual8086_access`), so it needs
/// no segment proof. Compiling VMs isolate its sensitive instructions;
/// interpreter-only VMs keep ordinary blocks.
fn ordinary_context(context: MachineContext) -> bool {
    matches!(
        context.segment_class,
        crate::SegmentClass::Flat32 | crate::SegmentClass::Segmented
    ) || context.regime == MachineRegime::Virtual8086
}

// Decision-27 order 2: use the singleton fetch boundary for every required
// instruction, retaining one TLB token and physical publication for the block.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn lift(
    vm: &Vm,
    cpu: &CpuState,
    context: MachineContext,
    source: &crate::memory::LiftSource<'_>,
    walk_wrote: &Cell<bool>,
    tlb: &std::cell::RefCell<crate::interp::legacy::paging::Tlb>,
    blocks: bool,
    baked: u8,
    live: &mut super::live::Plan,
    enabled: bool,
    scratch: &mut Vec<IrOp>,
) -> Result<Lifted, Exit> {
    if enabled {
        lift_body::<true>(
            vm, cpu, context, source, walk_wrote, tlb, blocks, baked, live, scratch,
        )
    } else {
        lift_body::<false>(
            vm, cpu, context, source, walk_wrote, tlb, blocks, baked, live, scratch,
        )
    }
}

// Out of line: a lift in `resolve_cold` gives the proof hit its stack frame.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn lift_body<const CAPTURE: bool>(
    vm: &Vm,
    cpu: &CpuState,
    context: MachineContext,
    source: &crate::memory::LiftSource<'_>,
    walk_wrote: &Cell<bool>,
    tlb: &std::cell::RefCell<crate::interp::legacy::paging::Tlb>,
    blocks: bool,
    // The segments whose caches the identity names (`State::baked`).
    baked: u8,
    live: &mut super::live::Plan,
    scratch: &mut Vec<IrOp>,
) -> Result<Lifted, Exit> {
    let mut cursor = cpu.clone();
    let linear = cpu.legacy.segments[0].base.wrapping_add(cpu.rip as u32);
    let page_end = cpu.rip + (4096 - u64::from(linear & 4095));
    let mut block: Option<IrBlock> = None;
    let mut sources = Vec::new();
    let mut pages = Vec::new();
    let mut reloaded = 0;
    let mut snapshot = Vec::new();
    loop {
        if cursor.rip + 15 > page_end {
            if let Some(block) = block.take() {
                return Ok((block, sources, pages, snapshot));
            }
        }
        let fetched = fetch(vm, &mut cursor, context, source, walk_wrote, tlb);
        let (bytes, spans, fetched_pages, decoded) = match fetched {
            Ok(fetched) => fetched,
            Err(exit) => return block.map(|b| (b, sources, pages, snapshot)).ok_or(exit),
        };
        // Each byte's bus address, as this fetch translated it.
        let bus = |offset: u32| {
            let mut offset = u64::from(offset);
            for &(start, len) in &spans {
                if offset < u64::from(len) {
                    return start + offset;
                }
                offset -= u64::from(len);
            }
            unreachable!("a fetched byte has a bus span")
        };
        let mut instruction = match vm.live_fields.instruction(
            &bytes,
            cursor.rip as u32,
            context,
            vm.machine_model_profile(context.generation),
            crate::lift::legacy::alignment_mask(&cursor),
            bus,
            live,
            decoded.as_ref(),
            if block.is_none() {
                Vec::with_capacity(64)
            } else {
                std::mem::take(scratch)
            },
        ) {
            Ok(ir) => ir,
            Err(error) => {
                return block
                    .map(|b| (b, sources, pages, snapshot))
                    .ok_or_else(|| direct_refusal(&cursor, error))
            }
        };
        let loads = super::flat32::specialize_segments(&mut instruction, cpu, reloaded, baked);
        let ordinary = blocks
            && ordinary_context(context)
            && crate::interp::legacy::paged_ordinary(&instruction);
        // Preserve interpreter-only shapes; compiling V86 and Segmented
        // flags use the existing single-instruction boundary representation.
        let singleton = (context.segment_class == crate::SegmentClass::Flat32
            || vm.machine_compile_requested
                && (context.regime == MachineRegime::Virtual8086
                    || context.segment_class == crate::SegmentClass::Segmented
                        && context.generation == crate::CpuGeneration::I386
                        && matches!(context.cpl, 0 | 3)))
            && instruction.ops.iter().any(|op| {
                matches!(
                    op,
                    IrOp::Legacy(
                        crate::legacy::LegacyOp::Flags { .. }
                            | crate::legacy::LegacyOp::Privileged {
                                kind: crate::legacy::PrivilegeCheck::Iopl
                            }
                    )
                )
            });
        if !ordinary || singleton {
            if let Some(block) = block.take() {
                return Ok((block, sources, pages, snapshot));
            }
        }
        sources.extend(spans);
        for page in fetched_pages {
            if !pages
                .iter()
                .any(|&(linear, _)| linear >> 12 == page.0 >> 12)
            {
                pages.push(page);
            }
        }
        let insn = decoded.unwrap_or_else(|| {
            Decoder::with_ip(
                u32::from(context.default_operand_bits),
                &bytes,
                cursor.rip,
                crate::model::decode::SYSTEM_DECODER_OPTIONS,
            )
            .decode()
        });
        if CAPTURE {
            snapshot.extend_from_slice(&bytes[..instruction.guest_len as usize]);
        }
        cursor.rip += u64::from(instruction.guest_len);
        reloaded = loads;
        if let Some(block) = &mut block {
            block.guest_len += instruction.guest_len;
            block.icount += 1;
            block.temp_count = block.temp_count.max(instruction.temp_count);
            block.ops.append(&mut instruction.ops);
            *scratch = instruction.ops;
        } else {
            block = Some(instruction);
        }
        if !ordinary
            || singleton
            || insn.flow_control() != iced_x86::FlowControl::Next
            || cursor.rip >= page_end
            || block.as_ref().unwrap().icount == 32
        {
            return Ok((block.unwrap(), sources, pages, snapshot));
        }
    }
}

/// A lifted block, its ordered bus spans and its code pages: each page's
/// first fetched byte, linear and as translated (`Proof::pages`).
type Lifted = (IrBlock, Vec<(u64, u32)>, Vec<(u32, u64)>, Vec<u8>);
type Fetched = (
    InstructionBytes,
    Vec<(u64, u32)>,
    Vec<(u32, u64)>,
    Option<iced_x86::Instruction>,
);

/// Whether every code page of a proof still translates its first fetched
/// byte `linear` to the bus address `bus` it was fetched from: through a
/// permitted TLB entry, or else through the walk a fetch would make (which
/// sets A bits, reported in `wrote`, and fills the TLB). A walk that faults
/// is a mismatch: the relift fetches again and takes the fault. Same linear
/// page, another frame (a remapped PTE after INVLPG or an eviction) is a
/// mismatch even when the bytes are equal (paging design §3.5).
fn pages_hold(
    vm: &Vm,
    cpu: &CpuState,
    pages: &[(u32, u64)],
    tlb: &std::cell::RefCell<crate::interp::legacy::paging::Tlb>,
    wrote: &Cell<bool>,
) -> bool {
    let mut walker: Option<CpuState> = None;
    for &(linear, bus) in pages {
        let hit = tlb.borrow_mut().fetch_hit(cpu, linear);
        let found = match hit {
            Some(physical) => crate::legacy::physical_span(cpu, u32::MAX, u64::from(physical), 1).0,
            None => {
                let walker = walker.get_or_insert_with(|| cpu.clone());
                match translate_fetch(walker, &vm.mem, linear, wrote, Some(tlb)) {
                    Ok(found) => found,
                    Err(_) => return false,
                }
            }
        };
        if found != bus {
            return false;
        }
    }
    true
}

#[cold]
#[inline(never)]
fn fetch(
    vm: &Vm,
    cpu: &mut CpuState,
    context: MachineContext,
    source: &crate::memory::LiftSource<'_>,
    walk_wrote: &Cell<bool>,
    tlb: &std::cell::RefCell<crate::interp::legacy::paging::Tlb>,
) -> Result<Fetched, Exit> {
    let ip = cpu.rip;
    let mut bytes = Vec::new();
    let mut sources: Vec<(u64, u32)> = Vec::new();
    let mut pages: Vec<(u32, u64)> = Vec::new();
    // 80386 PRM §9.8.13 p. 9-17; Intel486 PRM §9.9.13 p. 9-21:
    // the maximum instruction length is fifteen bytes.
    for i in 0..15 {
        let linear = crate::legacy::access(
            cpu,
            context.generation,
            SegmentId::Cs,
            ip + i,
            1,
            crate::AccessKind::Execute,
        )?;
        let bus = if context.paging_enabled {
            translate_fetch(cpu, &vm.mem, linear as u32, walk_wrote, Some(tlb))?
        } else {
            crate::legacy::physical_span(cpu, u32::MAX, linear, 1).0
        };
        if i == 0 {
            if let Some((bytes, insn)) = fetch_snapshot(vm, cpu, context, ip, bus, source) {
                let len = bytes.len() as u32;
                if context.paging_enabled {
                    pages.push((linear as u32, bus));
                }
                return Ok((bytes, vec![(bus, len)], pages, Some(insn)));
            }
        }
        if i == 0 {
            bytes.reserve(15);
        }
        // Only a translated fetch has pages to revalidate.
        if context.paging_enabled
            && pages
                .last()
                .is_none_or(|&(page, _)| page >> 12 != linear as u32 >> 12)
        {
            pages.push((linear as u32, bus));
        }
        if let Some(policy) = &vm.mem.fetch_policy {
            let verdict = policy.approve(bus >> crate::memory::CODE_PAGE_BITS, &vm.mem);
            if verdict != crate::FetchVerdict::Allow {
                return Err(crate::fault::qualify_legacy_bus(
                    crate::fault::fetch_exit(
                        &vm.mem,
                        FetchAddr { pa: bus, ip },
                        CpuMode::Compat32,
                        bus,
                        Some(crate::lift::FetchFailure::Policy(verdict)),
                    ),
                    linear,
                    bus,
                ));
            }
        }
        source.watch(bus, 1);
        let mut byte = [0];
        vm.mem.fetch_code(bus, &mut byte).map_err(|trap| {
            crate::fault::qualify_legacy_bus(
                crate::fault::fetch_exit(
                    &vm.mem,
                    FetchAddr { pa: bus, ip },
                    CpuMode::Compat32,
                    bus,
                    Some(crate::lift::FetchFailure::Memory(trap)),
                ),
                linear,
                bus,
            )
        })?;
        source.record(bus, &byte);
        if let Some((_, len)) = sources.last_mut().filter(|(start, len)| {
            *start + u64::from(*len) == bus
                && *start >> crate::memory::CODE_PAGE_BITS == bus >> crate::memory::CODE_PAGE_BITS
        }) {
            *len += 1;
        } else {
            sources.push((bus, 1));
        }
        bytes.push(byte[0]);
        if crate::model::decode::unavailable_prefix_for_generation(context.generation, &bytes) {
            break;
        }
        let mut decoder = Decoder::with_ip(
            u32::from(context.default_operand_bits),
            &bytes,
            ip,
            crate::model::decode::SYSTEM_DECODER_OPTIONS,
        );
        if !decoder.decode().is_invalid() || decoder.last_error() != DecoderError::NoMoreBytes {
            break;
        }
    }
    Ok((InstructionBytes::new(&bytes), sources, pages, None))
}

impl Vcpu {
    #[cold]
    #[inline(never)]
    pub(in crate::vm) fn validate_paged_continuations(&self, vm: &Vm) -> Result<(), Exit> {
        let Some(state) = self
            .legacy_execution
            .as_ref()
            .and_then(|e| e.paging.as_ref())
        else {
            return Ok(());
        };
        // Refuse before dispatch cleanup can release an acknowledged effect's
        // ledger. A later retry must keep refusing the same stale physical plan.
        if state
            .transaction
            .iter()
            .chain(&state.event_transaction)
            .any(|tx| !tx.matches_memory(&vm.mem))
            || state
                .port_input
                .as_ref()
                .is_some_and(|p| !p.matches_owner(&self.cpu, &vm.mem))
        {
            return Err(Exit::UnsupportedSystemContext {
                addr: self.cpu.rip,
                operation: UnsupportedSystemOperation::LegacyEntryFacility,
            });
        }
        Ok(())
    }

    /// Original linear byte of the pending paged Machine MMIO fragment.
    /// The returned `Exit::MmioRead`/`MmioWrite` carries its physical bus address,
    /// width and value. This evidence survives a held retry and is cleared when
    /// the instruction completes or is abandoned. Other execution paths return None.
    pub fn pending_mmio_linear_address(&self) -> Option<u32> {
        if self.cpu.legacy.cr0 & 0x8000_0000 == 0 {
            return None;
        }
        let state = self.legacy_execution.as_ref()?.paging.as_ref()?;
        state
            .event_transaction
            .as_ref()
            .and_then(|tx| tx.pending_mmio_linear_address())
            .or_else(|| {
                state
                    .port_input
                    .as_ref()
                    .and_then(|p| p.pending_mmio_linear_address())
            })
            .or_else(|| {
                state
                    .transaction
                    .as_ref()
                    .and_then(|tx| tx.pending_mmio_linear_address())
            })
    }

    #[cold]
    #[inline(never)]
    pub(super) fn abandon_edited_paged_retry(&mut self) {
        let execution = self.legacy_execution.as_mut().unwrap();
        let Some(state) = execution.paging.as_mut() else {
            return;
        };
        let event_edited = state
            .event_transaction
            .as_ref()
            .is_some_and(|tx| !tx.matches_inputs(&self.cpu));
        let instruction_edited = state.transaction.as_ref().is_some_and(|tx| {
            !execution.instruction_retry.as_ref().is_some_and(|retry| {
                retry.stamp == LegacyContextStamp::new(&self.cpu, self.legacy_model.unwrap())
                    && retry.ip == self.cpu.rip
                    && retry.mxcsr_mode == self.cpu.mxcsr & crate::jit_abi::fp::MODE_MASK
                    && tx.matches_inputs(&self.cpu)
            })
        });
        if event_edited || instruction_edited {
            state.transaction = None;
            state.event_transaction = None;
            execution.instruction_retry = None;
            execution.task_switch.reset();
            if event_edited {
                self.abandon_legacy_event();
            }
            self.cpu.clear_mmio_parts();
        }
    }

    #[inline]
    pub(super) fn resolve_paged(
        &mut self,
        vm: &Vm,
        context: MachineContext,
    ) -> Result<(Arc<IrBlock>, crate::interp::legacy::BlockWalk), Exit> {
        if self
            .legacy_execution
            .as_ref()
            .unwrap()
            .instruction_retry
            .is_some()
        {
            return self.resolve_paged_retry(vm, context);
        }
        let execution = self.legacy_execution.as_mut().unwrap();
        let selection = execution.paging_selection();
        let state = paging_state(&mut execution.paging);
        state.transaction = None;
        state
            .resolve(
                vm,
                &mut self.cpu,
                self.legacy_model.unwrap(),
                context,
                execution.owner_id,
                &self.exit_request.word,
                true,
                Some(selection),
            )
            // Paging always uses a protected or V86 context. Reuse the
            // dispatcher's system-walk gate before selecting paged execution.
            .map(|(ir, ordinary)| {
                (
                    ir,
                    if ordinary {
                        crate::interp::legacy::BlockWalk::Paged
                    } else {
                        crate::interp::legacy::BlockWalk::Protected
                    },
                )
            })
            .inspect_err(|exit| publish_cr2(&mut self.cpu, exit))
    }

    #[cold]
    #[inline(never)]
    fn resolve_paged_retry(
        &mut self,
        vm: &Vm,
        context: MachineContext,
    ) -> Result<(Arc<IrBlock>, crate::interp::legacy::BlockWalk), Exit> {
        let execution = self.legacy_execution.as_mut().unwrap();
        // A bus handoff owns its decoded bytes and translated spans until the
        // instruction finishes or entry abandons it (decision-16).
        if let Some(retry) = &execution.instruction_retry {
            if retry.stamp == LegacyContextStamp::new(&self.cpu, self.legacy_model.unwrap())
                && retry.ip == self.cpu.rip
                && retry.mxcsr_mode == self.cpu.mxcsr & crate::jit_abi::fp::MODE_MASK
                && execution
                    .paging
                    .as_ref()
                    .and_then(|s| s.transaction.as_ref())
                    .is_none_or(|tx| tx.matches_inputs(&self.cpu))
            {
                return Ok((retry.ir.clone(), retry.walk));
            }
            self.cpu.clear_mmio_parts();
            execution.instruction_retry = None;
        }
        self.resolve_paged(vm, context)
    }

    #[cold]
    #[inline(never)]
    fn execute_paged_string<const ROUTED: bool, const ORDER: u8>(
        &mut self,
        vm: &Vm,
        ir: &Arc<IrBlock>,
        context: MachineContext,
        limit: u64,
        ordinary: bool,
    ) -> crate::interp::legacy::Progress {
        let execution = self.legacy_execution.as_mut().unwrap();
        // A bus handoff's retry owns only the iteration it interrupted
        // (decision-16): the host may have rewritten the string since, and
        // the drain at run entry cleared its notice. The next iteration is
        // fetched, as an unpaged retry's is.
        let retried = execution.instruction_retry.is_some();
        let state = paging_state(&mut execution.paging);
        // A snapshot without a proof gets one interpreted iteration, outside
        // the continuation loop. Dispatch resolves the next iteration afresh.
        if !state.holds(ir) {
            return self.execute_paged::<ROUTED, ORDER, false>(vm, ir, context, 1, ordinary);
        }
        let generation = state.tlb.borrow().generation;
        let mut steps = 0;
        loop {
            debug_assert!(
                self.legacy_execution
                    .as_ref()
                    .unwrap()
                    .paging
                    .as_ref()
                    .unwrap()
                    .holds(ir),
                "a REP continuation must retain its source proof"
            );
            let mut progress =
                self.execute_paged::<ROUTED, ORDER, false>(vm, ir, context, 1, ordinary);
            steps += progress.steps;
            let continuing = progress.outcome.as_ref().is_some_and(|result| {
                result.as_ref().is_ok_and(|o| {
                    !o.retired
                        && o.exit.is_none()
                        && !o.context_changed
                        && !o.translations_invalidated
                })
            });
            if continuing && self.cpu.mmio_retry_active {
                self.cpu.finish_mmio_retry(None);
            }
            let state = self
                .legacy_execution
                .as_ref()
                .unwrap()
                .paging
                .as_ref()
                .unwrap();
            if !continuing
                || retried
                || !state.holds(ir)
                || steps >= limit
                || self.exit_request.word.load(Ordering::Relaxed) != 0
                || state.tlb.borrow().generation != generation
            {
                progress.steps = steps;
                return progress;
            }
        }
    }

    #[cold]
    #[inline(never)]
    pub(super) fn execute_paged<const ROUTED: bool, const ORDER: u8, const BOUND: bool>(
        &mut self,
        vm: &Vm,
        ir: &Arc<IrBlock>,
        context: MachineContext,
        limit: u64,
        ordinary: bool,
    ) -> crate::interp::legacy::Progress {
        let execution = self.legacy_execution.as_mut().unwrap();
        let plan = (!ordinary).then(|| paging_state(&mut execution.paging).plan_for(ir));
        // A retained retry slice arrives as Protected; classify it here.
        if ordinary || (ordinary_context(context) && plan.unwrap().ordinary) {
            execution.rep_flags = None;
            let state = paging_state(&mut execution.paging);
            let (insns, transaction, tlb) = state.lanes_for(ir);
            let progress = crate::interp::legacy::paging::execute_flat32::<ROUTED, ORDER, BOUND>(
                ir,
                insns,
                &mut self.cpu,
                &vm.mem,
                &mut self.interp_scratch,
                limit,
                &self.exit_request.word,
                &mut execution.task_switch,
                transaction,
                tlb,
            );
            // A walk that reloaded a data segment and then stopped with an
            // exit reports no context change (`BlockPass::reloaded`): the
            // next resolve compares the paging stamp again (xj-to9.59).
            if progress.outcome.as_ref().is_some_and(|o| o.is_err()) {
                execution.paged_walk_failed(&self.cpu, self.legacy_model.unwrap());
            }
            return progress;
        }
        let plan = plan.unwrap();
        if limit > 1 && plan.string && optimization_enabled(STRING_RUN) {
            return self.execute_paged_string::<ROUTED, ORDER>(vm, ir, context, limit, ordinary);
        }
        let comparing = plan.comparing;
        if comparing {
            let continuing = execution.rep_flags.as_ref().is_some_and(|saved| {
                saved.same_instruction(ir)
                    && saved.matches(&self.cpu, self.legacy_model.unwrap(), self.retired)
            });
            if !continuing {
                execution.rep_flags = Some(Box::new(RepFlags {
                    ir: ir.clone(),
                    stamp: LegacyContextStamp::new(&self.cpu, self.legacy_model.unwrap()),
                    cursor: RepFlags::cursor(&self.cpu),
                    flags: self.cpu.flags,
                    system_flags: self.cpu.rflags_system,
                    origin: self.cpu.flags,
                    retired: self.retired,
                }));
            }
        } else {
            execution.rep_flags = None;
        }
        let state = paging_state(&mut execution.paging);
        let insn = state.lanes_for(ir).0[0];
        let v86 = context.regime == MachineRegime::Virtual8086;
        // Same-level far transfers of the ordinary classes skip the operand
        // transaction when their descriptor and frame are proved RAM.
        let fast = if v86 {
            crate::interp::legacy::paging::execute_far_fast::<ROUTED, ORDER, true>(
                ir,
                insn,
                &mut self.cpu,
                &vm.mem,
                context,
                &mut execution.task_switch,
                &state.transaction,
                &state.tlb,
            )
        } else if matches!(
            context.segment_class,
            crate::SegmentClass::Flat32 | crate::SegmentClass::Segmented
        ) {
            crate::interp::legacy::paging::execute_far_fast::<ROUTED, ORDER, false>(
                ir,
                insn,
                &mut self.cpu,
                &vm.mem,
                context,
                &mut execution.task_switch,
                &state.transaction,
                &state.tlb,
            )
        } else {
            None
        };
        let observed = fast.is_some();
        let result = if let Some(result) = fast {
            result.map(|outcome| (outcome, None))
        } else if v86 {
            crate::interp::legacy::paging::execute_retained::<ROUTED, ORDER, true, BOUND>(
                ir,
                insn,
                &mut self.cpu,
                &vm.mem,
                context,
                &mut execution.task_switch,
                &mut state.transaction,
                &state.tlb,
            )
        } else {
            execute_retained::<ROUTED, ORDER, BOUND>(
                ir,
                insn,
                &mut self.cpu,
                &vm.mem,
                context,
                &mut execution.task_switch,
                &mut state.transaction,
                &state.tlb,
            )
        };
        let outcome = result.map(|(outcome, input)| {
            state.port_input = input;
            if outcome.translations_invalidated {
                state.load_cr3();
                state.tlb.get_mut().segments.refresh(&self.cpu);
            } else if outcome.context_changed {
                if !observed {
                    state.tlb.get_mut().segments.refresh(&self.cpu);
                }
                // The dispatcher's `sync_class` follows.
                state.reconcile_translation(&self.cpu);
            }
            outcome
        });
        match &outcome {
            Ok(o) if !o.context_changed && !o.translations_invalidated => {}
            Ok(_) => execution.on(Event::Selection),
            Err(_) => execution.paged_walk_failed(&self.cpu, self.legacy_model.unwrap()),
        }
        if let Some(saved) = execution.rep_flags.as_mut() {
            let fault = outcome.as_ref().is_err_and(|exit| {
                matches!(exit, Exit::UnmappedMemory { .. })
                    || exit
                        .fault_metadata()
                        .is_some_and(|m| m.class() == crate::fault::FaultClass::Fault)
            });
            if fault {
                self.cpu.flags = saved.origin;
                execution.rep_flags = None;
            } else if outcome.as_ref().is_ok_and(|o| o.retired) || self.cpu.rip != ir.guest_start {
                execution.rep_flags = None;
            } else {
                saved.cursor = RepFlags::cursor(&self.cpu);
                saved.flags = self.cpu.flags;
                saved.system_flags = self.cpu.rflags_system;
            }
        }
        let retired = u64::from(outcome.as_ref().is_ok_and(|o| o.retired));
        crate::interp::legacy::Progress {
            steps: u64::from(outcome.is_ok()),
            retired,
            sti_shadow: self.sti_shadow,
            ss_shadow: self.ss_shadow,
            outcome: Some(outcome),
        }
    }

    /// Decision-32 §3: the rest of a paged ordinary block after a compiled
    /// unit deferred the instruction whose `InsnStart` is op `from`, on the
    /// walk `execute_paged` gives the whole block, entered at that boundary.
    #[cold]
    #[inline(never)]
    pub(super) fn execute_paged_from<const ROUTED: bool, const ORDER: u8, const BOUND: bool>(
        &mut self,
        vm: &Vm,
        ir: &Arc<IrBlock>,
        limit: u64,
        from: usize,
    ) -> crate::interp::legacy::Progress {
        let execution = self.legacy_execution.as_mut().unwrap();
        execution.rep_flags = None;
        let state = paging_state(&mut execution.paging);
        // P1's per-proof instruction table, as `execute_paged` takes it: a
        // compiled entry's block is held by its proof (E10), so its slot is
        // normally filled.
        let (insns, transaction, tlb) = state.lanes_for(ir);
        let progress = crate::interp::legacy::paging::execute_flat32_from::<ROUTED, ORDER, BOUND>(
            ir,
            insns,
            &mut self.cpu,
            &vm.mem,
            &mut self.interp_scratch,
            limit,
            &self.exit_request.word,
            &mut execution.task_switch,
            transaction,
            tlb,
            from,
        );
        if progress.outcome.as_ref().is_some_and(|o| o.is_err()) {
            execution.paged_walk_failed(&self.cpu, self.legacy_model.unwrap());
        }
        progress
    }

    #[cold]
    #[inline(never)]
    pub(super) fn finish_paged_port_input<const ROUTED: bool, const ORDER: u8>(
        &mut self,
        vm: &Vm,
    ) -> Result<(), Exit> {
        let state = self
            .legacy_execution
            .as_mut()
            .unwrap()
            .paging
            .get_or_insert_with(Default::default);
        crate::interp::legacy::paging::finish_port_input::<ROUTED, ORDER>(
            &mut self.cpu,
            &vm.mem,
            &mut state.port_input,
        )
    }

    /// Internal single-instruction fetch/execute entry for focused witnesses.
    /// Uses the same paged adapter as normal Machine dispatch.
    #[doc(hidden)]
    #[cold]
    #[inline(never)]
    #[cfg(feature = "test-hooks")]
    pub fn interpret_paged_for_test(&mut self, vm: &Vm) -> Result<(), Exit> {
        self.interpret_personality_for_test::<false>(vm)
    }

    /// Private V86 boundary for coherent images; public Machine entry stays gated.
    #[doc(hidden)]
    #[cold]
    #[inline(never)]
    #[cfg(feature = "test-hooks")]
    pub fn interpret_virtual8086_for_test(&mut self, vm: &Vm) -> Result<(), Exit> {
        self.interpret_personality_for_test::<true>(vm)
    }

    #[cfg(feature = "test-hooks")]
    fn interpret_personality_for_test<const V86: bool>(&mut self, vm: &Vm) -> Result<(), Exit> {
        let model = vm
            .cpu_model
            .filter(|m| {
                matches!(
                    m,
                    crate::CpuModel::I80386
                        | crate::CpuModel::I80486Dx
                        | crate::CpuModel::I80486DxCpuid
                )
            })
            .ok_or(Exit::UnsupportedSystemContext {
                addr: self.cpu.rip,
                operation: UnsupportedSystemOperation::LegacyEntryFacility,
            })?;
        if self.legacy_execution.is_none() {
            return Err(Exit::UnsupportedSystemContext {
                addr: self.cpu.rip,
                operation: UnsupportedSystemOperation::LegacyEntryFacility,
            });
        }
        self.cpu.machine_flags_mask = model.machine_flags_mask();
        let context = if V86 {
            crate::legacy::derive_virtual8086_context_for_test(model.legacy_model(), &self.cpu)
        } else {
            derive_legacy_context(model.legacy_model(), &self.cpu)
        }
        .map_err(|error| Exit::UnsupportedSystemContext {
            addr: self.cpu.rip,
            operation: UnsupportedSystemOperation::InvalidLegacyContext(error),
        })?;
        // This test entry remains the singleton Checked reference tier.
        let context = MachineContext {
            segment_class: crate::SegmentClass::Checked,
            ..context
        };
        if self.cpu.port_string_in.is_some() {
            if !context.paging_enabled {
                return crate::interp::legacy::finish_port_input::<false, 0>(
                    &mut self.cpu,
                    &vm.mem,
                    u32::MAX,
                );
            }
            let state = self
                .legacy_execution
                .as_mut()
                .unwrap()
                .paging
                .get_or_insert_with(Default::default);
            return crate::interp::legacy::paging::finish_port_input::<false, 0>(
                &mut self.cpu,
                &vm.mem,
                &mut state.port_input,
            );
        }
        let execution = self.legacy_execution.as_mut().unwrap();
        execution.forget_segment_classes();
        let state = execution.paging.get_or_insert_with(Default::default);
        let result = state.resolve(
            vm,
            &mut self.cpu,
            model.legacy_model(),
            context,
            execution.owner_id,
            &self.exit_request.word,
            false,
            None,
        );
        let ir = match result {
            Ok((ir, _)) => ir,
            Err(exit) => {
                publish_cr2(&mut self.cpu, &exit);
                if let Some(saved) = execution.rep_flags.take() {
                    self.cpu.flags = saved.origin;
                }
                return self.route_paged_exception(vm, context, exit);
            }
        };
        let comparing = ir.ops.iter().any(|op| {
            matches!(
                op,
                IrOp::Legacy(crate::legacy::LegacyOp::String {
                    kind: crate::ir::StrOp::Cmps | crate::ir::StrOp::Scas,
                    rep: crate::ir::RepKind::Repe | crate::ir::RepKind::Repne,
                    ..
                })
            )
        });
        if comparing {
            let continuing = execution.rep_flags.as_ref().is_some_and(|saved| {
                saved.same_instruction(&ir)
                    && saved.matches(&self.cpu, model.legacy_model(), self.retired)
            });
            if !continuing {
                execution.rep_flags = Some(Box::new(RepFlags {
                    ir: Arc::clone(&ir),
                    stamp: LegacyContextStamp::new(&self.cpu, model.legacy_model()),
                    cursor: RepFlags::cursor(&self.cpu),
                    flags: self.cpu.flags,
                    system_flags: self.cpu.rflags_system,
                    origin: self.cpu.flags,
                    retired: self.retired,
                }));
            }
        } else {
            execution.rep_flags = None;
        }
        let outcome = if context.paging_enabled {
            crate::interp::legacy::paging::execute_retained::<false, 0, V86, false>(
                &ir,
                state.lanes_for(&ir).0[0],
                &mut self.cpu,
                &vm.mem,
                context,
                &mut execution.task_switch,
                &mut state.transaction,
                &state.tlb,
            )
        } else {
            execute_for_test::<false, V86>(
                &ir,
                &mut self.cpu,
                &vm.mem,
                context,
                &mut execution.task_switch,
            )
        };
        if let Some(saved) = execution.rep_flags.as_mut() {
            let fault = outcome.as_ref().is_err_and(|exit| {
                matches!(exit, Exit::UnmappedMemory { .. })
                    || exit
                        .fault_metadata()
                        .is_some_and(|m| m.class() == crate::fault::FaultClass::Fault)
            });
            if fault {
                self.cpu.flags = saved.origin;
                execution.rep_flags = None;
            } else if outcome.as_ref().is_ok_and(|(o, _)| o.retired)
                || self.cpu.rip != ir.guest_start
            {
                execution.rep_flags = None;
            } else {
                saved.cursor = RepFlags::cursor(&self.cpu);
                saved.flags = self.cpu.flags;
                saved.system_flags = self.cpu.rflags_system;
            }
        }
        let (outcome, input) = match outcome {
            Ok(outcome) => outcome,
            Err(exit) => return self.route_paged_exception(vm, context, exit),
        };
        state.port_input = input;
        // 80386 PRM §5.2.5 p. 5-11; Intel486 PRM §5.3.5 p. 5-22:
        // loading CR3 flushes even when its value is unchanged.
        if outcome.translations_invalidated {
            state.load_cr3();
        } else if outcome.context_changed {
            // This reference entry runs as Checked (above).
            state.reconcile(
                vm,
                &self.cpu,
                model.legacy_model(),
                crate::SegmentClass::Checked,
                None,
            );
        }
        self.cpu.finish_mmio_retry(outcome.exit.as_ref());
        outcome.exit.map_or(Ok(()), Err)
    }

    #[cfg(feature = "test-hooks")]
    fn route_paged_exception(
        &mut self,
        vm: &Vm,
        mut context: MachineContext,
        exit: Exit,
    ) -> Result<(), Exit> {
        self.cpu.finish_mmio_retry(Some(&exit));
        if self.exception_delivery != crate::ExceptionDelivery::InGuest {
            return Err(exit);
        }
        let Some(source) = exception_source(&exit) else {
            return Err(exit);
        };
        if self
            .legacy_execution
            .as_ref()
            .unwrap()
            .task_switch
            .committed
        {
            context = crate::interp::legacy::tasks::fault_context(&self.cpu, context.generation);
        }
        let ip = exit
            .fault_metadata()
            .map_or(self.cpu.rip, |m| m.saved_rip()) as u32;
        self.deliver_legacy_event_impl::<false, 0, true>(
            vm,
            context,
            PendingEvent {
                irq_consumed: false,
                software: false,
                after_nmi: false,
                source,
                ip,
                cs: self.cpu.cs,
                origin: self.delivery_origin(self.cpu.cs, ip),
            },
        )
    }

    /// Override the defensive paged proof count limit with `blocks`, so a witness of
    /// the bound's sweep fits a small guest. Diagnostics only.
    #[doc(hidden)]
    #[cfg(feature = "test-hooks")]
    pub fn set_paged_proof_bound_for_test(&mut self, blocks: usize) {
        let execution = self
            .legacy_execution
            .get_or_insert_with(|| Box::new(super::Execution::new()));
        paging_state(&mut execution.paging).test_bound = Some(blocks);
    }

    /// Select complete dispatcher stamps and key the paged proofs of paged
    /// Segmented and Checked states (V86 among them) by the complete stamp,
    /// baking their data segments, as
    /// before xj-to9.104, instead of the live-segment identity: the
    /// reference machine of the identity's lockstep witnesses. Diagnostics
    /// only; set it before the first run.
    #[doc(hidden)]
    #[cfg(feature = "test-hooks")]
    pub fn set_complete_paged_identity_for_test(&mut self, complete: bool) {
        let execution = self
            .legacy_execution
            .get_or_insert_with(|| Box::new(super::Execution::new()));
        execution.recent.complete_paged_selection = complete;
        paging_state(&mut execution.paging).test_complete = complete;
    }

    /// The paged allocation charge now, its peak since the last call, and count.
    /// Diagnostics only.
    #[doc(hidden)]
    #[cfg(feature = "test-hooks")]
    pub fn take_paged_proof_bytes_for_test(&mut self) -> (usize, usize, usize) {
        self.legacy_execution
            .as_mut()
            .and_then(|e| e.paging.as_mut())
            .map_or((0, 0, 0), |s| {
                (
                    s.blocks.weight(),
                    s.blocks.take_peak_weight(),
                    s.blocks.len(),
                )
            })
    }

    /// Per retained proof: charged bytes, IR ops, IR capacity slack, block
    /// header, instruction table, other charged bytes, lift image, inline proof,
    /// page payload, Arc headers (IR, table, pages), and test-only source
    /// ranges. Other charged bytes include shared backing and allocation
    /// allowances. Test-only ranges are absent in production.
    /// Tables and IR shared with lane slots, links and compiled requests are
    /// counted once here. LiveFields is VM-wide, not a per-proof allocation.
    #[doc(hidden)]
    #[cfg(feature = "test-hooks")]
    pub fn paged_proof_storage_for_test(&self) -> Vec<[usize; 11]> {
        let Some(state) = self
            .legacy_execution
            .as_ref()
            .and_then(|e| e.paging.as_ref())
        else {
            return Vec::new();
        };
        state
            .blocks
            .storage()
            .map(|(p, charged, image, diagnostic_sources, _)| {
                let ops = p.ir.ops.len() * std::mem::size_of::<IrOp>();
                let slack = (p.ir.ops.capacity() - p.ir.ops.len()) * std::mem::size_of::<IrOp>();
                let header = std::mem::size_of::<IrBlock>();
                let lanes = p.lanes.as_ref().map_or(0, |l| std::mem::size_of_val(&**l));
                [
                    charged,
                    ops,
                    slack,
                    header,
                    lanes,
                    charged - ops - slack - header - lanes - image,
                    image,
                    std::mem::size_of::<Proof>(),
                    std::mem::size_of_val(&*p.pages),
                    (2 + usize::from(p.lanes.is_some())) * 2 * std::mem::size_of::<usize>(),
                    diagnostic_sources,
                ]
            })
            .collect()
    }

    /// Allocation bases and requested sizes for the ops and IR/table/page Arcs.
    /// Valid only while this vCPU's proofs remain resident. Diagnostics only.
    #[doc(hidden)]
    #[cfg(feature = "test-hooks")]
    pub fn paged_proof_allocations_for_test(&self) -> Vec<[(usize, usize); 4]> {
        let Some(state) = self
            .legacy_execution
            .as_ref()
            .and_then(|e| e.paging.as_ref())
        else {
            return Vec::new();
        };
        let header = 2 * std::mem::size_of::<usize>();
        state
            .blocks
            .storage()
            .map(|(p, ..)| {
                [
                    (
                        p.ir.ops.as_ptr() as usize,
                        p.ir.ops.capacity() * std::mem::size_of::<IrOp>(),
                    ),
                    (
                        Arc::as_ptr(&p.ir) as usize - header,
                        std::mem::size_of::<IrBlock>() + header,
                    ),
                    p.lanes.as_ref().map_or((0, 0), |l| {
                        (
                            l.as_ptr() as usize - header,
                            std::mem::size_of_val(&**l) + header,
                        )
                    }),
                    (
                        p.pages.as_ptr() as usize - header,
                        std::mem::size_of_val(&*p.pages) + header,
                    ),
                ]
            })
            .collect()
    }

    /// Interior pointers into each proof's registration and map-entry allocations.
    /// A counting allocator can identify their owning allocation. Diagnostics only.
    #[doc(hidden)]
    #[cfg(feature = "test-hooks")]
    pub fn paged_proof_owners_for_test(&self) -> Vec<[usize; 2]> {
        self.legacy_execution
            .as_ref()
            .and_then(|e| e.paging.as_ref())
            .map_or_else(Vec::new, |s| {
                s.blocks
                    .storage()
                    .map(|(p, ..)| {
                        [
                            p._registration.allocation_for_test(),
                            p as *const Proof as usize,
                        ]
                    })
                    .collect()
            })
    }

    /// Charges for ops, block/table/page Arcs, registrations, images,
    /// diagnostic sources and amortized pooled backing, in that order.
    #[doc(hidden)]
    #[cfg(feature = "test-hooks")]
    pub fn paged_proof_charges_for_test(&self) -> Vec<[usize; 8]> {
        let Some(s) = self
            .legacy_execution
            .as_ref()
            .and_then(|e| e.paging.as_ref())
        else {
            return Vec::new();
        };
        s.blocks
            .storage()
            .map(|(p, charged, _, sources, owned)| {
                let image = s.blocks.stored_image(Arc::as_ptr(&p.ir) as usize);
                let mut parts = allocation_weights(
                    &p.ir,
                    p.lanes.as_deref(),
                    p.pages.len(),
                    &p._registration,
                    image,
                    sources / 16,
                );
                parts[0] = owned - parts[1..].iter().sum::<usize>();
                let mut row = [0; 8];
                row[..7].copy_from_slice(&parts);
                row[7] = charged - parts.into_iter().sum::<usize>();
                row
            })
            .collect()
    }

    /// Interior pointers into pooled index backing. Diagnostics only.
    #[doc(hidden)]
    #[cfg(feature = "test-hooks")]
    pub fn paged_proof_index_allocations_for_test(&self) -> Vec<usize> {
        self.legacy_execution
            .as_ref()
            .and_then(|e| e.paging.as_ref())
            .map_or_else(Vec::new, |s| s.blocks.index_allocations())
    }

    /// The bytes the paged proof map's source index holds now
    /// (`ProofMap::index_bytes`). Diagnostics only.
    #[doc(hidden)]
    #[cfg(feature = "test-hooks")]
    pub fn paged_proof_index_bytes_for_test(&self) -> usize {
        self.legacy_execution
            .as_ref()
            .and_then(|e| e.paging.as_ref())
            .map_or(0, |s| s.blocks.index_bytes())
    }

    /// Pooled table/slab layout: len, capacity, buckets, entry bytes, request, charge.
    #[doc(hidden)]
    #[cfg(feature = "test-hooks")]
    pub fn paged_proof_backing_for_test(&self) -> Vec<(&'static str, [usize; 6])> {
        self.legacy_execution
            .as_ref()
            .and_then(|e| e.paging.as_ref())
            .map_or_else(Vec::new, |s| s.blocks.backing_layout())
    }

    /// Internal proof diagnostics: translation generation, retained blocks, lifts.
    #[doc(hidden)]
    #[cfg(feature = "test-hooks")]
    pub fn paging_cache_for_test(&self) -> (u64, usize, u64) {
        self.legacy_execution
            .as_ref()
            .and_then(|e| e.paging.as_ref())
            .map_or((0, 0, 0), |s| (s.generation.get(), s.blocks.len(), s.lifts))
    }

    /// Deliver `event` to the converted invalidation owners alone (the
    /// paging TLB and the code lifetime of this vCPU's compiled runs,
    /// `vm::invalidation`), not to the state around them: for a witness that
    /// cannot produce the event's real source.
    #[doc(hidden)]
    #[cfg(feature = "test-hooks")]
    pub fn deliver_event_for_test(&mut self, event: Event) {
        if let Some(execution) = self.legacy_execution.as_mut() {
            execution.deliver_for_test(event);
        }
    }

    /// At the next successor-link consultation of `rip` in a run, mark the
    /// invalidation counts (`invalidation::reached_at_mark_for_test`) and
    /// deliver `event`, if any, as `Vm::deliver_event_for_test` with the
    /// bytes `[lo, hi)` and `Self::deliver_event_for_test` do: an event
    /// inside a run, between two blocks a link may join.
    #[doc(hidden)]
    #[cfg(feature = "test-hooks")]
    pub fn event_at_for_test(&mut self, rip: u64, event: Option<Event>, lo: u64, hi: u64) {
        crate::vm::invalidation::mark(false);
        self.legacy_execution.as_mut().unwrap().event_at = Some((rip, event, lo, hi));
    }

    /// Internal TLB contents: slot, page, frame, PTE, rights, fetched.
    #[doc(hidden)]
    #[cfg(feature = "test-hooks")]
    pub fn paging_tlb_for_test(&self) -> Vec<(usize, u32, u32, u32, u32, bool)> {
        self.legacy_execution
            .as_ref()
            .and_then(|e| e.paging.as_ref())
            .map_or_else(Vec::new, |s| s.tlb.borrow().entries_for_test())
    }

    /// Inject a physical write after fetch and before source registration.
    #[doc(hidden)]
    #[cfg(feature = "test-hooks")]
    pub fn paging_publication_hook_for_test(&mut self, hook: fn(&Vm)) {
        self.legacy_execution
            .as_mut()
            .unwrap()
            .paging
            .get_or_insert_with(Default::default)
            .before_publication = Some(hook);
    }
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn execute_retained<const ROUTED: bool, const ORDER: u8, const BOUND: bool>(
    ir: &IrBlock,
    insn: Insn,
    cpu: &mut CpuState,
    memory: &Memory,
    context: MachineContext,
    task_switch: &mut crate::interp::legacy::tasks::SwitchState,
    retry: &mut Option<crate::interp::legacy::paging::Transaction>,
    tlb: &std::cell::RefCell<crate::interp::legacy::paging::Tlb>,
) -> Result<
    (
        crate::interp::legacy::Outcome,
        Option<crate::interp::legacy::paging::PortPlan>,
    ),
    Exit,
> {
    crate::interp::legacy::paging::execute_retained::<ROUTED, ORDER, false, BOUND>(
        ir,
        insn,
        cpu,
        memory,
        context,
        task_switch,
        retry,
        tlb,
    )
}

#[cfg(test)]
impl Vcpu {
    /// Paged resolves that compared no stamp (xj-to9.59).
    pub(in crate::vm) fn paging_skips_for_test(&self) -> u64 {
        self.legacy_execution
            .as_ref()
            .and_then(|e| e.paging.as_ref())
            .map_or(0, |s| s.skips)
    }
}

impl Execution {
    /// A path that writes class inputs outside the incremental loads, or
    /// that may have written some and failed: `SegmentClasses` lists them.
    /// The next reselection seeds the bits from the live state. The selected
    /// paged identity, if still selected, is compared with it whole.
    #[cold]
    #[inline(never)]
    pub(super) fn forget_segment_classes(&mut self) {
        if let Some(state) = self.paging.as_mut() {
            state.tlb.get_mut().segments.invalidate();
        }
    }

    /// As `forget_segment_classes`, where the selected identity is no paged
    /// one or leaves the recent slots: the next class is derived.
    #[cold]
    #[inline(never)]
    pub(super) fn forget_paged_selection(&mut self) {
        self.recent.paged_current = None;
        self.forget_segment_classes();
    }

    /// A paged walk or event delivery ended in an exit. Segment loads it
    /// completed first were observed but not reselected: the state the
    /// selection stands for may come back (a restore), or this one be run
    /// on, so neither the bits nor a validated context of another state
    /// outlives it. The paging identity compares its stamp again.
    #[cold]
    #[inline(never)]
    pub(super) fn paged_walk_failed(&mut self, cpu: &CpuState, model: LegacyCpuModel) {
        self.on(Event::Selection);
        self.forget_segment_classes();
        if self.validated_context(cpu, model).is_none() {
            self.validated = None;
        }
    }

    /// Selection uses the same live inputs as the paged proofs. The reference
    /// hook keeps complete dispatcher selections as well as complete proofs.
    pub(super) fn live_selection(&self, cpu: &CpuState, class: crate::SegmentClass) -> bool {
        #[cfg(any(test, feature = "test-hooks"))]
        if self.recent.complete_paged_selection {
            return false;
        }
        cpu.legacy.cr0 & (1 << 31) != 0
            && (class == crate::SegmentClass::Flat32
                || LegacyContextStamp::live_segments(cpu, class))
    }

    /// Called only after rederiving the live class. Retention advances the
    /// observation stamps without changing the identity, recent slot or links.
    pub(super) fn retain_paged_selection(
        &mut self,
        cpu: &CpuState,
        model: LegacyCpuModel,
        class: crate::SegmentClass,
    ) -> Option<MachineContext> {
        if !self.live_selection(cpu, class)
            || !self.stamp.as_ref().is_some_and(|s| {
                (class == crate::SegmentClass::Flat32
                    || s.state.segments[0].base == cpu.legacy.segments[0].base)
                    && s.is_paged_identity(
                        cpu,
                        model,
                        class,
                        LegacyContextStamp::live_segments(cpu, class),
                    )
            })
        {
            return None;
        }
        self.advance_retained_selection()
    }

    pub(super) fn reselect_paged_recent(
        &mut self,
        cpu: &CpuState,
        model: LegacyCpuModel,
        class: crate::SegmentClass,
    ) -> Option<MachineContext> {
        if !self.live_selection(cpu, class) {
            return None;
        }
        let live = LegacyContextStamp::live_segments(cpu, class);
        let slot = self.recent.slots.iter().position(|r| {
            r.as_ref().is_some_and(|r| {
                r.context.is_some()
                    && r.stamp.state.segments[0].base == cpu.legacy.segments[0].base
                    && r.stamp.is_paged_identity(cpu, model, class, live)
            })
        })?;
        let context = self.recent.slots[slot].as_ref()?.context?;
        if !self.resync_recent(slot, true) {
            return None;
        }
        self.context_dirty();
        self.checked_reduced = false;
        self.recent.paged_current = Some(slot);
        self.recent.complete = Some((self.recent.selection, self.context_id));
        debug_assert_eq!(derive_legacy_context(model, cpu), Ok(context));
        Some(context)
    }

    #[inline(always)]
    pub(super) fn advance_retained_selection(&mut self) -> Option<MachineContext> {
        let slot = self.recent.paged_current?;
        let next = self.context_epoch.checked_add(1)?;
        let entry = self.recent.slots[slot].as_mut()?;
        debug_assert_eq!(entry.id, self.context_id);
        let context = entry.context?;
        entry.epoch = next;
        self.context_dirty();
        self.context_epoch = next;
        self.recent.complete = Some((self.recent.selection, self.context_id));
        #[cfg(feature = "test-hooks")]
        {
            self.recent.skipped_selections += 1;
        }
        Some(context)
    }

    /// A completed compiled data load changes only DS/ES/FS/GS. A fresh
    /// matching class therefore preserves every live-segment identity input;
    /// Flat32 additionally names the data caches' D/B bits and compares them.
    #[inline(always)]
    pub(super) fn retain_paged_load(&mut self, cpu: &CpuState, context: MachineContext) -> bool {
        let class = context.segment_class;
        if !matches!(
            class,
            crate::SegmentClass::Segmented | crate::SegmentClass::Flat32
        ) && context.regime != MachineRegime::Virtual8086
        {
            return false;
        }
        // V86 inline loads install fixed caches (80386 PRM §15.1.2),
        // preserving the class and every live-segment identity input.
        // This is the completed DS/ES/FS/GS boundary of the selected unit.
        // Equal contribution bits also preserve the Flat32 D/B key inputs.
        debug_assert_eq!(
            self.recent
                .paged_current
                .and_then(|slot| self.recent.slots[slot].as_ref().and_then(|r| r.context)),
            Some(context)
        );
        debug_assert!(self.stamp.as_ref().is_some_and(|s| {
            s.is_paged_identity(
                cpu,
                self.stamp.as_ref().unwrap().model,
                class,
                LegacyContextStamp::live_segments(cpu, class),
            )
        }));
        self.advance_retained_selection().is_some()
    }

    #[inline(always)]
    pub(super) fn sync_for_context(
        &mut self,
        cpu: &CpuState,
        model: LegacyCpuModel,
        force: bool,
        context: MachineContext,
    ) {
        if context.paging_enabled {
            paging_state(&mut self.paging)
                .tlb
                .get_mut()
                .segments
                .refresh(cpu);
            self.sync_paged_class(cpu, model, force, context);
        } else {
            self.forget_paged_selection();
            self.sync_class(cpu, model, force, context.segment_class);
        }
    }

    #[inline(never)]
    pub(super) fn sync_paged_class(
        &mut self,
        cpu: &CpuState,
        model: LegacyCpuModel,
        force: bool,
        context: MachineContext,
    ) {
        let class = context.segment_class;
        self.context_dirty();
        if self.live_selection(cpu, class) {
            self.select_paged_reduced(cpu, model, force, class);
            self.checked_reduced = false;
            self.recent.complete = Some((self.recent.selection, self.context_id));
        } else {
            self.select_complete(cpu, model, force, class);
            self.checked_reduced = false;
            self.recent.complete = Some((self.recent.selection, self.context_id));
        }
        self.recent.paged_current = self
            .recent
            .slots
            .iter()
            .position(|r| r.as_ref().is_some_and(|r| r.id == self.context_id));
        if let Some(slot) = self.recent.paged_current {
            self.recent.slots[slot].as_mut().unwrap().context =
                self.task_switch.context().is_none().then_some(context);
        }
        let state = paging_state(&mut self.paging);
        if !state.tlb.get_mut().segments.valid() {
            state.tlb.get_mut().segments.seed(cpu);
        }
        debug_assert!(state.tlb.get_mut().segments.describes(cpu));
        self.recent.paged_bits = state.tlb.get_mut().segments.bits();
    }

    pub(super) fn select_paged_reduced(
        &mut self,
        cpu: &CpuState,
        model: LegacyCpuModel,
        force: bool,
        class: crate::SegmentClass,
    ) {
        // A reduced identity is compared with the recent ones before it
        // is built (`is_reduced_identity`): a hit takes the recent path
        // without building the stamp.
        let live = self.live_selection(cpu, class) && LegacyContextStamp::live_segments(cpu, class);
        if let Some(slot) = self.recent.slots.iter().position(|r| {
            r.as_ref()
                .is_some_and(|r| r.stamp.is_paged_identity(cpu, model, class, live))
        }) {
            if self.resync_recent(slot, force) {
                return;
            }
        }
        let stamp = if live {
            LegacyContextStamp::live_identity(cpu, model, class)
        } else {
            LegacyContextStamp::reduced_identity(cpu, model, class)
        };
        let same = self.stamp == Some(stamp);
        #[cfg(feature = "test-hooks")]
        if !same {
            diag::note_context(diag::ContextNote::Switch);
        }
        if force || !same {
            self.advance_epoch();
            self.context_id = if let Some(slot) = self
                .recent
                .slots
                .iter()
                .position(|r| r.as_ref().is_some_and(|r| r.stamp == stamp))
            {
                self.use_recent(slot)
            } else {
                self.enter_context(stamp, 0)
            };
            self.stamp = Some(stamp);
            self.recent.quick = 0;
        }
    }
}

impl Vcpu {
    /// Decision-34 §5: equality with the selected identity proves that a
    /// completed reload left the context and every baked proof unchanged.
    /// This compares the dispatcher's stamp, never the compiled unit key,
    /// which deliberately omits data caches and SS. Paged classes are derived
    /// again before comparing; unpaged Checked takes full reselection.
    #[inline(never)]
    pub(super) fn unchanged_paged_load_context(&mut self, context: MachineContext) -> bool {
        let execution = self.legacy_execution.as_mut().unwrap();
        #[cfg(any(test, feature = "test-hooks"))]
        if execution.recent.complete_paged_selection {
            return false;
        }
        // A compiled unit is entered with no task continuation open.
        debug_assert!(execution.task_switch.context().is_none());
        let Some(state) = execution.paging.as_mut() else {
            return false;
        };
        if !state
            .tlb
            .get_mut()
            .segments
            .matches(execution.recent.paged_bits)
        {
            return false;
        }
        debug_assert!(state.tlb.get_mut().segments.describes(&self.cpu));
        debug_assert_eq!(
            derive_legacy_context(self.legacy_model.unwrap(), &self.cpu),
            Ok(context)
        );
        let identity = state.context_id;
        if execution.retain_paged_load(&self.cpu, context) {
            execution
                .links
                .retained_paged_load(&self.cpu, identity, execution.recent.selection);
            return true;
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unpublished_rep_snapshot_ends_after_one_iteration() {
        let mut vm = crate::with_barrier_success(|| Vm::new(crate::VmConfig::flat(0x8000)));
        vm.set_cpu_model(crate::CpuModel::I80486Dx);
        vm.map(0, 0x8000, crate::Prot::RWX, crate::RegionKind::Ram)
            .unwrap();
        vm.write_bytes(0x2000, &0x3007u32.to_le_bytes()).unwrap();
        for page in [4u32, 5] {
            vm.write_bytes(
                0x3000 + u64::from(page * 4),
                &((page << 12) | 7).to_le_bytes(),
            )
            .unwrap();
        }
        // SDM Vol 2B §4.3 REP: each completed STOSB iteration decrements ECX.
        vm.write_bytes(0x4000, b"\xf3\xaa").unwrap();
        let mut cpu = vm.new_vcpu();
        cpu.cpu.rip = 0x4000;
        cpu.cpu.legacy.cr0 = 0x80000001;
        cpu.cpu.legacy.cr3 = 0x2000;
        for (i, cache) in cpu.cpu.legacy.segments[..4].iter_mut().enumerate() {
            cache.base = 0;
            cache.limit = u32::MAX;
            cache.attributes = if i == 0 { 0x409b } else { 0x4093 };
        }
        cpu.cpu.legacy.segments[crate::legacy::SegmentId::Ds as usize].limit = 0xffff;
        cpu.cpu.gpr[crate::Reg::Rcx as usize] = 4;
        cpu.cpu.gpr[crate::Reg::Rdi as usize] = 0x5000;
        cpu.cpu.gpr[crate::Reg::Rax as usize] = 0x5a;
        let context =
            derive_legacy_context(crate::CpuModel::I80486Dx.legacy_model(), &cpu.cpu).unwrap();
        crate::with_barrier_flush_failure(|| {
            let (ir, _) = cpu.resolve_paged(&vm, context).unwrap();
            assert!(vm.memory_stats().source_barrier_failures > 0);
            assert!(!cpu
                .legacy_execution
                .as_ref()
                .unwrap()
                .paging
                .as_ref()
                .unwrap()
                .holds(&ir));
            let progress = cpu.execute_paged::<false, 0, false>(&vm, &ir, context, 4, false);
            assert_eq!(
                progress.steps, 1,
                "an unpublished snapshot serves only its first iteration"
            );
            assert_eq!(cpu.cpu.gpr[crate::Reg::Rcx as usize], 3);
            let mut stored = [0; 4];
            vm.mem.read_bytes(0x5000, &mut stored).unwrap();
            assert_eq!(stored, [0x5a, 0, 0, 0]);
            // Dispatch must resolve the following iteration from the current source.
            vm.write_bytes(0x4000, b"\x90\xf4").unwrap();
            let (next, _) = cpu.resolve_paged(&vm, context).unwrap();
            assert!(!Arc::ptr_eq(&ir, &next));
            assert!(!next
                .ops
                .iter()
                .any(|op| matches!(op, IrOp::Legacy(crate::legacy::LegacyOp::String { .. }))));
        });
    }

    // xj-to9.59: a paged USE16 ring-0 loop whose every iteration writes each
    // class of stamped field from inside a block walk: data-segment loads
    // with two descriptors, LIDT and LGDT with two tables each, INT n and
    // IRET through a 286 interrupt gate, LLDT with two LDTs, a far CALL into
    // a second code segment and RETF, MOV CR0 toggling TS, POPF toggling
    // IOPL, and a #DE delivered between walks; an STI window takes a queued
    // IRQ between walks. LTR runs once. Every following resolve finds the
    // selection serial advanced or the stamp unchanged (the reconcile
    // assertion): a writer that left the serial still fails it.
    fn paged_writers(model: crate::CpuModel) -> (Vm, Vcpu) {
        let mut vm = Vm::new(crate::VmConfig::flat(0x20000));
        vm.set_cpu_model(model);
        vm.set_exception_delivery(crate::ExceptionDelivery::InGuest);
        vm.map(0, 0x20000, crate::Prot::RWX, crate::RegionKind::Ram)
            .unwrap();
        vm.write_bytes(0x1000, &0x2007u32.to_le_bytes()).unwrap();
        for page in 0..32u32 {
            vm.write_bytes(
                0x2000 + u64::from(page * 4),
                &((page << 12) | 7).to_le_bytes(),
            )
            .unwrap();
        }
        let descriptor = |base: u32, limit: u16, access: u8| -> [u8; 8] {
            let [l0, l1] = limit.to_le_bytes();
            let [b0, b1, b2, b3] = base.to_le_bytes();
            [l0, l1, b0, b1, b2, access, 0, b3]
        };
        let gdt = [
            [0; 8],
            descriptor(0, 0xffff, 0x9b),      // 08h: code
            descriptor(0x6000, 0xffff, 0x93), // 10h: data A
            descriptor(0x7000, 0xffff, 0x93), // 18h: data B
            descriptor(0, 0xffff, 0x9b),      // 20h: second code segment
            descriptor(0x5400, 7, 0x82),      // 28h: LDT A
            descriptor(0x5408, 7, 0x82),      // 30h: LDT B
            descriptor(0, 0xffff, 0x93),      // 38h: stack
            descriptor(0x5600, 0x2b, 0x81),   // 40h: 286 TSS
        ]
        .concat();
        vm.write_bytes(0x5000, &gdt).unwrap();
        vm.write_bytes(0x5200, &gdt).unwrap();
        // 286 interrupt gates to 20h: #DE at 4820h, 40h at 4810h, 41h at 4830h.
        for idt in [0x5800u64, 0x5c00] {
            for (vector, ip) in [(0u64, 0x4820u16), (0x40, 0x4810), (0x41, 0x4830)] {
                let [i0, i1] = ip.to_le_bytes();
                vm.write_bytes(idt + vector * 8, &[i0, i1, 0x20, 0, 0, 0x86, 0, 0])
                    .unwrap();
            }
        }
        // LIDT and LGDT operands, DS-relative to data A.
        vm.write_bytes(
            0x6100,
            &[
                0xff, 3, 0, 0x58, 0, 0, 0xff, 3, 0, 0x5c, 0, 0, 0x47, 0, 0, 0x50, 0, 0, 0x47, 0, 0,
                0x52, 0, 0,
            ],
        )
        .unwrap();
        #[rustfmt::skip]
        let code: &[u8] = &[
            0xb8, 0x40, 0x00,             // 4000: mov ax,40h
            0x0f, 0x00, 0xd8,             //       ltr ax
            0xb8, 0x10, 0x00,             // 4006: mov ax,10h
            0x8e, 0xd8,                   //       mov ds,ax
            0xff, 0x06, 0x10, 0x00,       //       inc word [10h]
            0x0f, 0x01, 0x1e, 0x00, 0x01, //       lidt [100h]
            0x0f, 0x01, 0x16, 0x0c, 0x01, //       lgdt [10ch]
            0xcd, 0x40,                   //       int 40h
            0x0f, 0x01, 0x1e, 0x06, 0x01, //       lidt [106h]
            0x0f, 0x01, 0x16, 0x12, 0x01, //       lgdt [112h]
            0xb8, 0x28, 0x00,             //       mov ax,28h
            0x0f, 0x00, 0xd0,             //       lldt ax
            0xb8, 0x18, 0x00,             //       mov ax,18h
            0x8e, 0xd8,                   //       mov ds,ax
            0xff, 0x06, 0x10, 0x00,       //       inc word [10h]
            0x9a, 0x00, 0x48, 0x20, 0x00, //       call 20h:4800h
            0xb8, 0x30, 0x00,             //       mov ax,30h
            0x0f, 0x00, 0xd0,             //       lldt ax
            0x0f, 0x20, 0xc0,             //       mov eax,cr0
            0x66, 0x35, 0x08, 0, 0, 0,    //       xor eax,8 (TS)
            0x0f, 0x22, 0xc0,             //       mov cr0,eax
            0x9c, 0x58,                   //       pushf; pop ax
            0x35, 0x00, 0x10,             //       xor ax,1000h (IOPL)
            0x50, 0x9d,                   //       push ax; popf
            0xb3, 0x00,                   //       mov bl,0
            0xb8, 0x07, 0x00,             //       mov ax,7
            0xf6, 0xf3,                   //       div bl (#DE once)
            0xfb, 0x90, 0xfa,             //       sti; nop; cli
            0x49,                         //       dec cx
            0x75, 0xa7,                   //       jnz 4006h
            0xf4,                         //       hlt
        ];
        vm.write_bytes(0x4000, code).unwrap();
        vm.write_bytes(0x4800, &[0x46, 0xcb]).unwrap(); // inc si; retf
        vm.write_bytes(0x4810, &[0x47, 0xcf]).unwrap(); // inc di; iret
        vm.write_bytes(0x4820, &[0x45, 0xb3, 0x01, 0xcf]).unwrap(); // inc bp; mov bl,1; iret
        vm.write_bytes(0x4830, &[0x42, 0xcf]).unwrap(); // inc dx; iret
        let mut cpu = vm.new_vcpu();
        let cache = |base: u32, attributes: u16| crate::SegmentCache {
            base,
            limit: 0xffff,
            attributes,
            ..Default::default()
        };
        let l = &mut cpu.cpu.legacy;
        l.cr0 = 0x8000_0001;
        l.cr3 = 0x1000;
        l.cpl = 0;
        l.segments = [
            cache(0, 0x9b),
            cache(0x6000, 0x93),
            cache(0x6000, 0x93),
            cache(0, 0x93),
            crate::SegmentCache {
                unusable: 1,
                ..Default::default()
            },
            crate::SegmentCache {
                unusable: 1,
                ..Default::default()
            },
        ];
        l.gdtr = crate::legacy::TableRegister {
            base: 0x5000,
            limit: 0x47,
            reserved: 0,
        };
        l.idtr = crate::legacy::TableRegister {
            base: 0x5800,
            limit: 0x3ff,
            reserved: 0,
        };
        [
            cpu.cpu.cs, cpu.cpu.ds, cpu.cpu.es, cpu.cpu.ss, cpu.cpu.fs, cpu.cpu.gs,
        ] = [8, 0x10, 0x10, 0x38, 0, 0];
        cpu.cpu.rip = 0x4000;
        cpu.cpu.gpr[4] = 0x9000;
        cpu.cpu.flags.if_ = false;
        cpu.set_a20_enabled(true);
        (vm, cpu)
    }

    #[test]
    fn v86_flag_splits_leave_interpreter_only_ir_byte_equal() {
        use crate::legacy::SegmentCache;
        for model in [crate::CpuModel::I80386, crate::CpuModel::I80486Dx] {
            for sensitive in [
                &[0xfa][..],
                &[0xfb],
                &[0x9c],
                &[0x9d],
                &[0x66, 0x9c],
                &[0x66, 0x9d],
            ] {
                for compiling in [false, true] {
                    let (mut vm, mut cpu) = paged_writers(model);
                    vm.set_machine_jit_for_test(if compiling {
                        super::super::MachineJitMode::Forced
                    } else {
                        super::super::MachineJitMode::Off
                    });
                    cpu.cpu = crate::CpuState::legacy_real_entry([0x400, 0, 0, 0x800, 0, 0]);
                    for (i, cache) in cpu.cpu.legacy.segments.iter_mut().enumerate() {
                        *cache = SegmentCache {
                            base: if i == 0 {
                                0x4000
                            } else if i == 3 {
                                0x8000
                            } else {
                                0
                            },
                            limit: 0xffff,
                            attributes: if i == 0 { 0x9b } else { 0x93 },
                            ..Default::default()
                        };
                    }
                    cpu.cpu.legacy.cr0 = 0x80000001;
                    cpu.cpu.legacy.cr3 = 0x1000;
                    cpu.cpu.legacy.cpl = 3;
                    cpu.cpu.rflags_system = (1 << 17) | 0x3000;
                    cpu.cpu.gpr[4] = 0x800;
                    let mut code = vec![0x40];
                    code.extend_from_slice(sensitive);
                    code.extend_from_slice(&[0x43, 0xeb, 0]);
                    vm.write_bytes(0x4000, &code).unwrap();
                    let context = derive_legacy_context(model.legacy_model(), &cpu.cpu).unwrap();
                    let mut state = State::default();
                    let exit = AtomicU64::new(0);
                    let (ir, ordinary) = state
                        .resolve(
                            &vm,
                            &mut cpu.cpu,
                            model.legacy_model(),
                            context,
                            1,
                            &exit,
                            true,
                            None,
                        )
                        .unwrap();
                    assert!(ordinary);
                    if compiling {
                        assert_eq!((ir.icount, ir.guest_len), (1, 1));
                        cpu.cpu.rip = 1;
                        let (single, ordinary) = state
                            .resolve(
                                &vm,
                                &mut cpu.cpu,
                                model.legacy_model(),
                                context,
                                1,
                                &exit,
                                true,
                                None,
                            )
                            .unwrap();
                        assert_eq!(
                            (single.icount, single.guest_len as usize),
                            (1, sensitive.len())
                        );
                        assert!(!ordinary, "a V86 flag singleton uses the protected walk");
                    } else {
                        assert_eq!((ir.icount, ir.guest_len as usize), (4, code.len()));
                        let mut expected = Vec::new();
                        for ip in [0, 1, 1 + sensitive.len(), 2 + sensitive.len()] {
                            cpu.cpu.rip = ip as u64;
                            let single = state
                                .resolve(
                                    &vm,
                                    &mut cpu.cpu,
                                    model.legacy_model(),
                                    context,
                                    1,
                                    &exit,
                                    false,
                                    None,
                                )
                                .unwrap()
                                .0;
                            assert_eq!(single.icount, 1);
                            expected.extend_from_slice(&single.ops);
                        }
                        assert_eq!(
                            format!("{:?}", ir.ops).as_bytes(),
                            format!("{expected:?}").as_bytes()
                        );
                    }
                }
            }
        }
    }

    // The counters the loop keeps: data A and B, SI (far calls), DI (INT
    // 40h), BP (#DE), DX (IRQ 41h), CX (iterations left).
    fn writer_counts(vm: &Vm, cpu: &Vcpu) -> [u64; 6] {
        let word = |at| {
            let mut w = [0; 2];
            vm.read_bytes(at, &mut w).unwrap();
            u64::from(u16::from_le_bytes(w))
        };
        [
            word(0x6010),
            word(0x7010),
            cpu.reg(Reg::Rsi) & 0xffff,
            cpu.reg(Reg::Rdi) & 0xffff,
            cpu.reg(Reg::Rbp) & 0xffff,
            cpu.reg(Reg::Rdx) & 0xffff,
        ]
    }

    fn paging_skips(cpu: &Vcpu) -> u64 {
        cpu.paging_skips_for_test()
    }

    #[test]
    fn every_writer_of_a_stamped_field_advances_the_selection() {
        for model in [crate::CpuModel::I80386, crate::CpuModel::I80486Dx] {
            let (vm, mut cpu) = paged_writers(model);
            cpu.set_reg(Reg::Rcx, 40);
            let options = crate::StepOptions::default();
            // A run takes the IRQ queued before it in its first STI window.
            let mut runs = 0;
            loop {
                cpu.inject_irq(0x41);
                runs += 1;
                let run = cpu.run_steps(&vm, 400, options).unwrap();
                if matches!(run.stop(), crate::StepStop::Exit(Exit::Hlt)) {
                    break;
                }
                assert!(runs < 100, "{model:?}: {:?}", run.stop());
            }
            assert_eq!(cpu.reg(Reg::Rcx) & 0xffff, 0, "{model:?}");
            let counts = writer_counts(&vm, &cpu);
            assert_eq!(counts[..5], [40; 5], "{model:?}");
            assert!((1..=runs).contains(&counts[5]), "{model:?}: {counts:?}");
            // An even count of toggles leaves TS and IOPL as they were.
            assert_eq!(cpu.cpu.legacy.cr0 & 8, 0);
            assert_eq!(cpu.cpu.rflags_system & 0x3000, 0);
            assert!(
                paging_skips(&cpu) + cpu.legacy_execution.as_ref().unwrap().links.followed > 40 * 5,
                "{model:?}: {}",
                paging_skips(&cpu)
            );
        }
    }

    // Host edits between runs: another table, IOPL, a restored image.
    #[test]
    fn a_host_edit_between_runs_advances_the_selection() {
        let (vm, mut cpu) = paged_writers(crate::CpuModel::I80386);
        cpu.set_reg(Reg::Rcx, 1000);
        let options = crate::StepOptions::default();
        assert_eq!(cpu.run_steps(&vm, 300, options).unwrap().steps(), 300);
        let saved = cpu.cpu.clone();
        for edit in 0..12 {
            match edit % 4 {
                0 => cpu.cpu.legacy.idtr.base ^= 0x5800 ^ 0x5c00,
                1 => cpu.cpu.legacy.gdtr.base ^= 0x5000 ^ 0x5200,
                2 => cpu.cpu.rflags_system ^= 0x1000,
                _ => cpu.cpu = saved.clone(),
            }
            assert_eq!(cpu.run_steps(&vm, 97, options).unwrap().steps(), 97);
        }
        assert!(paging_skips(&cpu) > 0);
    }

    #[test]
    fn sliced_far_calls_retain_blocks_and_translations_with_distant_data() {
        for model in [crate::CpuModel::I80386, crate::CpuModel::I80486Dx] {
            let mut vm = Vm::new(crate::VmConfig::flat(0x80000));
            vm.set_cpu_model(model);
            vm.map(0, 0x80000, crate::Prot::RWX, crate::RegionKind::Ram)
                .unwrap();
            vm.write_bytes(0x1000, &0x2007u32.to_le_bytes()).unwrap();
            for page in 0..128u32 {
                vm.write_bytes(
                    0x2000 + u64::from(page * 4),
                    &((page * 4096) | 7).to_le_bytes(),
                )
                .unwrap();
            }
            // Descriptor page 0 and data page 64 must coexist in the TLB.
            for index in 1..=4 {
                let descriptor = if index <= 2 {
                    0x00cf_fb00_0000_ffffu64
                } else {
                    0x00cf_f300_0000_ffffu64
                };
                vm.write_bytes(0x800 + index * 8, &descriptor.to_le_bytes())
                    .unwrap();
            }
            let mut code = vec![0xa1, 0, 0, 4, 0]; // MOV EAX,[0x40000].
            code.extend([0x90; 8]);
            code.extend([0x9a, 0, 0x10, 1, 0, 0x13, 0]); // CALL FAR 13:11000.
            code.extend([0xeb, 0xea]); // JMP 10000.
            vm.write_bytes(0x10000, &code).unwrap();
            vm.write_bytes(0x11000, &[0x90, 0xcb]).unwrap();
            vm.write_bytes(0x40000, &0x12345678u32.to_le_bytes())
                .unwrap();
            let mut cpu = vm.new_vcpu();
            cpu.cpu.legacy.cr0 = 0x80000001;
            cpu.cpu.legacy.cr3 = 0x1000;
            cpu.cpu.legacy.cpl = 3;
            cpu.cpu.legacy.gdtr.base = 0x800;
            cpu.cpu.legacy.gdtr.limit = 39;
            cpu.cpu.cs = 11;
            cpu.cpu.ds = 27;
            cpu.cpu.es = 27;
            cpu.cpu.ss = 35;
            for (i, cache) in cpu.cpu.legacy.segments.iter_mut().enumerate() {
                cache.limit = u32::MAX;
                cache.attributes = if i == 0 { 0xc0fb } else { 0xc0f3 };
            }
            cpu.set_a20_enabled(true);
            cpu.set_reg(Reg::Rip, 0x10000);
            cpu.set_reg(Reg::Rsp, 0x8800);
            let slice = |cpu: &mut Vcpu, budget| {
                cpu.disable_delivery_log();
                cpu.set_a20_enabled(true);
                for reg in [Reg::Rip, Reg::Rax, Reg::Rsp] {
                    cpu.set_reg(reg, cpu.reg(reg));
                }
                let run = cpu
                    .run_steps(&vm, budget, crate::StepOptions::default())
                    .unwrap();
                assert_eq!(run.steps(), budget);
                assert!(matches!(
                    run.into_stop(),
                    crate::StepStop::Exit(Exit::BudgetExhausted)
                ));
            };
            for budget in [1, 17, 64, 3].into_iter().cycle().take(104) {
                slice(&mut cpu, budget);
            }
            let snapshot = |cpu: &Vcpu| {
                let state = cpu
                    .legacy_execution
                    .as_ref()
                    .unwrap()
                    .paging
                    .as_ref()
                    .unwrap();
                (state.generation, state.lifts)
            };
            let warm = snapshot(&cpu);
            let retired = cpu.retired_instructions();
            for budget in [1, 17, 64, 3].into_iter().cycle().take(104) {
                slice(&mut cpu, budget);
                assert_eq!(snapshot(&cpu), warm, "{model:?}: warm slice rebuilt proofs");
            }
            assert_eq!(cpu.retired_instructions() - retired, 2210);
            assert_eq!(cpu.reg(Reg::Rax), 0x12345678);
            assert_eq!(cpu.reg(Reg::Rsp), 0x8800);
            assert_eq!(cpu.reg(Reg::Rip), 0x10000);
        }
    }

    /// Paged V86 at IOPL 0 with a ring-0 #GP monitor (SDM Vol 3B §23.2.8.1
    /// p. 23-11, §23.3.1.1 pp. 23-12–13; Vol 2A IRET pp. 3-492–493). The
    /// V86 stack page 47h and the ring-0 stack page 146h (frame 6) share a
    /// TLB set (`Tlb::index`).
    fn v86_monitor(model: crate::CpuModel, v86: &[u8], paged: bool) -> (Vm, Vcpu) {
        let mut vm = Vm::new(crate::VmConfig::flat(0x60000));
        vm.set_cpu_model(model);
        vm.map(0, 0x60000, crate::Prot::RWX, crate::RegionKind::Ram)
            .unwrap();
        if paged {
            vm.write_bytes(0x1000, &0x2007u32.to_le_bytes()).unwrap();
            for page in 0..0x60u32 {
                let user = matches!(page, 0x10 | 0x30 | 0x47 | 0x51);
                let entry = (page << 12) | if user { 7 } else { 3 };
                vm.write_bytes(0x2000 + u64::from(page * 4), &entry.to_le_bytes())
                    .unwrap();
            }
            vm.write_bytes(0x2000 + 0x146 * 4, &0x6003u32.to_le_bytes())
                .unwrap();
        }
        vm.write_bytes(0x3808, &0x00cf_9b00_0000_ffffu64.to_le_bytes())
            .unwrap();
        vm.write_bytes(0x3810, &0x00cf_9300_0000_ffffu64.to_le_bytes())
            .unwrap();
        // Vector 13: 32-bit interrupt gate, DPL 0, to 8:9000h.
        vm.write_bytes(0x3000 + 13 * 8, &0x00008e00_00089000u64.to_le_bytes())
            .unwrap();
        // ESP0 = 147000h paged (7000h unpaged), SS0 = 10h.
        let esp0: u32 = if paged { 0x147000 } else { 0x7000 };
        vm.write_bytes(0x5004, &esp0.to_le_bytes()).unwrap();
        vm.write_bytes(0x5008, &0x10u16.to_le_bytes()).unwrap();
        vm.write_bytes(0x5066, &0x68u16.to_le_bytes()).unwrap();
        // PUSH EAX; MOV AX,10h; MOV DS,AX; INC DWORD [6000h];
        // ADD DWORD [ESP+8],2; POP EAX; ADD ESP,4; IRETD.
        vm.write_bytes(
            0x9000,
            &[
                0x50, 0x66, 0xb8, 0x10, 0x00, 0x8e, 0xd8, 0xff, 0x05, 0x00, 0x60, 0x00, 0x00, 0x83,
                0x44, 0x24, 0x08, 0x02, 0x58, 0x83, 0xc4, 0x04, 0xcf,
            ],
        )
        .unwrap();
        vm.write_bytes(0x10000, v86).unwrap();
        let mut cpu = vm.new_vcpu();
        cpu.cpu = CpuState::legacy_real_entry([0x1000, 0x5100, 0x5100, 0x4000, 0, 0]);
        cpu.cpu.legacy.cr0 = if paged { 0x80000001 } else { 1 };
        cpu.cpu.legacy.cr3 = 0x1000;
        cpu.cpu.legacy.cpl = 3;
        cpu.cpu.rflags_system = 0x20000;
        cpu.cpu.legacy.gdtr.base = 0x3800;
        cpu.cpu.legacy.gdtr.limit = 0x17;
        cpu.cpu.legacy.idtr.base = 0x3000;
        cpu.cpu.legacy.idtr.limit = 0x7ff;
        cpu.cpu.legacy.tr.selector = 0x18;
        cpu.cpu.legacy.tr.cache = crate::SegmentCache {
            base: 0x5000,
            limit: 0x67,
            attributes: 0x8b,
            ..Default::default()
        };
        cpu.cpu.gpr[4] = 0x8000;
        cpu.set_a20_enabled(true);
        (vm, cpu)
    }

    fn proof_snapshot(cpu: &Vcpu) -> (u64, u64) {
        let state = cpu
            .legacy_execution
            .as_ref()
            .unwrap()
            .paging
            .as_ref()
            .unwrap();
        (state.generation.get(), state.lifts)
    }

    #[test]
    fn v86_monitor_round_trips_keep_both_contexts_proofs() {
        // IN AL,80h (#GP to the monitor); PUSH AX; POP AX; JMP to the IN.
        let v86 = [0xe4, 0x80, 0x50, 0x58, 0xeb, 0xfa];
        for model in [crate::CpuModel::I80386, crate::CpuModel::I80486Dx] {
            let (vm, mut cpu) = v86_monitor(model, &v86, true);
            let options = crate::StepOptions::default();
            // One period: three V86 steps and the monitor's eight.
            assert_eq!(cpu.run_steps(&vm, 22, options).unwrap().steps(), 22);
            // The monitor (null DS on entry from V86) is Segmented, with
            // blocks that start where a slice starts: one sliced period
            // lifts them, and every later period reuses them.
            let period = |cpu: &mut Vcpu| {
                for budget in [11, 5, 6] {
                    cpu.disable_delivery_log();
                    assert_eq!(cpu.run_steps(&vm, budget, options).unwrap().steps(), budget);
                }
            };
            period(&mut cpu);
            let warm = proof_snapshot(&cpu);
            let retired = cpu.retired_instructions();
            for _ in 0..50 {
                period(&mut cpu);
                assert_eq!(
                    proof_snapshot(&cpu),
                    warm,
                    "{model:?}: round trip rebuilt proofs"
                );
            }
            assert_eq!(cpu.retired_instructions() - retired, 50 * 22);
            assert_eq!(cpu.cpu.rflags_system & 0x20000, 0x20000);
            assert_eq!(
                (cpu.cpu.cs, cpu.cpu.rip, cpu.cpu.gpr[4]),
                (0x1000, 0, 0x8000)
            );
            let mut count = [0; 4];
            vm.read_bytes(0x6000, &mut count).unwrap();
            assert_eq!(u32::from_le_bytes(count), 104);
        }
    }

    #[test]
    fn replacing_a_fetch_translation_still_expires_its_proofs() {
        // SDM Vol 3A §5.10.2: an edited PTE may stay unobserved until its
        // translation leaves the TLB. Data page 10Ch (FFFFh:C010h, A20 on)
        // shares code page Eh's set, so MOV AL,[C010h] replaces the fetch
        // entry each iteration and the next fetch must walk to the edited
        // frame. Code page Eh maps frame 10h, then 30h; page 10Ch frame 51h.
        // MOV AL,[C010h]; INC CX (DEC CX at frame 30h); JMP to the MOV.
        use crate::interp::legacy::paging::Tlb;
        assert_eq!(Tlb::index(0xe000), Tlb::index(0x10c000));
        for model in [crate::CpuModel::I80386, crate::CpuModel::I80486Dx] {
            let (vm, mut cpu) = v86_monitor(model, &[0xa0, 0x10, 0xc0, 0x41, 0xeb, 0xfa], true);
            vm.write_bytes(0x30000, &[0xa0, 0x10, 0xc0, 0x49, 0xeb, 0xfa])
                .unwrap();
            vm.write_bytes(0x2000 + 0xe * 4, &0x10007u32.to_le_bytes())
                .unwrap();
            vm.write_bytes(0x2000 + 0x10c * 4, &0x51007u32.to_le_bytes())
                .unwrap();
            for (segment, selector) in [(SegmentId::Cs, 0xe00u16), (SegmentId::Ds, 0xffff)] {
                cpu.cpu.legacy.segments[segment as usize].base = u32::from(selector) << 4;
            }
            (cpu.cpu.cs, cpu.cpu.ds) = (0xe00, 0xffff);
            let options = crate::StepOptions::default();
            assert_eq!(cpu.run_steps(&vm, 30, options).unwrap().steps(), 30);
            assert_eq!(cpu.cpu.gpr[1], 10);
            vm.write_bytes(0x2000 + 0xe * 4, &0x30007u32.to_le_bytes())
                .unwrap();
            assert_eq!(cpu.run_steps(&vm, 30, options).unwrap().steps(), 30);
            assert_eq!(
                cpu.cpu.gpr[1], 0,
                "{model:?}: stale proof after replacement"
            );
        }
    }

    #[test]
    fn unrolled_v86_slices_fit_the_retained_block_map() {
        let mut vm = Vm::new(crate::VmConfig::flat(0x8000));
        vm.set_cpu_model(crate::CpuModel::I80386);
        vm.map(0, 0x8000, crate::Prot::RWX, crate::RegionKind::Ram)
            .unwrap();
        vm.write_bytes(0x1000, &0x2007u32.to_le_bytes()).unwrap();
        vm.write_bytes(0x2010, &0x4007u32.to_le_bytes()).unwrap();
        let mut code = vec![0x90; 200];
        code.extend([0xe9, 0x35, 0xff]); // JMP back across 203 bytes.
        vm.write_bytes(0x4000, &code).unwrap();
        let mut cpu = vm.new_vcpu();
        cpu.cpu = CpuState::legacy_real_entry([0x400, 0, 0, 0, 0, 0]);
        cpu.cpu.legacy.cr0 = 0x80000001;
        cpu.cpu.legacy.cr3 = 0x1000;
        cpu.cpu.legacy.cpl = 3;
        cpu.cpu.rflags_system = 0x23000;
        let options = crate::StepOptions::default();
        assert_eq!(cpu.run_steps(&vm, 402, options).unwrap().steps(), 402);
        let snapshot = |cpu: &Vcpu| {
            let state = cpu
                .legacy_execution
                .as_ref()
                .unwrap()
                .paging
                .as_ref()
                .unwrap();
            (state.generation, state.lifts, state.blocks.len())
        };
        // Ordinary V86 blocks start wherever a 64-step slice begins: after
        // one pass over every start (64 is prime to 201) the working set,
        // at most one block per instruction, stays retained.
        let slice = |cpu: &mut Vcpu| {
            cpu.disable_delivery_log();
            cpu.set_a20_enabled(true);
            assert_eq!(cpu.run_steps(&vm, 64, options).unwrap().steps(), 64);
        };
        for _ in 0..201 {
            slice(&mut cpu);
        }
        let warm = snapshot(&cpu);
        assert_eq!(warm.1, warm.2 as u64);
        assert!(warm.2 <= 201, "{warm:?}");
        for _ in 0..201 {
            slice(&mut cpu);
            assert_eq!(snapshot(&cpu), warm);
        }
        assert_eq!(cpu.cpu.rip, 0);
    }

    #[test]
    fn paged_flat32_warm_block_retains_translation_and_physical_registration() {
        for model in [crate::CpuModel::I80386, crate::CpuModel::I80486Dx] {
            let mut vm = Vm::new(crate::VmConfig::flat(0x8000));
            vm.set_cpu_model(model);
            vm.map(0, 0x8000, crate::Prot::RWX, crate::RegionKind::Ram)
                .unwrap();
            // Linear code page 1 maps physical frame 4.
            vm.write_bytes(0x2000, &0x3007u32.to_le_bytes()).unwrap();
            vm.write_bytes(0x3004, &0x4007u32.to_le_bytes()).unwrap();
            vm.write_bytes(0x4000, b"\x40\x43\x42\xeb\x00").unwrap();
            let mut cpu = vm.new_vcpu();
            cpu.cpu.rip = 0x1000;
            cpu.cpu.legacy.cr0 = 0x80000001;
            cpu.cpu.legacy.cr3 = 0x2000;
            for (i, cache) in cpu.cpu.legacy.segments[..4].iter_mut().enumerate() {
                cache.base = 0;
                cache.limit = u32::MAX;
                cache.attributes = if i == 0 { 0x409b } else { 0x4093 };
            }
            let context = derive_legacy_context(model.legacy_model(), &cpu.cpu).unwrap();
            assert_eq!(context.segment_class, crate::SegmentClass::Flat32);
            let mut state = State::default();
            let exit = AtomicU64::new(0);
            *vm.source_read_hook.lock().unwrap() = Some(|vm| {
                vm.write_bytes(0x4001, b"\x90").unwrap();
            });
            let a = state
                .resolve(
                    &vm,
                    &mut cpu.cpu,
                    model.legacy_model(),
                    context,
                    1,
                    &exit,
                    true,
                    None,
                )
                .unwrap()
                .0;
            assert_eq!(a.icount, 4);
            assert!(!a.ops.iter().any(|op| matches!(
                op,
                IrOp::WriteReg {
                    reg: crate::Reg::Rbx,
                    ..
                }
            )));
            assert!(vm.mem.is_code_page(4));
            let token = state.generation;
            let lifts = state.lifts;
            let registration = &state.blocks.values().next().unwrap()._registration as *const _;
            // SDM Vol 3A §5.8 / paging design §3.2: A may stay clear on a
            // retained translation. Clearing it also witnesses no warm walk.
            vm.write_bytes(0x3004, &0x4007u32.to_le_bytes()).unwrap();
            let b = state
                .resolve(
                    &vm,
                    &mut cpu.cpu,
                    model.legacy_model(),
                    context,
                    1,
                    &exit,
                    true,
                    None,
                )
                .unwrap()
                .0;
            assert!(Arc::ptr_eq(&a, &b));
            assert_eq!(state.generation, token);
            assert_eq!(state.lifts, lifts);
            assert_eq!(
                &state.blocks.values().next().unwrap()._registration as *const _,
                registration
            );
            let mut pte = [0; 4];
            vm.read_bytes(0x3004, &mut pte).unwrap();
            assert_eq!(u32::from_le_bytes(pte), 0x4007);
            vm.write_bytes(0x4001, b"\x43").unwrap();
            let c = state
                .resolve(
                    &vm,
                    &mut cpu.cpu,
                    model.legacy_model(),
                    context,
                    1,
                    &exit,
                    true,
                    None,
                )
                .unwrap()
                .0;
            assert!(!Arc::ptr_eq(&a, &c));
        }
    }

    #[test]
    fn a_paged_code_write_drops_only_the_proofs_whose_frame_bytes_it_overlaps() {
        for model in [crate::CpuModel::I80386, crate::CpuModel::I80486Dx] {
            let mut vm = Vm::new(crate::VmConfig::flat(0x8000));
            vm.set_cpu_model(model);
            vm.map(0, 0x8000, crate::Prot::RWX, crate::RegionKind::Ram)
                .unwrap();
            // Linear code page 1 maps physical frame 4. Block A: INC EAX;
            // JMP $+2. B: INC EBX; JMP $+2. Both in the one frame.
            vm.write_bytes(0x2000, &0x3007u32.to_le_bytes()).unwrap();
            vm.write_bytes(0x3004, &0x4007u32.to_le_bytes()).unwrap();
            vm.write_bytes(0x4000, b"\x40\xeb\x00\x43\xeb\x00").unwrap();
            let mut cpu = vm.new_vcpu();
            cpu.cpu.legacy.cr0 = 0x80000001;
            cpu.cpu.legacy.cr3 = 0x2000;
            for (i, cache) in cpu.cpu.legacy.segments[..4].iter_mut().enumerate() {
                cache.base = 0;
                cache.limit = u32::MAX;
                cache.attributes = if i == 0 { 0x409b } else { 0x4093 };
            }
            let context = derive_legacy_context(model.legacy_model(), &cpu.cpu).unwrap();
            let mut state = State::default();
            let exit = AtomicU64::new(0);
            let mut at = |state: &mut State, ip| {
                cpu.cpu.rip = ip;
                state
                    .resolve(
                        &vm,
                        &mut cpu.cpu,
                        model.legacy_model(),
                        context,
                        1,
                        &exit,
                        true,
                        None,
                    )
                    .unwrap()
                    .0
            };
            let (a, b) = (at(&mut state, 0x1000), at(&mut state, 0x1003));
            assert_eq!(state.lifts, 2);
            // INC EBX becomes INC EDX in the frame: only B's proof overlaps.
            vm.write_bytes(0x4003, b"\x42").unwrap();
            assert!(Arc::ptr_eq(&a, &at(&mut state, 0x1000)));
            assert_eq!(state.lifts, 2, "{model:?}");
            let b2 = at(&mut state, 0x1003);
            assert!(!Arc::ptr_eq(&b, &b2));
            assert!(b2.ops.iter().any(|op| matches!(
                op,
                IrOp::WriteReg {
                    reg: crate::Reg::Rdx,
                    ..
                }
            )));
            assert_eq!(state.lifts, 3);
            // An invalidation outside the drain is unrecorded: every proof drops.
            vm.cache
                .invalidate_overlapping(0, u64::MAX, || vm.mem.clear_all_code_pages());
            assert!(!Arc::ptr_eq(&a, &at(&mut state, 0x1000)));
            assert!(!Arc::ptr_eq(&b2, &at(&mut state, 0x1003)));
            assert_eq!(state.lifts, 5);
        }
    }

    // Two ordinary paged blocks, A (INC EAX; JMP $+2) and B (INC EBX;
    // JMP $+2), resolved into a fresh paging state: each proof keeps its
    // instruction table and `resolve` filled a slot with it.
    fn two_proved_blocks(model: crate::CpuModel) -> (State, Arc<IrBlock>, Arc<IrBlock>) {
        use std::sync::atomic::AtomicU64;
        let mut vm = Vm::new(crate::VmConfig::flat(0x8000));
        vm.set_cpu_model(model);
        vm.map(0, 0x8000, crate::Prot::RWX, crate::RegionKind::Ram)
            .unwrap();
        vm.write_bytes(0x2000, &0x3007u32.to_le_bytes()).unwrap();
        vm.write_bytes(0x3004, &0x4007u32.to_le_bytes()).unwrap();
        vm.write_bytes(0x4000, b"\x40\xeb\x00\x43\xeb\x00").unwrap();
        let mut cpu = vm.new_vcpu();
        cpu.cpu.legacy.cr0 = 0x80000001;
        cpu.cpu.legacy.cr3 = 0x2000;
        for (i, cache) in cpu.cpu.legacy.segments[..4].iter_mut().enumerate() {
            cache.base = 0;
            cache.limit = u32::MAX;
            cache.attributes = if i == 0 { 0x409b } else { 0x4093 };
        }
        let context = derive_legacy_context(model.legacy_model(), &cpu.cpu).unwrap();
        let mut state = State::default();
        let exit = AtomicU64::new(0);
        let mut at = |state: &mut State, ip| {
            cpu.cpu.rip = ip;
            let (ir, ordinary) = state
                .resolve(
                    &vm,
                    &mut cpu.cpu,
                    model.legacy_model(),
                    context,
                    1,
                    &exit,
                    true,
                    None,
                )
                .unwrap();
            assert!(ordinary, "{model:?}");
            ir
        };
        let (a, b) = (at(&mut state, 0x1000), at(&mut state, 0x1003));
        assert_eq!(state.lifts, 2);
        (state, a, b)
    }

    fn key_of(state: &State, ir: &Arc<IrBlock>) -> Key {
        *state
            .blocks
            .entries()
            .find(|(_, proof)| Arc::ptr_eq(&proof.ir, ir))
            .expect("a proof holds the block")
            .0
    }

    #[test]
    fn proof_backing_at_a_large_working_set() {
        // Share payloads: this census measures backing, using the real key,
        // proof and image-entry layouts, not 43,000 copies of the IR.
        let (seed, ir, _) = two_proved_blocks(crate::CpuModel::I80486Dx);
        let template_key = key_of(&seed, &ir);
        let template = seed.blocks.get(&template_key).unwrap();
        let vm = Vm::new(crate::VmConfig::flat(0x8000));
        let image = vm
            .cache
            .machine_lift_image(
                crate::cache::MachineBlockKey {
                    physical_pc: 0,
                    decode_ip: 0,
                    model_semantics_id: 0,
                    flags: 0,
                    mxcsr_mode: 0,
                    guest_len: 1,
                    icount: 1,
                    code_segment: (0, 0, 0),
                },
                SourceGeneration::ZERO,
                vec![0x90],
            )
            .unwrap();
        println!(
            "key {}, proof {}",
            std::mem::size_of::<Key>(),
            std::mem::size_of::<Proof>()
        );
        let mut fresh_tables = Vec::new();
        for high_water in [43_000, 70_000] {
            let mut map = super::super::proof_map::ProofMap::default();
            for n in 0..high_water {
                let mut key = template_key;
                key.bus = n * 64;
                key.decode.context_id = n % 128;
                let sources = [(n * 64, 80)];
                assert!(map.prepare_paged(&key, &sources, true, 0, usize::MAX));
                map.insert_image(
                    key,
                    Proof {
                        ir: template.ir.clone(),
                        ordinary: template.ordinary,
                        lanes: template.lanes.clone(),
                        plan: template.plan,
                        permit: None,
                        pages: template.pages.clone(),
                        validated: Cell::new(TlbGeneration::ZERO),
                        _registration: vm.mem.register_code_sources(&[]),
                    },
                    &sources,
                    0,
                    Some((n as usize + 1, image.clone())),
                );
            }
            for n in 45_866..high_water {
                let mut key = template_key;
                key.bus = n * 64;
                key.decode.context_id = n % 128;
                map.remove(&key, why!(Bound));
            }
            let before = map.weight();
            let swept = map.make_room_paged(45_866, usize::MAX / 2, 0, why!(Bound), |_| false);
            assert_eq!(swept, high_water > 43_000);
            assert_eq!(map.len(), 43_000);
            if swept {
                assert!(map.weight() < before);
            }
            let tables: Vec<_> = map
                .backing_layout()
                .into_iter()
                .filter(|(_, row)| row[2] != 0)
                .map(|(name, row)| (name, row[2], row[5]))
                .collect();
            if high_water == 43_000 {
                fresh_tables = tables;
            } else {
                assert_eq!(tables, fresh_tables);
            }
            for (name, row) in map.backing_layout() {
                println!("synthetic_{high_water}_{name}: {row:?}");
            }
            println!("synthetic_{high_water}_charged: {}", map.weight());
            map.make_room_paged(1, usize::MAX / 2, 0, why!(Bound), |_| false);
            assert!(map.len() <= 1);
            assert!(map.prepare_paged(&template_key, &[(0, 1)], true, 0, 4096));
            assert!(map.weight() <= 4096);
            assert_eq!(map.len(), 0);
        }
    }

    #[test]
    fn proof_images_follow_source_slot_reuse() {
        let (seed, a, b) = two_proved_blocks(crate::CpuModel::I80486Dx);
        let mut ka = key_of(&seed, &a);
        ka.decode.context_id = 1;
        let mut kb = ka;
        kb.bus += 64;
        let vm = Vm::new(crate::VmConfig::flat(0x8000));
        let image = vm
            .cache
            .machine_lift_image(
                crate::cache::MachineBlockKey {
                    physical_pc: 0,
                    decode_ip: 0,
                    model_semantics_id: 0,
                    flags: 0,
                    mxcsr_mode: 0,
                    guest_len: 1,
                    icount: 1,
                    code_segment: (0, 0, 0),
                },
                SourceGeneration::ZERO,
                vec![0x90],
            )
            .unwrap();
        for removal in 0..5 {
            let mut map = super::super::proof_map::ProofMap::default();
            map.insert_image(
                ka,
                (),
                &[(0, 1)],
                1,
                Some((Arc::as_ptr(&a) as usize, image.clone())),
            );
            assert!(Arc::ptr_eq(&map.image(&a).unwrap(), &image));
            match removal {
                0 => map.remove(&ka, why!(Bound)),
                1 => map.remove_group(1, why!(Bound)),
                2 => {
                    map.make_room_paged(1, 1 << 20, 1, why!(Bound), |_| false);
                }
                3 => map.clear(why!(Bound)),
                4 => map.insert_image(ka, (), &[(0, 1)], 1, None),
                _ => unreachable!(),
            }
            assert!(map.image(&a).is_none());
            // Replacement without an image must release its slot too.
            map.remove(&ka, why!(Bound));
            map.insert_image(
                kb,
                (),
                &[(0, 1)],
                1,
                Some((Arc::as_ptr(&b) as usize, image.clone())),
            );
            assert!(map.image(&a).is_none());
            assert!(Arc::ptr_eq(&map.image(&b).unwrap(), &image));
        }
    }

    // The table `lanes_for` gives the block at `ir`: its slot's, or the
    // scratch buffer's.
    fn table(state: &mut State, ir: &Arc<IrBlock>) -> (*const Insn, usize) {
        let (insns, ..) = state.lanes_for(ir);
        (insns.as_ptr(), insns.len())
    }

    // A's slot rewritten to name `other`'s address at the current version,
    // as A's slot would read had A been allocated where `other` is: the
    // shape a freed block's slot takes when its address is reused.
    fn plant(state: &mut State, a: &Arc<IrBlock>, other: &Arc<IrBlock>) -> *const Insn {
        let index = lanes_slot(Arc::as_ptr(a));
        let insns = state.lane_slots[index]
            .as_ref()
            .filter(|slot| slot.ir == Arc::as_ptr(a) as usize)
            .expect("resolve filled A's slot")
            .insns
            .clone();
        let planted = insns.as_ptr();
        state.lane_slots[lanes_slot(Arc::as_ptr(other))] = Some(LaneSlot {
            ir: Arc::as_ptr(other) as usize,
            version: state.blocks.version(),
            insns,
            plan: Plan {
                comparing: !Plan::of(other).comparing,
                ..Plan::of(other)
            },
        });
        planted
    }

    // A table slot names the proof map's version when it was filled. Each
    // way a proof leaves the map (removal after an unpublishable lift, an
    // eviction sweep) advances the version, so a slot filled before never
    // serves a block again, even one at the same address: the address of a
    // dropped block can be another block's.
    #[test]
    fn a_table_slot_outlives_no_removed_or_evicted_proof() {
        for model in [crate::CpuModel::I80386, crate::CpuModel::I80486Dx] {
            for evict in [false, true] {
                let (mut state, a, b) = two_proved_blocks(model);
                let kept = state.lane_slots[lanes_slot(Arc::as_ptr(&a))]
                    .as_ref()
                    .unwrap()
                    .insns
                    .as_ptr();
                let kept_len = state.lane_slots[lanes_slot(Arc::as_ptr(&a))]
                    .as_ref()
                    .unwrap()
                    .insns
                    .len();
                // While the proof holds A, its run takes the kept table.
                assert_eq!(table(&mut state, &a), (kept, kept_len), "{model:?}");
                // C: a block no proof holds (a retry slice), standing at an
                // address A's slot names.
                let c = retry_instruction(&a, a.guest_start + 1);
                assert_ne!(c.ops.len(), a.ops.len());
                let planted = plant(&mut state, &a, &c);
                assert_eq!(table(&mut state, &c).0, planted, "the slot is consulted");
                if evict {
                    // An eviction sweep with only A cold.
                    let swept =
                        state
                            .blocks
                            .make_room_paged(1, usize::MAX, 0, why!(Bound), |proof| {
                                !Arc::ptr_eq(&proof.ir, &a)
                            });
                    assert!(swept);
                    assert!(state.blocks.entries().all(|(_, p)| !Arc::ptr_eq(&p.ir, &a)));
                    assert!(state.blocks.entries().any(|(_, p)| Arc::ptr_eq(&p.ir, &b)));
                } else {
                    let key = key_of(&state, &a);
                    state.blocks.remove_unpublished(&key);
                }
                // Neither block takes the table or bits filled before.
                assert_eq!(state.plan_for(&c), Plan::of(&c));
                assert_eq!(state.plan_for(&a), Plan::of(&a));
                let (insns, len) = table(&mut state, &c);
                assert_ne!(insns, planted, "{model:?} evict={evict}");
                assert_eq!(len, c.ops.len(), "{model:?} evict={evict}");
                let (insns, len) = table(&mut state, &a);
                assert_ne!(insns, kept, "{model:?} evict={evict}");
                assert_eq!(len, a.ops.len());
            }
        }
    }

    // xj-to9.75: a paged Flat32 identity names what its lift reads, as an
    // unpaged one does (xj-to9.56), with CR0.PG. States that differ only in
    // the selectors, GDTR, IDTR, LDTR, TR, IOPL, NT, CR0.TS, the G and A bits
    // of the flat caches, the FS and GS caches, or CR3 to a directory that
    // maps the code to the same frame share the identity and the proof; CR3
    // to a directory that maps it to another frame (equal bytes), and
    // CR0.WP, share the identity but not the proof, whose key names the
    // frame and CR0; CR0.AM, the A20 line, the CPL, CS.D, SS.B and a DS or
    // SS base split it. The paged Segmented and Checked classes (V86 among
    // them) take the live-segment identity (xj-to9.104): the same edits but
    // one share it, and so do a DS base and the FS cache, which their lifts
    // check live, and for Checked an SS base and limit; the whole CS cache
    // is named, so its G and A bits split it, and for Segmented, whose lift
    // bakes SS, the whole SS cache.
    #[test]
    fn a_paged_identity_names_only_what_its_lift_reads() {
        type Edit = fn(&mut CpuState);
        // Reused: same identity, same proof.
        let reused: [Edit; 16] = [
            |c| c.legacy.idtr.limit = 0xff,
            |c| c.legacy.gdtr.base = 0x6000,
            |c| c.legacy.ldtr.selector = 0x28,
            |c| c.legacy.ldtr.cache.base = 0x5000,
            |c| c.legacy.tr.cache.attributes = 0x8b,
            |c| c.rflags_system |= 0x3000 | 0x4000,
            |c| c.legacy.cr0 |= 1 << 3,
            |c| c.cs = 0x170,
            |c| c.ds = 0x178,
            |c| c.es = 0x30,
            |c| c.ss = 0x18,
            |c| c.fs = 0x20,
            |c| c.gs = 0x28,
            |c| {
                for cache in &mut c.legacy.segments[..4] {
                    cache.attributes = (cache.attributes ^ 0x8000) | 1;
                }
            },
            |c| {
                c.legacy.segments[SegmentId::Fs as usize] = crate::SegmentCache {
                    base: 0x100,
                    limit: 0xfff,
                    attributes: 0x4093,
                    ..Default::default()
                };
                c.legacy.segments[SegmentId::Gs as usize].unusable = 1;
            },
            |c| c.legacy.cr3 = 0x5000,
        ];
        // Same identity, another key: a directory mapping the code to frame
        // 1 (the same bytes), and WP.
        let rekeyed: [Edit; 2] = [|c| c.legacy.cr3 = 0x6000, |c| c.legacy.cr0 |= 1 << 16];
        let split: [Edit; 4] = [
            |c| c.legacy.cr0 |= 1 << 18,
            |c| c.legacy.a20_enabled ^= 1,
            |c| c.legacy.cpl = 3,
            |c| c.legacy.segments[0].attributes &= !0x4000,
        ];
        let model = crate::CpuModel::I80486Dx;
        for class in [
            crate::SegmentClass::Flat32,
            crate::SegmentClass::Segmented,
            crate::SegmentClass::Checked,
        ] {
            let mut vm = Vm::new(crate::VmConfig::flat(0x8000));
            vm.set_cpu_model(model);
            vm.map(0, 0x8000, crate::Prot::RWX, crate::RegionKind::Ram)
                .unwrap();
            // Linear page 1 maps frame 4 through either directory.
            for directory in [0x2000, 0x5000] {
                vm.write_bytes(directory, &0x3007u32.to_le_bytes()).unwrap();
            }
            vm.write_bytes(0x3004, &0x4007u32.to_le_bytes()).unwrap();
            vm.write_bytes(0x4000, b"\x40\xeb\x00").unwrap();
            // A third directory maps linear page 1 to frame 1, a copy.
            vm.write_bytes(0x6000, &0x7007u32.to_le_bytes()).unwrap();
            vm.write_bytes(0x7004, &0x1007u32.to_le_bytes()).unwrap();
            vm.write_bytes(0x1000, b"\x40\xeb\x00").unwrap();
            let mut cpu = vm.new_vcpu();
            cpu.cpu.legacy.cr0 = 0x80000001;
            cpu.cpu.legacy.cr3 = 0x2000;
            cpu.cpu.legacy.a20_enabled = 1;
            for (i, cache) in cpu.cpu.legacy.segments[..4].iter_mut().enumerate() {
                cache.base = 0;
                cache.limit = u32::MAX;
                cache.attributes = if i == 0 { 0x409b } else { 0x4093 };
            }
            cpu.cpu.rip = 0x1000;
            let initial = cpu.cpu.clone();
            let mut state = State::default();
            let exit = AtomicU64::new(0);
            // The Flat32 runs take the class the state derives, as the
            // dispatcher does: an edit that breaks flatness reselects.
            let at = |state: &mut State, cpu: &mut CpuState| {
                let derived = derive_legacy_context(model.legacy_model(), cpu).unwrap();
                let context = MachineContext {
                    segment_class: if class == crate::SegmentClass::Flat32 {
                        derived.segment_class
                    } else {
                        class
                    },
                    ..derived
                };
                let ir = state
                    .resolve(
                        &vm,
                        cpu,
                        model.legacy_model(),
                        context,
                        1,
                        &exit,
                        true,
                        None,
                    )
                    .unwrap()
                    .0;
                (state.context_id, ir)
            };
            let (id, ir) = at(&mut state, &mut cpu.cpu);
            let live = class != crate::SegmentClass::Flat32;
            let ss_b: Edit = |c| c.legacy.segments[SegmentId::Ss as usize].attributes &= !0x4000;
            let segment_base: Edit = |c| c.legacy.segments[SegmentId::Ds as usize].base = 0x10;
            let stack: Edit = |c| {
                let ss = &mut c.legacy.segments[SegmentId::Ss as usize];
                ss.base = 0x20;
                ss.limit = 0xffff;
            };
            let fs_cache: Edit = |c| c.legacy.segments[SegmentId::Fs as usize].limit = 0xfff;
            let cases = reused
                .iter()
                .map(|e| (e, 0))
                .chain(rekeyed.iter().map(|e| (e, 1)))
                .chain(split.iter().chain([&ss_b]).map(|e| (e, 2)))
                .chain([(&segment_base, 2), (&stack, 2)]);
            for (n, (edit, expected)) in cases.enumerate() {
                cpu.cpu = initial.clone();
                edit(&mut cpu.cpu);
                // A DS or SS cache that is not flat is not Flat32
                // (`legacy::flat32_cache`): the state reselects Segmented,
                // whose identity the class splits. The live-segment
                // identity reads both live, and names the CS cache whole.
                let expected = match (live, n) {
                    (true, 13) => 2,
                    (true, 23) => 0,
                    (true, 24) if class == crate::SegmentClass::Checked => 0,
                    _ => expected,
                };
                let (edited, edited_ir) = at(&mut state, &mut cpu.cpu);
                assert_eq!(edited == id, expected < 2, "{class:?} edit {n}");
                assert_eq!(
                    Arc::ptr_eq(&ir, &edited_ir),
                    expected == 0,
                    "{class:?} edit {n}"
                );
            }
            // An FS cache change splits neither.
            cpu.cpu = initial.clone();
            fs_cache(&mut cpu.cpu);
            let (edited, _) = at(&mut state, &mut cpu.cpu);
            assert_eq!(edited, id, "{class:?} FS");
            // The complete stamp of the lockstep reference splits on every
            // field but CR0.MP, EM and TS.
            #[cfg(feature = "test-hooks")]
            if live {
                let mut state = State {
                    test_complete: true,
                    ..State::default()
                };
                cpu.cpu = initial.clone();
                let (id, _) = at(&mut state, &mut cpu.cpu);
                for (n, edit) in [reused[5], reused[6], segment_base, fs_cache]
                    .into_iter()
                    .enumerate()
                {
                    cpu.cpu = initial.clone();
                    edit(&mut cpu.cpu);
                    let (edited, _) = at(&mut state, &mut cpu.cpu);
                    assert_eq!(edited == id, n == 1, "{class:?} complete edit {n}");
                }
            }
        }
    }

    // xj-to9.75: more stamps than the context table and the retired map
    // hold together (the Checked class, one CS limit each: its live-segment
    // identity names the CS cache, xj-to9.104) keep
    // both bounded. A full retired map forgets its least recently used
    // stamp with that stamp's proofs only, so every resident proof belongs
    // to a stamp that can still name it, and the proof map stays within its
    // bound; a forgotten stamp lifts again under a new id, a retired one
    // returns to its id and its proof.
    #[test]
    fn paged_proof_budget_is_live_and_bounded() {
        let model = crate::CpuModel::I80486Dx;
        let mut vm = Vm::new(crate::VmConfig::flat(0x8000));
        vm.set_cpu_model(model);
        vm.map(0, 0x8000, crate::Prot::RWX, crate::RegionKind::Ram)
            .unwrap();
        vm.write_bytes(0x2000, &0x3007u32.to_le_bytes()).unwrap();
        vm.write_bytes(0x3004, &0x4007u32.to_le_bytes()).unwrap();
        vm.write_bytes(0x4000, b"\x40\xeb\x00").unwrap();
        let mut cpu = vm.new_vcpu();
        cpu.cpu.legacy.cr0 = 0x80000001;
        cpu.cpu.legacy.cr3 = 0x2000;
        cpu.cpu.legacy.a20_enabled = 1;
        for (i, cache) in cpu.cpu.legacy.segments[..4].iter_mut().enumerate() {
            cache.base = 0;
            cache.limit = u32::MAX;
            cache.attributes = if i == 0 { 0x409b } else { 0x4093 };
        }
        cpu.cpu.rip = 0x1000;
        let mut state = State::default();
        let exit = AtomicU64::new(0);
        assert_eq!(vm.paged_proof_budget(), 256 << 20);
        assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            vm.set_paged_proof_budget(4095);
        }))
        .is_err());
        assert_eq!(vm.paged_proof_budget(), 256 << 20);
        for (round, budget) in [256 << 20, 4096, 8192].into_iter().enumerate() {
            vm.set_paged_proof_budget(budget);
            for k in 0..100 {
                cpu.cpu.legacy.segments[0].limit = u32::MAX - (round as u32 * 100 + k);
                let context = MachineContext {
                    segment_class: crate::SegmentClass::Checked,
                    ..derive_legacy_context(model.legacy_model(), &cpu.cpu).unwrap()
                };
                state
                    .resolve(
                        &vm,
                        &mut cpu.cpu,
                        model.legacy_model(),
                        context,
                        1,
                        &exit,
                        true,
                        None,
                    )
                    .unwrap();
                assert!(state.blocks.weight() <= vm.paged_proof_budget());
            }
            assert!(state.blocks.len() > 0);
            if budget == 4096 {
                assert!(state.blocks.len() < 100);
            }
        }
    }

    #[test]
    fn retired_stamps_leave_one_at_a_time_with_their_proofs() {
        let model = crate::CpuModel::I80486Dx;
        let mut vm = Vm::new(crate::VmConfig::flat(0x8000));
        vm.set_cpu_model(model);
        vm.map(0, 0x8000, crate::Prot::RWX, crate::RegionKind::Ram)
            .unwrap();
        vm.write_bytes(0x2000, &0x3007u32.to_le_bytes()).unwrap();
        vm.write_bytes(0x3004, &0x4007u32.to_le_bytes()).unwrap();
        vm.write_bytes(0x4000, b"\x40\xeb\x00").unwrap();
        let mut cpu = vm.new_vcpu();
        cpu.cpu.legacy.cr0 = 0x80000001;
        cpu.cpu.legacy.cr3 = 0x2000;
        cpu.cpu.legacy.a20_enabled = 1;
        for (i, cache) in cpu.cpu.legacy.segments[..4].iter_mut().enumerate() {
            cache.base = 0;
            cache.limit = u32::MAX;
            cache.attributes = if i == 0 { 0x409b } else { 0x4093 };
        }
        cpu.cpu.rip = 0x1000;
        let mut state = State::default();
        let exit = AtomicU64::new(0);
        let mut at = |state: &mut State, k: u16| {
            cpu.cpu.legacy.segments[0].limit = u32::MAX - u32::from(k);
            let context = MachineContext {
                segment_class: crate::SegmentClass::Checked,
                ..derive_legacy_context(model.legacy_model(), &cpu.cpu).unwrap()
            };
            state
                .resolve(
                    &vm,
                    &mut cpu.cpu,
                    model.legacy_model(),
                    context,
                    1,
                    &exit,
                    true,
                    None,
                )
                .unwrap();
            state.context_id
        };
        const STAMPS: u16 = (MAX_CONTEXTS + MAX_RETIRED + 200) as u16;
        let mut ids = vec![at(&mut state, 0)];
        for k in 1..STAMPS {
            ids.push(at(&mut state, k));
            assert!(state.contexts.len() <= MAX_CONTEXTS);
            assert!(state.retired.len() <= MAX_RETIRED);
            assert_eq!(state.retired_by_use.len(), state.retired.len());
            assert!(state.blocks.len() <= MAX_BLOCKS);
        }
        assert_eq!(state.lifts, u64::from(STAMPS));
        assert_eq!(state.retired.len(), MAX_RETIRED);
        // Every resident proof names a stamp still held.
        let held: std::collections::HashSet<u64> = state
            .contexts
            .values()
            .chain(state.retired.values())
            .map(|&(id, _)| id)
            .collect();
        assert!(state
            .blocks
            .keys()
            .all(|key| held.contains(&key.decode.context_id)));
        // A recently retired stamp returns to its id and its proof; the
        // first, forgotten, lifts again under a new id.
        let lifts = state.lifts;
        let retired = STAMPS - MAX_CONTEXTS as u16 - 10;
        assert_eq!(at(&mut state, retired), ids[usize::from(retired)]);
        assert_eq!(state.lifts, lifts);
        assert_ne!(at(&mut state, 0), ids[0]);
        assert_eq!(state.lifts, lifts + 1);
    }
}
