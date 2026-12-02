//! Per-vCPU successor links (spec.md §17.10). Paged blocks whose context
//! is unchanged may link any completed transfer. Other paths link direct
//! transfers and near returns. Links remain local to the run that made them.
//!
//! Twenty-bit and Direct links name the shared cache's source generation;
//! unpaged protected links also name the dispatcher's identity and map version.
//! Paged links instead reconcile the paging state and name its identity, map
//! version and the key's CR0 bits. The paged key never reads the dispatcher's
//! identity. The paging identity names the CS cache and decode context; IP,
//! MXCSR, model and owner are guarded here or fixed for the run.
//!
//! Each paged link keeps its proof's fetched pages. When the TLB generation
//! moves, every page must still hit with the same permitted bus address;
//! otherwise the full resolver performs the walks and handles their writes
//! and faults. Reconciliation drops overlapping proofs before comparing the
//! map version, so stores beside code need not expire a link. No unpublished
//! block, continuation, retained source or protected fetch permit is linked.
//!
//! Misses wait for reuse before paying for a link.
//! A conflicting fill spares a recently used link once. These are cost filters.
use super::*;
use crate::vm::invalidation::{ProofMapVersion, RunSerial, SelectionSerial};
use crate::vm::invalidation::{SourceGeneration, TlbGeneration};

const SLOTS: usize = 32;
const PAGED_SLOTS: usize = 1024;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum LinkPath {
    Twenty,
    Direct,
    Flat,
    Paged,
}

/// The resolver state a link names besides its address, per path
/// (`Execution::link_identity`); its variant is the link's path.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum LinkIdentity {
    Twenty,
    Direct {
        a20: bool,
    },
    /// The dispatcher's identity id and the Flat32 proof map's version.
    Flat {
        context: u64,
        version: ProofMapVersion,
    },
    Paged(PagedIdentity),
}

/// A paged link's identity: the paging identity id, the paged proof map's
/// version, the TLB generation and CR0 as the paged identity names it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct PagedIdentity {
    context: u64,
    version: ProofMapVersion,
    tlb: TlbGeneration,
    cr0: u32,
}

impl LinkIdentity {
    fn path(&self) -> LinkPath {
        match self {
            Self::Twenty => LinkPath::Twenty,
            Self::Direct { .. } => LinkPath::Direct,
            Self::Flat { .. } => LinkPath::Flat,
            Self::Paged(_) => LinkPath::Paged,
        }
    }

    /// The identity folded with `run`, for the slot's last miss (`seen`): a
    /// cost filter, the fold of the words the identity was once packed into.
    fn seen_tag(&self, run: RunSerial) -> u64 {
        let words = match *self {
            Self::Twenty => [0; 4],
            Self::Direct { a20 } => [u64::from(a20), 0, 0, 0],
            Self::Flat { context, version } => [context, version.get(), 0, 0],
            Self::Paged(p) => [p.context, p.version.get(), p.tlb.get(), u64::from(p.cr0)],
        };
        words
            .iter()
            .fold(run.get(), |tag, word| tag.rotate_left(16) ^ word)
    }
}

/// A turn's lookup inputs that choose the resolver.
pub(super) struct Lookup {
    pub(super) context: MachineContext,
    pub(super) physical: u64,
    pub(super) twenty: bool,
    pub(super) direct: bool,
    pub(super) retained: bool,
    pub(super) retry: bool,
    pub(super) paged: bool,
}

/// A consultation that found no link and may make one: the path, the lookup
/// inputs and the proof generation read before the full lookup.
#[derive(Clone, Copy)]
struct Miss {
    path: LinkPath,
    generation: SourceGeneration,
    context: MachineContext,
    physical: u64,
}

struct Link {
    rip: u64,
    physical: u64,
    run: RunSerial,
    generation: SourceGeneration,
    // Paged cost shortcut: unchanged stamped inputs since this hit/fill.
    selection: SelectionSerial,
    // Path and path-specific identity (`Execution::link_identity`).
    identity: LinkIdentity,
    context: MachineContext,
    mxcsr: u32,
    walk: BlockWalk,
    // Made or followed since it was last spared: a conflicting fill spares
    // it once instead of replacing it.
    used: bool,
    ir: Arc<IrBlock>,
    pages: Option<Arc<[(u32, u64)]>>,
}

// A link holds while its run, source generation, selection and proof-map
// version do (`follow_link`); a paged link's code pages stand in for the TLB
// generation, whose advance only makes them translate again (xj-zw2.5).
impl crate::vm::invalidation::Assumes for Link {
    const ASSUMES: crate::vm::invalidation::ClockSet = {
        use crate::vm::invalidation::Clock::{ProofMap, Run, Selection, Source};
        crate::vm::invalidation::ClockSet::of(&[Source, ProofMap, Selection, Run])
    };
}
pub(in crate::vm) const SUCCESSOR_LINKS_ASSUMES: crate::vm::invalidation::ClockSet =
    <Link as crate::vm::invalidation::Assumes>::ASSUMES;

// Optimization row: successor links.
#[derive(Default)]
pub(super) struct Links {
    slots: [Option<Link>; SLOTS],
    paged: Vec<Option<Link>>,
    paged_live: Vec<usize>,
    paged_seen: Vec<(u64, ProofMapVersion, u64)>,
    // Per slot, the IP, generation, and run and identity (folded) of the
    // last miss that made no link.
    seen: [(u64, SourceGeneration, u64); SLOTS],
    run: RunSerial,
    // Whether the protected proof maps may be linked: no fetch policy. Set
    // at each run's entry, before `on(Event::RunBoundary)`.
    pub(super) protected: bool,
    // The consultation whose full lookup this turn may link.
    pending: Option<Miss>,
    #[cfg(test)]
    pub(super) followed: u64,
    #[cfg(test)]
    pub(super) survived_tlb: u64,
    #[cfg(test)]
    pub(super) survived_store: u64,
    #[cfg(test)]
    pub(super) made: u64,
    #[cfg(test)]
    pub(super) cleared: u64,
    // Whether the block whose exit the next consultation follows ended in a
    // near RET, and the links followed after one (`return_witness.rs`).
    #[cfg(test)]
    pub(super) after_return: bool,
    #[cfg(test)]
    pub(super) returns: u64,
}

impl Links {
    #[cold]
    pub(super) fn flat_proves(
        &self,
        ir: &Arc<IrBlock>,
        version: ProofMapVersion,
        generation: SourceGeneration,
    ) -> bool {
        self.slots.iter().flatten().any(|link| {
            matches!(link.identity, LinkIdentity::Flat { version: held, .. } if held == version)
                && link.generation == generation
                && Arc::ptr_eq(&link.ir, ir)
        })
    }

    fn slot_mut(&mut self, path: LinkPath, index: usize) -> &mut Option<Link> {
        if path == LinkPath::Paged {
            &mut self.paged[index]
        } else {
            &mut self.slots[index]
        }
    }
    /// The run clock's invalidation entry point (xj-zw2.5,
    /// `vm::invalidation`): a new run, whose tag no earlier link matches, or
    /// a reset that drops every link. Every event has an arm; only the arms
    /// of events whose clocks include `Clock::Run` advance the run serial,
    /// which debug builds check. A link compares every other clock where it
    /// is followed (`follow_link`); the identity restarts that make the
    /// unpaged links unreachable drop them where they restart
    /// (`invalidate_translations`, `enter_context`). With a constant event
    /// `on` folds to the call of its arm.
    #[inline(always)]
    pub(super) fn on(&mut self, event: crate::vm::invalidation::Event) {
        use crate::vm::invalidation::Event;
        #[cfg(debug_assertions)]
        let before = self.run;
        match event {
            Event::RunBoundary => {
                if !self.paged_live.is_empty() {
                    self.release_paged();
                }
                self.run = self.run.next();
            }
            Event::Restore => self.clear(),
            // Compared where a link is followed: the source generation, the
            // selection serial and identity, the proof-map version, and a
            // paged link's pages.
            Event::CodeStore
            | Event::HostWrite
            | Event::Promotion
            | Event::Map
            | Event::Unmap
            | Event::Cr3Load
            | Event::Invlpg { .. }
            | Event::PagingControl
            | Event::Selection
            | Event::A20
            | Event::ProofEviction => {}
            // No input of a link: a live field reads its bytes when it runs,
            // and a link holds an interpreted block, no unit.
            Event::LivePatch
            | Event::Demotion
            | Event::UnitPublish
            | Event::UnitSuspend
            | Event::UnitRevive
            | Event::UnitRetire => {}
        }
        #[cfg(debug_assertions)]
        debug_assert!(
            crate::vm::invalidation::clocks(event).has(crate::vm::invalidation::Clock::Run)
                || self.run == before,
            "{event:?} advanced the run clock its table entry omits"
        );
    }
    /// Earlier runs cannot follow these links. Release their IR before proof
    /// eviction can mistake those references for active users.
    #[cold]
    #[inline(never)]
    fn release_paged(&mut self) {
        #[cfg(any(test, feature = "test-hooks"))]
        crate::vm::invalidation::refused(
            crate::vm::invalidation::Dependent::SuccessorLinks,
            self.paged_live.len() as u64,
        );
        for index in self.paged_live.drain(..) {
            self.paged[index] = None;
        }
    }
    /// Test-only: the links held now.
    #[cfg(any(test, feature = "test-hooks"))]
    fn held(&self) -> u64 {
        self.slots.iter().chain(self.paged.iter()).flatten().count() as u64
    }
    /// A compiled data reload retained its class and identity. The next
    /// target's segment assumptions still hold; normal entry checks retain
    /// the run, source, translation, proof-version and MXCSR guards.
    pub(super) fn retained_paged_load(
        &mut self,
        cpu: &CpuState,
        identity: u64,
        after: SelectionSerial,
    ) {
        if let Some(link) = self
            .paged
            .get_mut(paged_slot(cpu.rip))
            .and_then(Option::as_mut)
        {
            if link.rip == cpu.rip
                && matches!(link.identity, LinkIdentity::Paged(held)
                    if held.context == identity
                        && held.cr0 == cpu.legacy.cr0 & super::PAGED_IDENTITY_CR0)
            {
                link.selection = after;
            }
        }
    }

    pub(super) fn invalidate_unpaged(&mut self) {
        #[cfg(any(test, feature = "test-hooks"))]
        crate::vm::invalidation::refused(
            crate::vm::invalidation::Dependent::SuccessorLinks,
            self.slots.iter().flatten().count() as u64,
        );
        self.slots.iter_mut().for_each(|slot| *slot = None);
        #[cfg(test)]
        {
            self.cleared += 1;
        }
    }

    /// Drop the links of `path`, which a version advance made stale.
    #[cold]
    #[inline(never)]
    pub(super) fn drop_path(&mut self, path: LinkPath) {
        for slot in self.slots.iter_mut().chain(self.paged.iter_mut()) {
            if slot
                .as_ref()
                .is_some_and(|link| link.identity.path() == path)
            {
                #[cfg(any(test, feature = "test-hooks"))]
                crate::vm::invalidation::refused(
                    crate::vm::invalidation::Dependent::SuccessorLinks,
                    1,
                );
                *slot = None;
            }
        }
        if path == LinkPath::Paged {
            self.paged_live.clear();
        }
    }
    /// A link of `path` to `ir` in the first free slot (tests only).
    #[cfg(test)]
    pub(super) fn plant(&mut self, path: LinkPath, ir: &Arc<IrBlock>, context: MachineContext) {
        let slot = self.slots.iter_mut().find(|s| s.is_none()).unwrap();
        let identity = match path {
            LinkPath::Twenty => LinkIdentity::Twenty,
            LinkPath::Direct => LinkIdentity::Direct { a20: false },
            LinkPath::Flat => LinkIdentity::Flat {
                context: 0,
                version: ProofMapVersion::ZERO,
            },
            LinkPath::Paged => LinkIdentity::Paged(PagedIdentity {
                context: 0,
                version: ProofMapVersion::ZERO,
                tlb: TlbGeneration::ZERO,
                cr0: 0,
            }),
        };
        *slot = Some(Link {
            rip: ir.guest_start,
            physical: ir.guest_start,
            run: self.run,
            generation: SourceGeneration::ZERO,
            selection: SelectionSerial::ZERO,
            identity,
            context,
            mxcsr: 0,
            walk: BlockWalk::for_flat32(ir),
            used: true,
            ir: Arc::clone(ir),
            pages: None,
        });
    }
    /// The links of `path` (tests only).
    #[cfg(test)]
    pub(super) fn count(&self, path: LinkPath) -> usize {
        self.slots
            .iter()
            .chain(self.paged.iter())
            .flatten()
            .filter(|l| l.identity.path() == path)
            .count()
    }
    #[cold]
    #[inline(never)]
    pub(super) fn clear(&mut self) {
        #[cfg(any(test, feature = "test-hooks"))]
        crate::vm::invalidation::refused(
            crate::vm::invalidation::Dependent::SuccessorLinks,
            self.held(),
        );
        self.paged_live.clear();
        self.slots
            .iter_mut()
            .chain(self.paged.iter_mut())
            .for_each(|slot| *slot = None);
        self.run = self.run.next();
        #[cfg(test)]
        {
            self.cleared += 1;
        }
    }
}

// A test-only switch: the same dispatcher with every link refused, the
// reference the link witnesses compare against, and part of the reference
// mode (`Vm::set_reference_mode_for_test`).
#[cfg(any(test, feature = "test-hooks"))]
thread_local! {
    pub(super) static OFF: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}
#[inline(always)]
pub(super) fn off() -> bool {
    #[cfg(any(test, feature = "test-hooks"))]
    return OFF.with(std::cell::Cell::get);
    #[cfg(not(any(test, feature = "test-hooks")))]
    false
}

/// Whether the block ends in a near RET (`lift/legacy.rs`, `Ret`, with
/// or without imm16): the IP loaded from the stack (a twenty-bit model's
/// wrapped load included), SP written, then a jump to the loaded IP, with
/// no store after the load. An indirect near CALL pushes after it loads
/// its target, an indirect JMP writes no SP, and a far return or IRET
/// loads CS (a legacy operation, or a CS write after SP), so none of them
/// is a near return. This bears on cost only: a successor link is keyed
/// on the IP the RET popped, not on the block that made the transfer.
pub(in crate::vm) fn ends_near_return(ir: &IrBlock) -> bool {
    let mut ops = ir
        .ops
        .iter()
        .rev()
        .skip_while(|op| matches!(op, IrOp::Legacy(crate::legacy::LegacyOp::SharedWalk)));
    let (
        Some(IrOp::Jump {
            target: crate::ir::Val::Temp(ip),
        }),
        Some(IrOp::WriteReg {
            reg: crate::Reg::Rsp,
            ..
        }),
    ) = (ops.next(), ops.next())
    else {
        return false;
    };
    for op in ops {
        match op {
            IrOp::Load { dst, .. }
            | IrOp::Legacy(crate::legacy::LegacyOp::WrappedLoad { dst, .. })
                if dst == ip =>
            {
                return true;
            }
            IrOp::Store { .. } | IrOp::Legacy(crate::legacy::LegacyOp::WrappedStore { .. }) => {
                return false
            }
            _ => {}
        }
    }
    false
}

/// Whether the Machine dispatcher consults the successor links after
/// `ir` (`IrBlock::link_exit`): a direct exit or a near RET. Segmented far
/// candidates also carry the hint for compiled admission; their context
/// change suppresses interpreted successor links (decision-34 §7).
pub(in crate::vm) fn link_exit(ir: &IrBlock) -> bool {
    ir.ends_direct()
        || ends_near_return(ir)
        || (ir
            .legacy_context
            .is_some_and(|c| c.segment_class == crate::SegmentClass::Segmented)
            && ir
                .ops
                .last()
                .is_some_and(crate::interp::legacy::machine_jit::far_op))
}

// The derived comparison is out of line; a context is eight bytes.
#[inline(always)]
fn same_context(a: MachineContext, b: MachineContext) -> bool {
    a.segment_class == b.segment_class
        && a.generation == b.generation
        && a.regime == b.regime
        && a.default_operand_bits == b.default_operand_bits
        && a.default_address_bits == b.default_address_bits
        && a.stack_address_bits == b.stack_address_bits
        && a.cpl == b.cpl
        && a.paging_enabled == b.paging_enabled
}

// Fibonacci hashing: neighbouring block starts, a few bytes apart, spread
// over the slots.
fn slot(rip: u64) -> usize {
    (rip.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> (64 - SLOTS.trailing_zeros())) as usize
}

fn paged_slot(rip: u64) -> usize {
    (rip.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> (64 - PAGED_SLOTS.trailing_zeros())) as usize
}

impl Execution {
    /// The path a link may stand in for this turn's resolver, or none.
    fn link_path(&self, lookup: &Lookup) -> Option<LinkPath> {
        if lookup.twenty {
            // A retained twenty-bit page is checked against its bytes. Its
            // blocks live outside the shared cache and are never published;
            // under a fetch policy it keeps the shared resolver, whose blocks
            // a link would return unchanged, so this refusal shows only in
            // the link counters.
            (!lookup.retained).then_some(LinkPath::Twenty)
        } else if lookup.direct {
            (!lookup.retained && !lookup.retry).then_some(LinkPath::Direct)
        } else if !self.links.protected
            || self.instruction_retry.is_some()
            || self.task_switch_pending()
            || self.context_id == u64::MAX
        {
            None
        } else if lookup.paged {
            self.paging.is_some().then_some(LinkPath::Paged)
        } else {
            matches!(
                lookup.context.segment_class,
                crate::SegmentClass::Flat32 | crate::SegmentClass::Segmented
            )
            .then_some(LinkPath::Flat)
        }
    }

    /// The resolver state a link names besides its address.
    fn link_identity(&mut self, path: LinkPath, cpu: &CpuState) -> LinkIdentity {
        match path {
            LinkPath::Twenty => LinkIdentity::Twenty,
            LinkPath::Direct => LinkIdentity::Direct {
                a20: cpu.legacy.a20_enabled != 0,
            },
            LinkPath::Flat => LinkIdentity::Flat {
                context: self.context_id,
                version: self.flat32.version(),
            },
            LinkPath::Paged => LinkIdentity::Paged(self.paged_identity(cpu)),
        }
    }

    fn paged_identity(&mut self, cpu: &CpuState) -> PagedIdentity {
        let state = self.paging.as_deref_mut().unwrap();
        PagedIdentity {
            context: state.context_id,
            version: state.version(),
            tlb: state.tlb.get_mut().generation,
            cr0: cpu.legacy.cr0 & super::PAGED_IDENTITY_CR0,
        }
    }

    /// The block a successor link holds for this turn's lookup, or whether
    /// the block its full lookup returns may be linked (`record_link`).
    #[inline(never)]
    pub(super) fn follow_link(
        &mut self,
        vm: &Vm,
        cpu: &CpuState,
        lookup: Lookup,
    ) -> Result<(Arc<IrBlock>, BlockWalk), bool> {
        #[cfg(feature = "test-hooks")]
        if self.event_at.is_some_and(|(rip, ..)| rip == cpu.rip) {
            self.fire_event_at(vm);
        }
        let Some(path) = self.link_path(&lookup) else {
            return Err(false);
        };
        if path == LinkPath::Paged {
            return self.follow_paged_link(vm, cpu, lookup);
        }
        // After this turn's `handle_smc`.
        let generation = vm.cache.proof_generation();
        let identity = self.link_identity(path, cpu);
        let run = self.links.run;
        let index = slot(cpu.rip);
        #[cfg(any(test, feature = "test-hooks"))]
        if let Some(link) = &self.links.slots[index] {
            if link.rip == cpu.rip
                && link.identity.path() == path
                && (link.run != run || link.generation != generation || link.identity != identity)
            {
                crate::vm::invalidation::refused(
                    crate::vm::invalidation::Dependent::SuccessorLinks,
                    1,
                );
            }
        }
        let Some(link) = self.links.slots[index].as_mut().filter(|link| {
            link.rip == cpu.rip
                && link.physical == lookup.physical
                && link.run == run
                && link.generation == generation
                && link.mxcsr == cpu.mxcsr
                && link.identity == identity
                // Redundant today: a real-mode Direct context follows from the
                // model (cpl 0, 16-bit caches), the twenty-bit context is a
                // constant, and a protected or paged context follows from its
                // identity (`Execution::context_id`). Kept as the resolver's
                // own input.
                && same_context(link.context, lookup.context)
        }) else {
            // A successor is linked on its second miss under one
            // generation and identity: code whose stores advance the
            // generation, or whose TLB or proof map turns over, every
            // iteration, or that runs once, makes no link it cannot follow.
            // One miss is remembered per slot: two unlinked successors that
            // share a slot and miss in turn, such as a RET's changing
            // targets and a direct successor, keep each other from linking.
            // That costs a full lookup per visit, never a wrong block.
            let tag = identity.seen_tag(run);
            let seen = (cpu.rip, generation, tag);
            if self.links.seen[index] != seen {
                self.links.seen[index] = seen;
                return Err(false);
            }
            self.links.pending = Some(Miss {
                path,
                generation,
                context: lookup.context,
                physical: lookup.physical,
            });
            return Err(true);
        };
        link.used = true;
        let found = (Arc::clone(&link.ir), link.walk);
        probe!(LINKS);
        #[cfg(any(test, feature = "test-hooks"))]
        crate::vm::invalidation::kept(crate::vm::invalidation::Dependent::SuccessorLinks);
        #[cfg(test)]
        {
            self.links.followed += 1;
            self.links.returns += u64::from(self.links.after_return);
        }
        Ok(found)
    }

    #[inline(never)]
    pub(super) fn follow_paged_link(
        &mut self,
        vm: &Vm,
        cpu: &CpuState,
        lookup: Lookup,
    ) -> Result<(Arc<IrBlock>, BlockWalk), bool> {
        debug_assert_eq!(self.link_path(&lookup), Some(LinkPath::Paged));
        let path = LinkPath::Paged;
        let index = paged_slot(cpu.rip);
        // Test-only: the link of this IP was found stale on a clock it
        // assumes, and is checked again or dropped (its pages stand in for
        // the TLB generation).
        #[cfg(any(test, feature = "test-hooks"))]
        let mut stale = false;
        if let Some(link) = self.links.paged.get_mut(index).and_then(Option::as_mut) {
            let state = self.paging.as_mut().unwrap();
            let LinkIdentity::Paged(held) = link.identity else {
                unreachable!("a paged slot holds a paged link")
            };
            #[cfg(any(test, feature = "test-hooks"))]
            if link.rip == cpu.rip
                && (link.run != self.links.run
                    || link.selection != self.recent.selection
                    || link.generation != vm.cache.proof_generation()
                    || held.version != state.version())
            {
                stale = true;
                crate::vm::invalidation::refused(
                    crate::vm::invalidation::Dependent::SuccessorLinks,
                    1,
                );
            }
            // A selection serial covers every stamped input. Neither the
            // source map nor a fetched translation moved: reconciliation
            // would leave this identity and proof unchanged.
            if held.tlb == state.tlb.get_mut().generation
                && link.selection == self.recent.selection
                && link.rip == cpu.rip
                && link.run == self.links.run
                && link.generation == vm.cache.proof_generation()
                && held.version == state.version()
                && link.mxcsr == cpu.mxcsr
            {
                debug_assert!(same_context(link.context, lookup.context));
                debug_assert_eq!(held.context, state.context_id);
                debug_assert_eq!(held.cr0, cpu.legacy.cr0 & PAGED_IDENTITY_CR0);
                link.used = true;
                let found = (Arc::clone(&link.ir), link.walk);
                state.transaction = None;
                state.linked(&found.0);
                probe!(LINKS);
                #[cfg(any(test, feature = "test-hooks"))]
                crate::vm::invalidation::kept(crate::vm::invalidation::Dependent::SuccessorLinks);
                #[cfg(test)]
                {
                    self.links.followed += 1;
                    self.links.returns += u64::from(self.links.after_return);
                }
                return Ok(found);
            }
            let tlb = state.tlb.get_mut();
            // A missing entry needs the resolver's walk. Keep the link
            // instead of refilling it after every data eviction.
            if held.tlb != tlb.generation
                && link.rip == cpu.rip
                && link.run == self.links.run
                && link.pages.as_ref().is_some_and(|pages| {
                    pages.iter().any(|&(linear, _)| !tlb.contains_page(linear))
                })
            {
                return Err(false);
            }
        }
        let selection = self.paging_selection();
        let generation = self.paging.as_mut().unwrap().reconcile_link(
            vm,
            cpu,
            lookup.context.segment_class,
            selection,
        );
        let identity = self.paged_identity(cpu);
        let run = self.links.run;
        if self.links.paged.is_empty() {
            self.links.paged.resize_with(PAGED_SLOTS, || None);
            self.links
                .paged_seen
                .resize(PAGED_SLOTS, (0, ProofMapVersion::ZERO, 0));
        }
        let Some(link) = self.links.paged[index].as_mut().filter(|link| {
            let LinkIdentity::Paged(held) = link.identity else {
                unreachable!("a paged slot holds a paged link")
            };
            link.rip == cpu.rip
                && link.run == run
                && link.mxcsr == cpu.mxcsr
                && (held == identity
                    || (held.context == identity.context
                        && held.version == identity.version
                        && held.cr0 == identity.cr0
                        && link.pages.as_ref().is_some_and(|pages| {
                            let tlb = self.paging.as_mut().unwrap().tlb.get_mut();
                            pages.iter().all(|&(linear, bus)| {
                                tlb.fetch_hit(cpu, linear).is_some_and(|physical| {
                                    crate::legacy::physical_span(
                                        cpu,
                                        u32::MAX,
                                        u64::from(physical),
                                        1,
                                    )
                                    .0 == bus
                                })
                            })
                        })))
        }) else {
            let tag = identity.context
                ^ u64::from(identity.cr0).rotate_left(16)
                ^ run.get().rotate_left(32);
            let seen = (cpu.rip, identity.version, tag);
            if self.links.paged_seen[index] != seen {
                self.links.paged_seen[index] = seen;
                return Err(false);
            }
            self.links.pending = Some(Miss {
                path,
                generation,
                context: lookup.context,
                physical: lookup.physical,
            });
            return Err(true);
        };
        #[cfg(test)]
        {
            self.links.survived_tlb += u64::from(
                matches!(link.identity, LinkIdentity::Paged(held) if held.tlb != identity.tlb),
            );
            self.links.survived_store +=
                u64::from(path == LinkPath::Paged && link.generation != generation);
        }
        link.generation = generation;
        link.selection = self.recent.selection;
        // The paging identity derives every MachineContext field.
        debug_assert!(same_context(link.context, lookup.context));
        // The filter found every other field equal.
        link.identity = LinkIdentity::Paged(identity);
        link.used = true;
        let found = (Arc::clone(&link.ir), link.walk);
        if path == LinkPath::Paged {
            // As `resolve_paged`: no operand transaction survives into
            // another block, and the block is the one the resolve would
            // have returned from its proof (`paging::State::holds`).
            let state = self.paging.as_mut().unwrap();
            state.transaction = None;
            state.linked(&found.0);
        }
        probe!(LINKS);
        #[cfg(any(test, feature = "test-hooks"))]
        if !stale {
            crate::vm::invalidation::kept(crate::vm::invalidation::Dependent::SuccessorLinks);
        }
        #[cfg(test)]
        {
            self.links.followed += 1;
            self.links.returns += u64::from(self.links.after_return);
        }
        Ok(found)
    }

    /// Link the published block a full lookup returned, unless the slot holds
    /// a live link made or followed since it was last spared.
    #[cold]
    #[inline(never)]
    pub(super) fn record_link(
        &mut self,
        vm: &Vm,
        cpu: &CpuState,
        resolved: &Result<(Arc<IrBlock>, BlockWalk), Exit>,
    ) {
        let Some(Miss {
            path,
            generation,
            context,
            physical,
        }) = self.links.pending.take()
        else {
            return;
        };
        let Ok((ir, walk)) = resolved else {
            return;
        };
        let walk = *walk;
        let run = self.links.run;
        let index = if path == LinkPath::Paged {
            paged_slot(cpu.rip)
        } else {
            slot(cpu.rip)
        };
        if let Some(link) = self
            .links
            .slot_mut(path, index)
            .as_mut()
            .filter(|link| link.run == run && link.generation == generation && link.used)
        {
            link.used = false;
            return;
        }
        // Only a published block is linked: the shared cache or the proof map
        // holds this very block, and with it the source tags.
        let published = match path {
            LinkPath::Twenty | LinkPath::Direct => {
                let a20 = path == LinkPath::Direct && cpu.legacy.a20_enabled != 0;
                matches!(
                    vm.cache.get_for_dispatch(BlockKey::machine_direct(physical, cpu.mxcsr, a20), false),
                    Some(CachedBlock::Interpreted(cached)) if Arc::ptr_eq(&cached, ir)
                )
            }
            LinkPath::Flat => self.flat32.holds(ir),
            LinkPath::Paged => self.paging.as_ref().is_some_and(|state| state.holds(ir)),
        };
        if !published {
            return;
        }
        let pages = if path == LinkPath::Paged {
            let Some(pages) =
                self.paging
                    .as_mut()
                    .unwrap()
                    .link_pages(cpu, context, self.owner_id, ir)
            else {
                return;
            };
            Some(pages)
        } else {
            None
        };
        let identity = self.link_identity(path, cpu);
        #[cfg(test)]
        {
            self.links.made += 1;
        }
        if path == LinkPath::Paged && self.links.paged[index].is_none() {
            self.links.paged_live.push(index);
        }
        *self.links.slot_mut(path, index) = Some(Link {
            rip: cpu.rip,
            physical,
            run,
            generation,
            selection: self.recent.selection,
            identity,
            context,
            mxcsr: cpu.mxcsr,
            walk,
            used: true,
            ir: Arc::clone(ir),
            pages,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each named field of a link identity takes part in its equality and
    /// its miss tag; the variant is the path.
    #[test]
    fn link_identity_names_each_field() {
        let paged = PagedIdentity {
            context: 1,
            version: ProofMapVersion::new(2),
            tlb: TlbGeneration::new(3),
            cr0: 4,
        };
        let flat = LinkIdentity::Flat {
            context: 1,
            version: ProofMapVersion::new(2),
        };
        let all = [
            LinkIdentity::Twenty,
            LinkIdentity::Direct { a20: true },
            flat,
            LinkIdentity::Paged(paged),
        ];
        let paths = [
            LinkPath::Twenty,
            LinkPath::Direct,
            LinkPath::Flat,
            LinkPath::Paged,
        ];
        for (i, a) in all.iter().enumerate() {
            assert_eq!(a.path(), paths[i]);
            for (j, b) in all.iter().enumerate() {
                assert_eq!(a == b, i == j);
            }
        }
        let run = RunSerial::new(9);
        for (base, changed) in [
            (all[1], LinkIdentity::Direct { a20: false }),
            (
                flat,
                LinkIdentity::Flat {
                    context: 5,
                    version: ProofMapVersion::new(2),
                },
            ),
            (
                flat,
                LinkIdentity::Flat {
                    context: 1,
                    version: ProofMapVersion::new(5),
                },
            ),
            (
                all[3],
                LinkIdentity::Paged(PagedIdentity {
                    context: 5,
                    ..paged
                }),
            ),
            (
                all[3],
                LinkIdentity::Paged(PagedIdentity {
                    version: ProofMapVersion::new(5),
                    ..paged
                }),
            ),
            (
                all[3],
                LinkIdentity::Paged(PagedIdentity {
                    tlb: TlbGeneration::new(5),
                    ..paged
                }),
            ),
            (
                all[3],
                LinkIdentity::Paged(PagedIdentity { cr0: 5, ..paged }),
            ),
        ] {
            assert_ne!(base, changed);
            assert_ne!(base.seen_tag(run), changed.seen_tag(run), "{changed:?}");
            assert_ne!(base.seen_tag(run), base.seen_tag(run.next()));
        }
    }

    #[test]
    fn earlier_run_links_release_ir_before_proof_eviction() {
        let mut vm = Vm::new(crate::VmConfig::flat(0x10000));
        vm.set_cpu_model(crate::CpuModel::I80386);
        vm.map(0, 0x10000, crate::Prot::RWX, crate::RegionKind::Ram)
            .unwrap();
        vm.write_bytes(0x1000, &[0x43, 0xeb, 0xfd]).unwrap();
        vm.write_bytes(0x8000, &0x9007u32.to_le_bytes()).unwrap();
        for page in 0..16u32 {
            vm.write_bytes(
                0x9000 + u64::from(page) * 4,
                &((page << 12) | 7).to_le_bytes(),
            )
            .unwrap();
        }
        let mut cpu = vm.new_vcpu();
        cpu.cpu.rip = 0x1000;
        cpu.cpu.cs = 8;
        cpu.cpu.ds = 16;
        cpu.cpu.ss = 16;
        cpu.cpu.legacy.cr0 = 0x80000001;
        cpu.cpu.legacy.cr3 = 0x8000;
        for (i, cache) in cpu.cpu.legacy.segments[..4].iter_mut().enumerate() {
            cache.base = 0;
            cache.limit = u32::MAX;
            cache.attributes = if i == 0 { 0x409b } else { 0x4093 };
        }
        cpu.run_steps(&vm, 200, StepOptions::default()).unwrap();
        let execution = cpu.legacy_execution.as_mut().unwrap();
        assert_ne!(execution.links.followed, 0);
        let held: Vec<_> = execution
            .links
            .paged
            .iter()
            .flatten()
            .map(|link| (Arc::downgrade(&link.ir), Arc::strong_count(&link.ir)))
            .collect();
        assert!(!held.is_empty());
        assert_eq!(execution.links.paged_live.len(), held.len());
        cpu.run_steps(&vm, 2, StepOptions::default()).unwrap();
        let execution = cpu.legacy_execution.as_mut().unwrap();
        assert!(execution.links.paged_live.is_empty());
        assert!(execution.links.paged.iter().all(Option::is_none));
        for (ir, references) in &held {
            assert_eq!(ir.strong_count(), references - 1);
        }
        execution.invalidate_paging();
        assert!(held.iter().all(|(ir, _)| ir.upgrade().is_none()));
        cpu.run_steps(&vm, 200, StepOptions::default()).unwrap();
        let execution = cpu.legacy_execution.as_mut().unwrap();
        let held: Vec<_> = execution
            .links
            .paged
            .iter()
            .flatten()
            .map(|link| Arc::downgrade(&link.ir))
            .collect();
        assert!(!held.is_empty());
        execution.invalidate_paging();
        assert!(held.iter().all(|ir| ir.upgrade().is_none()));
    }
}
