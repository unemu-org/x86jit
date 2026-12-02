//! Internal Machine translation boundary (paging design §§3.1–3.4, spec §17.10).
//! A functional TLB shares its proof generation with paged instruction sources.
use super::*;
use crate::fault::{
    AddressPrecision, AddressSpace, ErrorCode, FaultAddress, FaultCause, FaultClass, FaultMetadata,
    FaultOrigin, FaultPath, Knowledge, MemoryEffects, PagingWalk, PagingWalkLevel,
    RegisterProgress,
};

use crate::vm::invalidation::Event;

const PRESENT: u32 = 1;
const WRITE: u32 = 2;
const USER: u32 = 4;
const ACCESSED: u32 = 0x20;
const DIRTY: u32 = 0x40;
const FRAME: u32 = 0xffff_f000;
const IDENTITY: u32 = FRAME | PRESENT | WRITE | USER;

/// Storage exists only in the paged adapter; PG=0 still carries `()`.
#[derive(Default)]
pub(crate) struct AdapterState<'a> {
    pub(super) transaction: Option<&'a std::cell::RefCell<Transaction>>,
    pub(super) tlb: Option<&'a std::cell::RefCell<Tlb>>,
    pub(super) fast_operand: Option<FastOperand>,
    /// A strict lane's access found no proved window (`FastOperand::strict`).
    pub(super) fast_missed: Cell<bool>,
}

/// The pages a `tlb_lane` has translated. A later access to one reuses its
/// translation, as the transaction's plans reuse theirs (`plan`): a store
/// never depends on a TLB entry that a later walk of the lane replaced, and
/// the frame's slots, the descriptors of one table page and the TSS fields
/// cost one translation each.
// Optimization row: paged fast lanes.
#[derive(Default)]
struct LaneWindows {
    pages: [Option<LanePage>; 8],
    len: usize,
    stored: bool,
    /// The TLB slots the lane's translations may have changed, as they were,
    /// and the generation: a lane that replays puts them back, so that the
    /// transaction path meets the TLB, stale entries included, that it would
    /// have met (SDM Vol 3A §5.10.2: a stale entry may still be used).
    saved: [Option<(usize, Option<Entry>)>; 8],
    generation: crate::vm::invalidation::TlbGeneration,
}

/// One translated page of a `tlb_lane`, with the rights it was proved for.
#[derive(Clone, Copy)]
struct LanePage {
    page: u32,
    frame: u32,
    /// Proved for writes: write permission and PTE.D (`lane_proof`).
    write: bool,
    supervisor: bool,
}

/// What a `tlb_lane` access does with its window.
#[derive(Clone, Copy, PartialEq, Eq)]
enum LaneAccess {
    Read,
    Probe,
    Store,
}

#[cfg(debug_assertions)]
thread_local! {
    /// A strict lane committed its descriptor's accessed bit (`strict_lane`).
    static LANE_COMMITTED: Cell<bool> = const { Cell::new(false) };
}

/// RAM proved before execution from existing TLB entries, for an access of
/// one privilege and kind. A write window also admits reads of its bytes.
#[derive(Clone, Copy)]
struct Window {
    linear: u64,
    bus: u64,
    size: u8,
    write: bool,
    supervisor: bool,
}

/// The proved operand windows of one instruction: the scalar operand, or a
/// segment load's descriptor and a far transfer's stack frame. A strict
/// (system-lane) instruction stops at the first access outside its windows,
/// before any window write, and replays on the transaction path. Its only
/// earlier commit is the descriptor's accessed-bit CAS (`strict_lane`).
///
/// A non-strict operand is installed only by a `Fast` instruction's first
/// access (`access_operand`), whose class (`classify`) admits operations that
/// make no system (`Supervisor`) or task-stage (`AddressKeyed`) access; those
/// views assert that they never meet one.
#[derive(Clone, Copy)]
pub(crate) struct FastOperand {
    windows: [Option<Window>; 2],
    strict: bool,
    /// A strict lane that proves each access when it is made, through the
    /// TLB and the pages it already translated (`lane_window`), instead of
    /// from the two windows (`tlb_lane`). It makes no descriptor CAS.
    tlb: bool,
    /// Whether this lane uses the view; cached in the operand's padding so
    /// strict saved-window accesses keep one eligibility test.
    view: bool,
}

impl FastOperand {
    /// A system lane's descriptor and frame windows (`strict_lane`).
    pub(super) fn is_strict(&self) -> bool {
        self.strict
    }

    /// The strict lane of `tlb_lane`, proved access by access.
    pub(super) fn proves_each_access(&self) -> bool {
        self.tlb
    }

    /// Every access proved from the TLB when it is made (`tlb_lane`).
    const fn each_access() -> Self {
        Self {
            windows: [None, None],
            strict: true,
            tlb: true,
            view: true,
        }
    }

    pub(super) fn single(
        linear: u64,
        bus: u64,
        size: u8,
        access: AccessKind,
        cpu: &CpuState,
    ) -> Self {
        Self {
            windows: [
                Some(Window {
                    linear,
                    bus,
                    size,
                    write: access == AccessKind::Write,
                    supervisor: cpu.legacy.cpl != 3,
                }),
                None,
            ],
            strict: false,
            tlb: false,
            view: true,
        }
    }

    #[inline(always)]
    fn window<const ROUTED: bool, const ORDER: u8>(
        &self,
        cpu: &CpuState,
        mem: &impl LegacyMemory<ROUTED, ORDER>,
        linear: u64,
        size: u8,
        write: bool,
    ) -> Option<&Window> {
        let supervisor = cpu.legacy.cpl != 3 || mem.supervisor();
        let fits = |w: &Window| {
            w.supervisor == supervisor
                && (w.write || !write)
                && linear >= w.linear
                && linear + u64::from(size) <= w.linear + u64::from(w.size)
        };
        if let Some(w) = self.windows[0].as_ref().filter(|w| fits(w)) {
            return Some(w);
        }
        self.second_window(mem, fits)
    }

    #[cold]
    #[inline(never)]
    fn second_window<const ROUTED: bool, const ORDER: u8>(
        &self,
        mem: &impl LegacyMemory<ROUTED, ORDER>,
        fits: impl Fn(&Window) -> bool,
    ) -> Option<&Window> {
        let found = self.windows[1].as_ref().filter(|w| fits(w));
        if found.is_none() {
            // A non-strict operand covers the whole access set of the
            // instructions of the `Fast` class (`classify`); no system access.
            debug_assert!(self.strict, "an access outside the proved operand");
            // A lane proved access by access has no windows: its caller
            // proves the access (`lane_access`).
            if self.strict && !self.tlb {
                mem.fast_miss();
            }
        }
        found
    }
}

impl Window {
    fn bus(&self, linear: u64) -> u64 {
        self.bus + (linear - self.linear)
    }

    fn failure(&self, cpu: &mut CpuState, trap: MemTrap, access: AccessKind, value: u64) -> Exit {
        let StepResult::Exit(exit) =
            trap_out(cpu, cpu.rip, trap, self.bus, self.size, access, value).into_step()
        else {
            unreachable!()
        };
        crate::fault::qualify_legacy_bus(exit, self.linear, self.bus)
    }
}

/// The access of a lane proved access by access (`tlb_lane`), which its
/// operand's windows (none) did not cover; for any other lane, the miss that
/// `FastOperand::window` has already reported.
#[cold]
#[inline(never)]
fn lane_access<const ROUTED: bool, const ORDER: u8>(
    cpu: &mut CpuState,
    mem: &impl LegacyMemory<ROUTED, ORDER>,
    linear: u64,
    size: u8,
    access: LaneAccess,
) -> Result<Window, Exit> {
    if mem
        .fast_operand()
        .is_some_and(FastOperand::proves_each_access)
    {
        if let Some(window) = lane_window(cpu, mem, linear, size, access) {
            return Ok(window);
        }
    }
    Err(fast_miss_exit(cpu))
}

/// `read` outside the operand's windows (`lane_access`).
#[cold]
#[inline(never)]
fn lane_read<const ROUTED: bool, const ORDER: u8>(
    cpu: &mut CpuState,
    mem: &impl LegacyMemory<ROUTED, ORDER>,
    addr: u64,
    size: u8,
) -> Result<u64, Exit> {
    let window = lane_access(cpu, mem, addr, size, LaneAccess::Read)?;
    mem.raw()
        .read(window.bus(addr), size)
        .map_err(|trap| window.failure(cpu, trap, AccessKind::Read, 0))
}

/// `write` outside the operand's windows (`lane_access`).
#[cold]
#[inline(never)]
fn lane_write<const ROUTED: bool, const ORDER: u8>(
    cpu: &mut CpuState,
    mem: &impl LegacyMemory<ROUTED, ORDER>,
    addr: u64,
    size: u8,
    value: u64,
) -> Result<(), Exit> {
    let window = lane_access(cpu, mem, addr, size, LaneAccess::Store)?;
    let value = value & mask(size);
    let bus = window.bus(addr);
    mem.raw()
        .write(bus, value, size)
        .map_err(|trap| window.failure(cpu, trap, AccessKind::Write, value))?;
    mem.note_write(bus, size);
    Ok(())
}

/// The window of one `tlb_lane` access: through a page the lane translated
/// already, or one it translates as `plan` does, through `translate_linear`
/// (a TLB hit, or a walk that sets A and fills the entry, as the transaction
/// preview's walk would). The access must lie in one page and in RAM, a
/// write needs D already set, and a probe no registered code. Anything else, a fault
/// included, is a miss: the lane replays on the transaction path, which
/// repeats the same walks. A store needs no new translation: every lane
/// probes its frame first. Host fault recovery is off (`tlb_lane_admits`),
/// so RAM needs no write probe (`Memory::probe_write`).
#[cold]
#[inline(never)]
fn lane_window<const ROUTED: bool, const ORDER: u8>(
    cpu: &mut CpuState,
    mem: &impl LegacyMemory<ROUTED, ORDER>,
    linear: u64,
    size: u8,
    access: LaneAccess,
) -> Option<Window> {
    let found = lane_proof(cpu, mem, linear, size, access);
    if found.is_none() {
        mem.fast_miss();
    }
    found
}

fn lane_proof<const ROUTED: bool, const ORDER: u8>(
    cpu: &mut CpuState,
    mem: &impl LegacyMemory<ROUTED, ORDER>,
    linear: u64,
    size: u8,
    access: LaneAccess,
) -> Option<Window> {
    let cell = mem.tlb()?;
    if size == 0 || linear > u64::from(u32::MAX) || u64::from(size) > 0x1000 - (linear & 0xfff) {
        return None;
    }
    // SDM Vol 3A §5.6.1 p. 5-33; 80386 PRM §6.5 p. 6-22: implicit table,
    // TSS and inner-stack accesses are supervisor at any CPL (`plan`).
    let privilege = if cpu.legacy.cpl == 3 && !mem.supervisor() {
        Privilege::User
    } else {
        Privilege::Supervisor
    };
    let supervisor = privilege == Privilege::Supervisor;
    let write = access != LaneAccess::Read;
    let page = (linear >> 12) as u32;
    let known = {
        let tlb = cell.borrow();
        let lane = &tlb.lane;
        // Before a store, a page whose entry a later walk of the lane
        // replaced is translated again, as the preview's next access to it
        // would be; after one, the committing phase reuses its plans.
        let present = tlb.entries[Tlb::index(linear as u32)].is_some_and(|e| e.page == page);
        lane.pages[..lane.len]
            .iter()
            .flatten()
            .copied()
            .find(|p| p.page == page && p.supervisor == supervisor && (p.write || !write))
            .filter(|_| present || lane.stored)
    };
    let frame = if let Some(known) = known {
        known.frame
    } else {
        {
            let lane = &cell.borrow().lane;
            debug_assert!(!lane.stored, "a TLB lane proved an access after a store");
            if lane.stored || lane.len == lane.pages.len() {
                return None;
            }
        }
        let kind = if write {
            AccessKind::Write
        } else {
            AccessKind::Read
        };
        let held = cell.borrow().entries[Tlb::index(linear as u32)].is_some_and(|e| {
            e.page == page
                && permitted(cpu, kind, privilege, e.rights)
                && (!write || e.translation.pte & DIRTY != 0)
        });
        if !held && walk_faults(cpu, mem, linear as u32, kind, privilege) {
            return None;
        }
        {
            let tlb = &mut *cell.borrow_mut();
            let index = Tlb::index(linear as u32);
            let lane = &mut tlb.lane;
            if !lane.saved.iter().flatten().any(|(at, _)| *at == index) {
                let at = lane.len;
                lane.saved[at] = Some((index, tlb.entries[index]));
            }
        }
        let t = translate_linear(cpu, mem, linear as u32, size, kind, privilege, true).ok()?;
        // 80386 PRM §5.2.4.3 p. 5-10: D is set by the first write, which
        // the transaction path performs after its preview (`finish_plan`).
        if write && t.pte & DIRTY == 0 {
            return None;
        }
        let lane = &mut cell.borrow_mut().lane;
        let at = lane.len;
        lane.pages[at] = Some(LanePage {
            page,
            frame: t.physical & FRAME,
            write,
            supervisor,
        });
        lane.len += 1;
        t.physical & FRAME
    };
    let physical = u64::from(frame | (linear as u32 & 0xfff));
    let (bus, part) = legacy::physical_span(cpu, mem.physical_mask(), physical, size);
    let memory = &mem.raw().0;
    if part != size
        || memory.region_kind(bus, size) != Ok(crate::RegionKind::Ram)
        // A hint, so only before the lane's first store, which its probes
        // precede: another vCPU can tag the page or open a lift's window
        // (`CodeCover`) at any time. A store into code is observed and
        // noted as it is made.
        || (access == LaneAccess::Probe
            && memory.is_code_page(bus >> 12)
            && memory.code_covered(bus, u64::from(size)))
    {
        return None;
    }
    if access == LaneAccess::Store {
        cell.borrow_mut().lane.stored = true;
    }
    Some(Window {
        linear,
        bus,
        size,
        write,
        supervisor,
    })
}

/// Whether the walk of `linear` for `access` at `privilege` would fault: a
/// table entry not present, or rights that refuse the access (the tests of
/// `translate_linear`). A lane takes such an access as a miss before it
/// walks, without making the fault, whose exit carries boxed metadata: the
/// transaction path then makes it, once. The table reads have no effect.
fn walk_faults<const ROUTED: bool, const ORDER: u8>(
    cpu: &mut CpuState,
    mem: &impl LegacyMemory<ROUTED, ORDER>,
    linear: u32,
    access: AccessKind,
    privilege: Privilege,
) -> bool {
    // 80386 PRM §5.2, Figs. 5-8–10 pp. 5-7–9: two levels, 4 KiB frames.
    let pde_address = (cpu.legacy.cr3 & FRAME) + 4 * (linear >> 22);
    let Ok(pde) = table_read(cpu, mem, linear, pde_address, PagingWalkLevel::Directory) else {
        return true;
    };
    if pde & PRESENT == 0 {
        return true;
    }
    let pte_address = (pde & FRAME) + 4 * ((linear >> 12) & 0x3ff);
    let Ok(pte) = table_read(cpu, mem, linear, pte_address, PagingWalkLevel::Table) else {
        return true;
    };
    pte & PRESENT == 0 || !permitted(cpu, access, privilege, pde & pte)
}

/// The stop of a strict lane's unproved access; never leaves the lane.
#[cold]
pub(super) fn fast_miss_exit(cpu: &CpuState) -> Exit {
    refusal(cpu, crate::UnsupportedSystemOperation::LegacyExecution)
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Entry {
    page: u32,
    translation: Translation,
    rights: u32,
    /// An instruction fetch used this translation, so retained source proofs
    /// may depend on it.
    fetched: bool,
}

/// The per-vCPU TLB's entries (decision-32 Q3). The architecture fixes no
/// size: software "should not rely on the existence of TLBs or on the
/// retention of TLB entries" (SDM Vol 3A §5.10.2.2 p. 5-43), so any size, and
/// any replacement, is a correct TLB. 256 entries cover 1 MiB of 4 KiB pages.
pub(crate) const TLB_ENTRIES: usize = 256;
const _: () = assert!(TLB_ENTRIES.is_power_of_two());

/// Per-segment inputs of the paged class predicate (decision-20). These
/// memoize classification, never an access verdict: operands read live caches.
///
/// While `valid`, `bits` is the contribution of the live state's six caches,
/// CPL, EFLAGS.VM and CR0.PE, all of the class's inputs that a guest can
/// change (SDM Vol 3A §§2.3, 2.5, 3.4.3, 6.5). Only these keep it current:
/// - `loaded`: a DS, ES, FS or GS load that a paged walk
///   (`LegacyOp::LoadSegment`) or the compiled protected-mode load helper
///   (`machine_segment_paged`) completes. A compiled V86 load keeps every
///   contribution (`virtual8086_cache`), though not the cache kept here.
/// - `refresh_code`, `refresh`: what else a paged singleton completes: far
///   transfers, gates, IRET, SS loads, task switches, MOV CR0 and LMSW
///   (`execute_far_fast`, `Vcpu::execute_paged`); and a run entry with a
///   state other than the validated one, so every embedder edit or restore
///   (`Execution::sync_for_context`).
///
/// Every other path that writes these inputs, and every path that may have
/// written some of them and then failed, invalidates
/// (`Execution::forget_segment_classes`, `forget_paged_selection`):
/// - CR0.PG clear, where loads are not observed: the walk that cleared it
///   (the dispatcher's unpaged reselection) and an unpaged run entry
///   (`sync_for_context`).
/// - a paged walk that ends in an exit, after loads that stay completed or
///   in a lane that was undone, the interpreted rest of a compiled block
///   included (`Execution::paged_walk_failed`).
/// - the delivery of an exception, interrupt, NMI or single-step trap,
///   through a gate or a task (`Vcpu::finish_legacy_event`), and one that
///   fails or waits for a bus handoff (`Vcpu::deliver_legacy_event`).
/// - a reselection whose live state has no context
///   (`Vcpu::reselect_paged_context`).
/// - a handoff served inside the run (`Vcpu::reselect_after_handoff`).
/// - the dispatcher's identities restarting, after a CR3 load or an epoch
///   rollover (`Execution::invalidate_translations`).
/// - an A20 change, also one applied inside the run: no input of the class,
///   but a retained load trusts the bits for the selected identity, which
///   names the line (`Execution::a20_changed`).
/// - reset (`Execution::reset_execution_state`).
// Optimization row: segment classes.
#[derive(Default)]
pub(crate) struct SegmentClasses {
    caches: [legacy::SegmentCache; 6],
    bits: u64,
    cpl: u8,
    valid: bool,
}
impl SegmentClasses {
    // SDM Vol 3A §3.4.5: descriptor size, type and inclusive limit.
    fn contribution(cache: &legacy::SegmentCache, index: usize, cpl: u8) -> u8 {
        let flat = cache.base == 0 && legacy::flat32_cache(cache, index, cpl);
        let admitted = (cache.unusable != 0 || cache.attributes & 0x90 == 0x90)
            && (index != 0 || cache.attributes & 0x98 == 0x98);
        let limit = if cache.limit == u32::MAX {
            2
        } else {
            u8::from(cache.limit > 0xffff)
        };
        u8::from(flat)
            | (u8::from(admitted) << 1)
            | (u8::from(cache.attributes & 0x4000 != 0) << 2)
            | (u8::from(cache.attributes & 4 != 0) << 3)
            | (limit << 4)
            | (u8::from(cache.unusable != 0) << 6)
    }
    fn control(cpu: &CpuState) -> u64 {
        (u64::from(cpu.legacy.cpl) << 48)
            | ((cpu.rflags_system & (1 << 17)) << 35)
            | (u64::from(cpu.legacy.cr0 & 1) << 53)
    }
    pub(crate) fn seed(&mut self, cpu: &CpuState) {
        self.cpl = cpu.legacy.cpl;
        self.caches = cpu.legacy.segments;
        self.bits = Self::control(cpu);
        for (i, cache) in self.caches.iter().enumerate() {
            self.bits |= u64::from(Self::contribution(cache, i, self.cpl)) << (8 * i);
        }
        self.valid = true;
    }
    pub(crate) fn refresh(&mut self, cpu: &CpuState) {
        if !self.valid || self.cpl != cpu.legacy.cpl {
            self.seed(cpu);
            return;
        }
        self.bits = (self.bits & ((1 << 48) - 1)) | Self::control(cpu);
        for i in 0..6 {
            self.loaded(i, &cpu.legacy.segments[i], cpu.legacy.cpl);
        }
    }
    /// The proved same-level far-transfer window changes only CS.
    pub(crate) fn refresh_code(&mut self, cpu: &CpuState) {
        if !self.valid {
            self.seed(cpu);
            return;
        }
        debug_assert_eq!(self.cpl, cpu.legacy.cpl);
        self.loaded(0, &cpu.legacy.segments[0], self.cpl);
        debug_assert!(self.describes(cpu));
    }
    /// `index` was loaded with `new`, which is compared with the cache the
    /// contribution describes, never with the one the load replaced.
    #[inline]
    pub(crate) fn loaded(&mut self, index: usize, new: &legacy::SegmentCache, cpl: u8) {
        let old = &self.caches[index];
        if old == new {
            return;
        }
        if !self.valid || cpl != self.cpl {
            self.valid = false;
            return;
        }
        // Classification uses a base only to distinguish zero from nonzero.
        // A far transfer between nonzero bases keeps that contribution.
        if (old.base == 0) == (new.base == 0)
            && old.limit == new.limit
            && old.attributes == new.attributes
            && old.unusable == new.unusable
        {
            self.caches[index] = *new;
            return;
        }
        let shift = index * 8;
        self.bits = (self.bits & !(0xff << shift))
            | (u64::from(Self::contribution(new, index, cpl)) << shift);
        self.caches[index] = *new;
    }
    pub(crate) fn bits(&self) -> u64 {
        self.bits
    }
    pub(crate) fn valid(&self) -> bool {
        self.valid
    }
    /// Debug check: not valid, or `bits` is the live state's contribution.
    pub(crate) fn describes(&self, cpu: &CpuState) -> bool {
        let mut live = Self::default();
        live.seed(cpu);
        !self.valid || self.bits == live.bits
    }
    pub(crate) fn matches(&self, selected: u64) -> bool {
        self.valid && self.bits == selected
    }
    pub(crate) fn invalidate(&mut self) {
        self.valid = false;
    }
}

/// Paging design §3.2 / decision-27: tokens are issued by the VM namespace,
/// never per-vCPU counters. Removing or replacing an entry that an instruction
/// fetch used advances the generation: a source proof whose code pages were
/// translated at an older generation translates them again before it is
/// used (`vm/legacy/paging.rs`, xj-to9.70). A data or stack entry backs no
/// proof: fetch translates through its own entries, and a page whose fetch
/// entry was replaced walks again. A flush advances the generation too: a
/// CR3 load, equal values included, or a change of another walk input
/// empties the TLB, and every proof walks its code pages again.
// Optimization row: paging TLB.
pub(crate) struct Tlb {
    pub(crate) segments: SegmentClasses,
    entries: [Option<Entry>; TLB_ENTRIES],
    pub(crate) generation: crate::vm::invalidation::TlbGeneration,
    context: Option<(u32, u32, u8, u32)>,
    /// The pages of the running `tlb_lane`, reset when one starts.
    lane: LaneWindows,
    /// Generation advances by site since the relift diagnostics last read
    /// them (`crate::vm::TlbAdvance` order).
    #[cfg(feature = "test-hooks")]
    pub(crate) advances: [u64; crate::vm::TLB_ADVANCES],
    /// The pages whose entries changed since the compiled view of this TLB
    /// last synced (decision-32 §3 rule 2, `MachineTlb::sync`).
    view: ViewLog,
}
impl Default for Tlb {
    fn default() -> Self {
        Self {
            segments: SegmentClasses::default(),
            entries: [None; TLB_ENTRIES],
            generation: crate::vm::invalidation::TlbGeneration::ZERO,
            context: None,
            lane: LaneWindows::default(),
            #[cfg(feature = "test-hooks")]
            advances: [0; crate::vm::TLB_ADVANCES],
            // A new TLB shares nothing with a view filled from another.
            view: ViewLog::FLUSH,
        }
    }
}

/// The pages a TLB's mutations touched, for the compiled view's clears; past
/// its capacity, or on an invalidation, the whole view is cleared.
struct ViewLog {
    signal: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
    pages: [u32; 8],
    len: u8,
}
impl ViewLog {
    const FLUSH: Self = Self {
        signal: None,
        pages: [0; 8],
        len: u8::MAX,
    };
    #[inline(always)]
    fn changed(&self) {
        if let Some(signal) = &self.signal {
            signal.store(true, std::sync::atomic::Ordering::Relaxed);
        }
    }
    fn flush(&mut self) {
        self.len = u8::MAX;
        self.changed();
    }
    #[inline(always)]
    fn page(&mut self, page: u32) {
        self.changed();
        if let Some(slot) = self.pages.get_mut(usize::from(self.len)) {
            *slot = page;
            self.len += 1;
        } else {
            self.len = u8::MAX;
        }
    }
}

/// Why a TLB generation advances, in `crate::vm::TlbAdvance` order.
#[derive(Clone, Copy)]
pub(crate) enum Advance {
    ContextFlush,
    ExplicitFlush,
    Replaced,
    FaultRemoved,
    Rewalked,
    DirtyFailed,
    InvalidatePage,
    Cr3Load,
    // Counted only: a replayed lane restores its saved generation.
    #[cfg(feature = "test-hooks")]
    LaneUndone,
}
#[inline(always)]
pub(crate) fn translation_context(cpu: &CpuState) -> (u32, u32, u8, u32) {
    (
        cpu.legacy.cr3,
        // Paging design §3.2: segment/CPL/flags and CR0's execution
        // controls do not identify translations. Retain PE/CD/NW as
        // conservative walk inputs alongside PG/WP. No model has CR4.
        cpu.legacy.cr0 & 0xe001_0001,
        cpu.legacy.a20_enabled,
        cpu.machine_flags_mask,
    )
}

impl Tlb {
    #[inline]
    pub(crate) fn index(linear: u32) -> usize {
        let page = linear >> 12;
        // Fold the whole 20-bit page number over 8 bits: descriptor tables
        // and data separated by 1 MiB must not repeatedly expire each other's
        // instruction proofs. The fold leaves bit 0 alone, so adjacent pages
        // never share a slot: a block straddling two pages keeps both
        // entries (xj-to9.70); bits 8-14 and 15-19 enter at bits 1-7.
        ((page ^ (((page >> 8) ^ (page >> 15)) << 1)) as usize) & (TLB_ENTRIES - 1)
    }

    /// Advance the generation, counting why.
    #[inline(always)]
    fn advance(&mut self, _why: Advance) {
        self.generation = crate::vm::paging_generation();
        #[cfg(feature = "test-hooks")]
        {
            self.advances[_why as usize] += 1;
        }
    }

    /// The TLB's invalidation entry point (xj-zw2.5, `vm::invalidation`):
    /// every event has an arm, and only the arms of events whose clocks
    /// include `Clock::Tlb` advance the generation or the view log, which
    /// debug builds check. With a constant event it folds to the one call of
    /// its arm.
    #[inline(always)]
    pub(crate) fn on(&mut self, event: Event) {
        #[cfg(debug_assertions)]
        let before = (self.generation, self.view.len);
        match event {
            // 80386 PRM §5.2.5 p. 5-11; Intel486 PRM §5.3.5 p. 5-22: a CR3
            // load flushes, equal values included.
            Event::Cr3Load => self.flush(Advance::Cr3Load),
            Event::Invlpg { linear } => self.invalidate_page(linear),
            // A mapping change, a reset, a restore or the embedder's
            // invalidation: every entry goes, with the paged proofs.
            Event::Map | Event::Unmap | Event::Restore => self.flush(Advance::ExplicitFlush),
            // Walk inputs: `translation_context` names them, and `reconcile`,
            // which every walk and view sync runs first, flushes at the next
            // use (paging design §3.2).
            Event::PagingControl | Event::A20 => {}
            // Entries hold translations, not bytes: a page-table store
            // reaches them only through one of the arms above (paging
            // design §3.2), and a code store through none.
            Event::CodeStore
            | Event::HostWrite
            | Event::LivePatch
            | Event::Promotion
            | Event::Demotion => {}
            // Not walk inputs (paging design §3.2).
            Event::Selection | Event::RunBoundary => {}
            Event::UnitPublish
            | Event::UnitSuspend
            | Event::UnitRevive
            | Event::UnitRetire
            | Event::ProofEviction => {}
        }
        #[cfg(debug_assertions)]
        debug_assert!(
            crate::vm::invalidation::clocks(event).has(crate::vm::invalidation::Clock::Tlb)
                || (self.generation, self.view.len) == before,
            "{event:?} advanced the TLB clock its table entry omits"
        );
    }

    fn flush(&mut self, why: Advance) {
        self.entries.fill(None);
        self.context = None;
        self.advance(why);
        self.view.flush();
    }

    /// INVLPG: remove the entry of `linear`'s page (paging design §3.2;
    /// Intel486 PRM §26 INVLPG p. 26-172; SDM Vol 3A §5.10.4.1 pp. 5-48-49).
    /// As any removal, one a fetch used advances the generation, so every
    /// retained proof translates its code pages again before it runs; INVLPG
    /// is a singleton block, so no block runs on past it. A data or stack
    /// entry backs no proof.
    fn invalidate_page(&mut self, linear: u32) {
        let slot = &mut self.entries[Self::index(linear)];
        if slot.is_some_and(|e| e.page == linear >> 12) {
            self.remove(linear, Advance::InvalidatePage);
        }
    }

    #[inline]
    pub(crate) fn contains_page(&self, linear: u32) -> bool {
        self.entries[Self::index(linear)].is_some_and(|entry| entry.page == linear >> 12)
    }

    /// The physical address of an instruction fetch of `linear` that this
    /// TLB holds a permitted entry for, marking the entry fetched; `None`
    /// when a fetch would walk (`translate_linear`'s hit path, without its
    /// fault or rewalk arms). The context must be reconciled.
    pub(crate) fn fetch_hit(&mut self, cpu: &CpuState, linear: u32) -> Option<u32> {
        let privilege = if cpu.legacy.cpl == 3 {
            Privilege::User
        } else {
            Privilege::Supervisor
        };
        let e = self.entries[Self::index(linear)]
            .as_mut()
            .filter(|e| e.page == linear >> 12)?;
        if !permitted(cpu, AccessKind::Execute, privilege, e.rights) {
            return None;
        }
        e.fetched = true;
        Some((e.translation.physical & FRAME) | (linear & 0xfff))
    }

    /// Whether no entry changed since the compiled view last synced.
    #[inline(always)]
    pub(crate) fn view_log_empty(&self) -> bool {
        self.view.len == 0
    }

    /// The pages whose entries changed since the compiled view last synced,
    /// or `None` when it must be cleared whole; the log starts over.
    pub(crate) fn take_view_log(&mut self) -> Option<impl Iterator<Item = u32>> {
        let pages = self.view.pages;
        let len = std::mem::replace(&mut self.view.len, 0);
        if let Some(signal) = &self.view.signal {
            signal.store(false, std::sync::atomic::Ordering::Relaxed);
        }
        (len != u8::MAX).then(|| pages.into_iter().take(usize::from(len)))
    }

    pub(crate) fn view_signal(&mut self) -> std::sync::Arc<std::sync::atomic::AtomicBool> {
        std::sync::Arc::clone(
            self.view.signal.get_or_insert_with(|| {
                std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true))
            }),
        )
    }

    pub(crate) fn reconcile(&mut self, cpu: &CpuState) {
        let context = translation_context(cpu);
        if self.context != Some(context) {
            // A flush leaves no context and no entries: naming the new one
            // needs no second flush.
            if self.context.is_some() {
                self.flush(Advance::ContextFlush);
            }
            self.context = Some(context);
        }
    }

    /// A `tlb_lane` starts: the translation context is current, as its
    /// first walk would make it, and nothing is saved yet.
    fn begin_lane(&mut self, cpu: &CpuState) {
        self.reconcile(cpu);
        self.lane = LaneWindows {
            generation: self.generation,
            ..LaneWindows::default()
        };
    }

    /// A `tlb_lane` replays: restore the slots its translations changed.
    fn undo_lane(&mut self) {
        let saved = std::mem::take(&mut self.lane.saved);
        let mut changed = false;
        for (index, entry) in saved.into_iter().flatten().rev() {
            changed |= std::mem::replace(&mut self.entries[index], entry) != entry;
        }
        // Decision-32 §3: a changed source flushes the view. Merely saving
        // and restoring an unchanged slot has no translation to invalidate.
        if changed {
            self.view.flush();
        }
        #[cfg(feature = "test-hooks")]
        if self.generation != self.lane.generation {
            self.advances[Advance::LaneUndone as usize] += 1;
        }
        self.generation = self.lane.generation;
    }

    /// The valid entries, for the witnesses: slot, page, frame, PTE, rights
    /// and whether a fetch used it. The cached physical address keeps the
    /// offset of the access that filled the entry, which no lookup uses.
    #[cfg(feature = "test-hooks")]
    pub(crate) fn entries_for_test(&self) -> Vec<(usize, u32, u32, u32, u32, bool)> {
        self.entries
            .iter()
            .enumerate()
            .filter_map(|(at, e)| {
                e.map(|e| {
                    (
                        at,
                        e.page,
                        e.translation.physical & FRAME,
                        e.translation.pte,
                        e.rights,
                        e.fetched,
                    )
                })
            })
            .collect()
    }

    fn remove(&mut self, linear: u32, why: Advance) {
        let slot = &mut self.entries[Self::index(linear)];
        if let Some(e) = slot.take() {
            self.view.page(e.page);
            if e.fetched {
                self.advance(why);
            }
        }
    }

    fn insert(&mut self, linear: u32, translation: Translation, rights: u32, fetched: bool) {
        let index = Self::index(linear);
        if let Some(e) = self.entries[index] {
            if e.page != linear >> 12 {
                self.view.page(e.page);
                if e.fetched {
                    self.advance(Advance::Replaced);
                }
            }
        }
        self.view.page(linear >> 12);
        self.entries[index] = Some(Entry {
            page: linear >> 12,
            translation,
            rights,
            fetched,
        });
    }

    fn dirty(&mut self, linear: u32, t: Translation) {
        if let Some(e) = &mut self.entries[Self::index(linear)] {
            if e.page == linear >> 12
                && e.translation.pte_address == t.pte_address
                && (e.translation.pte ^ t.pte) & IDENTITY == 0
            {
                e.translation.pte |= DIRTY;
                self.view.page(linear >> 12);
            }
        }
    }
}

/// A TLB entry's answers for the compiled view (decision-32 §3): its frame
/// (physical, before the bus gate) and the rights `permitted` grants it now,
/// a write right only with PTE.D set. A supervisor read needs only the entry.
pub(crate) struct ViewRights {
    pub(crate) frame: u32,
    pub(crate) supervisor_write: bool,
    pub(crate) user_read: bool,
    pub(crate) user_write: bool,
}

/// The current entry for `linear`'s page, as the compiled view may cache it.
pub(crate) fn view_rights(cpu: &CpuState, tlb: &Tlb, linear: u32) -> Option<ViewRights> {
    let e = tlb.entries[Tlb::index(linear)].filter(|e| e.page == linear >> 12)?;
    // 80386 PRM §5.2.4.3 p. 5-10; SDM Vol 3A §5.8 p. 5-39: the first write
    // to a clean page sets D, which only the interpreter's walk does.
    let dirty = e.translation.pte & DIRTY != 0;
    Some(ViewRights {
        frame: e.translation.physical & FRAME,
        supervisor_write: dirty
            && permitted(cpu, AccessKind::Write, Privilege::Supervisor, e.rights),
        user_read: permitted(cpu, AccessKind::Read, Privilege::User, e.rights),
        user_write: dirty && permitted(cpu, AccessKind::Write, Privilege::User, e.rights),
    })
}

/// The compiled miss helper's translation (decision-32 §3): the physical
/// address of an access of `size` bytes at `linear` inside one page, from an
/// existing TLB entry that grants it at the current CPL, with PTE.D set for
/// a write. `None` defers: the helper never walks, so no A or D bit, fault
/// or TLB entry changes, as `fast_window` requires of the fast lanes.
pub(crate) fn compiled_translation(
    cpu: &CpuState,
    tlb: &Tlb,
    linear: u64,
    size: u8,
    write: bool,
) -> Option<u32> {
    if size == 0 || linear > u64::from(u32::MAX) || u64::from(size) > 0x1000 - (linear & 0xfff) {
        return None;
    }
    let entry = tlb.entries[Tlb::index(linear as u32)]
        .filter(|entry| u64::from(entry.page) == linear >> 12)?;
    // Every access of a compiled block at CPL 3 is a user access: implicit
    // supervisor accesses occur only in deferred instructions.
    let privilege = if cpu.legacy.cpl == 3 {
        Privilege::User
    } else {
        Privilege::Supervisor
    };
    let access = if write {
        AccessKind::Write
    } else {
        AccessKind::Read
    };
    if !permitted(cpu, access, privilege, entry.rights)
        || (write && entry.translation.pte & DIRTY == 0)
    {
        return None;
    }
    Some((entry.translation.physical & FRAME) | (linear as u32 & 0xfff))
}

/// [`compiled_translation`] for a read of a descriptor table by a segment
/// load (decision-34 §5, J5b): an implicit supervisor-mode access at any
/// CPL (SDM Vol 3A §5.6.1 p. 5-33), so an existing entry for the page
/// grants it (80386 PRM §§6.4.1-6.4.2 Table 6-5; `permitted`). `None` defers, as
/// a miss does: the helper never walks.
pub(crate) fn compiled_system_translation(
    cpu: &CpuState,
    tlb: &Tlb,
    linear: u32,
    size: u8,
) -> Option<u32> {
    if size == 0 || u32::from(size) > 0x1000 - (linear & 0xfff) {
        return None;
    }
    let entry = tlb.entries[Tlb::index(linear)].filter(|entry| entry.page == linear >> 12)?;
    if !permitted(cpu, AccessKind::Read, Privilege::Supervisor, entry.rights) {
        return None;
    }
    Some((entry.translation.physical & FRAME) | (linear & 0xfff))
}

/// A descriptor accessed-bit update needs an existing supervisor write
/// translation with D already set (SDM Vol 3A §§3.4.5.1, 5.6.1).
pub(crate) fn compiled_system_write(cpu: &CpuState, tlb: &Tlb, linear: u32) -> Option<u32> {
    let entry = tlb.entries[Tlb::index(linear)].filter(|entry| entry.page == linear >> 12)?;
    if !permitted(cpu, AccessKind::Write, Privilege::Supervisor, entry.rights)
        || entry.translation.pte & DIRTY == 0
    {
        return None;
    }
    Some((entry.translation.physical & FRAME) | (linear & 0xfff))
}

/// Why [`compiled_translation`] refused, for the DEFER census.
#[cfg(any(test, feature = "test-hooks"))]
pub(crate) fn compiled_refusal(
    cpu: &CpuState,
    tlb: &Tlb,
    linear: u64,
    size: u8,
    write: bool,
) -> u8 {
    use super::machine_jit::{
        CAUSE_CLEAN_WRITE, CAUSE_PAGE_CROSSING, CAUSE_RIGHTS, CAUSE_TLB_MISS,
    };
    if size == 0 || linear > u64::from(u32::MAX) || u64::from(size) > 0x1000 - (linear & 0xfff) {
        return CAUSE_PAGE_CROSSING;
    }
    let Some(entry) = tlb.entries[Tlb::index(linear as u32)]
        .filter(|entry| u64::from(entry.page) == linear >> 12)
    else {
        return CAUSE_TLB_MISS;
    };
    let privilege = if cpu.legacy.cpl == 3 {
        Privilege::User
    } else {
        Privilege::Supervisor
    };
    let access = if write {
        AccessKind::Write
    } else {
        AccessKind::Read
    };
    if permitted(cpu, access, privilege, entry.rights) {
        CAUSE_CLEAN_WRITE
    } else {
        CAUSE_RIGHTS
    }
}
#[cfg(not(any(test, feature = "test-hooks")))]
pub(crate) fn compiled_refusal(_: &CpuState, _: &Tlb, _: u64, _: u8, _: bool) -> u8 {
    0
}

/// The bus address of `linear`'s page from the TLB entry an instruction
/// fetch of it used, with paging on: the frame a paged proof of a block in
/// that page was lifted from while the TLB's token is unchanged.
pub(crate) fn fetched_bus(cpu: &CpuState, tlb: &Tlb, linear: u32) -> Option<u64> {
    let e = tlb.entries[Tlb::index(linear)].filter(|e| e.page == linear >> 12 && e.fetched)?;
    let physical = (e.translation.physical & FRAME) | (linear & 0xfff);
    Some(legacy::physical_span(cpu, u32::MAX, u64::from(physical), 1).0)
}

fn permitted(cpu: &CpuState, access: AccessKind, privilege: Privilege, rights: u32) -> bool {
    // 80386 PRM §§6.4.1–6.4.2 Table 6-5; SDM Vol 3A §5.6.1.
    let wp = cpu.machine_flags_mask != 0 && cpu.legacy.cr0 & (1 << 16) != 0;
    (!privilege.user() || rights & USER != 0)
        && (access != AccessKind::Write || (!privilege.user() && !wp) || rights & WRITE != 0)
}

pub(crate) const METADATA: u8 = 1;
// Optimization row: paged lowerings.
pub(crate) const STACK_WALK: u8 = 2;
pub(crate) const SINGLE_PASS: u8 = 4;
pub(crate) const ROLLBACK_GROUPS: u8 = 8;
pub(crate) const FAR_TRANSFER: u8 = 16;
pub(crate) const STRING_RUN: u8 = 32;

#[cfg(any(test, feature = "test-hooks"))]
thread_local! {
    static DISABLED_OPTIMIZATIONS: Cell<u8> = const { Cell::new(0) };
}

#[inline(always)]
pub(crate) fn optimization_enabled(mask: u8) -> bool {
    #[cfg(any(test, feature = "test-hooks"))]
    return DISABLED_OPTIMIZATIONS.with(|disabled| disabled.get() & mask == 0);
    #[cfg(not(any(test, feature = "test-hooks")))]
    {
        let _ = mask;
        true
    }
}

/// Set the disabled paged optimizations of this thread; the previous mask
/// (the reference mode's scope, `vm::legacy::reference`).
#[cfg(any(test, feature = "test-hooks"))]
pub(crate) fn replace_disabled_optimizations(mask: u8) -> u8 {
    DISABLED_OPTIMIZATIONS.with(|disabled| disabled.replace(mask))
}

/// Disable selected paged optimizations on this thread: metadata (1), stack
/// walk (2), single-pass faults (4), rollback groups (8), far transfers (16)
/// and string runs (32). Nested scopes restore their predecessor. Lift
/// inside this scope when disabling stack lowering.
#[cfg(feature = "test-hooks")]
pub fn without_optimizations_for_test<R>(mask: u8, run: impl FnOnce() -> R) -> R {
    struct Reset(u8);
    impl Drop for Reset {
        fn drop(&mut self) {
            DISABLED_OPTIMIZATIONS.with(|disabled| disabled.set(self.0));
        }
    }
    let _reset =
        Reset(DISABLED_OPTIMIZATIONS.with(|disabled| disabled.replace(disabled.get() | mask)));
    run()
}

#[cfg(any(test, feature = "test-hooks"))]
thread_local! {
    /// The lanes that skip the transaction (`tlb_lane`, and the
    /// read-modify-write operand of the `Fast` class) are off.
    static FAST_LANES_OFF: Cell<bool> = const { Cell::new(false) };
}

#[inline(always)]
fn fast_lanes_off() -> bool {
    #[cfg(any(test, feature = "test-hooks"))]
    return FAST_LANES_OFF.with(Cell::get);
    #[cfg(not(any(test, feature = "test-hooks")))]
    false
}

#[cfg(any(test, feature = "test-hooks"))]
thread_local! {
    static FAST_LANE_HITS: Cell<u64> = const { Cell::new(0) };
}

/// One delivery, IRET or refused instruction completed in a `tlb_lane`,
/// for the witnesses.
#[inline(always)]
fn count_fast_lane() {
    #[cfg(any(test, feature = "test-hooks"))]
    FAST_LANE_HITS.with(|hits| hits.set(hits.get() + 1));
}

/// The lanes of `without_fast_lanes_for_test` completed on this thread.
#[cfg(feature = "test-hooks")]
pub fn fast_lane_hits_for_test() -> u64 {
    FAST_LANE_HITS.with(Cell::get)
}

/// Run `run` on this thread with every delivery, IRET, refused instruction
/// and read-modify-write on the transaction path, for parity witnesses.
#[cfg(feature = "test-hooks")]
pub fn without_fast_lanes_for_test<R>(run: impl FnOnce() -> R) -> R {
    struct Reset(bool);
    impl Drop for Reset {
        fn drop(&mut self) {
            FAST_LANES_OFF.with(|off| off.set(self.0));
        }
    }
    let _reset = Reset(FAST_LANES_OFF.with(|off| off.replace(true)));
    run()
}

#[cfg(feature = "test-hooks")]
type CasHook = Box<dyn FnMut(&Memory, u64, u32, u32, Option<u32>)>;
#[cfg(feature = "test-hooks")]
thread_local! {
    static CAS_HOOK: std::cell::RefCell<Option<CasHook>> = const { std::cell::RefCell::new(None) };
}

/// Observe/inject table CAS races on this thread only. `None` precedes the CAS;
/// `Some(observed)` follows it, including failed comparisons.
#[cfg(feature = "test-hooks")]
pub fn with_cas_hook_for_test<R>(
    hook: impl FnMut(&Memory, u64, u32, u32, Option<u32>) + 'static,
    run: impl FnOnce() -> R,
) -> R {
    struct Reset(Option<CasHook>);
    impl Drop for Reset {
        fn drop(&mut self) {
            CAS_HOOK.with(|slot| *slot.borrow_mut() = self.0.take());
        }
    }
    let _reset = Reset(CAS_HOOK.with(|slot| slot.replace(Some(Box::new(hook)))));
    run()
}

#[cfg(feature = "test-hooks")]
fn cas_hook(memory: &Memory, bus: u64, expected: u32, bits: u32, observed: Option<u32>) {
    CAS_HOOK.with(|slot| {
        if let Some(hook) = &mut *slot.borrow_mut() {
            hook(memory, bus, expected, bits, observed);
        }
    });
}

// The paged adapter retains the same control-write validation as PG=0.
#[cold]
#[inline(never)]
pub(super) fn write_cr0(cpu: &mut CpuState, value: u32) -> Result<bool, Exit> {
    // SDM Vol 3A §5.1.1 p. 5-2; Intel486 PRM §12.2.1 p. 12-3:
    // PG requires PE and NW requires CD.
    if value & 1 == 0 || (cpu.machine_flags_mask != 0 && value & 0x6000_0000 == 0x2000_0000) {
        return Err(exception(cpu, 13));
    }
    let changed = cpu.legacy.cr0 != value;
    cpu.legacy.cr0 = value;
    Ok(changed)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Privilege {
    Supervisor,
    User,
}
impl Privilege {
    fn user(self) -> bool {
        matches!(self, Self::User)
    }
}

struct PageFault {
    linear: u32,
    access: AccessKind,
    privilege: Privilege,
    protection: bool,
}
impl PageFault {
    fn exit(self, cpu: &CpuState) -> Exit {
        // 80386 PRM §9.8.14, Fig. 9-8 pp. 9-17–18; Intel486 PRM
        // §9.9.14 pp. 9-21–23: CR2 is linear, only P/W/U are defined.
        let code = u32::from(self.protection)
            | (u32::from(self.access == AccessKind::Write) << 1)
            | (u32::from(self.privilege.user()) << 2);
        let mut m = FaultMetadata::architectural_exception(
            cpu.rip,
            cpu.rip,
            14,
            FaultClass::Fault,
            ErrorCode::bits(code, 7),
        );
        m.origin = FaultOrigin::GuestException(FaultCause::PageTranslation);
        m.path = FaultPath::Interpreter;
        m.address = Knowledge::Known(FaultAddress::new(
            u64::from(self.linear),
            AddressPrecision::ExactByte,
            AddressSpace::Linear,
        ));
        m.access = Knowledge::Known(self.access.into());
        m.transfer_access = m.access;
        m.progress.registers = RegisterProgress::InstructionEntry;
        // A updates can precede this failure even with unchanged operand RAM.
        m.progress.ram = MemoryEffects::PossiblyPartial;
        m.progress.device = MemoryEffects::None;
        Exit::exception(cpu.rip, 14).with_fault_metadata(m)
    }
}

pub(crate) fn publish_cr2(cpu: &mut CpuState, exit: &Exit) {
    if let Some(m) = exit.fault_metadata() {
        if m.origin == FaultOrigin::GuestException(FaultCause::PageTranslation) {
            if let Knowledge::Known(address) = m.address {
                cpu.legacy.cr2 = address.value() as u32;
            }
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Translation {
    physical: u32,
    bytes: u8,
    pte_address: u32,
    pte: u32,
}

#[allow(clippy::too_many_arguments)]
fn bus_failure(
    cpu: &mut CpuState,
    trap: MemTrap,
    linear: u32,
    physical: u32,
    bus: u64,
    level: PagingWalkLevel,
    access: AccessKind,
    value: u64,
) -> Exit {
    let StepResult::Exit(mut exit) =
        trap_out(cpu, cpu.rip, trap, bus, 4, access, value).into_step()
    else {
        unreachable!()
    };
    if let Exit::UnmappedMemory {
        metadata: Some(m), ..
    } = &mut exit
    {
        // A table transfer's byte offset is physical evidence, not an offset
        // within the original operand's linear address.
        m.physical_address = match m.address {
            Knowledge::Known(address) => Knowledge::Known(address.value()),
            _ => Knowledge::Known(bus),
        };
        m.address = Knowledge::Known(FaultAddress::new(
            u64::from(linear),
            AddressPrecision::ExactByte,
            AddressSpace::Linear,
        ));
        m.paging_walk = Some(PagingWalk {
            level,
            physical_address: u64::from(physical),
        });
        m.progress.ram = MemoryEffects::PossiblyPartial;
    }
    exit
}

fn table_bus<const ROUTED: bool, const ORDER: u8>(
    cpu: &mut CpuState,
    mem: &impl LegacyMemory<ROUTED, ORDER>,
    linear: u32,
    physical: u32,
    level: PagingWalkLevel,
) -> Result<u64, Exit> {
    // 80386 PRM §§5.2.3–5.2.4 pp. 5-8–10: table references are physical.
    // Apply the board gate only after selecting the entry (paging design §3.6).
    let (bus, bytes) = legacy::physical_span(cpu, mem.physical_mask(), u64::from(physical), 4);
    debug_assert_eq!(bytes, 4); // aligned entries cannot cross the bus/A20 boundary
    match mem.raw().region_kind(bus, 4) {
        Ok(crate::RegionKind::Ram) => Ok(bus),
        Ok(_) => Err(refusal(
            cpu,
            crate::UnsupportedSystemOperation::PagingTableStorage,
        )),
        Err(_)
            if (0..4).any(|byte| {
                matches!(
                    mem.raw().region_kind(bus + byte, 1),
                    Ok(crate::RegionKind::Trap | crate::RegionKind::Rom)
                )
            }) =>
        {
            Err(refusal(
                cpu,
                crate::UnsupportedSystemOperation::PagingTableStorage,
            ))
        }
        Err(trap) => Err(bus_failure(
            cpu,
            trap,
            linear,
            physical,
            bus,
            level,
            AccessKind::Read,
            0,
        )),
    }
}

fn table_read<const ROUTED: bool, const ORDER: u8>(
    cpu: &mut CpuState,
    mem: &impl LegacyMemory<ROUTED, ORDER>,
    linear: u32,
    physical: u32,
    level: PagingWalkLevel,
) -> Result<u32, Exit> {
    let bus = table_bus(cpu, mem, linear, physical, level)?;
    mem.raw()
        .read(bus, 4)
        .map(|v| v as u32)
        .map_err(|trap| bus_failure(cpu, trap, linear, physical, bus, level, AccessKind::Read, 0))
}

// None means that frame/presence/permissions changed: restart the translation.
fn table_or<const ROUTED: bool, const ORDER: u8>(
    cpu: &mut CpuState,
    mem: &impl LegacyMemory<ROUTED, ORDER>,
    linear: u32,
    physical: u32,
    level: PagingWalkLevel,
    mut expected: u32,
    bits: u32,
) -> Result<Option<u32>, Exit> {
    let bus = table_bus(cpu, mem, linear, physical, level)?;
    while expected & bits != bits {
        // SDM Vol 3A §11.1.2.1 p. 11-3; 80386 PRM §11.2.2 p. 11-5:
        // individual A/D updates are locked and preserve competing edits.
        let value = expected | bits;
        #[cfg(feature = "test-hooks")]
        cas_hook(mem.raw(), bus, expected, bits, None);
        let observed = mem
            .raw()
            .atomic_cas(bus, u64::from(expected), u64::from(value), 4)
            .map_err(|trap| {
                bus_failure(
                    cpu,
                    trap,
                    linear,
                    physical,
                    bus,
                    level,
                    AccessKind::Write,
                    u64::from(value),
                )
            })? as u32;
        #[cfg(feature = "test-hooks")]
        cas_hook(mem.raw(), bus, expected, bits, Some(observed));
        if observed == expected {
            mem.note_write(bus, 4);
            return Ok(Some(value));
        }
        if (observed ^ expected) & IDENTITY != 0 {
            return Ok(None);
        }
        expected = observed;
    }
    Ok(Some(expected))
}

fn translate_linear<const ROUTED: bool, const ORDER: u8>(
    cpu: &mut CpuState,
    mem: &impl LegacyMemory<ROUTED, ORDER>,
    linear: u32,
    bytes: u8,
    access: AccessKind,
    privilege: Privilege,
    set_accessed: bool,
) -> Result<Translation, Exit> {
    if let Some(tlb) = mem.tlb() {
        let mut tlb = tlb.borrow_mut();
        tlb.reconcile(cpu);
        let index = Tlb::index(linear);
        if let Some(e) = tlb.entries[index].filter(|e| e.page == linear >> 12) {
            if !permitted(cpu, access, privilege, e.rights)
                && (cpu.machine_flags_mask == 0 || !set_accessed)
            {
                // SDM Vol 3A §5.10.4.1 p. 5-49: #PF invalidates the
                // faulting translation, including its instruction-source proof.
                tlb.remove(linear, Advance::FaultRemoved);
                return Err(PageFault {
                    linear,
                    access,
                    privilege,
                    protection: true,
                }
                .exit(cpu));
            }
            // Paging design §§3.2–3.3: re-walk a clean read fill before D-setting
            // and a 486 protection failure to perform both A updates.
            // SDM Vol 3A §5.10.2 permits eviction and observing edited tables.
            if permitted(cpu, access, privilege, e.rights)
                && (access != AccessKind::Write || e.translation.pte & DIRTY != 0)
            {
                if access == AccessKind::Execute {
                    tlb.entries[index].as_mut().unwrap().fetched = true;
                }
                return Ok(Translation {
                    physical: (e.translation.physical & FRAME) | (linear & 0xfff),
                    bytes: u32::from(bytes).min(0x1000 - (linear & 0xfff)) as u8,
                    ..e.translation
                });
            }
            tlb.remove(linear, Advance::Rewalked);
        }
    }
    loop {
        // 80386 PRM §5.2, Figs. 5-8–10 pp. 5-7–9; SDM Vol 3A §5.3
        // pp. 5-9–13: two 1024-entry levels and 4 KiB frames, no PSE.
        let pde_address = (cpu.legacy.cr3 & FRAME) + 4 * (linear >> 22);
        let pde = table_read(cpu, mem, linear, pde_address, PagingWalkLevel::Directory)?;
        let fault = |protection| PageFault {
            linear,
            access,
            privilege,
            protection,
        };
        if pde & PRESENT == 0 {
            return Err(fault(false).exit(cpu));
        }
        let pte_address = (pde & FRAME) + 4 * ((linear >> 12) & 0x3ff);
        let pte = table_read(cpu, mem, linear, pte_address, PagingWalkLevel::Table)?;
        if pte & PRESENT == 0 {
            return Err(fault(false).exit(cpu));
        }
        // ASSUMED (paging design §3.3): 80386 PRM §5.2.4.3 p. 5-10
        // sets A before a page read/write but leaves failed walks unspecified.
        // A public CPU test suite falsified setting PDE.A with PTE.P=0.
        // ASSUMED for I80386 (paging design §3.3): a public CPU test suite
        // for the 386 falsified A updates on protection faults. Intel486 PRM
        // §9.9.14 p. 9-21 requires both A bits on those faults on the 486.
        if cpu.machine_flags_mask == 0 && !permitted(cpu, access, privilege, pde & pte) {
            return Err(fault(true).exit(cpu));
        }
        let pde = if set_accessed {
            let Some(pde) = table_or(
                cpu,
                mem,
                linear,
                pde_address,
                PagingWalkLevel::Directory,
                pde,
                ACCESSED,
            )?
            else {
                continue;
            };
            pde
        } else {
            pde
        };
        let pte = if set_accessed {
            let Some(pte) = table_or(
                cpu,
                mem,
                linear,
                pte_address,
                PagingWalkLevel::Table,
                pte,
                ACCESSED,
            )?
            else {
                continue;
            };
            pte
        } else {
            pte
        };
        // 80386 PRM §§6.4.1–6.4.2 pp. 6-20–22, Table 6-5;
        // Intel486 PRM §4.1.3 p. 4-7 describes WP for user pages.
        // SDM Vol 3A §§5.1.3, 5.6.1 pp. 5-5, 5-33–35 applies WP to
        // both mapping classes (paging design Q3).
        let rights = pde & pte;
        if !permitted(cpu, access, privilege, rights) {
            return Err(fault(true).exit(cpu));
        }
        let translation = Translation {
            physical: (pte & FRAME) | (linear & 0xfff),
            bytes: u32::from(bytes).min(0x1000 - (linear & 0xfff)) as u8,
            pte_address,
            pte,
        };
        if set_accessed {
            if let Some(tlb) = mem.tlb() {
                tlb.borrow_mut()
                    .insert(linear, translation, rights, access == AccessKind::Execute);
            }
        }
        return Ok(translation);
    }
}

#[derive(Clone, Copy)]
struct Fragment {
    linear: u32,
    bus: u64,
    bytes: u8,
    shift: u8,
    translation: Translation,
    dirty_complete: bool,
}

/// The widest access `plan` translates, in bytes: reads and writes carry a
/// `u64`.
const MAX_ACCESS_BYTES: usize = 8;

/// The bus spans of one planned access, in place. A span covers at least a
/// byte, so an access has at most `MAX_ACCESS_BYTES` of them.
#[derive(Clone)]
struct Fragments {
    len: u8,
    items: [Fragment; MAX_ACCESS_BYTES],
}

impl Fragments {
    const EMPTY: Fragment = Fragment {
        linear: 0,
        bus: 0,
        bytes: 0,
        shift: 0,
        translation: Translation {
            physical: 0,
            bytes: 0,
            pte_address: 0,
            pte: 0,
        },
        dirty_complete: false,
    };

    fn new() -> Self {
        Self {
            len: 0,
            items: [Self::EMPTY; MAX_ACCESS_BYTES],
        }
    }

    fn push(&mut self, fragment: Fragment) {
        self.items[usize::from(self.len)] = fragment;
        self.len += 1;
    }

    /// Become a copy of `spans`, copying those only.
    #[inline(always)]
    fn copy_from(&mut self, spans: &[Fragment]) {
        self.items[..spans.len()].copy_from_slice(spans);
        self.len = spans.len() as u8;
    }
}

/// Where a planned access keeps its spans in `Transaction::spans`.
#[derive(Clone, Copy)]
struct Spans {
    start: u32,
    len: u8,
}

impl Spans {
    fn range(self) -> std::ops::Range<usize> {
        self.start as usize..self.start as usize + usize::from(self.len)
    }
}

impl std::ops::Deref for Fragments {
    type Target = [Fragment];
    fn deref(&self) -> &[Fragment] {
        &self.items[..usize::from(self.len)]
    }
}

impl std::ops::DerefMut for Fragments {
    fn deref_mut(&mut self) -> &mut [Fragment] {
        &mut self.items[..usize::from(self.len)]
    }
}

impl<'a> IntoIterator for &'a Fragments {
    type Item = &'a Fragment;
    type IntoIter = std::slice::Iter<'a, Fragment>;
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl<'a> IntoIterator for &'a mut Fragments {
    type Item = &'a mut Fragment;
    type IntoIter = std::slice::IterMut<'a, Fragment>;
    fn into_iter(self) -> Self::IntoIter {
        self.iter_mut()
    }
}

fn complete_dirty<const ROUTED: bool, const ORDER: u8>(
    cpu: &mut CpuState,
    mem: &impl LegacyMemory<ROUTED, ORDER>,
    fragments: &mut [Fragment],
) -> Result<bool, Exit> {
    // 80386 PRM §5.2.4.3 p. 5-10; Intel486 PRM §5.3.4.3 pp. 5-21–22:
    // a permission probe does not complete the D update required by a write.
    for f in fragments {
        if f.dirty_complete {
            continue;
        }
        let t = f.translation;
        if table_or(
            cpu,
            mem,
            f.linear,
            t.pte_address,
            PagingWalkLevel::Table,
            t.pte,
            DIRTY,
        )?
        .is_none()
        {
            if let Some(tlb) = mem.tlb() {
                tlb.borrow_mut().remove(f.linear, Advance::DirtyFailed);
            }
            return Ok(false);
        }
        if let Some(tlb) = mem.tlb() {
            tlb.borrow_mut().dirty(f.linear, t);
        }
        f.dirty_complete = true;
    }
    Ok(true)
}

/// The bus spans of the access `size` bytes at `addr`, into `out`. Within
/// a transaction the spans are kept with the access's key (`Transaction`),
/// and a later plan of the same access copies them back: only the spans
/// themselves are copied, never the whole `Fragments`.
fn plan<const ROUTED: bool, const ORDER: u8>(
    cpu: &mut CpuState,
    mem: &impl LegacyMemory<ROUTED, ORDER>,
    addr: u64,
    size: u8,
    access: AccessKind,
    dirty: bool,
    out: &mut Fragments,
) -> Result<(), Exit> {
    debug_assert!(usize::from(size) <= MAX_ACCESS_BYTES);
    // SDM Vol 3A §5.6.1 p. 5-33; 80386 PRM §6.5 p. 6-22:
    // implicit table/TSS and inner-stack accesses are supervisor at any CPL.
    let privilege = if cpu.legacy.cpl == 3 && !mem.supervisor() {
        Privilege::User
    } else {
        Privilege::Supervisor
    };
    let key = PlanKey {
        addr: addr as u32,
        size,
        access,
        privilege,
        cr3: cpu.legacy.cr3,
        cr0: cpu.legacy.cr0,
    };
    if let Some(tx) = mem.transaction() {
        let cached = {
            let tx = tx.borrow();
            tx.plans
                .iter()
                .position(|(k, _)| *k == key)
                .inspect(|&at| out.copy_from(tx.planned(at)))
        };
        if let Some(at) = cached {
            if !dirty || preparing(mem) {
                return Ok(());
            }
            if complete_dirty(cpu, mem, out)? {
                let mut tx = tx.borrow_mut();
                let (_, spans) = tx.plans[at];
                tx.spans[spans.range()].copy_from_slice(out);
                return Ok(());
            }
            tx.borrow_mut().plans.remove(at);
        }
    }
    'restart: loop {
        out.len = 0;
        let mut consumed = 0;
        while consumed < size {
            let linear = (addr as u32).wrapping_add(u32::from(consumed));
            let translation =
                translate_linear(cpu, mem, linear, size - consumed, access, privilege, true)?;
            let (bus, bytes) = legacy::physical_span(
                cpu,
                mem.physical_mask(),
                u64::from(translation.physical),
                translation.bytes,
            );
            let bytes = mem
                .raw()
                .region_end(bus)
                .map_or(bytes, |end| u64::from(bytes).min(end - bus) as u8);
            out.push(Fragment {
                linear,
                bus,
                bytes,
                shift: consumed * 8,
                translation,
                dirty_complete: translation.pte & DIRTY != 0,
            });
            consumed += bytes;
        }
        if access == AccessKind::Write {
            for fragment in out.iter() {
                probe_physical(
                    cpu,
                    mem,
                    u64::from(fragment.linear),
                    fragment.bus,
                    fragment.bytes,
                )?;
            }
        }
        if dirty && !preparing(mem) {
            // 80386 PRM §5.2.4.3 p. 5-10; Intel486 PRM §5.3.4.3
            // pp. 5-21–22: PTE.D precedes the operand write; PDE.D is preserved.
            // Preflight the entire span before D, retaining even aliased frames.
            if !complete_dirty(cpu, mem, out)? {
                continue 'restart;
            }
        }
        if let Some(tx) = mem.transaction() {
            tx.borrow_mut().keep_plan(key, out);
        }
        return Ok(());
    }
}

fn commit_ram<const ROUTED: bool, const ORDER: u8>(
    cpu: &mut CpuState,
    mem: &impl LegacyMemory<ROUTED, ORDER>,
) -> Result<(), Exit> {
    let mut tx = mem.transaction().expect("paged transaction").borrow_mut();
    let Transaction {
        plans,
        spans,
        writes,
        ..
    } = &mut *tx;
    for (bus, bytes, value, committed) in writes {
        if !*committed {
            if let Err(trap) = mem.raw().write(*bus, *value, *bytes) {
                let linear = plans
                    .iter()
                    .flat_map(|(_, at)| &spans[at.range()])
                    .find(|f| f.bus == *bus)
                    .map_or(0, |f| f.linear);
                let StepResult::Exit(exit) =
                    trap_out(cpu, cpu.rip, trap, *bus, *bytes, AccessKind::Write, *value)
                        .into_step()
                else {
                    unreachable!()
                };
                let mut exit = crate::fault::qualify_legacy_bus(exit, u64::from(linear), *bus);
                if let Exit::UnmappedMemory {
                    metadata: Some(m), ..
                } = &mut exit
                {
                    m.progress.ram = MemoryEffects::PossiblyPartial;
                    m.progress.acknowledged = mmio_evidence(cpu);
                    if !m.progress.acknowledged.is_empty() {
                        m.progress.device = MemoryEffects::PossiblyPartial;
                    }
                }
                return Err(exit);
            }
            mem.note_write(*bus, *bytes);
            *committed = true;
        }
    }
    Ok(())
}

// Transfer visits belong to one retained instruction/iteration. Separate read
// and write cursors distinguish two accesses even when their bus bytes alias.
fn transfer_read<const ROUTED: bool, const ORDER: u8>(
    cpu: &mut CpuState,
    mem: &impl LegacyMemory<ROUTED, ORDER>,
    f: &Fragment,
) -> Result<u64, Exit> {
    let Some(cell) = mem.transaction() else {
        return read_physical(cpu, mem, u64::from(f.linear), f.bus, f.bytes);
    };
    let index = {
        let mut tx = cell.borrow_mut();
        let i = tx.read_cursor;
        tx.read_cursor += 1;
        i
    };
    if preparing(mem) {
        let result = read_physical(cpu, mem, u64::from(f.linear), f.bus, f.bytes);
        cell.borrow_mut()
            .prepared_reads
            .push((f.bus, f.bytes, result.as_ref().ok().copied()));
        return result;
    }
    if let Some(&(bus, bytes, value)) = cell.borrow().reads.get(index) {
        if (bus, bytes) != (f.bus, f.bytes) {
            return Err(refusal(
                cpu,
                crate::UnsupportedSystemOperation::LegacyEntryFacility,
            ));
        }
        return Ok(value);
    }
    let prepared = cell.borrow().prepared_reads.get(index).copied();
    let mut value = if let Some((bus, bytes, Some(value))) = prepared {
        if (bus, bytes) != (f.bus, f.bytes) {
            return Err(refusal(
                cpu,
                crate::UnsupportedSystemOperation::LegacyEntryFacility,
            ));
        }
        value
    } else {
        match mem.raw().read(f.bus, f.bytes) {
            Ok(value) => value,
            Err(MemTrap::Mmio) if cpu.pending_mmio.is_some() => {
                let value = cpu.pending_mmio.take().unwrap() & mask(f.bytes);
                cpu.record_mmio_part(cpu.rip, f.bus | ((index as u64) << 32), value);
                value
            }
            Err(trap) => return Err(transfer_failure(cpu, mem, trap, f, AccessKind::Read, 0)),
        }
    } & mask(f.bytes);
    // A later read in ENTER or a task save sees this attempt's staged RAM.
    let mut tx = cell.borrow_mut();
    for byte in 0..f.bytes {
        for &(bus, bytes, stored, committed) in tx.writes.iter().rev() {
            let at = f.bus + u64::from(byte);
            if !committed && (bus..bus + u64::from(bytes)).contains(&at) {
                let shift = byte * 8;
                value =
                    (value & !(0xff << shift)) | (((stored >> ((at - bus) * 8)) & 0xff) << shift);
                break;
            }
        }
    }
    tx.reads.push((f.bus, f.bytes, value));
    Ok(value)
}

fn transfer_failure<const ROUTED: bool, const ORDER: u8>(
    cpu: &mut CpuState,
    mem: &impl LegacyMemory<ROUTED, ORDER>,
    trap: MemTrap,
    f: &Fragment,
    access: AccessKind,
    value: u64,
) -> Exit {
    if trap == MemTrap::Mmio {
        if let Some(tx) = mem.transaction() {
            tx.borrow_mut().pending_mmio_linear = Some(f.linear);
        }
    }
    let StepResult::Exit(exit) =
        trap_out(cpu, cpu.rip, trap, f.bus, f.bytes, access, value).into_step()
    else {
        unreachable!()
    };
    crate::fault::qualify_legacy_bus(exit, u64::from(f.linear), f.bus)
}

fn transfer_write<const ROUTED: bool, const ORDER: u8>(
    cpu: &mut CpuState,
    mem: &impl LegacyMemory<ROUTED, ORDER>,
    f: &Fragment,
    value: u64,
) -> Result<(), Exit> {
    let Some(cell) = mem.transaction() else {
        return write_physical(cpu, mem, u64::from(f.linear), f.bus, f.bytes, value);
    };
    let value = value & mask(f.bytes);
    let index = {
        let mut tx = cell.borrow_mut();
        let i = tx.write_cursor;
        tx.write_cursor += 1;
        i
    };
    if let Some(&(bus, bytes, stored, _)) = cell.borrow().writes.get(index) {
        if (bus, bytes, stored) != (f.bus, f.bytes, value) {
            return Err(refusal(
                cpu,
                crate::UnsupportedSystemOperation::LegacyEntryFacility,
            ));
        }
        return Ok(());
    }
    let device = mem.raw().region_kind(f.bus, f.bytes) == Ok(crate::RegionKind::Trap);
    if device {
        if cpu.pending_mmio_write {
            cpu.pending_mmio_write = false;
            cpu.record_mmio_part(cpu.rip, f.bus | ((index as u64) << 32) | (1 << 63), value);
            mem.raw().note_write(f.bus, usize::from(f.bytes));
            mem.note_write(f.bus, f.bytes);
        } else {
            return Err(transfer_failure(
                cpu,
                mem,
                MemTrap::Mmio,
                f,
                AccessKind::Write,
                value,
            ));
        }
    }
    cell.borrow_mut()
        .writes
        .push((f.bus, f.bytes, value, device));
    Ok(())
}

// Keep the view probe's register frame off strict saved-window accesses.
#[inline(never)]
fn read_view<const ROUTED: bool, const ORDER: u8>(
    cpu: &mut CpuState,
    mem: &impl LegacyMemory<ROUTED, ORDER>,
    addr: u64,
    size: u8,
) -> Option<u64> {
    super::view_read(cpu, mem, addr, size)
}

#[inline(never)]
fn write_view<const ROUTED: bool, const ORDER: u8>(
    cpu: &CpuState,
    mem: &impl LegacyMemory<ROUTED, ORDER>,
    addr: u64,
    size: u8,
    value: u64,
) -> Option<()> {
    super::view_write(cpu, mem, addr, size, value)
}

pub(super) fn read<const ROUTED: bool, const ORDER: u8>(
    cpu: &mut CpuState,
    mem: &impl LegacyMemory<ROUTED, ORDER>,
    addr: u64,
    size: u8,
    access: AccessKind,
) -> Result<u64, Exit> {
    if let Some(operand) = mem.fast_operand() {
        if operand.view {
            if let Some(value) = read_view(cpu, mem, addr, size) {
                return Ok(value);
            }
        }
        let Some(window) = operand.window(cpu, mem, addr, size, false) else {
            return lane_read(cpu, mem, addr, size);
        };
        return mem
            .raw()
            .read(window.bus(addr), size)
            .map_err(|trap| window.failure(cpu, trap, AccessKind::Read, 0));
    }
    read_slow(cpu, mem, addr, size, access)
}

#[cold]
#[inline(never)]
fn read_slow<const ROUTED: bool, const ORDER: u8>(
    cpu: &mut CpuState,
    mem: &impl LegacyMemory<ROUTED, ORDER>,
    addr: u64,
    size: u8,
    access: AccessKind,
) -> Result<u64, Exit> {
    let mut fragments = Fragments::new();
    plan(cpu, mem, addr, size, access, false, &mut fragments)?;
    let mut value = 0;
    for f in fragments.iter() {
        let part = match transfer_read(cpu, mem, f) {
            Err(Exit::MmioRead { .. }) if preparing(mem) => {
                if mem.supervisor() || !mem.transaction().unwrap().borrow().device_dummy {
                    return Err(refusal(
                        cpu,
                        crate::UnsupportedSystemOperation::LegacyInstruction,
                    ));
                }
                0
            }
            other => other?,
        };
        let part = if preparing(mem) {
            let mut tx = mem.transaction().unwrap().borrow_mut();
            let mut part = part;
            for byte in 0..f.bytes {
                if let Some((_, value)) = tx
                    .overlay
                    .iter()
                    .rev()
                    .find(|(at, _)| *at == f.bus + u64::from(byte))
                {
                    let shift = byte * 8;
                    part = (part & !(0xff << shift)) | (u64::from(*value) << shift);
                }
            }
            if let Some((_, _, snapshot)) = tx.prepared_reads.last_mut() {
                if snapshot.is_some() {
                    *snapshot = Some(part);
                }
            }
            part
        } else {
            part
        };
        value |= part << f.shift;
    }
    Ok(value)
}

// Control-transfer frame inputs cannot use dummy values: EFLAGS.VM selects
// both the frame extent and the segment-loading rules (design v86 §4.2).
#[cold]
#[inline(never)]
pub(super) fn read_frame<const ROUTED: bool, const ORDER: u8>(
    cpu: &mut CpuState,
    mem: &impl LegacyMemory<ROUTED, ORDER>,
    addr: u64,
    size: u8,
) -> Result<u64, Exit> {
    if mem.fast_operand().is_some() {
        return read(cpu, mem, addr, size, AccessKind::Read);
    }
    if let Some(tx) = mem.transaction() {
        tx.borrow_mut().frame_reads = true;
    }
    let mut fragments = Fragments::new();
    plan(
        cpu,
        mem,
        addr,
        size,
        AccessKind::Read,
        false,
        &mut fragments,
    )?;
    let mut value = 0;
    for f in fragments.iter() {
        let part = transfer_read(cpu, mem, f).inspect_err(|exit| {
            if matches!(exit, Exit::MmioRead { .. }) {
                if let Some(tx) = mem.transaction() {
                    tx.borrow_mut().pending_mmio_linear = Some(f.linear);
                }
            }
        })?;
        value |= part << f.shift;
    }
    Ok(value)
}

// Only bus completion outputs cross from a preparation preview. Architectural
// destinations remain in the original image until the complete return succeeds.
// `cpu` holds the preview's ledger and the restored destinations; the write
// acknowledgement is the one outside the frame answers.
#[cold]
#[inline(never)]
fn retain_frame_answers(cpu: &mut CpuState, before: &Ledger) {
    cpu.pending_mmio_write = before.head.pending_mmio_write;
}

pub(super) fn write<const ROUTED: bool, const ORDER: u8>(
    cpu: &mut CpuState,
    mem: &impl LegacyMemory<ROUTED, ORDER>,
    addr: u64,
    size: u8,
    value: u64,
) -> Result<(), Exit> {
    if let Some(operand) = mem.fast_operand() {
        if operand.view && write_view(cpu, mem, addr, size, value).is_some() {
            if operand.tlb {
                mem.tlb().unwrap().borrow_mut().lane.stored = true;
            }
            return Ok(());
        }
        let Some(window) = operand.window(cpu, mem, addr, size, true) else {
            return lane_write(cpu, mem, addr, size, value);
        };
        let value = value & mask(size);
        let bus = window.bus(addr);
        mem.raw()
            .write(bus, value, size)
            .map_err(|trap| window.failure(cpu, trap, AccessKind::Write, value))?;
        mem.note_write(bus, size);
        return Ok(());
    }
    write_slow(cpu, mem, addr, size, value)
}

#[cold]
#[inline(never)]
fn write_slow<const ROUTED: bool, const ORDER: u8>(
    cpu: &mut CpuState,
    mem: &impl LegacyMemory<ROUTED, ORDER>,
    addr: u64,
    size: u8,
    value: u64,
) -> Result<(), Exit> {
    let mut fragments = Fragments::new();
    plan(
        cpu,
        mem,
        addr,
        size,
        AccessKind::Write,
        true,
        &mut fragments,
    )?;
    for f in fragments.iter() {
        if preparing(mem) {
            let mut tx = mem.transaction().unwrap().borrow_mut();
            for byte in 0..f.bytes {
                tx.overlay.push((
                    f.bus + u64::from(byte),
                    (value >> (f.shift + byte * 8)) as u8,
                ));
            }
            continue;
        }
        transfer_write(cpu, mem, f, value >> f.shift)?;
    }
    Ok(())
}

#[cold]
#[inline(never)]
pub(super) fn probe<const ROUTED: bool, const ORDER: u8>(
    cpu: &mut CpuState,
    mem: &impl LegacyMemory<ROUTED, ORDER>,
    addr: u64,
    size: u8,
) -> Result<(), Exit> {
    if let Some(operand) = mem.fast_operand() {
        return match operand.window(cpu, mem, addr, size, true) {
            Some(_) => Ok(()),
            None => lane_access(cpu, mem, addr, size, LaneAccess::Probe).map(|_| ()),
        };
    }
    plan(
        cpu,
        mem,
        addr,
        size,
        AccessKind::Write,
        false,
        &mut Fragments::new(),
    )
}

#[cold]
#[inline(never)]
pub(super) fn check_write_permission<const ROUTED: bool, const ORDER: u8>(
    cpu: &mut CpuState,
    mem: &impl LegacyMemory<ROUTED, ORDER>,
    addr: u64,
) -> Result<(), Exit> {
    if mem.fast_operand().is_some() {
        // The single-push ENTER lane checked the allocation address too.
        return Ok(());
    }
    // SDM Vol 2A §3.3 ENTER pp. 3-295–297 checks whether a write would
    // #PF without transferring an operand. ASSUMED: no A/D updates for
    // this check; neither ENTER nor Vol 3A §5.8 specifies them without
    // an access. Do not retain an operand plan or check physical backing.
    let privilege = if cpu.legacy.cpl == 3 && !mem.supervisor() {
        Privilege::User
    } else {
        Privilege::Supervisor
    };
    translate_linear(
        cpu,
        mem,
        addr as u32,
        1,
        AccessKind::Write,
        privilege,
        false,
    )
    .map(|_| ())
}

// Fetch performs the same read-permission walk but retains execute metadata.
// 80386 PRM §9.8.14 Fig. 9-8 pp. 9-17–18; Intel486 PRM §9.9.14
// Fig. 9-7 pp. 9-21–22: no I/D bit exists on these models.
pub(crate) fn translate_fetch(
    cpu: &mut CpuState,
    memory: &Memory,
    linear: u32,
    wrote: &Cell<bool>,
    tlb: Option<&std::cell::RefCell<Tlb>>,
) -> Result<u64, Exit> {
    if memory.host_fault_recovery() {
        fetch_bus::<true>(cpu, memory, linear, wrote, tlb)
    } else {
        fetch_bus::<false>(cpu, memory, linear, wrote, tlb)
    }
}

fn fetch_bus<const ROUTED: bool>(
    cpu: &mut CpuState,
    memory: &Memory,
    linear: u32,
    wrote: &Cell<bool>,
    tlb: Option<&std::cell::RefCell<Tlb>>,
) -> Result<u64, Exit> {
    let privilege = if cpu.legacy.cpl == 3 {
        Privilege::User
    } else {
        Privilege::Supervisor
    };
    let observe = |_, _| wrote.set(true);
    let mut mem = LegacyAccess::<ROUTED, 0, true>::new(memory, u32::MAX);
    mem.writes = Some(&observe);
    mem.paging.tlb = tlb;
    let t = translate_linear(cpu, &mem, linear, 1, AccessKind::Execute, privilege, true)?;
    Ok(legacy::physical_span(cpu, u32::MAX, u64::from(t.physical), 1).0)
}

#[cfg(feature = "test-hooks")]
pub(crate) fn scalar_for_test(
    code: &[u8],
    model: crate::CpuModel,
    cpu: &mut CpuState,
    memory: &Memory,
) -> Result<(), Exit> {
    if !matches!(
        model,
        crate::CpuModel::I80386 | crate::CpuModel::I80486Dx | crate::CpuModel::I80486DxCpuid
    ) || cpu.legacy.cr0 & 0x8000_0001 != 0x8000_0001
    {
        return Err(refusal(
            cpu,
            crate::UnsupportedSystemOperation::LegacyEntryFacility,
        ));
    }
    cpu.machine_flags_mask = model.machine_flags_mask();
    let context = legacy::derive_legacy_context(model.legacy_model(), cpu).map_err(|error| {
        refusal(
            cpu,
            crate::UnsupportedSystemOperation::InvalidLegacyContext(error),
        )
    })?;
    let ir = crate::lift::legacy::instruction_for_profile(
        code,
        cpu.rip as u32,
        context,
        model.profile(),
        crate::lift::legacy::alignment_mask(cpu),
    )
    .map_err(|_| refusal(cpu, crate::UnsupportedSystemOperation::LegacyInstruction))?;
    execute_for_test::<true, false>(
        &ir,
        cpu,
        memory,
        context,
        &mut tasks::SwitchState::default(),
    )
    .map(|_| ())
}

#[cfg(feature = "test-hooks")]
pub(crate) fn execute_for_test<const PAGED: bool, const V86: bool>(
    ir: &IrBlock,
    cpu: &mut CpuState,
    memory: &Memory,
    context: MachineContext,
    task_switch: &mut tasks::SwitchState,
) -> Result<(Outcome, Option<PortPlan>), Exit>
where
    PagingMode<PAGED>: PagingStorage,
{
    let mut scratch = vec![0; ir.temp_count as usize];
    let mem = LegacyAccess::<false, 0, PAGED>::new(memory, u32::MAX);
    let view = InstructionView {
        guest_start: ir.guest_start,
        guest_len: ir.guest_len,
        ops: &ir.ops,
        proven: false,
    };
    if PAGED {
        return execute::<false, 0, PAGED, V86>(
            ir,
            &view,
            cpu,
            &mem,
            &mut scratch,
            context,
            task_switch,
        );
    }
    execute_instruction::<false, 0, PAGED, V86>(
        ir,
        &InstructionView {
            guest_start: ir.guest_start,
            guest_len: ir.guest_len,
            ops: &ir.ops,
            proven: false,
        },
        cpu,
        &LegacyAccess::<false, 0, PAGED>::new(memory, u32::MAX),
        &mut scratch,
        context,
        task_switch,
    )
    .map(|outcome| (outcome, None))
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct PlanKey {
    addr: u32,
    size: u8,
    access: AccessKind,
    privilege: Privilege,
    cr3: u32,
    cr0: u32,
}

// One instruction/REP iteration owns these spans. No page-table lookup after
// the first operand store: operand bytes may themselves alias a later PTE.
pub(crate) struct PortPlan {
    inputs: Box<CpuState>,
    mapping_identity: std::sync::Arc<()>,
    spans: Vec<Fragment>,
    completed: usize,
    pending_mmio_linear: Option<u32>,
}

impl PortPlan {
    pub(crate) fn pending_mmio_linear_address(&self) -> Option<u32> {
        self.pending_mmio_linear
    }
    pub(crate) fn matches_owner(&self, cpu: &CpuState, memory: &Memory) -> bool {
        let Some(p) = cpu.port_string_in else {
            return false;
        };
        matches_cpu_inputs(&self.inputs, cpu)
            && std::sync::Arc::ptr_eq(&self.mapping_identity, &memory.mapping_identity())
            && self.inputs.pending_mmio == cpu.pending_mmio
            && (self.pending_mmio_linear.is_some()
                || self.inputs.pending_mmio_write == cpu.pending_mmio_write)
            && self.inputs.port_string_in.is_some_and(|owner| {
                // Only the requested port value may change the retained handoff.
                owner.rip == p.rip
                    && owner.next_ip == p.next_ip
                    && owner.instruction_end == p.instruction_end
                    && owner.base == p.base
                    && owner.offset == p.offset
                    && owner.next_index == p.next_index
                    && owner.next_count == p.next_count
                    && owner.addr_bits == p.addr_bits
                    && owner.elem == p.elem
                    && owner.rep == p.rep
                    && match (owner.value, p.value, cpu.pending_port_in) {
                        (None, None, Some(size)) => size == p.elem,
                        (None, Some(_), None) => true,
                        (Some(before), Some(after), None) => before == after,
                        _ => false,
                    }
            })
    }
}

#[derive(Default)]
pub(crate) struct Transaction {
    mapping_identity: Option<std::sync::Arc<()>>,
    /// Each planned access in plan order, with where its spans are.
    plans: Vec<(PlanKey, Spans)>,
    /// The spans of `plans`, and those of plans since dropped.
    spans: Vec<Fragment>,
    overlay: Vec<(u64, u8)>,
    preparing: bool,
    device_dummy: bool,
    frame_reads: bool,
    reads: Vec<(u64, u8, u64)>,
    prepared_reads: Vec<(u64, u8, Option<u64>)>,
    writes: Vec<(u64, u8, u64, bool)>,
    read_cursor: usize,
    write_cursor: usize,
    inputs: Option<Box<CpuState>>,
    task_phase: Option<(tasks::Stage, usize, usize)>,
    pending_mmio_linear: Option<u32>,
    /// The preview's copy of the walk's temporaries (`execute_with_retry`).
    preview_temps: Vec<u64>,
}

std::thread_local! {
    /// The last transaction this thread completed (`Attempt::recycle`),
    /// emptied in place, for the next instruction: its box moves, never the
    /// transaction.
    static SPARE_TRANSACTION: Cell<Option<Box<std::cell::RefCell<Transaction>>>> =
        const { Cell::new(None) };
}

/// The transaction of one attempt of an instruction or a delivery: the
/// retained one it resumes, or for a new one the thread's spare, so that a
/// steady stream of instructions allocates nothing and moves only a box.
/// An attempt lives in one call's frame; the retained transaction moves in
/// once, unboxed, so that resuming one allocates nothing either.
#[allow(clippy::large_enum_variant)]
enum Attempt {
    New(Box<std::cell::RefCell<Transaction>>),
    Resumed(std::cell::RefCell<Transaction>),
}

impl std::ops::Deref for Attempt {
    type Target = std::cell::RefCell<Transaction>;
    #[inline(always)]
    fn deref(&self) -> &Self::Target {
        match self {
            Self::New(tx) => tx,
            Self::Resumed(tx) => tx,
        }
    }
}

impl Attempt {
    /// `retained`, or a new transaction, still preparing (the spare is
    /// emptied when it is kept, `recycle`).
    #[inline(always)]
    fn begin(retained: Option<Transaction>, device_dummy: bool) -> Self {
        match retained {
            Some(tx) => Self::Resumed(std::cell::RefCell::new(tx)),
            None => {
                let mut tx = SPARE_TRANSACTION.take().unwrap_or_default();
                let fresh = tx.get_mut();
                fresh.preparing = true;
                fresh.device_dummy = device_dummy;
                Self::New(tx)
            }
        }
    }

    /// Keep a completed attempt's buffers, emptied, for the next `begin`.
    #[inline(always)]
    fn recycle(self) {
        let mut spare = match self {
            Self::New(tx) => tx,
            // A resumed transaction's buffers replace the spare's, which its
            // retention left empty (`retain`).
            Self::Resumed(tx) => match SPARE_TRANSACTION.take() {
                Some(mut spare) => {
                    *spare.get_mut() = tx.into_inner();
                    spare
                }
                None => Box::new(tx),
            },
        };
        spare.get_mut().clear();
        SPARE_TRANSACTION.set(Some(spare));
    }

    /// The transaction to retain for the instruction's retry, over the
    /// mapping of `memory`. Only `&mut Memory` replaces the mapping, so it
    /// is the one this attempt began over.
    #[cold]
    fn retain(self, memory: &Memory) -> Transaction {
        let mut tx = match self {
            Self::New(mut boxed) => {
                let tx = std::mem::take(boxed.get_mut());
                SPARE_TRANSACTION.set(Some(boxed));
                tx
            }
            Self::Resumed(tx) => tx.into_inner(),
        };
        if tx.mapping_identity.is_none() {
            tx.mapping_identity = Some(memory.mapping_identity());
        }
        tx
    }
}

impl Transaction {
    /// Empty every buffer in place and reset the rest, as `default` would.
    fn clear(&mut self) {
        let Self {
            mapping_identity,
            plans,
            spans,
            overlay,
            preparing,
            device_dummy,
            frame_reads,
            reads,
            prepared_reads,
            writes,
            read_cursor,
            write_cursor,
            inputs,
            task_phase,
            pending_mmio_linear,
            preview_temps: _,
        } = self;
        *mapping_identity = None;
        plans.clear();
        spans.clear();
        overlay.clear();
        *preparing = false;
        *device_dummy = false;
        *frame_reads = false;
        reads.clear();
        prepared_reads.clear();
        writes.clear();
        *read_cursor = 0;
        *write_cursor = 0;
        *inputs = None;
        *task_phase = None;
        *pending_mmio_linear = None;
    }

    /// The spans of the plan at `at` in `plans`.
    fn planned(&self, at: usize) -> &[Fragment] {
        &self.spans[self.plans[at].1.range()]
    }

    /// Every planned access with its spans, in plan order.
    fn planned_all(&self) -> impl Iterator<Item = (&PlanKey, &[Fragment])> {
        self.plans
            .iter()
            .map(|(key, spans)| (key, &self.spans[spans.range()]))
    }

    /// Keep `spans` as the plan of the access `key`, after the others.
    fn keep_plan(&mut self, key: PlanKey, spans: &[Fragment]) {
        let start = self.spans.len() as u32;
        self.spans.extend_from_slice(spans);
        self.plans.push((
            key,
            Spans {
                start,
                len: spans.len() as u8,
            },
        ));
    }

    /// Drop every plan (`task_cr3_loaded`).
    fn clear_plans(&mut self) {
        self.plans.clear();
        self.spans.clear();
    }

    pub(crate) fn matches_memory(&self, memory: &Memory) -> bool {
        self.mapping_identity
            .as_ref()
            .is_some_and(|identity| memory.is_mapping_identity(identity))
    }

    pub(crate) fn pending_mmio_linear_address(&self) -> Option<u32> {
        self.pending_mmio_linear
    }

    pub(crate) fn matches_inputs(&self, cpu: &CpuState) -> bool {
        let Some(inputs) = &self.inputs else {
            return true;
        };
        matches_cpu_inputs(inputs, cpu)
    }
}

fn matches_cpu_inputs(inputs: &CpuState, cpu: &CpuState) -> bool {
    macro_rules! same {
            ($($field:ident),* $(,)?) => {{
                let CpuState {
                    $($field: _,)*
                    flags: _, fpu_pad: _, pending_port_in: _,
                    pending_mmio: _, pending_mmio_write: _, port_string_in: _,
                    mmio_parts: _, mmio_parts_len: _, mmio_parts_rip: _,
                    mmio_retry_active: _, mmio_retry_cs: _,
                    cpuid_table: _, cpu_source: _, machine_operand_view: _,
                } = cpu;
                true $(&& inputs.$field == cpu.$field)*
            }};
        }
    // Completion slots and the transfer ledger are outputs of the bus handoff.
    // Numeric and system inputs own the retained image just as GPRs do.
    same!(
        gpr,
        rip,
        rflags_system,
        legacy,
        cs,
        ds,
        es,
        ss,
        fs,
        gs,
        fs_base,
        gs_base,
        xmm,
        ymm_hi,
        zmm_hi,
        kmask,
        mxcsr,
        fpr,
        fpu_top,
        fpu_cw,
        fpu_sw,
        fpu_empty,
        fpu_fip,
        fpu_fdp,
        fpu_fop,
        fpu_fcs,
        fpu_fds,
        fpu_model,
        fpu_emulation,
        x87_precision,
        x87_pointer_model,
        features,
        machine_flags_mask,
        debug_test_registers,
        numeric_error_route,
        external_numeric_error,
        task_io_map_base,
        task_debug_trap,
        cpuid_overrides,
        source_id,
        random_state,
    ) && inputs.flags == cpu.flags
        && same_arc(&inputs.cpuid_table, &cpu.cpuid_table)
        && same_arc(&inputs.cpu_source, &cpu.cpu_source)
}

fn same_arc<T: ?Sized>(a: &Option<std::sync::Arc<T>>, b: &Option<std::sync::Arc<T>>) -> bool {
    match (a, b) {
        (Some(a), Some(b)) => std::sync::Arc::ptr_eq(a, b),
        (None, None) => true,
        _ => false,
    }
}

fn preparing<const ROUTED: bool, const ORDER: u8>(mem: &impl LegacyMemory<ROUTED, ORDER>) -> bool {
    mem.transaction().is_some_and(|tx| tx.borrow().preparing)
}

#[cold]
#[inline(never)]
fn finish_plan<const ROUTED: bool, const ORDER: u8>(
    cpu: &mut CpuState,
    mem: &impl LegacyMemory<ROUTED, ORDER>,
    tx: &std::cell::RefCell<Transaction>,
) -> Result<bool, Exit> {
    let mut tx = tx.borrow_mut();
    let mut dirtied = false;
    for (key, spans) in tx.planned_all() {
        if key.access != AccessKind::Write {
            continue;
        }
        for f in spans {
            if f.dirty_complete {
                continue;
            }
            dirtied |= f.translation.pte & DIRTY == 0;
            if table_or(
                cpu,
                mem,
                f.linear,
                f.translation.pte_address,
                PagingWalkLevel::Table,
                f.translation.pte,
                DIRTY,
            )?
            .is_none()
            {
                if let Some(tlb) = mem.tlb() {
                    tlb.borrow_mut().remove(f.linear, Advance::DirtyFailed);
                }
                return Ok(false);
            }
            if let Some(tlb) = mem.tlb() {
                tlb.borrow_mut().dirty(f.linear, f.translation);
            }
        }
    }
    // A source can alias a PTE whose D bit was just set. Re-evaluate the
    // prepared instruction with those physical walk writes already visible.
    if !dirtied {
        let Transaction { plans, spans, .. } = &mut *tx;
        for (key, at) in plans.iter() {
            if key.access == AccessKind::Write {
                for f in &mut spans[at.range()] {
                    f.dirty_complete = true;
                }
            }
        }
    }
    Ok(!dirtied)
}

/// Temporaries kept on the stack (`with_zeroed_temps`); more go on the
/// heap. A block numbers its temporaries per instruction and keeps the
/// largest count.
const INLINE_TEMPS: usize = 64;

/// Run `f` on `count` zeroed temporaries, zeroing no more than a singleton
/// block of a few temporaries needs.
#[inline(always)]
fn with_zeroed_temps<R>(count: usize, f: impl FnOnce(&mut [u64]) -> R) -> R {
    if count <= 16 {
        f(&mut [0; 16][..count])
    } else if count <= INLINE_TEMPS {
        f(&mut [0; INLINE_TEMPS][..count])
    } else {
        f(&mut vec![0; count])
    }
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn execute<const ROUTED: bool, const ORDER: u8, const PAGED: bool, const V86: bool>(
    block: &IrBlock,
    ir: &InstructionView<'_>,
    cpu: &mut CpuState,
    original: &LegacyAccess<'_, ROUTED, ORDER, PAGED>,
    temps: &mut [u64],
    context: MachineContext,
    task_switch: &mut tasks::SwitchState,
) -> Result<(Outcome, Option<PortPlan>), Exit>
where
    PagingMode<PAGED>: PagingStorage,
{
    execute_with_retry::<ROUTED, ORDER, PAGED, V86>(
        block,
        ir,
        cpu,
        original,
        temps,
        context,
        task_switch,
        None,
        &mut None,
    )
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn execute_with_retry<
    const ROUTED: bool,
    const ORDER: u8,
    const PAGED: bool,
    const V86: bool,
>(
    block: &IrBlock,
    ir: &InstructionView<'_>,
    cpu: &mut CpuState,
    original: &LegacyAccess<'_, ROUTED, ORDER, PAGED>,
    temps: &mut [u64],
    context: MachineContext,
    task_switch: &mut tasks::SwitchState,
    writes: Option<Groups>,
    retry: &mut Option<Transaction>,
) -> Result<(Outcome, Option<PortPlan>), Exit>
where
    PagingMode<PAGED>: PagingStorage,
{
    loop {
        if retry
            .as_ref()
            .is_some_and(|tx| !tx.matches_memory(original.raw()))
        {
            return Err(refusal(
                cpu,
                crate::UnsupportedSystemOperation::LegacyEntryFacility,
            ));
        }
        let retained = retry.take();
        let resuming = retained.is_some();
        debug_assert!(writes.is_none_or(|writes| writes == Groups::of_ops(ir.ops)));
        let groups = Groups::written(
            writes.unwrap_or_else(|| Groups::of_ops(ir.ops)),
            cpu,
            task_switch,
        );
        let tx = Attempt::begin(
            retained,
            !resuming
                && ir.ops.iter().all(|op| match op {
                    IrOp::Legacy(op) => matches!(
                        op,
                        L::Checkpoint
                            | L::I486Gate
                            | L::Address { .. }
                            | L::Flat32Address { .. }
                            | L::SegmentedAddress { .. }
                            | L::ReadSelector { .. }
                            | L::LiveField { .. }
                            | L::Push { .. }
                            | L::Pop { .. }
                            | L::AdjustStack { .. }
                            | L::String { .. }
                            | L::Enter { .. }
                            | L::Leave { .. }
                            | L::All { .. }
                            | L::Flags { .. }
                            | L::Table { .. }
                            | L::Privileged { .. }
                            | L::LoadMsw { .. }
                            | L::Coprocessor { .. }
                            | L::CoprocessorOverrun { .. }
                            | L::FusedPush32 { .. }
                            | L::FusedPop32 { .. }
                    ),
                    IrOp::Jump { .. } | IrOp::Branch { .. } => false,
                    _ => true,
                }),
        );
        {
            let mut tx = tx.borrow_mut();
            // Task continuations resume their saved phase; ordinary instructions
            // replay from their checkpoint and consume their earlier visits.
            let task_resume = resuming && task_switch.context().is_some();
            let (read, write) = if task_resume {
                tx.task_phase
                    .map_or((tx.reads.len(), tx.writes.len()), |(_, read, write)| {
                        (read, write)
                    })
            } else {
                (0, 0)
            };
            tx.read_cursor = read;
            tx.write_cursor = write;
        }
        let mut mem =
            LegacyAccess::<ROUTED, ORDER, true>::new(&original.access.0, original.physical_mask);
        mem.writes = original.writes;
        mem.paging.transaction = Some(&tx);
        mem.paging.tlb = original.tlb();
        // The instruction's state before it runs: the preview's rollback
        // image, and the commit's, which that rollback restores. Taken once,
        // in place.
        let before_commit = Destinations::of(cpu, groups);
        if !resuming || tx.borrow().preparing {
            if resuming {
                tx.borrow_mut().prepared_reads.clear();
                tx.borrow_mut().overlay.clear();
            }
            // The preview runs on the instruction's own state and is rolled
            // back from its images: only the groups its ops write and the
            // ledger change (`Groups::written`), so restoring both is the
            // copy it ran on.
            let destinations = &before_commit;
            let ledger = Ledger::of(cpu, groups);
            #[cfg(debug_assertions)]
            let untouched = Untouched::of(cpu);
            // Only an op that can switch tasks or deliver an event, each in
            // every group, reads or writes the switch state beyond the marks
            // every instruction clears (`enter_instruction`); without one
            // the preview's copy need not be one.
            let mut preview_tasks = if groups.has(Groups::TABLES) {
                task_switch.clone()
            } else {
                tasks::SwitchState::default()
            };
            let guard = PreviewGuard {
                cpu: &mut *cpu,
                destinations,
                ledger: &ledger,
            };
            // The preview runs on a copy of the temporaries, kept in the
            // transaction's buffer.
            let mut preview_temps = std::mem::take(&mut tx.borrow_mut().preview_temps);
            preview_temps.clear();
            preview_temps.extend_from_slice(temps);
            let preview = execute_instruction::<ROUTED, ORDER, true, V86>(
                block,
                ir,
                guard.cpu,
                &mem,
                &mut preview_temps,
                context,
                &mut preview_tasks,
            );
            std::mem::forget(guard);
            tx.borrow_mut().preview_temps = preview_temps;
            #[cfg(debug_assertions)]
            untouched.check(cpu, groups);
            destinations.restore(cpu);
            if let Err(exit) = preview {
                if tx.borrow().frame_reads && matches!(exit, Exit::MmioRead { .. }) {
                    retain_frame_answers(cpu, &ledger);
                    tx.borrow_mut().inputs = Some(Box::new(cpu.clone()));
                    *retry = Some(tx.retain(original.raw()));
                    return Err(exit);
                }
                ledger.restore(cpu);
                if !preview_tasks.committed {
                    publish_cr2(cpu, &exit);
                    tx.recycle();
                    return Err(exit);
                }
                // Hardware task switches have their own commit boundary. Replay the
                // outgoing saves and incoming commit even when the new task faults
                // (80386 PRM §7.5 pp. 7-8–9; design §3.7).
            } else {
                ledger.restore(cpu);
            }
            match finish_plan(cpu, &mem, &tx) {
                Ok(true) => {}
                Ok(false) => {
                    tx.recycle();
                    continue;
                }
                Err(exit) => {
                    tx.recycle();
                    return Err(exit);
                }
            }
            let mut tx = tx.borrow_mut();
            tx.preparing = false;
            tx.read_cursor = 0;
        }
        #[cfg(debug_assertions)]
        debug_assert!(
            before_commit == Destinations::of(cpu, groups),
            "the commit's image is the preview's"
        );
        #[cfg(debug_assertions)]
        let untouched = Untouched::of(cpu);
        let result = execute_instruction::<ROUTED, ORDER, true, V86>(
            block,
            ir,
            cpu,
            &mem,
            temps,
            context,
            task_switch,
        );
        #[cfg(debug_assertions)]
        untouched.check(cpu, groups);
        let outcome = match result {
            Ok(outcome) => outcome,
            Err(exit) => {
                if matches!(
                    exit,
                    Exit::MmioRead { .. } | Exit::MmioWrite { .. } | Exit::UnmappedMemory { .. }
                ) {
                    tx.borrow_mut().inputs = Some(Box::new(cpu.clone()));
                    *retry = Some(tx.retain(original.raw()));
                } else {
                    tx.recycle();
                }
                return Err(exit);
            }
        };
        // RAM stores commit only after every irreversible device transfer has
        // completed. Reads below see the staged stores in instruction order.
        let next_ip = cpu.rip;
        if !task_switch.committed {
            cpu.rip = before_commit.rip();
        }
        if let Err(exit) = commit_ram(cpu, &mem) {
            if !task_switch.committed {
                restore_destinations(cpu, &before_commit);
            }
            tx.borrow_mut().inputs = Some(Box::new(cpu.clone()));
            *retry = Some(tx.retain(original.raw()));
            return Err(exit);
        }
        cpu.rip = next_ip;
        let input = cpu.port_string_in.map(|p| {
            let linear = (p.base as u32).wrapping_add(p.offset as u32);
            let spans = tx
                .borrow()
                .planned_all()
                .find(|(key, _)| {
                    key.addr == linear && key.size == p.elem && key.access == AccessKind::Write
                })
                .expect("preflighted INS destination")
                .1
                .to_vec();
            PortPlan {
                inputs: Box::new(cpu.clone()),
                mapping_identity: original.raw().mapping_identity(),
                spans,
                completed: 0,
                pending_mmio_linear: None,
            }
        });
        tx.recycle();
        return Ok((outcome, input));
    }
}

#[cold]
#[inline(never)]
pub(super) fn byte_bus<const ROUTED: bool, const ORDER: u8>(
    cpu: &mut CpuState,
    mem: &impl LegacyMemory<ROUTED, ORDER>,
    linear: u64,
    access: AccessKind,
) -> Result<u64, Exit> {
    let mut spans = Fragments::new();
    plan(cpu, mem, linear, 1, access, false, &mut spans)?;
    Ok(spans[0].bus)
}

#[cold]
#[inline(never)]
pub(super) fn probe_descriptor_cas<const ROUTED: bool, const ORDER: u8>(
    cpu: &mut CpuState,
    mem: &impl LegacyMemory<ROUTED, ORDER>,
    address: u32,
) -> Result<(), Exit> {
    // A lane proved access by access (`tlb_lane`) never walks: a descriptor
    // whose A bit is clear replays on the transaction path before any write.
    if mem
        .fast_operand()
        .is_some_and(FastOperand::proves_each_access)
    {
        mem.fast_miss();
        return Err(fast_miss_exit(cpu));
    }
    let mut spans = Fragments::new();
    plan(
        cpu,
        mem,
        u64::from(address),
        1,
        AccessKind::Write,
        false,
        &mut spans,
    )?;
    if mem.raw().region_kind(spans[0].bus, 1) == Ok(crate::RegionKind::Trap) {
        return Err(refusal(
            cpu,
            crate::UnsupportedSystemOperation::LegacyInstruction,
        ));
    }
    Ok(())
}

#[cold]
#[inline(never)]
pub(super) fn descriptor_cas<const ROUTED: bool, const ORDER: u8>(
    cpu: &mut CpuState,
    mem: &impl LegacyMemory<ROUTED, ORDER>,
    address: u32,
    expected: u64,
    value: u64,
) -> Result<u64, Exit> {
    probe_descriptor_cas(cpu, mem, address)?;
    if preparing(mem) {
        let observed = read(cpu, mem, u64::from(address), 1, AccessKind::Write)?;
        // The committing phase uses a physical CAS rather than an operand
        // read visit. Keep the ordinary operand snapshot cursor aligned.
        if let Some(tx) = mem.transaction() {
            let mut tx = tx.borrow_mut();
            tx.prepared_reads.pop();
            tx.read_cursor -= 1;
        }
        if observed == expected {
            write(cpu, mem, u64::from(address), 1, value)?;
        }
        return Ok(observed);
    }
    let mut spans = Fragments::new();
    plan(
        cpu,
        mem,
        u64::from(address),
        1,
        AccessKind::Write,
        true,
        &mut spans,
    )?;
    let f = &spans[0];
    // Inside a strict lane this plan commits the page's A/D and the CAS the
    // descriptor's A before the frame stores; no later access may miss.
    #[cfg(debug_assertions)]
    if mem.fast_operand().is_some() {
        LANE_COMMITTED.with(|committed| committed.set(true));
    }
    let observed = mem
        .raw()
        .atomic_cas(f.bus, expected, value, 1)
        .map_err(|trap| {
            let StepResult::Exit(exit) =
                trap_out(cpu, cpu.rip, trap, f.bus, 1, AccessKind::Write, value).into_step()
            else {
                unreachable!()
            };
            crate::fault::qualify_legacy_bus(exit, u64::from(address), f.bus)
        })?;
    if observed == expected {
        mem.note_write(f.bus, 1);
    }
    Ok(observed)
}

#[cold]
#[inline(never)]
pub(super) fn locked<const ROUTED: bool, const ORDER: u8>(
    cpu: &mut CpuState,
    mem: &impl LegacyMemory<ROUTED, ORDER>,
    linear: u64,
    src: u64,
    size: u8,
    update: super::super::integer::LockedUpdate,
) -> Result<u64, Exit> {
    let mut spans = Fragments::new();
    plan(cpu, mem, linear, size, AccessKind::Write, true, &mut spans)?;
    if !preparing(mem) && spans.len() == 1 {
        let f = &spans[0];
        let result = match update {
            super::super::integer::LockedUpdate::Cas(expected) => {
                mem.raw().atomic_cas(f.bus, expected, src, size)
            }
            super::super::integer::LockedUpdate::Rmw(op) => {
                mem.raw().atomic_rmw(f.bus, src, size, op)
            }
        };
        match result {
            Ok(value) => {
                mem.note_write(f.bus, size);
                return Ok(value);
            }
            Err(MemTrap::Mmio) => {}
            Err(trap) => {
                let StepResult::Exit(exit) =
                    trap_out(cpu, cpu.rip, trap, f.bus, size, AccessKind::Write, src).into_step()
                else {
                    unreachable!()
                };
                return Err(crate::fault::qualify_legacy_bus(exit, linear, f.bus));
            }
        }
    }
    // SDM Vol 3A §11.1.2.2 pp. 11-4–5; design §3.4: one retained
    // snapshot for the scatter operand, with the existing single-vCPU contract.
    // The transaction retains reads and completed writes across bus handoffs.
    let old = read(cpu, mem, linear, size, AccessKind::Write)?;
    write(cpu, mem, linear, size, update.apply(old, src, size))?;
    Ok(old)
}

/// Declares the rollback groups of [`Destinations`] and [`Ledger`] over named
/// `CpuState` fields (and `LegacyCpuState` fields, under `legacy`).
/// `instruction_images_are_complete` destructures both structs without `..`,
/// so a field appended to either does not compile until it is placed in
/// exactly one group or in the excluded list, with the reason it is
/// excluded: a field named twice is a duplicate binding, one left out is a
/// missing one.
macro_rules! instruction_images {
    (
        $(
            $(#[$meta:meta])*
            group $group:ident {
                $($field:ident: $ty:ty),* $(,)?
                $(; legacy { $($lfield:ident: $lty:ty),* $(,)? })?
            }
        )*
        excluded { $($excluded:ident),* $(,)? }
    ) => {
        $(
            $(#[$meta])*
            #[derive(Clone, Copy)]
            #[cfg_attr(debug_assertions, derive(PartialEq))]
            pub(super) struct $group {
                $($field: $ty,)*
                $($($lfield: $lty,)*)?
            }

            impl $group {
                #[inline(always)]
                fn of(cpu: &CpuState) -> Self {
                    Self {
                        $($field: cpu.$field,)*
                        $($($lfield: cpu.legacy.$lfield,)*)?
                    }
                }

                #[inline(always)]
                fn restore(&self, cpu: &mut CpuState) {
                    $(cpu.$field = self.$field;)*
                    $($(cpu.legacy.$lfield = self.$lfield;)*)?
                }
            }
        )*

        /// Never called: it compiles only while every field of `CpuState`
        /// and `LegacyCpuState` is in one group or excluded.
        #[allow(dead_code)]
        fn instruction_images_are_complete(cpu: &CpuState) {
            let CpuState {
                $($($field: _,)*)*
                legacy: crate::legacy::LegacyCpuState {
                    $($($($lfield: _,)*)?)*
                },
                $($excluded: _,)*
                machine_operand_view: _,
            } = cpu;
        }
    };
}

instruction_images! {
    /// The registers every instruction can write: the general registers,
    /// RIP, RFLAGS, and CR2, which a page fault publishes
    /// (`execute_instruction`). Always in a rollback image.
    group Core {
        gpr: [u64; 16],
        rip: u64,
        flags: crate::state::Flags,
        rflags_system: u64;
        legacy {
            cr2: u32,
        }
    }
    /// The port-input handoff: IN/INS and its retained element.
    group Io {
        pending_port_in: Option<u8>,
        port_string_in: Option<crate::state::PortStringIn>,
    }
    /// Segment registers, their hidden caches and the CPL they carry.
    group Segments {
        cs: u16,
        ds: u16,
        es: u16,
        ss: u16,
        fs: u16,
        gs: u16,
        fs_base: u64,
        gs_base: u64;
        legacy {
            segments: [crate::legacy::SegmentCache; 6],
            cpl: u8,
            reset_fetch: u8,
        }
    }
    /// The descriptor-table registers, LDTR, TR and the task-switch state
    /// beside them.
    group Tables {
        task_io_map_base: u16,
        task_debug_trap: u8;
        legacy {
            gdtr: crate::legacy::TableRegister,
            idtr: crate::legacy::TableRegister,
            ldtr: crate::legacy::SystemSegment,
            tr: crate::legacy::SystemSegment,
        }
    }
    /// Control, debug and test registers but CR2, the board's A20 line,
    /// the model's mode latches and the processor configuration.
    group Control {
        debug_test_registers: [u32; 8],
        fpu_emulation: bool,
        features: crate::features::GuestCpuFeatures,
        machine_flags_mask: u32,
        source_id: u64,
        random_state: u64;
        legacy {
            cr0: u32,
            cr3: u32,
            a20_enabled: u8,
            reserved: u8,
        }
    }
    /// The x87 and MXCSR state and the numeric-error wiring.
    group X87 {
        fpr: [[u8; 10]; 8],
        fpu_top: u32,
        fpu_cw: u16,
        fpu_pad: u16,
        fpu_empty: u8,
        fpu_sw: u16,
        fpu_fip: u64,
        fpu_fdp: u64,
        fpu_fop: u16,
        fpu_fcs: u16,
        fpu_fds: u16,
        x87_precision: crate::state::X87Precision,
        x87_pointer_model: crate::state::X87PointerModel,
        fpu_model: crate::state::FpuModel,
        mxcsr: u32,
        numeric_error_route: crate::state::NumericErrorRoute,
        external_numeric_error: crate::state::ExternalNumericErrorState,
    }
    /// The bus-handoff ledger's pending completions and owner. Always in a
    /// rollback image: it is small.
    group LedgerHead {
        pending_mmio: Option<u64>,
        pending_mmio_write: bool,
        mmio_parts_len: u8,
        mmio_parts_rip: u64,
        mmio_retry_active: bool,
        mmio_retry_cs: u16,
    }
    /// The ledger's entries, 1 KiB.
    group LedgerParts {
        mmio_parts: [(u64, u64); 64],
    }
    excluded {
        // The vector register file. Only vector IR ops (and the
        // FXRSTOR/XRSTOR helpers, IR ops of their own) write it; none is a
        // Machine op (`supported`). Paging needs PE
        // (`legacy::derive_legacy_context`), so a paged context is checked,
        // and `execute_instruction` refuses a block with any other op before
        // its first effect.
        xmm,
        ymm_hi,
        zmm_hi,
        kmask,
        // Embedder configuration that no instruction writes.
        cpuid_table,
        cpuid_overrides,
        cpu_source,
    }
}

/// The rollback groups an instruction can write ([`Groups::written`]); a
/// [`Destinations`] or [`Ledger`] image holds those only. `CORE` is in
/// every set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Groups(u8);

impl Groups {
    pub(super) const CORE: Self = Self(0);
    pub(super) const IO: Self = Self(1);
    pub(super) const SEGMENTS: Self = Self(2);
    pub(super) const TABLES: Self = Self(4);
    pub(super) const CONTROL: Self = Self(8);
    pub(super) const X87: Self = Self(16);
    /// The ledger's entries (`LedgerParts`).
    pub(super) const LEDGER: Self = Self(32);
    pub(super) const ALL: Self = Self(63);
    /// Not a group: an IRET, which is a task return, and writes every
    /// group, when NT is set (80386 PRM §7.6 p. 7-10; `written`).
    const NESTED_RETURN: Self = Self(64);

    #[inline(always)]
    pub(super) const fn has(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }

    #[inline(always)]
    const fn with(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// The groups the instruction `ops` can write: the union over its ops
    /// (`op_writes`), every group for an op not named there. Kept per
    /// instruction in a paged block's table (`Insn::writes`).
    pub(super) fn of_ops(ops: &[IrOp]) -> Self {
        ops.iter()
            .fold(Self::CORE, |groups, op| groups.with(op_writes(op)))
    }

    /// The groups an instruction whose ops write `ops` (`of_ops`) can
    /// write when it runs on `cpu`: every group for the resumption of a
    /// task switch (which runs in place of the ops), plus the port handoff
    /// while one is in flight and the ledger's entries while the ledger is
    /// live (a pending completion is consumed into an entry). Debug builds
    /// check, at every preview and commit, that the groups left out are
    /// unchanged.
    #[inline]
    pub(super) fn written(ops: Self, cpu: &CpuState, tasks: &tasks::SwitchState) -> Self {
        if tasks.context().is_some() {
            return Self::ALL;
        }
        let mut groups = ops;
        if groups.has(Self::NESTED_RETURN) {
            groups = if cpu.rflags_system & 0x4000 != 0 {
                Self::ALL
            } else {
                Self(groups.0 & Self::ALL.0)
            };
        }
        if cpu.pending_port_in.is_some() || cpu.port_string_in.is_some() {
            groups = groups.with(Self::IO);
        }
        // Without a pending completion an access to a device records
        // nothing: it hands off (`transfer_read`, `transfer_write`). The
        // other appends are the ops' own (`op_writes`).
        if cpu.mmio_retry_active
            || cpu.mmio_parts_len != 0
            || cpu.pending_mmio.is_some()
            || cpu.pending_mmio_write
        {
            groups = groups.with(Self::LEDGER);
        }
        groups
    }
}

/// The groups one Machine op can write beyond `CORE`. An op not named here
/// can write any.
fn op_writes(op: &IrOp) -> Groups {
    match op {
        IrOp::InsnStart { .. }
        | IrOp::ReadReg { .. }
        | IrOp::ReadSelector { .. }
        | IrOp::SegLimitCheck { .. }
        | IrOp::Add { .. }
        | IrOp::Adc { .. }
        | IrOp::Sub { .. }
        | IrOp::Sbb { .. }
        | IrOp::And { .. }
        | IrOp::Or { .. }
        | IrOp::Xor { .. }
        | IrOp::Shl { .. }
        | IrOp::Shr { .. }
        | IrOp::Sar { .. }
        | IrOp::Rol { .. }
        | IrOp::Ror { .. }
        | IrOp::Rcl { .. }
        | IrOp::Rcr { .. }
        | IrOp::DoubleShift { .. }
        | IrOp::Sext { .. }
        | IrOp::Mul { .. }
        | IrOp::Div { .. }
        | IrOp::GetCond { .. }
        | IrOp::BitScan { .. }
        | IrOp::Bt { .. }
        | IrOp::Bswap { .. }
        | IrOp::Load { .. }
        | IrOp::Store { .. }
        | IrOp::AtomicRmw { .. }
        | IrOp::AtomicCas { .. }
        | IrOp::Jump { .. }
        | IrOp::Branch { .. }
        | IrOp::LoopCx { .. }
        | IrOp::SetIf { .. }
        | IrOp::SetDf { .. }
        | IrOp::SetCf { .. }
        | IrOp::Lahf
        | IrOp::Sahf
        | IrOp::Bcd { .. }
        | IrOp::Fence { .. }
        | IrOp::Hlt => Groups::CORE,
        // IN keeps its pending input (`CpuState::pending_port_in`).
        IrOp::PortIo { .. } => Groups::IO,
        IrOp::WriteReg { reg, .. } if reg.gpr_index().is_some() || *reg == Reg::Rip => Groups::CORE,
        IrOp::WriteReg { .. } => Groups::SEGMENTS,
        IrOp::X87 { .. } => Groups::X87,
        IrOp::Legacy(op) => match op {
            L::I486Gate
            | L::Checkpoint
            | L::LiveField { .. }
            | L::Address { .. }
            | L::Flat32Address { .. }
            | L::SegmentedAddress { .. }
            | L::ReadSelector { .. }
            | L::Push { .. }
            | L::Pop { .. }
            | L::AdjustStack { .. }
            | L::Flags { .. }
            | L::All { .. }
            | L::Loop { .. }
            | L::Leave { .. }
            | L::DirectStackAddress { .. }
            | L::FusedPush { .. }
            | L::FusedPop { .. }
            | L::FusedPush32 { .. }
            | L::FusedPop32 { .. }
            | L::Table { load: false, .. }
            // A test that raises its fault, or nothing; the I/O permission
            // tests read the TSS and its bitmap only.
            | L::Privileged { .. }
            | L::Coprocessor { .. }
            | L::Transfer { cs: None, .. }
            | L::Return { far: false, .. } => Groups::CORE,
            L::String { kind, .. } if !matches!(kind, StrOp::Ins | StrOp::Outs) => Groups::CORE,
            // ENTER keeps its frame-pointer identities in the ledger.
            L::Enter { .. } => Groups::LEDGER,
            // A descriptor load keeps the descriptor as read in the ledger
            // (`legacy::remember`).
            L::LoadSegment { .. } | L::Return { far: true, .. } => {
                Groups::SEGMENTS.with(Groups::LEDGER)
            }
            // An IRET reloads CS and SS and can clear the data segments.
            L::Iret { .. } | L::CheckTaskReturn => Groups::SEGMENTS
                .with(Groups::LEDGER)
                .with(Groups::NESTED_RETURN),
            // MOV from CRn, DRn or TRn writes a temporary; INVLPG, INVD and
            // WBINVD change only the TLB.
            L::ReadControl { .. }
            | L::ReadDebugTest { .. }
            | L::InvalidatePage { .. }
            | L::I486Invalidate => Groups::CORE,
            // MOV to CR0 and CLTS write CR0 (`legacy::write_cr0`, which
            // enters CPL 0 when PE changes, as for LMSW); MOV to CR3 and to
            // a debug or test register write that register only.
            L::WriteControl { .. } | L::ClearTs => Groups::CONTROL.with(Groups::SEGMENTS),
            L::WriteDebugTest { .. } => Groups::CONTROL,
            L::Table { load: true, .. } => Groups::TABLES,
            L::LoadSystemSegment { .. } => Groups::TABLES.with(Groups::LEDGER),
            // LMSW writes CR0, and `legacy::write_cr0` enters CPL 0 when PE
            // changes. LMSW cannot clear PE and paging implies it, so a
            // paged lane never sees that, but the CPL is in `Segments`.
            L::LoadMsw { .. } => Groups::CONTROL.with(Groups::SEGMENTS),
            _ => Groups::ALL,
        },
        _ => Groups::ALL,
    }
}

/// What a Machine instruction that ends early is rolled back to: the
/// `CpuState` fields of its [`Groups`], outside the bus-handoff [`Ledger`].
/// Fixed-size and allocation-free.
#[derive(Clone, Copy)]
#[cfg_attr(debug_assertions, derive(PartialEq))]
pub(super) struct Destinations {
    core: Core,
    io: Option<Io>,
    segments: Option<Segments>,
    tables: Option<Tables>,
    control: Option<Control>,
    x87: Option<X87>,
}

impl Destinations {
    #[inline(always)]
    pub(super) fn of(cpu: &CpuState, groups: Groups) -> Self {
        // Each group is copied into its place, once.
        let mut image = Self {
            core: Core::of(cpu),
            io: None,
            segments: None,
            tables: None,
            control: None,
            x87: None,
        };
        if groups.has(Groups::IO) {
            image.io = Some(Io::of(cpu));
        }
        if groups.has(Groups::SEGMENTS) {
            image.segments = Some(Segments::of(cpu));
        }
        if groups.has(Groups::TABLES) {
            image.tables = Some(Tables::of(cpu));
        }
        if groups.has(Groups::CONTROL) {
            image.control = Some(Control::of(cpu));
        }
        if groups.has(Groups::X87) {
            image.x87 = Some(X87::of(cpu));
        }
        image
    }

    #[inline(always)]
    pub(super) fn rip(&self) -> u64 {
        self.core.rip
    }

    #[inline(always)]
    pub(super) fn restore(&self, cpu: &mut CpuState) {
        self.core.restore(cpu);
        if let Some(io) = &self.io {
            io.restore(cpu);
        }
        if let Some(segments) = &self.segments {
            segments.restore(cpu);
        }
        if let Some(tables) = &self.tables {
            tables.restore(cpu);
        }
        if let Some(control) = &self.control {
            control.restore(cpu);
        }
        if let Some(x87) = &self.x87 {
            x87.restore(cpu);
        }
    }
}

/// The bus-handoff ledger (`CpuState::mmio_parts` and its completion
/// slots): its head always, its entries with [`Groups::LEDGER`]. A rollback
/// of an instruction's destinations keeps it: an already consumed device
/// answer must not come back.
#[derive(Clone, Copy)]
pub(super) struct Ledger {
    head: LedgerHead,
    parts: Option<LedgerParts>,
}

impl Ledger {
    #[inline(always)]
    pub(super) fn of(cpu: &CpuState, groups: Groups) -> Self {
        // The entries, 1 KiB, are copied into their place, once.
        let mut image = Self {
            head: LedgerHead::of(cpu),
            parts: None,
        };
        if groups.has(Groups::LEDGER) {
            image.parts = Some(LedgerParts::of(cpu));
        }
        image
    }

    #[inline(always)]
    pub(super) fn restore(&self, cpu: &mut CpuState) {
        self.head.restore(cpu);
        if let Some(parts) = &self.parts {
            parts.restore(cpu);
        }
    }
}

/// Every group, as it was, to check after a preview or a commit that an
/// instruction wrote none outside its [`Groups`] (debug builds), and the
/// fields no group holds: a Machine instruction must leave them unchanged.
#[cfg(debug_assertions)]
pub(super) struct Untouched {
    destinations: Destinations,
    ledger: Ledger,
    xmm: [u128; 32],
    ymm_hi: [u128; 32],
    zmm_hi: [[u128; 2]; 32],
    kmask: [u64; 8],
    cpuid_table: Option<*const crate::features::CpuidTable>,
    cpuid_overrides: (usize, Option<u64>),
    cpu_source: Option<*const ()>,
}

#[cfg(debug_assertions)]
impl Untouched {
    pub(super) fn of(cpu: &CpuState) -> Self {
        Self {
            destinations: Destinations::of(cpu, Groups::ALL),
            ledger: Ledger::of(cpu, Groups::ALL),
            xmm: cpu.xmm,
            ymm_hi: cpu.ymm_hi,
            zmm_hi: cpu.zmm_hi,
            kmask: cpu.kmask,
            cpuid_table: cpu.cpuid_table.as_ref().map(std::sync::Arc::as_ptr),
            cpuid_overrides: (cpu.cpuid_overrides.leaves.len(), cpu.cpuid_overrides.xcr0),
            cpu_source: cpu
                .cpu_source
                .as_ref()
                .map(|s| std::sync::Arc::as_ptr(s).cast::<()>()),
        }
    }

    /// `cpu` differs from the image only in `groups`, the core and the
    /// ledger's head.
    pub(super) fn check(&self, cpu: &CpuState, groups: Groups) {
        let now = Self::of(cpu);
        let (before, after) = (&self.destinations, &now.destinations);
        for (group, same) in [
            (Groups::IO, before.io == after.io),
            (Groups::SEGMENTS, before.segments == after.segments),
            (Groups::TABLES, before.tables == after.tables),
            (Groups::CONTROL, before.control == after.control),
            (Groups::X87, before.x87 == after.x87),
            (Groups::LEDGER, self.ledger.parts == now.ledger.parts),
        ] {
            assert!(
                same || groups.has(group),
                "a Machine instruction wrote {group:?} outside its rollback groups {groups:?}"
            );
        }
        assert!(
            self.xmm == now.xmm
                && self.ymm_hi == now.ymm_hi
                && self.zmm_hi == now.zmm_hi
                && self.kmask == now.kmask
                && self.cpuid_table == now.cpuid_table
                && self.cpuid_overrides == now.cpuid_overrides
                && self.cpu_source == now.cpu_source,
            "a Machine instruction wrote state outside its rollback image"
        );
    }
}

/// A preview in progress on the instruction's own state: unwinding out of it
/// rolls the state back from its images, so that a panic leaves the inputs
/// as the copy the preview once ran on left them. A completed preview is
/// `std::mem::forget`ed and rolls back itself; the guard costs nothing then.
struct PreviewGuard<'a> {
    cpu: &'a mut CpuState,
    destinations: &'a Destinations,
    ledger: &'a Ledger,
}

impl Drop for PreviewGuard<'_> {
    #[cold]
    fn drop(&mut self) {
        self.destinations.restore(self.cpu);
        self.ledger.restore(self.cpu);
    }
}

// Architectural rollback must not resurrect an already consumed device answer.
// The translated transaction and its transfer visits live outside CpuState.
fn restore_destinations(cpu: &mut CpuState, before: &Destinations) {
    before.restore(cpu);
}

// The largest x87 memory image: FRSTOR/FNSAVE's 108 bytes (SDM Vol 1
// §8.1.10 Fig. 8-13; `x87::mem_operand_bytes`).
const FP_IMAGE_BYTES: usize = 108;

struct FpBuffer {
    base: u64,
    bytes: std::cell::RefCell<[u8; FP_IMAGE_BYTES]>,
    stored: Cell<bool>,
}
impl crate::x87::FpMem for FpBuffer {
    fn load(&self, addr: u64, out: &mut [u8]) -> bool {
        let offset = (addr as u32).wrapping_sub(self.base as u32) as usize;
        out.copy_from_slice(&self.bytes.borrow()[offset..offset + out.len()]);
        true
    }
    fn store(&self, addr: u64, bytes: &[u8]) -> bool {
        let offset = (addr as u32).wrapping_sub(self.base as u32) as usize;
        self.bytes.borrow_mut()[offset..offset + bytes.len()].copy_from_slice(bytes);
        self.stored.set(true);
        true
    }
}

#[cold]
#[inline(never)]
pub(super) fn x87<const ROUTED: bool, const ORDER: u8>(
    cpu: &mut CpuState,
    mem: &impl LegacyMemory<ROUTED, ORDER>,
    kind: crate::x87::FpuKind,
    address: u64,
    sti: u8,
) -> Result<(), Exit> {
    let bytes = crate::x87::mem_operand_bytes_format(kind, sti) as usize;
    let writing = crate::x87::mem_write_bytes(kind).is_some();
    // Strong image restart is engine policy (design §3.4). SDM Vol 3A
    // §11.1.1 pp. 11-2–3 permits partial stores for some x87 instructions.
    let mut data = [0; FP_IMAGE_BYTES];
    for offset in (0..bytes).step_by(8) {
        let linear = u64::from((address as u32).wrapping_add(offset as u32));
        let size = (bytes - offset).min(8) as u8;
        if !writing {
            plan(
                cpu,
                mem,
                linear,
                size,
                AccessKind::Read,
                false,
                &mut Fragments::new(),
            )?;
        }
    }
    if !writing {
        for offset in (0..bytes).step_by(8) {
            let linear = u64::from((address as u32).wrapping_add(offset as u32));
            let size = (bytes - offset).min(8) as u8;
            let value = read(cpu, mem, linear, size, AccessKind::Read)?;
            data[offset..offset + usize::from(size)]
                .copy_from_slice(&value.to_le_bytes()[..usize::from(size)]);
        }
    }
    let fp = FpBuffer {
        base: address,
        bytes: std::cell::RefCell::new(data),
        stored: Cell::new(false),
    };
    // `exec_x87` writes the x87 state and no register outside the core.
    let before = Destinations::of(cpu, Groups::X87);
    #[cfg(debug_assertions)]
    let untouched = Untouched::of(cpu);
    let fault = crate::x87::exec_x87(cpu, &fp, kind, address, sti);
    #[cfg(debug_assertions)]
    untouched.check(cpu, Groups::X87);
    debug_assert!(fault.is_none());
    if fp.stored.get() {
        for offset in (0..bytes).step_by(8) {
            let linear = u64::from((address as u32).wrapping_add(offset as u32));
            if let Err(exit) = probe(cpu, mem, linear, (bytes - offset).min(8) as u8) {
                restore_destinations(cpu, &before);
                return Err(exit);
            }
        }
        let data = fp.bytes.borrow();
        for offset in (0..bytes).step_by(8) {
            let size = (bytes - offset).min(8);
            let mut value = [0; 8];
            value[..size].copy_from_slice(&data[offset..offset + size]);
            let linear = u64::from((address as u32).wrapping_add(offset as u32));
            if let Err(exit) = write(cpu, mem, linear, size as u8, u64::from_le_bytes(value)) {
                restore_destinations(cpu, &before);
                return Err(exit);
            }
        }
    }
    Ok(())
}

#[cold]
#[inline(never)]
pub(crate) fn deliver_interrupt<const ROUTED: bool, const ORDER: u8>(
    cpu: &mut CpuState,
    memory: &Memory,
    context: MachineContext,
    event: legacy::LegacyEvent,
    task_switch: &mut tasks::SwitchState,
    retry: &mut Option<Transaction>,
    tlb: &std::cell::RefCell<Tlb>,
) -> Result<(), Exit> {
    // A preflight fault belongs to this delivery, even after a previous task
    // completed. Match the unpaged delivery's per-attempt completion boundary.
    task_switch.committed = false;
    task_switch.completed = false;
    if retry.is_none() && task_switch.context().is_none() {
        if let Some(result) =
            deliver_fast::<ROUTED, ORDER>(cpu, memory, context, event, task_switch, tlb)
        {
            return result;
        }
    }
    loop {
        if retry.as_ref().is_some_and(|tx| !tx.matches_memory(memory)) {
            return Err(refusal(
                cpu,
                crate::UnsupportedSystemOperation::LegacyEntryFacility,
            ));
        }
        let retained = retry.take();
        let resuming = retained.is_some();
        let tx = Attempt::begin(retained, false);
        {
            let mut tx = tx.borrow_mut();
            // Task continuations resume their saved phase; ordinary instructions
            // replay from their checkpoint and consume their earlier visits.
            let task_resume = resuming && task_switch.context().is_some();
            let (read, write) = if task_resume {
                tx.task_phase
                    .map_or((tx.reads.len(), tx.writes.len()), |(_, read, write)| {
                        (read, write)
                    })
            } else {
                (0, 0)
            };
            tx.read_cursor = read;
            tx.write_cursor = write;
        }
        let mut mem = LegacyAccess::<ROUTED, ORDER, true>::new(memory, u32::MAX);
        mem.paging.transaction = Some(&tx);
        mem.paging.tlb = Some(tlb);
        if !resuming {
            // As `execute_with_retry`'s preview: in place, rolled back from
            // its images.
            let destinations = Destinations::of(cpu, Groups::ALL);
            let ledger = Ledger::of(cpu, Groups::ALL);
            #[cfg(debug_assertions)]
            let untouched = Untouched::of(cpu);
            let mut preview_tasks = task_switch.clone();
            let guard = PreviewGuard {
                cpu: &mut *cpu,
                destinations: &destinations,
                ledger: &ledger,
            };
            let preview = if preview_tasks.context().is_some() {
                tasks::resume(guard.cpu, &mem.address_keyed(), &mut preview_tasks)
            } else {
                deliver(guard.cpu, &mem, context, event, &mut preview_tasks)
            };
            std::mem::forget(guard);
            #[cfg(debug_assertions)]
            untouched.check(cpu, Groups::ALL);
            destinations.restore(cpu);
            ledger.restore(cpu);
            if let Err(exit) = preview {
                if !preview_tasks.committed {
                    publish_cr2(cpu, &exit);
                    tx.recycle();
                    return Err(exit);
                }
            }
            match finish_plan(cpu, &mem, &tx) {
                Ok(true) => {}
                Ok(false) => {
                    tx.recycle();
                    continue;
                }
                Err(exit) => {
                    tx.recycle();
                    return Err(exit);
                }
            }
            let mut tx = tx.borrow_mut();
            tx.preparing = false;
            tx.read_cursor = 0;
        }
        let before_commit = Destinations::of(cpu, Groups::ALL);
        let mut result = if task_switch.context().is_some() {
            tasks::resume(cpu, &mem.address_keyed(), task_switch)
        } else {
            deliver(cpu, &mem, context, event, task_switch)
        };
        if result.is_ok() {
            let next_ip = cpu.rip;
            if !task_switch.committed {
                cpu.rip = before_commit.rip();
            }
            if let Err(exit) = commit_ram(cpu, &mem) {
                if !task_switch.committed {
                    restore_destinations(cpu, &before_commit);
                }
                result = Err(exit);
            } else {
                cpu.rip = next_ip;
            }
        }
        if let Err(exit) = &result {
            publish_cr2(cpu, exit);
            if matches!(
                exit,
                Exit::MmioRead { .. } | Exit::MmioWrite { .. } | Exit::UnmappedMemory { .. }
            ) {
                tx.borrow_mut().inputs = Some(Box::new(cpu.clone()));
                *retry = Some(tx.retain(memory));
                return result;
            }
        }
        tx.recycle();
        return result;
    }
}

#[cold]
#[inline(never)]
pub(crate) fn finish_port_input<const ROUTED: bool, const ORDER: u8>(
    cpu: &mut CpuState,
    memory: &Memory,
    plan: &mut Option<PortPlan>,
) -> Result<(), Exit> {
    let p = cpu.port_string_in.expect("pending input iteration");
    let saved = plan
        .as_mut()
        .filter(|saved| saved.matches_owner(cpu, memory))
        .ok_or_else(|| refusal(cpu, crate::UnsupportedSystemOperation::LegacyEntryFacility))?;
    let Some(value) = p.value else {
        return Err(Exit::port_io(cpu.gpr[RDX] as u16, p.elem, PortDir::In, 0));
    };
    saved.inputs.port_string_in.as_mut().unwrap().value = Some(value);
    let mem = LegacyAccess::<ROUTED, ORDER, true>::new(memory, u32::MAX);
    // The port read is irreversible. Retain this iteration's translated spans
    // over the handoff, even if the embedder edits its PTEs before completion.
    while saved.completed < saved.spans.len() {
        let f = &saved.spans[saved.completed];
        let value = (value >> f.shift) & mask(f.bytes);
        if mem.raw().region_kind(f.bus, f.bytes) == Ok(crate::RegionKind::Trap) {
            if !cpu.pending_mmio_write {
                saved.pending_mmio_linear = Some(f.linear);
                return Err(transfer_failure(
                    cpu,
                    &mem,
                    MemTrap::Mmio,
                    f,
                    AccessKind::Write,
                    value,
                ));
            }
            cpu.pending_mmio_write = false;
            cpu.record_mmio_part(
                cpu.rip,
                f.bus | ((saved.completed as u64) << 32) | (1 << 63),
                value,
            );
            mem.raw().note_write(f.bus, usize::from(f.bytes));
        } else if let Err(trap) = mem.raw().write(f.bus, value, f.bytes) {
            return Err(transfer_failure(
                cpu,
                &mem,
                trap,
                f,
                AccessKind::Write,
                value,
            ));
        }
        mem.note_write(f.bus, f.bytes);
        saved.completed += 1;
        saved.pending_mmio_linear = None;
    }
    *plan = None;
    cpu.write_gpr(RDI, p.next_index, p.addr_bits / 8);
    if p.rep {
        cpu.write_gpr(RCX, p.next_count, p.addr_bits / 8);
    }
    cpu.rip = p.next_ip;
    cpu.port_string_in = None;
    cpu.clear_mmio_parts();
    Ok(())
}

// A task phase can contain several reads (the incoming image or a segment
// descriptor). Retry that phase's visits without replaying earlier phases.
#[cold]
#[inline(never)]
pub(super) fn task_phase<const ROUTED: bool, const ORDER: u8>(
    mem: &impl LegacyMemory<ROUTED, ORDER>,
    stage: tasks::Stage,
) {
    if preparing(mem) {
        return;
    }
    let mut tx = mem
        .transaction()
        .expect("paged task transaction")
        .borrow_mut();
    if tx.task_phase.is_none_or(|(old, _, _)| old != stage) {
        tx.task_phase = Some((stage, tx.read_cursor, tx.write_cursor));
    }
}

// SDM Vol 3A §10.3 steps 6, 10 pp. 10-10–11: outgoing saves precede
// clearing the outgoing busy bit, even when their physical storage overlaps.
#[cold]
#[inline(never)]
pub(super) fn task_saves_complete<const ROUTED: bool, const ORDER: u8>(
    cpu: &mut CpuState,
    mem: &impl LegacyMemory<ROUTED, ORDER>,
) -> Result<(), Exit> {
    if preparing(mem) {
        return Ok(());
    }
    commit_ram(cpu, mem)
}

// Task switches have an architectural commit seam; ordinary instruction
// preflight must stop there rather than roll an incoming-task fault back.
#[cold]
#[inline(never)]
pub(super) fn task_commit<const ROUTED: bool, const ORDER: u8>(
    cpu: &mut CpuState,
    mem: &impl LegacyMemory<ROUTED, ORDER>,
) -> Result<(), Exit> {
    if preparing(mem) {
        // Internal preflight stop, consumed only after SwitchState::committed.
        return Err(refusal(
            cpu,
            crate::UnsupportedSystemOperation::LegacyTaskPaging,
        ));
    }
    commit_ram(cpu, mem)?;
    // Keep the outgoing plans through the incoming image read. The saves may
    // alias its paging structures; that image was preflighted before commit.
    Ok(())
}

#[cold]
#[inline(never)]
pub(super) fn task_cr3_loaded<const ROUTED: bool, const ORDER: u8>(
    mem: &impl LegacyMemory<ROUTED, ORDER>,
) {
    if let Some(tlb) = mem.tlb() {
        tlb.borrow_mut().on(Event::Cr3Load);
    }
    // Even an equal CR3 load starts fresh translations. Outgoing TSS saves
    // can alias the page tables used by incoming descriptor loads (§3.7).
    mem.transaction()
        .expect("paged task transaction")
        .borrow_mut()
        .clear_plans();
}

#[cold]
#[inline(never)]
pub(super) fn task_resident<const ROUTED: bool, const ORDER: u8>(
    cpu: &mut CpuState,
    mem: &impl LegacyMemory<ROUTED, ORDER>,
    tss: legacy::SystemSegment,
) -> Result<(), Exit> {
    // SDM Vol 3A §10.3 step 5 p. 10-10: the entire incoming TSS image
    // must be resident before saves/TR. Cover static fields as well as the
    // register fields below; do not read unused fields from devices.
    let bytes = if tasks::wide(tss) { 0x68 } else { 0x2c };
    for offset in (0..bytes).step_by(8) {
        plan(
            cpu,
            &mem.system(),
            u64::from(tss.cache.base.wrapping_add(offset)),
            (bytes - offset).min(8) as u8,
            AccessKind::Read,
            false,
            &mut Fragments::new(),
        )?;
    }
    // Plans are keyed by exact span. Retain each image read's translation
    // across outgoing saves that can overwrite the incoming TSS's PTE.
    let mut field = |offset, size| {
        plan(
            cpu,
            &mem.system(),
            u64::from(tss.cache.base.wrapping_add(offset)),
            size,
            AccessKind::Read,
            false,
            &mut Fragments::new(),
        )
    };
    if tasks::wide(tss) {
        // 386 PRM §7.1 Fig. 7-1 pp. 7-2–3: CR3, EIP, EFLAGS,
        // eight GPRs, six selectors, LDTR, T and I/O-map base.
        for offset in (0x1c..0x48).step_by(4) {
            field(offset, 4)?;
        }
        for offset in (0x48..=0x60).step_by(4).chain([0x64, 0x66]) {
            field(offset, 2)?;
        }
    } else {
        // 286 PRM §8.2 Fig. 8-1 pp. 8-2–3: IP through LDTR.
        for offset in (0x0e..0x2c).step_by(2) {
            field(offset, 2)?;
        }
    }
    Ok(())
}

#[cold]
#[inline(never)]
pub(super) fn task_image<const ROUTED: bool, const ORDER: u8>(
    cpu: &mut CpuState,
    mem: &impl LegacyMemory<ROUTED, ORDER>,
    tss: legacy::SystemSegment,
) -> Result<(tasks::Image, Option<u32>), Exit> {
    task_resident(cpu, mem, tss)?;
    // 80386 PRM §7.1 Fig. 7-1 pp. 7-2–3; §7.5 p. 7-8:
    // CR3 is a static incoming field, read through the outgoing address space.
    let cr3 = if tasks::wide(tss) {
        Some(read(
            cpu,
            &mem.system(),
            u64::from(tss.cache.base.wrapping_add(0x1c)),
            4,
            AccessKind::Read,
        )? as u32)
    } else {
        None
    };
    Ok((tasks::load_image(cpu, mem, tss)?, cr3))
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn execute_retained<const ROUTED: bool, const ORDER: u8, const V86: bool>(
    ir: &IrBlock,
    insn: Insn,
    cpu: &mut CpuState,
    memory: &Memory,
    context: MachineContext,
    task_switch: &mut tasks::SwitchState,
    retry: &mut Option<Transaction>,
    tlb: &std::cell::RefCell<Tlb>,
) -> Result<(Outcome, Option<PortPlan>), Exit> {
    // Two shapes, told apart by one op each: a privilege check first
    // (`lift::legacy` inserts it after `InsnStart`), or an IRET last. A V86
    // IRET has both: refused below IOPL 3, otherwise an IRET.
    let iret = matches!(ir.ops.last(), Some(IrOp::Legacy(L::Iret { .. })));
    let lane = if matches!(ir.ops.get(1), Some(IrOp::Legacy(L::Privileged { .. }))) {
        execute_denied_fast::<ROUTED, ORDER, V86>(ir, cpu, memory, context, task_switch, retry, tlb)
    } else {
        None
    };
    let lane = match lane {
        None if iret => execute_iret_fast::<ROUTED, ORDER, V86>(
            ir,
            insn,
            cpu,
            memory,
            context,
            task_switch,
            retry,
            tlb,
        ),
        lane => lane,
    };
    if let Some(result) = lane {
        return result.map(|outcome| (outcome, None));
    }
    let view = InstructionView {
        guest_start: ir.guest_start,
        guest_len: ir.guest_len,
        ops: &ir.ops,
        proven: false,
    };
    with_zeroed_temps(ir.temp_count as usize, |scratch| {
        if !iret && insn.tlb {
            if let Some(result) = execute_tlb_fast::<ROUTED, ORDER, V86>(
                ir,
                &view,
                insn,
                cpu,
                memory,
                scratch,
                context,
                task_switch,
                retry,
                tlb,
            ) {
                return result.map(|outcome| (outcome, None));
            }
        }
        let mut mem = LegacyAccess::<ROUTED, ORDER, true>::new(memory, u32::MAX);
        mem.paging.tlb = Some(tlb);
        execute_with_retry::<ROUTED, ORDER, true, V86>(
            ir,
            &view,
            cpu,
            &mem,
            scratch,
            context,
            task_switch,
            Some(insn.writes),
            retry,
        )
    })
}

/// An instruction of the `tlb_shape` without the operand transaction, once,
/// when `tlb_lane` proves each access as it is made: the string elements,
/// port handoffs and software interrupts that run on their own, and in the
/// ordinary walk the segment-register loads from memory (POP Sreg, LDS,
/// LES) and the `Fast` instructions whose operand page the TLB did not hold
/// and that are `tlb_shape`s (one access, which the lane walks for). An
/// interrupt takes the lane only through an interrupt or trap gate that the
/// TLB already holds (`deliver_fast` names why a task gate does not): the
/// gate is peeked at without a walk, so a refusal changes nothing, and read
/// again inside the lane. A miss restores the inputs and returns None for
/// the transaction. An architectural fault is returned with its inputs
/// restored and CR2 published, as the transaction's preview would return it.
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn execute_tlb_fast<const ROUTED: bool, const ORDER: u8, const V86: bool>(
    block: &IrBlock,
    view: &InstructionView<'_>,
    insn: Insn,
    cpu: &mut CpuState,
    memory: &Memory,
    temps: &mut [u64],
    context: MachineContext,
    task_switch: &mut tasks::SwitchState,
    retry: &Option<Transaction>,

    tlb: &std::cell::RefCell<Tlb>,
) -> Option<Result<Outcome, Exit>> {
    debug_assert!(tlb_shape(view.ops));
    if !tlb_lane_admits(cpu, memory, task_switch, retry)
        || cpu.pending_port_in.is_some()
        || cpu.port_string_in.is_some()
    {
        return None;
    }
    let vector = insn.interrupt;
    if let Some(vector) = vector {
        // The gate type, bits 12:8 of its high doubleword (80386 PRM §9.5
        // Fig. 9-3 p. 9-7): 6/7 and 14/15 are interrupt and trap gates.
        let offset = u32::from(vector) * 8;
        if offset + 7 > u32::from(cpu.legacy.idtr.limit) {
            return None;
        }
        let high = cpu.legacy.idtr.base.wrapping_add(offset).wrapping_add(4);
        let window = fast_window(
            cpu,
            memory,
            &tlb.borrow(),
            u64::from(high),
            4,
            AccessKind::Read,
            Privilege::Supervisor,
        )?;
        let image = memory.read(window.bus, 4).ok()?;
        if !matches!((image >> 8) & 0x17, 6 | 7) {
            return None;
        }
    }
    let result = tlb_lane::<ROUTED, ORDER, Outcome>(
        cpu,
        memory,
        tlb,
        task_switch,
        optimization_enabled(SINGLE_PASS),
        if insn.far {
            Groups::SEGMENTS.with(Groups::LEDGER)
        } else {
            insn.writes
        },
        |cpu, mem, task_switch| {
            // The test again, inside the lane on its reconciled TLB, as
            // `deliver_fast` makes it: the gate's page is held, so the read
            // walks nothing, and a gate another processor has since made a
            // task gate is a miss.
            if let Some(vector) = vector {
                let high = cpu
                    .legacy
                    .idtr
                    .base
                    .wrapping_add(u32::from(vector) * 8)
                    .wrapping_add(4);
                let image = read(cpu, &mem.system(), u64::from(high), 4, AccessKind::Read)?;
                if !matches!((image >> 8) & 0x17, 6 | 7) {
                    return Err(fast_miss_exit(cpu));
                }
            }
            execute_instruction::<ROUTED, ORDER, true, V86>(
                block,
                view,
                cpu,
                mem,
                temps,
                context,
                task_switch,
            )
        },
    )?;
    count_fast_lane();
    Some(result)
}

/// Effect proof for the RAM-free lane (decision-27 interpreter checkpoint).
/// Every accepted operation is register/flags computation or near control flow:
/// no operand memory or handoff. Segmented near targets may raise a segment fault;
/// the instruction walk retains their checks and rollback before retirement.
/// The caller excludes the 486 alignment-refusal regime before this lane.
/// New IR operations default to the existing transaction path.
fn register_effects(ops: &[IrOp]) -> bool {
    ops.iter().all(register_effect)
}

#[inline(always)]
fn register_effect(op: &IrOp) -> bool {
    matches!(
        op,
        IrOp::InsnStart { .. }
            | IrOp::ReadReg { .. }
            | IrOp::WriteReg { .. }
            | IrOp::ReadSelector { .. }
            | IrOp::Add { .. }
            | IrOp::Adc { .. }
            | IrOp::Sub { .. }
            | IrOp::Sbb { .. }
            | IrOp::And { .. }
            | IrOp::Or { .. }
            | IrOp::Xor { .. }
            | IrOp::Shl { .. }
            | IrOp::Shr { .. }
            | IrOp::Sar { .. }
            | IrOp::Rol { .. }
            | IrOp::Ror { .. }
            | IrOp::Rcl { .. }
            | IrOp::Rcr { .. }
            | IrOp::DoubleShift { .. }
            | IrOp::Sext { .. }
            | IrOp::Mul { .. }
            | IrOp::GetCond { .. }
            | IrOp::Jump { .. }
            | IrOp::Branch { .. }
            | IrOp::BitScan { .. }
            | IrOp::Bt { .. }
            | IrOp::Bswap { .. }
            | IrOp::SetCf { .. }
            | IrOp::SetDf { .. }
            | IrOp::Lahf
            | IrOp::Sahf
            | IrOp::Legacy(
                L::Checkpoint
                    | L::ReadSelector { .. }
                    | L::I486Gate
                    | L::LiveField { .. }
                    // A stack header stands for the ops after it, which
                    // the lane tests decide on (xj-to9.96).
                    | L::FusedPush32 { .. }
                    | L::FusedPop32 { .. }
            )
    )
}

/// The register lane: `register_effects` plus the CS check of a near JMP
/// target (`check_target`). That check reads only the retained CS cache and
/// a temporary, and raises #GP(0) for a target beyond the CS limit before
/// the `Jump` changes EIP (SDM Vol 2A JMP, Operation p. 3-507 and Protected
/// Mode Exceptions p. 3-510; 80386 PRM §17 JMP pp. 17-83, 17-87). No
/// instruction of this lane accesses memory, so a fault leaves RAM as it was;
/// a register write before a faulting op carries the lift's checkpoint, which
/// `execute_instruction` restores, as for the Jcc and JMP target checks of
/// `Branch` and `Jump`. The check stays out of `register_effects`, whose
/// other caller, `classify`, admits a CS check only after a load and
/// never after a store.
fn register_lane(ops: &[IrOp]) -> bool {
    ops.iter().all(|op| {
        register_effect(op)
            || matches!(
                op,
                IrOp::Legacy(
                    L::Flat32Address {
                        segment: SegmentId::Cs,
                        bytes: 1,
                        access: AccessKind::Execute,
                        ..
                    } | L::SegmentedAddress {
                        segment: SegmentId::Cs,
                        bytes: 1,
                        access: AccessKind::Execute,
                        ..
                    } | L::Address {
                        segment: SegmentId::Cs,
                        bytes: 1,
                        access: AccessKind::Execute,
                        ..
                    }
                )
            )
    })
}

// Paging design §§3.2–3.6: use only an existing translation; a miss must not
// walk, update A/D, consume a device answer or change fault precedence.
fn fast_operand(
    cpu: &CpuState,
    memory: &Memory,
    tlb: &Tlb,
    linear: u64,
    size: u8,
    access: AccessKind,
) -> Option<FastOperand> {
    let privilege = if cpu.legacy.cpl == 3 {
        Privilege::User
    } else {
        Privilege::Supervisor
    };
    let window = fast_window(cpu, memory, tlb, linear, size, access, privilege)?;
    Some(FastOperand::single(linear, window.bus, size, access, cpu))
}

fn fast_window(
    cpu: &CpuState,
    memory: &Memory,
    tlb: &Tlb,
    linear: u64,
    size: u8,
    access: AccessKind,
    privilege: Privilege,
) -> Option<Window> {
    if size == 0
        || size > 8
        || linear > u64::from(u32::MAX)
        || u64::from(size) > 0x1000 - (linear & 0xfff)
    {
        return None;
    }
    let entry = tlb.entries[Tlb::index(linear as u32)]
        .filter(|entry| u64::from(entry.page) == linear >> 12)?;
    // 80386 PRM §5.2.4.3; SDM Vol 3A §5.8: a cached translation needs
    // no A update, but the first write to a clean fill must set D slowly.
    if !permitted(cpu, access, privilege, entry.rights)
        || (access == AccessKind::Write && entry.translation.pte & DIRTY == 0)
    {
        return None;
    }
    let physical = (entry.translation.physical & FRAME) | (linear as u32 & 0xfff);
    let (bus, part) = legacy::physical_span(cpu, u32::MAX, u64::from(physical), size);
    // A store into a code page takes this window too (xj-to9.48): it is
    // performed and noted through `Memory::write`, as the transaction's
    // commit performs it (`commit_ram`), and its notice ends the block at the
    // instruction's boundary (`BlockPass::commit`).
    if part != size || memory.region_kind(bus, size) != Ok(crate::RegionKind::Ram) {
        return None;
    }
    Some(Window {
        linear,
        bus,
        size,
        write: access == AccessKind::Write,
        supervisor: privilege == Privilege::Supervisor,
    })
}

/// The descriptor window of a protected segment or CS load: the eight bytes
/// `descriptor_address` names, read with supervisor privilege (80386 PRM
/// §6.5 p. 6-22; SDM Vol 3A §5.6.1). None if no descriptor is read (a null
/// selector, a V86 paragraph, or a selector beyond its table: #GP first).
fn descriptor_window(
    cpu: &CpuState,
    memory: &Memory,
    tlb: &Tlb,
    selector: u16,
    context: MachineContext,
) -> Result<Option<Window>, ()> {
    if context.regime == legacy::MachineRegime::Virtual8086 || selector & !3 == 0 {
        return Ok(None);
    }
    let Some(address) = super::descriptor_address(cpu, selector, context.generation) else {
        return Ok(None);
    };
    fast_window(
        cpu,
        memory,
        tlb,
        u64::from(address),
        8,
        AccessKind::Read,
        Privilege::Supervisor,
    )
    .map(Some)
    .ok_or(())
}

/// A far CALL or JMP with an immediate pointer, or a far RET, that stays at
/// the current privilege level: prove its descriptor and its stack frame as
/// RAM windows from existing TLB entries. A gate, TSS or outward return, an
/// unproved access or a wrapping frame keeps the transaction path.
fn fast_far(
    ops: &[IrOp],
    cpu: &CpuState,
    memory: &Memory,
    tlb: &Tlb,
    context: MachineContext,
) -> Option<FastOperand> {
    let mut far = None;
    for op in ops {
        match op {
            IrOp::InsnStart { .. } | IrOp::Legacy(L::Checkpoint | L::I486Gate) => {}
            IrOp::Legacy(
                op @ (L::Transfer {
                    cs: Some(Val::Imm(_)),
                    ip: Val::Imm(_),
                    ..
                }
                | L::Return { far: true, .. }),
            ) if far.is_none() => far = Some(op),
            _ => return None,
        }
    }
    let v86 = context.regime == legacy::MachineRegime::Virtual8086;
    let user = if cpu.legacy.cpl == 3 {
        Privilege::User
    } else {
        Privilege::Supervisor
    };
    let sp = cpu.gpr[RSP] & mask(context.stack_address_bits / 8);
    let stack = |offset: u64, bytes: u8, access: AccessKind| {
        let linear = if v86 {
            legacy::virtual8086_access(cpu, SegmentId::Ss, offset, bytes, access)
        } else {
            legacy::access(
                cpu,
                context.generation,
                SegmentId::Ss,
                offset,
                bytes,
                access,
            )
        }
        .ok()?;
        fast_window(cpu, memory, tlb, linear, bytes, access, user)
    };
    // A code-segment descriptor: no call gate, TSS or task gate (SDM Vol 3A
    // §6.8 p. 6-10 lists the four targets of a far CALL or JMP).
    let code = |window: Option<Window>| {
        window.is_none_or(|w| {
            memory
                .read(w.bus + 5, 1)
                .is_ok_and(|attributes| attributes & 0x18 == 0x18)
        })
    };
    let (stack, descriptor) = match far? {
        L::Transfer {
            cs: Some(Val::Imm(cs)),
            size,
            return_ip,
            ..
        } => {
            let frame = 2 * *size;
            let stack = if return_ip.is_some() {
                // The pushed CS and IP slots do not wrap the stack pointer.
                Some(stack(
                    sp.checked_sub(u64::from(frame))?,
                    frame,
                    AccessKind::Write,
                )?)
            } else {
                None
            };
            (
                stack,
                descriptor_window(cpu, memory, tlb, *cs as u16, context).ok()?,
            )
        }
        L::Return { size, .. } => {
            let frame = 2 * *size;
            let stack = stack(sp, frame, AccessKind::Read)?;
            let cs = memory.read(stack.bus + u64::from(*size), 2).ok()? as u16;
            // An outward return loads SS:SP too (`privilege::outward`).
            if !v86 && (cs & 3) as u8 != cpu.legacy.cpl {
                return None;
            }
            (
                Some(stack),
                descriptor_window(cpu, memory, tlb, cs, context).ok()?,
            )
        }
        _ => unreachable!(),
    };
    if !code(descriptor) {
        return None;
    }
    Some(FastOperand {
        windows: [stack, descriptor],
        strict: true,
        tlb: false,
        view: false,
    })
}

/// Paged far transfers at the current privilege level, without the operand
/// transaction when `fast_far` proves every access (spec.md §17.10). Faults
/// are those of the same helper and order; an access outside the windows
/// restores the instruction's inputs and returns None for the transaction.
#[allow(clippy::too_many_arguments)]
pub(crate) fn execute_far_fast<const ROUTED: bool, const ORDER: u8, const V86: bool>(
    ir: &IrBlock,
    insn: Insn,
    cpu: &mut CpuState,
    memory: &Memory,
    context: MachineContext,
    task_switch: &mut tasks::SwitchState,
    retry: &Option<Transaction>,
    tlb: &std::cell::RefCell<Tlb>,
) -> Option<Result<Outcome, Exit>> {
    if !insn.far
        || retry.is_some()
        || task_switch.context().is_some()
        || memory.host_fault_recovery()
        || cpu.mmio_retry_active
        || (cpu.legacy.cpl == 3
            && cpu.legacy.cr0 & (1 << 18) != 0
            && cpu.rflags_system & (1 << 18) != 0)
    {
        return None;
    }
    let view = InstructionView {
        guest_start: ir.guest_start,
        guest_len: ir.guest_len,
        ops: &ir.ops,
        proven: false,
    };
    let windows = fast_far(&ir.ops, cpu, memory, &tlb.borrow(), context);
    if let Some(windows) = windows {
        let mut temps = [0u64; 16];
        let temps = temps.get_mut(..ir.temp_count as usize)?;
        let mut mem = LegacyAccess::<ROUTED, ORDER, true>::new(memory, u32::MAX);
        mem.paging.tlb = Some(tlb);
        mem.paging.fast_operand = Some(windows);
        let view = InstructionView {
            guest_start: ir.guest_start,
            guest_len: ir.guest_len,
            ops: &ir.ops,
            proven: false,
        };
        let result = strict_lane(
            cpu,
            &mem,
            task_switch,
            Groups::SEGMENTS.with(Groups::LEDGER),
            |cpu, task_switch| {
                execute_instruction::<ROUTED, ORDER, true, V86>(
                    ir,
                    &view,
                    cpu,
                    &mem,
                    temps,
                    context,
                    task_switch,
                )
            },
        );
        if result.is_some() {
            tlb.borrow_mut().segments.refresh_code(cpu);
            return result;
        }
    }
    if insn.tlb && optimization_enabled(FAR_TRANSFER) {
        let result = with_zeroed_temps(ir.temp_count as usize, |temps| {
            execute_tlb_fast::<ROUTED, ORDER, V86>(
                ir,
                &view,
                insn,
                cpu,
                memory,
                temps,
                context,
                task_switch,
                retry,
                tlb,
            )
        });
        if result.is_some() {
            tlb.borrow_mut().segments.refresh(cpu);
            return result;
        }
    }
    None
}

/// Whether a lane may skip the two-phase transaction at all: no retained
/// bus handoff or task continuation, no host fault recovery, and not the
/// 486 alignment-check regime the ordinary lanes also exclude.
fn tlb_lane_admits(
    cpu: &CpuState,
    memory: &Memory,
    task_switch: &tasks::SwitchState,
    retry: &Option<Transaction>,
) -> bool {
    !fast_lanes_off()
        && retry.is_none()
        && task_switch.context().is_none()
        && !memory.host_fault_recovery()
        && !cpu.mmio_retry_active
        && !(cpu.legacy.cpl == 3
            && cpu.legacy.cr0 & (1 << 18) != 0
            && cpu.rflags_system & (1 << 18) != 0)
}

/// Run `run` once, without the two-phase transaction, with every access
/// proved when it is made (`FastOperand::each_access`, `lane_window`). Its
/// callers run only helpers whose reads and probes all precede their first
/// memory write, and whose only other write, a descriptor's accessed bit,
/// misses before it is made (`probe_descriptor_cas`); so a miss leaves
/// memory as it was, but for the walks' A bits, which the transaction
/// path's preview sets in the same order. After a miss, and after an exit
/// unless `keep_exits`, the lane restores what the helpers change
/// (`strict_lane`) and returns None: the transaction path then produces the
/// exact result, faults, CR2 and replay state included. A lane that succeeds
/// made the transfers of that path's committing phase, which needs no
/// further walk, D update or device answer when every access hits RAM with
/// D already set (paging design §§3.2–3.4).
fn tlb_lane<const ROUTED: bool, const ORDER: u8, T>(
    cpu: &mut CpuState,
    memory: &Memory,
    tlb: &std::cell::RefCell<Tlb>,

    task_switch: &mut tasks::SwitchState,
    keep_exits: bool,
    writes: Groups,
    run: impl FnOnce(
        &mut CpuState,
        &LegacyAccess<'_, ROUTED, ORDER, true>,
        &mut tasks::SwitchState,
    ) -> Result<T, Exit>,
) -> Option<Result<T, Exit>> {
    tlb.borrow_mut().begin_lane(cpu);
    let mut mem = LegacyAccess::<ROUTED, ORDER, true>::new(memory, u32::MAX).prepared();
    mem.paging.tlb = Some(tlb);
    mem.paging.fast_operand = Some(FastOperand::each_access());
    let groups = Groups::written(
        if optimization_enabled(ROLLBACK_GROUPS) {
            writes
        } else {
            Groups::ALL
        },
        cpu,
        task_switch,
    );
    let saved = Destinations::of(cpu, groups);
    let saved_tasks = groups.has(Groups::TABLES).then(|| task_switch.clone());
    let marks = (task_switch.committed, task_switch.completed);
    #[cfg(debug_assertions)]
    let untouched = Untouched::of(cpu);
    let result = run(cpu, &mem, task_switch);
    #[cfg(debug_assertions)]
    untouched.check(cpu, groups);
    let missed = mem.paging.fast_missed.get();
    if !missed && result.is_ok() {
        return Some(result);
    }
    // The lane restores registers, not RAM: nothing it runs may fail
    // after its first store.
    debug_assert!(!tlb.borrow().lane.stored, "a TLB lane failed after a store");
    saved.restore(cpu);
    if let Some(saved_tasks) = saved_tasks {
        *task_switch = saved_tasks;
    } else {
        (task_switch.committed, task_switch.completed) = marks;
    }
    cpu.clear_mmio_parts();
    if missed || !keep_exits || !matches!(result, Err(Exit::Exception { .. })) {
        tlb.borrow_mut().undo_lane();
        return None;
    }
    // The transaction path's preview fails on a copy and leaves the inputs
    // as they were, CR2 apart, and its walks' TLB fills (`execute_with_retry`).
    let exit = result.err()?;
    publish_cr2(cpu, &exit);
    Some(Err(exit))
}

/// A paged delivery through an interrupt or trap gate, once and without the
/// transaction, when `tlb_lane` proves every access: the gate, descriptors
/// and TSS stack fields it reads and the frame it pushes, V86 exits to ring
/// 0 included (`privilege::virtual8086_inward`). Every delivery helper reads
/// and probes its whole frame before the commit point. A task gate (type 5)
/// writes the outgoing TSS before it reads the incoming one, so it keeps the
/// transaction path (80386 PRM §9.6.1 Fig. 9-4 p. 9-9, §7.5 pp. 7-8–9).
fn deliver_fast<const ROUTED: bool, const ORDER: u8>(
    cpu: &mut CpuState,
    memory: &Memory,
    context: MachineContext,
    event: legacy::LegacyEvent,
    task_switch: &mut tasks::SwitchState,
    tlb: &std::cell::RefCell<Tlb>,
) -> Option<Result<(), Exit>> {
    if !tlb_lane_admits(cpu, memory, task_switch, &None)
        || context.regime == legacy::MachineRegime::Real
    {
        return None;
    }
    let offset = u32::from(event.vector) * 8;
    if offset + 7 > u32::from(cpu.legacy.idtr.limit) {
        return None;
    }
    let high = cpu.legacy.idtr.base.wrapping_add(offset).wrapping_add(4);
    let result = tlb_lane::<ROUTED, ORDER, ()>(
        cpu,
        memory,
        tlb,
        task_switch,
        false,
        Groups::SEGMENTS.with(Groups::LEDGER),
        |cpu, mem, task_switch| {
            // The gate type, bits 12:8 of its high doubleword (80386 PRM
            // §9.5 Fig. 9-3 p. 9-7): 6/7 and 14/15 are interrupt and trap
            // gates. The gate's page is the one `deliver` reads it from.
            let image = read(cpu, &mem.system(), u64::from(high), 4, AccessKind::Read)?;
            if !matches!((image >> 8) & 0x17, 6 | 7) {
                return Err(fast_miss_exit(cpu));
            }
            deliver(cpu, mem, context, event, task_switch)
        },
    )?;
    count_fast_lane();
    Some(result)
}

/// IRET without a task return, once and without the transaction, when
/// `tlb_lane` proves its frame and descriptor reads. Every IRET path short
/// of a task return reads and writes no memory but descriptor accessed bits:
/// the same-level, outward and V86 returns and the IRETD that enters V86
/// (SDM Vol 2A §3.3 IRET pp. 3-491–497; 386 PRM §17 IRET pp. 17-74–78).
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn execute_iret_fast<const ROUTED: bool, const ORDER: u8, const V86: bool>(
    ir: &IrBlock,
    insn: Insn,
    cpu: &mut CpuState,
    memory: &Memory,
    context: MachineContext,
    task_switch: &mut tasks::SwitchState,
    retry: &Option<Transaction>,
    tlb: &std::cell::RefCell<Tlb>,
) -> Option<Result<Outcome, Exit>> {
    // NT selects the task return in protected mode (`L::CheckTaskReturn`;
    // 386 PRM §17 IRET p. 17-74); V86 IRET ignores NT.
    if !tlb_lane_admits(cpu, memory, task_switch, retry)
        || (!V86 && cpu.rflags_system & 0x4000 != 0)
        || !insn.iret
    {
        return None;
    }
    let mut temps = [0u64; 16];
    let temps = temps.get_mut(..ir.temp_count as usize)?;
    let view = InstructionView {
        guest_start: ir.guest_start,
        guest_len: ir.guest_len,
        ops: &ir.ops,
        proven: false,
    };
    let result = tlb_lane::<ROUTED, ORDER, Outcome>(
        cpu,
        memory,
        tlb,
        task_switch,
        false,
        insn.writes,
        |cpu, mem, task_switch| {
            execute_instruction::<ROUTED, ORDER, true, V86>(
                ir,
                &view,
                cpu,
                mem,
                temps,
                context,
                task_switch,
            )
        },
    )?;
    count_fast_lane();
    Some(result)
}

/// An instruction whose privilege check (`L::Privileged`, its first effect)
/// refuses it: CPL-0 and IOPL-sensitive instructions, and IN, OUT, INS and
/// OUTS that the I/O permission bitmap denies, V86 included. Each is #GP(0)
/// before any operand or port access (spec.md §17.10; SDM Vol 3B §23.2.8.1
/// p. 23-11; 386 PRM §8.3 pp. 8-4–5). The check reads at most the TSS's I/O
/// map base and two bitmap bytes, proved by `tlb_lane`; when it refuses, the
/// check's fault is returned with the inputs restored, as the transaction
/// path's preview returns it. A permitted
/// instruction keeps that path, which owns its port handoff.
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn execute_denied_fast<const ROUTED: bool, const ORDER: u8, const V86: bool>(
    ir: &IrBlock,
    cpu: &mut CpuState,
    memory: &Memory,
    context: MachineContext,
    task_switch: &mut tasks::SwitchState,
    retry: &Option<Transaction>,
    tlb: &std::cell::RefCell<Tlb>,
) -> Option<Result<Outcome, Exit>> {
    let Some(IrOp::Legacy(L::Privileged { kind })) = ir.ops.get(1) else {
        return None;
    };
    if !tlb_lane_admits(cpu, memory, task_switch, retry)
        || cpu.pending_port_in.is_some()
        || cpu.port_string_in.is_some()
    {
        return None;
    }
    #[cfg(any(test, feature = "test-hooks"))]
    if !optimization_enabled(SINGLE_PASS) {
        let refused = tlb_lane::<ROUTED, ORDER, bool>(
            cpu,
            memory,
            tlb,
            task_switch,
            false,
            Groups::CORE,
            |cpu, mem, _| match privilege::check::<ROUTED, ORDER, V86>(
                cpu,
                mem,
                context.generation,
                *kind,
            ) {
                Ok(()) => Ok(false),
                Err(Exit::Exception { vector: 13, .. }) => Ok(true),
                Err(exit) => Err(exit),
            },
        )?
        .ok()?;
        if !refused {
            return None;
        }
        let view = InstructionView {
            guest_start: ir.guest_start,
            guest_len: ir.guest_len,
            ops: &ir.ops,
            proven: false,
        };
        return with_zeroed_temps(ir.temp_count as usize, |temps| {
            let result = tlb_lane::<ROUTED, ORDER, Outcome>(
                cpu,
                memory,
                tlb,
                task_switch,
                true,
                Groups::of_ops(&ir.ops),
                |cpu, mem, tasks| {
                    execute_instruction::<ROUTED, ORDER, true, V86>(
                        ir, &view, cpu, mem, temps, context, tasks,
                    )
                },
            )?;
            count_fast_lane();
            Some(result)
        });
    }
    let result = tlb_lane::<ROUTED, ORDER, ()>(
        cpu,
        memory,
        tlb,
        task_switch,
        true,
        Groups::CORE,
        |cpu, mem, _| privilege::check::<ROUTED, ORDER, V86>(cpu, mem, context.generation, *kind),
    )?;
    match result {
        Ok(()) => None,
        Err(exit) => {
            count_fast_lane();
            Some(Err(exit))
        }
    }
}

/// A strict (system) lane inside an ordinary walk, or its transaction replay.
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn strict_instruction<const ROUTED: bool, const ORDER: u8, const V86: bool>(
    ir: &IrBlock,
    view: &InstructionView<'_>,
    insn: Insn,
    cpu: &mut CpuState,
    mem: &mut LegacyAccess<'_, ROUTED, ORDER, true>,
    temps: &mut [u64],
    context: MachineContext,
    task_switch: &mut tasks::SwitchState,
    retry: &mut Option<Transaction>,
) -> Result<Outcome, Exit> {
    let lane = strict_lane(cpu, mem, task_switch, insn.writes, |cpu, task_switch| {
        execute_instruction::<ROUTED, ORDER, true, V86>(
            ir,
            view,
            cpu,
            mem,
            temps,
            context,
            task_switch,
        )
    });
    if let Some(result) = lane {
        return result;
    }
    mem.paging.fast_operand = None;
    execute_with_retry::<ROUTED, ORDER, true, V86>(
        ir,
        view,
        cpu,
        mem,
        temps,
        context,
        task_switch,
        Some(insn.writes),
        retry,
    )
    .map(|(outcome, _)| outcome)
}

/// Run a strict lane; after an access outside its windows restore the inputs
/// it may have changed and return None. Every read and probe precedes the
/// frame stores, so no lane writes a window before its last possible miss.
/// One write does precede them: `accessed` commits the descriptor's A bit
/// (and the descriptor page's A/D) through `descriptor_cas`, which is not
/// undone. That is safe only because every access after `accessed` is inside
/// a proved window and cannot miss; a debug build asserts it.
fn strict_lane<const ROUTED: bool, const ORDER: u8>(
    cpu: &mut CpuState,
    mem: &LegacyAccess<'_, ROUTED, ORDER, true>,
    task_switch: &mut tasks::SwitchState,
    writes: Groups,
    run: impl FnOnce(&mut CpuState, &mut tasks::SwitchState) -> Result<Outcome, Exit>,
) -> Option<Result<Outcome, Exit>> {
    let groups = Groups::written(
        if optimization_enabled(ROLLBACK_GROUPS) {
            writes
        } else {
            Groups::ALL
        },
        cpu,
        task_switch,
    );
    let saved = Destinations::of(cpu, groups);
    let saved_tasks = groups.has(Groups::TABLES).then(|| task_switch.clone());
    let marks = (task_switch.committed, task_switch.completed);
    #[cfg(debug_assertions)]
    let untouched = Untouched::of(cpu);
    mem.paging.fast_missed.set(false);
    #[cfg(debug_assertions)]
    LANE_COMMITTED.with(|committed| committed.set(false));
    let result = run(cpu, task_switch);
    #[cfg(debug_assertions)]
    untouched.check(cpu, groups);
    if !mem.paging.fast_missed.get() {
        return Some(result);
    }
    #[cfg(debug_assertions)]
    debug_assert!(
        !LANE_COMMITTED.with(Cell::get),
        "a strict lane missed after its descriptor CAS committed"
    );
    saved.restore(cpu);
    if let Some(saved_tasks) = saved_tasks {
        *task_switch = saved_tasks;
    } else {
        (task_switch.committed, task_switch.completed) = marks;
    }
    cpu.clear_mmio_parts();
    None
}

/// How an instruction of a paged ordinary block takes its lane: the part of
/// `ordinary_lane` that depends only on its ops, decided once per block when
/// its proof is made (`lanes`). A class is a promise about the ops alone; the
/// run-time proof (`ordinary_lane`, and a `Fast` instruction's first access)
/// can still send the instruction to the operand transaction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Class {
    /// `register_lane`: register effects and a near JMP's CS target check.
    Registers,
    /// No proved lane admits these ops: the operand transaction.
    Transaction,
    /// MOV Sreg from a register (`data_segment_load`) after ops that write
    /// only temporaries, then register effects only: the descriptor window
    /// is proved before the instruction runs (`segment_operand`) and the
    /// strict lane runs it.
    Segment,
    /// One RAM operand after ops that write only temporaries, then register
    /// effects only: the walk runs the instruction and proves the operand's
    /// window from the TLB at its first access (`access_operand`). The
    /// operand is a Store's, a Load's, or a read-modify-write's (ADD, INC,
    /// shifts and the like to memory): a Load and one Store to the same
    /// address temporary and width. `write` is the access the window is
    /// proved for, a Store's for a read-modify-write, whose write window also
    /// admits the load before it; both transfers then hit RAM through one
    /// translation, as the transaction's would (SDM Vol 3A §5.6.1; 80386 PRM
    /// §6.4.1 p. 6-20).
    Fast { write: bool, rmw: bool },
    /// No operand window is known before the instruction runs, but its
    /// accesses suit `tlb_lane` (`tlb_shape`): the lane proves each one as
    /// it is made; a miss sends it to the transaction lane.
    Tlb,
}

/// One instruction of a paged ordinary block, at its `InsnStart` index in the
/// block's table (`lanes`): the op index where it ends (the next marker, or
/// the block's end), its guest length and its lane class.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Insn {
    pub(super) end: u32,
    pub(super) len: u32,
    pub(super) class: Class,
    /// The rollback groups its ops write (`Groups::of_ops`).
    pub(super) writes: Groups,
    pub(super) tlb: bool,
    pub(super) interrupt: Option<u8>,
    pub(super) far: bool,
    pub(super) iret: bool,
}

/// The instruction table of a paged ordinary block: one entry per op,
/// meaningful at each `InsnStart` (`Insn`). Built once per proof
/// (`vm::legacy::paging`) and for a block that runs without one.
pub(crate) fn lanes_into(ir: &IrBlock, insns: &mut Vec<Insn>) {
    let ops = &ir.ops;
    insns.clear();
    insns.resize(
        ops.len(),
        Insn {
            end: 0,
            len: 0,
            class: Class::Transaction,
            writes: Groups::ALL,
            tlb: false,
            interrupt: None,
            far: false,
            iret: false,
        },
    );
    let mut at = 0;
    while at < ops.len() {
        let IrOp::InsnStart { guest_addr } = ops[at] else {
            unreachable!("instruction marker")
        };
        let end = ops[at + 1..]
            .iter()
            .position(|op| matches!(op, IrOp::InsnStart { .. }))
            .map_or(ops.len(), |offset| at + 1 + offset);
        let next = match ops.get(end) {
            Some(IrOp::InsnStart { guest_addr }) => *guest_addr,
            _ => ir.guest_start + u64::from(ir.guest_len),
        };
        insns[at] = Insn {
            end: end as u32,
            len: (next - guest_addr) as u32,
            class: classify(&ops[at..end]),
            writes: Groups::of_ops(&ops[at..end]),
            iret: ops[at..end].iter().all(|op| {
                matches!(
                    op,
                    IrOp::InsnStart { .. }
                        | IrOp::Fence { .. }
                        | IrOp::Legacy(
                            L::Checkpoint
                                | L::I486Gate
                                | L::Privileged { .. }
                                | L::CheckTaskReturn
                                | L::Iret { .. }
                        )
                )
            }),
            tlb: tlb_shape(&ops[at..end]),
            far: ops[at..end].iter().any(|op| {
                matches!(
                    op,
                    IrOp::Legacy(L::Transfer { cs: Some(_), .. } | L::Return { far: true, .. })
                )
            }),
            interrupt: ops[at..end].iter().find_map(|op| match op {
                IrOp::Legacy(L::Interrupt { vector, .. }) => Some(*vector),
                _ => None,
            }),
        };
        at = end;
    }
}

/// [`lanes_into`] for a proof to keep.
pub(crate) fn lanes(ir: &IrBlock) -> std::sync::Arc<[Insn]> {
    let mut insns = Vec::new();
    lanes_into(ir, &mut insns);
    insns.into()
}

/// The lane class of one instruction's ops (`Class`).
pub(super) fn classify(ops: &[IrOp]) -> Class {
    match classify_operand(ops) {
        Class::Transaction if tlb_shape(ops) => Class::Tlb,
        class => class,
    }
}

/// Whether `tlb_lane` may run an instruction of `ops` in place of the operand
/// transaction: every access that can miss precedes its first write. Loads,
/// segment loads (descriptor reads; an accessed bit still to set misses,
/// `probe_descriptor_cas`), privilege checks (the TSS I/O map), port
/// handoffs and the reads of MOVS, LODS, CMPS and SCAS come first; then at
/// most one write, a Store, one MOVS or STOS element, or an interrupt
/// delivery through a gate (whose helper reads and probes its whole frame
/// before its first store, `deliver_fast`), and after it only ops that
/// cannot exit (`exitless`). The lane cannot undo RAM: a miss or an exit
/// after a write cannot happen, so its replay on the transaction path finds
/// memory as that path would.
pub(super) fn tlb_shape(ops: &[IrOp]) -> bool {
    let mut written = false;
    for op in ops {
        if written {
            if !exitless(op) {
                return false;
            }
            continue;
        }
        let (access, writes) = match op {
            // Registers, flags and temporaries only; a divide error or a
            // target check is an exit, which the lane does not keep.
            IrOp::InsnStart { .. }
            | IrOp::Fence { .. }
            | IrOp::Div { .. }
            | IrOp::LoopCx { .. }
            | IrOp::SetIf { .. }
            | IrOp::Bcd { .. }
            | IrOp::Hlt
            | IrOp::Legacy(L::Loop { .. } | L::AdjustStack { .. }) => (false, false),
            op if prepares(op) || register_effect(op) => (false, false),
            // POPF, POPA and LEAVE read their stack slots before they write
            // registers or flags (`execute_op`).
            IrOp::Load { .. }
            | IrOp::Legacy(
                L::LoadSegment { .. }
                | L::Privileged { .. }
                | L::Pop { .. }
                | L::Leave { .. }
                | L::Flags { pop: true, .. }
                | L::All { pop: true, .. }
                | L::String {
                    kind: StrOp::Lods | StrOp::Cmps | StrOp::Scas,
                    ..
                },
            ) => (true, false),
            // A push probes every slot of its frame before its first store
            // (`push_slots`), PUSHA's eight included.
            IrOp::Store { .. }
            | IrOp::PortIo { .. }
            | IrOp::Legacy(
                L::String {
                    kind: StrOp::Movs | StrOp::Stos,
                    ..
                }
                | L::Push { .. }
                | L::Flags { pop: false, .. }
                | L::All { pop: false, .. }
                | L::Interrupt { .. },
            ) => (true, true),
            IrOp::Legacy(L::Return { far: true, .. }) if optimization_enabled(FAR_TRANSFER) => {
                (true, false)
            }
            IrOp::Legacy(L::Transfer { cs: Some(_), .. }) if optimization_enabled(FAR_TRANSFER) => {
                (true, true)
            }
            _ => return false,
        };
        debug_assert!(!written || !access);
        written |= writes;
    }
    true
}

/// An op that writes registers, flags or temporaries only and cannot exit:
/// no address check, target check, divide, live field or model gate.
fn exitless(op: &IrOp) -> bool {
    matches!(
        op,
        IrOp::InsnStart { .. }
            | IrOp::Fence { .. }
            | IrOp::ReadReg { .. }
            | IrOp::WriteReg { .. }
            | IrOp::ReadSelector { .. }
            | IrOp::Add { .. }
            | IrOp::Adc { .. }
            | IrOp::Sub { .. }
            | IrOp::Sbb { .. }
            | IrOp::And { .. }
            | IrOp::Or { .. }
            | IrOp::Xor { .. }
            | IrOp::Shl { .. }
            | IrOp::Shr { .. }
            | IrOp::Sar { .. }
            | IrOp::Rol { .. }
            | IrOp::Ror { .. }
            | IrOp::Rcl { .. }
            | IrOp::Rcr { .. }
            | IrOp::DoubleShift { .. }
            | IrOp::Sext { .. }
            | IrOp::Mul { .. }
            | IrOp::GetCond { .. }
            | IrOp::BitScan { .. }
            | IrOp::Bt { .. }
            | IrOp::Bswap { .. }
            | IrOp::SetCf { .. }
            | IrOp::SetDf { .. }
            | IrOp::SetIf { .. }
            | IrOp::Lahf
            | IrOp::Sahf
            | IrOp::Legacy(
                L::Checkpoint
                    | L::ReadSelector { .. }
                    | L::AdjustStack { .. }
                    | L::FusedPush32 { .. }
                    | L::FusedPop32 { .. }
            )
    )
}

fn classify_operand(ops: &[IrOp]) -> Class {
    if register_lane(ops) {
        return Class::Registers;
    }
    let Some(at) = ops.iter().position(|op| !prepares(op)) else {
        return Class::Transaction;
    };
    let rest = &ops[at + 1..];
    match &ops[at] {
        IrOp::Legacy(op @ L::LoadSegment { .. })
            if super::data_segment_load(op).is_some() && register_effects(rest) =>
        {
            Class::Segment
        }
        IrOp::Store { .. } if register_effects(rest) => Class::Fast {
            write: true,
            rmw: false,
        },
        IrOp::Load {
            dst, addr, size, ..
        } => {
            // A near RET checks its target immediately after loading a 16/32-bit
            // offset. Flat32 CS admits every such offset (decision-27). A Segmented
            // or V86 target check still runs, and can fault, in the execution: it
            // follows only the load, so a fault leaves RAM and registers as
            // they were (SDM Vol 2B RET, Protected Mode Exceptions).
            let checked = *size <= 4
                && rest.first().is_some_and(|op| {
                    matches!(op,
                        IrOp::Legacy(L::Flat32Address { segment: SegmentId::Cs,
                            offset, bytes: 1, access: AccessKind::Execute, .. }
                        | L::SegmentedAddress { segment: SegmentId::Cs,
                            offset, bytes: 1, access: AccessKind::Execute, .. }
                        | L::Address { segment: SegmentId::Cs,
                            offset, bytes: 1, access: AccessKind::Execute, .. })
                            if *offset == Val::Temp(*dst)
                    )
                });
            let rest = &rest[usize::from(checked)..];
            let Some(at) = rest.iter().position(|op| !register_effect(op)) else {
                return Class::Fast {
                    write: false,
                    rmw: false,
                };
            };
            match &rest[at] {
                IrOp::Store {
                    addr: a, size: s, ..
                } if a == addr && s == size && register_effects(&rest[at + 1..]) => Class::Fast {
                    write: true,
                    rmw: true,
                },
                _ => Class::Transaction,
            }
        }
        _ => Class::Transaction,
    }
}

/// The ops a proved lane may run before its operand: they write only
/// temporaries (`prepare`). The alignment-refusal regime is excluded before
/// any proved lane (`ordinary_lane`), so the 486 gate admits.
fn prepares(op: &IrOp) -> bool {
    match op {
        IrOp::InsnStart { .. }
        | IrOp::Legacy(
            L::Checkpoint
            | L::I486Gate
            | L::LiveField { .. }
            | L::SegmentedAddress { .. }
            | L::Flat32Address { .. }
            | L::Address { .. }
            | L::FusedPush32 { .. }
            | L::FusedPop32 { .. },
        )
        | IrOp::ReadReg { .. } => true,
        IrOp::Add { set_flags, .. }
        | IrOp::Sub { set_flags, .. }
        | IrOp::And { set_flags, .. }
        | IrOp::Shl { set_flags, .. } => *set_flags == FlagMask::NONE,
        _ => false,
    }
}

/// One op `prepares` admits, as the instruction's execution would run it,
/// into temporaries only; None where it would fault.
fn prepare(
    op: &IrOp,
    cpu: &mut CpuState,
    memory: &Memory,
    temps: &mut [u64],
    context: MachineContext,
) -> Option<()> {
    match op {
        IrOp::InsnStart { .. }
        | IrOp::Legacy(
            L::Checkpoint | L::I486Gate | L::FusedPush32 { .. } | L::FusedPop32 { .. },
        ) => {}
        IrOp::ReadReg { dst, reg } => temps[*dst as usize] = crate::interp::read_reg(cpu, *reg),
        IrOp::Legacy(L::LiveField {
            dst,
            bus,
            bytes,
            extend,
        }) => temps[*dst as usize] = super::live_field(memory, *bus, *bytes, *extend).ok()?,
        IrOp::Add {
            dst,
            a,
            b,
            size,
            set_flags,
        } => {
            crate::interp::integer::exec_add(cpu, temps, dst, a, b, size, set_flags);
        }
        IrOp::Sub {
            dst,
            a,
            b,
            size,
            set_flags,
        } => {
            crate::interp::integer::exec_sub(cpu, temps, dst, a, b, size, set_flags);
        }
        IrOp::And {
            dst,
            a,
            b,
            size,
            set_flags,
        } => {
            crate::interp::integer::exec_and(cpu, temps, dst, a, b, size, set_flags);
        }
        IrOp::Shl {
            dst,
            a,
            b,
            size,
            set_flags,
        } => {
            crate::interp::integer::exec_shl(cpu, temps, dst, a, b, size, set_flags);
        }
        IrOp::Legacy(L::SegmentedAddress {
            dst,
            offset,
            bytes,
            proof,
            ..
        }) => {
            temps[*dst as usize] = proof.address(read_val(*offset, temps), *bytes)?;
        }
        IrOp::Legacy(L::Flat32Address {
            dst,
            segment,
            offset,
            bytes,
            access,
        }) => {
            temps[*dst as usize] =
                flat32_address(cpu, *segment, read_val(*offset, temps), *bytes, *access).ok()?;
        }
        // The live Checked access: Flat32 FS/GS, every Segmented data and
        // stack operand (xj-to9.104), and V86 (`execute_op`).
        IrOp::Legacy(L::Address {
            dst,
            segment,
            offset,
            bytes,
            access,
        }) => {
            let offset = read_val(*offset, temps);
            temps[*dst as usize] = if context.regime == legacy::MachineRegime::Virtual8086 {
                legacy::virtual8086_access(cpu, *segment, offset, *bytes, *access)
            } else if let Some(linear) =
                legacy::expand_up_access(cpu, *segment, offset, *bytes, *access)
            {
                Ok(linear)
            } else {
                legacy::access(cpu, context.generation, *segment, offset, *bytes, *access)
            }
            .ok()?;
        }
        _ => unreachable!("an op `prepares` refuses: {op:?}"),
    }
    debug_assert!(prepares(op));
    Some(())
}

/// The descriptor window of a `Segment` instruction, proved before it runs:
/// the selector is known before the load (`descriptor_window`). None if an
/// op before the load would fault: the transaction lane runs it then.
fn segment_operand(
    ops: &[IrOp],
    cpu: &mut CpuState,
    memory: &Memory,
    tlb: &Tlb,
    temps: &mut [u64],
    context: MachineContext,
) -> Option<FastOperand> {
    for op in ops {
        if let IrOp::Legacy(L::LoadSegment { value, .. }) = op {
            let selector = read_val(*value, temps) as u16;
            return Some(FastOperand {
                windows: [
                    descriptor_window(cpu, memory, tlb, selector, context).ok()?,
                    None,
                ],
                strict: true,
                tlb: false,
                view: false,
            });
        }
        prepare(op, cpu, memory, temps, context)?;
    }
    unreachable!("a Segment instruction loads a segment")
}

/// The operand window of a `Fast` instruction, proved at its first access
/// (`write` as its class names it). The ops before that access wrote only
/// temporaries, so this is the window the TLB grants before the instruction
/// for the same linear address. None sends the instruction, which has
/// changed nothing else, to the transaction lane.
#[inline(always)]
pub(super) fn access_operand(
    cpu: &CpuState,
    memory: &Memory,
    tlb: &std::cell::RefCell<Tlb>,
    linear: u64,
    size: u8,
    write: bool,
) -> Option<FastOperand> {
    fast_operand(
        cpu,
        memory,
        &tlb.borrow(),
        linear,
        size,
        if write {
            AccessKind::Write
        } else {
            AccessKind::Read
        },
    )
}

/// [`execute_flat32`] of a protected or V86 block, entered at the
/// instruction whose `InsnStart` is op `from`: the walk after a compiled
/// paged block deferred it (decision-32 §3).
#[allow(clippy::too_many_arguments)]
pub(crate) fn execute_flat32_from<const ROUTED: bool, const ORDER: u8>(
    ir: &IrBlock,
    insns: &[Insn],
    cpu: &mut CpuState,
    memory: &Memory,
    scratch: &mut impl ScratchBuffer,
    limit: u64,
    exit_word: &std::sync::atomic::AtomicU64,
    task_switch: &mut tasks::SwitchState,
    retry: &mut Option<Transaction>,
    tlb: &std::cell::RefCell<Tlb>,
    from: usize,
) -> Progress {
    if ir
        .legacy_context
        .is_some_and(|c| c.regime == legacy::MachineRegime::Virtual8086)
    {
        return execute_ordinary_from::<ROUTED, ORDER, true>(
            ir,
            insns,
            cpu,
            memory,
            scratch,
            limit,
            exit_word,
            task_switch,
            retry,
            tlb,
            from,
        );
    }
    execute_ordinary_from::<ROUTED, ORDER, false>(
        ir,
        insns,
        cpu,
        memory,
        scratch,
        limit,
        exit_word,
        task_switch,
        retry,
        tlb,
        from,
    )
}

/// Paged Flat32, Segmented and V86 blocks execute effect-proved registers and
/// preflighted RAM once; all other instructions retain the full operand
/// transaction ledger. V86 takes the same walk with V86 address checks.
/// `insns` is the block's instruction table (`lanes`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn execute_flat32<const ROUTED: bool, const ORDER: u8>(
    ir: &IrBlock,
    insns: &[Insn],
    cpu: &mut CpuState,
    memory: &Memory,
    scratch: &mut impl ScratchBuffer,
    limit: u64,
    exit_word: &std::sync::atomic::AtomicU64,
    task_switch: &mut tasks::SwitchState,
    retry: &mut Option<Transaction>,
    tlb: &std::cell::RefCell<Tlb>,
) -> Progress {
    if ir
        .legacy_context
        .is_some_and(|c| c.regime == legacy::MachineRegime::Virtual8086)
    {
        return execute_ordinary::<ROUTED, ORDER, true>(
            ir,
            insns,
            cpu,
            memory,
            scratch,
            limit,
            exit_word,
            task_switch,
            retry,
            tlb,
        );
    }
    execute_ordinary::<ROUTED, ORDER, false>(
        ir,
        insns,
        cpu,
        memory,
        scratch,
        limit,
        exit_word,
        task_switch,
        retry,
        tlb,
    )
}

/// The lane of one ordinary paged instruction of class `class`: register
/// effects alone, a RAM operand proved from existing translations at its
/// access (`Lane::Lazy`), a descriptor window proved now for the strict lane,
/// or the full operand transaction.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(super) fn ordinary_lane(
    class: Class,
    view: &InstructionView<'_>,
    cpu: &mut CpuState,
    memory: &Memory,
    tlb: &std::cell::RefCell<Tlb>,
    temps: &mut [u64],
    context: MachineContext,
    retry_none: bool,
) -> (super::Lane, Option<FastOperand>) {
    use super::Lane;
    let once = retry_none
        && !(cpu.legacy.cpl == 3
            && cpu.legacy.cr0 & (1 << 18) != 0
            && cpu.rflags_system & (1 << 18) != 0);
    if !once {
        return (Lane::Transaction, None);
    }
    match class {
        Class::Registers => (Lane::Registers, None),
        Class::Transaction | Class::Tlb => (Lane::Transaction, None),
        _ if memory.host_fault_recovery() || cpu.mmio_retry_active => (Lane::Transaction, None),
        Class::Fast { rmw: true, .. } if fast_lanes_off() => (Lane::Transaction, None),
        Class::Fast { write, .. } => (Lane::Lazy { write }, None),
        Class::Segment => {
            match segment_operand(view.ops, cpu, memory, &tlb.borrow(), temps, context) {
                Some(operand) => (Lane::Strict, Some(operand)),
                None => (Lane::Transaction, None),
            }
        }
    }
}

/// The ordinary paged walk of Flat32, Segmented and V86 blocks, in one pass
/// (`super::BlockPass`): register and preflighted instructions run in the
/// walk, strict and transaction instructions on their own.
/// The table has an entry per op of `ir` (`lanes_into`).
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn execute_ordinary<const ROUTED: bool, const ORDER: u8, const V86: bool>(
    ir: &IrBlock,
    insns: &[Insn],
    cpu: &mut CpuState,
    memory: &Memory,
    scratch: &mut impl ScratchBuffer,
    limit: u64,
    exit_word: &std::sync::atomic::AtomicU64,
    task_switch: &mut tasks::SwitchState,
    retry: &mut Option<Transaction>,
    tlb: &std::cell::RefCell<Tlb>,
) -> Progress {
    execute_ordinary_from::<ROUTED, ORDER, V86>(
        ir,
        insns,
        cpu,
        memory,
        scratch,
        limit,
        exit_word,
        task_switch,
        retry,
        tlb,
        0,
    )
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn execute_ordinary_from<const ROUTED: bool, const ORDER: u8, const V86: bool>(
    ir: &IrBlock,
    insns: &[Insn],
    cpu: &mut CpuState,
    memory: &Memory,
    scratch: &mut impl ScratchBuffer,
    limit: u64,
    exit_word: &std::sync::atomic::AtomicU64,
    task_switch: &mut tasks::SwitchState,
    retry: &mut Option<Transaction>,
    tlb: &std::cell::RefCell<Tlb>,
    from: usize,
) -> Progress {
    let context = ir.legacy_context.expect("protected block context");
    let temps = scratch.reused(ir.temp_count as usize);
    let mut mem = LegacyAccess::<ROUTED, ORDER, true>::new(memory, u32::MAX);
    mem.paging.tlb = Some(tlb);
    let mut pass = super::BlockPass::<ROUTED, ORDER, true, V86>::new(
        ir,
        insns,
        context,
        memory,
        LegacyAccess::<ROUTED, ORDER>::new(memory, u32::MAX),
        Some(mem),
        task_switch,
        exit_word,
        limit,
    );
    let outcome = pass.run_from(cpu, temps, retry, from);
    Progress {
        sti_shadow: false,
        ss_shadow: 0,
        steps: pass.steps,
        retired: pass.retired,
        outcome: match outcome {
            Ok(outcome) if super::machine_jit::plain_outcome(&outcome) => None,
            outcome => Some(outcome),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each field an instruction writes is in the group named here: an
    /// image of that group (and the core) reverts an edit of it, an image of
    /// every other group does not. With every group the images revert every
    /// field but the excluded ones. The capture names every `CpuState`
    /// field, so a new one must be placed.
    #[test]
    fn instruction_images_restore_every_field_an_instruction_writes() {
        let base = CpuState::default();
        let rolled_back = |changed: &CpuState, groups| {
            let mut changed = changed.clone();
            Destinations::of(&base, groups).restore(&mut changed);
            Ledger::of(&base, groups).restore(&mut changed);
            format!("{changed:?}") == format!("{base:?}")
        };
        const GROUPS: [Groups; 6] = [
            Groups::IO,
            Groups::SEGMENTS,
            Groups::TABLES,
            Groups::CONTROL,
            Groups::X87,
            Groups::LEDGER,
        ];
        macro_rules! restored {
            ($($group:ident: $edit:expr),* $(,)?) => {$({
                let mut changed = base.clone();
                let edit: fn(&mut CpuState) = $edit;
                edit(&mut changed);
                let what = stringify!($edit);
                assert_ne!(format!("{changed:?}"), format!("{base:?}"), "{what}");
                assert!(rolled_back(&changed, Groups::ALL), "{what}");
                assert!(rolled_back(&changed, Groups::$group), "{what}");
                for other in GROUPS.into_iter().filter(|&g| g != Groups::$group) {
                    let rest = Groups(Groups::ALL.0 & !other.0);
                    assert_eq!(
                        rolled_back(&changed, rest),
                        Groups::$group != other,
                        "{what} without {other:?}"
                    );
                }
            })*};
        }
        restored!(
            CORE: |c| c.gpr[15] = 1,
            CORE: |c| c.rip = 1,
            CORE: |c| c.flags.cf = !c.flags.cf,
            CORE: |c| c.flags.set_pf(!c.flags.pf()),
            CORE: |c| c.flags.set_af(!c.flags.af()),
            CORE: |c| c.flags.if_ = !c.flags.if_,
            CORE: |c| c.rflags_system ^= 0x10000,
            CORE: |c| c.legacy.cr2 ^= 1,
            IO: |c| c.pending_port_in = Some(1),
            IO: |c| {
                c.port_string_in = Some(crate::state::PortStringIn {
                    rip: 1,
                    next_ip: 2,
                    instruction_end: 2,
                    base: 0,
                    offset: 0,
                    next_index: 0,
                    next_count: 0,
                    addr_bits: 32,
                    elem: 1,
                    rep: false,
                    value: None,
                })
            },
            SEGMENTS: |c| c.cs ^= 1,
            SEGMENTS: |c| c.ds ^= 1,
            SEGMENTS: |c| c.es ^= 1,
            SEGMENTS: |c| c.ss ^= 1,
            SEGMENTS: |c| c.fs ^= 1,
            SEGMENTS: |c| c.gs ^= 1,
            SEGMENTS: |c| c.fs_base = 1,
            SEGMENTS: |c| c.gs_base = 1,
            SEGMENTS: |c| c.legacy.segments[5].base ^= 1,
            SEGMENTS: |c| c.legacy.cpl ^= 3,
            SEGMENTS: |c| c.legacy.reset_fetch ^= 1,
            TABLES: |c| c.legacy.gdtr.limit ^= 1,
            TABLES: |c| c.legacy.idtr.base ^= 1,
            TABLES: |c| c.legacy.ldtr.selector ^= 4,
            TABLES: |c| c.legacy.tr.cache.limit ^= 1,
            TABLES: |c| c.task_io_map_base ^= 1,
            TABLES: |c| c.task_debug_trap ^= 1,
            CONTROL: |c| c.legacy.cr0 ^= 8,
            CONTROL: |c| c.legacy.cr3 ^= 0x1000,
            CONTROL: |c| c.legacy.a20_enabled ^= 1,
            CONTROL: |c| c.legacy.reserved ^= 1,
            CONTROL: |c| c.debug_test_registers[7] ^= 1,
            CONTROL: |c| c.fpu_emulation = !c.fpu_emulation,
            CONTROL: |c| c.features = crate::features::GuestCpuFeatures::empty(),
            CONTROL: |c| c.machine_flags_mask ^= 1,
            CONTROL: |c| c.source_id ^= 1,
            CONTROL: |c| c.random_state ^= 1,
            X87: |c| c.fpr[7][9] = 1,
            X87: |c| c.fpu_top ^= 1,
            X87: |c| c.fpu_cw ^= 1,
            X87: |c| c.fpu_pad ^= 1,
            X87: |c| c.fpu_empty ^= 1,
            X87: |c| c.fpu_sw ^= 1,
            X87: |c| c.fpu_fip ^= 1,
            X87: |c| c.fpu_fdp ^= 1,
            X87: |c| c.fpu_fop ^= 1,
            X87: |c| c.fpu_fcs ^= 1,
            X87: |c| c.fpu_fds ^= 1,
            X87: |c| c.x87_precision = crate::state::X87Precision::Extended,
            X87: |c| c.x87_pointer_model = crate::state::X87PointerModel::Amd,
            X87: |c| c.fpu_model = crate::state::FpuModel::None,
            X87: |c| c.mxcsr ^= 1,
            X87: |c| c.numeric_error_route = crate::state::NumericErrorRoute::External,
            X87: |c| c.external_numeric_error.held = !c.external_numeric_error.held,
            // The ledger's head is in every image, beside the core.
            CORE: |c| c.pending_mmio = Some(1),
            CORE: |c| c.pending_mmio_write = true,
            CORE: |c| c.mmio_parts_len = 1,
            CORE: |c| c.mmio_parts_rip = 1,
            CORE: |c| c.mmio_retry_active = true,
            CORE: |c| c.mmio_retry_cs = 1,
            LEDGER: |c| c.mmio_parts[63] = (1, 2),
        );
        // The destinations alone keep the ledger: a consumed device answer
        // stays consumed (`restore_destinations`).
        let mut changed = base.clone();
        changed.gpr[0] = 1;
        changed.mmio_parts_len = 1;
        changed.pending_mmio = Some(2);
        Destinations::of(&base, Groups::ALL).restore(&mut changed);
        assert_eq!(changed.gpr[0], 0);
        assert_eq!((changed.mmio_parts_len, changed.pending_mmio), (1, Some(2)));
    }

    /// `Groups::written` of real lifts: the transaction lane's common
    /// instructions copy the core only; a segment load, a table or control
    /// register load and an x87 operand add their group; a far transfer
    /// through a descriptor, an event, a task switch and port input take
    /// every group. The ledger's entries join wherever a completion is
    /// pending, the port handoff wherever one is in flight.
    #[test]
    fn written_names_the_groups_of_each_instruction() {
        let mut cpu = CpuState::default();
        cpu.legacy.cr0 = 0x8000_0011;
        cpu.legacy.a20_enabled = 1;
        for (i, cache) in cpu.legacy.segments.iter_mut().enumerate() {
            cache.base = 0;
            cache.limit = u32::MAX;
            cache.attributes = if i == 0 { 0x9b } else { 0x93 } | 0x4000 | 0x8000;
        }
        let model = crate::CpuModel::I80386.legacy_model();
        let context = legacy::derive_legacy_context(model, &cpu).unwrap();
        let tasks = tasks::SwitchState::default();
        let written = |bytes: &[u8], cpu: &CpuState| {
            let ir = crate::lift::legacy::instruction(bytes, 0x1000, context)
                .unwrap_or_else(|e| panic!("{bytes:02x?}: {e:?}"));
            Groups::written(Groups::of_ops(&ir.ops), cpu, &tasks)
        };
        let seg = Groups::SEGMENTS.with(Groups::LEDGER);
        let cases: &[(&str, &[u8], Groups)] = &[
            ("push m", &[0xff, 0x36], Groups::CORE),
            ("pop m", &[0x8f, 0x07], Groups::CORE),
            ("call rel", &[0xe8, 0, 1, 0, 0], Groups::CORE),
            ("ret", &[0xc3], Groups::CORE),
            ("ret imm", &[0xc2, 8, 0], Groups::CORE),
            ("pushad", &[0x60], Groups::CORE),
            ("popad", &[0x61], Groups::CORE),
            ("pushfd", &[0x9c], Groups::CORE),
            ("popfd", &[0x9d], Groups::CORE),
            ("movsd", &[0xa5], Groups::CORE),
            ("rep movsb", &[0xf3, 0xa4], Groups::CORE),
            ("cmpsd", &[0xa7], Groups::CORE),
            ("leave", &[0xc9], Groups::CORE),
            ("add m", &[0x01, 0x07], Groups::CORE),
            ("xchg m", &[0x87, 0x06], Groups::CORE),
            ("bound", &[0x62, 0x06], Groups::ALL),
            ("enter", &[0xc8, 0x10, 0, 2], Groups::LEDGER),
            ("sgdt", &[0x0f, 0x01, 0x06], Groups::CORE),
            ("mov fs m", &[0x8e, 0x26], seg),
            ("pop ds", &[0x1f], seg),
            ("lgs", &[0x0f, 0xb5, 0x06], seg),
            ("retf", &[0xcb], seg),
            ("lgdt", &[0x0f, 0x01, 0x16], Groups::TABLES),
            ("lidt", &[0x0f, 0x01, 0x1e], Groups::TABLES),
            (
                "lldt m",
                &[0x0f, 0x00, 0x16],
                Groups::TABLES.with(Groups::LEDGER),
            ),
            (
                "ltr m",
                &[0x0f, 0x00, 0x1e],
                Groups::TABLES.with(Groups::LEDGER),
            ),
            (
                "lmsw m",
                &[0x0f, 0x01, 0x36],
                Groups::CONTROL.with(Groups::SEGMENTS),
            ),
            ("fld m64", &[0xdd, 0x06], Groups::X87),
            ("fnstenv", &[0xd9, 0x36], Groups::X87),
            ("fldcw", &[0xd9, 0x2e], Groups::X87),
            ("call far m", &[0xff, 0x1e], Groups::ALL),
            ("jmp tss", &[0xea, 0, 0, 0, 0, 0x20, 0], Groups::ALL),
            ("iretd", &[0xcf], seg),
            ("int", &[0xcd, 0x30], Groups::ALL),
            ("in", &[0xec], Groups::IO),
            ("out", &[0xee], Groups::IO),
            ("hlt", &[0xf4], Groups::CORE),
            ("mov r cr0", &[0x0f, 0x20, 0xc0], Groups::CORE),
            (
                "mov cr0 r",
                &[0x0f, 0x22, 0xc0],
                Groups::CONTROL.with(Groups::SEGMENTS),
            ),
            (
                "mov cr3 r",
                &[0x0f, 0x22, 0xd8],
                Groups::CONTROL.with(Groups::SEGMENTS),
            ),
            (
                "clts",
                &[0x0f, 0x06],
                Groups::CONTROL.with(Groups::SEGMENTS),
            ),
            ("mov r dr7", &[0x0f, 0x21, 0xf8], Groups::CORE),
            ("mov dr0 r", &[0x0f, 0x23, 0xc0], Groups::CONTROL),
            ("insb", &[0x6c], Groups::ALL),
        ];
        let mut answered = cpu.clone();
        answered.pending_mmio = Some(1);
        let mut acknowledged = cpu.clone();
        acknowledged.pending_mmio_write = true;
        let mut retrying = cpu.clone();
        retrying.begin_mmio_retry(0x1000);
        let mut port = cpu.clone();
        port.pending_port_in = Some(1);
        // NT set: an IRET is a task return.
        let mut nested = cpu.clone();
        nested.rflags_system |= 0x4000;
        assert_eq!(written(&[0xcf], &nested), Groups::ALL);
        assert_eq!(written(&[0xcb], &nested), seg);
        for &(name, bytes, groups) in cases {
            assert_eq!(written(bytes, &cpu), groups, "{name}");
            for live in [&answered, &acknowledged, &retrying] {
                assert_eq!(written(bytes, live), groups.with(Groups::LEDGER), "{name}");
            }
            assert_eq!(written(bytes, &port), groups.with(Groups::IO), "{name}");
        }
    }

    /// `supported` admits no op that writes the vector register file, which
    /// `Destinations` leaves out. Every op of the scalar and x87 lifts below
    /// writes none; each vector-writing instruction below lifts to at least
    /// one op of another kind, and `supported` must refuse every such op.
    #[test]
    fn supported_admits_no_vector_op() {
        use crate::lift::{lift_one, CpuMode, FetchAddr};
        use crate::{Memory, MemoryModel, Prot, RegionKind};
        const AT: u64 = 0x1000;
        let lift = |bytes: &[u8]| {
            let mut mem = Memory::new(MemoryModel::Flat { size: 0x4000 });
            mem.map(0, 0x4000, Prot::RWX, RegionKind::Ram).unwrap();
            mem.write_bytes(AT, bytes).unwrap();
            lift_one(&mem, FetchAddr::flat(AT), CpuMode::Long64).map(|ir| ir.ops)
        };
        let scalar: &[&[u8]] = &[
            &[0x01, 0xc8],             // add eax, ecx
            &[0x01, 0x08],             // add [rax], ecx
            &[0x13, 0x08],             // adc ecx, [rax]
            &[0x2b, 0xc8],             // sub ecx, eax
            &[0x1b, 0xc8],             // sbb ecx, eax
            &[0x21, 0xc8],             // and eax, ecx
            &[0x09, 0xc8],             // or eax, ecx
            &[0x31, 0xc8],             // xor eax, ecx
            &[0x8b, 0x08],             // mov ecx, [rax]
            &[0x89, 0x08],             // mov [rax], ecx
            &[0x0f, 0xb6, 0xc8],       // movzx ecx, al
            &[0x0f, 0xbe, 0xc8],       // movsx ecx, al
            &[0xd3, 0xe0],             // shl eax, cl
            &[0xd3, 0xe8],             // shr eax, cl
            &[0xd3, 0xf8],             // sar eax, cl
            &[0xd3, 0xc0],             // rol eax, cl
            &[0xd3, 0xc8],             // ror eax, cl
            &[0xd3, 0xd0],             // rcl eax, cl
            &[0xd3, 0xd8],             // rcr eax, cl
            &[0x0f, 0xa5, 0xc8],       // shld eax, ecx, cl
            &[0xf7, 0xe1],             // mul ecx
            &[0xf7, 0xf1],             // div ecx
            &[0x0f, 0xaf, 0xc1],       // imul eax, ecx
            &[0x0f, 0xbc, 0xc1],       // bsf eax, ecx
            &[0x0f, 0xa3, 0xc8],       // bt eax, ecx
            &[0x0f, 0xab, 0x08],       // bts [rax], ecx
            &[0x0f, 0x94, 0xc0],       // sete al
            &[0x74, 0x00],             // je
            &[0x50],                   // push rax
            &[0x58],                   // pop rax
            &[0xe8, 0, 0, 0, 0],       // call
            &[0xc3],                   // ret
            &[0xf3, 0xa4],             // rep movsb
            &[0xab],                   // stosd
            &[0xf0, 0x0f, 0xc1, 0x08], // lock xadd [rax], ecx
            &[0x0f, 0xb1, 0x08],       // cmpxchg [rax], ecx
            &[0x0f, 0xc8],             // bswap eax
            &[0x9f],                   // lahf
            &[0x9e],                   // sahf
            &[0xf8],                   // clc
            &[0xfc],                   // cld
            &[0x98],                   // cwde
            &[0xdd, 0x00],             // fld qword [rax]
            &[0xdd, 0x18],             // fstp qword [rax]
            &[0xd8, 0xc1],             // fadd st0, st1
            &[0xd9, 0x30],             // fnstenv [rax]
        ];
        let known: std::collections::HashSet<_> = scalar
            .iter()
            .flat_map(|bytes| lift(bytes).unwrap_or_else(|e| panic!("{bytes:02x?}: {e:?}")))
            .map(|op| std::mem::discriminant(&op))
            .collect();
        let vector: &[&[u8]] = &[
            &[0x0f, 0x28, 0xc1],                   // movaps xmm0, xmm1
            &[0x0f, 0x28, 0x00],                   // movaps xmm0, [rax]
            &[0x0f, 0x58, 0xc1],                   // addps xmm0, xmm1
            &[0x66, 0x0f, 0xef, 0xc1],             // pxor xmm0, xmm1
            &[0x66, 0x0f, 0x6e, 0xc0],             // movd xmm0, eax
            &[0x66, 0x0f, 0xc4, 0xc0, 0x01],       // pinsrw xmm0, eax, 1
            &[0x66, 0x0f, 0x70, 0xc1, 0x1b],       // pshufd xmm0, xmm1, 1bh
            &[0xf2, 0x0f, 0x2a, 0xc0],             // cvtsi2sd xmm0, eax
            &[0x66, 0x0f, 0x38, 0xdc, 0xc1],       // aesenc xmm0, xmm1
            &[0x0f, 0xae, 0x08],                   // fxrstor [rax]
            &[0x0f, 0xae, 0x28],                   // xrstor [rax]
            &[0xc5, 0xf0, 0x58, 0xc2],             // vaddps xmm0, xmm1, xmm2
            &[0xc5, 0xf4, 0x58, 0xc2],             // vaddps ymm0, ymm1, ymm2
            &[0xc5, 0xfe, 0x6f, 0x00],             // vmovdqu ymm0, [rax]
            &[0xc5, 0xf8, 0x77],                   // vzeroupper
            &[0xc4, 0xe2, 0x7d, 0x58, 0xc1],       // vpbroadcastd ymm0, xmm1
            &[0xc5, 0xf8, 0x92, 0xc8],             // kmovw k1, eax
            &[0x62, 0xf1, 0x75, 0x48, 0xef, 0xc2], // vpxord zmm0, zmm1, zmm2
        ];
        for bytes in vector {
            let ops = lift(bytes).unwrap_or_else(|e| panic!("{bytes:02x?}: {e:?}"));
            let own: Vec<_> = ops
                .iter()
                .filter(|op| !known.contains(&std::mem::discriminant(*op)))
                .collect();
            assert!(
                !own.is_empty(),
                "{bytes:02x?} lifts to scalar ops only: {ops:?}"
            );
            for op in own {
                assert!(!supported(op), "{bytes:02x?}: Machine admits {op:?}");
            }
        }
    }

    /// The lane classes of one instruction's ops (`classify`), for the
    /// shapes the lifter gives register, load, store, read-modify-write,
    /// near RET and MOV Sreg instructions.
    #[test]
    fn classify_names_each_lane_shape() {
        use crate::ir::{MemOrder, MemoryAccess, Temp};
        use crate::state::Reg;
        let start = || IrOp::InsnStart { guest_addr: 0 };
        let read = |dst: Temp, reg| IrOp::ReadReg { dst, reg };
        let address = |dst: Temp, offset, segment, bytes, access| {
            IrOp::Legacy(L::Flat32Address {
                dst,
                segment,
                offset,
                bytes,
                access,
            })
        };
        let load = |dst: Temp, addr| IrOp::Load {
            fault: MemoryAccess::new(4, false, false),
            dst,
            addr,
            size: 4,
        };
        let store = |addr, src, size| IrOp::Store {
            fault: MemoryAccess::new(4, false, false),
            addr,
            src,
            size,
            order: MemOrder::None,
        };
        let add = |dst: Temp, a, b, set_flags| IrOp::Add {
            dst,
            a,
            b,
            size: 4,
            set_flags,
        };
        let write = |src| IrOp::WriteReg {
            reg: Reg::Rax,
            src,
            size: 4,
        };
        let (t0, t1, t2) = (Val::Temp(0), Val::Temp(1), Val::Temp(2));
        let ds = |access| address(1, t0, SegmentId::Ds, 4, access);
        // ADD EAX, ECX
        assert_eq!(
            classify(&[
                start(),
                read(0, Reg::Rax),
                read(1, Reg::Rcx),
                add(2, t0, t1, FlagMask::ALL),
                write(t2),
            ]),
            Class::Registers
        );
        // MOV EAX, [ECX]
        let ops = [
            start(),
            read(0, Reg::Rcx),
            ds(AccessKind::Read),
            load(2, t1),
            write(t2),
        ];
        assert_eq!(
            classify(&ops),
            Class::Fast {
                write: false,
                rmw: false
            }
        );
        // MOV [ECX], EAX
        let ops = [
            start(),
            read(0, Reg::Rcx),
            ds(AccessKind::Write),
            read(2, Reg::Rax),
            store(t1, t2, 4),
        ];
        assert_eq!(
            classify(&ops),
            Class::Fast {
                write: true,
                rmw: false
            }
        );
        // ADD [ECX], EAX: one Store to the operand the Load read.
        let rmw = |addr, size| {
            [
                start(),
                read(0, Reg::Rcx),
                ds(AccessKind::Write),
                load(2, t1),
                IrOp::ReadReg {
                    dst: 3,
                    reg: Reg::Rax,
                },
                add(4, t2, Val::Temp(3), FlagMask::ALL),
                store(addr, Val::Temp(4), size),
            ]
        };
        assert_eq!(
            classify(&rmw(t1, 4)),
            Class::Fast {
                write: true,
                rmw: true
            }
        );
        // A Store elsewhere, or of another width, is a second operand: the
        // TLB lane proves both, the read before the write.
        assert_eq!(classify(&rmw(t0, 4)), Class::Tlb);
        assert_eq!(classify(&rmw(t1, 2)), Class::Tlb);
        // A flag-setting op before the operand changes more than temporaries.
        assert_eq!(
            classify(&[
                start(),
                read(0, Reg::Rcx),
                add(1, t0, t0, FlagMask::ALL),
                load(2, t1),
                write(t2),
            ]),
            Class::Tlb
        );
        // Two loads.
        assert_eq!(
            classify(&[
                start(),
                read(0, Reg::Rcx),
                load(1, t0),
                load(2, t0),
                write(t2),
            ]),
            Class::Tlb
        );
        // An access after a store could miss after a write: the transaction.
        assert_eq!(
            classify(&[
                start(),
                read(0, Reg::Rcx),
                store(t0, t0, 4),
                load(1, t0),
                write(t1),
            ]),
            Class::Transaction
        );
        assert_eq!(
            classify(&[
                start(),
                read(0, Reg::Rcx),
                store(t0, t0, 4),
                store(t0, t0, 2)
            ]),
            Class::Transaction
        );
        // After the write, only an op that cannot exit: the lane cannot
        // undo RAM. A store then a target check is `Fast`, not a TLB shape.
        assert!(tlb_shape(&[
            start(),
            read(0, Reg::Rcx),
            store(t0, t0, 4),
            write(t0)
        ]));
        assert!(!tlb_shape(&[
            start(),
            read(0, Reg::Rcx),
            store(t0, t0, 4),
            IrOp::Jump { target: t0 },
        ]));
        assert_eq!(
            classify(&[
                start(),
                read(0, Reg::Rcx),
                store(t0, t0, 4),
                address(1, t0, SegmentId::Ds, 4, AccessKind::Read),
            ]),
            Class::Transaction
        );
        // An op of another helper (ENTER) has no TLB lane.
        assert_eq!(
            classify(&[
                start(),
                IrOp::Legacy(L::Enter {
                    size: 2,
                    alloc: 4,
                    level: 0
                }),
            ]),
            Class::Transaction
        );
        // A near RET: the CS check of the loaded target follows the load.
        let ret = |target| {
            [
                start(),
                read(0, Reg::Rsp),
                address(1, t0, SegmentId::Ss, 4, AccessKind::Read),
                load(2, t1),
                address(3, target, SegmentId::Cs, 1, AccessKind::Execute),
                IrOp::Jump { target: t2 },
            ]
        };
        assert_eq!(
            classify(&ret(t2)),
            Class::Fast {
                write: false,
                rmw: false
            }
        );
        // A CS check of another value after the load is not the RET's.
        assert_eq!(classify(&ret(t0)), Class::Tlb);
        // MOV DS, AX, and MOV SS, AX, which ends an ordinary block.
        let mov = |segment, inhibit| {
            [
                start(),
                read(0, Reg::Rax),
                IrOp::Legacy(L::LoadSegment {
                    segment,
                    value: t0,
                    inhibit,
                }),
            ]
        };
        assert_eq!(classify(&mov(SegmentId::Ds, false)), Class::Segment);
        assert_eq!(classify(&mov(SegmentId::Ss, true)), Class::Tlb);
    }

    #[test]
    fn enter_and_leave_keep_blocks_off_the_ordinary_walk() {
        // The `Fast` class has no ENTER/LEAVE lane: their frames are
        // SS-relative, so they must stay out of ordinary blocks.
        for op in [
            L::Enter {
                size: 4,
                alloc: 8,
                level: 0,
            },
            L::Leave { size: 4 },
        ] {
            let ir = IrBlock {
                ops: vec![IrOp::InsnStart { guest_addr: 0 }, IrOp::Legacy(op)],
                guest_start: 0,
                temp_count: 0,
                guest_len: 1,
                icount: 1,
                mode: crate::CpuMode::Compat32,
                legacy_context: None,
                link_exit: false,
            };
            assert!(!super::super::flat32_ordinary(&ir), "{ir:?}");
        }
    }

    #[test]
    fn a_strict_lane_miss_restores_the_instruction_inputs() {
        // A system lane stops at an access outside its proved windows and
        // replays on the transaction path from the original inputs.
        let vm = crate::Vm::new(crate::VmConfig::flat(0x1000));
        let mut cpu = vm.new_vcpu().cpu;
        cpu.rip = 0x10;
        let before = cpu.clone();
        let mut mem = LegacyAccess::<false, 0, true>::new(&vm.mem, u32::MAX);
        mem.paging.fast_operand = Some(FastOperand {
            windows: [None, None],
            strict: true,
            tlb: false,
            view: false,
        });
        let mut tasks = tasks::SwitchState::default();
        let result = strict_lane(&mut cpu, &mem, &mut tasks, Groups::ALL, |cpu, _| {
            cpu.gpr[0] = 7;
            cpu.ds = 0x20;
            cpu.legacy.segments[1].base = 0x1234;
            cpu.record_mmio_part(cpu.rip, 1, 2);
            cpu.rip = 0x20;
            read(cpu, &mem, 0x100, 2, AccessKind::Read).map(|_| Outcome::default())
        });
        assert!(result.is_none());
        assert_eq!(
            (cpu.gpr, cpu.ds, cpu.legacy, cpu.rip),
            (before.gpr, before.ds, before.legacy, before.rip)
        );
        assert!(!cpu.mmio_retry_active && cpu.mmio_parts_len == 0);
        // A lane without a miss keeps its result.
        let result = strict_lane(&mut cpu, &mem, &mut tasks, Groups::ALL, |cpu, _| {
            cpu.gpr[0] = 7;
            Ok(Outcome::default())
        });
        assert!(result.is_some_and(|r| r.is_ok()));
        assert_eq!(cpu.gpr[0], 7);
    }

    #[test]
    fn fast_data_requires_dirty_permitted_ram_hits_and_preserves_cached_ad() {
        // 80386 PRM §§5.2.4.3, 5.2.5, 6.4.1–6.4.2; SDM Vol 3A
        // §§5.6.1, 5.8: cached rights/D, supervisor WP and no repeated A update.
        for model in [
            crate::CpuModel::I80386,
            crate::CpuModel::I80486Dx,
            crate::CpuModel::I80486DxCpuid,
        ] {
            for cpl in [0, 3] {
                for wp in [false, true] {
                    for rights in [1, 3, 5, 7] {
                        let mut vm = crate::Vm::new(crate::VmConfig::flat(0x8000));
                        vm.set_cpu_model(model);
                        vm.map(0, 0x6000, crate::Prot::RWX, crate::RegionKind::Ram)
                            .unwrap();
                        vm.map(0x6000, 0x1000, crate::Prot::RW, crate::RegionKind::Trap)
                            .unwrap();
                        vm.map(0x7000, 0x1000, crate::Prot::RX, crate::RegionKind::Rom)
                            .unwrap();
                        vm.write_bytes(0x2000, &0x3007u32.to_le_bytes()).unwrap();
                        vm.write_bytes(0x3004, &(0x4000u32 | rights).to_le_bytes())
                            .unwrap();
                        let mut cpu = vm.new_vcpu().cpu;
                        cpu.legacy.cr0 = 0x80000001 | if wp { 1 << 16 } else { 0 };
                        cpu.legacy.cr3 = 0x2000;
                        cpu.legacy.cpl = cpl;
                        cpu.legacy.a20_enabled = 1;
                        let tlb = std::cell::RefCell::new(Tlb::default());
                        let mut mem = LegacyAccess::<false, 0, true>::new(&vm.mem, u32::MAX);
                        mem.paging.tlb = Some(&tlb);
                        assert!(fast_operand(
                            &cpu,
                            &vm.mem,
                            &tlb.borrow(),
                            0x1000,
                            4,
                            AccessKind::Read
                        )
                        .is_none());
                        // An implicit supervisor read fills even supervisor-only pages.
                        translate_linear(
                            &mut cpu,
                            &mem,
                            0x1000,
                            4,
                            AccessKind::Read,
                            Privilege::Supervisor,
                            true,
                        )
                        .unwrap();
                        let user_allowed = cpl == 0 || rights & 4 != 0;
                        assert_eq!(
                            fast_operand(&cpu, &vm.mem, &tlb.borrow(), 0x1000, 4, AccessKind::Read)
                                .is_some(),
                            user_allowed
                        );
                        assert!(
                            fast_operand(
                                &cpu,
                                &vm.mem,
                                &tlb.borrow(),
                                0x1000,
                                4,
                                AccessKind::Write
                            )
                            .is_none(),
                            "clean read fill"
                        );
                        let write_allowed = user_allowed
                            && (rights & 2 != 0
                                || (cpl == 0 && (model == crate::CpuModel::I80386 || !wp)));
                        let result = write(&mut cpu, &mem, 0x1000, 4, 41);
                        assert_eq!(result.is_ok(), write_allowed);
                        if !write_allowed {
                            continue;
                        }
                        // Clear stored A/D without invalidating the dirty cached entry.
                        vm.write_bytes(0x2000, &0x3007u32.to_le_bytes()).unwrap();
                        vm.write_bytes(0x3004, &(0x4000u32 | rights).to_le_bytes())
                            .unwrap();
                        mem.paging.fast_operand = fast_operand(
                            &cpu,
                            &vm.mem,
                            &tlb.borrow(),
                            0x1000,
                            4,
                            AccessKind::Write,
                        );
                        assert!(mem.paging.fast_operand.is_some());
                        write(&mut cpu, &mem, 0x1000, 4, 42).unwrap();
                        assert_eq!(
                            read(&mut cpu, &mem, 0x1000, 4, AccessKind::Read).unwrap(),
                            42
                        );
                        let mut bytes = [0; 4];
                        for at in [0x2000, 0x3004] {
                            vm.read_bytes(at, &mut bytes).unwrap();
                            assert_eq!(u32::from_le_bytes(bytes) & 0x60, 0);
                        }
                        mem.paging.fast_operand = None;
                        assert!(fast_operand(
                            &cpu,
                            &vm.mem,
                            &tlb.borrow(),
                            0x1fff,
                            4,
                            AccessKind::Read
                        )
                        .is_none());
                        // A store into a code page takes the window too, and
                        // its write is noted as the transaction's commit notes
                        // it (xj-to9.48).
                        vm.mem.mark_code(0x4000, 1);
                        mem.paging.fast_operand = fast_operand(
                            &cpu,
                            &vm.mem,
                            &tlb.borrow(),
                            0x1000,
                            4,
                            AccessKind::Write,
                        );
                        assert!(mem.paging.fast_operand.is_some());
                        assert!(!vm.mem.has_dirty_code());
                        write(&mut cpu, &mem, 0x1000, 4, 43).unwrap();
                        assert!(vm.mem.has_dirty_code());
                        mem.paging.fast_operand = None;
                        assert!(fast_operand(
                            &cpu,
                            &vm.mem,
                            &tlb.borrow(),
                            0x1000,
                            4,
                            AccessKind::Read
                        )
                        .is_some());
                        for physical in [0x6000, 0x7000, 0x8000] {
                            tlb.borrow_mut().entries[1]
                                .as_mut()
                                .unwrap()
                                .translation
                                .physical = physical;
                            for access in [AccessKind::Read, AccessKind::Write] {
                                assert!(fast_operand(
                                    &cpu,
                                    &vm.mem,
                                    &tlb.borrow(),
                                    0x1000,
                                    4,
                                    access
                                )
                                .is_none());
                            }
                        }
                        tlb.borrow_mut().on(Event::Restore);
                        assert!(fast_operand(
                            &cpu,
                            &vm.mem,
                            &tlb.borrow(),
                            0x1000,
                            4,
                            AccessKind::Read
                        )
                        .is_none());
                    }
                }
            }
        }
    }

    // SDM Vol 3A §§2.5, 5.6.1, 5.8, 5.10.4.1: paging controls,
    // privilege rights, cached A/D and explicit translation invalidation.
    #[test]
    fn operand_view_tracks_tlb_mutations_and_rights() {
        use crate::jit_abi::machine::OperandView;
        use crate::{Prot, RegionKind, Vm, VmConfig};
        let mut vm = Vm::new(VmConfig::flat(0x120000));
        vm.map(0, 0x120000, Prot::RWX, RegionKind::Ram).unwrap();
        let mut cpu = CpuState::default();
        cpu.legacy.a20_enabled = 1;
        cpu.legacy.cr0 = 0x8000_0001;
        cpu.machine_flags_mask = crate::CpuModel::I80486Dx.machine_flags_mask();
        let cell = std::cell::RefCell::new(Tlb::default());
        cell.borrow_mut().reconcile(&cpu);
        let view = OperandView::default();
        let put = |frame, rights, dirty| {
            cell.borrow_mut().insert(
                0x8000,
                Translation {
                    physical: frame,
                    bytes: 8,
                    pte_address: 0x2000,
                    pte: frame | PRESENT | ACCESSED | if dirty { DIRTY } else { 0 },
                },
                rights,
                false,
            );
        };
        let load = |cpu: &CpuState| {
            view.read::<false, 0>(
                cpu,
                &vm.mem,
                Some(&cell),
                u32::MAX,
                0x8000,
                4,
                cpu.legacy.cpl != 3,
                false,
            )
        };
        vm.write_bytes(0x5000, &0x11223344u32.to_le_bytes())
            .unwrap();
        vm.write_bytes(0x6000, &0x55667788u32.to_le_bytes())
            .unwrap();
        put(0x5000, PRESENT | WRITE | USER, true);
        assert_eq!(load(&cpu), Some(0x11223344));
        // Physical adapters inside compiled paged helpers cannot replace
        // the linear view that the next descriptor helper still needs.
        view.prepare_unpaged(&cpu, u32::MAX);
        assert_eq!(
            view.read::<false, 0>(&cpu, &vm.mem, None, u32::MAX, 0x5000, 4, true, false),
            None
        );
        // A warmed hit must not borrow the interpreter TLB at all.
        {
            let _borrow = cell.borrow_mut();
            assert_eq!(load(&cpu), Some(0x11223344));
        }
        put(0x6000, PRESENT | WRITE | USER, true);
        assert_eq!(load(&cpu), Some(0x55667788));
        cell.borrow_mut().on(Event::Invlpg { linear: 0x8000 });
        assert_eq!(load(&cpu), None);
        put(0x5000, PRESENT | WRITE, true);
        assert_eq!(load(&cpu), Some(0x11223344));
        cpu.legacy.cpl = 3;
        assert_eq!(load(&cpu), None, "CPL tag must reject a supervisor fill");
        cpu.legacy.cpl = 0;
        put(0x5000, PRESENT, true);
        assert!(view
            .write::<false, 0>(
                &cpu,
                &vm.mem,
                Some(&cell),
                u32::MAX,
                0x8000,
                4,
                17,
                true,
                false
            )
            .is_some());
        cpu.legacy.cr0 |= 1 << 16;
        cell.borrow_mut().begin_lane(&cpu);
        assert!(view
            .write::<false, 0>(
                &cpu,
                &vm.mem,
                Some(&cell),
                u32::MAX,
                0x8000,
                4,
                18,
                true,
                true
            )
            .is_none());
        let prepared = |cpu: &CpuState| {
            view.read::<false, 0>(cpu, &vm.mem, Some(&cell), u32::MAX, 0x8000, 4, true, true)
        };
        vm.write_bytes(0x105000, &0xabcdef01u32.to_le_bytes())
            .unwrap();
        cell.borrow_mut().begin_lane(&cpu);
        put(0x105000, PRESENT | WRITE | USER, true);
        assert_eq!(prepared(&cpu), Some(0xabcdef01));
        cpu.legacy.a20_enabled = 0;
        cell.borrow_mut().begin_lane(&cpu);
        put(0x105000, PRESENT | WRITE | USER, true);
        assert_eq!(
            prepared(&cpu),
            Some(17),
            "a prepared lane must synchronize an A20 change"
        );
        cpu.legacy.a20_enabled = 1;
        cell.borrow_mut().begin_lane(&cpu);
        put(0x5000, PRESENT | WRITE | USER, false);
        assert!(
            view.write::<false, 0>(
                &cpu,
                &vm.mem,
                Some(&cell),
                u32::MAX,
                0x8000,
                4,
                19,
                true,
                false
            )
            .is_none(),
            "D must already be set"
        );
        put(0x5000, PRESENT | WRITE | USER, true);
        assert!(load(&cpu).is_some());
        cell.borrow_mut().on(Event::Cr3Load);
        assert_eq!(load(&cpu), None, "equal CR3 loads flush too");
        put(0x5000, PRESENT | WRITE | USER, true);
        assert!(load(&cpu).is_some());
        cpu.legacy.cr3 = 0x3000;
        assert_eq!(load(&cpu), None);
        put(0x5000, PRESENT | WRITE | USER, true);
        assert!(load(&cpu).is_some());
        let before_rollback = load(&cpu);
        cell.borrow_mut().begin_lane(&cpu);
        {
            let mut tlb = cell.borrow_mut();
            let index = Tlb::index(0x8000);
            tlb.lane.saved[0] = Some((index, tlb.entries[index]));
        }
        put(0x6000, PRESENT | WRITE | USER, true);
        assert_eq!(load(&cpu), Some(0x55667788));
        cell.borrow_mut().undo_lane();
        assert_eq!(
            load(&cpu),
            before_rollback,
            "a restored TLB entry replaces its lane fill"
        );
    }

    #[test]
    fn operand_refusals_follow_tlb_remaps_and_rollback() {
        use crate::jit_abi::machine::OperandView;
        use crate::{Prot, RegionKind, Vm, VmConfig};
        let mut vm = Vm::new(VmConfig::flat(0x10000));
        vm.map(0x5000, 0x1000, Prot::RW, RegionKind::Ram).unwrap();
        vm.map(0x6000, 0x1000, Prot::RW, RegionKind::Trap).unwrap();
        vm.write_bytes(0x5000, &[31]).unwrap();
        let mut cpu = CpuState::default();
        cpu.legacy.a20_enabled = 1;
        cpu.legacy.cr0 = 0x8000_0001;
        let cell = std::cell::RefCell::new(Tlb::default());
        cell.borrow_mut().reconcile(&cpu);
        let put = |frame| {
            cell.borrow_mut().insert(
                0x8000,
                Translation {
                    physical: frame,
                    bytes: 4,
                    pte_address: 0x2000,
                    pte: frame | PRESENT | WRITE | USER | ACCESSED | DIRTY,
                },
                PRESENT | WRITE | USER,
                false,
            )
        };
        let view = OperandView::default();
        let read =
            || view.read::<false, 0>(&cpu, &vm.mem, Some(&cell), u32::MAX, 0x8000, 1, true, false);
        put(0x6000);
        assert_eq!(read(), None);
        assert!(view.refused(0x8000));
        cell.borrow_mut().begin_lane(&cpu);
        {
            let mut tlb = cell.borrow_mut();
            let index = Tlb::index(0x8000);
            tlb.lane.saved[0] = Some((index, tlb.entries[index]));
        }
        cell.borrow_mut().undo_lane();
        assert!(
            cell.borrow().view_log_empty(),
            "an unchanged slot must retain its refusal"
        );
        put(0x5000);
        assert_eq!(read(), Some(31));
        cell.borrow_mut().begin_lane(&cpu);
        {
            let mut tlb = cell.borrow_mut();
            let index = Tlb::index(0x8000);
            tlb.lane.saved[0] = Some((index, tlb.entries[index]));
        }
        put(0x6000);
        assert_eq!(read(), None);
        assert!(view.refused(0x8000));
        cell.borrow_mut().undo_lane();
        assert_eq!(read(), Some(31));
        put(0x6000);
        assert_eq!(read(), None);
        cell.borrow_mut().on(Event::Cr3Load);
        assert_eq!(read(), None);
        assert!(view.refused(0x8000));
        put(0x5000);
        assert_eq!(read(), Some(31));
    }

    #[test]
    fn operand_view_bus_wrap_code_watch_mapping_and_widths() {
        use crate::jit_abi::machine::OperandView;
        use crate::{Prot, RegionKind, Vm, VmConfig};
        let mut vm = Vm::new(VmConfig::flat(0x120000));
        for page in [0x5000, 0x6000, 0x105000] {
            vm.map(page, 0x1000, Prot::RWX, RegionKind::Ram).unwrap();
        }
        let mut view = OperandView::default();
        view.begin_memory(&vm.mem);
        let mut cpu = CpuState::default();
        cpu.legacy.a20_enabled = 1;
        for size in [1, 2, 4, 8] {
            assert!(view
                .write::<false, 0>(
                    &cpu,
                    &vm.mem,
                    None,
                    u32::MAX,
                    0x5001,
                    size,
                    u64::MAX,
                    true,
                    false
                )
                .is_some());
            assert_eq!(
                view.read::<false, 0>(&cpu, &vm.mem, None, u32::MAX, 0x5001, size, true, false),
                Some(mask(size))
            );
            if size > 1 {
                assert!(view
                    .read::<false, 0>(&cpu, &vm.mem, None, u32::MAX, 0x5fff, size, true, false)
                    .is_none());
            }
        }
        assert!(view
            .read::<true, 0>(&cpu, &vm.mem, None, u32::MAX, 0x5000, 4, true, false)
            .is_none());
        vm.write_bytes(0x5000, &[1]).unwrap();
        vm.write_bytes(0x105000, &[2]).unwrap();
        assert_eq!(
            view.read::<false, 0>(&cpu, &vm.mem, None, u32::MAX, 0x105000, 1, true, false),
            Some(2)
        );
        cpu.legacy.a20_enabled = 0;
        view.prepare_unpaged(&cpu, u32::MAX);
        assert_eq!(
            view.read::<false, 0>(&cpu, &vm.mem, None, u32::MAX, 0x105000, 1, true, false),
            Some(1)
        );
        // A bus-coordinate miss cannot discard this gated linear entry.
        assert_eq!(view.read_bus::<false>(&vm.mem, 0x105000, 1), None);
        assert_eq!(
            view.read::<false, 0>(&cpu, &vm.mem, None, u32::MAX, 0x105000, 1, true, false),
            Some(1)
        );
        view.prepare_unpaged(&cpu, u32::MAX);
        vm.mem.mark_code(0x5000, 1);
        assert!(
            view.write::<false, 0>(&cpu, &vm.mem, None, u32::MAX, 0x5000, 1, 3, true, false)
                .is_none(),
            "code store must use the barrier path"
        );
        vm.mem.clear_code_page(5);
        vm.watch_range(0x5000, 0x1000);
        assert!(view
            .write::<false, 0>(&cpu, &vm.mem, None, u32::MAX, 0x5000, 1, 4, true, false)
            .is_some());
        assert!(!vm.take_dirty_ranges().is_empty());
        vm.unmap(0x5000, 0x1000).unwrap();
        view.begin_memory(&vm.mem);
        assert!(view
            .read::<false, 0>(&cpu, &vm.mem, None, u32::MAX, 0x5000, 1, true, false)
            .is_none());
        vm.map(0x5000, 0x1000, Prot::RW, RegionKind::Trap).unwrap();
        view.begin_memory(&vm.mem);
        assert!(view
            .read::<false, 0>(&cpu, &vm.mem, None, u32::MAX, 0x5000, 1, true, false)
            .is_none());
        assert!(view
            .write::<false, 0>(&cpu, &vm.mem, None, u32::MAX, 0x5000, 1, 5, true, false)
            .is_none());
        vm.unmap(0x5000, 0x1000).unwrap();
        vm.map(0x5000, 0x1000, Prot::RX, RegionKind::Rom).unwrap();
        view.begin_memory(&vm.mem);
        assert!(view
            .read::<false, 0>(&cpu, &vm.mem, None, u32::MAX, 0x5000, 1, true, false)
            .is_some());
        assert!(view
            .write::<false, 0>(&cpu, &vm.mem, None, u32::MAX, 0x5000, 1, 6, true, false)
            .is_none());
        vm.mem = crate::Memory::new(crate::MemoryModel::SoftMmu);
        view.begin_memory(&vm.mem);
        assert!(
            view.read::<false, 0>(&cpu, &vm.mem, None, u32::MAX, 0x5000, 1, true, false)
                .is_none(),
            "a backing policy change must discard old host addresses"
        );
    }

    #[test]
    fn adjacent_pages_never_share_a_tlb_slot() {
        // A block straddling two pages keeps both fetch entries (xj-to9.70),
        // and every page-number bit reaches the slot: pages that differ in
        // one bit never share it.
        for page in 0..0xf_ffffu32 {
            assert_ne!(
                Tlb::index(page << 12),
                Tlb::index((page + 1) << 12),
                "{page:#x}"
            );
        }
        for bit in 0..20 {
            for page in (0..0x10_0000u32).step_by(0x101) {
                assert_ne!(
                    Tlb::index(page << 12),
                    Tlb::index((page ^ (1 << bit)) << 12),
                    "{page:#x} bit {bit}"
                );
            }
        }
    }

    #[test]
    fn only_fetched_entries_expire_source_proofs_on_replacement() {
        // Paging design §3.2: replacing a data or stack translation leaves
        // every fetch translation, and so every retained source proof, intact.
        // Pages 6 and 104h share a set (`Tlb::index`); 104h maps frame 47h.
        assert_eq!(Tlb::index(0x6000), Tlb::index(0x104000));
        let mut vm = crate::Vm::new(crate::VmConfig::flat(0x50000));
        vm.set_cpu_model(crate::CpuModel::I80386);
        vm.map(0, 0x50000, crate::Prot::RWX, crate::RegionKind::Ram)
            .unwrap();
        vm.write_bytes(0x1000, &0x2007u32.to_le_bytes()).unwrap();
        for page in 0..0x50u32 {
            vm.write_bytes(
                0x2000 + u64::from(page * 4),
                &(page << 12 | 7).to_le_bytes(),
            )
            .unwrap();
        }
        vm.write_bytes(0x2000 + 0x104 * 4, &0x47007u32.to_le_bytes())
            .unwrap();
        let mut cpu = vm.new_vcpu().cpu;
        cpu.legacy.cr0 = 0x80000001;
        cpu.legacy.cr3 = 0x1000;
        let tlb = std::cell::RefCell::new(Tlb::default());
        let mut mem = LegacyAccess::<false, 0, true>::new(&vm.mem, u32::MAX);
        mem.paging.tlb = Some(&tlb);
        let mut translate = |linear, access| {
            translate_linear(
                &mut cpu,
                &mem,
                linear,
                1,
                access,
                Privilege::Supervisor,
                true,
            )
            .unwrap()
        };
        translate(0x6000, AccessKind::Write);
        let token = tlb.borrow().generation;
        for _ in 0..3 {
            translate(0x104000, AccessKind::Read);
            translate(0x6000, AccessKind::Write);
        }
        assert_eq!(tlb.borrow().generation, token);
        // A fetch through the set makes its replacement expire the token,
        // also when the fetch only hit an entry a data access filled.
        for fill in [AccessKind::Execute, AccessKind::Read] {
            let phys = translate(0x104000, fill).physical;
            if fill == AccessKind::Read {
                assert_eq!(translate(0x104000, AccessKind::Execute).physical, phys);
            }
            let token = tlb.borrow().generation;
            translate(0x6000, AccessKind::Read);
            assert_ne!(tlb.borrow().generation, token);
            let token = tlb.borrow().generation;
            translate(0x104000, AccessKind::Read);
            assert_eq!(tlb.borrow().generation, token);
        }
    }

    #[test]
    fn a_data_collision_changes_the_next_fetch_after_an_unflushed_remap() {
        // This pins the engine's existing replacement policy. SDM Vol 3A
        // §5.10.2.2 permits cached translations to survive table edits;
        // replacing that policy can change the bytes a later fetch observes.
        assert_eq!(Tlb::index(0x6000), Tlb::index(0x104000));
        let mut vm = crate::Vm::new(crate::VmConfig::flat(0x50000));
        vm.set_cpu_model(crate::CpuModel::I80386);
        vm.map(0, 0x50000, crate::Prot::RWX, crate::RegionKind::Ram)
            .unwrap();
        vm.write_bytes(0x1000, &0x2007u32.to_le_bytes()).unwrap();
        vm.write_bytes(0x2018, &0x6007u32.to_le_bytes()).unwrap();
        vm.write_bytes(0x2410, &0x47007u32.to_le_bytes()).unwrap();
        let mut cpu = vm.new_vcpu().cpu;
        cpu.legacy.cr0 = 0x80000001;
        cpu.legacy.cr3 = 0x1000;
        let tlb = std::cell::RefCell::new(Tlb::default());
        let wrote = Cell::new(false);
        assert_eq!(
            translate_fetch(&mut cpu, &vm.mem, 0x6000, &wrote, Some(&tlb)).unwrap(),
            0x6000
        );
        vm.write_bytes(0x2018, &0x7007u32.to_le_bytes()).unwrap();
        assert_eq!(tlb.borrow_mut().fetch_hit(&cpu, 0x6000), Some(0x6000));
        let generation = tlb.borrow().generation;
        let mut mem = LegacyAccess::<false, 0, true>::new(&vm.mem, u32::MAX);
        mem.paging.tlb = Some(&tlb);
        translate_linear(
            &mut cpu,
            &mem,
            0x104000,
            1,
            AccessKind::Read,
            Privilege::Supervisor,
            true,
        )
        .unwrap();
        assert_ne!(tlb.borrow().generation, generation);
        assert_eq!(tlb.borrow_mut().fetch_hit(&cpu, 0x6000), None);
        assert_eq!(
            translate_fetch(&mut cpu, &vm.mem, 0x6000, &wrote, Some(&tlb)).unwrap(),
            0x7000
        );
    }

    #[test]
    fn tlb_keeps_256_distinct_pages_and_the_257th_replaces_one() {
        // Decision-32 Q3; SDM Vol 3A §5.10.2.2 p. 5-43 fixes no TLB size.
        // Linear pages 100h-1FFh fold to the 256 distinct sets, all mapping
        // frame 3; the PTEs then move to frame 4 without a flush, so a hit
        // still returns frame 3 and only a walk sees frame 4. Page 200h
        // shares page 106h's set.
        assert_eq!(Tlb::index(0x200000), Tlb::index(0x106000));
        let mut vm = crate::Vm::new(crate::VmConfig::flat(0x5000));
        vm.set_cpu_model(crate::CpuModel::I80386);
        vm.map(0, 0x5000, crate::Prot::RWX, crate::RegionKind::Ram)
            .unwrap();
        vm.write_bytes(0x1000, &0x2007u32.to_le_bytes()).unwrap();
        let set_frames = |vm: &crate::Vm, frame: u32| {
            for page in 0x100..=0x200u64 {
                vm.write_bytes(0x2000 + page * 4, &(frame << 12 | 7).to_le_bytes())
                    .unwrap();
            }
        };
        set_frames(&vm, 3);
        let mut cpu = vm.new_vcpu().cpu;
        cpu.legacy.cr0 = 0x80000001;
        cpu.legacy.cr3 = 0x1000;
        let tlb = std::cell::RefCell::new(Tlb::default());
        let mut mem = LegacyAccess::<false, 0, true>::new(&vm.mem, u32::MAX);
        mem.paging.tlb = Some(&tlb);
        let mut frame = |page: u32| {
            translate_linear(
                &mut cpu,
                &mem,
                page << 12,
                1,
                AccessKind::Read,
                Privilege::Supervisor,
                true,
            )
            .unwrap()
            .physical
                >> 12
        };
        for page in 0x100..0x200 {
            assert_eq!(frame(page), 3);
        }
        let resident = |tlb: &Tlb| tlb.entries.iter().flatten().count();
        assert_eq!(resident(&tlb.borrow()), TLB_ENTRIES);
        set_frames(&vm, 4);
        for page in 0x100..0x200 {
            assert_eq!(frame(page), 3, "page {page:#x} was walked again");
        }
        assert_eq!(frame(0x200), 4);
        assert_eq!(resident(&tlb.borrow()), TLB_ENTRIES);
        for page in 0x100..0x200 {
            assert_eq!(frame(page), if page == 0x106 { 4 } else { 3 });
        }
    }

    #[test]
    fn user_access_rechecks_supervisor_tlb_fills_and_model_fault_ad() {
        // SDM Vol 3A §5.6.1; paging design §3.3: implicit supervisor
        // translations never grant user access, including on a warm hit.
        for model in [crate::CpuModel::I80386, crate::CpuModel::I80486Dx] {
            for access in [AccessKind::Read, AccessKind::Write, AccessKind::Execute] {
                for warm in [false, true] {
                    let mut vm = crate::Vm::new(crate::VmConfig::flat(0x8000));
                    vm.set_cpu_model(model);
                    vm.map(0, 0x8000, crate::Prot::RWX, crate::RegionKind::Ram)
                        .unwrap();
                    vm.write_bytes(0x2000, &0x3007u32.to_le_bytes()).unwrap();
                    vm.write_bytes(0x3004, &0x4003u32.to_le_bytes()).unwrap();
                    let mut cpu = vm.new_vcpu().cpu;
                    cpu.legacy.cr0 = 0x80000001;
                    cpu.legacy.cr3 = 0x2000;
                    cpu.legacy.cpl = 3;
                    let tlb = std::cell::RefCell::new(Tlb::default());
                    let mut mem = LegacyAccess::<false, 0, true>::new(&vm.mem, u32::MAX);
                    mem.paging.tlb = Some(&tlb);
                    if warm {
                        // A supervisor fetch fill, which can back a source proof.
                        assert!(translate_linear(
                            &mut cpu,
                            &mem,
                            0x1000,
                            1,
                            AccessKind::Execute,
                            Privilege::Supervisor,
                            true
                        )
                        .is_ok());
                        assert!(tlb.borrow().entries[1].is_some_and(|e| e.fetched));
                        // Leave A clear in RAM while retaining the supervisor fill.
                        // A 486 denial must rewalk to perform its A updates.
                        vm.write_bytes(0x2000, &0x3007u32.to_le_bytes()).unwrap();
                        vm.write_bytes(0x3004, &0x4003u32.to_le_bytes()).unwrap();
                    }
                    let generation = tlb.borrow().generation;
                    let exit = match translate_linear(
                        &mut cpu,
                        &mem,
                        0x1000,
                        1,
                        access,
                        Privilege::User,
                        true,
                    ) {
                        Err(exit) => exit,
                        Ok(_) => panic!("supervisor fill authorized a user access"),
                    };
                    if warm {
                        assert!(tlb.borrow().entries[1].is_none());
                        assert_ne!(tlb.borrow().generation, generation);
                    }
                    assert_eq!(
                        exit.fault_metadata().unwrap().error_code(),
                        ErrorCode::bits(if access == AccessKind::Write { 7 } else { 5 }, 7)
                    );
                    let mut bytes = [0; 4];
                    let ad = if model == crate::CpuModel::I80386 {
                        0
                    } else {
                        ACCESSED
                    };
                    for addr in [0x2000, 0x3004] {
                        vm.read_bytes(addr, &mut bytes).unwrap();
                        assert_eq!(u32::from_le_bytes(bytes) & (ACCESSED | DIRTY), ad);
                    }
                }
            }
        }
    }

    /// xj-to9.96: a Flat32 stack header is invisible to every reader but the
    /// block walk. Each stack form lifts to its unfused ops with one header
    /// in front of each exact sequence, and the lane class, the rollback
    /// groups, the TLB-lane shape, the ordinary-walk and compiled-admission
    /// tests read the fused lift as they read the unfused one, paged and
    /// unpaged, at CPL 0 and 3, on the 80386 and the Intel486.
    #[test]
    fn stack_headers_change_no_lane_or_admission() {
        use crate::lift::fused::set_stack_fusion_for_test as fusion;
        let forms: &[(&[u8], usize)] = &[
            (&[0x50], 1),                         // push eax
            (&[0x5b], 1),                         // pop ebx
            (&[0x54], 1),                         // push esp
            (&[0x5c], 1),                         // pop esp
            (&[0x68, 0x78, 0x56, 0x34, 0x12], 1), // push imm32
            (&[0x6a, 0x80], 1),                   // push imm8
            (&[0x66, 0x50], 1),                   // push ax
            (&[0x66, 0x5b], 1),                   // pop bx
            (&[0x66, 0x68, 0x34, 0x12], 1),       // push imm16
            (&[0x1e], 1),                         // push ds
            (&[0xff, 0x33], 1),                   // push [ebx]
            (&[0xe8, 0x10, 0, 0, 0], 1),          // call rel32
            (&[0xff, 0xd0], 1),                   // call eax
            (&[0xff, 0x13], 1),                   // call [ebx]
            (&[0xc3], 1),                         // ret
            (&[0xc2, 0x08, 0x00], 1),             // ret 8
            (&[0x66, 0xc3], 1),                   // ret (16-bit)
            (&[0x8f, 0x03], 0),                   // pop [ebx]: its own shape
            (&[0x1f], 0),                         // pop ds: a segment load
            (&[0x9c], 0),                         // pushfd: a helper
            (&[0xc9], 0),                         // leave: a helper
            (&[0x01, 0x07], 0),                   // add [edi], eax
        ];
        for model in [crate::CpuModel::I80386, crate::CpuModel::I80486Dx] {
            for cpl in [0u8, 3] {
                for paged in [false, true] {
                    let mut cpu = CpuState::default();
                    cpu.legacy.cr0 = if paged { 0x8004_0011 } else { 0x0004_0011 };
                    cpu.legacy.cpl = cpl;
                    cpu.legacy.a20_enabled = 1;
                    for (i, cache) in cpu.legacy.segments.iter_mut().enumerate() {
                        cache.base = 0;
                        cache.limit = u32::MAX;
                        cache.attributes = if i == 0 { 0x9b } else { 0x93 }
                            | 0x4000
                            | 0x8000
                            | (u16::from(cpl) << 5);
                    }
                    let context =
                        legacy::derive_legacy_context(model.legacy_model(), &cpu).unwrap();
                    assert_eq!(context.segment_class, crate::SegmentClass::Flat32);
                    for &(bytes, count) in forms {
                        let lift = |fused| {
                            fusion(fused);
                            let ir = crate::lift::legacy::instruction(bytes, 0x1000, context);
                            fusion(true);
                            ir.unwrap_or_else(|e| panic!("{bytes:02x?}: {e:?}"))
                        };
                        let (fused, unfused) = (lift(true), lift(false));
                        let at = format!("{model:?} CPL {cpl} paged {paged} {bytes:02x?}");
                        let header = |op: &IrOp| {
                            matches!(
                                op,
                                IrOp::Legacy(L::FusedPush32 { .. } | L::FusedPop32 { .. })
                            )
                        };
                        let headers: Vec<_> = (0..fused.ops.len())
                            .filter(|&i| header(&fused.ops[i]))
                            .collect();
                        assert_eq!(headers.len(), count, "{at}: {:?}", fused.ops);
                        let stripped: Vec<_> =
                            fused.ops.iter().filter(|op| !header(op)).cloned().collect();
                        assert_eq!(
                            format!("{stripped:?}"),
                            format!("{:?}", unfused.ops),
                            "{at}"
                        );
                        assert_eq!(fused.temp_count, unfused.temp_count, "{at}");
                        // The header names the sequence after it.
                        for &i in &headers {
                            let after = &fused.ops[i + 1..];
                            let again = crate::lift::fused::push32_header(after)
                                .or_else(|| crate::lift::fused::pop32_header(after).map(|h| h.0));
                            assert_eq!(
                                format!("{again:?}"),
                                format!("{:?}", Some(&fused.ops[i])),
                                "{at}"
                            );
                        }
                        let (f, u) = (&fused.ops, &unfused.ops);
                        assert_eq!(classify(f), classify(u), "{at}");
                        assert_eq!(Groups::of_ops(f), Groups::of_ops(u), "{at}");
                        assert_eq!(tlb_shape(f), tlb_shape(u), "{at}");
                        assert_eq!(f.iter().all(supported), u.iter().all(supported), "{at}");
                        assert_eq!(flat32_ordinary(&fused), flat32_ordinary(&unfused), "{at}");
                        assert_eq!(checked_ordinary(&fused), checked_ordinary(&unfused), "{at}");
                        assert_eq!(
                            machine_jit::lowered_instruction(&f[1..]),
                            machine_jit::lowered_instruction(&u[1..]),
                            "{at}"
                        );
                        let checkpoint =
                            |ops: &[IrOp]| matches!(ops.get(1), Some(IrOp::Legacy(L::Checkpoint)));
                        assert_eq!(
                            checkpoint(f),
                            checkpoint(u),
                            "{at}: the checkpoint stays first"
                        );
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod segment_class_tests {
    use super::*;

    #[test]
    fn segment_contributions_distinguish_class_and_key_inputs() {
        let model = crate::LegacyCpuModel {
            generation: crate::CpuGeneration::I386,
            model_semantics_id: 1,
        };
        let mut cpu = CpuState::default();
        cpu.legacy.cr0 = 0x80000001;
        for (i, cache) in cpu.legacy.segments.iter_mut().enumerate() {
            cache.limit = u32::MAX;
            cache.attributes = if i == 0 { 0x409b } else { 0x4093 };
        }
        let initial = cpu.clone();
        let mut memo = SegmentClasses::default();
        memo.seed(&cpu);
        let original = memo.bits();
        // The size bit participates in Flat32 identity even for a data cache.
        cpu.legacy.segments[1].attributes ^= 0x4000;
        memo.loaded(1, &cpu.legacy.segments[1], 0);
        assert_eq!(memo.bits() ^ original, 1 << 10);
        cpu = initial;
        memo.seed(&cpu);
        let mut classes = std::collections::HashMap::new();
        classes.insert(
            memo.bits(),
            legacy::derive_legacy_context(model, &cpu).unwrap(),
        );
        let mut random = 0x12345678u32;
        for ordinal in 0..8192 {
            if ordinal == 4096 {
                cpu.legacy.cpl = 3;
                memo.refresh(&cpu);
                assert_eq!((memo.bits() >> 48) & 3, 3);
            }
            random ^= random << 13;
            random ^= random >> 17;
            random ^= random << 5;
            let index = if ordinal < 2 { 1 } else { random as usize % 6 };
            let old = cpu.legacy.segments[index];
            let mut new = old;
            if ordinal < 2 {
                new.base = 1;
                if ordinal == 1 {
                    new.attributes &= !0x80;
                }
            } else {
                new.base = random & 0x1fff;
                new.limit = match random % 5 {
                    0 => u32::MAX,
                    1 => 0xffff,
                    2 => 0x7f,
                    3 => 0x1ffff,
                    _ => random,
                };
                new.attributes =
                    (if index == 0 { 0x9b } else { 0x93 }) | ((random as u16) & 0x4004);
                if random & 0x10 != 0 {
                    new.attributes &= !0x80;
                }
                new.unusable = u8::from(index != 0 && index != 3 && random & 0x20 != 0);
            }
            cpu.legacy.segments[index] = new;
            memo.loaded(index, &new, cpu.legacy.cpl);
            let mut fresh = SegmentClasses::default();
            fresh.seed(&cpu);
            assert_eq!(memo.bits(), fresh.bits(), "edit {ordinal}");
            let class = legacy::derive_legacy_context(model, &cpu).unwrap();
            assert_eq!(
                *classes.entry(memo.bits()).or_insert(class),
                class,
                "edit {ordinal}"
            );
        }
        cpu.legacy.cpl = 3;
        cpu.rflags_system = 0;
        for (i, cache) in cpu.legacy.segments.iter_mut().enumerate() {
            *cache = legacy::virtual8086_cache(0, i == 0);
        }
        memo.seed(&cpu);
        let protected = legacy::derive_legacy_context(model, &cpu).unwrap();
        let before = memo.bits();
        cpu.rflags_system |= 1 << 17;
        memo.refresh(&cpu);
        assert_eq!(memo.bits() ^ before, 1 << 52);
        assert_ne!(
            legacy::derive_legacy_context(model, &cpu).unwrap(),
            protected
        );
    }
}
